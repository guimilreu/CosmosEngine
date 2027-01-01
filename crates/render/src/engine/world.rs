//! O que fica parado no cenário: milhares de cópias, entrando e saindo em
//! setores. A placa decide o que aparece e com qual detalhe. No Metal cada lote
//! custa um desenho mesmo vazio, e por isso a CPU descarta os que não podem ter
//! ninguém: modelo sem setor à vista, ou nível que nenhuma distância dali pede.

use super::{
    Full, Model, Object, VIEW_STRIDE,
    lod::{BLUR, FADE, Frustum, Lens, blurred, choose},
    movers::{Moment, Share, View, Wear},
    pool::Ranges,
    surface::{Kind, Look, Stage, Surfaces},
};
use bytemuck::{Pod, Zeroable};
use glam::{Affine3A, Mat4, Vec2, Vec3, Vec3A, Vec4Swizzles};
use std::{mem::offset_of, ops::Range};
use wgpu::*;

/// Um objeto parado. O valor inicial é o primeiro modelo na origem, limpo e
/// rígido.
#[derive(Clone, Copy, Debug)]
pub struct Placement {
    pub model: usize,
    /// Só rotação, translação e escala uniforme.
    pub place: Affine3A,
    pub tint: [u8; 4],
    /// Poeira e chuva. Sem mapa de desgaste, a poeira assenta no que olha para
    /// cima.
    pub wear: Wear,
    /// Metros que a ponta mais alta anda numa rajada comum. Zero é rígido.
    pub sway: f32,
    /// Em quantos mapas do sol entra, a partir do mais fino. Nenhum serve a quem está
    /// onde o sol nunca chega; um ou dois, a planta baixa, cuja sombra só se lê de
    /// perto.
    pub maps: u8,
}

impl Default for Placement {
    fn default() -> Self {
        Self {
            model: 0,
            place: Affine3A::IDENTITY,
            tint: [255; 4],
            wear: Wear::default(),
            sway: 0.,
            maps: u8::MAX,
        }
    }
}

impl Placement {
    /// Quanto cada metro de altura sobre a origem, ao quadrado, anda no vento.
    fn bend(&self, model: &Model) -> f32 {
        let height = model.high.y * self.place.matrix3.x_axis.length();
        if height > 0. {
            self.sway / (height * height)
        } else {
            0.
        }
    }
}

/// Quanto do cenário cabe na memória ao mesmo tempo.
#[derive(Clone, Copy, Debug)]
pub struct Crowding {
    /// Modelos carregados, em cena ou não.
    pub models: u32,
    pub placements: u32,
    /// Lotes: dois por trecho de material de cada nível de cada modelo em cena.
    pub batches: u32,
    /// Lugares para cópias em cada lista: a soma, por modelo, dos objetos vezes
    /// os lotes.
    pub copies: u32,
}

/// Lista de lotes que um passo desenha. Espelha as constantes de cull.wgsl.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum List {
    /// O que já se via no quadro anterior.
    Early,
    /// O que apareceu agora.
    Late,
    /// Tudo que a câmera vê.
    Main,
    /// Mapa de sombra, pelo número da vista.
    Shadow(usize),
}

impl List {
    fn index(self) -> u32 {
        match self {
            Self::Early => 0,
            Self::Late => 1,
            Self::Main => 2,
            Self::Shadow(view) => 2 + view as u32,
        }
    }
    fn view(self) -> usize {
        match self {
            Self::Shadow(view) => view,
            _ => 0,
        }
    }
}

/// Espelham as estruturas de cull.wgsl.
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
#[repr(C)]
struct Shape {
    low: [f32; 3],
    first_level: u32,
    high: [f32; 3],
    levels: u32,
}
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
#[repr(C)]
struct Step {
    error: f32,
    first_batch: u32,
    parts: u32,
    split: u32,
}
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
#[repr(C)]
struct Bounds {
    low: [f32; 4],
    high: [f32; 4],
}
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
#[repr(C)]
pub(super) struct Batch {
    pub indices: u32,
    pub copies: u32,
    pub first_index: u32,
    pub base_vertex: i32,
    pub first_copy: u32,
}
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
#[repr(C)]
struct Eye {
    matrix: [[f32; 4]; 4],
    eye: [f32; 3],
    scale: f32,
    dt: f32,
    objects: u32,
    batches: u32,
    list: u32,
    texel: f32,
    map: i32,
    lawn: f32,
    slack: f32,
}

struct Sector {
    slots: Range<u32>,
    /// Caixa que contém tudo o que há nele.
    low: Vec3,
    high: Vec3,
    /// Do ponto mais baixo ao mais alto. A caixa de cima sai de esferas e passa muito deles.
    rise: [f32; 2],
    models: Vec<Present>,
}

/// Se uma caixa aparece num mapa em projeção paralela, a qualquer distância da luz.
pub fn meets([low, high]: [Vec3; 2], map: Mat4) -> bool {
    let at = map * ((low + high) * 0.5).extend(1.);
    let half = (high - low) * 0.5;
    let half = [0, 1].map(|axis| map.row(axis).xyz().abs().dot(half));
    (at.xy().abs() - Vec2::from(half)).max_element() <= 1.
}

impl Sector {
    /// Distâncias entre as quais está cada ponto do setor.
    fn away(&self, eye: Vec3) -> [f32; 2] {
        let outside = (self.low - eye).max(eye - self.high).max(Vec3::ZERO);
        let across = (self.low - eye).abs().max((self.high - eye).abs());
        [outside.length(), across.length()]
    }
}

/// As cópias de um modelo num setor, de um mesmo `Placement::maps`: é dele que depende a
/// folga do nível, e a conta daqui tem de ser a da placa.
struct Present {
    model: u32,
    maps: u8,
    count: u32,
    /// Menor e maior escala entre elas.
    scales: [f32; 2],
    /// Um bit para cada nível em que alguma pode estar, neste trecho de `HOLD`
    /// segundos e no anterior. Quem está em passagem ainda mostra um nível que a
    /// distância já não pede.
    levels: [u16; 2],
}

/// Mais que uma passagem inteira.
const HOLD: f32 = FADE * 2.;
/// Espelham as constantes de cull.wgsl.
pub(super) const SMALLEST: f32 = 1.;
/// Das plantas, as que só entram nos mapas mais finos do sol. A relva rasteira o nível
/// gráfico encurta. O mato esconde alguém, e nenhum nível o muda.
pub(super) const LAWN: u8 = 1;
pub(super) const COVER: u8 = 2;
const PENUMBRA: f32 = 0.0046;
/// A conta da placa e a daqui não arredondam igual.
const ROUNDING: f32 = 0.001;

/// Um bit para cada nível de `first` a `last`.
fn bits(first: usize, last: usize) -> u16 {
    (u16::MAX << first) & (u16::MAX >> (15 - last))
}

impl Present {
    /// Níveis em que as cópias podem estar, para a câmera, a distâncias entre `near`
    /// e `far`.
    fn update(&mut self, errors: &[f32], scale: f32, [near, far]: [f32; 2], turn: bool) {
        if turn {
            self.levels = [0, self.levels[0]];
        }
        let [least, most] = self.scales;
        let nearest = scale * most / near.max(0.1) * (1. + ROUNDING);
        let farthest = scale * least / far.max(0.1) * (1. - ROUNDING);
        // Exigente com todos os níveis, e com nenhum.
        let (first, last) = (choose(errors, nearest, 0), choose(errors, farthest, 15));
        self.levels[0] |= bits(first, last);
    }

    /// Níveis em que as cópias podem estar numa vista que alcança o setor. `texels` são
    /// os de `View::texels` nele.
    fn shown(&self, model: &Model, view: &View, [finest, widest]: [f32; 2]) -> u16 {
        let levels = self.levels[0] | self.levels[1];
        let [least, most] = self.scales;
        if view.texel == 0. {
            return levels;
        }
        let small = model.low.distance(model.high) * most * (1. + ROUNDING) < finest;
        if small || view.map.is_some_and(|map| map >= self.maps) {
            return 0;
        }
        let height = model.high.y - model.low.y;
        let simplest = |scale: f32, texel: f32| {
            let soft = (texel * BLUR).max(height * scale * PENUMBRA);
            blurred(&model.errors, soft / scale, 0)
        };
        // O mapa mostra o nível da câmera ou o mais simples que lhe basta, o que for
        // mais adiante.
        let first = simplest(most, finest * (1. - ROUNDING));
        let enough = bits(first, simplest(least, widest * (1. + ROUNDING)));
        let above = |level: usize| u16::MAX << level;
        levels & above(first) | enough & above(levels.trailing_zeros() as usize)
    }
}

/// O que a CPU precisa saber de um lote para desenhá-lo.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct Lot {
    kind: Kind,
    fading: bool,
    look: u32,
    model: u32,
    level: u8,
    batch: u32,
    /// Número do material no estêncil. Quem tem zero pinta a própria cor.
    mark: u8,
}

pub(super) struct World {
    limits: Crowding,
    slots: Ranges,
    /// Um além do último lugar ocupado.
    end: u32,
    sectors: Vec<Option<Sector>>,
    /// Objetos em cena de cada modelo.
    counts: Vec<u32>,
    lots: Vec<Lot>,
    stale: bool,
    /// Por modelo e vista, um bit para cada nível que ela pode mostrar.
    shown: Vec<u16>,
    /// Segundos do trecho atual de `Present::levels`.
    held: f32,
    lists: u32,
    shapes: Buffer,
    steps: Buffer,
    bounds: Buffer,
    states: Buffer,
    /// Lotes zerados, copiados sobre `batches` a cada quadro. O contorno lê daqui onde o
    /// trecho começa.
    empty: Buffer,
    pub batches: Buffer,
    pub entries: Buffer,
    eyes: Buffer,
    tables: BindGroup,
    seen: BindGroupLayout,
    base: ComputePipeline,
    halve: ComputePipeline,
    early: ComputePipeline,
    late: ComputePipeline,
    shadow: ComputePipeline,
}

/// Pirâmide da profundidade mais distante de um alvo, que diz o que está tapado.
/// Vive junto com ele.
pub(super) struct Watch {
    levels: Vec<(BindGroup, [u32; 2])>,
    /// O que `late` lê.
    view: BindGroup,
}

fn layout_entry(binding: u32, ty: BindingType) -> BindGroupLayoutEntry {
    BindGroupLayoutEntry {
        binding,
        visibility: ShaderStages::COMPUTE,
        ty,
        count: None,
    }
}

impl World {
    /// Os objetos do cenário ocupam o começo de `objects`.
    pub fn new(device: &Device, objects: &Buffer, limits: Crowding, views: u32) -> Self {
        let lists = views + 2;
        let buffer = |label, bytes: u64, usage| {
            device.create_buffer(&BufferDescriptor {
                label: Some(label),
                size: bytes.max(64),
                usage: usage | BufferUsages::COPY_DST | BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            })
        };
        let storage = BufferUsages::STORAGE;
        let batches = u64::from(limits.batches);
        let all = batches * u64::from(lists) * size_of::<Batch>() as u64;
        let shapes = u64::from(limits.models) * size_of::<Shape>() as u64;
        let shapes = buffer("Modelos", shapes, storage);
        let steps = buffer("Níveis", batches / 2 * size_of::<Step>() as u64, storage);
        let bounds = batches / 2 * size_of::<Bounds>() as u64;
        let bounds = buffer("Caixas dos trechos", bounds, storage);
        let states = buffer("Detalhe", u64::from(limits.placements) * 4, storage);
        let empty = buffer("Lotes vazios", all, BufferUsages::VERTEX);
        let filled = buffer("Lotes", all, storage | BufferUsages::INDIRECT);
        let entries = buffer(
            "Cópias do cenário",
            u64::from(limits.copies) * u64::from(lists) * 4,
            storage | BufferUsages::VERTEX,
        );
        let eyes = buffer(
            "Cortes",
            u64::from(views * VIEW_STRIDE),
            BufferUsages::UNIFORM,
        );

        let table = |read_only| BindingType::Buffer {
            ty: BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: None,
        };
        let eye = BindingType::Buffer {
            ty: BufferBindingType::Uniform,
            has_dynamic_offset: true,
            min_binding_size: BufferSize::new(size_of::<Eye>() as u64),
        };
        let tables_layout = device.create_bind_group_layout(&BindGroupLayoutDescriptor {
            label: Some("Corte"),
            entries: &[
                layout_entry(0, table(true)),
                layout_entry(1, table(true)),
                layout_entry(2, table(true)),
                layout_entry(3, table(false)),
                layout_entry(4, table(false)),
                layout_entry(5, table(false)),
                layout_entry(6, eye),
                layout_entry(7, table(true)),
            ],
        });
        let bound = [
            objects.as_entire_binding(),
            shapes.as_entire_binding(),
            steps.as_entire_binding(),
            states.as_entire_binding(),
            filled.as_entire_binding(),
            entries.as_entire_binding(),
            BindingResource::Buffer(BufferBinding {
                buffer: &eyes,
                offset: 0,
                size: BufferSize::new(size_of::<Eye>() as u64),
            }),
            bounds.as_entire_binding(),
        ];
        let bound: Vec<_> = (0..)
            .zip(bound)
            .map(|(binding, resource)| BindGroupEntry { binding, resource })
            .collect();
        let tables = device.create_bind_group(&BindGroupDescriptor {
            label: Some("Corte"),
            layout: &tables_layout,
            entries: &bound,
        });
        let seen = device.create_bind_group_layout(&BindGroupLayoutDescriptor {
            label: Some("Pirâmide"),
            entries: &[layout_entry(
                0,
                BindingType::Texture {
                    sample_type: TextureSampleType::Float { filterable: false },
                    view_dimension: TextureViewDimension::D2,
                    multisampled: false,
                },
            )],
        });
        let module = device.create_shader_module(include_wgsl!("cull.wgsl"));
        let compute = |entry: &'static str, groups: &[&BindGroupLayout]| {
            let layout = device.create_pipeline_layout(&PipelineLayoutDescriptor {
                label: Some(entry),
                bind_group_layouts: groups,
                push_constant_ranges: &[],
            });
            device.create_compute_pipeline(&ComputePipelineDescriptor {
                label: Some(entry),
                layout: Some(&layout),
                module: &module,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        let pyramid = device.create_shader_module(include_wgsl!("pyramid.wgsl"));
        let step = |entry: &'static str| {
            device.create_compute_pipeline(&ComputePipelineDescriptor {
                label: Some(entry),
                layout: None,
                module: &pyramid,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        Self {
            early: compute("early", &[&tables_layout]),
            late: compute("late", &[&tables_layout, &seen]),
            shadow: compute("shadow", &[&tables_layout]),
            base: step("base"),
            halve: step("halve"),
            limits,
            slots: Ranges::new(limits.placements),
            end: 0,
            sectors: Vec::new(),
            counts: Vec::new(),
            lots: Vec::new(),
            stale: false,
            shown: Vec::new(),
            held: 0.,
            lists,
            shapes,
            steps,
            bounds,
            states,
            empty,
            batches: filled,
            entries,
            eyes,
            tables,
            seen,
        }
    }

    /// Põe um setor em cena e devolve o número dele.
    pub fn insert(
        &mut self,
        queue: &Queue,
        objects: &Buffer,
        models: &[Model],
        placements: &[Placement],
    ) -> Result<usize, Full> {
        let mut counts = self.counts.clone();
        counts.resize(models.len(), 0);
        for placement in placements {
            counts[placement.model] += 1;
        }
        let (batches, copies) = needs(models, &counts);
        if models.len() as u32 > self.limits.models
            || batches > self.limits.batches
            || copies > self.limits.copies
        {
            return Err(Full);
        }
        let slots = self.slots.take(placements.len() as u32).ok_or(Full)?;
        self.counts = counts;
        self.stale = true;
        self.end = self.end.max(slots.end);

        let written: Vec<Object> = placements
            .iter()
            .map(|p| Object {
                model: (p.model as u32 + 1) | u32::from(p.maps) << 24,
                wear: p.wear.packed(),
                ..Object::new(p.place, p.bend(&models[p.model]).to_bits(), p.tint)
            })
            .collect();
        let offset = u64::from(slots.start);
        queue.write_buffer(objects, offset * 64, bytemuck::cast_slice(&written));
        let states = vec![0_u32; placements.len()];
        queue.write_buffer(&self.states, offset * 4, bytemuck::cast_slice(&states));

        let (mut low, mut high) = (Vec3::INFINITY, Vec3::NEG_INFINITY);
        let mut rise = [f32::INFINITY, f32::NEG_INFINITY];
        let mut present: Vec<Present> = Vec::new();
        for placement in placements {
            let model = &models[placement.model];
            let (center, radius, scale) = model.sphere(placement.place, &[]);
            let radius = radius + placement.sway;
            (low, high) = (low.min(center - radius), high.max(center + radius));
            let half = Vec3A::from(model.high - model.low) * 0.5;
            let tall = placement.place.matrix3.row(1).abs().dot(half) + placement.sway;
            rise = [rise[0].min(center.y - tall), rise[1].max(center.y + tall)];
            let model = placement.model as u32;
            let maps = placement.maps;
            let at = present
                .iter()
                .position(|p| (p.model, p.maps) == (model, maps));
            let at = at.unwrap_or_else(|| {
                present.push(Present {
                    model,
                    maps,
                    count: 0,
                    scales: [scale; 2],
                    levels: [0; 2],
                });
                present.len() - 1
            });
            let same = &mut present[at];
            same.count += 1;
            same.scales = [same.scales[0].min(scale), same.scales[1].max(scale)];
        }
        let sector = Sector {
            slots,
            low,
            high,
            rise,
            models: present,
        };
        let free = self.sectors.iter().position(Option::is_none);
        let index = free.unwrap_or(self.sectors.len());
        if index == self.sectors.len() {
            self.sectors.push(None);
        }
        self.sectors[index] = Some(sector);
        Ok(index)
    }

    pub fn remove(&mut self, queue: &Queue, objects: &Buffer, sector: usize) {
        let Some(gone) = self.sectors[sector].take() else {
            return;
        };
        for present in gone.models {
            self.counts[present.model as usize] -= present.count;
        }
        self.stale = true;
        let count = (gone.slots.end - gone.slots.start) as usize;
        let vacant = vec![Object::zeroed(); count];
        let offset = u64::from(gone.slots.start) * 64;
        queue.write_buffer(objects, offset, bytemuck::cast_slice(&vacant));
        self.slots.give(gone.slots);
        let ends = self.sectors.iter().flatten().map(|s| s.slots.end);
        self.end = ends.max().unwrap_or(0);
    }

    /// Do ponto mais baixo ao mais alto do que pode aparecer num mapa do sol.
    pub fn rise(&self, map: Mat4) -> [f32; 2] {
        let there = self.sectors.iter().flatten();
        let there = there.filter(|sector| meets([sector.low, sector.high], map));
        there.fold([f32::INFINITY, f32::NEG_INFINITY], |[low, high], s| {
            [low.min(s.rise[0]), high.max(s.rise[1])]
        })
    }

    /// Algum objeto em cena usa o modelo.
    pub fn uses(&self, model: usize) -> bool {
        self.counts.get(model).is_some_and(|&count| count > 0)
    }

    /// Refaz as tabelas quando a quantidade de cópias de algum modelo mudou.
    fn refresh(&mut self, queue: &Queue, models: &[Model], looks: &[Look]) {
        self.stale = false;
        self.lots.clear();
        let (mut shapes, mut steps, mut bounds) = (Vec::new(), Vec::new(), Vec::new());
        let mut batches: Vec<Batch> = Vec::new();
        let mut copies = 0;
        for (index, (model, &count)) in models.iter().zip(&self.counts).enumerate() {
            let used = count > 0;
            shapes.push(Shape {
                low: model.low.into(),
                first_level: steps.len() as u32,
                high: model.high.into(),
                levels: if used { model.levels.len() as u32 } else { 0 },
            });
            for (number, (level, error)) in (0..).zip(model.levels.iter().zip(&model.errors)) {
                if !used {
                    break;
                }
                steps.push(Step {
                    error: *error,
                    first_batch: batches.len() as u32,
                    parts: level.parts.len() as u32,
                    split: u32::from(level.split),
                });
                for part in &level.parts {
                    let [low, high] = part.bounds.map(|corner| corner.extend(0.).to_array());
                    bounds.push(Bounds { low, high });
                    for fading in [false, true] {
                        self.lots.push(Lot {
                            kind: looks[part.look as usize].kind,
                            fading,
                            look: part.look,
                            model: index as u32,
                            level: number,
                            batch: batches.len() as u32,
                            mark: 0,
                        });
                        batches.push(Batch {
                            indices: part.indices.end - part.indices.start,
                            copies: 0,
                            first_index: part.indices.start,
                            base_vertex: 0,
                            first_copy: copies,
                        });
                        copies += count;
                    }
                }
            }
        }
        self.lots.sort_unstable();
        // O estêncil tem 255 números. Além deles a cor sai do vértice, como em quem se mexe.
        let mut marked: Vec<u32> = Vec::new();
        for lot in &mut self.lots {
            if lot.kind.glass || lot.kind.crafted {
                continue;
            }
            let at = marked.iter().position(|&look| look == lot.look);
            let at = at.unwrap_or_else(|| {
                marked.push(lot.look);
                marked.len() - 1
            });
            lot.mark = u8::try_from(at + 1).unwrap_or(0);
        }
        queue.write_buffer(&self.shapes, 0, bytemuck::cast_slice(&shapes));
        queue.write_buffer(&self.steps, 0, bytemuck::cast_slice(&steps));
        queue.write_buffer(&self.bounds, 0, bytemuck::cast_slice(&bounds));
        for list in 0..self.lists {
            let shifted: Vec<Batch> = batches
                .iter()
                .map(|batch| Batch {
                    first_copy: batch.first_copy + list * self.limits.copies,
                    ..*batch
                })
                .collect();
            let offset = u64::from(list * self.limits.batches) * size_of::<Batch>() as u64;
            queue.write_buffer(&self.empty, offset, bytemuck::cast_slice(&shifted));
        }
    }

    /// Manda à placa o que muda a cada quadro.
    pub fn upload(
        &mut self,
        queue: &Queue,
        models: &[Model],
        looks: &[Look],
        (views, lens, moment): &(Vec<View>, Lens, Moment),
    ) {
        if self.stale {
            self.refresh(queue, models, looks);
        }
        self.held += moment.elapsed();
        let turn = self.held >= HOLD;
        if turn {
            self.held = 0.;
        }
        let across = self.lists as usize - 2;
        self.shown.clear();
        self.shown.resize(models.len() * across, 0);
        let still = |view: &&View| view.share != Share::Moving;
        let frustums: Vec<_> = (0..)
            .zip(views)
            .filter(|(_, view)| still(view))
            .map(|(at, view)| (at, view, Frustum::new(view.matrix)))
            .collect();
        for sector in self.sectors.iter_mut().flatten() {
            let away = sector.away(lens.eye);
            let (middle, reach) = (
                (sector.low + sector.high) * 0.5,
                sector.low.distance(sector.high) * 0.5,
            );
            let sighted: Vec<_> = frustums
                .iter()
                .filter(|(.., frustum)| frustum.reaches(sector.low, sector.high))
                .map(|&(at, view, _)| (at, view, view.texels(middle, reach)))
                .collect();
            for present in &mut sector.models {
                let index = present.model as usize;
                let model = &models[index];
                let slack = if present.maps == COVER {
                    1.
                } else {
                    lens.slack
                };
                let scale = lens.scale / slack;
                present.update(&model.errors, scale, away, turn);
                let width = model.low.distance(model.high) * present.scales[1];
                let small = width * scale / away[0].max(0.1) * (1. + ROUNDING) < SMALLEST;
                // A placa apaga cada touceira entre 0,87 e 1,18 do alcance.
                let mown = present.maps == LAWN && away[0] * 0.8 > lens.lawn;
                if small || mown {
                    continue;
                }
                for &(at, view, texels) in &sighted {
                    self.shown[index * across + at] |= present.shown(model, view, texels);
                }
            }
        }
        for (view, at) in views.iter().zip(0_u32..) {
            if view.share == Share::Moving {
                continue;
            }
            let eye = Eye {
                matrix: Mat4::to_cols_array_2d(&view.matrix),
                eye: lens.eye.into(),
                scale: lens.scale,
                dt: moment.elapsed(),
                objects: self.end,
                batches: self.limits.batches,
                list: List::Shadow(at as usize).index(),
                texel: view.texel,
                map: view.map.map_or(-1, i32::from),
                lawn: lens.lawn,
                slack: lens.slack,
            };
            let offset = u64::from(at * VIEW_STRIDE);
            queue.write_buffer(&self.eyes, offset, bytemuck::bytes_of(&eye));
        }
    }

    /// Esvazia as listas de tantas vistas, antes do passo de `cull`.
    pub fn clear(&self, encoder: &mut CommandEncoder, views: usize) {
        let list = u64::from(self.limits.batches) * size_of::<Batch>() as u64;
        let size = list * (views as u64 + u64::from(List::Main.index()));
        encoder.copy_buffer_to_buffer(&self.empty, 0, &self.batches, 0, size);
    }

    /// Atualiza os níveis de detalhe e monta as listas do que já se via e das
    /// sombras.
    pub fn cull(&self, pass: &mut ComputePass<'_>, views: &[View]) {
        for (view, shown) in (0..).zip(views) {
            if shown.share == Share::Moving {
                continue;
            }
            pass.set_pipeline(if view == 0 { &self.early } else { &self.shadow });
            pass.set_bind_group(0, &self.tables, &[view * VIEW_STRIDE]);
            pass.dispatch_workgroups(self.end.div_ceil(64), 1, 1);
        }
    }

    /// Troca a matriz da câmera sem refazer o corte.
    pub fn aim(&self, queue: &Queue, matrix: Mat4) {
        queue.write_buffer(&self.eyes, 0, bytemuck::bytes_of(&matrix.to_cols_array()));
    }

    /// Esvazia o que `occlude` enche: o mesmo quadro pode ser pintado mais de uma
    /// vez.
    pub fn forget(&self, encoder: &mut CommandEncoder) {
        let list = u64::from(self.limits.batches) * size_of::<Batch>() as u64;
        let first = u64::from(List::Late.index()) * list;
        encoder.copy_buffer_to_buffer(&self.empty, first, &self.batches, first, list * 2);
    }

    /// Depois do primeiro passo de profundidade: acha o que apareceu agora.
    pub fn occlude(&self, pass: &mut ComputePass<'_>, watch: &Watch) {
        for (i, (group, [width, height])) in watch.levels.iter().enumerate() {
            pass.set_pipeline(if i == 0 { &self.base } else { &self.halve });
            pass.set_bind_group(0, group, &[]);
            pass.dispatch_workgroups(width.div_ceil(8), height.div_ceil(8), 1);
        }
        pass.set_pipeline(&self.late);
        pass.set_bind_group(0, &self.tables, &[0]);
        pass.set_bind_group(1, &watch.view, &[]);
        pass.dispatch_workgroups(self.end.div_ceil(64), 1, 1);
    }

    /// Profundidade contra a qual o resto se esconde. Uma amostra por pixel.
    pub fn watch(&self, device: &Device, depth: &TextureView) -> Watch {
        let below = |n: u32| 1_u32 << n.max(1).ilog2();
        let full = depth.texture().size();
        let size = [full.width, full.height].map(below);
        let count = size[0].max(size[1]).ilog2() + 1;
        let texture = device.create_texture(&TextureDescriptor {
            label: Some("Pirâmide de profundidade"),
            size: Extent3d {
                width: size[0],
                height: size[1],
                depth_or_array_layers: 1,
            },
            mip_level_count: count,
            sample_count: 1,
            dimension: TextureDimension::D2,
            format: TextureFormat::R32Float,
            usage: TextureUsages::TEXTURE_BINDING | TextureUsages::STORAGE_BINDING,
            view_formats: &[],
        });
        let level = |n: u32| {
            texture.create_view(&TextureViewDescriptor {
                base_mip_level: n,
                mip_level_count: Some(1),
                ..Default::default()
            })
        };
        let levels = (0..count).map(|n| {
            let (step, source) = if n == 0 {
                (&self.base, (0, depth.clone()))
            } else {
                (&self.halve, (1, level(n - 1)))
            };
            let layout = step.get_bind_group_layout(0);
            let group = bind(device, &layout, &[(source.0, &source.1), (2, &level(n))]);
            (group, size.map(|side| (side >> n).max(1)))
        });
        let whole = texture.create_view(&Default::default());
        Watch {
            levels: levels.collect(),
            view: bind(device, &self.seen, &[(0, &whole)]),
        }
    }

    /// Lotes de uma lista que podem ter alguém, na ordem que troca menos de estado.
    fn due(&self, list: List) -> impl Iterator<Item = &Lot> {
        let across = self.lists as usize - 2;
        // Só o passo de profundidade desenha a trama da passagem.
        let fades = matches!(list, List::Early | List::Late);
        self.lots.iter().filter(move |lot| {
            let shown = self.shown[lot.model as usize * across + list.view()];
            shown >> lot.level & 1 == 1 && (fades || !lot.fading)
        })
    }

    /// Desenha uma lista. Os grupos de geometria já estão ligados.
    pub fn draw(
        &self,
        pass: &mut RenderPass<'_>,
        surfaces: &Surfaces,
        looks: &[Look],
        stage: Stage,
        list: List,
        material: u32,
    ) {
        pass.set_vertex_buffer(0, self.entries.slice(..));
        let size = size_of::<Batch>() as u64;
        let first = list.index() * self.limits.batches;
        let mut current: Option<(Kind, bool, u32)> = None;
        for lot in self.due(list) {
            let Some(pipeline) = surfaces.pipeline(stage, lot.kind, lot.fading) else {
                continue;
            };
            if stage == Stage::Solid && lot.mark > 0 {
                continue;
            }
            let state = (lot.kind, lot.fading, lot.look);
            if current != Some(state) {
                current = Some(state);
                pass.set_pipeline(pipeline);
                pass.set_bind_group(material, &looks[lot.look as usize].group, &[]);
                if stage == Stage::Outline {
                    pass.set_stencil_reference(lot.mark.into());
                }
            }
            if stage == Stage::Outline {
                let start = u64::from(lot.batch) * size + offset_of!(Batch, first_index) as u64;
                pass.set_vertex_buffer(1, self.empty.slice(start..start + 4));
            }
            pass.draw_indexed_indirect(&self.batches, u64::from(first + lot.batch) * size);
        }
        // Quem vem depois não é do cenário.
        if stage == Stage::Outline {
            pass.set_stencil_reference(0);
        }
    }

    /// Pinta o cenário com textura, um material de cada vez, só nos pixels que o contorno
    /// anotou como dele. Pipeline e donos já estão ligados.
    pub fn resolve(&self, pass: &mut RenderPass<'_>, looks: &[Look], material: u32) {
        let mut current = 0;
        for lot in self.due(List::Main).filter(|lot| lot.mark > 0) {
            if lot.mark != current {
                current = lot.mark;
                pass.set_stencil_reference(lot.mark.into());
                pass.set_bind_group(material, &looks[lot.look as usize].group, &[]);
                pass.draw(0..3, 0..1);
            }
        }
    }
}

#[cfg(test)]
impl World {
    /// Quantos lotes uma lista desenha, e de quantos.
    pub fn drawn(&self, list: List) -> [usize; 2] {
        [self.due(list).count(), self.lots.len()]
    }

    /// Objeto, nível e passagem de tudo que uma lista desenha, em ordem.
    pub fn listed(
        &self,
        device: &Device,
        queue: &Queue,
        models: &[Model],
        list: List,
    ) -> Vec<(u32, usize, i8)> {
        use super::testing::read;
        let first = list.index() * self.limits.batches;
        let batches: Vec<Batch> = read(device, queue, &self.batches, first, self.limits.batches);
        let all = (self.entries.size() / 4) as u32;
        let entries: Vec<u32> = read(device, queue, &self.entries, 0, all);
        let mut listed = Vec::new();
        let due: Vec<_> = self.due(list).collect();
        for lot in &self.lots {
            let batch = batches[lot.batch as usize];
            // O lote que a CPU pula tem de estar vazio, ou fica um buraco na cena.
            assert!(batch.copies == 0 || due.contains(&lot), "{list:?} {lot:?}");
            let copies = batch.first_copy as usize..(batch.first_copy + batch.copies) as usize;
            let holds = |level: &super::Detail| {
                let mut parts = level.parts.iter();
                parts.any(|part| part.indices.start == batch.first_index)
            };
            let levels = &models[lot.model as usize].levels;
            let level = levels.iter().position(holds).unwrap();
            for entry in &entries[copies] {
                let fade = (entry >> 24) as u8 as i8;
                assert!(list == List::Main || lot.fading == (fade != 127));
                listed.push((entry & 0xff_ffff, level, fade));
            }
        }
        listed.sort_unstable();
        listed
    }
}

/// Lotes e lugares para cópias que uma quantidade de objetos por modelo pede.
fn needs(models: &[Model], counts: &[u32]) -> (u32, u32) {
    let mut total = (0, 0);
    for (model, count) in models.iter().zip(counts) {
        if *count > 0 {
            let parts: usize = model.levels.iter().map(|level| level.parts.len()).sum();
            total.0 += parts as u32 * 2;
            total.1 += parts as u32 * 2 * count;
        }
    }
    total
}

fn bind(device: &Device, layout: &BindGroupLayout, views: &[(u32, &TextureView)]) -> BindGroup {
    let entries: Vec<_> = views
        .iter()
        .map(|&(binding, view)| BindGroupEntry {
            binding,
            resource: BindingResource::TextureView(view),
        })
        .collect();
    device.create_bind_group(&BindGroupDescriptor {
        label: Some("Pirâmide"),
        layout,
        entries: &entries,
    })
}
