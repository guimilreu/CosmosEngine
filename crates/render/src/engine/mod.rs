//! Malhas com textura própria, pele e muitas cópias.
//!
//! Os arquivos entram por `stream`, que lê em segundo plano, ou de uma vez por
//! `load`. Um quadro: `begin` com as vistas, `add` para cada objeto em movimento,
//! `prepare`, o passo de profundidade com `draw(Stage::Outline)`, `occlude`,
//! outro com `draw_late`, e nos passos de cor `draw` e `resolve`. As sombras podem vir
//! em qualquer ponto depois de `prepare`. Da profundidade em diante o mesmo quadro
//! pode ser pintado de novo, com outra matriz dada a `aim`. A engine não cria
//! passo de desenho, alvo nem luz.

mod dent;
mod lod;
mod movers;
mod pool;
mod skin;
pub mod stream;
mod surface;
#[cfg(test)]
pub mod testing;
#[cfg(test)]
mod tests;
mod upload;
mod world;

pub use dent::{Dent, Grid, faced};
pub use lod::Lens;
pub use movers::{Moment, Mover, Share, Trail, View, Wear};
pub use pool::{Capacity, Pool, Slice};
pub use surface::{Lighting, MARK, OWNER, Stage, Surfaces, Target, Texts};
pub use upload::{Loaded, Upload, cut};
pub use world::{Crowding, Placement, meets};

use bytemuck::{Pod, Zeroable};
use cosmos_animation::Transform;
use cosmos_assets::{Catalog, Geometry, Lod, Mesh, Skin, from_rows, rows};
use glam::{Affine3A, Mat4, Vec3, Vec3A, Vec4};
use movers::{Movers, Past};
use pool::Ranges;
use std::ops::Range;
use wgpu::*;
use world::{List, World};

/// `scene_light` com a luz do jogo. Vai depois do texto de light.wgsl em
/// `Lighting::source`.
pub const LIT: &str = include_str!("lit.wgsl");

/// Compila um sombreador nosso. O naga conta as voltas de todo laço, para o que vem de
/// fora não travar a placa, e esse contador impede o compilador dela de abri-los.
pub fn shader(device: &Device, desc: ShaderModuleDescriptor<'_>) -> ShaderModule {
    let checks = ShaderRuntimeChecks {
        force_loop_bounding: false,
        ..ShaderRuntimeChecks::checked()
    };
    // SAFETY: nossos laços são `for` com contador próprio e limite que não muda dentro
    // deles, o que `loops_end_by_construction` confere. O acesso fora de um buffer
    // continua vigiado.
    unsafe { device.create_shader_module_trusted(desc, checks) }
}

/// Distância entre as matrizes de duas vistas: o alinhamento que toda placa
/// aceita.
const VIEW_STRIDE: u32 = 256;

/// Juntas que puxam um vértice, no máximo que o formato aceita.
const MOST_INFLUENCES: u32 = 8;

/// Lugar reservado na placa. O que muda a cada quadro é teto; o que se carrega
/// soma-se com `admit`, dos próprios arquivos.
#[derive(Clone, Copy, Debug)]
pub struct Limits {
    pub geometry: Capacity,
    pub world: Crowding,
    /// Objetos em movimento por quadro. Quem troca de nível conta duas vezes.
    pub movers: u32,
    /// Juntas por quadro, somados todos os personagens.
    pub joints: u32,
    /// Pontos das grades de amassado por quadro.
    pub dents: u32,
    pub views: u32,
    /// Lado da maior textura que sobe. As maiores sobem a partir do nível que cabe.
    pub textures: u32,
}

impl Limits {
    /// Reserva lugar para um arquivo e para `copies[malha]` cópias paradas de cada
    /// malha dele.
    pub fn admit(&mut self, catalog: &Catalog, copies: &[u32]) {
        self.world.models += catalog.meshes.len() as u32;
        for (i, mesh) in catalog.meshes.iter().enumerate() {
            let vertices: u32 = mesh.lods.iter().map(|lod| lod.vertices).sum();
            self.geometry.vertices += vertices;
            self.geometry.indices += mesh.lods.iter().map(|lod| lod.indices).sum::<u32>();
            if mesh.skin.is_some() {
                self.geometry.influences += vertices * MOST_INFLUENCES;
            }
            let count = copies.get(i).copied().unwrap_or(0);
            if count > 0 {
                // Um nível tem no máximo um trecho por material, mais os pedaços de `cut`, que
                // nunca ficam abaixo da metade de `MOST`. Cada trecho tem dois lotes.
                let pieces = |lod: &Lod| lod.indices / 3 * 2 / upload::MOST as u32;
                let parts = mesh.lods.iter().map(pieces).sum::<u32>()
                    + (catalog.materials.len() * mesh.lods.len()) as u32;
                let batches = parts * 2;
                self.world.placements += count;
                self.world.batches += batches;
                self.world.copies += batches * count;
            }
        }
    }
}

/// Espelha `Sight` em geometry.wgsl.
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
#[repr(C)]
struct Sight {
    matrix: [f32; 16],
    now: f32,
    before: f32,
    movers: u32,
    pad: u32,
}

/// Espelha `Object` em geometry.wgsl.
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
#[repr(C)]
struct Object {
    place: [f32; 12],
    /// Distância até a pele em quem se move; no cenário, quanto o vento o verga.
    shift: u32,
    tint: [u8; 4],
    model: u32,
    wear: u32,
}

/// O que a engine guarda junto com os alvos de uma imagem.
pub struct Watch {
    depth: world::Watch,
    owners: BindGroup,
}

/// Não coube nos buffers de geometria.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Full;

pub struct Engine {
    pool: Pool,
    surfaces: Surfaces,
    looks: Vec<surface::Look>,
    models: Vec<Model>,
    look_space: Ranges,
    model_space: Ranges,
    /// Material dos lugares sem dono: guarda a vez sem segurar textura.
    vacant: surface::Look,
    objects: Buffer,
    pasts: Buffer,
    views: Buffer,
    geometry: BindGroup,
    /// Primeiro lugar de objeto em movimento.
    moving: u32,
    /// `Limits::textures`.
    textures: u32,
    movers: Movers,
    world: World,
    frame: (Vec<View>, Lens, Moment),
}

/// Malha na memória da placa.
#[derive(Default)]
struct Model {
    low: Vec3,
    high: Vec3,
    skin: Option<Skin>,
    /// Meio e metade dos lados da caixa do que cada junta puxa, no espaço dela.
    pulls: Vec<(u16, [Vec3A; 2])>,
    errors: Vec<f32>,
    levels: Vec<Detail>,
}

struct Detail {
    slice: Slice,
    parts: Vec<Part>,
    /// Grande a ponto de valer escolher trecho por trecho o que se desenha.
    split: bool,
}

/// Trecho dos índices com um material.
struct Part {
    look: u32,
    indices: Range<u32>,
    /// Cantos da caixa dele, só em nível com `split`.
    bounds: [Vec3A; 2],
}

impl Object {
    fn new(place: Affine3A, shift: u32, tint: [u8; 4]) -> Self {
        Self {
            place: rows(place),
            shift,
            tint,
            model: 0,
            wear: 0,
        }
    }
}

impl Model {
    fn new(mesh: &Mesh, finest: &Geometry, levels: Vec<Detail>) -> Self {
        Self {
            low: mesh.low.into(),
            high: mesh.high.into(),
            pulls: mesh
                .skin
                .as_ref()
                .map_or_else(Vec::new, |skin| pulls(skin, finest)),
            skin: mesh.skin.clone(),
            errors: mesh.lods.iter().map(|lod| lod.error).collect(),
            levels,
        }
    }

    /// Esfera no mundo que contém a malha, e a escala do objeto. Sem juntas, a
    /// pose é a da modelagem.
    fn sphere(&self, place: Affine3A, joints: &[Transform]) -> (Vec3, f32, f32) {
        let (mut low, mut high) = (Vec3A::from(self.low), Vec3A::from(self.high));
        if !(self.pulls.is_empty() || joints.is_empty()) {
            // Cada vértice é média de pontos presos às juntas, e por isso nunca sai da
            // caixa que envolve as delas.
            (low, high) = (Vec3A::INFINITY, Vec3A::NEG_INFINITY);
            for &(joint, [middle, half]) in &self.pulls {
                let joint = joints[usize::from(joint)].affine();
                let middle = joint.transform_point3a(middle);
                let half = joint.matrix3.abs() * half;
                (low, high) = (low.min(middle - half), high.max(middle + half));
            }
        }
        let radius = low.distance(high) * 0.5;
        let scale = place.matrix3.x_axis.length();
        let center = place.transform_point3a((low + high) * 0.5);
        (center.into(), radius * scale, scale)
    }
}

fn pulls(skin: &Skin, geometry: &Geometry) -> Vec<(u16, [Vec3A; 2])> {
    let bind: Vec<Affine3A> = skin.inverse_bind.iter().map(from_rows).collect();
    let mut boxes = vec![[Vec3A::INFINITY, Vec3A::NEG_INFINITY]; bind.len()];
    let sets = geometry.influences.chunks_exact(geometry.reach as usize);
    for (at, set) in geometry.positions.iter().zip(sets) {
        for pull in set.iter().filter(|pull| pull.weight > 0) {
            let joint = usize::from(pull.joint);
            let at = bind[joint].transform_point3a(Vec3A::from(*at));
            let [low, high] = &mut boxes[joint];
            (*low, *high) = (low.min(at), high.max(at));
        }
    }
    let boxes = skin.joints.iter().zip(boxes);
    let used = boxes.filter(|(_, [low, high])| low.x <= high.x);
    used.map(|(&joint, [low, high])| (joint, [(low + high) * 0.5, (high - low) * 0.5]))
        .collect()
}

/// Uma das vistas do buffer, escolhida na hora de ligar.
fn sight(views: &Buffer) -> BindingResource<'_> {
    BindingResource::Buffer(BufferBinding {
        buffer: views,
        offset: 0,
        size: BufferSize::new(size_of::<Sight>() as u64),
    })
}

impl Engine {
    pub fn new(device: &Device, limits: Limits, surfaces: Surfaces) -> Self {
        let pool = Pool::new(device, limits.geometry);
        let buffer = |label, size: u64, usage| {
            device.create_buffer(&BufferDescriptor {
                label: Some(label),
                size,
                usage: usage | BufferUsages::COPY_DST | BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            })
        };
        let objects = buffer(
            "Objetos",
            u64::from(limits.world.placements + limits.movers) * size_of::<Object>() as u64,
            BufferUsages::STORAGE,
        );
        let pasts = buffer(
            "Objetos no quadro anterior",
            u64::from(limits.movers) * size_of::<Past>() as u64,
            BufferUsages::STORAGE,
        );
        let views = buffer(
            "Vistas",
            u64::from(limits.views * VIEW_STRIDE),
            BufferUsages::UNIFORM,
        );
        let bound = [
            pool.positions.as_entire_binding(),
            pool.frames.as_entire_binding(),
            pool.paints.as_entire_binding(),
            objects.as_entire_binding(),
            sight(&views),
            pasts.as_entire_binding(),
        ];
        let entries: Vec<_> = (0..)
            .zip(bound)
            .map(|(binding, resource)| BindGroupEntry { binding, resource })
            .collect();
        let geometry = device.create_bind_group(&BindGroupDescriptor {
            label: Some("Geometria"),
            layout: &surfaces.geometry,
            entries: &entries,
        });
        let first = limits.world.placements;
        let moving = first..first + limits.movers;
        Self {
            movers: Movers::new(device, &pool, moving, [limits.joints, limits.dents]),
            world: World::new(device, &objects, limits.world, limits.views),
            frame: (
                Vec::new(),
                Lens::new(Vec3::ZERO, 1., 1.),
                Default::default(),
            ),
            moving: first,
            textures: limits.textures,
            pool,
            vacant: surfaces.look(device, &Default::default(), &[]),
            surfaces,
            looks: Vec::new(),
            models: Vec::new(),
            look_space: Ranges::new(u32::MAX),
            model_space: Ranges::new(u32::MAX),
            objects,
            pasts,
            views,
            geometry,
        }
    }

    /// Troca quem pinta as superfícies. O que já está na placa serve às novas: os moldes
    /// dos grupos são os mesmos.
    pub fn repaint(&mut self, surfaces: Surfaces) {
        self.surfaces = surfaces;
    }

    /// Põe um setor do cenário em cena, com modelos já carregados.
    pub fn insert(&mut self, queue: &Queue, placements: &[Placement]) -> Result<usize, Full> {
        self.world
            .insert(queue, &self.objects, &self.models, placements)
    }

    /// Do ponto mais baixo ao mais alto do cenário que pode aparecer num mapa do sol.
    pub fn rise(&self, map: Mat4) -> [f32; 2] {
        self.world.rise(map)
    }

    /// Tira de cena o setor que `insert` numerou.
    pub fn remove(&mut self, queue: &Queue, sector: usize) {
        self.world.remove(queue, &self.objects, sector);
    }

    /// O que `occlude` e `resolve` leem dos alvos de `Stage::Outline`: a profundidade e o
    /// dono. Uma amostra por pixel, com `TEXTURE_BINDING`.
    pub fn watch(&self, device: &Device, depth: &TextureView, owners: &TextureView) -> Watch {
        let bound = [
            self.pool.positions.as_entire_binding(),
            self.pool.frames.as_entire_binding(),
            self.pool.paints.as_entire_binding(),
            self.objects.as_entire_binding(),
            sight(&self.views),
            self.pool.indices.as_entire_binding(),
            BindingResource::TextureView(owners),
        ];
        let entries: Vec<_> = [0, 1, 2, 3, 4, 6, 7]
            .into_iter()
            .zip(bound)
            .map(|(binding, resource)| BindGroupEntry { binding, resource })
            .collect();
        Watch {
            depth: self.world.watch(device, depth),
            owners: device.create_bind_group(&BindGroupDescriptor {
                label: Some("Donos"),
                layout: &self.surfaces.owned,
                entries: &entries,
            }),
        }
    }

    /// Começa um quadro. A vista 0 é a câmera e as outras, mapas de sombra. Os
    /// números das vistas em `draw` seguem esta ordem.
    pub fn begin(&mut self, queue: &Queue, views: &[View], lens: Lens, moment: Moment) {
        for (at, view) in (0..).zip(views) {
            let sight = Sight {
                matrix: view.matrix.to_cols_array(),
                now: moment.now,
                before: moment.before,
                movers: self.moving,
                pad: 0,
            };
            let offset = at * u64::from(VIEW_STRIDE);
            queue.write_buffer(&self.views, offset, bytemuck::bytes_of(&sight));
        }
        self.movers.begin(views, lens, moment.elapsed());
        self.frame = (views.to_vec(), lens, moment);
    }

    /// `trail` é a memória do objeto entre quadros.
    pub fn add(&mut self, mover: &Mover, trail: &mut Trail) {
        let model = &self.models[mover.model];
        self.movers.add(model, &self.looks, mover, trail);
    }

    /// Troca a matriz da câmera depois de `begin`, para um tremor menor que um
    /// pixel. O corte de `prepare` continua valendo.
    pub fn aim(&self, queue: &Queue, matrix: Mat4) {
        queue.write_buffer(&self.views, 0, bytemuck::bytes_of(&matrix.to_cols_array()));
        self.world.aim(queue, matrix);
    }

    /// Pele e corte, antes do primeiro passo que desenha.
    pub fn prepare(
        &mut self,
        queue: &Queue,
        encoder: &mut CommandEncoder,
        timestamps: Option<ComputePassTimestampWrites<'_>>,
    ) {
        self.movers.upload(queue, &self.objects, &self.pasts);
        self.world
            .upload(queue, &self.models, &self.looks, &self.frame);
        self.world.clear(encoder, self.frame.0.len());
        let mut pass = encoder.begin_compute_pass(&ComputePassDescriptor {
            label: Some("Pele e corte"),
            timestamp_writes: timestamps,
        });
        self.movers.skin(&mut pass);
        self.world.cull(&mut pass, &self.frame.0);
    }

    /// Depois do passo de profundidade: acha o que ele mostrou estar à vista.
    pub fn occlude(
        &self,
        encoder: &mut CommandEncoder,
        watch: &Watch,
        timestamps: Option<ComputePassTimestampWrites<'_>>,
    ) {
        self.world.forget(encoder);
        let mut pass = encoder.begin_compute_pass(&ComputePassDescriptor {
            label: Some("Oclusão"),
            timestamp_writes: timestamps,
        });
        self.world.occlude(&mut pass, &watch.depth);
    }

    /// Desenha o que a vista mostra. Troca pipeline, grupos e buffers do passo.
    /// Em `Stage::Solid` e `Stage::Glass`, os grupos 0 e 1 da luz já precisam
    /// estar ligados. `Stage::Outline` mostra só o que já se via no quadro
    /// anterior; o resto é de `draw_late`.
    pub fn draw(&self, pass: &mut RenderPass<'_>, stage: Stage, view: usize) {
        let material = self.bind(pass, stage, view);
        let list = match (stage, view) {
            (Stage::Outline, _) => List::Early,
            (_, 0) => List::Main,
            _ => List::Shadow(view),
        };
        let (surfaces, looks) = (&self.surfaces, &self.looks);
        self.movers
            .draw(pass, surfaces, looks, stage, view, material);
        self.world
            .draw(pass, surfaces, looks, stage, list, material);
    }

    /// Retângulos que quem se mexe ocupa numa vista de mapa do sol, na projeção dela.
    pub fn spots(&self, view: usize) -> impl Iterator<Item = Vec4> {
        let spots = self.movers.spots.iter();
        spots.filter_map(move |&(at, spot)| (at as usize == view).then_some(spot))
    }

    /// Pinta o cenário com textura a partir do que o contorno anotou em cada pixel. Vai no
    /// passo de `Stage::Solid`, com o estêncil do contorno e os grupos da luz ligados.
    pub fn resolve(&self, pass: &mut RenderPass<'_>, watch: &Watch) {
        pass.set_pipeline(&self.surfaces.resolve);
        pass.set_bind_group(2, &watch.owners, &[0]);
        self.world.resolve(pass, &self.looks, 3);
    }

    /// Segundo passo de profundidade, depois de `occlude`.
    pub fn draw_late(&self, pass: &mut RenderPass<'_>) {
        let material = self.bind(pass, Stage::Outline, 0);
        self.world.draw(
            pass,
            &self.surfaces,
            &self.looks,
            Stage::Outline,
            List::Late,
            material,
        );
    }

    /// Liga a geometria e devolve o número do grupo do material.
    fn bind(&self, pass: &mut RenderPass<'_>, stage: Stage, view: usize) -> u32 {
        let bare = matches!(stage, Stage::Shadow | Stage::Lamp);
        let first = if bare { 0 } else { 2 };
        pass.set_bind_group(first, &self.geometry, &[view as u32 * VIEW_STRIDE]);
        pass.set_index_buffer(self.pool.indices.slice(..), IndexFormat::Uint32);
        first + 1
    }

    /// Bytes de geometria reservados na placa.
    pub fn memory(&self) -> u64 {
        self.pool.size()
    }

    /// Vértices com pele no quadro atual.
    pub fn skinned(&self) -> u32 {
        self.movers.skinned()
    }
}
