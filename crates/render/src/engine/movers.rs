//! O que muda de lugar ou de pose a cada quadro: personagens, carros, portas.
//! A CPU escolhe o que aparece, porque são dezenas; o cenário, que são
//! milhares, passa por `world`.

use super::{
    Model, Object,
    dent::Dent,
    lod::{BLUR, Frustum, Lens, Level, blurred},
    pool::Pool,
    skin::Skinning,
    surface::{Kind, Look, Stage, Surfaces},
    world::SMALLEST,
};
use bytemuck::{Pod, Zeroable};
use cosmos_animation::Transform;
use cosmos_assets::rows;
use glam::{Affine3A, Mat4, Vec2, Vec3, Vec3Swizzles, Vec4, Vec4Swizzles, vec4};
use std::ops::Range;
use wgpu::*;

/// De onde se olha: a câmera ou um mapa de sombra.
#[derive(Clone, Copy, Debug, Default)]
pub struct View {
    pub matrix: Mat4,
    /// Sombra não mostra a passagem entre níveis de detalhe.
    pub shadow: bool,
    pub share: Share,
    /// Metros que um ponto do mapa cobre; em perspectiva, a um metro da lente. O
    /// cenário menor que isto não faz sombra nele, e o resto entra no nível que ele
    /// consegue mostrar. Com zero vale o nível da câmera.
    pub texel: f32,
    /// Lugar entre os mapas do sol, do mais fino ao mais largo. Quem não chega até
    /// ele, por `Placement::maps`, fica de fora.
    pub map: Option<u8>,
}

impl View {
    /// Metros que um ponto do mapa cobre onde uma esfera está, do menor ao maior.
    pub(super) fn texels(&self, center: Vec3, radius: f32) -> [f32; 2] {
        // Numa projeção paralela a distância à lente não entra, e W é sempre um.
        let away = self.matrix.row(3);
        let (middle, half) = (away.dot(center.extend(1.)), away.xyz().length() * radius);
        [middle - half, middle + half].map(|away| self.texel * away.max(0.))
    }

    /// Retângulo que uma esfera ocupa numa projeção paralela: canto de menor e de maior
    /// coordenada.
    fn spot(&self, center: Vec3, radius: f32) -> Vec4 {
        let at = self.matrix.transform_point3(center).xy();
        let half = [0, 1].map(|axis| self.matrix.row(axis).xyz().length() * radius);
        let half = Vec2::from(half);
        let (low, high) = (at - half, at + half);
        vec4(low.x, low.y, high.x, high.y)
    }
}

/// Que parte da cena uma vista mostra. Um mapa de sombra guarda a cidade parada e
/// recebe por cima, a cada quadro, só quem se mexe.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Share {
    #[default]
    Whole,
    /// O que `Engine::insert` pôs.
    Still,
    /// O que entra por `Engine::add`.
    Moving,
}

/// Instantes deste quadro e do anterior, em segundos do mundo. Iguais quando não
/// há quadro anterior com que comparar.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Moment {
    pub now: f32,
    pub before: f32,
}

impl Moment {
    /// Quanto as passagens de nível andam. Um engasgo não as faz saltar.
    pub(super) fn elapsed(self) -> f32 {
        (self.now - self.before).clamp(0., 0.1)
    }
}

/// O que se lembra de um objeto em movimento de um quadro para o outro: o nível
/// de detalhe e, para os vetores de movimento, onde ele estava.
#[derive(Clone, Copy, Debug, Default)]
pub struct Trail {
    pub(super) level: Level,
    last: Option<Shown>,
}

/// O máximo que o formato aceita.
const LEVELS: usize = 15;

#[derive(Clone, Copy, Debug)]
struct Shown {
    frame: u32,
    place: Affine3A,
    /// Distância até a pele de cada nível feito.
    shifts: [Option<u32>; LEVELS],
}

impl Trail {
    /// De quem já está no nível certo.
    pub fn settled(level: usize) -> Self {
        Self {
            level: Level::settled(level),
            last: None,
        }
    }
}

/// Espelha `Past` em geometry.wgsl.
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
#[repr(C)]
pub(super) struct Past {
    place: [f32; 12],
    shift: u32,
    pad: [u32; 3],
}

/// Um objeto em movimento neste quadro.
#[derive(Clone, Copy, Debug)]
pub struct Mover<'a> {
    pub model: usize,
    /// Só rotação, translação e escala uniforme.
    pub place: Affine3A,
    /// Juntas no espaço do modelo, como `Animator::model` devolve. Vazio desenha
    /// a pose da modelagem.
    pub joints: &'a [Transform],
    /// Só vale com juntas.
    pub dent: Option<&'a Dent>,
    /// Cor que multiplica o material. Onde ele tem mapa de desgaste, só a peça
    /// de cima, e o alfa clareia ou escurece o que não é roupa. Na peça desenhada pelo
    /// código, a cor para onde ela puxa, e o alfa diz quanto fica da própria.
    pub tint: [u8; 4],
    pub wear: Wear,
    /// Como em `Placement`.
    pub maps: u8,
}

impl Default for Mover<'_> {
    fn default() -> Self {
        Self {
            model: 0,
            place: Affine3A::IDENTITY,
            joints: &[],
            dent: None,
            tint: [255; 4],
            wear: Wear::default(),
            maps: u8::MAX,
        }
    }
}

/// O que os dias fizeram com um indivíduo, de 0 a 1, sobre `cosmos_assets::WEAR`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Wear {
    /// Cor linear da peça de baixo.
    pub lower: [f32; 3],
    pub dirt: f32,
    pub blood: f32,
    pub wound: f32,
    pub wet: f32,
}

impl Default for Wear {
    fn default() -> Self {
        Self {
            lower: [1.; 3],
            dirt: 0.,
            blood: 0.,
            wound: 0.,
            wet: 0.,
        }
    }
}

impl Wear {
    /// Cinco bits por quantidade e quatro por canal da cor, que vai pela raiz
    /// quadrada para os panos escuros não ficarem sem passos.
    pub(super) fn packed(self) -> u32 {
        let level = |v: f32, most: f32| (v.clamp(0., 1.) * most).round() as u32;
        let amounts = [self.dirt, self.blood, self.wound, self.wet];
        let amounts = amounts
            .iter()
            .rev()
            .fold(0, |sum, v| (sum << 5) | level(*v, 31.));
        let color = self.lower.iter().rev();
        let color = color.fold(0, |sum, v| (sum << 4) | level(v.max(0.).sqrt(), 15.));
        (color << 20) | amounts
    }
}

pub(super) struct Movers {
    skinning: Skinning,
    /// Objeto e passagem de nível de cada cópia desenhada.
    entries: Buffer,
    /// Primeiro lugar destes no buffer de objetos, e quantos cabem.
    first: u32,
    room: u32,
    /// Número da vista e o que ela enxerga.
    views: Vec<(u32, View, Frustum)>,
    /// Vista, nível e passagem de cada desenho do objeto que está entrando.
    shots: Vec<(u32, usize, i8)>,
    lens: Lens,
    dt: f32,
    /// Conta os quadros, para saber quem apareceu no anterior.
    frame: u32,
    placed: Vec<Object>,
    /// O mesmo objeto no quadro anterior, na mesma ordem.
    pasts: Vec<Past>,
    wanted: Vec<Wanted>,
    copies: Vec<u32>,
    draws: Vec<Draw>,
    /// Em cada vista de um mapa do sol, o retângulo que cada um ocupa.
    pub spots: Vec<(u32, Vec4)>,
}

/// Uma cópia de um trecho de malha numa vista. A ordem dos campos agrupa o que
/// sai num desenho só.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct Wanted {
    view: u32,
    kind: Kind,
    fading: bool,
    look: u32,
    first: u32,
    count: u32,
    entry: u32,
}

struct Draw {
    view: u32,
    fading: bool,
    look: u32,
    indices: Range<u32>,
    copies: Range<u32>,
}

impl Movers {
    /// `objects` é a faixa do buffer de objetos que é destes.
    pub fn new(
        device: &Device,
        pool: &Pool,
        objects: Range<u32>,
        [joints, dents]: [u32; 2],
    ) -> Self {
        let room = objects.end - objects.start;
        Self {
            skinning: Skinning::new(device, pool, joints, room, dents),
            entries: device.create_buffer(&BufferDescriptor {
                label: Some("Cópias em movimento"),
                size: u64::from(room) * 16 * 4,
                usage: BufferUsages::VERTEX | BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            first: objects.start,
            room,
            views: Vec::new(),
            shots: Vec::new(),
            lens: Lens::new(Default::default(), 1., 1.),
            dt: 0.,
            frame: 0,
            placed: Vec::new(),
            pasts: Vec::new(),
            wanted: Vec::new(),
            copies: Vec::new(),
            draws: Vec::new(),
            spots: Vec::new(),
        }
    }

    pub fn begin(&mut self, views: &[View], lens: Lens, dt: f32) {
        self.spots.clear();
        self.skinning.clear();
        self.placed.clear();
        self.pasts.clear();
        self.wanted.clear();
        self.views.clear();
        let moving = (0..)
            .zip(views)
            .filter(|(_, view)| view.share != Share::Still);
        self.views
            .extend(moving.map(|(at, view)| (at, *view, Frustum::new(view.matrix))));
        self.lens = lens;
        self.dt = dt;
        self.frame = self.frame.wrapping_add(1);
    }

    pub fn add(&mut self, model: &Model, looks: &[Look], who: &Mover, trail: &mut Trail) {
        let (center, radius, scale) = model.sphere(who.place, who.joints);
        let radius = radius + who.dent.map_or(0., |dent| dent.reach * scale);
        let size = self.lens.pixels_per_meter(center, radius) * scale;
        // Fora de vista também: ao entrar em cena o nível já é o certo.
        trail.level.update(&model.errors, size, self.dt);
        self.shots.clear();
        for (at, view, frustum) in &self.views {
            // Metros que um ponto da vista cobre onde ele está.
            let grain = if view.shadow {
                view.texels(center, radius)[0]
            } else {
                scale / size * SMALLEST
            };
            if view.map.is_some_and(|map| map >= who.maps)
                || radius * 2. < grain
                || !frustum.sees(center, radius)
            {
                continue;
            }
            if view.map.is_some() {
                self.spots.push((*at, view.spot(center, radius)));
            }
            if view.shadow {
                let soft = grain * BLUR / scale;
                let level = blurred(&model.errors, soft, trail.level.current);
                self.shots.push((*at, level, 127));
            } else {
                let shown = trail.level.shown();
                self.shots
                    .extend(shown.map(|(level, fade)| (*at, level, fade)));
            }
        }
        if self.shots.is_empty() {
            return;
        }
        let pose = match &model.skin {
            Some(skin) if !who.joints.is_empty() => {
                let Some(palette) = self.skinning.pose(skin, who.joints) else {
                    return;
                };
                let fold = who.dent.map(|dent| self.skinning.dent(dent));
                Some((palette, fold.unwrap_or_default()))
            }
            _ => None,
        };
        let last = trail.last.take();
        let last = last.filter(|last| last.frame.wrapping_add(1) == self.frame);
        let mut shown = Shown {
            frame: self.frame,
            place: who.place,
            shifts: [None; LEVELS],
        };
        let mut objects = [None; LEVELS];
        for &(view, level, fade) in &self.shots {
            let detail = &model.levels[level];
            let object = match objects[level] {
                Some(object) => object,
                None => {
                    if self.placed.len() == self.room as usize {
                        break;
                    }
                    let skinned =
                        pose.map(|(palette, fold)| self.skinning.add(&detail.slice, palette, fold));
                    let shift = match skinned {
                        Some(Some(shift)) => shift,
                        Some(None) => break,
                        None => 0,
                    };
                    // O nível que acabou de entrar não tem pele de antes: vai com a de
                    // agora, no lugar de antes.
                    let known = last.and_then(|last| last.shifts[level]);
                    self.pasts.push(Past {
                        place: rows(last.map_or(who.place, |last| last.place)),
                        shift: known.unwrap_or(shift),
                        pad: [0; 3],
                    });
                    let object = self.first + self.placed.len() as u32;
                    self.placed.push(Object {
                        wear: who.wear.packed(),
                        ..Object::new(who.place, shift, who.tint)
                    });
                    shown.shifts[level] = Some(shift);
                    *objects[level].insert(object)
                }
            };
            self.wanted.extend(detail.parts.iter().map(|part| Wanted {
                view,
                kind: looks[part.look as usize].kind,
                fading: fade != 127,
                look: part.look,
                first: part.indices.start,
                count: part.indices.end - part.indices.start,
                entry: object | u32::from(fade as u8) << 24,
            }));
        }
        trail.last = Some(shown);
    }

    /// Junta cópias iguais e manda tudo para a placa.
    pub fn upload(&mut self, queue: &Queue, objects: &Buffer, pasts: &Buffer) {
        self.wanted.sort_unstable();
        self.wanted
            .truncate((self.entries.size() / size_of::<u32>() as u64) as usize);
        self.copies.clear();
        self.copies.extend(self.wanted.iter().map(|w| w.entry));
        self.draws.clear();
        for (at, w) in (0..).zip(&self.wanted) {
            let indices = w.first..w.first + w.count;
            match self.draws.last_mut() {
                Some(last)
                    if (last.view, last.fading, last.look) == (w.view, w.fading, w.look)
                        && last.indices == indices =>
                {
                    last.copies.end = at + 1;
                }
                _ => self.draws.push(Draw {
                    view: w.view,
                    fading: w.fading,
                    look: w.look,
                    indices,
                    copies: at..at + 1,
                }),
            }
        }
        let offset = u64::from(self.first) * size_of::<Object>() as u64;
        queue.write_buffer(objects, offset, bytemuck::cast_slice(&self.placed));
        queue.write_buffer(pasts, 0, bytemuck::cast_slice(&self.pasts));
        queue.write_buffer(&self.entries, 0, bytemuck::cast_slice(&self.copies));
        self.skinning.upload(queue);
    }

    pub fn skin(&self, pass: &mut ComputePass<'_>) {
        self.skinning.run(pass);
    }

    /// Desenha uma vista. Os grupos de geometria já estão ligados.
    pub fn draw(
        &self,
        pass: &mut RenderPass<'_>,
        surfaces: &Surfaces,
        looks: &[Look],
        stage: Stage,
        view: usize,
        material: u32,
    ) {
        pass.set_vertex_buffer(0, self.entries.slice(..));
        if stage == Stage::Outline {
            // Só o cenário diz onde o trecho começa. O pipeline pede algo no lugar.
            pass.set_vertex_buffer(1, self.entries.slice(..4));
        }
        // Cada troca custa ao processador mais que o desenho. Onde o passo não lê a
        // textura serve o material do desenho anterior, se for do mesmo tipo: é por ele
        // que o contorno sabe o que balança no vento.
        let (mut set, mut worn) = (None, None);
        for draw in self.draws.iter().filter(|d| d.view as usize == view) {
            let look = &looks[draw.look as usize];
            let Some(pipeline) = surfaces.pipeline(stage, look.kind, draw.fading) else {
                continue;
            };
            let kind = Some((look.kind, draw.fading));
            let fresh = set != kind;
            if fresh {
                set = kind;
                pass.set_pipeline(pipeline);
            }
            let reads = Surfaces::reads(stage, look.kind, draw.fading);
            if fresh || reads && worn != Some(draw.look) {
                worn = Some(draw.look);
                pass.set_bind_group(material, &look.group, &[]);
            }
            pass.draw_indexed(draw.indices.clone(), 0, draw.copies.clone());
        }
    }

    pub fn skinned(&self) -> u32 {
        self.skinning.vertices()
    }
}
