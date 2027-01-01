//! Lanternas e faróis: até seis focos, cada um com a sua camada de sombra.
//!
//! Quem segura uma lanterna balança até parado, e por isso nada fica guardado: a
//! camada se refaz do zero, só no pedaço que cai na tela. A mais próxima do olho anda
//! todo quadro e as outras, um sim e um não. Cada uma leva a matriz com que foi feita, e a
//! sombra continua certa entre dois desenhos.

use super::{
    DEPTH, Frame, Renderer, bind, depth_target, pipeline,
    sight::{Sight, Window},
    texture,
};
use crate::{
    casters::Casters,
    engine::{Stage, View},
    indirect::Indirect,
};
use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Vec3};
use std::{
    f32::consts::{PI, TAU},
    mem::offset_of,
};
use wgpu::{util::DeviceExt, *};

pub(super) const BEAMS: usize = 6;
/// Metros. Peça menor que isto não faz sombra que se note a três metros da lente.
pub(super) const DETAIL: f32 = 0.008;
const NEAR: f32 = 0.12;
const FAR: f32 = 32.;
/// Além disto o clarão é uma mancha na neblina, e a sombra dentro dele não se vê.
const SHADOWS: f32 = 48.;
/// Pontos em volta do pixel que `beam_visibility` lê, com o afastamento da face.
const READ: f32 = 20.;
/// Radianos que a câmera vira no quadro em que uma camada espera a vez.
const SPARE: f32 = 0.3;
/// O facho não chega longe a ponto de valer a conta da altura do que ilumina.
const ANY: [f32; 2] = [-1e3, 1e3];

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Kind {
    Torch,
    Headlight,
}

impl Kind {
    /// Tangente de meia abertura do mapa, na horizontal e na vertical.
    fn spread(self) -> [f32; 2] {
        match self {
            Self::Torch => [0.87; 2],
            Self::Headlight => [0.95, 0.42],
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Light {
    /// Quem a leva, para a camada continuar com ela de um quadro a outro.
    pub owner: u64,
    pub kind: Kind,
    pub at: Vec3,
    pub way: Vec3,
}

impl Light {
    /// Espelha beam_at em light.wgsl, menos o que a lanterna perde de perto: o rebote usa a luz
    /// inteira.
    fn shine(&self, p: Vec3) -> Vec3 {
        let step = |from: f32, to: f32, v: f32| {
            let t = ((v - from) / (to - from)).clamp(0., 1.);
            t * t * (3. - 2. * t)
        };
        let dir = p - self.at;
        match self.kind {
            Kind::Torch => {
                let a = dir.normalize_or(self.way).dot(self.way);
                let spot = 1.3 * step(0.955, 0.999, a)
                    + 0.8 * step(0.87, 0.985, a)
                    + 0.07 * step(0.45, 0.95, a);
                Vec3::new(1., 0.91, 0.72) * spot * 0.75 / (1. + 0.045 * dir.length_squared())
            }
            Kind::Headlight => {
                let ahead = self.way.x * dir.x + self.way.z * dir.z;
                if !(0. ..31.).contains(&ahead) {
                    return Vec3::ZERO;
                }
                let across = (dir.z * self.way.x - dir.x * self.way.z).abs();
                let high = (dir.y - self.way.y * ahead) * 2.2;
                let cone = (across - 0.3).max(0.).hypot(high) / (0.82 + ahead * 0.36);
                let beam = (1. - step(0.52, 1.08, cone)) * (1. - step(21., 31., ahead));
                Vec3::new(1., 0.85, 0.59) * beam * 2.5 / (1. + 0.018 * ahead * ahead)
            }
        }
    }

    fn matrix(&self) -> Mat4 {
        let [x, y] = self.kind.spread();
        let up = if self.way.y.abs() > 0.95 {
            Vec3::Z
        } else {
            Vec3::Y
        };
        Mat4::perspective_rh(2. * y.atan(), x / y, NEAR, FAR)
            * Mat4::look_to_rh(self.at, self.way, up)
    }
}

/// Espelha Beam em light.wgsl.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Beam {
    at: [f32; 4],
    way: [f32; 4],
    map: [[f32; 4]; 4],
    tile: [f32; 4],
    /// Centro da mancha de luz e a área dela, em metros quadrados sobre pi.
    spot: [f32; 4],
    face: [f32; 4],
    /// Luz devolvida e o cômodo da mancha.
    glow: [f32; 4],
}

/// A mancha que o foco acende no cenário, vista como uma lâmpada só: é dela que vem
/// a luz dentro da sombra e no resto do cômodo.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct Rebound {
    spot: Vec3,
    area: f32,
    face: Vec3,
    glow: Vec3,
}

impl Rebound {
    /// Treze raios bastam porque a mancha é larga e o quadro anterior os alisa.
    fn new(light: &Light, touch: impl Fn(Vec3, Vec3) -> Option<(Vec3, Vec3, Vec3)>) -> Self {
        const RINGS: [(usize, f32, f32); 3] = [(1, 0., 0.1), (6, 0.2, 0.3), (6, 0.45, 0.6)];
        let (right, up) = light.way.any_orthonormal_pair();
        let mut sum = Self::default();
        let (mut whole, mut dense, mut inner) = (0., 0., 0.);
        for (count, radius, outer) in RINGS {
            let share = PI * (outer * outer - inner * inner) / count as f32;
            inner = outer;
            for i in 0..count {
                let (s, c) = (TAU * (i as f32 + 0.5 * radius) / count as f32).sin_cos();
                let way = (light.way + (right * c + up * s) * radius).normalize();
                let Some((at, face, albedo)) = touch(light.at, light.at + way * 14.) else {
                    continue;
                };
                // O cosseno com que a face recebe cancela o que a área dela cresce.
                let far = at.distance_squared(light.at);
                let angle = share * way.dot(light.way).powi(3);
                let glow = albedo * light.shine(at) * angle * far / PI;
                let weight = glow.element_sum();
                sum.glow += glow;
                sum.spot += at * weight;
                sum.face += face * weight;
                dense += weight * weight * face.dot(-way).max(0.2) / (angle * far);
                whole += weight;
            }
        }
        if whole > 0. {
            sum.spot /= whole;
            // A área de um disco uniforme que devolvesse a mesma luz.
            sum.area = whole * whole / dense / PI;
            sum.face = sum.face.normalize_or(-light.way);
        }
        sum
    }

    fn toward(self, next: Self) -> Self {
        // Do escuro não há de onde vir: a mancha nasce no lugar certo.
        if self.glow == Vec3::ZERO {
            return next;
        }
        let face = if next.glow == Vec3::ZERO { self } else { next };
        const STEP: f32 = 0.3;
        Self {
            spot: self.spot.lerp(face.spot, STEP),
            area: self.area + (face.area - self.area) * STEP,
            face: self.face.lerp(face.face, STEP).normalize_or(face.face),
            glow: self.glow.lerp(next.glow, STEP),
        }
    }
}

struct Layer {
    target: TextureView,
    frame: Buffer,
    /// Para o que muda de forma e para o cenário fixo.
    group: BindGroup,
    fixed: BindGroup,
}

/// O que uma camada tem desenhado.
#[derive(Clone, Copy)]
struct Drawn {
    owner: u64,
    matrix: Mat4,
    /// Fração da camada em uso.
    scale: f32,
}

pub(super) struct Beams {
    layers: [Layer; BEAMS],
    drawn: [Option<Drawn>; BEAMS],
    rebounds: Vec<(u64, Rebound)>,
    round: usize,
    casters: Option<Casters>,
    casting: RenderPipeline,
    side: u32,
    pub whole: TextureView,
    pub uniforms: Buffer,
}

/// Uma folha por foco e a pilha delas, como a luz as lê.
fn sheets(device: &Device, side: u32) -> ([TextureView; BEAMS], TextureView) {
    let maps = texture(
        device,
        Extent3d {
            width: side,
            height: side,
            depth_or_array_layers: BEAMS as u32,
        },
        DEPTH,
        TextureUsages::TEXTURE_BINDING,
    );
    let sheets = std::array::from_fn(|layer| {
        maps.create_view(&TextureViewDescriptor {
            dimension: Some(TextureViewDimension::D2),
            base_array_layer: layer as u32,
            array_layer_count: Some(1),
            ..Default::default()
        })
    });
    (sheets, maps.create_view(&Default::default()))
}

/// Uma camada a desenhar neste quadro, com o número da vista dela na engine.
pub(super) struct Due {
    layer: usize,
    view: usize,
    /// A projeção do pedaço que se desenha.
    part: Mat4,
    window: Window,
}

impl Beams {
    pub fn new(
        device: &Device,
        shader: &ShaderModule,
        depth: &RenderPipeline,
        uniforms: &Frame,
        casters: Option<Casters>,
        side: u32,
    ) -> Self {
        let casting = pipeline(device, shader, None, "caster");
        let (sheets, whole) = sheets(device, side);
        let own = |pipeline: &RenderPipeline, frame: &Buffer| {
            let layout = pipeline.get_bind_group_layout(0);
            bind(device, &layout, &[(0, frame.as_entire_binding())])
        };
        let layers = sheets.map(|target| {
            let frame = device.create_buffer_init(&util::BufferInitDescriptor {
                label: Some("Mapa de foco"),
                contents: bytemuck::bytes_of(uniforms),
                usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
            });
            Layer {
                target,
                group: own(depth, &frame),
                fixed: own(&casting, &frame),
                frame,
            }
        });
        Self {
            layers,
            drawn: [None; BEAMS],
            rebounds: Vec::new(),
            round: 0,
            casters,
            casting,
            side,
            whole,
            uniforms: device.create_buffer(&BufferDescriptor {
                label: Some("Focos"),
                size: size_of::<[Beam; BEAMS]>() as u64,
                usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
        }
    }

    /// Troca o lado dos mapas. Os novos estão vazios, e cada foco refaz o seu.
    pub fn resize(&mut self, device: &Device, side: u32) {
        let (sheets, whole) = sheets(device, side);
        for (layer, target) in self.layers.iter_mut().zip(sheets) {
            layer.target = target;
        }
        self.drawn = [None; BEAMS];
        (self.whole, self.side) = (whole, side);
    }

    /// Dá uma camada a cada foco, do mais próximo ao mais distante, e diz quais se
    /// desenham neste quadro. Devolve também quantos focos há; o primeiro da lista
    /// que a luz lê é o mais próximo.
    pub fn plan(
        &mut self,
        queue: &Queue,
        lights: &mut Vec<Light>,
        sight: &Sight,
        indirect: &Indirect,
        day: f32,
        views: &mut Vec<View>,
    ) -> (Vec<Due>, usize) {
        self.round = self.round.wrapping_add(1);
        let eye = sight.eye;
        lights.sort_by(|a, b| {
            let far = |light: &Light| light.at.distance_squared(eye);
            far(a).total_cmp(&far(b))
        });
        lights.truncate(BEAMS);
        for drawn in &mut self.drawn {
            if drawn.is_some_and(|d| lights.iter().all(|light| light.owner != d.owner)) {
                *drawn = None;
            }
        }
        let rebounds = lights.iter().map(|light| {
            let last = self.rebounds.iter().find(|last| last.0 == light.owner);
            let now = Rebound::new(light, |from, to| indirect.touch(from, to));
            (light.owner, last.map_or(now, |last| last.1.toward(now)))
        });
        self.rebounds = rebounds.collect();
        // Cada mancha custa uma conta por pixel da tela. Ficam as duas que mais
        // clareiam em volta de quem olha, e a segunda some aos poucos conforme a
        // terceira a alcança. Na rua, de dia, o sol apaga todas.
        let mut patches: Vec<_> = self
            .rebounds
            .iter()
            .map(|(_, r)| {
                let home = indirect.room(r.spot + r.face * 0.25);
                let weight = r.glow.element_sum() / (1. + r.area + r.spot.distance_squared(eye));
                let sun = if home == 0 { 0.02 * day } else { 0. };
                (weight - 0.0003 - sun, home, *r)
            })
            .filter(|p| p.0 > 0.)
            .collect();
        patches.sort_by(|a, b| b.0.total_cmp(&a.0));
        let next = patches.get(2).map_or(0., |p| p.0);
        let mut beams = [Beam::zeroed(); BEAMS];
        let mut dues = Vec::new();
        for (rank, light) in lights.iter().enumerate() {
            let far = light.at.distance(eye);
            let owned = |d: &Option<Drawn>| d.is_some_and(|d| d.owner == light.owner);
            let known = self.drawn.iter().position(owned);
            let layer = known
                .or_else(|| self.drawn.iter().position(Option::is_none))
                .unwrap();
            let shadows = far < SHADOWS;
            let turn = known.is_none() || rank == 0 || (self.round + rank).is_multiple_of(2);
            let scale = match (rank, far) {
                (0..2, ..16.) => 1.,
                (_, ..24.) => 0.5,
                _ => 0.25,
            };
            let matrix = light.matrix();
            let side = (self.side as f32 * scale) as u32;
            let window = (shadows && turn).then(|| {
                let spare = if rank == 0 { 0. } else { SPARE };
                let window = sight.window(matrix, side, spare, READ, ANY);
                window.or(known.is_none().then_some(Window::whole(side)))
            });
            // Fora da tela a camada fica como estava, com a matriz com que foi feita.
            if let Some(window) = window.flatten() {
                let part = window.crop(matrix);
                self.drawn[layer] = Some(Drawn {
                    owner: light.owner,
                    matrix,
                    scale,
                });
                queue.write_buffer(
                    &self.layers[layer].frame,
                    offset_of!(Frame, light) as u64,
                    bytemuck::bytes_of(&part.to_cols_array()),
                );
                views.push(View {
                    matrix: part,
                    shadow: true,
                    ..Default::default()
                });
                dues.push(Due {
                    layer,
                    view: views.len() - 1,
                    part,
                    window,
                });
            }
            let kind = match light.kind {
                Kind::Torch => 0.,
                Kind::Headlight => 1.,
            };
            let drawn = self.drawn[layer].filter(|_| shadows);
            beams[rank] = Beam {
                at: light.at.extend(kind).to_array(),
                way: light.way.extend(layer as f32).to_array(),
                map: drawn.map_or(Mat4::ZERO, |d| d.matrix).to_cols_array_2d(),
                tile: drawn.map_or([0.; 4], |d| {
                    // Metros de um ponto a um metro da lente.
                    let point = light.kind.spread()[0] * 2. / (self.side as f32 * d.scale);
                    [d.scale, point, 1., 0.]
                }),
                ..Beam::zeroed()
            };
        }
        for (beam, (weight, home, r)) in beams.iter_mut().zip(patches.iter().take(2)) {
            let glow = r.glow * (1. - (next / weight).powi(2));
            beam.spot = r.spot.extend(r.area).to_array();
            beam.face = r.face.extend(0.).to_array();
            beam.glow = glow.extend(*home as f32).to_array();
        }
        queue.write_buffer(&self.uniforms, 0, bytemuck::cast_slice(&beams));
        (dues, lights.len())
    }
}

impl Renderer {
    /// Desenha uma camada que `Beams::plan` pediu.
    pub(super) fn draw_beam(&self, encoder: &mut CommandEncoder, due: &Due) {
        let layer = &self.beams.layers[due.layer];
        let mut pass = encoder.begin_render_pass(&RenderPassDescriptor {
            label: Some("Mapa de foco"),
            depth_stencil_attachment: Some(depth_target(&layer.target, 1.)),
            timestamp_writes: self.timed("focos"),
            ..Default::default()
        });
        due.window.open(&mut pass);
        if let Some(casters) = &self.beams.casters {
            pass.set_pipeline(&self.beams.casting);
            pass.set_bind_group(0, &layer.fixed, &[]);
            casters.draw(&mut pass, 0, due.part);
        }
        pass.set_pipeline(&self.room_depth);
        pass.set_bind_group(0, &layer.group, &[]);
        self.remade(&mut pass);
        self.engine.draw(&mut pass, Stage::Lamp, due.view);
    }
}

#[test]
fn a_torch_sees_what_it_points_at() {
    let at = Vec3::new(3., 1.4, -2.);
    for (kind, way) in [
        (Kind::Torch, Vec3::new(0.3, -0.2, -1.)),
        (Kind::Torch, Vec3::NEG_Y),
        (Kind::Headlight, Vec3::new(1., -0.075, 0.)),
    ] {
        let light = Light {
            owner: 1,
            kind,
            at,
            way: way.normalize(),
        };
        let seen = light.matrix().project_point3(at + light.way * 5.);
        assert!(seen.truncate().length() < 1e-4, "{seen}");
        assert!((0. ..1.).contains(&seen.z));
    }
}

#[test]
fn the_wall_ahead_gives_part_of_the_light_back() {
    let light = Light {
        owner: 1,
        kind: Kind::Torch,
        at: Vec3::ZERO,
        way: Vec3::NEG_Z,
    };
    // Parede branca a três metros.
    let wall = |from: Vec3, to: Vec3| {
        let way = to - from;
        (way.z < 0.).then(|| (from + way * (-3. / way.z), Vec3::Z, Vec3::ONE))
    };
    let back = Rebound::new(&light, wall);
    assert!(
        back.spot.distance(Vec3::new(0., 0., -3.)) < 0.05,
        "{back:?}"
    );
    assert!(back.face.dot(Vec3::Z) > 0.99);
    // Menos que o foco e mais que nada, a um metro da mancha.
    let near = back.glow.x / (1. + back.area);
    assert!((0.02..0.5).contains(&near), "{back:?}");
    let dark = Rebound::new(&light, |_, _| None);
    assert_eq!(dark.glow, Vec3::ZERO);
}
