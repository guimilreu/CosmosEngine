//! Sombra do sol em mapas em volta do olho, do mais fino ao mais largo.
//!
//! O que não anda fica guardado, e no máximo um mapa por quadro se refaz, em
//! rodízio. O vento das copas anda assim a 30 quadros por segundo perto do olho e a
//! 15 até vinte metros. Dali em diante bastam quatro: entre dois desenhos a ponta de
//! uma árvore anda menos de meio ponto do mapa, e o sol, menos ainda. Quem se mexe
//! entra por cima.
//!
//! Na vez de um mapa se refaz só o pedaço dele que cai na tela, com folga para a câmera
//! virar. O resto espera até um segundo, para nunca ficar velho a ponto de se notar.

use super::{
    DEPTH, Frame, Remade, Renderer, bind, depth_target, kept_depth, pipeline,
    sight::{Sight, Window},
    texture,
};
use crate::{
    casters::Casters,
    engine::{Engine, Share, Stage, View, meets},
    quality::Quality,
};
#[cfg(test)]
use glam::Quat;
use glam::{Mat4, Vec3, Vec4, Vec4Swizzles, vec4};
use std::mem::{offset_of, size_of_val};
use wgpu::{util::DeviceExt, *};

pub(super) const SUNS: usize = 4;
/// Metros do olho à borda de cada mapa.
pub(super) const SPANS: [f32; SUNS] = [7., 22., 64., 160.];
/// Quanto cada mapa alcança para os dois lados do olho na direção do sol, que
/// quando está baixo estica a sombra de um telhado por dezenas de metros.
const COLUMN: f32 = 200.;
/// O lado mais fino. As listas de quem faz sombra se montam uma vez, com ele, e num mapa
/// menor só levam sobra.
const FINEST: u32 = Quality::ULTRA.sun_side;
/// Recuo da sombra. Cresce com a inclinação da face vista da luz, e o limite evita
/// que uma parede quase paralela ao raio perca a sombra inteira. Está na unidade
/// da profundidade de cada mapa: um centímetro e meio na coluna do sol, menos que uma
/// lâmina de portão deixa passar.
pub(super) const SUN_BIAS: DepthBiasState = DepthBiasState {
    constant: 2,
    slope_scale: 1.75,
    clamp: 0.015 / (COLUMN * 2.),
};
/// Que mapa se refaz em cada quadro. `SUNS` é a vez de ninguém.
const TURNS: [usize; 16] = [0, 1, 0, SUNS, 0, 1, 0, 2, 0, 1, 0, SUNS, 0, 1, 0, 3];
/// De quantos em quantos quadros quem se mexe anda em cada mapa. Os dois largos só
/// se leem a mais de vinte metros.
const PACES: [usize; SUNS] = [1, 1, 2, 4];
/// Meio grau. Mais que isto entre dois quadros é o relógio que saltou.
const LEAP: f32 = 0.0088;
/// Quadros que o que está fora da tela espera para se refazer.
const WHOLE: usize = 64;
/// Quanto a câmera vira, em radianos, até um mapa ter de novo a vez. Vale para quem gira
/// a 360 graus por segundo nos dois finos, e a 130 nos largos.
const SPARE: [f32; SUNS] = [0.21, 0.3, 0.61, 0.61];
/// Pontos em volta do pixel que `sunlight` lê, com o afastamento da face.
const READ: f32 = 12.;
/// Metros que quem corre anda até a vez seguinte de cada mapa.
const STEP: [f32; SUNS] = [0.1, 0.25, 1., 1.];
/// Um pedaço maior que isto se refaz inteiro: a sobra já não paga a conta.
const MOST: f32 = 0.8;
/// Lugares de onde alguém saiu, por mapa. Os que passam disto viram um só.
const SPOTS: usize = 128;
/// Metros abaixo e acima do cenário em que ainda pode haver gente ou objeto solto.
const LOOSE: [f32; 2] = [0.5, 3.];

/// Metros que um ponto cobre num mapa com esse lado.
pub(super) fn texel(span: f32, side: u32) -> f32 {
    span * 2. / side as f32
}

/// O ponto de cada mapa e o lado das células dele, para `Casters::new`.
pub(super) fn cells() -> [[f32; 2]; SUNS] {
    SPANS.map(|span| [texel(span, FINEST), (span / 2.).max(4.)])
}

pub(super) struct Suns {
    maps: [Sun; SUNS],
    sheets: [Sheet; SUNS],
    side: u32,
    /// Todos, como a luz os lê.
    pub whole: TextureView,
    course: Course,
    /// Caixas da malha parada, sem o céu.
    ground: Vec<[Vec3; 2]>,
    casters: Option<Casters>,
    casting: RenderPipeline,
    depth: RenderPipeline,
    restore: RenderPipeline,
    blank: RenderPipeline,
    /// Onde quem se mexe está desenhado em cada mapa.
    stains: [Vec<Vec4>; SUNS],
    /// Retângulos a devolver neste quadro, `SPOTS` e mais dois por mapa.
    spots: Buffer,
}

struct Sun {
    frame: Buffer,
    /// Para o que muda de forma e para o cenário fixo.
    solid: BindGroup,
    fixed: BindGroup,
}

/// Onde um mapa se desenha.
struct Sheet {
    /// A cidade e as plantas.
    kept: TextureView,
    /// O mesmo com quem se mexe por cima.
    target: TextureView,
    restored: BindGroup,
}

/// As folhas dos quatro mapas e a pilha delas, como a luz as lê.
fn sheets(device: &Device, restore: &RenderPipeline, side: u32) -> ([Sheet; SUNS], TextureView) {
    let [kept, targets] = [(); 2].map(|()| {
        texture(
            device,
            Extent3d {
                width: side,
                height: side,
                depth_or_array_layers: SUNS as u32,
            },
            DEPTH,
            TextureUsages::TEXTURE_BINDING,
        )
    });
    let sheets = std::array::from_fn(|layer| {
        let layer = |all: &Texture| {
            all.create_view(&TextureViewDescriptor {
                dimension: Some(TextureViewDimension::D2),
                base_array_layer: layer as u32,
                array_layer_count: Some(1),
                ..Default::default()
            })
        };
        let kept = layer(&kept);
        Sheet {
            restored: bind(
                device,
                &restore.get_bind_group_layout(0),
                &[(0, BindingResource::TextureView(&kept))],
            ),
            kept,
            target: layer(&targets),
        }
    });
    (sheets, targets.create_view(&Default::default()))
}

/// De onde um mapa olha. Só muda quando ele se refaz: parado no mundo, continua
/// certo de um desenho a outro.
#[derive(Clone, Copy)]
struct Aim {
    center: Vec3,
    sun: Vec3,
    /// Entre que alturas há o que ver nele.
    rise: [f32; 2],
    /// O pedaço refeito por último, e em que volta ele se refez inteiro.
    window: Window,
    whole: usize,
}

impl Aim {
    fn matrix(&self, map: usize) -> Mat4 {
        sunlight_map(self.center, self.sun, SPANS[map], self.window.side())
    }
}

/// Um mapa a desenhar neste quadro, com os números das vistas dele na engine.
pub(super) struct Due {
    map: usize,
    /// Do mapa inteiro e do pedaço que se desenha.
    matrix: Mat4,
    part: Mat4,
    window: Window,
    kept: Option<usize>,
    moving: usize,
    /// Quantos retângulos voltam ao que estava guardado.
    spots: u32,
}

/// De onde os mapas olham e de quem é a vez.
#[derive(Default)]
struct Course {
    round: usize,
    aims: [Option<Aim>; SUNS],
}

/// O que um mapa faz num quadro.
struct Leg {
    map: usize,
    aim: Aim,
    window: Window,
    /// Refaz o que ele guarda, ou só redesenha quem se mexe.
    refresh: bool,
}

impl Course {
    /// `nearest` é a distância de quem se mexe mais perto, `changed` diz se algo mudou
    /// de lugar, e `all` refaz tudo de uma vez. `rise` diz entre que alturas há o que ver
    /// num mapa.
    fn plan(
        &mut self,
        (sight, sun, side): (&Sight, Vec3, u32),
        nearest: f32,
        changed: bool,
        all: bool,
        rise: impl Fn(Mat4) -> [f32; 2],
    ) -> Vec<Leg> {
        self.round = self.round.wrapping_add(1);
        let eye = sight.eye;
        let center = |map: usize| {
            let step = SPANS[map] / 8.;
            (eye / step).round() * step
        };
        // Quanto do alcance do mapa o olho já andou desde o centro dele.
        let astray: [f32; SUNS] = std::array::from_fn(|map| match self.aims[map] {
            Some(aim) if !all && aim.window.side() == side && aim.sun.distance(sun) < LEAP => {
                aim.center.distance(center(map)) / SPANS[map]
            }
            _ => f32::INFINITY,
        });
        // Quem está ficando para trás passa à frente da vez, sem dividir o quadro. A vez de
        // ninguém é de quem a câmera, girando depressa, já lê fora do pedaço refeito.
        let late = astray.iter().position(|part| *part > 0.25);
        let turn = late.unwrap_or_else(|| match TURNS[self.round % TURNS.len()] {
            SUNS => (1..SUNS)
                .find(|&map| !self.covers(map, sight))
                .unwrap_or(SUNS),
            map => map,
        });
        let mut legs = Vec::new();
        for map in 0..SUNS {
            let kept = self.aims[map].filter(|_| map != turn && astray[map] < 0.5);
            // Mudança que cai entre dois passos espera no máximo a vez do mapa.
            let moves = (changed || nearest < SPANS[map] * 1.5)
                && self.round % PACES[map] == PACES[map] - 1;
            if kept.is_some() && !moves {
                continue;
            }
            let part = |aim: &Aim| {
                let pad = READ + STEP[map] / texel(SPANS[map], side);
                let window = sight.window(aim.matrix(map), side, SPARE[map], pad, aim.rise);
                window
                    .filter(|window| window.share() < MOST)
                    .unwrap_or(Window::whole(side))
            };
            if let Some(aim) = kept {
                legs.push(Leg {
                    map,
                    aim,
                    window: part(&aim),
                    refresh: false,
                });
                continue;
            }
            let mut aim = Aim {
                center: center(map),
                sun,
                rise: [0.; 2],
                window: Window::whole(side),
                whole: self.round,
            };
            aim.rise = rise(aim.matrix(map));
            // No mesmo lugar o que está fora da tela ainda serve por um tempo.
            let last = self.aims[map].filter(|last| {
                astray[map].is_finite()
                    && last.center == aim.center
                    && self.round.wrapping_sub(last.whole) < WHOLE
            });
            if let Some(last) = last {
                aim.window = part(&aim);
                if !aim.window.is_whole() {
                    aim.whole = last.whole;
                }
            }
            self.aims[map] = Some(aim);
            legs.push(Leg {
                map,
                aim,
                window: aim.window,
                refresh: true,
            });
        }
        legs
    }

    /// Se o pedaço refeito por último ainda contém tudo o que a tela lê.
    fn covers(&self, map: usize, sight: &Sight) -> bool {
        self.aims[map].is_some_and(|aim| {
            let read = sight.window(aim.matrix(map), aim.window.side(), 0., READ, aim.rise);
            read.is_none_or(|read| aim.window.holds(&read))
        })
    }
}

impl Suns {
    pub fn new(
        device: &Device,
        shader: &ShaderModule,
        uniforms: &Frame,
        (casters, ground): (Option<Casters>, Vec<[Vec3; 2]>),
        side: u32,
    ) -> Self {
        let depth = pipeline(device, shader, None, "depth");
        let casting = pipeline(device, shader, None, "caster");
        let shader = device.create_shader_module(include_wgsl!("../kept.wgsl"));
        let over = |label, entry, fragment, buffers: &[VertexBufferLayout<'_>], topology| {
            device.create_render_pipeline(&RenderPipelineDescriptor {
                label: Some(label),
                layout: None,
                vertex: VertexState {
                    module: &shader,
                    entry_point: Some(entry),
                    buffers,
                    compilation_options: Default::default(),
                },
                fragment,
                primitive: PrimitiveState {
                    topology,
                    ..Default::default()
                },
                depth_stencil: Some(DepthStencilState {
                    format: DEPTH,
                    depth_write_enabled: true,
                    depth_compare: CompareFunction::Always,
                    stencil: Default::default(),
                    bias: Default::default(),
                }),
                multisample: Default::default(),
                multiview: None,
                cache: None,
            })
        };
        let restore = over(
            "Mapa do sol guardado",
            "cover",
            Some(FragmentState {
                module: &shader,
                entry_point: Some("restore"),
                targets: &[],
                compilation_options: Default::default(),
            }),
            &[VertexBufferLayout {
                array_stride: size_of::<Vec4>() as u64,
                step_mode: VertexStepMode::Instance,
                attributes: &vertex_attr_array![0 => Float32x4],
            }],
            PrimitiveTopology::TriangleStrip,
        );
        let blank = over(
            "Pedaço do mapa do sol",
            "blank",
            None,
            &[],
            PrimitiveTopology::TriangleList,
        );
        let maps = std::array::from_fn(|_| {
            let frame = device.create_buffer_init(&util::BufferInitDescriptor {
                label: Some("Mapa do sol"),
                contents: bytemuck::bytes_of(uniforms),
                usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
            });
            let own = |pipeline: &RenderPipeline| {
                let layout = pipeline.get_bind_group_layout(0);
                bind(device, &layout, &[(0, frame.as_entire_binding())])
            };
            Sun {
                solid: own(&depth),
                fixed: own(&casting),
                frame,
            }
        });
        let (sheets, whole) = sheets(device, &restore, side);
        Self {
            maps,
            sheets,
            side,
            whole,
            course: Course::default(),
            ground,
            casters,
            casting,
            depth,
            restore,
            blank,
            stains: Default::default(),
            spots: device.create_buffer(&BufferDescriptor {
                label: Some("Lugares a devolver"),
                size: (SUNS * (SPOTS + 2) * size_of::<Vec4>()) as u64,
                usage: BufferUsages::VERTEX | BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
        }
    }

    /// Troca o lado dos mapas. Os novos estão vazios, e quem chama refaz todos.
    pub fn resize(&mut self, device: &Device, side: u32) {
        (self.sheets, self.whole) = sheets(device, &self.restore, side);
        self.side = side;
    }

    /// A sala de prova é parada e cabe no primeiro mapa: um desenho só.
    pub fn prove(&self, encoder: &mut CommandEncoder, draw: impl FnOnce(&mut RenderPass<'_>)) {
        let mut pass = encoder.begin_render_pass(&RenderPassDescriptor {
            depth_stencil_attachment: Some(depth_target(&self.sheets[0].target, 1.)),
            ..Default::default()
        });
        pass.set_pipeline(&self.depth);
        pass.set_bind_group(0, &self.maps[0].solid, &[]);
        draw(&mut pass);
    }

    /// Escolhe o que se desenha neste quadro, como `Course::plan`, e põe as vistas em
    /// `views`. O cenário já está em `engine`.
    pub fn plan(
        &mut self,
        (sight, sun): (&Sight, Vec3),
        nearest: f32,
        [changed, all]: [bool; 2],
        engine: &Engine,
        views: &mut Vec<View>,
    ) -> Vec<Due> {
        let from = (sight, sun, self.side);
        let ground = &self.ground;
        let rise = |map: Mat4| {
            let there = ground.iter().filter(|own| meets(**own, map));
            let [low, high] = there.fold(engine.rise(map), |[low, high], own| {
                [low.min(own[0].y), high.max(own[1].y)]
            });
            [low - LOOSE[0], high + LOOSE[1]]
        };
        let legs = self.course.plan(from, nearest, changed, all, rise);
        let due = |leg: Leg| {
            let map = leg.map;
            let matrix = leg.aim.matrix(map);
            let part = leg.window.crop(matrix);
            let mut view = |share| {
                views.push(View {
                    matrix: part,
                    shadow: true,
                    share,
                    texel: texel(SPANS[map], self.side),
                    map: Some(map as u8),
                });
                views.len() - 1
            };
            Due {
                map,
                matrix,
                part,
                window: leg.window,
                kept: leg.refresh.then(|| view(Share::Still)),
                moving: view(Share::Moving),
                spots: 0,
            }
        };
        legs.into_iter().map(due).collect()
    }

    /// Com quem se mexe já na engine: o que a luz lê volta ao que está guardado no pedaço
    /// refeito agora e onde alguém estava da última vez.
    pub(super) fn mark(
        &mut self,
        queue: &Queue,
        dues: &mut [Due],
        engine: &Engine,
        loose: [&Remade; 2],
    ) {
        for due in dues {
            let window = &due.window;
            let fresh = due.kept.map(|_| window.spread(vec4(-1., -1., 1., 1.)));
            let loose = loose.into_iter().flat_map(|mesh| mesh.spots(due.part));
            let mut spots: Vec<_> = engine
                .spots(due.moving)
                .chain(loose)
                .filter_map(|spot| window.spread(spot))
                .collect();
            if spots.len() > SPOTS {
                let rest = spots.split_off(SPOTS);
                spots.extend(rest.into_iter().reduce(|a, b| {
                    let (low, high) = (a.xy().min(b.xy()), a.zw().max(b.zw()));
                    vec4(low.x, low.y, high.x, high.y)
                }));
            }
            let mut stained = std::mem::replace(&mut self.stains[due.map], spots);
            if due.kept.is_some() && window.is_whole() {
                stained.clear();
            }
            stained.extend(fresh.flatten());
            due.spots = stained.len() as u32;
            let stained: Vec<_> = stained.iter().map(Vec4::to_array).collect();
            let first = (due.map * (SPOTS + 2) * size_of::<Vec4>()) as u64;
            queue.write_buffer(&self.spots, first, bytemuck::cast_slice(&stained));
        }
    }
}

impl Renderer {
    /// Desenha um mapa que `Suns::plan` pediu.
    pub(super) fn draw_sun(&self, encoder: &mut CommandEncoder, due: &Due) {
        const NAMES: [&str; SUNS] = ["sol 1", "sol 2", "sol 3", "sol 4"];
        let suns = &self.suns;
        let (sun, sheet) = (&suns.maps[due.map], &suns.sheets[due.map]);
        let write = |buffer: &Buffer, offset: usize, matrix: Mat4| {
            let matrix = matrix.to_cols_array();
            self.queue
                .write_buffer(buffer, offset as u64, bytemuck::bytes_of(&matrix));
        };
        let whole = due.kept.is_some() && due.window.is_whole();
        // O que está fora do pedaço continua valendo.
        let sheet_of = |view| match whole {
            true => depth_target(view, 1.),
            false => kept_depth(view),
        };
        write(&sun.frame, offset_of!(Frame, light), due.part);
        if let Some(view) = due.kept {
            let slot = offset_of!(Frame, cascades) + due.map * size_of_val(&due.matrix);
            write(&self.frame, slot, due.matrix);
            let mut pass = encoder.begin_render_pass(&RenderPassDescriptor {
                label: Some(NAMES[due.map]),
                depth_stencil_attachment: Some(sheet_of(&sheet.kept)),
                timestamp_writes: self.timed(NAMES[due.map]),
                ..Default::default()
            });
            due.window.open(&mut pass);
            if !whole {
                pass.set_pipeline(&suns.blank);
                pass.draw(0..3, 0..1);
            }
            // As vidraças deixam o sol passar.
            if let Some(casters) = &suns.casters {
                pass.set_pipeline(&suns.casting);
                pass.set_bind_group(0, &sun.fixed, &[]);
                casters.draw(&mut pass, due.map, due.part);
            }
            self.engine.draw(&mut pass, Stage::Shadow, view);
        }
        // Ninguém ali, nem antes nem agora.
        if due.spots == 0 && suns.stains[due.map].is_empty() {
            return;
        }
        let mut pass = encoder.begin_render_pass(&RenderPassDescriptor {
            label: Some("Quem se mexe no sol"),
            depth_stencil_attachment: Some(sheet_of(&sheet.target)),
            timestamp_writes: self.timed("gente no sol"),
            ..Default::default()
        });
        pass.set_pipeline(&suns.restore);
        pass.set_bind_group(0, &sheet.restored, &[]);
        let first = (due.map * (SPOTS + 2) * size_of::<Vec4>()) as u64;
        pass.set_vertex_buffer(0, suns.spots.slice(first..));
        pass.draw(0..4, 0..due.spots);
        due.window.open(&mut pass);
        pass.set_pipeline(&suns.depth);
        pass.set_bind_group(0, &sun.solid, &[]);
        self.actors.draw_in(&mut pass, due.part);
        self.carried.draw_in(&mut pass, due.part);
        self.engine.draw(&mut pass, Stage::Shadow, due.moving);
    }
}

/// Alinha uma coordenada fixa do mundo à grade do mapa solar. Deslocar
/// o centro de cobertura por uma célula inteira não faz as sombras vibrarem.
fn sunlight_map(anchor: Vec3, sun: Vec3, span: f32, side: u32) -> Mat4 {
    let mut map = Mat4::orthographic_rh(-span, span, -span, span, 0., COLUMN * 2.)
        * Mat4::look_at_rh(sun * COLUMN, Vec3::ZERO, Vec3::Y)
        * Mat4::from_translation(-anchor);
    let half = side as f32 / 2.;
    map.w_axis.x = (map.w_axis.x * half).round() / half;
    map.w_axis.y = (map.w_axis.y * half).round() / half;
    map
}

#[cfg(test)]
fn from(eye: Vec3, yaw: f32, pitch: f32) -> Sight {
    let camera = crate::Camera {
        eye,
        yaw,
        pitch,
        fov: 78.,
        roll: 0.,
    };
    Sight::new(&camera, 1920, 1080)
}

#[test]
fn the_screen_only_reads_what_was_just_drawn() {
    let sun = Vec3::new(-0.32, 0.32, -1.).normalize();
    // Graus por segundo com que se olha em volta, e quantos mapas têm de acompanhar.
    for (turn, maps) in [(20., SUNS), (120., SUNS), (240., 2)] {
        // De frente para o sol, de lado e de costas.
        for (ahead, pitch, most) in [
            (0., -0.6, 0.7),
            (0., 0., 0.95),
            (1.5, 0.35, 0.6),
            (1.5, 0., 0.6),
            (3.1, 0., 0.75),
        ] {
            let mut course = Course::default();
            let (mut area, mut whole) = (0., 0);
            for frame in 0..1200 {
                let time = frame as f32 / 60.;
                let yaw = ahead + (time * 0.8).sin() * f32::to_radians(turn) / 0.8;
                let eye = Vec3::new(time * 1.5, 1.7, 0.);
                let sight = from(eye, yaw, pitch);
                let town = |_| [-0.6, 16.];
                let legs = course.plan((&sight, sun, FINEST), 1., false, false, town);
                for leg in legs.iter().filter(|leg| leg.refresh && frame > 0) {
                    area += leg.window.share();
                    whole += 1;
                    // O mapa inteiro continua com menos de um segundo e meio.
                    assert!(course.round - leg.aim.whole <= WHOLE + 16);
                }
                for map in 0..maps {
                    assert!(
                        course.covers(map, &sight),
                        "mapa {map} a {turn} graus por segundo, quadro {frame}"
                    );
                }
            }
            let share = area / whole as f32;
            eprintln!("{turn} graus por segundo, rumo {ahead}, {pitch}: {share:.2} do mapa");
            // Quem gira depressa olha para todo lado.
            let most = if turn < 100. { most } else { 0.85 };
            assert!(share < most, "{turn} {ahead} {pitch}: {share}");
        }
    }
}

#[test]
fn one_map_a_frame_keeps_up_with_a_car() {
    let sun = Vec3::new(-0.32, 0.32, -1.).normalize();
    let mut course = Course::default();
    let mut drawn = [0; SUNS];
    // Meio minuto a 90 km/h, com o sol andando um grau.
    for frame in 0..1800 {
        let eye = Vec3::X * frame as f32 * 25. / 60.;
        let sun = Quat::from_rotation_y(frame as f32 * 1e-5) * sun;
        let town = |_| [-0.6, 16.];
        let legs = course.plan((&from(eye, 1.5, 0.), sun, FINEST), 1., false, false, town);
        let fresh = legs.iter().filter(|leg| leg.refresh);
        let count = fresh.inspect(|leg| drawn[leg.map] += 1).count();
        assert!(
            count <= if frame == 0 { SUNS } else { 1 },
            "{frame}: {count}"
        );
        for (aim, span) in course.aims.iter().zip(SPANS) {
            let aim = aim.unwrap();
            assert!(aim.center.distance(eye) < span * 0.6);
            assert!(aim.sun.distance(sun) < LEAP / 4.);
        }
        // Quem se mexe perto do olho entra em todo quadro nos dois mapas finos.
        assert!((0..2).all(|map| legs.iter().any(|leg| leg.map == map)));
    }
    assert!(drawn.iter().all(|n| *n > 10), "{drawn:?}");
    // Sem ninguém e sem mudança, só o rodízio.
    let still = from(Vec3::ZERO, 1.5, 0.);
    let quiet: Vec<_> = (0..16)
        .map(|_| {
            course.plan((&still, sun, FINEST), f32::INFINITY, false, false, |_| {
                [-0.6, 16.]
            })
        })
        .collect();
    assert_eq!(quiet[0].len(), SUNS, "um salto refaz tudo");
    assert!(quiet[1..].iter().all(|legs| legs.len() <= 1));
}

#[test]
fn shadow_projection_stays_on_texels_while_walking() {
    let sun = Vec3::new(-0.32, 0.32, -1.).normalize();
    for (span, side) in SPANS
        .into_iter()
        .flat_map(|span| crate::quality::ALL.map(|quality| (span, quality.sun_side)))
    {
        let uv = |p| {
            let at = sunlight_map(p, sun, span, side).transform_point3(Vec3::ONE);
            at.truncate() * side as f32 / 2.
        };
        let step = Vec3::new(1., 0., -1.) * span / 8.;
        let delta = uv(step) - uv(Vec3::ZERO);
        assert!(delta.abs_diff_eq(delta.round(), 0.0005), "{delta}");
    }
}
