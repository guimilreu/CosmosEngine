//! Quanto custa um quadro com modelos convertidos de verdade, em 1080p, MSAA 4×
//! e HDR. `ENGINE_MODELS` é a pasta de arquivos `.pza`:
//!
//!   ENGINE_MODELS=<pasta> cargo test --release cost -- --ignored --nocapture

use super::*;
use crate::engine::{
    stream::{Reach, Sector, Stream, Thing},
    testing::{Clock, noise},
};
use cosmos_animation::{Animator, Body, Gait, Input, Motion, Rig, State};
use cosmos_assets::Asset;
use std::{
    collections::BTreeMap,
    path::{Path, PathBuf},
    sync::Arc,
    time::{Duration, Instant},
};

const WIDTH: u32 = 1920;
const HEIGHT: u32 = 1080;
const FRAMES: usize = 120;

fn model(name: &str) -> PathBuf {
    let folder = std::env::var_os("ENGINE_MODELS").expect("diga a pasta em ENGINE_MODELS");
    Path::new(&folder).join(name)
}

fn package(name: &str) -> Package {
    let mut asset = Asset::load(&model(name)).expect("converta os modelos antes");
    asset.read_all().unwrap()
}

/// Tempo de processador desta linha de execução. Com a máquina dividida, o
/// relógio de parede conta também a espera pela vez.
#[cfg(target_os = "macos")]
fn busy() -> Duration {
    unsafe extern "C" {
        safe fn clock_gettime_nsec_np(clock: u32) -> u64;
    }
    const CLOCK_THREAD_CPUTIME_ID: u32 = 16;
    Duration::from_nanos(clock_gettime_nsec_np(CLOCK_THREAD_CPUTIME_ID))
}
/// Nos outros sistemas só há o relógio de parede.
#[cfg(not(target_os = "macos"))]
fn busy() -> Duration {
    static START: std::sync::LazyLock<Instant> = std::sync::LazyLock::new(Instant::now);
    START.elapsed()
}

/// Alvos do tamanho do jogo, e o relógio de cada passo.
struct Stand {
    device: Device,
    queue: Queue,
    engine: Engine,
    watch: Watch,
    empty: BindGroup,
    color: TextureView,
    motion: TextureView,
    depth: TextureView,
    outline: TextureView,
    owner: TextureView,
    shadow: TextureView,
    clock: Clock,
    costs: BTreeMap<&'static str, Vec<f32>>,
}

/// Luz com o custo de uma conta de verdade, sem as texturas do jogo.
const LIGHT: &str = "
fn scene_light(s: Shading) -> Lit {
    let v = normalize(-s.world);
    let l = normalize(vec3f(.4, .8, .3));
    let h = normalize(v + l);
    let a = s.roughness * s.roughness;
    let nh = saturate(dot(s.normal, h));
    let d = a * a / (3.14 * pow(nh * nh * (a * a - 1.) + 1., 2.));
    return Lit(s.albedo * (saturate(dot(s.normal, l)) + .2) * s.occlusion, vec3f(d * .04));
}";

impl Stand {
    fn new(limits: Limits) -> Self {
        let (device, queue) = gpu();
        let nothing = device.create_bind_group_layout(&BindGroupLayoutDescriptor {
            label: None,
            entries: &[],
        });
        let texture = |width, height, format| {
            let texture = device.create_texture(&TextureDescriptor {
                label: None,
                size: Extent3d {
                    width,
                    height,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: TextureDimension::D2,
                format,
                usage: TextureUsages::RENDER_ATTACHMENT | TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            });
            texture.create_view(&Default::default())
        };
        let target = Target {
            color: TextureFormat::Rgba16Float,
            motion: MOTION,
            outline: TextureFormat::Rgba8Unorm,
            depth: DEEP,
            map: MAP,
            shadow: [BIAS; 2],
        };
        let light = Lighting {
            source: &format!("{REST}{LIGHT}"),
            groups: [&nothing; 2],
        };
        let surfaces = Surfaces::new(&device, &queue, target, light, Texts::default());
        let engine = Engine::new(&device, limits, surfaces);
        let depth = texture(WIDTH, HEIGHT, target.depth);
        let owner = texture(WIDTH, HEIGHT, OWNER);
        let seen = depth.texture().create_view(&TextureViewDescriptor {
            aspect: TextureAspect::DepthOnly,
            ..Default::default()
        });
        Self {
            watch: engine.watch(&device, &seen, &owner),
            engine,
            empty: device.create_bind_group(&BindGroupDescriptor {
                label: None,
                layout: &nothing,
                entries: &[],
            }),
            color: texture(WIDTH, HEIGHT, target.color),
            motion: texture(WIDTH, HEIGHT, MOTION),
            depth,
            outline: texture(WIDTH, HEIGHT, target.outline),
            owner,
            shadow: texture(2048, 2048, target.map),
            clock: Clock::new(&device, &queue),
            costs: BTreeMap::new(),
            device,
            queue,
        }
    }

    fn load(&mut self, package: Package) -> Loaded {
        let loaded = self.engine.load(&self.device, &self.queue, package);
        loaded.unwrap()
    }

    fn note(&mut self, name: &'static str, ms: f32) {
        self.costs.entry(name).or_default().push(ms);
    }

    /// Um quadro com câmera e um mapa de sombra. `add` põe o que se move.
    fn frame(&mut self, eye: Vec3, at: Vec3, add: impl FnOnce(&mut Engine)) {
        let started = Instant::now();
        let aspect = WIDTH as f32 / HEIGHT as f32;
        let camera =
            Mat4::perspective_rh(1.05, aspect, 520., 0.075) * Mat4::look_at_rh(eye, at, Vec3::Y);
        let sun = Mat4::orthographic_rh(-16., 16., -16., 16., 0.1, 120.)
            * Mat4::look_at_rh(eye + vec3(30., 60., 20.), eye, Vec3::Y);
        let views = [(camera, false), (sun, true)];
        let views = views.map(|(matrix, shadow)| View {
            matrix,
            shadow,
            ..Default::default()
        });
        let lens = Lens::new(eye, 1.05, HEIGHT as f32);
        self.engine
            .begin(&self.queue, &views, lens, after(1. / 60.));
        add(&mut self.engine);

        let mut encoder = self.device.create_command_encoder(&Default::default());
        let (engine, clock) = (&mut self.engine, &mut self.clock);
        let time = Some(clock.compute("placa 1 pele e corte"));
        engine.prepare(&self.queue, &mut encoder, time);
        let depth = |view, load, stencil: Option<LoadOp<u32>>| {
            Some(RenderPassDepthStencilAttachment {
                view,
                depth_ops: Some(Operations {
                    load,
                    store: StoreOp::Store,
                }),
                stencil_ops: stencil.map(|load| Operations {
                    load,
                    store: StoreOp::Store,
                }),
            })
        };
        let color = |view, load| {
            Some(RenderPassColorAttachment {
                view,
                depth_slice: None,
                resolve_target: None,
                ops: Operations {
                    load,
                    store: StoreOp::Store,
                },
            })
        };
        let empty = &self.empty;
        let dark = |pass: &mut RenderPass<'_>| {
            pass.set_bind_group(0, empty, &[]);
            pass.set_bind_group(1, empty, &[]);
        };
        let blank = LoadOp::Clear(Color::BLACK);
        let mut pass = encoder.begin_render_pass(&RenderPassDescriptor {
            depth_stencil_attachment: depth(&self.shadow, LoadOp::Clear(1.), None),
            timestamp_writes: Some(clock.render("placa 2 sombra")),
            ..Default::default()
        });
        engine.draw(&mut pass, Stage::Shadow, 1);
        drop(pass);
        let mut pass = encoder.begin_render_pass(&RenderPassDescriptor {
            color_attachments: &[color(&self.outline, blank), color(&self.owner, blank)],
            depth_stencil_attachment: depth(&self.depth, LoadOp::Clear(0.), Some(LoadOp::Clear(0))),
            timestamp_writes: Some(clock.render("placa 3 profundidade")),
            ..Default::default()
        });
        dark(&mut pass);
        engine.draw(&mut pass, Stage::Outline, 0);
        drop(pass);
        let time = Some(clock.compute("placa 4 oclusão"));
        engine.occlude(&mut encoder, &self.watch, time);
        let mut pass = encoder.begin_render_pass(&RenderPassDescriptor {
            color_attachments: &[&self.outline, &self.owner].map(|view| color(view, LoadOp::Load)),
            depth_stencil_attachment: depth(&self.depth, LoadOp::Load, Some(LoadOp::Load)),
            timestamp_writes: Some(clock.render("placa 5 o que apareceu")),
            ..Default::default()
        });
        dark(&mut pass);
        engine.draw_late(&mut pass);
        drop(pass);
        let mut pass = encoder.begin_render_pass(&RenderPassDescriptor {
            color_attachments: &[color(&self.color, blank), color(&self.motion, blank)],
            depth_stencil_attachment: depth(&self.depth, LoadOp::Load, None),
            timestamp_writes: Some(clock.render("placa 6 cor")),
            ..Default::default()
        });
        dark(&mut pass);
        engine.draw(&mut pass, Stage::Solid, 0);
        engine.resolve(&mut pass, &self.watch);
        engine.draw(&mut pass, Stage::Glass, 0);
        drop(pass);
        let encoded = started.elapsed();
        self.queue.submit([encoder.finish()]);
        let sent = started.elapsed();
        self.note("cpu 1 montar o quadro", encoded.as_secs_f32() * 1e3);
        self.note("cpu 2 enviar", (sent - encoded).as_secs_f32() * 1e3);
        let passes = self.clock.read(&self.device, &self.queue);
        let whole = passes.iter().map(|pass| pass.1).sum();
        self.note("placa total", whole);
        for (name, ms) in passes {
            self.note(name, ms);
        }
    }

    fn report(&mut self, title: &str) {
        println!("\n{title}");
        for (name, mut costs) in std::mem::take(&mut self.costs) {
            costs.sort_by(f32::total_cmp);
            let at = |part: f32| costs[(costs.len() as f32 * part) as usize];
            let (least, middle, most) = (costs[0], at(0.5), at(0.95));
            let worst = costs[costs.len() - 1];
            println!(
                "{name:>24}: mínimo {least:.3} · p50 {middle:.3} · p95 {most:.3} · pior {worst:.3} ms"
            );
        }
    }
}

fn limits(movers: u32, placements: u32) -> Limits {
    Limits {
        geometry: Capacity {
            vertices: 2_000_000,
            skinned: 1_500_000,
            indices: 8_000_000,
            influences: 8_000_000,
        },
        world: Crowding {
            models: 256,
            placements,
            batches: 4000,
            copies: placements * 16,
        },
        movers,
        joints: movers * 80,
        dents: 0,
        views: 2,
        textures: u32::MAX,
    }
}

#[test]
#[ignore = "mede, não confere"]
fn forty_characters() {
    let mut stand = Stand::new(limits(200, 1));
    let bodies = ["eric.pza", "carla.pza", "claudia.pza", "nathan.pza"].map(package);
    let moves = package("human.pza");
    let clip = |name: &str| moves.catalog.clips.iter().position(|c| c == name).unwrap() as u16;
    let strides = [clip("walk"), clip("run")];
    let state = State {
        motion: Motion::Gait(Gait::new(&moves.clips, clip("stand"), &strides).unwrap()),
        settle: 0.15,
        then: None,
    };
    let clips: Arc<[_]> = moves.clips.into();
    let kinds = bodies.map(|package| {
        let body = Body::human(package.catalog.skeleton.clone().unwrap()).unwrap();
        let rig = Rig::new(body, clips.clone(), vec![state.clone()], Vec::new()).unwrap();
        (stand.load(package).models.start, Arc::new(rig))
    });
    println!("geometria reservada: {} MB", stand.engine.memory() >> 20);

    let mut random = noise(3);
    let mut crowd: Vec<_> = (0..40)
        .map(|i| {
            // Um grupo de dez a poucos metros e o resto pela rua.
            let depth = if i < 10 { 4. } else { 22. };
            let at = vec3(
                random() * depth * 0.6,
                0.,
                -2. - (random() + 1.) * depth * 0.5,
            );
            let (model, rig) = &kinds[i % kinds.len()];
            let mut animator = Animator::new(rig.clone(), 0);
            animator.desync(random() + 1.);
            let root = Transform::new(Quat::from_rotation_y(random() * 3.), at);
            (*model, root, Trail::default(), animator)
        })
        .collect();
    let dt = 1. / 60.;
    for frame in 0..FRAMES {
        let started = Instant::now();
        for (i, (_, root, _, animator)) in crowd.iter_mut().enumerate() {
            let speed = 1.6 + 1.2 * (frame as f32 * 0.03 + i as f32).sin();
            *root = *root * Transform::new(Quat::IDENTITY, Vec3::NEG_Z * speed * dt);
            animator.update(&Input {
                dt,
                root: *root,
                moved: speed * dt,
                speed,
                look: Some(vec3(0., 1.65, 2.)),
                ground: Some([0.; 2]),
                ..Default::default()
            });
        }
        stand.note("cpu 0 animar", started.elapsed().as_secs_f32() * 1e3);
        stand.frame(vec3(0., 1.65, 2.), vec3(0., 1.2, -8.), |engine| {
            for (model, root, trail, animator) in &mut crowd {
                let mover = Mover {
                    model: *model,
                    place: root.affine(),
                    joints: animator.model(),
                    wear: Wear {
                        dirt: 0.5,
                        blood: 0.5,
                        ..Default::default()
                    },
                    ..Default::default()
                };
                engine.add(&mover, trail);
            }
        });
    }
    println!("vértices com pele: {}", stand.engine.skinned());
    stand.report("40 personagens convertidos, 1080p");
}

#[test]
#[ignore = "mede, não confere"]
fn a_crowded_city() {
    const THINGS: u32 = 20_000;
    let mut stand = Stand::new(limits(64, THINGS));
    let mut models = Vec::new();
    for name in ["shrub.pza", "stove.pza"] {
        models.extend(stand.load(package(name)).models);
    }
    // Quarteirões de 40 m com paredões, que tapam o que está atrás.
    let wall = stand.load(super::column(false, &[0.])).models.start;
    let mut random = noise(9);
    let blocks = 16;
    for block in 0..blocks * blocks {
        let corner = vec3(
            (block % blocks) as f32 * 40. - 320.,
            0.,
            (block / blocks) as f32 * 40. - 320.,
        );
        let count = THINGS / (blocks * blocks);
        let placements: Vec<_> = (0..count)
            .map(|i| {
                let at = corner + vec3((random() + 1.) * 20., 0., (random() + 1.) * 20.);
                let (model, scale) = if i < 8 {
                    (wall, 20.)
                } else {
                    (models[i as usize % models.len()], 1.)
                };
                Placement {
                    model,
                    place: Affine3A::from_scale_rotation_translation(
                        Vec3::splat(scale),
                        Quat::from_rotation_y(random() * 3.),
                        at,
                    ),
                    ..Default::default()
                }
            })
            .collect();
        stand.engine.insert(&stand.queue, &placements).unwrap();
    }
    for frame in 0..FRAMES {
        let turn = frame as f32 * 0.02;
        let eye = vec3(frame as f32 * 0.05, 1.65, 0.);
        stand.frame(eye, eye + vec3(turn.sin(), -0.02, -turn.cos()), |_| {});
    }
    stand.report("20 mil objetos parados, 1080p");
}

#[test]
#[ignore = "mede, não confere"]
fn reading_and_sending() {
    let mut stand = Stand::new(limits(4, 1));
    for name in ["eric.pza", "riverside.pza", "stove.pza", "infected.pza"] {
        let started = Instant::now();
        let package = package(name);
        let read = started.elapsed();
        stand.load(package);
        let [read, sent] = [read, started.elapsed() - read].map(|time| time.as_secs_f32() * 1e3);
        println!("{name}: ler e conferir {read:.1} ms, mandar de uma vez {sent:.1} ms");
    }
}

/// Avenida de 800 m a 72 km/h em que nenhum setor repete o arquivo do outro.
#[test]
#[ignore = "mede, não confere"]
fn driving_through_sectors() {
    const SECTORS: usize = 20;
    const SPEED: f32 = 20.;
    let mut stand = Stand::new(limits(4, 2000));
    let names = ["shrub.pza", "stove.pza", "riverside.pza"];
    let paths = (0..SECTORS).map(|i| model(names[i % 3])).collect();
    let mut random = noise(5);
    let sectors = (0..SECTORS).map(|file| {
        let center = Vec3::NEG_Z * (file as f32 * 40. + 20.);
        let things = (0..60).map(|_| Thing {
            file,
            placement: Placement {
                place: Affine3A::from_translation(center + vec3(random(), 0., random()) * 20.),
                ..Default::default()
            },
        });
        Sector {
            center,
            radius: 20.,
            things: things.collect(),
        }
    });
    let reach = Reach {
        enter: 70.,
        leave: 80.,
        memory: 200 << 20,
        per_frame: 1 << 20,
    };
    let mut stream = Stream::new(paths, sectors.collect(), reach);
    let (device, queue) = (stand.device.clone(), stand.queue.clone());
    let mut late = 0;
    let frames = (SECTORS as f32 * 40. / SPEED * 60.) as usize;
    // No ritmo do jogo, porque a leitura anda com o relógio de verdade.
    let started = Instant::now();
    for frame in 0..frames {
        let clock = Duration::from_secs_f32(frame as f32 / 60.);
        std::thread::sleep(clock.saturating_sub(started.elapsed()));
        let eye = vec3(0., 1.4, -SPEED * frame as f32 / 60.);
        let velocity = Vec3::NEG_Z * SPEED;
        let (clock, work) = (Instant::now(), busy());
        stream.update(&device, &queue, &mut stand.engine, eye, velocity);
        let spent = [clock.elapsed(), busy() - work].map(|time| time.as_secs_f32() * 1e3);
        stand.note("cpu 0 carregar", spent[0]);
        stand.note("cpu 0 só processador", spent[1]);
        let (shown, near) = stream.progress();
        // Os três primeiros segundos são a tela de carga.
        late += usize::from(frame > 180 && shown < near);
        stand.frame(eye, eye + velocity, |_| {});
    }
    assert!(stream.problems().is_empty(), "{:?}", stream.problems());
    println!("\nquadros com algum setor ao alcance ainda por chegar: {late} de {frames}");
    stand.report("carro a 72 km/h, um arquivo novo de 18 a 30 MB a cada 2 s");
}
