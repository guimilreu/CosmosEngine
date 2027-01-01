//! O que a placa desenha contra um rasterizador de referência na CPU.

mod cost;
mod light;
mod scenery;
mod stream;
mod world;

use super::{
    testing::{gpu, read_image},
    *,
};
use cosmos_assets::{Frame, Influence, Lod, Material, Package, Paint, Section, influences};
use glam::{Mat4, Quat, Vec3Swizzles, Vec4Swizzles, vec2, vec3};

const SIZE: u32 = 256;
const MOTION: TextureFormat = TextureFormat::Rg16Float;
const DEEP: TextureFormat = TextureFormat::Depth32FloatStencil8;
const MAP: TextureFormat = TextureFormat::Depth32Float;
const BIAS: DepthBiasState = DepthBiasState {
    constant: 2,
    slope_scale: 1.75,
    clamp: 0.0015,
};
const FLAT: &str = "
fn scene_light(s: Shading) -> Lit { return Lit(s.albedo + s.emission, vec3f(0.)); }";

/// O que as superfícies pedem ao light.wgsl além da luz.
const REST: &str = "
struct Shown { @location(0) light: vec4f, @location(1) motion: vec2f }
struct Traced { @location(0) normal: vec4f, @location(1) owner: vec2u }
fn motion(now: vec3f, before: vec3f) -> vec2f { return (now - before).xy; }
fn finer() -> f32 { return .35; }
fn sharper() -> f32 { return log2(finer()); }
fn soaked(p: vec3f, n: vec3f) -> f32 { return 0.; }
fn wandering(pixel: vec2f) -> vec2f { return pixel; }
fn craft_light(c: Craft) -> vec4f { return vec4f(c.tint, 1.); }
fn craft_glass(c: Craft) -> vec4f { return vec4f(c.tint, .5); }
";

/// Coluna quadrada de dois metros. Com `bones`, dobra na altura de um metro.
fn column(bones: bool, errors: &[f32]) -> Package {
    let mut geometry = Geometry::default();
    let mut quad = |corners: [Vec3; 4], normal: Vec3| {
        let first = geometry.positions.len() as u32;
        for at in corners {
            geometry.positions.push(at.into());
            let tangent = normal.any_orthonormal_vector();
            geometry.frames.push(Frame::new(normal, tangent, 1.));
            geometry.paints.push(Paint {
                uv: [0.; 2],
                color: [255; 4],
            });
            if bones {
                let upper = ((at.y - 0.8) / 0.4).clamp(0., 1.);
                let set = influences(&[(0, 1. - upper), (1, upper)], 4).unwrap();
                geometry.influences.extend::<Vec<Influence>>(set);
            }
        }
        geometry
            .indices
            .extend([0, 1, 2, 0, 2, 3].map(|i| first + i));
    };
    for normal in [Vec3::X, Vec3::Z, Vec3::NEG_X, Vec3::NEG_Z] {
        let right = Vec3::Y.cross(normal) * 0.15;
        for ring in 0..20 {
            let [low, high] = [ring, ring + 1].map(|r| normal * 0.15 + Vec3::Y * r as f32 * 0.1);
            quad(
                [low - right, low + right, high + right, high - right],
                normal,
            );
        }
    }
    for (y, normal) in [(0., Vec3::NEG_Y), (2., Vec3::Y)] {
        let corner = |x: f32, z: f32| vec3(x * 0.15, y, z * 0.15 * normal.y);
        let corners = [
            corner(-1., 1.),
            corner(1., 1.),
            corner(1., -1.),
            corner(-1., -1.),
        ];
        quad(corners, normal);
    }
    geometry.reach = if bones { 4 } else { 0 };
    geometry.sections = vec![Section {
        material: 0,
        first: 0,
        count: geometry.indices.len() as u32,
    }];
    let lod = |&error| Lod {
        error,
        vertices: geometry.positions.len() as u32,
        indices: geometry.indices.len() as u32,
    };
    let mesh = Mesh {
        low: [-0.15, 0., -0.15],
        high: [0.15, 2., 0.15],
        lods: errors.iter().map(lod).collect(),
        skin: bones.then(|| Skin {
            joints: vec![0, 1],
            inverse_bind: vec![
                rows(Affine3A::IDENTITY),
                rows(Affine3A::from_translation(vec3(0., -1., 0.))),
            ],
        }),
        ..Default::default()
    };
    Package {
        catalog: cosmos_assets::Catalog {
            materials: vec![Material::default()],
            meshes: vec![mesh],
            ..Default::default()
        },
        geometry: vec![vec![geometry; errors.len()]],
        ..Default::default()
    }
}

/// Segundo quadro de um mundo que anda `dt` segundos entre um e outro.
fn after(dt: f32) -> Moment {
    Moment {
        now: dt,
        before: 0.,
    }
}

/// Triângulos no mundo, com a mesma conta que a placa faz.
fn posed(package: &Package, place: Affine3A, joints: &[Transform]) -> Vec<[Vec3; 3]> {
    let geometry = &package.geometry[0][0];
    let point = |i: u32| {
        let at = Vec3::from(geometry.positions[i as usize]);
        let skin = package.catalog.meshes[0].skin.as_ref();
        let Some(skin) = skin.filter(|_| !joints.is_empty()) else {
            return place.transform_point3(at);
        };
        let set = &geometry.influences[i as usize * 4..][..4];
        let pull = set.iter().map(|s| {
            let joint = usize::from(s.joint);
            let m = joints[joint].affine() * from_rows(&skin.inverse_bind[joint]);
            m.transform_point3(at) * (f32::from(s.weight) / 65535.)
        });
        place.transform_point3(pull.sum())
    };
    let faces = geometry.indices.as_chunks::<3>().0.iter();
    faces.map(|face| face.map(point)).collect()
}

/// Dono e profundidade do que fica à frente em cada pixel.
fn raster(view: View, movers: &[Vec<[Vec3; 3]>]) -> Vec<Option<(usize, f32)>> {
    // Perto é um na câmera e zero no mapa de sombra.
    let closer = |a: f32, b: f32| if view.shadow { a < b } else { a > b };
    let mut image = vec![None; (SIZE * SIZE) as usize];
    for (owner, triangles) in movers.iter().enumerate() {
        for corners in triangles {
            let [a, b, c] = corners.map(|corner| {
                let clip = view.matrix * corner.extend(1.);
                let p = clip.xyz() / clip.w;
                vec3((p.x + 1.) * 0.5, (1. - p.y) * 0.5, p.z / SIZE as f32) * SIZE as f32
            });
            let area = (b - a).xy().perp_dot((c - a).xy());
            let low = a.min(b).min(c).max(Vec3::ZERO).as_uvec3();
            let high = a.max(b).max(c).as_uvec3().min(glam::UVec3::splat(SIZE - 1));
            for y in low.y..=high.y {
                for x in low.x..=high.x {
                    let at = vec2(x as f32 + 0.5, y as f32 + 0.5);
                    let share = |p: Vec3, q: Vec3| (p.xy() - at).perp_dot(q.xy() - at) / area;
                    let [u, v, w] = [share(b, c), share(c, a), share(a, b)];
                    if area == 0. || u < 0. || v < 0. || w < 0. {
                        continue;
                    }
                    let depth = u * a.z + v * b.z + w * c.z;
                    let pixel: &mut Option<(usize, f32)> = &mut image[(y * SIZE + x) as usize];
                    if pixel.is_none_or(|(_, before)| closer(depth, before)) {
                        *pixel = Some((owner, depth));
                    }
                }
            }
        }
    }
    image
}

struct Studio {
    device: Device,
    queue: Queue,
    engine: Engine,
    empty: BindGroup,
}

impl Studio {
    fn new() -> Self {
        Self::with(Limits {
            geometry: Capacity {
                vertices: 20_000,
                skinned: 20_000,
                indices: 40_000,
                influences: 80_000,
            },
            world: Crowding {
                models: 16,
                placements: 1000,
                batches: 32,
                copies: 8000,
            },
            movers: 64,
            joints: 64,
            dents: 8000,
            views: 2,
            textures: u32::MAX,
        })
    }

    fn with(limits: Limits) -> Self {
        Self::lit(limits, FLAT)
    }

    /// `light` é a `scene_light` de quem usa.
    fn lit(limits: Limits, light: &str) -> Self {
        let (device, queue) = gpu();
        let nothing = device.create_bind_group_layout(&BindGroupLayoutDescriptor {
            label: None,
            entries: &[],
        });
        let target = Target {
            color: TextureFormat::Rgba8Unorm,
            motion: MOTION,
            outline: TextureFormat::Rgba8Unorm,
            depth: DEEP,
            map: MAP,
            shadow: [BIAS; 2],
        };
        let light = Lighting {
            source: &format!("{REST}{light}"),
            groups: [&nothing; 2],
        };
        let surfaces = Surfaces::new(&device, &queue, target, light, Texts::default());
        Self {
            engine: Engine::new(&device, limits, surfaces),
            empty: device.create_bind_group(&BindGroupDescriptor {
                label: None,
                layout: &nothing,
                entries: &[],
            }),
            device,
            queue,
        }
    }

    fn load(&mut self, package: &Package) -> usize {
        let Self {
            device,
            queue,
            engine,
            ..
        } = self;
        let loaded = engine.load(device, queue, package.clone()).unwrap();
        loaded.models.start
    }

    /// Cor, e profundidade em `f32`, de um passo. A cena vem com os que a precedem.
    fn shoot(&mut self, stage: Stage, view: usize) -> (Vec<[u8; 4]>, Vec<f32>) {
        let film = Film::new(&self.device);
        if stage == Stage::Solid {
            return self.film(&film);
        }
        let mut encoder = self.device.create_command_encoder(&Default::default());
        self.engine.prepare(&self.queue, &mut encoder, None);
        self.pass(&mut encoder, &film, stage, true, |engine, pass| {
            engine.draw(pass, stage, view);
        });
        self.queue.submit([encoder.finish()]);
        film.develop(&self.device, &self.queue, stage)
    }

    fn pass(
        &self,
        encoder: &mut CommandEncoder,
        film: &Film,
        stage: Stage,
        fresh: bool,
        draw: impl FnOnce(&Engine, &mut RenderPass<'_>),
    ) {
        // A cor começa vazia sobre a profundidade que o contorno deixou.
        let colored = matches!(stage, Stage::Solid | Stage::Glass);
        let bare = matches!(stage, Stage::Shadow | Stage::Lamp);
        let beside = if colored { &film.motion } else { &film.owner };
        let views = [&film.color, beside, film.depth(stage)];
        let views = views.map(|t| t.create_view(&Default::default()));
        let attachments = [&views[0], &views[1]].map(|view| {
            Some(RenderPassColorAttachment {
                view,
                depth_slice: None,
                resolve_target: None,
                ops: Operations {
                    load: if fresh || colored {
                        LoadOp::Clear(Color::TRANSPARENT)
                    } else {
                        LoadOp::Load
                    },
                    store: StoreOp::Store,
                },
            })
        });
        let mut pass = encoder.begin_render_pass(&RenderPassDescriptor {
            color_attachments: if bare { &[] } else { &attachments },
            depth_stencil_attachment: Some(RenderPassDepthStencilAttachment {
                view: &views[2],
                depth_ops: Some(Operations {
                    load: if fresh && !colored {
                        LoadOp::Clear(if bare { 1. } else { 0. })
                    } else {
                        LoadOp::Load
                    },
                    store: StoreOp::Store,
                }),
                stencil_ops: (stage == Stage::Outline).then_some(Operations {
                    load: if fresh {
                        LoadOp::Clear(0)
                    } else {
                        LoadOp::Load
                    },
                    store: StoreOp::Store,
                }),
            }),
            ..Default::default()
        });
        if !bare {
            pass.set_bind_group(0, &self.empty, &[]);
            pass.set_bind_group(1, &self.empty, &[]);
        }
        draw(&self.engine, &mut pass);
    }
}

fn look(eye: Vec3, at: Vec3) -> (View, Lens) {
    let matrix = Mat4::perspective_rh(0.8, 1., 100., 0.1) * Mat4::look_at_rh(eye, at, Vec3::Y);
    (
        View {
            matrix,
            ..Default::default()
        },
        Lens::new(eye, 0.8, SIZE as f32),
    )
}

impl Studio {
    /// Lotes que a lista desenha, e quantos há.
    fn drawn(&self, list: List) -> [usize; 2] {
        self.engine.world.drawn(list)
    }

    fn list(&self, list: List) -> Vec<(u32, usize, i8)> {
        let Engine { world, models, .. } = &self.engine;
        world.listed(&self.device, &self.queue, models, list)
    }

    /// Um quadro inteiro, pintado duas vezes sobre o mesmo preparo, como na foto.
    fn film(&mut self, film: &Film) -> (Vec<[u8; 4]>, Vec<f32>) {
        let mut encoder = self.device.create_command_encoder(&Default::default());
        self.engine.prepare(&self.queue, &mut encoder, None);
        let watch = film.watch(self);
        for _ in 0..2 {
            let stage = Stage::Outline;
            self.pass(&mut encoder, film, stage, true, |engine, pass| {
                engine.draw(pass, stage, 0);
            });
            self.engine.occlude(&mut encoder, &watch, None);
            self.pass(&mut encoder, film, stage, false, Engine::draw_late);
            self.pass(&mut encoder, film, Stage::Solid, true, |engine, pass| {
                engine.draw(pass, Stage::Solid, 0);
                engine.resolve(pass, &watch);
            });
        }
        self.queue.submit([encoder.finish()]);
        let (color, depth) = film.develop(&self.device, &self.queue, Stage::Solid);
        // A cor só entra na profundidade exata: um pixel a menos seria um furo.
        for ([r, g, b, _], depth) in color.iter().zip(&depth) {
            assert_eq!([r, g, b] != [&0; 3], *depth > 0.);
        }
        (color, depth)
    }
}

/// Alvos de um passo.
struct Film {
    color: Texture,
    motion: Texture,
    owner: Texture,
    depth: Texture,
    /// Mapa de sombra.
    map: Texture,
}

impl Film {
    fn new(device: &Device) -> Self {
        let texture = |format, usage| {
            device.create_texture(&TextureDescriptor {
                label: None,
                size: Extent3d {
                    width: SIZE,
                    height: SIZE,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: TextureDimension::D2,
                format,
                usage: usage | TextureUsages::RENDER_ATTACHMENT | TextureUsages::COPY_SRC,
                view_formats: &[],
            })
        };
        let read = TextureUsages::TEXTURE_BINDING;
        Self {
            color: texture(TextureFormat::Rgba8Unorm, TextureUsages::empty()),
            motion: texture(MOTION, TextureUsages::empty()),
            owner: texture(OWNER, read),
            depth: texture(DEEP, read),
            map: texture(MAP, TextureUsages::empty()),
        }
    }

    fn depth(&self, stage: Stage) -> &Texture {
        match stage {
            Stage::Shadow | Stage::Lamp => &self.map,
            _ => &self.depth,
        }
    }

    fn watch(&self, studio: &Studio) -> Watch {
        let depth = self.depth.create_view(&TextureViewDescriptor {
            aspect: TextureAspect::DepthOnly,
            ..Default::default()
        });
        let owners = self.owner.create_view(&Default::default());
        studio.engine.watch(&studio.device, &depth, &owners)
    }

    fn develop(&self, device: &Device, queue: &Queue, stage: Stage) -> (Vec<[u8; 4]>, Vec<f32>) {
        let depth = read_image(device, queue, self.depth(stage));
        (
            read_image(device, queue, &self.color),
            depth.into_iter().map(f32::from_le_bytes).collect(),
        )
    }
}

fn views() -> ([View; 2], Lens) {
    let eye = vec3(0.4, 1.3, 5.);
    let camera =
        Mat4::perspective_rh(0.8, 1., 20., 0.5) * Mat4::look_at_rh(eye, vec3(0., 0.9, 0.), Vec3::Y);
    let sun = Mat4::orthographic_rh(-3., 3., -3., 3., 0.1, 12.)
        * Mat4::look_at_rh(vec3(3., 6., 2.), Vec3::ZERO, Vec3::Y);
    let view = |matrix, shadow| View {
        matrix,
        shadow,
        ..Default::default()
    };
    (
        [view(camera, false), view(sun, true)],
        Lens::new(eye, 0.8, SIZE as f32),
    )
}

/// Confere imagem contra imagem, tolerando só a borda dos triângulos.
fn compare(
    expected: &[Option<(usize, f32)>],
    agrees: impl Fn(usize, Option<(usize, f32)>) -> bool,
) {
    let covered = expected.iter().flatten().count();
    let wrong = (0..expected.len()).filter(|&i| !agrees(i, expected[i]));
    let wrong = wrong.count();
    assert!(covered > 2000, "a cena quase não aparece: {covered}");
    assert!(wrong * 200 < covered, "{wrong} de {covered} pixels");
}

#[test]
fn every_stage_shows_what_the_cpu_expects() {
    let mut studio = Studio::new();
    let (views, lens) = views();
    let (soft, stiff) = (column(true, &[0.]), column(false, &[0.]));
    // O segundo arquivo começa no meio dos buffers.
    let stiff_model = studio.load(&stiff);
    let soft_model = studio.load(&soft);

    let bend = |angle: f32| {
        [
            Transform::IDENTITY,
            Transform::new(Quat::from_rotation_z(angle), Vec3::Y),
        ]
    };
    let poses = [bend(1.2), bend(-0.7)];
    let at = |x: f32, z: f32, turn: f32| {
        Affine3A::from_rotation_translation(Quat::from_rotation_y(turn), vec3(x, 0., z))
    };
    let movers = [
        (
            &soft,
            soft_model,
            at(-0.6, 0., 0.5),
            &poses[0][..],
            [255, 0, 0, 255],
        ),
        (
            &stiff,
            stiff_model,
            at(0.1, -1., 0.3),
            &[][..],
            [0, 255, 0, 255],
        ),
        (
            &soft,
            soft_model,
            at(0.8, 0.3, 2.),
            &poses[1][..],
            [0, 0, 255, 255],
        ),
        // Atrás da câmera e fora do mapa de sombra: não pode custar pele.
        (&soft, soft_model, at(0., 30., 0.), &poses[1][..], [255; 4]),
    ];
    studio.engine.begin(&studio.queue, &views, lens, after(0.1));
    for (_, model, place, joints, tint) in movers {
        let mover = Mover {
            model,
            place,
            joints,
            tint,
            ..Default::default()
        };
        studio.engine.add(&mover, &mut Trail::settled(0));
    }
    let one = soft.geometry[0][0].positions.len() as u32;
    assert_eq!(studio.engine.skinned(), 2 * one);

    let world: Vec<_> = movers[..3]
        .iter()
        .map(|(package, _, place, joints, _)| posed(package, *place, joints))
        .collect();
    let [camera, sun] = views.map(|view| raster(view, &world));
    let (color, depth) = studio.shoot(Stage::Solid, 0);
    compare(&camera, |i, hit| match hit {
        Some((owner, z)) => color[i][owner] == 255 && (depth[i] - z).abs() < 1e-3,
        None => depth[i] == 0.,
    });
    let (_, depth) = studio.shoot(Stage::Shadow, 1);
    // A folga da sombra afasta a superfície da luz, nunca a aproxima.
    compare(&sun, |i, hit| match hit {
        Some((_, z)) => (-1e-3..3e-3).contains(&(depth[i] - z)),
        None => depth[i] == 1.,
    });
    let (normal, depth) = studio.shoot(Stage::Outline, 0);
    compare(&camera, |i, hit| match hit {
        // A coluna rígida tem quatro lados planos e a câmera vê dois.
        Some((1, z)) => {
            let n = Vec3::from([0, 1, 2].map(|c| f32::from(normal[i][c]) / 127.5 - 1.));
            let faces = [Vec3::X, Vec3::Z, Vec3::NEG_X, Vec3::NEG_Z];
            let near = faces.map(|face| Quat::from_rotation_y(0.3) * face);
            near.iter()
                .any(|face| face.distance(n) < 0.02 && face.z > 0.)
                && (depth[i] - z).abs() < 1e-3
        }
        Some((_, z)) => (depth[i] - z).abs() < 1e-3,
        None => depth[i] == 0.,
    });
}

#[test]
fn changing_detail_opens_no_hole() {
    let mut studio = Studio::new();
    let (views, lens) = views();
    // Dois níveis com a mesma forma: a imagem não pode mudar em nada.
    let package = column(true, &[0., 1e-6]);
    let model = studio.load(&package);
    let joints = [
        Transform::IDENTITY,
        Transform::new(Quat::from_rotation_z(0.9), Vec3::Y),
    ];
    let mover = Mover {
        model,
        joints: &joints,
        ..Default::default()
    };
    let world = [posed(&package, mover.place, &joints)];
    let expected = raster(views[0], &world);
    let one = package.geometry[0][0].positions.len() as u32;
    let mut trail = Trail::settled(0);
    let mut fading = 0;
    for _ in 0..8 {
        studio
            .engine
            .begin(&studio.queue, &views, lens, after(0.05));
        studio.engine.add(&mover, &mut trail);
        fading += u32::from(studio.engine.skinned() == 2 * one);
        let (_, depth) = studio.shoot(Stage::Solid, 0);
        compare(&expected, |i, hit| match hit {
            Some((_, z)) => (depth[i] - z).abs() < 1e-3,
            None => depth[i] == 0.,
        });
    }
    assert_eq!(trail.level, lod::Level::settled(1));
    assert!(fading >= 3, "{fading}");
}

#[test]
fn the_last_pose_is_kept_for_the_motion_vectors() {
    use super::testing::read;
    let mut studio = Studio::new();
    let (views, lens) = views();
    let package = column(true, &[0.]);
    let model = studio.load(&package);
    let count = package.geometry[0][0].positions.len() as u32;
    let mut trails = [Trail::settled(0); 2];
    let mut last: Option<Vec<Vec3>> = None;
    for frame in 0..6 {
        let angle = frame as f32 * 0.3;
        let joints = [
            Transform::IDENTITY,
            Transform::new(Quat::from_rotation_z(angle), Vec3::Y),
        ];
        // O segundo só entra em metade dos quadros, e a pele do primeiro muda de
        // lugar na memória. No quarto quadro o primeiro não aparece.
        let place = Affine3A::from_rotation_translation(
            Quat::from_rotation_y(angle),
            Vec3::X * frame as f32 * 0.1,
        );
        studio
            .engine
            .begin(&studio.queue, &views, lens, after(0.02));
        for (who, trail) in trails.iter_mut().enumerate().rev() {
            if (who == 1 && frame % 2 == 0) || (who == 0 && frame == 3) {
                continue;
            }
            let mover = Mover {
                model,
                place,
                joints: &joints,
                ..Default::default()
            };
            studio.engine.add(&mover, trail);
        }
        let mut encoder = studio.device.create_command_encoder(&Default::default());
        studio.engine.prepare(&studio.queue, &mut encoder, None);
        studio.queue.submit([encoder.finish()]);
        if frame == 3 {
            last = None;
            continue;
        }
        // O primeiro é o último a entrar.
        let at = (frame % 2) as u32;
        let entry = |buffer: &Buffer, first: u32| {
            let raw: Vec<[u32; 16]> = read(&studio.device, &studio.queue, buffer, first + at, 1);
            let place: [f32; 12] = std::array::from_fn(|i| f32::from_bits(raw[0][i]));
            let positions: Vec<[f32; 3]> = read(
                &studio.device,
                &studio.queue,
                &studio.engine.pool.positions,
                raw[0][12],
                count,
            );
            let place = from_rows(&place);
            let world = positions
                .iter()
                .map(|p| place.transform_point3((*p).into()));
            world.collect::<Vec<Vec3>>()
        };
        let now = entry(&studio.engine.objects, studio.engine.moving);
        let before = entry(&studio.engine.pasts, 0);
        let expected = last.as_ref().unwrap_or(&now);
        let farthest = |a: &[Vec3], b: &[Vec3]| {
            let far = a.iter().zip(b).map(|(a, b)| a.distance(*b));
            far.fold(0., f32::max)
        };
        assert!(farthest(&before, expected) < 1e-5, "quadro {frame}");
        assert!(last.is_none() || farthest(&before, &now) > 0.1);
        last = Some(now);
    }
}
