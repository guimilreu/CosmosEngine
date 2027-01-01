//! Fotografa um modelo convertido, parado ou em movimento, para conferir a
//! conversão sem abrir o jogo. Em movimento, o corpo anda sobre um chão
//! quadriculado de meio em meio metro: pé que desliza aparece.
//!
//!   view <saida.png> <modelo.pza> [movimentos.pza clipe] [quadros=1]
//!        [giro=0.5] [longe=3.2] [alvo=0.95] [altura=1.4] [tela=420x720]
//!        [nivel=0] [de=0] [passo=0.1] [cima=8a9b6c] [baixo=39424e]
//!        [sujeira=0] [sangue=0] [ferida=0] [molhado=0]

#[allow(dead_code, unused_imports)]
#[path = "../../render/src/engine/mod.rs"]
mod engine;
#[allow(dead_code)]
#[path = "../../render/src/engine/testing.rs"]
mod testing;

use cosmos_animation::{Clip, Skeleton, Transform};
use cosmos_assets::{
    Asset, Catalog, Frame, Geometry, Lod, Material, Mesh, Package, Paint, Section,
};
use engine::{
    Capacity, Crowding, Engine, Lens, Lighting, Limits, Moment, Mover, OWNER, Stage, Surfaces,
    Target, Texts, Trail, View, Wear,
};
use glam::{Affine3A, Mat4, Vec3, vec3};
use std::{collections::HashMap, error::Error, fs::File, io::BufWriter, ops::Range, path::Path};
use wgpu::*;

const COLOR: TextureFormat = TextureFormat::Rgba8UnormSrgb;
const MOTION: TextureFormat = TextureFormat::Rg16Float;
const OUTLINE: TextureFormat = TextureFormat::Rgba8Unorm;
const DEPTH: TextureFormat = TextureFormat::Depth32FloatStencil8;
const MAP: TextureFormat = TextureFormat::Depth32Float;
const SHADOW: u32 = 2048;
const FOV: f32 = 0.55;

struct Choices {
    options: HashMap<String, String>,
}

impl Choices {
    fn number(&self, name: &str, normal: f32) -> Result<f32, Box<dyn Error>> {
        Ok(match self.options.get(name) {
            Some(text) => text.parse()?,
            None => normal,
        })
    }

    /// Cor em hexadecimal de sRGB, entregue linear.
    fn color(&self, name: &str) -> Result<[f32; 3], Box<dyn Error>> {
        let Some(text) = self.options.get(name) else {
            return Ok([1.; 3]);
        };
        let hex = u32::from_str_radix(text, 16)?;
        Ok([16, 8, 0].map(|shift| ((hex >> shift & 255) as f32 / 255.).powf(2.2)))
    }
}

fn main() -> Result<(), Box<dyn Error>> {
    let (options, files): (Vec<String>, Vec<String>) =
        std::env::args().skip(1).partition(|a| a.contains('='));
    let options = options.iter().filter_map(|o| o.split_once('='));
    let choices = Choices {
        options: options.map(|(a, b)| (a.into(), b.into())).collect(),
    };
    let [output, model, moves @ ..] = &files[..] else {
        return Err(
            "uso: view <saida.png> <modelo.pza> [movimentos.pza clipe] [opção=valor]".into(),
        );
    };
    let mut package = Asset::load(Path::new(model))?.read_all()?;
    let clip = match moves {
        [file, name] => Some(find_clip(Path::new(file), name)?),
        _ => None,
    };
    let size = choices.options.get("tela").map_or("420x720", |s| s);
    let (width, height) = size.split_once('x').ok_or("tela=LARGURAxALTURA")?;
    let size = [width.parse()?, height.parse()?];
    let count = choices.number("quadros", 1.)? as u32;
    let level = choices.number("nivel", 0.)? as usize;
    for (mesh, levels) in package.catalog.meshes.iter_mut().zip(&mut package.geometry) {
        let skipped = level.min(levels.len() - 1);
        mesh.lods.drain(..skipped);
        levels.drain(..skipped);
    }

    let mut camera = Camera::new(size, package);
    let mut image = vec![0; (size[0] * count * size[1] * 4) as usize];
    for i in 0..count {
        let start = choices.number("de", 0.)?;
        let seconds = start + i as f32 * choices.number("passo", 0.1)?;
        let shot = camera.shoot(&choices, clip.as_ref(), seconds)?;
        for (y, row) in shot.chunks_exact(size[0] as usize).enumerate() {
            let at = (y as u32 * count + i) * size[0] * 4;
            let row = row.as_flattened();
            image[at as usize..][..row.len()].copy_from_slice(row);
        }
    }
    let file = BufWriter::new(File::create(output)?);
    let mut encoder = png::Encoder::new(file, size[0] * count, size[1]);
    encoder.set_color(png::ColorType::Rgba);
    encoder.write_header()?.write_image_data(&image)?;
    Ok(())
}

fn find_clip(file: &Path, name: &str) -> Result<Clip, Box<dyn Error>> {
    let mut asset = Asset::load(file)?;
    let names = &asset.catalog().clips;
    let index = names
        .iter()
        .position(|n| n == name)
        .ok_or_else(|| format!("clipes: {}", names.join(", ")))?;
    Ok(asset.clip(index)?)
}

/// Chão de 40 metros, com casas de meio metro.
fn floor() -> Package {
    let mut geometry = Geometry::default();
    for z in -40..40 {
        for x in -40..40 {
            let first = geometry.positions.len() as u32;
            let shade = if (x + z) & 1 == 0 { 118 } else { 92 };
            for (u, v) in [(0, 0), (0, 1), (1, 1), (1, 0)] {
                let at = [(x + u) as f32 * 0.5, 0., (z + v) as f32 * 0.5];
                geometry.positions.push(at);
                geometry.frames.push(Frame::new(Vec3::Y, Vec3::X, 1.));
                geometry.paints.push(Paint {
                    uv: [0.; 2],
                    color: [shade, shade, shade, 255],
                });
            }
            let corners = [0, 1, 2, 0, 2, 3].map(|i| first + i);
            geometry.indices.extend(corners);
        }
    }
    geometry.sections = vec![Section {
        material: 0,
        first: 0,
        count: geometry.indices.len() as u32,
    }];
    let mesh = Mesh {
        low: [-20., 0., -20.],
        high: [20., 0., 20.],
        lods: vec![Lod {
            error: 0.,
            vertices: geometry.positions.len() as u32,
            indices: geometry.indices.len() as u32,
        }],
        ..Default::default()
    };
    Package {
        catalog: Catalog {
            materials: vec![Material::default()],
            meshes: vec![mesh],
            ..Default::default()
        },
        geometry: vec![vec![geometry]],
        ..Default::default()
    }
}

struct Camera {
    device: Device,
    queue: Queue,
    engine: Engine,
    size: [u32; 2],
    skeleton: Option<Skeleton>,
    floor: usize,
    models: Range<usize>,
    studio: Buffer,
    light: BindGroup,
    nothing: BindGroup,
    sun_map: TextureView,
}

impl Camera {
    fn new(size: [u32; 2], package: Package) -> Self {
        let (device, queue) = testing::gpu();
        let nothing = device.create_bind_group_layout(&BindGroupLayoutDescriptor {
            label: None,
            entries: &[],
        });
        let entry = |binding, visibility, ty| BindGroupLayoutEntry {
            binding,
            visibility,
            ty,
            count: None,
        };
        let layout = device.create_bind_group_layout(&BindGroupLayoutDescriptor {
            label: Some("Estúdio"),
            entries: &[
                entry(
                    0,
                    ShaderStages::FRAGMENT,
                    BindingType::Buffer {
                        ty: BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                ),
                entry(
                    1,
                    ShaderStages::FRAGMENT,
                    BindingType::Texture {
                        sample_type: TextureSampleType::Depth,
                        view_dimension: TextureViewDimension::D2,
                        multisampled: false,
                    },
                ),
                entry(
                    2,
                    ShaderStages::FRAGMENT,
                    BindingType::Sampler(SamplerBindingType::Comparison),
                ),
            ],
        });
        let studio = device.create_buffer(&BufferDescriptor {
            label: Some("Estúdio"),
            size: 96,
            usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let sun_map = target(&device, [SHADOW; 2], MAP).create_view(&Default::default());
        let sampler = device.create_sampler(&SamplerDescriptor {
            mag_filter: FilterMode::Linear,
            min_filter: FilterMode::Linear,
            compare: Some(CompareFunction::LessEqual),
            ..Default::default()
        });
        let light = device.create_bind_group(&BindGroupDescriptor {
            label: Some("Estúdio"),
            layout: &layout,
            entries: &[
                BindGroupEntry {
                    binding: 0,
                    resource: studio.as_entire_binding(),
                },
                BindGroupEntry {
                    binding: 1,
                    resource: BindingResource::TextureView(&sun_map),
                },
                BindGroupEntry {
                    binding: 2,
                    resource: BindingResource::Sampler(&sampler),
                },
            ],
        });
        let limits = Limits {
            geometry: Capacity {
                vertices: 1 << 20,
                skinned: 1 << 18,
                indices: 1 << 22,
                influences: 1 << 22,
            },
            world: Crowding {
                models: 64,
                placements: 1,
                batches: 2,
                copies: 1,
            },
            movers: 64,
            joints: 1024,
            dents: 0,
            views: 2,
            textures: u32::MAX,
        };
        let formats = Target {
            color: COLOR,
            motion: MOTION,
            outline: OUTLINE,
            depth: DEPTH,
            map: MAP,
            shadow: [DepthBiasState {
                constant: 2,
                slope_scale: 1.75,
                clamp: 0.0015,
            }; 2],
        };
        let lighting = Lighting {
            source: include_str!("view.wgsl"),
            groups: [&layout, &nothing],
        };
        let surfaces = Surfaces::new(&device, &queue, formats, lighting, Texts::default());
        let mut engine = Engine::new(&device, limits, surfaces);
        let mut load = |package| {
            let loaded = engine.load(&device, &queue, package);
            loaded.expect("modelo grande demais para o visualizador")
        };
        let skeleton = package.catalog.skeleton.clone();
        let floor = load(floor()).models.start;
        let models = load(package).models;
        Self {
            floor,
            models,
            engine,
            size,
            skeleton,
            studio,
            light,
            nothing: device.create_bind_group(&BindGroupDescriptor {
                label: None,
                layout: &nothing,
                entries: &[],
            }),
            sun_map,
            device,
            queue,
        }
    }

    fn shoot(
        &mut self,
        choices: &Choices,
        clip: Option<&Clip>,
        seconds: f32,
    ) -> Result<Vec<[u8; 4]>, Box<dyn Error>> {
        let mut joints = Vec::new();
        let mut ahead = 0.;
        if let Some(skeleton) = &self.skeleton {
            let mut local = skeleton.rest().to_vec();
            if let Some(clip) = clip {
                if !clip.fits(skeleton) {
                    return Err("o clipe é de outro esqueleto".into());
                }
                let duration = clip.duration();
                let turns = (seconds / duration).floor();
                clip.sample(skeleton, seconds - turns * duration, &mut local);
                ahead = turns * clip.stride() + clip.travel(seconds - turns * duration);
            }
            joints = vec![Transform::IDENTITY; skeleton.len()];
            skeleton.to_model(&local, &mut joints);
        }
        let at = Vec3::NEG_Z * ahead;
        let place = Affine3A::from_translation(at);

        let turn = choices.number("giro", 0.5)?;
        let away = choices.number("longe", 3.2)?;
        let aim = at + Vec3::Y * choices.number("alvo", 0.95)?;
        // O modelo olha para -Z: giro zero o vê de frente.
        let eye = at
            + vec3(
                -turn.sin() * away,
                choices.number("altura", 1.4)?,
                -turn.cos() * away,
            );
        let [width, height] = self.size;
        // Perto é um e longe é zero, como no jogo.
        let camera = Mat4::perspective_rh(FOV, width as f32 / height as f32, 60., 0.05)
            * Mat4::look_at_rh(eye, aim, Vec3::Y);
        let sun = vec3(-0.55, 0.9, -0.5).normalize();
        let sun_view = Mat4::orthographic_rh(-3.2, 3.2, -3.2, 3.2, 1., 20.)
            * Mat4::look_at_rh(aim + sun * 10., aim, Vec3::Y);
        let mut studio = [0_f32; 24];
        studio[..16].copy_from_slice(&sun_view.to_cols_array());
        studio[16..19].copy_from_slice(&sun.to_array());
        studio[20..23].copy_from_slice(&eye.to_array());
        let bytes = bytemuck::cast_slice(&studio);
        self.queue.write_buffer(&self.studio, 0, bytes);

        let views = [(camera, false), (sun_view, true)];
        let views = views.map(|(matrix, shadow)| View {
            matrix,
            shadow,
            ..Default::default()
        });
        // Sempre o primeiro nível que sobrou.
        let lens = Lens::new(eye, 1., 1e9);
        self.engine
            .begin(&self.queue, &views, lens, Moment::default());
        let [r, g, b] = choices.color("cima")?.map(|v| (v * 255.).round() as u8);
        let wear = Wear {
            lower: choices.color("baixo")?,
            dirt: choices.number("sujeira", 0.)?,
            blood: choices.number("sangue", 0.)?,
            wound: choices.number("ferida", 0.)?,
            wet: choices.number("molhado", 0.)?,
        };
        for model in self.models.clone() {
            let mover = Mover {
                model,
                place,
                joints: &joints,
                tint: [r, g, b, 255],
                wear,
                ..Default::default()
            };
            self.engine.add(&mover, &mut Trail::settled(0));
        }
        let ground = Mover {
            model: self.floor,
            ..Default::default()
        };
        self.engine.add(&ground, &mut Trail::settled(0));

        let color = target(&self.device, self.size, COLOR);
        let view = |texture: &Texture| texture.create_view(&Default::default());
        let texture = |format| view(&target(&self.device, self.size, format));
        let (shown, depth) = (view(&color), texture(DEPTH));
        let (normal, owner, motion) = (texture(OUTLINE), texture(OWNER), texture(MOTION));
        let mut encoder = self.device.create_command_encoder(&Default::default());
        self.engine.prepare(&self.queue, &mut encoder, None);
        let deep = |view, load, marked: bool| RenderPassDepthStencilAttachment {
            view,
            depth_ops: Some(Operations {
                load,
                store: StoreOp::Store,
            }),
            stencil_ops: marked.then(Operations::default),
        };
        let over = |view, r, g, b, store| {
            let load = LoadOp::Clear(Color { r, g, b, a: 1. });
            Some(RenderPassColorAttachment {
                view,
                depth_slice: None,
                resolve_target: None,
                ops: Operations { load, store },
            })
        };
        let mut pass = encoder.begin_render_pass(&RenderPassDescriptor {
            label: Some("Sombra"),
            depth_stencil_attachment: Some(deep(&self.sun_map, LoadOp::Clear(1.), false)),
            ..Default::default()
        });
        self.engine.draw(&mut pass, Stage::Shadow, 1);
        drop(pass);
        // A cor só entra na profundidade que o contorno deixou.
        let mut pass = encoder.begin_render_pass(&RenderPassDescriptor {
            label: Some("Contorno"),
            color_attachments: &[
                over(&normal, 0., 0., 0., StoreOp::Discard),
                over(&owner, 0., 0., 0., StoreOp::Discard),
            ],
            depth_stencil_attachment: Some(deep(&depth, LoadOp::Clear(0.), true)),
            ..Default::default()
        });
        pass.set_bind_group(0, &self.light, &[]);
        pass.set_bind_group(1, &self.nothing, &[]);
        self.engine.draw(&mut pass, Stage::Outline, 0);
        drop(pass);
        let mut pass = encoder.begin_render_pass(&RenderPassDescriptor {
            label: Some("Cor"),
            color_attachments: &[
                over(&shown, 0.42, 0.47, 0.54, StoreOp::Store),
                over(&motion, 0., 0., 0., StoreOp::Discard),
            ],
            depth_stencil_attachment: Some(deep(&depth, LoadOp::Load, false)),
            ..Default::default()
        });
        for stage in [Stage::Solid, Stage::Glass] {
            pass.set_bind_group(0, &self.light, &[]);
            pass.set_bind_group(1, &self.nothing, &[]);
            self.engine.draw(&mut pass, stage, 0);
        }
        drop(pass);
        self.queue.submit([encoder.finish()]);
        // O jogo guarda outra coisa no alfa; aqui ele deixaria a foto vazada.
        let mut pixels = testing::read_image(&self.device, &self.queue, &color);
        pixels.iter_mut().for_each(|p| p[3] = 255);
        Ok(pixels)
    }
}

fn target(device: &Device, [width, height]: [u32; 2], format: TextureFormat) -> Texture {
    device.create_texture(&TextureDescriptor {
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
        usage: TextureUsages::TEXTURE_BINDING
            | TextureUsages::COPY_SRC
            | TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
    })
}
