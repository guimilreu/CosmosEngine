//! Cenas desenhadas pela conta, com o tremor de verdade, passadas pela reconstrução.

use super::*;
use crate::{
    engine::testing::{gpu, read_image},
    shaders::baked,
};

const OUTER: [u32; 2] = [192, 108];
/// Quadros para o histórico encher.
const SETTLED: u32 = 60;

/// Espelha Scene em scene.wgsl.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Scene {
    jitter: [f32; 2],
    scale: [f32; 2],
    /// Centro da mão em pixels da tela, e o que ela andou em fração da tela.
    hand: [f32; 2],
    moved: [f32; 2],
    lens: [f32; 4],
}

struct Stage {
    device: Device,
    queue: Queue,
    temporal: Temporal,
    draw: RenderPipeline,
    develop: RenderPipeline,
}

fn texture(device: &Device, [width, height]: [u32; 2], format: TextureFormat) -> Texture {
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
        usage: TextureUsages::RENDER_ATTACHMENT
            | TextureUsages::TEXTURE_BINDING
            | TextureUsages::COPY_SRC,
        view_formats: &[],
    })
}

impl Stage {
    fn new() -> Self {
        let (device, queue) = gpu();
        let module = device.create_shader_module(include_wgsl!("scene.wgsl"));
        let pipeline =
            |entry, targets: &[Option<ColorTargetState>], depth: Option<TextureFormat>| {
                device.create_render_pipeline(&RenderPipelineDescriptor {
                    label: Some(entry),
                    layout: None,
                    vertex: VertexState {
                        module: &module,
                        entry_point: Some("triangle"),
                        buffers: &[],
                        compilation_options: Default::default(),
                    },
                    fragment: Some(FragmentState {
                        module: &module,
                        entry_point: Some(entry),
                        targets,
                        compilation_options: Default::default(),
                    }),
                    primitive: Default::default(),
                    depth_stencil: depth.map(|format| DepthStencilState {
                        format,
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
        let seen = [HDR, TextureFormat::Rg16Float, TextureFormat::Rgba8Unorm];
        let seen = seen.map(|format| Some(format.into()));
        let shown = [Some(TextureFormat::Rgba8Unorm.into())];
        Self {
            temporal: Temporal::new(
                &device,
                &crate::Quality::ULTRA
                    .samples
                    .over(&crate::Area::default(), &baked),
            ),
            draw: pipeline("draw", &seen, Some(TextureFormat::Depth32Float)),
            develop: pipeline("develop", &shown, None),
            device,
            queue,
        }
    }

    /// A imagem de cada quadro a partir de `from`, com a mão onde `path` a põe. O alfa é
    /// a parte cheia do histórico.
    fn film(&self, from: u32, to: u32, path: impl Fn(u32) -> [f32; 2]) -> Vec<Vec<[u8; 4]>> {
        self.film_by(Upscaler::Engine, from, to, path)
    }

    fn film_by(
        &self,
        upscaler: Upscaler,
        from: u32,
        to: u32,
        path: impl Fn(u32) -> [f32; 2],
    ) -> Vec<Vec<[u8; 4]>> {
        let device = &self.device;
        let inner = inner(OUTER, crate::SCALE);
        let make = |size, format| texture(device, size, format).create_view(&Default::default());
        let color = make(inner, HDR);
        let [motion, facing, depth, exposure] = [
            (inner, TextureFormat::Rg16Float),
            (inner, TextureFormat::Rgba8Unorm),
            (inner, TextureFormat::Depth32Float),
            ([1; 2], HDR),
        ]
        .map(|(size, format)| [0, 1].map(|_| make(size, format)));
        let sources = Sources {
            color: &color,
            motion: motion.each_ref(),
            depth: depth.each_ref(),
            facing: facing.each_ref(),
            exposure: exposure.each_ref(),
        };
        let reel = {
            let history = crate::Quality::ULTRA.samples.history;
            Reel::new(
                device,
                &self.queue,
                &self.temporal,
                OUTER,
                (history, upscaler),
                sources,
            )
        };
        let shown = texture(device, OUTER, TextureFormat::Rgba8Unorm);
        let target = shown.create_view(&Default::default());
        let scene = device.create_buffer(&BufferDescriptor {
            label: None,
            size: size_of::<Scene>() as u64,
            usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let bind = |pipeline: &RenderPipeline, resource| {
            device.create_bind_group(&BindGroupDescriptor {
                label: None,
                layout: &pipeline.get_bind_group_layout(0),
                entries: &[BindGroupEntry {
                    binding: 0,
                    resource,
                }],
            })
        };
        let drawn = bind(&self.draw, scene.as_entire_binding());
        let images = reel.images.each_ref();
        let images = images.map(|image| bind(&self.develop, BindingResource::TextureView(image)));
        let camera = Camera::default();
        let size = inner.map(|n| n as f32);
        let attach = |view, load| {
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
        let clear = LoadOp::Clear(Color::BLACK);
        let mut film = Vec::new();
        for frame in 0..to {
            let now = frame as usize % 2;
            let (_, shot) = reel.aim(&self.queue, &camera, frame as f32 / 60., Take::Next);
            let [x, y, ..] = shot.jitter;
            let (hand, before) = (path(frame), path(frame.saturating_sub(1)));
            let state = Scene {
                jitter: [x * size[0] * 0.5, -y * size[1] * 0.5],
                scale: [0, 1].map(|i| OUTER[i] as f32 / size[i]),
                hand,
                moved: [0, 1].map(|i| (hand[i] - before[i]) / OUTER[i] as f32),
                lens: camera.lens(),
            };
            self.queue
                .write_buffer(&scene, 0, bytemuck::bytes_of(&state));
            let mut encoder = device.create_command_encoder(&Default::default());
            {
                let mut pass = encoder.begin_render_pass(&RenderPassDescriptor {
                    color_attachments: &[&color, &motion[now], &facing[now]]
                        .map(|view| attach(view, clear)),
                    depth_stencil_attachment: Some(RenderPassDepthStencilAttachment {
                        view: &depth[now],
                        depth_ops: Some(Operations {
                            load: LoadOp::Clear(0.),
                            store: StoreOp::Store,
                        }),
                        stencil_ops: None,
                    }),
                    ..Default::default()
                });
                pass.set_pipeline(&self.draw);
                pass.set_bind_group(0, &drawn, &[]);
                pass.draw(0..3, 0..1);
            }
            reel.rebuild(&mut encoder, &self.temporal, now, None);
            {
                let mut pass = encoder.begin_render_pass(&RenderPassDescriptor {
                    color_attachments: &[attach(&target, clear)],
                    ..Default::default()
                });
                pass.set_pipeline(&self.develop);
                pass.set_bind_group(0, &images[now], &[]);
                pass.draw(0..3, 0..1);
            }
            self.queue.submit(reel.close(encoder));
            if frame >= from {
                film.push(read_image(device, &self.queue, &shown));
            }
        }
        film
    }
}

/// Fora da tela.
const AWAY: [f32; 2] = [-200.; 2];
/// Quanto a mão é mais vermelha que a parede, de 0 a 255.
const HAND: f32 = 178.;

/// Quem estava parado e sai não pode deixar o contorno no fundo. A mão de ferramenta
/// sai assim em todo golpe, a porta quando abre e quem corre quando dispara.
#[test]
fn whoever_leaves_takes_the_outline_along() {
    let stage = Stage::new();
    let last = SETTLED + 48;
    let clean = stage.film(SETTLED, last, |_| AWAY);
    // De uma vez, e em saltos de 8 pixels a cada três quadros antes de sumir.
    let at_once = |frame| if frame < SETTLED { [90., 50.] } else { AWAY };
    let in_steps = |frame: u32| match frame.saturating_sub(SETTLED - 9) / 3 {
        step @ 0..3 => [74. + 8. * step as f32, 50.],
        _ => AWAY,
    };
    for (name, film) in [
        ("de uma vez", stage.film(SETTLED, last, at_once)),
        ("aos saltos", stage.film(SETTLED, last, in_steps)),
    ] {
        for after in [1, 5, 30] {
            let pixels = film[after - 1].iter().zip(&clean[after - 1]);
            let left = pixels.map(|(got, want)| f32::from(got[0].abs_diff(want[0])) / HAND);
            let worst = left.clone().fold(0., f32::max);
            let marked = left.filter(|share| *share > 0.08).count();
            println!("{name}, {after} quadros: pior {worst:.3}, {marked} pixels");
            assert!(
                worst < 0.25 && marked < 12,
                "{name}: {marked} pixels {after} quadros depois"
            );
        }
    }
}

/// Fio, grade e quina parados aparecem num tremor e somem no outro. Nenhum pixel deles
/// pode perder o histórico por isso, senão pisca, nem quando são de quem se move.
#[test]
fn what_stays_keeps_its_history() {
    let film = Stage::new().film(SETTLED, SETTLED + 18, |_| [-400.; 2]);
    let full = film.iter().flatten().map(|pixel| pixel[3]).min();
    println!("histórico mais curto {full:?} de 255");
    assert!(full > Some(200));
}

/// O MetalFX tem de assentar na mesma imagem que a nossa reconstrução, parada e com a mão
/// andando. Com o tremor ou o movimento ao contrário ela borra.
#[cfg(target_os = "macos")]
#[test]
fn metalfx_settles_on_the_same_picture() {
    let stage = Stage::new();
    assert!(crate::metalfx::supported(&stage.device));
    let walk = |frame: u32| [40. + frame as f32 * 1.5, 50.];
    // Parada, conta a imagem inteira. Andando, só em volta da mão, que acaba no mesmo lugar.
    for (name, path, around, limit) in [
        (
            "parada",
            (|_| [130., 50.]) as fn(u32) -> [f32; 2],
            usize::MAX,
            1.,
        ),
        ("andando", walk, 24, 2.4),
    ] {
        let [ours, theirs] = [Upscaler::Engine, Upscaler::MetalFx]
            .map(|upscaler| stage.film_by(upscaler, SETTLED, SETTLED + 1, path));
        let near = |i: &usize| {
            let at = [i % OUTER[0] as usize, i / OUTER[0] as usize];
            at[0].abs_diff(130) < around && at[1].abs_diff(50) < around
        };
        let seen: Vec<_> = (0..ours[0].len()).filter(near).collect();
        let away = |i: &usize| {
            let pair = ours[0][*i].iter().zip(theirs[0][*i]).take(3);
            pair.map(|(a, b)| f32::from(a.abs_diff(b))).sum::<f32>() / 3.
        };
        let away = seen.iter().map(away).sum::<f32>() / seen.len() as f32;
        println!("{name}: diferença média {away:.2} de 255");
        assert!(away < limit, "{name}: {away}");
    }
}
