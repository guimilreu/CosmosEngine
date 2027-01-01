//! Provas da revelação do quadro: post.wgsl corre na placa sobre cenas inventadas.
use crate::indirect::half;
use wgpu::*;

pub struct Post {
    pub device: Device,
    pub queue: Queue,
    module: ShaderModule,
}

impl Post {
    pub fn new() -> Self {
        let instance = Instance::new(&InstanceDescriptor {
            backends: Backends::METAL | Backends::DX12,
            ..Default::default()
        });
        let adapter = pollster::block_on(instance.request_adapter(&Default::default())).unwrap();
        let (device, queue) =
            pollster::block_on(adapter.request_device(&Default::default())).unwrap();
        let module = device.create_shader_module(include_wgsl!("post.wgsl"));
        Self {
            device,
            queue,
            module,
        }
    }

    fn texture(&self, [width, height]: [usize; 2], usage: TextureUsages) -> Texture {
        self.device.create_texture(&TextureDescriptor {
            label: None,
            size: Extent3d {
                width: width as u32,
                height: height as u32,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: TextureDimension::D2,
            format: TextureFormat::Rgba16Float,
            usage,
            view_formats: &[],
        })
    }

    fn filled(&self, width: usize, texels: &[[f32; 4]]) -> TextureView {
        let usage = TextureUsages::TEXTURE_BINDING | TextureUsages::COPY_DST;
        let made = self.texture([width, texels.len() / width], usage);
        let texels: Vec<_> = texels.iter().map(|t| t.map(half)).collect();
        self.queue.write_texture(
            made.as_image_copy(),
            bytemuck::cast_slice(&texels),
            TexelCopyBufferLayout {
                bytes_per_row: Some(width as u32 * 8),
                ..Default::default()
            },
            made.size(),
        );
        made.create_view(&Default::default())
    }

    /// Corre um passe numa linha de `width` pontos e devolve o verde e o vermelho.
    fn run(
        &self,
        entry: &str,
        width: usize,
        inputs: &[(u32, &TextureView)],
        clock: [f32; 4],
    ) -> Vec<[f32; 2]> {
        let device = &self.device;
        let pipeline = device.create_render_pipeline(&RenderPipelineDescriptor {
            label: None,
            layout: None,
            vertex: VertexState {
                module: &self.module,
                entry_point: Some(match entry {
                    "finish" => "look",
                    _ => "triangle",
                }),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(FragmentState {
                module: &self.module,
                entry_point: Some(entry),
                targets: &[Some(TextureFormat::Rgba16Float.into())],
                compilation_options: Default::default(),
            }),
            primitive: Default::default(),
            depth_stencil: None,
            multisample: Default::default(),
            multiview: None,
            cache: None,
        });
        let uniform = device.create_buffer(&BufferDescriptor {
            label: None,
            size: 48,
            usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        self.queue
            .write_buffer(&uniform, 0, bytemuck::bytes_of(&clock));
        let look = crate::Look::default().dial();
        self.queue
            .write_buffer(&uniform, 16, bytemuck::bytes_of(&look));
        let sampler = device.create_sampler(&SamplerDescriptor {
            mag_filter: FilterMode::Linear,
            min_filter: FilterMode::Linear,
            ..Default::default()
        });
        let mut entries: Vec<_> = inputs
            .iter()
            .map(|(binding, view)| BindGroupEntry {
                binding: *binding,
                resource: BindingResource::TextureView(view),
            })
            .collect();
        entries.push(BindGroupEntry {
            binding: 4,
            resource: uniform.as_entire_binding(),
        });
        {
            entries.push(BindGroupEntry {
                binding: 1,
                resource: BindingResource::Sampler(&sampler),
            });
        }
        let bind = device.create_bind_group(&BindGroupDescriptor {
            label: None,
            layout: &pipeline.get_bind_group_layout(0),
            entries: &entries,
        });
        let usage = TextureUsages::RENDER_ATTACHMENT | TextureUsages::COPY_SRC;
        let image = self.texture([width, 1], usage);
        let view = image.create_view(&Default::default());
        let stride = (width as u32 * 8).next_multiple_of(COPY_BYTES_PER_ROW_ALIGNMENT);
        let copy = device.create_buffer(&BufferDescriptor {
            label: None,
            size: u64::from(stride),
            usage: BufferUsages::MAP_READ | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_render_pass(&RenderPassDescriptor {
                color_attachments: &[Some(RenderPassColorAttachment {
                    view: &view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: Default::default(),
                })],
                ..Default::default()
            });
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &bind, &[]);
            pass.draw(0..3, 0..1);
        }
        encoder.copy_texture_to_buffer(
            image.as_image_copy(),
            TexelCopyBufferInfo {
                buffer: &copy,
                layout: TexelCopyBufferLayout {
                    bytes_per_row: Some(stride),
                    ..Default::default()
                },
            },
            image.size(),
        );
        self.queue.submit([encoder.finish()]);
        copy.slice(..).map_async(MapMode::Read, |r| r.unwrap());
        device.poll(PollType::wait_indefinitely()).unwrap();
        let bytes = copy.slice(..).get_mapped_range().to_vec();
        let halves: Vec<u16> = bytemuck::pod_collect_to_vec(&bytes);
        let full = |bits: u16| {
            let (sign, power) = (bits >> 15, i32::from(bits >> 10 & 31));
            let part = f32::from(bits & 1023) / 1024.;
            let size = if power == 0 {
                part * 2f32.powi(-14)
            } else {
                (1. + part) * 2f32.powi(power - 15)
            };
            if sign == 1 { -size } else { size }
        };
        (0..width)
            .map(|i| [full(halves[i * 4 + 1]), full(halves[i * 4])])
            .collect()
    }

    /// Tom na tela, de 0 a 255, de cada cinza de uma rua ao meio-dia.
    pub fn developed(&self, greys: &[f32], exposure: f32) -> Vec<f32> {
        // Quatro pontos iguais por cinza, para a nitidez não trazer o vizinho.
        let wide: Vec<_> = greys.iter().flat_map(|g| [[*g, *g, *g, 1.]; 4]).collect();
        let scene = self.filled(wide.len(), &wide);
        let adapted = self.filled(1, &[[exposure, exposure, 0., 0.]]);
        let still = self.filled(1, &[[0.; 4]]);
        let clock = [0., 1., 0., 0.];
        let seen = self.run(
            "finish",
            wide.len(),
            &[(0, &scene), (3, &adapted), (5, &still)],
            clock,
        );
        let screen = |v: f32| {
            255. * if v <= 0.003_130_8 {
                v * 12.92
            } else {
                1.055 * v.powf(1. / 2.4) - 0.055
            }
        };
        (0..greys.len())
            .map(|i| screen(seen[i * 4 + 1][0]))
            .collect()
    }

    /// Exposição pedida por uma vista de um brilho só, em EV, com uma mancha clara no
    /// meio que ocupa `spot` da largura e da altura.
    #[cfg(test)]
    fn exposed(&self, around: f32, bright: f32, spot: f32, dark: f32) -> f32 {
        let texels: Vec<_> = (0..72 * 128)
            .map(|i| {
                let [x, y] = [(i % 128) as f32 / 128. - 0.5, (i / 128) as f32 / 72. - 0.5];
                let inside = x.abs().max(y.abs()) < spot * 0.5;
                [if inside { bright } else { around }, 1., 1., 1.]
            })
            .collect();
        let meter = self.filled(128, &texels);
        let adapted = self.filled(1, &[[0.; 4]]);
        let clock = [-1., 0., 0., dark];
        self.run("adapt", 1, &[(2, &meter), (3, &adapted)], clock)[0][1]
    }
}

#[test]
fn a_torch_close_to_a_wall_closes_the_eye() {
    let post = Post::new();
    // Parede ao luar com a mancha da lanterna crescendo conforme se chega perto.
    let night = |spot, dark| post.exposed(-7.5, 0., spot, dark);
    let steps: Vec<_> = (0..=20).map(|i| night(i as f32 * 0.05, 1.)).collect();
    eprintln!("exposição ao chegar perto: {steps:.2?}");
    assert!(steps[6] < steps[0] - 1.5, "{steps:?}");
    // Mais perto nunca reabre o olho no meio do caminho.
    assert!(steps.windows(2).all(|s| s[1] < s[0] + 0.05), "{steps:?}");
    // Num lugar claro a mesma mancha é uma janela ou uma lâmpada, e vale o de sempre.
    assert!((night(0.2, 0.) - night(0., 0.)).abs() < 0.3);
}
