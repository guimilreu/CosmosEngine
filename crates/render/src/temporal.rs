//! Antialiasing temporal com reconstrução. A cena sai em resolução interna, com
//! um tremor de subpixel por quadro, e `Reel` guarda a imagem inteira que eles
//! formam juntos.

#[cfg(target_os = "macos")]
use crate::metalfx::MetalFx;
use crate::{
    Camera,
    quality::{EDGES_ONLY, FILE, Upscaler},
    shaders::{Text, joined},
};
use bytemuck::{Pod, Zeroable};
use glam::{DMat4, Mat4, Vec2};
use std::cell::{Cell, RefCell};
use wgpu::*;

/// Luz sem limite de brilho, como a da cena.
const HDR: TextureFormat = TextureFormat::Rgba16Float;

/// Tamanho interno para uma imagem, com a parte de cada lado dela que a cena desenha.
pub fn inner([width, height]: [u32; 2], scale: f32) -> [u32; 2] {
    [width, height].map(|n| ((n as f32 * scale).round() as u32).max(1))
}

pub struct Temporal {
    #[cfg(target_os = "macos")]
    module: ShaderModule,
    pipeline: RenderPipeline,
    filter: Sampler,
}

/// Espelha Past em temporal.wgsl.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Past {
    before: [[f32; 4]; 4],
    jitter: [f32; 4],
    planes: [f32; 4],
}

/// O que a cena usa para desenhar o quadro.
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
#[repr(C)]
pub struct Shot {
    /// Câmera do quadro anterior, sem tremor.
    pub before: [[f32; 4]; 4],
    /// Tremor em espaço de recorte, tempo do quadro anterior e zero.
    pub jitter: [f32; 4],
    /// Pixels internos por pixel da tela, número do quadro e um se nada andou.
    pub sampling: [f32; 4],
}

/// O que a reconstrução lê. Os pares se alternam entre quadros, na mesma vez.
pub struct Sources<'a> {
    pub color: &'a TextureView,
    pub motion: [&'a TextureView; 2],
    pub depth: [&'a TextureView; 2],
    /// O alfa é um em quem pode sair do lugar.
    pub facing: [&'a TextureView; 2],
    pub exposure: [&'a TextureView; 2],
}

/// O que o quadro é para a imagem acumulada.
#[derive(Clone, Copy, PartialEq)]
pub enum Take {
    /// Esquece a anterior: sono, viagem e troca de cena.
    First,
    Next,
    /// O mesmo instante com outro tremor. Nada andou.
    Again,
}

/// Quadro de que o seguinte precisa.
#[derive(Clone, Copy)]
struct Taken {
    view: Mat4,
    jitter: Vec2,
    time: f32,
}

pub struct Reel {
    pub images: [TextureView; 2],
    inputs: [BindGroup; 2],
    past: Buffer,
    outer: [u32; 2],
    inner: [u32; 2],
    /// Soma os quadros. Sem isso a câmera não treme e o ruído dos passes fica parado.
    sums: bool,
    #[cfg(target_os = "macos")]
    metalfx: Option<MetalFx>,
    /// Tremor do quadro, em pixels internos, e se ele esquece os anteriores.
    shift: Cell<([f32; 2], bool)>,
    cuts: RefCell<Vec<CommandBuffer>>,
    count: Cell<u32>,
    last: Cell<Option<Taken>>,
}

impl Temporal {
    pub fn new(device: &Device, text: Text<'_>) -> Self {
        let module = device.create_shader_module(ShaderModuleDescriptor {
            label: Some("temporal.wgsl"),
            source: joined(text, &[FILE, "temporal.wgsl"]),
        });
        Self {
            pipeline: device.create_render_pipeline(&RenderPipelineDescriptor {
                label: Some("Reconstrução"),
                layout: None,
                vertex: VertexState {
                    module: &module,
                    entry_point: Some("triangle"),
                    buffers: &[],
                    compilation_options: Default::default(),
                },
                fragment: Some(FragmentState {
                    module: &module,
                    entry_point: Some("rebuild"),
                    targets: &[Some(HDR.into())],
                    compilation_options: Default::default(),
                }),
                primitive: Default::default(),
                depth_stencil: None,
                multisample: Default::default(),
                multiview: None,
                cache: None,
            }),
            #[cfg(target_os = "macos")]
            module,
            filter: device.create_sampler(&SamplerDescriptor {
                label: Some("Histórico"),
                mag_filter: FilterMode::Linear,
                min_filter: FilterMode::Linear,
                ..Default::default()
            }),
        }
    }
}

/// Sequência de Halton: cobre o pixel por igual em qualquer quantidade de quadros.
fn halton(mut index: u32, base: u32) -> f32 {
    let (mut sum, mut part) = (0., 1.);
    while index > 0 {
        part /= base as f32;
        sum += part * (index % base) as f32;
        index /= base;
    }
    sum
}

impl Reel {
    pub fn new(
        device: &Device,
        queue: &Queue,
        temporal: &Temporal,
        outer: [u32; 2],
        (history, upscaler): (u32, Upscaler),
        from: Sources,
    ) -> Self {
        #[cfg(target_os = "macos")]
        let metalfx = (upscaler == Upscaler::MetalFx)
            .then(|| MetalFx::new(device, queue, &temporal.module, outer, &from))
            .flatten();
        #[cfg(target_os = "macos")]
        let taken = metalfx.is_some();
        #[cfg(not(target_os = "macos"))]
        let taken = {
            let _ = (queue, upscaler);
            false
        };
        let mut usage = TextureUsages::RENDER_ATTACHMENT | TextureUsages::TEXTURE_BINDING;
        if taken {
            usage |= TextureUsages::STORAGE_BINDING;
        }
        let past = device.create_buffer(&BufferDescriptor {
            label: Some("Quadro anterior"),
            size: size_of::<Past>() as u64,
            usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let images = [0, 1].map(|_| {
            device
                .create_texture(&TextureDescriptor {
                    label: Some("Histórico"),
                    size: Extent3d {
                        width: outer[0],
                        height: outer[1],
                        depth_or_array_layers: 1,
                    },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: TextureDimension::D2,
                    format: HDR,
                    usage,
                    view_formats: &[],
                })
                .create_view(&Default::default())
        });
        let inputs = [0, 1].map(|now| {
            let view = BindingResource::TextureView;
            let resources = [
                past.as_entire_binding(),
                view(from.color),
                view(from.depth[now]),
                view(from.motion[now]),
                view(from.depth[1 - now]),
                view(&images[1 - now]),
                BindingResource::Sampler(&temporal.filter),
                view(from.exposure[1 - now]),
                view(from.motion[1 - now]),
                view(from.facing[1 - now]),
            ];
            let entries: Vec<_> = (0..)
                .zip(resources)
                .map(|(binding, resource)| BindGroupEntry { binding, resource })
                .collect();
            device.create_bind_group(&BindGroupDescriptor {
                label: Some("Reconstrução"),
                layout: &temporal.pipeline.get_bind_group_layout(0),
                entries: &entries,
            })
        });
        let size = from.color.texture().size();
        Self {
            images,
            inputs,
            past,
            outer,
            inner: [size.width, size.height],
            sums: taken || history > EDGES_ONLY,
            #[cfg(target_os = "macos")]
            metalfx,
            shift: Cell::new(([0.; 2], true)),
            cuts: RefCell::default(),
            count: Cell::new(0),
            last: Cell::new(None),
        }
    }

    /// Começa um quadro: escolhe o tremor e lembra a câmera para o seguinte.
    /// Devolve a câmera tremida e o que a cena precisa saber do quadro anterior.
    pub fn aim(&self, queue: &Queue, camera: &Camera, time: f32, take: Take) -> (Mat4, Shot) {
        let [inner, outer] = [self.inner, self.outer].map(|[w, h]| Vec2::new(w as f32, h as f32));
        let view = camera.matrix(self.outer[0], self.outer[1]);
        let index = self.count.replace(self.count.get().wrapping_add(1));
        // Oito tremores por pixel da tela que cada pixel interno cobre.
        let cycle = (8. * (outer / inner).element_product()).ceil() as u32;
        let step = index % cycle + 1;
        let (jitter, index) = if self.sums {
            (Vec2::new(halton(step, 2), halton(step, 3)) - 0.5, index)
        } else {
            (Vec2::ZERO, 0)
        };
        let clip = jitter * Vec2::new(2., -2.) / inner;
        let shaken = Mat4::from_translation(clip.extend(0.)) * view;
        let now = Taken { view, jitter, time };
        let last = self.last.replace(Some(now)).filter(|_| take != Take::First);
        let before = last.unwrap_or(now);
        // Em 64 bits: a inversa perde o fundo da cena em 32.
        let back = before.view.as_dmat4() * shaken.as_dmat4().inverse();
        let [slice, near, reach, _] = camera.lens();
        let past = Past {
            before: DMat4::to_cols_array_2d(&back).map(|c| c.map(|v| v as f32)),
            jitter: [jitter.x, jitter.y, before.jitter.x, before.jitter.y],
            planes: [slice, near, reach, f32::from(self.sums && last.is_some())],
        };
        queue.write_buffer(&self.past, 0, bytemuck::bytes_of(&past));
        self.shift.set((jitter.to_array(), last.is_none()));
        let still = if take == Take::Again { 1. } else { 0. };
        let shot = Shot {
            before: before.view.to_cols_array_2d(),
            jitter: [clip.x, clip.y, before.time, 0.],
            sampling: [(inner / outer).x, (index % 1024) as f32, still, inner.x],
        };
        (shaken, shot)
    }

    /// Fecha o quadro: o que `rebuild` separou dele e o que restou em `encoder`, na ordem.
    pub fn close(&self, encoder: CommandEncoder) -> Vec<CommandBuffer> {
        let mut all = self.cuts.take();
        all.push(encoder.finish());
        all
    }

    /// Escreve a imagem da vez `now`, a mesma da profundidade e da exposição.
    pub fn rebuild(
        &self,
        encoder: &mut CommandEncoder,
        temporal: &Temporal,
        now: usize,
        time: Option<RenderPassTimestampWrites<'_>>,
    ) {
        #[cfg(target_os = "macos")]
        if let Some(metalfx) = &self.metalfx {
            let (jitter, fresh) = self.shift.get();
            let image = &self.images[now];
            let cut = metalfx.upscale(encoder, now, image, jitter, fresh, time);
            self.cuts.borrow_mut().extend(cut);
            return;
        }
        let mut pass = encoder.begin_render_pass(&RenderPassDescriptor {
            label: Some("Reconstrução"),
            color_attachments: &[Some(RenderPassColorAttachment {
                view: &self.images[now],
                depth_slice: None,
                resolve_target: None,
                ops: Operations {
                    load: LoadOp::Clear(Color::BLACK),
                    store: StoreOp::Store,
                },
            })],
            timestamp_writes: time,
            ..Default::default()
        });
        pass.set_pipeline(&temporal.pipeline);
        pass.set_bind_group(0, &self.inputs[now], &[]);
        pass.draw(0..3, 0..1);
    }
}

#[cfg(test)]
mod tests;
