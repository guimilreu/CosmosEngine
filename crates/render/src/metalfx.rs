//! Aumento da imagem pelo MetalFX, da Apple. Faz o papel de `Temporal`: junta os quadros
//! de resolução interna numa imagem na da tela, e com isso também alisa as bordas.
//!
//! O wgpu não o oferece, então a conversa é direta com o Metal que ele abriu.

// `msg_send!` do objc 0.2 pergunta por um `cfg` que o Rust de hoje não conhece.
#![allow(unexpected_cfgs)]

use crate::temporal::Sources;
use metal::{
    MTLPixelFormat,
    foreign_types::ForeignTypeRef,
    objc::{
        msg_send,
        runtime::{BOOL, Class, NO, Object, YES},
        sel, sel_impl,
    },
};
use std::{cell::Cell, ffi::CStr, ptr::null_mut};
use wgpu::{hal::api::Metal, *};

/// Um só número: por quanto a cena se multiplica antes de virar imagem.
const GAIN: TextureFormat = TextureFormat::R16Float;

/// `id<MTLFXTemporalScaler>`, com uma posse nossa.
struct Scaler(*mut Object);

// SAFETY: o objeto só é usado por uma linha de cada vez, e soltá-lo de outra é permitido.
unsafe impl Send for Scaler {}

impl Drop for Scaler {
    fn drop(&mut self) {
        // SAFETY: a posse veio de `newTemporalScalerWithDevice:` e só se solta aqui.
        unsafe { msg_send![self.0, release] }
    }
}

pub struct MetalFx {
    scaler: Option<Scaler>,
    device: Device,
    queue: Queue,
    gain: RenderPipeline,
    level: TextureView,
    inputs: [BindGroup; 2],
    color: Texture,
    depth: [Texture; 2],
    motion: [Texture; 2],
    inner: [u32; 2],
    /// O wgpu não vê o que o MetalFX escreve, e apagaria a imagem no primeiro uso.
    primed: Cell<[bool; 2]>,
}

/// O sistema o traz do macOS 13 em diante. Ligado ao executável, o jogo não abriria antes
/// disso.
fn descriptor() -> Option<&'static Class> {
    unsafe extern "C" {
        fn dlopen(path: *const i8, mode: i32) -> *mut std::ffi::c_void;
    }
    const PATH: &CStr = c"/System/Library/Frameworks/MetalFX.framework/MetalFX";
    const LAZY: i32 = 1;
    // SAFETY: caminho de biblioteca do sistema, terminado em zero.
    if unsafe { dlopen(PATH.as_ptr(), LAZY) }.is_null() {
        return None;
    }
    Class::get("MTLFXTemporalScalerDescriptor")
}

/// Se este computador sabe fazê-lo.
pub fn supported(device: &Device) -> bool {
    let Some(class) = descriptor() else {
        return false;
    };
    // SAFETY: a placa é a que o wgpu abriu e vive durante a chamada.
    unsafe {
        device.as_hal::<Metal>().is_some_and(|device| {
            let raw = device.raw_device().lock();
            let yes: BOOL = msg_send![class, supportsDevice: raw.as_ptr()];
            yes == YES
        })
    }
}

fn format(texture: &Texture) -> Option<MTLPixelFormat> {
    // SAFETY: só lê o formato.
    unsafe { Some(texture.as_hal::<Metal>()?.raw_handle().pixel_format()) }
}

impl MetalFx {
    /// Nada quando o sistema ou a placa não o têm.
    pub fn new(
        device: &Device,
        queue: &Queue,
        module: &ShaderModule,
        outer: [u32; 2],
        from: &Sources,
    ) -> Option<Self> {
        if !supported(device) {
            return None;
        }
        let color = from.color.texture().clone();
        let depth = from.depth.map(|view| view.texture().clone());
        let motion = from.motion.map(|view| view.texture().clone());
        let inner = [color.width(), color.height()];
        let formats = [
            format(&color)?,
            format(&depth[0])?,
            format(&motion[0])?,
            MTLPixelFormat::RGBA16Float,
        ];
        // SAFETY: seletores e tipos conferidos em MTLFXTemporalScaler.h.
        let scaler = unsafe {
            let made: *mut Object = msg_send![descriptor()?, alloc];
            let made: *mut Object = msg_send![made, init];
            let [seen, deep, moved, shown] = formats;
            let _: () = msg_send![made, setColorTextureFormat: seen];
            let _: () = msg_send![made, setDepthTextureFormat: deep];
            let _: () = msg_send![made, setMotionTextureFormat: moved];
            let _: () = msg_send![made, setOutputTextureFormat: shown];
            let _: () = msg_send![made, setInputWidth: u64::from(inner[0])];
            let _: () = msg_send![made, setInputHeight: u64::from(inner[1])];
            let _: () = msg_send![made, setOutputWidth: u64::from(outer[0])];
            let _: () = msg_send![made, setOutputHeight: u64::from(outer[1])];
            let scaler: *mut Object = device.as_hal::<Metal>().map_or(null_mut(), |device| {
                let raw = device.raw_device().lock();
                msg_send![made, newTemporalScalerWithDevice: raw.as_ptr()]
            });
            let _: () = msg_send![made, release];
            (!scaler.is_null()).then_some(Scaler(scaler))?
        };
        let gain = device.create_render_pipeline(&RenderPipelineDescriptor {
            label: Some("Exposição para o MetalFX"),
            layout: None,
            vertex: VertexState {
                module,
                entry_point: Some("triangle"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(FragmentState {
                module,
                entry_point: Some("gain"),
                targets: &[Some(GAIN.into())],
                compilation_options: Default::default(),
            }),
            primitive: Default::default(),
            depth_stencil: None,
            multisample: Default::default(),
            multiview: None,
            cache: None,
        });
        let level = device
            .create_texture(&TextureDescriptor {
                label: Some("Exposição para o MetalFX"),
                size: Extent3d::default(),
                mip_level_count: 1,
                sample_count: 1,
                dimension: TextureDimension::D2,
                format: GAIN,
                usage: TextureUsages::RENDER_ATTACHMENT | TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            })
            .create_view(&Default::default());
        let inputs = [0, 1].map(|now: usize| {
            device.create_bind_group(&BindGroupDescriptor {
                label: None,
                layout: &gain.get_bind_group_layout(0),
                entries: &[BindGroupEntry {
                    binding: 7,
                    resource: BindingResource::TextureView(from.exposure[1 - now]),
                }],
            })
        });
        Some(Self {
            scaler: Some(scaler),
            device: device.clone(),
            queue: queue.clone(),
            gain,
            level,
            inputs,
            color,
            depth,
            motion,
            inner,
            primed: Cell::new([false; 2]),
        })
    }

    /// `jitter` em pixels internos, com Y para baixo. `fresh` joga fora os quadros anteriores.
    ///
    /// O wgpu só grava os comandos dele ao fechar a lista, e os do MetalFX passariam na
    /// frente. Por isso ele tem a sua: devolve a de antes e a dele, fechadas, e deixa em
    /// `encoder` uma nova para o resto do quadro.
    pub fn upscale(
        &self,
        encoder: &mut CommandEncoder,
        now: usize,
        image: &TextureView,
        jitter: [f32; 2],
        fresh: bool,
        time: Option<RenderPassTimestampWrites<'_>>,
    ) -> [CommandBuffer; 2] {
        let attach = |view| {
            Some(RenderPassColorAttachment {
                view,
                depth_slice: None,
                resolve_target: None,
                ops: Operations {
                    load: LoadOp::Clear(Color::BLACK),
                    store: StoreOp::Store,
                },
            })
        };
        let mut primed = self.primed.get();
        if !std::mem::replace(&mut primed[now], true) {
            self.primed.set(primed);
            encoder.begin_render_pass(&RenderPassDescriptor {
                color_attachments: &[attach(image)],
                ..Default::default()
            });
        }
        {
            let mut pass = encoder.begin_render_pass(&RenderPassDescriptor {
                label: Some("Exposição para o MetalFX"),
                color_attachments: &[attach(&self.level)],
                timestamp_writes: time,
                ..Default::default()
            });
            pass.set_pipeline(&self.gain);
            pass.set_bind_group(0, &self.inputs[now], &[]);
            pass.draw(0..3, 0..1);
        }
        let open = || self.device.create_command_encoder(&Default::default());
        let before = std::mem::replace(encoder, open());
        let mut own = open();
        let scaler = self.scaler.as_ref().map_or(null_mut(), |scaler| scaler.0);
        let textures = [
            &self.color,
            &self.depth[now],
            &self.motion[now],
            self.level.texture(),
            image.texture(),
        ];
        // SAFETY: as texturas vivem nesta struct e em `Reel`; `own` acabou de abrir,
        // então não tem codificador em curso.
        unsafe {
            let raw = textures.map(|texture| {
                texture
                    .as_hal::<Metal>()
                    .map_or(null_mut(), |texture| texture.raw_handle().as_ptr())
            });
            let [color, depth, motion, exposure, output] = raw;
            let [width, height] = self.inner;
            let _: () = msg_send![scaler, setColorTexture: color];
            let _: () = msg_send![scaler, setDepthTexture: depth];
            let _: () = msg_send![scaler, setMotionTexture: motion];
            let _: () = msg_send![scaler, setExposureTexture: exposure];
            let _: () = msg_send![scaler, setOutputTexture: output];
            let _: () = msg_send![scaler, setInputContentWidth: u64::from(width)];
            let _: () = msg_send![scaler, setInputContentHeight: u64::from(height)];
            // O tremor é o da nossa câmera, e o movimento vai de agora para o quadro anterior.
            let _: () = msg_send![scaler, setJitterOffsetX: jitter[0]];
            let _: () = msg_send![scaler, setJitterOffsetY: jitter[1]];
            let _: () = msg_send![scaler, setMotionVectorScaleX: -(width as f32)];
            let _: () = msg_send![scaler, setMotionVectorScaleY: -(height as f32)];
            // O longe é zero.
            let _: () = msg_send![scaler, setDepthReversed: YES];
            let _: () = msg_send![scaler, setReset: if fresh { YES } else { NO }];
            own.as_hal_mut::<Metal, _, _>(|encoder| {
                if let Some(list) = encoder.and_then(|encoder| encoder.raw_command_buffer()) {
                    let _: () = msg_send![scaler, encodeToCommandBuffer: list.as_ptr()];
                }
            });
        }
        [before.finish(), own.finish()]
    }
}

impl Drop for MetalFx {
    /// O quadro em curso ainda pode estar usando o que é do MetalFX.
    fn drop(&mut self) {
        let scaler = self.scaler.take();
        self.queue.on_submitted_work_done(move || drop(scaler));
    }
}
