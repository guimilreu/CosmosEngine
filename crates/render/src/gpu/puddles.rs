//! Reflexo da água parada: um passe sobre a cena já pintada, só quando o chão está
//! molhado. No seco ele não roda.

use super::{HDR, bind};
use crate::{
    engine::shader,
    quality::FILE,
    shaders::{Text, joined},
};
use wgpu::*;

/// Grupo 0 de light.wgsl que o passe lê.
pub(super) const LIGHT: [u32; 10] = [0, 3, 5, 6, 7, 11, 13, 14, 15, 16];

/// Bacias que cabem na tabela de light.wgsl.
pub const PUDDLES: usize = 16;

/// Um lugar do chão em que a água para: o centro em X e Z, e a metade de cada lado.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Puddle {
    pub center: [f32; 2],
    pub half: [f32; 2],
}

/// Centro e inverso de meio lado de cada uma. As que sobram ficam longe de tudo.
pub(super) fn slots(puddles: &[Puddle]) -> Result<[[f32; 4]; PUDDLES], String> {
    if puddles.len() > PUDDLES {
        let count = puddles.len();
        return Err(format!("{count} poças, e só cabem {PUDDLES}"));
    }
    let mut all = [[0., 1e4, 1., 1.]; PUDDLES];
    for (slot, puddle) in all.iter_mut().zip(puddles) {
        let ([x, z], [a, b]) = (puddle.center, puddle.half);
        *slot = [x, z, 1. / a, 1. / b];
    }
    Ok(all)
}

pub(super) fn pipeline(device: &Device, text: Text<'_>) -> RenderPipeline {
    let module = shader(
        device,
        ShaderModuleDescriptor {
            label: Some("Poças"),
            source: joined(text, &[FILE, "light.wgsl", "gpu/puddles.wgsl"]),
        },
    );
    let add = |operation| BlendComponent {
        src_factor: BlendFactor::One,
        dst_factor: BlendFactor::One,
        operation,
    };
    device.create_render_pipeline(&RenderPipelineDescriptor {
        label: Some("Poças"),
        layout: None,
        vertex: VertexState {
            module: &module,
            entry_point: Some("puddle_vertex"),
            buffers: &[],
            compilation_options: Default::default(),
        },
        fragment: Some(FragmentState {
            module: &module,
            entry_point: Some("puddle"),
            targets: &[Some(ColorTargetState {
                format: HDR,
                blend: Some(BlendState {
                    color: add(BlendOperation::Add),
                    alpha: add(BlendOperation::Max),
                }),
                write_mask: ColorWrites::ALL,
            })],
            compilation_options: Default::default(),
        }),
        primitive: Default::default(),
        depth_stencil: None,
        multisample: Default::default(),
        multiview: None,
        cache: None,
    })
}

/// O que muda com o tamanho da tela e a vez do quadro.
pub(super) fn inputs(
    device: &Device,
    pipeline: &RenderPipeline,
    depth: &[TextureView; 2],
    facing: &[TextureView; 2],
    images: &[TextureView; 2],
) -> [BindGroup; 2] {
    let view = BindingResource::TextureView;
    [0, 1].map(|turn| {
        bind(
            device,
            &pipeline.get_bind_group_layout(1),
            &[
                (0, view(&depth[turn])),
                (1, view(&facing[turn])),
                (2, view(&images[1 - turn])),
            ],
        )
    })
}

pub(super) fn draw(
    encoder: &mut CommandEncoder,
    pipeline: &RenderPipeline,
    [light, inputs]: [&BindGroup; 2],
    target: &TextureView,
    timestamp_writes: Option<RenderPassTimestampWrites<'_>>,
) {
    let mut pass = encoder.begin_render_pass(&RenderPassDescriptor {
        label: Some("Poças"),
        color_attachments: &[Some(RenderPassColorAttachment {
            view: target,
            depth_slice: None,
            resolve_target: None,
            ops: Operations {
                load: LoadOp::Load,
                store: StoreOp::Store,
            },
        })],
        timestamp_writes,
        ..Default::default()
    });
    pass.set_pipeline(pipeline);
    pass.set_bind_group(0, light, &[]);
    pass.set_bind_group(1, inputs, &[]);
    pass.draw(0..3, 0..1);
}
