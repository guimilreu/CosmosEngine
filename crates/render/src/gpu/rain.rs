//! Gotas no ar, por cima da imagem revelada e na resolução da tela.

use super::bind;
use crate::{
    engine::shader,
    quality::FILE,
    shaders::{Text, joined},
};
use wgpu::*;

/// Grupo 0 de light.wgsl que a gota lê.
pub(super) const LIGHT: [u32; 4] = [0, 3, 6, 17];
const DROPS: u32 = 6 * 64 * 64;

pub(super) fn pipeline(device: &Device, text: Text<'_>, screen: TextureFormat) -> RenderPipeline {
    let module = shader(
        device,
        ShaderModuleDescriptor {
            label: Some("Chuva"),
            source: joined(text, &[FILE, "light.wgsl", "gpu/rain.wgsl"]),
        },
    );
    device.create_render_pipeline(&RenderPipelineDescriptor {
        label: Some("Chuva"),
        layout: None,
        vertex: VertexState {
            module: &module,
            entry_point: Some("drop"),
            buffers: &[],
            compilation_options: Default::default(),
        },
        fragment: Some(FragmentState {
            module: &module,
            entry_point: Some("streak"),
            targets: &[Some(ColorTargetState {
                blend: Some(BlendState::ALPHA_BLENDING),
                ..screen.into()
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

/// A cena que tapa as gotas e a exposição com que ela se revela, por vez do quadro.
pub(super) fn inputs(
    device: &Device,
    pipeline: &RenderPipeline,
    depth: &[TextureView; 2],
    exposures: &[TextureView; 2],
) -> [BindGroup; 2] {
    let view = BindingResource::TextureView;
    [0, 1].map(|turn| {
        bind(
            device,
            &pipeline.get_bind_group_layout(1),
            &[(0, view(&depth[turn])), (1, view(&exposures[turn]))],
        )
    })
}

pub(super) fn draw(
    pass: &mut RenderPass<'_>,
    pipeline: &RenderPipeline,
    [light, inputs]: [&BindGroup; 2],
) {
    pass.set_pipeline(pipeline);
    pass.set_bind_group(0, light, &[]);
    pass.set_bind_group(1, inputs, &[]);
    pass.draw(0..6, 0..DROPS);
}
