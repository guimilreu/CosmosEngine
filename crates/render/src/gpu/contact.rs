//! Sombra curta na resolução da cena, entre a oclusão e a cor.

use super::bind;
use crate::{
    engine::shader,
    quality::FILE,
    shaders::{Text, joined},
};
use wgpu::*;

/// Grupo 0 de light.wgsl que o passe lê.
pub(super) const LIGHT: [u32; 2] = [0, 17];
pub(super) const FORMAT: TextureFormat = TextureFormat::Rgba8Unorm;

pub(super) fn pipeline(device: &Device, text: Text<'_>) -> RenderPipeline {
    let module = shader(
        device,
        ShaderModuleDescriptor {
            label: Some("Contato"),
            source: joined(
                text,
                &[FILE, "light.wgsl", "gpu/puddles.wgsl", "gpu/contact.wgsl"],
            ),
        },
    );
    device.create_render_pipeline(&RenderPipelineDescriptor {
        label: Some("Contato"),
        layout: None,
        vertex: VertexState {
            module: &module,
            entry_point: Some("puddle_vertex"),
            buffers: &[],
            compilation_options: Default::default(),
        },
        fragment: Some(FragmentState {
            module: &module,
            entry_point: Some("contact"),
            targets: &[Some(FORMAT.into())],
            compilation_options: Default::default(),
        }),
        primitive: Default::default(),
        depth_stencil: None,
        multisample: Default::default(),
        multiview: None,
        cache: None,
    })
}

pub(super) fn inputs(
    device: &Device,
    pipeline: &RenderPipeline,
    depth: &[TextureView; 2],
    facing: &[TextureView; 2],
) -> [BindGroup; 2] {
    let view = BindingResource::TextureView;
    [0, 1].map(|turn| {
        bind(
            device,
            &pipeline.get_bind_group_layout(1),
            &[(0, view(&depth[turn])), (1, view(&facing[turn]))],
        )
    })
}
