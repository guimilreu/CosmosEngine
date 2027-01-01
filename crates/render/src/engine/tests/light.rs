//! A luz do jogo e as superfícies da engine têm de compilar juntas. Aqui o wgpu
//! monta os pipelines de verdade com o light.wgsl que está no jogo agora.

use super::*;
use crate::{
    gpu::ATTRIBUTES,
    mesh::Packed,
    quality::{FILE, Quality},
    shaders::baked,
};

#[test]
fn the_light_of_the_game_fits_the_surfaces() {
    let (device, queue) = gpu();
    // Os formatos de gpu.rs.
    let target = Target {
        color: TextureFormat::Rgba16Float,
        motion: MOTION,
        outline: TextureFormat::Rgba8Unorm,
        depth: DEEP,
        map: MAP,
        shadow: [BIAS; 2],
    };
    device.push_error_scope(ErrorFilter::Validation);
    let text = Quality::ULTRA.samples.over(&crate::Area::default(), &baked);
    let source = [FILE, "light.wgsl"].map(&text).concat();
    // O jogo deixa o wgpu deduzir os moldes dos grupos a partir deste pipeline,
    // e é deles que saem os grupos já ligados quando a engine desenha.
    let module = device.create_shader_module(ShaderModuleDescriptor {
        label: None,
        source: ShaderSource::Wgsl(source.as_str().into()),
    });
    let game = device.create_render_pipeline(&RenderPipelineDescriptor {
        label: None,
        layout: None,
        vertex: VertexState {
            module: &module,
            entry_point: Some("vertex"),
            buffers: &[VertexBufferLayout {
                array_stride: size_of::<Packed>() as u64,
                step_mode: VertexStepMode::Vertex,
                attributes: &ATTRIBUTES,
            }],
            compilation_options: Default::default(),
        },
        fragment: Some(FragmentState {
            module: &module,
            entry_point: Some("paint"),
            targets: &[Some(target.color.into()), Some(target.motion.into())],
            compilation_options: Default::default(),
        }),
        primitive: Default::default(),
        depth_stencil: Some(DepthStencilState {
            format: target.depth,
            depth_write_enabled: true,
            depth_compare: CompareFunction::Greater,
            stencil: Default::default(),
            bias: Default::default(),
        }),
        multisample: Default::default(),
        multiview: None,
        cache: None,
    });
    let groups = [0, 1].map(|group| game.get_bind_group_layout(group));
    let source = format!("{source}{LIT}");
    let light = Lighting {
        source: &source,
        groups: [&groups[0], &groups[1]],
    };
    Surfaces::new(&device, &queue, target, light, Texts::default());
    let error = pollster::block_on(device.pop_error_scope());
    assert!(error.is_none(), "{}", error.unwrap());
}
