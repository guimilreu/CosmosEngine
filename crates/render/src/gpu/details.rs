//! Detalhe raso colado nas superfícies do cenário: tinta solta, parafuso, letra, risco.
//! Só se desenha de perto, não faz sombra e não entra na luz que rebate.

use super::{DEEP, NORMAL};
use crate::{
    engine::{OWNER, shader},
    mesh::{Mesh, Packed, Vertex},
    quality::FILE,
    sectors::{Sector, partition, visible},
    shaders::{Text, joined},
};
use glam::{Mat4, Vec3};
use std::{collections::BTreeMap, ops::Range};
use wgpu::*;

/// Células de quem some ao mesmo alcance, em metros.
pub(super) type Classes = Vec<(u32, Vec<Sector>)>;

/// Põe as peças no fim de `mesh`, em células menores para o alcance menor.
pub(super) fn lay(mesh: &mut Mesh, details: BTreeMap<u32, Vec<Vertex>>) -> Classes {
    let lay = |(reach, vertices): (u32, Vec<Vertex>)| {
        let first = mesh.0.len() as u32;
        let mut part = Mesh::from(vertices);
        let mut cells = partition(&mut part, (reach as f32 / 4.).clamp(2., 8.));
        for cell in &mut cells {
            cell.vertices = cell.vertices.start + first..cell.vertices.end + first;
        }
        mesh.0.append(&mut part.0);
        (reach, cells)
    };
    details.into_iter().map(lay).collect()
}

pub(super) struct Details {
    classes: Classes,
    /// Trechos à vista neste quadro, com o alcance de cada um.
    near: Vec<(u32, Range<u32>)>,
}

/// Quem desenha o contorno deles.
pub(super) fn pipeline(device: &Device, text: Text<'_>) -> RenderPipeline {
    let module = shader(
        device,
        ShaderModuleDescriptor {
            label: Some("Detalhe"),
            source: joined(
                text,
                &[FILE, "light.wgsl", "engine/fade.wgsl", "gpu/details.wgsl"],
            ),
        },
    );
    device.create_render_pipeline(&RenderPipelineDescriptor {
        label: Some("Contorno do detalhe"),
        layout: None,
        vertex: VertexState {
            module: &module,
            entry_point: Some("detail"),
            buffers: &[VertexBufferLayout {
                array_stride: size_of::<Packed>() as u64,
                step_mode: VertexStepMode::Vertex,
                attributes: &super::ATTRIBUTES,
            }],
            compilation_options: Default::default(),
        },
        fragment: Some(FragmentState {
            module: &module,
            entry_point: Some("facing_detail"),
            targets: &[Some(NORMAL.into()), Some(OWNER.into())],
            compilation_options: Default::default(),
        }),
        primitive: Default::default(),
        depth_stencil: Some(DepthStencilState {
            format: DEEP,
            depth_write_enabled: true,
            depth_compare: CompareFunction::Greater,
            stencil: Default::default(),
            bias: Default::default(),
        }),
        multisample: Default::default(),
        multiview: None,
        cache: None,
    })
}

impl Details {
    pub fn new(classes: Classes) -> Self {
        Self {
            classes,
            near: Vec::new(),
        }
    }

    /// `part` é quanto do alcance de cada classe o nível gráfico usa.
    pub fn aim(&mut self, view: Mat4, eye: Vec3, part: f32) {
        self.near.clear();
        for (reach, cells) in &self.classes {
            let reach = (*reach as f32 * part).round().max(1.) as u32;
            let close = cells.iter().filter(|c| c.distance(eye) < reach as f32);
            let ranges = visible(close, view).into_iter();
            self.near.extend(ranges.map(|range| (reach, range)));
        }
    }

    /// Com `pipeline` ligado e a geometria estática também, como em `paint`.
    pub fn outline(&self, pass: &mut RenderPass<'_>) {
        for (reach, range) in &self.near {
            pass.draw_indexed(range.clone(), 0, *reach..*reach + 1);
        }
    }

    /// Com o pipeline da cena fixa: onde a trama apagou o detalhe, a profundidade é a
    /// da parede e a cor também.
    pub fn paint(&self, pass: &mut RenderPass<'_>) {
        for (_, range) in &self.near {
            pass.draw_indexed(range.clone(), 0, 0..1);
        }
    }
}
