//! Pele na placa: uma vez por quadro, todos os personagens e carros na mesma leva.

use super::{
    dent::{Dent, Fold},
    pool::{Pool, Slice},
    shader,
};
use bytemuck::{Pod, Zeroable};
use cosmos_animation::Transform;
use cosmos_assets::{Skin, from_rows, rows};
use wgpu::*;

/// Vértices que cada grupo do sombreador atende.
const GROUP: u32 = 64;
/// Grupos que uma ordem de compute aceita em cada eixo.
const PIECES: u32 = 65_535;

/// Espelha `Job` em skin.wgsl.
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
#[repr(C)]
struct Job {
    fold: Fold,
    source: u32,
    goal: u32,
    count: u32,
    influences: u32,
    reach: u32,
    palette: u32,
    pad: [u32; 2],
}

pub struct Skinning {
    pipeline: ComputePipeline,
    group: BindGroup,
    palettes: Buffer,
    jobs: Buffer,
    pieces: Buffer,
    dents: Buffer,
    matrices: Vec<[f32; 12]>,
    queued: Vec<Job>,
    split: Vec<[u32; 2]>,
    moves: Vec<[i16; 4]>,
    /// Vértices do buffer de geometria reservados ao resultado: duas partes de
    /// `room`, uma do quadro atual e outra do anterior, em alternância.
    first: u32,
    room: u32,
    second: bool,
    used: u32,
}

impl Skinning {
    /// `joints`, `meshes` e `dents`, os pontos das grades de amassado, são o máximo por
    /// quadro, somados todos.
    pub fn new(device: &Device, pool: &Pool, joints: u32, meshes: u32, dents: u32) -> Self {
        let module = shader(device, include_wgsl!("skin.wgsl"));
        let pipeline = device.create_compute_pipeline(&ComputePipelineDescriptor {
            label: Some("Pele"),
            layout: None,
            module: &module,
            entry_point: Some("skin"),
            compilation_options: Default::default(),
            cache: None,
        });
        let capacity = pool.capacity();
        let pieces = (capacity.skinned / GROUP + meshes).min(PIECES);
        let buffer = |label, count: u32, size: usize| {
            device.create_buffer(&BufferDescriptor {
                label: Some(label),
                size: u64::from(count.max(1)) * size as u64,
                usage: BufferUsages::STORAGE | BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };
        let palettes = buffer("Paletas de juntas", joints, size_of::<[f32; 12]>());
        let jobs = buffer("Malhas com pele", meshes, size_of::<Job>());
        let pieces = buffer("Grupos da pele", pieces, size_of::<[u32; 2]>());
        let dents = buffer("Amassados", dents, size_of::<[i16; 4]>());
        let bound = [
            &pool.positions,
            &pool.frames,
            &pool.influences,
            &palettes,
            &jobs,
            &pieces,
            &dents,
        ];
        let entries: Vec<_> = (0..)
            .zip(bound)
            .map(|(binding, buffer)| BindGroupEntry {
                binding,
                resource: buffer.as_entire_binding(),
            })
            .collect();
        let group = device.create_bind_group(&BindGroupDescriptor {
            label: Some("Pele"),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &entries,
        });
        Self {
            matrices: Vec::with_capacity(joints as usize),
            queued: Vec::with_capacity(meshes as usize),
            split: Vec::with_capacity(holds::<[u32; 2]>(&pieces)),
            moves: Vec::new(),
            first: capacity.vertices,
            room: capacity.skinned,
            second: false,
            used: 0,
            pipeline,
            group,
            palettes,
            jobs,
            pieces,
            dents,
        }
    }

    /// Começa outro quadro. A pele do anterior continua onde estava.
    pub fn clear(&mut self) {
        self.matrices.clear();
        self.queued.clear();
        self.split.clear();
        self.moves.clear();
        self.used = 0;
        self.second = !self.second;
    }

    /// Guarda a pose de um personagem, com as juntas no espaço do modelo. A
    /// mesma paleta serve a todos os níveis de detalhe da malha. `None` se o
    /// quadro já está cheio.
    pub fn pose(&mut self, skin: &Skin, joints: &[Transform]) -> Option<u32> {
        if self.matrices.len() + skin.joints.len() > holds::<[f32; 12]>(&self.palettes) {
            return None;
        }
        let first = self.matrices.len() as u32;
        let bound = skin.joints.iter().zip(&skin.inverse_bind);
        self.matrices.extend(bound.map(|(&joint, inverse_bind)| {
            rows(joints[usize::from(joint)].affine() * from_rows(inverse_bind))
        }));
        Some(first)
    }

    /// Guarda um amassado, que serve a todos os níveis de detalhe da malha. Sem lugar
    /// para ele, ela sai inteira.
    pub fn dent(&mut self, dent: &Dent) -> Fold {
        let first = self.moves.len();
        if first + dent.moves.len() > holds::<[i16; 4]>(&self.dents) {
            return Fold::default();
        }
        self.moves.extend_from_slice(&dent.moves);
        dent.fold(first as u32)
    }

    /// Pede a pele de uma malha. Devolve a distância entre os vértices dela e
    /// os da cópia com pele, que é `Object::shift`.
    pub fn add(&mut self, slice: &Slice, palette: u32, fold: Fold) -> Option<u32> {
        let count = slice.vertices.end - slice.vertices.start;
        let groups = count.div_ceil(GROUP) as usize;
        if self.used + count > self.room
            || self.queued.len() == holds::<Job>(&self.jobs)
            || self.split.len() + groups > holds::<[u32; 2]>(&self.pieces)
        {
            return None;
        }
        let goal = self.first + self.room * u32::from(self.second) + self.used;
        self.used += count;
        let job = self.queued.len() as u32;
        self.queued.push(Job {
            fold,
            source: slice.vertices.start,
            goal,
            count,
            influences: slice.influences.start,
            reach: slice.reach,
            palette,
            pad: [0; 2],
        });
        self.split
            .extend((0..count).step_by(GROUP as usize).map(|at| [job, at]));
        Some(goal - slice.vertices.start)
    }

    /// Vértices com pele pedidos neste quadro.
    pub fn vertices(&self) -> u32 {
        self.used
    }

    /// Manda à placa o que `run` vai usar.
    pub fn upload(&self, queue: &Queue) {
        queue.write_buffer(&self.palettes, 0, bytemuck::cast_slice(&self.matrices));
        queue.write_buffer(&self.jobs, 0, bytemuck::cast_slice(&self.queued));
        queue.write_buffer(&self.pieces, 0, bytemuck::cast_slice(&self.split));
        queue.write_buffer(&self.dents, 0, bytemuck::cast_slice(&self.moves));
    }

    pub fn run(&self, pass: &mut ComputePass<'_>) {
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.group, &[]);
        pass.dispatch_workgroups(self.split.len() as u32, 1, 1);
    }
}

/// Quantos itens cabem no buffer.
fn holds<T>(buffer: &Buffer) -> usize {
    buffer.size() as usize / size_of::<T>()
}

#[cfg(test)]
mod tests {
    use super::super::{
        dent::{Grid, faced},
        pool::Capacity,
        testing::{gpu, noise, read},
    };
    use super::*;
    use cosmos_assets::{Frame, Geometry, Paint, influences};
    use glam::{Mat3, Quat, Vec3};

    const JOINTS: usize = 90;

    fn direction(random: &mut impl FnMut() -> f32) -> Vec3 {
        loop {
            let v = Vec3::new(random(), random(), random());
            if (0.01..1.).contains(&v.length_squared()) {
                return v.normalize();
            }
        }
    }

    fn joint(random: &mut impl FnMut() -> f32) -> Transform {
        let turn = Quat::from_axis_angle(direction(random), random() * 3.);
        Transform::new(turn, Vec3::new(random(), random(), random()))
    }

    fn cloud(count: usize, reach: usize, random: &mut impl FnMut() -> f32) -> Geometry {
        let mut geometry = Geometry {
            paints: vec![Paint::default(); count],
            reach: reach as u32,
            ..Default::default()
        };
        for _ in 0..count {
            let normal = direction(random);
            let tangent = normal.any_orthonormal_vector();
            let weights: Vec<_> = (0..reach)
                .map(|_| (((random() + 1.) * 44.) as u16, random().abs() + 0.01))
                .collect();
            geometry.positions.push([random(), random() * 2., random()]);
            geometry.frames.push(Frame::new(normal, tangent, random()));
            geometry
                .influences
                .extend(influences(&weights, reach).unwrap());
        }
        geometry
    }

    #[test]
    fn the_gpu_skins_every_vertex_like_the_cpu() {
        let (device, queue) = gpu();
        let mut random = noise(7);
        let capacity = Capacity {
            vertices: 9000,
            skinned: 9000,
            indices: 16,
            influences: 60_000,
        };
        let mut pool = Pool::new(&device, capacity);
        // Tamanhos fora do múltiplo do grupo, com quatro e com oito influências.
        let clouds = [cloud(1000, 4, &mut random), cloud(3001, 8, &mut random)];
        let slices = clouds
            .each_ref()
            .map(|c| pool.upload(&queue, c).expect("cabe"));
        let skin = Skin {
            joints: (0..JOINTS as u16).rev().collect(),
            inverse_bind: (0..JOINTS)
                .map(|_| rows(joint(&mut random).inverse().affine()))
                .collect(),
        };

        // Parte da nuvem fica fora da grade.
        let grid = Grid::over(Vec3::splat(-0.6), Vec3::new(0.7, 1.4, 0.5), 0.17);
        let dent = Dent::new(
            grid,
            grid.points()
                .map(|_| Vec3::new(random(), random(), random()) * 0.08),
        );
        let room = dent.moves.len() as u32;
        let mut skinning = Skinning::new(&device, &pool, 2 * JOINTS as u32, 4, room);
        let mut shown = Vec::new();
        for dent in [None, Some(&dent)] {
            let pose: Vec<_> = (0..JOINTS).map(|_| joint(&mut random)).collect();
            let palette = skinning.pose(&skin, &pose).unwrap();
            let fold = dent.map_or_else(Fold::default, |dent| skinning.dent(dent));
            for (cloud, slice) in clouds.iter().zip(&slices) {
                let shift = skinning.add(slice, palette, fold).unwrap();
                shown.push((cloud, slice.vertices.start + shift, pose.clone(), dent));
            }
        }
        assert_eq!(skinning.pose(&skin, &shown[0].2), None);
        assert_eq!(skinning.add(&slices[0], 0, Fold::default()), None);
        let mut encoder = device.create_command_encoder(&Default::default());
        skinning.upload(&queue);
        skinning.run(&mut encoder.begin_compute_pass(&Default::default()));
        queue.submit([encoder.finish()]);

        for (cloud, first, pose, dent) in shown {
            let count = cloud.positions.len() as u32;
            let positions: Vec<[f32; 3]> = read(&device, &queue, &pool.positions, first, count);
            let frames: Vec<Frame> = read(&device, &queue, &pool.frames, first, count);
            let palette: Vec<_> = skin
                .joints
                .iter()
                .zip(&skin.inverse_bind)
                .map(|(&joint, bind)| pose[usize::from(joint)].affine() * from_rows(bind))
                .collect();
            let sets = cloud.influences.chunks_exact(cloud.reach as usize);
            for (i, set) in sets.enumerate() {
                let mix = |vector: Vec3, one: f32| -> Vec3 {
                    let pull = set.iter().map(|s| {
                        let m = palette[usize::from(s.joint)];
                        let moved = m.matrix3 * vector + Vec3::from(m.translation) * one;
                        moved * (f32::from(s.weight) / 65535.)
                    });
                    pull.sum()
                };
                let rest = Vec3::from(cloud.positions[i]);
                let (at, fold) = dent.map_or((rest, Mat3::IDENTITY), |dent| dent.bend(rest));
                let at = mix(at, 1.);
                assert!(at.distance(positions[i].into()) < 2e-5, "{i}");
                let normal = mix(faced(fold, cloud.frames[i].normal()), 0.);
                // Pesos ao acaso às vezes se anulam, e aí não há direção.
                if normal.length() < 0.05 {
                    continue;
                }
                let normal = normal.normalize();
                let tangent = mix(fold * cloud.frames[i].tangent(), 0.);
                let tangent = tangent - normal * normal.dot(tangent);
                assert!(normal.distance(frames[i].normal()) < 1e-3, "{i}");
                if tangent.length() > 0.05 {
                    let tangent = tangent.normalize();
                    assert!(tangent.distance(frames[i].tangent()) < 1e-3, "{i}");
                }
                assert_eq!(frames[i].side(), cloud.frames[i].side());
            }
        }
    }
}
