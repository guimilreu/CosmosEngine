//! Geometria de tudo em poucos buffers grandes. Trocar de malha não troca de
//! buffer, e por isso um passo inteiro cabe em poucos desenhos.

use cosmos_assets::Geometry;
use std::{collections::BTreeMap, ops::Range};
use wgpu::{Buffer, BufferDescriptor, BufferUsages, Device, Queue};

/// Quanto cabe, em unidades de cada fluxo.
#[derive(Clone, Copy, Debug)]
pub struct Capacity {
    /// Vértices das malhas carregadas.
    pub vertices: u32,
    /// Vértices de personagem com pele num quadro. Ocupam lugar dobrado, porque os
    /// do quadro anterior ficam para os vetores de movimento.
    pub skinned: u32,
    pub indices: u32,
    pub influences: u32,
}

pub struct Pool {
    pub(super) positions: Buffer,
    pub(super) frames: Buffer,
    pub(super) paints: Buffer,
    pub(super) influences: Buffer,
    pub(super) indices: Buffer,
    capacity: Capacity,
    vertex_space: Ranges,
    index_space: Ranges,
    influence_space: Ranges,
}

/// Lugar de uma malha nos buffers.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Slice {
    pub vertices: Range<u32>,
    pub indices: Range<u32>,
    pub influences: Range<u32>,
    pub reach: u32,
}

impl Pool {
    pub fn new(device: &Device, capacity: Capacity) -> Self {
        let buffer = |label, bytes: u64, usage| {
            device.create_buffer(&BufferDescriptor {
                label: Some(label),
                // Num mundo sem modelos nada entra aqui, e a placa recusa buffer vazio.
                size: bytes.max(64),
                usage: usage | BufferUsages::COPY_DST | BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            })
        };
        let all = u64::from(capacity.vertices) + u64::from(capacity.skinned) * 2;
        let storage = BufferUsages::STORAGE;
        Self {
            positions: buffer("engine posições", all * 12, storage),
            frames: buffer("engine direções", all * 8, storage),
            paints: buffer("engine cores", u64::from(capacity.vertices) * 12, storage),
            influences: buffer(
                "engine influências",
                u64::from(capacity.influences) * 4,
                storage,
            ),
            indices: buffer(
                "engine índices",
                u64::from(capacity.indices) * 4,
                // O pixel do cenário também os lê, em resolve.wgsl.
                BufferUsages::INDEX | storage,
            ),
            capacity,
            vertex_space: Ranges::new(capacity.vertices),
            index_space: Ranges::new(capacity.indices),
            influence_space: Ranges::new(capacity.influences),
        }
    }

    #[cfg(test)]
    pub fn spaces(&self) -> [Ranges; 3] {
        [
            self.vertex_space.clone(),
            self.index_space.clone(),
            self.influence_space.clone(),
        ]
    }

    pub fn capacity(&self) -> Capacity {
        self.capacity
    }

    /// Bytes de memória da placa.
    pub fn size(&self) -> u64 {
        [
            &self.positions,
            &self.frames,
            &self.paints,
            &self.influences,
            &self.indices,
        ]
        .iter()
        .map(|b| b.size())
        .sum()
    }

    /// `None` se não há lugar: quem chama decide o que sai.
    pub fn upload(&mut self, queue: &Queue, geometry: &Geometry) -> Option<Slice> {
        let count = geometry.positions.len() as u32;
        let vertices = self.vertex_space.take(count)?;
        let Some(indices) = self.index_space.take(geometry.indices.len() as u32) else {
            self.vertex_space.give(vertices);
            return None;
        };
        let Some(influences) = self.influence_space.take(geometry.influences.len() as u32) else {
            self.vertex_space.give(vertices);
            self.index_space.give(indices);
            return None;
        };
        let at = |first: u32, size: u64| u64::from(first) * size;
        let bytes = |buffer: &Buffer, offset: u64, bytes: &[u8]| {
            queue.write_buffer(buffer, offset, bytes);
        };
        let start = vertices.start;
        bytes(
            &self.positions,
            at(start, 12),
            bytemuck::cast_slice(&geometry.positions),
        );
        bytes(
            &self.frames,
            at(start, 8),
            bytemuck::cast_slice(&geometry.frames),
        );
        bytes(
            &self.paints,
            at(start, 12),
            bytemuck::cast_slice(&geometry.paints),
        );
        bytes(
            &self.influences,
            at(influences.start, 4),
            bytemuck::cast_slice(&geometry.influences),
        );
        let absolute: Vec<u32> = geometry.indices.iter().map(|i| i + start).collect();
        bytes(
            &self.indices,
            at(indices.start, 4),
            bytemuck::cast_slice(&absolute),
        );
        Some(Slice {
            vertices,
            indices,
            influences,
            reach: geometry.reach,
        })
    }

    /// A fila da placa garante a ordem: o que vier para o mesmo lugar só é
    /// escrito depois dos quadros já enviados.
    pub fn release(&mut self, slice: Slice) {
        self.vertex_space.give(slice.vertices);
        self.index_space.give(slice.indices);
        self.influence_space.give(slice.influences);
    }
}

/// Partes livres de um buffer, sempre com as vizinhas já unidas.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Ranges {
    /// Começo e tamanho.
    free: BTreeMap<u32, u32>,
}

impl Ranges {
    pub fn new(size: u32) -> Self {
        Self {
            free: (size > 0).then_some((0, size)).into_iter().collect(),
        }
    }

    /// Menor parte em que cabe, para as grandes sobrarem inteiras.
    pub fn take(&mut self, size: u32) -> Option<Range<u32>> {
        if size == 0 {
            return Some(0..0);
        }
        let fits = self.free.iter().filter(|(_, free)| **free >= size);
        let (&start, &free) = fits.min_by_key(|(_, free)| **free)?;
        self.free.remove(&start);
        if free > size {
            self.free.insert(start + size, free - size);
        }
        Some(start..start + size)
    }

    pub fn give(&mut self, range: Range<u32>) {
        let (mut start, mut size) = (range.start, range.end - range.start);
        if size == 0 {
            return;
        }
        if let Some((&before, &length)) = self.free.range(..start).next_back() {
            debug_assert!(before + length <= start, "parte devolvida duas vezes");
            if before + length == start {
                self.free.remove(&before);
                (start, size) = (before, size + length);
            }
        }
        if let Some(length) = self.free.remove(&(start + size)) {
            size += length;
        }
        self.free.insert(start, size);
    }

    #[cfg(test)]
    pub fn available(&self) -> u32 {
        self.free.values().sum()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn space_is_never_shared_and_always_comes_back_whole() {
        let mut ranges = Ranges::new(1000);
        let mut held: Vec<Range<u32>> = Vec::new();
        let mut state = 12345_u32;
        let mut random = move |below: u32| {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (state >> 8) % below
        };
        for _ in 0..20_000 {
            if random(5) < 3 {
                if let Some(range) = ranges.take(1 + random(60)) {
                    let apart = |h: &Range<u32>| h.end <= range.start || range.end <= h.start;
                    assert!(range.end <= 1000 && held.iter().all(apart));
                    held.push(range);
                }
            } else if !held.is_empty() {
                ranges.give(held.swap_remove(random(held.len() as u32) as usize));
            }
            let used: u32 = held.iter().map(|h| h.end - h.start).sum();
            assert_eq!(ranges.available(), 1000 - used);
        }
        held.into_iter().for_each(|range| ranges.give(range));
        assert_eq!(ranges.take(1000), Some(0..1000));
        assert_eq!(ranges.take(1), None);
        assert_eq!(ranges.take(0), Some(0..0));
    }
}
