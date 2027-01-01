//! Único ponto que conhece a biblioteca de processamento de malha.

use glam::Vec3;
use meshopt::{SimplifyOptions, TangentOptions, VertexDataAdapter};

/// Peso da normal e da textura no custo de cada fusão, com a malha em tamanho 1.
const WEIGHTS: [f32; 5] = [0.5, 0.5, 0.5, 0.4, 0.4];

/// Maior desvio aceito, em relação ao tamanho da malha. Peças soltas menores que
/// isto somem inteiras; sem limite, sumiria a malha.
const LIMIT: f32 = 0.2;

/// Tangente por canto de triângulo, com o sinal da bitangente, na mesma
/// convenção de quem assou os mapas de normal.
pub fn tangents(
    indices: &[u32],
    positions: &[[f32; 3]],
    normals: &[[f32; 3]],
    uvs: &[[f32; 2]],
) -> Vec<[f32; 4]> {
    meshopt::generate_tangents(
        Some(indices),
        positions,
        normals,
        uvs,
        TangentOptions::Compatible,
    )
}

/// Reduz a malha até perto de `target` índices. Vértices não mudam: o
/// resultado aponta para os originais.
pub fn reduce(
    indices: &[u32],
    positions: &[[f32; 3]],
    normals: &[[f32; 3]],
    uvs: &[[f32; 2]],
    target: usize,
) -> Vec<u32> {
    let Ok(vertices) = VertexDataAdapter::new(bytemuck::cast_slice(positions), 12, 0) else {
        return indices.to_vec();
    };
    let attributes: Vec<[f32; 5]> = normals
        .iter()
        .zip(uvs)
        .map(|(n, uv)| [n[0], n[1], n[2], uv[0], uv[1]])
        .collect();
    // Uma trava por vértice, sempre: a biblioteca lê todas sem conferir o
    // tamanho da lista.
    let locks = vec![false; positions.len()];
    meshopt::simplify_with_attributes_and_locks(
        indices,
        &vertices,
        bytemuck::cast_slice(&attributes),
        &WEIGHTS,
        size_of::<[f32; 5]>(),
        &locks,
        target,
        LIMIT,
        SimplifyOptions::Prune,
        None,
    )
}

/// Reordena os triângulos para o cache da placa e devolve, para cada vértice
/// novo na ordem de uso, o antigo.
pub fn arrange(sections: &mut [Vec<u32>], vertices: usize) -> Vec<u32> {
    for indices in sections.iter_mut() {
        meshopt::optimize_vertex_cache_in_place(indices, vertices);
    }
    let mut new = vec![u32::MAX; vertices];
    let mut order = Vec::new();
    for index in sections.iter_mut().flatten() {
        let slot = &mut new[*index as usize];
        if *slot == u32::MAX {
            *slot = order.len() as u32;
            order.push(*index);
        }
        *index = *slot;
    }
    order
}

/// Maior distância entre os vértices originais e a superfície reduzida. É
/// medida, e não o erro que o redutor estima, porque aquele soma normal e
/// textura e não serve para decidir pela projeção na tela.
pub fn deviation(positions: &[[f32; 3]], original: &[u32], reduced: &[u32]) -> f32 {
    let surface = Surface::new(positions, reduced);
    let mut seen = vec![false; positions.len()];
    for &index in reduced {
        seen[index as usize] = true;
    }
    let mut checks = Vec::new();
    for &index in original {
        if !std::mem::replace(&mut seen[index as usize], true) {
            checks.push(Vec3::from(positions[index as usize]));
        }
    }
    let threads = std::thread::available_parallelism().map_or(1, usize::from);
    let chunk = checks.len().div_ceil(threads).max(1);
    let surface = &surface;
    std::thread::scope(|scope| {
        let parts: Vec<_> = checks
            .chunks(chunk)
            .map(|points| {
                scope.spawn(move || {
                    points
                        .iter()
                        .map(|&p| surface.distance(p))
                        .fold(0_f32, f32::max)
                })
            })
            .collect();
        parts
            .into_iter()
            .map(|part| part.join().unwrap_or(f32::MAX))
            .fold(0., f32::max)
    })
}

/// Árvore de caixas sobre os triângulos, só para achar o ponto mais próximo.
struct Surface {
    triangles: Vec<[Vec3; 3]>,
    nodes: Vec<Node>,
}

struct Node {
    low: Vec3,
    high: Vec3,
    /// Folha: primeiro triângulo e quantidade. Galho: filho direito e 0; o
    /// esquerdo é sempre o nó seguinte.
    first: u32,
    count: u32,
}

impl Surface {
    fn new(positions: &[[f32; 3]], indices: &[u32]) -> Self {
        let triangles = indices.as_chunks::<3>().0.iter();
        let triangles = triangles
            .map(|triangle| triangle.map(|i| Vec3::from(positions[i as usize])))
            .collect();
        let mut surface = Self {
            triangles,
            nodes: Vec::new(),
        };
        let count = surface.triangles.len();
        if count > 0 {
            surface.split(0, count);
        }
        surface
    }

    fn split(&mut self, first: usize, count: usize) {
        let part = &mut self.triangles[first..first + count];
        let corners = part.iter().flatten().copied();
        let low = corners.clone().fold(Vec3::MAX, Vec3::min);
        let high = corners.fold(Vec3::MIN, Vec3::max);
        let node = self.nodes.len();
        self.nodes.push(Node {
            low,
            high,
            first: first as u32,
            count: count as u32,
        });
        if count <= 4 {
            return;
        }
        let size = high - low;
        let axis = if size.x >= size.y.max(size.z) {
            0
        } else if size.y >= size.z {
            1
        } else {
            2
        };
        let middle = count / 2;
        let center = |t: &[Vec3; 3]| t[0][axis] + t[1][axis] + t[2][axis];
        part.select_nth_unstable_by(middle, |a, b| center(a).total_cmp(&center(b)));
        self.split(first, middle);
        self.nodes[node].first = self.nodes.len() as u32;
        self.nodes[node].count = 0;
        self.split(first + middle, count - middle);
    }

    fn distance(&self, point: Vec3) -> f32 {
        let gap = |node: &Node| (point - point.clamp(node.low, node.high)).length_squared();
        let mut best = f32::MAX;
        let mut stack = Vec::with_capacity(64);
        if let Some(root) = self.nodes.first() {
            stack.push((0, gap(root)));
        }
        while let Some((index, apart)) = stack.pop() {
            if apart >= best {
                continue;
            }
            let node = &self.nodes[index];
            if node.count > 0 {
                let part = &self.triangles[node.first as usize..][..node.count as usize];
                for triangle in part {
                    best = best.min(to_triangle(point, triangle));
                }
                continue;
            }
            let mut sides = [index + 1, node.first as usize].map(|i| (i, gap(&self.nodes[i])));
            // O lado mais próximo é o último da pilha: sai primeiro.
            if sides[0].1 < sides[1].1 {
                sides.swap(0, 1);
            }
            stack.extend(sides);
        }
        best.sqrt()
    }
}

/// Distância ao quadrado de um ponto a um triângulo.
fn to_triangle(p: Vec3, [a, b, c]: &[Vec3; 3]) -> f32 {
    let (ab, ac, bc) = (b - a, c - a, c - b);
    let normal = ab.cross(ac);
    let inside = [(a, ab), (b, bc), (c, -ac)]
        .iter()
        .all(|(corner, edge)| edge.cross(p - *corner).dot(normal) >= 0.);
    if inside && normal.length_squared() > 0. {
        return (p - a).dot(normal).powi(2) / normal.length_squared();
    }
    let to_edge = |from: Vec3, edge: Vec3| {
        let t = (p - from).dot(edge) / edge.length_squared().max(f32::MIN_POSITIVE);
        (p - from - edge * t.clamp(0., 1.)).length_squared()
    };
    to_edge(*a, ab).min(to_edge(*b, bc)).min(to_edge(*a, ac))
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    #[test]
    fn distance_to_a_triangle_by_region() {
        let t = [Vec3::ZERO, Vec3::X, Vec3::Y];
        for (p, expected) in [
            (Vec3::new(0.2, 0.2, 0.7), 0.7),
            (Vec3::new(-3., 0., 4.), 5.),
            (Vec3::new(0.5, -2., 0.), 2.),
            (Vec3::new(1., 1., 0.), 0.5_f32.sqrt()),
        ] {
            assert!((to_triangle(p, &t).sqrt() - expected).abs() < 1e-6, "{p}");
        }
        // Triângulo sem área se comporta como segmento.
        let line = [Vec3::ZERO, Vec3::X, Vec3::X * 2.];
        assert!((to_triangle(Vec3::new(1.5, 1., 0.), &line).sqrt() - 1.).abs() < 1e-6);
    }

    /// Esfera de raio 1 por anéis e gomos, com `side` divisões.
    pub fn sphere(side: u32) -> (Vec<[f32; 3]>, Vec<[f32; 2]>, Vec<u32>) {
        let (mut positions, mut uvs, mut indices) = (Vec::new(), Vec::new(), Vec::new());
        for ring in 0..=side {
            for slice in 0..=side * 2 {
                let (v, u) = (ring as f32 / side as f32, slice as f32 / (side * 2) as f32);
                let (latitude, turn) = (std::f32::consts::PI * v, std::f32::consts::TAU * u);
                positions.push([
                    latitude.sin() * turn.cos(),
                    latitude.cos(),
                    latitude.sin() * turn.sin(),
                ]);
                uvs.push([u, v]);
            }
        }
        let width = side * 2 + 1;
        for ring in 0..side {
            for slice in 0..side * 2 {
                let at = ring * width + slice;
                indices.extend([at, at + 1, at + width, at + 1, at + width + 1, at + width]);
            }
        }
        (positions, uvs, indices)
    }

    #[test]
    fn a_reduced_sphere_reports_its_real_deviation() {
        let (positions, uvs, indices) = sphere(48);
        let mut last = 0.;
        for part in [2, 6, 16] {
            let reduced = reduce(&indices, &positions, &positions, &uvs, indices.len() / part);
            assert!(reduced.len() < indices.len() / part * 5 / 4, "{part}");
            let error = deviation(&positions, &indices, &reduced);
            // Referência por força bruta em parte dos vértices.
            let triangles = reduced.as_chunks::<3>().0.iter();
            let triangles: Vec<[Vec3; 3]> = triangles
                .map(|triangle| triangle.map(|i| positions[i as usize].into()))
                .collect();
            let brute = positions
                .iter()
                .map(|&p| {
                    triangles
                        .iter()
                        .map(|t| to_triangle(p.into(), t))
                        .fold(f32::MAX, f32::min)
                        .sqrt()
                })
                .fold(0., f32::max);
            assert!((error - brute).abs() < 1e-5, "{part}: {error} {brute}");
            assert!(error > last && error < 0.2, "{part}: {error}");
            last = error;
        }
        assert_eq!(deviation(&positions, &indices, &indices), 0.);
    }
}
