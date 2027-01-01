//! O que o cenário fixo projeta nos mapas do sol.
//!
//! Um mapa não mostra nada menor que o ponto dele, e na malha da cidade quase tudo é
//! menor: chanfro, parafuso, letra, fio. Cada mapa tem a própria lista, e nenhuma
//! leva o que está onde o sol nunca entra.

use crate::{
    Weather,
    mesh::Vertex,
    pieces::{QuickMap, QuickSet},
    rooms::{Plan, spread},
    sectors::{Sector, visible},
    trace::Tree,
};
use glam::{IVec3, Mat4, Vec3, ivec3};
use std::collections::BTreeMap;
use wgpu::{util::DeviceExt, *};

/// Lado das células em que a escuridão é medida, em metros.
const DARK: f32 = 0.5;
/// Fração do ponto do mapa abaixo da qual uma peça não aparece nele.
const LEAST: f32 = 0.7;
/// Fração do ponto do mapa em que os cantos de uma peça se juntam.
const JOIN: f32 = 0.5;

/// Células com alguma coisa dentro em que nem o sol nem a lua entram. Vazia para as
/// lanternas, que entram em toda parte.
#[derive(Default)]
pub struct Gloom(QuickSet<IVec3>);

impl Gloom {
    /// `tree` é o que tapa o sol, sem vidro, e `points` os cantos de tudo o que pode
    /// ficar fora dos mapas.
    pub fn new(tree: &Tree, plan: &Plan, points: impl Iterator<Item = Vec3>) -> Self {
        let inside: QuickSet<_> = points
            .filter(|p| plan.owner(*p) != 0)
            .map(|p| (p / DARK).floor().as_ivec3())
            .collect();
        let cells: Vec<_> = inside.iter().copied().collect();
        let lights = lights();
        let lit = spread(cells.len(), workers(), |i| {
            // O centro e quatro cantos alternados.
            let spots = [
                [0.5, 0.5, 0.5],
                [0.1, 0.1, 0.1],
                [0.9, 0.9, 0.1],
                [0.9, 0.1, 0.9],
                [0.1, 0.9, 0.9],
            ];
            spots.iter().any(|spot| {
                let from = (cells[i].as_vec3() + Vec3::from(*spot)) * DARK;
                let open = |way: &Vec3| tree.hit(from, *way, 300., true).is_none();
                lights.iter().any(open)
            })
        });
        // Um facho estreito passa entre as amostras: as vizinhas também contam.
        let mut dark = inside;
        for cell in cells
            .iter()
            .zip(lit)
            .filter_map(|(cell, lit)| lit.then_some(*cell))
        {
            for i in 0..27 {
                dark.remove(&(cell + ivec3(i % 3, i / 3 % 3, i / 9) - 1));
            }
        }
        Self(dark)
    }

    pub fn holds(&self, p: Vec3) -> bool {
        self.0.contains(&(p / DARK).floor().as_ivec3())
    }

    /// Triângulo grande passa por mais de uma célula.
    fn hides(&self, [a, b, c]: [Vec3; 3]) -> bool {
        let middle = (a + b + c) / 3.;
        let spots = [a, b, c, (a + b) * 0.5, (b + c) * 0.5, (c + a) * 0.5];
        self.holds(middle) && spots.into_iter().all(|p| self.holds(middle.lerp(p, 0.98)))
    }
}

/// De onde vêm o sol e a lua ao longo do dia.
fn lights() -> Vec<Vec3> {
    let hours = (0..72).map(|i| Weather {
        minute: i as f32 * 20.,
        daylight: 1.,
        ..Default::default()
    });
    hours
        .chain([Weather::default()])
        .map(|weather| weather.sky().direction)
        .filter(|way| way.y > 0.05)
        .collect()
}

fn workers() -> usize {
    std::thread::available_parallelism().map_or(4, usize::from)
}

/// A cidade fixa como cada mapa do sol a vê.
pub struct Casters {
    positions: Buffer,
    indices: Buffer,
    maps: Vec<Vec<Sector>>,
}

impl Casters {
    /// `maps` traz de cada mapa os metros de um ponto e o lado das células que ele
    /// descarta de uma vez.
    pub fn new(device: &Device, still: &[Vertex], maps: &[[f32; 2]], gloom: &Gloom) -> Self {
        let (positions, indices, maps) = traced(still, maps, |face| gloom.hides(face));
        let buffer = |label, contents, usage| {
            device.create_buffer_init(&util::BufferInitDescriptor {
                label: Some(label),
                contents,
                usage,
            })
        };
        Self {
            positions: buffer(
                "Quem faz sombra",
                bytemuck::cast_slice(&positions),
                BufferUsages::VERTEX,
            ),
            indices: buffer(
                "Índices de quem faz sombra",
                bytemuck::cast_slice(&indices),
                BufferUsages::INDEX,
            ),
            maps,
        }
    }

    pub fn draw(&self, pass: &mut RenderPass<'_>, map: usize, light: Mat4) {
        pass.set_vertex_buffer(0, self.positions.slice(..));
        pass.set_index_buffer(self.indices.slice(..), IndexFormat::Uint32);
        for range in visible(&self.maps[map], light) {
            pass.draw_indexed(range, 0, 0..1);
        }
    }
}

type Traced = (Vec<[f32; 3]>, Vec<u32>, Vec<Vec<Sector>>);

fn traced(
    still: &[Vertex],
    maps: &[[f32; 2]],
    hidden: impl Fn([Vec3; 3]) -> bool + Sync,
) -> Traced {
    // Peça cortada entre dois blocos só perde a chance de ser reduzida inteira.
    const BLOCK: usize = 1 << 14;
    let faces = still.as_chunks::<3>().0;
    let blocks = spread(faces.len().div_ceil(BLOCK), workers(), |i| {
        let block = &faces[i * BLOCK..faces.len().min((i + 1) * BLOCK)];
        let solid = |face: &&[Vertex; 3]| face[0].metal <= 1.5;
        let corners = |face: &[Vertex; 3]| face.map(|vertex| Vec3::from(vertex.pos));
        let block = block.iter().filter(solid).map(corners);
        let parts = parts(&block.filter(|face| !hidden(*face)).collect::<Vec<_>>());
        maps.iter()
            .map(|&[texel, side]| {
                let mut cells: BTreeMap<[i32; 2], Vec<[Vec3; 3]>> = BTreeMap::new();
                for part in &parts {
                    let thinned = thinned(part, texel);
                    if let Some(first) = thinned.first() {
                        let cell = [first[0].x, first[0].z].map(|v| (v / side).floor() as i32);
                        cells.entry(cell).or_default().extend(thinned);
                    }
                }
                cells
            })
            .collect::<Vec<_>>()
    });
    let lists = spread(maps.len(), workers(), |map| {
        let mut cells: BTreeMap<[i32; 2], Vec<&Vec<[Vec3; 3]>>> = BTreeMap::new();
        for block in &blocks {
            for (cell, faces) in &block[map] {
                cells.entry(*cell).or_default().push(faces);
            }
        }
        let (mut positions, mut indices) = (Vec::new(), Vec::new());
        let sectors: Vec<_> = cells
            .into_values()
            .map(|blocks| {
                let corners = || blocks.iter().copied().flatten().flatten().copied();
                let first = indices.len() as u32;
                let mut known: QuickMap<_, u32> = Default::default();
                for corner in corners() {
                    let corner = corner.to_array();
                    let next = positions.len() as u32;
                    let at = *known.entry(corner.map(f32::to_bits)).or_insert(next);
                    if at == next {
                        positions.push(corner);
                    }
                    indices.push(at);
                }
                Sector::new(first..indices.len() as u32, corners())
            })
            .collect();
        (positions, indices, sectors)
    });
    // Os mapas moram nos mesmos dois buffers, um depois do outro.
    let (mut positions, mut indices) = (Vec::new(), Vec::new());
    let maps = lists
        .into_iter()
        .map(|(corners, order, mut sectors)| {
            let (vertex, index) = (positions.len() as u32, indices.len() as u32);
            positions.extend(corners);
            indices.extend(order.into_iter().map(|at| at + vertex));
            for Sector { vertices, .. } in &mut sectors {
                *vertices = vertices.start + index..vertices.end + index;
            }
            sectors
        })
        .collect();
    (positions, indices, maps)
}

/// Peças soltas: os triângulos que dividem cantos. A mesma quina calculada por duas
/// contas difere no último bit.
fn parts(faces: &[[Vec3; 3]]) -> Vec<Vec<[Vec3; 3]>> {
    fn root(owner: &mut [usize], mut at: usize) -> usize {
        while owner[at] != at {
            owner[at] = owner[owner[at]];
            at = owner[at];
        }
        at
    }
    let mut owner: Vec<usize> = (0..faces.len()).collect();
    let mut known: QuickMap<_, usize> = Default::default();
    for (i, face) in faces.iter().enumerate() {
        for corner in face {
            let key = (corner * 4096.).round().as_ivec3();
            let first = *known.entry(key).or_insert(i);
            let (a, b) = (root(&mut owner, first), root(&mut owner, i));
            owner[a.max(b)] = a.min(b);
        }
    }
    let mut parts: BTreeMap<usize, Vec<[Vec3; 3]>> = BTreeMap::new();
    for (i, face) in faces.iter().enumerate() {
        parts.entry(root(&mut owner, i)).or_default().push(*face);
    }
    parts.into_values().collect()
}

/// A peça como um mapa com pontos de `texel` metros a vê. Cada canto vai para outro
/// da mesma peça, e nunca para o de uma vizinha: assim uma parede não se inclina, e
/// uma peça convexa só pode encolher.
fn thinned(part: &[[Vec3; 3]], texel: f32) -> Vec<[Vec3; 3]> {
    let corners = || part.iter().flatten();
    let low = corners().fold(Vec3::INFINITY, |low, p| low.min(*p));
    let high = corners().fold(Vec3::NEG_INFINITY, |high, p| high.max(*p));
    let mut sides = (high - low).to_array();
    sides.sort_by(f32::total_cmp);
    if sides[1] < texel * LEAST {
        return Vec::new();
    }
    let mut spots: QuickMap<IVec3, Vec3> = Default::default();
    let mut seen: QuickSet<[IVec3; 3]> = Default::default();
    let join = texel * JOIN;
    part.iter()
        .filter_map(|face| {
            let mut keys = face.map(|p| ((p - low) / join).round().as_ivec3());
            let face = [0, 1, 2].map(|k| *spots.entry(keys[k]).or_insert(face[k]));
            // Chapa fina vira um plano só: um lado basta.
            keys.sort_by_key(|key| key.to_array());
            let whole = keys[0] != keys[1] && keys[1] != keys[2];
            (whole && seen.insert(keys)).then_some(face)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mesh::Mesh;
    use glam::vec3;

    fn corners(mesh: &Mesh) -> Vec<[Vec3; 3]> {
        let faces = mesh.0.as_chunks::<3>().0.iter();
        faces.map(|face| face.map(|v| v.pos.into())).collect()
    }

    #[test]
    fn a_map_keeps_the_silhouette_and_drops_what_it_cannot_show() {
        let mut mesh = Mesh::default();
        mesh.bevel(vec3(3., 1., -2.), vec3(1., 0.8, 0.6), 0.003, 0, 0.);
        let whole = mesh.0.len();
        mesh.rod(vec3(0., 3., 0.), vec3(9., 3., 0.), 0.004, 0, 0.);
        let parts = parts(&corners(&mesh));
        assert_eq!(parts.len(), 2);
        // Ponto de dois centímetros: some o fio, e a caixa perde só o chanfro.
        assert!(thinned(&parts[1], 0.02).is_empty());
        let simple = thinned(&parts[0], 0.02);
        assert!(
            simple.len() < 30 && whole > 100,
            "{} de {whole}",
            simple.len()
        );
        let extent = |faces: &[[Vec3; 3]]| {
            let ends = |pick: fn(Vec3, Vec3) -> Vec3| {
                faces.iter().flatten().copied().reduce(pick).unwrap()
            };
            (ends(Vec3::min), ends(Vec3::max))
        };
        let ((a, b), (c, d)) = (extent(&parts[0]), extent(&simple));
        assert!(
            (a - c).abs().max(b - d).max_element() < 0.0101,
            "{a} {b} {c} {d}"
        );
        // Ponto de um milímetro: nada muda.
        assert_eq!(thinned(&parts[0], 0.001).len() * 3, whole);
    }
}

/// Raios até o sol, num mundo de verdade: a lista de cada mapa responde como a
/// malha inteira, a menos da borda da sombra.
///
/// `walked` é a caixa por onde alguém anda.
#[cfg(feature = "checks")]
pub fn every_map_casts_the_same_shadow(
    mesh: crate::mesh::Mesh,
    area: &crate::Area,
    walked: [Vec3; 2],
) {
    use crate::{
        indirect::BLOCKS,
        trace::{Face, Tree},
    };
    let mesh = mesh.0;
    let tree = |faces: &[[Vertex; 3]]| Tree::new(faces.iter().filter_map(Face::new).collect());
    let (glass, still): (Vec<_>, Vec<_>) = mesh.into_iter().partition(Vertex::is_glass);
    let whole = tree(still.as_chunks::<3>().0);
    let plan = Plan::new(
        area,
        &whole,
        &tree(glass.as_chunks::<3>().0),
        workers(),
        BLOCKS - 1,
    );
    let points = still.iter().map(|vertex| vertex.pos.into());
    let gloom = Gloom::new(&whole, &plan, points);
    let maps = [[0.0068, 4.], [0.0215, 8.], [0.0625, 16.], [0.156, 32.]];
    let (positions, indices, sectors) = traced(&still, &maps, |face| gloom.hides(face));
    let faces = still.as_chunks::<3>().0;
    let dark = |face: &&[Vertex; 3]| gloom.hides(face.map(|v| v.pos.into()));
    let dark = faces.iter().filter(dark).count();
    eprintln!(
        "{dark} de {} no escuro, {} cantos",
        faces.len(),
        positions.len()
    );

    // Pontos da rua e dos cômodos, onde a vista de alguém bate.
    let lights = lights();
    let mut seed = 7_u32;
    let mut random = || {
        seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (seed >> 8) as f32 / (1 << 24) as f32
    };
    let mut spots = Vec::new();
    while spots.len() < 40_000 {
        let eye = walked[0] + (walked[1] - walked[0]) * Vec3::new(random(), random(), random());
        let look = Vec3::new(random() - 0.5, random() - 0.5, random() - 0.5).normalize();
        let way = lights[(random() * lights.len() as f32) as usize];
        if let Some((far, face)) = whole.hit(eye, look, 60., false) {
            let n = face.normal();
            let n = if n.dot(look) > 0. { -n } else { n };
            if n.dot(way) > 0.05 {
                spots.push((eye + look * far, n, way));
            }
        }
    }
    for (sectors, [texel, _]) in sectors.iter().zip(maps) {
        let starts = sectors.iter().flat_map(|s| s.vertices.clone().step_by(3));
        let faces: Vec<_> = starts
            .map(|at| {
                let corner = |k| Vec3::from(positions[indices[at as usize + k] as usize]);
                let [a, b, c] = [0, 1, 2].map(corner);
                let normal = (b - a).cross(c - a).normalize_or(Vec3::Y).into();
                [a, b, c].map(|p| Vertex {
                    pos: p.into(),
                    normal,
                    color: [0.5; 3],
                    metal: 0.,
                    surface: [0.; 3],
                })
            })
            .collect();
        let thin = tree(&faces);
        let shaded = |tree: &Tree, from, way| tree.hit(from, way, 300., true).is_some();
        let (mut wrong, mut total) = (0, 0);
        for &(at, n, way) in &spots {
            // O recuo de `lifted`, em light.wgsl.
            let slope = (1. - n.dot(way).powi(2)).max(0.).sqrt();
            let from = at + n * texel * (0.2 + 2. * slope) + way * texel * 0.4;
            let truth = shaded(&whole, from, way);
            let (u, v) = way.any_orthonormal_pair();
            let clear = [u, -u, v, -v]
                .iter()
                .all(|d| shaded(&whole, from + d * texel * 1.5, way) == truth);
            if clear {
                total += 1;
                wrong += usize::from(shaded(&thin, from, way) != truth);
            }
        }
        eprintln!("{texel} m: {} faces, {wrong} de {total}", faces.len());
        assert!(total > 20_000 && wrong * 250 < total, "{wrong} de {total}");
    }
}
