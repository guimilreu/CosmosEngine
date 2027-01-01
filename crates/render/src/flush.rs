//! Duas faces de aparência diferente no mesmo plano disputam cada pixel, e a que
//! ganha muda com a câmera. Esta conferência acha os pares que alguém consegue ver.

use crate::{
    mesh::Mesh,
    rooms::spread,
    trace::{Face, Tree},
};
use glam::{IVec3, Vec2, Vec3, ivec3};
use std::{collections::BTreeMap, panic::Location};

/// Afastamento que a profundidade da câmera ainda separa no fim da rua, em metros.
const APART: f32 = 0.00015;
/// Lado das células em que os pares são procurados.
const CELL: f32 = 0.5;
/// Área abaixo da qual a disputa não se nota, em metros quadrados.
const SPECK: f32 = 0.0001;

struct Side {
    corners: [Vec3; 3],
    normal: Vec3,
    color: Vec3,
    metal: f32,
    material: i32,
    origin: Option<&'static Location<'static>>,
}

impl Side {
    fn differs(&self, other: &Self) -> bool {
        self.material != other.material
            || (self.metal - other.metal).abs() > 0.15
            || (self.color - other.color).abs().max_element() > 0.05
    }

    /// Altura do plano no eixo em que ele é mais de frente, no centro de uma célula.
    fn level(&self, middle: Vec3) -> (usize, f32) {
        let axis = self.normal.abs().max_position();
        let away = (self.corners[0] - middle).dot(self.normal);
        (axis, away / self.normal[axis])
    }

    /// Onde as duas se sobrepõem: área e pontos espalhados por ela, o centro antes.
    fn shared(&self, other: &Self) -> Option<(f32, Vec<Vec3>)> {
        let (u, v) = self.normal.any_orthonormal_pair();
        let from = self.corners[0];
        let flat = |p: Vec3| Vec2::new((p - from).dot(u), (p - from).dot(v));
        let mine = self.corners.map(flat);
        let turn = (mine[1] - mine[0]).perp_dot(mine[2] - mine[0]).signum();
        let mut shape: Vec<Vec2> = other.corners.map(flat).into();
        for k in 0..3 {
            let (start, way) = (mine[k], (mine[(k + 1) % 3] - mine[k]) * turn);
            let inside = |p: Vec2| way.perp_dot(p - start);
            let mut kept = Vec::new();
            for i in 0..shape.len() {
                let (p, q) = (shape[i], shape[(i + 1) % shape.len()]);
                let (a, b) = (inside(p), inside(q));
                if a >= 0. {
                    kept.push(p);
                }
                if (a > 0.) != (b > 0.) && (a - b).abs() > 1e-12 {
                    kept.push(p + (q - p) * (a / (a - b)));
                }
            }
            shape = kept;
        }
        let first = *shape.first()?;
        let (mut area, mut center) = (0., Vec2::ZERO);
        for pair in shape[1..].windows(2) {
            let part = (pair[0] - first).perp_dot(pair[1] - first) * 0.5;
            area += part;
            center += (first + pair[0] + pair[1]) / 3. * part;
        }
        if area.abs() < 1e-7 {
            return None;
        }
        center /= area;
        let around = shape.iter().map(|corner| center.lerp(*corner, 0.7));
        let spots = std::iter::once(center).chain(around);
        Some((
            area.abs(),
            spots.map(|p| from + u * p.x + v * p.y).collect(),
        ))
    }
}

/// Se dali se avista alguma coisa a mais de um metro, sem estar dentro de um sólido.
fn seen(tree: &Tree, at: Vec3, normal: Vec3) -> bool {
    const RAYS: usize = 32;
    let (u, v) = normal.any_orthonormal_pair();
    let (mut open, mut buried) = (0, 0);
    for i in 0..RAYS {
        let (s, c) = (i as f32 * 2.399_963).sin_cos();
        let r = ((i as f32 + 0.5) / RAYS as f32).sqrt() * 0.97;
        let way = u * (r * c) + v * (r * s) + normal * (1. - r * r).sqrt();
        match tree.hit(at + normal * APART * 2., way, 30., false) {
            Some((_, face)) if face.normal().dot(way) > 0. => buried += 1,
            Some((far, _)) => open += usize::from(far > 1.),
            None => open += 1,
        }
    }
    open * 6 >= RAYS && buried * 10 < RAYS
}

/// Os pares à vista: uma linha por origem e lugar, do maior para o menor.
fn fights(mesh: &Mesh) -> Vec<String> {
    let faces = mesh.0.as_chunks::<3>().0;
    let sides: Vec<_> = faces
        .iter()
        .zip(mesh.origins())
        .filter(|(face, _)| !face[0].is_glass() && (0. ..=3.).contains(&face[0].metal))
        .filter_map(|(face, origin)| {
            let corners = face.map(|v| Vec3::from(v.pos));
            let [a, b, c] = corners;
            Some(Side {
                corners,
                normal: (b - a).cross(c - a).try_normalize()?,
                color: face.iter().map(|v| Vec3::from(v.color)).sum::<Vec3>() / 3.,
                metal: face[0].metal,
                material: face[0].surface[2] as i32,
                origin,
            })
        })
        .collect();
    let solid = faces.iter().filter(|face| !face[0].is_glass());
    let tree = Tree::new(solid.filter_map(Face::new).collect());

    let mut cells: BTreeMap<[i32; 3], Vec<usize>> = BTreeMap::new();
    let cell = |p: Vec3| (p / CELL).floor().as_ivec3();
    for (i, side) in sides.iter().enumerate() {
        let [a, b, c] = side.corners;
        let (low, high) = (cell(a.min(b).min(c)), cell(a.max(b).max(c)));
        for x in low.x..=high.x {
            for y in low.y..=high.y {
                for z in low.z..=high.z {
                    // A caixa de um triângulo inclinado passa por células que ele não toca.
                    let middle = (ivec3(x, y, z).as_vec3() + 0.5) * CELL;
                    let away = (a - middle).dot(side.normal).abs();
                    if away <= side.normal.abs().element_sum() * CELL * 0.5 + APART {
                        cells.entry([x, y, z]).or_default().push(i);
                    }
                }
            }
        }
    }
    let cells: Vec<_> = cells.into_iter().collect();
    let workers = std::thread::available_parallelism().map_or(4, usize::from);
    let found = spread(cells.len(), workers, |n| {
        let (at, inside) = &cells[n];
        let middle = (IVec3::from(*at).as_vec3() + 0.5) * CELL;
        let mut order: Vec<_> = inside
            .iter()
            .map(|&i| (sides[i].level(middle), i))
            .collect();
        order.sort_by(|a, b| a.0.0.cmp(&b.0.0).then(a.0.1.total_cmp(&b.0.1)));
        let mut found = Vec::new();
        for (k, &((axis, level), i)) in order.iter().enumerate() {
            let near = order[k + 1..]
                .iter()
                .take_while(|next| next.0.0 == axis && next.0.1 - level < APART * 4.);
            for &(_, j) in near {
                let (a, b) = (&sides[i], &sides[j]);
                let gap = |p: &Vec3| (*p - a.corners[0]).dot(a.normal).abs();
                if a.normal.dot(b.normal).abs() < 0.9999
                    || !a.differs(b)
                    || b.corners.iter().map(gap).fold(0., f32::max) > APART
                {
                    continue;
                }
                let Some((area, spots)) = a.shared(b) else {
                    continue;
                };
                // O mesmo par aparece em toda célula que os dois tocam: vale a do
                // centro, com folga para o plano que passa rente à borda dela.
                if (spots[0] - middle).abs().max_element() > CELL * 0.5 + 0.001 {
                    continue;
                }
                let sight = |p: &Vec3| seen(&tree, *p, a.normal) || seen(&tree, *p, -a.normal);
                if let Some(spot) = spots.iter().find(|p| sight(p)) {
                    found.push((i.min(j), i.max(j), area, *spot));
                }
            }
        }
        found
    });
    let mut found: Vec<_> = found.into_iter().flatten().collect();
    found.sort_by_key(|pair| (pair.0, pair.1));
    found.dedup_by_key(|pair| (pair.0, pair.1));
    let mut groups: BTreeMap<_, (f32, Vec3)> = BTreeMap::new();
    for (i, j, area, spot) in found {
        let name = |side: &Side| {
            side.origin.map_or("outra malha".into(), |l| {
                let file = l.file().rsplit("src/").next().unwrap_or(l.file());
                format!("{file}:{}", l.line())
            })
        };
        let place = (spot / 4.).floor().as_ivec3().to_array();
        let group = groups.entry((name(&sides[i]), name(&sides[j]), place));
        let group = group.or_insert((0., spot));
        group.0 += area;
    }
    let mut groups: Vec<_> = groups.into_iter().filter(|g| g.1.0 > SPECK).collect();
    groups.sort_by(|a, b| b.1.0.total_cmp(&a.1.0));
    let line = |((a, b, _), (area, at)): &((String, String, [i32; 3]), (f32, Vec3))| {
        format!(
            "{:8.0} cm² em {:.2} {:.2} {:.2}: {a} com {b}",
            area * 1e4,
            at.x,
            at.y,
            at.z
        )
    };
    groups.iter().map(line).collect()
}

pub fn no_two_faces_in_sight_share_a_plane(mut mesh: Mesh) {
    let drafts = mesh.drafts();
    let mut found = fights(&mesh);
    for (name, draft) in &drafts {
        let inside = |line| format!("{line}, na peça {name}");
        found.extend(fights(draft).into_iter().map(inside));
    }
    assert!(
        found.is_empty(),
        "{} disputas:\n{}",
        found.len(),
        found.join("\n")
    );
}
