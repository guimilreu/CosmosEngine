//! Agrupamento em células. Cada triângulo pertence a uma única célula,
//! mas os limites incluem os vértices inteiros, inclusive de cabos e ruas.
use crate::mesh::Mesh;
use glam::{Mat4, Vec2, Vec3, Vec3Swizzles, Vec4, Vec4Swizzles, vec4};
use std::ops::Range;

pub struct Sector {
    pub vertices: Range<u32>,
    center: Vec3,
    half: Vec3,
}

impl Sector {
    /// `points` são os cantos do que está em `vertices`.
    pub fn new(vertices: Range<u32>, points: impl Iterator<Item = Vec3>) -> Self {
        let mut lo = Vec3::splat(f32::MAX);
        let mut hi = -lo;
        for p in points {
            lo = lo.min(p);
            hi = hi.max(p);
        }
        Self {
            vertices,
            center: (hi + lo) * 0.5,
            half: (hi - lo) * 0.5 + Vec3::splat(0.05),
        }
    }

    /// Retângulo que a caixa ocupa numa projeção paralela: canto de menor e de maior
    /// coordenada.
    pub fn spot(&self, matrix: Mat4) -> Vec4 {
        let at = matrix.transform_point3(self.center).xy();
        let half = [0, 1].map(|axis| matrix.row(axis).xyz().abs().dot(self.half));
        let (low, high) = (at - Vec2::from(half), at + Vec2::from(half));
        vec4(low.x, low.y, high.x, high.y)
    }

    /// Do olho ao ponto mais próximo da caixa.
    pub fn distance(&self, eye: Vec3) -> f32 {
        ((eye - self.center).abs() - self.half)
            .max(Vec3::ZERO)
            .length()
    }
}

/// Trechos seguidos de uma malha pequena, cada um com até `side` metros, sem mudar a ordem
/// dela.
pub fn runs(mesh: &Mesh, side: f32) -> Vec<Sector> {
    let mut runs: Vec<(Range<u32>, [Vec3; 2])> = Vec::new();
    for (at, face) in (0..).step_by(3).zip(mesh.0.as_chunks::<3>().0) {
        let [a, b, c] = face.each_ref().map(|vertex| Vec3::from(vertex.pos));
        let (low, high) = (a.min(b).min(c), a.max(b).max(c));
        match runs.last_mut() {
            Some((run, ends)) if (high.max(ends[1]) - low.min(ends[0])).max_element() <= side => {
                run.end = at + 3;
                *ends = [low.min(ends[0]), high.max(ends[1])];
            }
            _ => runs.push((at..at + 3, [low, high])),
        }
    }
    let runs = runs.into_iter();
    runs.map(|(run, ends)| Sector::new(run, ends.into_iter()))
        .collect()
}

/// Reordena `mesh` em células de `side` metros.
pub fn partition(mesh: &mut Mesh, side: f32) -> Vec<Sector> {
    let mut groups = std::collections::BTreeMap::new();
    for tri in mesh.0.as_chunks::<3>().0 {
        let p = Vec3::from(tri[0].pos);
        let key = ((p.x / side).floor() as i32, (p.z / side).floor() as i32);
        groups
            .entry(key)
            .or_insert_with(Vec::new)
            .extend_from_slice(tri);
    }
    mesh.0.clear();
    groups
        .into_values()
        .map(|vs| {
            let start = mesh.0.len() as u32;
            mesh.0.extend(&vs);
            let points = vs.iter().map(|vertex| vertex.pos.into());
            Sector::new(start..mesh.0.len() as u32, points)
        })
        .collect()
}

pub fn visible<'a>(sectors: impl IntoIterator<Item = &'a Sector>, matrix: Mat4) -> Vec<Range<u32>> {
    let [x, y, z, w] = matrix.transpose().to_cols_array_2d().map(glam::Vec4::from);
    let planes = [w + x, w - x, w + y, w - y, z, w - z];
    let mut ranges: Vec<Range<u32>> = vec![];
    for cell in sectors {
        if planes
            .iter()
            .any(|p| p.dot(cell.center.extend(1.)) + p.truncate().abs().dot(cell.half) < 0.)
        {
            continue;
        }
        if let Some(last) = ranges.last_mut()
            && last.end == cell.vertices.start
        {
            last.end = cell.vertices.end;
        } else {
            ranges.push(cell.vertices.clone());
        }
    }
    ranges
}
#[test]
fn long_crossing_geometry_survives() {
    let mut mesh = Mesh::default();
    mesh.cuboid(Vec3::ZERO, Vec3::new(70., 0.1, 0.1), 0, 0.);
    mesh.cuboid(Vec3::splat(20.), Vec3::ONE, 0, 0.);
    let cells = partition(&mut mesh, 8.);
    assert_eq!(
        visible(&cells, Mat4::IDENTITY)
            .iter()
            .map(|r| r.len())
            .sum::<usize>(),
        36
    );
}

#[test]
fn runs_keep_every_face_and_split_what_is_far_apart() {
    let mut mesh = Mesh::default();
    for x in [0., 0.5, 30., 31.] {
        mesh.cuboid(Vec3::new(x, 1., 0.), Vec3::splat(0.2), 0, 0.);
    }
    let runs = runs(&mesh, 2.);
    let faces: Vec<_> = runs.iter().map(|run| run.vertices.clone()).collect();
    let all = mesh.0.len() as u32;
    assert_eq!(faces, [0..all / 2, all / 2..all]);
    let spot = runs[1].spot(Mat4::from_scale(Vec3::splat(0.1)));
    assert!(spot.x < 2.99 && spot.z > 3.11, "{spot}");
}
