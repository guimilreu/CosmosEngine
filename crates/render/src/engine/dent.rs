//! Amassado. Uma grade de deslocamentos envolve a malha em repouso e a dobra antes de
//! as juntas a levarem ao lugar: serve a qualquer lataria, e ninguém toca nos vértices.

use bytemuck::{Pod, Zeroable};
use glam::{Mat3, UVec3, Vec3};

/// Maior deslocamento que um ponto guarda, em metros. Espelha skin.wgsl.
const REACH: f32 = 0.5;

/// Pontos a distâncias iguais numa caixa, em metros.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Grid {
    corner: Vec3,
    step: f32,
    size: UVec3,
}

impl Grid {
    pub fn over(low: Vec3, high: Vec3, step: f32) -> Self {
        Self {
            corner: low,
            step,
            size: ((high - low) / step).ceil().as_uvec3() + 1,
        }
    }

    /// Na ordem em que `Dent` guarda os deslocamentos.
    pub fn points(self) -> impl Iterator<Item = Vec3> {
        let Self { corner, step, size } = self;
        let along = move |z, y| (0..size.x).map(move |x| UVec3::new(x, y, z));
        let layer = move |z| (0..size.y).flat_map(move |y| along(z, y));
        let points = (0..size.z).flat_map(layer);
        points.map(move |at| corner + at.as_vec3() * step)
    }
}

/// Quanto cada ponto de uma grade saiu do lugar. Fora dela nada sai.
#[derive(Clone, Debug, PartialEq)]
pub struct Dent {
    grid: Grid,
    pub(super) moves: Vec<[i16; 4]>,
    /// Maior deslocamento, em metros.
    pub(super) reach: f32,
}

/// Uma grade como `Job` a leva, em skin.wgsl. Sem pontos não há amassado.
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
#[repr(C)]
pub(super) struct Fold {
    corner: [f32; 3],
    /// Pontos por metro.
    density: f32,
    size: [u32; 3],
    pub first: u32,
}

impl Dent {
    /// Um deslocamento por ponto de `grid`, em metros.
    pub fn new(grid: Grid, moves: impl IntoIterator<Item = Vec3>) -> Self {
        let mut reach = 0_f32;
        let packed = moves.into_iter().map(|by| {
            reach = reach.max(by.length());
            let [x, y, z] = (by / REACH).clamp(Vec3::NEG_ONE, Vec3::ONE).to_array();
            [x, y, z, 0.].map(|v| (v * 32767.).round() as i16)
        });
        let moves: Vec<_> = packed.collect();
        assert_eq!(moves.len(), grid.size.element_product() as usize);
        Self { grid, moves, reach }
    }

    pub(super) fn fold(&self, first: u32) -> Fold {
        Fold {
            corner: self.grid.corner.into(),
            density: 1. / self.grid.step,
            size: self.grid.size.into(),
            first,
        }
    }

    /// Para onde vai `p` e como a vizinhança dele se dobra, com a mesma conta de
    /// skin.wgsl: a média dos 27 pontos em volta, que muda sem quina de uma casa da
    /// grade para outra.
    pub fn bend(&self, p: Vec3) -> (Vec3, Mat3) {
        let Grid { corner, step, size } = self.grid;
        let at = (p - corner) / step;
        let middle = at.round();
        let d = at - middle;
        let half = Vec3::splat(0.5);
        let pull = [
            (half - d) * (half - d) * 0.5,
            Vec3::splat(0.75) - d * d,
            (half + d) * (half + d) * 0.5,
        ];
        let rise = [d - half, d * -2., d + half];
        let (mut to, mut fold) = (p, Mat3::IDENTITY);
        for i in 0..27 {
            let [x, y, z] = [i % 3, i / 3 % 3, i / 9];
            let spot = middle.as_ivec3() + glam::ivec3(x as i32, y as i32, z as i32) - 1;
            if spot.min_element() < 0 || spot.cmpge(size.as_ivec3()).any() {
                continue;
            }
            let spot = spot.as_uvec3();
            let index = (spot.z * size.y + spot.y) * size.x + spot.x;
            let [a, b, c, _] = self.moves[index as usize].map(|v| f32::from(v) / 32767. * REACH);
            let by = Vec3::new(a, b, c);
            to += by * pull[x].x * pull[y].y * pull[z].z;
            fold.x_axis += by * rise[x].x * pull[y].y * pull[z].z / step;
            fold.y_axis += by * pull[x].x * rise[y].y * pull[z].z / step;
            fold.z_axis += by * pull[x].x * pull[y].y * rise[z].z / step;
        }
        (to, fold)
    }
}

/// Leva uma normal por uma dobra: a matriz dos cofatores, que continua valendo onde ela
/// achata.
pub fn faced(fold: Mat3, normal: Vec3) -> Vec3 {
    let [x, y, z] = [fold.x_axis, fold.y_axis, fold.z_axis];
    y.cross(z) * normal.x + z.cross(x) * normal.y + x.cross(y) * normal.z
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::vec3;

    #[test]
    fn a_linear_push_comes_back_exact() {
        // A média quadrática devolve sem erro o que varia em linha reta.
        let slope = Mat3::from_cols(
            vec3(-0.1, 0.02, 0.),
            vec3(0.05, 0., -0.03),
            vec3(0., 0.04, -0.12),
        );
        let push = |p: Vec3| slope * p + vec3(0.01, 0.02, -0.03);
        let grid = Grid::over(Vec3::NEG_ONE, Vec3::ONE, 0.125);
        let dent = Dent::new(grid, grid.points().map(push));
        for p in [Vec3::ZERO, vec3(0.31, -0.62, 0.4), vec3(-0.7, 0.0625, 0.33)] {
            let (to, fold) = dent.bend(p);
            assert!(to.distance(p + push(p)) < 3e-5, "{to}");
            let bent = Mat3::IDENTITY + slope;
            assert!(fold.abs_diff_eq(bent, 3e-4), "{fold}");
            // A normal continua em pé sobre a chapa dobrada.
            let n = vec3(0.3, 0.8, -0.5).normalize();
            let (a, b) = n.any_orthonormal_pair();
            let turned = faced(fold, n);
            assert!(turned.dot(fold * a).abs() < 1e-5 && turned.dot(fold * b).abs() < 1e-5);
        }
        assert_eq!(
            dent.bend(Vec3::splat(3.)),
            (Vec3::splat(3.), Mat3::IDENTITY)
        );
    }
}
