//! Que ponto do corpo cada texel cobre. Pintar por esse ponto, e não pela
//! imagem, faz a mancha atravessar as costuras do mapa sem emenda.

use super::{Draft, image::Image};
use glam::{IVec3, Vec2, Vec3, Vec4};
use std::collections::HashMap;

/// Texels além da borda que recebem a mesma pintura dela, para os níveis menores
/// não trazerem de volta a cor antiga.
const GUTTER: usize = 12;

#[derive(Clone, Copy, Debug)]
pub struct Point {
    pub at: Vec3,
    pub normal: Vec3,
    /// Junta que mais puxa a pele ali.
    pub joint: u16,
    /// Pedaço do mapa, como um molde de costura. Conta do zero.
    pub island: u16,
}

pub struct Atlas {
    pub width: usize,
    pub height: usize,
    /// `None` onde nenhum triângulo passa.
    pub points: Vec<Option<Point>>,
}

impl Atlas {
    /// `normals` são por vértice da malha, já conferidas.
    pub fn new(draft: &Draft, normals: &[Vec3], material: usize, size: [usize; 2]) -> Self {
        let [width, height] = size;
        // A que distância do triângulo está o texel que ficou com o ponto.
        let mut nearest = vec![f32::MAX; width * height];
        let mut points = vec![None; width * height];
        let joint = |vertex: usize| {
            let weights = draft.weights.get(vertex)?;
            let slot = weights.iter().max_by(|a, b| a.1.total_cmp(&b.1))?.0;
            Some(draft.palette.get(usize::from(slot))?.0)
        };
        let triangles = draft.parts.iter().filter(|part| part.0 == material);
        let triangles: Vec<[u32; 3]> = triangles
            .flat_map(|part| part.1.as_chunks::<3>().0)
            .copied()
            .collect();
        let islands = islands(draft, &triangles);
        for (triangle, island) in triangles.iter().zip(islands) {
            let corner = triangle.map(|i| i as usize);
            let scale = Vec2::new(width as f32, height as f32);
            let uv = corner.map(|i| draft.uvs[i] * scale - 0.5);
            let area = (uv[1] - uv[0]).perp_dot(uv[2] - uv[0]);
            if area.abs() < 1e-6 {
                continue;
            }
            let low = uv[0].min(uv[1]).min(uv[2]) - 1.;
            let high = uv[0].max(uv[1]).max(uv[2]) + 1.;
            for y in low.y.floor() as i64..=high.y.ceil() as i64 {
                for x in low.x.floor() as i64..=high.x.ceil() as i64 {
                    let p = Vec2::new(x as f32, y as f32);
                    let part = |i: usize| {
                        let (a, b) = (uv[(i + 1) % 3], uv[(i + 2) % 3]);
                        (b - a).perp_dot(p - a) / area
                    };
                    let inside = Vec3::new(part(0), part(1), part(2));
                    let held = inside.max(Vec3::ZERO);
                    let held = held / held.element_sum();
                    let near = uv[0] * held.x + uv[1] * held.y + uv[2] * held.z;
                    let away = near.distance(p);
                    let column = x.rem_euclid(width as i64) as usize;
                    let texel = y.rem_euclid(height as i64) as usize * width + column;
                    if away > 1. || away >= nearest[texel] {
                        continue;
                    }
                    nearest[texel] = away;
                    let mix = |v: [Vec3; 3]| v[0] * held.x + v[1] * held.y + v[2] * held.z;
                    let main = corner[held.max_position()];
                    points[texel] = Some(Point {
                        at: mix(corner.map(|i| draft.positions[i])),
                        normal: mix(corner.map(|i| normals[i])).normalize_or(Vec3::Y),
                        joint: joint(main).unwrap_or(0),
                        island,
                    });
                }
            }
        }
        let mut atlas = Self {
            width,
            height,
            points,
        };
        for _ in 0..GUTTER {
            atlas.grow();
        }
        atlas
    }

    fn grow(&mut self) {
        let (width, height) = (self.width, self.height);
        let mut added = Vec::new();
        for y in 0..height {
            for x in 0..width {
                if self.points[y * width + x].is_some() {
                    continue;
                }
                let around = [
                    (x.wrapping_sub(1), y),
                    (x + 1, y),
                    (x, y.wrapping_sub(1)),
                    (x, y + 1),
                ];
                let mut around = around.iter().filter(|p| p.0 < width && p.1 < height);
                let found = around.find_map(|p| self.points[p.1 * width + p.0]);
                added.extend(found.map(|point| (y * width + x, point)));
            }
        }
        for (texel, point) in added {
            self.points[texel] = Some(point);
        }
    }

    /// Refaz os texels cobertos, em paralelo. `paint` recebe o índice, o ponto e
    /// a cor atual.
    pub fn paint(
        &self,
        image: &mut Image,
        paint: impl Fn(usize, &Point, [u8; 4]) -> [u8; 4] + Sync,
    ) {
        let workers = std::thread::available_parallelism().map_or(4, usize::from);
        let band = image.pixels.len().div_ceil(workers);
        std::thread::scope(|scope| {
            for (i, pixels) in image.pixels.chunks_mut(band).enumerate() {
                let (points, paint) = (&self.points, &paint);
                scope.spawn(move || {
                    for (j, pixel) in pixels.iter_mut().enumerate() {
                        let texel = i * band + j;
                        if let Some(point) = &points[texel] {
                            *pixel = paint(texel, point, *pixel);
                        }
                    }
                });
            }
        });
    }

    /// Metade da resolução, com o ponto de um dos quatro texels.
    pub fn halved(&self) -> Self {
        let (width, height) = (self.width / 2, self.height / 2);
        let points = (0..width * height)
            .map(|i| {
                let (x, y) = (i % width * 2, i / width * 2);
                let at = |dx: usize, dy: usize| self.points[(y + dy) * self.width + x + dx];
                at(0, 0).or(at(1, 1)).or(at(1, 0)).or(at(0, 1))
            })
            .collect();
        Self {
            width,
            height,
            points,
        }
    }
}

/// Triângulos que se tocam no mapa e no corpo são do mesmo molde.
fn islands(draft: &Draft, triangles: &[[u32; 3]]) -> Vec<u16> {
    let key = |i: u32| {
        let (at, uv) = (draft.positions[i as usize], draft.uvs[i as usize]);
        let near = |v: f32| (v * 16384.).round() as i32;
        [at.x, at.y, at.z, uv.x, uv.y].map(near)
    };
    let mut first: HashMap<[i32; 5], usize> = HashMap::new();
    let mut parent: Vec<usize> = (0..triangles.len()).collect();
    fn root(parent: &mut [usize], mut i: usize) -> usize {
        while parent[i] != i {
            parent[i] = parent[parent[i]];
            i = parent[i];
        }
        i
    }
    for (i, triangle) in triangles.iter().enumerate() {
        for &corner in triangle {
            let other = *first.entry(key(corner)).or_insert(i);
            let (a, b) = (root(&mut parent, i), root(&mut parent, other));
            parent[a.max(b)] = a.min(b);
        }
    }
    let mut names: HashMap<usize, u16> = HashMap::new();
    (0..triangles.len())
        .map(|i| {
            let next = names.len() as u16;
            *names.entry(root(&mut parent, i)).or_insert(next)
        })
        .collect()
}

/// Ruído de gradiente de -1 a 1, com detalhes de cerca de uma unidade.
pub fn noise(p: Vec3) -> f32 {
    let cell = p.floor();
    let f = p - cell;
    let cell = cell.as_ivec3();
    let ease = f * f * f * (f * (f * 6. - 15.) + 10.);
    let corner = |offset: IVec3| {
        let c = cell + offset;
        let mut h = (c.x as u32).wrapping_mul(0x8da6_b343)
            ^ (c.y as u32).wrapping_mul(0xd816_3841)
            ^ (c.z as u32).wrapping_mul(0xcb1a_b31f);
        h = (h ^ (h >> 15)).wrapping_mul(0x2c1b_3c6d);
        h = (h ^ (h >> 12)).wrapping_mul(0x297a_2d39);
        h ^= h >> 15;
        let axis = |shift: u32| (h >> shift & 1023) as f32 / 511.5 - 1.;
        Vec3::new(axis(0), axis(10), axis(20)).dot(f - offset.as_vec3())
    };
    let mix = |a: f32, b: f32, t: f32| a + (b - a) * t;
    let edge = |y: i32, z: i32| {
        let ends = [corner(IVec3::new(0, y, z)), corner(IVec3::new(1, y, z))];
        mix(ends[0], ends[1], ease.x)
    };
    let face = |z: i32| mix(edge(0, z), edge(1, z), ease.y);
    (mix(face(0), face(1), ease.z) * 1.35).clamp(-1., 1.)
}

/// Soma de oitavas, cada uma com o dobro do detalhe e metade do peso.
pub fn layered(p: Vec3, octaves: u32) -> f32 {
    let mut sum = Vec4::ZERO;
    let (mut scale, mut weight) = (1., 1.);
    for i in 0..octaves {
        sum.x += noise(p * scale + i as f32 * 19.7) * weight;
        sum.y += weight;
        scale *= 2.03;
        weight *= 0.5;
    }
    sum.x / sum.y
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Dois triângulos que cobrem metade do mapa com um retângulo de 1 × 0,5 m.
    fn strip() -> Draft {
        let corner = |u: f32, v: f32| Vec2::new(u, v);
        Draft {
            positions: vec![
                Vec3::ZERO,
                Vec3::X,
                Vec3::new(1., -0.5, 0.),
                Vec3::new(0., -0.5, 0.),
            ],
            uvs: vec![
                corner(0., 0.),
                corner(1., 0.),
                corner(1., 0.5),
                corner(0., 0.5),
            ],
            weights: vec![
                vec![(0, 1.)],
                vec![(1, 0.7), (0, 0.3)],
                vec![(1, 1.)],
                vec![(0, 1.)],
            ],
            palette: vec![(3, Default::default()), (8, Default::default())],
            parts: vec![(0, vec![0, 1, 2, 0, 2, 3])],
            ..Default::default()
        }
    }

    #[test]
    fn each_texel_knows_its_place_on_the_body() {
        let draft = strip();
        let atlas = Atlas::new(&draft, &[Vec3::NEG_Z; 4], 0, [64, 64]);
        for (x, y) in [(3, 2), (40, 17), (62, 30)] {
            let point = atlas.points[y * 64 + x].unwrap();
            let wanted = Vec3::new((x as f32 + 0.5) / 64., -(y as f32 + 0.5) / 64., 0.);
            assert!(point.at.distance(wanted) < 1e-4, "{} {wanted}", point.at);
            assert_eq!(point.joint, if x > 32 { 8 } else { 3 });
        }
        // A sobra passa da borda e não toma o mapa inteiro.
        let row = |y: usize| atlas.points[y * 64 + 20];
        assert!((row(32 + GUTTER - 2).unwrap().at.y + 0.5).abs() < 0.02);
        assert!(row(32 + GUTTER + 4).is_none());
        assert_eq!(row(3).unwrap().island, 0);
        // Outro material não pinta neste mapa.
        let empty = Atlas::new(&draft, &[Vec3::NEG_Z; 4], 1, [64, 64]);
        assert!(empty.points.iter().all(Option::is_none));
    }

    #[test]
    fn noise_is_smooth_and_fills_its_range() {
        let (mut low, mut high, mut step) = (0_f32, 0_f32, 0_f32);
        for i in 0..20_000 {
            let p = Vec3::new(i as f32 * 0.01, 3.3, i as f32 * 0.0037);
            let value = noise(p);
            low = low.min(value);
            high = high.max(value);
            step = step.max((noise(p + Vec3::X * 0.01) - value).abs());
        }
        assert!(low < -0.6 && high > 0.6, "{low} {high}");
        assert!(step < 0.06, "{step}");
    }
}
