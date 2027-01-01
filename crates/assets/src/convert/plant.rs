//! Planta com milhões de folhas modeladas uma a uma vira cartões.
//!
//! Folhagem não se reduz fundindo vértices: a copa murcha. No nível principal cada
//! folha ou raminho vira uma tira justa ao contorno, curvada como o original. Nos
//! seguintes as folhas se juntam em ramos, alguns ramos são fotografados para o
//! atlas, e cada grupo vira um cartão com a mesma área de folha que substitui. Por
//! isso a copa conserva o volume até o último nível.

use super::{ConvertError, Draft, Finish, Gloss, Scene, cook, image::Image, simplify};
use crate::{Geometry, Mesh, Package, Surface};
use glam::{Mat3, Vec2, Vec3};
use std::{collections::HashMap, f32::consts::PI};

/// Pixels que um metro ocupa a um metro, em 1080 linhas e 60° na vertical. Leva
/// a distância de troca ao erro que a engine compara.
const LENS: f32 = 935.;
/// Amostras por lado de cada pixel do atlas.
const FINE: usize = 2;
/// Lado do atlas, o maior que o formato aceita.
const SIDE: usize = 2048;

#[derive(Clone, Debug, PartialEq)]
pub struct Plan {
    /// Materiais que são folha, por pedaço do nome. O resto é madeira.
    pub leaves: Vec<String>,
    /// Materiais que ficam de fora.
    pub drop: Vec<String>,
    /// Casca de toda a madeira. Um material a menos é um desenho a menos.
    pub bark: Option<String>,
    pub scale: f32,
    /// Moita: quantas variantes, quantos pés em cada uma e o raio em metros.
    pub clump: Option<(usize, usize, f32)>,
    /// Triângulos de folha do nível principal. Zero o dispensa.
    pub hero: usize,
    /// Cartões dos níveis seguintes.
    pub cards: [usize; 4],
    /// Triângulos de madeira em cada nível.
    pub wood: [usize; 5],
    /// Metros, do olho ao centro da planta, em que cada nível dá lugar ao seguinte.
    pub swap: [f32; 4],
    /// Ramos fotografados para cada um deles.
    pub shots: [usize; 4],
    /// Lado de cada foto no atlas.
    pub tile: usize,
    /// Resolução das folhas soltas, em relação à textura de origem.
    pub grain: f32,
    /// Folha fotografada sobre preto, sem alfa: abaixo desta luz é vazio.
    pub key: f32,
    /// Quanto a normal copia a do chão, de 0 a 1. É o que faz a relva clarear
    /// junto com o gramado em que ela está.
    pub lawn: f32,
    /// Raio, em metros, de um retalho de gramado. A planta vira a touceira que as
    /// fotos repetem dentro dele. Zero é planta comum.
    pub sward: f32,
    /// Fator sobre a cor da folha, em luz linear.
    pub tone: Vec3,
}

impl Plan {
    pub fn parse(options: &[(&str, &str)]) -> Result<Self, String> {
        let mut plan = Self {
            leaves: Vec::new(),
            drop: Vec::new(),
            bark: None,
            scale: 1.,
            clump: None,
            hero: 60_000,
            cards: [2400, 640, 160, 45],
            wood: [20_000, 6000, 2500, 700, 150],
            swap: [12., 28., 60., 130.],
            shots: [8, 6, 4, 3],
            tile: 256,
            grain: 0.5,
            key: 0.,
            lawn: 0.,
            sward: 0.,
            tone: Vec3::ONE,
        };
        for &(key, value) in options {
            let words = || -> Vec<String> { value.split(',').map(String::from).collect() };
            let numbers: Vec<f32> = value.split(',').filter_map(|v| v.parse().ok()).collect();
            let one = || {
                numbers
                    .first()
                    .copied()
                    .ok_or_else(|| format!("{key} pede um número"))
            };
            match key {
                "leaves" => plan.leaves = words(),
                "drop" => plan.drop = words(),
                "bark" => plan.bark = Some(value.into()),
                "scale" => plan.scale = one()?,
                "clump" => {
                    let [variants, feet, radius] = list(key, &numbers)?;
                    plan.clump = Some((variants as usize, feet as usize, radius));
                }
                "tile" => plan.tile = one()? as usize,
                "grain" => plan.grain = one()?,
                "hero" => plan.hero = one()? as usize,
                "cards" => plan.cards = list(key, &numbers)?.map(|v| v as usize),
                "wood" => plan.wood = list(key, &numbers)?.map(|v| v as usize),
                "shots" => plan.shots = list(key, &numbers)?.map(|v| v as usize),
                "swap" => plan.swap = list(key, &numbers)?,
                "key" => plan.key = one()?,
                "lawn" => plan.lawn = one()?,
                "sward" => plan.sward = one()?,
                "tone" => plan.tone = list(key, &numbers)?.into(),
                _ => return Err(format!("planta não conhece {key}")),
            }
        }
        let fits = [128, 256, 512, 1024].contains(&plan.tile);
        let sane = plan.scale.is_finite() && plan.scale > 0. && plan.swap.is_sorted();
        if plan.leaves.is_empty() || !fits || !sane || plan.shots.contains(&0) {
            return Err(
                "planta pede leaves, scale > 0, swap crescente, shots > 0 e tile de 128 a 1024"
                    .into(),
            );
        }
        Ok(plan)
    }
}

fn list<const N: usize>(key: &str, numbers: &[f32]) -> Result<[f32; N], String> {
    numbers
        .try_into()
        .map_err(|_| format!("{key} pede {N} números"))
}

/// Folha solta: os triângulos ligados entre si.
struct Leaf {
    triangles: Vec<[u32; 3]>,
    center: Vec3,
    area: f32,
}

/// Haste de um talo. O que segue as folhas não a estica nem a fotografa: longe
/// do pé ela viraria uma lança solta.
struct Stem {
    leaf: u32,
    round: bool,
}

/// Grupo de folhas e o plano em que ele melhor se deita. As colunas da base são
/// direita, ponta e frente.
struct Cluster {
    /// Maior lado do grupo, de frente.
    side: f32,
    leaves: Vec<u32>,
    center: Vec3,
    area: f32,
    basis: Mat3,
    /// O que afasta o grupo de uma boa foto: ser fundo ou comprido demais.
    awkward: f32,
}

/// Foto no atlas, com o retângulo que ela cobre no plano do grupo, contado do
/// centro dele.
struct Shot {
    low: Vec2,
    high: Vec2,
    uv: [Vec2; 2],
    /// O que a foto cobre de fato, sem o vazio nem o que ficou atrás.
    area: f32,
    /// Bordas esquerda e direita do que há em cada fatia, de baixo para cima.
    slices: [[f32; 2]; SLICES],
}

/// Folha ou raminho que se repete pela copa: a mesma região da textura em muitos
/// lugares. A foto é tirada no plano da textura.
struct Sprig {
    material: usize,
    /// Região da textura, para reconhecer as repetições.
    region: [Vec2; 2],
    middle: Vec2,
    across: Vec2,
    along: Vec2,
    shot: Shot,
}

struct Atlas {
    /// Prateleiras: altura em que começam, altura delas e quanto já têm.
    shelves: Vec<[usize; 3]>,
    /// Cor linear com a cobertura no alfa, e normal no plano da foto.
    color: Vec<[f32; 4]>,
    normal: Vec<Vec3>,
}

/// Pintura de um triângulo: imagem linear já lida e fator de cor.
struct Skin<'a> {
    image: Option<&'a Image>,
    key: f32,
    tone: Vec3,
}

struct Film {
    size: [usize; 2],
    low: Vec2,
    pixel: Vec2,
    depth: Vec<f32>,
    color: Vec<Vec3>,
    normal: Vec<Vec3>,
}

/// Pedaços de um cartão, de baixo para cima.
const CARD: usize = 3;

/// Fatias em que se mede o contorno de um raminho.
const SLICES: usize = 24;

fn linear(c: u8) -> f32 {
    super::image::linear(f32::from(c) / 255.)
}

fn chance(seed: usize) -> f32 {
    let mut x = (seed as u32).wrapping_mul(0x9E37_79B9) ^ 0x5bd1_e995;
    x = (x ^ (x >> 15)).wrapping_mul(0x85eb_ca6b);
    x = (x ^ (x >> 13)).wrapping_mul(0xc2b2_ae35);
    ((x ^ (x >> 16)) >> 8) as f32 / 16_777_216.
}

fn texel(image: &Image, uv: Vec2) -> [u8; 4] {
    let place =
        |v: f32, size: usize| ((v - v.floor()) * size as f32).min(size as f32 - 1.) as usize;
    image.pixels[place(uv.y, image.height) * image.width + place(uv.x, image.width)]
}

impl Skin<'_> {
    fn at(&self, uv: Vec2) -> Option<Vec3> {
        let Some(image) = self.image else {
            return Some(self.tone);
        };
        let [r, g, b, a] = texel(image, uv);
        let color = Vec3::new(linear(r), linear(g), linear(b));
        (a > 100 && color.max_element() >= self.key).then(|| color * self.tone)
    }
}

impl Film {
    /// `tile` é o tamanho no atlas.
    fn new(tile: [usize; 2], low: Vec2, high: Vec2) -> Self {
        let size = tile.map(|side| side * FINE);
        let area = size[0] * size[1];
        Self {
            size,
            low,
            pixel: (high - low) / Vec2::new(size[0] as f32, size[1] as f32),
            depth: vec![f32::MIN; area],
            color: vec![Vec3::ZERO; area],
            normal: vec![Vec3::Z; area],
        }
    }

    /// Projeção paralela: `basis` leva do modelo ao plano, com Z para quem vê.
    fn draw(
        &mut self,
        draft: &Draft,
        normals: &[Vec3],
        triangles: &[[u32; 3]],
        skin: &Skin,
        center: Vec3,
        basis: Mat3,
    ) {
        let flat = basis.transpose();
        for t in triangles {
            let corner = t.map(|i| i as usize);
            let at = corner.map(|i| flat * (draft.positions[i] - center));
            self.triangle(at, |w| {
                let color = skin.at(blend(corner.map(|i| draft.uvs[i].extend(0.)), w).truncate())?;
                let normal = flat * blend(corner.map(|i| normals[i]), w);
                // A folha tem duas faces, e a foto só mostra a de cá.
                let normal = if normal.z < 0. { -normal } else { normal };
                Some((color, normal))
            });
        }
    }

    /// Pinta o que estiver mais perto. `texel` recebe os pesos dos três cantos.
    fn triangle(&mut self, p: [Vec3; 3], texel: impl Fn(Vec3) -> Option<(Vec3, Vec3)>) {
        let q = p.map(|p| (p.truncate() - self.low) / self.pixel);
        let area = (q[1] - q[0]).perp_dot(q[2] - q[0]);
        if area.abs() < 1e-9 {
            return;
        }
        let last = Vec2::new(self.size[0] as f32 - 1., self.size[1] as f32 - 1.);
        let low = q[0].min(q[1]).min(q[2]).floor().max(Vec2::ZERO);
        let high = q[0].max(q[1]).max(q[2]).ceil().min(last);
        for y in low.y as i32..=high.y as i32 {
            for x in low.x as i32..=high.x as i32 {
                let at = Vec2::new(x as f32 + 0.5, y as f32 + 0.5);
                let w = Vec3::new(
                    (q[1] - at).perp_dot(q[2] - at),
                    (q[2] - at).perp_dot(q[0] - at),
                    (q[0] - at).perp_dot(q[1] - at),
                ) / area;
                if w.min_element() < 0. {
                    continue;
                }
                let depth = blend(p, w).z;
                let i = y as usize * self.size[0] + x as usize;
                if depth > self.depth[i]
                    && let Some((color, normal)) = texel(w)
                {
                    self.depth[i] = depth;
                    self.color[i] = color;
                    self.normal[i] = normal.normalize_or(Vec3::Z);
                }
            }
        }
    }
}

impl Shot {
    fn new(film: &Film, high: Vec2, uv: [Vec2; 2]) -> Self {
        let mut area = 0.;
        let mut slices = [[f32::MAX, f32::MIN]; SLICES];
        for (i, _) in film.depth.iter().enumerate().filter(|d| *d.1 > f32::MIN) {
            let (x, y) = (i % film.size[0], i / film.size[0]);
            area += film.pixel.x * film.pixel.y;
            let edge = &mut slices[y * SLICES / film.size[1]];
            edge[0] = edge[0].min(film.low.x + x as f32 * film.pixel.x);
            edge[1] = edge[1].max(film.low.x + (x + 1) as f32 * film.pixel.x);
        }
        Self {
            low: film.low,
            high,
            uv,
            area,
            slices,
        }
    }

    /// Tira de `steps` pedaços que cobre o que há na foto e quase nada além:
    /// recorte vazio custa o mesmo que folha.
    fn strip(&self, steps: usize) -> Vec<[Vec2; 2]> {
        let ring = |i: usize| {
            let from = i.saturating_sub(1) * SLICES / steps;
            let to = ((i + 1) * SLICES).div_ceil(steps).min(SLICES);
            let edge = self.slices[from..to].iter();
            let edge = edge.fold([f32::MAX, f32::MIN], |a, b| {
                [a[0].min(b[0]), a[1].max(b[1])]
            });
            let y = self.low.y + (self.high.y - self.low.y) * i as f32 / steps as f32;
            edge.map(|x| Vec2::new(x.clamp(self.low.x, self.high.x), y))
        };
        (0..=steps).map(ring).collect()
    }

    fn texture(&self, p: Vec2) -> Vec2 {
        let t = (p - self.low) / (self.high - self.low);
        Vec2::new(
            self.uv[0].x + (self.uv[1].x - self.uv[0].x) * t.x,
            self.uv[1].y + (self.uv[0].y - self.uv[1].y) * t.y,
        )
    }
}

fn blend(v: [Vec3; 3], w: Vec3) -> Vec3 {
    v[0] * w.x + v[1] * w.y + v[2] * w.z
}

impl Atlas {
    fn new() -> Self {
        Self {
            shelves: Vec::new(),
            color: vec![[0.; 4]; SIDE * SIDE],
            normal: vec![Vec3::Z; SIDE * SIDE],
        }
    }

    fn place(&mut self, [width, height]: [usize; 2]) -> Result<[usize; 2], ConvertError> {
        let fits =
            |s: &&mut [usize; 3]| s[1] >= height && s[1] <= height * 2 && s[2] + width <= SIDE;
        if let Some([y, _, x]) = self.shelves.iter_mut().find(fits) {
            *x += width;
            return Ok([*x - width, *y]);
        }
        let y = self.shelves.last().map_or(0, |s| s[0] + s[1]);
        if y + height > SIDE || width > SIDE {
            let shelves = self.shelves.len();
            return Err(ConvertError::new(format!(
                "foto de {width} x {height} não cabe no atlas, já com {shelves} prateleiras; \
                 reduza grain, shots ou tile"
            )));
        }
        self.shelves.push([y, height, width]);
        Ok([0, y])
    }

    /// Reduz o filme e o guarda no atlas. Devolve os cantos em textura.
    fn keep(&mut self, film: &Film) -> Result<[Vec2; 2], ConvertError> {
        let tile = film.size.map(|side| side / FINE);
        let [left, top] = self.place(tile)?;
        // Uma folga na borda impede que o vizinho vaze nos níveis menores.
        const EDGE: usize = 2;
        for y in EDGE..tile[1] - EDGE {
            for x in EDGE..tile[0] - EDGE {
                let (mut color, mut normal, mut count) = (Vec3::ZERO, Vec3::ZERO, 0.);
                for k in 0..FINE * FINE {
                    // A imagem começa em cima; o plano, embaixo.
                    let line = film.size[1] - 1 - (y * FINE + k / FINE);
                    let i = line * film.size[0] + x * FINE + k % FINE;
                    if film.depth[i] > f32::MIN {
                        color += film.color[i];
                        normal += film.normal[i];
                        count += 1.;
                    }
                }
                if count > 0. {
                    let i = (top + y) * SIDE + left + x;
                    let color = color / count;
                    self.color[i] = [color.x, color.y, color.z, count / (FINE * FINE) as f32];
                    self.normal[i] = normal.normalize_or(Vec3::Z);
                }
            }
        }
        let corner = Vec2::new(left as f32, top as f32);
        let size = Vec2::new(tile[0] as f32, tile[1] as f32);
        Ok([corner, corner + size].map(|v| v / SIDE as f32))
    }

    /// Cor e normal, com a cor das folhas estendida ao vazio para a borda do
    /// recorte não escurecer quando a placa filtra.
    fn finish(mut self) -> (Image, Image) {
        let used = self.shelves.last().map_or(4, |s| s[0] + s[1]);
        // Nada usa a parte de baixo: a imagem para na potência de dois seguinte.
        let lines = used.next_power_of_two();
        self.color.truncate(lines * SIDE);
        self.normal.truncate(lines * SIDE);
        let mut filled: Vec<bool> = self.color.iter().map(|c| c[3] > 0.).collect();
        for _ in 0..12 {
            let before = filled.clone();
            for i in 0..filled.len() {
                if before[i] {
                    continue;
                }
                let (x, y) = (i % SIDE, i / SIDE);
                let near = [
                    (x > 0).then(|| i - 1),
                    (x + 1 < SIDE).then(|| i + 1),
                    (y > 0).then(|| i - SIDE),
                    (y + 1 < lines).then(|| i + SIDE),
                ];
                let near: Vec<usize> = near.into_iter().flatten().filter(|&j| before[j]).collect();
                if near.is_empty() {
                    continue;
                }
                let share = 1. / near.len() as f32;
                for c in 0..3 {
                    self.color[i][c] = near.iter().map(|&j| self.color[j][c]).sum::<f32>() * share;
                }
                self.normal[i] = near.iter().map(|&j| self.normal[j]).sum::<Vec3>() * share;
                filled[i] = true;
            }
        }
        // O que sobrou recebe a média, que é o que os níveis pequenos vão ler.
        let (sum, count) = self
            .color
            .iter()
            .zip(&filled)
            .filter(|p| *p.1)
            .fold((Vec3::ZERO, 0.), |(sum, count), (c, _)| {
                (sum + Vec3::new(c[0], c[1], c[2]), count + 1.)
            });
        let mean = sum / f32::max(count, 1.);
        let byte = |v: f32| (v.clamp(0., 1.) * 255.).round() as u8;
        let color = self.color.iter().zip(&filled).map(|(c, full)| {
            let rgb = if *full {
                [c[0], c[1], c[2]]
            } else {
                mean.into()
            };
            let [r, g, b] = rgb.map(|v| byte(super::image::srgb(v)));
            [r, g, b, byte(c[3])]
        });
        let normal = self.normal.iter().map(|n| {
            let [x, y, z] = (n.normalize_or(Vec3::Z) * 0.5 + 0.5).to_array().map(byte);
            [x, y, z, 255]
        });
        let image = |name: &str, pixels| Image {
            name: name.into(),
            width: SIDE,
            height: lines,
            pixels,
        };
        (
            image("folhagem", color.collect()),
            // A direção da folha pede menos resolução que o contorno dela.
            image("folhagem (relevo)", normal.collect()).resized(SIDE / 2, lines / 2, false),
        )
    }
}

/// Separa as folhas pelo que se toca. Vértices no mesmo lugar são o mesmo.
fn leaves(draft: &Draft, triangles: &[[u32; 3]]) -> Vec<Leaf> {
    let mut welded: HashMap<[u32; 3], u32> = HashMap::new();
    let same: Vec<u32> = (0..)
        .zip(&draft.positions)
        .map(|(i, p)| *welded.entry(p.to_array().map(f32::to_bits)).or_insert(i))
        .collect();
    let mut parent: Vec<u32> = (0..draft.positions.len() as u32).collect();
    fn root(parent: &mut [u32], mut i: u32) -> u32 {
        while parent[i as usize] != i {
            parent[i as usize] = parent[parent[i as usize] as usize];
            i = parent[i as usize];
        }
        i
    }
    for t in triangles {
        let a = root(&mut parent, same[t[0] as usize]);
        for &i in &t[1..] {
            let b = root(&mut parent, same[i as usize]);
            parent[b as usize] = a;
        }
    }
    let mut order: HashMap<u32, usize> = HashMap::new();
    let mut out: Vec<Leaf> = Vec::new();
    for t in triangles {
        let at = root(&mut parent, same[t[0] as usize]);
        let slot = *order.entry(at).or_insert_with(|| {
            out.push(Leaf {
                triangles: Vec::new(),
                center: Vec3::ZERO,
                area: 0.,
            });
            out.len() - 1
        });
        let [a, b, c] = t.map(|i| draft.positions[i as usize]);
        let area = (b - a).cross(c - a).length() * 0.5;
        let leaf = &mut out[slot];
        leaf.triangles.push(*t);
        leaf.center += (a + b + c) / 3. * area;
        leaf.area += area;
    }
    out.retain(|leaf| leaf.area > 0.);
    for leaf in &mut out {
        leaf.center /= leaf.area;
    }
    out
}

/// Reparte as folhas em `count` grupos de área parecida, sempre cortando o maior
/// ao meio pelo lado mais comprido.
fn groups(leaves: &[Leaf], all: &[u32], count: usize) -> Vec<Vec<u32>> {
    let area = |set: &[u32]| set.iter().map(|&i| leaves[i as usize].area).sum::<f32>();
    let mut sets = vec![(area(all), all.to_vec())];
    let mut done = Vec::new();
    while sets.len() + done.len() < count {
        let Some(largest) = (0..sets.len()).max_by(|&a, &b| sets[a].0.total_cmp(&sets[b].0)) else {
            break;
        };
        let (whole, mut set) = sets.swap_remove(largest);
        if set.len() < 2 {
            done.push(set);
            continue;
        }
        let at = |i: u32| leaves[i as usize].center;
        let low = set.iter().fold(Vec3::MAX, |v, &i| v.min(at(i)));
        let high = set.iter().fold(Vec3::MIN, |v, &i| v.max(at(i)));
        let axis = (high - low).max_position();
        set.sort_by(|&a, &b| at(a)[axis].total_cmp(&at(b)[axis]).then(a.cmp(&b)));
        let (mut sum, mut cut) = (0., 0);
        while sum < whole * 0.5 && cut + 1 < set.len() {
            sum += leaves[set[cut] as usize].area;
            cut += 1;
        }
        let rest = set.split_off(cut.max(1));
        sets.push((area(&set), set));
        sets.push((area(&rest), rest));
    }
    done.extend(sets.into_iter().map(|s| s.1));
    done
}

/// Eixos principais de uma nuvem de pontos, do mais curto ao mais longo.
fn axes(points: &[(Vec3, f32)], center: Vec3) -> ([f32; 3], [Vec3; 3]) {
    let mut m = [[0_f32; 3]; 3];
    for (p, w) in points {
        let d = (*p - center).to_array();
        for i in 0..3 {
            for j in 0..3 {
                m[i][j] += d[i] * d[j] * w;
            }
        }
    }
    let mut v = [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]];
    // Jacobi: poucas voltas zeram o que está fora da diagonal.
    for _ in 0..12 {
        for (p, q) in [(0, 1), (0, 2), (1, 2)] {
            if m[p][q].abs() < 1e-20 {
                continue;
            }
            let theta = 0.5 * (2. * m[p][q]).atan2(m[q][q] - m[p][p]);
            let (s, c) = theta.sin_cos();
            for row in &mut m {
                let (a, b) = (row[p], row[q]);
                (row[p], row[q]) = (c * a - s * b, s * a + c * b);
            }
            let (a, b) = (m[p], m[q]);
            m[p] = std::array::from_fn(|k| c * a[k] - s * b[k]);
            m[q] = std::array::from_fn(|k| s * a[k] + c * b[k]);
            for row in &mut v {
                let (a, b) = (row[p], row[q]);
                (row[p], row[q]) = (c * a - s * b, s * a + c * b);
            }
        }
    }
    let mut order = [0, 1, 2];
    order.sort_by(|&a, &b| m[a][a].total_cmp(&m[b][b]));
    (
        order.map(|i| m[i][i]),
        order.map(|i| Vec3::new(v[0][i], v[1][i], v[2][i])),
    )
}

/// Copa como elipsoide: de onde saem a normal e a sombra de cada cartão.
struct Crown {
    center: Vec3,
    size: Vec3,
}

impl Crown {
    /// Planta sem tronco nasce do chão: as folhas de baixo também olham para cima.
    fn new(leaves: &[Leaf], low: bool) -> Self {
        let total: f32 = leaves.iter().map(|l| l.area).sum();
        let center = leaves.iter().map(|l| l.center * l.area).sum::<Vec3>() / total;
        let spread = leaves.iter().map(|l| (l.center - center).powf(2.) * l.area);
        // Elipsoide cheio tem desvio de raio/√5.
        let size = (spread.sum::<Vec3>() / total * 5.).powf(0.5);
        let size = if low {
            size * Vec3::new(1., 2., 1.)
        } else {
            size
        };
        let center = if low { center.with_y(0.) } else { center };
        Self {
            center,
            size: size.max(Vec3::splat(0.01)),
        }
    }
    fn outward(&self, p: Vec3) -> Vec3 {
        ((p - self.center) / (self.size * self.size)).normalize_or(Vec3::Y)
    }
    /// Parte do céu que chega ali, de dentro da copa até a borda.
    fn open(&self, p: Vec3) -> f32 {
        let d = (p - self.center) / self.size;
        let t = ((d.length() - 0.25) / 0.8).clamp(0., 1.);
        (0.3 + 0.7 * t * t * (3. - 2. * t)) * (0.86 + 0.14 * d.y.clamp(-1., 1.))
    }
}

struct Plant<'a> {
    draft: &'a Draft,
    normals: Vec<Vec3>,
    foliage: Vec<Leaf>,
    /// Folhas, sem as hastes, e as hastes da maior para a menor.
    loose: Vec<u32>,
    stems: Vec<Stem>,
    skins: Vec<Skin<'a>>,
    /// Relevo de origem de cada material.
    reliefs: Vec<Option<&'a Image>>,
    /// Material de cada folha.
    of: Vec<usize>,
    wood: Vec<(usize, Vec<[u32; 3]>)>,
    crown: Crown,
    /// Cota mais baixa da planta de origem.
    floor: f32,
}

impl<'a> Plant<'a> {
    fn new(
        draft: &'a Draft,
        materials: &[Finish],
        images: &'a [Image],
        plan: &Plan,
    ) -> Result<Self, ConvertError> {
        let named = |i: usize, words: &[String]| {
            let name = &materials[i].material.name;
            words.iter().any(|word| name.contains(word.as_str()))
        };
        let all: Vec<u32> = draft.parts.iter().flat_map(|p| &p.1).copied().collect();
        let normals = if draft.normals.is_empty() {
            let smooth = cook::smooth_normals(&draft.positions, &all);
            smooth.into_iter().map(Vec3::from).collect()
        } else {
            draft.normals.clone()
        };
        let (mut foliage, mut of, mut wood) = (Vec::new(), Vec::new(), Vec::new());
        for (material, indices) in &draft.parts {
            let triangles = indices.as_chunks::<3>().0;
            if named(*material, &plan.drop) {
                continue;
            }
            if named(*material, &plan.leaves) {
                foliage.extend(leaves(draft, triangles));
                of.resize(foliage.len(), *material);
            } else {
                wood.push((*material, triangles.to_vec()));
            }
        }
        if foliage.is_empty() {
            return Err(ConvertError::new(format!(
                "{}: planta sem folha",
                draft.name
            )));
        }
        let mut sizes: Vec<(f32, f32, f32)> = Vec::with_capacity(foliage.len());
        for leaf in &foliage {
            let corners = leaf.triangles.iter().flatten();
            let points: Vec<_> = corners
                .map(|&i| (draft.positions[i as usize], 1.))
                .collect();
            let [thin, wide, long] = axes(&points, leaf.center).0.map(|v| v.max(1e-12).sqrt());
            let length = long * (12. / points.len() as f32).sqrt();
            sizes.push((length, long / wide, thin / wide));
        }
        let mut lengths: Vec<f32> = sizes.iter().map(|s| s.0).collect();
        lengths.sort_by(f32::total_cmp);
        let usual = lengths[lengths.len() / 2];
        let (mut loose, mut stems) = (Vec::new(), Vec::new());
        for (i, (length, slim, round)) in (0..).zip(sizes) {
            if length > usual * 2.5 && slim > 6. {
                stems.push(Stem {
                    leaf: i,
                    round: round > 0.35,
                });
            } else {
                loose.push(i);
            }
        }
        let area = |stem: &Stem| foliage[stem.leaf as usize].area;
        stems.sort_by(|a, b| area(b).total_cmp(&area(a)));
        let skins = materials
            .iter()
            .enumerate()
            .map(|(i, finish)| Skin {
                image: finish.albedo.map(|i| &images[i]),
                key: if named(i, &plan.leaves) { plan.key } else { 0. },
                tone: Vec3::from_slice(&finish.material.color)
                    * if named(i, &plan.leaves) {
                        plan.tone
                    } else {
                        Vec3::ONE
                    },
            })
            .collect();
        let reliefs = materials.iter().map(|f| f.normal.map(|i| &images[i]));
        Ok(Self {
            crown: Crown::new(&foliage, wood.is_empty()),
            floor: draft.positions.iter().fold(f32::MAX, |y, p| y.min(p.y)),
            reliefs: reliefs.collect(),
            draft,
            normals,
            foliage,
            loose,
            stems,
            skins,
            of,
            wood,
        })
    }

    fn cluster(&self, set: Vec<u32>, wood: &[Vec3]) -> Cluster {
        let leaf = |i: &u32| &self.foliage[*i as usize];
        let area: f32 = set.iter().map(|i| leaf(i).area).sum();
        let center = set
            .iter()
            .map(|i| leaf(i).center * leaf(i).area)
            .sum::<Vec3>()
            / area;
        let points: Vec<(Vec3, f32)> = set
            .iter()
            .flat_map(|i| leaf(i).triangles.iter().flatten())
            .map(|&i| (self.draft.positions[i as usize], 1.))
            .collect();
        let (spread, [thin, ..]) = axes(&points, center);
        // O ramo cresce da madeira mais próxima para as folhas.
        let root = wood.iter().min_by(|a, b| {
            a.distance_squared(center)
                .total_cmp(&b.distance_squared(center))
        });
        let away = root.map_or(Vec3::ZERO, |root| center - *root);
        let grow =
            (away.normalize_or_zero() + self.crown.outward(center) * 0.35).normalize_or(Vec3::Y);
        let front = if thin.dot(self.crown.outward(center) + Vec3::Y * 0.3) < 0. {
            -thin
        } else {
            thin
        };
        // Moita se fotografa em pé: deitado, o cartão de capim vira tapete.
        let flat = Vec3::new(1., 0., 1.);
        let lying = thin.y.abs() > 0.8 && spread[0] < spread[1] * 0.02;
        let (front, grow) = if self.wood.is_empty() && !lying {
            let side = (self.crown.outward(center) * flat + front * flat * 0.5)
                .try_normalize()
                .unwrap_or(Vec3::Z);
            (side, Vec3::Y)
        } else {
            (front, grow)
        };
        let up = grow - front * grow.dot(front);
        let up = up
            .try_normalize()
            .unwrap_or_else(|| front.any_orthonormal_vector());
        let basis = Mat3::from_cols(up.cross(front), up, front);
        let flat = basis.transpose();
        let seen = |p: &(Vec3, f32)| (flat * (p.0 - center)).truncate();
        let low = points.iter().map(seen).fold(Vec2::MAX, Vec2::min);
        let high = points.iter().map(seen).fold(Vec2::MIN, Vec2::max);
        Cluster {
            side: (high - low).max_element(),
            leaves: set,
            center,
            area,
            basis,
            awkward: (spread[0] / spread[1].max(1e-12)).sqrt()
                - (spread[1] / spread[2].max(1e-12)).sqrt(),
        }
    }

    fn clusters(&self, count: usize) -> Vec<Cluster> {
        // Um vértice em cada poucos já acha o ramo mais próximo.
        let wood: Vec<Vec3> = self
            .wood
            .iter()
            .flat_map(|w| w.1.iter().step_by(7))
            .map(|t| self.draft.positions[t[0] as usize])
            .collect();
        let sets = groups(&self.foliage, &self.loose, count);
        sets.into_iter()
            .map(|set| self.cluster(set, &wood))
            .collect()
    }

    /// Fotografa `count` grupos, espalhados entre os que rendem melhor foto.
    fn shoot(
        &self,
        clusters: &[Cluster],
        count: usize,
        tile: usize,
        atlas: &mut Atlas,
    ) -> Result<Vec<Shot>, ConvertError> {
        let mut order: Vec<usize> = (0..clusters.len()).collect();
        order.sort_by(|&a, &b| {
            clusters[a]
                .awkward
                .total_cmp(&clusters[b].awkward)
                .then(a.cmp(&b))
        });
        order.truncate((clusters.len() / 3).max(count));
        let picks =
            (0..count.min(order.len())).map(|i| order[i * order.len() / count.min(order.len())]);
        picks
            .map(|i| self.portrait(&clusters[i], tile, atlas))
            .collect()
    }

    fn portrait(
        &self,
        cluster: &Cluster,
        tile: usize,
        atlas: &mut Atlas,
    ) -> Result<Shot, ConvertError> {
        // Folha desgarrada do ramo deixaria um vão na foto e pairaria no cartão.
        let far = |leaf: &u32| {
            let center = self.foliage[*leaf as usize].center;
            center.distance_squared(cluster.center)
        };
        let usual = cluster.leaves.iter().map(far).sum::<f32>() / cluster.leaves.len() as f32;
        let near: Vec<u32> = cluster
            .leaves
            .iter()
            .copied()
            .filter(|leaf| far(leaf) <= usual * 3.)
            .collect();
        let flat = cluster.basis.transpose();
        let (mut low, mut high) = (Vec2::MAX, Vec2::MIN);
        for &leaf in &near {
            for &i in self.foliage[leaf as usize].triangles.iter().flatten() {
                let p = (flat * (self.draft.positions[i as usize] - cluster.center)).truncate();
                (low, high) = (low.min(p), high.max(p));
            }
        }
        let mut film = Film::new([tile; 2], low, high);
        for &leaf in &near {
            let skin = &self.skins[self.of[leaf as usize]];
            let triangles = &self.foliage[leaf as usize].triangles;
            film.draw(
                self.draft,
                &self.normals,
                triangles,
                skin,
                cluster.center,
                cluster.basis,
            );
        }
        let uv = atlas.keep(&film)?;
        Ok(Shot::new(&film, high, uv))
    }

    /// Junta as folhas que usam a mesma região da textura e fotografa uma de cada.
    /// Variantes da mesma planta aproveitam as fotos que já existem.
    fn sprigs(
        &self,
        grain: f32,
        sprigs: &mut Vec<Sprig>,
        atlas: &mut Atlas,
    ) -> Result<Vec<usize>, ConvertError> {
        let mut films = Vec::new();
        let before = sprigs.len();
        let mut kinds = Vec::with_capacity(self.foliage.len());
        for (leaf, &material) in self.foliage.iter().zip(&self.of) {
            let uvs = || {
                leaf.triangles
                    .iter()
                    .flatten()
                    .map(|&i| self.draft.uvs[i as usize])
            };
            let low = uvs().fold(Vec2::MAX, Vec2::min);
            let high = uvs().fold(Vec2::MIN, Vec2::max);
            let region = [low - low.floor(), high - low.floor()];
            let known = sprigs.iter().position(|s| {
                let apart = |i: usize| (s.region[i] - region[i]).abs().max_element();
                s.material == material && apart(0).max(apart(1)) < 0.006
            });
            if let Some(known) = known {
                kinds.push(known);
                continue;
            }
            kinds.push(sprigs.len());
            // O retângulo mais justo, girando a região de dez em dez graus.
            let middle = (low + high) * 0.5;
            let fit = |turn: i32| {
                let along = Vec2::from_angle(turn as f32 * PI / 18.);
                let across = Vec2::new(along.y, -along.x);
                let flat =
                    |uv: Vec2| Vec2::new((uv - middle).dot(across), (uv - middle).dot(along));
                let low = uvs().map(flat).fold(Vec2::MAX, Vec2::min);
                let high = uvs().map(flat).fold(Vec2::MIN, Vec2::max);
                (across, along, low, high)
            };
            let fits = (0..18).map(fit).filter(|f| f.3.y - f.2.y >= f.3.x - f.2.x);
            let size = |f: &(Vec2, Vec2, Vec2, Vec2)| (f.3 - f.2).element_product();
            let best = fits.min_by(|a, b| size(a).total_cmp(&size(b)));
            let (across, along, low, high) = best.unwrap_or_else(|| fit(0));
            let skin = &self.skins[material];
            let side = skin.image.map_or(1024, |i| i.width) as f32 * grain;
            let tile = ((high - low) * side)
                .ceil()
                .clamp(Vec2::splat(16.), Vec2::splat(1024.));
            let mut film = Film::new([tile.x as usize, tile.y as usize], low, high);
            for t in &leaf.triangles {
                let uv = t.map(|i| self.draft.uvs[i as usize]);
                let flat =
                    uv.map(|uv| Vec3::new((uv - middle).dot(across), (uv - middle).dot(along), 0.));
                film.triangle(flat, |w| {
                    let at = blend(uv.map(|uv| uv.extend(0.)), w).truncate();
                    let bump = self.reliefs[material].map_or(Vec3::Z, |relief| {
                        let [x, y, z, _] = texel(relief, at).map(|c| f32::from(c) / 127.5 - 1.);
                        // O relevo conta o Y para cima; a textura, para baixo.
                        let lean = Vec2::new(x, -y);
                        Vec3::new(lean.dot(across), lean.dot(along), z)
                    });
                    Some((skin.at(at)?, bump))
                });
            }
            sprigs.push(Sprig {
                material,
                region,
                middle: middle - low_corner(uvs()),
                across,
                along,
                shot: Shot::new(&film, high, [Vec2::ZERO; 2]),
            });
            films.push(film);
        }
        // As fotos mais altas primeiro: cada prateleira fica bem ocupada.
        let mut order: Vec<usize> = (0..films.len()).collect();
        order.sort_by_key(|&i| std::cmp::Reverse(films[i].size[1]));
        for i in order {
            sprigs[before + i].shot.uv = atlas.keep(&films[i])?;
        }
        Ok(kinds)
    }

    /// Cantos de uma folha no plano da foto dela e no espaço.
    fn corners(&self, leaf: &Leaf, sprig: &Sprig) -> Vec<(Vec2, Vec3)> {
        let all = || leaf.triangles.iter().flatten().map(|&i| i as usize);
        let base = low_corner(all().map(|i| self.draft.uvs[i]));
        let at = |i: usize| {
            let uv = self.draft.uvs[i] - base - sprig.middle;
            let uv = Vec2::new(uv.dot(sprig.across), uv.dot(sprig.along));
            (uv, self.draft.positions[i])
        };
        all().map(at).collect()
    }

    /// Cada folha como uma tira que segue a curva da original. Quando nem todas
    /// cabem, saem inteiras, e as que ficam crescem até `most` para cobrir o vão.
    fn blades(&self, sprigs: &[Sprig], kinds: &[usize], budget: usize, most: f32, out: &mut Draft) {
        // Pedaços conforme o tamanho, até gastar o que há.
        let steps = |k: f32, area: f32| ((area.sqrt() * k).round() as usize).clamp(1, 8);
        let area = |i: &u32| self.foliage[*i as usize].area;
        let cost = |k: f32| {
            self.loose
                .iter()
                .map(|i| steps(k, area(i)) * 2)
                .sum::<usize>()
        };
        let (mut low, mut high) = (0., 1000.);
        for _ in 0..24 {
            let k = (low + high) * 0.5;
            *(if cost(k) > budget {
                &mut high
            } else {
                &mut low
            }) = k;
        }
        let keep = (budget as f32 / cost(low) as f32).min(1.);
        let grow = keep.powf(-0.5).min(most);
        for &i in &self.loose {
            let i = i as usize;
            if chance(i * 5) >= keep {
                continue;
            }
            let leaf = &self.foliage[i];
            let steps = steps(low, leaf.area);
            self.blade(leaf, &sprigs[kinds[i]], steps, grow, i, out);
        }
    }

    fn blade(
        &self,
        leaf: &Leaf,
        sprig: &Sprig,
        steps: usize,
        grow: f32,
        seed: usize,
        out: &mut Draft,
    ) {
        let corners = self.corners(leaf, sprig);
        let Some(sheet) = Sheet::fit(&corners) else {
            return;
        };
        let rows = sprig.shot.strip(steps);
        // A face que olha para fora da copa é a de cima.
        let outward = self.crown.outward(leaf.center) + Vec3::Y * 0.4;
        let face = sheet.slope[0].cross(sheet.slope[1]).normalize_or(Vec3::Y);
        let turned = face.dot(outward) < 0.;
        let face = if turned { -face } else { face };
        let reach = (sprig.shot.high.y - sprig.shot.low.y) / rows.len() as f32;
        let hue = 0.86 + 0.28 * chance(seed * 5 + 1);
        let first = out.positions.len() as u32;
        for p in rows.iter().flatten() {
            let q = leaf.center + (sheet.at(*p, reach, &corners) - leaf.center) * grow;
            out.positions.push(q);
            out.normals
                .push((face * 0.55 + self.crown.outward(q) * 0.45).normalize_or(face));
            out.uvs.push(sprig.shot.texture(*p));
            out.colors.push(self.paint(hue, q));
        }
        ribbon(first, rows.len(), turned, out);
    }

    /// Hastes no lugar e no tamanho delas, da maior para a menor, até o que cabe
    /// em `budget`. A chata é uma tira; a roliça, a malha dela reduzida. Devolve
    /// o que gastou.
    fn stalks(
        &self,
        sprigs: &[Sprig],
        kinds: &[usize],
        steps: usize,
        budget: usize,
        out: &mut Draft,
    ) -> usize {
        let area = |stem: &Stem| self.foliage[stem.leaf as usize].area;
        let round: f32 = self.stems.iter().filter(|s| s.round).map(area).sum();
        let mut spent = 0;
        for stem in &self.stems {
            let i = stem.leaf as usize;
            let (leaf, sprig) = (&self.foliage[i], &sprigs[kinds[i]]);
            if !stem.round {
                if spent + steps * 2 > budget {
                    break;
                }
                spent += steps * 2;
                self.blade(leaf, sprig, steps, 1., i, out);
                continue;
            }
            let goal = (budget as f32 * area(stem) / round) as usize;
            // Com menos que isso o tubo se achata numa lâmina.
            if goal < 6 || spent + goal > budget {
                continue;
            }
            let mut place: HashMap<[u32; 5], u32> = HashMap::new();
            let (mut spots, mut normals, mut uvs) = (Vec::new(), Vec::new(), Vec::new());
            let sources = leaf.triangles.iter().flatten();
            let corners: Vec<u32> = self
                .corners(leaf, sprig)
                .into_iter()
                .zip(sources)
                .map(|((uv, p), &source)| {
                    let key = [p.x, p.y, p.z, uv.x, uv.y].map(f32::to_bits);
                    *place.entry(key).or_insert_with(|| {
                        spots.push(<[f32; 3]>::from(p));
                        normals.push(<[f32; 3]>::from(self.normals[source as usize]));
                        uvs.push(<[f32; 2]>::from(sprig.shot.texture(uv)));
                        spots.len() as u32 - 1
                    })
                })
                .collect();
            let kept = simplify::reduce(&corners, &spots, &normals, &uvs, goal * 3);
            if kept.len() > goal * 6 {
                continue;
            }
            spent += kept.len() / 3;
            let mut used: HashMap<u32, u32> = HashMap::new();
            for i in kept {
                let index = *used.entry(i).or_insert_with(|| {
                    let i = i as usize;
                    let p = Vec3::from(spots[i]);
                    out.positions.push(p);
                    out.normals.push(normals[i].into());
                    out.uvs.push(uvs[i].into());
                    out.colors.push(self.paint(1., p));
                    out.positions.len() as u32 - 1
                });
                out.parts
                    .last_mut()
                    .expect("parte da folhagem")
                    .1
                    .push(index);
            }
        }
        spent
    }

    /// Touceira inteira vista de `count` lados.
    fn tufts(
        &self,
        count: usize,
        tile: usize,
        atlas: &mut Atlas,
    ) -> Result<Vec<Shot>, ConvertError> {
        let set: Vec<u32> = (0..self.foliage.len() as u32).collect();
        let mut cluster = self.cluster(set, &[]);
        cluster.center.x = 0.;
        cluster.center.z = 0.;
        (0..count)
            .map(|i| {
                cluster.basis = Mat3::from_rotation_y(i as f32 * PI / count as f32);
                self.portrait(&cluster, tile, atlas)
            })
            .collect()
    }

    /// Retalho de gramado: touceiras de pé, sem grade, mais altas em manchas. Com
    /// menos delas cada uma alarga, para o chão continuar coberto.
    fn sward(&self, shots: &[Shot], count: usize, most: usize, radius: f32, out: &mut Draft) {
        let wide = (most as f32 / count as f32).powf(0.3);
        let steps = if count == most { 2 } else { 1 };
        for i in 0..count {
            let seed = i * 7;
            let shot = &shots[i % shots.len()];
            let at = Vec2::from_angle(i as f32 * 2.399_963)
                * ((i as f32 + 0.3 + 0.7 * chance(seed)) / count as f32).sqrt()
                * radius;
            let turn = chance(seed + 1) * 2. * PI;
            let across = Vec3::new(turn.cos(), 0., turn.sin());
            let lean = Vec3::new(chance(seed + 2) - 0.5, 0., chance(seed + 3) - 0.5) * 0.7;
            let patch = (at.x * 3.1 + 1.).sin() * (at.y * 2.7).cos();
            let tall = 0.75 + 0.2 * patch + 0.4 * chance(seed + 4);
            let hue = 0.88 + 0.24 * chance(seed + 5);
            let first = out.positions.len() as u32;
            let rows = shot.strip(steps);
            for p in rows.iter().flatten() {
                let up = (p.y - shot.low.y) * tall;
                let q = Vec3::new(at.x, up - 0.015, at.y)
                    + across * p.x * wide
                    + lean * up * (up / (shot.high.y - shot.low.y));
                out.positions.push(q);
                out.normals.push(Vec3::Y);
                out.uvs.push(shot.texture(*p));
                out.colors.push(self.paint(hue, q));
            }
            ribbon(first, rows.len(), false, out);
        }
    }

    fn paint(&self, hue: f32, p: Vec3) -> [u8; 4] {
        let [r, g, b] = [hue * 1.03, hue, hue * 0.9].map(|c| (c * 222.) as u8);
        [r, g, b, (self.crown.open(p) * 255.) as u8]
    }

    /// Cartões curvados, com a área de folha do grupo que substituem.
    fn cards(&self, clusters: &[Cluster], shots: &[Shot], out: &mut Draft) {
        for (i, cluster) in clusters.iter().enumerate() {
            let shot = &shots[(chance(i * 3 + 1) * shots.len() as f32) as usize % shots.len()];
            // Num pé baixo o cartão esticado passaria do chão e da altura da planta.
            let most = if self.wood.is_empty() { 1.25 } else { 2. };
            // Nem passar muito do ramo que ele substitui: a sobra apareceria solta.
            let most = f32::min(
                most,
                1.2 * cluster.side / (shot.high - shot.low).max_element(),
            );
            let size = (cluster.area / shot.area).sqrt().clamp(0.4, most.max(0.4));
            let mirror = chance(i * 3 + 2) < 0.5;
            let hue = 0.86 + 0.28 * chance(i * 3 + 3);
            let first = out.positions.len() as u32;
            let tall = shot.high.y - shot.low.y;
            let rows = shot.strip(CARD);
            for (row, side) in rows.iter().enumerate() {
                let t = row as f32 / CARD as f32;
                for p in side {
                    let x = if mirror { -p.x } else { p.x };
                    let local = Vec3::new(x, p.y, t * (1. - t) * tall * 0.5);
                    let mut q = cluster.center + cluster.basis * local * size;
                    q.y = q.y.max(self.floor);
                    let normal = self.crown.outward(q) * 0.72 + cluster.basis.z_axis * 0.28;
                    out.positions.push(q);
                    out.normals.push(normal.normalize_or(Vec3::Y));
                    out.uvs.push(shot.texture(*p));
                    out.colors.push(self.paint(hue, q));
                }
            }
            ribbon(first, rows.len(), mirror, out);
        }
    }

    /// Madeira reduzida. As partes dividem o alvo pela área.
    fn timber(&self, target: usize, out: &mut Draft) {
        // Galho que receberia poucos triângulos vira um fio torto: antes disso
        // ele sai, do menor para o maior.
        const FEWEST: usize = 24;
        let mut limbs: Vec<(usize, Leaf)> = Vec::new();
        for (material, triangles) in &self.wood {
            let split = leaves(self.draft, triangles);
            limbs.extend(split.into_iter().map(|limb| (*material, limb)));
        }
        limbs.sort_by(|a, b| b.1.area.total_cmp(&a.1.area));
        limbs.truncate((target / FEWEST).max(1));
        let total: f32 = limbs.iter().map(|l| l.1.area).sum();
        let mut wood: Vec<(usize, Vec<[u32; 3]>, f32)> = Vec::new();
        for (material, limb) in limbs {
            match wood.iter_mut().find(|w| w.0 == material) {
                Some(part) => {
                    part.1.extend(limb.triangles);
                    part.2 += limb.area;
                }
                None => wood.push((material, limb.triangles, limb.area)),
            }
        }
        for (material, triangles, area) in &wood {
            let goal = (target as f32 * area / total) as usize * 3;
            // Vértice repetido trava a redução na costura. Se unir os iguais não
            // basta, a costura da textura também cede: de longe não se vê.
            let mut old: Vec<usize> = Vec::new();
            let mut kept: Vec<u32> = Vec::new();
            for seams in [true, false] {
                let mut map: HashMap<[u32; 5], u32> = HashMap::new();
                old.clear();
                let weld = |&i: &u32| {
                    let i = i as usize;
                    let p = self.draft.positions[i];
                    let uv = if seams { self.draft.uvs[i] } else { Vec2::ZERO };
                    let key = [p.x, p.y, p.z, uv.x, uv.y].map(f32::to_bits);
                    *map.entry(key).or_insert_with(|| {
                        old.push(i);
                        old.len() as u32 - 1
                    })
                };
                let corners: Vec<u32> = triangles.iter().flatten().map(weld).collect();
                let positions: Vec<[f32; 3]> = old
                    .iter()
                    .map(|&i| self.draft.positions[i].into())
                    .collect();
                let normals: Vec<[f32; 3]> = old.iter().map(|&i| self.normals[i].into()).collect();
                let uvs: Vec<[f32; 2]> = old.iter().map(|&i| self.draft.uvs[i].into()).collect();
                kept = simplify::reduce(&corners, &positions, &normals, &uvs, goal.max(3));
                if kept.len() * 2 < goal * 3 {
                    break;
                }
            }
            let mut place: HashMap<u32, u32> = HashMap::new();
            let mut indices = Vec::with_capacity(kept.len());
            for i in kept {
                indices.push(*place.entry(i).or_insert_with(|| {
                    let i = old[i as usize];
                    let p = self.draft.positions[i];
                    out.positions.push(p);
                    out.normals.push(self.normals[i]);
                    out.uvs.push(self.draft.uvs[i]);
                    // Tronco abaixo da copa recebe céu pelos lados.
                    let below = p.y < self.crown.center.y - self.crown.size.y * 0.8;
                    let open = if below { 0.8 } else { self.crown.open(p) };
                    out.colors.push([255, 255, 255, (open * 255.) as u8]);
                    out.positions.len() as u32 - 1
                }));
            }
            match out.parts.last_mut() {
                _ if indices.is_empty() => {}
                Some(part) if part.0 == *material => part.1.extend(indices),
                _ => out.parts.push((*material, indices)),
            }
        }
    }
}

/// Canto inteiro da textura em que a folha está: a mesma região pode vir de
/// outra repetição dela.
fn low_corner(uvs: impl Iterator<Item = Vec2>) -> Vec2 {
    uvs.fold(Vec2::MAX, Vec2::min).floor()
}

/// Superfície de uma folha em função do plano da foto: um plano e o que a folha
/// se afasta dele.
struct Sheet {
    origin: Vec3,
    middle: Vec2,
    slope: [Vec3; 2],
}

impl Sheet {
    fn fit(corners: &[(Vec2, Vec3)]) -> Option<Self> {
        let count = corners.len() as f32;
        let middle = corners.iter().map(|c| c.0).sum::<Vec2>() / count;
        let origin = corners.iter().map(|c| c.1).sum::<Vec3>() / count;
        let (mut xx, mut xy, mut yy) = (0., 0., 0.);
        let (mut px, mut py) = (Vec3::ZERO, Vec3::ZERO);
        for (uv, p) in corners {
            let (d, p) = (*uv - middle, *p - origin);
            (xx, xy, yy) = (xx + d.x * d.x, xy + d.x * d.y, yy + d.y * d.y);
            (px, py) = (px + p * d.x, py + p * d.y);
        }
        let area = xx * yy - xy * xy;
        (area > 1e-14).then(|| Self {
            origin,
            middle,
            slope: [(px * yy - py * xy) / area, (py * xx - px * xy) / area],
        })
    }

    fn at(&self, uv: Vec2, reach: f32, corners: &[(Vec2, Vec3)]) -> Vec3 {
        let flat = |uv: Vec2| {
            let d = uv - self.middle;
            self.origin + self.slope[0] * d.x + self.slope[1] * d.y
        };
        let (mut bend, mut total) = (Vec3::ZERO, 1e-6);
        for (at, p) in corners {
            let weight = (-(at.distance_squared(uv)) / (reach * reach * 0.25)).exp();
            bend += (*p - flat(*at)) * weight;
            total += weight;
        }
        flat(uv) + bend / total
    }
}

/// Liga os pares de vértices de uma tira.
fn ribbon(first: u32, rows: usize, turned: bool, out: &mut Draft) {
    let part = &mut out.parts.last_mut().expect("parte da folhagem").1;
    for row in 0..rows as u32 - 1 {
        let a = first + row * 2;
        for [a, b, c] in [[a, a + 1, a + 3], [a, a + 3, a + 2]] {
            part.extend(if turned { [a, c, b] } else { [a, b, c] });
        }
    }
}

/// Pés sorteados e espalhados num disco, mais juntos e mais altos no meio.
fn clump(plants: &[Draft], variant: usize, feet: usize, radius: f32) -> Draft {
    let mut out = Draft {
        name: format!("moita {variant}"),
        ..Default::default()
    };
    for foot in 0..feet {
        let seed = (variant * 1000 + foot) * 5;
        let plant = &plants[(chance(seed) * plants.len() as f32) as usize % plants.len()];
        let far = chance(seed + 1);
        let at = Vec2::from_angle(foot as f32 * 2.4) * far * radius;
        let turn = Mat3::from_rotation_y(chance(seed + 2) * 2. * PI);
        let size = (1.1 - 0.4 * far) * (0.85 + 0.3 * chance(seed + 3));
        let first = out.positions.len() as u32;
        let place = |p: &Vec3| turn * *p * size + Vec3::new(at.x, 0., at.y);
        out.positions.extend(plant.positions.iter().map(place));
        out.normals.extend(plant.normals.iter().map(|n| turn * *n));
        out.uvs.extend(&plant.uvs);
        for (material, indices) in &plant.parts {
            let indices = indices.iter().map(|i| first + i);
            match out.parts.iter_mut().find(|part| part.0 == *material) {
                Some(part) => part.1.extend(indices),
                None => out.parts.push((*material, indices.collect())),
            }
        }
    }
    out
}

/// Uma planta por malha da cena, todas no mesmo atlas.
pub fn grow(mut scene: Scene, plan: &Plan) -> Result<Package, ConvertError> {
    for draft in &mut scene.meshes {
        for p in &mut draft.positions {
            *p *= plan.scale;
        }
        // O pé do tronco vai para a origem, onde a simulação põe o colisor.
        let foot = draft
            .positions
            .iter()
            .filter(|p| p.y.abs() < 0.12 * plan.scale);
        let (sum, count) = foot.fold((Vec3::ZERO, 0.), |(s, n), p| (s + *p, n + 1.));
        if count > 0. && !draft.uvs.is_empty() {
            let foot = (sum / count).with_y(0.);
            draft.positions.iter_mut().for_each(|p| *p -= foot);
        } else if draft.uvs.is_empty() {
            return Err(ConvertError::new(format!(
                "{}: planta sem textura",
                draft.name
            )));
        }
    }
    if let Some((variants, feet, radius)) = plan.clump {
        let clumps = (0..variants).map(|i| clump(&scene.meshes, i, feet, radius));
        scene.meshes = clumps.collect();
    }
    let mut atlas = Atlas::new();
    let mut sprigs = Vec::new();
    let leaf = scene.materials.len();
    let mut levels: Vec<Draft> = Vec::new();
    // Sem nível principal, o de cartões próximos começa do zero.
    let skip = usize::from(plan.hero == 0);
    for draft in &scene.meshes {
        let plant = Plant::new(draft, &scene.materials, &scene.images, plan)?;
        let lawn = plan.sward > 0.;
        let (kinds, tufts) = if lawn {
            let tufts = plant.tufts(plan.shots[0], plan.tile, &mut atlas)?;
            (Vec::new(), tufts)
        } else {
            let kinds = plant.sprigs(plan.grain, &mut sprigs, &mut atlas)?;
            (kinds, Vec::new())
        };
        for level in skip..5 {
            let mut out = Draft {
                name: format!("{} {level}", draft.name),
                ..Default::default()
            };
            plant.timber(plan.wood[level], &mut out);
            let bare = out.positions.len();
            out.parts.push((leaf, Vec::new()));
            if lawn {
                let most = plan.hero / 4;
                let count = if level == 0 {
                    most
                } else {
                    plan.cards[level - 1]
                };
                plant.sward(&tufts, count, most, plan.sward, &mut out);
            } else {
                let hero = level == 0;
                let budget = if hero {
                    plan.hero
                } else {
                    plan.cards[level - 1] * CARD * 2
                };
                // De longe a haste some antes das folhas.
                let share = [0.3, 0.3, 0.15, 0., 0.][level];
                let steps = [5, 2, 1, 1, 1][level];
                let slim = (budget as f32 * share) as usize;
                let spent = plant.stalks(&sprigs, &kinds, steps, slim, &mut out);
                let left = budget.saturating_sub(spent);
                // Enquanto cabe uma parte razoável das folhas, cada uma fica no seu
                // galho. Depois disso, ramos fotografados.
                let (least, most) = if hero { (0.6, 1.3) } else { (0.2, 2.2) };
                if left as f32 >= plant.loose.len() as f32 * 2. * least {
                    plant.blades(&sprigs, &kinds, left, most, &mut out);
                } else {
                    let clusters = plant.clusters(left / (CARD * 2));
                    let (count, tile) = if hero {
                        (plan.shots[0].div_ceil(2), plan.tile * 3)
                    } else {
                        (plan.shots[level - 1], plan.tile)
                    };
                    let shots = plant.shoot(&clusters, count, tile, &mut atlas)?;
                    plant.cards(&clusters, &shots, &mut out);
                }
            }
            for i in bare..out.positions.len() {
                out.normals[i] = out.normals[i]
                    .lerp(Vec3::Y, plan.lawn)
                    .normalize_or(Vec3::Y);
                // Num tufo raso só o pé fica à sombra dos outros.
                let deep = (out.positions[i].y / plant.crown.size.y).clamp(0., 1.);
                let open = f32::from(out.colors[i][3]);
                out.colors[i][3] = (open + (150. + 105. * deep - open) * plan.lawn) as u8;
            }
            levels.push(out);
        }
    }
    let names: Vec<String> = scene.meshes.iter().map(|m| m.name.clone()).collect();
    let (color, normal) = atlas.finish();
    let short = color.width as f32 / color.height as f32;
    for level in &mut levels {
        let foliage = &level
            .parts
            .iter()
            .find(|p| p.0 == leaf)
            .expect("folhagem")
            .1;
        let first = *foliage.iter().min().unwrap_or(&0) as usize;
        for uv in &mut level.uvs[first..] {
            uv.y *= short;
        }
    }
    // Sem isto a cor de outono de cada árvore pintaria também a casca: alfa do
    // meio, no mapa de desgaste, quer dizer que a tinta não pega.
    scene.images.push(Image {
        name: "madeira sem tinta".into(),
        width: 4,
        height: 4,
        pixels: vec![[0, 0, 0, 128]; 16],
    });
    let bare = scene.images.len() - 1;
    if let Some(bark) = &plan.bark {
        let named = |finish: &Finish| finish.material.name.contains(bark.as_str());
        let bark = scene.materials.iter().position(named);
        let bark = bark.ok_or_else(|| ConvertError::new("a planta não tem essa casca"))?;
        for level in &mut levels {
            let (wood, leaves): (Vec<_>, Vec<_>) = std::mem::take(&mut level.parts)
                .into_iter()
                .partition(|p| p.0 != leaf);
            let wood: Vec<u32> = wood.into_iter().flat_map(|p| p.1).collect();
            level
                .parts
                .extend((!wood.is_empty()).then_some((bark, wood)));
            level.parts.extend(leaves);
        }
    }
    // A casca se repete ao longo do tronco e não pede a resolução do atlas.
    let half = |image: Image| image.fitted(SIDE / 2, false);
    scene.images = scene.images.into_iter().map(half).collect();
    for finish in &mut scene.materials {
        finish.wear = Some(bare);
        finish.material.surface = Surface::Opaque;
        finish.material.double_sided = false;
    }
    scene.images.extend([color, normal]);
    let mut finish = Finish {
        albedo: Some(bare + 1),
        normal: Some(bare + 2),
        gloss: Gloss::None,
        ..Default::default()
    };
    finish.material.name = "folhagem".into();
    finish.material.surface = Surface::Leaf;
    finish.material.double_sided = true;
    finish.material.cutoff = 0.4;
    finish.material.roughness = 0.62;
    // Sem o relevo das folhas o cartão brilha como uma placa só.
    finish.material.relief = 0.8;
    scene.materials.push(finish);
    scene.meshes = levels;
    let mut package = cook::package(scene)?;

    // `cook` tratou cada nível como malha própria e o reduziu por conta dele. De
    // cada uma fica só a versão inteira, na posição de nível da planta.
    let meshes = std::mem::take(&mut package.catalog.meshes);
    let geometry = std::mem::take(&mut package.geometry);
    let swaps = &plan.swap[skip..];
    let count = swaps.len() + 1;
    for (name, (meshes, geometry)) in names
        .into_iter()
        .zip(meshes.chunks(count).zip(geometry.chunks(count)))
    {
        let bound = |pick: fn(f32, f32) -> f32, of: fn(&Mesh) -> [f32; 3]| {
            let sides = meshes.iter().map(of);
            sides
                .reduce(|a, b| std::array::from_fn(|i| pick(a[i], b[i])))
                .unwrap_or_default()
        };
        let (low, high) = (bound(f32::min, |m| m.low), bound(f32::max, |m| m.high));
        // A engine mede a distância até a esfera que envolve o objeto.
        let radius = Vec3::from(low).distance(Vec3::from(high)) * 0.5;
        let mut errors = vec![0.];
        for far in swaps {
            let before = errors.last().copied().unwrap_or_default();
            errors.push(((far - radius) / LENS).max(before + 0.5 / LENS));
        }
        let (mut lods, mut levels): (_, Vec<Geometry>) = (Vec::new(), Vec::new());
        for ((mesh, geometry), error) in meshes.iter().zip(geometry).zip(errors) {
            lods.push(crate::Lod {
                error,
                ..mesh.lods[0]
            });
            levels.push(geometry[0].clone());
        }
        package.catalog.meshes.push(Mesh {
            name,
            low,
            high,
            lods,
            skin: None,
        });
        package.geometry.push(levels);
    }
    Ok(package)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Tronco de quatro lados com folhas quadradas em volta de uma esfera.
    fn sapling() -> Scene {
        let mut draft = Draft {
            name: "muda".into(),
            ..Default::default()
        };
        let mut quad = |corners: [Vec3; 4], out: &mut Vec<u32>| {
            let first = draft.positions.len() as u32;
            draft.positions.extend(corners);
            draft.uvs.extend([Vec2::ZERO, Vec2::X, Vec2::ONE, Vec2::Y]);
            out.extend([0, 1, 2, 0, 2, 3].map(|i| first + i));
        };
        let (mut wood, mut foliage) = (Vec::new(), Vec::new());
        for side in 0..4 {
            let corner = |i: i32| Vec2::from_angle(i as f32 * PI / 2.) * 0.1;
            let [a, b] = [corner(side), corner(side + 1)].map(|c| Vec3::new(c.x, 0., c.y));
            let top = Vec3::Y * 2.;
            quad([a, b, b + top, a + top], &mut wood);
        }
        for i in 0..600 {
            let out = Vec3::from_array([1, 2, 3].map(|k| chance(i * 3 + k) - 0.5)).normalize();
            let center = Vec3::Y * 2. + out * (0.6 + 0.4 * chance(i + 7000));
            let (a, b) = out.any_orthonormal_pair();
            let (a, b) = (a * 0.04, b * 0.04);
            let corners = [
                center - a - b,
                center + a - b,
                center + a + b,
                center - a + b,
            ];
            quad(corners, &mut foliage);
        }
        draft.parts = vec![(0, wood), (1, foliage)];
        let finish = |name: &str| {
            let mut finish = Finish::default();
            finish.material.name = name.into();
            finish
        };
        Scene {
            meshes: vec![draft],
            materials: vec![finish("casca"), finish("folha")],
            ..Default::default()
        }
    }

    #[test]
    fn crown_keeps_its_volume_at_every_level() {
        let options = [
            ("leaves", "folha"),
            ("hero", "2400"),
            ("cards", "200,80,30,12"),
            ("tile", "128"),
        ];
        let package = grow(sapling(), &Plan::parse(&options).unwrap()).unwrap();
        let lods = &package.catalog.meshes[0].lods;
        assert_eq!(lods.len(), 5);
        assert!(lods.is_sorted_by(|a, b| a.error < b.error && a.indices > b.indices));
        // Raio médio da copa, pelas folhas de cada nível.
        let spread = |level: &Geometry| {
            let leaf = level
                .sections
                .iter()
                .find(|s| package.catalog.materials[s.material as usize].surface == Surface::Leaf);
            let leaf = leaf.expect("nível sem folha");
            let used = &level.indices[leaf.first as usize..][..leaf.count as usize];
            // Pelo meio de cada triângulo: o canto do cartão é vazio.
            let far = used.as_chunks::<3>().0.iter().map(|t| {
                let middle = t.iter().map(|&i| Vec3::from(level.positions[i as usize]));
                (middle.sum::<Vec3>() / 3.).distance(Vec3::Y * 2.)
            });
            far.sum::<f32>() / (used.len() / 3) as f32
        };
        let spreads: Vec<f32> = package.geometry[0].iter().map(spread).collect();
        for size in &spreads {
            assert!((size / spreads[0] - 1.).abs() < 0.2, "{spreads:?}");
        }
    }

    #[test]
    fn plan_refuses_what_it_does_not_know() {
        assert!(Plan::parse(&[]).is_err());
        assert!(Plan::parse(&[("leaves", "folha"), ("folhas", "3")]).is_err());
        assert!(Plan::parse(&[("leaves", "folha"), ("swap", "30,20,60,90")]).is_err());
    }
}
