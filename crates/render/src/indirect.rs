//! Luz rebatida e reflexos por cômodo. Uma linha de trabalho traça raios na
//! geometria parada e devolve harmônicos esféricos por sonda e um cubo de
//! reflexo por cômodo. A GPU só lê texturas.
use crate::{
    area::Area,
    casters::Gloom,
    materials::Dome,
    mesh::Vertex,
    rooms::{Plan, spread},
    trace::{Face, Tree},
};
use bytemuck::{Pod, Zeroable};
use glam::{Affine3A, Vec3, Vec4, vec3};
use std::sync::{
    Arc,
    mpsc::{Receiver, Sender, channel},
};
use wgpu::*;

/// Blocos no uniforme. O primeiro é a rua.
pub const BLOCKS: usize = 40;
pub const LAYERS: usize = 4;
const SIDE: usize = 64;
const MIPS: usize = 6;
const SUN: f32 = 2.91;

/// Harmônicos de ordem um: média e três momentos da luz que chega.
type Probe = [Vec3; 4];

/// O que a luz indireta precisa saber do quadro.
#[derive(Clone, Copy, PartialEq)]
pub struct Light {
    pub direction: Vec3,
    /// Dia, chuva, umidade e visibilidade do astro.
    pub climate: [f32; 4],
    pub direct: Vec3,
    pub horizon: Vec3,
    pub lamp: Option<Vec3>,
}

impl Light {
    /// Mudança pequena demais para refazer a conta.
    fn same_sky(&self, other: &Self) -> bool {
        let near = |a: Vec3, b: Vec3| (a - b).abs().max_element() < 0.012 + 0.03 * a.max_element();
        self.direction.dot(other.direction) > 0.9998
            && near(self.direct, other.direct)
            && near(self.horizon, other.horizon)
            && (0..2).all(|i| (self.climate[i] - other.climate[i]).abs() < 0.02)
            && (self.climate[3] < 0.) == (other.climate[3] < 0.)
    }

    /// Mudança que o jogo corrido não dá de um quadro para o outro, nem com o relógio
    /// acelerado do sono: é um mundo que se abre.
    fn leaps(&self, to: &Self) -> bool {
        (self.climate[0] - to.climate[0]).abs() > 0.15
            || (self.climate[1] - to.climate[1]).abs() > 0.4
            || self.direction.dot(to.direction) < 0.97
    }

    /// Quanto o chão aberto recebe de luz, do céu e do astro.
    fn ground(&self, dome: &Dome) -> Vec3 {
        let dirs = sphere(256);
        let up = dirs.iter().filter(|d| d.y > 0.);
        let sum: Vec3 = up.map(|d| sky(dome, self, *d) * d.y).sum();
        sum * (4. / 256.) + self.direct * SUN * self.direction.y.max(0.)
    }
}

/// Radiância do céu filtrado. Espelha atmosphere() em light.wgsl.
fn sky(dome: &Dome, light: &Light, dir: Vec3) -> Vec3 {
    let sun = light.direction;
    let [day, rain, ..] = light.climate;
    let quarter = std::f32::consts::FRAC_2_PI;
    let height = dir.y.clamp(0., 1.).asin() * quarter;
    let sun_height = sun.y.clamp(0., 1.).asin() * quarter;
    let u = (dir.x.atan2(dir.z) - sun.x.atan2(sun.z)) * 0.159_154_94 + 0.593;
    let v = 1. - height + ((0.53 - sun_height) * 3.).clamp(-0.55, 0.55) * height * (1. - height);
    let clear = dome.read(0, u, v) * (0.6 + 0.18 * day);
    let grey = dome.read(1, u, v);
    let cloud = clear.lerp(grey * grey, smooth(0., 0.35, rain));
    let glow = dir.dot(sun).max(0.).powi(8);
    let sunset = vec3(1.32, 0.64, 0.33) * glow * (1. - rain) * (1. - smooth(0., 0.47, sun.y));
    let weather = vec3(0.18, 0.27, 0.45).lerp(vec3(0.93, 1., 1.03), day);
    let tone = weather * (0.12 + (2.7 - 0.12) * day) + sunset * day;
    let low = dome.low(1) * dome.low(1) * tone;
    let horizon = (light.horizon * (1. + 0.45 * day)).lerp(low, smooth(0., 0.35, rain));
    (cloud * tone).lerp(horizon, (1. - smooth(0., 0.105, dir.y)) * 0.77)
}

fn smooth(a: f32, b: f32, x: f32) -> f32 {
    let t = ((x - a) / (b - a)).clamp(0., 1.);
    t * t * (3. - 2. * t)
}

struct Block {
    origin: Vec3,
    step: Vec3,
    dims: [usize; 3],
    /// Canto na página da textura, em X e Z.
    page: [usize; 2],
    lo: Vec3,
    hi: Vec3,
    heart: Vec3,
}

impl Block {
    fn len(&self) -> usize {
        self.dims.iter().product()
    }
    fn position(&self, i: usize) -> Vec3 {
        let [w, h, _] = self.dims;
        self.origin + self.step * vec3((i % w) as f32, (i / w % h) as f32, (i / w / h) as f32)
    }
    /// Quanto o ponto de leitura se afasta da superfície.
    fn lift(&self) -> f32 {
        self.step.min_element().min(1.) * 0.45
    }
    fn irradiance(&self, field: &[Probe], p: Vec3, n: Vec3) -> Vec3 {
        let [w, h, d] = self.dims;
        let top = vec3((w - 1) as f32, (h - 1) as f32, (d - 1) as f32);
        let g = ((p + n * self.lift() - self.origin) / self.step).clamp(Vec3::ZERO, top);
        let base = g.floor().min((top - 1.).max(Vec3::ZERO));
        let f = g - base;
        let mut sum = [Vec3::ZERO; 4];
        for corner in 0..8 {
            let bit = |k: usize| (corner >> k) & 1;
            let weight = (0..3)
                .map(|k| if bit(k) == 1 { f[k] } else { 1. - f[k] })
                .product::<f32>();
            if weight > 0. {
                let at = [0, 1, 2].map(|k| base[k] as usize + bit(k));
                let probe = &field[at[0] + w * (at[1] + h * at[2])];
                for (s, p) in sum.iter_mut().zip(probe) {
                    *s += *p * weight;
                }
            }
        }
        irradiance(&sum, n)
    }
}

/// Reconstrução não linear no formato da de Geomerics, com a mesma energia. A
/// parcela constante cai mais depressa: a original devolvia um clarão na parede
/// da própria janela, que está de costas para a luz.
fn irradiance(probe: &Probe, n: Vec3) -> Vec3 {
    let channel = |k: usize| {
        let mean = probe[0][k].max(1e-7);
        let flow = vec3(probe[1][k], probe[2][k], probe[3][k]);
        let length = flow.length();
        let r = (length / mean).min(0.98);
        let q = 0.5 + 0.5 * flow.dot(n) / length.max(1e-9);
        let p = 0.5 + 2. * r;
        let a = (1. - r).powi(2) / (1. + r);
        mean * (a + (1. - a) * (p + 1.) * q.max(0.).powf(p))
    };
    vec3(channel(0), channel(1), channel(2))
}

fn solid(mesh: &[Vertex]) -> Tree {
    let faces = mesh.as_chunks::<3>().0.iter();
    Tree::new(faces.filter_map(Face::new).collect())
}

struct World {
    tree: Tree,
    plan: Plan,
    blocks: Vec<Block>,
    dome: Dome,
}

/// Superfície encontrada por um raio de sonda, já com a luz direta.
struct Contact {
    glow: Vec3,
    albedo: Vec3,
    point: Vec3,
    normal: Vec3,
}

enum Seen {
    Sky(Vec3),
    Solid(Contact),
    /// O raio saiu por trás de uma face. A sonda está dentro de um móvel.
    Inside,
}

fn sphere(count: usize) -> Vec<Vec3> {
    (0..count)
        .map(|i| {
            let y = 1. - (2 * i + 1) as f32 / count as f32;
            let (s, c) = (i as f32 * 2.399_963_1).sin_cos();
            let r = (1. - y * y).sqrt();
            vec3(r * c, y, r * s)
        })
        .collect()
}

/// Lâmpada quente do jogo. Os mesmos números de paint() em light.wgsl.
fn lamp_power(lamp: Vec3, point: Vec3) -> (Vec3, Vec3) {
    let d = lamp - point;
    let distance = d.length().max(0.01);
    let dir = d / distance;
    let reach = 1. - smooth(4., 7., distance);
    let power = (7. + 4. * smooth(2.8, 3.6, lamp.y)) / (1. + distance * distance);
    (
        dir,
        vec3(1., 0.708, 0.38) * reach * power * smooth(-0.1, 0.24, dir.y),
    )
}

struct Solver {
    world: Arc<World>,
    movable: Tree,
    light: Light,
    fields: Vec<Vec<Probe>>,
    workers: usize,
}

impl Solver {
    fn closest(&self, from: Vec3, dir: Vec3, limit: f32) -> Option<(f32, &Face)> {
        let still = self.world.tree.hit(from, dir, limit, false);
        let limit = still.map_or(limit, |h| h.0);
        self.movable.hit(from, dir, limit, false).or(still)
    }
    fn blocked(&self, from: Vec3, dir: Vec3, limit: f32) -> bool {
        self.world.tree.hit(from, dir, limit, true).is_some()
            || self.movable.hit(from, dir, limit, true).is_some()
    }

    fn look(&self, from: Vec3, dir: Vec3) -> Seen {
        let Some((t, face)) = self.closest(from, dir, 260.) else {
            let up = vec3(dir.x, dir.y.max(0.), dir.z).normalize_or(Vec3::Y);
            let light = sky(&self.world.dome, &self.light, up);
            // Fora do mapa o chão continua, na média de terra e mato.
            return Seen::Sky(if dir.y < 0. { light * 0.16 } else { light });
        };
        let mut normal = face.normal();
        if normal.dot(dir) > 0. {
            if t < 1.5 {
                return Seen::Inside;
            }
            normal = -normal;
        }
        let point = from + dir * t + normal * 0.008;
        let mut light = Vec3::ZERO;
        let sun = normal.dot(self.light.direction);
        if sun > 0. && !self.blocked(point, self.light.direction, 160.) {
            light += self.light.direct * SUN * sun;
        }
        if let Some(lamp) = self.light.lamp {
            let (to, power) = lamp_power(lamp, point);
            let facing = normal.dot(to);
            // A cúpula fica fora da conta, como no mapa de sombra da lâmpada.
            if facing > 0.
                && power.x > 0.
                && !self.blocked(point, to, (lamp.distance(point) - 0.18).max(0.01))
            {
                light += power * facing;
            }
        }
        // A sonda vale por uma célula de quase um metro. Um tampo ao sol colado nela
        // enchia a vista e clareava a parede inteira ao lado.
        let share = (t / 0.45).min(1.).powi(2);
        Seen::Solid(Contact {
            glow: light * face.albedo * share,
            albedo: face.albedo,
            point,
            normal,
        })
    }

    fn radiance(&self, seen: &Seen) -> Vec3 {
        match seen {
            Seen::Sky(light) => *light,
            Seen::Inside => Vec3::ZERO,
            Seen::Solid(c) => {
                let at = self.world.plan.owner(c.point + c.normal * 0.1);
                c.glow
                    + c.albedo
                        * self.world.blocks[at].irradiance(&self.fields[at], c.point, c.normal)
            }
        }
    }

    /// Uma leitura das sondas `range` do bloco. `None` marca sonda enterrada.
    fn gather(&self, dirs: &[Vec3], seen: &[Seen]) -> Option<Probe> {
        let buried = seen.iter().filter(|s| matches!(s, Seen::Inside)).count();
        if buried * 4 > seen.len() {
            return None;
        }
        let mut sum = [Vec3::ZERO; 4];
        for (dir, seen) in dirs.iter().zip(seen) {
            let light = self.radiance(seen);
            sum[0] += light;
            for k in 0..3 {
                sum[k + 1] += light * dir[k];
            }
        }
        let scale = 1. / (seen.len() - buried).max(1) as f32;
        Some(sum.map(|s| s * scale))
    }

    fn room(&mut self, at: usize) {
        let world = self.world.clone();
        let block = &world.blocks[at];
        let dirs = sphere(if block.len() > 320 { 512 } else { 1024 });
        // Junto ao beiral o alto da caixa passa do telhado inclinado e veria o céu.
        let owned = |p: Vec3| {
            let under = p.with_y(crate::rooms::LINTEL);
            world.plan.owner(p) == at
                && (p.y <= under.y
                    || world
                        .tree
                        .hit(under, Vec3::Y, p.y - under.y, true)
                        .is_none())
        };
        // Entre a porta fechada, ou a cortina, e a parede a sonda vê a rua, e o
        // cômodo inteiro em volta do portão clareava com ela.
        let shut = |i: usize, p: Vec3| {
            let [w, h, d] = block.dims;
            let inward = |n: usize, last: usize| match n {
                0 => 1.,
                n if n == last => -1.,
                _ => 0.,
            };
            [
                Vec3::X * inward(i % w, w - 1),
                Vec3::Z * inward(i / w / h, d - 1),
            ]
            .iter()
            .any(|way| *way != Vec3::ZERO && self.movable.hit(p, *way, 0.45, true).is_some())
        };
        let rays: Vec<Option<Vec<Seen>>> = spread(block.len(), self.workers, |i| {
            let p = block.position(i);
            (owned(p) && !shut(i, p)).then(|| dirs.iter().map(|d| self.look(p, *d)).collect())
        });
        self.fields[at] = vec![[Vec3::ZERO; 4]; block.len()];
        for _ in 0..5 {
            let next = spread(block.len(), self.workers, |i| {
                rays[i].as_ref().and_then(|seen| self.gather(&dirs, seen))
            });
            self.fields[at] = fill(next, block.dims);
        }
    }

    /// Faixa de sondas da rua. O rebote vem da solução anterior.
    fn street(&self, rows: std::ops::Range<usize>, dirs: &[Vec3]) -> Vec<Option<Probe>> {
        let block = &self.world.blocks[0];
        let row = block.dims[0] * block.dims[1];
        spread(rows.len() * row, self.workers, |i| {
            let p = block.position(rows.start * row + i);
            if self.world.plan.owner(p) != 0 {
                return None;
            }
            let seen: Vec<_> = dirs.iter().map(|d| self.look(p, *d)).collect();
            self.gather(dirs, &seen)
        })
    }

    /// Cubo HDR com a visão do céu em alfa e os níveis filtrados por aspereza.
    fn cube(&self, from: Vec3) -> Vec<Vec<Vec4>> {
        let sharp: Vec<Vec4> = spread(6 * SIDE, self.workers, |row| {
            (0..SIDE)
                .map(|x| {
                    let dir = cube_dir(row / SIDE, x, row % SIDE, SIDE);
                    match self.look(from, dir) {
                        Seen::Sky(_) if dir.y >= 0. => Vec4::W,
                        seen => self.radiance(&seen).extend(0.),
                    }
                })
                .collect::<Vec<_>>()
        })
        .concat();
        let mut boxes = vec![sharp];
        for mip in 1..MIPS {
            let (side, big) = (SIDE >> mip, &boxes[mip - 1]);
            boxes.push(
                (0..6 * side * side)
                    .map(|i| {
                        let (f, y, x) = (i / side / side, i / side % side, i % side);
                        let read = |a, b| big[(f * side * 2 + y * 2 + b) * side * 2 + x * 2 + a];
                        (read(0, 0) + read(1, 0) + read(0, 1) + read(1, 1)) * 0.25
                    })
                    .collect(),
            );
        }
        let mut mips = vec![boxes[0].clone()];
        for mip in 1..MIPS {
            let side = SIDE >> mip;
            let rough = mip as f32 / (MIPS - 1) as f32;
            // Fonte já borrada, para que 40 amostras bastem sem pontilhado.
            let source = &boxes[mip - 1];
            let a = rough * rough;
            mips.push(spread(6 * side * side, self.workers, |i| {
                let n = cube_dir(i / side / side, i % side, i / side % side, side);
                let t = n.any_orthonormal_vector();
                let b = n.cross(t);
                let (mut sum, mut total) = (Vec4::ZERO, 0.);
                for k in 0..40 {
                    let u = (k as f32 + 0.5) / 40.;
                    let (s, c) = (k as f32 * 2.399_963_1).sin_cos();
                    let cos = ((1. - u) / (1. + (a * a - 1.) * u)).sqrt();
                    let sin = (1. - cos * cos).sqrt();
                    let h = t * (c * sin) + b * (s * sin) + n * cos;
                    let l = 2. * n.dot(h) * h - n;
                    let weight = n.dot(l);
                    if weight > 0. {
                        sum += cube_read(source, SIDE >> (mip - 1), l) * weight;
                        total += weight;
                    }
                }
                sum / total.max(1e-6)
            }));
        }
        mips
    }
}

/// Sonda enterrada copia a média das vizinhas válidas, camada por camada.
fn fill(mut probes: Vec<Option<Probe>>, [w, h, d]: [usize; 3]) -> Vec<Probe> {
    for _ in 0..w.max(d) {
        if probes.iter().all(Option::is_some) {
            break;
        }
        let before = probes.clone();
        for (i, probe) in probes.iter_mut().enumerate() {
            if probe.is_some() {
                continue;
            }
            let [x, y, z] = [i % w, i / w % h, i / w / h];
            let near = [
                (x > 0).then(|| i - 1),
                (x + 1 < w).then(|| i + 1),
                (y > 0).then(|| i - w),
                (y + 1 < h).then(|| i + w),
                (z > 0).then(|| i - w * h),
                (z + 1 < d).then(|| i + w * h),
            ];
            let valid: Vec<Probe> = near
                .into_iter()
                .flatten()
                .filter_map(|j| before[j])
                .collect();
            if !valid.is_empty() {
                let mut sum = [Vec3::ZERO; 4];
                for v in &valid {
                    for (s, p) in sum.iter_mut().zip(v) {
                        *s += *p / valid.len() as f32;
                    }
                }
                *probe = Some(sum);
            }
        }
    }
    probes.into_iter().map(Option::unwrap_or_default).collect()
}

fn cube_dir(face: usize, x: usize, y: usize, side: usize) -> Vec3 {
    let u = (x as f32 + 0.5) * 2. / side as f32 - 1.;
    let v = (y as f32 + 0.5) * 2. / side as f32 - 1.;
    match face {
        0 => vec3(1., -v, -u),
        1 => vec3(-1., -v, u),
        2 => vec3(u, 1., v),
        3 => vec3(u, -1., -v),
        4 => vec3(u, -v, 1.),
        _ => vec3(-u, -v, -1.),
    }
    .normalize()
}

fn cube_read(texels: &[Vec4], side: usize, d: Vec3) -> Vec4 {
    let a = d.abs();
    let (face, u, v, m) = if a.x >= a.y && a.x >= a.z {
        (usize::from(d.x < 0.), -d.z * d.x.signum(), -d.y, a.x)
    } else if a.y >= a.z {
        (2 + usize::from(d.y < 0.), d.x, d.z * d.y.signum(), a.y)
    } else {
        (4 + usize::from(d.z < 0.), d.x * d.z.signum(), -d.y, a.z)
    };
    let texel = |c: f32| (((c / m * 0.5 + 0.5) * side as f32) as usize).min(side - 1);
    texels[(face * side + texel(v)) * side + texel(u)]
}

/// Malha que se repete e o lugar desta cópia.
pub type Shell = (Arc<[Vertex]>, Affine3A);

struct Order {
    light: Light,
    eye: Vec3,
    movable: Option<Vec<Shell>>,
    serial: u64,
    /// Captura parada na espera. Usa a máquina inteira.
    urgent: bool,
    /// Num salto da luz, o quanto da solução anterior serve de ponto de partida.
    carry: Option<Vec3>,
}

enum Answer {
    /// Bloco, sondas e se a mudança partiu de dentro do cômodo.
    Field(usize, Vec<Probe>, bool),
    /// Camada, níveis e centro.
    Cube(usize, Vec<Vec<Vec4>>, Vec3),
    Cells(Vec<[u8; 4]>),
    Done(u64),
}

/// Assinatura das peças móveis que tocam o cômodo e da lâmpada acesa nele.
#[derive(Clone, Copy, PartialEq, Default)]
struct Contents {
    pieces: [f32; 4],
    lamp: [f32; 3],
}

struct Worker {
    solver: Solver,
    eye: Vec3,
    serial: u64,
    dirty_cells: bool,
    /// Conteúdo e céu com que cada cômodo foi resolvido.
    solved: Vec<Option<(Contents, Light)>>,
    contents: Vec<Contents>,
    street: Option<Light>,
    /// Faixas da rua já prontas na conta em andamento.
    rows: Vec<Option<Probe>>,
    row_light: Option<Light>,
    pass: usize,
    mirror: Option<(Vec3, Light)>,
    mirror_layer: usize,
}

const STREET_ROWS: usize = 4;

/// Leva as sondas de um bloco para a luz nova.
fn carried(field: &mut [Probe], by: Vec3) {
    for value in field.iter_mut().flatten() {
        *value *= by;
    }
}

impl Worker {
    fn receive(&mut self, order: Order) {
        self.serial = order.serial;
        self.eye = order.eye;
        // O rebote parte da solução anterior, e a luz do dia ficava presa numa noite
        // recém-aberta.
        if let Some(by) = order.carry {
            let lit = self.solver.light.lamp;
            let lit = lit.map(|p| self.solver.world.plan.owner(p));
            for (n, field) in self.solver.fields.iter_mut().enumerate() {
                carried(field, if lit == Some(n) { Vec3::ZERO } else { by });
            }
            self.solved.fill(None);
            self.street = None;
            self.row_light = None;
        }
        self.solver.workers = if order.urgent {
            std::thread::available_parallelism().map_or(4, usize::from)
        } else {
            2
        };
        if let Some(shells) = &order.movable {
            let moved = |(shell, place): &Shell| -> Vec<Vertex> {
                shell.iter().map(|vertex| vertex.moved(place)).collect()
            };
            let vertices: Vec<_> = shells.iter().flat_map(moved).collect();
            self.solver.movable = solid(&vertices);
            self.dirty_cells = true;
            for (n, slot) in self.contents.iter_mut().enumerate().skip(1) {
                let block = &self.solver.world.blocks[n];
                let (lo, hi) = (block.lo - 0.3, block.hi + 0.3);
                slot.pieces = vertices
                    .iter()
                    .map(|v| Vec3::from(v.pos))
                    .filter(|p| p.cmpge(lo).all() && p.cmple(hi).all())
                    .fold(Vec4::ZERO, |sum, p| sum + p.extend(1.))
                    .to_array();
            }
        }
        if self.solver.light.lamp != order.light.lamp || order.movable.is_some() {
            let lit = order
                .light
                .lamp
                .map(|p| (self.solver.world.plan.owner(p), p));
            for (n, slot) in self.contents.iter_mut().enumerate() {
                slot.lamp = match lit {
                    Some((room, p)) if room == n && n > 0 => p.to_array(),
                    _ => [0.; 3],
                };
            }
        }
        self.solver.light = order.light;
    }

    /// Faz a tarefa mais visível que falta. Falso quando não falta nada.
    fn step(&mut self, out: &Sender<Answer>) -> bool {
        let light = self.solver.light;
        let world = self.solver.world.clone();
        if self.dirty_cells {
            self.dirty_cells = false;
            let cells = world.plan.cells(&world.tree, &self.solver.movable);
            let _ = out.send(Answer::Cells(cells));
            return true;
        }
        let distance = |n: &usize| {
            let b = &world.blocks[*n];
            self.eye.distance(self.eye.clamp(b.lo, b.hi))
        };
        let nearest = |test: &dyn Fn(usize) -> bool| {
            (1..world.blocks.len())
                .filter(|n| test(*n))
                .min_by(|a, b| distance(a).total_cmp(&distance(b)))
        };
        let changed = nearest(&|n| self.solved[n].is_some_and(|s| s.0 != self.contents[n]));
        let street = self.street.is_none_or(|s| !s.same_sky(&light));
        let stale = nearest(&|n| self.solved[n].is_none_or(|s| !s.1.same_sky(&light)));
        let next = changed.or(if street { None } else { stale });
        if let Some(n) = next {
            self.solver.room(n);
            let field = self.solver.fields[n].clone();
            let _ = out.send(Answer::Field(n, field, changed.is_some()));
            let heart = world.blocks[n].heart;
            let _ = out.send(Answer::Cube(n + 1, self.solver.cube(heart), heart));
            self.solved[n] = Some((self.contents[n], light));
            return true;
        }
        if street {
            if self.row_light.is_none_or(|l| !l.same_sky(&light)) {
                self.row_light = Some(light);
                self.rows.clear();
                // Do escuro são precisas três voltas para o rebote assentar.
                self.pass = if self.street.is_none() { 0 } else { 2 };
            }
            let dims = world.blocks[0].dims;
            let row = dims[0] * LAYERS;
            let start = self.rows.len() / row;
            let end = (start + STREET_ROWS).min(dims[2]);
            // As primeiras voltas só servem de rebote para a última.
            let rays = if self.pass < 2 { 40 } else { 160 };
            let part = self.solver.street(start..end, &sphere(rays));
            self.rows.extend(part);
            if end == dims[2] {
                self.solver.fields[0] = fill(std::mem::take(&mut self.rows), dims);
                self.pass += 1;
                if self.pass >= 3 {
                    self.street = self.row_light.take();
                    let _ = out.send(Answer::Field(0, self.solver.fields[0].clone(), false));
                }
            }
            return true;
        }
        let spot = street_spot(&world.plan, self.eye);
        if self
            .mirror
            .is_none_or(|(p, l)| p.distance(spot) > 0.1 || !l.same_sky(&light))
        {
            self.mirror = Some((spot, light));
            self.mirror_layer ^= 1;
            let cube = self.solver.cube(spot);
            let _ = out.send(Answer::Cube(self.mirror_layer, cube, spot));
            return true;
        }
        false
    }
}

/// Ponto de rua para o cubo externo, em passos de seis metros.
fn street_spot(plan: &Plan, eye: Vec3) -> Vec3 {
    let snap = |v: f32| (v / 6.).round() * 6.;
    let p = vec3(snap(eye.x), 1.9, snap(eye.z));
    (0..40)
        .map(|i| {
            let (s, c) = (i as f32 * 2.4).sin_cos();
            p + vec3(c, 0., s) * (i as f32).sqrt() * 1.6
        })
        .find(|p| (0..4).all(|k| plan.owner(*p + [Vec3::X, -Vec3::X, Vec3::Z, -Vec3::Z][k]) == 0))
        .unwrap_or(p)
}

fn run(mut worker: Worker, orders: &Receiver<Order>, out: &Sender<Answer>) {
    while let Ok(order) = orders.recv() {
        worker.receive(order);
        loop {
            while let Ok(order) = orders.try_recv() {
                worker.receive(order);
            }
            if !worker.step(out) {
                break;
            }
        }
        if out.send(Answer::Done(worker.serial)).is_err() {
            return;
        }
    }
}

/// Bloco como o sombreador lê.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable, Default)]
struct Slot {
    /// Primeira sonda e afastamento pela normal.
    origin: [f32; 4],
    /// Sondas por metro e mistura entre os cubos da rua.
    density: [f32; 4],
    dims: [f32; 4],
    /// Canto do bloco na página.
    page: [f32; 4],
    /// Cantos do bloco e ganho do cubo. A rua tem dois cubos: `lo` traz o do primeiro
    /// e `hi` o do segundo.
    lo: [f32; 4],
    hi: [f32; 4],
    /// Centro do cubo e média da luz do bloco.
    heart: [f32; 4],
}

pub struct Indirect {
    pub slots: Buffer,
    pub plan: TextureView,
    pub volumes: [TextureView; 3],
    pub mirrors: TextureView,
    textures: [Texture; 3],
    plan_texture: Texture,
    mirror_texture: Texture,
    world: Arc<World>,
    table: [Slot; BLOCKS],
    shown: Vec<Vec<Probe>>,
    wanted: Vec<Vec<Probe>>,
    /// Constante de tempo da transição em curso de cada bloco.
    fading: Vec<Option<f32>>,
    street_layer: usize,
    orders: Sender<Order>,
    answers: Receiver<Answer>,
    sent: Option<(Light, Vec3)>,
    serial: u64,
    /// A linha de trabalho já respondeu ao último pedido.
    idle: bool,
    /// A luz levada do mundo anterior ainda espera a conta refeita.
    carried: bool,
    ready: bool,
}

pub fn half(x: f32) -> u16 {
    // Radiância finita, sem subnormais. Basta deslocar o expoente e saturar.
    let bits = x.clamp(-65504., 65504.).to_bits();
    let sign = (bits >> 16 & 0x8000) as u16;
    let magnitude = (bits & 0x7fff_ffff) + 0x1000;
    if magnitude < 0x3880_0000 {
        return sign;
    }
    sign | ((magnitude - 0x3800_0000) >> 13) as u16
}

/// Luz média das sondas numa rua ao luar, até onde o lugar é escuro. Um ponto e meio
/// acima, antes de o dia clarear, já não é.
const DARK: f32 = 0.015;

impl Indirect {
    /// Primeira superfície parada entre dois pontos, com a normal e a cor: onde o pé
    /// pisa, onde o corpo que cai encosta e onde o foco bate.
    pub fn touch(&self, from: Vec3, to: Vec3) -> Option<(Vec3, Vec3, Vec3)> {
        let length = from.distance(to);
        let way = (to - from) / length.max(1e-6);
        let (far, face) = self.world.tree.hit(from, way, length, false)?;
        // A normal gravada pode dar as costas a quem olha uma folha simples.
        let normal = face.normal();
        let normal = if normal.dot(way) > 0. {
            -normal
        } else {
            normal
        };
        Some((from + way * far, normal, face.albedo))
    }

    /// Cômodo em que o ponto cai; zero é a rua.
    pub fn room(&self, p: Vec3) -> usize {
        self.world.plan.owner(p)
    }

    /// O quanto o lugar em volta de `p` está escuro, de 0 a 1, sem contar a lanterna. A
    /// rua entra junto porque aparece pela janela, e ela não é mancha de lanterna.
    pub fn darkness(&self, p: Vec3) -> f32 {
        let [street, here] = [0, self.room(p)].map(|n| self.table[n].heart[3]);
        1. - ((street.max(here) / DARK).log2() / 1.5).clamp(0., 1.)
    }

    /// Em que `points` do cenário parado o sol nunca entra.
    pub fn gloom(&self, points: impl Iterator<Item = Vec3>) -> Gloom {
        Gloom::new(&self.world.tree, &self.world.plan, points)
    }

    /// `still` traz a geometria sem vidro.
    pub fn new(
        device: &Device,
        queue: &Queue,
        (area, dome): (&Area, Dome),
        still: &[Vertex],
        panes: &[Vertex],
    ) -> Self {
        let workers = std::thread::available_parallelism().map_or(4, usize::from);
        let faces = still.as_chunks::<3>().0.iter();
        let faces = faces.filter_map(Face::new).collect();
        let tree = Tree::new(faces);
        let plan = Plan::new(area, &tree, &solid(panes), workers, BLOCKS - 1);
        let ([x, z], [wide, deep]) = (area.corner, area.size);
        let street = area.street();
        let mut blocks = vec![Block {
            origin: vec3(x + 1., 0.5, z + 1.),
            step: vec3(2., 2.3, 2.),
            dims: street,
            page: [0, 0],
            lo: vec3(x, -1., z),
            hi: vec3(x + wide, 9., z + deep),
            heart: Vec3::ZERO,
        }];
        let mut shelf = [0, street[2], 0];
        for room in &plan.rooms {
            let inset = vec3(0.16, 0.14, 0.16);
            let size = (room.hi - room.lo - inset * 2.).max(Vec3::splat(0.2));
            let count = |d: f32| ((d / 0.85).ceil() as usize + 1).clamp(2, 26);
            let dims = [count(size.x), LAYERS, count(size.z)];
            if shelf[0] + dims[0] > area.page() {
                shelf = [0, shelf[1] + shelf[2], 0];
            }
            let last = vec3(
                (dims[0] - 1) as f32,
                (LAYERS - 1) as f32,
                (dims[2] - 1) as f32,
            );
            let mut block = Block {
                origin: room.lo + inset,
                step: size / last,
                dims,
                page: [shelf[0], shelf[1]],
                lo: room.lo,
                hi: room.hi,
                heart: Vec3::ZERO,
            };
            shelf[0] += dims[0];
            shelf[2] = shelf[2].max(dims[2]);
            // O cubo fica no ponto mais livre perto do centro, na altura do olho.
            let middle = (room.lo + room.hi).with_y((room.lo.y + 1.5) * 2.) * 0.5;
            let free = |p: Vec3| {
                sphere(24)
                    .iter()
                    .map(|d| tree.hit(p, *d, 2., false).map_or(2., |h| h.0))
                    .fold(2., f32::min)
            };
            block.heart = (0..60)
                .map(|i| {
                    let (s, c) = (i as f32 * 2.4).sin_cos();
                    middle + vec3(c, 0., s) * (i as f32).sqrt() * 0.22
                })
                .filter(|p| plan.owner(*p) == blocks.len())
                .max_by(|a, b| {
                    let score = |p: &Vec3| free(*p).min(0.7) - p.distance(middle) * 0.08;
                    score(a).total_cmp(&score(b))
                })
                .unwrap_or(middle);
            blocks.push(block);
        }
        let deep = (shelf[1] + shelf[2]).max(1);
        let texture = |label, [width, height, layers]: [usize; 3], mips, dimension, format| {
            device.create_texture(&TextureDescriptor {
                label: Some(label),
                size: Extent3d {
                    width: width as u32,
                    height: height as u32,
                    depth_or_array_layers: layers as u32,
                },
                mip_level_count: mips as u32,
                sample_count: 1,
                dimension,
                format,
                usage: TextureUsages::TEXTURE_BINDING | TextureUsages::COPY_DST,
                view_formats: &[],
            })
        };
        let hdr = TextureFormat::Rgba16Float;
        let textures = ["Luz indireta R", "Luz indireta G", "Luz indireta B"].map(|name| {
            texture(
                name,
                [area.page(), deep, LAYERS],
                1,
                TextureDimension::D3,
                hdr,
            )
        });
        let plan_texture = texture(
            "Planta dos cômodos",
            [area.cells()[0], area.cells()[1], 1],
            1,
            TextureDimension::D2,
            TextureFormat::Rgba8Uint,
        );
        let mirror_texture = texture(
            "Reflexos por cômodo",
            [SIDE, SIDE, 6 * (blocks.len() + 1).max(2)],
            MIPS,
            TextureDimension::D2,
            hdr,
        );
        let mut table = [Slot::default(); BLOCKS];
        for (slot, b) in table.iter_mut().zip(&blocks) {
            *slot = Slot {
                origin: b.origin.extend(b.lift()).to_array(),
                density: b.step.recip().extend(0.).to_array(),
                dims: [b.dims[0] as f32, b.dims[1] as f32, b.dims[2] as f32, 0.],
                page: [b.page[0] as f32, b.page[1] as f32, deep as f32, 0.],
                lo: b.lo.extend(1.).to_array(),
                hi: b.hi.extend(1.).to_array(),
                heart: b.heart.extend(1.).to_array(),
            };
        }
        let slots = device.create_buffer(&BufferDescriptor {
            label: Some("Cômodos"),
            size: size_of_val(&table) as u64,
            usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        queue.write_buffer(&slots, 0, bytemuck::cast_slice(&table));
        let world = Arc::new(World {
            tree,
            plan,
            blocks,
            dome,
        });
        let fields: Vec<Vec<Probe>> = world
            .blocks
            .iter()
            .map(|b| vec![Probe::default(); b.len()])
            .collect();
        let count = fields.len();
        let worker = Worker {
            solver: Solver {
                world: world.clone(),
                movable: Tree::default(),
                light: Light {
                    direction: Vec3::Y,
                    climate: [0.; 4],
                    direct: Vec3::ZERO,
                    horizon: Vec3::ZERO,
                    lamp: None,
                },
                fields: fields.clone(),
                workers,
            },
            eye: Vec3::ZERO,
            serial: 0,
            dirty_cells: true,
            solved: vec![None; count],
            contents: vec![Contents::default(); count],
            street: None,
            rows: Vec::new(),
            row_light: None,
            pass: 0,
            mirror: None,
            mirror_layer: 1,
        };
        let (orders, inbox) = channel();
        let (out, answers) = channel();
        std::thread::spawn(move || run(worker, &inbox, &out));
        let view = |t: &Texture, dimension| {
            t.create_view(&TextureViewDescriptor {
                dimension: Some(dimension),
                ..Default::default()
            })
        };
        Self {
            slots,
            plan: view(&plan_texture, TextureViewDimension::D2),
            volumes: textures
                .each_ref()
                .map(|t| view(t, TextureViewDimension::D3)),
            mirrors: view(&mirror_texture, TextureViewDimension::CubeArray),
            textures,
            plan_texture,
            mirror_texture,
            world,
            table,
            shown: fields.clone(),
            wanted: fields,
            fading: vec![None; count],
            street_layer: 0,
            orders,
            answers,
            sent: None,
            serial: 0,
            idle: true,
            carried: false,
            ready: false,
        }
    }

    /// `movable` só vem quando a mobília mudou. Com `settle` a chamada espera a
    /// solução completa, para uma captura isolada não sair com luz antiga.
    pub fn update(
        &mut self,
        queue: &Queue,
        light: Light,
        eye: Vec3,
        movable: Option<Vec<Shell>>,
        dt: f32,
        settle: bool,
    ) {
        let settle = settle || !self.ready;
        let old = self.sent.map(|(old, _)| old).filter(|o| o.leaps(&light));
        // Ao abrir um mundo, a luz do menu passa ao céu novo no mesmo quadro, e a conta
        // refeita entra por cima aos poucos. Uma captura parte do zero.
        let carry = old.map(|old| {
            if settle {
                return Vec3::ZERO;
            }
            let dome = &self.world.dome;
            let by = light.ground(dome) / old.ground(dome).max(Vec3::splat(1e-4));
            let lit = old.lamp.map(|p| self.world.plan.owner(p));
            for n in 0..self.shown.len() {
                let by = if lit == Some(n) { Vec3::ZERO } else { by };
                carried(&mut self.shown[n], by);
                carried(&mut self.wanted[n], by);
                self.fading[n] = Some(1.2);
                let gain = by.dot(vec3(0.2126, 0.7152, 0.0722));
                self.table[n].lo[3] *= gain;
                self.table[n].hi[3] *= gain;
            }
            by
        });
        self.carried |= carry.is_some() && !settle;
        let blend = self.table[0].density[3];
        let street_still = blend == self.street_layer as f32;
        let moved = self.sent.is_none_or(|(old, from)| {
            old.lamp != light.lamp
                || !old.same_sky(&light)
                || (street_still
                    && street_spot(&self.world.plan, from) != street_spot(&self.world.plan, eye))
        });
        if moved || movable.is_some() {
            self.serial += 1;
            self.idle = false;
            self.sent = Some((light, eye));
            let _ = self.orders.send(Order {
                light,
                eye,
                movable,
                serial: self.serial,
                urgent: settle,
                carry,
            });
        }
        let mut table_changed = false;
        loop {
            let answer = if !settle || self.idle {
                self.answers.try_recv().ok()
            } else {
                self.answers.recv().ok()
            };
            match answer {
                Some(Answer::Field(n, field, inside)) => {
                    self.wanted[n] = field;
                    // Interruptor e porta respondem rápido. O sol anda devagar, e o acerto
                    // depois de um salto dá tempo de o olho acompanhar.
                    self.fading[n] = Some(match (inside, self.carried) {
                        (true, _) => 0.12,
                        (_, true) => 4.,
                        _ => 1.2,
                    });
                }
                Some(Answer::Cube(layer, mips, heart)) => {
                    self.write_cube(queue, layer, &mips);
                    match layer {
                        0 => self.table[0].lo[3] = 1.,
                        1 => self.table[0].hi[3] = 1.,
                        n => self.table[n - 1].lo[3] = 1.,
                    }
                    table_changed = true;
                    if layer < 2 {
                        self.street_layer = layer;
                        self.table[0].heart = heart.extend(self.table[0].heart[3]).to_array();
                    }
                }
                Some(Answer::Cells(cells)) => self.write_plan(queue, &cells),
                Some(Answer::Done(serial)) => {
                    self.idle |= serial == self.serial;
                    self.carried &= !self.idle;
                }
                None => break,
            }
        }
        for n in 0..self.fading.len() {
            let Some(time) = self.fading[n] else { continue };
            let step = if settle { 1. } else { 1. - (-dt / time).exp() };
            let mut far = 0f32;
            for (now, goal) in self.shown[n].iter_mut().zip(&self.wanted[n]) {
                for (a, b) in now.iter_mut().zip(goal) {
                    *a += (*b - *a) * step;
                    far = far.max((*b - *a).abs().max_element());
                }
            }
            if far < 0.0015 {
                self.shown[n].clone_from(&self.wanted[n]);
                self.fading[n] = None;
            }
            self.write_field(queue, n);
            let mean: Vec3 = self.shown[n].iter().map(|p| p[0]).sum();
            self.table[n].heart[3] = (mean / self.shown[n].len() as f32)
                .dot(vec3(0.2126, 0.7152, 0.0722))
                .max(1e-4);
            table_changed = true;
        }
        if !street_still || settle {
            let goal = self.street_layer as f32;
            let step = if settle { 1. } else { dt / 0.4 };
            let next = blend + (goal - blend).clamp(-step, step);
            table_changed |= next != blend;
            self.table[0].density[3] = next;
        }
        if table_changed {
            queue.write_buffer(&self.slots, 0, bytemuck::cast_slice(&self.table));
        }
        self.ready = true;
    }

    fn write_field(&self, queue: &Queue, n: usize) {
        let block = &self.world.blocks[n];
        let [w, h, d] = block.dims;
        for (channel, texture) in self.textures.iter().enumerate() {
            // A textura guarda X, Z e altura. A sonda guarda X, altura e Z.
            let mut texels = Vec::with_capacity(block.len());
            for y in 0..h {
                for z in 0..d {
                    for x in 0..w {
                        let probe = &self.shown[n][x + w * (y + h * z)];
                        texels.push(probe.map(|c| half(c[channel])));
                    }
                }
            }
            queue.write_texture(
                TexelCopyTextureInfo {
                    texture,
                    mip_level: 0,
                    origin: Origin3d {
                        x: block.page[0] as u32,
                        y: block.page[1] as u32,
                        z: 0,
                    },
                    aspect: TextureAspect::All,
                },
                bytemuck::cast_slice(&texels),
                TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(8 * w as u32),
                    rows_per_image: Some(d as u32),
                },
                Extent3d {
                    width: w as u32,
                    height: d as u32,
                    depth_or_array_layers: h as u32,
                },
            );
        }
    }

    fn write_cube(&self, queue: &Queue, layer: usize, mips: &[Vec<Vec4>]) {
        for (mip, texels) in mips.iter().enumerate() {
            let side = (SIDE >> mip) as u32;
            let data: Vec<[u16; 4]> = texels.iter().map(|t| t.to_array().map(half)).collect();
            queue.write_texture(
                TexelCopyTextureInfo {
                    texture: &self.mirror_texture,
                    mip_level: mip as u32,
                    origin: Origin3d {
                        x: 0,
                        y: 0,
                        z: 6 * layer as u32,
                    },
                    aspect: TextureAspect::All,
                },
                bytemuck::cast_slice(&data),
                TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(8 * side),
                    rows_per_image: Some(side),
                },
                Extent3d {
                    width: side,
                    height: side,
                    depth_or_array_layers: 6,
                },
            );
        }
    }

    fn write_plan(&self, queue: &Queue, cells: &[[u8; 4]]) {
        queue.write_texture(
            self.plan_texture.as_image_copy(),
            bytemuck::cast_slice(cells),
            TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(4 * self.plan_texture.width()),
                rows_per_image: None,
            },
            self.plan_texture.size(),
        );
    }
}

#[cfg(feature = "checks")]
#[cfg_attr(not(test), allow(dead_code, unused_imports))]
pub mod tests {
    use super::*;
    use crate::mesh::Mesh;

    /// Caixa oca de 5 × 5 × 2,7 m, com ou sem uma janela na parede norte.
    fn solver(window: bool, lamp: bool) -> Solver {
        let mut m = Mesh::default();
        let mut wall = |c: Vec3, s: Vec3| m.cuboid(c, s, 0xcccccc, 0.);
        wall(vec3(0., -0.1, 0.), vec3(5.4, 0.2, 5.4));
        wall(vec3(0., 2.8, 0.), vec3(5.4, 0.2, 5.4));
        wall(vec3(-2.6, 1.35, 0.), vec3(0.2, 2.7, 5.4));
        wall(vec3(2.6, 1.35, 0.), vec3(0.2, 2.7, 5.4));
        wall(vec3(0., 1.35, 2.6), vec3(5.4, 2.7, 0.2));
        if window {
            wall(vec3(0., 0.5, -2.6), vec3(5.4, 1., 0.2));
            wall(vec3(0., 2.35, -2.6), vec3(5.4, 0.7, 0.2));
            wall(vec3(-1.7, 1.5, -2.6), vec3(2., 1., 0.2));
            wall(vec3(1.7, 1.5, -2.6), vec3(2., 1., 0.2));
        } else {
            wall(vec3(0., 1.35, -2.6), vec3(5.4, 2.7, 0.2));
        }
        let tree = solid(&m.0);
        let plan = Plan::new(&Area::default(), &tree, &Tree::default(), 4, BLOCKS - 1);
        assert_eq!(plan.rooms.len(), 1);
        assert_eq!(plan.owner(vec3(0., 1., 0.)), 1);
        assert_eq!(plan.owner(vec3(0., 1., -4.)), 0);
        assert_eq!(plan.owner(vec3(0., 4., 0.)), 0);
        let block = |lo: Vec3, hi: Vec3, dims: [usize; 3]| Block {
            origin: lo,
            step: (hi - lo)
                / vec3(
                    dims[0] as f32 - 1.,
                    dims[1] as f32 - 1.,
                    dims[2] as f32 - 1.,
                ),
            dims,
            page: [0, 0],
            lo,
            hi,
            heart: Vec3::ZERO,
        };
        let blocks = vec![
            block(vec3(-9., 0.5, -9.), vec3(9., 7., 9.), [4, 4, 4]),
            block(vec3(-2.3, 0.2, -2.3), vec3(2.3, 2.5, 2.3), [6, 4, 6]),
        ];
        let fields = blocks
            .iter()
            .map(|b| vec![Probe::default(); b.len()])
            .collect();
        Solver {
            world: Arc::new(World {
                tree,
                plan,
                blocks,
                dome: crate::materials::dome(&crate::materials::own()).unwrap(),
            }),
            movable: Tree::default(),
            light: Light {
                direction: vec3(0., 0.4, -1.).normalize(),
                // Encoberto: só o céu entra, sem mancha de sol.
                climate: [1., 1., 0., 1.],
                direct: Vec3::ZERO,
                horizon: Vec3::ONE,
                lamp: lamp.then_some(vec3(0., 2.4, 0.)),
            },
            fields,
            workers: 4,
        }
    }

    fn at(s: &Solver, p: Vec3, n: Vec3) -> f32 {
        s.world.blocks[1].irradiance(&s.fields[1], p, n).y
    }

    #[test]
    fn closed_room_without_a_lamp_is_dark_and_a_lamp_bounces() {
        let mut dark = solver(false, false);
        dark.room(1);
        assert!(at(&dark, Vec3::Y, Vec3::Y) < 1e-3);
        let mut lit = solver(false, true);
        lit.room(1);
        // A lâmpada não alcança o teto. Só o rebote do piso o clareia.
        let ceiling = at(&lit, vec3(0., 2.7, 0.), Vec3::NEG_Y);
        assert!((0.1..3.).contains(&ceiling), "{ceiling}");
    }

    #[test]
    fn window_light_falls_off_toward_the_back_of_the_room() {
        let mut room = solver(true, false);
        room.room(1);
        let near = at(&room, vec3(0., 0., -1.6), Vec3::Y);
        let far = at(&room, vec3(0., 0., 2.), Vec3::Y);
        assert!(near > far * 1.3 && far > 0.001, "{near} {far}");
        // A parede da frente encara a janela e recebe mais que a da própria janela.
        let facing = at(&room, vec3(0., 1.5, 2.5), Vec3::NEG_Z);
        let beside = at(&room, vec3(0.9, 1.5, -2.5), Vec3::Z);
        assert!(facing > beside, "{facing} {beside}");
    }

    /// Onde procurar a luz do meio-dia numa rua: cada par são as pontas de uma linha.
    #[cfg(feature = "checks")]
    pub struct Street {
        /// Rente ao asfalto, passando por sol e por copa.
        pub road: [Vec3; 2],
        /// Diante de uma fachada virada para +Z, debaixo de uma varanda.
        pub porch: [Vec3; 2],
        /// Na rua, dentro de casa e num corredor, na altura do olho.
        pub places: [Vec3; 3],
    }

    /// Numa rua de cidade pequena às duas da tarde, o asfalto sob a árvore fica de 2,6 a
    /// 3,8 pontos abaixo do sol na foto, e a parede clara da varanda, 2,3. A regra do sol
    /// 16 dá três pontos para a sombra aberta. A curva da câmera alarga essa distância, e
    /// na luz ela vai de 1,9 a 3,1.
    #[cfg(feature = "checks")]
    pub fn noon_shade_keeps_its_light_and_night_is_dark(
        mut mesh: Mesh,
        area: &Area,
        street: &Street,
    ) {
        let post = crate::post::Post::new();
        let (device, queue) = (&post.device, &post.queue);
        let pieces = crate::pieces::Pieces::new(mesh.kits());
        let city = mesh.0.iter().copied().chain(pieces.shells());
        let (panes, whole): (Vec<_>, Vec<_>) = city.partition(Vertex::is_glass);
        let mut indirect = Indirect::new(
            device,
            queue,
            (
                area,
                crate::materials::dome(&crate::materials::own()).unwrap(),
            ),
            &whole,
            &panes,
        );
        let light = clear(720., 1.);
        indirect.update(queue, light, street.places[0], None, 0., true);
        let luma = |c: Vec3| c.dot(vec3(0.2126, 0.7152, 0.0722));
        let tree = &indirect.world.tree;
        let shaded = |p: Vec3| tree.hit(p, light.direction, 160., true).is_some();
        let around = |p, n| luma(indirect.world.blocks[0].irradiance(&indirect.shown[0], p, n));
        let mean = |all: Vec<f32>| {
            assert!(all.len() > 4, "{}", all.len());
            all.iter().sum::<f32>() / all.len() as f32
        };
        let along = |[from, to]: [Vec3; 2]| (0..60).map(move |i| from.lerp(to, i as f32 / 59.));
        // O asfalto ao sol, com o céu inteiro, é a régua das outras.
        let road: Vec<_> = along(street.road).filter(|p| !shaded(*p)).collect();
        let sun = luma(light.direct) * SUN * light.direction.y;
        let open = mean(road.iter().map(|p| sun + around(*p, Vec3::Y)).collect());
        // Sob a copa o chão perde o sol e guarda o que as sondas trazem.
        let canopy = mean(road.iter().map(|p| around(*p, Vec3::Y)).collect());
        // A fachada debaixo da varanda, e o piso à frente dela.
        let front: Vec<_> = along(street.porch)
            .filter_map(|from| {
                let (far, face) = tree.hit(from, Vec3::NEG_Z, 2., false)?;
                let p = from - Vec3::Z * (far - 0.01);
                (face.normal().z.abs() > 0.9 && shaded(p)).then_some(p)
            })
            .collect();
        let facade = mean(front.iter().map(|p| around(*p, Vec3::Z)).collect());
        let porch = front.iter().map(|p| *p + Vec3::Z * 0.6 - Vec3::Y * 1.2);
        let floor: Vec<_> = porch.collect();
        let porch = mean(floor.iter().map(|p| around(*p, Vec3::Y)).collect());
        // O piso sob a varanda só vê o céu de lado, e a foto não o mostra. O juiz dele é o
        // cálculo raio a raio a partir do próprio ponto, sem ler das sondas ali.
        let judge = Solver {
            world: indirect.world.clone(),
            movable: Tree::default(),
            light,
            fields: indirect.shown.clone(),
            workers: 1,
        };
        let dirs = sphere(1024);
        let traced = |p: Vec3, n: Vec3| {
            let seen = |d: &Vec3| luma(judge.radiance(&judge.look(p + n * 0.02, *d)));
            let sum: f32 = dirs.iter().map(|d| d.dot(n).max(0.) * seen(d)).sum();
            sum * 4. / dirs.len() as f32
        };
        let rays = [
            mean(front.iter().map(|p| traced(*p, Vec3::Z)).collect()),
            mean(floor.iter().map(|p| traced(*p, Vec3::Y)).collect()),
            mean(road.iter().map(|p| traced(*p, Vec3::Y)).collect()),
        ]
        .map(|light| (light / open).log2());
        let stops = [facade, porch, canopy].map(|light| (light / open).log2());
        // O cartão cinza ao sol sai no meio da escala, como num fotômetro de mão.
        let greys = [open, facade, porch, canopy].map(|light| light * 0.18);
        let tones = post.developed(&greys, -open.log2());
        eprintln!(
            "fachada, varanda e copa: {stops:.2?} pontos, {rays:.2?} raio a raio; ao sol e nelas: {tones:?}"
        );
        for stop in [stops[0], stops[2]] {
            assert!((-3.1..=-1.9).contains(&stop), "{stops:?}");
        }
        for (probe, ray) in stops.iter().zip(rays) {
            assert!((probe - ray).abs() < 0.5, "{stops:?} {rays:?}");
        }
        assert!((118. ..=140.).contains(&tones[0]), "{tones:?}");
        for tone in &tones[1..] {
            assert!((30. ..=75.).contains(tone), "{tones:?}");
        }
        // Onde a lanterna fecha o olho: em todo lugar à noite, em nenhum de dia.
        let places = street.places;
        let mut dark = |minute, daylight| {
            let light = clear(minute, daylight);
            indirect.update(queue, light, places[0], None, 0., true);
            let seen = places.map(|p| indirect.darkness(p));
            eprintln!("{minute} min, rua, casa e corredor: escuro {seen:.2?}");
            seen
        };
        assert_eq!(dark(720., 1.), [0.; 3]);
        assert_eq!(dark(1090., 0.45), [0.; 3]);
        assert_eq!(dark(1380., 0.04), [1.; 3]);
    }

    fn clear(minute: f32, daylight: f32) -> Light {
        let sky = crate::Weather {
            minute,
            daylight,
            ..Default::default()
        }
        .sky();
        let [climate, direct, horizon] = sky.colors.map(glam::Vec4::from);
        Light {
            direction: sky.direction,
            climate: climate.to_array(),
            direct: direct.truncate(),
            horizon: horizon.truncate(),
            lamp: None,
        }
    }

    #[test]
    fn a_leap_leaves_nothing_of_the_old_light() {
        let [day, night] = [clear(780., 1.), clear(1380., 0.04)];
        let solve = |lights: &[Light], by: Vec3| {
            let mut solver = solver(true, false);
            let street = &mut Arc::get_mut(&mut solver.world).unwrap().blocks[0];
            let last = vec3(103., 3., 43.);
            street.step = vec3(18., 6.5, 18.) / last;
            street.dims = [104, LAYERS, 44];
            solver.fields[0] = vec![Probe::default(); street.len()];
            let mut worker = Worker {
                solver,
                eye: Vec3::ZERO,
                serial: 0,
                dirty_cells: true,
                solved: vec![None; 2],
                contents: vec![Contents::default(); 2],
                street: None,
                rows: Vec::new(),
                row_light: None,
                pass: 0,
                mirror: None,
                mirror_layer: 1,
            };
            let (out, _answers) = channel();
            let mut before = None::<Light>;
            for light in lights {
                worker.receive(Order {
                    light: *light,
                    eye: Vec3::ZERO,
                    movable: None,
                    serial: 0,
                    urgent: true,
                    carry: before
                        .replace(*light)
                        .filter(|old| old.leaps(light))
                        .map(|_| by),
                });
                while worker.step(&out) {}
            }
            worker.solver.fields
        };
        let right = solve(&[night], Vec3::ZERO);
        assert!(solve(&[day, night], Vec3::ZERO) == right);
        let dome = crate::materials::dome(&crate::materials::own()).unwrap();
        let by = night.ground(&dome) / day.ground(&dome).max(Vec3::splat(1e-4));
        assert!(by.max_element() < 0.2, "{by}");
        for (carried, right) in solve(&[day, night], by).iter().zip(&right) {
            let sum = |f: &[Probe]| f.iter().map(|p| p[0].element_sum()).sum::<f32>();
            let (carried, right) = (sum(carried), sum(right));
            assert!((carried - right).abs() < right * 0.05, "{carried} {right}");
        }
        // O sono a 32 vezes anda menos de dois minutos por quadro, também quando o sol
        // dá lugar à lua.
        for minute in 0..720 {
            let minute = minute as f32 * 2.;
            assert!(
                !clear(minute, 0.5).leaps(&clear(minute + 2., 0.5)),
                "{minute}"
            );
        }
    }

    #[test]
    fn uniform_light_reconstructs_exactly_and_halves_match() {
        let probe = [Vec3::splat(0.4), Vec3::ZERO, Vec3::ZERO, Vec3::ZERO];
        assert!((irradiance(&probe, Vec3::X).x - 0.4).abs() < 1e-5);
        for (x, bits) in [
            (1., 0x3c00),
            (-2., 0xc000),
            (0.5, 0x3800),
            (65504., 0x7bff),
            (0., 0),
        ] {
            assert_eq!(half(x), bits, "{x}");
        }
    }

    #[test]
    fn cube_texels_read_back_from_their_own_direction() {
        let texels: Vec<_> = (0..6 * 64).map(|i| Vec4::splat(i as f32)).collect();
        for i in 0..6 * 64 {
            let dir = cube_dir(i / 64, i % 8, i / 8 % 8, 8);
            assert_eq!(cube_read(&texels, 8, dir).x, i as f32);
        }
    }

    /// A planta que a engine tira da geometria de um mundo.
    #[cfg(feature = "checks")]
    pub struct Rooms {
        plan: Plan,
        cells: Vec<[u8; 4]>,
        area: Area,
    }

    #[cfg(feature = "checks")]
    impl Rooms {
        pub fn new(mesh: &Mesh, area: Area) -> Self {
            let (panes, still): (Vec<_>, Vec<_>) =
                mesh.0.iter().copied().partition(Vertex::is_glass);
            let tree = solid(&still);
            let plan = Plan::new(&area, &tree, &solid(&panes), 8, BLOCKS - 1);
            let cells = plan.cells(&tree, &Tree::default());
            Self { plan, cells, area }
        }

        /// O cômodo de um ponto. Zero é a rua.
        pub fn owner(&self, p: Vec3) -> usize {
            self.plan.owner(p)
        }

        /// Os lados do cômodo `id`.
        pub fn size(&self, id: usize) -> Vec3 {
            let room = &self.plan.rooms[id - 1];
            room.hi - room.lo
        }

        /// Quanto a luz do outro lado de um vão entra na célula, de 0 a 255.
        pub fn mix(&self, x: f32, z: f32) -> u8 {
            let [a, b] = self.area.corner;
            let at = |v: f32| (v / crate::area::CELL) as usize;
            self.cells[at(z - b) * self.area.cells()[0] + at(x - a)][2]
        }
    }
}
