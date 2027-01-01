//! Corpos rígidos soltos: caixas que caem, batem, tombam, empilham e param.
//!
//! Impulsos sequenciais em subpassos fixos, sem estado entre chamadas: mesma entrada, mesma
//! saída. O centro do corpo é varrido contra os sólidos a cada subpasso, então nem o mais rápido
//! passa para o outro lado de um vidro de 2 cm.

use crate::math::{Quat, Vec3};

use crate::{Obb, ray_vs_obb};

pub const GRAVITY: f32 = 9.81;
const SUBSTEPS: usize = 10;
const ITERATIONS: usize = 10;
/// Contato que continua de um subpasso para o outro: deslocamento máximo do ponto (m) e parte do
/// impulso reaproveitada.
const SAME_POINT: f32 = 0.01;
const CARRY_OVER: f32 = 0.9;
/// Contato já vale a esta distância, para o apoio não piscar entre um subpasso e outro.
const MARGIN: f32 = 2e-3;
/// Interpenetração tolerada: corrigir até zero faria o apoio tremer.
const SLOP: f32 = 5e-4;
const PUSH_OUT: f32 = 0.3;
/// Maior correção de posição por subpasso: quem nasce encaixado sai devagar, sem estourar.
const MAX_PUSH_OUT: f32 = 0.01;
/// Abaixo desta aproximação (m/s) não há quique.
const BOUNCE_SPEED: f32 = 0.5;
/// Batida que acorda quem está parado, em m/s.
const WAKE_SPEED: f32 = 0.35;
const MAX_SPEED: f32 = 40.0;
const MAX_SPIN: f32 = 30.0;
const SPIN_DAMPING: f32 = 0.6;
/// Papel e chave têm milímetros: o contato usa ao menos esta meia espessura.
pub const MIN_HALF_EXTENT: f32 = 0.008;
/// Face quase deitada assenta reta (seno do ângulo).
const FLAT_SINE: f32 = 0.12;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Surface {
    pub friction: f32,
    pub restitution: f32,
    /// Resistência ao rolamento: fração do peso que freia quem rola.
    pub rolling: f32,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Solid {
    pub obb: Obb,
    pub surface: Surface,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RigidBody {
    pub center: Vec3,
    pub rotation: Quat,
    pub half_extents: Vec3,
    /// Eixo local (0 a 2) de quem é cilindro; as outras duas meias dimensões são o raio.
    pub round: Option<usize>,
    pub velocity: Vec3,
    /// Velocidade angular, em rad/s.
    pub spin: Vec3,
    pub mass_kg: f32,
    pub surface: Surface,
    /// Parado: apoia os outros sem se mexer, até levar uma batida.
    pub asleep: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Against {
    Floor,
    Solid(usize),
    Body(usize),
}

/// O que aconteceu com um corpo no passo.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Outcome {
    /// Batida mais forte: contra o quê, a que velocidade (m/s) na normal, e a velocidade antes.
    pub hit: Option<(Against, f32, Vec3)>,
    /// Apoio mais alto por baixo, no último subpasso.
    pub support: Option<Against>,
}

impl RigidBody {
    pub fn obb(&self) -> Obb {
        let h = self.half_extents;
        Obb {
            center: self.center,
            half_extents: Vec3::new(
                h.x.max(MIN_HALF_EXTENT),
                h.y.max(MIN_HALF_EXTENT),
                h.z.max(MIN_HALF_EXTENT),
            ),
            rotation: self.rotation,
        }
    }

    fn shape(&self) -> Shape {
        Shape::new(&self.obb(), self.round)
    }

    /// Meia altura do volume, na vertical.
    pub fn half_height(&self) -> f32 {
        self.shape().reach(Vec3::UP)
    }

    /// Resistência do ar por metro percorrido: folha plana, chave inglesa mal sente.
    fn drag(&self) -> f32 {
        let h = self.half_extents;
        let area = 2.0 * (h.x * h.y + h.y * h.z + h.z * h.x);
        0.5 * 1.2 * 1.1 * area / self.mass_kg
    }

    /// Inverso da inércia aplicado a `v`, em coordenadas de mundo.
    fn turn(&self, v: Vec3) -> Vec3 {
        let h = self.obb().half_extents;
        let k = 3.0 / self.mass_kg;
        let l = self.rotation.conjugate().rotate(v);
        if let Some(axis) = self.round {
            let e = [h.x, h.y, h.z];
            let r2 = e[(axis + 1) % 3] * e[(axis + 1) % 3];
            let across = k / (0.75 * r2 + e[axis] * e[axis]);
            let mut turned = l * across;
            match axis {
                0 => turned.x = l.x * 2.0 / (self.mass_kg * r2),
                1 => turned.y = l.y * 2.0 / (self.mass_kg * r2),
                _ => turned.z = l.z * 2.0 / (self.mass_kg * r2),
            }
            return self.rotation.rotate(turned);
        }
        self.rotation.rotate(Vec3::new(
            l.x * k / (h.y * h.y + h.z * h.z),
            l.y * k / (h.x * h.x + h.z * h.z),
            l.z * k / (h.x * h.x + h.y * h.y),
        ))
    }

    fn velocity_at(&self, r: Vec3) -> Vec3 {
        self.velocity + self.spin.cross(r)
    }
}

fn axes(o: &Obb) -> [Vec3; 3] {
    [
        o.rotation.rotate(Vec3::new(1.0, 0.0, 0.0)),
        o.rotation.rotate(Vec3::UP),
        o.rotation.rotate(Vec3::new(0.0, 0.0, 1.0)),
    ]
}

fn halves(o: &Obb) -> [f32; 3] {
    [o.half_extents.x, o.half_extents.y, o.half_extents.z]
}

fn reach_along(frame: &[Vec3; 3], h: &[f32; 3], axis: Vec3) -> f32 {
    (0..3).map(|i| h[i] * frame[i].dot(axis).abs()).sum()
}

/// Meia altura do volume, na vertical.
pub fn half_height(o: &Obb) -> f32 {
    reach_along(&axes(o), &halves(o), Vec3::UP)
}

/// Deitado abaixo deste cosseno, o cilindro encosta pelo lado; acima, pela tampa.
const ON_SIDE: f32 = 0.5;
/// Ponto na quina do outro volume ainda conta como sobre ele, em metros.
const RIM_SLACK: f32 = 5e-3;
const CLOSEST_ITERATIONS: usize = 12;
const D: f32 = std::f32::consts::FRAC_1_SQRT_2;
const OCTAGON: [(f32, f32); 8] = [
    (1.0, 0.0),
    (D, D),
    (0.0, 1.0),
    (-D, D),
    (-1.0, 0.0),
    (-D, -D),
    (0.0, -1.0),
    (D, -D),
];

/// Caixa ou cilindro no mundo.
#[derive(Clone, Copy)]
struct Shape {
    center: Vec3,
    frame: [Vec3; 3],
    half: [f32; 3],
    round: Option<usize>,
}

impl Shape {
    fn new(o: &Obb, round: Option<usize>) -> Self {
        Self {
            center: o.center,
            frame: axes(o),
            half: halves(o),
            round,
        }
    }

    /// Eixo, meia altura e raio.
    fn cylinder(&self) -> Option<(Vec3, f32, f32)> {
        self.round
            .map(|k| (self.frame[k], self.half[k], self.half[(k + 1) % 3]))
    }

    fn reach(&self, u: Vec3) -> f32 {
        match self.cylinder() {
            Some((axis, h, r)) => {
                let c = axis.dot(u);
                h * c.abs() + r * (1.0 - c * c).max(0.0).sqrt()
            }
            None => reach_along(&self.frame, &self.half, u),
        }
    }

    /// Meias dimensões da caixa alinhada aos eixos que contém o volume.
    fn bounds(&self) -> Vec3 {
        Vec3::new(
            self.reach(Vec3::new(1.0, 0.0, 0.0)),
            self.reach(Vec3::UP),
            self.reach(Vec3::new(0.0, 0.0, 1.0)),
        )
    }

    fn closest(&self, p: Vec3) -> Vec3 {
        let d = p - self.center;
        let Some((axis, h, r)) = self.cylinder() else {
            return (0..3).fold(self.center, |at, k| {
                let along = d.dot(self.frame[k]).clamp(-self.half[k], self.half[k]);
                at + self.frame[k] * along
            });
        };
        let along = d.dot(axis);
        let out = d - axis * along;
        let away = out.length();
        let out = if away > r { out * (r / away) } else { out };
        self.center + axis * along.clamp(-h, h) + out
    }

    /// Contorno do cilindro que olha para `-n`: a linha de apoio de quem está deitado, ou a
    /// borda da tampa.
    fn rim(&self, (axis, h, r): (Vec3, f32, f32), n: Vec3) -> Vec<Vec3> {
        let c = axis.dot(n);
        let out = axis * c - n;
        let slope = out.length();
        if c.abs() < ON_SIDE {
            let line = self.center + out * (r / slope);
            return vec![line - axis * h, line + axis * h];
        }
        let k = self.round.expect("cilindro");
        // Quase plana a tampa, a direção mais baixa não é estável: vale a do corpo.
        let u = if slope > 0.02 {
            out * (1.0 / slope)
        } else {
            self.frame[(k + 1) % 3]
        };
        let v = axis.cross(u);
        let cap = self.center - axis * (h * c.signum());
        OCTAGON
            .iter()
            .map(|(x, y)| cap + u * (r * x) + v * (r * y))
            .collect()
    }
}

/// Recorta um polígono (ou segmento) pelas faces laterais de `r`, menos as do eixo `skip`.
fn clip(mut polygon: Vec<Vec3>, r: &Shape, skip: usize, slack: f32) -> Vec<Vec3> {
    for k in (0..3).filter(|k| *k != skip) {
        for sign in [1.0, -1.0] {
            let plane = r.frame[k] * sign;
            let inside = |v: Vec3| r.half[k] + slack - (v - r.center).dot(plane);
            let mut kept = Vec::with_capacity(polygon.len() + 2);
            for (i, &from) in polygon.iter().enumerate() {
                let to = polygon[(i + 1) % polygon.len()];
                let (df, dt) = (inside(from), inside(to));
                if df >= 0.0 {
                    kept.push(from);
                }
                if (df >= 0.0) != (dt >= 0.0) {
                    kept.push(from + (to - from) * (df / (df - dt)));
                }
            }
            polygon = kept;
        }
    }
    polygon
}

/// `manifold` com ao menos um cilindro.
fn round_manifold(a: &Shape, b: &Shape) -> Option<(Vec3, Vec<(Vec3, f32)>)> {
    let Some(cylinder) = a.cylinder() else {
        let (n, points) = round_manifold(b, a)?;
        return Some((-n, points));
    };
    let axis = cylinder.0;
    // Pontos mais próximos, por projeções alternadas. Separados, dão a normal exata.
    let mut p = a.closest(b.center);
    let mut q = b.closest(p);
    for _ in 0..CLOSEST_ITERATIONS {
        p = a.closest(q);
        q = b.closest(p);
    }
    let d = a.center - b.center;
    let mut best: Option<(f32, Vec3)> = None;
    let mut consider = |u: Vec3| {
        let long = u.length();
        if long < 0.05 {
            return true;
        }
        let u = u * (1.0 / long);
        let u = if d.dot(u) < 0.0 { -u } else { u };
        let s = d.dot(u) - a.reach(u) - b.reach(u);
        // Folga para não alternar entre direções equivalentes.
        if best.is_none_or(|(most, _)| s > most + 1e-4) {
            best = Some((s, u));
        }
        s <= MARGIN
    };
    let gap = p.distance(q);
    let to_axis = |c: Vec3| {
        let r = c - a.center;
        r - axis * r.dot(axis)
    };
    let mut touching = consider(axis);
    match b.cylinder() {
        Some((other, h, _)) => {
            touching = touching && consider(other) && consider(axis.cross(other));
            // Do eixo de um ao ponto mais próximo no eixo do outro.
            let k = axis.dot(other);
            let along = if 1.0 - k * k < 1e-3 {
                0.0
            } else {
                ((d.dot(other) - k * d.dot(axis)) / (1.0 - k * k)).clamp(-h, h)
            };
            touching = touching && consider(to_axis(b.center + other * along));
        }
        None => {
            for f in b.frame {
                touching = touching && consider(f) && consider(axis.cross(f));
            }
        }
    }
    // Lado do cilindro contra a quina mais próxima.
    touching = touching && consider(to_axis(q));
    if gap > 1e-5 {
        touching = touching && consider((p - q) * (1.0 / gap));
    }
    if !touching {
        return None;
    }
    let (s, n) = best?;
    // Um cilindro como apoio é a caixa que tem uma face virada para o contato.
    let mut support = *b;
    if let (Some(k), Some((other, ..))) = (b.round, b.cylinder()) {
        let out = n - other * n.dot(other);
        if out.length() > 0.1 {
            support.frame[(k + 1) % 3] = out.normalized();
            support.frame[(k + 2) % 3] = other.cross(out.normalized());
        }
    }
    let facing = (0..3)
        .max_by(|x, y| {
            let along = |k: usize| support.frame[k].dot(n).abs();
            along(*x).total_cmp(&along(*y))
        })
        .expect("três eixos");
    let top = b.reach(n);
    let mut points: Vec<(Vec3, f32)> = Vec::new();
    for v in clip(a.rim(cylinder, n), &support, facing, RIM_SLACK) {
        let depth = top - (v - b.center).dot(n);
        if depth > -MARGIN && points.iter().all(|(o, _)| o.distance(v) > 1e-3) {
            points.push((v, depth));
        }
    }
    if points.is_empty() {
        points.push((q, -s));
    }
    Some((n, points))
}

/// Caixas alinhadas (centro e meias dimensões) a menos da margem de contato.
fn overlap(a: (Vec3, Vec3), b: (Vec3, Vec3)) -> bool {
    near(a.0, a.1 + b.1, b.0, MARGIN)
}

/// `o` cabe a menos de `reach` do ponto, por eixo.
fn near(o_center: Vec3, o_bounds: Vec3, p: Vec3, reach: f32) -> bool {
    let d = o_center - p;
    d.x.abs() <= o_bounds.x + reach
        && d.y.abs() <= o_bounds.y + reach
        && d.z.abs() <= o_bounds.z + reach
}

fn touching(
    a: (&Obb, Option<usize>),
    b: (&Obb, Option<usize>),
) -> Option<(Vec3, Vec<(Vec3, f32)>)> {
    if a.1.is_none() && b.1.is_none() {
        return manifold(a.0, b.0);
    }
    round_manifold(&Shape::new(a.0, a.1), &Shape::new(b.0, b.1))
}

/// Contato entre duas caixas: normal de `b` para `a` e pontos com a profundidade de cada um
/// (negativa enquanto falta encostar).
fn manifold(a: &Obb, b: &Obb) -> Option<(Vec3, Vec<(Vec3, f32)>)> {
    let (fa, fb) = (axes(a), axes(b));
    let (ha, hb) = (halves(a), halves(b));
    let d = a.center - b.center;
    let gap =
        |axis: Vec3| d.dot(axis).abs() - reach_along(&fa, &ha, axis) - reach_along(&fb, &hb, axis);
    // (separação, eixo, face de `a`?, índice)
    let mut face = (f32::NEG_INFINITY, Vec3::UP, false, 0);
    for (of_a, frame) in [(false, &fb), (true, &fa)] {
        for (i, axis) in frame.iter().enumerate() {
            let s = gap(*axis);
            if s > MARGIN {
                return None;
            }
            // Folga para não alternar entre faces equivalentes.
            if s > face.0 + 1e-4 {
                face = (s, *axis, of_a, i);
            }
        }
    }
    let mut edge: Option<(f32, Vec3, usize, usize)> = None;
    for (i, x) in fa.iter().enumerate() {
        for (j, y) in fb.iter().enumerate() {
            let c = x.cross(*y);
            // Quase paralelas: as faces já separam, e o ponto entre as arestas é indefinido.
            if c.length() < 0.05 {
                continue;
            }
            let c = c.normalized();
            let s = gap(c);
            if s > MARGIN {
                return None;
            }
            if edge.is_none_or(|(least, ..)| s > least) {
                edge = Some((s, c, i, j));
            }
        }
    }
    let toward_a = |axis: Vec3| if d.dot(axis) < 0.0 { -axis } else { axis };
    if let Some((s, axis, i, j)) = edge
        && s > face.0 + 1e-3
    {
        let n = toward_a(axis);
        let corner = |o: &Obb, frame: &[Vec3; 3], h: &[f32; 3], skip: usize, dir: Vec3| {
            (0..3).filter(|k| *k != skip).fold(o.center, |p, k| {
                let side = if frame[k].dot(dir) < 0.0 { -h[k] } else { h[k] };
                p + frame[k] * side
            })
        };
        let pa = corner(a, &fa, &ha, i, -n);
        let pb = corner(b, &fb, &hb, j, n);
        // Pontos mais próximos entre as duas arestas.
        let (u, v, w) = (fa[i], fb[j], pa - pb);
        let k = u.dot(v);
        let den = 1.0 - k * k;
        let t = ((k * w.dot(v) - w.dot(u)) / den).clamp(-ha[i], ha[i]);
        let q = ((w.dot(v) - k * w.dot(u)) / den).clamp(-hb[j], hb[j]);
        let at = (pa + u * t + pb + v * q) * 0.5;
        return Some((n, vec![(at, -s)]));
    }
    let (_, axis, of_a, index) = face;
    let n = toward_a(axis);
    // `r` tem a face de referência; `o` entra nela.
    let (r, hr, o, fo, ho, out) = if of_a {
        (a, &ha, b, &fb, &hb, -n)
    } else {
        (b, &hb, a, &fa, &ha, n)
    };
    let facing = (0..3)
        .max_by(|x, y| {
            let (x, y) = (fo[*x].dot(out).abs(), fo[*y].dot(out).abs());
            x.total_cmp(&y)
        })
        .expect("três eixos");
    let side = if fo[facing].dot(out) > 0.0 { -1.0 } else { 1.0 };
    let (p, q) = ((facing + 1) % 3, (facing + 2) % 3);
    let middle = o.center + fo[facing] * (side * ho[facing]);
    let polygon: Vec<Vec3> = [(1.0, 1.0), (-1.0, 1.0), (-1.0, -1.0), (1.0, -1.0)]
        .iter()
        .map(|(s, t)| middle + fo[p] * (s * ho[p]) + fo[q] * (t * ho[q]))
        .collect();
    let points: Vec<(Vec3, f32)> = clip(polygon, &Shape::new(r, None), index, 0.0)
        .into_iter()
        .map(|v| (v, hr[index] - (v - r.center).dot(out)))
        .filter(|(_, depth)| *depth > -MARGIN)
        .collect();
    (!points.is_empty()).then_some((n, points))
}

/// Efeito de um impulso unitário numa direção sobre um corpo, calculado uma vez por contato.
#[derive(Clone, Copy)]
struct Lever {
    /// Momento por unidade de impulso.
    arm: Vec3,
    /// Giro ganho por unidade de impulso; zero em quem dorme.
    spin: Vec3,
    inv_mass: f32,
}

impl Lever {
    fn new(body: &RigidBody, r: Vec3, dir: Vec3) -> Self {
        let arm = r.cross(dir);
        if body.asleep {
            return Self {
                arm,
                spin: Vec3::ZERO,
                inv_mass: 0.0,
            };
        }
        Self {
            arm,
            spin: body.turn(arm),
            inv_mass: 1.0 / body.mass_kg,
        }
    }

    /// Quanto o ponto cede.
    fn give(&self) -> f32 {
        self.inv_mass + self.spin.dot(self.arm)
    }

    fn speed(&self, body: &RigidBody, dir: Vec3) -> f32 {
        body.velocity.dot(dir) + body.spin.dot(self.arm)
    }

    fn push(&self, body: &mut RigidBody, dir: Vec3, impulse: f32) {
        body.velocity = body.velocity + dir * (impulse * self.inv_mass);
        body.spin = body.spin + self.spin * impulse;
    }
}

struct Contact {
    a: usize,
    b: Option<usize>,
    against: Against,
    at: Vec3,
    /// Normal (de `b` para `a`) e duas tangentes.
    dirs: [Vec3; 3],
    levers: [(Lever, Option<Lever>); 3],
    /// Velocidade normal pretendida depois do contato.
    target: f32,
    friction: f32,
    rolling: f32,
    total: [f32; 3],
}

impl Contact {
    fn apply(&self, bodies: &mut [RigidBody], k: usize, impulse: f32) {
        let (a, b) = &self.levers[k];
        a.push(&mut bodies[self.a], self.dirs[k], impulse);
        if let (Some(j), Some(b)) = (self.b, b) {
            b.push(&mut bodies[j], self.dirs[k], -impulse);
        }
    }

    /// Quem rola perde giro com a carga que apoia.
    fn slow_rolling(&self, bodies: &mut [RigidBody]) {
        for i in std::iter::once(self.a).chain(self.b) {
            let b = &mut bodies[i];
            let Some((axis, _, r)) = b.shape().cylinder() else {
                continue;
            };
            if b.asleep || axis.dot(self.dirs[0]).abs() > ON_SIDE {
                continue;
            }
            let spin = b.spin.dot(axis);
            let brake = 2.0 * self.rolling * self.total[0] / (b.mass_kg * r);
            b.spin = b.spin - axis * spin.clamp(-brake, brake);
        }
    }

    fn solve(&mut self, bodies: &mut [RigidBody]) {
        // Atrito primeiro, com a carga já acumulada; a normal fecha a conta.
        for k in [1, 2, 0] {
            let (a, b) = &self.levers[k];
            let give = a.give() + b.as_ref().map_or(0.0, Lever::give);
            if give <= 0.0 {
                continue;
            }
            let dir = self.dirs[k];
            let mut v = a.speed(&bodies[self.a], dir);
            if let (Some(j), Some(b)) = (self.b, b) {
                v -= b.speed(&bodies[j], dir);
            }
            let before = self.total[k];
            self.total[k] = if k == 0 {
                (before + (self.target - v) / give).max(0.0)
            } else {
                let grip = self.friction * self.total[0];
                (before - v / give).clamp(-grip, grip)
            };
            self.apply(bodies, k, self.total[k] - before);
        }
    }
}

/// Avança `dt` segundos. `floor_y` é o plano do chão e `floors`, o piso sob cada corpo. Corpos com `asleep` só se mexem se
/// acordarem com uma batida, e voltam com `asleep == false`.
pub fn step_bodies(
    bodies: &mut [RigidBody],
    solids: &[Solid],
    floor_y: f32,
    floors: &[Surface],
    dt: f32,
) -> Vec<Outcome> {
    let h = dt / SUBSTEPS as f32;
    let mut outcomes = vec![
        Outcome {
            hit: None,
            support: None,
        };
        bodies.len()
    ];
    let boxes: Vec<Vec3> = solids
        .iter()
        .map(|s| Shape::new(&s.obb, None).bounds())
        .collect();
    // Um corpo ao alcance pode ser acordado e correr até o teto de velocidade do que o acordou;
    // a vizinhança cobre o passo inteiro.
    let fastest = bodies
        .iter()
        .map(|b| b.velocity.length())
        .fold(0.0, f32::max);
    let near_solids: Vec<Vec<usize>> = bodies
        .iter()
        .map(|b| {
            let speed = if b.asleep {
                fastest
            } else {
                b.velocity.length()
            };
            let reach = b.obb().half_extents.length() + (speed + 1.0) * dt * 1.5 + 0.05;
            (0..solids.len())
                .filter(|&s| near(solids[s].obb.center, boxes[s], b.center, reach))
                // Quem já está com o centro dentro (prateleira, embaixo do carro) não é expelido.
                .filter(|&s| !solids[s].obb.contains(b.center))
                .collect()
        })
        .collect();

    let mut previous: Vec<Contact> = Vec::new();
    let mut started = vec![0; bodies.len() + 1];
    for _ in 0..SUBSTEPS {
        for b in bodies.iter_mut().filter(|b| !b.asleep) {
            b.velocity.y -= GRAVITY * h;
            let speed = b.velocity.length();
            b.velocity = b.velocity * (1.0 / (1.0 + b.drag() * speed * h));
            b.spin = b.spin * (1.0 / (1.0 + SPIN_DAMPING * h));
            if speed > MAX_SPEED {
                b.velocity = b.velocity * (MAX_SPEED / speed);
            }
            let turning = b.spin.length();
            if turning > MAX_SPIN {
                b.spin = b.spin * (MAX_SPIN / turning);
            }
        }

        let mut contacts: Vec<Contact> = Vec::new();
        // Onde começam os contatos de cada corpo.
        let mut starts = Vec::with_capacity(bodies.len() + 1);
        // (corpo, contra quem, normal, maior profundidade)
        let mut pushes: Vec<(usize, Against, Vec3, f32)> = Vec::new();
        for o in &mut outcomes {
            o.support = None;
        }
        let spans: Vec<(Vec3, Vec3)> = bodies
            .iter()
            .map(|b| (b.center, b.shape().bounds()))
            .collect();
        for i in 0..bodies.len() {
            starts.push(contacts.len());
            let body = bodies[i];
            let obb = body.obb();
            let mut touch = |bodies: &mut [RigidBody],
                             against: Against,
                             n: Vec3,
                             points: Vec<(Vec3, f32)>,
                             surface: Surface| {
                let friction = (body.surface.friction * surface.friction).sqrt();
                let rolling = body.surface.rolling.max(surface.rolling);
                let bounce = (body.surface.restitution * surface.restitution).sqrt();
                let deepest = points.iter().map(|p| p.1).fold(f32::MIN, f32::max);
                pushes.push((i, against, n, deepest));
                let other = match against {
                    Against::Body(j) => Some(j),
                    _ => None,
                };
                let closing = |bodies: &[RigidBody], p: Vec3| {
                    let vb =
                        other.map_or(Vec3::ZERO, |j| bodies[j].velocity_at(p - bodies[j].center));
                    (bodies[i].velocity_at(p - bodies[i].center) - vb).dot(n)
                };
                let speed = points
                    .iter()
                    .map(|(p, _)| -closing(bodies, *p))
                    .fold(0.0, f32::max);
                if speed > WAKE_SPEED {
                    bodies[i].asleep = false;
                    if let Some(j) = other {
                        bodies[j].asleep = false;
                    }
                }
                for (who, facing) in
                    std::iter::once((i, against)).chain(other.map(|j| (j, Against::Body(i))))
                {
                    if speed > outcomes[who].hit.map_or(0.0, |h| h.1) {
                        outcomes[who].hit = Some((facing, speed, bodies[who].velocity));
                    }
                }
                if n.y > 0.7 {
                    outcomes[i].support = Some(against);
                } else if n.y < -0.7
                    && let Some(j) = other
                {
                    outcomes[j].support = Some(Against::Body(i));
                }
                let side = if n.y.abs() < 0.8 {
                    Vec3::UP
                } else {
                    Vec3::new(1.0, 0.0, 0.0)
                };
                let t1 = n.cross(side).normalized();
                let t2 = n.cross(t1);
                for (p, depth) in points {
                    let ra = p - bodies[i].center;
                    let rb = other.map_or(Vec3::ZERO, |j| p - bodies[j].center);
                    let dirs = [n, t1, t2];
                    let levers = dirs.map(|dir| {
                        (
                            Lever::new(&bodies[i], ra, dir),
                            other.map(|j| Lever::new(&bodies[j], rb, dir)),
                        )
                    });
                    let vn = closing(bodies, p);
                    contacts.push(Contact {
                        a: i,
                        b: other,
                        against,
                        at: p,
                        dirs,
                        levers,
                        target: if vn < -BOUNCE_SPEED {
                            -bounce * vn
                        } else {
                            // Falta encostar: pode chegar até a superfície neste subpasso.
                            depth.min(0.0) / h
                        },
                        friction,
                        rolling,
                        total: [0.0; 3],
                    });
                }
            };
            if !body.asleep {
                let shape = body.shape();
                if obb.center.y - shape.reach(Vec3::UP) < floor_y + MARGIN {
                    let (f, e) = (shape.frame, shape.half);
                    let corners = match shape.cylinder() {
                        Some(cylinder) => shape.rim(cylinder, Vec3::UP),
                        None => (0..8)
                            .map(|c| {
                                let s = |bit: usize| if c >> bit & 1 == 1 { 1.0 } else { -1.0 };
                                obb.center
                                    + f[0] * (s(0) * e[0])
                                    + f[1] * (s(1) * e[1])
                                    + f[2] * (s(2) * e[2])
                            })
                            .collect(),
                    };
                    let points: Vec<_> = corners
                        .into_iter()
                        .filter(|p| p.y < floor_y + MARGIN)
                        .map(|p| (p, floor_y - p.y))
                        .collect();
                    if !points.is_empty() {
                        touch(bodies, Against::Floor, Vec3::UP, points, floors[i]);
                    }
                }
                for &s in &near_solids[i] {
                    if !overlap((solids[s].obb.center, boxes[s]), spans[i]) {
                        continue;
                    }
                    if let Some((n, points)) = touching((&obb, body.round), (&solids[s].obb, None))
                    {
                        touch(bodies, Against::Solid(s), n, points, solids[s].surface);
                    }
                }
            }
            for j in i + 1..bodies.len() {
                let other = bodies[j];
                if body.asleep && other.asleep || !overlap(spans[i], spans[j]) {
                    continue;
                }
                if let Some((n, points)) = touching((&obb, body.round), (&other.obb(), other.round))
                {
                    touch(bodies, Against::Body(j), n, points, other.surface);
                }
            }
        }

        starts.push(contacts.len());

        // Impulsos do subpasso anterior como ponto de partida: sem isso uma pilha nunca sossega.
        for c in &mut contacts {
            let same = |o: &&Contact| {
                (o.a, o.against) == (c.a, c.against)
                    && o.dirs[0].dot(c.dirs[0]) > 0.99
                    && o.at.distance(c.at) < SAME_POINT
            };
            let Some(old) = previous[started[c.a]..started[c.a + 1]].iter().find(same) else {
                continue;
            };
            c.total = old.total.map(|t| t * CARRY_OVER);
            for k in 0..3 {
                c.apply(bodies, k, c.total[k]);
            }
        }
        for _ in 0..ITERATIONS {
            for c in &mut contacts {
                c.solve(bodies);
            }
        }
        for c in &contacts {
            c.slow_rolling(bodies);
        }

        previous = contacts;
        started = starts;

        let mut shift = vec![Vec3::ZERO; bodies.len()];
        for (i, against, n, depth) in pushes {
            let out = ((depth - SLOP) * PUSH_OUT).clamp(0.0, MAX_PUSH_OUT);
            match against {
                Against::Body(j) => {
                    let free = |b: &RigidBody| if b.asleep { 0.0 } else { 1.0 / b.mass_kg };
                    let (wi, wj) = (free(&bodies[i]), free(&bodies[j]));
                    if wi + wj > 0.0 {
                        shift[i] = shift[i] + n * (out * wi / (wi + wj));
                        shift[j] = shift[j] - n * (out * wj / (wi + wj));
                    }
                }
                _ => shift[i] = shift[i] + n * out,
            }
        }
        for (i, b) in bodies.iter_mut().enumerate().filter(|(_, b)| !b.asleep) {
            let path = b.velocity * h + shift[i];
            b.center = b.center + path * free_fraction(b.center, path, &near_solids[i], solids);
            b.center.y = b.center.y.max(floor_y + 1e-3);
            let w = b.spin * (0.5 * h);
            let q = b.rotation;
            let d = Quat {
                x: w.x,
                y: w.y,
                z: w.z,
                w: 0.0,
            } * q;
            b.rotation = Quat {
                x: q.x + d.x,
                y: q.y + d.y,
                z: q.z + d.z,
                w: q.w + d.w,
            }
            .normalized();
        }
    }
    outcomes
}

/// Parte do caminho que o centro anda antes de tocar um sólido.
fn free_fraction(from: Vec3, path: Vec3, near: &[usize], solids: &[Solid]) -> f32 {
    let length = path.length();
    if length <= f32::EPSILON {
        return 0.0;
    }
    let dir = path * (1.0 / length);
    let free = near
        .iter()
        .filter_map(|&s| ray_vs_obb(from, dir, length, &solids[s].obb))
        .map(|t| (t - 1e-3).max(0.0))
        .fold(length, f32::min);
    free / length
}

/// Pose de repouso sobre um apoio cujo topo está em `top`: a face quase deitada assenta reta e
/// encosta. Escorado em aresta, fica como está. Cilindro de lado só nivela o eixo, sem girar.
pub fn settle(body: &mut RigidBody, top: f32) {
    let shape = body.shape();
    let axis = match shape.cylinder() {
        Some((axis, ..)) if axis.y.abs() < ON_SIDE => Vec3::UP - axis * axis.y,
        Some((axis, ..)) => axis,
        None => shape
            .frame
            .into_iter()
            .max_by(|x, y| x.y.abs().total_cmp(&y.y.abs()))
            .expect("três eixos"),
    }
    .normalized();
    let axis = if axis.y < 0.0 { -axis } else { axis };
    let lean = axis.cross(Vec3::UP);
    if lean.length() > FLAT_SINE {
        return;
    }
    body.rotation = (Quat {
        x: lean.x,
        y: lean.y,
        z: lean.z,
        w: 1.0 + axis.y,
    }
    .normalized()
        * body.rotation)
        .normalized();
    // A espessura real, não a mínima do contato: papel encosta no chão.
    let real = Obb {
        half_extents: body.half_extents,
        ..body.obb()
    };
    body.center.y = top + Shape::new(&real, body.round).reach(Vec3::UP);
}
