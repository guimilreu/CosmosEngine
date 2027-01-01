//! Cosmos Engine · physics
//! Consultas físicas sem gráficos: caixas orientadas, cápsulas verticais e movimento com deslizamento.

mod math;
pub mod rigid;

pub use math::{Quat, Vec3};

/// Folga deixada após cada despenetração, para o contato seguinte não começar interpenetrado.
const SKIN: f32 = 1e-4;
/// Distância de sondagem abaixo dos pés para manter `grounded` parado sem tremer.
const GROUND_PROBE: f32 = 0.02;
const GROUND_NORMAL_Y: f32 = 0.7;
/// Queda de um passo de quem estava no chão. Mais que isto já é queda de verdade.
const REST_FALL: f32 = 0.6;
const DEPENETRATION_ITERATIONS: usize = 4;
const CLOSEST_ITERATIONS: usize = 8;
/// Teto de subpassos para deltas absurdos não travarem o tick.
const MAX_SUBSTEPS: usize = 256;

/// Caixa orientada em coordenadas de mundo.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Obb {
    pub center: Vec3,
    pub half_extents: Vec3,
    pub rotation: Quat,
}

impl Obb {
    fn world_to_local(&self, p: Vec3) -> Vec3 {
        self.rotation.conjugate().rotate(p - self.center)
    }

    fn local_to_world(&self, local: Vec3) -> Vec3 {
        self.center + self.rotation.rotate(local)
    }

    pub fn closest_point(&self, p: Vec3) -> Vec3 {
        let l = self.world_to_local(p);
        let h = self.half_extents;
        self.local_to_world(Vec3::new(
            l.x.clamp(-h.x, h.x),
            l.y.clamp(-h.y, h.y),
            l.z.clamp(-h.z, h.z),
        ))
    }

    pub fn contains(&self, p: Vec3) -> bool {
        let l = self.world_to_local(p);
        let h = self.half_extents;
        l.x.abs() <= h.x && l.y.abs() <= h.y && l.z.abs() <= h.z
    }
}

/// Cápsula vertical apoiada em `base` (pés). Altura total `height` >= 2*radius.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Capsule {
    pub base: Vec3,
    pub radius: f32,
    pub height: f32,
}

impl Capsule {
    /// Centros das semiesferas inferior e superior.
    pub fn segment(&self) -> (Vec3, Vec3) {
        let top = self.height.max(2.0 * self.radius) - self.radius;
        (
            self.base + Vec3::new(0.0, self.radius, 0.0),
            self.base + Vec3::new(0.0, top, 0.0),
        )
    }

    /// Ponto do volume mais próximo de `p` (o próprio `p` se estiver dentro).
    pub fn closest_point(&self, p: Vec3) -> Vec3 {
        let (a, b) = self.segment();
        let q = closest_on_segment(a, b, p);
        let d = p - q;
        let dist = d.length();
        if dist <= self.radius {
            p
        } else {
            q + d * (self.radius / dist)
        }
    }

    fn translated(&self, delta: Vec3) -> Self {
        Self {
            base: self.base + delta,
            ..*self
        }
    }
}

fn closest_on_segment(a: Vec3, b: Vec3, p: Vec3) -> Vec3 {
    let ab = b - a;
    let len2 = ab.dot(ab);
    if len2 <= f32::EPSILON {
        return a;
    }
    let t = ((p - a).dot(ab) / len2).clamp(0.0, 1.0);
    a + ab * t
}

/// Penetração: normal unitária que empurra a cápsula para fora e profundidade > 0.
pub fn capsule_vs_obb(c: &Capsule, b: &Obb) -> Option<(Vec3, f32)> {
    // A cápsula é vertical. Em XZ a caixa, mesmo inclinada, cabe num
    // círculo de raio igual à sua meia diagonal. Mantém folga numérica.
    let dx = c.base.x - b.center.x;
    let dz = c.base.z - b.center.z;
    let reach = c.radius + b.half_extents.length() * 1.0001 + SKIN;
    if dx * dx + dz * dz > reach * reach {
        return None;
    }
    contact::<true>(c, b)
}

fn contact<const STOP_AT_FIXED_POINT: bool>(c: &Capsule, b: &Obb) -> Option<(Vec3, f32)> {
    let (a0, a1) = c.segment();
    // Projeções alternadas entre dois convexos convergem para o par de pontos mais próximos.
    let mut s = closest_on_segment(a0, a1, b.center);
    for _ in 0..CLOSEST_ITERATIONS {
        let on_box = b.closest_point(s);
        let next = closest_on_segment(a0, a1, on_box);
        if STOP_AT_FIXED_POINT && next == s {
            break;
        }
        s = next;
    }
    let on_box = b.closest_point(s);
    let d = s - on_box;
    let dist = d.length();

    if dist > 1e-6 {
        if dist >= c.radius {
            return None;
        }
        return Some((d * (1.0 / dist), c.radius - dist));
    }

    // Eixo da cápsula dentro da caixa: sai pela face que exige o menor deslocamento do segmento inteiro.
    let axes = [
        (
            b.rotation.rotate(Vec3::new(1.0, 0.0, 0.0)),
            b.half_extents.x,
        ),
        (
            b.rotation.rotate(Vec3::new(0.0, 1.0, 0.0)),
            b.half_extents.y,
        ),
        (
            b.rotation.rotate(Vec3::new(0.0, 0.0, 1.0)),
            b.half_extents.z,
        ),
    ];
    let mut best: Option<(Vec3, f32)> = None;
    for (axis, half) in axes {
        for n in [axis, -axis] {
            let box_max = b.center.dot(n) + half;
            let seg_min = a0.dot(n).min(a1.dot(n));
            let depth = box_max - seg_min + c.radius;
            if best.is_none_or(|(_, d)| depth < d) {
                best = Some((n, depth));
            }
        }
    }
    best
}

#[test]
fn culled_contacts_match_all_eight_projections() {
    // Compara também normais e profundidades, inclusive perto de quinas e
    // com uma rampa, onde as projeções podem precisar de todos os passos.
    for rotation in [
        Quat::IDENTITY,
        Quat::from_rotation_y(0.78),
        Quat {
            x: 0.6,
            y: 0.,
            z: 0.,
            w: 0.8,
        },
    ] {
        let wall = Obb {
            center: Vec3::new(42.0, 1.0, -61.0),
            half_extents: Vec3::new(1.4, 0.8, 0.04),
            rotation,
        };
        for i in -24..=24 {
            for j in -24..=24 {
                for y in [-1.0, 0.0, 1.75, 2.5] {
                    let body = Capsule {
                        base: Vec3::new(42.0 + i as f32 * 0.1, y, -61.0 + j as f32 * 0.1),
                        radius: 0.29,
                        height: 1.75,
                    };
                    assert_eq!(capsule_vs_obb(&body, &wall), contact::<false>(&body, &wall));
                }
            }
        }
    }
}

/// Normal empurra `c`. Nunca empurra na vertical: personagens não sobem um no outro.
pub fn capsule_vs_capsule(c: &Capsule, other: &Capsule) -> Option<(Vec3, f32)> {
    let (a0, a1) = c.segment();
    let (b0, b1) = other.segment();
    let gap_y = (b0.y - a1.y).max(a0.y - b1.y).max(0.0);
    let horizontal = Vec3::new(c.base.x - other.base.x, 0.0, c.base.z - other.base.z);
    let h = horizontal.length();
    let reach = c.radius + other.radius;
    if h * h + gap_y * gap_y >= reach * reach {
        return None;
    }
    let normal = if h > 1e-6 {
        horizontal * (1.0 / h)
    } else {
        Vec3::new(1.0, 0.0, 0.0)
    };
    // Separação horizontal mínima para que a distância 3D entre os segmentos alcance `reach`.
    let needed = (reach * reach - gap_y * gap_y).sqrt();
    let depth = needed - h;
    (depth > 0.0).then_some((normal, depth))
}

/// Distância ao longo do raio até entrar na caixa (0 se origem dentro), None se não cruza em [0, max].
pub fn ray_vs_obb(origin: Vec3, dir_unit: Vec3, max: f32, b: &Obb) -> Option<f32> {
    let inv = b.rotation.conjugate();
    let o = inv.rotate(origin - b.center);
    let d = inv.rotate(dir_unit);
    let h = b.half_extents;
    let mut t_enter = f32::NEG_INFINITY;
    let mut t_exit = f32::INFINITY;
    for (oi, di, hi) in [(o.x, d.x, h.x), (o.y, d.y, h.y), (o.z, d.z, h.z)] {
        if di.abs() <= 1e-9 {
            if oi.abs() > hi {
                return None;
            }
            continue;
        }
        let t0 = (-hi - oi) / di;
        let t1 = (hi - oi) / di;
        let (near, far) = if t0 <= t1 { (t0, t1) } else { (t1, t0) };
        t_enter = t_enter.max(near);
        t_exit = t_exit.min(far);
        if t_enter > t_exit {
            return None;
        }
    }
    if t_exit < 0.0 || t_enter > max {
        return None;
    }
    Some(t_enter.max(0.0))
}

/// Verdadeiro se o segmento from→to cruza alguma caixa.
pub fn segment_blocked(from: Vec3, to: Vec3, solids: &[Obb]) -> bool {
    let delta = to - from;
    let len = delta.length();
    if len <= f32::EPSILON {
        return solids.iter().any(|b| b.contains(from));
    }
    let dir = delta * (1.0 / len);
    solids
        .iter()
        .any(|b| ray_vs_obb(from, dir, len, b).is_some())
}

/// Verdadeiro se as caixas se interpenetram mais que `tolerance` (separação por eixos, 15 eixos).
/// Faces encostadas (apoio, vizinhos lado a lado) não contam.
pub fn obb_vs_obb(a: &Obb, b: &Obb, tolerance: f32) -> bool {
    let axes_a = [
        a.rotation.rotate(Vec3::new(1.0, 0.0, 0.0)),
        a.rotation.rotate(Vec3::UP),
        a.rotation.rotate(Vec3::new(0.0, 0.0, 1.0)),
    ];
    let axes_b = [
        b.rotation.rotate(Vec3::new(1.0, 0.0, 0.0)),
        b.rotation.rotate(Vec3::UP),
        b.rotation.rotate(Vec3::new(0.0, 0.0, 1.0)),
    ];
    let ha = [a.half_extents.x, a.half_extents.y, a.half_extents.z];
    let hb = [b.half_extents.x, b.half_extents.y, b.half_extents.z];
    let d = b.center - a.center;
    let mut candidates: Vec<Vec3> = axes_a.iter().chain(axes_b.iter()).copied().collect();
    for x in axes_a {
        for y in axes_b {
            let c = x.cross(y);
            // Eixos paralelos não separam nada além das faces, já testadas.
            if c.length() > 1e-4 {
                candidates.push(c.normalized());
            }
        }
    }
    candidates.into_iter().all(|axis| {
        let ra: f32 = (0..3).map(|i| ha[i] * axes_a[i].dot(axis).abs()).sum();
        let rb: f32 = (0..3).map(|i| hb[i] * axes_b[i].dot(axis).abs()).sum();
        ra + rb - d.dot(axis).abs() > tolerance
    })
}

/// Menor deslocamento horizontal que tira `a` de dentro de `b`: direção unitária e distância.
/// `None` se já estão separadas no plano do chão.
pub fn flat_separation(a: &Obb, b: &Obb) -> Option<(Vec3, f32)> {
    let flat = |v: Vec3| Vec3::new(v.x, 0.0, v.z);
    let axes = |o: &Obb| {
        [
            o.rotation.rotate(Vec3::new(1.0, 0.0, 0.0)),
            o.rotation.rotate(Vec3::UP),
            o.rotation.rotate(Vec3::new(0.0, 0.0, 1.0)),
        ]
    };
    let (axes_a, axes_b) = (axes(a), axes(b));
    let extent = |o: &Obb, frame: &[Vec3; 3], axis: Vec3| {
        let h = [o.half_extents.x, o.half_extents.y, o.half_extents.z];
        (0..3).map(|i| h[i] * frame[i].dot(axis).abs()).sum::<f32>()
    };
    let d = flat(a.center - b.center);
    let mut best: Option<(Vec3, f32)> = None;
    for axis in axes_a.iter().chain(&axes_b).map(|v| flat(*v)) {
        if axis.length() < 0.5 {
            continue;
        }
        let axis = axis.normalized();
        let along = d.dot(axis);
        let depth = extent(a, &axes_a, axis) + extent(b, &axes_b, axis) - along.abs();
        if depth <= 0.0 {
            return None;
        }
        if best.is_none_or(|(_, least)| depth < least) {
            best = Some((if along < 0.0 { -axis } else { axis }, depth));
        }
    }
    best
}

/// Verdadeiro se a cápsula interpenetra alguma caixa ou cápsula além de `tolerance`.
pub fn overlaps(c: &Capsule, solids: &[Obb], others: &[Capsule], tolerance: f32) -> bool {
    solids
        .iter()
        .filter_map(|b| capsule_vs_obb(c, b))
        .chain(others.iter().filter_map(|o| capsule_vs_capsule(c, o)))
        .any(|(_, depth)| depth > tolerance)
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MoveResult {
    pub base: Vec3,
    pub velocity: Vec3,
    pub grounded: bool,
    pub hit_ceiling: bool,
}

struct MoveState {
    v: Vec3,
    grounded: bool,
    hit_ceiling: bool,
}

impl MoveState {
    fn resolve(&mut self, cap: &mut Capsule, (n, depth): (Vec3, f32)) {
        if n.y > GROUND_NORMAL_Y {
            // Rampa e degrau baixo erguem o corpo na vertical: empurrado pela normal, ele
            // escorregaria parado e perderia a passada na subida.
            *cap = cap.translated(Vec3::UP * (depth / n.y + SKIN));
            self.grounded = true;
            self.v.y = self.v.y.max(0.0);
            return;
        }
        *cap = cap.translated(n * (depth + SKIN));
        self.v = self.v - n * self.v.dot(n).min(0.0);
        if n.y < -GROUND_NORMAL_Y {
            self.hit_ceiling = true;
            self.v.y = self.v.y.min(0.0);
        }
    }
}

/// Move a cápsula por velocity*dt com colisão e deslizamento.
pub fn move_capsule(
    c: &Capsule,
    velocity: Vec3,
    dt: f32,
    solids: &[Obb],
    others: &[Capsule],
    floor_y: Option<f32>,
) -> MoveResult {
    let mut cap = *c;
    let mut state = MoveState {
        v: velocity,
        grounded: false,
        hit_ceiling: false,
    };

    // Subpasso <= raio/3 impede atravessar paredes finas: o centro nunca passa do plano médio.
    let max_step = (c.radius / 3.0).max(1e-3);
    let total = (velocity * dt).length();
    let substeps = ((total / max_step).ceil() as usize).clamp(1, MAX_SUBSTEPS);
    let sub_dt = dt / substeps as f32;

    for _ in 0..substeps {
        // Velocidade já recortada pelos contatos anteriores, para deslizar no resto do tick.
        cap = cap.translated(state.v * sub_dt);

        for _ in 0..DEPENETRATION_ITERATIONS {
            let mut any = false;
            // Gauss-Seidel: cada contato vê a posição já corrigida pelo anterior.
            for b in solids {
                if let Some(contact) = capsule_vs_obb(&cap, b) {
                    any = true;
                    state.resolve(&mut cap, contact);
                }
            }
            for o in others {
                if let Some(contact) = capsule_vs_capsule(&cap, o) {
                    any = true;
                    state.resolve(&mut cap, contact);
                }
            }
            if !any {
                break;
            }
        }

        if let Some(f) = floor_y
            && cap.base.y <= f
        {
            cap.base.y = f;
            state.grounded = true;
            state.v.y = state.v.y.max(0.0);
        }
    }

    let mut grounded = state.grounded;
    if !grounded && (-REST_FALL..=0.0).contains(&velocity.y) {
        // Descendo rampa ou degrau baixo o pé acompanha o chão, em vez de cair a cada passo.
        let walked = Vec3::new(cap.base.x - c.base.x, 0.0, cap.base.z - c.base.z).length();
        // Quem não andou já está onde deve: a sonda embaixo basta, sem mexer nele.
        let drop = if walked > 0.0 {
            walked + GROUND_PROBE
        } else {
            0.0
        };
        let low = cap.translated(Vec3::new(0.0, -drop, 0.0));
        let raise = solids
            .iter()
            .filter_map(|b| capsule_vs_obb(&low, b))
            .filter(|(n, _)| n.y > GROUND_NORMAL_Y)
            .map(|(n, depth)| depth / n.y + SKIN)
            .chain(floor_y.map(|f| f - low.base.y))
            .fold(0.0, f32::max);
        if raise > 0.0 && raise <= drop + SKIN {
            cap = low.translated(Vec3::UP * raise);
            state.v.y = 0.0;
            grounded = true;
        }
    }
    if !grounded {
        grounded = floor_y.is_some_and(|f| cap.base.y - f <= GROUND_PROBE) || {
            let probe = cap.translated(Vec3::new(0.0, -GROUND_PROBE, 0.0));
            solids
                .iter()
                .filter_map(|b| capsule_vs_obb(&probe, b))
                .any(|(n, _)| n.y > GROUND_NORMAL_Y)
        };
    }

    MoveResult {
        base: cap.base,
        velocity: state.v,
        grounded,
        hit_ceiling: state.hit_ceiling,
    }
}
