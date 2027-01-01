//! Raios contra a geometria parada, para a luz indireta resolvida na CPU.
use crate::mesh::Vertex;
use glam::{Vec3, Vec3A};

#[derive(Clone, Copy)]
pub struct Face {
    corner: Vec3,
    ab: Vec3,
    ac: Vec3,
    /// Reflexão difusa linear. A foto do material varia em torno dela.
    pub albedo: Vec3,
}

impl Face {
    /// A normal gravada decide o lado de fora. O enrolamento nem sempre concorda.
    pub fn new(corners: &[Vertex; 3]) -> Option<Self> {
        let [a, b, c] = corners.map(|v| Vec3::from(v.pos));
        // O céu é um cubo de geometria e não pode tapar a própria luz.
        if corners[0].metal > 3. || (b - a).cross(c - a).length_squared() < 1e-12 {
            return None;
        }
        let outward: Vec3 = corners.iter().map(|v| Vec3::from(v.normal)).sum();
        let (b, c) = if (b - a).cross(c - a).dot(outward) < 0. {
            (c, b)
        } else {
            (b, c)
        };
        let tint = Vec3::from(corners[0].color).max(Vec3::splat(0.03));
        Some(Self {
            corner: a,
            ab: b - a,
            ac: c - a,
            // O verniz devolve uma parcela sem cor. Sem ela a madeira tinge o cômodo.
            albedo: (tint * (tint * (tint * 0.305_306 + 0.682_171_1) + 0.012_522_878))
                .min(Vec3::splat(0.9))
                * 0.95
                + 0.05,
        })
    }

    pub fn normal(&self) -> Vec3 {
        self.ab.cross(self.ac).normalize_or(Vec3::Y)
    }

    fn bounds(&self) -> (Vec3, Vec3) {
        let (b, c) = (self.corner + self.ab, self.corner + self.ac);
        (self.corner.min(b).min(c), self.corner.max(b).max(c))
    }

    fn distance(&self, from: Vec3, dir: Vec3) -> Option<f32> {
        let p = dir.cross(self.ac);
        let det = self.ab.dot(p);
        if det.abs() < 1e-12 {
            return None;
        }
        let inv = 1. / det;
        let s = from - self.corner;
        let u = s.dot(p) * inv;
        if !(0. ..=1.).contains(&u) {
            return None;
        }
        let q = s.cross(self.ab);
        let v = dir.dot(q) * inv;
        (v >= 0. && u + v <= 1.).then(|| self.ac.dot(q) * inv)
    }
}

/// `count` zero indica um nó interno, com o filho esquerdo logo em seguida.
struct Node {
    lo: Vec3,
    hi: Vec3,
    /// Primeira face da folha ou índice do filho direito.
    next: u32,
    count: u32,
}

impl Node {
    fn enter(&self, from: Vec3A, inv: Vec3A, limit: f32) -> Option<f32> {
        let a = (Vec3A::from(self.lo) - from) * inv;
        let b = (Vec3A::from(self.hi) - from) * inv;
        let near = a.min(b).max_element().max(0.);
        let far = a.max(b).min_element().min(limit);
        (near <= far).then_some(near)
    }
}

#[derive(Default)]
pub struct Tree {
    nodes: Vec<Node>,
    faces: Vec<Face>,
}

const BINS: usize = 12;
const LEAF: usize = 4;

fn span(faces: &[Face]) -> (Vec3, Vec3) {
    faces.iter().fold(
        (Vec3::splat(f32::MAX), Vec3::splat(f32::MIN)),
        |(lo, hi), f| {
            let (a, b) = f.bounds();
            (lo.min(a), hi.max(b))
        },
    )
}

fn area((lo, hi): (Vec3, Vec3)) -> f32 {
    let d = (hi - lo).max(Vec3::ZERO);
    d.x * d.y + d.y * d.z + d.z * d.x
}

fn split(faces: &mut [Face]) -> usize {
    let middle = |f: &Face| f.corner + (f.ab + f.ac) / 3.;
    let (lo, hi) = faces.iter().fold(
        (Vec3::splat(f32::MAX), Vec3::splat(f32::MIN)),
        |(lo, hi), f| (lo.min(middle(f)), hi.max(middle(f))),
    );
    let extent = hi - lo;
    let axis = extent.max_position();
    if extent[axis] < 1e-5 {
        return faces.len() / 2;
    }
    let scale = BINS as f32 * 0.9999 / extent[axis];
    let bin = |f: &Face| ((middle(f)[axis] - lo[axis]) * scale) as usize;
    let empty = (Vec3::splat(f32::MAX), Vec3::splat(f32::MIN));
    let mut bins = [(empty, 0usize); BINS];
    for face in faces.iter() {
        let (bounds, count) = &mut bins[bin(face).min(BINS - 1)];
        let (a, b) = face.bounds();
        *bounds = (bounds.0.min(a), bounds.1.max(b));
        *count += 1;
    }
    let join = |a: (Vec3, Vec3), b: (Vec3, Vec3)| (a.0.min(b.0), a.1.max(b.1));
    let cost = |part: &[((Vec3, Vec3), usize)]| {
        let (bounds, count) = part
            .iter()
            .fold((empty, 0), |(b, n), x| (join(b, x.0), n + x.1));
        area(bounds) * count as f32
    };
    let cut = (1..BINS)
        .map(|i| (cost(&bins[..i]) + cost(&bins[i..]), i))
        .min_by(|a, b| a.0.total_cmp(&b.0))
        .map_or(BINS / 2, |x| x.1);
    let mut left = 0;
    for i in 0..faces.len() {
        if bin(&faces[i]) < cut {
            faces.swap(i, left);
            left += 1;
        }
    }
    if left == 0 || left == faces.len() {
        faces.len() / 2
    } else {
        left
    }
}

fn build(faces: &mut [Face], first: u32, forks: u32) -> Vec<Node> {
    let (lo, hi) = span(faces);
    let mut nodes = vec![Node {
        lo,
        hi,
        next: first,
        count: faces.len() as u32,
    }];
    if faces.len() <= LEAF {
        return nodes;
    }
    let at = split(faces);
    let (a, b) = faces.split_at_mut(at);
    let second = first + at as u32;
    let (left, right) = if forks > 0 && a.len() + b.len() > 4096 {
        std::thread::scope(|s| {
            let left = s.spawn(|| build(a, first, forks - 1));
            let right = build(b, second, forks - 1);
            (left.join().unwrap(), right)
        })
    } else {
        (build(a, first, 0), build(b, second, 0))
    };
    let shift = |mut node: Node, by: usize| {
        if node.count == 0 {
            node.next += by as u32;
        }
        node
    };
    nodes[0].count = 0;
    nodes[0].next = 1 + left.len() as u32;
    let offset = nodes[0].next as usize;
    nodes.extend(left.into_iter().map(|n| shift(n, 1)));
    nodes.extend(right.into_iter().map(|n| shift(n, offset)));
    nodes
}

impl Tree {
    pub fn new(mut faces: Vec<Face>) -> Self {
        if faces.is_empty() {
            return Self::default();
        }
        let nodes = build(&mut faces, 0, 4);
        Self { nodes, faces }
    }

    /// Face mais próxima antes de `limit`. Com `any`, a primeira que tapar o raio.
    pub fn hit(&self, from: Vec3, dir: Vec3, mut limit: f32, any: bool) -> Option<(f32, &Face)> {
        let origin = Vec3A::from(from);
        // Eixo exato daria 0 × infinito nas caixas que encostam na origem.
        let inv = Vec3A::from(
            dir.to_array()
                .map(|d| if d.abs() < 1e-9 { 1e9 } else { d.recip() }),
        );
        let mut stack = [0u32; 64];
        let mut depth = 1;
        let mut best = None;
        self.nodes.first()?;
        while depth > 0 {
            depth -= 1;
            let at = stack[depth];
            let node = &self.nodes[at as usize];
            if node.enter(origin, inv, limit).is_none() {
                continue;
            }
            if node.count == 0 {
                let [l, r] = [at + 1, node.next];
                let near = |i: u32| self.nodes[i as usize].enter(origin, inv, limit);
                match (near(l), near(r)) {
                    (Some(a), Some(b)) => {
                        let (first, last) = if a <= b { (l, r) } else { (r, l) };
                        stack[depth] = last;
                        stack[depth + 1] = first;
                        depth += 2;
                    }
                    (Some(_), None) => {
                        stack[depth] = l;
                        depth += 1;
                    }
                    (None, Some(_)) => {
                        stack[depth] = r;
                        depth += 1;
                    }
                    _ => {}
                }
                continue;
            }
            for i in node.next as usize..(node.next + node.count) as usize {
                let face = &self.faces[i];
                if let Some(t) = face.distance(from, dir)
                    && t > 1e-4
                    && t < limit
                {
                    limit = t;
                    best = Some((t, face));
                    if any {
                        return best;
                    }
                }
            }
        }
        best
    }
}

#[cfg(test)]
fn chance(seed: usize) -> f32 {
    let mut h = (seed as u32).wrapping_mul(0x9e37_79b9) ^ 0x5bd1_e995;
    h = (h ^ (h >> 15)).wrapping_mul(0x85eb_ca6b);
    h = (h ^ (h >> 13)).wrapping_mul(0xc2b2_ae35);
    ((h ^ (h >> 16)) >> 8) as f32 / 16_777_216.
}

#[test]
fn tree_finds_the_same_face_as_a_full_scan() {
    let mut mesh = crate::mesh::Mesh::default();
    for i in 0..220 {
        let r = |k: usize| chance(i * 7 + k) * 8. - 4.;
        mesh.cuboid(
            Vec3::new(r(0), r(1), r(2)),
            Vec3::splat(0.2 + r(3).abs() * 0.1),
            0x808080,
            0.,
        );
    }
    let faces: Vec<_> = mesh
        .0
        .as_chunks::<3>()
        .0
        .iter()
        .filter_map(Face::new)
        .collect();
    let tree = Tree::new(faces.clone());
    let mut hits = 0;
    for i in 0..500 {
        let r = |k: usize| chance(i * 5 + k + 9000) * 2. - 1.;
        let dir = Vec3::new(r(0), r(1), r(2)).normalize_or(Vec3::X);
        let from = Vec3::new(r(3), r(4), r(5)) * 4.;
        let slow = faces
            .iter()
            .filter_map(|f| f.distance(from, dir))
            .filter(|t| *t > 1e-4 && *t < 9.)
            .min_by(f32::total_cmp);
        let fast = tree.hit(from, dir, 9., false).map(|h| h.0);
        assert_eq!(slow, fast);
        assert_eq!(slow.is_some(), tree.hit(from, dir, 9., true).is_some());
        hits += usize::from(slow.is_some());
    }
    assert!((50..500).contains(&hits), "{hits}");
}
