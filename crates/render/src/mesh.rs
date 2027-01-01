use bytemuck::{Pod, Zeroable};
use glam::{Affine3A, Mat4, Vec2, Vec3};
use std::{
    collections::{BTreeMap, HashMap},
    f32::consts::PI,
    ops::Range,
};

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct Vertex {
    pub pos: [f32; 3],
    pub normal: [f32; 3],
    pub color: [f32; 3],
    pub metal: f32,
    // Coordenadas antes da animação e família de acabamento. O detalhe
    // acompanha uma peça quando ela sai da bancada e vai para a mão.
    pub surface: [f32; 3],
}

impl Vertex {
    /// Código 28 ou, nas peças antigas, a faixa de metal reservada ao vidro.
    pub fn is_glass(&self) -> bool {
        self.surface[2] == 28. || (self.metal > 1.5 && self.metal <= 3.)
    }

    /// Levado por rotação, translação e escala uniforme.
    pub fn moved(&self, place: &Affine3A) -> Self {
        let normal = place.transform_vector3(self.normal.into());
        Self {
            pos: place.transform_point3(self.pos.into()).into(),
            normal: normal.normalize_or(Vec3::Y).into(),
            ..*self
        }
    }
}

/// `Vertex` como vai à placa. A posição fica inteira: peças encostadas, e os passes de
/// uma mesma peça, têm de cair no mesmo ponto. light.wgsl desfaz o resto.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct Packed {
    pos: [f32; 3],
    /// Normal e, em W, milésimos de metal.
    normal: [i16; 4],
    /// Cor e, em W, a família de acabamento.
    color: [u8; 4],
    /// Metros sobre a face.
    surface: [f32; 2],
}

impl From<&Vertex> for Packed {
    fn from(vertex: &Vertex) -> Self {
        // `round` vira chamada de função no x86, e as malhas refeitas passam por aqui a
        // cada quadro.
        let whole = |v: f32| (v + 0.5_f32.copysign(v)) as i16;
        let [x, y, z] = vertex.normal.map(|v| whole(v * 32767.));
        let [r, g, b] = vertex.color.map(|v| (v * 255. + 0.5) as u8);
        let [u, v, family] = vertex.surface;
        Self {
            pos: vertex.pos,
            normal: [x, y, z, whole(vertex.metal * 1000.)],
            color: [r, g, b, family as u8],
            surface: [u, v],
        }
    }
}

/// Quanto cada nível de detalhe de uma peça repetida pode se afastar do desenho,
/// em metros. O primeiro é o desenho.
pub const SLACKS: [f32; 4] = [0., 0.003, 0.010, 0.040];

/// A que distância um metro cobre um ponto só, em 1080 linhas. Vezes o desvio, é onde
/// começa cada nível.
pub const PIXEL: f32 = 960.;

/// Vértices em trios e, quando é o cenário fixo, as peças que se repetem nele.
#[derive(Default)]
pub struct Mesh(pub Vec<Vertex>, Repeats);

#[derive(Default)]
struct Repeats {
    /// O cenário fixo separa as repetições. No resto, e dentro de uma delas, tudo
    /// é desenhado no lugar.
    apart: bool,
    /// Desvio permitido no nível de detalhe que está sendo feito.
    slack: f32,
    names: HashMap<String, usize>,
    sketches: Vec<Sketch>,
    copies: Vec<Copied>,
    /// Trechos de vértices de `detail` e o alcance de cada um.
    details: Vec<(Range<usize>, u32)>,
    #[cfg(feature = "checks")]
    origins: Vec<Origin>,
    /// O desenho de cada uma de `sketches`, com o nome e ainda sabendo de onde veio.
    #[cfg(feature = "checks")]
    drafts: Vec<(String, Mesh)>,
}

/// Vértices seguidos e a linha do código que os desenhou.
#[cfg(feature = "checks")]
type Origin = (Range<usize>, &'static std::panic::Location<'static>);

/// Uma peça desenhada em cada nível de `SLACKS`.
pub type Sketch = [Vec<Vertex>; SLACKS.len()];

struct Copied {
    sketch: usize,
    place: Mat4,
    coats: Vec<Coat>,
}

/// Acabamento dado por fora da peça, a quem não tem código próprio.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Coat {
    Finish(u32),
    Metals(u32),
}

impl Coat {
    fn paint(self, vertices: &mut [Vertex]) {
        for vertex in vertices.iter_mut().filter(|v| v.surface[2] == 0.) {
            match self {
                Self::Finish(code) if vertex.metal < 0.38 => {
                    vertex.surface[2] = f32::from_bits(code);
                }
                Self::Metals(bare) if (0.05..1.35).contains(&vertex.metal) => {
                    let bare = f32::from_bits(bare);
                    vertex.surface[2] = if vertex.metal >= 0.38 { bare } else { 22. };
                }
                _ => {}
            }
        }
    }
}

/// Peça repetida, já com o acabamento que veio de fora, e onde ela aparece.
pub struct Kit {
    pub sketch: Sketch,
    pub places: Vec<Mat4>,
    #[cfg(feature = "checks")]
    pub name: String,
}

impl From<Vec<Vertex>> for Mesh {
    fn from(vertices: Vec<Vertex>) -> Self {
        Self(vertices, Repeats::default())
    }
}

impl Mesh {
    /// Malha do cenário fixo. As peças de `repeat` ficam à parte, para `kits`.
    pub fn scenery() -> Self {
        Self(
            Vec::new(),
            Repeats {
                apart: true,
                ..Default::default()
            },
        )
    }

    /// Malha vazia no mesmo nível de detalhe, para o que se desenha à parte.
    pub fn blank(&self) -> Self {
        Self::rough(self.1.slack)
    }

    /// Malha que pode se afastar `slack` metros do desenho.
    pub fn rough(slack: f32) -> Self {
        Self(
            Vec::new(),
            Repeats {
                slack,
                ..Default::default()
            },
        )
    }

    /// Quanto o nível de detalhe que está sendo feito pode se afastar do desenho.
    pub fn slack(&self) -> f32 {
        self.1.slack
    }

    /// Tira os vidros da malha, para quem os ordena.
    pub fn take_glass(&mut self) -> Vec<Vertex> {
        let mut glass = Vec::new();
        self.0.retain(|v| {
            if v.is_glass() {
                glass.push(*v);
            }
            !v.is_glass()
        });
        glass
    }

    /// Entrega as peças separadas por `repeat`.
    pub fn kits(&mut self) -> Vec<Kit> {
        let (sketches, copies) = (
            std::mem::take(&mut self.1.sketches),
            std::mem::take(&mut self.1.copies),
        );
        self.1.names.clear();
        let mut kits: Vec<Kit> = Vec::new();
        let mut known: HashMap<(usize, Vec<Coat>), usize> = HashMap::new();
        for copy in copies {
            let next = kits.len();
            let kit = *known
                .entry((copy.sketch, copy.coats.clone()))
                .or_insert(next);
            if kit == next {
                let mut sketch = sketches[copy.sketch].clone();
                for vertices in &mut sketch {
                    copy.coats.iter().for_each(|coat| coat.paint(vertices));
                }
                kits.push(Kit {
                    sketch,
                    places: Vec::new(),
                    #[cfg(feature = "checks")]
                    name: self.1.drafts[copy.sketch].0.clone(),
                });
            }
            kits[kit].places.push(copy.place);
        }
        kits
    }

    pub fn place(&mut self, transform: Mat4, build: impl FnOnce(&mut Mesh)) {
        let (start, first) = (self.0.len(), self.1.copies.len());
        build(self);
        for copy in &mut self.1.copies[first..] {
            copy.place = transform * copy.place;
        }
        let linear = glam::Mat3::from_mat4(transform);
        let normal_matrix = if linear.determinant().abs() > 1e-10 {
            linear.inverse().transpose()
        } else {
            linear
        };
        for v in &mut self.0[start..] {
            v.pos = transform.transform_point3(v.pos.into()).into();
            v.normal = (normal_matrix * Vec3::from(v.normal))
                .normalize_or(Vec3::Y)
                .into();
        }
    }

    /// Peça igual a muitas outras. `draw` a faz na origem, com a base em y = 0, e
    /// só pode depender do que está em `key`: ele roda uma vez por nível de
    /// detalhe, e não por cópia. `place` leva rotação, translação e escala
    /// uniforme.
    pub fn repeat(&mut self, key: &str, place: Mat4, draw: impl Fn(&mut Mesh)) {
        if !self.1.apart {
            return self.place(place, draw);
        }
        let next = self.1.sketches.len();
        let sketch = *self.1.names.entry(key.into()).or_insert(next);
        if sketch == next {
            self.1.sketches.push(SLACKS.map(|slack| {
                let mut piece = Mesh(
                    Vec::new(),
                    Repeats {
                        slack,
                        ..Default::default()
                    },
                );
                draw(&mut piece);
                #[cfg(feature = "checks")]
                if slack == 0. {
                    let draft = Mesh(piece.0.clone(), piece.1);
                    self.1.drafts.push((key.into(), draft));
                }
                piece.0
            }));
        }
        self.1.copies.push(Copied {
            sketch,
            place,
            coats: Vec::new(),
        });
    }

    /// Detalhe raso colado numa superfície: tinta solta, parafuso, letra, risco. Ele
    /// some a `reach` metros da câmera, aos poucos no último quinto, e não faz sombra
    /// nem rebate luz. O alcance é o da peça que vira um borrão de dois pontos na
    /// tela, a uns 240 tamanhos dela. Um detalhe dentro de outro segue o de fora.
    ///
    /// Dentro de `repeat` ele fica nos níveis que se veem até `reach`. Lá a superfície
    /// curva perde lados e avança até `slack()` para fora: o que é colado nela sobe
    /// junto, `0.0004 + m.slack()`, ou some no nível seguinte.
    pub fn detail(&mut self, reach: u32, draw: impl FnOnce(&mut Mesh)) {
        if self.1.slack * PIXEL >= reach as f32 {
            return;
        }
        let start = self.0.len();
        let apart = std::mem::take(&mut self.1.apart);
        draw(self);
        self.1.apart = apart;
        if apart && self.0.len() > start {
            self.1.details.push((start..self.0.len(), reach));
        }
    }

    /// Tira do cenário o que `detail` desenhou, junto por alcance. O vidro fica: quem o
    /// ordena é outro.
    pub fn details(&mut self) -> BTreeMap<u32, Vec<Vertex>> {
        let mut taken: BTreeMap<u32, Vec<Vertex>> = BTreeMap::new();
        let mut ranges = std::mem::take(&mut self.1.details).into_iter().peekable();
        let mut end = 0;
        for start in (0..self.0.len()).step_by(3) {
            while ranges.next_if(|(range, _)| range.end <= start).is_some() {}
            let face = [0, 1, 2].map(|k| self.0[start + k]);
            match ranges.peek() {
                Some((range, reach)) if range.contains(&start) && !face[0].is_glass() => {
                    taken.entry(*reach).or_default().extend(face);
                }
                _ => {
                    self.0[end..end + 3].copy_from_slice(&face);
                    end += 3;
                }
            }
        }
        self.0.truncate(end);
        taken
    }

    /// Lados de uma peça redonda de raio `r`: `finest` no desenho e, nos outros
    /// níveis, só os que o desvio permitido pede.
    pub fn sides(&self, r: f32, finest: usize) -> usize {
        if self.1.slack == 0. {
            return finest;
        }
        let half = (1. - self.1.slack / r.max(1e-6)).max(0.).acos();
        ((PI / half).ceil() as usize).max(3).min(finest)
    }

    /// Perfil sem os pontos que o nível de detalhe não mostra: Douglas-Peucker com
    /// o desvio permitido.
    pub fn outline(&self, profile: &[(f32, f32)]) -> Vec<(f32, f32)> {
        fn thin(line: &[Vec2], slack: f32, kept: &mut Vec<Vec2>) {
            let [first, .., last] = line else { return };
            let along = (*last - *first).normalize_or_zero();
            let away = |p: &Vec2| {
                let d = *p - *first;
                // Perfil que se fecha: a corda não tem direção.
                if along == Vec2::ZERO {
                    d.length()
                } else {
                    d.perp_dot(along).abs()
                }
            };
            let inner = 1..line.len() - 1;
            let Some(far) = inner.max_by(|&a, &b| away(&line[a]).total_cmp(&away(&line[b]))) else {
                return;
            };
            if away(&line[far]) > slack {
                thin(&line[..=far], slack, kept);
                kept.push(line[far]);
                thin(&line[far..], slack, kept);
            }
        }
        if self.1.slack == 0. || profile.len() < 3 {
            return profile.to_vec();
        }
        let line: Vec<Vec2> = profile.iter().map(|&p| p.into()).collect();
        let mut kept = vec![line[0]];
        thin(&line, self.1.slack, &mut kept);
        kept.push(line[line.len() - 1]);
        kept.into_iter().map(Vec2::into).collect()
    }

    #[cfg_attr(feature = "checks", track_caller)]
    pub fn tri(&mut self, a: Vec3, b: Vec3, c: Vec3, color: u32, metal: f32) {
        let Some(n) = (b - a).cross(c - a).try_normalize() else {
            return;
        };
        let color = [16, 8, 0].map(|shift| ((color >> shift) & 255u32) as f32 / 255.0);
        self.0.extend([a, b, c].map(|p| Vertex {
            pos: p.into(),
            surface: if n.y.abs() > 0.9 {
                [p.x, p.z, 0.]
            } else if n.x.abs() > 0.9 {
                [p.z, -p.y, 0.]
            } else if n.z.abs() > 0.9 {
                [p.x, -p.y, 0.]
            } else {
                [p.x + p.z * 0.41, p.y + p.z * 0.91, 0.]
            },
            normal: n.into(),
            color,
            metal,
        }));
        #[cfg(feature = "checks")]
        self.signed();
    }

    /// Anota quem desenhou os três últimos vértices.
    #[cfg(feature = "checks")]
    #[track_caller]
    fn signed(&mut self) {
        let (line, end) = (std::panic::Location::caller(), self.0.len());
        match self.1.origins.last_mut() {
            Some((range, last)) if range.end == end - 3 && *last == line => range.end = end,
            _ => self.1.origins.push((end - 3..end, line)),
        }
    }

    /// Arquivo e linha de cada face, ou nada se ela veio pronta de outra malha.
    #[cfg(feature = "checks")]
    pub fn origins(&self) -> Vec<Option<&'static std::panic::Location<'static>>> {
        let mut faces = vec![None; self.0.len() / 3];
        for (range, line) in &self.1.origins {
            let last = faces.len().min(range.end / 3);
            faces[last.min(range.start / 3)..last].fill(Some(*line));
        }
        faces
    }

    /// Nome e desenho de cada peça de `repeat`.
    #[cfg(feature = "checks")]
    pub fn drafts(&mut self) -> Vec<(String, Mesh)> {
        std::mem::take(&mut self.1.drafts)
    }

    pub fn finish(&mut self, material: f32, build: impl FnOnce(&mut Mesh)) {
        self.coated(Coat::Finish(material.to_bits()), build);
    }

    /// Família das peças condutoras que ninguém classificou. `finish` pula metal
    /// nu, então ele entra aqui com `bare`; o resto é chapa pintada.
    pub fn metals(&mut self, bare: f32, build: impl FnOnce(&mut Mesh)) {
        self.coated(Coat::Metals(bare.to_bits()), build);
    }

    fn coated(&mut self, coat: Coat, build: impl FnOnce(&mut Mesh)) {
        let (start, first) = (self.0.len(), self.1.copies.len());
        build(self);
        coat.paint(&mut self.0[start..]);
        for copy in &mut self.1.copies[first..] {
            copy.coats.push(coat);
        }
    }

    /// A abóbada em que o céu se pinta. Sem ela o fundo fica preto. O alcance da
    /// câmera é de mil metros: o lado oposto tem de caber nele de onde quer que se olhe.
    pub fn sky(&mut self, center: Vec3, radius: f32) {
        const N: usize = 40;
        let at = |i: usize, k: i32| {
            let (s, c) = (i as f32 * std::f32::consts::TAU / N as f32).sin_cos();
            let (y, r) = (k as f32 * std::f32::consts::FRAC_PI_2 / 8.).sin_cos();
            center + Vec3::new(c * r, y, s * r) * radius
        };
        for i in 0..N {
            for k in -1..8 {
                // Metal acima de 3 é o céu em light.wgsl.
                self.quad(
                    at(i, k),
                    at(i + 1, k),
                    at(i + 1, k + 1),
                    at(i, k + 1),
                    0xffffff,
                    4.,
                );
            }
        }
    }

    #[cfg_attr(feature = "checks", track_caller)]
    pub fn quad(&mut self, a: Vec3, b: Vec3, c: Vec3, d: Vec3, color: u32, metal: f32) {
        self.tri(a, b, c, color, metal);
        self.tri(a, c, d, color, metal);
    }

    #[cfg_attr(feature = "checks", track_caller)]
    pub fn cuboid(&mut self, center: Vec3, size: Vec3, color: u32, metal: f32) {
        // Aresta de fabricação nas peças sólidas. Chapas e planos de decalque
        // não ganham espessura e mantêm a silhueta a longa distância.
        let r = if size.min_element() >= 0.034
            && size.max_element() < 2.9
            && (0. ..1.4).contains(&metal)
        {
            (size.min_element() * 0.049).min(0.0034)
        } else {
            0.
        };
        self.bevel(center, size, r, color, metal);
    }

    /// As arestas maiores recebem arcos ligados a octantes esféricos nos cantos.
    #[cfg_attr(feature = "checks", track_caller)]
    pub fn bevel(&mut self, center: Vec3, size: Vec3, r: f32, color: u32, metal: f32) {
        let slack = self.1.slack;
        if size.max_element() < slack {
            return;
        }
        let start = self.0.len();
        let half = size * 0.5;
        // Sem o chanfro a quina avança 0,42 do raio; sem o arco, 0,08.
        let r = if r * 0.42 > slack { r } else { 0. };
        let r = r.min(half.min_element() * 0.95);
        let curved = r >= 0.009 && r * 0.08 > slack;
        let inner = half - Vec3::splat(r);
        let [x, y, z] = [Vec3::X, Vec3::Y, Vec3::Z];
        for (i, j, k) in [(x, y, z), (y, z, x), (z, x, y)] {
            let u = i * inner;
            for s in [-1., 1.] {
                let v = j * inner * s;
                let p = center + k * half * s;
                self.quad(p - u - v, p + u - v, p + u + v, p - u + v, color, metal);
                if r > 0. {
                    for t in [-1., 1.] {
                        let a = p + j * inner * t;
                        let b = a + (j * t - k * s) * r;
                        let h = u * s * t;
                        if curved {
                            let q = a
                                + (k * s * (std::f32::consts::FRAC_1_SQRT_2 - 1.)
                                    + j * t * std::f32::consts::FRAC_1_SQRT_2)
                                    * r;
                            self.quad(a - h, a + h, q + h, q - h, color, metal);
                            self.quad(q - h, q + h, b + h, b - h, color, metal);
                        } else {
                            self.quad(a - h, a + h, b + h, b - h, color, metal);
                        }
                    }
                }
            }
        }
        if r > 0. {
            for i in [-1., 1.] {
                for j in [-1., 1.] {
                    for k in [-1., 1.] {
                        let p = center + Vec3::new(i, j, k) * inner;
                        let (a, b, c) = (p + x * i * r, p + y * j * r, p + z * k * r);
                        let (a, c) = if i * j * k > 0. { (a, c) } else { (c, a) };
                        if curved {
                            let arc = |a: Vec3, b: Vec3| {
                                p + ((a - p) + (b - p)) * std::f32::consts::FRAC_1_SQRT_2
                            };
                            let (ab, bc, ca) = (arc(a, b), arc(b, c), arc(c, a));
                            for [q, u, v] in [[a, ab, ca], [b, bc, ab], [c, ca, bc], [ab, bc, ca]] {
                                self.tri(q, u, v, color, metal);
                            }
                        } else {
                            self.tri(a, b, c, color, metal)
                        }
                    }
                }
            }
            // Mistura parcial nas arestas do chanfro sem arredondar planos.
            for v in &mut self.0[start..] {
                let n = Vec3::from(v.normal);
                if n.abs().max_element() > 0.999 {
                    continue;
                }
                let d = Vec3::from(v.pos) - center;
                let rounded = (d - d.clamp(-inner, inner)).normalize_or(n);
                v.normal = n
                    .lerp(rounded, if curved { 1. } else { 0.8 })
                    .normalize_or(n)
                    .into();
            }
        }
    }

    #[cfg_attr(feature = "checks", track_caller)]
    pub fn rod(&mut self, a: Vec3, b: Vec3, radius: f32, color: u32, metal: f32) {
        let Some(axis) = (b - a).try_normalize() else {
            return;
        };
        if radius.max(a.distance(b)) < self.1.slack {
            return;
        }
        let (u, v) = axis.any_orthonormal_pair();
        let segments = if radius >= 0.09 {
            32
        } else if radius >= 0.037 {
            20
        } else if radius >= 0.016 {
            16
        } else {
            12
        };
        let segments = self.sides(radius, segments);
        let offset = |i: usize| {
            let (s, c) = (std::f32::consts::TAU * i as f32 / segments as f32).sin_cos();
            (u * c + v * s) * radius
        };
        for i in 0..segments {
            let (p, q) = (offset(i), offset(i + 1));
            let start = self.0.len();
            self.quad(a + p, a + q, b + q, b + p, color, metal);
            for vert in &mut self.0[start..] {
                let d = Vec3::from(vert.pos) - a;
                vert.normal = (d - axis * d.dot(axis))
                    .normalize_or(vert.normal.into())
                    .into();
            }
            self.tri(a, a + q, a + p, color, metal);
            self.tri(b, b + p, b + q, color, metal);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn scaling_keeps_normals_orthogonal_and_grain_attached() {
        let mut mesh = Mesh::default();
        mesh.place(Mat4::from_scale(Vec3::new(2., 0.5, 1.)), |m| {
            m.tri(Vec3::ZERO, Vec3::ONE, Vec3::Z, 0, 0.)
        });
        let tangent = Vec3::from(mesh.0[1].pos);
        assert!(Vec3::from(mesh.0[0].normal).dot(tangent).abs() < 1e-5);
        assert!(Vec3::from(mesh.0[1].surface).abs_diff_eq(Vec3::new(1.41, 1.91, 0.), 1e-5));
    }
    #[test]
    fn details_leave_the_scenery_already_placed_and_painted() {
        let tri = |m: &mut Mesh, x: f32, metal| m.tri(Vec3::X * x, Vec3::Y, Vec3::Z, 0, metal);
        let mut mesh = Mesh::scenery();
        mesh.finish(19., |m| {
            m.place(Mat4::from_translation(Vec3::X * 10.), |m| {
                tri(m, 1., 0.);
                m.detail(6, |m| {
                    tri(m, 2., 0.);
                    m.detail(48, |m| tri(m, 3., 0.));
                    tri(m, 4., 2.);
                });
                m.detail(48, |_| {});
                tri(m, 5., 0.);
                m.detail(12, |m| tri(m, 6., 0.));
            });
        });
        let details = mesh.details();
        let first = |vertices: &[Vertex]| -> Vec<[f32; 2]> {
            let faces = vertices.as_chunks::<3>().0.iter();
            faces.map(|t| [t[0].pos[0], t[0].surface[2]]).collect()
        };
        // O vidro, que é o de metal 2, fica com quem o ordena.
        assert_eq!(first(&mesh.0), [[11., 19.], [14., 0.], [15., 19.]]);
        assert_eq!(first(&details[&6]), [[12., 19.], [13., 19.]]);
        assert_eq!(first(&details[&12]), [[16., 19.]]);
        assert_eq!(details.len(), 2);
        assert!(mesh.details().is_empty());
    }
    #[test]
    fn a_repeated_piece_drops_its_details_with_distance() {
        let mut mesh = Mesh::scenery();
        mesh.repeat("placa", Mat4::IDENTITY, |m| {
            m.quad(Vec3::ZERO, Vec3::X, Vec3::ONE, Vec3::Y, 0, 0.);
            m.detail(6, |m| m.tri(Vec3::ZERO, Vec3::X, Vec3::Y, 0, 0.));
        });
        assert!(mesh.details().is_empty());
        // Os níveis começam a 0, 2,9, 9,6 e 38 metros.
        assert_eq!(mesh.kits()[0].sketch.each_ref().map(Vec::len), [9, 9, 6, 6]);
    }
    #[test]
    fn beveled_normals_point_out() {
        let mut mesh = Mesh::default();
        mesh.bevel(Vec3::ZERO, Vec3::ONE, 0.05, 0, 0.);
        assert_eq!(mesh.0.len(), 3 * (6 * 2 + 12 * 4 + 8 * 4));
        // Nas diagonais, a distância ao centro do filete é o raio nominal.
        for vertex in &mesh.0 {
            let p = Vec3::from(vertex.pos);
            let q = p.clamp(Vec3::splat(-0.45), Vec3::splat(0.45));
            assert!(((p - q).length() - 0.05).abs() < 1e-6);
        }
        for v in mesh.0 {
            assert!(Vec3::from(v.pos).dot(v.normal.into()) > 0.49);
        }
    }
}

impl Mesh {
    /// Vértices sem repetição e os índices das faces, na ordem delas, porque um setor é um
    /// trecho dos índices. A posição só acha o candidato: a igualdade é do vértice
    /// inteiro, e preserva as arestas duras e as costuras de textura.
    pub fn indexed(&self) -> (Vec<Packed>, Vec<u32>) {
        const SLOTS: usize = 8192;
        let mut recent = vec![u32::MAX; SLOTS];
        let mut vertices: Vec<Packed> = Vec::new();
        let mut indices = Vec::with_capacity(self.0.len());
        for vertex in self.0.iter().map(Packed::from) {
            let [x, y, z] = vertex.pos.map(f32::to_bits);
            let key = (x ^ y.rotate_left(11) ^ z.rotate_left(22)).wrapping_mul(0x9e3779b9);
            let slot = &mut recent[(key >> (32 - SLOTS.ilog2())) as usize];
            if vertices.get(*slot as usize) != Some(&vertex) {
                *slot = vertices.len() as u32;
                vertices.push(vertex);
            }
            indices.push(*slot);
        }
        (vertices, indices)
    }
}

#[test]
fn indexing_preserves_material_seams_and_the_order_of_faces() {
    let mut mesh = Mesh::default();
    mesh.cuboid(Vec3::ZERO, Vec3::ONE, 0x645432, 0.);
    let mut seam = mesh.0[0];
    seam.surface[2] = 19.;
    mesh.0.push(seam);
    let (vertices, indices) = mesh.indexed();
    assert!(vertices.len() < mesh.0.len());
    let expanded: Vec<_> = indices.iter().map(|&i| vertices[i as usize]).collect();
    let packed: Vec<_> = mesh.0.iter().map(Packed::from).collect();
    assert_eq!(expanded, packed);
}

/// O mundo como a placa o lê: nada do que o sombreador decide por limiar pode mudar.
#[cfg(feature = "checks")]
pub fn packs_without_loss(mesh: &Mesh) {
    // Os limiares de metal em light.wgsl. O asfalto é 0,29 com folga dos dois lados.
    let mut limits = vec![0.2805, 0.2995];
    let shader: String = include_str!("light.wgsl").split_whitespace().collect();
    for (at, name) in shader.match_indices("metal") {
        let rest = &shader[at + name.len()..];
        let rest = rest.strip_prefix("_of(n)").unwrap_or(rest);
        let Some(rest) = rest.strip_prefix(['<', '>']) else {
            continue;
        };
        let end = rest.find(|c: char| !c.is_ascii_digit() && c != '.');
        limits.extend(rest[..end.unwrap_or(rest.len())].parse::<f32>());
    }
    limits.retain(|limit| *limit != 0.);
    assert!(limits.len() > 10);
    for limit in &limits {
        let step = (limit * 1000.).fract();
        assert!((step - 0.5).abs() < 0.01, "{limit} cai em cima de um passo");
    }
    for vertex in &mesh.0 {
        let packed = Packed::from(vertex);
        assert_eq!(packed.pos, vertex.pos);
        assert_eq!(packed.surface, vertex.surface[..2]);
        assert_eq!(f32::from(packed.color[3]), vertex.surface[2]);
        let [x, y, z, metal] = packed.normal.map(|v| f32::from(v) / 32767.);
        let (normal, was) = (Vec3::new(x, y, z), Vec3::from(vertex.normal));
        assert!(normal.distance(was) < 3e-5, "{was} virou {normal}");
        let color = packed.color.map(|v| f32::from(v) / 255.);
        for (now, was) in color.iter().zip(vertex.color) {
            assert!((now - was).abs() < 0.0021, "{was} virou {now}");
        }
        let (metal, was) = (metal * 32.767, vertex.metal);
        let crossed = |limit: &f32| (metal > *limit) != (was > *limit);
        let crossed = limits.iter().find(|limit| crossed(limit));
        assert!(crossed.is_none(), "metal {was} virou {metal}: {crossed:?}");
        assert_eq!(metal < 0., was < 0.);
    }
}
