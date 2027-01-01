//! Peças repetidas do cenário fixo, prontas para a engine.
//!
//! De perto, a peça é a que o código desenhou. Nos outros níveis de detalhe, o que
//! está impresso numa face vira textura: um rótulo tem milhares de triângulos, e a
//! três metros nenhum deles enche um pixel. As faces planas também perdem as
//! divisões que só serviam para variar a cor.

use crate::{
    engine::{Engine, Limits, Placement},
    mesh::{Kit, SLACKS, Vertex},
    rooms::spread,
};
use cosmos_assets::{
    Catalog, Encoding, Frame, Geometry, Influence, Lod, Material, Mesh, Package, Paint, Section,
    Surface, Texture,
};
use glam::{
    Affine3A, IVec2, UVec2, UVec3, Vec2, Vec3, Vec4, Vec4Swizzles, ivec2, uvec2, uvec3, vec2,
};
use std::{
    collections::{BTreeMap, HashMap, HashSet},
    error::Error,
    hash::{BuildHasherDefault, Hasher},
    sync::LazyLock,
};
use wgpu::{Device, Queue};

/// Lado da célula que a engine descarta de uma vez.
const CELL: f32 = 32.;
/// O que se levanta menos que isto de uma face está impresso nela. Um rótulo
/// empilha camadas de tinta para elas não disputarem o mesmo pixel.
const INK: f32 = 0.004;
/// Folga para dizer que um ponto está na face, em metros.
const EDGE: f32 = 0.0005;
/// A camada de tinta mais fina que se desenha fica mais alta que isto.
const LAYER: f32 = 0.0002;
/// Pontos da textura por desvio permitido: na distância em que um nível entra, o
/// desvio dele ocupa 0,8 pixel.
const TEXEL: f32 = 0.75;
/// Amostras por lado de cada ponto da textura.
const SUBS: usize = 4;
/// Pontos que uma face pode gastar na textura.
const LARGEST: f32 = 262_144.;
/// Moldura de cada desenho na textura, que os três níveis dela não atravessam.
const MARGIN: u32 = 4;
const MIPS: u32 = 3;
const WIDTH: u32 = 2048;

type Triangle = [Vertex; 3];

/// Mistura rápida das chaves. A da biblioteca se defende de quem as escolhe para o mal, e
/// aqui elas saem do nosso desenho.
#[derive(Default)]
pub struct Quick(u64);

impl Hasher for Quick {
    fn write(&mut self, bytes: &[u8]) {
        let (words, rest) = bytes.as_chunks::<8>();
        let mut last = [0; 8];
        last[..rest.len()].copy_from_slice(rest);
        for word in words.iter().chain(rest.first().map(|_| &last)) {
            let mixed = self.0.rotate_left(5) ^ u64::from_le_bytes(*word);
            self.0 = mixed.wrapping_mul(0x517c_c1b7_2722_0a95);
        }
    }

    fn finish(&self) -> u64 {
        // A tabela escolhe o lugar pelos bits de baixo, e a conta mistura os de cima.
        self.0.rotate_left(26)
    }
}

pub type QuickMap<K, V> = HashMap<K, V, BuildHasherDefault<Quick>>;
pub type QuickSet<K> = HashSet<K, BuildHasherDefault<Quick>>;

/// Peças assadas e onde cada uma vai.
pub struct Pieces {
    package: Package,
    places: Vec<Vec<Affine3A>>,
    /// O nível mais simples de cada peça, com a cor média no lugar da textura.
    shells: Vec<Vec<Vertex>>,
}

impl Pieces {
    pub fn new(kits: Vec<Kit>) -> Self {
        let workers = std::thread::available_parallelism().map_or(4, usize::from);
        let coarse = SLACKS.len() - 1;
        let fine = spread(kits.len(), workers, |i| Fine::new(&kits[i].sketch[0]));
        let mut baked = spread(kits.len() * coarse, workers, |i| {
            let (kit, level) = (i / coarse, i % coarse + 1);
            simplified(&kits[kit].sketch[level], &fine[kit], SLACKS[level])
        });
        let charts: Vec<&Chart> = baked.iter().flat_map(|simple| &simple.charts).collect();
        let sheet = Sheet::new(&charts);
        let mut first = 0;
        for simple in &mut baked {
            for corner in &mut simple.corners {
                if let Some(print) = &mut corner.print {
                    print.0 += first;
                }
            }
            first += simple.charts.len();
        }

        let mut catalog = Catalog {
            textures: vec![sheet.texture()],
            materials: [Surface::Crafted, Surface::CraftedGlass]
                .map(|surface| Material {
                    name: "Peça".into(),
                    surface,
                    double_sided: true,
                    textures: [Some(0), None, None, None, None],
                    ..Default::default()
                })
                .into(),
            ..Default::default()
        };
        let (mut geometry, mut shells) = (Vec::new(), Vec::new());
        for (kit, simple) in kits.iter().zip(baked.chunks(coarse)) {
            let finest: Vec<Corner> = kit.sketch[0].iter().map(|&v| v.into()).collect();
            let mut levels = vec![(0., packed(&finest, &sheet, 0))];
            for (simple, &error) in simple.iter().zip(&SLACKS[1..]) {
                let level = packed(&simple.corners, &sheet, 0);
                // Nível que não simplificou nada só ocuparia lugar.
                if level.indices.len() < levels[levels.len() - 1].1.indices.len() {
                    levels.push((error, level));
                }
            }
            let shell = simple[coarse - 1].corners.iter();
            shells.push(shell.map(|corner| corner.vertex).collect());
            let at = |pick: fn(Vec3, Vec3) -> Vec3, from: Vec3| {
                let points = kit.sketch[0].iter().map(|v| Vec3::from(v.pos));
                points.fold(from, pick).to_array()
            };
            catalog.meshes.push(Mesh {
                name: String::new(),
                low: at(Vec3::min, Vec3::INFINITY),
                high: at(Vec3::max, Vec3::NEG_INFINITY),
                lods: levels
                    .iter()
                    .map(|(error, level)| Lod {
                        error: *error,
                        vertices: level.positions.len() as u32,
                        indices: level.indices.len() as u32,
                    })
                    .collect(),
                skin: None,
            });
            geometry.push(levels.into_iter().map(|level| level.1).collect());
        }
        Self {
            package: Package {
                catalog,
                geometry,
                mips: vec![sheet.mips],
                ..Default::default()
            },
            places: kits
                .into_iter()
                .map(|kit| kit.places.into_iter().map(Affine3A::from_mat4).collect())
                .collect(),
            shells,
        }
    }

    /// Conta na reserva da engine o que `enter` vai carregar.
    pub fn admit(&self, limits: &mut Limits) {
        let copies: Vec<_> = self.places.iter().map(|all| all.len() as u32).collect();
        limits.admit(&self.package.catalog, &copies);
    }

    /// Todas as cópias no nível mais simples, sem o vidro, para a luz indireta.
    pub fn shells(&self) -> impl Iterator<Item = Vertex> {
        let copies = self.shells.iter().zip(&self.places);
        copies.flat_map(|(shell, places)| {
            places.iter().flat_map(|place| {
                let solid = shell.iter().filter(|vertex| !vertex.is_glass());
                solid.map(|vertex| vertex.moved(place))
            })
        })
    }

    /// Leva as peças à placa. `dark` diz se o sol nunca chega a um ponto.
    pub fn enter(
        self,
        device: &Device,
        queue: &Queue,
        engine: &mut Engine,
        dark: impl Fn(Vec3) -> bool,
    ) -> Result<(), Box<dyn Error>> {
        let meshes = self.package.catalog.meshes.iter();
        let ends: Vec<_> = meshes
            .map(|mesh| [mesh.low, mesh.high].map(Vec3::from))
            .collect();
        let loaded = engine.load(device, queue, self.package);
        let models = loaded.map_err(|_| "a reserva da engine não contou as peças")?;
        let mut cells: BTreeMap<[i32; 2], Vec<Placement>> = BTreeMap::new();
        for ((model, places), ends) in models.models.zip(self.places).zip(ends) {
            for place in places {
                let at = place.translation;
                let dark = ends.iter().all(|end| dark(place.transform_point3(*end)));
                let cell = [at.x, at.z].map(|v| (v / CELL).floor() as i32);
                cells.entry(cell).or_default().push(Placement {
                    model,
                    place,
                    maps: if dark { 0 } else { u8::MAX },
                    ..Default::default()
                });
            }
        }
        for pieces in cells.values() {
            let sector = engine.insert(queue, pieces);
            sector.map_err(|_| "a reserva da engine não contou os lugares das peças")?;
        }
        Ok(())
    }
}

/// Vértice de um nível pronto. O que está impresso na face vem de um desenho, em
/// pontos a partir do canto dele.
#[derive(Clone, Copy)]
pub struct Corner {
    pub vertex: Vertex,
    pub print: Option<(usize, Vec2)>,
    /// Juntas que o puxam, nas peças que se mexem.
    pub pull: [Influence; 2],
}

impl From<Vertex> for Corner {
    fn from(vertex: Vertex) -> Self {
        Self {
            vertex,
            print: None,
            pull: Default::default(),
        }
    }
}

#[derive(Default)]
struct Simple {
    corners: Vec<Corner>,
    charts: Vec<Chart>,
}

/// Metal, em milésimos, e família de acabamento.
type Coat = [i16; 2];

/// O que está impresso numa face, visto de frente.
pub struct Chart {
    size: UVec2,
    /// Cor de cada ponto e qual dos acabamentos é o dele: a borda de aço de uma lata não brilha
    /// como o rótulo ao lado.
    ink: Vec<[u8; 4]>,
    coats: Vec<Coat>,
}

/// Triângulo com o que as contas pedem dele.
struct Face {
    corners: [Vec3; 3],
    /// Do lado que os vértices mandam: o enrolamento nem sempre concorda.
    normal: Vec3,
    /// Plano de cada aresta, virado para dentro.
    sides: [Vec4; 3],
    low: Vec3,
    high: Vec3,
    area: f32,
    source: Triangle,
}

impl Face {
    fn new(source: &Triangle) -> Option<Self> {
        let mut source = *source;
        let [a, b, c] = source.map(|v| Vec3::from(v.pos));
        let cross = (b - a).cross(c - a);
        let outward: Vec3 = source.iter().map(|v| Vec3::from(v.normal)).sum();
        let normal = cross.try_normalize()?;
        let area = cross.length() * 0.5;
        if area < 1e-9 {
            return None;
        }
        let normal = if normal.dot(outward) < 0. {
            source.swap(1, 2);
            -normal
        } else {
            normal
        };
        let corners = source.map(|v| Vec3::from(v.pos));
        let sides = [0, 1, 2].map(|i| {
            let (p, q) = (corners[i], corners[(i + 1) % 3]);
            let inward = normal.cross(q - p).normalize_or_zero();
            inward.extend(-inward.dot(p))
        });
        Some(Self {
            corners,
            normal,
            sides,
            low: corners[0].min(corners[1]).min(corners[2]),
            high: corners[0].max(corners[1]).max(corners[2]),
            area,
            source,
        })
    }

    fn height(&self, p: Vec3) -> f32 {
        (p - self.corners[0]).dot(self.normal)
    }

    /// `p` está na coluna que sobe desta face, com `edge` de folga em volta dela.
    fn holds(&self, p: Vec3, edge: f32) -> bool {
        // O plano da aresta contém a normal: a altura não muda a conta.
        self.sides.iter().all(|s| s.xyz().dot(p) + s.w > -edge)
    }

    /// Tela e placa de luz não se apagam na face em que estão, e o vidro também
    /// deixa ver o que há atrás.
    fn plain(&self) -> bool {
        self.source[0].metal < 1.35 && !self.source[0].is_glass()
    }
}

fn faces(vertices: &[Vertex]) -> Vec<Face> {
    let triangles = vertices.as_chunks::<3>().0;
    triangles.iter().filter_map(Face::new).collect()
}

/// O desenho mais fino, com a caixa de cada punhado de faces. Elas vêm na ordem em que foram
/// desenhadas: quem é vizinho na lista é vizinho na peça.
struct Fine {
    faces: Vec<Face>,
    boxes: Vec<[Vec3; 2]>,
}

impl Fine {
    const HANDFUL: usize = 64;

    fn new(vertices: &[Vertex]) -> Self {
        let faces = faces(vertices);
        let around = |some: &[Face]| {
            let empty = [Vec3::INFINITY, Vec3::NEG_INFINITY];
            some.iter().fold(empty, |[low, high], face| {
                [low.min(face.low), high.max(face.high)]
            })
        };
        let boxes = faces.chunks(Self::HANDFUL).map(around).collect();
        Self { faces, boxes }
    }

    /// Quem toca a caixa de `low` a `high`, na ordem do desenho.
    fn near(&self, low: Vec3, high: Vec3) -> impl Iterator<Item = &Face> {
        let touches = move |[from, to]: [Vec3; 2]| from.cmple(high).all() && to.cmpge(low).all();
        let handfuls = self.faces.chunks(Self::HANDFUL).zip(&self.boxes);
        handfuls
            .filter(move |(_, ends)| touches(**ends))
            .flat_map(|(some, _)| some)
            .filter(move |face| touches([face.low, face.high]))
    }
}

/// Quem ficou na malha e pode segurar tinta, por pedaço do espaço.
struct Floors {
    low: Vec3,
    side: f32,
    count: UVec3,
    cells: Vec<Vec<u32>>,
}

impl Floors {
    fn new(faces: &[Face]) -> Self {
        let ends = faces.iter().map(|face| [face.low, face.high]);
        let ends = ends.reduce(|a, b| [a[0].min(b[0]), a[1].max(b[1])]);
        let [low, high] = ends.unwrap_or_default();
        // Uma célula por face: numa cerca comprida, dividir por igual os três lados deixaria
        // centenas delas em cada uma.
        let split = |side: f32| ((high - low) / side).as_uvec3() + 1;
        let mut side = (high - low).max_element().max(1e-3);
        while side > 1e-3 && split(side).element_product() < faces.len() as u32 {
            side *= 0.7;
        }
        let count = split(side);
        Self {
            low,
            side,
            count,
            cells: vec![Vec::new(); count.element_product() as usize],
        }
    }

    /// Procura-se pela face `i` de `below` a `above` do plano dela, com `edge` de folga em
    /// volta.
    fn add(&mut self, i: usize, face: &Face, [below, above]: [f32; 2], edge: f32) {
        let ends = [face.normal * below, face.normal * above];
        let from = self.cell(face.low + ends[0].min(ends[1]) - edge);
        let to = self.cell(face.high + ends[0].max(ends[1]) + edge);
        for z in from.z..=to.z {
            for y in from.y..=to.y {
                for x in from.x..=to.x {
                    let at = self.index(uvec3(x, y, z));
                    self.cells[at].push(i as u32);
                }
            }
        }
    }

    fn cell(&self, p: Vec3) -> UVec3 {
        let cell = ((p - self.low) / self.side).max(Vec3::ZERO);
        cell.as_uvec3().min(self.count - 1)
    }

    fn index(&self, cell: UVec3) -> usize {
        (cell.x + self.count.x * (cell.y + self.count.y * cell.z)) as usize
    }

    fn under(&self, p: Vec3) -> impl Iterator<Item = usize> {
        let cell = &self.cells[self.index(self.cell(p))];
        cell.iter().map(|&i| i as usize)
    }
}

/// De quem se levanta tão pouco de outra face que passa a ser desenho nela, qual é ela. Só
/// segura quem foi desenhado antes: a parede que a folga dobrou passa por cima do próprio
/// rótulo aqui e ali, e viraria tinta dele. E só quem ficou na malha: numa pilha de panos, de
/// um em um, o de cima desceria até o de baixo.
fn printed(faces: &[Face], slack: f32) -> Vec<Option<usize>> {
    let rise = slack.max(INK);
    // Face curva: a corda de quem está embaixo passa uma folga por dentro da curva, e a de
    // quem está impresso a acompanha mais de perto.
    let heights = [-slack.min(0.005), slack + INK];
    // Com menos lados a quina da parede recua, e a tinta que ia até ela sobra para fora.
    let edge = EDGE.max(slack * 0.1);
    let screens: Vec<&Face> = faces.iter().filter(|face| !face.plain()).collect();
    let mut floors = Floors::new(faces);
    let mut out = vec![None; faces.len()];
    for (i, face) in faces.iter().enumerate().filter(|(_, face)| face.plain()) {
        // A que altura `p` está de `base`, se ela segura a face ali.
        let held = |base: &Face, p: Vec3, inner: bool| {
            let height = base.height(p);
            // Em volta de uma quina, a tinta de cima sobra mais que a de baixo.
            let edge = edge + height.clamp(0., INK);
            if !(heights[0]..=heights[1]).contains(&height) || !base.holds(p, edge) {
                return None;
            }
            let ends = face.corners.map(|p| base.height(p));
            // Quem encosta no plano pode ser a lasca ao lado, e não em cima: sumiria, e
            // a peça ficava com uma fresta. O meio dela tem de estar dentro à risca.
            if inner && ends.iter().any(|end| *end < LAYER) && !base.holds(p, 1e-5) {
                return None;
            }
            let facing = base.normal.dot(face.normal);
            let above = facing > 0.999 || ends.iter().any(|end| *end > 5e-5);
            let flat = above && (-5e-5..=rise).contains(&height);
            (flat || (0.9..0.99999).contains(&facing)).then_some(height.abs())
        };
        // Parede curva vem em pedaços menores que a tinta que está nela, mas o pano estendido
        // sobre ripas não é desenho nelas.
        let broad = |j: usize| faces[j].area >= face.area * 0.1;
        let [a, b, c] = face.corners;
        let middle = (a + b + c) / 3.;
        // A mais próxima: a tinta de uma caixa iria parar no forro, atrás da parede.
        let near = floors
            .under(middle)
            .filter_map(|j| Some((held(&faces[j], middle, true)?, j)))
            .min_by(|a, b| a.0.total_cmp(&b.0));
        // Em volta, a tinta pode passar para o outro lado de uma quina, mas a barra de uma
        // parede não se apoia no chão.
        let along = |p: Vec3, base: usize| {
            floors.under(p).any(|j| {
                let alike = |normal: Vec3| faces[j].normal.dot(normal) > 0.5;
                broad(j)
                    && (alike(face.normal) || alike(faces[base].normal))
                    && held(&faces[j], p, false).is_some()
            })
        };
        let around = [a, b, c, (a + b) * 0.5, (b + c) * 0.5, (c + a) * 0.5];
        // O que está na frente de uma tela ou de um vidro iria parar atrás dele.
        let before = || {
            screens.iter().any(|screen| {
                screen.holds(middle, EDGE)
                    && screen.normal.dot(face.normal) > 0.9
                    && (0. ..=rise).contains(&screen.height(middle))
            })
        };
        out[i] = near
            .map(|(_, base)| base)
            .filter(|&base| broad(base) && around.into_iter().all(|p| along(p, base)) && !before());
        if out[i].is_none() {
            floors.add(i, face, heights, edge + INK);
        }
    }
    out
}

/// Faces vizinhas que olham quase para o mesmo lado, a partir da maior.
fn regions(faces: &[Face], base: &[usize]) -> Vec<Vec<usize>> {
    const FLAT: f32 = 0.94;
    let mut points: QuickMap<[i32; 3], u32> = Default::default();
    let mut edges: QuickMap<[u32; 2], Vec<usize>> = Default::default();
    let sides: Vec<[[u32; 2]; 3]> = base
        .iter()
        .map(|&i| {
            let ids = faces[i].corners.map(|p| {
                let next = points.len() as u32;
                let key = (p * 1e4).round().as_ivec3().to_array();
                *points.entry(key).or_insert(next)
            });
            [0, 1, 2].map(|k| {
                let (a, b) = (ids[k], ids[(k + 1) % 3]);
                [a.min(b), a.max(b)]
            })
        })
        .collect();
    for (at, sides) in sides.iter().enumerate() {
        for side in sides {
            edges.entry(*side).or_default().push(at);
        }
    }
    let mut order: Vec<usize> = (0..base.len()).collect();
    order.sort_by(|&a, &b| faces[base[b]].area.total_cmp(&faces[base[a]].area));
    let mut taken = vec![false; base.len()];
    let mut out = Vec::new();
    for seed in order {
        if taken[seed] {
            continue;
        }
        taken[seed] = true;
        let first = &faces[base[seed]];
        let mut region = vec![seed];
        let mut next = 0;
        while next < region.len() {
            for side in sides[region[next]] {
                for &at in &edges[&side] {
                    let face = &faces[base[at]];
                    if !taken[at]
                        && face.normal.dot(first.normal) > FLAT
                        && face.plain() == first.plain()
                    {
                        taken[at] = true;
                        region.push(at);
                    }
                }
            }
            next += 1;
        }
        out.push(region.into_iter().map(|at| base[at]).collect());
    }
    out
}

/// Plano de um desenho: de onde ele começa, os eixos e o tamanho em metros.
struct Plane {
    origin: Vec2,
    across: Vec3,
    up: Vec3,
    normal: Vec3,
    size: Vec2,
}

impl Plane {
    fn new(faces: &[Face], region: &[usize]) -> Self {
        let seed = &faces[region[0]];
        let [a, b, c] = seed.corners;
        let sides = [b - a, c - b, a - c];
        let longest = |x: &Vec3, y: &Vec3| x.length_squared().total_cmp(&y.length_squared());
        // Num retângulo cortado em dois a maior aresta é a diagonal.
        let mut sorted = sides;
        sorted.sort_by(longest);
        let across = sorted[1].normalize_or(Vec3::X);
        let up = seed.normal.cross(across);
        let flat = |p: Vec3| vec2(p.dot(across), p.dot(up));
        let points = region.iter().flat_map(|&i| faces[i].corners).map(flat);
        let (low, high) = points.fold((Vec2::INFINITY, Vec2::NEG_INFINITY), |(low, high), p| {
            (low.min(p), high.max(p))
        });
        Self {
            origin: low,
            across,
            up,
            normal: seed.normal,
            size: high - low,
        }
    }

    /// Pontos da textura que mostra a face com `slack` de desvio.
    fn shot(&self, slack: f32) -> UVec2 {
        let mut size = self.size / (slack * TEXEL);
        while size.element_product() > LARGEST {
            size *= 0.5;
        }
        size.ceil().as_uvec2().max(UVec2::ONE)
    }

    /// Metros a partir do canto, e a altura sobre a face de onde ele saiu.
    fn at(&self, p: Vec3) -> Vec3 {
        (vec2(p.dot(self.across), p.dot(self.up)) - self.origin).extend(p.dot(self.normal))
    }
}

/// Um nível de detalhe com o que é impresso já em desenhos, que são fotos do desenho mais fino.
fn simplified(vertices: &[Vertex], fine: &Fine, slack: f32) -> Simple {
    let faces = faces(vertices);
    let below = printed(&faces, slack);
    let base: Vec<usize> = (0..faces.len()).filter(|&i| below[i].is_none()).collect();
    let regions = regions(&faces, &base);
    let mut home = vec![0; faces.len()];
    for (at, region) in regions.iter().enumerate() {
        region.iter().for_each(|&i| home[i] = at);
    }
    let mut prints = vec![Vec::new(); regions.len()];
    for (i, below) in below.iter().enumerate() {
        if let Some(below) = below {
            prints[home[*below]].push(i);
        }
    }
    let mut out = Simple::default();
    let plain = |i: &usize| faces[*i].source.map(Corner::from);
    for (region, prints) in regions.iter().zip(prints) {
        if !faces[region[0]].plain() {
            out.corners.extend(region.iter().flat_map(plain));
            continue;
        }
        let plane = Plane::new(&faces, region);
        let mut corners: Vec<Corner> = match whole(&faces, region, &plane, slack) {
            Some(quad) => [0, 1, 2, 0, 2, 3].map(|k| quad[k].into()).into(),
            None => region.iter().flat_map(plain).collect(),
        };
        let size = plane.shot(slack);
        let shown = (!prints.is_empty() || region.len() > 2 && varied(&faces, region))
            .then(|| Film::expose(&faces, region, fine, &plane, slack, size));
        let Some((average, coat, chart)) = shown.and_then(Film::develop) else {
            out.corners.extend(corners);
            out.corners.extend(prints.iter().flat_map(plain));
            continue;
        };
        let scale = size.as_vec2() / plane.size.max(Vec2::splat(1e-6));
        let [metal, family] = coat.map(f32::from);
        for corner in &mut corners {
            corner.vertex.color = average.to_array();
            corner.vertex.metal = metal / 1000.;
            corner.vertex.surface[2] = family;
            if chart.is_some() {
                let at = plane.at(corner.vertex.pos.into()).truncate() * scale;
                corner.print = Some((out.charts.len(), at));
            }
        }
        out.charts.extend(chart);
        out.corners.extend(corners);
    }
    out
}

/// A cor muda dentro da região.
fn varied(faces: &[Face], region: &[usize]) -> bool {
    let first = Vec3::from(faces[region[0]].source[0].color);
    let mut colors = region.iter().flat_map(|&i| faces[i].source);
    colors.any(|v| (Vec3::from(v.color) - first).abs().max_element() > 0.02)
}

/// Os quatro cantos, se a região é um retângulo plano dividido à toa.
fn whole(faces: &[Face], region: &[usize], plane: &Plane, slack: f32) -> Option<[Vertex; 4]> {
    let area: f32 = region.iter().map(|&i| faces[i].area).sum();
    if region.len() < 3 || area < plane.size.element_product() * 0.985 {
        return None;
    }
    let points = || region.iter().flat_map(|&i| faces[i].source);
    let level = plane.at(faces[region[0]].corners[0]).z;
    if points().any(|v| (plane.at(v.pos.into()).z - level).abs() > slack * 0.5) {
        return None;
    }
    let nearest = |x: f32, y: f32| {
        let goal = plane.size * vec2(x, y);
        let far = |v: &Vertex| {
            let at = plane.at(v.pos.into()).truncate();
            at.distance_squared(goal)
        };
        points().min_by(|a, b| far(a).total_cmp(&far(b)))
    };
    Some([
        nearest(0., 0.)?,
        nearest(1., 0.)?,
        nearest(1., 1.)?,
        nearest(0., 1.)?,
    ])
}

/// Desenho em revelação: a face vista de frente, com várias amostras por ponto.
struct Film {
    size: UVec2,
    side: IVec2,
    /// Altura da face, ou menos infinito fora dela.
    floor: Vec<f32>,
    /// Altura do que está por cima. A cor dele, em sRGB, e o número do acabamento.
    top: Vec<f32>,
    ink: Vec<[u8; 4]>,
    coats: Vec<Coat>,
}

impl Film {
    /// A região e o que o desenho mais fino mostra nela. Num nível de longe a parede e o papel
    /// colado nela se dobram em cortes diferentes, e a parede atravessava o papel.
    fn expose(
        faces: &[Face],
        region: &[usize],
        fine: &Fine,
        plane: &Plane,
        slack: f32,
        size: UVec2,
    ) -> Self {
        let rise = slack + INK + 1e-4;
        let dip = slack + 1e-4;
        let (mut low, mut high) = (Vec3::INFINITY, Vec3::NEG_INFINITY);
        for &i in region {
            low = low.min(faces[i].low);
            high = high.max(faces[i].high);
        }
        let reach = Vec3::splat(rise);
        let near = fine.near(low - reach, high + reach);
        // De frente se vê a face mais alta, para qualquer lado que ela olhe.
        let over = near.filter(|face| face.plain() && face.normal.dot(plane.normal).abs() > 0.3);
        let side = (size * SUBS as u32).as_ivec2();
        let count = (side.x * side.y) as usize;
        let mut film = Self {
            size,
            side,
            floor: vec![f32::NEG_INFINITY; count],
            top: vec![f32::NEG_INFINITY; count],
            ink: vec![[0; 4]; count],
            coats: Vec::new(),
        };
        let scale = side.as_vec2() / plane.size.max(Vec2::splat(1e-6));
        for &i in region {
            film.paint(&faces[i], plane, scale, |floor, _, height| {
                *floor = floor.max(height);
                true
            });
        }
        // Onde o desenho não tem nada fica o que a região traz.
        film.top.fill(f32::NEG_INFINITY);
        for face in over {
            film.paint(face, plane, scale, |floor, top, height| {
                (*floor - dip..=*floor + rise).contains(&height) && height >= top - 1e-6
            });
        }
        film
    }

    /// `accept` recebe a altura da face, a do que está por cima e a nova.
    fn paint(
        &mut self,
        face: &Face,
        plane: &Plane,
        scale: Vec2,
        accept: impl Fn(&mut f32, f32, f32) -> bool,
    ) {
        let Vertex { metal, surface, .. } = face.source[0];
        // Metal negativo é o que o vento balança, e brilha como zero.
        let key = [(metal.max(0.) * 1000.).round() as i16, surface[2] as i16];
        let coat = position(&mut self.coats, key);
        let points = face.corners.map(|p| plane.at(p));
        let [a, b, c] = points.map(|p| p.truncate() * scale);
        let whole = (b - a).perp_dot(c - a);
        if whole.abs() < 1e-6 {
            return;
        }
        let low = a.min(b).min(c).floor().as_ivec2().max(IVec2::ZERO);
        let high = a.max(b).max(c).ceil().as_ivec2().min(self.side);
        let colors = face.source.map(|v| Vec3::from(v.color) * 255. + 0.5);
        for y in low.y..high.y {
            for x in low.x..high.x {
                let p = vec2(x as f32 + 0.5, y as f32 + 0.5);
                let v = (p - a).perp_dot(c - a) / whole;
                let w = (b - a).perp_dot(p - a) / whole;
                let u = 1. - v - w;
                if u.min(v).min(w) < -1e-4 {
                    continue;
                }
                let at = (y * self.side.x + x) as usize;
                let height = points[0].z * u + points[1].z * v + points[2].z * w;
                if accept(&mut self.floor[at], self.top[at], height) {
                    self.top[at] = height;
                    let [r, g, b] = (colors[0] * u + colors[1] * v + colors[2] * w).to_array();
                    self.ink[at] = [r as u8, g as u8, b as u8, coat];
                }
            }
        }
    }

    /// Cor média, em sRGB, o acabamento que cobre mais, e o desenho, se algum dos dois varia.
    /// Nada, se a face é fina demais para a foto.
    fn develop(self) -> Option<(Vec3, Coat, Option<Chart>)> {
        let covered = |sample: &usize| self.floor[*sample].is_finite();
        let mut seen = vec![0_u32; self.coats.len()];
        for sample in (0..self.ink.len()).filter(covered) {
            seen[usize::from(self.ink[sample][3])] += 1;
        }
        let most = (0..seen.len()).max_by_key(|&coat| seen[coat])?;
        let count: u32 = seen.iter().sum();
        if count == 0 {
            return None;
        }
        let light: [f32; 256] = std::array::from_fn(|v| linear(Vec3::splat(v as f32 / 255.)).x);
        let (width, height) = (self.size.x as usize, self.size.y as usize);
        let row = self.side.x as usize;
        let mut total = Vec3::ZERO;
        let mut ink: Vec<Option<[u8; 4]>> = (0..width * height)
            .map(|at| {
                let first = at / width * SUBS * row + at % width * SUBS;
                let samples = (0..SUBS).flat_map(|y| first + y * row..first + y * row + SUBS);
                let (sum, hits) =
                    samples
                        .filter(covered)
                        .fold((Vec3::ZERO, 0.), |(sum, hits), sample| {
                            let [r, g, b, _] = self.ink[sample].map(|v| light[usize::from(v)]);
                            (sum + Vec3::new(r, g, b), hits + 1.)
                        });
                total += sum;
                // Acabamento não tem média: vale o do meio do ponto.
                let middle = first + SUBS / 2 * (row + 1);
                let coat = if covered(&middle) {
                    self.ink[middle][3]
                } else {
                    most as u8
                };
                let [r, g, b] = bytes(sum / hits);
                (hits > 0.).then_some([r, g, b, coat])
            })
            .collect();
        let average = coded(total / count as f32);
        let even = |&[r, g, b, coat]: &[u8; 4]| {
            let color = Vec3::from([r, g, b].map(f32::from)) / 255.;
            usize::from(coat) == most && (color - average).abs().max_element() < 0.02
        };
        if ink.iter().flatten().all(even) {
            return Some((average, self.coats[most], None));
        }
        // Fora da face vale o vizinho mais próximo, para a borda não puxar outra cor.
        let mut front: Vec<usize> = (0..ink.len()).filter(|&at| ink[at].is_some()).collect();
        let mut next = 0;
        while let Some(&at) = front.get(next) {
            next += 1;
            let (x, y) = (at % width, at / width);
            let around = [
                (x > 0).then(|| at - 1),
                (x + 1 < width).then(|| at + 1),
                (y > 0).then(|| at - width),
                (y + 1 < height).then(|| at + width),
            ];
            for near in around.into_iter().flatten() {
                if ink[near].is_none() {
                    ink[near] = ink[at];
                    front.push(near);
                }
            }
        }
        let coat = self.coats[most];
        let chart = Chart {
            size: self.size,
            ink: ink.into_iter().flatten().collect(),
            coats: self.coats,
        };
        Some((average, coat, Some(chart)))
    }
}

/// Lugar de um acabamento na lista, que cresce se ele é novo.
fn position(coats: &mut Vec<Coat>, coat: Coat) -> u8 {
    let known = coats.iter().position(|known| *known == coat);
    let at = known.unwrap_or_else(|| {
        coats.push(coat);
        coats.len() - 1
    });
    at.try_into().unwrap_or(u8::MAX)
}

fn linear(c: Vec3) -> Vec3 {
    // A mesma aproximação de linear_rgb, em light.wgsl.
    c * (c * (c * 0.305_306 + 0.682_171_1) + 0.012_522_878)
}

fn coded(c: Vec3) -> Vec3 {
    let root = |v: f32| {
        let v = v.clamp(0., 1.);
        // Inversa da aproximação: dois passos de Newton a partir da potência.
        let mut s = v.powf(1. / 2.2);
        for _ in 0..2 {
            let value = s * (s * (s * 0.305_306 + 0.682_171_1) + 0.012_522_878);
            let slope = s * (s * 0.915_918 + 1.364_342_2) + 0.012_522_878;
            s -= (value - v) / slope;
        }
        s.clamp(0., 1.)
    };
    Vec3::from_array(c.to_array().map(root))
}

/// `coded` de cada canal, em bytes. Uma folha tem milhões de pontos, e a potência pesava neles.
fn bytes(c: Vec3) -> [u8; 3] {
    /// A partir de que luz começa cada byte, fora o zero.
    static EDGES: LazyLock<[f32; 255]> = LazyLock::new(|| {
        std::array::from_fn(|byte| linear(Vec3::splat((byte as f32 + 0.5) / 255.)).x)
    });
    let edges = &*EDGES;
    let byte = |light: f32| edges.partition_point(|edge| *edge <= light) as u8;
    c.to_array().map(byte)
}

/// Todos os desenhos numa textura só: trocar de peça não troca de material. A primeira linha
/// é a lista dos acabamentos, que o alfa de cada ponto escolhe.
pub struct Sheet {
    height: u32,
    /// Canto de cada desenho, já sem a moldura.
    spots: Vec<UVec2>,
    pub mips: Vec<Vec<u8>>,
}

impl Sheet {
    pub fn new(charts: &[&Chart]) -> Self {
        let space = |chart: &Chart| {
            let side = |n: u32| (n + MARGIN * 2).next_multiple_of(MARGIN);
            uvec2(side(chart.size.x), side(chart.size.y))
        };
        let mut coats = Vec::new();
        let own: Vec<Vec<u8>> = charts
            .iter()
            .map(|chart| {
                let places = chart.coats.iter().map(|coat| position(&mut coats, *coat));
                places.collect()
            })
            .collect();
        let mut order: Vec<usize> = (0..charts.len()).collect();
        order.sort_by_key(|&i| std::cmp::Reverse(space(charts[i]).y));
        let mut spots = vec![UVec2::ZERO; charts.len()];
        let (mut x, mut y, mut row) = (0, MARGIN, 0);
        for i in order {
            let size = space(charts[i]);
            if x + size.x > WIDTH {
                (x, y, row) = (0, y + row, 0);
            }
            row = row.max(size.y);
            spots[i] = uvec2(x, y) + MARGIN;
            x += size.x;
        }
        let whole = uvec2(WIDTH, y + row);
        let mut pixels = vec![[0_u8; 4]; whole.element_product() as usize];
        for ([metal, family], pixel) in coats.iter().zip(&mut pixels) {
            let [low, high] = metal.to_le_bytes();
            *pixel = [low, high, *family as u8, 0];
        }
        for ((chart, spot), own) in charts.iter().zip(&spots).zip(&own) {
            let size = chart.size.as_ivec2();
            let margin = MARGIN as i32;
            for y in -margin..size.y + margin {
                for x in -margin..size.x + margin {
                    let from = ivec2(x, y).clamp(IVec2::ZERO, size - 1);
                    let [r, g, b, coat] = chart.ink[(from.y * size.x + from.x) as usize];
                    let to = spot.as_ivec2() + ivec2(x, y);
                    let coat = own[usize::from(coat)];
                    pixels[(to.y * WIDTH as i32 + to.x) as usize] = [r, g, b, coat];
                }
            }
        }
        let mut mips = vec![pixels.as_flattened().to_vec()];
        let mut size = whole;
        for _ in 1..MIPS {
            let half = size / 2;
            let color = |x: u32, y: u32| {
                let [r, g, b, _] = pixels[(y * size.x + x) as usize];
                linear(Vec3::new(r.into(), g.into(), b.into()) / 255.)
            };
            let smaller = (0..half.y).flat_map(|y| {
                (0..half.x).map(move |x| (x * 2, y * 2)).map(|(x, y)| {
                    let sum = color(x, y) + color(x + 1, y) + color(x, y + 1) + color(x + 1, y + 1);
                    let [r, g, b] = bytes(sum * 0.25);
                    [r, g, b, 255]
                })
            });
            pixels = smaller.collect();
            mips.push(pixels.as_flattened().to_vec());
            size = half;
        }
        Self {
            height: whole.y,
            spots,
            mips,
        }
    }

    pub fn texture(&self) -> Texture {
        Texture {
            name: "Impressos das peças".into(),
            encoding: Encoding::Plain,
            width: WIDTH,
            height: self.height,
            mips: MIPS,
        }
    }
}

/// Malha indexada, com o vértice como `crafted_vertex` o lê. `reach` é quantas juntas
/// puxam cada um.
pub fn packed(corners: &[Corner], sheet: &Sheet, reach: u32) -> Geometry {
    let mut out = Geometry {
        reach,
        ..Default::default()
    };
    let mut known: QuickMap<[u32; 10], u32> = Default::default();
    for (material, glass) in [(0, false), (1, true)] {
        let first = out.indices.len() as u32;
        for face in corners.as_chunks::<3>().0 {
            if face[0].vertex.is_glass() != glass {
                continue;
            }
            let Some(front) = Face::new(&face.map(|corner| corner.vertex)) else {
                continue;
            };
            let crossed = front.source[1].pos != face[1].vertex.pos;
            for k in if crossed { [0, 2, 1] } else { [0, 1, 2] } {
                let Corner {
                    vertex,
                    print,
                    pull,
                } = &face[k];
                let spot = print.map(|(chart, at)| {
                    let size = vec2(WIDTH as f32, sheet.height as f32);
                    let at = (sheet.spots[chart].as_vec2() + at) / size;
                    let [u, v] = (at * 65535.).round().to_array().map(|v| v as u16);
                    u32::from(u) | u32::from(v) << 16
                });
                let [r, g, b] = vertex.color.map(|c| (c * 255.).round() as u8);
                let color = spot.map_or([r, g, b, 255], u32::to_le_bytes);
                let family = vertex.surface[2] as i16 | i16::from(spot.is_some()) << 8;
                let frame = Frame {
                    tangent: [(vertex.metal * 1000.).round() as i16, family],
                    ..Frame::new(vertex.normal.into(), Vec3::X, 1.)
                };
                let paint = Paint {
                    uv: [vertex.surface[0], vertex.surface[1]],
                    color,
                };
                let [x, y, z] = vertex.pos.map(f32::to_bits);
                let [n, t]: [u32; 2] = bytemuck::cast(frame);
                let [u, v, c]: [u32; 3] = bytemuck::cast(paint);
                let [a, b]: [u32; 2] = bytemuck::cast(*pull);
                let next = out.positions.len() as u32;
                let index = *known.entry([x, y, z, n, t, u, v, c, a, b]).or_insert(next);
                if index == next {
                    out.influences.extend(&pull[..reach as usize]);
                    out.positions.push(vertex.pos);
                    out.frames.push(frame);
                    out.paints.push(paint);
                }
                out.indices.push(index);
            }
        }
        let count = out.indices.len() as u32 - first;
        if count > 0 {
            out.sections.push(Section {
                material,
                first,
                count,
            });
        }
    }
    out
}

#[cfg(feature = "checks")]
#[cfg_attr(not(test), allow(dead_code, unused_imports))]
pub mod tests {
    use super::*;
    use crate::mesh::Mesh as Drawing;
    use glam::{Mat4, vec3};

    /// Foto ortogonal de um nível, com a cor que a placa mostraria em cada ponto.
    fn photo(
        level: &Geometry,
        (sheet, width): (&[u8], usize),
        axis: usize,
        low: Vec3,
        texel: f32,
        size: UVec2,
    ) -> Vec<Vec4> {
        let mut film = vec![Vec4::new(0., 0., 0., f32::INFINITY); (size.x * size.y) as usize];
        let near = if axis < 3 { 1. } else { -1. };
        let flat = |p: Vec3| {
            let p = (p - low) / texel;
            match axis % 3 {
                0 => vec3(p.z, p.y, p.x * near),
                1 => vec3(p.x, p.z, p.y * near),
                _ => vec3(p.x, p.y, p.z * near),
            }
        };
        let rows = sheet.len() / 4 / width;
        for face in level.indices.as_chunks::<3>().0 {
            let face = face.map(|i| i as usize);
            let points = face.map(|i| flat(level.positions[i].into()));
            let [a, b, c] = points.map(|p| p.truncate());
            let whole = (b - a).perp_dot(c - a);
            if whole.abs() < 1e-6 {
                continue;
            }
            let printed = level.frames[face[0]].tangent[1] >> 8 != 0;
            let low = a.min(b).min(c).floor().as_ivec2().max(IVec2::ZERO);
            let high = a.max(b).max(c).ceil().as_ivec2().min(size.as_ivec2());
            for y in low.y..high.y {
                for x in low.x..high.x {
                    let p = vec2(x as f32 + 0.5, y as f32 + 0.5);
                    let v = (p - a).perp_dot(c - a) / whole;
                    let w = (b - a).perp_dot(p - a) / whole;
                    let share = [1. - v - w, v, w];
                    let depth: f32 = (0..3).map(|k| points[k].z * share[k]).sum();
                    let spot = &mut film[(y as u32 * size.x) as usize + x as usize];
                    if share.iter().any(|s| *s < 0.) || depth > spot.w {
                        continue;
                    }
                    let mix = |value: &dyn Fn(usize) -> Vec3| -> Vec3 {
                        (0..3).map(|k| value(face[k]) * share[k]).sum()
                    };
                    let color = if printed {
                        let uv = mix(&|i| {
                            let [a, b, c, d] = level.paints[i].color;
                            let [u, v] = [[a, b], [c, d]].map(|n| f32::from(u16::from_le_bytes(n)));
                            vec3(u, v, 0.) / 65535.
                        });
                        let at =
                            (uv.y * rows as f32) as usize * width + (uv.x * width as f32) as usize;
                        Vec3::from([0, 1, 2].map(|k| f32::from(sheet[at * 4 + k]) / 255.))
                    } else {
                        mix(&|i| {
                            let [r, g, b, _] = level.paints[i].color;
                            vec3(r.into(), g.into(), b.into()) / 255.
                        })
                    };
                    *spot = linear(color).extend(depth);
                }
            }
        }
        film
    }

    /// O desenho e um nível simplificado, na mesma vista, e o tamanho das fotos.
    fn pair(package: &Package, [piece, at, axis]: [usize; 3]) -> (UVec2, [Vec<Vec4>; 2]) {
        let sheet = (
            &package.mips[0][0][..],
            package.catalog.textures[0].width as usize,
        );
        let (mesh, levels) = (&package.catalog.meshes[piece], &package.geometry[piece]);
        let [low, high] = [mesh.low, mesh.high].map(Vec3::from);
        let texel = (mesh.lods[at].error * 0.5).max((high - low).max_element() / 1024.);
        let size = ((high - low) / texel).ceil().as_uvec3();
        let size = size.max(glam::UVec3::ONE);
        let size = [
            uvec2(size.z, size.y),
            uvec2(size.x, size.z),
            uvec2(size.x, size.y),
        ][axis % 3];
        let photos = [&levels[0], &levels[at]];
        let photos = photos.map(|level| photo(level, sheet, axis, low, texel, size));
        (size, photos)
    }

    /// Quantos acabamentos a folha de um pacote lista.
    fn finishes(package: &Package) -> usize {
        let chosen = package.mips[0][0].iter().skip(3).step_by(4);
        chosen.max().map_or(0, |last| usize::from(*last) + 1)
    }

    /// Um nível simplificado ao lado do desenho, numa vista.
    struct Drift {
        /// Diferença média de cor, linear.
        mean: f32,
        /// Parte da vista em que ela passa de um décimo, por mais que se procure em volta o
        /// que o desvio permitido tirou do lugar.
        far: f32,
        /// Peça, nível e lado de onde se olha: de menos X, Y e Z, e depois de mais.
        view: [usize; 3],
    }

    /// Todos os níveis de todas as peças, dos seis lados, a um pixel por desvio permitido.
    /// A vista pequena demais para comparar fica de fora.
    fn drifts(package: &Package, workers: usize) -> Vec<Drift> {
        /// Lado da quadra. A borda de uma letra cai em lados diferentes de um ponto; a
        /// tinta média de uma quadra é a mesma.
        const BLOCK: u32 = 8;
        let pieces = package.geometry.iter().enumerate();
        let views: Vec<[usize; 3]> = pieces
            .flat_map(|(piece, levels)| {
                (6..levels.len() * 6).map(move |at| [piece, at / 6, at % 6])
            })
            .collect();
        let drifts = spread(views.len(), workers, |i| {
            let view = views[i];
            let (size, photos) = pair(package, view);
            let mean = |film: &[Vec4], corner: UVec2| {
                let spots = (0..BLOCK * BLOCK)
                    .map(|k| corner + uvec2(k % BLOCK, k / BLOCK))
                    .filter(|spot| spot.cmplt(size).all())
                    .map(|spot| film[(spot.y * size.x + spot.x) as usize]);
                let (sum, hits) = spots
                    .filter(|spot| spot.w.is_finite())
                    .fold((Vec3::ZERO, 0), |(sum, hits), spot| {
                        (sum + spot.xyz(), hits + 1)
                    });
                (hits > BLOCK * BLOCK / 2).then(|| sum / hits as f32)
            };
            let corners = (0..size.y).step_by(BLOCK as usize).flat_map(|y| {
                let row = (0..size.x).step_by(BLOCK as usize);
                row.map(move |x| uvec2(x, y))
            });
            let [drawn, shown] = &photos;
            let (mut blocks, mut sum, mut lost) = (0, 0., 0);
            for corner in corners {
                let Some(goal) = mean(drawn, corner) else {
                    continue;
                };
                let apart = |corner: UVec2| {
                    mean(shown, corner).map(|shown| (goal - shown).abs().element_sum() / 3.)
                };
                let Some(far) = apart(corner) else {
                    continue;
                };
                blocks += 1;
                sum += far;
                // Dois pontos da foto são um desvio.
                let mut around = (0..25).map(|k| {
                    let corner = corner.as_ivec2() + glam::ivec2(k % 5, k / 5) - 2;
                    corner.max(IVec2::ZERO).as_uvec2()
                });
                let found = |far: Option<f32>| far.is_some_and(|far| far <= 0.1);
                lost += u32::from(far > 0.1 && !around.any(|corner| found(apart(corner))));
            }
            (blocks > 8).then(|| Drift {
                mean: sum / blocks as f32,
                far: lost as f32 / blocks as f32,
                view,
            })
        });
        drifts.into_iter().flatten().collect()
    }

    /// Toda peça repetida do mundo, de perto e de longe, mostra a mesma coisa. Vale a média da
    /// vista e também o pior lugar dela, que a média de uma face grande esconde.
    #[cfg(feature = "checks")]
    pub fn every_level_shows_the_drawing(kits: Vec<Kit>) {
        for place in kits.iter().flat_map(|kit| &kit.places) {
            let sides = [place.x_axis, place.y_axis, place.z_axis].map(|side| side.truncate());
            let scale = sides[0].length();
            let even = |v: Vec3| (v.length() - scale).abs() < scale * 1e-3;
            assert!(
                sides.into_iter().all(even) && place.determinant() > 0.,
                "{place}"
            );
        }
        let copies: Vec<_> = kits.iter().map(|kit| kit.places.len()).collect();
        let names: Vec<_> = kits.iter().map(|kit| kit.name.clone()).collect();
        let pieces = Pieces::new(kits);
        let package = &pieces.package;
        let mut report = [[0; 2]; 4];
        for (levels, copies) in package.geometry.iter().zip(copies) {
            for (level, report) in levels.iter().zip(&mut report) {
                report[0] += level.indices.len() / 3;
                report[1] += level.indices.len() / 3 * copies;
                for face in level.indices.as_chunks::<3>().0 {
                    let [a, b, c] = face.map(|i| Vec3::from(level.positions[i as usize]));
                    let normals = face.map(|i| level.frames[i as usize].normal());
                    let normal: Vec3 = normals.into_iter().sum();
                    assert!((b - a).cross(c - a).dot(normal) >= 0.);
                }
            }
        }
        let sheet = &package.catalog.textures[0];
        let coats = finishes(package);
        println!(
            "faces por nível (únicas, com cópias) {report:?}, folha {}x{}, {coats} acabamentos",
            sheet.width, sheet.height
        );
        let mut drifts = drifts(package, 4);
        println!("{} vistas comparadas, as que mais mudaram:", drifts.len());
        assert!(!drifts.is_empty());
        let keys: [fn(&Drift) -> f32; 2] = [|drift| drift.mean, |drift| drift.far];
        let worst = keys.map(|key| {
            drifts.sort_by(|a, b| key(b).total_cmp(&key(a)));
            for Drift { mean, far, view } in &drifts[..16] {
                println!("  {mean:.4} {far:.3} {view:?} {}", names[view[0]]);
            }
            key(&drifts[0])
        });
        // Letra miúda que se suaviza e o avesso de uma folha, por onde a impressão passa, vão a
        // 4% da vista, e não se notam a 3,5 m, onde o primeiro nível entra.
        assert!(worst[0] < 0.06 && worst[1] < 0.05, "{worst:?}");
        assert!(coats < 256, "o alfa da folha só conta até aí");
        let limit = wgpu::Limits::default().max_texture_dimension_2d;
        assert!(
            sheet.height <= limit,
            "a placa não aceita {} linhas",
            sheet.height
        );
    }

    #[test]
    fn print_lands_where_it_was_drawn() {
        let mut drawing = Drawing::default();
        drawing.cuboid(vec3(0., 0.5, 0.), Vec3::new(0.4, 1., 0.2), 0xf0f0f0, 0.);
        // Um selo vermelho de aço no alto, à esquerda de quem olha a face de +Z.
        let (x, y, z) = (-0.1, 0.8, 0.101);
        drawing.quad(
            vec3(x - 0.05, y - 0.05, z),
            vec3(x + 0.05, y - 0.05, z),
            vec3(x + 0.05, y + 0.05, z),
            vec3(x - 0.05, y + 0.05, z),
            0xd01010,
            0.8,
        );
        let simple = simplified(&drawing.0, &Fine::new(&drawing.0), 0.01);
        assert_eq!(simple.charts.len(), 1);
        let chart = &simple.charts[0];
        let seen = |at: Vec3| {
            simple.corners.as_chunks::<3>().0.iter().find_map(|face| {
                let [a, b, c] = face.map(|corner| Vec3::from(corner.vertex.pos));
                let n = (b - a).cross(c - a);
                let v = (at - a).cross(c - a).dot(n) / n.length_squared();
                let w = (b - a).cross(at - a).dot(n) / n.length_squared();
                let inside =
                    v >= 0. && w >= 0. && v + w <= 1. && (at - a).dot(n.normalize()).abs() < 1e-3;
                let spots = face.map(|corner| corner.print);
                let [Some(p), Some(q), Some(r)] = spots else {
                    return None;
                };
                let spot = p.1 * (1. - v - w) + q.1 * v + r.1 * w;
                inside.then(|| {
                    let at = spot.y as u32 * chart.size.x + spot.x as u32;
                    let [r, g, b, coat] = chart.ink[at as usize];
                    ([r, g, b], chart.coats[usize::from(coat)])
                })
            })
        };
        let wall = Some(([0xf0; 3], [0, 0]));
        assert_eq!(
            seen(vec3(-0.1, 0.8, 0.1)),
            Some(([0xd0, 0x10, 0x10], [800, 0]))
        );
        assert_eq!(seen(vec3(0.1, 0.8, 0.1)), wall);
        assert_eq!(seen(vec3(-0.1, 0.3, 0.1)), wall);
        // Na folha, o alfa do ponto leva ao acabamento dele na primeira linha.
        let sheet = Sheet::new(&[chart]);
        let pixels = sheet.mips[0].as_chunks::<4>().0;
        let steel = pixels.iter().find(|pixel| pixel[0] == 0xd0).unwrap();
        let [low, high, family, _] = pixels[usize::from(steel[3])];
        assert_eq!((i16::from_le_bytes([low, high]), family), (800, 0));
    }

    /// De longe a parede redonda e o papel colado nela se dobram em cortes diferentes. O papel
    /// não some dentro da parede, nem as faces dela somem como se fossem tinta.
    #[test]
    fn a_label_stays_on_its_wall_and_the_wall_stays_whole() {
        let wall = |m: &mut Drawing, radius: f32, high: [f32; 2], sides: usize, color: u32| {
            let at = |i: usize| Vec2::from_angle(i as f32 / sides as f32 * std::f32::consts::TAU);
            for i in 0..sides {
                let [a, b] = [at(i), at(i + 1)].map(|v| v * radius);
                let [low, top] = high;
                m.quad(
                    vec3(b.x, low, b.y),
                    vec3(a.x, low, a.y),
                    vec3(a.x, top, a.y),
                    vec3(b.x, top, b.y),
                    color,
                    0.,
                );
            }
        };
        let can = |sides: [usize; 2]| {
            let mut drawing = Drawing::default();
            wall(&mut drawing, 0.05, [0., 0.2], sides[0], 0xf0f0f0);
            for strip in 0..20 {
                let low = 0.05 + strip as f32 * 0.005;
                wall(&mut drawing, 0.0506, [low, low + 0.005], sides[1], 0x1010d0);
            }
            drawing
        };
        let fine = can([48, 48]);
        let coarse = can([8, 12]);
        let simple = simplified(&coarse.0, &Fine::new(&fine.0), 0.01);
        let (mut paper, mut all) = (0, 0);
        for chart in &simple.charts {
            for [r, _, b, _] in &chart.ink {
                all += 1;
                paper += usize::from(*b > 0xa0 && *r < 0x40);
            }
        }
        // O papel cobre metade da altura.
        let share = paper as f32 / all as f32;
        assert!((0.42..0.58).contains(&share), "{share} de {all} pontos");

        // Uma lasca de meio milímetro ao longo da diagonal da chapa.
        let mut plate = Drawing::default();
        let [a, b, c, d, edge] = [[0., 0.], [0.3, 0.], [0.3, 0.3], [0., 0.3], [0.1497, 0.1503]]
            .map(|[x, y]| vec3(x, y, 0.));
        plate.quad(a, b, c, edge, 0xf0f0f0, 0.);
        plate.quad(edge, c, d, a, 0xf0f0f0, 0.);
        assert!(printed(&faces(&plate.0), 0.01).iter().all(Option::is_none));

        // A parede que a folga dobrou em quatro passa por cima do meio do rótulo, e ainda
        // assim é ele que está impresso nela.
        let mut carton = Drawing::default();
        let corners = |low: [f32; 2], high: [f32; 2], z: f32| {
            let [[left, foot], [right, top]] = [low, high];
            [[left, foot], [right, foot], [right, top], [left, top]].map(|[x, y]| vec3(x, y, z))
        };
        let ends = corners([0., 0.], [0.1, 0.2], 0.);
        for i in 0..4 {
            let fold = vec3(0.05, 0.1, 0.004);
            carton.tri(ends[i], ends[(i + 1) % 4], fold, 0xf0f0f0, 0.);
        }
        let [a, b, c, d] = corners([0.01, 0.04], [0.09, 0.16], 0.002);
        carton.quad(a, b, c, d, 0x1010d0, 0.);
        let below = printed(&faces(&carton.0), 0.003);
        let inked: Vec<bool> = below.iter().map(Option::is_some).collect();
        assert_eq!(inked, [false, false, false, false, true, true]);
    }

    /// Atrás da parede em gomos passa um forro inteiriço, maior que cada gomo. A tinta é da
    /// parede: no forro ninguém a veria. E a parede que encosta no fundo da caixa não é tinta
    /// nele.
    #[test]
    fn ink_stays_on_the_face_in_front() {
        let mut carton = Drawing::default();
        let mut sheet = |[left, right]: [f32; 2], z: f32, color: u32| {
            let ends = [[left, 0.], [right, 0.], [right, 0.3], [left, 0.3]];
            let [a, b, c, d] = ends.map(|[x, y]| vec3(x, y, z));
            carton.quad(a, b, c, d, color, 0.);
        };
        for i in 0..10 {
            sheet([0.05 * i as f32, 0.05 * (i + 1) as f32], 0.006, 0xb08050);
        }
        sheet([0., 0.5], 0., 0x604020);
        sheet([0.21, 0.24], 0.0062, 0x101010);
        let below = printed(&faces(&carton.0), 0.01);
        assert_eq!(below[..22], [None; 22]);
        assert!(
            below[22..]
                .iter()
                .all(|base| [Some(8), Some(9)].contains(base))
        );

        // Fundo com 6 mm de borda, e uma parede de tiras de 30 mm que desce até ele.
        let mut case = Drawing::default();
        case.cuboid(
            vec3(0.25, 0.005, -0.05),
            vec3(0.5, 0.006, 0.1),
            0x604020,
            0.,
        );
        let floor = case.0.len() / 3;
        for i in (0..4).rev() {
            let [low, top] = [i, i + 1].map(|i| 0.03 * i as f32);
            let ends = [[0., low], [0.5, low], [0.5, top], [0., top]];
            let [a, b, c, d] = ends.map(|[x, y]| vec3(x, y, 0.004));
            case.quad(a, b, c, d, 0xb08050, 0.);
        }
        let below = printed(&faces(&case.0), 0.01);
        assert!(below[floor..].iter().all(Option::is_none), "{below:?}");
    }

    /// Cada folha da pilha está a menos de uma folga da de baixo, e a de cima não desce até
    /// o chão por isso.
    #[test]
    fn a_pile_keeps_its_height() {
        let mut pile = Drawing::default();
        for i in 0..8 {
            let ends = [[0., 0.], [0.3, 0.], [0.3, 0.3], [0., 0.3]];
            let [a, b, c, d] = ends.map(|[x, y]| vec3(x, y, 0.008 * i as f32));
            pile.quad(a, b, c, d, 0xc4b79f, 0.);
        }
        let faces = faces(&pile.0);
        let below = printed(&faces, 0.01);
        let level = |i: usize| faces[i].corners[0].z;
        let lowered = (0..faces.len()).map(|i| level(i) - level(below[i].unwrap_or(i)));
        assert!(below.iter().any(Option::is_some));
        assert!(lowered.max_by(f32::total_cmp).unwrap() <= 0.01);
        assert!(below.iter().flatten().all(|&base| below[base].is_none()));
    }

    #[test]
    fn every_byte_comes_back_from_light() {
        for byte in 0..=255 {
            let light = linear(Vec3::splat(f32::from(byte) / 255.));
            assert_eq!(bytes(light), [byte; 3]);
        }
        assert_eq!(bytes(vec3(-0.1, 0., 1.2)), [0, 0, 255]);
    }

    #[test]
    fn copies_keep_their_place_through_the_frames_around_them() {
        let mut city = Drawing::scenery();
        let turn = Mat4::from_rotation_y(0.7);
        city.place(Mat4::from_translation(vec3(5., 0., 0.)), |m| {
            m.finish(24., |m| {
                m.repeat("caixa", turn, |m| {
                    m.cuboid(Vec3::Y * 0.1, Vec3::splat(0.2), 0x808080, 0.)
                })
            });
        });
        let kits = city.kits();
        assert_eq!((kits.len(), kits[0].places.len()), (1, 1));
        assert!(
            kits[0].places[0].abs_diff_eq(Mat4::from_translation(vec3(5., 0., 0.)) * turn, 1e-6)
        );
        assert!(
            kits[0]
                .sketch
                .iter()
                .flatten()
                .all(|vertex| vertex.surface[2] == 24.)
        );
    }
}
