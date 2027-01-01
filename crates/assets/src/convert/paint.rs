//! O que a vida depois do surto fez com cada corpo. Parte fica pronta na textura
//! (pele morta, rasgo, encardido) e parte vira o mapa de desgaste, que cada
//! pessoa em cena revela na medida dela: sujeira, sangue e cor da roupa.

use super::{
    ConvertError, Scene,
    atlas::{Atlas, Point, layered, noise},
    cook::smooth_normals,
    dye::{self, Dye},
    image::{Image, linear, srgb},
};
use crate::Surface;
use cosmos_animation::{Part, Role, Skeleton, Transform, role};
use glam::{Vec2, Vec3, Vec4, vec3};

/// Lugar do corpo em repouso, em metros.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Spot {
    pub at: Vec3,
    pub radius: f32,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Stroke {
    /// Infectado: pele sem sangue, olhos turvos, roupa em tom neutro para
    /// receber a cor do indivíduo. A ferida só sangra em quem a tem.
    Dead { wound: Spot, tears: Vec<Spot> },
    /// Sobrevivente: a foto fica como é, e o mapa de desgaste recebe a sujeira, o
    /// sangue e a chuva da partida. `unbrand` cobre as faixas claras do calçado,
    /// que são marca registrada, e `dyes` troca a roupa.
    Living {
        wound: Spot,
        unbrand: bool,
        dyes: Vec<Dye>,
    },
}

pub fn apply(scene: &mut Scene, strokes: &[Stroke]) -> Result<(), ConvertError> {
    strokes.iter().try_for_each(|stroke| person(scene, stroke))
}

/// Pontos do rosto que o esqueleto entrega.
struct Face {
    eyes: [Vec3; 2],
    mouth: Vec3,
    nose: Vec3,
    cheeks: [Vec3; 2],
}

/// Corpo em repouso, com o papel de cada junta.
pub(super) struct Anatomy {
    places: Vec<Vec3>,
    roles: Vec<Option<Role>>,
    names: Vec<String>,
    face: Face,
    pub hips: f32,
}

const LEFT_EYE: [&str; 2] = ["LEye", "eye_l"];
const RIGHT_EYE: [&str; 2] = ["REye", "eye_r"];

impl Anatomy {
    fn new(skeleton: &Skeleton) -> Result<Self, ConvertError> {
        let mut model = vec![Transform::IDENTITY; skeleton.len()];
        skeleton.to_model(skeleton.rest(), &mut model);
        let places: Vec<Vec3> = model.iter().map(|t| t.translation).collect();
        let find = |ends: &[&str]| {
            let joints = skeleton.names().iter().zip(&places);
            let mut joints = joints.filter(|(name, _)| ends.iter().any(|end| name.ends_with(end)));
            joints.next().map(|(_, place)| *place)
        };
        let eyes = find(&LEFT_EYE).zip(find(&RIGHT_EYE));
        let eyes = eyes.ok_or_else(|| ConvertError::new("o rosto não tem as juntas dos olhos"))?;
        // Sem as demais juntas do rosto, vale a proporção de um adulto.
        let between = (eyes.0 + eyes.1) * 0.5;
        let lips = find(&["MUpperLip"]).zip(find(&["MBottomLip"]));
        let cheek = |eye: Vec3| eye + vec3((eye.x - between.x) * 0.3, -0.045, 0.);
        let face = Face {
            mouth: lips.map_or(between + vec3(0., -0.07, -0.03), |l| (l.0 + l.1) * 0.5),
            nose: find(&["MNose"]).unwrap_or(between + vec3(0., -0.038, -0.045)),
            cheeks: [
                find(&["LCheek"]).unwrap_or(cheek(eyes.0)),
                find(&["RCheek"]).unwrap_or(cheek(eyes.1)),
            ],
            eyes: eyes.into(),
        };
        let roles: Vec<_> = skeleton.names().iter().map(|name| role(name)).collect();
        let hips = roles.iter().position(|r| *r == Some(Role::Hips));
        Ok(Self {
            hips: hips.map_or(0.9, |j| places[j].y),
            names: skeleton.names().to_vec(),
            places,
            roles,
            face,
        })
    }

    pub fn part(&self, point: &Point) -> Option<Part> {
        match self.roles[usize::from(point.joint)] {
            Some(Role::Limb(_, part)) => Some(part),
            _ => None,
        }
    }

    /// Crânio, mandíbula e as juntas do rosto, que não têm papel no corpo.
    pub fn on_head(&self, point: &Point) -> bool {
        match self.roles[usize::from(point.joint)] {
            Some(Role::Head) => true,
            None => point.at.y > self.face.mouth.y - 0.06,
            _ => false,
        }
    }

    /// Direção do braço, do ombro ao cotovelo, para o que é manga.
    pub fn sleeve(&self, point: &Point) -> Option<Vec3> {
        let role = self.roles[usize::from(point.joint)]?;
        let Role::Limb(side, Part::UpperArm | Part::LowerArm | Part::Hand) = role else {
            return None;
        };
        let place = |part| {
            let joint = self
                .roles
                .iter()
                .position(|r| *r == Some(Role::Limb(side, part)));
            joint.map(|joint| self.places[joint])
        };
        (place(Part::LowerArm)? - place(Part::UpperArm)?).try_normalize()
    }

    /// Lugar das juntas com o papel dado, dos dois lados.
    fn joints(&self, wanted: impl Fn(Role) -> bool) -> impl Iterator<Item = Vec3> {
        let places = self.places.iter().zip(&self.roles);
        places.filter_map(move |(place, role)| role.is_some_and(&wanted).then_some(*place))
    }

    fn eye(&self, point: &Point) -> Option<Vec3> {
        let joint = usize::from(point.joint);
        let mut ends = LEFT_EYE.iter().chain(&RIGHT_EYE);
        let eye = ends.any(|end| self.names[joint].ends_with(end));
        eye.then(|| self.places[joint])
    }
}

/// Do que é feita a superfície no texel.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Stuff {
    Skin,
    Hair,
    Eye,
    /// Boca por dentro.
    Mouth,
    Upper,
    Lower,
    Shoe,
    /// Camiseta por baixo, cinto, botão: roupa que não muda de cor.
    Trim,
}

pub(super) fn luma(c: Vec3) -> f32 {
    c.dot(vec3(0.2126, 0.7152, 0.0722))
}
pub(super) fn ramp(from: f32, to: f32, v: f32) -> f32 {
    let t = ((v - from) / (to - from)).clamp(0., 1.);
    t * t * (3. - 2. * t)
}
pub(super) fn color(texel: [u8; 4]) -> Vec3 {
    let level = |v: u8| linear(f32::from(v) / 255.);
    vec3(level(texel[0]), level(texel[1]), level(texel[2]))
}
pub(super) fn texel(c: Vec3, alpha: u8) -> [u8; 4] {
    let level = |v: f32| (srgb(v.clamp(0., 1.)) * 255.).round() as u8;
    [level(c.x), level(c.y), level(c.z), alpha]
}

/// Média das cores dos pontos escolhidos.
pub(super) fn average(atlas: &Atlas, image: &Image, pick: impl Fn(&Point) -> bool) -> Option<Vec3> {
    let (mut sum, mut count) = (Vec3::ZERO, 0.);
    for (point, pixel) in atlas.points.iter().zip(&image.pixels).step_by(7) {
        if point.as_ref().is_some_and(&pick) {
            sum += color(*pixel);
            count += 1.;
        }
    }
    (count > 0.).then(|| sum / count)
}

/// Quanto duas cores diferem. O matiz pesa mais que a luz, porque a foto já traz
/// dobras e sombras.
pub(super) fn gap(a: Vec3, b: Vec3) -> f32 {
    let tone = |c: Vec3| c / (luma(c) + 0.02);
    let light = (luma(a) + 0.02).ln() - (luma(b) + 0.02).ln();
    tone(a).distance(tone(b)) + 0.35 * light.abs()
}

/// Cabeça: pele, cabelo, olhos e boca.
fn face_stuff(point: &Point, now: Vec3, skin: Vec3, body: &Anatomy) -> Stuff {
    if body.eye(point).is_some() {
        return Stuff::Eye;
    }
    let (face, brow) = (&body.face, body.face.eyes[0]);
    let rel = point.at - face.mouth;
    let around = (rel.truncate() / Vec2::new(0.042, 0.03)).length();
    // Por dentro a foto é vermelha escura, e só os dentes são claros.
    let red = now.x > 3.2 * now.y;
    let tooth = now.min_element() > 0.55 * now.max_element() && luma(now) > 0.04;
    if around < 1. && rel.z > 0.006 && point.at.z < brow.z + 0.09 && (red || tooth) {
        return Stuff::Mouth;
    }
    let crown = ramp(0.045, 0.08, point.at.y - brow.y);
    let behind = ramp(0.075, 0.11, point.at.z - brow.z);
    let covered = crown.max(behind * ramp(-0.05, 0., point.at.y - brow.y));
    let dark = luma(now) < 0.42 * luma(skin);
    if dark || gap(now, skin) > 0.55 - 0.36 * covered {
        Stuff::Hair
    } else {
        Stuff::Skin
    }
}

/// Molde de costura: quantos texels ele tem de cada peça, e a cor somada.
#[derive(Clone, Copy, Default)]
struct Pattern {
    head: u32,
    upper: u32,
    lower: u32,
    shoe: u32,
    skin: u32,
    size: u32,
    color: Vec3,
}

impl Pattern {
    fn most(&self) -> u32 {
        let cloth = self.upper.max(self.lower).max(self.shoe);
        cloth.max(self.skin).max(self.head)
    }
    fn mean(&self) -> Vec3 {
        self.color / self.size.max(1) as f32
    }
}

/// Do que é feito cada texel. A peça se decide pelo molde inteiro, porque jeans
/// com jeans não se separa pela cor; a pele do braço, sim.
fn sort(atlas: &Atlas, image: &Image, body: &Anatomy) -> Vec<Stuff> {
    use Part::*;
    let mut patterns: Vec<Pattern> = Vec::new();
    for (point, pixel) in atlas.points.iter().zip(&image.pixels).step_by(3) {
        let Some(point) = point else { continue };
        let island = usize::from(point.island);
        if patterns.len() <= island {
            patterns.resize(island + 1, Pattern::default());
        }
        let pattern = &mut patterns[island];
        pattern.size += 1;
        pattern.color += color(*pixel);
        match body.part(point) {
            Some(Hand | Finger(..)) => pattern.skin += 1,
            Some(Foot | Toes) => pattern.shoe += 1,
            Some(UpperLeg | LowerLeg) => pattern.lower += 1,
            Some(_) => pattern.upper += 1,
            None if body.on_head(point) => pattern.head += 1,
            None if point.at.y > body.hips + 0.1 => pattern.upper += 1,
            None => {}
        }
    }
    let shirts = patterns.iter().filter(|p| p.upper == p.most());
    let shirt = shirts.max_by_key(|p| p.upper);
    let shirt = shirt.map_or(Vec3::splat(0.2), Pattern::mean);
    let hand = |p: &Point| matches!(body.part(p), Some(Hand | Finger(..)));
    let skin = average(atlas, image, hand).unwrap_or(Vec3::splat(0.3));
    let cheek = |p: &Point| body.face.cheeks.iter().any(|c| c.distance(p.at) < 0.02);
    let cheek = average(atlas, image, cheek).unwrap_or(skin);
    let kinds: Vec<Option<Stuff>> = patterns
        .iter()
        .map(|p| {
            let mean = p.mean();
            let pale = mean.min_element() > 0.8 * mean.max_element();
            Some(match p.most() {
                n if n == p.head => return None,
                n if n == p.lower => Stuff::Lower,
                n if n == p.shoe => Stuff::Shoe,
                n if n == p.skin => Stuff::Skin,
                _ if pale && luma(mean) > 1.7 * luma(shirt) => Stuff::Trim,
                _ => Stuff::Upper,
            })
        })
        .collect();
    let stuff = |point: &Point, now: Vec3| {
        let kind = kinds.get(usize::from(point.island)).copied();
        let Some(kind) = kind.unwrap_or(Some(Stuff::Trim)) else {
            return face_stuff(point, now, cheek, body);
        };
        match (kind, body.part(point)) {
            (Stuff::Shoe, _) => Stuff::Shoe,
            (_, Some(Hand | Finger(..))) => Stuff::Skin,
            (Stuff::Upper | Stuff::Skin, Some(UpperArm | LowerArm)) => {
                if gap(now, skin) < gap(now, shirt) {
                    Stuff::Skin
                } else {
                    Stuff::Upper
                }
            }
            // O decote entra no molde da camisa.
            (Stuff::Upper, None)
                if point.at.y > body.face.mouth.y - 0.2
                    && gap(now, skin).min(gap(now, cheek)) < 0.5 * gap(now, shirt) =>
            {
                Stuff::Skin
            }
            _ => kind,
        }
    };
    let raw = atlas.points.iter().zip(&image.pixels);
    let raw = raw.map(|(point, pixel)| {
        point
            .as_ref()
            .map_or(Stuff::Trim, |p| stuff(p, color(*pixel)))
    });
    const KINDS: [Stuff; 5] = [
        Stuff::Skin,
        Stuff::Upper,
        Stuff::Lower,
        Stuff::Shoe,
        Stuff::Trim,
    ];
    majority(atlas, &raw.collect::<Vec<_>>(), &KINDS)
}

/// Costuras, botões e dobras escuras saem da classe errada por cor. Cada texel de
/// uma das classes `kinds` assume a da maioria em volta.
pub(super) fn majority<T: Copy + PartialEq>(atlas: &Atlas, raw: &[T], kinds: &[T]) -> Vec<T> {
    let reach = (atlas.width / 256) as i64;
    let (width, height) = (atlas.width as i64, atlas.height as i64);
    let vote = |i: usize| {
        let (x, y) = (i as i64 % width, i as i64 / width);
        if atlas.points[i].is_none() || !kinds.contains(&raw[i]) {
            return raw[i];
        }
        let mut votes = [0_u32; 16];
        for dy in -2..=2 {
            for dx in -2..=2 {
                let (x, y) = (x + dx * reach / 2, y + dy * reach / 2);
                if (0..width).contains(&x) && (0..height).contains(&y) {
                    let there = (y * width + x) as usize;
                    let kind = kinds.iter().position(|k| *k == raw[there]);
                    if let (Some(_), Some(kind)) = (&atlas.points[there], kind) {
                        votes[kind] += 1;
                    }
                }
            }
        }
        let best = (0..kinds.len()).max_by_key(|k| votes[*k]);
        best.map_or(raw[i], |k| kinds[k])
    };
    (0..raw.len()).map(vote).collect()
}

fn person(scene: &mut Scene, stroke: &Stroke) -> Result<(), ConvertError> {
    let skeleton = scene.skeleton.as_ref();
    let skeleton = skeleton.ok_or_else(|| ConvertError::new("pintura de corpo sem esqueleto"))?;
    let body = Anatomy::new(skeleton)?;
    let [draft] = &scene.meshes[..] else {
        return Err(ConvertError::new("pintura de corpo pede uma malha só"));
    };
    let normals = if draft.normals.is_empty() {
        let indices: Vec<u32> = draft.parts.iter().flat_map(|p| &p.1).copied().collect();
        let normals = smooth_normals(&draft.positions, &indices);
        normals.into_iter().map(Vec3::from).collect()
    } else {
        draft.normals.clone()
    };
    let (wound, tears) = match stroke {
        Stroke::Dead { wound, tears } => (*wound, &tears[..]),
        Stroke::Living { wound, .. } => (*wound, &[][..]),
    };
    let dead = matches!(stroke, Stroke::Dead { .. });
    let wound = Wound::new(draft.positions.iter().zip(&normals), wound);
    for (material, finish) in scene.materials.iter_mut().enumerate() {
        let Some(image) = finish.albedo else { continue };
        if !draft.parts.iter().any(|part| part.0 == material) {
            continue;
        }
        let image = &mut scene.images[image];
        let atlas = Atlas::new(draft, &normals, material, [image.width, image.height]);
        if finish.material.surface == Surface::Cutout {
            // Mechas soltas.
            if dead {
                atlas.paint(image, |_, point, old| {
                    texel(hair(point, color(old)), old[3])
                });
            }
            // Um tom só diz que ali não há roupa para tingir.
            let wear = Image {
                name: format!("desgaste {}", image.name),
                width: 4,
                height: 4,
                pixels: vec![[70, 0, 0, 128]; 16],
            };
            scene.images.push(wear);
            finish.wear = Some(scene.images.len() - 1);
            finish.material.surface = Surface::Hair;
            continue;
        }
        let mut stuff = sort(&atlas, image, &body);
        let torn: Vec<f32> = atlas
            .points
            .iter()
            .zip(&stuff)
            .map(|(point, stuff)| match (point, stuff) {
                (Some(point), Stuff::Upper | Stuff::Lower) => tear(point.at, tears),
                _ => f32::MAX,
            })
            .collect();
        match stroke {
            Stroke::Dead { .. } => decay(&atlas, image, &stuff, &torn, &body),
            Stroke::Living { unbrand, dyes, .. } => {
                if *unbrand {
                    cover(&atlas, image, &stuff);
                }
                // Sem tinta a que comparar, toda cor pareceria mais pele que pano.
                if !dyes.is_empty() {
                    dye::dress(&atlas, image, &mut stuff, &body, dyes);
                }
            }
        }
        finish.material.surface = Surface::Skin;
        for (texel, class) in image
            .pixels
            .iter_mut()
            .zip(classes(&atlas, &stuff, &torn, &body))
        {
            texel[3] = class;
        }
        let small = atlas.halved();
        let mut wear = Image {
            name: format!("desgaste {}", image.name),
            width: small.width,
            height: small.height,
            // Sem ponto nenhum, é pele limpa.
            pixels: vec![[0, 0, 0, 128]; small.points.len()],
        };
        let wide = atlas.width;
        small.paint(&mut wear, |i, point, _| {
            let full = i / small.width * 2 * wide + i % small.width * 2;
            // A beirada escura do furo fica com a cor do pano: sem isso a mistura
            // das duas metades acende um contorno branco.
            let kind = seen(stuff[full], torn[full]);
            let part = match kind {
                Stuff::Eye | Stuff::Mouth => return [0, 0, 0, 128],
                Stuff::Upper => 0,
                Stuff::Lower => 255,
                _ => 128,
            };
            let level = |v: f32| (v.clamp(0., 1.) * 255.).round() as u8;
            [
                level(dirt(point, kind, &body)),
                level(spill(point, &body, dead)),
                level(wound.field(point)),
                part,
            ]
        });
        scene.images.push(wear);
        finish.wear = Some(scene.images.len() - 1);
    }
    Ok(())
}

/// O que se vê no texel, contado o rasgo.
fn seen(stuff: Stuff, torn: f32) -> Stuff {
    if torn < 0.86 { Stuff::Skin } else { stuff }
}

/// A classe que vai no alfa da cor e que engine/shading.wgsl lê. A roupa fica entre
/// o cabelo e a pele, porque o filtro passa por ela em toda gola, e a boca, úmida
/// como a lágrima, entre a pele e o olho.
fn classes(atlas: &Atlas, stuff: &[Stuff], torn: &[f32], body: &Anatomy) -> Vec<u8> {
    let brow = body.face.eyes[0];
    let hard: Vec<Option<u32>> = atlas
        .points
        .iter()
        .zip(stuff.iter().zip(torn))
        .map(|(point, (stuff, torn))| {
            let at = point.as_ref()?.at;
            // Barba, sobrancelha e a sombra do queixo são escuras como o cabelo, mas
            // a pele aparece entre os fios.
            let low = 1. - ramp(0.005, 0.05, at.y - brow.y);
            let face = low * (1. - ramp(0.05, 0.095, at.z - brow.z));
            // O rabo de cavalo louro tem a cor da pele.
            let tail = at.z > brow.z + 0.15 && at.x.abs() < 0.07 && at.y > body.face.mouth.y - 0.25;
            Some(match seen(*stuff, *torn) {
                Stuff::Hair => (170. * face) as u32,
                Stuff::Skin if tail => 0,
                Stuff::Skin => 170,
                Stuff::Upper | Stuff::Lower | Stuff::Shoe | Stuff::Trim => 85,
                Stuff::Mouth => 213,
                Stuff::Eye => 255,
            })
        })
        .collect();
    // A cor decide texel a texel e a raiz do cabelo sai pontilhada: a média em volta
    // faz dela uma passagem.
    let reach = (atlas.width / 512) as i64;
    let (width, height) = (atlas.width as i64, atlas.height as i64);
    let soft = |i: usize| {
        if hard[i].is_none() {
            return 85;
        }
        let (x, y) = (i as i64 % width, i as i64 / width);
        let (mut sum, mut count) = (0, 0);
        for y in (y - reach).max(0)..=(y + reach).min(height - 1) {
            for x in (x - reach).max(0)..=(x + reach).min(width - 1) {
                if let Some(class) = hard[(y * width + x) as usize] {
                    sum += class;
                    count += 1;
                }
            }
        }
        (sum / count) as u8
    };
    (0..hard.len()).map(soft).collect()
}

/// Onde cada peça acaba, no corpo em repouso.
struct Hems {
    trousers: f32,
    shirt: f32,
    /// Ao longo de cada braço.
    cuffs: [f32; 2],
}

impl Hems {
    fn new(atlas: &Atlas, stuff: &[Stuff], body: &Anatomy) -> Self {
        let mut ends: [Vec<f32>; 4] = Default::default();
        for (point, stuff) in atlas.points.iter().zip(stuff).step_by(5) {
            let Some(point) = point else { continue };
            match (stuff, body.sleeve(point)) {
                (Stuff::Lower, _) => ends[0].push(point.at.y),
                (Stuff::Upper, None) => ends[1].push(point.at.y),
                (Stuff::Upper, Some(way)) => {
                    ends[2 + usize::from(way.x > 0.)].push(-way.dot(point.at));
                }
                _ => {}
            }
        }
        // Meia dúzia de texels na classe errada não decide onde a peça acaba.
        let [trousers, shirt, left, right] = ends.map(|mut all| {
            let rank = all.len() / 200;
            match all.get(rank) {
                Some(_) => *all.select_nth_unstable_by(rank, f32::total_cmp).1,
                None => f32::NEG_INFINITY,
            }
        });
        Self {
            trousers,
            shirt,
            cuffs: [-left, -right],
        }
    }

    /// Metros de pano entre o ponto e a barra da peça dele.
    fn gap(&self, point: &Point, stuff: Stuff, body: &Anatomy) -> f32 {
        let gap = match (stuff, body.sleeve(point)) {
            (Stuff::Lower, _) => point.at.y - self.trousers,
            (_, None) => point.at.y - self.shirt,
            (_, Some(way)) => self.cuffs[usize::from(way.x > 0.)] - way.dot(point.at),
        };
        gap.max(0.)
    }
}

/// Corpo morto de pé: pele, olhos, cabelo e a roupa rasgada.
fn decay(atlas: &Atlas, image: &mut Image, stuff: &[Stuff], torn: &[f32], body: &Anatomy) {
    let old = image.clone();
    let mean = |kind: Stuff| {
        let chosen = old.pixels.iter().zip(stuff).step_by(5);
        let chosen = chosen.filter(|p| *p.1 == kind).map(|p| color(*p.0));
        let (sum, count) = chosen.fold((Vec3::ZERO, 0.), |(s, n), v| (s + v, n + 1.));
        if count > 0. {
            sum / count
        } else {
            vec3(0.3, 0.19, 0.14)
        }
    };
    let [upper, lower] = [mean(Stuff::Upper), mean(Stuff::Lower)].map(luma);
    let flesh = mean(Stuff::Skin);
    let hems = Hems::new(atlas, stuff, body);
    atlas.paint(image, |i, point, pixel| {
        let now = color(pixel);
        let cloth = |tone| {
            let mut cloth = fabric(point, now, tone);
            if stuff[i] == Stuff::Upper {
                cloth *= sweat(point, body);
            }
            let cloth = frayed(point, cloth, hems.gap(point, stuff[i], body));
            ripped(point, cloth, torn[i], skin(point, flesh, body))
        };
        let painted = match stuff[i] {
            Stuff::Skin => skin(point, now, body),
            Stuff::Hair => hair(point, now),
            Stuff::Eye => eye(point, now, body),
            Stuff::Mouth => now * vec3(0.55, 0.42, 0.34),
            Stuff::Upper => cloth(upper),
            Stuff::Lower => cloth(lower),
            Stuff::Shoe | Stuff::Trim => now * vec3(0.62, 0.57, 0.5),
        };
        texel(painted, pixel[3])
    });
}

/// O couro em volta no lugar das faixas claras do calçado. Uma cor fixa deixaria
/// a faixa visível como sombra dela mesma.
fn cover(atlas: &Atlas, image: &mut Image, stuff: &[Stuff]) {
    // Sola de borracha e barra de jeans têm cor; a faixa é branca.
    let plain = |c: Vec3| ramp(0.45, 0.66, c.min_element() / c.max_element().max(1e-3));
    let stripe = |c: Vec3| plain(c) * ramp(0.045, 0.13, luma(c));
    let leather = |c: Vec3| plain(c) * ramp(0.05, 0.03, luma(c));
    let mut around: Vec<Vec4> = image
        .pixels
        .iter()
        .zip(stuff)
        .zip(&atlas.points)
        .map(|((pixel, stuff), point)| {
            let now = color(*pixel);
            let known = *stuff == Stuff::Shoe && point.is_some();
            let weight = if known { leather(now) } else { 0. };
            (now * weight).extend(weight)
        })
        .collect();
    let total: Vec4 = around.iter().sum();
    let reach = (image.width / 128).max(1);
    for _ in 0..2 {
        blur(&mut around, image.width, reach);
    }
    // A borda da faixa mistura as duas cores: sem alargar, sobra o contorno dela.
    let mut stripes: Vec<Vec4> = image
        .pixels
        .iter()
        .zip(stuff)
        .map(|(pixel, stuff)| match stuff {
            Stuff::Shoe => Vec4::splat(stripe(color(*pixel))),
            _ => Vec4::ZERO,
        })
        .collect();
    let edge = image.width / 512;
    blur(&mut stripes, image.width, edge);
    let share = 1. / (2 * edge + 1) as f32;
    atlas.paint(image, |i, point, pixel| {
        if stuff[i] != Stuff::Shoe {
            return pixel;
        }
        let now = color(pixel);
        let near = if around[i].w > 1e-4 { around[i] } else { total };
        let grain = 1. + 0.16 * layered(point.at * 520., 2);
        let new = near.truncate() / near.w.max(1e-6) * grain;
        let covered = (stripes[i].x / share).max(stripe(now)).min(1.);
        texel(now.lerp(new, covered), pixel[3])
    });
}

/// Média em caixa, nas duas direções.
pub(super) fn blur(field: &mut [Vec4], width: usize, reach: usize) {
    let mut line = Vec::new();
    let mut pass = |field: &mut [Vec4], start: usize, step: usize, count: usize| {
        line.clear();
        line.extend((0..count).map(|i| field[start + i * step]));
        let mut sum: Vec4 = line[..reach.min(count)].iter().sum();
        for i in 0..count {
            if let Some(next) = line.get(i + reach) {
                sum += *next;
            }
            field[start + i * step] = sum / (2 * reach + 1) as f32;
            if i >= reach {
                sum -= line[i - reach];
            }
        }
    };
    let height = field.len() / width;
    for y in 0..height {
        pass(field, y * width, 1, width);
    }
    for x in 0..width {
        pass(field, x, width, height);
    }
}

/// Pele sem circulação: perde o vermelho, amarela, e o sangue parado desenha
/// manchas e veias.
fn skin(point: &Point, base: Vec3, body: &Anatomy) -> Vec3 {
    let (p, face) = (point.at, &body.face);
    let shade = |c: Vec3, amount: f32| Vec3::ONE.lerp(c, amount.clamp(0., 1.));
    let mut c = base.lerp(luma(base) * vec3(0.98, 0.97, 0.8), 0.74) * 0.78;
    let livor = ramp(-0.05, 0.42, layered(p * 14., 3));
    c *= shade(vec3(0.58, 0.44, 0.52), 0.62 * livor);
    let sallow = ramp(-0.1, 0.4, layered(p * 8. + 31., 2));
    c *= shade(vec3(1., 0.98, 0.64), 0.6 * sallow);
    // Marmoreio: a rede de vasos que aparece quando o sangue para.
    let net = 1. - layered(p * 52. + 3., 2).abs();
    c *= shade(vec3(0.62, 0.5, 0.58), 0.34 * ramp(0.8, 0.98, net));
    c *= 1. + 0.16 * layered(p * 130., 2);

    let bent = p + 0.012 * vec3(noise(p * 26.), noise(p * 26. + 7.), noise(p * 26. + 13.));
    let line = 1. - noise(bent * 31.).abs();
    let where_shown = ramp(0., 0.35, noise(p * 10. + 5.));
    c *= shade(
        vec3(0.5, 0.48, 0.62),
        0.7 * ramp(0.92, 0.985, line) * where_shown,
    );

    let ahead = ramp(0.2, -0.3, point.normal.z);
    for eye in face.eyes {
        let away = (p - eye).truncate() / Vec2::new(1.2, 0.92);
        let hollow = ramp(0.04, 0.013, away.length()) * ahead;
        c *= shade(vec3(0.24, 0.13, 0.15), 0.86 * hollow);
        let rim = (1. - ((away.length() - 0.0135) / 0.0035).abs()).max(0.) * ahead;
        c = c.lerp(vec3(0.17, 0.035, 0.03), 0.6 * rim);
    }
    for cheek in face.cheeks {
        // A face afunda abaixo do osso.
        let sunk = p.distance(cheek + vec3(cheek.x * 0.25, -0.03, 0.02));
        c *= shade(vec3(0.62, 0.52, 0.5), 0.6 * ramp(0.03, 0.008, sunk));
    }
    let lips = ((p - face.mouth) / vec3(0.031, 0.0125, 0.03)).length();
    let cracks = 0.75 + 0.25 * noise(vec3(p.x * 900., p.y * 90., 0.));
    c = c.lerp(
        vec3(0.075, 0.035, 0.033) * cracks,
        0.8 * ramp(1.25, 0.75, lips),
    );
    let nose = ramp(0.022, 0.006, p.distance(face.nose));
    c *= shade(vec3(0.6, 0.45, 0.46), 0.6 * nose);

    // Nas pontas dos dedos o tecido morre primeiro.
    for (place, role) in body.places.iter().zip(&body.roles) {
        if let Some(Role::Limb(_, Part::Finger(_, 2))) = role {
            let tip = p.distance(*place) + 0.006 * noise(p * 160.);
            c = c.lerp(vec3(0.032, 0.02, 0.019), 0.85 * ramp(0.034, 0.008, tip));
        }
    }
    c
}

fn hair(point: &Point, base: Vec3) -> Vec3 {
    let dull = base.lerp(luma(base) * vec3(1., 0.94, 0.82), 0.5);
    let dust = ramp(0.1, 0.6, layered(point.at * 24., 3));
    (dull * 0.6).lerp(vec3(0.085, 0.07, 0.052), 0.35 * dust)
}

/// Córnea leitosa sobre a íris, e o branco amarelado com vasos.
fn eye(point: &Point, base: Vec3, body: &Anatomy) -> Vec3 {
    let Some(center) = body.eye(point) else {
        return base;
    };
    let q = point.at - center;
    let away = Vec2::new(q.x, q.y);
    let r = away.length();
    let around = away.y.atan2(away.x);
    let vessels = noise(vec3(around * 5., r * 260., center.x * 100.));
    let vessels = ramp(0.86, 0.98, 1. - vessels.abs()) * ramp(0.006, 0.011, r);
    let white = base * vec3(0.62, 0.53, 0.36);
    let white = white.lerp(vec3(0.2, 0.035, 0.025), 0.7 * vessels);
    // Clara a ponto de se ler de longe, contra a órbita escura.
    let milk = vec3(0.5, 0.54, 0.52) * (0.92 + 0.16 * noise(point.at * 700.));
    let iris = base.lerp(milk, 0.86);
    let limbus = (1. - ((r - 0.0062) / 0.0012).abs()).max(0.);
    white.lerp(iris, ramp(0.0068, 0.0056, r)) * (1. - 0.45 * limbus)
}

/// Pano sem a cor de fábrica, com o desenho das dobras. Quem dá a cor é o
/// indivíduo, multiplicando; por isso fica claro.
fn fabric(point: &Point, base: Vec3, mean: f32) -> Vec3 {
    let gain = (0.42 / mean.max(0.01)).min(7.);
    let light = luma(base) * gain;
    let kept = base * gain;
    let c = (Vec3::splat(light) * 0.86 + kept * 0.14).min(Vec3::splat(0.92));
    let p = point.at;
    // Manchas velhas, que já não saem: suor, gordura, chuva.
    let old = ramp(0.05, 0.55, layered(p * 6.5 + 11., 4));
    let ring = (1. - ((layered(p * 9. + 3., 3) - 0.18) / 0.035).abs()).max(0.);
    let c = c * Vec3::ONE.lerp(vec3(0.7, 0.62, 0.47), 0.5 * old);
    let c = c * Vec3::ONE.lerp(vec3(0.72, 0.64, 0.5), 0.35 * ring);
    c * (1. + 0.09 * layered(p * 170., 2))
}

/// Suor de semanas, que amarela o pano e marca a beira de cada mancha.
fn sweat(point: &Point, body: &Anatomy) -> Vec3 {
    let (p, behind) = (point.at, ramp(0., 0.5, point.normal.z));
    let oval = |center: Vec3, size: Vec3| 1. - ((p - center) / size).length();
    let arms = body.joints(|role| matches!(role, Role::Limb(_, Part::UpperArm)));
    let mut wet = 0_f32;
    let mut chest = 0.;
    for arm in arms {
        chest = arm.y - 0.1;
        let pit = arm + vec3(-0.02 * arm.x.signum(), -0.1, 0.01);
        wet = wet.max(oval(pit, vec3(0.13, 0.17, 0.13)));
    }
    let spine = oval(vec3(0., chest, p.z), vec3(0.13, 0.3, 1.)) * behind;
    let front = oval(vec3(0., chest + 0.04, p.z), vec3(0.09, 0.2, 1.)) * (1. - behind);
    let mut neck = body.joints(|role| role == Role::Neck);
    let collar = neck
        .next()
        .map_or(0., |n| oval(n, vec3(0.13, 0.09, 0.13)) + 0.3);
    let wet = wet.max(spine).max(front * 0.8).max(collar) + 0.3 * layered(p * 17. + 23., 3);
    let inside = ramp(0.22, 0.5, wet);
    let edge = (1. - ((wet - 0.27) / 0.05).abs()).max(0.);
    let tide = (1. - ((wet - 0.48) / 0.04).abs()).max(0.);
    Vec3::ONE.lerp(vec3(0.72, 0.62, 0.42), 0.7 * inside)
        * Vec3::ONE.lerp(vec3(0.68, 0.57, 0.37), 0.75 * edge.max(0.6 * tide))
}

/// Barra que arrasta e puído de punho: encardido em cima e fio solto na ponta.
/// `gap` é quanto pano falta até o fim da peça.
fn frayed(point: &Point, cloth: Vec3, gap: f32) -> Vec3 {
    if gap > 0.09 {
        return cloth;
    }
    let p = point.at;
    let ragged = gap + 0.02 * layered(p * 30., 3);
    let grime = ramp(0.06, 0.008, ragged);
    let c = cloth * Vec3::ONE.lerp(vec3(0.4, 0.32, 0.23), 0.85 * grime);
    let thread = ramp(-0.15, 0.25, noise(vec3(p.x * 520., p.y * 45., p.z * 520.)));
    c * (1. - ramp(0.014, 0.002, ragged) * (0.85 - 1.15 * thread))
}

/// Menor que 1 dentro do furo, e até perto de 1,3 na borda desfiada.
fn tear(p: Vec3, tears: &[Spot]) -> f32 {
    let ragged = 0.42 * layered(p * 42., 3) + 0.16 * noise(p * 190.);
    let holes = tears.iter().map(|tear| {
        // O pano cede ao longo do fio: o rasgo é mais alto que largo.
        let away = (p - tear.at) / vec3(0.58, 1.4, 1.);
        away.length() / tear.radius
    });
    holes.fold(f32::MAX, f32::min) + ragged
}

/// `under` é a pele que aparece pelo furo.
fn ripped(point: &Point, cloth: Vec3, torn: f32, under: Vec3) -> Vec3 {
    if torn > 1.35 {
        return cloth;
    }
    let p = point.at;
    let thread = noise(vec3(p.x * 420., p.y * 55., p.z * 420.));
    if torn > 1. {
        let frayed = ramp(1.35, 1.02, torn);
        return cloth * (1. - frayed * (0.25 + 0.4 * ramp(0., 0.4, thread)));
    }
    // Na sombra do pano, com fios que ainda atravessam.
    let grime = 0.62 + 0.38 * ramp(-0.3, 0.3, layered(p * 60., 3));
    let shade = 0.06 + 0.94 * ramp(0.98, 0.6, torn);
    let strands = ramp(0.42, 0.56, thread) * ramp(0.35, 0.8, torn);
    (under * grime * shade).lerp(cloth * 0.35, strands)
}

/// Quanto a sujeira gosta de cada lugar: barra da calça, joelho, mão, costas.
fn dirt(point: &Point, stuff: Stuff, body: &Anatomy) -> f32 {
    let p = point.at;
    let knee = body
        .roles
        .iter()
        .position(|r| matches!(r, Some(Role::Limb(_, Part::LowerLeg))));
    let knee = knee.map_or(0.5, |j| body.places[j].y);
    let likes = match stuff {
        Stuff::Eye | Stuff::Mouth => return 0.,
        Stuff::Shoe => 0.92,
        Stuff::Lower => {
            let hem = ramp(0.55, 0.02, p.y) * 0.5;
            let front = ramp(0.3, -0.5, point.normal.z);
            let kneel = ramp(0.12, 0.02, (p.y - knee).abs()) * front * 0.36;
            let seat = ramp(0.14, 0.04, (p.y - body.hips + 0.05).abs()) * (1. - front) * 0.26;
            0.38 + hem + kneel + seat
        }
        Stuff::Upper | Stuff::Trim => {
            let elbow = body
                .places
                .iter()
                .zip(&body.roles)
                .filter(|(_, r)| matches!(r, Some(Role::Limb(_, Part::LowerArm))));
            let elbow = elbow.map(|(e, _)| p.distance(*e)).fold(f32::MAX, f32::min);
            let back = ramp(-0.2, 0.6, point.normal.z) * 0.12;
            let hem = ramp(0.16, 0.02, (p.y - body.hips).abs()) * 0.16;
            0.5 + back + hem + ramp(0.11, 0.03, elbow) * 0.3
        }
        Stuff::Skin => match body.part(point) {
            Some(Part::Hand | Part::Finger(..)) => 0.62,
            Some(_) => 0.45,
            None => 0.4,
        },
        Stuff::Hair => 0.25,
    };
    let broad = 0.5 + 0.5 * layered(p * 7. + 50., 4);
    let fine = layered(p * 75. + 9., 2);
    likes * 0.62 + broad * 0.36 + fine * 0.07 * likes
}

/// Escorridos a partir de um lugar. `side` é a distância lateral até ele e `down`
/// quanto o ponto está abaixo, em metros.
fn runs(side: f32, down: f32, width: f32, longest: f32, seed: f32) -> f32 {
    if down < 0. {
        return 0.;
    }
    let mut best = 0_f32;
    for i in 0..9 {
        let chance =
            |k: f32| 0.5 + 0.5 * noise(vec3(i as f32 * 1.73 + 0.37, k * 2.31 + 0.71, seed));
        let length = longest * (0.25 + 0.75 * chance(1.));
        let place = (chance(2.) * 2.4 - 1.2) * width;
        let place = place + 0.004 * noise(vec3(down * 38., i as f32 * 3.1, seed));
        let thick = 0.0022 + 0.0034 * chance(3.);
        // A gota engrossa na ponta.
        let bead = 1. + 0.8 * ramp(0.88, 0.97, down / length);
        let across = 1. - ((side - place) / (thick * bead)).abs();
        if down < length && across > 0. {
            best = best.max(across.sqrt() * (0.95 - 0.35 * down / length));
        }
    }
    best
}

/// Gotas soltas, que não escorreram.
fn spatter(p: Vec3) -> f32 {
    let coarse = ramp(0.4, 0.56, noise(p * 95. + 40.));
    let fine = ramp(0.42, 0.55, noise(p * 210. + 80.));
    (coarse * 0.72).max(fine * 0.6)
}

/// Sangue dos outros: nas mãos e em respingos. Quem mordeu tem também na boca, no
/// queixo e no peito.
fn spill(point: &Point, body: &Anatomy, bit: bool) -> f32 {
    let p = point.at;
    let rel = p - body.face.mouth;
    let grain = 0.55 * layered(p * 34., 3) + 0.2 * noise(p * 150.);
    let ahead = ramp(0.35, -0.15, point.normal.z);
    if matches!(body.part(point), Some(Part::Hand | Part::Finger(..))) {
        let wrist = body
            .places
            .iter()
            .zip(&body.roles)
            .filter(|(_, r)| matches!(r, Some(Role::Limb(_, Part::Hand))));
        let far = wrist.map(|(w, _)| p.distance(*w)).fold(f32::MAX, f32::min);
        return (0.36 + 0.4 * ramp(0.03, 0.15, far) + 0.5 * grain).max(spatter(p));
    }
    // Passado com o braço, espalha para os lados.
    let wiped = 0.3 * layered(vec3(p.x * 20., p.y * 90., p.z * 20.) + 60., 2);
    if !bit {
        let high = ramp(body.hips - 0.1, body.hips + 0.35, p.y);
        return spatter(p) * high * ahead;
    }
    let mut likes = 0_f32;
    let smear = (rel / vec3(0.046, 0.026, 0.05)).length();
    likes = likes.max(1.02 - 0.46 * smear + wiped);
    let chin = (rel - vec3(0., -0.028, 0.)) / vec3(0.034, 0.034, 0.05);
    likes = likes.max(0.86 - 0.44 * chin.length() + wiped);
    if rel.z < 0.12 {
        likes = likes.max(runs(rel.x, -rel.y, 0.024, 0.15, 3.) * ahead);
    }
    // No peito o pano chupa e a mancha abre.
    let fall = -rel.y - 0.1;
    if fall > 0. && fall < 0.42 {
        let half = 0.05 + 0.16 * fall;
        let across = 1. - (rel.x / half).powi(2);
        likes = likes.max(0.78 * across * ramp(0.42, 0.05, fall) * ahead);
    }
    let drops = spatter(p) * ramp(0.42, 0.06, rel.length()) * ahead;
    // Mancha velha, de se arrastar e de limpar as mãos na roupa.
    let old = 0.62 * ramp(0.08, 0.42, layered(p * vec3(6., 4.5, 6.) + 70., 4));
    let old = (old + 0.25 * grain) * ramp(0.3, 0.5, p.y) * (0.45 + 0.55 * ahead);
    let old = if body.on_head(point) { 0. } else { old };
    (likes + 0.62 * grain * ramp(0., 0.3, likes))
        .max(drops)
        .max(old)
}

/// Ferida com o escorrido dela, do lado do corpo em que foi feita.
struct Wound {
    spot: Spot,
    out: Vec3,
}

impl Wound {
    fn new<'a>(skin: impl Iterator<Item = (&'a Vec3, &'a Vec3)>, spot: Spot) -> Self {
        let near = |p: &(&Vec3, &Vec3)| p.0.distance(spot.at);
        let nearest = skin.min_by(|a, b| near(a).total_cmp(&near(b)));
        Self {
            spot,
            out: nearest.map_or(Vec3::NEG_Z, |p| *p.1),
        }
    }

    fn field(&self, point: &Point) -> f32 {
        let (p, r) = (point.at, self.spot.radius);
        let rel = p - self.spot.at;
        let same = ramp(-0.15, 0.25, point.normal.dot(self.out));
        if same <= 0. {
            return 0.;
        }
        let grain = 0.5 * layered(p * 38. + 20., 3) + 0.16 * noise(p * 170.);
        let core = 1.12 - 0.42 * (rel.length() / r + 0.9 * grain);
        let along = Vec3::Y.cross(self.out).normalize_or(Vec3::X);
        let side = rel.dot(along);
        let runs = 0.86 * runs(side, -rel.y, 0.7 * r, 7. * r, 8.);
        // O pano em volta encharca além da ferida.
        let soaked = 0.72 - 0.2 * ((rel + Vec3::Y * r) / vec3(1., 1.9, 1.)).length() / r;
        let drops = spatter(p) * ramp(5. * r, r, rel.length());
        let field = core.max(runs).max(soaked + 0.4 * grain).max(drops);
        (field * same).max(0.)
    }
}

#[cfg(test)]
impl Anatomy {
    /// Um corpo de uma junta só, sem papel nenhum.
    pub fn bare() -> Self {
        Self {
            places: vec![Vec3::ZERO],
            roles: vec![None],
            names: vec![String::new()],
            face: Face {
                eyes: [Vec3::Y * 1.7; 2],
                mouth: Vec3::Y * 1.63,
                nose: Vec3::Y * 1.66,
                cheeks: [Vec3::Y * 1.65; 2],
            },
            hips: 0.9,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn blood_runs_down_and_stays_on_its_side() {
        let spot = Spot {
            at: vec3(-0.15, 1.4, -0.08),
            radius: 0.05,
        };
        let skin = [(spot.at, Vec3::NEG_Z)];
        let wound = Wound::new(skin.iter().map(|(p, n)| (p, n)), spot);
        let at = |at: Vec3, normal: Vec3| {
            wound.field(&Point {
                at,
                normal,
                joint: 0,
                island: 0,
            })
        };
        assert!(at(spot.at, Vec3::NEG_Z) > 0.9);
        // Um palmo acima não suja, e as costas não veem a ferida da frente.
        assert!(at(spot.at + Vec3::Y * 0.25, Vec3::NEG_Z) < 0.2);
        assert_eq!(at(spot.at + Vec3::Z * 0.2, Vec3::Z), 0.);
        let below = |dx: f32| at(spot.at + vec3(dx, -0.16, 0.), Vec3::NEG_Z);
        let most = (-30..=30)
            .map(|i| below(i as f32 * 0.001))
            .fold(0., f32::max);
        assert!(most > 0.4, "{most}");
    }

    #[test]
    fn a_tear_opens_where_it_was_asked_and_nowhere_else() {
        let tears = [Spot {
            at: vec3(0.1, 0.5, -0.06),
            radius: 0.04,
        }];
        assert!(tear(tears[0].at, &tears) < 1.);
        assert!(tear(tears[0].at + Vec3::Y * 0.2, &tears) > 1.35);
        assert!(tear(Vec3::ZERO, &[]) > 1e6);
    }

    /// Cor linear de um hexadecimal sRGB.
    fn pigment(hex: u32) -> Vec3 {
        let [_, r, g, b] = hex.to_be_bytes();
        color([r, g, b, 255])
    }

    #[test]
    fn the_white_stripe_takes_the_leather_beside_it() {
        let point = Point {
            at: vec3(0.1, 0.05, -0.1),
            normal: Vec3::X,
            joint: 0,
            island: 0,
        };
        let shoe = |row: &[u32]| {
            let atlas = Atlas {
                width: row.len(),
                height: 1,
                points: vec![Some(point); row.len()],
            };
            let image = Image {
                name: String::new(),
                width: row.len(),
                height: 1,
                pixels: row.iter().map(|hex| texel(pigment(*hex), 255)).collect(),
            };
            (atlas, image)
        };
        // Dois couros, cada um com a sua faixa; no fim, sola de borracha e jeans.
        let mut row = vec![0x1e1c1c; 24];
        row.extend([0x38_3434; 24]);
        for stripe in [10, 11, 36, 37] {
            row[stripe] = 0xe8e6e4;
        }
        row.extend([0x8a5a2c, 0x3f4f6e]);
        let (atlas, mut image) = shoe(&row);
        let before = image.pixels.clone();
        cover(&atlas, &mut image, &[Stuff::Shoe; 50]);
        for stripe in [10, 11, 36, 37] {
            let (new, beside) = (image.pixels[stripe], before[stripe + 3]);
            let ratio = luma(color(new)) / luma(color(beside));
            assert!((0.75..1.3).contains(&ratio), "{stripe}: {new:?} {ratio}");
        }
        for same in [0, 5, 20, 30, 48, 49] {
            assert_eq!(image.pixels[same], before[same], "{same}");
        }
        let (_, mut trousers) = shoe(&row);
        cover(&atlas, &mut trousers, &[Stuff::Lower; 50]);
        assert_eq!(trousers.pixels, before);
    }

    #[test]
    fn a_blur_keeps_the_sum_away_from_the_borders() {
        let mut field = vec![Vec4::ZERO; 11 * 9];
        field[4 * 11 + 5] = Vec4::ONE;
        blur(&mut field, 11, 2);
        let sum: Vec4 = field.iter().sum();
        assert!((sum.x - 1.).abs() < 1e-5, "{sum}");
        assert!((field[4 * 11 + 5].x - 1. / 25.).abs() < 1e-6);
        assert_eq!(field[4 * 11 + 8], Vec4::ZERO);
    }

    #[test]
    fn a_hem_wears_out_at_its_own_end() {
        let point = |y: f32| Point {
            at: vec3(0.1, y, -0.05),
            normal: Vec3::NEG_Z,
            joint: 0,
            island: 0,
        };
        let points: Vec<_> = (0..4000).map(|i| point(0.08 + i as f32 * 2e-4)).collect();
        let body = Anatomy::bare();
        // Um punhado de texels do sapato tomado por calça não desce a barra.
        let mut all = points.clone();
        all.extend([point(0.01); 10]);
        let atlas = Atlas {
            width: all.len(),
            height: 1,
            points: all.iter().copied().map(Some).collect(),
        };
        let hems = Hems::new(&atlas, &vec![Stuff::Lower; all.len()], &body);
        let gap = |y: f32| hems.gap(&point(y), Stuff::Lower, &body);
        assert!((gap(0.3) - 0.22).abs() < 0.01, "{}", gap(0.3));
        let tone = |y: f32| luma(frayed(&point(y), Vec3::splat(0.4), gap(y)));
        assert_eq!(tone(0.5), 0.4);
        let hem: f32 = (0..20).map(|i| tone(0.081 + i as f32 * 1e-3)).sum();
        assert!(hem / 20. < 0.22, "{}", hem / 20.);
        // Sem camisa nenhuma, nada é barra de camisa.
        assert!(hems.gap(&point(1.2), Stuff::Upper, &body) > 0.09);
    }

    #[test]
    fn cloth_ends_up_near_the_same_tone_whatever_its_color() {
        let point = Point {
            at: vec3(0.05, 1.2, -0.1),
            normal: Vec3::NEG_Z,
            joint: 0,
            island: 0,
        };
        let tone = |c: Vec3| fabric(&point, c, luma(c));
        let (blue, pink) = (tone(vec3(0.2, 0.34, 0.6)), tone(vec3(0.6, 0.14, 0.22)));
        assert!((luma(blue) - luma(pink)).abs() < 0.02, "{blue} {pink}");
        let tint = |c: Vec3| (c.max_element() - c.min_element()) / luma(c);
        assert!(tint(pink) < 0.45, "{pink}");
    }
}
