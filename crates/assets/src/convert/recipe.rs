//! Receita de conversão: um texto que diz, para cada arquivo do jogo, de que
//! fonte ele sai e com quais escolhas. É o que torna a pasta de modelos
//! reproduzível.
//!
//! ```text
//! # comentário
//! credit pasta/ | título | autor | endereço | licença
//! body  eric    pasta/eric.glb   unit=0.01
//! body  nathan  pasta/nathan.glb unit=0.01 rest=eric
//!   paint living wound=-0.4,1.2,0:0.04 brand=cover dye=upper:f0f0f0>4a5a48/knit
//! body  man     pasta/homem.fbx  only=hipoly textures=pasta/texturas relief=1024
//!   paint dead  wound=-0.12,1.4,0:0.05 tear=0.1,0.5,-0.06:0.04
//! prop  sedan   pasta/carro.glb  front=+x joints=Wheel,Hood drop=Badges
//! prop  shrub   pasta/moita.gltf split
//! prop  stove   pasta/fogao.gltf erase=0.66,0.96..0.67,0.98
//! plant elm     pasta/arvore.gltf leaves=folha scale=2 swap=14,45
//! moves human   eric,nathan
//!   cycle walk  pasta/andar.bvh  seconds=0.5..3 standing=0
//!   loop  stand pasta/parado.bvh standing=0
//!   stay  fall  pasta/cair.fbx   rate=60 reference=pasta/homem.fbx
//!   pose  duck  pasta/andar.bvh  seconds=2..2.5 standing=0
//! ```
//!
//! `standing` é a amostra em que o corpo está em pé e de frente. Se nenhuma
//! está, `reference` é um corpo com os mesmos ossos, em repouso.
//!
//! `limit` é o maior lado das imagens e `relief` o das que não são cor. `finest`
//! é quantos triângulos bastam de perto, para a malha que vem com mais do que se
//! vê. `paint` pinta o corpo da linha acima, e os lugares são x,y,z:raio dele em
//! repouso.
//!
//! `dye` troca a roupa: `peça:cor na foto>cor nova/pano`. A peça é upper, lower
//! ou shoe, e no lugar dela cabem pontos do corpo, `x,y,z:raio+x,y,z:raio`, ou só
//! `x,y,z` para o molde de costura inteiro que passa ali. O pano é knit, denim ou
//! a segunda cor de um xadrez.
//!
//! `cut=x,y,z..x,y,z` tira de um objeto o que cabe na caixa, `erase=x,y..x,y`
//! apaga um retângulo da cor, em frações da imagem, e `flat=junta:queda` murcha
//! um pneu, com espaço no nome da junta escrito como `_`.
//!
//! `plant` troca folhas modeladas por cartões, com as opções de `plant::Plan`.
//!
//! Um movimento serve aos corpos listados em `moves`, que têm os ossos e o
//! repouso do primeiro. `rest` religa um corpo no repouso de outro.

use super::{
    Capture, ConvertError, Gloss, bvh, cook,
    dye::{Area, Dye, Piece, Weave},
    fbx, gltf,
    image::linear,
    motion::{self, Cut, Kind},
    paint::{self, Spot, Stroke},
    plant::{self, Plan},
    rest,
    wreck::{self, Damage},
};
use crate::{Asset, Credit, Package};
use cosmos_animation::Skeleton;
use glam::{Vec2, Vec3};
use std::{
    f32::consts::{FRAC_PI_2, PI},
    ops::Range,
    path::Path,
};

/// Passos em falso na conversão são fáceis de achar pela linha.
#[derive(Debug, PartialEq)]
pub struct Recipe {
    pub items: Vec<Item>,
    /// Autoria do que não a traz no próprio arquivo, por começo do caminho.
    pub credits: Vec<(String, Credit)>,
}

#[derive(Debug, PartialEq)]
pub enum Item {
    Model(Box<Model>),
    Moves(Moves),
}

#[derive(Debug, PartialEq)]
pub struct Model {
    pub name: String,
    pub source: String,
    /// Maior lado de textura, e o das que não são cor.
    pub texture: usize,
    pub relief: usize,
    /// Só de FBX: pasta das imagens e malhas que entram.
    pub textures: Option<String>,
    pub only: Option<String>,
    /// Corpo, já convertido, que dita a pose de repouso.
    pub rest: Option<String>,
    /// Só de glTF, que não declara nada disto.
    pub unit: f32,
    pub turn: f32,
    pub joints: Vec<String>,
    pub drop: Vec<String>,
    pub split: bool,
    /// Triângulos do nível mais fino de cada malha.
    pub finest: Option<usize>,
    pub damage: Vec<Damage>,
    pub paint: Vec<Stroke>,
    /// Só de `plant`: folhas viram cartões.
    pub plant: Option<Plan>,
}

#[derive(Debug, PartialEq)]
pub struct Moves {
    pub name: String,
    pub bodies: Vec<String>,
    pub takes: Vec<Take>,
}

#[derive(Debug, PartialEq)]
pub struct Take {
    pub kind: Kind,
    pub name: String,
    pub source: String,
    pub seconds: Range<f32>,
    pub rate: f32,
    pub standing: Option<usize>,
    pub reference: Option<String>,
}

impl Item {
    pub fn name(&self) -> &str {
        match self {
            Self::Model(model) => &model.name,
            Self::Moves(moves) => &moves.name,
        }
    }
}

impl Recipe {
    pub fn parse(text: &str) -> Result<Self, ConvertError> {
        let (mut items, mut credits) = (Vec::new(), Vec::new());
        for (at, line) in text.lines().enumerate() {
            let line = line.split('#').next().unwrap_or_default();
            let fail = |what: &str| ConvertError::new(format!("receita, linha {}: {what}", at + 1));
            if let Some(line) = line.trim().strip_prefix("credit ") {
                let parts: Vec<String> = line.split('|').map(|p| p.trim().into()).collect();
                let Ok([path, title, author, source, license]) = <[String; 5]>::try_from(parts)
                else {
                    return Err(fail(
                        "use credit caminho | título | autor | endereço | licença",
                    ));
                };
                let credit = Credit {
                    title,
                    author,
                    source,
                    license,
                };
                credits.push((path, credit));
                continue;
            }
            let words: Vec<&str> = line.split_whitespace().collect();
            let (kind, name, source, options) = match words[..] {
                [] => continue,
                ["paint", kind, ref options @ ..] => {
                    let Some(Item::Model(model)) = items.last_mut() else {
                        return Err(fail("paint sem um body logo acima"));
                    };
                    model.paint.push(stroke(kind, options).map_err(fail)?);
                    continue;
                }
                [kind, name, source, ref options @ ..] => (kind, name, source, options),
                _ => return Err(fail("faltam o nome ou a fonte")),
            };
            // O nome vira nome de arquivo, e a fonte não sai da pasta dada.
            let plain = |name: &str| {
                let allowed = |c: char| c.is_ascii_alphanumeric() || c == '_' || c == '-';
                if name.is_empty() || !name.chars().all(allowed) {
                    return Err(fail("nome só aceita letras, números, _ e -"));
                }
                Ok(name.to_string())
            };
            plain(name)?;
            let inside = |path: &'_ str| {
                let out = path.starts_with('/') || path.split('/').any(|part| part == "..");
                let error = || fail("a fonte precisa ficar dentro da pasta de fontes");
                if out {
                    Err(error())
                } else {
                    Ok(path.to_string())
                }
            };
            inside(source)?;
            let options: Vec<(&str, &str)> = options
                .iter()
                .map(|word| word.split_once('=').unwrap_or((word, "")))
                .collect();
            let number = |value: &str| {
                let value: Option<f32> = value.parse().ok();
                let value = value.filter(|v| v.is_finite() && *v > 0.);
                value.ok_or_else(|| fail("número inválido"))
            };
            match kind {
                "body" | "prop" | "plant" => {
                    let mut model = Model {
                        name: name.into(),
                        source: source.into(),
                        texture: 2048,
                        relief: usize::MAX,
                        textures: None,
                        only: None,
                        rest: None,
                        unit: 1.,
                        turn: PI,
                        joints: Vec::new(),
                        drop: Vec::new(),
                        split: false,
                        finest: None,
                        damage: Vec::new(),
                        paint: Vec::new(),
                        plant: None,
                    };
                    if kind == "plant" {
                        model.split = true;
                        model.plant = Some(Plan::parse(&options).map_err(|e| fail(&e))?);
                        items.push(Item::Model(Box::new(model)));
                        continue;
                    }
                    let fbx = extension(source) == "fbx";
                    let list = |value: &str| value.split(',').map(String::from).collect();
                    for (key, value) in options {
                        match (key, fbx) {
                            ("limit", _) => model.texture = number(value)? as usize,
                            ("relief", _) => model.relief = number(value)? as usize,
                            ("finest", _) => model.finest = Some(number(value)?.ceil() as usize),
                            ("rest", _) if kind == "body" => model.rest = Some(plain(value)?),
                            ("textures", true) => model.textures = Some(inside(value)?),
                            ("only", true) => model.only = Some(value.into()),
                            ("unit", false) => model.unit = number(value)?,
                            ("joints", false) => model.joints = list(value),
                            ("drop", false) => model.drop = list(value),
                            ("split", false) => model.split = true,
                            ("cut" | "erase" | "flat", _) if kind == "prop" => {
                                let damage = damage(key, value);
                                model.damage.push(damage.ok_or_else(|| {
                                    fail("cut e erase pedem dois cantos; flat, junta:metros")
                                })?);
                            }
                            // Giro em Y que leva a frente do arquivo para -Z.
                            ("front", false) => {
                                model.turn = match value {
                                    "+z" => PI,
                                    "-z" => 0.,
                                    "+x" => FRAC_PI_2,
                                    "-x" => -FRAC_PI_2,
                                    _ => return Err(fail("front é +x, -x, +z ou -z")),
                                }
                            }
                            _ => return Err(fail("opção que não vale para este arquivo")),
                        }
                    }
                    if model.split && !model.joints.is_empty() {
                        return Err(fail("split e joints não valem juntos"));
                    }
                    items.push(Item::Model(Box::new(model)));
                }
                "moves" => items.push(Item::Moves(Moves {
                    name: name.into(),
                    bodies: source.split(',').map(plain).collect::<Result<_, _>>()?,
                    takes: Vec::new(),
                })),
                "cycle" | "loop" | "walk" | "stay" | "pose" => {
                    let Some(Item::Moves(moves)) = items.last_mut() else {
                        return Err(fail("movimento fora de um bloco moves"));
                    };
                    let mut take = Take {
                        kind: match kind {
                            "cycle" => Kind::Cycle,
                            "loop" => Kind::Loop,
                            "walk" => Kind::Walk,
                            "pose" => Kind::Pose,
                            _ => Kind::Stay,
                        },
                        name: name.into(),
                        source: source.into(),
                        seconds: 0. ..f32::MAX,
                        rate: 30.,
                        standing: None,
                        reference: None,
                    };
                    let bvh = extension(source) == "bvh";
                    for (key, value) in options {
                        match (key, bvh) {
                            ("seconds", _) => {
                                let ends = value.split_once("..");
                                let ends = ends.ok_or_else(|| fail("use seconds=início..fim"))?;
                                let start = if ends.0 == "0" { 0. } else { number(ends.0)? };
                                take.seconds = start..number(ends.1)?;
                            }
                            ("rate", _) => take.rate = number(value)?,
                            ("reference", false) => take.reference = Some(inside(value)?),
                            ("standing", true) => {
                                let frame = value.parse().map_err(|_| fail("número inválido"))?;
                                take.standing = Some(frame);
                            }
                            _ => return Err(fail("opção que não vale para este arquivo")),
                        }
                    }
                    moves.takes.push(take);
                }
                _ => {
                    return Err(fail(
                        "comece com credit, body, prop, plant, paint, moves, cycle, loop, walk ou stay",
                    ));
                }
            }
        }
        Ok(Self { items, credits })
    }

    fn credit(&self, source: &str, credits: &mut Vec<Credit>) {
        for (path, credit) in &self.credits {
            if source.starts_with(path.as_str()) && !credits.contains(credit) {
                credits.push(credit.clone());
            }
        }
    }

    /// Converte uma peça e devolve o relatório. A saída só aparece inteira: um
    /// erro no meio não deixa um arquivo pela metade no lugar do bom.
    pub fn build(&self, item: &Item, from: &Path, to: &Path) -> Result<String, ConvertError> {
        let (package, notes) = match item {
            Item::Model(model) => self.model(model, from, to)?,
            Item::Moves(moves) => self.moves(moves, from, to)?,
        };
        let bytes = package.write()?;
        let path = to.join(format!("{}.pza", item.name()));
        let partial = path.with_extension("tmp");
        std::fs::create_dir_all(to)?;
        std::fs::write(&partial, &bytes)?;
        // Relê do disco com o leitor do jogo antes de publicar.
        if Asset::load(&partial)?.read_all()? != package {
            return Err(ConvertError::new("o arquivo relido difere do gravado"));
        }
        std::fs::rename(&partial, &path)?;
        let size = bytes.len() as f32 / (1024. * 1024.);
        let mut report = format!("== {}: {size:.1} MB\n", path.display());
        report.push_str(&cook::report(&package.catalog, &package.geometry));
        for note in notes {
            report.push_str(&note);
            report.push('\n');
        }
        Ok(report)
    }

    fn model(
        &self,
        model: &Model,
        from: &Path,
        to: &Path,
    ) -> Result<(Package, Vec<String>), ConvertError> {
        let path = from.join(&model.source);
        let mut scene = match extension(&model.source).as_str() {
            "fbx" => fbx::read(
                &path,
                &fbx::Options {
                    textures: model.textures.as_ref().map(|folder| from.join(folder)),
                    only: model.only.clone(),
                    texture: model.texture,
                    rate: 30.,
                    motion_only: false,
                },
            )?,
            "gltf" | "glb" => gltf::read(
                &path,
                &gltf::Options {
                    unit: model.unit,
                    turn: model.turn,
                    joints: model.joints.clone(),
                    drop: model.drop.clone(),
                    split: model.split,
                    texture: model.texture,
                    ..Default::default()
                },
            )?,
            other => return Err(ConvertError::new(format!("modelo .{other} sem leitor"))),
        };
        self.credit(&model.source, &mut scene.credits);
        for draft in &mut scene.meshes {
            draft.finest = model.finest;
            if rest::mend_normals(draft) {
                let name = &draft.name;
                let note = format!("{name}: normais do arquivo contradizem a malha, refeitas");
                scene.notes.push(note);
            }
        }
        if let Some(like) = &model.rest {
            rest::adopt(&mut scene, &skeleton(like, to)?)?;
        }
        for finish in &scene.materials {
            let gloss = match finish.gloss {
                Gloss::None => None,
                Gloss::Orm(i) | Gloss::Specular(i) => Some(i),
            };
            for i in finish.normal.into_iter().chain(gloss) {
                if let Some(image) = scene.images.get_mut(i) {
                    *image = image.clone().fitted(model.relief, false);
                }
            }
        }
        wreck::apply(&mut scene, &model.damage)?;
        paint::apply(&mut scene, &model.paint)?;
        let notes = std::mem::take(&mut scene.notes);
        let package = match &model.plant {
            Some(plan) => plant::grow(scene, plan)?,
            None => cook::package(scene)?,
        };
        Ok((package, notes))
    }

    fn moves(
        &self,
        moves: &Moves,
        from: &Path,
        to: &Path,
    ) -> Result<(Package, Vec<String>), ConvertError> {
        let body = skeleton(&moves.bodies[0], to)?;
        for other in &moves.bodies[1..] {
            let own = skeleton(other, to)?;
            let fail = |what: String| Err(ConvertError::new(format!("corpo {other}: {what}")));
            if own.signature() != body.signature() {
                return fail(format!("ossos diferentes dos de {}", moves.bodies[0]));
            }
            if let Some((joint, angle)) = rest::mismatch(&own, &body) {
                let (first, angle) = (&moves.bodies[0], angle.to_degrees());
                return fail(format!(
                    "{joint} a {angle:.0}° do repouso de {first}; use rest="
                ));
            }
        }
        let mut package = Package::default();
        let mut notes = Vec::new();
        for take in &moves.takes {
            let credits = &mut package.catalog.credits;
            let mut capture = read_take(take, from, credits)?;
            // Muitos arquivos chamam o próprio movimento de "Take 001".
            capture.name.clone_from(&take.name);
            self.credit(&take.source, credits);
            let cut = Cut {
                kind: take.kind,
                seconds: take.seconds.clone(),
                rate: take.rate,
            };
            let (clip, quality) = motion::convert(&capture, &body, &cut)?;
            let data = clip.data();
            notes.push(format!(
                "{}: {:.2} a {:.2} s, {:.2} m/s, emenda {:.0} mm, deslize {:.0} mm, {} trilhas, {:.1} KB",
                take.name,
                quality.start,
                quality.end,
                quality.speed,
                quality.seam * 1000.,
                quality.slide * 1000.,
                data.turning_joints.len() + data.moving.len(),
                (data.rotations.len() + data.offsets.len()) as f32 * 6. / 1024.,
            ));
            package.catalog.clips.push(take.name.clone());
            package.clips.push(clip);
        }
        package.catalog.skeleton = Some(body);
        Ok((package, notes))
    }
}

fn skeleton(body: &str, folder: &Path) -> Result<Skeleton, ConvertError> {
    let fail = |what: String| ConvertError::new(format!("corpo {body}: {what}"));
    let asset =
        Asset::load(&folder.join(format!("{body}.pza"))).map_err(|e| fail(e.to_string()))?;
    let skeleton = asset.catalog().skeleton.clone();
    skeleton.ok_or_else(|| fail("sem esqueleto".into()))
}

/// `x,y,z..x,y,z`, ou menos coordenadas, do canto de menores para o de maiores.
fn corners<const N: usize>(value: &str) -> Option<[[f32; N]; 2]> {
    let corner = |text: &str| -> Option<[f32; N]> {
        let numbers: Option<Vec<f32>> = text.split(',').map(|v| v.parse().ok()).collect();
        numbers?.try_into().ok()
    };
    let (low, high) = value.split_once("..")?;
    let (low, high) = (corner(low)?, corner(high)?);
    let ordered = low.iter().zip(&high).all(|(a, b)| a < b);
    ordered.then_some([low, high])
}

fn damage(key: &str, value: &str) -> Option<Damage> {
    Some(match key {
        "cut" => {
            let [low, high] = corners::<3>(value)?.map(Vec3::from);
            Damage::Cut { low, high }
        }
        "erase" => {
            let [low, high] = corners::<2>(value)?.map(Vec2::from);
            Damage::Erase { low, high }
        }
        _ => {
            let (wheel, drop) = value.rsplit_once(':')?;
            let drop: f32 = drop.parse().ok()?;
            Damage::Flat {
                wheel: wheel.into(),
                drop: (drop > 0. && drop.is_finite()).then_some(drop)?,
            }
        }
    })
}

/// `x,y,z:raio`, ou raio zero quando ele falta.
fn spot(value: &str) -> Option<Spot> {
    let (at, radius) = value.split_once(':').unwrap_or((value, "0"));
    let numbers: Option<Vec<f32>> = at.split(',').map(|v| v.parse().ok()).collect();
    let [x, y, z] = numbers?.try_into().ok()?;
    let spot = Spot {
        at: Vec3::new(x, y, z),
        radius: radius.parse().ok()?,
    };
    (spot.at.is_finite() && spot.radius >= 0. && spot.radius.is_finite()).then_some(spot)
}

/// Cor linear de seis dígitos em sRGB.
fn pigment(hex: &str) -> Option<Vec3> {
    let digits = hex.len() == 6 && hex.bytes().all(|b| b.is_ascii_hexdigit());
    let value = u32::from_str_radix(hex, 16).ok().filter(|_| digits)?;
    let [_, r, g, b] = value.to_be_bytes().map(|v| linear(f32::from(v) / 255.));
    Some(Vec3::new(r, g, b))
}

fn dye(value: &str) -> Option<Dye> {
    let (place, cloth) = value.split_once('>')?;
    let (color, weave) = cloth.split_once('/').unwrap_or((cloth, ""));
    let piece = |name: &str| match name {
        "upper" => Some(Piece::Upper),
        "lower" => Some(Piece::Lower),
        "shoe" => Some(Piece::Shoe),
        _ => None,
    };
    let known = place
        .split_once(':')
        .and_then(|(name, from)| Some((piece(name)?, from)));
    Some(Dye {
        area: match known {
            Some((piece, from)) => Area::Piece(piece, pigment(from)?),
            None => Area::Spots(place.split('+').map(spot).collect::<Option<_>>()?),
        },
        color: pigment(color)?,
        weave: match weave {
            "" => Weave::Plain,
            "knit" => Weave::Knit,
            "denim" => Weave::Denim,
            other => Weave::Check(pigment(other)?),
        },
    })
}

fn stroke(kind: &str, options: &[&str]) -> Result<Stroke, &'static str> {
    let place = |value: &str| {
        let spot = spot(value).filter(|spot| spot.radius > 0.);
        spot.ok_or("use lugar=x,y,z:raio")
    };
    let (mut wound, mut tears, mut unbrand) = (None, Vec::new(), false);
    let mut dyes = Vec::new();
    for option in options {
        match (kind, option.split_once('=')) {
            (_, Some(("wound", value))) => wound = Some(place(value)?),
            ("dead", Some(("tear", value))) => tears.push(place(value)?),
            ("living", Some(("brand", "cover"))) => unbrand = true,
            ("living", Some(("dye", value))) => {
                dyes.push(dye(value).ok_or("use dye=peça:cor>cor/pano ou lugar>cor/pano")?);
            }
            _ => return Err("paint dead aceita wound e tear; living, wound, brand=cover e dye"),
        }
    }
    if dyes.len() > 12 {
        return Err("no máximo doze tintas por corpo");
    }
    let wound = wound.ok_or("falta o wound=x,y,z:raio")?;
    match kind {
        "dead" => Ok(Stroke::Dead { wound, tears }),
        "living" => Ok(Stroke::Living {
            wound,
            unbrand,
            dyes,
        }),
        _ => Err("paint aceita dead e living"),
    }
}

fn extension(source: &str) -> String {
    source
        .rsplit_once('.')
        .map_or(String::new(), |parts| parts.1.to_lowercase())
}

fn read_take(take: &Take, from: &Path, credits: &mut Vec<Credit>) -> Result<Capture, ConvertError> {
    let path = from.join(&take.source);
    match extension(&take.source).as_str() {
        "bvh" => bvh::read(&take.name, &std::fs::read_to_string(&path)?, take.standing),
        kind @ ("fbx" | "gltf" | "glb") => {
            let scene = if kind == "fbx" {
                let options = fbx::Options {
                    rate: 60.,
                    motion_only: true,
                    ..Default::default()
                };
                fbx::read(&path, &options)?
            } else {
                // A troca de corpo acerta a escala: a unidade não importa.
                let options = gltf::Options {
                    rate: 60.,
                    motion_only: true,
                    ..Default::default()
                };
                gltf::read(&path, &options)?
            };
            for credit in scene.credits {
                if !credits.contains(&credit) {
                    credits.push(credit);
                }
            }
            let fail = |what: &str| ConvertError::new(format!("{}: {what}", take.source));
            let first = scene.motions.into_iter().next();
            let mut capture = first.ok_or_else(|| fail("sem movimento"))?;
            if let Some(file) = &take.reference {
                let options = fbx::Options {
                    motion_only: true,
                    ..Default::default()
                };
                let like = fbx::read(&from.join(file), &options)?.skeleton;
                capture.reference = like
                    .and_then(|like| motion::standing_like(&capture, &like))
                    .ok_or_else(|| fail("a referência não tem os mesmos ossos"))?;
            }
            Ok(capture)
        }
        other => Err(ConvertError::new(format!("movimento .{other} sem leitor"))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_recipe_reads_back_every_choice() {
        let recipe = Recipe::parse(
            "# pessoas
            credit a/ | Corpos | Alguém | https://exemplo | MIT
            body man a/b.fbx only=hipoly textures=a/t limit=1024 rest=woman relief=512
              paint dead tear=0,1,-0.1:0.03 wound=-0.2,1.4,0:0.05
              paint living brand=cover wound=0,1,0:0.1 dye=upper:ffffff>000000/ff0000 dye=0,1.2,-0.1+0,1.3,-0.1:0.03>808080/knit
            prop sedan c.glb joints=Wheel,Hood front=+x unit=0.01 finest=90000 drop=Badges cut=-1,0,-2..1,0.5,2 flat=Wheel_FR:0.05 erase=0.1,0.2..0.3,0.4 # rua
            moves human man,woman
              cycle walk a/d.bvh seconds=0..3.5 standing=0 rate=60
              stay fall e.fbx reference=a/b.fbx",
        )
        .unwrap();
        let [Item::Model(man), Item::Model(sedan), Item::Moves(human)] = &recipe.items[..] else {
            panic!("{recipe:?}");
        };
        assert_eq!(man.only.as_deref(), Some("hipoly"));
        assert_eq!((man.texture, man.textures.as_deref()), (1024, Some("a/t")));
        assert_eq!((man.relief, man.rest.as_deref()), (512, Some("woman")));
        let [
            Stroke::Dead { wound, tears },
            Stroke::Living { unbrand, dyes, .. },
        ] = &man.paint[..]
        else {
            panic!()
        };
        assert_eq!((wound.at.x, wound.radius, tears.len()), (-0.2, 0.05, 1));
        assert!(*unbrand);
        let [shirt, tie] = &dyes[..] else { panic!() };
        assert_eq!(shirt.area, Area::Piece(Piece::Upper, Vec3::ONE));
        assert_eq!(shirt.weave, Weave::Check(Vec3::X));
        assert_eq!((shirt.color, tie.weave), (Vec3::ZERO, Weave::Knit));
        assert!((tie.color.x - 0.2159).abs() < 1e-3, "{}", tie.color);
        let Area::Spots(spots) = &tie.area else {
            panic!()
        };
        assert_eq!((spots[0].radius, spots[1].radius), (0., 0.03));
        assert_eq!(spots[1].at, Vec3::new(0., 1.3, -0.1));
        assert_eq!(sedan.joints, ["Wheel", "Hood"]);
        assert_eq!((sedan.finest, man.finest), (Some(90_000), None));
        assert_eq!(
            (sedan.unit, &sedan.drop[..]),
            (0.01, &["Badges".to_string()][..])
        );
        let hub = Damage::Flat {
            wheel: "Wheel_FR".into(),
            drop: 0.05,
        };
        let badge = Damage::Cut {
            low: Vec3::new(-1., 0., -2.),
            high: Vec3::new(1., 0.5, 2.),
        };
        let mark = Damage::Erase {
            low: Vec2::new(0.1, 0.2),
            high: Vec2::new(0.3, 0.4),
        };
        assert_eq!(sedan.damage, [badge, hub, mark]);
        // Frente em +X vai para -Z.
        let front = glam::Quat::from_rotation_y(sedan.turn) * glam::Vec3::X;
        assert!(front.distance(glam::Vec3::NEG_Z) < 1e-6);
        assert_eq!(human.bodies, ["man", "woman"]);
        assert_eq!(human.takes[0].seconds, 0. ..3.5);
        assert_eq!(human.takes[0].standing, Some(0));
        assert_eq!(human.takes[1].reference.as_deref(), Some("a/b.fbx"));
        assert_eq!(
            (human.takes[1].kind, human.takes[1].rate),
            (Kind::Stay, 30.)
        );
        let mut credits = Vec::new();
        for source in ["a/b.fbx", "a/d.bvh", "c.glb"] {
            recipe.credit(source, &mut credits);
        }
        assert_eq!(credits.len(), 1);
        assert_eq!(credits[0].license, "MIT");
    }

    #[test]
    fn mistakes_name_the_line() {
        for (text, line) in [
            ("body man", 1),
            ("body man a.fbx\nbody ../x a.fbx", 2),
            ("body man ../../a.fbx", 1),
            ("body man /a.fbx", 1),
            ("body man a.fbx textures=../b", 1),
            ("body man a.fbx rest=../b", 1),
            ("moves h man,../b", 1),
            ("body man a.fbx unit=0.01", 1),
            ("cycle walk a.bvh", 1),
            ("moves h man\ncycle walk a.bvh seconds=1", 2),
            ("moves h man\ncycle walk a.bvh reference=b.fbx", 2),
            ("moves h man\ncycle walk a.fbx standing=0", 2),
            ("prop p a.gltf unit=-1", 1),
            ("prop p a.gltf front=y", 1),
            ("prop p a.gltf altura=2", 1),
            ("prop p a.gltf split joints=Porta", 1),
            ("prop p a.gltf rest=man", 1),
            ("prop p a.gltf cut=0,0,0..1,1", 1),
            ("prop p a.gltf cut=0,0,0..1,1,-1", 1),
            ("prop p a.gltf flat=roda:0", 1),
            ("body man a.glb erase=0,0..1,1", 1),
            ("paint dead wound=0,1,0:0.1", 1),
            ("body man a.fbx\npaint dead", 2),
            ("body man a.fbx\npaint dead wound=0,1:0.1", 2),
            ("body man a.fbx\npaint alive wound=0,1,0:0.1", 2),
            ("body man a.fbx\npaint living wound=0,1,0:0.1 brand=keep", 2),
            (
                "body man a.fbx\npaint living wound=0,1,0:0.1 tear=0,1,0:0.1",
                2,
            ),
            (
                "body man a.fbx\npaint living wound=0,1,0:0.1 dye=hat:ffffff>000000",
                2,
            ),
            (
                "body man a.fbx\npaint living wound=0,1,0:0.1 dye=upper:fff>000000",
                2,
            ),
            (
                "body man a.fbx\npaint living wound=0,1,0:0.1 dye=upper:ffffff>000000/silk",
                2,
            ),
            ("body man a.fbx\npaint dead wound=0,1,0", 2),
            ("credit a | b", 1),
            ("casa p a.gltf", 1),
        ] {
            let error = Recipe::parse(text).unwrap_err().to_string();
            assert!(error.contains(&format!("linha {line}")), "{text}: {error}");
        }
    }
}
