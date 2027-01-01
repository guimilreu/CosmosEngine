//! Da cena importada ao que vai para o arquivo: vértices únicos, tangentes,
//! níveis de detalhe com erro medido e texturas comprimidas.

use super::{
    ConvertError, Draft, Finish, Gloss, Scene,
    image::{self, Cooked, Image},
    simplify,
};
use crate::{
    ALBEDO, Catalog, EMISSION, FINISH, Frame, Geometry, Lod, Material, Mesh, NORMAL, Package,
    Paint, Section, Skin, Surface, WEAR, influences, rows,
};
use glam::Vec3;
use std::collections::HashMap;

/// Abaixo disto outro nível não paga a própria memória.
const FEWEST_TRIANGLES: usize = 96;
/// Um nível só entra se cortar ao menos este tanto do anterior.
const WORTHWHILE: f32 = 0.8;
/// Peso somado que se aceita perder ao ficar com quatro influências.
const NEGLIGIBLE: f32 = 0.02;

pub fn package(mut scene: Scene) -> Result<Package, ConvertError> {
    let mut package = Package::default();
    // Só vai para o arquivo o material que alguma malha usa.
    let mut kept: Vec<Option<usize>> = vec![None; scene.materials.len()];
    let mut finishes = Vec::new();
    for part in scene.meshes.iter_mut().flat_map(|mesh| &mut mesh.parts) {
        let missing = || ConvertError::new("malha cita um material que não existe");
        let slot = kept.get_mut(part.0).ok_or_else(missing)?;
        part.0 = *slot.get_or_insert_with(|| {
            finishes.push(std::mem::take(&mut scene.materials[part.0]));
            finishes.len() - 1
        });
    }
    for draft in &scene.meshes {
        let (mesh, geometry) = mesh(draft)?;
        package.catalog.meshes.push(mesh);
        package.geometry.push(geometry);
    }
    let images: Vec<Image> = scene
        .images
        .into_iter()
        .map(|image| image.fitted(usize::MAX, false))
        .collect();
    let mut shelf = Shelf::default();
    for finish in finishes {
        let material = shelf.material(finish, &images)?;
        package.catalog.materials.push(material);
    }
    for (texture, mips) in shelf.cooked {
        package.catalog.textures.push(texture);
        package.mips.push(mips);
    }
    package.catalog.skeleton = scene.skeleton;
    package.catalog.credits = scene.credits;
    Ok(package)
}

/// Uma linha por peça, para quem converte conferir o que saiu.
pub fn report(catalog: &Catalog, geometry: &[Vec<Geometry>]) -> String {
    let mut out = String::new();
    let mut line = |text: String| {
        out.push_str(&text);
        out.push('\n');
    };
    if let Some(skeleton) = &catalog.skeleton {
        line(format!("esqueleto: {} juntas", skeleton.len()));
    }
    for (mesh, levels) in catalog.meshes.iter().zip(geometry) {
        let size = Vec3::from(mesh.high) - Vec3::from(mesh.low);
        line(format!(
            "malha {}: {:.2} x {:.2} x {:.2} m",
            mesh.name, size.x, size.y, size.z
        ));
        for (i, (lod, geometry)) in mesh.lods.iter().zip(levels).enumerate() {
            line(format!(
                "  LOD{i}: {:>7} triângulos, {:>7} vértices, {} influências, erro {:.2} mm, {:.0} KB",
                lod.indices / 3,
                lod.vertices,
                geometry.reach,
                lod.error * 1000.,
                geometry.size() as f32 / 1024.
            ));
        }
    }
    for material in &catalog.materials {
        let named = |slot: usize| {
            let index = material.textures[slot].map(usize::from);
            index.map_or("-", |i| catalog.textures[i].name.as_str())
        };
        line(format!(
            "material {} ({:?}): cor {}, normal {}, acabamento {}",
            material.name,
            material.surface,
            named(ALBEDO),
            named(NORMAL),
            named(FINISH)
        ));
    }
    for credit in &catalog.credits {
        line(format!(
            "crédito: {}, de {} ({})",
            credit.title, credit.author, credit.license
        ));
    }
    out
}

/// Texturas já comprimidas, para duas superfícies com a mesma imagem não
/// ocuparem o dobro.
#[derive(Default)]
struct Shelf {
    cooked: Vec<Cooked>,
    index: HashMap<String, u16>,
}

impl Shelf {
    fn put(
        &mut self,
        key: String,
        cook: impl FnOnce() -> Result<Cooked, ConvertError>,
    ) -> Result<Option<u16>, ConvertError> {
        if let Some(&index) = self.index.get(&key) {
            return Ok(Some(index));
        }
        let index = u16::try_from(self.cooked.len())
            .map_err(|_| ConvertError::new("texturas demais em um arquivo"))?;
        self.cooked.push(cook()?);
        self.index.insert(key, index);
        Ok(Some(index))
    }

    fn material(&mut self, finish: Finish, images: &[Image]) -> Result<Material, ConvertError> {
        let find = |index: Option<usize>| match index {
            Some(i) => {
                let image = images.get(i);
                let missing = || ConvertError::new("material cita uma imagem que não existe");
                image.map(Some).ok_or_else(missing)
            }
            None => Ok(None),
        };
        let mut material = finish.material;
        if let Some(albedo) = find(finish.albedo)? {
            let cutout = matches!(
                material.surface,
                Surface::Cutout | Surface::Hair | Surface::Leaf
            );
            let cutoff = cutout.then_some(material.cutoff);
            let opacity = find(finish.opacity)?;
            let key = format!(
                "cor {:?} {:?} {cutoff:?} {:?}",
                finish.albedo, finish.opacity, material.surface
            );
            material.textures[ALBEDO] = self.put(key, || {
                Ok(match opacity {
                    Some(opacity) => with_opacity(albedo, opacity).cook_color(cutoff),
                    None if material.surface == Surface::Skin => albedo.cook_body(),
                    None => albedo.cook_color(cutoff),
                })
            })?;
        }
        if let Some(emission) = find(finish.emission)? {
            let key = format!("emissão {:?}", finish.emission);
            material.textures[EMISSION] = self.put(key, || Ok(emission.cook_color(None)))?;
        }
        if let Some(wear) = find(finish.wear)? {
            let key = format!("desgaste {:?}", finish.wear);
            material.textures[WEAR] = self.put(key, || Ok(wear.cook_data()))?;
        }
        let gloss = match finish.gloss {
            Gloss::None => None,
            Gloss::Orm(i) => find(Some(i))?.cloned(),
            Gloss::Specular(i) => find(Some(i))?.map(from_specular),
        };
        let Some(normal) = find(finish.normal)? else {
            if let Some(gloss) = gloss {
                let key = format!("acabamento {:?}", finish.gloss);
                material.textures[FINISH] = self.put(key, || Ok(gloss.cook_data()))?;
            }
            return Ok(material);
        };
        // Normal e aspereza saem juntas: a mesma normal com outro acabamento é
        // outro par.
        let key = format!("relevo {:?} {:?}", finish.normal, finish.gloss);
        let mut pair = None;
        let has_gloss = gloss.is_some();
        material.textures[NORMAL] = self.put(format!("{key} normal"), || {
            let gloss = match gloss {
                Some(gloss) => gloss.resized(normal.width, normal.height, false),
                None => Image {
                    name: String::new(),
                    pixels: vec![[255, 255, 0, 255]; normal.pixels.len()],
                    ..*normal
                },
            };
            let (relief, rough) = image::cook_relief(normal, &gloss)?;
            pair = Some(rough);
            Ok(relief)
        })?;
        if has_gloss {
            material.textures[FINISH] = self.put(format!("{key} acabamento"), || {
                pair.ok_or_else(|| ConvertError::new("acabamento sem par"))
            })?;
        }
        Ok(material)
    }
}

fn with_opacity(albedo: &Image, opacity: &Image) -> Image {
    let opacity = opacity.clone().resized(albedo.width, albedo.height, false);
    let mut out = albedo.clone();
    for (texel, mask) in out.pixels.iter_mut().zip(&opacity.pixels) {
        texel[3] = mask[0];
    }
    out
}

/// Mapas de brilho não medem aspereza. A curva põe pele e tecido, que têm
/// brilho baixo neles, entre 0,55 e 0,9, a faixa medida dessas superfícies.
fn from_specular(specular: &Image) -> Image {
    let mut out = specular.clone();
    for texel in &mut out.pixels {
        let shine = f32::from(texel[0].max(texel[1]).max(texel[2])) / 255.;
        let rough = 0.9 - 0.55 * shine.sqrt();
        *texel = [255, (rough * 255.) as u8, 0, 255];
    }
    out
}

/// Vértice como a placa o vê: se todos os bits batem, é o mesmo vértice.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct Key {
    position: [u32; 3],
    normal: [i16; 2],
    tangent: [i16; 2],
    uv: [u32; 2],
    color: [u8; 4],
    /// Cada vértice é de um material só, e assim a redução não os mistura.
    part: u32,
}

fn mesh(draft: &Draft) -> Result<(Mesh, Vec<Geometry>), ConvertError> {
    let fail = |what: &str| Err(ConvertError::new(format!("malha {}: {what}", draft.name)));
    let count = draft.positions.len();
    let indices: Vec<u32> = draft.parts.iter().flat_map(|p| &p.1).copied().collect();
    if indices.is_empty() || !indices.len().is_multiple_of(3) {
        return fail("sem triângulos");
    }
    if indices.iter().any(|&i| i as usize >= count) {
        return fail("índice fora da malha");
    }
    let same = |length: usize| length == 0 || length == count;
    if !same(draft.normals.len())
        || !same(draft.uvs.len())
        || !same(draft.colors.len())
        || !same(draft.weights.len())
    {
        return fail("fluxos de vértice com tamanhos diferentes");
    }
    if !draft
        .positions
        .iter()
        .all(|p| p.is_finite() && p.length() < 1e5)
    {
        return fail("posição inválida");
    }

    let positions: Vec<[f32; 3]> = draft.positions.iter().map(|&p| p.into()).collect();
    let normals: Vec<[f32; 3]> = if draft.normals.is_empty() {
        smooth_normals(&draft.positions, &indices)
    } else {
        let clean = |n: &Vec3| n.normalize_or(Vec3::Y).into();
        draft.normals.iter().map(clean).collect()
    };
    let uvs: Vec<[f32; 2]> = if draft.uvs.is_empty() {
        vec![[0.; 2]; count]
    } else {
        let clean = |v: f32| if v.is_finite() { v } else { 0. };
        draft
            .uvs
            .iter()
            .map(|uv| [clean(uv.x), clean(uv.y)])
            .collect()
    };
    let tangents = simplify::tangents(&indices, &positions, &normals, &uvs);

    let mut found: HashMap<Key, u32> = HashMap::new();
    let mut unique: Vec<(Key, u32)> = Vec::new();
    let mut corners = Vec::with_capacity(indices.len());
    let mut corner = 0;
    for (part, (_, triangles)) in draft.parts.iter().enumerate() {
        for &old in triangles {
            let i = old as usize;
            let [x, y, z, side] = tangents[corner];
            corner += 1;
            let frame = Frame::new(normals[i].into(), Vec3::new(x, y, z), side);
            let key = Key {
                position: positions[i].map(f32::to_bits),
                normal: frame.normal,
                tangent: frame.tangent,
                uv: uvs[i].map(f32::to_bits),
                color: draft.colors.get(i).copied().unwrap_or([255; 4]),
                part: part as u32,
            };
            corners.push(*found.entry(key).or_insert_with(|| {
                unique.push((key, old));
                unique.len() as u32 - 1
            }));
        }
    }
    drop(found);
    let positions: Vec<[f32; 3]> = unique
        .iter()
        .map(|(key, _)| key.position.map(f32::from_bits))
        .collect();
    let normals: Vec<[f32; 3]> = unique
        .iter()
        .map(|&(_, old)| normals[old as usize])
        .collect();
    let uvs: Vec<[f32; 2]> = unique
        .iter()
        .map(|(key, _)| key.uv.map(f32::from_bits))
        .collect();

    // O erro é sempre contra a malha de origem, mesmo que ela não entre no arquivo.
    let reduce = |target: usize| {
        let reduced = simplify::reduce(&corners, &positions, &normals, &uvs, target);
        let error = simplify::deviation(&positions, &corners, &reduced);
        (reduced, error)
    };
    let mut levels = vec![match draft.finest {
        Some(finest) if finest * 3 < corners.len() => reduce(finest * 3),
        _ => (corners.clone(), 0.),
    }];
    let mut target = levels[0].0.len() / 6 * 3;
    while target >= FEWEST_TRIANGLES * 3 {
        let (reduced, error) = reduce(target);
        let (last, last_error) = &levels[levels.len() - 1];
        if reduced.is_empty() || reduced.len() as f32 > last.len() as f32 * WORTHWHILE {
            break;
        }
        let error = error.max(*last_error);
        levels.push((reduced, error));
        target = target / 6 * 3;
    }

    let skinned = !draft.weights.is_empty();
    let truncated = draft.weights.iter().any(|set| {
        let mut weights: Vec<f32> = set.iter().map(|w| w.1).collect();
        weights.sort_by(|a, b| b.total_cmp(a));
        weights.iter().skip(4).sum::<f32>() > NEGLIGIBLE * weights.iter().sum::<f32>()
    });
    let mut lods = Vec::new();
    let mut geometry = Vec::new();
    for (level, (corners, error)) in levels.into_iter().enumerate() {
        let mut parts = vec![Vec::new(); draft.parts.len()];
        for triangle in corners.as_chunks::<3>().0 {
            parts[unique[triangle[0] as usize].0.part as usize].extend_from_slice(triangle);
        }
        let order = simplify::arrange(&mut parts, unique.len());
        let mut sections = Vec::new();
        let mut first = 0;
        for ((material, _), part) in draft.parts.iter().zip(&parts) {
            if !part.is_empty() {
                sections.push(Section {
                    material: *material as u32,
                    first,
                    count: part.len() as u32,
                });
                first += part.len() as u32;
            }
        }
        // De longe, ninguém distingue a quinta influência.
        let reach = match (skinned, truncated && level < 2) {
            (false, _) => 0,
            (true, false) => 4,
            (true, true) => 8,
        };
        let mut set = Vec::new();
        if skinned {
            for &vertex in &order {
                let weights = &draft.weights[unique[vertex as usize].1 as usize];
                let Some(chosen) = influences(weights, reach) else {
                    return fail("vértice sem nenhuma junta");
                };
                set.extend(chosen);
            }
        }
        let keys = order.iter().map(|&vertex| unique[vertex as usize].0);
        lods.push(Lod {
            error,
            vertices: order.len() as u32,
            indices: first,
        });
        geometry.push(Geometry {
            positions: keys
                .clone()
                .map(|k| k.position.map(f32::from_bits))
                .collect(),
            frames: keys
                .clone()
                .map(|k| Frame {
                    normal: k.normal,
                    tangent: k.tangent,
                })
                .collect(),
            paints: keys
                .map(|k| Paint {
                    uv: k.uv.map(f32::from_bits),
                    color: k.color,
                })
                .collect(),
            reach: reach as u32,
            influences: set,
            indices: parts.into_iter().flatten().collect(),
            sections,
        });
    }

    let corners = positions.iter().map(|&p| Vec3::from(p));
    let mesh = Mesh {
        name: draft.name.clone(),
        low: corners.clone().fold(Vec3::MAX, Vec3::min).into(),
        high: corners.fold(Vec3::MIN, Vec3::max).into(),
        lods,
        skin: skinned.then(|| Skin {
            joints: draft.palette.iter().map(|p| p.0).collect(),
            inverse_bind: draft.palette.iter().map(|p| rows(p.1)).collect(),
        }),
    };
    Ok((mesh, geometry))
}

/// Média das faces em volta de cada posição, pesada pela área.
pub(super) fn smooth_normals(positions: &[Vec3], indices: &[u32]) -> Vec<[f32; 3]> {
    // Vértices repetidos por causa da textura contam como um só, mesmo que o
    // arredondamento os separe por menos de um centésimo de milímetro.
    let mut sums: HashMap<[i64; 3], Vec3> = HashMap::new();
    let key = |p: Vec3| p.to_array().map(|v| (v * 1e5).round() as i64);
    for triangle in indices.as_chunks::<3>().0 {
        let [a, b, c] = triangle.map(|i| positions[i as usize]);
        let face = (b - a).cross(c - a);
        for p in [a, b, c] {
            *sums.entry(key(p)).or_default() += face;
        }
    }
    let normal = |p: &Vec3| sums.get(&key(*p)).copied().unwrap_or(Vec3::Y);
    positions
        .iter()
        .map(|p| normal(p).normalize_or(Vec3::Y).into())
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Asset, convert::simplify::tests::sphere};
    use cosmos_animation::{NO_PARENT, Skeleton, Transform};
    use glam::{Affine3A, Vec2};
    use std::io::Cursor;

    /// Esfera de dois materiais: calota de cima e de baixo.
    fn draft() -> Draft {
        let (positions, uvs, indices) = sphere(40);
        let middle = indices.len() / 2;
        Draft {
            name: "esfera".into(),
            normals: positions.iter().map(|&p| p.into()).collect(),
            positions: positions.into_iter().map(Vec3::from).collect(),
            uvs: uvs.into_iter().map(Vec2::from).collect(),
            parts: vec![
                (1, indices[..middle].to_vec()),
                (0, indices[middle..].to_vec()),
            ],
            ..Default::default()
        }
    }

    fn scene(draft: Draft) -> Scene {
        Scene {
            meshes: vec![draft],
            materials: vec![Finish::default(), Finish::default()],
            ..Default::default()
        }
    }

    fn named(name: &str) -> Finish {
        let mut finish = Finish::default();
        finish.material.name = name.into();
        finish
    }

    #[test]
    fn levels_shrink_and_keep_materials_apart() {
        let mut scene = scene(draft());
        // Ninguém usa o do meio, e ele não vai para o arquivo.
        scene.materials = ["baixo", "sobra", "alto"].map(named).to_vec();
        scene.meshes[0].parts[0].0 = 2;
        let package = package(scene).unwrap();
        let materials = package.catalog.materials.iter().map(|m| m.name.as_str());
        assert_eq!(materials.collect::<Vec<_>>(), ["alto", "baixo"]);
        let mesh = &package.catalog.meshes[0];
        assert!(mesh.lods.len() >= 4, "{}", mesh.lods.len());
        for pair in mesh.lods.windows(2) {
            assert!(pair[1].indices < pair[0].indices && pair[1].error >= pair[0].error);
        }
        assert_eq!(mesh.lods[0].error, 0.);
        assert!(mesh.lods.last().unwrap().error < 0.2);
        for geometry in &package.geometry[0] {
            assert_eq!(geometry.sections.len(), 2);
            assert_eq!(geometry.sections[0].material, 0);
            // A calota de cima nunca usa um vértice abaixo do equador.
            let top = &geometry.sections[0];
            for &i in &geometry.indices[..top.count as usize] {
                assert!(geometry.positions[i as usize][1] > -1e-3);
            }
            for (p, frame) in geometry.positions.iter().zip(&geometry.frames) {
                assert!(frame.normal().distance(Vec3::from(*p)) < 1e-3);
                assert!(frame.tangent().dot(frame.normal()).abs() < 0.02);
            }
        }
        let bytes = package.write().unwrap();
        let back = Asset::open(Cursor::new(&bytes))
            .unwrap()
            .read_all()
            .unwrap();
        assert_eq!(back, package);
    }

    #[test]
    fn a_dense_source_starts_at_the_size_the_recipe_asks() {
        let whole = mesh(&draft()).unwrap().0;
        let most = whole.lods[0].indices / 3;
        let mut dense = draft();
        dense.finest = Some(most as usize / 3);
        let asked = mesh(&dense).unwrap().0;
        let (first, second) = (&asked.lods[0], &asked.lods[1]);
        let triangles = first.indices / 3;
        assert!(
            triangles.abs_diff(most / 3) < most / 50,
            "{triangles} de {most}"
        );
        assert!(first.error > 0. && second.error >= first.error);
        assert!(second.indices < first.indices * 6 / 10);
        // Pedir mais do que a malha tem não muda nada.
        dense.finest = Some(most as usize);
        assert_eq!(mesh(&dense).unwrap().0, whole);
    }

    #[test]
    fn repeated_corners_are_welded() {
        let mut loose = draft();
        let corners: Vec<u32> = loose.parts.iter().flat_map(|p| &p.1).copied().collect();
        let pick = |list: &[Vec3]| {
            corners
                .iter()
                .map(|&i| list[i as usize])
                .collect::<Vec<_>>()
        };
        loose.uvs = corners.iter().map(|&i| loose.uvs[i as usize]).collect();
        (loose.positions, loose.normals) = (pick(&loose.positions), pick(&loose.normals));
        let middle = corners.len() as u32 / 2;
        loose.parts = vec![
            (1, (0..middle).collect()),
            (0, (middle..corners.len() as u32).collect()),
        ];
        let packed = mesh(&loose).unwrap().0;
        let shared = mesh(&draft()).unwrap().0;
        assert_eq!(packed.lods[0].vertices, shared.lods[0].vertices);
    }

    #[test]
    fn skin_uses_eight_influences_only_where_they_matter() {
        let joint = |i: usize| {
            let parent = if i == 0 { NO_PARENT } else { 0 };
            (format!("j{i}"), parent, Transform::IDENTITY)
        };
        let (mut names, mut parents, mut rest) = (Vec::new(), Vec::new(), Vec::new());
        for i in 0..6 {
            let (name, parent, t) = joint(i);
            names.push(name);
            parents.push(parent);
            rest.push(t);
        }
        let mut skinned = draft();
        skinned.palette = (0..6).map(|i| (i, Affine3A::IDENTITY)).collect();
        let spread = |share: f32| {
            let mut set: Vec<(u16, f32)> = (0..4).map(|i| (i, 0.25)).collect();
            set.extend([(4, share), (5, share)]);
            set
        };
        for (share, expected) in [(0.001, [4, 4, 4]), (0.1, [8, 8, 4])] {
            skinned.weights = vec![spread(share); skinned.positions.len()];
            let mut scene = scene(skinned.clone());
            let bones = Skeleton::new(names.clone(), parents.clone(), rest.clone());
            scene.skeleton = Some(bones.unwrap());
            let package = package(scene).unwrap();
            let reach: Vec<u32> = package.geometry[0].iter().map(|g| g.reach).collect();
            assert_eq!(reach[..3], expected);
            package.write().unwrap();
        }
        skinned.weights = vec![vec![(0, 0.)]; skinned.positions.len()];
        assert!(mesh(&skinned).is_err());
    }

    #[test]
    fn missing_normals_come_from_the_surface() {
        let mut bare = draft();
        bare.normals.clear();
        let (_, geometry) = mesh(&bare).unwrap();
        for (p, frame) in geometry[0].positions.iter().zip(&geometry[0].frames) {
            assert!(frame.normal().dot(Vec3::from(*p)) > 0.99, "{p:?}");
        }
    }

    #[test]
    fn materials_share_the_same_image() {
        let picture = |name: &str, texel| Image {
            name: name.into(),
            width: 8,
            height: 8,
            pixels: vec![texel; 64],
        };
        let mut scene = scene(draft());
        scene.images = vec![
            picture("cor", [200, 100, 50, 255]),
            picture("normal", [128, 128, 255, 255]),
            picture("brilho", [64, 64, 64, 255]),
        ];
        for material in &mut scene.materials {
            material.albedo = Some(0);
            material.normal = Some(1);
        }
        scene.materials[0].gloss = Gloss::Specular(2);
        let package = package(scene).unwrap();
        // A primeira parte da malha é a do material 1.
        let [second, first] = &package.catalog.materials[..] else {
            panic!()
        };
        assert_eq!(first.textures[ALBEDO], second.textures[ALBEDO]);
        assert!(first.textures[FINISH].is_some() && second.textures[FINISH].is_none());
        assert_eq!(package.catalog.textures.len(), 4);
        package.write().unwrap();
    }

    #[test]
    fn nonsense_is_refused_with_the_name_of_the_mesh() {
        let mut far = draft();
        far.positions[3].x = f32::NAN;
        let mut wrong = draft();
        wrong.parts[0].1[0] = 1 << 30;
        let mut uneven = draft();
        uneven.uvs.pop();
        for bad in [far, wrong, uneven, Draft::default()] {
            assert!(mesh(&bad).unwrap_err().to_string().starts_with("malha"));
        }
    }
}
