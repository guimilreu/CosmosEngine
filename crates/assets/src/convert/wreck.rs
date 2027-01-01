//! O que muda em um objeto antes de ele entrar no jogo: marca de fábrica fora e
//! pneu murcho.

use super::{ConvertError, Draft, Scene, image::Image};
use cosmos_animation::{Skeleton, Transform};
use glam::{Vec2, Vec3};

#[derive(Clone, Debug, PartialEq)]
pub enum Damage {
    /// Tira os triângulos que cabem inteiros na caixa, em metros.
    Cut { low: Vec3, high: Vec3 },
    /// Esvazia o pneu desta junta, com o aro `drop` metros mais baixo.
    Flat { wheel: String, drop: f32 },
    /// Cobre um retângulo da cor com o que há dos dois lados dele. Em frações da
    /// imagem, a partir do canto de cima.
    Erase { low: Vec2, high: Vec2 },
}

pub fn apply(scene: &mut Scene, damage: &[Damage]) -> Result<(), ConvertError> {
    damage.iter().try_for_each(|damage| match damage {
        Damage::Cut { low, high } => cut(scene, *low, *high),
        Damage::Flat { wheel, drop } => flat(scene, wheel, *drop),
        Damage::Erase { low, high } => erase(scene, *low, *high),
    })
}

fn cut(scene: &mut Scene, low: Vec3, high: Vec3) -> Result<(), ConvertError> {
    let mut gone = 0;
    for draft in &mut scene.meshes {
        let positions = &draft.positions;
        let inside = |i: &u32| {
            let p = positions[*i as usize];
            p.cmpge(low).all() && p.cmple(high).all()
        };
        for (_, indices) in &mut draft.parts {
            let kept = indices.as_chunks::<3>().0.iter();
            let kept = kept.filter(|face| !face.iter().all(inside));
            let kept: Vec<u32> = kept.flatten().copied().collect();
            gone += indices.len() - kept.len();
            *indices = kept;
        }
    }
    if gone == 0 {
        return Err(ConvertError::new("a caixa de cut não pega nada"));
    }
    Ok(())
}

/// Quanto cada ponto da carroceria desce quando um canto murcha: três quartos no
/// próprio, um quarto nos vizinhos, e o oposto sobe um quarto.
fn sag(hub: Vec3, drop: f32, p: Vec3) -> f32 {
    0.25 * drop * (1. + p.x / hub.x + p.z / hub.z)
}

/// Vértice da roda murcha. A borracha entre o aro e o chão se achata e se espalha.
fn slump(hub: Vec3, drop: f32, p: Vec3) -> Vec3 {
    // O aro ocupa cerca de 62% do raio.
    let rim = hub.y * 0.38;
    if p.y >= rim {
        return p - Vec3::Y * drop;
    }
    let deep = 1. - p.y / rim;
    let bulge = 0.026 * (std::f32::consts::PI * deep.powf(0.7)).sin();
    Vec3::new(
        p.x + bulge * ((p.x - hub.x) / 0.09).clamp(-1., 1.),
        p.y * (rim - drop) / rim,
        p.z + (p.z - hub.z) * 0.1 * deep,
    )
}

fn flat(scene: &mut Scene, wheel: &str, drop: f32) -> Result<(), ConvertError> {
    let fail = |what: &str| ConvertError::new(format!("flat {wheel}: {what}"));
    let skeleton = scene.skeleton.as_ref();
    let skeleton = skeleton.ok_or_else(|| fail("o objeto não tem juntas"))?;
    let names = skeleton.names();
    // Uma opção da receita não tem espaço.
    let ours = |name: &String| name.replace(' ', "_").ends_with(wheel);
    let ours = names.iter().position(ours);
    let ours = ours.ok_or_else(|| fail("junta desconhecida"))?;
    // "Roda_FL" e "Roda_RR" são da mesma família.
    let stem = wheel.split('_').next().unwrap_or(wheel);
    let wheels: Vec<bool> = names.iter().map(|name| name.contains(stem)).collect();
    let mut model = vec![Transform::IDENTITY; skeleton.len()];
    skeleton.to_model(skeleton.rest(), &mut model);
    let hub = model[ours].translation;
    if hub.y * 0.38 <= drop {
        return Err(fail("o aro passaria do chão"));
    }
    let moved = |joint: usize, p: Vec3| match (joint == ours, wheels[joint]) {
        (true, _) => slump(hub, drop, p),
        (_, true) => p,
        _ => p - Vec3::Y * sag(hub, drop, p),
    };
    for draft in &mut scene.meshes {
        let joints: Vec<usize> = (0..draft.positions.len())
            .map(|vertex| joint(draft, vertex))
            .collect();
        for (p, joint) in draft.positions.iter_mut().zip(joints) {
            *p = moved(joint, *p);
        }
    }
    // As dobradiças acompanham a carroceria.
    for (joint, place) in model.iter_mut().enumerate().skip(1) {
        let at = place.translation;
        place.translation = if joint == ours {
            at - Vec3::Y * drop
        } else {
            moved(joint, at)
        };
    }
    for draft in &mut scene.meshes {
        for (joint, inverse) in &mut draft.palette {
            *inverse = model[usize::from(*joint)].affine().inverse();
        }
    }
    let local = (0..skeleton.len()).map(|joint| match skeleton.parent(joint) {
        Some(parent) => model[parent].inverse() * model[joint],
        None => model[joint],
    });
    let (names, parents) = (names.to_vec(), skeleton.parents().to_vec());
    scene.skeleton = Some(Skeleton::new(names, parents, local.collect())?);
    Ok(())
}

/// Junta que carrega o vértice. Peça rígida tem uma só.
fn joint(draft: &Draft, vertex: usize) -> usize {
    let weights = draft.weights.get(vertex);
    let heaviest = weights.and_then(|w| w.iter().max_by(|a, b| a.1.total_cmp(&b.1)));
    let slot = heaviest.map_or(0, |weight| usize::from(weight.0));
    draft
        .palette
        .get(slot)
        .map_or(0, |bone| usize::from(bone.0))
}

fn erase(scene: &mut Scene, low: Vec2, high: Vec2) -> Result<(), ConvertError> {
    let mut images: Vec<usize> = scene.materials.iter().filter_map(|m| m.albedo).collect();
    images.sort_unstable();
    images.dedup();
    for image in images {
        cover(&mut scene.images[image], low, high);
    }
    Ok(())
}

fn cover(image: &mut Image, low: Vec2, high: Vec2) {
    let size = Vec2::new(image.width as f32, image.height as f32);
    let from = (low * size).floor().max(Vec2::ONE).as_usizevec2();
    let to = (high * size).ceil().min(size - 1.).as_usizevec2();
    for y in from.y..to.y {
        let row = y * image.width;
        let (left, right) = (image.pixels[row + from.x - 1], image.pixels[row + to.x]);
        for x in from.x..to.x {
            let t = (x + 1 - from.x) as f32 / (to.x + 1 - from.x) as f32;
            let mix = |c: usize| f32::from(left[c]) * (1. - t) + f32::from(right[c]) * t;
            image.pixels[row + x] = [0, 1, 2, 3].map(|c| mix(c).round() as u8);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const HUB: Vec3 = Vec3::new(-0.73, 0.306, -1.33);

    #[test]
    fn a_flat_tire_keeps_the_ground_and_lowers_its_corner_the_most() {
        let drop = 0.06;
        let floor = slump(HUB, drop, HUB.with_y(0.));
        assert!(floor.y.abs() < 1e-6, "{floor}");
        let top = slump(HUB, drop, HUB + Vec3::Y * HUB.y);
        assert!((top.y - (2. * HUB.y - drop)).abs() < 1e-6, "{top}");
        // Nada rasga na altura em que a borracha começa a achatar.
        let rim = HUB.y * 0.38;
        let (above, below) = (HUB.with_y(rim + 1e-5), HUB.with_y(rim - 1e-5));
        let gap = slump(HUB, drop, above).distance(slump(HUB, drop, below));
        assert!(gap < 1e-3, "{gap}");
        let corner = |x: f32, z: f32| sag(HUB, drop, Vec3::new(HUB.x * x, 0.5, HUB.z * z)) / drop;
        assert!((corner(1., 1.) - 0.75).abs() < 1e-5);
        assert!((corner(-1., 1.) - 0.25).abs() < 1e-5);
        assert!((corner(-1., -1.) + 0.25).abs() < 1e-5);
    }

    #[test]
    fn a_mark_takes_the_color_around_it_and_nothing_else_changes() {
        let mut image = Image {
            name: String::new(),
            width: 10,
            height: 10,
            pixels: vec![[200, 100, 50, 255]; 100],
        };
        for y in 4..6 {
            for x in 3..7 {
                image.pixels[y * 10 + x] = [0, 0, 0, 255];
            }
        }
        image.pixels[0] = [1, 2, 3, 4];
        cover(&mut image, Vec2::new(0.3, 0.4), Vec2::new(0.7, 0.6));
        assert_eq!(image.pixels[0], [1, 2, 3, 4]);
        assert!(image.pixels[1..].iter().all(|p| *p == [200, 100, 50, 255]));
    }

    #[test]
    fn a_cut_only_takes_what_fits_whole_in_the_box() {
        let draft = Draft {
            positions: vec![Vec3::ZERO, Vec3::X, Vec3::Y, Vec3::X * 9.],
            parts: vec![(0, vec![0, 1, 2, 1, 2, 3])],
            ..Default::default()
        };
        let mut scene = Scene {
            meshes: vec![draft],
            ..Default::default()
        };
        cut(&mut scene, Vec3::splat(-0.1), Vec3::splat(1.1)).unwrap();
        assert_eq!(scene.meshes[0].parts[0].1, [1, 2, 3]);
        assert!(cut(&mut scene, Vec3::splat(-0.1), Vec3::splat(1.1)).is_err());
    }
}
