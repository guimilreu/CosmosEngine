//! Roupa de escritório vira roupa de quem anda a pé há semanas. As dobras da foto
//! ficam; a cor, o pano e o calçado mudam.

use super::{
    atlas::{Atlas, Point, layered, noise},
    image::Image,
    paint::{Anatomy, Spot, Stuff, average, blur, color, gap, luma, majority, ramp, texel},
};
use cosmos_animation::Part;
use glam::{Vec2, Vec3, Vec4, vec3};
use std::f32::consts::TAU;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Piece {
    Upper,
    Lower,
    /// Também a pele do pé e da canela que a calça deixa à mostra: um sapato
    /// decotado vira bota.
    Shoe,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Area {
    /// O pano da peça que na foto tem esta cor.
    Piece(Piece, Vec3),
    /// Lugares do corpo em repouso, seja qual for a cor. Raio zero é o molde de
    /// costura inteiro que passa ali.
    Spots(Vec<Spot>),
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Weave {
    Plain,
    Denim,
    Knit,
    /// Flanela com faixas desta outra cor.
    Check(Vec3),
}

/// As cores são lineares.
#[derive(Clone, Debug, PartialEq)]
pub struct Dye {
    pub area: Area,
    pub color: Vec3,
    pub weave: Weave,
}

const NONE: u8 = u8::MAX;
/// Mais longe que isto de qualquer pano, é fivela, botão ou etiqueta.
const FOREIGN: f32 = 0.95;
/// Desvio do claro e do escuro das dobras, em logaritmo. A foto traz pouco no
/// preto e no branco, e muito no xadrez.
const FOLDS: f32 = 0.17;

/// Orientação do pano em um molde: para onde o fio corre no mapa, e metros por
/// texel.
#[derive(Clone, Copy, Debug, Default)]
struct Grain {
    along: Vec2,
    size: f32,
}

/// Refaz as peças pedidas e corrige `stuff` onde a cor mostrou outra coisa.
pub(super) fn dress(
    atlas: &Atlas,
    image: &mut Image,
    stuff: &mut [Stuff],
    body: &Anatomy,
    dyes: &[Dye],
) {
    let owners = owners(atlas, image, stuff, body, dyes);
    let grains = grains(atlas, body);
    let folds = folds(atlas, image, &owners, &grains, dyes);
    atlas.paint(image, |i, point, pixel| {
        let owner = owners[i];
        let Some(dye) = dyes.get(usize::from(owner)) else {
            return pixel;
        };
        let grain = grains[usize::from(point.island)];
        let at = Vec2::new((i % atlas.width) as f32, (i / atlas.width) as f32);
        let fold = folds[i].clamp(-0.85, 0.5).exp();
        let thread = Vec2::new(at.perp_dot(grain.along), at.dot(grain.along)) * grain.size;
        let cloth = woven(dye, thread, point.at) * fold;
        // O sol desbota o que olha para cima, e a lavagem desbota por igual.
        let sun = ramp(0.25, 0.95, point.normal.y);
        let worn = ramp(-0.1, 0.5, layered(point.at * 7. + 23., 3));
        let faded = (0.16 * sun + 0.13 * worn).min(0.25);
        let pale = Vec3::splat(luma(cloth) * 1.5 + 0.02) * vec3(1.03, 1., 0.94);
        texel(cloth.lerp(pale, faded), pixel[3])
    });
}

/// Cor do pano limpo e novo, no fio e na trama. `thread` está em metros.
fn woven(dye: &Dye, thread: Vec2, at: Vec3) -> Vec3 {
    let (across, along) = (thread.x, thread.y);
    let fuzz = 1. + 0.09 * layered(at * 210., 2);
    match dye.weave {
        Weave::Plain => dye.color * fuzz,
        Weave::Denim => {
            // O fio branco da trama aparece entre os azuis.
            let fleck = noise(vec3(across * 780., along * 150., 3.));
            let light = dye.color.lerp(Vec3::splat(0.4), 0.13);
            dye.color.lerp(light, 0.5 + 0.9 * fleck) * fuzz
        }
        Weave::Knit => {
            let rib = (across * TAU / 0.0075).cos();
            let stitch = noise(vec3(across * 260., along * 420., 9.));
            let wool = 1. + 0.22 * layered(at * 90. + 5., 2);
            dye.color * (0.93 + 0.13 * rib + 0.12 * stitch) * wool
        }
        Weave::Check(other) => {
            let band = |v: f32| {
                let place = (v / 0.074).rem_euclid(1.);
                ramp(0.24, 0.26, (place - 0.5).abs())
            };
            let line = |v: f32| ramp(0.028, 0.016, ((v / 0.074).rem_euclid(1.) - 0.25).abs());
            let mixed = dye.color.lerp(other, (band(across) + band(along)) * 0.5);
            let pale = mixed.lerp(Vec3::splat(0.42), 0.3);
            mixed.lerp(pale, line(across).max(line(along))) * fuzz
        }
    }
}

/// Que tinta cada texel recebe.
fn owners(
    atlas: &Atlas,
    image: &Image,
    stuff: &mut [Stuff],
    body: &Anatomy,
    dyes: &[Dye],
) -> Vec<u8> {
    let palm = |p: &Point| matches!(body.part(p), Some(Part::Hand | Part::Finger(..)));
    let flesh = average(atlas, image, palm).unwrap_or(vec3(0.4, 0.16, 0.11));
    let whole: Vec<(u8, u16)> = dyes
        .iter()
        .enumerate()
        .filter_map(|(dye, d)| match &d.area {
            Area::Spots(spots) => Some((dye as u8, spots)),
            Area::Piece(..) => None,
        })
        .flat_map(|(dye, spots)| {
            spots
                .iter()
                .filter(|s| s.radius == 0.)
                .map(move |s| (dye, s))
        })
        .filter_map(|(dye, spot)| {
            let points = atlas.points.iter().flatten();
            let near = |p: &&Point| p.at.distance_squared(spot.at);
            let point = points.min_by(|a, b| near(a).total_cmp(&near(b)))?;
            Some((dye, point.island))
        })
        .collect();
    let shoes = dyes
        .iter()
        .position(|d| matches!(d.area, Area::Piece(Piece::Shoe, _)));
    let choose = |i: usize, stuff: Stuff| -> (u8, Stuff) {
        let Some(point) = &atlas.points[i] else {
            return (NONE, stuff);
        };
        let part = body.part(point);
        let kept = matches!(stuff, Stuff::Hair | Stuff::Eye | Stuff::Mouth);
        if kept || body.on_head(point) || matches!(part, Some(Part::Finger(..))) {
            return (NONE, stuff);
        }
        let now = color(image.pixels[i]);
        let own = match (stuff, part) {
            (Stuff::Shoe, _) | (_, Some(Part::Foot | Part::Toes)) => Piece::Shoe,
            (Stuff::Lower, _) => Piece::Lower,
            _ if point.at.y < body.hips => Piece::Lower,
            _ => Piece::Upper,
        };
        let cloth = dyes.iter().enumerate().filter_map(|(dye, d)| match d.area {
            // Uma ponta da camisa pode cair no molde da calça.
            Area::Piece(piece, from) if (piece == Piece::Shoe) == (own == Piece::Shoe) => {
                let away = if piece == own { 0. } else { 0.25 };
                Some((dye as u8, gap(now, from) + away))
            }
            _ => None,
        });
        let nearest = cloth.min_by(|a, b| a.1.total_cmp(&b.1));
        let (dye, away) = nearest.unwrap_or((NONE, f32::MAX));
        // Do umbigo ao joelho ninguém anda nu, e a cor ali engana.
        let hips = part.is_none() && point.at.y < body.hips + 0.05;
        let covered = hips || part == Some(Part::UpperLeg);
        let bare = !covered && gap(now, flesh) < away;
        if bare {
            let foot = matches!(part, Some(Part::LowerLeg | Part::Foot | Part::Toes));
            return match shoes.filter(|_| foot) {
                Some(shoes) => (shoes as u8, Stuff::Shoe),
                None => (NONE, Stuff::Skin),
            };
        }
        if let Some((dye, _)) = whole.iter().find(|w| w.1 == point.island) {
            return (*dye, stuff);
        }
        let inside = dyes.iter().position(|d| match &d.area {
            Area::Spots(spots) => spots.iter().any(|s| point.at.distance(s.at) < s.radius),
            Area::Piece(..) => false,
        });
        if let Some(dye) = inside {
            return (dye as u8, stuff);
        }
        let known = away < FOREIGN || own == Piece::Shoe;
        (if known { dye } else { NONE }, stuff)
    };
    let mut raw = vec![NONE; stuff.len()];
    for (i, (owner, stuff)) in raw.iter_mut().zip(stuff.iter_mut()).enumerate() {
        (*owner, *stuff) = choose(i, *stuff);
    }
    let mut kinds: Vec<u8> = (0..dyes.len() as u8).collect();
    kinds.push(NONE);
    let settled = majority(atlas, &raw, &kinds);
    // A cor engana dentro de um molde de um pano só: uma dobra escura da camisa
    // branca parece o forro do colete.
    let mut counts: Vec<Vec<u32>> = Vec::new();
    for (owner, point) in settled.iter().zip(&atlas.points) {
        let (Some(point), true) = (point, *owner != NONE) else {
            continue;
        };
        let island = usize::from(point.island);
        if counts.len() <= island {
            counts.resize(island + 1, vec![0; dyes.len()]);
        }
        counts[island][usize::from(*owner)] += 1;
    }
    let ruler = |island: u16| {
        let counts = counts.get(usize::from(island))?;
        let total: u32 = counts.iter().sum();
        let most = (0..counts.len()).max_by_key(|dye| counts[*dye])?;
        (counts[most] as f32 > 0.86 * total as f32).then_some(most as u8)
    };
    let rulers: Vec<Option<u8>> = (0..counts.len() as u16).map(ruler).collect();
    let owner = settled.iter().zip(&atlas.points).map(|(owner, point)| {
        let ruler = point.and_then(|p| rulers.get(usize::from(p.island)).copied().flatten());
        match ruler {
            Some(ruler) if *owner != NONE => ruler,
            _ => *owner,
        }
    });
    owner.collect()
}

/// O fio corre ao longo do braço ou do corpo, e no mapa cada molde está em uma
/// direção. Sai da reta que melhor explica a altura do corpo pelos texels.
fn grains(atlas: &Atlas, body: &Anatomy) -> Vec<Grain> {
    #[derive(Clone, Copy, Default)]
    struct Fit {
        n: f64,
        x: f64,
        y: f64,
        a: f64,
        xx: f64,
        xy: f64,
        yy: f64,
        xa: f64,
        ya: f64,
        /// Distância no corpo entre texels vizinhos, somada.
        step: f64,
        steps: f64,
    }
    let mut fits: Vec<Fit> = Vec::new();
    for (i, point) in atlas.points.iter().enumerate().step_by(3) {
        let Some(point) = point else { continue };
        let island = usize::from(point.island);
        if fits.len() <= island {
            fits.resize(island + 1, Fit::default());
        }
        let fit = &mut fits[island];
        let along = body.sleeve(point).unwrap_or(Vec3::Y).dot(point.at);
        let (x, y, a) = (
            (i % atlas.width) as f64,
            (i / atlas.width) as f64,
            f64::from(along),
        );
        fit.n += 1.;
        fit.x += x;
        fit.y += y;
        fit.a += a;
        fit.xx += x * x;
        fit.xy += x * y;
        fit.yy += y * y;
        fit.xa += x * a;
        fit.ya += y * a;
        let next = atlas.points.get(i + 1).copied().flatten();
        let beside = |n: &Point| n.island == point.island && (i + 1) % atlas.width != 0;
        if let Some(next) = next.filter(beside) {
            let step = f64::from(next.at.distance(point.at));
            // A borda do molde repete o ponto dela.
            if step > 0. {
                fit.step += step;
                fit.steps += 1.;
            }
        }
    }
    let grain = |f: &Fit| {
        let (xx, xy, yy) = (
            f.xx - f.x * f.x / f.n,
            f.xy - f.x * f.y / f.n,
            f.yy - f.y * f.y / f.n,
        );
        let (xa, ya) = (f.xa - f.x * f.a / f.n, f.ya - f.y * f.a / f.n);
        let area = xx * yy - xy * xy;
        let slope = if area.abs() > 1e-9 {
            Vec2::new(
                ((yy * xa - xy * ya) / area) as f32,
                ((xx * ya - xy * xa) / area) as f32,
            )
        } else {
            Vec2::ZERO
        };
        Grain {
            along: slope.normalize_or(Vec2::Y),
            size: (f.step / f.steps.max(1.)) as f32,
        }
    };
    fits.iter().map(grain).collect()
}

/// Claro e escuro das dobras em logaritmo, com o mesmo contraste em qualquer pano.
fn folds(atlas: &Atlas, image: &Image, owners: &[u8], grains: &[Grain], dyes: &[Dye]) -> Vec<f32> {
    let mut logs: Vec<f32> = image
        .pixels
        .iter()
        .map(|pixel| (luma(color(*pixel)) + 0.002).ln())
        .collect();
    let smooth: Vec<usize> = (0..dyes.len())
        .filter(|dye| dyes[*dye].weave == Weave::Denim)
        .collect();
    if !smooth.is_empty() {
        // O jeans entra no lugar de um pano estampado: sobra só a dobra larga.
        let ours = |owner: u8| smooth.contains(&usize::from(owner));
        let mut field: Vec<Vec4> = logs
            .iter()
            .zip(owners)
            .map(|(log, owner)| {
                let weight = if ours(*owner) { 1. } else { 0. };
                Vec4::new(log * weight, 0., 0., weight)
            })
            .collect();
        let sizes = grains.iter().map(|g| g.size).filter(|size| *size > 0.);
        let size = sizes.clone().sum::<f32>() / sizes.count().max(1) as f32;
        let reach = (0.011 / size.max(1e-5)).round().clamp(1., 64.) as usize;
        for _ in 0..2 {
            blur(&mut field, image.width, reach);
        }
        for ((log, owner), near) in logs.iter_mut().zip(owners).zip(&field) {
            if ours(*owner) && near.w > 1e-4 {
                *log = near.x / near.w;
            }
        }
    }
    let mut sums = vec![[0_f64; 3]; dyes.len()];
    for ((log, owner), point) in logs.iter().zip(owners).zip(&atlas.points) {
        if let (Some(sum), Some(_)) = (sums.get_mut(usize::from(*owner)), point) {
            let log = f64::from(*log);
            *sum = [sum[0] + 1., sum[1] + log, sum[2] + log * log];
        }
    }
    let scales: Vec<(f32, f32)> = sums
        .iter()
        .map(|[n, sum, squares]| {
            let n = n.max(1.);
            let mean = sum / n;
            let spread = (squares / n - mean * mean).max(0.).sqrt();
            (mean as f32, (FOLDS / spread as f32).min(2.2))
        })
        .collect();
    for (log, owner) in logs.iter_mut().zip(owners) {
        if let Some((mean, gain)) = scales.get(usize::from(*owner)) {
            *log = (*log - mean) * gain;
        }
    }
    logs
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Um molde plano de 0,5 m, girado no mapa, com o corpo subindo ao longo dele.
    fn panel(turn: f32) -> Atlas {
        const SIDE: usize = 256;
        let up = Vec2::from_angle(turn);
        let points = (0..SIDE * SIDE).map(|i| {
            let at = Vec2::new((i % SIDE) as f32, (i / SIDE) as f32) - SIDE as f32 / 2.;
            let at = at * (0.5 / SIDE as f32);
            Some(Point {
                at: vec3(at.perp_dot(up), 1.2 + at.dot(up), -0.1),
                normal: Vec3::NEG_Z,
                joint: 0,
                island: 0,
            })
        });
        Atlas {
            width: SIDE,
            height: SIDE,
            points: points.collect(),
        }
    }

    #[test]
    fn the_thread_follows_the_body_however_the_panel_lies_on_the_map() {
        for turn in [0.3, 1.9, -2.2] {
            let atlas = panel(turn);
            let grain = grains(&atlas, &Anatomy::bare())[0];
            assert!(
                grain.along.distance(Vec2::from_angle(turn)) < 1e-3,
                "{turn}"
            );
            assert!((grain.size - 0.5 / 256.).abs() < 1e-5, "{}", grain.size);
        }
    }

    #[test]
    fn a_check_repeats_and_mixes_the_two_colors() {
        let (red, dark) = (vec3(0.3, 0.05, 0.04), Vec3::splat(0.02));
        let dye = Dye {
            area: Area::Piece(Piece::Upper, Vec3::ONE),
            color: red,
            weave: Weave::Check(dark),
        };
        let at = |x: f32, y: f32| woven(&dye, Vec2::new(x, y), Vec3::ZERO);
        let step = 0.074;
        // Meio da faixa de uma cor, da outra e do cruzamento.
        let (first, second, crossed) = (at(step / 2., step / 2.), at(0., 0.), at(0., step / 2.));
        assert!(first.distance(red) < 0.05, "{first}");
        assert!(second.distance(dark) < 0.02, "{second}");
        assert!(crossed.x < first.x && crossed.x > second.x, "{crossed}");
        assert!(at(step * 3.5, step * 2.5).distance(first) < 1e-4);
    }

    #[test]
    fn folds_have_the_same_contrast_on_black_and_on_white() {
        let atlas = panel(0.4);
        let image = |base: f32, swing: f32| Image {
            name: String::new(),
            width: atlas.width,
            height: atlas.height,
            pixels: (0..atlas.points.len())
                .map(|i| {
                    let wave = ((i % atlas.width) as f32 * 0.1).sin();
                    texel(Vec3::splat(base * (1. + swing * wave)), 255)
                })
                .collect(),
        };
        let dye = Dye {
            area: Area::Piece(Piece::Upper, Vec3::ONE),
            color: Vec3::ONE,
            weave: Weave::Plain,
        };
        let owners = vec![0; atlas.points.len()];
        let spread = |image: &Image| {
            let dyes = std::slice::from_ref(&dye);
            let logs = folds(&atlas, image, &owners, &[Grain::default()], dyes);
            let mean = logs.iter().sum::<f32>() / logs.len() as f32;
            assert!(mean.abs() < 1e-3, "{mean}");
            (logs.iter().map(|l| l * l).sum::<f32>() / logs.len() as f32).sqrt()
        };
        let (black, white) = (spread(&image(0.03, 0.4)), spread(&image(0.8, 0.12)));
        assert!((black - FOLDS).abs() < 0.02, "{black}");
        assert!((white - FOLDS).abs() < 0.02, "{white}");
    }
}
