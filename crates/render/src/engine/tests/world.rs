//! O corte do cenário na placa contra as mesmas contas na CPU, e a imagem
//! contra a cena inteira.

use super::super::{
    lod::FADE,
    testing::noise,
    world::{COVER, LAWN},
};
use super::*;

/// Quem está em cena, na ordem dos lugares, com o nível que a CPU calcula.
struct Placed {
    placement: Placement,
    level: lod::Level,
    seen: bool,
}

fn standing(model: usize, place: Affine3A) -> Placement {
    Placement {
        model,
        place,
        ..Default::default()
    }
}

fn turned(at: Vec3, turn: f32, scale: f32) -> Affine3A {
    Affine3A::from_scale_rotation_translation(Vec3::splat(scale), Quat::from_rotation_y(turn), at)
}

/// Caixa com alguma parte dentro da vista, plano a plano.
pub(super) fn inside(matrix: Mat4, [low, high]: [Vec3A; 2], place: Affine3A) -> bool {
    let corners: Vec<_> = (0..8)
        .map(|i| {
            let pick = |bit: i32, axis: usize| {
                let side = if i & bit == 0 { low } else { high };
                side[axis]
            };
            let corner = vec3(pick(1, 0), pick(2, 1), pick(4, 2));
            matrix * place.transform_point3(corner).extend(1.)
        })
        .collect();
    let beyond = |outside: fn(glam::Vec4) -> bool| corners.iter().all(|&p| outside(p));
    !(beyond(|p| p.x < -p.w)
        || beyond(|p| p.x > p.w)
        || beyond(|p| p.y < -p.w)
        || beyond(|p| p.y > p.w)
        || beyond(|p| p.z < 0.)
        || beyond(|p| p.z > p.w))
}

#[test]
fn the_gpu_chooses_what_the_cpu_would() {
    let mut studio = Studio::new();
    let models = [
        studio.load(&column(false, &[0., 0.01, 0.05])),
        // Carro estacionado: malha com juntas que ninguém mexe.
        studio.load(&column(true, &[0., 0.02])),
    ];
    let mut random = noise(11);
    let mut placed: Vec<Placed> = Vec::new();
    for sector in 0..4 {
        let corner = vec3((sector % 2) as f32 - 0.5, 0., (sector / 2) as f32 - 0.5) * 40.;
        let placements: Vec<_> = (0..150)
            .map(|i| {
                let at = corner + vec3(random(), random() * 0.05, random()) * 20.;
                // Um em cada cinco some de longe por ser pequeno demais.
                let scale = if i % 5 == 0 {
                    0.03
                } else {
                    1.25 + random() * 0.75
                };
                Placement {
                    maps: if i % 7 == 0 { 2 } else { 3 },
                    ..standing(models[i % 3 / 2], turned(at, random() * 3., scale))
                }
            })
            .collect();
        studio.engine.insert(&studio.queue, &placements).unwrap();
        placed.extend(placements.into_iter().map(|placement| Placed {
            placement,
            level: Default::default(),
            seen: false,
        }));
    }
    let sun = Mat4::orthographic_rh(-15., 15., -15., 15., 0.1, 80.)
        * Mat4::look_at_rh(vec3(20., 30., 10.), Vec3::ZERO, Vec3::Y);
    let dt = FADE * 0.21;
    // Profundidade vazia, atrás da qual nada se esconde.
    let blank = Film::new(&studio.device);
    let mut encoder = studio.device.create_command_encoder(&Default::default());
    studio.pass(&mut encoder, &blank, Stage::Outline, true, |_, _| {});
    studio.queue.submit([encoder.finish()]);
    let blank = blank.watch(&studio);
    let (mut total, mut wrong, mut fading, mut tiny) = (0, 0, 0, 0);
    let (mut hidden, mut coarser) = (0, 0);
    for frame in 0..40 {
        let angle = frame as f32 * 0.09;
        let eye = vec3(angle.sin() * 25., 1.7, angle.cos() * 25.);
        let (view, lens) = look(eye, vec3(angle * 3. - 8., 0.5, 0.));
        // O sol num quadro e, no outro, uma lanterna, de que um ponto cresce com a
        // distância.
        let torch = vec3(angle * 2., 1.5, 12.);
        let lit =
            Mat4::perspective_rh(1.4, 1., 0.1, 60.) * Mat4::look_to_rh(torch, Vec3::NEG_Z, Vec3::Y);
        let far = |center: Vec3, radius: f32| match frame % 2 {
            0 => 0.4,
            _ => 0.03 * (torch.z - center.z - radius).max(0.),
        };
        let sun = View {
            matrix: [sun, lit][frame % 2],
            shadow: true,
            texel: [0.4, 0.03][frame % 2],
            map: Some(2),
            ..Default::default()
        };
        let views = [view, sun];
        studio.engine.begin(&studio.queue, &views, lens, after(dt));
        let mut encoder = studio.device.create_command_encoder(&Default::default());
        studio.engine.prepare(&studio.queue, &mut encoder, None);
        // Pintar o mesmo quadro duas vezes não pode dobrar nem perder nada.
        let paints = 1 + frame % 2;
        for _ in 0..paints {
            studio.engine.occlude(&mut encoder, &blank, None);
        }
        studio.queue.submit([encoder.finish()]);

        let mut expected: [Vec<(u32, usize, i8)>; 4] = Default::default();
        for (object, thing) in (0..).zip(&mut placed) {
            let Placement {
                model, place, maps, ..
            } = thing.placement;
            let model = &studio.engine.models[model];
            let (center, radius, scale) = model.sphere(place, &[]);
            let pixels = lens.pixels_per_meter(center, radius);
            thing.level.update(&model.errors, pixels * scale, dt);
            let shown = thing.level.shown();
            let shown: Vec<_> = shown.map(|(level, fade)| (object, level, fade)).collect();
            let large = radius * 2. * pixels >= 1.;
            tiny += usize::from(!large);
            let whole = [model.low, model.high].map(Vec3A::from);
            let visible = large && inside(view.matrix, whole, place);
            let [early, late, main, shadow] = &mut expected;
            if visible {
                main.extend(&shown);
                if thing.seen {
                    early.extend(shown);
                } else {
                    late.extend(shown);
                }
            }
            let texel = far(center, radius);
            let casts = maps > 2 && radius * 2. >= texel;
            hidden += usize::from(large && !casts);
            if large && casts && inside(sun.matrix, whole, place) {
                let tall = (model.high.y - model.low.y) * scale;
                let soft = (texel * 0.7).max(tall * 0.0046);
                let fits = |level: &usize| model.errors[*level] * scale <= soft;
                let coarsest = (0..model.errors.len()).rev().find(fits).unwrap_or(0);
                let level = thing.level.current.max(coarsest);
                coarser += usize::from(level > thing.level.current);
                shadow.push((object, level, 127));
            }
            thing.seen = visible;
        }
        let lists = [List::Early, List::Late, List::Main, List::Shadow(1)];
        for (list, expected) in lists.into_iter().zip(&mut expected) {
            expected.sort_unstable();
            let listed = studio.list(list);
            total += expected.len();
            fading += expected.iter().filter(|e| e.2 != 127).count();
            // Outra placa pode arredondar diferente quem está bem na divisa.
            wrong += expected.iter().filter(|e| !listed.contains(e)).count();
            wrong += listed.iter().filter(|e| !expected.contains(e)).count();
        }
    }
    assert!(
        total > 10_000 && fading > 300 && tiny > 1000,
        "{total} {fading} {tiny}"
    );
    assert!(hidden > 1000 && coarser > 500, "{hidden} {coarser}");
    assert!(wrong * 1000 < total, "{wrong} de {total}");
}

#[test]
fn a_level_nobody_can_show_costs_no_draw() {
    let mut studio = Studio::new();
    let model = studio.load(&column(false, &[0., 0.01, 0.04, 0.2]));
    let row: Vec<_> = (0..5)
        .map(|i| standing(model, turned(vec3(i as f32 - 2., 0., -40.), 0., 1.)))
        .collect();
    studio.engine.insert(&studio.queue, &row).unwrap();
    let sun = View {
        matrix: Mat4::orthographic_rh(-60., 60., -60., 60., 0.1, 80.)
            * Mat4::look_at_rh(vec3(20., 30., 10.), Vec3::ZERO, Vec3::Y),
        shadow: true,
        texel: 0.1,
        map: Some(1),
        ..Default::default()
    };
    let film = Film::new(&studio.device);
    let mut drawn = Vec::new();
    // Longe, e de um quadro para o outro perto: na passagem os dois níveis se veem, e
    // `list` reclama de cópia em lote que ninguém desenha.
    for frame in 0..60 {
        let eye = vec3(0., 1., if frame < 10 { 0. } else { -34. });
        let (view, lens) = look(eye, vec3(0., 1., -40.));
        let views = [view, sun];
        let moment = after(FADE * 0.1);
        studio.engine.begin(&studio.queue, &views, lens, moment);
        studio.film(&film);
        for list in [List::Early, List::Late, List::Shadow(1)] {
            studio.list(list);
        }
        assert!(!studio.list(List::Main).is_empty());
        drawn.push([List::Main, List::Shadow(1)].map(|list| studio.drawn(list)));
    }
    assert_eq!(drawn[9], [[1, 8], [1, 8]]);
    assert_eq!(drawn[59][0], [1, 8]);
}

#[test]
fn a_copy_three_times_larger_and_farther_gets_the_same_detail() {
    let mut studio = Studio::new();
    let model = studio.load(&column(false, &[0., 0.01, 0.04]));
    let copies = [(1., 10., -2.), (3., 30., 0.), (1., 30., 6.)];
    let placements = copies
        .map(|(scale, far, side)| standing(model, turned(vec3(side, -scale, -far), 0., scale)));
    studio.engine.insert(&studio.queue, &placements).unwrap();
    let (view, lens) = look(Vec3::ZERO, Vec3::NEG_Z);
    studio
        .engine
        .begin(&studio.queue, &[view], lens, after(0.02));
    studio.film(&Film::new(&studio.device));
    let levels: Vec<_> = studio.list(List::Main).iter().map(|e| e.1).collect();
    assert_eq!(levels, [1, 1, 2]);
}

#[test]
fn a_lighter_level_spares_the_grass_that_hides_someone() {
    let mut studio = Studio::new();
    let model = studio.load(&column(false, &[0., 0.01, 0.04]));
    // Um muro, o mato alto e a relva, à mesma distância.
    let row = [(u8::MAX, -2.), (COVER, 0.), (LAWN, 2.)].map(|(maps, side)| Placement {
        maps,
        ..standing(model, turned(vec3(side, 0., -10.), 0., 1.))
    });
    studio.engine.insert(&studio.queue, &row).unwrap();
    let (view, full) = look(Vec3::Y, vec3(0., 1., -10.));
    let light = Lens {
        slack: 4.,
        lawn: 5.,
        ..full
    };
    let film = Film::new(&studio.device);
    let seen = [full, light].map(|lens| {
        for _ in 0..40 {
            let moment = after(FADE * 0.1);
            studio.engine.begin(&studio.queue, &[view], lens, moment);
            studio.film(&film);
        }
        let list = studio.list(List::Main);
        list.iter().map(|e| (e.0, e.1)).collect::<Vec<_>>()
    });
    assert_eq!(seen[0], [(0, 1), (1, 1), (2, 1)]);
    assert_eq!(seen[1], [(0, 2), (1, 1)]);
}

#[test]
fn what_is_hidden_is_not_drawn_and_comes_back_in_time() {
    let mut studio = Studio::new();
    let package = column(true, &[0.]);
    let model = studio.load(&package);
    // Um muro de colunas gordas na frente e fileiras de colunas atrás.
    let wall = (0..5).map(|i| {
        let at = vec3(i as f32 * 1.4 - 2.8, -1., (i % 2) as f32 * 0.1);
        turned(at, 0., 5.)
    });
    let rows = (0..60).map(|i| {
        let at = vec3((i % 10) as f32 * 0.7 - 3.2, 0., -4. - (i / 10) as f32);
        turned(at, i as f32, 0.6)
    });
    let places: Vec<_> = wall.chain(rows).collect();
    let world: Vec<_> = places.iter().map(|&p| posed(&package, p, &[])).collect();
    let mut placements: Vec<_> = places.iter().map(|&p| standing(model, p)).collect();
    for (i, placement) in placements.iter_mut().enumerate() {
        placement.tint = [i as u8, 255 - i as u8, 0, 255];
    }
    studio.engine.insert(&studio.queue, &placements).unwrap();

    let film = Film::new(&studio.device);

    // De frente o muro tapa tudo; do lado e por trás dele, não.
    let shots = [
        (vec3(0., 1.6, 9.), 3),
        (vec3(9., 2.5, -5.), 1),
        (vec3(0., 1.6, 9.), 3),
        (vec3(1., 10., -12.), 1),
    ];
    for (eye, frames) in shots {
        let (view, lens) = look(eye, vec3(0., 1., -3.));
        let expected = raster(view, &world);
        for _ in 0..frames {
            studio
                .engine
                .begin(&studio.queue, &[view], lens, after(0.02));
            let (color, depth) = studio.film(&film);
            // Já no primeiro quadro de um lugar novo não pode faltar nada.
            compare(&expected, |i, hit| match hit {
                Some((owner, z)) => color[i][0] == owner as u8 && (depth[i] - z).abs() < 1e-3,
                None => depth[i] == 0.,
            });
        }
        let main = studio.list(List::Main);
        let shown: std::collections::BTreeSet<_> =
            expected.iter().flatten().map(|hit| hit.0 as u32).collect();
        assert!(shown.iter().all(|o| main.iter().any(|m| m.0 == *o)));
        if frames > 1 {
            assert!(main.len() <= 8, "{} atrás do muro", main.len() - 5);
            // E quem está tapado também não custa o passo de profundidade.
            assert_eq!(studio.list(List::Early), main);
        } else {
            assert!(shown.len() > 20, "{} à vista", shown.len());
        }
    }
}

#[test]
fn sectors_come_and_go_without_ghosts() {
    let mut studio = Studio::new();
    let models = [
        studio.load(&column(false, &[0., 0.001])),
        studio.load(&column(false, &[0., 0.001, 0.002])),
    ];
    let sector = |model: usize, count: i32, z: f32| -> Vec<Placement> {
        let at = |i: i32| vec3((i % 10) as f32 - 5., 0., z - (i / 10) as f32);
        (0..count)
            .map(|i| standing(models[model], turned(at(i), 0., 1.)))
            .collect()
    };
    let (view, lens) = look(vec3(0., 3., 20.), Vec3::ZERO);
    let seen = |studio: &mut Studio| {
        studio
            .engine
            .begin(&studio.queue, &[view], lens, after(0.02));
        studio.film(&Film::new(&studio.device));
        studio.list(List::Main)
    };
    let queue = studio.queue.clone();
    let first = studio.engine.insert(&queue, &sector(0, 40, 0.)).unwrap();
    let second = studio.engine.insert(&queue, &sector(1, 20, 5.)).unwrap();
    assert_eq!(seen(&mut studio).len(), 60);
    studio.engine.remove(&queue, first);
    let left = seen(&mut studio);
    assert_eq!(left.len(), 20);
    assert!(left.iter().all(|entry| (40..60).contains(&entry.0)));
    // Quem ocupa o lugar vago chega já no nível certo, sem herdar passagem.
    studio.engine.insert(&queue, &sector(1, 30, 0.)).unwrap();
    let back = seen(&mut studio);
    assert_eq!(back.len(), 50);
    assert!(back.iter().all(|entry| entry.1 == 2 && entry.2 == 127));
    studio.engine.remove(&queue, second);
    assert_eq!(seen(&mut studio).len(), 30);

    // Setor que não cabe não estraga o que está em cena.
    let crowd = sector(0, 980, 0.);
    assert_eq!(studio.engine.insert(&queue, &crowd), Err(Full));
    assert_eq!(seen(&mut studio).len(), 30);
}

#[test]
fn the_reserve_counted_from_the_files_holds_them_and_no_more() {
    let (bones, wood) = (column(true, &[0., 0.02]), column(false, &[0., 0.01, 0.05]));
    let mut limits = Limits {
        geometry: Capacity {
            vertices: 0,
            skinned: 1000,
            indices: 0,
            influences: 0,
        },
        world: Crowding {
            models: 0,
            placements: 0,
            batches: 0,
            copies: 0,
        },
        movers: 1,
        joints: 64,
        dents: 0,
        views: 1,
        textures: u32::MAX,
    };
    limits.admit(&bones.catalog, &[]);
    limits.admit(&wood.catalog, &[7]);
    let mut studio = Studio::with(limits);
    studio.load(&bones);
    let model = studio.load(&wood);
    let [vertices, indices, _] = studio.engine.pool.spaces();
    assert_eq!((vertices.available(), indices.available()), (0, 0));
    let queue = studio.queue.clone();
    let row = vec![standing(model, Affine3A::IDENTITY); 7];
    studio.engine.insert(&queue, &row).unwrap();
    assert_eq!(studio.engine.insert(&queue, &row[..1]), Err(Full));
}

#[test]
fn the_wind_moves_the_top_and_never_the_foot() {
    let mut studio = Studio::new();
    let model = studio.load(&column(false, &[0.]));
    let sway = 0.3;
    let placements = [(-1., sway), (1., 0.)].map(|(x, sway)| Placement {
        sway,
        ..standing(model, turned(Vec3::X * x, 0., 1.))
    });
    studio.engine.insert(&studio.queue, &placements).unwrap();
    let (view, lens) = look(vec3(0., 1., 6.), Vec3::Y);
    // Meio da coluna, em metros, numa altura dela.
    let middle = |depth: &[f32], x: f32, height: f32| {
        let row = view.matrix.project_point3(vec3(x, height, 0.15));
        let row = ((1. - row.y) * 0.5 * SIZE as f32) as u32;
        let side = |i: &u32| (*i < SIZE / 2) == (x < 0.);
        let covered = (0..SIZE).filter(|i| side(i) && depth[(row * SIZE + i) as usize] > 0.);
        let pixels: Vec<f32> = covered.map(|i| i as f32 + 0.5).collect();
        let center = pixels.iter().sum::<f32>() / pixels.len() as f32;
        let scale = view.matrix.project_point3(vec3(1., height, 0.15)).x * 0.5 * SIZE as f32;
        (center - SIZE as f32 * 0.5) / scale - x
    };
    let (mut foot, mut top, mut rigid) = (0_f32, 0_f32, 0_f32);
    for frame in 0..60 {
        let now = frame as f32 * 0.7;
        let moment = Moment { now, before: now };
        studio.engine.begin(&studio.queue, &[view], lens, moment);
        let (_, depth) = studio.film(&Film::new(&studio.device));
        foot = foot.max(middle(&depth, -1., 0.1).abs());
        top = top.max(middle(&depth, -1., 1.95).abs());
        rigid = rigid.max(middle(&depth, 1., 1.95).abs());
    }
    // Um pixel são dois centímetros.
    assert!(foot < 0.03 && rigid < 0.03, "{foot} {rigid}");
    assert!((sway * 0.6..=sway).contains(&top), "{top}");
}
