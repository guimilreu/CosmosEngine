//! Uma captura sintética de estúdio tem de virar um clipe que anda.

#[allow(dead_code)]
#[path = "../../animation/src/human.rs"]
mod human;

use cosmos_animation::*;
use cosmos_assets::convert::{
    Capture,
    motion::{Cut, Kind, convert},
};
use glam::{Quat, Vec3};

const SPEED: f32 = 1.4;

/// Quatro segundos andando na diagonal, a 120 amostras, com o chão 7 cm abaixo
/// de zero e o corpo entrando parado em posição de referência.
/// Em esteira, o corpo não sai do lugar.
fn capture(skeleton: &Skeleton, clip: &Clip, treadmill: bool) -> Capture {
    let speed = clip.stride() / clip.duration();
    let studio = Transform::new(Quat::from_rotation_y(0.7), Vec3::new(2., -0.07, -3.));
    let mut poses = Vec::new();
    for frame in 0..480 {
        let seconds = frame as f32 / 120.;
        let mut pose = vec![Transform::IDENTITY; skeleton.len()];
        clip.sample(skeleton, seconds, &mut pose);
        if !treadmill {
            pose[0].translation.z -= speed * seconds;
        }
        pose[0] = studio * pose[0];
        poses.extend(pose);
    }
    Capture {
        name: "teste".into(),
        skeleton: skeleton.clone(),
        reference: skeleton.rest().to_vec(),
        rate: 120.,
        poses,
    }
}

/// Maior caminho da ponta de um pé no mundo durante um apoio, no clipe pronto.
fn skid(clip: &Clip, body: &Skeleton) -> f32 {
    let mut worst = 0_f32;
    let mut pose = vec![Transform::IDENTITY; body.len()];
    for (name, bit) in [("LeftToeBase", LEFT_FOOT), ("RightToeBase", RIGHT_FOOT)] {
        let toe = body.find(name).unwrap();
        let mut held: Option<Vec3> = None;
        for i in 0..clip.data().frames as usize {
            let seconds = i as f32 / clip.data().rate;
            if clip.data().contacts[i] & bit == 0 {
                held = None;
                continue;
            }
            clip.sample(body, seconds, &mut pose);
            let mut model = pose.clone();
            body.to_model(&pose, &mut model);
            let at = model[toe].translation.with_y(0.) - Vec3::Z * clip.data().travel[i];
            worst = worst.max(at.distance(*held.get_or_insert(at)));
        }
    }
    worst
}

#[test]
fn a_studio_take_becomes_a_closed_cycle() {
    closed_cycle(false);
}

#[test]
fn a_treadmill_take_becomes_the_same_cycle() {
    closed_cycle(true);
}

fn closed_cycle(treadmill: bool) {
    let source = human::skeleton();
    let body = human::skeleton_scaled(1.1);
    let cut = Cut {
        kind: Kind::Cycle,
        seconds: 0.3..3.7,
        rate: 60.,
    };
    let walk = human::walk(&source, SPEED, 0.5);
    let (clip, quality) = convert(&capture(&source, &walk, treadmill), &body, &cut).unwrap();
    // Corpo 10% maior dá passos 10% maiores no mesmo tempo.
    let cycles = clip.duration() / walk.duration();
    assert!((cycles - 1.).abs() < 0.03, "{cycles}");
    assert!((quality.speed - SPEED * 1.1).abs() < 0.03, "{quality:?}");
    assert!(quality.seam < 0.03 && quality.slide < 1e-3, "{quality:?}");
    assert!(skid(&clip, &body) < 5e-3, "{}", skid(&clip, &body));
    assert!((clip.stride() - quality.speed * clip.duration()).abs() < 1e-3);
    let [left, right] = clip.strikes().unwrap();
    let half = (right - left).rem_euclid(1.);
    assert!((half - 0.5).abs() < 0.08, "{left} {right}");
    Gait::new(std::slice::from_ref(&clip), 0, &[0]).unwrap();

    let mut pose = vec![Transform::IDENTITY; body.len()];
    let mut model = pose.clone();
    let mut lowest = f32::MAX;
    let toe = body.find("LeftToeBase").unwrap();
    for i in 0..60 {
        clip.sample(&body, clip.duration() * i as f32 / 60., &mut pose);
        body.to_model(&pose, &mut model);
        assert!(model[0].translation.x.abs() < 0.03);
        assert!(model[0].translation.z.abs() < 0.05);
        lowest = lowest.min(model[toe].translation.y);
    }
    assert!((lowest - 0.033).abs() < 0.01, "{lowest}");
}

/// No ar, nenhum pé diz a que velocidade o corpo vai.
#[test]
fn a_run_in_place_recovers_its_speed() {
    let body = human::skeleton();
    let run = human::stride(&body, 3.5, 0.5, 0.35);
    let cut = Cut {
        kind: Kind::Cycle,
        seconds: 0. ..3.9,
        rate: 60.,
    };
    let (clip, quality) = convert(&capture(&body, &run, true), &body, &cut).unwrap();
    assert!((quality.speed - 3.5).abs() < 0.12, "{quality:?}");
    let cycles = clip.duration() / run.duration();
    assert!((cycles - 1.).abs() < 0.05, "{cycles}");
}

/// Quem se arrasta mal mexe as pernas, e o tronco que tomba aos poucos faz meio
/// passo se parecer mais com o começo do que o ciclo inteiro.
#[test]
fn a_slow_shuffle_still_gives_both_steps() {
    let body = human::skeleton();
    let shuffle = human::walk(&body, 0.3, 0.45);
    let mut take = capture(&body, &shuffle, false);
    let spine = body.find("Spine").unwrap();
    let frames = take.poses.len() / body.len();
    for (i, pose) in take.poses.chunks_exact_mut(body.len()).enumerate() {
        pose[spine].rotation *= Quat::from_rotation_x(0.8 * i as f32 / frames as f32);
    }
    let cut = Cut {
        kind: Kind::Cycle,
        seconds: 0. ..3.9,
        rate: 30.,
    };
    let (clip, quality) = convert(&take, &body, &cut).unwrap();
    let cycles = clip.duration() / shuffle.duration();
    assert!((cycles - 1.).abs() < 0.1, "{cycles} {quality:?}");
    assert!(clip.strikes().is_some());
    // Emendar o tronco que tombou não pode arrastar os pés.
    assert!(quality.seam > 0.05, "{quality:?}");
    assert!(skid(&clip, &body) < 5e-3, "{}", skid(&clip, &body));
}

/// Biblioteca que já entrega um passo fechado, de ponta a ponta.
#[test]
fn a_take_that_is_already_a_cycle_is_used_whole() {
    let body = human::skeleton();
    let walk = human::walk(&body, SPEED, 0.5);
    let mut take = capture(&body, &walk, true);
    let frames = (walk.duration() * take.rate).round() as usize + 1;
    take.poses.truncate(frames * body.len());
    let cut = Cut {
        kind: Kind::Cycle,
        seconds: 0. ..60.,
        rate: 30.,
    };
    let (clip, quality) = convert(&take, &body, &cut).unwrap();
    assert!(
        (clip.duration() - walk.duration()).abs() < 0.02,
        "{quality:?}"
    );
    assert!(quality.seam < 0.01, "{quality:?}");
}

/// Arquivo que guarda como repouso o meio de um passo.
#[test]
fn a_take_without_a_standing_pose_borrows_the_body() {
    let body = human::skeleton();
    let walk = human::walk(&body, SPEED, 0.5);
    let good = capture(&body, &walk, false);
    let mut bad = good.clone();
    let stride = good.poses[30 * body.len()..][..body.len()].to_vec();
    bad.skeleton = Skeleton::new(
        body.names().to_vec(),
        body.parents().to_vec(),
        stride.clone(),
    )
    .unwrap();
    bad.reference = stride;
    // Sem procurar ciclo: em passadas iguais o começo escolhido é sorte.
    let cut = Cut {
        kind: Kind::Walk,
        seconds: 0. ..1.5,
        rate: 30.,
    };
    let [good, bad] = [good, bad].map(|take| convert(&take, &body, &cut).unwrap().0);
    let (mut a, mut b) = (body.rest().to_vec(), body.rest().to_vec());
    good.sample(&body, 0.3, &mut a);
    bad.sample(&body, 0.3, &mut b);
    for (name, (a, b)) in body.names().iter().zip(a.iter().zip(&b)) {
        assert!(a.rotation.angle_between(b.rotation) < 0.03, "{name}");
    }
}

/// Quem anda de lado encara outro rumo, e a postura parada tem de emendar com o
/// passo de onde saiu, e não virar para onde o quadril aponta.
#[test]
fn a_pose_holds_still_and_keeps_the_heading_of_the_path() {
    let body = human::skeleton();
    let walk = human::walk(&body, SPEED, 0.5);
    let mut take = capture(&body, &walk, false);
    for pose in take.poses.chunks_exact_mut(body.len()) {
        pose[0].rotation *= Quat::from_rotation_y(0.6);
    }
    let cut = |kind| Cut {
        kind,
        seconds: 1. ..2.,
        rate: 30.,
    };
    let (clip, quality) = convert(&take, &body, &cut(Kind::Pose)).unwrap();
    assert_eq!((clip.stride(), quality.seam), (0., 0.), "{quality:?}");
    let sample = |seconds: f32| {
        let mut pose = vec![Transform::IDENTITY; body.len()];
        clip.sample(&body, seconds, &mut pose);
        pose
    };
    let first = sample(0.);
    for seconds in [0.01, 0.02, 5.] {
        for (a, b) in first.iter().zip(sample(seconds)) {
            assert!(a.rotation.angle_between(b.rotation) < 1e-3);
            assert!(a.translation.distance(b.translation) < 1e-4);
        }
    }
    let ahead = first[0].rotation * Vec3::NEG_Z;
    let turned = (-ahead.x).atan2(-ahead.z);
    assert!((turned - 0.6).abs() < 0.12, "{turned}");
}

#[test]
fn standing_still_repeats_without_a_seam() {
    let body = human::skeleton();
    let clip = human::idle(&body);
    let studio = Transform::new(Quat::from_rotation_y(-2.), Vec3::new(5., 0.03, 1.));
    let mut poses = Vec::new();
    for frame in 0..300 {
        let mut pose = vec![Transform::IDENTITY; body.len()];
        clip.sample(&body, frame as f32 / 60., &mut pose);
        pose[0] = studio * pose[0];
        poses.extend(pose);
    }
    let take = Capture {
        name: "parado".into(),
        reference: body.rest().to_vec(),
        skeleton: body.clone(),
        rate: 60.,
        poses,
    };
    let cut = Cut {
        kind: Kind::Loop,
        seconds: 0.3..4.8,
        rate: 30.,
    };
    let (clip, quality) = convert(&take, &body, &cut).unwrap();
    assert!(clip.data().cyclic && clip.stride() == 0., "{quality:?}");
    assert!(clip.duration() > 3., "{quality:?}");
    assert!(quality.seam < 0.01, "{quality:?}");
    assert!((0..20).all(|i| clip.contacts(i as f32 * 0.15) == LEFT_FOOT | RIGHT_FOOT));
    // De frente para -Z e sobre a origem, onde quer que tenha sido gravado.
    let mut pose = vec![Transform::IDENTITY; body.len()];
    clip.sample(&body, 1., &mut pose);
    let turn = pose[0].rotation * body.rest()[0].rotation.conjugate();
    assert!((turn * Vec3::NEG_Z).distance(Vec3::NEG_Z) < 0.1, "{turn}");
    assert!(pose[0].translation.x.hypot(pose[0].translation.z) < 0.05);
}

#[test]
fn a_single_walk_carries_its_distance() {
    let body = human::skeleton();
    let cut = Cut {
        kind: Kind::Walk,
        seconds: 1. ..3.,
        rate: 30.,
    };
    let walk = human::walk(&body, SPEED, 0.5);
    let (clip, _) = convert(&capture(&body, &walk, false), &body, &cut).unwrap();
    assert!(!clip.data().cyclic);
    assert!(
        (clip.stride() - 2. * SPEED).abs() < 0.05,
        "{}",
        clip.stride()
    );
    let middle = clip.time_at(SPEED);
    assert!((middle - 1.).abs() < 0.05, "{middle}");
}

#[test]
fn an_impossible_cut_is_an_error() {
    let body = human::skeleton();
    let take = capture(&body, &human::walk(&body, SPEED, 0.5), false);
    for (kind, seconds) in [
        (Kind::Stay, 9. ..12.),
        (Kind::Stay, 2. ..1.),
        (Kind::Cycle, 0. ..0.3),
        (Kind::Stay, f32::NAN..2.),
    ] {
        let cut = Cut {
            kind,
            seconds,
            rate: 30.,
        };
        assert!(convert(&take, &body, &cut).is_err());
    }
}
