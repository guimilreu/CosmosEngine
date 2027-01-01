//! Humano sintético dos testes: proporções médias, eixos tortos como os de um
//! arquivo real e passadas em que a ponta do pé fica exatamente parada no chão.

use crate::{Clip, LEFT_FOOT, Leg, Limb, NO_PARENT, RIGHT_FOOT, Skeleton, Transform};
use glam::{Quat, Vec3};
use std::f32::consts::{PI, TAU};

/// Altura do quadril e da articulação da ponta do pé em repouso.
const HIPS: f32 = 0.95;
const TOE: f32 = 0.03;

pub fn skeleton() -> Skeleton {
    skeleton_scaled(1.)
}

pub fn skeleton_scaled(size: f32) -> Skeleton {
    let mut names = Vec::new();
    let mut parents = Vec::new();
    let mut places: Vec<Vec3> = Vec::new();
    let mut add = |name: String, parent: u16, x: f32, y: f32, z: f32| {
        names.push(name);
        parents.push(parent);
        places.push(Vec3::new(x, y, z) * size);
        names.len() as u16 - 1
    };
    let hips = add("Hips".into(), NO_PARENT, 0., HIPS, 0.);
    let spine = add("Spine".into(), hips, 0., 1.05, 0.01);
    let chest = add("Spine1".into(), spine, 0., 1.22, 0.02);
    let neck = add("Neck".into(), chest, 0., 1.48, 0.01);
    add("Head".into(), neck, 0., 1.58, -0.01);
    // De frente para -Z, o lado esquerdo do corpo é -X.
    for (side, x) in [("Left", -1.), ("Right", 1.)] {
        let shoulder = add(format!("{side}Shoulder"), chest, 0.05 * x, 1.42, 0.01);
        let arm = add(format!("{side}Arm"), shoulder, 0.18 * x, 1.41, 0.02);
        let fore = add(format!("{side}ForeArm"), arm, 0.46 * x, 1.41, 0.025);
        let hand = add(format!("{side}Hand"), fore, 0.71 * x, 1.41, 0.015);
        for (finger, z) in [
            ("Thumb", -0.03),
            ("Index", -0.02),
            ("Middle", 0.),
            ("Ring", 0.02),
            ("Pinky", 0.035),
        ] {
            let mut parent = hand;
            for bone in 1..=3 {
                let reach = 0.71 + 0.06 + 0.03 * bone as f32;
                parent = add(
                    format!("{side}Hand{finger}{bone}"),
                    parent,
                    reach * x,
                    1.41,
                    0.015 + z,
                );
            }
        }
    }
    for (side, x) in [("Left", -1.), ("Right", 1.)] {
        let thigh = add(format!("{side}UpLeg"), hips, 0.09 * x, 0.91, 0.);
        let shin = add(format!("{side}Leg"), thigh, 0.095 * x, 0.5, -0.01);
        let foot = add(format!("{side}Foot"), shin, 0.1 * x, 0.09, 0.02);
        add(format!("{side}ToeBase"), foot, 0.1 * x, TOE, -0.11);
    }
    let turn =
        |joint: usize| Quat::from_rotation_y(0.7 * joint as f32) * Quat::from_rotation_x(0.4);
    let rest = (0..names.len())
        .map(|joint| {
            let world = Transform::new(turn(joint), places[joint]);
            match parents[joint] {
                NO_PARENT => world,
                parent => {
                    let parent = usize::from(parent);
                    Transform::new(turn(parent), places[parent]).inverse() * world
                }
            }
        })
        .collect();
    Skeleton::new(names, parents, rest).unwrap()
}

pub fn legs(skeleton: &Skeleton) -> [Leg; 2] {
    ["Left", "Right"].map(|side| {
        let joint = |part| skeleton.find(&format!("{side}{part}")).unwrap();
        Leg::new(skeleton, ["UpLeg", "Leg", "Foot", "ToeBase"].map(joint)).unwrap()
    })
}

pub fn arms(skeleton: &Skeleton) -> [Limb; 2] {
    ["Left", "Right"].map(|side| {
        let joint = |part| skeleton.find(&format!("{side}{part}")).unwrap();
        let chain = ["Arm", "ForeArm", "Hand"].map(joint);
        Limb::new(skeleton, chain, Vec3::new(0., -0.4, 1.)).unwrap()
    })
}

/// Parado, com o peito subindo e descendo.
pub fn idle(skeleton: &Skeleton) -> Clip {
    let frames = 61;
    let chest = skeleton.find("Spine1").unwrap();
    let mut poses = Vec::new();
    for frame in 0..frames {
        let breath = (TAU * frame as f32 / (frames - 1) as f32).sin();
        let mut pose = skeleton.rest().to_vec();
        pose[chest].rotation *= Quat::from_rotation_x(0.02 * breath);
        poses.extend(pose);
    }
    let both = LEFT_FOOT | RIGHT_FOOT;
    Clip::compress(
        skeleton,
        30.,
        true,
        &poses,
        vec![0.; frames],
        vec![both; frames],
    )
    .unwrap()
}

/// Passada em velocidade constante. `right` é a fração do ciclo em que o pé
/// direito toca o chão: fora de 0,5, o corpo manca.
pub fn walk(skeleton: &Skeleton, speed: f32, right: f32) -> Clip {
    stride(skeleton, speed, right, 0.58)
}

/// `stance` é a parte do ciclo que cada pé passa no chão. Abaixo da metade há
/// instantes sem nenhum pé apoiado, como em uma corrida.
pub fn stride(skeleton: &Skeleton, speed: f32, right: f32, stance: f32) -> Clip {
    // Pé apoiado por 0,62 m: mais que isso a perna reta não alcança.
    let duration = (0.62 / (speed * stance)).min(1.);
    let rate = 60.;
    let frames = (duration * rate).round() as usize + 1;
    let duration = (frames - 1) as f32 / rate;
    let legs = legs(skeleton);
    let mut rest = vec![Transform::IDENTITY; skeleton.len()];
    skeleton.to_model(skeleton.rest(), &mut rest);

    let (mut poses, mut contacts) = (Vec::new(), Vec::new());
    for frame in 0..frames {
        let cycle = frame as f32 / (frames - 1) as f32;
        let mut local = skeleton.rest().to_vec();
        // Quadril mais baixo que o repouso, para a perna alcançar o passo.
        local[0].translation.y -= 0.06 + 0.05 * speed / 3. + 0.015 * (2. * TAU * cycle).cos();
        let mut model = local.clone();
        skeleton.to_model(&local, &mut model);
        let mut down = 0;
        for (leg, (strike, bit)) in legs.iter().zip([(0., LEFT_FOOT), (right, RIGHT_FOOT)]) {
            let own = (cycle - strike).rem_euclid(1.);
            let sweep = speed * duration * stance;
            let (forward, height) = if own < stance {
                down |= bit;
                (0.5 * sweep - speed * duration * own, 0.)
            } else {
                let swing = (own - stance) / (1. - stance);
                let ease = 0.5 - 0.5 * (PI * swing).cos();
                (sweep * (ease - 0.5), 0.12 * (PI * swing).sin())
            };
            let foot = rest[usize::from(leg.limb.end)];
            let target = foot.translation + Vec3::new(0., height, -forward);
            leg.limb.reach(
                skeleton,
                &mut local,
                &mut model,
                target,
                Some(foot.rotation),
                None,
            );
        }
        poses.extend(local);
        contacts.push(down);
    }
    let travel = (0..frames)
        .map(|frame| speed * frame as f32 / rate)
        .collect();
    Clip::compress(skeleton, rate, true, &poses, travel, contacts).unwrap()
}
