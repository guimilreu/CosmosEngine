use crate::{Skeleton, Transform};
use glam::{Mat3, Quat, Vec3};

/// Membro de dois ossos: coxa, canela e pé, ou braço, antebraço e mão.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Limb {
    pub upper: u16,
    pub lower: u16,
    pub end: u16,
    /// Para onde o joelho ou o cotovelo dobra quando o membro está esticado e
    /// a própria pose não diz, no espaço do pai de `upper`.
    pub bend: Vec3,
}

impl Limb {
    /// `bend` chega no espaço do modelo, com o esqueleto em repouso. `None` se
    /// as juntas não são pai, filho e neto.
    pub fn new(skeleton: &Skeleton, joints: [usize; 3], bend: Vec3) -> Option<Self> {
        let [upper, lower, end] = joints;
        if end >= skeleton.len()
            || skeleton.parent(end) != Some(lower)
            || skeleton.parent(lower) != Some(upper)
        {
            return None;
        }
        let mut model = vec![Transform::IDENTITY; skeleton.len()];
        skeleton.to_model(skeleton.rest(), &mut model);
        let parent = skeleton
            .parent(upper)
            .map_or(Quat::IDENTITY, |joint| model[joint].rotation);
        Some(Self {
            upper: upper as u16,
            lower: lower as u16,
            end: end as u16,
            bend: parent.conjugate() * bend.normalize_or(Vec3::NEG_Z),
        })
    }

    /// Leva a ponta até `target`, no espaço do modelo, sem mudar o lado para
    /// onde a articulação do meio aponta. A ponta mantém a orientação, ou
    /// assume `rotation`. Atualiza `model` só nas três juntas do membro: quem
    /// chama refaz as que pendem dele. `outward` é o lado de fora do corpo e, de 0
    /// a 1, quanto ele vale: um cotovelo não aponta para dentro do peito.
    #[allow(clippy::too_many_arguments)]
    pub fn reach(
        &self,
        skeleton: &Skeleton,
        local: &mut [Transform],
        model: &mut [Transform],
        target: Vec3,
        rotation: Option<Quat>,
        outward: Option<(Vec3, f32)>,
    ) {
        let [upper, lower, end] = [self.upper, self.lower, self.end].map(usize::from);
        let parent = skeleton
            .parent(upper)
            .map_or(Transform::IDENTITY, |joint| model[joint]);
        let (a, b, c) = (
            model[upper].translation,
            model[lower].translation,
            model[end].translation,
        );
        let (thigh, shin) = (a.distance(b), b.distance(c));
        let wanted = target - a;
        if thigh < 1e-4 || shin < 1e-4 || wanted.length() < 1e-4 {
            return;
        }
        let hold = rotation.unwrap_or(model[end].rotation);
        let reach = soft_reach(wanted.length(), self.comfort(model), thigh, shin);

        let cos = (thigh * thigh + reach * reach - shin * shin) / (2. * thigh * reach);
        let cos = cos.clamp(-1., 1.);
        let sin = (1. - cos * cos).sqrt();
        let from = (c - a).normalize_or(b - a);
        let to = wanted.normalize();
        let off = (b - a) - from * (b - a).dot(from);
        // Perto do esticado a pose não diz o lado: entra o do cadastro. O joelho só
        // dobra para a frente, e por isso nele a pose vale o quanto já dobrava.
        let enough = if outward.is_some() { 0.05 } else { sin };
        let certain = (off.length() / (enough * thigh).max(1e-6)).min(1.);
        let hint = parent.rotation * self.bend;
        let hint = (hint - from * hint.dot(from)).normalize_or(from.any_orthonormal_vector());
        let side = (off.normalize_or_zero() * certain + hint * (1. - certain)).normalize_or(hint);
        let swing = Quat::from_rotation_arc(from, to);
        let new_side = swing * side;
        let new_side = outward.map_or(new_side, |(out, share)| opened(new_side, to, out, share));

        let knee = a + (to * cos + new_side * sin) * thigh;
        let tip = a + to * reach;

        let normal = from.cross(side);
        let new_normal = to.cross(new_side);
        let turn = |old: Vec3, new: Vec3| frame(new, new_normal) * frame(old, normal).conjugate();
        let place = |local: &mut Transform, model: &mut Transform, parent: Transform, world| {
            let own: Quat = parent.rotation.conjugate() * world;
            local.rotation = own.normalize();
            *model = parent * *local;
        };
        let upper_turn = turn(b - a, knee - a) * model[upper].rotation;
        let lower_turn = turn(c - b, tip - knee) * model[lower].rotation;
        place(&mut local[upper], &mut model[upper], parent, upper_turn);
        let parent = model[upper];
        place(&mut local[lower], &mut model[lower], parent, lower_turn);
        let parent = model[lower];
        place(&mut local[end], &mut model[end], parent, hold);
    }

    /// Distância até onde a ponta vai exatamente aonde se pede: 99% do
    /// comprimento, ou o quanto a própria pose já estica o membro.
    pub(crate) fn comfort(&self, model: &[Transform]) -> f32 {
        let [a, b, c] =
            [self.upper, self.lower, self.end].map(|joint| model[usize::from(joint)].translation);
        let full = a.distance(b) + b.distance(c);
        a.distance(c).clamp(0.99 * full, full)
    }
}

/// Vira `side` em torno de `axis`, a parcela `share` do que falta para ele não
/// passar para o lado contrário a `out`.
fn opened(side: Vec3, axis: Vec3, out: Vec3, share: f32) -> Vec3 {
    // Mão que cruza o corpo por baixo levaria o cotovelo para dentro da barriga.
    // Por cima, a caminho da boca, ele pende na frente do peito.
    let low = ((0.3 - axis.y) / 0.5).clamp(0., 1.);
    let widest = 1.22 - 0.72 * low * (-axis.dot(out) / 0.7).clamp(0., 1.);
    let flat = out - axis * out.dot(axis);
    let Some(flat) = flat.try_normalize() else {
        return side;
    };
    let across = axis.cross(flat);
    let angle = side.dot(across).atan2(side.dot(flat));
    // Membro que aponta para o lado não tem dentro nem fora.
    let known = ((1. - out.dot(axis).abs()) / 0.12).min(1.);
    let turn = (angle.clamp(-widest, widest) - angle) * share * known;
    Quat::from_axis_angle(axis, turn) * side
}

/// Distância que o membro de fato alcança. Depois da confortável ele desacelera
/// em vez de travar: sem isso o joelho estala ao esticar.
fn soft_reach(wanted: f32, comfort: f32, thigh: f32, shin: f32) -> f32 {
    let ease = thigh + shin - comfort;
    let reach = if wanted > comfort {
        comfort + ease * (1. - ((comfort - wanted) / ease.max(1e-6)).exp())
    } else {
        wanted
    };
    reach.max((thigh - shin).abs() + 1e-4)
}

/// Base com o primeiro eixo em `along` e o segundo o mais perto de `normal`.
pub(crate) fn frame(along: Vec3, normal: Vec3) -> Quat {
    let x = along.normalize();
    let y = (normal - x * normal.dot(x)).normalize_or(x.any_orthonormal_vector());
    Quat::from_mat3(&Mat3::from_cols(x, y, x.cross(y)))
}

/// Coluna que leva a cabeça a encarar um ponto, com a parcela do giro que cabe
/// a cada junta. As parcelas somam 1 e a última junta é a cabeça.
#[derive(Clone, Debug, PartialEq)]
pub struct Gaze {
    pub chain: Vec<(u16, f32)>,
    /// Para onde o rosto aponta, no espaço da cabeça.
    pub forward: Vec3,
}

/// Até onde o pescoço e a coluna acompanham o olhar, em radianos.
const GAZE_YAW: f32 = 1.3;
const GAZE_PITCH: f32 = 0.9;

impl Gaze {
    /// As juntas vão da mais baixa para a cabeça, cada uma com a sua parcela.
    /// `None` se a sequência está vazia, fora de ordem ou fora do esqueleto.
    pub fn new(skeleton: &Skeleton, chain: Vec<(u16, f32)>) -> Option<Self> {
        let head = usize::from(chain.last()?.0);
        if head >= skeleton.len() || chain.windows(2).any(|w| w[0].0 >= w[1].0) {
            return None;
        }
        let mut model = vec![Transform::IDENTITY; skeleton.len()];
        skeleton.to_model(skeleton.rest(), &mut model);
        Some(Self {
            chain,
            forward: model[head].rotation.conjugate() * Vec3::NEG_Z,
        })
    }

    /// Guinada e inclinação que faltam para a cabeça encarar `direction`, no
    /// espaço do modelo, já dentro do que o corpo permite.
    pub fn error(&self, model: &[Transform], direction: Vec3) -> [f32; 2] {
        let head = self.chain.last().map_or(0, |link| usize::from(link.0));
        let (yaw, pitch) = angles(model[head].rotation * self.forward);
        let (to_yaw, to_pitch) = angles(direction);
        [
            to_yaw.clamp(-GAZE_YAW, GAZE_YAW) - yaw,
            to_pitch.clamp(-GAZE_PITCH, GAZE_PITCH) - pitch,
        ]
    }

    /// Gira a coluna. Quem chama refaz `model` a partir da primeira junta.
    pub fn turn(
        &self,
        skeleton: &Skeleton,
        local: &mut [Transform],
        model: &mut [Transform],
        [yaw, pitch]: [f32; 2],
    ) {
        let Some(&(head, _)) = self.chain.last() else {
            return;
        };
        let (facing, _) = angles(model[usize::from(head)].rotation * self.forward);
        let mut done = 0.;
        let mut previous = usize::from(self.chain[0].0);
        for &(joint, share) in &self.chain {
            let joint = usize::from(joint);
            // Juntas entre um elo e outro acompanham o elo de baixo.
            for between in previous + 1..joint {
                if let Some(parent) = skeleton.parent(between) {
                    model[between] = model[parent] * local[between];
                }
            }
            let parent = skeleton
                .parent(joint)
                .map_or(Transform::IDENTITY, |parent| model[parent]);
            // O giro já feito pelos elos de baixo chega pela hierarquia.
            let turn = |part: f32| {
                Quat::from_rotation_y(facing + yaw * part)
                    * Quat::from_rotation_x(pitch * part)
                    * Quat::from_rotation_y(-facing)
            };
            let carried = parent.rotation * local[joint].rotation;
            let world = turn(done + share) * turn(done).conjugate() * carried;
            local[joint].rotation = (parent.rotation.conjugate() * world).normalize();
            model[joint] = parent * local[joint];
            done += share;
            previous = joint;
        }
    }
}

/// Guinada (positiva para a esquerda) e inclinação de uma direção, com zero
/// apontando para a frente do modelo.
fn angles(direction: Vec3) -> (f32, f32) {
    let flat = direction.x.hypot(direction.z);
    let yaw = if flat < 1e-6 {
        0.
    } else {
        (-direction.x).atan2(-direction.z)
    };
    (yaw, direction.y.atan2(flat))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::skeleton::NO_PARENT;
    use std::f32::consts::FRAC_PI_2;

    /// Perna de 0,4 + 0,4 m pendurada de um quadril virado 30° para o lado.
    fn leg() -> (Skeleton, Limb) {
        let bone = |v| Transform::new(Quat::IDENTITY, v);
        let hips = Transform::new(Quat::from_rotation_y(0.5), Vec3::new(0., 0.9, 0.));
        let skeleton = Skeleton::new(
            ["quadril", "coxa", "canela", "pé", "dedos"]
                .map(String::from)
                .to_vec(),
            vec![NO_PARENT, 0, 1, 2, 3],
            vec![
                hips,
                bone(Vec3::X * 0.1),
                bone(Vec3::NEG_Y * 0.4),
                bone(Vec3::NEG_Y * 0.4),
                bone(Vec3::NEG_Z * 0.1),
            ],
        )
        .unwrap();
        let limb = Limb::new(&skeleton, [1, 2, 3], Vec3::NEG_Z).unwrap();
        assert_eq!(Limb::new(&skeleton, [1, 2, 4], Vec3::NEG_Z), None);
        (skeleton, limb)
    }

    fn solve(bent: f32, target: Vec3) -> (Skeleton, Vec<Transform>, Vec<Transform>) {
        let (skeleton, limb) = leg();
        let mut local = skeleton.rest().to_vec();
        local[1].rotation = Quat::from_rotation_x(bent);
        local[2].rotation = Quat::from_rotation_x(-2. * bent);
        let mut model = local.clone();
        skeleton.to_model(&local, &mut model);
        limb.reach(&skeleton, &mut local, &mut model, target, None, None);
        skeleton.to_model(&local, &mut model);
        (skeleton, local, model)
    }

    #[test]
    fn the_foot_arrives_and_the_bones_keep_their_length() {
        for bent in [0., 0.3, 0.9] {
            for target in [
                Vec3::new(0.1, 0.2, -0.3),
                Vec3::new(0.3, 0.4, 0.2),
                Vec3::new(0., 0.15, 0.),
            ] {
                let (_, _, model) = solve(bent, target);
                let foot = model[3].translation;
                assert!(foot.distance(target) < 1e-4, "{bent} {target}: {foot}");
                let thigh = model[1].translation.distance(model[2].translation);
                let shin = model[2].translation.distance(foot);
                assert!((thigh - 0.4).abs() < 1e-5 && (shin - 0.4).abs() < 1e-5);
            }
        }
    }

    #[test]
    fn a_straight_knee_bends_forward() {
        let (_, _, model) = solve(0., Vec3::new(0.09, 0.3, -0.05));
        let (hip, knee, foot) = (
            model[1].translation,
            model[2].translation,
            model[3].translation,
        );
        let line = hip.lerp(foot, 0.5);
        // O repouso está virado 0,5 rad, e o cadastro foi feito com ele assim.
        assert!((knee - line).dot(Vec3::NEG_Z) > 0.05, "{knee} {line}");
    }

    #[test]
    fn reaching_the_current_place_changes_nothing() {
        let (skeleton, limb) = leg();
        // Dobrado, quase esticado e esticado: quem está de pé não pode ganhar
        // joelho dobrado só por ter o pé corrigido.
        for bent in [1.1, 0.1, 0.] {
            let mut local = skeleton.rest().to_vec();
            local[1].rotation = Quat::from_euler(glam::EulerRot::XYZ, 0.7, 0.2, -0.1);
            local[2].rotation = Quat::from_rotation_x(-bent);
            local[3].rotation = Quat::from_rotation_x(0.3);
            let mut model = local.clone();
            skeleton.to_model(&local, &mut model);
            let before = local.clone();
            let here = model[3].translation;
            limb.reach(&skeleton, &mut local, &mut model, here, None, None);
            for (a, b) in local.iter().zip(&before) {
                let turned = a.rotation.angle_between(b.rotation);
                assert!(turned < 4e-3, "{bent}: {turned}");
            }
        }
    }

    #[test]
    fn the_foot_keeps_its_orientation_and_far_targets_only_stretch() {
        let (skeleton, limb) = leg();
        let mut local = skeleton.rest().to_vec();
        let mut model = local.clone();
        skeleton.to_model(&local, &mut model);
        let flat = model[3].rotation;
        limb.reach(
            &skeleton,
            &mut local,
            &mut model,
            Vec3::new(0.1, 0.9, -5.),
            None,
            None,
        );
        assert!(model[3].rotation.angle_between(flat) < 1e-3);
        let reach = model[1].translation.distance(model[3].translation);
        assert!((reach - 0.8).abs() < 1e-4, "{reach}");
        assert!(local.iter().all(|t| t.is_valid()));
        // Alvo em cima do quadril não tem direção: a pose fica como está.
        let before = local.clone();
        let hip = model[1].translation;
        limb.reach(&skeleton, &mut local, &mut model, hip, None, None);
        assert_eq!(local, before);
    }

    #[test]
    fn a_locked_knee_still_folds_forward() {
        // Perna travada um pouco para trás, como em quem para de pé.
        let (skeleton, limb) = leg();
        let mut local = skeleton.rest().to_vec();
        local[1].rotation = Quat::from_rotation_x(-0.12);
        local[2].rotation = Quat::from_rotation_x(0.24);
        let mut model = local.clone();
        skeleton.to_model(&local, &mut model);
        let foot = model[3].translation + Vec3::Y * 0.3;
        limb.reach(&skeleton, &mut local, &mut model, foot, None, None);
        let middle = model[1].translation.lerp(model[3].translation, 0.5);
        assert!(
            model[2].translation.z < middle.z - 0.2,
            "{}",
            model[2].translation
        );
    }

    #[test]
    fn an_elbow_turns_out_of_the_chest_and_no_further() {
        // Mão direita à boca: o caminho curto leva o cotovelo para dentro do peito.
        let axis = Vec3::new(-0.54, 0.42, -0.73).normalize();
        let inside = Vec3::new(-0.68, -0.725, 0.09);
        let inside = (inside - axis * inside.dot(axis)).normalize();
        let side = opened(inside, axis, Vec3::X, 1.);
        assert!(side.x > 0.2 && side.y < -0.5, "{side}");
        assert!((side.length() - 1.).abs() < 1e-5 && side.dot(axis).abs() < 1e-5);
        assert!(opened(inside, axis, Vec3::X, 0.).distance(inside) < 1e-6);
        // No curativo a mão cruza por baixo, e o cotovelo abre bem mais.
        let axis = Vec3::new(-0.54, -0.42, -0.73).normalize();
        let inside = (Vec3::NEG_Y - axis * Vec3::NEG_Y.dot(axis)).normalize();
        let flat = (Vec3::X - axis * axis.x).normalize();
        let side = opened(inside, axis, Vec3::X, 1.);
        assert!(side.angle_between(flat) < 0.7, "{side}");
        // Quem já aponta para fora fica como está, e o braço aberto também.
        assert!(opened(side, axis, Vec3::X, 1.).distance(side) < 1e-5);
        let open = opened(Vec3::NEG_Y, Vec3::X, Vec3::X, 1.);
        assert!(open.distance(Vec3::NEG_Y) < 1e-6);
    }

    fn neck() -> (Skeleton, Gaze) {
        let bone = |y: f32, tilt: f32| Transform::new(Quat::from_rotation_z(tilt), Vec3::Y * y);
        let skeleton = Skeleton::new(
            ["peito", "pescoço", "vértebra", "cabeça"]
                .map(String::from)
                .to_vec(),
            vec![NO_PARENT, 0, 1, 2],
            // Eixos locais tortos: o cálculo não pode supor -Z local à frente.
            vec![
                bone(1.3, 0.4),
                bone(0.2, -1.),
                bone(0.05, 0.3),
                bone(0.05, 0.3),
            ],
        )
        .unwrap();
        let gaze = Gaze::new(&skeleton, vec![(0, 0.2), (1, 0.3), (3, 0.5)]).unwrap();
        (skeleton, gaze)
    }

    #[test]
    fn the_head_faces_the_target_and_the_spine_shares_the_turn() {
        let (skeleton, gaze) = neck();
        for (yaw, pitch) in [(0.9, 0.), (-0.7, 0.4), (0.3, -0.6), (0., 0.)] {
            let (sin, cos) = f32::sin_cos(yaw);
            let wanted = Vec3::new(
                -sin * f32::cos(pitch),
                f32::sin(pitch),
                -cos * f32::cos(pitch),
            );
            let mut local = skeleton.rest().to_vec();
            let mut model = local.clone();
            skeleton.to_model(&local, &mut model);
            let chest = model[0].rotation;
            let error = gaze.error(&model, wanted);
            gaze.turn(&skeleton, &mut local, &mut model, error);
            skeleton.to_model(&local, &mut model);
            let face = model[3].rotation * gaze.forward;
            assert!(face.distance(wanted) < 1e-3, "{face} {wanted}");
            if pitch == 0. {
                let moved = model[0].rotation.angle_between(chest);
                assert!((moved - 0.2 * yaw).abs() < 1e-3, "{moved}");
            }
        }
    }

    #[test]
    fn the_neck_has_limits() {
        let (skeleton, gaze) = neck();
        let mut model = vec![Transform::IDENTITY; 4];
        skeleton.to_model(skeleton.rest(), &mut model);
        let [yaw, _] = gaze.error(&model, Vec3::Z);
        assert!((yaw.abs() - GAZE_YAW).abs() < 1e-4);
        let [_, pitch] = gaze.error(&model, Vec3::Y);
        assert!(pitch < FRAC_PI_2 && (pitch - GAZE_PITCH).abs() < 1e-4);
    }
}
