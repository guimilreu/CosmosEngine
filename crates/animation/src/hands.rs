use crate::{
    Limb, Palm, Skeleton, Transform,
    spring::{Spring, Step},
};
use glam::{Quat, Vec3};

const GRIP_SETTLE: f32 = 0.06;

/// Até onde o punho vai, em radianos: flexão, extensão, lado do polegar e do mínimo. Fica
/// um grau abaixo do limite cobrado nos testes de `cosmos_render`.
const WRIST: [f32; 4] = [1.03, 0.855, 0.244, 0.418];

/// Volta que falta à mão, no espaço de quem chama, para o punho caber em `WRIST`.
fn eased(palm: &Palm, hand: Quat, fore: Vec3, thumb: f32) -> Quat {
    let fingers = hand * palm.fingers;
    let back = -(hand * palm.face);
    let thumb = back.cross(fingers) * thumb;
    let extension = (-fore.dot(back)).atan2(fore.dot(fingers));
    let ulnar = fore.dot(thumb).clamp(-1., 1.).asin();
    let kept = [
        extension.clamp(-WRIST[0], WRIST[1]),
        ulnar.clamp(-WRIST[2], WRIST[3]),
    ];
    if kept == [extension, ulnar] {
        return Quat::IDENTITY;
    }
    let [(es, ec), (us, uc)] = kept.map(f32::sin_cos);
    let allowed = thumb * us + (fingers * ec - back * es) * uc;
    Quat::from_rotation_arc(allowed.normalize_or(fore), fore)
}

/// Leva cada mão, ou pé, ao ponto que o segura: volante, porta, assoalho, a
/// outra ponta da espingarda. Pegar e soltar são graduais.
#[derive(Clone, Debug, Default)]
pub(crate) struct Grips([Grip; 2]);

#[derive(Clone, Copy, Debug, Default)]
struct Grip {
    weight: Spring<f32>,
    /// Último ponto pedido, no espaço do modelo.
    at: Transform,
}

impl Grips {
    /// `goals` são o lugar e a orientação das pontas no mundo. `elbows` diz que a
    /// dobra fica do lado de fora do corpo, e `palms`, que a ponta tem punho. `model` entra e sai completo.
    #[allow(clippy::too_many_arguments)]
    pub fn hold(
        &mut self,
        skeleton: &Skeleton,
        limbs: &[Limb; 2],
        root: Transform,
        goals: [Option<Transform>; 2],
        elbows: bool,
        palms: [Option<Palm>; 2],
        dt: f32,
        local: &mut [Transform],
        model: &mut [Transform],
    ) {
        let mut first = usize::MAX;
        let [left, right] = [0, 1].map(|i: usize| model[usize::from(limbs[i].upper)].translation);
        let across = (right - left).normalize_or(glam::Vec3::X);
        for ((((grip, limb), goal), out), palm) in self
            .0
            .iter_mut()
            .zip(limbs)
            .zip(goals)
            .zip([-across, across])
            .zip(palms)
        {
            let held = match goal {
                Some(goal) => {
                    grip.at = root.inverse() * goal;
                    1.
                }
                None => 0.,
            };
            grip.weight.follow(held, Step::new(GRIP_SETTLE, dt));
            if grip.weight.at < 1e-3 {
                continue;
            }
            let own = model[usize::from(limb.end)];
            let mut to = own.lerp(grip.at, grip.weight.at.min(1.));
            let outward = elbows.then_some((out, grip.weight.at.clamp(0., 1.)));
            let turn = Some(to.rotation);
            limb.reach(skeleton, local, model, to.translation, turn, outward);
            // O giro que falta é em torno da palma, que não sai de onde segura. Mudar a
            // mão muda o antebraço, e por isso a conta se repete.
            for _ in 0..3 {
                let Some(palm) = palm else { break };
                let [elbow, wrist] =
                    [limb.lower, limb.end].map(|joint| model[usize::from(joint)].translation);
                let thumb = if out == across { 1. } else { -1. };
                let fore = (wrist - elbow).normalize_or(Vec3::NEG_Z);
                let turn = eased(&palm, to.rotation, fore, thumb);
                if turn == Quat::IDENTITY {
                    break;
                }
                let turn = Quat::IDENTITY.slerp(turn, grip.weight.at.clamp(0., 1.));
                let held = to.point(palm.center);
                to.rotation = (turn * to.rotation).normalize();
                to.translation = held - to.rotation * palm.center;
                let turn = Some(to.rotation);
                limb.reach(skeleton, local, model, to.translation, turn, outward);
            }
            first = first.min(usize::from(limb.upper));
        }
        if first < skeleton.len() {
            skeleton.to_model_from(first, local, model);
        }
    }
}

/// Junta no meio de um osso que reparte a torção da ponta. Sem ela, a pele do
/// antebraço se fecha como papel de bala quando a mão gira.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Twist {
    joint: u16,
    end: u16,
    share: f32,
    axis: glam::Vec3,
    /// Repouso da ponta, invertido, e da própria junta.
    end_rest: Quat,
    rest: Quat,
}

impl Twist {
    /// `joint` e `end` pendem do mesmo osso. A parcela é o lugar dela nele.
    pub fn new(skeleton: &Skeleton, joint: usize, end: usize) -> Option<Self> {
        let siblings = joint < skeleton.len()
            && end < skeleton.len()
            && skeleton.parent(joint).is_some()
            && skeleton.parent(joint) == skeleton.parent(end)
            && !skeleton.parents().contains(&(joint as u16));
        let length = siblings.then(|| skeleton.rest()[end].translation.length())?;
        let axis = skeleton.rest()[end].translation.try_normalize()?;
        let share = skeleton.rest()[joint].translation.dot(axis) / length;
        Some(Self {
            joint: joint as u16,
            end: end as u16,
            share: share.clamp(0., 1.),
            axis,
            end_rest: skeleton.rest()[end].rotation.conjugate(),
            rest: skeleton.rest()[joint].rotation,
        })
    }

    pub(crate) fn apply(
        &self,
        skeleton: &Skeleton,
        local: &mut [Transform],
        model: &mut [Transform],
    ) {
        let (joint, end) = (usize::from(self.joint), usize::from(self.end));
        let turned: Quat = local[end].rotation * self.end_rest;
        let turned = if turned.w < 0. { -turned } else { turned };
        let angle = 2. * turned.xyz().dot(self.axis).atan2(turned.w);
        local[joint].rotation = Quat::from_axis_angle(self.axis, angle * self.share) * self.rest;
        if let Some(parent) = skeleton.parent(joint) {
            model[joint] = model[parent] * local[joint];
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{NO_PARENT, human};
    use glam::Vec3;

    #[test]
    fn half_the_forearm_takes_half_the_turn_of_the_hand() {
        let still = |v| Transform::new(Quat::from_rotation_z(0.4), v);
        let skeleton = Skeleton::new(
            ["antebraço", "torção", "mão"].map(String::from).to_vec(),
            vec![NO_PARENT, 0, 0],
            vec![still(Vec3::Y), still(Vec3::X * 0.12), still(Vec3::X * 0.24)],
        )
        .unwrap();
        let twist = Twist::new(&skeleton, 1, 2).unwrap();
        assert_eq!(Twist::new(&skeleton, 1, 0), None);
        let mut local = skeleton.rest().to_vec();
        let mut model = local.clone();
        // A mão gira 80° no eixo do osso e ainda dobra o punho.
        let roll = Quat::from_rotation_x(1.4);
        local[2].rotation = Quat::from_rotation_y(0.5) * roll * local[2].rotation;
        skeleton.to_model(&local, &mut model);
        twist.apply(&skeleton, &mut local, &mut model);
        let own = local[1].rotation * skeleton.rest()[1].rotation.conjugate();
        assert!(
            own.angle_between(Quat::from_rotation_x(0.7)) < 1e-3,
            "{own}"
        );
        assert!(
            model[1]
                .rotation
                .angle_between(model[0].rotation * local[1].rotation)
                < 1e-3
        );
        // Passar de meia volta não inverte o lado.
        local[2].rotation = -local[2].rotation;
        let before = local[1].rotation;
        twist.apply(&skeleton, &mut local, &mut model);
        assert!(local[1].rotation.angle_between(before) < 1e-3);
    }

    #[test]
    fn a_hand_takes_and_leaves_the_wheel_without_a_jump() {
        let skeleton = human::skeleton();
        let arms = human::arms(&skeleton);
        let mut hands = Grips::default();
        let root = Transform::new(Quat::from_rotation_y(1.), Vec3::new(4., 0., -2.));
        let wheel = root * Transform::new(Quat::from_rotation_x(0.6), Vec3::new(-0.2, 1.15, -0.35));
        let hand = usize::from(arms[0].end);
        let mut last: Option<Vec3> = None;
        let mut frame = |grip: Option<Transform>| {
            let mut local = skeleton.rest().to_vec();
            let mut model = local.clone();
            skeleton.to_model(&local, &mut model);
            let free = model[hand];
            hands.hold(
                &skeleton,
                &arms,
                root,
                [grip, None],
                true,
                [None; 2],
                1. / 60.,
                &mut local,
                &mut model,
            );
            let mut whole = local.clone();
            skeleton.to_model(&local, &mut whole);
            for (kept, whole) in model.iter().zip(&whole) {
                assert!(kept.translation.distance(whole.translation) < 1e-5);
            }
            let now = model[hand].translation;
            assert!(last.is_none_or(|last| last.distance(now) < 0.12));
            last = Some(now);
            (root * model[hand], free.translation.distance(now))
        };
        for _ in 0..60 {
            frame(Some(wheel));
        }
        let (held, _) = frame(Some(wheel));
        assert!(held.translation.distance(wheel.translation) < 2e-3);
        assert!(held.rotation.angle_between(wheel.rotation) < 5e-3);
        for _ in 0..60 {
            frame(None);
        }
        assert!(frame(None).1 < 1e-3);
    }
}
