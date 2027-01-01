use crate::{
    Limb, Skeleton, Transform,
    clip::{LEFT_FOOT, RIGHT_FOOT},
    spring::{Spring, Step},
};
use glam::{Quat, Vec3};

/// O pé solta do chão se o corpo o levar além disto: metros e radianos.
const LEASH: f32 = 0.14;
const TWIST: f32 = 0.7;
/// Quanto o quadril aceita descer para um pé alcançar um degrau.
const DEEPEST: f32 = 0.45;
const SETTLE: f32 = 0.07;

/// Perna e o ponto dela que fica preso no chão. O calcanhar levanta antes de o
/// pé sair do lugar, por isso a trava é na frente do pé, e não no tornozelo.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Leg {
    pub limb: Limb,
    pub toe: u16,
}

impl Leg {
    /// Coxa, canela, pé e ponta. Sem junta na ponta, repete-se a do pé.
    pub fn new(skeleton: &Skeleton, [upper, lower, foot, toe]: [usize; 4]) -> Option<Self> {
        let limb = Limb::new(skeleton, [upper, lower, foot], Vec3::NEG_Z)?;
        let attached = toe == foot || (toe < skeleton.len() && skeleton.parent(toe) == Some(foot));
        attached.then_some(Self {
            limb,
            toe: toe as u16,
        })
    }
}

/// Onde o movimento gravado pôs um pé, no espaço do modelo.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Sole {
    pub ankle: Transform,
    pub toe: Vec3,
}

impl Leg {
    /// `stretch` abre a passada em torno do quadril.
    pub(crate) fn sole(&self, model: &[Transform], stretch: f32) -> Sole {
        let mut ankle = model[usize::from(self.limb.end)];
        let mut toe = model[usize::from(self.toe)].translation;
        let hip = model[usize::from(self.limb.upper)].translation;
        let further = (toe.z - hip.z) * (stretch - 1.);
        ankle.translation.z += further;
        toe.z += further;
        Sole { ankle, toe }
    }
}

/// Prende ao mundo o pé que o movimento dá como apoiado, corrigindo o que
/// sobra de deslize na mistura de passadas, nas curvas e no terreno.
#[derive(Clone, Debug, Default)]
pub(crate) struct Feet {
    feet: [Foot; 2],
    drop: Spring<f32>,
}

#[derive(Clone, Copy, Debug, Default)]
struct Foot {
    /// Ponto do chão e rumo do pé quando travou, no mundo.
    held: Option<(Vec3, f32)>,
    /// Desvio entre o pé mostrado e o do movimento, no plano do chão.
    slip: Spring<Vec3>,
    twist: Spring<f32>,
}

impl Feet {
    /// `soles` é onde os pés estariam, qualquer que seja o quadril de `model`.
    /// `ground` é a altura do chão sob cada um em relação à raiz. `model` entra
    /// e sai completo.
    #[allow(clippy::too_many_arguments)]
    pub fn plant(
        &mut self,
        skeleton: &Skeleton,
        legs: &[Leg; 2],
        soles: [Sole; 2],
        root: Transform,
        contacts: u8,
        ground: [f32; 2],
        dt: f32,
        local: &mut [Transform],
        model: &mut [Transform],
    ) {
        let step = Step::new(SETTLE, dt);
        let lowest = ground[0].min(ground[1]).min(0.);
        let mut short = 0_f32;
        let mut goals = [Transform::IDENTITY; 2];
        for (i, foot) in self.feet.iter_mut().enumerate() {
            let limb = &legs[i].limb;
            let ankle = soles[i].ankle;
            let toe_world = root.point(soles[i].toe);
            let yaw = heading(root.rotation * ankle.rotation);
            let down = contacts & [LEFT_FOOT, RIGHT_FOOT][i] != 0;
            foot.follow(toe_world, yaw, down, step);

            // Só um giro no plano do chão em torno da ponta: o calcanhar
            // continua subindo e descendo como na captura.
            let turn = Quat::from_rotation_y(foot.twist.at);
            let lift = if down && foot.held.is_none() {
                (0.3 * foot.slip.at.length()).min(0.05)
            } else {
                0.
            };
            let toe_shown = toe_world + foot.slip.at + Vec3::Y * (ground[i] + lift);
            let ankle_shown = toe_shown + turn * (root.point(ankle.translation) - toe_world);
            goals[i] = Transform::new(
                root.rotation.conjugate() * turn * root.rotation * ankle.rotation,
                root.inverse().point(ankle_shown),
            );
            if down {
                // Quanto falta de perna depois de o quadril descer com o chão.
                let hip = root.point(model[usize::from(limb.upper)].translation);
                let away = ankle_shown - hip;
                let length = limb.comfort(model) * root.scale;
                let sideways = away.x * away.x + away.z * away.z;
                let below = (length * length - sideways).max(0.).sqrt();
                short = short.max(lowest - away.y - below);
            }
        }

        self.drop.follow((lowest - short).max(-DEEPEST), step);
        for (joint, &parent) in skeleton.parents().iter().enumerate() {
            if parent == crate::NO_PARENT {
                local[joint].translation.y += self.drop.at / root.scale;
            }
        }
        skeleton.to_model(local, model);
        for (leg, goal) in legs.iter().zip(goals) {
            let (place, turn) = (goal.translation, Some(goal.rotation));
            leg.limb.reach(skeleton, local, model, place, turn, None);
        }
        skeleton.to_model(local, model);
    }
}

impl Foot {
    fn follow(&mut self, toe: Vec3, yaw: f32, down: bool, step: Step) {
        let flat = |v: Vec3| Vec3::new(v.x, 0., v.z);
        if let Some((spot, held_yaw)) = self.held {
            let slip = flat(spot - toe);
            let twist = wrap(held_yaw - yaw);
            if down && slip.length() < LEASH && twist.abs() < TWIST {
                self.slip = Spring {
                    at: slip,
                    speed: Vec3::ZERO,
                };
                self.twist = Spring {
                    at: twist,
                    speed: 0.,
                };
                return;
            }
            self.held = None;
            // Salto maior que qualquer passo é teletransporte, e não deslize.
            if slip.length() > 4. * LEASH {
                *self = Self::default();
            }
        }
        self.slip.follow(Vec3::ZERO, step);
        self.twist.follow(0., step);
        // Depois de soltar por excesso, só trava de novo já perto do lugar.
        if down && self.slip.at.length() < 0.35 * LEASH && self.twist.at.abs() < 0.35 * TWIST {
            self.held = Some((toe + self.slip.at, yaw + self.twist.at));
        }
    }
}

/// Rumo de uma orientação no plano do chão.
fn heading(rotation: Quat) -> f32 {
    2. * rotation.y.atan2(rotation.w)
}

fn wrap(angle: f32) -> f32 {
    use std::f32::consts::{PI, TAU};
    (angle + PI).rem_euclid(TAU) - PI
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::human;

    struct Walker {
        skeleton: Skeleton,
        legs: [Leg; 2],
        feet: Feet,
    }

    impl Walker {
        fn new() -> Self {
            let skeleton = human::skeleton();
            let legs = human::legs(&skeleton);
            Self {
                skeleton,
                legs,
                feet: Feet::default(),
            }
        }
        /// Um quadro com a pose de repouso. Devolve a ponta dos pés no mundo.
        fn step(&mut self, root: Transform, contacts: u8, ground: [f32; 2]) -> [Vec3; 2] {
            let mut local = self.skeleton.rest().to_vec();
            let mut model = local.clone();
            self.skeleton.to_model(&local, &mut model);
            self.feet.plant(
                &self.skeleton,
                &self.legs,
                self.legs.map(|leg| leg.sole(&model, 1.)),
                root,
                contacts,
                ground,
                1. / 60.,
                &mut local,
                &mut model,
            );
            self.legs
                .map(|leg| root.point(model[usize::from(leg.toe)].translation))
        }
    }

    #[test]
    fn a_planted_foot_stays_while_the_body_sways() {
        let mut walker = Walker::new();
        let both = LEFT_FOOT | RIGHT_FOOT;
        let start = walker.step(Transform::IDENTITY, both, [0.; 2]);
        for i in 1..=60 {
            let t = i as f32 / 60.;
            let root = Transform::new(
                Quat::from_rotation_y(0.2 * t),
                Vec3::new(0.05 * t, 0., -0.05 * t),
            );
            for (now, start) in walker.step(root, both, [0.; 2]).iter().zip(&start) {
                assert!(now.distance(*start) < 1.5e-3, "{i}: {now} {start}");
            }
        }
    }

    #[test]
    fn a_foot_pulled_too_far_lets_go_without_a_jump() {
        let mut walker = Walker::new();
        let both = LEFT_FOOT | RIGHT_FOOT;
        let mut last = walker.step(Transform::IDENTITY, both, [0.; 2]);
        let mut fastest = 0_f32;
        let mut root = Transform::IDENTITY;
        for _ in 0..90 {
            root.translation.z -= 0.6 / 60.;
            let now = walker.step(root, both, [0.; 2]);
            for (now, last) in now.iter().zip(&last) {
                fastest = fastest.max(now.distance(*last));
            }
            last = now;
        }
        // 14 cm soltos de uma vez apareceriam como 0,14 em um quadro só.
        assert!(fastest < 0.05, "{fastest}");
        assert!((last[0].z - root.translation.z).abs() < 0.35);
    }

    #[test]
    fn the_hips_come_down_so_the_lower_foot_reaches_the_step() {
        let mut walker = Walker::new();
        let flat = walker.step(Transform::IDENTITY, 0, [0.; 2]);
        let mut feet = flat;
        for _ in 0..90 {
            feet = walker.step(Transform::IDENTITY, 0, [-0.18, 0.]);
        }
        assert!((feet[0].y - (flat[0].y - 0.18)).abs() < 5e-3, "{feet:?}");
        assert!((feet[1].y - flat[1].y).abs() < 5e-3, "{feet:?}");
    }

    #[test]
    fn a_teleport_leaves_nothing_behind() {
        let mut walker = Walker::new();
        let both = LEFT_FOOT | RIGHT_FOOT;
        let start = walker.step(Transform::IDENTITY, both, [0.; 2]);
        let far = Transform::new(Quat::IDENTITY, Vec3::new(200., 0., -80.));
        let there = walker.step(far, both, [0.; 2]);
        for (start, there) in start.iter().zip(&there) {
            assert!(there.distance(*start + far.translation) < 1e-3);
        }
    }
}
