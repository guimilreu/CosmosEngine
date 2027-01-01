use crate::{
    Transform,
    spring::{Spring, Step},
    transform::turn,
};
use glam::{Quat, Vec3};

/// Transição por inércia: o corpo troca de movimento na hora e a diferença
/// entre a pose que estava na tela e a nova se dissipa como uma mola, sem
/// perder a velocidade que cada junta tinha. Custa uma amostra por quadro, e
/// não duas como a mistura cruzada, e pode ser interrompida a qualquer momento.
#[derive(Clone, Debug)]
pub struct Inertia {
    joints: Vec<Offset>,
    halflife: f32,
    active: bool,
}

#[derive(Clone, Copy, Debug, Default)]
struct Offset {
    turn: Spring<Vec3>,
    shift: Spring<Vec3>,
}

/// Duas poses separadas por `seconds`, de onde sai a velocidade das juntas.
#[derive(Clone, Copy)]
pub struct Motion<'a> {
    pub before: &'a [Transform],
    pub now: &'a [Transform],
    pub seconds: f32,
}

impl Motion<'_> {
    fn velocity(&self, joint: usize) -> (Vec3, Vec3) {
        if self.seconds <= 0. {
            return (Vec3::ZERO, Vec3::ZERO);
        }
        let (a, b) = (self.before[joint], self.now[joint]);
        (
            turn(b.rotation * a.rotation.conjugate()) / self.seconds,
            (b.translation - a.translation) / self.seconds,
        )
    }
}

impl Inertia {
    pub fn new(joints: usize) -> Self {
        Self {
            joints: vec![Offset::default(); joints],
            halflife: 0.1,
            active: false,
        }
    }

    pub fn stop(&mut self) {
        self.active = false;
    }

    /// `shown` é o que estava na tela até agora. `target` é o movimento novo a
    /// partir do mesmo instante: `before` ali, `now` no quadro que vem.
    pub fn begin(&mut self, shown: Motion, target: Motion, halflife: f32) {
        for (joint, offset) in self.joints.iter_mut().enumerate() {
            let (from, to) = (shown.now[joint], target.before[joint]);
            let (from_spin, from_drift) = shown.velocity(joint);
            let (to_spin, to_drift) = target.velocity(joint);
            *offset = Offset {
                turn: Spring {
                    at: turn(from.rotation * to.rotation.conjugate()),
                    speed: from_spin - to_spin,
                },
                shift: Spring {
                    at: from.translation - to.translation,
                    speed: from_drift - to_drift,
                },
            };
        }
        self.halflife = halflife;
        self.active = true;
    }

    /// Avança as molas e soma o que resta do desvio à pose nova.
    pub fn apply(&mut self, pose: &mut [Transform], dt: f32) {
        if !self.active {
            return;
        }
        let step = Step::new(self.halflife, dt);
        let energy = |s: &Spring<Vec3>| {
            s.at.length_squared() + s.speed.length_squared() / (step.rate * step.rate)
        };
        let mut largest = 0_f32;
        for (pose, offset) in pose.iter_mut().zip(&mut self.joints) {
            offset.turn.follow(Vec3::ZERO, step);
            offset.shift.follow(Vec3::ZERO, step);
            largest = largest.max(energy(&offset.turn)).max(energy(&offset.shift));
            pose.rotation = (Quat::from_scaled_axis(offset.turn.at) * pose.rotation).normalize();
            pose.translation += offset.shift.at;
        }
        self.active = largest > 1e-8;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn wave(speed: f32, seconds: f32) -> Vec<Transform> {
        vec![Transform::new(
            Quat::from_rotation_z(0.5 * (speed * seconds).sin()),
            Vec3::X * 0.3 * (speed * seconds).cos(),
        )]
    }

    /// Troca de uma onda para outra aos 0,5 s e devolve o ângulo por quadro.
    fn switched(dt: f32) -> Vec<f32> {
        let mut inertia = Inertia::new(1);
        let steps = (1.5 / dt).round() as usize;
        let change = (0.5 / dt).round() as usize;
        let mut shown = [wave(3., -dt), wave(3., 0.)];
        let mut angles = Vec::new();
        for step in 1..=steps {
            let now = step as f32 * dt;
            let mut pose = wave(if step <= change { 3. } else { 9. }, now);
            if step == change + 1 {
                inertia.begin(
                    Motion {
                        before: &shown[0],
                        now: &shown[1],
                        seconds: dt,
                    },
                    Motion {
                        before: &wave(9., now - dt),
                        now: &pose,
                        seconds: dt,
                    },
                    0.08,
                );
            }
            inertia.apply(&mut pose, dt);
            angles.push(turn(pose[0].rotation).z);
            shown = [shown[1].clone(), pose];
        }
        angles
    }

    #[test]
    fn switching_keeps_position_and_velocity_and_reaches_the_target() {
        // Maior quebra de ritmo entre quadros vizinhos. Com lugar e velocidade
        // contínuos ela cai com o quadrado do passo; com um salto de velocidade
        // cairia só com o passo, e com um salto de lugar nem cairia.
        let roughest = |dt: f32| {
            let angles = switched(dt);
            let breaks = angles.windows(3).map(|w| (w[2] - 2. * w[1] + w[0]).abs());
            breaks.fold(0., f32::max)
        };
        let (coarse, fine) = (roughest(1. / 240.), roughest(1. / 960.));
        assert!(coarse < 0.01 && fine < coarse / 10., "{coarse} {fine}");
        let last = *switched(1. / 60.).last().unwrap();
        assert!((last - 0.5 * (9. * 1.5_f32).sin()).abs() < 1e-2, "{last}");
    }

    #[test]
    fn the_result_does_not_depend_on_the_frame_rate() {
        let (slow, fast) = (switched(1. / 30.), switched(1. / 120.));
        for (i, slow) in slow.iter().enumerate() {
            let fast = fast[i * 4 + 3];
            assert!((slow - fast).abs() < 0.05, "{i}: {slow} {fast}");
        }
    }

    #[test]
    fn a_finished_transition_stops_costing() {
        let mut inertia = Inertia::new(1);
        let (from, to) = (wave(0., 0.), vec![Transform::IDENTITY]);
        let still = |pose| Motion {
            before: pose,
            now: pose,
            seconds: 0.,
        };
        inertia.begin(still(&from), still(&to), 0.1);
        let mut pose = to.clone();
        inertia.apply(&mut pose, 0.1);
        assert!((pose[0].translation.x - 0.15).abs() < 1e-3);
        for _ in 0..200 {
            pose.clone_from(&to);
            inertia.apply(&mut pose, 1. / 60.);
        }
        assert!(!inertia.active);
        assert_eq!(pose, to);
    }
}
