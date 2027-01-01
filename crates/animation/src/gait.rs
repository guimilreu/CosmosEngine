use crate::{Clip, Rig, Transform, clip::LEFT_FOOT, clip::RIGHT_FOOT, pose::blend};

/// Quanto a cadência pode passar da natural enquanto o corpo acelera.
const RUSH: f32 = 1.6;
/// Acima da passada mais rápida gravada, quanto da sobra vai para o comprimento
/// do passo. O resto vai para a cadência, como em quem corre de verdade.
const REACH: f32 = 0.76;

/// Locomoção de parado à corrida. A fase avança com a distância percorrida,
/// nunca com o relógio: o pé apoiado recua no corpo exatamente o que o corpo
/// avançou no mundo. Todas as passadas dividem uma fase comum, com o pé
/// esquerdo tocando o chão em 0 e o direito em 0,5, mesmo que uma delas manque.
#[derive(Clone, Debug, PartialEq)]
pub struct Gait {
    pub(crate) idle: u16,
    strides: Vec<Stride>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct Stride {
    clip: u16,
    /// Metros por ciclo e ciclos por segundo no ritmo em que foi capturada.
    length: f32,
    cadence: f32,
    left: f32,
    /// Fração do ciclo entre o toque do pé esquerdo e o do direito.
    first: f32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GaitError {
    MissingClip(u16),
    /// Não é um ciclo que anda para a frente com um apoio de cada pé.
    NotAStride(u16),
    /// As passadas não vão da mais lenta para a mais rápida.
    OutOfOrder(u16),
}

/// Duas poses vizinhas em velocidade. `None` embaixo é estar parado.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Mix {
    from: Option<usize>,
    to: usize,
    weight: f32,
}

impl Stride {
    fn speed(&self) -> f32 {
        self.length * self.cadence
    }
    /// Fase do clipe para a fase comum. Pode passar de 1: o clipe é cíclico.
    fn phase(&self, common: f32) -> f32 {
        if common < 0.5 {
            self.left + self.first * common * 2.
        } else {
            self.left + self.first + (1. - self.first) * (common * 2. - 1.)
        }
    }
    /// Metros por unidade da fase comum em cada metade do ciclo.
    fn pace(&self, second_half: bool) -> f32 {
        let part = if second_half {
            1. - self.first
        } else {
            self.first
        };
        self.length * part * 2.
    }
}

impl Gait {
    /// `idle` é o ciclo parado; `strides`, os que andam, do mais lento ao mais
    /// rápido. Os índices são os da lista de clipes.
    pub fn new(clips: &[Clip], idle: u16, strides: &[u16]) -> Result<Self, GaitError> {
        let get = |index: u16| {
            clips
                .get(usize::from(index))
                .ok_or(GaitError::MissingClip(index))
        };
        get(idle)?;
        let mut found: Vec<Stride> = Vec::new();
        for &index in strides {
            let clip = get(index)?;
            let [left, right] = clip.strikes().ok_or(GaitError::NotAStride(index))?;
            let first = (right - left).rem_euclid(1.);
            if clip.stride() < 0.05 || !(0.1..=0.9).contains(&first) {
                return Err(GaitError::NotAStride(index));
            }
            let stride = Stride {
                clip: index,
                length: clip.stride(),
                cadence: 1. / clip.duration(),
                left,
                first,
            };
            if found.last().is_some_and(|s| s.speed() >= stride.speed()) {
                return Err(GaitError::OutOfOrder(index));
            }
            found.push(stride);
        }
        if found.is_empty() {
            return Err(GaitError::NotAStride(idle));
        }
        Ok(Self {
            idle,
            strides: found,
        })
    }

    pub(crate) fn mix(&self, speed: f32) -> Mix {
        let speed = speed.abs();
        let to = self
            .strides
            .partition_point(|s| s.speed() <= speed)
            .min(self.strides.len() - 1);
        let from = to.checked_sub(1);
        let low = from.map_or(0., |i| self.strides[i].speed());
        let high = self.strides[to].speed();
        Mix {
            from,
            to,
            weight: ((speed - low) / (high - low)).clamp(0., 1.),
        }
    }

    /// Quanto o passo se alonga além do gravado. Quem usa abre as pernas na
    /// mesma medida, ou o pé apoiado desliza.
    pub(crate) fn stretch(&self, speed: f32) -> f32 {
        let fastest = self.strides[self.strides.len() - 1].speed();
        (speed.abs() / fastest).max(1.).powf(REACH)
    }

    /// Fase comum depois de o corpo andar `moved` metros em `dt` segundos.
    /// Negativo anda de costas.
    pub(crate) fn advance(&self, phase: f32, moved: f32, dt: f32, mix: Mix, stretch: f32) -> f32 {
        let to = &self.strides[mix.to];
        let from = mix.from.map(|i| &self.strides[i]);
        let cadence = from.map_or(to.cadence, |from| {
            from.cadence + (to.cadence - from.cadence) * mix.weight
        });
        let pace = |second_half| {
            let slow = from.map_or(0., |from| from.pace(second_half));
            (slow + (to.pace(second_half) - slow) * mix.weight) * stretch
        };
        // Ao arrancar, o passo ainda é curto e a distância já é a cheia. Sem o
        // limite, as pernas girariam em falso no primeiro décimo de segundo.
        let mut left = RUSH * cadence * dt;
        let mut metres = moved.abs();
        let forward = moved >= 0.;
        let mut phase = phase.rem_euclid(1.);
        // No máximo três trechos: resto da metade atual, a outra, e a volta.
        for _ in 0..3 {
            let second_half = if forward { phase >= 0.5 } else { phase > 0.5 };
            let pace = pace(second_half);
            let room = match (forward, second_half) {
                (true, false) => 0.5 - phase,
                (true, true) => 1. - phase,
                (false, true) => phase - 0.5,
                (false, false) => phase,
            };
            let step = (metres / pace.max(1e-4)).min(left);
            if step < room {
                phase += if forward { step } else { -step };
                break;
            }
            metres -= room * pace;
            left -= room;
            phase = match (forward, second_half) {
                (true, true) => 0.,
                (false, false) => 1.,
                _ => 0.5,
            };
        }
        phase.rem_euclid(1.)
    }

    /// Escreve a pose e devolve os pés apoiados nela.
    pub(crate) fn sample(
        &self,
        rig: &Rig,
        mix: Mix,
        phase: f32,
        idle_seconds: f32,
        out: &mut [Transform],
        scratch: &mut [Transform],
    ) -> u8 {
        let (clips, skeleton) = (rig.clips(), rig.skeleton());
        let stride = |i: usize| {
            let stride = &self.strides[i];
            let clip = &clips[usize::from(stride.clip)];
            (clip, stride.phase(phase) * clip.duration())
        };
        let (to, to_seconds) = stride(mix.to);
        let (from, from_seconds) = match mix.from {
            Some(i) => stride(i),
            None => (&clips[usize::from(self.idle)], idle_seconds),
        };
        if mix.weight >= 1. {
            to.sample(skeleton, to_seconds, out);
            return to.contacts(to_seconds);
        }
        from.sample(skeleton, from_seconds, out);
        if mix.weight <= 0. {
            return match mix.from {
                Some(_) => from.contacts(from_seconds),
                None => LEFT_FOOT | RIGHT_FOOT,
            };
        }
        to.sample(skeleton, to_seconds, scratch);
        blend(out, scratch, mix.weight);
        // Saindo do lugar, quem levanta o pé é a passada, por menor que seja.
        if mix.from.is_none() || mix.weight > 0.5 {
            to.contacts(to_seconds)
        } else {
            from.contacts(from_seconds)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Skeleton, human};

    fn gait() -> (Skeleton, Vec<Clip>, Gait) {
        let skeleton = human::skeleton();
        let clips = vec![
            human::idle(&skeleton),
            human::walk(&skeleton, 1.4, 0.5),
            human::walk(&skeleton, 3.5, 0.42),
        ];
        let gait = Gait::new(&clips, 0, &[1, 2]).unwrap();
        (skeleton, clips, gait)
    }

    #[test]
    fn one_cycle_takes_exactly_one_stride_in_both_directions() {
        let (_, clips, gait) = gait();
        for (speed, clip) in [(1.4, 1), (3.5, 2)] {
            let mix = gait.mix(speed);
            let step = clips[clip].stride() / 100.;
            for sign in [1., -1.] {
                let mut phase = 0.2;
                for _ in 0..100 {
                    phase = gait.advance(phase, step * sign, 1., mix, 1.);
                }
                let gap = (phase - 0.2).abs();
                assert!(gap.min(1. - gap) < 1e-3, "{speed} {sign}: {phase}");
            }
        }
    }

    #[test]
    fn the_blend_is_exact_at_each_captured_speed() {
        let (_, _, gait) = gait();
        assert_eq!(
            gait.mix(0.),
            Mix {
                from: None,
                to: 0,
                weight: 0.
            }
        );
        let middle = gait.mix(2.45);
        assert_eq!((middle.from, middle.to), (Some(0), 1));
        assert!((middle.weight - 0.5).abs() < 0.02, "{middle:?}");
        assert!((gait.mix(9.).weight - 1.).abs() < 1e-6);
        assert_eq!(gait.mix(-0.7), gait.mix(0.7));
    }

    #[test]
    fn legs_never_spin_when_the_body_jumps_ahead() {
        let (_, _, gait) = gait();
        // 40 m em um quadro, quase parado: a perna só anda o que consegue.
        let phase = gait.advance(0., 40., 1. / 60., gait.mix(0.01), 1.);
        assert!(phase > 0. && phase < 0.05, "{phase}");
        assert_eq!(gait.advance(0.3, 0., 1. / 60., gait.mix(0.), 1.), 0.3);
    }

    #[test]
    fn beyond_the_fastest_clip_the_step_grows_more_than_the_cadence() {
        let (_, clips, gait) = gait();
        assert_eq!(gait.stretch(3.), 1.);
        let fast = 3.5 * 1.3;
        let stretch = gait.stretch(fast);
        // As duas metades do ciclo têm passos diferentes: conta ciclos inteiros.
        let (mut phase, mut cycles) = (0., 0.);
        for _ in 0..4000 {
            let next = gait.advance(phase, fast * 0.01, 0.01, gait.mix(fast), stretch);
            cycles += (next - phase).rem_euclid(1.);
            phase = next;
        }
        let cadence = cycles / 40. * clips[2].duration();
        assert!(
            (stretch * cadence - 1.3).abs() < 0.01,
            "{stretch} {cadence}"
        );
        assert!(stretch > 1.2 && cadence < 1.08, "{stretch} {cadence}");
    }

    #[test]
    fn clips_that_do_not_walk_are_refused() {
        let (_, clips, _) = gait();
        assert_eq!(Gait::new(&clips, 9, &[1]), Err(GaitError::MissingClip(9)));
        assert_eq!(Gait::new(&clips, 0, &[0]), Err(GaitError::NotAStride(0)));
        assert_eq!(Gait::new(&clips, 0, &[2, 1]), Err(GaitError::OutOfOrder(1)));
        assert_eq!(Gait::new(&clips, 0, &[]), Err(GaitError::NotAStride(0)));
    }
}
