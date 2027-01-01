use std::ops::{Add, Mul, Sub};

/// Mola criticamente amortecida com solução exata: o caminho não depende da
/// taxa de quadros, e nunca explode com um quadro longo.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Spring<T> {
    pub at: T,
    pub speed: T,
}

/// Coeficientes de um passo, iguais para todas as juntas do quadro.
#[derive(Clone, Copy)]
pub struct Step {
    pub(crate) rate: f32,
    decay: f32,
    dt: f32,
}

impl Step {
    /// Em `halflife` segundos uma mola parada percorre metade do caminho.
    pub fn new(halflife: f32, dt: f32) -> Self {
        // Raiz de (1 + z)·e⁻ᶻ = 1/2.
        let rate = 1.678_347 / halflife.max(1e-3);
        Self {
            rate,
            decay: (-rate * dt).exp(),
            dt,
        }
    }
}

impl<T: Copy + Add<Output = T> + Sub<Output = T> + Mul<f32, Output = T>> Spring<T> {
    pub fn follow(&mut self, goal: T, step: Step) {
        let gap = self.at - goal;
        let push = self.speed + gap * step.rate;
        self.at = goal + (gap + push * step.dt) * step.decay;
        self.speed = (self.speed - push * (step.rate * step.dt)) * step.decay;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn half_the_way_in_one_halflife_at_any_frame_rate() {
        for steps in [1, 3, 50] {
            let mut spring = Spring { at: 1., speed: 0. };
            for _ in 0..steps {
                spring.follow(3., Step::new(0.2, 0.2 / steps as f32));
            }
            assert!((spring.at - 2_f32).abs() < 1e-4, "{steps}: {}", spring.at);
        }
    }
}
