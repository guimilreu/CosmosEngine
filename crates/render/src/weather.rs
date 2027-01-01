//! Valores recebidos do quadro compartilhado. A apresentação não avança o relógio.
use glam::{Vec3, vec3};

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Weather {
    /// Minutos do dia, com fração para o movimento do sol.
    pub minute: f32,
    /// Luz exterior em 0..=1. Negativa é a luz fixa de estúdio, com um
    /// bosque pintado no que passa de Z = −8.
    pub daylight: f32,
    /// Intensidade da precipitação em 0..=1.
    pub rain: f32,
    /// Umidade do chão em 0..=1, inclusive depois da chuva.
    pub wet: f32,
}

impl Default for Weather {
    fn default() -> Self {
        Self {
            minute: 840.,
            daylight: -1.,
            rain: 0.,
            wet: 0.,
        }
    }
}

pub struct Sky {
    pub direction: Vec3,
    /// Dia, chuva, água no chão e quanto do sol aparece (negativo com a lua);
    /// cor da luz direta e cor do horizonte, em espaço linear.
    pub colors: [[f32; 4]; 3],
}

impl Weather {
    pub fn sky(self) -> Sky {
        if self.daylight < 0. {
            let mut colors = [[0.; 4]; 3];
            colors[0][0] = -1.;
            return Sky {
                direction: vec3(-0.32, 0.32, -1.).normalize(),
                colors,
            };
        }
        // A cada 1/8 de minuto, a sombra a 10 m se desloca cerca de 5 mm.
        // Evita refazer o mapa a cada quadro por movimentos subpixel.
        let hour = (self.minute.rem_euclid(1440.) * 8.).round() / (8. * 60.);
        let moon = !(6.0..19.0).contains(&hour);
        let arc = if moon {
            (hour - 19.).rem_euclid(24.) / 11.
        } else {
            (hour - 6.) / 13.
        };
        // Arcos com inclinações diferentes. As direções da luz coincidem
        // nos horizontes e o meio-dia deixa a bancada em sombra.
        let angle = arc * std::f32::consts::PI;
        let (up, east) = angle.sin_cos();
        let axis = vec3(0.57, 0., 0.822).normalize();
        let north = Vec3::Y.cross(axis);
        let slope = if moon { 0.52_f32 } else { 1.02 };
        let direction = (axis * if moon { -east } else { east }
            + (Vec3::Y * slope.sin() + north * slope.cos()) * up
            + Vec3::Y * 0.05)
            .normalize();

        let day = ((self.daylight - 0.08) / 0.92).clamp(0., 1.);
        let rain = self.rain.clamp(0., 1.);
        let wet = self.wet.clamp(0., 1.);
        // O sol só avermelha perto do horizonte: a trinta graus já é quase branco.
        let high = ((direction.y - 0.05) * 1.8).clamp(0., 1.);
        let visible = ((direction.y - 0.05) * 4.).clamp(0., 1.);
        let direct = if moon {
            vec3(0.019, 0.037, 0.072) * (1. - day)
        } else {
            // Num dia limpo com cúmulos o sol a pino vale quatro vezes o céu inteiro.
            vec3(1.9, 1.33, 0.65).lerp(vec3(1.98, 1.83, 1.53), high) * day
        } * visible
            // Nuvem de chuva espalha a luz toda: não há disco nem sombra.
            * (1. - (rain / 0.35).min(1.));

        let glow = 4. * day * (1. - day);
        let horizon = vec3(0.044, 0.083, 0.146).lerp(
            vec3(0.99, 0.77, 0.485).lerp(vec3(0.75, 0.85, 0.94), high),
            day,
        ) + vec3(0.34, 0.009, 0.018) * glow;
        let horizon = horizon.lerp(
            vec3(0.031, 0.054, 0.088).lerp(vec3(0.53, 0.62, 0.67), day),
            rain,
        );
        Sky {
            direction,
            colors: [
                [day, rain, wet, if moon { -visible } else { visible }],
                direct.extend(0.).to_array(),
                horizon.extend(0.).to_array(),
            ],
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn clear(minute: f32) -> Weather {
        Weather {
            minute,
            daylight: 1.,
            ..Weather::default()
        }
    }

    #[test]
    fn sun_and_moon_meet_at_horizons_and_midnight() {
        for minute in [360., 1140., 1440.] {
            let left = clear(minute - 0.125).sky().direction;
            let right = clear(minute + 0.125).sky().direction;
            assert!(left.distance(right) < 0.002);
        }
        assert_eq!(clear(0.).sky().direction, clear(1440.).sky().direction);
        assert!(clear(720.).sky().direction.y > 0.8);
        assert!(clear(420.).sky().direction.z > 0.);
        assert!(clear(1060.).sky().direction.z < -0.85);
    }

    #[test]
    fn cloud_cover_softens_shadows_and_water_can_remain() {
        let sun = clear(720.);
        let rain = Weather { rain: 1., ..sun };
        let puddles = Weather { wet: 0.8, ..sun };
        assert!(rain.sky().colors[1][0] < sun.sky().colors[1][0] * 0.1);
        assert_eq!(puddles.sky().colors[0][1..3], [0., 0.8]);
        assert_eq!(puddles.sky().direction, sun.sky().direction);
        assert_eq!(
            Weather::default().sky().direction,
            vec3(-0.32, 0.32, -1.).normalize()
        );
    }
}
