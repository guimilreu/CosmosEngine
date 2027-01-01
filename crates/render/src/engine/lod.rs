//! Escolha do nível de detalhe pelo erro que aparece na tela, com passagem
//! gradual. A placa repete estas contas em `cull.wgsl`, e o teste compara.

use glam::{Mat4, Vec3, Vec4, Vec4Swizzles};

/// Erro aceito, em pixels da imagem final.
pub const TOLERANCE: f32 = 1.;
/// Para simplificar, exige-se folga: sem ela, quem fica parado na divisa troca
/// de nível a cada respiração da câmera.
pub const SLACK: f32 = 0.8;
/// Segundos da passagem de um nível a outro.
pub const FADE: f32 = 0.25;

/// O que a escolha de detalhe precisa saber da câmera.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Lens {
    pub eye: Vec3,
    /// Pixels que um metro ocupa a um metro de distância.
    pub scale: f32,
    /// Quantas vezes o erro aceito o cenário parado pode mostrar. Quem se mexe e o mato
    /// alto, uma.
    pub slack: f32,
    /// Metros até onde a relva rasteira aparece.
    pub lawn: f32,
}

impl Lens {
    pub fn new(eye: Vec3, vertical_fov: f32, height: f32) -> Self {
        Self {
            eye,
            scale: 0.5 * height / (0.5 * vertical_fov).tan(),
            slack: 1.,
            lawn: f32::MAX,
        }
    }

    /// Tamanho na tela de um metro no ponto mais próximo da esfera.
    pub fn pixels_per_meter(&self, center: Vec3, radius: f32) -> f32 {
        self.scale / (self.eye.distance(center) - radius).max(0.1)
    }
}

/// Nível mais simples cujo erro não se vê. `errors` cresce do primeiro ao
/// último, e o primeiro é sempre aceito. `pixels` é o que uma unidade da malha
/// ocupa na tela.
pub fn choose(errors: &[f32], pixels: f32, current: usize) -> usize {
    let mut chosen = 0;
    for (level, error) in errors.iter().enumerate().skip(1) {
        let limit = if level > current {
            TOLERANCE * SLACK
        } else {
            TOLERANCE
        };
        if error * pixels > limit {
            break;
        }
        chosen = level;
    }
    chosen
}

/// Quanto do ponto de um mapa de sombra o desvio de um nível pode ocupar.
pub const BLUR: f32 = 0.7;

/// Nível para um mapa de sombra: o da câmera, ou um mais simples se o desvio dele cabe
/// em `soft`, na medida da malha.
pub fn blurred(errors: &[f32], soft: f32, current: usize) -> usize {
    let fit = errors.iter().skip(1).take_while(|error| **error <= soft);
    fit.count().max(current)
}

/// Nível em cena e o que está saindo. O valor inicial é o de quem acabou de
/// chegar: assume o nível certo de uma vez, sem passagem.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Level {
    pub current: usize,
    pub previous: usize,
    /// De 0, recém-trocado, a 1, acomodado.
    pub progress: f32,
}

impl Level {
    pub fn settled(level: usize) -> Self {
        Self {
            current: level,
            previous: level,
            progress: 1.,
        }
    }

    /// Uma troca só começa depois que a anterior termina.
    pub fn update(&mut self, errors: &[f32], pixels: f32, dt: f32) {
        if *self == Self::default() {
            *self = Self::settled(choose(errors, pixels, usize::MAX));
            return;
        }
        self.progress = (self.progress + dt / FADE).min(1.);
        if self.progress < 1. {
            return;
        }
        self.previous = self.current;
        let wanted = choose(errors, pixels, self.current);
        if wanted != self.current {
            self.current = wanted;
            self.progress = 0.;
        }
    }

    /// Níveis a desenhar, com o valor de `fade_of` em `geometry.wgsl`.
    pub fn shown(&self) -> impl Iterator<Item = (usize, i8)> + use<> {
        let steps = (self.progress * 127.).round() as i8;
        let fading = self.progress < 1.;
        let entering = (self.current, if fading { steps } else { 127 });
        let leaving = fading.then_some((self.previous, steps - 127));
        // Nas pontas da passagem um dos dois não tem nenhum pixel.
        [Some(entering), leaving]
            .into_iter()
            .flatten()
            .filter(|level| level.1 != 0)
    }
}

/// Planos que limitam o que uma matriz de projeção enxerga, virados para
/// dentro. Vale para câmera e para mapa de sombra, com profundidade de 0 a 1.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Frustum(pub [Vec4; 6]);

impl Frustum {
    pub fn new(matrix: Mat4) -> Self {
        let [x, y, z, w] = [0, 1, 2, 3].map(|i| matrix.row(i));
        Self([w + x, w - x, w + y, w - y, z, w - z].map(|p| p / p.xyz().length().max(1e-12)))
    }

    pub fn sees(&self, center: Vec3, radius: f32) -> bool {
        let at = center.extend(1.);
        self.0.iter().all(|plane| plane.dot(at) > -radius)
    }

    /// Se alguma parte de uma caixa alinhada aos eixos pode aparecer.
    pub fn reaches(&self, low: Vec3, high: Vec3) -> bool {
        let (at, half) = (((low + high) * 0.5).extend(1.), (high - low) * 0.5);
        let inside = |plane: &Vec4| plane.dot(at) + plane.xyz().abs().dot(half) > 0.;
        self.0.iter().all(inside)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const ERRORS: [f32; 4] = [0., 0.001, 0.004, 0.02];

    #[test]
    fn detail_follows_the_size_on_screen() {
        // 1080 linhas com 60°: um metro a dez metros ocupa 93,5 pixels.
        let lens = Lens::new(Vec3::ZERO, 60_f32.to_radians(), 1080.);
        let at = |distance: f32| lens.pixels_per_meter(Vec3::NEG_Z * (distance + 1.), 1.);
        assert!((at(10.) - 93.53).abs() < 0.01);
        // 1 mm passa de 1 pixel aquém de 0,935 m.
        assert_eq!(choose(&ERRORS, at(0.9), 0), 0);
        assert_eq!(choose(&ERRORS, at(1.3), 0), 1);
        assert_eq!(choose(&ERRORS, at(10.), 0), 2);
        assert_eq!(choose(&ERRORS, at(50.), 0), 3);
        // Dentro da esfera vale o máximo de detalhe, e não uma divisão por zero.
        assert_eq!(choose(&ERRORS, lens.pixels_per_meter(Vec3::ZERO, 5.), 3), 0);
    }

    #[test]
    fn standing_on_the_edge_does_not_flicker() {
        let edge = TOLERANCE / ERRORS[1];
        let mut level = Level::settled(0);
        let mut changes = 0;
        for i in 0..600 {
            let before = level.current;
            let sway = 1. + 0.1 * (i as f32 * 0.3).sin();
            level.update(&ERRORS, edge * 0.9 * sway, 1. / 60.);
            changes += usize::from(level.current != before);
        }
        assert!(changes <= 1, "{changes}");
    }

    #[test]
    fn who_arrives_takes_the_right_level_at_once() {
        let mut level = Level::default();
        level.update(&ERRORS, 300., 0.01);
        assert_eq!(level, Level::settled(1));
    }

    #[test]
    fn both_levels_together_always_cover_every_pixel() {
        let mut level = Level::settled(0);
        level.update(&ERRORS, 300., 0.01);
        assert_eq!((level.previous, level.current), (0, 1));
        let rank = |x: u32, y: u32| {
            let m = x ^ y;
            (m & 1) << 3 | (y & 1) << 2 | (m & 2) | (y & 2) >> 1
        };
        for _ in 0..40 {
            for pixel in 0..16 {
                let threshold = (rank(pixel % 4, pixel / 4) as f32 + 0.5) / 16.;
                let drawn = |fade: i8| {
                    let fade = f32::from(fade) / 127.;
                    if fade < 0. {
                        threshold >= 1. + fade
                    } else {
                        threshold < fade
                    }
                };
                let count = level.shown().filter(|&(_, fade)| drawn(fade)).count();
                assert_eq!(count, 1, "{level:?}");
            }
            level.update(&ERRORS, 300., 0.01);
        }
        assert_eq!(level, Level::settled(1));
        assert_eq!(level.shown().collect::<Vec<_>>(), [(1, 127)]);
    }

    #[test]
    fn a_frustum_keeps_what_the_projection_keeps() {
        let eye = Vec3::new(3., 2., 5.);
        let view = Mat4::look_at_rh(eye, Vec3::new(0., 1., -4.), Vec3::Y);
        for projection in [
            Mat4::perspective_rh(1., 1.7, 0.1, 60.),
            Mat4::orthographic_rh(-8., 8., -5., 5., 0.1, 60.),
        ] {
            let matrix = projection * view;
            let frustum = Frustum::new(matrix);
            let (mut inside, mut outside) = (0, 0);
            let back = matrix.inverse();
            for i in 0..4000 {
                // Espalhados por um volume 50% maior que o que se vê.
                let i = i as f32;
                let spot = Vec3::new((i * 0.7).sin() * 1.5, (i * 1.1).sin() * 1.5, 0.);
                let point = back.project_point3(spot + Vec3::Z * (0.5 + 0.7 * (i * 1.7).sin()));
                let clip = matrix * point.extend(1.);
                let drawn = clip.w > 0.
                    && clip.x.abs() < clip.w
                    && clip.y.abs() < clip.w
                    && (0. ..clip.w).contains(&clip.z);
                assert_eq!(frustum.sees(point, 0.), drawn, "{point}");
                // Uma esfera que chega até um ponto visível também se vê.
                assert!(!drawn || frustum.sees(point + Vec3::X * 2., 2.001));
                *(if drawn { &mut inside } else { &mut outside }) += 1;
            }
            assert!(inside > 100 && outside > 100, "{inside} {outside}");
        }
    }
}
