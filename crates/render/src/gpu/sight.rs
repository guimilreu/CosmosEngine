//! Que pedaço de um mapa de sombra cai na tela. O resto do mapa ninguém lê, e desenhá-lo
//! era metade do custo dele.

use crate::Camera;
use glam::{DVec2, DVec3, Mat3, Mat4, UVec2, Vec2, Vec3, Vec4, Vec4Swizzles, vec2, vec3, vec4};
use wgpu::RenderPass;

/// Metros. O que a precisão da câmera e do mapa pode errar numa quina.
const SLACK: f64 = 1e-3;

/// O que a câmera vê, como os mapas precisam saber.
#[derive(Clone, Copy, Debug)]
pub(super) struct Sight {
    pub eye: Vec3,
    turn: Mat3,
    /// Meia abertura em radianos, na horizontal e na vertical.
    half: Vec2,
}

impl Sight {
    pub fn new(camera: &Camera, width: u32, height: u32) -> Self {
        let [.., tall] = camera.lens();
        let aspect = width.max(1) as f32 / height.max(1) as f32;
        let half = vec2(tall * aspect, tall) * 0.5;
        Self {
            eye: camera.eye,
            turn: Mat3::from_mat4(camera.turn()),
            half: vec2(half.x.atan(), half.y.atan()),
        }
    }

    /// Pedaço de um mapa com `side` pontos de lado em que a câmera, virando até `spare`
    /// radianos, pode ler alguma coisa. `pad` são os pontos em volta de cada leitura, e
    /// `rise`, as alturas entre as quais há o que ver.
    pub fn window(
        &self,
        map: Mat4,
        side: u32,
        spare: f32,
        pad: f32,
        rise: [f32; 2],
    ) -> Option<Window> {
        let [(sx, cx), (sy, cy)] =
            [self.half.x, self.half.y].map(|h| (h + spare).min(1.5).sin_cos());
        // O que se lê do mapa está dentro dos quatro lados da vista, entre as duas alturas e
        // dentro da caixa do próprio mapa.
        let [left, right, low, high] = [
            vec3(cx, 0., -sx),
            vec3(-cx, 0., -sx),
            vec3(0., cy, -sy),
            vec3(0., -cy, -sy),
        ]
        .map(|inward| {
            let inward = self.turn * inward;
            inward.extend(-inward.dot(self.eye))
        });
        let [x, y, z, w] = [0, 1, 2, 3].map(|row| map.row(row));
        let walls = [
            left,
            right,
            low,
            high,
            vec4(0., 1., 0., -rise[0]),
            vec4(0., -1., 0., rise[1]),
            w + x,
            w - x,
            w + y,
            w - y,
            z,
            w - z,
        ]
        .map(|wall| {
            let wall = wall.as_dvec4();
            wall / wall.truncate().length()
        });
        let map = map.as_dmat4();
        let (mut low, mut high) = (DVec2::INFINITY, DVec2::NEG_INFINITY);
        for corner in corners(&walls) {
            let at = map * corner.extend(1.);
            let at = at.truncate().truncate() / at.w;
            (low, high) = (low.min(at), high.max(at));
        }
        let place = |x: f64, y: f64| {
            let at = vec2(x as f32, y as f32).clamp(Vec2::NEG_ONE, Vec2::ONE);
            (at * vec2(0.5, -0.5) + 0.5) * side as f32
        };
        let most = Vec2::splat(side as f32);
        (low.x <= high.x).then(|| Window {
            low: (place(low.x, high.y) - pad)
                .floor()
                .max(Vec2::ZERO)
                .as_uvec2(),
            high: (place(high.x, low.y) + pad).ceil().min(most).as_uvec2(),
            side,
        })
    }
}

/// As quinas do sólido que `walls` fecham. A normal de cada parede olha para dentro.
fn corners(walls: &[glam::DVec4]) -> Vec<DVec3> {
    let mut found = Vec::new();
    for (i, a) in walls.iter().enumerate() {
        for (j, b) in walls[..i].iter().enumerate() {
            let edge = a.truncate().cross(b.truncate());
            for c in &walls[..j] {
                let depth = edge.dot(c.truncate());
                if depth.abs() < 1e-9 {
                    continue;
                }
                let away = b.truncate().cross(c.truncate()) * a.w
                    + c.truncate().cross(a.truncate()) * b.w
                    + edge * c.w;
                let at = -away / depth;
                if walls.iter().all(|wall| wall.dot(at.extend(1.)) > -SLACK) {
                    found.push(at);
                }
            }
        }
    }
    found
}

/// Pedaço de um mapa, em pontos dele, do canto de cima à esquerda ao de baixo à direita.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Window {
    low: UVec2,
    high: UVec2,
    side: u32,
}

impl Window {
    pub fn whole(side: u32) -> Self {
        Self {
            low: UVec2::ZERO,
            high: UVec2::splat(side),
            side,
        }
    }

    pub fn side(&self) -> u32 {
        self.side
    }

    pub fn is_whole(&self) -> bool {
        *self == Self::whole(self.side)
    }

    /// Quanto do mapa ele ocupa.
    pub fn share(&self) -> f32 {
        let size = (self.high - self.low).as_vec2() / self.side as f32;
        size.x * size.y
    }

    pub fn holds(&self, other: &Self) -> bool {
        self.side == other.side
            && self.low.cmple(other.low).all()
            && self.high.cmpge(other.high).all()
    }

    /// Meio e metade do tamanho, na projeção do mapa inteiro.
    fn middle(&self) -> [Vec2; 2] {
        let unit = 1. / self.side as f32;
        let (low, high) = (self.low.as_vec2(), self.high.as_vec2());
        let middle = (low + high) * unit - 1.;
        [vec2(middle.x, -middle.y), (high - low) * unit]
    }

    /// A projeção do mapa inteiro, só com este pedaço. Desenhada por `open`, cada ponto cai
    /// onde cairia no mapa inteiro.
    pub fn crop(&self, map: Mat4) -> Mat4 {
        let [middle, half] = self.middle();
        let (scale, shift) = (half.recip(), -middle / half);
        Mat4::from_cols(
            vec4(scale.x, 0., 0., 0.),
            vec4(0., scale.y, 0., 0.),
            Vec4::Z,
            vec4(shift.x, shift.y, 0., 1.),
        ) * map
    }

    /// Leva um retângulo da projeção de `crop` à do mapa inteiro, sem sair do pedaço. Dá um
    /// ponto de folga, e nada se ele cai fora.
    pub fn spread(&self, spot: Vec4) -> Option<Vec4> {
        let [middle, half] = self.middle();
        let unit = 2. / self.side as f32;
        let low = middle + spot.xy().max(Vec2::NEG_ONE) * half - unit;
        let high = middle + spot.zw().min(Vec2::ONE) * half + unit;
        let inside = spot.xy().cmple(Vec2::ONE).all() && spot.zw().cmpge(Vec2::NEG_ONE).all();
        inside.then(|| vec4(low.x, low.y, high.x, high.y))
    }

    /// Só este pedaço da folha se desenha a partir daqui.
    pub fn open(&self, pass: &mut RenderPass<'_>) {
        let size = self.high - self.low;
        let [x, y, width, height] = [self.low.x, self.low.y, size.x, size.y].map(|v| v as f32);
        pass.set_viewport(x, y, width, height, 0., 1.);
        // O recorte da vista não promete parar na borda do pedaço.
        pass.set_scissor_rect(self.low.x, self.low.y, size.x, size.y);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::Vec3Swizzles;

    fn maps() -> Vec<Mat4> {
        let at = Vec3::new(-3., 1.7, 12.);
        let sun = |way: Vec3| {
            Mat4::orthographic_rh(-22., 22., -22., 22., 0., 400.)
                * Mat4::look_at_rh(way.normalize() * 200., Vec3::ZERO, Vec3::Y)
                * Mat4::from_translation(-at)
        };
        let lamp = |from: Vec3, way: Vec3| {
            Mat4::perspective_rh(1.43, 1., 0.12, 32.)
                * Mat4::look_to_rh(at + from, way.normalize(), Vec3::Y)
        };
        vec![
            sun(Vec3::new(-0.32, 0.32, -1.)),
            sun(Vec3::new(0.6, 0.9, 0.2)),
            lamp(Vec3::new(0.2, -0.13, -0.5), Vec3::new(0.1, 0.05, -1.)),
            // De frente para quem olha, e de lado.
            lamp(Vec3::new(1., 0., -9.), Vec3::new(-0.1, 0., 1.)),
            lamp(Vec3::new(-7., 0.4, -5.), Vec3::new(1., -0.1, 0.2)),
        ]
    }

    fn cameras() -> impl Iterator<Item = Camera> {
        (0..48).map(|i| {
            let i = i as f32;
            Camera {
                eye: Vec3::new(-3. + (i * 0.9).sin(), 1.7, 12. + (i * 1.3).cos()),
                yaw: i * 0.41,
                pitch: (i * 0.77).sin() * 1.4,
                fov: 78.,
                roll: (i * 0.3).sin() * 0.1,
            }
        })
    }

    #[test]
    fn nothing_on_the_screen_falls_outside_the_window() {
        let (mut inside, mut spared) = (0, 0.);
        let slabs = [[-1e3, 1e3], [-0.5, 9.], [2.5, 6.]];
        for ((camera, map), rise) in cameras()
            .flat_map(|c| maps().into_iter().map(move |m| (c, m)))
            .flat_map(|pair| slabs.map(|rise| (pair, rise)))
        {
            let sight = Sight::new(&camera, 1920, 1080);
            let back = camera.matrix(1920, 1080).inverse();
            let window = sight.window(map, 2048, 0., 0., rise);
            spared += 1. - window.map_or(0., |window| window.share());
            for i in 0..3000 {
                let i = i as f32;
                let spot = vec2((i * 0.7).sin(), (i * 1.1).sin());
                let edge = back.project_point3(spot.extend(0.5));
                let way = (edge - camera.eye).normalize();
                let at = camera.eye + way * 0.2 * 1.0025_f32.powf(i);
                let p = map * at.extend(1.);
                let q = p.xyz() / p.w;
                if p.w < 0.13
                    || q.xy().abs().max_element() > 1.
                    || !(0. ..=1.).contains(&q.z)
                    || !(rise[0]..=rise[1]).contains(&at.y)
                {
                    continue;
                }
                inside += 1;
                let at = (q.xy() * vec2(0.5, -0.5) + 0.5) * 2048.;
                let window = window.expect("há o que ver no mapa");
                let (low, high) = (window.low.as_vec2() - 0.01, window.high.as_vec2() + 0.01);
                assert!(
                    at.cmpge(low).all() && at.cmple(high).all(),
                    "{at} {window:?}"
                );
            }
        }
        assert!(inside > 100_000, "{inside}");
        // Em média, mais da metade de cada mapa fica fora da tela.
        assert!(spared > 3. * 48. * 5. / 2., "{spared}");
    }

    #[test]
    fn a_window_draws_each_point_where_the_whole_map_would() {
        for (camera, map) in cameras().flat_map(|c| maps().into_iter().map(move |m| (c, m))) {
            let sight = Sight::new(&camera, 1920, 1080);
            let rise = [-0.5, 12.];
            let Some(window) = sight.window(map, 1024, 0.2, 16., rise) else {
                continue;
            };
            let wider = sight.window(map, 1024, 0.5, 20., rise).unwrap();
            assert!(wider.holds(&window), "{wider:?} {window:?}");
            let crop = window.crop(map);
            let size = (window.high - window.low).as_vec2();
            for i in 0..40 {
                let i = i as f32;
                let way = Vec3::new((i * 0.7).sin(), (i * 1.7).sin(), (i * 2.3).cos());
                let p = (camera.eye + way * 9.).extend(1.);
                let (whole, part) = (map * p, crop * p);
                if whole.w < 0.2 {
                    continue;
                }
                let at = (whole.xy() / whole.w * vec2(0.5, -0.5) + 0.5) * 1024.;
                let here = (part.xy() / part.w * vec2(0.5, -0.5) + 0.5) * size;
                let here = here + window.low.as_vec2();
                let slack = 1e-3 * (1. + at.length() / 1024.);
                assert!(at.abs_diff_eq(here, slack), "{at} {here}");
                assert!((whole.z / whole.w - part.z / part.w).abs() < 1e-6);
            }
        }
    }

    #[test]
    fn a_spot_goes_back_to_the_whole_map() {
        let window = Window {
            low: UVec2::new(256, 0),
            high: UVec2::new(768, 1024),
            side: 1024,
        };
        let full = window.spread(vec4(-3., -1., 1., 5.)).unwrap();
        let unit = 2. / 1024.;
        let wanted = vec4(-0.5 - unit, -1. - unit, 0.5 + unit, 1. + unit);
        assert!(full.abs_diff_eq(wanted, 1e-5), "{full}");
        assert_eq!(window.spread(vec4(1.2, 0., 1.4, 0.1)), None);
    }
}
