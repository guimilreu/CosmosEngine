use glam::{Mat4, Vec3};
use std::f32::consts::TAU;

const REFERENCE_ASPECT: f32 = 16.0 / 9.0;
const RADIANS_PER_PIXEL: f32 = 0.002;
const MAX_PITCH: f32 = 89.0_f32.to_radians();
pub const NEAR: f32 = 0.03;
pub const FAR: f32 = 1000.0;
/// Fatia da profundidade reservada às mãos, junto do plano próximo: elas nunca entram
/// na parede.
pub const HELD: f32 = 0.075;

#[derive(Clone, Copy, Debug)]
pub struct Camera {
    /// Posição dos olhos em metros, com Y para cima.
    pub eye: Vec3,
    /// Rotação em radianos, positiva para a direita a partir de -Z.
    pub yaw: f32,
    /// Inclinação em radianos, positiva para cima.
    pub pitch: f32,
    /// Campo de visão horizontal em graus a 16:9, limitado a 60..=110 na projeção.
    pub fov: f32,
    /// Rolagem em radianos, positiva com a cabeça para a direita.
    pub roll: f32,
}

impl Default for Camera {
    fn default() -> Self {
        Self {
            eye: Vec3::new(0.0, 1.65, 2.0),
            yaw: 0.0,
            pitch: 0.0,
            fov: 90.0,
            roll: 0.0,
        }
    }
}

impl Camera {
    /// Aplica o deslocamento relativo do mouse em pixels, com Y para baixo.
    pub fn look(&mut self, dx: f32, dy: f32) {
        self.yaw = (self.yaw + dx * RADIANS_PER_PIXEL) % TAU;
        self.pitch = (self.pitch - dy * RADIANS_PER_PIXEL).clamp(-MAX_PITCH, MAX_PITCH);
    }

    /// Rotação dos eixos da câmera para o mundo.
    pub fn turn(&self) -> Mat4 {
        Mat4::from_rotation_y(-self.yaw)
            * Mat4::from_rotation_x(self.pitch)
            * Mat4::from_rotation_z(-self.roll)
    }

    /// Profundidade e altura do pixel em espaço de câmera. Projeção
    /// retilínea, sem ampliação variável com a inclinação ou a proximidade.
    pub fn lens(&self) -> [f32; 4] {
        let fov = self.fov.clamp(60., 110.);
        [
            HELD,
            NEAR,
            1. - NEAR / FAR,
            (fov.to_radians() * 0.5).tan() * 2. / REFERENCE_ASPECT,
        ]
    }

    /// Transforma coordenadas do mundo para o espaço de recorte do wgpu. A
    /// profundidade é 1 no plano próximo e 0 no distante: a perspectiva aperta os
    /// metros junto do fundo, e perto de zero é onde sobram números para eles.
    pub fn matrix(&self, width: u32, height: u32) -> Mat4 {
        let aspect = width.max(1) as f32 / height.max(1) as f32;
        let horizontal = self.fov.clamp(60.0, 110.0).to_radians();
        let vertical = 2.0 * ((horizontal * 0.5).tan() / REFERENCE_ASPECT).atan();
        let projection = Mat4::perspective_rh(vertical, aspect, FAR, NEAR);
        let view = self.turn().transpose() * Mat4::from_translation(-self.eye);
        projection * view
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_view_maps_depth_to_wgpu_range() {
        let camera = Camera::default();
        let matrix = camera.matrix(1600, 900);
        for (distance, depth) in [(NEAR, 1.0), (FAR, 0.0)] {
            let point = camera.eye - Vec3::Z * distance;
            assert!(
                matrix
                    .project_point3(point)
                    .abs_diff_eq(Vec3::Z * depth, 1e-5)
            );
        }
    }

    #[test]
    fn resize_preserves_vertical_fov() {
        let camera = Camera::default();
        let corner = camera.eye + Vec3::new(16.0, 9.0, -16.0);
        let wide = camera.matrix(1600, 900).project_point3(corner);
        let square = camera.matrix(900, 900).project_point3(corner);
        assert!((wide.x - 1.0).abs() < 1e-5);
        assert!((wide.y - 1.0).abs() < 1e-5);
        assert!((square.y - wide.y).abs() < 1e-5);
        assert!((square.x - REFERENCE_ASPECT).abs() < 1e-5);
        assert!(camera.matrix(0, 0).is_finite());
    }

    #[test]
    fn projection_limits_horizontal_fov() {
        for (fov, limit) in [(0.0, 60.0_f32), (180.0, 110.0_f32)] {
            let camera = Camera {
                fov,
                ..Camera::default()
            };
            let edge = camera.eye + Vec3::new((limit.to_radians() * 0.5).tan(), 0.0, -1.0);
            assert!((camera.matrix(1600, 900).project_point3(edge).x - 1.0).abs() < 1e-5);
        }
    }

    #[test]
    fn mouse_turns_right_and_up_and_limits_pitch() {
        let mut camera = Camera::default();
        let target = camera.eye - Vec3::Z;
        camera.look(100.0, -100.0);
        let previous_center = camera.matrix(1600, 900).project_point3(target);
        assert!(previous_center.x < 0.0 && previous_center.y < 0.0);
        camera.look(0.0, -10000.0);
        assert_eq!(camera.pitch, MAX_PITCH);
        camera.look(0.0, 10000.0);
        assert_eq!(camera.pitch, -MAX_PITCH);
    }

    #[test]
    fn roll_tilts_the_horizon_and_keeps_aim_and_culling() {
        let level = Camera {
            yaw: 0.7,
            pitch: -0.3,
            ..Camera::default()
        };
        let tilted = Camera { roll: 0.3, ..level };
        let view = tilted.matrix(1600, 900);
        let aim = level.eye + level.turn().transform_vector3(Vec3::NEG_Z * 5.);
        assert!(view.project_point3(aim).truncate().length() < 1e-5);
        // Cabeça para a direita: o que estava acima cai para a esquerda.
        let above = aim + level.turn().transform_vector3(Vec3::Y);
        assert!(view.project_point3(above).x < -0.05);
        // O corte por setor usa os planos da matriz e deve seguir a tela.
        for x in [-0.95, 0.95, -1.4, 1.4] {
            for y in [-0.95, 0.95, -1.4, 1.4] {
                let p = view.inverse().project_point3(Vec3::new(x, y, 0.005));
                let mut mesh = crate::mesh::Mesh::default();
                mesh.cuboid(p, Vec3::splat(0.002), 0, 0.);
                let sectors = crate::sectors::partition(&mut mesh, 8.);
                let seen = !crate::sectors::visible(&sectors, view).is_empty();
                assert_eq!(seen, x.abs() < 1. && y.abs() < 1., "{x} {y}");
            }
        }
    }
}

#[test]
fn lens_keeps_aim_and_screen_limits_when_looking_down() {
    for fov in [60., 78., 90., 110.] {
        for pitch in [0., -1.21, -MAX_PITCH] {
            let camera = Camera {
                fov,
                pitch,
                yaw: 0.69,
                ..Default::default()
            };
            let ray = Mat4::from_rotation_y(-camera.yaw) * Mat4::from_rotation_x(pitch);
            let view = camera.matrix(1920, 1080);
            let at = |d| view.project_point3(camera.eye + ray.transform_vector3(Vec3::NEG_Z * d));
            assert!(at(0.04).truncate().length() * 1920. < 0.25 && at(0.04).z < 1.);
            let [_, near, depth, _] = camera.lens();
            // Régua inclinada: à profundidade constante, a distância entre
            // as marcas deve ser idêntica no centro e nas extremidades.
            for (width, height) in [(1920, 1080), (1600, 1000), (2520, 1080)] {
                let lens = camera.matrix(width, height);
                for d in [0.04, 0.23, 0.8, 2.] {
                    let pixel = |i: f32| {
                        let y = (fov.to_radians() * 0.5).tan() * d / REFERENCE_ASPECT;
                        let x = y * width as f32 / height as f32;
                        let offset = Vec3::new(x * i, y * i * 0.83, -d);
                        let ndc = lens.project_point3(camera.eye + ray.transform_vector3(offset));
                        glam::Vec2::new(ndc.x * width as f32, ndc.y * height as f32) * 0.5
                    };
                    let step = pixel(0.1) - pixel(0.);
                    for j in -10..10 {
                        let k = j as f32 * 0.1;
                        assert!((pixel(k + 0.1) - pixel(k) - step).length() < 0.08);
                    }
                }
            }
            // A conta com que occlusion.wgsl e temporal.wgsl voltam à distância.
            for d in [0.04, 0.2, 1., 10., 100.] {
                let back = near / (1. - depth + at(d).z * depth);
                assert!((back - d).abs() < d * 1e-4, "{d} {back}");
            }
        }
    }
}
