use glam::{Affine3A, Mat3, Quat, Vec3};
use std::ops::Mul;

/// Rotação, translação e escala uniforme. A escala por eixo ficou de fora
/// porque não se fecha na composição: dois ossos em sequência gerariam
/// cisalhamento, que nenhuma pose consegue guardar.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Transform {
    pub rotation: Quat,
    pub translation: Vec3,
    pub scale: f32,
}

impl Default for Transform {
    fn default() -> Self {
        Self::IDENTITY
    }
}

impl Transform {
    pub const IDENTITY: Self = Self {
        rotation: Quat::IDENTITY,
        translation: Vec3::ZERO,
        scale: 1.,
    };

    pub fn new(rotation: Quat, translation: Vec3) -> Self {
        Self {
            rotation,
            translation,
            scale: 1.,
        }
    }

    pub fn point(self, p: Vec3) -> Vec3 {
        self.translation + self.rotation * (p * self.scale)
    }

    pub fn inverse(self) -> Self {
        let rotation = self.rotation.conjugate();
        let scale = 1. / self.scale;
        Self {
            rotation,
            translation: rotation * (self.translation * -scale),
            scale,
        }
    }

    /// Mistura pelo arco menor. Entre amostras vizinhas de um clipe o desvio
    /// em relação ao arco exato é menor que o erro da própria captura.
    pub fn lerp(self, to: Self, t: f32) -> Self {
        Self {
            rotation: nlerp(self.rotation, to.rotation, t),
            translation: self.translation.lerp(to.translation, t),
            scale: self.scale + (to.scale - self.scale) * t,
        }
    }

    pub fn affine(self) -> Affine3A {
        Affine3A::from_scale_rotation_translation(
            Vec3::splat(self.scale),
            self.rotation,
            self.translation,
        )
    }

    /// `None` se a matriz espelha, cisalha, achata ou escala os eixos de modo
    /// desigual além de `tolerance`.
    pub fn from_affine(m: Affine3A, tolerance: f32) -> Option<Self> {
        let linear = Mat3::from(m.matrix3);
        let scale = linear.determinant().cbrt();
        if !m.is_finite() || scale <= 1e-6 {
            return None;
        }
        let linear = linear * (1. / scale);
        let skew = linear.transpose() * linear - Mat3::IDENTITY;
        if skew
            .to_cols_array()
            .iter()
            .any(|e| e.abs() > 2. * tolerance)
        {
            return None;
        }
        Some(Self {
            rotation: Quat::from_mat3(&linear).normalize(),
            translation: m.translation.into(),
            scale,
        })
    }

    /// Finito e em tamanho de coisa do mundo: valores enormes estouram adiante,
    /// na conta de quem usa.
    pub fn is_valid(self) -> bool {
        self.translation.abs().cmplt(Vec3::splat(1e6)).all()
            && (1e-6..1e6).contains(&self.scale)
            && (self.rotation.length_squared() - 1.).abs() < 1e-3
    }
}

impl Mul for Transform {
    type Output = Self;
    fn mul(self, child: Self) -> Self {
        Self {
            rotation: self.rotation * child.rotation,
            translation: self.point(child.translation),
            scale: self.scale * child.scale,
        }
    }
}

pub(crate) fn nlerp(a: Quat, b: Quat, t: f32) -> Quat {
    let b = if a.dot(b) < 0. { -b } else { b };
    (a * (1. - t) + b * t).normalize()
}

/// Rotação como vetor de eixo vezes ângulo, sempre pelo arco menor.
pub(crate) fn turn(q: Quat) -> Vec3 {
    let q = if q.w < 0. { -q } else { q };
    let v = q.xyz();
    let sin = v.length();
    if sin < 1e-6 {
        return v * 2.;
    }
    v * (2. * sin.atan2(q.w) / sin)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f32::consts::{FRAC_1_SQRT_2, FRAC_PI_2, PI};

    #[test]
    fn composition_matches_hand_computed_values() {
        // Ombro girado 90° em Z, com o dobro do tamanho, e cotovelo a 1 m em X.
        let shoulder = Transform {
            rotation: Quat::from_rotation_z(FRAC_PI_2),
            translation: Vec3::new(0., 1., 0.),
            scale: 2.,
        };
        let elbow = Transform::new(Quat::from_rotation_z(FRAC_PI_2), Vec3::X);
        let world = shoulder * elbow;
        assert!(world.translation.abs_diff_eq(Vec3::new(0., 3., 0.), 1e-6));
        assert!(
            world
                .point(Vec3::X)
                .abs_diff_eq(Vec3::new(-2., 3., 0.), 1e-6)
        );
        let q = shoulder.rotation;
        assert!(
            (q.z - FRAC_1_SQRT_2).abs() < 1e-6 && (q.w - FRAC_1_SQRT_2).abs() < 1e-6,
            "{q}"
        );
    }

    #[test]
    fn composition_agrees_with_matrices_and_inverse_undoes_it() {
        let a = Transform {
            rotation: Quat::from_euler(glam::EulerRot::XYZ, 0.3, -1.2, 2.2),
            translation: Vec3::new(3., -2., 0.7),
            scale: 0.4,
        };
        let b = Transform {
            rotation: Quat::from_euler(glam::EulerRot::XYZ, -2.9, 0.1, 0.4),
            translation: Vec3::new(-0.1, 5., 2.),
            scale: 1.7,
        };
        let p = Vec3::new(0.2, -0.6, 0.9);
        let matrices = (a.affine() * b.affine()).transform_point3(p);
        assert!((a * b).point(p).abs_diff_eq(matrices, 1e-5));
        assert!((a.inverse() * a).point(p).abs_diff_eq(p, 1e-5));
        let back = Transform::from_affine(a.affine(), 1e-3).unwrap();
        assert!(back.point(p).abs_diff_eq(a.point(p), 1e-5));
    }

    #[test]
    fn matrices_that_no_pose_can_hold_are_refused() {
        let uneven = Affine3A::from_scale(Vec3::new(1., 1.2, 1.));
        let mirrored = Affine3A::from_scale(Vec3::new(-1., 1., 1.));
        let flat = Affine3A::from_scale(Vec3::new(1., 0., 1.));
        for m in [uneven, mirrored, flat] {
            assert_eq!(Transform::from_affine(m, 1e-3), None);
        }
    }

    #[test]
    fn blending_takes_the_short_way_around() {
        let a = Quat::from_rotation_y(0.2);
        let b = -Quat::from_rotation_y(0.4);
        let middle = nlerp(a, b, 0.5);
        assert!(middle.angle_between(Quat::from_rotation_y(0.3)) < 1e-3);
        let axis = Vec3::new(1., 2., -2.) / 3.;
        for angle in [0., 1e-7, 0.01, 1.5, PI - 1e-3] {
            let v = turn(-Quat::from_axis_angle(axis, angle));
            assert!(v.abs_diff_eq(axis * angle, 2e-4), "{angle}: {v}");
        }
        // Acima de meia volta o vetor aponta para o lado oposto.
        let v = turn(Quat::from_axis_angle(axis, PI + 0.5));
        assert!(v.abs_diff_eq(-axis * (PI - 0.5), 1e-4));
    }
}
