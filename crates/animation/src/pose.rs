use crate::{Skeleton, Transform, transform::nlerp};
use glam::Quat;

/// Leva `pose` em direção a `other`. Peso 1 troca a pose inteira.
pub fn blend(pose: &mut [Transform], other: &[Transform], weight: f32) {
    for (pose, &other) in pose.iter_mut().zip(other) {
        *pose = pose.lerp(other, weight);
    }
}

/// Mesma mistura, com o peso de cada junta multiplicado pela máscara.
pub fn blend_masked(pose: &mut [Transform], other: &[Transform], mask: &[f32], weight: f32) {
    for ((pose, &other), &part) in pose.iter_mut().zip(other).zip(mask) {
        if part * weight > 0. {
            *pose = pose.lerp(other, part * weight);
        }
    }
}

/// Soma uma diferença, como a que um clipe aditivo produz.
pub fn add_masked(pose: &mut [Transform], delta: &[Transform], mask: &[f32], weight: f32) {
    for ((pose, delta), &part) in pose.iter_mut().zip(delta).zip(mask) {
        let part = part * weight;
        if part > 0. {
            pose.rotation =
                (pose.rotation * nlerp(Quat::IDENTITY, delta.rotation, part)).normalize();
            pose.translation += delta.translation * part;
        }
    }
}

impl Skeleton {
    /// Peso por junta: cada nome vale para a junta e tudo o que pende dela, e
    /// o nome mais abaixo na hierarquia prevalece. `None` se um nome não existe.
    pub fn mask(&self, weights: &[(&str, f32)]) -> Option<Vec<f32>> {
        let mut set = vec![None; self.len()];
        for (name, weight) in weights {
            set[self.find(name)?] = Some(*weight);
        }
        let mut mask: Vec<f32> = Vec::with_capacity(self.len());
        for (joint, own) in set.into_iter().enumerate() {
            let inherited = self.parent(joint).map_or(0., |parent| mask[parent]);
            mask.push(own.unwrap_or(inherited));
        }
        Some(mask)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::skeleton::NO_PARENT;
    use glam::Vec3;

    fn skeleton() -> Skeleton {
        Skeleton::new(
            ["quadril", "coxa", "peito", "braço", "mão"]
                .map(String::from)
                .to_vec(),
            vec![NO_PARENT, 0, 0, 2, 3],
            vec![Transform::IDENTITY; 5],
        )
        .unwrap()
    }

    #[test]
    fn mask_flows_down_the_hierarchy() {
        let mask = skeleton().mask(&[("peito", 0.5), ("braço", 1.)]).unwrap();
        assert_eq!(mask, [0., 0., 0.5, 1., 1.]);
        assert_eq!(skeleton().mask(&[("rabo", 1.)]), None);
    }

    #[test]
    fn layers_touch_only_the_masked_joints() {
        let skeleton = skeleton();
        let mask = skeleton.mask(&[("peito", 0.5), ("braço", 1.)]).unwrap();
        let mut pose = vec![Transform::IDENTITY; 5];
        let raised = vec![Transform::new(Quat::from_rotation_x(1.), Vec3::Y); 5];
        blend_masked(&mut pose, &raised, &mask, 1.);
        let angles: Vec<f32> = pose.iter().map(|t| t.rotation.to_axis_angle().1).collect();
        for (found, expected) in angles.iter().zip([0., 0., 0.5, 1., 1.]) {
            assert!((found - expected).abs() < 1e-3, "{angles:?}");
        }
        assert_eq!(pose[1], Transform::IDENTITY);
        assert!((pose[2].translation.y - 0.5).abs() < 1e-6);
    }

    #[test]
    fn additive_layer_keeps_the_motion_below_it() {
        let mask = vec![1.; 1];
        let mut pose = vec![Transform::new(Quat::from_rotation_y(0.6), Vec3::Y)];
        let delta = vec![Transform::new(Quat::from_rotation_y(0.4), Vec3::X * 0.2)];
        add_masked(&mut pose, &delta, &mask, 0.5);
        assert!(pose[0].rotation.angle_between(Quat::from_rotation_y(0.8)) < 1e-3);
        assert!(
            pose[0]
                .translation
                .abs_diff_eq(Vec3::new(0.1, 1., 0.), 1e-6)
        );
    }
}
