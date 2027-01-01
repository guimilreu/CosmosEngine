//! Pose de repouso dos corpos. Um movimento guarda o giro de cada junta a partir
//! dela, e por isso só serve a corpos ligados na mesma pose: um em T e outro com
//! os braços baixos, com os mesmos ossos, dariam braços abertos num dos dois.

use super::{ConvertError, Draft, Scene, cook::smooth_normals};
use cosmos_animation::{Part, Role, Skeleton, Transform, role};
use glam::{Affine3A, Quat, Vec3};

/// Diferença de repouso que ainda não muda o movimento, em radianos.
const SAME_REST: f32 = 0.26;
/// Parcela da pele com a normal virada que denuncia um arquivo com defeito.
const WRONG_NORMALS: f32 = 0.03;

/// Leva os braços de um corpo ao repouso de outro com os mesmos ossos, com a
/// pele junto. Proporções, pernas e rosto continuam os dele.
pub fn adopt(scene: &mut Scene, like: &Skeleton) -> Result<(), ConvertError> {
    let own = scene
        .skeleton
        .as_ref()
        .filter(|own| own.signature() == like.signature())
        .ok_or_else(|| ConvertError::new("o repouso pedido é de outros ossos"))?;
    let mut rest = own.rest().to_vec();
    let mut arm = vec![false; own.len()];
    for joint in 0..own.len() {
        arm[joint] = is_arm(&own.names()[joint]) || own.parent(joint).is_some_and(|p| arm[p]);
        if arm[joint] {
            rest[joint].rotation = like.rest()[joint].rotation;
        }
    }
    let adopted = Skeleton::new(own.names().to_vec(), own.parents().to_vec(), rest)?;
    let mut model = vec![Transform::IDENTITY; adopted.len()];
    adopted.to_model(adopted.rest(), &mut model);
    for draft in &mut scene.meshes {
        rebind(draft, &model);
    }
    scene.skeleton = Some(adopted);
    Ok(())
}

fn is_arm(name: &str) -> bool {
    use Part::*;
    let Some(Role::Limb(_, part)) = role(name) else {
        return false;
    };
    matches!(part, Shoulder | UpperArm | LowerArm | Hand | Finger(..))
}

/// A pose passa a ser a de ligação: os vértices vão para onde ela os leva.
fn rebind(draft: &mut Draft, model: &[Transform]) {
    let moves: Vec<Affine3A> = draft
        .palette
        .iter()
        .map(|(joint, inverse)| model[usize::from(*joint)].affine() * *inverse)
        .collect();
    for (vertex, weights) in draft.weights.iter().enumerate() {
        let total: f32 = weights.iter().map(|w| w.1).sum();
        let (mut place, mut normal) = (Vec3::ZERO, Vec3::ZERO);
        for &(slot, weight) in weights {
            let shift = moves[usize::from(slot)];
            place += shift.transform_point3(draft.positions[vertex]) * (weight / total);
            if let Some(old) = draft.normals.get(vertex) {
                normal += shift.transform_vector3(*old) * weight;
            }
        }
        draft.positions[vertex] = place;
        if let Some(old) = draft.normals.get_mut(vertex) {
            *old = normal.normalize_or(*old);
        }
    }
    for (joint, inverse) in &mut draft.palette {
        *inverse = model[usize::from(*joint)].affine().inverse();
    }
}

/// Junta em que o repouso de dois corpos mais difere, se difere demais para
/// dividirem movimentos. O rosto fica de fora: cada um tem o seu.
pub fn mismatch(a: &Skeleton, b: &Skeleton) -> Option<(String, f32)> {
    let counts = |name: &str| {
        let part = role(name);
        !matches!(part, None | Some(Role::Limb(_, Part::Finger(..))))
    };
    let gap = |(a, b): (&Transform, &Transform)| {
        let turn: Quat = a.rotation.conjugate() * b.rotation;
        2. * turn.xyz().length().atan2(turn.w.abs())
    };
    let gaps = a.names().iter().zip(a.rest().iter().zip(b.rest()).map(gap));
    let worst = gaps
        .filter(|(name, _)| counts(name))
        .max_by(|a, b| a.1.total_cmp(&b.1))?;
    (worst.1 > SAME_REST).then(|| (worst.0.clone(), worst.1))
}

/// Descarta as normais que contradizem a superfície, para `cook` refazê-las. Um
/// corpo exportado no meio de um passo pode trazer as da pose, e não as da
/// ligação. Devolve se descartou.
pub fn mend_normals(draft: &mut Draft) -> bool {
    if draft.normals.is_empty() {
        return false;
    }
    let indices: Vec<u32> = draft.parts.iter().flat_map(|p| &p.1).copied().collect();
    let surface = smooth_normals(&draft.positions, &indices);
    let turned = |(a, b): (&Vec3, &[f32; 3])| a.dot(Vec3::from(*b)) < 0.;
    let wrong = draft.normals.iter().zip(&surface).filter(|&p| turned(p));
    if (wrong.count() as f32) < WRONG_NORMALS * draft.normals.len() as f32 {
        return false;
    }
    draft.normals.clear();
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use cosmos_animation::NO_PARENT;

    /// Tronco e um braço de 0,3 + 0,3 m no eixo X, com o repouso dado no ombro.
    fn body(shoulder: f32) -> Scene {
        let bone = |turn: f32, x: f32, y: f32| {
            Transform::new(Quat::from_rotation_z(turn), Vec3::new(x, y, 0.))
        };
        let names = ["spine", "upperarm_l", "lowerarm_l"].map(String::from);
        let skeleton = Skeleton::new(
            names.to_vec(),
            vec![NO_PARENT, 0, 1],
            vec![
                bone(0., 0., 1.4),
                bone(shoulder, 0.2, 0.),
                bone(0., 0.3, 0.),
            ],
        )
        .unwrap();
        let mut model = vec![Transform::IDENTITY; 3];
        skeleton.to_model(skeleton.rest(), &mut model);
        // Um ponto no peito e outro na ponta do antebraço, com a normal para cima
        // do braço.
        let tip = model[2];
        Scene {
            meshes: vec![Draft {
                positions: vec![Vec3::new(0., 1.5, 0.1), tip.point(Vec3::X * 0.3)],
                normals: vec![Vec3::Z, tip.rotation * Vec3::Y],
                weights: vec![vec![(0, 1.)], vec![(1, 2.)]],
                palette: vec![
                    (0, model[0].affine().inverse()),
                    (2, model[2].affine().inverse()),
                ],
                ..Default::default()
            }],
            skeleton: Some(skeleton),
            ..Default::default()
        }
    }

    #[test]
    fn a_body_in_t_takes_the_rest_of_one_with_the_arms_down() {
        let (mut open, down) = (body(0.), body(-0.8));
        let like = down.skeleton.as_ref().unwrap();
        let (joint, angle) = mismatch(open.skeleton.as_ref().unwrap(), like).unwrap();
        assert_eq!(joint, "upperarm_l");
        assert!((angle - 0.8).abs() < 1e-4);

        adopt(&mut open, like).unwrap();
        assert_eq!(mismatch(open.skeleton.as_ref().unwrap(), like), None);
        let (open, down) = (&open.meshes[0], &down.meshes[0]);
        for i in 0..2 {
            assert!(open.positions[i].distance(down.positions[i]) < 1e-5);
            assert!(open.normals[i].distance(down.normals[i]) < 1e-5);
        }
        // A pele em repouso não se mexe com a nova ligação.
        let still = open.palette[1].1 * down.palette[1].1.inverse();
        assert!(still.abs_diff_eq(Affine3A::IDENTITY, 1e-5));
    }

    #[test]
    fn a_rest_of_other_bones_is_refused() {
        let mut body = body(0.);
        let bone = vec![Transform::IDENTITY];
        let other = Skeleton::new(vec!["x".into()], vec![NO_PARENT], bone).unwrap();
        assert!(adopt(&mut body, &other).is_err());
    }

    #[test]
    fn normals_of_another_pose_are_dropped_and_good_ones_kept() {
        let (positions, _, indices) = crate::convert::simplify::tests::sphere(20);
        let positions: Vec<Vec3> = positions.into_iter().map(Vec3::from).collect();
        let mut draft = Draft {
            normals: positions.clone(),
            positions,
            parts: vec![(0, indices)],
            ..Default::default()
        };
        assert!(!mend_normals(&mut draft));
        for normal in draft.normals.iter_mut().step_by(12) {
            *normal = -*normal;
        }
        assert!(mend_normals(&mut draft));
        assert!(draft.normals.is_empty());
    }
}
