//! O que os importadores de arquivo têm em comum: transformar uma árvore de nós
//! com escala, matrizes de pose e quadros de animação no esqueleto do jogo.

use super::{Capture, ConvertError};
use cosmos_animation::{NO_PARENT, Skeleton, Transform};
use glam::{Affine3A, Mat3, Vec3};
use std::collections::HashSet;

/// Matriz de um osso sem a escala, que fica nos vértices. Escala desigual ou
/// espelhada não cabe em um esqueleto.
pub(super) fn bone(matrix: Affine3A) -> Option<Transform> {
    Transform::from_affine(matrix, 2e-2).map(|t| Transform { scale: 1., ..t })
}

/// Lugar e giro de uma peça rígida. A escala, mesmo desigual, já está nos
/// vértices dela.
pub(super) fn joint_frame(matrix: Affine3A) -> Transform {
    let (_, rotation, translation) = matrix.to_scale_rotation_translation();
    Transform::new(rotation.normalize(), translation)
}

/// Esqueleto a partir das juntas em espaço do modelo, com os pais antes.
pub(super) fn skeleton(
    names: Vec<String>,
    parents: Vec<u16>,
    model: &[Transform],
) -> Result<Skeleton, ConvertError> {
    let rest = to_local(&parents, model);
    Ok(Skeleton::new(names, parents, rest)?)
}

fn to_local(parents: &[u16], model: &[Transform]) -> Vec<Transform> {
    let mut local = Vec::with_capacity(model.len());
    for (&parent, &joint) in parents.iter().zip(model) {
        let mut own = match parent {
            NO_PARENT => joint,
            parent => model[usize::from(parent)].inverse() * joint,
        };
        own.rotation = own.rotation.normalize();
        local.push(own);
    }
    local
}

/// Amostra um movimento. `at` devolve as juntas em espaço do modelo no
/// instante pedido, ou `None` se alguma tem escala que não cabe.
pub(super) fn capture(
    name: String,
    skeleton: &Skeleton,
    duration: f32,
    rate: f32,
    mut at: impl FnMut(f32) -> Option<Vec<Transform>>,
) -> Result<Capture, ConvertError> {
    if !(duration.is_finite() && duration < 3600.) {
        return Err(ConvertError::new(format!("{name}: duração inválida")));
    }
    let mut poses = Vec::new();
    for frame in 0..=(duration * rate).round() as usize {
        let model = at(frame as f32 / rate).ok_or_else(|| {
            ConvertError::new(format!("{name}: osso com escala desigual ou espelhada"))
        })?;
        poses.extend(to_local(skeleton.parents(), &model));
    }
    Ok(Capture {
        name,
        reference: skeleton.rest().to_vec(),
        skeleton: skeleton.clone(),
        rate,
        poses,
    })
}

/// Tira dos nomes o que é do arquivo, e não do osso, para corpos diferentes do
/// mesmo autor terem o mesmo esqueleto e dividirem os movimentos. `numbered`
/// diz que há um índice no fim de cada um, como no Sketchfab.
pub(super) fn plain_names(names: Vec<String>, numbered: bool) -> Vec<String> {
    let unique = |list: &[String]| list.iter().collect::<HashSet<_>>().len() == list.len();
    let mut out = names.clone();
    if numbered {
        for name in &mut out {
            let kept = name.trim_end_matches(|c: char| c.is_ascii_digit());
            if let Some(kept) = kept.strip_suffix('_')
                && !kept.is_empty()
                && kept.len() + 1 < name.len()
            {
                *name = kept.into();
            }
        }
    }
    if let [first, rest @ ..] = &out[..]
        && !rest.is_empty()
    {
        let common = |a: &str, b: &str| {
            let same = a
                .char_indices()
                .zip(b.chars())
                .take_while(|(a, b)| a.1 == *b);
            same.last().map_or(0, |((i, c), _)| i + c.len_utf8())
        };
        let shared = rest.iter().map(|name| common(first, name)).min();
        let shared = &first[..shared.unwrap_or(0)];
        let end = shared.rfind(['_', ':', ' ']).map_or(0, |i| i + 1);
        if out.iter().all(|name| name.len() > end) {
            out.iter_mut().for_each(|name| drop(name.drain(..end)));
        }
    }
    if unique(&out) { out } else { names }
}

/// Leva normais por uma matriz qualquer, mesmo com escala desigual.
pub(super) fn normal_matrix(matrix: Affine3A) -> Mat3 {
    Mat3::from(matrix.matrix3).inverse().transpose()
}

/// Matriz que espelha inverte a frente dos triângulos.
pub(super) fn mirrors(matrix: Affine3A) -> bool {
    Vec3::from(matrix.matrix3.x_axis)
        .cross(matrix.matrix3.y_axis.into())
        .dot(matrix.matrix3.z_axis.into())
        < 0.
}

pub(super) fn flip(indices: &mut [u32]) {
    for triangle in indices.as_chunks_mut::<3>().0 {
        triangle.swap(1, 2);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn two_exports_of_the_same_body_get_the_same_names() {
        let names = |list: &[&str]| list.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        let clean = names(&["root", "hip", "spine_01", "thumb_02_l", "middle_02_l"]);
        let eric = names(&[
            "root_01",
            "hip_02",
            "spine_01_03",
            "thumb_02_l_028",
            "middle_02_l_00",
        ]);
        assert_eq!(plain_names(eric.clone(), true), clean);
        let prefixed: Vec<_> = eric.iter().map(|n| format!("rp_nathan_003_{n}")).collect();
        assert_eq!(plain_names(prefixed, true), clean);
        // Sem o índice do Sketchfab, o número é do osso.
        assert_eq!(plain_names(clean.clone(), false), clean);
        // O que deixaria dois ossos iguais não se aplica.
        let twins = names(&["osso_1", "osso_2"]);
        assert_eq!(plain_names(twins.clone(), true), twins);
        assert_eq!(
            plain_names(names(&["_7", "a_8"]), true),
            names(&["_7", "a"])
        );
        assert_eq!(plain_names(names(&["só"]), true), names(&["só"]));
    }

    #[test]
    fn a_mirror_is_a_mirror_and_a_turn_is_not() {
        let turned = Affine3A::from_rotation_y(2.) * Affine3A::from_scale(Vec3::new(1., 2., 3.));
        assert!(!mirrors(turned));
        assert!(mirrors(
            turned * Affine3A::from_scale(Vec3::new(1., -1., 1.))
        ));
        assert!(!mirrors(turned * Affine3A::from_scale(Vec3::splat(1e-3))));
        // Normal de um plano inclinado sob escala desigual continua a prumo.
        let squash = Affine3A::from_scale(Vec3::new(1., 0.25, 1.));
        let normal = (normal_matrix(squash) * Vec3::new(1., 1., 0.)).normalize();
        let edge = squash.transform_vector3(Vec3::new(1., -1., 0.));
        assert!(normal.dot(edge).abs() < 1e-6);
    }
}
