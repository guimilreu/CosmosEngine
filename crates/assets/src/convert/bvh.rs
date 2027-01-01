//! Leitor de BVH, o formato de texto das bibliotecas de captura.

use super::{Capture, ConvertError, half_turn};
use cosmos_animation::{NO_PARENT, Skeleton, Transform};
use glam::{Quat, Vec3};

const MOST_JOINTS: usize = 1024;

#[derive(Clone, Copy)]
enum Channel {
    Move(Vec3),
    Turn(Vec3),
}

/// `standing` diz qual amostra é o corpo em pé e de frente. Ela sai do
/// movimento e vira a referência. As posições ficam na unidade do arquivo: o
/// retarget acerta a escala pela altura do quadril.
pub fn read(name: &str, text: &str, standing: Option<usize>) -> Result<Capture, ConvertError> {
    let broken =
        |line: usize, what: &str| ConvertError::new(format!("{name}, linha {}: {what}", line + 1));
    let mut lines = text.lines().map(str::trim).enumerate();
    let mut names: Vec<String> = Vec::new();
    let mut parents = Vec::new();
    let mut offsets: Vec<Vec3> = Vec::new();
    let mut channels: Vec<Vec<Channel>> = Vec::new();
    // Juntas abertas. `None` é a ponta de um osso, que não vira junta.
    let mut open: Vec<Option<usize>> = Vec::new();
    let mut next: Option<Option<usize>> = None;
    let vector = |words: &mut std::str::SplitWhitespace| {
        let mut read = || words.next()?.parse::<f32>().ok().filter(|v| v.is_finite());
        Some(Vec3::new(read()?, read()?, read()?))
    };

    let motion = loop {
        let Some((at, line)) = lines.next() else {
            return Err(broken(text.lines().count(), "faltou a parte MOTION"));
        };
        let mut words = line.split_whitespace();
        let current = open.last().copied();
        match words.next() {
            None | Some("HIERARCHY") => {}
            Some(kind @ ("ROOT" | "JOINT")) => {
                let parent = match (kind, current) {
                    ("ROOT", None) => NO_PARENT,
                    ("JOINT", Some(Some(parent))) => parent as u16,
                    _ => return Err(broken(at, "junta fora do lugar")),
                };
                if names.len() >= MOST_JOINTS {
                    return Err(broken(at, "juntas demais"));
                }
                names.push(words.collect::<Vec<_>>().join(" "));
                parents.push(parent);
                offsets.push(Vec3::ZERO);
                channels.push(Vec::new());
                next = Some(Some(names.len() - 1));
            }
            Some("End") => next = Some(None),
            Some("{") => {
                let joint = next.take().ok_or_else(|| broken(at, "chave sem junta"))?;
                open.push(joint);
            }
            Some("}") => {
                open.pop().ok_or_else(|| broken(at, "chave sobrando"))?;
            }
            Some("OFFSET") => {
                let offset = vector(&mut words).ok_or_else(|| broken(at, "OFFSET inválido"))?;
                if let Some(joint) = current.flatten() {
                    offsets[joint] = offset;
                }
            }
            Some("CHANNELS") => {
                let joint = current.flatten();
                let joint = joint.ok_or_else(|| broken(at, "CHANNELS fora de junta"))?;
                let count: usize = words
                    .next()
                    .and_then(|word| word.parse().ok())
                    .ok_or_else(|| broken(at, "CHANNELS inválido"))?;
                channels[joint] = words
                    .map(|word| match word {
                        "Xposition" => Some(Channel::Move(Vec3::X)),
                        "Yposition" => Some(Channel::Move(Vec3::Y)),
                        "Zposition" => Some(Channel::Move(Vec3::Z)),
                        "Xrotation" => Some(Channel::Turn(Vec3::X)),
                        "Yrotation" => Some(Channel::Turn(Vec3::Y)),
                        "Zrotation" => Some(Channel::Turn(Vec3::Z)),
                        _ => None,
                    })
                    .collect::<Option<_>>()
                    .filter(|list: &Vec<_>| list.len() == count)
                    .ok_or_else(|| broken(at, "CHANNELS inválido"))?;
            }
            Some("MOTION") => break at,
            Some(_) => return Err(broken(at, "palavra desconhecida")),
        }
    };
    if !open.is_empty() || names.is_empty() {
        return Err(broken(motion, "hierarquia incompleta"));
    }

    let mut field = |label: &str| {
        let (at, line) = lines.next().unwrap_or((motion, ""));
        let value = line.strip_prefix(label).map(str::trim);
        value
            .and_then(|value| value.parse::<f64>().ok())
            .filter(|value| *value > 0. && *value < 1e8)
            .ok_or_else(|| broken(at, &format!("esperava \"{label}\"")))
    };
    let frames = field("Frames:")? as usize;
    let rate = (1. / field("Frame Time:")?) as f32;

    let width: usize = channels.iter().map(Vec::len).sum();
    let mut poses = Vec::new();
    for _ in 0..frames {
        let Some((at, line)) = lines.next() else {
            return Err(broken(motion, "menos amostras que o anunciado"));
        };
        let mut values = line.split_whitespace().map(str::parse::<f32>);
        for (joint, list) in channels.iter().enumerate() {
            let mut pose = Transform::new(Quat::IDENTITY, offsets[joint]);
            for channel in list {
                let value = match values.next() {
                    Some(Ok(value)) if value.is_finite() => value,
                    _ => return Err(broken(at, "amostra incompleta")),
                };
                match *channel {
                    Channel::Move(axis) => {
                        pose.translation += axis * (value - offsets[joint].dot(axis));
                    }
                    Channel::Turn(axis) => {
                        pose.rotation *= Quat::from_axis_angle(axis, value.to_radians());
                    }
                }
            }
            if parents[joint] == NO_PARENT {
                pose = Transform::new(half_turn(), Vec3::ZERO) * pose;
            }
            pose.rotation = pose.rotation.normalize();
            poses.push(pose);
        }
        if values.next().is_some() {
            return Err(broken(at, "amostra com valores a mais"));
        }
    }
    if width == 0 {
        return Err(broken(motion, "nenhuma junta se move"));
    }

    let rest: Vec<Transform> = offsets
        .iter()
        .zip(&parents)
        .map(|(&offset, &parent)| {
            let local = Transform::new(Quat::IDENTITY, offset);
            match parent {
                NO_PARENT => Transform::new(half_turn(), Vec3::ZERO) * local,
                _ => local,
            }
        })
        .collect();
    let joints = names.len();
    let reference = match standing {
        Some(frame) if frame < frames => {
            poses.drain(frame * joints..(frame + 1) * joints).collect()
        }
        Some(_) => return Err(broken(motion, "a amostra de referência não existe")),
        None => rest.clone(),
    };
    Ok(Capture {
        name: name.into(),
        skeleton: Skeleton::new(names, parents, rest)?,
        reference,
        rate,
        poses,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    const ARM: &str = "HIERARCHY
ROOT Hips
{
  OFFSET 0.0 0.0 0.0
  CHANNELS 6 Xposition Yposition Zposition Zrotation Yrotation Xrotation
  JOINT Left Arm
  {
    OFFSET 2.0 1.0 0.0
    CHANNELS 3 Zrotation Yrotation Xrotation
    End Site
    {
      OFFSET 3.0 0.0 0.0
    }
  }
}
MOTION
Frames: 2
Frame Time: 0.0083333
0 10 0 0 0 0 0 0 0
1 10 5 90 0 0 0 90 90
";

    #[test]
    fn hierarchy_and_rotation_order_are_respected() {
        let capture = read("braço", ARM, Some(0)).unwrap();
        assert_eq!(capture.skeleton.names(), ["Hips", "Left Arm"]);
        assert!((capture.rate - 120.).abs() < 0.01);
        assert_eq!((capture.reference.len(), capture.poses.len()), (2, 2));
        let mut model = capture.poses.clone();
        capture.skeleton.to_model(&capture.poses, &mut model);
        // Meia volta em Y leva a frente de +Z para -Z.
        assert!(
            model[0]
                .translation
                .abs_diff_eq(Vec3::new(-1., 10., -5.), 1e-5)
        );
        // Quadril a 90° em Z leva (2, 1, 0) para (-1, 2, 0) antes da volta.
        let arm = model[1].translation - model[0].translation;
        assert!(arm.abs_diff_eq(Vec3::new(1., 2., 0.), 1e-5), "{arm}");
        // Braço: Y de 90° e depois X de 90°, nesta ordem, sobre o eixo X:
        // R = Rz(90)·Ry(90)·Rx(90). X vai a -Z pelo Y, e o Z do quadril o
        // mantém em -Z. A volta final o põe em +Z.
        let tip = model[1].rotation * Vec3::X;
        assert!(tip.abs_diff_eq(Vec3::Z, 1e-5), "{tip}");
    }

    #[test]
    fn damaged_text_is_an_error_with_the_line() {
        let cases = [
            (ARM.replace("Frames: 2", "Frames: 3"), "menos amostras"),
            (ARM.replace("90 90\n", "90\n"), "incompleta"),
            (ARM.replace("90 90\n", "90 90 7\n"), "a mais"),
            (ARM.replace("90 90\n", "90 NaN\n"), "incompleta"),
            (ARM.replace("OFFSET 2.0", "OFFSET x"), "linha 8"),
            (ARM.replace("CHANNELS 3", "CHANNELS 4"), "CHANNELS"),
            (ARM.replace("MOTION", "}\nMOTION"), "sobrando"),
            (ARM.replace("Frames: 2", "Frames: -1"), "Frames"),
            (String::new(), "MOTION"),
        ];
        for (text, expected) in cases {
            let error = read("braço", &text, Some(0)).unwrap_err().to_string();
            assert!(error.contains(expected), "{error}");
        }
        for length in 0..ARM.len() - 1 {
            let _ = read("braço", &ARM[..length], Some(0));
        }
    }
}
