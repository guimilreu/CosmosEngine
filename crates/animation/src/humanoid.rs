use crate::{Gaze, Leg, Limb, Skeleton, Transform, Twist, ik::frame};
use glam::Vec3;
use std::fmt;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Side {
    Left,
    Right,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Role {
    Hips,
    /// Vértebras entre o quadril e o pescoço, em qualquer quantidade.
    Spine,
    Neck,
    Head,
    Limb(Side, Part),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Part {
    Shoulder,
    UpperArm,
    LowerArm,
    Hand,
    /// Dedo, do polegar (0) ao mínimo (4), e falange, da base à ponta.
    Finger(u8, u8),
    UpperLeg,
    LowerLeg,
    Foot,
    Toes,
}

/// Papel de uma junta pelo nome. Cobre as convenções do 3ds Max Biped
/// (Rocketbox), MotionBuilder e Mixamo (CMU), Unreal, Renderpeople e VRM.
/// Juntas auxiliares, como as de torção, ficam sem papel.
pub fn role(name: &str) -> Option<Role> {
    let words = words(name);
    let side = words.iter().find_map(|word| match word.as_str() {
        "l" | "left" => Some(Side::Left),
        "r" | "right" => Some(Side::Right),
        _ => None,
    });
    let letters: String = words
        .iter()
        .filter(|w| w.chars().all(char::is_alphabetic))
        .filter(|w| !["l", "left", "r", "right"].contains(&w.as_str()))
        .map(String::as_str)
        .collect();
    // Vale o número que segue a palavra do dedo: no "index_02_l_032" do
    // Sketchfab, o último é o índice do nó.
    let number = |word: &&String| word.bytes().all(|b| b.is_ascii_digit());
    let finger = |word: &&String| !FINGERS.contains(&word.as_str());
    let digits: Vec<u8> = words
        .iter()
        .skip_while(finger)
        .find(number)
        .map_or(Vec::new(), |word| word.bytes().map(|b| b - b'0').collect());
    let ends = |options: &[&str]| options.iter().any(|option| letters.ends_with(option));

    let Some(side) = side else {
        return if ends(&["forehead"]) {
            None
        } else if ends(&["hips", "hip", "pelvis"]) {
            Some(Role::Hips)
        } else if ends(&["spine", "chest", "lowerback", "torso"]) {
            Some(Role::Spine)
        } else if ends(&["neck"]) {
            Some(Role::Neck)
        } else if ends(&["head"]) {
            Some(Role::Head)
        } else {
            None
        };
    };
    let bone = |digits: &[u8]| digits.last().map_or(0, |&n| n.saturating_sub(1));
    let part = if ends(&["thumb"]) {
        Part::Finger(0, bone(&digits))
    } else if ends(&["index"]) {
        Part::Finger(1, bone(&digits))
    } else if ends(&["middle"]) {
        Part::Finger(2, bone(&digits))
    } else if ends(&["ring"]) {
        Part::Finger(3, bone(&digits))
    } else if ends(&["pinky", "little"]) {
        Part::Finger(4, bone(&digits))
    } else if ends(&["finger"]) {
        // No Biped, "Finger12" é a terceira falange do indicador.
        Part::Finger(*digits.first()?, digits.get(1).copied().unwrap_or(0))
    } else if ends(&["clavicle", "shoulder", "collar"]) {
        Part::Shoulder
    } else if ends(&["forearm", "lowerarm", "elbow"]) {
        Part::LowerArm
    } else if ends(&["upperarm", "arm"]) {
        Part::UpperArm
    } else if ends(&["hand", "wrist"]) {
        Part::Hand
    } else if ends(&["thigh", "upleg", "upperleg", "hip"]) {
        Part::UpperLeg
    } else if ends(&["calf", "lowerleg", "shin", "knee", "leg"]) {
        Part::LowerLeg
    } else if ends(&["foot", "ankle"]) {
        Part::Foot
    } else if ends(&["toe", "toes", "toebase", "ball"]) {
        Part::Toes
    } else {
        return None;
    };
    Some(Role::Limb(side, part))
}

const FINGERS: [&str; 7] = [
    "finger", "thumb", "index", "middle", "ring", "pinky", "little",
];

/// "LeftUpLeg", "upleg_l" e "Bip01 L UpLeg" dão as mesmas palavras.
fn words(name: &str) -> Vec<String> {
    let chars: Vec<char> = name.chars().collect();
    let mut words = vec![String::new()];
    for (i, &c) in chars.iter().enumerate() {
        if !c.is_alphanumeric() {
            words.push(String::new());
            continue;
        }
        let previous = i.checked_sub(1).map(|i| chars[i]);
        let next = chars.get(i + 1);
        let starts = previous.is_some_and(|p| {
            p.is_numeric() != c.is_numeric()
                || c.is_uppercase() && (p.is_lowercase() || next.is_some_and(|n| n.is_lowercase()))
        });
        if starts {
            words.push(String::new());
        }
        if let Some(word) = words.last_mut() {
            word.extend(c.to_lowercase());
        }
    }
    words.retain(|word| !word.is_empty());
    words
}

/// Onde está cada parte do corpo em um esqueleto humano qualquer.
#[derive(Clone, Debug)]
pub struct Humanoid {
    /// Junta que carrega o corpo inteiro.
    pub hips: usize,
    /// Do quadril para cima, sempre com ao menos uma.
    pub spine: Vec<usize>,
    pub neck: Vec<usize>,
    pub head: usize,
    limbs: Vec<(Side, Part, usize)>,
}

/// Mão aberta, no espaço da junta do punho.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Palm {
    pub fingers: Vec3,
    /// Para onde a palma está virada.
    pub face: Vec3,
    pub center: Vec3,
}

impl Palm {
    /// Punho que põe o centro da palma em `at`, com os dedos para `fingers` e a
    /// palma virada para `face`.
    pub fn on(&self, at: Vec3, fingers: Vec3, face: Vec3) -> Transform {
        let rotation = frame(fingers, face) * frame(self.fingers, self.face).conjugate();
        Transform::new(rotation, at - rotation * self.center)
    }
}

/// Falange e o eixo que a fecha sobre a palma, no corpo em repouso.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Knuckle {
    pub joint: u16,
    pub side: Side,
    pub finger: u8,
    pub axis: Vec3,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MissingPart(pub &'static str);

impl fmt::Display for MissingPart {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "esqueleto sem {}", self.0)
    }
}
impl std::error::Error for MissingPart {}

impl Humanoid {
    pub fn detect(skeleton: &Skeleton) -> Result<Self, MissingPart> {
        let mut found = Self {
            hips: usize::MAX,
            spine: Vec::new(),
            neck: Vec::new(),
            head: usize::MAX,
            limbs: Vec::new(),
        };
        for (joint, name) in skeleton.names().iter().enumerate() {
            // Vale a primeira junta de cada papel, que é a de cima.
            match role(name) {
                Some(Role::Hips) if found.hips == usize::MAX => found.hips = joint,
                Some(Role::Spine) => found.spine.push(joint),
                Some(Role::Neck) => found.neck.push(joint),
                Some(Role::Head) if found.head == usize::MAX => found.head = joint,
                Some(Role::Limb(side, part)) if found.limb(side, part).is_none() => {
                    found.limbs.push((side, part, joint));
                }
                _ => {}
            }
        }
        if found.hips == usize::MAX {
            return Err(MissingPart("quadril"));
        }
        if found.spine.is_empty() {
            return Err(MissingPart("coluna"));
        }
        if found.head == usize::MAX {
            return Err(MissingPart("cabeça"));
        }
        for (part, name) in [
            (Part::UpperArm, "braço"),
            (Part::LowerArm, "antebraço"),
            (Part::Hand, "mão"),
            (Part::UpperLeg, "coxa"),
            (Part::LowerLeg, "canela"),
            (Part::Foot, "pé"),
        ] {
            for side in [Side::Left, Side::Right] {
                found.limb(side, part).ok_or(MissingPart(name))?;
            }
        }
        // No Biped quem carrega o corpo é a junta acima da bacia, no mesmo
        // lugar que ela. Nos demais, a bacia é a própria raiz.
        if let Some(parent) = skeleton.parent(found.hips)
            && skeleton.rest()[found.hips].translation.length() < 0.03
            && skeleton.rest()[parent].translation.length() > 0.3
        {
            found.hips = parent;
        }
        Ok(found)
    }

    pub fn limb(&self, side: Side, part: Part) -> Option<usize> {
        self.limbs
            .iter()
            .find(|limb| limb.0 == side && limb.1 == part)
            .map(|limb| limb.2)
    }

    pub(crate) fn limbs(&self) -> &[(Side, Part, usize)] {
        &self.limbs
    }

    pub fn legs(&self, skeleton: &Skeleton) -> Option<[Leg; 2]> {
        let leg = |side| {
            let foot = self.limb(side, Part::Foot)?;
            let toe = self.limb(side, Part::Toes).unwrap_or(foot);
            let upper = self.limb(side, Part::UpperLeg)?;
            Leg::new(
                skeleton,
                [upper, self.limb(side, Part::LowerLeg)?, foot, toe],
            )
        };
        Some([leg(Side::Left)?, leg(Side::Right)?])
    }

    /// O cotovelo dobra para trás e para baixo.
    pub fn arm(&self, skeleton: &Skeleton, side: Side) -> Option<Limb> {
        let joint = |part| self.limb(side, part);
        Limb::new(
            skeleton,
            [
                joint(Part::UpperArm)?,
                joint(Part::LowerArm)?,
                joint(Part::Hand)?,
            ],
            Vec3::new(0., -0.4, 1.),
        )
    }

    /// Vértebras que dobram sem levar as pernas. No Biped, elas pendem da
    /// primeira.
    pub fn back(&self, skeleton: &Skeleton) -> Vec<usize> {
        let mut holds = vec![false; skeleton.len()];
        for side in [Side::Left, Side::Right] {
            let mut joint = self.limb(side, Part::UpperLeg);
            while let Some(above) = joint {
                holds[above] = true;
                joint = skeleton.parent(above);
            }
        }
        self.spine.iter().copied().filter(|&j| !holds[j]).collect()
    }

    /// `None` se o esqueleto não tem dedos.
    pub fn palm(&self, skeleton: &Skeleton, side: Side) -> Option<Palm> {
        let mut model = vec![Transform::IDENTITY; skeleton.len()];
        skeleton.to_model(skeleton.rest(), &mut model);
        let hand = model[self.limb(side, Part::Hand)?];
        let knuckle = |finger| {
            let joint = self.limb(side, Part::Finger(finger, 0))?;
            Some(model[joint].translation)
        };
        let (index, middle, little) = (knuckle(1)?, knuckle(2)?, knuckle(4)?);
        let fingers = (middle - hand.translation).try_normalize()?;
        let across = index - little;
        let face = match side {
            Side::Left => fingers.cross(across),
            Side::Right => across.cross(fingers),
        };
        let face = face.try_normalize()?;
        let center = hand.translation.lerp(middle, 0.75) + face * 0.02;
        let own = hand.inverse();
        Some(Palm {
            fingers: own.rotation * fingers,
            face: own.rotation * face,
            center: own.point(center),
        })
    }

    pub fn knuckles(&self, skeleton: &Skeleton) -> Vec<Knuckle> {
        let mut model = vec![Transform::IDENTITY; skeleton.len()];
        skeleton.to_model(skeleton.rest(), &mut model);
        let mut knuckles = Vec::new();
        for &(side, part, joint) in &self.limbs {
            let Part::Finger(finger, bone) = part else {
                continue;
            };
            let (Some(palm), Some(hand)) = (self.palm(skeleton, side), self.limb(side, Part::Hand))
            else {
                continue;
            };
            // A última falange não tem junta na ponta, e segue a anterior.
            let place = |bone| {
                let joint = self.limb(side, Part::Finger(finger, bone))?;
                Some(model[joint].translation)
            };
            let along = match (place(bone + 1), bone.checked_sub(1).and_then(place)) {
                (Some(next), _) => next - model[joint].translation,
                (None, Some(last)) => model[joint].translation - last,
                (None, None) => continue,
            };
            let face = model[hand].rotation * palm.face;
            if let Some(axis) = along.cross(face).try_normalize() {
                knuckles.push(Knuckle {
                    joint: joint as u16,
                    side,
                    finger,
                    axis,
                });
            }
        }
        knuckles
    }

    /// Juntas auxiliares do antebraço e da canela, que os movimentos de outros
    /// corpos não trazem.
    pub fn twists(&self, skeleton: &Skeleton) -> Vec<Twist> {
        let mut twists = Vec::new();
        for (joint, name) in skeleton.names().iter().enumerate() {
            if !name.to_lowercase().contains("twist") {
                continue;
            }
            for (bone, end) in [(Part::LowerArm, Part::Hand), (Part::LowerLeg, Part::Foot)] {
                for side in [Side::Left, Side::Right] {
                    let bone = self.limb(side, bone);
                    if let Some(end) = self.limb(side, end)
                        && skeleton.parent(joint) == bone
                    {
                        twists.extend(Twist::new(skeleton, joint, end));
                    }
                }
            }
        }
        twists
    }

    /// Metade do giro do olhar é da cabeça; o pescoço e o alto da coluna
    /// dividem o resto.
    pub fn gaze(&self, skeleton: &Skeleton) -> Option<Gaze> {
        let chest = *self.spine.last()? as u16;
        let mut chain = vec![(chest, 0.2)];
        let neck = self.neck.iter().filter(|&&j| j < self.head);
        let share = 0.3 / neck.clone().count().max(1) as f32;
        chain.extend(neck.map(|&joint| (joint as u16, share)));
        let rest: f32 = chain.iter().map(|link| link.1).sum();
        chain.push((self.head as u16, 1. - rest));
        Gaze::new(skeleton, chain)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::human;

    #[test]
    fn names_from_every_source_land_on_the_same_role() {
        use Part::*;
        use Side::*;
        let limb = |side, part| Some(Role::Limb(side, part));
        for (names, expected) in [
            (
                &[
                    "Bip01 L Thigh",
                    "LeftUpLeg",
                    "mixamorig:LeftUpLeg",
                    "thigh_l",
                    "rp_carla_rigged_001_upperleg_l",
                    "LeftUpperLeg",
                ][..],
                limb(Left, UpperLeg),
            ),
            (
                &["Bip01 R Calf", "RightLeg", "calf_r", "x_lowerleg_r"],
                limb(Right, LowerLeg),
            ),
            (
                &["Bip01 L UpperArm", "LeftArm", "upperarm_l"],
                limb(Left, UpperArm),
            ),
            (
                &["Bip01 R Forearm", "RightForeArm", "lowerarm_r"],
                limb(Right, LowerArm),
            ),
            (
                &["Bip01 L Clavicle", "LeftShoulder", "clavicle_l"],
                limb(Left, Shoulder),
            ),
            (
                &["Bip01 R Toe0", "RightToeBase", "ball_r"],
                limb(Right, Toes),
            ),
            (
                &["Bip01 L Finger0", "LThumb", "thumb_01_l", "LeftHandThumb1"],
                limb(Left, Finger(0, 0)),
            ),
            (
                &[
                    "Bip01 R Finger12",
                    "index_03_r",
                    "RightHandIndex3",
                    "rp_carla_rigged_001_index_03_r_058",
                ],
                limb(Right, Finger(1, 2)),
            ),
            (&["Bip01 Pelvis", "Hips", "pelvis"], Some(Role::Hips)),
            (
                &["Bip01 Spine2", "LowerBack", "spine_03", "UpperChest"],
                Some(Role::Spine),
            ),
            (&["Bip01 Neck", "Neck1", "neck_01"], Some(Role::Neck)),
            (&["Bip01 Head", "Head"], Some(Role::Head)),
            (
                &[
                    "Bip01",
                    "LHipJoint",
                    "upperarm_twist_01_l",
                    "Bip01 HeadNub",
                    "Bip01 Footsteps",
                    "LeftFingerBase",
                    "Bip01 MForehead",
                    "",
                    "___",
                ],
                None,
            ),
        ] {
            for name in names {
                assert_eq!(role(name), expected, "{name}");
            }
        }
    }

    #[test]
    fn a_whole_body_is_recognized_and_a_partial_one_is_not() {
        let skeleton = human::skeleton();
        let body = Humanoid::detect(&skeleton).unwrap();
        assert_eq!(skeleton.names()[body.hips], "Hips");
        assert_eq!(body.spine.len(), 2);
        assert_eq!(body.limbs().len(), 2 * (4 + 15 + 4));
        assert!(body.legs(&skeleton).is_some());
        assert!(body.arm(&skeleton, Side::Right).is_some());
        assert!(body.twists(&skeleton).is_empty());
        let gaze = body.gaze(&skeleton).unwrap();
        let total: f32 = gaze.chain.iter().map(|link| link.1).sum();
        assert!((total - 1.).abs() < 1e-6);

        let names = skeleton
            .names()
            .iter()
            .map(|name| name.replace("RightFoot", "Prop"))
            .collect();
        let maimed =
            Skeleton::new(names, skeleton.parents().to_vec(), skeleton.rest().to_vec()).unwrap();
        assert_eq!(Humanoid::detect(&maimed).unwrap_err(), MissingPart("pé"));
    }

    #[test]
    fn the_palm_lands_flat_on_a_wall_and_the_fingers_close_on_it() {
        let skeleton = human::skeleton();
        let body = Humanoid::detect(&skeleton).unwrap();
        let mut model = vec![Transform::IDENTITY; skeleton.len()];
        skeleton.to_model(skeleton.rest(), &mut model);
        let knuckles = body.knuckles(&skeleton);
        assert_eq!(knuckles.len(), 30);
        for side in [Side::Left, Side::Right] {
            let palm = body.palm(&skeleton, side).unwrap();
            // Braços em T: palma para baixo.
            let hand = model[body.limb(side, Part::Hand).unwrap()];
            assert!((hand.rotation * palm.face).y < -0.95, "{side:?}");
            let at = Vec3::new(0.2, 1.3, -0.5);
            let wrist = palm.on(at, Vec3::Y, Vec3::NEG_Z);
            assert!(wrist.point(palm.center).distance(at) < 1e-5);
            assert!((wrist.rotation * palm.fingers).y > 0.999);
            assert!((wrist.rotation * palm.face).z < -0.95);
            assert!(wrist.translation.y < 1.27, "{}", wrist.translation);
            for knuckle in knuckles.iter().filter(|k| k.side == side && k.finger > 0) {
                let out = if side == Side::Left { -1. } else { 1. };
                let closed = glam::Quat::from_axis_angle(knuckle.axis, 0.5) * (Vec3::X * out);
                assert!(closed.y < -0.4, "{knuckle:?} {closed}");
            }
        }
    }
}
