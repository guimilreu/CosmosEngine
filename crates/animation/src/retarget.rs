use crate::{
    Humanoid, Leg, NO_PARENT, Skeleton, Transform,
    humanoid::{MissingPart, Part, Side},
    transform::nlerp,
};
use glam::{Quat, Vec3};

/// Passa o movimento de um corpo humano para outro com ossos, nomes, eixos e
/// proporções diferentes. As referências são os dois corpos em pé, de frente
/// para -Z, com os braços abertos em qualquer altura. É trabalho do conversor:
/// aloca à vontade.
#[derive(Clone, Debug)]
pub struct Retarget {
    links: Vec<Option<Link>>,
    source: Body,
    target: Body,
    legs: [(Leg, usize); 2],
    /// Altura do quadril do destino sobre a da origem.
    scale: f32,
}

/// Rotação de uma junta do destino no espaço do modelo: o giro que a origem
/// fez desde a referência, aplicado sobre `rest`.
#[derive(Clone, Copy, Debug)]
struct Link {
    /// Duas juntas da origem e o ponto entre elas, para colunas com
    /// quantidades diferentes de vértebras.
    from: (usize, usize, f32),
    rest: Quat,
}

#[derive(Clone, Debug)]
struct Body {
    hips: usize,
    reference: Vec<Transform>,
    parents: Vec<u16>,
    rest: Vec<Transform>,
}

impl Body {
    fn new(skeleton: &Skeleton, hips: usize, pose: &[Transform]) -> Self {
        let mut reference = vec![Transform::IDENTITY; skeleton.len()];
        skeleton.to_model(pose, &mut reference);
        // A referência vale em qualquer lugar do estúdio: conta do chão sob o
        // quadril.
        let origin = reference[hips].translation * Vec3::new(1., 0., 1.);
        for joint in &mut reference {
            joint.translation -= origin;
        }
        Self {
            hips,
            reference,
            parents: skeleton.parents().to_vec(),
            rest: skeleton.rest().to_vec(),
        }
    }
    fn place(&self, joint: usize) -> Vec3 {
        self.reference[joint].translation
    }
}

impl Retarget {
    /// `reference` é a pose local de `source` em pé. O destino usa o repouso.
    pub fn new(
        source: &Skeleton,
        reference: &[Transform],
        target: &Skeleton,
    ) -> Result<Self, MissingPart> {
        let (from, to) = (Humanoid::detect(source)?, Humanoid::detect(target)?);
        let a = Body::new(source, from.hips, reference);
        let b = Body::new(target, to.hips, target.rest());
        let mut links = vec![None; target.len()];
        let mut link = |joint: usize, from: (usize, usize, f32), align: Quat| {
            links[joint] = Some(Link {
                from,
                rest: align * b.reference[joint].rotation,
            });
        };
        let same = |joint| (joint, joint, 0.);

        link(to.hips, same(from.hips), Quat::IDENTITY);
        for (source, target) in [(&from.spine, &to.spine), (&from.neck, &to.neck)] {
            let below = if std::ptr::eq(source, &from.spine) {
                from.hips
            } else {
                *from.spine.last().unwrap_or(&from.hips)
            };
            for (i, &joint) in target.iter().enumerate() {
                let at = (i + 1) as f32 / target.len() as f32 * source.len() as f32;
                let step = (at.ceil() as usize).max(1).min(source.len().max(1));
                let joint_at = |i: usize| match i {
                    0 => below,
                    i => source.get(i - 1).copied().unwrap_or(below),
                };
                let between = (joint_at(step - 1), joint_at(step), at - (step - 1) as f32);
                link(joint, between, Quat::IDENTITY);
            }
        }
        link(to.head, same(from.head), Quat::IDENTITY);

        for &(side, part, joint) in to.limbs() {
            let Some(origin) = from.limb(side, part) else {
                continue;
            };
            // Braços e pernas apontam para onde os da origem apontam, mesmo
            // que um corpo tenha posado em T e o outro com os braços caídos.
            let along = |first, second| {
                let direction = |body: &Body, limbs: &Humanoid| {
                    let (a, b) = (limbs.limb(side, first)?, limbs.limb(side, second)?);
                    (body.place(b) - body.place(a)).try_normalize()
                };
                Some((direction(&b, &to)?, direction(&a, &from)?))
            };
            let align = match part {
                // Os eixos da clavícula mudam de um arquivo para outro sem
                // significado anatômico: passa só o movimento.
                Part::Shoulder => None,
                Part::UpperArm => along(Part::UpperArm, Part::LowerArm),
                Part::LowerArm | Part::Hand | Part::Finger(..) => along(Part::LowerArm, Part::Hand),
                Part::UpperLeg => along(Part::UpperLeg, Part::LowerLeg),
                Part::LowerLeg => along(Part::LowerLeg, Part::Foot),
                // A sola é plana nas duas referências: só o rumo importa.
                Part::Foot | Part::Toes => along(Part::Foot, Part::Toes).map(|(to, from)| {
                    let flat = |v: Vec3| Vec3::new(v.x, 0., v.z).normalize_or(Vec3::NEG_Z);
                    (flat(to), flat(from))
                }),
            };
            let align = align.map_or(Quat::IDENTITY, |(to, from)| {
                Quat::from_rotation_arc(to, from)
            });
            link(joint, same(origin), align);
        }

        let legs = to.legs(target).ok_or(MissingPart("pernas articuladas"))?;
        let ankle = |side| from.limb(side, Part::Foot).ok_or(MissingPart("pé"));
        let legs = [
            (legs[0], ankle(Side::Left)?),
            (legs[1], ankle(Side::Right)?),
        ];
        let scale = b.place(to.hips).y / a.place(from.hips).y;
        if !(scale.is_finite() && scale > 0.) {
            return Err(MissingPart("quadril acima do chão"));
        }
        Ok(Self {
            links,
            source: a,
            target: b,
            legs,
            scale,
        })
    }

    pub fn scale(&self) -> f32 {
        self.scale
    }

    /// Traduz uma pose local. O corpo continua andando pelo estúdio, agora na
    /// escala do destino.
    pub fn pose(&self, skeleton: &Skeleton, source: &[Transform], out: &mut [Transform]) {
        let mut moved = vec![Transform::IDENTITY; source.len()];
        for (joint, &parent) in self.source.parents.iter().enumerate() {
            moved[joint] = match parent {
                NO_PARENT => source[joint],
                parent => moved[usize::from(parent)] * source[joint],
            };
        }
        let delta = |joint: usize| {
            moved[joint].rotation * self.source.reference[joint].rotation.conjugate()
        };
        let hips = moved[self.source.hips].translation;
        let facing = heading(delta(self.source.hips));

        let mut model = vec![Transform::IDENTITY; out.len()];
        for joint in 0..out.len() {
            let parent = match self.target.parents[joint] {
                NO_PARENT => Transform::IDENTITY,
                parent => model[usize::from(parent)],
            };
            let mut local = self.target.rest[joint];
            if let Some(link) = self.links[joint] {
                let (a, b, t) = link.from;
                let turn = nlerp(delta(a), delta(b), t);
                local.rotation = (parent.rotation.conjugate() * turn * link.rest).normalize();
            }
            if joint == self.target.hips {
                local.translation = parent.inverse().point(hips * self.scale);
            }
            out[joint] = local;
            model[joint] = parent * local;
        }
        // Coxa e canela não crescem na mesma proporção que o quadril. Sem este
        // acerto o pé apoiado flutuaria ou deslizaria.
        for (leg, ankle) in self.legs {
            let foot = usize::from(leg.limb.end);
            let apart = self.target.place(foot) - self.source.place(ankle) * self.scale;
            let goal = moved[ankle].translation * self.scale + facing * apart;
            leg.limb.reach(skeleton, out, &mut model, goal, None, None);
        }
    }
}

/// Só a parte da rotação em torno da vertical.
fn heading(rotation: Quat) -> Quat {
    let yaw = Quat::from_xyzw(0., rotation.y, 0., rotation.w);
    if yaw.length_squared() < 1e-6 {
        Quat::IDENTITY
    } else {
        yaw.normalize()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::human;
    use std::f32::consts::{FRAC_PI_2, FRAC_PI_4};

    fn model(skeleton: &Skeleton, local: &[Transform]) -> Vec<Transform> {
        let mut model = local.to_vec();
        skeleton.to_model(local, &mut model);
        model
    }

    /// Mesmo corpo com outra altura, uma vértebra a mais, braços caídos na
    /// referência e eixos diferentes em todas as juntas.
    fn stranger() -> Skeleton {
        let base = human::skeleton_scaled(1.15);
        let mut world = model(&base, base.rest());
        for (side, sign) in [("Left", 1.), ("Right", -1.)] {
            let arm = base.find(&format!("{side}Arm")).unwrap();
            let pivot = world[arm].translation;
            let lower = Quat::from_rotation_z(sign * FRAC_PI_4);
            for (joint, place) in world.iter_mut().enumerate() {
                let mut up = Some(joint);
                while up.is_some_and(|j| j != arm) {
                    up = base.parent(up.unwrap());
                }
                if up.is_some() {
                    *place = Transform::new(
                        lower * place.rotation,
                        pivot + lower * (place.translation - pivot),
                    );
                }
            }
        }
        for (joint, t) in world.iter_mut().enumerate() {
            t.rotation *= Quat::from_rotation_z(1.1 + joint as f32);
        }
        let (mut names, mut parents) = (base.names().to_vec(), base.parents().to_vec());
        // "Spine1" ganha uma irmã no meio do caminho até o pescoço.
        let chest = base.find("Spine1").unwrap();
        names.insert(chest + 1, "Spine2".into());
        for parent in &mut parents {
            if *parent != NO_PARENT && usize::from(*parent) >= chest {
                *parent += 1;
            }
        }
        parents.insert(chest + 1, chest as u16);
        let mut upper = world[chest];
        upper.translation.y += 0.12;
        world.insert(chest + 1, upper);
        let rest = (0..names.len())
            .map(|joint| match parents[joint] {
                NO_PARENT => world[joint],
                parent => world[usize::from(parent)].inverse() * world[joint],
            })
            .collect();
        Skeleton::new(names, parents, rest).unwrap()
    }

    #[test]
    fn a_body_copies_itself() {
        let skeleton = human::skeleton();
        let retarget = Retarget::new(&skeleton, skeleton.rest(), &skeleton).unwrap();
        let clip = human::walk(&skeleton, 1.4, 0.5);
        let (mut pose, mut copy) = (skeleton.rest().to_vec(), skeleton.rest().to_vec());
        clip.sample(&skeleton, 0.31, &mut pose);
        retarget.pose(&skeleton, &pose, &mut copy);
        for (a, b) in model(&skeleton, &pose).iter().zip(model(&skeleton, &copy)) {
            assert!(a.translation.distance(b.translation) < 2e-3);
            assert!(a.rotation.angle_between(b.rotation) < 2e-2);
        }
    }

    #[test]
    fn bones_point_the_same_way_on_a_different_body() {
        let (source, target) = (human::skeleton(), stranger());
        let retarget = Retarget::new(&source, source.rest(), &target).unwrap();
        assert!((retarget.scale() - 1.15).abs() < 1e-4);
        let mut pose = source.rest().to_vec();
        let bend = |name: &str, pose: &mut Vec<Transform>, turn: Quat| {
            pose[source.find(name).unwrap()].rotation *= turn;
        };
        bend("LeftArm", &mut pose, Quat::from_rotation_y(-1.1));
        bend("LeftForeArm", &mut pose, Quat::from_rotation_z(0.9));
        bend("RightUpLeg", &mut pose, Quat::from_rotation_x(0.8));
        bend("RightLeg", &mut pose, Quat::from_rotation_x(-0.6));
        bend("Hips", &mut pose, Quat::from_rotation_y(FRAC_PI_2));
        pose[0].translation += Vec3::new(3., 0.05, -2.);
        let mut out = target.rest().to_vec();
        retarget.pose(&target, &pose, &mut out);
        let (a, b) = (model(&source, &pose), model(&target, &out));
        let bone = |skeleton: &Skeleton, model: &[Transform], from: &str, to: &str| {
            let place = |name| model[skeleton.find(name).unwrap()].translation;
            (place(to) - place(from)).normalize()
        };
        for (from, to) in [
            ("LeftArm", "LeftForeArm"),
            ("LeftForeArm", "LeftHand"),
            ("RightArm", "RightForeArm"),
            ("RightUpLeg", "RightLeg"),
            ("RightLeg", "RightFoot"),
            ("LeftUpLeg", "LeftLeg"),
        ] {
            let (a, b) = (bone(&source, &a, from, to), bone(&target, &b, from, to));
            assert!(a.dot(b) > 0.9995, "{from}: {a} {b}");
        }
        let foot = source.find("LeftFoot").unwrap();
        let there = target.find("LeftFoot").unwrap();
        let expected = a[foot].translation * 1.15;
        assert!(
            b[there].translation.distance(expected) < 5e-3,
            "{} {expected}",
            b[there].translation
        );
    }

    #[test]
    fn an_extra_vertebra_shares_the_bend() {
        let (source, target) = (human::skeleton(), stranger());
        let retarget = Retarget::new(&source, source.rest(), &target).unwrap();
        let mut pose = source.rest().to_vec();
        let forward = |joint: usize, angle: f32| {
            let world = model(&source, source.rest())[joint].rotation;
            source.rest()[joint].rotation * world.conjugate() * Quat::from_rotation_x(angle) * world
        };
        let (low, high) = (
            source.find("Spine").unwrap(),
            source.find("Spine1").unwrap(),
        );
        pose[low].rotation = forward(low, 0.3);
        pose[high].rotation = forward(high, 0.3);
        let mut out = target.rest().to_vec();
        retarget.pose(&target, &pose, &mut out);
        let (rest, bent) = (model(&target, target.rest()), model(&target, &out));
        let turned = |name: &str| {
            let joint = target.find(name).unwrap();
            (bent[joint].rotation * rest[joint].rotation.conjugate())
                .to_axis_angle()
                .1
        };
        for (name, expected) in [
            ("Spine", 0.2),
            ("Spine1", 0.4),
            ("Spine2", 0.6),
            ("Head", 0.6),
        ] {
            assert!(
                (turned(name) - expected).abs() < 0.01,
                "{name}: {}",
                turned(name)
            );
        }
    }

    #[test]
    fn planted_feet_stay_planted_after_the_transfer() {
        let (source, target) = (human::skeleton(), stranger());
        let retarget = Retarget::new(&source, source.rest(), &target).unwrap();
        let clip = human::walk(&source, 1.4, 0.5);
        let foot = target.find("LeftFoot").unwrap();
        let (mut pose, mut out) = (source.rest().to_vec(), target.rest().to_vec());
        let mut spots = Vec::new();
        for i in 0..20 {
            // Primeiros 40% do ciclo: pé esquerdo no chão.
            let seconds = clip.duration() * 0.02 * (i + 1) as f32;
            clip.sample(&source, seconds, &mut pose);
            pose[0].translation.z -= clip.travel(seconds);
            retarget.pose(&target, &pose, &mut out);
            spots.push(model(&target, &out)[foot].translation);
        }
        for spot in &spots {
            assert!(spot.distance(spots[0]) < 6e-3, "{spot} {}", spots[0]);
        }
    }
}
