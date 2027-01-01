//! Cosmos Engine · animation
//!
//! Do clipe comprimido à pose final de um personagem: amostragem, mistura,
//! transição por inércia, passada guiada pela distância, apoio dos pés, olhar,
//! corpo solto e transferência de movimento entre corpos. Só apresentação: quem
//! decide onde o personagem está e o que faz é a simulação.

mod animator;
mod clip;
mod feet;
mod gait;
mod hands;
#[cfg(test)]
mod human;
mod humanoid;
mod ik;
mod inertia;
mod pose;
mod ragdoll;
mod retarget;
mod rig;
mod skeleton;
mod spring;
mod transform;

pub use animator::{Animator, Input};
pub use clip::{Clip, ClipData, ClipError, LEFT_FOOT, Moving, RIGHT_FOOT};
pub use feet::Leg;
pub use gait::{Gait, GaitError};
pub use hands::Twist;
pub use humanoid::{Humanoid, Knuckle, MissingPart, Palm, Part, Role, Side, role};
pub use ik::{Gaze, Limb};
pub use pose::{add_masked, blend, blend_masked};
pub use ragdoll::{Cage, Ragdoll, Wall};
pub use retarget::Retarget;
pub use rig::{Body, Motion, Nudge, Rig, RigError, State};
pub use skeleton::{NO_PARENT, Skeleton, SkeletonError};
pub use spring::{Spring, Step};
pub use transform::Transform;
