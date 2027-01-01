use crate::Transform;
use std::fmt;

/// Pai de uma junta raiz.
pub const NO_PARENT: u16 = u16::MAX;

/// Hierarquia de juntas com os pais sempre antes dos filhos, o que permite
/// percorrer a pose inteira em uma única passada.
#[derive(Clone, Debug, PartialEq)]
pub struct Skeleton {
    names: Vec<String>,
    parents: Vec<u16>,
    rest: Vec<Transform>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SkeletonError {
    Empty,
    TooManyJoints,
    /// Nomes, pais e repouso têm quantidades diferentes.
    Uneven,
    ParentAfterChild(usize),
    InvalidRest(usize),
}

impl fmt::Display for SkeletonError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Empty => write!(f, "esqueleto sem juntas"),
            Self::TooManyJoints => write!(f, "esqueleto com mais de {} juntas", NO_PARENT),
            Self::Uneven => write!(f, "listas do esqueleto com tamanhos diferentes"),
            Self::ParentAfterChild(i) => write!(f, "junta {i} aparece antes do próprio pai"),
            Self::InvalidRest(i) => write!(f, "junta {i} com pose de repouso inválida"),
        }
    }
}
impl std::error::Error for SkeletonError {}

impl Skeleton {
    pub fn new(
        names: Vec<String>,
        parents: Vec<u16>,
        rest: Vec<Transform>,
    ) -> Result<Self, SkeletonError> {
        if names.is_empty() {
            return Err(SkeletonError::Empty);
        }
        if names.len() >= NO_PARENT as usize {
            return Err(SkeletonError::TooManyJoints);
        }
        if parents.len() != names.len() || rest.len() != names.len() {
            return Err(SkeletonError::Uneven);
        }
        for (i, &parent) in parents.iter().enumerate() {
            if parent != NO_PARENT && parent as usize >= i {
                return Err(SkeletonError::ParentAfterChild(i));
            }
        }
        if let Some(i) = rest.iter().position(|t| !t.is_valid()) {
            return Err(SkeletonError::InvalidRest(i));
        }
        Ok(Self {
            names,
            parents,
            rest,
        })
    }

    #[allow(clippy::len_without_is_empty)] // Nunca é vazio.
    pub fn len(&self) -> usize {
        self.parents.len()
    }
    pub fn names(&self) -> &[String] {
        &self.names
    }
    pub fn parents(&self) -> &[u16] {
        &self.parents
    }
    pub fn rest(&self) -> &[Transform] {
        &self.rest
    }
    pub fn parent(&self, joint: usize) -> Option<usize> {
        let parent = self.parents[joint];
        (parent != NO_PARENT).then_some(parent as usize)
    }
    pub fn find(&self, name: &str) -> Option<usize> {
        self.names.iter().position(|n| n == name)
    }

    /// Identidade da hierarquia. Um clipe só se aplica a esqueletos com os
    /// mesmos nomes na mesma ordem. As proporções podem ser diferentes.
    pub fn signature(&self) -> u64 {
        let mut hash = 0xcbf2_9ce4_8422_2325_u64;
        let mut eat = |byte: u8| hash = (hash ^ u64::from(byte)).wrapping_mul(0x100_0000_01b3);
        for (name, parent) in self.names.iter().zip(&self.parents) {
            name.bytes().for_each(&mut eat);
            eat(0);
            parent.to_le_bytes().into_iter().for_each(&mut eat);
        }
        hash
    }

    /// Leva a pose local de cada junta para o espaço do modelo.
    pub fn to_model(&self, local: &[Transform], model: &mut [Transform]) {
        assert!(local.len() == self.len() && model.len() == self.len());
        for i in 0..local.len() {
            model[i] = match self.parents[i] {
                NO_PARENT => local[i],
                parent => model[parent as usize] * local[i],
            };
        }
    }

    /// Refaz o espaço do modelo das juntas a partir de `first`, depois que a
    /// cinemática inversa mudou a pose local de uma delas.
    pub fn to_model_from(&self, first: usize, local: &[Transform], model: &mut [Transform]) {
        assert!(local.len() == self.len() && model.len() == self.len());
        for i in first..local.len() {
            model[i] = match self.parents[i] {
                NO_PARENT => local[i],
                parent => model[parent as usize] * local[i],
            };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::{Quat, Vec3};
    use std::f32::consts::FRAC_PI_2;

    fn arm() -> Skeleton {
        let joint = |x| Transform::new(Quat::IDENTITY, Vec3::X * x);
        Skeleton::new(
            ["ombro", "cotovelo", "mão"].map(String::from).to_vec(),
            vec![NO_PARENT, 0, 1],
            vec![joint(0.), joint(0.3), joint(0.25)],
        )
        .unwrap()
    }

    #[test]
    fn model_space_accumulates_from_the_root() {
        let arm = arm();
        let mut local = arm.rest().to_vec();
        local[0].rotation = Quat::from_rotation_z(FRAC_PI_2);
        local[1].rotation = Quat::from_rotation_z(-FRAC_PI_2);
        let mut model = vec![Transform::IDENTITY; 3];
        arm.to_model(&local, &mut model);
        assert!(
            model[1]
                .translation
                .abs_diff_eq(Vec3::new(0., 0.3, 0.), 1e-6)
        );
        assert!(
            model[2]
                .translation
                .abs_diff_eq(Vec3::new(0.25, 0.3, 0.), 1e-6)
        );
        local[1].rotation = Quat::IDENTITY;
        arm.to_model_from(1, &local, &mut model);
        assert!(
            model[2]
                .translation
                .abs_diff_eq(Vec3::new(0., 0.55, 0.), 1e-6)
        );
    }

    #[test]
    fn broken_hierarchies_are_refused() {
        let name = || vec!["a".to_string(), "b".to_string()];
        let rest = || vec![Transform::IDENTITY; 2];
        let make = |parents, rest| Skeleton::new(name(), parents, rest).unwrap_err();
        assert_eq!(
            make(vec![1, NO_PARENT], rest()),
            SkeletonError::ParentAfterChild(0)
        );
        assert_eq!(
            make(vec![NO_PARENT, 1], rest()),
            SkeletonError::ParentAfterChild(1)
        );
        assert_eq!(make(vec![NO_PARENT], rest()), SkeletonError::Uneven);
        let mut broken = rest();
        broken[1].translation.y = f32::NAN;
        assert_eq!(
            make(vec![NO_PARENT, 0], broken),
            SkeletonError::InvalidRest(1)
        );
        assert_eq!(
            Skeleton::new(vec![], vec![], vec![]).unwrap_err(),
            SkeletonError::Empty
        );
    }

    #[test]
    fn signature_follows_the_hierarchy_and_not_the_proportions() {
        let base = arm();
        let mut taller = arm();
        taller.rest[1].translation *= 1.2;
        assert_eq!(base.signature(), taller.signature());
        let mut renamed = arm();
        renamed.names[2] = "punho".into();
        let mut moved = arm();
        moved.parents[2] = 0;
        assert_ne!(base.signature(), renamed.signature());
        assert_ne!(base.signature(), moved.signature());
    }
}
