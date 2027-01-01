use crate::{
    Cage, Clip, Gait, Gaze, Humanoid, Leg, Limb, MissingPart, Palm, Side, Skeleton, Transform,
    Twist,
};
use glam::{Quat, Vec3};
use std::{fmt, sync::Arc};

/// Esqueleto com as cadeias que se corrigem depois do movimento gravado.
#[derive(Clone, Debug)]
pub struct Body {
    pub skeleton: Skeleton,
    pub legs: Option<[Leg; 2]>,
    pub arms: Option<[Limb; 2]>,
    /// Sem elas, a mão obedece a quem a pede, mesmo além do que o punho dobra.
    pub palms: [Option<Palm>; 2],
    pub gaze: Option<Gaze>,
    pub twists: Vec<Twist>,
    /// Como o corpo cai quando ninguém o segura.
    pub cage: Option<Cage>,
}

impl Body {
    /// Acha as cadeias de um corpo humano pelo nome das juntas.
    pub fn human(skeleton: Skeleton) -> Result<Self, MissingPart> {
        let found = Humanoid::detect(&skeleton)?;
        let arm = |side| found.arm(&skeleton, side);
        Ok(Self {
            legs: found.legs(&skeleton),
            arms: arm(Side::Left).zip(arm(Side::Right)).map(Into::into),
            palms: [Side::Left, Side::Right].map(|side| found.palm(&skeleton, side)),
            gaze: found.gaze(&skeleton),
            twists: found.twists(&skeleton),
            cage: Cage::new(&skeleton, &found),
            skeleton,
        })
    }
}

/// Tudo que os personagens de um mesmo corpo dividem: ossos, movimentos,
/// posturas e as regras de passagem entre elas. Corpos com os mesmos ossos
/// dividem também os clipes.
#[derive(Clone, Debug)]
pub struct Rig {
    body: Body,
    clips: Arc<[Clip]>,
    states: Vec<State>,
    masks: Vec<Vec<f32>>,
    /// Orientação do pai de cada junta em repouso, no espaço do modelo.
    frames: Vec<Quat>,
}

/// Ajuste somado à pose de uma junta: respiração, peso, reação a um golpe,
/// mandíbula. Os eixos são os do corpo em repouso (-Z à frente, +Y para cima) e
/// acompanham o osso em que a junta pende.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Nudge {
    pub joint: u16,
    pub turn: Quat,
    /// Metros. Só faz sentido no quadril, que carrega o corpo.
    pub shift: Vec3,
}

/// Postura que a simulação pode pedir.
#[derive(Clone, Debug, PartialEq)]
pub struct State {
    pub motion: Motion,
    /// Segundos para sumir metade da diferença ao entrar nela.
    pub settle: f32,
    /// Postura que assume sozinha quando o clipe acaba.
    pub then: Option<u16>,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Motion {
    /// Corre com o relógio.
    Timed { clip: u16, speed: f32 },
    /// A simulação dita o andamento, de 0 a 1: golpe, queda, porta.
    Driven { clip: u16 },
    /// Corre com a distância percorrida.
    Gait(Gait),
}

impl Motion {
    pub(crate) fn clip(&self) -> Option<u16> {
        match self {
            Self::Timed { clip, .. } | Self::Driven { clip } => Some(*clip),
            Self::Gait(_) => None,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RigError {
    NoStates,
    /// O clipe foi gravado para outra hierarquia.
    ForeignClip(usize),
    /// A postura cita um clipe ou uma continuação que não existe.
    BrokenState(usize),
    /// A máscara não tem um peso para cada junta.
    BrokenMask(usize),
}

impl fmt::Display for RigError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NoStates => write!(f, "personagem sem nenhuma postura"),
            Self::ForeignClip(i) => write!(f, "clipe {i} é de outro esqueleto"),
            Self::BrokenState(i) => write!(f, "postura {i} cita algo que não existe"),
            Self::BrokenMask(i) => write!(f, "máscara {i} não cobre todas as juntas"),
        }
    }
}
impl std::error::Error for RigError {}

impl Rig {
    /// `masks` cria camadas por cima do corpo inteiro, uma por máscara, com o
    /// peso de cada junta. A camada 0 é sempre o corpo inteiro.
    pub fn new(
        body: Body,
        clips: impl Into<Arc<[Clip]>>,
        states: Vec<State>,
        masks: Vec<Vec<f32>>,
    ) -> Result<Self, RigError> {
        let clips = clips.into();
        let skeleton = &body.skeleton;
        if states.is_empty() {
            return Err(RigError::NoStates);
        }
        if let Some(i) = clips.iter().position(|clip| !clip.fits(skeleton)) {
            return Err(RigError::ForeignClip(i));
        }
        for (i, state) in states.iter().enumerate() {
            let clip = state
                .motion
                .clip()
                .is_none_or(|c| usize::from(c) < clips.len());
            let then = state.then.is_none_or(|s| usize::from(s) < states.len());
            if !clip || !then {
                return Err(RigError::BrokenState(i));
            }
        }
        if let Some(i) = masks.iter().position(|mask| mask.len() != skeleton.len()) {
            return Err(RigError::BrokenMask(i));
        }
        let mut model = vec![Transform::IDENTITY; skeleton.len()];
        skeleton.to_model(skeleton.rest(), &mut model);
        let frame = |joint| {
            let parent = skeleton.parent(joint);
            parent.map_or(Quat::IDENTITY, |parent| model[parent].rotation)
        };
        let frames = (0..skeleton.len()).map(frame).collect();
        Ok(Self {
            frames,
            body,
            clips,
            states,
            masks,
        })
    }

    pub fn body(&self) -> &Body {
        &self.body
    }
    pub fn skeleton(&self) -> &Skeleton {
        &self.body.skeleton
    }
    pub fn clips(&self) -> &[Clip] {
        &self.clips
    }
    pub fn states(&self) -> &[State] {
        &self.states
    }
    pub(crate) fn masks(&self) -> &[Vec<f32>] {
        &self.masks
    }

    pub(crate) fn nudge(&self, nudge: &Nudge, local: &mut [Transform]) {
        let joint = usize::from(nudge.joint);
        let frame = self.frames[joint];
        let own = &mut local[joint];
        let turn = frame.conjugate() * nudge.turn * frame;
        own.rotation = (turn * own.rotation).normalize();
        own.translation += frame.conjugate() * nudge.shift;
    }
}
