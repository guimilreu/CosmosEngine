//! Conversor offline: lê os formatos de quem modela e grava o do jogo.
//!
//! Os arquivos de origem são de terceiros. Nada neles é executado nem tratado
//! como instrução, e as referências a outros arquivos não saem da pasta deles.

mod atlas;
pub mod blocks;
pub mod bvh;
pub mod cook;
pub mod dye;
pub mod fbx;
pub mod gltf;
pub mod image;
pub mod motion;
pub mod paint;
pub mod plant;
pub mod recipe;
mod rest;
mod scene;
mod simplify;
pub mod wreck;

use crate::{Credit, Material};
use cosmos_animation::{Skeleton, Transform};
use glam::{Affine3A, Vec2, Vec3};
use image::Image;
use std::fmt;

/// Erro de conversão, já na forma que a pessoa vai ler no terminal.
#[derive(Debug, PartialEq, Eq)]
pub struct ConvertError(String);

impl ConvertError {
    pub fn new(message: impl Into<String>) -> Self {
        Self(message.into())
    }
}
impl fmt::Display for ConvertError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}
impl std::error::Error for ConvertError {}
impl From<std::io::Error> for ConvertError {
    fn from(e: std::io::Error) -> Self {
        Self(e.to_string())
    }
}
impl From<crate::AssetError> for ConvertError {
    fn from(e: crate::AssetError) -> Self {
        Self(e.to_string())
    }
}
impl From<cosmos_animation::SkeletonError> for ConvertError {
    fn from(e: cosmos_animation::SkeletonError) -> Self {
        Self(e.to_string())
    }
}
impl From<cosmos_animation::ClipError> for ConvertError {
    fn from(e: cosmos_animation::ClipError) -> Self {
        Self(e.to_string())
    }
}
impl From<cosmos_animation::MissingPart> for ConvertError {
    fn from(e: cosmos_animation::MissingPart) -> Self {
        Self(e.to_string())
    }
}

/// O que qualquer importador entrega: metros, Y para cima, de frente para -Z,
/// em precisão cheia e sem nada derivado.
#[derive(Clone, Debug, Default)]
pub struct Scene {
    pub skeleton: Option<Skeleton>,
    pub meshes: Vec<Draft>,
    pub materials: Vec<Finish>,
    pub images: Vec<Image>,
    pub motions: Vec<Capture>,
    pub credits: Vec<Credit>,
    /// O que o arquivo tinha e não coube no formato, para quem converte saber.
    pub notes: Vec<String>,
}

/// Malha por importar. Os fluxos têm um valor por vértice.
#[derive(Clone, Debug, Default)]
pub struct Draft {
    pub name: String,
    pub positions: Vec<Vec3>,
    /// Vazio pede normais calculadas da superfície.
    pub normals: Vec<Vec3>,
    pub uvs: Vec<Vec2>,
    pub colors: Vec<[u8; 4]>,
    /// Juntas da paleta e pesos. Vazio em malha rígida.
    pub weights: Vec<Vec<(u16, f32)>>,
    /// Material e triângulos de cada parte.
    pub parts: Vec<(usize, Vec<u32>)>,
    /// Junta do esqueleto e matriz do modelo em repouso para ela.
    pub palette: Vec<(u16, Affine3A)>,
    /// Triângulos que bastam de perto. Vazio leva a malha inteira.
    pub finest: Option<usize>,
}

/// Material com as imagens ainda soltas, por índice em `Scene::images`.
#[derive(Clone, Debug, Default)]
pub struct Finish {
    pub material: Material,
    pub albedo: Option<usize>,
    /// Imagem à parte cujo vermelho é a opacidade.
    pub opacity: Option<usize>,
    pub normal: Option<usize>,
    pub gloss: Gloss,
    pub emission: Option<usize>,
    pub wear: Option<usize>,
}

/// De onde sai a aspereza. Os fluxos de trabalho antigos só trazem o brilho.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Gloss {
    #[default]
    None,
    /// Oclusão, aspereza e metal em vermelho, verde e azul.
    Orm(usize),
    Specular(usize),
}

/// Movimento por amostras, com o esqueleto em que foi gravado.
#[derive(Clone, Debug)]
pub struct Capture {
    pub name: String,
    pub skeleton: Skeleton,
    /// Corpo em pé e de frente, para o retarget. É o repouso se não houver.
    pub reference: Vec<Transform>,
    pub rate: f32,
    /// Poses locais, uma por amostra e em sequência.
    pub poses: Vec<Transform>,
}

/// Os formatos de origem olham para +Z.
pub(crate) fn half_turn() -> glam::Quat {
    glam::Quat::from_xyzw(0., 1., 0., 0.)
}
