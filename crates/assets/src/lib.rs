//! Cosmos Engine · assets
//!
//! Formato dos modelos, texturas e movimentos do jogo, com leitor que confere
//! cada byte antes de usar. O conversor offline, com as bibliotecas de
//! importação, só existe com o recurso `convert`.

#[cfg(feature = "convert")]
pub mod convert;
mod format;
mod mesh;
mod package;
mod surface;

pub use format::{AssetError, VERSION};
pub use mesh::{
    Frame, Geometry, Influence, Lod, Mesh, Paint, Section, Skin, from_rows, influences, rows,
};
pub use package::{Asset, Catalog, Credit, Package, credits};
pub use surface::{ALBEDO, EMISSION, Encoding, FINISH, Material, NORMAL, Surface, Texture, WEAR};
