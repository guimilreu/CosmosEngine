//! A parte gráfica da engine, em metros, +Y para cima, frente em −Z.
//!
//! O jogo entrega um `World` ao abrir e uma `Picture` por quadro. A engine não sabe o que é
//! casa, gente ou carro: só vê malhas, modelos, luzes e clima.

mod area;
mod camera;
mod capture;
mod casters;
pub mod engine;
#[cfg(feature = "checks")]
mod flush;
mod gpu;
mod gpu_timer;
mod indirect;
mod materials;
pub mod mesh;
#[cfg(target_os = "macos")]
mod metalfx;
pub mod pieces;
#[cfg(feature = "checks")]
mod post;
mod quality;
mod rooms;
mod sectors;
mod shaders;
mod temporal;
mod trace;
mod weather;

pub use area::Area;
pub use camera::Camera;
pub use casters::Gloom;
pub use glam;
pub use gpu::{
    Cast, Changed, Kind, Light, Measure, PUDDLES, Panes, Picture, Puddle, Renderer, Result, Studio,
    World,
};
pub use indirect::Shell;
pub use materials::{damaged, own as surfaces};
pub use mesh::Mesh;
pub use quality::{EDGES_ONLY, Look, NO_SMOOTHING, Quality, SCALE, Samples, Upscaler, Vision};
pub use rooms::spread;
pub use shaders::Text;
pub use weather::Weather;

/// Onde estão os sombreadores, para a ferramenta que os relê sem recompilar.
pub const SOURCES: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/src");

/// Regras que todo mundo tem de cumprir. Cada uma entra em pânico e diz onde falhou: o jogo as
/// chama nos testes dele, com a própria malha.
#[cfg(feature = "checks")]
pub mod checks {
    pub use crate::{
        casters::every_map_casts_the_same_shadow,
        flush::no_two_faces_in_sight_share_a_plane,
        gpu::fits_in_its_buffer,
        indirect::tests::{Rooms, Street, noon_shade_keeps_its_light_and_night_is_dark},
        mesh::packs_without_loss,
        pieces::tests::every_level_shows_the_drawing,
        trace::{Face, Tree},
    };
}
