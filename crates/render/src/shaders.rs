//! O texto dos sombreadores de cor, pelo caminho dentro de `src`.
//!
//! A biblioteca só conhece o que foi compilado com ela. Quem acerta luz e material sem
//! recompilar é `examples/people.rs`, que lê o disco e entrega o que leu a
//! `Renderer::repaint`.

use crate::engine::{LIT, Texts};
use std::borrow::Cow;
use wgpu::ShaderSource;

/// Diz o texto de um arquivo.
pub type Text<'a> = &'a dyn Fn(&str) -> Cow<'static, str>;

/// O texto compilado com o jogo.
pub fn baked(file: &str) -> Cow<'static, str> {
    let engine = Texts::default();
    let text = match file {
        "light.wgsl" => include_str!("light.wgsl"),
        "occlusion.wgsl" => include_str!("occlusion.wgsl"),
        "post.wgsl" => include_str!("post.wgsl"),
        "temporal.wgsl" => include_str!("temporal.wgsl"),
        "engine/geometry.wgsl" => engine.geometry,
        "engine/fade.wgsl" => engine.fade,
        "engine/surface.wgsl" => engine.surface,
        "engine/shading.wgsl" => engine.shading,
        "engine/crafted.wgsl" => engine.crafted,
        "engine/resolve.wgsl" => engine.resolve,
        "engine/lit.wgsl" => LIT,
        "gpu/contact.wgsl" => include_str!("gpu/contact.wgsl"),
        "gpu/details.wgsl" => include_str!("gpu/details.wgsl"),
        "gpu/puddles.wgsl" => include_str!("gpu/puddles.wgsl"),
        "gpu/rain.wgsl" => include_str!("gpu/rain.wgsl"),
        _ => unreachable!("falta {file} na lista"),
    };
    text.into()
}

/// Um depois do outro, num texto só.
pub fn joined(text: Text<'_>, files: &[&str]) -> ShaderSource<'static> {
    let parts: Vec<_> = files.iter().map(|file| text(file)).collect();
    ShaderSource::Wgsl(parts.concat().into())
}
