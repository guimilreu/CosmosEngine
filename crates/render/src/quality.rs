//! As predefinições gráficas: tudo o que um nível pode mudar, num lugar só.
//!
//! As quatro saem da mesma cena. O que pesa no jogo fica de fora de propósito, e assim
//! nenhum nível o alcança: quem aparece e a que distância, até onde vão os mapas do sol e
//! dos focos, a luz da lanterna, a chuva, a neblina e o mato alto.

use crate::{area::Area, shaders::Text};
use std::borrow::Cow;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Quality {
    /// Pixels da imagem. Numa janela maior ela se amplia no fim, e a interface continua na
    /// resolução da tela.
    pub pixels: u32,
    /// Lado de cada mapa do sol e de cada foco, em pontos.
    pub sun_side: u32,
    pub beam_side: u32,
    pub samples: Samples,
    /// Pixels que a malha do cenário parado pode errar. Gente, veículo, objeto solto e
    /// mato alto ficam sempre em um.
    pub slack: f32,
    /// Parte do alcance do detalhe raso: tinta solta, parafuso, risco.
    pub detail: f32,
    /// Metros até onde a relva rasteira aparece. Adiante o chão já tem a cor dela.
    pub lawn: f32,
    /// Lado da maior textura de modelo. Só vale para o que ainda vai à placa.
    pub textures: u32,
    /// Leituras do filtro que mantém nítido o piso visto de raspão. Também só vale para o que
    /// ainda vai à placa.
    pub anisotropy: u16,
    pub upscaler: Upscaler,
}

/// Quem junta os quadros internos na imagem da tela.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Upscaler {
    /// `Temporal`, em qualquer placa.
    #[default]
    Engine,
    /// Da Apple. Onde não existe, vale o da engine.
    MetalFx,
}

/// Leituras por pixel. Entram nos sombreadores como constantes, para a placa abrir os
/// laços.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Samples {
    /// No mapa do sol: a procura de quem tapa, a sombra fina e a larga.
    pub sun: [u32; 3],
    /// No mapa do foco: a procura e a sombra. Sem procura não haveria sombra.
    pub beam: [u32; 2],
    /// Na sombra de contato: os passos até a luz e a fresta em volta.
    pub contact: [u32; 2],
    /// Na oclusão: as fatias e os passos de cada uma.
    pub occlusion: [u32; 2],
    /// Passos do reflexo na água parada.
    pub puddle: u32,
    /// Quadros que o antialiasing soma: `NO_SMOOTHING`, `EDGES_ONLY` ou quantos.
    pub history: u32,
}

/// Cada pixel sai como a cena o desenhou, serrilhado.
pub const NO_SMOOTHING: u32 = 0;
/// Alisa a borda dentro do próprio quadro, sem somar os anteriores.
pub const EDGES_ONLY: u32 = 1;
const WHOLE_HISTORY: u32 = 20;

/// Parte de cada lado da imagem que a cena desenha quando ninguém escolhe outra. A
/// reconstrução completa o resto.
pub const SCALE: f32 = 2. / 3.;

/// Uma tela de 1080p. Acima dela o custo cresce e o ganho mal se vê.
const FULL_HD: u32 = 1920 * 1080;

impl Quality {
    pub const LOW: Self = Self {
        pixels: FULL_HD,
        sun_side: 1536,
        beam_side: 512,
        samples: Samples {
            sun: [0, 3, 3],
            beam: [4, 3],
            contact: [4, 0],
            occlusion: [2, 2],
            // Com poucos passos o reflexo vira grão. Sem nenhum, a água espelha o céu.
            puddle: 0,
            history: WHOLE_HISTORY,
        },
        slack: 2.,
        detail: 0.5,
        lawn: 40.,
        textures: 512,
        anisotropy: 8,
        upscaler: Upscaler::Engine,
    };
    pub const MEDIUM: Self = Self {
        pixels: FULL_HD,
        sun_side: 1536,
        beam_side: 768,
        samples: Samples {
            sun: [4, 3, 5],
            beam: [5, 3],
            contact: [5, 3],
            occlusion: [2, 3],
            puddle: 12,
            history: WHOLE_HISTORY,
        },
        slack: 1.5,
        detail: 0.75,
        lawn: 70.,
        textures: 1024,
        anisotropy: 8,
        upscaler: Upscaler::Engine,
    };
    pub const HIGH: Self = Self {
        pixels: FULL_HD,
        samples: Samples {
            sun: [5, 4, 6],
            beam: [6, 4],
            contact: [6, 4],
            occlusion: [2, 4],
            puddle: 16,
            history: WHOLE_HISTORY,
        },
        lawn: 120.,
        ..Self::ULTRA
    };
    pub const ULTRA: Self = Self {
        pixels: u32::MAX,
        sun_side: 2048,
        beam_side: 1024,
        samples: Samples {
            sun: [6, 4, 8],
            beam: [6, 4],
            contact: [8, 4],
            occlusion: [3, 4],
            puddle: 20,
            history: WHOLE_HISTORY,
        },
        slack: 1.,
        detail: 1.,
        lawn: f32::MAX,
        textures: u32::MAX,
        anisotropy: 8,
        upscaler: Upscaler::Engine,
    };

    /// Lados da imagem para uma janela.
    pub fn image(&self, [width, height]: [u32; 2]) -> [u32; 2] {
        let whole = width as f32 * height as f32;
        let part = (self.pixels as f32 / whole).sqrt().min(1.);
        [width, height].map(|side| ((side as f32 * part).round() as u32).max(1))
    }
}

/// O nome por que os sombreadores chamam as constantes do nível e da área do mundo.
pub const FILE: &str = "quality.wgsl";

impl Samples {
    fn text(&self) -> String {
        let Self {
            sun: [sun_search, sun_thin, sun_wide],
            beam: [beam_search, beam_taps],
            contact: [contact_steps, creases],
            occlusion: [slices, slice_steps],
            puddle,
            history,
        } = self;
        let all = [
            ("SUN_SEARCH", sun_search),
            ("SUN_THIN", sun_thin),
            ("SUN_WIDE", sun_wide),
            ("BEAM_SEARCH", beam_search),
            ("BEAM_TAPS", beam_taps),
            ("CONTACT_STEPS", contact_steps),
            ("CREASES", creases),
            ("SLICES", slices),
            ("SLICE_STEPS", slice_steps),
            ("PUDDLE_STEPS", puddle),
            ("HISTORY", history),
        ];
        let line = |(name, count)| format!("const {name}:i32={count};\n");
        all.map(line).concat()
    }

    /// `text` com estas constantes no lugar de `FILE`.
    pub fn over<'a>(
        &self,
        area: &Area,
        text: Text<'a>,
    ) -> impl Fn(&str) -> Cow<'static, str> + use<'a> {
        let own = self.text() + &area.text();
        move |file| {
            if file == FILE {
                own.clone().into()
            } else {
                text(file)
            }
        }
    }
}

/// Acerto da imagem pronta, ao gosto de quem joga. Muda na hora, sem compilar nada. O padrão
/// não altera um pixel do que a cena revela.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Look {
    pub brightness: f32,
    pub contrast: f32,
    pub saturation: f32,
    pub sharpness: f32,
    pub vignette: f32,
    pub grain: f32,
    /// Parte do caminho de cada pixel no quadro que vira rastro.
    pub blur: f32,
    pub vision: Vision,
}

/// Troca de cor para quem não separa bem duas delas.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(u32)]
pub enum Vision {
    #[default]
    Full,
    Protan,
    Deutan,
    Tritan,
}

impl Default for Look {
    fn default() -> Self {
        Self {
            brightness: 1.,
            contrast: 1.,
            saturation: 1.,
            sharpness: 0.5,
            vignette: 1.,
            grain: 1.,
            blur: 0.,
            vision: Vision::Full,
        }
    }
}

impl Look {
    /// Como `Dial` o lê em post.wgsl.
    pub fn dial(&self) -> [[f32; 4]; 2] {
        [
            [
                self.brightness,
                self.contrast,
                self.saturation,
                self.sharpness,
            ],
            [
                self.vignette,
                self.grain,
                self.blur,
                self.vision as u32 as f32,
            ],
        ]
    }
}

#[cfg(test)]
pub const ALL: [Quality; 4] = [Quality::LOW, Quality::MEDIUM, Quality::HIGH, Quality::ULTRA];

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        engine::testing::gpu,
        shaders::{baked, joined},
    };
    use wgpu::{ErrorFilter, ShaderModuleDescriptor};

    #[test]
    fn a_heavier_level_never_shows_less() {
        for [light, heavy] in ALL.array_windows() {
            let counts = |q: &Quality| {
                let s = &q.samples;
                let own = [q.pixels, q.sun_side, q.beam_side, q.textures, s.puddle];
                let pairs = [s.beam, s.contact, s.occlusion].concat();
                [&own[..], &s.sun, &pairs].concat()
            };
            for (a, b) in counts(light).iter().zip(counts(heavy)) {
                assert!(*a <= b, "{light:?} {heavy:?}");
            }
            assert!(light.slack >= heavy.slack);
            assert!(light.detail <= heavy.detail && light.lawn <= heavy.lawn);
        }
        // Sem procura o foco mais próximo atravessaria a parede.
        assert!(ALL.iter().all(|q| q.samples.beam.iter().all(|n| *n > 0)));
    }

    #[test]
    fn every_level_compiles() {
        let (device, _) = gpu();
        for quality in ALL {
            let text = quality.samples.over(&Area::default(), &baked);
            let light = ["light.wgsl", "gpu/puddles.wgsl", "gpu/contact.wgsl"];
            let smooth = [NO_SMOOTHING, EDGES_ONLY, 8].map(|history| Samples {
                history,
                ..quality.samples
            });
            for samples in smooth {
                device.push_error_scope(ErrorFilter::Validation);
                let _ = device.create_shader_module(ShaderModuleDescriptor {
                    label: None,
                    source: joined(
                        &samples.over(&Area::default(), &baked),
                        &[FILE, "temporal.wgsl"],
                    ),
                });
                let error = pollster::block_on(device.pop_error_scope());
                assert!(error.is_none(), "{samples:?} {error:?}");
            }
            for files in [&light[..], &["occlusion.wgsl"]] {
                device.push_error_scope(ErrorFilter::Validation);
                let _ = device.create_shader_module(ShaderModuleDescriptor {
                    label: None,
                    source: joined(&text, &[&[FILE], files].concat()),
                });
                let error = pollster::block_on(device.pop_error_scope());
                assert!(error.is_none(), "{quality:?} {error:?}");
            }
        }
    }

    #[test]
    fn the_image_keeps_the_shape_of_the_window() {
        let [_, _, high, ultra] = ALL;
        assert_eq!(high.image([1920, 1080]), [1920, 1080]);
        assert_eq!(high.image([2560, 1440]), [1920, 1080]);
        assert_eq!(ultra.image([2940, 1912]), [2940, 1912]);
        let [width, height] = high.image([2940, 1912]);
        assert!((width as f32 / height as f32 - 2940. / 1912.).abs() < 0.002);
        assert!(width * height <= FULL_HD + width);
        assert_eq!(high.image([1, 1]), [1, 1]);
    }
}
