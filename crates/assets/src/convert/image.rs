//! Imagens de origem e a sequência de níveis que vai para o jogo.

use super::{
    ConvertError,
    blocks::{self, Texel},
};
use crate::{Encoding, Texture};
use glam::Vec3;

/// RGBA de 8 bits, com a primeira linha em cima.
#[derive(Clone, Debug, PartialEq)]
pub struct Image {
    pub name: String,
    pub width: usize,
    pub height: usize,
    pub pixels: Vec<[u8; 4]>,
}

pub type Cooked = (Texture, Vec<Vec<u8>>);

impl Image {
    pub fn new(
        name: String,
        width: usize,
        height: usize,
        pixels: Vec<[u8; 4]>,
    ) -> Result<Self, ConvertError> {
        if width == 0 || height == 0 || width.checked_mul(height) != Some(pixels.len()) {
            return Err(ConvertError::new(format!(
                "{name}: imagem com tamanho errado"
            )));
        }
        Ok(Self {
            name,
            width,
            height,
            pixels,
        })
    }

    /// TGA de 8, 24 ou 32 bits, com ou sem compressão por repetição.
    pub fn tga(name: String, bytes: &[u8]) -> Result<Self, ConvertError> {
        let broken = || ConvertError::new(format!("{name}: TGA inválido ou cortado"));
        let header = bytes.get(..18).ok_or_else(broken)?;
        let word = |i: usize| usize::from(u16::from_le_bytes([header[i], header[i + 1]]));
        let (kind, width, height) = (header[2], word(12), word(14));
        let depth = usize::from(header[16] / 8);
        let packed = kind == 10 || kind == 11;
        if header[1] != 0 || ![2, 3, 10, 11].contains(&kind) || ![1, 3, 4].contains(&depth) {
            return Err(ConvertError::new(format!(
                "{name}: tipo de TGA sem suporte"
            )));
        }
        let mut data = bytes
            .get(18 + usize::from(header[0])..)
            .ok_or_else(broken)?;
        let mut take = |count: usize| {
            let (taken, rest) = data.split_at_checked(count)?;
            data = rest;
            Some(taken)
        };
        let color = |p: &[u8]| match p {
            [v] => [*v, *v, *v, 255],
            [b, g, r] => [*r, *g, *b, 255],
            p => [p[2], p[1], p[0], p[3]],
        };
        let total = width * height;
        let mut pixels = Vec::new();
        while pixels.len() < total {
            let (count, repeated) = if packed {
                let head = take(1).ok_or_else(broken)?[0];
                (usize::from(head & 127) + 1, head & 128 != 0)
            } else {
                (total, false)
            };
            if repeated {
                let texel = color(take(depth).ok_or_else(broken)?);
                pixels.resize(pixels.len() + count, texel);
            } else {
                let run = take(count * depth).ok_or_else(broken)?;
                pixels.extend(run.chunks_exact(depth).map(color));
            }
        }
        pixels.truncate(total);
        // Sem o bit 5, a primeira linha do arquivo é a de baixo.
        if header[17] & 0x20 == 0 && width > 0 {
            pixels = pixels
                .chunks_exact(width)
                .rev()
                .flatten()
                .copied()
                .collect();
        }
        Self::new(name, width, height, pixels)
    }

    /// Reduz pela metade até caber em `limit` e ajusta os lados para múltiplos
    /// de 4, exigência da compressão em blocos. `light` diz que é cor.
    pub fn fitted(self, limit: usize, light: bool) -> Self {
        let mut size = (self.width, self.height);
        while size.0.max(size.1) > limit {
            size = (size.0 / 2, size.1 / 2);
        }
        let side = |v: usize| (v / 4 * 4).max(4);
        self.resized(side(size.0), side(size.1), light)
    }

    /// Média por área, em luz linear quando é cor. Só reduz ou repete; não
    /// inventa detalhe.
    pub(crate) fn resized(self, width: usize, height: usize, light: bool) -> Self {
        if (width, height) == (self.width, self.height) {
            return self;
        }
        let span = |i: usize, to: usize, from: usize| {
            let start = i * from / to;
            start..((i + 1) * from).div_ceil(to).max(start + 1).min(from)
        };
        let table: [f32; 256] = std::array::from_fn(|v| {
            let v = v as f32 / 255.;
            if light { linear(v) } else { v }
        });
        let back = |v: f32| {
            let v = if light { srgb(v) } else { v };
            (v * 255.).round() as u8
        };
        let mut pixels = Vec::with_capacity(width * height);
        for y in 0..height {
            for x in 0..width {
                let mut sum = [0_f32; 4];
                let mut count = 0.;
                for from_y in span(y, height, self.height) {
                    for from_x in span(x, width, self.width) {
                        let texel = self.pixels[from_y * self.width + from_x];
                        for c in 0..3 {
                            sum[c] += table[usize::from(texel[c])];
                        }
                        sum[3] += f32::from(texel[3]) / 255.;
                        count += 1.;
                    }
                }
                let [r, g, b, a] = sum.map(|v| v / count);
                pixels.push([back(r), back(g), back(b), (a * 255.).round() as u8]);
            }
        }
        Self {
            name: self.name,
            width,
            height,
            pixels,
        }
    }

    fn texels(&self) -> Vec<Texel> {
        let level = |v: u8| f32::from(v) / 255.;
        self.pixels.iter().map(|p| p.map(level)).collect()
    }

    /// Cor em sRGB, filtrada em luz linear. Com `cutoff`, os níveis menores
    /// mantêm a mesma fração recortada: sem isso a folhagem some ao longe.
    pub fn cook_color(&self, cutoff: Option<f32>) -> Cooked {
        let mut level = self.texels();
        for texel in &mut level {
            for c in &mut texel[..3] {
                *c = linear(*c);
            }
        }
        let covered = |pixels: &[Texel], cutoff: f32, gain: f32| {
            let kept = pixels.iter().filter(|p| p[3] * gain >= cutoff).count();
            kept as f32 / pixels.len() as f32
        };
        let full = cutoff.map(|cutoff| (cutoff, covered(&level, cutoff, 1.)));
        cook(self, Encoding::Color, level, true, |pixels| {
            let gain = full.map_or(1., |(cutoff, wanted)| {
                let (mut low, mut high) = (0.25, 8.);
                for _ in 0..12 {
                    let middle = 0.5 * (low + high);
                    if covered(pixels, cutoff, middle) < wanted {
                        low = middle;
                    } else {
                        high = middle;
                    }
                }
                high
            });
            // No nível cheio o ganho encontrado pode diferir de 1 por ruído.
            let gain = if pixels.len() == self.pixels.len() {
                1.
            } else {
                gain
            };
            pixels
                .iter()
                .map(|p| [srgb(p[0]), srgb(p[1]), srgb(p[2]), (p[3] * gain).min(1.)])
                .collect()
        })
    }

    /// Cor de um corpo: o alfa diz do que o texel é feito, e não quanto ele cobre.
    pub fn cook_body(&self) -> Cooked {
        let mut level = self.texels();
        for texel in &mut level {
            for c in &mut texel[..3] {
                *c = linear(*c);
            }
        }
        cook(self, Encoding::Color, level, false, |pixels| {
            let coded = |p: &Texel| [srgb(p[0]), srgb(p[1]), srgb(p[2]), p[3]];
            pixels.iter().map(coded).collect()
        })
    }

    /// Dados lineares, cada canal por si.
    pub fn cook_data(&self) -> Cooked {
        cook(
            self,
            Encoding::Data,
            self.texels(),
            false,
            <[Texel]>::to_vec,
        )
    }
}

/// Normal e acabamento juntos. O relevo que some em um nível menor vira
/// aspereza, em vez de uma superfície polida ao longe com brilho que cintila.
/// `finish` traz oclusão, aspereza e metal, e tem o tamanho da normal.
pub fn cook_relief(normal: &Image, finish: &Image) -> Result<(Cooked, Cooked), ConvertError> {
    if (normal.width, normal.height) != (finish.width, finish.height) {
        return Err(ConvertError::new(format!(
            "{} e {} têm tamanhos diferentes",
            normal.name, finish.name
        )));
    }
    let vectors: Vec<Texel> = normal
        .texels()
        .into_iter()
        .map(|p| {
            let v = Vec3::new(p[0], p[1], p[2]) * 2. - 1.;
            let v = Vec3::new(v.x, v.y, v.z.max(0.05)).normalize();
            [v.x, v.y, v.z, 0.]
        })
        .collect();
    let levels = pyramid(vectors, normal.width, normal.height, true);
    let mut index = 0;
    let rough = cook(finish, Encoding::Data, finish.texels(), true, |pixels| {
        let (vectors, ..) = &levels[index];
        index += 1;
        let pairs = pixels.iter().zip(vectors);
        pairs
            .map(|(p, n)| {
                let flat = 1. - Vec3::new(n[0], n[1], n[2]).length().min(1.);
                let spread = (p[1].powi(4) + 0.9 * flat).powf(0.25);
                [p[0], spread.min(1.), p[2], 1.]
            })
            .collect()
    });
    let vectors = levels[0].0.clone();
    let relief = cook(normal, Encoding::Normal, vectors, true, |pixels| {
        pixels
            .iter()
            .map(|n| {
                let v = Vec3::new(n[0], n[1], n[2]).normalize_or(Vec3::Z);
                [v.x * 0.5 + 0.5, v.y * 0.5 + 0.5, 0., 0.]
            })
            .collect()
    });
    Ok((relief, rough))
}

/// Comprime todos os níveis. `finish` prepara cada um para gravar.
fn cook(
    source: &Image,
    encoding: Encoding,
    pixels: Vec<Texel>,
    weighed: bool,
    mut finish: impl FnMut(&[Texel]) -> Vec<Texel>,
) -> Cooked {
    let codec = match encoding {
        Encoding::Normal => blocks::bc5,
        Encoding::Color | Encoding::Data => blocks::bc7,
        Encoding::Plain => unreachable!("arquivo só leva textura comprimida"),
    };
    let levels: Vec<Vec<u8>> = pyramid(pixels, source.width, source.height, weighed)
        .iter()
        .map(|(pixels, width, height)| blocks::compress(&finish(pixels), *width, *height, codec))
        .collect();
    let texture = Texture {
        name: source.name.clone(),
        encoding,
        width: source.width as u32,
        height: source.height as u32,
        mips: levels.len() as u32,
    };
    (texture, levels)
}

/// Níveis até 1×1. Quando `weighed`, a cor pesa pela cobertura, para o vão
/// transparente entre as folhas não tingir a borda delas.
fn pyramid(
    pixels: Vec<Texel>,
    width: usize,
    height: usize,
    weighed: bool,
) -> Vec<(Vec<Texel>, usize, usize)> {
    let mut levels = vec![(pixels, width, height)];
    while let Some((pixels, width, height)) = levels.last()
        && (*width > 1 || *height > 1)
    {
        let (across, down) = ((width / 2).max(1), (height / 2).max(1));
        let mut half = Vec::with_capacity(across * down);
        for y in 0..down {
            for x in 0..across {
                let at = |dx: usize, dy: usize| {
                    let (x, y) = ((x * 2 + dx).min(width - 1), (y * 2 + dy).min(height - 1));
                    pixels[y * width + x]
                };
                let group = [at(0, 0), at(1, 0), at(0, 1), at(1, 1)];
                let weight = |p: &Texel| if weighed { p[3] + 1e-4 } else { 1. };
                let covered: f32 = group.iter().map(weight).sum();
                let mean = |c: usize| group.iter().map(|p| p[c] * weight(p)).sum::<f32>() / covered;
                let alpha = group.iter().map(|p| p[3]).sum::<f32>() / 4.;
                half.push([mean(0), mean(1), mean(2), alpha]);
            }
        }
        levels.push((half, across, down));
    }
    levels
}

pub(super) fn linear(c: f32) -> f32 {
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}
pub(super) fn srgb(c: f32) -> f32 {
    if c <= 0.003_130_8 {
        c * 12.92
    } else {
        1.055 * c.powf(1. / 2.4) - 0.055
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::convert::blocks::tests::{decode_bc5, decode_bc7};

    fn image(width: usize, height: usize, texel: impl Fn(usize, usize) -> [u8; 4]) -> Image {
        let pixels = (0..width * height)
            .map(|i| texel(i % width, i / width))
            .collect();
        Image::new("teste".into(), width, height, pixels).unwrap()
    }

    #[test]
    fn the_class_of_a_texel_does_not_weigh_its_color() {
        // Metade roupa azul, metade pele.
        let (cloth, skin) = ([20, 40, 200, 85], [200, 150, 120, 170]);
        let body = image(16, 16, |x, _| if x < 8 { cloth } else { skin });
        let (texture, levels) = body.cook_body();
        let last = decode_bc7(&levels[texture.mips as usize - 1])[0];
        for c in 0..4 {
            let [a, b] = [cloth[c], skin[c]].map(|v| f32::from(v) / 255.);
            let mean = if c == 3 {
                0.5 * (a + b)
            } else {
                srgb(0.5 * (linear(a) + linear(b)))
            };
            let got = last[c];
            assert!((got - mean).abs() < 0.02, "canal {c}: {got} e {mean}");
        }
    }

    #[test]
    fn tga_reads_both_origins_and_both_packings() {
        // 2×2 de 24 bits, linha de baixo primeiro: azul e verde embaixo,
        // vermelho e branco em cima.
        let mut plain = vec![0; 18];
        (plain[2], plain[12], plain[14], plain[16]) = (2, 2, 2, 24);
        let body = [255, 0, 0, 0, 255, 0, 0, 0, 255, 255, 255, 255];
        plain.extend(body);
        let read = Image::tga("a".into(), &plain).unwrap();
        let (red, white) = ([255, 0, 0, 255], [255; 4]);
        let (blue, green) = ([0, 0, 255, 255], [0, 255, 0, 255]);
        assert_eq!(read.pixels, [red, white, blue, green]);
        plain[17] = 0x20;
        let read = Image::tga("a".into(), &plain).unwrap();
        assert_eq!(read.pixels, [blue, green, red, white]);

        // 4×1 de 32 bits: três repetidos e um solto.
        let mut packed = vec![0; 18];
        (packed[2], packed[12], packed[14], packed[16]) = (10, 4, 1, 32);
        packed.extend([0x82, 1, 2, 3, 4, 0x00, 5, 6, 7, 8]);
        let read = Image::tga("b".into(), &packed).unwrap();
        assert_eq!(read.pixels[..3], [[3, 2, 1, 4]; 3]);
        assert_eq!(read.pixels[3], [7, 6, 5, 8]);

        for length in 0..packed.len() {
            assert!(Image::tga("c".into(), &packed[..length]).is_err());
        }
        packed[12..16].fill(255);
        assert!(Image::tga("d".into(), &packed).is_err());
    }

    #[test]
    fn color_levels_average_light_and_not_the_encoded_value() {
        let checker = image(8, 8, |x, y| {
            if (x + y) % 2 == 0 {
                [255; 4]
            } else {
                [0, 0, 0, 255]
            }
        });
        let (texture, levels) = checker.cook_color(None);
        assert_eq!((texture.mips, levels.len()), (4, 4));
        for (i, level) in levels.iter().enumerate() {
            assert_eq!(level.len(), texture.level_bytes(i as u32));
        }
        // Metade da luz é 0,735 em sRGB, e não 0,5.
        let middle = decode_bc7(&levels[1])[0][0];
        assert!((middle - 0.735).abs() < 0.01, "{middle}");
    }

    #[test]
    fn cutout_keeps_its_coverage_in_the_distance() {
        // Folhas finas: um texel opaco em cada quatro.
        let leaves = image(64, 64, |x, y| {
            let leaf = x % 4 == 0;
            [40, (60 + y) as u8, 20, if leaf { 255 } else { 0 }]
        });
        let (_, levels) = leaves.cook_color(Some(0.5));
        let blocks = levels[2].as_chunks::<16>().0.iter();
        let blocks = blocks.map(|block| decode_bc7(block));
        let texels: Vec<Texel> = blocks.flatten().collect();
        let kept = texels.iter().filter(|p| p[3] >= 0.5).count() as f32;
        assert!(kept / texels.len() as f32 > 0.24);
        // O vão transparente não escurece nem clareia a folha.
        assert!(texels.iter().all(|p| (p[0] - 40. / 255.).abs() < 0.02));
    }

    #[test]
    fn relief_that_disappears_becomes_roughness() {
        let bumps = image(16, 16, |x, _| {
            if x % 2 == 0 {
                [217, 128, 217, 255]
            } else {
                [38, 128, 217, 255]
            }
        });
        let finish = image(16, 16, |_, _| [255, 64, 0, 255]);
        let ((normal, normals), (_, finishes)) = cook_relief(&bumps, &finish).unwrap();
        assert_eq!(normal.encoding, Encoding::Normal);
        let near = decode_bc5(&normals[0]);
        assert!((near[0][0] - 0.85).abs() < 0.02 && (near[1][0] - 0.15).abs() < 0.02);
        let far = decode_bc5(&normals[1]);
        assert!((far[0][0] - 0.5).abs() < 0.01);
        let [near, far] = [0, 1].map(|level| decode_bc7(&finishes[level][..16]));
        assert!((near[0][1] - 0.25).abs() < 0.02, "{}", near[0][1]);
        assert!(far[0][1] > 0.6, "{}", far[0][1]);
    }

    #[test]
    fn odd_sizes_become_multiples_of_four() {
        let odd = image(1022, 511, |x, _| [(x / 4) as u8, 0, 0, 255]).fitted(512, false);
        assert_eq!((odd.width, odd.height), (508, 252));
        assert!(odd.pixels[507][0] > 250);
        let small = image(3, 9, |_, _| [9; 4]).fitted(2048, false);
        assert_eq!((small.width, small.height), (4, 8));
        assert_eq!(small.pixels[0], [9; 4]);
    }
}
