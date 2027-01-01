//! Compressão de textura em blocos de 4×4. Mesmo algoritmo de
//! tools/pack_surfaces.cpp, que gerou as superfícies de `assets/surfaces`.

pub type Texel = [f32; 4];
type Block = [Texel; 16];

const WEIGHTS: [i32; 16] = [0, 4, 9, 13, 17, 21, 26, 30, 34, 38, 43, 47, 51, 55, 60, 64];

/// BC7 só no modo 6: um segmento RGBA por bloco, com 16 passos.
pub fn bc7(block: &Block) -> [u8; 16] {
    let mut mean = [0.; 4];
    for p in block {
        for c in 0..4 {
            mean[c] += p[c] / 16.;
        }
    }
    // Direção principal das cores do bloco, por iteração de potência.
    let mut spread = [[0_f32; 4]; 4];
    for p in block {
        for i in 0..4 {
            for j in 0..4 {
                spread[i][j] += (p[i] - mean[i]) * (p[j] - mean[j]);
            }
        }
    }
    let dot = |a: &Texel, b: &Texel| (0..4).map(|c| a[c] * b[c]).sum::<f32>();
    // Parte do canal que mais varia: de um palpite fixo, um bloco com cores
    // opostas nele daria zero e perderia a direção.
    let widest = (0..4).max_by(|&a, &b| spread[a][a].total_cmp(&spread[b][b]));
    let mut axis = widest.map_or([1.; 4], |c| spread[c]);
    if dot(&axis, &axis) < 1e-9 {
        axis = [1.; 4];
    }
    for _ in 0..8 {
        let next = [0, 1, 2, 3].map(|i| dot(&spread[i], &axis));
        let length = dot(&next, &next);
        if length < 1e-9 {
            break;
        }
        axis = next.map(|v| v / length.sqrt());
    }
    let (mut low, mut high) = (f32::MAX, f32::MIN);
    for p in block {
        let t = (0..4).map(|c| (p[c] - mean[c]) * axis[c]).sum::<f32>();
        (low, high) = (low.min(t), high.max(t));
    }
    let length = dot(&axis, &axis);
    let along = |t: f32| [0, 1, 2, 3].map(|c| mean[c] + axis[c] * t / length);
    let mut ends = [along(low), along(high)];

    struct Fit {
        error: f32,
        ends: [[i32; 4]; 2],
        parity: [i32; 2],
        steps: [usize; 16],
    }
    let mut best: Option<Fit> = None;
    for _ in 0..3 {
        let mut round: Option<(f32, [usize; 16])> = None;
        for bits in 0..4 {
            let parity = [bits & 1, bits >> 1];
            let quantized = [0, 1].map(|e| {
                ends[e].map(|v| (((v * 255. - parity[e] as f32) / 2.).round() as i32).clamp(0, 127))
            });
            let palette = WEIGHTS.map(|w| {
                [0, 1, 2, 3].map(|c| {
                    let a = quantized[0][c] * 2 + parity[0];
                    let b = quantized[1][c] * 2 + parity[1];
                    (((64 - w) * a + w * b + 32) >> 6) as f32
                })
            });
            let mut error = 0.;
            let mut steps = [0; 16];
            for (step, p) in steps.iter_mut().zip(block) {
                let mut nearest = f32::MAX;
                for (i, color) in palette.iter().enumerate() {
                    let d: f32 = (0..4).map(|c| (color[c] - p[c] * 255.).powi(2)).sum();
                    if d < nearest {
                        nearest = d;
                        *step = i;
                    }
                }
                error += nearest;
            }
            if round.as_ref().is_none_or(|r| error < r.0) {
                round = Some((error, steps));
            }
            if best.as_ref().is_none_or(|b| error < b.error) {
                best = Some(Fit {
                    error,
                    ends: quantized,
                    parity,
                    steps,
                });
            }
        }
        // Mínimos quadrados para os extremos, com os passos já escolhidos.
        let Some((_, steps)) = round else { break };
        let (mut aa, mut ab, mut bb) = (0., 0., 0.);
        let (mut u, mut v) = ([0.; 4], [0.; 4]);
        for (&step, p) in steps.iter().zip(block) {
            let t = WEIGHTS[step] as f32 / 64.;
            aa += (1. - t) * (1. - t);
            ab += t * (1. - t);
            bb += t * t;
            for c in 0..4 {
                u[c] += (1. - t) * p[c];
                v[c] += t * p[c];
            }
        }
        let det: f32 = aa * bb - ab * ab;
        if det.abs() < 1e-5 {
            break;
        }
        ends = [
            [0, 1, 2, 3].map(|c| ((bb * u[c] - ab * v[c]) / det).clamp(0., 1.)),
            [0, 1, 2, 3].map(|c| ((aa * v[c] - ab * u[c]) / det).clamp(0., 1.)),
        ];
    }
    let Some(mut fit) = best else { return [0; 16] };
    // O primeiro texel não guarda o bit alto do passo: inverter o segmento o
    // deixa sempre zerado.
    if fit.steps[0] > 7 {
        fit.ends.swap(0, 1);
        fit.parity.swap(0, 1);
        fit.steps = fit.steps.map(|step| 15 - step);
    }
    let mut bits = 64_u128;
    let mut at = 7;
    let mut put = |value: u128, count: u32| {
        bits |= value << at;
        at += count;
    };
    for c in 0..4 {
        for end in fit.ends {
            put(end[c] as u128, 7);
        }
    }
    fit.parity.into_iter().for_each(|p| put(p as u128, 1));
    for (k, &step) in fit.steps.iter().enumerate() {
        put(step as u128, if k == 0 { 3 } else { 4 });
    }
    bits.to_le_bytes()
}

fn bc4(block: &Block, channel: usize) -> [u8; 8] {
    let values = block.map(|p| p[channel] * 255.);
    let bound = |pick: fn(f32, f32) -> f32, from| {
        let v: f32 = values.into_iter().fold(from, pick);
        v.round().clamp(0., 255.) as u8
    };
    let (mut top, mut bottom) = (bound(f32::max, f32::MIN), bound(f32::min, f32::MAX));
    if top == bottom {
        if top < 255 {
            top += 1;
        } else {
            bottom -= 1;
        }
    }
    let range = f32::from(top) - f32::from(bottom);
    let mut bits = 0_u64;
    for (k, value) in values.into_iter().enumerate() {
        let step = ((f32::from(top) - value) * 7. / range)
            .round()
            .clamp(0., 7.) as u64;
        let code = match step {
            0 => 0,
            7 => 1,
            step => step + 1,
        };
        bits |= code << (3 * k);
    }
    let mut out = [0; 8];
    (out[0], out[1]) = (top, bottom);
    out[2..].copy_from_slice(&bits.to_le_bytes()[..6]);
    out
}

/// BC5: vermelho e verde, cada um com 8 níveis por bloco.
pub fn bc5(block: &Block) -> [u8; 16] {
    let mut out = [0; 16];
    out[..8].copy_from_slice(&bc4(block, 0));
    out[8..].copy_from_slice(&bc4(block, 1));
    out
}

/// Comprime uma imagem inteira em todos os núcleos. As bordas que não fecham
/// um bloco repetem o último texel.
pub fn compress(
    pixels: &[Texel],
    width: usize,
    height: usize,
    codec: fn(&Block) -> [u8; 16],
) -> Vec<u8> {
    let (across, down) = (width.div_ceil(4), height.div_ceil(4));
    let mut out = vec![0; across * down * 16];
    let threads = std::thread::available_parallelism().map_or(1, usize::from);
    let rows = down.div_ceil(threads);
    std::thread::scope(|scope| {
        for (part, chunk) in out.chunks_mut(rows * across * 16).enumerate() {
            scope.spawn(move || {
                for (i, block) in chunk.as_chunks_mut().0.iter_mut().enumerate() {
                    let (bx, by) = (i % across, part * rows + i / across);
                    let mut texels = [[0.; 4]; 16];
                    for (k, texel) in texels.iter_mut().enumerate() {
                        let x = (bx * 4 + k % 4).min(width - 1);
                        let y = (by * 4 + k / 4).min(height - 1);
                        *texel = pixels[y * width + x];
                    }
                    *block = codec(&texels);
                }
            });
        }
    });
    out
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// Decodificador do modo 6, escrito da especificação e não do codificador.
    pub(crate) fn decode_bc7(bytes: &[u8]) -> Block {
        let bits = u128::from_le_bytes(bytes.try_into().unwrap());
        let take = |at: u32, count: u32| (bits >> at & ((1 << count) - 1)) as i32;
        assert_eq!(take(0, 7), 64, "modo diferente de 6");
        let ends = [0, 1]
            .map(|e| [0, 1, 2, 3].map(|c| take(7 + 14 * c + 7 * e, 7) << 1 | take(63 + e, 1)));
        let mut out = [[0.; 4]; 16];
        for (k, texel) in out.iter_mut().enumerate() {
            let step = match k as u32 {
                0 => take(65, 3),
                k => take(64 + 4 * k, 4),
            };
            let w = WEIGHTS[step as usize];
            for c in 0..4 {
                texel[c] = ((ends[0][c] * (64 - w) + ends[1][c] * w + 32) >> 6) as f32 / 255.;
            }
        }
        out
    }

    pub(crate) fn decode_bc5(bytes: &[u8]) -> Block {
        let mut out = [[0.; 4]; 16];
        for channel in 0..2 {
            let part = &bytes[channel * 8..][..8];
            let (a, b) = (f32::from(part[0]), f32::from(part[1]));
            let mut wide = [0; 8];
            wide[..6].copy_from_slice(&part[2..]);
            let bits = u64::from_le_bytes(wide);
            for (k, texel) in out.iter_mut().enumerate() {
                let code = (bits >> (3 * k) & 7) as f32;
                let value = match code as u32 {
                    0 => a,
                    1 => b,
                    _ => ((8. - code) * a + (code - 1.) * b) / 7.,
                };
                texel[channel] = value / 255.;
            }
        }
        out
    }

    fn worst(a: &Block, b: &Block, channels: usize) -> f32 {
        let pairs = a.iter().zip(b);
        pairs
            .flat_map(|(a, b)| (0..channels).map(move |c| (a[c] - b[c]).abs()))
            .fold(0., f32::max)
    }

    #[test]
    fn flat_and_gradient_blocks_survive() {
        let flat = [[0.2, 0.5, 0.8, 1.]; 16];
        assert!(worst(&decode_bc7(&bc7(&flat)), &flat, 4) < 0.004);
        let mut gradient = flat;
        for (k, texel) in gradient.iter_mut().enumerate() {
            let t = k as f32 / 15.;
            *texel = [t, 0.3 + 0.4 * t, 1. - t, 1.];
        }
        assert!(worst(&decode_bc7(&bc7(&gradient)), &gradient, 4) < 0.012);
        assert!(worst(&decode_bc5(&bc5(&gradient)), &gradient, 2) < 0.075);
        // Metade recortada, como a borda de uma folha.
        let mut edge = flat;
        edge[..8].fill([0.2, 0.5, 0.8, 0.]);
        assert!(worst(&decode_bc7(&bc7(&edge)), &edge, 4) < 0.01);
    }

    #[test]
    fn a_whole_image_lands_in_the_right_place() {
        let (width, height) = (24, 12);
        let pixels: Vec<Texel> = (0..width * height)
            .map(|i| {
                let (x, y) = (i % width, i / width);
                [(x / 4) as f32 / 8., (y / 4) as f32 / 4., 0.5, 1.]
            })
            .collect();
        let bytes = compress(&pixels, width, height, bc7);
        assert_eq!(bytes.len(), 6 * 3 * 16);
        for by in 0..3 {
            for bx in 0..6 {
                let block = decode_bc7(&bytes[(by * 6 + bx) * 16..][..16]);
                let expected = [[bx as f32 / 8., by as f32 / 4., 0.5, 1.]; 16];
                assert!(worst(&block, &expected, 4) < 0.004, "{bx} {by}");
            }
        }
        // Nível de 2×1: um bloco só, com o canto repetido.
        let tiny = compress(&[[1., 0., 0., 1.], [0., 1., 0., 1.]], 2, 1, bc7);
        let block = decode_bc7(&tiny);
        assert!(block[0][0] > 0.99 && block[15][1] > 0.99);
    }
}
