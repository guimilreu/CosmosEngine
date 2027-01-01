//! Subida de um arquivo para a placa em pedaços, para não prender um quadro.

use super::{Detail, Engine, Full, Model, Part, surface};
use cosmos_assets::{Geometry, Package, Section};
use glam::Vec3A;
use std::ops::Range;
use wgpu::{Device, Queue, Texture};

/// Arquivo na placa. Serve para `Engine::unload`.
#[derive(Debug)]
pub struct Loaded {
    /// Números dos modelos, na ordem das malhas do arquivo.
    pub models: Range<usize>,
    looks: Range<usize>,
}

/// Arquivo a caminho da placa.
pub struct Upload {
    package: Package,
    /// O que falta, de trás para a frente.
    pieces: Vec<Piece>,
    levels: Vec<Vec<Detail>>,
    textures: Vec<Texture>,
}

/// Menor parte que sobe de uma vez.
#[derive(Clone, Copy)]
enum Piece {
    Geometry {
        mesh: usize,
        level: usize,
    },
    Mip {
        texture: usize,
        level: usize,
        band: u32,
    },
}

/// Triângulos a partir dos quais um trecho se parte.
pub(super) const MOST: usize = 8192;

/// Parte os trechos grandes das malhas rígidas em pedaços juntos no espaço, para o que
/// fica fora da vista não se desenhar. É para o cenário: de perto uma árvore tem cem mil
/// triângulos, e a tela mostra um canto dela.
pub fn cut(package: &mut Package) {
    let levels = package.geometry.iter_mut().flatten();
    for geometry in levels.filter(|geometry| geometry.reach == 0) {
        let Geometry {
            positions,
            indices,
            sections,
            ..
        } = geometry;
        let middle = |face: &[u32; 3]| -> Vec3A {
            let corners = face.map(|i| Vec3A::from(positions[i as usize]));
            corners.into_iter().sum()
        };
        *sections = std::mem::take(sections)
            .into_iter()
            .flat_map(|whole| {
                let (first, count) = (whole.first as usize, whole.count as usize);
                let faces = indices[first..first + count].as_chunks_mut::<3>().0;
                let mut first = whole.first;
                halves(faces, &middle).into_iter().map(move |faces| {
                    let count = faces as u32 * 3;
                    first += count;
                    Section {
                        first: first - count,
                        count,
                        ..whole
                    }
                })
            })
            .collect();
    }
}

/// Ordena os triângulos em pedaços de até `MOST` e devolve o tamanho de cada um. Dentro do
/// pedaço vale a ordem de antes, que é a que o cache de vértices da placa aproveita. Cada
/// corte é ao meio, pela conta, e por isso eles sempre acabam.
fn halves(faces: &mut [[u32; 3]], middle: &impl Fn(&[u32; 3]) -> Vec3A) -> Vec<usize> {
    if faces.len() <= MOST {
        return vec![faces.len()];
    }
    let centers: Vec<_> = faces.iter().map(middle).collect();
    let nothing = (Vec3A::INFINITY, Vec3A::NEG_INFINITY);
    let (low, high) = centers
        .iter()
        .fold(nothing, |(low, high), p| (low.min(*p), high.max(*p)));
    let axis = (high - low).max_position();
    let half = faces.len() / 2;
    let mut order: Vec<_> = (0..faces.len()).collect();
    let along = |i: &usize| centers[*i][axis];
    order.select_nth_unstable_by(half, |a, b| along(a).total_cmp(&along(b)).then(a.cmp(b)));
    let (near, far) = order.split_at_mut(half);
    near.sort_unstable();
    far.sort_unstable();
    let sorted: Vec<_> = near.iter().chain(&*far).map(|&i| faces[i]).collect();
    faces.copy_from_slice(&sorted);
    let (near, far) = faces.split_at_mut(half);
    [halves(near, middle), halves(far, middle)].concat()
}

/// Caixa de um trecho. A de uma malha com pele não serve: a pose a muda.
fn bounds(geometry: &Geometry, section: &Section) -> [Vec3A; 2] {
    let first = section.first as usize;
    let corners = &geometry.indices[first..first + section.count as usize];
    let points = corners
        .iter()
        .map(|&i| Vec3A::from(geometry.positions[i as usize]));
    points.fold([Vec3A::INFINITY, Vec3A::NEG_INFINITY], |[low, high], p| {
        [low.min(p), high.max(p)]
    })
}

impl Upload {
    /// `side` é o lado da maior textura que sobe.
    pub fn new(mut package: Package, side: u32) -> Self {
        let textures = package.catalog.textures.iter_mut();
        for (info, mips) in textures.zip(&mut package.mips) {
            // A placa só aceita textura comprimida que comece em blocos inteiros.
            let whole = (0..info.mips).take_while(|level| {
                let (width, height) = info.level(*level);
                width.is_multiple_of(4) && height.is_multiple_of(4)
            });
            let fits = |level: &u32| {
                let (width, height) = info.level(*level);
                width.max(height) <= side
            };
            let first = whole.clone().find(fits).or(whole.last()).unwrap_or(0);
            (info.width, info.height) = info.level(first);
            info.mips -= first;
            mips.drain(..first as usize);
        }
        let geometry = package.geometry.iter().enumerate();
        let geometry = geometry.flat_map(|(mesh, levels)| {
            (0..levels.len()).map(move |level| Piece::Geometry { mesh, level })
        });
        let textures = package.catalog.textures.iter().enumerate();
        let mips = textures.flat_map(|(texture, info)| {
            let bands = |level| (0..surface::bands(info, level as u32)).map(move |b| (level, b));
            (0..package.mips[texture].len())
                .flat_map(bands)
                .map(move |(level, band)| Piece::Mip {
                    texture,
                    level,
                    band,
                })
        });
        let mut pieces: Vec<_> = geometry.chain(mips).collect();
        pieces.reverse();
        Self {
            pieces,
            levels: package.geometry.iter().map(|_| Vec::new()).collect(),
            textures: Vec::new(),
            package,
        }
    }
}

impl Engine {
    /// Sobe o arquivo inteiro agora.
    pub fn load(
        &mut self,
        device: &Device,
        queue: &Queue,
        package: Package,
    ) -> Result<Loaded, Full> {
        let mut upload = Upload::new(package, self.textures);
        if let Err(full) = self.advance(device, queue, &mut upload, &mut { u64::MAX }) {
            self.cancel(upload);
            return Err(full);
        }
        Ok(self.settle(device, upload))
    }

    /// Sobe pedaços até gastar `bytes` e diz se acabou. O último pedaço pode
    /// passar da conta. Se a geometria não couber, dá para liberar espaço e
    /// chamar de novo.
    pub fn advance(
        &mut self,
        device: &Device,
        queue: &Queue,
        upload: &mut Upload,
        bytes: &mut u64,
    ) -> Result<bool, Full> {
        while let Some(&piece) = upload.pieces.last() {
            if *bytes == 0 {
                return Ok(false);
            }
            let package = &upload.package;
            let size = match piece {
                Piece::Geometry { mesh, level } => {
                    let geometry = &package.geometry[mesh][level];
                    let slice = self.pool.upload(queue, geometry).ok_or(Full)?;
                    let split = geometry.reach == 0 && geometry.indices.len() > MOST * 3;
                    let parts = geometry.sections.iter().map(|section| {
                        let start = slice.indices.start + section.first;
                        Part {
                            look: section.material,
                            indices: start..start + section.count,
                            bounds: if split {
                                bounds(geometry, section)
                            } else {
                                Default::default()
                            },
                        }
                    });
                    upload.levels[mesh].push(Detail {
                        parts: parts.collect(),
                        slice,
                        split,
                    });
                    geometry.size()
                }
                Piece::Mip {
                    texture,
                    level,
                    band,
                } => {
                    let mip = &package.mips[texture][level];
                    let info = &package.catalog.textures[texture];
                    if level == 0 && band == 0 {
                        upload.textures.push(surface::allocate(device, info));
                    }
                    let goal = &upload.textures[texture];
                    surface::write(queue, goal, info, level as u32, band, mip)
                }
            };
            *bytes = bytes.saturating_sub(size as u64);
            upload.pieces.pop();
        }
        Ok(true)
    }

    /// Depois que `advance` acabou: os modelos passam a existir.
    pub fn settle(&mut self, device: &Device, upload: Upload) -> Loaded {
        debug_assert!(upload.pieces.is_empty());
        let catalog = upload.package.catalog;
        let (textures, geometry) = (upload.textures, upload.package.geometry);
        let views: Vec<_> = textures
            .iter()
            .map(|texture| texture.create_view(&Default::default()))
            .collect();
        let slots = |space: &mut super::Ranges, count: usize| {
            let slots = space.take(count as u32).expect("quatro bilhões de modelos");
            slots.start as usize..slots.end as usize
        };
        let looks = slots(&mut self.look_space, catalog.materials.len());
        let models = slots(&mut self.model_space, catalog.meshes.len());
        if self.looks.len() < looks.end {
            self.looks.resize_with(looks.end, || self.vacant.clone());
        }
        if self.models.len() < models.end {
            self.models.resize_with(models.end, Model::default);
        }
        for (slot, material) in looks.clone().zip(&catalog.materials) {
            self.looks[slot] = self.surfaces.look(device, material, &views);
        }
        let meshes = catalog.meshes.iter().zip(&geometry).zip(upload.levels);
        for (slot, ((mesh, geometry), mut levels)) in models.clone().zip(meshes) {
            for part in levels.iter_mut().flat_map(|level| &mut level.parts) {
                part.look += looks.start as u32;
            }
            self.models[slot] = Model::new(mesh, &geometry[0], levels);
        }
        Loaded { models, looks }
    }

    /// Desiste de um arquivo que ainda subia.
    pub fn cancel(&mut self, upload: Upload) {
        for detail in upload.levels.into_iter().flatten() {
            self.pool.release(detail.slice);
        }
    }

    /// Libera o arquivo. Nenhum setor em cena pode usar os modelos dele, e
    /// nenhum objeto em movimento pode pedi-los no quadro que vem.
    pub fn unload(&mut self, loaded: Loaded) {
        for slot in loaded.models.clone() {
            debug_assert!(!self.world.uses(slot), "modelo ainda em cena");
            for detail in std::mem::take(&mut self.models[slot]).levels {
                self.pool.release(detail.slice);
            }
        }
        for slot in loaded.looks.clone() {
            self.looks[slot] = self.vacant.clone();
        }
        let slots = |range: Range<usize>| range.start as u32..range.end as u32;
        self.model_space.give(slots(loaded.models));
        self.look_space.give(slots(loaded.looks));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cosmos_assets::{Encoding, Texture};

    #[test]
    fn a_large_texture_enters_at_the_level_that_fits() {
        let wood = |width, height, mips| Texture {
            name: "madeira".into(),
            encoding: Encoding::Color,
            width,
            height,
            mips,
        };
        // A última só tem dois níveis em blocos inteiros.
        let textures = vec![wood(2048, 1024, 12), wood(256, 256, 9), wood(1000, 24, 10)];
        let bytes = |texture: &Texture| {
            let levels = 0..texture.mips;
            levels
                .map(|level| vec![0; texture.level_bytes(level)])
                .collect::<Vec<_>>()
        };
        let mips = textures.iter().map(bytes).collect();
        let mut package = Package {
            mips,
            ..Default::default()
        };
        package.catalog.textures = textures;
        let sizes = |side| {
            let package = Upload::new(package.clone(), side).package;
            let mips = package.mips.iter().zip(&package.catalog.textures);
            mips.map(|(levels, info)| {
                assert_eq!(*levels, bytes(info));
                [info.width, info.height, info.mips]
            })
            .collect::<Vec<_>>()
        };
        assert_eq!(
            sizes(u32::MAX),
            [[2048, 1024, 12], [256, 256, 9], [1000, 24, 10]]
        );
        assert_eq!(sizes(512), [[512, 256, 10], [256, 256, 9], [500, 12, 9]]);
    }
}
