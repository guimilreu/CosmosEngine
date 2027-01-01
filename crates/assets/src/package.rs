use crate::{
    AssetError, Geometry, Lod, Material, Mesh, Skin, Surface, Texture,
    format::{Cursor, Kind, Section, Sections, Writer},
};
use cosmos_animation::{Clip, ClipData, Moving, Skeleton, Transform};
use glam::{Quat, Vec3};
use std::{
    fmt,
    fs::File,
    io::{Read, Seek},
    path::Path,
};

/// Autoria e licença do que está no arquivo. Viaja com ele para a tela de
/// créditos não depender da memória de ninguém.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Credit {
    pub title: String,
    pub author: String,
    pub source: String,
    pub license: String,
}

/// Como a CC-BY pede: título, autor, endereço, licença e o aviso de que mudou.
impl fmt::Display for Credit {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let Self {
            title,
            author,
            source,
            license,
        } = self;
        let license = license.trim_end_matches('.');
        write!(f, "{title}, de {author}. {source}. {license}. Adaptado.")
    }
}

/// Autoria de tudo que os arquivos de uma pasta trazem, por título e sem repetir.
pub fn credits(folder: &Path) -> Result<Vec<Credit>, AssetError> {
    let mut all = Vec::new();
    for entry in std::fs::read_dir(folder)? {
        let path = entry?.path();
        if path.extension().is_some_and(|end| end == "pza") {
            all.extend(Asset::load(&path)?.catalog.credits);
        }
    }
    all.sort_by(|a, b| (&a.title, &a.author).cmp(&(&b.title, &b.author)));
    all.dedup();
    Ok(all)
}

/// Tudo que é pequeno e se lê ao abrir: o que existe no arquivo e quanto pesa.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Catalog {
    pub credits: Vec<Credit>,
    pub skeleton: Option<Skeleton>,
    pub textures: Vec<Texture>,
    pub materials: Vec<Material>,
    pub meshes: Vec<Mesh>,
    /// Nome de cada clipe.
    pub clips: Vec<String>,
}

/// Asset inteiro em memória, como sai do conversor.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Package {
    pub catalog: Catalog,
    pub clips: Vec<Clip>,
    /// Por malha e por nível de detalhe.
    pub geometry: Vec<Vec<Geometry>>,
    /// Por textura e por nível, do maior para o menor.
    pub mips: Vec<Vec<Vec<u8>>>,
}

/// Asset aberto. O catálogo já está na memória e o resto se lê sob pedido.
#[derive(Debug)]
pub struct Asset<R> {
    sections: Sections<R>,
    catalog: Catalog,
}

/// Seções de um dono com vários níveis: 24 bits do dono, 8 do nível.
fn slot(owner: usize, level: usize) -> u32 {
    (owner as u32) << 8 | level as u32
}

impl Package {
    pub fn write(&self) -> Result<Vec<u8>, AssetError> {
        let catalog = &self.catalog;
        catalog.validate()?;
        if self.clips.len() != catalog.clips.len()
            || self.geometry.len() != catalog.meshes.len()
            || self.mips.len() != catalog.textures.len()
        {
            return Err(AssetError::Invalid("catálogo difere do conteúdo"));
        }
        let mut out = Writer::default();
        out.add(Kind::Catalog, 0, write_catalog(catalog));
        for (i, clip) in self.clips.iter().enumerate() {
            catalog.accepts(clip)?;
            out.add(Kind::Clip, i as u32, write_clip(clip.data()));
        }
        for (i, (mesh, levels)) in catalog.meshes.iter().zip(&self.geometry).enumerate() {
            if levels.len() != mesh.lods.len() {
                return Err(AssetError::Invalid("catálogo difere do conteúdo"));
            }
            for (level, (lod, geometry)) in mesh.lods.iter().zip(levels).enumerate() {
                geometry.validate(mesh, lod, catalog.materials.len())?;
                out.add(Kind::Geometry, slot(i, level), write_geometry(geometry));
            }
        }
        for (i, (texture, levels)) in catalog.textures.iter().zip(&self.mips).enumerate() {
            if levels.len() != texture.mips as usize {
                return Err(AssetError::Invalid("catálogo difere do conteúdo"));
            }
            for (level, bytes) in levels.iter().enumerate() {
                if bytes.len() != texture.level_bytes(level as u32) {
                    return Err(AssetError::Invalid("nível de textura com tamanho errado"));
                }
                let mut section = Section::default();
                section.list(bytes);
                out.add(Kind::Mip, slot(i, level), section);
            }
        }
        Ok(out.finish())
    }
}

impl Asset<File> {
    pub fn load(path: &Path) -> Result<Self, AssetError> {
        Self::open(File::open(path)?)
    }
}

impl<R: Read + Seek> Asset<R> {
    pub fn open(source: R) -> Result<Self, AssetError> {
        let mut sections = Sections::open(source)?;
        let bytes = sections.read(Kind::Catalog, 0)?;
        let catalog = read_catalog(Cursor(&bytes))?;
        catalog.validate()?;
        let levels: usize = catalog.meshes.iter().map(|m| m.lods.len()).sum();
        let mips: usize = catalog.textures.iter().map(|t| t.mips as usize).sum();
        if sections.count(Kind::Clip) != catalog.clips.len()
            || sections.count(Kind::Geometry) != levels
            || sections.count(Kind::Mip) != mips
        {
            return Err(AssetError::Invalid("catálogo difere do conteúdo"));
        }
        Ok(Self { sections, catalog })
    }

    pub fn catalog(&self) -> &Catalog {
        &self.catalog
    }

    pub fn clip(&mut self, index: usize) -> Result<Clip, AssetError> {
        let bytes = self.sections.read(Kind::Clip, index as u32)?;
        let clip = Clip::new(read_clip(Cursor(&bytes))?)?;
        self.catalog.accepts(&clip)?;
        Ok(clip)
    }

    pub fn geometry(&mut self, mesh: usize, level: usize) -> Result<Geometry, AssetError> {
        let owner = self.catalog.meshes.get(mesh).ok_or(AssetError::Missing)?;
        let lod = owner.lods.get(level).ok_or(AssetError::Missing)?;
        let bytes = self.sections.read(Kind::Geometry, slot(mesh, level))?;
        let geometry = read_geometry(Cursor(&bytes))?;
        geometry.validate(owner, lod, self.catalog.materials.len())?;
        Ok(geometry)
    }

    pub fn mip(&mut self, texture: usize, level: u32) -> Result<Vec<u8>, AssetError> {
        let owner = self.catalog.textures.get(texture);
        let owner = owner.ok_or(AssetError::Missing)?;
        if level >= owner.mips {
            return Err(AssetError::Missing);
        }
        let bytes = self
            .sections
            .read(Kind::Mip, slot(texture, level as usize))?;
        let mut cursor = Cursor(&bytes);
        let blocks: Vec<u8> = cursor.list()?;
        cursor.end()?;
        if blocks.len() != owner.level_bytes(level) {
            return Err(AssetError::Invalid("nível de textura com tamanho errado"));
        }
        Ok(blocks)
    }

    /// Lê e confere o arquivo inteiro.
    pub fn read_all(&mut self) -> Result<Package, AssetError> {
        let catalog = self.catalog.clone();
        let clips = (0..catalog.clips.len())
            .map(|i| self.clip(i))
            .collect::<Result<_, _>>()?;
        let mut geometry = Vec::new();
        for (i, mesh) in catalog.meshes.iter().enumerate() {
            let levels = (0..mesh.lods.len()).map(|level| self.geometry(i, level));
            geometry.push(levels.collect::<Result<_, _>>()?);
        }
        let mut mips = Vec::new();
        for (i, texture) in catalog.textures.iter().enumerate() {
            let levels = (0..texture.mips).map(|level| self.mip(i, level));
            mips.push(levels.collect::<Result<_, _>>()?);
        }
        Ok(Package {
            catalog,
            clips,
            geometry,
            mips,
        })
    }
}

impl Catalog {
    fn validate(&self) -> Result<(), AssetError> {
        let joints = self.skeleton.as_ref().map(Skeleton::len);
        self.textures.iter().try_for_each(Texture::validate)?;
        self.materials
            .iter()
            .try_for_each(|m| m.validate(&self.textures))?;
        self.meshes.iter().try_for_each(|m| m.validate(joints))
    }
    /// Clipe é sempre do esqueleto do próprio arquivo.
    fn accepts(&self, clip: &Clip) -> Result<(), AssetError> {
        match &self.skeleton {
            Some(skeleton) if clip.fits(skeleton) => Ok(()),
            _ => Err(AssetError::Clip(cosmos_animation::ClipError::WrongSkeleton)),
        }
    }
}

fn write_catalog(catalog: &Catalog) -> Section {
    let mut out = Section::default();
    out.put(catalog.credits.len() as u32);
    for credit in &catalog.credits {
        for text in [
            &credit.title,
            &credit.author,
            &credit.source,
            &credit.license,
        ] {
            out.text(text);
        }
    }
    out.put(u32::from(catalog.skeleton.is_some()));
    if let Some(skeleton) = &catalog.skeleton {
        out.list(skeleton.parents());
        for name in skeleton.names() {
            out.text(name);
        }
        for t in skeleton.rest() {
            out.put(t.rotation.to_array());
            out.put(t.translation.to_array());
            out.put(t.scale);
        }
    }
    out.put(catalog.textures.len() as u32);
    for texture in &catalog.textures {
        out.text(&texture.name);
        out.put([
            texture.encoding as u32,
            texture.width,
            texture.height,
            texture.mips,
        ]);
    }
    out.put(catalog.materials.len() as u32);
    for material in &catalog.materials {
        out.text(&material.name);
        out.put([material.surface as u32, u32::from(material.double_sided)]);
        out.put(material.color);
        out.put(material.emission);
        out.put([
            material.roughness,
            material.metalness,
            material.relief,
            material.cutoff,
        ]);
        out.put(material.textures.map(|t| t.map_or(-1, i32::from)));
    }
    out.put(catalog.meshes.len() as u32);
    for mesh in &catalog.meshes {
        out.text(&mesh.name);
        out.put([mesh.low, mesh.high]);
        out.list(&mesh.lods);
        out.put(u32::from(mesh.skin.is_some()));
        if let Some(skin) = &mesh.skin {
            out.list(&skin.joints);
            out.list(&skin.inverse_bind);
        }
    }
    out.put(catalog.clips.len() as u32);
    for name in &catalog.clips {
        out.text(name);
    }
    out
}

fn flag(value: u32) -> Result<bool, AssetError> {
    match value {
        0 => Ok(false),
        1 => Ok(true),
        _ => Err(AssetError::Corrupted),
    }
}

fn read_catalog(mut from: Cursor) -> Result<Catalog, AssetError> {
    let mut catalog = Catalog::default();
    for _ in 0..from.count()? {
        catalog.credits.push(Credit {
            title: from.text()?,
            author: from.text()?,
            source: from.text()?,
            license: from.text()?,
        });
    }
    if flag(from.take()?)? {
        let parents: Vec<u16> = from.list()?;
        let mut names = Vec::new();
        for _ in &parents {
            names.push(from.text()?);
        }
        let mut rest = Vec::new();
        for _ in &parents {
            rest.push(Transform {
                rotation: Quat::from_array(from.take()?),
                translation: Vec3::from_array(from.take()?),
                scale: from.take()?,
            });
        }
        catalog.skeleton = Some(Skeleton::new(names, parents, rest)?);
    }
    for _ in 0..from.count()? {
        let name = from.text()?;
        let [encoding, width, height, mips] = from.take()?;
        catalog.textures.push(Texture {
            name,
            encoding: Texture::encoding(encoding)?,
            width,
            height,
            mips,
        });
    }
    for _ in 0..from.count()? {
        let name = from.text()?;
        let [surface, double_sided]: [u32; 2] = from.take()?;
        let (color, emission) = (from.take()?, from.take()?);
        let [roughness, metalness, relief, cutoff] = from.take()?;
        let mut textures = [None; 5];
        for (slot, code) in textures.iter_mut().zip(from.take::<[i32; 5]>()?) {
            *slot = match code {
                -1 => None,
                code => Some(u16::try_from(code).map_err(|_| AssetError::Corrupted)?),
            };
        }
        catalog.materials.push(Material {
            name,
            surface: Surface::from_code(surface)?,
            double_sided: flag(double_sided)?,
            color,
            emission,
            roughness,
            metalness,
            relief,
            cutoff,
            textures,
        });
    }
    for _ in 0..from.count()? {
        let name = from.text()?;
        let [low, high] = from.take()?;
        let lods: Vec<Lod> = from.list()?;
        let skin = if flag(from.take()?)? {
            Some(Skin {
                joints: from.list()?,
                inverse_bind: from.list()?,
            })
        } else {
            None
        };
        catalog.meshes.push(Mesh {
            name,
            low,
            high,
            lods,
            skin,
        });
    }
    for _ in 0..from.count()? {
        catalog.clips.push(from.text()?);
    }
    from.end()?;
    Ok(catalog)
}

fn write_clip(clip: &ClipData) -> Section {
    let mut out = Section::default();
    out.put(clip.skeleton);
    out.put(clip.rate);
    out.put([
        clip.frames,
        u32::from(clip.joints),
        u32::from(clip.cyclic),
        u32::from(clip.additive),
    ]);
    out.list(&clip.still_joints);
    out.list(&clip.still_rotations);
    out.list(&clip.turning_joints);
    out.list(&clip.rotations);
    out.put(clip.moving.len() as u32);
    for track in &clip.moving {
        out.put(u32::from(track.joint));
        out.put([track.low, track.range]);
    }
    out.list(&clip.offsets);
    out.list(&clip.travel);
    out.list(&clip.contacts);
    out
}

fn read_clip(mut from: Cursor) -> Result<ClipData, AssetError> {
    let (skeleton, rate) = (from.take()?, from.take()?);
    let [frames, joints, cyclic, additive]: [u32; 4] = from.take()?;
    let joint = |code: u32| u16::try_from(code).map_err(|_| AssetError::Corrupted);
    let mut clip = ClipData {
        skeleton,
        rate,
        frames,
        joints: joint(joints)?,
        cyclic: flag(cyclic)?,
        additive: flag(additive)?,
        still_joints: from.list()?,
        still_rotations: from.list()?,
        turning_joints: from.list()?,
        rotations: from.list()?,
        ..Default::default()
    };
    for _ in 0..from.count()? {
        let joint = joint(from.take()?)?;
        let [low, range] = from.take()?;
        clip.moving.push(Moving { joint, low, range });
    }
    clip.offsets = from.list()?;
    clip.travel = from.list()?;
    clip.contacts = from.list()?;
    from.end()?;
    Ok(clip)
}

fn write_geometry(geometry: &Geometry) -> Section {
    let mut out = Section::default();
    out.put(geometry.reach);
    out.list(&geometry.sections);
    out.list(&geometry.positions);
    out.list(&geometry.frames);
    out.list(&geometry.paints);
    out.list(&geometry.influences);
    out.list(&geometry.indices);
    out
}

fn read_geometry(mut from: Cursor) -> Result<Geometry, AssetError> {
    let geometry = Geometry {
        reach: from.take()?,
        sections: from.list()?,
        positions: from.list()?,
        frames: from.list()?,
        paints: from.list()?,
        influences: from.list()?,
        indices: from.list()?,
    };
    from.end()?;
    Ok(geometry)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{ALBEDO, Encoding, Frame, Influence, Paint, format::reseal};
    use cosmos_animation::NO_PARENT;
    use std::io::Cursor as Bytes;

    fn geometry(vertices: usize, indices: Vec<u32>, split: u32) -> Geometry {
        let place = |i: usize| [i as f32 * 0.1, (i % 2) as f32, 0.5];
        let count = indices.len() as u32;
        Geometry {
            positions: (0..vertices).map(place).collect(),
            frames: vec![Frame::new(Vec3::Y, Vec3::X, -1.); vertices],
            paints: (0..vertices)
                .map(|i| Paint {
                    uv: [i as f32, -0.5],
                    color: [i as u8, 2, 3, 255],
                })
                .collect(),
            reach: 4,
            influences: (0..vertices)
                .flat_map(|i| {
                    let own = |joint, weight| Influence { joint, weight };
                    [own(i as u16 % 2, 65000), own(1, 535), own(0, 0), own(0, 0)]
                })
                .collect(),
            indices,
            sections: vec![
                crate::Section {
                    material: 1,
                    first: 0,
                    count: split,
                },
                crate::Section {
                    material: 0,
                    first: split,
                    count: count - split,
                },
            ],
        }
    }

    fn sample() -> Package {
        let joint = |y| Transform::new(Quat::from_rotation_x(0.3), Vec3::Y * y);
        let skeleton = Skeleton::new(
            ["quadril", "coluna", "cabeça"].map(String::from).to_vec(),
            vec![NO_PARENT, 0, 1],
            vec![joint(0.9), joint(0.3), joint(0.4)],
        )
        .unwrap();
        let poses: Vec<Transform> = (0..6)
            .flat_map(|frame| {
                let mut pose = skeleton.rest().to_vec();
                pose[1].rotation *= Quat::from_rotation_z(frame as f32 * 0.2);
                pose[0].translation.y += frame as f32 * 0.01;
                pose
            })
            .collect();
        let travel = (0..6).map(|i| i as f32 * 0.1).collect();
        let clip = Clip::compress(&skeleton, 30., false, &poses, travel, vec![1; 6]).unwrap();
        let texture = Texture {
            name: "pele".into(),
            encoding: Encoding::Color,
            width: 12,
            height: 8,
            mips: 4,
        };
        let mips = (0..4)
            .map(|level| vec![level as u8 + 7; texture.level_bytes(level)])
            .collect();
        let material = Material {
            name: "rosto".into(),
            surface: Surface::Skin,
            textures: [Some(0), None, None, None, None],
            ..Default::default()
        };
        assert_eq!(ALBEDO, 0);
        let geometry = vec![
            geometry(6, vec![0, 1, 2, 2, 1, 3, 3, 4, 5], 6),
            geometry(4, vec![0, 1, 2, 2, 1, 3], 3),
        ];
        let lods = geometry
            .iter()
            .enumerate()
            .map(|(i, g)| Lod {
                error: i as f32 * 0.01,
                vertices: g.positions.len() as u32,
                indices: g.indices.len() as u32,
            })
            .collect();
        Package {
            catalog: Catalog {
                credits: vec![Credit {
                    title: "Corpo".into(),
                    author: "Alguém".into(),
                    source: "https://exemplo".into(),
                    license: "CC-BY-4.0".into(),
                }],
                skeleton: Some(skeleton),
                textures: vec![texture],
                materials: vec![Material::default(), material],
                meshes: vec![Mesh {
                    name: "corpo".into(),
                    low: [0.; 3],
                    high: [0.5, 1., 0.5],
                    lods,
                    skin: Some(Skin {
                        joints: vec![0, 2],
                        inverse_bind: vec![crate::rows(glam::Affine3A::IDENTITY); 2],
                    }),
                }],
                clips: vec!["andar".into()],
            },
            clips: vec![clip],
            geometry: vec![geometry],
            mips: vec![mips],
        }
    }

    fn read(bytes: &[u8]) -> Result<Package, AssetError> {
        Asset::open(Bytes::new(bytes))?.read_all()
    }

    #[test]
    fn everything_comes_back_the_same() {
        let package = sample();
        let bytes = package.write().unwrap();
        assert_eq!(read(&bytes).unwrap(), package);
        // Só o que se pede é lido: um LOD basta para começar a desenhar.
        let mut asset = Asset::open(Bytes::new(&bytes)).unwrap();
        assert_eq!(asset.geometry(0, 1).unwrap(), package.geometry[0][1]);
        assert_eq!(asset.mip(0, 3).unwrap(), package.mips[0][3]);
        assert!(matches!(asset.geometry(0, 2), Err(AssetError::Missing)));
        assert!(matches!(asset.geometry(1, 0), Err(AssetError::Missing)));
        assert!(matches!(asset.clip(1), Err(AssetError::Missing)));
        assert!(matches!(asset.mip(0, 4), Err(AssetError::Missing)));
    }

    #[test]
    fn a_file_cut_anywhere_is_refused() {
        let bytes = sample().write().unwrap();
        for length in 0..bytes.len() {
            assert!(read(&bytes[..length]).is_err(), "{length}");
        }
    }

    #[test]
    fn a_damaged_byte_is_noticed_or_does_not_matter() {
        let package = sample();
        let good = package.write().unwrap();
        let mut harmless = 0;
        for at in 0..good.len() {
            let mut bad = good.clone();
            bad[at] ^= 0x41;
            match read(&bad) {
                Ok(same) => {
                    assert_eq!(same, package, "byte {at}");
                    harmless += 1;
                }
                Err(_) => continue,
            }
        }
        // Só o preenchimento de alinhamento pode mudar sem consequência.
        assert!(harmless < 16 * 8, "{harmless}");
        let mut other = good.clone();
        other[8] = 99;
        assert!(matches!(read(&other), Err(AssetError::WrongVersion(99))));
        other[0] = b'X';
        assert!(matches!(read(&other), Err(AssetError::NotAnAsset)));
    }

    /// Conteúdo trocado com a soma refeita: é o arquivo que um conversor com
    /// defeito, ou alguém de má-fé, gravaria.
    #[test]
    fn nonsense_with_a_valid_checksum_never_panics() {
        let good = sample().write().unwrap();
        let mut state = 0x9e37_79b9_u32;
        let mut random = move || {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            state
        };
        let (mut refused, mut accepted) = (0, 0);
        for _ in 0..30_000 {
            let mut bad = good.clone();
            for _ in 0..1 + random() % 4 {
                let at = 24 + random() as usize % (bad.len() - 24);
                bad[at] = match random() % 4 {
                    0 => 0,
                    1 => 255,
                    2 => bad[at] ^ 1 << (random() % 8),
                    _ => random() as u8,
                };
            }
            reseal(&mut bad);
            let Ok(package) = read(&bad) else {
                refused += 1;
                continue;
            };
            accepted += 1;
            // O que passou na conferência tem de ser usável até o fim.
            let skeleton = package.catalog.skeleton.as_ref().unwrap();
            let mut pose = vec![Transform::IDENTITY; skeleton.len()];
            for seconds in [-1., 0., 0.05, 1e9, f32::NAN] {
                package.clips[0].sample(skeleton, seconds, &mut pose);
                assert!(pose.iter().all(|t| t.rotation.is_finite()));
                assert!(pose.iter().all(|t| t.translation.is_finite()));
                let _ = package.clips[0].time_at(seconds);
                let _ = package.clips[0].strikes();
            }
            for geometry in &package.geometry[0] {
                let vertices = geometry.positions.len();
                assert!(geometry.indices.iter().all(|&i| (i as usize) < vertices));
            }
        }
        assert!(refused > 1000 && accepted > 1000, "{refused} {accepted}");
    }

    #[test]
    fn the_writer_refuses_what_the_reader_would_refuse() {
        let broken = |change: fn(&mut Package)| {
            let mut package = sample();
            change(&mut package);
            package.write().unwrap_err();
        };
        broken(|p| p.geometry[0][0].indices[0] = 6);
        broken(|p| p.geometry[0][0].influences[0].weight -= 1);
        broken(|p| p.geometry[0][0].influences[0].joint = 2);
        broken(|p| p.geometry[0][0].sections[1].material = 2);
        broken(|p| p.geometry[0][0].sections[1].first = 3);
        broken(|p| p.geometry[0][1].positions[1][2] = f32::NAN);
        broken(|p| p.catalog.meshes[0].lods[0].error = 1.);
        broken(|p| p.catalog.meshes[0].skin = None);
        broken(|p| p.catalog.skeleton = None);
        broken(|p| p.catalog.materials[1].textures = [None, Some(0), None, None, None]);
        broken(|p| p.catalog.textures[0].mips = 5);
        broken(|p| {
            p.mips[0][2].pop();
        });
        broken(|p| p.clips.clear());
    }
}
