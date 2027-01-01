//! Fotos em BC7, relevo e acabamento em BC5, com pirâmide completa por camada
//! em ordem LayerMajor. O céu fica em RGBA8.
//! O importador offline e as fontes ficam em tools e assets/surfaces.
use std::{
    fmt::Display,
    io,
    path::{Path, PathBuf},
};
use wgpu::{
    util::{DeviceExt, TextureDataOrder},
    *,
};

const SIDE: u32 = 1024;
/// O recorte dos ramos só tem cor e cobertura e fecha a primeira matriz.
const COLORS: u32 = 19;
const RELIEFS: u32 = 18;
const SKY: Extent3d = Extent3d {
    width: 2048,
    height: 512,
    depth_or_array_layers: 2,
};

pub(super) struct Library {
    pub colors: TextureView,
    pub normals: TextureView,
    /// Aspereza em R e oclusão em G.
    pub finishes: TextureView,
    pub sky: TextureView,
    pub sampler: Sampler,
}

/// A pasta que vem com a engine, para quem roda do código.
pub fn own() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../assets/surfaces")
}

/// O que quem joga lê quando um arquivo do pacote não abre.
pub fn damaged(name: &str, why: &dyn Display) -> String {
    format!(
        "Falta um arquivo do jogo, ou ele está com defeito. Extraia o pacote de novo.\n\n\
         {name}: {why}"
    )
}

fn read(folder: &Path, name: &str, len: usize) -> io::Result<Vec<u8>> {
    let bad = |kind, why: &dyn Display| io::Error::new(kind, damaged(name, why));
    let bytes = std::fs::read(folder.join(name)).map_err(|e| bad(e.kind(), &e))?;
    if bytes.len() == len {
        Ok(bytes)
    } else {
        Err(bad(io::ErrorKind::InvalidData, &"tamanho errado"))
    }
}

/// Bytes de uma camada BC com a pirâmide inteira. Os três formatos têm 16 por bloco.
fn layer_bytes() -> usize {
    (0..=SIDE.ilog2())
        .map(|mip| (SIDE >> mip).div_ceil(4).pow(2) as usize * 16)
        .sum()
}

fn sky_bytes() -> usize {
    (0..=SKY.width.ilog2())
        .map(|mip| ((SKY.width >> mip).max(1) * (SKY.height >> mip).max(1)) as usize * 4)
        .sum::<usize>()
        * SKY.depth_or_array_layers as usize
}

fn materials(folder: &Path) -> io::Result<Vec<u8>> {
    read(
        folder,
        "materials.pztex",
        layer_bytes() * (COLORS + 2 * RELIEFS) as usize,
    )
}

fn array(
    device: &Device,
    queue: &Queue,
    label: &str,
    size: Extent3d,
    format: TextureFormat,
    bytes: &[u8],
) -> TextureView {
    device
        .create_texture_with_data(
            queue,
            &TextureDescriptor {
                label: Some(label),
                size,
                sample_count: 1,
                mip_level_count: size.width.ilog2() + 1,
                dimension: TextureDimension::D2,
                format,
                usage: TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            },
            TextureDataOrder::LayerMajor,
            bytes,
        )
        .create_view(&TextureViewDescriptor {
            dimension: Some(TextureViewDimension::D2Array),
            ..Default::default()
        })
}

pub(super) fn load(
    device: &Device,
    queue: &Queue,
    folder: &Path,
    anisotropy: u16,
) -> io::Result<Library> {
    let bytes = materials(folder)?;
    let (colors, reliefs) = bytes.split_at(layer_bytes() * COLORS as usize);
    let (normals, finishes) = reliefs.split_at(layer_bytes() * RELIEFS as usize);
    let layers = |label, layers, format, bytes| {
        let size = Extent3d {
            width: SIDE,
            height: SIDE,
            depth_or_array_layers: layers,
        };
        array(device, queue, label, size, format, bytes)
    };
    Ok(Library {
        colors: layers("Cor", COLORS, TextureFormat::Bc7RgbaUnormSrgb, colors),
        normals: layers("Relevo", RELIEFS, TextureFormat::Bc5RgUnorm, normals),
        finishes: layers("Acabamento", RELIEFS, TextureFormat::Bc5RgUnorm, finishes),
        sky: array(
            device,
            queue,
            "Céu",
            SKY,
            TextureFormat::Rgba8Unorm,
            &read(folder, "sky.pztex", sky_bytes())?,
        ),
        sampler: device.create_sampler(&SamplerDescriptor {
            label: Some("Texturas em metros"),
            address_mode_u: AddressMode::Repeat,
            address_mode_v: AddressMode::Repeat,
            min_filter: FilterMode::Linear,
            mag_filter: FilterMode::Linear,
            mipmap_filter: FilterMode::Linear,
            // Piso, rua e forro vistos de raspão perdem a foto sem isto.
            anisotropy_clamp: anisotropy,
            ..Default::default()
        }),
    })
}

/// Céu reduzido a 64 × 16 por camada, para a luz indireta traçada na CPU.
#[derive(Default)]
pub(super) struct Dome {
    texels: Vec<glam::Vec3>,
    means: [glam::Vec3; 2],
}

const DOME_MIP: u32 = 5;

pub(super) fn dome(folder: &Path) -> io::Result<Dome> {
    let bytes = read(folder, "sky.pztex", sky_bytes())?;
    let size = |mip: u32| (((SKY.width >> mip).max(1) * (SKY.height >> mip).max(1)) * 4) as usize;
    let start: usize = (0..DOME_MIP).map(size).sum();
    let mut dome = Dome::default();
    for (layer, mean) in bytes.chunks(sky_bytes() / 2).zip(&mut dome.means) {
        let texels = layer[start..start + size(DOME_MIP)]
            .as_chunks::<4>()
            .0
            .iter()
            .map(|t| glam::Vec3::new(t[0] as f32, t[1] as f32, t[2] as f32) / 255.);
        *mean = texels.clone().sum::<glam::Vec3>() * 4. / size(DOME_MIP) as f32;
        dome.texels.extend(texels);
    }
    Ok(dome)
}

impl Dome {
    pub fn read(&self, layer: usize, u: f32, v: f32) -> glam::Vec3 {
        let (w, h) = (SKY.width >> DOME_MIP, SKY.height >> DOME_MIP);
        let x = (u.rem_euclid(1.) * w as f32) as usize % w as usize;
        let y = ((v.clamp(0., 1.) * h as f32) as usize).min(h as usize - 1);
        let at = (layer * h as usize + y) * w as usize + x;
        self.texels.get(at).copied().unwrap_or_default()
    }
    pub fn low(&self, layer: usize) -> glam::Vec3 {
        self.means[layer]
    }
}

#[test]
fn material_pyramids_and_foliage_coverage() {
    let bytes = materials(&own()).unwrap();
    let start = layer_bytes() * (COLORS as usize - 1);
    let blocks = bytes[start..start + (SIDE / 4).pow(2) as usize * 16]
        .as_chunks::<16>()
        .0;
    let mut covered = 0;
    for block in blocks {
        // BC7 no modo 6. Alfa ocupa os bits 49 a 62 e os passos vêm após o 65.
        let bits = u128::from_le_bytes(*block);
        assert_eq!(bits & 0x7f, 64);
        let field = |at: u32, len: u32| ((bits >> at) & ((1 << len) - 1)) as u32;
        let ends = [
            field(49, 7) << 1 | field(63, 1),
            field(56, 7) << 1 | field(64, 1),
        ];
        for texel in 0..16 {
            let step = if texel == 0 {
                field(65, 3)
            } else {
                field(64 + 4 * texel, 4)
            };
            covered += usize::from(ends[0] * (15 - step) + ends[1] * step > 128 * 15);
        }
    }
    let alpha = covered as f32 / (SIDE * SIDE) as f32;
    assert!((0.23..0.82).contains(&alpha), "{alpha}");
    assert!(read(&own(), "sky.pztex", sky_bytes()).is_ok());
}

#[test]
fn every_material_code_points_to_a_packed_layer() {
    let shader = include_str!("light.wgsl");
    let table = shader.split("const MATERIALS=").nth(1).unwrap();
    let table = &table[..table.find(");\n").unwrap()];
    let codes: Vec<_> = table.split(" Material(").skip(1).collect();
    assert_eq!(codes.len(), 36);
    for entry in codes {
        let name = entry.split(',').next().unwrap();
        let layer = shader
            .split(&format!("const {name}="))
            .nth(1)
            .and_then(|s| s.split(';').next()?.parse::<u32>().ok())
            .unwrap();
        assert!(layer < RELIEFS, "{name}");
    }
}
