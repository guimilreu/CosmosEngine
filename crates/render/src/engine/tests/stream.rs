//! Arquivos de verdade no disco, lidos em segundo plano enquanto a câmera anda.

use super::*;
use crate::engine::{
    stream::{Reach, Sector, Stream, Thing},
    testing::read,
};
use cosmos_assets::{AssetError, Encoding};
use std::{path::PathBuf, time::Duration};

/// Pasta própria deste processo, apagada ao sair.
struct Folder(PathBuf);

impl Folder {
    fn new() -> Self {
        let path = std::env::temp_dir().join(format!("cosmos_stream_{}", std::process::id()));
        std::fs::create_dir_all(&path).unwrap();
        Self(path)
    }
    fn write(&self, name: &str, bytes: &[u8]) -> PathBuf {
        let path = self.0.join(name);
        std::fs::write(&path, bytes).unwrap();
        path
    }
}

impl Drop for Folder {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// Repete quadros até o que está ao alcance aparecer.
fn arrive(studio: &mut Studio, stream: &mut Stream, eye: Vec3) -> usize {
    let (device, queue) = (studio.device.clone(), studio.queue.clone());
    for _ in 0..4000 {
        stream.update(&device, &queue, &mut studio.engine, eye, Vec3::ZERO);
        let (shown, near) = stream.progress();
        if shown == near {
            return shown;
        }
        std::thread::sleep(Duration::from_millis(1));
    }
    panic!("o setor não chegou: {:?}", stream.progress());
}

#[test]
fn a_large_texture_arrives_whole_in_bands() {
    let (device, queue) = gpu();
    // A última faixa é uma linha de blocos só.
    let info = cosmos_assets::Texture {
        name: "faixas".into(),
        width: 2048,
        height: 1540,
        mips: 1,
        encoding: Encoding::Data,
    };
    let bytes: Vec<u8> = (0..2048 * 1540_u32)
        .map(|i| (i.wrapping_mul(0x9e37_79b9) >> 24) as u8)
        .collect();
    let goal = device.create_texture(&TextureDescriptor {
        label: None,
        size: Extent3d {
            width: info.width,
            height: info.height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: TextureDimension::D2,
        format: TextureFormat::Bc7RgbaUnorm,
        usage: TextureUsages::COPY_SRC | TextureUsages::COPY_DST,
        view_formats: &[],
    });
    let count = surface::bands(&info, 0);
    assert_eq!(count, 7);
    let sent: usize = (0..count)
        .map(|band| surface::write(&queue, &goal, &info, 0, band, &bytes))
        .sum();
    assert_eq!(sent, bytes.len());
    let copy = device.create_buffer(&BufferDescriptor {
        label: None,
        size: bytes.len() as u64,
        usage: BufferUsages::COPY_SRC | BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    encoder.copy_texture_to_buffer(
        goal.as_image_copy(),
        TexelCopyBufferInfo {
            buffer: &copy,
            layout: TexelCopyBufferLayout {
                bytes_per_row: Some(8192),
                ..Default::default()
            },
        },
        goal.size(),
    );
    queue.submit([encoder.finish()]);
    let back: Vec<u8> = read(&device, &queue, &copy, 0, bytes.len() as u32);
    assert!(back == bytes);
}

#[test]
fn sectors_arrive_in_the_background_and_leave_no_trace() {
    let mut studio = Studio::new();
    let folder = Folder::new();
    let bytes = [
        column(false, &[0.]).write().unwrap(),
        column(false, &[0., 0.01]).write().unwrap(),
        column(false, &[0., 0.01, 0.02]).write().unwrap(),
    ];
    let mut paths: Vec<_> = (0..3)
        .map(|i| folder.write(&format!("{i}.pza"), &bytes[i]))
        .collect();
    paths.push(folder.write("cortado.pza", &bytes[2][..200]));
    paths.push(folder.0.join("ausente.pza"));

    // Seis setores em fila. O terceiro também pede os dois arquivos ruins.
    let sector = |i: usize| {
        let center = Vec3::X * i as f32 * 30.;
        let thing = |file: usize| Thing {
            file,
            placement: Placement {
                place: Affine3A::from_translation(center + Vec3::Z * file as f32),
                ..Default::default()
            },
        };
        let bad = [3, 4].map(thing);
        Sector {
            center,
            radius: 5.,
            things: [thing(i % 3)]
                .into_iter()
                .chain(bad.into_iter().filter(|_| i == 2))
                .collect(),
        }
    };
    let reach = Reach {
        enter: 20.,
        leave: 24.,
        // Cabem os dois maiores, nunca os três.
        memory: (bytes[1].len() + bytes[2].len() + 200) as u64,
        per_frame: 4000,
    };
    let before = studio.engine.pool.spaces();
    let mut stream = Stream::new(paths, (0..6).map(sector).collect(), reach);

    let eye = |x: f32| vec3(x, 1., 6.);
    let seen = |studio: &mut Studio, at: f32| {
        let (view, lens) = look(eye(at), vec3(at, 1., 0.));
        studio
            .engine
            .begin(&studio.queue, &[view], lens, after(0.02));
        studio.film(&Film::new(&studio.device));
        studio.list(List::Main).len()
    };
    assert_eq!(arrive(&mut studio, &mut stream, eye(0.)), 1);
    assert_eq!(seen(&mut studio, 0.), 1);
    // Entre dois setores, os dois.
    assert_eq!(arrive(&mut studio, &mut stream, eye(45.)), 2);
    assert_eq!(seen(&mut studio, 60.), 1);
    let bad: Vec<_> = stream.problems().iter().map(|p| p.0).collect();
    assert_eq!(bad.len(), 2, "{:?}", stream.problems());
    assert!(bad.contains(&3) && bad.contains(&4));
    assert!(
        stream
            .problems()
            .iter()
            .any(|p| matches!(p.1, AssetError::Corrupted | AssetError::Io(_)))
    );
    // Ida e volta: os arquivos dão lugar uns aos outros sem se perder.
    for at in [90., 150., 105., 60., 0.] {
        assert!(arrive(&mut studio, &mut stream, eye(at)) >= 1);
        assert_eq!(seen(&mut studio, at), usize::from(at != 105.), "{at}");
    }
    let queue = studio.queue.clone();
    stream.close(&queue, &mut studio.engine);
    assert_eq!(studio.engine.pool.spaces(), before);
    assert_eq!(studio.engine.model_space, Ranges::new(u32::MAX));
    assert_eq!(studio.engine.look_space, Ranges::new(u32::MAX));
}
