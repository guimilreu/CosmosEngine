use std::{error::Error, fs::File, io::BufWriter, path::Path, sync::mpsc};
use wgpu::*;

pub struct Capture {
    buffer: Buffer,
    stride: u32,
    size: Extent3d,
    bgra: bool,
}

fn padded_width(width: u32) -> u32 {
    (width * 4).next_multiple_of(COPY_BYTES_PER_ROW_ALIGNMENT)
}

impl Capture {
    pub fn copy(device: &Device, encoder: &mut CommandEncoder, image: &Texture) -> Self {
        let size = image.size();
        let stride = padded_width(size.width);
        let buffer = device.create_buffer(&BufferDescriptor {
            label: Some("Leitura PNG"),
            size: u64::from(stride) * u64::from(size.height),
            usage: BufferUsages::MAP_READ | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        encoder.copy_texture_to_buffer(
            image.as_image_copy(),
            TexelCopyBufferInfo {
                buffer: &buffer,
                layout: TexelCopyBufferLayout {
                    bytes_per_row: Some(stride),
                    ..Default::default()
                },
            },
            size,
        );
        Self {
            buffer,
            stride,
            size,
            bgra: image.format() == TextureFormat::Bgra8UnormSrgb,
        }
    }

    pub fn save(self, device: &Device, path: &Path) -> Result<(), Box<dyn Error>> {
        let slice = self.buffer.slice(..);
        let (tx, rx) = mpsc::channel();
        slice.map_async(MapMode::Read, move |result| {
            let _ = tx.send(result);
        });
        device.poll(PollType::wait_indefinitely())?;
        rx.recv()??;
        let mut rgba = Vec::new();
        for row in slice.get_mapped_range().chunks_exact(self.stride as usize) {
            rgba.extend_from_slice(&row[..self.size.width as usize * 4]);
        }
        self.buffer.unmap();
        if self.bgra {
            for pixel in rgba.as_chunks_mut::<4>().0 {
                pixel.swap(0, 2);
            }
        }
        if let Some(dir) = path.parent() {
            std::fs::create_dir_all(dir)?;
        }
        let file = BufWriter::new(File::create(path)?);
        let mut png = png::Encoder::new(file, self.size.width, self.size.height);
        png.set_color(png::ColorType::Rgba);
        png.set_source_srgb(png::SrgbRenderingIntent::Perceptual);
        let mut writer = png.write_header()?;
        writer.write_image_data(&rgba)?;
        writer.finish()?;
        eprintln!(
            "PNG {} × {}  {}",
            self.size.width,
            self.size.height,
            path.display()
        );
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn rows_are_aligned_even_at_odd_widths() {
        assert_eq!(padded_width(1280), 5120);
        assert_eq!(padded_width(1281), 5376);
    }
}

type Job = std::thread::JoinHandle<Result<(), String>>;

/// Serializa gravações repetidas no mesmo destino e limita a memória em voos longos.
#[derive(Default)]
pub struct Writer(Option<Job>);
impl Writer {
    pub fn finish(&mut self) -> Result<(), Box<dyn Error>> {
        if let Some(job) = self.0.take() {
            job.join().map_err(|_| "A gravação PNG parou")??;
        }
        Ok(())
    }
    pub fn submit(
        &mut self,
        frame: Capture,
        device: Device,
        path: &Path,
    ) -> Result<(), Box<dyn Error>> {
        self.finish()?;
        let path = path.to_owned();
        self.0 = Some(
            std::thread::Builder::new()
                .name("captura-png".into())
                .spawn(move || frame.save(&device, &path).map_err(|e| e.to_string()))?,
        );
        Ok(())
    }
}
impl Drop for Writer {
    fn drop(&mut self) {
        if let Err(e) = self.finish() {
            eprintln!("Captura: {e}");
        }
    }
}
