//! Placa de verdade, sem janela, para os testes compararem com a CPU.

use bytemuck::Pod;
use wgpu::*;

pub fn gpu() -> (Device, Queue) {
    let instance = Instance::new(&InstanceDescriptor {
        backends: Backends::METAL | Backends::DX12,
        // WGPU_VALIDATION_INDIRECT_CALL=0 mede sem a conferência do wgpu.
        flags: InstanceFlags::from_env_or_default(),
        ..Default::default()
    });
    let adapter = instance.request_adapter(&Default::default());
    let adapter = pollster::block_on(adapter).expect("nenhuma placa");
    let device = adapter.request_device(&DeviceDescriptor {
        required_features: Features::TEXTURE_COMPRESSION_BC
            | Features::INDIRECT_FIRST_INSTANCE
            | Features::SHADER_PRIMITIVE_INDEX
            | Features::DEPTH32FLOAT_STENCIL8
            | adapter.features() & Features::TIMESTAMP_QUERY,
        ..Default::default()
    });
    pollster::block_on(device).expect("placa sem o mínimo")
}

pub fn read<T: Pod>(
    device: &Device,
    queue: &Queue,
    buffer: &Buffer,
    first: u32,
    count: u32,
) -> Vec<T> {
    let size = size_of::<T>() as u64;
    let copy = readable(device, u64::from(count) * size);
    let mut encoder = device.create_command_encoder(&Default::default());
    encoder.copy_buffer_to_buffer(buffer, u64::from(first) * size, &copy, 0, copy.size());
    queue.submit([encoder.finish()]);
    bytemuck::pod_collect_to_vec(&mapped(device, &copy))
}

/// Imagem de quatro bytes por pixel, sem folga entre as linhas.
pub fn read_image(device: &Device, queue: &Queue, image: &Texture) -> Vec<[u8; 4]> {
    let size = image.size();
    let stride = (size.width * 4).next_multiple_of(COPY_BYTES_PER_ROW_ALIGNMENT);
    let copy = readable(device, u64::from(stride * size.height));
    let mut encoder = device.create_command_encoder(&Default::default());
    let source = TexelCopyTextureInfo {
        aspect: if image.format().has_depth_aspect() {
            TextureAspect::DepthOnly
        } else {
            TextureAspect::All
        },
        ..image.as_image_copy()
    };
    encoder.copy_texture_to_buffer(
        source,
        TexelCopyBufferInfo {
            buffer: &copy,
            layout: TexelCopyBufferLayout {
                bytes_per_row: Some(stride),
                ..Default::default()
            },
        },
        size,
    );
    queue.submit([encoder.finish()]);
    let bytes = mapped(device, &copy);
    let rows = bytes.chunks_exact(stride as usize);
    rows.flat_map(|row| row.as_chunks::<4>().0[..size.width as usize].to_vec())
        .collect()
}

/// Tempo de placa de cada passo de um quadro.
pub struct Clock {
    set: QuerySet,
    buffer: Buffer,
    period: f32,
    names: Vec<&'static str>,
}

impl Clock {
    const PASSES: u32 = 16;

    pub fn new(device: &Device, queue: &Queue) -> Self {
        Self {
            set: device.create_query_set(&QuerySetDescriptor {
                label: None,
                ty: QueryType::Timestamp,
                count: Self::PASSES * 2,
            }),
            buffer: device.create_buffer(&BufferDescriptor {
                label: None,
                size: u64::from(Self::PASSES) * 16,
                usage: BufferUsages::QUERY_RESOLVE | BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            }),
            period: queue.get_timestamp_period(),
            names: Vec::new(),
        }
    }

    pub fn render(&mut self, name: &'static str) -> RenderPassTimestampWrites<'_> {
        let at = self.names.len() as u32 * 2;
        self.names.push(name);
        RenderPassTimestampWrites {
            query_set: &self.set,
            beginning_of_pass_write_index: Some(at),
            end_of_pass_write_index: Some(at + 1),
        }
    }

    pub fn compute(&mut self, name: &'static str) -> ComputePassTimestampWrites<'_> {
        let RenderPassTimestampWrites {
            query_set,
            beginning_of_pass_write_index,
            end_of_pass_write_index,
        } = self.render(name);
        ComputePassTimestampWrites {
            query_set,
            beginning_of_pass_write_index,
            end_of_pass_write_index,
        }
    }

    /// Milissegundos de cada passo já enviado, e recomeça a contagem.
    pub fn read(&mut self, device: &Device, queue: &Queue) -> Vec<(&'static str, f32)> {
        let names = std::mem::take(&mut self.names);
        // Só com o quadro terminado: o Metal não espera o último passo para ler
        // as marcas, e a do fim dele sairia velha.
        device.poll(PollType::wait_indefinitely()).unwrap();
        let mut encoder = device.create_command_encoder(&Default::default());
        encoder.resolve_query_set(&self.set, 0..names.len() as u32 * 2, &self.buffer, 0);
        queue.submit([encoder.finish()]);
        let marks: Vec<u64> = read(device, queue, &self.buffer, 0, names.len() as u32 * 2);
        let spans = marks.as_chunks::<2>().0.iter();
        let spans = spans.map(|[a, b]| b.saturating_sub(*a) as f32 * self.period / 1e6);
        names.into_iter().zip(spans).collect()
    }
}

fn readable(device: &Device, size: u64) -> Buffer {
    device.create_buffer(&BufferDescriptor {
        label: Some("Leitura"),
        size,
        usage: BufferUsages::MAP_READ | BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

fn mapped(device: &Device, buffer: &Buffer) -> Vec<u8> {
    buffer
        .slice(..)
        .map_async(MapMode::Read, |result| result.unwrap());
    device.poll(PollType::wait_indefinitely()).unwrap();
    buffer.slice(..).get_mapped_range().to_vec()
}

/// Sequência fixa entre -1 e 1.
pub fn noise(seed: u32) -> impl FnMut() -> f32 {
    let mut state = seed;
    move || {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (state >> 8) as f32 / (1 << 23) as f32 - 1.
    }
}
