//! Coleta opcional do tempo de placa, passo a passo. A leitura de volta acontece
//! depois da última apresentação.
use std::{cell::RefCell, collections::VecDeque, time::Instant};
use wgpu::*;

pub struct Timer {
    set: QuerySet,
    resolve: Buffer,
    samples: Buffer,
    /// Passos já abertos neste quadro, na ordem das marcas.
    open: RefCell<Vec<&'static str>>,
    /// Os dos quadros já enviados cujas marcas ainda não foram copiadas.
    waiting: VecDeque<Vec<&'static str>>,
    /// Quadros enviados.
    frame: u32,
    /// Passos e desenhos de cada quadro já copiado, e quando.
    taken: Vec<(Vec<&'static str>, usize, Instant)>,
}

impl Timer {
    /// Onze minutos a 60 por segundo.
    const LIMIT: usize = 40_000;
    /// Quadros iniciais fora da conta.
    const WARM: usize = 31;
    const PASSES: u32 = 24;
    /// Bytes de um quadro: começo e fim de cada passo.
    const STRIDE: u64 = Self::PASSES as u64 * 16;
    /// O Metal só grava a marca do fim quando o envio termina. Resolver no mesmo
    /// envio lia o valor velho em quase todos os quadros.
    const DELAY: usize = 4;
    const RING: u32 = Self::DELAY as u32 * 2;

    pub fn new(device: &Device) -> Self {
        let buffer = |size, usage| {
            device.create_buffer(&BufferDescriptor {
                label: Some("Tempo de placa"),
                size,
                usage,
                mapped_at_creation: false,
            })
        };
        Self {
            set: device.create_query_set(&QuerySetDescriptor {
                label: Some("Tempo de placa"),
                ty: QueryType::Timestamp,
                count: Self::RING * Self::PASSES * 2,
            }),
            resolve: buffer(
                Self::STRIDE,
                BufferUsages::QUERY_RESOLVE | BufferUsages::COPY_SRC,
            ),
            samples: buffer(
                Self::STRIDE * Self::LIMIT as u64,
                BufferUsages::MAP_READ | BufferUsages::COPY_DST,
            ),
            open: Default::default(),
            waiting: VecDeque::new(),
            frame: 0,
            taken: Vec::new(),
        }
    }

    /// Lugar da marca de começo de mais um passo deste quadro.
    fn mark(&self, name: &'static str) -> Option<u32> {
        let mut open = self.open.borrow_mut();
        let at = open.len() as u32;
        (at < Self::PASSES).then(|| {
            open.push(name);
            (self.frame % Self::RING * Self::PASSES + at) * 2
        })
    }

    pub fn render(&self, name: &'static str) -> Option<RenderPassTimestampWrites<'_>> {
        self.mark(name).map(|at| RenderPassTimestampWrites {
            query_set: &self.set,
            beginning_of_pass_write_index: Some(at),
            end_of_pass_write_index: Some(at + 1),
        })
    }

    pub fn compute(&self, name: &'static str) -> Option<ComputePassTimestampWrites<'_>> {
        self.mark(name).map(|at| ComputePassTimestampWrites {
            query_set: &self.set,
            beginning_of_pass_write_index: Some(at),
            end_of_pass_write_index: Some(at + 1),
        })
    }

    /// Fecha o quadro e copia as marcas de um que a placa já terminou.
    pub fn collect(&mut self, encoder: &mut CommandEncoder, draws: usize) {
        self.waiting.push_back(self.open.take());
        self.frame += 1;
        if self.waiting.len() <= Self::DELAY {
            return;
        }
        let Some(passes) = self.waiting.pop_front() else {
            return;
        };
        if self.taken.len() == Self::LIMIT || passes.is_empty() {
            return;
        }
        let done = self.frame - 1 - Self::DELAY as u32;
        let first = done % Self::RING * Self::PASSES * 2;
        let marks = passes.len() as u32 * 2;
        encoder.resolve_query_set(&self.set, first..first + marks, &self.resolve, 0);
        let goal = self.taken.len() as u64 * Self::STRIDE;
        let bytes = u64::from(marks) * 8;
        encoder.copy_buffer_to_buffer(&self.resolve, 0, &self.samples, goal, bytes);
        self.taken.push((passes, draws, Instant::now()));
    }

    pub fn finish(self, device: &Device, queue: &Queue) -> Result<(), Box<dyn std::error::Error>> {
        if self.taken.len() <= Self::WARM {
            return Ok(());
        }
        let slice = self.samples.slice(..self.taken.len() as u64 * Self::STRIDE);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        device.poll(PollType::wait_indefinitely())?;
        rx.recv()??;
        let data = slice.get_mapped_range();
        let unit = f64::from(queue.get_timestamp_period()) * 1e-6;
        let mut report = Report::default();
        let frames = data.as_chunks::<{ Self::STRIDE as usize }>().0;
        let start = self.taken[Self::WARM].2;
        for ((passes, draws, at), marks) in self.taken.iter().zip(frames).skip(Self::WARM) {
            let marks = &bytemuck::cast_slice::<_, [u64; 2]>(marks)[..passes.len()];
            let minute = (*at - start).as_secs() as usize / 60;
            report.add(minute, passes, marks, *draws, unit);
        }
        report.print();
        Ok(())
    }
}

/// Milissegundos de cada passo em cada quadro.
#[derive(Default)]
struct Report {
    draws: Vec<usize>,
    broken: usize,
    /// Tempo com a placa ocupada, somados todos os passos sem contar duas vezes o
    /// que correu junto, em cada minuto.
    busy: Vec<Vec<f64>>,
    /// Do primeiro passo de geometria à tela.
    scene: Vec<f64>,
    /// De cada passo, do começo ao fim e só o que ele atrasa o quadro. A soma da
    /// segunda coluna é a de `busy`.
    passes: Vec<(&'static str, [Vec<f64>; 2])>,
}

impl Report {
    fn add(
        &mut self,
        minute: usize,
        names: &[&'static str],
        marks: &[[u64; 2]],
        draws: usize,
        unit: f64,
    ) {
        self.draws.push(draws);
        if marks.iter().any(|[from, to]| *from == 0 || to < from) {
            self.broken += 1;
            return;
        }
        let ms = |ticks: u64| ticks as f64 * unit;
        let mut order: Vec<usize> = (0..marks.len()).collect();
        order.sort_by_key(|&i| [marks[i][1], marks[i][0]]);
        let mut own = vec![0; marks.len()];
        let mut end = 0;
        for i in order {
            let [from, to] = marks[i];
            own[i] = to - from.max(end).min(to);
            end = to;
        }
        if self.busy.len() <= minute {
            self.busy.resize_with(minute + 1, Vec::new);
        }
        self.busy[minute].push(ms(own.iter().sum()));
        let named = |wanted| names.iter().position(|name| *name == wanted);
        if let (Some(first), Some(last)) = (named(FIRST), named(LAST)) {
            self.scene
                .push(ms(marks[last][1].saturating_sub(marks[first][0])));
        }
        let mut whole: Vec<(&'static str, [f64; 2])> = Vec::new();
        for ((name, [from, to]), own) in names.iter().zip(marks).zip(own) {
            let spent = [ms(to - from), ms(own)];
            match whole.iter_mut().find(|entry| entry.0 == *name) {
                Some(entry) => (0..2).for_each(|k| entry.1[k] += spent[k]),
                None => whole.push((name, spent)),
            }
        }
        for (name, spent) in whole {
            let known = self.passes.iter().position(|entry| entry.0 == name);
            let at = known.unwrap_or(self.passes.len());
            if known.is_none() {
                self.passes.push((name, Default::default()));
            }
            for (all, spent) in self.passes[at].1.iter_mut().zip(spent) {
                all.push(spent);
            }
        }
    }

    fn print(mut self) {
        self.draws.sort_unstable();
        let calls = &self.draws;
        eprintln!(
            "medida draws_3d n={} p50={} p95={} max={} timestamps_sem_delta={}",
            calls.len(),
            calls[calls.len() / 2],
            calls[calls.len() * 95 / 100],
            calls[calls.len() - 1],
            self.broken
        );
        if self.busy.is_empty() {
            eprintln!("medida sem amostras de GPU válidas");
            return;
        }
        line("gpu_quadro", self.busy.concat());
        if self.busy.len() > 1 {
            for (minute, spent) in self.busy.into_iter().enumerate() {
                line(&format!("minuto {} gpu_quadro", minute + 1), spent);
            }
        }
        line("gpu_3d", self.scene);
        for (name, [spent, own]) in self.passes {
            line(&format!("gpu {name}"), spent);
            line(&format!("só {name}"), own);
        }
    }
}

/// Primeiro e último passos de `gpu_3d`.
pub const FIRST: &str = "contorno";
pub const LAST: &str = "tela";

fn line(name: &str, mut spent: Vec<f64>) {
    if spent.is_empty() {
        return;
    }
    spent.sort_by(f64::total_cmp);
    let n = spent.len();
    let at = |q: usize| spent[(n * q).div_ceil(100) - 1];
    let [p50, p95, p99] = [50, 95, 99].map(at);
    eprintln!("medida {name} n={n} p50={p50:.2} p95={p95:.2} p99={p99:.2} ms");
}

#[test]
fn passes_that_overlap_are_not_counted_twice() {
    let mut report = Report::default();
    let names = ["sol", FIRST, "cena", LAST];
    // "cena" começa antes de o contorno acabar, e há uma espera antes da tela.
    let marks = [[100, 200], [300, 500], [400, 700], [900, 1000]];
    report.add(0, &names, &marks, 7, 0.01);
    assert_eq!(report.busy, [[6.]]);
    assert_eq!(report.scene, [7.]);
    let scene = report.passes.iter().find(|entry| entry.0 == "cena");
    // Um dos três centésimos correu junto com o contorno.
    assert_eq!(scene.unwrap().1, [[3.], [2.]]);
    // Marca que a placa não gravou não entra na conta.
    report.add(0, &names, &[[0, 5]; 4], 7, 0.01);
    assert_eq!((report.busy[0].len(), report.broken), (1, 1));
}
