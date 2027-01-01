//! Carga do cenário em segundo plano. Uma linha de execução à parte lê e
//! confere os arquivos. A cada quadro, `update` escolhe os que fazem falta, sobe
//! um pedaço e põe em cena os setores que ficaram completos.

use super::{Engine, Loaded, Placement, Upload};
use cosmos_assets::{Asset, AssetError, Package};
use glam::Vec3;
use std::{path::PathBuf, sync::mpsc, thread};
use wgpu::{Device, Queue};

/// Parte da cidade que entra e sai de cena inteira.
#[derive(Clone, Debug, Default)]
pub struct Sector {
    pub center: Vec3,
    pub radius: f32,
    pub things: Vec<Thing>,
}

#[derive(Clone, Copy, Debug)]
pub struct Thing {
    /// Posição do arquivo na lista dada a `Stream::new`.
    pub file: usize,
    /// Com o número da malha dentro do arquivo em `model`.
    pub placement: Placement,
}

#[derive(Clone, Copy, Debug)]
pub struct Reach {
    /// Distância até a borda do setor em que ele entra, e em que sai. A folga
    /// entre as duas evita que ele vá e volte com quem anda na divisa.
    pub enter: f32,
    pub leave: f32,
    /// Bytes que os arquivos podem ocupar na placa.
    pub memory: u64,
    /// Bytes que sobem por quadro.
    pub per_frame: u64,
}

pub struct Stream {
    plan: Plan,
    sectors: Vec<Sector>,
    /// Número que a engine deu a cada setor em cena.
    shown: Vec<Option<usize>>,
    files: Vec<State>,
    reading: bool,
    problems: Vec<(usize, AssetError)>,
    orders: Option<mpsc::Sender<usize>>,
    arrivals: mpsc::Receiver<(usize, Result<Package, AssetError>)>,
    reader: Option<thread::JoinHandle<()>>,
}

enum State {
    Absent,
    Reading,
    Rising(Box<Upload>),
    Ready(Loaded),
    /// Não se lê de novo. O setor aparece sem ele.
    Broken,
}

/// Segundos à frente em que se procura o que vai fazer falta.
const AHEAD: f32 = 1.5;
/// Quem já está na placa passa à frente de quem está um pouco mais perto: duas
/// distâncias quase iguais não podem trocar de lugar a cada quadro.
const LOYALTY: f32 = 0.8;

impl Stream {
    pub fn new(paths: Vec<PathBuf>, sectors: Vec<Sector>, reach: Reach) -> Self {
        // Os arquivos guardam o que vai para a placa sem compressão por cima: o
        // tamanho no disco é o da memória.
        let size = |path: &PathBuf| std::fs::metadata(path).map_or(0, |data| data.len());
        let plan = Plan::new(paths.iter().map(size).collect(), &sectors, reach);
        let (orders, inbox) = mpsc::channel::<usize>();
        let (outbox, arrivals) = mpsc::channel();
        let files = paths.iter().map(|_| State::Absent).collect();
        let reader = thread::spawn(move || {
            for file in inbox {
                let package = Asset::load(&paths[file]).and_then(|mut asset| asset.read_all());
                if outbox.send((file, package)).is_err() {
                    return;
                }
            }
        });
        Self {
            plan,
            shown: vec![None; sectors.len()],
            sectors,
            files,
            reading: false,
            problems: Vec::new(),
            orders: Some(orders),
            arrivals,
            reader: Some(reader),
        }
    }

    /// `velocity` antecipa o caminho de quem vai de carro.
    pub fn update(
        &mut self,
        device: &Device,
        queue: &Queue,
        engine: &mut Engine,
        eye: Vec3,
        velocity: Vec3,
    ) {
        while let Ok((file, package)) = self.arrivals.try_recv() {
            self.reading = false;
            self.files[file] = match package {
                Ok(package) => State::Rising(Box::new(Upload::new(package, engine.textures))),
                Err(error) => {
                    self.plan.sizes[file] = 0;
                    self.problems.push((file, error));
                    State::Broken
                }
            };
        }
        let held = |file: usize| !matches!(self.files[file], State::Absent | State::Broken);
        self.plan.update(eye, eye + velocity * AHEAD, held);
        self.clear(queue, engine);

        let order = &self.plan.order;
        let missing = order.iter().copied().find(|&file| {
            let absent = matches!(self.files[file], State::Absent);
            self.plan.wanted[file] && self.plan.kept[file] && absent
        });
        // Uma leitura por vez: a próxima escolha já é com a posição de agora.
        if let Some(file) = missing
            && !self.reading
            && let Some(orders) = &self.orders
        {
            self.reading = orders.send(file).is_ok();
            self.files[file] = State::Reading;
        }

        let mut bytes = self.plan.reach.per_frame;
        for &file in &self.plan.order {
            let State::Rising(upload) = &mut self.files[file] else {
                continue;
            };
            // Sem lugar na geometria, espera o que vai sair.
            if engine.advance(device, queue, upload, &mut bytes) != Ok(true) {
                break;
            }
            let state = std::mem::replace(&mut self.files[file], State::Broken);
            if let State::Rising(upload) = state {
                self.files[file] = State::Ready(engine.settle(device, *upload));
            }
        }
        self.show(queue, engine);
    }

    /// Tira de cena o que ficou longe e solta o que não cabe mais.
    fn clear(&mut self, queue: &Queue, engine: &mut Engine) {
        for (sector, shown) in self.shown.iter_mut().enumerate() {
            let files = &self.plan.sectors[sector].files;
            let stays = self.plan.near[sector] && files.iter().all(|&file| self.plan.kept[file]);
            if !stays && let Some(number) = shown.take() {
                engine.remove(queue, number);
            }
        }
        for (state, &kept) in self.files.iter_mut().zip(&self.plan.kept) {
            if kept || !matches!(state, State::Rising(_) | State::Ready(_)) {
                continue;
            }
            match std::mem::replace(state, State::Absent) {
                State::Rising(upload) => engine.cancel(*upload),
                State::Ready(loaded) => engine.unload(loaded),
                _ => {}
            }
        }
    }

    fn show(&mut self, queue: &Queue, engine: &mut Engine) {
        for (index, sector) in self.sectors.iter().enumerate() {
            let files = &self.plan.sectors[index].files;
            let whole = |&file: &usize| matches!(self.files[file], State::Ready(_) | State::Broken);
            if !self.plan.near[index] || self.shown[index].is_some() || !files.iter().all(whole) {
                continue;
            }
            let placements: Vec<_> = sector
                .things
                .iter()
                .filter_map(|thing| {
                    let State::Ready(loaded) = &self.files[thing.file] else {
                        return None;
                    };
                    Some(Placement {
                        model: loaded.models.clone().nth(thing.placement.model)?,
                        ..thing.placement
                    })
                })
                .collect();
            self.shown[index] = engine.insert(queue, &placements).ok();
        }
    }

    /// Tira tudo de cena e devolve a memória da placa.
    pub fn close(mut self, queue: &Queue, engine: &mut Engine) {
        self.plan.near.fill(false);
        self.plan.kept.fill(false);
        self.clear(queue, engine);
    }

    /// Arquivos que não puderam ser lidos.
    pub fn problems(&self) -> &[(usize, AssetError)] {
        &self.problems
    }

    /// Setores em cena, e os que já deveriam estar.
    pub fn progress(&self) -> (usize, usize) {
        let near = self.plan.near.iter().filter(|near| **near).count();
        (self.shown.iter().flatten().count(), near)
    }
}

impl Drop for Stream {
    fn drop(&mut self) {
        // Sem quem peça, a leitura termina sozinha.
        self.orders = None;
        if let Some(reader) = self.reader.take() {
            let _ = reader.join();
        }
    }
}

/// O que fica na placa, decidido só com distâncias e tamanhos.
struct Plan {
    reach: Reach,
    sizes: Vec<u64>,
    sectors: Vec<Zone>,
    /// Por setor: está ao alcance.
    near: Vec<bool>,
    /// Por arquivo: algum setor ao alcance o usa.
    wanted: Vec<bool>,
    /// Por arquivo: cabe na memória depois dos mais urgentes.
    kept: Vec<bool>,
    /// Do mais urgente ao que menos falta faz.
    order: Vec<usize>,
    urgency: Vec<f32>,
}

struct Zone {
    center: Vec3,
    radius: f32,
    files: Vec<usize>,
}

impl Plan {
    fn new(sizes: Vec<u64>, sectors: &[Sector], reach: Reach) -> Self {
        let zone = |sector: &Sector| {
            let mut files: Vec<_> = sector.things.iter().map(|thing| thing.file).collect();
            files.sort_unstable();
            files.dedup();
            Zone {
                center: sector.center,
                radius: sector.radius,
                files,
            }
        };
        let count = sizes.len();
        Self {
            reach,
            sizes,
            near: vec![false; sectors.len()],
            sectors: sectors.iter().map(zone).collect(),
            wanted: vec![false; count],
            kept: vec![false; count],
            order: (0..count).collect(),
            urgency: vec![0.; count],
        }
    }

    fn update(&mut self, eye: Vec3, ahead: Vec3, held: impl Fn(usize) -> bool) {
        self.wanted.fill(false);
        self.urgency.fill(f32::MAX);
        for (zone, near) in self.sectors.iter().zip(&mut self.near) {
            let edge = |from: Vec3| (from.distance(zone.center) - zone.radius).max(0.);
            let away = edge(eye).min(edge(ahead));
            *near = away
                <= if *near {
                    self.reach.leave
                } else {
                    self.reach.enter
                };
            for &file in &zone.files {
                self.wanted[file] |= *near;
                self.urgency[file] = self.urgency[file].min(away);
            }
        }
        for (file, urgency) in self.urgency.iter_mut().enumerate() {
            if held(file) {
                *urgency *= LOYALTY;
            }
        }
        let rank = |&file: &usize| (!self.wanted[file], self.urgency[file]);
        self.order.sort_by(|a, b| {
            let (a_rank, b_rank) = (rank(a), rank(b));
            let urgency = a_rank.1.total_cmp(&b_rank.1);
            a_rank.0.cmp(&b_rank.0).then(urgency).then(a.cmp(b))
        });
        let mut room = self.reach.memory;
        for &file in &self.order {
            // O que ninguém pede fica enquanto não faltar lugar.
            let useful = self.wanted[file] || held(file);
            self.kept[file] = useful && self.sizes[file] <= room;
            if self.kept[file] {
                room -= self.sizes[file];
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::testing::noise;
    use super::*;

    fn sector(at: Vec3, files: &[usize]) -> Sector {
        let thing = |&file: &usize| Thing {
            file,
            placement: Placement::default(),
        };
        Sector {
            center: at,
            radius: 10.,
            things: files.iter().map(thing).collect(),
        }
    }

    /// Cidade de 20×20 setores, cada um com três de sessenta arquivos.
    fn city(reach: Reach) -> Plan {
        let mut random = noise(5);
        let mut file = || ((random() * 0.5 + 0.5) * 59.9) as usize;
        let sectors: Vec<_> = (0..400)
            .map(|i| {
                let at = Vec3::new((i % 20) as f32 * 20., 0., (i / 20) as f32 * 20.);
                sector(at, &[file(), file(), file()])
            })
            .collect();
        let sizes = (0..60).map(|file| 1 + file % 7).collect();
        Plan::new(sizes, &sectors, reach)
    }

    #[test]
    fn the_nearest_fit_first_and_memory_never_overflows() {
        let reach = Reach {
            enter: 40.,
            leave: 55.,
            memory: 60,
            per_frame: 1,
        };
        let mut plan = city(reach);
        let mut held = vec![false; 60];
        let (mut tight, mut changes) = (0, 0);
        for step in 0..2000 {
            let t = step as f32 * 0.004;
            let eye = Vec3::new(190. + 170. * t.sin(), 0., 190. + 170. * (t * 1.7).cos());
            plan.update(eye, eye, |file| held[file]);
            let used: u64 = (0..60)
                .filter(|&f| plan.kept[f])
                .map(|f| plan.sizes[f])
                .sum();
            assert!(used <= reach.memory);
            let mut room = reach.memory;
            for &file in &plan.order {
                if plan.kept[file] {
                    room -= plan.sizes[file];
                } else if plan.wanted[file] {
                    // Só fica de fora quem não cabe depois dos mais próximos.
                    assert!(plan.sizes[file] > room);
                    tight += 1;
                }
            }
            let next: Vec<_> = (0..60).map(|f| plan.kept[f]).collect();
            changes += next.iter().zip(&held).filter(|(a, b)| a != b).count();
            held = next;
        }
        assert!(tight > 1000, "a memória nunca faltou: {tight}");
        // 7 m por passo de quadro seriam 3000 trocas à toa.
        assert!(changes < 1500, "{changes}");
    }

    #[test]
    fn walking_on_the_edge_loads_nothing_twice() {
        let reach = Reach {
            enter: 40.,
            leave: 55.,
            memory: 100,
            per_frame: 1,
        };
        let far = sector(Vec3::X * 50., &[0]);
        let mut plan = Plan::new(vec![1], &[far], reach);
        let (mut changes, mut held) = (0, false);
        for step in 0..200 {
            let sway = 5. * (step as f32 * 0.3).sin();
            let eye = Vec3::X * sway;
            plan.update(eye, eye, |_| held);
            changes += usize::from(plan.kept[0] != held);
            held = plan.kept[0];
        }
        assert_eq!(changes, 1);
    }

    #[test]
    fn speed_brings_the_way_ahead_in_early() {
        let reach = Reach {
            enter: 40.,
            leave: 55.,
            memory: 100,
            per_frame: 1,
        };
        let sides = [sector(Vec3::X * 80., &[0]), sector(Vec3::NEG_X * 80., &[1])];
        let mut plan = Plan::new(vec![1, 1], &sides, reach);
        plan.update(Vec3::ZERO, Vec3::X * 40., |_| false);
        assert_eq!(plan.near, [true, false]);
        assert_eq!(plan.kept, [true, false]);
    }
}
