//! Descobre os cômodos pela própria geometria. Na altura da verga as paredes
//! fecham sobre portas e janelas, então basta inundar a planta nesse corte.
//! Assim uma casa nova ganha luz indireta própria sem cadastro.
use crate::{
    area::{Area, CELL},
    trace::Tree,
};
use glam::Vec3;
use std::collections::VecDeque;

pub const LINTEL: f32 = 2.3;
/// Vitrine e portão passam da verga comum. Basta uma altura fechada para separar.
const CUTS: [f32; 4] = [LINTEL, 2.6, 2.95, 3.3];
const NONE: u8 = 255;
/// Metros de transição de cada lado de um vão aberto. As sondas do cômodo já
/// contam a luz que entra por ele; isto só emenda a soleira.
const BLEND: f32 = 0.5;

pub struct Room {
    pub lo: Vec3,
    pub hi: Vec3,
}

/// Dona de cada célula, a vizinha do outro lado do vão e quanto ela entra.
pub type Cell = [u8; 4];

pub struct Plan {
    grid: Grid,
    owner: Vec<u8>,
    /// Fronteiras entre donos por onde se passa quando nada móvel as fecha.
    gaps: Vec<(u32, u32)>,
    pub rooms: Vec<Room>,
}

/// As células de uma `Area`, numeradas por linha.
#[derive(Clone, Copy)]
struct Grid {
    corner: [f32; 2],
    wide: usize,
    deep: usize,
}

impl Grid {
    fn new(area: &Area) -> Self {
        let [wide, deep] = area.cells();
        Self {
            corner: area.corner,
            wide,
            deep,
        }
    }

    fn center(&self, i: usize) -> [f32; 2] {
        [
            self.corner[0] + ((i % self.wide) as f32 + 0.5) * CELL,
            self.corner[1] + ((i / self.wide) as f32 + 0.5) * CELL,
        ]
    }

    fn at(&self, i: usize, y: f32) -> Vec3 {
        let [x, z] = self.center(i);
        Vec3::new(x, y, z)
    }

    fn neighbors(&self, i: usize) -> impl Iterator<Item = usize> + use<> {
        let Self { wide, deep, .. } = *self;
        let (x, z) = (i % wide, i / wide);
        [
            (x > 0).then(|| i - 1),
            (x + 1 < wide).then(|| i + 1),
            (z > 0).then(|| i - wide),
            (z + 1 < deep).then(|| i + wide),
        ]
        .into_iter()
        .flatten()
    }

    fn clear(&self, tree: &Tree, a: usize, b: usize, y: f32) -> bool {
        let (p, q) = (self.at(a, y), self.at(b, y));
        let d = q - p;
        let length = d.length();
        tree.hit(p, d / length, length, true).is_none()
    }

    /// Menor lado da caixa, em células. O oco das paredes também fecha uma área.
    fn breadth(&self, group: &[u32]) -> usize {
        let span = |part: &dyn Fn(usize) -> usize| {
            let cells = group.iter().map(|i| part(*i as usize));
            cells.clone().max().unwrap_or(0) - cells.min().unwrap_or(0)
        };
        span(&|i| i % self.wide).min(span(&|i| i / self.wide))
    }
}

/// Divide `count` tarefas entre `workers` linhas e junta na ordem.
pub fn spread<T: Send>(count: usize, workers: usize, work: impl Fn(usize) -> T + Sync) -> Vec<T> {
    let next = std::sync::atomic::AtomicUsize::new(0);
    let mut parts: Vec<(usize, T)> = std::thread::scope(|s| {
        let threads: Vec<_> = (0..workers.clamp(1, count.max(1)))
            .map(|_| {
                s.spawn(|| {
                    let mut mine = Vec::new();
                    loop {
                        let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        if i >= count {
                            return mine;
                        }
                        mine.push((i, work(i)));
                    }
                })
            })
            .collect();
        threads
            .into_iter()
            .flat_map(|t| t.join().unwrap())
            .collect()
    });
    parts.sort_by_key(|p| p.0);
    parts.into_iter().map(|p| p.1).collect()
}

impl Plan {
    /// `glass` fecha vitrines que sobem até o forro. A luz continua passando.
    pub fn new(area: &Area, tree: &Tree, glass: &Tree, workers: usize, limit: usize) -> Self {
        let grid = Grid::new(area);
        let Grid { wide, deep, .. } = grid;
        let cells = wide * deep;
        let ceiling: Vec<f32> = spread(deep, workers, |z| {
            (z * wide..(z + 1) * wide)
                .map(|i| {
                    tree.hit(grid.at(i, LINTEL), Vec3::Y, 7., true)
                        .and_then(|_| tree.hit(grid.at(i, LINTEL), Vec3::Y, 7., false))
                        .map_or(0., |h| h.0)
                })
                .collect::<Vec<_>>()
        })
        .concat();
        let open: Vec<[bool; 2]> = spread(deep, workers, |z| {
            (z * wide..(z + 1) * wide)
                .map(|i| {
                    let link = |j: usize, inside: bool| {
                        if !inside {
                            return false;
                        }
                        // O teto do vão é a própria verga. Vale o lado mais alto, senão o
                        // corte acima da vitrine se perde e a loja emenda na rua.
                        let top = LINTEL + ceiling[i].max(ceiling[j]);
                        (ceiling[i] == 0. && ceiling[j] == 0.)
                            || CUTS
                                .iter()
                                .filter(|y| **y == LINTEL || **y < top - 0.05)
                                .all(|y| grid.clear(tree, i, j, *y) && grid.clear(glass, i, j, *y))
                    };
                    [
                        link(i + 1, i % wide + 1 < wide),
                        link(i + wide, z + 1 < deep),
                    ]
                })
                .collect::<Vec<_>>()
        })
        .concat();
        let linked = |i: usize, j: usize| {
            let (a, b) = (i.min(j), i.max(j));
            open[a][usize::from(b - a == wide)]
        };
        let mut owner = vec![NONE; cells];
        let mut seen = vec![false; cells];
        let mut found: Vec<Vec<u32>> = Vec::new();
        for seed in 0..cells {
            if seen[seed] {
                continue;
            }
            seen[seed] = true;
            let mut group = vec![seed as u32];
            let mut next = 0;
            while next < group.len() {
                let i = group[next] as usize;
                next += 1;
                for j in grid.neighbors(i) {
                    if !seen[j] && linked(i, j) {
                        seen[j] = true;
                        group.push(j as u32);
                    }
                }
            }
            let bare = group.iter().filter(|i| ceiling[**i as usize] == 0.).count();
            if bare * 5 > group.len() {
                for i in group {
                    owner[i as usize] = 0;
                }
            } else if group.len() > 96 && grid.breadth(&group) > 5 {
                found.push(group);
            }
        }
        // Os maiores ficam com volume próprio. O resto usa o da rua.
        found.sort_by_key(|g| std::cmp::Reverse(g.len()));
        found.truncate(limit);
        let mut rooms = Vec::new();
        for (n, group) in found.iter().enumerate() {
            let mut lo = Vec3::splat(f32::MAX);
            let mut hi = Vec3::splat(f32::MIN);
            let mut floors = Vec::new();
            let mut tops = Vec::new();
            for &i in group {
                owner[i as usize] = n as u8 + 1;
                let p = grid.at(i as usize, LINTEL);
                lo = lo.min(p);
                hi = hi.max(p);
                if i % 7 == 0 {
                    tops.push(LINTEL + ceiling[i as usize]);
                    if let Some((d, _)) = tree.hit(p, Vec3::NEG_Y, 6., false) {
                        floors.push(LINTEL - d);
                    }
                }
            }
            floors.sort_by(f32::total_cmp);
            tops.sort_by(f32::total_cmp);
            lo.y = floors.get(floors.len() / 10).copied().unwrap_or(0.);
            hi.y = tops.get(tops.len() * 19 / 20).copied().unwrap_or(2.7);
            let edge = Vec3::new(CELL, 0., CELL) * 0.5;
            rooms.push(Room {
                lo: lo - edge,
                hi: hi + edge,
            });
        }
        // Armários altos e vãos de porta ficam de fora no corte da verga. Eles
        // pertencem a quem os alcança por baixo, o cômodo primeiro: a rua entrava
        // pela janela aberta e tomava o canto debaixo do armário aéreo.
        for indoors in [true, false] {
            let mut front: VecDeque<_> = (0..cells)
                .filter(|&i| owner[i] != NONE && (owner[i] > 0) == indoors)
                .filter(|&i| grid.neighbors(i).any(|j| owner[j] == NONE))
                .collect();
            while let Some(i) = front.pop_front() {
                for j in grid.neighbors(i) {
                    if owner[j] == NONE
                        && [0.5, 1.2, 1.9].iter().any(|y| grid.clear(tree, i, j, *y))
                    {
                        owner[j] = owner[i];
                        front.push_back(j);
                    }
                }
            }
        }
        // Miolo das paredes. Meia parede para cada lado evita que o rodapé leia a rua.
        for _ in 0..2 {
            let before = owner.clone();
            for i in 0..cells {
                if before[i] == NONE
                    && let Some(j) = grid
                        .neighbors(i)
                        .filter(|j| before[*j] != NONE)
                        .max_by_key(|j| before[*j])
                {
                    owner[i] = before[j];
                }
            }
        }
        for id in &mut owner {
            if *id == NONE {
                *id = 0;
            }
        }
        let gaps = (0..cells)
            .flat_map(|i| {
                grid.neighbors(i)
                    .filter(move |j| *j > i)
                    .map(move |j| (i, j))
            })
            .filter(|(i, j)| owner[*i] != owner[*j])
            .filter(|(i, j)| [0.35, 1.05].iter().all(|y| grid.clear(tree, *i, *j, *y)))
            // Debaixo do peitoril o miolo da parede também parece livre. Vão de
            // passagem não tem nada entre a cintura e o chão.
            .filter(|(i, j)| {
                [*i, *j].iter().all(|c| {
                    tree.hit(grid.at(*c, 1.05), Vec3::NEG_Y, 0.7, true)
                        .is_none()
                })
            })
            .map(|(i, j)| (i as u32, j as u32))
            .collect();
        Self {
            grid,
            owner,
            gaps,
            rooms,
        }
    }

    pub fn owner(&self, p: Vec3) -> usize {
        let x = (p.x - self.grid.corner[0]) / CELL;
        let z = (p.z - self.grid.corner[1]) / CELL;
        if x < 0. || z < 0. || x >= self.grid.wide as f32 || z >= self.grid.deep as f32 {
            return 0;
        }
        let id = self.owner[z as usize * self.grid.wide + x as usize] as usize;
        if id > 0 {
            let room = &self.rooms[id - 1];
            if p.y < room.lo.y - 0.3 || p.y > room.hi.y + 0.1 {
                return 0;
            }
        }
        id
    }

    /// Transição nos vãos. Uma porta fechada em `movable` corta a mistura.
    pub fn cells(&self, tree: &Tree, movable: &Tree) -> Vec<Cell> {
        let mut cells: Vec<Cell> = self.owner.iter().map(|id| [*id, *id, 0, 0]).collect();
        let mut front = VecDeque::new();
        for &(a, b) in &self.gaps {
            let (a, b) = (a as usize, b as usize);
            if !self.grid.clear(movable, a, b, 1.05) {
                continue;
            }
            for (i, j) in [(a, b), (b, a)] {
                if cells[i][2] == 0 {
                    cells[i] = [self.owner[i], self.owner[j], 127, 0];
                    front.push_back((i, i));
                }
            }
        }
        while let Some((i, source)) = front.pop_front() {
            for j in self.grid.neighbors(i) {
                if cells[j][2] > 0 || self.owner[j] != self.owner[i] {
                    continue;
                }
                let [a, b] = [self.grid.center(j), self.grid.center(source)];
                let far = (a[0] - b[0]).hypot(a[1] - b[1]) / BLEND;
                // A folha aberta não corta: o vão dela já foi julgado acima.
                if far < 1. && self.grid.clear(tree, i, j, 1.05) {
                    let share = (127. * (1. - far)) as u8;
                    cells[j] = [self.owner[j], cells[source][1], share.max(1), 0];
                    front.push_back((j, source));
                }
            }
        }
        cells
    }
}
