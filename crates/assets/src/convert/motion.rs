//! De uma captura de estúdio a um clipe do jogo: troca de corpo, recorte,
//! ciclo fechado, chão no lugar e instantes de apoio de cada pé.

use super::{Capture, ConvertError};
use cosmos_animation::{
    Clip, Humanoid, LEFT_FOOT, Leg, Part, RIGHT_FOOT, Retarget, Role, Skeleton, Transform, role,
};
use glam::{Quat, Vec2, Vec3};
use std::{f32::consts::TAU, ops::Range};

/// Abaixo desta velocidade e altura a ponta do pé está no chão.
const STILL_FOOT: f32 = 0.45;
const LOW_FOOT: f32 = 0.035;
/// Falha ou piscada de apoio mais curta que isto é ruído da captura.
const BLINK: f32 = 0.07;
/// Acima desta velocidade média, o pé de apoio denuncia uma esteira.
const TREADMILL: f32 = 0.3;
/// Folga de altura do pé de apoio em uma esteira. Logo antes de tocar o chão e
/// logo depois de sair dele, o pé já não anda com ela.
const PRESSED: f32 = 0.015;
/// Quanto um ciclo pode se afastar de uma volta exata de passada.
const ODD_STEP: f32 = 0.08;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// Passada repetida: o conversor acha o melhor ciclo dentro do trecho.
    Cycle,
    /// Parado que se repete: respirar, vigiar. Usa quase o trecho inteiro.
    Loop,
    /// Movimento único que sai do lugar: a distância vira `travel`.
    Walk,
    /// Movimento único em volta de um ponto: golpe, queda, virar.
    Stay,
    /// Só o primeiro instante, para uma postura que ninguém gravou parada. A
    /// frente ainda é a do trecho inteiro.
    Pose,
}

#[derive(Clone, Debug)]
pub struct Cut {
    pub kind: Kind,
    /// Trecho em segundos.
    pub seconds: Range<f32>,
    /// Amostras por segundo do clipe pronto.
    pub rate: f32,
}

/// O que se mediu na conversão, para quem escolhe o trecho.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Quality {
    /// Trecho usado, em segundos da captura.
    pub start: f32,
    pub end: f32,
    /// Maior distância entre a mesma junta no começo e no fim do ciclo.
    pub seam: f32,
    /// Maior deslize da ponta de um pé durante um apoio.
    pub slide: f32,
    pub speed: f32,
}

/// Movimento já no corpo de destino, ainda andando pelo estúdio.
struct Take {
    poses: Vec<Vec<Transform>>,
    model: Vec<Vec<Transform>>,
}

pub fn convert(
    capture: &Capture,
    body: &Skeleton,
    cut: &Cut,
) -> Result<(Clip, Quality), ConvertError> {
    let fail = |what: &str| ConvertError::new(format!("{}: {what}", capture.name));
    let human = Humanoid::detect(body)?;
    let legs = human
        .legs(body)
        .ok_or_else(|| fail("o corpo de destino não tem pernas articuladas"))?;
    let reference = standing_like(capture, body).unwrap_or_else(|| capture.reference.clone());
    let retarget = Retarget::new(&capture.skeleton, &reference, body)?;
    let joints = capture.skeleton.len();
    let last = (capture.poses.len() / joints).saturating_sub(1);
    let ends = cut.seconds.start.max(0.)..cut.seconds.end.min(last as f32 / capture.rate);
    let frames = ((ends.end - ends.start) * cut.rate).floor();
    let forward = cut.seconds.start < cut.seconds.end;
    if !forward || frames.is_nan() || frames < 2. {
        return Err(fail("trecho vazio ou curto demais"));
    }

    let mut take = Take {
        poses: Vec::new(),
        model: Vec::new(),
    };
    let mut between = vec![Transform::IDENTITY; joints];
    for frame in 0..=frames as usize {
        let at = (ends.start + frame as f32 / cut.rate) * capture.rate;
        let from = (at as usize).min(last);
        let to = (from + 1).min(last);
        let row = |i: usize| &capture.poses[i * joints..][..joints];
        for ((out, a), b) in between.iter_mut().zip(row(from)).zip(row(to)) {
            *out = a.lerp(*b, (at - from as f32).clamp(0., 1.));
        }
        let mut pose = vec![Transform::IDENTITY; body.len()];
        retarget.pose(body, &between, &mut pose);
        take.poses.push(pose);
    }
    take.refresh(body);
    let rest = {
        let mut rest = vec![Transform::IDENTITY; body.len()];
        body.to_model(body.rest(), &mut rest);
        rest
    };
    let toes = legs.map(|leg: Leg| usize::from(leg.toe));

    // Antes de achar o chão: em esteira nenhum pé chega a parar.
    if cut.kind.travels() {
        take.leave_treadmill(human.hips, body, toes, &rest, cut.rate);
    }

    // O chão do estúdio raramente está em zero: vale a altura mais comum da
    // ponta dos pés quando ela para.
    let floor = {
        let mut heights = Vec::new();
        for pair in take.model.windows(2) {
            for toe in toes {
                let (a, b) = (pair[0][toe].translation, pair[1][toe].translation);
                if a.distance(b) * cut.rate < STILL_FOOT {
                    heights.push(b.y - rest[toe].translation.y);
                }
            }
        }
        heights.sort_by(f32::total_cmp);
        heights.get(heights.len() / 4).copied()
    };
    if let Some(floor) = floor {
        take.shift(human.hips, body, |_| Vec3::Y * -floor);
    }

    // Dedos, rosto e juntas de torção são mais da metade do esqueleto e só
    // acompanham o resto.
    let main: Vec<usize> = (0..body.len())
        .filter(|&joint| {
            let role = role(&body.names()[joint]);
            !matches!(role, None | Some(Role::Limb(_, Part::Finger(..))))
        })
        .collect();
    let count = take.poses.len();
    let used = match cut.kind {
        Kind::Cycle => {
            let lengths = (0.4 * cut.rate) as usize..(3. * cut.rate) as usize + 1;
            let turns = take.turns(human.hips, toes, &rest, cut.rate);
            let whole = |a: usize, b: usize| ((turns[b] - turns[a]).abs() - 1.).abs() < ODD_STEP;
            best_cycle(&take, human.hips, &main, cut, lengths, whole)
        }
        Kind::Loop => {
            let lengths = count * 7 / 10..count;
            best_cycle(&take, human.hips, &main, cut, lengths, |_, _| true)
        }
        Kind::Walk | Kind::Stay | Kind::Pose => Some(0..count - 1),
    }
    .ok_or_else(|| fail("nenhum ciclo que emende neste trecho"))?;
    take.poses = take.poses[used.start..=used.end].to_vec();
    take.model = take.model[used.start..=used.end].to_vec();

    // Leva o começo para a origem, com o caminho apontando para a frente.
    let ground = |v: Vec3| Vec3::new(v.x, 0., v.z);
    let hips = |take: &Take, i: usize| ground(take.model[i][human.hips].translation);
    let path = hips(&take, take.poses.len() - 1) - hips(&take, 0);
    let ahead = if (cut.kind.travels() || cut.kind == Kind::Pose) && path.length() > 0.2 {
        path
    } else {
        // Sem caminho, a frente é a do quadril na primeira amostra.
        let turn = take.model[0][human.hips].rotation * rest[human.hips].rotation.conjugate();
        ground(turn * Vec3::NEG_Z)
    };
    let facing = Quat::from_rotation_arc(ahead.normalize_or(Vec3::NEG_Z), Vec3::NEG_Z);
    take.place(body, Transform::new(facing, facing * -hips(&take, 0)));
    let length = path.length();
    if cut.kind == Kind::Pose {
        let instant = take.poses.swap_remove(0);
        take.poses = vec![instant; 2];
        take.refresh(body);
    }
    let steps = take.poses.len() - 1;

    let contacts = contacts(&take, toes, &rest, cut.rate, cut.kind.repeats());

    let mut seam = 0_f32;
    let mut travel = vec![0.; steps + 1];
    match cut.kind {
        Kind::Stay | Kind::Loop | Kind::Pose => {}
        Kind::Cycle => {
            for (i, travel) in travel.iter_mut().enumerate() {
                *travel = length * i as f32 / steps as f32;
            }
            let stride = length / steps as f32;
            take.shift(human.hips, body, |i| Vec3::Z * stride * i as f32);
        }
        Kind::Walk => {
            // Só avanço: o corpo balança para trás dentro de cada passo.
            let mut far = 0_f32;
            for (i, travel) in travel.iter_mut().enumerate() {
                far = far.max(-take.model[i][human.hips].translation.z);
                *travel = far;
            }
            let along = travel.clone();
            take.shift(human.hips, body, |i| Vec3::Z * along[i]);
        }
    }
    let cyclic = cut.kind.repeats();
    if cyclic {
        for &joint in &main {
            let (a, b) = (take.model[0][joint], take.model[steps][joint]);
            seam = seam.max(a.translation.distance(b.translation));
        }
        take.close(body);
    }
    // Depois de emendar, porque o acerto das pontas arrasta os pés.
    take.plant(body, legs, &contacts, &travel, cyclic);
    let slide = slide(&take, toes, &contacts, &travel);
    let poses: Vec<Transform> = take.poses.concat();
    let clip = Clip::compress(body, cut.rate, cyclic, &poses, travel, contacts)?;
    let at = |i: usize| ends.start + i as f32 / cut.rate;
    let quality = Quality {
        start: at(used.start),
        end: at(used.end),
        seam,
        slide,
        speed: clip.stride() / clip.duration(),
    };
    Ok((clip, quality))
}

/// O corpo da captura em pé, com as juntas viradas como no repouso de `like`,
/// que tem os mesmos ossos. Arquivo só de movimento costuma guardar como
/// repouso o primeiro quadro, e ninguém está em pé no meio de um passo.
pub fn standing_like(capture: &Capture, like: &Skeleton) -> Option<Vec<Transform>> {
    let mut rest = vec![Transform::IDENTITY; like.len()];
    like.to_model(like.rest(), &mut rest);
    let bones = &capture.skeleton;
    let mut reference = capture.reference.clone();
    let mut model = reference.clone();
    let mut shared = 0;
    for joint in 0..bones.len() {
        let parent = bones.parent(joint);
        let parent = parent.map_or(Transform::IDENTITY, |parent| model[parent]);
        if let Some(twin) = like.find(&bones.names()[joint]) {
            let turn = parent.rotation.conjugate() * rest[twin].rotation;
            reference[joint].rotation = turn.normalize();
            shared += 1;
        }
        model[joint] = parent * reference[joint];
    }
    if shared * 10 < like.len() * 9 {
        return None;
    }
    // Esticar as pernas sobe o quadril: os pés é que ficam no chão.
    let feet = |skeleton: &Skeleton, model: &[Transform]| {
        let human = Humanoid::detect(skeleton).ok()?;
        let toe = usize::from(human.legs(skeleton)?[0].toe);
        let floor = model[toe].translation.y;
        Some((floor, model[human.hips].translation.y - floor))
    };
    let (floor, height) = feet(bones, &model)?;
    let (like_floor, like_height) = feet(like, &rest)?;
    let rise = like_floor * height / like_height - floor;
    for (joint, local) in reference.iter_mut().enumerate() {
        if bones.parent(joint).is_none() {
            local.translation.y += rise;
        }
    }
    Some(reference)
}

impl Kind {
    fn repeats(self) -> bool {
        matches!(self, Self::Cycle | Self::Loop | Self::Pose)
    }
    fn travels(self) -> bool {
        matches!(self, Self::Cycle | Self::Walk)
    }
}

impl Take {
    fn refresh(&mut self, body: &Skeleton) {
        self.model = self
            .poses
            .iter()
            .map(|pose| {
                let mut model = pose.clone();
                body.to_model(pose, &mut model);
                model
            })
            .collect();
    }

    /// Desloca o corpo de cada amostra, em espaço do modelo.
    fn shift(&mut self, hips: usize, body: &Skeleton, by: impl Fn(usize) -> Vec3) {
        for (i, (pose, model)) in self.poses.iter_mut().zip(&self.model).enumerate() {
            let parent = body
                .parent(hips)
                .map_or(Transform::IDENTITY, |parent| model[parent]);
            let moved = model[hips].translation + by(i);
            pose[hips].translation = parent.inverse().point(moved);
        }
        self.refresh(body);
    }

    /// Quem anda no lugar, como em esteira, tem o pé de apoio correndo para
    /// trás. Devolve o corpo ao caminho que o deixa parado. Em uma captura que
    /// já anda, o pé de apoio não corre e nada muda.
    fn leave_treadmill(
        &mut self,
        hips: usize,
        body: &Skeleton,
        toes: [usize; 2],
        rest: &[Transform],
        rate: f32,
    ) {
        let pairs = self.model.windows(2);
        let lower: Vec<(f32, usize)> = pairs
            .clone()
            .map(|pair| {
                let height = |toe: usize| {
                    let of =
                        |model: &[Transform]| model[toe].translation.y - rest[toe].translation.y;
                    (of(&pair[0]).max(of(&pair[1])), toe)
                };
                let [left, right] = toes.map(height);
                if right.0 < left.0 { right } else { left }
            })
            .collect();
        let mut heights: Vec<f32> = lower.iter().map(|foot| foot.0).collect();
        heights.sort_by(f32::total_cmp);
        let floor = heights[heights.len() / 10];
        // Vizinho de um voo, o intervalo é parte apoio e parte ar.
        let pressed = |i: usize| lower.get(i).is_none_or(|foot| foot.0 < floor + PRESSED);
        let held: Vec<(usize, Vec3)> = pairs
            .zip(&lower)
            .enumerate()
            .filter(|&(i, _)| pressed(i.wrapping_sub(1)) && pressed(i) && pressed(i + 1))
            .map(|(i, (pair, &(_, toe)))| {
                let back = pair[0][toe].translation - pair[1][toe].translation;
                (i, Vec3::new(back.x, 0., back.z))
            })
            .collect();
        let mut path = vec![Vec3::ZERO];
        for i in 0..lower.len() {
            // No ar, entre dois passos de corrida, o corpo segue na velocidade
            // dos apoios vizinhos.
            let next = held.partition_point(|step| step.0 < i);
            let step = match (next.checked_sub(1).map(|i| held[i]), held.get(next)) {
                (_, Some(&(at, step))) if at == i => step,
                (Some((a, from)), Some(&(b, to))) => from.lerp(to, (i - a) as f32 / (b - a) as f32),
                (Some((_, step)), None) | (None, Some(&(_, step))) => step,
                (None, None) => Vec3::ZERO,
            };
            path.push(path[i] + step);
        }
        let end = path[path.len() - 1];
        if end.length() * rate > TREADMILL * (path.len() - 1) as f32 {
            self.shift(hips, body, |i| path[i]);
        }
    }

    /// Voltas de passada dadas até cada amostra. A distância de um pé ao outro,
    /// na direção do corpo, e a velocidade dela giram juntas uma vez por ciclo,
    /// mesmo em quem manca e nunca passa um pé pelo outro.
    fn turns(&self, hips: usize, toes: [usize; 2], rest: &[Transform], rate: f32) -> Vec<f32> {
        let apart: Vec<f32> = self
            .model
            .iter()
            .map(|model| {
                let turn = model[hips].rotation * rest[hips].rotation.conjugate();
                let ahead = (turn * Vec3::NEG_Z).with_y(0.).normalize_or(Vec3::NEG_Z);
                ahead.dot(model[toes[0]].translation - model[toes[1]].translation)
            })
            .collect();
        let last = apart.len() - 1;
        let reach = (0.06 * rate).round() as usize;
        let smooth: Vec<f32> = (0..=last)
            .map(|i| {
                // Janela simétrica até nas pontas: torta, ela adiantaria a fase.
                let reach = reach.min(i).min(last - i);
                let near = &apart[i - reach..=i + reach];
                near.iter().sum::<f32>() / near.len() as f32
            })
            .collect();
        // Nas pontas, a derivada da parábola pelas três amostras mais próximas.
        let edge =
            |a: usize, b: usize, c: usize| 2. * smooth[b] - 1.5 * smooth[a] - 0.5 * smooth[c];
        let speed: Vec<f32> = (0..=last)
            .map(|i| match i {
                0 => edge(0, 1, 2),
                i if i == last => -edge(last, last - 1, last - 2),
                i => (smooth[i + 1] - smooth[i - 1]) / 2.,
            })
            .collect();
        let middle = smooth.iter().sum::<f32>() / smooth.len() as f32;
        let power = |list: &[f32], from: f32| list.iter().map(|v| (v - from).powi(2)).sum::<f32>();
        let scale = (power(&smooth, middle) / power(&speed, 0.).max(1e-12)).sqrt();
        let at = |i: usize| Vec2::new(smooth[i] - middle, speed[i] * scale);
        let mut turns = vec![0.];
        for i in 1..=last {
            turns.push(turns[i - 1] + at(i - 1).angle_to(at(i)) / TAU);
        }
        turns
    }

    /// Leva o movimento inteiro por uma transformação rígida.
    fn place(&mut self, body: &Skeleton, by: Transform) {
        for pose in &mut self.poses {
            for (joint, local) in pose.iter_mut().enumerate() {
                if body.parent(joint).is_none() {
                    *local = by * *local;
                }
            }
        }
        self.refresh(body);
    }

    /// Reparte a diferença entre a última e a primeira pose pelo ciclo todo,
    /// metade para cada ponta, até as duas serem a mesma.
    fn close(&mut self, body: &Skeleton) {
        let steps = self.poses.len() - 1;
        let gaps: Vec<(Quat, Vec3)> = self.poses[0]
            .iter()
            .zip(&self.poses[steps])
            .map(|(a, b)| {
                let turn = a.rotation * b.rotation.conjugate();
                let turn = if turn.w < 0. { -turn } else { turn };
                (turn, a.translation - b.translation)
            })
            .collect();
        for (i, pose) in self.poses.iter_mut().enumerate() {
            let part = i as f32 / steps as f32 - 0.5;
            for (joint, (turn, shift)) in pose.iter_mut().zip(&gaps) {
                let turn = Quat::from_scaled_axis(turn.to_scaled_axis() * part);
                joint.rotation = (turn * joint.rotation).normalize();
                joint.translation += shift * part;
            }
        }
        self.poses[steps] = self.poses[0].clone();
        self.refresh(body);
    }

    /// Prende no lugar a ponta de cada pé enquanto ele apoia. O acerto se desfaz
    /// com o pé no ar, onde ninguém o vê.
    fn plant(
        &mut self,
        body: &Skeleton,
        legs: [Leg; 2],
        contacts: &[u8],
        travel: &[f32],
        cyclic: bool,
    ) {
        let last = self.model.len() - 1;
        let period = if cyclic { last } else { last + 1 };
        let mut shifts = vec![[Vec3::ZERO; 2]; period];
        for (side, (leg, bit)) in legs.iter().zip([LEFT_FOOT, RIGHT_FOOT]).enumerate() {
            let toe = usize::from(leg.toe);
            let down = |i: usize| contacts[i % period] & bit != 0;
            // Lugar no mundo. Num ciclo, o que passa do fim segue pelo caminho.
            let at = |i: usize| {
                let along = travel[i % period] + travel[last] * (i / period) as f32;
                self.model[i % period][toe].translation.with_y(0.) - Vec3::Z * along
            };
            // Num ciclo a contagem começa com o pé no ar, para não partir um apoio.
            let start = (0..period).find(|&i| cyclic && !down(i)).unwrap_or(0);
            let mut held: Vec<(usize, usize, Vec3)> = Vec::new();
            for i in start..start + period {
                match held.last_mut() {
                    _ if !down(i) => {}
                    Some((_, end, sum)) if *end + 1 == i => (*end, *sum) = (i, *sum + at(i)),
                    _ => held.push((i, i, at(i))),
                }
            }
            for (first, end, sum) in &mut held {
                *sum /= (*end - *first + 1) as f32;
            }
            // Instante e acerto na ponta de um apoio, contando as voltas vizinhas.
            let edge = |phase: usize, ends: bool| {
                let turn = (phase / held.len()) as f32 - 1.;
                let (first, end, place) = held[phase % held.len()];
                let i = if ends { end } else { first };
                let there = cyclic || turn == 0.;
                there.then(|| (i as f32 + turn * period as f32, place - at(i)))
            };
            for i in start..start + period {
                if held.is_empty() {
                    break;
                }
                let next = held.partition_point(|phase| phase.1 < i);
                let inside = held.get(next).filter(|phase| phase.0 <= i);
                shifts[i % period][side] = if let Some(phase) = inside {
                    phase.2 - at(i)
                } else {
                    let next = next + held.len();
                    match (edge(next - 1, true), edge(next, false)) {
                        (Some((a, from)), Some((b, to))) => {
                            let t = (i as f32 - a) / (b - a);
                            from.lerp(to, t * t * (3. - 2. * t))
                        }
                        (Some((_, shift)), None) | (None, Some((_, shift))) => shift,
                        (None, None) => Vec3::ZERO,
                    }
                };
            }
        }
        for (i, shifts) in shifts.iter().enumerate() {
            for (leg, shift) in legs.iter().zip(shifts) {
                let goal = self.model[i][usize::from(leg.limb.end)].translation + *shift;
                let (pose, model) = (&mut self.poses[i], &mut self.model[i]);
                leg.limb.reach(body, pose, model, goal, None, None);
            }
        }
        if cyclic {
            self.poses[last] = self.poses[0].clone();
        }
        self.refresh(body);
    }
}

/// Trecho que melhor emenda em si mesmo: mesma pose e mesma velocidade nas
/// duas pontas. Quem anda precisa andar na mesma direção. `whole` diz se o
/// trecho é um ciclo inteiro: em quem anda devagar, meio passo se parece mais
/// com o começo do que o passo seguinte.
fn best_cycle(
    take: &Take,
    hips: usize,
    joints: &[usize],
    cut: &Cut,
    lengths: Range<usize>,
    whole: impl Fn(usize, usize) -> bool,
) -> Option<Range<usize>> {
    let (last, rate) = (take.model.len() - 1, cut.rate);
    let place = |i: usize, joint: usize, turn: Quat| {
        let origin = take.model[i][hips].translation * Vec3::new(1., 0., 1.);
        turn * (take.model[i][joint].translation - origin)
    };
    let facing = |start: usize, end: usize| {
        if !cut.kind.travels() {
            return Some(Quat::IDENTITY);
        }
        let ahead = take.model[end][hips].translation - take.model[start][hips].translation;
        let ahead = Vec3::new(ahead.x, 0., ahead.z);
        (ahead.length() > 0.2).then(|| Quat::from_rotation_arc(ahead.normalize(), Vec3::NEG_Z))
    };
    let mut best: Option<(f32, Range<usize>)> = None;
    for length in lengths.start..lengths.end.min(last + 1) {
        // A tomada inteira também conta: muitas já vêm fechadas.
        for start in 0..=last - length {
            let end = start + length;
            let Some(turn) = facing(start, end).filter(|_| whole(start, end)) else {
                continue;
            };
            let mut cost = 0.;
            for &joint in joints {
                let gap = place(start, joint, turn) - place(end, joint, turn);
                let speed = |i: usize| {
                    let (a, b) = (i.saturating_sub(1), (i + 1).min(last));
                    (place(b, joint, turn) - place(a, joint, turn)) * rate / (b - a) as f32
                };
                cost += gap.length_squared() + 0.01 * (speed(start) - speed(end)).length_squared();
            }
            if best.as_ref().is_none_or(|b| cost < b.0) {
                best = Some((cost, start..end));
            }
        }
    }
    best.map(|b| b.1)
}

fn contacts(take: &Take, toes: [usize; 2], rest: &[Transform], rate: f32, cyclic: bool) -> Vec<u8> {
    let count = take.model.len();
    let mut out = vec![0; count];
    for (toe, bit) in toes.into_iter().zip([LEFT_FOOT, RIGHT_FOOT]) {
        let mut down: Vec<bool> = (0..count)
            .map(|i| {
                let (a, b) = (i.saturating_sub(1), (i + 1).min(count - 1));
                let moved = take.model[b][toe]
                    .translation
                    .distance(take.model[a][toe].translation);
                let height = take.model[i][toe].translation.y - rest[toe].translation.y;
                moved * rate / ((b - a) as f32) < STILL_FOOT && height < LOW_FOOT
            })
            .collect();
        let period = if cyclic { count - 1 } else { count };
        down.truncate(period);
        let shortest = (BLINK * rate).round() as usize;
        // Primeiro emenda as falhas, depois apaga os apoios que sobraram curtos.
        for value in [false, true] {
            erase_short(&mut down, value, shortest, cyclic);
        }
        for (i, out) in out.iter_mut().enumerate() {
            if down[i % period] {
                *out |= bit;
            }
        }
    }
    out
}

/// Inverte os trechos de `value` com até `shortest` amostras.
fn erase_short(list: &mut [bool], value: bool, shortest: usize, cyclic: bool) {
    let count = list.len();
    // Num ciclo a contagem começa em uma troca, para não partir um trecho.
    let start = if cyclic {
        (0..count).find(|&i| list[i] != list[(i + count - 1) % count])
    } else {
        Some(0)
    };
    let Some(start) = start else { return };
    let mut i = 0;
    while i < count {
        let at = |i: usize| (start + i) % count;
        let first = list[at(i)];
        let run = (i..count).take_while(|&k| list[at(k)] == first).count();
        let open = !cyclic && (i == 0 || i + run == count);
        if first == value && run <= shortest && !open {
            (i..i + run).for_each(|k| list[at(k)] = !value);
        }
        i += run;
    }
}

fn slide(take: &Take, toes: [usize; 2], contacts: &[u8], travel: &[f32]) -> f32 {
    let mut worst = 0_f32;
    for (toe, bit) in toes.into_iter().zip([LEFT_FOOT, RIGHT_FOOT]) {
        let mut held: Option<Vec3> = None;
        for ((model, down), travel) in take.model.iter().zip(contacts).zip(travel) {
            if down & bit == 0 {
                held = None;
                continue;
            }
            let at = model[toe].translation.with_y(0.) - Vec3::Z * *travel;
            worst = worst.max(at.distance(*held.get_or_insert(at)));
        }
    }
    worst
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn short_runs_disappear_even_across_the_seam() {
        let parse = |s: &str| s.chars().map(|c| c == '#').collect::<Vec<_>>();
        let mut list = parse("#..#####.###...#..##");
        erase_short(&mut list, false, 2, true);
        assert_eq!(list, parse("############...#####"));
        let mut list = parse(".#..######....#.....");
        erase_short(&mut list, true, 2, true);
        assert_eq!(list, parse("....######.........."));
        // Fora de um ciclo, o que toca a ponta pode continuar além dela.
        let mut list = parse("#...######....#....#");
        erase_short(&mut list, true, 2, false);
        assert_eq!(list, parse("#...######.........#"));
        let mut all = vec![true; 6];
        erase_short(&mut all, true, 2, true);
        assert_eq!(all, [true; 6]);
    }
}
