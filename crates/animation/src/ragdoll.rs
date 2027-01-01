//! Corpo solto: cai pelo próprio peso e pelo golpe que levou, e não por uma
//! gravação. Grãos com massa nas articulações, ligados por distâncias, em
//! integração de Verlet; a pose sai das direções entre eles.

use crate::{Humanoid, Part, Side, Skeleton, Transform, ik::frame};
use glam::{Mat3, Quat, Vec3};

/// Passo fixo: as ligações só ficam firmes com passo curto, e o mesmo golpe cai
/// igual em qualquer taxa de quadros.
const STEP: f32 = 1. / 120.;
const ROUNDS: usize = 10;
/// Acima disto o quadro travou, e o corpo não tenta recuperar o tempo perdido.
const LONGEST: f32 = 0.1;
/// Parte da velocidade que o ar e as juntas consomem a cada passo.
const DRAG: f32 = 0.004;
const STIFFNESS: f32 = 0.07;
/// Quanto do movimento rente ao chão sobra depois de um passo de contato.
const SLIP: f32 = 0.55;
/// O quadril não se afasta mais que isto de onde a simulação põe o corpo. Quem
/// tomba cai além dos próprios pés.
const LEASH: f32 = 1.15;
/// Aceleração com que um joelho em pé, já sem músculo, abre para o lado.
const FLOP: f32 = 5.;
/// Depois deste tempo o corpo para, mesmo que algo ainda o mova.
const LAST: f32 = 6.;

// Um grão por articulação. Os de membro vêm em pares, com o esquerdo primeiro.
const HIPS: usize = 0;
const CHEST: usize = 1;
const NECK: usize = 2;
const HEAD: usize = 3;
const SHOULDER: usize = 4;
const ELBOW: usize = 6;
const WRIST: usize = 8;
const PALM: usize = 10;
const HIP: usize = 12;
const KNEE: usize = 14;
const ANKLE: usize = 16;
const TOE: usize = 18;
const GRAINS: usize = 20;

/// Do osso à pele do lado em que o corpo deita, em metros.
const RADIUS: [f32; GRAINS] = [
    0.115, 0.125, 0.07, 0.095, 0.085, 0.085, 0.045, 0.045, 0.032, 0.032, 0.022, 0.022, 0.1, 0.1,
    0.06, 0.06, 0.05, 0.05, 0.028, 0.028,
];
/// O tronco puxa os membros, e não o contrário.
const LIGHTNESS: [f32; GRAINS] = [
    0.35, 0.4, 0.8, 0.9, 0.7, 0.7, 1.6, 1.6, 2., 2., 2.4, 2.4, 0.5, 0.5, 0.9, 0.9, 1.4, 1.4, 2., 2.,
];

/// Distância permitida entre dois grãos.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Tie {
    a: usize,
    b: usize,
    least: f32,
    most: f32,
}

/// Músculo que ainda tenta manter dois grãos à distância de antes da queda, com
/// a firmeza `grip` por volta do cálculo, até ceder em `lasts` segundos.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Tone {
    a: usize,
    b: usize,
    length: f32,
    grip: f32,
    lasts: f32,
}

/// Dois ossos que dobram para um lado só.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Hinge {
    upper: u16,
    lower: u16,
    end: u16,
    grains: [usize; 4],
    /// Eixo da dobra em repouso.
    axis: Vec3,
    /// Para onde a articulação do meio aponta, no corpo em repouso.
    out: Vec3,
}

/// Medidas do corpo em repouso, iguais para todos que o dividem.
#[derive(Clone, Debug, PartialEq)]
pub struct Cage {
    /// Junta de cada grão e onde ele fica no espaço dela.
    grains: [(u16, Vec3); GRAINS],
    rest: [Vec3; GRAINS],
    /// Orientação de cada junta em repouso, no espaço do modelo.
    turns: Vec<Quat>,
    ties: Vec<Tie>,
    hinges: Vec<Hinge>,
    /// Quem segue o tronco: 0 é a bacia, 1 o peito e 2 a cabeça.
    trunk: Vec<(u16, f32)>,
    hips: u16,
    /// Primeira junta da coluna.
    waist: u16,
}

/// Onde o caminho entre dois pontos do mundo encontra uma parede, e a normal
/// ali.
pub type Wall<'a> = &'a dyn Fn(Vec3, Vec3) -> Option<(Vec3, Vec3)>;

impl Cage {
    pub fn new(skeleton: &Skeleton, body: &Humanoid) -> Option<Self> {
        let mut model = vec![Transform::IDENTITY; skeleton.len()];
        skeleton.to_model(skeleton.rest(), &mut model);
        let at = |joint: usize| model[joint].translation;
        let chest = *body.spine.last()?;
        let neck = body.neck.first().copied().unwrap_or(body.head);
        let mut places = [(0, Vec3::ZERO); GRAINS];
        places[HIPS] = (body.hips, at(body.hips));
        places[CHEST] = (chest, at(chest));
        places[NECK] = (neck, at(neck));
        // A junta da cabeça fica na nuca, e o peso dela no meio do crânio.
        places[HEAD] = (body.head, at(body.head) + Vec3::new(0., 0.09, -0.02));
        for (i, side) in [Side::Left, Side::Right].into_iter().enumerate() {
            let joint = |part| body.limb(side, part);
            for (grain, part) in [
                (SHOULDER, Part::UpperArm),
                (ELBOW, Part::LowerArm),
                (WRIST, Part::Hand),
                (HIP, Part::UpperLeg),
                (KNEE, Part::LowerLeg),
                (ANKLE, Part::Foot),
            ] {
                places[grain + i] = (joint(part)?, at(joint(part)?));
            }
            let (elbow, wrist) = (places[ELBOW + i].1, places[WRIST + i]);
            let palm = joint(Part::Finger(2, 0)).map(at);
            let palm = palm.unwrap_or(wrist.1 + (wrist.1 - elbow).normalize_or_zero() * 0.09);
            places[PALM + i] = (wrist.0, palm);
            let ankle = places[ANKLE + i];
            let toe = joint(Part::Toes).map(at);
            let toe = toe.unwrap_or(ankle.1 + Vec3::new(0., -0.07, -0.13));
            places[TOE + i] = (ankle.0, toe);
        }
        let rest = places.map(|place| place.1);
        let grains = places.map(|(joint, at)| (joint as u16, model[joint].inverse().point(at)));

        let mut hinges = Vec::new();
        for i in 0..2 {
            // O tornozelo vai para trás quando o joelho dobra, e a mão para a frente
            // quando o cotovelo dobra.
            for (chain, back) in [
                ([HIP, KNEE, ANKLE, TOE], Vec3::Z),
                ([SHOULDER, ELBOW, WRIST, PALM], Vec3::NEG_Z),
            ] {
                let grains = chain.map(|grain| grain + i);
                let along = (rest[grains[1]] - rest[grains[0]]).try_normalize()?;
                hinges.push(Hinge {
                    upper: places[grains[0]].0 as u16,
                    lower: places[grains[1]].0 as u16,
                    end: places[grains[2]].0 as u16,
                    grains,
                    axis: along.cross(back).try_normalize()?,
                    out: -back,
                });
            }
        }

        // A bacia é tudo de que as pernas pendem.
        let mut trunk = Vec::new();
        let mut above = skeleton.parent(places[HIP].0);
        while let Some(joint) = above {
            trunk.push((joint as u16, 0.));
            above = skeleton.parent(joint);
        }
        let back = body.back(skeleton);
        for (i, &joint) in back.iter().enumerate() {
            trunk.push((joint as u16, (i + 1) as f32 / back.len() as f32));
        }
        for (i, &joint) in body.neck.iter().filter(|&&j| j < body.head).enumerate() {
            let share = (i + 1) as f32 / (body.neck.len() + 1) as f32;
            trunk.push((joint as u16, 1. + share));
        }
        trunk.push((body.head as u16, 2.));
        for side in [Side::Left, Side::Right] {
            trunk.extend(body.limb(side, Part::Shoulder).map(|j| (j as u16, 1.)));
        }
        trunk.sort_by_key(|part| part.0);
        Some(Self {
            grains,
            ties: ties(&rest),
            rest,
            turns: model.iter().map(|t| t.rotation).collect(),
            hinges,
            trunk,
            hips: body.hips as u16,
            waist: *back.first()? as u16,
        })
    }
}

fn ties(rest: &[Vec3; GRAINS]) -> Vec<Tie> {
    let mut ties = Vec::new();
    let mut tie = |a: usize, b: usize, least: f32, most: f32| {
        let length = rest[a].distance(rest[b]);
        ties.push(Tie {
            a,
            b,
            least: length * least,
            most: length * most,
        });
    };
    tie(HIPS, CHEST, 1., 1.);
    tie(CHEST, NECK, 1., 1.);
    tie(NECK, HEAD, 1., 1.);
    tie(SHOULDER, SHOULDER + 1, 1., 1.);
    tie(HIP, HIP + 1, 1., 1.);
    // A coluna dobra e torce, mas não fecha como um canivete.
    tie(HIPS, NECK, 0.93, 1.);
    tie(CHEST, HEAD, 0.8, 1.01);
    for i in 0..2 {
        let other = 1 - i;
        tie(CHEST, SHOULDER + i, 1., 1.);
        tie(NECK, SHOULDER + i, 1., 1.);
        tie(HIPS, HIP + i, 1., 1.);
        tie(CHEST, HIP + i, 0.95, 1.04);
        tie(SHOULDER + i, HIP + i, 0.8, 1.06);
        tie(SHOULDER + i, HIP + other, 0.82, 1.06);
        tie(HEAD, SHOULDER + i, 0.75, 1.15);
        for (from, to) in [
            (SHOULDER, ELBOW),
            (ELBOW, WRIST),
            (WRIST, PALM),
            (HIP, KNEE),
            (KNEE, ANKLE),
            (ANKLE, TOE),
        ] {
            tie(from + i, to + i, 1., 1.);
        }
        tie(KNEE + i, TOE + i, 0.88, 1.12);
        tie(ELBOW + i, PALM + i, 0.8, 1.03);
        // Coxa: sobe até perto do peito, quase não vai para trás nem abre.
        tie(CHEST, KNEE + i, 0.62, 1.03);
        tie(HIP + other, KNEE + i, 0.9, 1.3);
    }
    let length = |a: usize, b: usize| rest[a].distance(rest[b]);
    let mut limit = |a, b, least, most| ties.push(Tie { a, b, least, most });
    for i in 0..2 {
        let other = 1 - i;
        let leg = length(HIP + i, KNEE + i) + length(KNEE + i, ANKLE + i);
        let arm = length(SHOULDER + i, ELBOW + i) + length(ELBOW + i, WRIST + i);
        limit(HIP + i, ANKLE + i, 0.4 * leg, leg);
        limit(SHOULDER + i, WRIST + i, 0.3 * arm, arm);
        // Um membro não atravessa o outro nem o tronco.
        limit(KNEE + i, ANKLE + other, 0.11, f32::MAX);
        for (joint, chest, hips) in [(ELBOW, 0.2, 0.2), (WRIST, 0.18, 0.17), (PALM, 0.17, 0.16)] {
            limit(CHEST, joint + i, chest, f32::MAX);
            limit(HIPS, joint + i, hips, f32::MAX);
            limit(HIP + i, joint + i, 0.13, f32::MAX);
        }
    }
    limit(KNEE, KNEE + 1, 0.13, f32::MAX);
    limit(ANKLE, ANKLE + 1, 0.11, f32::MAX);
    ties
}

/// Pernas cedem antes do tronco, e os braços quase não resistem: o corpo tomba
/// sobre os pés em vez de desabar em cima deles.
fn tone(grains: &[Grain; GRAINS]) -> Vec<Tone> {
    let mut all = Vec::new();
    let mut hold = |a: usize, b: usize, grip: f32, lasts: f32| {
        all.push(Tone {
            a,
            b,
            length: grains[a].at.distance(grains[b].at),
            grip,
            lasts,
        });
    };
    hold(HIPS, NECK, 0.35, 0.8);
    hold(CHEST, HEAD, 0.35, 0.8);
    for i in 0..2 {
        hold(HIP + i, ANKLE + i, 0.25, 0.35);
        hold(CHEST, KNEE + i, 0.25, 0.35);
        hold(SHOULDER + i, HIP + i, 0.35, 0.8);
        hold(SHOULDER + i, HIP + 1 - i, 0.35, 0.8);
        hold(SHOULDER + i, WRIST + i, 0.08, 0.6);
        hold(CHEST, ELBOW + i, 0.08, 0.6);
        hold(HIPS, ELBOW + i, 0.08, 0.6);
    }
    all
}

/// Encurta o vão entre dois grãos em `excess`, e o mais leve anda mais.
fn draw_together(grains: &mut [Grain; GRAINS], a: usize, b: usize, excess: Vec3) {
    let pull = excess / (LIGHTNESS[a] + LIGHTNESS[b]);
    grains[a].at += pull * LIGHTNESS[a];
    grains[b].at -= pull * LIGHTNESS[b];
}

#[derive(Clone, Copy, Debug)]
struct Grain {
    at: Vec3,
    before: Vec3,
}

/// Um corpo caindo ou caído.
#[derive(Clone, Debug)]
pub struct Ragdoll {
    grains: [Grain; GRAINS],
    tone: Vec<Tone>,
    /// Tamanho do indivíduo em relação ao corpo cadastrado.
    size: f32,
    /// Tempo de quadro ainda não simulado.
    owed: f32,
    age: f32,
    still: f32,
}

impl Ragdoll {
    /// Solta o corpo da pose `model`, que se move com `velocity` sobre um chão na
    /// altura `floor`. `topple` é para onde ele tomba, em rad/s em torno dos pés, e
    /// `seed` decide qual joelho cede primeiro.
    pub fn new(
        cage: &Cage,
        root: Transform,
        model: &[Transform],
        velocity: Vec3,
        topple: Vec3,
        floor: f32,
        seed: f32,
    ) -> Self {
        let place =
            |(joint, offset): (u16, Vec3)| root.point(model[usize::from(joint)].point(offset));
        let mut doll = Self {
            grains: cage.grains.map(|grain| Grain {
                at: place(grain),
                before: place(grain),
            }),
            tone: Vec::new(),
            size: root.scale,
            owed: 0.,
            age: 0.,
            still: 0.,
        };
        // Um joelho travado para trás ou um pé dentro do chão, corrigido já com o
        // corpo solto, viraria velocidade: o corpo saltaria em vez de cair.
        for _ in 0..3 * ROUNDS {
            doll.constrain(cage, floor);
        }
        doll.tone = tone(&doll.grains);
        for grain in &mut doll.grains {
            let speed = velocity + topple * (grain.at.y - floor).max(0.);
            grain.before = grain.at - speed * STEP;
        }
        // Os joelhos cedem para a frente: ninguém tomba como tábua.
        let ahead = root.rotation * Vec3::NEG_Z;
        let side = root.rotation * Vec3::X;
        let lean = (seed * 12.9898).sin();
        for i in 0..2 {
            let first = if (i == 0) == (lean > 0.) { 1.2 } else { 0.5 };
            doll.grains[KNEE + i].before -= (ahead * first + side * 0.25 * lean) * STEP;
        }
        doll
    }

    /// Golpe em `at`, no mundo, que dá `push` m/s à parte atingida e, ao resto do
    /// corpo, conforme a distância.
    pub fn strike(&mut self, at: Vec3, push: Vec3) {
        for grain in &mut self.grains {
            let near = 1. - (grain.at.distance(at) / 0.9).min(1.);
            grain.before -= push * (near * near * STEP);
        }
        self.still = 0.;
        self.age = self.age.min(LAST - 2.);
    }

    /// Parou de vez, e avançar não muda mais nada.
    pub fn asleep(&self) -> bool {
        self.still > 0.4 || self.age > LAST
    }

    /// Avança `dt` segundos. `root` é onde a simulação põe o corpo, com o chão na
    /// altura dela.
    pub fn advance(&mut self, cage: &Cage, root: Transform, dt: f32, wall: Wall) {
        self.owed += dt.clamp(0., LONGEST);
        while self.owed >= STEP {
            self.owed -= STEP;
            if !self.asleep() {
                self.step(cage, root.translation, wall);
            }
        }
    }

    /// Deixa o corpo já caído, para quem entra em cena morto.
    pub fn settle(&mut self, cage: &Cage, root: Transform, wall: Wall) {
        while !self.asleep() {
            self.step(cage, root.translation, wall);
        }
    }

    fn step(&mut self, cage: &Cage, root: Vec3, wall: Wall) {
        for grain in &mut self.grains {
            let speed = (grain.at - grain.before) * (1. - DRAG);
            grain.before = grain.at;
            grain.at += speed + Vec3::NEG_Y * (9.81 * STEP * STEP);
        }
        // Juntas de verdade não balançam soltas: vizinhos se freiam.
        for tie in cage.ties.iter().filter(|tie| tie.least == tie.most) {
            let speed = |grain: &Grain| grain.at - grain.before;
            let gap = speed(&self.grains[tie.b]) - speed(&self.grains[tie.a]);
            let (a, b) = (LIGHTNESS[tie.a], LIGHTNESS[tie.b]);
            self.grains[tie.a].at += gap * (STIFFNESS * a / (a + b));
            self.grains[tie.b].at -= gap * (STIFFNESS * b / (a + b));
        }
        if self.age > 0.45 {
            for i in 0..2 {
                let [knee, hip, ankle] = [KNEE, HIP, ANKLE].map(|part| self.grains[part + i].at);
                if knee.y > hip.y.max(ankle.y) + 0.1 * self.size {
                    let out = (hip - self.grains[HIP + 1 - i].at).with_y(0.);
                    self.grains[KNEE + i].at += out.normalize_or_zero() * (FLOP * STEP * STEP);
                }
            }
        }
        for (i, grain) in self.grains.iter_mut().enumerate() {
            let path = grain.at - grain.before;
            let radius = RADIUS[i] * self.size;
            let ahead = path.normalize_or_zero() * (path.length() + radius);
            if let Some((point, normal)) = wall(grain.before, grain.before + ahead) {
                let deep = radius - (grain.at - point).dot(normal);
                if deep > 0. {
                    grain.at += normal * deep;
                    // Encostar não arremessa.
                    let away = (grain.at - grain.before).dot(normal).max(0.);
                    grain.before += normal * away;
                }
            }
        }
        for _ in 0..ROUNDS {
            for tone in &self.tone {
                let grip = tone.grip * (1. - self.age / tone.lasts).max(0.);
                let gap = self.grains[tone.b].at - self.grains[tone.a].at;
                let excess = gap - gap.normalize_or_zero() * tone.length;
                draw_together(&mut self.grains, tone.a, tone.b, excess * grip);
            }
            self.constrain(cage, root.y);
        }
        // Longe demais, quem se levanta escorregaria de volta para a posição dele.
        let away = (self.grains[HIPS].at - root).with_y(0.);
        let excess = away - away.clamp_length_max(LEASH);
        let mut fastest = 0_f32;
        for (grain, radius) in self.grains.iter_mut().zip(RADIUS) {
            grain.at -= excess * 0.15;
            if grain.at.y < root.y + radius * self.size + 2e-3 {
                let drift = (grain.at - grain.before).with_y(0.);
                grain.before += drift * (1. - SLIP);
                // O chão devolve pouco: corpo não quica.
                let rise = (grain.at.y - grain.before.y).max(0.);
                grain.before.y += 0.7 * rise;
            }
            fastest = fastest.max(grain.at.distance(grain.before));
        }
        self.age += STEP;
        self.still = if fastest < 0.05 * STEP {
            self.still + STEP
        } else {
            0.
        };
    }

    /// Uma volta pelas ligações, pelas dobras e pelo chão.
    fn constrain(&mut self, cage: &Cage, floor: f32) {
        for tie in &cage.ties {
            let gap = self.grains[tie.b].at - self.grains[tie.a].at;
            let length = gap.length();
            let goal = length.clamp(tie.least * self.size, tie.most * self.size);
            if goal == length || length < 1e-5 {
                continue;
            }
            draw_together(
                &mut self.grains,
                tie.a,
                tie.b,
                gap * ((length - goal) / length),
            );
        }
        let [pelvis, chest] = [self.pelvis(cage), self.chest(cage)];
        for hinge in &cage.hinges {
            let body = if hinge.grains[0] >= HIP {
                pelvis
            } else {
                chest
            };
            self.hold_hinge(hinge, body * hinge.out);
        }
        for (grain, radius) in self.grains.iter_mut().zip(RADIUS) {
            grain.at.y = grain.at.y.max(floor + radius * self.size);
        }
    }

    fn hold_hinge(&mut self, hinge: &Hinge, out: Vec3) {
        let [top, middle, end, _] = hinge.grains;
        let (a, b, c) = (
            self.grains[top].at,
            self.grains[middle].at,
            self.grains[end].at,
        );
        let axis = (c - a).normalize_or_zero();
        let out = (out - axis * out.dot(axis)).normalize_or_zero();
        let wrong = -(b - a).dot(out);
        if wrong > 0. {
            self.grains[middle].at += out * (0.5 * wrong);
            self.grains[top].at -= out * (0.15 * wrong);
            self.grains[end].at -= out * (0.35 * wrong);
        }
    }

    /// Quanto o tronco girou desde o repouso, por dois pares de grãos.
    fn turn(&self, cage: &Cage, across: [usize; 2], along: [usize; 2]) -> Quat {
        let basis = |at: &dyn Fn(usize) -> Vec3| {
            let up = (at(along[1]) - at(along[0])).normalize_or(Vec3::Y);
            let right = at(across[1]) - at(across[0]);
            let right = (right - up * right.dot(up)).normalize_or(up.any_orthonormal_vector());
            Mat3::from_cols(right, up, right.cross(up))
        };
        let now = basis(&|i| self.grains[i].at);
        let rest = basis(&|i| cage.rest[i]);
        Quat::from_mat3(&(now * rest.transpose())).normalize()
    }
    fn pelvis(&self, cage: &Cage) -> Quat {
        self.turn(cage, [HIP, HIP + 1], [HIPS, CHEST])
    }
    fn chest(&self, cage: &Cage) -> Quat {
        self.turn(cage, [SHOULDER, SHOULDER + 1], [CHEST, NECK])
    }

    /// Escreve a pose em `local`. Dedos, rosto e o que mais não tem grão ficam
    /// como chegaram. `model` é rascunho.
    pub fn pose(
        &self,
        cage: &Cage,
        skeleton: &Skeleton,
        root: Transform,
        local: &mut [Transform],
        model: &mut [Transform],
    ) {
        let home = root.rotation.conjugate();
        let along = |from: usize, to: usize| {
            (self.grains[to].at - self.grains[from].at).normalize_or_zero()
        };
        let rest = |from: usize, to: usize| (cage.rest[to] - cage.rest[from]).normalize_or_zero();
        let (pelvis, chest) = (self.pelvis(cage), self.chest(cage));
        let nod = Quat::from_rotation_arc(chest * rest(NECK, HEAD), along(NECK, HEAD));
        let head = nod * chest;

        // Quanto cada junta girou no mundo. Quem não aparece aqui pende do pai.
        let mut limbs = [(u16::MAX, Quat::IDENTITY); 12];
        for (hinge, limbs) in cage.hinges.iter().zip(limbs.as_chunks_mut::<3>().0) {
            let [a, b, c, d] = hinge.grains;
            let body = if a >= HIP { pelvis } else { chest };
            let (upper, lower) = (along(a, b), along(b, c));
            // Esticado, o plano da dobra some, e vale o que o tronco dita.
            let folded = upper.cross(lower);
            let known = (folded.length() / 0.25).min(1.);
            let carried = body * hinge.axis;
            let axis = folded.normalize_or_zero() * known + carried * (1. - known);
            let turn =
                |now: Vec3, before: Vec3| frame(now, axis) * frame(before, hinge.axis).conjugate();
            let upper = turn(upper, rest(a, b));
            let lower = turn(lower, rest(b, c));
            let bend = Quat::from_rotation_arc(lower * rest(c, d), along(c, d));
            *limbs = [
                (hinge.upper, upper),
                (hinge.lower, lower),
                (hinge.end, bend * lower),
            ];
        }
        // Entre dois grãos a coluna e o pescoço dobram em várias juntas, e a ponta do
        // arco cai fora da reta. As voltas seguintes giram cada um até o grão.
        let mut lean = [Quat::IDENTITY; 2];
        for round in 0..3 {
            let mut trunk = cage.trunk.iter().peekable();
            for joint in 0..skeleton.len() {
                let parent = skeleton.parent(joint);
                let above = parent.map_or(Transform::IDENTITY, |parent| model[parent]);
                let mut turn = limbs
                    .iter()
                    .find(|l| usize::from(l.0) == joint)
                    .map(|l| l.1);
                if let Some(&&(_, place)) = trunk.peek().filter(|part| usize::from(part.0) == joint)
                {
                    trunk.next();
                    turn = Some(match place {
                        ..=0. => pelvis,
                        ..1. => lean[0] * pelvis.slerp(chest, place),
                        1. => chest,
                        _ => lean[1] * chest.slerp(head, place - 1.),
                    });
                }
                if let Some(turn) = turn {
                    let world = home * turn * cage.turns[joint];
                    local[joint].rotation = (above.rotation.conjugate() * world).normalize();
                    local[joint].translation = skeleton.rest()[joint].translation;
                }
                model[joint] = above * local[joint];
            }
            // O corpo inteiro vai junto, para o quadril cair onde o grão dele está.
            let hips = root.inverse().point(self.grains[HIPS].at);
            let shift = hips - model[usize::from(cage.hips)].translation;
            for (joint, &parent) in skeleton.parents().iter().enumerate() {
                if parent == crate::NO_PARENT {
                    local[joint].translation += shift;
                }
            }
            skeleton.to_model(local, model);
            if round == 2 {
                break;
            }
            for (lean, (from, tip)) in lean
                .iter_mut()
                .zip([(cage.waist, CHEST), (cage.grains[NECK].0, HEAD)])
            {
                let from = root.point(model[usize::from(from)].translation);
                let (joint, offset) = cage.grains[tip];
                let shown = root.point(model[usize::from(joint)].point(offset)) - from;
                let wanted = self.grains[tip].at - from;
                *lean =
                    Quat::from_rotation_arc(shown.normalize_or_zero(), wanted.normalize_or_zero())
                        * *lean;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Body, human};

    const OPEN: Wall = &|_, _| None;

    struct Fall {
        skeleton: Skeleton,
        cage: Cage,
        doll: Ragdoll,
        root: Transform,
    }

    impl Fall {
        fn new(push: Vec3, seed: f32) -> Self {
            let skeleton = human::skeleton();
            let cage = Body::human(skeleton.clone()).unwrap().cage.unwrap();
            let mut model = vec![Transform::IDENTITY; skeleton.len()];
            skeleton.to_model(skeleton.rest(), &mut model);
            let root = Transform {
                scale: 0.94,
                ..Transform::new(Quat::from_rotation_y(0.7), Vec3::new(3., 0.2, -5.))
            };
            let at = root.point(Vec3::new(0., 1.55, 0.));
            let floor = root.translation.y;
            let way = push.normalize_or(Vec3::new(seed.sin(), 0., seed.cos()));
            let mut doll = Ragdoll::new(&cage, root, &model, Vec3::ZERO, way * 1.2, floor, seed);
            doll.strike(at, push);
            Self {
                skeleton,
                cage,
                doll,
                root,
            }
        }

        fn run(&mut self, seconds: f32, dt: f32) {
            for _ in 0..(seconds / dt).round() as usize {
                self.doll.advance(&self.cage, self.root, dt, OPEN);
            }
        }

        fn height(&self, grain: usize) -> f32 {
            self.doll.grains[grain].at.y - self.root.translation.y
        }
    }

    #[test]
    fn a_struck_body_ends_flat_on_the_ground_and_stops() {
        for seed in 0..12 {
            let angle = seed as f32 * 0.6;
            let push = Vec3::new(angle.cos(), 0., angle.sin()) * (seed % 4) as f32 * 1.5;
            let mut fall = Fall::new(push, seed as f32);
            fall.run(1.2, 1. / 60.);
            assert!(fall.height(HEAD) < 0.75, "{seed}: {}", fall.height(HEAD));
            fall.run(4.8, 1. / 60.);
            for grain in [HIPS, CHEST, HEAD, KNEE, KNEE + 1] {
                let height = fall.height(grain);
                assert!(height < 0.42, "{seed} {grain}: {height}");
            }
            assert!(fall.doll.asleep(), "{seed}");
            for (i, grain) in fall.doll.grains.iter().enumerate() {
                assert!(grain.at.is_finite());
                assert!(
                    fall.height(i) > 0.94 * RADIUS[i] - 0.012,
                    "{seed} {i}: {}",
                    fall.height(i)
                );
            }
        }
    }

    #[test]
    fn bones_keep_their_length_and_knees_never_bend_forward() {
        let mut fall = Fall::new(Vec3::new(2., 0., 3.), 1.);
        for _ in 0..240 {
            fall.run(1. / 60., 1. / 60.);
            for tie in fall.cage.ties.iter().filter(|tie| tie.least == tie.most) {
                let [a, b] = [tie.a, tie.b].map(|i| fall.doll.grains[i].at);
                let stretch = (a.distance(b) / (0.94 * tie.most) - 1.).abs();
                assert!(stretch < 0.06, "{} {}: {stretch}", tie.a, tie.b);
            }
            let ahead = fall.doll.pelvis(&fall.cage) * Vec3::NEG_Z;
            for i in 0..2 {
                let [a, b, c] = [HIP, KNEE, ANKLE].map(|g| fall.doll.grains[g + i].at);
                let axis = (c - a).normalize();
                let out = (ahead - axis * ahead.dot(axis)).normalize();
                assert!((b - a).dot(out) > -0.03, "{}", (b - a).dot(out));
            }
        }
    }

    #[test]
    fn the_push_decides_the_side_and_the_frame_rate_does_not() {
        let push = Vec3::new(3.5, 0., 0.);
        let mut falls = [1. / 30., 1. / 60., 1. / 144.].map(|dt| {
            let mut fall = Fall::new(push, 2.);
            fall.run(1., dt);
            fall
        });
        let head = |fall: &Fall| fall.doll.grains[HEAD].at - fall.root.translation;
        assert!(head(&falls[0]).x > 0.35, "{}", head(&falls[0]));
        let gap = head(&falls[0]).distance(head(&falls[2]));
        assert!(gap < 0.03, "{gap}");
        falls[1].run(1., 1. / 60.);
        // Preso perto de onde a simulação diz que o corpo está.
        let hips = falls[1].doll.grains[HIPS].at - falls[1].root.translation;
        assert!(hips.with_y(0.).length() < LEASH + 0.1, "{hips}");
    }

    /// Joelhos travados para trás e pés dentro do chão, como uma captura os deixa.
    #[test]
    fn a_body_outside_its_limits_is_not_thrown() {
        let skeleton = human::skeleton();
        let body = Body::human(skeleton.clone()).unwrap();
        let mut model = vec![Transform::IDENTITY; skeleton.len()];
        skeleton.to_model(skeleton.rest(), &mut model);
        let kick = Quat::from_rotation_x(0.12);
        for leg in ["Left", "Right"] {
            let joint = |name: &str| skeleton.find(&format!("{leg}{name}")).unwrap();
            let knee = model[joint("Leg")].translation;
            for part in ["Leg", "Foot", "ToeBase"] {
                let place = &mut model[joint(part)];
                place.translation = knee + kick * (place.translation - knee);
                place.rotation = kick * place.rotation;
            }
        }
        let cage = body.cage.unwrap();
        let root = Transform::new(Quat::IDENTITY, Vec3::NEG_Y * 0.05);
        let mut doll = Ragdoll::new(&cage, root, &model, Vec3::ZERO, Vec3::ZERO, 0., 1.);
        let start = doll.grains;
        doll.advance(&cage, Transform::IDENTITY, 0.05, OPEN);
        for grain in [KNEE, KNEE + 1, ANKLE, ANKLE + 1] {
            let moved = doll.grains[grain].at - start[grain].at;
            assert!(moved.length() < 0.13, "{grain}: {moved}");
            assert!(grain < ANKLE || moved.y < 0.03, "{grain}: {moved}");
        }
    }

    /// Quem morre em pé cai ao comprido, a partir dos pés, para onde tombou.
    #[test]
    fn a_body_topples_over_its_feet_instead_of_piling_up() {
        for seed in 0..8 {
            let angle = seed as f32 * 0.8;
            let way = Vec3::new(angle.cos(), 0., angle.sin());
            let mut fall = Fall::new(way * 0.8, seed as f32);
            let middle = |fall: &Fall, part: usize| {
                let [a, b] = [part, part + 1].map(|grain| fall.doll.grains[grain].at);
                a.lerp(b, 0.5).with_y(0.)
            };
            let feet = middle(&fall, ANKLE);
            fall.run(2.5, 1. / 60.);
            let head = fall.doll.grains[HEAD].at.with_y(0.) - middle(&fall, ANKLE);
            assert!(head.length() > 0.75, "{seed}: enrolado, {head}");
            assert!(head.normalize().dot(way) > 0.4, "{seed}: {head} para {way}");
            let slid = middle(&fall, ANKLE).distance(feet);
            assert!(slid < 0.75, "{seed}: os pés andaram {slid}");
        }
    }

    #[test]
    fn a_wall_stops_the_body() {
        // Parede no caminho do empurrão, logo além da mão aberta.
        let edge = 3.6;
        let wall = |from: Vec3, to: Vec3| {
            let t = (edge - from.x) / (to.x - from.x);
            let hit = to.x > from.x && (0. ..=1.).contains(&t);
            hit.then(|| (from.lerp(to, t), Vec3::NEG_X))
        };
        let mut fall = Fall::new(Vec3::new(4., 0., 0.), 3.);
        let mut nearest = 0_f32;
        for _ in 0..180 {
            fall.doll.advance(&fall.cage, fall.root, 1. / 60., &wall);
            for grain in &fall.doll.grains {
                assert!(grain.at.x < edge + 0.06, "{}", grain.at.x);
                nearest = nearest.max(grain.at.x);
            }
        }
        assert!(nearest > edge - 0.08, "não chegou à parede: {nearest}");
    }

    #[test]
    fn the_pose_puts_every_joint_on_its_grain() {
        let mut fall = Fall::new(Vec3::new(-2., 0., 2.5), 5.);
        let mut local = fall.skeleton.rest().to_vec();
        let mut model = local.clone();
        let mut worst = 0f32;
        for moment in 0..20 {
            fall.run(0.1, 1. / 60.);
            fall.doll.pose(
                &fall.cage,
                &fall.skeleton,
                fall.root,
                &mut local,
                &mut model,
            );
            for (i, (joint, offset)) in fall.cage.grains.iter().enumerate() {
                let shown = fall.root.point(model[usize::from(*joint)].point(*offset));
                let gap = shown.distance(fall.doll.grains[i].at);
                worst = worst.max(gap);
                assert!(gap < 0.04, "{moment} {i}: {gap}");
            }
            assert!(local.iter().all(|t| t.is_valid()));
        }
        println!("maior desvio: {worst} m");
    }
}
