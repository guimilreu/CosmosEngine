use crate::{
    Motion, Nudge, Rig, Transform,
    clip::{LEFT_FOOT, RIGHT_FOOT},
    feet::Feet,
    hands::Grips,
    inertia::{self, Inertia},
    pose::{add_masked, blend_masked},
    spring::{Spring, Step},
};
use glam::Vec3;
use std::sync::Arc;

/// A velocidade chega da simulação em degraus de 50 ms.
const PACE_SETTLE: f32 = 0.08;
const GAZE_SETTLE: f32 = 0.12;

/// O que a simulação diz sobre o personagem neste quadro.
#[derive(Clone, Copy, Debug, Default)]
pub struct Input<'a> {
    pub dt: f32,
    /// Lugar e rumo no mundo, com -Z à frente.
    pub root: Transform,
    /// Metros percorridos desde o quadro anterior. Negativo anda de costas.
    pub moved: f32,
    pub speed: f32,
    /// Ponto do mundo que a cabeça procura.
    pub look: Option<Vec3>,
    /// Altura do chão sob cada pé em relação à raiz. `None` deixa os pés com o
    /// movimento: corpo no chão, no ar ou longe demais para alguém notar.
    pub ground: Option<[f32; 2]>,
    /// Lugar e orientação, no mundo, do que cada mão segura.
    pub hands: [Option<Transform>; 2],
    /// O mesmo para os pés: assoalho do carro, peitoril. Ganha do chão.
    pub feet: [Option<Transform>; 2],
    /// Ajustes somados ao movimento gravado. Com chão, o quadril que desce
    /// dobra os joelhos em vez de enterrar os pés.
    pub nudges: &'a [Nudge],
    /// Pose de um corpo solto, no lugar do movimento gravado e de tudo que se
    /// corrige nele. Ao voltar a `None`, o corpo parte dela para a postura.
    pub limp: Option<&'a [Transform]>,
}

/// Um personagem em movimento. Depois de criado, não aloca mais nada.
#[derive(Clone, Debug)]
pub struct Animator {
    rig: Arc<Rig>,
    tracks: Vec<Track>,
    pace: Spring<f32>,
    turn: Spring<Vec3>,
    stretch: Spring<f32>,
    feet: Feet,
    hands: Grips,
    footing: Grips,
    inertia: Inertia,
    /// O último quadro veio de um corpo solto.
    fallen: bool,
    /// Duração do quadro que separa `before` de `shown`.
    step: f32,
    contacts: u8,
    shown: Vec<Transform>,
    before: Vec<Transform>,
    next: Vec<Transform>,
    start: Vec<Transform>,
    layer: Vec<Transform>,
    scratch: Vec<Transform>,
    local: Vec<Transform>,
    model: Vec<Transform>,
}

#[derive(Clone, Copy, Debug, Default)]
struct Track {
    state: Option<u16>,
    /// Último pedido da simulação. Repetir o mesmo não reinicia a postura.
    wanted: Option<u16>,
    pending: Option<Option<u16>>,
    seconds: f32,
    progress: f32,
    /// Fase comum das passadas. Sobrevive à troca de postura: quem anda e
    /// passa a correr continua com o mesmo pé.
    phase: f32,
}

impl Track {
    /// Aplica o pedido ou a continuação automática. Devolve o tempo de
    /// acomodação se a postura mudou.
    fn switch(&mut self, rig: &Rig) -> Option<f32> {
        let state = |index: Option<u16>| index.map(|i| &rig.states()[usize::from(i)]);
        let next = self.pending.take().or_else(|| {
            let current = state(self.state)?;
            let ended = match current.motion {
                Motion::Timed { clip, .. } => {
                    let clip = &rig.clips()[usize::from(clip)];
                    !clip.data().cyclic && self.seconds >= clip.duration()
                }
                Motion::Driven { .. } => self.progress >= 1.,
                Motion::Gait(_) => false,
            };
            (ended && current.then.is_some()).then_some(current.then)
        })?;
        let settle = state(next).or(state(self.state)).map(|s| s.settle);
        self.state = next;
        self.seconds = 0.;
        settle
    }

    fn advance(&mut self, rig: &Rig, moved: f32, pace: f32, stretch: f32, dt: f32) {
        let Some(state) = self.state else { return };
        match &rig.states()[usize::from(state)].motion {
            Motion::Timed { speed, .. } => self.seconds += dt * speed,
            Motion::Driven { .. } => {}
            Motion::Gait(gait) => {
                self.seconds += dt;
                self.phase = gait.advance(self.phase, moved, dt, gait.mix(pace), stretch);
            }
        }
    }

    fn stretch(&self, rig: &Rig, pace: f32) -> f32 {
        match self.state.map(|s| &rig.states()[usize::from(s)].motion) {
            Some(Motion::Gait(gait)) => gait.stretch(pace),
            _ => 1.,
        }
    }

    /// Escreve a pose da postura. Devolve os pés apoiados e se é uma diferença
    /// para somar, e não uma pose.
    fn sample(
        &self,
        rig: &Rig,
        pace: f32,
        out: &mut [Transform],
        scratch: &mut [Transform],
    ) -> Option<(u8, bool)> {
        let state = &rig.states()[usize::from(self.state?)];
        let (clip, seconds) = match &state.motion {
            Motion::Gait(gait) => {
                let down = gait.sample(rig, gait.mix(pace), self.phase, self.seconds, out, scratch);
                return Some((down, false));
            }
            Motion::Timed { clip, .. } => (*clip, self.seconds),
            Motion::Driven { clip } => {
                let duration = rig.clips()[usize::from(*clip)].duration();
                (*clip, self.progress.clamp(0., 1.) * duration)
            }
        };
        let clip = &rig.clips()[usize::from(clip)];
        clip.sample(rig.skeleton(), seconds, out);
        Some((clip.contacts(seconds), clip.data().additive))
    }
}

/// Junta o corpo e as camadas em uma pose. Devolve os pés apoiados.
fn compose(
    rig: &Rig,
    tracks: &[Track],
    pace: f32,
    out: &mut [Transform],
    layer: &mut [Transform],
    scratch: &mut [Transform],
) -> u8 {
    let (body, layers) = tracks.split_first().expect("o corpo é a primeira camada");
    let contacts = match body.sample(rig, pace, out, scratch) {
        Some((contacts, _)) => contacts,
        None => {
            out.copy_from_slice(rig.skeleton().rest());
            LEFT_FOOT | RIGHT_FOOT
        }
    };
    for (track, mask) in layers.iter().zip(rig.masks()) {
        match track.sample(rig, pace, layer, scratch) {
            Some((_, true)) => add_masked(out, layer, mask, 1.),
            Some((_, false)) => blend_masked(out, layer, mask, 1.),
            None => {}
        }
    }
    contacts
}

impl Animator {
    /// Começa já na postura `state`, sem transição.
    pub fn new(rig: Arc<Rig>, state: u16) -> Self {
        let joints = rig.skeleton().len();
        let mut tracks = vec![Track::default(); 1 + rig.masks().len()];
        tracks[0].state = Some(state.min(rig.states().len() as u16 - 1));
        tracks[0].wanted = tracks[0].state;
        let pose = || rig.skeleton().rest().to_vec();
        let mut animator = Self {
            tracks,
            pace: Spring::default(),
            turn: Spring::default(),
            stretch: Spring { at: 1., speed: 0. },
            feet: Feet::default(),
            hands: Grips::default(),
            footing: Grips::default(),
            inertia: Inertia::new(joints),
            fallen: false,
            step: 0.,
            contacts: 0,
            shown: pose(),
            before: pose(),
            next: pose(),
            start: pose(),
            layer: pose(),
            scratch: pose(),
            local: pose(),
            model: pose(),
            rig,
        };
        animator.reset();
        animator
    }

    /// Esquece transições, apoios e olhar: nascimento e teletransporte.
    pub fn reset(&mut self) {
        self.inertia.stop();
        self.release();
        self.fallen = false;
        self.step = 0.;
        let Self {
            rig,
            tracks,
            shown,
            layer,
            scratch,
            ..
        } = self;
        self.contacts = compose(rig, tracks, self.pace.at, shown, layer, scratch);
        self.before.copy_from_slice(&self.shown);
        self.local.copy_from_slice(&self.shown);
        self.rig.skeleton().to_model(&self.local, &mut self.model);
    }

    /// Solta pés, mãos e olhar do que os prendia.
    fn release(&mut self) {
        self.feet = Feet::default();
        self.hands = Grips::default();
        self.footing = Grips::default();
        self.turn = Spring::default();
    }

    /// Pede uma postura. Repetir o pedido a cada quadro não a reinicia, nem
    /// desfaz a continuação automática. `None` desliga a camada.
    pub fn request(&mut self, layer: usize, state: Option<u16>) {
        if self.tracks[layer].wanted != state {
            self.restart(layer, state);
        }
    }

    /// Pede uma postura desde o começo, mesmo que já seja a atual: segundo
    /// golpe em seguida.
    pub fn restart(&mut self, layer: usize, state: Option<u16>) {
        debug_assert!(state.is_none_or(|s| usize::from(s) < self.rig.states().len()));
        let track = &mut self.tracks[layer];
        track.wanted = state;
        track.pending = Some(state);
    }

    /// Andamento, de 0 a 1, da postura conduzida pela simulação.
    pub fn drive(&mut self, layer: usize, progress: f32) {
        self.tracks[layer].progress = progress;
    }

    /// Desloca o relógio e a fase, para uma multidão não respirar em coro.
    pub fn desync(&mut self, seconds: f32) {
        for track in &mut self.tracks {
            track.seconds += seconds;
            track.phase = (track.phase + seconds).rem_euclid(1.);
        }
        self.reset();
    }

    pub fn update(&mut self, input: &Input) {
        let dt = input.dt.max(0.);
        if let Some(pose) = input.limp {
            self.inertia.stop();
            self.release();
            self.fallen = true;
            std::mem::swap(&mut self.before, &mut self.shown);
            self.shown.copy_from_slice(pose);
            self.step = dt;
            self.contacts = 0;
            self.local.copy_from_slice(pose);
            self.rig.skeleton().to_model(&self.local, &mut self.model);
            for twist in &self.rig.body().twists {
                twist.apply(self.rig.skeleton(), &mut self.local, &mut self.model);
            }
            return;
        }
        let Self {
            rig,
            tracks,
            pace,
            turn,
            stretch,
            feet,
            hands,
            footing,
            inertia,
            fallen,
            step,
            contacts,
            shown,
            before,
            next,
            start,
            layer,
            scratch,
            local,
            model,
        } = self;
        let rig = &**rig;
        let skeleton = rig.skeleton();

        pace.follow(input.speed.abs(), Step::new(PACE_SETTLE, dt));
        let mut settle: Option<f32> = None;
        if std::mem::take(fallen)
            && let Some(state) = tracks[0].state
        {
            settle = Some(rig.states()[usize::from(state)].settle);
        }
        for track in tracks.iter_mut() {
            if let Some(time) = track.switch(rig) {
                settle = Some(settle.map_or(time, |other| other.max(time)));
            }
        }
        if settle.is_some() {
            compose(rig, tracks, pace.at, start, layer, scratch);
        }
        stretch.follow(tracks[0].stretch(rig, pace.at), Step::new(PACE_SETTLE, dt));
        for track in tracks.iter_mut() {
            track.advance(rig, input.moved, pace.at, stretch.at, dt);
        }
        *contacts = compose(rig, tracks, pace.at, next, layer, scratch);
        if let Some(settle) = settle {
            inertia.begin(
                inertia::Motion {
                    before,
                    now: shown,
                    seconds: *step,
                },
                inertia::Motion {
                    before: start,
                    now: next,
                    seconds: dt,
                },
                settle,
            );
        }
        inertia.apply(next, dt);
        std::mem::swap(before, shown);
        std::mem::swap(shown, next);
        *step = dt;

        local.copy_from_slice(shown);
        skeleton.to_model(local, model);
        let soles = rig.body().legs.map(|legs| {
            let sole = |leg: crate::Leg| leg.sole(model, stretch.at);
            legs.map(sole)
        });
        if !input.nudges.is_empty() {
            for nudge in input.nudges {
                rig.nudge(nudge, local);
            }
            skeleton.to_model(local, model);
        }
        if let Some(gaze) = &rig.body().gaze {
            let goal = input.look.map_or([0.; 2], |point| {
                let head = gaze.chain.last().map_or(0, |link| usize::from(link.0));
                let toward = input.root.inverse().point(point) - model[head].translation;
                gaze.error(model, toward)
            });
            let goal = Vec3::new(goal[0], goal[1], 0.);
            turn.follow(goal, Step::new(GAZE_SETTLE, dt));
            if turn.at.length_squared() > 1e-8 {
                gaze.turn(skeleton, local, model, [turn.at.x, turn.at.y]);
                skeleton.to_model_from(usize::from(gaze.chain[0].0), local, model);
            }
        }
        match (&rig.body().legs, soles, input.ground) {
            (Some(legs), Some(soles), Some(ground)) => {
                feet.plant(
                    skeleton, legs, soles, input.root, *contacts, ground, dt, local, model,
                );
            }
            _ => *feet = Feet::default(),
        }
        if let Some(legs) = &rig.body().legs {
            let limbs = legs.map(|leg| leg.limb);
            footing.hold(
                skeleton, &limbs, input.root, input.feet, false, [None; 2], dt, local, model,
            );
        }
        if let Some(arms) = &rig.body().arms {
            hands.hold(
                skeleton,
                arms,
                input.root,
                input.hands,
                true,
                rig.body().palms,
                dt,
                local,
                model,
            );
        }
        for twist in &rig.body().twists {
            twist.apply(skeleton, local, model);
        }
    }

    pub fn rig(&self) -> &Rig {
        &self.rig
    }
    /// Pose final em relação ao pai de cada junta, e no espaço do modelo.
    pub fn local(&self) -> &[Transform] {
        &self.local
    }
    pub fn model(&self) -> &[Transform] {
        &self.model
    }
    /// Pés que o movimento dá como apoiados: passo, poeira, som.
    pub fn contacts(&self) -> u8 {
        self.contacts
    }
    pub fn state(&self, layer: usize) -> Option<u16> {
        self.tracks[layer].state
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Body, Clip, Gait, Gaze, State, human};
    use glam::Quat;

    const WALKING: u16 = 0;
    const HIT: u16 = 1;
    const FALL: u16 = 2;
    const REACH: u16 = 3;
    const FLINCH: u16 = 4;

    /// Vai de repouso até `amount` radianos em X na junta, e fica.
    fn bend(rig_skeleton: &crate::Skeleton, joint: &str, amount: f32) -> Vec<Transform> {
        let joint = rig_skeleton.find(joint).unwrap();
        (0..=15)
            .flat_map(|frame| {
                let mut pose = rig_skeleton.rest().to_vec();
                pose[joint].rotation *= Quat::from_rotation_x(amount * frame as f32 / 15.);
                pose
            })
            .collect()
    }

    fn rig() -> Arc<Rig> {
        let skeleton = human::skeleton();
        let once = |joint, amount| {
            let poses = bend(&skeleton, joint, amount);
            Clip::compress(&skeleton, 30., false, &poses, vec![0.; 16], vec![3; 16]).unwrap()
        };
        let flinch = bend(&skeleton, "Spine", 0.4);
        let clips = vec![
            human::idle(&skeleton),
            human::walk(&skeleton, 1.4, 0.5),
            human::walk(&skeleton, 3.5, 0.45),
            once("Spine", 0.6),
            once("Hips", 1.2),
            once("LeftArm", -0.9),
            Clip::compress_additive(&skeleton, 30., false, &flinch, skeleton.rest()).unwrap(),
        ];
        let state = |motion, then| State {
            motion,
            settle: 0.08,
            then,
        };
        let timed = |clip| Motion::Timed { clip, speed: 1. };
        let states = vec![
            state(Motion::Gait(Gait::new(&clips, 0, &[1, 2]).unwrap()), None),
            state(timed(3), Some(WALKING)),
            state(Motion::Driven { clip: 4 }, None),
            state(timed(5), None),
            state(timed(6), None),
        ];
        let mask = skeleton.mask(&[("LeftShoulder", 1.)]).unwrap();
        let whole = vec![1.; skeleton.len()];
        let joint = |name| skeleton.find(name).unwrap() as u16;
        let chain = vec![
            (joint("Spine1"), 0.2),
            (joint("Neck"), 0.3),
            (joint("Head"), 0.5),
        ];
        let body = Body {
            legs: Some(human::legs(&skeleton)),
            arms: Some(human::arms(&skeleton)),
            palms: [None; 2],
            gaze: Gaze::new(&skeleton, chain),
            twists: Vec::new(),
            cage: None,
            skeleton,
        };
        Arc::new(Rig::new(body, clips, states, vec![mask, whole]).unwrap())
    }

    const DT: f32 = 1. / 60.;

    /// Velocidade em cada instante: parte, anda, corre, freia e para.
    fn speed(seconds: f32) -> f32 {
        match seconds {
            ..0.5 => 0.,
            ..2. => 1.4 * ((seconds - 0.5) / 0.5).min(1.),
            ..4. => 1.4 + 2.1 * ((seconds - 2.) / 0.8).min(1.),
            ..6. => 3.5 - 3. * ((seconds - 4.) / 1.).min(1.),
            // Mais depressa que a corrida gravada.
            7.0..9. => 4.4 * ((seconds - 7.) / 1.).min(1.),
            _ => 0.,
        }
    }

    /// Anda conforme `speed` e chama `check` com a posição da ponta dos pés no
    /// mundo e os apoios a cada quadro.
    fn journey(ground: Option<[f32; 2]>, mut check: impl FnMut(f32, [Vec3; 2], u8)) {
        let rig = rig();
        let toes = rig.body().legs.unwrap().map(|leg| usize::from(leg.toe));
        let mut animator = Animator::new(rig, WALKING);
        let mut root = Transform::IDENTITY;
        for frame in 0..540 {
            let seconds = frame as f32 * DT;
            let speed = speed(seconds);
            root.translation.z -= speed * DT;
            animator.update(&Input {
                dt: DT,
                root,
                moved: speed * DT,
                speed,
                look: None,
                ground,
                ..Default::default()
            });
            let feet = toes.map(|toe| root.point(animator.model()[toe].translation));
            check(seconds, feet, animator.contacts());
        }
    }

    /// Maior deslize de um pé durante um apoio, por trecho da caminhada.
    fn worst_slide(ground: Option<[f32; 2]>, from: f32, to: f32) -> f32 {
        let mut held: [Option<Vec3>; 2] = [None; 2];
        let mut worst = 0_f32;
        journey(ground, |seconds, feet, contacts| {
            for i in 0..2 {
                let down = contacts & (1 << i) != 0 && seconds > from && seconds < to;
                held[i] = down.then(|| held[i].unwrap_or(feet[i]));
                if let Some(spot) = held[i] {
                    let slide = feet[i] - spot;
                    worst = worst.max(slide.x.hypot(slide.z));
                }
            }
        });
        worst
    }

    #[test]
    fn steady_steps_do_not_slide_even_without_foot_locking() {
        // Velocidades capturadas, 1,4 e 3,5 m/s: só a fase por distância.
        let walk = worst_slide(None, 1.4, 2.);
        let run = worst_slide(None, 3.2, 4.);
        assert!(walk < 0.012 && run < 0.02, "{walk} {run}");
    }

    #[test]
    fn a_run_beyond_the_capture_opens_the_legs_instead_of_sliding() {
        let slide = worst_slide(Some([0.; 2]), 8.3, 8.95);
        assert!(slide < 0.02, "{slide}");
    }

    #[test]
    fn locked_feet_hold_through_changes_of_pace() {
        let free = worst_slide(None, 0.5, 6.);
        let locked = worst_slide(Some([0.; 2]), 0.5, 6.);
        assert!(locked < 0.01, "{locked} (solto: {free})");
        assert!(free > 3. * locked, "{locked} (solto: {free})");
    }

    #[test]
    fn nothing_jumps_from_one_frame_to_the_next() {
        let mut last: Option<[Vec3; 2]> = None;
        let mut fastest = 0_f32;
        journey(Some([0.; 2]), |_, feet, _| {
            if let Some(last) = last {
                for i in 0..2 {
                    fastest = fastest.max(feet[i].distance(last[i]) / DT);
                }
            }
            last = Some(feet);
        });
        // O pé em balanço corre a cerca de três vezes a velocidade do corpo.
        assert!(fastest < 3.5 * 4.4, "{fastest}");
    }

    fn stand(animator: &mut Animator, frames: usize) {
        for _ in 0..frames {
            animator.update(&Input {
                dt: DT,
                ..Default::default()
            });
        }
    }

    fn angle(animator: &Animator, joint: &str) -> f32 {
        let skeleton = animator.rig().skeleton();
        let joint = skeleton.find(joint).unwrap();
        animator.local()[joint]
            .rotation
            .angle_between(skeleton.rest()[joint].rotation)
    }

    #[test]
    fn a_finished_clip_returns_to_the_previous_posture() {
        let mut animator = Animator::new(rig(), WALKING);
        animator.request(0, Some(HIT));
        stand(&mut animator, 12);
        assert_eq!(animator.state(0), Some(HIT));
        assert!(angle(&animator, "Spine") > 0.1);
        for _ in 0..60 {
            // A simulação repete o mesmo pedido enquanto o golpe vale.
            animator.request(0, Some(HIT));
            stand(&mut animator, 1);
        }
        assert_eq!(animator.state(0), Some(WALKING));
        assert!(angle(&animator, "Spine") < 0.02);
        animator.restart(0, Some(HIT));
        stand(&mut animator, 1);
        assert_eq!(animator.state(0), Some(HIT));
    }

    #[test]
    fn a_driven_posture_follows_the_simulation_and_not_the_clock() {
        let mut animator = Animator::new(rig(), WALKING);
        animator.request(0, Some(FALL));
        animator.drive(0, 0.5);
        stand(&mut animator, 90);
        assert!((angle(&animator, "Hips") - 0.6).abs() < 0.01);
        animator.drive(0, 1.);
        stand(&mut animator, 1);
        assert!((angle(&animator, "Hips") - 1.2).abs() < 0.01);
    }

    #[test]
    fn layers_cover_only_their_joints_and_additive_adds_up() {
        let mut animator = Animator::new(rig(), WALKING);
        animator.request(1, Some(REACH));
        stand(&mut animator, 60);
        assert!((angle(&animator, "LeftArm") - 0.9).abs() < 0.01);
        assert!(angle(&animator, "RightArm") < 0.01);
        animator.request(0, Some(HIT));
        animator.request(2, Some(FLINCH));
        // No fim do golpe a coluna soma os 0,6 dele aos 0,4 do sobressalto.
        let mut most = 0_f32;
        for _ in 0..45 {
            stand(&mut animator, 1);
            most = most.max(angle(&animator, "Spine"));
        }
        assert!(most > 0.85 && most < 1.1, "{most}");
        animator.request(1, None);
        stand(&mut animator, 60);
        assert!(angle(&animator, "LeftArm") < 0.01);
    }

    #[test]
    fn a_change_of_posture_never_snaps() {
        let mut animator = Animator::new(rig(), WALKING);
        stand(&mut animator, 30);
        animator.drive(0, 1.);
        let mut last = angle(&animator, "Hips");
        animator.request(0, Some(FALL));
        for frame in 0..60 {
            stand(&mut animator, 1);
            let now = angle(&animator, "Hips");
            assert!((now - last).abs() < 0.2, "{frame}: {last} -> {now}");
            last = now;
        }
        assert!((last - 1.2).abs() < 0.01);
    }

    #[test]
    fn the_head_finds_a_point_in_the_world() {
        let mut animator = Animator::new(rig(), WALKING);
        let root = Transform::new(Quat::from_rotation_y(2.), Vec3::new(5., 0., 3.));
        // Um metro e meio à frente e um metro à esquerda do personagem.
        let point = root.point(Vec3::new(-1., 1.2, -1.5));
        for _ in 0..120 {
            animator.update(&Input {
                dt: DT,
                root,
                look: Some(point),
                ground: Some([0.; 2]),
                ..Default::default()
            });
        }
        let gaze = animator.rig().body().gaze.as_ref().unwrap();
        let head = animator.model()[usize::from(gaze.chain.last().unwrap().0)];
        let face = root.rotation * head.rotation * gaze.forward;
        let toward = (point - root.point(head.translation)).normalize();
        assert!(face.dot(toward) > 0.9995, "{face} {toward}");
    }

    #[test]
    fn hips_that_come_down_bend_the_knees_and_leave_the_feet() {
        let mut animator = Animator::new(rig(), WALKING);
        let hips = animator.rig().skeleton().find("Hips").unwrap();
        let toe = usize::from(animator.rig().body().legs.unwrap()[0].toe);
        let place = |animator: &Animator, joint: usize| animator.model()[joint].translation;
        let (high, foot) = (place(&animator, hips), place(&animator, toe));
        let crouch = [Nudge {
            joint: hips as u16,
            turn: Quat::from_rotation_x(-0.4),
            shift: Vec3::new(0., -0.3, 0.1),
        }];
        for _ in 0..60 {
            animator.update(&Input {
                dt: DT,
                ground: Some([0.; 2]),
                nudges: &crouch,
                ..Default::default()
            });
        }
        assert!((high.y - place(&animator, hips).y - 0.3).abs() < 1e-3);
        assert!(place(&animator, toe).distance(foot) < 2e-3);
        // De frente para -Z, girar para baixo leva a cabeça à frente.
        let head = animator.rig().skeleton().find("Head").unwrap();
        assert!(place(&animator, head).z < place(&animator, hips).z - 0.15);
    }

    #[test]
    fn a_body_that_gets_up_leaves_from_where_it_lay() {
        let mut animator = Animator::new(rig(), WALKING);
        let mut lying = animator.rig().skeleton().rest().to_vec();
        lying[0] = Transform::new(Quat::from_rotation_x(1.5), Vec3::new(0., 0.12, 0.));
        for _ in 0..3 {
            animator.update(&Input {
                dt: DT,
                limp: Some(&lying),
                ..Default::default()
            });
        }
        assert_eq!(animator.local()[0], lying[0]);
        let mut last = animator.local()[0].translation.y;
        for frame in 0..90 {
            stand(&mut animator, 1);
            let now = animator.local()[0].translation.y;
            assert!((now - last).abs() < 0.12, "{frame}: {last} -> {now}");
            last = now;
        }
        assert!((last - animator.rig().skeleton().rest()[0].translation.y).abs() < 1e-2);
    }

    #[test]
    fn the_same_inputs_give_the_same_bits() {
        let run = || {
            let mut poses = Vec::new();
            journey(Some([0.; 2]), |_, feet, _| poses.push(feet));
            poses
        };
        assert_eq!(run(), run());
    }
}
