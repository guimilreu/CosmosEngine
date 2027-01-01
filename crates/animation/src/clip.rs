use crate::{Skeleton, Transform, transform::nlerp};
use glam::{Quat, Vec3};
use std::{f32::consts::FRAC_1_SQRT_2, fmt};

/// Bits de `ClipData::contacts`: pé apoiado no chão naquela amostra.
pub const LEFT_FOOT: u8 = 1;
pub const RIGHT_FOOT: u8 = 2;

/// Rotação que não varia mais que isto, em radianos, vira um valor só. A 1,8 m
/// da junta o desvio é de 0,4 mm.
const STILL_ANGLE: f32 = 2e-4;
/// Osso que não se desloca mais que isto, em metros, fica com o próprio repouso.
const STILL_OFFSET: f32 = 1e-4;

/// Conteúdo de um clipe, tal como vai para o arquivo. As linhas de `rotations`
/// e `offsets` são por amostra: ler um instante toca memória contígua.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ClipData {
    /// `Skeleton::signature` da hierarquia para a qual foi gravado.
    pub skeleton: u64,
    pub joints: u16,
    /// Amostras por segundo.
    pub rate: f32,
    pub frames: u32,
    /// Ciclo: a última amostra repete a primeira.
    pub cyclic: bool,
    /// Guarda a diferença para uma pose de referência, e não a pose.
    pub additive: bool,
    /// Todas as rotações são o giro da junta a partir do repouso: dois corpos
    /// com os mesmos ossos nunca têm a mesma mandíbula, e cada um fica com a sua.
    pub still_joints: Vec<u16>,
    pub still_rotations: Vec<[u16; 3]>,
    pub turning_joints: Vec<u16>,
    pub rotations: Vec<[u16; 3]>,
    pub moving: Vec<Moving>,
    pub offsets: Vec<[u16; 3]>,
    /// Metros percorridos pelo corpo até cada amostra. A pose em si fica no
    /// lugar, porque quem move o personagem é a simulação.
    pub travel: Vec<f32>,
    pub contacts: Vec<u8>,
}

/// Junta que se desloca em relação ao pai. O desvio é medido em comprimentos
/// do próprio osso, para o mesmo clipe servir a corpos de alturas diferentes.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Moving {
    pub joint: u16,
    pub low: [f32; 3],
    pub range: [f32; 3],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ClipError {
    NoFrames,
    InvalidRate,
    /// Uma das listas não tem o tamanho que as outras exigem.
    Uneven(&'static str),
    JointOutOfRange(u16),
    /// Valor não finito ou fora de ordem.
    InvalidValue(&'static str),
    WrongSkeleton,
}

impl fmt::Display for ClipError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NoFrames => write!(f, "clipe sem amostras"),
            Self::InvalidRate => write!(f, "clipe com cadência inválida"),
            Self::Uneven(what) => write!(f, "clipe com quantidade errada de {what}"),
            Self::JointOutOfRange(j) => write!(f, "clipe move a junta {j}, que não existe"),
            Self::InvalidValue(what) => write!(f, "clipe com {what} inválido"),
            Self::WrongSkeleton => write!(f, "clipe gravado para outro esqueleto"),
        }
    }
}
impl std::error::Error for ClipError {}

/// Clipe validado: amostrar nunca sai dos limites nem produz valor não finito.
#[derive(Clone, Debug, PartialEq)]
pub struct Clip {
    data: ClipData,
    still: Vec<(u16, Quat)>,
}

impl Clip {
    pub fn new(data: ClipData) -> Result<Self, ClipError> {
        let frames = data.frames as usize;
        if frames == 0 {
            return Err(ClipError::NoFrames);
        }
        if !(data.rate.is_finite() && data.rate > 0.) {
            return Err(ClipError::InvalidRate);
        }
        let sizes = [
            (
                "rotações fixas",
                data.still_rotations.len(),
                Some(data.still_joints.len()),
            ),
            (
                "rotações",
                data.rotations.len(),
                data.turning_joints.len().checked_mul(frames),
            ),
            (
                "deslocamentos",
                data.offsets.len(),
                data.moving.len().checked_mul(frames),
            ),
            ("distâncias", data.travel.len(), Some(frames)),
            ("apoios", data.contacts.len(), Some(frames)),
        ];
        for (what, found, expected) in sizes {
            if Some(found) != expected {
                return Err(ClipError::Uneven(what));
            }
        }
        let used = data.still_joints.iter().chain(&data.turning_joints);
        if let Some(&joint) = used
            .copied()
            .chain(data.moving.iter().map(|m| m.joint))
            .collect::<Vec<_>>()
            .iter()
            .find(|&&joint| joint >= data.joints)
        {
            return Err(ClipError::JointOutOfRange(joint));
        }
        let sane = |v: &f32| v.is_finite() && v.abs() < 1e4;
        if !data
            .moving
            .iter()
            .all(|m| m.low.iter().chain(&m.range).all(sane))
        {
            return Err(ClipError::InvalidValue("deslocamento"));
        }
        if !data.travel.iter().all(sane) || data.travel.windows(2).any(|w| w[1] < w[0]) {
            return Err(ClipError::InvalidValue("percurso"));
        }
        let still = data
            .still_joints
            .iter()
            .zip(&data.still_rotations)
            .map(|(&joint, &q)| (joint, unpack(q).normalize()))
            .collect();
        Ok(Self { data, still })
    }

    /// Comprime poses locais inteiras, uma por amostra e em sequência.
    pub fn compress(
        skeleton: &Skeleton,
        rate: f32,
        cyclic: bool,
        poses: &[Transform],
        travel: Vec<f32>,
        contacts: Vec<u8>,
    ) -> Result<Self, ClipError> {
        let mut data = Self::pack(skeleton, rate, cyclic, skeleton.rest(), poses)?;
        (data.travel, data.contacts) = (travel, contacts);
        Self::new(data)
    }

    /// Guarda só o que `poses` tem de diferente de `reference`, para somar
    /// sobre outro movimento: respirar, mancar, levar um tiro.
    pub fn compress_additive(
        skeleton: &Skeleton,
        rate: f32,
        cyclic: bool,
        poses: &[Transform],
        reference: &[Transform],
    ) -> Result<Self, ClipError> {
        let mut data = Self::pack(skeleton, rate, cyclic, reference, poses)?;
        data.additive = true;
        Self::new(data)
    }

    fn pack(
        skeleton: &Skeleton,
        rate: f32,
        cyclic: bool,
        reference: &[Transform],
        poses: &[Transform],
    ) -> Result<ClipData, ClipError> {
        let joints = skeleton.len();
        if !poses.len().is_multiple_of(joints) || reference.len() != joints {
            return Err(ClipError::Uneven("poses"));
        }
        if !poses.iter().all(|t| t.is_valid()) {
            return Err(ClipError::InvalidValue("transformação"));
        }
        let frames = poses.len() / joints;
        let mut data = ClipData {
            skeleton: skeleton.signature(),
            joints: joints as u16,
            rate,
            frames: frames as u32,
            cyclic,
            travel: vec![0.; frames],
            contacts: vec![0; frames],
            ..Default::default()
        };
        let mut turning = Vec::new();
        let mut moving = Vec::new();
        for joint in 0..joints {
            let keys = poses[joint..].iter().step_by(joints);
            let base = reference[joint];
            let turns: Vec<Quat> = keys
                .clone()
                .map(|key| base.rotation.conjugate() * key.rotation)
                .collect();
            let first = turns.first().copied().unwrap_or(Quat::IDENTITY);
            if turns.iter().any(|&q| apart(q, first) > STILL_ANGLE) {
                data.turning_joints.push(joint as u16);
                turning.push(turns);
            } else if apart(first, Quat::IDENTITY) > STILL_ANGLE {
                data.still_joints.push(joint as u16);
                data.still_rotations.push(pack(first));
            }

            let unit = unit(skeleton.rest()[joint].translation);
            let shifts: Vec<Vec3> = keys
                .map(|key| (key.translation - base.translation) / unit)
                .collect();
            if shifts.iter().any(|v| v.length() * unit > STILL_OFFSET) {
                let low = shifts.iter().copied().fold(Vec3::MAX, Vec3::min);
                let range = shifts.iter().copied().fold(Vec3::MIN, Vec3::max) - low;
                data.moving.push(Moving {
                    joint: joint as u16,
                    low: low.into(),
                    range: range.into(),
                });
                moving.push((low, range, shifts));
            }
        }
        for frame in 0..frames {
            data.rotations
                .extend(turning.iter().map(|keys| pack(keys[frame])));
            data.offsets.extend(moving.iter().map(|(low, range, keys)| {
                let part = (keys[frame] - *low) / range.max(Vec3::splat(f32::MIN_POSITIVE));
                (part * 65535.).round().to_array().map(|v| v as u16)
            }));
        }
        Ok(data)
    }

    pub fn data(&self) -> &ClipData {
        &self.data
    }
    pub fn fits(&self, skeleton: &Skeleton) -> bool {
        self.data.skeleton == skeleton.signature()
            && usize::from(self.data.joints) == skeleton.len()
    }
    pub fn duration(&self) -> f32 {
        (self.data.frames - 1) as f32 / self.data.rate
    }
    /// Metros percorridos do começo ao fim.
    pub fn stride(&self) -> f32 {
        *self.data.travel.last().unwrap_or(&0.)
    }

    /// As duas amostras em volta do instante e a fração entre elas.
    fn keys(&self, seconds: f32) -> (usize, usize, f32) {
        let last = self.data.frames as usize - 1;
        let at = seconds * self.data.rate;
        let at = if !at.is_finite() || last == 0 {
            0.
        } else if self.data.cyclic {
            at.rem_euclid(last as f32)
        } else {
            at.clamp(0., last as f32)
        };
        let from = (at as usize).min(last.saturating_sub(1));
        (from, (from + 1).min(last), at - from as f32)
    }

    /// Escreve a pose local do instante. Um clipe aditivo escreve a diferença.
    pub fn sample(&self, skeleton: &Skeleton, seconds: f32, out: &mut [Transform]) {
        let data = &self.data;
        assert!(out.len() == skeleton.len() && out.len() == usize::from(data.joints));
        if data.additive {
            out.fill(Transform::IDENTITY);
        } else {
            out.copy_from_slice(skeleton.rest());
        }
        for &(joint, rotation) in &self.still {
            out[usize::from(joint)].rotation *= rotation;
        }
        let (from, to, t) = self.keys(seconds);
        let row = data.turning_joints.len();
        let rows = data.rotations[from * row..][..row]
            .iter()
            .zip(&data.rotations[to * row..][..row]);
        for (&joint, (&a, &b)) in data.turning_joints.iter().zip(rows) {
            out[usize::from(joint)].rotation *= nlerp(unpack(a), unpack(b), t);
        }
        let row = data.moving.len();
        let rows = data.offsets[from * row..][..row]
            .iter()
            .zip(&data.offsets[to * row..][..row]);
        for (track, (&a, &b)) in data.moving.iter().zip(rows) {
            let joint = usize::from(track.joint);
            let level = |v: [u16; 3]| Vec3::from(v.map(f32::from)) * (1. / 65535.);
            let part = level(a).lerp(level(b), t);
            let shift = Vec3::from(track.low) + Vec3::from(track.range) * part;
            out[joint].translation += shift * unit(skeleton.rest()[joint].translation);
        }
    }

    pub fn contacts(&self, seconds: f32) -> u8 {
        let (from, to, t) = self.keys(seconds);
        self.data.contacts[if t < 0.5 { from } else { to }]
    }

    pub fn travel(&self, seconds: f32) -> f32 {
        let (from, to, t) = self.keys(seconds);
        let (a, b) = (self.data.travel[from], self.data.travel[to]);
        a + (b - a) * t
    }

    /// Instante em que o corpo percorreu `metres` desde o começo. Serve para
    /// partidas e paradas, em que a velocidade muda ao longo do clipe.
    pub fn time_at(&self, metres: f32) -> f32 {
        let travel = &self.data.travel;
        let next = travel.partition_point(|&m| m <= metres);
        if next == 0 {
            return 0.;
        }
        if next == travel.len() {
            return self.duration();
        }
        let (a, b) = (travel[next - 1], travel[next]);
        (next as f32 - 1. + (metres - a) / (b - a)) / self.data.rate
    }

    /// Fase, de 0 a 1, em que cada pé começa o apoio mais longo do ciclo.
    pub fn strikes(&self) -> Option<[f32; 2]> {
        let cycle = self.data.frames as usize - 1;
        if !self.data.cyclic || cycle < 2 {
            return None;
        }
        let strike = |foot: u8| {
            let down = |i: usize| self.data.contacts[i % cycle] & foot != 0;
            (0..cycle)
                .filter(|&i| down(i) && !down(i + cycle - 1))
                .max_by_key(|&i| (0..cycle).take_while(|k| down(i + k)).count())
                .map(|i| i as f32 / cycle as f32)
        };
        Some([strike(LEFT_FOOT)?, strike(RIGHT_FOOT)?])
    }
}

/// Junta na origem do pai não tem comprimento próprio: conta em metros.
fn unit(rest: Vec3) -> f32 {
    let length = rest.length();
    if length < 1e-3 { 1. } else { length }
}

/// Ângulo pequeno entre duas rotações. Pela parte vetorial, porque o
/// arco-cosseno perto de 1 não enxerga diferenças menores que 5e-4 rad.
fn apart(a: Quat, b: Quat) -> f32 {
    2. * (a * b.conjugate()).xyz().length()
}

const LEVELS: f32 = 16383.;

/// Quatérnio em 47 bits: índice da maior componente e as outras três, que
/// nunca passam de 1/√2. O maior erro é de cerca de 0,006 grau.
fn pack(q: Quat) -> [u16; 3] {
    let q = q.to_array();
    let mut largest = 0;
    for i in 1..4 {
        if q[i].abs() > q[largest].abs() {
            largest = i;
        }
    }
    let sign = if q[largest] < 0. { -1. } else { 1. };
    let mut bits = largest as u64;
    for (i, c) in q.into_iter().enumerate() {
        if i != largest {
            let level = (c * sign / FRAC_1_SQRT_2 * LEVELS).round() + LEVELS;
            bits = bits << 15 | level.clamp(0., 2. * LEVELS) as u64;
        }
    }
    [bits as u16, (bits >> 16) as u16, (bits >> 32) as u16]
}

/// Qualquer sequência de bits produz um quatérnio finito e não nulo.
fn unpack(packed: [u16; 3]) -> Quat {
    let bits = u64::from(packed[0]) | u64::from(packed[1]) << 16 | u64::from(packed[2]) << 32;
    let level = |shift: u32| ((bits >> shift & 0x7fff) as f32 - LEVELS) * (FRAC_1_SQRT_2 / LEVELS);
    let (a, b, c) = (level(30), level(15), level(0));
    let d = (1. - a * a - b * b - c * c).max(0.).sqrt();
    match bits >> 45 & 3 {
        0 => Quat::from_xyzw(d, a, b, c),
        1 => Quat::from_xyzw(a, d, b, c),
        2 => Quat::from_xyzw(a, b, d, c),
        _ => Quat::from_xyzw(a, b, c, d),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::skeleton::NO_PARENT;
    use glam::EulerRot;

    fn chain() -> Skeleton {
        let bone = |y, turn| Transform::new(Quat::from_rotation_z(turn), Vec3::Y * y);
        Skeleton::new(
            ["quadril", "coxa", "canela"].map(String::from).to_vec(),
            vec![NO_PARENT, 0, 1],
            vec![bone(0.9, 0.), bone(-0.1, 0.3), bone(-0.4, -0.2)],
        )
        .unwrap()
    }

    /// Dois segundos a 30 amostras: quadril sobe, coxa balança, canela dobrada.
    fn swing() -> (Skeleton, Vec<Transform>, Clip) {
        let skeleton = chain();
        let mut poses = Vec::new();
        for frame in 0..=60 {
            let turn = std::f32::consts::TAU * frame as f32 / 60.;
            let mut pose = skeleton.rest().to_vec();
            pose[0].translation += Vec3::new(0.02 * turn.cos(), 0.05 * turn.sin(), 0.);
            pose[1].rotation = Quat::from_rotation_x(0.8 * turn.sin());
            pose[2].rotation = Quat::from_rotation_x(-0.5);
            poses.extend(pose);
        }
        let travel = (0..=60).map(|i| i as f32 * 0.05).collect();
        let contacts = (0..=60)
            .map(|i| match i % 60 {
                5..30 => LEFT_FOOT,
                35..59 => RIGHT_FOOT,
                _ => 0,
            })
            .collect();
        let clip = Clip::compress(&skeleton, 30., true, &poses, travel, contacts).unwrap();
        (skeleton, poses, clip)
    }

    #[test]
    fn packed_rotations_stay_within_a_hundredth_of_a_degree() {
        let mut worst = 0_f32;
        for i in 0..4000 {
            let i = i as f32;
            let q = Quat::from_euler(EulerRot::YXZ, i * 0.731, i * 1.337, i * 2.113);
            worst = worst.max(apart(unpack(pack(q)).normalize(), q));
        }
        assert!(worst < 0.01_f32.to_radians(), "{worst}");
        for q in [Quat::IDENTITY, Quat::from_xyzw(0., 0., -1., 0.)] {
            assert!(unpack(pack(q)).dot(q).abs() > 0.999_999_9);
        }
        for bits in [[0; 3], [u16::MAX; 3], [0x7fff, 0, 0xffff]] {
            let q = unpack(bits);
            assert!(q.is_finite() && q.length() > 0.5, "{q}");
        }
    }

    #[test]
    fn sampling_returns_what_was_compressed() {
        let (skeleton, poses, clip) = swing();
        assert_eq!(clip.data().turning_joints, [1]);
        // O quadril não gira: fica com o repouso de quem tocar o clipe.
        assert_eq!(clip.data().still_joints, [2]);
        assert_eq!(clip.data().moving.len(), 1);
        let mut out = vec![Transform::IDENTITY; 3];
        for frame in 0..60 {
            clip.sample(&skeleton, frame as f32 / 30., &mut out);
            for (a, b) in out.iter().zip(&poses[frame * 3..]) {
                assert!(a.rotation.angle_between(b.rotation) < 1e-3, "{frame}");
                assert!(a.translation.distance(b.translation) < 1e-5, "{frame}");
            }
        }
        // Entre amostras, a curva real e a reconstruída diferem em centésimos.
        clip.sample(&skeleton, 0.25, &mut out);
        let exact = 0.8 * (std::f32::consts::TAU * 0.125).sin();
        assert!(out[1].rotation.angle_between(Quat::from_rotation_x(exact)) < 2e-3);
    }

    #[test]
    fn cycles_wrap_and_single_plays_stop_at_the_ends() {
        let (skeleton, poses, clip) = swing();
        let mut a = vec![Transform::IDENTITY; 3];
        let mut b = a.clone();
        for seconds in [0., 0.71, 1.99] {
            clip.sample(&skeleton, seconds, &mut a);
            for shift in [-2., 2., 20.] {
                clip.sample(&skeleton, seconds + shift, &mut b);
                for (a, b) in a.iter().zip(&b) {
                    assert!(a.rotation.angle_between(b.rotation) < 2e-3);
                }
            }
        }
        let once = Clip::compress(
            &skeleton,
            30.,
            false,
            &poses[..90],
            vec![0.; 30],
            vec![0; 30],
        )
        .unwrap();
        once.sample(&skeleton, 29. / 30., &mut a);
        for seconds in [50., f32::INFINITY] {
            once.sample(&skeleton, seconds, &mut b);
            if seconds.is_finite() {
                assert_eq!(a, b);
            }
            assert!(b.iter().all(|t| t.is_valid()));
        }
    }

    #[test]
    fn the_same_clip_scales_with_the_body() {
        let (skeleton, _, clip) = swing();
        let mut rest = skeleton.rest().to_vec();
        rest[0].translation *= 1.2;
        let taller =
            Skeleton::new(skeleton.names().to_vec(), skeleton.parents().to_vec(), rest).unwrap();
        assert!(clip.fits(&taller));
        let (mut a, mut b) = (vec![Transform::IDENTITY; 3], vec![Transform::IDENTITY; 3]);
        clip.sample(&skeleton, 0.5, &mut a);
        clip.sample(&taller, 0.5, &mut b);
        assert!((a[0].translation * 1.2).distance(b[0].translation) < 1e-5);
    }

    #[test]
    fn a_borrowed_clip_keeps_the_rest_of_each_body() {
        let (skeleton, _, clip) = swing();
        let own = [0.2, -0.4, 0.7].map(Quat::from_rotation_y);
        let mut rest = skeleton.rest().to_vec();
        for (joint, own) in rest.iter_mut().zip(own) {
            joint.rotation = own * joint.rotation;
        }
        let other =
            Skeleton::new(skeleton.names().to_vec(), skeleton.parents().to_vec(), rest).unwrap();
        let (mut a, mut b) = (vec![Transform::IDENTITY; 3], vec![Transform::IDENTITY; 3]);
        clip.sample(&skeleton, 0.4, &mut a);
        clip.sample(&other, 0.4, &mut b);
        assert_eq!(b[0].rotation, other.rest()[0].rotation);
        for ((a, b), own) in a.iter().zip(&b).zip(own) {
            assert!(apart(own * a.rotation, b.rotation) < 1e-5);
        }
    }

    #[test]
    fn additive_clip_returns_only_the_difference() {
        let (skeleton, poses, _) = swing();
        let clip = Clip::compress_additive(&skeleton, 30., true, &poses, &poses[..3]).unwrap();
        let mut out = vec![Transform::IDENTITY; 3];
        clip.sample(&skeleton, 0., &mut out);
        for t in &out {
            assert!(t.rotation.angle_between(Quat::IDENTITY) < 1e-3);
            assert!(t.translation.length() < 1e-5);
        }
        clip.sample(&skeleton, 0.5, &mut out);
        assert!((out[1].rotation.to_axis_angle().1 - 0.8).abs() < 1e-3);
        assert!(out[0].translation.distance(Vec3::new(-0.02, 0.05, 0.)) < 1e-4);
        // A canela dobrada está nas duas poses: a diferença dela é nenhuma.
        assert!(clip.data().still_joints.is_empty());
    }

    #[test]
    fn distance_and_time_are_inverse() {
        let (_, _, clip) = swing();
        assert!((clip.stride() - 3.).abs() < 1e-6);
        for metres in [0., 0.02, 1.234, 2.99] {
            let back = clip.travel(clip.time_at(metres));
            assert!((back - metres).abs() < 1e-4, "{metres} {back}");
        }
        assert_eq!(clip.time_at(-1.), 0.);
        assert_eq!(clip.time_at(9.), clip.duration());
        let strikes = clip.strikes().unwrap();
        assert!((strikes[0] - 5. / 60.).abs() < 1e-6);
        assert!((strikes[1] - 35. / 60.).abs() < 1e-6);
    }

    #[test]
    fn inconsistent_data_is_refused() {
        let (_, _, clip) = swing();
        let broken = |change: fn(&mut ClipData)| {
            let mut data = clip.data().clone();
            change(&mut data);
            Clip::new(data).unwrap_err()
        };
        assert_eq!(broken(|d| d.frames = 0), ClipError::NoFrames);
        assert_eq!(broken(|d| d.rate = f32::NAN), ClipError::InvalidRate);
        assert_eq!(broken(|d| d.rate = 0.), ClipError::InvalidRate);
        assert_eq!(
            broken(|d| d.frames = u32::MAX),
            ClipError::Uneven("rotações")
        );
        assert_eq!(
            broken(|d| d.turning_joints[0] = 3),
            ClipError::JointOutOfRange(3)
        );
        assert_eq!(
            broken(|d| d.travel[4] = 0.),
            ClipError::InvalidValue("percurso")
        );
        assert_eq!(
            broken(|d| d.moving[0].low[1] = f32::INFINITY),
            ClipError::InvalidValue("deslocamento")
        );
        assert_eq!(
            broken(|d| {
                d.contacts.pop();
            }),
            ClipError::Uneven("apoios")
        );
    }
}
