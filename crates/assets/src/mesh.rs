use crate::AssetError;
use bytemuck::{Pod, Zeroable};
use glam::{Affine3A, Mat3A, Vec2, Vec3};

/// Direções da superfície em 8 bytes: normal e tangente em octaedro. O bit
/// mais baixo da última componente diz o lado da bitangente.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
#[repr(C)]
pub struct Frame {
    pub normal: [i16; 2],
    pub tangent: [i16; 2],
}

/// Textura e cor por vértice. O alfa da cor guarda a oclusão assada.
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
#[repr(C)]
pub struct Paint {
    pub uv: [f32; 2],
    pub color: [u8; 4],
}

/// Quanto uma junta da paleta puxa o vértice. Os pesos de um vértice somam
/// exatamente 65535.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
#[repr(C)]
pub struct Influence {
    pub joint: u16,
    pub weight: u16,
}

/// Trecho dos índices com um só material.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
#[repr(C)]
pub struct Section {
    pub material: u32,
    pub first: u32,
    pub count: u32,
}

/// Malha de um nível de detalhe, em fluxos que vão à GPU sem conversão. A
/// posição fica sozinha porque as sombras e o corte só leem ela.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Geometry {
    pub positions: Vec<[f32; 3]>,
    pub frames: Vec<Frame>,
    pub paints: Vec<Paint>,
    /// Influências por vértice: 0 em malha rígida, 4 ou 8 em malha com pele.
    pub reach: u32,
    pub influences: Vec<Influence>,
    pub indices: Vec<u32>,
    pub sections: Vec<Section>,
}

/// O que se sabe de um nível de detalhe sem carregá-lo.
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
#[repr(C)]
pub struct Lod {
    /// Maior afastamento da superfície original, em metros. É ele, projetado
    /// na tela, que decide qual nível usar.
    pub error: f32,
    pub vertices: u32,
    pub indices: u32,
}

/// Juntas que a malha usa, com a matriz que leva do modelo à junta em repouso.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Skin {
    pub joints: Vec<u16>,
    /// Matriz 3×4 por linhas.
    pub inverse_bind: Vec<[f32; 12]>,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Mesh {
    pub name: String,
    /// Caixa da pose de repouso.
    pub low: [f32; 3],
    pub high: [f32; 3],
    /// Do mais detalhado ao mais simples.
    pub lods: Vec<Lod>,
    pub skin: Option<Skin>,
}

/// A engine guarda o nível de cada objeto em 4 bits.
const LEVELS: usize = 15;

impl Mesh {
    pub(crate) fn validate(&self, joints: Option<usize>) -> Result<(), AssetError> {
        let bounded = |v: &f32| v.is_finite() && v.abs() < 1e6;
        if !self.low.iter().chain(&self.high).all(bounded) {
            return Err(AssetError::Invalid("malha com caixa inválida"));
        }
        if !(1..=LEVELS).contains(&self.lods.len()) {
            return Err(AssetError::Invalid("quantidade de níveis de detalhe"));
        }
        let ordered = self.lods.windows(2).all(|w| w[0].error <= w[1].error);
        if !ordered
            || !self
                .lods
                .iter()
                .all(|lod| lod.error >= 0. && bounded(&lod.error))
        {
            return Err(AssetError::Invalid("erro dos níveis fora de ordem"));
        }
        if let Some(skin) = &self.skin {
            let joints = joints.ok_or(AssetError::Invalid("pele sem esqueleto"))?;
            if skin.joints.len() != skin.inverse_bind.len()
                || skin.joints.iter().any(|&j| usize::from(j) >= joints)
            {
                return Err(AssetError::Invalid("pele com junta que não existe"));
            }
            if !skin.inverse_bind.iter().flatten().all(bounded) {
                return Err(AssetError::Invalid("pele com matriz inválida"));
            }
        }
        Ok(())
    }
}

impl Geometry {
    /// Confere tudo o que a GPU usaria como endereço.
    pub(crate) fn validate(
        &self,
        mesh: &Mesh,
        lod: &Lod,
        materials: usize,
    ) -> Result<(), AssetError> {
        let vertices = self.positions.len();
        let reach = self.reach as usize;
        if vertices != lod.vertices as usize || self.indices.len() != lod.indices as usize {
            return Err(AssetError::Invalid("geometria difere do catálogo"));
        }
        if self.frames.len() != vertices || self.paints.len() != vertices {
            return Err(AssetError::Invalid(
                "fluxos de vértice com tamanhos diferentes",
            ));
        }
        if self.influences.len() != vertices * reach
            || ![0, 4, 8].contains(&reach)
            || mesh.skin.is_some() != (reach > 0)
        {
            return Err(AssetError::Invalid("influências da pele inconsistentes"));
        }
        if !self.positions.iter().flatten().all(|v| v.is_finite())
            || !self
                .paints
                .iter()
                .flat_map(|p| &p.uv)
                .all(|v| v.is_finite())
        {
            return Err(AssetError::Invalid("vértice não finito"));
        }
        if self.indices.iter().any(|&i| i as usize >= vertices) {
            return Err(AssetError::Invalid("índice fora da malha"));
        }
        let palette = mesh.skin.as_ref().map_or(0, |skin| skin.joints.len());
        let held = |set: &[Influence]| {
            set.iter().all(|i| usize::from(i.joint) < palette)
                && set.iter().map(|i| u32::from(i.weight)).sum::<u32>() == 65535
        };
        if reach > 0 && !self.influences.chunks_exact(reach).all(held) {
            return Err(AssetError::Invalid("vértice com influência inválida"));
        }
        let mut next = 0;
        for section in &self.sections {
            if section.first != next
                || !section.count.is_multiple_of(3)
                || section.material as usize >= materials
            {
                return Err(AssetError::Invalid("trecho de material inválido"));
            }
            next = next
                .checked_add(section.count)
                .ok_or(AssetError::Invalid("trecho de material inválido"))?;
        }
        if next as usize != self.indices.len() {
            return Err(AssetError::Invalid("trechos não cobrem a malha"));
        }
        Ok(())
    }

    /// Bytes que ocupa na GPU.
    pub fn size(&self) -> usize {
        size_of_val(self.positions.as_slice())
            + size_of_val(self.frames.as_slice())
            + size_of_val(self.paints.as_slice())
            + size_of_val(self.influences.as_slice())
            + size_of_val(self.indices.as_slice())
    }
}

impl Frame {
    /// `side` é o sinal da bitangente, como no glTF.
    pub fn new(normal: Vec3, tangent: Vec3, side: f32) -> Self {
        let [x, y] = octahedron(tangent);
        Self {
            normal: octahedron(normal),
            tangent: [x, y & !1 | i16::from(side < 0.)],
        }
    }
    pub fn normal(self) -> Vec3 {
        from_octahedron(self.normal)
    }
    pub fn tangent(self) -> Vec3 {
        from_octahedron(self.tangent)
    }
    pub fn side(self) -> f32 {
        if self.tangent[1] & 1 == 0 { 1. } else { -1. }
    }
}

fn octahedron(v: Vec3) -> [i16; 2] {
    let v = v / (v.x.abs() + v.y.abs() + v.z.abs()).max(f32::MIN_POSITIVE);
    let p = Vec2::new(v.x, v.y);
    let folded = if v.z >= 0. {
        p
    } else {
        (Vec2::ONE - Vec2::new(p.y, p.x).abs())
            * Vec2::new(1_f32.copysign(p.x), 1_f32.copysign(p.y))
    };
    (folded.clamp(Vec2::NEG_ONE, Vec2::ONE) * 32767.)
        .round()
        .to_array()
        .map(|c| c as i16)
}

fn from_octahedron(packed: [i16; 2]) -> Vec3 {
    let p = Vec2::from(packed.map(|c| (f32::from(c) / 32767.).max(-1.)));
    let z = 1. - p.x.abs() - p.y.abs();
    let fold = (-z).max(0.);
    let x = p.x - fold.copysign(p.x);
    let y = p.y - fold.copysign(p.y);
    Vec3::new(x, y, z).normalize()
}

/// Matriz 3×4 por linhas, como os sombreadores leem.
pub fn rows(m: Affine3A) -> [f32; 12] {
    let (x, y, z, t) = (
        m.matrix3.x_axis,
        m.matrix3.y_axis,
        m.matrix3.z_axis,
        m.translation,
    );
    [
        x.x, y.x, z.x, t.x, //
        x.y, y.y, z.y, t.y, //
        x.z, y.z, z.z, t.z,
    ]
}

pub fn from_rows(r: &[f32; 12]) -> Affine3A {
    Affine3A {
        matrix3: Mat3A::from_cols_array(&[r[0], r[4], r[8], r[1], r[5], r[9], r[2], r[6], r[10]]),
        translation: glam::Vec3A::new(r[3], r[7], r[11]),
    }
}

/// Reparte pesos quaisquer em inteiros que somam 65535, do maior para o menor.
/// `None` se nenhum peso presta.
pub fn influences(weights: &[(u16, f32)], reach: usize) -> Option<Vec<Influence>> {
    let mut strongest: Vec<(u16, f32)> = Vec::new();
    for &(joint, weight) in weights {
        if !(weight.is_finite() && weight > 0.) {
            continue;
        }
        match strongest.iter_mut().find(|s| s.0 == joint) {
            Some(same) => same.1 += weight,
            None => strongest.push((joint, weight)),
        }
    }
    strongest.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
    strongest.truncate(reach);
    let total: f32 = strongest.iter().map(|s| s.1).sum();
    if !(total.is_finite() && total > 0.) {
        return None;
    }
    let mut out = vec![Influence::default(); reach];
    let mut left = 65535_u32;
    for (out, (joint, weight)) in out.iter_mut().zip(&strongest).skip(1) {
        out.joint = *joint;
        out.weight = ((weight / total * 65535.).round() as u32).min(left) as u16;
        left -= u32::from(out.weight);
    }
    // O arredondamento sobra para a junta mais forte, onde pesa menos.
    out[0] = Influence {
        joint: strongest[0].0,
        weight: left as u16,
    };
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::Quat;

    #[test]
    fn packed_directions_stay_within_a_hundredth_of_a_degree() {
        let mut worst = 0_f32;
        for i in 0..5000 {
            let i = i as f32;
            let q = Quat::from_euler(glam::EulerRot::YXZ, i * 0.7, i * 1.3, i * 2.1);
            let (n, t) = (q * Vec3::Y, q * Vec3::X);
            let side = if i % 2. == 0. { 1. } else { -1. };
            let frame = Frame::new(n, t, side);
            worst = worst
                .max(frame.normal().distance(n))
                .max(frame.tangent().distance(t));
            assert_eq!(frame.side(), side);
        }
        assert!(worst < 1.8e-4, "{worst}");
        for axis in [
            Vec3::X,
            Vec3::NEG_X,
            Vec3::Y,
            Vec3::NEG_Y,
            Vec3::Z,
            Vec3::NEG_Z,
        ] {
            assert!(Frame::new(axis, axis, 1.).normal().distance(axis) < 1e-4);
        }
    }

    #[test]
    fn rows_are_what_a_shader_multiplies() {
        let m = Affine3A::from_rotation_translation(
            Quat::from_euler(glam::EulerRot::XYZ, 0.3, 1.1, -0.4),
            Vec3::new(3., -1., 2.),
        );
        let r = rows(m);
        let p = Vec3::new(0.5, 0.7, -0.2);
        let row = |i: usize| r[i] * p.x + r[i + 1] * p.y + r[i + 2] * p.z + r[i + 3];
        let expected = m.transform_point3(p);
        assert!(Vec3::new(row(0), row(4), row(8)).abs_diff_eq(expected, 1e-6));
        assert!(from_rows(&r).abs_diff_eq(m, 1e-6));
    }

    #[test]
    fn weights_always_add_up_and_keep_the_strongest() {
        let set = influences(&[(3, 0.2), (7, 0.5), (1, 0.05), (9, 0.2), (4, 0.05)], 4).unwrap();
        assert_eq!(set[0].joint, 7);
        assert_eq!(set.iter().map(|i| u32::from(i.weight)).sum::<u32>(), 65535);
        assert!((f32::from(set[0].weight) / 65535. - 0.5 / 0.95).abs() < 1e-3);
        // Junta repetida soma; peso inválido some; só lixo não vira pele.
        let set = influences(&[(3, 0.3), (3, 0.3), (5, f32::NAN), (6, -1.), (8, 0.6)], 4).unwrap();
        assert_eq!((set[0].joint, set[1].joint, set[2].weight), (3, 8, 0));
        assert!((i32::from(set[0].weight) - 32768).abs() <= 1);
        assert_eq!(influences(&[(1, 0.), (2, f32::NAN)], 4), None);
        assert_eq!(influences(&[], 8), None);
    }
}
