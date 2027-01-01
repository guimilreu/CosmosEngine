use crate::AssetError;

/// Família do sombreador que desenha o material.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(u32)]
pub enum Surface {
    #[default]
    Opaque = 0,
    /// Grade, tecido furado: o alfa recorta, sem transparência parcial.
    Cutout = 1,
    Blend = 2,
    Skin = 3,
    Hair = 4,
    Eye = 5,
    /// Folha em cartão recortado. A normal é a da copa e vale para os dois lados,
    /// a luz atravessa e o vento a faz tremer.
    Leaf = 6,
    /// Peça desenhada pelo código do jogo. Cor, metal e família de acabamento vão no
    /// vértice, e a textura tem só o que está impresso nela.
    Crafted = 7,
    CraftedGlass = 8,
}

impl Surface {
    pub(crate) fn from_code(code: u32) -> Result<Self, AssetError> {
        [
            Self::Opaque,
            Self::Cutout,
            Self::Blend,
            Self::Skin,
            Self::Hair,
            Self::Eye,
            Self::Leaf,
            Self::Crafted,
            Self::CraftedGlass,
        ]
        .into_iter()
        .find(|s| *s as u32 == code)
        .ok_or(AssetError::Invalid("tipo de superfície desconhecido"))
    }
}

/// Ordem das texturas em `Material::textures`.
pub const ALBEDO: usize = 0;
pub const NORMAL: usize = 1;
/// Oclusão, aspereza e metal em vermelho, verde e azul.
pub const FINISH: usize = 2;
pub const EMISSION: usize = 3;
/// Onde cada pessoa suja, sangra e recebe a cor da roupa: sujeira, sangue de
/// quem mordeu e ferida em vermelho, verde e azul, na ordem em que aparecem. O
/// alfa diz de quem é a cor: 0 é a peça de cima, 1 a de baixo e 0,5 nenhuma.
pub const WEAR: usize = 4;

/// Superfície física. Cada fator multiplica a textura correspondente.
#[derive(Clone, Debug, PartialEq)]
pub struct Material {
    pub name: String,
    pub surface: Surface,
    pub double_sided: bool,
    pub color: [f32; 4],
    pub emission: [f32; 3],
    pub roughness: f32,
    pub metalness: f32,
    pub relief: f32,
    /// Alfa abaixo disto some, em `Surface::Cutout` e `Surface::Leaf`.
    pub cutoff: f32,
    pub textures: [Option<u16>; 5],
}

impl Default for Material {
    fn default() -> Self {
        Self {
            name: String::new(),
            surface: Surface::Opaque,
            double_sided: false,
            color: [1.; 4],
            emission: [0.; 3],
            roughness: 1.,
            metalness: 0.,
            relief: 1.,
            cutoff: 0.5,
            textures: [None; 5],
        }
    }
}

impl Material {
    pub fn crafted(&self) -> bool {
        matches!(self.surface, Surface::Crafted | Surface::CraftedGlass)
    }
    pub(crate) fn validate(&self, textures: &[Texture]) -> Result<(), AssetError> {
        let numbers = [self.roughness, self.metalness, self.relief, self.cutoff];
        let sane = |v: &f32| v.is_finite() && (0. ..=1e4).contains(v);
        if !(numbers.iter().chain(&self.color).chain(&self.emission)).all(sane) {
            return Err(AssetError::Invalid("material com valor inválido"));
        }
        for (slot, index) in self.textures.iter().enumerate() {
            let Some(index) = index else { continue };
            let expected = match slot {
                _ if self.crafted() => Encoding::Plain,
                ALBEDO | EMISSION => Encoding::Color,
                NORMAL => Encoding::Normal,
                _ => Encoding::Data,
            };
            match textures.get(usize::from(*index)) {
                Some(texture) if texture.encoding == expected => {}
                _ => return Err(AssetError::Invalid("material com textura errada")),
            }
        }
        Ok(())
    }
}

/// Como a placa lê a textura, igual em Metal e em DX12.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum Encoding {
    /// BC7 em sRGB.
    Color = 0,
    /// BC7 linear.
    Data = 1,
    /// BC5: X e Y da normal. O sombreador refaz o Z.
    Normal = 2,
    /// Oito bits por canal, sem compressão nem sRGB: textura feita ao abrir o jogo.
    Plain = 3,
}

impl Encoding {
    /// Lado do bloco em pixels, e quantos bytes ele tem.
    pub fn block(self) -> (u32, u32) {
        match self {
            Self::Color | Self::Data | Self::Normal => (4, 16),
            Self::Plain => (1, 4),
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Texture {
    pub name: String,
    pub encoding: Encoding,
    pub width: u32,
    pub height: u32,
    pub mips: u32,
}

impl Texture {
    pub fn level(&self, level: u32) -> (u32, u32) {
        ((self.width >> level).max(1), (self.height >> level).max(1))
    }
    pub fn level_bytes(&self, level: u32) -> usize {
        let (width, height) = self.level(level);
        let (side, bytes) = self.encoding.block();
        (width.div_ceil(side) * height.div_ceil(side) * bytes) as usize
    }

    pub(crate) fn validate(&self) -> Result<(), AssetError> {
        let side = |v: u32| (4..=16384).contains(&v) && v.is_multiple_of(4);
        if !side(self.width) || !side(self.height) {
            return Err(AssetError::Invalid("textura com tamanho inválido"));
        }
        if self.mips == 0 || self.mips > self.width.max(self.height).ilog2() + 1 {
            return Err(AssetError::Invalid("textura com níveis demais"));
        }
        Ok(())
    }

    pub(crate) fn encoding(code: u32) -> Result<Encoding, AssetError> {
        [
            Encoding::Color,
            Encoding::Data,
            Encoding::Normal,
            Encoding::Plain,
        ]
        .into_iter()
        .find(|e| *e as u32 == code)
        .ok_or(AssetError::Invalid("compressão de textura desconhecida"))
    }
}
