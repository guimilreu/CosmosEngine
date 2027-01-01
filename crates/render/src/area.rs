//! O retângulo do mundo que tem planta de cômodos, mapa de cobertura e sondas da rua.

use crate::indirect::LAYERS;

/// Lado de uma célula da planta, em metros.
pub const CELL: f32 = 0.125;
/// Distância entre as sondas da rua, em metros.
const STEP: f32 = 2.;
/// O cômodo mais largo ocupa isto na página de sondas.
const WIDEST: usize = 26;

/// Fora dela o mundo se desenha, mas não tem cômodo nem cobertura contra a chuva.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Area {
    /// O menor X e o menor Z, em metros.
    pub corner: [f32; 2],
    /// Metros em X e em Z.
    pub size: [f32; 2],
    /// O Z do eixo de uma rua de duas mãos ao longo de X, com o piso abaixo de y = 0. Ela ganha
    /// trilha de pneu, caimento para a guia e faixa gasta.
    pub road: Option<f32>,
}

impl Area {
    pub(crate) fn cells(&self) -> [usize; 2] {
        self.size.map(|side| (side / CELL).round() as usize)
    }

    /// Sondas da rua em X, em altura e em Z.
    pub(crate) fn street(&self) -> [usize; 3] {
        let [x, z] = self.size.map(|side| ((side / STEP) as usize).max(2));
        [x, LAYERS, z]
    }

    /// Largura da textura das sondas.
    pub(crate) fn page(&self) -> usize {
        self.street()[0].max(WIDEST)
    }

    /// As constantes com que os sombreadores a leem. Meio e metade, e não canto e lado, no
    /// mapa de cobertura: a conta sai exata numa área centrada na origem.
    pub(crate) fn text(&self) -> String {
        let pair = |name: &str, [x, z]: [f32; 2]| format!("const {name}=vec2f({x:?},{z:?});\n");
        let half = self.size.map(|side| side / 2.);
        let middle = [0, 1].map(|i| self.corner[i] + half[i]);
        [
            pair("AREA_CORNER", self.corner),
            pair("AREA_SIZE", self.size),
            pair("AREA_MIDDLE", middle),
            pair("AREA_HALF", half),
            // Sem rua, o eixo fica longe de tudo.
            format!("const ROAD={:?};\n", self.road.unwrap_or(1e4)),
            format!("const PROBE_PAGE={:?};\n", self.page() as f32),
        ]
        .concat()
    }
}

/// Uma quadra pequena em volta da origem.
impl Default for Area {
    fn default() -> Self {
        Self {
            corner: [-64.; 2],
            size: [128.; 2],
            road: None,
        }
    }
}
