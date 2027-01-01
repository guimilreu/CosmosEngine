# Superfícies

Materiais e panoramas [Poly Haven](https://polyhaven.com/license) sob CC0. Os dois panoramas são versões tonemapped. O jogo usa os hemisférios superiores e calcula o sol separadamente. De cada superfície vêm a cor difusa, a normal em espaço tangente e o mapa ARM em 1K, ou em 4K reduzido pelo importador. Gramado, asfalto, concreto, tábua pintada e assoalho saem com a cor da própria foto; nas outras, a foto varia em torno da cor pedida por cada peça. Na tábua, o alfa separa a tinta da madeira nua. A rugosidade e a oclusão ficam em textura própria. A metalicidade vem da tabela de materiais em `light.wgsl` e do valor de cada peça. O recorte dos ramos e os cristais da chapa galvanizada são procedurais.

- [Asphalt 02](https://polyhaven.com/a/asphalt_02) — Rob Tuytel
- [Bark Brown 02](https://polyhaven.com/a/bark_brown_02) — Rob Tuytel
- [Blue Painted Planks](https://polyhaven.com/a/blue_painted_planks) — Rob Tuytel
- [Brown Leather](https://polyhaven.com/a/brown_leather) — Rob Tuytel
- [Concrete 047 A](https://ambientcg.com/a/Concrete047A) — ambientCG, CC0 (https://docs.ambientcg.com/license/), 2K
- [Forest Leaves 02](https://polyhaven.com/a/forest_leaves_02) — Rob Tuytel
- [Green Metal Rust](https://polyhaven.com/a/green_metal_rust) — Rob Tuytel
- [Grey Roof 01](https://polyhaven.com/a/grey_roof_01) — Rob Tuytel
- [Kloofendal 48d Partly Cloudy (Pure Sky)](https://polyhaven.com/a/kloofendal_48d_partly_cloudy_puresky) — Greg Zaal, Jarod Guest
- [Kloofendal Overcast (Pure Sky)](https://polyhaven.com/a/kloofendal_overcast_puresky) — Greg Zaal
- [Leafy Grass](https://polyhaven.com/a/leafy_grass) — Charlotte Baglioni
- [Leather White](https://polyhaven.com/a/leather_white) — Rob Tuytel
- [Oak Veneer 01](https://polyhaven.com/a/oak_veneer_01) — Jenelle van Heerden
- [Old Wooden Floor 02](https://polyhaven.com/a/old_wooden_floor_02) — Charlotte Baglioni, Jenelle van Heerden
- [Painted Brick](https://polyhaven.com/a/painted_brick) — Amal Kumar
- [Painted Plaster Wall](https://polyhaven.com/a/painted_plaster_wall) — Amal Kumar
- [Rough Linen](https://polyhaven.com/a/rough_linen) — colormass, Rico Cilliers
- [Rough Wood](https://polyhaven.com/a/rough_wood) — Rob Tuytel
- [Rusty Metal 02](https://polyhaven.com/a/rusty_metal_02) — Rob Tuytel

## Reprodução

Os arquivos prontos estão neste diretório. A importação é opcional e só precisa de rede quando os originais ainda não estão em cache. Na raiz do projeto, em macOS com libjpeg instalado via Homebrew, execute

```sh
python3 tools/fetch_surfaces.py target/natural
clang++ -std=c++17 -O2 -I/opt/homebrew/include -L/opt/homebrew/lib tools/pack_surfaces.cpp -ljpeg -o target/natural/pack
(cd target/natural && ./pack ../../assets/surfaces)
cargo test --locked -p cosmos_render material_pyramids
```

O manifesto `tools/surfaces.sha256` identifica os JPGs de origem. `materials.pztex` guarda três matrizes de 1024 × 1024 com todos os níveis de mip, nesta ordem. Cor em BC7 sRGB com 19 camadas, normal XY em BC5 com 18 e rugosidade mais oclusão em BC5 com 18. O relevo que desaparece em cada nível vira rugosidade. `sky.pztex` guarda 2 camadas RGBA8 de 2048 × 512. O wgpu oferece BC em toda GPU com DX12 e em todo Mac com Metal, Intel ou Apple Silicon. Os JPGs de origem ficam fora da distribuição.
