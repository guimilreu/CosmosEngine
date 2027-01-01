//! Pipelines e materiais das superfícies com texturas próprias.

use super::shader;
use bytemuck::{Pod, Zeroable};
use cosmos_assets::{ALBEDO, EMISSION, Encoding, FINISH, Material, NORMAL, Surface, WEAR};
use wgpu::{util::DeviceExt, *};

/// Textos da engine, na ordem em que vão depois do da luz.
#[derive(Clone, Copy)]
pub struct Texts<'a> {
    pub geometry: &'a str,
    pub fade: &'a str,
    pub surface: &'a str,
    pub shading: &'a str,
    pub crafted: &'a str,
    pub resolve: &'a str,
}

/// Os compilados com ela.
impl Default for Texts<'static> {
    fn default() -> Self {
        Self {
            geometry: include_str!("geometry.wgsl"),
            fade: include_str!("fade.wgsl"),
            surface: include_str!("surface.wgsl"),
            shading: include_str!("shading.wgsl"),
            crafted: include_str!("crafted.wgsl"),
            resolve: include_str!("resolve.wgsl"),
        }
    }
}

/// Formatos dos alvos onde a engine desenha.
#[derive(Clone, Copy, Debug)]
pub struct Target {
    pub color: TextureFormat,
    /// Quanto cada ponto andou na tela. O vidro não escreve nele.
    pub motion: TextureFormat,
    /// Normal, para a oclusão. Ao lado dela vai o dono do pixel, em `OWNER`.
    pub outline: TextureFormat,
    /// Da câmera. Tem de ter estêncil: nele o contorno anota o material de cada pixel.
    pub depth: TextureFormat,
    /// Dos mapas de sombra.
    pub map: TextureFormat,
    /// Recuo da sombra nos mapas do sol e da lâmpada. O mesmo do resto do
    /// cenário: quem encosta na parede não pode ter sombra de outra espessura.
    pub shadow: [DepthBiasState; 2],
}

/// O alvo que diz de quem é cada pixel: o objeto e o triângulo dele.
pub const OWNER: TextureFormat = TextureFormat::Rg32Uint;

/// Luz de quem usa a engine.
#[derive(Clone, Copy)]
pub struct Lighting<'a> {
    /// WGSL com `fn scene_light(s: Shading) -> Lit`, `fn craft_light(c: Craft) ->
    /// vec4f`, `fn craft_glass(c: Craft) -> vec4f` e tudo que elas chamam.
    pub source: &'a str,
    /// Moldes dos grupos 0 e 1, que são só dela.
    pub groups: [&'a BindGroupLayout; 2],
}

/// Passo do quadro. Cada um pede um pipeline diferente da mesma superfície.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stage {
    /// Mapa do sol.
    Shadow,
    /// Mapa da lâmpada.
    Lamp,
    /// Profundidade e normal, na resolução da cena. É aqui que furo de folha e troca
    /// de nível se resolvem.
    Outline,
    /// Cor, só na profundidade que `Outline` deixou: uma conta de luz por pixel, por
    /// mais camadas de folha que haja nele. O cenário com textura fica para
    /// `Engine::resolve`.
    Solid,
    /// Depois de tudo que é opaco.
    Glass,
}

/// O que muda de pipeline entre dois materiais.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct Kind {
    pub glass: bool,
    pub crafted: bool,
    pub cutout: bool,
    pub double_sided: bool,
}

/// Material pronto para desenhar.
#[derive(Clone)]
pub struct Look {
    pub(super) kind: Kind,
    pub(super) group: BindGroup,
}

pub struct Surfaces {
    pub(super) geometry: BindGroupLayout,
    /// A geometria lida pelo pixel, com o dono dele.
    pub(super) owned: BindGroupLayout,
    material: BindGroupLayout,
    /// O da cor e o do furo.
    samplers: [Sampler; 2],
    /// Lugar da textura que o material não tem, e o do mapa de desgaste.
    white: TextureView,
    black: TextureView,
    /// Dos mapas do sol e da lâmpada, sem recorte e com ele.
    shadow: [[RenderPipeline; 2]; 2],
    /// Por recorte e depois por face dupla, como em `index`.
    outline: [RenderPipeline; 4],
    /// Por face dupla.
    solid: [RenderPipeline; 2],
    pub(super) resolve: RenderPipeline,
    glass: RenderPipeline,
    /// Peça desenhada em código: inteira e de vidro.
    crafted: [RenderPipeline; 2],
}

/// Espelha `Finish` em surface.wgsl.
#[derive(Clone, Copy, Pod, Zeroable)]
#[repr(C)]
struct Finish {
    color: [f32; 4],
    emission: [f32; 3],
    roughness: f32,
    metalness: f32,
    relief: f32,
    cutoff: f32,
    kind: u32,
    /// Tem mapa de desgaste.
    mapped: u32,
    pad: [u32; 3],
}

fn index(masked: bool, double_sided: bool) -> usize {
    usize::from(masked) * 2 + usize::from(double_sided)
}

/// O furo é lido em cada camada de folha que um pixel atravessa, e ali oito leituras no
/// lugar de uma são a maior parte do custo de uma árvore.
fn samplers(device: &Device, anisotropy: u16) -> [Sampler; 2] {
    [("Superfície", anisotropy), ("Furo", 1)].map(|(label, reads)| {
        device.create_sampler(&SamplerDescriptor {
            label: Some(label),
            address_mode_u: AddressMode::Repeat,
            address_mode_v: AddressMode::Repeat,
            mag_filter: FilterMode::Linear,
            min_filter: FilterMode::Linear,
            mipmap_filter: FilterMode::Linear,
            anisotropy_clamp: reads,
            ..Default::default()
        })
    })
}

impl Surfaces {
    pub fn new(
        device: &Device,
        queue: &Queue,
        target: Target,
        light: Lighting,
        text: Texts,
    ) -> Self {
        let Texts {
            geometry: places,
            fade,
            surface,
            shading,
            crafted,
            resolve,
        } = text;
        let geometry = geometry_layout(device);
        let owned = owned_layout(device);
        let material = material_layout(device);
        let layout = |groups: &[&BindGroupLayout]| {
            device.create_pipeline_layout(&PipelineLayoutDescriptor {
                label: None,
                bind_group_layouts: groups,
                push_constant_ranges: &[],
            })
        };
        let module = |label, source: String| {
            let source = ShaderSource::Wgsl(source.into());
            let label = Some(label);
            shader(device, ShaderModuleDescriptor { label, source })
        };
        // O wgpu exige grupo ligado até em número que o sombreador não usa.
        // Sem luz, os da engine passam a ser os dois primeiros.
        let bare = format!("{places}{surface}")
            .replace("@group(2)", "@group(0)")
            .replace("@group(3)", "@group(1)");
        let bare = module("Superfície sem luz", bare);
        let lit = [
            light.source,
            places,
            fade,
            surface,
            shading,
            crafted,
            resolve,
        ];
        let lit = lit.concat();
        let lit = module("Superfície", lit);
        let bare_layout = layout(&[&geometry, &material]);
        let depth_layout = layout(&[&geometry]);
        let lit_layout = layout(&[light.groups[0], light.groups[1], &geometry, &material]);
        let owned_layout = layout(&[light.groups[0], light.groups[1], &owned, &material]);

        let build = |recipe: Recipe| recipe.build(device, &target);
        let faces = |n: usize| (n & 1 == 0).then_some(Face::Back);
        let shadow = target.shadow.map(|bias| {
            [false, true].map(|cutout| {
                build(Recipe {
                    module: &bare,
                    layout: if cutout { &bare_layout } else { &depth_layout },
                    vertex: if cutout {
                        "cutout_vertex"
                    } else {
                        "shadow_vertex"
                    },
                    fragment: cutout.then_some(("cutout", None)),
                    beside: None,
                    cull: None,
                    bias,
                    depth: DepthTest::Shadow,
                })
            })
        });
        let outline = std::array::from_fn(|n| {
            build(Recipe {
                module: &lit,
                layout: &lit_layout,
                vertex: "outline_vertex",
                fragment: Some((
                    if n < 2 { "outline" } else { "outline_masked" },
                    Some(target.outline.into()),
                )),
                beside: Some(OWNER.into()),
                cull: faces(n),
                bias: Default::default(),
                depth: DepthTest::Nearest,
            })
        });
        let solid = std::array::from_fn(|n| {
            build(Recipe {
                module: &lit,
                layout: &lit_layout,
                vertex: "surface_vertex",
                fragment: Some(("surface", Some(target.color.into()))),
                beside: Some(target.motion.into()),
                cull: faces(n),
                bias: Default::default(),
                depth: DepthTest::Same,
            })
        });
        let resolve = build(Recipe {
            module: &lit,
            layout: &owned_layout,
            vertex: "resolve_vertex",
            fragment: Some(("resolve", Some(target.color.into()))),
            beside: Some(target.motion.into()),
            cull: None,
            bias: Default::default(),
            depth: DepthTest::Marked,
        });
        let clear = ColorTargetState {
            blend: Some(BlendState::PREMULTIPLIED_ALPHA_BLENDING),
            ..target.color.into()
        };
        // Atrás do vidro vale o movimento do que se vê por ele.
        let still = ColorTargetState {
            write_mask: ColorWrites::empty(),
            ..target.motion.into()
        };
        let glass = build(Recipe {
            module: &lit,
            layout: &lit_layout,
            vertex: "surface_vertex",
            fragment: Some(("surface_glass", Some(clear.clone()))),
            beside: Some(still.clone()),
            cull: None,
            bias: Default::default(),
            depth: DepthTest::Through,
        });
        let crafted = [
            ("crafted", target.color.into(), target.motion.into()),
            ("crafted_glass", clear, still),
        ];
        let crafted = crafted.map(|(entry, goal, motion)| {
            build(Recipe {
                module: &lit,
                layout: &lit_layout,
                vertex: "crafted_vertex",
                fragment: Some((entry, Some(goal))),
                beside: Some(motion),
                cull: None,
                bias: Default::default(),
                depth: if entry == "crafted" {
                    DepthTest::Same
                } else {
                    DepthTest::Through
                },
            })
        });
        let blank = TextureDescriptor {
            label: Some("Sem textura"),
            size: Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: TextureDimension::D2,
            format: TextureFormat::Rgba8Unorm,
            usage: TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        };
        let plain = |level: u8| {
            device
                .create_texture_with_data(queue, &blank, Default::default(), &[level; 4])
                .create_view(&Default::default())
        };
        Self {
            samplers: samplers(device, 8),
            white: plain(255),
            black: plain(0),
            geometry,
            owned,
            material,
            shadow,
            outline,
            solid,
            resolve,
            glass,
            crafted,
        }
    }

    /// O filtro de quem ainda vai à placa. O que já está nela fica com o de antes.
    pub fn filter(&mut self, device: &Device, anisotropy: u16) {
        self.samplers = samplers(device, anisotropy);
    }

    /// `textures` são as do mesmo arquivo do material.
    pub fn look(&self, device: &Device, material: &Material, textures: &[TextureView]) -> Look {
        let cutout = matches!(
            material.surface,
            Surface::Cutout | Surface::Hair | Surface::Leaf
        );
        let finish = Finish {
            color: material.color,
            emission: material.emission,
            roughness: material.roughness,
            metalness: material.metalness,
            // Sem textura de relevo, a branca no lugar dela não pode inclinar nada.
            relief: material.textures[NORMAL].map_or(0., |_| material.relief),
            cutoff: if cutout { material.cutoff } else { 0. },
            kind: material.surface as u32,
            mapped: u32::from(material.textures[WEAR].is_some()),
            pad: [0; 3],
        };
        let finish = device.create_buffer_init(&util::BufferInitDescriptor {
            label: Some(&material.name),
            contents: bytemuck::bytes_of(&finish),
            usage: BufferUsages::UNIFORM,
        });
        let texture = |slot: usize| {
            let chosen = material.textures[slot].map(|t| &textures[usize::from(t)]);
            let none = if slot == WEAR {
                &self.black
            } else {
                &self.white
            };
            BindingResource::TextureView(chosen.unwrap_or(none))
        };
        let resources = [
            finish.as_entire_binding(),
            texture(ALBEDO),
            texture(NORMAL),
            texture(FINISH),
            texture(EMISSION),
            BindingResource::Sampler(&self.samplers[0]),
            texture(WEAR),
            BindingResource::Sampler(&self.samplers[1]),
        ];
        let entries: Vec<_> = (0..)
            .zip(resources)
            .map(|(binding, resource)| BindGroupEntry { binding, resource })
            .collect();
        Look {
            kind: Kind {
                glass: matches!(material.surface, Surface::Blend | Surface::CraftedGlass),
                crafted: material.crafted(),
                cutout,
                double_sided: material.double_sided,
            },
            group: device.create_bind_group(&BindGroupDescriptor {
                label: Some(&material.name),
                layout: &self.material,
                entries: &entries,
            }),
        }
    }

    /// O passo lê a textura do material. Sem furo nem passagem de nível, sombra e
    /// contorno só leem a geometria.
    pub(super) fn reads(stage: Stage, kind: Kind, fading: bool) -> bool {
        matches!(stage, Stage::Solid | Stage::Glass) || kind.cutout || fading
    }

    /// Pipeline do material no passo, ou `None` se ele não aparece ali.
    pub(super) fn pipeline(
        &self,
        stage: Stage,
        kind: Kind,
        fading: bool,
    ) -> Option<&RenderPipeline> {
        if kind.glass != (stage == Stage::Glass) {
            return None;
        }
        Some(match stage {
            Stage::Solid | Stage::Glass if kind.crafted => &self.crafted[usize::from(kind.glass)],
            Stage::Shadow => &self.shadow[0][usize::from(kind.cutout)],
            Stage::Lamp => &self.shadow[1][usize::from(kind.cutout)],
            Stage::Outline => &self.outline[index(kind.cutout || fading, kind.double_sided)],
            Stage::Solid => &self.solid[usize::from(kind.double_sided)],
            Stage::Glass => &self.glass,
        })
    }
}

/// Textura vazia, com lugar para todos os níveis.
pub fn allocate(device: &Device, texture: &cosmos_assets::Texture) -> Texture {
    device.create_texture(&TextureDescriptor {
        label: Some(&texture.name),
        size: Extent3d {
            width: texture.width,
            height: texture.height,
            depth_or_array_layers: 1,
        },
        mip_level_count: texture.mips,
        sample_count: 1,
        dimension: TextureDimension::D2,
        format: match texture.encoding {
            Encoding::Color => TextureFormat::Bc7RgbaUnormSrgb,
            Encoding::Data => TextureFormat::Bc7RgbaUnorm,
            Encoding::Normal => TextureFormat::Bc5RgUnorm,
            Encoding::Plain => TextureFormat::Rgba8Unorm,
        },
        usage: TextureUsages::TEXTURE_BINDING | TextureUsages::COPY_DST,
        view_formats: &[],
    })
}

/// Bytes de textura que sobem de uma vez. O maior nível de uma de 2048 tem 4 MB,
/// e copiá-lo inteiro prenderia o quadro.
const BAND: u32 = 512 << 10;

/// Bytes por linha de blocos, linhas do nível e linhas por faixa.
fn bands_of(texture: &cosmos_assets::Texture, level: u32) -> (u32, u32, u32) {
    let (width, height) = texture.level(level);
    let (side, bytes) = texture.encoding.block();
    let stride = width.div_ceil(side) * bytes;
    (stride, height.div_ceil(side), (BAND / stride).max(1))
}

/// Em quantas faixas `write` sobe o nível.
pub fn bands(texture: &cosmos_assets::Texture, level: u32) -> u32 {
    let (_, rows, each) = bands_of(texture, level);
    rows.div_ceil(each)
}

/// Sobe uma faixa de um nível já comprimido e devolve quantos bytes ela tem.
pub fn write(
    queue: &Queue,
    goal: &Texture,
    texture: &cosmos_assets::Texture,
    level: u32,
    band: u32,
    blocks: &[u8],
) -> usize {
    let (stride, rows, each) = bands_of(texture, level);
    let (side, block) = texture.encoding.block();
    let first = band * each;
    let rows = each.min(rows - first);
    let bytes = (first * stride) as usize..((first + rows) * stride) as usize;
    queue.write_texture(
        TexelCopyTextureInfo {
            mip_level: level,
            origin: Origin3d {
                y: first * side,
                ..Default::default()
            },
            ..goal.as_image_copy()
        },
        &blocks[bytes.clone()],
        TexelCopyBufferLayout {
            bytes_per_row: Some(stride),
            ..Default::default()
        },
        Extent3d {
            width: stride / block * side,
            height: rows * side,
            depth_or_array_layers: 1,
        },
    );
    bytes.len()
}

/// Anota no estêncil o número do material de quem fica à frente. Quem não é do cenário
/// com textura anota zero.
pub const MARK: StencilState = {
    let face = StencilFaceState {
        pass_op: StencilOperation::Replace,
        ..StencilFaceState::IGNORE
    };
    StencilState {
        front: face,
        back: face,
        read_mask: 0,
        write_mask: 0xff,
    }
};
const MARKED: StencilState = {
    let face = StencilFaceState {
        compare: CompareFunction::Equal,
        ..StencilFaceState::IGNORE
    };
    StencilState {
        front: face,
        back: face,
        read_mask: 0xff,
        write_mask: 0,
    }
};

#[derive(Clone, Copy, PartialEq, Eq)]
enum DepthTest {
    /// Num mapa de sombra perto é zero.
    Shadow,
    /// Na câmera perto é um.
    Nearest,
    /// Só a profundidade que já está lá.
    Same,
    /// Mais perto, sem gravar: ainda se vê através.
    Through,
    /// Só o número que o contorno deixou no estêncil.
    Marked,
}

struct Recipe<'a> {
    module: &'a ShaderModule,
    layout: &'a PipelineLayout,
    vertex: &'a str,
    fragment: Option<(&'a str, Option<ColorTargetState>)>,
    /// O segundo alvo.
    beside: Option<ColorTargetState>,
    cull: Option<Face>,
    bias: DepthBiasState,
    depth: DepthTest,
}

impl Recipe<'_> {
    fn build(self, device: &Device, target: &Target) -> RenderPipeline {
        let first = self.fragment.as_ref().and_then(|f| f.1.clone());
        let targets = [first, self.beside];
        let targets = match targets {
            [None, _] => &[],
            [_, None] => &targets[..1],
            _ => &targets[..],
        };
        let entry = self.fragment.as_ref().map(|f| f.0);
        let copies = VertexBufferLayout {
            array_stride: 4,
            step_mode: VertexStepMode::Instance,
            attributes: &vertex_attr_array![0 => Uint32],
        };
        // Um valor só para o desenho inteiro: onde o trecho começa nos índices.
        let first = VertexBufferLayout {
            array_stride: 0,
            attributes: &vertex_attr_array![1 => Uint32],
            ..copies.clone()
        };
        let buffers = [copies, first];
        let stencil = match self.depth {
            DepthTest::Nearest => MARK,
            DepthTest::Marked => MARKED,
            _ => Default::default(),
        };
        device.create_render_pipeline(&RenderPipelineDescriptor {
            label: entry.or(Some(self.vertex)),
            layout: Some(self.layout),
            vertex: VertexState {
                module: self.module,
                entry_point: Some(self.vertex),
                buffers: match self.depth {
                    DepthTest::Nearest => &buffers,
                    DepthTest::Marked => &[],
                    _ => &buffers[..1],
                },
                compilation_options: Default::default(),
            },
            fragment: self.fragment.as_ref().map(|(entry, _)| FragmentState {
                module: self.module,
                entry_point: Some(entry),
                targets,
                compilation_options: Default::default(),
            }),
            primitive: PrimitiveState {
                cull_mode: self.cull,
                ..Default::default()
            },
            depth_stencil: Some(DepthStencilState {
                format: match self.depth {
                    DepthTest::Shadow => target.map,
                    _ => target.depth,
                },
                depth_write_enabled: matches!(self.depth, DepthTest::Shadow | DepthTest::Nearest),
                depth_compare: match self.depth {
                    DepthTest::Shadow => CompareFunction::Less,
                    DepthTest::Same => CompareFunction::Equal,
                    // De duas folhas no mesmo lugar vale a última, como na cor de quem se
                    // desenha direto.
                    DepthTest::Nearest => CompareFunction::GreaterEqual,
                    DepthTest::Through => CompareFunction::Greater,
                    DepthTest::Marked => CompareFunction::Always,
                },
                stencil,
                bias: self.bias,
            }),
            multisample: Default::default(),
            multiview: None,
            cache: None,
        })
    }
}

fn entry(binding: u32, visibility: ShaderStages, ty: BindingType) -> BindGroupLayoutEntry {
    BindGroupLayoutEntry {
        binding,
        visibility,
        ty,
        count: None,
    }
}

/// O que há na geometria, para o vértice ou para o pixel, na ordem de geometry.wgsl. O
/// contorno também pergunta à vista, no pixel, quem se move.
fn places(stages: ShaderStages) -> [BindGroupLayoutEntry; 5] {
    let view = BindingType::Buffer {
        ty: BufferBindingType::Uniform,
        has_dynamic_offset: true,
        min_binding_size: BufferSize::new(size_of::<super::Sight>() as u64),
    };
    [
        entry(0, stages, STORED),
        entry(1, stages, STORED),
        entry(2, stages, STORED),
        entry(3, stages, STORED),
        entry(4, stages | ShaderStages::FRAGMENT, view),
    ]
}

const STORED: BindingType = BindingType::Buffer {
    ty: BufferBindingType::Storage { read_only: true },
    has_dynamic_offset: false,
    min_binding_size: None,
};

fn geometry_layout(device: &Device) -> BindGroupLayout {
    let vertex = ShaderStages::VERTEX;
    let [a, b, c, d, e] = places(vertex);
    device.create_bind_group_layout(&BindGroupLayoutDescriptor {
        label: Some("Geometria"),
        entries: &[a, b, c, d, e, entry(5, vertex, STORED)],
    })
}

/// O de resolve.wgsl.
fn owned_layout(device: &Device) -> BindGroupLayout {
    let owners = BindingType::Texture {
        sample_type: TextureSampleType::Uint,
        view_dimension: TextureViewDimension::D2,
        multisampled: false,
    };
    let fragment = ShaderStages::FRAGMENT;
    let [a, b, c, d, e] = places(fragment);
    let own = [entry(6, fragment, STORED), entry(7, fragment, owners)];
    device.create_bind_group_layout(&BindGroupLayoutDescriptor {
        label: Some("Donos"),
        entries: &[a, b, c, d, e, own[0], own[1]],
    })
}

fn material_layout(device: &Device) -> BindGroupLayout {
    let uniform = BindingType::Buffer {
        ty: BufferBindingType::Uniform,
        has_dynamic_offset: false,
        min_binding_size: BufferSize::new(size_of::<Finish>() as u64),
    };
    let texture = BindingType::Texture {
        sample_type: TextureSampleType::Float { filterable: true },
        view_dimension: TextureViewDimension::D2,
        multisampled: false,
    };
    let sampler = BindingType::Sampler(SamplerBindingType::Filtering);
    let fragment = ShaderStages::FRAGMENT;
    device.create_bind_group_layout(&BindGroupLayoutDescriptor {
        label: Some("Material"),
        entries: &[
            // O vento trata folha e madeira de modo diferente.
            entry(0, ShaderStages::VERTEX_FRAGMENT, uniform),
            entry(1, fragment, texture),
            entry(2, fragment, texture),
            entry(3, fragment, texture),
            entry(4, fragment, texture),
            entry(5, fragment, sampler),
            entry(6, fragment, texture),
            entry(7, fragment, sampler),
        ],
    })
}
