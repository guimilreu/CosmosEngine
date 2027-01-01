use crate::{
    Area, Camera, Weather,
    camera::HELD,
    capture::Capture,
    casters::{Casters, Gloom},
    engine::{
        Capacity, Crowding, Engine, Lens, Lighting, Limits, MARK, Moment, OWNER, Stage, Surfaces,
        Target, Texts, View, Watch, shader,
    },
    gpu_timer,
    indirect::{self, Indirect, Shell},
    mesh::{Mesh, Packed, Vertex},
    pieces::Pieces,
    quality::{FILE, Look, Quality, Upscaler},
    shaders::{Text, baked, joined},
    temporal::{self, Reel, Shot, Sources, Take, Temporal},
};
use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Vec3, Vec4};
use std::{
    cell::Cell,
    error::Error,
    mem::offset_of,
    panic::resume_unwind,
    path::{Path, PathBuf},
    sync::Arc,
    thread::JoinHandle,
};
use wgpu::{util::DeviceExt, *};

mod beams;
mod contact;
mod details;
mod puddles;
mod rain;
mod sight;
mod suns;
use beams::Beams;
pub use beams::{Kind, Light};
use details::Details;
pub use puddles::{PUDDLES, Puddle};
use sight::Sight;
use suns::{SPANS, SUN_BIAS, SUNS, Suns, texel};

pub type Result<T> = std::result::Result<T, Box<dyn Error>>;

/// O mundo parado, e com que ele se abre.
pub struct World {
    /// O cenário fixo. Peça repetida e detalhe raso vêm dentro dele.
    pub mesh: Mesh,
    /// Onde há cômodos, cobertura contra a chuva e sondas de luz.
    pub area: Area,
    /// As bacias do chão que juntam água. Cabem `PUDDLES`.
    pub puddles: Vec<Puddle>,
    /// Pasta de `materials.pztex` e `sky.pztex`.
    pub surfaces: PathBuf,
    /// Uma cena pequena e parada, sem área aberta: um mapa de sombra só.
    pub studio: Option<Studio>,
    pub measure: Measure,
    /// Tudo num material neutro, para julgar só a forma.
    pub sculpture: bool,
}

/// Como se ilumina uma cena de estúdio.
#[derive(Clone, Copy, Debug)]
pub struct Studio {
    pub sun: Vec3,
    /// O que fica além deste Z é pano de fundo, e não tapa o céu.
    pub backdrop: f32,
}

/// O que medir e escrever no terminal.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Measure {
    #[default]
    Nothing,
    /// Sem o cronômetro da placa, que pesa no processador.
    Processor,
    Everything,
}

/// Os modelos do jogo: gente, veículo, planta, objeto.
pub trait Cast {
    /// Conta o que `enter` vai pedir, antes de a engine reservar memória.
    fn admit(&mut self, limits: &mut Limits) -> Result<()>;
    /// Leva os modelos à placa.
    fn enter(&mut self, device: &Device, queue: &Queue, engine: &mut Engine) -> Result<()>;
}

/// Mundo sem modelos.
impl Cast for () {
    fn admit(&mut self, _: &mut Limits) -> Result<()> {
        Ok(())
    }
    fn enter(&mut self, _: &Device, _: &Queue, _: &mut Engine) -> Result<()> {
        Ok(())
    }
}

/// Um quadro, como o jogo o descreve.
pub struct Picture<'a> {
    pub camera: &'a Camera,
    pub weather: Weather,
    /// A lâmpada do cômodo.
    pub lamp: Option<Vec3>,
    /// Lanternas e faróis. Os mais próximos ganham sombra.
    pub lights: Vec<Light>,
    /// Quem olha leva uma lanterna acesa, e o olho se fecha para ela.
    pub torch: bool,
    /// Malhas que se refazem a cada quadro.
    pub carried: &'a mut Mesh,
    /// Malhas que só se refazem quando algo muda. Ausente, valem as de antes.
    pub changed: Option<Changed<'a>>,
    /// Distância do olho a quem se mexe mais perto.
    pub nearest: f32,
    /// O que está parado mudou de lugar, e a luz indireta tem de saber.
    pub rearranged: bool,
    /// Os vidros de `Panes` mudaram.
    pub glass: bool,
}

pub struct Changed<'a> {
    pub actors: &'a mut Mesh,
    /// A prévia do que se vai construir, e se cabe onde está.
    pub plan: &'a Mesh,
    pub fits: bool,
}

/// O que o desenho do quadro ainda pede ao jogo.
#[derive(Default)]
pub struct Panes<'a> {
    /// Vidros de modelos, no lugar em que estão.
    pub glass: &'a [&'a [Vertex]],
    /// O que há de parado e móvel, quando `Renderer::wants_shells`.
    pub shells: Option<Vec<Shell>>,
}
/// Dos mapas de sombra e de cobertura.
const DEPTH: TextureFormat = TextureFormat::Depth32Float;
/// Da câmera. No estêncil fica o material do cenário em cada pixel.
const DEEP: TextureFormat = TextureFormat::Depth32FloatStencil8;
/// Luz da cena sem limite de brilho. Só o último passe conhece a tela.
const HDR: TextureFormat = TextureFormat::Rgba16Float;
/// Quanto cada ponto andou na tela desde o quadro anterior.
const MOTION: TextureFormat = TextureFormat::Rg16Float;
const NORMAL: TextureFormat = TextureFormat::Rgba8Unorm;
/// Grade do fotômetro, a mesma de post.wgsl.
const METER: [u32; 2] = [128, 72];
/// Visibilidade ambiente e distância, em meia resolução.
const SHADE: TextureFormat = TextureFormat::Rg16Float;
/// Lugar na placa para o que muda a cada quadro, com quarenta pessoas em cena. O
/// do que se carrega soma-se dos próprios arquivos, antes de criar a engine.
const LIMITS: Limits = Limits {
    geometry: Capacity {
        vertices: 0,
        skinned: 500_000,
        indices: 0,
        influences: 0,
    },
    world: Crowding {
        models: 0,
        placements: 0,
        batches: 0,
        copies: 0,
    },
    // Pessoas, carros e cada objeto solto, uma vez por nível em que aparecem.
    movers: 4096,
    joints: 16384,
    dents: 1 << 16,
    // Câmera, lâmpada, focos e, de cada mapa do sol, o que ele guarda e quem se mexe.
    views: 2 + (2 * SUNS + beams::BEAMS) as u32,
    textures: u32::MAX,
};
/// Vista da câmera na engine. As outras são os mapas que o quadro redesenha.
const EYE: usize = 0;
/// O recuo do sol, com quatro centímetros a dois metros da lâmpada.
const LAMP_BIAS: DepthBiasState = DepthBiasState {
    clamp: 0.0015,
    ..SUN_BIAS
};
/// O que a engine pinta.
const GOAL: Target = Target {
    color: HDR,
    motion: MOTION,
    outline: NORMAL,
    depth: DEEP,
    map: DEPTH,
    shadow: [SUN_BIAS, LAMP_BIAS],
};
/// Além disto ninguém faz sombra na luz da lâmpada.
const ROOM: f32 = 21.;
/// Metros de cada trecho das malhas refeitas na CPU, que os mapas do sol escolhem um a um.
const LOOSE: f32 = 2.;

/// Lugares do grupo 0 de light.wgsl que se trocam com o nível gráfico.
const SUN_MAPS: usize = 1;
const BEAM_MAPS: usize = 18;

/// Quadros somados numa foto que não faz parte de uma sequência.
const FRAMES_OF_A_PHOTO: u32 = 40;

/// Espelha Frame em light.wgsl.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Frame {
    view: [[f32; 4]; 4],
    light: [[f32; 4]; 4],
    eye: [f32; 4],
    sun: [f32; 4],
    mode: [f32; 4],
    lights: [f32; 4],
    lamp: [f32; 4],
    climate: [f32; 4],
    direct: [f32; 4],
    horizon: [f32; 4],
    local_light: [[f32; 4]; 4],
    cascades: [[[f32; 4]; 4]; SUNS],
    texels: [f32; SUNS],
    repairs: [[f32; 4]; PUDDLES],
    shot: Shot,
}

/// Os lados do que a cena desenha, da imagem que a reconstrução forma e da janela.
#[derive(Clone, Copy)]
struct Sizes {
    scene: [u32; 2],
    image: [u32; 2],
    window: [u32; 2],
    /// `Samples::history`.
    history: u32,
    upscaler: Upscaler,
}

impl Sizes {
    fn new(window: [u32; 2], quality: &Quality, scale: f32) -> Self {
        let image = quality.image(window);
        Self {
            scene: temporal::inner(image, scale),
            image,
            window,
            history: quality.samples.history,
            upscaler: quality.upscaler,
        }
    }
}

struct Targets {
    sizes: Sizes,
    /// Profundidade e estêncil. A do quadro anterior diz à reconstrução o que estava
    /// encoberto.
    deep: [TextureView; 2],
    color: TextureView,
    motion: [TextureView; 2],
    reel: Reel,
    /// Normal que sai com a profundidade, antes da cor. O alfa diz se é de quem pode
    /// sair do lugar, e a do quadro anterior vai à reconstrução.
    facing: [TextureView; 2],
    /// Quem do cenário se vê em cada pixel.
    owner: TextureView,
    watch: [Watch; 2],
    horizons: [Step; 2],
    soften: Step,
    /// Lida pelo passe de cor no grupo 1.
    visibility: BindGroup,
    visibility_moved: BindGroup,
    visibility_plan: BindGroup,
    measure: [BindGroup; 2],
    meter: TextureView,
    /// A exposição anterior alimenta a seguinte, em alternância.
    adapt: [Step; 2],
    finish: [BindGroup; 2],
    /// Onde a imagem se revela quando a janela é maior que ela.
    stretch: Option<Step>,
    /// Lidos pelo passe das poças no grupo 1.
    puddles: [BindGroup; 2],
    /// O mesmo, para a sombra de contato e para a chuva.
    contact: [BindGroup; 2],
    touch: TextureView,
    rain: [BindGroup; 2],
    turn: Cell<usize>,
    lens: Buffer,
    clock: Buffer,
}

/// Passe de tela inteira: onde escreve e o que lê.
struct Step {
    target: TextureView,
    inputs: BindGroup,
}

/// Passes de tela inteira e o molde do grupo que a cor lê.
struct Passes {
    temporal: Temporal,
    horizons: RenderPipeline,
    soften: RenderPipeline,
    measure: RenderPipeline,
    adapt: RenderPipeline,
    finish: RenderPipeline,
    stretch: RenderPipeline,
    puddles: RenderPipeline,
    contact: RenderPipeline,
    rain: RenderPipeline,
    visibility: [BindGroupLayout; 3],
}

impl Passes {
    fn new(
        device: &Device,
        text: Text<'_>,
        screen: TextureFormat,
        lit: [&RenderPipeline; 3],
    ) -> Self {
        let own = |file: &'static str| ShaderModuleDescriptor {
            label: Some(file),
            source: joined(text, &[FILE, file]),
        };
        let occlusion = shader(device, own("occlusion.wgsl"));
        let post = shader(device, own("post.wgsl"));
        let pass = |module: &ShaderModule, entry: &'static str, format: TextureFormat| {
            device.create_render_pipeline(&RenderPipelineDescriptor {
                label: Some(entry),
                layout: None,
                vertex: VertexState {
                    module,
                    entry_point: Some(match entry {
                        "stretch" => "spread",
                        "finish" => "look",
                        _ => "triangle",
                    }),
                    buffers: &[],
                    compilation_options: Default::default(),
                },
                fragment: Some(FragmentState {
                    module,
                    entry_point: Some(entry),
                    targets: &[Some(format.into())],
                    compilation_options: Default::default(),
                }),
                primitive: Default::default(),
                depth_stencil: None,
                multisample: Default::default(),
                multiview: None,
                cache: None,
            })
        };
        Self {
            temporal: Temporal::new(device, text),
            horizons: pass(&occlusion, "horizons", SHADE),
            soften: pass(&occlusion, "soften", SHADE),
            measure: pass(&post, "measure", HDR),
            adapt: pass(&post, "adapt", HDR),
            finish: pass(&post, "finish", screen),
            stretch: pass(&post, "stretch", screen),
            puddles: puddles::pipeline(device, text),
            contact: contact::pipeline(device, text),
            rain: rain::pipeline(device, text, screen),
            visibility: lit.map(|pipeline| pipeline.get_bind_group_layout(1)),
        }
    }
}

/// Recurso do grupo 0 de light.wgsl, guardado para quem se refaz com outro texto.
enum Input {
    Buffer(Buffer),
    View(TextureView),
    Sampler(Sampler),
}

impl Input {
    fn resource(&self) -> BindingResource<'_> {
        match self {
            Self::Buffer(buffer) => buffer.as_entire_binding(),
            Self::View(view) => BindingResource::TextureView(view),
            Self::Sampler(sampler) => BindingResource::Sampler(sampler),
        }
    }
}

/// Quem pinta a cena. Nasce do texto dos sombreadores.
struct Painters {
    facing: RenderPipeline,
    detail: RenderPipeline,
    opaque: RenderPipeline,
    /// O mesmo, para as malhas de `Remade`.
    moved: RenderPipeline,
    glass: RenderPipeline,
    /// A profundidade e a cor da prévia, nesta ordem.
    plan: [RenderPipeline; 2],
    passes: Passes,
}

impl Painters {
    /// `light` é light.wgsl já compilado, e `text` já traz as constantes do nível gráfico.
    fn new(device: &Device, light: &ShaderModule, text: Text<'_>, screen: TextureFormat) -> Self {
        let opaque = pipeline(device, light, Some(HDR), "vertex");
        let moved = pipeline(device, light, Some(HDR), "moved");
        let plan = ["unseen", "phantom"].map(|name| pipeline(device, light, Some(HDR), name));
        Self {
            facing: pipeline(device, light, Some(NORMAL), "facing"),
            detail: details::pipeline(device, text),
            glass: pipeline(device, light, Some(HDR), "glass"),
            passes: Passes::new(device, text, screen, [&opaque, &moved, &plan[1]]),
            opaque,
            moved,
            plan,
        }
    }
}

/// O que cada pintor lê do grupo 0 de light.wgsl: só o que ele declara.
struct Groups {
    facing: BindGroup,
    detail: BindGroup,
    opaque: BindGroup,
    moved: BindGroup,
    glass: BindGroup,
    plan: [BindGroup; 2],
    puddles: BindGroup,
    contact: BindGroup,
    rain: BindGroup,
}

impl Groups {
    /// `inputs` é o grupo 0 inteiro, na ordem dos números de light.wgsl.
    fn new(device: &Device, painters: &Painters, inputs: &[Input]) -> Self {
        let group = |pipeline: &RenderPipeline, used: &[u32]| {
            let used: Vec<_> = used
                .iter()
                .map(|n| (*n, inputs[*n as usize].resource()))
                .collect();
            bind(device, &pipeline.get_bind_group_layout(0), &used)
        };
        let all: Vec<_> = (0..inputs.len() as u32).collect();
        let passes = &painters.passes;
        Self {
            facing: group(&painters.facing, &[0]),
            detail: group(&painters.detail, &[0]),
            opaque: group(&painters.opaque, &all),
            moved: group(&painters.moved, &all),
            glass: group(
                &painters.glass,
                &[0, 1, 2, 3, 5, 6, 7, 11, 12, 13, 14, 15, 16],
            ),
            plan: [
                group(&painters.plan[0], &[0]),
                group(&painters.plan[1], &all),
            ],
            puddles: group(&passes.puddles, &puddles::LIGHT),
            contact: group(&passes.contact, &contact::LIGHT),
            rain: group(&passes.rain, &rain::LIGHT),
        }
    }
}

/// Nível gráfico que se compila em outra linha enquanto a partida segue com o de antes.
struct Change {
    quality: Quality,
    brushes: JoinHandle<(Painters, Surfaces)>,
}

fn bind(
    device: &Device,
    layout: &BindGroupLayout,
    resources: &[(u32, BindingResource<'_>)],
) -> BindGroup {
    let entries: Vec<_> = resources
        .iter()
        .map(|(binding, resource)| BindGroupEntry {
            binding: *binding,
            resource: resource.clone(),
        })
        .collect();
    device.create_bind_group(&BindGroupDescriptor {
        label: None,
        layout,
        entries: &entries,
    })
}

/// Desenha um triângulo sobre o alvo inteiro e devolve o passe ainda aberto.
fn cover<'a>(
    encoder: &'a mut CommandEncoder,
    pipeline: &RenderPipeline,
    inputs: &BindGroup,
    target: &TextureView,
    timestamp_writes: Option<RenderPassTimestampWrites<'_>>,
) -> RenderPass<'a> {
    let mut pass = encoder.begin_render_pass(&RenderPassDescriptor {
        color_attachments: &[Some(RenderPassColorAttachment {
            view: target,
            depth_slice: None,
            resolve_target: None,
            ops: Operations {
                load: LoadOp::Clear(Color::BLACK),
                store: StoreOp::Store,
            },
        })],
        timestamp_writes,
        ..Default::default()
    });
    pass.set_pipeline(pipeline);
    pass.set_bind_group(0, inputs, &[]);
    pass.draw(0..3, 0..1);
    pass
}

fn texture(
    device: &Device,
    size: Extent3d,
    format: TextureFormat,
    extra: TextureUsages,
) -> Texture {
    device.create_texture(&TextureDescriptor {
        label: None,
        size,
        mip_level_count: 1,
        sample_count: 1,
        dimension: TextureDimension::D2,
        format,
        usage: TextureUsages::RENDER_ATTACHMENT | extra,
        view_formats: &[],
    })
}

impl Targets {
    fn new(
        device: &Device,
        queue: &Queue,
        sizes: Sizes,
        screen: TextureFormat,
        passes: &Passes,
        engine: &Engine,
    ) -> Self {
        let make = |[width, height]: [u32; 2], format| {
            texture(
                device,
                Extent3d {
                    width,
                    height,
                    depth_or_array_layers: 1,
                },
                format,
                TextureUsages::TEXTURE_BINDING,
            )
            .create_view(&Default::default())
        };
        let full = sizes.scene;
        let half = full.map(|n| n.div_ceil(2));
        let uniform = |label, size| {
            device.create_buffer(&BufferDescriptor {
                label: Some(label),
                size,
                usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };
        let lens = uniform("Projeção", 64);
        let clock = uniform("Relógio da exposição e acerto da imagem", 48);
        let filter = device.create_sampler(&SamplerDescriptor {
            mag_filter: FilterMode::Linear,
            min_filter: FilterMode::Linear,
            ..Default::default()
        });
        let view = BindingResource::TextureView;
        let facing = [make(full, NORMAL), make(full, NORMAL)];
        let color = make(full, HDR);
        let motion = [make(full, MOTION), make(full, MOTION)];
        let deep = [make(full, DEEP), make(full, DEEP)];
        let depth = deep.each_ref().map(|deep| {
            deep.texture().create_view(&TextureViewDescriptor {
                aspect: TextureAspect::DepthOnly,
                ..Default::default()
            })
        });
        let owner = make(full, OWNER);
        let rough = make(half, SHADE);
        let horizons = [0, 1].map(|turn| Step {
            inputs: bind(
                device,
                &passes.horizons.get_bind_group_layout(0),
                &[
                    (0, lens.as_entire_binding()),
                    (1, view(&depth[turn])),
                    (2, view(&facing[turn])),
                ],
            ),
            target: rough.clone(),
        });
        let soften = Step {
            inputs: bind(
                device,
                &passes.soften.get_bind_group_layout(0),
                &[(3, view(&rough))],
            ),
            target: make(half, SHADE),
        };
        let meter = make(METER, HDR);
        let exposures = [make([1, 1], HDR), make([1, 1], HDR)];
        let reel = Reel::new(
            device,
            queue,
            &passes.temporal,
            sizes.image,
            (sizes.history, sizes.upscaler),
            Sources {
                color: &color,
                motion: motion.each_ref(),
                depth: depth.each_ref(),
                facing: facing.each_ref(),
                exposure: exposures.each_ref(),
            },
        );
        let images = reel.images.clone();
        let touch = make(full, contact::FORMAT);
        let shades = passes.visibility.each_ref().map(|layout| {
            let shades = [(0, view(&soften.target)), (1, view(&touch))];
            bind(device, layout, &shades)
        });
        let [visibility, visibility_moved, visibility_plan] = shades;
        let contact = contact::inputs(device, &passes.contact, &depth, &facing);
        let rain = rain::inputs(device, &passes.rain, &depth, &exposures);
        let puddles = puddles::inputs(device, &passes.puddles, &depth, &facing, &images);
        let measure = images.each_ref().map(|image| {
            bind(
                device,
                &passes.measure.get_bind_group_layout(0),
                &[(0, view(image)), (1, BindingResource::Sampler(&filter))],
            )
        });
        let finish = [0, 1].map(|n| {
            bind(
                device,
                &passes.finish.get_bind_group_layout(0),
                &[
                    (0, view(&images[n])),
                    (1, BindingResource::Sampler(&filter)),
                    (3, view(&exposures[n])),
                    (4, clock.as_entire_binding()),
                    (5, view(&motion[n])),
                ],
            )
        });
        let adapt = [0, 1].map(|n| Step {
            inputs: bind(
                device,
                &passes.adapt.get_bind_group_layout(0),
                &[
                    (1, BindingResource::Sampler(&filter)),
                    (2, view(&meter)),
                    (3, view(&exposures[1 - n])),
                    (4, clock.as_entire_binding()),
                ],
            ),
            target: exposures[n].clone(),
        });
        let stretch = (sizes.image != sizes.window).then(|| {
            let target = make(sizes.image, screen);
            let inputs = bind(
                device,
                &passes.stretch.get_bind_group_layout(0),
                &[
                    (0, BindingResource::TextureView(&target)),
                    (1, BindingResource::Sampler(&filter)),
                ],
            );
            Step { target, inputs }
        });
        Self {
            sizes,
            stretch,
            watch: depth
                .each_ref()
                .map(|depth| engine.watch(device, depth, &owner)),
            color,
            motion,
            reel,
            visibility,
            visibility_moved,
            visibility_plan,
            deep,
            facing,
            owner,
            horizons,
            soften,
            measure,
            meter,
            adapt,
            finish,
            puddles,
            contact,
            touch,
            rain,
            turn: Cell::new(0),
            lens,
            clock,
        }
    }

    /// `elapsed` negativo adapta a exposição de uma vez.
    fn aim(
        &self,
        queue: &Queue,
        camera: &Camera,
        elapsed: f32,
        climate: [f32; 4],
        dazzle: f32,
        look: &Look,
    ) {
        let turn = camera.turn();
        let lens = [
            camera.lens(),
            turn.x_axis.to_array(),
            turn.y_axis.to_array(),
            turn.z_axis.to_array(),
        ];
        queue.write_buffer(&self.lens, 0, bytemuck::cast_slice(&lens));
        queue.write_buffer(
            &self.clock,
            0,
            bytemuck::cast_slice(&[elapsed, climate[0], climate[1], dazzle]),
        );
        queue.write_buffer(&self.clock, 16, bytemuck::bytes_of(&look.dial()));
    }
}

pub struct Renderer {
    pub device: Device,
    pub queue: Queue,
    /// Para abrir a placa outra vez, em `compile`.
    #[cfg(target_os = "macos")]
    instance: Instance,
    surface: Option<Surface<'static>>,
    offscreen: Option<Texture>,
    config: SurfaceConfiguration,
    quality: Quality,
    /// Parte de cada lado da imagem que a cena desenha.
    scale: f32,
    look: Look,
    /// O computador tem o MetalFX.
    pub metalfx: bool,
    targets: Targets,
    painters: Painters,
    groups: Groups,
    inputs: Vec<Input>,
    change: Option<Change>,
    details: Details,
    indirect: Indirect,
    /// Instante da última mudança no que está parado ainda não levada à luz indireta.
    rearranged: Option<f32>,
    /// Capturas isoladas esperam luz e exposição assentarem.
    settle: bool,
    drawn_at: Option<f32>,
    suspended: bool,
    geometry: Buffer,
    indices: Buffer,
    glazing: Glazing,
    sectors: Vec<crate::sectors::Sector>,
    visible: Vec<std::ops::Range<u32>>,
    camera_matrix: Mat4,
    actors: Remade,
    /// Refeito a cada quadro: a mochila acompanha a pose de alguém, e a mobília que
    /// muda de forma ainda não é modelo.
    carried: Remade,
    hands: Remade,
    /// O que se vai construir ou pôr, e ainda não está na cena.
    plan: Remade,
    weather: Weather,
    lamp: Option<Vec3>,
    torch: bool,
    time: f32,
    area: Area,
    gloom: Arc<Gloom>,
    suns: Suns,
    /// Não havia sol nem lua no quadro anterior.
    overcast: bool,
    room_shadow: TextureView,
    room_frame: Buffer,
    room_bind: BindGroup,
    room_light: Option<Mat4>,
    room_depth: RenderPipeline,
    beams: Beams,
    frame: Buffer,
    timer: Option<crate::gpu_timer::Timer>,
    writer: crate::capture::Writer,
    engine: Engine,
}

/// Malha refeita na CPU quando algo muda. A versão anterior diz de onde cada
/// vértice veio.
#[derive(Default)]
struct Remade {
    now: Option<(Buffer, u32)>,
    before: Option<(Buffer, u32)>,
    /// Refeita neste quadro.
    fresh: bool,
    /// Trechos dela que uma vista pode descartar.
    parts: Vec<crate::sectors::Sector>,
}

impl Remade {
    fn put(&mut self, device: &Device, queue: &Queue, mesh: &Mesh, name: &str) {
        std::mem::swap(&mut self.now, &mut self.before);
        upload(device, queue, &mut self.now, mesh, name);
        self.fresh = true;
    }

    fn count(&self) -> u32 {
        self.now.as_ref().map_or(0, |group| group.1)
    }

    /// Com outra contagem os vértices não se correspondem, e sobra o movimento
    /// da câmera.
    fn draw(&self, pass: &mut RenderPass<'_>) {
        let Some((now, count)) = self.now.as_ref().filter(|group| group.1 > 0) else {
            return;
        };
        let before = self.before.as_ref().filter(|_| self.fresh);
        let before = before.filter(|group| group.1 == *count);
        pass.set_vertex_buffer(0, now.slice(..));
        pass.set_vertex_buffer(1, before.map_or(now, |group| &group.0).slice(..));
        // O número da cópia diz ao contorno que isto pode sair do lugar.
        pass.draw(0..*count, 1..2);
    }

    /// Só os trechos que uma projeção paralela alcança, para um mapa do sol.
    fn draw_in(&self, pass: &mut RenderPass<'_>, matrix: Mat4) {
        let Some((now, _)) = self.now.as_ref().filter(|group| group.1 > 0) else {
            return;
        };
        pass.set_vertex_buffer(0, now.slice(..));
        pass.set_vertex_buffer(1, now.slice(..));
        for part in crate::sectors::visible(&self.parts, matrix) {
            pass.draw(part, 0..1);
        }
    }

    /// Onde os trechos caem nela.
    fn spots(&self, matrix: Mat4) -> impl Iterator<Item = Vec4> {
        self.parts.iter().map(move |part| part.spot(matrix))
    }
}

/// Vidros fora das malhas opacas. A mistura só fecha de trás para a frente,
/// então os triângulos são reordenados quando a câmera ou uma peça se move.
#[derive(Default)]
struct Glazing {
    panes: Vec<Vertex>,
    actors: Vec<Vertex>,
    carried: Vec<Vertex>,
    held: Vec<Vertex>,
    world: Option<(Buffer, u32)>,
    hands: Option<(Buffer, u32)>,
    sorted_for: Option<Mat4>,
}

impl Glazing {
    fn sort<'a>(groups: impl IntoIterator<Item = &'a [Vertex]>, view: Mat4) -> Mesh {
        let mut faces: Vec<_> = groups
            .into_iter()
            .flat_map(|g| g.as_chunks::<3>().0)
            .filter_map(|face| {
                let clip = face.map(|v| view * Vec3::from(v.pos).extend(1.));
                let outside = clip.iter().all(|p| p.w <= 0.)
                    || [Vec3::X, Vec3::NEG_X, Vec3::Y, Vec3::NEG_Y]
                        .iter()
                        .any(|side| clip.iter().all(|p| p.truncate().dot(*side) > p.w));
                (!outside).then(|| (clip.iter().map(|p| p.w).sum::<f32>(), face))
            })
            .collect();
        faces.sort_by(|a, b| b.0.total_cmp(&a.0));
        let sorted: Vec<Vertex> = faces.into_iter().flat_map(|(_, face)| *face).collect();
        sorted.into()
    }

    /// `kept` é o vidro de quem guarda o próprio.
    fn update(&mut self, device: &Device, queue: &Queue, view: Mat4, kept: &[&[Vertex]]) {
        // A mão se mexe com a câmera parada.
        let held = Self::sort([&self.held[..]], view);
        upload(device, queue, &mut self.hands, &held, "Vidro na mão");
        if self.sorted_for == Some(view) {
            return;
        }
        self.sorted_for = Some(view);
        let own = [&self.panes[..], &self.actors, &self.carried];
        let world = Self::sort(own.into_iter().chain(kept.iter().copied()), view);
        upload(device, queue, &mut self.world, &world, "Vidros");
    }
}

#[test]
fn glass_is_drawn_from_the_farthest_pane() {
    let mut mesh = Mesh::default();
    for z in [-1., -5., -3., 4.] {
        let p = Vec3::new(0., 0., z);
        mesh.tri(p - Vec3::X, p + Vec3::X, p + Vec3::Y, 0xffffff, 2.);
        mesh.tri(p - Vec3::X, p + Vec3::X, p + Vec3::Y, 0xffffff, 0.);
    }
    let glass = mesh.take_glass();
    assert_eq!((mesh.0.len(), glass.len()), (12, 12));
    let view = Camera {
        eye: Vec3::ZERO,
        ..Default::default()
    }
    .matrix(1600, 900);
    let sorted = Glazing::sort([&glass[..]], view);
    let depth: Vec<_> = sorted.0.iter().step_by(3).map(|v| v.pos[2]).collect();
    assert_eq!(depth, [-5., -3., -1.]);
}

/// Os campos de `Packed`.
pub const ATTRIBUTES: [VertexAttribute; 4] =
    vertex_attr_array![0=>Float32x3,1=>Snorm16x4,2=>Unorm8x4,3=>Float32x2];

fn light(device: &Device, text: Text<'_>) -> ShaderModule {
    let label = Some("light.wgsl");
    let source = joined(text, &[FILE, "light.wgsl"]);
    shader(device, ShaderModuleDescriptor { label, source })
}

fn pipeline(
    device: &Device,
    shader: &ShaderModule,
    format: Option<TextureFormat>,
    vertex: &'static str,
) -> RenderPipeline {
    let (vertex, fragment) = match vertex {
        "glass" => ("vertex", "glass"),
        "facing" => ("faced", "facing"),
        "unseen" | "phantom" => ("moved", vertex),
        _ => (vertex, "paint"),
    };
    let bias = match vertex {
        "depth" | "caster" => SUN_BIAS,
        "room" => LAMP_BIAS,
        _ => Default::default(),
    };
    let vertex = if vertex == "room" { "depth" } else { vertex };
    // O vidro deixa o movimento do que está atrás e marca o alfa. A prévia tem o seu, e para a
    // reconstrução ela é uma peça como as outras.
    let (colors, moves) = match fragment {
        "glass" => (ColorWrites::ALL, ColorWrites::empty()),
        "unseen" => (ColorWrites::empty(), ColorWrites::empty()),
        "phantom" => (ColorWrites::COLOR, ColorWrites::ALL),
        _ => (ColorWrites::ALL, ColorWrites::ALL),
    };
    let color = format.map(|format| ColorTargetState {
        blend: matches!(fragment, "glass" | "phantom")
            .then_some(BlendState::PREMULTIPLIED_ALPHA_BLENDING),
        write_mask: colors,
        ..format.into()
    });
    let beside = match format {
        Some(NORMAL) => OWNER.into(),
        _ => ColorTargetState {
            write_mask: moves,
            ..MOTION.into()
        },
    };
    let targets = [color, Some(beside)];
    let layout = |attributes| VertexBufferLayout {
        array_stride: size_of::<Packed>() as u64,
        step_mode: VertexStepMode::Vertex,
        attributes,
    };
    // A malha do quadro anterior, para o que é refeito a cada quadro.
    let buffers = [
        layout(&ATTRIBUTES),
        layout(&vertex_attr_array![4=>Float32x3]),
    ];
    let bare = VertexBufferLayout {
        array_stride: size_of::<[f32; 3]>() as u64,
        step_mode: VertexStepMode::Vertex,
        attributes: &ATTRIBUTES[..1],
    };
    device.create_render_pipeline(&RenderPipelineDescriptor {
        label: Some(vertex),
        layout: None,
        vertex: VertexState {
            module: shader,
            entry_point: Some(vertex),
            buffers: match vertex {
                "moved" => &buffers,
                "caster" => std::slice::from_ref(&bare),
                _ => &buffers[..1],
            },
            compilation_options: Default::default(),
        },
        fragment: format.is_some().then_some(FragmentState {
            module: shader,
            entry_point: Some(fragment),
            targets: &targets,
            compilation_options: Default::default(),
        }),
        primitive: PrimitiveState::default(),
        depth_stencil: Some(DepthStencilState {
            format: if format.is_some() { DEEP } else { DEPTH },
            // A cena vem depois do contorno, que já deixou a profundidade.
            depth_write_enabled: format != Some(HDR) || fragment == "unseen",
            depth_compare: if format == Some(HDR) && !matches!(fragment, "glass" | "unseen") {
                CompareFunction::Equal
            } else if format.is_some() {
                CompareFunction::Greater
            } else {
                CompareFunction::Less
            },
            stencil: if format == Some(NORMAL) {
                MARK
            } else {
                Default::default()
            },
            bias,
        }),
        multisample: Default::default(),
        multiview: None,
        cache: None,
    })
}

/// `nothing` é a profundidade de onde não há nada: 1 nos mapas de sombra e de
/// cobertura, 0 na câmera.
fn depth_target(view: &TextureView, nothing: f32) -> RenderPassDepthStencilAttachment<'_> {
    RenderPassDepthStencilAttachment {
        view,
        depth_ops: Some(Operations {
            load: LoadOp::Clear(nothing),
            store: StoreOp::Store,
        }),
        stencil_ops: None,
    }
}

/// Profundidade que um passo anterior já deixou pronta.
fn kept_depth(view: &TextureView) -> RenderPassDepthStencilAttachment<'_> {
    RenderPassDepthStencilAttachment {
        depth_ops: Some(Operations {
            load: LoadOp::Load,
            store: StoreOp::Store,
        }),
        ..depth_target(view, 0.)
    }
}

/// Quem pinta a cena e as superfícies da engine. A abertura e a troca de nível passam por
/// aqui, com os mesmos textos.
fn brushes(
    device: &Device,
    queue: &Queue,
    light: &ShaderModule,
    text: Text<'_>,
    screen: TextureFormat,
) -> (Painters, Surfaces) {
    let painters = Painters::new(device, light, text, screen);
    let groups = [0, 1].map(|group| painters.opaque.get_bind_group_layout(group));
    let source = [FILE, "light.wgsl", "engine/lit.wgsl"].map(text).concat();
    let own = [
        "geometry", "fade", "surface", "shading", "crafted", "resolve",
    ];
    let [geometry, fade, surface, shading, crafted, resolve] =
        &own.map(|part| text(&format!("engine/{part}.wgsl")));
    let light = Lighting {
        source: &source,
        groups: [&groups[0], &groups[1]],
    };
    let texts = Texts {
        geometry,
        fade,
        surface,
        shading,
        crafted,
        resolve,
    };
    (painters, Surfaces::new(device, queue, GOAL, light, texts))
}

/// Abre a placa. Todo Mac com Metal e toda GPU DX12 têm o que se pede: BC é o formato das
/// texturas, o desenho indireto deixa a engine juntar cópias, e o número do triângulo com o
/// estêncil deixa pintar o cenário por pixel. `timed` pede também o cronômetro, se houver.
async fn open(
    instance: &Instance,
    surface: Option<&Surface<'_>>,
    timed: bool,
) -> Result<(Adapter, Device, Queue)> {
    let adapter = instance
        .request_adapter(&RequestAdapterOptions {
            compatible_surface: surface,
            ..Default::default()
        })
        .await
        .map_err(|e| format!("Nenhuma placa de vídeo com Metal ou DirectX 12 respondeu.\n\n{e}"))?;
    let mut required_features = Features::TEXTURE_COMPRESSION_BC
        | Features::INDIRECT_FIRST_INSTANCE
        | Features::SHADER_PRIMITIVE_INDEX
        | Features::DEPTH32FLOAT_STENCIL8;
    if !adapter.features().contains(required_features) {
        let name = adapter.get_info().name;
        return Err(format!(
            "A placa de vídeo {name} não tem o que o jogo usa: texturas BC, desenho indireto, \
             número do triângulo e estêncil de 8 bits."
        )
        .into());
    }
    if timed {
        required_features |= adapter.features() & Features::TIMESTAMP_QUERY;
    }
    let (device, queue) = adapter
        .request_device(&DeviceDescriptor {
            required_features,
            ..Default::default()
        })
        .await
        .map_err(|e| format!("A placa de vídeo não abriu.\n\n{e}"))?;
    Ok((adapter, device, queue))
}

/// Pede ao macOS a prioridade do que alguém espera. Sem pedir, a linha fica abaixo de todo o
/// jogo.
#[cfg(target_os = "macos")]
fn hurry() {
    unsafe extern "C" {
        fn pthread_set_qos_class_self_np(class: u32, relative: i32) -> i32;
    }
    /// `QOS_CLASS_USER_INITIATED` de sys/qos.h.
    const INITIATED: u32 = 0x19;
    // SAFETY: só recebe números e só mexe na linha que a chama.
    unsafe { pthread_set_qos_class_self_np(INITIATED, 0) };
}

impl Renderer {
    /// Sem `window` a imagem só sai em foto, e nenhuma janela se cria. `scale` é a parte de
    /// cada lado da imagem que a cena desenha.
    pub async fn open(
        window: Option<SurfaceTarget<'static>>,
        [width, height]: [u32; 2],
        world: World,
        cast: &mut dyn Cast,
        (quality, scale): (Quality, f32),
    ) -> Result<Self> {
        let World {
            mut mesh,
            area,
            puddles,
            surfaces: folder,
            studio,
            measure,
            sculpture,
        } = world;
        let measured = measure != Measure::Nothing;
        let instance = Instance::new(&InstanceDescriptor {
            backends: Backends::METAL | Backends::DX12,
            // Os argumentos indiretos são os do nosso corte, dentro dos buffers por
            // construção. Conferi-los custa um passo de cálculo antes de cada passe.
            flags: InstanceFlags::default() - InstanceFlags::VALIDATION_INDIRECT_CALL,
            ..Default::default()
        });
        let surface = window
            .map(|target| instance.create_surface(target))
            .transpose()?;
        let timed = measure == Measure::Everything;
        let (adapter, device, queue) = open(&instance, surface.as_ref(), timed).await?;
        let info = adapter.get_info();
        eprintln!("{:?} · {}", info.backend, info.name);
        let timer = device
            .features()
            .contains(Features::TIMESTAMP_QUERY)
            .then(|| crate::gpu_timer::Timer::new(&device));
        let mut step = std::time::Instant::now();
        let mut opened = |what: &str| {
            if measured {
                eprintln!("medida abrir {what} {:.2} s", step.elapsed().as_secs_f32());
            }
            step = std::time::Instant::now();
        };
        let config = if let Some(surface) = &surface {
            let mut config = surface
                .get_default_config(&adapter, width.max(1), height.max(1))
                .ok_or("Superfície incompatível")?;
            config.format = surface
                .get_capabilities(&adapter)
                .formats
                .into_iter()
                .find(|f| {
                    matches!(
                        f,
                        TextureFormat::Bgra8UnormSrgb | TextureFormat::Rgba8UnormSrgb
                    )
                })
                .ok_or("Superfície sem RGBA ou BGRA sRGB")?;
            config
        } else {
            SurfaceConfiguration {
                usage: TextureUsages::RENDER_ATTACHMENT | TextureUsages::COPY_SRC,
                format: TextureFormat::Bgra8UnormSrgb,
                width: width.max(1),
                height: height.max(1),
                present_mode: PresentMode::Fifo,
                desired_maximum_frame_latency: 2,
                alpha_mode: CompositeAlphaMode::Opaque,
                view_formats: vec![],
            }
        };
        let text = quality.samples.over(&area, &baked);
        let light = light(&device, &text);
        // Com área aberta, cada quadro traz o seu.
        let sun = studio.map_or(Vec3::Y, |studio| studio.sun.normalize());
        let mut uniforms = Frame {
            sun: sun.extend(0.).to_array(),
            texels: SPANS.map(|span| texel(span, quality.sun_side)),
            repairs: puddles::slots(&puddles)?,
            ..Frame::zeroed()
        };
        if studio.is_some() {
            // A sala de prova é parada e cabe inteira no primeiro mapa.
            const SPAN: f32 = 4.5;
            let light = Mat4::orthographic_rh(-SPAN, SPAN, -SPAN, SPAN, 0.1, 20.)
                * Mat4::look_at_rh(sun * 10., Vec3::ZERO, Vec3::Y);
            uniforms.light = light.to_cols_array_2d();
            uniforms.cascades[0] = uniforms.light;
            uniforms.texels[0] = texel(SPAN, quality.sun_side);
        }
        uniforms.mode[0] = if studio.is_none() { 1. } else { 0. };
        uniforms.mode[1] = if sculpture { 1. } else { 0. };
        let frame = device.create_buffer_init(&util::BufferInitDescriptor {
            label: Some("Câmera e luz"),
            contents: bytemuck::bytes_of(&uniforms),
            usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
        });
        let pieces = Pieces::new(mesh.kits());
        opened("peças");
        let details = mesh.details();
        let panes = mesh.take_glass();
        let sectors = if studio.is_none() {
            crate::sectors::partition(&mut mesh, 8.)
        } else {
            Vec::new()
        };
        // O céu é uma cúpula longe de tudo e não recebe sombra.
        let ground = sectors.iter().filter_map(|sector| {
            let own = sector.vertices.start as usize..sector.vertices.end as usize;
            let solid = mesh.0[own].iter().filter(|vertex| vertex.metal < 3.5);
            solid
                .map(|vertex| Vec3::from(vertex.pos))
                .map(|p| [p, p])
                .reduce(|a, b| [a[0].min(b[0]), a[1].max(b[1])])
        });
        let ground: Vec<_> = ground.collect();
        let solid_count = mesh.0.len() as u32;
        opened("setores");
        let sky = crate::materials::dome(&folder).unwrap_or_default();
        let whole: Vec<_> = if let Some(studio) = studio {
            let faces = mesh.0.as_chunks::<3>().0.iter();
            let near = faces.filter(|t| t[0].pos[2] > studio.backdrop);
            near.flatten().copied().collect()
        } else {
            mesh.0.iter().copied().chain(pieces.shells()).collect()
        };
        let indirect = Indirect::new(&device, &queue, (&area, sky), &whole, &panes);
        drop(whole);
        opened("luz indireta");
        let points = mesh.0.iter().copied().chain(pieces.shells());
        let gloom = Arc::new(indirect.gloom(points.map(|vertex| vertex.pos.into())));
        let casters = studio
            .is_none()
            .then(|| Casters::new(&device, &mesh.0, &suns::cells(), &gloom));
        let lit = studio.is_none().then(|| {
            let maps = [[beams::DETAIL, 4.]];
            Casters::new(&device, &mesh.0, &maps, &Default::default())
        });
        // As vidraças entram no buffer fixo só para o mapa de cobertura, que
        // precisa saber que a chuva não atravessa a estufa.
        mesh.0.extend_from_slice(&panes);
        let count = mesh.0.len() as u32;
        let details = details::lay(&mut mesh, details);
        let (vertices, ordered) = mesh.indexed();
        drop(mesh);
        if measured {
            eprintln!(
                "medida malha indices={} vertices={} bytes={}",
                ordered.len(),
                vertices.len(),
                size_of_val(&ordered[..]) + size_of_val(&vertices[..])
            );
        }
        let indices = device.create_buffer_init(&util::BufferInitDescriptor {
            label: Some("Índices por setor"),
            contents: bytemuck::cast_slice(&ordered),
            usage: BufferUsages::INDEX,
        });
        drop(ordered);
        let geometry = device.create_buffer_init(&util::BufferInitDescriptor {
            label: Some("Geometria estática"),
            contents: bytemuck::cast_slice(&vertices),
            usage: BufferUsages::VERTEX,
        });
        drop(vertices);
        opened("quem faz sombra");
        let sampler = device.create_sampler(&SamplerDescriptor {
            compare: Some(CompareFunction::LessEqual),
            mag_filter: FilterMode::Linear,
            min_filter: FilterMode::Linear,
            ..Default::default()
        });
        #[cfg(target_os = "macos")]
        let metalfx = crate::metalfx::supported(&device);
        #[cfg(not(target_os = "macos"))]
        let metalfx = false;
        let room_depth = pipeline(&device, &light, None, "room");
        // Mapa ortogonal do que cobre a área.
        // Independe do sol e da câmera e não inclui o cubo do céu.
        let roof = texture(
            &device,
            Extent3d {
                width: if studio.is_none() { 2048 } else { 1 },
                height: if studio.is_none() { 1024 } else { 1 },
                depth_or_array_layers: 1,
            },
            DEPTH,
            TextureUsages::TEXTURE_BINDING,
        )
        .create_view(&Default::default());
        let mut encoder = device.create_command_encoder(&Default::default());
        if studio.is_none() {
            let cover = pipeline(&device, &light, None, "roof");
            let mut pass = encoder.begin_render_pass(&RenderPassDescriptor {
                depth_stencil_attachment: Some(depth_target(&roof, 1.)),
                ..Default::default()
            });
            pass.set_pipeline(&cover);
            pass.set_vertex_buffer(0, geometry.slice(..));
            pass.set_index_buffer(indices.slice(..), IndexFormat::Uint32);
            pass.draw_indexed(0..count, 0, 0..1);
        }
        let crate::materials::Library {
            colors: maps,
            normals,
            finishes,
            sky: dome,
            sampler: repeat,
        } = crate::materials::load(&device, &queue, &folder, quality.anisotropy)?;
        opened("texturas e sombreadores");
        let suns = Suns::new(
            &device,
            &light,
            &uniforms,
            (casters, ground),
            quality.sun_side,
        );
        if studio.is_some() {
            suns.prove(&mut encoder, |pass| {
                pass.set_vertex_buffer(0, geometry.slice(..));
                pass.set_index_buffer(indices.slice(..), IndexFormat::Uint32);
                pass.draw_indexed(0..solid_count, 0, 0..1);
            });
        }
        queue.submit([encoder.finish()]);
        let size = if studio.is_none() { 1024 } else { 1 };
        let room_shadow = texture(
            &device,
            Extent3d {
                width: size,
                height: size,
                depth_or_array_layers: 1,
            },
            DEPTH,
            TextureUsages::TEXTURE_BINDING,
        )
        .create_view(&Default::default());
        let side = quality.beam_side;
        let beams = Beams::new(&device, &light, &room_depth, &uniforms, lit, side);
        let room_frame = device.create_buffer_init(&util::BufferInitDescriptor {
            label: Some("Luz local"),
            contents: bytemuck::bytes_of(&uniforms),
            usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
        });
        let room_bind = device.create_bind_group(&BindGroupDescriptor {
            label: None,
            layout: &room_depth.get_bind_group_layout(0),
            entries: &[BindGroupEntry {
                binding: 0,
                resource: room_frame.as_entire_binding(),
            }],
        });
        let smooth_clamp = device.create_sampler(&SamplerDescriptor {
            label: Some("Sondas"),
            mag_filter: FilterMode::Linear,
            min_filter: FilterMode::Linear,
            mipmap_filter: FilterMode::Linear,
            ..Default::default()
        });
        let [red, green, blue] = indirect.volumes.clone();
        // Na ordem dos números de light.wgsl.
        let inputs = vec![
            Input::Buffer(frame.clone()),
            Input::View(suns.whole.clone()),
            Input::Sampler(sampler),
            Input::View(roof),
            Input::View(maps),
            Input::Sampler(repeat),
            Input::View(dome),
            Input::Sampler(smooth_clamp),
            Input::View(room_shadow.clone()),
            Input::View(normals),
            Input::View(finishes),
            Input::Buffer(indirect.slots.clone()),
            Input::View(indirect.plan.clone()),
            Input::View(red),
            Input::View(green),
            Input::View(blue),
            Input::View(indirect.mirrors.clone()),
            Input::Buffer(beams.uniforms.clone()),
            Input::View(beams.whole.clone()),
        ];
        let (painters, mut surfaces) = brushes(&device, &queue, &light, &text, config.format);
        surfaces.filter(&device, quality.anisotropy);
        let groups = Groups::new(&device, &painters, &inputs);
        let mut limits = Limits {
            textures: quality.textures,
            ..LIMITS
        };
        pieces.admit(&mut limits);
        cast.admit(&mut limits)?;
        if measured {
            eprintln!("medida reserva {limits:?}");
        }
        opened("passes");
        let mut engine = Engine::new(&device, limits, surfaces);
        opened("engine");
        cast.enter(&device, &queue, &mut engine)?;
        pieces.enter(&device, &queue, &mut engine, |p| gloom.holds(p))?;
        opened("modelos na placa");
        let targets = Targets::new(
            &device,
            &queue,
            Sizes::new([config.width, config.height], &quality, scale),
            config.format,
            &painters.passes,
            &engine,
        );
        let settle = surface.is_none() && !measured;
        let mut renderer = Self {
            #[cfg(target_os = "macos")]
            instance,
            surface,
            offscreen: None,
            device,
            queue,
            config,
            quality,
            scale,
            look: Look::default(),
            metalfx,
            targets,
            painters,
            groups,
            inputs,
            change: None,
            details: Details::new(details),
            indirect,
            rearranged: Some(f32::MIN),
            settle,
            drawn_at: None,
            suspended: width == 0 || height == 0,
            geometry,
            indices,
            glazing: Glazing {
                panes,
                ..Default::default()
            },
            sectors,
            visible: std::iter::once(0..solid_count).collect(),
            camera_matrix: Mat4::IDENTITY,
            actors: Remade::default(),
            carried: Remade::default(),
            hands: Remade::default(),
            plan: Remade::default(),
            weather: Weather::default(),
            lamp: None,
            torch: false,
            time: 0.,
            area,
            gloom,
            suns,
            overcast: true,
            room_shadow,
            room_frame,
            room_bind,
            room_light: None,
            room_depth,
            beams,
            frame,
            timer,
            writer: Default::default(),
            engine,
        };
        renderer.recover();
        Ok(renderer)
    }

    pub fn resize(&mut self, width: u32, height: u32) {
        self.suspended = width == 0 || height == 0;
        if !self.suspended {
            self.config.width = width;
            self.config.height = height;
            self.targets = Targets::new(
                &self.device,
                &self.queue,
                Sizes::new([width, height], &self.quality, self.scale),
                self.config.format,
                &self.painters.passes,
                &self.engine,
            );
            // Os alvos novos não têm exposição nem passado: o olho chega já adaptado.
            self.drawn_at = None;
            self.recover();
        }
    }

    /// Os lados do que a cena desenha e da imagem que se forma dela.
    pub fn sizes(&self) -> [[u32; 2]; 2] {
        [self.targets.sizes.scene, self.targets.sizes.image]
    }

    /// O acerto da imagem vale no quadro que vem.
    pub fn set_look(&mut self, look: Look) {
        self.look = look;
    }

    /// Sem ela a imagem pode sair rasgada, e a placa não espera a tela.
    pub fn set_vsync(&mut self, on: bool) {
        self.config.present_mode = if on {
            PresentMode::Fifo
        } else {
            PresentMode::AutoNoVsync
        };
        self.recover();
    }

    /// Leva a imagem à predefinição e à escala pedidas, com o mundo aberto, e diz se já
    /// chegou: chame a cada quadro. A escala muda na hora. O nível espera quem pinta com ele
    /// se compilar em outra linha, segundos na primeira vez, e até lá vale o de antes. Só
    /// `Quality::textures` e `Quality::anisotropy` esperam a próxima abertura.
    pub fn set_quality(&mut self, quality: Quality, scale: f32) -> bool {
        if self.quality != quality {
            let ready = |change: &mut Change| change.brushes.is_finished();
            let Some(change) = self.change.take_if(ready) else {
                if self.change.is_none() {
                    self.change = Some(self.compile(quality));
                }
                return false;
            };
            if change.quality != quality {
                return false;
            }
            let brushes = change.brushes.join();
            self.adopt(
                quality,
                brushes.unwrap_or_else(|panic| resume_unwind(panic)),
            );
        } else if self.scale == scale {
            return true;
        }
        self.scale = scale;
        self.resize(self.config.width, self.config.height);
        true
    }

    fn compile(&self, quality: Quality) -> Change {
        let (device, queue) = (self.device.clone(), self.queue.clone());
        let screen = self.config.format;
        let area = self.area;
        #[cfg(target_os = "macos")]
        let instance = self.instance.clone();
        let brushes = std::thread::spawn(move || {
            let text = quality.samples.over(&area, &baked);
            let compile = |device: &Device, queue: &Queue| {
                brushes(device, queue, &light(device, &text), &text, screen)
            };
            // No Metal o wgpu-hal 27 tranca a placa enquanto ela compila, e o quadro esperaria
            // para mandar os dados dele. Aberta outra vez, só esta linha espera, e o Metal
            // guarda o que compilou: na da partida tudo já sai pronto.
            #[cfg(target_os = "macos")]
            {
                hurry();
                if let Ok((_, device, queue)) = pollster::block_on(open(&instance, None, false)) {
                    compile(&device, &queue);
                }
            }
            compile(&device, &queue)
        });
        Change { quality, brushes }
    }

    /// Passa a `quality`, com quem pinta com ele já compilado.
    fn adopt(&mut self, quality: Quality, (painters, mut surfaces): (Painters, Surfaces)) {
        let before = std::mem::replace(&mut self.quality, quality);
        if before.sun_side != quality.sun_side {
            self.suns.resize(&self.device, quality.sun_side);
            self.inputs[SUN_MAPS] = Input::View(self.suns.whole.clone());
            self.queue.write_buffer(
                &self.frame,
                offset_of!(Frame, texels) as u64,
                bytemuck::bytes_of(&SPANS.map(|span| texel(span, quality.sun_side))),
            );
            // Como quando o sol volta: todos os mapas se refazem no quadro que vem.
            self.overcast = true;
        }
        if before.beam_side != quality.beam_side {
            self.beams.resize(&self.device, quality.beam_side);
            self.inputs[BEAM_MAPS] = Input::View(self.beams.whole.clone());
        }
        self.groups = Groups::new(&self.device, &painters, &self.inputs);
        self.painters = painters;
        surfaces.filter(&self.device, quality.anisotropy);
        self.engine.repaint(surfaces);
    }

    /// Refaz tudo que dá cor com outros textos, sem mexer na cidade. Se um deles não
    /// compila, nada muda e volta o que o compilador disse. É da ferramenta de estudo: a
    /// partida não a chama. Mapa de sombra, corte e pele ficam com o texto de quando abriu.
    pub async fn repaint(&mut self, text: Text<'_>) -> Result<()> {
        let device = &self.device;
        device.push_error_scope(ErrorFilter::Validation);
        let text = self.quality.samples.over(&self.area, text);
        let light = light(device, &text);
        let brushes = brushes(device, &self.queue, &light, &text, self.config.format);
        if let Some(error) = device.pop_error_scope().await {
            return Err(error.to_string().into());
        }
        self.adopt(self.quality, brushes);
        self.resize(self.config.width, self.config.height);
        Ok(())
    }

    pub fn recover(&mut self) {
        if !self.suspended {
            if let Some(surface) = &self.surface {
                surface.configure(&self.device, &self.config);
            } else {
                self.offscreen = Some(texture(
                    &self.device,
                    Extent3d {
                        width: self.config.width,
                        height: self.config.height,
                        depth_or_array_layers: 1,
                    },
                    self.config.format,
                    TextureUsages::COPY_SRC,
                ));
            }
        }
    }

    /// Ordem do quadro: profundidade e normal, oclusão, cor em HDR, reconstrução na
    /// resolução da tela e exposição.
    fn paint(&self, encoder: &mut CommandEncoder, targets: &Targets) {
        let turn = 1 - targets.turn.get();
        targets.turn.set(turn);
        self.outline(encoder, targets);
        for (name, pipeline, step) in [
            (
                "horizontes",
                &self.painters.passes.horizons,
                &targets.horizons[turn],
            ),
            ("suavizar", &self.painters.passes.soften, &targets.soften),
        ] {
            let time = self.timed(name);
            cover(encoder, pipeline, &step.inputs, &step.target, time);
        }
        puddles::draw(
            encoder,
            &self.painters.passes.contact,
            [&self.groups.contact, &targets.contact[turn]],
            &targets.touch,
            self.timed("contato"),
        );
        self.shade(encoder, targets);
        if self.weather.wet > 0. {
            puddles::draw(
                encoder,
                &self.painters.passes.puddles,
                [&self.groups.puddles, &targets.puddles[turn]],
                &targets.color,
                self.timed("poças"),
            );
        }
        let time = self.timed("reconstrução");
        targets
            .reel
            .rebuild(encoder, &self.painters.passes.temporal, turn, time);
        for (name, pipeline, inputs, target) in [
            (
                "medida",
                &self.painters.passes.measure,
                &targets.measure[turn],
                &targets.meter,
            ),
            (
                "exposição",
                &self.painters.passes.adapt,
                &targets.adapt[turn].inputs,
                &targets.adapt[turn].target,
            ),
        ] {
            let time = self.timed(name);
            cover(encoder, pipeline, inputs, target, time);
        }
    }

    /// Revela a última imagem pintada.
    fn finish(&self, encoder: &mut CommandEncoder, targets: &Targets, destination: &Texture) {
        let turn = targets.turn.get();
        let window = destination.create_view(&Default::default());
        let (goal, name) = match &targets.stretch {
            Some(step) => (&step.target, "revelação"),
            None => (&window, gpu_timer::LAST),
        };
        let time = self.timed(name);
        let finish = &self.painters.passes.finish;
        let mut pass = cover(encoder, finish, &targets.finish[turn], goal, time);
        if self.weather.rain > 0. {
            let inputs = [&self.groups.rain, &targets.rain[turn]];
            rain::draw(&mut pass, &self.painters.passes.rain, inputs);
        }
        drop(pass);
        if let Some(step) = &targets.stretch {
            let time = self.timed(gpu_timer::LAST);
            let stretch = &self.painters.passes.stretch;
            cover(encoder, stretch, &step.inputs, &window, time);
        }
    }

    /// Mira a câmera e o tremor do próximo `paint`.
    fn aim(&self, targets: &Targets, camera: &Camera, elapsed: f32, take: Take) -> Mat4 {
        targets.aim(
            &self.queue,
            camera,
            elapsed,
            self.light().climate,
            if self.torch {
                self.indirect.darkness(camera.eye)
            } else {
                0.
            },
            &self.look,
        );
        let (view, shot) = targets.reel.aim(&self.queue, camera, self.time, take);
        self.queue
            .write_buffer(&self.frame, 0, bytemuck::bytes_of(&view.to_cols_array()));
        self.queue.write_buffer(
            &self.frame,
            offset_of!(Frame, shot) as u64,
            bytemuck::bytes_of(&shot),
        );
        view
    }

    fn timed(&self, name: &'static str) -> Option<RenderPassTimestampWrites<'_>> {
        self.timer.as_ref()?.render(name)
    }

    /// Profundidade e normal de tudo que é opaco. A cor vem depois e só onde a
    /// profundidade é igual, uma vez por pixel. São dois passos: o segundo mostra do
    /// cenário instanciado o que a profundidade do primeiro provou estar à vista.
    fn outline(&self, encoder: &mut CommandEncoder, targets: &Targets) {
        let turn = targets.turn.get();
        let attachments = |load| {
            [&targets.facing[turn], &targets.owner].map(|view| {
                Some(RenderPassColorAttachment {
                    view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: Operations {
                        load,
                        store: StoreOp::Store,
                    },
                })
            })
        };
        let deep = |depth, stencil| RenderPassDepthStencilAttachment {
            view: &targets.deep[turn],
            depth_ops: Some(Operations {
                load: depth,
                store: StoreOp::Store,
            }),
            stencil_ops: Some(Operations {
                load: stencil,
                store: StoreOp::Store,
            }),
        };
        let mut pass = encoder.begin_render_pass(&RenderPassDescriptor {
            label: Some("Contorno"),
            color_attachments: &attachments(LoadOp::Clear(Color::TRANSPARENT)),
            timestamp_writes: self.timed(gpu_timer::FIRST),
            depth_stencil_attachment: Some(deep(LoadOp::Clear(0.), LoadOp::Clear(0))),
            ..Default::default()
        });
        self.outline_first(&mut pass, targets);
        drop(pass);
        let time = self.timer.as_ref().and_then(|t| t.compute("oclusão"));
        self.engine.occlude(encoder, &targets.watch[turn], time);
        let mut pass = encoder.begin_render_pass(&RenderPassDescriptor {
            label: Some("Contorno do que apareceu agora"),
            color_attachments: &attachments(LoadOp::Load),
            timestamp_writes: self.timed("contorno novo"),
            depth_stencil_attachment: Some(deep(LoadOp::Load, LoadOp::Load)),
            ..Default::default()
        });
        self.lit(&mut pass, targets);
        self.engine.draw_late(&mut pass);
    }

    fn outline_first(&self, pass: &mut RenderPass<'_>, targets: &Targets) {
        let size = targets.facing[0].texture().size();
        pass.set_pipeline(&self.painters.facing);
        pass.set_bind_group(0, &self.groups.facing, &[]);
        self.solid_ranges(pass, &self.visible);
        pass.set_pipeline(&self.painters.detail);
        pass.set_bind_group(0, &self.groups.detail, &[]);
        self.details.outline(pass);
        pass.set_pipeline(&self.painters.facing);
        pass.set_bind_group(0, &self.groups.facing, &[]);
        self.remade(pass);
        self.lit(pass, targets);
        self.engine.draw(pass, Stage::Outline, EYE);
        pass.set_pipeline(&self.painters.facing);
        pass.set_bind_group(0, &self.groups.facing, &[]);
        pass.set_viewport(0., 0., size.width as f32, size.height as f32, 1. - HELD, 1.);
        self.hands.draw(pass);
    }

    fn shade(&self, encoder: &mut CommandEncoder, targets: &Targets) {
        let turn = targets.turn.get();
        let size = targets.color.texture().size();
        let mut pass = encoder.begin_render_pass(&RenderPassDescriptor {
            label: Some("Cena"),
            color_attachments: &[&targets.color, &targets.motion[turn]].map(|view| {
                Some(RenderPassColorAttachment {
                    view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: Operations {
                        load: LoadOp::Clear(Color::TRANSPARENT),
                        store: StoreOp::Store,
                    },
                })
            }),
            timestamp_writes: self.timed("cena"),
            depth_stencil_attachment: Some(kept_depth(&targets.deep[turn])),
            ..Default::default()
        });
        pass.set_pipeline(&self.painters.opaque);
        self.lit(&mut pass, targets);
        self.solid_ranges(&mut pass, &self.visible);
        self.details.paint(&mut pass);
        pass.set_pipeline(&self.painters.moved);
        pass.set_bind_group(0, &self.groups.moved, &[]);
        // O molde do grupo 1 é o de `opaque`, e o wgpu só aceita o do próprio pipeline.
        pass.set_bind_group(1, &targets.visibility_moved, &[]);
        self.remade(&mut pass);
        self.lit(&mut pass, targets);
        self.engine.draw(&mut pass, Stage::Solid, EYE);
        self.engine.resolve(&mut pass, &targets.watch[turn]);
        // As mãos usam uma fatia própria da profundidade e nunca entram na parede.
        let depth_slice = |pass: &mut RenderPass<'_>, from| {
            pass.set_viewport(0., 0., size.width as f32, size.height as f32, from, 1.);
        };
        pass.set_pipeline(&self.painters.moved);
        pass.set_bind_group(0, &self.groups.moved, &[]);
        pass.set_bind_group(1, &targets.visibility_moved, &[]);
        depth_slice(&mut pass, 1. - HELD);
        self.hands.draw(&mut pass);
        depth_slice(&mut pass, 0.);
        self.lit(&mut pass, targets);
        self.engine.draw(&mut pass, Stage::Glass, EYE);
        pass.set_pipeline(&self.painters.glass);
        pass.set_bind_group(0, &self.groups.glass, &[]);
        for (slot, from) in [(&self.glazing.world, 0.), (&self.glazing.hands, 1. - HELD)] {
            if let Some((buf, count)) = slot {
                depth_slice(&mut pass, from);
                pass.set_vertex_buffer(0, buf.slice(..));
                pass.draw(0..*count, 0..1);
            }
        }
        if self.plan.count() > 0 {
            depth_slice(&mut pass, 0.);
            pass.set_bind_group(1, &targets.visibility_plan, &[]);
            for (painter, group) in self.painters.plan.iter().zip(&self.groups.plan) {
                pass.set_pipeline(painter);
                pass.set_bind_group(0, group, &[]);
                self.plan.draw(&mut pass);
            }
        }
    }

    /// Os dois grupos da luz, que a engine espera ligados.
    fn lit(&self, pass: &mut RenderPass<'_>, targets: &Targets) {
        pass.set_bind_group(0, &self.groups.opaque, &[]);
        pass.set_bind_group(1, &targets.visibility, &[]);
    }

    fn solid_ranges(&self, pass: &mut RenderPass<'_>, ranges: &[std::ops::Range<u32>]) {
        pass.set_vertex_buffer(0, self.geometry.slice(..));
        pass.set_index_buffer(self.indices.slice(..), IndexFormat::Uint32);
        for range in ranges {
            pass.draw_indexed(range.clone(), 0, 0..1);
        }
    }
    fn remade(&self, pass: &mut RenderPass<'_>) {
        for group in [&self.actors, &self.carried] {
            group.draw(pass);
        }
    }

    /// Abre o quadro de `time` e diz quantos segundos passaram.
    pub fn begin(&mut self, time: f32) -> f32 {
        let elapsed = (time - self.time).clamp(0., 0.1);
        self.time = time;
        for group in [
            &mut self.actors,
            &mut self.carried,
            &mut self.hands,
            &mut self.plan,
        ] {
            group.fresh = false;
        }
        elapsed
    }

    /// O que vai na mão de quem olha, na frente de tudo, ou nada.
    pub fn hold(&mut self, hands: Option<&mut Mesh>) {
        if let Some(mesh) = hands {
            self.glazing.held = mesh.take_glass();
            self.hands.put(&self.device, &self.queue, mesh, "Mãos");
        } else {
            self.hands = Remade::default();
            self.glazing.held.clear();
        }
    }

    /// Prepara e envia o que não depende da imagem da tela, depois de `begin`. `show` entrega
    /// os modelos à engine.
    pub fn arrange(&mut self, picture: Picture<'_>, show: impl FnOnce(&mut Engine)) {
        let Picture {
            camera,
            weather,
            lamp,
            mut lights,
            torch,
            carried,
            changed,
            nearest,
            rearranged,
            glass,
        } = picture;
        let time = self.time;
        (self.weather, self.lamp, self.torch) = (weather, lamp, torch);
        let view = camera.matrix(self.config.width, self.config.height);
        self.camera_matrix = view;
        self.visible = crate::sectors::visible(&self.sectors, view);
        self.details.aim(view, camera.eye, self.quality.detail);
        let sun = self.light().direction;
        self.queue.write_buffer(
            &self.frame,
            offset_of!(Frame, sun) as u64,
            bytemuck::cast_slice(&sun.extend(0.).to_array()),
        );
        self.queue.write_buffer(
            &self.frame,
            offset_of!(Frame, lamp) as u64,
            bytemuck::cast_slice(&lamp.map_or([0.; 4], |lamp| lamp.extend(1.).to_array())),
        );
        let unchanged = changed.is_none();
        // Uma projeção para a lâmpada próxima. O mapa é reutilizado enquanto a
        // geometria não muda.
        let room = lamp
            .filter(|lamp| lamp.distance_squared(camera.eye) < 144.)
            .map(|lamp| {
                Mat4::perspective_rh(148_f32.to_radians(), 1., 0.145, 9.)
                    * Mat4::look_at_rh(lamp, lamp + Vec3::NEG_Y, Vec3::Z)
            });
        let source_changed = room != self.room_light;
        if source_changed {
            self.room_light = room;
            let data = room.unwrap_or(Mat4::ZERO).to_cols_array();
            self.queue.write_buffer(
                &self.frame,
                offset_of!(Frame, local_light) as u64,
                bytemuck::cast_slice(&data),
            );
            self.queue.write_buffer(
                &self.room_frame,
                offset_of!(Frame, light) as u64,
                bytemuck::cast_slice(&data),
            );
        }
        if rearranged {
            self.rearranged = Some(time);
        }
        if glass {
            self.glazing.sorted_for = None;
        }
        let loose = carried.take_glass();
        if !(loose.is_empty() && self.glazing.carried.is_empty()) {
            self.glazing.carried = loose;
            self.glazing.sorted_for = None;
        }
        self.carried
            .put(&self.device, &self.queue, carried, "Refeito a cada quadro");
        self.carried.parts = crate::sectors::runs(carried, LOOSE);
        if let Some(Changed { actors, plan, fits }) = changed {
            self.glazing.actors = actors.take_glass();
            self.glazing.sorted_for = None;
            self.actors
                .put(&self.device, &self.queue, actors, "Refeito quando muda");
            self.actors.parts = crate::sectors::runs(actors, LOOSE);
            self.plan.put(&self.device, &self.queue, plan, "Prévia");
            self.queue.write_buffer(
                &self.frame,
                (offset_of!(Frame, mode) + 2 * size_of::<f32>()) as u64,
                bytemuck::bytes_of(&f32::from(u8::from(fits))),
            );
        }

        // Quem está vivo se mexe mesmo quando nada mudou na simulação, e a sombra
        // dele vai junto.
        let mut views = vec![View {
            matrix: view,
            ..Default::default()
        }];
        // Sob nuvem de chuva não há sol a tapar. Quando ele volta, os mapas de antes
        // já não servem.
        let overcast = self.light().direct == Vec3::ZERO;
        let woken = std::mem::replace(&mut self.overcast, overcast) && !overcast;
        let sight = Sight::new(camera, self.config.width, self.config.height);
        let mut due = if overcast {
            Vec::new()
        } else {
            let how = [!unchanged, self.settle || woken];
            let from = (&sight, sun);
            self.suns.plan(from, nearest, how, &self.engine, &mut views)
        };
        let room = room.filter(|_| source_changed || !unchanged || nearest < ROOM);
        let lamp = views.len();
        views.extend(room.map(|matrix| View {
            matrix,
            shadow: true,
            ..Default::default()
        }));

        let (beams, count) = self.beams.plan(
            &self.queue,
            &mut lights,
            &sight,
            &self.indirect,
            weather.daylight,
            &mut views,
        );
        self.queue.write_buffer(
            &self.frame,
            offset_of!(Frame, lights) as u64,
            bytemuck::bytes_of(&(count as f32)),
        );

        let [.., height] = camera.lens();
        let lens = Lens {
            eye: camera.eye,
            scale: self.targets.sizes.image[1] as f32 / height,
            slack: self.quality.slack,
            lawn: self.quality.lawn,
        };
        let moment = Moment {
            now: time,
            before: self.before(),
        };
        self.engine.begin(&self.queue, &views, lens, moment);
        show(&mut self.engine);
        let mut encoder = self.device.create_command_encoder(&Default::default());
        let stamps = self.timer.as_ref().and_then(|t| t.compute("pele e corte"));
        self.engine.prepare(&self.queue, &mut encoder, stamps);
        let loose = [&self.actors, &self.carried];
        self.suns.mark(&self.queue, &mut due, &self.engine, loose);
        for due in &due {
            self.draw_sun(&mut encoder, due);
        }
        for due in &beams {
            self.draw_beam(&mut encoder, due);
        }
        if let Some(projection) = room {
            let mut pass = encoder.begin_render_pass(&RenderPassDescriptor {
                label: Some("Mapa da lâmpada"),
                depth_stencil_attachment: Some(depth_target(&self.room_shadow, 1.)),
                timestamp_writes: self.timed("lâmpada"),
                ..Default::default()
            });
            pass.set_pipeline(&self.room_depth);
            pass.set_bind_group(0, &self.room_bind, &[]);
            self.solid_ranges(
                &mut pass,
                &crate::sectors::visible(&self.sectors, projection),
            );
            self.remade(&mut pass);
            self.engine.draw(&mut pass, Stage::Lamp, lamp);
        }
        self.queue.submit([encoder.finish()]);
    }

    /// Instante do quadro anterior, ou o deste se não há com que comparar: um
    /// salto do relógio é sono, viagem ou captura.
    fn before(&self) -> f32 {
        let near = |at: &f32| (0. ..1.5).contains(&(self.time - at));
        self.drawn_at.filter(near).unwrap_or(self.time)
    }

    /// A luz do céu e da lâmpada neste quadro.
    fn light(&self) -> indirect::Light {
        let fixed = self.weather.daylight < 0.;
        // A luz fixa das provas é um fim de tarde com o sol parado.
        let weather = if fixed {
            Weather {
                minute: 1030.,
                daylight: 0.92,
                ..self.weather
            }
        } else {
            self.weather
        };
        let sky = weather.sky();
        let [climate, direct, horizon] = sky.colors.map(Vec4::from);
        indirect::Light {
            direction: if fixed {
                self.weather.sky().direction
            } else {
                sky.direction
            },
            climate: climate.to_array(),
            // O sol baixo real perde azul, não a ponto de virar brasa. A cor da
            // tabela somada ao rebote da madeira cobria a cozinha de cobre.
            direct: direct.truncate().lerp(
                Vec3::splat(direct.truncate().dot(Vec3::new(0.2126, 0.7152, 0.0722))),
                0.38,
            ),
            // Do lado oposto ao sol o horizonte é pálido. A janela só mostra essa
            // faixa, e a cor cheia da tabela dourava cômodos sem sol nenhum.
            horizon: horizon.truncate().lerp(
                Vec3::new(0.93, 1., 1.1)
                    * horizon.truncate().dot(Vec3::new(0.2126, 0.7152, 0.0722)),
                0.5,
            ),
            lamp: self.lamp,
        }
    }

    /// O quadro que `draw_with` vai desenhar quer `Panes::shells`: algo parado mudou de lugar
    /// e já sossegou.
    pub fn wants_shells(&self) -> bool {
        let due = |at| self.settle || self.time - at > 0.25 || self.time < at;
        !self.suspended && self.rearranged.is_some_and(due)
    }

    /// Leva sol, lâmpada e o que está parado à luz indireta.
    fn relight(&mut self, eye: Vec3, elapsed: f32, shells: Option<Vec<Shell>>) {
        if shells.is_some() {
            self.rearranged = None;
        }
        let light = self.light();
        let air = [
            light.climate,
            light.direct.extend(0.).to_array(),
            light.horizon.extend(0.).to_array(),
        ];
        self.queue.write_buffer(
            &self.frame,
            offset_of!(Frame, climate) as u64,
            bytemuck::cast_slice(&air),
        );
        self.indirect.update(
            &self.queue,
            light,
            eye,
            shells,
            elapsed.max(0.),
            self.settle,
        );
    }

    /// Primeira superfície parada entre dois pontos, com a normal e a cor: onde o pé pisa, onde
    /// o corpo que cai encosta e onde o foco bate.
    pub fn touch(&self, from: Vec3, to: Vec3) -> Option<(Vec3, Vec3, Vec3)> {
        self.indirect.touch(from, to)
    }

    /// Onde o sol nunca entra.
    pub fn gloom(&self) -> Arc<Gloom> {
        self.gloom.clone()
    }

    /// Foto avulsa, sem sequência: tudo tem de estar pronto no mesmo quadro.
    pub fn settles(&self) -> bool {
        self.settle
    }

    /// Para levar e tirar modelos com o mundo aberto, entre `begin` e `arrange`.
    pub fn engine(&mut self) -> (&Device, &Queue, &mut Engine) {
        (&self.device, &self.queue, &mut self.engine)
    }

    pub fn finish_captures(&mut self) -> Result<()> {
        if let Some(timer) = self.timer.take() {
            timer.finish(&self.device, &self.queue)?;
        }
        self.writer.finish()
    }
    pub fn format(&self) -> TextureFormat {
        self.config.format
    }

    pub fn draw(&mut self, camera: &Camera, path: Option<&Path>) -> Result<bool> {
        self.draw_with(camera, path, Panes::default(), |_, _, _| {})
    }
    /// Mantém a resolução pedida mesmo quando o compositor arredonda a janela. Renderiza a cena na resolução final, sem reamostrar o PNG.
    pub fn capture_scene(
        &self,
        camera: &Camera,
        path: &Path,
        width: u32,
        height: u32,
    ) -> Result<()> {
        let config = SurfaceConfiguration {
            width,
            height,
            ..self.config.clone()
        };
        let targets = Targets::new(
            &self.device,
            &self.queue,
            Sizes::new([width, height], &self.quality, self.scale),
            config.format,
            &self.painters.passes,
            &self.engine,
        );
        let image = texture(
            &self.device,
            Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            config.format,
            TextureUsages::COPY_SRC,
        );
        self.gather(&targets, camera, -1.);
        let mut encoder = self.device.create_command_encoder(&Default::default());
        self.finish(&mut encoder, &targets, &image);
        let capture = Capture::copy(&self.device, &mut encoder, &image);
        self.queue.submit([encoder.finish()]);
        capture.save(&self.device, path)
    }

    /// Pinta a mesma cena parada até a imagem se formar, para uma foto avulsa.
    /// `elapsed` negativo adapta a exposição de uma vez.
    fn gather(&self, targets: &Targets, camera: &Camera, elapsed: f32) {
        for n in 0..FRAMES_OF_A_PHOTO {
            let (elapsed, take) = if n == 0 {
                (elapsed, Take::First)
            } else {
                (0., Take::Again)
            };
            let view = self.aim(targets, camera, elapsed, take);
            self.engine.aim(&self.queue, view);
            let mut encoder = self.device.create_command_encoder(&Default::default());
            self.paint(&mut encoder, targets);
            self.queue.submit(targets.reel.close(encoder));
        }
    }

    pub fn draw_with(
        &mut self,
        camera: &Camera,
        path: Option<&Path>,
        panes: Panes<'_>,
        mut overlay: impl FnMut(&Self, &mut CommandEncoder, &TextureView),
    ) -> Result<bool> {
        if self.suspended {
            return Ok(false);
        }
        // Salto no relógio é sono, viagem ou captura. O olho já chega adaptado.
        let gap = self.drawn_at.replace(self.time);
        let gap = gap.map_or(f32::INFINITY, |before| self.time - before);
        let elapsed = if !self.settle && (0. ..1.5).contains(&gap) {
            gap
        } else {
            -1.
        };
        self.relight(camera.eye, elapsed, panes.shells);
        let output = match self
            .surface
            .as_ref()
            .map(Surface::get_current_texture)
            .transpose()
        {
            Ok(t) => t,
            Err(SurfaceError::Lost | SurfaceError::Outdated) => {
                self.recover();
                return Ok(false);
            }
            Err(SurfaceError::Timeout) => return Ok(false),
            Err(e) => return Err(e.into()),
        };
        self.queue.write_buffer(
            &self.frame,
            offset_of!(Frame, eye) as u64,
            bytemuck::cast_slice(&camera.eye.extend(self.time).to_array()),
        );
        self.glazing
            .update(&self.device, &self.queue, self.camera_matrix, panes.glass);
        let cut = !(0. ..1.5).contains(&gap);
        // O roteiro sem janela só desenha os quadros que fotografa, e neles não há
        // passado recente para somar.
        let photo = (cut && self.settle) || (path.is_some() && !(0. ..0.2).contains(&gap));
        if photo {
            self.gather(&self.targets, camera, elapsed.min(0.));
        }
        let take = match (photo, cut) {
            (true, _) => Take::Again,
            (_, true) => Take::First,
            _ => Take::Next,
        };
        let mut encoder = self.device.create_command_encoder(&Default::default());
        let destination = output
            .as_ref()
            .map(|t| &t.texture)
            .or(self.offscreen.as_ref())
            .ok_or("Destino de desenho ausente")?;
        let view = self.aim(&self.targets, camera, elapsed, take);
        self.engine.aim(&self.queue, view);
        self.paint(&mut encoder, &self.targets);
        self.finish(&mut encoder, &self.targets, destination);
        if let Some(timer) = &mut self.timer {
            timer.collect(
                &mut encoder,
                self.visible.len()
                    + 1
                    + usize::from(self.actors.count() > 0)
                    + usize::from(self.carried.count() > 0)
                    + usize::from(self.glazing.world.is_some())
                    + usize::from(self.glazing.hands.is_some())
                    + usize::from(self.hands.count() > 0)
                    + 2 * usize::from(self.plan.count() > 0)
                    + usize::from(self.weather.rain > 0.),
            );
        }
        overlay(
            self,
            &mut encoder,
            &destination.create_view(&Default::default()),
        );
        // A superfície Metal/DX12 pode não oferecer COPY_SRC. Revela de novo.
        let capture = path.map(|path| {
            if output.is_none() {
                return (Capture::copy(&self.device, &mut encoder, destination), path);
            }
            let image = texture(
                &self.device,
                destination.size(),
                self.config.format,
                TextureUsages::COPY_SRC,
            );
            self.finish(&mut encoder, &self.targets, &image);
            overlay(self, &mut encoder, &image.create_view(&Default::default()));
            (Capture::copy(&self.device, &mut encoder, &image), path)
        });
        self.queue.submit(self.targets.reel.close(encoder));
        if let Some(output) = output {
            let suboptimal = output.suboptimal;
            output.present();
            if suboptimal {
                self.recover();
            }
        }
        if let Some((capture, path)) = capture {
            if self.sectors.is_empty() {
                capture.save(&self.device, path)?;
            } else {
                self.writer.submit(capture, self.device.clone(), path)?;
            }
        }
        Ok(true)
    }
}

// Reutiliza a alocação entre quadros e só cresce ao atravessar um limite de capacidade.
fn upload(
    device: &Device,
    queue: &Queue,
    slot: &mut Option<(Buffer, u32)>,
    mesh: &Mesh,
    name: &str,
) {
    let Some(size) = BufferSize::new((mesh.0.len() * size_of::<Packed>()) as u64) else {
        if let Some((_, count)) = slot {
            *count = 0;
        }
        return;
    };
    if slot.as_ref().is_none_or(|(b, _)| b.size() < size.get()) {
        *slot = Some((
            device.create_buffer(&BufferDescriptor {
                label: Some(name),
                size: size.get().next_power_of_two(),
                usage: BufferUsages::VERTEX | BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            0,
        ));
    }
    let (buffer, count) = slot.as_mut().unwrap();
    // Direto na memória que a placa copia, sem uma lista no meio.
    let mut view = queue
        .write_buffer_with(buffer, 0, size)
        .expect("o buffer foi feito para caber");
    let places = view.as_chunks_mut::<{ size_of::<Packed>() }>().0;
    for (place, vertex) in places.iter_mut().zip(&mesh.0) {
        *place = bytemuck::cast(Packed::from(vertex));
    }
    *count = mesh.0.len() as u32;
}

/// Acima do teto o wgpu recusa o buffer, e o jogo não abre em máquina nenhuma.
#[cfg(feature = "checks")]
pub fn fits_in_its_buffer(mut mesh: Mesh) {
    let (vertices, indices) = mesh.indexed();
    let (mut owners, mut counted) = (std::collections::BTreeMap::new(), 0);
    for (face, origin) in indices.as_chunks::<3>().0.iter().zip(mesh.origins()) {
        let end = counted.max(face.iter().max().unwrap() + 1);
        let file = origin.map_or("sem autor", |line| line.file());
        *owners.entry(file).or_insert(0) += end - counted;
        counted = end;
    }
    assert_eq!(counted as usize, vertices.len());
    let mut owners: Vec<_> = owners.into_iter().collect();
    owners.sort_by_key(|(_, count)| std::cmp::Reverse(*count));
    // Daqui em diante, na ordem de `Renderer::open`, que é a que vai à placa.
    let details = mesh.details();
    let panes = mesh.take_glass();
    crate::sectors::partition(&mut mesh, 8.);
    mesh.0.extend(panes);
    details::lay(&mut mesh, details);
    let count = mesh.indexed().0.len();
    let limit = wgpu::Limits::default().max_buffer_size as usize / size_of::<Packed>();
    let largest: String = owners[..5]
        .iter()
        .map(|(file, count)| format!("\n{count:9} {file}"))
        .collect();
    let report = format!(
        "o mundo parado tem {count} vértices, {:.0}% dos {limit} que cabem no buffer. Os \
         cinco maiores donos:{largest}\nPeça repetida vai em `Mesh::repeat`, que não ocupa \
         este buffer.",
        count as f32 / limit as f32 * 100.
    );
    println!("{report}");
    assert!(count * 10 <= limit * 9, "{report}");
}

/// Lê a pasta, para um sombreador novo não ficar de fora. Palavra reservada ou
/// tipo errado aparece aqui, sem abrir o jogo.
#[test]
fn every_shader_validates() {
    use wgpu::naga::{
        front::wgsl,
        valid::{Capabilities, ValidationFlags, Validator},
    };
    let folder = concat!(env!("CARGO_MANIFEST_DIR"), "/src");
    let level = Quality::ULTRA.samples.over(&Area::default(), &baked)(FILE);
    let mut checked = 0;
    for file in std::fs::read_dir(folder).unwrap() {
        let path = file.unwrap().path();
        if path.extension().is_none_or(|e| e != "wgsl") {
            continue;
        }
        let source = &format!("{level}{}", std::fs::read_to_string(&path).unwrap());
        let name = path.display();
        let module = wgsl::parse_str(source)
            .unwrap_or_else(|e| panic!("{name}\n{}", e.emit_to_string(source)));
        // Cubos em matriz existem em todo Metal e DX12 que o jogo aceita.
        Validator::new(ValidationFlags::all(), Capabilities::CUBE_ARRAY_TEXTURES)
            .validate(&module)
            .unwrap_or_else(|e| panic!("{name}\n{}", e.emit_to_string(source)));
        checked += 1;
    }
    assert!(checked >= 3);
}

/// `engine::shader` dispensa a conta de voltas que pararia um laço errado. Todo laço
/// do que passa por ela tem de ser `for (var i = …; i < …; i++)`, sem mexer em `i`.
#[test]
fn loops_end_by_construction() {
    let sources = [
        include_str!("light.wgsl"),
        include_str!("occlusion.wgsl"),
        include_str!("post.wgsl"),
        include_str!("engine/geometry.wgsl"),
        include_str!("engine/fade.wgsl"),
        include_str!("engine/surface.wgsl"),
        include_str!("engine/shading.wgsl"),
        include_str!("engine/crafted.wgsl"),
        include_str!("engine/resolve.wgsl"),
        include_str!("engine/lit.wgsl"),
        include_str!("engine/skin.wgsl"),
        include_str!("gpu/puddles.wgsl"),
        include_str!("gpu/contact.wgsl"),
        include_str!("gpu/details.wgsl"),
        include_str!("gpu/rain.wgsl"),
    ];
    let mut checked = 0;
    for source in sources {
        let code: String = source
            .lines()
            .flat_map(|line| [line.split("//").next().unwrap_or_default(), " "])
            .collect();
        let named = |c: char| c.is_alphanumeric() || c == '_';
        let words = || code.split(|c| !named(c));
        assert!(words().all(|word| word != "while" && word != "loop"));
        let loops = words().filter(|word| *word == "for").count();
        let tight: String = code.split_whitespace().collect();
        let mut found = 0;
        for (at, _) in tight.match_indices("for(var") {
            let (head, rest) = tight[at + 7..].split_once('{').unwrap();
            let [start, end, step] = head.split(';').collect::<Vec<_>>()[..] else {
                panic!("{head}");
            };
            let (i, _) = start.split_once('=').unwrap();
            assert!(end.starts_with(&format!("{i}<")), "{head}");
            assert_eq!(step, format!("{i}++)"));
            let mut depth = 1;
            let body = rest.split_inclusive(['{', '}']).take_while(|part| {
                let open = depth > 0;
                depth += if part.ends_with('{') { 1 } else { -1 };
                open
            });
            let body: String = body.collect();
            for (at, _) in body.match_indices(i) {
                let after = &body[at + i.len()..];
                let own = !body[..at].ends_with(named) && !after.starts_with(named);
                let kept = after.starts_with("==")
                    || !after.starts_with(['=', '+', '-', '*'])
                    || !after[1..].starts_with(['=', '+', '-']) && !after.starts_with('=');
                assert!(!own || kept, "{i} muda em {body}");
            }
            found += 1;
        }
        assert_eq!(found, loops);
        checked += found;
    }
    assert!(checked > 10);
}
