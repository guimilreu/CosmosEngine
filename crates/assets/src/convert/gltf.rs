//! Leitor de glTF e GLB, para cenário e para gente.

use super::{
    ConvertError, Draft, Finish, Gloss, Scene,
    image::Image,
    scene::{bone, capture, flip, joint_frame, mirrors, normal_matrix, plain_names, skeleton},
};
use crate::{Credit, Material, Surface};
use cosmos_animation::{NO_PARENT, Transform};
use glam::{Affine3A, Mat4, Quat, Vec2, Vec3};
use gltf::{
    Document, Node, Semantic,
    accessor::Dimensions,
    animation::{Interpolation, util::ReadOutputs},
    buffer,
    image::{Data, Format, Source},
    json::{Value, deserialize::from_str},
    material::AlphaMode,
    mesh::Mode,
    texture,
};
use std::{
    collections::{BTreeSet, HashMap, HashSet},
    path::Path,
};

#[derive(Clone, Debug)]
pub struct Options {
    /// Metros por unidade do arquivo. O formato manda usar metros, mas os
    /// modelos da internet vêm em centímetros sem avisar.
    pub unit: f32,
    /// Giro em Y, em radianos, que leva a frente do modelo para -Z.
    pub turn: f32,
    /// Peças de cenário que se movem, por trecho do nome: porta, roda, capô.
    pub joints: Vec<String>,
    /// Materiais que ficam de fora, por trecho do nome: marcas, placas.
    pub drop: Vec<String>,
    /// Cada raiz da cena é um modelo à parte: bibliotecas trazem variações da
    /// mesma planta lado a lado. Não vale junto com `joints`.
    pub split: bool,
    /// Maior lado de textura.
    pub texture: usize,
    /// Amostras por segundo dos movimentos.
    pub rate: f32,
    /// Lê só o esqueleto e os movimentos.
    pub motion_only: bool,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            unit: 1.,
            turn: std::f32::consts::PI,
            joints: Vec::new(),
            drop: Vec::new(),
            split: false,
            texture: 2048,
            rate: 30.,
            motion_only: false,
        }
    }
}

type Buffers = [buffer::Data];

pub fn read(path: &Path, options: &Options) -> Result<Scene, ConvertError> {
    // A biblioteca entra em pânico quando o arquivo declara para um atributo um
    // tipo que o formato não prevê.
    std::panic::catch_unwind(|| parse(path, options)).unwrap_or_else(|_| {
        let name = path.display();
        Err(ConvertError::new(format!("{name}: dados fora do formato")))
    })
}

fn parse(path: &Path, options: &Options) -> Result<Scene, ConvertError> {
    let name = path.display();
    let fail = |e: gltf::Error| ConvertError::new(format!("{name}: {e}"));
    let gltf::Gltf { document, blob } = gltf::Gltf::open(path).map_err(fail)?;
    let base = path.parent();
    confined(&document)?;
    let buffers = gltf::import_buffers(&document, base, blob).map_err(fail)?;
    sound(&document, &buffers)?;

    let mut scene = Scene::default();
    scene.credits.extend(credit(&document));
    Tree::new(&document, &buffers).fill(&mut scene, options)?;
    if scene.meshes.is_empty() && scene.motions.is_empty() {
        return Err(ConvertError::new(format!("{name}: nada para converter")));
    }
    let used: BTreeSet<usize> = scene
        .meshes
        .iter()
        .flat_map(|mesh| mesh.parts.iter().map(|part| part.0))
        .collect();
    let mut shelf = Shelf {
        base,
        buffers: &buffers,
        limit: options.texture,
        found: HashMap::new(),
        images: Vec::new(),
    };
    for (i, material) in document.materials().enumerate() {
        let mut own = Finish::default();
        if used.contains(&i) {
            own = finish(&material, &mut shelf, &mut scene.notes)?;
            if solid(&own, &shelf.images) {
                own.material.surface = Surface::Opaque;
            }
        }
        scene.materials.push(own);
    }
    // Primitiva sem material usa o padrão do formato, que fica por último.
    scene.materials.push(Finish::default());
    scene.images = shelf.images;
    Ok(scene)
}

/// Um arquivo de terceiros só pode citar arquivos da própria pasta.
fn confined(document: &Document) -> Result<(), ConvertError> {
    let buffers = document.buffers().filter_map(|b| match b.source() {
        buffer::Source::Uri(uri) => Some(uri),
        buffer::Source::Bin => None,
    });
    let images = document.images().filter_map(|i| match i.source() {
        Source::Uri { uri, .. } => Some(uri),
        Source::View { .. } => None,
    });
    for uri in buffers.chain(images) {
        if !uri.starts_with("data:") && !stays_inside(uri) {
            return Err(ConvertError::new(format!(
                "referência para fora da pasta do modelo: {uri}"
            )));
        }
    }
    Ok(())
}

fn stays_inside(uri: &str) -> bool {
    let mut plain = uri.to_lowercase();
    for (code, char) in [("%2e", "."), ("%2f", "/"), ("%5c", "/"), ("%3a", ":")] {
        plain = plain.replace(code, char);
    }
    let plain = plain.replace('\\', "/");
    !plain.starts_with('/') && !plain.contains(':') && !plain.split('/').any(|part| part == "..")
}

/// A biblioteca confia nos tamanhos que o arquivo declara. Aqui se confere que
/// cada um cabe no que veio de fato.
fn sound(document: &Document, buffers: &Buffers) -> Result<(), ConvertError> {
    let fits = |ok: bool| match ok {
        true => Ok(()),
        false => Err(ConvertError::new("arquivo cortado ou com tamanhos falsos")),
    };
    for view in document.views() {
        let whole = buffers.get(view.buffer().index()).map_or(0, |b| b.0.len());
        let end = view.offset().checked_add(view.length());
        fits(end.is_some_and(|end| end <= whole))?;
    }
    for accessor in document.accessors() {
        fits(accessor.sparse().is_none())?;
        let Some(view) = accessor.view() else {
            continue;
        };
        let stride = view.stride().unwrap_or(accessor.size());
        let end = (accessor.count().saturating_sub(1))
            .checked_mul(stride)
            .and_then(|bytes| bytes.checked_add(accessor.offset() + accessor.size()));
        fits(end.is_some_and(|end| end <= view.length()))?;
    }
    for skin in document.skins() {
        if let Some(matrices) = skin.inverse_bind_matrices() {
            fits(matrices.dimensions() == Dimensions::Mat4)?;
            fits(matrices.count() >= skin.joints().count())?;
        }
    }
    Ok(())
}

/// O Sketchfab guarda autoria e licença nos dados livres do arquivo.
fn credit(document: &Document) -> Option<Credit> {
    let asset = &document.as_json().asset;
    let extras: Value = from_str(asset.extras.as_ref()?.get()).ok()?;
    let text = |key: &str| {
        let value = extras.get(key).and_then(Value::as_str);
        value.unwrap_or_default().chars().take(300).collect()
    };
    let credit = Credit {
        title: text("title"),
        author: text("author"),
        source: text("source"),
        license: text("license"),
    };
    (credit != Credit::default()).then_some(credit)
}

/// Imagens já reduzidas. As dos corpos têm 8192 pixels de lado: abrir todas
/// antes de reduzir ocuparia mais de um gigabyte.
struct Shelf<'a> {
    base: Option<&'a Path>,
    buffers: &'a Buffers,
    limit: usize,
    /// De que foi feita cada imagem. Dois materiais com a mesma receita dividem
    /// a textura em vez de gravá-la duas vezes.
    found: HashMap<String, usize>,
    images: Vec<Image>,
}

impl Shelf<'_> {
    fn keep(
        &mut self,
        recipe: String,
        make: impl FnOnce(&Self) -> Result<Image, ConvertError>,
    ) -> Result<usize, ConvertError> {
        if let Some(&index) = self.found.get(&recipe) {
            return Ok(index);
        }
        let image = make(self)?;
        self.images.push(image);
        self.found.insert(recipe, self.images.len() - 1);
        Ok(self.images.len() - 1)
    }

    /// `light` diz que é cor, e que a média tem de ser em luz linear.
    fn find(&mut self, texture: texture::Texture, light: bool) -> Result<usize, ConvertError> {
        let source = texture.source();
        // O mesmo arquivo pode aparecer com dois nomes.
        let place = match source.source() {
            Source::Uri { uri, .. } => uri.to_string(),
            Source::View { view, .. } => format!("trecho {}", view.index()),
        };
        self.keep(format!("{place} {light}"), |shelf| {
            let name = match (source.name(), source.source()) {
                (Some(name), _) => name.to_string(),
                (None, Source::Uri { uri, .. }) if !uri.starts_with("data:") => uri.to_string(),
                _ => format!("imagem {}", source.index()),
            };
            let data = Data::from_source(source.source(), shelf.base, shelf.buffers)
                .map_err(|e| ConvertError::new(format!("{name}: {e}")))?;
            Ok(pixels(name, data)?.fitted(shelf.limit, light))
        })
    }
}

fn pixels(name: String, data: Data) -> Result<Image, ConvertError> {
    let bytes = &data.pixels;
    let each = |size: usize, texel: fn(&[u8]) -> [u8; 4]| -> Vec<[u8; 4]> {
        bytes.chunks_exact(size).map(texel).collect()
    };
    // De 16 bits fica o byte alto.
    let pixels = match data.format {
        Format::R8 => each(1, |p| [p[0], p[0], p[0], 255]),
        Format::R8G8 => each(2, |p| [p[0], p[0], p[0], p[1]]),
        Format::R8G8B8 => each(3, |p| [p[0], p[1], p[2], 255]),
        Format::R8G8B8A8 => each(4, |p| [p[0], p[1], p[2], p[3]]),
        Format::R16 => each(2, |p| [p[1], p[1], p[1], 255]),
        Format::R16G16B16 => each(6, |p| [p[1], p[3], p[5], 255]),
        Format::R16G16B16A16 => each(8, |p| [p[1], p[3], p[5], p[7]]),
        other => {
            return Err(ConvertError::new(format!(
                "{name}: formato de imagem {other:?} sem suporte"
            )));
        }
    };
    Image::new(name, data.width as usize, data.height as usize, pixels)
}

/// Conjunto de UV e a transformação que o arquivo aplica nele.
#[derive(Clone, Copy, PartialEq)]
struct Layout {
    set: u32,
    offset: [f32; 2],
    angle: f32,
    scale: [f32; 2],
}

impl Layout {
    const PLAIN: Self = Self {
        set: 0,
        offset: [0.; 2],
        angle: 0.,
        scale: [1.; 2],
    };

    fn of(info: &texture::Info) -> Self {
        let set = info.tex_coord();
        info.texture_transform()
            .map_or(Self { set, ..Self::PLAIN }, |t| Self {
                set: t.tex_coord().unwrap_or(set),
                offset: t.offset(),
                angle: t.rotation(),
                scale: t.scale(),
            })
    }

    /// Os vértices guardam uma UV só, a da cor.
    fn main(material: &gltf::Material) -> Self {
        let color = material.pbr_metallic_roughness().base_color_texture();
        let old = || material.pbr_specular_glossiness()?.diffuse_texture();
        color.or_else(old).map_or(Self::PLAIN, |t| Self::of(&t))
    }

    fn apply(&self, uv: [f32; 2]) -> Vec2 {
        let (sin, cos) = self.angle.sin_cos();
        let v = Vec2::from(uv) * Vec2::from(self.scale);
        Vec2::from(self.offset) + Vec2::new(cos * v.x + sin * v.y, cos * v.y - sin * v.x)
    }
}

fn finish(
    source: &gltf::Material,
    shelf: &mut Shelf,
    notes: &mut Vec<String>,
) -> Result<Finish, ConvertError> {
    let pbr = source.pbr_metallic_roughness();
    let strength = source.emissive_strength().unwrap_or(1.);
    let name = source.name().unwrap_or_default().to_string();
    let main = Layout::main(source);
    let mut out = Finish {
        material: Material {
            surface: match source.alpha_mode() {
                AlphaMode::Opaque => Surface::Opaque,
                AlphaMode::Mask => Surface::Cutout,
                AlphaMode::Blend => Surface::Blend,
            },
            double_sided: source.double_sided(),
            color: pbr.base_color_factor(),
            emission: source.emissive_factor().map(|v| v * strength),
            roughness: pbr.roughness_factor(),
            metalness: pbr.metallic_factor(),
            cutoff: source.alpha_cutoff().unwrap_or(0.5),
            name: name.clone(),
            ..Default::default()
        },
        ..Default::default()
    };
    if let Some(normal) = source.normal_texture() {
        if normal.tex_coord() == main.set {
            out.material.relief = normal.scale();
            out.normal = Some(shelf.find(normal.texture(), false)?);
        } else {
            notes.push(format!("{name}: normal em outro conjunto de UV, ignorada"));
        }
    }
    if let Some(emission) = source.emissive_texture() {
        out.emission = Some(shelf.find(emission.texture(), true)?);
    }

    if let Some(old) = source.pbr_specular_glossiness() {
        out.material.color = old.diffuse_factor();
        if let Some(color) = old.diffuse_texture() {
            out.albedo = Some(shelf.find(color.texture(), true)?);
        }
        // Brilho vira aspereza. Metal não existe nesse modelo antigo.
        let shine = old.glossiness_factor();
        out.material.metalness = 0.;
        out.material.roughness = 1. - shine;
        if let Some(gloss) = old.specular_glossiness_texture() {
            let gloss = shelf.find(gloss.texture(), false)?;
            let rough = shelf.keep(format!("brilho {gloss} {shine}"), |shelf| {
                let mut image = shelf.images[gloss].clone();
                for texel in &mut image.pixels {
                    let rough = 255. - f32::from(texel[3]) * shine;
                    *texel = [255, rough as u8, 0, 255];
                }
                Ok(image)
            })?;
            out.material.roughness = 1.;
            out.gloss = Gloss::Orm(rough);
        }
        return Ok(out);
    }

    if let Some(color) = pbr.base_color_texture() {
        out.albedo = Some(shelf.find(color.texture(), true)?);
    }
    let mut rough = None;
    if let Some(info) = pbr.metallic_roughness_texture() {
        let index = shelf.find(info.texture(), false)?;
        if Layout::of(&info) == main {
            rough = Some(index);
        } else {
            // Grão repetido em outra escala, como o da pintura de um carro: não
            // cabe na mesma UV, e dele fica a média.
            let pixels = &shelf.images[index].pixels;
            let mean = |c: usize| {
                let sum: u64 = pixels.iter().map(|p| u64::from(p[c])).sum();
                sum as f32 / (255. * pixels.len() as f32)
            };
            out.material.roughness *= mean(1);
            out.material.metalness *= mean(2);
            notes.push(format!("{name}: acabamento em outra escala virou a média"));
        }
    }
    let mut shade = None;
    if let Some(occlusion) = source.occlusion_texture() {
        if occlusion.tex_coord() == main.set {
            shade = Some(shelf.find(occlusion.texture(), false)?);
        } else {
            notes.push(format!("{name}: oclusão em outro conjunto de UV, ignorada"));
        }
    }
    out.gloss = match (rough, shade) {
        (None, None) => Gloss::None,
        (Some(rough), Some(shade)) if rough == shade => Gloss::Orm(rough),
        // Sem oclusão declarada, o vermelho da aspereza não quer dizer nada.
        (rough, shade) => {
            let recipe = format!("acabamento {rough:?} {shade:?}");
            Gloss::Orm(shelf.keep(recipe, |shelf| {
                let base = &shelf.images[rough.or(shade).unwrap_or(0)];
                let (width, height) = (base.width, base.height);
                let part = |index: Option<usize>| {
                    index.map(|i| shelf.images[i].clone().resized(width, height, false).pixels)
                };
                let (rough, shade) = (part(rough), part(shade));
                let pixels = (0..width * height)
                    .map(|i| {
                        let shade = shade.as_ref().map_or(255, |p| p[i][0]);
                        let [_, g, b, _] = rough.as_ref().map_or([255; 4], |p| p[i]);
                        [shade, g, b, 255]
                    })
                    .collect();
                Ok(Image {
                    name: format!("{} (acabamento)", base.name),
                    width,
                    height,
                    pixels,
                })
            })?)
        }
    };
    Ok(out)
}

/// Material declarado transparente em que nada é: a folha já vem recortada na
/// malha. Tratado como opaco, a placa descarta cedo o que está escondido.
fn solid(finish: &Finish, images: &[Image]) -> bool {
    let image = finish.albedo.map(|i| &images[i].pixels);
    let clearest = image.and_then(|pixels| pixels.iter().map(|p| p[3]).min());
    let alpha = f32::from(clearest.unwrap_or(255)) / 255. * finish.material.color[3];
    match finish.material.surface {
        Surface::Cutout => alpha >= finish.material.cutoff,
        Surface::Blend => alpha >= 1.,
        _ => false,
    }
}

/// Junta já convertida: nó de origem, índice do pai e lugar em repouso.
struct Joint {
    /// `None` é a base de um objeto, que segura o que não se move.
    node: Option<usize>,
    name: String,
    parent: u16,
    rest: Transform,
}

/// Pele com a matriz que leva o vértice, em pose de ligação, para o jogo.
struct Binding {
    nodes: Vec<usize>,
    space: Affine3A,
}

struct Tree<'a> {
    document: &'a Document,
    buffers: &'a Buffers,
    /// Nós na ordem em que os pais vêm antes.
    order: Vec<usize>,
    parents: Vec<Option<usize>>,
}

impl<'a> Tree<'a> {
    fn new(document: &'a Document, buffers: &'a Buffers) -> Self {
        let count = document.nodes().len();
        let (mut order, mut parents) = (Vec::new(), vec![None; count]);
        let mut seen = vec![false; count];
        let roots = document
            .default_scene()
            .or_else(|| document.scenes().next())
            .map(|scene| scene.nodes().collect::<Vec<_>>())
            .unwrap_or_default();
        let mut stack: Vec<Node> = roots.into_iter().rev().collect();
        while let Some(node) = stack.pop() {
            let index = node.index();
            // Árvore com ciclo ou nó com dois pais é inválida no formato.
            if std::mem::replace(&mut seen[index], true) {
                continue;
            }
            order.push(index);
            let children: Vec<Node> = node.children().collect();
            for child in children.into_iter().rev() {
                if !seen[child.index()] {
                    parents[child.index()] = Some(index);
                    stack.push(child);
                }
            }
        }
        Self {
            document,
            buffers,
            order,
            parents,
        }
    }

    fn node(&self, index: usize) -> Node<'a> {
        // Índices vêm do próprio documento.
        self.document.nodes().nth(index).expect("nó do documento")
    }

    fn name(&self, index: usize) -> String {
        let name = self.node(index).name();
        name.map_or(format!("nó {index}"), String::from)
    }

    fn data(&self, buffer: gltf::Buffer) -> Option<&'a [u8]> {
        self.buffers.get(buffer.index()).map(|data| &data.0[..])
    }

    /// Matriz de cada nó na cena, com as locais dadas por `local`.
    fn world(&self, local: impl Fn(usize) -> Affine3A) -> Vec<Affine3A> {
        let mut world = vec![Affine3A::IDENTITY; self.parents.len()];
        for &node in &self.order {
            let parent = self.parents[node].map_or(Affine3A::IDENTITY, |p| world[p]);
            world[node] = parent * local(node);
        }
        world
    }

    fn fill(&self, scene: &mut Scene, options: &Options) -> Result<(), ConvertError> {
        let place = Affine3A::from_scale_rotation_translation(
            Vec3::splat(options.unit),
            Quat::from_rotation_y(options.turn),
            Vec3::ZERO,
        );
        let rest: Vec<Affine3A> = self
            .document
            .nodes()
            .map(|node| Affine3A::from_mat4(Mat4::from_cols_array_2d(&node.transform().matrix())))
            .collect();
        let world: Vec<Affine3A> = self
            .world(|node| rest[node])
            .into_iter()
            .map(|matrix| place * matrix)
            .collect();
        if !world.iter().all(|matrix| matrix.is_finite()) {
            return Err(ConvertError::new("nó com matriz inválida"));
        }

        let (joints, bindings) = if self.document.skins().len() > 0 {
            self.body(&world)?
        } else {
            (self.pieces(&world, &options.joints), Vec::new())
        };
        if !options.motion_only {
            self.meshes(scene, &world, &joints, &bindings, options)?;
        }
        if joints.is_empty() {
            return Ok(());
        }
        let names = joints.iter().map(|j| j.name.clone()).collect();
        let parents = joints.iter().map(|j| j.parent).collect();
        let model: Vec<Transform> = joints.iter().map(|j| j.rest).collect();
        let bones = skeleton(names, parents, &model)?;
        let still: Vec<_> = self
            .document
            .nodes()
            .map(|node| node.transform().decomposed())
            .collect();
        for (i, animation) in self.document.animations().enumerate() {
            let name = animation
                .name()
                .map_or(format!("movimento {i}"), String::from);
            let (tracks, duration) = self.tracks(&name, &animation)?;
            let motion = capture(name, &bones, duration, options.rate, |seconds| {
                let world = self.world(|node| {
                    let (shift, turn, scale) = still[node];
                    let own = tracks.get(&node);
                    let vector = |track: Option<&Track>, still: [f32; 3]| {
                        let at = track.and_then(|t| t.at(seconds, false));
                        at.map_or(still.into(), |v| Vec3::new(v[0], v[1], v[2]))
                    };
                    let turn = own
                        .and_then(|o| o.turn.as_ref()?.at(seconds, true))
                        .unwrap_or(turn);
                    Affine3A::from_scale_rotation_translation(
                        vector(own.and_then(|o| o.scale.as_ref()), scale),
                        Quat::from_array(turn).normalize(),
                        vector(own.and_then(|o| o.shift.as_ref()), shift),
                    )
                });
                joints
                    .iter()
                    .map(|joint| match joint.node {
                        Some(node) => bone(place * world[node]),
                        None => Some(Transform::IDENTITY),
                    })
                    .collect()
            })?;
            scene.motions.push(motion);
        }
        scene.skeleton = Some(bones);
        Ok(())
    }

    /// Juntas de um corpo: as que puxam a pele e as que as sustentam. Pontas
    /// sem peso ficam de fora, porque a matriz de ligação delas costuma ser
    /// lixo e cada junta custa em todo quadro.
    fn body(&self, world: &[Affine3A]) -> Result<(Vec<Joint>, Vec<Binding>), ConvertError> {
        let mut matrices: HashMap<usize, Affine3A> = HashMap::new();
        let mut bindings = Vec::new();
        let mut wanted = HashSet::new();
        for skin in self.document.skins() {
            let nodes: Vec<usize> = skin.joints().map(|node| node.index()).collect();
            let reader = skin.reader(|b| self.data(b));
            let inverse: Vec<Affine3A> = match reader.read_inverse_bind_matrices() {
                Some(list) => list
                    .map(|m| Affine3A::from_mat4(Mat4::from_cols_array_2d(&m)))
                    .collect(),
                None => vec![Affine3A::IDENTITY; nodes.len()],
            };
            if inverse
                .iter()
                .any(|m| m.matrix3.determinant().abs() < 1e-12)
            {
                return Err(ConvertError::new("pele com matriz de ligação inválida"));
            }
            let mut used = vec![false; nodes.len()];
            for index in &self.order {
                let node = self.node(*index);
                if node.skin().map(|s| s.index()) == Some(skin.index()) {
                    self.weighted(&node, &mut used)?;
                }
            }
            let space = bind_space(world, &nodes, &inverse, &used, &self.order)
                .ok_or_else(|| ConvertError::new("pele sem nenhuma junta com peso"))?;
            for (slot, &node) in nodes.iter().enumerate() {
                if used[slot] {
                    wanted.insert(node);
                    let mut up = self.parents[node];
                    while let Some(node) = up {
                        if nodes.contains(&node) {
                            wanted.insert(node);
                        }
                        up = self.parents[node];
                    }
                }
                matrices
                    .entry(node)
                    .or_insert_with(|| space * inverse[slot].inverse());
            }
            // Raiz que o Sketchfab acrescenta por cima da de verdade.
            if let Some(slot) = nodes.iter().position(|&n| self.name(n) == "_rootJoint")
                && !used[slot]
            {
                wanted.remove(&nodes[slot]);
            }
            bindings.push(Binding { nodes, space });
        }

        let chosen: Vec<usize> = self
            .order
            .iter()
            .copied()
            .filter(|node| wanted.contains(node))
            .collect();
        let sketchfab = self.document.as_json().asset.generator.as_ref();
        let numbered = sketchfab.is_some_and(|g| g.starts_with("Sketchfab"));
        let names = plain_names(chosen.iter().map(|&n| self.name(n)).collect(), numbered);
        let mut joints: Vec<Joint> = Vec::new();
        for (node, name) in chosen.into_iter().zip(names) {
            let rest = bone(matrices[&node]).ok_or_else(|| {
                ConvertError::new(format!("junta {name}: escala desigual ou espelhada"))
            })?;
            let parent = self.above(node, &joints).map_or(NO_PARENT, |j| j as u16);
            joints.push(Joint {
                node: Some(node),
                name,
                parent,
                rest,
            });
        }
        Ok((joints, bindings))
    }

    /// Marca as juntas da pele que têm algum peso nas malhas do nó.
    fn weighted(&self, node: &Node, used: &mut [bool]) -> Result<(), ConvertError> {
        for primitive in node.mesh().iter().flat_map(|mesh| mesh.primitives()) {
            let reader = primitive.reader(|b| self.data(b));
            for set in 0..4 {
                let (Some(joints), Some(weights)) =
                    (reader.read_joints(set), reader.read_weights(set))
                else {
                    break;
                };
                for (joints, weights) in joints.into_u16().zip(weights.into_f32()) {
                    for (joint, weight) in joints.into_iter().zip(weights) {
                        if weight > 0. {
                            let slot = used.get_mut(usize::from(joint));
                            *slot.ok_or_else(|| {
                                ConvertError::new("peso em junta que não existe")
                            })? = true;
                        }
                    }
                }
            }
        }
        Ok(())
    }

    /// Juntas de um objeto: a base e as peças pedidas pelo nome.
    fn pieces(&self, world: &[Affine3A], words: &[String]) -> Vec<Joint> {
        let mut joints = Vec::new();
        if words.is_empty() {
            return joints;
        }
        joints.push(Joint {
            node: None,
            name: "base".into(),
            parent: NO_PARENT,
            rest: Transform::IDENTITY,
        });
        for &node in &self.order {
            let name = self.name(node);
            let chosen = words.iter().any(|word| name.contains(word.as_str()));
            if !chosen || self.owner(node, &joints) != 0 {
                continue;
            }
            let copies = joints.iter().filter(|j| j.name.starts_with(&name)).count();
            joints.push(Joint {
                node: Some(node),
                name: match copies {
                    0 => name,
                    copies => format!("{name} {}", copies + 1),
                },
                parent: 0,
                rest: joint_frame(world[node]),
            });
        }
        joints
    }

    /// Junta que carrega um nó de objeto. Acessórios soltos seguem a peça de
    /// que levam o nome: "Trunk_door_Trim" abre com "Trunk_door".
    fn owner(&self, node: usize, joints: &[Joint]) -> usize {
        let own = joints.iter().position(|j| j.node == Some(node));
        if let Some(joint) = own.or_else(|| self.above(node, joints)) {
            return joint;
        }
        let mut up = Some(node);
        while let Some(node) = up {
            let name = self.name(node);
            let piece = joints.iter().skip(1).position(|j| {
                let rest = name.strip_prefix(j.name.as_str());
                rest.is_some_and(|rest| rest.starts_with('_'))
            });
            if let Some(joint) = piece {
                return joint + 1;
            }
            up = self.parents[node];
        }
        0
    }

    /// Junta mais próxima acima de um nó.
    fn above(&self, node: usize, joints: &[Joint]) -> Option<usize> {
        let mut up = self.parents[node];
        while let Some(node) = up {
            if let Some(joint) = joints.iter().position(|j| j.node == Some(node)) {
                return Some(joint);
            }
            up = self.parents[node];
        }
        None
    }

    /// Uma malha com tudo, ou uma por raiz da cena em `split`.
    fn meshes(
        &self,
        scene: &mut Scene,
        world: &[Affine3A],
        joints: &[Joint],
        bindings: &[Binding],
        options: &Options,
    ) -> Result<(), ConvertError> {
        let split = options.split && joints.is_empty();
        let mut shift = Affine3A::IDENTITY;
        let mut drafts: Vec<Draft> = Vec::new();
        for &index in &self.order {
            let node = self.node(index);
            if self.parents[index].is_none() && (split || drafts.is_empty()) {
                drafts.push(Draft {
                    name: self.name(index),
                    ..Default::default()
                });
                if split {
                    // Cada variação volta para a própria origem.
                    let at = world[index].translation;
                    shift = Affine3A::from_translation(-Vec3::from(at));
                }
            }
            let (Some(mesh), Some(draft)) = (node.mesh(), drafts.last_mut()) else {
                continue;
            };
            // Paleta da malha para cada junta que o nó usa.
            let mut slot = |joint: usize| {
                let found = draft.palette.iter().position(|p| usize::from(p.0) == joint);
                found.unwrap_or_else(|| {
                    let inverse = joints[joint].rest.affine().inverse();
                    draft.palette.push((joint as u16, inverse));
                    draft.palette.len() - 1
                }) as u16
            };
            let (matrix, slots) = match node.skin() {
                Some(skin) => {
                    let Binding { nodes, space } = &bindings[skin.index()];
                    let find = |node: &usize| joints.iter().position(|j| j.node == Some(*node));
                    let slots = nodes.iter().map(|n| find(n).map(&mut slot)).collect();
                    (*space, slots)
                }
                None if joints.is_empty() => (shift * world[index], Vec::new()),
                None => (world[index], vec![Some(slot(self.owner(index, joints)))]),
            };
            for primitive in mesh.primitives() {
                let material = primitive.material();
                let names = [material.name(), node.name()].map(Option::unwrap_or_default);
                let dropped = |word: &String| names.iter().any(|name| name.contains(word.as_str()));
                if !options.drop.iter().any(dropped) {
                    self.primitive(draft, &primitive, matrix, &slots)?;
                }
            }
        }
        drafts.retain(|draft| !draft.parts.is_empty());
        scene.meshes = drafts;
        Ok(())
    }

    /// `slots` traduz a junta da pele para a paleta da malha. Com uma só e sem
    /// pesos no arquivo, a peça é rígida. Vazio é cenário.
    fn primitive(
        &self,
        draft: &mut Draft,
        primitive: &gltf::Primitive,
        matrix: Affine3A,
        slots: &[Option<u16>],
    ) -> Result<(), ConvertError> {
        if primitive.mode() != Mode::Triangles {
            return Ok(());
        }
        let name = draft.name.clone();
        let broken = |what: &str| ConvertError::new(format!("malha {name}: {what}"));
        if primitive.get(&Semantic::Normals).is_none() {
            return Err(broken("parte sem normais"));
        }
        let reader = primitive.reader(|b| self.data(b));
        let (Some(positions), Some(normals)) = (reader.read_positions(), reader.read_normals())
        else {
            return Err(broken("parte sem posições ou normais legíveis"));
        };
        let first = draft.positions.len();
        draft
            .positions
            .extend(positions.map(|p| matrix.transform_point3(p.into())));
        let count = draft.positions.len() - first;
        let turn = normal_matrix(matrix);
        draft
            .normals
            .extend(normals.map(|n| (turn * Vec3::from(n)).normalize_or(Vec3::Y)));
        let layout = Layout::main(&primitive.material());
        match reader.read_tex_coords(layout.set) {
            Some(uvs) => draft.uvs.extend(uvs.into_f32().map(|uv| layout.apply(uv))),
            None => draft.uvs.resize(first + count, Vec2::ZERO),
        }
        match reader.read_colors(0) {
            Some(colors) => draft.colors.extend(colors.into_rgba_u8()),
            None => draft.colors.resize(first + count, [255; 4]),
        }
        if !slots.is_empty() {
            let mut weights: Vec<Vec<(u16, f32)>> = vec![Vec::new(); count];
            for set in 0..4 {
                let (Some(joints), Some(values)) =
                    (reader.read_joints(set), reader.read_weights(set))
                else {
                    break;
                };
                let pairs = joints.into_u16().zip(values.into_f32());
                for (own, (joints, values)) in weights.iter_mut().zip(pairs) {
                    for (joint, weight) in joints.into_iter().zip(values) {
                        if weight > 0. {
                            let slot = slots.get(usize::from(joint)).copied().flatten();
                            own.push((
                                slot.ok_or_else(|| broken("peso em junta de fora"))?,
                                weight,
                            ));
                        }
                    }
                }
            }
            let held = slots.iter().flatten().next().copied();
            let held = held.ok_or_else(|| broken("pele sem juntas"))?;
            for own in &mut weights {
                if own.is_empty() {
                    own.push((held, 1.));
                }
            }
            draft.weights.extend(weights);
        }
        let lengths = [draft.normals.len(), draft.uvs.len(), draft.colors.len()];
        if lengths.iter().any(|&length| length != first + count) {
            return Err(broken("fluxos de vértice com tamanhos diferentes"));
        }

        let mut indices: Vec<u32> = match reader.read_indices() {
            Some(list) => list.into_u32().collect(),
            None => (0..count as u32).collect(),
        };
        if indices.iter().any(|&i| i as usize >= count) {
            return Err(broken("índice fora da malha"));
        }
        indices.truncate(indices.len() / 3 * 3);
        if mirrors(matrix) {
            flip(&mut indices);
        }
        indices.iter_mut().for_each(|i| *i += first as u32);
        // Sem material vale o padrão, que `read` põe depois dos do arquivo.
        let last = self.document.materials().len();
        let material = primitive.material().index().unwrap_or(last);
        match draft.parts.iter_mut().find(|part| part.0 == material) {
            Some(part) => part.1.extend(indices),
            None => draft.parts.push((material, indices)),
        }
        Ok(())
    }

    fn tracks(
        &self,
        name: &str,
        animation: &gltf::Animation,
    ) -> Result<(HashMap<usize, Tracks>, f32), ConvertError> {
        let mut tracks: HashMap<usize, Tracks> = HashMap::new();
        let mut duration = 0_f32;
        for channel in animation.channels() {
            let reader = channel.reader(|b| self.data(b));
            let (Some(times), Some(values)) = (reader.read_inputs(), reader.read_outputs()) else {
                continue;
            };
            let times: Vec<f32> = times.collect();
            let ordered = times.windows(2).all(|w| w[0] <= w[1]);
            if times.is_empty() || !ordered || !times.iter().all(|t| t.is_finite()) {
                return Err(ConvertError::new(format!("{name}: tempos fora de ordem")));
            }
            duration = duration.max(times[times.len() - 1]);
            let kind = channel.sampler().interpolation();
            let own = tracks.entry(channel.target().node().index()).or_default();
            let vector = |v: [f32; 3]| [v[0], v[1], v[2], 0.];
            let track = |values| {
                Some(Track {
                    kind,
                    times,
                    values,
                })
            };
            match values {
                ReadOutputs::Translations(list) => own.shift = track(list.map(vector).collect()),
                ReadOutputs::Rotations(list) => own.turn = track(list.into_f32().collect()),
                ReadOutputs::Scales(list) => own.scale = track(list.map(vector).collect()),
                ReadOutputs::MorphTargetWeights(_) => {}
            }
        }
        Ok((tracks, duration))
    }
}

/// Matriz do espaço da pele para o jogo. Em um arquivo parado na pose de
/// ligação todas as juntas com peso dão a mesma. Em um que abre no meio de um
/// movimento alguma discorda, mesmo que o tronco inteiro desça junto, e vale a
/// junta mais alta, que ele não move.
fn bind_space(
    world: &[Affine3A],
    nodes: &[usize],
    inverse: &[Affine3A],
    used: &[bool],
    order: &[usize],
) -> Option<Affine3A> {
    let of = |slot: usize| world[nodes[slot]] * inverse[slot];
    let mut weighted = (0..nodes.len()).filter(|&i| used[i]).map(of);
    let first = weighted.next()?;
    let near = |other: Affine3A| {
        let size = first.matrix3.x_axis.length();
        let turn = (first.matrix3.x_axis - other.matrix3.x_axis).length()
            + (first.matrix3.y_axis - other.matrix3.y_axis).length();
        turn < 0.02 * size && (first.translation - other.translation).length() < 0.01
    };
    if weighted.all(near) {
        return Some(first);
    }
    let top = order
        .iter()
        .find_map(|node| nodes.iter().position(|n| n == node));
    top.map(of)
}

#[derive(Default)]
struct Tracks {
    shift: Option<Track>,
    turn: Option<Track>,
    scale: Option<Track>,
}

struct Track {
    kind: Interpolation,
    times: Vec<f32>,
    values: Vec<[f32; 4]>,
}

impl Track {
    fn at(&self, seconds: f32, rotation: bool) -> Option<[f32; 4]> {
        let next = self.times.partition_point(|&t| t <= seconds);
        let from = next.saturating_sub(1);
        let to = next.min(self.times.len() - 1);
        let span = self.times[to] - self.times[from];
        let t = if span > 0. {
            ((seconds - self.times[from]) / span).clamp(0., 1.)
        } else {
            0.
        };
        // Na cúbica cada chave traz tangente de entrada, valor e de saída.
        let cubic = self.kind == Interpolation::CubicSpline;
        let value = |key: usize, part: usize| {
            let index = if cubic { key * 3 + part } else { key };
            self.values.get(index).copied()
        };
        let (a, b) = (value(from, 1)?, value(to, 1)?);
        Some(match self.kind {
            Interpolation::Step => a,
            Interpolation::CubicSpline => {
                let (out, into) = (value(from, 2)?, value(to, 0)?);
                let (t2, t3) = (t * t, t * t * t);
                [0, 1, 2, 3].map(|c| {
                    a[c] * (2. * t3 - 3. * t2 + 1.)
                        + out[c] * span * (t3 - 2. * t2 + t)
                        + b[c] * (3. * t2 - 2. * t3)
                        + into[c] * span * (t3 - t2)
                })
            }
            Interpolation::Linear if rotation => {
                Quat::from_array(a).slerp(Quat::from_array(b), t).to_array()
            }
            Interpolation::Linear => [0, 1, 2, 3].map(|c| a[c] + (b[c] - a[c]) * t),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_model_cannot_reach_outside_its_folder() {
        for uri in ["a.png", "texturas/pele 1.png", "a..b.png", "x%20y.bin"] {
            assert!(stays_inside(uri), "{uri}");
        }
        for uri in [
            "../a.png",
            "a/../../b.png",
            "%2e%2E/a.png",
            "..%2fa.png",
            "..\\a.png",
            "%5c%5Cservidor/a.png",
            "/etc/passwd",
            "file:///etc/passwd",
            "file%3a///etc/passwd",
            "http://exemplo/a.png",
            "C:\\a.png",
        ] {
            assert!(!stays_inside(uri), "{uri}");
        }
    }

    #[test]
    fn keys_interpolate_the_way_the_file_asks() {
        let track = |kind, values: Vec<[f32; 4]>| Track {
            kind,
            times: vec![1., 3.],
            values,
        };
        let v = |x: f32| [x, 0., 0., 0.];
        let step = track(Interpolation::Step, vec![v(2.), v(6.)]);
        assert_eq!(step.at(2.9, false), Some(v(2.)));
        let line = track(Interpolation::Linear, vec![v(2.), v(6.)]);
        assert_eq!(line.at(2., false), Some(v(4.)));
        // Fora do intervalo vale a ponta.
        assert_eq!(line.at(0., false), Some(v(2.)));
        assert_eq!(line.at(9., false), Some(v(6.)));
        // Hermite com tangentes nulas passa no meio em 1/2; com tangente de
        // saída 3 soma 3·2·(1/8).
        let flat = [v(0.), v(2.), v(0.), v(0.), v(6.), v(0.)];
        let cubic = track(Interpolation::CubicSpline, flat.to_vec());
        assert!((cubic.at(2., false).unwrap()[0] - 4.).abs() < 1e-6);
        let steep = [v(0.), v(2.), v(3.), v(0.), v(6.), v(0.)];
        let cubic = track(Interpolation::CubicSpline, steep.to_vec());
        assert!((cubic.at(2., false).unwrap()[0] - 4.75).abs() < 1e-6);
        // Lista de valores mais curta que a de tempos não derruba nada.
        assert_eq!(
            track(Interpolation::Linear, vec![v(2.)]).at(2., false),
            None
        );
    }
}
