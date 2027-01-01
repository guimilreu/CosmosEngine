//! Único ponto que conhece a biblioteca de leitura de FBX.

use super::{
    ConvertError, Draft, Finish, Gloss, Scene,
    image::Image,
    scene::{bone, capture, flip, mirrors, normal_matrix, skeleton},
};
use crate::{Material, Surface};
use cosmos_animation::{NO_PARENT, Transform};
use glam::{Affine3A, Mat3A, Vec2, Vec3, Vec3A};
use std::{
    collections::{BTreeSet, HashMap},
    path::{Path, PathBuf},
};

#[derive(Clone, Debug, Default)]
pub struct Options {
    /// Pasta das texturas. O arquivo cita caminhos da máquina de quem o fez.
    pub textures: Option<PathBuf>,
    /// Só entram as malhas cujo nome contém isto. Bibliotecas trazem os
    /// próprios níveis de detalhe no mesmo arquivo.
    pub only: Option<String>,
    /// Maior lado de textura.
    pub texture: usize,
    /// Amostras por segundo dos movimentos.
    pub rate: f32,
    /// Lê só o esqueleto e os movimentos.
    pub motion_only: bool,
}

pub fn read(path: &Path, options: &Options) -> Result<Scene, ConvertError> {
    let name = path.display().to_string();
    let bytes = std::fs::read(path)?;
    let loaded = ufbx::load_memory(
        &bytes,
        ufbx::LoadOpts {
            // Eixos do jogo: Y para cima, -Z à frente e, por isso, -X à direita
            // de quem olha de frente.
            target_axes: ufbx::CoordinateAxes {
                right: ufbx::CoordinateAxis::NegativeX,
                up: ufbx::CoordinateAxis::PositiveY,
                front: ufbx::CoordinateAxis::NegativeZ,
            },
            target_unit_meters: 1.,
            space_conversion: ufbx::SpaceConversion::ModifyGeometry,
            generate_missing_normals: true,
            clean_skin_weights: true,
            load_external_files: false,
            ..Default::default()
        },
    );
    let source = loaded.map_err(|e| ConvertError::new(format!("{name}: {}", &*e.description)))?;
    let mut scene = Scene::default();
    let joints = Joints::new(&source)?;
    if !options.motion_only {
        meshes(&source, options, &joints, &mut scene)?;
        materials(&source, options, &mut scene)?;
    }
    if !joints.nodes.is_empty() {
        let names = joints
            .nodes
            .iter()
            .map(|&i| source.nodes[i].element.name.to_string())
            .collect();
        let bones = skeleton(names, joints.parents.clone(), &joints.rest)?;
        for stack in &source.anim_stacks {
            let label = stack.element.name.to_string();
            let (begin, end) = (stack.time_begin, stack.time_end);
            // Muitos arquivos só de malha trazem uma faixa vazia.
            if end - begin < 0.05 {
                continue;
            }
            let motion = capture(
                label,
                &bones,
                (end - begin) as f32,
                options.rate,
                |seconds| {
                    let at = begin + f64::from(seconds);
                    let opts = ufbx::EvaluateOpts::default();
                    let moment = ufbx::evaluate_scene(&source, &stack.anim, at, opts).ok()?;
                    joints
                        .nodes
                        .iter()
                        .map(|&i| bone(affine(&moment.nodes[i].node_to_world)))
                        .collect()
                },
            )?;
            scene.motions.push(motion);
        }
        scene.skeleton = Some(bones);
    }
    if scene.meshes.is_empty() && scene.skeleton.is_none() {
        return Err(ConvertError::new(format!("{name}: nada para converter")));
    }
    Ok(scene)
}

fn affine(m: &ufbx::Matrix) -> Affine3A {
    let column = |x: f64, y: f64, z: f64| Vec3A::new(x as f32, y as f32, z as f32);
    Affine3A {
        matrix3: Mat3A::from_cols(
            column(m.m00, m.m10, m.m20),
            column(m.m01, m.m11, m.m21),
            column(m.m02, m.m12, m.m22),
        ),
        translation: column(m.m03, m.m13, m.m23),
    }
}

/// Ossos do arquivo, com os pais antes, na pose em que a malha foi ligada.
struct Joints {
    nodes: Vec<usize>,
    parents: Vec<u16>,
    rest: Vec<Transform>,
}

impl Joints {
    fn new(source: &ufbx::Scene) -> Result<Self, ConvertError> {
        let index = |node: &ufbx::Node| node.element.typed_id as usize;
        let mut bound: HashMap<usize, Affine3A> = HashMap::new();
        for skin in &source.skin_deformers {
            for cluster in &skin.clusters {
                if let Some(node) = &cluster.bone_node {
                    bound
                        .entry(index(node))
                        .or_insert_with(|| affine(&cluster.bind_to_world));
                }
            }
        }
        // Entram os ossos que puxam a malha e tudo o que os sustenta. Um
        // arquivo só de movimento não tem malha: entram todos os ossos.
        let mut wanted = BTreeSet::new();
        for node in &source.nodes {
            let pulls = bound.contains_key(&index(node));
            // As pontas do Biped vêm espelhadas e não seguram nada.
            let held = node.children.iter().next().is_some()
                || bone(affine(&node.node_to_world)).is_some();
            if !(pulls || bound.is_empty() && node.bone.is_some() && held) {
                continue;
            }
            let mut up = Some(node);
            while let Some(node) = up.filter(|node| !node.is_root) {
                wanted.insert(index(node));
                up = node.parent.as_deref();
            }
        }
        let mut order: Vec<usize> = wanted.into_iter().collect();
        order.sort_by_key(|&i| (source.nodes[i].node_depth, i));
        // Em profundidade, para um membro ficar junto na memória e as pontas
        // de cada ramo virem logo depois dele.
        let mut nodes: Vec<usize> = Vec::new();
        let mut stack: Vec<usize> = order
            .iter()
            .rev()
            .copied()
            .filter(|&i| {
                let parent = source.nodes[i].parent.as_ref();
                parent.is_none_or(|p| !order.contains(&index(p)))
            })
            .collect();
        while let Some(i) = stack.pop() {
            nodes.push(i);
            let children = source.nodes[i].children.iter().rev().map(|n| index(n));
            stack.extend(children.filter(|child| order.contains(child)));
        }

        let (mut parents, mut rest) = (Vec::new(), Vec::new());
        for &i in &nodes {
            let node = &source.nodes[i];
            let parent = node.parent.as_ref();
            let parent = parent.and_then(|p| nodes.iter().position(|&n| n == index(p)));
            parents.push(parent.map_or(NO_PARENT, |p| p as u16));
            let pose = node.bind_pose.as_ref();
            let pose = pose.and_then(|pose| ufbx::get_bone_pose(pose, node));
            let matrix = match (bound.get(&i), pose) {
                (Some(matrix), _) => *matrix,
                (None, Some(pose)) => affine(&pose.bone_to_world),
                (None, None) => affine(&node.node_to_world),
            };
            rest.push(bone(matrix).ok_or_else(|| {
                ConvertError::new(format!(
                    "osso {}: escala desigual ou espelhada",
                    &*node.element.name
                ))
            })?);
        }
        Ok(Self {
            nodes,
            parents,
            rest,
        })
    }

    fn of(&self, node: &ufbx::Node) -> Option<usize> {
        let index = node.element.typed_id as usize;
        self.nodes.iter().position(|&n| n == index)
    }
}

/// Todas as malhas escolhidas de um corpo saem juntas, em uma só.
fn meshes(
    source: &ufbx::Scene,
    options: &Options,
    joints: &Joints,
    scene: &mut Scene,
) -> Result<(), ConvertError> {
    let mut draft = Draft::default();
    let mut corners = Vec::new();
    for node in &source.nodes {
        let Some(mesh) = &node.mesh else { continue };
        let name = node.element.name.to_string();
        let wanted = options.only.as_ref().is_none_or(|only| name.contains(only));
        if !wanted || !node.visible {
            continue;
        }
        if draft.name.is_empty() {
            draft.name = name.clone();
        }
        let skin = mesh.skin_deformers.first();
        let mut slots = Vec::new();
        let mut matrix = affine(&node.geometry_to_world);
        let mut slot = |joint: usize| {
            let found = draft.palette.iter().position(|p| usize::from(p.0) == joint);
            found.unwrap_or_else(|| {
                let inverse = joints.rest[joint].affine().inverse();
                draft.palette.push((joint as u16, inverse));
                draft.palette.len() - 1
            }) as u16
        };
        if let Some(skin) = skin {
            for (i, cluster) in skin.clusters.iter().enumerate() {
                if i == 0 {
                    // Onde a malha estava quando foi ligada, e não onde está.
                    matrix = affine(&cluster.bind_to_world) * affine(&cluster.geometry_to_bone);
                }
                let joint = cluster.bone_node.as_ref().and_then(|node| joints.of(node));
                slots.push(slot(joint.ok_or_else(|| {
                    ConvertError::new(format!("{name}: peso em osso que não existe"))
                })?));
            }
        } else if !joints.nodes.is_empty() {
            let mut up: Option<&ufbx::Node> = Some(node);
            let mut held = 0;
            while let Some(node) = up {
                if let Some(joint) = joints.of(node) {
                    held = joint;
                    break;
                }
                up = node.parent.as_deref();
            }
            slots.push(slot(held));
        }

        let turn = normal_matrix(matrix);
        let flipped = mirrors(matrix);
        for part in &mesh.material_parts {
            // Material pela posição na lista do nó, com a da malha de reserva.
            let slot = part.index as usize;
            let material = node.materials.get(slot).or(mesh.materials.get(slot));
            let material = material.map_or(source.materials.len(), |m| m.element.typed_id as usize);
            let mut indices = Vec::new();
            for &face in &part.face_indices {
                let face = mesh.faces[face as usize];
                ufbx::triangulate_face_vec(&mut corners, mesh, face);
                for &corner in &corners {
                    let corner = corner as usize;
                    let vector = |v: ufbx::Vec3| Vec3::new(v.x as f32, v.y as f32, v.z as f32);
                    let position = ufbx::get_vertex_vec3(&mesh.vertex_position, corner);
                    let normal = ufbx::get_vertex_vec3(&mesh.vertex_normal, corner);
                    indices.push(draft.positions.len() as u32);
                    draft
                        .positions
                        .push(matrix.transform_point3(vector(position)));
                    draft
                        .normals
                        .push((turn * vector(normal)).normalize_or(Vec3::Y));
                    draft.uvs.push(if mesh.vertex_uv.exists {
                        let uv = ufbx::get_vertex_vec2(&mesh.vertex_uv, corner);
                        // Aqui o V cresce para baixo, como nas imagens.
                        Vec2::new(uv.x as f32, 1. - uv.y as f32)
                    } else {
                        Vec2::ZERO
                    });
                    if let Some(skin) = skin {
                        let vertex = mesh.vertex_indices[corner] as usize;
                        let range = &skin.vertices[vertex];
                        let weights = skin.weights.iter().skip(range.weight_begin as usize);
                        draft.weights.push(
                            weights
                                .take(range.num_weights as usize)
                                .map(|w| (slots[w.cluster_index as usize], w.weight as f32))
                                .collect(),
                        );
                    } else if let Some(&slot) = slots.first() {
                        draft.weights.push(vec![(slot, 1.)]);
                    }
                }
            }
            if flipped {
                flip(&mut indices);
            }
            match draft.parts.iter_mut().find(|part| part.0 == material) {
                Some(part) => part.1.extend(indices),
                None => draft.parts.push((material, indices)),
            }
        }
    }
    draft.parts.retain(|part| !part.1.is_empty());
    if !draft.parts.is_empty() {
        scene.meshes.push(draft);
    }
    Ok(())
}

fn materials(
    source: &ufbx::Scene,
    options: &Options,
    scene: &mut Scene,
) -> Result<(), ConvertError> {
    // Só carrega o que alguma malha escolhida usa. Os outros ficam no lugar,
    // vazios, para os índices não mudarem.
    let used: BTreeSet<usize> = scene
        .meshes
        .iter()
        .flat_map(|m| m.parts.iter().map(|p| p.0))
        .collect();
    let mut shelf = Shelf {
        folder: options.textures.as_deref(),
        limit: options.texture,
        found: HashMap::new(),
        images: Vec::new(),
    };
    for (i, material) in source.materials.iter().enumerate() {
        let mut finish = Finish {
            material: Material {
                name: material.element.name.to_string(),
                ..Default::default()
            },
            ..Default::default()
        };
        if used.contains(&i) {
            let maps = &material.fbx;
            let first = |map: &ufbx::MaterialMap| Some(map.texture.as_ref()?.filename.to_string());
            finish.albedo = shelf.find(first(&maps.diffuse_color), true)?;
            finish.normal = shelf.find(first(&maps.normal_map).or(first(&maps.bump)), false)?;
            let opacity = first(&maps.transparency_color).or(first(&maps.transparency_factor));
            // A opacidade às vezes é a própria imagem de cor, no alfa.
            if opacity != first(&maps.diffuse_color) {
                finish.opacity = shelf.find(opacity, false)?;
            }
            if let Some(image) = shelf.find(first(&maps.specular_color), false)? {
                finish.gloss = Gloss::Specular(image);
            }
            let clear = finish.albedo.is_some_and(|i| {
                let pixels = &shelf.images[i].pixels;
                pixels.iter().filter(|p| p[3] < 128).count() * 200 > pixels.len()
            });
            if finish.opacity.is_some() || clear {
                finish.material.surface = Surface::Cutout;
                finish.material.double_sided = true;
            }
        }
        scene.materials.push(finish);
    }
    scene.materials.push(Finish::default());
    scene.images = shelf.images;
    Ok(())
}

/// Texturas achadas pelo nome dentro da pasta indicada, e só nela.
struct Shelf<'a> {
    folder: Option<&'a Path>,
    limit: usize,
    found: HashMap<(String, bool), Option<usize>>,
    images: Vec<Image>,
}

impl Shelf<'_> {
    /// `light` diz que é cor, e que a média tem de ser em luz linear.
    fn find(&mut self, cited: Option<String>, light: bool) -> Result<Option<usize>, ConvertError> {
        let (Some(cited), Some(folder)) = (cited, self.folder) else {
            return Ok(None);
        };
        let stem = |name: &str| {
            let file = name.rsplit(['/', '\\']).next().unwrap_or(name);
            let stem = file.rsplit_once('.').map_or(file, |parts| parts.0);
            stem.to_lowercase()
        };
        let wanted = stem(&cited);
        let key = (wanted, light);
        if let Some(&known) = self.found.get(&key) {
            return Ok(known);
        }
        let mut index = None;
        for entry in std::fs::read_dir(folder)? {
            let path = entry?.path();
            let name = path
                .file_name()
                .unwrap_or_default()
                .to_string_lossy()
                .to_string();
            if stem(&name) == key.0 && name.to_lowercase().ends_with(".tga") {
                let image = Image::tga(name, &std::fs::read(&path)?)?;
                self.images.push(image.fitted(self.limit, light));
                index = Some(self.images.len() - 1);
                break;
            }
        }
        self.found.insert(key, index);
        Ok(index)
    }
}
