//! Um corpo mínimo, gerado aqui com os defeitos dos arquivos de verdade: em
//! centímetros, de frente para +Z, aberto no meio de um passo, com pontas de
//! matriz inválida e índices nos nomes. Tem de voltar igual ao que o gerou.

#[allow(dead_code)]
#[path = "../../animation/src/human.rs"]
mod human;

use cosmos_animation::*;
use cosmos_assets::{
    Asset, Surface,
    convert::{
        cook,
        gltf::{Options, read},
    },
    from_rows,
};
use glam::{Affine3A, Quat, Vec3};
use std::{f32::consts::PI, io::Cursor, path::PathBuf};

const RATE: f32 = 30.;

/// Monta o texto e o binário de um GLB.
#[derive(Default)]
struct Glb {
    bin: Vec<u8>,
    views: Vec<String>,
    accessors: Vec<String>,
}

impl Glb {
    fn view(&mut self, bytes: &[u8]) -> usize {
        self.bin.resize(self.bin.len().next_multiple_of(4), 0);
        self.views.push(format!(
            r#"{{"buffer":0,"byteOffset":{},"byteLength":{}}}"#,
            self.bin.len(),
            bytes.len()
        ));
        self.bin.extend(bytes);
        self.views.len() - 1
    }

    fn list<T: bytemuck::Pod>(&mut self, kind: &str, component: u32, list: &[T]) -> usize {
        let width = match kind {
            "SCALAR" => 1,
            "VEC2" => 2,
            "VEC3" => 3,
            "VEC4" => 4,
            _ => 16,
        };
        assert_eq!(
            size_of::<T>(),
            width * if component == 5123 { 2 } else { 4 }
        );
        let view = self.view(bytemuck::cast_slice(list));
        // O formato exige limites em posições e tempos.
        let limits = if kind == "VEC3" || kind == "SCALAR" && component == 5126 {
            let values: &[f32] = bytemuck::cast_slice(list);
            let edge = |pick: fn(f32, f32) -> f32| {
                let of = |c: usize| values.iter().skip(c).step_by(width).copied().reduce(pick);
                let edge: Vec<String> = (0..width).map(|c| of(c).unwrap().to_string()).collect();
                edge.join(",")
            };
            format!(r#","min":[{}],"max":[{}]"#, edge(f32::min), edge(f32::max))
        } else {
            String::new()
        };
        self.accessors.push(format!(
            r#"{{"bufferView":{view},"componentType":{component},"count":{},"type":"{kind}"{limits}}}"#,
            list.len()
        ));
        self.accessors.len() - 1
    }

    /// `rest` são os pedaços do documento que o teste escreve.
    fn finish(self, rest: &str) -> Vec<u8> {
        let mut json = format!(
            r#"{{"buffers":[{{"byteLength":{}}}],"bufferViews":[{}],"accessors":[{}],{rest}}}"#,
            self.bin.len(),
            self.views.join(","),
            self.accessors.join(",")
        )
        .into_bytes();
        json.resize(json.len().next_multiple_of(4), b' ');
        let mut bin = self.bin;
        bin.resize(bin.len().next_multiple_of(4), 0);
        let mut out = b"glTF".to_vec();
        let total = 12 + 8 + json.len() + 8 + bin.len();
        for word in [2, total as u32, json.len() as u32] {
            out.extend(word.to_le_bytes());
        }
        out.extend(b"JSON");
        out.extend(json);
        out.extend((bin.len() as u32).to_le_bytes());
        out.extend(b"BIN\0");
        out.extend(bin);
        out
    }
}

/// Cinza, com um canto de opacidade `corner`.
fn picture(corner: u8) -> Vec<u8> {
    let mut bytes = Vec::new();
    let mut encoder = png::Encoder::new(&mut bytes, 8, 8);
    encoder.set_color(png::ColorType::Rgba);
    encoder.set_depth(png::BitDepth::Eight);
    let mut writer = encoder.write_header().unwrap();
    let mut pixels = [180, 180, 180, 255].repeat(8 * 8);
    pixels[3] = corner;
    writer.write_image_data(&pixels).unwrap();
    writer.finish().unwrap();
    bytes
}

/// Espaço do arquivo: centímetros e meia volta.
fn to_file(joint: Transform) -> Transform {
    let turn = Quat::from_rotation_y(PI);
    Transform::new(turn * joint.rotation, turn * joint.translation * 100.)
}

fn model(skeleton: &Skeleton, local: &[Transform]) -> Vec<Transform> {
    let mut model = local.to_vec();
    skeleton.to_model(local, &mut model);
    model
}

struct Body {
    bytes: Vec<u8>,
    skeleton: Skeleton,
    walk: Clip,
    /// Pontos da malha em repouso, já no espaço do jogo.
    points: Vec<Vec3>,
}

fn body() -> Body {
    let skeleton = human::skeleton();
    let walk = human::walk(&skeleton, 1.4, 0.5);
    let count = skeleton.len();
    let mut glb = Glb::default();

    // Um prisma por osso, com o anel da ponta dividido entre os dois lados.
    let rest = model(&skeleton, skeleton.rest());
    let (mut points, mut normals) = (Vec::new(), Vec::new());
    let (mut joints, mut weights) = (Vec::new(), Vec::<[f32; 4]>::new());
    let mut indices: Vec<u32> = Vec::new();
    for joint in 1..count {
        let parent = skeleton.parent(joint).unwrap();
        let (a, b) = (rest[parent].translation, rest[joint].translation);
        let along = (b - a).normalize();
        let side = along.any_orthonormal_vector();
        let first = points.len() as u32;
        for (center, share) in [(a, 1.), (b, 0.5)] {
            for i in 0..6 {
                let out = Quat::from_axis_angle(along, i as f32 * PI / 3.) * side;
                points.push(center + out * 0.02);
                normals.push(out);
                joints.push([parent as u16 + 1, joint as u16 + 1, 0, 0]);
                weights.push([share, 1. - share, 0., 0.]);
            }
        }
        for i in 0..6 {
            let (p, q) = (first + i, first + (i + 1) % 6);
            indices.extend([p, q, q + 6, p, q + 6, p + 6]);
        }
    }
    let turn = Quat::from_rotation_y(PI);
    let file = |list: &[Vec3], scale: f32| -> Vec<[f32; 3]> {
        list.iter().map(|&v| (turn * v * scale).into()).collect()
    };
    let position = glb.list("VEC3", 5126, &file(&points, 100.));
    let normal = glb.list("VEC3", 5126, &file(&normals, 1.));
    let joint = glb.list("VEC4", 5123, &joints);
    let weight = glb.list("VEC4", 5126, &weights);
    let index = glb.list("SCALAR", 5125, &indices);
    let uv = glb.list("VEC2", 5126, &vec![[0.25_f32, 0.5]; points.len()]);

    // Junta 0 é a raiz do Sketchfab, e a última é uma ponta: as duas com a
    // identidade no lugar da matriz de ligação.
    let mut inverse = vec![Affine3A::IDENTITY];
    inverse.extend(rest.iter().map(|&j| to_file(j).affine().inverse()));
    inverse.push(Affine3A::IDENTITY);
    let inverse: Vec<[f32; 16]> = inverse
        .iter()
        .map(|&m| glam::Mat4::from(m).to_cols_array())
        .collect();
    let bind = glb.list("MAT4", 5126, &inverse);

    let file_local = |joint: usize, local: Transform| {
        if joint == 0 {
            to_file(local)
        } else {
            Transform::new(local.rotation, local.translation * 100.)
        }
    };
    let frames = (walk.duration() * RATE).round() as usize + 1;
    let mut poses = Vec::new();
    for frame in 0..frames {
        let mut pose = skeleton.rest().to_vec();
        walk.sample(&skeleton, frame as f32 / RATE, &mut pose);
        poses.push(pose);
    }
    let times: Vec<f32> = (0..frames).map(|i| i as f32 / RATE).collect();
    let time = glb.list("SCALAR", 5126, &times);
    let (mut samplers, mut channels) = (Vec::new(), Vec::new());
    for joint in 0..count {
        let turns: Vec<[f32; 4]> = poses
            .iter()
            .map(|pose| file_local(joint, pose[joint]).rotation.to_array())
            .collect();
        let mut tracks = vec![("rotation", glb.list("VEC4", 5126, &turns))];
        if joint == 0 {
            let shifts: Vec<[f32; 3]> = poses
                .iter()
                .map(|pose| file_local(joint, pose[joint]).translation.into())
                .collect();
            tracks.push(("translation", glb.list("VEC3", 5126, &shifts)));
        }
        for (path, output) in tracks {
            channels.push(format!(
                r#"{{"sampler":{},"target":{{"node":{},"path":"{path}"}}}}"#,
                samplers.len(),
                joint + 3
            ));
            samplers.push(format!(r#"{{"input":{time},"output":{output}}}"#));
        }
    }

    // O arquivo abre no quadro 7 do passo, e não na pose de ligação.
    let mut nodes = vec![
        r#"{"name":"Sketchfab_model","children":[1,2]}"#.to_string(),
        r#"{"name":"Object_6","mesh":0,"skin":0}"#.to_string(),
        r#"{"name":"_rootJoint","children":[3]}"#.to_string(),
    ];
    for (joint, &opening) in poses[7].iter().enumerate() {
        let still = file_local(joint, opening);
        let mut children: Vec<usize> = (0..count)
            .filter(|&child| skeleton.parent(child) == Some(joint))
            .map(|child| child + 3)
            .collect();
        if skeleton.names()[joint] == "Head" {
            children.push(count + 3);
        }
        let children = match &children[..] {
            [] => String::new(),
            list => format!(r#","children":{list:?}"#),
        };
        nodes.push(format!(
            r#"{{"name":"{}_{:02}","rotation":{:?},"translation":{:?}{children}}}"#,
            skeleton.names()[joint],
            joint + 1,
            still.rotation.to_array(),
            still.translation.to_array(),
        ));
    }
    nodes.push(r#"{"name":"Head_end_99","translation":[0,20,0]}"#.into());
    let list: Vec<usize> = (2..count + 4).collect();
    let image = glb.view(&picture(0));
    let bytes = glb.finish(&format!(
        r#""asset":{{"version":"2.0","generator":"Sketchfab-12.66.0","extras":{{"author":"Alguém","title":"Corpo","license":"CC-BY-4.0","source":"https://exemplo"}}}},
        "scene":0,"scenes":[{{"nodes":[0]}}],"nodes":[{}],
        "skins":[{{"joints":{list:?},"inverseBindMatrices":{bind}}}],
        "images":[{{"bufferView":{image},"mimeType":"image/png"}}],"textures":[{{"source":0}}],
        "materials":[{{"name":"sobra"}},{{"name":"pele","alphaMode":"MASK","alphaCutoff":0.4,"pbrMetallicRoughness":{{"baseColorTexture":{{"index":0}},"metallicFactor":0,"roughnessFactor":0.7}}}}],
        "meshes":[{{"primitives":[{{"attributes":{{"POSITION":{position},"NORMAL":{normal},"JOINTS_0":{joint},"WEIGHTS_0":{weight},"TEXCOORD_0":{uv}}},"indices":{index},"material":1}}]}}],
        "animations":[{{"name":"andar","channels":[{}],"samplers":[{}]}}]"#,
        nodes.join(","),
        channels.join(","),
        samplers.join(",")
    ));
    Body {
        bytes,
        skeleton,
        walk,
        points,
    }
}

/// Arquivo em uma pasta própria deste processo, apagado ao sair.
struct Temporary(PathBuf);
impl Temporary {
    fn new(name: &str, bytes: &[u8]) -> Self {
        let folder = std::env::temp_dir().join(format!("cosmos_gltf_{}", std::process::id()));
        std::fs::create_dir_all(&folder).unwrap();
        let path = folder.join(name);
        std::fs::write(&path, bytes).unwrap();
        Self(path)
    }
}
impl Drop for Temporary {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

fn options() -> Options {
    Options {
        unit: 0.01,
        ..Default::default()
    }
}

#[test]
fn a_whole_body_survives_the_trip_through_the_file() {
    let body = body();
    let file = Temporary::new("corpo.glb", &body.bytes);
    let scene = read(&file.0, &options()).unwrap();

    let bones = scene.skeleton.as_ref().unwrap();
    assert_eq!(bones.names(), body.skeleton.names());
    assert_eq!(bones.signature(), body.skeleton.signature());
    for (read, made) in bones.rest().iter().zip(body.skeleton.rest()) {
        assert!(read.translation.distance(made.translation) < 1e-4);
        assert!(read.rotation.angle_between(made.rotation) < 2e-3);
    }
    let [mesh] = &scene.meshes[..] else {
        panic!("{} malhas", scene.meshes.len());
    };
    for (read, made) in mesh.positions.iter().zip(&body.points) {
        assert!(read.distance(*made) < 1e-4, "{read} {made}");
    }
    assert_eq!(scene.credits[0].author, "Alguém");
    assert_eq!(scene.credits[0].license, "CC-BY-4.0");

    let [motion] = &scene.motions[..] else {
        panic!("{} movimentos", scene.motions.len());
    };
    let mut pose = body.skeleton.rest().to_vec();
    for (frame, read) in motion.poses.chunks_exact(bones.len()).enumerate() {
        body.walk
            .sample(&body.skeleton, frame as f32 / RATE, &mut pose);
        let (read, made) = (model(bones, read), model(&body.skeleton, &pose));
        for (read, made) in read.iter().zip(&made) {
            assert!(
                read.translation.distance(made.translation) < 1e-3,
                "{frame}"
            );
        }
    }

    let package = cook::package(scene).unwrap();
    let [material] = &package.catalog.materials[..] else {
        panic!("só o material usado vai para o arquivo");
    };
    assert_eq!(
        (material.name.as_str(), material.surface),
        ("pele", Surface::Cutout)
    );
    assert_eq!((material.cutoff, material.roughness), (0.4, 0.7));
    assert!(material.textures[0].is_some());
    let bytes = package.write().unwrap();
    let back = Asset::open(Cursor::new(&bytes))
        .unwrap()
        .read_all()
        .unwrap();
    assert_eq!(back, package);

    // Com a paleta do repouso, a pele devolve a própria malha.
    let skin = back.catalog.meshes[0].skin.as_ref().unwrap();
    let rest = model(bones_of(&back), bones_of(&back).rest());
    for (&joint, &inverse) in skin.joints.iter().zip(&skin.inverse_bind) {
        let still = rest[usize::from(joint)].affine() * from_rows(&inverse);
        assert!(still.abs_diff_eq(Affine3A::IDENTITY, 1e-4), "{joint}");
    }
}

fn bones_of(package: &cosmos_assets::Package) -> &Skeleton {
    package.catalog.skeleton.as_ref().unwrap()
}

#[test]
fn a_damaged_file_is_an_error_and_never_a_crash() {
    let good = body().bytes;
    let mut refused = 0;
    for i in 0..200 {
        let mut bad = good.clone();
        if i < 40 {
            bad.truncate(good.len() * i / 40);
        } else {
            // Troca um algarismo do texto: tamanhos, índices e deslocamentos.
            let text = 20 + (i * 7919) % (good.len() / 3);
            let digit = (text..good.len()).find(|&at| bad[at].is_ascii_digit());
            bad[digit.unwrap()] = b'9';
        }
        let file = Temporary::new(&format!("ruim{i}.glb"), &bad);
        refused += usize::from(read(&file.0, &options()).and_then(cook::package).is_err());
    }
    assert!(refused > 40, "{refused}");
}

/// Um objeto feito de partes soltas continua inteiro. Uma biblioteca de
/// variações, com `split`, se separa e cada uma volta para a própria origem.
#[test]
fn loose_roots_stay_together_unless_split() {
    let mut glb = Glb::default();
    let corners = [[0_f32, 0., 0.], [1., 0., 0.], [0., 1., 0.]];
    let position = glb.list("VEC3", 5126, &corners);
    let normal = glb.list("VEC3", 5126, &[[0_f32, 0., 1.]; 3]);
    let bytes = glb.finish(&format!(
        r#""asset":{{"version":"2.0"}},"scenes":[{{"nodes":[0,1]}}],
        "nodes":[{{"name":"a","mesh":0}},{{"name":"b","mesh":0,"translation":[0,3,0]}}],
        "meshes":[{{"primitives":[{{"attributes":{{"POSITION":{position},"NORMAL":{normal}}}}}]}}]"#
    ));
    let file = Temporary::new("partes.glb", &bytes);
    let mut options = Options {
        turn: 0.,
        ..Default::default()
    };
    let heights = |options: &Options| -> Vec<Vec<f32>> {
        let scene = read(&file.0, options).unwrap();
        let mesh =
            |mesh: &cosmos_assets::convert::Draft| mesh.positions.iter().map(|p| p.y).collect();
        scene.meshes.iter().map(mesh).collect()
    };
    assert_eq!(heights(&options), [[0., 0., 1., 3., 3., 4.]]);
    options.split = true;
    assert_eq!(heights(&options), [[0., 0., 1.]; 2]);
}

/// O mesmo arquivo citado com dois nomes por dois materiais vira uma textura de
/// cor e uma de acabamento, e não quatro. E o que se diz recortado sem ter
/// nenhum ponto transparente é opaco.
#[test]
fn materials_share_the_images_they_have_in_common() {
    let mut glb = Glb::default();
    let corners = [[0_f32, 0., 0.], [1., 0., 0.], [0., 1., 0.]];
    let position = glb.list("VEC3", 5126, &corners);
    let normal = glb.list("VEC3", 5126, &[[0_f32, 0., 1.]; 3]);
    let picture = glb.view(&picture(255));
    let image = format!(r#"{{"bufferView":{picture},"mimeType":"image/png"}}"#);
    let material = |i: usize| {
        let texture = format!(r#"{{"index":{i}}}"#);
        format!(
            r#"{{"name":"m{i}","alphaMode":"MASK","pbrMetallicRoughness":{{"baseColorTexture":{texture},"metallicRoughnessTexture":{texture}}}}}"#
        )
    };
    let part = |i: usize| {
        format!(r#"{{"attributes":{{"POSITION":{position},"NORMAL":{normal}}},"material":{i}}}"#)
    };
    let bytes = glb.finish(&format!(
        r#""asset":{{"version":"2.0"}},"scenes":[{{"nodes":[0]}}],"nodes":[{{"mesh":0}}],
        "images":[{image},{image}],"textures":[{{"source":0}},{{"source":1}}],
        "materials":[{},{}],"meshes":[{{"primitives":[{},{}]}}]"#,
        material(0),
        material(1),
        part(0),
        part(1),
    ));
    let file = Temporary::new("divide.glb", &bytes);
    let package = cook::package(read(&file.0, &options()).unwrap()).unwrap();
    let [a, b] = &package.catalog.materials[..] else {
        panic!("{} materiais", package.catalog.materials.len());
    };
    assert_eq!((a.name.as_str(), b.name.as_str()), ("m0", "m1"));
    assert_eq!(a.textures, b.textures);
    assert_eq!(a.surface, Surface::Opaque);
    assert_eq!(package.catalog.textures.len(), 2);
}

/// Objeto com uma peça que gira, outra que a acompanha e um emblema de marca.
#[test]
fn an_object_keeps_its_moving_parts_and_loses_the_badge() {
    let mut glb = Glb::default();
    let corners = [[0_f32, 0., 0.], [1., 0., 0.], [0., 1., 0.]];
    let position = glb.list("VEC3", 5126, &corners);
    let normal = glb.list("VEC3", 5126, &[[0_f32, 0., 1.]; 3]);
    let mesh = |material: usize| {
        format!(
            r#"{{"primitives":[{{"attributes":{{"POSITION":{position},"NORMAL":{normal}}},"material":{material}}}]}}"#
        )
    };
    let node = |name: &str, mesh: usize, place: &str| {
        format!(r#"{{"name":"{name}","mesh":{mesh},{place}}}"#)
    };
    let nodes = [
        r#"{"name":"RootNode","children":[1,2,3,4,5]}"#.to_string(),
        node("Body", 0, r#""translation":[0,1,0]"#),
        node(
            "Wheel_FL",
            0,
            r#""translation":[2,0.5,1],"scale":[0.8,0.8,0.5]"#,
        ),
        node("Wheel_FL_Cap", 0, r#""translation":[2,0.5,1.2]"#),
        node(
            "Wheel_FL",
            0,
            r#""translation":[2,0.5,-1],"scale":[0.8,0.8,-0.5]"#,
        ),
        node("Emblem", 1, r#""translation":[0,1,0]"#),
    ];
    let bytes = glb.finish(&format!(
        r#""asset":{{"version":"2.0"}},"scenes":[{{"nodes":[0]}}],"nodes":[{}],
        "materials":[{{"name":"Paint"}},{{"name":"Badges_U"}}],"meshes":[{},{}]"#,
        nodes.join(","),
        mesh(0),
        mesh(1)
    ));
    let file = Temporary::new("carro.glb", &bytes);
    let options = Options {
        // Frente em +X.
        turn: PI / 2.,
        joints: vec!["Wheel".into()],
        drop: vec!["Badges".into()],
        ..Default::default()
    };
    let scene = read(&file.0, &options).unwrap();
    let bones = scene.skeleton.as_ref().unwrap();
    assert_eq!(bones.names(), ["base", "Wheel_FL", "Wheel_FL 2"]);
    let wheel = model(bones, bones.rest())[1];
    assert!(wheel.translation.distance(Vec3::new(1., 0.5, -2.)) < 1e-5);
    let [mesh] = &scene.meshes[..] else {
        panic!("{} malhas", scene.meshes.len());
    };
    assert_eq!((mesh.positions.len(), mesh.parts.len()), (12, 1));
    let held: Vec<u16> = mesh
        .weights
        .iter()
        .map(|w| mesh.palette[usize::from(w[0].0)].0)
        .collect();
    assert_eq!(held, [0, 0, 0, 1, 1, 1, 1, 1, 1, 2, 2, 2]);
    // O vértice de cima da roda leva a escala dela, e a espelhada inverte a
    // ordem para continuar virada para fora.
    assert!(mesh.positions[5].distance(Vec3::new(1., 1.3, -2.)) < 1e-5);
    let face = |at: usize| {
        let corner = |i: usize| mesh.positions[mesh.parts[0].1[at + i] as usize];
        (corner(1) - corner(0))
            .cross(corner(2) - corner(0))
            .normalize()
    };
    for (at, vertex) in [(0, 0), (3, 3), (9, 9)] {
        assert!(face(at).dot(mesh.normals[vertex]) > 0.999, "{at}");
    }
}
