//! O cenário pintado uma vez por pixel e cortado em pedaços contra a mesma malha desenhada
//! inteira, triângulo a triângulo.

use super::{world::inside, *};
use cosmos_assets::{ALBEDO, Encoding, NORMAL, Surface};
use upload::MOST;

/// Mostra direção, textura e cor do vértice de uma vez.
const BARE: &str = "
fn scene_light(s: Shading) -> Lit {
    return Lit(s.normal * .2 + .22 + s.albedo * .5, vec3f(s.roughness * .06));
}";

/// Bloco de uma cor só em BC7, no modo 6.
fn plain(color: [f32; 4]) -> [u8; 16] {
    let mut bits = 1_u128 << 6;
    for (channel, value) in color.iter().enumerate() {
        let value = (value.clamp(0., 1.) * 127.).round() as u128;
        bits |= (value | value << 7) << (7 + channel * 14);
    }
    bits.to_le_bytes()
}

/// Bloco de uma inclinação só em BC5.
fn leaning([x, y, ..]: [f32; 4]) -> [u8; 16] {
    let mut block = [0; 16];
    for (half, value) in block.chunks_mut(8).zip([x, y]) {
        half[..2].fill((value * 127.5 + 127.5).round() as u8);
    }
    block
}

/// Morro de `side` × `side` quadrados e doze metros de lado, em três faixas: uma opaca, uma
/// furada e uma de folha.
fn hill(side: u32) -> Package {
    let height = |x: f32, z: f32| (x * 0.9).sin() * (z * 0.7).cos() * 0.8 + (x * 3.1).sin() * 0.1;
    let mut geometry = Geometry::default();
    let step = 12. / side as f32;
    for row in 0..=side {
        for column in 0..=side {
            let (x, z) = (column as f32 * step - 6., row as f32 * step - 6.);
            let lean = |dx: f32, dz: f32| (height(x + dx, z + dz) - height(x - dx, z - dz)) / 0.02;
            let along = vec3(1., lean(0.01, 0.), 0.).normalize();
            let normal = vec3(0., lean(0., 0.01), 1.).cross(along).normalize();
            geometry.positions.push([x, height(x, z), z]);
            geometry.frames.push(Frame::new(normal, along, 1.));
            let shade = 160 + (column * 7 % 90) as u8;
            geometry.paints.push(Paint {
                uv: [x * 0.4, z * 0.4],
                color: [shade, 255 - shade / 2, 200, 255],
            });
        }
    }
    for band in 0..3 {
        let first = geometry.indices.len() as u32;
        for row in side * band / 3..side * (band + 1) / 3 {
            for column in 0..side {
                let at = |r: u32, c: u32| (row + r) * (side + 1) + column + c;
                let face = [at(0, 0), at(1, 0), at(1, 1), at(0, 0), at(1, 1), at(0, 1)];
                geometry.indices.extend(face);
            }
        }
        geometry.sections.push(Section {
            material: band as _,
            first,
            count: geometry.indices.len() as u32 - first,
        });
    }
    // Há detalhe até o bloco, e cada nível é a média do anterior: uma leitura mais borrada
    // ou mais nítida que a da placa muda a cor.
    let speck = |u: f32, v: f32| ((u * 91.7 + v * 53.3).sin() * 437.58).fract() * 0.2;
    let texture =
        |encoding, paint: &dyn Fn(f32, f32) -> [f32; 4], block: fn([f32; 4]) -> [u8; 16]| {
            let info = cosmos_assets::Texture {
                name: String::new(),
                encoding,
                width: 256,
                height: 256,
                mips: 7,
            };
            let across = |level: u32| info.level(level).0 as usize / 4;
            let turn = |i: usize| (i as f32 + 0.5) / across(0) as f32 * std::f32::consts::TAU;
            let cells =
                (0..across(0) * across(0)).map(|i| paint(turn(i % across(0)), turn(i / across(0))));
            let mut cells: Vec<_> = cells.map(Vec4::from).collect();
            let mut mips: Vec<Vec<u8>> = Vec::new();
            for level in 0..info.mips {
                mips.push(cells.iter().flat_map(|c| block(c.to_array())).collect());
                let (wide, half) = (across(level), across(level) / 2);
                let four = |i: usize| {
                    let first = i / half * 2 * wide + i % half * 2;
                    [0, 1, wide, wide + 1].map(|step| cells[first + step])
                };
                cells = (0..half * half)
                    .map(|i| four(i).into_iter().sum::<Vec4>() / 4.)
                    .collect();
            }
            (info, mips)
        };
    let color = |u: f32, v: f32| {
        let hole = if (u * 2.).sin() * (v * 2.).sin() > 0.6 {
            0.
        } else {
            1.
        };
        let speck = speck(u, v);
        [
            0.6 + 0.2 * u.sin() + speck,
            0.6 + 0.2 * v.cos() + speck,
            0.5,
            hole,
        ]
    };
    let color = texture(Encoding::Color, &color, plain);
    let relief = |u: f32, v: f32| {
        [
            0.3 * (u * 2.).sin() + speck(u, v),
            0.3 * (v * 2.).cos() - speck(v, u),
            0.,
            0.,
        ]
    };
    let relief = texture(Encoding::Normal, &relief, leaning);
    let materials = [Surface::Opaque, Surface::Cutout, Surface::Leaf].map(|surface| {
        let mut textures = [None; 5];
        (textures[ALBEDO], textures[NORMAL]) = (Some(0), Some(1));
        Material {
            surface,
            double_sided: surface != Surface::Opaque,
            textures,
            ..Default::default()
        }
    });
    let mesh = Mesh {
        low: [-6., -0.9, -6.],
        high: [6., 0.9, 6.],
        lods: vec![Lod {
            error: 0.,
            vertices: geometry.positions.len() as u32,
            indices: geometry.indices.len() as u32,
        }],
        ..Default::default()
    };
    let (textures, mips) = [color, relief].into_iter().unzip();
    Package {
        catalog: cosmos_assets::Catalog {
            textures,
            materials: materials.into(),
            meshes: vec![mesh],
            ..Default::default()
        },
        geometry: vec![vec![geometry]],
        mips,
        ..Default::default()
    }
}

/// Lugar para `copies` cópias de cada um.
fn room(packages: &[&Package], copies: u32) -> Limits {
    let mut limits = Limits {
        geometry: Capacity {
            vertices: 0,
            skinned: 100,
            indices: 0,
            influences: 100,
        },
        world: Crowding {
            models: 0,
            placements: 0,
            batches: 0,
            copies: 0,
        },
        movers: 16,
        joints: 16,
        dents: 0,
        views: 2,
        textures: u32::MAX,
    };
    for package in packages {
        limits.admit(&package.catalog, &[copies]);
    }
    limits
}

#[test]
fn a_pixel_painted_once_matches_the_drawn_triangle() {
    let package = hill(60);
    let mut studio = Studio::lit(room(&[&package], 5), BARE);
    let model = studio.load(&package);
    // Cópias juntas num lote só: a conta dos triângulos tem de recomeçar em cada uma. Uma
    // está de cabeça para baixo e mostra o avesso das faixas de dois lados.
    let places = [
        (vec3(0., 0., 0.), Quat::from_rotation_y(0.4), 1.),
        (vec3(9., 0.4, -6.), Quat::from_rotation_y(2.1), 0.7),
        (vec3(-8., 1., -5.), Quat::from_rotation_z(0.6), 0.8),
        (vec3(2., 5., -9.), Quat::from_rotation_x(2.6), 0.6),
        (vec3(-3., 0.6, 4.), Quat::from_rotation_x(0.5), 0.15),
    ]
    .map(|(at, turn, scale)| {
        Affine3A::from_scale_rotation_translation(Vec3::splat(scale), turn, at)
    });
    let tint = |i: usize| [255 - 20 * i as u8, 200, 130 + 25 * i as u8, 255];
    let (view, lens) = look(vec3(0.5, 3.2, 8.), vec3(0., 0.4, -1.));
    let film = Film::new(&studio.device);
    let mut shots = Vec::new();
    for alive in [false, true] {
        if !alive {
            let row = [0, 1, 2, 3, 4].map(|i| Placement {
                model,
                place: places[i],
                tint: tint(i),
                ..Default::default()
            });
            let queue = studio.queue.clone();
            let group = studio.engine.insert(&queue, &row).unwrap();
            studio.engine.begin(&queue, &[view], lens, after(0.02));
            shots.push(studio.film(&film));
            studio.engine.remove(&queue, group);
            continue;
        }
        studio
            .engine
            .begin(&studio.queue, &[view], lens, after(0.02));
        for (i, place) in places.into_iter().enumerate() {
            let mover = Mover {
                model,
                place,
                tint: tint(i),
                ..Default::default()
            };
            studio.engine.add(&mover, &mut Trail::settled(0));
        }
        shots.push(studio.film(&film));
    }
    let [(painted, near), (drawn, far)] = &shots[..] else {
        unreachable!()
    };
    assert_eq!(near, far);
    let covered = near.iter().filter(|depth| **depth > 0.).count();
    let mut apart = [0; 256];
    for (a, b) in painted.iter().zip(drawn) {
        let most = (0..3).map(|c| a[c].abs_diff(b[c])).max().unwrap();
        apart[usize::from(most)] += 1;
    }
    let beyond = |limit: usize| apart[limit + 1..].iter().sum::<usize>();
    let counts = [1, 2, 4, 8, 16].map(beyond);
    eprintln!("{covered} pixels; diferentes por mais de 1, 2, 4, 8 e 16: {counts:?}");
    assert!(covered > 40_000);
    assert!(
        counts[2] * 15 < covered && counts[3] * 100 < covered,
        "{counts:?}"
    );
}

#[test]
fn a_cut_mesh_keeps_every_triangle() {
    let whole = hill(200);
    let mut parts = whole.clone();
    cut(&mut parts);
    let sorted = |package: &Package| {
        let geometry = &package.geometry[0][0];
        let mut faces = Vec::new();
        for section in &geometry.sections {
            let range = section.first as usize..(section.first + section.count) as usize;
            let own = geometry.indices[range].as_chunks::<3>().0;
            faces.extend(own.iter().map(|face| (section.material, *face)));
        }
        faces.sort_unstable();
        faces
    };
    assert_eq!(sorted(&whole), sorted(&parts));
    let sections = &parts.geometry[0][0].sections;
    assert!(sections.len() > 9, "{}", sections.len());
    let sizes = sections.iter().map(|section| section.count as usize / 3);
    assert!(sizes.clone().all(|size| (MOST / 2..=MOST).contains(&size)));
    let mut limits = room(&[], 0);
    limits.admit(&parts.catalog, &[1]);
    assert!(limits.world.batches as usize >= sections.len() * 2);
}

#[test]
fn a_piece_out_of_view_is_skipped_and_still_casts() {
    let whole = hill(200);
    let mut parts = whole.clone();
    cut(&mut parts);
    let mut studio = Studio::lit(room(&[&whole, &parts], 1), BARE);
    let models = [&whole, &parts].map(|package| studio.load(package));
    let place = Affine3A::from_rotation_y(0.3);
    let sun = View {
        matrix: Mat4::orthographic_rh(-9., 9., -9., 9., 0.1, 40.)
            * Mat4::look_at_rh(vec3(6., 15., 4.), Vec3::ZERO, Vec3::Y),
        shadow: true,
        ..Default::default()
    };
    let film = Film::new(&studio.device);
    let queue = studio.queue.clone();
    let mut fewest = usize::MAX;
    // De perto, girando depressa: a cada quadro a vista cai em outro canto do morro.
    for turn in 0..12 {
        let angle = turn as f32 * 0.9;
        let eye = vec3(angle.cos() * 2., 1.9, angle.sin() * 2.);
        let (view, lens) = look(eye, eye + vec3((angle * 1.7).sin() * 3., -1.6, 2.));
        let shots = models.map(|model| {
            let row = [Placement {
                model,
                place,
                ..Default::default()
            }];
            let group = studio.engine.insert(&queue, &row).unwrap();
            let views = [view, sun];
            studio.engine.begin(&queue, &views, lens, after(0.02));
            let (color, depth) = studio.film(&film);
            let lists = [List::Main, List::Shadow(1)].map(|list| studio.list(list).len());
            let map = studio.shoot(Stage::Shadow, 1).1;
            studio.engine.remove(&queue, group);
            (color, depth, map, lists)
        });
        let [a, b] = &shots;
        assert_eq!(a.1, b.1, "profundidade na volta {turn}");
        assert_eq!(a.2, b.2, "sombra na volta {turn}");
        // Quem pinta é o mesmo triângulo, com outro número.
        assert_eq!(a.0, b.0, "cor na volta {turn}");
        let model = &studio.engine.models[models[1]];
        let pieces = &model.levels[0].parts;
        let seen = |matrix| {
            pieces
                .iter()
                .filter(|p| inside(matrix, p.bounds, place))
                .count()
        };
        let [listed, cast] = b.3;
        let least = seen(view.matrix);
        assert!((least..=least + 2).contains(&listed), "{listed} de {least}");
        assert_eq!(cast, seen(sun.matrix));
        fewest = fewest.min(listed);
    }
    let all = studio.engine.models[models[1]].levels[0].parts.len();
    assert!(fewest * 2 < all, "{fewest} de {all}");
}
