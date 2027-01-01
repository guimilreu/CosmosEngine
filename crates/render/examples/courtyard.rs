//! Fotografa o pátio de uma fundição, sem janela. Mostra o mínimo para usar a engine: um
//! mundo desenhado por código, um quadro por vez, e nenhum modelo nem textura além das que
//! vêm aqui.
//!
//! `cargo run --release --example courtyard -- <output.png> [day|rain] [largura altura]`

use cosmos_render::{
    Area, Camera, Changed, Kind, Light, Measure, Mesh, Panes, Picture, Puddle, Quality, Renderer,
    Result, SCALE, Weather, World,
    glam::{Mat4, Vec3, vec3},
    surfaces,
};
use std::{f32::consts::PI, path::Path};

// Famílias de acabamento, da tabela MATERIALS de light.wgsl.
const OAK: f32 = 2.;
const PAINTED_WOOD: f32 = 15.;
const BRICK: f32 = 16.;
const ROOF: f32 = 17.;
const CONCRETE: f32 = 18.;
const PAINTED_METAL: f32 = 22.;
const GALVANIZED: f32 = 27.;
const GLASS: f32 = 28.;
const ASPHALT: f32 = 29.;

/// Uma parede ao longo de X, com vãos: o meio em X, a largura, o pé e a altura de cada um.
fn wall(m: &mut Mesh, [from, to]: [f32; 2], z: f32, height: f32, holes: &[[f32; 4]]) {
    let mut block = |x0: f32, x1: f32, y0: f32, y1: f32| {
        if x1 > x0 && y1 > y0 {
            let center = vec3((x0 + x1) / 2., (y0 + y1) / 2., z);
            m.cuboid(center, vec3(x1 - x0, y1 - y0, 0.3), 0x8f5a45, 0.);
        }
    };
    let mut x = from;
    for &[middle, width, foot, tall] in holes {
        let (left, right) = (middle - width / 2., middle + width / 2.);
        block(x, left, 0., height);
        block(left, right, 0., foot);
        block(left, right, foot + tall, height);
        x = right;
    }
    block(x, to, 0., height);
}

fn window(m: &mut Mesh, x: f32, z: f32) {
    m.finish(PAINTED_METAL, |m| {
        for dx in [-0.75, -0.25, 0.25, 0.75] {
            m.cuboid(vec3(x + dx, 2.3, z), vec3(0.05, 1.8, 0.07), 0x2c3a3a, 0.);
        }
        for y in [1.43, 2., 2.6, 3.17] {
            m.cuboid(vec3(x, y, z), vec3(1.5, 0.05, 0.06), 0x2c3a3a, 0.);
        }
    });
    m.finish(GLASS, |m| {
        m.cuboid(vec3(x, 2.3, z), vec3(1.46, 1.7, 0.012), 0x9fb4b2, 0.);
    });
    m.finish(CONCRETE, |m| {
        m.cuboid(vec3(x, 1.34, z + 0.1), vec3(1.8, 0.1, 0.36), 0x9a948a, 0.);
        m.cuboid(vec3(x, 3.3, z + 0.02), vec3(1.9, 0.2, 0.34), 0x9a948a, 0.);
    });
}

fn crate_of_ore(m: &mut Mesh) {
    m.finish(PAINTED_WOOD, |m| {
        for side in [-0.48, 0.48] {
            for row in 0..4 {
                let y = 0.13 + row as f32 * 0.24;
                m.cuboid(vec3(0., y, side), vec3(1., 0.21, 0.035), 0x7c6547, 0.);
                m.cuboid(vec3(side, y, 0.), vec3(0.035, 0.21, 0.92), 0x735c40, 0.);
            }
        }
    });
    m.finish(OAK, |m| {
        for (x, z) in [(-0.43, -0.43), (0.43, -0.43), (-0.43, 0.43), (0.43, 0.43)] {
            m.cuboid(vec3(x, 0.49, z), vec3(0.06, 0.96, 0.06), 0x6a5238, 0.);
        }
        m.cuboid(vec3(0., 0.985, 0.), vec3(1.02, 0.04, 1.02), 0x80694a, 0.);
    });
}

fn drum(m: &mut Mesh, color: u32) {
    m.finish(PAINTED_METAL, |m| {
        m.rod(vec3(0., 0.01, 0.), vec3(0., 0.88, 0.), 0.285, color, 0.);
        for y in [0.02, 0.3, 0.59, 0.87] {
            m.rod(
                vec3(0., y - 0.012, 0.),
                vec3(0., y + 0.012, 0.),
                0.3,
                color,
                0.,
            );
        }
    });
}

/// O cenário fixo.
fn foundry() -> Mesh {
    let mut m = Mesh::scenery();
    m.sky(Vec3::ZERO, 400.);
    m.finish(ASPHALT, |m| {
        let far = 380.;
        m.quad(
            vec3(-far, 0., far),
            vec3(far, 0., far),
            vec3(far, 0., -far),
            vec3(-far, 0., -far),
            0x55565a,
            0.,
        );
    });
    let windows = [-7.5, -4.5, 4.5, 7.5];
    m.finish(BRICK, |m| {
        let [a, b, c, d] = windows.map(|x| [x, 1.5, 1.4, 1.8]);
        wall(m, [-10., 10.], -6., 5., &[a, b, [0., 3.6, 0., 3.5], c, d]);
        wall(m, [-10., 10.], -16., 5., &[]);
        let turn = Mat4::from_translation(vec3(0., 0., -11.)) * Mat4::from_rotation_y(PI / 2.);
        m.place(turn, |m| {
            wall(m, [-4.85, 4.85], -9.85, 5., &[]);
            wall(m, [-4.85, 4.85], 9.85, 5., &[]);
        });
        // A chaminé, com a base mais larga.
        m.cuboid(vec3(7., 5.6, -12.), vec3(1.5, 11.2, 1.5), 0x86523f, 0.);
        m.cuboid(vec3(7., 11.3, -12.), vec3(1.8, 0.35, 1.8), 0x7a4a39, 0.);
        // O muro do pátio.
        let turn = Mat4::from_translation(vec3(-10., 0., 0.)) * Mat4::from_rotation_y(PI / 2.);
        m.place(turn, |m| wall(m, [-12., 5.84], 0., 2.6, &[]));
    });
    for x in windows {
        window(&mut m, x, -6.);
    }
    m.finish(ROOF, |m| {
        for side in [-1., 1.] {
            let pitch = Mat4::from_translation(vec3(0., 6.1, -11. + side * 2.75))
                * Mat4::from_rotation_x(side * 0.38);
            m.place(pitch, |m| {
                m.cuboid(Vec3::ZERO, vec3(20.9, 0.16, 6.1), 0x54565a, 0.);
            });
        }
    });
    m.finish(CONCRETE, |m| {
        m.cuboid(vec3(0., 0.02, -11.), vec3(19.7, 0.04, 9.7), 0x8d8a84, 0.);
        m.cuboid(vec3(0., 3.64, -5.98), vec3(4.2, 0.28, 0.42), 0x9a948a, 0.);
        m.cuboid(vec3(-9.8, 2.65, 3.08), vec3(0.5, 0.1, 17.84), 0x9a948a, 0.);
    });
    m.finish(GALVANIZED, |m| {
        for x in [-9.6, 9.6] {
            m.rod(vec3(x, 0.1, -5.75), vec3(x, 5., -5.75), 0.05, 0xa8acad, 1.);
        }
        m.rod(
            vec3(-9.9, 5.02, -5.7),
            vec3(9.9, 5.02, -5.7),
            0.07,
            0xa8acad,
            1.,
        );
        for y in [0.16, 0.3, 0.44] {
            m.rod(vec3(2.6, y, -5.1), vec3(6.6, y, -5.1), 0.065, 0x9fa3a5, 1.);
        }
    });
    for (x, y, z, turn) in [
        (-4.6, 0., -4.4, 0.1),
        (-3.4, 0., -4.6, -0.08),
        (-4.1, 1.006, -4.5, 0.3),
        (-6.9, 0., -1.6, 0.5),
    ] {
        let place = Mat4::from_translation(vec3(x, y, z)) * Mat4::from_rotation_y(turn);
        m.repeat("caixote", place, crate_of_ore);
    }
    for (x, z, color) in [
        (3.1, -3.9, 0x2f5a63),
        (3.8, -4.2, 0x8a3d26),
        (3.6, -3.4, 0x2f5a63),
        (-7.9, -2.6, 0x8a3d26),
    ] {
        let key = format!("tambor {color:x}");
        let place = Mat4::from_translation(vec3(x, 0., z));
        m.repeat(&key, place, move |m| drum(m, color));
    }
    m
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let Some(output) = args.first() else {
        return Err("uso: courtyard <output.png> [day|rain] [largura altura]".into());
    };
    let (weather, lights) = match args.get(1).map_or("day", String::as_str) {
        "day" => (
            Weather {
                minute: 560.,
                daylight: 1.,
                rain: 0.,
                wet: 0.35,
            },
            vec![],
        ),
        "rain" => (
            Weather {
                minute: 1290.,
                daylight: 0.06,
                rain: 0.55,
                wet: 1.,
            },
            vec![
                light(1, vec3(2.2, 1.5, 3.2), vec3(-1.6, 0.4, -6.)),
                light(2, vec3(-1.2, 2.6, -14.5), vec3(0.2, 0., -4.)),
            ],
        ),
        other => return Err(format!("não conheço a cena {other}").into()),
    };
    let side = |i: usize, normal| args.get(i).map_or(Ok(normal), |text| text.parse());
    let size = [side(2, 1920)?, side(3, 1080)?];

    let world = World {
        mesh: foundry(),
        area: Area {
            corner: [-16., -20.],
            size: [32., 32.],
            road: None,
        },
        puddles: vec![
            Puddle {
                center: [0.6, -2.2],
                half: [2.6, 1.3],
            },
            Puddle {
                center: [-3.2, 0.6],
                half: [1.7, 0.9],
            },
        ],
        surfaces: surfaces(),
        studio: None,
        measure: Measure::Nothing,
        sculpture: false,
    };
    let look = (Quality::ULTRA, SCALE);
    let mut renderer = pollster::block_on(Renderer::open(None, size, world, &mut (), look))?;
    let camera = Camera {
        eye: vec3(3.4, 1.65, 4.6),
        yaw: -0.42,
        pitch: 0.06,
        fov: 84.,
        roll: 0.,
    };
    let (mut carried, mut actors, plan) = (Mesh::default(), Mesh::default(), Mesh::default());
    // A luz indireta e a exposição assentam nos primeiros quadros.
    const FRAMES: u32 = 90;
    for frame in 0..FRAMES {
        renderer.begin(frame as f32 / 60.);
        let picture = Picture {
            camera: &camera,
            weather,
            lamp: None,
            lights: lights.clone(),
            torch: false,
            carried: &mut carried,
            changed: (frame == 0).then_some(Changed {
                actors: &mut actors,
                plan: &plan,
                fits: false,
            }),
            nearest: f32::INFINITY,
            rearranged: frame == 0,
            glass: false,
        };
        renderer.arrange(picture, |_| {});
        let path = (frame + 1 == FRAMES).then_some(Path::new(output));
        renderer.draw_with(&camera, path, Panes::default(), |_, _, _| {})?;
    }
    renderer.finish_captures()
}

/// Uma lanterna em `at` apontada para `to`.
fn light(owner: u64, at: Vec3, to: Vec3) -> Light {
    Light {
        owner,
        kind: Kind::Torch,
        at,
        way: (to - at).normalize(),
    }
}
