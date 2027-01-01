use cosmos_physics::{
    Capsule, MoveResult, Obb, capsule_vs_capsule, move_capsule, overlaps, ray_vs_obb,
    segment_blocked,
};
use cosmos_physics::{Quat, Vec3};

const DT: f32 = 0.05;
const GRAVITY: f32 = 9.8;

fn aabb(min: Vec3, max: Vec3) -> Obb {
    Obb {
        center: (min + max) * 0.5,
        half_extents: (max - min) * 0.5,
        rotation: Quat::IDENTITY,
    }
}

fn capsule(base: Vec3, height: f32) -> Capsule {
    Capsule {
        base,
        radius: 0.3,
        height,
    }
}

/// Simula `steps` ticks, aplicando gravidade se pedido; devolve o histórico.
fn simulate(
    start: Capsule,
    horizontal: Vec3,
    gravity: bool,
    steps: usize,
    solids: &[Obb],
    floor_y: Option<f32>,
) -> Vec<MoveResult> {
    let mut c = start;
    let mut v = horizontal;
    let mut out = Vec::with_capacity(steps);
    for _ in 0..steps {
        if gravity {
            v.y -= GRAVITY * DT;
        }
        v.x = horizontal.x;
        v.z = horizontal.z;
        let r = move_capsule(&c, v, DT, solids, &[], floor_y);
        c.base = r.base;
        v = r.velocity;
        out.push(r);
    }
    out
}

fn wall_at_z(z_face: f32, thickness: f32) -> Obb {
    aabb(
        Vec3::new(-50.0, 0.0, z_face - thickness),
        Vec3::new(50.0, 3.0, z_face),
    )
}

#[test]
fn walking_into_wall_stops_at_contact() {
    let wall = wall_at_z(-3.0, 0.15);
    let limit = -3.0 + 0.3;
    let hist = simulate(
        capsule(Vec3::ZERO, 1.8),
        Vec3::new(0.0, 0.0, -8.0),
        false,
        100,
        &[wall],
        Some(0.0),
    );
    for r in &hist {
        assert!(r.base.z >= limit - 1e-3, "atravessou: {:?}", r.base);
    }
    let last = hist.last().unwrap();
    assert!((last.base.z - limit).abs() < 0.01, "{:?}", last.base);
    assert!(last.velocity.z.abs() < 1e-4);
}

#[test]
fn sliding_along_wall_keeps_tangential_motion() {
    let wall = wall_at_z(-3.0, 0.15);
    let s = std::f32::consts::FRAC_1_SQRT_2 * 8.0;
    let hist = simulate(
        capsule(Vec3::ZERO, 1.8),
        Vec3::new(s, 0.0, -s),
        false,
        100,
        &[wall],
        Some(0.0),
    );
    let last = hist.last().unwrap();
    assert!(hist.iter().all(|r| r.base.z >= -2.7 - 1e-3));
    // 100 ticks a ~5.66 m/s em X: deslizamento quase sem perda.
    assert!(last.base.x > 25.0, "{:?}", last.base);
    assert!((last.base.z + 2.7).abs() < 0.01);
}

#[test]
fn gravity_settles_on_exact_floor() {
    let hist = simulate(
        capsule(Vec3::new(0.0, 2.0, 0.0), 1.8),
        Vec3::ZERO,
        true,
        100,
        &[],
        Some(0.0),
    );
    for r in &hist[60..] {
        assert_eq!(r.base.y, 0.0);
        assert!(r.grounded);
        assert_eq!(r.velocity.y, 0.0);
    }
}

#[test]
fn landing_on_table_is_grounded() {
    let table = aabb(Vec3::new(-0.5, 0.0, -0.5), Vec3::new(0.5, 0.75, 0.5));
    let hist = simulate(
        capsule(Vec3::new(0.0, 2.0, 0.0), 1.8),
        Vec3::ZERO,
        true,
        100,
        &[table],
        Some(0.0),
    );
    for r in &hist[60..] {
        assert!((r.base.y - 0.75).abs() < 1e-3, "{:?}", r.base);
        assert!(r.grounded);
        assert_eq!(r.velocity.y, 0.0);
    }
    // Parado sem gravidade aplicada continua apoiado (sonda de 2 cm).
    let resting = capsule(hist.last().unwrap().base, 1.8);
    let r = move_capsule(&resting, Vec3::ZERO, DT, &[table], &[], Some(0.0));
    assert!(r.grounded);
    assert_eq!(r.base, resting.base);
}

#[test]
fn thin_glass_is_not_tunneled() {
    let glass = wall_at_z(-2.0, 0.01);
    let hist = simulate(
        capsule(Vec3::ZERO, 1.8),
        Vec3::new(0.0, 0.0, -8.0),
        false,
        100,
        &[glass],
        Some(0.0),
    );
    assert!(hist.iter().all(|r| r.base.z >= -1.7 - 1e-3));
}

fn gap_boxes(gap: f32) -> [Obb; 2] {
    let h = gap * 0.5;
    [
        aabb(Vec3::new(-3.0, 0.0, -2.0), Vec3::new(-h, 2.0, -1.0)),
        aabb(Vec3::new(h, 0.0, -2.0), Vec3::new(3.0, 2.0, -1.0)),
    ]
}

#[test]
fn gap_passable_only_when_wide_enough() {
    let v = Vec3::new(0.0, 0.0, -4.0);
    let wide = simulate(
        capsule(Vec3::ZERO, 1.8),
        v,
        false,
        40,
        &gap_boxes(0.7),
        Some(0.0),
    );
    assert!(wide.last().unwrap().base.z < -3.0);

    let narrow = simulate(
        capsule(Vec3::ZERO, 1.8),
        v,
        false,
        40,
        &gap_boxes(0.5),
        Some(0.0),
    );
    assert!(
        narrow.iter().all(|r| r.base.z > -1.0),
        "{:?}",
        narrow.last().unwrap().base
    );
}

#[test]
fn crouch_passes_under_low_obstacle() {
    let beam = aabb(Vec3::new(-5.0, 1.3, -2.0), Vec3::new(5.0, 2.5, -1.0));
    let v = Vec3::new(0.0, 0.0, -4.0);
    let crouched = simulate(capsule(Vec3::ZERO, 1.2), v, true, 40, &[beam], Some(0.0));
    assert!(crouched.last().unwrap().base.z < -3.0);

    let standing = simulate(capsule(Vec3::ZERO, 1.8), v, true, 40, &[beam], Some(0.0));
    assert!(standing.iter().all(|r| r.base.z >= -0.7 - 1e-3));
}

#[test]
fn overlaps_detects_boxes_and_capsules() {
    let wall = wall_at_z(-1.0, 0.15);
    let c = capsule(Vec3::new(0.0, 0.0, -0.8), 1.8);
    assert!(overlaps(&c, &[wall], &[], 0.01));
    assert!(!overlaps(&c, &[wall], &[], 0.2));
    let free = capsule(Vec3::ZERO, 1.8);
    assert!(!overlaps(&free, &[wall], &[], 0.0));
    let other = capsule(Vec3::new(0.4, 0.0, 0.0), 1.8);
    assert!(overlaps(&free, &[], &[other], 0.01));
    let far = capsule(Vec3::new(0.7, 0.0, 0.0), 1.8);
    assert!(!overlaps(&free, &[], &[far], 0.0));
}

#[test]
fn ray_vs_obb_cases() {
    let b = aabb(Vec3::new(-1.0, -1.0, -1.0), Vec3::new(1.0, 1.0, 1.0));
    let x = Vec3::new(1.0, 0.0, 0.0);
    let hit = ray_vs_obb(Vec3::new(-5.0, 0.0, 0.0), x, 10.0, &b).unwrap();
    assert!((hit - 4.0).abs() < 1e-5);
    assert!(ray_vs_obb(Vec3::new(-5.0, 2.0, 0.0), x, 10.0, &b).is_none());
    assert!(ray_vs_obb(Vec3::new(-5.0, 0.0, 0.0), x, 3.0, &b).is_none());
    assert!(ray_vs_obb(Vec3::new(5.0, 0.0, 0.0), x, 10.0, &b).is_none());
    assert_eq!(ray_vs_obb(Vec3::new(0.5, 0.0, 0.0), x, 10.0, &b), Some(0.0));

    let rotated = Obb {
        rotation: Quat::from_rotation_y(std::f32::consts::FRAC_PI_4),
        ..b
    };
    let t = ray_vs_obb(Vec3::new(-5.0, 0.0, 0.0), x, 10.0, &rotated).unwrap();
    assert!((t - (5.0 - std::f32::consts::SQRT_2)).abs() < 1e-4, "{t}");
    // Passa ao lado do canto girado, mas cruzaria a caixa alinhada.
    assert!(ray_vs_obb(Vec3::new(-5.0, 0.0, 1.2), x, 10.0, &rotated).is_some());
    assert!(ray_vs_obb(Vec3::new(-5.0, 0.0, 1.5), x, 10.0, &rotated).is_none());
    assert!(
        ray_vs_obb(
            Vec3::new(-5.0, 0.0, 0.0),
            x,
            10.0,
            &aabb(Vec3::new(-1.0, -1.0, 1.1), Vec3::new(1.0, 1.0, 2.0))
        )
        .is_none()
    );
}

#[test]
fn segment_blocked_cases() {
    let wall = wall_at_z(-3.0, 0.15);
    let eye = Vec3::new(0.0, 1.6, 0.0);
    assert!(segment_blocked(eye, Vec3::new(0.0, 1.6, -6.0), &[wall]));
    assert!(!segment_blocked(eye, Vec3::new(0.0, 1.6, -2.0), &[wall]));
    // Por cima do muro (topo em 3 m).
    assert!(!segment_blocked(
        Vec3::new(0.0, 3.5, 0.0),
        Vec3::new(0.0, 3.5, -6.0),
        &[wall]
    ));
    assert!(!segment_blocked(eye, eye, &[]));
}

#[test]
fn capsules_pushed_apart_horizontally() {
    let other = capsule(Vec3::new(0.2, 0.0, 0.0), 1.8);
    let c = capsule(Vec3::new(0.0, 0.5, 0.0), 1.8);
    let r = move_capsule(&c, Vec3::ZERO, DT, &[], &[other], None);
    assert_eq!(r.base.y, 0.5);
    assert!(r.base.x < -0.39, "{:?}", r.base);
    assert!(!overlaps(&capsule(r.base, 1.8), &[], &[other], 0.0));

    let (n, depth) = capsule_vs_capsule(
        &capsule(Vec3::ZERO, 1.8),
        &capsule(Vec3::new(0.0, 1.0, 0.0), 1.8),
    )
    .unwrap();
    assert_eq!(n, Vec3::new(1.0, 0.0, 0.0));
    assert!((depth - 0.6).abs() < 1e-6);
}

#[test]
fn deterministic_over_200_steps() {
    let solids = [
        wall_at_z(-3.0, 0.15),
        aabb(Vec3::new(1.0, 0.0, -2.0), Vec3::new(2.0, 0.75, -1.0)),
        Obb {
            center: Vec3::new(-1.5, 1.0, -1.5),
            half_extents: Vec3::new(0.5, 1.0, 0.3),
            rotation: Quat::from_rotation_y(0.7),
        },
    ];
    let others = [capsule(Vec3::new(0.5, 0.0, -1.0), 1.8)];
    let run = || {
        let mut c = capsule(Vec3::new(0.0, 1.0, 0.0), 1.8);
        let mut v = Vec3::ZERO;
        let mut bits = Vec::new();
        for i in 0..200 {
            let a = i as f32 * 0.1;
            v = Vec3::new(a.sin() * 6.0, v.y - GRAVITY * DT, a.cos() * -6.0);
            let r = move_capsule(&c, v, DT, &solids, &others, Some(0.0));
            c.base = r.base;
            v = r.velocity;
            bits.push([r.base.x, r.base.y, r.base.z, v.x, v.y, v.z].map(f32::to_bits));
            bits.push([r.grounded as u32, r.hit_ceiling as u32, 0, 0, 0, 0]);
        }
        bits
    };
    assert_eq!(run(), run());
}

#[test]
fn obb_overlap_ignores_touching_faces_and_detects_rotated_overlap() {
    use cosmos_physics::obb_vs_obb;
    let unit = |center: Vec3, yaw: f32| Obb {
        center,
        half_extents: Vec3::new(0.5, 0.5, 0.5),
        rotation: Quat::from_rotation_y(yaw),
    };
    let a = unit(Vec3::ZERO, 0.0);
    assert!(obb_vs_obb(&a, &unit(Vec3::new(0.9, 0.0, 0.0), 0.0), 1e-3));
    assert!(
        !obb_vs_obb(&a, &unit(Vec3::new(1.0, 0.0, 0.0), 0.0), 1e-3),
        "faces encostadas"
    );
    assert!(
        !obb_vs_obb(&a, &unit(Vec3::new(0.0, 1.0, 0.0), 0.0), 1e-3),
        "apoiada em cima"
    );
    // Girada 45°, a quina avança √2/2 ≈ 0,707: a 1,1 de distância encosta, a 1,15 não.
    assert!(obb_vs_obb(
        &a,
        &unit(Vec3::new(1.1, 0.0, 0.0), std::f32::consts::FRAC_PI_4),
        1e-3
    ));
    assert!(!obb_vs_obb(
        &a,
        &unit(Vec3::new(1.25, 0.0, 0.0), std::f32::consts::FRAC_PI_4),
        1e-3
    ));
}

#[test]
fn flat_separation_is_the_shortest_way_out() {
    use cosmos_physics::flat_separation;
    let wall = Obb {
        center: Vec3::ZERO,
        half_extents: Vec3::new(5.0, 1.0, 0.1),
        rotation: Quat::IDENTITY,
    };
    let car = |z: f32, yaw: f32| Obb {
        center: Vec3::new(0.0, 0.5, z),
        half_extents: Vec3::new(1.0, 0.9, 2.5),
        rotation: Quat::from_rotation_y(yaw),
    };
    let (n, depth) = flat_separation(&car(2.55, 0.0), &wall).unwrap();
    assert!((n.z - 1.0).abs() < 1e-5 && (depth - 0.05).abs() < 1e-4);
    assert!(flat_separation(&car(2.7, 0.0), &wall).is_none());
    // De raspão, quase paralelo à parede: sai pela normal dela, não pela lateral do carro.
    let grazing = car(1.2, 1.4);
    let (n, depth) = flat_separation(&grazing, &wall).unwrap();
    assert!(n.z > 0.99);
    let out = Obb {
        center: grazing.center + n * (depth + 1e-3),
        ..grazing
    };
    assert!(flat_separation(&out, &wall).is_none());
}

mod rigid {
    use super::*;
    use cosmos_physics::rigid::{Against, RigidBody, Solid, Surface, settle, step_bodies};

    const WOOD: Surface = Surface {
        friction: 0.5,
        restitution: 0.3,
        rolling: 0.02,
    };

    fn crate_at(center: Vec3, half: Vec3, mass_kg: f32) -> RigidBody {
        RigidBody {
            center,
            rotation: Quat::IDENTITY,
            half_extents: half,
            round: None,
            velocity: Vec3::ZERO,
            spin: Vec3::ZERO,
            mass_kg,
            surface: WOOD,
            asleep: false,
        }
    }

    fn wall(min: Vec3, max: Vec3) -> Solid {
        Solid {
            obb: aabb(min, max),
            surface: WOOD,
        }
    }

    fn run(bodies: &mut [RigidBody], solids: &[Solid], steps: usize) {
        for _ in 0..steps {
            step_bodies(bodies, solids, 0.0, &[WOOD; 16], DT);
        }
    }

    #[test]
    fn falls_at_gravity_then_rests_flat_on_the_floor_or_the_table() {
        let table = wall(Vec3::new(2.0, 0.0, -0.5), Vec3::new(3.0, 0.9, 0.5));
        let half = Vec3::new(0.1, 0.05, 0.2);
        let mut b = [
            crate_at(Vec3::new(0.0, 2.0, 0.0), half, 1.0),
            crate_at(Vec3::new(2.5, 2.0, 0.0), half, 1.0),
        ];
        run(&mut b, &[table], 10);
        // Meio segundo de queda livre: 1,23 m.
        assert!((b[0].center.y - 0.77).abs() < 0.06, "{:?}", b[0].center);
        run(&mut b, &[table], 40);
        let out = step_bodies(&mut b, &[table], 0.0, &[WOOD; 2], DT);
        assert_eq!(out[0].support, Some(Against::Floor));
        assert_eq!(out[1].support, Some(Against::Solid(0)));
        for (body, top) in b.iter_mut().zip([0.0, 0.9]) {
            assert!(body.velocity.length() < 0.05 && body.spin.length() < 0.1);
            settle(body, top);
            assert!((body.center.y - top - 0.05).abs() < 1e-5, "{body:?}");
        }
    }

    /// Lata: 8 cm de diâmetro, 11 de altura.
    fn can(center: Vec3) -> RigidBody {
        RigidBody {
            round: Some(1),
            ..crate_at(center, Vec3::new(0.04, 0.055, 0.04), 0.45)
        }
    }

    fn on_side(center: Vec3, yaw: f32) -> RigidBody {
        let half = std::f32::consts::FRAC_PI_4;
        let tipped = Quat {
            x: half.sin(),
            w: half.cos(),
            ..Quat::IDENTITY
        };
        RigidBody {
            rotation: (Quat::from_rotation_y(yaw) * tipped).normalized(),
            ..can(center)
        }
    }

    /// De lado, a lata rola sem escorregar e o piso a para; de pé, só escorrega.
    #[test]
    fn a_can_rolls_on_its_side_and_stops() {
        for yaw in [0.0, 0.7] {
            let way = Quat::from_rotation_y(yaw).rotate(Vec3::new(1.0, 0.0, 0.0));
            let mut b = [on_side(Vec3::new(0.0, 0.04, 0.0), yaw)];
            b[0].velocity = way * 1.0;
            run(&mut b, &[], 20);
            let (v, w) = (b[0].velocity.length(), b[0].spin.length());
            assert!((w * 0.04 - v).abs() < 0.05, "rola: {v} m/s, {w} rad/s");
            run(&mut b, &[], 280);
            let far = b[0].center.dot(way);
            // Escorregando pararia em 10 cm.
            assert!((1.0..4.0).contains(&far), "{far} m");
            assert!(
                (b[0].center - way * far).length() < 0.15,
                "{:?}",
                b[0].center
            );
            assert!(
                b[0].velocity.length() < 0.02 && b[0].spin.length() < 0.5,
                "{:?}",
                b[0]
            );
            assert!((b[0].center.y - 0.04).abs() < 2e-3);
            let before = b[0];
            settle(&mut b[0], 0.0);
            assert!(
                before
                    .rotation
                    .rotate(Vec3::UP)
                    .dot(b[0].rotation.rotate(Vec3::UP))
                    > 0.999
            );
            assert!((b[0].center.y - 0.04).abs() < 1e-4, "{:?}", b[0].center);
        }
        let mut b = [can(Vec3::new(0.0, 0.055, 0.0))];
        b[0].velocity = Vec3::new(0.5, 0.0, 0.0);
        run(&mut b, &[], 60);
        assert!(b[0].center.x < 0.1, "{:?}", b[0].center);
        assert!(b[0].rotation.rotate(Vec3::UP).y > 0.999);
    }

    /// Rola pelo tampo, passa da beirada e cai; bate na parede e não entra nela.
    #[test]
    fn a_can_rolls_off_the_table_and_stops_at_the_wall() {
        let solids = [
            wall(Vec3::new(-1.0, 0.0, -0.5), Vec3::new(0.5, 0.9, 0.5)),
            wall(Vec3::new(1.6, 0.0, -1.0), Vec3::new(1.62, 2.5, 1.0)),
        ];
        let mut b = [on_side(Vec3::new(0.0, 0.94, 0.0), 0.0)];
        b[0].velocity = Vec3::new(1.2, 0.0, 0.0);
        run(&mut b, &solids, 4);
        assert!(
            (b[0].center.y - 0.94).abs() < 5e-3,
            "no tampo: {:?}",
            b[0].center
        );
        for _ in 0..300 {
            run(&mut b, &solids, 1);
            assert!(b[0].center.x < 1.6 - 0.035, "{:?}", b[0].center);
        }
        assert!(b[0].center.x > 0.5 && b[0].center.y < 0.06, "{:?}", b[0]);
    }

    #[test]
    fn cans_stack_and_lie_side_by_side() {
        let mut b: Vec<_> = (0..3)
            .map(|i| can(Vec3::new(0.0, 0.06 + 0.115 * i as f32, 0.0)))
            .collect();
        b.push(on_side(Vec3::new(1.0, 0.04, 0.0), 0.0));
        b.push(on_side(Vec3::new(1.079, 0.04, 0.0), 0.0));
        run(&mut b, &[], 100);
        for (i, body) in b[..3].iter().enumerate() {
            let y = 0.055 + 0.11 * i as f32;
            assert!((body.center.y - y).abs() < 0.01, "{i}: {:?}", body.center);
            assert!(body.velocity.length() < 0.05, "{i}: {:?}", body.velocity);
        }
        let apart = b[4].center.x - b[3].center.x;
        assert!((0.078..0.2).contains(&apart), "{apart}");
    }

    #[test]
    fn slides_with_friction_and_stops() {
        let mut b = [crate_at(
            Vec3::new(0.0, 0.05, 0.0),
            Vec3::new(0.2, 0.05, 0.2),
            1.0,
        )];
        b[0].velocity = Vec3::new(3.0, 0.0, 0.0);
        run(&mut b, &[], 60);
        // v²/2μg = 0,92 m.
        assert!((b[0].center.x - 0.92).abs() < 0.12, "{:?}", b[0].center);
    }

    #[test]
    fn five_boxes_stay_stacked() {
        let half = Vec3::new(0.15, 0.1, 0.15);
        let mut b: Vec<_> = (0..5)
            .map(|i| crate_at(Vec3::new(0.0, 0.11 + 0.22 * i as f32, 0.0), half, 1.0))
            .collect();
        run(&mut b, &[], 100);
        for (i, body) in b.iter().enumerate() {
            let y = 0.1 + 0.2 * i as f32;
            assert!((body.center.y - y).abs() < 0.02, "{i}: {:?}", body.center);
            assert!(body.velocity.length() < 0.05, "{i}: {:?}", body.velocity);
        }
    }

    #[test]
    fn a_hit_wakes_the_sleeper_and_passes_momentum_on() {
        let half = Vec3::new(0.1, 0.1, 0.1);
        let mut b = [
            crate_at(Vec3::new(-0.6, 0.1, 0.0), half, 2.0),
            crate_at(Vec3::new(0.0, 0.1, 0.0), half, 1.0),
            crate_at(Vec3::new(3.0, 0.1, 0.0), half, 1.0),
        ];
        b[0].velocity = Vec3::new(5.0, 0.0, 0.0);
        b[1].asleep = true;
        b[2].asleep = true;
        run(&mut b, &[], 60);
        assert!(!b[1].asleep && b[1].center.x > 0.5, "{:?}", b[1]);
        assert!(b[0].center.x < b[1].center.x);
        assert_eq!(b[2].center, Vec3::new(3.0, 0.1, 0.0), "longe, nem acorda");
        assert!(b[2].asleep);
    }

    /// Sala fechada por vidro de 2 cm: 400 corpos de todo tamanho, a até 20 m/s e girando,
    /// nunca passam o centro para fora nem para baixo do chão. Mesma semente, mesmo resultado.
    #[test]
    fn nothing_crosses_a_thin_pane_and_runs_repeat() {
        let t = 0.02;
        let room = [
            wall(
                Vec3::new(-2.0 - t, 0.0, -2.0 - t),
                Vec3::new(-2.0, 2.5, 2.0 + t),
            ),
            wall(
                Vec3::new(2.0, 0.0, -2.0 - t),
                Vec3::new(2.0 + t, 2.5, 2.0 + t),
            ),
            wall(Vec3::new(-2.0, 0.0, -2.0 - t), Vec3::new(2.0, 2.5, -2.0)),
            wall(Vec3::new(-2.0, 0.0, 2.0), Vec3::new(2.0, 2.5, 2.0 + t)),
            wall(Vec3::new(-2.1, 2.5, -2.1), Vec3::new(2.1, 2.52, 2.1)),
        ];
        let play = |seed: u32| {
            let mut state = seed;
            let mut pick = |lo: f32, hi: f32| {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                lo + (hi - lo) * ((state >> 8) as f32 / (1u32 << 24) as f32)
            };
            let mut b: Vec<_> = (0..8)
                .map(|_| {
                    let half = Vec3::new(pick(0.002, 0.3), pick(0.002, 0.2), pick(0.002, 0.6));
                    let at = Vec3::new(pick(-1.3, 1.3), pick(0.7, 1.8), pick(-1.3, 1.3));
                    let mut body = crate_at(at, half, pick(0.01, 20.0));
                    if pick(0.0, 1.0) < 0.5 {
                        body.half_extents.z = half.x;
                        body.round = Some(1);
                    }
                    let dir = Vec3::new(pick(-1.0, 1.0), pick(-1.0, 1.0), pick(-1.0, 1.0));
                    body.velocity = dir.normalized() * pick(0.0, 20.0);
                    body.spin = Vec3::new(pick(-15.0, 15.0), pick(-15.0, 15.0), pick(-15.0, 15.0));
                    body
                })
                .collect();
            for step in 0..120 {
                step_bodies(&mut b, &room, 0.0, &[WOOD; 8], DT);
                for body in &b {
                    let c = body.center;
                    assert!(
                        c.x.abs() < 2.0 && c.z.abs() < 2.0 && c.y > 0.0 && c.y < 2.5,
                        "semente {seed}, passo {step}: {body:?}"
                    );
                }
            }
            b
        };
        for seed in 1..=50 {
            play(seed);
        }
        assert_eq!(play(7), play(7));
    }
}

/// Lance de escada: uma caixa a 45°, com a face de cima saindo da origem e subindo para −Z.
fn ramp() -> Obb {
    let half = std::f32::consts::FRAC_PI_8;
    let rotation = Quat {
        x: half.sin(),
        y: 0.0,
        z: 0.0,
        w: half.cos(),
    };
    let half_extents = Vec3::new(0.55, 0.12, 1.697);
    Obb {
        center: rotation.rotate(Vec3::new(0.0, -half_extents.y, -half_extents.z)),
        half_extents,
        rotation,
    }
}

#[test]
fn stairs_are_climbed_at_walking_pace_and_hold_who_stops() {
    let solids = [ramp()];
    let start = capsule(Vec3::new(0.0, 0.0, 1.0), 1.75);
    let pace = Vec3::new(0.0, 0.0, -1.5);
    let up = simulate(start, pace, true, 40, &solids, Some(0.0));
    let top = up.last().unwrap();
    assert!(top.base.y > 1.6, "subiu {:?}", top.base);
    assert!(
        (top.base.z + 2.0).abs() < 0.05,
        "perdeu a passada {:?}",
        top.base
    );

    let c = capsule(top.base, 1.75);
    let still = simulate(c, Vec3::ZERO, true, 100, &solids, Some(0.0));
    let rest = still.last().unwrap();
    assert!(
        rest.grounded && rest.base.distance(top.base) < 0.01,
        "{:?}",
        rest.base
    );

    let down = simulate(c, Vec3::new(0.0, 0.0, 1.5), true, 40, &solids, Some(0.0));
    assert!(down.iter().all(|r| r.grounded), "desceu aos pulos");
    assert!(down.last().unwrap().base.y < 0.01);
}

/// Dois pisos encostados: andar por cima da emenda não prende, não pula e não gruda o pé.
#[test]
fn a_seam_between_slabs_is_crossed_with_the_contact_gap() {
    let slabs = [
        aabb(Vec3::new(-1.2, 0.0, -0.6), Vec3::new(0.0, 0.048, 0.6)),
        aabb(Vec3::new(0.0, 0.0, -0.6), Vec3::new(1.2, 0.048, 0.6)),
    ];
    let start = capsule(Vec3::new(-0.75, 0.0481, 0.1), 1.75);
    let pace = Vec3::new(1.5, 0.0, 0.0);
    let hist = simulate(start, pace, true, 20, &slabs, Some(0.0));
    for (i, r) in hist.iter().enumerate() {
        let gap = r.base.y - 0.048;
        assert!(
            r.grounded && gap > 1e-5 && gap < 1e-3,
            "passo {i}: folga {gap}"
        );
        let walked = 0.075 * (i + 1) as f32 - 0.75;
        assert!((r.base.x - walked).abs() < 1e-3, "passo {i}: {:?}", r.base);
    }
}
