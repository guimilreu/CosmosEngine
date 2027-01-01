//! Custo de uma multidão: nenhuma alocação por quadro e tempo medido.

#[allow(dead_code)]
#[path = "../src/human.rs"]
mod human;

use cosmos_animation::*;
use glam::{Quat, Vec3};
use std::{
    alloc::{GlobalAlloc, Layout, System},
    cell::Cell,
    sync::Arc,
    time::Instant,
};

struct Counting;
thread_local! {
    static ALLOCATIONS: Cell<usize> = const { Cell::new(0) };
}
// SAFETY: repassa cada chamada, sem mudança, ao alocador do sistema.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let _ = ALLOCATIONS.try_with(|count| count.set(count.get() + 1));
        unsafe { System.alloc(layout) }
    }
    unsafe fn dealloc(&self, pointer: *mut u8, layout: Layout) {
        unsafe { System.dealloc(pointer, layout) }
    }
}
#[global_allocator]
static ALLOCATOR: Counting = Counting;

fn rig() -> Arc<Rig> {
    let skeleton = human::skeleton();
    let clips = vec![
        human::idle(&skeleton),
        human::walk(&skeleton, 1.4, 0.5),
        human::walk(&skeleton, 3.5, 0.45),
        human::walk(&skeleton, 0.7, 0.4),
    ];
    let state = |motion| State {
        motion,
        settle: 0.1,
        then: None,
    };
    let states = vec![
        state(Motion::Gait(Gait::new(&clips, 0, &[1, 2]).unwrap())),
        state(Motion::Gait(Gait::new(&clips, 0, &[3]).unwrap())),
        state(Motion::Timed { clip: 1, speed: 1. }),
    ];
    let mask = skeleton.mask(&[("Spine1", 0.5), ("LeftArm", 1.)]).unwrap();
    let body = Body::human(skeleton).unwrap();
    assert!(body.legs.is_some() && body.arms.is_some() && body.gaze.is_some());
    Arc::new(Rig::new(body, clips, states, vec![mask]).unwrap())
}

/// Pior caso plausível: todos andando entre duas passadas, com camada de
/// braços, olhar, pés travados, uma mão presa e uma troca de postura a cada meio segundo.
fn frame(crowd: &mut [Animator], frame: usize) {
    let dt = 1. / 60.;
    for (i, animator) in crowd.iter_mut().enumerate() {
        let speed = 1.8 + 0.4 * (i as f32).sin();
        let seconds = frame as f32 * dt;
        let state = (frame + i * 7) / 30 % 2;
        animator.request(0, Some(state as u16));
        animator.request(1, Some(2));
        let root = Transform::new(Quat::IDENTITY, Vec3::new(i as f32, 0., -speed * seconds));
        let grip = Transform::new(Quat::IDENTITY, Vec3::new(-0.2, 1.2, -0.3));
        animator.update(&Input {
            dt,
            root,
            moved: speed * dt,
            speed,
            look: Some(Vec3::new(0., 1.6, -100.)),
            ground: Some([0., -0.02]),
            hands: [Some(root * grip), None],
            ..Default::default()
        });
    }
}

#[test]
fn a_crowd_allocates_nothing_per_frame() {
    let rig = rig();
    let mut crowd: Vec<_> = (0..40).map(|_| Animator::new(rig.clone(), 0)).collect();
    let before = ALLOCATIONS.get();
    for i in 0..120 {
        frame(&mut crowd, i);
    }
    assert_eq!(ALLOCATIONS.get() - before, 0);
}

/// `cargo test --release -p cosmos_animation -- --ignored --nocapture`
#[test]
#[ignore = "medição, e não verificação"]
fn bench_forty_characters() {
    let rig = rig();
    let joints = rig.skeleton().len();
    let mut crowd: Vec<_> = (0..40).map(|_| Animator::new(rig.clone(), 0)).collect();
    for i in 0..60 {
        frame(&mut crowd, i);
    }
    let mut times: Vec<f64> = (60..2060)
        .map(|i| {
            let start = Instant::now();
            frame(&mut crowd, i);
            start.elapsed().as_secs_f64() * 1e6
        })
        .collect();
    times.sort_by(f64::total_cmp);
    let at = |part: f64| times[(times.len() as f64 * part) as usize];
    println!(
        "40 personagens de {joints} juntas: p50 {:.0} µs, p95 {:.0} µs, mínimo {:.0} µs por quadro",
        at(0.5),
        at(0.95),
        times[0]
    );
    let bytes: usize = rig
        .clips()
        .iter()
        .map(|clip| (clip.data().rotations.len() + clip.data().offsets.len()) * 6)
        .sum();
    println!("{} clipes em {bytes} bytes", rig.clips().len());
}
