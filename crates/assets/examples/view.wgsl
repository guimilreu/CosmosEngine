// Luz de estúdio do visualizador: um sol com sombra, céu e chão.

struct Studio {
    sun_view: mat4x4f,
    // Direção até o sol.
    sun: vec4f,
    eye: vec4f,
}
@group(0) @binding(0) var<uniform> studio: Studio;
@group(0) @binding(1) var sun_map: texture_depth_2d;
@group(0) @binding(2) var sun_sampler: sampler_comparison;

const PI: f32 = 3.14159265;

fn sun_reaches(world: vec3f, side: vec3f) -> f32 {
    let p = studio.sun_view * vec4f(world + side * .006, 1.);
    let at = vec2f(p.x, -p.y) * .5 + .5;
    var lit = 0.;
    for (var y = -1; y <= 1; y++) {
        for (var x = -1; x <= 1; x++) {
            let shift = vec2f(f32(x), f32(y)) / 2048.;
            lit += textureSampleCompareLevel(sun_map, sun_sampler, at + shift, p.z);
        }
    }
    return lit / 9.;
}

fn scene_light(s: Shading) -> Lit {
    let v = normalize(studio.eye.xyz - s.world);
    let l = studio.sun.xyz;
    let h = normalize(v + l);
    let nl = saturate(dot(s.normal, l));
    let nv = saturate(dot(s.normal, v)) + 1e-4;
    let nh = saturate(dot(s.normal, h));
    let f0 = mix(vec3f(.04), s.albedo, s.metalness);
    let body = s.albedo * (1. - s.metalness);

    let a = s.roughness * s.roughness;
    let d = a * a / (PI * pow(nh * nh * (a * a - 1.) + 1., 2.));
    let g = .5 / (nl * sqrt(nv * nv * (1. - a * a) + a * a) + nv * sqrt(nl * nl * (1. - a * a) + a * a));
    let f = f0 + (1. - f0) * pow(1. - saturate(dot(v, h)), 5.);
    let sun = vec3f(2.7, 2.55, 2.35) * nl * sun_reaches(s.world, s.side);

    let sky = mix(vec3f(.17, .155, .14), vec3f(.36, .4, .47), s.normal.y * .5 + .5) * s.occlusion;
    let r = reflect(-v, s.normal);
    let mirrored = mix(vec3f(.1), vec3f(.62, .68, .76), smoothstep(-.25, .5, r.y));
    let edge = f0 + (max(vec3f(1. - s.roughness), f0) - f0) * pow(1. - nv, 5.);
    return Lit(body / PI * sun + body * sky, d * g * f * sun + mirrored * edge * s.occlusion * (1. - .6 * s.roughness));
}

// O que a superfície pede ao jogo para somar quadros. Uma foto só não soma nada.
struct Shown {
    @location(0) light: vec4f,
    @location(1) motion: vec2f,
}
struct Traced {
    @location(0) normal: vec4f,
    @location(1) owner: vec2u,
}
fn motion(now: vec3f, before: vec3f) -> vec2f { return (now - before).xy; }
fn finer() -> f32 { return 1.; }
fn sharper() -> f32 { return 0.; }
fn soaked(p: vec3f, n: vec3f) -> f32 { return 0.; }
fn wandering(pixel: vec2f) -> vec2f { return pixel; }
// Um modelo convertido não tem peça desenhada em código.
fn craft_light(c: Craft) -> vec4f { return vec4f(c.tint, 1.); }
fn craft_glass(c: Craft) -> vec4f { return vec4f(c.tint, .5); }
