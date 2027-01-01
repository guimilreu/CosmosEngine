// Superfície com texturas próprias: material, sombra e passo reduzido.

// Os mesmos números de `Surface` em cosmos_assets.
const SKIN = 3u;
const HAIR = 4u;
const LEAF = 6u;

struct Finish {
    color: vec4f,
    emission: vec3f,
    roughness: f32,
    metalness: f32,
    relief: f32,
    cutoff: f32,
    kind: u32,
    // Tem mapa de desgaste.
    mapped: u32,
}
@group(3) @binding(0) var<uniform> finish: Finish;
@group(3) @binding(1) var albedo_map: texture_2d<f32>;
@group(3) @binding(2) var normal_map: texture_2d<f32>;
@group(3) @binding(3) var finish_map: texture_2d<f32>;
@group(3) @binding(4) var emission_map: texture_2d<f32>;
@group(3) @binding(5) var anisotropic: sampler;
@group(3) @binding(6) var wear_map: texture_2d<f32>;
@group(3) @binding(7) var isotropic: sampler;

@vertex fn surface_vertex(@builtin(vertex_index) vertex: u32, @location(0) entry: u32) -> Drawn {
    return placed(vertex, entry, finish.kind == LEAF);
}
// A sombra só precisa da posição, e lê um fluxo em vez de três.
@vertex fn shadow_vertex(@builtin(vertex_index) vertex: u32, @location(0) entry: u32) -> @builtin(position) vec4f {
    return sight.matrix * vec4f(world_position(vertex, index_of(entry), false), 1.);
}
struct Cut {
    @builtin(position) clip: vec4f,
    @location(0) uv: vec2f,
}
@vertex fn cutout_vertex(@builtin(vertex_index) vertex: u32, @location(0) entry: u32) -> Cut {
    let world = world_position(vertex, index_of(entry), finish.kind == LEAF);
    return Cut(sight.matrix * vec4f(world, 1.), texture_at(vertex));
}
@fragment fn cutout(f: Cut) {
    if textureSample(albedo_map, isotropic, f.uv).a * finish.color.a < finish.cutoff { discard; }
}
