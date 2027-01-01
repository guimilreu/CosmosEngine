// Peça desenhada pelo código do jogo. Cor, metal e família de acabamento vêm no
// vértice, e a luz é a da malha fixa: ninguém pode notar qual peça virou cópia.

// O que `craft_light` e `craft_glass`, de quem usa a engine, recebem.
struct Craft {
    clip: vec4f,
    world: vec3f,
    normal: vec3f,
    // Em sRGB, como nos vértices do jogo.
    tint: vec3f,
    metal: f32,
    // Metros sobre a face e família de acabamento.
    surface: vec3f,
}
struct Crafted {
    @invariant @builtin(position) clip: vec4f,
    @location(0) world: vec3f,
    @location(1) normal: vec3f,
    @location(2) tint: vec3f,
    @location(3) metal: f32,
    @location(4) surface: vec3f,
    // Lugar na textura, que vale no lugar da cor se há algo impresso na face.
    @location(5) uv: vec2f,
    @location(6) @interpolate(flat) printed: f32,
    // Onde estava no quadro anterior.
    @location(7) before: vec3f,
    // Cor para onde puxa quem está na mira. O alfa diz quanto fica da sua.
    @location(8) @interpolate(flat) pull: vec4f,
}

// As direções e as cores de `Geometry` levam outra coisa aqui: pieces.rs as monta. O
// acabamento sai do vértice em repouso, porque a pele põe uma direção no lugar dele.
@vertex fn crafted_vertex(@builtin(vertex_index) vertex: u32, @location(0) entry: u32) -> Crafted {
    let index = index_of(entry);
    let world = world_position(vertex, index, false);
    let coat = frames[vertex].y;
    let metal = f32(bitcast<i32>(coat << 16u) >> 16u) / 1000.;
    let family = f32((coat >> 16u) & 0xffu);
    let paint = paints[vertex * 3u + 2u];
    return Crafted(sight.matrix * vec4f(world, 1.), world, normal_of(vertex, index),
        unpack4x8unorm(paint).rgb, metal, vec3f(texture_at(vertex), family),
        unpack2x16unorm(paint), f32(coat >> 24u), earlier_position(vertex, index, false),
        unpack4x8unorm(objects[index].tint));
}
fn craft(f: Crafted) -> Craft {
    let print = textureSampleBias(albedo_map, anisotropic, f.uv, sharper()).rgb;
    var tint = f.tint;
    var metal = f.metal;
    var surface = f.surface;
    if f.printed > 0. {
        tint = print;
        // O alfa diz em que ponto da primeira linha está o acabamento. Um índice não se
        // mistura com o do vizinho, e por isso não passa pelo filtro.
        let spot = vec2i(f.uv * vec2f(textureDimensions(albedo_map)));
        let which = i32(round(textureLoad(albedo_map, spot, 0).a * 255.));
        let coat = round(textureLoad(albedo_map, vec2i(which, 0), 0).rgb * 255.);
        metal = (coat.r + coat.g * 256.) / 1000.;
        surface.z = coat.b;
    }
    return Craft(f.clip, f.world, f.normal, mix(f.pull.rgb, tint, f.pull.a), metal, surface);
}
@fragment fn crafted(f: Crafted) -> Shown {
    return Shown(vec4f(craft_light(craft(f)).rgb, 0.), motion(f.world, f.before));
}
@fragment fn crafted_glass(f: Crafted) -> @location(0) vec4f {
    return craft_glass(craft(f));
}
