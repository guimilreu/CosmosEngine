// Pirâmide da profundidade mais distante, que diz o que está tapado. Longe é zero.

@group(0) @binding(0) var depth: texture_depth_2d;
@group(0) @binding(1) var finer: texture_2d<f32>;
@group(0) @binding(2) var coarser: texture_storage_2d<r32float, write>;

// A base tem lados em potência de dois, menores que os da imagem: cada célula
// junta todos os pixels que toca.
@compute @workgroup_size(8, 8)
fn base(@builtin(global_invocation_id) id: vec3u) {
    let size = textureDimensions(coarser);
    if any(id.xy >= size) { return; }
    let source = textureDimensions(depth);
    let first = id.xy * source / size;
    let end = ((id.xy + 1u) * source + size - 1u) / size;
    var farthest = 1.;
    for (var y = first.y; y < end.y; y++) {
        for (var x = first.x; x < end.x; x++) {
            farthest = min(farthest, textureLoad(depth, vec2u(x, y), 0));
        }
    }
    textureStore(coarser, id.xy, vec4f(farthest));
}

@compute @workgroup_size(8, 8)
fn halve(@builtin(global_invocation_id) id: vec3u) {
    if any(id.xy >= textureDimensions(coarser)) { return; }
    // Num lado que já chegou a 1, as duas amostras são a mesma.
    let last = textureDimensions(finer) - 1u;
    let a = min(id.xy * 2u, last);
    let b = min(id.xy * 2u + 1u, last);
    let farthest = min(
        min(textureLoad(finer, a, 0).r, textureLoad(finer, b, 0).r),
        min(textureLoad(finer, vec2u(a.x, b.y), 0).r, textureLoad(finer, vec2u(b.x, a.y), 0).r));
    textureStore(coarser, id.xy, vec4f(farthest));
}
