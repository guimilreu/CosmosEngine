// Um mapa do sol guardado, de volta ao que a luz lê, só nos retângulos em que os dois
// diferem. Quem se mexe vai por cima.
@group(0) @binding(0) var kept: texture_depth_2d;

@vertex fn cover(@builtin(vertex_index) corner: u32, @location(0) spot: vec4f) -> @builtin(position) vec4f {
    let part = vec2f(f32(corner & 1u), f32(corner >> 1u));
    return vec4f(mix(spot.xy, spot.zw, part), 0., 1.);
}
@fragment fn restore(@builtin(position) at: vec4f) -> @builtin(frag_depth) f32 {
    return textureLoad(kept, vec2u(at.xy), 0);
}

// Apaga um pedaço do mapa antes de ele se refazer.
@vertex fn blank(@builtin(vertex_index) corner: u32) -> @builtin(position) vec4f {
    return vec4f(f32(corner & 1u) * 4. - 1., f32(corner >> 1u) * 4. - 1., 1., 1.);
}
