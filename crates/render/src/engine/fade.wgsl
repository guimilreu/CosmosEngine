// Trama 4×4 de Bayer. `fade` é a parte que se vê, de 0 a 1; o nível que sai a leva
// negativa e usa os pontos que o que entra deixa.
fn faded_out(pixel: vec2f, fade: f32) -> bool {
    let p = vec2u(pixel) & vec2u(3u);
    let m = p.x ^ p.y;
    let rank = ((m & 1u) << 3u) | ((p.y & 1u) << 2u) | (m & 2u) | ((p.y & 2u) >> 1u);
    let threshold = (f32(rank) + .5) / 16.;
    return select(threshold >= fade, threshold < 1. + fade, fade < 0.);
}
