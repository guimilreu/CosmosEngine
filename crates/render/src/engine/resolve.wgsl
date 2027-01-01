// A cor do cenário com textura, uma conta por pixel e nenhum vértice. O contorno deixou
// em cada pixel a cópia e o triângulo que se vê, e daqui se refazem o ponto, as direções e
// o lugar na textura. A placa sombreia de quatro em quatro pixels, e uma folha de um ou
// dois pagava a luz dos vizinhos que não cobre.

@group(2) @binding(6) var<storage, read> corners: array<u32>;
@group(2) @binding(7) var owners: texture_2d<u32>;

// Um triângulo que cobre a tela.
@vertex fn resolve_vertex(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
    return vec4f(f32(i & 1u) * 4. - 1., f32(i >> 1u) * 4. - 1., 0., 1.);
}

fn wedge(a: vec2f, b: vec2f) -> f32 {
    return a.x * b.y - a.y * b.x;
}
// Quanto cada canto do triângulo pesa no pixel e nos dois com que ele divide o bloco de
// 2×2, ao lado e abaixo, já com a perspectiva.
struct Shares {
    here: vec3f,
    beside: vec3f,
    below: vec3f,
}
// Num triângulo visto de perfil o peso ao lado passa de qualquer conta.
fn weights(part: vec3f) -> vec3f {
    let sum = part.x + part.y + part.z;
    return clamp(part / select(sum, 1e-20, abs(sum) < 1e-20), vec3f(-64.), vec3f(64.));
}
// Os cantos vêm em X, Y e W do recorte, `at` na tela de -1 a 1 e `step` até o vizinho.
fn shares(a: vec3f, b: vec3f, c: vec3f, at: vec2f, step: vec2f) -> Shares {
    // A partir do pixel: longe, a distância entre dois cantos sumiria no arredondamento.
    let p = a.xy - a.z * at;
    let q = b.xy - b.z * at;
    let r = c.xy - c.z * at;
    let part = vec3f(wedge(q, r), wedge(r, p), wedge(p, q));
    let x = vec3f(q.y * c.z - r.y * b.z, r.y * a.z - p.y * c.z, p.y * b.z - q.y * a.z);
    let y = vec3f(r.x * b.z - q.x * c.z, p.x * c.z - r.x * a.z, q.x * a.z - p.x * b.z);
    // A placa arredonda os cantos, e o meio do pixel pode ficar um fio para fora.
    let here = clamp(weights(part), vec3f(0.), vec3f(1.));
    return Shares(here / (here.x + here.y + here.z), weights(part + x * step.x), weights(part + y * step.y));
}

// Quanto a textura anda até os pixels vizinhos.
struct Steps {
    x: vec2f,
    y: vec2f,
}
// O mesmo que `sharper` em `textureSampleBias`. A placa afina só o lado mais curto do que o
// pixel cobre: no comprido as leituras continuam a cobri-lo inteiro. Afinar os dois deixava a
// relva cintilando mais do que brilha.
fn sharpened(dx: vec2f, dy: vec2f) -> Steps {
    let wide = dot(dx, dx) >= dot(dy, dy);
    return Steps(dx * select(finer(), 1., wide), dy * select(1., finer(), wide));
}
fn slope_at(uv: vec2f, steps: Steps) -> vec2f {
    return (textureSampleGrad(normal_map, anisotropic, uv, steps.x, steps.y).xy * 2. - 1.) * finish.relief;
}

// Só chama quem o contorno marcou com o número deste material.
@fragment fn resolve(@builtin(position) pixel: vec4f) -> Shown {
    let owner = textureLoad(owners, vec2i(pixel.xy), 0).xy;
    let object = objects[index_of(owner.x)];
    let front = (owner.x & FRONT) != 0u;
    let leafy = finish.kind == LEAF;
    let va = corners[owner.y];
    let vb = corners[owner.y + 1u];
    let vc = corners[owner.y + 2u];

    // Os pontos do contorno, com o mesmo vento.
    let a = vec4f(position(va), 1.) * object.place;
    let b = vec4f(position(vb), 1.) * object.place;
    let c = vec4f(position(vc), 1.) * object.place;
    let wind = wind_on(object, sight.now);
    let now = mat3x3f(blown(a, object, leafy, wind, sight.now), blown(b, object, leafy, wind, sight.now),
        blown(c, object, leafy, wind, sight.now));
    let size = 2. / vec2f(textureDimensions(owners));
    let way = 1. - 2. * vec2f(vec2u(pixel.xy) & vec2u(1u));
    let s = shares((sight.matrix * vec4f(now[0], 1.)).xyw, (sight.matrix * vec4f(now[1], 1.)).xyw,
        (sight.matrix * vec4f(now[2], 1.)).xyw, vec2f(pixel.x * size.x - 1., 1. - pixel.y * size.y),
        way * vec2f(size.x, -size.y));
    let world = now * s.here;
    var before = world;
    if wind.gust != 0. {
        let was = wind_on(object, sight.before);
        before = mat3x3f(blown(a, object, leafy, was, sight.before), blown(b, object, leafy, was, sight.before),
            blown(c, object, leafy, was, sight.before)) * s.here;
    }

    let fa = frames[va];
    let fb = frames[vb];
    let fc = frames[vc];
    let normals = mat3x3f(turned(fa.x, object), turned(fb.x, object), turned(fc.x, object));
    let tangents = mat3x3f(turned(fa.y, object), turned(fb.y, object), turned(fc.y, object));
    let hand = dot(vec3f(hand_of(fa.y), hand_of(fb.y), hand_of(fc.y)), s.here);
    let color = mat3x4f(color_at(va), color_at(vb), color_at(vc)) * s.here;
    let places = mat3x2f(texture_at(va), texture_at(vb), texture_at(vc));
    let uv = places * s.here;
    let dx = places * (s.beside - s.here);
    let dy = places * (s.below - s.here);
    let fine = sharpened(dx, dy);

    let f = Drawn(pixel, world, normals * s.here, vec4f(tangents * s.here, hand), uv, color,
        vec2u(object.tint, object.wear), before);
    var read = Texel(textureSampleGrad(albedo_map, anisotropic, uv, fine.x, fine.y), vec2f(0.),
        textureSampleGrad(finish_map, anisotropic, uv, dx, dy).rgb, vec3f(0.), vec4f(0.));
    let base = base_of(f.normal, f.tangent, front);
    let beside = base_of(normals * s.beside, vec4f(tangents * s.beside, hand), front);
    let below = base_of(normals * s.below, vec4f(tangents * s.below, hand), front);
    var normal = base.side;
    var nx = beside.side;
    var ny = below.side;
    if finish.relief != 0. {
        read.slope = slope_at(uv, fine);
        normal = tilted(base, read.slope);
        nx = tilted(beside, slope_at(uv + dx, fine));
        ny = tilted(below, slope_at(uv + dy, fine));
    }
    if any(finish.emission != vec3f(0.)) {
        read.emission = textureSampleGrad(emission_map, anisotropic, uv, dx, dy).rgb * finish.emission;
    }
    if finish.mapped != 0u { read.wear = textureSampleGrad(wear_map, anisotropic, uv, dx, dy); }
    let light = scene_light(shaded(f, base.side, normal, nx - normal, ny - normal, read));
    return Shown(vec4f(light.diffuse + light.specular, 0.), motion(world, before));
}
