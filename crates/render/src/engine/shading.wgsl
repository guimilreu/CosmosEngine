// Superfície iluminada. Compila junto com a luz de quem usa, que define
// `fn scene_light(s: Shading) -> Lit`. Emissão e névoa também são conta dela.

// `Surface::Blend` em cosmos_assets.
const GLASS = 2u;

struct Shading {
    pixel: vec2f,
    world: vec3f,
    // Normal da malha e normal com o relevo da textura.
    side: vec3f,
    normal: vec3f,
    albedo: vec3f,
    alpha: f32,
    roughness: f32,
    metalness: f32,
    occlusion: f32,
    emission: vec3f,
    // `Surface` em cosmos_assets.
    kind: u32,
    tissue: Tissue,
}
// Do que o corpo é feito no ponto, de 0 a 1. O resto é roupa.
struct Tissue {
    flesh: f32,
    hair: f32,
    eye: f32,
}
// O conversor grava a classe no alfa da cor: cabelo, roupa, pele, boca e olho, nesta
// ordem, para o filtro entre dois vizinhos passar por um material neutro.
fn tissue(alpha: f32) -> Tissue {
    if finish.kind == HAIR { return Tissue(0., 1., 0.); }
    if finish.kind != SKIN { return Tissue(0., 0., 0.); }
    let eye = smoothstep(.88, .96, alpha);
    return Tissue(smoothstep(.44, .58, alpha) * (1. - eye), 1. - smoothstep(.08, .24, alpha), eye);
}
// Boca por dentro: língua e dentes ficam atrás dos lábios, que a malha não separa.
fn gape(alpha: f32) -> f32 {
    if finish.kind != SKIN { return 0.; }
    return smoothstep(.72, .8, alpha) * (1. - smoothstep(.88, .96, alpha));
}
// O brilho separado do resto, porque o vidro o conserva inteiro.
struct Lit {
    diffuse: vec3f,
    specular: vec3f,
}

// Cor e aspereza de um indivíduo: tinta da roupa, sujeira, sangue seco e chuva.
struct Worn {
    albedo: vec3f,
    roughness: f32,
    // Quanto a sujeira esconde o que está embaixo.
    cover: f32,
}

fn speck(p: vec3f) -> f32 {
    let q = fract(p * vec3f(.1031, .1147, .1369));
    let r = q + dot(q, q.yzx + 31.32);
    return fract((r.x + r.y) * r.z);
}
// Ruído de valor no volume: um objeto sem mapa não tem onde guardar manchas.
fn blotch(p: vec3f) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let t = f * f * (3. - 2. * f);
    let low = mix(mix(speck(i), speck(i + vec3f(1., 0., 0.)), t.x),
        mix(speck(i + vec3f(0., 1., 0.)), speck(i + vec3f(1., 1., 0.)), t.x), t.y);
    let high = mix(mix(speck(i + vec3f(0., 0., 1.)), speck(i + vec3f(1., 0., 1.)), t.x),
        mix(speck(i + vec3f(0., 1., 1.)), speck(i + 1.), t.x), t.y);
    return mix(low, high, t.z);
}
// A poeira assenta no que olha para cima, e a chuva a escorre pelos lados.
fn settled(p: vec3f, n: vec3f) -> f32 {
    let up = clamp(n.y, 0., 1.);
    let patches = blotch(p * 2.3) * .6 + blotch(p * 8.7) * .4;
    let runs = blotch(vec3f(p.x * 34., p.y * 1.7, p.z * 34.));
    return clamp(mix(.2 + .5 * runs, .92, up) + (patches - .5) * .7, 0., 1.);
}
fn worn(f: Drawn, clean: vec3f, roughness: f32, slope: vec2f, wear: vec4f, body: Tissue) -> Worn {
    var mark = wear;
    let tint = unpack4x8unorm(f.own.x);
    let root = vec3f((vec3u(f.own.y) >> vec3u(20u, 24u, 28u)) & vec3u(15u)) / 15.;
    // De -1, a peça de cima, a 1, a de baixo. Sem mapa vale -1.
    let part = mark.a * 2. - 1.;
    let dye = mix(vec3f(tint.a), select(root * root, tint.rgb, part < 0.), abs(part));
    let amount = vec4f((vec4u(f.own.y) >> vec4u(0u, 5u, 10u, 15u)) & vec4u(31u)) / 31.;
    let dusty = finish.mapped == 0u;
    if dusty && amount.x > 0. { mark.r = settled(f.world, normalize(f.normal)); }
    // Pano sujo encarde por inteiro antes de manchar.
    let grime = select(amount.x * abs(part), 0., dusty);
    var c = clean * dye * mix(vec3f(1.), vec3f(.74, .67, .55), grime);
    var rough = roughness;
    // A borda da mancha segue os fios e as dobras do relevo.
    let at = mark.rgb + dot(slope, vec2f(.16, -.16)) - 1. + amount.xyz;
    let cover = smoothstep(vec3f(0.), vec3f(.4, .1, .07), at) * step(vec3f(.01), amount.xyz);
    let soil = select(vec3f(.115, .088, .06), vec3f(.235, .2, .152), dusty);
    c = mix(c, mix(soil, c * vec3f(.55, .47, .37), .4), cover.x * .82);
    rough = mix(rough, max(rough, .86), cover.x);
    // Fino, tinge o que está embaixo e seca mais escuro na borda. Grosso, é crosta
    // com brilho na pele e mancha fosca no pano, que chupa.
    let deep = max(at.y * cover.y, at.z * cover.z);
    let stain = max(cover.y, cover.z);
    let rim = 1. - .45 * smoothstep(.0, .03, deep) * smoothstep(.13, .05, deep);
    let thick = smoothstep(.02, .36, deep);
    let film = mix(c * vec3f(.42, .1, .07), vec3f(.046, .0062, .0044), .55) * rim;
    c = mix(c, mix(film, vec3f(.024, .0036, .0028), thick), stain * mix(.7, .97, thick));
    rough = mix(rough, mix(mix(.68, .5, thick), .96, abs(part)), stain);
    // Num corpo o pano puxa a água para onde a chuva não bate.
    let fibres = finish.kind == SKIN || finish.kind == HAIR;
    let wet = max(amount.w, soaked(f.world, normalize(f.normal) + select(vec3f(0.), vec3f(0., .6, 0.), fibres)));
    let hidden = max(cover.x * .82, stain);
    if wet <= 0. { return Worn(c, rough, hidden); }
    if !fibres {
        // Folha e metal não bebem: a água só corre por cima.
        let drinks = select(1., .4, finish.kind == LEAF || finish.metalness > .5);
        let soak = wet * mix(.3, 1., abs(part)) * drinks;
        return Worn(c * (1. - .52 * soak), mix(rough, mix(.3, .52, abs(part)), .65 * wet), hidden);
    }
    // O pano encharcado escurece muito e continua fosco: a lâmina de água é fina demais
    // para alisar a trama.
    let weave = blotch(vec3f(f.uv * 170., 4.1));
    let cloth = Worn(pow(max(c, vec3f(1e-4)), vec3f(1.2)) * .36, max(rough, mix(.74, .9, weave)), 0.);
    // Na pele a água não faz lâmina: junta em gotas soltas e em filetes que descem, e
    // entre eles fica a pele de antes, só um pouco mais escura.
    let drops = smoothstep(.7, .78, blotch(vec3f(f.uv * 420., 7.7)));
    let trails = smoothstep(.74, .82, blotch(vec3f(f.uv * vec2f(300., 34.), 2.9)));
    // O cabelo escurece aos poucos a partir da raiz, pelo nível borrado da classe.
    let lock = select(1. - smoothstep(.1, .6, textureSampleLevel(albedo_map, anisotropic, f.uv, 3.).a), 1., finish.kind == HAIR);
    let bare = Worn(c * mix(.9, .42, lock), mix(mix(max(rough, .5), .2, max(drops, trails)), .4, lock), 0.);
    // Quem diz o que é pano é a peça: entre cabelo e pele a classe filtrada passa pela
    // da roupa, e o escuro do pano riscava a testa.
    let pile = abs(part) * (1. - body.eye);
    let soak = Worn(mix(mix(bare.albedo, c, body.eye), cloth.albedo, pile),
        mix(mix(bare.roughness, rough, body.eye), cloth.roughness, pile), 0.);
    return Worn(mix(c, soak.albedo, wet), mix(rough, soak.roughness, wet), hidden);
}

// Direções da malha num ponto, viradas para quem olha.
struct Base {
    side: vec3f,
    tangent: vec3f,
    bitangent: vec3f,
}
fn base_of(normal: vec3f, tangent: vec4f, front: bool) -> Base {
    // A normal da folha é a da copa, e vale para os dois lados do cartão.
    let flip = select(-1., 1., front || finish.kind == LEAF);
    let side = normalize(normal) * flip;
    let along = normalize(tangent.xyz);
    return Base(side, along, cross(side, along) * tangent.w * flip);
}
// A normal da malha com o relevo da textura.
fn tilted(base: Base, slope: vec2f) -> vec3f {
    let up = sqrt(max(.04, 1. - dot(slope, slope)));
    return normalize(base.tangent * slope.x + base.bitangent * slope.y + base.side * up);
}
// O que as texturas do material dizem num ponto. Quem não tem brilho próprio nem mapa de
// desgaste não os lê: o resultado seria zero.
struct Texel {
    color: vec4f,
    slope: vec2f,
    // Oclusão, aspereza e metal.
    finish: vec3f,
    emission: vec3f,
    wear: vec4f,
}

// `nx` e `ny` são quanto a normal muda até o pixel ao lado.
fn shaded(f: Drawn, side: vec3f, normal: vec3f, nx: vec3f, ny: vec3f, read: Texel) -> Shading {
    // Relevo mais fino que um pixel alarga o brilho em vez de cintilar.
    let variance = min(.18, .5 * (dot(nx, nx) + dot(ny, ny)));
    let texel = read.color * finish.color;
    let body = tissue(texel.a);
    let own = worn(f, texel.rgb * f.color.rgb, read.finish.g * finish.roughness, read.slope, read.wear, body);
    let rough = clamp(own.roughness, .045, 1.);
    // Pó no vidro tapa a vista e apaga o cromado.
    let alpha = select(texel.a, max(texel.a, own.cover * .7), finish.kind == GLASS);
    let inside = gape(texel.a);
    return Shading(f.clip.xy, f.world, side, normal, own.albedo * mix(vec3f(1.), vec3f(1., .78, .7), inside), alpha,
        sqrt(sqrt(min(1., pow(rough, 4.) + variance))), read.finish.b * finish.metalness * (1. - own.cover),
        read.finish.r * f.color.a * (1. - .5 * inside), read.emission, finish.kind, body);
}
fn shading(f: Drawn, front: bool) -> Shading {
    var read = Texel(textureSampleBias(albedo_map, anisotropic, f.uv, sharper()), vec2f(0.),
        textureSample(finish_map, anisotropic, f.uv).rgb, vec3f(0.), vec4f(0.));
    if finish.relief != 0. {
        read.slope = (textureSampleBias(normal_map, anisotropic, f.uv, sharper()).xy * 2. - 1.) * finish.relief;
    }
    if any(finish.emission != vec3f(0.)) {
        read.emission = textureSample(emission_map, anisotropic, f.uv).rgb * finish.emission;
    }
    if finish.mapped != 0u { read.wear = textureSample(wear_map, anisotropic, f.uv); }
    let base = base_of(f.normal, f.tangent, front);
    let normal = tilted(base, read.slope);
    return shaded(f, base.side, normal, dpdx(normal), dpdy(normal), read);
}

// O que o passo de profundidade leva ao fragmento. São dois passos sobre a mesma
// malha, e este tem de ser o leve.
struct Outlined {
    @invariant @builtin(position) clip: vec4f,
    @location(0) normal: vec3f,
    @location(1) uv: vec2f,
    @location(2) @interpolate(flat) entry: u32,
    // Onde o trecho desenhado começa nos índices.
    @location(3) @interpolate(flat) first: u32,
}
@vertex fn outline_vertex(@builtin(vertex_index) vertex: u32, @location(0) entry: u32, @location(1) first: u32) -> Outlined {
    let index = index_of(entry);
    let world = world_position(vertex, index, finish.kind == LEAF);
    return Outlined(sight.matrix * vec4f(world, 1.), normal_of(vertex, index), texture_at(vertex), entry, first);
}
// O triângulo se vê de frente. Fica no bit mais alto do dono, acima do objeto.
const FRONT = 0x80000000u;
// O dono, de onde parte `resolve`, é o objeto e o primeiro dos três índices do triângulo.
fn traced(f: Outlined, front: bool, triangle: u32) -> Traced {
    let index = index_of(f.entry);
    return Traced(
        vec4f(normalize(f.normal) * select(-.5, .5, front) + .5, select(0., 1., index >= sight.movers)),
        vec2u(index | select(0u, FRONT, front), f.first + triangle * 3u));
}
@fragment fn outline(f: Outlined, @builtin(front_facing) front: bool, @builtin(primitive_index) triangle: u32) -> Traced {
    return traced(f, front, triangle);
}
// Fica à parte porque um `discard` tira da placa o descarte antecipado do que está
// escondido.
@fragment fn outline_masked(f: Outlined, @builtin(front_facing) front: bool, @builtin(primitive_index) triangle: u32) -> Traced {
    let alpha = textureSampleBias(albedo_map, isotropic, f.uv, sharper()).a * finish.color.a;
    if alpha < finish.cutoff || faded_out(wandering(f.clip.xy), fade_of(f.entry)) { discard; }
    return traced(f, front, triangle);
}

@fragment fn surface(f: Drawn, @builtin(front_facing) front: bool) -> Shown {
    let s = shading(f, front);
    let light = scene_light(s);
    return Shown(vec4f(light.diffuse + light.specular, 0.), motion(f.world, f.before));
}
// Alfa pré-multiplicado: o reflexo soma ao que está atrás, sem apagar com ele.
@fragment fn surface_glass(f: Drawn, @builtin(front_facing) front: bool) -> @location(0) vec4f {
    let s = shading(f, front);
    let light = scene_light(s);
    return vec4f(light.diffuse * s.alpha + light.specular, s.alpha);
}
