// Vértice comum a tudo que a engine desenha. Os índices são absolutos no buffer
// de geometria, e por isso todas as malhas dividem as mesmas ligações. Os grupos
// 0 e 1 são da luz de quem usa; os passos sem luz renumeram estes para 0 e 1.

struct Object {
    // Lugar no mundo: cada coluna é uma linha da matriz 3×4.
    place: mat3x4f,
    // Em quem se move, a distância entre o vértice da malha e o dele já com pele.
    // No cenário, que não tem pele, quanto o vento o verga, em f32.
    shift: u32,
    // Cor da peça de cima, em RGBA de 8 bits, e o desgaste, de `Wear` em movers.rs.
    tint: u32,
    // Usado pelo corte, em cull.wgsl.
    model: u32,
    wear: u32,
}
// Um objeto em movimento no quadro anterior.
struct Past {
    place: mat3x4f,
    shift: u32,
}
struct Sight {
    // Do mundo para a tela ou para um mapa de sombra, conforme o passo.
    matrix: mat4x4f,
    // Instantes deste quadro e do anterior.
    now: f32,
    before: f32,
    // Primeiro objeto em movimento. Antes dele está o cenário.
    movers: u32,
}
@group(2) @binding(0) var<storage, read> positions: array<f32>;
@group(2) @binding(1) var<storage, read> frames: array<vec2u>;
@group(2) @binding(2) var<storage, read> paints: array<u32>;
@group(2) @binding(3) var<storage, read> objects: array<Object>;
@group(2) @binding(4) var<uniform> sight: Sight;
@group(2) @binding(5) var<storage, read> pasts: array<Past>;

struct Drawn {
    // A cor só entra na profundidade exata que o contorno deixou.
    @invariant @builtin(position) clip: vec4f,
    @location(0) world: vec3f,
    @location(1) normal: vec3f,
    // O sinal da bitangente vai em W.
    @location(2) tangent: vec4f,
    @location(3) uv: vec2f,
    // Cor por vértice. O alfa é a oclusão assada.
    @location(4) color: vec4f,
    // Cor e desgaste do objeto.
    @location(5) @interpolate(flat) own: vec2u,
    // O mesmo ponto no mundo, no quadro anterior.
    @location(6) before: vec3f,
}

fn direction(p: vec2f) -> vec3f {
    let z = 1. - abs(p.x) - abs(p.y);
    let fold = max(-z, 0.);
    return vec3f(p - select(vec2f(-fold), vec2f(fold), p >= vec2f(0.)), z);
}
fn position(vertex: u32) -> vec3f {
    let at = vertex * 3u;
    return vec3f(positions[at], positions[at + 1u], positions[at + 2u]);
}
fn texture_at(vertex: u32) -> vec2f {
    let at = vertex * 3u;
    return vec2f(bitcast<f32>(paints[at]), bitcast<f32>(paints[at + 1u]));
}
fn color_at(vertex: u32) -> vec4f {
    return unpack4x8unorm(paints[vertex * 3u + 2u]);
}
// Uma direção de `frames` no mundo, e o sinal da bitangente, que vem junto da tangente.
fn turned(packed: u32, object: Object) -> vec3f {
    return normalize(vec4f(direction(unpack2x16snorm(packed)), 0.) * object.place);
}
fn hand_of(packed: u32) -> f32 {
    return select(1., -1., (packed & 0x10000u) != 0u);
}

// `entry` vem de um buffer que anda por instância, e não de instance_index: no
// DX12 esse não soma first_instance em desenho indireto. Objeto nos 24 bits de
// baixo e troca de nível, com sinal, nos 8 de cima: de 0 a 1 entra, de 0 a -1 sai, e
// fora da troca vale 1.
fn index_of(entry: u32) -> u32 {
    return entry & 0xffffffu;
}
fn fade_of(entry: u32) -> f32 {
    return f32(bitcast<i32>(entry) >> 24u) / 127.;
}

// Para onde o vento sopra.
const HEADING = vec2f(.86, .51);
// O vento sobre um objeto num instante, igual para todos os pontos dele: a rajada, que
// em quem é rígido vale zero, e quanto cada metro de altura, ao quadrado, anda a favor e
// de lado.
struct Wind {
    gust: f32,
    lean: f32,
    across: f32,
}
// As rajadas atravessam a rua: quem está adiante mexe depois. Planta baixa balança mais
// depressa.
fn wind_on(object: Object, time: f32) -> Wind {
    let bend = bitcast<f32>(object.shift);
    if bend == 0. { return Wind(0., 0., 0.); }
    let foot = vec2f(object.place[0].w, object.place[2].w);
    let along = dot(foot, HEADING);
    let gust = .55 + .3 * sin(time * .47 - along * .07) + .15 * sin(time * 1.13 - along * .19);
    let pace = mix(1.5, 3.9, smoothstep(.003, .2, bend));
    let phase = foot.x * .83 + foot.y * 1.23;
    let push = bend * gust;
    return Wind(gust, push * (.62 + .38 * sin(time * pace + phase)),
        push * .3 * sin(time * pace * .81 + phase * 1.7));
}
// O cenário verga na proporção do quadrado da altura sobre o pé, e assim tronco e folha
// andam juntos. A folha ainda treme sozinha.
fn blown(rest: vec3f, object: Object, leafy: bool, wind: Wind, time: f32) -> vec3f {
    if wind.gust == 0. { return rest; }
    let height = max(rest.y - object.place[1].w, 0.);
    let push = height * height;
    var p = rest;
    p.x += (HEADING.x * wind.lean - HEADING.y * wind.across) * push;
    p.z += (HEADING.y * wind.lean + HEADING.x * wind.across) * push;
    if leafy {
        let stir = vec3f(dot(rest, vec3f(3.1, 4.7, 2.3)), dot(rest, vec3f(2.2, 3.9, 5.1)), dot(rest, vec3f(4.3, 2.9, 3.7)));
        p += .011 * wind.gust * sin(time * vec3f(6.3, 5.1, 7.4) + stir);
    }
    return p;
}
fn blown_at(rest: vec3f, object: Object, leafy: bool, time: f32) -> vec3f {
    return blown(rest, object, leafy, wind_on(object, time), time);
}

fn world_position(vertex: u32, index: u32, leafy: bool) -> vec3f {
    let object = objects[index];
    if index < sight.movers {
        return blown_at(vec4f(position(vertex), 1.) * object.place, object, leafy, sight.now);
    }
    return vec4f(position(vertex + object.shift), 1.) * object.place;
}
fn earlier_position(vertex: u32, index: u32, leafy: bool) -> vec3f {
    if index < sight.movers {
        let object = objects[index];
        return blown_at(vec4f(position(vertex), 1.) * object.place, object, leafy, sight.before);
    }
    let past = pasts[index - sight.movers];
    return vec4f(position(vertex + past.shift), 1.) * past.place;
}
fn normal_of(vertex: u32, index: u32) -> vec3f {
    let object = objects[index];
    return turned(frames[vertex + select(0u, object.shift, index >= sight.movers)].x, object);
}
fn placed(vertex: u32, entry: u32, leafy: bool) -> Drawn {
    let index = index_of(entry);
    let object = objects[index];
    let world = world_position(vertex, index, leafy);
    let packed = frames[vertex + select(0u, object.shift, index >= sight.movers)];
    return Drawn(sight.matrix * vec4f(world, 1.), world, turned(packed.x, object),
        vec4f(turned(packed.y, object), hand_of(packed.y)), texture_at(vertex), color_at(vertex),
        vec2u(object.tint, object.wear), earlier_position(vertex, index, leafy));
}
