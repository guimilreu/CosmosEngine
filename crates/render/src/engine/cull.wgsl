// O que do cenário aparece em cada vista, e com qual nível de detalhe. Cada
// objeto visível entra na lista de cópias dos lotes do seu nível, e o desenho é
// indireto. As contas de nível são as de lod.rs.

struct Object {
    place: mat3x4f,
    // Quanto o vento o verga, em f32.
    shift: u32,
    tint: u32,
    // Modelo mais um nos 24 bits de baixo e, nos 8 de cima, em quantos mapas do sol
    // ele entra. Zero é lugar vago.
    model: u32,
    wear: u32,
}
struct Model {
    // Caixa da malha.
    low: vec3f,
    first_level: u32,
    high: vec3f,
    levels: u32,
}
struct Level {
    error: f32,
    // Dois lotes por trecho de material: inteiro e em passagem.
    first_batch: u32,
    parts: u32,
    // Se cada trecho se escolhe pela própria caixa.
    split: u32,
}
struct Bounds {
    low: vec3f,
    high: vec3f,
}
// Argumentos do desenho indireto. A primeira cópia já é o começo do lugar
// reservado ao lote.
struct Batch {
    indices: u32,
    copies: atomic<u32>,
    first_index: u32,
    base_vertex: u32,
    first_copy: u32,
}
struct View {
    matrix: mat4x4f,
    // Da câmera, que decide o nível em todas as vistas.
    eye: vec3f,
    scale: f32,
    dt: f32,
    objects: u32,
    // Lotes de cada lista e a lista desta vista.
    batches: u32,
    list: u32,
    // Do mapa de sombra: metros por ponto a um metro da lente, ou zero, e o lugar dele
    // entre os do sol, ou menos um.
    texel: f32,
    map: i32,
    // Metros até onde a relva rasteira aparece, e quantas vezes o erro aceito os outros
    // podem mostrar.
    lawn: f32,
    slack: f32,
}
@group(0) @binding(0) var<storage, read> objects: array<Object>;
@group(0) @binding(1) var<storage, read> models: array<Model>;
@group(0) @binding(2) var<storage, read> levels: array<Level>;
// Nível atual e anterior em 4 bits cada, andamento da passagem em 16 e, nos dois
// bits mais altos, se o objeto se via no quadro anterior e se já saiu na primeira
// leva deste. Zero é quem acabou de chegar.
@group(0) @binding(3) var<storage, read_write> states: array<u32>;
@group(0) @binding(4) var<storage, read_write> batches: array<Batch>;
@group(0) @binding(5) var<storage, read_write> entries: array<u32>;
@group(0) @binding(6) var<uniform> view: View;
// Uma por trecho, na ordem dos lotes.
@group(0) @binding(7) var<storage, read> bounds: array<Bounds>;
@group(1) @binding(0) var pyramid: texture_2d<f32>;

const SEEN = 0x80000000u;
const SHOWN = 0x40000000u;

// Ordem das listas da câmera. As das sombras vêm depois.
const EARLY = 0u;
const LATE = 1u;
const MAIN = 2u;

const TOLERANCE: f32 = 1.;
const SLACK: f32 = .8;
const FADE: f32 = .25;
// Menor que isto, em pixels, não faz falta.
const SMALLEST: f32 = 1.;
// Pelo número de mapas do sol, como em world.rs.
const LAWN: u32 = 1u;
const COVER: u32 = 2u;
// Quanto do ponto de um mapa de sombra o desvio de um nível pode ocupar.
const BLUR: f32 = .7;
// Meia-sombra por metro de altura do objeto. O sol tem meio grau: a sombra de uma
// folha borra um centímetro por metro que ela tem até o chão, e na conta entra
// metade, porque a copa começa no meio da árvore.
const PENUMBRA: f32 = .0046;

struct Detail {
    current: u32,
    previous: u32,
    progress: f32,
}
fn unpack(state: u32) -> Detail {
    return Detail(state & 15u, (state >> 4u) & 15u, f32((state >> 8u) & 0xffffu) / 65535.);
}
fn pack(d: Detail) -> u32 {
    return d.current | (d.previous << 4u) | (u32(round(d.progress * 65535.)) << 8u);
}

fn choose(model: Model, size: f32, current: u32) -> u32 {
    var chosen = 0u;
    for (var i = 1u; i < model.levels; i++) {
        let limit = select(TOLERANCE, TOLERANCE * SLACK, i > current);
        if levels[model.first_level + i].error * size > limit { break; }
        chosen = i;
    }
    return chosen;
}
fn updated(model: Model, size: f32, state: u32) -> Detail {
    var d = unpack(state);
    if state == 0u {
        let level = choose(model, size, 15u);
        return Detail(level, level, 1.);
    }
    d.progress = min(d.progress + view.dt / FADE, 1.);
    if d.progress < 1. { return d; }
    d.previous = d.current;
    let wanted = choose(model, size, d.current);
    if wanted != d.current {
        d.current = wanted;
        d.progress = 0.;
    }
    return d;
}

fn add(list: u32, id: u32, object: Object, model: Model, level: u32, fade: i32) {
    let l = levels[model.first_level + level];
    // Nos passos de cor a profundidade já resolveu a trama, e um lote só basta.
    let fading = u32(fade != 127 && list != MAIN);
    let slack = sway_of(object, model);
    for (var part = 0u; part < l.parts; part++) {
        if l.split != 0u && !reaches(object, bounds[l.first_batch / 2u + part], slack) { continue; }
        let batch = list * view.batches + l.first_batch + part * 2u + fading;
        let copy = atomicAdd(&batches[batch].copies, 1u);
        entries[batches[batch].first_copy + copy] = id | (u32(fade) << 24u);
    }
}
fn show(list: u32, id: u32, object: Object, model: Model, d: Detail) {
    let steps = i32(round(d.progress * 127.));
    if d.progress >= 1. {
        add(list, id, object, model, d.current, 127);
        return;
    }
    if steps != 0 { add(list, id, object, model, d.current, steps); }
    if steps != 127 { add(list, id, object, model, d.previous, steps - 127); }
}

// O vento tira a planta da caixa da malha: a ponta anda o que `blown` a empurra, e a
// folha treme mais um centímetro.
fn sway_of(object: Object, model: Model) -> f32 {
    let bend = bitcast<f32>(object.shift);
    let scale = scale_of(object);
    return select(0., bend * model.high.y * model.high.y * scale + .011 / scale, bend > 0.);
}
fn corner_of(low: vec3f, high: vec3f, i: u32) -> vec3f {
    return select(low, high, vec3<bool>((i & 1u) != 0u, (i & 2u) != 0u, (i & 4u) != 0u));
}

// Se um trecho pode aparecer nesta vista. Vai um pouco além da borda: a primeira leva
// não conhece o tremor da reconstrução, e quem saiu nela não volta na segunda.
const EDGE: f32 = 1.01;
fn reaches(object: Object, part: Bounds, slack: f32) -> bool {
    var beyond = 63u;
    for (var i = 0u; i < 8u; i++) {
        let corner = corner_of(part.low - slack, part.high + slack, i);
        let p = view.matrix * vec4f(vec4f(corner, 1.) * object.place, 1.);
        let w = p.w * EDGE;
        beyond &= select(0u, 1u, p.x < -w) | select(0u, 2u, p.x > w)
            | select(0u, 4u, p.y < -w) | select(0u, 8u, p.y > w)
            | select(0u, 16u, p.z < 0.) | select(0u, 32u, p.z > p.w);
    }
    return beyond == 0u;
}

// Caixa projetada: canto de menor e de maior coordenada na tela, com a
// profundidade mais próxima, e se alguma parte está dentro da vista. Só a câmera usa
// a profundidade, e nela perto é um.
struct Projected {
    low: vec2f,
    high: vec2f,
    nearest: f32,
    inside: bool,
    // Toca o plano próximo, e aí a projeção não vale.
    close: bool,
}
fn project(object: Object, model: Model) -> Projected {
    var out = Projected(vec2f(1e9), vec2f(-1e9), 0., false, false);
    let slack = sway_of(object, model);
    var beyond = 63u;
    for (var i = 0u; i < 8u; i++) {
        let corner = corner_of(model.low - slack, model.high + slack, i);
        let p = view.matrix * vec4f(vec4f(corner, 1.) * object.place, 1.);
        beyond &= select(0u, 1u, p.x < -p.w) | select(0u, 2u, p.x > p.w)
            | select(0u, 4u, p.y < -p.w) | select(0u, 8u, p.y > p.w)
            | select(0u, 16u, p.z < 0.) | select(0u, 32u, p.z > p.w);
        if p.z >= p.w || p.w <= 0. {
            out.close = true;
            continue;
        }
        let q = p.xyz / p.w;
        out.low = min(out.low, q.xy);
        out.high = max(out.high, q.xy);
        out.nearest = max(out.nearest, q.z);
    }
    out.inside = beyond == 0u;
    return out;
}

// Atrás do mais distante que a pirâmide viu em todo o retângulo da caixa.
fn hidden(p: Projected) -> bool {
    if p.close { return false; }
    let low = clamp(vec2f(p.low.x, -p.high.y) * .5 + .5, vec2f(0.), vec2f(1.));
    let high = clamp(vec2f(p.high.x, -p.low.y) * .5 + .5, vec2f(0.), vec2f(1.));
    let span = (high - low) * vec2f(textureDimensions(pyramid));
    let last = textureNumLevels(pyramid) - 1u;
    // Neste nível o retângulo cabe em 2×2 células.
    let level = min(u32(ceil(log2(max(max(span.x, span.y), 1.)))), last);
    let size = vec2f(textureDimensions(pyramid, level));
    let a = vec2u(min(low * size, size - 1.));
    let b = vec2u(min(high * size, size - 1.));
    let farthest = min(
        min(textureLoad(pyramid, a, level).r, textureLoad(pyramid, b, level).r),
        min(textureLoad(pyramid, vec2u(a.x, b.y), level).r, textureLoad(pyramid, vec2u(b.x, a.y), level).r));
    return p.nearest < farthest;
}

fn scale_of(object: Object) -> f32 {
    return length(vec3f(object.place[0].x, object.place[1].x, object.place[2].x));
}

// Pixels que uma unidade da malha ocupa na tela, e pixels do objeto inteiro.
fn size_on_screen(object: Object, model: Model) -> vec2f {
    let center = vec4f((model.low + model.high) * .5, 1.) * object.place;
    let scale = scale_of(object);
    let width = distance(model.low, model.high);
    let slack = select(view.slack, 1., (object.model >> 24u) == COVER);
    let size = view.scale / slack * scale / max(distance(view.eye, center) - width * scale * .5, .1);
    return vec2f(size, width * size);
}

// Relva além do alcance do nível gráfico. Cada touceira some numa distância um pouco
// diferente, para não haver uma linha andando no gramado.
fn mown(object: Object, id: u32) -> bool {
    if (object.model >> 24u) != LAWN { return false; }
    let at = vec3f(object.place[0].w, object.place[1].w, object.place[2].w);
    return distance(view.eye, at) * (.85 + .3 * fract(f32(id) * .618034)) > view.lawn;
}

// Primeira leva: atualiza o nível de todos e desenha o que já se via no quadro
// anterior, que é quase tudo que tapa o resto.
@compute @workgroup_size(64)
fn early(@builtin(global_invocation_id) id: vec3u) {
    if id.x >= view.objects { return; }
    let object = objects[id.x];
    if object.model == 0u { return; }
    let model = models[(object.model & 0xffffffu) - 1u];
    let state = states[id.x];
    let size = size_on_screen(object, model);
    let d = updated(model, size.x, state);
    let shown = (state & SEEN) != 0u && size.y >= SMALLEST && !mown(object, id.x)
        && project(object, model).inside;
    states[id.x] = pack(d) | (state & SEEN) | select(0u, SHOWN, shown);
    if shown { show(EARLY, id.x, object, model, d); }
}

// Segunda leva, com a pirâmide feita da primeira. A foto repete esta leva sobre a
// mesma primeira, e por isso quem falta é quem não saiu lá, e não quem não se via.
@compute @workgroup_size(64)
fn late(@builtin(global_invocation_id) id: vec3u) {
    if id.x >= view.objects { return; }
    let object = objects[id.x];
    if object.model == 0u { return; }
    let model = models[(object.model & 0xffffffu) - 1u];
    let state = states[id.x];
    let p = project(object, model);
    let seen = size_on_screen(object, model).y >= SMALLEST && !mown(object, id.x) && p.inside
        && !hidden(p);
    states[id.x] = select(state & ~SEEN, state | SEEN, seen);
    if !seen { return; }
    let d = unpack(state);
    show(MAIN, id.x, object, model, d);
    if (state & SHOWN) == 0u { show(LATE, id.x, object, model, d); }
}

// Mapa de sombra: não há passagem, e o que a câmera não enxerga por ser pequeno
// demais também não faz sombra que se note. O nível é o dela, ou um mais simples
// se o ponto do mapa não mostra a diferença.
@compute @workgroup_size(64)
fn shadow(@builtin(global_invocation_id) id: vec3u) {
    if id.x >= view.objects { return; }
    let object = objects[id.x];
    if object.model == 0u || view.map >= i32(object.model >> 24u) { return; }
    let model = models[(object.model & 0xffffffu) - 1u];
    let scale = scale_of(object);
    let width = distance(model.low, model.high) * scale;
    // Numa projeção paralela a distância à lente não entra, e W é sempre um.
    let away = transpose(view.matrix)[3];
    let center = vec4f((model.low + model.high) * .5, 1.) * object.place;
    let texel = view.texel * max(dot(away, vec4f(center, 1.)) - length(away.xyz) * width * .5, 0.);
    if width < texel { return; }
    if size_on_screen(object, model).y < SMALLEST || !project(object, model).inside { return; }
    var level = unpack(states[id.x]).current;
    let soft = max(texel * BLUR, (model.high.y - model.low.y) * scale * PENUMBRA);
    while level + 1u < model.levels && view.texel > 0.
        && levels[model.first_level + level + 1u].error * scale <= soft {
        level++;
    }
    add(view.list, id.x, object, model, level, 127);
}
