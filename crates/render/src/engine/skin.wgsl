// Pele dos personagens e juntas dos carros, uma vez por quadro. O resultado vai para o
// mesmo buffer da geometria parada, e todos os passes o leem como malha comum.

// Uma malha de um personagem ou de um carro.
struct Job {
    // Grade de amassado, de dent.rs: canto em metros, pontos por metro, pontos por lado
    // e o primeiro deles. Sem pontos a malha está inteira.
    corner: vec3f,
    density: f32,
    size: vec3u,
    dent: u32,
    // Primeiro vértice em pose de ligação e primeiro da saída.
    source: u32,
    goal: u32,
    count: u32,
    // Primeira influência, e quantas por vértice.
    influences: u32,
    reach: u32,
    // Primeira matriz da paleta.
    palette: u32,
}
@group(0) @binding(0) var<storage, read_write> positions: array<f32>;
@group(0) @binding(1) var<storage, read_write> frames: array<vec2u>;
// Junta nos 16 bits de baixo, peso nos de cima.
@group(0) @binding(2) var<storage, read> influences: array<u32>;
// Cada coluna é uma linha da matriz 3×4.
@group(0) @binding(3) var<storage, read> palettes: array<mat3x4f>;
@group(0) @binding(4) var<storage, read> jobs: array<Job>;
// Trabalho e primeiro vértice de cada grupo. Assim todos os personagens cabem
// numa ordem só, sem espera entre um e outro.
@group(0) @binding(5) var<storage, read> pieces: array<vec2u>;
// Deslocamento de cada ponto das grades, em partes de `REACH`.
@group(0) @binding(6) var<storage, read> dents: array<vec2u>;

// Espelha dent.rs.
const REACH = .5;

fn direction(p: vec2f) -> vec3f {
    let z = 1. - abs(p.x) - abs(p.y);
    let fold = max(-z, 0.);
    return vec3f(p - select(vec2f(-fold), vec2f(fold), p >= vec2f(0.)), z);
}
fn octahedron(v: vec3f) -> vec2f {
    let p = v.xy / (abs(v.x) + abs(v.y) + abs(v.z));
    let turned = (1. - abs(p.yx)) * select(vec2f(-1.), vec2f(1.), p >= vec2f(0.));
    return select(turned, p, v.z >= 0.);
}

// Para onde a lataria foi em `p`, na última coluna, e quanto isso varia ao longo de
// cada eixo. É `Dent::bend`.
fn dented(job: Job, p: vec3f) -> mat4x3f {
    let at = (p - job.corner) * job.density;
    let middle = floor(at + .5);
    let d = at - middle;
    let pull = mat3x3f(.5 * (.5 - d) * (.5 - d), .75 - d * d, .5 * (.5 + d) * (.5 + d));
    let rise = mat3x3f(d - .5, -2. * d, d + .5) * job.density;
    var moved = mat4x3f();
    for (var i = 0u; i < 27u; i++) {
        let cell = vec3u(i % 3u, i / 3u % 3u, i / 9u);
        let spot = vec3i(middle) + vec3i(cell) - 1;
        if any(spot < vec3i(0)) || any(spot >= vec3i(job.size)) { continue; }
        let place = vec3u(spot);
        let packed = dents[job.dent + (place.z * job.size.y + place.y) * job.size.x + place.x];
        let by = vec3f(unpack2x16snorm(packed.x), unpack2x16snorm(packed.y).x) * REACH;
        let a = vec3f(pull[cell.x].x, pull[cell.y].y, pull[cell.z].z);
        let b = vec3f(rise[cell.x].x, rise[cell.y].y, rise[cell.z].z);
        moved += mat4x3f(by * b.x * a.y * a.z, by * a.x * b.y * a.z, by * a.x * a.y * b.z,
            by * a.x * a.y * a.z);
    }
    return moved;
}

@compute @workgroup_size(64)
fn skin(@builtin(workgroup_id) group: vec3u, @builtin(local_invocation_index) local: u32) {
    let piece = pieces[group.x];
    let job = jobs[piece.x];
    let vertex = piece.y + local;
    if vertex >= job.count { return; }
    let bound = job.source + vertex;
    let posed = job.goal + vertex;

    var m = mat3x4f();
    for (var i = 0u; i < job.reach; i++) {
        let entry = influences[job.influences + vertex * job.reach + i];
        let weight = entry >> 16u;
        // Os pesos vêm do maior para o menor.
        if weight == 0u { break; }
        m += palettes[job.palette + (entry & 0xffffu)] * (f32(weight) / 65535.);
    }
    var at = vec3f(positions[bound * 3u], positions[bound * 3u + 1u], positions[bound * 3u + 2u]);
    let packed = frames[bound];
    var facing = direction(unpack2x16snorm(packed.x));
    var along = direction(unpack2x16snorm(packed.y));
    if job.size.x > 0u {
        let moved = dented(job, at);
        at += moved[3];
        let x = moved[0] + vec3f(1., 0., 0.);
        let y = moved[1] + vec3f(0., 1., 0.);
        let z = moved[2] + vec3f(0., 0., 1.);
        // Os cofatores levam a normal sem dividir por nada onde a chapa achata.
        facing = cross(y, z) * facing.x + cross(z, x) * facing.y + cross(x, y) * facing.z;
        along = x * along.x + y * along.y + z * along.z;
    }
    let p = vec4f(at, 1.) * m;
    positions[posed * 3u] = p.x;
    positions[posed * 3u + 1u] = p.y;
    positions[posed * 3u + 2u] = p.z;

    let normal = normalize(vec4f(facing, 0.) * m);
    along = vec4f(along, 0.) * m;
    let tangent = normalize(along - normal * dot(along, normal));
    // O bit mais baixo da última componente é o lado da bitangente.
    let side = packed.y & 0x10000u;
    let turned = pack2x16snorm(octahedron(tangent)) & ~0x10000u;
    frames[posed] = vec2u(pack2x16snorm(octahedron(normal)), turned | side);
}
