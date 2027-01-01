// Cena de prova da reconstrução. As medidas são pixels da tela.
struct Scene {
    jitter:vec2f,
    scale:vec2f,
    hand:vec2f,
    moved:vec2f,
    lens:vec4f,
}
@group(0) @binding(0) var<uniform> scene:Scene;
@group(0) @binding(0) var image:texture_2d<f32>;

@vertex fn triangle(@builtin(vertex_index) i:u32) -> @builtin(position) vec4f {
    return vec4f(f32(i&1u)*4.-1.,f32(i>>1u)*4.-1.,0.,1.);
}
struct Seen {
    @location(0) color:vec4f,
    @location(1) motion:vec2f,
    // O alfa é um em quem pode sair do lugar.
    @location(2) facing:vec4f,
    @builtin(frag_depth) depth:f32,
}
fn line(p:vec2f,a:vec2f,b:vec2f,width:f32)->bool {
    let way=b-a;
    return length(p-a-way*clamp(dot(p-a,way)/dot(way,way),0.,1.))<width*.5;
}
fn depth_of(distance:f32,held:bool)->f32 {
    let z=1.-(1.-scene.lens.y/distance)/scene.lens.z;
    return select(z,1.-(1.-z)*scene.lens.x,held);
}
@fragment fn draw(@builtin(position) texel:vec4f)->Seen {
    let p=(texel.xy-scene.jitter)*scene.scale;
    var color=vec3f(.12,.15,.17)*(.85+.15*sin(p.y*.9));
    var depth=depth_of(9.,false);
    var motion=vec2f(0.);
    var mover=0.;
    // A mão inclinada, sem parar em nenhuma linha de pixels.
    let away=p-scene.hand;
    let turned=vec2f(.94*away.x+.342*away.y,.94*away.y-.342*away.x);
    if scene.hand.x>-300. {
        if all(abs(turned)<vec2f(20.,11.)) {
            color=vec3f(.8,.45,.28);
            depth=depth_of(.5,true);
            motion=scene.moved;
            mover=1.;
        }
        return Seen(vec4f(color,0.),motion,vec4f(mover),depth);
    }
    // Fios mais finos que o pixel na frente de duas peças que podem sair do lugar, dois
    // deles tão juntos que num tremor enchem um bloco, e uma grade.
    if line(p,vec2f(50.,-9.),vec2f(47.,130.),9.) {
        color=vec3f(.3,.2,.12);
        depth=depth_of(8.,false);
        mover=1.;
    }
    if line(p,vec2f(-9.,20.),vec2f(210.,27.),.4) || line(p,vec2f(-9.,41.3),vec2f(210.,41.9),.35)
        || line(p,vec2f(70.,-9.),vec2f(78.,130.),.45)
        || line(p,vec2f(-9.,60.),vec2f(210.,62.),.5) || line(p,vec2f(-9.,61.5),vec2f(210.,63.5),.5) {
        color=vec3f(.03);
        depth=depth_of(7.,false);
        mover=0.;
    }
    if all(p>vec2f(110.,50.)) && all(p<vec2f(150.,96.)) && any(p%vec2f(6.,7.)<vec2f(1.2)) {
        color=vec3f(.5);
        depth=depth_of(6.,false);
    }
    let corner=p-vec2f(170.,70.);
    let board=vec2f(.8*corner.x+.6*corner.y,.8*corner.y-.6*corner.x);
    if all(abs(board)<vec2f(14.,8.)) {
        color=vec3f(.6,.5,.4);
        depth=depth_of(4.,false);
        mover=1.;
    }
    return Seen(vec4f(color,0.),motion,vec4f(mover),depth);
}
@fragment fn develop(@builtin(position) pixel:vec4f)->@location(0) vec4f {
    let c=textureLoad(image,vec2i(pixel.xy),0);
    return vec4f(c.rgb,c.a/20.);
}
