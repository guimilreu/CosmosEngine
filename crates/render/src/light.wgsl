// As constantes em maiúsculas que este arquivo não declara são as leituras do nível gráfico,
// de quality.rs.
struct Frame {
    view: mat4x4f,
    // Do mapa de sombra em desenho. Só os passos dele a usam.
    light: mat4x4f,
    eye: vec4f,
    sun: vec4f,
    // Cenário do jogo em X. Material neutro de estudo em Y. Um em Z se a prévia cabe onde está.
    mode: vec4f,
    // Quantos focos há em X.
    lights: vec4f,
    lamp: vec4f,
    // Dia, chuva, umidade e visibilidade do astro (negativa para a lua).
    climate: vec4f,
    direct: vec4f,
    horizon: vec4f,
    local_light: mat4x4f,
    // Mapas do sol, do mais fino ao mais largo, e os metros de um texel de cada.
    cascades: array<mat4x4f, 4>,
    texels: vec4f,
    // Remendos do asfalto: centro em X e Z e o inverso de meio lado.
    repairs: array<vec4f,16>,
    // Câmera do quadro anterior, sem o tremor do antialiasing temporal.
    before: mat4x4f,
    // Tremor em espaço de recorte em XY e tempo do quadro anterior em Z.
    jitter: vec4f,
    // Pixels internos por pixel da tela, número do quadro, um se nada andou e a
    // largura interna em pixels.
    sampling: vec4f,
}
@group(0) @binding(0) var<uniform> frame: Frame;
@group(0) @binding(1) var suns: texture_depth_2d_array;
@group(0) @binding(2) var filtering: sampler_comparison;
@group(0) @binding(3) var cover: texture_depth_2d;

@group(0) @binding(4) var atlas: texture_2d_array<f32>;
@group(0) @binding(5) var tiles: sampler;
@group(0) @binding(6) var dome: texture_2d_array<f32>;
@group(0) @binding(7) var smooth_clamp:sampler;
@group(0) @binding(8) var interior:texture_depth_2d;
@group(0) @binding(9) var normals:texture_2d_array<f32>;
// Aspereza em R e oclusão em G.
@group(0) @binding(10) var finishes:texture_2d_array<f32>;

// Bloco de sondas de um cômodo. O primeiro é a rua. Espelha Slot em indirect.rs.
struct Block {
    origin:vec4f,
    density:vec4f,
    dims:vec4f,
    page:vec4f,
    lo:vec4f,
    hi:vec4f,
    heart:vec4f,
}
@group(0) @binding(11) var<uniform> blocks:array<Block,40>;
// Bloco dono da célula, vizinho do outro lado do vão e parcela dele.
@group(0) @binding(12) var plan:texture_2d<u32>;
@group(0) @binding(13) var probe_r:texture_3d<f32>;
@group(0) @binding(14) var probe_g:texture_3d<f32>;
@group(0) @binding(15) var probe_b:texture_3d<f32>;
@group(0) @binding(16) var mirrors:texture_cube_array<f32>;

// Lanterna ou farol. Espelha Beam em gpu/beams.rs.
struct Beam {
    // Lente e, em W, um se é farol.
    at:vec4f,
    // Direção e, em W, a camada do mapa.
    way:vec4f,
    // A matriz com que o mapa foi desenhado, que pode ser a do quadro anterior.
    map:mat4x4f,
    // Fração da camada em uso, metros de um ponto a um metro da lente e se há mapa.
    tile:vec4f,
    // Mancha acesa no cenário, da mais forte à mais fraca e não na ordem dos focos:
    // centro e área, para onde olha, a luz que devolve e o cômodo em que cai.
    spot:vec4f,
    face:vec4f,
    glow:vec4f,
}
@group(0) @binding(17) var<uniform> beams:array<Beam,6>;
@group(0) @binding(18) var beam_maps:texture_depth_2d_array;
// Visibilidade ambiente em meia resolução e a profundidade de cada amostra.
@group(1) @binding(0) var occlusion:texture_2d<f32>;
// Sombra curta na resolução da cena: sol, foco mais próximo e fresta miúda.
@group(1) @binding(1) var contacts:texture_2d<f32>;

// Camadas de materials.pztex, na ordem de tools/pack_surfaces.cpp.
const PLASTER=0;
const OAK=1;
const TIMBER=2;
const ASPHALT=3;
const CONCRETE=4;
const LINEN=5;
const PEBBLE=6;
const ENAMEL=7;
const TURF=8;
const BARK=9;
const BRICK=10;
const RUST=11;
const SLATE=12;
const LEATHER=13;
const LITTER=14;
const ZINC=15;
const PLANKS=16;
const BOARDS=17;
const SPRAY=18;

struct Material {
    layer:i32,
    // Metros por repetição da foto.
    size:vec2f,
    // Quanto a foto varia em torno da cor do vértice.
    contrast:f32,
    relief:f32,
    // Aspereza média e quanto o mapa a faz oscilar.
    rough:f32,
    grit:f32,
    metal:f32,
    // Mancha larga que quebra a repetição nas superfícies grandes.
    stain:f32,
}
// O índice é o código dado por Mesh::finish. A partir de 29 são famílias
// deduzidas por family().
const MATERIALS=array<Material,36>(
    /*  0 liso neutro    */ Material(PEBBLE,vec2f(.45),.22,.05,.56,.35,0.,.03),
    /*  1 tecido         */ Material(LINEN,vec2f(.27),1.,.85,.88,.5,0.,.05),
    /*  2 madeira        */ Material(OAK,vec2f(1.83),.95,.5,.52,.8,0.,.05),
    /*  3 esmaltado      */ Material(PEBBLE,vec2f(.6),.12,.03,.23,.3,0.,.02),
    /*  4 papel          */ Material(PEBBLE,vec2f(.21),.35,.12,.84,.3,0.,.03),
    /*  5 objeto comum   */ Material(PEBBLE,vec2f(.25),.25,.16,.45,.5,0.,.03),
    /*  6 lataria        */ Material(ENAMEL,vec2f(1.3),.22,.05,.27,.6,0.,.04),
    /*  7 hortaliça      */ Material(PEBBLE,vec2f(.3),.8,.35,.42,.5,0.,.1),
    /*  8 pele           */ Material(PEBBLE,vec2f(.17),.3,.3,.5,.5,0.,.05),
    /*  9 cabelo         */ Material(TIMBER,vec2f(.11,.19),1.2,.5,.52,.5,0.,0.),
    /* 10 pano fino      */ Material(LINEN,vec2f(.27),1.,.85,.88,.5,0.,.05),
    /* 11 avesso de chapa*/ Material(ZINC,vec2f(.42),.9,.5,.6,.8,.45,.05),
    /* 12 casca          */ Material(BARK,vec2f(1.),1.15,1.2,.92,.6,0.,.12),
    /* 13 gramado        */ Material(TURF,vec2f(2.),1.,1.,.94,.4,0.,.12),
    /* 14 lâmina         */ Material(LITTER,vec2f(1.45),.35,.2,.62,.3,0.,0.),
    /* 15 madeira pintada*/ Material(TIMBER,vec2f(.9),.07,.24,.52,.5,0.,.07),
    /* 16 tijolo         */ Material(BRICK,vec2f(1.8),1.,1.1,.88,.5,0.,.1),
    /* 17 telha          */ Material(SLATE,vec2f(4.),1.,.8,.9,.4,0.,.12),
    /* 18 concreto       */ Material(CONCRETE,vec2f(2.),1.,.8,.86,.6,0.,.12),
    /* 19 reboco         */ Material(PLASTER,vec2f(2.),.8,.8,.86,.5,0.,.07),
    /* 20 tampo          */ Material(OAK,vec2f(1.83),1.,.35,.4,.7,0.,.05),
    /* 21 aço liso       */ Material(ENAMEL,vec2f(.7),.1,.03,.26,.9,1.,.02),
    /* 22 metal pintado  */ Material(ENAMEL,vec2f(1.1),.3,.1,.42,.7,0.,.04),
    /* 23 plástico       */ Material(PEBBLE,vec2f(.22),.15,.14,.42,.4,0.,.02),
    /* 24 papelão        */ Material(PEBBLE,vec2f(.21),.45,.15,.88,.3,0.,.05),
    /* 25 cerâmica       */ Material(PEBBLE,vec2f(.6),.1,.02,.17,.25,0.,.02),
    /* 26 borracha       */ Material(PEBBLE,vec2f(.3),.5,.35,.86,.4,0.,.05),
    /* 27 galvanizado    */ Material(ZINC,vec2f(.42),.9,.5,.44,.8,.85,.05),
    /* 28 vidro, em glass*/ Material(PEBBLE,vec2f(.6),.1,.02,.1,.2,0.,0.),
    /* 29 asfalto        */ Material(ASPHALT,vec2f(3.),1.15,1.1,.9,.5,0.,.1),
    /* 30 piso interno   */ Material(CONCRETE,vec2f(2.),.3,.08,.33,.7,0.,.04),
    /* 31 acabamento auto*/ Material(LEATHER,vec2f(.4),.45,.45,.66,.5,0.,.03),
    /* 32 metal exposto  */ Material(ENAMEL,vec2f(.7),.18,.05,.33,.9,0.,.04),
    /* 33 tábua pintada  */ Material(PLANKS,vec2f(1.),1.,1.,.62,1.,0.,.03),
    /* 34 assoalho       */ Material(BOARDS,vec2f(2.),1.,.6,.5,1.,0.,.04),
    /* 35 bloco pintado  */ Material(CONCRETE,vec2f(1.3),1.,.7,.8,.7,0.,.06),
);
// Nas superfícies escaneadas a cor é a da foto, inteira. Aqui está a cor de peça, em
// luz linear, que a deixa como foi fotografada, já com a correção de exposição: outra
// cor pede tinta, sol ou sujeira por cima. Zero é peça sem foto própria.
fn as_shot(kind:i32)->vec3f {
    switch kind {
        case 13: {return vec3f(.25,.2,.09);}
        case 18: {return vec3f(.283,.245,.173);}
        case 29: {return vec3f(.0723,.0704,.0666);}
        case 33: {return vec3f(.115,.165,.179);}
        case 34: {return vec3f(.187,.0745,.0099);}
        case 35: {return vec3f(.407,.366,.351);}
        default: {return vec3f(0.);}
    }
}
// Rumo e lugar da foto na mancha `k` do asfalto.
fn heading(k:f32)->mat2x2f {
    let a=hash(vec2f(k,7.3))*6.2832;
    return mat2x2f(cos(a),sin(a),-sin(a),cos(a));
}
fn spot(k:f32)->vec2f {return vec2f(hash(vec2f(k,1.7)),hash(vec2f(k,5.1)));}
// Peças sem código, ou metálicas dentro de uma família que não é metal.
fn family(code:i32,metal:f32,tint:vec3f,ground:bool,covered:bool)->i32 {
    if code>20 {return code;}
    switch code {
        case 1,4,8,9,10,11,12,13,14: {return code;}
        default: {}
    }
    if metal>.4505 {return 32;}
    if code==6 && metal<.1495 {return 31;}
    // Nenhuma madeira crua é verde ou azul. O veio não atravessa a tinta.
    if code==2 && (tint.g>tint.r || tint.b>tint.g) {return 15;}
    if code!=0 {return code;}
    if ground {return select(18,30,covered);}
    return select(0,22,metal>.0605);
}
fn linear_rgb(c:vec3f)->vec3f {
    return c*(c*(c*.305306011+.682171111)+.012522878);
}
fn wind(p:vec3f,t:f32)->vec3f{
    let sway = sin(t * 1.6 + p.x * .83 + p.z * 1.23);
    return p+vec3f(sway * (.012 + .019 * smoothstep(.35,3.,p.y)) * smoothstep(0.,.09,p.y),0.,
    .008 * sin(t * 2.3 + p.z + p.y*2.) * smoothstep(0.,.12,p.y));
}

// A mesma projeção mede a altura do primeiro obstáculo e protege o piso.
@vertex fn roof(@location(0) p: vec3f) -> @builtin(position) vec4f {
    return vec4f((p.x-AREA_MIDDLE.x)/AREA_HALF.x,(AREA_MIDDLE.y-p.z)/AREA_HALF.y,(32.-p.y)/33.,1.);
}
fn obstacle(at: vec2f) -> f32 {
    let uv = (at - AREA_CORNER) / AREA_SIZE;
    if any(uv < vec2f(0.)) || any(uv >= vec2f(1.)) { return -.16; }
    return 32. - 33.*textureLoad(cover, vec2i(uv*vec2f(textureDimensions(cover))), 0);
}

struct Point {
    // A cor só entra na profundidade exata que o contorno deixou.
    @invariant @builtin(position) clip: vec4f,
    @location(0) world: vec3f,
    @location(1) normal: vec3f,
    @location(2) tint: vec3f,
    @location(3) metal: f32,
    @location(4) surface: vec3f,
    // O mesmo ponto do mundo no quadro anterior.
    @location(5) before: vec3f,
}
struct Shown {
    // Alfa zero: só vidro e chuva o ocupam, e o histórico cede onde passam.
    @location(0) light: vec4f,
    @location(1) motion: vec2f,
}
// O que o contorno deixa em cada pixel.
struct Traced {
    // Normal virada para quem olha. O alfa é um em quem pode sair do lugar: a
    // reconstrução pergunta, em temporal.wgsl.
    @location(0) normal: vec4f,
    // Dono do pixel, só no cenário com textura: ver engine/shading.wgsl.
    @location(1) owner: vec2u,
}
// Quanto o ponto andou, em fração da tela, sem contar o tremor.
fn motion(now:vec3f,before:vec3f)->vec2f {
    let a=frame.view*vec4f(now,1.);
    let b=frame.before*vec4f(mix(before,now,frame.sampling.z),1.);
    return (a.xy/a.w-frame.jitter.xy-b.xy/max(b.w,1e-4))*vec2f(.5,-.5);
}
// Os quadros somados têm mais detalhe que a resolução interna de cada um. A
// textura sai dela já com essa nitidez.
fn finer()->f32 {
    return frame.sampling.x*.5;
}
fn sharper()->f32 {
    return log2(finer());
}
// Uma trama de quatro pixels que anda a cada quadro se dissolve na soma deles.
fn wandering(pixel:vec2f)->vec2f {
    let n=u32(frame.sampling.y);
    return pixel+vec2f(vec2u(n&3u,(n>>2u)&3u));
}
@vertex fn caster(@location(0) p: vec3f) -> @builtin(position) vec4f {
    return frame.light * vec4f(p,1.);
}
// Os vértices espelham Packed em mesh.rs: o metal vem na normal e a família, na cor. Ele
// anda de milésimo em milésimo, e todo limiar fica no meio de dois: em cima de um deles
// quem decidia era o arredondamento da placa.
fn metal_of(n:vec4f)->f32 {
    return n.w*32.767;
}
@vertex fn depth(@location(0) p: vec3f, @location(1) n: vec4f) -> @builtin(position) vec4f {
    if metal_of(n) > 1.5005 || (p.z < -8. && frame.mode.x==0.) {return vec4f(0.,0.,2.,1.);}
    return frame.light * vec4f(p,1.);
}
@vertex fn vertex(@location(0) p: vec3f, @location(1) n: vec4f, @location(2) tint: vec4f,
                  @location(3) at: vec2f) -> Point {
    return stand(p,p,n,tint,at);
}
@vertex fn moved(@location(0) p: vec3f, @location(1) n: vec4f, @location(2) tint: vec4f,
                 @location(3) at: vec2f, @location(4) before: vec3f) -> Point {
    return stand(p,before,n,tint,at);
}
fn swayed(p:vec3f,metal:f32,time:f32)->vec3f {
    if metal < 0. {return wind(p,time);}
    return p;
}
fn stand(p:vec3f,before:vec3f,n:vec4f,tint:vec4f,at:vec2f)->Point {
    let metal=metal_of(n);
    let q=swayed(p,metal,frame.eye.w);
    return Point(frame.view*vec4f(q,1.),q,n.xyz,tint.rgb,metal,vec3f(at,tint.w*255.),
        swayed(before,metal,frame.jitter.z));
}

fn hash(p: vec2f) -> f32 {
    var v = fract(p.xyx * vec3f(.1031,.1030,.0973));
    v += dot(v,v.yzx + 33.33);
    return fract((v.x+v.y)*v.z);
}
fn noise(p: vec2f) -> f32 {
    let k = floor(p);
    let t = smoothstep(vec2f(0.),vec2f(1.),fract(p));
    return mix(mix(hash(k),hash(k+vec2f(1.,0.)),t.x),
               mix(hash(k+vec2f(0.,1.)),hash(k+vec2f(1.)),t.x),t.y);
}

// Céus hemisféricos em coordenadas solares, filtrados conforme a rugosidade.
fn atmosphere(dir:vec3f, blur:f32) -> vec3f {
    let azimuth = atan2(dir.x,dir.z)-atan2(frame.sun.x,frame.sun.z);
    let height = asin(clamp(dir.y,0.,1.))*.63661977;
    let level = clamp(blur,0.,8.);
    let border = exp2(level)/1024.;
    let sunY = asin(clamp(frame.sun.y,0.,1.))*.63661977;
    // Leva o sol da foto para perto do sol do jogo. Acima de .55 a foto dobra
    // sobre si e as nuvens viram riscos verticais.
    let bend=clamp((.53-sunY)*3.,-.55,.55);
    let uv=vec2f(azimuth*.159154943+.593,clamp(1.-height+bend*height*(1.-height),border,1.-border));
    // A foto que não entra na mistura não se lê.
    let over=overcast();
    var clear=vec3f(0.);
    var grey=vec3f(0.);
    // Encoberto, o horizonte é a média das nuvens. A cor fixa deixava uma
    // faixa branca de neblina debaixo de um céu escuro.
    var mean=vec3f(0.);
    if over<1. {clear=textureSampleLevel(dome,tiles,uv,0,level).rgb;}
    if over>0. {
        grey=textureSampleLevel(dome,tiles,uv,1,level).rgb;
        mean=textureLoad(dome,vec2i(0),1,11).rgb;
    }
    // A foto do céu já vem revelada. Elevá-la ao quadrado afundava o azul, que num céu
    // de verdade tem quase metade do brilho médio. O ganho faz o céu valer um quinto da
    // luz do meio-dia, como num dia limpo com cúmulos.
    let day=clamp(frame.climate.x,0.,1.);
    let cloud=mix(clear*mix(.6,.78,day),grey*grey,over);
    let glow=pow(max(0.,dot(dir,frame.sun.xyz)),8.);
    let sunset=vec3f(1.32,.64,.33)*glow*(1.-frame.climate.y)*(1.-smoothstep(.0,.47,frame.sun.y));
    let weather=mix(vec3f(.18,.27,.45),vec3f(.93,1.,1.03),day);
    let tone=weather*mix(.12,2.7,day)+sunset*day;
    let low=mix(frame.horizon.xyz*mix(1.,1.45,day),mean*mean*tone,over);
    return mix(cloud*tone,low,(1.-smoothstep(.0,.105,dir.y))*.77);
}
// O céu fecha antes de a chuva apertar. Espelha sky() em indirect.rs.
fn overcast()->f32 {
    return smoothstep(.0,.35,frame.climate.y);
}
// Quanto da luz atravessa o ar. A vista alcança uns dez quilômetros em dia limpo, dois
// na bruma da noite e menos de um no aguaceiro. De noite a chuva fecha mais, e é contra
// esse véu que se recorta quem vem pela rua.
fn clear_air(d:f32)->f32 {
    let night=1.-clamp(frame.climate.x,0.,1.);
    // As gotas dos primeiros metros são desenhadas uma a uma e não contam aqui.
    let rain=frame.climate.y*(.004+.012*night)*max(d-8.,0.);
    return exp(-d*(.0004+.0016*night)-rain);
}
// Ar entre o olho e o ponto: a cor do céu que se vê atrás dele e, em W, quanto ela cobre.
fn air_to(p:vec3f)->vec4f {
    if frame.mode.x==0. {return vec4f(0.);}
    let ray=p-frame.eye.xyz;
    let d=length(ray);
    return vec4f(atmosphere(normalize(vec3f(ray.x,max(ray.y,.02*d),ray.z)),6.),1.-clear_air(d));
}
fn aerial(rgb:vec3f,p:vec3f)->vec3f {
    let air=air_to(p);
    return mix(rgb,air.rgb,air.w);
}
fn sky_light(dir:vec3f) -> vec3f {
    let day=frame.climate.x;
    var color = atmosphere(dir,0.);
    let cosine=clamp(dot(dir,frame.sun.xyz),0.,1.);
    let clear=1.-frame.climate.y;
    if frame.climate.w < 0. {
        let cell=dir*223.;
        let stars=hash(floor(cell.xy)+floor(cell.z)*11.);
        let star=(1.-smoothstep(.02,.21,length(fract(cell)-.5)))*smoothstep(.975,1.,stars);
        // Nuvem de chuva não deixa passar estrela nem o disco da lua.
        let bare=1.-smoothstep(.1,.6,frame.climate.y);
        color+=vec3f(.61,.76,.94)*((star*.68+smoothstep(.99987,.99991,cosine))*bare+.1*pow(cosine,64.)*clear);
    } else {
        color+=day*clear*vec3f(1.,.87,.71)*(.51*pow(cosine,125.)+40.*smoothstep(.99993,.99998,cosine));
    }
    return color;
}
fn pow5(x:f32)->f32 {
    return x*x*x*x*x;
}
// Refletância de Fresnel em incidência normal, distribuição GGX e visibilidade de Smith.
fn brdf(n:vec3f,v:vec3f,l:vec3f,albedo:vec3f,rough:f32,metal:f32)->vec3f {
    let h=normalize(v+l);
    let nl=clamp(dot(n,l),0.,1.);
    let nv=clamp(dot(n,v),.025,1.);
    let nh=clamp(dot(n,h),0.,1.);
    let f0=mix(vec3f(.04),albedo,metal);
    let f=f0+(1.-f0)*pow5(1.-clamp(dot(h,v),0.,1.));
    return ((1.-f)*albedo*(1.-metal)+f*lobe(nh,nl,nv,rough))*nl;
}
fn lobe(nh:f32,nl:f32,nv:f32,rough:f32)->f32 {
    let a=rough*rough;
    let a2=a*a;
    let d=nh*nh*(a2-1.)+1.;
    let spec=a2/max(.00001,d*d);
    let k=(rough+1.)*(rough+1.)*.125;
    let vis=.25/(mix(nl,1.,k)*mix(nv,1.,k));
    return min(spec*vis,26.);
}
// Afasta o ponto da própria superfície na medida em que a luz a rasa. O texel
// do mapa cobre mais parede quanto menor o ângulo, e é isso que listrava a geladeira.
// `far` é o afastamento de uma face rasante, em texels.
fn lifted(p:vec3f,n:vec3f,l:vec3f,texel:f32,far:f32)->vec3f {
    let nl=dot(n,l);
    return p+n*select(-1.,1.,nl>=0.)*texel*(.2+far*sqrt(max(0.,1.-nl*nl)));
}
fn lamp_visibility(p:vec3f,n:vec3f,same_room:bool) -> f32 {
    let l=normalize(frame.lamp.xyz-p);
    // Lado do texel a um metro da fonte no mapa de 1024 com 148 graus.
    let distance=max(.145,(frame.local_light*vec4f(p,1.)).w);
    let pt=frame.local_light*vec4f(lifted(p,n,l,.0068*distance,2.)+l*.004,1.);
    // Fora do cone do mapa ninguém sabe o que há no caminho. Só o cômodo da
    // própria lâmpada recebe luz ali.
    let beyond=select(0.,1.,same_room);
    if pt.w<=.145 {return beyond;}
    let q=pt.xyz/pt.w;
    let extent=max(abs(q.x),abs(q.y));
    if extent>=1. || q.z>=1.{return beyond;}
    let uv=q.xy*vec2f(.5,-.5)+.5;
    let a=vec2f(.0018,.00088);
    let b=vec2f(-a.y,a.x);
    let sum=textureSampleCompareLevel(interior,filtering,uv+a,q.z)
        +textureSampleCompareLevel(interior,filtering,uv-a,q.z)
        +textureSampleCompareLevel(interior,filtering,uv+b,q.z)
        +textureSampleCompareLevel(interior,filtering,uv-b,q.z);
    return mix(sum*.25,beyond,smoothstep(.75,1.,extent));
}
// Raio da penumbra por metro até quem faz a sombra: a tangente do raio aparente
// do sol, 0,267 grau. A folha a dez metros borra nove centímetros, o batente a
// meio, meio.
const SUN_RADIUS=.00466;
// Busca de quem tapa o sol até doze metros. Além disso a borda fica no limite.
const FARTHEST=12.;
// O ângulo de ouro, que separa uma amostra da seguinte.
const GOLDEN=mat2x2f(cos(2.399963),sin(2.399963),-sin(2.399963),cos(2.399963));
// `lean` é quanto a profundidade da própria face varia por texel, para a amostra
// afastada continuar nela, e `first`, para onde vai a primeira.
fn sun_map(map:i32,q:vec3f,texel:f32,deep:f32,lean:vec2f,first:vec2f)->f32 {
    let side=f32(textureDimensions(suns).x);
    let uv=q.xy*vec2f(.5,-.5)+.5;
    let reach=min(FARTHEST*SUN_RADIUS/texel,9.);
    var spread=0.;
    // Onde a penumbra não chega a um texel e meio, procurar não muda nada.
    if reach>1.5 {
        var found=0.;
        var above=0.;
        var way=first;
        for(var i=0;i<SUN_SEARCH;i++) {
            let o=way*sqrt((f32(i)+.5)/f32(SUN_SEARCH))*reach;
            way=GOLDEN*way;
            let at=clamp(vec2i(uv*side+o),vec2i(0),vec2i(i32(side)-1));
            let gap=q.z+dot(lean,o)-textureLoad(suns,at,map,0);
            if gap>0. {found+=1.;above+=gap;}
        }
        if found>0. {spread=above/found/deep*SUN_RADIUS/texel;}
    }
    let wide=clamp(spread,.9,reach+.9);
    let taps=select(SUN_THIN,SUN_WIDE,wide>1.6);
    var lit=0.;
    var way=first;
    for(var i=0;i<taps;i++) {
        let o=way*sqrt((f32(i)+.5)/f32(taps))*wide;
        way=GOLDEN*way;
        lit+=textureSampleCompareLevel(suns,filtering,uv+o/side,map,q.z+dot(lean,o));
    }
    return lit/f32(taps);
}
// Giro das amostras, outro a cada pixel e quadro. A reconstrução tira a média.
fn spun(p:vec3f)->f32 {
    let c=frame.view*vec4f(p,1.);
    let pixel=floor((c.xy/c.w*vec2f(.5,-.28125)+.5)*frame.sampling.w)+5.588238*(frame.sampling.y%64.);
    return 6.283185*fract(52.9829189*fract(dot(pixel,vec2f(.06711056,.00583715))));
}
// O mapa mais fino que contém o ponto manda, e perto da borda dele o seguinte
// entra aos poucos. Além de todos a rua recebe a média da sombra das copas e o
// cômodo, nada.
fn sunlight(p:vec3f,n:vec3f,indoors:bool)->f32 {
    if frame.direct.r+frame.direct.b<=0. {return 0.;}
    var lit=0.;
    var rest=1.;
    let turn=spun(p);
    let first=vec2f(cos(turn),sin(turn));
    let facing=dot(n,frame.sun.xyz);
    for(var i=0;i<4;i++) {
        let texel=frame.texels[i];
        let map=frame.cascades[i];
        // As amostras seguem a inclinação da face, então basta pouco: com dois
        // texels o sol atravessava a lâmina do portão.
        var q=(map*vec4f(lifted(p,n,frame.sun.xyz,texel,.6),1.)).xyz;
        let edge=max(max(abs(q.x),abs(q.y)),abs(2.*q.z-1.));
        if edge>=1. {continue;}
        // Quatro décimos de texel, na unidade da profundidade do mapa.
        let axis=vec3f(map[0].z,map[1].z,map[2].z);
        let deep=length(axis);
        q.z-=.4*texel*deep;
        // Um texel para o lado sobre a face anda isto na direção da luz.
        let across=normalize(vec3f(map[0].x,map[1].x,map[2].x));
        let down=-normalize(vec3f(map[0].y,map[1].y,map[2].y));
        let lean=select(vec2f(0.),clamp(vec2f(dot(n,across),dot(n,down))/max(facing,.1),vec2f(-4.),vec2f(4.))
            *sign(dot(axis,frame.sun.xyz))*-texel*deep,facing>0.);
        let share=rest*(1.-smoothstep(.86,.99,edge));
        lit+=share*sun_map(i,q,texel,deep,lean,first);
        rest-=share;
        if rest<.004 {return lit;}
    }
    return lit+rest*select(.72,0.,indoors);
}

// O sol na folha. Ela é miúda e já chega salpicada, e a copa tem camadas demais
// para procurar a penumbra em cada uma.
fn dappled(p:vec3f,n:vec3f)->f32 {
    if frame.direct.r+frame.direct.b<=0. {return 0.;}
    let turn=spun(p);
    let side=f32(textureDimensions(suns).x);
    for(var i=0;i<4;i++) {
        let q=(frame.cascades[i]*vec4f(lifted(p,n,frame.sun.xyz,frame.texels[i],1.),1.)).xyz;
        if max(max(abs(q.x),abs(q.y)),abs(2.*q.z-1.))>=.97 {continue;}
        let o=vec2f(cos(turn),sin(turn))*1.3/side;
        let uv=q.xy*vec2f(.5,-.5)+.5;
        return .5*(textureSampleCompareLevel(suns,filtering,uv+o,i,q.z)
            +textureSampleCompareLevel(suns,filtering,uv-o,i,q.z));
    }
    return .72;
}

struct Place {
    home:u32,
    next:u32,
    share:f32,
}
// A normal decide de que lado da parede o ponto está.
// `toward` aponta para o olho. O trecho até ele é ar livre por definição, então
// o passo nunca cai no miolo da parede nem do outro lado de uma vidraça.
fn place(p:vec3f,toward:vec3f)->Place {
    let at=p+toward*.22;
    let cell=(at.xz-AREA_CORNER)*8.;
    if any(cell<vec2f(0.)) || any(cell>=vec2f(textureDimensions(plan))) {return Place(0u,0u,0.);}
    let c=textureLoad(plan,vec2i(cell),0);
    if c.x>0u && (at.y<blocks[c.x].lo.y-.3 || at.y>blocks[c.x].hi.y+.1) {return Place(0u,0u,0.);}
    if c.z==0u {return Place(c.x,c.y,0.);}
    // Entre os centros das células a mistura anda aos poucos. Sem isso a parede ao
    // lado da porta aberta mostra um degrau a cada doze centímetros.
    let low=floor(cell-.5);
    let f=cell-.5-low;
    var share=0.;
    for(var i=0;i<4;i++) {
        let step=vec2i(i&1,i>>1u);
        let near=textureLoad(plan,vec2i(low)+step,0);
        let w=mix(1.-f,f,vec2f(step));
        share+=w.x*w.y*f32(select(c.z,near.z,near.x==c.x));
    }
    // Meio a meio na soleira. A rua é dezenas de vezes mais clara, e em linha reta
    // a última célula ainda se via.
    share/=255.;
    return Place(c.x,c.y,2.*share*share);
}
// Harmônicos de ordem um com reconstrução não linear, a mesma de irradiance() em
// indirect.rs.
fn unfold(probe:vec4f,n:vec3f)->f32 {
    let mean=max(probe.x,1e-6);
    let flow=length(probe.yzw);
    let r=min(flow/mean,.98);
    let q=.5+.5*dot(probe.yzw,n)/max(flow,1e-7);
    let a=(1.-r)*(1.-r)/(1.+r);
    return mean*(a+(1.-a)*(1.5+2.*r)*pow(max(q,0.),.5+2.*r));
}
fn probe_at(id:u32,p:vec3f)->vec3f {
    let b=blocks[id];
    let g=clamp((p-b.origin.xyz)*b.density.xyz,vec3f(0.),b.dims.xyz-1.);
    return vec3f(b.page.xy+g.xz+.5,g.y+.5)/vec3f(PROBE_PAGE,b.page.z,4.);
}
fn probe_light(id:u32,p:vec3f,n:vec3f)->vec3f {
    let at=probe_at(id,p+n*blocks[id].origin.w);
    return vec3f(unfold(textureSampleLevel(probe_r,smooth_clamp,at,0.),n),
        unfold(textureSampleLevel(probe_g,smooth_clamp,at,0.),n),
        unfold(textureSampleLevel(probe_b,smooth_clamp,at,0.),n));
}
fn indirect_light(at:Place,p:vec3f,n:vec3f)->vec3f {
    // O olho acostumado distingue vultos num cômodo interno sem lâmpada.
    let here=probe_light(at.home,p,n)+vec3f(.0026,.003,.0034);
    // A face que encara a rua e se vê da rua, como a cortina fechada, está atrás
    // de um vão e recebe o céu por ele, menos o que o batente e o vidro tapam.
    if at.home>0u && place(frame.eye.xyz,vec3f(0.)).home==0u && place(p+n*.5,vec3f(0.)).home==0u {
        return mix(here,probe_light(0u,p+n*.5,n),.6);
    }
    if at.share<=0. {return here;}
    // A parede em que o vão se abre está de costas para ele: a luz de lá chega
    // ao piso e ao batente, e a ela só depois de rebater.
    let astern=abs(n.y)<.5 && place(p-n*.35,vec3f(0.)).home==at.next;
    return mix(here,probe_light(at.next,p,n),at.share*select(1.,.15,astern));
}
// Se o raio que sobe da rua bate no teto de uma varanda, marquise ou beiral antes de
// sair ao céu. O reflexo fosco abre o raio, e a reconstrução junta os quadros.
fn roofed(p:vec3f,r:vec3f,rough:f32)->bool {
    let turn=spun(p);
    let ray=r+vec3f(cos(turn),0.,sin(turn))*rough*.6*fract(turn*2.7);
    if ray.y<=.01 {return false;}
    // Trinta centímetros adiante o ponto da fachada já está fora do telhado da casa.
    let above=obstacle(p.xz+normalize(ray.xz+1e-5)*.3)-.25;
    if above<p.y+.1 {return false;}
    return obstacle(p.xz+ray.xz*(above-p.y)/ray.y)>above-.35;
}
// Reflexo do cômodo projetado nas paredes dele. O alfa do cubo é o céu visto
// pelas aberturas e recebe a foto na resolução inteira.
fn mirrored(id:u32,p:vec3f,r:vec3f,rough:f32)->vec3f {
    let b=blocks[id];
    let level=clamp(rough,0.,1.)*5.;
    var probe=vec4f(0.);
    if id==0u {
        // Só enquanto um toma o lugar do outro os dois valem.
        if b.density.w<1. {
            let one=textureSampleLevel(mirrors,smooth_clamp,r,0,level);
            probe=vec4f(one.rgb*b.lo.w,one.a)*(1.-b.density.w);
        }
        if b.density.w>0. {
            let two=textureSampleLevel(mirrors,smooth_clamp,r,1,level);
            probe+=vec4f(two.rgb*b.hi.w,two.a)*b.density.w;
        }
    } else {
        let safe=select(r,vec3f(1e-4),abs(r)<vec3f(1e-4));
        let wall=max((b.lo.xyz-p)/safe,(b.hi.xyz-p)/safe);
        let hit=p+r*max(0.,min(wall.x,min(wall.y,wall.z)));
        probe=textureSampleLevel(mirrors,smooth_clamp,hit-b.heart.xyz,i32(id)+1,level);
        probe=vec4f(probe.rgb*b.lo.w,probe.a);
        // Um canto mais escuro que o centro também reflete menos, tanto mais
        // quanto mais aberto o lobo.
        let here=vec3f(textureSampleLevel(probe_r,smooth_clamp,probe_at(id,p),0.).x,
            textureSampleLevel(probe_g,smooth_clamp,probe_at(id,p),0.).x,
            textureSampleLevel(probe_b,smooth_clamp,probe_at(id,p),0.).x);
        let local=clamp(dot(here,vec3f(.2126,.7152,.0722))/b.heart.w,.1,2.);
        probe=vec4f(probe.rgb*mix(1.,local,rough),probe.a*mix(1.,min(1.,local),rough));
    }
    if probe.a<=.002 {return probe.rgb;}
    // Debaixo de cobertura o que se espelha é o forro, com a luz que chega ali.
    if id==0u && roofed(p,r,rough) {return probe.rgb+probe.a*probe_light(0u,p,r);}
    return probe.rgb+probe.a*atmosphere(normalize(vec3f(r.x,max(r.y,0.),r.z)),rough*7.);
}
// Reamostra a oclusão sem atravessar silhuetas.
fn contact_at(pixel:vec2f)->vec3f {
    return textureLoad(contacts,vec2i(pixel),0).rgb;
}
fn ambient_visibility(pixel:vec2f,z:f32)->f32 {
    let size=vec2f(textureDimensions(occlusion));
    let at=pixel*.5-.5;
    let base=floor(at);
    let f=at-base;
    var sum=0.;
    var total=0.;
    for(var i=0;i<4;i++) {
        let o=vec2f(f32(i&1),f32(i>>1));
        let s=textureLoad(occlusion,vec2i(clamp(base+o,vec2f(0.),size-1.)),0).rg;
        let bilinear=mix(1.-f,f,o);
        let w=(bilinear.x*bilinear.y+.01)*exp(-28.*abs(s.g-z)/z)+1e-5;
        sum+=s.r*w;
        total+=w;
    }
    return sum/total*contact_at(pixel).b;
}
// Rebotes entre paredes claras devolvem parte da luz perdida na fresta.
fn colored_visibility(ao:f32,albedo:vec3f)->vec3f {
    let a=2.0404*albedo-.3324;
    let b=-4.7951*albedo+.6417;
    let c=2.7552*albedo+.6903;
    return max(vec3f(ao),((ao*a+b)*ao+c)*ao);
}

// Lâmina transparente em alfa pré-multiplicado. O reflexo das duas faces soma
// à cena de trás. Só o próprio corpo e a poeira a encobrem.
fn glazed(f:Point)->vec4f {
    if f.metal>2.2505 {return liquid(f);}
    let p=f.world;
    let v=normalize(frame.eye.xyz-p);
    var n=normalize(f.normal);
    if dot(n,v)<0. {n=-n;}
    let nv=clamp(dot(n,v),0.,1.);
    let face=.04+.96*pow5(1.-nv);
    let mirror=2.*face/(1.+face);
    let r=reflect(-v,n);
    let at=place(p,v);
    let env=mirrored(at.home,p,r,.05);
    let sun=sunlight(p,n,at.home>0u);
    let glint=frame.direct.rgb*sun*60.*pow(max(0.,dot(r,frame.sun.xyz)),1400.);
    let tint=linear_rgb(f.tint);
    // Poeira fina e escorrida. Encobre mais quando a vista rasa o vidro.
    let film_of_dust=(.018+.04*noise(f.surface.xy*vec2f(9.,2.3))*noise(f.surface.xy*2.1))/max(.25,nv);
    let body=min(.5,.035/max(.2,nv));
    let light=probe_light(at.home,p,n)+frame.direct.rgb*sun*abs(dot(n,frame.sun.xyz))*1.3;
    let cover=1.-(1.-body)*(1.-film_of_dust);
    let through=(1.-mirror)*(1.-cover);
    let rgb=env*mirror+glint+(1.-mirror)*light*(tint*body+vec3f(.42,.4,.36)*film_of_dust);
    let cover_all=1.-through;
    return vec4f(aerial(rgb/max(cover_all,.01),p)*cover_all,cover_all);
}
// Água e combustível. O miolo deixa ver o que há atrás. A refração cresce para a borda
// da coluna, onde o olho já não vê o fundo reto, e sim o ambiente virado do avesso.
fn liquid(f:Point)->vec4f {
    let p=f.world;
    let v=normalize(frame.eye.xyz-p);
    let n=normalize(f.normal);
    let nv=dot(n,v);
    let at=place(p,v);
    let tint=linear_rgb(f.tint);
    if nv<=0. {
        // A parede de trás já vem na conta da refração da frente.
        if n.y<.35 {return vec4f(0.);}
        // Por baixo, a superfície é espelho e devolve a água: a linha escura do nível.
        let under=probe_light(at.home,p,vec3f(0.,-1.,0.))*tint*.22;
        return vec4f(aerial(under,p)*.75,.75);
    }
    let r=reflect(-v,n);
    let sun=sunlight(p,n,at.home>0u);
    let glint=frame.direct.rgb*sun*60.*pow(max(0.,dot(r,frame.sun.xyz)),1400.);
    // Só a superfície livre encontra o ar. A coluna encosta no plástico, que já reflete.
    let free=smoothstep(.35,.8,n.y);
    let mirror=(.02+.98*pow5(1.-nv))*free;
    let inside=refract(-v,n,.75);
    let across=normalize(inside-vec3f(0.,inside.y,0.)+vec3f(1e-5,0.,0.));
    let far=n-2.*dot(n,across)*across;
    let out=refract(inside,-far,1.333);
    let bent=select(reflect(inside,-far),out,dot(out,out)>.01);
    let rim=smoothstep(.15,.9,1.-nv)*(1.-free);
    // Quanto mais tinto o líquido, menos o miolo deixa passar.
    let dye=1.-min(tint.r,min(tint.g,tint.b));
    let body=clamp(.17+.75*rim+.55*dye*(1.-rim),0.,.92);
    let through=(1.-mirror)*(1.-body);
    let light=probe_light(at.home,p,n)+frame.direct.rgb*sun*.35;
    let deep=mix(light*.5,mirrored(at.home,p,bent,.12),max(rim,.35))*tint;
    let rgb=mirrored(at.home,p,r,.03)*mirror+glint*free+(1.-mirror)*deep*body;
    let cover_all=1.-through;
    return vec4f(aerial(rgb/max(cover_all,.01),p)*cover_all,cover_all);
}
@fragment fn glass(f:Point)->@location(0) vec4f {
    return glazed(f);
}

// Massas de cor do arvoredo vistas só através dos vãos da sala de prova.
fn canopy(p:vec2f) -> vec3f {
    let haze = vec3f(1.,.81,.49);
    let leaves = noise(p*37.)*.27 + noise(p*16.)*.32 + noise(p*6.)*.41;
    let clump = noise(p*1.8)*.25 + noise(p*.84)*.36 + leaves*.39;
    let horizon = smoothstep(-.35,1.5,p.y);
    let shade = mix(vec3f(.046,.095,.063),vec3f(.74,.34,.069),smoothstep(.2,.65,clump));
    let lit = mix(shade,vec3f(1.,.71,.18),smoothstep(.46,.72,leaves));
    var c = mix(lit,haze,smoothstep(.56,.66,clump+.07*(p.y-1.)));
    for (var i=0;i<5;i++) {
        let t = f32(i);
        let x = t*1.25-4.34+sin(t*41.)*.4+.14*sin(p.y*1.35+t);
        let trunk = abs(p.x-x);
        let branch = abs(p.x-x-(p.y-1.2)*(.4+hash(vec2f(t))*1.5));
        let bark = min(trunk+.018*p.y,select(1.,branch+.052,p.y>1.2));
        c = mix(vec3f(.21,.115,.051)+leaves*.08,c,smoothstep(.076,.10,bark));
    }
    return mix(vec3f(.17,.21,.095)+leaves*.24,c,horizon)*.91+vec3f(.075,.046,.018);
}
// Integral de Karis para o reflexo do ambiente.
fn reflectance(f0:vec3f,rough:f32,nv:f32)->vec3f {
    let r=rough*vec4f(-1.,-.0275,-.572,.022)+vec4f(1.,.0425,1.04,-.04);
    let a=min(r.x*r.x,exp2(-9.28*nv))*r.x+r.y;
    return f0*(-1.04*a+r.z)+1.04*a+r.w;
}
struct Rain {
    // Umidade nos poros, lâmina rasa que alisa e água parada.
    soak:f32,
    film:f32,
    pool:f32,
}
// A cor e o passe das poças chamam com o mesmo ponto e têm de achar a mesma água.
fn rain_on(p:vec3f,up:f32)->Rain {
    let water=frame.climate.z;
    if water<=0. || up<.6 {return Rain(0.,0.,0.);}
    // O vento e o respingo molham meio palmo para dentro da beira, em linha torta.
    // A placa fina não guarda chão seco: as quatro tomadas passam por fora dela.
    var open=0.;
    let drift=vec2f(noise(p.xz*3.7),noise(p.zx*3.7+9.))*.5-.25;
    for(var i=0;i<4;i++) {
        let o=vec2f(f32(i&1),f32(i>>1))*.56-.28;
        open+=.25*step(obstacle(p.xz+o+drift),p.y+.08);
    }
    open=smoothstep(0.,.75,open);
    let soak=water*open*smoothstep(.6,.95,up);
    if soak<=0. || p.y>.045 || p.y<-.3 || up<.97 {return Rain(soak,0.,0.);}
    // A água para onde o piso cede. O grão miúdo recorta a beira entre as pedras.
    var dip=noise(p.xz*.58)*.52+noise(p.xz*1.6)*.3+noise(p.xz*6.)*.12+noise(p.xz*43.)*.05;
    if p.y<0. && abs(p.z-ROAD)<4.1 {
        // A rua é abaulada: escorre para a guia, e o pneu afundou duas trilhas.
        let side=abs(p.z-ROAD);
        dip+=.34*smoothstep(2.9,3.95,side)+.05*(1.-smoothstep(.05,.3,abs(abs(side-1.96)-.76)));
    }
    // O remendo cedeu no meio, e a borda de betume segura a água.
    for(var i=0;i<16;i++) {
        let mend=frame.repairs[i];
        let o=(p.xz-mend.xy)*mend.zw;
        let r=dot(o*o,o*o);
        if r<1. {dip+=.34*(1.-smoothstep(.12,.95,r));}
    }
    let edge=.9-.2*water;
    let deep=open*water;
    return Rain(soak,deep*smoothstep(edge-.13,edge+.01,dip),min(1.,deep*1.5)*smoothstep(edge,edge+.035,dip));
}
// Quanto a chuva molha um ponto a céu aberto. O que se move seca ao entrar em casa,
// e o que a simulação guarda de umidade vale à parte.
fn soaked(p: vec3f, n: vec3f) -> f32 {
    let water = frame.climate.z;
    if water <= 0. || obstacle(p.xz) > p.y + .5 { return 0.; }
    return water * smoothstep(-.9, .5, n.y);
}

// Anéis de gota: a inclinação da água em volta de cada batida.
fn ripples(at:vec2f,far:f32)->vec2f {
    var slope=vec2f(0.);
    // De longe os anéis cabem num pixel e só borram o reflexo.
    let seen=frame.climate.y*(1.-smoothstep(8.,20.,far));
    if seen<=0. {return slope;}
    for(var i=0;i<3;i++) {
        let q=at*(1.9+1.5*f32(i))+f32(i)*17.3;
        let cell=floor(q);
        let beat=frame.eye.w*(1.5+.3*f32(i))+hash(cell+3.1);
        let phase=fract(beat);
        // Cada batida cai noutro lugar da célula.
        let turn=floor(beat);
        let away=fract(q)-.31-.38*vec2f(hash(cell+.83+turn),hash(cell+7.5-turn));
        let radius=length(away);
        let wave=(radius-phase*.3)*58.;
        slope+=away/max(radius,.01)*sin(wave)*exp(-wave*wave*.05)*(1.-phase)*.7;
    }
    return slope*seen;
}
// O que o passo de profundidade leva ao fragmento. São dois passos sobre a mesma
// malha, e este tem de ser o leve.
struct Faced {
    @invariant @builtin(position) clip: vec4f,
    @location(0) world: vec3f,
    @location(1) normal: vec3f,
    @location(2) @interpolate(flat) mover: f32,
}
// O número da cópia é um em quem pode sair do lugar, e zero no cenário.
@vertex fn faced(@location(0) p: vec3f, @location(1) n: vec4f,
                 @builtin(instance_index) mover: u32) -> Faced {
    let q=swayed(p,metal_of(n),frame.eye.w);
    return Faced(frame.view*vec4f(q,1.),q,n.xyz,f32(mover));
}
// A face que se vê, seja qual for o lado em que a peça foi desenhada.
fn seen_side(world:vec3f,normal:vec3f)->vec3f {
    let n=normalize(normal);
    return n*select(-.5,.5,dot(n,frame.eye.xyz-world)>=0.)+.5;
}
@fragment fn facing(f:Faced)->Traced {
    return Traced(vec4f(seen_side(f.world,f.normal),f.mover),vec2u(0u));
}
// Um foco no ponto, sem contar o que há no caminho.
fn beam_at(i:i32,p:vec3f)->vec3f {
    let axis=beams[i].way.xyz;
    let dir=p-beams[i].at.xyz;
    if beams[i].at.w<.5 {
        let a=dot(normalize(dir),axis);
        // Foco, halo do refletor e a luz que escapa em volta.
        let spot=1.3*smoothstep(.955,.999,a)+.8*smoothstep(.87,.985,a)+.07*smoothstep(.45,.95,a);
        // O olho se fecha para o que a lanterna acende de perto, e só ali. Descer a luz na
        // origem guarda o relevo do rosto, que comprimir na tela achatava. O rebote, em
        // beams.rs, segue com a luz inteira.
        let near=mix(.5,1.,smoothstep(1.2,3.,length(dir)));
        return vec3f(1.,.91,.72)*spot*near*.75/(1.+.045*dot(dir,dir))*smoothstep(.02,.1,length(dir));
    }
    let ahead=dot(axis.xz,dir.xz);
    if ahead<=0. || ahead>=31. {return vec3f(0.);}
    let across=abs(dot(dir.xz,vec2f(-axis.z,axis.x)));
    let spread=vec2f(max(across-.3,0.),(dir.y-axis.y*ahead)*2.2);
    let cone=length(spread)/(.82+ahead*.36);
    let beam=(1.-smoothstep(.52,1.08,cone))*(1.-smoothstep(21.,31.,ahead));
    return vec3f(1.,.85,.59)*beam*2.5/(1.+.018*ahead*ahead);
}
// Raio da luz, em metros: a sombra é nítida junto de quem a faz e abre com a
// distância. Conta o halo do refletor, mais largo que a lâmpada.
const LENS=.042;
fn beam_visibility(i:i32,p:vec3f,n:vec3f,l:vec3f)->f32 {
    let tile=beams[i].tile;
    if tile.z<=0. {return 1.;}
    let map=beams[i].map;
    let deep=(map*vec4f(p,1.)).w;
    if deep<=.13 {return 1.;}
    let texel=deep*tile.y;
    let pt=map*vec4f(lifted(p,n,l,texel,1.6),1.);
    let q=pt.xyz/pt.w;
    let extent=max(abs(q.x),abs(q.y));
    if extent>=1. || q.z>=1. {return 1.;}
    let side=f32(textureDimensions(beam_maps).x);
    let edge=side*tile.x-1.;
    let at=(q.xy*vec2f(.5,-.5)+.5)*side*tile.x;
    let layer=i32(beams[i].way.w);
    let turn=spun(p);
    let first=vec2f(cos(turn),sin(turn));
    // Só o foco mais próximo mede a distância de quem tapa. Os outros borram um pouco.
    var wide=1.6;
    if i==0 {
        let reach=clamp(3.*LENS/texel,1.5,16.);
        var found=0.;
        var before=0.;
        var way=first;
        for(var k=0;k<BEAM_SEARCH;k++) {
            let o=way*sqrt((f32(k)+.5)/f32(BEAM_SEARCH))*reach;
            way=GOLDEN*way;
            let z=textureLoad(beam_maps,vec2i(clamp(at+o,vec2f(0.),vec2f(edge))),layer,0);
            // Da profundidade do mapa à distância da lente: plano próximo 0,12 e distante 32.
            if z<q.z {found+=1.;before+=3.84/(32.-z*31.88);}
        }
        if found==0. {return 1.;}
        wide=clamp(LENS*max(deep*found/before-1.,0.)/texel,1.,reach);
    }
    var lit=0.;
    var way=first;
    for(var k=0;k<BEAM_TAPS;k++) {
        let o=way*sqrt((f32(k)+.5)/f32(BEAM_TAPS))*wide;
        way=GOLDEN*way;
        lit+=textureSampleCompareLevel(beam_maps,filtering,clamp(at+o,vec2f(.5),vec2f(edge))/side,layer,q.z);
    }
    return mix(lit/f32(BEAM_TAPS),1.,smoothstep(.93,1.,extent));
}
// O que uma superfície faz com a luz que chega direto. As quatro últimas parcelas
// vão de 0 a 1 e se misturam onde dois materiais se encontram.
struct Matter {
    // Normal da malha e normal com o relevo da textura.
    side:vec3f,
    n:vec3f,
    albedo:vec3f,
    rough:f32,
    conductor:f32,
    open:f32,
    flesh:f32,
    hair:f32,
    eye:f32,
    leaf:f32,
}
// Como `brdf`, já com o cosseno.
fn struck(m:Matter,v:vec3f,l:vec3f)->vec3f {
    if m.leaf>0. {
        // Atravessa a folha uma luz mais quente que a refletida, e ela acende quando
        // está entre o olho e o foco. As vizinhas tapam quase todo o reflexo rasante,
        // que sozinho embranquece a relva contra a lua.
        let through=.45*max(-dot(m.n,l),0.)+.4*pow(max(dot(-v,l),0.),4.);
        return m.albedo*(max(dot(m.n,l),0.)+vec3f(1.25,1.1,.5)*through*m.open)
            +brdf(m.n,v,l,vec3f(0.),m.rough,0.)*.22*m.open;
    }
    let body=m.flesh+m.hair+m.eye;
    if body<=.004 {return brdf(m.n,v,l,m.albedo,m.rough,m.conductor);}
    // Um lóbulo só para todas as matérias do ponto.
    let other=1.-body;
    let h=normalize(v+l);
    let bent=normalize(mix(m.n,m.side,m.eye));
    let nl=clamp(dot(bent,l),0.,1.);
    let nv=clamp(dot(bent,v),.025,1.);
    let nh=clamp(dot(bent,h),0.,1.);
    let grazing=pow5(1.-clamp(dot(h,v),0.,1.));
    let f0=mix(vec3f(.04),m.albedo,m.conductor);
    let f=f0+(1.-f0)*grazing;
    let shine=lobe(nh,nl,nv,mix(m.rough,.1,m.eye))*nl;
    var rgb=other*((1.-f)*m.albedo*(1.-m.conductor)*nl+f*shine);
    if m.flesh>.004 {
        // Por baixo da pele a luz vermelha anda mais longe: apaga o relevo miúdo e
        // passa um pouco da linha da sombra. O brilho da oleosidade não anda.
        let wide=vec3f(.36,.16,.08);
        let facing=vec3f(dot(normalize(mix(m.n,m.side,.8)),l),
            dot(normalize(mix(m.n,m.side,.45)),l),dot(m.n,l));
        let soft=max((facing+wide)/(1.+wide),vec3f(0.))/(1.+.4*wide);
        rgb+=m.flesh*(m.albedo*soft+.05*pow5(1.-nv)*soft.g
            +f*(.62*shine+.3*lobe(nh,nl,nv,max(.12,m.rough*.55))*nl));
    }
    if m.hair>.004 {
        // O fio pende e brilha em faixa, atravessado à luz.
        let strand=normalize(vec3f(0.,-1.,0.)+m.side*(m.side.y+.02)+(m.n-m.side)*.6);
        let along=dot(strand,h);
        let ring=sqrt(max(1.-along*along,0.));
        let lit=smoothstep(-.15,.45,dot(m.side,l));
        // Com a lanterna junto do olho a cabeça inteira cai na faixa: larga e clara, ela
        // acinzentava o cabelo preto.
        let tight=max(1.5/max(pow(m.rough,3.),.01),14.);
        rgb+=m.hair*lit*(m.albedo*max((dot(m.n,l)+.3)/1.3,0.)
            +.011*pow(ring,tight)+.16*m.albedo*pow(ring,tight*.25))*m.open;
    }
    if m.eye>.004 {
        // Branco difuso por baixo, córnea molhada por cima. A pálpebra tapa os dois, e o
        // cílio faz sombra até com a lanterna de frente.
        rgb+=m.eye*(.36*m.albedo*max((dot(m.side,l)+.25)/1.25,0.)*m.open
            +f*shine*smoothstep(.1,.5,m.open));
    }
    return rgb;
}
// O que a mancha de cada foco devolve ao cômodo. Dentro de casa uma parte dá a volta
// pelas outras paredes e chega sem direção.
fn rebounds(p:vec3f,n:vec3f,home:Place)->vec3f {
    var rgb=vec3f(0.);
    // Só percorrer o laço vazio custava 0,2 ms na tela cheia.
    if beams[0].glow.r<=0. {return rgb;}
    for(var i=0;i<2;i++) {
        if beams[i].glow.r<=0. {continue;}
        let to=beams[i].spot.xyz-p;
        let far=dot(to,to);
        if far>196. {continue;}
        let l=to*inverseSqrt(max(far,1e-4));
        let face=beams[i].face.xyz;
        let sent=max(dot(face,-l),0.)*max((dot(n,l)+.2)/1.2,0.);
        if u32(beams[i].glow.w)!=home.home {continue;}
        let loose=select(.03,.17,home.home>0u);
        rgb+=beams[i].glow.rgb*(sent/(far+beams[i].spot.w+.05)+loose/(far*.35+beams[i].spot.w+4.));
    }
    return rgb;
}
// Lanterna, farol e lâmpada. Servem à malha fixa e às superfícies da engine.
// `touch` é a sombra de contato do foco mais próximo.
fn local_lights(p:vec3f,m:Matter,v:vec3f,home:Place,touch:f32)->vec3f {
    // O foco não aparece no reflexo do ambiente, e o metal sem difuso sumiria nele.
    var body=m;
    body.conductor=0.;
    var rgb=vec3f(0.);
    let count=i32(frame.lights.x);
    if count==0 && frame.lamp.w<=0. {return rgb;}
    // Na rua, de dia, a borda do facho some contra o sol muito antes de chegar a zero.
    let least=.0002+select(0.,.012*frame.climate.x,home.home==0u);
    for(var i=0;i<6;i++) {
        if i>=count {continue;}
        let light=beam_at(i,p);
        if light.r<least {continue;}
        let l=normalize(beams[i].at.xyz-p);
        let facing=dot(m.side,l);
        if facing<=-.3*m.flesh && m.leaf<=0. {continue;}
        let toward=select(m.side,-m.side,facing<0. && m.leaf>0.);
        let reach=beam_visibility(i,p,toward,l)*select(1.,touch,i==0);
        if reach<=0. {continue;}
        rgb+=light*reach*struck(body,v,l);
    }
    if frame.lamp.w>0. {
        // Os mesmos números de lamp_power() em indirect.rs, que cuida do rebote.
        let to=frame.lamp.xyz-p;
        let distance2=dot(to,to);
        if distance2<49. {
            let dir=to*inverseSqrt(max(distance2,.0001));
            let reach=1.-smoothstep(4.,7.,sqrt(distance2));
            let power=(7.+4.*smoothstep(2.8,3.6,frame.lamp.y))/(1.+distance2);
            let same=home.home>0u && place(frame.lamp.xyz,vec3f(0.)).home==home.home;
            rgb+=vec3f(1.,.708,.38)*reach*power*smoothstep(-.1,.24,dir.y)
                *lamp_visibility(p,m.side,same)*struck(m,v,dir);
        }
    }
    return rgb;
}
// Gotas paradas e escorridos numa chapa, em metros sobre ela com a descida em Y:
// inclinação da água em XY e quanto há dela em Z.
fn beads(at:vec2f,steep:f32)->vec3f {
    var water=vec3f(0.);
    for(var i=0;i<2;i++) {
        let q=at*(74.+61.*f32(i))+f32(i)*19.7;
        let cell=floor(q);
        let size=.12+.33*hash(cell+4.1);
        let o=(fract(q)-.5-.3*(vec2f(hash(cell),hash(cell+8.3))-.5))/size;
        let body=(1.-smoothstep(.72,1.,length(o)))*step(.42,hash(cell+2.6));
        water=mix(water,vec3f(o*.8,1.),body);
    }
    // Uma em cada tantas engorda, desce e deixa o rastro liso.
    let lane=floor(at.x*31.);
    let pace=hash(vec2f(lane,5.3));
    let fall=fract(at.y*.9-frame.eye.w*(.03+.1*pace)*step(.001,frame.climate.y)+pace*7.);
    let bend=.16*sin(at.y*46.+pace*40.)+.09*sin(at.y*117.+lane);
    let x=(fract(at.x*31.)-.5-bend*.6)/mix(.05,.13,smoothstep(.93,1.,fall));
    let run=(1.-smoothstep(.6,1.,abs(x)))*smoothstep(.25,.9,fall)*step(.5,pace)*steep;
    return mix(water,vec3f(x*.7,0.,1.),run);
}
// Material neutro, para julgar só a forma.
fn sculpted(n:vec3f,v:vec3f,sun:f32,contact:f32)->vec3f {
    let key=normalize(vec3f(.49,.86,.32));
    let t=.21+.31*max(0.,dot(n,key))+.12*n.y+.07*max(0.,dot(n,v));
    return vec3f(1.,.969,.914)*t*(.71+.29*sun)*contact;
}
// Peça feita por código: cor, metal e família de acabamento por vértice. `real` é falso na
// prévia: ali os mapas de oclusão e de contato são os do que está atrás dela.
fn painted(f: Point, real: bool) -> vec4f {
    let p = f.world;
    if p.z < -8. && frame.mode.x==0. {return vec4f(canopy(p.xy)*1.6,1.);}
    var side = normalize(f.normal);
    let metal = max(f.metal,0.);
    let tex = f.surface.xy;
    let material = round(f.surface.z);
    let dx=dpdx(p);let dy=dpdy(p);
    // Folha simples vista pelo avesso, como a lâmina do portão: sem virar a normal
    // o lado de dentro recebia o sol que bate fora.
    let plane=cross(dx,dy);
    let turned=dot(plane,side)*dot(plane,frame.eye.xyz-p);
    if turned<0. && abs(dot(plane,side))>.5*length(plane) {side=-side;}
    var n=side;
    // A textura sai na nitidez da tela, que é mais fina que a resolução interna.
    let du=dpdx(tex)*finer();
    let dv=dpdy(tex)*finer();
    let v = normalize(frame.eye.xyz-p);
    if f.metal>3.0005 {return vec4f(sky_light(-v),1.);}
    if f.metal>1.3805 && f.metal<1.4995 {
        if frame.lamp.w>0. && distance(p,frame.lamp.xyz)<.4 {
            return vec4f(vec3f(1.,.74,.4)*11.,1.);
        }
        let crt=.65+.14*sin(p.y*810.+frame.eye.w*9.)+.08*hash(f.clip.xy+floor(frame.eye.w*12.));
        return vec4f(f.tint*crt,1.);
    }
    let l=frame.sun.xyz;
    let warm=frame.direct.rgb*2.91;
    let d=length(frame.eye.xyz-p);
    let home=place(p,v);
    let indoors=home.home>0u;
    var contact=1.;
    var touch=vec3f(1.);
    if real {
        contact=ambient_visibility(f.clip.xy,(frame.view*vec4f(p,1.)).w);
        touch=contact_at(f.clip.xy);
    }
    // O avesso de uma chapa fina só vê o sol que a atravessaria: a barriga da
    // lâmina do portão é mais rasa que o texel do segundo mapa.
    let shut=material==11.;
    if frame.mode.y>0. {
        var sun=0.;
        if !shut {sun=sunlight(p,side,indoors)*touch.r;}
        return vec4f(sculpted(n,v,sun,contact),1.);
    }
    let road=n.y>.91 && p.y<0. && abs(metal-.29)<.0095;
    let car=material==6.;
    if car && f.tint.b>f.tint.r && f.tint.r<.26 && metal>.3105 && metal<.3995 {
        let glare=pow5(1.-abs(dot(n,v)));
        let rgb=vec3f(.02,.028,.032)*probe_light(home.home,p,n)
            +mirrored(home.home,p,reflect(-v,n),.06)*(.06+.94*glare);
        return vec4f(aerial(rgb,p),1.);
    }
    // Só o chão pergunta se há cobertura. Placa e cano por cima não fazem cômodo: ela tem
    // de ser larga.
    let ground=abs(p.y)<.05 && n.y>.96;
    let covered=ground && (indoors || (d<35. && obstacle(p.xz)>p.y+.38
        && max(obstacle(p.xz+.3),obstacle(p.xz-.3))>p.y+.38));
    // Tinta de faixa é película lisa: não leva a foto da calçada.
    let striped=!road && material==0. && abs(p.z-ROAD)<4.02 && p.y<0. && n.y>.92 && metal<.0095;
    let kind=select(family(i32(material),metal,f.tint,ground,covered),select(0,29,road),road || striped);
    let m=MATERIALS[kind];
    var uv=tex/m.size;
    var tu=du/m.size;
    var tv=dv/m.size;
    // No asfalto a foto muda de rumo e de lugar em manchas de uns três metros, sem
    // emenda reta: a trinca grande morre na mancha seguinte e nunca volta igual.
    var patch0=0.;
    var first=mat2x2f(1.,0.,0.,1.);
    if road {
        patch0=noise(p.xz*.2)*4.+noise(p.xz*.021)*12.;
        first=heading(floor(patch0));
        uv=first*uv+spot(floor(patch0));
        tu=first*tu;
        tv=first*tv;
    }
    // Bloco de 20 x 40 cm em amarração: cada um tem o seu pedaço de foto.
    let row=floor(tex.y/.2);
    let run=tex.x/.4-.5*fract(row*.5)*2.;
    let unit=vec2f(floor(run),row);
    if kind==35 {uv+=vec2f(hash(unit),hash(unit+17.3));}
    // O último nível é a média da foto. Dividir por ela deixa só a variação
    // de matiz e luz, e a cor pedida pela peça continua sendo a média.
    let shot=textureSampleGrad(atlas,tiles,uv,m.layer,tu,tv);
    var photo=shot.rgb;
    // Quanto da foto é camada pintada, a única que a cor da peça troca.
    var coated=1.;
    let average=textureLoad(atlas,vec2i(0),m.layer,10).rgb;
    var slope=textureSampleGrad(normals,tiles,uv,m.layer,tu,tv).xy*2.-1.;
    if road {
        let after=floor(patch0)+1.;
        let turn=heading(after);
        let back=turn*transpose(first);
        let at=turn*(tex/m.size)+spot(after);
        let other=textureSampleGrad(atlas,tiles,at,m.layer,back*tu,back*tv).rgb;
        let bump=textureSampleGrad(normals,tiles,at,m.layer,back*tu,back*tv).xy*2.-1.;
        // A troca segue o claro e o escuro das duas: a trinca acaba em grão, não em névoa.
        let swap=smoothstep(.38,.62,fract(patch0)+2.5*(other.g-photo.g));
        photo=mix(photo,other,swap);
        slope=mix(slope,transpose(back)*bump,swap);
    }
    var surface=textureSampleGrad(finishes,tiles,uv,m.layer,tu,tv).rg;
    if kind==33 {
        // O metal da peça traz o desgaste. Sol, respingo e pisada comem a tinta em
        // manchas que atravessam as tábuas; na foto, a madeira nua fica meia altura abaixo.
        let flat0=select(vec2f(p.x+p.z,p.y),p.xz,abs(side.y)>.7);
        let loss=4.*metal+.85*(noise(flat0*vec2f(1.3,2.6))-.5)+.42*(noise(flat0*vec2f(6.,17.))-.5);
        let bare=smoothstep(.4,.46,loss);
        let kept=fract(uv.y-.12)<.5;
        // Fora da mancha, a tábua vizinha entra em trechos, e a emenda segue o claro e
        // escuro das duas: os nós deixam de voltar a cada metro.
        let next=uv+vec2f(.37,select(.166,select(0.,.502,kept),bare>0.));
        let other=textureSampleGrad(atlas,tiles,next,m.layer,tu,tv);
        let near=smoothstep(.44,.56,noise(vec2f((p.x+p.z)*1.9,p.y*6.8))+.9*(other.g-shot.g))
            *(1.-smoothstep(.3,.4,loss));
        let swap=select(near,smoothstep(.46,.56,loss+.5*(other.g-shot.g)),bare>0.);
        photo=mix(photo,other.rgb,swap);
        coated=mix(shot.a,other.a,swap);
        slope=mix(slope,textureSampleGrad(normals,tiles,next,m.layer,tu,tv).xy*2.-1.,swap);
        surface=mix(surface,textureSampleGrad(finishes,tiles,next,m.layer,tu,tv).rg,swap);
    }
    if kind==35 {
        // Junta frisada de um centímetro, que a demão cobriu sem encher. Longe, ela
        // vale a fração do ponto que ocupa.
        let wave=.0016*(noise(tex*23.)-.5);
        let off=vec2f((fract(run+.5)-.5)*.4,(fract(tex.y/.2+.5)-.5)*.2)+wave;
        let wide=vec2f(.0052);
        let grain=vec2f(length(vec2f(du.x,dv.x)),length(vec2f(du.y,dv.y)));
        let reach=max(wide,.75*grain);
        let groove=(1.-smoothstep(.6*reach,1.25*reach,abs(off)))*wide/reach;
        // Fiada e prumo se encontram numa junta só.
        let joint=max(groove.x,groove.y);
        let coat=textureSampleGrad(atlas,tiles,tex/2.,PLASTER,du/2.,dv/2.).rgb;
        let age=4.*metal;
        let foot=1.-smoothstep(.05,.75,tex.y+.35*(noise(vec2f(tex.x*1.7,3.))-.5));
        let drip=smoothstep(.45,.9,noise(vec2f(tex.x*6.5,tex.y*.45)))*noise(tex*.8);
        let grime=clamp(.55*foot*(.4+noise(tex*vec2f(3.,5.)))+age*(.55*drip+.25*noise(tex*.6)),0.,.8);
        let tone=.95+.1*hash(unit+3.1);
        let paint=coat*tone*mix(vec3f(1.),vec3f(.6,.52,.41),grime);
        // A tinta salta primeiro no respingo e na aresta do bloco.
        let lost=.3*age+.09*foot+.07*joint+.62*noise(tex*vec2f(1.6,2.3))+.14*noise(tex*13.)
            +.05*(shot.g/average.g-1.);
        let gone=smoothstep(.86,.9,lost);
        // Embaixo da demão de cor aparece antes a antiga, branca, e só no meio o bloco.
        let older=smoothstep(.79,.82,lost);
        photo=mix(mix(paint,coat*1.45,older),shot.rgb,gone)*(1.-.15*joint);
        coated=1.-max(older,gone);
        // A película tapa quase todo o poro do bloco e deixa um degrau onde quebrou.
        slope=slope*mix(.55,1.,gone)-clamp(off/wide,vec2f(-1.),vec2f(1.))*groove*1.05;
        surface.g*=1.-.45*joint;
    }
    let tangent=cross(dy,n)*tu.x+cross(n,dx)*tv.x;
    let bitangent=cross(dy,n)*tu.y+cross(n,dx)*tv.y;
    let gain=inverseSqrt(max(1e-12,max(dot(tangent,tangent),dot(bitangent,bitangent))));
    n=normalize(n+(slope.x*tangent+slope.y*bitangent)*gain*m.relief
        *inverseSqrt(max(.1,1.-dot(slope,slope))));
    // Atenua os brilhos que oscilam em filetes menores que um pixel.
    let nx=dpdx(n);
    let ny=dpdy(n);
    let variance=min(.085,.22*(dot(nx,nx)+dot(ny,ny)));
    var rough0=m.rough+m.grit*(surface.r-textureLoad(finishes,vec2i(0),m.layer,10).r);
    var conductor=max(m.metal,clamp((metal-.4)*2.45,0.,.97));
    let base=linear_rgb(max(f.tint,vec3f(.03)));
    let ratio=min(photo/max(average,vec3f(.004)),vec3f(3.2));
    let stain=1.+m.stain*(noise(tex*.57)*1.3+noise(tex*2.3)*.7-1.);
    var albedo=base*max(mix(vec3f(1.),ratio,m.contrast),vec3f(.06))*stain;
    let own=as_shot(kind);
    if own.x>0. {
        if kind==13 {
            // Manchas de folha caída entre as de relva.
            let litter=textureSampleGrad(atlas,tiles,uv*.67,LITTER,tu*.67,tv*.67).rgb;
            photo=mix(litter*.8,photo,smoothstep(.2,.62,noise(p.xz*.44)*.8+.3*noise(p.xz*2.)));
            if metal>.0205 {
                // Falha no gramado: o metal da peça diz quanto, e a terra entra pelo
                // fundo da relva. O grão é o da brita miúda.
                let grain=textureSampleGrad(atlas,tiles,tex/1.7,ASPHALT,du/1.7,dv/1.7).g
                    /textureLoad(atlas,vec2i(0),ASPHALT,10).g;
                let gone=4.*metal+.75*(noise(p.xz*1.4)-.5)+.45*(noise(p.xz*7.)-.5)-1.2*(photo.g-average.g);
                let open=smoothstep(.34,.78,gone);
                photo=mix(photo,vec3f(.108,.084,.038)*(.5+.5*min(grain,2.)),open);
                coated=1.-open;
            }
        }
        albedo=photo*mix(vec3f(1.),base/own,coated)*stain;
    } else if car && kind==6 {
        let flake=textureSampleGrad(atlas,tiles,tex/1.7,RUST,du/1.7,dv/1.7).rgb;
        // A ferrugem nasce onde a chapa dobra e onde a água da rua respinga. A
        // curvatura sai da normal por metro, igual em qualquer carro e distância.
        let bend=min(1.,length(vec2f(length(dpdx(side)),length(dpdy(side))))
            /max(length(vec2f(length(dx),length(dy))),1e-5)*.06);
        let splash=1.-smoothstep(.25,.85,p.y);
        let wear=noise(tex*1.3)*.58+noise(tex*5.)*.27+noise(tex*21.)*.15
            +.17*bend+.13*splash+.5*(flake.r-flake.b-.15);
        let decay=smoothstep(.72,.93,wear);
        // Antes de comer a tinta ela escorre e mancha em volta.
        albedo*=mix(vec3f(1.),vec3f(.78,.56,.38),.6*smoothstep(.58,.8,wear));
        albedo=mix(albedo,flake*vec3f(.27,.155,.2),decay);
        rough0=mix(rough0,.88,decay);
    }
    if road {
        let track=abs(abs(p.z-ROAD)-1.96);
        albedo*=mix(.78,1.,smoothstep(.07,.46,abs(track-.76)))*(.83+.29*noise(p.xz*.61));
    }
    if striped {
        // A pintura da faixa falha onde o agregado do asfalto aflora, com a foto no rumo
        // da mancha da pista: em linha reta, a trinca dela cortava todas as barras no mesmo lugar.
        let lane=MATERIALS[29].size;
        let k=floor(noise(p.xz*.2)*4.+noise(p.xz*.021)*12.);
        let turn=heading(k);
        let grit=textureSampleGrad(atlas,tiles,turn*(tex/lane)+spot(k),ASPHALT,turn*(du/lane),turn*(dv/lane)).g
            /textureLoad(atlas,vec2i(0),ASPHALT,10).g;
        albedo*=mix(.12,.95,smoothstep(.35,.9,grit));
    }
    var occluded=contact*mix(1.,surface.g,min(1.,m.relief));
    var rain=rain_on(p,side.y);
    // A lataria molha por todos os lados: a tinta só alisa, a ferrugem bebe.
    let exposed=car || material==8.;
    if exposed {rain.soak=max(rain.soak,soaked(p,side));}
    var coat=side;
    if rain.soak>0. {
        // Água nos poros prende a luz. Molhado é mais escuro e mais liso, nunca mais claro.
        let porous=smoothstep(.3,.8,rough0)*(1.-conductor);
        albedo*=mix(1.,.34,rain.soak*porous)*mix(1.,.8,rain.film);
        // O barro em suspensão apaga a textura do fundo.
        albedo=mix(albedo,vec3f(.017,.015,.012),.65*rain.pool);
        rough0=mix(mix(rough0,rough0*.62,rain.soak),.2,.75*rain.film);
        rough0=mix(rough0,.045,rain.pool);
        n=normalize(mix(n,vec3f(0.,1.,0.),max(.7*rain.film,rain.pool)));
        if rain.pool>0. {
            let ring=ripples(p.xz,distance(p,frame.eye.xyz))*rain.pool;
            n=normalize(n+vec3f(ring.x,0.,ring.y));
        }
        occluded=mix(occluded,contact,rain.pool);
        if car && d<9. {
            let upright=abs(tangent.y)>abs(bitangent.y);
            let down=sign(select(bitangent.y,tangent.y,upright));
            let at=select(tex,tex.yx,upright)*vec2f(1.,-down);
            let water=beads(at,smoothstep(.9,.5,side.y))*(1.-smoothstep(4.,9.,d))*rain.soak;
            let lean=water.xy*vec2f(1.,-down);
            let tilt=select(lean.x*tangent+lean.y*bitangent,lean.y*tangent+lean.x*bitangent,upright)*gain;
            n=normalize(n+tilt);
            coat=normalize(side+tilt);
            rough0=mix(rough0,.07,water.z);
        }
    }
    let rough=sqrt(pow(clamp(rough0,.045,.97),2.)+variance);
    albedo=clamp(albedo,vec3f(.003),vec3f(.92));
    let r=reflect(-v,n);
    let nv=clamp(dot(n,v),0.,1.);
    let fresnel=pow5(1.-nv);
    let ambient=indirect_light(home,p,n)+rebounds(p,n,home);
    var env=ambient;
    let gloss=max(1.-smoothstep(.66,.78,rough),step(.3,conductor));
    if gloss>0. {env=mix(env,mirrored(home.home,p,r,rough),gloss);}
    let hidden=clamp(pow(nv+occluded,exp2(-16.*rough-1.))-1.+occluded,0.,1.);
    let f0=mix(vec3f(.04),albedo,conductor);
    var rgb=ambient*albedo*(1.-conductor)*colored_visibility(occluded,albedo);
    // O reflexo da água parada é do passe das poças.
    rgb+=env*reflectance(f0,rough,nv)*hidden*(1.-rain.pool);
    let body=Matter(side,n,albedo,rough,conductor,occluded,select(0.,1.,material==8.),
        select(0.,1.,material==9.),0.,0.);
    // Quem está de costas para o sol não pergunta o que o tapa. Só a pele e o cabelo passam
    // da linha da sombra.
    if !shut && (dot(n,l)>0. || body.flesh+body.hair>0.) {
        let sun=sunlight(p,side,indoors)*touch.r;
        if sun>0. {rgb+=warm*sun*struck(body,v,l);}
    }
    if kind==10 && place(p-side*.5,vec3f(0.)).home==0u {
        // Contra a janela o pano deixa passar um sexto da luz, espalhada.
        let behind=probe_light(0u,p-side*.6,-side)*.6
            +warm*.318*max(-dot(side,l),0.)*sunlight(p-side*.01,-side,true);
        // De viés o fio atravessa mais pano, e a prega aparece contra a luz.
        let straight=max(abs(side.x),abs(side.z));
        rgb+=pow(albedo,vec3f(1.4))*behind*.2*pow(straight,9.);
    }
    if kind==1 || kind==10 {rgb+=albedo*ambient*.18*fresnel*occluded;}
    if car && metal>.2005 && metal<.4095 {
        // O verniz só existe onde a tinta não virou ferrugem.
        rgb+=mirrored(home.home,p,reflect(-v,coat),.07)*(.04+.96*pow5(1.-max(0.,dot(coat,v))))
            *contact*(1.-smoothstep(.4,.8,rough));
    }
    rgb+=local_lights(p,body,v,home,touch.g);
    return vec4f(aerial(rgb,p),1.);
}
@fragment fn paint(f: Point) -> Shown {
    return Shown(vec4f(painted(f,true).rgb,0.),motion(f.world,f.before));
}
// O que se vai construir ou pôr, antes de existir: a mesma matéria e a mesma luz, com o lugar
// à vista através dela. `unseen` deixa a profundidade, e `phantom` pinta só o que ela guardou:
// uma camada por pixel, sem o miolo da peça. O tom entra depois da luz, porque madeira
// esverdeada passaria por madeira pintada e perderia o veio.
@fragment fn unseen() {}
@fragment fn phantom(f: Point) -> Shown {
    let hue=select(vec3f(1.3,.6,.5),vec3f(.8,1.12,.76),frame.mode.z>0.);
    var seen=vec4f(painted(f,false).rgb,1.)*.76;
    if f.metal>1.5005 && f.metal<3.0005 {seen=glazed(f);}
    return Shown(vec4f(seen.rgb*hue,seen.a),motion(f.world,f.before));
}
