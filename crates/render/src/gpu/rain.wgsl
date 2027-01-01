// Gotas sobre a imagem já revelada, na resolução da tela. Compila depois de
// light.wgsl. Antes da reconstrução elas teriam de ser grossas para sobreviver a ela.
@group(1) @binding(0) var behind: texture_depth_2d;
@group(1) @binding(1) var adapted: texture_2d<f32>;

const LAYERS=6u;

struct Drop {
    @builtin(position) clip: vec4f,
    // Ao longo e através do risco, de 0 a 1 e de -1 a 1.
    @location(0) at: vec2f,
    @location(1) alpha: f32,
    @location(2) @interpolate(flat) light: vec3f,
}

// Camadas de 64 × 64 colunas. A célula é fixa no mundo mesmo ao virar a câmera.
@vertex fn drop(@builtin(vertex_index) vertex_id: u32, @builtin(instance_index) id: u32) -> Drop {
    let nothing = Drop(vec4f(0.,0.,2.,1.),vec2f(0.),0.,vec3f(0.));
    let cell = floor(frame.eye.xz / .4) - 32. + vec2f(f32(id%64u), f32(id/64u%64u));
    let seed = cell + f32(id/4096u)*73.;
    let size = hash(seed+2.73);
    let strength = smoothstep(hash(seed+9.5)*.93, hash(seed+9.5)*.93+.07, frame.climate.y);
    let height = fract(hash(seed+4.9) - frame.eye.w*(.69+.31*size))*9. - .18;
    let xz = (cell + vec2f(hash(seed),hash(seed+1.3))) * .4 - height * vec2f(.08,.017);
    let head = vec3f(xz.x,height,xz.y);
    let eye = head-frame.eye.xyz;
    let d = length(eye);
    let fade = smoothstep(.5,1.4,d)*(1.-smoothstep(8.,12.5,d));
    if fade*strength <= 0. || height < obstacle(xz)+.012 {return nothing;}
    let corner = array<vec2f,6>(vec2f(-1.,0.),vec2f(1.,0.),vec2f(1.,1.),
                                 vec2f(-1.,0.),vec2f(1.,1.),vec2f(-1.,1.))[vertex_id];
    let axis = vec3f(-.08,1.,-.017);
    // Gota de um a três milímetros. Mais fina que um pixel, ela perde força em vez
    // de sumir.
    let real = .0005+.0009*size;
    let pixel = d*frame.sampling.x/frame.sampling.w*2.5875;
    let width = max(real,pixel);
    let p = head + axis*corner.y*(.2+.16*size) + normalize(cross(axis,eye))*corner.x*width;
    // Cada ponto do risco só a vê passar numa parte da exposição.
    let alpha = strength*fade*(.1+.13*size)*sqrt(real/width);
    // A gota é uma lente: mostra o céu quase inteiro, e acende contra um foco.
    let mean=textureLoad(dome,vec2i(0),1,11).rgb;
    var light=mean*mean*mix(vec3f(.02,.03,.045),vec3f(1.9,2.05,2.15),frame.climate.x);
    let count=i32(frame.lights.x);
    for(var i=0;i<6;i++) {
        if i>=count {continue;}
        let against=max(dot(eye/d,normalize(beams[i].at.xyz-head)),0.);
        light+=beam_at(i,head)*(.1+2.4*pow(against,6.));
    }
    return Drop(frame.view*vec4f(p,1.),vec2f(corner.y,corner.x),alpha,light);
}
@fragment fn streak(f:Drop) -> @location(0) vec4f {
    let inner=vec2f(textureDimensions(behind));
    let at=f.clip.xy*frame.sampling.x;
    // Perto é 1: some atrás do que está na frente.
    if f.clip.z<textureLoad(behind,vec2i(min(at,inner-1.)),0) {discard;}
    // Risco fraco sobre a imagem pronta: a curva inteira do filme não se nota nele.
    let seen=1.-exp(-1.9*f.light*exp2(textureLoad(adapted,vec2i(0),0).r));
    let body=smoothstep(0.,.25,f.at.x)*smoothstep(1.,.45,f.at.x)*(1.-f.at.y*f.at.y);
    return vec4f(seen,f.alpha*body);
}
