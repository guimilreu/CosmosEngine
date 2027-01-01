// Sombra curta na resolução da cena, que os mapas não alcançam: o pé no chão, o copo
// na mesa, a quina da pia. Compila depois de light.wgsl e de puddles.wgsl, de onde
// vêm a profundidade, as normais e `ahead`. Sai o sol em R, o foco mais próximo em G
// e, em B, a fresta miúda, que só a luz indireta usa.

// De uma direção da fresta à seguinte.
const APART=6.283185/f32(max(CREASES,1));
const NEXT=mat2x2f(cos(APART),sin(APART),-sin(APART),cos(APART));
// Mundo, e não céu nem mão. Perto é 1 e longe é 0.
fn solid(z:f32)->bool {
    return z>0. && z<1.-HELD;
}
// Anda do ponto para a luz e diz se algo logo ali a tapa.
fn blocked(p:vec3f,l:vec3f,far:f32,shake:f32,row:vec4f,look:vec3f,size:vec2f)->f32 {
    let reach=min(.05+.022*far,.32);
    let thick=.02+.012*far;
    var hidden=0.;
    // A reta continua reta no recorte: a matriz entra uma vez só.
    let start=frame.view*vec4f(p,1.);
    let way=frame.view*vec4f(l*reach,0.);
    for(var i=0;i<CONTACT_STEPS;i++) {
        let t=(f32(i)+shake)/f32(CONTACT_STEPS);
        let c=start+way*t;
        if hidden>0. || c.w<=0. {continue;}
        let at=(c.xy/c.w*vec2f(.5,-.5)+.5)*size;
        if any(at<vec2f(0.)) || any(at>=size) {continue;}
        let z=textureLoad(near_depth,vec2i(at),0);
        if !solid(z) {continue;}
        let gap=c.w-ahead(z,row,look);
        if gap>.003+.0007*far && gap<thick {hidden=1.-smoothstep(.7,1.,t);}
    }
    return hidden;
}
@fragment fn contact(@builtin(position) pixel: vec4f) -> @location(0) vec4f {
    let here=vec2i(pixel.xy);
    let z=textureLoad(near_depth,here,0);
    if !solid(z) {return vec4f(1.);}
    let rows=transpose(frame.view);
    let look=rows[3].xyz;
    let across=rows[0].xyz-look*dot(rows[0].xyz,look);
    let above=rows[1].xyz-look*dot(rows[1].xyz,look);
    let size=vec2f(textureDimensions(near_depth));
    let ndc=ndc_at(pixel.xy,size);
    let way=look+across*(ndc.x-dot(rows[0].xyz,look))/dot(across,across)
        +above*(ndc.y-dot(rows[1].xyz,look))/dot(above,above);
    let far=ahead(z,rows[2],look);
    if far>26. {return vec4f(1.);}
    var n=normalize(textureLoad(facings,here,0).xyz*2.-1.);
    // Como em occlusion.wgsl.
    if dot(n,way)>0. {n=-n;}
    let world=frame.eye.xyz+way*far;
    // Meio pixel para fora da face, que de raspão se taparia sozinha.
    let p=world+n*(.0012+.0011*far);
    let turn=spun(world);
    let shake=fract(turn*2.7);
    let fade=1.-smoothstep(18.,26.,far);
    var shade=vec3f(1.);
    // De raspão a face curva se tapa sozinha e risca, e ali quase não chega luz.
    let sunny=smoothstep(0.,.25,dot(n,frame.sun.xyz));
    if sunny>0. && dot(frame.direct.rgb,vec3f(1.))>.002 {
        shade.r-=fade*sunny*blocked(p,frame.sun.xyz,far,shake,rows[2],look,size);
    }
    if frame.lights.x>0. {
        let to=normalize(beams[0].at.xyz-world);
        let lit=smoothstep(0.,.25,dot(n,to));
        if lit>0. {shade.g-=fade*lit*blocked(p,to,far,shake,rows[2],look,size);}
    }
    // Dez centímetros em volta: mais que isto a oclusão de meia resolução já vê.
    let radius=min(.1*size.x*.5/(far*length(across)/dot(across,across)),30.);
    if radius>1.2 {
        var crease=0.;
        var side=vec2f(cos(turn),sin(turn));
        for(var i=0;i<CREASES;i++) {
            let at=pixel.xy+side*max(1.,radius*mix(.35,1.,fract(shake+f32(i)*.618)));
            side=NEXT*side;
            if any(at<vec2f(0.)) || any(at>=size) {continue;}
            let there=textureLoad(near_depth,vec2i(at),0);
            if !solid(there) {continue;}
            let q=ndc_at(floor(at)+.5,size);
            let ray=look+across*(q.x-dot(rows[0].xyz,look))/dot(across,across)
                +above*(q.y-dot(rows[1].xyz,look))/dot(above,above);
            let to=frame.eye.xyz+ray*ahead(there,rows[2],look)-world;
            let d=length(to);
            crease+=max(dot(n,to)/max(d,1e-4)-.12,0.)*(1.-smoothstep(.05,.14,d));
        }
        shade.b=1.-min(2.*crease/f32(max(CREASES,1)),.8)*(1.-smoothstep(7.,11.,far));
    }
    return vec4f(shade,1.);
}
