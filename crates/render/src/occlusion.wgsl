// Oclusão ambiente por horizontes (GTAO) em meia resolução, sobre a profundidade
// inteira. Sai antes da cor, que a aplica só na luz indireta: o sol nunca escurece
// no contato.
struct Lens {
    // Fatia de profundidade das mãos, plano próximo, 1 − próximo/distante e
    // altura do quadro a um metro.
    planes:vec4f,
    right:vec4f,
    up:vec4f,
    back:vec4f,
}
@group(0) @binding(0) var<uniform> lens:Lens;
@group(0) @binding(1) var depth:texture_depth_2d;
@group(0) @binding(2) var facing:texture_2d<f32>;
@group(0) @binding(3) var rough_shade:texture_2d<f32>;

const PI=3.14159265;
// Metros. Acima disso quem escurece é a sonda do cômodo.
const RADIUS=.62;

@vertex fn triangle(@builtin(vertex_index) i:u32) -> @builtin(position) vec4f {
    return vec4f(f32(i&1u)*4.-1.,f32(i>>1u)*4.-1.,0.,1.);
}
// Um pixel daqui é o canto de quatro da cena.
fn corner(p:vec2f)->vec2i {
    return clamp(vec2i(p)*2,vec2i(0),vec2i(textureDimensions(depth))-1);
}
// Distância e, em Y, se o ponto pertence às mãos. A profundidade é 1 no plano
// próximo e 0 no distante.
fn distance_at(p:vec2f)->vec2f {
    let z=textureLoad(depth,corner(p),0);
    let held=z>1.-lens.planes.x;
    let whole=select(z,1.-(1.-z)/lens.planes.x,held);
    return vec2f(lens.planes.y/mix(1.,whole,lens.planes.z),select(0.,1.,held));
}
fn position(pixel:vec2f,z:f32)->vec3f {
    let size=vec2f(textureDimensions(depth));
    let at=(vec2f(corner(pixel))+.5-size*.5)/size.y*lens.planes.w;
    return vec3f(at.x,-at.y,-1.)*z;
}
fn arc(h:f32,n:f32)->f32 {
    return .25*(-cos(2.*h-n)+cos(n)+2.*h*sin(n));
}
@fragment fn horizons(@builtin(position) pixel:vec4f)->@location(0) vec2f {
    let here=distance_at(pixel.xy);
    if here.x>60. {return vec2f(1.,here.x);}
    let world=normalize(textureLoad(facing,corner(pixel.xy),0).xyz*2.-1.);
    var n=vec3f(dot(world,lens.right.xyz),dot(world,lens.up.xyz),dot(world,lens.back.xyz));
    // A folha guarda a normal da copa ou do gramado, que pelo verso chega de costas para
    // o olho e a daria por enterrada.
    if dot(n,position(pixel.xy,here.x))>0. {n=-n;}
    // Sai um pouco da face para o próprio plano não virar horizonte.
    let p=position(pixel.xy,here.x)+n*here.x*.0025;
    let v=normalize(-p);
    let size=ceil(vec2f(textureDimensions(depth))*.5);
    let reach=min(RADIUS*size.y/(lens.planes.w*here.x),size.y*.16);
    if reach<1.5 {return vec2f(1.,here.x);}
    // Quatro por quatro ângulos entrelaçados. O filtro seguinte tem o mesmo passo.
    let cell=vec2u(pixel.xy)%4u;
    let turn=f32((cell.x*5u+cell.y*7u+(cell.x&cell.y)*3u)%16u)/16.;
    let jitter=f32((cell.x*3u+cell.y*11u+5u)%16u)/16.;
    var sum=0.;
    for(var i=0;i<SLICES;i++) {
        let phi=(f32(i)+turn)*PI/f32(SLICES);
        let dir=vec2f(cos(phi),sin(phi));
        let flat_dir=vec3f(dir.x,-dir.y,0.);
        let axis=normalize(cross(flat_dir,v));
        let ortho=flat_dir-dot(flat_dir,v)*v;
        let projected=n-axis*dot(n,axis);
        let weight=max(length(projected),1e-4);
        let cosine=clamp(dot(projected,v)/weight,-1.,1.);
        let tilt=sign(dot(ortho,projected))*acos(cosine);
        let low=vec2f(cos(tilt+PI*.5),cos(tilt-PI*.5));
        var top=low;
        for(var j=0;j<SLICE_STEPS;j++) {
            let t=(f32(j)+jitter)/f32(SLICE_STEPS);
            let offset=dir*max(t*t*reach,f32(j)+1.);
            for(var k=0;k<2;k++) {
                let q=floor(pixel.xy+select(offset,-offset,k==1))+.5;
                let there=distance_at(q);
                // Mão e mundo usam escalas diferentes de profundidade.
                if there.y!=here.y || any(q<vec2f(0.)) || any(q>=size) {continue;}
                let ray=position(q,there.x)-p;
                let far=length(ray);
                let fade=clamp((RADIUS-far)/(RADIUS*.6),0.,1.);
                let c=mix(low[k],dot(ray,v)/max(far,1e-4),fade);
                top[k]=max(top[k],c);
            }
        }
        let h0=tilt+max(-acos(clamp(top.y,-1.,1.))-tilt,-PI*.5);
        let h1=tilt+min(acos(clamp(top.x,-1.,1.))-tilt,PI*.5);
        sum+=weight*(arc(h0,tilt)+arc(h1,tilt));
    }
    let seen=clamp(sum/f32(SLICES),0.,1.);
    return vec2f(mix(seen,1.,smoothstep(35.,60.,here.x)),here.x);
}
@fragment fn soften(@builtin(position) pixel:vec4f)->@location(0) vec2f {
    let at=vec2i(pixel.xy);
    let limit=vec2i(textureDimensions(rough_shade))-1;
    let here=textureLoad(rough_shade,at,0).rg;
    // A inclinação local evita que um piso visto de raspão perca o filtro.
    let gx=min(abs(textureLoad(rough_shade,min(at+vec2i(1,0),limit),0).g-here.g),
        abs(textureLoad(rough_shade,max(at-vec2i(1,0),vec2i(0)),0).g-here.g));
    let gy=min(abs(textureLoad(rough_shade,min(at+vec2i(0,1),limit),0).g-here.g),
        abs(textureLoad(rough_shade,max(at-vec2i(0,1),vec2i(0)),0).g-here.g));
    let slack=2.*(gx+gy)+here.g*.012;
    var sum=0.;
    var total=0.;
    for(var y=-2;y<=2;y++) {
        for(var x=-2;x<=2;x++) {
            let s=textureLoad(rough_shade,clamp(at+vec2i(x,y),vec2i(0),limit),0).rg;
            // Extremos valem meio: a janela soma quatro por quatro exatos. Dentro da
            // folga o peso é cheio, senão uma face curva desequilibra a soma e o padrão
            // dos ângulos aparece como trama.
            let w=select(1.,.5,abs(x)==2)*select(1.,.5,abs(y)==2)*clamp(2.-2.*abs(s.g-here.g)/slack,0.,1.);
            sum+=s.r*w;
            total+=w;
        }
    }
    return vec2f(sum/max(total,1e-4),here.g);
}
