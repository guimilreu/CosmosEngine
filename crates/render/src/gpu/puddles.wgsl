// Reflexo na água parada, somado à cena. Compila depois de light.wgsl, de onde
// vêm a mesma máscara de poça que a cor usou, o céu e a sonda da rua.
@group(1) @binding(0) var near_depth: texture_depth_2d;
@group(1) @binding(1) var facings: texture_2d<f32>;
// A imagem já reconstruída do quadro anterior. O alfa conta quantos quadros ela tem.
@group(1) @binding(2) var seen_before: texture_2d<f32>;

// Fatia da profundidade reservada às mãos e à cabine, junto do 1, que é o perto.
const HELD=.075;
// Metros. Além disto a neblina da chuva já apagou o que se refletiria.
const REACH=60.;

@vertex fn puddle_vertex(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
    return vec4f(f32(i&1u)*4.-1.,f32(i>>1u)*4.-1.,0.,1.);
}
// Distância ao longo do olhar de um valor do mapa de profundidade.
fn ahead(z:f32,row:vec4f,look:vec3f)->f32 {
    return (dot(row.xyz,frame.eye.xyz)+row.w)/(z-dot(row.xyz,look));
}
@fragment fn puddle(@builtin(position) pixel: vec4f) -> @location(0) vec4f {
    let here=vec2i(pixel.xy);
    let z=textureLoad(near_depth,here,0);
    if z<=0. || z>1.-HELD {discard;}
    let up=textureLoad(facings,here,0).y*2.-1.;
    if up<.97 {discard;}

    // O ponto do chão sai da própria matriz da câmera, já tremida.
    let rows=transpose(frame.view);
    let look=rows[3].xyz;
    let across=rows[0].xyz-look*dot(rows[0].xyz,look);
    let above=rows[1].xyz-look*dot(rows[1].xyz,look);
    let size=vec2f(textureDimensions(near_depth));
    let ndc=pixel.xy/size*vec2f(2.,-2.)+vec2f(-1.,1.);
    let way=look+across*(ndc.x-dot(rows[0].xyz,look))/dot(across,across)
        +above*(ndc.y-dot(rows[1].xyz,look))/dot(above,above);
    let w=ahead(z,rows[2],look);
    let p=frame.eye.xyz+way*w;
    let rain=rain_on(p,up);
    if rain.pool<=.01 {discard;}

    let v=normalize(-way);
    let far=w*length(way);
    let ring=ripples(p.xz,far);
    let spin=spun(p);
    let blur=.004+.04*frame.climate.y*smoothstep(4.,16.,far);
    let shake=vec2f(cos(spin),sin(spin))*blur*fract(spin*7.31);
    let n=normalize(vec3f(ring.x+shake.x,1.,ring.y+shake.y));
    var r=reflect(-v,n);
    r.y=max(r.y,.004);
    r=normalize(r);

    // Anda em passos iguais na tela. 1/w varia em linha reta nela.
    var tip=REACH;
    let closing=dot(rows[3].xyz,r);
    if closing<0. {tip=min(tip,(w-.1)/-closing);}
    let a=frame.view*vec4f(p,1.);
    let b=frame.view*vec4f(p+r*tip,1.);
    let start=vec3f((a.xy/a.w*vec2f(.5,-.5)+.5)*size,1./a.w);
    let end=vec3f((b.xy/b.w*vec2f(.5,-.5)+.5)*size,1./b.w);
    // Corta o raio na beira da tela, para não gastar passo fora dela.
    let run=end-start;
    let bound=select(-start.xy,size-start.xy,run.xy>vec2f(0.))
        /select(run.xy,vec2f(1e-3),abs(run.xy)<vec2f(1e-3));
    let run_cut=run*clamp(min(bound.x,bound.y),0.,1.);
    let far_corner=vec2i(size)-1;
    let first=fract(spin*3.17);
    // Fração do raio logo antes e logo depois de entrar no que ele atinge.
    var near=0.;
    var past=-1.;
    var prior=1./start.z;
    for(var i=0;i<PUDDLE_STEPS;i++) {
        // Os primeiros passos são curtos: a roda e o poste nascem junto da água.
        let t=(f32(i)+first)/f32(PUDDLE_STEPS);
        let along=t*mix(t,1.,.45);
        let q=start+run_cut*along;
        let ray=1./q.z;
        if past<0. {
            let solid=textureLoad(near_depth,clamp(vec2i(q.xy),vec2i(0),far_corner),0);
            if solid>0. && solid<1.-HELD {
                let wall=ahead(solid,rows[2],look);
                if ray>wall && ray-wall<.25+.03*wall+abs(ray-prior) {past=along;}
            }
            if past<0. {near=along;}
        }
        prior=ray;
    }
    if past>=0. {
        for(var i=0;i<4;i++) {
            let middle=.5*(near+past);
            let q=start+run_cut*middle;
            let solid=textureLoad(near_depth,clamp(vec2i(q.xy),vec2i(0),far_corner),0);
            if solid>0. && 1./q.z>ahead(solid,rows[2],look) {past=middle;} else {near=middle;}
        }
    }
    var mirror=mirrored(0u,p,r,.05);
    if past>=0. {
        let q=start+run_cut*past;
        // Onde o ponto atingido estava na imagem do quadro anterior.
        let spot=ndc_at(q.xy,size);
        let toward=look+across*(spot.x-dot(rows[0].xyz,look))/dot(across,across)
            +above*(spot.y-dot(rows[1].xyz,look))/dot(above,above);
        let solid=textureLoad(near_depth,clamp(vec2i(q.xy),vec2i(0),far_corner),0);
        let struck=frame.eye.xyz+toward*ahead(solid,rows[2],look);
        let was=frame.before*vec4f(struck,1.);
        let uv=was.xy/was.w*vec2f(.5,-.5)+.5;
        let edge=smoothstep(vec2f(0.),vec2f(.06),uv)*smoothstep(vec2f(0.),vec2f(.06),1.-uv);
        let old=textureSampleLevel(seen_before,smooth_clamp,uv,0.);
        mirror=mix(mirror,old.rgb,edge.x*edge.y*step(.05,old.a)*step(0.,was.w));
    }
    let nv=clamp(dot(n,v),0.,1.);
    let film=(.02+.98*pow5(1.-nv))*rain.pool;
    // Só o que a neblina deixa passar até o olho.
    let clear=clear_air(far);
    // O anel não tem vetor de movimento: o alfa encurta a memória dele.
    return vec4f(mirror*film*clear,.5*rain.pool*smoothstep(.04,.3,length(ring)));
}
fn ndc_at(at:vec2f,size:vec2f)->vec2f {
    return at/size*vec2f(2.,-2.)+vec2f(-1.,1.);
}
