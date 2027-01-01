// Fecha o quadro HDR: mede, adapta a exposição e revela para a tela.
@group(0) @binding(0) var scene:texture_2d<f32>;
@group(0) @binding(1) var linear:sampler;
// Cena em 128 × 72: luminância média em log e cor média sem intensidade.
@group(0) @binding(2) var meter:texture_2d<f32>;
// Exposição em pontos (EV), aplicada e perseguida, e a cor dominante da luz em
// log de vermelho e azul sobre verde.
@group(0) @binding(3) var adapted:texture_2d<f32>;
// Segundos desde o quadro anterior, negativo para adaptar de uma vez, o quanto é
// dia, o quanto chove e, com a lanterna acesa, o quanto o lugar é escuro.
struct Dial {
    clock:vec4f,
    // `Look`: brilho, contraste, saturação e nitidez; vinheta, grão, rastro e visão.
    tone:vec4f,
    film:vec4f,
}
@group(0) @binding(4) var<uniform> dial:Dial;
// Posição de agora menos a anterior, em fração da tela.
@group(0) @binding(5) var motion:texture_2d<f32>;

@vertex fn triangle(@builtin(vertex_index) i:u32) -> @builtin(position) vec4f {
    return vec4f(f32(i&1u)*4.-1.,f32(i>>1u)*4.-1.,0.,1.);
}
struct Spread {
    @builtin(position) clip:vec4f,
    // Fração da tela.
    @location(0) uv:vec2f,
}
@vertex fn spread(@builtin(vertex_index) i:u32)->Spread {
    let at=vec2f(f32(i&1u),f32(i>>1u))*4.-1.;
    return Spread(vec4f(at,0.,1.),at*vec2f(.5,-.5)+.5);
}
fn luma(rgb:vec3f)->f32 {
    return dot(rgb,vec3f(.2126,.7152,.0722));
}
@fragment fn measure(@builtin(position) pixel:vec4f)->@location(0) vec4f {
    var sum=0.;
    var tint=vec3f(0.);
    for(var i=0;i<4;i++) {
        let o=(vec2f(f32(i&1),f32(i>>1))+.5)*.5;
        let uv=(floor(pixel.xy)+o)/vec2f(128.,72.);
        let c=textureSampleLevel(scene,linear,uv,0.).rgb;
        sum+=log2(max(luma(c),1e-5));
        tint+=c/max(luma(c),1e-5);
    }
    return vec4f(sum,tint)/4.;
}

const LOW=-14.;
const HIGH=6.;
const BINS=80;
@fragment fn adapt()->@location(0) vec4f {
    var bins:array<f32,80>;
    var total=0.;
    var tint=vec3f(0.);
    for(var y=0;y<18;y++) {
        for(var x=0;x<32;x++) {
            let seen=textureSampleLevel(meter,linear,(vec2f(f32(x),f32(y))+.5)/vec2f(32.,18.),0.);
            let value=seen.r;
            // O centro pesa mais, como no fotômetro de uma câmera.
            let at=(vec2f(f32(x),f32(y))+.5)/vec2f(32.,18.)-.5;
            let weight=exp(-5.*dot(at,at));
            let bin=clamp(i32((value-LOW)/(HIGH-LOW)*f32(BINS)),0,BINS-1);
            bins[bin]+=weight;
            total+=weight;
            tint+=weight*seen.gba;
        }
    }
    // Entre os percentis 35 e 85. Um vão escuro ou uma lâmpada no canto não mexe
    // na exposição.
    var seen=0.;
    var sum=0.;
    var kept=0.;
    // A parte clara, sem o ponto de brilho que não chega a mancha.
    var bright=0.;
    var crowd=0.;
    for(var i=0;i<BINS;i++) {
        let start=max(seen,total*.35);
        let top=max(seen,total*.96);
        seen+=bins[i];
        let part=max(0.,min(seen,total*.85)-start);
        sum+=part*(LOW+(f32(i)+.5)*(HIGH-LOW)/f32(BINS));
        kept+=part;
        let much=max(0.,min(seen,total*.995)-top);
        bright+=much*(LOW+(f32(i)+.5)*(HIGH-LOW)/f32(BINS));
        crowd+=much;
    }
    let scene_ev=sum/max(kept,1e-4);
    // O olho compensa quase tudo de dia, dentro de casa também. A partir do
    // joelho ele só acompanha em parte: a noite continua noite, e um cômodo sem
    // lâmpada continua mais escuro que a rua ao luar, mas se lê.
    let day=smoothstep(.05,.85,dial.clock.y);
    // Medir só o que se vê deixa a rua ao sol clara demais, porque asfalto e copa são
    // escuros. Com céu aberto entra a luz que chega, como num fotômetro de mão: desce
    // muito ao sol e pouco na varanda e dentro de casa.
    let open=day*(1.-smoothstep(0.,.35,dial.clock.z));
    let sunny=open*(.3+1.15*smoothstep(-3.4,-1.2,scene_ev));
    let whole=mix(-2.05,-1.65,day)-mix(.9,.82,day)*scene_ev-.7*dial.clock.z-sunny;
    // A rua ao luar é a parte clara da noite: sai como a noite que ela é, sem mudar o
    // cômodo escuro nem a chuva.
    let moonlit=(1.-day)*(1.-smoothstep(0.,.35,dial.clock.z))*smoothstep(-9.,-7.8,scene_ev);
    let knee=mix(2.2,4.6,day);
    let open_eye=clamp(min(whole,knee)+mix(.5,.8,day)*max(whole-knee,0.)-.3*moonlit,mix(-2.4,-3.2,day),mix(4.5,7.5,day));
    // No escuro, a mancha da lanterna numa parede perto fecha o olho, e o resto some em
    // volta dela.
    let wanted=open_eye-.9*dial.clock.w*max(0.,bright/max(crowd,1e-4)+open_eye+.7);
    let hue=clamp(log2(max(tint.rb,vec2f(1e-3))/max(tint.g,1e-3)),vec2f(-1.),vec2f(1.));
    let before=textureLoad(adapted,vec2i(0),0);
    if dial.clock.x<0. {return vec4f(wanted,wanted,hue);}
    // Zona morta: balanço da câmera e folhas ao vento não movem o alvo.
    let goal=select(before.y,wanted,abs(wanted-before.y)>.22);
    let speed=select(.9,2.2,goal<before.x);
    return vec4f(mix(before.x,goal,1.-exp(-dial.clock.x*speed)),goal,
        mix(before.zw,hue,1.-exp(-dial.clock.x*.5)));
}

// Tons por canal comprimidos em escala log. Aproximação de AgX por Benjamin
// Wrensch, que tira a saturação das altas-luzes como filme.
const INSET=mat3x3f(.842479062253094,.0423282422610123,.0423756549057051,
    .0784335999999992,.878468636469772,.0784336,
    .0792237451477643,.0791661274605434,.879142973793104);
const OUTSET=mat3x3f(1.19687900512017,-.0528968517574562,-.0529716355144438,
    -.0980208811401368,1.15190312990417,-.0980434501171241,
    -.0990297440797205,-.0989611768448433,1.15107367264116);
// Os três canais e um cinza, já na base da curva.
fn curve(rgb:vec4f,soft:f32)->vec4f {
    let x=(clamp(log2(max(rgb,vec4f(1e-10))),vec4f(-12.47393),vec4f(4.026069))+12.47393)/16.5;
    let x2=x*x;
    let x4=x2*x2;
    var c=15.5*x4*x2-40.14*x4*x+31.96*x4-6.868*x2*x+.4298*x2+.1191*x-.00232;
    // Contraste de cópia fotográfica. O cartão cinza de 18% bem exposto sai em 129 e o
    // branco de 90%, em 229. Daí para cima o ombro leva quatro pontos até o branco puro.
    c=clamp(c,vec4f(0.),vec4f(1.));
    let stops=log2(max(c,vec4f(1e-9)));
    let toe=exp2(1.35*stops);
    let print=toe/(toe+1.475*pow(1.-c,vec4f(1.95)));
    if soft<=0. {return print;}
    // A sombra ao lado do sol fica três pontos abaixo dele, e o contraste da cópia a
    // apagava. Abaixo do cinza a curva passa a descer como a de uma câmera: .5366 vezes
    // c/.4967 elevado a 1,1.
    let shade=1.158636*exp2(1.1*stops);
    return mix(print,mix(shade,print,smoothstep(vec4f(.3),vec4f(.55),c)),soft);
}
// O contraste por canal também satura: a pele na sombra saía cor de tijolo. No escuro
// vale mais o tom original; no claro, o canal, que leva ao branco.
fn film(rgb:vec3f,soft:f32)->vec3f {
    let light=max(luma(rgb),1e-5);
    // As linhas das duas matrizes somam um, e o cinza passa por elas como entrou.
    let c=curve(vec4f(INSET*rgb,light),soft);
    let tone=pow(max(OUTSET*c.rgb,vec3f(0.)),vec3f(2.2));
    let plain=rgb/light*pow(c.w,2.2);
    return mix(plain,tone,mix(.3,1.,min(luma(tone),1.)));
}
// Peso reversível. Uma borda contra o céu se mistura como na tela, sem que o
// lado claro vença a média.
fn tamed(rgb:vec3f,exposure:f32)->vec3f {
    let c=rgb*exposure;
    return c/(1.+luma(c));
}
// Devolve o contraste fino que a média de quadros amolece. O ganho cai onde a
// vizinhança já é contrastada, para a borda não ganhar halo (RCAS, da AMD).
fn crisp(at:vec2i,seen:vec3f,exposure:f32)->vec3f {
    let far=vec2i(textureDimensions(scene))-1;
    let mid=tamed(seen,exposure);
    let n=tamed(textureLoad(scene,max(at-vec2i(0,1),vec2i(0)),0).rgb,exposure);
    let s=tamed(textureLoad(scene,min(at+vec2i(0,1),far),0).rgb,exposure);
    let w=tamed(textureLoad(scene,max(at-vec2i(1,0),vec2i(0)),0).rgb,exposure);
    let e=tamed(textureLoad(scene,min(at+vec2i(1,0),far),0).rgb,exposure);
    // O próprio pixel entra na conta. Sem ele um ponto isolado na borda da folha
    // saía preto ou estourado.
    let low=min(mid,min(min(n,s),min(w,e)));
    let high=max(mid,max(max(n,s),max(w,e)));
    let lobes=max(-low/max(4.*high,vec3f(1e-4)),(1.-high)/min(4.*low-4.,vec3f(-1e-4)));
    let lobe=clamp(max(lobes.r,max(lobes.g,lobes.b)),-.1875,0.)*dial.tone.w;
    return max((lobe*(n+s+w+e)+mid)/(4.*lobe+1.),vec3f(0.));
}
// O que é igual na tela inteira.
struct Eye {
    @builtin(position) clip:vec4f,
    // Quanto a exposição multiplica, quanto é noite e quanto a sombra ao sol abre.
    @location(0) @interpolate(flat) gain:vec3f,
    @location(1) @interpolate(flat) white:vec3f,
}
@vertex fn look(@builtin(vertex_index) i:u32)->Eye {
    let eye=textureLoad(adapted,vec2i(0),0);
    // O olho desconta parte da cor dominante. O branco continua branco no fim da
    // tarde, sem apagar a hora do dia.
    let white=exp2(-.36*vec3f(eye.z,0.,eye.w));
    let night=1.-smoothstep(.05,.4,dial.clock.y);
    // Só o olho fechado pelo sol forte vê a cena com essa distância entre sol e sombra.
    let soft_shade=(1.-night)*(1.-smoothstep(-2.2,-1.2,eye.r));
    return Eye(vec4f(f32(i&1u)*4.-1.,f32(i>>1u)*4.-1.,0.,1.),
        vec3f(exp2(eye.r),night,soft_shade),white/luma(white));
}
// O caminho do pixel neste quadro, em oito leituras. A mão anda com a câmera e não borra.
fn trail(uv:vec2f,step:vec2f,noise:f32,exposure:f32)->vec3f {
    var sum=vec3f(0.);
    for(var i=0;i<8;i++) {
        let along=(f32(i)+noise)/8.-.5;
        sum+=tamed(textureSampleLevel(scene,linear,uv+step*along,0.).rgb,exposure);
    }
    return sum/8.;
}
// O que o olho não separa passa para as cores que ele vê. A simulação é a de Machado e
// outros (2009).
fn shifted(rgb:vec3f,kind:f32)->vec3f {
    var seen=vec3f(dot(rgb,vec3f(1.255528,-.076749,-.178779)),
        dot(rgb,vec3f(-.078411,.930809,.147602)),dot(rgb,vec3f(.004733,.691367,.3039)));
    if kind<1.5 {
        seen=vec3f(dot(rgb,vec3f(.152286,1.052583,-.204868)),
            dot(rgb,vec3f(.114503,.786281,.099216)),dot(rgb,vec3f(-.003882,-.048116,1.051998)));
    } else if kind<2.5 {
        seen=vec3f(dot(rgb,vec3f(.367322,.860646,-.227968)),
            dot(rgb,vec3f(.280085,.672501,.047413)),dot(rgb,vec3f(-.01182,.04294,.968881)));
    }
    let lost=rgb-seen;
    let given=select(vec3f(lost.r+.7*lost.b,lost.g+.7*lost.b,0.),
        vec3f(0.,.7*lost.r+lost.g,.7*lost.r+lost.b),kind<2.5);
    return clamp(rgb+given,vec3f(0.),vec3f(1.));
}
// Acerto de quem joga, sobre a imagem já revelada.
fn tuned(rgb:vec3f)->vec3f {
    var out=rgb;
    if any(dial.tone.xyz!=vec3f(1.)) {
        let tone=pow(max(out,vec3f(0.)),vec3f(1./2.2));
        let print=clamp((tone-.5)*dial.tone.y+.5,vec3f(0.),vec3f(1.));
        out=pow(print,vec3f(2.2/dial.tone.x));
        out=max(mix(vec3f(luma(out)),out,dial.tone.z),vec3f(0.));
    }
    if dial.film.w>.5 {out=shifted(out,dial.film.w);}
    return out;
}
@fragment fn finish(eye:Eye)->@location(0) vec4f {
    let pixel=eye.clip.xy;
    let exposure=eye.gain.x;
    let night=eye.gain.y;
    let uv=pixel/vec2f(textureDimensions(scene));
    let seen=textureLoad(scene,vec2i(pixel),0).rgb;
    let seed=fract(sin(dot(pixel,vec2f(12.9898,78.233)))*43758.547);
    var soft=crisp(vec2i(pixel),seen,exposure);
    if dial.film.z>0. {
        let path=textureLoad(motion,vec2i(uv*vec2f(textureDimensions(motion))),0).rg*dial.film.z;
        // Uma virada brusca não pode varrer a tela inteira.
        let step=path*min(1.,.04/max(length(path),1e-6));
        if length(step*vec2f(textureDimensions(scene)))>1. {soft=trail(uv,step,seed,exposure);}
    }
    soft=min(soft,vec3f(.9995));
    let at=uv-.5;
    var rgb=soft/max(1.-luma(soft),1e-3)*(1.-.13*dial.film.x*dot(at,at))*eye.white;
    // De dia nada disto muda a cor.
    if night>0. {
        // De noite o escuro puxa ao azul. A cor de cada coisa fica: sem ela, como o olho de
        // verdade a vê, a cena parecia em preto e branco.
        let dim=night*(1.-smoothstep(.004,.05,luma(rgb)/exposure));
        rgb=mix(rgb,luma(rgb)*vec3f(.82,1.,1.32),.16*dim);
        // A lâmpada perto do rosto passa muito do que a noite expõe. O claro comprime em
        // vez de estourar, e o que está abaixo dele não muda.
        let light=max(luma(rgb),1e-5);
        let squeeze=mix(1.,pow(max(light/.35,1.),-.6),night);
        // O claro também perde parte da cor, como no filme e no olho ofuscado.
        rgb=mix(vec3f(light),rgb,1.-.1*night*smoothstep(.08,.35,light))*squeeze;
    }
    // Um nível de ruído triangular desfaz as faixas do céu noturno.
    let grain=(seed-.5)*.012*dial.film.y;
    return vec4f(tuned(film(rgb,eye.gain.z)*(1.+grain))+(seed-.5)*.0006,1.);
}
// Leva a imagem revelada a uma janela maior que ela: Catmull-Rom em cinco leituras.
@fragment fn stretch(f:Spread)->@location(0) vec4f {
    let size=vec2f(textureDimensions(scene));
    let at=f.uv*size;
    let center=floor(at-.5)+.5;
    let t=at-center;
    let w0=t*(-.5+t*(1.-.5*t));
    let w1=1.+t*t*(1.5*t-2.5);
    let w2=t*(.5+t*(2.-1.5*t));
    let w3=t*t*(.5*t-.5);
    let w12=w1+w2;
    let near=(center-1.)/size;
    let far=(center+2.)/size;
    let mid=(center+w2/w12)/size;
    let weights=vec4f(w12.x*w0.y,w0.x*w12.y,w3.x*w12.y,w12.x*w3.y);
    let middle=w12.x*w12.y;
    let sum=textureSampleLevel(scene,linear,mid,0.).rgb*middle
        +textureSampleLevel(scene,linear,vec2f(mid.x,near.y),0.).rgb*weights.x
        +textureSampleLevel(scene,linear,vec2f(near.x,mid.y),0.).rgb*weights.y
        +textureSampleLevel(scene,linear,vec2f(far.x,mid.y),0.).rgb*weights.z
        +textureSampleLevel(scene,linear,vec2f(mid.x,far.y),0.).rgb*weights.w;
    return vec4f(max(sum/(middle+dot(weights,vec4f(1.))),vec3f(0.)),1.);
}
