// Antialiasing temporal com reconstrução: junta quadros de resolução interna,
// cada um com outro tremor de subpixel, numa imagem na resolução da tela.
struct Past {
    // Da tela de agora, com tremor, para o recorte do quadro anterior, sem tremor.
    before:mat4x4f,
    // Tremor de agora e do quadro anterior, em pixels internos com Y para baixo.
    jitter:vec4f,
    // Fatia de profundidade das mãos, plano próximo e 1 − próximo/distante. Zero em
    // W joga o histórico fora.
    planes:vec4f,
}
@group(0) @binding(0) var<uniform> past:Past;
// O alfa é a cobertura de vidro e chuva, que não têm movimento próprio.
@group(0) @binding(1) var scene:texture_2d<f32>;
@group(0) @binding(2) var depth:texture_depth_2d;
// Posição de agora menos a anterior, em fração da tela.
@group(0) @binding(3) var motion:texture_2d<f32>;
@group(0) @binding(4) var earlier:texture_depth_2d;
// O alfa conta quantos quadros sustentam o pixel.
@group(0) @binding(5) var history:texture_2d<f32>;
@group(0) @binding(6) var linear:sampler;
@group(0) @binding(7) var adapted:texture_2d<f32>;
// O movimento do quadro anterior.
@group(0) @binding(8) var drift:texture_2d<f32>;
// A normal do quadro anterior. O alfa é um em quem pode sair do lugar.
@group(0) @binding(9) var movers:texture_2d<f32>;

// Quadros que o histórico soma, parado e em movimento.
const STILL=f32(HISTORY);
const MOVING=4.;
const CUBIC=-.75;
const LOOSE=1.1;
const TRUST=1.6;

struct Screen {
    @builtin(position) clip:vec4f,
    // Exposição do quadro anterior, a mesma na tela inteira.
    @location(0) @interpolate(flat) exposure:f32,
}
@vertex fn triangle(@builtin(vertex_index) i:u32)->Screen {
    return Screen(vec4f(f32(i&1u)*4.-1.,f32(i>>1u)*4.-1.,0.,1.),exp2(textureLoad(adapted,vec2i(0),0).r));
}
fn luma(rgb:vec3f)->f32 {
    return dot(rgb,vec3f(.2126,.7152,.0722));
}
// Escala da tela, reversível: uma borda contra o céu se mistura como o olho a vê.
fn tamed(rgb:vec3f,exposure:f32)->vec3f {
    let c=max(rgb,vec3f(0.))*exposure;
    let t=c/(1.+luma(c));
    return vec3f(.25*t.r+.5*t.g+.25*t.b,.5*t.r-.5*t.b,-.25*t.r+.5*t.g-.25*t.b);
}
fn untamed(y:vec3f,exposure:f32)->vec3f {
    let base=y.x-y.z;
    let t=max(vec3f(base+y.y,y.x+y.z,base-y.y),vec3f(0.));
    return t/max(1.-luma(t),1e-3)/exposure;
}
// O texel escolhido entre os quatro, na ordem em que textureGather os devolve.
fn quad(chosen:vec4<bool>)->vec2i {
    return select(select(select(vec2i(0,0),vec2i(1,0),chosen.z),vec2i(1,1),chosen.y),vec2i(0,1),chosen.x);
}
// Texels em volta de um ponto, em blocos de 2x2 e quatro leituras.
struct Blocks {
    nw:vec4f,
    ne:vec4f,
    sw:vec4f,
    se:vec4f,
}
// O mais perto deles, onde está, e o mais longe.
struct Around {
    front:f32,
    back:f32,
    at:vec2i,
}
fn lowest(v:vec4f)->f32 {
    return min(min(v.x,v.y),min(v.z,v.w));
}
fn highest(v:vec4f)->f32 {
    return max(max(v.x,v.y),max(v.z,v.w));
}
// `first` é o meio do primeiro bloco. Com passo 1 são os nove texels em volta dele; com
// passo 2, dezesseis.
fn blocks(map:texture_depth_2d,first:vec2f,step:i32,size:vec2f)->Blocks {
    let s=f32(step);
    return Blocks(textureGather(map,linear,first/size),
        textureGather(map,linear,(first+vec2f(s,0.))/size),
        textureGather(map,linear,(first+vec2f(0.,s))/size),
        textureGather(map,linear,(first+s)/size));
}
// Dos dezesseis, os nove em volta do texel do ponto. `late` diz se ele fica depois do
// meio, e a coluna e a linha que sobram ficam com `none`.
fn nine(b:Blocks,late:vec2<bool>,none:f32)->Blocks {
    let x=late.x;
    let y=late.y;
    return Blocks(select(b.nw,vec4f(none),vec4<bool>(!x,false,!y,!x||!y)),
        select(b.ne,vec4f(none),vec4<bool>(false,x,x||!y,!y)),
        select(b.sw,vec4f(none),vec4<bool>(!x||y,y,false,!x)),
        select(b.se,vec4f(none),vec4<bool>(y,x||y,x,false)));
}
fn extremes(near:Blocks,far:Blocks,first:vec2f,step:i32,size:vec2f)->Around {
    // Perto é um, longe é zero.
    let high=vec4f(highest(near.nw),highest(near.ne),highest(near.sw),highest(near.se));
    let front=highest(high);
    var part=near.se;
    var block=vec2i(step);
    if high.z==front {part=near.sw;block=vec2i(0,step);}
    if high.y==front {part=near.ne;block=vec2i(step,0);}
    if high.x==front {part=near.nw;block=vec2i(0);}
    return Around(front,lowest(vec4f(lowest(far.nw),lowest(far.ne),lowest(far.sw),lowest(far.se))),
        clamp(vec2i(first)-1+block+quad(part==vec4f(front)),vec2i(0),vec2i(size)-1));
}
// Dos dezesseis, o mais perto e o mais longe dos nove e o mais perto de todos: os números de
// `extremes`, para quem não pergunta onde.
struct Edges {
    front:f32,
    back:f32,
    wide:f32,
}
fn edges(b:Blocks,late:vec2<bool>)->Edges {
    // Uma linha por vez, da esquerda à direita.
    let first=vec4f(b.nw.wz,b.ne.wz);
    let last=vec4f(b.sw.xy,b.se.xy);
    let upper=vec4f(b.nw.xy,b.ne.xy);
    let lower=vec4f(b.sw.wz,b.se.wz);
    let side=select(last,first,late.y);
    let high=max(max(upper,lower),side);
    let low=min(min(upper,lower),side);
    let front=max(max(high.y,high.z),select(high.w,high.x,late.x));
    return Edges(front,min(min(low.y,low.z),select(low.w,low.x,late.x)),
        max(max(front,select(high.x,high.w,late.x)),highest(select(first,last,late.y))));
}
fn distance_of(z:f32)->f32 {
    let held=z>1.-past.planes.x;
    return past.planes.y/mix(1.,select(z,1.-(1.-z)/past.planes.x,held),past.planes.z);
}
// Quanto isto fica à frente de quem está nessa distância. A mão se desenha por cima até
// da parede que ela atravessaria.
fn ahead(front:f32,distance:f32,held:bool)->f32 {
    if !held && front>1.-past.planes.x {return 1.;}
    return smoothstep(.01,.03,(distance-distance_of(front))/distance);
}
// A profundidade em que se passa a estar à frente dela.
fn ahead_of(distance:f32,held:bool)->f32 {
    let z=1.-(1.-past.planes.y/(distance*.98))/past.planes.z;
    return select(z,1.-(1.-z)*past.planes.x,held);
}
// Se um corpo que estava na frente do ponto saiu dali. O movimento do quadro anterior não
// diz: quem partiu do repouso ainda marcava zero, e o contorno dele passava por um fio
// que o tremor perdeu. Um corpo cobre um bloco de 2x2 inteiro, e enquanto não sai segue
// cobrindo o meio dele em qualquer tremor. `at` é o ponto no quadro de agora e `spot` no
// anterior; `edge` e `limit` são a profundidade de quem está na frente em cada um.
fn gone(seen:vec2i,at:vec2f,edge:f32,spot:vec2f,limit:f32,prior:vec2f)->bool {
    let middle=floor(spot+.5);
    let ratio=vec2f(textureDimensions(depth))/prior;
    let nw=block(middle+vec2f(-1.,-1.),prior);
    let ne=block(middle+vec2f(1.,-1.),prior);
    let sw=block(middle+vec2f(-1.,1.),prior);
    let se=block(middle+vec2f(1.,1.),prior);
    // O bloco inteiro mais perto do ponto, e se há um.
    var body=vec3f(0.);
    body=pick(body,nw,limit,-1.,-1.);
    body=pick(body,ne,limit,1.,-1.);
    body=pick(body,sw,limit,-1.,1.);
    body=pick(body,se,limit,1.,1.);
    body=pick(body,vec4f(nw.yz,ne.xw),limit,0.,-1.);
    body=pick(body,vec4f(nw.xy,sw.zw),limit,-1.,0.);
    body=pick(body,vec4f(ne.xy,se.zw),limit,1.,0.);
    body=pick(body,vec4f(sw.yz,se.xw),limit,0.,1.);
    body=pick(body,vec4f(nw.y,ne.x,sw.z,se.w),limit,0.,0.);
    // Só a borda do corpo à vista: ele está um pouco adiante. Quase sempre nada saiu
    // do lugar, e uma leitura basta para saber.
    if body.z==0. && empty(at+(vec2f(seen)+.5-spot)*ratio,edge) {
        body=pick(body,block(middle+vec2f(-2.,-2.),prior),limit,-2.,-2.);
        body=pick(body,block(middle+vec2f(2.,-2.),prior),limit,2.,-2.);
        body=pick(body,block(middle+vec2f(-2.,2.),prior),limit,-2.,2.);
        body=pick(body,block(middle+vec2f(2.,2.),prior),limit,2.,2.);
        body=pick(body,block(middle+vec2f(0.,-2.),prior),limit,0.,-2.);
        body=pick(body,block(middle+vec2f(-2.,0.),prior),limit,-2.,0.);
        body=pick(body,block(middle+vec2f(2.,0.),prior),limit,2.,0.);
        body=pick(body,block(middle+vec2f(0.,2.),prior),limit,0.,2.);
    }
    return body.z>0. && empty(at+(middle+body.xy-spot)*ratio,edge);
}
// Quatro texels do quadro anterior, só com quem pode sair do lugar: dois fios juntos também
// enchem um bloco num tremor e somem no outro.
fn block(center:vec2f,prior:vec2f)->vec4f {
    return select(vec4f(0.),textureGather(earlier,linear,center/prior),
        textureGather(3,movers,linear,center/prior)>vec4f(.5));
}
fn pick(body:vec3f,four:vec4f,limit:f32,x:f32,y:f32)->vec3f {
    return select(body,vec3f(x,y,1.),lowest(four)>limit);
}
fn empty(at:vec2f,edge:f32)->bool {
    return textureLoad(depth,clamp(vec2i(at),vec2i(0),vec2i(textureDimensions(depth))-1),0)<edge;
}
// Catmull-Rom em cinco leituras. A bilinear borra um pouco a cada quadro.
struct Memory {
    color:vec3f,
    // Média e desvio em volta, para comparar com a vizinhança de agora.
    mean:vec3f,
    deviation:vec3f,
}
fn remembered(uv:vec2f,exposure:f32)->Memory {
    let size=vec2f(textureDimensions(history));
    let at=uv*size;
    let center=floor(at-.5)+.5;
    let f=at-center;
    // Mais nítida que a de Catmull-Rom: o que cada passagem perde ela devolve, e a
    // caixa de cores da vizinhança apara o excesso.
    let g=1.-f;
    let w0=CUBIC*f*g*g;
    let w1=1.+f*f*((CUBIC+2.)*f-CUBIC-3.);
    let w3=CUBIC*g*f*f;
    let w2=1.-w0-w1-w3;
    let w12=w1+w2;
    let p0=(center-1.)/size;
    let p3=(center+2.)/size;
    let p12=(center+w2/w12)/size;
    let c0=tamed(textureSampleLevel(history,linear,vec2f(p12.x,p0.y),0.).rgb,exposure);
    let c1=tamed(textureSampleLevel(history,linear,vec2f(p0.x,p12.y),0.).rgb,exposure);
    let c2=tamed(textureSampleLevel(history,linear,p12,0.).rgb,exposure);
    let c3=tamed(textureSampleLevel(history,linear,vec2f(p3.x,p12.y),0.).rgb,exposure);
    let c4=tamed(textureSampleLevel(history,linear,vec2f(p12.x,p3.y),0.).rgb,exposure);
    let weights=vec4f(w12.x*w0.y,w0.x*w12.y,w3.x*w12.y,w12.x*w3.y);
    let middle=w12.x*w12.y;
    let sum=c0*weights.x+c1*weights.y+c2*middle+c3*weights.z+c4*weights.w;
    let total=dot(weights,vec4f(1.))+middle;
    let mean=.2*(c0+c1+c2+c3+c4);
    let square=.2*(c0*c0+c1*c1+c2*c2+c3*c3+c4*c4);
    let low=min(min(c0,c1),min(c2,min(c3,c4)));
    let high=max(max(c0,c1),max(c2,max(c3,c4)));
    return Memory(clamp(sum/total,low,high),mean,sqrt(max(square-mean*mean,vec3f(0.))));
}

// O que a vizinhança do pixel soma.
struct Gathered {
    sum:vec3f,
    total:f32,
    mean:vec3f,
    nearest:f32,
    square:vec3f,
    cover:f32,
    exposure:f32,
}
// `w` pesa pela distância em pixels da tela e `near` em pixels internos: a
// vizinhança fica em volta do pixel, e não do texel mais próximo dele.
fn gather(got:ptr<function,Gathered>,seen:vec4f,w:f32,near:f32)->f32 {
    let c=tamed(seen.rgb,(*got).exposure);
    (*got).sum+=c*w;
    (*got).total+=w;
    (*got).nearest=max((*got).nearest,w);
    (*got).mean+=c*near;
    (*got).square+=c*c*near;
    (*got).cover+=seen.a*near;
    return c.x;
}
// Sem passado cada pixel tem uma amostra só, e a borda de quem corre vira escada.
// Aqui a cor é lida ao longo da borda, que as quatro diagonais denunciam. Num
// trecho sem borda devolve o que recebeu.
fn along(at:vec2f,inner:vec2f,exposure:f32,now:vec3f,corners:vec4f)->vec3f {
    let nw=corners.x;
    let ne=corners.y;
    let sw=corners.z;
    let se=corners.w;
    let low=min(now.x,min(min(nw,ne),min(sw,se)));
    let high=max(now.x,max(max(nw,ne),max(sw,se)));
    if high-low<max(.02,.12*high) {return now;}
    let raw=vec2f(sw+se-nw-ne,nw+sw-ne-se);
    let slack=max((nw+ne+sw+se)*.03,.004);
    let way=clamp(raw/(min(abs(raw.x),abs(raw.y))+slack),vec2f(-5.),vec2f(5.));
    let a=tamed(textureSampleLevel(scene,linear,(at-way*.17)/inner,0.).rgb,exposure);
    let b=tamed(textureSampleLevel(scene,linear,(at+way*.17)/inner,0.).rgb,exposure);
    let c=tamed(textureSampleLevel(scene,linear,(at-way*.5)/inner,0.).rgb,exposure);
    let d=tamed(textureSampleLevel(scene,linear,(at+way*.5)/inner,0.).rgb,exposure);
    let wide=.25*(a+b+c+d);
    // As pontas podem cair noutro objeto.
    return select(.5*(a+b),wide,wide.x>=low && wide.x<=high);
}
@fragment fn rebuild(screen:Screen)->@location(0) vec4f {
    let inner=vec2f(textureDimensions(scene));
    let outer=vec2f(textureDimensions(history));
    let uv=screen.clip.xy/outer;
    let exposure=screen.exposure;
    // Onde o centro deste pixel caiu na imagem interna tremida.
    let at=uv*inner+past.jitter.xy;
    let base=vec2i(at);
    let last=vec2i(inner)-1;
    let scale=outer/inner;

    // Pesos de cada coluna e linha, uma vez só. Os laços deste arquivo estão abertos
    // à mão: o contador de segurança que a tradução põe neles custava um milissegundo.
    let off=vec2f(base)+.5-at;
    let ax=vec3f(-1.,0.,1.)+off.x;
    let ay=vec3f(-1.,0.,1.)+off.y;
    let fx=exp(-2.29*scale.x*scale.x*ax*ax);
    let fy=exp(-2.29*scale.y*scale.y*ay*ay);
    let nx=exp(-.9*ax*ax);
    let ny=exp(-.9*ay*ay);
    var got:Gathered;
    got.exposure=exposure;
    let nw=gather(&got,textureLoad(scene,clamp(base+vec2i(-1,-1),vec2i(0),last),0),fx.x*fy.x,nx.x*ny.x);
    _=gather(&got,textureLoad(scene,clamp(base+vec2i(0,-1),vec2i(0),last),0),fx.y*fy.x,nx.y*ny.x);
    let ne=gather(&got,textureLoad(scene,clamp(base+vec2i(1,-1),vec2i(0),last),0),fx.z*fy.x,nx.z*ny.x);
    _=gather(&got,textureLoad(scene,clamp(base+vec2i(-1,0),vec2i(0),last),0),fx.x*fy.y,nx.x*ny.y);
    _=gather(&got,textureLoad(scene,clamp(base+vec2i(0,0),vec2i(0),last),0),fx.y*fy.y,nx.y*ny.y);
    _=gather(&got,textureLoad(scene,clamp(base+vec2i(1,0),vec2i(0),last),0),fx.z*fy.y,nx.z*ny.y);
    let sw=gather(&got,textureLoad(scene,clamp(base+vec2i(-1,1),vec2i(0),last),0),fx.x*fy.z,nx.x*ny.z);
    _=gather(&got,textureLoad(scene,clamp(base+vec2i(0,1),vec2i(0),last),0),fx.y*fy.z,nx.y*ny.z);
    let se=gather(&got,textureLoad(scene,clamp(base+vec2i(1,1),vec2i(0),last),0),fx.z*fy.z,nx.z*ny.z);
    let total=got.total;
    let sum=got.sum;
    let nearest=got.nearest;
    let spread=(nx.x+nx.y+nx.z)*(ny.x+ny.y+ny.z);
    var cover=got.cover;
    var mean=got.mean;
    let square=got.square;
    let close=blocks(depth,vec2f(base),1,inner);
    let around=extremes(close,close,vec2f(base),1,inner);
    let front=around.front;
    let lead=around.at;
    mean/=spread;
    cover/=spread;
    let deviation=sqrt(max(square/spread-mean*mean,vec3f(0.)));
    // Longe de qualquer amostra só a média da vizinhança é confiável.
    let now=mix(mean,sum/max(total,1e-5),smoothstep(0.,.3,total));
    if HISTORY==0 {return vec4f(untamed(now,exposure),0.);}

    // Na silhueta vale o movimento de quem está na frente. Numa face contínua o
    // vizinho mais próximo anda um pouco mais que o pixel, sempre para o mesmo
    // lado, e o erro se somaria quadro a quadro.
    let here=distance_of(front);
    // O texel do próprio ponto fecha o primeiro bloco.
    let edge=distance_of(close.nw.y)>here*1.04;
    var shift=textureSampleLevel(motion,linear,at/inner,0.).rg;
    if edge {shift=textureLoad(motion,lead,0).rg;}
    let back=uv-shift;
    var known=select(0.,1.,past.planes.w>0. && all(back>vec2f(0.)) && all(back<vec2f(1.)));
    var crossed=0.;
    var alive=0.;
    if known>0. {
        // Onde o ponto estaria se só a câmera andasse, e a que distância.
        let ndc=vec2f(2.,-2.)*(vec2f(lead)+.5)/inner+vec2f(-1.,1.);
        let was=past.before*vec4f(ndc,front,1.);
        let held=front>1.-past.planes.x;
        let fixed=(ndc-was.xy/was.w)*vec2f(.5,-.5)-past.jitter.xy/inner;
        alive=smoothstep(.15,.6,length((shift-fixed)*outer));
        // A cabine acompanha o olho, e a distância dela não muda com a câmera.
        var expected=here*select(was.w,min(was.w,1.),alive>0.);
        if held {alive=1.;expected=here;}
        // O fundo que alguém acabou de descobrir não tem passado: ali o quadro
        // anterior via algo bem mais perto, ou algo que ia para outro lado.
        // O quadro anterior pode ter tido outra resolução.
        let prior=vec2f(textureDimensions(earlier));
        let spot=back*prior+past.jitter.zw;
        let middle=floor(spot+.5);
        let late=middle>floor(spot);
        let sixteen=blocks(earlier,middle-1.,2,prior);
        let then=edges(sixteen,late);
        let farthest=distance_of(then.back);
        known=1.-smoothstep(.04,.1,(expected-farthest)/expected-.02/expected);
        crossed=ahead(then.front,expected,held);
        if crossed>0. {
            // Um fio que só falhou num tremor anda junto com o fundo, e não conta.
            let around=nine(sixteen,late,0.);
            let who=extremes(around,around,middle-1.,2,prior).at;
            crossed*=smoothstep(.2,.8,length((textureLoad(drift,who,0).rg-shift)*outer));
        }
        // O pixel guarda cor de até dois texels adiante, e a busca de quem saiu vai até lá.
        let nearer=ahead(then.wide,expected,held);
        // Um dentro do outro porque a tradução calcula os dois lados de um &&.
        if crossed<nearer {
            let who=extremes(sixteen,sixteen,middle-1.,2,prior).at;
            if textureLoad(movers,who,0).a>.5 {
                if gone(who,at,ahead_of(here,held),spot,ahead_of(expected,held),prior) {
                    crossed=nearer;
                }
            }
        }
    }
    let speed=length(shift*outer);
    let calm=1.-smoothstep(.0,.6,speed);
    let count=textureSampleLevel(history,linear,back,0.).a*known*(1.-crossed);
    // Sem passado, a amostra perto e a longe se alternam de pixel em pixel e a borda
    // de quem anda saía pontilhada. A média da vizinhança liga as duas.
    var fresh=mix(mix(mean,now,.45),now,smoothstep(0.,2.5,count));
    let most=mix(mix(min(MOVING,STILL),STILL,calm),2.,max(cover,.6*alive));
    let next=min(count+nearest,most);
    // Na silhueta de quem se move cada pixel trocava de dono num quadro diferente,
    // conforme a amostra caísse perto ou longe dele, e a borda pontilhava.
    let rim=alive*step(here*1.04,distance_of(around.back));
    let bare=max(1.-smoothstep(1.5,3.5,next),rim);
    if bare>0. {fresh=mix(fresh,along(at,inner,exposure,fresh,vec4f(nw,ne,sw,se)),bare);}
    if count<.05 {return vec4f(untamed(fresh,exposure),nearest);}

    let old=remembered(back,exposure);
    // Um fio mais fino que o pixel aparece num tremor e some no outro. Apará-lo
    // pela vizinhança deste quadro o apagaria. Só cede o histórico cuja média em
    // volta mudou, e a do fio não muda.
    let gap=abs(old.mean-mean)/(max(old.deviation,deviation)*mix(TRUST,.4,alive)+mix(.008,.002,alive));
    let changed=max(smoothstep(.7,1.5,max(gap.x,max(gap.y,gap.z))),cover);
    let box=max(deviation*LOOSE,vec3f(.002));
    let away=abs(old.color-mean)/box;
    let kept=mix(old.color,mean+(old.color-mean)/max(max(away.x,max(away.y,away.z)),1.),changed);

    let share=max(clamp(nearest/next,0.,1.),.7*rim);
    return vec4f(untamed(mix(kept,fresh,share),exposure),next);
}
// Por quanto a cena se multiplica, para quem reconstrói no lugar de `rebuild`.
@fragment fn gain(s:Screen)->@location(0) f32 {
    return s.exposure;
}
