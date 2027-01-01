// Importador offline para o renderer. C++17 e libjpeg, sem ligação com o jogo.
// Executar na pasta com os JPGs listados em surfaces/SOURCES.md.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <functional>
#include <iostream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>
#include <jpeglib.h>

using Byte = uint8_t;
struct Color { Byte r,g,b,a; };
using Map = std::vector<Color>;
using Texel = std::array<float,4>;
using Image = std::vector<Texel>;
using Block = std::array<Texel,16>;
constexpr int SIDE=1024;
constexpr float TAU=6.2831853f;
Byte byte(float value) { return (Byte)std::clamp(std::round(value),0.f,255.f); }
float decode(float c) { return c<=.04045f?c/12.92f:std::pow((c+.055f)/1.055f,2.4f); }
float encode(float c) { return c<=.0031308f?c*12.92f:1.055f*std::pow(c,1/2.4f)-.055f; }

// Decodificação já na escala de destino, sem guardar os panoramas integrais.
Map jpg(std::string file, unsigned width=SIDE, unsigned height=SIDE) {
    auto f=fopen((file+".jpg").c_str(),"rb");
    if (!f) throw std::runtime_error(file);
    jpeg_decompress_struct j{};
    jpeg_error_mgr err;
    j.err=jpeg_std_error(&err);
    jpeg_create_decompress(&j);
    jpeg_stdio_src(&j,f);
    jpeg_read_header(&j,true);
    j.scale_num=width;
    j.scale_denom=j.image_width;
    j.out_color_space=JCS_RGB;
    jpeg_start_decompress(&j);
    std::vector<Byte> row(j.output_width*3);
    Map dst(width*height);
    auto ptr=row.data();
    unsigned y=0;
    while (j.output_scanline<j.output_height) {
        auto cur=j.output_scanline;
        jpeg_read_scanlines(&j,&ptr,1);
        if (y>=height || cur<y*j.output_height/(width==height?height:height*2)) continue;
        for(unsigned x=0;x<width;++x){
            int i=3*(x*j.output_width/width);
            dst[y*width+x]={row[i],row[i+1],row[i+2],255};
        }
        y++;
    }
    if(y!=height) throw std::runtime_error("Tamanho incorreto "+file);
    jpeg_finish_decompress(&j);
    jpeg_destroy_decompress(&j);
    fclose(f);
    return dst;
}
// O céu continua em RGBA8 porque o bloco comprimido deixaria faixas no degradê.
void write_sky(std::ofstream &out, Map data, int w, int h){
    for(;;) {
        out.write((char*)data.data(),w*h*4);
        if (w==1 && h==1) break;
        int nx=std::max(w/2,1),ny=std::max(h/2,1);
        Map small(nx*ny);
        for(int y=0;y<ny;y++) for(int x=0;x<nx;x++){
            float r=0,g=0,b=0;
            for(int j=0;j<2;j++) for(int i=0;i<2;i++){
                auto p=data[std::min(y*2+j,h-1)*w+std::min(x*2+i,w-1)];
                r+=p.r;g+=p.g;b+=p.b;
            }
            small[y*nx+x]={byte(r/4),byte(g/4),byte(b/4),255};
        }
        w=nx;h=ny;data.swap(small);
    }
}
// BC7 no modo 6. Um segmento RGBA de 7 bits por bloco com 16 passos.
void bc7(const Block &px, Byte *out){
    static const int weight[16]={0,4,9,13,17,21,26,30,34,38,43,47,51,55,60,64};
    Texel mean{};
    for(auto &p:px)for(int c=0;c<4;c++)mean[c]+=p[c]/16;
    float cov[4][4]{};
    for(auto &p:px)for(int i=0;i<4;i++)for(int j=0;j<4;j++)cov[i][j]+=(p[i]-mean[i])*(p[j]-mean[j]);
    Texel axis{1,1,1,1};
    for(int n=0;n<8;n++){
        Texel next{};
        float len=0;
        for(int i=0;i<4;i++){for(int j=0;j<4;j++)next[i]+=cov[i][j]*axis[j];len+=next[i]*next[i];}
        if(len<1e-9f)break;
        for(int i=0;i<4;i++)axis[i]=next[i]/std::sqrt(len);
    }
    float lo=1e9f,hi=-1e9f;
    for(auto &p:px){
        float t=0;
        for(int c=0;c<4;c++)t+=(p[c]-mean[c])*axis[c];
        lo=std::min(lo,t);hi=std::max(hi,t);
    }
    float len=0;
    for(float a:axis)len+=a*a;
    Texel a,b;
    for(int c=0;c<4;c++){a[c]=mean[c]+axis[c]*lo/len;b[c]=mean[c]+axis[c]*hi/len;}
    float best=1e30f;
    int end[2][4],parity[2],index[16];
    for(int round=0;round<3;round++){
        int trial[16];
        float smallest=1e30f;
        for(int bits=0;bits<4;bits++){
            int q[2][4],low[2]={bits&1,bits>>1},idx[16];
            for(int e=0;e<2;e++)for(int c=0;c<4;c++)
                q[e][c]=std::clamp((int)std::lround(((e?b:a)[c]*255-low[e])/2),0,127);
            float error=0;
            for(int k=0;k<16;k++){
                float nearest=1e30f;
                for(int w=0;w<16;w++){
                    float d=0;
                    for(int c=0;c<4;c++){
                        int x=q[0][c]*2+low[0],y=q[1][c]*2+low[1];
                        float v=((64-weight[w])*x+weight[w]*y+32)>>6;
                        d+=(v-px[k][c]*255)*(v-px[k][c]*255);
                    }
                    if(d<nearest){nearest=d;idx[k]=w;}
                }
                error+=nearest;
            }
            if(error<smallest){smallest=error;std::copy(idx,idx+16,trial);}
            if(error<best){
                best=error;
                std::memcpy(end,q,sizeof q);
                parity[0]=low[0];parity[1]=low[1];
                std::copy(idx,idx+16,index);
            }
        }
        // Mínimos quadrados para os extremos com os passos já escolhidos.
        float aa=0,ab=0,bb=0;
        Texel u{},v{};
        for(int k=0;k<16;k++){
            float t=weight[trial[k]]/64.f;
            aa+=(1-t)*(1-t);ab+=t*(1-t);bb+=t*t;
            for(int c=0;c<4;c++){u[c]+=(1-t)*px[k][c];v[c]+=t*px[k][c];}
        }
        float det=aa*bb-ab*ab;
        if(std::abs(det)<1e-5f)break;
        for(int c=0;c<4;c++){
            a[c]=std::clamp((bb*u[c]-ab*v[c])/det,0.f,1.f);
            b[c]=std::clamp((aa*v[c]-ab*u[c])/det,0.f,1.f);
        }
    }
    // O índice do primeiro texel perde o bit alto. Inverter o segmento o zera.
    if(index[0]>7){
        std::swap(end[0],end[1]);std::swap(parity[0],parity[1]);
        for(int &i:index)i=15-i;
    }
    std::memset(out,0,16);
    int at=0;
    auto put=[&](int value,int count){for(int i=0;i<count;i++,at++)out[at>>3]|=((value>>i)&1)<<(at&7);};
    put(64,7);
    for(int c=0;c<4;c++)for(int e=0;e<2;e++)put(end[e][c],7);
    put(parity[0],1);put(parity[1],1);
    for(int k=0;k<16;k++)put(index[k],k?4:3);
}
void bc4(const Block &px, int channel, Byte *out){
    float lo=1,hi=0;
    for(auto &p:px){lo=std::min(lo,p[channel]);hi=std::max(hi,p[channel]);}
    int top=byte(hi*255),bottom=byte(lo*255);
    if(top==bottom){if(top<255)top++;else bottom--;}
    out[0]=top;out[1]=bottom;
    uint64_t bits=0;
    for(int k=0;k<16;k++){
        int step=std::clamp((int)std::lround((top-px[k][channel]*255)*7/(top-bottom)),0,7);
        bits|=(uint64_t)(step==0?0:step==7?1:step+1)<<(3*k);
    }
    for(int i=0;i<6;i++)out[2+i]=bits>>(8*i);
}
void bc5(const Block &px, Byte *out){bc4(px,0,out);bc4(px,1,out+8);}

using Codec=void(*)(const Block&,Byte*);
void compress(std::vector<Byte> &out,const Image &image,int side,Codec codec){
    int n=(side+3)/4;
    size_t start=out.size();
    out.resize(start+n*n*16);
    std::vector<std::thread> pool;
    int workers=side<64?1:std::max(1u,std::thread::hardware_concurrency());
    for(int w=0;w<workers;w++)pool.emplace_back([&,w]{
        for(int by=w;by<n;by+=workers)for(int bx=0;bx<n;bx++){
            Block block;
            for(int k=0;k<16;k++)
                block[k]=image[std::min(by*4+k/4,side-1)*side+std::min(bx*4+k%4,side-1)];
            codec(block,&out[start+(by*n+bx)*16]);
        }
    });
    for(auto &t:pool)t.join();
}
Image half(const Image &image,int side,const std::function<Texel(const std::array<Texel,4>&)> &merge){
    int n=side/2;
    Image small(n*n);
    for(int y=0;y<n;y++)for(int x=0;x<n;x++)
        small[y*n+x]=merge({image[2*y*side+2*x],image[2*y*side+2*x+1],
                            image[(2*y+1)*side+2*x],image[(2*y+1)*side+2*x+1]});
    return small;
}

// Três matrizes separadas. A cor é filtrada em luz linear e guardada em sRGB.
struct Atlas {
    std::vector<Byte> color,normal,finish;

    // Com `mask`, o alfa diz onde há tinta, e não cobertura: a madeira nua também é cor.
    void add_color(Image image,bool mask=false,int side=SIDE){
        for(;;side/=2){
            Image srgb=image;
            for(auto &p:srgb)for(int c=0;c<3;c++)p[c]=encode(p[c]);
            compress(color,srgb,side,bc7);
            if(side==1)return;
            // Peso pela cobertura, para o vão entre as folhas não tingir a borda.
            image=half(image,side,[mask](auto &q){
                Texel sum{};
                float total=0;
                for(auto &p:q){
                    float t=mask?1:p[3]+1e-4f;
                    for(int c=0;c<3;c++)sum[c]+=p[c]*t;
                    sum[3]+=p[3]/4;total+=t;
                }
                for(int c=0;c<3;c++)sum[c]/=total;
                return sum;
            });
        }
    }
    // O relevo que some num nível menor vira aspereza, em vez de um piso
    // polido ao longe com brilho que oscila.
    void add_relief(Image n,Image arm,int side=SIDE){
        for(;;side/=2){
            Image xy(n.size()),rough(n.size());
            for(size_t i=0;i<n.size();i++){
                float len=std::sqrt(n[i][0]*n[i][0]+n[i][1]*n[i][1]+n[i][2]*n[i][2]);
                float a2=std::pow(arm[i][1],4.f)+std::max(0.f,1-len)*.9f;
                xy[i]={n[i][0]/len*.5f+.5f,n[i][1]/len*.5f+.5f,0,0};
                rough[i]={std::min(1.f,std::pow(a2,.25f)),arm[i][0],0,0};
            }
            compress(normal,xy,side,bc5);
            compress(finish,rough,side,bc5);
            if(side==1)return;
            auto mean=[](auto &q){
                Texel sum{};
                for(auto &p:q)for(int c=0;c<4;c++)sum[c]+=p[c]/4;
                return sum;
            };
            n=half(n,side,mean);
            arm=half(arm,side,mean);
        }
    }
    // `painted` separa a tinta azulada da madeira e do limo pelo matiz.
    void photo(const std::string &name,bool painted=false){
        // O ambientCG separa oclusão e rugosidade, que no Poly Haven vêm juntas.
        bool split=name.find("-JPG")!=std::string::npos;
        auto d=jpg(name+(split?"_Color":"_Diffuse")),g=jpg(name+(split?"_NormalGL":"_nor_gl")),
            m=jpg(name+(split?"_AmbientOcclusion":"_arm"));
        if(split){
            auto rough=jpg(name+"_Roughness");
            for(size_t i=0;i<m.size();i++)m[i].g=rough[i].r;
        }
        Image color(d.size()),n(d.size()),arm(d.size());
        for(size_t i=0;i<d.size();i++){
            color[i]={decode(d[i].r/255.f),decode(d[i].g/255.f),decode(d[i].b/255.f),1};
            if(painted){
                float t=std::clamp((d[i].b/std::max({d[i].r*1.f,d[i].g*1.f,1.f})-.84f)/.13f,0.f,1.f);
                color[i][3]=t*t*(3-2*t);
            }
            // V cresce para baixo na foto e no jogo. O mapa GL aponta para cima.
            float x=g[i].r/127.5f-1,y=1-g[i].g/127.5f,z=std::max(.05f,g[i].b/127.5f-1);
            float len=std::sqrt(x*x+y*y+z*z);
            n[i]={x/len,y/len,z/len,0};
            arm[i]={m[i].r/255.f,m[i].g/255.f,0,0};
        }
        add_color(color,painted);
        add_relief(n,arm);
        std::cout<<name<<std::endl;
    }
};
// Ramo em coordenadas locais. A nervura central sustenta a lâmina recurvada.
Map branch(){
    Map tree(512*512,Color{105,112,82,0});
    uint32_t state=713829;
    auto rnd=[&](){state=1664525*state+1013904223;return (state>>8)/16777216.f;};
    auto stroke=[&](float x,float y,float dx,float dy,float radius,bool blade){
        float tone=0.61f+rnd()*.67f,arc=(rnd()-.5f)*radius*.86f;
        float length=hypot(dx,dy);
        for (int j=std::max(0,int(std::min(y,y+dy)-radius*2));j<std::min(512.f,std::max(y,y+dy)+radius*2);j++)
        for (int i=std::max(0,int(std::min(x,x+dx)-radius*2));i<std::min(512.f,std::max(x,x+dx)+radius*2);i++){
            float u=((i-x)*dx+(j-y)*dy)/(length*length);
            if(u<0 || u>1)continue;
            float v=((j-y)*dx-(i-x)*dy)/length-arc*sin(3.14159*u);
            float width=radius*(blade?pow(sin(u*3.14159),.72)*(1.16-.4*u)*(1+.055*sin(72*u)):1-.7*u);
            if(abs(v)>width) continue;
            float side=abs(v)/radius;
            float shade=tone*(1+.15*v/radius+.13*side+.13*rnd()+.2*(abs(v)<.86)+.08*pow(abs(cos(26*u-5*side)),8));
            tree[512*j+i]=blade?Color{byte(119*shade+22*u),byte(126*shade),byte(100*shade),255}:Color{92,65,37,255};
        }
    };
    stroke(256,0,4,492,4,false);
    for(int i=0;i<12;i++){
        float base=17+32*i,sign=i%2==0?1:-1;
        float dx=sign*(154+32*rnd())*(1-.48*pow(i/11.f,2)),dy=72+43*rnd();
        float x=256+base*.008f;
        stroke(x,base,dx,dy,2.2,false);
        for(int k=0;k<9;k++){
            float t=.07+.106*k, a=atan2(dy,dx)+(k%2?1:-1)*(.52+rnd()*.83);
            float len=(44+39*rnd())*(1-.2*i/12);
            stroke(x+dx*t,base+dy*t,len*cos(a),len*sin(a),12+10*rnd(),true);
        }
    }
    stroke(260,449,-2,61,14,true);
    return tree;
}
// Cristais de zinco da galvanização a fogo. Não há foto CC0 dessa superfície
// na fonte. Cada cristal tem brilho e inclinação próprios.
void spangle(Atlas &atlas){
    constexpr int CELLS=26;
    auto rnd=[](int x,int y,int k){
        uint32_t h=((x+CELLS)%CELLS)*374761393u+((y+CELLS)%CELLS)*668265263u+k*2147483647u;
        h=(h^(h>>13))*1274126177u;
        return ((h^(h>>16))&0xffffff)/16777216.f;
    };
    Image color(SIDE*SIDE),n(SIDE*SIDE),arm(SIDE*SIDE);
    for(int y=0;y<SIDE;y++)for(int x=0;x<SIDE;x++){
        float u=float(x)*CELLS/SIDE,v=float(y)*CELLS/SIDE,first=9,second=9;
        int cx=0,cy=0;
        for(int j=-1;j<=1;j++)for(int i=-1;i<=1;i++){
            int gx=int(u)+i,gy=int(v)+j;
            float d=std::hypot(gx+rnd(gx,gy,1)-u,gy+rnd(gx,gy,2)-v);
            if(d<first){second=first;first=d;cx=gx;cy=gy;}
            else second=std::min(second,d);
        }
        // Dendritos finos na direção de cada cristal.
        float angle=rnd(cx,cy,3)*TAU;
        float grain=std::sin((u*std::cos(angle)+v*std::sin(angle))*41+3*rnd(cx,cy,4));
        float tone=.36f+.2f*rnd(cx,cy,5)+.025f*grain-.05f*std::exp(-40*(second-first));
        float tilt=.05f*rnd(cx,cy,6);
        size_t k=y*SIDE+x;
        color[k]={tone*.97f,tone,tone*1.03f,1};
        n[k]={std::cos(angle)*tilt,std::sin(angle)*tilt,std::sqrt(1-tilt*tilt),0};
        arm[k]={1,.34f+.24f*rnd(cx,cy,7),0,0};
    }
    atlas.add_color(color);
    atlas.add_relief(n,arm);
}
int main(int argc,char** argv){
    if(argc!=2)return 1;
    std::string dir=argv[1];
    Atlas atlas;
    // A ordem é a das constantes de camada em light.wgsl.
    for(std::string name:{"painted_plaster_wall","oak_veneer_01","rough_wood","asphalt_02",
        "Concrete047A_2K-JPG","rough_linen","leather_white","green_metal_rust",
        "leafy_grass","bark_brown_02","painted_brick","rusty_metal_02",
        "grey_roof_01","brown_leather","forest_leaves_02"})
        atlas.photo(name);
    spangle(atlas);
    atlas.photo("blue_painted_planks",true);
    atlas.photo("old_wooden_floor_02");
    // O recorte dos ramos só tem cor e cobertura. Fica por último na matriz.
    auto spray=branch();
    Image leaf(SIDE*SIDE);
    for(int y=0;y<SIDE;y++)for(int x=0;x<SIDE;x++){
        auto at=[&](int i,int j){return spray[std::min(j,511)*512+std::min(i,511)];};
        float u=std::max(0.f,(x-.5f)/2),v=std::max(0.f,(y-.5f)/2);
        int i=u,j=v;
        Texel sum{};
        float total=0;
        for(int k=0;k<4;k++){
            auto p=at(i+k%2,j+k/2);
            float w=(k%2?u-i:1-u+i)*(k/2?v-j:1-v+j),t=w*(p.a/255.f+1e-4f);
            sum[0]+=t*decode(p.r/255.f);sum[1]+=t*decode(p.g/255.f);sum[2]+=t*decode(p.b/255.f);
            sum[3]+=w*p.a/255;total+=t;
        }
        for(int c=0;c<3;c++)sum[c]/=std::max(total,1e-6f);
        leaf[y*SIDE+x]=sum;
    }
    atlas.add_color(leaf);
    std::ofstream out(dir+"/materials.pztex",std::ios::binary);
    out.exceptions(std::ios::failbit|std::ios::badbit);
    for(auto *part:{&atlas.color,&atlas.normal,&atlas.finish})out.write((char*)part->data(),part->size());
    std::cout<<(atlas.color.size()+atlas.normal.size()+atlas.finish.size())/1e6<<" MB"<<std::endl;
    std::ofstream sky(dir+"/sky.pztex",std::ios::binary);
    sky.exceptions(std::ios::failbit|std::ios::badbit);
    for(std::string name:{"kloofendal_48d_partly_cloudy","kloofendal_overcast"})
        write_sky(sky,jpg(name+"_puresky_tonemapped",2048,512),2048,512);
}
