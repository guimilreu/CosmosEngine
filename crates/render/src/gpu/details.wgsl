// Contorno da camada de detalhe. Compila depois de light.wgsl e de engine/fade.wgsl.

struct Detail {
    @invariant @builtin(position) clip: vec4f,
    @location(0) world: vec3f,
    @location(1) normal: vec3f,
    @location(2) @interpolate(flat) reach: f32,
}
// O número da cópia é o alcance do detalhe, em metros.
@vertex fn detail(@location(0) p: vec3f, @location(1) n: vec4f,
                  @builtin(instance_index) reach: u32) -> Detail {
    let q=swayed(p,metal_of(n),frame.eye.w);
    return Detail(frame.view*vec4f(q,1.),q,n.xyz,f32(reach));
}
@fragment fn facing_detail(f: Detail) -> Traced {
    let shown=1.-smoothstep(.8,1.,distance(f.world,frame.eye.xyz)/f.reach);
    if faded_out(wandering(f.clip.xy),shown) {discard;}
    return Traced(vec4f(seen_side(f.world,f.normal),0.),vec2u(0u));
}
