// Luz do jogo sobre as superfícies da engine. Compila depois de light.wgsl, de
// onde vêm o sol, as sondas, o reflexo e a oclusão: um corpo e a parede atrás
// dele têm de receber a mesma luz.

fn scene_light(s: Shading) -> Lit {
    let p = s.world;
    let n = s.normal;
    let v = normalize(frame.eye.xyz - p);
    let at = place(p, v);
    let nv = clamp(dot(n, v), 0., 1.);
    let contact = ambient_visibility(s.pixel, (frame.view * vec4f(p, 1.)).w);
    let open = contact * s.occlusion;
    // Um `select` faria as duas contas. Quem está de costas para o sol não pergunta o que o
    // tapa: só o corpo passa da linha da sombra.
    let living = s.tissue.flesh + s.tissue.hair + s.tissue.eye;
    var reach = 0.;
    if s.kind == LEAF {
        reach = dappled(p, s.side);
    } else if dot(n, frame.sun.xyz) > 0. || living > 0. || frame.mode.y > 0. {
        reach = sunlight(p, s.side, at.home > 0u);
    }
    if frame.mode.y > 0. { return Lit(sculpted(n, v, reach, contact), vec3f(0.)); }
    // O contato só tapa luz direta. A do entorno já tem a oclusão.
    let touch = contact_at(s.pixel);
    let sun = frame.direct.rgb * 2.91 * reach * touch.r;

    let body = Matter(s.side, n, s.albedo, s.roughness, s.metalness, s.occlusion,
        s.tissue.flesh, s.tissue.hair, s.tissue.eye, select(0., 1., s.kind == LEAF));

    // A folha é fina: o céu também a acende por baixo.
    let sky = select(n, normalize(n + vec3f(0., .6, 0.)), s.kind == LEAF);
    let ambient = indirect_light(at, p, sky) + rebounds(p, n, at);
    var diffuse = ambient * s.albedo * (1. - s.metalness) * colored_visibility(open, s.albedo) * (1. - .3 * body.eye);
    // Superfície áspera reflete a média do cômodo, que a sonda já tem.
    var gloss = max(max(1. - smoothstep(.66, .78, s.roughness), step(.3, s.metalness)), body.flesh);
    // Os fios quebram o reflexo do céu em volta, que numa casca lisa vira capacete.
    gloss *= 1. - body.hair;
    // A camada oleosa da pele é mais lisa que o relevo que a foto mediu.
    let sheen = mix(s.roughness, min(s.roughness, .46), body.flesh);
    var env = ambient;
    if gloss > 0. { env = mix(env, mirrored(at.home, p, reflect(-v, n), sheen), gloss); }
    let hidden = clamp(pow(nv + open, exp2(-16. * sheen - 1.)) - 1. + open, 0., 1.);
    var specular = env * reflectance(mix(vec3f(.04), s.albedo, s.metalness), sheen, nv) * hidden;
    // Um fio tapa o céu do outro. Inteiro, o reflexo acinzentava o cabelo molhado.
    specular *= 1. - .85 * body.hair;
    // No contorno do corpo o raio rasante costuma bater no próprio corpo, e não no céu.
    let rim = pow(1. - nv, 3.);
    specular *= 1. - .6 * body.flesh * rim;
    // A penugem acende o contorno da pele, seja qual for a cor dela.
    specular += body.flesh * ambient * .05 * rim * hidden;
    if body.eye > .004 {
        // A lágrima cobre o olho inteiro e segue a curva dele, sem relevo.
        let round = clamp(dot(s.side, v), 0., 1.);
        let tear = mirrored(at.home, p, reflect(-v, s.side), .1) * (.025 + .975 * pow5(1. - round));
        specular = mix(specular, tear * smoothstep(.05, .6, open), body.eye);
    }

    var whole = vec3f(0.);
    if reach > 0. { whole = struck(body, v, frame.sun.xyz); }
    // Só o vidro separa o brilho, porque a transparência não o apaga.
    var shine = vec3f(0.);
    if s.kind == GLASS {
        shine = brdf(n, v, frame.sun.xyz, s.albedo * s.metalness, s.roughness, s.metalness);
    }
    diffuse += sun * (whole - shine) + local_lights(p, body, v, at, touch.g) + s.emission;
    specular += sun * shine;
    let air = air_to(p);
    return Lit(mix(diffuse, air.rgb, air.w), specular * (1. - air.w));
}

// Peça desenhada em código: a mesma conta da malha fixa.
fn craft_light(c: Craft) -> vec4f {
    return painted(Point(c.clip, c.world, c.normal, c.tint, c.metal, c.surface, c.world), true);
}
fn craft_glass(c: Craft) -> vec4f {
    return glazed(Point(c.clip, c.world, c.normal, c.tint, c.metal, c.surface, c.world));
}
