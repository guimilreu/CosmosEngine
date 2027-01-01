# Cosmos Engine

Engine gráfica em Rust com wgpu, usada por mais de um jogo. Quem usa são os jogos, que moram em outras pastas e dependem dela por caminho.

- Nada de um jogo entra aqui: nem nome, nem posição, nem modelo. O que um jogo precisa dizer entra por `World`, `Cast` ou `Picture`, e as conferências de mundo ficam em `checks`, para cada um rodar com a própria malha.
- Mudou a engine, rode os testes dela e os de cada jogo que a usa: `cargo test --release --workspace`.
- `light.wgsl` é a luz da malha parada e compila junto com `engine/lit.wgsl`, a dos modelos. A tabela `MATERIALS` anda com as camadas de `assets/surfaces`.
- Toda subdivisão de malha tem limite de cortes e recusa valor não finito.
- Nomes, README e commits em inglês; comentário em pt-BR, só com o porquê.
- Metros, Y para cima, frente em −Z.
