<p align="center">
  <img src="docs/icon.png" width="128" alt="">
</p>

<h1 align="center">Cosmos Engine</h1>

<p align="center">A realistic graphics engine in Rust, for games whose worlds are written in code.</p>

![A foundry yard on a rainy night: two flashlights on a brick wall, wooden crates, and the light mirrored in a puddle](docs/rain.jpg)

**You describe the world. It brings the light.**

Everything in this picture is drawn by one Rust file with fewer than 300 lines, [`courtyard.rs`](crates/render/examples/courtyard.rs). No model was imported.

## What you can do

| | |
| --- | --- |
| ![](docs/rain.jpg) | ![](docs/day.jpg) |
| **Make it rain.** Roofs keep the floor dry, the ground soaks and puddles mirror what is around them. | **Move the clock.** The sun, the moon, the clouds and the exposure follow the minute of the day. |

- **Light.** Sun and moon with four shadow maps, up to six flashlights and headlights with shadows, and indirect light that finds the rooms of your world by itself.
- **Materials.** 36 finishes, such as brick, asphalt, plaster, wood, sheet metal and glass, made from photos of real surfaces, with wear and dirt.
- **Worlds in code.** Draw with boxes, rods and bevels. A piece that repeats gets its own levels of detail, and small details fade with distance.
- **Models.** Skinning and culling on the graphics chip, levels of detail, textures that load by distance, glass, cutouts and wind.
- **Bodies.** Compressed clips, steps that follow the distance walked, layers, and feet and hands placed by inverse kinematics.
- **Image.** Its own temporal upscaler, or MetalFX on a Mac. Four quality levels that show the same scene, and modes for color blindness.
- **Physics.** Capsules that slide along boxes, and simple rigid bodies.
- **Checks for your world.** Turn on `checks`, and the tests of your game find faces that flicker, meshes that don't fit in memory and nights that aren't dark.

## Try it

You need [Rust](https://rustup.rs). The right version comes from `rust-toolchain.toml`.

```bash
cargo run --release --example courtyard -- rain.png rain  # a rainy night
cargo run --release --example courtyard -- day.png day    # a clear morning
```

No window opens. Each command saves a PNG.

## Use it in a game

Add it to the `Cargo.toml` of your game:

```toml
[dependencies]
cosmos_render = { git = "https://github.com/guimilreu/CosmosEngine" }
```

With a copy of the engine next to your games, use `path = "../CosmosEngine/crates/render"` instead, and every one of them gets what you change in it.

Your game gives it a `World` when it opens, its models through `Cast`, and a `Picture` for each frame:

```rust
renderer.begin(time);
renderer.arrange(picture, |engine| { /* where each model is */ });
renderer.draw_with(&camera, None, Panes::default(), |_, _, _| { /* your interface */ })?;
```

The engine doesn't know what a house, a person or a car is. Units are meters, with Y up and the front at −Z.

## Known limits

- It needs a graphics chip with BC textures, on macOS with Metal or Windows with DirectX 12. Linux, browsers and phones are not for it yet.
- It is developed on a Mac with Apple silicon. Windows has been used less.
- There is no editor, sound, network or scripting. Your game brings the rest.
- The API still changes without notice.
- Names in the code are in English, and its comments are in Portuguese.

## Development

| Folder | What's inside |
| --- | --- |
| `crates/render` | Everything you see: meshes, light, weather and the final image. |
| `crates/animation` | Skeletons, clips and inverse kinematics, without a graphics chip. |
| `crates/assets` | The `.pza` format, and `cosmos_convert`, which reads glTF, FBX and BVH. |
| `crates/physics` | Collision and movement, without a graphics chip. |
| `assets/surfaces` | The photos of the materials and the skies. |
| `scripts/make-icon.swift` | Draws the icon. |

```bash
cargo test --release --workspace
```

## License

The code is under the [MIT](LICENSE) license.

The surfaces and skies are from [Poly Haven](https://polyhaven.com) and [ambientCG](https://ambientcg.com), under CC0. Their authors are in [SOURCES.md](assets/surfaces/SOURCES.md).
