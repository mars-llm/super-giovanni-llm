# The 1985 Cartridge Challenge: Live Neural Level Generation in a 40 KiB NES ROM

*Play an unmodified 1985 40 KiB NES cartridge that invents endless stages in 0.96 seconds with zero multiplies — then read how a 9.32M-parameter network shrank to 1985 silicon.*

---

If you grew up near a 1980s television, you know the rhythm of an 8-bit side-scroller by heart: green warp pipes, floating `?` bonus blocks, brick staircases, and crisp pixel-exact jumps (*Super Mario Bros.*, © Nintendo, defined that template on a `40 KiB` cartridge in 1985).

I wanted to test one strict engineering question. Could an **unmodified 1985 Nintendo Entertainment System** — a `1.789773 MHz` 8-bit **[MOS 6502](https://en.wikipedia.org/wiki/MOS_Technology_6502)** CPU with **zero hardware multiply instruction**, **`2,048 bytes` of internal RAM**, and a **`40 KiB` `NROM-256` cartridge** — run a live neural network that invents endless, playable platformer stages while you play?

Here is the finished result first: unedited `256×240` framebuffers captured straight off the compiled **1985 `40 KiB` `NROM-256` cartridge** running live 6502 neural inference with zero multiplications, zero coprocessors, and zero pre-rendered stages.

[MEDIA: `docs/assets/fig11_nes6502_ppu_proof.png` — Fig. 01: Unedited cycle-accurate 256×240 Ricoh 2A03 + 2C02 PPU captures (Stages 1–4 from LFSR seed `$1985`) from the playable 1985 `40 KiB` NROM-256 cartridge (`32,749 / 32,762 B` PRG, `1,963 / 2,048 B` RAM, `0.961 s` background forge, `0` multiplies); Stage 3 shows live Neural Cyber-Twilight FX with Storm-Wyvern]

You can boot this exact compiled 1985 cartridge right above (or full-screen in the [1985 NES Launcher](https://mars-llm.github.io/super-giovanni-llm/nes/launcher/), or download the `.nes` file for Mesen or an EverDrive) — all code, training scripts, and ROM builders live in [mars-llm/super-giovanni-llm](https://github.com/mars-llm/super-giovanni-llm).

Reaching bare 1985 silicon did not happen in one jump. It took four deliberate milestones, where each intermediate tool solved one obstacle on the road to `40 KiB`:
1. **Abandoning pixels for NES-native tiles:** Replacing a 9.32M-parameter RGB image generator (`49,152` floats) with a 10-class discrete tile grid.
2. **Shrinking a synthetic Tile-VAE to cartridge scale:** Compressing weights from `3.60 MiB` FP32 down to `91.5 KiB` QAT-INT4 through bottleneck funnels, BatchNorm folding, and low-bit quantization.
3. **Proving live streaming and jump math in a `98.4 KiB` WebAssembly browser prototype:** Validating zero-dependency integer inference (`0.068 ms`) and a `0.1 ms` kinematic jump guardrail before writing a single line of 6502 assembly *(you can play this browser milestone live too!)*.
4. **Compiling weights directly into 3-cycle 6502 `ADC` opcodes:** Removing every multiply instruction and fitting the entire neural decoder, guardrail, game engine, bosses, AI Auto-Demo, and 4-channel audio inside `32,749 / 32,762 B` of 1985 PRG-ROM and `1,963 / 2,048 B` of stock RAM.

Everything shipped in this project is **100% original and synthetic**. I wrote the procedural training data generator, `16×16` pixel-art tiles, C99 WASM kernel, 6502 ROM compiler, and 4-channel chiptune engine from scratch — verifiable from empty folders in ~30 seconds.

---

## 1. Milestone 1: Why a Pixel-GAN Can Never Fit a 1985 Console

When engineers generate retro game levels with deep learning, the default reflex is treating levels as pictures (`64×256` RGB screenshots) and training a **[Generative Adversarial Network (GAN)](https://en.wikipedia.org/wiki/Generative_adversarial_network)**.

Before building my synthetic tile pipeline, I ran three local diagnostic tests on an Apple M4 laptop against classic 8-bit reference strips to measure how far pixel space could go. Those reference strips stayed strictly local and never entered the repository or final models.

| Run | Setup | Distinct Colors in Data | Training Time (M4) | Painter vs. Critic (`D / G`) | Top-50 Mean Reward |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Run 1** | Multi-biome baseline (`BOX` resize) | **341** | 37m 49s (60 ep.) | `0.284 / 1.672` *(critic won early)* | `0.815` |
| **Run 2** | Single biome (Overworld) + tuned learning rates | **341** | 1h 42m (150 ep.) | `0.343 / 1.485` | `0.866` |
| **Run 3** | **Hard `NEAREST` resize + local `PatchGAN` critic + refine block** | **11** | **1h 59m (150 ep.)** | **`1.098 / 0.722`** *(steady balance)* | **`0.905`** *(real strip avg: `0.880`)* |

Two quick fixes squeezed the best possible output out of pixel space: switching from `BOX` averaging to [nearest-neighbor interpolation](https://en.wikipedia.org/wiki/Nearest-neighbor_interpolation) restored 11 sharp colors from 341 muddy blends, and replacing a single global critic score with a 65-patch **PatchGAN** balanced training (`D: 1.098 / G: 0.722`).

Even then, pixel space was a dead end for a `40 KiB` console. A 9.32-million-parameter network spent two hours predicting `64 × 256 × 3 = 49,152` continuous color floats just to repaint repeating `16×16` bricks — and a PNG carries no solid-ground map, no collision grid, and no way to check if a jump is possible.

[MEDIA: `docs/assets/fig01_pixels_vs_tiles.png` — Fig. 02: Pixel Space (`49,152` RGB numbers, blurry edges, unplayable PNG) vs. NES-Native Tile Space (`448` discrete symbols, crisp `16×16` art, and exact collision boxes for free)]

A real 1985 console never stores pixels for a stage. It stores a compact **grid of discrete tile IDs** drawn from a tiny alphabet (`10` symbols: sky, ground, brick, `?` bonus block, staircase block, four pipe pieces, and coin). Moving from `49,152` RGB floats to discrete tile IDs cut training time by `~145×` and gave me exact collision geometry for free.

---

## 2. Milestone 2: Synthetic Levels & Compressing the Decoder to Cartridge Size

To train cleanly without copyrighted maps, I built a procedural generator that creates 100% original, jump-verified tilemaps from zero:
- **Public sample set (tracked in Git, `367.1 KB`):** 60 plain-text tilemaps, 240 preview strips, and one contact sheet.
- **Full training set (same script):** **180 original levels** sliced into **11,340 pairs of chunks sharing a 2-column seam** across easy, medium, and hard layouts.

[MEDIA: `docs/assets/public_dataset_preview.png` — Fig. 03: Four sample strips from my 100% original synthetic dataset (`data/giovanni_public/`), built from scratch with zero copyrighted maps or sprites]

### Tile-GAN Collapsed; Tile-VAE Trained in 49 Seconds

A tile-space GAN still collapsed on discrete one-hot grids (`D ≈ 0.04`). Switching to a Convolutional **[Variational Autoencoder (VAE)](https://en.wikipedia.org/wiki/Variational_autoencoder)** trained stably with [cross-entropy](https://en.wikipedia.org/wiki/Cross-entropy) loss in **49.3 seconds** on the same M4 laptop (`~145×` faster than the Pixel-GAN). Because the model predicts tile IDs rather than RGB pixels, rendering across **Overworld, Underground, Night, and Castle** is a pure `16×16` sprite lookup.

[MEDIA: `docs/assets/tile_vae_multibiome.png` — Fig. 04: Selected, pipe-repaired outputs from the trained tile decoder (seeds `101`, `204`, `318`, `427`) rendered across four 8-bit biomes through my procedural `16×16` sprite atlas]

### Shrinking 3.60 MiB Down to 91.5 KiB

To get anywhere near a 1985 cartridge budget, every layer had to earn its bytes. After training, I keep only the standalone **Conditioned Tile Decoder** (`169,794` parameters total).

[MEDIA: `docs/assets/fig02_neural_network_architecture.png` — Fig. 05: Layer-by-layer cutaway of the `169,794`-parameter decoder — from 3 compact inputs through the 64-unit bottleneck funnel and 4 progressive upsampling stages (`2×4 → 4×8 → 8×16 → 14×32`) into the `0.1 ms` reachability gate]

Three compression discoveries paved the way straight to 6502 hardware:
1. **A 64-unit bottleneck funnel (`368 → 64 → 768`):** Profiling an earlier `1.02 MiB` model showed **69% of all weights (`376k` parameters)** sitting inside one dense layer. Routing it through a 64-unit funnel cut dense weights **5×** without losing layout variety.
2. **BatchNorm folding + full-graph quantization (`456 KiB → 172 KiB`):** Inspecting the `456 KiB` INT8 [ONNX](https://onnx.ai/) export revealed that ONNX dynamic quantization had left all three `ConvTranspose2d` layers uncompressed in FP32 (`375 KiB`). Folding BatchNorm directly into the weights and quantizing all five layers to symmetric `int8` dropped the weights to **`172.0 KiB`**.
3. **4-bit Quantization-Aware Fine-Tuning (`172 KiB → 91.53 KiB`):** Running 45 epochs of QAT down to symmetric **4-bit `int4` (`-7..7`, two weights per byte)** on the four main layers and `int8` on the `3.75 KiB` tile head — with `uint8` ReLU activations matching round-to-nearest-even math — lifted accuracy back to `99.15%` (`99.51%` seam accuracy) and hit **`89,600 / 89,600` (`100.000%`) exact tile parity** vs. PyTorch QAT and scalar C99.

| Variant | Payload | Parity | Speed (`p50/p99`) | 1st-Try | Retry / FB *(1k)* | Broken Pipes | Unique |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `c48_fp32` (ONNX) | `3.60 MiB` *(model)* | `100.00%` *(FP32)* | `0.19 / 0.31 ms` *(ORT)* | `88.6%` | `47 / 67` | `0` | `93.4%` |
| `c32_int8` (ONNX) | `1.02 MiB` *(model)* | `99.78%` *(FP32)* | `0.11 / 0.18 ms` *(ORT)* | `93.3%` | `34 / 33` | `0` | `96.8%` |
| `c24_b64_int8` (ONNX) | `456 KiB` *(model)* | `99.73%` *(FP32)* | `0.05 / 0.06 ms` *(ORT)* | `89.9%` | `40 / 61` | `0` | `93.7%` |
| `c24_b64` INT8 (v1 μWASM) | `181.2 KiB` *(172 + 9.2)* | `99.77%` *(FP32)* | `0.19 / 0.25 ms` *(V8)* | `99.0%` *(BFS)* | `8 / 2` | `0` | `99.9%` |
| **`c24_b64` QAT-INT4 (v2 μWASM)** | **`98.4 KiB`** *(91.5 + 6.9)* | **`100.00%`** *(QAT & C99)* | **`0.068 / 0.20 ms`** *(V8)* | **`99.8%`** *(2-row BFS)* | **`2 / 0`** | **`0`** | **`100.0%`** |

[MEDIA: `docs/assets/fig05_pareto_frontier.png` — Fig. 06: Measured compression progression from 3.60 MiB FP32 ONNX down to 456 KiB ONNX, 181 KiB v1 INT8 Micro-WASM, and 98.4 KiB combined v2 QAT-INT4 Micro-WASM]

---

## 3. Milestone 3: Proving Live Streaming & Jump Math in a 98.4 KiB Browser Prototype

Before hand-assembling a 1985 6502 ROM, I needed a fast, zero-dependency proving ground to validate two core systems: **real-time seam-conditioned streaming** and **deterministic playability guarantees**.

Instead of shipping a `14.5 MiB` ONNX browser runtime, I wrote a bare-metal **C99 → [WebAssembly (WASM)](https://en.wikipedia.org/wiki/WebAssembly) SIMD128 kernel** ([`src/wasm/giovanni_decoder.c`](https://github.com/mars-llm/super-giovanni-llm/blob/main/src/wasm/giovanni_decoder.c), `6.87 KiB` code + `91.53 KiB` QAT-INT4 weights = **`98.40 KiB` total**, `128 KiB` linear RAM, `0` npm runtime dependencies, `0.068 ms` median inference in V8). Unpacking 32 `int4` weights per 16-byte SIMD load via `wasm_i32x4_dot_i16x8` and indexing only the 32 active tile IDs on the 2-column seam (instead of 320 dense floats) made inference **`152×` smaller** than ONNX Runtime Web and fast enough to run silently inside a background Web Worker.

[MEDIA: `docs/assets/fig00_live_horizon_concept.png` — Fig. 07: Live streaming concept proven in the browser milestone — a 98.4 KiB local WebAssembly neural engine invents each 32-tile chunk ahead of Pixel-Bot Giovanni across a 2-tile seam]

I turned this intermediate prototype into a complete playable browser game — complete with 4 biomes, 4-channel synthesized NES chiptunes, and a live **AI Level Forge** scope so you can watch each upcoming chunk materialize in real time. You can try the [Browser Prototype live here](https://mars-llm.github.io/super-giovanni-llm/play/).

[MEDIA: `docs/assets/endless_super_giovanni_live.png` — Fig. 08: Unedited live Chromium capture (`1440×900`) of the playable `98.4 KiB` Micro-WASM browser prototype (`2 ms` warm boot, `0.1 ms` canvas render) — Pixel-Bot Giovanni clears a green pipe in Chunk #1 while the Live AI Level Forge invents Chunk #3 below]

[MEDIA: `docs/assets/fig03_browser_streaming_pipeline.png` — Fig. 09: Two-thread zero-server architecture of the browser prototype, keeping 120 Hz gameplay isolated from the 98.4 KiB Micro-WASM Web Worker]

### Neural Nets for Style, Math for Guarantees

Playtesting the browser prototype exposed the one rule that makes endless neural platformers work on *any* hardware: a **90% playable** neural net still creates an impossible 5-tile wall or low head-bonk brick by Chunk 8.

Locking a `0.1 ms` deterministic guardrail directly to Giovanni's jump arc (`4.62`-tile / `74 px` continuous peak; `71 px` at 60 Hz) eliminated those impossible layouts completely: capping pipes at `<= 4` tiles, capping pits and sheer steps at `<= 3` tiles, enforcing solid takeoff and 2-tile landing pads around pipes, clearing head-bonk bricks over pits, and running a full-body 2-row **[Breadth-First Search](https://en.wikipedia.org/wiki/Breadth-first_search)** across the stitched seam.

[MEDIA: `docs/assets/fig04_jump_arc_kinematics.png` — Fig. 10: Field guide to Giovanni's 4.62-tile (`74 px`) jump arc and `0.1 ms` guardrail — clearing a 4-tile pipe, auto-trimming a raw 5-tile pipe, and clearing low head-bonk bricks across a 3-tile pit]

Across a reproducible **1,000-chunk marathon (`32,000` tiles, `999` seams)**, the `98.4 KiB` prototype reached **`99.8%` (`998 / 1,000`) first-try playability**, `2` retried, **`0` fallbacks**, **`0` broken pipes**, and **`100.0%` unique chunks** (`1,995 / 2,000` first-try and `0` fallbacks across 2,000 chunks). That proved the architecture was ready for real 1985 silicon.

---

## 4. The Target: Running Live Inside an Unmodified 1985 40 KiB NES Cartridge

With tile-space generation, low-bit QAT, sparse seam conditioning, and deterministic guardrails all proven in C99, I took everything down to the real target: an **unmodified 1985 Nintendo Entertainment System** (`1.789773 MHz` MOS 6502 / Ricoh 2A03, **`2,048 bytes` of internal RAM**, **`32,762 bytes` of usable PRG-ROM** + `8 KiB` CHR-ROM on a stock `NROM-256` Mapper 0 board, and **zero multiply instruction**).

Running standard matrix multiplication on a `1.79 MHz` 6502 would freeze the screen for tens of seconds. Four hardware-native design choices broke that wall:

1. **Compile weights straight into 3-cycle Zero-Page `ADC` opcodes (`0` multiplies):** Instead of treating weights as passive data in a loop, I trained a compact 5-layer decoder ([`nes/train_nes6502.py`](https://github.com/mars-llm/super-giovanni-llm/blob/main/nes/train_nes6502.py), `14×16` screen grids, balanced object weights for pipes, bricks, `?` blocks, and staircases) with exact locked-shift **`uint5 [0..31]` activations** and **ternary `{-1, 0, +1}` / 5-level `{-2..+2}` weights**, then compiled every non-zero weight in [`nes/build_nes6502_rom.py`](https://github.com/mars-llm/super-giovanni-llm/blob/main/nes/build_nes6502_rom.py) directly into a 2-byte Zero-Page `ADC` instruction executing in **3 CPU cycles** with **zero multiplications**. Zero weights emit zero bytes and burn zero cycles. `±2` weights fold through 1-byte `ASL A` shifts, and summing up to 8 `uint5` terms stays `<= 248 <= 255` with zero 8-bit overflow.
2. **Ping-pong neural buffers inside `2,048 B` of stock RAM:** Reusing two disjoint scratch buffers (`BUF_A` + `BUF_B` = `1,152 B` peak) while the active screen lives in `224 B` (`LIVE_MAP` at `$0100–$01DF`) packs the neural network, gameplay state, OAM sprite shadow, Zero Page, and stack into **`1,963 / 2,048 bytes` (`85 B` free)**.
3. **Preemptive VBlank multitasking (zero wait between screens):** The 60-Hz gameplay loop and 4-channel Ricoh 2A03 hardware audio execute inside VBlank NMI (`~5–10%` CPU). Meanwhile, the main thread continuously pre-forges Stage `N+1` in the background in **`0.961 seconds`** (`0.96–1.03 s` live during gameplay) — roughly `3×` faster than Giovanni crosses a screen. Reaching the right edge triggers an instant **2-frame (`~33 ms`) flip-screen stage swap** with unbroken chiptunes.
4. **Full 1985 game + 4-pass guardrail inside `32,749 / 32,762 B` PRG-ROM:** Packing `FC1` and five cold `D0` taps in 2-bit ternary leaves room for a 4-pass 6502 pipe/pit/chimney guardrail (`0` broken pipes, `0` cages), 5 animated Pixel-Bot poses, stage-paced regular enemies, neural-driven Super-Enemies (`Mecha-King Shroom` & `Storm-Wyvern` with 2C02 weather FX), a pit-safe 6502 `AI AUTO-DEMO` (`0` pit deaths and `0` Game Overs across 25 continuous stages), a live `START` Pause Neural Network Schematic on Nametable 1, and a riveted `GAME OVER` screen — with **13 bytes to spare** before the 6502 hardware vectors.

[MEDIA: `docs/assets/super_giovanni_1985_6502_live.gif` — Live 20 FPS cycle-accurate capture of the compiled 1985 `40 KiB` NROM-256 cartridge: Title Banner, `1P PLAY`, Stage 3 Neural Cyber-Twilight FX with Storm-Wyvern, and `SELECT` 6502 AI Auto-Demo running inside `1,963 / 2,048 B` stock RAM with zero multiplications]

*(Verification disclosure: the compiled iNES 1.0 ROM is verified from cold randomized power-on reset inside my cycle-accurate Ricoh 2A03 + 2C02 PPU emulator — `100.000%` raw and repaired bit parity, `12/12` cold boots, `6/6` live soft resets, `50/50` unique endless stages, `0` uninitialized RAM reads, `0` mid-frame PPU writes, `0` decayed 2C02G OAM enables. It is ready for Mesen or an EverDrive N8 and has not yet been filmed on a physical NES-001 PCB.)*

You can boot the exact `40 KiB` 1985 cartridge right above or full-screen in my `27.9 KiB` cycle-accurate WASM emulator at the [1985 NES 6502 Launcher](https://mars-llm.github.io/super-giovanni-llm/nes/launcher/) *(for comparison, you can also switch to the optional faster **1986 `128 KiB` `UNROM-128`** alternative via [`?rom=unrom`](https://mars-llm.github.io/super-giovanni-llm/nes/launcher/?rom=unrom) — it unrolls all conv layers across 8 banks to forge in `0.681 s`)*.

---

## 5. Reproduce Everything From Zero in ~30 Seconds

Every synthetic dataset, neural checkpoint, WASM binary, and `.nes` cartridge in the repository is reproducible from empty folders via one 7-stage verification script ([`scripts/verify_from_scratch.sh`](https://github.com/mars-llm/super-giovanni-llm/blob/main/scripts/verify_from_scratch.sh), documented in the GitHub README):

1. Runs Python smoke, validator, QAT BatchNorm-fold, and Python↔TypeScript tile-vocabulary contract tests.
2. Generates fresh synthetic levels from zero and runs smoke training across Pixel-DCGAN, Tile-VAE, and Conditioned Tile-VAE with live PyTorch↔ONNX parity checks (`max_abs_err < 1e-4`).
3. Builds the `382.3 KiB` browser prototype, stages the unified GitHub Pages Hub, and runs a 200-chunk marathon on the shipped `98.4 KiB` Micro-WASM kernel.
4. Compiles both C99 kernels under `-Wall -Wextra -Werror`, deterministically rebuilds and bit-compares the shipped 1985 `.nes` cartridge (`100.000%` match), and runs the strict 6502 hardware compliance suite.

### Three Lessons Worth Keeping

1. **Fix the representation before scaling the model.** Moving from `49,152` RGB floats to discrete NES tile IDs delivered a `~145×` training speedup, pixel-exact art, and collision geometry for free.
2. **Treat weights as code when silicon is tight.** Bottleneck funnels, BatchNorm folding, low-bit QAT, and compiling sparse ternary weights straight into 3-cycle Zero-Page `ADC` opcodes shrank a 9.32M-parameter experiment into a `40 KiB` 1985 cartridge with zero multiplications.
3. **Pair tiny neural nets with deterministic physics guardrails.** Let the neural network invent variety, and let fast jump-arc math guarantee every single screen is solvable — whether running in WebAssembly (`0.068 ms`) or on a `1.79 MHz` 6502 (`0.961 s`).

---

### Play, Download & Inspect Source

- **Live 1985 NES Demo & Full Article (GitHub Pages):** [mars-llm.github.io/super-giovanni-llm](https://mars-llm.github.io/super-giovanni-llm/)
- **Full-Screen 1985 `40 KiB` NES Launcher + `.nes` Download:** [mars-llm.github.io/super-giovanni-llm/nes/launcher/](https://mars-llm.github.io/super-giovanni-llm/nes/launcher/) *(faster `128 KiB` 1986 UNROM alternative: [`?rom=unrom`](https://mars-llm.github.io/super-giovanni-llm/nes/launcher/?rom=unrom))*
- **Intermediate Milestone — `98.4 KiB` Micro-WASM Browser Prototype:** [mars-llm.github.io/super-giovanni-llm/play/](https://mars-llm.github.io/super-giovanni-llm/play/)
- **GitHub Repository & All Sources (MIT):** [github.com/mars-llm/super-giovanni-llm](https://github.com/mars-llm/super-giovanni-llm) ([6502 ROM compiler](https://github.com/mars-llm/super-giovanni-llm/blob/main/nes/build_nes6502_rom.py) · [6502 QAT trainer](https://github.com/mars-llm/super-giovanni-llm/blob/main/nes/train_nes6502.py) · [C99 WASM kernel](https://github.com/mars-llm/super-giovanni-llm/blob/main/src/wasm/giovanni_decoder.c) · [30-second verification script](https://github.com/mars-llm/super-giovanni-llm/blob/main/scripts/verify_from_scratch.sh))

*(Classic platformer inspiration references to Super Mario Bros. and NES are © Nintendo. All shipped Super Giovanni code, procedural levels, 16×16 sprites, C99 WASM kernel, NES ROMs, and neural weights are 100% original.)*
