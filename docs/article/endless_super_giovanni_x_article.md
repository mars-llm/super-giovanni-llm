# The 1985 Cartridge Challenge: Live Neural Level Generation in a 40 KiB NES ROM

*Play a 40 KiB 1985 NROM-256 cartridge that forges endless stages in 0.79 s with zero multiplies — from a 6.52M Pixel-GAN to a 34k 6502 tile decoder.*

---

If you grew up near a 1980s television, you know the rhythm of an 8-bit side-scroller by heart: green warp pipes, floating `?` bonus blocks, brick staircases, and crisp pixel-exact jumps (*Super Mario Bros.*, © Nintendo, defined that template on a `40 KiB` cartridge in 1985).

I wanted to test one strict engineering question. Could an **unmodified 1985 Nintendo Entertainment System** — a `1.789773 MHz` 8-bit **[MOS 6502](https://en.wikipedia.org/wiki/MOS_Technology_6502)** CPU with **zero hardware multiply instruction**, **`2,048 bytes` of internal RAM**, and a **`40 KiB` `NROM-256` cartridge** — run a live neural network that generates endless, playable platformer stages while you play? *(Note: despite `llm` in the repository URL, this project uses compact convolutional Tile-VAEs and quantized neural decoders — not a Large Language Model.)*

Here is the finished result first: four `256×240` framebuffers captured from the project's 2A03/2C02 emulator running the compiled **1985 `40 KiB` `NROM-256` cartridge** with zero multiplications, zero coprocessors, and zero pre-rendered stages.

[MEDIA: `docs/assets/fig11_nes6502_ppu_proof.png` — Fig. 01: Four 256×240 framebuffers captured from the project's 2A03/2C02 emulator running the compiled 1985 `40 KiB` NROM-256 cartridge (`32,739 / 32,762 B` PRG, `1,970 / 2,048 B` reserved RAM, `0.735 s` raw 6502 compute / `0.786 s` live background forge in Mesen 2, `0` multiplies); Stage 3 shows live Neural Cyber-Twilight FX with Mecha-King Shroom]

You can boot this exact compiled 1985 cartridge right above (or full-screen in the [1985 NES Launcher](https://mars-llm.github.io/super-giovanni-llm/nes/launcher/), or download the `.nes` file for Mesen or an EverDrive) — all code, training scripts, and ROM builders live in [mars-llm/super-giovanni-llm](https://github.com/mars-llm/super-giovanni-llm).

Reaching bare 1985 silicon did not happen in one jump. It took four deliberate milestones, where each intermediate tool solved one obstacle on the road to `40 KiB`:
1. **Abandoning pixels for NES-native tiles:** Replacing a `6.52M`-parameter RGB image generator (`9.32M` total with critic, predicting `49,152` color floats) with a 10-class discrete tile grid.
2. **Compressing a synthetic Tile-VAE to cartridge scale:** Shrinking from a `3.60 MiB` `c48` FP32 baseline to a purpose-built `169,794`-parameter `c24_b64` conditioned tile decoder (`663 KiB` FP32 → `91.5 KiB` QAT-INT4) through bottleneck funnels, BatchNorm folding, and low-bit quantization.
3. **Proving live streaming and jump math in a `101.33 KiB` WebAssembly browser prototype:** Testing INT4 weights with integer dot products and floating-point scaling (`0.062 ms` median) and a `0.1 ms` kinematic jump guardrail before writing a single line of 6502 assembly *(you can play this browser milestone live too!)*.
4. **Training a `34,126`-parameter 6502 decoder (`12,005` active weights):** Weight-sharing `2×2` NES metatile pipe templates directly inside the final convolution, removing every multiply instruction, compiling the hot outer layers (`76.4%` of non-zero ops) into 3-cycle Zero-Page `ADC`/`SBC` opcodes with shiftless quarter-bias argmax, and fitting the decoder, guardrail, game engine, Power Core & 1-UP Core `?`-block pickups, varied clouds/props/tile skins, authentic `TOP SCORE` tracking, bosses, AI Auto-Demo, and 4-channel audio inside `32,739 / 32,762 B` of 1985 PRG-ROM and `1,970 / 2,048 B` of stock RAM including the stack reservation (`78 B` free).

Everything shipped in this project is **100% original and synthetic**. I wrote the procedural training data generator, `16×16` pixel-art tiles, C99 WASM kernel, 6502 ROM compiler, and 4-channel chiptune engine from scratch — backed by a ~35–40 second verification script that runs throwaway smoke training from empty folders and rebuilds both `.nes` ROMs bit-for-bit from tracked QAT weight files (full from-zero training scripts included).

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

Even then, pixel space was a dead end for a `40 KiB` console. A `6.52M`-parameter generator (`9.32M` total with its `2.79M` discriminator) spent two hours predicting `64 × 256 × 3 = 49,152` continuous color floats just to repaint repeating `16×16` bricks — and a PNG carries no solid-ground map, no collision grid, and no way to check if a jump is possible.

[MEDIA: `docs/assets/fig01_pixels_vs_tiles.png` — Fig. 02: Pixel Space (`49,152` RGB numbers, blurry edges, unplayable PNG) vs. NES-Native Tile Space (`448` discrete symbols, crisp `16×16` art, and exact collision boxes for free)]

A real 1985 console never stores pixels for a stage. It stores a compact **grid of discrete tile IDs** drawn from a tiny alphabet (`10` symbols: sky, ground, brick, `?` bonus block, staircase block, four pipe pieces, and coin). Moving from `49,152` RGB floats to discrete tile IDs made training dramatically faster (minutes or seconds instead of hours) and gave me exact collision geometry for free.

---

## 2. Milestone 2: Synthetic Levels & Compressing the Decoder to Cartridge Size

To train cleanly without copyrighted maps, I built a procedural generator that creates 100% original, jump-verified tilemaps from zero:
- **Public sample set (tracked in Git, `367.1 KB`):** 60 plain-text tilemaps, 240 preview strips, and one contact sheet.
- **Full training set (same script):** **180 original levels** sliced into **11,340 pairs of chunks sharing a 2-column seam** across easy, medium, and hard layouts.

[MEDIA: `docs/assets/public_dataset_preview.png` — Fig. 03: Four sample strips from my 100% original synthetic dataset (`data/giovanni_public/`), built from scratch with zero copyrighted maps or sprites]

### Why I Chose a Tile-VAE Over a Tile-GAN

Prior work showed that GANs *can* learn discrete one-hot Mario tile grids when carefully tuned (notably [Volz et al., GECCO 2018](https://arxiv.org/abs/1805.00728), which trained a WGAN on one-hot tile chunks). In my own experiments, a quick tile-space GAN collapsed early (`D ≈ 0.04`), whereas a Convolutional **[Variational Autoencoder (VAE)](https://en.wikipedia.org/wiki/Variational_autoencoder)** trained stably with [cross-entropy](https://en.wikipedia.org/wiki/Cross-entropy) loss in **49.3 seconds** (60 epochs on M4, vs. ~2 hours for the 150-epoch RGB Pixel-GAN) with zero adversarial tuning. Because the model predicts tile IDs rather than RGB pixels, rendering across **Overworld, Underground, Night, and Castle** is a pure `16×16` sprite lookup.

[MEDIA: `docs/assets/tile_vae_multibiome.png` — Fig. 04: Selected, pipe-repaired outputs from the trained tile decoder (seeds `101`, `204`, `318`, `427`) rendered across four 8-bit biomes through my procedural `16×16` sprite atlas]

### Compressing the Decoder & Testing Against a Random Noise Baseline

To get anywhere near a 1985 cartridge budget, every layer had to earn its bytes. After training, I keep only the standalone **Conditioned Tile Decoder** (`169,794` parameters total).

[MEDIA: `docs/assets/fig02_neural_network_architecture.png` — Fig. 05: Layer-by-layer cutaway of the `169,794`-parameter decoder — from 3 compact inputs through the 64-unit bottleneck funnel and 4 progressive upsampling stages (`2×4 → 4×8 → 8×16 → 14×32`) into the `0.1 ms` reachability gate]

Three compression discoveries paved the way straight to 6502 hardware:
1. **A 64-unit bottleneck funnel (`368 → 64 → 768`):** Profiling an earlier `1.02 MiB` model showed **69% of all weights (`376k` parameters)** sitting inside one dense layer. Routing it through a 64-unit funnel cut dense weights **5×** without losing layout variety.
2. **BatchNorm folding + full-graph quantization (`456 KiB → 172 KiB`):** Inspecting the `456 KiB` INT8 [ONNX](https://onnx.ai/) export revealed that ONNX dynamic quantization had left all three `ConvTranspose2d` layers uncompressed in FP32 (`375 KiB`). Folding BatchNorm directly into the weights and quantizing all five layers to symmetric `int8` dropped the weights to **`172.0 KiB`**.
3. **4-bit Quantization-Aware Fine-Tuning (`172 KiB → 91.53 KiB`):** Running 45 epochs of QAT down to symmetric **4-bit `int4` (`-7..7`, two weights per byte)** on the four main layers and `int8` on the `3.75 KiB` tile head — with `uint8` ReLU activations matching round-to-nearest-even math — lifted accuracy back to `99.15%` (`99.51%` seam accuracy) and hit **`89,600 / 89,600` (`100.000%`) exact tile parity** vs. PyTorch QAT and scalar C99.

Playability *after* repair is not enough on its own: a strong repair pass can make even random noise mostly solvable. To separate learned structure from rule-based repair fairly, [`src/benchmark_baselines.py`](https://github.com/mars-llm/super-giovanni-llm/blob/main/src/benchmark_baselines.py) evaluates every shipped model and a **row-wise training-frequency noise baseline** under the **exact same current validator**, reporting both raw (zero-repair) and repaired metrics:

| Generator *(Same Validator)* | Payload | Raw Playable | Repaired Playable | Tiles Untouched *(Scr Edit)* | Raw Valid Pipes | Raw `2×2` Corpus |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Row-Wise Noise (`14×32`, 1k) | `0 B` | `81.8%` | `96.4%` | `98.16%` *(99.5%)* | `0.1%` | `79.3%` |
| `456 KiB` INT8 ONNX (`14×32`, 1k) | `456 KiB` *(+14.5 MiB ORT)* | `91.4%` | `99.1%` | `99.00%` *(75.9%)* | `70.0%` | `93.5%` |
| **`101.33 KiB` QAT-INT4 μWASM (`14×32`, 1k)** | **`101.33 KiB`** *(zero deps)* | **`90.6%`** | **`99.3%`** | **`98.91%`** *(79.3%)* | **`72.4%`** | **`93.0%`** |
| Row-Wise Noise (`14×16`, 400) | `0 B` | `93.8%` | `96.2%` | `97.98%` *(99.8%)* | `0.0%` | `79.4%` |
| **1985 `40 KiB` NROM-256 (`14×16`, 400)** | **`32.0 KiB`** *(whole ROM)* | **`93.0%`** | **`97.2%`** *(`99.8%` NES)* | **`99.25%`** *(51.2%)* | **`59.2%`** | **`91.5%`** |
| **1986 `128 KiB` UNROM-128 (`14×16`, 400)** | **`128 KiB`** *(whole ROM)* | **`92.2%`** | **`96.0%`** *(`100%` NES)* | **`99.55%`** *(44.2%)* | **`55.0%`** | **`94.3%`** |
| Procedural Corpus (`14×16`, 1,980) | — | `99.2%` | `99.1%` *(`99.6%` NES)* | `99.15%` *(61.5%)* | `94.3%` | `100.0%` |

Playability alone does not separate a neural decoder from noise: because rows 12–13 are `94.3%` solid floor, even row-wise random noise is `81.8%`–`93.8%` raw playable. Learned spatial structure shows up in multi-tile geometry: noise scores **`0.0%`–`0.1%`** raw paired pipes (`8.0%` zero-broken-pipe screens), **`79.3%`–`79.4%`** `2×2` corpus match, and **`0.2%`–`0.5%`** zero-edit raw screens, whereas the `101.33 KiB` Micro-WASM decoder hits **`72.4%`** raw paired pipes and **`93.0%`** `2×2` match — matching the `456 KiB` ONNX reference at `4.5×` smaller model size and zero runtime dependencies.

[MEDIA: `docs/assets/fig05_pareto_frontier.png` — Fig. 06: Measured compression progression from 3.60 MiB FP32 ONNX down to 456 KiB ONNX, 181 KiB v1 INT8 Micro-WASM, and 101.33 KiB combined v2 QAT-INT4 Micro-WASM]

---

## 3. Milestone 3: Proving Live Streaming & Jump Math in a 101.33 KiB Browser Prototype

Before hand-assembling a 1985 6502 ROM, I needed a fast, zero-dependency proving ground to validate two core systems: **real-time seam-conditioned streaming** and **deterministic playability checks**.

Instead of shipping a `14.5 MiB` ONNX browser runtime, I wrote a bare-metal **C99 → [WebAssembly (WASM)](https://en.wikipedia.org/wiki/WebAssembly) SIMD128 kernel** ([`src/wasm/giovanni_decoder.c`](https://github.com/mars-llm/super-giovanni-llm/blob/main/src/wasm/giovanni_decoder.c), `9.80 KiB` paired-pixel SIMD code + `91.53 KiB` QAT-INT4 weights = **`101.33 KiB` total**, `128 KiB` linear RAM, `0` npm runtime dependencies, **`0.062 ms` median inference** in V8). Pre-extending activations once per layer, pairing same-parity columns to halve weight unpacks via `wasm_i32x4_dot_i16x8`, and indexing only the 32 active tile IDs on the 2-column seam made the runtime payload **`~145×` smaller** than ONNX Runtime Web (`14.5 MiB`) and fast enough to run inside a background Web Worker.

[MEDIA: `docs/assets/fig00_live_horizon_concept.png` — Fig. 07: Live streaming concept proven in the browser milestone — a 101.33 KiB local WebAssembly neural engine invents each 32-tile chunk ahead of Pixel-Bot Giovanni across a 2-tile seam]

I turned this prototype into a playable browser game with four biomes. I reuse four canvases and vary the clouds and horizon props. The `?` blocks can drop a Power Core shield or a 1-UP Core. The game plays four channels of synthesized audio. You can watch the **AI Level Forge** draw the next chunk as you play. You can try the [Browser Prototype live here](https://mars-llm.github.io/super-giovanni-llm/play/).

[MEDIA: `docs/assets/endless_super_giovanni_live.png` — Fig. 08: Framed showcase illustration composited from a live Chromium capture of the playable `101.33 KiB` Micro-WASM browser prototype (`6 ms` warm cache boot, `0.3 ms` cached canvas render) — Pixel-Bot Giovanni clears a green pipe in Chunk #1 while the Live AI Level Forge invents Chunk #3 below]

[MEDIA: `docs/assets/fig03_browser_streaming_pipeline.png` — Fig. 09: Two-thread zero-server architecture of the browser prototype, keeping 120 Hz gameplay isolated from the 101.33 KiB Micro-WASM Web Worker]

### Neural Nets for Style, Math for Guarantees

Playtesting the browser prototype exposed the one rule that makes endless neural platformers work on *any* hardware: a **90% playable** neural net still creates an impossible 5-tile wall or low head-bonk brick by Chunk 8.

Locking a `0.1 ms` deterministic guardrail directly to Giovanni's jump arc (`4.62`-tile / `74 px` continuous peak; `71 px` at 60 Hz) catches those failing seams before they reach the screen: capping pipes at `<= 4` tiles, capping pits and sheer steps at `<= 3` tiles, enforcing solid takeoff and 2-tile landing pads around pipes, clearing head-bonk bricks over pits, and running a full-body 2-row **[Breadth-First Search](https://en.wikipedia.org/wiki/Breadth-first_search)** across the full stitched chunk pair (`prevChunk + nextChunk`).

[MEDIA: `docs/assets/fig04_jump_arc_kinematics.png` — Fig. 10: Field guide to Giovanni's 4.62-tile (`74 px`) jump arc and `0.1 ms` guardrail — clearing a 4-tile pipe, auto-trimming a raw 5-tile pipe, and clearing low head-bonk bricks across a 3-tile pit]

Across a reproducible **1,000-chunk marathon (`448,000` tiles, `999` seams)**, **`98.91%` of all tiles** (`95.88%` of non-sky tiles) come untouched straight from the `169,794`-parameter QAT-INT4 decoder; the guardrail edits only **`1.09%` of tiles**, lifting raw zero-repair playability from **`90.6%` (`906 / 1,000`)** to **`99.3%` first-try playability** under the strict full-body stitched validator, **`0` fallbacks**, **`0` broken pipes**, and **`100.0%` unique chunks**. That proved the architecture was ready for real 1985 silicon.

---

## 4. The Target: Running Live Inside an Unmodified 1985 40 KiB NES Cartridge

With tile-space generation, low-bit QAT, sparse seam conditioning, and deterministic guardrails all proven in C99, I took everything down to the real target: an **unmodified 1985 Nintendo Entertainment System** (`1.789773 MHz` MOS 6502 / Ricoh 2A03, **`2,048 bytes` of internal RAM**, **`32,762 bytes` of usable PRG-ROM** + `8 KiB` CHR-ROM on a stock `NROM-256` Mapper 0 board, and **zero multiply instruction**).

Running standard matrix multiplication on a `1.79 MHz` 6502 would freeze the screen for tens of seconds. Four hardware-native design choices broke that wall:

1. **Weight-tied metatile head + hot layers compiled into 3-cycle `ADC` opcodes (`0` multiplies):** I trained a separate 5-layer decoder from scratch ([`nes/train_nes6502.py`](https://github.com/mars-llm/super-giovanni-llm/blob/main/nes/train_nes6502.py), `34,126` parameters — `12,005` active non-zero weights after `64.6%` sparsity pruning — outputting `14×16` screen grids on repair-aligned targets) using locked-shift **`uint5 [0..31]` activations** and **ternary `{-1, 0, +1}` / 5-level `{-2..+2}` weights**. Tying `<`/`>` and `[`/`]` symmetrically inside the `stride=2` `d2` kernel (matching `2×2` NES metatiles) eliminated wrong-parity pipe stubs across all 400 test screens (`0/400`) and lifted raw zero-edit screens to **`48.8%`** (`55.8%` on UNROM). [`nes/build_nes6502_rom.py`](https://github.com/mars-llm/super-giovanni-llm/blob/main/nes/build_nes6502_rom.py) compiles `D1` and `D2` (`2,796 / 12,005` = `23.3%` of active weights, **`76.4%` of runtime non-zero ops**) into unrolled 2-byte Zero-Page `ADC`/`SBC` opcodes (`3` cycles each; zero weights emit nothing) with shiftless quarter-bias `D2` argmax and specialized `sh=3/4/5` bit-shifts, while inner layers (`FC0`, unrolled 4-pair 2-bit `FC1`, `D0` — `23.6%` of ops) run as compact multiply-free tables.
2. **RAM and stack use.** I use two scratch buffers (1,152 B) and a 224 B active map at `$0100–$01DF`. Both ROMs reserve 32 B for the stack at `$01E0–$01FF`. That brings the allocation to 1,970 B and leaves 78 B free. The reset code sets SP to `$FF`. The strict test recorded `$EA` on NROM and `$ED` on UNROM. The stack used 21 B and 18 B. Those depths give totals of 1,959 B and 1,956 B, respectively.
3. **Preemptive background forging + timing-seeded runs (zero wait between screens):** Pure 6502 neural inference averages **`0.735 seconds`** (`1,314,948.44` cycles per screen over 100 screens at `1.789773 MHz`, `min 0.733 s` / `max 0.737 s`). During live 60-FPS gameplay in Mesen 2, VBlank NMI runs physics, PPU updates, and 4-channel Ricoh 2A03 audio (`~6%` CPU overhead), while the main thread finishes forging Stage `N+1` in **`0.786 s` mean wall-clock** (`1,406,301` cycles) — **`2.4×` faster than walking** across a screen (`~1.87 s` at `2 px/frame`) and **`1.6×` faster than full-speed sprinting** (`~1.24 s` at `3 px/frame`). Cold power-on pre-forges Stage 1 from `$1985` on the Title Screen, then XORs your 1/60 s `START` frame counter into the 16-bit Galois LFSR (`| 1` nonzero guard) so every human session explores a distinct branch of the 65,535-seed sequence. Crossing the right edge triggers an instant **2-frame (`~33 ms`) flip-screen stage swap** with unbroken chiptunes.
4. **Neural geometry first, `0.75%` guardrail second (`32,739 / 32,762 B` PRG-ROM):** Across 400 chained 1985 `NROM-256` screens (`89,600` tiles, exact 16-bit Galois LFSR `Z_LUT_8` draws, `98.5%` unique), **`99.25%` of all tiles come untouched straight from the 6502 neural decoder**, **`48.8%` of entire screens require zero edits** (vs. `0.2%` for row-wise noise), **`72.0%`** of raw screens have zero broken pipes (vs. `8.0%` noise), raw paired-pipe precision is **`59.2%`** (vs. `0.0%` noise), and raw `2×2` corpus match is **`91.5%`** (vs. `79.4%` noise; `94.3%` on UNROM). The 4-pass 6502 guardrail edits only **`0.75%` of tiles** (~`1.7` tiles per screen), achieving `0` broken pipes and `99.8%` NES-physics reachability across all 400 screens (`100.0%` on UNROM). Alongside the neural engine sit 5 animated Pixel-Bot poses, 3 cloud shapes + 3 horizon props + weathered tile skins, Power Core shield & 1-UP Core `?`-block pickups, stage-paced enemies, neural-driven Super-Enemies (`Mecha-King Shroom` & `Storm-Wyvern` with 2C02 weather FX), a reactive 6502 `AI AUTO-DEMO` (`29/40` varied start timings clear 25 continuous stages on NROM / `24/40` on UNROM, `0` stuck runs), a live `START` Pause Neural Network Schematic on Nametable 1, authentic session `TOP SCORE` tracking (plus browser launcher `localStorage`), and a riveted `GAME OVER` screen.

*(Why train a neural net when the synthetic data came from a procedural script? Porting that procedural generator directly to 6502 would be smaller and simpler — the engineering question here was specifically whether a learned, data-trained neural decoder can run live inside 1985 `40 KiB` / `2 KiB` RAM limits at all.)*

[MEDIA: `docs/assets/super_giovanni_1985_6502_live.gif` — Live 20 FPS real-time capture of the compiled 1985 `40 KiB` NROM-256 cartridge: Title Banner with `TOP SCORE`, `1P PLAY` with varied clouds/props/tiles, Stage 3 Neural Cyber-Twilight FX with Mecha-King Shroom, and `SELECT` 6502 AI Auto-Demo running inside `1,970 / 2,048 B` stock RAM with zero multiplications]

*(Verification: both iNES 1.0 ROMs pass headless dot-accurate **Mesen 2** verification (`10/10` unique stages reached, `spr_ovf=0`, `0.786 s` / `0.603 s` frame-sampled live BG forge, `224/224` = `100.000%` Stage 1 bit parity vs. Python) plus our strict 6502 cold-boot/soft-reset/timing-entropy suite. Full metrics, per-pass edit tables, and reproduction commands live in [`docs/VERIFICATION.md`](https://github.com/mars-llm/super-giovanni-llm/blob/main/docs/VERIFICATION.md); physical NES-001 + EverDrive filming is still open.)*

You can boot the exact `40 KiB` 1985 cartridge right above or full-screen in my `27.9 KiB` WASM emulator at the [1985 NES 6502 Launcher](https://mars-llm.github.io/super-giovanni-llm/nes/launcher/) *(for comparison, switch to the faster **1986 `128 KiB` `UNROM-128`** alternative via [`?rom=unrom`](https://mars-llm.github.io/super-giovanni-llm/nes/launcher/?rom=unrom) — it unrolls `FC0_ZD`, `FC1`, and `D0` too across 8 banks to forge in `0.568 s` raw (`1,016,921.29` cycles per screen over 100 screens) / `0.603 s` live BG with `55.8%` zero-edit raw screens and `100.0%` unique screens)*.

---

## 5. Verify Bit-Exact ROM Rebuilds & Smoke Training in ~35–40 Seconds

Full from-zero training scripts for every model are included in the repository (`~2 h` for the 150-epoch diagnostic Pixel-GAN, `~50 s` for the 60-epoch Tile-VAE, and `~13.8 min` to retrain both 110-epoch 6502 QAT checkpoints from scratch; see [`docs/VERIFICATION.md`](https://github.com/mars-llm/super-giovanni-llm/blob/main/docs/VERIFICATION.md) for every formal verification metric and Mesen 2 proof). For fast independent verification, one 7-stage script ([`scripts/verify_from_scratch.sh`](https://github.com/mars-llm/super-giovanni-llm/blob/main/scripts/verify_from_scratch.sh), documented in the GitHub README) completes in ~35–40 seconds across four groups of checks:

1. Runs Python smoke, validator, QAT BatchNorm-fold, and Python↔TypeScript tile-vocabulary contract tests.
2. Generates fresh synthetic levels from zero and runs fast throwaway smoke training across Pixel-DCGAN, Tile-VAE, and Conditioned Tile-VAE with live PyTorch↔ONNX parity checks (`max_abs_err < 1e-4`).
3. Builds the browser prototype, stages the unified GitHub Pages site, and runs a 200-chunk marathon on the shipped `101.33 KiB` Micro-WASM kernel.
4. Compiles both C99 kernels under `-Wall -Wextra -Werror`, deterministically rebuilds and bit-compares both shipped `.nes` cartridges from the tracked QAT weight files (`100.000%` match), and runs the strict 6502 hardware compliance suite (including `START`-timing LFSR entropy).

### Three Lessons Worth Keeping

1. **Fix the representation before scaling the model.** Moving from `49,152` RGB floats to discrete NES tile IDs turned hours of blurry image training into sub-minute tile-space training with exact collision geometry for free.
2. **Treat hot weights as code — and bake hardware geometry into the weights.** Replacing a `6.52M`-parameter RGB generator with a `34,126`-parameter (`12,005` active weights) metatile-symmetric tile decoder — compiling its hot outer layers (`76.4%` of runtime ops) into 3-cycle Zero-Page `ADC` opcodes with shiftless quarter-bias argmax and keeping inner layers as compact zero-multiply tables — fit `0.735 s` mean raw / `0.786 s` live background neural generation inside a `40 KiB` 1985 cartridge.
3. **Measure multi-tile structure against a noise baseline before trusting playability scores.** Because 94% of floor rows are solid, even row-wise noise is `81.8%`–`93.8%` raw playable. Separating learned layout geometry from repair requires tracking zero-edit raw screens (`48.8%` NROM / `55.8%` UNROM vs. `0.2%` noise), raw paired-pipe precision (`59.2%` NROM / `55.0%` UNROM / `72.4%` μWASM vs. `0.0%`–`0.1%` noise), and raw `2×2` corpus match (`91.5%`–`94.3%` vs. `79.3%`–`79.4%` noise).

---

### Play, Download & Inspect Source

- **Live 1985 NES Demo & Full Article (GitHub Pages):** [mars-llm.github.io/super-giovanni-llm](https://mars-llm.github.io/super-giovanni-llm/)
- **Launch Thread on X:** [x.com/Marsmensch/status/2137197217911820546](https://x.com/Marsmensch/status/2137197217911820546)
- **Full-Screen 1985 `40 KiB` NES Launcher + `.nes` Download:** [mars-llm.github.io/super-giovanni-llm/nes/launcher/](https://mars-llm.github.io/super-giovanni-llm/nes/launcher/) *(faster `128 KiB` 1986 UNROM alternative: [`?rom=unrom`](https://mars-llm.github.io/super-giovanni-llm/nes/launcher/?rom=unrom))*
- **Intermediate Milestone — `101.33 KiB` Micro-WASM Browser Prototype:** [mars-llm.github.io/super-giovanni-llm/play/](https://mars-llm.github.io/super-giovanni-llm/play/)
- **GitHub Repository & All Sources (MIT):** [github.com/mars-llm/super-giovanni-llm](https://github.com/mars-llm/super-giovanni-llm) ([formal verification dossier](https://github.com/mars-llm/super-giovanni-llm/blob/main/docs/VERIFICATION.md) · [6502 ROM compiler](https://github.com/mars-llm/super-giovanni-llm/blob/main/nes/build_nes6502_rom.py) · [6502 QAT trainer](https://github.com/mars-llm/super-giovanni-llm/blob/main/nes/train_nes6502.py) · [C99 WASM kernel](https://github.com/mars-llm/super-giovanni-llm/blob/main/src/wasm/giovanni_decoder.c) · [30-second verification script](https://github.com/mars-llm/super-giovanni-llm/blob/main/scripts/verify_from_scratch.sh))

*(Classic platformer inspiration references to Super Mario Bros. and NES are © Nintendo. All shipped Super Giovanni code, procedural levels, 16×16 sprites, C99 WASM kernel, NES ROMs, and neural weights are 100% original.)*
