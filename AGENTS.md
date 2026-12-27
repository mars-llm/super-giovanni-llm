# AGENTS.md — Super Giovanni (`mars-llm/super-giovanni-llm`)

This repository is structured for both human developers and LLM coding agents. Read this file first before modifying code or training models.

## Project Overview

Two clean, self-contained subsystems share a single 10-class static tile vocabulary (`['-', 'X', 'S', '?', 'Q', '<', '>', '[', ']', 'o']`):

1. **Python ML Pipelines (`src/`):**
   - **Recommended — Difficulty- & Seam-Conditioned Tile-Space VAE (`src/conditioned_tile_vae.py`) + QAT-INT4 Micro-WASM (`src/qat_int4_decoder.py`, `src/wasm/giovanni_decoder.c`, `src/export_micro_wasm.py`):** Trains on 100% original procedural tilemaps (`data/giovanni_pro/tilemaps/`). Exports both a **`456 KiB` BN-folded INT8 ONNX reference (`models/giovanni_chunk_decoder.onnx`, `169,794` trainable decoder params, dynamic `batch=1/2/4`)** AND a **zero-dependency `101.33 KiB` Micro-WASM v2 browser engine (`10,031 B` `giovanni_decoder.wasm` paired-pixel SIMD128 kernel + `93,728 B` QAT-INT4/INT8 `giovanni_weights_q4.bin` with BatchNorm folded, `128 KiB` linear RAM, `18,832 B` scratch)** — `0.062 ms` p50 V8 WASM SIMD (`89,600/89,600` = `100.000%` exact tile parity & `800/800` telemetry parity vs. PyTorch QAT AND native scalar C99, `90.6%` raw -> `99.3%` repaired under strict 2-row BFS, `0` broken/floating pipes, `6 ms` warm Chromium boot, plus zero-weight 16-B `FC0`/`D1`/logit-margin telemetry driving neural Super-Enemies & 2C02 FX).
   - **Unconditional Tile-Space VAE (`src/train_tile_vae.py`, `src/generate_tile_levels.py`):** Generates razor-sharp `224×512` PNG strips across 4 procedural biomes (`overworld`, `underground`, `night`, `castle`) + ASCII `.txt` tilemaps.
   - **Classic Pixel-Space Wide-DCGAN (`src/models.py`, `src/train_gan.py`, `src/generate.py`, `src/reward.py`):** Educational `64×256` RGB DCGAN (`Upsample(nearest)+Conv2d`, Spectral Norm, Hinge/BCEWithLogits, TTUR, PatchGAN `--patchgan`, `--refine`, EMA, DiffAugment, and local 5-factor `reward.py` filter).
   - **Procedural Dataset Generator (`src/create_giovanni_dataset.py`):** Generates 100% original, Jump-Arc-verified levels & `64×256` PNGs with zero copyrighted assets.

2. **Browser Game (`web/` — "Endless Super Giovanni" / `GES-85`):**
   - **Stack:** Vite + TypeScript + native 1:1 `480×224` HTML5 2D Canvas (4-canvas static ring pool = `0.3 ms/frame`, GPU-scaled via CSS `image-rendering: pixelated`) + **zero-dependency `9.80 KiB` C99 → WebAssembly SIMD128 kernel + `91.53 KiB` QAT-INT4 weights (`web/public/models/giovanni_decoder.wasm` + `giovanni_weights_q4.bin`, `128 KiB` linear RAM, `0` runtime npm deps)** inside a dedicated module Web Worker (`web/src/ai/levelWorker.ts`).
   - **Core Loop:** Deterministic 60-Hz physics + sub-frame `alpha` interpolation for native 120Hz+/ProMotion displays (`web/src/engine/physics.ts`), `O(1)` sliding-window chunk streaming (`web/src/engine/world.ts`, max 4 chunks in RAM), `0.1 ms` seam/pipe/cliff/pit parabolic validator (`web/src/ai/validator.ts`), Real-Time Live AI Forge sneak-peek scope (`web/src/engine/sneakPeek.ts`), 8-pose Option C Pixel-Bot Giovanni + Power Core shield & 1-UP Core `?`-block pickups + 4 regular enemies + **2 neural-driven `24×16` Super-Enemies (`Mecha-King Shroom`, `Storm-Wyvern`) & 3 2C02-style weather/shake/flash FX events** (`web/src/engine/sprites.ts`), and zero-asset 4-channel NES 2A03-style background chiptunes across 4 biomes + 8-bit Web Audio SFX incl. Noise thunder (`web/src/audio.ts`).

## Key Architectural Invariants (DO NOT BREAK)

1. **Tile Vocabulary Parity:** `TILE_CHARS` in `src/tile_vocab.py` and `enum Tile` in `web/src/ai/types.ts` MUST remain identical (`0..9`).
2. **Micro-WASM & ONNX I/O Contract:** `web/public/models/giovanni_decoder.wasm` + `giovanni_weights_q4.bin` (`103,759 B` = `101.33 KiB`, `GIO4` header `(v=2, base_ch=24, fc_bottleneck=64)`) export 8-arg `int32_t infer_chunk(z, prev_edge_ids, difficulty, weights_bytes, weights_len, scratch_bytes, scratch_len, out_tiles)` returning `0` on success (or `-1..-4` on bad inputs/bounds), expecting `z: float32[32]`, sparse `prev_edge_ids: uint8[32]` (clamped `0..9`), `difficulty: float` in `[0.0, 1.0]`, and `18,832 B` (`18.39 KiB`) 16-byte-aligned scratch → `out_tiles: uint8[14 * 32]` plus 16-byte `uint32[4]` neural activation telemetry at `scratch_bytes + 18816` (`fc0_energy`, `d1_energy`, `margin_sum`, `latent_hash`). Reference ONNX (`models/giovanni_chunk_decoder.onnx`, `456 KiB` BN-folded) expects dense one-hot `prev_edge: float32[B, 10, 16, 2]` → `logits: float32[B, 10, 16, 32]`.
3. **Physics vs. Validator Parity:** Giovanni's 60-Hz discrete jump peak is `71.0 px` (`4.44` tiles; continuous `74.0 px` / `4.62` tiles at `v0 = -365`, `g = 900`). `web/src/ai/validator.ts` (mirrored in `src/tile_vocab.py`) enforces max pipe height `<= 4` tiles (`64 px`), max sheer step-up `<= 3` tiles (`48 px`), max pit width `<= 3` tiles (`48 px`), solid takeoff + 2-tile landing pads around every pipe, cleared head-bonk blocks above pits without splitting pipes, and full 2-row vertical body-clearance kinematic reachability matching exact 4-tile pipe clearance. `web/src/engine/physics.ts` pairs this with `0.10 s` coyote time, `0.11 s` jump buffering, and `4.5 px` ledge-lip forgiveness. Never weaken validator constraints below physics limits.
4. **Copyright & Asset Hygiene:** NEVER commit files under `data/raw/`, `data/train*`, `checkpoints/`, or `generated/`. Only 100% original assets (`data/giovanni_public/`, `docs/assets/`, `models/giovanni_chunk_decoder.onnx`, `web/public/models/giovanni_decoder.wasm`, `web/public/models/giovanni_weights_q4.bin`, `nes/*.nes`, `nes/weights/*.npz`, `nes/launcher/nes6502_web.wasm`) may be tracked in Git.

## Canonical Commands

```bash
# Python smoke & invariant tests
./venv/bin/python tests/test_smoke.py

# Regenerate 100% original public dataset
./venv/bin/python src/create_giovanni_dataset.py --num_levels 60 --export_images --theme overworld

# Train & benchmark Cartridge-Scale (< 512 KB) ONNX decoders
./venv/bin/python src/conditioned_tile_vae.py --base_ch 24 --fc_bottleneck 64 --epochs 120 --seam_weight 3.0 --pipe_loss_weight 0.2
./venv/bin/python src/benchmark_cartridge_scale.py

# Regenerate unified GES-85 article graphics & self-contained HTML review
./venv/bin/python src/build_giovanni_article_graphics.py --html_only

# Full 7-stage from-scratch & shipped-artifact verification (~26s natively)
bash scripts/verify_from_scratch.sh

# Rebuild & verify BOTH stock 1985/1986 NES 6502 ROMs (100% raw+repaired bit-parity + Stage-3 Boss playtest)
./venv/bin/python nes/build_nes6502_rom.py --verify --screens 8

# Browser game dev & production build
cd web && npm install && npm run dev
cd web && npm run build
```

## Documentation Map

- `README.md` — Quickstart for both browser game and Python training
- `docs/article/endless_super_giovanni_x_article.md` — Unified single-piece English X Article ("The 1985 Cartridge Challenge")
- `docs/assets/` — Unified 10-figure Option C GES-85 graphics suite (`FIG. 01`..`FIG. 10`, incl. real 1985 2C02 PPU captures) & live 1985 6502 GIF
- `docs/VERIFICATION.md` — Formal verification & reproducibility dossier (claim-to-code matrix, controlled baselines, Mesen 2 dot-accurate results, 40-timing AI Demo stats)
- `nes/` — Full playable 1985 `40 KiB` `NROM-256` (`0.735 s` raw / `0.786 s` live BG in Mesen 2, `32,739/32,762 B`) & stock 1986 `128 KiB` `UNROM-128` CHR-RAM (`0.568 s` raw / `0.603 s` live BG in Mesen 2, `93,744 B`, bus-conflict safe) `.nes` cartridges (`1,152 B` AI ping-pong + `224 B` `LIVE_MAP` / `1,970 B` reserved inside `2,048 B` stock RAM, `78 B` free. Both ROMs reserve 32 B at `$01E0–$01FF`. Reset sets SP to `$FF`. NROM reached `$EA` (21 B, 1,959 B total). UNROM reached `$ED` (18 B, 1,956 B total). Both ROMs use weight-shared `2×2` metatile pipe templates in `d2`, shiftless quarter-bias `D2` argmax, fast `sh=3/4/5` shifts, preemptive NMI multitasking for zero-AI-wait ~33 ms 2-frame flip-screen swaps, `START`-timing-seeded 16-bit LFSR, Power Core shield & 1-UP Core `?`-block pickups, 3 cloud shapes + 3 horizon props + alternate brick/ground skins, authentic session `TOP SCORE` in internal RAM + launcher `localStorage`, `START` Pause & dark-CRT Nametable-1 Neural Network Schematic, hardened Soft Reset, animated riveted `GAME OVER` card w/ 6-note 2A03 fanfare, Pass-4 guardrail editing only `0.75%` of tiles / `48.8%` zero-edit raw screens on NROM and `0.45%` / `55.8%` on UNROM, `0` multiplies, `100.000%` raw & repaired 6502 bit parity verified independently in Mesen 2, `0` uninit RAM reads, `0` mid-frame PPU writes, `0` decayed 2C02G OAM enables, `min_sp=$EA / $ED >= $E0`, Title Banner, 5 Option C Pixel-Bot poses, stage-paced regular enemies + clean 1v1 neural-driven `24×16` Super-Enemies, 3 2C02 FX events, 4-ch 2A03 audio & directional `SELECT` 1P↔AI Demo) + pre-configured `27.9 KiB` WASM launcher (`nes/launcher/`, 151/151 official 6502 opcodes), compiler, tracked `nes/weights/*.npz` QAT checkpoints, `nes/verify_mesen.lua`, `nes/test_nes_hardware_strict.c`, and `nes/test_ai_demo_timings.c` (`nes/README.md`)
- `docs/ARTICLE_METRICS.md` — Full Pixel-DCGAN vs. Tile-VAE experiment metrics
- `docs/M4_BENCHMARKS.md` — 8-variant compression frontier (`3.60 MiB` → `456 KiB` → `101.3 KiB`) & 1,000/2,000-chunk marathons
