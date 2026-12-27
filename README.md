<p align="center">
  <img src="assets/logo.svg" alt="Endless Super Giovanni Logo" width="160" />
</p>

<h1 align="center">Endless Super Giovanni (GES-85)</h1>

<p align="center">
  Runs a live neural level generator inside a stock 1985 40 KiB NES 6502 cartridge (0 multiplies, 0.735 s raw / 0.786 s live BG in Mesen 2) — plus the 101.3 KiB Micro-WASM browser prototype built along the way.
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-orange.svg" alt="License: MIT" /></a>
  <a href="https://github.com/mars-llm/super-giovanni-llm/actions/workflows/ci.yml"><img src="https://github.com/mars-llm/super-giovanni-llm/actions/workflows/ci.yml/badge.svg" alt="Verify CI" /></a>
  <a href="https://github.com/mars-llm/super-giovanni-llm/actions/workflows/deploy-pages.yml"><img src="https://github.com/mars-llm/super-giovanni-llm/actions/workflows/deploy-pages.yml/badge.svg" alt="Deploy Pages" /></a>
  <img src="https://img.shields.io/badge/Runtime%20Deps-0-2ea44f.svg" alt="Zero Runtime Dependencies" />
  <img src="https://img.shields.io/badge/WASM%20Model-101.3%20KiB-ff7300.svg" alt="101.3 KiB Micro-WASM" />
</p>

<p align="center">
  <a href="https://mars-llm.github.io/super-giovanni-llm/">
    <img src="docs/assets/super_giovanni_1985_6502_live.gif" alt="Endless Super Giovanni live 1985 40 KiB NROM-256 NES gameplay capture" width="512" />
  </a>
</p>

<p align="center">
  <a href="https://mars-llm.github.io/super-giovanni-llm/"><strong>Play Live 1985 NES Demo &amp; Read the Full Article</strong></a>
  &nbsp;&middot;&nbsp;
  <a href="https://x.com/Marsmensch/status/2137197217911820546"><strong>X Thread</strong></a>
  &nbsp;&middot;&nbsp;
  <a href="https://mars-llm.github.io/super-giovanni-llm/nes/launcher/"><strong>Full-Screen NES Launcher</strong></a>
  &nbsp;&middot;&nbsp;
  <a href="https://mars-llm.github.io/super-giovanni-llm/play/"><strong>101.3 KiB Browser Prototype</strong></a>
</p>

---

## For Humans

### Purpose

Endless Super Giovanni runs compact 10-class convolutional tile decoders (not an LLM, despite the repository name) across three subsystems:

1. **Primary Target — Stock 1985 NES Cartridge (`nes/`):** Playable `40 KiB` 1985 `NROM-256` ROM targeting unmodified `1.789773 MHz` MOS 6502 hardware (`34,126` decoder params / `12,005` active ternary & 5-level weights with weight-tied `2×2` metatile pipe templates; `D1`+`D2` compiled into unrolled 3-cycle `ADC`/`SBC` opcodes covering `76.4%` of runtime ops, `FC0`/`FC1`/`D0` as compact zero-multiply tables; `32,739 / 32,762 B` PRG, `1,970 / 2,048 B` stock RAM (`78 B` free), `0.735 s` mean raw compute / `0.786 s` live background forging in Mesen 2, `START`-timing-seeded LFSR, Power Core shield & 1-UP Core `?`-block pickups, multi-variant clouds/horizon props/tile skins, and authentic `TOP SCORE` tracking; `99.25%` untouched neural tiles, `48.8%` zero-edit raw screens, `59.2%` raw paired pipes, `91.5%` raw `2×2` corpus match vs. `0.0%` / `79.4%` noise, `99.8%` NES-physics reachability; verified in headless dot-accurate Mesen 2 with `224/224` Stage 1 bit parity, physical NES-001 PCB test open; plus a faster `128 KiB` 1986 `UNROM-128` alternative at `0.568 s` raw / `0.603 s` Mesen 2 BG with `55.8%` zero-edit raw screens, `100.0%` unique screens, and `100.0%` NES-physics reachability). A `27.9 KiB` WASM launcher plays both ROMs in the browser at 60 FPS with 4-channel 2A03 audio and per-ROM `localStorage` best scores.
2. **Intermediate Milestone — Browser Prototype (`web/`):** A C99 WebAssembly SIMD128 kernel (`9.80 KiB`) and QAT-INT4 weights (`91.53 KiB`, `101.33 KiB` total, `169,794` decoder params) run inside a Web Worker. The decoder produces 32-tile chunks in `0.062 ms` median (`98.91%` untouched neural tiles, `90.6%` raw → `99.3%` repaired playability, `72.4%` raw paired pipes and `93.0%` `2×2` corpus match vs. `0.1%` / `79.3%` for row-wise noise; 4-canvas static ring pool, Power Core shield & 1-UP Core pickups, varied clouds/horizon props; `0` runtime npm dependencies).
3. **Python ML Pipelines (`src/`):** Scripts generate original synthetic levels (`data/giovanni_public/`, `data/giovanni_pro/`), train Tile-VAE and QAT-INT4 decoders, and export ONNX and Micro-WASM binaries.

### Live Demos, Engineering Article & X Thread

- **1985 NES Demo + Full Illustrated Article (GitHub Pages):** https://mars-llm.github.io/super-giovanni-llm/
- **Launch Thread on X:** https://x.com/Marsmensch/status/2137197217911820546
- **Full-Screen 1985 `40 KiB` NES Cartridge Launcher + `.nes` download:** https://mars-llm.github.io/super-giovanni-llm/nes/launcher/ *(faster `128 KiB` 1986 UNROM alternative: [`?rom=unrom`](https://mars-llm.github.io/super-giovanni-llm/nes/launcher/?rom=unrom))*
- **Intermediate Milestone — Browser Prototype (`101.3 KiB` Micro-WASM):** https://mars-llm.github.io/super-giovanni-llm/play/

### Prerequisites

- **Browser game:** Node.js `>= 22` and npm.
- **Python training and export:** Python `>= 3.11`, `clang`, and `llvm` (for WASM and C emulator builds).
- **NES launcher:** Python 3 (local HTTP server) or a native emulator (Mesen, OpenEmu, RetroArch, or FCEUX).
- **Container (optional):** Docker or Podman.

### Installation

```bash
git clone https://github.com/mars-llm/super-giovanni-llm.git
cd super-giovanni-llm

# Install web build dependencies (devDependencies only)
cd web && npm ci && cd ..

# Install Python dependencies (optional, for training and re-export)
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### Configuration

Copy `.env.example` to `.env` and export its variables (`set -a; source .env; set +a`) if you want custom toolchain paths or a custom launcher port:

```bash
cp .env.example .env
set -a && source .env && set +a
```

The project requires zero API keys and makes zero external network calls at runtime.

### Startup

```bash
# 1. Start the browser game (http://localhost:5173/)
cd web && npm run dev

# 2. Start the pre-configured NES launcher (http://127.0.0.1:4174/launcher/)
./nes/play_nes.sh
./nes/play_nes.sh --rom unrom
./nes/play_nes.sh --native

# 3. Run the 7-stage end-to-end verification suite (~35-40 s)
bash scripts/verify_from_scratch.sh

# 4. Stage unified GitHub Pages bundle (_site/ = 1985 NES Demo + Article + Launcher + Browser Prototype)
bash scripts/stage_pages.sh _site
```

**Browser controls:** `←`/`→` or `A`/`D` Move · `Space`/`W`/`↑` Jump · `Shift` Sprint · `P` Pause · `B` AI Auto-Runner · `H` HUD · `N` Chiptune BGM · `M` Mute · `R` Reset · `?` Help.

**NES ROM controls:** `←`/`→` (`A`/`D`) D-Pad · `Space`/`Z`/`↑` A (Jump) · `Shift`/`X` B (Sprint) · `Enter` START (Start / Pause and 6502 Neural Net Schematic) · `C` SELECT (`1P` / `AI Demo`) · `Esc` Release Canvas Focus · `1`/`2` Switch Cartridge · `R` Reset.

### Examples

```bash
# Generate original synthetic tilemaps (60 public / 180 full training corpus)
python src/create_giovanni_dataset.py --num_levels 60 --export_images --theme overworld
python src/create_giovanni_dataset.py --num_levels 180 --output_dir data/giovanni_pro

# Train the Tile-Space VAE and render multi-biome levels
python src/train_tile_vae.py --tilemap_dir data/giovanni_public/tilemaps --epochs 60 --batch_size 64
python src/generate_tile_levels.py --checkpoint checkpoints/tile_vae/tile_vae_epoch_060.pt --count 24 --theme all --playable_only --save_grid

# Train the conditioned Tile-VAE and export the 101.3 KiB Micro-WASM decoder
python src/conditioned_tile_vae.py --base_ch 24 --fc_bottleneck 64 --epochs 120 --seam_weight 3.0 --pipe_loss_weight 0.2 --output_dir checkpoints/cartridge_c24_b64
python src/qat_int4_decoder.py --epochs 45
python src/export_micro_wasm.py

# Run controlled same-validator baseline comparison (Row-Wise Noise vs ONNX vs Micro-WASM vs 1985 NES)
python src/benchmark_baselines.py

# Retrain both 6502 QAT decoders from scratch (~7.3 min) and deterministically rebuild & verify both ROMs
python nes/train_nes6502.py
python nes/build_nes6502_rom.py --verify --screens 8
```

### Article and Benchmarks

- **Formal verification & reproducibility dossier (all metrics, Mesen 2 proof, test commands):** [docs/VERIFICATION.md](docs/VERIFICATION.md)
- **Engineering Article + Live 1985 NES Demo (GitHub Pages):** https://mars-llm.github.io/super-giovanni-llm/
- **Launch Thread on X:** https://x.com/Marsmensch/status/2137197217911820546
- **Article Markdown Source:** [docs/article/endless_super_giovanni_x_article.md](docs/article/endless_super_giovanni_x_article.md)
- **Compression frontier and 1,000/2,000-chunk marathons:** [docs/M4_BENCHMARKS.md](docs/M4_BENCHMARKS.md)
- **Pixel-DCGAN vs. Tile-VAE metrics:** [docs/ARTICLE_METRICS.md](docs/ARTICLE_METRICS.md)
- **Stock 1985/1986 NES hardware dossier:** [nes/README.md](nes/README.md)

### License and Credits

- Author and copyright holder: `Marsmensch <marsmensch+928334@users.noreply.github.com>` (`2026`).
- Owned code, ROMs, neural weights, WebAssembly kernels, procedural graphics, and synthetic datasets use the **MIT License** (see [LICENSE](LICENSE)).
- Third-party dependencies, licenses, and trademark notices appear in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
- *Super Mario Bros.* and *NES* are trademarks of Nintendo Co., Ltd. This repository ships zero Nintendo assets.

---

## For Coding Agents

### Repository Purpose

This repository generates synthetic tile datasets, trains compact tile-space neural decoders, exports INT4 Micro-WASM and 6502 NES ROMs, and verifies playability and bit parity from scratch.

### Directory Overview

| Path | Contents |
| :--- | :--- |
| `assets/` | Release logo (`assets/logo.svg`). |
| `src/` | Python ML pipelines, shared tile vocabulary (`src/tile_vocab.py`), QAT exporter, and C99 WASM kernel (`src/wasm/giovanni_decoder.c`). |
| `tests/` | Automated smoke, validator, and Python-to-TypeScript contract tests (`tests/test_smoke.py`). |
| `docs/` | Engineering article (`docs/article/`), benchmark dossiers (`docs/M4_BENCHMARKS.md`, `docs/ARTICLE_METRICS.md`), and figures (`docs/assets/`). |
| `web/` | Vite TypeScript browser game (`web/src/`), static props, and shipped Micro-WASM binaries (`web/public/models/`). |
| `nes/` | 6502 ROM compiler, tracked QAT weights (`nes/weights/`), cycle-timed 6502/2A03 + frame-snapshot 2C02 C emulator, hardware compliance tests, and WASM launcher (`nes/launcher/`). |
| `scripts/` | 7-stage verification runner (`scripts/verify_from_scratch.sh`) and unified GitHub Pages packager (`scripts/stage_pages.sh`, `scripts/build_pages_article.py`). |
| `data/` | Tracked original synthetic datasets (`data/giovanni_public/`, `data/giovanni_pro/`). |
| `models/` | Portable 456 KiB BN-folded INT8 ONNX reference decoder (`models/giovanni_chunk_decoder.onnx`). |

### Architecture Summary

- **Entry points:** `web/src/main.ts` (browser app), `web/src/ai/levelWorker.ts` (Micro-WASM worker), `nes/build_nes6502_rom.py` (6502 ROM compiler), `src/conditioned_tile_vae.py` (decoder trainer), and `scripts/verify_from_scratch.sh` (end-to-end test).
- **Data flow:** `create_giovanni_dataset.py` writes ASCII tilemaps (`10` classes `0..9`) -> `conditioned_tile_vae.py` and `qat_int4_decoder.py` train weights -> `export_micro_wasm.py` builds `giovanni_decoder.wasm` and `giovanni_weights_q4.bin` (`GIO4`) -> `levelWorker.ts` calls `infer_chunk()` -> `validator.ts` enforces 60 Hz jump kinematics (`71.0 px` peak) -> `world.ts` and `renderer.ts` stream and draw each chunk.
- **External interfaces:** None at runtime. The browser app fetches local static files only.

### Setup, Lint, and Test Commands

```bash
# Python smoke and contract tests
./venv/bin/python tests/test_smoke.py

# TypeScript type-check and production build
cd web && npm ci && npm run build

# NES 6502 ROM rebuild and bit-parity verification
./venv/bin/python nes/build_nes6502_rom.py --verify --screens 8

# Full 7-stage from-scratch verification
bash scripts/verify_from_scratch.sh
```

### Environment Variables

| Variable | Required | Default | Purpose |
| :--- | :---: | :--- | :--- |
| `CC` | No | `clang` / `gcc` | C compiler for C99 checks, NES emulator, and strict hardware tests. |
| `LLVM_CLANG` | No | Autodetect (`clang`) | Clang binary with `wasm32` target for Micro-WASM and NES launcher builds. |
| `MPLCONFIGDIR` | No | `/tmp/matplotlib` | Writable Matplotlib cache directory for headless and CI runs. |
| `NES_LAUNCHER_PORT` | No | `4174` | Local HTTP port for `./nes/play_nes.sh` (overridden by `--port`). |
| `SKIP_NES_VERIFY` | No | `0` | Set to `1` only to skip native C99/6502 checks when no C compiler exists. |

### Conventions

- Write all code, comments, documentation, and commit messages in English only.
- Apply ASD-STE100-style prose: short sentences, active voice, one idea per sentence, zero filler words.
- Write small, typed functions. Keep `TILE_CHARS` in `src/tile_vocab.py` and `enum Tile` in `web/src/ai/types.ts` identical (`0..9`).
- Separate tracked synthetic fixtures (`data/giovanni_public/`, `data/giovanni_pro/`) from untracked local outputs (`data/raw/`, `checkpoints/`, `generated/`).

### Boundaries and Restricted Zones

- Do not modify binary artifacts (`models/`, `web/public/models/`, `nes/*.nes`, `nes/weights/*.npz`) without running full parity and hardware compliance verification.
- Never commit secrets, `.env` files, build outputs (`web/dist/`, `docs/article/review_full_article.html`), or raw datasets (`data/raw/`, `checkpoints/`, `generated/`).
- Never run destructive Git commands (`push --force`, `reset --hard`, or history rewrites) without explicit user approval.
- Change `LICENSE` or `THIRD_PARTY_NOTICES.md` only with verified upstream source evidence.
