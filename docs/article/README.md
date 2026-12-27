# Endless Super Giovanni — The 1985 Cartridge Challenge

Unified long-form English engineering article published on **GitHub Pages** alongside the live embedded **1985 `40 KiB` `NROM-256` NES 6502 cartridge** (`0.735 s` raw / `0.786 s` Mesen 2 live background forge, `0` hardware multiplies, `1,970 / 2,048 B` stock RAM) — tracing every milestone from a `6.52M`-parameter Pixel-GAN (`9.32M` total with critic) through the playable **`101.3 KiB` Micro-WASM browser prototype** down to bare 1985 6502 silicon (with the faster `128 KiB` 1986 `UNROM-128` cartridge linked as an alternative).

## Canonical Article Files

- **Full X Article (Markdown):** [endless_super_giovanni_x_article.md](./endless_super_giovanni_x_article.md)
- **On-Demand HTML Review Generator:** Run `./venv/bin/python src/build_giovanni_article_graphics.py --html_only` to build the local Base64-embedded `review_full_article.html` copy (excluded from Git).

## Unified 10-Figure Option C GES-85 Visual Suite (`docs/assets/`)

- **FIG. 01** (`docs/assets/fig11_nes6502_ppu_proof.png`) — Four `256×240` framebuffers captured from the project's 2A03/2C02 emulator running the compiled 1985 `40 KiB` NROM-256 (`0.735 s` mean raw) ROM
- **FIG. 02** (`docs/assets/fig01_pixels_vs_tiles.png`) — Pixel Space (`49,152` RGB numbers) vs. NES-Native Tile Space (`448` discrete symbols)
- **FIG. 03** (`docs/assets/public_dataset_preview.png`) — Original synthetic training strips (`data/giovanni_public/`)
- **FIG. 04** (`docs/assets/tile_vae_multibiome.png`) — Four pixel-exact 8-bit biomes rendered live from the trained tile decoder
- **FIG. 05** (`docs/assets/fig02_neural_network_architecture.png`) — Layer-by-layer cutaway of the `169,794`-parameter decoder
- **FIG. 06** (`docs/assets/fig05_pareto_frontier.png`) — Measured compression chart from `3.60 MiB` `c48` FP32 -> `456 KiB` ONNX -> `181 KiB` v1 -> `101.3 KiB` QAT-INT4 Micro-WASM
- **FIG. 07** (`docs/assets/fig00_live_horizon_concept.png`) — Live 32-tile streaming concept proven in the browser milestone
- **FIG. 08** (`docs/assets/endless_super_giovanni_live.png`) — Framed showcase illustration composited from a live Chromium capture of the playable `101.3 KiB` browser prototype
- **FIG. 09** (`docs/assets/fig03_browser_streaming_pipeline.png`) — Two-thread zero-server browser prototype architecture
- **FIG. 10** (`docs/assets/fig04_jump_arc_kinematics.png`) — Pixel-Bot Giovanni's jump arc and `0.1 ms` guardrail field guide
- **Live 1985 6502 Emulator GIF** (`docs/assets/super_giovanni_1985_6502_live.gif`) — Real-time 20 FPS capture of the 1985 `40 KiB` NROM-256 cartridge running Title Banner, `1P PLAY`, Stage 3 Storm-Wyvern FX, and `SELECT` 6502 AI Auto-Demo

## Raw Verified Benchmarks

- [docs/VERIFICATION.md](../VERIFICATION.md) — Formal verification, controlled baselines, Mesen 2 dot-accurate proof & reproduction commands
- [docs/ARTICLE_METRICS.md](../ARTICLE_METRICS.md) — Pixel-DCGAN vs. Tile-VAE metrics
- [docs/M4_BENCHMARKS.md](../M4_BENCHMARKS.md) — Full FP32/INT8/QAT-INT4 and 1,000/2,000-chunk marathon dossier
