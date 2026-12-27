# Formal Verification & Reproducibility Dossier

This document maps every quantitative claim in Endless Super Giovanni to its exact implementation, automated test suite, and copy-paste reproduction command. All prose follows plain, verifiable reporting with explicit boundaries between automated verification and open physical-hardware checks.

---

## 1. Verification Boundaries (What Is Verified vs. Open)

| Target | Verification Environment | Status |
| :--- | :--- | :--- |
| **Python ML Pipelines, Validator & Contracts** | `tests/test_smoke.py`, `src/benchmark_baselines.py` | Verified locally & in GitHub Actions CI |
| **101.33 KiB Micro-WASM v2 (`giovanni_decoder.wasm` + `giovanni_weights_q4.bin`)** | V8 WASM SIMD (`Node.js`), scalar C99 reference, PyTorch QAT, Chromium live build | Verified (`89,600 / 89,600` empirical exact tile parity on the 200-chunk verification set; `800 / 800` telemetry parity; `0.062 ms` p50 / `0.074 ms` mean / `0.084 ms` p95 vs. `0.067 / 0.082 / 0.118 ms` prior baseline — `-7.8%` p50, `-10.6%` mean, `-28.9%` p95; `5 / 2,240,000` float-tie diffs vs. PyTorch over 5,000 random draws due to integer-accumulate-then-scale vs. float-MAC rounding order) |
| **1985 `40 KiB` NROM-256 & 1986 `128 KiB` UNROM-128 ROMs (Internal Emulator)** | Instruction/cycle-timed Ricoh 2A03 + frame-snapshot 2C02 (`nes/nes6502_emu.c`), `nes/test_nes_hardware_strict.c`, `nes/test_ai_demo_timings.c` | Verified (`100.000%` deterministic bit-for-bit rebuild, `1,792/1,792` raw+repaired bit parity over 8 screens, `12/12` randomized cold boots, `6/6` live soft resets, `timing_entropy=PASS`, `50/50` unique endless stages) |
| **1985 `40 KiB` NROM-256 & 1986 `128 KiB` UNROM-128 ROMs (Independent Dot-Accurate Emulator)** | Headless **Mesen 2** (`--testRunner nes/verify_mesen.lua`) with randomized power-on RAM | Verified (`PASS` on both ROMs, `10/10` unique stages reached, `spr_ovf=0`, `224/224` = `100.000%` Stage 1 bit parity vs. Python) |
| **Physical Unmodified NES-001 Console + EverDrive N8** | Real hardware PCB & CRT/capture card | **Open** (not yet filmed on physical console hardware) |

---

## 2. Controlled Same-Validator Benchmark Matrix (`src/benchmark_baselines.py`)

Command:

```bash
./venv/bin/python src/benchmark_baselines.py
```

Every row runs through the exact same current guardrail and strict 2-row-clearance BFS validator on the exact 14 gameplay rows (`target_h=14`). NES models also report stitched seam BFS (`is_stitched_playable`) and measured 6502 NES-physics BFS (`_nes_6502_playable`: `1`-tile-tall hero, `84 px` / `5`-tile jump peak), using the exact shipped 16-bit Galois LFSR (`$1985`, polynomial `0xB400`), `Z_LUT_8 = [-2, -1, -1, 0, 0, 1, 1, 2]`, and ROM difficulty cycle (`3, 4, 5, 6, 7, 2, ...`) across `400` chained screens (`89,600` tiles). Note that NES models are trained on `repair_6502_complete`-aligned targets; the Procedural Corpus row is therefore measured under the exact same repair pass for direct comparison.

| Generator *(Same Validator)* | Payload | Raw Playable | Repaired Playable *(Stitched / NES 6502)* | Tiles Untouched | Screens Edited *(Zero-Edit Raw)* | Raw Valid Pipes *(0-BP Raw Scr)* | Raw `2×2` Corpus | Unique | Exact Train Matches *(224 B uint8)* |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Row-Wise Noise (`14×32`, 1k)** | `0 B` | `81.8%` | `96.4%` | `98.16%` | `99.5%` *(`0.5%`)* | `0.1%` | `79.3%` | — | — |
| **`456 KiB` INT8 ONNX (`14×32`, 1k)** | `456 KiB` *(+14.5 MiB ORT)* | `91.4%` | `99.1%` | `99.00%` | `75.9%` *(`24.1%`)* | `70.0%` | `93.5%` | — | — |
| **`101.33 KiB` QAT-INT4 μWASM (`14×32`, 1k)** | `101.33 KiB` *(zero deps)* | `90.6%` | `99.3%` | `98.91%` | `79.3%` *(`20.7%`)* | `72.4%` | `93.0%` | `100.0%` | — |
| **Row-Wise Noise (`14×16`, 400)** | `0 B` | `93.8%` | `96.2%` *(`92.8%` / `99.8%`)* | `97.98%` | `99.8%` *(`0.2%`)* | `0.0%` *(`8.0%`)* | `79.4%` | `100.0%` | `0 / 400` |
| **1985 `40 KiB` NROM-256 (`14×16`, 400)** | `32.0 KiB` *(whole ROM)* | **`93.0%`** | **`97.2%`** *(`95.0%` / **`99.8%`**)* | **`99.25%`** | **`51.2%`** *(**`48.8%`**)* | **`59.2%`** *(**`72.0%`**)* | **`91.5%`** | **`98.5%`** | `8 / 400` *(6 flat, 2 non-trivial)* |
| **1986 `128 KiB` UNROM-128 (`14×16`, 400)** | `128 KiB` *(whole ROM)* | **`92.2%`** | **`96.0%`** *(`92.8%` / **`100.0%`**)* | **`99.55%`** | **`44.2%`** *(**`55.8%`**)* | **`55.0%`** *(**`82.8%`**)* | **`94.3%`** | **`100.0%`** | **`1 / 400`** *(1 flat, `0` non-trivial)* |
| **Procedural Corpus (`14×16`, 1,980)** | — | `99.2%` | `99.1%` *(— / `99.6%`)* | `99.15%` | `61.5%` *(`38.5%`)* | `94.3%` | `100.0%` | — | — |

*Note on playability vs. structural separation:* Because rows 12–13 are `94.3%` solid floor, even row-wise noise is `81.8%`–`93.8%` raw playable. Learned spatial structure separates clearly on multi-tile metrics: raw paired pipes (`59.2%` NROM, `55.0%` UNROM, `72.4%` μWASM vs. `0.0%`–`0.1%` noise), zero-broken-pipe raw screens (`72.0%` / `82.8%` vs. `8.0%`), zero-edit raw screens (`48.8%` / `55.8%` vs. `0.2%`), and raw `2×2` corpus match (`91.5%` / `94.3%` / `93.0%` vs. `79.3%`–`79.4%`). Under the measured 1-tile-tall 6502 NES-physics BFS (`_nes_6502_playable`), repaired reachability is `99.8%` (NROM), `100.0%` (UNROM), and `99.6%` (Procedural Corpus).

### Net 6502 Guardrail Edit Summary (400 Chained LFSR Screens = `89,600` Tiles)

- **1985 `NROM-256` (`REPAIR_COMPLETE_6502`):** `195 / 400` (`48.8%`) raw screens require zero edits; `205 / 400` (`51.2%`) screens have `669 / 89,600` (`0.75%`) net tiles modified (`99.25%` untouched straight from the 6502 neural decoder). Difficulty ramp (non-empty tile density across `DIFF = 1 / 4 / 7`) is strictly monotonic: `0.05 -> 0.09 -> 0.29`.
- **1986 `UNROM-128` (`REPAIR_COMPLETE_6502`):** `223 / 400` (`55.8%`) raw screens require zero edits; `177 / 400` (`44.2%`) screens have `401 / 89,600` (`0.45%`) net tiles modified (`99.55%` untouched). Difficulty ramp (`DIFF = 1 / 4 / 7`) is strictly monotonic: `0.07 -> 0.12 -> 0.24`, with `100.0%` unique screens (`1/400` empty-flat match, `0` non-trivial matches).

---

## 3. Exact 6502 Architecture, Parameters & Compiled-vs-Table Breakdown

Both NES models are separate 5-layer convolutional decoders trained from scratch in `nes/train_nes6502.py` (not shrunk from the diagnostic `6.52M`-parameter RGB Pixel-GAN generator / `9.32M` total with critic). The final `d2` head uses weight-shared `2×2` metatile-equivariant pipe templates (`kx=1` for `<`/`[` on even columns tied identically to `kx=2` for `>`/`]` on odd columns, zeroing wrong-parity taps in the standard `ConvTranspose2d` tensor).

| Metric | 1985 `40 KiB` `NROM-256` (`nes6502_nrom32_v2.npz`) | 1986 `128 KiB` `UNROM-128` (`nes6502_unrom64_v2.npz`) |
| :--- | :---: | :---: |
| **Total Parameters (Weights + Biases)** | `34,126` (`33,920` weights + `206` biases) | `34,126` (`33,920` weights + `206` biases) |
| **Active Non-Zero Weights (Zero Sparsity)** | `12,005` (`64.6%` zero) | `15,160` (`55.3%` zero) |
| **Per-Layer Non-Zero (`fc0 / fc1 / d0 / d1 / d2`)** | `2,320 / 1,876 / 5,013 / 1,950 / 846` | `2,130 / 2,038 / 7,139 / 2,957 / 896` |
| **Locked Right Shifts (`fc0 / fc1 / d0 / d1 / d2`)** | `1 / 3 / 3 / 4 / 0` | `1 / 4 / 4 / 5 / 0` |
| **Compiled Into Unrolled 6502 `ADC`/`SBC` Opcodes** | `D1` + `D2`: **`2,796 / 12,005` (`23.3%` weights)** covering **`78,576 / 102,824` (`76.4%` runtime non-zero ops)** (shiftless quarter-bias `D2` argmax + fast `sh=3/4` shifts) | `FC0_ZD` + `FC1` + `D0` + `D1` + `D2`: **`13,493 / 15,160` (`89.0%` weights)** covering **`128,545 / 130,212` (`98.7%` runtime non-zero ops)** |
| **Loop-Decoded Multiply-Free Tables** | `FC0`, 4-pair unrolled 2-bit `FC1`, `D0` (`23.6%` runtime ops, `0` multiplies) | `FC0_E` only (`1.3%` runtime ops, `0` multiplies) |
| **PRG-ROM Footprint** | `32,739 / 32,762 B` (`99.9%`) | `93,744 / 131,072 B` (`71.5%`, incl. `8 KiB` CHR in Bank 6) |
| **Internal RAM Footprint (Stock `2,048 B`)** | `1,970 / 2,048 B reserved` (`78 B` free; `1,152 B` AI ping-pong + `224 B` `LIVE_MAP`) | `1,970 / 2,048 B reserved` (`78 B` free) |
| **Pure 6502 Batch Compute (`1.789773 MHz`, 100-Screen Stats)** | **`0.735 s`** mean (`1,314,948.44` cyc; `min 0.733 s` / `p95 0.736 s` / `max 0.737 s` — **`-11.7%`** vs. prior `0.832 s`) | **`0.568 s`** mean (`1,016,921.29` cyc; `min 0.567 s` / `p95 0.569 s` / `max 0.569 s` — **`-5.6%`** vs. prior `0.602 s`) |
| **Live 60-FPS Background Forge (Mesen 2 Measured)** | **`0.786 s`** (`1,406,301` cycles — **`-11.4%`** vs. `0.887 s`; **`2.4×` faster than `1.87 s` walk**, **`1.6×` faster than `1.24 s` sprint**) | **`0.603 s`** (`1,078,715` cycles — **`-5.3%`** vs. `0.636 s`; **`3.1×` faster than walk**, **`2.1×` faster than sprint**) |

---

## 4. Independent Dot-Accurate Mesen 2 Verification (`nes/verify_mesen.lua`)

Commands:

```bash
/Applications/Mesen.app/Contents/MacOS/Mesen --testRunner nes/verify_mesen.lua nes/super_giovanni_1985_nrom40k.nes
/Applications/Mesen.app/Contents/MacOS/Mesen --testRunner nes/verify_mesen.lua nes/super_giovanni_1986_unrom128k.nes
```

Measured headless **Mesen 2** results (randomized power-on RAM, dot-accurate 2A03 + 2C02 PPU, `AI AUTO-DEMO` through the tenth map upload):

| ROM | Exit Status | Stages Reached | Unique Maps | Boss Stages | Lives Remaining | Frame-sampled mean (`cyc / sec`) | Frame minimum SP | 2C02 Sprite Overflow | Stage 1 Bit Parity vs. Python Exact-Int |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`super_giovanni_1985_nrom40k.nes`** | `0` (`PASS`) | `10 / 10` | `10 / 10` | `2` (`STG 03` King, `STG 07` King) | `2 / 3` | `1,406,301` cyc (**`0.786 s`**) | `$F9` *(endFrame; instruction minimum `$EA`)* | `0` | **`224 / 224` (`100.000%`, Stage 1)** |
| **`super_giovanni_1986_unrom128k.nes`** | `0` (`PASS`) | `10 / 10` | `10 / 10` | `2` (`STG 03` Wyvern, `STG 07` King) | `1 / 3` | `1,078,715` cyc (**`0.603 s`**) | `$FB` *(endFrame; instruction minimum `$ED`)* | `0` | **`224 / 224` (`100.000%`, Stage 1)** |

Mesen counts map uploads at `endFrame`. The tenth upload marks entry into Stage 10. The script checks the reset vector to select the ROM reference. It compares all 224 Stage 1 tiles at `$0100–$01DF` with the repaired Python output for each ROM. It stops on a mismatch. Mesen samples the forge flag and SP once per frame. The cycle counter measures the interval between samples. Each endpoint can fall up to one frame after the flag changes.

The C audit tracks stack pushes at instruction level. Both ROMs reserve 32 B at `$01E0–$01FF`. The reset routine sets SP to `$FF`. NROM reached `$EA` (21 B). UNROM reached `$ED` (18 B). The 1,938 B of allocated data plus these depths give 1,959 B and 1,956 B. Each ROM reserves 1,970 B and leaves 78 B free.

---

## 5. Strict Silicon Compliance & Multi-Timing AI Demo Tests

### A) Cold-Boot, Soft-Reset, Timing Entropy & 50-Stage Uniqueness (`nes/test_nes_hardware_strict.c`)

```bash
clang -O2 -I. -Wall -Wextra -Werror nes/test_nes_hardware_strict.c -o /tmp/test_nes_strict && /tmp/test_nes_strict
```

The audit combines cold boots, soft resets, the 50-stage run and both start times. It checks slot 14 after DMA for both pickups and the hidden state on each popup path. It counts cycles from the scheduled start of VBlank. The last PPU write, including `$2001` and OAM DMA, must finish before cycle 2,273. The CPU can continue game logic during rendering. It must finish `RTI` before the next frame (29,780 cycles at minimum).

| ROM | Last PPU write | Full RTI | Max sprites per line | Minimum SP | Unique maps | Boss maps |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| NROM-256 | 1,230 | 4,111 | 6 | `$EA` | 50/50 | 11 |
| UNROM-128 | 1,203 | 4,200 | 6 | `$ED` | 50/50 | 13 |

Both ROMs passed 12 cold boots, six soft resets, the timing check and all nine pickup cases. All violation counters read zero.

### B) 40-Timing × 25-Stage AI Auto-Demo Stress Test (`nes/test_ai_demo_timings.c`)

```bash
clang -O3 -I. -Wall -Wextra -Werror nes/test_ai_demo_timings.c -o /tmp/test_ai_demo && /tmp/test_ai_demo 40 25 nes/super_giovanni_1985_nrom40k.nes nes/super_giovanni_1986_unrom128k.nes
```

Boots each ROM across `40` distinct `START`-press frames (`65..260`, step `5`) to test `40` distinct LFSR branches up to `25` continuous stages each (accurately classifying pit respawns separately from enemy and boss hits):
- **`NROM-256`:** `PASS` — `29 / 40` runs clear all 25 continuous stages (`go=11`, **`stuck=0`**, `915` total stages cleared, `4` pit deaths = `0.44%`/stage, `9` Mecha-King hits, `26` Storm-Wyvern/bolt hits, `6` regular enemy hits).
- **`UNROM-128`:** `PASS` — `24 / 40` runs clear all 25 continuous stages (`go=16`, **`stuck=0`**, `846` total stages cleared, `2` pit deaths = `0.24%`/stage, `7` Mecha-King hits, `42` Storm-Wyvern/bolt hits, `12` regular enemy hits).

---

## 6. Reproducibility Scope: ~35–40 s Smoke Verification vs. Full From-Zero Training

| Workflow | Command | Scope | Wall-Clock Time (Apple M4) |
| :--- | :--- | :--- | :---: |
| **7-Stage Smoke & Bit-Exact Rebuild** | `bash scripts/verify_from_scratch.sh` | Unit/contract tests, synthetic data gen, throwaway smoke training (GAN 2 ep, Tile-VAE 5 ep, Cond-VAE 5 ep + ONNX parity), browser production build + 200-chunk Micro-WASM marathon, strict ISO C99 compile, deterministic bit-for-bit ROM rebuild from `nes/weights/*.npz`, strict hardware suite, WASM launcher audio check (`44.1/48/96 kHz`) | **~35–40 s** |
| **Full Browser Decoder + QAT-INT4 Export** | `python src/conditioned_tile_vae.py --base_ch 24 --fc_bottleneck 64 --epochs 120 --seam_weight 3.0 --pipe_loss_weight 0.2 && python src/qat_int4_decoder.py --epochs 45 && python src/export_micro_wasm.py` | Full from-zero `c24_b64` training (`11,340` chunks), BN-folded QAT-INT4 fine-tuning, and C99 → WASM SIMD export | **~4–5 min** |
| **Full 6502 QAT Retraining (`NROM` + `UNROM`)** | `python nes/train_nes6502.py && python nes/build_nes6502_rom.py --verify --screens 8` | Full 110-epoch from-zero training of both weight-tied metatile 6502 decoders (`nrom32` + `unrom64`) and ROM compilation | **~13.8 min** (`~6.8 min` NROM, `~7.0 min` UNROM) |
| **Tile-Space VAE (4-Biome Strips)** | `python src/train_tile_vae.py --tilemap_dir data/giovanni_public/tilemaps --epochs 60 --batch_size 64` | Full 60-epoch training on tracked 60-level public set | **49.3 s** (MPS) |
| **Diagnostic RGB Pixel-DCGAN (Historical)** | `python src/train_gan.py --epochs 150 --refine --patchgan` | Historical diagnostic baseline (not shipped in browser or NES builds) | **~2 h** (MPS) |

---

## 7. Procedural 6502 Baseline Engineering Note

Because the synthetic training corpus (`data/giovanni_pro/tilemaps/`) comes from a deterministic procedural script (`src/create_giovanni_dataset.py`), porting that procedural rule set directly to 6502 assembly would require roughly `1–2 KiB` of PRG-ROM, execute in `< 5 ms`, and hit `100%` raw validity with zero guardrail edits. This project's engineering objective was not to replace procedural generation with a smaller rule script, but to test whether a **learned, data-trained neural decoder** can execute live inside unmodified 1985 `40 KiB` NROM-256 / `2 KiB` RAM limits with zero multiplications while producing genuine learned multi-tile structure (`59.2%` NROM / `55.0%` UNROM raw paired pipes, `91.5%` / `94.3%` raw `2×2` corpus match, `48.8%` / `55.8%` zero-edit raw screens, `99.8%` / `100.0%` NES-physics reachability) clearly separated from row-wise random noise (`0.0%` raw pipes, `79.4%` `2×2` match, `0.2%` zero-edit raw screens).
