# Formal Verification & Reproducibility Dossier

This document maps every quantitative claim in Endless Super Giovanni to its exact implementation, automated test suite, and copy-paste reproduction command. All prose follows plain, verifiable reporting with explicit boundaries between automated verification and open physical-hardware checks.

---

## 1. Verification Boundaries (What Is Verified vs. Open)

| Target | Verification Environment | Status |
| :--- | :--- | :--- |
| **Python ML Pipelines, Validator & Contracts** | `tests/test_smoke.py`, `src/benchmark_baselines.py` | Verified locally & in GitHub Actions CI |
| **98.4 KiB Micro-WASM v2 (`giovanni_decoder.wasm` + `giovanni_weights_q4.bin`)** | V8 WASM SIMD (`Node.js`), scalar C99 reference, PyTorch QAT, Chromium live build | Verified (`89,600 / 89,600` empirical exact tile parity on the 200-chunk verification set; `800 / 800` telemetry parity; `5 / 2,240,000` float-tie diffs vs. PyTorch over 5,000 random draws due to integer-accumulate-then-scale vs. float-MAC rounding order) |
| **1985 `40 KiB` NROM-256 & 1986 `128 KiB` UNROM-128 ROMs (Internal Emulator)** | Instruction/cycle-timed Ricoh 2A03 + frame-snapshot 2C02 (`nes/nes6502_emu.c`), `nes/test_nes_hardware_strict.c`, `nes/test_ai_demo_timings.c` | Verified (`100.000%` deterministic bit-for-bit rebuild, `1,792/1,792` raw+repaired bit parity over 8 screens, `12/12` randomized cold boots, `6/6` live soft resets, `timing_entropy=PASS`, `50/50` unique endless stages) |
| **1985 `40 KiB` NROM-256 & 1986 `128 KiB` UNROM-128 ROMs (Independent Dot-Accurate Emulator)** | Headless **Mesen 2** (`--testRunner nes/verify_mesen.lua`) with randomized power-on RAM | Verified (`PASS` on both ROMs, `10/10` unique stages, `lives=3` unbroken, `spr_ovf=0`, `224/224` = `100.000%` Stage 1 bit parity vs. Python) |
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
| **Row-Wise Noise (`14×32`, 1k)** | `0 B` | `82.8%` | `97.7%` | `98.16%` | `99.5%` *(`0.5%`)* | `0.1%` | `79.3%` | — | — |
| **`456 KiB` INT8 ONNX (`14×32`, 1k)** | `456 KiB` *(+14.5 MiB ORT)* | `91.6%` | `99.4%` | `99.00%` | `75.9%` *(`24.1%`)* | `70.0%` | `93.5%` | — | — |
| **`98.4 KiB` QAT-INT4 μWASM (`14×32`, 1k)** | `98.4 KiB` *(zero deps)* | `90.8%` | `99.6%` | `98.91%` | `79.3%` *(`20.7%`)* | `72.4%` | `93.0%` | `100.0%` | — |
| **Row-Wise Noise (`14×16`, 400)** | `0 B` | `93.8%` | `96.2%` *(`94.5%` / `99.8%`)* | `97.98%` | `99.8%` *(`0.2%`)* | `0.0%` *(`8.0%`)* | `79.4%` | `100.0%` | `0 / 400` |
| **1985 `40 KiB` NROM-256 (`14×16`, 400)** | `32.0 KiB` *(whole ROM)* | **`94.2%`** | **`97.2%`** *(`97.0%` / **`99.5%`**)* | **`99.06%`** | **`58.5%`** *(**`41.5%`**)* | **`51.4%`** *(**`64.5%`**)* | **`90.1%`** | **`100.0%`** | **`0 / 400`** |
| **1986 `128 KiB` UNROM-128 (`14×16`, 400)** | `128 KiB` *(whole ROM)* | **`97.8%`** | **`99.0%`** *(`98.8%` / **`100.0%`**)* | **`99.64%`** | **`29.2%`** *(**`70.8%`**)* | **`71.4%`** *(**`83.5%`**)* | **`94.6%`** | `96.2%` | `9 / 400` *(all 9 empty flat; `0` non-trivial)* |
| **Procedural Corpus (`14×16`, 1,980)** | — | `99.2%` | `99.1%` *(— / `99.6%`)* | `99.15%` | `61.5%` *(`38.5%`)* | `94.3%` | `100.0%` | — | — |

*Note on playability vs. structural separation:* Because rows 12–13 are `94.3%` solid floor, even row-wise noise is `82.8%`–`93.8%` raw playable. Learned spatial structure separates clearly on multi-tile metrics: raw paired pipes (`51.4%` NROM, `71.4%` UNROM, `72.4%` μWASM vs. `0.0%`–`0.1%` noise), zero-broken-pipe raw screens (`64.5%` / `83.5%` vs. `8.0%`), zero-edit raw screens (`41.5%` / `70.8%` vs. `0.2%`), and raw `2×2` corpus match (`90.1%` / `94.6%` / `93.0%` vs. `79.3%`–`79.4%`). Under the measured 1-tile-tall 6502 NES-physics BFS (`_nes_6502_playable`), repaired reachability is `99.5%` (NROM), `100.0%` (UNROM), and `99.6%` (Procedural Corpus).

### Per-Pass 6502 Guardrail Edit Breakdown (1985 `NROM-256`, 400 Chained LFSR Screens = `89,600` Tiles)

| Guardrail Pass (`REPAIR_COMPLETE_6502`) | Screens Touched (`of 400`) | Tiles Changed (`of 89,600`) | Share of All Tiles |
| :--- | :---: | :---: | :---: |
| **Pass 1** — Strip unpaired horizontal pipe caps/shafts (`< >`, `[ ]`) | `142 / 400` (`35.5%`) | `288` | `0.32%` |
| **Pass 2** — Ground vertical pipe stems, height cap `<= 4`, pipe headroom | `113 / 400` (`28.2%`) | `504` | `0.56%` |
| **Pass 3** — Pit width cap `<= 3` & crisp 2-row ground crust | `38 / 400` (`9.5%`) | `68` | `0.08%` |
| **Pass 4A** — Spawn runway clearance (`cols 1..2`) | `45 / 400` (`11.2%`) | `46` | `0.05%` |
| **Pass 4A** — Right exit clearance (`col 15`) | `0 / 400` (`0.0%`) | `0` | `0.00%` |
| **Pass 4B** — Row-8 ceiling clearance (`rows 6..7`) | `2 / 400` (`0.5%`) | `2` | `0.002%` |
| **Pass 4C** — Pre-wall jump chimney (`col c-1`) | `25 / 400` (`6.2%`) | `33` | `0.04%` |
| **Net Total (100% Zero-Edit Raw Screens: `166 / 400` = `41.5%`)** | **`234 / 400` (`58.5%`)** | **`842` net (`0.94%`)** *(per-pass sum `941`; later passes overlap earlier edits)* | **`99.06%` untouched** |

---

## 3. Exact 6502 Architecture, Parameters & Compiled-vs-Table Breakdown

Both NES models are separate 5-layer convolutional decoders trained from scratch in `nes/train_nes6502.py` (not shrunk from the diagnostic `6.52M`-parameter RGB Pixel-GAN generator / `9.32M` total with critic). The final `d2` head uses weight-shared `2×2` metatile-equivariant pipe templates (`kx=1` for `<`/`[` on even columns tied identically to `kx=2` for `>`/`]` on odd columns, zeroing wrong-parity taps in the standard `ConvTranspose2d` tensor).

| Metric | 1985 `40 KiB` `NROM-256` (`nes6502_nrom32_v2.npz`) | 1986 `128 KiB` `UNROM-128` (`nes6502_unrom64_v2.npz`) |
| :--- | :---: | :---: |
| **Total Parameters (Weights + Biases)** | `34,126` (`33,920` weights + `206` biases) | `34,126` (`33,920` weights + `206` biases) |
| **Active Non-Zero Weights (Zero Sparsity)** | `12,339` (`63.6%` zero) | `15,304` (`54.9%` zero) |
| **Per-Layer Non-Zero (`fc0 / fc1 / d0 / d1 / d2`)** | `2,415 / 1,954 / 5,201 / 1,945 / 824` | `2,060 / 2,071 / 7,367 / 2,891 / 915` |
| **Locked Right Shifts (`fc0 / fc1 / d0 / d1 / d2`)** | `1 / 3 / 4 / 3 / 0` | `1 / 4 / 4 / 5 / 0` |
| **Compiled Into Unrolled 6502 `ADC`/`SBC` Opcodes** | `D1` + `D2`: **`2,769 / 12,339` (`22.4%` weights)** covering **`83,856 / 109,029` (`76.9%` runtime non-zero ops)** (`40/40` `D2_FINISH` inlined) | `FC1` + `D0` + `D1` + `D2`: **`13,244 / 15,304` (`86.5%` weights)** covering **`136,355 / 138,415` (`98.5%` runtime non-zero ops)** |
| **Loop-Decoded Multiply-Free Tables** | `FC0`, 2-bit `FC1`, `D0` (`23.1%` runtime ops, `0` multiplies) | `FC0` only (`1.5%` runtime ops, `0` multiplies) |
| **PRG-ROM Footprint** | `32,149 / 32,762 B` (`98.1%`, **`613 B` free**) | `92,866 / 131,072 B` (`70.9%`, incl. `8 KiB` CHR in Bank 6) |
| **Internal RAM Footprint (Stock `2,048 B`)** | `1,963 / 2,048 B` (`85 B` free; `1,152 B` AI ping-pong + `224 B` `LIVE_MAP`) | `1,963 / 2,048 B` (`85 B` free) |
| **Pure 6502 Batch Compute (`1.789773 MHz`)** | **`0.832 s`** (`1,489,636` cycles) | **`0.602 s`** (`1,077,001` cycles) |
| **Live 60-FPS Background Forge (Mesen 2 Measured)** | **`0.887 s`** (`1,588,293` cycles — **`2.1×` faster than `1.87 s` walk**, **`1.4×` faster than `1.24 s` sprint**) | **`0.636 s`** (`1,138,276` cycles — **`2.9×` faster than walk**, **`1.9×` faster than sprint**) |

---

## 4. Independent Dot-Accurate Mesen 2 Verification (`nes/verify_mesen.lua`)

Commands:

```bash
/Applications/Mesen.app/Contents/MacOS/Mesen --testRunner nes/verify_mesen.lua nes/super_giovanni_1985_nrom40k.nes
/Applications/Mesen.app/Contents/MacOS/Mesen --testRunner nes/verify_mesen.lua nes/super_giovanni_1986_unrom128k.nes
```

Measured headless **Mesen 2** results (randomized power-on RAM, dot-accurate 2A03 + 2C02 PPU, `AI AUTO-DEMO` across 10 continuous stages):

| ROM | Exit Status | Stages Cleared | Unique Stages | Boss Stages | Lives Remaining | Avg Live BG Forge (`cyc / sec`) | Min Stack Ptr | 2C02 Sprite Overflow | Stage 1 Bit Parity vs. Python Exact-Int |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`super_giovanni_1985_nrom40k.nes`** | `0` (`PASS`) | `10 / 10` | `10 / 10` | `2` (`STG 03` Wyvern, `STG 08` King) | `3 / 3` | `1,588,293` cyc (**`0.887 s`**) | `$F9` *(endFrame; true NMI peak `$EB`)* | `0` | **`224 / 224` (`100.000%`, Stage 1)** |
| **`super_giovanni_1986_unrom128k.nes`** | `0` (`PASS`) | `10 / 10` | `10 / 10` | `3` (`STG 03` King, `STG 07` Wyvern, `STG 10` King) | `3 / 3` | `1,138,276` cyc (**`0.636 s`**) | `$FB` *(endFrame; true NMI peak `$ED`)* | `0` | **`224 / 224` (`100.000%`, Stage 1)** |

*Note on Mesen `min_sp`:* `verify_mesen.lua` samples `cpu.sp` on `endFrame` (scanline 240, outside NMI), whereas instruction-level `test_nes_hardware_strict.c` records true peak depth inside `NMI_GAME_TICK` (`$EB` NROM / `$ED` UNROM, both `>= $E0`).

---

## 5. Strict Silicon Compliance & Multi-Timing AI Demo Tests

### A) Cold-Boot, Soft-Reset, Timing Entropy & 50-Stage Uniqueness (`nes/test_nes_hardware_strict.c`)

```bash
clang -O2 -I. -Wall -Wextra -Werror nes/test_nes_hardware_strict.c -o /tmp/test_nes_strict && /tmp/test_nes_strict
```

Observed output:
- **`NROM-256`:** `cold_boots=12/12(bit-exact) soft_reset=6/6 timing_entropy=PASS endless=50/50(uniq=50,boss=12) uninit=0 bad_ppu=0 mid2001=0 oam_decay=0 bank7=0 nmi_vbl=1319/2273 max_spr=7/8(ovf=0) min_sp=$EB`
- **`UNROM-128`:** `cold_boots=12/12(bit-exact) soft_reset=6/6 timing_entropy=PASS endless=50/50(uniq=50,boss=12) uninit=0 bad_ppu=0 mid2001=0 oam_decay=0 bank7=0 nmi_vbl=1200/2273 max_spr=7/8(ovf=0) min_sp=$ED`

### B) 40-Timing × 25-Stage AI Auto-Demo Stress Test (`nes/test_ai_demo_timings.c`)

```bash
clang -O3 -I. -Wall -Wextra -Werror nes/test_ai_demo_timings.c -o /tmp/test_ai_demo && /tmp/test_ai_demo 40 25
```

Boots each ROM across `40` distinct `START`-press frames (`65..260`, step `5`) to test `40` distinct LFSR branches up to `25` continuous stages each (accurately classifying pit respawns separately from enemy and boss hits):
- **`NROM-256`:** `PASS` — `25 / 40` runs clear all 25 continuous stages (`go=15`, **`stuck=0`**, `857` total stages cleared, `7` pit deaths = `0.8%`/stage, `6` Mecha-King hits, `26` Storm-Wyvern/bolt hits, `18` regular enemy hits).
- **`UNROM-128`:** `PASS` — `28 / 40` runs clear all 25 continuous stages (`go=12`, **`stuck=0`**, `925` total stages cleared, **`0` pit deaths**, `10` Mecha-King hits, `36` Storm-Wyvern/bolt hits, `6` regular enemy hits).

---

## 6. Reproducibility Scope: ~35–40 s Smoke Verification vs. Full From-Zero Training

| Workflow | Command | Scope | Wall-Clock Time (Apple M4) |
| :--- | :--- | :--- | :---: |
| **7-Stage Smoke & Bit-Exact Rebuild** | `bash scripts/verify_from_scratch.sh` | Unit/contract tests, synthetic data gen, throwaway smoke training (GAN 2 ep, Tile-VAE 5 ep, Cond-VAE 5 ep + ONNX parity), browser production build + 200-chunk Micro-WASM marathon, strict ISO C99 compile, deterministic bit-for-bit ROM rebuild from `nes/weights/*.npz`, strict hardware suite, WASM launcher audio check (`44.1/48/96 kHz`) | **~35–40 s** |
| **Full Browser Decoder + QAT-INT4 Export** | `python src/conditioned_tile_vae.py --base_ch 24 --fc_bottleneck 64 --epochs 120 --seam_weight 3.0 --pipe_loss_weight 0.2 && python src/qat_int4_decoder.py --epochs 45 && python src/export_micro_wasm.py` | Full from-zero `c24_b64` training (`11,340` chunks), BN-folded QAT-INT4 fine-tuning, and C99 → WASM SIMD export | **~4–5 min** |
| **Full 6502 QAT Retraining (`NROM` + `UNROM`)** | `python nes/train_nes6502.py && python nes/build_nes6502_rom.py --verify --screens 8` | Full 110-epoch from-zero training of both weight-tied metatile 6502 decoders (`nrom32` + `unrom64`) and ROM compilation | **~7.3 min** (`~3.0 min` NROM, `~4.3 min` UNROM) |
| **Tile-Space VAE (4-Biome Strips)** | `python src/train_tile_vae.py --tilemap_dir data/giovanni_public/tilemaps --epochs 60 --batch_size 64` | Full 60-epoch training on tracked 60-level public set | **49.3 s** (MPS) |
| **Diagnostic RGB Pixel-DCGAN (Historical)** | `python src/train_gan.py --epochs 150 --refine --patchgan` | Historical diagnostic baseline (not shipped in browser or NES builds) | **~2 h** (MPS) |

---

## 7. Procedural 6502 Baseline Engineering Note

Because the synthetic training corpus (`data/giovanni_pro/tilemaps/`) comes from a deterministic procedural script (`src/create_giovanni_dataset.py`), porting that procedural rule set directly to 6502 assembly would require roughly `1–2 KiB` of PRG-ROM, execute in `< 5 ms`, and hit `100%` raw validity with zero guardrail edits. This project's engineering objective was not to replace procedural generation with a smaller rule script, but to test whether a **learned, data-trained neural decoder** can execute live inside unmodified 1985 `40 KiB` NROM-256 / `2 KiB` RAM limits with zero multiplications while producing genuine learned multi-tile structure (`51.4%–71.4%` raw paired pipes, `90.1%–94.6%` raw `2×2` corpus match, `41.5%–70.8%` zero-edit raw screens, `99.5%–100.0%` NES-physics reachability, and `0 / 400` non-trivial memorized windows) clearly separated from row-wise random noise (`0.0%` raw pipes, `79.4%` `2×2` match, `0.2%` zero-edit raw screens).
