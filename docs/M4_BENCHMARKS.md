# M4 Benchmark Dossier: Compression Frontier, Difficulty Control & 1,000-Chunk Marathon

All ONNX variants were trained on the 100% original `data/giovanni_pro/` dataset (180 levels, 11,340 seam-paired chunks) and measured in **single-threaded native CPU ONNX Runtime** (model file only, excluding the `14.5 MiB` browser runtime). The shipped browser engine (**Micro-WASM v2 QAT-INT4**) is measured separately in **Node.js V8 WASM SIMD** (reporting combined `.wasm` code + weights and evaluated under the stricter browser full-body 2-row-clearance seam validator).

## 1. Payload Size, Parity & Latency (500 Runs Single-Thread CPU ORT; 1,000 Runs V8 WASM)

| Variant | Payload Size | Argmax Parity | Latency `p50` | Latency `p95` | Latency `p99` | Latency `p99.9` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **c48_fp32** *(ONNX)* | `3.60 MiB` (`3,690 KiB`) | `100.00%` *(vs. FP32)* | `0.19 ms` | `0.23 ms` | `0.31 ms` | `0.46 ms` |
| **c48_int8** *(ONNX)* | `1.99 MiB` (`2,037 KiB`) | `99.85%` *(vs. FP32)* | `0.20 ms` | `0.22 ms` | `0.27 ms` | `0.31 ms` |
| **c32_fp32** *(ONNX)* | `2.09 MiB` (`2,141 KiB`) | `100.00%` *(vs. FP32)* | `0.11 ms` | `0.12 ms` | `0.15 ms` | `0.18 ms` |
| **c32_int8** *(ONNX)* | `1.02 MiB` (`1,040 KiB`) | `99.78%` *(vs. FP32)* | `0.11 ms` | `0.12 ms` | `0.18 ms` | `0.22 ms` |
| **c32_b96_int8** *(Low-Rank FC)* | `804.3 KiB` (`0.79 MiB`) | `99.82%` *(vs. FP32)* | `0.07 ms` | `0.07 ms` | `0.07 ms` | `0.09 ms` |
| **c24_b64_int8** *(BN-Folded ONNX Ref)* | **`456.0 KiB` (`0.45 MiB`)** | **`99.73%`** *(vs. FP32)* | **`0.05 ms`** *(CPU ORT)* | **`0.06 ms`** | **`0.06 ms`** | **`0.08 ms`** |
| **c16_b48_int8** *(Ultra-Tiny ONNX)* | **`221.9 KiB` (`0.22 MiB`)** | `99.71%` *(vs. FP32)* | **`0.04 ms`** *(CPU ORT)* | **`0.04 ms`** | **`0.04 ms`** | **`0.06 ms`** |
| **c24_b64 QAT-INT4 μWASM v2** *(historical build)* | **`98.40 KiB`** *(`91.53` weights + `6.87` WASM)* | **`100.00%`** *(`89,600/89,600` tiles & `800/800` telemetry vs. PyTorch QAT & scalar C99)* | **`0.068 ms`** *(V8 WASM)* | **`0.097 ms`** | **`0.204 ms`** | — |
| **c24_b64 QAT-INT4 μWASM v2** *(shipped)* | **`101.33 KiB`** (`10,031 B` code + `93,728 B` weights) | `89,600/89,600` tiles and `800/800` telemetry values | **`0.062 ms`** | `0.084 ms` | — | — |

## 2. 1,000-Chunk & 2,000-Chunk Endless Marathons (`14 × 32,000` / `64,000` Tiles) & Difficulty Control

> **Validator note:** Rows 1–7 below record the historical sweep produced by `src/benchmark_m4_pro.py` and `src/benchmark_cartridge_scale.py` under the earlier validator. Row 8 records the earlier 98.4 KiB `Micro-WASM v2` under the current stricter 2-row-clearance + virtual-exit BFS validator. For a strictly **like-for-like same-validator** comparison (including raw pre-repair metrics and a row-wise random noise baseline), run `./venv/bin/python src/benchmark_baselines.py` (summary in Section 2B below).

| Variant | First-Try Playable | Retried / Attempts *(in 1,000)* | Fallbacks | Broken Pipes | Unique Chunks | Difficulty `0.1 → 0.5 → 0.9` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **c48_fp32** *(early validator)* | **`88.6%`** | `47` (`50` tries) | `67` | **`0`** | **`93.4%`** | `0.09 → 0.32 → 0.45` |
| **c48_int8** *(early validator)* | **`88.8%`** | `47` (`51` tries) | `65` | **`0`** | **`93.6%`** | `0.09 → 0.32 → 0.44` |
| **c32_fp32** *(early validator)* | **`93.0%`** | `35` (`36` tries) | `35` | **`0`** | **`96.6%`** | `0.09 → 0.28 → 0.45` |
| **c32_int8** *(early validator)* | **`93.3%`** | `34` (`35` tries) | `33` | **`0`** | **`96.8%`** | `0.09 → 0.28 → 0.45` |
| **c32_b96_int8** *(early validator)* | **`91.0%`** | `65` tries | `25` | **`0`** | **`97.0%`** | `0.09 → 0.31 → 0.48` |
| **c24_b64_int8** *(early validator)* | **`89.9%`** | **`40` (`40` tries)** | `61` | **`0`** | **`93.7%`** | **`0.10 → 0.29 → 0.45`** |
| **c16_b48_int8** *(early validator)* | **`87.7%`** | `92` tries | `31` | **`0`** | **`95.1%`** | `0.10 → 0.23 → 0.46` |
| **c24_b64 QAT-INT4 μWASM v2** *(historical 98.4 KiB build, current validator)* | **`99.8%`** *(`998/1,000`; `1,995/2,000` = `99.75%`)* | **`2`** *(`2` extra tries; `5` in 2k)* | **`0`** *(`0` in 2k)* | **`0`** *(`0` floating)* | **`100.0%`** *(`2,000/2,000`)* | **`0.09 → 0.29 → 0.45`** |

### 2B. Controlled Same-Validator Comparison (`src/benchmark_baselines.py`)

Evaluated under the exact same current guardrail code, reporting both raw (zero-repair) and repaired metrics:

| Generator *(Same Validator)* | Raw Playable | Repaired Playable | Tiles Untouched *(Scr Edit)* | Raw Valid Pipes | Raw `2×2` Corpus |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Row-Wise Noise (`14×32`, 1k)** | `4.1%` | `99.6%` | `91.84%` *(100.0%)* | `0.0%` | `70.0%` |
| **`456 KiB` INT8 ONNX (`14×32`, 1k)** | `91.6%` | `99.4%` | `99.00%` *(75.9%)* | `70.0%` | `90.7%` |
| **Historical `98.4 KiB` QAT-INT4 μWASM (`14×32`, 1k)** | `90.8%` | `99.6%` | `98.91%` *(79.3%)* | `72.4%` | `90.0%` |

## 3. Live Browser Telemetry (Historical ONNX-WASM vs. Shipped Micro-WASM v2)

### A) Shipped Live Browser Engine (Micro-WASM v2 — `101.33 KiB`, 0 npm Runtime Deps)
Chromium measured the earlier build (`1440×900`, production build `web/dist/` = **`382.3 KiB`** total, **`297.1 KiB`** initial / `131.6 KiB` gzip):
- **Backend:** `micro-wasm` (`10,031 B` = `9.80 KiB` explicit SIMD128 kernel + `93,728 B` = `91.53 KiB` QAT-INT4 `GIO4` weights inside `128 KiB` WASM linear RAM)
- **Earlier browser boot:** **`6 ms`** warm cache (`0` console errors, `100%` HTTP 200)
- **V8 SIMD inference (shipped build)** took `0.062 ms` at p50, `0.074 ms` on average and `0.084 ms` at p95.
- **Earlier render and frame pacing:** **`0.3 ms`** pre-baked `WeakMap` chunk canvas, locked 60-Hz physics + 120Hz+ interpolation, neural-driven Super-Enemies & 2C02 weather FX.

### B) Historical Baseline (Early M5/M6 ONNX Runtime Web Build — `c32_int8`, `1.02 MiB` + `14.5 MiB` ORT)
Measured on `http://localhost:5173/` across 8 generated chunks (181 m, Overworld → Underground → Night):

| Browser Metric | Target | Early ONNX-WASM Baseline |
| :--- | :---: | :---: |
| **Backend** | ONNX WASM in Web Worker | `ONNX-WASM (1.02 MiB INT8)` |
| **Cold Model Load** | `< 2,000 ms` | `785 ms` *(Cache API thereafter)* |
| **Live Inference / Chunk** | `< 100 ms` | `avg 2.0 ms` \| `p95 3.0 ms` |
| **Seam Repair + BFS Check** | `< 5 ms` | `0.2 ms` |
| **Framerate & Memory** | `60 FPS`, max 4 chunks | `60 FPS` \| `4` active chunks |
| **Console Errors** | `0` | `0` |

## 4. Benchmark Scripts & Outputs

- **4-Variant Base Sweep (`c48`/`c32`):** `src/benchmark_m4_pro.py` → `generated/m4_pro/m4_pro_benchmarks.json`
- **Cartridge-Scale Sweep (`c24_b64`/`c16_b48`):** `src/benchmark_cartridge_scale.py`
- **Micro-WASM v2 Export, Parity & 1,000-Run Latency:** `src/export_micro_wasm.py`
- **Article Pareto Chart (`FIG. 07`):** `docs/assets/fig05_pareto_frontier.png` (generated by `src/build_giovanni_article_graphics.py`)
