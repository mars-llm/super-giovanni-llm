# Experiment Dossier: Super Giovanni — From Pixel-Space DCGAN to Playable Tile-Space Generation

All historical metrics below were recorded from local training logs (`metrics.csv` / `run_summary.json` / `scores.json`) on the same Apple M4 test machine. Optional local reference maps used only during early diagnostic Runs 1–3 (`data/raw/`, `data/train*`) remain strictly gitignored and never entered any shipped dataset or model.

---

## 1. Test Hardware & Software Stack

- **Hardware:** Apple M4, 32 GB Unified Memory (`arm64`)
- **OS:** macOS 15.6
- **Stack:** Python `3.14.11`, PyTorch `2.16.0` (Apple Silicon **MPS**), TorchVision `0.29.2`, Pillow `13.0.0`, NumPy `2.5.5`
- **Approach:** 100% trained from scratch — zero pretrained checkpoints or external foundation models

---

## 2. Datasets (Local Diagnostic vs. 100% Original Shipped Sets)

| Dataset | Contents | Footprint | License / Tracking |
| :--- | :--- | :---: | :--- |
| **Local Diagnostic (Runs 1–3 only)** | Classic reference strips cropped to `64×256` (`2,408` multi-biome / `1,845` Overworld patches) + 37 reference tilemaps | Local only | **Strictly local & gitignored** (`data/raw/`, `data/train*`) |
| **Public (`data/giovanni_public/`)** | 100% original procedural Super Giovanni levels + custom `16×16` pixel-art renderer (`src/create_giovanni_dataset.py`) | **60/60** playable `14×96` tilemaps (`81.5 KB`) + **240** crisp `64×256` PNGs (`255.8 KB`) + preview contact sheet (`29.8 KB`) = **`367.1 KB`** raw assets (`367,130 B`; `367.5 KB` incl. `dataset_info.json`) | **100% original** (tracked directly in Git) |
| **Pro Training (`data/giovanni_pro/`)** | Same procedural generator at `--num_levels 180` | **180/180** playable levels → **11,340** seam-paired `14×32` training chunks | **100% original** (trains shipped browser & NES models) |

---

## 3. Five Key Experiments Side by Side

| Metric | Run 1: Pixel-DCGAN (Baseline) | Run 2: Pixel-DCGAN (Overworld + TTUR) | Run 3: Pixel-DCGAN (Crisp v3) | Run 4: Tile-VAE (37 Reference Levels) | **Run 5: Tile-VAE (Original Public Giovanni, 60 Levels)** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Representation** | `64×256×3` RGB (`BOX`, **341** colors) | `64×256×3` RGB (`BOX`, **341** colors) | `64×256×3` RGB (`NEAREST`, **11** colors) | `14×32×10` Discrete Tiles + `16×16` Renderer | `14×32×10` Discrete Tiles + `16×16` Renderer |
| **Architecture** | Global-D (`1×1`) | Global-D (`1×1`) + TTUR | **PatchGAN-D (`65` logits) + `--refine`** | Conv-VAE (`nz=32`, 10 classes) | Conv-VAE (`nz=32`, 10 classes) |
| **Params (Gen / Decoder)** | 5.75M (8.54M total) | 5.75M (8.54M total) | 6.52M (9.32M total) | **733,770** (1.53M total) | **733,770** (1.53M total) |
| **Epochs & Wall Time (M4 MPS)** | 60 ep (**37m 49s**) | 150 ep (**1h 42m 30s**) | 150 ep (**1h 59m 33s**) | 80 ep (**71.2 s**) | 60 ep (**49.3 s**) |
| **Training Dynamics** | `D: 0.284 / G: 1.672` *(D saturated)* | `D: 0.343 / G: 1.485` | **`D: 1.098 / G: 0.722`** *(steady balance)* | `Recon: 0.014`, `Acc: 99.6%` | `Recon: 0.009`, **`Acc: 99.8%`** |
| **Quality Metric** | Top-50 reward mean: `0.8151` *(all: `0.7298`)* | Top-50 reward mean: `0.8662` *(all: `0.8141`)* | Top-50 reward mean: **`0.9045`** *(max `0.9531`)* | Raw playable: `40.6–54.6%` → **100%** filtered | **Validation batch: `16/16` (`100.0%`) playable** |
| **Generation Speed / Level** | ~35 ms (image only) | ~35 ms (image only) | ~45 ms (image only) | **2.2–3.2 ms** *(incl. render & check)* | **5.8 ms** *(incl. render & check)* |
| **Sharpness & Playability** | Soft + biome bleed, unplayable | Single-biome, still soft, unplayable | Clean sky, noisy sprites, unplayable | **100% pixel-exact & playable (4 biomes)** | **100% pixel-exact, playable & 100% original** |

*(Local 5-factor reward scorer `src/reward.py` calibration: real Overworld strips mean **`0.8799`**, uniform random noise `0.230`, solid black `0.400`.)*

---

## 4. Five Engineering Takeaways

1. **Bug-hunting before training saves hours:** An early generator silently produced `64×76` instead of `64×256`, `weights_init` overwrote `spectral_norm` hooks, and naive EMA corrupted `BatchNorm2d.num_batches_tracked` integer buffers and `spectral_norm` unit vectors (`weight_u`/`weight_v`) — all caught and locked behind regression tests in `tests/test_smoke.py`.
2. **The 341-color trap:** Downscaling `208 px → 64 px` (`3.25×`) with `BOX` averaging turned an exact **11-color** palette into **341 blended anti-aliased shades**. Switching to `--resample nearest` plus a **65-logit PatchGAN critic** and `--refine` block restored crisp 11-color strips and balanced `D/G` at `1.098 / 0.722`.
3. **Why pixel space hits a hard wall for games:** Predicting `49,152` continuous RGB floats wastes almost all capacity repainting `16×16` brick texture and produces zero collision geometry.
4. **Why Tile-VAE won in our runs:** While prior work (Volz et al., GECCO 2018) trained a WGAN on one-hot tile grids with careful tuning, our quick tile-space GAN collapsed (`D ≈ 0.04`). Switching to a **Tile-Space VAE** trained stably in **49.3 seconds** (60 epochs on M4, vs. ~2 hours for the 150-epoch RGB Pixel-GAN), enabled a compact `169,794`-parameter conditioned decoder (`c24_b64`), and delivered pixel-exact 4-biome art with free collision grids.
5. **Clean copyright hygiene from day one:** Rather than recoloring copyrighted maps, `src/create_giovanni_dataset.py` builds a **100% original `367.1 KB` public dataset** (`60/60` playable) and `180`-level pro set (`180/180` playable) directly from scratch.
