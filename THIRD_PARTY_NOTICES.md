# Third-Party Notices

Endless Super Giovanni (`super-giovanni-llm`) is Copyright (c) 2026 Marsmensch <marsmensch+928334@users.noreply.github.com> and licensed under the MIT License (see [LICENSE](LICENSE)).

This repository uses the third-party components below during Python training, verification, or web builds. The shipped browser bundle (`web/dist/`) includes zero third-party npm runtime dependencies.

## Python Dependencies (`requirements.txt`)

| Component | Version | Author / Maintainer | License | Source URL |
| :--- | :--- | :--- | :--- | :--- |
| `torch` | `2.16.0` | PyTorch Team | BSD-3-Clause | https://github.com/pytorch/pytorch |
| `torchvision` | `0.29.2` | PyTorch Core Team | BSD-3-Clause | https://github.com/pytorch/vision |
| `numpy` | `2.5.5` | NumPy Developers | BSD-3-Clause | https://github.com/numpy/numpy |
| `tqdm` | `4.70.2` | Casper da Costa-Luis et al. | MPL-2.0 AND MIT | https://github.com/tqdm/tqdm |
| `matplotlib` | `3.11.2` | Matplotlib Development Team | PSF-based (Matplotlib License) | https://github.com/matplotlib/matplotlib |
| `Pillow` | `13.0.0` | Jeffrey A. Clark et al. | MIT-CMU (HPND) | https://github.com/python-pillow/Pillow |
| `onnx` | `1.24.0` | ONNX Contributors | Apache-2.0 | https://github.com/onnx/onnx |
| `onnxruntime` | `1.32.0` | Microsoft Corporation | MIT | https://github.com/microsoft/onnxruntime |
| `onnxscript` | `0.7.2` | Microsoft Corporation | MIT | https://github.com/microsoft/onnxscript |

## Web Build Dependencies (`web/package.json` / `web/package-lock.json`, devDependencies Only)

| Component | Version | Author / Maintainer | License | Source URL |
| :--- | :--- | :--- | :--- | :--- |
| `vite` | `6.4.6` | Evan You and Vite Contributors | MIT | https://github.com/vitejs/vite |
| `typescript` | `5.9.3` | Microsoft Corporation | Apache-2.0 | https://github.com/microsoft/TypeScript |
| `esbuild` | `0.25.12` | Evan Wallace | MIT | https://github.com/evanw/esbuild |
| `rollup` | `4.71.1` | Lukas Taegert-Atkinson et al. | MIT | https://github.com/rollup/rollup |
| `postcss` | `8.5.35` | Andrey Sitnik | MIT | https://github.com/postcss/postcss |

All 65 locked packages in `web/package-lock.json` use permissive licenses (62 MIT, 1 Apache-2.0, 1 ISC, 1 BSD-3-Clause). Run `npx license-checker --summary` inside `web/` to inspect the complete transitive list.

## Build Toolchains (User-Installed, Not Redistributed)

| Component | Author / Maintainer | License | Source URL |
| :--- | :--- | :--- | :--- |
| LLVM / Clang | LLVM Project | Apache-2.0 WITH LLVM-exception | https://github.com/llvm/llvm-project |
| Node.js | OpenJS Foundation | MIT | https://github.com/nodejs/node |

## Editorial Artwork and Trademarks

- Editorial diagrams in `docs/assets/` (`fig00_live_horizon_concept.png` through `fig04_jump_arc_kinematics.png`, and the framed showcase composite `endless_super_giovanni_live.png`) were created for this project with Google Gemini image generation and are distributed under the root [LICENSE](LICENSE).
- Programmatic charts and emulator captures in `docs/assets/` (`fig05_pareto_frontier.png`, `fig11_nes6502_ppu_proof.png`, `public_dataset_preview.png`, `tile_vae_multibiome.png`, and `super_giovanni_1985_6502_live.gif`) are generated directly by the project's own Python scripts and 2A03/2C02 emulator under the root [LICENSE](LICENSE).
- All sprites, tile renderers, synthetic datasets (`data/giovanni_public/`, `data/giovanni_pro/`), chiptune tracks, WebAssembly kernels, and NES 6502 ROMs are original works.
- *Super Mario Bros.* and *Nintendo Entertainment System (NES)* are trademarks of Nintendo Co., Ltd. This project is an independent educational work with no affiliation to Nintendo.
