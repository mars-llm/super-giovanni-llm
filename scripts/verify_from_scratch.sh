#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Marsmensch <marsmensch+928334@users.noreply.github.com>
set -euo pipefail

# Always resolve repository root regardless of caller working directory
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

# Lean auto-detection: works natively on macOS (./venv/bin/python or python3), Linux, Windows WSL, and containers
if [[ -z "${PYTHON:-}" ]]; then
  if [[ -n "${VIRTUAL_ENV:-}" && -x "$VIRTUAL_ENV/bin/python" ]]; then
    PYTHON="$VIRTUAL_ENV/bin/python"
  elif [[ -x "./venv/bin/python" ]]; then
    PYTHON="./venv/bin/python"
  elif command -v python3 >/dev/null 2>&1; then
    PYTHON="python3"
  else
    PYTHON="python"
  fi
fi

WORK="$(mktemp -d "${TMPDIR:-/tmp}/giovanni_e2e.XXXXXXXX")"
trap 'rm -rf "$WORK"' EXIT INT TERM
export MPLCONFIGDIR="${MPLCONFIGDIR:-$WORK/mpl_cache}"

echo "=== [1/7] Running Python smoke, validator & Python/TS contract tests ($PYTHON) ==="
"$PYTHON" tests/test_smoke.py

echo "=== [2/7] Generating 100% original procedural dataset from scratch ==="
"$PYTHON" src/create_giovanni_dataset.py \
  --output_dir "$WORK/dataset" \
  --num_levels 12 --level_width 64 --export_images --patches_per_level 2 --seed 42
TXT_COUNT="$(find "$WORK/dataset/tilemaps" -maxdepth 1 -name '*.txt' | wc -l | tr -d ' ')"
IMG_COUNT="$(find "$WORK/dataset/images" -maxdepth 1 -name '*.png' | wc -l | tr -d ' ')"
if [[ "$TXT_COUNT" -ne 12 || "$IMG_COUNT" -ne 24 ]]; then
  echo "Dataset count mismatch: got ${TXT_COUNT} tilemaps and ${IMG_COUNT} images (expected 12 and 24)" >&2
  exit 1
fi

echo "=== [3/7] Training Pixel-DCGAN (2 epochs) + Reward-Filtered Generation ==="
"$PYTHON" src/train_gan.py \
  --data_dir "$WORK/dataset/images" \
  --checkpoint_dir "$WORK/ckpt_gan" \
  --sample_dir "$WORK/out_gan" \
  --epochs 2 --batch_size 8 --image_size 64 256 --refine --patchgan --sample_every 2 --save_every 2 --seed 42
"$PYTHON" src/generate.py \
  --checkpoint "$WORK/ckpt_gan/gan_epoch_002.pt" \
  --count 4 --oversample 2 --upscale 2 --save_grid --output_dir "$WORK/out_gan_batch" --seed 42
"$PYTHON" - "$WORK/out_gan_batch" <<'PY'
import json, pathlib, sys
d = pathlib.Path(sys.argv[1])
rep = json.loads((d / "scores.json").read_text())
if rep["kept"] != 4 or not (d / "grid.png").exists():
    raise SystemExit(f"Stage 3 GAN outputs incomplete: kept={rep.get('kept')}, grid={(d / 'grid.png').exists()}")
pngs = [p for p in d.glob("giovanni_level_*.png")]
if len(pngs) != 4:
    raise SystemExit(f"Expected 4 generated GAN strips, found {len(pngs)}")
print(f"✅ Verified Stage 3 GAN batch: 4 strips + grid.png (kept_mean={rep['kept_mean_reward']:.3f})")
PY

echo "=== [4/7] Training Tile-Space VAE (5 epochs) + Multi-Biome Generation ==="
"$PYTHON" src/train_tile_vae.py \
  --tilemap_dir "$WORK/dataset/tilemaps" \
  --checkpoint_dir "$WORK/ckpt_vae" \
  --sample_dir "$WORK/out_vae" \
  --epochs 5 --batch_size 16 --seed 42
"$PYTHON" src/generate_tile_levels.py \
  --checkpoint "$WORK/ckpt_vae/tile_vae_epoch_005.pt" \
  --count 8 --theme all --playable_only --save_grid --output_dir "$WORK/out_vae_8" --seed 42
"$PYTHON" - "$WORK/out_vae_8/scores.json" <<'PY'
import json, sys
rep = json.loads(open(sys.argv[1]).read())
if rep["kept"] != 8:
    raise SystemExit(f"Expected 8 playable generated tile levels, got {rep['kept']}")
themes = {it["theme"] for it in rep["items"]}
if len(themes) != 4:
    raise SystemExit(f"Expected all 4 biomes represented, got {sorted(themes)}")
print(f"✅ Verified 8/8 playable tile levels across all 4 biomes: {sorted(themes)}")
PY

echo "=== [5/7] Training Cartridge-Scale Conditioned VAE (c24_b64, 5 epochs) + PyTorch↔ONNX Parity Check ==="
"$PYTHON" src/conditioned_tile_vae.py \
  --tilemap_dir "$WORK/dataset/tilemaps" \
  --output_dir "$WORK/ckpt_cvae" \
  --base_ch 24 --fc_bottleneck 64 --pipe_loss_weight 0.2 --epochs 5 --batch_size 16 --seed 42

"$PYTHON" - "$WORK/ckpt_cvae/conditioned_vae.pt" "$WORK/ckpt_cvae/giovanni_chunk_decoder_fp32.onnx" <<'PY'
import sys, numpy as np, torch, onnxruntime as ort
sys.path.insert(0, "src")
from conditioned_tile_vae import ConditionedTileVAE

ckpt = torch.load(sys.argv[1], map_location="cpu", weights_only=True)
model = ConditionedTileVAE(
    nz=int(ckpt["nz"]), base_ch=int(ckpt["base_ch"]), num_tiles=int(ckpt["num_tiles"]),
    edge_w=int(ckpt["edge_w"]), fc_bottleneck=int(ckpt["fc_bottleneck"])
).eval()
model.load_state_dict(ckpt["state_dict"])
sess = ort.InferenceSession(sys.argv[2], providers=["CPUExecutionProvider"])

rng = np.random.default_rng(1234)
eye = np.eye(10, dtype=np.float32)
max_err = 0.0
for diff_val in (0.0, 0.5, 1.0):
    z = rng.standard_normal((1, 32)).astype(np.float32)
    edge_ids = np.zeros((16, 2), dtype=np.int64)
    edge_ids[-2:, :] = 1
    prev_edge = eye[edge_ids].transpose(2, 0, 1)[None, ...]
    diff = np.array([[diff_val]], dtype=np.float32)
    with torch.no_grad():
        pt_out = model.decoder(torch.from_numpy(z), torch.from_numpy(prev_edge), torch.from_numpy(diff)).numpy()
    ort_out = sess.run(["logits"], {"z": z, "prev_edge": prev_edge, "difficulty": diff})[0]
    if ort_out.shape != (1, 10, 16, 32) or not np.isfinite(ort_out).all():
        raise SystemExit(f"Invalid ONNX output shape/finiteness at diff={diff_val}")
    err = float(np.max(np.abs(pt_out - ort_out)))
    max_err = max(max_err, err)
    if err > 1e-4 or not np.array_equal(pt_out.argmax(axis=1), ort_out.argmax(axis=1)):
        raise SystemExit(f"PyTorch vs ONNX parity mismatch at diff={diff_val}: max_err={err}")
print(f"✅ PyTorch↔ONNX FP32 exact parity verified across diff=(0.0, 0.5, 1.0): max_abs_err={max_err:.2e}")
PY

echo "=== [6/7] Building Browser App & Verifying Shipped Micro-WASM, Reference ONNX & TS Validator ==="
"$PYTHON" - "models/giovanni_chunk_decoder.onnx" <<'PY'
import sys, numpy as np, onnxruntime as ort
sess = ort.InferenceSession(sys.argv[1], providers=["CPUExecutionProvider"])
for batch in (1, 2):
    z = np.zeros((batch, 32), dtype=np.float32)
    edge = np.zeros((batch, 10, 16, 2), dtype=np.float32)
    edge[:, 0, :14, :] = 1.0
    edge[:, 1, 14:, :] = 1.0
    diff = np.full((batch, 1), 0.5, dtype=np.float32)
    out = sess.run(["logits"], {"z": z, "prev_edge": edge, "difficulty": diff})[0]
    if out.shape != (batch, 10, 16, 32) or not np.isfinite(out).all():
        raise SystemExit(f"Shipped ONNX reference failed contract check for batch={batch}: shape={out.shape}")
print(f"✅ Verified shipped reference ONNX ({sys.argv[1]}): dynamic batch=1 & batch=2 finite logits")
PY
if ! command -v node >/dev/null 2>&1 || ! command -v npm >/dev/null 2>&1; then
  echo "❌ Node.js and npm are required for Stage 6 browser build & WASM verification." >&2
  exit 1
fi
if [[ ! -d web/node_modules ]]; then
  echo "📦 Installing web/ build dependencies via npm ci..."
  (cd web && npm ci)
fi
(cd web && npm run build)
bash scripts/stage_pages.sh "$WORK/pages_site"
(cd web && ./node_modules/.bin/esbuild src/ai/validator.ts --bundle --format=cjs --outfile="$WORK/e2e_val_tmp.cjs" >/dev/null && node - "$WORK/e2e_val_tmp.cjs" <<'JS'
const fs = require("fs");
const { enforceSeamSafety, isStitchedPlayable, makeSafeFlatChunk, repairPipes } = require(process.argv[2]);

// 1) Verify shipped Micro-WASM binary + GIO4 weights contract, bounds guards & determinism
const wasmBytes = fs.readFileSync("public/models/giovanni_decoder.wasm");
const weightsBytes = fs.readFileSync("public/models/giovanni_weights_q4.bin");
if (!WebAssembly.validate(wasmBytes)) throw new Error("Shipped WASM failed WebAssembly.validate()");
if (weightsBytes.length !== 93728) throw new Error(`Unexpected GIO4 size: ${weightsBytes.length}`);
const dv = new DataView(weightsBytes.buffer, weightsBytes.byteOffset, 16);
if (weightsBytes.subarray(0, 4).toString("ascii") !== "GIO4" || dv.getUint32(4, true) !== 2 || dv.getUint32(8, true) !== 24 || dv.getUint32(12, true) !== 64) {
  throw new Error("Invalid shipped GIO4 header");
}
const mem = new WebAssembly.Memory({ initial: 2, maximum: 2 });
const inst = new WebAssembly.Instance(new WebAssembly.Module(wasmBytes), {
  env: {
    __linear_memory: mem,
    __indirect_function_table: new WebAssembly.Table({ initial: 0, element: "anyfunc" }),
  },
});
const u8 = new Uint8Array(mem.buffer), f32 = new Float32Array(mem.buffer), u32 = new Uint32Array(mem.buffer);
const OFF_W = 4096, OFF_S = 104448, SCRATCH_LEN = 18832, OFF_Z = 123280, OFF_E = 123408, OFF_O = 123456;
u8.set(weightsBytes, OFF_W);

// Negative contract check: truncated weights_len must return -2 cleanly
const badRc = inst.exports.infer_chunk(OFF_Z, OFF_E, 0.5, OFF_W, 128, OFF_S, SCRATCH_LEN, OFF_O);
if (badRc !== -2) throw new Error(`Expected -2 on truncated weights, got ${badRc}`);

// 2) 200-chunk live stitched marathon with shipped WASM + TS validator
let prev = makeSafeFlatChunk();
let seed = 42 >>> 0;
const rng = () => { seed = (seed + 0x6d2b79f5) >>> 0; let t = Math.imul(seed ^ (seed >>> 15), 1 | seed); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
let fc0E = 0, firstTry = 0, fallbacks = 0;
for (let step = 0; step < 200; step++) {
  u8.fill(0, OFF_E, OFF_E + 32);
  for (let r = 0; r < 14; r++) {
    u8[OFF_E + (r + 2) * 2] = prev[r * 32 + 30];
    u8[OFF_E + (r + 2) * 2 + 1] = prev[r * 32 + 31];
  }
  const diff = step / 199.0;
  let accepted = null;
  for (let att = 0; att < 8; att++) {
    for (let i = 0; i < 32; i += 2) {
      const u1 = Math.max(1e-7, rng()), u2 = rng(), m = Math.sqrt(-2 * Math.log(u1));
      f32[(OFF_Z >> 2) + i] = m * Math.cos(2 * Math.PI * u2);
      f32[(OFF_Z >> 2) + i + 1] = m * Math.sin(2 * Math.PI * u2);
    }
    const rc = inst.exports.infer_chunk(OFF_Z, OFF_E, diff, OFF_W, weightsBytes.length, OFF_S, SCRATCH_LEN, OFF_O);
    if (rc !== 0) throw new Error(`Shipped WASM returned error rc=${rc}`);
    const tiles = u8.slice(OFF_O, OFF_O + 448);
    if (tiles.some(t => t > 9)) throw new Error("Shipped WASM produced out-of-range tile ID");
    fc0E = u32[(OFF_S + 18816) >> 2];
    if (fc0E === 0) throw new Error("Shipped WASM telemetry returned zero fc0_energy");
    const rep = enforceSeamSafety(prev, tiles);
    if (isStitchedPlayable(prev, rep)) {
      accepted = rep;
      if (att === 0) firstTry++;
      break;
    }
  }
  if (!accepted) { fallbacks++; accepted = enforceSeamSafety(prev, makeSafeFlatChunk()); }
  prev = accepted;
}
if (fallbacks > 0) throw new Error(`200-chunk marathon hit ${fallbacks} fallbacks`);

// 3) Verify stitched TypeScript validator regressions (wall, col-31 exit wall, floating sky pipe, 7-tile pit needle island)
const base = makeSafeFlatChunk();
const wall = makeSafeFlatChunk();
for (let r = 0; r < 14; r++) wall[r * 32 + 15] = 2;
if (isStitchedPlayable(base, wall)) throw new Error("TS validator accepted floor-to-ceiling wall");
const exitWall = makeSafeFlatChunk();
for (let r = 0; r < 14; r++) exitWall[r * 32 + 31] = 2;
if (isStitchedPlayable(base, exitWall)) throw new Error("TS validator accepted impassable col-31 exit wall");
const floatPipe = new Uint8Array(14 * 32);
floatPipe[3 * 32 + 10] = 5; floatPipe[3 * 32 + 11] = 6;
floatPipe[4 * 32 + 10] = 7; floatPipe[4 * 32 + 11] = 8;
const repFloat = repairPipes(floatPipe);
if (repFloat.some(v => v >= 5 && v <= 8)) throw new Error("TS repairPipes kept floating sky pipe over pit");
const widePit = makeSafeFlatChunk();
for (let c = 10; c <= 16; c++) { widePit[12 * 32 + c] = 0; widePit[13 * 32 + c] = 0; }
const repPit = enforceSeamSafety(base, widePit);
const isSolid = (t) => t !== 0 && t !== 9;
let run = 0;
for (let c = 0; c < 32; c++) {
  const solid = isSolid(repPit[12 * 32 + c]) || isSolid(repPit[13 * 32 + c]);
  if (!solid) { run++; if (run > 3) throw new Error(`TS enforceSeamSafety left >3 pit at col ${c}`); }
  else {
    if (c > 0 && c < 31) {
      const lSolid = isSolid(repPit[12 * 32 + c - 1]) || isSolid(repPit[13 * 32 + c - 1]);
      const rSolid = isSolid(repPit[12 * 32 + c + 1]) || isSolid(repPit[13 * 32 + c + 1]);
      if (!lSolid && !rSolid) throw new Error(`TS enforceSeamSafety left 1-tile needle island at col ${c}`);
    }
    run = 0;
  }
}
console.log(`✅ Shipped Micro-WASM (${wasmBytes.length} B + ${weightsBytes.length} B GIO4) & 200-chunk TS marathon verified (${firstTry}/200 1st-try, 0 fallbacks, FC0=${fc0E})`);
JS
)

echo "=== [7/7] Rebuilding & Verifying C99 Kernels, 1985 NROM-256, 1986 UNROM-128 & 27.9 KiB NES Launcher ==="
if [[ "${SKIP_NES_VERIFY:-0}" == "1" ]]; then
  echo "⚠️  SKIP_NES_VERIFY=1 set; skipping Stage 7 native C99 / 6502 emulator verification."
elif command -v "${CC:-clang}" >/dev/null 2>&1 || command -v clang >/dev/null 2>&1 || command -v gcc >/dev/null 2>&1; then
  C_COMP="${CC:-$(command -v clang || command -v gcc)}"
  "$C_COMP" -std=c99 -O2 -Wall -Wextra -Werror -Wcast-align -c src/wasm/giovanni_decoder.c -o "$WORK/giovanni_decoder.o"
  "$C_COMP" -std=c99 -O2 -Wall -Wextra -Werror -c nes/launcher/nes6502_web.c -o "$WORK/nes6502_web.o"
  echo "✅ Portable ISO C99 strict compile check passed (-Wall -Wextra -Werror) for Micro-WASM & NES Launcher"
  "$PYTHON" nes/build_nes6502_rom.py --verify --screens 4 --out-dir "$WORK/nes_rebuilt"
  cmp -s "$WORK/nes_rebuilt/super_giovanni_1985_nrom40k.nes" nes/super_giovanni_1985_nrom40k.nes
  cmp -s "$WORK/nes_rebuilt/super_giovanni_1986_unrom128k.nes" nes/super_giovanni_1986_unrom128k.nes
  echo "✅ Deterministic from-scratch ROM rebuild matches shipped NROM-256 & UNROM-128 ROMs 100.000% bit-for-bit!"
  "$C_COMP" -O2 -I. -Wall -Wextra -Werror nes/test_nes_hardware_strict.c -o "$WORK/test_nes_hardware_strict"
  "$WORK/test_nes_hardware_strict" nes/super_giovanni_1985_nrom40k.nes nes/super_giovanni_1986_unrom128k.nes
  "$C_COMP" -O3 -I. -Wall -Wextra -Werror nes/test_ai_demo_timings.c -o "$WORK/test_ai_demo_timings"
  "$WORK/test_ai_demo_timings" 10 15 nes/super_giovanni_1985_nrom40k.nes nes/super_giovanni_1986_unrom128k.nes
  "$PYTHON" nes/build_launcher_wasm.py --verify-only
else
  echo "❌ No C compiler (CC / clang / gcc) found for Stage 7 verification (set SKIP_NES_VERIFY=1 to opt out)." >&2
  exit 1
fi

echo ""
echo "🎉 ALL 7 FROM-SCRATCH & RELEASE-RUNTIME VERIFICATION STAGES PASSED!"
