# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Marsmensch <marsmensch+928334@users.noreply.github.com>
"""
Export & Compile Endless Super Giovanni's Sub-100 KiB Zero-Dependency C99 -> WebAssembly SIMD Engine (v2 / GIO4).

1. Loads QAT-trained BN-folded c24_b64 decoder (`folded_qat4_decoder.pt`), validates exact [4,4,4,4,8]
   precision & architecture metadata, and packs little-endian GIO4 weights (93,728 bytes = 91.53 KiB).
2. Compiles `src/wasm/giovanni_decoder.c` via LLVM clang --target=wasm32 (-std=c99, -Os, -msimd128,
   -mnontrapping-fptoint, -fno-math-errno), verifies ZERO R_WASM_ relocations, strips custom sections,
   AND verifies clean portable scalar C99 compilation (`-std=c99 -Wall -Wextra -Werror -Wcast-align`).
3. Runs all verification in an isolated temporary directory BEFORE promoting outputs:
   - WebAssembly.validate() & import hygiene
   - Exact 89,600 / 89,600 (100.0000%) tile parity vs. PyTorch FoldedQATDecoder across ALL 10 prev_edge_ids (0..9)
   - Exact 89,600 / 89,600 (100.0000%) tile AND 4-word telemetry parity between WASM SIMD128 & portable scalar C99
   - Negative contract tests (bad header -4, truncated lengths -2, unaligned scratch -3, NaN/Inf/OOB sanitization)
   - 1,000-run V8 WASM SIMD latency benchmark
   Only after ALL checks pass are `giovanni_decoder.wasm` and `giovanni_weights_q4.bin` atomically promoted with rollback!
"""
from __future__ import annotations

import argparse
import json
import os
import shlex
import shutil
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from conditioned_tile_vae import ConditionedTileVAE, EDGE_W
from qat_int4_decoder import FoldedQATDecoder
from tile_vocab import CHAR_TO_IDX, GAMEPLAY_H, GAN_H, NUM_TILES, evaluate_tile_grid, repair_pipes

EXPECTED_GIO4_BYTES = 93728
EXPECTED_BITS = [4, 4, 4, 4, 8]


def _quantize_sym_per_ch(w: np.ndarray, bits: int) -> tuple[np.ndarray, np.ndarray]:
    """Symmetric per-output-channel quantization along axis 0 (strict float32 matching PyTorch QAT!)."""
    if bits < 2 or bits > 8:
        raise ValueError(f"Unsupported symmetric quantization bit-width {bits}; expected 2..8")
    qmax = np.float32((1 << (bits - 1)) - 1)
    w32 = np.asarray(w, dtype=np.float32)
    if not np.isfinite(w32).all():
        raise ValueError("Non-finite weight tensor encountered in _quantize_sym_per_ch")
    flat = w32.reshape(w32.shape[0], -1)
    max_abs = np.max(np.abs(flat), axis=1).astype(np.float32)
    scales = np.where(max_abs > np.float32(1e-8), max_abs / qmax, np.float32(1.0)).astype("<f4")
    q = np.clip(np.round(flat / scales[:, None].astype(np.float32)), -int(qmax), int(qmax)).astype(np.int8)
    return q.reshape(w32.shape), scales


def _pack_int4_simd16(q_int8: np.ndarray) -> np.ndarray:
    """
    Pack signed int4 values (stored in int8 [-7..7]) in 16-element SIMD blocks:
      byte[k] = (q[k] & 0x0F) | ((q[k+8] & 0x0F) << 4)   for k = 0..7
    """
    flat = np.ascontiguousarray(q_int8, dtype=np.int8).reshape(-1)
    if flat.size % 16 != 0:
        raise RuntimeError(f"INT4 SIMD16 packing requires multiple of 16 elements, got {flat.size}")
    blocks = flat.reshape(-1, 16)
    lo = blocks[:, :8].astype(np.uint8) & 0x0F
    hi = (blocks[:, 8:].astype(np.uint8) & 0x0F) << 4
    return np.ascontiguousarray(lo | hi, dtype=np.uint8).reshape(-1)


def load_folded_qat_decoder(qat_pt: Path) -> tuple[FoldedQATDecoder, dict[str, np.ndarray]]:
    """Load QAT BN-folded decoder checkpoint and verify exact architecture & [4,4,4,4,8] precision contract."""
    if not qat_pt.exists():
        raise FileNotFoundError(f"QAT checkpoint not found: {qat_pt}")
    ckpt = torch.load(qat_pt, map_location="cpu", weights_only=True)
    bits = ckpt.get("bits")
    if bits is None or list(bits) != EXPECTED_BITS:
        raise RuntimeError(f"Incompatible QAT checkpoint bit-widths {bits}; expected {EXPECTED_BITS}")
    for key, want in (("nz", 32), ("base_ch", 24), ("fc_bottleneck", 64), ("edge_w", EDGE_W)):
        if key in ckpt and int(ckpt[key]) != want:
            raise RuntimeError(f"Incompatible QAT checkpoint {key}={ckpt[key]}; GIO4 v2 requires {want}")

    base_vae = ConditionedTileVAE(nz=32, base_ch=24, num_tiles=NUM_TILES, edge_w=EDGE_W, fc_bottleneck=64)
    dec = FoldedQATDecoder(base_vae.decoder)
    dec.load_state_dict(ckpt["state_dict"])
    dec.eval()
    print(f"Loaded QAT BN-folded INT4 decoder: {qat_pt} (bits={bits}, QAT Acc={ckpt.get('best_acc_pct')}%)")
    sd = {k: v.detach().cpu().numpy().astype(np.float32) for k, v in dec.state_dict().items()}
    return dec, sd


def pack_weights_gio4_bin(sd: dict[str, np.ndarray], out_path: Path) -> dict[str, int]:
    """Pack little-endian GIO4 binary (exact 93,728 bytes = 91.53 KiB) matching src/wasm/giovanni_decoder.c."""
    diff_w = sd["diff_lin.weight"].reshape(16).astype("<f4")
    diff_b = sd["diff_lin.bias"].reshape(16).astype("<f4")

    fc0_q, fc0_s = _quantize_sym_per_ch(sd["fc0.weight"], 4)
    fc0_b = sd["fc0.bias"].astype("<f4")
    fc0_p = _pack_int4_simd16(fc0_q)

    fc2_w_nhwc = np.transpose(sd["fc2.weight"].reshape(96, 2, 4, 64), (1, 2, 0, 3)).reshape(768, 64)
    fc2_b_nhwc = np.transpose(sd["fc2.bias"].reshape(96, 2, 4), (1, 2, 0)).reshape(768).astype("<f4")
    fc2_q, fc2_s = _quantize_sym_per_ch(fc2_w_nhwc, 4)
    fc2_p = _pack_int4_simd16(fc2_q)

    d0_w_nhwc = np.transpose(sd["d0.weight"], (1, 2, 3, 0)).copy()
    d0_q, d0_s = _quantize_sym_per_ch(d0_w_nhwc, 4)
    d0_b = sd["d0.bias"].astype("<f4")
    d0_p = _pack_int4_simd16(d0_q)

    d1_w_nhwc = np.transpose(sd["d1.weight"], (1, 2, 3, 0)).copy()
    d1_q, d1_s = _quantize_sym_per_ch(d1_w_nhwc, 4)
    d1_b = sd["d1.bias"].astype("<f4")
    d1_p = _pack_int4_simd16(d1_q)

    d2_w_nhwc = np.transpose(sd["d2.weight"], (1, 2, 3, 0)).copy()
    d2_q, d2_s = _quantize_sym_per_ch(d2_w_nhwc, 8)
    d2_b = sd["d2.bias"].astype("<f4")

    buf = bytearray()
    buf.extend(struct.pack("<4sIII", b"GIO4", 2, 24, 64))

    def _push(arr: np.ndarray):
        if arr.dtype.kind == "f" and not np.isfinite(arr).all():
            raise RuntimeError("Non-finite float encountered while packing GIO4 weights")
        raw = np.ascontiguousarray(arr).tobytes()
        if len(buf) % 4 != 0:
            raise RuntimeError(f"4-byte alignment error at offset {len(buf)}")
        buf.extend(raw)

    for tensor in (
        diff_w, diff_b,
        fc0_s, fc0_b, fc0_p,
        fc2_s, fc2_b_nhwc, fc2_p,
        d0_s, d0_b, d0_p,
        d1_s, d1_b, d1_p,
        d2_s, d2_b, d2_q,
    ):
        _push(tensor)

    if len(buf) != EXPECTED_GIO4_BYTES:
        raise RuntimeError(f"GIO4 binary size mismatch: got {len(buf)}, expected {EXPECTED_GIO4_BYTES}")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(buf)
    print(f"✅ Packed GIO4 INT4+INT8 weights: {out_path.name} ({len(buf):,} bytes = {len(buf)/1024:.2f} KiB)")
    return {"weights_bytes": len(buf)}


def _read_uleb128(data: bytes, pos: int) -> tuple[int, int]:
    val, shift = 0, 0
    n = len(data)
    for _ in range(5):
        if pos >= n:
            raise RuntimeError("Truncated ULEB128 in WASM binary")
        b = data[pos]
        pos += 1
        val |= (b & 0x7F) << shift
        if (b & 0x80) == 0:
            return val, pos
        shift += 7
    raise RuntimeError("Malformed >5-byte ULEB128 in WASM binary")


def strip_wasm_custom_sections(wasm_obj_bytes: bytes) -> bytes:
    if len(wasm_obj_bytes) < 8 or wasm_obj_bytes[:8] != b"\x00asm\x01\x00\x00\x00":
        raise RuntimeError("Invalid WASM binary header")
    out = bytearray(wasm_obj_bytes[:8])
    pos = 8
    n = len(wasm_obj_bytes)
    while pos < n:
        sec_id = wasm_obj_bytes[pos]
        sec_start = pos
        pos += 1
        sec_len, payload_start = _read_uleb128(wasm_obj_bytes, pos)
        sec_end = payload_start + sec_len
        if sec_end > n:
            raise RuntimeError(f"WASM section {sec_id} exceeds EOF ({sec_end} > {n})")
        if sec_id != 0:
            out.extend(wasm_obj_bytes[sec_start:sec_end])
        pos = sec_end
    return bytes(out)


def find_llvm_clang() -> str:
    candidates = [
        os.environ.get("LLVM_CLANG", ""),
        "/opt/homebrew/opt/llvm/bin/clang",
        "/usr/local/opt/llvm/bin/clang",
        "clang-20", "clang-19", "clang-18", "clang-17", "clang",
    ]
    for c in candidates:
        if not c:
            continue
        resolved = shutil.which(c) if not Path(c).is_absolute() else (c if Path(c).exists() else None)
        if resolved:
            res = subprocess.run(
                [resolved, "--target=wasm32", "-x", "c", "-c", "-", "-o", os.devnull],
                input=b"int f(void){return 0;}\n",
                capture_output=True,
            )
            if res.returncode == 0:
                return str(Path(resolved).resolve())
    raise RuntimeError("No clang with wasm32 target support found (set LLVM_CLANG or install llvm/clang).")


def compile_wasm_kernel(c_src: Path, out_wasm: Path, opt_level: str = "-Os", simd: bool = True) -> int:
    clang = find_llvm_clang()
    tmp_obj = out_wasm.with_suffix(".o")
    native_obj = out_wasm.with_suffix(".native.o")
    cmd = [
        clang,
        "--target=wasm32",
        "-std=c99",
        opt_level,
        "-mnontrapping-fptoint",
        "-fno-math-errno",
        "-Wall",
        "-Wextra",
        "-Werror",
        "-Wcast-align",
        "-nostdlib",
        "-fno-builtin",
        "-c",
        str(c_src),
        "-o",
        str(tmp_obj),
    ]
    if simd:
        cmd.insert(4, "-msimd128")
    try:
        subprocess.run(cmd, check=True)

        objdump_cand = Path(clang).parent / "llvm-objdump"
        objdump = (
            str(objdump_cand)
            if objdump_cand.exists()
            else (shutil.which("llvm-objdump") or shutil.which("llvm-objdump-18") or shutil.which("llvm-objdump-17"))
        )
        if not objdump:
            raise RuntimeError(f"llvm-objdump not found next to {clang} or on PATH; cannot verify zero WASM relocations")
        reloc_out = subprocess.run([objdump, "-r", str(tmp_obj)], capture_output=True, text=True, check=True).stdout
        if "R_WASM_" in reloc_out:
            raise RuntimeError(f"Unexpected WASM relocations found:\n{reloc_out}")

        stripped = strip_wasm_custom_sections(tmp_obj.read_bytes())
        out_wasm.parent.mkdir(parents=True, exist_ok=True)
        out_wasm.write_bytes(stripped)
        print(f"✅ Compiled zero-dependency WASM kernel ({opt_level}, {'SIMD128' if simd else 'scalar'}): {out_wasm.name} ({len(stripped):,} bytes = {len(stripped)/1024:.2f} KiB)")

        # Verify clean portable C99 scalar compilation on host compiler (with -Wcast-align!)
        subprocess.run(
            [clang, "-O2", "-std=c99", "-Wall", "-Wextra", "-Werror", "-Wcast-align", "-c", str(c_src), "-o", str(native_obj)],
            check=True,
        )
        print("✅ Verified portable scalar C99 build (-std=c99 -Wall -Wextra -Werror -Wcast-align)")
        return len(stripped)
    finally:
        tmp_obj.unlink(missing_ok=True)
        native_obj.unlink(missing_ok=True)


def verify_and_benchmark_in_node(wasm_path: Path, weights_path: Path, qat_dec: FoldedQATDecoder, work_dir: Path) -> dict:
    rng = np.random.default_rng(2026)
    n_parity = 200
    zs = rng.standard_normal((n_parity, 32)).astype(np.float32)
    diffs = rng.uniform(0.0, 1.0, size=(n_parity, 1)).astype(np.float32)

    eye = np.eye(NUM_TILES, dtype=np.float32)
    edge_ids = np.zeros((n_parity, GAN_H * 2), dtype=np.uint8)
    edges_oh = np.zeros((n_parity, NUM_TILES, GAN_H, 2), dtype=np.float32)
    # Exercise ALL 10 prev_edge_ids (0..9) thoroughly across the 200 parity samples!
    for i in range(n_parity):
        g = np.zeros((GAN_H, 2), dtype=np.int64)
        g[-2:, :] = CHAR_TO_IDX["X"]
        if i % 4 == 0:
            g[-4:-2, 0] = CHAR_TO_IDX["["]
            g[-4:-2, 1] = CHAR_TO_IDX["]"]
            g[-5, 0] = CHAR_TO_IDX["<"]
            g[-5, 1] = CHAR_TO_IDX[">"]
        elif i % 4 == 1:
            g[-5, :] = CHAR_TO_IDX["S"]
            g[-6, 0] = CHAR_TO_IDX["?"]
            g[-6, 1] = CHAR_TO_IDX["Q"]
            g[-7, :] = CHAR_TO_IDX["o"]
        elif i % 4 == 2:
            g = rng.integers(0, NUM_TILES, size=(GAN_H, 2), dtype=np.int64)
        edge_ids[i] = g.reshape(-1).astype(np.uint8)
        edges_oh[i] = eye[g].transpose(2, 0, 1)

    tmp_in = work_dir / "wasm_v2_in.bin"
    tmp_out = work_dir / "wasm_v2_out.bin"
    tmp_telem = work_dir / "wasm_v2_telem.bin"
    with tmp_in.open("wb") as f:
        f.write(struct.pack("<I", n_parity))
        f.write(zs.astype("<f4").tobytes())
        f.write(edge_ids.tobytes())
        f.write(diffs.astype("<f4").tobytes())

    node_script = r"""
const fs = require("fs");
const { performance } = require("perf_hooks");

const wasmBytes = fs.readFileSync(process.argv[1]);
const weightsBytes = fs.readFileSync(process.argv[2]);
const inBuf = fs.readFileSync(process.argv[3]);
const outPath = process.argv[4];
const telemPath = process.argv[5];

if (!WebAssembly.validate(wasmBytes)) {
  throw new Error("WebAssembly.validate() FAILED!");
}

const mod = new WebAssembly.Module(wasmBytes);
const imports = WebAssembly.Module.imports(mod);
const exportsList = WebAssembly.Module.exports(mod);
if (!exportsList.some(e => e.name === "infer_chunk" && e.kind === "function")) {
  throw new Error("Missing expected export infer_chunk!");
}
const mem = new WebAssembly.Memory({ initial: 2, maximum: 2 }); // ONLY 128 KiB total linear RAM!
const tbl = new WebAssembly.Table({ initial: 0, element: "anyfunc" });
const sp = new WebAssembly.Global({ value: "i32", mutable: true }, 131072);
const inst = new WebAssembly.Instance(mod, {
  env: { __linear_memory: mem, __indirect_function_table: tbl, __stack_pointer: sp }
});

// Exact 16-byte-aligned layout inside 128 KiB linear memory:
const OFF_W = 0;
const W_LEN = 93728;
const OFF_Z = 94208;
const OFF_E = 94336;
const OFF_S = 94400;
const S_LEN = 18832;
const OFF_TELEM = OFF_S + 18816;
const OFF_O = 113664;

const u8 = new Uint8Array(mem.buffer);
const f32 = new Float32Array(mem.buffer);
const u32 = new Uint32Array(mem.buffer);
u8.set(weightsBytes, OFF_W);

const n = inBuf.readUInt32LE(0);
let off = 4;
const zs = new Float32Array(inBuf.buffer, inBuf.byteOffset + off, n * 32); off += n * 32 * 4;
const es = new Uint8Array(inBuf.buffer, inBuf.byteOffset + off, n * 32); off += n * 32;
const ds = new Float32Array(inBuf.buffer, inBuf.byteOffset + off, n);

// Negative contract tests: short lengths (-2), unaligned scratch (-3), corrupt magic (-4)!
if (inst.exports.infer_chunk(OFF_Z, OFF_E, 0.5, OFF_W, W_LEN - 1, OFF_S, S_LEN, OFF_O) !== -2) {
  throw new Error("Expected -2 for short weights_len");
}
if (inst.exports.infer_chunk(OFF_Z, OFF_E, 0.5, OFF_W, W_LEN, OFF_S, S_LEN - 1, OFF_O) !== -2) {
  throw new Error("Expected -2 for short scratch_len");
}
if (inst.exports.infer_chunk(OFF_Z, OFF_E, 0.5, OFF_W, W_LEN, OFF_S + 4, S_LEN, OFF_O) !== -3) {
  throw new Error("Expected -3 for unaligned scratch_bytes");
}
u8[OFF_W] = 0x00;
if (inst.exports.infer_chunk(OFF_Z, OFF_E, 0.5, OFF_W, W_LEN, OFF_S, S_LEN, OFF_O) !== -4) {
  throw new Error("Expected -4 for bad GIO4 magic");
}
u8[OFF_W] = 0x47; // restore 'G'

const allOut = new Uint8Array(n * 448);
const allTelem = new Uint32Array(n * 4);

// Warmup V8 TurboFan JIT
for (let w = 0; w < 50; w++) {
  f32.set(zs.subarray(0, 32), OFF_Z >> 2);
  u8.set(es.subarray(0, 32), OFF_E);
  if (inst.exports.infer_chunk(OFF_Z, OFF_E, ds[0], OFF_W, W_LEN, OFF_S, S_LEN, OFF_O) !== 0) {
    throw new Error("Warmup infer_chunk returned non-zero");
  }
}

for (let i = 0; i < n; i++) {
  f32.set(zs.subarray(i * 32, (i + 1) * 32), OFF_Z >> 2);
  u8.set(es.subarray(i * 32, (i + 1) * 32), OFF_E);
  const rc = inst.exports.infer_chunk(OFF_Z, OFF_E, ds[i], OFF_W, W_LEN, OFF_S, S_LEN, OFF_O);
  if (rc !== 0) throw new Error(`infer_chunk failed on sample ${i}: rc=${rc}`);
  allOut.set(u8.subarray(OFF_O, OFF_O + 448), i * 448);
  allTelem[i * 4 + 0] = u32[(OFF_TELEM >> 2) + 0];
  allTelem[i * 4 + 1] = u32[(OFF_TELEM >> 2) + 1];
  allTelem[i * 4 + 2] = u32[(OFF_TELEM >> 2) + 2];
  allTelem[i * 4 + 3] = u32[(OFF_TELEM >> 2) + 3];
}
// Verify determinism of telemetry on sample 0
f32.set(zs.subarray(0, 32), OFF_Z >> 2);
u8.set(es.subarray(0, 32), OFF_E);
inst.exports.infer_chunk(OFF_Z, OFF_E, ds[0], OFF_W, W_LEN, OFF_S, S_LEN, OFF_O);
const telem0 = [allTelem[0], allTelem[1], allTelem[2], allTelem[3]];
const telem0Check = [u32[OFF_TELEM >> 2], u32[(OFF_TELEM >> 2) + 1], u32[(OFF_TELEM >> 2) + 2], u32[(OFF_TELEM >> 2) + 3]];
if (telem0.some((v, idx) => v === 0 || v !== telem0Check[idx])) {
  throw new Error(`Telemetry check FAILED: ${JSON.stringify(telem0)} vs ${JSON.stringify(telem0Check)}`);
}
fs.writeFileSync(outPath, allOut);
fs.writeFileSync(telemPath, Buffer.from(allTelem.buffer));

// Verify non-finite inputs (NaN / +Inf / OOB prev_edge) do NOT trap or emit out-of-range tiles!
f32.fill(Infinity, OFF_Z >> 2, (OFF_Z >> 2) + 32);
f32[OFF_Z >> 2] = NaN;
u8.fill(99, OFF_E, OFF_E + 32);
if (inst.exports.infer_chunk(OFF_Z, OFF_E, NaN, OFF_W, W_LEN, OFF_S, S_LEN, OFF_O) !== 0) {
  throw new Error("Non-finite input returned error instead of sanitizing");
}
for (let k = 0; k < 448; k++) {
  if (u8[OFF_O + k] >= 10) {
    throw new Error(`Non-finite input produced invalid tile ID ${u8[OFF_O + k]} at ${k}`);
  }
}

// 1,000-run latency benchmark
const times = [];
for (let i = 0; i < 1000; i++) {
  const idx = i % n;
  f32.set(zs.subarray(idx * 32, (idx + 1) * 32), OFF_Z >> 2);
  u8.set(es.subarray(idx * 32, (idx + 1) * 32), OFF_E);
  const t0 = performance.now();
  inst.exports.infer_chunk(OFF_Z, OFF_E, ds[idx], OFF_W, W_LEN, OFF_S, S_LEN, OFF_O);
  times.push(performance.now() - t0);
}
times.sort((a, b) => a - b);
console.log(JSON.stringify({
  imports: imports.map(x => x.name),
  telem0,
  p50: times[500],
  p95: times[950],
  p99: times[990],
  mean: times.reduce((a, b) => a + b, 0) / times.length
}));
"""
    res = subprocess.run(
        ["node", "-e", node_script, str(wasm_path), str(weights_path), str(tmp_in), str(tmp_out), str(tmp_telem)],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
    )
    if res.returncode != 0:
        raise RuntimeError(f"Node WASM verification failed (rc={res.returncode}):\n{res.stderr}\n{res.stdout}")
    node_stats = json.loads(res.stdout.strip().splitlines()[-1])
    wasm_tiles = np.frombuffer(tmp_out.read_bytes(), dtype=np.uint8).reshape(n_parity, GAMEPLAY_H, 32)
    wasm_telem = np.frombuffer(tmp_telem.read_bytes(), dtype="<u4").reshape(n_parity, 4)

    # Run batch=1 PyTorch reference (matches single-chunk runtime SGEMV without batched SGEMM ULP drift!)
    ref_list = []
    with torch.no_grad():
        z_t = torch.from_numpy(zs)
        e_t = torch.from_numpy(edges_oh)
        d_t = torch.from_numpy(diffs)
        for i in range(n_parity):
            logits_i = qat_dec(
                z_t[i : i + 1],
                e_t[i : i + 1],
                d_t[i : i + 1],
                quantize=True,
                fc0_bits=4,
                fc2_bits=4,
                d0_bits=4,
                d1_bits=4,
                d2_bits=8,
            )
            ref_list.append(logits_i.argmax(dim=1)[0, -GAMEPLAY_H:, :].numpy().astype(np.uint8))
    ref_qat = np.stack(ref_list, axis=0)

    matches = int((wasm_tiles == ref_qat).sum())
    total = int(ref_qat.size)
    exact_parity = 100.0 * matches / total
    if matches != total:
        raise RuntimeError(f"Micro-WASM parity check FAILED: {matches}/{total} tiles matched ({exact_parity:.4f}%), expected 100.000%!")

    # ALWAYS execute portable scalar C99 host build on all 200 samples and assert 100.000% WASM<->C99 tile + telemetry parity!
    c_driver = work_dir / "c99_parity_driver.c"
    c_bin = work_dir / "c99_parity_driver"
    c_out = work_dir / "c99_v2_out.bin"
    c_telem_out = work_dir / "c99_v2_telem.bin"
    c_driver.write_text(
        r"""
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
int32_t infer_chunk(const float*, const uint8_t*, float, const uint8_t*, uint32_t, uint8_t*, uint32_t, uint8_t*);
int main(int argc, char** argv) {
    if (argc < 5) return 2;
    FILE* fw = fopen(argv[1], "rb");
    FILE* fi = fopen(argv[2], "rb");
    FILE* fo = fopen(argv[3], "wb");
    FILE* ft = fopen(argv[4], "wb");
    if (!fw || !fi || !fo || !ft) return 3;
    uint8_t* w = (uint8_t*)malloc(93728);
    uint8_t* scratch = (uint8_t*)calloc(1, 18832 + 16);
    uint8_t* sc_aligned = (uint8_t*)(((uintptr_t)scratch + 15u) & ~(uintptr_t)15u);
    if (fread(w, 1, 93728, fw) != 93728) return 4;
    uint32_t n = 0;
    if (fread(&n, 4, 1, fi) != 1) return 5;
    float* zs = (float*)malloc((size_t)n * 32 * sizeof(float));
    uint8_t* es = (uint8_t*)malloc((size_t)n * 32);
    float* ds = (float*)malloc((size_t)n * sizeof(float));
    uint8_t out[448];
    if (fread(zs, sizeof(float), (size_t)n * 32, fi) != (size_t)n * 32) return 6;
    if (fread(es, 1, (size_t)n * 32, fi) != (size_t)n * 32) return 7;
    if (fread(ds, sizeof(float), (size_t)n, fi) != (size_t)n) return 8;
    for (uint32_t i = 0; i < n; i++) {
        int32_t rc = infer_chunk(zs + i * 32, es + i * 32, ds[i], w, 93728u, sc_aligned, 18832u, out);
        if (rc != 0) return 10;
        if (fwrite(out, 1, 448, fo) != 448) return 9;
        if (fwrite(sc_aligned + 18816u, 1, 16, ft) != 16) return 11;
    }
    fclose(fw); fclose(fi); fclose(fo); fclose(ft);
    free(w); free(scratch); free(zs); free(es); free(ds);
    return 0;
}
""",
        encoding="utf-8",
    )
    cc_env = os.environ.get("CC", "").strip()
    cc_cmd = shlex.split(cc_env) if cc_env else [shutil.which("clang") or shutil.which("gcc") or find_llvm_clang()]
    subprocess.run(
        [*cc_cmd, "-O2", "-std=c99", "-Wall", "-Wextra", "-Werror", "-Wcast-align", str(SRC_DIR / "wasm" / "giovanni_decoder.c"), str(c_driver), "-o", str(c_bin)],
        check=True,
    )
    subprocess.run([str(c_bin), str(weights_path), str(tmp_in), str(c_out), str(c_telem_out)], check=True)
    c99_tiles = np.frombuffer(c_out.read_bytes(), dtype=np.uint8).reshape(n_parity, GAMEPLAY_H, 32)
    c99_telem = np.frombuffer(c_telem_out.read_bytes(), dtype="<u4").reshape(n_parity, 4)
    c99_matches = int((c99_tiles == wasm_tiles).sum())
    if c99_matches != total:
        raise RuntimeError(f"Portable C99 scalar vs WASM SIMD parity FAILED: {c99_matches}/{total}")
    telem_matches = int((c99_telem == wasm_telem).sum())
    if telem_matches != int(wasm_telem.size):
        raise RuntimeError(f"Portable C99 scalar vs WASM SIMD telemetry parity FAILED: {telem_matches}/{wasm_telem.size}")
    print(f"✅ Executed portable scalar C99 parity check: {c99_matches}/{total} tiles + {telem_matches}/{wasm_telem.size} telemetry words (100.000% vs WASM SIMD128)")

    broken_pipes = 0
    first_try_ok = 0
    for i in range(n_parity):
        m = evaluate_tile_grid(repair_pipes(wasm_tiles[i]))
        if m.pipe_integrity < 1.0:
            broken_pipes += 1
        if m.playable:
            first_try_ok += 1

    report = {
        "wasm_bytes": wasm_path.stat().st_size,
        "weights_bytes": weights_path.stat().st_size,
        "total_ai_bytes": wasm_path.stat().st_size + weights_path.stat().st_size,
        "linear_ram_kb": 128,
        "node_p50_ms": round(node_stats["p50"], 4),
        "node_p95_ms": round(node_stats["p95"], 4),
        "node_p99_ms": round(node_stats["p99"], 4),
        "node_mean_ms": round(node_stats["mean"], 4),
        "parity_matches": f"{matches}/{total}",
        "parity_vs_pytorch_qat_pct": round(exact_parity, 4),
        "sample0_telemetry": node_stats["telem0"],
        "sample200_first_try_playable_pct": round(100.0 * first_try_ok / n_parity, 1),
        "sample200_broken_pipes": broken_pipes,
    }
    print("🚀 MICRO-WASM v2 (GIO4 INT4+UINT8 SIMD128) VERIFICATION REPORT:")
    for k, v in report.items():
        print(f"   {k:34s}: {v}")
    return report


def _stage_copy(src: Path, dst: Path) -> Path:
    dst.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{dst.name}.", suffix=".tmp", dir=dst.parent)
    os.close(fd)
    tmp_dst = Path(tmp_name)
    try:
        shutil.copy2(src, tmp_dst)
        return tmp_dst
    except Exception:
        tmp_dst.unlink(missing_ok=True)
        raise


def _atomic_promote_pair(src_a: Path, dst_a: Path, src_b: Path, dst_b: Path) -> None:
    """Rollback-safe paired promotion so .wasm and .bin never go out of sync."""
    tmp_a = _stage_copy(src_a, dst_a)
    try:
        tmp_b = _stage_copy(src_b, dst_b)
    except Exception:
        tmp_a.unlink(missing_ok=True)
        raise
    bak_a = None
    try:
        if dst_a.exists():
            bak_a = _stage_copy(dst_a, dst_a)
        os.replace(tmp_a, dst_a)
        os.replace(tmp_b, dst_b)
        if bak_a:
            bak_a.unlink(missing_ok=True)
    except Exception:
        tmp_a.unlink(missing_ok=True)
        tmp_b.unlink(missing_ok=True)
        if bak_a and bak_a.exists():
            os.replace(bak_a, dst_a)
        raise


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--qat_pt", type=Path, default=REPO_ROOT / "checkpoints" / "cartridge_c24_b64_qat4" / "folded_qat4_decoder.pt")
    parser.add_argument("--out_weights", type=Path, default=REPO_ROOT / "web" / "public" / "models" / "giovanni_weights_q4.bin")
    parser.add_argument("--out_wasm", type=Path, default=REPO_ROOT / "web" / "public" / "models" / "giovanni_decoder.wasm")
    parser.add_argument("--opt", type=str, default="-Os")
    parser.add_argument("--no_simd", action="store_true")
    args = parser.parse_args()

    qat_dec, sd = load_folded_qat_decoder(args.qat_pt)
    with tempfile.TemporaryDirectory(prefix="giovanni_wasm_export_") as td:
        td_p = Path(td)
        staged_weights = td_p / "giovanni_weights_q4.bin"
        staged_wasm = td_p / "giovanni_decoder.wasm"

        pack_weights_gio4_bin(sd, staged_weights)
        compile_wasm_kernel(SRC_DIR / "wasm" / "giovanni_decoder.c", staged_wasm, opt_level=args.opt, simd=not args.no_simd)
        verify_and_benchmark_in_node(staged_wasm, staged_weights, qat_dec, td_p)

        # Promote atomically ONLY after all verification gates pass!
        _atomic_promote_pair(staged_weights, args.out_weights, staged_wasm, args.out_wasm)
        print(f"✅ Atomically promoted verified artifacts -> {args.out_wasm.name} & {args.out_weights.name}")


if __name__ == "__main__":
    main()
