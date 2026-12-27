# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Marsmensch <marsmensch+928334@users.noreply.github.com>
"""
Controlled, same-validator benchmark comparing shipped neural decoders against
row-wise training-frequency random noise and the training corpus.

Reports both raw (zero-repair) and repaired metrics under the exact same current
guardrail code:
  - Raw and repaired strict BFS playability
  - Tile-level untouched percentage and screen-level touch rate
  - Raw valid paired-pipe precision (% of raw pipe tiles forming valid < > / [ ] pairs)
  - Raw non-sky 2x2 corpus match rate (% of non-empty 2x2 patches seen in training data)
"""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import onnxruntime as ort

ort.disable_telemetry_events()

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "nes"))

from tile_vocab import (  # noqa: E402
    GAMEPLAY_H,
    enforce_seam_safety,
    evaluate_tile_grid,
    is_stitched_playable,
    load_tilemap_level,
    repair_pipes,
)
from train_nes6502 import repair_6502_complete, run_exact_6502_forward_u5  # noqa: E402


def _pipe_integrity(grid: np.ndarray) -> tuple[int, int]:
    """Count raw pipe tiles (5..8) that form valid paired pipe caps (< >) or shafts ([ ])."""
    h, w = grid.shape
    ok = tot = 0
    for r in range(h):
        for c in range(w):
            t = int(grid[r, c])
            if t not in (5, 6, 7, 8):
                continue
            tot += 1
            if t == 5 and c + 1 < w and grid[r, c + 1] == 6 and (r + 1 >= h or grid[r + 1, c] in (7, 1)):
                ok += 1
            elif t == 6 and c > 0 and grid[r, c - 1] == 5 and (r + 1 >= h or grid[r + 1, c] in (8, 1)):
                ok += 1
            elif t == 7 and c + 1 < w and grid[r, c + 1] == 8 and r > 0 and grid[r - 1, c] in (5, 7):
                ok += 1
            elif t == 8 and c > 0 and grid[r, c - 1] == 7 and r > 0 and grid[r - 1, c] in (6, 8):
                ok += 1
    return ok, tot


def _valid_2x2_rate(grid: np.ndarray, train_2x2: set[tuple[int, int, int, int]]) -> tuple[int, int]:
    """Count non-all-sky 2x2 patches that exist in the training corpus."""
    h, w = grid.shape
    hit = tot = 0
    for r in range(h - 1):
        for c in range(w - 1):
            pat = (int(grid[r, c]), int(grid[r, c + 1]), int(grid[r + 1, c]), int(grid[r + 1, c + 1]))
            if pat == (0, 0, 0, 0):
                continue
            tot += 1
            if pat in train_2x2:
                hit += 1
    return hit, tot


def _nes_6502_playable(grid: np.ndarray) -> bool:
    """BFS reachability matching actual 1985 6502 NES physics (1-tile-tall 16x16 hero, 84 px / 5-tile jump peak)."""
    h, w = grid.shape
    solid = {1, 2, 3, 4, 5, 6, 7, 8}

    def _standable(r: int, c: int) -> bool:
        return 0 <= r < h - 1 and 0 <= c < w and int(grid[r, c]) not in solid and int(grid[r + 1, c]) in solid

    def _clear_path(r0: int, c0: int, r1: int, c1: int) -> bool:
        peak = max(0, min(r0, r1) - (1 if c1 != c0 else 0))
        for rr in range(peak, r0 + 1):
            if int(grid[rr, c0]) in solid:
                return False
        step = 1 if c1 >= c0 else -1
        for cc in range(c0, c1 + step, step):
            if int(grid[peak, cc]) in solid:
                return False
        for rr in range(peak, r1 + 1):
            if int(grid[rr, c1]) in solid:
                return False
        return True

    q: list[tuple[int, int]] = []
    seen: set[tuple[int, int]] = set()
    for c in range(min(3, w)):
        for r in range(h - 1):
            if _standable(r, c):
                q.append((r, c))
                seen.add((r, c))
    head = 0
    while head < len(q):
        r, c = q[head]
        head += 1
        if c >= w - 2:
            return True
        for dc in (-2, -1, 1, 2, 3, 4):
            nc = c + dc
            if nc < 0 or nc >= w:
                continue
            max_up = 5 if abs(dc) <= 2 else (4 if abs(dc) == 3 else 2)
            for nr in range(max(0, r - max_up), h - 1):
                if (nr, nc) in seen or not _standable(nr, nc):
                    continue
                if _clear_path(r, c, nr, nc):
                    seen.add((nr, nc))
                    q.append((nr, nc))
    return False


def _load_corpus_stats(
    tilemap_dir: Path,
) -> tuple[np.ndarray, set[tuple[int, int, int, int]], list[np.ndarray], set[bytes], set[bytes]]:
    levels = [load_tilemap_level(p, target_h=GAMEPLAY_H) for p in sorted(tilemap_dir.glob("*.txt"))]
    row_counts = np.zeros((GAMEPLAY_H, 10), dtype=np.float64)
    train_2x2: set[tuple[int, int, int, int]] = set()
    windows_16: list[np.ndarray] = []
    train_win_set: set[bytes] = set()
    train_rep_win_set: set[bytes] = set()
    for lv in levels:
        assert lv.shape[0] == GAMEPLAY_H, f"Expected {GAMEPLAY_H} gameplay rows, got {lv.shape}"
        lv_u8 = lv.astype(np.uint8)
        for r in range(GAMEPLAY_H):
            for t in range(10):
                row_counts[r, t] += np.sum(lv_u8[r] == t)
        for r in range(GAMEPLAY_H - 1):
            for c in range(lv_u8.shape[1] - 1):
                train_2x2.add(
                    (int(lv_u8[r, c]), int(lv_u8[r, c + 1]), int(lv_u8[r + 1, c]), int(lv_u8[r + 1, c + 1]))
                )
        for c in range(lv_u8.shape[1] - 15):
            win = np.ascontiguousarray(lv_u8[:, c : c + 16])
            b = win.tobytes()
            assert len(b) == GAMEPLAY_H * 16
            train_win_set.add(b)
            if c % 8 == 0:
                windows_16.append(win)
                train_rep_win_set.add(np.ascontiguousarray(repair_6502_complete(win)).tobytes())
    row_probs = row_counts / row_counts.sum(axis=1, keepdims=True)
    return row_probs, train_2x2, windows_16, train_win_set, train_rep_win_set


def _run_wasm_chunks(num_chunks: int = 1000) -> tuple[np.ndarray, dict]:
    """Run shipped 98.4 KiB Micro-WASM + exact TS validator inside web/ and return raw grids + stats."""
    esbuild_bin = REPO_ROOT / "web" / "node_modules" / ".bin" / "esbuild"
    esbuild_cmd = [str(esbuild_bin)] if esbuild_bin.exists() else ["npx", "esbuild"]
    with tempfile.TemporaryDirectory(prefix="giovanni_bench_") as td:
        td_p = Path(td)
        val_cjs = td_p / "val.cjs"
        raw_bin = td_p / "wasm_raw.bin"
        subprocess.run(
            [*esbuild_cmd, "src/ai/validator.ts", "--bundle", "--platform=node", "--format=cjs", f"--outfile={val_cjs}"],
            cwd=REPO_ROOT / "web",
            check=True,
            capture_output=True,
        )
        script = f"""
const fs = require("fs");
const {{ repairPipes, enforceSeamSafety, isStitchedPlayable, makeSafeFlatChunk }} = require({json.dumps(str(val_cjs))});
const wasmBytes = fs.readFileSync("public/models/giovanni_decoder.wasm");
const wBytes = fs.readFileSync("public/models/giovanni_weights_q4.bin");
const mem = new WebAssembly.Memory({{ initial: 2, maximum: 2 }});
const tbl = new WebAssembly.Table({{ initial: 0, element: "anyfunc" }});
const inst = new WebAssembly.Instance(new WebAssembly.Module(wasmBytes), {{ env: {{ __linear_memory: mem, __indirect_function_table: tbl }} }});
const u8 = new Uint8Array(mem.buffer), f32 = new Float32Array(mem.buffer);
const zOff = 1024, edgeOff = 2048, outOff = 3072, wOff = 4096, scrOff = 102400;
u8.set(wBytes, wOff);
let seed = 1337;
function randn() {{
  seed = (seed * 1664525 + 1013904223) >>> 0;
  const u1 = Math.max(1e-7, (seed >>> 0) / 4294967296);
  seed = (seed * 1664525 + 1013904223) >>> 0;
  return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * ((seed >>> 0) / 4294967296));
}}
let prev = makeSafeFlatChunk();
let rawOk = 0, repOk = 0, scrChg = 0, chgT = 0, totT = 0;
const rawAll = new Uint8Array({num_chunks} * 448);
for (let i = 0; i < {num_chunks}; i++) {{
  const pe = new Uint8Array(32);
  for (let r = 0; r < 14; r++) {{ pe[(r+2)*2] = prev[r*32+30]; pe[(r+2)*2+1] = prev[r*32+31]; }}
  for (let k = 0; k < 32; k++) f32[(zOff >> 2) + k] = randn();
  u8.set(pe, edgeOff);
  const rc = inst.exports.infer_chunk(zOff, edgeOff, (i % 10) / 9, wOff, wBytes.length, scrOff, 18832, outOff);
  if (rc !== 0) throw new Error("WASM rc=" + rc);
  const raw = new Uint8Array(u8.subarray(outOff, outOff + 448));
  rawAll.set(raw, i * 448);
  if (isStitchedPlayable(prev, raw)) rawOk++;
  const rep = enforceSeamSafety(prev, repairPipes(raw));
  if (isStitchedPlayable(prev, rep)) repOk++;
  let dn = 0;
  for (let j = 0; j < 448; j++) if (raw[j] !== rep[j]) dn++;
  if (dn > 0) scrChg++;
  chgT += dn; totT += 448;
  prev = rep;
}}
fs.writeFileSync({json.dumps(str(raw_bin))}, rawAll);
console.log(JSON.stringify({{ rawOk, repOk, scrChg, chgT, totT }}));
"""
        res = subprocess.run(["node", "-e", script], cwd=REPO_ROOT / "web", check=True, capture_output=True, text=True)
        stats = json.loads(res.stdout.strip())
        raws = np.fromfile(raw_bin, dtype=np.uint8).reshape(num_chunks, 14, 32).copy()
        return raws, stats


def main() -> None:
    row_probs, train_2x2, windows_16, train_win_set, train_rep_win_set = _load_corpus_stats(
        REPO_ROOT / "data" / "giovanni_pro" / "tilemaps"
    )
    rng = np.random.default_rng(1337)
    rows: list[dict] = []

    # 1) Browser 14x32: Row-Wise Noise vs Shipped 456 KiB ONNX vs Shipped 98.4 KiB Micro-WASM (1,000 chunks)
    def _eval_browser_batch(name: str, gen_fn, n: int = 1000) -> dict:
        prev = np.zeros((14, 32), dtype=np.uint8)
        prev[12:, :] = 1
        raw_p = rep_p = tot_t = chg_t = scr_chg = vp = tp = v2 = t2 = 0
        for i in range(n):
            raw = gen_fn(i, prev)
            if is_stitched_playable(prev, raw):
                raw_p += 1
            rep = enforce_seam_safety(prev, repair_pipes(raw))
            if is_stitched_playable(prev, rep):
                rep_p += 1
            dn = int(np.sum(raw != rep))
            if dn > 0:
                scr_chg += 1
            chg_t += dn
            tot_t += raw.size
            a, b = _pipe_integrity(raw)
            vp += a
            tp += b
            a, b = _valid_2x2_rate(raw, train_2x2)
            v2 += a
            t2 += b
            prev = rep
        return {
            "name": name,
            "raw_play_pct": round(100 * raw_p / n, 1),
            "rep_play_pct": round(100 * rep_p / n, 1),
            "tiles_untouched_pct": round(100 * (tot_t - chg_t) / tot_t, 2),
            "screens_touched_pct": round(100 * scr_chg / n, 1),
            "raw_pipe_integrity_pct": round(100 * vp / max(1, tp), 1),
            "raw_2x2_corpus_pct": round(100 * v2 / max(1, t2), 1),
        }

    def _noise_14x32(_i: int, _prev: np.ndarray) -> np.ndarray:
        g = np.zeros((14, 32), dtype=np.uint8)
        for r in range(14):
            g[r] = rng.choice(10, size=32, p=row_probs[r])
        return g

    sess = ort.InferenceSession(str(REPO_ROOT / "models" / "giovanni_chunk_decoder.onnx"), providers=["CPUExecutionProvider"])

    def _onnx_14x32(i: int, prev: np.ndarray) -> np.ndarray:
        z = rng.standard_normal((1, 32)).astype(np.float32)
        pe = np.zeros((1, 10, 16, 2), dtype=np.float32)
        for r in range(16):
            for c in range(2):
                tid = 0 if r < 2 else int(prev[r - 2, 30 + c])
                pe[0, tid, r, c] = 1.0
        diff = np.array([[(i % 10) / 9.0]], dtype=np.float32)
        logits = sess.run(None, {"z": z, "prev_edge": pe, "difficulty": diff})[0][0]
        return np.argmax(logits[:, 2:, :], axis=0).astype(np.uint8)

    rows.append(_eval_browser_batch("Row-Wise Noise (14x32, 1k)", _noise_14x32))
    rows.append(_eval_browser_batch("456 KiB INT8 ONNX (14x32, 1k)", _onnx_14x32))

    wasm_raws, ws = _run_wasm_chunks(1000)
    vp = tp = v2 = t2 = 0
    for g in wasm_raws:
        a, b = _pipe_integrity(g)
        vp += a
        tp += b
        a, b = _valid_2x2_rate(g, train_2x2)
        v2 += a
        t2 += b
    rows.append(
        {
            "name": "98.4 KiB QAT-INT4 uWASM (14x32, 1k)",
            "raw_play_pct": round(100 * ws["rawOk"] / 1000, 1),
            "rep_play_pct": round(100 * ws["repOk"] / 1000, 1),
            "tiles_untouched_pct": round(100 * (ws["totT"] - ws["chgT"]) / ws["totT"], 2),
            "screens_touched_pct": round(100 * ws["scrChg"] / 1000, 1),
            "raw_pipe_integrity_pct": round(100 * vp / max(1, tp), 1),
            "raw_2x2_corpus_pct": round(100 * v2 / max(1, t2), 1),
        }
    )

    # 2) NES 14x16: Row-Wise Noise vs 1985 NROM-256 vs 1986 UNROM-128 vs Procedural Corpus
    flat_empty = np.zeros((GAMEPLAY_H, 16), dtype=np.uint8)
    flat_empty[12:, :] = 1
    flat_empty_bytes = flat_empty.tobytes()

    def _load_nes_npz(npz_path: Path) -> dict:
        d = np.load(npz_path)
        return {
            "weights": {k[2:]: d[k].astype(np.int32) for k in d.files if k.startswith("w_")},
            "biases": {k[2:]: d[k].astype(np.int32) for k in d.files if k.startswith("b_")},
            "shifts": {k[3:]: int(d[k][0]) for k in d.files if k.startswith("sh_")},
        }

    nrom_m = _load_nes_npz(REPO_ROOT / "nes" / "weights" / "nes6502_nrom32_v2.npz")
    unrom_m = _load_nes_npz(REPO_ROOT / "nes" / "weights" / "nes6502_unrom64_v2.npz")

    z_lut = np.array([-2, -1, -1, 0, 0, 1, 1, 2], dtype=np.int32)

    def _rom_lfsr_next(state: int) -> tuple[int, int]:
        lsb = state & 1
        state >>= 1
        if lsb:
            state ^= 0xB400
        return state, state & 0xFF

    for label, mode, int_m in [
        ("Row-Wise Noise (14x16, 400)", "noise", None),
        ("1985 40 KiB NROM-256 (14x16, 400)", "nes", nrom_m),
        ("1986 128 KiB UNROM-128 (14x16, 400)", "nes", unrom_m),
    ]:
        pe = np.zeros((16, 2), dtype=np.uint8)
        pe[14:, :] = 1
        edge_flat = pe.reshape(-1)
        prev_nes = flat_empty.copy()
        lfsr = 0x1985
        diff_lvl = 3
        raw_p = rep_p = stitched_p = nes_phys_p = tot_t = chg_t = scr_chg = raw_0bp = 0
        mem_cnt = mem_flat_cnt = mem_rep_cnt = vp = tp = v2 = t2 = 0
        uniq = set()
        for _i in range(400):
            if mode == "noise":
                raw = np.zeros((14, 16), dtype=np.uint8)
                for r in range(14):
                    raw[r] = rng.choice(10, size=16, p=row_probs[r])
            else:
                z = np.zeros(16, dtype=np.int32)
                for zi in range(16):
                    lfsr, bv = _rom_lfsr_next(lfsr)
                    z[zi] = z_lut[bv & 7]
                raw = run_exact_6502_forward_u5(int_m, z, edge_flat, diff_lvl)
                diff_lvl = 2 if diff_lvl + 1 == 8 else diff_lvl + 1
            rep = np.ascontiguousarray(repair_6502_complete(raw), dtype=np.uint8)
            ev_raw = evaluate_tile_grid(raw)
            ev_rep = evaluate_tile_grid(rep)
            if ev_raw.playable:
                raw_p += 1
            if ev_raw.pipe_integrity >= 1.0:
                raw_0bp += 1
            if ev_rep.playable:
                rep_p += 1
            if is_stitched_playable(prev_nes, rep):
                stitched_p += 1
            if _nes_6502_playable(rep):
                nes_phys_p += 1
            dn = int(np.sum(raw != rep))
            if dn > 0:
                scr_chg += 1
            chg_t += dn
            tot_t += raw.size
            rep_b = rep.tobytes()
            assert len(rep_b) == GAMEPLAY_H * 16
            if rep_b in train_win_set:
                mem_cnt += 1
                if rep_b == flat_empty_bytes:
                    mem_flat_cnt += 1
            if rep_b in train_rep_win_set:
                mem_rep_cnt += 1
            uniq.add(rep_b)
            a, b = _pipe_integrity(raw)
            vp += a
            tp += b
            a, b = _valid_2x2_rate(raw, train_2x2)
            v2 += a
            t2 += b
            pe = np.zeros((16, 2), dtype=np.uint8)
            pe[2:, :] = rep[:, 14:16]
            edge_flat = pe.reshape(-1)
            prev_nes = rep
        rows.append(
            {
                "name": label,
                "raw_play_pct": round(100 * raw_p / 400, 1),
                "rep_play_pct": round(100 * rep_p / 400, 1),
                "stitched_play_pct": round(100 * stitched_p / 400, 1),
                "nes_phys_play_pct": round(100 * nes_phys_p / 400, 1),
                "tiles_untouched_pct": round(100 * (tot_t - chg_t) / tot_t, 2),
                "screens_touched_pct": round(100 * scr_chg / 400, 1),
                "raw_pipe_integrity_pct": round(100 * vp / max(1, tp), 1),
                "raw_2x2_corpus_pct": round(100 * v2 / max(1, t2), 1),
                "raw_0bp_scr_pct": round(100 * raw_0bp / 400, 1),
                "unique_pct": round(100 * len(uniq) / 400, 1),
                "train_exact_matches": mem_cnt,
                "train_flat_matches": mem_flat_cnt,
                "train_rep_matches": mem_rep_cnt,
            }
        )

    c_raw_p = c_rep_p = c_nes_p = c_tot = c_chg = c_scr_chg = vp = tp = v2 = t2 = 0
    for win in windows_16:
        rep_w = repair_6502_complete(win)
        if evaluate_tile_grid(win).playable:
            c_raw_p += 1
        if evaluate_tile_grid(rep_w).playable:
            c_rep_p += 1
        if _nes_6502_playable(rep_w):
            c_nes_p += 1
        dn = int(np.sum(win != rep_w))
        if dn > 0:
            c_scr_chg += 1
        c_chg += dn
        c_tot += win.size
        a, b = _pipe_integrity(win)
        vp += a
        tp += b
        a, b = _valid_2x2_rate(win, train_2x2)
        v2 += a
        t2 += b
    n_corp = len(windows_16)
    rows.append(
        {
            "name": f"Procedural Corpus (14x16, {n_corp})",
            "raw_play_pct": round(100 * c_raw_p / n_corp, 1),
            "rep_play_pct": round(100 * c_rep_p / n_corp, 1),
            "nes_phys_play_pct": round(100 * c_nes_p / n_corp, 1),
            "tiles_untouched_pct": round(100 * (c_tot - c_chg) / c_tot, 2),
            "screens_touched_pct": round(100 * c_scr_chg / n_corp, 1),
            "raw_pipe_integrity_pct": round(100 * vp / max(1, tp), 1),
            "raw_2x2_corpus_pct": round(100 * v2 / max(1, t2), 1),
        }
    )

    print(f"{'Generator':<36} | {'Raw Play':>8} | {'Rep Play':>8} | {'Untouched':>9} | {'Scr Edit':>8} | {'Raw Pipe':>8} | {'2x2 Corp':>8}")
    print("-" * 102)
    for r in rows:
        extra = ""
        if "raw_0bp_scr_pct" in r:
            extra = (
                f"  [stitched={r['stitched_play_pct']:.1f}% nes6502={r['nes_phys_play_pct']:.1f}% "
                f"0-BP={r['raw_0bp_scr_pct']:.1f}% uniq={r['unique_pct']:.1f}% "
                f"mem={r['train_exact_matches']}/400(flat={r['train_flat_matches']},rep={r['train_rep_matches']})]"
            )
        elif "nes_phys_play_pct" in r:
            extra = f"  [nes6502={r['nes_phys_play_pct']:.1f}%]"
        print(
            f"{r['name']:<36} | {r['raw_play_pct']:>7.1f}% | {r['rep_play_pct']:>7.1f}% | "
            f"{r['tiles_untouched_pct']:>8.2f}% | {r['screens_touched_pct']:>7.1f}% | "
            f"{r['raw_pipe_integrity_pct']:>7.1f}% | {r['raw_2x2_corpus_pct']:>7.1f}%{extra}"
        )


if __name__ == "__main__":
    main()
