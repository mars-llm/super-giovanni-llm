# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Marsmensch <marsmensch+928334@users.noreply.github.com>
"""
Compile & Verify the Zero-Dependency WebAssembly Ricoh 2A03 + 2C02 NES Launcher Core.

Pure Python stdlib (zero numpy/torch dependencies) — builds `nes/launcher/nes6502_web.wasm`
directly from `nes/launcher/nes6502_web.c` without `wasm-ld` or libc, verifies zero non-function
relocations, clean WASM import hygiene, and portable scalar C99 compilation, and runs a live
Node.js verification against BOTH shipped `.nes` ROMs (44.1 / 48.0 / 96.0 kHz) plus a synthetic
256 KiB UNROM ROM & oversized-ROM bounds check.

Usage:
    python3 nes/build_launcher_wasm.py                # Rebuild + verify
    python3 nes/build_launcher_wasm.py --verify-only  # Verify shipped .wasm only
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
LAUNCHER_DIR = REPO_ROOT / "nes" / "launcher"
C_SRC = LAUNCHER_DIR / "nes6502_web.c"
OUT_WASM = LAUNCHER_DIR / "nes6502_web.wasm"


def find_llvm_clang() -> str:
    """Locate an upstream LLVM clang supporting `--target=wasm32` (macOS Homebrew + Linux)."""
    candidates = [
        os.environ.get("LLVM_CLANG", ""),
        "/opt/homebrew/opt/llvm/bin/clang",
        "/usr/local/opt/llvm/bin/clang",
        shutil.which("clang-20") or "",
        shutil.which("clang-19") or "",
        shutil.which("clang-18") or "",
        shutil.which("clang-17") or "",
        shutil.which("clang") or "",
    ]
    for cand in candidates:
        if not cand or not Path(cand).exists():
            continue
        res = subprocess.run(
            [cand, "--target=wasm32", "-x", "c", "-c", os.devnull, "-o", os.devnull],
            capture_output=True,
        )
        if res.returncode == 0:
            return cand
    raise RuntimeError(
        "No wasm32-capable LLVM clang found. Install LLVM (`brew install llvm` on macOS or `apt install clang llvm` on Linux)."
    )


def _read_uleb128(data: bytes, pos: int) -> tuple[int, int]:
    val = 0
    shift = 0
    n = len(data)
    for _ in range(5):
        if pos >= n:
            raise ValueError("Truncated ULEB128 in WASM binary")
        b = data[pos]
        pos += 1
        val |= (b & 0x7F) << shift
        if (b & 0x80) == 0:
            return val, pos
        shift += 7
    raise ValueError("Malformed >5-byte ULEB128 in WASM binary")


def strip_wasm_custom_sections(wasm_bytes: bytes) -> bytes:
    """Strip non-executable custom sections (section ID 0) with strict bounds validation."""
    if len(wasm_bytes) < 8 or wasm_bytes[:4] != b"\x00asm":
        raise ValueError("Not a valid WebAssembly binary")
    out = bytearray(wasm_bytes[:8])
    pos = 8
    n = len(wasm_bytes)
    while pos < n:
        sec_id = wasm_bytes[pos]
        sec_start = pos
        pos += 1
        sec_len, payload_start = _read_uleb128(wasm_bytes, pos)
        sec_end = payload_start + sec_len
        if sec_end > n:
            raise ValueError(f"WASM section {sec_id} exceeds EOF ({sec_end} > {n})")
        if sec_id != 0:
            out.extend(wasm_bytes[sec_start:sec_end])
        pos = sec_end
    return bytes(out)


def build_wasm() -> int:
    clang = find_llvm_clang()
    objdump_cand = Path(clang).parent / "llvm-objdump"
    objdump = (
        str(objdump_cand)
        if objdump_cand.exists()
        else (shutil.which("llvm-objdump") or shutil.which("llvm-objdump-18") or shutil.which("llvm-objdump-17"))
    )
    if not objdump:
        raise RuntimeError(f"llvm-objdump not found next to {clang} or on PATH")

    with tempfile.TemporaryDirectory(prefix="nes6502_wasm_") as td:
        td_p = Path(td)
        tmp_o = td_p / "nes6502_web.o"
        native_o = td_p / "nes6502_web.native.o"
        subprocess.run(
            [
                clang,
                "--target=wasm32",
                "-std=c99",
                "-O3",
                "-fno-jump-tables",
                "-mnontrapping-fptoint",
                "-fno-math-errno",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-nostdlib",
                "-fno-builtin",
                "-c",
                str(C_SRC),
                "-o",
                str(tmp_o),
            ],
            check=True,
        )
        rel = subprocess.run([objdump, "-r", str(tmp_o)], capture_output=True, text=True, check=True).stdout
        bad = [ln for ln in rel.splitlines() if "R_WASM_" in ln and "R_WASM_FUNCTION_INDEX_LEB" not in ln]
        if bad:
            raise RuntimeError("Unexpected non-function WASM relocations:\n" + "\n".join(bad))

        stripped = strip_wasm_custom_sections(tmp_o.read_bytes())

        # Verify portable scalar C99 host build BEFORE promoting WASM atomically
        subprocess.run(
            [clang, "-O2", "-std=c99", "-Wall", "-Wextra", "-Werror", "-c", str(C_SRC), "-o", str(native_o)],
            check=True,
        )

        # Atomic same-directory promote so OUT_WASM is never left truncated
        staged = LAUNCHER_DIR / ".nes6502_web.wasm.tmp"
        staged.write_bytes(stripped)
        os.replace(staged, OUT_WASM)
        print(f"✅ Compiled {OUT_WASM.relative_to(REPO_ROOT)} ({len(stripped):,} B = {len(stripped)/1024:.2f} KiB, 0 data/global relocs)")
        print("✅ Verified portable scalar C99 build (-std=c99 -Wall -Wextra -Werror)")
        return len(stripped)


def verify_wasm_node() -> None:
    if not OUT_WASM.exists():
        raise FileNotFoundError(f"Missing {OUT_WASM}")
    js = r"""
const fs = require("fs");
const wasmBytes = fs.readFileSync("nes/launcher/nes6502_web.wasm");
if (!WebAssembly.validate(wasmBytes)) throw new Error("WASM binary failed WebAssembly.validate()");
const mod = new WebAssembly.Module(wasmBytes);
const imports = WebAssembly.Module.imports(mod);
for (const imp of imports) {
  const ok = imp.module === "env" && (imp.name === "__linear_memory" || imp.name === "__indirect_function_table");
  if (!ok) throw new Error(`Unexpected WASM import: ${imp.module}.${imp.name}`);
}
const memory = new WebAssembly.Memory({ initial: 24 });
const table = new WebAssembly.Table({ initial: 0, element: "anyfunc" });
const instance = new WebAssembly.Instance(mod, {
  env: { __linear_memory: memory, __indirect_function_table: table },
});
const exp = instance.exports;
exp.nes_layout_info(16);
const u32 = new Uint32Array(memory.buffer, 16, 7);
const [romOff, fbOff, audioOff, telOff, ramOff, totalBytes, romCap] = u32;
const nesBase = 64;
if (romCap < 16 + 262144 + 8192) throw new Error(`romCap too small for 256 KiB iNES ROM: ${romCap}`);
if (nesBase + totalBytes > memory.buffer.byteLength) {
  throw new Error(`NES struct (${nesBase + totalBytes} B) exceeds WASM memory (${memory.buffer.byteLength} B)`);
}

// Bounds check: oversized ROM returns -1; valid 256 KiB UNROM ROM (16 B + 262,144 B PRG) loads cleanly!
if (exp.nes_load_rom(nesBase, romCap + 1) !== -1) throw new Error("Expected -1 for oversized ROM");
const bigRom = new Uint8Array(16 + 262144);
bigRom[0] = 0x4E; bigRom[1] = 0x45; bigRom[2] = 0x53; bigRom[3] = 0x1A;
bigRom[4] = 16; bigRom[5] = 0; bigRom[6] = 0x21; // Mapper 2, 16x16KB = 256 KiB PRG, CHR-RAM
bigRom[16 + 262144 - 4] = 0x00; bigRom[16 + 262144 - 3] = 0xC0; // RESET -> $C000
bigRom[16 + 262144 - 16384] = 0xEA; // NOP at $C000
bigRom[16 + 262144 - 16383] = 0x4C; bigRom[16 + 262144 - 16382] = 0x00; bigRom[16 + 262144 - 16381] = 0xC0;
new Uint8Array(memory.buffer, nesBase + romOff, bigRom.length).set(bigRom);
if (exp.nes_load_rom(nesBase, bigRom.length) !== 0) throw new Error("256 KiB UNROM ROM failed nes_load_rom!");
if (exp.nes_step_frame(nesBase) !== 0) throw new Error("256 KiB UNROM ROM failed nes_step_frame!");

const checks = [
  ["nes/super_giovanni_1985_nrom40k.nes", 44100],
  ["nes/super_giovanni_1986_unrom128k.nes", 48000],
  ["nes/super_giovanni_1986_unrom128k.nes", 96000],
];
for (const [romPath, sr] of checks) {
  const rom = fs.readFileSync(romPath);
  if (rom.length > romCap) throw new Error(`ROM ${romPath} exceeds romCap`);
  new Uint8Array(memory.buffer, nesBase + romOff, rom.length).set(rom);
  const rc = exp.nes_load_rom(nesBase, rom.length);
  if (rc !== 0) throw new Error(`nes_load_rom failed for ${romPath}: ${rc}`);
  exp.nes_set_sample_rate(nesBase, sr);

  // Wait for cold-boot RESET (+ 8 KB CHR-RAM upload on UNROM-128K!) to reach Title Screen (IN_TITLE === 1)
  let reachedTitle = false;
  for (let f = 0; f < 20; f++) {
    exp.nes_set_pad(nesBase, 0);
    if (exp.nes_step_frame(nesBase) !== 0) throw new Error("Title boot frame failed");
    const t = new Uint32Array(memory.buffer, nesBase + telOff, 32);
    if (t[22] === 1) { reachedTitle = true; break; }
  }
  if (!reachedTitle) throw new Error(`Never reached Title Screen on ${romPath}`);
  // Verify UP (0x10) toggles title cursor cleanly WITHOUT launching early!
  exp.nes_set_pad(nesBase, 0x10);
  exp.nes_step_frame(nesBase);
  exp.nes_set_pad(nesBase, 0x00);
  exp.nes_step_frame(nesBase);
  const telAfterUp = new Uint32Array(memory.buffer, nesBase + telOff, 32);
  if (telAfterUp[22] !== 1) throw new Error("UP (0x10) erroneously exited title screen!");
  // Toggle back to 1P PLAY via DOWN (0x20), wait until Stage #1 pre-forges in BG, then press START (0x08)
  exp.nes_set_pad(nesBase, 0x20);
  exp.nes_step_frame(nesBase);

  let maxAbsAudio = 0;
  let totalSamples = 0;
  for (let f = 0; f < 90; f++) {
    exp.nes_set_pad(nesBase, f === 2 || f === 3 ? 0x08 : (f > 70 ? 0x90 : 0x00));
    if (exp.nes_step_frame(nesBase) !== 0) throw new Error(`step failed ${romPath} at frame ${f}`);
    const tel = new Uint32Array(memory.buffer, nesBase + telOff, 32);
    const nSamp = tel[30];
    totalSamples += nSamp;
    const pcm = new Float32Array(memory.buffer, nesBase + audioOff, nSamp);
    for (let i = 0; i < nSamp; i++) {
      const a = Math.abs(pcm[i]);
      if (a > maxAbsAudio) maxAbsAudio = a;
    }
  }
  const tel = new Uint32Array(memory.buffer, nesBase + telOff, 32);
  const expectedSamp = Math.round((sr * 90) / 60.0988);
  const minSp = (tel[31] >>> 8) & 0xFF;
  const stageNum = (tel[31] >>> 16) & 0xFF;
  if (Math.abs(totalSamples - expectedSamp) > 350) {
    throw new Error(`Sample rate drift at ${sr} Hz: got ${totalSamples}, expected ~${expectedSamp}`);
  }
  if (tel[10] !== 0) throw new Error(`bad_ppu_writes=${tel[10]} on ${romPath}`);
  if (minSp < 0xE0) throw new Error(`6502 stack overflow: min_sp=0x${minSp.toString(16)}`);
  if (tel[14] < 1 || stageNum < 1) throw new Error(`Did not reach stage 1 on ${romPath} (screen=${tel[14]}, stg=${stageNum})`);
  if (maxAbsAudio < 0.01) throw new Error(`Silent 2A03 APU on ${romPath}`);
  console.log(`✅ [launcher-wasm] ${romPath.split("/").pop()} @ ${sr}Hz | stg=${stageNum} bg_forge=${(tel[13]/1789773).toFixed(3)}s (${tel[13]} cyc) bad_ppu=0 min_sp=0x${minSp.toString(16).toUpperCase()} peak=${maxAbsAudio.toFixed(3)} samp=${totalSamples}`);
}
"""
    subprocess.run(["node", "-e", js], cwd=str(REPO_ROOT), check=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify-only", action="store_true", help="Verify shipped nes6502_web.wasm without recompiling")
    args = parser.parse_args()
    if not args.verify_only:
        build_wasm()
    verify_wasm_node()


if __name__ == "__main__":
    main()
