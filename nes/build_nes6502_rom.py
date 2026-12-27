# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Marsmensch <marsmensch+928334@users.noreply.github.com>
"""
v6 1985/1986 Full Playable NES Cartridge Compiler (.nes) — BOTH NROM-256 (40 KB) AND Stock UNROM-128 (128 KB CHR-RAM)!

Builds TWO 100% real, bootable, full-game iNES 1.0 `.nes` cartridges from Exact-Integer-QAT v2 models:
  1. `super_giovanni_1985_nrom40k.nes` (40,976 B, Mapper 0 NROM-256, 32 KB PRG + 8 KB CHR-ROM, 2,048 B stock NES RAM)
  2. `super_giovanni_1986_unrom128k.nes` (131,088 B, Mapper 2 UNROM-128, 128 KB PRG [8x16 KB] + 8 KB CHR-RAM, 2,048 B stock NES RAM)

Key 6502 Compiler & Full 1985 Game Features (0 multiplications, 0 custom chips, 100.000% bit-exact parity):
  - Exact uint5 [0..31] activations with ASL A ±2-weight folding (8-term ADC bursts <= 248 -> zero 8-bit overflow)
  - Fused 4-tap parity D1 & D2 with 2x2 neighbor band blocking in Zero Page + branchless P0-N0 + auto-inlined D2_FINISH
  - Flat 2-bit packed FC0 with sky-pad folding + unrolled ROR-A ReLU/shift ladder + ROI-ordered 0/1 Knapsack D0 on NROM
  - Authentic 1985 2C02/2A03 hardware hygiene: cold-boot PPU warmup + APU/DMC IRQ disable, NMI-driven 60-Hz frame sync,
    VBlank-gated PPU uploads, even-index 2A03 length counters, bus-conflict-safe Mapper 2 UNROM bankswitching
  - Complete 6502 Guardrail: horizontal pipe pair check + vertical `[ ]` stem grounding to floor +
    max 4-tile pipe cap + max 3-tile pit width cap (0 floating pipes, 0 unjumpable obstacles)
  - Full 1985 NES Game Engine + Neural-Driven Super-Enemies & Special FX in 6502 assembly:
    * Riveted Title Banner (`1P PLAY` default / `AI AUTO-DEMO` via SELECT+START), 5 animated Giovanni poses + H-flip
    * Authentic NES controls: D-pad Left/Right, A/Up = Jump, B = Sprint, SELECT = 1P<->AI Demo, START = Pause & 6502 Neural Net Overview
    * 2 regular enemies (Patrol Shroom + Sky-Flapper) + 2 pre-rendered 24x16 Super-Enemies every 2-4 stages
      (`MECHA-KING SHROOM` w/ seismic stomp shockwave & rolling embers; `STORM-WYVERN` w/ neural dive & lightning orbs)
      whose cadence, archetype, attack tempo, dive amplitude & 2C02 atmosphere FX (`Inferno Dusk`, `Midnight Storm`,
      `Neural Twilight` + `$2005` screen shake + `$3F00` lightning flashes + 4 OAM weather particles) are driven directly
      by the preserved neural latent code `Z` (`$E0..$EF`) and generated level geometry (`BUF_A`) without mutating parity!
    * 4-channel Ricoh 2A03 hardware audio (`$4015 = $0F`: Pulse 1 SFX, Pulse 2 32-step melody, Triangle bass, Noise thunder/stomp)
"""
from __future__ import annotations

import json
import os
import shutil
import struct
import sys
from pathlib import Path

import numpy as np

NES_DIR = Path(__file__).resolve().parent
WEIGHTS_DIR = NES_DIR / "weights"
CKPT_DIR = WEIGHTS_DIR if (WEIGHTS_DIR / "nes6502_nrom32_v2.npz").exists() else (NES_DIR.parent / "checkpoints" / "nes6502")

# ─────────────────────────────────────────────────────────────────────────────
# Minimal, Exact 2-Pass MOS 6502 (Ricoh 2A03) Macro Assembler
# ─────────────────────────────────────────────────────────────────────────────
OPS = {
    "LDA": {"imm": 0xA9, "zp": 0xA5, "zpx": 0xB5, "abs": 0xAD, "abx": 0xBD, "aby": 0xB9, "iny": 0xB1},
    "LDX": {"imm": 0xA2, "zp": 0xA6, "zpy": 0xB6, "abs": 0xAE, "aby": 0xBE},
    "LDY": {"imm": 0xA0, "zp": 0xA4, "zpx": 0xB4, "abs": 0xAC, "abx": 0xBC},
    "STA": {"zp": 0x85, "zpx": 0x95, "abs": 0x8D, "abx": 0x9D, "aby": 0x99, "iny": 0x91},
    "STX": {"zp": 0x86, "zpy": 0x96, "abs": 0x8E},
    "STY": {"zp": 0x84, "zpx": 0x94, "abs": 0x8C},
    "ADC": {"imm": 0x69, "zp": 0x65, "zpx": 0x75, "abs": 0x6D, "abx": 0x7D, "aby": 0x79, "iny": 0x71},
    "SBC": {"imm": 0xE9, "zp": 0xE5, "zpx": 0xF5, "abs": 0xED, "abx": 0xFD, "aby": 0xF9, "iny": 0xF1},
    "CMP": {"imm": 0xC9, "zp": 0xC5, "abs": 0xCD, "aby": 0xD9},
    "CPX": {"imm": 0xE0, "zp": 0xE4},
    "CPY": {"imm": 0xC0, "zp": 0xC4},
    "AND": {"imm": 0x29, "zp": 0x25, "abs": 0x2D, "abx": 0x3D},
    "ORA": {"imm": 0x09, "zp": 0x05, "abs": 0x0D, "abx": 0x1D},
    "EOR": {"imm": 0x49, "zp": 0x45, "abs": 0x4D, "abx": 0x5D},
    "BIT": {"zp": 0x24, "abs": 0x2C},
    "INC": {"zp": 0xE6, "zpx": 0xF6, "abs": 0xEE},
    "DEC": {"zp": 0xC6, "abs": 0xCE},
    "ASL": {"acc": 0x0A, "zp": 0x06},
    "LSR": {"acc": 0x4A, "zp": 0x46},
    "ROL": {"acc": 0x2A, "zp": 0x26},
    "ROR": {"acc": 0x6A, "zp": 0x66},
    "JMP": {"abs": 0x4C, "ind": 0x6C},
    "JSR": {"abs": 0x20},
}
IMP = {
    "TAX": 0xAA, "TAY": 0xA8, "TXA": 0x8A, "TYA": 0x98, "TXS": 0x9A, "TSX": 0xBA,
    "PHA": 0x48, "PLA": 0x68, "PHP": 0x08, "PLP": 0x28,
    "INX": 0xE8, "DEX": 0xCA, "INY": 0xC8, "DEY": 0x88,
    "CLC": 0x18, "SEC": 0x38, "CLI": 0x58, "SEI": 0x78, "CLV": 0xB8, "CLD": 0xD8, "SED": 0xF8,
    "RTS": 0x60, "RTI": 0x40, "NOP": 0xEA, "BRK": 0x00,
}
BR = {"BPL": 0x10, "BMI": 0x30, "BVC": 0x50, "BVS": 0x70, "BCC": 0x90, "BCS": 0xB0, "BNE": 0xD0, "BEQ": 0xF0}


class Asm6502:
    def __init__(self, origin: int = 0x8000):
        self.origin = origin
        self.buf = bytearray()
        self.labels: dict[str, int] = {}
        self.fixups: list[tuple[int, str, str, int]] = []  # (pos, kind, label, addend)

    @property
    def pc(self) -> int:
        return self.origin + len(self.buf)

    def label(self, name: str) -> int:
        assert name not in self.labels, f"Duplicate label {name}"
        self.labels[name] = self.pc
        return self.pc

    def bytes(self, data: bytes | list[int]):
        self.buf.extend(data)

    def word(self, val_or_label: int | str, addend: int = 0):
        if isinstance(val_or_label, str):
            self.fixups.append((len(self.buf), "abs16", val_or_label, addend))
            self.buf.extend(b"\x00\x00")
        else:
            v = (val_or_label + addend) & 0xFFFF
            self.buf.extend([v & 0xFF, v >> 8])

    def op(self, mnem: str, mode: str = "imp", arg: int | str | None = None, addend: int = 0):
        if mnem in IMP:
            self.buf.append(IMP[mnem])
            return
        if mnem in BR:
            self.buf.append(BR[mnem])
            assert isinstance(arg, str)
            self.fixups.append((len(self.buf), "rel8", arg, addend))
            self.buf.append(0)
            return
        code = OPS[mnem][mode]
        self.buf.append(code)
        if mode == "acc":
            return
        if mode in ("imm", "zp", "zpx", "zpy", "iny"):
            if isinstance(arg, str):
                kind = "lo8" if addend == -1 else ("hi8" if addend == -2 else "lo8")
                self.fixups.append((len(self.buf), kind, arg, 0))
                self.buf.append(0)
            else:
                self.buf.append(int(arg) & 0xFF)
        else:
            if isinstance(arg, str):
                self.fixups.append((len(self.buf), "abs16", arg, addend))
                self.buf.extend(b"\x00\x00")
            else:
                v = (int(arg) + addend) & 0xFFFF
                self.buf.extend([v & 0xFF, v >> 8])

    def lda_lo(self, lbl: str):
        self.buf.append(0xA9)
        self.fixups.append((len(self.buf), "lo8", lbl, 0))
        self.buf.append(0)

    def lda_hi(self, lbl: str):
        self.buf.append(0xA9)
        self.fixups.append((len(self.buf), "hi8", lbl, 0))
        self.buf.append(0)

    def resolve(self) -> bytearray:
        for pos, kind, lbl, addend in self.fixups:
            if lbl not in self.labels:
                raise RuntimeError(f"Undefined 6502 label: {lbl}")
            addr = (self.labels[lbl] + addend) & 0xFFFF
            if kind == "abs16":
                self.buf[pos] = addr & 0xFF
                self.buf[pos + 1] = addr >> 8
            elif kind == "lo8":
                self.buf[pos] = addr & 0xFF
            elif kind == "hi8":
                self.buf[pos] = addr >> 8
            elif kind == "rel8":
                pc_next = self.origin + pos + 1
                diff = addr - pc_next
                if not (-128 <= diff <= 127):
                    raise RuntimeError(f"6502 branch to {lbl} out of range ({diff})")
                self.buf[pos] = diff & 0xFF
        return self.buf


# ─────────────────────────────────────────────────────────────────────────────
# Genuine 8 KB 2bpp NES CHR-ROM Tileset (100% Original Super Giovanni Art!)
# ─────────────────────────────────────────────────────────────────────────────
def _encode_chr_tile(rows8: list[str]) -> bytes:
    """Convert 8x8 char grid ('.'=0, '1'=1, '2'=2, '3'=3) into exact 16-byte NES 2bpp tile."""
    p0 = bytearray(8)
    p1 = bytearray(8)
    m = {".": 0, "1": 1, "2": 2, "3": 3}
    for y in range(8):
        b0 = b1 = 0
        for x in range(8):
            v = m[rows8[y][x]]
            b0 = (b0 << 1) | (v & 1)
            b1 = (b1 << 1) | ((v >> 1) & 1)
        p0[y] = b0
        p1[y] = b1
    return bytes(p0) + bytes(p1)


FONT_5X7 = {
    " ": ["00000"]*7,
    "0": ["01110","10001","10011","10101","11001","10001","01110"],
    "1": ["00100","01100","00100","00100","00100","00100","01110"],
    "2": ["01110","10001","00001","00110","01000","10000","11111"],
    "3": ["01110","10001","00001","00110","00001","10001","01110"],
    "4": ["00010","00110","01010","10010","11111","00010","00010"],
    "5": ["11111","10000","11110","00001","00001","10001","01110"],
    "6": ["00110","01000","10000","11110","10001","10001","01110"],
    "7": ["11111","00001","00010","00100","01000","01000","01000"],
    "8": ["01110","10001","10001","01110","10001","10001","01110"],
    "9": ["01110","10001","10001","01111","00001","00010","01100"],
    "A": ["01110","10001","10001","11111","10001","10001","10001"],
    "B": ["11110","10001","10001","11110","10001","10001","11110"],
    "C": ["01110","10001","10000","10000","10000","10001","01110"],
    "D": ["11100","10010","10001","10001","10001","10010","11100"],
    "E": ["11111","10000","10000","11110","10000","10000","11111"],
    "F": ["11111","10000","10000","11110","10000","10000","10000"],
    "G": ["01110","10001","10000","10111","10001","10001","01110"],
    "H": ["10001","10001","10001","11111","10001","10001","10001"],
    "I": ["01110","00100","00100","00100","00100","00100","01110"],
    "J": ["00111","00010","00010","00010","10010","10010","01100"],
    "K": ["10001","10010","10100","11000","10100","10010","10001"],
    "L": ["10000","10000","10000","10000","10000","10000","11111"],
    "M": ["10001","11011","10101","10101","10001","10001","10001"],
    "N": ["10001","11001","10101","10011","10001","10001","10001"],
    "O": ["01110","10001","10001","10001","10001","10001","01110"],
    "P": ["11110","10001","10001","11110","10000","10000","10000"],
    "Q": ["01110","10001","10001","10001","10101","10010","01101"],
    "R": ["11110","10001","10001","11110","10100","10010","10001"],
    "S": ["01111","10000","10000","01110","00001","00001","11110"],
    "T": ["11111","00100","00100","00100","00100","00100","00100"],
    "U": ["10001","10001","10001","10001","10001","10001","01110"],
    "V": ["10001","10001","10001","10001","10001","01010","00100"],
    "W": ["10001","10001","10001","10101","10101","11011","10001"],
    "X": ["10001","10001","01010","00100","01010","10001","10001"],
    "Y": ["10001","10001","01010","00100","00100","00100","00100"],
    "Z": ["11111","00001","00010","00100","01000","10000","11111"],
    "!": ["00100","00100","00100","00100","00100","00000","00100"],
    "#": ["01010","11111","01010","01010","11111","01010","00000"],
    ".": ["00000","00000","00000","00000","00000","01100","01100"],
    "-": ["00000","00000","00000","11111","00000","00000","00000"],
    ":": ["00000","00100","00100","00000","00100","00100","00000"],
    "/": ["00001","00010","00010","00100","01000","01000","10000"],
    "+": ["00000","00100","00100","11111","00100","00100","00000"],
    "*": ["00000","01010","11111","01110","11111","01010","00000"],
}


def _render_shadow_glyph(pat: list[str], bg_ch: str = ".") -> list[str]:
    """Render crisp 5x7 glyph with 1px black ('1') drop-shadow onto an 8x8 tile."""
    grid = [[bg_ch] * 8 for _ in range(8)]
    for r in range(7):
        for c in range(5):
            if pat[r][c] == "1":
                grid[r][c + 1] = "3"
    for r in range(7):
        for c in range(5):
            if pat[r][c] == "1":
                if r + 1 < 8 and c + 2 < 8 and grid[r + 1][c + 2] == bg_ch:
                    grid[r + 1][c + 2] = "1"
    return ["".join(row) for row in grid]


def _encode_text(s: str, plaque: bool = False) -> list[int]:
    """Encode ASCII text into Bank 0 CHR tile indices (0x40..0x7F sky HUD, 0xC0..0xFF solid plaque!)."""
    base = 0xC0 if plaque else 0x40
    return [base + (ord(c) & 0x3F) for c in s]


def build_chr_rom() -> bytes:
    """Build exact 8,192-byte NES CHR-ROM: Bank 0 = BG tiles, clouds, bushes, banner & font; Bank 1 = animated sprites."""
    chr_rom = bytearray(8192)

    def put_tile(idx: int, rows8: list[str], bank: int = 0):
        if len(rows8) != 8 or any(len(r) != 8 for r in rows8):
            raise RuntimeError(f"Bad 8x8 CHR tile {idx}")
        off = bank * 4096 + idx * 16
        chr_rom[off : off + 16] = _encode_chr_tile(rows8)

    def put_meta16(base_idx: int, rows16: list[str], bank: int = 0):
        if len(rows16) != 16 or any(len(r) != 16 for r in rows16):
            raise RuntimeError(f"Bad 16x16 CHR meta {base_idx}")
        put_tile(base_idx + 0, [r[:8] for r in rows16[:8]], bank=bank)
        put_tile(base_idx + 1, [r[8:] for r in rows16[:8]], bank=bank)
        put_tile(base_idx + 2, [r[:8] for r in rows16[8:]], bank=bank)
        put_tile(base_idx + 3, [r[8:] for r in rows16[8:]], bank=bank)

    def put_meta24x16(base_idx: int, rows16: list[str], bank: int = 1):
        if len(rows16) != 16 or any(len(r) != 24 for r in rows16):
            raise RuntimeError(f"Bad 24x16 CHR meta {base_idx}")
        for ty in range(2):
            for tx in range(3):
                put_tile(
                    base_idx + ty * 3 + tx,
                    [r[tx * 8 : (tx + 1) * 8] for r in rows16[ty * 8 : (ty + 1) * 8]],
                    bank=bank,
                )

    # Tile 0..3: Sky (blank!)
    put_meta16(0, ["." * 16] * 16)

    # Tile 4..7: Ground 'X' (crisp 1985 cracked stone cobbles)
    put_meta16(4, [
        ".3333331.3333331",
        "3222222132222221",
        "3222222132222221",
        "3222222132222211",
        "3222221132222111",
        "3222211132222221",
        "1111111111111111",
        ".3331.3333333331",
        "3222132222222221",
        "3222132222222221",
        "3222132222222221",
        "3222132222222211",
        "3221132222222111",
        "3211132222221111",
        "1111111111111111",
        ".11111111111111.",
    ])

    # Tile 8..11: Brick 'S' (running-bond bricks)
    put_meta16(8, [
        "3333333133333331",
        "2222222122222221",
        "2222222122222221",
        "1111111111111111",
        "3331333333313333",
        "2221222222212222",
        "2221222222212222",
        "1111111111111111",
        "3333333133333331",
        "2222222122222221",
        "2222222122222221",
        "1111111111111111",
        "3331333333313333",
        "2221222222212222",
        "2221222222212222",
        "1111111111111111",
    ])

    # Tile 12..15: Question Block '?' (gold riveted bonus block)
    put_meta16(12, [
        ".33333333333333.",
        "3222222222222221",
        "3212222222222121",
        "3222233333322221",
        "3222331111332221",
        "3222332222332221",
        "3222222223312221",
        "3222222233122221",
        "3222222331222221",
        "3222222331222221",
        "3222222112222221",
        "3222222332222221",
        "3212222331222121",
        "3222222112222221",
        "3222222222222221",
        ".11111111111111.",
    ])

    # Tile 16..19: Solid Stair Block 'Q' (chiseled bevel cube)
    put_meta16(16, [
        ".333333333333331",
        "3333333333333311",
        "3322222222222111",
        "3322222222222111",
        "3322222222222111",
        "3322222222222111",
        "3322222222222111",
        "3322222222222111",
        "3322222222222111",
        "3322222222222111",
        "3322222222222111",
        "3322222222222111",
        "3322222222222111",
        "3111111111111111",
        "1111111111111111",
        ".111111111111111",
    ])

    # Tile 20..23: Pipe Top-Left '<'
    put_meta16(20, [
        "1111111111111111",
        "1333333333333333",
        "1323332222222222",
        "1323332222222222",
        "1323332222222222",
        "1323332222222222",
        "1323332222222222",
        "1323332222222222",
        "1323332222222222",
        "1323332222222222",
        "1323332222222222",
        "1323332222222222",
        "1323332222222222",
        "1111111111111111",
        "..12332222222222",
        "..12332222222222",
    ])

    # Tile 24..27: Pipe Top-Right '>'
    put_meta16(24, [
        "1111111111111111",
        "3333333333332221",
        "2222222222121221",
        "2222222222121221",
        "2222222222121221",
        "2222222222121221",
        "2222222222121221",
        "2222222222121221",
        "2222222222121221",
        "2222222222121221",
        "2222222222121221",
        "2222222222121221",
        "2222222222121221",
        "1111111111111111",
        "22222222121221..",
        "22222222121221..",
    ])

    # Tile 28..31: Pipe Body-Left '['
    put_meta16(28, ["..12332222222222"] * 16)

    # Tile 32..35: Pipe Body-Right ']'
    put_meta16(32, ["22222222121221.."] * 16)

    # Tile 36..39: Coin 'o'
    put_meta16(36, [
        "................",
        "......1111......",
        ".....133321.....",
        "....13322221....",
        "....13233221....",
        "....13231221....",
        "....13231221....",
        "....13231221....",
        "....13231221....",
        "....13231221....",
        "....13231221....",
        "....13221221....",
        "....12222221....",
        ".....122221.....",
        "......1111......",
        "................",
    ])

    # Tile 40..43: Used/Empty '?' Block (riveted hit block!)
    put_meta16(40, [
        ".11111111111111.",
        "1333333333333321",
        "1312222222222121",
        "1322222222222221",
        "1322222222222221",
        "1322222222222221",
        "1322222222222221",
        "1322222222222221",
        "1322222222222221",
        "1322222222222221",
        "1322222222222221",
        "1322222222222221",
        "1312222222222121",
        "1322222222222221",
        "1222222222222221",
        ".11111111111111.",
    ])

    # Tile 44..49: Fluffy 1985 White Sky Cloud (24x16 = 3x2 tiles, BG Palette 3: 3=white, 2=pale sky blue, 1=outline)
    cloud24 = [
        "........111111..........",
        ".......13333331.........",
        "......1333333331........",
        "....113333333333111.....",
        "...13333333333333331....",
        "..1333333333333333331...",
        ".133333333333333333331..",
        ".133333333333333333331..",
        "13333333333333333333331.",
        "133333333333333333333321",
        "123333333333333333333221",
        ".1223333223333322333221.",
        "..12222222222222222221..",
        "...111111111111111111...",
        "........................",
        "........................",
    ]
    for ci in range(3):
        put_tile(44 + ci, [r[ci * 8 : (ci + 1) * 8] for r in cloud24[:8]])
        put_tile(47 + ci, [r[ci * 8 : (ci + 1) * 8] for r in cloud24[8:]])

    # Tile 50..55: 1985 Green Overworld Horizon Bush (24x16 = 3x2 tiles, BG Palette 2: 2=green, 3=lime, 1=outline)
    bush24 = [
        "........................",
        "........................",
        ".........111111.........",
        "........13332221........",
        ".......1333222221.......",
        ".....11332222322211.....",
        "....1332223322222221....",
        "...133222222223222221...",
        "..13222322222222222221..",
        ".1322222223322222322221.",
        ".1222222222222222222221.",
        "132232222222223222222221",
        "122222222322222222232221",
        "122222222222222222222221",
        "122222222222222222222221",
        "111111111111111111111111",
    ]
    for bi in range(3):
        put_tile(50 + bi, [r[bi * 8 : (bi + 1) * 8] for r in bush24[:8]])
        put_tile(53 + bi, [r[bi * 8 : (bi + 1) * 8] for r in bush24[8:]])

    # Tile 56..63: Classic 1985 Riveted Title Signboard Frame (BG Palette 0: 2=terracotta, 3=peach bevel, 1=black)
    put_tile(56, ["11111111","13333333","13222222","13211222","13211222","13222222","13222222","13222222"])  # TL corner + rivet
    put_tile(57, ["11111111","33333333","22222222","22222222","22222222","22222222","22222222","22222222"])  # Top edge
    put_tile(58, ["11111111","33333311","22222211","22211211","22211211","22222211","22222211","22222211"])  # TR corner + rivet
    put_tile(59, ["13222222"]*8)                                                                              # Left edge
    put_tile(60, ["22222211"]*8)                                                                              # Right edge
    put_tile(61, ["13222222","13222222","13211222","13211222","13222222","11111111","..111111","..111111"])  # BL corner + shadow
    put_tile(62, ["22222222","22222222","22222222","22222222","22222222","11111111","11111111","11111111"])  # Bottom edge + shadow
    put_tile(63, ["22222211","22222211","22211211","22211211","22222211","11111111","11111111","11111111"])  # BR corner + shadow

    # ── Higher-Variance 1985 Overworld Clouds, Horizon Props & Alternate Tile Skins (0x8E..0xAB — 30 free Bank-0 tiles!) ──
    # 0x8E..0x91: Small 16x16 1-puff Sky Cloud (2x2 tiles, Pal 3)
    put_meta16(0x8E, [
        ".....111111.....",
        "....13333331....",
        "...1333333331...",
        ".11333333333311.",
        "1333333333333331",
        "1333333333333331",
        "1333333333333321",
        "1233333333333221",
        ".12223333222221.",
        "..111111111111..",
        "................",
        "................",
        "................",
        "................",
        "................",
        "................",
    ])
    # 0x92..0x97: Twin-Dome Fluffy Sky Cloud (24x16 = 3x2 tiles, Pal 3)
    cloud_twin = [
        "....11111.....11111.....",
        "...1333331...1333331....",
        "..1333333311133333331...",
        ".133333333333333333331..",
        "13333333333333333333331.",
        "133333333333333333333331",
        "133333333333333333333331",
        "133333333333333333333321",
        "123333333333333333333221",
        ".1223333223333322333221.",
        "..12222222222222222221..",
        "...111111111111111111...",
        "........................",
        "........................",
        "........................",
        "........................",
    ]
    for ci in range(3):
        put_tile(0x92 + ci, [r[ci * 8 : (ci + 1) * 8] for r in cloud_twin[:8]])
        put_tile(0x95 + ci, [r[ci * 8 : (ci + 1) * 8] for r in cloud_twin[8:]])
    # 0x98..0x9D: Rounded Grassy Horizon Hill (24x16 = 3x2 tiles, Pal 2 green)
    hill24 = [
        "........................",
        ".........111111.........",
        "........13332221........",
        ".......1332222221.......",
        "......133222112221......",
        ".....13322222222221.....",
        "....1332211222222221....",
        "...133222222222112221...",
        "..13322222222222222221..",
        ".1332222112222222222221.",
        ".1222222222222221122221.",
        "132222222222222222222221",
        "122221122222222222222221",
        "122222222222211222222221",
        "122222222222222222222221",
        "111111111111111111111111",
    ]
    for hi in range(3):
        put_tile(0x98 + hi, [r[hi * 8 : (hi + 1) * 8] for r in hill24[:8]])
        put_tile(0x9B + hi, [r[hi * 8 : (hi + 1) * 8] for r in hill24[8:]])
    # 0x9E..0xA3: Low Horizon Picket Fence (24x16 = 3x2 tiles, Pal 2)
    fence24 = [
        "........................",
        "........................",
        "........................",
        "........................",
        "..111....111....111.....",
        ".13321..13321..13321....",
        ".132211113221111322111..",
        ".1322333132233313223321.",
        ".1322222132222213222221.",
        ".132211113221111322111..",
        ".13221..13221..13221....",
        ".132211113221111322111..",
        ".1322333132233313223321.",
        ".1322222132222213222221.",
        ".13221..13221..13221....",
        "111111111111111111111111",
    ]
    for fi in range(3):
        put_tile(0x9E + fi, [r[fi * 8 : (fi + 1) * 8] for r in fence24[:8]])
        put_tile(0xA1 + fi, [r[fi * 8 : (fi + 1) * 8] for r in fence24[8:]])
    # 0xA4..0xA7: Alternate Weathered Stone Ground ('X' visual variant 2)
    put_meta16(0xA4, [
        ".3333333331.3331",
        "3222222222132221",
        "3222122222132221",
        "3222222221132221",
        "3222222211132211",
        "1111111111111111",
        ".33331.333333331",
        "3222213222222221",
        "3222213221222221",
        "3222213222222221",
        "3222113222222211",
        "1111111111111111",
        ".33333331.333331",
        "3222222213222221",
        "3222222113222211",
        ".11111111111111.",
    ])
    # 0xA8..0xAB: Alternate Riveted Brick ('S' visual variant 2)
    put_meta16(0xA8, [
        "3333333133333331",
        "3212222132222121",
        "3222222132222221",
        "1111111111111111",
        "3331333333313333",
        "3221321222213222",
        "3221322222213222",
        "1111111111111111",
        "3333333133333331",
        "3222212132122221",
        "3222222132222221",
        "1111111111111111",
        "3331333333313333",
        "3221322221213222",
        "3221322222213222",
        "1111111111111111",
    ])

    # ASCII Font: 0x40..0x7F = Sky HUD Drop-Shadow Font; 0xC0..0xFF = Solid Signboard Plaque Font!
    for ch, pat in FONT_5X7.items():
        put_tile(0x40 + (ord(ch) & 0x3F), _render_shadow_glyph(pat, bg_ch="."))
        put_tile(0xC0 + (ord(ch) & 0x3F), _render_shadow_glyph(pat, bg_ch="2"))

    # ── Custom 1985 Schematic / Blueprint CHR Tiles (0x80..0x8D — 14 of 64 free Bank-0 tiles!) ──
    # Designed for jet-black ($0F) CRT backdrop: Color 2 = deep frame/rail, Color 3 = glowing trace/arrow/bar!
    put_tile(0x80, ["........","........","..332222","..322222","..22....","..22....","..22....","..22...."])  # 80: ┌ TL tech corner
    put_tile(0x81, ["........","........","22222222","22222222","........","........","........","........"])  # 81: ─ Horiz border
    put_tile(0x82, ["........","........","222233..","222223..","....22..","....22..","....22..","....22.."])  # 82: ┐ TR tech corner
    put_tile(0x83, ["..22....","..22....","..22....","..22....","..22....","..22....","..22....","..22...."])  # 83: │ Vert border (left)
    put_tile(0x84, ["..22....","..22....","..322222","..332222","........","........","........","........"])  # 84: └ BL tech corner (exact row 2..3 match w/ 0x81!)
    put_tile(0x85, ["....22..","....22..","222223..","222233..","........","........","........","........"])  # 85: ┘ BR tech corner (exact row 2..3 match w/ 0x81!)
    put_tile(0x86, ["........","....3...","....33..","3333333.","3333333.","....33..","....3...","........"])  # 86: ─► Right flow arrow
    put_tile(0x87, ["........","...3....","..33....",".3333333",".3333333","..33....","...3....","........"])  # 87: ◄─ Left flow arrow
    put_tile(0x88, ["...33...","...33...","...33...",".333333.","..3333..","...33...","........","........"])  # 88: ▼ Down flow arrow
    put_tile(0x89, ["....322.","....22..","....22..","....22..","....22..","....22..","....322.","........"])  # 89: [ Left chip bracket
    put_tile(0x8A, [".223....","..22....","..22....","..22....","..22....","..22....",".223....","........"])  # 8A: ] Right chip bracket
    put_tile(0x8B, ["........","22222222","2......2","2......2","2......2","2......2","22222222","........"])  # 8B: ░ Empty progress cell
    put_tile(0x8C, ["........","22222222","2.3333.2","2.3333.2","2.3333.2","2.3333.2","22222222","........"])  # 8C: █ Filled glowing cell
    put_tile(0x8D, ["....22..","....22..","....22..","....22..","....22..","....22..","....22..","....22.."])  # 8D: │ Vert border (right)

    # ── Bank 1 (OAM Hardware Sprites — 256 8x8 tiles!) ────────────────────────
    # Option C: GES-85 Pixel-Bot Giovanni (twin antennae, tangerine CRT-visor helmet, glowing eyes, cream chassis, thruster boots!)
    # SP Pal 0: 1 = Black CRT Screen & Outline ($0F), 2 = Tangerine Orange Helmet/Gauntlets/Boots ($27), 3 = Bright Cream-White Eyes/Chassis/Sparks ($30)
    # Giovanni Pose 0 (0..3): Idle Pixel-Bot
    put_meta16(0, [
        "..31........13..",
        "...1211111121...",
        "...1222222221...",
        "..132111111231..",
        "..132113113121..",
        "..112113113121..",
        "...1211111121...",
        "....11222211....",
        "...1213333121...",
        "..122131131221..",
        "..122133331221..",
        "...11.1111.11...",
        "....12211221....",
        "...1222112221...",
        "...1332112331...",
        "...1111..1111...",
    ], bank=1)

    # Giovanni Pose 1 (4..7): Run Frame 1 (wide athletic stride, forward orange gauntlet!)
    put_meta16(4, [
        "..31........13..",
        "...1211111121...",
        "...1222222221...",
        "..132111111231..",
        "..132113113121..",
        "..112113113121..",
        "...1211111121...",
        "....11222211....",
        "..122133331221..",
        ".1221.31131.221.",
        ".111..33331..11.",
        ".....111111.....",
        "...1221..1221...",
        "..12231...12221.",
        "..1111....13321.",
        "...........1111.",
    ], bank=1)

    # Giovanni Pose 2 (8..11): Run Frame 2 (snappy mid-stride bob!)
    put_meta16(8, [
        "..31........13..",
        "...1211111121...",
        "...1222222221...",
        "..132111111231..",
        "..132113113121..",
        "..112113113121..",
        "...1211111121...",
        "...1213333121...",
        "...12131131221..",
        "....1133331221..",
        ".....11111111...",
        ".....122221.....",
        "....12222221....",
        "....13322331....",
        ".....111111.....",
        "................",
    ], bank=1)

    # Giovanni Pose 3 (12..15): Run Frame 3 (opposite pumping stride!)
    put_meta16(12, [
        "................",
        "..31........13..",
        "...1211111121...",
        "...1222222221...",
        "..132111111231..",
        "..132113113121..",
        "..112113113121..",
        "...1211111121...",
        "....11222211....",
        "...1213333121...",
        "..122131131221..",
        "...11.1111.11...",
        "....12211221....",
        "...12221.1221...",
        "...1331..1231...",
        "...111....111...",
    ], bank=1)

    # Giovanni Pose 4 (16..19): Option C Thruster-Jump Pose (raised orange gauntlet + thruster sparks under boots!)
    put_meta16(16, [
        "..31.......1221.",
        "...121111112221.",
        "...122222221221.",
        "..132111111211..",
        "..132113113121..",
        "..112113113121..",
        "...1211111121...",
        "...112333321....",
        "..1221311311....",
        ".1221.33331.....",
        ".111..11111.....",
        "....1221.1221...",
        "...12221..1221..",
        "...1331...1331..",
        "....33.....33...",
        "....3.......3...",
    ], bank=1)

    # Enemy 1 — Browser-Matched SPIKY PLUM BEETLE-WALKER Walk 0 (20..23, SP Pal 1: 2=Plum-Purple $23, 3=Pure White $30, 1=Black $0F)
    put_meta16(20, [
        "................",
        "...32......23...",
        "...2222222222...",
        "..223222222322..",
        ".22222222222222.",
        ".22111222211122.",
        ".22331222213322.",
        ".22311222211322.",
        ".22333222233322.",
        "..222222222222..",
        "...2333333332...",
        "...1133333311...",
        ".11111....1111..",
        ".11111....1111..",
        "..111......11...",
        "................",
    ], bank=1)

    # Enemy 1 — SPIKY PLUM BEETLE-WALKER Walk 1 (24..27: waddling feet & shifting eyes!)
    put_meta16(24, [
        "................",
        "....32....23....",
        "...2222222222...",
        "..223222222322..",
        ".22222222222222.",
        ".22111222211122.",
        ".22133222233122.",
        ".22113222231122.",
        ".22333222233322.",
        "..222222222222..",
        "...2333333332...",
        "...1133333311...",
        "..1111....11111.",
        "..1111....11111.",
        "...11......111..",
        "................",
    ], bank=1)

    # Enemy 1 — SPIKY PLUM BEETLE-WALKER Squashed Pancake (28..31)
    put_meta16(28, [
        "................",
        "................",
        "................",
        "................",
        "................",
        "................",
        "................",
        "................",
        "................",
        "..222222222222..",
        ".22112222221122.",
        "2231322222231322",
        "2233322222233322",
        ".11133333333111.",
        "..111111111111..",
        "................",
    ], bank=1)

    # Enemy 2 — Browser-Matched SKY-BLUE WINGED FLYER Wings Up (32..35, SP Pal 2: 2=Sky-Cyan $2C, 3=Pure White $30, 1=Black $0F)
    put_meta16(32, [
        "..333......333..",
        ".33331....13333.",
        ".33321....12333.",
        "..332122221233..",
        "...1222222221...",
        "..222332222222..",
        ".12231322222223.",
        ".11231322222233.",
        "..223332222222..",
        "...2222222222...",
        "....12222221....",
        ".....11..11.....",
        "................",
        "................",
        "................",
        "................",
    ], bank=1)

    # Enemy 2 — SKY-BLUE WINGED FLYER Wings Down (36..39)
    put_meta16(36, [
        "................",
        "................",
        "....22222222....",
        "...2222222222...",
        "..223322222222..",
        ".12313222222223.",
        ".11313222222233.",
        ".33233222222233.",
        "3332122222212333",
        "33331.1221.13333",
        ".333..1..1..333.",
        "..3..........3..",
        "................",
        "................",
        "................",
        "................",
    ], bank=1)

    # Spinning Coin Popup (40..41 wide, 42..43 thin edge — 8x16 sprite, SP Pal 3: 2=gold, 3=yellow, 1=black)
    put_tile(40, ["..1111..",".133321.","13322221","13233221","13231221","13231221","13231221","13231221"], bank=1)
    put_tile(41, ["13231221","13231221","13231221","13221221","12222221",".122221.","..1111..","........"], bank=1)
    put_tile(42, ["...11...","..1321..","..1321..","..1321..","..1321..","..1321..","..1321..","..1321.."], bank=1)
    put_tile(43, ["..1321..","..1321..","..1321..","..1321..","..1321..","..1321..","...11...","........"], bank=1)

    # Title Screen Cursor (44: crisp 8x8 bright orange/gold arrow star!)
    put_tile(44, ["11......","131.....","1331....","13321...","133221..","13321...","1331....","111....."], bank=1)

    # ── Pre-Rendered Super-Enemies & Special-FX Sprites (Bank 1 tiles 48..79 — 0 B PRG-ROM!) ──
    # Super-Enemy A — MECHA-KING SHROOM Frame 0 (48..53, 24x16, SP Pal 3 gold-crowned / flashes Pal 1 when enraged!)
    put_meta24x16(48, [
        ".....11....11....11.....",
        "....1331..1331..1331....",
        "....1323113223113231....",
        "...111222222222222111...",
        "..12222222333322222221..",
        ".1222222222222222222221.",
        "122211122222222221112221",
        "122131112222222211131221",
        "122133112211112211331221",
        ".1111112223333222111111.",
        "..12211111111111111221..",
        "..12213313313313311221..",
        "...111133333333331111...",
        "..1111111......111111...",
        ".1122221........122221..",
        ".111111..........11111..",
    ], bank=1)

    # Super-Enemy A — MECHA-KING SHROOM Frame 1 (54..59: heavy armored stomp stride!)
    put_meta24x16(54, [
        "........................",
        ".....11....11....11.....",
        "....1331..1331..1331....",
        "....1323113223113231....",
        "...111222222222222111...",
        "..12222222333322222221..",
        ".1222222222222222222221.",
        "122211122222222221112221",
        "122131112222222211131221",
        "122133112211112211331221",
        ".1111112223333222111111.",
        "..12211111111111111221..",
        "..12213313313313311221..",
        "....111111....1111111...",
        "....122221....1222211...",
        "....111111....1111111...",
    ], bank=1)

    # Super-Enemy B — STORM-WYVERN Frame 0 (60..65, 24x16, SP Pal 2 emerald-gold titan, sweeping wings UP!)
    put_meta24x16(60, [
        ".111................111.",
        "13321....11..11....12331",
        "132221..13211231..122231",
        ".122221.12222221.122221.",
        "..12222112222221122221..",
        "...122222231213222221...",
        "....1122223121322211....",
        ".....12222222222221.....",
        "....1222333333332221....",
        "...1221.13311331.1221...",
        "..1321...133331...1231..",
        "..111....112211....111..",
        "........11.11.11........",
        ".......131....131.......",
        ".......11......11.......",
        "........................",
    ], bank=1)

    # Super-Enemy B — STORM-WYVERN Frame 1 (66..71: ferocious swooping wings DOWN!)
    put_meta24x16(66, [
        "........................",
        ".........11..11.........",
        "........13211231........",
        ".......1222222221.......",
        "......122312213221......",
        ".....12223122132221.....",
        "...112222222222222211...",
        "..12222233333333222221..",
        ".132221.13311331.122231.",
        "133221...133331...122331",
        "13221....112211....12231",
        ".121....11.11.11....121.",
        "..1....131....131....1..",
        ".......11......11.......",
        "........................",
        "........................",
    ], bank=1)

    # Boss Projectiles (72..73 spinning Ground Ember, 74..75 crackling Lightning Orb — SP Pal 3!)
    put_tile(72, ["..1111..",".122321.","12333321","12332321","12233321","12222221",".122221.","..1111.."], bank=1)
    put_tile(73, ["..1111..",".122221.","12233221","12333321","12323321","12332221",".123221.","..1111.."], bank=1)
    put_tile(74, ["...111..","..1331..",".13321..","1333331.",".112331.","..1331..",".1321...",".111...."], bank=1)
    put_tile(75, ["..111...",".1331...","1333331.",".123321.","..13331.","...1331.","..1321..","..111..."], bank=1)

    # Real-Time Weather & Impact Particles (76=Ember Spark, 77=Storm Bolt/Rain, 78=Neural Star, 79=Twinkle Dot)
    put_tile(76, ["...11...","..1331..",".133331.","13322331",".133331.","..1331..","...11...","........"], bank=1)
    put_tile(77, [".....11.","....131.","...131..","..1321..",".1321...","131.....","11......","........"], bank=1)
    put_tile(78, ["...11...","...33...",".1.33.1.","13333331",".1.33.1.","...33...","...11...","........"], bank=1)
    put_tile(79, ["........","........","...11...","..1331..","..1331..","...11...","........","........"], bank=1)
    # Original Option C Pixel-Bot ?-Block Power-Ups (8x8 single-tile sprites -> 0 scanline overflow!)
    # 80 (0x50): Power Core (Mushroom-style shield energy capsule, SP Pal 3 gold/orange)
    put_tile(80, ["..1111..",".133331.","13233231","13333331",".112211.","..1331..","..1221..","...11..."], bank=1)
    # 81 (0x51): 1-UP Core (1-Up-style extra-bot capsule, SP Pal 2 cyan/white)
    put_tile(81, ["..1111..",".123321.","12322321","12333321",".112211.","..1331..","..1221..","...11..."], bank=1)

    return bytes(chr_rom)


# Zero-page map (ZERO collisions across 2 KB internal NES RAM!)
ACC_LO, ACC_HI = 0x00, 0x01
PTR0_L, PTR0_H = 0x02, 0x03
PTR1_L, PTR1_H = 0x04, 0x05
PTR2_L, PTR2_H = 0x06, 0x07
JMP_L,  JMP_H  = 0x08, 0x09
OY, OX, OC     = 0x0A, 0x0B, 0x0C
BEST_L, BEST_H, BEST_ID = 0x0D, 0x0E, 0x0F
DIFF_LVL       = 0x11
LFSR_L, LFSR_H = 0x12, 0x13
TMP0, TMP1, TMP2, TMP3 = 0x14, 0x15, 0x16, 0x17
# Interactive 60-FPS Giovanni player state in Zero Page ($90..$9F)
PL_X, PL_Y, PL_VY, PL_GRND = 0x90, 0x91, 0x92, 0x93
PL_PAD, PL_PREV_PAD, PL_GRAV_CNT, PL_FRAME = 0x94, 0x95, 0x96, 0x97
PL_DIR, PL_ANIM, PL_INV, GAME_MODE = 0x98, 0x99, 0x9A, 0x9B
PL_LIVES, PL_COINS, EDGE_PRESS, AI_PAD = 0x9C, 0x9D, 0x9E, 0x9F

# Permanent gameplay, enemy, Super-Enemy, Neural FX, HUD & 2A03 audio state ($0780..$07C7 = 72 B)
SFX_TMR, SFX_TYPE, BGM_TICK, BGM_STEP = 0x0780, 0x0781, 0x0782, 0x0783
PPU_Q_CNT, PPU_Q_ROW, PPU_Q_COL, PPU_Q_TILE = 0x0784, 0x0785, 0x0786, 0x0787
HUD_DIRTY, STAGE_NUM, SC_HI, SC_LO, TITLE_CUR = 0x0788, 0x0789, 0x078A, 0x078B, 0x078C
EN0_STATE, EN0_X, EN0_Y, EN0_VX = 0x0790, 0x0791, 0x0792, 0x0793
EN1_STATE, EN1_X, EN1_Y, EN1_BASEY, EN1_VX, EN1_PH = 0x0794, 0x0795, 0x0796, 0x0797, 0x0798, 0x0799
POP_TMR, POP_X, POP_Y, DEMO_TMR, IN_TITLE = 0x079A, 0x079B, 0x079C, 0x079D, 0x079E
BOSS_CD, FX_TYPE, NN_OBST, NN_AIR = 0x07A0, 0x07A1, 0x07A2, 0x07A3
NN_LAT, BOSS_TYPE, BOSS_HP, BOSS_X = 0x07A4, 0x07A5, 0x07A6, 0x07A7
BOSS_Y, BOSS_VX, BOSS_TMR, BOSS_HIT = 0x07A8, 0x07A9, 0x07AA, 0x07AB
PROJ_ACT, PROJ_X, PROJ_Y, PROJ_VX = 0x07AC, 0x07AD, 0x07AE, 0x07AF
SHAKE_TMR, FLASH_TMR, BOSS_VY, BOSS_BASEY = 0x07B0, 0x07B1, 0x07B2, 0x07B3
LIVE_Z         = 0x07B4  # 16 B ($07B4..$07C3): snapshot of Z_BASE for currently playing stage!
AI_BACK_TMR    = 0x07C4  # 1 B: frames to back up left when escaping an overhang in AI Auto-Demo
GAME_OVER      = 0x07C5  # 1 B: 0=normal, 1=GAME OVER active (LIVES=0)
GAME_OVER_TMR  = 0x07C6  # 1 B: debounce / auto-restart countdown in GAME OVER
NEXT_DIFF      = 0x07C7  # 1 B: snapshot of DIFF_LVL for currently playing stage
NN_OVL         = 0x07C8  # 1 B: 0=Live Game (Nametable 0 $2000), 1=Live Neural Net Overview Overlay (Nametable 1 $2400)
NN_PHASE       = 0x07C9  # 1 B: Live 6502 neural layer executing right now (1=FC0,2=FC1,3=D0,4=D1,5=D2,6=GRD,7=RDY)
ITEM_TYPE      = 0x07CA  # 1 B: Active ?-block power-up (0=none, 1=Power Core shield, 2=1-UP Core)
ITEM_X         = 0x07CB  # 1 B: Active power-up X
ITEM_Y         = 0x07CC  # 1 B: Active power-up Y
ITEM_VX        = 0x07CD  # 1 B: Active power-up VX (+1 / -1)
PL_POWER       = 0x07CE  # 1 B: 0=normal, 1=Overcharge Shield (absorbs 1 hit + smashes Brick tiles!)
HI_HI          = 0x07CF  # 1 B: Authentic 1985 in-ROM TOP SCORE high pair (00..99, preserved across Game Overs!)
HI_LO          = 0x07D0  # 1 B: Authentic 1985 in-ROM TOP SCORE low pair (00..99, preserved across Game Overs!)

ACT_ZP         = 0x40  # 32 B: hot Zero-Page activation cache ($40..$5F)!
EDGE_BASE      = 0x70  # 32 B: edge_ids[0..31] (16 rows x 2 cols)
Z_BASE         = 0xE0  # 16 B: z_int[0..15] ($E0..$EF — neural thread latent vector!)
# Dedicated NMI 60-Hz Game Thread Zero Page ($F0..$FB — 100% DISJOINT from neural thread $00..$8F / $A0..$EF!)
NMI_CNT        = 0xF0  # Incremented by hardware VBlank NMI
G_TMP0, G_TMP1, G_TMP2, G_TMP3, G_OC = 0xF1, 0xF2, 0xF3, 0xF4, 0xF5
NMI_ACTIVE     = 0xF6  # 1 = NMI runs live 60-Hz game/title/audio engine while main thread forges next stage!
NEXT_READY     = 0xF7  # 1 = Next stage is 100% forged & guardrail-verified in BUF_A ($0300..$03DF)!
FLIP_REQ       = 0xF8  # 1 = NMI requests 1-VBlank stage flip
NMI_BUSY       = 0xF9  # Re-entrancy guard for NMI game handler
AI_LAST_X      = 0xFA  # Anti-stuck tracker for AI Auto-Demo
AI_STUCK       = 0xFB  # Anti-stuck counter for AI Auto-Demo
TELEM_RAW      = 0xFC  # Increments right after RUN_D2_ARGMAX (before guardrail) for raw parity check!
TELEM_START    = 0xFD  # 1 while background 6502 neural inference is actively running
TELEM_DONE     = 0xFE  # Increments right after stage flip into LIVE_MAP + PPU upload
HW_PAD         = 0xFF  # Raw Controller 1 ($4016) snapshot (kept disjoint from AI_PAD/PL_PAD for clean EDGE_PRESS!)

LIVE_MAP = 0x0100  # 224 B ($0100..$01DF): CURRENT playable stage (14x16); 6502 Stack uses $01E0..$01FF (32 B, peak 20 B!)
BUF_A    = 0x0300  # 384 B ($0300..$047F): Background neural ping-pong A (h_fc0 [32], h_d0 [384], next out_tiles [224])
BUF_B    = 0x0480  # 768 B ($0480..$077F): Background neural ping-pong B (h_fc1 [128], h_d1 [768])
TMP_ACC_LO = 0xA0  # 32 B hot Zero-Page accumulator lo ($A0..$BF) -> saves 3,600+ B ROM & ~10% 6502 cycles!
TMP_ACC_HI = 0xC0  # 32 B hot Zero-Page accumulator hi ($C0..$DF)!


def _pack_u5_bursts(ones: list[int], twos: list[int]) -> list[tuple[list[int], list[int]]]:
    """
    Pack ±2 and ±1 channel indices into guaranteed-overflow-free 8-bit bursts (<= 248 <= 255):
    Each burst computes ((sum(t2) << 1) + sum(t1)) with 2*len(t2) + len(t1) <= 8 -> max 248!
    Uses 1-byte/2-cycle `ASL A` to fold up to 4 ±2 weights simultaneously!
    """
    bursts: list[tuple[list[int], list[int]]] = []
    i2, i1 = 0, 0
    while i2 < len(twos) or i1 < len(ones):
        t2 = twos[i2 : i2 + 4]
        i2 += len(t2)
        rem = 8 - 2 * len(t2)
        t1 = ones[i1 : i1 + rem]
        i1 += len(t1)
        bursts.append((t2, t1))
    return bursts


def _emit_burst_into_a(asm: Asm6502, t2: list[int], t1: list[int], base_zp: int) -> bool:
    """
    Emit exact burst value into A (0..248). Returns True iff Carry is GUARANTEED 0 upon exit!
    """
    if t2:
        asm.op("LDA", "zp", base_zp + t2[0])
        if len(t2) > 1:
            asm.op("CLC")
            for ic in t2[1:]:
                asm.op("ADC", "zp", base_zp + ic)
        asm.op("ASL", "acc")  # max 4*31=124 -> <=248, Carry is GUARANTEED 0!
        for ic in t1:
            asm.op("ADC", "zp", base_zp + ic)
        return True
    asm.op("LDA", "zp", base_zp + t1[0])
    if len(t1) > 1:
        asm.op("CLC")
        for ic in t1[1:]:
            asm.op("ADC", "zp", base_zp + ic)
        return True
    return False


def _emit_burst_into_a_zp(asm: Asm6502, t2_zps: list[int], t1_zps: list[int]) -> bool:
    """Emit exact burst value into A (0..248) from arbitrary Zero-Page addresses. Returns True iff Carry == 0!"""
    if t2_zps:
        asm.op("LDA", "zp", t2_zps[0])
        if len(t2_zps) > 1:
            asm.op("CLC")
            for zp in t2_zps[1:]:
                asm.op("ADC", "zp", zp)
        asm.op("ASL", "acc")
        for zp in t1_zps:
            asm.op("ADC", "zp", zp)
        return True
    asm.op("LDA", "zp", t1_zps[0])
    if len(t1_zps) > 1:
        asm.op("CLC")
        for zp in t1_zps[1:]:
            asm.op("ADC", "zp", zp)
        return True
    return False


def _emit_fast_relu_shift(asm: Asm6502, sh: int, zl: str, cl: str, sl: str, is_subroutine: bool = False):
    """
    Emit exact 16-bit signed ReLU + arithmetic right-shift `sh` + clamp [0..31].
    Entry: A = sum_hi (just added/loaded), ZP TMP0 = sum_lo.
    Exit: A = uint5 result in [0..31] at label `sl` (or RTS if is_subroutine).
    """
    asm.op("BMI", "rel", zl)
    if sh == 3:
        asm.op("BNE", "rel", cl)
        asm.op("LDA", "zp", TMP0)
        asm.op("LSR", "acc"); asm.op("LSR", "acc"); asm.op("LSR", "acc")
        if is_subroutine:
            asm.op("RTS")
        else:
            asm.op("BPL", "rel", sl)
    elif sh == 4:
        asm.op("CMP", "imm", 2); asm.op("BCS", "rel", cl)
        asm.op("TAX")
        asm.op("LDA", "zp", TMP0)
        asm.op("LSR", "acc"); asm.op("LSR", "acc"); asm.op("LSR", "acc"); asm.op("LSR", "acc")
        asm.op("DEX"); asm.op("BMI", "rel", sl)
        asm.op("ORA", "imm", 0x10)
        if is_subroutine:
            asm.op("RTS")
        else:
            asm.op("BPL", "rel", sl)
    elif sh == 5:
        asm.op("CMP", "imm", 4); asm.op("BCS", "rel", cl)
        asm.op("STA", "zp", ACC_HI)
        asm.op("LDA", "zp", TMP0)
        asm.op("ASL", "acc"); asm.op("ROL", "zp", ACC_HI)
        asm.op("ASL", "acc"); asm.op("ROL", "zp", ACC_HI)
        asm.op("ASL", "acc"); asm.op("ROL", "zp", ACC_HI)
        asm.op("LDA", "zp", ACC_HI)
        if is_subroutine:
            asm.op("RTS")
        else:
            asm.op("BPL", "rel", sl)
    else:
        asm.op("STA", "zp", ACC_HI); asm.op("LDA", "zp", TMP0)
        for _ in range(sh):
            asm.op("LSR", "zp", ACC_HI); asm.op("ROR", "acc")
        asm.op("LDX", "zp", ACC_HI); asm.op("BNE", "rel", cl)
        asm.op("CMP", "imm", 32); asm.op("BCC", "rel", sl)
    asm.label(cl); asm.op("LDA", "imm", 31)
    if is_subroutine:
        asm.op("RTS")
    else:
        asm.op("BNE", "rel", sl)
    asm.label(zl); asm.op("LDA", "imm", 0)
    if is_subroutine:
        asm.op("RTS")
    asm.label(sl)


def _emit_fc1_unrolled_bank(asm: Asm6502, w_fc1_nhwc: np.ndarray, b_fc1_nhwc: np.ndarray, sh_fc1: int, inline_fin_limit: int = 0):
    """
    H7/H10: 100% Unrolled 3-Cycle Zero-Page ADC FC1 (32 -> 128 NHWC -> BUF_B[$0480..$04FF]) for UNROM Bank 5!
    Inlines the first `inline_fin_limit` outputs directly (zero JSR/RTS/LDY, direct `STA BUF_B + oc`).
    """
    if inline_fin_limit < 128:
        asm.label("B_FC1_U_LO"); asm.bytes([int(v) & 0xFF for v in b_fc1_nhwc])
        asm.label("B_FC1_U_HI"); asm.bytes([(int(v) >> 8) & 0xFF for v in b_fc1_nhwc])
        asm.label("FC1_FINISH_OC")
        asm.op("CLC"); asm.op("ADC", "aby", "B_FC1_U_LO"); asm.op("STA", "zp", TMP0)
        asm.op("LDA", "zp", ACC_HI); asm.op("ADC", "aby", "B_FC1_U_HI")
        _emit_fast_relu_shift(asm, sh_fc1, "fc1f_zero", "fc1f_cap", "fc1f_st")
        asm.op("STA", "aby", BUF_B); asm.op("RTS")

    asm.label("FC1_UNROLLED_FN")
    for oc in range(128):
        wv = w_fc1_nhwc[oc]
        p1, p2, n1, n2 = [], [], [], []
        for ic in range(32):
            v = int(wv[ic])
            if v == 1: p1.append(ACT_ZP + ic)
            elif v == 2: p2.append(ACT_ZP + ic)
            elif v == -1: n1.append(ACT_ZP + ic)
            elif v == -2: n2.append(ACT_ZP + ic)
        p_bursts = _pack_u5_bursts(p1, p2)
        n_bursts = _pack_u5_bursts(n1, n2)
        rem_p = p_bursts[1:] if p_bursts else []
        rem_n = n_bursts[1:] if n_bursts else []
        has_rem = bool(rem_p or rem_n)

        if p_bursts and n_bursts:
            if not n_bursts[0][0] and len(n_bursts[0][1]) == 1:
                sub_zp = n_bursts[0][1][0]
            else:
                _emit_burst_into_a_zp(asm, n_bursts[0][0], n_bursts[0][1])
                asm.op("STA", "zp", TMP0)
                sub_zp = TMP0
            _emit_burst_into_a_zp(asm, p_bursts[0][0], p_bursts[0][1])
            asm.op("SEC"); asm.op("SBC", "zp", sub_zp)
            if has_rem:
                asm.op("STA", "zp", ACC_LO)
                asm.op("LDA", "imm", 0xFF); asm.op("ADC", "imm", 0x00); asm.op("STA", "zp", ACC_HI)
            else:
                asm.op("TAX")
                asm.op("LDA", "imm", 0xFF); asm.op("ADC", "imm", 0x00); asm.op("STA", "zp", ACC_HI)
                asm.op("TXA")
        elif p_bursts:
            asm.op("LDA", "imm", 0); asm.op("STA", "zp", ACC_HI)
            _emit_burst_into_a_zp(asm, p_bursts[0][0], p_bursts[0][1])
            if has_rem:
                asm.op("STA", "zp", ACC_LO)
        elif n_bursts:
            if not n_bursts[0][0] and len(n_bursts[0][1]) == 1:
                sub_zp = n_bursts[0][1][0]
            else:
                _emit_burst_into_a_zp(asm, n_bursts[0][0], n_bursts[0][1])
                asm.op("STA", "zp", TMP0)
                sub_zp = TMP0
            asm.op("LDA", "imm", 0); asm.op("SEC"); asm.op("SBC", "zp", sub_zp)
            if has_rem:
                asm.op("STA", "zp", ACC_LO)
                asm.op("LDA", "imm", 0xFF); asm.op("ADC", "imm", 0x00); asm.op("STA", "zp", ACC_HI)
            else:
                asm.op("TAX")
                asm.op("LDA", "imm", 0xFF); asm.op("ADC", "imm", 0x00); asm.op("STA", "zp", ACC_HI)
                asm.op("TXA")
        else:
            asm.op("LDA", "imm", 0); asm.op("STA", "zp", ACC_HI)

        for bi, (t2, t1) in enumerate(rem_p, start=1):
            is_last = (bi == len(rem_p)) and (not rem_n)
            c_zero = _emit_burst_into_a_zp(asm, t2, t1)
            if not c_zero:
                asm.op("CLC")
            asm.op("ADC", "zp", ACC_LO)
            if not is_last:
                asm.op("STA", "zp", ACC_LO)
            sk = f"fc1p_{oc}_{bi}"
            asm.op("BCC", "rel", sk); asm.op("INC", "zp", ACC_HI); asm.label(sk)
        for bi, (t2, t1) in enumerate(rem_n, start=1):
            is_last = (bi == len(rem_n))
            if not t2 and len(t1) == 1:
                asm.op("LDA", "zp", ACC_LO); asm.op("SEC"); asm.op("SBC", "zp", t1[0])
            else:
                _emit_burst_into_a_zp(asm, t2, t1)
                asm.op("STA", "zp", TMP0)
                asm.op("LDA", "zp", ACC_LO); asm.op("SEC"); asm.op("SBC", "zp", TMP0)
            if not is_last:
                asm.op("STA", "zp", ACC_LO)
            sk = f"fc1n_{oc}_{bi}"
            asm.op("BCS", "rel", sk); asm.op("DEC", "zp", ACC_HI); asm.label(sk)
        if oc < inline_fin_limit:
            blo = int(b_fc1_nhwc[oc]) & 0xFF
            bhi = (int(b_fc1_nhwc[oc]) >> 8) & 0xFF
            zl, cl, sl = f"fc1z_{oc}", f"fc1c_{oc}", f"fc1s_{oc}"
            asm.op("CLC"); asm.op("ADC", "imm", blo); asm.op("STA", "zp", TMP0)
            asm.op("LDA", "zp", ACC_HI); asm.op("ADC", "imm", bhi)
            _emit_fast_relu_shift(asm, sh_fc1, zl, cl, sl)
            asm.op("STA", "abs", BUF_B + oc)
        else:
            asm.op("LDY", "imm", oc); asm.op("JSR", "abs", "FC1_FINISH_OC")
    asm.op("RTS")


def _emit_d1_fused_parity_bank(asm: Asm6502, w_d1: np.ndarray, b_d1: np.ndarray, sh_d1: int, inline_finish: bool = False):
    """
    H6/H9: Fused 4-Tap Parity D1 + Inline ReLU/Shift/Clamp Finisher!
    All 4 neighbor pixels sit in Zero Page (N0=$20..$37, N1=$38..$4F, N2=$50..$67, N3=$A0..$B7 = 96 B).
    """
    if not inline_finish:
        asm.label("B_D1_LO"); asm.bytes([int(v) & 0xFF for v in b_d1])
        asm.label("B_D1_HI"); asm.bytes([(int(v) >> 8) & 0xFF for v in b_d1])

        # Entry: A = ACC_LO, ZP ACC_HI = ACC_HI, Y = oc (0..11) -> writes uint5 to (PTR2), Y!
        asm.label("D1_FINISH_OC")
        asm.op("CLC"); asm.op("ADC", "aby", "B_D1_LO"); asm.op("STA", "zp", TMP0)
        asm.op("LDA", "zp", ACC_HI); asm.op("ADC", "aby", "B_D1_HI")
        _emit_fast_relu_shift(asm, sh_d1, "d1f_zero", "d1f_cap", "d1f_st")
        asm.op("STA", "iny", PTR2_L); asm.op("RTS")

    for p in range(4):
        ky0, kx0 = p >> 1, p & 1
        asm.label(f"D1_PAR_{p}")
        taps = [
            (0x20, ky0,     kx0),
            (0x38, ky0,     kx0 + 2),
            (0x50, ky0 + 2, kx0),
            (0xA0, ky0 + 2, kx0 + 2),
        ]
        for oc in range(12):
            p1, p2, n1, n2 = [], [], [], []
            for base_zp, ky, kx in taps:
                wv = w_d1[:, oc, ky, kx]
                for ic in range(24):
                    v = int(wv[ic])
                    if v == 1: p1.append(base_zp + ic)
                    elif v == 2: p2.append(base_zp + ic)
                    elif v == -1: n1.append(base_zp + ic)
                    elif v == -2: n2.append(base_zp + ic)
            p_bursts = _pack_u5_bursts(p1, p2)
            n_bursts = _pack_u5_bursts(n1, n2)
            rem_p = p_bursts[1:] if p_bursts else []
            rem_n = n_bursts[1:] if n_bursts else []
            has_rem = bool(rem_p or rem_n)

            if p_bursts and n_bursts:
                if not n_bursts[0][0] and len(n_bursts[0][1]) == 1:
                    sub_zp = n_bursts[0][1][0]
                else:
                    _emit_burst_into_a_zp(asm, n_bursts[0][0], n_bursts[0][1])
                    asm.op("STA", "zp", TMP0)
                    sub_zp = TMP0
                _emit_burst_into_a_zp(asm, p_bursts[0][0], p_bursts[0][1])
                asm.op("SEC"); asm.op("SBC", "zp", sub_zp)
                if has_rem:
                    asm.op("STA", "zp", ACC_LO)
                    asm.op("LDA", "imm", 0xFF); asm.op("ADC", "imm", 0x00); asm.op("STA", "zp", ACC_HI)
                else:
                    asm.op("TAX")
                    asm.op("LDA", "imm", 0xFF); asm.op("ADC", "imm", 0x00); asm.op("STA", "zp", ACC_HI)
                    asm.op("TXA")
            elif p_bursts:
                asm.op("LDA", "imm", 0); asm.op("STA", "zp", ACC_HI)
                _emit_burst_into_a_zp(asm, p_bursts[0][0], p_bursts[0][1])
                if has_rem:
                    asm.op("STA", "zp", ACC_LO)
            elif n_bursts:
                if not n_bursts[0][0] and len(n_bursts[0][1]) == 1:
                    sub_zp = n_bursts[0][1][0]
                else:
                    _emit_burst_into_a_zp(asm, n_bursts[0][0], n_bursts[0][1])
                    asm.op("STA", "zp", TMP0)
                    sub_zp = TMP0
                asm.op("LDA", "imm", 0); asm.op("SEC"); asm.op("SBC", "zp", sub_zp)
                if has_rem:
                    asm.op("STA", "zp", ACC_LO)
                    asm.op("LDA", "imm", 0xFF); asm.op("ADC", "imm", 0x00); asm.op("STA", "zp", ACC_HI)
                else:
                    asm.op("TAX")
                    asm.op("LDA", "imm", 0xFF); asm.op("ADC", "imm", 0x00); asm.op("STA", "zp", ACC_HI)
                    asm.op("TXA")
            else:
                asm.op("LDA", "imm", 0); asm.op("STA", "zp", ACC_HI)

            for bi, (t2, t1) in enumerate(rem_p, start=1):
                is_last = (bi == len(rem_p)) and (not rem_n)
                c_zero = _emit_burst_into_a_zp(asm, t2, t1)
                if not c_zero:
                    asm.op("CLC")
                asm.op("ADC", "zp", ACC_LO)
                if not is_last:
                    asm.op("STA", "zp", ACC_LO)
                sk = f"d1fp_{p}_{oc}_{bi}"
                asm.op("BCC", "rel", sk); asm.op("INC", "zp", ACC_HI); asm.label(sk)
            for bi, (t2, t1) in enumerate(rem_n, start=1):
                is_last = (bi == len(rem_n))
                if not t2 and len(t1) == 1:
                    asm.op("LDA", "zp", ACC_LO); asm.op("SEC"); asm.op("SBC", "zp", t1[0])
                else:
                    _emit_burst_into_a_zp(asm, t2, t1)
                    asm.op("STA", "zp", TMP0)
                    asm.op("LDA", "zp", ACC_LO); asm.op("SEC"); asm.op("SBC", "zp", TMP0)
                if not is_last:
                    asm.op("STA", "zp", ACC_LO)
                sk = f"d1fn_{p}_{oc}_{bi}"
                asm.op("BCS", "rel", sk); asm.op("DEC", "zp", ACC_HI); asm.label(sk)
            if inline_finish:
                blo = int(b_d1[oc]) & 0xFF
                bhi = (int(b_d1[oc]) >> 8) & 0xFF
                zl, cl, sl = f"d1iz_{p}_{oc}", f"d1ic_{p}_{oc}", f"d1is_{p}_{oc}"
                asm.op("CLC"); asm.op("ADC", "imm", blo); asm.op("STA", "zp", TMP0)
                asm.op("LDA", "zp", ACC_HI); asm.op("ADC", "imm", bhi)
                _emit_fast_relu_shift(asm, sh_d1, zl, cl, sl)
                asm.op("LDY", "imm", oc); asm.op("STA", "iny", PTR2_L)
            else:
                asm.op("LDY", "imm", oc); asm.op("JSR", "abs", "D1_FINISH_OC")
        asm.op("RTS")


def _emit_d2_fused_parity_bank(asm: Asm6502, w_d2: np.ndarray, b_d2: np.ndarray, inline_fin_count: int = 0):
    """
    H2/H5/H9/H11: Fused 4-Tap Parity D2 with Shiftless Quarter-Bias Argmax!
    Since logit = 4*dot + b = 4*(dot + (b>>2)) + (b&3), comparing (dot + (b>>2)) directly
    with exact (b&3) tiebreak in ZP TMP1 eliminates 100% of `ASL; ROL; ASL; ROL` (-29k cyc & -200 B)!
    """
    b_q = [int(v) >> 2 for v in b_d2]
    b_r = [int(v) & 3 for v in b_d2]
    inline_oc0 = inline_fin_count >= 4
    inline_ocn_limit = max(0, inline_fin_count - 4)  # 0..36
    need_shared_ocn = inline_ocn_limit < 36
    if (not inline_oc0) or need_shared_ocn:
        asm.label("B_D2_LO"); asm.bytes([q & 0xFF for q in b_q])
        asm.label("B_D2_HI_S"); asm.bytes([((q >> 8) ^ 0x80) & 0xFF for q in b_q])
        asm.label("B_D2_R"); asm.bytes(b_r)

    if not inline_oc0:
        asm.label("D2_FINISH_OC0")
        asm.op("CLC"); asm.op("ADC", "abs", "B_D2_LO"); asm.op("STA", "zp", BEST_L)
        asm.op("LDA", "zp", ACC_HI); asm.op("ADC", "abs", "B_D2_HI_S"); asm.op("STA", "zp", BEST_H)
        asm.op("LDA", "imm", b_r[0]); asm.op("STA", "zp", TMP1)
        asm.op("LDA", "imm", 0); asm.op("STA", "zp", BEST_ID)
        asm.op("RTS")

    if need_shared_ocn:
        asm.label("D2_FINISH_OC")
        asm.op("CLC"); asm.op("ADC", "abx", "B_D2_LO"); asm.op("TAY")
        asm.op("LDA", "zp", ACC_HI); asm.op("ADC", "abx", "B_D2_HI_S")
        asm.op("CMP", "zp", BEST_H); asm.op("BCC", "rel", "d2f_ret"); asm.op("BNE", "rel", "d2f_take")
        asm.op("CPY", "zp", BEST_L); asm.op("BCC", "rel", "d2f_ret"); asm.op("BNE", "rel", "d2f_take")
        asm.op("PHA"); asm.op("LDA", "abx", "B_D2_R"); asm.op("CMP", "zp", TMP1)
        asm.op("BCC", "rel", "d2f_tie_no"); asm.op("BEQ", "rel", "d2f_tie_no")
        asm.op("PLA"); asm.op("JMP", "abs", "d2f_take")
        asm.label("d2f_tie_no"); asm.op("PLA"); asm.op("RTS")
        asm.label("d2f_take")
        asm.op("STA", "zp", BEST_H)
        asm.op("STY", "zp", BEST_L)
        asm.op("STX", "zp", BEST_ID)
        asm.op("LDA", "abx", "B_D2_R"); asm.op("STA", "zp", TMP1)
        asm.label("d2f_ret")
        asm.op("RTS")

    ocn_idx = 0
    for p in range(4):
        ky0, kx0 = p >> 1, p & 1
        asm.label(f"D2_PAR_{p}")
        taps = [
            (0x40, ky0,     kx0),
            (0x4C, ky0,     kx0 + 2),
            (0x58, ky0 + 2, kx0),
            (0x64, ky0 + 2, kx0 + 2),
        ]
        for oc in range(10):
            p1, p2, n1, n2 = [], [], [], []
            for base_zp, ky, kx in taps:
                wv = w_d2[:, oc, ky, kx]
                for ic in range(12):
                    v = int(wv[ic])
                    if v == 1: p1.append(base_zp + ic)
                    elif v == 2: p2.append(base_zp + ic)
                    elif v == -1: n1.append(base_zp + ic)
                    elif v == -2: n2.append(base_zp + ic)
            p_bursts = _pack_u5_bursts(p1, p2)
            n_bursts = _pack_u5_bursts(n1, n2)
            rem_p = p_bursts[1:] if p_bursts else []
            rem_n = n_bursts[1:] if n_bursts else []
            has_rem = bool(rem_p or rem_n)

            if p_bursts and n_bursts:
                if not n_bursts[0][0] and len(n_bursts[0][1]) == 1:
                    sub_zp = n_bursts[0][1][0]
                else:
                    _emit_burst_into_a_zp(asm, n_bursts[0][0], n_bursts[0][1])
                    asm.op("STA", "zp", TMP0)
                    sub_zp = TMP0
                _emit_burst_into_a_zp(asm, p_bursts[0][0], p_bursts[0][1])
                asm.op("SEC"); asm.op("SBC", "zp", sub_zp)
                if has_rem:
                    asm.op("STA", "zp", ACC_LO)
                    asm.op("LDA", "imm", 0xFF); asm.op("ADC", "imm", 0x00); asm.op("STA", "zp", ACC_HI)
                else:
                    asm.op("TAY")
                    asm.op("LDA", "imm", 0xFF); asm.op("ADC", "imm", 0x00); asm.op("STA", "zp", ACC_HI)
                    asm.op("TYA")
            elif p_bursts:
                asm.op("LDA", "imm", 0); asm.op("STA", "zp", ACC_HI)
                _emit_burst_into_a_zp(asm, p_bursts[0][0], p_bursts[0][1])
                if has_rem:
                    asm.op("STA", "zp", ACC_LO)
            elif n_bursts:
                if not n_bursts[0][0] and len(n_bursts[0][1]) == 1:
                    sub_zp = n_bursts[0][1][0]
                else:
                    _emit_burst_into_a_zp(asm, n_bursts[0][0], n_bursts[0][1])
                    asm.op("STA", "zp", TMP0)
                    sub_zp = TMP0
                asm.op("LDA", "imm", 0); asm.op("SEC"); asm.op("SBC", "zp", sub_zp)
                if has_rem:
                    asm.op("STA", "zp", ACC_LO)
                    asm.op("LDA", "imm", 0xFF); asm.op("ADC", "imm", 0x00); asm.op("STA", "zp", ACC_HI)
                else:
                    asm.op("TAY")
                    asm.op("LDA", "imm", 0xFF); asm.op("ADC", "imm", 0x00); asm.op("STA", "zp", ACC_HI)
                    asm.op("TYA")
            else:
                asm.op("LDA", "imm", 0); asm.op("STA", "zp", ACC_HI)

            for bi, (t2, t1) in enumerate(rem_p, start=1):
                is_last = (bi == len(rem_p)) and (not rem_n)
                c_zero = _emit_burst_into_a_zp(asm, t2, t1)
                if not c_zero:
                    asm.op("CLC")
                asm.op("ADC", "zp", ACC_LO)
                if not is_last:
                    asm.op("STA", "zp", ACC_LO)
                sk = f"d2fp_{p}_{oc}_{bi}"
                asm.op("BCC", "rel", sk); asm.op("INC", "zp", ACC_HI); asm.label(sk)
            for bi, (t2, t1) in enumerate(rem_n, start=1):
                is_last = (bi == len(rem_n))
                if not t2 and len(t1) == 1:
                    asm.op("LDA", "zp", ACC_LO); asm.op("SEC"); asm.op("SBC", "zp", t1[0])
                else:
                    _emit_burst_into_a_zp(asm, t2, t1)
                    asm.op("STA", "zp", TMP0)
                    asm.op("LDA", "zp", ACC_LO); asm.op("SEC"); asm.op("SBC", "zp", TMP0)
                if not is_last:
                    asm.op("STA", "zp", ACC_LO)
                sk = f"d2fn_{p}_{oc}_{bi}"
                asm.op("BCS", "rel", sk); asm.op("DEC", "zp", ACC_HI); asm.label(sk)
            if oc == 0:
                if inline_oc0:
                    q0_lo = b_q[0] & 0xFF
                    q0_hi_s = ((b_q[0] >> 8) ^ 0x80) & 0xFF
                    asm.op("CLC"); asm.op("ADC", "imm", q0_lo); asm.op("STA", "zp", BEST_L)
                    asm.op("LDA", "zp", ACC_HI); asm.op("ADC", "imm", q0_hi_s); asm.op("STA", "zp", BEST_H)
                    asm.op("LDA", "imm", b_r[0]); asm.op("STA", "zp", TMP1)
                    asm.op("LDA", "imm", 0); asm.op("STA", "zp", BEST_ID)
                else:
                    asm.op("JSR", "abs", "D2_FINISH_OC0")
            else:
                if ocn_idx < inline_ocn_limit:
                    qlo = b_q[oc] & 0xFF
                    qhi_s = ((b_q[oc] >> 8) ^ 0x80) & 0xFF
                    roc = b_r[oc]
                    tk, sk = f"d2it_{p}_{oc}", f"d2is_{p}_{oc}"
                    asm.op("CLC"); asm.op("ADC", "imm", qlo); asm.op("TAY")
                    asm.op("LDA", "zp", ACC_HI); asm.op("ADC", "imm", qhi_s)
                    asm.op("CMP", "zp", BEST_H); asm.op("BCC", "rel", sk); asm.op("BNE", "rel", tk)
                    asm.op("CPY", "zp", BEST_L); asm.op("BCC", "rel", sk)
                    if roc == 0:
                        asm.op("BEQ", "rel", sk)
                    else:
                        asm.op("BNE", "rel", tk)
                        asm.op("LDX", "imm", roc); asm.op("CPX", "zp", TMP1)
                        asm.op("BCC", "rel", sk); asm.op("BEQ", "rel", sk)
                    asm.label(tk)
                    asm.op("STA", "zp", BEST_H); asm.op("STY", "zp", BEST_L)
                    asm.op("LDA", "imm", oc); asm.op("STA", "zp", BEST_ID)
                    asm.op("LDA", "imm", roc); asm.op("STA", "zp", TMP1)
                    asm.label(sk)
                else:
                    asm.op("LDX", "imm", oc); asm.op("JSR", "abs", "D2_FINISH_OC")
                ocn_idx += 1
        asm.op("RTS")


def _emit_unrolled_tap_fn(asm: Asm6502, tag: str, w_iohw: np.ndarray, tap: int, in_c: int, out_c: int):
    """
    Emit a blazing-fast 3-cycle-per-weight unrolled 6502 Zero-Page `ADC $40+ic` tap subroutine
    with `ASL A` ±2-weight folding (ZERO multiplies, ZERO 8-bit overflow!).
    """
    ky, kx = tap >> 2, tap & 3
    for oc in range(out_c):
        w_vec = w_iohw[:, oc, ky, kx]
        p1, p2, n1, n2 = [], [], [], []
        for i in range(in_c):
            v = int(w_vec[i])
            if v == 1: p1.append(i)
            elif v == 2: p2.append(i)
            elif v == -1: n1.append(i)
            elif v == -2: n2.append(i)
        if not (p1 or p2 or n1 or n2):
            continue
        for bi, (t2, t1) in enumerate(_pack_u5_bursts(p1, p2)):
            c_zero = _emit_burst_into_a(asm, t2, t1, ACT_ZP)
            if not c_zero:
                asm.op("CLC")
            asm.op("ADC", "zp", TMP_ACC_LO + oc); asm.op("STA", "zp", TMP_ACC_LO + oc)
            sk = f"{tag}p_{tap}_{oc}_{bi}"
            asm.op("BCC", "rel", sk); asm.op("INC", "zp", TMP_ACC_HI + oc); asm.label(sk)
        for bi, (t2, t1) in enumerate(_pack_u5_bursts(n1, n2)):
            if not t2 and len(t1) == 1:
                asm.op("LDA", "zp", TMP_ACC_LO + oc); asm.op("SEC"); asm.op("SBC", "zp", ACT_ZP + t1[0]); asm.op("STA", "zp", TMP_ACC_LO + oc)
            else:
                _emit_burst_into_a(asm, t2, t1, ACT_ZP)
                asm.op("STA", "zp", TMP0)
                asm.op("LDA", "zp", TMP_ACC_LO + oc); asm.op("SEC"); asm.op("SBC", "zp", TMP0); asm.op("STA", "zp", TMP_ACC_LO + oc)
            sk = f"{tag}n_{tap}_{oc}_{bi}"
            asm.op("BCS", "rel", sk); asm.op("DEC", "zp", TMP_ACC_HI + oc); asm.label(sk)
    asm.op("RTS")


def _emit_sparse_stream_layer(asm: Asm6502, w_2d: np.ndarray, is_conv: bool = False):
    """Emit compact 1-byte sparse index stream supporting {-2,-1,0,+1,+2} (repeats idx for ±2!)."""
    if not is_conv:
        for o in range(w_2d.shape[0]):
            pos, neg = [], []
            for i in range(w_2d.shape[1]):
                v = int(w_2d[o, i])
                if v == 1: pos.append(i)
                elif v == 2: pos.extend([i, i])
                elif v == -1: neg.append(i)
                elif v == -2: neg.extend([i, i])
            asm.bytes(pos + [0x80] + neg + [0x80])


def _emit_ptr_table(asm: Asm6502, prefix: str, lbls: list[str]):
    asm.label(f"{prefix}_LO")
    for l in lbls:
        asm.fixups.append((len(asm.buf), "lo8", l, 0)); asm.buf.append(0)
    asm.label(f"{prefix}_HI")
    for l in lbls:
        asm.fixups.append((len(asm.buf), "hi8", l, 0)); asm.buf.append(0)


def _emit_common_engine(
    asm: Asm6502,
    sh_fc0: int, sh_fc1: int, sh_d0: int, sh_d1: int,
    b_fc0, b_fc1_nhwc, b_d0, b_d1, b_d2,
    is_unrom: bool,
    d0_unrolled: bool,
    ext_labels: dict[str, int] | None = None,
    d1_bank: int = 4,
    fc1_bank: int = 5,
    d0_par_banks: list[int] | None = None,
    d0_hybrid: bool = False,
):
    """
    Emit complete 6502 Reset + Interactive 60-FPS Giovanni + APU SFX + 5-layer Neural Engine +
    Complete Vertical-Pipe/Pit Guardrail + NES 2C02 PPU Uploader!
    In UNROM mode, this entire engine sits in Fixed Bank 3 ($C000-$FFFF) and calls switchable
    Banks 0, 1, 2 at $8000-$BFFF via bus-conflict-safe `STA UNROM_BANK_LUT, X`!
    """
    if ext_labels:
        for k, v in ext_labels.items():
            if not k.startswith("__DATA_"):
                asm.labels[k] = v

    def switch_bank(bank_id: int):
        if is_unrom:
            asm.op("LDX", "imm", bank_id)
            asm.op("LDA", "abx", "UNROM_BANK_LUT")
            asm.op("STA", "abx", "UNROM_BANK_LUT")

    # ── 1. NES Hardware Reset & Cold-Boot Warmup Initialization ───────────────
    asm.label("RESET")
    asm.op("SEI")
    asm.op("CLD")
    asm.op("LDA", "imm", 0x00)
    asm.op("STA", "abs", 0x2000)       # Disable NMI immediately (within 8 cyc on physical NES-001 Soft Reset!)
    asm.op("STA", "abs", 0x2001)       # Disable rendering immediately
    asm.op("STA", "zp", NMI_ACTIVE)    # Guard against any edge-case Soft Reset NMI before $2000 write
    asm.op("STA", "abs", 0x4010)       # Disable DMC IRQ!
    asm.op("STA", "abs", 0x4015)       # Silence all 2A03 APU channels immediately on Soft Reset!
    asm.op("LDA", "imm", 0x40); asm.op("STA", "abs", 0x4017)  # Disable APU Frame IRQ!
    asm.op("LDX", "imm", 0xFF); asm.op("TXS")
    # Clear stale power-on/reset $2002.7 before waiting 2 full VBlanks for 2C02 cold-boot warmup!
    asm.op("BIT", "abs", 0x2002)
    asm.label("vbl1"); asm.op("BIT", "abs", 0x2002); asm.op("BPL", "rel", "vbl1")
    asm.label("vbl2"); asm.op("BIT", "abs", 0x2002); asm.op("BPL", "rel", "vbl2")
    # Re-write $2000/$2001 after 2C02 warmup (cold-boot PPU ignores writes during first ~29,658 cycles!)
    asm.op("LDA", "imm", 0x00)
    asm.op("STA", "abs", 0x2000)
    asm.op("STA", "abs", 0x2001)
    # Enable NES 2A03 APU Pulse 1 (SFX) + Pulse 2 (Lead) + Triangle (Bass) + Noise (Thunder/Stomp!): $4015 = $0F!
    asm.op("LDA", "imm", 0x0F); asm.op("STA", "abs", 0x4015)
    asm.op("LDA", "imm", 0x30); asm.op("STA", "abs", 0x4000); asm.op("STA", "abs", 0x4004); asm.op("STA", "abs", 0x400C)
    asm.op("LDA", "imm", 0x00); asm.op("STA", "abs", 0x4008)

    asm.op("LDA", "imm", 0x00); asm.op("TAX")
    asm.label("clr_zp"); asm.op("STA", "zpx", 0x00); asm.op("INX"); asm.op("BNE", "rel", "clr_zp")
    asm.op("LDX", "imm", 0x50)
    asm.label("clr_gstate"); asm.op("STA", "abx", 0x0780); asm.op("DEX"); asm.op("BPL", "rel", "clr_gstate")
    asm.op("LDX", "imm", 0x00); asm.op("LDA", "imm", 0xFF)
    asm.label("clr_oam"); asm.op("STA", "abx", 0x0200); asm.op("INX"); asm.op("BNE", "rel", "clr_oam")

    if is_unrom:
        # Stock 1986 UNROM-128 PCB uses 8 KB CHR-RAM ($0000-$1FFF): copy Bank 6 pattern tables into CHR-RAM at RESET!
        switch_bank(6)
        asm.op("BIT", "abs", 0x2002)
        asm.op("LDA", "imm", 0x00); asm.op("STA", "abs", 0x2006); asm.op("STA", "abs", 0x2006)
        asm.op("STA", "zp", PTR0_L)
        asm.op("LDA", "imm", 0x80); asm.op("STA", "zp", PTR0_H)
        asm.op("LDX", "imm", 0x20); asm.op("LDY", "imm", 0x00)
        asm.label("unrom_chr_cp")
        asm.op("LDA", "iny", PTR0_L); asm.op("STA", "abs", 0x2007)
        asm.op("INY"); asm.op("BNE", "rel", "unrom_chr_cp")
        asm.op("INC", "zp", PTR0_H); asm.op("DEX"); asm.op("BNE", "rel", "unrom_chr_cp")

    # Seed 16-bit LFSR ($1985 — the year of the NES!), difficulty=3, lives=3, BOSS_CD=3 (first Super Stage on Stage 3!)
    asm.op("LDA", "imm", 0x85); asm.op("STA", "zp", LFSR_L)
    asm.op("LDA", "imm", 0x19); asm.op("STA", "zp", LFSR_H)
    asm.op("LDA", "imm", 3);    asm.op("STA", "zp", DIFF_LVL); asm.op("STA", "zp", PL_LIVES); asm.op("STA", "abs", BOSS_CD)
    asm.op("LDA", "imm", 1)
    for off in (28, 29, 30, 31):
        asm.op("STA", "zp", EDGE_BASE + off)

    # Upload 32-byte 1985 Overworld Hardware Palette (16 B BG from PAL_FX_TABLE + 16 B SP from NES_SP_PALETTE) to PPU $3F00
    asm.op("BIT", "abs", 0x2002)
    asm.op("LDA", "imm", 0x3F); asm.op("STA", "abs", 0x2006)
    asm.op("LDA", "imm", 0x00); asm.op("STA", "abs", 0x2006)
    asm.op("LDX", "imm", 0)
    asm.label("pal_bg_lp")
    asm.op("LDA", "abx", "PAL_FX_TABLE"); asm.op("STA", "abs", 0x2007)
    asm.op("INX"); asm.op("CPX", "imm", 16); asm.op("BNE", "rel", "pal_bg_lp")
    asm.op("LDX", "imm", 0)
    asm.label("pal_sp_lp")
    asm.op("LDA", "abx", "NES_SP_PALETTE"); asm.op("STA", "abs", 0x2007)
    asm.op("INX"); asm.op("CPX", "imm", 16); asm.op("BNE", "rel", "pal_sp_lp")

    # ── 1B. Authentic 1985 Title Screen & Mode Selector (1P PLAY vs AI AUTO-DEMO!) ──
    asm.label("SHOW_TITLE_SCREEN")
    asm.op("LDA", "imm", 0x00); asm.op("STA", "abs", 0x2001)
    asm.op("BIT", "abs", 0x2002)
    asm.op("LDA", "imm", 0x20); asm.op("STA", "abs", 0x2006)
    asm.op("LDA", "imm", 0x00); asm.op("STA", "abs", 0x2006)
    # Clear entire 960-byte Nametable 0 to Sky (0)
    asm.op("LDY", "imm", 30)
    asm.label("t_clr_r")
    asm.op("LDX", "imm", 32); asm.op("LDA", "imm", 0)
    asm.label("t_clr_c"); asm.op("STA", "abs", 0x2007); asm.op("DEX"); asm.op("BNE", "rel", "t_clr_c")
    asm.op("DEY"); asm.op("BNE", "rel", "t_clr_r")

    # Execute compact Title Screen Draw Command List (incl. RLE Attribute Table $23C0..$23FF!) via shared RUN_PPU_RLE!
    asm.lda_lo("TITLE_DRAW_LIST"); asm.op("STA", "zp", PTR0_L)
    asm.lda_hi("TITLE_DRAW_LIST"); asm.op("STA", "zp", PTR0_H)
    asm.op("JSR", "abs", "RUN_PPU_RLE")

    # Fill bottom 4 tile rows ($2340..$23BF = rows 26..29) with crisp cracked Ground Cobbles!
    asm.op("BIT", "abs", 0x2002)
    asm.op("LDA", "imm", 0x23); asm.op("STA", "abs", 0x2006)
    asm.op("LDA", "imm", 0x40); asm.op("STA", "abs", 0x2006)
    asm.op("LDY", "imm", 2)
    asm.label("t_gnd_pair")
    asm.op("LDX", "imm", 16)
    asm.label("t_gnd_a")
    asm.op("LDA", "imm", 4); asm.op("STA", "abs", 0x2007)
    asm.op("LDA", "imm", 5); asm.op("STA", "abs", 0x2007)
    asm.op("DEX"); asm.op("BNE", "rel", "t_gnd_a")
    asm.op("LDX", "imm", 16)
    asm.label("t_gnd_b")
    asm.op("LDA", "imm", 6); asm.op("STA", "abs", 0x2007)
    asm.op("LDA", "imm", 7); asm.op("STA", "abs", 0x2007)
    asm.op("DEX"); asm.op("BNE", "rel", "t_gnd_b")
    asm.op("DEY"); asm.op("BNE", "rel", "t_gnd_pair")

    # ── 1C. Pre-Render Static Neural Network Overview Overlay into Hardware Nametable 1 ($2400-$27FF)! ──
    # Toggleable instantaneously in 1 VBlank ($2000 bit 0: $88 <-> $89, 0 blackout, 0 mid-frame writes!) via DOWN!
    asm.op("BIT", "abs", 0x2002)
    asm.op("LDA", "imm", 0x24); asm.op("STA", "abs", 0x2006)
    asm.op("LDA", "imm", 0x00); asm.op("STA", "abs", 0x2006)
    asm.op("LDY", "imm", 30)
    asm.label("nn_clr_r")
    asm.op("LDX", "imm", 32); asm.op("LDA", "imm", 0)
    asm.label("nn_clr_c"); asm.op("STA", "abs", 0x2007); asm.op("DEX"); asm.op("BNE", "rel", "nn_clr_c")
    asm.op("DEY"); asm.op("BNE", "rel", "nn_clr_r")
    # Upload 64-byte NN Overlay Attribute Table ($27C0..$27FF) from compact 8-byte row table (saves 44 B ROM!)
    asm.op("LDX", "imm", 0)
    asm.label("nn_attr_r")
    asm.op("LDA", "abx", "NN_OVL_ATTR_8"); asm.op("LDY", "imm", 8)
    asm.label("nn_attr_c"); asm.op("STA", "abs", 0x2007); asm.op("DEY"); asm.op("BNE", "rel", "nn_attr_c")
    asm.op("INX"); asm.op("CPX", "imm", 8); asm.op("BNE", "rel", "nn_attr_r")
    asm.lda_lo("NN_OVL_DRAW_LIST"); asm.op("STA", "zp", PTR0_L)
    asm.lda_hi("NN_OVL_DRAW_LIST"); asm.op("STA", "zp", PTR0_H)
    asm.op("JSR", "abs", "RUN_PPU_RLE")

    # Place animated Title Screen cast (Giovanni, Patrol Shroom, Sky-Flapper!)
    asm.op("LDA", "imm", 84);  asm.op("STA", "zp", PL_X)
    asm.op("LDA", "imm", 191); asm.op("STA", "zp", PL_Y)
    asm.op("LDA", "imm", 1);   asm.op("STA", "zp", PL_GRND); asm.op("STA", "abs", IN_TITLE)
    asm.op("STA", "abs", EN0_STATE); asm.op("STA", "abs", EN1_STATE)
    asm.op("LDA", "imm", 156); asm.op("STA", "abs", EN0_X)
    asm.op("LDA", "imm", 191); asm.op("STA", "abs", EN0_Y)
    asm.op("LDA", "imm", 0xFF); asm.op("STA", "abs", EN0_VX)
    asm.op("LDA", "imm", 178); asm.op("STA", "abs", EN1_X)
    asm.op("LDA", "imm", 108); asm.op("STA", "abs", EN1_Y); asm.op("STA", "abs", EN1_BASEY)
    asm.op("LDA", "imm", 0);   asm.op("STA", "zp", PL_DIR); asm.op("STA", "zp", PL_INV)
    # Build Title Screen OAM & DMA ($4014) inside VBlank BEFORE enabling $2001 (prevents real 2C02G OAM DRAM garbage flash!)
    asm.op("JSR", "abs", "BUILD_ALL_OAM")
    asm.op("BIT", "abs", 0x2002)
    asm.label("vbl_title_on"); asm.op("BIT", "abs", 0x2002); asm.op("BPL", "rel", "vbl_title_on")
    asm.op("LDA", "imm", 0x00); asm.op("STA", "abs", 0x2003)
    asm.op("LDA", "imm", 0x02); asm.op("STA", "abs", 0x4014)
    asm.op("LDA", "imm", 0x00); asm.op("STA", "abs", 0x2005); asm.op("STA", "abs", 0x2005)
    asm.op("LDA", "imm", 1);    asm.op("STA", "zp", NMI_ACTIVE)  # Hand 60-Hz Title + Gameplay + Audio to NMI!
    asm.op("LDA", "imm", 0x88); asm.op("STA", "abs", 0x2000)     # Enable VBlank NMI ($88) for true 60 Hz multitasking!
    asm.op("LDA", "imm", 0x1E); asm.op("STA", "abs", 0x2001)

    # ── 2. MAIN THREAD: Preemptive Background 6502 Neural Forging Loop ────────
    # Runs continuously in the ~85% spare CPU cycles while NMI plays the Title Screen or current Stage at locked 60 FPS!
    asm.label("MAIN_GEN_LOOP")
    # Sample latent vector z[0..15] from exact $1985 LFSR (ZERO interference from NMI game thread!)
    asm.op("LDX", "imm", 0)
    asm.label("gen_z_loop")
    asm.op("JSR", "abs", "LFSR_NEXT")
    asm.op("AND", "imm", 0x07); asm.op("TAY")
    asm.op("LDA", "aby", "Z_LUT_8"); asm.op("STA", "zpx", Z_BASE)
    asm.op("INX"); asm.op("CPX", "imm", 16); asm.op("BNE", "rel", "gen_z_loop")

    # Signal exact start of background neural inference (NMI keeps running at 60 FPS with continuous 4-ch music!)
    asm.op("LDA", "imm", 0); asm.op("STA", "zp", NEXT_READY)
    asm.op("LDA", "imm", 1); asm.op("STA", "zp", TELEM_START); asm.op("STA", "abs", NN_PHASE)

    switch_bank(0)
    asm.op("JSR", "abs", "RUN_FC0")
    asm.op("LDA", "imm", 2); asm.op("STA", "abs", NN_PHASE)
    if is_unrom:
        switch_bank(fc1_bank)
    asm.op("JSR", "abs", "RUN_FC1")
    asm.op("LDA", "imm", 3); asm.op("STA", "abs", NN_PHASE)
    switch_bank(1)
    asm.op("JSR", "abs", "RUN_D0")
    asm.op("LDA", "imm", 4); asm.op("STA", "abs", NN_PHASE)
    switch_bank(d1_bank)
    asm.op("JSR", "abs", "RUN_D1")
    asm.op("LDA", "imm", 5); asm.op("STA", "abs", NN_PHASE)
    switch_bank(0)
    asm.op("JSR", "abs", "RUN_D2_ARGMAX")
    asm.op("INC", "zp", TELEM_RAW)  # Raw pre-repair argmax ready in BUF_A ($0300..$03DF) for bit-exact verifier!

    # Complete 6502 Guardrail (vertical pipe stems + max 4-tile pipes + max 3-tile pits!) & seam snapshot for Stage N+2!
    asm.op("LDA", "imm", 6); asm.op("STA", "abs", NN_PHASE)
    asm.op("JSR", "abs", "REPAIR_COMPLETE_6502")
    asm.op("JSR", "abs", "UPDATE_PREV_EDGE")

    # Background forge complete! Mark NEXT_READY=1 & NN_PHASE=7 and wait idly while player finishes current stage at 60 FPS!
    asm.op("LDA", "imm", 0); asm.op("STA", "zp", TELEM_START)
    asm.op("LDA", "imm", 1); asm.op("STA", "zp", NEXT_READY)
    asm.op("LDA", "imm", 7); asm.op("STA", "abs", NN_PHASE)

    asm.label("WAIT_FLIP_REQ")
    asm.op("LDA", "zp", FLIP_REQ); asm.op("BEQ", "rel", "WAIT_FLIP_REQ")

    # ── 2A. 2-Frame Stage Flip (~33 ms VBlank-synced swap — ZERO "FORGING" wait, continuous 4-ch 2A03 BGM) ──
    asm.op("LDA", "imm", 0); asm.op("STA", "zp", NMI_ACTIVE)
    asm.op("STA", "abs", PPU_Q_CNT); asm.op("STA", "abs", POP_TMR); asm.op("STA", "abs", SFX_TMR)
    asm.op("STA", "abs", SHAKE_TMR); asm.op("STA", "abs", FLASH_TMR); asm.op("STA", "abs", PROJ_ACT)
    asm.op("STA", "abs", AI_BACK_TMR); asm.op("STA", "zp", AI_STUCK)
    asm.op("LDA", "imm", 0xFF); asm.op("STA", "abs", 0x0238)  # Hide title cursor!

    # Copy pre-forged BUF_A ($0300..$03DF) -> LIVE_MAP ($0100..$01DF) (224 B) & Z_BASE -> LIVE_Z (16 B)!
    asm.op("LDX", "imm", 0)
    asm.label("cp_map_lp")
    asm.op("LDA", "abx", BUF_A); asm.op("STA", "abx", LIVE_MAP)
    asm.op("INX"); asm.op("CPX", "imm", 224); asm.op("BNE", "rel", "cp_map_lp")
    asm.op("LDX", "imm", 15)
    asm.label("cp_z_lp")
    asm.op("LDA", "zpx", Z_BASE); asm.op("STA", "abx", LIVE_Z)
    asm.op("DEX"); asm.op("BPL", "rel", "cp_z_lp")
    asm.op("LDA", "zp", DIFF_LVL); asm.op("STA", "abs", NEXT_DIFF)

    # Increment stage counter (1..99), spawn Giovanni & animated enemies, build OAM, upload full 2C02 frame!
    asm.op("INC", "abs", STAGE_NUM)
    asm.op("LDA", "abs", STAGE_NUM); asm.op("CMP", "imm", 100); asm.op("BCC", "rel", "stg_ok")
    asm.op("LDA", "imm", 1); asm.op("STA", "abs", STAGE_NUM)
    asm.label("stg_ok")

    asm.op("LDA", "imm", 16);  asm.op("STA", "zp", PL_X); asm.op("STA", "zp", AI_LAST_X)
    asm.op("LDA", "imm", 191); asm.op("STA", "zp", PL_Y)
    asm.op("LDA", "imm", 0);   asm.op("STA", "zp", PL_VY); asm.op("STA", "zp", PL_GRAV_CNT)
    asm.op("STA", "zp", PL_DIR); asm.op("STA", "zp", PL_ANIM); asm.op("STA", "zp", PL_INV); asm.op("STA", "abs", DEMO_TMR)
    asm.op("LDA", "imm", 1);   asm.op("STA", "zp", PL_GRND)
    asm.op("JSR", "abs", "SPAWN_ENEMIES")
    asm.op("JSR", "abs", "BUILD_ALL_OAM")
    asm.op("JSR", "abs", "UPLOAD_TO_PPU")

    # Play authentic NES 2A03 Pulse 1 Stage-Transition Chime (even length-counter index $20 = 40 half-frames)!
    asm.op("LDX", "imm", 24); asm.op("JSR", "abs", "PLAY_P1_SFX")

    # Signal completion (increment screen counter $FE, ramp difficulty 1..7), resume 60 FPS NMI, forge Stage N+2!
    asm.op("INC", "zp", TELEM_DONE)
    asm.op("INC", "zp", DIFF_LVL)
    asm.op("LDA", "zp", DIFF_LVL); asm.op("CMP", "imm", 8); asm.op("BNE", "rel", "diff_ok")
    asm.op("LDA", "imm", 2); asm.op("STA", "zp", DIFF_LVL)
    asm.label("diff_ok")
    asm.op("LDA", "imm", 0); asm.op("STA", "zp", FLIP_REQ); asm.op("STA", "zp", NEXT_READY)
    asm.op("LDA", "imm", 1); asm.op("STA", "zp", NMI_ACTIVE)
    asm.op("JMP", "abs", "MAIN_GEN_LOOP")

    # ── 2B. Preemptive 60-Hz NMI Game Engine (Title, Game Over, Live Gameplay, Audio & 2C02 VBlank!) ──
    # Uses ONLY disjoint Zero Page ($90..$9F, $F0..$FB), LIVE_MAP ($0100..$01DF), OAM ($0200..$02FF) & $0780..$07C7!
    asm.label("NMI_RTI")
    asm.op("INC", "zp", NMI_CNT)
    asm.op("PHA"); asm.op("TXA"); asm.op("PHA"); asm.op("TYA"); asm.op("PHA")
    asm.op("LDA", "zp", NMI_ACTIVE); asm.op("BEQ", "rel", "nmi_out_j")
    asm.op("LDA", "zp", NMI_BUSY);   asm.op("BNE", "rel", "nmi_out_j")
    asm.op("INC", "zp", NMI_BUSY)
    asm.op("JSR", "abs", "NMI_GAME_TICK")
    asm.op("LDA", "imm", 0); asm.op("STA", "zp", NMI_BUSY)
    asm.label("nmi_out_j")
    asm.op("PLA"); asm.op("TAY"); asm.op("PLA"); asm.op("TAX"); asm.op("PLA")
    asm.label("IRQ_RTI")
    asm.op("RTI")

    asm.label("NMI_GAME_TICK")
    asm.op("INC", "zp", PL_FRAME)
    # 1) STRICT VBLANK PPU UPDATES FIRST (~1,150 cycles — well inside 2,273-cycle NTSC VBlank, 0 mid-frame $2007 writes!)
    asm.op("LDA", "imm", 0x00); asm.op("STA", "abs", 0x2003)
    asm.op("LDA", "imm", 0x02); asm.op("STA", "abs", 0x4014)
    asm.op("LDA", "abs", IN_TITLE); asm.op("BEQ", "rel", "nmi_not_title")
    asm.op("JMP", "abs", "nmi_title_vbl")
    asm.label("nmi_not_title")
    asm.op("LDA", "abs", NN_OVL); asm.op("BEQ", "rel", "nmi_not_ovl")
    asm.op("JMP", "abs", "nmi_nn_ovl")
    asm.label("nmi_not_ovl")
    asm.op("LDA", "abs", PPU_Q_CNT); asm.op("BEQ", "rel", "vbl_chk_hud")
    asm.op("JSR", "abs", "APPLY_PPU_PATCH")
    asm.label("vbl_chk_hud")
    asm.op("LDA", "abs", HUD_DIRTY); asm.op("BEQ", "rel", "vbl_chk_go")
    asm.op("JSR", "abs", "PATCH_HUD_LIVE")
    asm.label("vbl_chk_go")
    # Animated 9-frame VBlank reveal of centered 16x8 riveted 1985 GAME OVER card (0 blackout, 0 mid-frame writes!)
    asm.op("LDA", "abs", GAME_OVER); asm.op("BEQ", "rel", "vbl_chk_flash")
    asm.op("CMP", "imm", 10); asm.op("BCS", "rel", "vbl_chk_flash")
    asm.op("JSR", "abs", "DRAW_GO_VBL_STEP")
    asm.label("vbl_chk_flash")
    asm.op("LDA", "abs", FLASH_TMR); asm.op("BEQ", "rel", "vbl_done")
    asm.op("BIT", "abs", 0x2002)
    asm.op("LDA", "imm", 0x3F); asm.op("STA", "abs", 0x2006)
    asm.op("LDA", "imm", 0x00); asm.op("STA", "abs", 0x2006)
    asm.op("LDA", "abs", FLASH_TMR); asm.op("AND", "imm", 1); asm.op("BNE", "rel", "vbl_fl_rest")
    asm.op("LDA", "imm", 0x30); asm.op("JMP", "abs", "vbl_fl_wr")
    asm.label("vbl_fl_rest")
    asm.op("LDX", "abs", FX_TYPE); asm.op("LDA", "abx", "PAL_FX_SKY")
    asm.label("vbl_fl_wr"); asm.op("STA", "abs", 0x2007)
    asm.op("LDA", "abs", GAME_OVER); asm.op("ORA", "zp", FLIP_REQ); asm.op("BEQ", "rel", "vbl_done")
    asm.op("DEC", "abs", FLASH_TMR)  # Always finish sky restoration cleanly even during GAME OVER / pending flip!
    asm.label("vbl_done")
    asm.op("BIT", "abs", 0x2002)
    asm.op("LDA", "imm", 0x00); asm.op("STA", "abs", 0x2006); asm.op("STA", "abs", 0x2006)
    asm.op("STA", "abs", 0x2005)
    asm.op("LDX", "abs", SHAKE_TMR); asm.op("LDA", "abx", "SHAKE_Y_LUT"); asm.op("STA", "abs", 0x2005)
    asm.op("LDA", "imm", 0x88); asm.op("STA", "abs", 0x2000)

    # 2) Tick 4-Channel 2A03 Audio & Read Controller 1
    asm.op("JSR", "abs", "TICK_2A03_AUDIO")
    asm.op("JSR", "abs", "READ_JOYPAD")

    # 3) True Animated 1985 GAME OVER Screen (9-frame riveted card + 6-note 2A03 melody + blinking PRESS START cursor!)
    asm.op("LDA", "abs", GAME_OVER); asm.op("BNE", "rel", "nmi_is_go")
    asm.op("JMP", "abs", "nmi_live_play")
    asm.label("nmi_is_go")
    # Play 6-note descending 1985 Game Over cadence on Pulse 2 + Triangle at TMR = 112, 96, 80, 64, 48, 32 (silence at 16!)
    asm.op("LDA", "abs", GAME_OVER_TMR); asm.op("BEQ", "rel", "go_oam")
    asm.op("DEC", "abs", GAME_OVER_TMR)
    asm.op("LDA", "abs", GAME_OVER_TMR)
    asm.op("AND", "imm", 15); asm.op("BNE", "rel", "go_oam")
    asm.op("LDA", "abs", GAME_OVER_TMR)
    asm.op("LSR", "acc"); asm.op("LSR", "acc"); asm.op("LSR", "acc"); asm.op("LSR", "acc")
    asm.op("CMP", "imm", 1); asm.op("BNE", "rel", "go_mel_n")
    asm.op("LDA", "imm", 0x30); asm.op("STA", "abs", 0x4004)
    asm.op("LDA", "imm", 0x0B); asm.op("STA", "abs", 0x4015)
    asm.op("JMP", "abs", "go_oam")
    asm.label("go_mel_n")
    asm.op("CMP", "imm", 2); asm.op("BCC", "rel", "go_oam")
    asm.op("CMP", "imm", 8); asm.op("BCS", "rel", "go_oam")
    asm.op("SEC"); asm.op("SBC", "imm", 2); asm.op("TAX")
    asm.op("LDA", "abx", "GO_MEL_6"); asm.op("TAY")
    asm.op("LDA", "imm", 0x86); asm.op("STA", "abs", 0x4004)
    asm.op("LDA", "imm", 0x08); asm.op("STA", "abs", 0x4005)
    asm.op("LDA", "aby", "NOTE_LO"); asm.op("STA", "abs", 0x4006)
    asm.op("LDA", "aby", "NOTE_HI"); asm.op("ORA", "imm", 0x20); asm.op("STA", "abs", 0x4007)
    asm.op("LDA", "imm", 0x0F); asm.op("STA", "abs", 0x4015)
    asm.op("LDA", "imm", 0xC8); asm.op("STA", "abs", 0x4008)
    asm.op("LDA", "aby", "NOTE_LO"); asm.op("STA", "abs", 0x400A)
    asm.op("LDA", "aby", "NOTE_HI"); asm.op("ORA", "imm", 0x20); asm.op("STA", "abs", 0x400B)
    asm.label("go_oam")
    # Animate blinking golden cursor next to "PRESS START!" once card is revealed (ZERO frozen sprites!)
    asm.op("LDX", "imm", 0x04); asm.op("LDY", "imm", 25); asm.op("JSR", "abs", "HIDE_OAM_N")
    asm.op("LDA", "abs", GAME_OVER); asm.op("CMP", "imm", 10); asm.op("BCC", "rel", "go_cur_off")
    asm.op("LDA", "zp", PL_FRAME); asm.op("AND", "imm", 16); asm.op("BNE", "rel", "go_cur_off")
    asm.op("LDA", "imm", 111); asm.op("STA", "abs", 0x0200)
    asm.op("LDA", "imm", 44);  asm.op("STA", "abs", 0x0201)
    asm.op("LDA", "imm", 3);   asm.op("STA", "abs", 0x0202)
    asm.op("LDA", "imm", 66);  asm.op("STA", "abs", 0x0203); asm.op("JMP", "abs", "go_chk_in")
    asm.label("go_cur_off")
    asm.op("LDA", "imm", 0xFF); asm.op("STA", "abs", 0x0200)
    asm.label("go_chk_in")
    asm.op("LDA", "zp", GAME_MODE); asm.op("BEQ", "rel", "go_1p")
    # AI Auto-Demo: auto-reset cleanly once 2.0s Game Over presentation finishes!
    asm.op("LDA", "abs", GAME_OVER_TMR); asm.op("BEQ", "rel", "go_restart")
    asm.op("RTS")
    asm.label("go_1p")
    # 1P PLAY: brief 25-frame debounce, then START ($08) or A ($01) cleanly restarts a fresh run!
    asm.op("LDA", "abs", GAME_OVER_TMR); asm.op("CMP", "imm", 95); asm.op("BCS", "rel", "go_wait")
    asm.op("LDA", "zp", EDGE_PRESS); asm.op("AND", "imm", 0x09); asm.op("BNE", "rel", "go_restart")
    asm.label("go_wait"); asm.op("RTS")
    asm.label("go_restart")
    asm.op("JSR", "abs", "SFX_BLIP")
    asm.op("LDA", "imm", 3); asm.op("STA", "zp", PL_LIVES); asm.op("STA", "abs", BOSS_CD); asm.op("STA", "zp", DIFF_LVL)
    asm.op("LDA", "imm", 0); asm.op("STA", "abs", SC_HI); asm.op("STA", "abs", SC_LO)
    asm.op("STA", "zp", PL_COINS); asm.op("STA", "abs", STAGE_NUM); asm.op("STA", "abs", GAME_OVER)
    asm.op("STA", "abs", ITEM_TYPE); asm.op("STA", "abs", PL_POWER)
    asm.op("LDA", "imm", 1); asm.op("STA", "zp", FLIP_REQ)
    asm.op("RTS")

    # --- Title Screen Branch (runs at 60 FPS while Stage #1 pre-forges in background!) ---
    asm.label("nmi_title_vbl")
    asm.op("BIT", "abs", 0x2002)
    asm.op("LDA", "imm", 0x00); asm.op("STA", "abs", 0x2005); asm.op("STA", "abs", 0x2005)
    asm.op("LDA", "imm", 0x88); asm.op("STA", "abs", 0x2000)
    asm.op("JSR", "abs", "TICK_2A03_AUDIO")
    asm.op("JSR", "abs", "READ_JOYPAD")
    # SELECT ($04) or UP ($10) or DOWN ($20) toggles 1P PLAY (0) <-> AI AUTO-DEMO (1)!
    asm.op("LDA", "zp", EDGE_PRESS); asm.op("AND", "imm", 0x34); asm.op("BEQ", "rel", "t_no_tog")
    asm.op("LDA", "abs", TITLE_CUR); asm.op("EOR", "imm", 1); asm.op("STA", "abs", TITLE_CUR)
    asm.op("JSR", "abs", "SFX_BLIP")
    asm.label("t_no_tog")
    # START ($08) or A ($01) triggers instant flip into pre-forged Stage #1
    asm.op("LDA", "zp", EDGE_PRESS); asm.op("AND", "imm", 0x09); asm.op("BEQ", "rel", "t_anim")
    asm.op("LDA", "abs", TITLE_CUR); asm.op("STA", "zp", GAME_MODE)
    asm.op("LDA", "imm", 0); asm.op("STA", "abs", IN_TITLE)
    # Mix exact 1/60 s Title-Screen START timing into 16-bit Galois LFSR (bit 0=1 guarantees nonzero!)
    asm.op("LDA", "zp", PL_FRAME); asm.op("EOR", "zp", LFSR_L); asm.op("ORA", "imm", 1); asm.op("STA", "zp", LFSR_L)
    asm.op("LDA", "imm", 1); asm.op("STA", "zp", FLIP_REQ)
    asm.op("RTS")
    asm.label("t_anim")
    asm.op("INC", "zp", PL_ANIM)
    asm.op("LDA", "zp", PL_FRAME); asm.op("AND", "imm", 3); asm.op("BNE", "rel", "t_flp")
    asm.op("LDA", "abs", EN0_X); asm.op("CLC"); asm.op("ADC", "abs", EN0_VX); asm.op("STA", "abs", EN0_X)
    asm.op("CMP", "imm", 132); asm.op("BCS", "rel", "t_sh_r")
    asm.op("LDA", "imm", 1); asm.op("STA", "abs", EN0_VX); asm.op("JMP", "abs", "t_flp")
    asm.label("t_sh_r")
    asm.op("CMP", "imm", 174); asm.op("BCC", "rel", "t_flp")
    asm.op("LDA", "imm", 0xFF); asm.op("STA", "abs", EN0_VX)
    asm.label("t_flp")
    asm.op("INC", "abs", EN1_PH)
    asm.op("LDA", "abs", EN1_PH); asm.op("LSR", "acc"); asm.op("LSR", "acc"); asm.op("AND", "imm", 15); asm.op("TAX")
    asm.op("LDA", "abs", EN1_BASEY); asm.op("CLC"); asm.op("ADC", "abx", "SINE16_LUT"); asm.op("STA", "abs", EN1_Y)
    asm.op("JSR", "abs", "BUILD_ALL_OAM")
    asm.op("LDA", "zp", PL_FRAME); asm.op("AND", "imm", 0x18); asm.op("CMP", "imm", 0x18); asm.op("BEQ", "rel", "t_cur_hide")
    asm.op("LDA", "imm", 127)
    asm.op("LDX", "abs", TITLE_CUR); asm.op("BEQ", "rel", "t_cur_y")
    asm.op("LDA", "imm", 143)
    asm.label("t_cur_y")
    asm.op("STA", "abs", 0x0238)
    asm.op("LDA", "imm", 44); asm.op("STA", "abs", 0x0239)
    asm.op("LDA", "imm", 3);  asm.op("STA", "abs", 0x023A)
    asm.op("LDA", "imm", 68); asm.op("STA", "abs", 0x023B)
    asm.op("RTS")
    asm.label("t_cur_hide")
    asm.op("LDA", "imm", 0xFF); asm.op("STA", "abs", 0x0238)
    asm.op("RTS")

    # --- Live Toggleable Pause / 6502 Neural Network Schematic Screen (Nametable 1 $2400, Jet-Black $0F CRT!) ---
    asm.label("nmi_nn_ovl")
    # Force pure jet-black CRT backdrop ($3F00 = $0F) inside VBlank for 21:1 razor blueprint contrast!
    asm.op("BIT", "abs", 0x2002)
    asm.op("LDA", "imm", 0x3F); asm.op("STA", "abs", 0x2006)
    asm.op("LDA", "imm", 0x00); asm.op("STA", "abs", 0x2006)
    asm.op("LDA", "imm", 0x0F); asm.op("STA", "abs", 0x2007)
    asm.op("LDA", "imm", 0);    asm.op("STA", "abs", FLASH_TMR)
    asm.op("JSR", "abs", "PATCH_NN_OVL_LIVE")
    asm.op("BIT", "abs", 0x2002)
    asm.op("LDA", "imm", 0x00); asm.op("STA", "abs", 0x2006); asm.op("STA", "abs", 0x2006)
    asm.op("STA", "abs", 0x2005); asm.op("STA", "abs", 0x2005)
    asm.op("LDA", "imm", 0x89); asm.op("STA", "abs", 0x2000)  # Select Hardware Nametable 1 ($2400) — 0 blackout!
    asm.op("JSR", "abs", "TICK_2A03_AUDIO")
    asm.op("JSR", "abs", "READ_JOYPAD")
    # START ($08) resumes live gameplay on Nametable 0 & restores authentic biome sky ($3F00) on very next VBlank!
    asm.op("LDA", "zp", EDGE_PRESS); asm.op("AND", "imm", 0x08); asm.op("BEQ", "rel", "ovl_chk_sel")
    asm.op("LDA", "imm", 0); asm.op("STA", "abs", NN_OVL)
    asm.op("LDA", "imm", 1); asm.op("STA", "abs", FLASH_TMR)  # Odd=1 restores PAL_FX_SKY[FX_TYPE] immediately!
    asm.op("JSR", "abs", "BUILD_ALL_OAM")
    asm.op("JSR", "abs", "SFX_BLIP"); asm.op("RTS")
    asm.label("ovl_chk_sel")
    # SELECT ($04) toggles 1P <-> AI even while paused on the Neural Net Overview!
    asm.op("LDA", "zp", EDGE_PRESS); asm.op("AND", "imm", 0x04); asm.op("BEQ", "rel", "ovl_chk_ab")
    asm.op("LDA", "zp", GAME_MODE); asm.op("EOR", "imm", 1); asm.op("STA", "zp", GAME_MODE)
    asm.op("LDA", "imm", 1); asm.op("STA", "abs", HUD_DIRTY)
    asm.op("JSR", "abs", "SFX_BLIP")
    asm.label("ovl_chk_ab")
    # A ($01) forges next AI stage live while staying on Overlay; B ($02) forges next stage & jumps straight into it!
    asm.op("LDA", "zp", EDGE_PRESS); asm.op("AND", "imm", 0x03); asm.op("BEQ", "rel", "ovl_oam")
    asm.op("AND", "imm", 0x02); asm.op("BEQ", "rel", "ovl_keep")
    asm.op("LDA", "imm", 0); asm.op("STA", "abs", NN_OVL)
    asm.label("ovl_keep")
    asm.op("LDA", "imm", 1); asm.op("STA", "zp", FLIP_REQ)
    asm.label("ovl_oam")
    asm.op("JSR", "abs", "BUILD_NN_OVL_OAM")
    asm.op("RTS")

    # --- Live 60-FPS Gameplay Branch (runs concurrently while Stage N+1 forges in background!) ---
    asm.label("nmi_live_play")
    asm.op("LDA", "zp", FLIP_REQ); asm.op("BEQ", "rel", "play_go")
    asm.op("LDA", "abs", SHAKE_TMR); asm.op("BEQ", "rel", "flip_p_ret")
    asm.op("DEC", "abs", SHAKE_TMR)
    asm.label("flip_p_ret"); asm.op("RTS")  # Flip requested — decay shake & wait cleanly for main thread!
    asm.label("play_go")
    asm.op("LDA", "abs", DEMO_TMR); asm.op("CMP", "imm", 6); asm.op("BCS", "rel", "demo_tmr_ok")
    asm.op("INC", "abs", DEMO_TMR)
    asm.label("demo_tmr_ok")

    # START ($08) pauses gameplay & toggles Live 6502 Neural Network Overview Overlay (Nametable 1 $2400)!
    # DOWN ($20) is intentionally untouched during gameplay (zero accidental triggers on pipes!)
    asm.op("LDA", "zp", EDGE_PRESS); asm.op("AND", "imm", 0x08); asm.op("BEQ", "rel", "chk_sel_btn")
    asm.op("LDA", "imm", 1); asm.op("STA", "abs", NN_OVL)
    asm.op("JSR", "abs", "BUILD_NN_OVL_OAM")
    asm.op("JSR", "abs", "SFX_BLIP"); asm.op("RTS")

    asm.label("chk_sel_btn")
    # SELECT toggles 1P PLAY <-> AI AUTO-DEMO
    asm.op("LDA", "zp", EDGE_PRESS); asm.op("AND", "imm", 0x04); asm.op("BEQ", "rel", "chk_mode_in")
    asm.op("LDA", "zp", GAME_MODE); asm.op("EOR", "imm", 1); asm.op("STA", "zp", GAME_MODE)
    asm.op("LDA", "imm", 1); asm.op("STA", "abs", HUD_DIRTY)
    asm.op("JSR", "abs", "SFX_BLIP")

    asm.label("chk_mode_in")
    asm.op("LDA", "zp", GAME_MODE); asm.op("BEQ", "rel", "use_human_in")
    # Rising-edge check (EDGE_PRESS, NOT level PL_PAD!) so launching AI AUTO-DEMO with A on Title Screen never reverts on Frame 1!
    asm.op("LDA", "zp", EDGE_PRESS); asm.op("AND", "imm", 0xD3); asm.op("BEQ", "rel", "run_6502_ai")
    asm.op("LDA", "imm", 0); asm.op("STA", "zp", GAME_MODE)
    asm.op("LDA", "imm", 1); asm.op("STA", "abs", HUD_DIRTY)
    asm.op("JMP", "abs", "use_human_in")
    asm.label("run_6502_ai")
    asm.op("JSR", "abs", "AI_DEMO_THINK")
    asm.op("LDA", "zp", AI_PAD); asm.op("STA", "zp", PL_PAD)
    asm.label("use_human_in")

    # Invulnerability countdown
    asm.op("LDA", "zp", PL_INV); asm.op("BEQ", "rel", "mv_horiz")
    asm.op("DEC", "zp", PL_INV)

    # 4) Horizontal Movement with Zero-Penetration Swept Wall Collision + B-Button Sprint (3 px/f vs 2 px/f)!
    asm.label("mv_horiz")
    asm.op("LDA", "zp", PL_PAD); asm.op("AND", "imm", 0x80); asm.op("BEQ", "rel", "chk_left")
    asm.op("LDA", "imm", 0); asm.op("STA", "zp", PL_DIR)
    asm.op("INC", "zp", PL_ANIM)
    asm.op("LDA", "zp", PL_PAD); asm.op("AND", "imm", 0x02); asm.op("BEQ", "rel", "mv_r_sp")
    asm.op("LDA", "imm", 3); asm.op("JMP", "abs", "mv_r_prb")
    asm.label("mv_r_sp"); asm.op("LDA", "imm", 2)
    asm.label("mv_r_prb"); asm.op("STA", "zp", G_TMP3)
    asm.op("CLC"); asm.op("ADC", "zp", PL_X); asm.op("CLC"); asm.op("ADC", "imm", 13); asm.op("STA", "zp", G_OC)
    asm.op("TAX")
    asm.op("LDA", "zp", PL_Y); asm.op("CLC"); asm.op("ADC", "imm", 4); asm.op("TAY")
    asm.op("JSR", "abs", "IS_SOLID_XY"); asm.op("BNE", "rel", "mv_r_hit")
    asm.op("LDX", "zp", G_OC)
    asm.op("LDA", "zp", PL_Y); asm.op("CLC"); asm.op("ADC", "imm", 14); asm.op("TAY")
    asm.op("JSR", "abs", "IS_SOLID_XY"); asm.op("BNE", "rel", "mv_r_hit")
    asm.op("LDA", "zp", PL_X); asm.op("CLC"); asm.op("ADC", "zp", G_TMP3); asm.op("STA", "zp", PL_X)
    asm.op("CMP", "imm", 238); asm.op("BCC", "rel", "chk_jump")
    # Reached right edge -> instant flip into pre-forged Stage N+1
    asm.op("LDA", "imm", 1); asm.op("STA", "zp", FLIP_REQ); asm.op("RTS")
    asm.label("mv_r_hit")
    asm.op("LDA", "zp", G_TMP1); asm.op("BEQ", "rel", "chk_jump")
    asm.op("ASL", "acc"); asm.op("ASL", "acc"); asm.op("ASL", "acc"); asm.op("ASL", "acc")
    asm.op("SEC"); asm.op("SBC", "imm", 14); asm.op("STA", "zp", PL_X)
    asm.op("JMP", "abs", "chk_jump")

    asm.label("chk_left")
    asm.op("LDA", "zp", PL_PAD); asm.op("AND", "imm", 0x40); asm.op("BEQ", "rel", "mv_idle")
    asm.op("LDA", "imm", 1); asm.op("STA", "zp", PL_DIR)
    asm.op("INC", "zp", PL_ANIM)
    asm.op("LDA", "zp", PL_X); asm.op("CMP", "imm", 6); asm.op("BCC", "rel", "chk_jump")
    asm.op("LDA", "zp", PL_PAD); asm.op("AND", "imm", 0x02); asm.op("BEQ", "rel", "mv_l_sp")
    asm.op("LDA", "imm", 3); asm.op("JMP", "abs", "mv_l_prb")
    asm.label("mv_l_sp"); asm.op("LDA", "imm", 2)
    asm.label("mv_l_prb"); asm.op("STA", "zp", G_TMP3)
    asm.op("LDA", "zp", PL_X); asm.op("CLC"); asm.op("ADC", "imm", 2); asm.op("SEC"); asm.op("SBC", "zp", G_TMP3); asm.op("STA", "zp", G_OC)
    asm.op("TAX")
    asm.op("LDA", "zp", PL_Y); asm.op("CLC"); asm.op("ADC", "imm", 4); asm.op("TAY")
    asm.op("JSR", "abs", "IS_SOLID_XY"); asm.op("BNE", "rel", "mv_l_hit")
    asm.op("LDX", "zp", G_OC)
    asm.op("LDA", "zp", PL_Y); asm.op("CLC"); asm.op("ADC", "imm", 14); asm.op("TAY")
    asm.op("JSR", "abs", "IS_SOLID_XY"); asm.op("BNE", "rel", "mv_l_hit")
    asm.op("LDA", "zp", PL_X); asm.op("SEC"); asm.op("SBC", "zp", G_TMP3); asm.op("STA", "zp", PL_X)
    asm.op("JMP", "abs", "chk_jump")
    asm.label("mv_l_hit")
    asm.op("LDA", "zp", G_TMP1); asm.op("CLC"); asm.op("ADC", "imm", 1)
    asm.op("ASL", "acc"); asm.op("ASL", "acc"); asm.op("ASL", "acc"); asm.op("ASL", "acc")
    asm.op("SEC"); asm.op("SBC", "imm", 2); asm.op("STA", "zp", PL_X)
    asm.op("JMP", "abs", "chk_jump")

    asm.label("mv_idle")
    asm.op("LDA", "imm", 0); asm.op("STA", "zp", PL_ANIM)

    # 5) Authentic NES Jump: A ($01) or Up ($10) while grounded -> vy = -6, reset PL_GRAV_CNT = 0 (exact 84 px arc!)
    asm.label("chk_jump")
    asm.op("LDA", "zp", PL_GRND); asm.op("BEQ", "rel", "do_grav")
    asm.op("LDA", "zp", PL_PAD); asm.op("AND", "imm", 0x11); asm.op("BEQ", "rel", "do_grav")
    asm.op("LDA", "imm", (-6) & 0xFF); asm.op("STA", "zp", PL_VY)
    asm.op("LDA", "imm", 0); asm.op("STA", "zp", PL_GRND); asm.op("STA", "zp", PL_GRAV_CNT)
    asm.op("LDX", "imm", 20); asm.op("JSR", "abs", "PLAY_P1_SFX")

    # 6) Gravity + Top-of-Screen Clamp + Ceiling/?-Block Bonk + Dual-Foot Floor Landing + Coin Pickup!
    asm.label("do_grav")
    asm.op("LDA", "zp", PL_Y); asm.op("CLC"); asm.op("ADC", "zp", PL_VY); asm.op("STA", "zp", PL_Y)
    asm.op("LDA", "zp", PL_VY); asm.op("BPL", "rel", "dg_acc")
    asm.op("LDA", "zp", PL_Y); asm.op("CMP", "imm", 16); asm.op("BCC", "rel", "dg_top_clamp")
    asm.op("CMP", "imm", 240); asm.op("BCC", "rel", "dg_acc")
    asm.label("dg_top_clamp")
    asm.op("LDA", "imm", 16); asm.op("STA", "zp", PL_Y)
    asm.op("LDA", "imm", 0);  asm.op("STA", "zp", PL_VY)
    asm.label("dg_acc")
    asm.op("INC", "zp", PL_GRAV_CNT)
    asm.op("LDA", "zp", PL_GRAV_CNT); asm.op("AND", "imm", 3); asm.op("BNE", "rel", "chk_vert")
    asm.op("LDA", "zp", PL_VY); asm.op("CMP", "imm", 4); asm.op("BEQ", "rel", "chk_vert")
    asm.op("INC", "zp", PL_VY)

    asm.label("chk_vert")
    asm.op("LDA", "zp", PL_Y); asm.op("CMP", "imm", 224); asm.op("BCC", "rel", "not_pit_fall")
    # Fell into pit -> safe respawn on left solid ground + fair single-life decrement (no double-hit while recently hurt!)
    asm.op("LDA", "imm", 16); asm.op("STA", "zp", PL_X)
    asm.op("LDA", "imm", 191); asm.op("STA", "zp", PL_Y)
    asm.op("LDA", "imm", 0); asm.op("STA", "zp", PL_VY); asm.op("STA", "abs", AI_BACK_TMR); asm.op("STA", "zp", AI_STUCK)
    asm.op("LDA", "imm", 1); asm.op("STA", "zp", PL_GRND)
    asm.op("LDA", "zp", PL_INV); asm.op("CMP", "imm", 15); asm.op("BCS", "rel", "pit_l_ok")
    asm.op("LDA", "imm", 50); asm.op("STA", "zp", PL_INV)
    asm.op("JSR", "abs", "LOSE_ONE_LIFE")
    asm.label("pit_l_ok")
    asm.op("JMP", "abs", "after_phys")

    asm.label("not_pit_fall")
    asm.op("LDA", "zp", PL_VY); asm.op("BMI", "rel", "chk_ceil_go"); asm.op("JMP", "abs", "chk_feet")
    asm.label("chk_ceil_go")
    asm.op("LDA", "zp", PL_X); asm.op("CLC"); asm.op("ADC", "imm", 8); asm.op("TAX")
    asm.op("LDA", "zp", PL_Y); asm.op("CLC"); asm.op("ADC", "imm", 1); asm.op("TAY")
    asm.op("JSR", "abs", "GET_TILE_XY")
    asm.op("BEQ", "rel", "ceil_none"); asm.op("CMP", "imm", 9); asm.op("BNE", "rel", "ceil_hit")
    asm.label("ceil_none"); asm.op("JMP", "abs", "chk_coin_pk")
    asm.label("ceil_hit")
    asm.op("CMP", "imm", 2); asm.op("BNE", "rel", "ceil_chk_q")
    # Overcharged Shield (PL_POWER=1) lets Giovanni smash Brick 'S' tiles from below!
    asm.op("LDA", "abs", PL_POWER); asm.op("BEQ", "rel", "ceil_snap_j")
    asm.op("LDX", "zp", G_TMP2); asm.op("LDA", "imm", 0); asm.op("STA", "abx", LIVE_MAP)
    asm.op("LDA", "zp", G_TMP0); asm.op("STA", "abs", PPU_Q_ROW)
    asm.op("LDA", "zp", G_TMP1); asm.op("STA", "abs", PPU_Q_COL)
    asm.op("LDA", "imm", 0);     asm.op("STA", "abs", PPU_Q_TILE)
    asm.op("LDA", "imm", 1);     asm.op("STA", "abs", PPU_Q_CNT)
    asm.op("JSR", "abs", "ADD_SCORE_ONLY")
    asm.op("JSR", "abs", "SFX_STOMP")
    asm.label("ceil_snap_j"); asm.op("JMP", "abs", "ceil_snap")
    asm.label("ceil_chk_q")
    asm.op("CMP", "imm", 3); asm.op("BEQ", "rel", "ceil_is_q"); asm.op("JMP", "abs", "ceil_snap")
    asm.label("ceil_is_q")
    asm.op("LDX", "zp", G_TMP2); asm.op("LDA", "imm", 4); asm.op("STA", "abx", LIVE_MAP)
    asm.op("LDA", "zp", G_TMP0); asm.op("STA", "abs", PPU_Q_ROW)
    asm.op("LDA", "zp", G_TMP1); asm.op("STA", "abs", PPU_Q_COL)
    asm.op("LDA", "imm", 40);    asm.op("STA", "abs", PPU_Q_TILE)
    asm.op("LDA", "imm", 1);     asm.op("STA", "abs", PPU_Q_CNT)
    # ?-Block Reward: Coin (default), Power Core Shield (Mushroom-style), or rare 1-UP Core (0 sprite overflow in Boss stages!)
    asm.op("LDA", "abs", BOSS_HP); asm.op("ORA", "abs", ITEM_TYPE); asm.op("BNE", "rel", "q_coin")
    asm.op("LDA", "zp", G_TMP1); asm.op("EOR", "abs", STAGE_NUM); asm.op("EOR", "zp", PL_COINS); asm.op("AND", "imm", 7)
    asm.op("BNE", "rel", "q_chk_pwr")
    asm.op("LDA", "imm", 2); asm.op("JMP", "abs", "q_sp_item")  # Rare 1-UP Core!
    asm.label("q_chk_pwr")
    asm.op("CMP", "imm", 3); asm.op("BCS", "rel", "q_coin")
    asm.op("LDA", "abs", PL_POWER); asm.op("BNE", "rel", "q_coin")
    asm.op("LDA", "imm", 1)  # Power Core (Mushroom-style shield!)
    asm.label("q_sp_item")
    asm.op("STA", "abs", ITEM_TYPE)
    asm.op("LDA", "zp", G_TMP1); asm.op("ASL", "acc"); asm.op("ASL", "acc"); asm.op("ASL", "acc"); asm.op("ASL", "acc")
    asm.op("CLC"); asm.op("ADC", "imm", 4); asm.op("STA", "abs", ITEM_X)
    asm.op("LDA", "zp", G_TMP0); asm.op("ASL", "acc"); asm.op("ASL", "acc"); asm.op("ASL", "acc"); asm.op("ASL", "acc")
    asm.op("CLC"); asm.op("ADC", "imm", 4); asm.op("STA", "abs", ITEM_Y)
    asm.op("LDA", "imm", 1); asm.op("STA", "abs", ITEM_VX)
    asm.op("JSR", "abs", "ADD_SCORE_ONLY")
    asm.op("JSR", "abs", "SFX_COIN")
    asm.op("JMP", "abs", "ceil_snap")
    asm.label("q_coin")
    asm.op("LDA", "zp", G_TMP1); asm.op("ASL", "acc"); asm.op("ASL", "acc"); asm.op("ASL", "acc"); asm.op("ASL", "acc")
    asm.op("CLC"); asm.op("ADC", "imm", 4); asm.op("STA", "abs", POP_X)
    asm.op("LDA", "zp", G_TMP0); asm.op("ASL", "acc"); asm.op("ASL", "acc"); asm.op("ASL", "acc"); asm.op("ASL", "acc")
    asm.op("STA", "abs", POP_Y)
    asm.op("LDA", "imm", 18); asm.op("STA", "abs", POP_TMR)
    asm.op("LDA", "imm", 2);  asm.op("JSR", "abs", "ADD_SCORE_COINS")
    asm.op("JSR", "abs", "SFX_COIN")
    asm.label("ceil_snap")
    asm.op("LDA", "zp", G_TMP0); asm.op("CLC"); asm.op("ADC", "imm", 2)
    asm.op("ASL", "acc"); asm.op("ASL", "acc"); asm.op("ASL", "acc"); asm.op("ASL", "acc")
    asm.op("SEC"); asm.op("SBC", "imm", 1); asm.op("STA", "zp", PL_Y)
    asm.op("LDA", "imm", 1); asm.op("STA", "zp", PL_VY)
    asm.op("JMP", "abs", "chk_coin_pk")

    asm.label("chk_feet")
    asm.op("LDA", "zp", PL_X); asm.op("CLC"); asm.op("ADC", "imm", 3); asm.op("TAX")
    asm.op("LDA", "zp", PL_Y); asm.op("CLC"); asm.op("ADC", "imm", 17); asm.op("TAY")
    asm.op("JSR", "abs", "IS_SOLID_XY"); asm.op("BNE", "rel", "do_land")
    asm.op("LDA", "zp", PL_X); asm.op("CLC"); asm.op("ADC", "imm", 12); asm.op("TAX")
    asm.op("LDA", "zp", PL_Y); asm.op("CLC"); asm.op("ADC", "imm", 17); asm.op("TAY")
    asm.op("JSR", "abs", "IS_SOLID_XY"); asm.op("BNE", "rel", "do_land")
    asm.op("LDA", "imm", 0); asm.op("STA", "zp", PL_GRND)
    asm.op("JMP", "abs", "chk_coin_pk")
    asm.label("do_land")
    asm.op("LDA", "zp", G_TMP0); asm.op("ASL", "acc"); asm.op("ASL", "acc"); asm.op("ASL", "acc"); asm.op("ASL", "acc")
    asm.op("SEC"); asm.op("SBC", "imm", 1); asm.op("STA", "zp", PL_Y)
    asm.op("LDA", "imm", 0); asm.op("STA", "zp", PL_VY)
    asm.op("LDA", "imm", 1); asm.op("STA", "zp", PL_GRND)

    asm.label("chk_coin_pk")
    asm.op("LDA", "abs", PPU_Q_CNT); asm.op("BNE", "rel", "after_phys")
    asm.op("LDA", "zp", PL_X); asm.op("CLC"); asm.op("ADC", "imm", 8); asm.op("TAX")
    asm.op("LDA", "zp", PL_Y); asm.op("CLC"); asm.op("ADC", "imm", 8); asm.op("TAY")
    asm.op("JSR", "abs", "GET_TILE_XY")
    asm.op("CMP", "imm", 9); asm.op("BNE", "rel", "after_phys")
    asm.op("LDX", "zp", G_TMP2); asm.op("LDA", "imm", 0); asm.op("STA", "abx", LIVE_MAP)
    asm.op("LDA", "zp", G_TMP0); asm.op("STA", "abs", PPU_Q_ROW)
    asm.op("LDA", "zp", G_TMP1); asm.op("STA", "abs", PPU_Q_COL)
    asm.op("LDA", "imm", 0);     asm.op("STA", "abs", PPU_Q_TILE)
    asm.op("LDA", "imm", 1);     asm.op("STA", "abs", PPU_Q_CNT)
    asm.op("LDA", "zp", PL_X); asm.op("CLC"); asm.op("ADC", "imm", 4); asm.op("STA", "abs", POP_X)
    asm.op("LDA", "zp", PL_Y); asm.op("STA", "abs", POP_Y)
    asm.op("LDA", "imm", 14);  asm.op("STA", "abs", POP_TMR)
    asm.op("LDA", "imm", 1);   asm.op("JSR", "abs", "ADD_SCORE_COINS")
    asm.op("JSR", "abs", "SFX_COIN")

    asm.label("after_phys")
    asm.op("JSR", "abs", "UPDATE_ITEM")
    asm.op("JSR", "abs", "UPDATE_ENEMIES")
    asm.op("JSR", "abs", "UPDATE_BOSS_FX")
    asm.op("JSR", "abs", "BUILD_ALL_OAM")
    asm.op("RTS")

    # UPDATE_ITEM: Compact sliding Power Core / 1-UP Core physics + pickup (~95 B PRG, 0 extra RAM!)
    asm.label("UPDATE_ITEM")
    asm.op("LDA", "abs", ITEM_TYPE); asm.op("BNE", "rel", "ui_act"); asm.op("RTS")
    asm.label("ui_act")
    asm.op("LDA", "zp", PL_FRAME); asm.op("AND", "imm", 1); asm.op("BNE", "rel", "ui_grav")
    asm.op("LDA", "abs", ITEM_X); asm.op("CLC"); asm.op("ADC", "abs", ITEM_VX); asm.op("STA", "zp", G_TMP3)
    asm.op("CMP", "imm", 8); asm.op("BCC", "rel", "ui_flip")
    asm.op("CMP", "imm", 244); asm.op("BCS", "rel", "ui_flip")
    asm.op("CLC"); asm.op("ADC", "imm", 4); asm.op("TAX")
    asm.op("LDA", "abs", ITEM_Y); asm.op("CLC"); asm.op("ADC", "imm", 4); asm.op("TAY")
    asm.op("JSR", "abs", "IS_SOLID_XY"); asm.op("BNE", "rel", "ui_flip")
    asm.op("LDA", "zp", G_TMP3); asm.op("STA", "abs", ITEM_X); asm.op("JMP", "abs", "ui_grav")
    asm.label("ui_flip")
    asm.op("LDA", "abs", ITEM_VX); asm.op("EOR", "imm", 0xFF); asm.op("CLC"); asm.op("ADC", "imm", 1); asm.op("STA", "abs", ITEM_VX)
    asm.label("ui_grav")
    asm.op("LDA", "abs", ITEM_Y); asm.op("CMP", "imm", 224); asm.op("BCC", "rel", "ui_gchk")
    asm.op("LDA", "imm", 0); asm.op("STA", "abs", ITEM_TYPE); asm.op("RTS")
    asm.label("ui_gchk")
    asm.op("CLC"); asm.op("ADC", "imm", 9); asm.op("TAY")
    asm.op("LDA", "abs", ITEM_X); asm.op("CLC"); asm.op("ADC", "imm", 4); asm.op("TAX")
    asm.op("JSR", "abs", "IS_SOLID_XY"); asm.op("BNE", "rel", "ui_pk")
    asm.op("INC", "abs", ITEM_Y); asm.op("INC", "abs", ITEM_Y)
    asm.label("ui_pk")
    asm.op("LDA", "zp", PL_X); asm.op("SEC"); asm.op("SBC", "abs", ITEM_X)
    asm.op("CLC"); asm.op("ADC", "imm", 12); asm.op("CMP", "imm", 21); asm.op("BCS", "rel", "ui_ret")
    asm.op("LDA", "zp", PL_Y); asm.op("SEC"); asm.op("SBC", "abs", ITEM_Y)
    asm.op("CLC"); asm.op("ADC", "imm", 12); asm.op("CMP", "imm", 21); asm.op("BCS", "rel", "ui_ret")
    asm.op("LDA", "abs", ITEM_TYPE); asm.op("CMP", "imm", 2); asm.op("BEQ", "rel", "ui_1up")
    asm.op("LDA", "imm", 1); asm.op("STA", "abs", PL_POWER); asm.op("JMP", "abs", "ui_done")
    asm.label("ui_1up")
    asm.op("LDA", "zp", PL_LIVES); asm.op("CMP", "imm", 9); asm.op("BCS", "rel", "ui_done")
    asm.op("INC", "zp", PL_LIVES)
    asm.label("ui_done")
    asm.op("LDA", "imm", 0); asm.op("STA", "abs", ITEM_TYPE)
    asm.op("LDA", "imm", 5); asm.op("JSR", "abs", "ADD_SCORE_ONLY")
    asm.op("LDX", "imm", 24); asm.op("JMP", "abs", "PLAY_P1_SFX")
    asm.label("ui_ret"); asm.op("RTS")

    # ── 2C. Compact 6502 Gameplay Subroutines (Pad, Tile, Smart AI Demo, Enemies, OAM, Audio, HUD) ──
    asm.label("READ_JOYPAD")
    asm.op("LDA", "zp", HW_PAD); asm.op("STA", "zp", PL_PREV_PAD)
    asm.op("LDA", "imm", 1); asm.op("STA", "abs", 0x4016)
    asm.op("LDA", "imm", 0); asm.op("STA", "abs", 0x4016)
    asm.op("STA", "zp", HW_PAD)
    asm.op("LDX", "imm", 8)
    asm.label("rp_bits")
    asm.op("LDA", "abs", 0x4016); asm.op("LSR", "acc"); asm.op("ROR", "zp", HW_PAD)
    asm.op("DEX"); asm.op("BNE", "rel", "rp_bits")
    asm.op("LDA", "zp", PL_PREV_PAD); asm.op("EOR", "imm", 0xFF)
    asm.op("AND", "zp", HW_PAD); asm.op("STA", "zp", EDGE_PRESS)
    asm.op("LDA", "zp", HW_PAD); asm.op("STA", "zp", PL_PAD)
    asm.op("RTS")

    # GET_TILE_XY: X=px, Y=py -> returns A=tile_id (0..9) from LIVE_MAP ($0100..$01DF), G_TMP0=row, G_TMP1=col, G_TMP2=idx!
    asm.label("GET_TILE_XY")
    asm.op("TYA"); asm.op("CMP", "imm", 16); asm.op("BCC", "rel", "gt_sky")
    asm.op("SEC"); asm.op("SBC", "imm", 16)
    asm.op("LSR", "acc"); asm.op("LSR", "acc"); asm.op("LSR", "acc"); asm.op("LSR", "acc")
    asm.op("CMP", "imm", 14); asm.op("BCS", "rel", "gt_sky")
    asm.op("STA", "zp", G_TMP0)
    asm.op("ASL", "acc"); asm.op("ASL", "acc"); asm.op("ASL", "acc"); asm.op("ASL", "acc"); asm.op("STA", "zp", G_TMP2)
    asm.op("TXA"); asm.op("LSR", "acc"); asm.op("LSR", "acc"); asm.op("LSR", "acc"); asm.op("LSR", "acc")
    asm.op("STA", "zp", G_TMP1); asm.op("ORA", "zp", G_TMP2); asm.op("STA", "zp", G_TMP2); asm.op("TAX")
    asm.op("LDA", "abx", LIVE_MAP); asm.op("RTS")
    asm.label("gt_sky"); asm.op("LDA", "imm", 0); asm.op("RTS")

    asm.label("IS_SOLID_XY")
    asm.op("JSR", "abs", "GET_TILE_XY")
    asm.op("JMP", "abs", "IS_SOLID_A")

    asm.label("ADD_SCORE_COINS")
    asm.op("INC", "zp", PL_COINS)
    asm.op("LDX", "zp", PL_COINS); asm.op("CPX", "imm", 100); asm.op("BCC", "rel", "ADD_SCORE_ONLY")
    asm.op("LDX", "imm", 0); asm.op("STX", "zp", PL_COINS)
    asm.label("ADD_SCORE_ONLY")
    asm.op("CLC"); asm.op("ADC", "abs", SC_LO); asm.op("CMP", "imm", 100); asm.op("BCC", "rel", "asc_st")
    asm.op("SEC"); asm.op("SBC", "imm", 100)
    asm.op("LDX", "abs", SC_HI); asm.op("CPX", "imm", 99); asm.op("BCS", "rel", "asc_sat")
    asm.op("INC", "abs", SC_HI); asm.op("JMP", "abs", "asc_st")
    asm.label("asc_sat"); asm.op("LDA", "imm", 99)
    asm.label("asc_st"); asm.op("STA", "abs", SC_LO)
    # Update authentic 1985 in-ROM TOP SCORE (HI_HI:HI_LO) whenever SC > HI!
    asm.op("LDA", "abs", SC_HI); asm.op("CMP", "abs", HI_HI); asm.op("BCC", "rel", "asc_hd"); asm.op("BNE", "rel", "asc_newhi")
    asm.op("LDA", "abs", SC_LO); asm.op("CMP", "abs", HI_LO); asm.op("BCC", "rel", "asc_hd"); asm.op("BEQ", "rel", "asc_hd")
    asm.label("asc_newhi")
    asm.op("LDA", "abs", SC_HI); asm.op("STA", "abs", HI_HI)
    asm.op("LDA", "abs", SC_LO); asm.op("STA", "abs", HI_LO)
    asm.label("asc_hd")
    asm.op("LDA", "imm", 1); asm.op("STA", "abs", HUD_DIRTY)
    asm.op("RTS")

    # ── Smart Zero-Softlock 6502 AI AUTO-DEMO Brain (safe backup, active dodge, vertical close-jump, controlled arcs!) ──
    asm.label("AI_DEMO_THINK")
    asm.op("LDA", "imm", 0x80); asm.op("STA", "zp", AI_PAD)  # Default: run right!
    asm.op("LDA", "abs", DEMO_TMR); asm.op("CMP", "imm", 6); asm.op("BCS", "rel", "aid_bk")
    asm.op("LDA", "imm", 0); asm.op("STA", "zp", AI_PAD); asm.op("RTS")

    # 0) Pit-Safe Overhang / Anti-Stuck Backup Escape: step left for 14 frames then launch jump (0x81) to clear overhangs!
    asm.label("aid_bk")
    asm.op("LDA", "abs", AI_BACK_TMR); asm.op("BEQ", "rel", "aid_stk")
    asm.op("DEC", "abs", AI_BACK_TMR)
    asm.op("LDA", "abs", AI_BACK_TMR); asm.op("BNE", "rel", "aid_bk_mv")
    asm.op("LDA", "imm", 0x81); asm.op("STA", "zp", AI_PAD); asm.op("RTS")
    asm.label("aid_bk_mv")
    asm.op("JSR", "abs", "AI_CAN_GO_LEFT"); asm.op("BNE", "rel", "aid_go_left")
    asm.op("LDA", "imm", 0); asm.op("STA", "abs", AI_BACK_TMR)
    asm.op("JMP", "abs", "aid_go")
    asm.label("aid_go_left")
    asm.op("LDA", "imm", 0x40); asm.op("STA", "zp", AI_PAD); asm.op("RTS")

    asm.label("aid_stk")
    asm.op("LDA", "zp", PL_FRAME); asm.op("AND", "imm", 3); asm.op("BNE", "rel", "aid_go")
    asm.op("LDA", "zp", PL_X); asm.op("SEC"); asm.op("SBC", "zp", AI_LAST_X)
    asm.op("CLC"); asm.op("ADC", "imm", 2); asm.op("CMP", "imm", 5); asm.op("BCS", "rel", "aid_prog")
    asm.op("INC", "zp", AI_STUCK)
    asm.op("LDA", "zp", AI_STUCK); asm.op("CMP", "imm", 8); asm.op("BCC", "rel", "aid_go")
    asm.op("LDA", "imm", 0); asm.op("STA", "zp", AI_STUCK)
    asm.op("JSR", "abs", "AI_CAN_GO_LEFT"); asm.op("BEQ", "rel", "aid_stk_j")
    asm.op("LDA", "imm", 14); asm.op("STA", "abs", AI_BACK_TMR)
    asm.op("JMP", "abs", "aid_go_left")
    asm.label("aid_stk_j")
    asm.op("LDA", "imm", 0x01); asm.op("STA", "zp", AI_PAD); asm.op("RTS")
    asm.label("aid_prog")
    asm.op("LDA", "imm", 0); asm.op("STA", "zp", AI_STUCK)
    asm.op("LDA", "zp", PL_X); asm.op("STA", "zp", AI_LAST_X)

    asm.label("aid_go")
    asm.op("LDA", "zp", PL_X); asm.op("CMP", "imm", 224); asm.op("BCC", "rel", "aid_go2"); asm.op("RTS")
    asm.label("aid_go2")

    # 1) Airborne Steering: pit-cross priority (at ANY height!) -> active aerial dodge -> rising enemy guard -> wall clearance!
    asm.op("LDA", "zp", PL_GRND); asm.op("BEQ", "rel", "aid_air_go")
    asm.op("JMP", "abs", "aid_grnd")
    asm.label("aid_air_go")
    asm.op("LDA", "zp", PL_X); asm.op("CLC"); asm.op("ADC", "imm", 10); asm.op("TAX")
    asm.op("LDY", "imm", 212); asm.op("JSR", "abs", "IS_SOLID_XY"); asm.op("BNE", "rel", "aid_air_p2")
    asm.op("LDA", "zp", PL_X); asm.op("CLC"); asm.op("ADC", "imm", 10); asm.op("TAX")
    asm.op("LDY", "imm", 228); asm.op("JSR", "abs", "IS_SOLID_XY"); asm.op("BEQ", "rel", "aid_air_pit")
    asm.label("aid_air_p2")
    asm.op("LDA", "zp", PL_X); asm.op("CMP", "imm", 218); asm.op("BCS", "rel", "aid_air_hz")
    asm.op("CLC"); asm.op("ADC", "imm", 22); asm.op("TAX")
    asm.op("LDY", "imm", 212); asm.op("JSR", "abs", "IS_SOLID_XY"); asm.op("BNE", "rel", "aid_air_hz")
    asm.op("LDA", "zp", PL_X); asm.op("CLC"); asm.op("ADC", "imm", 22); asm.op("TAX")
    asm.op("LDY", "imm", 228); asm.op("JSR", "abs", "IS_SOLID_XY"); asm.op("BNE", "rel", "aid_air_hz")
    asm.label("aid_air_pit")
    asm.op("LDA", "imm", 0x82); asm.op("STA", "zp", AI_PAD); asm.op("RTS")

    asm.label("aid_air_hz")
    asm.op("LDA", "abs", EN1_STATE); asm.op("BEQ", "rel", "aid_ab_wyv")
    asm.op("LDA", "abs", EN1_X); asm.op("LDY", "abs", EN1_Y)
    asm.op("JSR", "abs", "AI_AIR_HAZARD"); asm.op("BNE", "rel", "aid_air_evade")
    asm.label("aid_ab_wyv")
    asm.op("LDA", "abs", BOSS_HP); asm.op("BEQ", "rel", "aid_ab_pr")
    asm.op("LDA", "abs", BOSS_TYPE); asm.op("CMP", "imm", 2); asm.op("BNE", "rel", "aid_ab_pr")
    asm.op("LDA", "abs", BOSS_X); asm.op("LDY", "abs", BOSS_Y)
    asm.op("JSR", "abs", "AI_AIR_HAZARD"); asm.op("BNE", "rel", "aid_air_evade")
    asm.label("aid_ab_pr")
    asm.op("LDA", "abs", PROJ_ACT); asm.op("CMP", "imm", 2); asm.op("BNE", "rel", "aid_air_rise")
    asm.op("LDA", "abs", PROJ_X); asm.op("LDY", "abs", PROJ_Y)
    asm.op("JSR", "abs", "AI_AIR_HAZARD"); asm.op("BEQ", "rel", "aid_air_rise")
    asm.label("aid_air_evade")
    # Directional evasion: A=2 (hazard BEHIND us) -> sprint RIGHT away; A=1 (hazard AHEAD) -> sprint LEFT (-3 px/f outruns -2 px/f bolt!)
    asm.op("CMP", "imm", 2); asm.op("BEQ", "rel", "aid_air_pit")
    asm.op("JSR", "abs", "AI_CAN_GO_LEFT"); asm.op("BEQ", "rel", "aid_air_stop")
    asm.op("LDA", "imm", 0x42); asm.op("STA", "zp", AI_PAD); asm.op("RTS")
    asm.label("aid_air_stop")
    asm.op("LDA", "imm", 0x00); asm.op("STA", "zp", AI_PAD); asm.op("RTS")

    # 1c) While RISING (PL_VY < 0), avoid clipping into ground enemies/rolling embers right ahead!
    asm.label("aid_air_rise")
    asm.op("LDA", "zp", PL_VY); asm.op("BPL", "rel", "aid_ret_j")
    asm.op("LDA", "abs", EN0_STATE); asm.op("CMP", "imm", 1); asm.op("BNE", "rel", "aid_ar_b1")
    asm.op("LDA", "zp", PL_Y); asm.op("CMP", "imm", 162); asm.op("BCC", "rel", "aid_ar_b1")
    asm.op("LDA", "abs", EN0_X); asm.op("SEC"); asm.op("SBC", "zp", PL_X)
    asm.op("CMP", "imm", 24); asm.op("BCC", "rel", "aid_air_stop")
    asm.label("aid_ar_b1")
    asm.op("LDA", "abs", BOSS_HP); asm.op("BEQ", "rel", "aid_ar_p1")
    asm.op("LDA", "abs", BOSS_TYPE); asm.op("CMP", "imm", 1); asm.op("BNE", "rel", "aid_ar_p1")
    asm.op("LDA", "zp", PL_Y); asm.op("CMP", "imm", 150); asm.op("BCC", "rel", "aid_ar_p1")
    asm.op("LDA", "abs", BOSS_X); asm.op("SEC"); asm.op("SBC", "zp", PL_X)
    asm.op("CMP", "imm", 32); asm.op("BCC", "rel", "aid_air_stop")
    asm.label("aid_ar_p1")
    asm.op("LDA", "abs", PROJ_ACT); asm.op("CMP", "imm", 1); asm.op("BNE", "rel", "aid_air_wall")
    asm.op("LDA", "zp", PL_Y); asm.op("CMP", "imm", 168); asm.op("BCC", "rel", "aid_air_wall")
    asm.op("LDA", "abs", PROJ_X); asm.op("SEC"); asm.op("SBC", "zp", PL_X)
    asm.op("CMP", "imm", 26); asm.op("BCC", "rel", "aid_air_stop")

    # 1d) Wall/Pipe clearance while rising: pause right drift only until feet clear the obstacle lip!
    asm.label("aid_air_wall")
    asm.op("LDA", "zp", PL_X); asm.op("CLC"); asm.op("ADC", "imm", 15); asm.op("TAX")
    asm.op("LDA", "zp", PL_Y); asm.op("CLC"); asm.op("ADC", "imm", 13); asm.op("TAY")
    asm.op("JSR", "abs", "IS_SOLID_XY"); asm.op("BNE", "rel", "aid_air_stop")
    asm.label("aid_ret_j"); asm.op("RTS")

    # Helper: AI_AIR_HAZARD (A=hx, Y=hy) -> A=0 safe, A=1 hazard AHEAD (dx in [0..+37]), A=2 hazard BEHIND (dx in [-20..-1])!
    asm.label("AI_AIR_HAZARD")
    asm.op("SEC"); asm.op("SBC", "zp", PL_X); asm.op("STA", "zp", G_TMP0)
    asm.op("CLC"); asm.op("ADC", "imm", 20); asm.op("CMP", "imm", 58); asm.op("BCS", "rel", "aah_no")
    asm.op("TYA"); asm.op("SEC"); asm.op("SBC", "zp", PL_Y)
    asm.op("CLC"); asm.op("ADC", "imm", 32); asm.op("CMP", "imm", 54); asm.op("BCS", "rel", "aah_no")
    asm.op("LDA", "zp", G_TMP0); asm.op("BMI", "rel", "aah_beh")
    asm.op("LDA", "imm", 1); asm.op("RTS")
    asm.label("aah_beh"); asm.op("LDA", "imm", 2); asm.op("RTS")
    asm.label("aah_no"); asm.op("LDA", "imm", 0); asm.op("RTS")

    # Helper: AI_OVERHEAD_FLYER -> A=1 if Sky-Flapper (EN1) or Storm-Wyvern (BOSS2) is hovering in [-24..+43] ahead!
    asm.label("AI_OVERHEAD_FLYER")
    asm.op("LDA", "abs", EN1_STATE); asm.op("BEQ", "rel", "aof_wyv")
    asm.op("LDA", "abs", EN1_X); asm.op("SEC"); asm.op("SBC", "zp", PL_X)
    asm.op("CLC"); asm.op("ADC", "imm", 16); asm.op("CMP", "imm", 54); asm.op("BCC", "rel", "aof_yes")
    asm.label("aof_wyv")
    asm.op("LDA", "abs", BOSS_HP); asm.op("BEQ", "rel", "aof_no")
    asm.op("LDA", "abs", BOSS_TYPE); asm.op("CMP", "imm", 2); asm.op("BNE", "rel", "aof_no")
    asm.op("LDA", "abs", BOSS_X); asm.op("SEC"); asm.op("SBC", "zp", PL_X)
    asm.op("CLC"); asm.op("ADC", "imm", 24); asm.op("CMP", "imm", 68); asm.op("BCC", "rel", "aof_yes")
    asm.label("aof_no"); asm.op("LDA", "imm", 0); asm.op("RTS")
    asm.label("aof_yes"); asm.op("LDA", "imm", 1); asm.op("RTS")

    # Helper: AI_CAN_GO_LEFT -> A=1 iff PL_X >= 24 AND solid floor at (PL_X - 4, row 12)!
    asm.label("AI_CAN_GO_LEFT")
    asm.op("LDA", "zp", PL_X); asm.op("CMP", "imm", 24); asm.op("BCC", "rel", "acl_no")
    asm.op("SEC"); asm.op("SBC", "imm", 4); asm.op("TAX")
    asm.op("LDY", "imm", 212); asm.op("JMP", "abs", "IS_SOLID_XY")
    asm.label("acl_no"); asm.op("LDA", "imm", 0); asm.op("RTS")

    # 2) Exact Ground/Step Pit-Lip Check FIRST (never sprint off a pit edge while dodging an overhead bolt!)
    asm.label("aid_grnd")
    asm.op("LDA", "zp", PL_Y); asm.op("CMP", "imm", 144); asm.op("BCC", "rel", "aid_chk_bolt")
    asm.op("LDA", "zp", PL_X); asm.op("CLC"); asm.op("ADC", "imm", 12); asm.op("TAX")
    asm.op("LDY", "imm", 212); asm.op("JSR", "abs", "IS_SOLID_XY"); asm.op("BNE", "rel", "aid_chk_bolt")
    asm.op("LDA", "zp", PL_X); asm.op("CLC"); asm.op("ADC", "imm", 12); asm.op("TAX")
    asm.op("LDY", "imm", 228); asm.op("JSR", "abs", "IS_SOLID_XY"); asm.op("BNE", "rel", "aid_chk_bolt")
    # 2-3 tile wide pit -> 0x83 sprint leap (99 px reach); 1-tile pit -> 0x81 controlled hop!
    asm.op("LDA", "zp", PL_X); asm.op("CMP", "imm", 218); asm.op("BCS", "rel", "aid_pit_hop")
    asm.op("CLC"); asm.op("ADC", "imm", 28); asm.op("TAX")
    asm.op("LDY", "imm", 212); asm.op("JSR", "abs", "IS_SOLID_XY"); asm.op("BNE", "rel", "aid_pit_hop")
    asm.op("LDA", "imm", 0x83); asm.op("STA", "zp", AI_PAD); asm.op("RTS")
    asm.label("aid_pit_hop")
    asm.op("LDA", "imm", 0x81); asm.op("STA", "zp", AI_PAD); asm.op("RTS")

    # 3) Grounded Lightning Bolt Evasion (PROJ_ACT == 2 relative to Giovanni's actual PL_Y!)
    asm.label("aid_chk_bolt")
    asm.op("LDA", "abs", PROJ_ACT); asm.op("CMP", "imm", 2); asm.op("BNE", "rel", "aid_chk_wall")
    asm.op("LDA", "abs", PROJ_X); asm.op("SEC"); asm.op("SBC", "zp", PL_X)
    asm.op("CLC"); asm.op("ADC", "imm", 8); asm.op("CMP", "imm", 58); asm.op("BCS", "rel", "aid_chk_wall")
    # Is bolt still well above our head (PROJ_Y + 34 < PL_Y)? If so, zip RIGHT (0x82) cleanly underneath!
    asm.op("LDA", "abs", PROJ_Y); asm.op("CLC"); asm.op("ADC", "imm", 34); asm.op("CMP", "zp", PL_Y); asm.op("BCC", "rel", "aid_bolt_r")
    # Bolt is descending into our elevation! Outrun it LEFT (0x42 = -3 vs -2 px/f) if safe behind, else zip right!
    asm.op("LDA", "abs", PROJ_X); asm.op("CMP", "zp", PL_X); asm.op("BCC", "rel", "aid_bolt_r")
    asm.op("JSR", "abs", "AI_CAN_GO_LEFT"); asm.op("BEQ", "rel", "aid_bolt_r")
    asm.op("LDA", "imm", 0x42); asm.op("STA", "zp", AI_PAD); asm.op("RTS")
    asm.label("aid_bolt_r")
    asm.op("LDA", "imm", 0x82); asm.op("STA", "zp", AI_PAD); asm.op("RTS")

    # 4) Grounded Obstacle / Pipe / Stair Check (BOTH feet PL_Y+12 AND head PL_Y+2!)
    asm.label("aid_chk_wall")
    asm.op("LDA", "zp", PL_X); asm.op("CLC"); asm.op("ADC", "imm", 16); asm.op("TAX")
    asm.op("LDA", "zp", PL_Y); asm.op("CLC"); asm.op("ADC", "imm", 12); asm.op("TAY")
    asm.op("JSR", "abs", "IS_SOLID_XY"); asm.op("BNE", "rel", "aid_wall_hit")
    asm.op("LDA", "zp", PL_X); asm.op("CLC"); asm.op("ADC", "imm", 16); asm.op("TAX")
    asm.op("LDA", "zp", PL_Y); asm.op("CLC"); asm.op("ADC", "imm", 2); asm.op("TAY")
    asm.op("JSR", "abs", "IS_SOLID_XY"); asm.op("BEQ", "rel", "aid_chk_en")
    asm.label("aid_wall_hit")
    # Don't jump straight up into an overhead Sky-Flapper or Storm-Wyvern hovering right above this obstacle!
    asm.op("JSR", "abs", "AI_OVERHEAD_FLYER"); asm.op("BEQ", "rel", "aid_wh_ov")
    asm.op("LDA", "imm", 0x00); asm.op("STA", "zp", AI_PAD); asm.op("RTS")
    asm.label("aid_wh_ov")
    # Blocked ahead! Check overhead ceiling (PL_X+8, PL_Y-10): if an overhang traps us & left is safe, step back!
    asm.op("LDA", "zp", PL_X); asm.op("CLC"); asm.op("ADC", "imm", 8); asm.op("TAX")
    asm.op("LDA", "zp", PL_Y); asm.op("SEC"); asm.op("SBC", "imm", 10); asm.op("TAY")
    asm.op("JSR", "abs", "IS_SOLID_XY"); asm.op("BEQ", "rel", "aid_jump_wall")
    asm.op("JSR", "abs", "AI_CAN_GO_LEFT"); asm.op("BEQ", "rel", "aid_jump_wall")
    asm.op("LDA", "imm", 14); asm.op("STA", "abs", AI_BACK_TMR)
    asm.op("JMP", "abs", "aid_go_left")
    asm.label("aid_jump_wall")
    # 1-tile low step? Smooth forward hop (0x81)! Tall pipe/wall (>= 2 tiles)? Clean vertical launch (0x01)!
    asm.op("LDA", "zp", PL_X); asm.op("CLC"); asm.op("ADC", "imm", 16); asm.op("TAX")
    asm.op("LDA", "zp", PL_Y); asm.op("SEC"); asm.op("SBC", "imm", 4); asm.op("TAY")
    asm.op("JSR", "abs", "IS_SOLID_XY"); asm.op("BNE", "rel", "aid_vjump")
    asm.op("LDA", "imm", 0x81); asm.op("STA", "zp", AI_PAD); asm.op("RTS")
    asm.label("aid_vjump")
    asm.op("LDA", "imm", 0x01); asm.op("STA", "zp", AI_PAD); asm.op("RTS")

    # 5) Ground Hazard Stomp / Leap: vertical jump (0x01) when close, controlled 0x81 arc at mid-range!
    asm.label("aid_chk_en")
    asm.op("LDA", "abs", EN0_STATE); asm.op("CMP", "imm", 1); asm.op("BNE", "rel", "aid_chk_king")
    asm.op("LDA", "abs", EN0_X); asm.op("SEC"); asm.op("SBC", "zp", PL_X)
    asm.op("CMP", "imm", 22); asm.op("BCC", "rel", "aid_vjump")
    asm.op("CMP", "imm", 46); asm.op("BCS", "rel", "aid_chk_king")
    # Don't jump straight into an overhead Sky-Flapper or Storm-Wyvern while EN0 is still 22..45 px away!
    asm.op("JSR", "abs", "AI_OVERHEAD_FLYER"); asm.op("BEQ", "rel", "aid_leap_ctrl")
    asm.label("aid_step_left")
    asm.op("JSR", "abs", "AI_CAN_GO_LEFT"); asm.op("BEQ", "rel", "aid_wait_en")
    asm.op("LDA", "imm", 0x40); asm.op("STA", "zp", AI_PAD); asm.op("RTS")
    asm.label("aid_wait_en")
    asm.op("LDA", "imm", 0x00); asm.op("STA", "zp", AI_PAD); asm.op("RTS")

    asm.label("aid_chk_king")
    asm.op("LDA", "abs", BOSS_HP); asm.op("BEQ", "rel", "aid_chk_pr")
    asm.op("LDA", "abs", BOSS_TYPE); asm.op("CMP", "imm", 1); asm.op("BNE", "rel", "aid_chk_pr")
    asm.op("LDA", "abs", BOSS_X); asm.op("SEC"); asm.op("SBC", "zp", PL_X)
    asm.op("CMP", "imm", 62); asm.op("BCS", "rel", "aid_chk_pr")
    # If Mecha-King is airborne (BOSS_Y < 188): wait/step left so he lands safely ahead instead of slamming on our head!
    asm.op("LDY", "abs", BOSS_Y); asm.op("CPY", "imm", 188); asm.op("BCC", "rel", "aid_step_left")
    asm.op("CMP", "imm", 28); asm.op("BCC", "rel", "aid_vjump2")
    asm.label("aid_leap_fast")
    asm.op("LDA", "imm", 0x83); asm.op("STA", "zp", AI_PAD); asm.op("RTS")

    asm.label("aid_chk_pr")
    asm.op("LDA", "abs", PROJ_ACT); asm.op("CMP", "imm", 1); asm.op("BNE", "rel", "aid_chk_sky")
    asm.op("LDA", "abs", PROJ_X); asm.op("SEC"); asm.op("SBC", "zp", PL_X)
    asm.op("CMP", "imm", 24); asm.op("BCC", "rel", "aid_vjump2")
    asm.op("CMP", "imm", 56); asm.op("BCC", "rel", "aid_leap_fast")
    asm.op("BCS", "rel", "aid_chk_sky")
    asm.label("aid_leap_ctrl")
    asm.op("LDA", "imm", 0x81); asm.op("STA", "zp", AI_PAD); asm.op("RTS")
    asm.label("aid_vjump2")
    asm.op("LDA", "imm", 0x01); asm.op("STA", "zp", AI_PAD); asm.op("RTS")

    # 6) Overhead Aerial Hazard Sprint: safely sprint underneath EN1 (Sky-Flapper) or BOSS2 (Storm-Wyvern)!
    asm.label("aid_chk_sky")
    asm.op("LDA", "abs", EN1_STATE); asm.op("BEQ", "rel", "aid_sky_wyv")
    asm.op("LDA", "abs", EN1_X); asm.op("SEC"); asm.op("SBC", "zp", PL_X)
    asm.op("CLC"); asm.op("ADC", "imm", 12); asm.op("CMP", "imm", 52); asm.op("BCC", "rel", "aid_sprint")
    asm.label("aid_sky_wyv")
    asm.op("LDA", "abs", BOSS_HP); asm.op("BEQ", "rel", "aid_ret")
    asm.op("LDA", "abs", BOSS_TYPE); asm.op("CMP", "imm", 2); asm.op("BNE", "rel", "aid_ret")
    asm.op("LDA", "abs", BOSS_X); asm.op("SEC"); asm.op("SBC", "zp", PL_X)
    asm.op("CLC"); asm.op("ADC", "imm", 16); asm.op("CMP", "imm", 60); asm.op("BCS", "rel", "aid_ret")
    asm.label("aid_sprint")
    asm.op("LDA", "imm", 0x82); asm.op("STA", "zp", AI_PAD)
    asm.label("aid_ret"); asm.op("RTS")

    # Helper: FIND_GROUND_COL -> searches EN0_SPAWN_COLS for a solid floor + open headroom tile; returns A=pixel X (or 0 if none)
    asm.label("FIND_GROUND_COL")
    asm.op("LDY", "imm", 0)
    asm.label("fgc_lp")
    asm.op("LDA", "aby", "EN0_SPAWN_COLS"); asm.op("BMI", "rel", "fgc_none")
    asm.op("TAX")
    asm.op("LDA", "abx", LIVE_MAP + 192); asm.op("BEQ", "rel", "fgc_nx")
    asm.op("CMP", "imm", 9); asm.op("BEQ", "rel", "fgc_nx")
    asm.op("LDA", "abx", LIVE_MAP + 176); asm.op("BNE", "rel", "fgc_nx")
    asm.op("TXA"); asm.op("ASL", "acc"); asm.op("ASL", "acc"); asm.op("ASL", "acc"); asm.op("ASL", "acc")
    asm.op("RTS")
    asm.label("fgc_nx"); asm.op("INY"); asm.op("JMP", "abs", "fgc_lp")
    asm.label("fgc_none"); asm.op("LDA", "imm", 0); asm.op("RTS")

    # SPAWN_ENEMIES: Neural Stage Analyzer + Fair Stage-Paced Enemies (1 enemy normal, clean 1v1 Super-Enemy arenas!)
    asm.label("SPAWN_ENEMIES")
    asm.op("LDA", "imm", 0)
    asm.op("STA", "abs", EN0_STATE); asm.op("STA", "abs", EN1_STATE)
    asm.op("STA", "abs", FX_TYPE); asm.op("STA", "abs", BOSS_TYPE); asm.op("STA", "abs", BOSS_HP)
    asm.op("STA", "abs", PROJ_ACT); asm.op("STA", "abs", NN_OBST); asm.op("STA", "abs", NN_AIR)

    asm.op("LDX", "imm", 0)
    asm.label("nn_scan")
    asm.op("LDA", "abx", LIVE_MAP); asm.op("BEQ", "rel", "nn_nx")
    asm.op("CMP", "imm", 1); asm.op("BNE", "rel", "nn_non1")
    asm.op("CPX", "imm", 192); asm.op("BCS", "rel", "nn_nx")
    asm.op("INC", "abs", NN_OBST); asm.op("JMP", "abs", "nn_nx")
    asm.label("nn_non1")
    asm.op("CMP", "imm", 9); asm.op("BEQ", "rel", "nn_air")
    asm.op("INC", "abs", NN_OBST)
    asm.op("CPX", "imm", 160); asm.op("BCS", "rel", "nn_nx")
    asm.label("nn_air"); asm.op("INC", "abs", NN_AIR)
    asm.label("nn_nx"); asm.op("INX"); asm.op("CPX", "imm", 224); asm.op("BNE", "rel", "nn_scan")

    asm.op("LDA", "abs", NN_AIR); asm.op("ASL", "acc"); asm.op("CLC"); asm.op("ADC", "abs", NN_OBST)
    asm.op("CLC"); asm.op("ADC", "abs", STAGE_NUM); asm.op("EOR", "zp", DIFF_LVL)
    asm.op("CLC"); asm.op("ADC", "zp", Z_BASE); asm.op("EOR", "zp", Z_BASE + 2)
    asm.op("CLC"); asm.op("ADC", "zp", Z_BASE + 4); asm.op("STA", "abs", NN_LAT)

    # Check Super-Enemy cooldown FIRST: Boss stages are clean 1-on-1 arenas (zero regular enemy spam!)
    asm.op("DEC", "abs", BOSS_CD); asm.op("BNE", "rel", "sp_regular")
    asm.op("JMP", "abs", "sp_boss_go")

    # Normal Stage: Stage 0 = 1 Patrol Shroom only; Stages 1+ alternate EN0 or EN1 (~25% dual only on Stage >= 5)
    asm.label("sp_regular")
    asm.op("LDA", "abs", STAGE_NUM); asm.op("BEQ", "rel", "sp_only_en0")
    asm.op("CMP", "imm", 5); asm.op("BCC", "rel", "sp_pick_one")
    asm.op("LDA", "abs", NN_LAT); asm.op("AND", "imm", 3); asm.op("BEQ", "rel", "sp_both")
    asm.label("sp_pick_one")
    asm.op("LDA", "abs", NN_LAT); asm.op("AND", "imm", 1); asm.op("BEQ", "rel", "sp_only_en1")
    asm.label("sp_only_en0")
    asm.op("JSR", "abs", "SPAWN_EN0_SUB"); asm.op("BNE", "rel", "sp_done")
    asm.label("sp_only_en1")
    asm.op("JMP", "abs", "SPAWN_EN1_SUB")
    asm.label("sp_both")
    asm.op("JSR", "abs", "SPAWN_EN0_SUB")
    asm.op("JMP", "abs", "SPAWN_EN1_SUB")
    asm.label("sp_done"); asm.op("RTS")

    asm.label("SPAWN_EN0_SUB")
    asm.op("JSR", "abs", "FIND_GROUND_COL"); asm.op("BEQ", "rel", "sp0_fail")
    asm.op("STA", "abs", EN0_X)
    asm.op("LDA", "imm", 191);  asm.op("STA", "abs", EN0_Y)
    asm.op("LDA", "imm", 0xFF); asm.op("STA", "abs", EN0_VX)
    asm.op("LDA", "imm", 1);    asm.op("STA", "abs", EN0_STATE)
    asm.label("sp0_fail"); asm.op("RTS")

    asm.label("SPAWN_EN1_SUB")
    asm.op("LDA", "imm", 1);    asm.op("STA", "abs", EN1_STATE)
    asm.op("LDA", "imm", 196);  asm.op("STA", "abs", EN1_X)
    asm.op("LDA", "abs", STAGE_NUM); asm.op("AND", "imm", 3); asm.op("ASL", "acc"); asm.op("ASL", "acc"); asm.op("ASL", "acc")
    asm.op("CLC"); asm.op("ADC", "imm", 84); asm.op("STA", "abs", EN1_BASEY); asm.op("STA", "abs", EN1_Y)
    asm.op("LDA", "imm", 0xFF); asm.op("STA", "abs", EN1_VX)
    asm.op("LDA", "imm", 0);    asm.op("STA", "abs", EN1_PH)
    asm.op("RTS")

    asm.label("sp_boss_go")
    asm.op("LDA", "abs", STAGE_NUM); asm.op("STA", "zp", G_TMP0)
    asm.op("LDA", "abs", NN_LAT); asm.op("EOR", "zp", G_TMP0); asm.op("AND", "imm", 3); asm.op("TAX")
    asm.op("LDA", "abx", "BOSS_GAP_LUT"); asm.op("STA", "abs", BOSS_CD)

    asm.op("LDA", "abs", NN_LAT); asm.op("AND", "imm", 7); asm.op("TAX")
    asm.op("LDA", "abx", "FX_MOD3_LUT"); asm.op("STA", "abs", FX_TYPE)

    asm.op("LDA", "imm", 2); asm.op("STA", "abs", BOSS_HP)
    asm.op("LDA", "imm", 0); asm.op("STA", "abs", BOSS_HIT); asm.op("STA", "abs", BOSS_VY)
    asm.op("LDA", "imm", 44); asm.op("JSR", "abs", "SET_BOSS_TMR")
    asm.op("LDA", "imm", 6); asm.op("STA", "abs", FLASH_TMR); asm.op("STA", "abs", SHAKE_TMR)

    asm.op("LDA", "abs", NN_AIR); asm.op("CMP", "imm", 10); asm.op("BCS", "rel", "sp_wyvern")
    asm.op("CLC"); asm.op("ADC", "abs", NN_LAT); asm.op("AND", "imm", 1); asm.op("BNE", "rel", "sp_wyvern")
    asm.op("JSR", "abs", "FIND_GROUND_COL"); asm.op("BEQ", "rel", "sp_wyvern")
    asm.op("STA", "abs", BOSS_X)
    asm.op("LDA", "imm", 1); asm.op("STA", "abs", BOSS_TYPE)
    # 24x16 Mecha-King spans 1.5 tiles: if col X+1 is blocked/pit, nudge left 8 px onto col X's solid platform!
    asm.op("LDA", "abs", BOSS_X)
    asm.op("LSR", "acc"); asm.op("LSR", "acc"); asm.op("LSR", "acc"); asm.op("LSR", "acc"); asm.op("TAX")
    asm.op("LDA", "abx", LIVE_MAP + 177); asm.op("BNE", "rel", "sp_bk_nudge")
    asm.op("LDA", "abx", LIVE_MAP + 193); asm.op("BEQ", "rel", "sp_bk_nudge")
    asm.op("CMP", "imm", 9); asm.op("BNE", "rel", "sp_bk_ok")
    asm.label("sp_bk_nudge")
    asm.op("LDA", "abs", BOSS_X); asm.op("SEC"); asm.op("SBC", "imm", 8); asm.op("STA", "abs", BOSS_X)
    asm.label("sp_bk_ok")
    asm.op("LDA", "imm", 191);   asm.op("STA", "abs", BOSS_Y)
    asm.op("LDA", "imm", 0xFF);  asm.op("STA", "abs", BOSS_VX)
    asm.op("RTS")

    asm.label("sp_wyvern")
    asm.op("LDA", "imm", 2);   asm.op("STA", "abs", BOSS_TYPE)
    asm.op("LDA", "imm", 184); asm.op("STA", "abs", BOSS_X)
    asm.op("LDA", "abs", NN_AIR); asm.op("AND", "imm", 15); asm.op("CLC"); asm.op("ADC", "imm", 112)
    asm.op("STA", "abs", BOSS_BASEY); asm.op("STA", "abs", BOSS_Y)
    asm.op("LDA", "imm", 0xFF); asm.op("STA", "abs", BOSS_VX)
    asm.op("RTS")

    # UPDATE_ENEMIES: move Patrol Shroom & Sky-Flapper, handle stomp bounce & side-hit!
    asm.label("UPDATE_ENEMIES")
    asm.op("LDA", "abs", EN0_STATE); asm.op("BNE", "rel", "ue_en0_act"); asm.op("JMP", "abs", "ue_en1")
    asm.label("ue_en0_act")
    asm.op("CMP", "imm", 1); asm.op("BEQ", "rel", "ue_en0_walk")
    asm.op("INC", "abs", EN0_STATE); asm.op("LDA", "abs", EN0_STATE); asm.op("CMP", "imm", 22); asm.op("BCC", "rel", "ue_en0_sk1")
    asm.op("LDA", "imm", 0); asm.op("STA", "abs", EN0_STATE)
    asm.label("ue_en0_sk1"); asm.op("JMP", "abs", "ue_en1")

    asm.label("ue_en0_walk")
    asm.op("LDA", "zp", PL_FRAME); asm.op("AND", "imm", 1); asm.op("BNE", "rel", "ue_en0_col")
    asm.op("LDA", "abs", EN0_X); asm.op("CLC"); asm.op("ADC", "abs", EN0_VX); asm.op("STA", "zp", G_TMP3)
    asm.op("CMP", "imm", 20); asm.op("BCC", "rel", "ue_en0_flip")
    asm.op("CMP", "imm", 232); asm.op("BCS", "rel", "ue_en0_flip")
    asm.op("CLC"); asm.op("ADC", "imm", 8); asm.op("TAX"); asm.op("LDY", "imm", 199)
    asm.op("JSR", "abs", "IS_SOLID_XY"); asm.op("BNE", "rel", "ue_en0_flip")
    asm.op("LDA", "zp", G_TMP3); asm.op("CLC"); asm.op("ADC", "imm", 8); asm.op("TAX"); asm.op("LDY", "imm", 212)
    asm.op("JSR", "abs", "IS_SOLID_XY"); asm.op("BEQ", "rel", "ue_en0_flip")
    asm.op("LDA", "zp", G_TMP3); asm.op("STA", "abs", EN0_X); asm.op("JMP", "abs", "ue_en0_col")
    asm.label("ue_en0_flip")
    asm.op("LDA", "abs", EN0_VX); asm.op("EOR", "imm", 0xFF); asm.op("CLC"); asm.op("ADC", "imm", 1); asm.op("STA", "abs", EN0_VX)

    asm.label("ue_en0_col")
    asm.op("LDA", "abs", EN0_X); asm.op("STA", "zp", G_TMP0)
    asm.op("LDA", "abs", EN0_Y); asm.op("STA", "zp", G_TMP1)
    asm.op("JSR", "abs", "CHK_ENEMY_HIT"); asm.op("BEQ", "rel", "ue_en1")
    asm.op("LDA", "imm", 2); asm.op("STA", "abs", EN0_STATE)
    asm.op("LDA", "imm", 1); asm.op("JSR", "abs", "ADD_SCORE_ONLY")

    asm.label("ue_en1")
    asm.op("LDA", "abs", EN1_STATE); asm.op("BNE", "rel", "ue_en1_act"); asm.op("RTS")
    asm.label("ue_en1_act")
    asm.op("INC", "abs", EN1_PH)
    asm.op("LDA", "abs", EN1_PH); asm.op("LSR", "acc"); asm.op("LSR", "acc"); asm.op("AND", "imm", 15); asm.op("TAX")
    asm.op("LDA", "abs", EN1_BASEY); asm.op("CLC"); asm.op("ADC", "abx", "SINE16_LUT"); asm.op("STA", "abs", EN1_Y)
    asm.op("LDA", "zp", PL_FRAME); asm.op("AND", "imm", 1); asm.op("BNE", "rel", "ue_en1_col")
    asm.op("LDA", "abs", EN1_X); asm.op("CLC"); asm.op("ADC", "abs", EN1_VX); asm.op("STA", "abs", EN1_X)
    asm.op("CMP", "imm", 44); asm.op("BCC", "rel", "ue_en1_flip")
    asm.op("CMP", "imm", 232); asm.op("BCC", "rel", "ue_en1_col")
    asm.label("ue_en1_flip")
    asm.op("LDA", "abs", EN1_VX); asm.op("EOR", "imm", 0xFF); asm.op("CLC"); asm.op("ADC", "imm", 1); asm.op("STA", "abs", EN1_VX)
    asm.label("ue_en1_col")
    asm.op("LDA", "abs", EN1_X); asm.op("STA", "zp", G_TMP0)
    asm.op("LDA", "abs", EN1_Y); asm.op("STA", "zp", G_TMP1)
    asm.op("JSR", "abs", "CHK_ENEMY_HIT"); asm.op("BEQ", "rel", "ue_done")
    asm.op("LDA", "imm", 0); asm.op("STA", "abs", EN1_STATE)
    asm.op("LDA", "imm", 2); asm.op("JMP", "abs", "ADD_SCORE_ONLY")
    asm.label("ue_done"); asm.op("RTS")

    # Shared 16x16 enemy AABB + stomp/hurt helper (G_TMP0=ex, G_TMP1=ey -> A=1 on stomp, A=0 otherwise; saves 45 B ROM!)
    asm.label("CHK_ENEMY_HIT")
    asm.op("LDA", "zp", PL_X); asm.op("SEC"); asm.op("SBC", "zp", G_TMP0)
    asm.op("CLC"); asm.op("ADC", "imm", 11); asm.op("CMP", "imm", 23); asm.op("BCS", "rel", "ceh_no")
    asm.op("LDA", "zp", PL_Y); asm.op("SEC"); asm.op("SBC", "zp", G_TMP1)
    asm.op("CLC"); asm.op("ADC", "imm", 13); asm.op("CMP", "imm", 27); asm.op("BCS", "rel", "ceh_no")
    asm.op("LDA", "zp", PL_VY); asm.op("BMI", "rel", "ceh_hurt")
    asm.op("BNE", "rel", "ceh_cy")
    asm.op("LDA", "zp", PL_GRND); asm.op("BNE", "rel", "ceh_hurt")
    asm.label("ceh_cy")
    asm.op("LDA", "zp", PL_Y); asm.op("CMP", "zp", G_TMP1); asm.op("BCS", "rel", "ceh_hurt")
    asm.op("LDA", "imm", (-4) & 0xFF); asm.op("STA", "zp", PL_VY)
    asm.op("LDA", "imm", 0); asm.op("STA", "zp", PL_GRND)
    asm.op("JSR", "abs", "SFX_STOMP")
    asm.op("LDA", "imm", 1); asm.op("RTS")
    asm.label("ceh_hurt")
    asm.op("JSR", "abs", "PLAYER_HURT")
    asm.label("ceh_no"); asm.op("LDA", "imm", 0); asm.op("RTS")

    asm.label("PLAYER_HURT")
    asm.op("LDA", "abs", GAME_OVER); asm.op("ORA", "zp", PL_INV); asm.op("BNE", "rel", "ph_ret")
    asm.op("LDA", "imm", 60); asm.op("STA", "zp", PL_INV)
    asm.op("LDA", "imm", (-3) & 0xFF); asm.op("STA", "zp", PL_VY)
    asm.op("LDA", "imm", 0); asm.op("STA", "zp", PL_GRND)
    # Power Core Overcharge Shield absorbs 1 enemy/boss hit without losing a life!
    asm.op("LDA", "abs", PL_POWER); asm.op("BEQ", "rel", "LOSE_ONE_LIFE")
    asm.op("LDA", "imm", 0); asm.op("STA", "abs", PL_POWER)
    asm.op("JMP", "abs", "SFX_HURT")
    asm.label("LOSE_ONE_LIFE")
    asm.op("LDA", "imm", 0); asm.op("STA", "abs", PL_POWER)
    asm.op("LDA", "abs", GAME_OVER); asm.op("BNE", "rel", "ph_ret")
    asm.op("LDA", "zp", PL_LIVES); asm.op("BEQ", "rel", "ph_go")
    asm.op("DEC", "zp", PL_LIVES); asm.op("BNE", "rel", "ph_ok")
    asm.label("ph_go")
    # True 1985 GAME OVER (LIVES:0 -> animated 9-frame riveted card, hide all enemies, 6-note descending 2A03 fanfare!)
    asm.op("LDA", "imm", 1);   asm.op("STA", "abs", GAME_OVER); asm.op("STA", "abs", HUD_DIRTY)
    asm.op("LDA", "imm", 120); asm.op("STA", "abs", GAME_OVER_TMR)
    asm.op("LDA", "imm", 0);   asm.op("STA", "zp", PL_INV); asm.op("STA", "abs", 0x4008)
    asm.op("STA", "abs", SHAKE_TMR)
    asm.op("LDA", "abs", FLASH_TMR); asm.op("BEQ", "rel", "ph_go_fl")
    asm.op("LDA", "imm", 1); asm.op("STA", "abs", FLASH_TMR)  # Odd=1 restores PAL_FX_SKY on very next VBlank!
    asm.label("ph_go_fl")
    asm.op("LDA", "imm", 0x0B); asm.op("STA", "abs", 0x4015)
    asm.op("LDA", "imm", 0x30); asm.op("STA", "abs", 0x4004); asm.op("STA", "abs", 0x400C)
    asm.op("LDX", "imm", 0x00); asm.op("LDY", "imm", 26); asm.op("JSR", "abs", "HIDE_OAM_N")
    asm.op("LDX", "imm", 28); asm.op("JMP", "abs", "PLAY_P1_SFX")
    asm.label("ph_ok")
    asm.op("LDA", "imm", 1); asm.op("STA", "abs", HUD_DIRTY)
    asm.op("JSR", "abs", "SFX_HURT")
    asm.label("ph_ret"); asm.op("RTS")

    # ── UPDATE_BOSS_FX: 2C02 Timers, Neural Super-Enemy Abilities (Stomp Shockwave / Wyvern Dive+Lightning) & Projectiles! ──
    asm.label("UPDATE_BOSS_FX")
    asm.op("LDA", "abs", SHAKE_TMR); asm.op("BEQ", "rel", "ub_fl")
    asm.op("DEC", "abs", SHAKE_TMR)
    asm.label("ub_fl")
    asm.op("LDA", "abs", FLASH_TMR); asm.op("BEQ", "rel", "ub_st")
    asm.op("DEC", "abs", FLASH_TMR)
    # Periodic atmospheric storm lightning on FX_TYPE==2!
    asm.label("ub_st")
    asm.op("LDA", "abs", FX_TYPE); asm.op("CMP", "imm", 2); asm.op("BNE", "rel", "ub_proj")
    asm.op("LDA", "zp", PL_FRAME); asm.op("AND", "imm", 0x7F); asm.op("CMP", "imm", 0x40); asm.op("BNE", "rel", "ub_proj")
    asm.op("LDA", "imm", 4); asm.op("STA", "abs", FLASH_TMR)
    asm.op("JSR", "abs", "SFX_THUNDER")

    # --- Move & Collide Boss Projectile (Ember / Diagonal Lightning Orb) ---
    asm.label("ub_proj")
    asm.op("LDA", "abs", PROJ_ACT); asm.op("BEQ", "rel", "ub_boss")
    asm.op("LDA", "abs", PROJ_X); asm.op("CLC"); asm.op("ADC", "abs", PROJ_VX); asm.op("STA", "abs", PROJ_X)
    asm.op("CMP", "imm", 6); asm.op("BCC", "rel", "ub_pr_off")
    asm.op("CMP", "imm", 248); asm.op("BCS", "rel", "ub_pr_off")
    asm.op("LDA", "abs", PROJ_ACT); asm.op("CMP", "imm", 2); asm.op("BNE", "rel", "ub_pr_col")
    asm.op("LDA", "zp", PL_FRAME); asm.op("AND", "imm", 1); asm.op("BNE", "rel", "ub_pr_col")
    asm.op("LDA", "abs", PROJ_Y); asm.op("CLC"); asm.op("ADC", "imm", 2); asm.op("STA", "abs", PROJ_Y)
    asm.op("CMP", "imm", 214); asm.op("BCC", "rel", "ub_pr_col")
    asm.label("ub_pr_off")
    asm.op("LDA", "imm", 0); asm.op("STA", "abs", PROJ_ACT); asm.op("JMP", "abs", "ub_boss")
    asm.label("ub_pr_col")
    asm.op("LDA", "zp", PL_X); asm.op("SEC"); asm.op("SBC", "abs", PROJ_X)
    asm.op("CLC"); asm.op("ADC", "imm", 12); asm.op("CMP", "imm", 19); asm.op("BCS", "rel", "ub_boss")
    asm.op("LDA", "zp", PL_Y); asm.op("SEC"); asm.op("SBC", "abs", PROJ_Y)
    asm.op("CLC"); asm.op("ADC", "imm", 14); asm.op("CMP", "imm", 21); asm.op("BCS", "rel", "ub_boss")
    asm.op("LDA", "imm", 0); asm.op("STA", "abs", PROJ_ACT)
    asm.op("JSR", "abs", "PLAYER_HURT")

    # --- Super-Enemy AI & Neural Extra Abilities ---
    asm.label("ub_boss")
    asm.op("LDA", "abs", BOSS_HP); asm.op("BNE", "rel", "ub_alive"); asm.op("RTS")
    asm.label("ub_alive")
    asm.op("LDA", "abs", BOSS_HIT); asm.op("BEQ", "rel", "ub_type")
    asm.op("DEC", "abs", BOSS_HIT)

    asm.label("ub_type")
    asm.op("LDA", "abs", BOSS_TYPE); asm.op("CMP", "imm", 2); asm.op("BNE", "rel", "ub_king")
    asm.op("JMP", "abs", "ub_wyv")

    # === MECHA-KING SHROOM: Patrol (neural turbo when enraged or NN_LAT&4) + Seismic Leap + Ground Ember! ===
    asm.label("ub_king")
    asm.op("LDA", "abs", BOSS_HP); asm.op("CMP", "imm", 1); asm.op("BEQ", "rel", "ub_k_mv")
    asm.op("LDA", "abs", NN_LAT); asm.op("AND", "imm", 4); asm.op("BNE", "rel", "ub_k_mv")
    asm.op("LDA", "zp", PL_FRAME); asm.op("AND", "imm", 1); asm.op("BNE", "rel", "ub_k_grav")
    asm.label("ub_k_mv")
    asm.op("LDA", "abs", BOSS_X); asm.op("CLC"); asm.op("ADC", "abs", BOSS_VX); asm.op("STA", "zp", G_TMP3)
    asm.op("CMP", "imm", 24); asm.op("BCC", "rel", "ub_k_flp")
    asm.op("CMP", "imm", 220); asm.op("BCS", "rel", "ub_k_flp")
    asm.op("CLC"); asm.op("ADC", "imm", 12); asm.op("TAX"); asm.op("LDY", "imm", 199)
    asm.op("JSR", "abs", "IS_SOLID_XY"); asm.op("BNE", "rel", "ub_k_flp")
    asm.op("LDA", "zp", G_TMP3); asm.op("CLC"); asm.op("ADC", "imm", 12); asm.op("TAX"); asm.op("LDY", "imm", 212)
    asm.op("JSR", "abs", "IS_SOLID_XY"); asm.op("BEQ", "rel", "ub_k_flp")
    asm.op("LDA", "zp", G_TMP3); asm.op("STA", "abs", BOSS_X); asm.op("JMP", "abs", "ub_k_grav")
    asm.label("ub_k_flp")
    asm.op("LDA", "abs", BOSS_VX); asm.op("EOR", "imm", 0xFF); asm.op("CLC"); asm.op("ADC", "imm", 1); asm.op("STA", "abs", BOSS_VX)

    asm.label("ub_k_grav")
    asm.op("LDA", "abs", BOSS_VY); asm.op("BNE", "rel", "ub_k_air")
    asm.op("LDA", "abs", BOSS_Y); asm.op("CMP", "imm", 191); asm.op("BCS", "rel", "ub_k_tmr")
    asm.label("ub_k_air")
    asm.op("LDA", "abs", BOSS_VY)
    asm.op("CLC"); asm.op("ADC", "abs", BOSS_Y); asm.op("STA", "abs", BOSS_Y)
    asm.op("LDA", "zp", PL_FRAME); asm.op("AND", "imm", 3); asm.op("BNE", "rel", "ub_k_lnd")
    asm.op("INC", "abs", BOSS_VY)
    asm.label("ub_k_lnd")
    asm.op("LDA", "abs", BOSS_Y); asm.op("CMP", "imm", 191); asm.op("BCC", "rel", "ub_b_col_j")
    # Seismic Stomp Landing: 2C02 Shake + Noise Crash + Rolling Ground Ember!
    asm.op("LDA", "imm", 191); asm.op("STA", "abs", BOSS_Y)
    asm.op("LDA", "imm", 0);   asm.op("STA", "abs", BOSS_VY)
    asm.op("LDA", "imm", 6);   asm.op("STA", "abs", SHAKE_TMR)
    asm.op("JSR", "abs", "SFX_THUNDER")
    asm.op("LDA", "imm", 1);   asm.op("STA", "abs", PROJ_ACT)
    asm.op("LDA", "abs", BOSS_X); asm.op("CLC"); asm.op("ADC", "imm", 8); asm.op("STA", "abs", PROJ_X)
    asm.op("LDA", "imm", 199); asm.op("STA", "abs", PROJ_Y)
    asm.op("LDA", "zp", PL_X); asm.op("CMP", "abs", BOSS_X); asm.op("BCS", "rel", "ub_k_pr")
    asm.op("LDA", "imm", (-2) & 0xFF); asm.op("JMP", "abs", "ub_k_pvx")
    asm.label("ub_k_pr"); asm.op("LDA", "imm", 2)
    asm.label("ub_k_pvx"); asm.op("STA", "abs", PROJ_VX)
    asm.label("ub_b_col_j"); asm.op("JMP", "abs", "ub_b_col")

    asm.label("ub_k_tmr")
    asm.op("DEC", "abs", BOSS_TMR); asm.op("BNE", "rel", "ub_b_col_j")
    asm.op("LDA", "imm", 62); asm.op("JSR", "abs", "SET_BOSS_TMR")
    asm.op("LDA", "imm", (-4) & 0xFF); asm.op("STA", "abs", BOSS_VY)  # Seismic leap!
    asm.op("JMP", "abs", "ub_b_col")

    asm.label("SET_BOSS_TMR")
    asm.op("STA", "zp", G_TMP1)
    asm.op("LDA", "abs", NEXT_DIFF); asm.op("ASL", "acc"); asm.op("ASL", "acc"); asm.op("STA", "zp", G_TMP0)
    asm.op("LDA", "zp", G_TMP1); asm.op("SEC"); asm.op("SBC", "zp", G_TMP0); asm.op("STA", "abs", BOSS_TMR)
    asm.op("RTS")

    # === STORM-WYVERN: Neural Swoop Amplitude (2x dive when NN_AIR>=10!) + Aimed Lightning Orb + Flash! ===
    asm.label("ub_wyv")
    asm.op("LDA", "zp", PL_FRAME); asm.op("LSR", "acc"); asm.op("LSR", "acc"); asm.op("AND", "imm", 15); asm.op("TAX")
    asm.op("LDA", "abx", "SINE16_LUT")
    asm.op("LDX", "abs", NN_AIR); asm.op("CPX", "imm", 10); asm.op("BCC", "rel", "ub_w_y")
    asm.op("ASL", "acc")  # Neural vertical stages amplify Wyvern swoop dive!
    asm.label("ub_w_y")
    asm.op("CLC"); asm.op("ADC", "abs", BOSS_BASEY); asm.op("STA", "abs", BOSS_Y)
    asm.op("LDA", "abs", BOSS_HP); asm.op("CMP", "imm", 1); asm.op("BEQ", "rel", "ub_w_mv")
    asm.op("LDA", "zp", PL_FRAME); asm.op("AND", "imm", 1); asm.op("BNE", "rel", "ub_w_tmr")
    asm.label("ub_w_mv")
    asm.op("LDA", "abs", BOSS_X); asm.op("CLC"); asm.op("ADC", "abs", BOSS_VX); asm.op("STA", "abs", BOSS_X)
    asm.op("CMP", "imm", 32); asm.op("BCC", "rel", "ub_w_flp")
    asm.op("CMP", "imm", 216); asm.op("BCC", "rel", "ub_w_tmr")
    asm.label("ub_w_flp")
    asm.op("LDA", "abs", BOSS_VX); asm.op("EOR", "imm", 0xFF); asm.op("CLC"); asm.op("ADC", "imm", 1); asm.op("STA", "abs", BOSS_VX)

    asm.label("ub_w_tmr")
    asm.op("DEC", "abs", BOSS_TMR); asm.op("BNE", "rel", "ub_b_col")
    asm.op("LDA", "imm", 54); asm.op("JSR", "abs", "SET_BOSS_TMR")
    asm.op("LDA", "imm", 4); asm.op("STA", "abs", FLASH_TMR)
    asm.op("JSR", "abs", "SFX_THUNDER")
    asm.op("LDA", "imm", 2); asm.op("STA", "abs", PROJ_ACT)
    asm.op("LDA", "abs", BOSS_X); asm.op("CLC"); asm.op("ADC", "imm", 8); asm.op("STA", "abs", PROJ_X)
    asm.op("LDA", "abs", BOSS_Y); asm.op("CLC"); asm.op("ADC", "imm", 12); asm.op("STA", "abs", PROJ_Y)
    asm.op("LDA", "zp", PL_X); asm.op("CMP", "abs", BOSS_X); asm.op("BCS", "rel", "ub_w_pr")
    asm.op("LDA", "imm", (-2) & 0xFF); asm.op("JMP", "abs", "ub_w_pvx")
    asm.label("ub_w_pr"); asm.op("LDA", "imm", 2)
    asm.label("ub_w_pvx"); asm.op("STA", "abs", PROJ_VX)

    # --- 2-HP Super-Enemy Collision & Stomp Battle ---
    asm.label("ub_b_col")
    asm.op("LDA", "abs", BOSS_HIT); asm.op("BNE", "rel", "ub_ret")
    asm.op("LDA", "zp", PL_X); asm.op("SEC"); asm.op("SBC", "abs", BOSS_X)
    asm.op("CLC"); asm.op("ADC", "imm", 12); asm.op("CMP", "imm", 33); asm.op("BCS", "rel", "ub_ret")
    asm.op("LDA", "zp", PL_Y); asm.op("SEC"); asm.op("SBC", "abs", BOSS_Y)
    asm.op("CLC"); asm.op("ADC", "imm", 13); asm.op("CMP", "imm", 27); asm.op("BCS", "rel", "ub_ret")
    asm.op("LDA", "zp", PL_VY); asm.op("BMI", "rel", "ub_hurt")
    asm.op("BNE", "rel", "ub_b_cy")
    asm.op("LDA", "zp", PL_GRND); asm.op("BNE", "rel", "ub_hurt")
    asm.label("ub_b_cy")
    asm.op("LDA", "zp", PL_Y); asm.op("CMP", "abs", BOSS_Y); asm.op("BCS", "rel", "ub_hurt")
    # Super Stomp Hit!
    asm.op("LDA", "imm", (-5) & 0xFF); asm.op("STA", "zp", PL_VY)
    asm.op("LDA", "imm", 0);  asm.op("STA", "zp", PL_GRND)
    asm.op("LDA", "imm", 24); asm.op("STA", "abs", BOSS_HIT)
    asm.op("LDA", "imm", 6);  asm.op("STA", "abs", SHAKE_TMR)
    asm.op("LDA", "imm", 4);  asm.op("STA", "abs", FLASH_TMR)
    asm.op("JSR", "abs", "SFX_THUNDER")
    asm.op("DEC", "abs", BOSS_HP); asm.op("BEQ", "rel", "ub_ko")
    asm.op("LDA", "imm", 2); asm.op("JSR", "abs", "ADD_SCORE_ONLY")  # +200 pts cracked armor!
    asm.op("RTS")
    asm.label("ub_ko")
    # Boss Defeated! +500 pts + victory coin popup + big shake!
    asm.op("LDA", "imm", 0);  asm.op("STA", "abs", PROJ_ACT)
    asm.op("LDA", "imm", 8);  asm.op("STA", "abs", SHAKE_TMR)
    asm.op("LDA", "abs", BOSS_X); asm.op("CLC"); asm.op("ADC", "imm", 8); asm.op("STA", "abs", POP_X)
    asm.op("LDA", "abs", BOSS_Y); asm.op("STA", "abs", POP_Y)
    asm.op("LDA", "imm", 20); asm.op("STA", "abs", POP_TMR)
    asm.op("LDA", "imm", 5);  asm.op("JSR", "abs", "ADD_SCORE_ONLY")
    asm.op("RTS")
    asm.label("ub_hurt")
    asm.op("JSR", "abs", "PLAYER_HURT")
    asm.label("ub_ret"); asm.op("RTS")

    # BUILD_ALL_OAM: Write all animated 16x16 sprites (Giovanni w/ H-flip, Shroom, Sky-Flapper, Coin Popup) to $0200!
    asm.label("BUILD_ALL_OAM")
    # --- Slots 0..3 ($0200..$020F): Orange Super Giovanni ---
    asm.op("LDA", "zp", PL_INV); asm.op("BEQ", "rel", "oam_g_vis")
    asm.op("LDA", "zp", PL_FRAME); asm.op("AND", "imm", 4); asm.op("BEQ", "rel", "oam_g_vis")
    asm.op("LDX", "imm", 0x00); asm.op("LDY", "imm", 4); asm.op("JSR", "abs", "HIDE_OAM_N")
    asm.op("JMP", "abs", "oam_en0")
    asm.label("oam_g_vis")
    # Select pose base tile: Jump=16, Idle=0, Run=RUN_POSE_LUT[(PL_ANIM>>2)&3]!
    asm.op("LDA", "zp", PL_GRND); asm.op("BNE", "rel", "oam_g_grnd")
    asm.op("LDA", "imm", 16); asm.op("JMP", "abs", "oam_g_pose")
    asm.label("oam_g_grnd")
    asm.op("LDA", "zp", PL_ANIM); asm.op("BEQ", "rel", "oam_g_pose")
    asm.op("LSR", "acc"); asm.op("LSR", "acc"); asm.op("AND", "imm", 3); asm.op("TAX")
    asm.op("LDA", "abx", "RUN_POSE_LUT")
    asm.label("oam_g_pose"); asm.op("STA", "zp", G_TMP0)  # base tile
    asm.op("LDA", "zp", PL_Y); asm.op("STA", "zp", G_TMP2)
    asm.op("LDA", "zp", PL_X); asm.op("STA", "zp", G_TMP3)
    asm.op("LDA", "imm", 0x00)
    asm.op("LDX", "abs", PL_POWER); asm.op("BEQ", "rel", "oam_g_dir")
    asm.op("LDX", "zp", PL_FRAME); asm.op("TXA"); asm.op("AND", "imm", 8); asm.op("BEQ", "rel", "oam_g_p0")
    asm.op("LDA", "imm", 0x03); asm.op("BNE", "rel", "oam_g_dir")
    asm.label("oam_g_p0"); asm.op("LDA", "imm", 0x00)
    asm.label("oam_g_dir")
    asm.op("LDX", "zp", PL_DIR); asm.op("BEQ", "rel", "oam_g_at")
    asm.op("ORA", "imm", 0x40)
    asm.label("oam_g_at"); asm.op("STA", "zp", G_TMP1)
    asm.op("LDX", "imm", 0x00); asm.op("JSR", "abs", "WRITE_OAM_2X2")
    asm.op("LDA", "zp", PL_DIR); asm.op("BEQ", "rel", "oam_en0")
    # Facing LEFT: swap columns TL<->TR & BL<->BR for crisp hardware H-flip!
    asm.op("LDX", "abs", 0x0201); asm.op("LDY", "abs", 0x0205)
    asm.op("STY", "abs", 0x0201); asm.op("STX", "abs", 0x0205)
    asm.op("LDX", "abs", 0x0209); asm.op("LDY", "abs", 0x020D)
    asm.op("STY", "abs", 0x0209); asm.op("STX", "abs", 0x020D)

    # --- Slots 4..7 ($0210..$021F): Patrol Shroom (SP Pal 1) ---
    asm.label("oam_en0")
    asm.op("LDA", "abs", EN0_STATE); asm.op("BNE", "rel", "oam_en0_vis")
    asm.op("LDX", "imm", 0x10); asm.op("LDY", "imm", 4); asm.op("JSR", "abs", "HIDE_OAM_N")
    asm.op("JMP", "abs", "oam_en1")
    asm.label("oam_en0_vis")
    asm.op("CMP", "imm", 2); asm.op("BCC", "rel", "oam_en0_w")
    asm.op("LDA", "imm", 28); asm.op("BNE", "rel", "oam_en0_p")
    asm.label("oam_en0_w")
    asm.op("LDA", "zp", PL_FRAME); asm.op("AND", "imm", 8); asm.op("BEQ", "rel", "oam_en0_w0")
    asm.op("LDA", "imm", 24); asm.op("BNE", "rel", "oam_en0_p")
    asm.label("oam_en0_w0"); asm.op("LDA", "imm", 20)
    asm.label("oam_en0_p"); asm.op("STA", "zp", G_TMP0)
    asm.op("LDA", "imm", 1); asm.op("STA", "zp", G_TMP1)
    asm.op("LDA", "abs", EN0_Y); asm.op("STA", "zp", G_TMP2)
    asm.op("LDA", "abs", EN0_X); asm.op("STA", "zp", G_TMP3)
    asm.op("LDX", "imm", 0x10); asm.op("JSR", "abs", "WRITE_OAM_2X2")

    # --- Slots 8..11 ($0220..$022F): Sky-Flapper (SP Pal 2) ---
    asm.label("oam_en1")
    asm.op("LDA", "abs", EN1_STATE); asm.op("BNE", "rel", "oam_en1_vis")
    asm.op("LDX", "imm", 0x20); asm.op("LDY", "imm", 4); asm.op("JSR", "abs", "HIDE_OAM_N")
    asm.op("JMP", "abs", "oam_pop")
    asm.label("oam_en1_vis")
    asm.op("LDA", "zp", PL_FRAME); asm.op("AND", "imm", 8); asm.op("BEQ", "rel", "oam_en1_f0")
    asm.op("LDA", "imm", 36); asm.op("BNE", "rel", "oam_en1_p")
    asm.label("oam_en1_f0"); asm.op("LDA", "imm", 32)
    asm.label("oam_en1_p"); asm.op("STA", "zp", G_TMP0)
    asm.op("LDA", "imm", 2); asm.op("STA", "zp", G_TMP1)
    asm.op("LDA", "abs", EN1_Y); asm.op("STA", "zp", G_TMP2)
    asm.op("LDA", "abs", EN1_X); asm.op("STA", "zp", G_TMP3)
    asm.op("LDX", "imm", 0x20); asm.op("JSR", "abs", "WRITE_OAM_2X2")

    # --- Slots 12..13 ($0230..$0237): Spinning Coin Popup (SP Pal 3) ---
    asm.label("oam_pop")
    asm.op("LDA", "abs", POP_TMR); asm.op("BNE", "rel", "oam_pop_vis")
    asm.op("LDA", "imm", 0xFF); asm.op("STA", "abs", 0x0230); asm.op("STA", "abs", 0x0234); asm.op("JMP", "abs", "oam_boss")
    asm.label("oam_pop_vis")
    asm.op("DEC", "abs", POP_TMR)
    asm.op("LDA", "abs", POP_Y); asm.op("CMP", "imm", 8); asm.op("BCC", "rel", "oam_pop_yok")
    asm.op("DEC", "abs", POP_Y); asm.op("DEC", "abs", POP_Y)
    asm.label("oam_pop_yok")
    asm.op("LDA", "abs", POP_Y); asm.op("STA", "abs", 0x0230)
    asm.op("CLC"); asm.op("ADC", "imm", 8); asm.op("STA", "abs", 0x0234)
    asm.op("LDA", "abs", POP_X); asm.op("STA", "abs", 0x0233); asm.op("STA", "abs", 0x0237)
    asm.op("LDA", "imm", 3); asm.op("STA", "abs", 0x0232); asm.op("STA", "abs", 0x0236)
    asm.op("LDA", "abs", POP_TMR); asm.op("AND", "imm", 4); asm.op("BEQ", "rel", "oam_pop_w")
    asm.op("LDA", "imm", 42); asm.op("STA", "abs", 0x0231)
    asm.op("LDA", "imm", 43); asm.op("STA", "abs", 0x0235); asm.op("JMP", "abs", "oam_boss")
    asm.label("oam_pop_w")
    asm.op("LDA", "imm", 40); asm.op("STA", "abs", 0x0231)
    asm.op("LDA", "imm", 41); asm.op("STA", "abs", 0x0235)

    # --- Slot 14 ($0238..$023B): Active 8x8 ?-Block Power-Up (Power Core=80 / 1-UP Core=81, 0 scanline overflow!) ---
    asm.label("oam_item")
    asm.op("LDA", "abs", ITEM_TYPE); asm.op("BNE", "rel", "oam_it_vis")
    asm.op("LDA", "imm", 0xFF); asm.op("STA", "abs", 0x0238); asm.op("JMP", "abs", "oam_boss")
    asm.label("oam_it_vis")
    asm.op("CMP", "imm", 2); asm.op("BEQ", "rel", "oam_it_1up")
    asm.op("LDA", "imm", 80); asm.op("LDY", "imm", 3); asm.op("BNE", "rel", "oam_it_wr")
    asm.label("oam_it_1up")
    asm.op("LDA", "imm", 81); asm.op("LDY", "imm", 2)
    asm.label("oam_it_wr")
    asm.op("STA", "abs", 0x0239); asm.op("STY", "abs", 0x023A)
    asm.op("LDA", "abs", ITEM_Y); asm.op("STA", "abs", 0x0238)
    asm.op("LDA", "abs", ITEM_X); asm.op("STA", "abs", 0x023B)

    # --- Slots 15..20 ($023C..$0253): 24x16 Pre-Rendered Super-Enemy (Mecha-King Shroom / Storm-Wyvern) ---
    asm.label("oam_boss")
    asm.op("LDA", "abs", BOSS_HP); asm.op("BEQ", "rel", "oam_b_hide")
    asm.op("LDA", "abs", BOSS_HIT); asm.op("BEQ", "rel", "oam_b_vis")
    asm.op("AND", "imm", 2); asm.op("BEQ", "rel", "oam_b_vis")
    asm.label("oam_b_hide")
    asm.op("LDX", "imm", 0x3C); asm.op("LDY", "imm", 6); asm.op("JSR", "abs", "HIDE_OAM_N")
    asm.op("JMP", "abs", "oam_proj")

    asm.label("oam_b_vis")
    # Choose base tile (King=48/54, Wyvern=60/66) & palette (enraged 1HP flashes Pal 3<->1 or 2<->3!)
    asm.op("LDA", "imm", 48); asm.op("LDY", "imm", 3)
    asm.op("LDX", "abs", BOSS_TYPE); asm.op("CPX", "imm", 2); asm.op("BNE", "rel", "oam_b_enr")
    asm.op("LDA", "imm", 60); asm.op("LDY", "imm", 2)
    asm.label("oam_b_enr")
    asm.op("STA", "zp", G_TMP0); asm.op("STY", "zp", G_TMP1)
    asm.op("LDA", "abs", BOSS_HP); asm.op("CMP", "imm", 1); asm.op("BNE", "rel", "oam_ba")
    asm.op("LDA", "zp", PL_FRAME); asm.op("AND", "imm", 4); asm.op("BEQ", "rel", "oam_ba")
    # King: pal 3 -> 1 (EOR 2); Wyvern: pal 2 -> 3 (EOR 1)
    asm.op("LDA", "zp", G_TMP1); asm.op("EOR", "imm", 1)
    asm.op("LDX", "abs", BOSS_TYPE); asm.op("CPX", "imm", 2); asm.op("BEQ", "rel", "oam_b_ep")
    asm.op("LDA", "imm", 1)
    asm.label("oam_b_ep"); asm.op("STA", "zp", G_TMP1)
    asm.label("oam_ba")
    asm.op("LDA", "zp", PL_FRAME); asm.op("AND", "imm", 8); asm.op("BEQ", "rel", "oam_b_wr")
    asm.op("LDA", "zp", G_TMP0); asm.op("CLC"); asm.op("ADC", "imm", 6); asm.op("STA", "zp", G_TMP0)
    asm.label("oam_b_wr")
    # Write 3x2 sprites cleanly into $023C..$0253 via compact loop (saves 42 B ROM!)
    asm.op("LDX", "imm", 0); asm.op("LDY", "imm", 0)
    asm.label("oam_b_lp")
    asm.op("LDA", "zp", G_TMP0); asm.op("STA", "abx", 0x023D); asm.op("INC", "zp", G_TMP0)
    asm.op("LDA", "zp", G_TMP1); asm.op("STA", "abx", 0x023E)
    asm.op("LDA", "abs", BOSS_Y); asm.op("CPY", "imm", 3); asm.op("BCC", "rel", "oam_b_y0")
    asm.op("CLC"); asm.op("ADC", "imm", 8)
    asm.label("oam_b_y0"); asm.op("STA", "abx", 0x023C)
    asm.op("LDA", "abs", BOSS_X); asm.op("CLC"); asm.op("ADC", "aby", "BOSS_X_OFF6")
    asm.op("STA", "abx", 0x023F)
    asm.op("INX"); asm.op("INX"); asm.op("INX"); asm.op("INX")
    asm.op("INY"); asm.op("CPY", "imm", 6); asm.op("BNE", "rel", "oam_b_lp")

    # --- Slot 21 ($0254..$0257): Animated Boss Projectile (Ember 72..73 / Lightning 74..75) ---
    asm.label("oam_proj")
    asm.op("LDA", "abs", PROJ_ACT); asm.op("BNE", "rel", "oam_p_vis")
    asm.op("LDA", "imm", 0xFF); asm.op("STA", "abs", 0x0254); asm.op("JMP", "abs", "oam_part")
    asm.label("oam_p_vis")
    asm.op("LDA", "abs", PROJ_Y); asm.op("STA", "abs", 0x0254)
    asm.op("LDA", "abs", PROJ_X); asm.op("STA", "abs", 0x0257)
    asm.op("LDA", "imm", 3);      asm.op("STA", "abs", 0x0256)
    asm.op("LDA", "abs", PROJ_ACT); asm.op("CMP", "imm", 2); asm.op("BEQ", "rel", "oam_p_lt")
    asm.op("LDA", "imm", 72); asm.op("JMP", "abs", "oam_p_an")
    asm.label("oam_p_lt"); asm.op("LDA", "imm", 74)
    asm.label("oam_p_an"); asm.op("STA", "zp", G_TMP0)
    asm.op("LDA", "zp", PL_FRAME); asm.op("LSR", "acc"); asm.op("LSR", "acc"); asm.op("AND", "imm", 1)
    asm.op("CLC"); asm.op("ADC", "zp", G_TMP0); asm.op("STA", "abs", 0x0255)

    # --- Slots 22..25 ($0258..$0267): 4 Real-Time 60-FPS Weather / Neural FX Particles (ZERO extra RAM!) ---
    asm.label("oam_part")
    asm.op("LDA", "abs", FX_TYPE); asm.op("BNE", "rel", "oam_pt_vis")
    asm.op("LDX", "imm", 0x58); asm.op("LDY", "imm", 4); asm.op("JMP", "abs", "HIDE_OAM_N")
    asm.label("HIDE_OAM_N")
    asm.op("LDA", "imm", 0xFF)
    asm.label("ho_lp"); asm.op("STA", "abx", 0x0200)
    asm.op("INX"); asm.op("INX"); asm.op("INX"); asm.op("INX")
    asm.op("DEY"); asm.op("BNE", "rel", "ho_lp"); asm.op("RTS")
    asm.label("WRITE_OAM_2X2")
    asm.op("LDA", "zp", G_TMP2); asm.op("STA", "abx", 0x0200); asm.op("STA", "abx", 0x0204)
    asm.op("CLC"); asm.op("ADC", "imm", 8); asm.op("STA", "abx", 0x0208); asm.op("STA", "abx", 0x020C)
    asm.op("LDA", "zp", G_TMP3); asm.op("STA", "abx", 0x0203); asm.op("STA", "abx", 0x020B)
    asm.op("CLC"); asm.op("ADC", "imm", 8); asm.op("STA", "abx", 0x0207); asm.op("STA", "abx", 0x020F)
    asm.op("LDA", "zp", G_TMP1)
    asm.op("STA", "abx", 0x0202); asm.op("STA", "abx", 0x0206); asm.op("STA", "abx", 0x020A); asm.op("STA", "abx", 0x020E)
    asm.op("LDA", "zp", G_TMP0); asm.op("STA", "abx", 0x0201); asm.op("CLC"); asm.op("ADC", "imm", 1)
    asm.op("STA", "abx", 0x0205); asm.op("ADC", "imm", 1); asm.op("STA", "abx", 0x0209)
    asm.op("ADC", "imm", 1); asm.op("STA", "abx", 0x020D); asm.op("RTS")
    asm.label("oam_pt_vis")
    # Pick tile from PART_TILE_LUT[FX_TYPE-1] (76=Ember, 77=Storm Bolt, 78=Neural Star; twinkles w/ 79!)
    asm.op("TAX"); asm.op("LDA", "abx", "PART_TILE_LUT"); asm.op("STA", "zp", G_TMP1)
    asm.op("LDY", "imm", 0)
    asm.label("oam_pt_lp")
    # Y = ((PL_FRAME * 2 + PART_Y_SEEDS[Y]) & $7F) + 24 (drifts upward on FX==1 Inferno, downward on Storm/Twilight!)
    asm.op("LDA", "zp", PL_FRAME); asm.op("ASL", "acc")
    asm.op("CLC"); asm.op("ADC", "aby", "PART_Y_SEEDS")
    asm.op("LDX", "abs", FX_TYPE); asm.op("CPX", "imm", 1); asm.op("BNE", "rel", "oam_pt_dn")
    asm.op("EOR", "imm", 0x7F)  # Rising embers!
    asm.label("oam_pt_dn")
    asm.op("AND", "imm", 0x7F); asm.op("CLC"); asm.op("ADC", "imm", 24); asm.op("STA", "zp", G_TMP0)
    asm.op("TYA"); asm.op("ASL", "acc"); asm.op("ASL", "acc"); asm.op("TAX")
    asm.op("LDA", "zp", G_TMP0); asm.op("STA", "abx", 0x0258)
    # X = PART_X_SEEDS[Y] +/- PL_FRAME (diagonal drift!)
    asm.op("LDA", "aby", "PART_X_SEEDS"); asm.op("SEC"); asm.op("SBC", "zp", PL_FRAME)
    asm.op("STA", "abx", 0x025B)
    asm.op("LDA", "imm", 3); asm.op("STA", "abx", 0x025A)
    asm.op("LDA", "zp", PL_FRAME); asm.op("LSR", "acc"); asm.op("LSR", "acc"); asm.op("LSR", "acc")
    asm.op("CLC"); asm.op("ADC", "aby", "PART_Y_SEEDS"); asm.op("AND", "imm", 3); asm.op("BNE", "rel", "oam_pt_t0")
    asm.op("LDA", "imm", 79); asm.op("JMP", "abs", "oam_pt_tw")
    asm.label("oam_pt_t0"); asm.op("LDA", "zp", G_TMP1)
    asm.label("oam_pt_tw"); asm.op("STA", "abx", 0x0259)
    asm.op("INY"); asm.op("CPY", "imm", 4); asm.op("BNE", "rel", "oam_pt_lp")
    asm.op("RTS")

    # ── 2D. Real NES 2A03 4-Channel Hardware Audio (Pulse 1 SFX + Pulse 2 Lead + Triangle Bass + Noise!) ──
    asm.label("PLAY_P1_SFX")
    asm.op("LDY", "imm", 0); asm.op("STY", "abs", SFX_TMR)
    asm.label("p1s_lp")
    asm.op("LDA", "abx", "SFX_P1_LUT"); asm.op("STA", "aby", 0x4000)
    asm.op("INX"); asm.op("INY"); asm.op("CPY", "imm", 4); asm.op("BNE", "rel", "p1s_lp")
    asm.op("RTS")

    asm.label("SFX_COIN")
    asm.op("LDX", "imm", 0); asm.op("JSR", "abs", "PLAY_P1_SFX")
    asm.op("LDA", "imm", 5); asm.op("STA", "abs", SFX_TMR)
    asm.op("LDA", "imm", 1); asm.op("STA", "abs", SFX_TYPE); asm.op("RTS")

    asm.label("SFX_STOMP")
    asm.op("LDX", "imm", 4); asm.op("JMP", "abs", "PLAY_P1_SFX")

    asm.label("SFX_HURT")
    asm.op("LDX", "imm", 8); asm.op("JMP", "abs", "PLAY_P1_SFX")

    asm.label("SFX_BLIP")
    asm.op("LDX", "imm", 12); asm.op("JMP", "abs", "PLAY_P1_SFX")

    # Authentic 2A03 4th-Channel Hardware Noise SFX ($400C..$400F: Thunder Clap / Boss Seismic Crash!)
    asm.label("SFX_THUNDER")
    asm.op("LDA", "imm", 0x0D); asm.op("STA", "abs", 0x400C)  # Envelope decay noise burst
    asm.op("LDA", "imm", 0x0A); asm.op("STA", "abs", 0x400E)  # Low rumbling thunder period
    asm.op("LDA", "imm", 0x60); asm.op("STA", "abs", 0x400F)  # Even length-counter index $60 (48 half-frames!)
    asm.op("RTS")

    asm.label("TICK_2A03_AUDIO")
    # Pulse 1 Coin 2nd note (E6 = $0054) 5 frames after B5!
    asm.op("LDA", "abs", SFX_TMR); asm.op("BEQ", "rel", "bgm_tick")
    asm.op("DEC", "abs", SFX_TMR); asm.op("BNE", "rel", "bgm_tick")
    asm.op("LDA", "abs", SFX_TYPE); asm.op("CMP", "imm", 1); asm.op("BNE", "rel", "bgm_tick")
    asm.op("LDX", "imm", 16); asm.op("JSR", "abs", "PLAY_P1_SFX")

    # Upbeat 32-step 1985 Overworld Chiptune (Pulse 2 Lead + Triangle Bass, 10 frames/step = 180 BPM; muted on GAME OVER!)
    asm.label("bgm_tick")
    asm.op("LDA", "abs", GAME_OVER); asm.op("BNE", "rel", "bgm_ret")
    asm.op("INC", "abs", BGM_TICK)
    asm.op("LDA", "abs", BGM_TICK); asm.op("CMP", "imm", 10); asm.op("BCC", "rel", "bgm_ret")
    asm.op("LDA", "imm", 0); asm.op("STA", "abs", BGM_TICK)
    asm.op("LDX", "abs", BGM_STEP)
    # Pulse 2 Lead
    asm.op("LDA", "abx", "BGM_LEAD_32"); asm.op("BEQ", "rel", "bgm_p2_rest")
    asm.op("TAY")
    asm.op("LDA", "imm", 0x83); asm.op("STA", "abs", 0x4004)  # 50% duty, crisp vol
    asm.op("LDA", "imm", 0x08); asm.op("STA", "abs", 0x4005)
    asm.op("LDA", "aby", "NOTE_LO"); asm.op("STA", "abs", 0x4006)
    asm.op("LDA", "aby", "NOTE_HI"); asm.op("ORA", "imm", 0x10); asm.op("STA", "abs", 0x4007)
    asm.op("JMP", "abs", "bgm_tri")
    asm.label("bgm_p2_rest")
    asm.op("LDA", "imm", 0x30); asm.op("STA", "abs", 0x4004)
    # Triangle Walking Bass
    asm.label("bgm_tri")
    asm.op("LDA", "abx", "BGM_BASS_32"); asm.op("BEQ", "rel", "bgm_t_rest")
    asm.op("TAY")
    asm.op("LDA", "imm", 0x0F); asm.op("STA", "abs", 0x4015)  # Ensure Triangle enabled before note load!
    asm.op("LDA", "imm", 0xC8); asm.op("STA", "abs", 0x4008)
    asm.op("LDA", "aby", "NOTE_LO"); asm.op("STA", "abs", 0x400A)
    asm.op("LDA", "aby", "NOTE_HI"); asm.op("ORA", "imm", 0x10); asm.op("STA", "abs", 0x400B)
    asm.op("JMP", "abs", "bgm_adv")
    asm.label("bgm_t_rest")
    asm.op("LDA", "imm", 0x0B); asm.op("STA", "abs", 0x4015)  # Clean hardware Triangle rest silence!
    asm.op("LDA", "imm", 0x00); asm.op("STA", "abs", 0x4008)
    asm.label("bgm_adv")
    asm.op("INX"); asm.op("TXA"); asm.op("AND", "imm", 31); asm.op("STA", "abs", BGM_STEP)
    asm.label("bgm_ret"); asm.op("RTS")

    # VBlank 2x2 Metatile PPU Patch (erases collected Coin -> Sky OR bonks '?' -> Used Block 40..43!)
    asm.label("APPLY_PPU_PATCH")
    asm.op("LDA", "abs", PPU_Q_ROW); asm.op("CLC"); asm.op("ADC", "imm", 1); asm.op("STA", "zp", G_TMP0)
    asm.op("LSR", "acc"); asm.op("LSR", "acc"); asm.op("ORA", "imm", 0x20); asm.op("STA", "zp", G_TMP1)  # PPU HI
    asm.op("LDA", "zp", G_TMP0); asm.op("AND", "imm", 3)
    asm.op("ASL", "acc"); asm.op("ASL", "acc"); asm.op("ASL", "acc"); asm.op("ASL", "acc"); asm.op("ASL", "acc"); asm.op("ASL", "acc")
    asm.op("STA", "zp", G_TMP2)
    asm.op("LDA", "abs", PPU_Q_COL); asm.op("ASL", "acc"); asm.op("ORA", "zp", G_TMP2); asm.op("STA", "zp", G_TMP2)  # PPU LO
    asm.op("BIT", "abs", 0x2002)
    asm.op("LDA", "zp", G_TMP1); asm.op("STA", "abs", 0x2006)
    asm.op("LDA", "zp", G_TMP2); asm.op("STA", "abs", 0x2006)
    asm.op("LDX", "abs", PPU_Q_TILE)
    asm.op("STX", "abs", 0x2007); asm.op("INX"); asm.op("STX", "abs", 0x2007)
    asm.op("LDA", "zp", G_TMP1); asm.op("STA", "abs", 0x2006)
    asm.op("LDA", "zp", G_TMP2); asm.op("ORA", "imm", 0x20); asm.op("STA", "abs", 0x2006)
    asm.op("INX"); asm.op("STX", "abs", 0x2007); asm.op("INX"); asm.op("STX", "abs", 0x2007)
    asm.op("LDA", "imm", 0); asm.op("STA", "abs", PPU_Q_CNT)
    asm.op("RTS")

    # Write 2 decimal digits (A = 0..99) directly to PPU $2007 (Sky HUD $70 or Plaque $F0!)
    asm.label("WRITE_DEC2")
    asm.op("LDY", "imm", 0x70); asm.op("BNE", "rel", "wd2_go")
    asm.label("WRITE_DEC2_PLQ")
    asm.op("LDY", "imm", 0xF0)
    asm.label("wd2_go")
    asm.op("STY", "zp", G_TMP0); asm.op("LDX", "imm", 0)
    asm.label("wd2_lp"); asm.op("CMP", "imm", 10); asm.op("BCC", "rel", "wd2_out")
    asm.op("SEC"); asm.op("SBC", "imm", 10); asm.op("INX"); asm.op("JMP", "abs", "wd2_lp")
    asm.label("wd2_out")
    asm.op("TAY"); asm.op("TXA"); asm.op("ORA", "zp", G_TMP0); asm.op("STA", "abs", 0x2007)
    asm.op("TYA"); asm.op("ORA", "zp", G_TMP0); asm.op("STA", "abs", 0x2007)
    asm.op("RTS")

    # DRAW_GO_VBL_STEP: Animated 9-frame VBlank riveted 1985 GAME OVER card (rows 8..15, cols 8..23 — 100% attr-aligned!)
    asm.label("DRAW_GO_VBL_STEP")
    asm.op("BIT", "abs", 0x2002)
    asm.op("LDA", "abs", GAME_OVER); asm.op("CMP", "imm", 1); asm.op("BNE", "rel", "dgo_row")
    # Step 1: Set 8 attribute bytes ($23D2..$23D5 & $23DA..$23DD) = $00 (Pal 0 Terracotta Signboard, 0 bleed!)
    asm.op("LDA", "imm", 0x23); asm.op("STA", "abs", 0x2006)
    asm.op("LDA", "imm", 0xD2); asm.op("STA", "abs", 0x2006)
    asm.op("LDX", "imm", 4); asm.op("LDA", "imm", 0)
    asm.label("dgo_a1"); asm.op("STA", "abs", 0x2007); asm.op("DEX"); asm.op("BNE", "rel", "dgo_a1")
    asm.op("LDA", "imm", 0x23); asm.op("STA", "abs", 0x2006)
    asm.op("LDA", "imm", 0xDA); asm.op("STA", "abs", 0x2006)
    asm.op("LDX", "imm", 4); asm.op("LDA", "imm", 0)
    asm.label("dgo_a2"); asm.op("STA", "abs", 0x2007); asm.op("DEX"); asm.op("BNE", "rel", "dgo_a2")
    asm.op("INC", "abs", GAME_OVER); asm.op("RTS")
    asm.label("dgo_row")
    asm.op("SEC"); asm.op("SBC", "imm", 2); asm.op("STA", "zp", G_TMP1)  # r = 0..7
    asm.op("ASL", "acc"); asm.op("ASL", "acc"); asm.op("ASL", "acc"); asm.op("ASL", "acc"); asm.op("ASL", "acc")
    asm.op("ORA", "imm", 0x08)
    asm.op("LDX", "imm", 0x21); asm.op("STX", "abs", 0x2006); asm.op("STA", "abs", 0x2006)
    asm.op("LDA", "zp", G_TMP1)
    asm.op("BNE", "rel", "dgo_n0")
    asm.op("LDA", "imm", 56); asm.op("LDX", "imm", 57); asm.op("LDY", "imm", 58); asm.op("JMP", "abs", "dgo_fill14")
    asm.label("dgo_n0"); asm.op("CMP", "imm", 7); asm.op("BNE", "rel", "dgo_n7")
    asm.op("LDA", "imm", 61); asm.op("LDX", "imm", 62); asm.op("LDY", "imm", 63); asm.op("JMP", "abs", "dgo_fill14")
    asm.label("dgo_n7"); asm.op("CMP", "imm", 2); asm.op("BNE", "rel", "dgo_n25")
    asm.op("LDA", "imm", 59); asm.op("LDX", "imm", 0xE0); asm.op("LDY", "imm", 60)
    asm.label("dgo_fill14")
    asm.op("STA", "abs", 0x2007); asm.op("LDA", "imm", 14); asm.op("STA", "zp", G_TMP0)
    asm.label("dgo_flp"); asm.op("STX", "abs", 0x2007); asm.op("DEC", "zp", G_TMP0); asm.op("BNE", "rel", "dgo_flp")
    asm.op("STY", "abs", 0x2007); asm.op("INC", "abs", GAME_OVER); asm.op("RTS")
    asm.label("dgo_n25")
    asm.op("LDA", "imm", 59); asm.op("STA", "abs", 0x2007)
    asm.op("LDA", "zp", G_TMP1); asm.op("CMP", "imm", 1); asm.op("BNE", "rel", "dgo_n1")
    asm.op("LDX", "imm", 0); asm.op("LDY", "imm", 14); asm.op("JSR", "abs", "DGO_PUT"); asm.op("JMP", "abs", "dgo_end")
    asm.label("dgo_n1"); asm.op("CMP", "imm", 6); asm.op("BNE", "rel", "dgo_n6")
    asm.op("LDX", "imm", 14); asm.op("LDY", "imm", 14); asm.op("JSR", "abs", "DGO_PUT"); asm.op("JMP", "abs", "dgo_end")
    asm.label("dgo_n6"); asm.op("CMP", "imm", 3); asm.op("BNE", "rel", "dgo_chk4")
    # Row 3: " SCORE " + SC_HI + SC_LO + "00 "
    asm.op("LDX", "imm", 28); asm.op("LDY", "imm", 7); asm.op("JSR", "abs", "DGO_PUT")
    asm.op("LDA", "abs", SC_HI); asm.op("JSR", "abs", "WRITE_DEC2_PLQ")
    asm.op("LDA", "abs", SC_LO); asm.op("JSR", "abs", "WRITE_DEC2_PLQ")
    asm.op("LDA", "imm", 0xF0); asm.op("STA", "abs", 0x2007); asm.op("STA", "abs", 0x2007)
    asm.op("LDA", "imm", 0xE0); asm.op("STA", "abs", 0x2007); asm.op("JMP", "abs", "dgo_end")
    asm.label("dgo_chk4"); asm.op("CMP", "imm", 4); asm.op("BNE", "rel", "dgo_r5")
    # Row 4: " TOP   " + HI_HI + HI_LO + "00 " (Authentic 1985 In-ROM Top Score!)
    asm.op("LDX", "imm", 44); asm.op("LDY", "imm", 7); asm.op("JSR", "abs", "DGO_PUT")
    asm.op("LDA", "abs", HI_HI); asm.op("JSR", "abs", "WRITE_DEC2_PLQ")
    asm.op("LDA", "abs", HI_LO); asm.op("JSR", "abs", "WRITE_DEC2_PLQ")
    asm.op("LDA", "imm", 0xF0); asm.op("STA", "abs", 0x2007); asm.op("STA", "abs", 0x2007)
    asm.op("LDA", "imm", 0xE0); asm.op("STA", "abs", 0x2007); asm.op("JMP", "abs", "dgo_end")
    asm.label("dgo_r5")
    # Row 5: " STG:" + STAGE_NUM + " CN:" + PL_COINS + " "
    asm.op("LDX", "imm", 35); asm.op("LDY", "imm", 5); asm.op("JSR", "abs", "DGO_PUT")
    asm.op("LDA", "abs", STAGE_NUM); asm.op("JSR", "abs", "WRITE_DEC2_PLQ")
    asm.op("LDX", "imm", 40); asm.op("LDY", "imm", 4); asm.op("JSR", "abs", "DGO_PUT")
    asm.op("LDA", "zp", PL_COINS); asm.op("JSR", "abs", "WRITE_DEC2_PLQ")
    asm.op("LDA", "imm", 0xE0); asm.op("STA", "abs", 0x2007)
    asm.label("dgo_end")
    asm.op("LDA", "imm", 60); asm.op("STA", "abs", 0x2007)
    asm.op("INC", "abs", GAME_OVER); asm.op("RTS")
    asm.label("DGO_PUT")
    asm.op("LDA", "abx", "GO_TXT_POOL"); asm.op("STA", "abs", 0x2007)
    asm.op("INX"); asm.op("DEY"); asm.op("BNE", "rel", "DGO_PUT"); asm.op("RTS")

    # PATCH_HUD_LIVE: Refresh SCORE ($2011..$2014), STAGE ($201D..$201E), MODE ($2026..$2027), COINS ($2031..$2032), LIVES ($203E)!
    asm.label("PATCH_HUD_LIVE")
    asm.op("BIT", "abs", 0x2002)
    asm.op("LDA", "imm", 0x20); asm.op("STA", "abs", 0x2006)
    asm.op("LDA", "imm", 0x11); asm.op("STA", "abs", 0x2006)
    asm.op("LDA", "abs", SC_HI); asm.op("JSR", "abs", "WRITE_DEC2")
    asm.op("LDA", "abs", SC_LO); asm.op("JSR", "abs", "WRITE_DEC2")
    asm.op("LDA", "imm", 0x20); asm.op("STA", "abs", 0x2006)
    asm.op("LDA", "imm", 0x1D); asm.op("STA", "abs", 0x2006)
    asm.op("LDA", "abs", STAGE_NUM); asm.op("JSR", "abs", "WRITE_DEC2")
    asm.op("LDA", "imm", 0x20); asm.op("STA", "abs", 0x2006)
    asm.op("LDA", "imm", 0x26); asm.op("STA", "abs", 0x2006)
    asm.op("LDA", "zp", GAME_MODE); asm.op("BNE", "rel", "ph_ai")
    asm.op("LDA", "imm", 0x40 + (ord("1") & 0x3F)); asm.op("STA", "abs", 0x2007)
    asm.op("LDA", "imm", 0x40 + (ord("P") & 0x3F)); asm.op("STA", "abs", 0x2007); asm.op("JMP", "abs", "ph_cn")
    asm.label("ph_ai")
    asm.op("LDA", "imm", 0x40 + (ord("A") & 0x3F)); asm.op("STA", "abs", 0x2007)
    asm.op("LDA", "imm", 0x40 + (ord("I") & 0x3F)); asm.op("STA", "abs", 0x2007)
    asm.label("ph_cn")
    asm.op("LDA", "imm", 0x20); asm.op("STA", "abs", 0x2006)
    asm.op("LDA", "imm", 0x2B); asm.op("STA", "abs", 0x2006)
    asm.op("LDA", "abs", GAME_OVER); asm.op("BNE", "rel", "ph_gover")
    asm.op("LDA", "abs", FX_TYPE); asm.op("BNE", "rel", "ph_boss")
    # Normal Overworld Stage: "COINS:XX" at $202B..$2032
    asm.op("LDX", "imm", 0)
    asm.label("ph_cl"); asm.op("LDA", "abx", "HUD_COINS_LBL"); asm.op("STA", "abs", 0x2007)
    asm.op("INX"); asm.op("CPX", "imm", 6); asm.op("BNE", "rel", "ph_cl")
    asm.op("LDA", "zp", PL_COINS); asm.op("JSR", "abs", "WRITE_DEC2")
    asm.op("JMP", "abs", "ph_lv")
    asm.label("ph_gover")
    # True 1985 GAME OVER: "GAMEOVER" at $202B..$2032 + "LIVES:0"!
    asm.op("LDX", "imm", 0)
    asm.label("ph_gl"); asm.op("LDA", "abx", "HUD_GAMEOVER_LBL"); asm.op("STA", "abs", 0x2007)
    asm.op("INX"); asm.op("CPX", "imm", 8); asm.op("BNE", "rel", "ph_gl")
    asm.op("JMP", "abs", "ph_lv")
    asm.label("ph_boss")
    # Super-Enemy Stage: "BOSS:2HP" / "BOSS:1HP" / "BOSS:KO!" at $202B..$2032!
    asm.op("LDX", "imm", 0)
    asm.label("ph_bl"); asm.op("LDA", "abx", "HUD_BOSS_LBL"); asm.op("STA", "abs", 0x2007)
    asm.op("INX"); asm.op("CPX", "imm", 5); asm.op("BNE", "rel", "ph_bl")
    asm.op("LDA", "abs", BOSS_HP); asm.op("BEQ", "rel", "ph_bko")
    asm.op("ORA", "imm", 0x70); asm.op("STA", "abs", 0x2007)
    asm.op("LDA", "imm", 0x40 + (ord("H") & 0x3F)); asm.op("STA", "abs", 0x2007)
    asm.op("LDA", "imm", 0x40 + (ord("P") & 0x3F)); asm.op("STA", "abs", 0x2007)
    asm.op("JMP", "abs", "ph_lv")
    asm.label("ph_bko")
    asm.op("LDA", "imm", 0x40 + (ord("K") & 0x3F)); asm.op("STA", "abs", 0x2007)
    asm.op("LDA", "imm", 0x40 + (ord("O") & 0x3F)); asm.op("STA", "abs", 0x2007)
    asm.op("LDA", "imm", 0x40 + (ord("!") & 0x3F)); asm.op("STA", "abs", 0x2007)
    asm.label("ph_lv")
    asm.op("LDA", "imm", 0x20); asm.op("STA", "abs", 0x2006)
    asm.op("LDA", "imm", 0x3E); asm.op("STA", "abs", 0x2006)
    asm.op("LDA", "zp", PL_LIVES); asm.op("ORA", "imm", 0x70); asm.op("STA", "abs", 0x2007)
    asm.op("LDA", "imm", 0); asm.op("STA", "abs", HUD_DIRTY)
    asm.op("RTS")

    # Shared Boot PPU RLE Uploader: PTR0_L/H -> (ppu_hi, ppu_lo, len_or_rle, data...; $00 ends; bit7=RLE!)
    asm.label("RUN_PPU_RLE")
    asm.label("t_cmd_lp")
    asm.op("LDY", "imm", 0); asm.op("LDA", "iny", PTR0_L); asm.op("BEQ", "rel", "t_cmd_done")
    asm.op("BIT", "abs", 0x2002)
    asm.op("STA", "abs", 0x2006)
    asm.op("INY"); asm.op("LDA", "iny", PTR0_L); asm.op("STA", "abs", 0x2006)
    asm.op("INY"); asm.op("LDA", "iny", PTR0_L); asm.op("BMI", "rel", "t_cmd_rle")
    asm.op("TAX"); asm.op("INY")
    asm.label("t_cmd_wr")
    asm.op("LDA", "iny", PTR0_L); asm.op("STA", "abs", 0x2007)
    asm.op("INY"); asm.op("DEX"); asm.op("BNE", "rel", "t_cmd_wr")
    asm.op("JMP", "abs", "t_cmd_adv")
    asm.label("t_cmd_rle")
    asm.op("AND", "imm", 0x7F); asm.op("TAX")
    asm.op("INY"); asm.op("LDA", "iny", PTR0_L); asm.op("INY")
    asm.label("t_rle_wr")
    asm.op("STA", "abs", 0x2007); asm.op("DEX"); asm.op("BNE", "rel", "t_rle_wr")
    asm.label("t_cmd_adv")
    asm.op("TYA"); asm.op("CLC"); asm.op("ADC", "zp", PTR0_L); asm.op("STA", "zp", PTR0_L)
    asm.op("BCC", "rel", "t_cmd_lp"); asm.op("INC", "zp", PTR0_H); asm.op("JMP", "abs", "t_cmd_lp")
    asm.label("t_cmd_done"); asm.op("RTS")

    # Write 2 uppercase hex chars (A = $00..$FF) directly to PPU $2007 (~32 cycles, 100% NMI-safe!)
    asm.label("WRITE_HEX2")
    asm.op("PHA")
    asm.op("LSR", "acc"); asm.op("LSR", "acc"); asm.op("LSR", "acc"); asm.op("LSR", "acc")
    asm.op("TAX"); asm.op("LDA", "abx", "HEX_TILES"); asm.op("STA", "abs", 0x2007)
    asm.op("PLA"); asm.op("AND", "imm", 0x0F)
    asm.op("TAX"); asm.op("LDA", "abx", "HEX_TILES"); asm.op("STA", "abs", 0x2007)
    asm.op("RTS")

    # Tiny helper: set PPU address $2600 + A (saves 40 B across PATCH_NN_OVL_LIVE!)
    asm.label("SET_PPU_26")
    asm.op("LDY", "imm", 0x26); asm.op("STY", "abs", 0x2006); asm.op("STA", "abs", 0x2006); asm.op("RTS")

    # PATCH_NN_OVL_LIVE: Round-robin 1 clean live schematic telemetry band/VBlank (<340 cyc) into Nametable 1!
    asm.label("PATCH_NN_OVL_LIVE")
    asm.op("BIT", "abs", 0x2002)
    asm.op("LDA", "zp", PL_FRAME); asm.op("AND", "imm", 3)
    asm.op("BEQ", "rel", "ovp_0")
    asm.op("CMP", "imm", 1); asm.op("BEQ", "rel", "ovp_1_j")
    asm.op("CMP", "imm", 2); asm.op("BEQ", "rel", "ovp_2_j")
    asm.op("JMP", "abs", "ovp_3")
    asm.label("ovp_1_j"); asm.op("JMP", "abs", "ovp_1")
    asm.label("ovp_2_j"); asm.op("JMP", "abs", "ovp_2")

    # Slot 0: Row 15 ($25E9..$25F4 = 12-seg glowing Progress Bar + $25F6..$25FC = FORGING/READY!)
    asm.label("ovp_0")
    asm.op("LDA", "imm", 0x25); asm.op("STA", "abs", 0x2006)
    asm.op("LDA", "imm", 0xE9); asm.op("STA", "abs", 0x2006)
    asm.op("LDX", "abs", NN_PHASE); asm.op("LDA", "abx", "OVL_BAR_LUT"); asm.op("STA", "zp", G_TMP0)
    asm.op("LDY", "imm", 0)
    asm.label("ovp0_bl")
    asm.op("LDA", "imm", 0x8B)
    asm.op("CPY", "zp", G_TMP0); asm.op("BCS", "rel", "ovp0_bw")
    asm.op("LDA", "imm", 0x8C)
    asm.label("ovp0_bw"); asm.op("STA", "abs", 0x2007)
    asm.op("INY"); asm.op("CPY", "imm", 12); asm.op("BNE", "rel", "ovp0_bl")
    asm.op("LDA", "imm", 0x25); asm.op("STA", "abs", 0x2006)
    asm.op("LDA", "imm", 0xF6); asm.op("STA", "abs", 0x2006)
    asm.op("LDX", "imm", 0); asm.op("LDA", "zp", NEXT_READY); asm.op("BEQ", "rel", "ovp0_st")
    asm.op("LDX", "imm", 7)
    asm.label("ovp0_st"); asm.op("LDY", "imm", 7)
    asm.label("ovp0_sl"); asm.op("LDA", "abx", "OVL_STATE_TXT"); asm.op("STA", "abs", 0x2007)
    asm.op("INX"); asm.op("DEY"); asm.op("BNE", "rel", "ovp0_sl")
    asm.op("RTS")

    # Slot 1: Row 16 ($2609..$2614 = 12-char plain-English live active neural layer description!)
    asm.label("ovp_1")
    asm.op("LDA", "imm", 0x09); asm.op("JSR", "abs", "SET_PPU_26")
    asm.op("LDA", "abs", NN_PHASE); asm.op("BEQ", "rel", "ovp1_z")
    asm.op("SEC"); asm.op("SBC", "imm", 1)
    asm.label("ovp1_z")
    # X = idx * 12 = (idx*4) + (idx*8)
    asm.op("ASL", "acc"); asm.op("ASL", "acc"); asm.op("STA", "zp", G_TMP0)
    asm.op("ASL", "acc"); asm.op("CLC"); asm.op("ADC", "zp", G_TMP0); asm.op("TAX")
    asm.op("LDY", "imm", 12)
    asm.label("ovp1_lp"); asm.op("LDA", "abx", "OVL_STEP_TXT"); asm.op("STA", "abs", 0x2007)
    asm.op("INX"); asm.op("DEY"); asm.op("BNE", "rel", "ovp1_lp")
    asm.op("RTS")

    # Slot 2: Row 19 (STG:$266A, DIFF:$2672, MODE:$267A) + Row 20 (BOSS:$268A, FX:$2694)
    asm.label("ovp_2")
    asm.op("LDA", "imm", 0x6A); asm.op("JSR", "abs", "SET_PPU_26")
    asm.op("LDA", "abs", STAGE_NUM); asm.op("JSR", "abs", "WRITE_DEC2")
    asm.op("LDA", "imm", 0x72); asm.op("JSR", "abs", "SET_PPU_26")
    asm.op("LDA", "abs", NEXT_DIFF); asm.op("JSR", "abs", "WRITE_DEC2")
    asm.op("LDA", "imm", 0x7A); asm.op("JSR", "abs", "SET_PPU_26")
    asm.op("LDA", "zp", GAME_MODE); asm.op("BNE", "rel", "ovp2_ai")
    asm.op("LDA", "imm", 0x40 + (ord("1") & 0x3F)); asm.op("STA", "abs", 0x2007)
    asm.op("LDA", "imm", 0x40 + (ord("P") & 0x3F)); asm.op("STA", "abs", 0x2007); asm.op("JMP", "abs", "ovp2_b")
    asm.label("ovp2_ai")
    asm.op("LDA", "imm", 0x40 + (ord("A") & 0x3F)); asm.op("STA", "abs", 0x2007)
    asm.op("LDA", "imm", 0x40 + (ord("I") & 0x3F)); asm.op("STA", "abs", 0x2007)
    asm.label("ovp2_b")
    asm.op("LDA", "imm", 0x8A); asm.op("JSR", "abs", "SET_PPU_26")
    asm.op("LDA", "abs", BOSS_TYPE); asm.op("ASL", "acc"); asm.op("STA", "zp", G_TMP0)
    asm.op("ASL", "acc"); asm.op("CLC"); asm.op("ADC", "zp", G_TMP0); asm.op("TAX")
    asm.op("LDY", "imm", 6)
    asm.label("ovp2_bl"); asm.op("LDA", "abx", "OVL_BOSS_TXT"); asm.op("STA", "abs", 0x2007)
    asm.op("INX"); asm.op("DEY"); asm.op("BNE", "rel", "ovp2_bl")
    asm.op("LDA", "imm", 0x94); asm.op("JSR", "abs", "SET_PPU_26")
    asm.op("LDA", "abs", FX_TYPE); asm.op("ASL", "acc"); asm.op("STA", "zp", G_TMP0)
    asm.op("ASL", "acc"); asm.op("CLC"); asm.op("ADC", "zp", G_TMP0); asm.op("TAX")
    asm.op("LDY", "imm", 6)
    asm.label("ovp2_fl"); asm.op("LDA", "abx", "OVL_FX_TXT"); asm.op("STA", "abs", 0x2007)
    asm.op("INX"); asm.op("DEY"); asm.op("BNE", "rel", "ovp2_fl")
    asm.op("RTS")

    # Slot 3: Row 21 (SEED:$26AA = 6 live hex bytes of LIVE_Z, Swiss-grid aligned at col 10!)
    asm.label("ovp_3")
    asm.op("LDA", "imm", 0xAA); asm.op("JSR", "abs", "SET_PPU_26")
    asm.op("LDY", "imm", 0)
    asm.label("ovp3_zl")
    asm.op("LDA", "aby", LIVE_Z); asm.op("JSR", "abs", "WRITE_HEX2")
    asm.op("LDA", "imm", 0x60); asm.op("STA", "abs", 0x2007)
    asm.op("INY"); asm.op("CPY", "imm", 6); asm.op("BNE", "rel", "ovp3_zl")
    asm.op("RTS")

    # BUILD_NN_OVL_OAM: Hide all game sprites cleanly, pulse glowing golden node cursor (75% duty) around S-curve graph!
    asm.label("BUILD_NN_OVL_OAM")
    asm.op("LDX", "imm", 0x04); asm.op("LDY", "imm", 63); asm.op("JSR", "abs", "HIDE_OAM_N")
    asm.op("LDA", "abs", NN_PHASE); asm.op("BEQ", "rel", "bno_hide_p")
    asm.op("LDA", "zp", PL_FRAME); asm.op("AND", "imm", 0x18); asm.op("CMP", "imm", 0x18); asm.op("BEQ", "rel", "bno_hide_p")
    asm.op("LDX", "abs", NN_PHASE)
    asm.op("LDA", "abx", "OVL_PTR_Y"); asm.op("STA", "abs", 0x0200)
    asm.op("LDA", "imm", 44);          asm.op("STA", "abs", 0x0201)
    asm.op("LDA", "imm", 3);           asm.op("STA", "abs", 0x0202)
    asm.op("LDA", "abx", "OVL_PTR_X"); asm.op("STA", "abs", 0x0203)
    asm.op("RTS")
    asm.label("bno_hide_p")
    asm.op("LDA", "imm", 0xFF); asm.op("STA", "abs", 0x0200); asm.op("RTS")

    # ── 3. Core 6502 Helpers ──────────────────────────────────────────────────
    asm.label("CALL_VEC"); asm.op("JMP", "ind", JMP_L)
    asm.label("WAIT_NMI")
    asm.op("LDA", "zp", NMI_CNT)
    asm.label("wn_lp"); asm.op("CMP", "zp", NMI_CNT); asm.op("BEQ", "rel", "wn_lp")
    asm.op("RTS")

    asm.label("LFSR_NEXT")
    asm.op("LSR", "zp", LFSR_H); asm.op("ROR", "zp", LFSR_L)
    asm.op("BCC", "rel", "lfsr_nc")
    asm.op("LDA", "zp", LFSR_H); asm.op("EOR", "imm", 0xB4); asm.op("STA", "zp", LFSR_H)
    asm.label("lfsr_nc"); asm.op("LDA", "zp", LFSR_L); asm.op("RTS")

    # H8/H9/H11: Fast specialized RELU_SH per exact shift value called in this ROM (sh=3/4/5 avoid 16-bit ROR loops!)
    needed_sh = {sh_fc0, sh_d0} if is_unrom else {sh_fc0, sh_fc1, sh_d0}
    for sh_i in sorted(needed_sh):
        asm.label(f"RELU_SH_{sh_i}")
        if sh_i in (3, 4, 5):
            asm.op("STA", "zp", TMP0); asm.op("LDA", "zp", ACC_HI)
            _emit_fast_relu_shift(asm, sh_i, f"rs{sh_i}_z", f"rs{sh_i}_c", f"rs{sh_i}_s", is_subroutine=True)
            asm.op("RTS")
        else:
            asm.op("BIT", "zp", ACC_HI); asm.op("BMI", "rel", f"rs{sh_i}_z")
            for _ in range(sh_i):
                asm.op("LSR", "zp", ACC_HI); asm.op("ROR", "acc")
            asm.op("LDX", "zp", ACC_HI); asm.op("BNE", "rel", f"rs{sh_i}_c")
            asm.op("CMP", "imm", 32); asm.op("BCS", "rel", f"rs{sh_i}_c")
            asm.op("RTS")
            asm.label(f"rs{sh_i}_c"); asm.op("LDA", "imm", 31); asm.op("RTS")
            asm.label(f"rs{sh_i}_z"); asm.op("LDA", "imm", 0);  asm.op("RTS")

    if not is_unrom:
        # Compact 1-byte sparse dot loop (hot interior D0 taps) + 2-bit ternary dot loop (FC1 + 4 cold corner D0 taps)!
        asm.label("SPARSE_DOT_PTR0")
        asm.op("LDY", "imm", 0); asm.op("CLC")
        asm.label("sd_pos")
        asm.op("LDA", "iny", PTR0_L); asm.op("BMI", "rel", "sd_pos_end")
        asm.op("TAX"); asm.op("INY")
        asm.op("LDA", "zpx", ACT_ZP); asm.op("ADC", "zp", ACC_LO); asm.op("STA", "zp", ACC_LO)
        asm.op("BCC", "rel", "sd_pos"); asm.op("INC", "zp", ACC_HI); asm.op("CLC"); asm.op("JMP", "abs", "sd_pos")
        asm.label("sd_pos_end"); asm.op("INY"); asm.op("SEC")
        asm.label("sd_neg")
        asm.op("LDA", "iny", PTR0_L); asm.op("BMI", "rel", "sd_neg_end")
        asm.op("TAX"); asm.op("INY")
        asm.op("LDA", "zp", ACC_LO); asm.op("SBC", "zpx", ACT_ZP); asm.op("STA", "zp", ACC_LO)
        asm.op("BCS", "rel", "sd_neg"); asm.op("DEC", "zp", ACC_HI); asm.op("SEC"); asm.op("JMP", "abs", "sd_neg")
        asm.label("sd_neg_end"); asm.op("INY")
        asm.op("TYA"); asm.op("CLC"); asm.op("ADC", "zp", PTR0_L); asm.op("STA", "zp", PTR0_L)
        asm.op("BCC", "rel", "sd_ret"); asm.op("INC", "zp", PTR0_H)
        asm.label("sd_ret"); asm.op("RTS")

        # Unrolled 4-pair 2-bit ternary dot with fast zero-byte skip (~95k-110k cycles saved on NROM!)
        asm.label("DOT_2BIT_32")
        asm.op("LDX", "imm", 0); asm.op("LDY", "imm", 0)
        asm.label("d2b_b_lp")
        asm.op("LDA", "iny", PTR0_L); asm.op("BNE", "rel", "d2b_nz")
        asm.op("JMP", "abs", "d2b_kdone")
        asm.label("d2b_nz")
        asm.op("STA", "zp", TMP1)
        for k, mask, neg_v in ((0, 0x03, 0x02), (1, 0x0C, 0x08), (2, 0x30, 0x20), (3, 0xC0, 0x80)):
            nxt = f"d2b_k{k+1}" if k < 3 else "d2b_kdone"
            sub_l = f"d2b_s{k}"
            if k > 0:
                asm.label(f"d2b_k{k}")
                asm.op("LDA", "zp", TMP1)
            asm.op("AND", "imm", mask); asm.op("BEQ", "rel", nxt)
            if k == 3:
                asm.op("BMI", "rel", sub_l)
            else:
                asm.op("CMP", "imm", neg_v); asm.op("BEQ", "rel", sub_l)
            asm.op("LDA", "zp", ACC_LO); asm.op("CLC"); asm.op("ADC", "zpx", ACT_ZP + k); asm.op("STA", "zp", ACC_LO)
            asm.op("BCC", "rel", nxt); asm.op("INC", "zp", ACC_HI); asm.op("JMP", "abs", nxt)
            asm.label(sub_l)
            asm.op("LDA", "zp", ACC_LO); asm.op("SEC"); asm.op("SBC", "zpx", ACT_ZP + k); asm.op("STA", "zp", ACC_LO)
            asm.op("BCS", "rel", nxt); asm.op("DEC", "zp", ACC_HI)
        asm.label("d2b_kdone")
        asm.op("INX"); asm.op("INX"); asm.op("INX"); asm.op("INX")
        asm.op("INY"); asm.op("CPY", "imm", 8); asm.op("BEQ", "rel", "d2b_done")
        asm.op("JMP", "abs", "d2b_b_lp")
        asm.label("d2b_done")
        asm.op("LDA", "zp", PTR0_L); asm.op("CLC"); asm.op("ADC", "imm", 8); asm.op("STA", "zp", PTR0_L)
        asm.op("BCC", "rel", "d2b_ret"); asm.op("INC", "zp", PTR0_H)
        asm.label("d2b_ret"); asm.op("RTS")

    # ── 4. LAYER 1: FC0 (H10: Flat contiguous 2-bit Z/E/D arrays — deletes 192 B pointer tables!) ──
    asm.label("RUN_FC0")
    # Precompute ACT_ZP[i] = EDGE_BASE[4+i]*7 + (i>>2) for i=0..27 ONCE per screen!
    asm.op("LDX", "imm", 27)
    asm.label("fc0_prep_e")
    asm.op("LDY", "zpx", EDGE_BASE + 4); asm.op("LDA", "aby", "MUL7_LUT"); asm.op("STA", "zp", TMP0)
    asm.op("TXA"); asm.op("LSR", "acc"); asm.op("LSR", "acc"); asm.op("CLC"); asm.op("ADC", "zp", TMP0)
    asm.op("STA", "zpx", ACT_ZP)
    asm.op("DEX"); asm.op("BPL", "rel", "fc0_prep_e")

    asm.lda_lo("W_FC0_E_ALL"); asm.op("STA", "zp", PTR0_L)
    asm.lda_hi("W_FC0_E_ALL"); asm.op("STA", "zp", PTR0_H)
    asm.op("LDA", "imm", 0); asm.op("STA", "zp", OC)
    asm.label("fc0_oc_loop")
    asm.op("LDA", "imm", 0x80); asm.op("STA", "zp", TMP2)  # Biased signed sum in [56..200], NEVER 0!

    if is_unrom:
        asm.op("LDX", "zp", OC)
        asm.op("LDA", "abx", "FC0_ZD_LO"); asm.op("STA", "zp", JMP_L)
        asm.op("LDA", "abx", "FC0_ZD_HI"); asm.op("STA", "zp", JMP_H)
        asm.op("JSR", "abs", "CALL_VEC")
    else:
        # Flat 2-bit W_FC0_Z_ALL (4 bytes/oc -> skip all-zero bytes fast!)
        asm.op("LDA", "zp", OC); asm.op("ASL", "acc"); asm.op("ASL", "acc"); asm.op("TAY")
        asm.op("LDX", "imm", 0)
        asm.label("fc0_z_loop")
        asm.op("LDA", "aby", "W_FC0_Z_ALL"); asm.op("BEQ", "rel", "fc0_zn"); asm.op("STA", "zp", TMP1)
        for k, mask, neg_val in ((0, 0x03, 0x02), (1, 0x0C, 0x08), (2, 0x30, 0x20), (3, 0xC0, 0x80)):
            nxt = f"fc0_z{k+1}" if k < 3 else "fc0_zn"
            dec_l = f"fc0_z{k}_m"
            if k > 0:
                asm.label(f"fc0_z{k}")
            asm.op("LDA", "zp", TMP1); asm.op("AND", "imm", mask); asm.op("BEQ", "rel", nxt)
            if k == 3:
                asm.op("BMI", "rel", dec_l)
            else:
                asm.op("CMP", "imm", neg_val); asm.op("BEQ", "rel", dec_l)
            asm.op("LDA", "zp", TMP2); asm.op("CLC"); asm.op("ADC", "zpx", Z_BASE + k); asm.op("STA", "zp", TMP2)
            asm.op("BNE", "rel", nxt)
            asm.label(dec_l)
            asm.op("LDA", "zp", TMP2); asm.op("SEC"); asm.op("SBC", "zpx", Z_BASE + k); asm.op("STA", "zp", TMP2)
        asm.label("fc0_zn")
        asm.op("TXA"); asm.op("CLC"); asm.op("ADC", "imm", 4); asm.op("TAX")
        asm.op("INY"); asm.op("CPX", "imm", 16); asm.op("BNE", "rel", "fc0_z_loop")

    # Flat 2-bit W_FC0_E_ALL over 7 groups (PTR0 advances +70 per oc!)
    asm.op("LDX", "imm", 0)
    asm.label("fc0_e_loop")
    for k, mask, neg_val in ((0, 0x03, 0x02), (1, 0x0C, 0x08), (2, 0x30, 0x20), (3, 0xC0, 0x80)):
        nxt = f"fc0_e{k+1}" if k < 3 else "fc0_en"
        dec_l = f"fc0_e{k}_m"
        if k > 0:
            asm.label(f"fc0_e{k}")
        asm.op("LDY", "zpx", ACT_ZP + k)
        asm.op("LDA", "iny", PTR0_L)
        asm.op("AND", "imm", mask); asm.op("BEQ", "rel", nxt)
        if k == 3:
            asm.op("BMI", "rel", dec_l)
        else:
            asm.op("CMP", "imm", neg_val); asm.op("BEQ", "rel", dec_l)
        asm.op("INC", "zp", TMP2); asm.op("BNE", "rel", nxt)
        asm.label(dec_l); asm.op("DEC", "zp", TMP2)
    asm.label("fc0_en")
    asm.op("TXA"); asm.op("CLC"); asm.op("ADC", "imm", 4); asm.op("TAX")
    asm.op("CPX", "imm", 28); asm.op("BNE", "rel", "fc0_e_loop")
    asm.op("LDA", "zp", PTR0_L); asm.op("CLC"); asm.op("ADC", "imm", 70); asm.op("STA", "zp", PTR0_L)
    asm.op("BCC", "rel", "fc0_ep_nc"); asm.op("INC", "zp", PTR0_H)
    asm.label("fc0_ep_nc")

    if not is_unrom:
        # Flat 2-bit W_FC0_D_ALL (2 bytes/oc -> direct LDA aby, 4 cyc!)
        asm.op("LDA", "zp", OC); asm.op("ASL", "acc"); asm.op("TAY")
        asm.op("LDX", "imm", 0)
        asm.label("fc0_d_loop")
        asm.op("LDA", "aby", "W_FC0_D_ALL"); asm.op("STA", "zp", TMP1)
        for k, mask, neg_val in ((0, 0x03, 0x02), (1, 0x0C, 0x08), (2, 0x30, 0x20), (3, 0xC0, 0x80)):
            nxt = f"fc0_dn{k}"
            dec_l = f"fc0_d{k}_m"
            asm.op("CPX", "zp", DIFF_LVL); asm.op("BCS", "rel", "fc0_d_done")
            asm.op("LDA", "zp", TMP1); asm.op("AND", "imm", mask); asm.op("BEQ", "rel", nxt)
            if k == 3:
                asm.op("BMI", "rel", dec_l)
            else:
                asm.op("CMP", "imm", neg_val); asm.op("BEQ", "rel", dec_l)
            asm.op("INC", "zp", TMP2); asm.op("BNE", "rel", nxt)
            asm.label(dec_l); asm.op("DEC", "zp", TMP2)
            asm.label(nxt); asm.op("INX")
        asm.op("INY"); asm.op("CPX", "imm", 8); asm.op("BNE", "rel", "fc0_d_loop")
        asm.label("fc0_d_done")

    # Convert biased TMP2 -> exact signed 8-bit delta, add to 16-bit B_FC0[OC], pass ACC_LO in A!
    asm.op("LDX", "zp", OC)
    asm.op("LDA", "zp", TMP2); asm.op("EOR", "imm", 0x80); asm.op("STA", "zp", TMP0)
    asm.op("CLC"); asm.op("ADC", "abx", "B_FC0_LO"); asm.op("TAY")
    asm.op("LDA", "imm", 0x00); asm.op("BIT", "zp", TMP0); asm.op("BPL", "rel", "fc0_bh")
    asm.op("LDA", "imm", 0xFF)
    asm.label("fc0_bh")
    asm.op("ADC", "abx", "B_FC0_HI"); asm.op("STA", "zp", ACC_HI)
    asm.op("TYA")
    asm.op("JSR", "abs", f"RELU_SH_{sh_fc0}")
    asm.op("LDX", "zp", OC); asm.op("STA", "abx", BUF_A)
    asm.op("INC", "zp", OC); asm.op("LDA", "zp", OC); asm.op("CMP", "imm", 32)
    asm.op("BEQ", "rel", "fc0_oc_done"); asm.op("JMP", "abs", "fc0_oc_loop")
    asm.label("fc0_oc_done"); asm.op("RTS")

    # ── 5. LAYER 2: FC1 (32 -> 128 NHWC -> BUF_B[$0480..$04FF]) ───────────────
    asm.label("RUN_FC1")
    asm.op("LDX", "imm", 31)
    asm.label("fc1_cp"); asm.op("LDA", "abx", BUF_A); asm.op("STA", "zpx", ACT_ZP); asm.op("DEX"); asm.op("BPL", "rel", "fc1_cp")
    if is_unrom:
        asm.op("JMP", "abs", "FC1_UNROLLED_FN")
    else:
        asm.lda_lo("W_FC1_2BIT"); asm.op("STA", "zp", PTR0_L)
        asm.lda_hi("W_FC1_2BIT"); asm.op("STA", "zp", PTR0_H)
        asm.op("LDA", "imm", 0); asm.op("STA", "zp", OC)
        asm.label("fc1_loop")
        asm.op("LDX", "zp", OC)
        asm.op("LDA", "abx", "B_FC1_LO"); asm.op("STA", "zp", ACC_LO)
        asm.op("LDA", "abx", "B_FC1_HI"); asm.op("STA", "zp", ACC_HI)
        asm.op("JSR", "abs", "DOT_2BIT_32")
        asm.op("LDA", "zp", ACC_LO)
        asm.op("JSR", "abs", f"RELU_SH_{sh_fc1}")
        asm.op("LDX", "zp", OC); asm.op("STA", "abx", BUF_B)
        asm.op("INC", "zp", OC); asm.op("LDA", "zp", OC); asm.op("CMP", "imm", 128); asm.op("BNE", "rel", "fc1_loop")
        asm.op("RTS")

    # ── 6. LAYER 3: D0 (2x2x32 -> 4x4x24 NHWC -> BUF_A[$0300..$047F]) ─────────
    # H9: Sparse-skipped 16-tap D0 wins over 4-tap parity on 2x2->4x4 (75% border OOB taps skipped!).
    # Unrolled 32-byte copy on UNROM saves ~5.8k cyc!
    asm.label("RUN_D0")
    asm.op("LDA", "imm", BUF_A & 0xFF); asm.op("STA", "zp", PTR2_L)
    asm.op("LDA", "imm", BUF_A >> 8);   asm.op("STA", "zp", PTR2_H)
    asm.op("LDA", "imm", 0); asm.op("STA", "zp", OY)
    asm.label("d0_oy"); asm.op("LDA", "imm", 0); asm.op("STA", "zp", OX)
    asm.label("d0_ox")
    asm.op("LDX", "imm", 23)
    asm.label("d0_init_b")
    asm.op("LDA", "abx", "B_D0_LO"); asm.op("STA", "zpx", TMP_ACC_LO)
    asm.op("LDA", "abx", "B_D0_HI"); asm.op("STA", "zpx", TMP_ACC_HI)
    asm.op("DEX"); asm.op("BPL", "rel", "d0_init_b")

    asm.op("LDA", "zp", OY); asm.op("ASL", "acc"); asm.op("ASL", "acc"); asm.op("ORA", "zp", OX); asm.op("TAX")
    asm.op("LDA", "abx", "D0_PLAN_OFF"); asm.op("STA", "zp", TMP2)
    asm.label("d0_tap_loop")
    asm.op("LDX", "zp", TMP2); asm.op("LDA", "abx", "D0_PLAN_DATA")
    asm.op("BPL", "rel", "d0_tap_go"); asm.op("JMP", "abs", "d0_taps_done")
    asm.label("d0_tap_go")
    asm.op("TAY")
    asm.op("LDA", "aby", "D0_IN_LO"); asm.op("STA", "zp", PTR1_L)
    asm.op("LDA", "aby", "D0_IN_HI"); asm.op("STA", "zp", PTR1_H)
    if is_unrom:
        asm.op("LDY", "imm", 0)
        for k in range(32):
            asm.op("LDA", "iny", PTR1_L); asm.op("STA", "zp", ACT_ZP + k)
            if k < 31: asm.op("INY")
    else:
        asm.op("LDY", "imm", 31)
        asm.label("d0_cp"); asm.op("LDA", "iny", PTR1_L); asm.op("STA", "aby", ACT_ZP); asm.op("DEY"); asm.op("BPL", "rel", "d0_cp")

    asm.op("INC", "zp", TMP2); asm.op("LDX", "zp", TMP2); asm.op("LDA", "abx", "D0_PLAN_DATA")
    asm.op("INC", "zp", TMP2); asm.op("TAX")

    if d0_unrolled:
        if is_unrom:
            asm.op("LDY", "abx", "D0_FN_BANK")
            asm.op("LDA", "aby", "UNROM_BANK_LUT")
            asm.op("STA", "aby", "UNROM_BANK_LUT")
        asm.op("LDA", "abx", "D0_FN_LO"); asm.op("STA", "zp", JMP_L)
        asm.op("LDA", "abx", "D0_FN_HI"); asm.op("STA", "zp", JMP_H)
        asm.op("JSR", "abs", "CALL_VEC")
    else:
        if d0_hybrid:
            # H3/H7: Hybrid D0 on NROM-40K — unrolled 3-cycle ADC for Knapsack hot taps, compact sparse stream for cold taps!
            asm.op("LDA", "abx", "D0_FN_HI"); asm.op("BEQ", "rel", "d0_use_sparse")
            asm.op("STA", "zp", JMP_H)
            asm.op("LDA", "abx", "D0_FN_LO"); asm.op("STA", "zp", JMP_L)
            asm.op("JSR", "abs", "CALL_VEC")
            asm.op("JMP", "abs", "d0_tap_loop")
            asm.label("d0_use_sparse")
        asm.op("LDA", "abx", "D0_STR_LO"); asm.op("STA", "zp", PTR0_L)
        asm.op("LDA", "abx", "D0_STR_HI"); asm.op("STA", "zp", PTR0_H)
        asm.op("LDA", "abx", "D0_IS_2BIT"); asm.op("STA", "zp", JMP_L)  # 0=fast sparse, 1=2-bit cold corner tap!
        asm.op("LDA", "imm", 0); asm.op("STA", "zp", OC)
        asm.label("d0_oc_loop")
        asm.op("LDX", "zp", OC)
        asm.op("LDA", "zpx", TMP_ACC_LO); asm.op("STA", "zp", ACC_LO)
        asm.op("LDA", "zpx", TMP_ACC_HI); asm.op("STA", "zp", ACC_HI)
        asm.op("LDA", "zp", JMP_L); asm.op("BNE", "rel", "d0_call_2b")
        asm.op("JSR", "abs", "SPARSE_DOT_PTR0"); asm.op("JMP", "abs", "d0_call_dn")
        asm.label("d0_call_2b")
        asm.op("JSR", "abs", "DOT_2BIT_32")
        asm.label("d0_call_dn")
        asm.op("LDX", "zp", OC)
        asm.op("LDA", "zp", ACC_LO); asm.op("STA", "zpx", TMP_ACC_LO)
        asm.op("LDA", "zp", ACC_HI); asm.op("STA", "zpx", TMP_ACC_HI)
        asm.op("INC", "zp", OC); asm.op("LDA", "zp", OC); asm.op("CMP", "imm", 24); asm.op("BNE", "rel", "d0_oc_loop")
    asm.op("JMP", "abs", "d0_tap_loop")

    asm.label("d0_taps_done")
    asm.op("LDY", "imm", 0)
    asm.label("d0_wr")
    if is_unrom and sh_d0 in (3, 4, 5):
        asm.op("LDA", "aby", TMP_ACC_LO); asm.op("STA", "zp", TMP0)
        asm.op("LDA", "aby", TMP_ACC_HI)
        _emit_fast_relu_shift(asm, sh_d0, "d0w_z", "d0w_c", "d0w_s")
    else:
        asm.op("LDA", "aby", TMP_ACC_HI); asm.op("STA", "zp", ACC_HI)
        asm.op("LDA", "aby", TMP_ACC_LO)
        asm.op("JSR", "abs", f"RELU_SH_{sh_d0}")
    asm.op("STA", "iny", PTR2_L); asm.op("INY"); asm.op("CPY", "imm", 24); asm.op("BNE", "rel", "d0_wr")
    asm.op("LDA", "zp", PTR2_L); asm.op("CLC"); asm.op("ADC", "imm", 24); asm.op("STA", "zp", PTR2_L)
    asm.op("BCC", "rel", "d0_p2nc"); asm.op("INC", "zp", PTR2_H)
    asm.label("d0_p2nc")
    asm.op("INC", "zp", OX); asm.op("LDA", "zp", OX); asm.op("CMP", "imm", 4); asm.op("BNE", "rel", "d0_ox_j")
    asm.op("INC", "zp", OY); asm.op("LDA", "zp", OY); asm.op("CMP", "imm", 4); asm.op("BNE", "rel", "d0_oy_j")
    asm.op("RTS")
    asm.label("d0_ox_j"); asm.op("JMP", "abs", "d0_ox")
    asm.label("d0_oy_j"); asm.op("JMP", "abs", "d0_oy")

    # ── 7. LAYER 4: D1 (H6: Fused 4-Tap Parity + 2x2 Band Blocking, 96-B ZP Window!) ──
    # N0=$20..$37, N1=$38..$4F, N2=$50..$67, N3=$A0..$B7 -> 32 loads total instead of 196!
    for ni, base_zp in ((0, 0x20), (2, 0x50)):
        asm.label(f"D1_LD_N{ni}")
        asm.op("LDA", "abx", "D1_IN_LO"); asm.op("STA", "zp", PTR1_L)
        asm.op("LDA", "abx", "D1_IN_HI"); asm.op("STA", "zp", PTR1_H)
        if is_unrom:
            asm.op("LDY", "imm", 0)
            for k in range(24):
                asm.op("LDA", "iny", PTR1_L); asm.op("STA", "zp", base_zp + k)
                if k < 23: asm.op("INY")
        else:
            asm.op("LDY", "imm", 23)
            asm.label(f"d1_ldn{ni}_lp")
            asm.op("LDA", "iny", PTR1_L); asm.op("STA", "aby", base_zp)
            asm.op("DEY"); asm.op("BPL", "rel", f"d1_ldn{ni}_lp")
        asm.op("RTS")

        asm.label(f"D1_ZR_N{ni}")
        asm.op("LDA", "imm", 0)
        if is_unrom:
            for k in range(24): asm.op("STA", "zp", base_zp + k)
        else:
            asm.op("LDX", "imm", 23)
            asm.label(f"d1_zrn{ni}_lp")
            asm.op("STA", "zpx", base_zp); asm.op("DEX"); asm.op("BPL", "rel", f"d1_zrn{ni}_lp")
        asm.op("RTS")

    asm.label("D1_ZR_RIGHT_PAIR")
    asm.op("LDA", "imm", 0)
    if is_unrom:
        for k in range(24):
            asm.op("STA", "zp", 0x38 + k)
            asm.op("STA", "zp", 0xA0 + k)
    else:
        asm.op("LDX", "imm", 23)
        asm.label("d1_zrrp_lp")
        asm.op("STA", "zpx", 0x38); asm.op("STA", "zpx", 0xA0)
        asm.op("DEX"); asm.op("BPL", "rel", "d1_zrrp_lp")
    asm.op("RTS")

    asm.label("D1_SHIFT_N_RIGHT")
    if is_unrom:
        for k in range(24):
            asm.op("LDA", "zp", 0x20 + k); asm.op("STA", "zp", 0x38 + k)
            asm.op("LDA", "zp", 0x50 + k); asm.op("STA", "zp", 0xA0 + k)
    else:
        asm.op("LDX", "imm", 23)
        asm.label("d1_shnr_lp")
        asm.op("LDA", "zpx", 0x20); asm.op("STA", "zpx", 0x38)
        asm.op("LDA", "zpx", 0x50); asm.op("STA", "zpx", 0xA0)
        asm.op("DEX"); asm.op("BPL", "rel", "d1_shnr_lp")
    asm.op("RTS")

    asm.label("RUN_D1")
    asm.op("LDA", "imm", 0); asm.op("STA", "zp", OY)  # by = 0..4
    asm.label("d1_by")
    # $1E = (by << 2) if by < 4 else $FF; $19 = (2*by)*8 if by < 4 else $FF
    asm.op("LDA", "zp", OY); asm.op("CMP", "imm", 4); asm.op("BCS", "rel", "d1_y0_oob")
    asm.op("ASL", "acc"); asm.op("ASL", "acc"); asm.op("STA", "zp", 0x1E)
    asm.op("ASL", "acc"); asm.op("ASL", "acc"); asm.op("STA", "zp", 0x19)  # by * 16 = (2*by)*8
    asm.op("JMP", "abs", "d1_y1_chk")
    asm.label("d1_y0_oob")
    asm.op("LDA", "imm", 0xFF); asm.op("STA", "zp", 0x1E); asm.op("STA", "zp", 0x19)

    asm.label("d1_y1_chk")
    # $1F = ((by-1) << 2) if by > 0 else $FF; $18 = (2*by-1)*8 if by > 0 else $FF
    asm.op("LDA", "zp", OY); asm.op("BEQ", "rel", "d1_y1_oob")
    asm.op("SEC"); asm.op("SBC", "imm", 1)
    asm.op("ASL", "acc"); asm.op("ASL", "acc"); asm.op("STA", "zp", 0x1F)
    asm.op("ASL", "acc"); asm.op("ASL", "acc"); asm.op("CLC"); asm.op("ADC", "imm", 8); asm.op("STA", "zp", 0x18)
    asm.op("JMP", "abs", "d1_bx_start")
    asm.label("d1_y1_oob")
    asm.op("LDA", "imm", 0xFF); asm.op("STA", "zp", 0x1F); asm.op("STA", "zp", 0x18)

    asm.label("d1_bx_start")
    asm.op("LDA", "imm", 0); asm.op("STA", "zp", OX)  # bx = 0..4
    asm.label("d1_bx")
    asm.op("LDA", "zp", OX); asm.op("BEQ", "rel", "d1_bx_zrr")
    asm.op("JSR", "abs", "D1_SHIFT_N_RIGHT"); asm.op("JMP", "abs", "d1_bx_ld")
    asm.label("d1_bx_zrr")
    asm.op("JSR", "abs", "D1_ZR_RIGHT_PAIR")

    asm.label("d1_bx_ld")
    asm.op("LDA", "zp", OX); asm.op("CMP", "imm", 4); asm.op("BCC", "rel", "d1_bx_in")
    asm.op("JSR", "abs", "D1_ZR_N0"); asm.op("JSR", "abs", "D1_ZR_N2")
    asm.op("JMP", "abs", "d1_emit_4")

    asm.label("d1_bx_in")
    for ni, yrow_zp in ((0, 0x1E), (2, 0x1F)):
        zr, dn = f"d1_zn{ni}", f"d1_dn{ni}"
        asm.op("LDA", "zp", yrow_zp); asm.op("BMI", "rel", zr)
        asm.op("ORA", "zp", OX); asm.op("TAX")
        asm.op("JSR", "abs", f"D1_LD_N{ni}"); asm.op("JMP", "abs", dn)
        asm.label(zr); asm.op("JSR", "abs", f"D1_ZR_N{ni}")
        asm.label(dn)

    asm.label("d1_emit_4")
    # $1A = (2*bx - 1) if bx > 0 else $FF; $1B = (2*bx) if bx < 4 else $FF
    asm.op("LDA", "zp", OX); asm.op("BEQ", "rel", "d1_xl_oob")
    asm.op("ASL", "acc"); asm.op("SEC"); asm.op("SBC", "imm", 1); asm.op("STA", "zp", 0x1A)
    asm.op("JMP", "abs", "d1_xr_chk")
    asm.label("d1_xl_oob"); asm.op("LDA", "imm", 0xFF); asm.op("STA", "zp", 0x1A)
    asm.label("d1_xr_chk")
    asm.op("LDA", "zp", OX); asm.op("CMP", "imm", 4); asm.op("BCS", "rel", "d1_xr_oob")
    asm.op("ASL", "acc"); asm.op("STA", "zp", 0x1B)
    asm.op("JMP", "abs", "d1_run_pars")
    asm.label("d1_xr_oob"); asm.op("LDA", "imm", 0xFF); asm.op("STA", "zp", 0x1B)

    asm.label("d1_run_pars")
    for pi, (ry_zp, cx_zp) in enumerate([(0x18, 0x1A), (0x18, 0x1B), (0x19, 0x1A), (0x19, 0x1B)]):
        sk = f"d1_skp{pi}"
        asm.op("LDA", "zp", ry_zp); asm.op("BMI", "rel", sk)
        asm.op("LDA", "zp", cx_zp); asm.op("BMI", "rel", sk)
        asm.op("ORA", "zp", ry_zp); asm.op("TAX")
        asm.op("LDA", "abx", "D2_IN_LO"); asm.op("STA", "zp", PTR2_L)
        asm.op("LDA", "abx", "D2_IN_HI"); asm.op("STA", "zp", PTR2_H)
        asm.op("JSR", "abs", f"D1_PAR_{pi}")
        asm.label(sk)

    asm.op("INC", "zp", OX); asm.op("LDA", "zp", OX); asm.op("CMP", "imm", 5); asm.op("BNE", "rel", "d1_bx_j")
    asm.op("INC", "zp", OY); asm.op("LDA", "zp", OY); asm.op("CMP", "imm", 5); asm.op("BNE", "rel", "d1_by_j")
    asm.op("RTS")
    asm.label("d1_bx_j"); asm.op("JMP", "abs", "d1_bx")
    asm.label("d1_by_j"); asm.op("JMP", "abs", "d1_by")

    # ── 8. LAYER 5: D2 (H7: 2x2 Band Blocking — cuts loads 252->128, shifts 112->64, direct JSR D2_PAR_0..3!) ──
    for ni, base_zp in ((0, 0x40), (2, 0x58)):
        asm.label(f"D2_LD_N{ni}")
        asm.op("LDA", "abx", "D2_IN_LO"); asm.op("STA", "zp", PTR1_L)
        asm.op("LDA", "abx", "D2_IN_HI"); asm.op("STA", "zp", PTR1_H)
        asm.op("LDY", "imm", 0)
        for k in range(12):
            asm.op("LDA", "iny", PTR1_L); asm.op("STA", "zp", base_zp + k)
            if k < 11:
                asm.op("INY")
        asm.op("RTS")
        asm.label(f"D2_ZR_N{ni}")
        asm.op("LDA", "imm", 0)
        if is_unrom:
            for k in range(12): asm.op("STA", "zp", base_zp + k)
        else:
            asm.op("LDX", "imm", 11)
            asm.label(f"d2_zrn{ni}_lp")
            asm.op("STA", "zpx", base_zp); asm.op("DEX"); asm.op("BPL", "rel", f"d2_zrn{ni}_lp")
        asm.op("RTS")

    asm.label("D2_ZR_RIGHT_PAIR")
    asm.op("LDA", "imm", 0)
    if is_unrom:
        for k in range(12):
            asm.op("STA", "zp", 0x4C + k)
            asm.op("STA", "zp", 0x64 + k)
    else:
        asm.op("LDX", "imm", 11)
        asm.label("d2_zrrp_lp")
        asm.op("STA", "zpx", 0x4C); asm.op("STA", "zpx", 0x64)
        asm.op("DEX"); asm.op("BPL", "rel", "d2_zrrp_lp")
    asm.op("RTS")

    asm.label("D2_SHIFT_N_RIGHT")
    for k in range(12):
        asm.op("LDA", "zp", 0x40 + k); asm.op("STA", "zp", 0x4C + k)
        asm.op("LDA", "zp", 0x58 + k); asm.op("STA", "zp", 0x64 + k)
    asm.op("RTS")

    asm.label("RUN_D2_ARGMAX")
    asm.op("LDA", "imm", 0); asm.op("STA", "zp", OY)  # by = 0..7 (iy0 = by+1 [OOB at 7], iy1 = by [always 0..7!])
    asm.label("d2_by")
    # $1E = (by+1)*8 if by < 7 else $FF; $1F = by*8 (always valid!)
    asm.op("LDA", "zp", OY); asm.op("ASL", "acc"); asm.op("ASL", "acc"); asm.op("ASL", "acc"); asm.op("STA", "zp", 0x1F)
    asm.op("LDA", "zp", OY); asm.op("CMP", "imm", 7); asm.op("BCS", "rel", "d2_y0_oob")
    asm.op("CLC"); asm.op("ADC", "imm", 1); asm.op("ASL", "acc"); asm.op("ASL", "acc"); asm.op("ASL", "acc")
    asm.op("JMP", "abs", "d2_y0_st")
    asm.label("d2_y0_oob"); asm.op("LDA", "imm", 0xFF)
    asm.label("d2_y0_st"); asm.op("STA", "zp", 0x1E)
    # $19 = (2*by)*16 = by << 5 (bot row BUF_A base, valid iff by < 7)
    # $18 = (2*by - 1)*16 = $19 - $10 (top row BUF_A base, valid iff by > 0)
    asm.op("LDA", "zp", 0x1F); asm.op("ASL", "acc"); asm.op("ASL", "acc"); asm.op("STA", "zp", 0x19)
    asm.op("SEC"); asm.op("SBC", "imm", 16); asm.op("STA", "zp", 0x18)

    asm.op("LDA", "imm", 0); asm.op("STA", "zp", OX)  # bx = 0..8
    asm.label("d2_bx")
    asm.op("LDA", "zp", OX); asm.op("BEQ", "rel", "d2_bx_zrr")
    asm.op("JSR", "abs", "D2_SHIFT_N_RIGHT"); asm.op("JMP", "abs", "d2_bx_ld")
    asm.label("d2_bx_zrr")
    asm.op("JSR", "abs", "D2_ZR_RIGHT_PAIR")

    asm.label("d2_bx_ld")
    asm.op("LDA", "zp", OX); asm.op("CMP", "imm", 8); asm.op("BCC", "rel", "d2_bx_in")
    asm.op("JSR", "abs", "D2_ZR_N0"); asm.op("JSR", "abs", "D2_ZR_N2")
    asm.op("JMP", "abs", "d2_emit_4")

    asm.label("d2_bx_in")
    # N0: iy0 = by+1 (valid iff $1E >= 0); N2: iy1 = by (ALWAYS valid!)
    asm.op("LDA", "zp", 0x1E); asm.op("BMI", "rel", "d2_zn0")
    asm.op("ORA", "zp", OX); asm.op("TAX")
    asm.op("JSR", "abs", "D2_LD_N0"); asm.op("JMP", "abs", "d2_dn0")
    asm.label("d2_zn0"); asm.op("JSR", "abs", "D2_ZR_N0")
    asm.label("d2_dn0")
    asm.op("LDA", "zp", 0x1F); asm.op("ORA", "zp", OX); asm.op("TAX")
    asm.op("JSR", "abs", "D2_LD_N2")

    asm.label("d2_emit_4")
    # $1A = (2*bx - 1) if bx > 0 else $FF; $1B = (2*bx) if bx < 8 else $FF
    asm.op("LDA", "zp", OX); asm.op("BEQ", "rel", "d2_xl_oob")
    asm.op("ASL", "acc"); asm.op("SEC"); asm.op("SBC", "imm", 1); asm.op("STA", "zp", 0x1A)
    asm.op("JMP", "abs", "d2_xr_chk")
    asm.label("d2_xl_oob"); asm.op("LDA", "imm", 0xFF); asm.op("STA", "zp", 0x1A)
    asm.label("d2_xr_chk")
    asm.op("LDA", "zp", OX); asm.op("CMP", "imm", 8); asm.op("BCS", "rel", "d2_xr_oob")
    asm.op("ASL", "acc"); asm.op("STA", "zp", 0x1B)
    asm.op("JMP", "abs", "d2_run_top")
    asm.label("d2_xr_oob"); asm.op("LDA", "imm", 0xFF); asm.op("STA", "zp", 0x1B)

    asm.label("d2_run_top")
    asm.op("LDA", "zp", OY); asm.op("BEQ", "rel", "d2_run_bot")
    # P0 (oy_top, ox_left)
    asm.op("LDA", "zp", 0x1A); asm.op("BMI", "rel", "d2_skp0")
    asm.op("JSR", "abs", "D2_PAR_0")
    asm.op("LDA", "zp", 0x18); asm.op("ORA", "zp", 0x1A); asm.op("TAX")
    asm.op("LDA", "zp", BEST_ID); asm.op("STA", "abx", BUF_A)
    asm.label("d2_skp0")
    # P1 (oy_top, ox_right)
    asm.op("LDA", "zp", 0x1B); asm.op("BMI", "rel", "d2_run_bot")
    asm.op("JSR", "abs", "D2_PAR_1")
    asm.op("LDA", "zp", 0x18); asm.op("ORA", "zp", 0x1B); asm.op("TAX")
    asm.op("LDA", "zp", BEST_ID); asm.op("STA", "abx", BUF_A)

    asm.label("d2_run_bot")
    asm.op("LDA", "zp", OY); asm.op("CMP", "imm", 7); asm.op("BEQ", "rel", "d2_bx_next")
    # P2 (oy_bot, ox_left)
    asm.op("LDA", "zp", 0x1A); asm.op("BMI", "rel", "d2_skp2")
    asm.op("JSR", "abs", "D2_PAR_2")
    asm.op("LDA", "zp", 0x19); asm.op("ORA", "zp", 0x1A); asm.op("TAX")
    asm.op("LDA", "zp", BEST_ID); asm.op("STA", "abx", BUF_A)
    asm.label("d2_skp2")
    # P3 (oy_bot, ox_right)
    asm.op("LDA", "zp", 0x1B); asm.op("BMI", "rel", "d2_bx_next")
    asm.op("JSR", "abs", "D2_PAR_3")
    asm.op("LDA", "zp", 0x19); asm.op("ORA", "zp", 0x1B); asm.op("TAX")
    asm.op("LDA", "zp", BEST_ID); asm.op("STA", "abx", BUF_A)

    asm.label("d2_bx_next")
    asm.op("INC", "zp", OX); asm.op("LDA", "zp", OX); asm.op("CMP", "imm", 9); asm.op("BNE", "rel", "d2_bx_j")
    asm.op("INC", "zp", OY); asm.op("LDA", "zp", OY); asm.op("CMP", "imm", 8); asm.op("BNE", "rel", "d2_by_j")
    asm.op("RTS")
    asm.label("d2_bx_j"); asm.op("JMP", "abs", "d2_bx")
    asm.label("d2_by_j"); asm.op("JMP", "abs", "d2_by")

    # ── 9. COMPLETE 6502 GUARDRAIL (Exact bit-for-bit match to repair_6502_complete()!) ──
    asm.label("REPAIR_HORIZ_6502")
    asm.op("LDX", "imm", 0)
    asm.label("rp_h")
    asm.op("LDA", "abx", BUF_A)
    asm.op("CMP", "imm", 5); asm.op("BCC", "rel", "rp_hn_j")
    asm.op("CMP", "imm", 9); asm.op("BCS", "rel", "rp_hn_j")
    # Never allow pipes in spawn cols 0..1!
    asm.op("STA", "zp", TMP3)
    asm.op("TXA"); asm.op("AND", "imm", 15); asm.op("CMP", "imm", 2); asm.op("BCC", "rel", "rp_c")
    asm.op("LDA", "zp", TMP3)
    asm.op("CMP", "imm", 5); asm.op("BEQ", "rel", "rp5")
    asm.op("CMP", "imm", 6); asm.op("BEQ", "rel", "rp6")
    asm.op("CMP", "imm", 7); asm.op("BEQ", "rel", "rp7")
    asm.op("JMP", "abs", "rp8")
    asm.label("rp_hn_j"); asm.op("JMP", "abs", "rp_hn")
    asm.label("rp5"); asm.op("TXA"); asm.op("AND", "imm", 15); asm.op("CMP", "imm", 15); asm.op("BEQ", "rel", "rp_c")
    asm.op("LDA", "abx", BUF_A + 1); asm.op("CMP", "imm", 6); asm.op("BEQ", "rel", "rp_hn"); asm.op("JMP", "abs", "rp_c")
    asm.label("rp6"); asm.op("TXA"); asm.op("AND", "imm", 15); asm.op("BEQ", "rel", "rp_c")
    asm.op("LDA", "abx", BUF_A - 1); asm.op("CMP", "imm", 5); asm.op("BEQ", "rel", "rp_hn"); asm.op("JMP", "abs", "rp_c")
    asm.label("rp7"); asm.op("TXA"); asm.op("AND", "imm", 15); asm.op("CMP", "imm", 15); asm.op("BEQ", "rel", "rp_c")
    asm.op("LDA", "abx", BUF_A + 1); asm.op("CMP", "imm", 8); asm.op("BEQ", "rel", "rp_hn"); asm.op("JMP", "abs", "rp_c")
    asm.label("rp8"); asm.op("TXA"); asm.op("AND", "imm", 15); asm.op("BEQ", "rel", "rp_c")
    asm.op("LDA", "abx", BUF_A - 1); asm.op("CMP", "imm", 7); asm.op("BEQ", "rel", "rp_hn")
    asm.label("rp_c"); asm.op("LDA", "imm", 0); asm.op("STA", "abx", BUF_A)
    asm.label("rp_hn"); asm.op("INX"); asm.op("CPX", "imm", 224); asm.op("BEQ", "rel", "rp_h_ret"); asm.op("JMP", "abs", "rp_h")
    asm.label("rp_h_ret"); asm.op("RTS")

    # Helper: RP_IDX_A -> X = (A << 4) | OX; RP_IDX_OY -> X = (OY << 4) | OX (saves 32 B PRG-ROM!)
    asm.label("RP_IDX_OY")
    asm.op("LDA", "zp", OY)
    asm.label("RP_IDX_A")
    asm.op("ASL", "acc"); asm.op("ASL", "acc"); asm.op("ASL", "acc"); asm.op("ASL", "acc")
    asm.op("ORA", "zp", OX); asm.op("TAX"); asm.op("RTS")

    asm.label("REPAIR_COMPLETE_6502")
    # Pass 1: Strip unpaired horizontal pipe halves (5/6, 7/8)
    asm.op("JSR", "abs", "REPAIR_HORIZ_6502")

    # Pass 2: Ground every pipe top (< >) on rows 0..11 down to row 11 with [ ] shafts + solid floor rows 12..13, cap top_r >= 8!
    asm.op("LDA", "imm", 0); asm.op("STA", "zp", OX)  # c = 0..14
    asm.label("rp_vc")
    asm.op("LDA", "imm", 0); asm.op("STA", "zp", OY)  # r = 0..11
    asm.label("rp_vr")
    asm.op("JSR", "abs", "RP_IDX_OY")
    asm.op("LDA", "abx", BUF_A); asm.op("CMP", "imm", 5); asm.op("BNE", "rel", "rp_vrn")
    asm.op("LDA", "abx", BUF_A + 1); asm.op("CMP", "imm", 6); asm.op("BNE", "rel", "rp_vrn")
    asm.op("LDA", "zp", OY); asm.op("STA", "zp", TMP0); asm.op("JMP", "abs", "rp_vfound")
    asm.label("rp_vrn")
    asm.op("INC", "zp", OY); asm.op("LDA", "zp", OY); asm.op("CMP", "imm", 12); asm.op("BNE", "rel", "rp_vr")

    # No pipe top in col c on rows 0..11 -> strip any orphaned [ ] shafts (rows 0..13) AND underground < > (rows 12..13)!
    asm.op("LDA", "imm", 0); asm.op("STA", "zp", OY)
    asm.label("rp_os")
    asm.op("JSR", "abs", "RP_IDX_OY")
    asm.op("LDA", "abx", BUF_A); asm.op("CMP", "imm", 7); asm.op("BNE", "rel", "rp_osn")
    asm.op("LDA", "abx", BUF_A + 1); asm.op("CMP", "imm", 8); asm.op("BNE", "rel", "rp_osn")
    asm.op("LDA", "imm", 0); asm.op("STA", "abx", BUF_A); asm.op("STA", "abx", BUF_A + 1)
    asm.label("rp_osn")
    asm.op("INC", "zp", OY); asm.op("LDA", "zp", OY); asm.op("CMP", "imm", 14); asm.op("BNE", "rel", "rp_os")
    for base_off, tag in ((192, "u12"), (208, "u13")):
        asm.op("LDX", "zp", OX)
        asm.op("LDA", "abx", BUF_A + base_off); asm.op("CMP", "imm", 5); asm.op("BNE", "rel", f"rp_{tag}")
        asm.op("LDA", "abx", BUF_A + base_off + 1); asm.op("CMP", "imm", 6); asm.op("BNE", "rel", f"rp_{tag}")
        asm.op("LDA", "imm", 1); asm.op("STA", "abx", BUF_A + base_off); asm.op("STA", "abx", BUF_A + base_off + 1)
        asm.label(f"rp_{tag}")
    asm.op("JMP", "abs", "rp_vcn")

    asm.label("rp_vfound")
    # If top_r < 8 -> clear old top, move top_r = 8!
    asm.op("LDA", "zp", TMP0); asm.op("CMP", "imm", 8); asm.op("BCS", "rel", "rp_vok8")
    asm.op("JSR", "abs", "RP_IDX_A")
    asm.op("LDA", "imm", 0); asm.op("STA", "abx", BUF_A); asm.op("STA", "abx", BUF_A + 1)
    asm.op("LDA", "imm", 8); asm.op("STA", "zp", TMP0)
    asm.op("LDA", "imm", 0x80); asm.op("ORA", "zp", OX); asm.op("TAX")
    asm.op("LDA", "imm", 5); asm.op("STA", "abx", BUF_A)
    asm.op("LDA", "imm", 6); asm.op("STA", "abx", BUF_A + 1)
    asm.label("rp_vok8")
    # Clear any stray pipe tiles (5..8) above top_r in cols c and c+1!
    asm.op("LDA", "imm", 0); asm.op("STA", "zp", OY)
    asm.label("rp_cab")
    asm.op("LDA", "zp", OY); asm.op("CMP", "zp", TMP0); asm.op("BCS", "rel", "rp_ext_s")
    asm.op("JSR", "abs", "RP_IDX_A")
    asm.op("LDA", "abx", BUF_A); asm.op("CMP", "imm", 5); asm.op("BCC", "rel", "rp_cab1")
    asm.op("CMP", "imm", 9); asm.op("BCS", "rel", "rp_cab1")
    asm.op("LDA", "imm", 0); asm.op("STA", "abx", BUF_A)
    asm.label("rp_cab1")
    asm.op("LDA", "abx", BUF_A + 1); asm.op("CMP", "imm", 5); asm.op("BCC", "rel", "rp_cabn")
    asm.op("CMP", "imm", 9); asm.op("BCS", "rel", "rp_cabn")
    asm.op("LDA", "imm", 0); asm.op("STA", "abx", BUF_A + 1)
    asm.label("rp_cabn")
    asm.op("INC", "zp", OY); asm.op("JMP", "abs", "rp_cab")

    # Guarantee 2-tile sky headroom (top_r - 2 .. top_r - 1) above every warp pipe (clears non-pipe blocks 1..4)!
    asm.label("rp_ext_s")
    for delta in (2, 1):
        asm.op("LDA", "zp", TMP0); asm.op("SEC"); asm.op("SBC", "imm", delta)
        asm.op("JSR", "abs", "RP_IDX_A")
        asm.op("JSR", "abs", "CLR_NONPIPE_X")
        asm.op("INX")
        asm.op("JSR", "abs", "CLR_NONPIPE_X")

    # Extend [ ] shaft from top_r + 1 .. 11!
    asm.op("LDA", "zp", TMP0); asm.op("CLC"); asm.op("ADC", "imm", 1); asm.op("STA", "zp", OY)
    asm.label("rp_ext")
    asm.op("LDA", "zp", OY); asm.op("CMP", "imm", 12); asm.op("BCS", "rel", "rp_base")
    asm.op("JSR", "abs", "RP_IDX_A")
    asm.op("LDA", "imm", 7); asm.op("STA", "abx", BUF_A)
    asm.op("LDA", "imm", 8); asm.op("STA", "abx", BUF_A + 1)
    asm.op("INC", "zp", OY); asm.op("JMP", "abs", "rp_ext")
    # Guarantee solid ground X(1) on rows 12..13 under pipe!
    asm.label("rp_base")
    asm.op("LDX", "zp", OX); asm.op("LDA", "imm", 1)
    asm.op("STA", "abx", BUF_A + 192); asm.op("STA", "abx", BUF_A + 193)
    asm.op("STA", "abx", BUF_A + 208); asm.op("STA", "abx", BUF_A + 209)

    asm.label("rp_vcn")
    asm.op("INC", "zp", OX); asm.op("LDA", "zp", OX); asm.op("CMP", "imm", 15)
    asm.op("BEQ", "rel", "rp_h2"); asm.op("JMP", "abs", "rp_vc")

    # Pass 2B: Re-sweep unpaired horizontal pipe halves (wipes any c+2 orphan!)
    asm.label("rp_h2")
    asm.op("JSR", "abs", "REPAIR_HORIZ_6502")

    # Pass 3: Cap pit width <= 3 tiles, keep spawn/exit cols (0, 1, 15) solid & treat Coin (9) as non-solid!
    asm.label("rp_pits")
    asm.op("LDA", "imm", 0); asm.op("STA", "zp", TMP0)  # pit_run = 0
    asm.op("LDX", "imm", 0)
    asm.label("rp_pl")
    asm.op("LDA", "abx", BUF_A + 192); asm.op("JSR", "abs", "IS_SOLID_A"); asm.op("STA", "zp", TMP1)
    asm.op("LDA", "abx", BUF_A + 208); asm.op("JSR", "abs", "IS_SOLID_A"); asm.op("ORA", "zp", TMP1)
    asm.op("BNE", "rel", "rp_psol")
    # Pit column (both rows 12 & 13 are sky(0) or coin(9))!
    asm.op("INC", "zp", TMP0)
    asm.op("LDA", "zp", TMP0); asm.op("CMP", "imm", 4); asm.op("BCS", "rel", "rp_pfill")
    asm.op("CPX", "imm", 2); asm.op("BCC", "rel", "rp_pfill")
    asm.op("CPX", "imm", 15); asm.op("BEQ", "rel", "rp_pfill")
    asm.op("JMP", "abs", "rp_pn")
    asm.label("rp_pfill")
    asm.op("LDA", "imm", 1); asm.op("STA", "abx", BUF_A + 192); asm.op("STA", "abx", BUF_A + 208)
    asm.label("rp_psol")
    asm.op("LDA", "abx", BUF_A + 192); asm.op("JSR", "abs", "IS_SOLID_A"); asm.op("BNE", "rel", "rp_pcr")
    asm.op("LDA", "imm", 1); asm.op("STA", "abx", BUF_A + 192)  # Crisp 2-tile-thick solid ground crust!
    asm.label("rp_pcr")
    asm.op("LDA", "imm", 0); asm.op("STA", "zp", TMP0)
    asm.label("rp_pn")
    asm.op("INX"); asm.op("CPX", "imm", 16); asm.op("BNE", "rel", "rp_pl")

    # Pass 4A: Guaranteed open spawn runway (col 1 rows 7..11, col 2 non-pipe rows 9..11) & clean right exit (col 15)!
    asm.op("LDA", "imm", 0)
    for r in range(7, 12):
        asm.op("STA", "abs", BUF_A + r * 16 + 1)
    for r in range(9, 12):
        asm.op("LDX", "imm", r * 16 + 2);  asm.op("JSR", "abs", "CLR_NONPIPE_X")
        asm.op("LDX", "imm", r * 16 + 15); asm.op("JSR", "abs", "CLR_NONPIPE_X")

    # Pass 4B: Guarantee 2-tile sky clearance (rows 6..7) above any solid at row 8 -> zero floor-to-ceiling seals!
    asm.op("LDA", "imm", 0); asm.op("STA", "zp", OX)
    asm.label("rp_4b")
    asm.op("LDX", "zp", OX)
    asm.op("LDA", "abx", BUF_A + 128); asm.op("BEQ", "rel", "rp_4bn")
    asm.op("CMP", "imm", 9); asm.op("BCS", "rel", "rp_4bn")
    asm.op("TXA"); asm.op("ORA", "imm", 0x60); asm.op("TAX"); asm.op("JSR", "abs", "CLR_NONPIPE_X")
    asm.op("LDA", "zp", OX); asm.op("ORA", "imm", 0x70); asm.op("TAX"); asm.op("JSR", "abs", "CLR_NONPIPE_X")
    asm.label("rp_4bn")
    asm.op("INC", "zp", OX); asm.op("LDA", "zp", OX); asm.op("CMP", "imm", 16); asm.op("BNE", "rel", "rp_4b")

    # Pass 4C: Guarantee 4-tile jump chimney (rows 7..10) in col c-1 ahead of any ground-level wall/pipe in col c!
    asm.op("LDA", "imm", 1); asm.op("STA", "zp", OX)
    asm.label("rp_4c")
    asm.op("LDX", "zp", OX)
    asm.op("LDA", "abx", BUF_A + 176); asm.op("BEQ", "rel", "rp_4cn")
    asm.op("CMP", "imm", 9); asm.op("BCS", "rel", "rp_4cn")
    asm.op("LDA", "abx", BUF_A + 175)
    asm.op("BEQ", "rel", "rp_4c_clr")
    asm.op("CMP", "imm", 9); asm.op("BNE", "rel", "rp_4cn")
    asm.label("rp_4c_clr")
    asm.op("DEX"); asm.op("STX", "zp", TMP0)  # TMP0 = c - 1
    for r_mask in (0x70, 0x80, 0x90, 0xA0):
        asm.op("LDA", "zp", TMP0); asm.op("ORA", "imm", r_mask); asm.op("TAX")
        asm.op("JSR", "abs", "CLR_NONPIPE_X")
    asm.label("rp_4cn")
    asm.op("INC", "zp", OX); asm.op("LDA", "zp", OX); asm.op("CMP", "imm", 16); asm.op("BNE", "rel", "rp_4c")
    asm.op("RTS")

    # Helper: Clear BUF_A[X] to 0 iff it is a non-pipe solid block (1..4); preserves sky(0), pipes(5..8), coins(9)!
    asm.label("CLR_NONPIPE_X")
    asm.op("LDA", "abx", BUF_A); asm.op("BEQ", "rel", "cnp_ret")
    asm.op("CMP", "imm", 5); asm.op("BCS", "rel", "cnp_ret")
    asm.op("LDA", "imm", 0); asm.op("STA", "abx", BUF_A)
    asm.label("cnp_ret"); asm.op("RTS")

    # Helper: Return A=1 if tile A is solid (1..8), A=0 if Sky(0) or Coin(9)!
    asm.label("IS_SOLID_A")
    asm.op("BEQ", "rel", "isa_0"); asm.op("CMP", "imm", 9); asm.op("BEQ", "rel", "isa_0")
    asm.op("LDA", "imm", 1); asm.op("RTS")
    asm.label("isa_0"); asm.op("LDA", "imm", 0); asm.op("RTS")

    # ── 10. Seam Chaining & Real NES 2C02 PPU Uploader ────────────────────────
    asm.label("UPDATE_PREV_EDGE")
    asm.op("LDA", "imm", 0)
    for k in range(4): asm.op("STA", "zp", EDGE_BASE + k)
    asm.op("LDX", "imm", 0)
    asm.label("ue_lp")
    asm.op("TXA"); asm.op("ASL", "acc"); asm.op("ASL", "acc"); asm.op("ASL", "acc"); asm.op("ASL", "acc")
    asm.op("CLC"); asm.op("ADC", "imm", 14); asm.op("TAY")
    asm.op("LDA", "aby", BUF_A); asm.op("STA", "zp", TMP0)
    asm.op("LDA", "aby", BUF_A + 1); asm.op("STA", "zp", TMP1)
    asm.op("TXA"); asm.op("ASL", "acc"); asm.op("CLC"); asm.op("ADC", "imm", 4); asm.op("TAY")
    asm.op("LDA", "zp", TMP0); asm.op("STA", "aby", EDGE_BASE)
    asm.op("LDA", "zp", TMP1); asm.op("STA", "aby", EDGE_BASE + 1)
    asm.op("INX"); asm.op("CPX", "imm", 14); asm.op("BNE", "rel", "ue_lp")
    asm.op("RTS")

    asm.label("UPLOAD_TO_PPU")
    asm.op("LDA", "imm", 0); asm.op("STA", "abs", ITEM_TYPE)
    # Wait for clean VBlank via NMI_CNT BEFORE disabling rendering ($2001 = $00) -> 0 mid-frame $2007 writes!
    asm.op("JSR", "abs", "WAIT_NMI")
    asm.op("LDA", "imm", 0x00); asm.op("STA", "abs", 0x2001)
    # Upload Dynamic Boss-Matched SP Palette ($3F10..$3F1F) FIRST, then BG Palette ($3F00..$3F0F) SECOND so $3F10/$3F00 2C02 mirroring preserves FX sky!
    asm.op("BIT", "abs", 0x2002)
    asm.op("LDA", "imm", 0x3F); asm.op("STA", "abs", 0x2006)
    asm.op("LDA", "imm", 0x10); asm.op("STA", "abs", 0x2006)
    asm.op("LDA", "abs", BOSS_TYPE); asm.op("ASL", "acc"); asm.op("ASL", "acc"); asm.op("ASL", "acc"); asm.op("ASL", "acc")
    asm.op("TAX"); asm.op("LDY", "imm", 16)
    asm.label("up_sp_lp")
    asm.op("LDA", "abx", "NES_SP_PALETTE"); asm.op("STA", "abs", 0x2007)
    asm.op("INX"); asm.op("DEY"); asm.op("BNE", "rel", "up_sp_lp")
    asm.op("BIT", "abs", 0x2002)
    asm.op("LDA", "imm", 0x3F); asm.op("STA", "abs", 0x2006)
    asm.op("LDA", "imm", 0x00); asm.op("STA", "abs", 0x2006)
    asm.op("LDA", "abs", FX_TYPE); asm.op("ASL", "acc"); asm.op("ASL", "acc"); asm.op("ASL", "acc"); asm.op("ASL", "acc")
    asm.op("TAX"); asm.op("LDY", "imm", 16)
    asm.label("up_pal_lp")
    asm.op("LDA", "abx", "PAL_FX_TABLE"); asm.op("STA", "abs", 0x2007)
    asm.op("INX"); asm.op("DEY"); asm.op("BNE", "rel", "up_pal_lp")
    # Keep jet-black CRT backdrop ($3F00=$0F) if forging next stage while paused on Neural Net Schematic!
    asm.op("LDA", "abs", NN_OVL); asm.op("BEQ", "rel", "up_pal_ok")
    asm.op("BIT", "abs", 0x2002)
    asm.op("LDA", "imm", 0x3F); asm.op("STA", "abs", 0x2006)
    asm.op("LDA", "imm", 0x00); asm.op("STA", "abs", 0x2006)
    asm.op("LDA", "imm", 0x0F); asm.op("STA", "abs", 0x2007)
    asm.label("up_pal_ok")
    asm.op("BIT", "abs", 0x2002)
    asm.op("LDA", "imm", 0x20); asm.op("STA", "abs", 0x2006)
    asm.op("LDA", "imm", 0x00); asm.op("STA", "abs", 0x2006)
    asm.op("LDX", "imm", 0)
    asm.label("hud_r0"); asm.op("LDA", "abx", "HUD_ROW0_TEXT"); asm.op("STA", "abs", 0x2007); asm.op("INX"); asm.op("CPX", "imm", 64); asm.op("BNE", "rel", "hud_r0")

    asm.op("LDA", "imm", 0); asm.op("STA", "zp", OY)
    asm.label("ppu_row")
    asm.op("LDA", "zp", OY); asm.op("ASL", "acc"); asm.op("ASL", "acc"); asm.op("ASL", "acc"); asm.op("ASL", "acc"); asm.op("STA", "zp", TMP0)
    asm.op("LDX", "imm", 0)
    asm.label("ppu_top")
    asm.op("TXA"); asm.op("CLC"); asm.op("ADC", "zp", TMP0); asm.op("TAY")
    asm.op("LDA", "aby", LIVE_MAP); asm.op("JSR", "abs", "PPU_TILE_BASE"); asm.op("STA", "abs", 0x2007)
    asm.op("CLC"); asm.op("ADC", "imm", 1); asm.op("STA", "abs", 0x2007)
    asm.op("INX"); asm.op("CPX", "imm", 16); asm.op("BNE", "rel", "ppu_top")
    asm.op("LDX", "imm", 0)
    asm.label("ppu_bot")
    asm.op("TXA"); asm.op("CLC"); asm.op("ADC", "zp", TMP0); asm.op("TAY")
    asm.op("LDA", "aby", LIVE_MAP); asm.op("JSR", "abs", "PPU_TILE_BASE")
    asm.op("CLC"); asm.op("ADC", "imm", 2); asm.op("STA", "abs", 0x2007)
    asm.op("CLC"); asm.op("ADC", "imm", 1); asm.op("STA", "abs", 0x2007)
    asm.op("INX"); asm.op("CPX", "imm", 16); asm.op("BNE", "rel", "ppu_bot")
    asm.op("INC", "zp", OY); asm.op("LDA", "zp", OY); asm.op("CMP", "imm", 14)
    asm.op("BEQ", "rel", "ppu_rd"); asm.op("JMP", "abs", "ppu_row")
    asm.label("PPU_TILE_BASE")
    # Deterministic visual ground/brick skin variety (ZERO LIVE_MAP mutation, ZERO neural cost!)
    asm.op("CMP", "imm", 1); asm.op("BEQ", "rel", "ptb_gnd")
    asm.op("CMP", "imm", 2); asm.op("BEQ", "rel", "ptb_brk")
    asm.op("ASL", "acc"); asm.op("ASL", "acc"); asm.op("RTS")
    asm.label("ptb_gnd")
    asm.op("TXA"); asm.op("EOR", "zp", OY); asm.op("EOR", "abx", LIVE_Z); asm.op("AND", "imm", 3); asm.op("BNE", "rel", "ptb_g0")
    asm.op("LDA", "imm", 0xA4); asm.op("RTS")
    asm.label("ptb_g0"); asm.op("LDA", "imm", 4); asm.op("RTS")
    asm.label("ptb_brk")
    asm.op("TXA"); asm.op("EOR", "zp", OY); asm.op("EOR", "abx", LIVE_Z); asm.op("AND", "imm", 3); asm.op("BNE", "rel", "ptb_b0")
    asm.op("LDA", "imm", 0xA8); asm.op("RTS")
    asm.label("ptb_b0"); asm.op("LDA", "imm", 8); asm.op("RTS")
    asm.label("ppu_rd")

    # 64-byte PPU Attribute Table (Sky=Pal 3 for white clouds, Ground/Bricks=Pal 0, ?/Coins=Pal 1, Pipes=Pal 2!)
    asm.op("LDX", "imm", 0)
    asm.label("attr_y"); asm.op("LDY", "imm", 0)
    asm.label("attr_x")
    asm.op("STX", "zp", TMP0); asm.op("STY", "zp", TMP1)
    asm.op("LDA", "imm", 0); asm.op("STA", "zp", TMP2)
    for mr_d, mc_d in ((0, 1), (0, 0), (-1, 1), (-1, 0)):
        asm.op("LDA", "zp", TMP0); asm.op("ASL", "acc")
        if mr_d == -1:
            asm.op("SEC"); asm.op("SBC", "imm", 1)
        asm.op("STA", "zp", TMP3)
        asm.op("LDA", "zp", TMP1); asm.op("ASL", "acc")
        if mc_d == 1:
            asm.op("ORA", "imm", 1)
        asm.op("JSR", "abs", "ATTR_SAMPLE")
    asm.op("LDA", "zp", TMP2); asm.op("STA", "abs", 0x2007)
    asm.op("LDX", "zp", TMP0); asm.op("LDY", "zp", TMP1)
    asm.op("INY"); asm.op("CPY", "imm", 8); asm.op("BNE", "rel", "axj")
    asm.op("INX"); asm.op("CPX", "imm", 8); asm.op("BNE", "rel", "ayj"); asm.op("JMP", "abs", "adn")
    asm.label("axj"); asm.op("JMP", "abs", "attr_x")
    asm.label("ayj"); asm.op("JMP", "abs", "attr_y")

    asm.label("ATTR_SAMPLE")
    asm.op("TAX")
    asm.op("LDA", "zp", TMP3); asm.op("CMP", "imm", 14); asm.op("BCS", "rel", "as_hud")
    asm.op("ASL", "acc"); asm.op("ASL", "acc"); asm.op("ASL", "acc"); asm.op("ASL", "acc")
    asm.op("STX", "zp", TMP3); asm.op("ORA", "zp", TMP3); asm.op("TAX")
    asm.op("LDA", "abx", LIVE_MAP); asm.op("TAX"); asm.op("LDA", "abx", "TILE_PAL_LUT"); asm.op("JMP", "abs", "as_or")
    asm.label("as_hud"); asm.op("LDA", "imm", 3)
    asm.label("as_or")
    asm.op("ASL", "zp", TMP2); asm.op("ASL", "zp", TMP2)
    asm.op("ORA", "zp", TMP2); asm.op("STA", "zp", TMP2)
    asm.op("RTS")
    asm.label("adn")

    # ── Decorate Sky with Varied 1985 Clouds (3 shapes) + Varied Horizon Props (Bush/Hill/Fence, 0 LIVE_MAP mutation!) ──
    asm.op("LDA", "abs", STAGE_NUM); asm.op("EOR", "abs", LIVE_Z); asm.op("AND", "imm", 3); asm.op("ASL", "acc"); asm.op("TAX")
    asm.op("LDA", "abx", LIVE_MAP + 16); asm.op("BNE", "rel", "cld_b")
    asm.op("LDA", "abx", LIVE_MAP + 17); asm.op("BNE", "rel", "cld_b")
    asm.op("TXA"); asm.op("ASL", "acc"); asm.op("ORA", "imm", 0x80); asm.op("STA", "zp", TMP2)
    asm.op("LDA", "imm", 0x20); asm.op("STA", "zp", TMP1)
    asm.op("LDA", "abs", STAGE_NUM); asm.op("AND", "imm", 1); asm.op("BEQ", "rel", "ca_t0")
    asm.op("LDY", "imm", 0x92); asm.op("BNE", "rel", "ca_dr")
    asm.label("ca_t0"); asm.op("LDY", "imm", 44)
    asm.label("ca_dr"); asm.op("JSR", "abs", "DRAW_PROP_3X2")

    asm.label("cld_b")
    asm.op("LDA", "abs", STAGE_NUM); asm.op("EOR", "abs", LIVE_Z + 1); asm.op("CLC"); asm.op("ADC", "imm", 2); asm.op("AND", "imm", 3)
    asm.op("ASL", "acc"); asm.op("ORA", "imm", 8); asm.op("TAX")
    asm.op("LDA", "abx", LIVE_MAP + 32); asm.op("BNE", "rel", "bush_a")
    asm.op("LDA", "abx", LIVE_MAP + 33); asm.op("BNE", "rel", "bush_a")
    asm.op("TXA"); asm.op("ASL", "acc"); asm.op("ORA", "imm", 0xC0); asm.op("STA", "zp", TMP2)
    asm.op("LDA", "imm", 0x20); asm.op("STA", "zp", TMP1)
    asm.op("LDA", "abs", LIVE_Z + 2); asm.op("AND", "imm", 1); asm.op("BEQ", "rel", "cb_sm")
    asm.op("LDY", "imm", 0x92); asm.op("JSR", "abs", "DRAW_PROP_3X2"); asm.op("JMP", "abs", "bush_a")
    asm.label("cb_sm")
    # Small 2x2 single-puff cloud (0x8E..0x91)
    asm.op("BIT", "abs", 0x2002)
    asm.op("LDA", "zp", TMP1); asm.op("STA", "abs", 0x2006); asm.op("LDA", "zp", TMP2); asm.op("STA", "abs", 0x2006)
    asm.op("LDA", "imm", 0x8E); asm.op("STA", "abs", 0x2007); asm.op("LDA", "imm", 0x8F); asm.op("STA", "abs", 0x2007)
    asm.op("LDA", "zp", TMP1); asm.op("STA", "abs", 0x2006); asm.op("LDA", "zp", TMP2); asm.op("ORA", "imm", 0x20); asm.op("STA", "abs", 0x2006)
    asm.op("LDA", "imm", 0x90); asm.op("STA", "abs", 0x2007); asm.op("LDA", "imm", 0x91); asm.op("STA", "abs", 0x2007)

    asm.label("bush_a")
    asm.op("LDA", "abs", STAGE_NUM); asm.op("EOR", "abs", LIVE_Z + 3); asm.op("AND", "imm", 3); asm.op("ASL", "acc"); asm.op("CLC"); asm.op("ADC", "imm", 4); asm.op("TAX")
    asm.op("LDA", "abx", LIVE_MAP + 176); asm.op("BNE", "rel", "props_done")
    asm.op("LDA", "abx", LIVE_MAP + 177); asm.op("BNE", "rel", "props_done")
    asm.op("LDA", "abx", LIVE_MAP + 192); asm.op("CMP", "imm", 1); asm.op("BNE", "rel", "props_done")
    asm.op("LDA", "abx", LIVE_MAP + 193); asm.op("CMP", "imm", 1); asm.op("BNE", "rel", "props_done")
    asm.op("TXA"); asm.op("PHA")
    asm.op("ASL", "acc"); asm.op("STA", "zp", TMP2)
    asm.op("LDA", "imm", 0x23); asm.op("STA", "zp", TMP1)
    asm.op("LDA", "abs", STAGE_NUM); asm.op("CLC"); asm.op("ADC", "abs", LIVE_Z + 4); asm.op("AND", "imm", 3)
    asm.op("BEQ", "rel", "pr_bsh"); asm.op("CMP", "imm", 1); asm.op("BEQ", "rel", "pr_hil")
    asm.op("LDY", "imm", 0x9E); asm.op("BNE", "rel", "pr_drw")  # Horizon Fence
    asm.label("pr_hil"); asm.op("LDY", "imm", 0x98); asm.op("BNE", "rel", "pr_drw")  # Grassy Hill
    asm.label("pr_bsh"); asm.op("LDY", "imm", 50)  # Classic Bush
    asm.label("pr_drw"); asm.op("JSR", "abs", "DRAW_PROP_3X2")
    # Set attribute byte $23F0 + (col>>1) = $0A (top=Pal 2 Green Bush, bot=Pal 0 Ground!)
    asm.op("PLA"); asm.op("LSR", "acc"); asm.op("ORA", "imm", 0xF0); asm.op("TAX")
    asm.op("BIT", "abs", 0x2002)
    asm.op("LDA", "imm", 0x23); asm.op("STA", "abs", 0x2006)
    asm.op("STX", "abs", 0x2006)
    asm.op("LDA", "imm", 0x0A); asm.op("STA", "abs", 0x2007)

    asm.label("props_done")
    # Patch live SCORE / STAGE / MODE / COINS / LIVES onto HUD, keep OAM synced with NN_OVL, DMA OAM, and re-enable PPU!
    asm.op("JSR", "abs", "PATCH_HUD_LIVE")
    asm.op("LDA", "abs", NN_OVL); asm.op("BEQ", "rel", "up_oam_ok")
    asm.op("JSR", "abs", "BUILD_NN_OVL_OAM")
    asm.label("up_oam_ok")
    asm.op("JSR", "abs", "WAIT_NMI")
    asm.op("LDA", "imm", 0x00); asm.op("STA", "abs", 0x2003)
    asm.op("LDA", "imm", 0x02); asm.op("STA", "abs", 0x4014)

    asm.op("BIT", "abs", 0x2002)
    asm.op("LDA", "imm", 0x00); asm.op("STA", "abs", 0x2005); asm.op("STA", "abs", 0x2005)
    asm.op("LDA", "abs", NN_OVL); asm.op("ORA", "imm", 0x88); asm.op("STA", "abs", 0x2000)  # Preserve active Nametable ($88/$89)!
    asm.op("LDA", "imm", 0x1E); asm.op("STA", "abs", 0x2001)
    asm.op("RTS")

    # Helper: DRAW_PROP_3X2 (TMP1=PPU HI, TMP2=PPU LO, Y=base tile -> writes Y,Y+1,Y+2 top & Y+3,Y+4,Y+5 bot!)
    asm.label("DRAW_PROP_3X2")
    asm.op("BIT", "abs", 0x2002)
    asm.op("LDA", "zp", TMP1); asm.op("STA", "abs", 0x2006)
    asm.op("LDA", "zp", TMP2); asm.op("STA", "abs", 0x2006)
    for _ in range(3): asm.op("STY", "abs", 0x2007); asm.op("INY")
    asm.op("LDA", "zp", TMP1); asm.op("STA", "abs", 0x2006)
    asm.op("LDA", "zp", TMP2); asm.op("ORA", "imm", 0x20); asm.op("STA", "abs", 0x2006)
    for _ in range(3): asm.op("STY", "abs", 0x2007); asm.op("INY")
    asm.op("RTS")

    # ── 11. Fixed Tables (Palettes, Title Screen, Audio, Biases, Plans, Bank LUT) ──
    if is_unrom:
        # Align UNROM_BANK_LUT inside a single 256-byte page (0 page-cross cycles on LDA UNROM_BANK_LUT, X!)
        if (asm.pc & 0xFF) > 0xF8:
            asm.bytes([0xEA] * (0x100 - (asm.pc & 0xFF)))
        asm.label("UNROM_BANK_LUT"); asm.bytes([0, 1, 2, 3, 4, 5, 6, 7])
        for lbl_key in ("D0_FN_LO", "D0_FN_HI", "D0_FN_BANK"):
            arr = ext_labels[f"__DATA_{lbl_key}"]
            asm.label(lbl_key); asm.bytes(arr)
    asm.label("MUL7_LUT"); asm.bytes([0, 7, 14, 21, 28, 35, 42, 49, 56, 63])
    asm.label("RUN_POSE_LUT"); asm.bytes([4, 8, 12, 8])
    asm.label("EN0_SPAWN_COLS"); asm.bytes([10, 11, 9, 12, 8, 7, 13, 6, 0xFF])
    asm.label("BOSS_GAP_LUT"); asm.bytes([3, 4, 4, 5])
    asm.label("BOSS_X_OFF6"); asm.bytes([0, 8, 16, 0, 8, 16])
    asm.label("SFX_P1_LUT"); asm.bytes([
        0x88, 0x08, 0x70, 0x10,  # 0: Coin B5
        0x89, 0x89, 0x68, 0x10,  # 4: Stomp
        0x48, 0x82, 0x40, 0x21,  # 8: Hurt
        0x85, 0x08, 0x7E, 0x10,  # 12: Blip
        0x87, 0x08, 0x54, 0x20,  # 16: Coin E6
        0x86, 0x8A, 0xC0, 0x20,  # 20: Jump
        0x86, 0x8C, 0xA8, 0x20,  # 24: Stage Chime
        0x8C, 0x86, 0xC0, 0x60,  # 28: Game Over Descending Sweep
    ])
    asm.label("FX_MOD3_LUT"); asm.bytes([2, 1, 3, 2, 3, 1, 2, 3])
    asm.label("SHAKE_Y_LUT"); asm.bytes([0, 2, 0, 3, 0, 2, 0, 3, 0])
    asm.label("PAL_FX_SKY"); asm.bytes([0x21, 0x06, 0x01, 0x03])
    asm.label("PART_TILE_LUT"); asm.bytes([76, 76, 77, 78])
    asm.label("PART_Y_SEEDS"); asm.bytes([12, 46, 82, 116])
    asm.label("PART_X_SEEDS"); asm.bytes([36, 104, 172, 232])
    asm.label("HUD_COINS_LBL"); asm.bytes(_encode_text("COINS:"))
    asm.label("HUD_BOSS_LBL"); asm.bytes(_encode_text("BOSS:"))
    asm.label("SINE16_LUT"); asm.bytes([0, 4, 8, 11, 12, 11, 8, 4, 0, (-4)&0xFF, (-8)&0xFF, (-11)&0xFF, (-12)&0xFF, (-11)&0xFF, (-8)&0xFF, (-4)&0xFF])
    asm.label("PAL_FX_TABLE")
    asm.bytes([
        # FX 0: Classic 1985 Sunny Overworld ($21 Sky Blue)
        0x21, 0x0F, 0x16, 0x37,  # BG 0: Terracotta Ground, Bricks & 1985 Title Signboard!
        0x21, 0x0F, 0x27, 0x38,  # BG 1: Golden ? Block & Coins
        0x21, 0x0F, 0x1A, 0x2A,  # BG 2: Vivid Green Warp Pipes & Horizon Bushes
        0x21, 0x0F, 0x31, 0x30,  # BG 3: Crisp White Drop-Shadow HUD & Fluffy Shaded Sky Clouds!
        # FX 1: Neural Inferno Dusk ($06 Deep Crimson Sky — rising fire embers!)
        0x06, 0x0F, 0x17, 0x27,  # BG 0: Scorched Amber Bricks/Ground
        0x06, 0x0F, 0x27, 0x38,  # BG 1: Blazing Gold ? & Coins
        0x06, 0x0F, 0x1A, 0x2A,  # BG 2: High-Contrast Emerald Pipes
        0x06, 0x0F, 0x27, 0x30,  # BG 3: Ember-Lit Clouds & White HUD
        # FX 2: Midnight Thunder Storm ($01 Deep Navy Sky — lightning flashes + storm streaks!)
        0x01, 0x0F, 0x16, 0x27,  # BG 0: Storm-Lit Terracotta Bricks
        0x01, 0x0F, 0x27, 0x38,  # BG 1: Electric Gold ? & Coins
        0x01, 0x0F, 0x1A, 0x2A,  # BG 2: Emerald Storm Pipes
        0x01, 0x0F, 0x11, 0x30,  # BG 3: Slate-Blue Thunderclouds & White HUD
        # FX 3: Neural Cyber-Twilight ($03 Deep Indigo-Violet Sky — twinkling neural stars!)
        0x03, 0x0F, 0x16, 0x37,  # BG 0: Twilight Terracotta
        0x03, 0x0F, 0x27, 0x38,  # BG 1: Luminous Gold ? & Coins
        0x03, 0x0F, 0x1C, 0x2C,  # BG 2: Neon Cyan-Teal Pipes & Bushes
        0x03, 0x0F, 0x24, 0x30,  # BG 3: Violet-Tinted Clouds & White HUD
    ])
    asm.label("NES_SP_PALETTE")
    asm.bytes([
        # BOSS_TYPE 0 (Title & Normal Stages): Browser-Matched Orange Giovanni, Plum Beetle-Walker & Sky-Blue Winged Flyer!
        0x21, 0x0F, 0x27, 0x30,  # SP 0: Option C Pixel-Bot Super Giovanni (Orange $27, White-Cream $30, CRT Black $0F)
        0x21, 0x0F, 0x23, 0x30,  # SP 1: Browser-Matched Spiky Plum Beetle-Walker (#b062ec + pure white eyes!)
        0x21, 0x0F, 0x2C, 0x30,  # SP 2: Browser-Matched Sky-Blue Winged Flyer (#38b4cc + gleaming white wings!)
        0x21, 0x0F, 0x27, 0x38,  # SP 3: Gleaming Gold Coins, Fire/Lightning FX & Title Cursor!
        # BOSS_TYPE 1 (Mecha-King Shroom Stage): SP 1 -> Crimson-Gold Enraged Flash (EN0 hidden!), SP 2 stays Cyan Flyer!
        0x21, 0x0F, 0x27, 0x30,  # SP 0: Option C Pixel-Bot Super Giovanni
        0x21, 0x0F, 0x16, 0x38,  # SP 1: Enraged Crimson-Gold Mecha-King Flash!
        0x21, 0x0F, 0x2C, 0x30,  # SP 2: Sky-Blue Winged Flyer Minion
        0x21, 0x0F, 0x27, 0x38,  # SP 3: Gold-Crowned Mecha-King Shroom + Embers
        # BOSS_TYPE 2 (Storm-Wyvern Stage): SP 1 stays Plum Beetle-Walker, SP 2 -> Emerald-Gold Storm-Wyvern!
        0x21, 0x0F, 0x27, 0x30,  # SP 0: Option C Pixel-Bot Super Giovanni
        0x21, 0x0F, 0x23, 0x30,  # SP 1: Plum Beetle-Walker Minion
        0x21, 0x0F, 0x2A, 0x38,  # SP 2: Emerald & Gold Storm-Wyvern Titan!
        0x21, 0x0F, 0x27, 0x38,  # SP 3: Lightning Orbs, Weather Sparks & Wyvern Rage Flash!
    ])
    # Sky(0) uses Pal 3 so fluffy white clouds need ZERO attribute patching!
    asm.label("TILE_PAL_LUT"); asm.bytes([3, 0, 0, 1, 0, 2, 2, 2, 2, 1])
    asm.label("Z_LUT_8"); asm.bytes([(-2)&0xFF, (-1)&0xFF, (-1)&0xFF, 0, 0, 1, 1, 2])
    asm.label("HUD_ROW0_TEXT"); asm.bytes(_encode_text(" GIOVANNI  SCORE 000000  STG 01 "))
    asm.label("HUD_ROW1_TEXT"); asm.bytes(_encode_text(" MODE:1P   COINS:00     LIVES:3 "))
    asm.label("HUD_GAMEOVER_LBL"); asm.bytes(_encode_text("GAMEOVER"))

    # Authentic NTSC 2A03 Note Period Table (Index 0=rest, 1..15 = C4..E6)
    notes = [0, 427, 380, 338, 319, 284, 253, 226, 213, 190, 169, 159, 142, 126, 112, 106]
    asm.label("NOTE_LO"); asm.bytes([v & 0xFF for v in notes])
    asm.label("NOTE_HI"); asm.bytes([(v >> 8) & 0xFF for v in notes])
    # Original upbeat 32-step 1985 Overworld Chiptune (C-major / F / G7 bounce — 100% original melody!)
    # 1=C4 2=D4 3=E4 4=F4 5=G4 6=A4 7=B4 8=C5 9=D5 10=E5 11=F5 12=G5 13=A5 14=B5 15=C6
    asm.label("BGM_LEAD_32")
    asm.bytes([
        10, 0, 12, 10,  15, 0, 12, 0,   13, 12, 10, 8,  9, 0, 0, 0,
        11, 0, 13, 11,  12, 0, 10, 8,   9, 10, 12, 9,   8, 0, 0, 0,
    ])
    asm.label("BGM_BASS_32")
    asm.bytes([
        1, 0, 5, 0,   1, 0, 5, 3,    6, 0, 3, 0,   5, 0, 2, 0,
        4, 0, 8, 0,   1, 0, 5, 0,    5, 0, 7, 5,   1, 5, 1, 0,
    ])

    # Compact RLE-compressed Title Screen Draw Command List (incl. Attribute Table $23C0..$23FF — saves 46 B ROM!)
    t_cmds = bytearray()
    def t_put(row: int, col: int, tiles: list[int]):
        addr = 0x2000 + row * 32 + col
        t_cmds.extend([addr >> 8, addr & 0xFF, len(tiles)])
        t_cmds.extend(tiles)
    def t_rle(row: int, col: int, count: int, tile: int):
        addr = 0x2000 + row * 32 + col
        t_cmds.extend([addr >> 8, addr & 0xFF, 0x80 | count, tile])
    def t_raw_rle(addr: int, count: int, val: int):
        t_cmds.extend([addr >> 8, addr & 0xFF, 0x80 | count, val])

    # RLE Title Attribute Table ($23C0..$23FF, 100% byte-identical to old TITLE_ATTR_64!)
    t_raw_rle(0x23C0, 9, 0xFF); t_raw_rle(0x23C9, 6, 0x00)
    t_raw_rle(0x23CF, 2, 0xFF); t_raw_rle(0x23D1, 6, 0x00)
    t_raw_rle(0x23D7, 23, 0xFF); t_cmds.extend([0x23, 0xEE, 2, 0xAF, 0xFF])
    t_raw_rle(0x23F0, 8, 0x0A); t_raw_rle(0x23F8, 8, 0x00)

    sub_spec = "128KB UNROM - 0 MUL AI" if is_unrom else " 40KB NROM - 0 MUL AI "
    t_put(1, 2, _encode_text("1985 6502 NEURAL GAME ENGINE"))
    # Fluffy clouds in upper & mid sky!
    t_put(2, 2, [44, 45, 46]);  t_put(3, 2, [47, 48, 49])
    t_put(2, 26, [44, 45, 46]); t_put(3, 26, [47, 48, 49])
    t_put(13, 2, [44, 45, 46]); t_put(14, 2, [47, 48, 49])
    t_put(13, 27, [44, 45, 46]); t_put(14, 27, [47, 48, 49])
    # Solid Riveted 1985 Terracotta Signboard Plaque (rows 4..11, cols 4..27 — RLE compressed, 100% pixel-identical!)
    t_put(4, 4, [56]); t_rle(4, 5, 22, 57); t_put(4, 27, [58])
    t_put(5, 4, [59] + _encode_text("ENDLESS SUPER GIOVANNI", plaque=True) + [60])
    for blank_r in (6, 8, 10):
        t_put(blank_r, 4, [59]); t_rle(blank_r, 5, 22, 0xE0); t_put(blank_r, 27, [60])
    t_put(7, 4, [59] + _encode_text(" 1985 6502 AI EDITION ", plaque=True) + [60])
    t_put(9, 4, [59] + _encode_text(sub_spec, plaque=True) + [60])
    t_put(11, 4, [61]); t_rle(11, 5, 22, 62); t_put(11, 27, [63])
    # Interactive 1P PLAY / AI AUTO-DEMO Menu + In-Game START Overlay Hint
    t_put(14, 11, _encode_text("TOP 000000"))
    t_put(16, 10, _encode_text("1P PLAY"))
    t_put(18, 10, _encode_text("AI AUTO-DEMO"))
    t_put(20, 4, _encode_text("SELECT:MODE   START:PLAY"))
    t_put(22, 3, _encode_text("START:PAUSE/NN VIEW"))
    # Mini Overworld Horizon: Green Bushes + 2-Tile Green Warp Pipe!
    t_put(24, 4, [50, 51, 52]);  t_put(25, 4, [53, 54, 55])
    t_put(24, 15, [50, 51, 52]); t_put(25, 15, [53, 54, 55])
    t_put(22, 24, [20, 21, 24, 25]); t_put(23, 24, [22, 23, 26, 27])
    t_put(24, 24, [28, 29, 32, 33]); t_put(25, 24, [30, 31, 34, 35])
    t_cmds.append(0x00)
    asm.label("TITLE_DRAW_LIST"); asm.bytes(t_cmds)

    # ── Game Over Riveted Card & 6-Note Descending Melody Tables (50 B total!) ──
    asm.label("GO_MEL_6"); asm.bytes([1, 3, 5, 6, 7, 8])  # Plays C5->B4->A4->G4->E4->C4 as TMR counts down!
    asm.label("GO_TXT_POOL")
    asm.bytes(
        _encode_text("  GAME  OVER  ", plaque=True)    # 0..13
        + _encode_text(" PRESS START! ", plaque=True)  # 14..27
        + _encode_text(" SCORE ", plaque=True)         # 28..34
        + _encode_text(" STG:", plaque=True)           # 35..39
        + _encode_text(" CN:", plaque=True)            # 40..43
        + _encode_text(" TOP   ", plaque=True)         # 44..50
    )

    # ── Pause / 6502 Neural Network Schematic Static Tables (Nametable 1 $2400..$27FF on Jet-Black $0F CRT!) ──
    asm.label("HEX_TILES"); asm.bytes([0x40 + (ord(c) & 0x3F) for c in "0123456789ABCDEF"])
    asm.label("OVL_STATE_TXT"); asm.bytes(_encode_text("FORGINGREADY! "))
    asm.label("OVL_BOSS_TXT");  asm.bytes(_encode_text("NONE  SHROOMWYVERN"))
    asm.label("OVL_FX_TXT");    asm.bytes(_encode_text("CLEAR DUSK  STORM TWILGT"))
    asm.label("OVL_BAR_LUT");   asm.bytes([0, 2, 4, 6, 8, 10, 11, 12])
    asm.label("OVL_PTR_X");     asm.bytes([0, 80, 128, 176, 176, 136, 88, 32])
    asm.label("OVL_PTR_Y");     asm.bytes([0, 71, 71,  71,  95,  95,  95, 95])
    asm.label("OVL_STEP_TXT")
    asm.bytes(
        _encode_text("FC0 LATENT  ")
        + _encode_text("FC1 EXPAND  ")
        + _encode_text("D0 4X4 CONV ")
        + _encode_text("D1 8X8 CONV ")
        + _encode_text("D2 ARGMAX   ")
        + _encode_text("4-PASS GUARD")
        + _encode_text("STAGE READY!")
    )
    # 100% 16px-aligned hardware attributes:
    # ay=0 (0..3): Pal 0 terracotta header; ay=1 (4..7): top Pal 0, bot Pal 2 emerald schematic;
    # ay=2..3 (8..15): Pal 2 emerald circuit + progress bar; ay=4 (16..19): top Pal 3 white NOW, bot Pal 1 gold card;
    # ay=5 (20..23): Pal 1 gold telemetry card; ay=6..7 (24..29): Pal 3 crisp white controls!
    asm.label("NN_OVL_ATTR_8"); asm.bytes([0x00, 0xA0, 0xAA, 0xAA, 0x5F, 0x55, 0xFF, 0xFF])

    nn_cmds = bytearray()
    def n_put(row: int, col: int, tiles: list[int]):
        addr = 0x2400 + row * 32 + col
        nn_cmds.extend([addr >> 8, addr & 0xFF, len(tiles)])
        nn_cmds.extend(tiles)
    def n_rle(row: int, col: int, count: int, tile: int):
        addr = 0x2400 + row * 32 + col
        nn_cmds.extend([addr >> 8, addr & 0xFF, 0x80 | count, tile])
    def n_chip(s: str) -> list[int]:
        return [0x89] + _encode_text(s) + [0x8A]

    # Header Plaque (rows 1..4, cols 2..29)
    nn_spec = " 128K UNROM 0 MUL 2K RAM  " if is_unrom else "  40K NROM  0 MUL 2K RAM  "
    n_put(1, 2, [56]); n_rle(1, 3, 26, 57); n_put(1, 29, [58])
    n_put(2, 2, [59] + _encode_text(" PAUSED - 6502 NEURAL AI  ", plaque=True) + [60])
    n_put(3, 2, [59] + _encode_text(nn_spec, plaque=True) + [60])
    n_put(4, 2, [61]); n_rle(4, 3, 26, 62); n_put(4, 29, [63])

    # Visual S-Curve 5-Layer Neural Decoder Schematic (rows 6..13, cols 2..29, 100% centered, Pal 2 Emerald!)
    n_put(6, 3, _encode_text("LIVE 5-LAYER LEVEL DECODER"))
    n_put(7, 2, [0x80]); n_rle(7, 3, 26, 0x81); n_put(7, 29, [0x82])
    n_put(8, 2, [0x83]); n_put(8, 6, n_chip("Z") + [0x86] + n_chip("FC0") + [0x86] + n_chip("FC1") + [0x86] + n_chip("D0")); n_put(8, 29, [0x8D])
    n_put(9, 2, [0x83]); n_put(9, 6, _encode_text("16B")); n_put(9, 11, _encode_text("32C")); n_put(9, 17, _encode_text("2X2")); n_put(9, 23, _encode_text("4X4")); n_put(9, 29, [0x8D])
    n_put(10, 2, [0x83]); n_put(10, 23, [0x88]); n_put(10, 29, [0x8D])
    n_put(11, 2, [0x83]); n_put(11, 5, n_chip("MAP") + [0x87] + n_chip("GRD") + [0x87] + n_chip("D2") + [0x87] + n_chip("D1")); n_put(11, 29, [0x8D])
    n_put(12, 2, [0x83]); n_put(12, 5, _encode_text("14X16")); n_put(12, 12, _encode_text("4PS")); n_put(12, 18, _encode_text("ARG")); n_put(12, 23, _encode_text("8X8")); n_put(12, 29, [0x8D])
    n_put(13, 2, [0x84]); n_rle(13, 3, 26, 0x81); n_put(13, 29, [0x85])

    # Live Chunky 12-Segment Progress Bar + Plain-English Active Step (rows 15..16)
    n_put(15, 2, _encode_text("FORGE:"))
    n_rle(15, 9, 12, 0x8B)
    n_put(16, 2, _encode_text("NOW  :"))

    # Framed Golden Live Telemetry Card (rows 18..23, cols 2..29, Swiss-grid col-10 aligned, Pal 1 Gold!)
    n_put(18, 2, [0x80]); n_rle(18, 3, 26, 0x81); n_put(18, 29, [0x82])
    n_put(19, 2, [0x83]); n_put(19, 4, _encode_text("STG :")); n_put(19, 13, _encode_text("DIFF:")); n_put(19, 21, _encode_text("MODE:")); n_put(19, 29, [0x8D])
    n_put(20, 2, [0x83]); n_put(20, 4, _encode_text("BOSS:")); n_put(20, 17, _encode_text("FX:")); n_put(20, 29, [0x8D])
    n_put(21, 2, [0x83]); n_put(21, 4, _encode_text("SEED:")); n_put(21, 29, [0x8D])
    n_put(22, 2, [0x83]); n_put(22, 4, _encode_text("RAM : 1970/2048B 1.79MHZ")); n_put(22, 29, [0x8D])
    n_put(23, 2, [0x84]); n_rle(23, 3, 26, 0x81); n_put(23, 29, [0x85])

    # Crisp White Controls Footer (rows 25..26, Pal 3 White!)
    n_put(25, 3, _encode_text("START:RESUME   SEL:1P/AI"))
    n_put(26, 3, _encode_text("A:FORGE LIVE   B:NEXT STG"))
    nn_cmds.append(0x00)
    asm.label("NN_OVL_DRAW_LIST"); asm.bytes(nn_cmds)

    bias_list = [("FC0", b_fc0), ("D0", b_d0)] if is_unrom else [("FC0", b_fc0), ("FC1", b_fc1_nhwc), ("D0", b_d0)]
    for name, arr in bias_list:
        asm.label(f"B_{name}_LO"); asm.bytes([int(v) & 0xFF for v in arr])
        asm.label(f"B_{name}_HI"); asm.bytes([(int(v) >> 8) & 0xFF for v in arr])

    # D0 tap plan (16 pixels)
    d0_pd, d0_po = bytearray(), []
    for oy in range(4):
        ky0 = (oy + 1) & 1; ky1 = ky0 + 2; iy0 = (oy + 1 - ky0) >> 1; iy1 = (oy + 1 - ky1) >> 1
        for ox in range(4):
            kx0 = (ox + 1) & 1; kx1 = kx0 + 2; ix0 = (ox + 1 - kx0) >> 1; ix1 = (ox + 1 - kx1) >> 1
            d0_po.append(len(d0_pd))
            for iy, ky in ((iy0, ky0), (iy1, ky1)):
                if 0 <= iy < 2:
                    for ix, kx in ((ix0, kx0), (ix1, kx1)):
                        if 0 <= ix < 2:
                            d0_pd.extend([iy * 2 + ix, ky * 4 + kx])
            d0_pd.append(0xFF)
    asm.label("D0_PLAN_OFF"); asm.bytes(d0_po)
    asm.label("D0_PLAN_DATA"); asm.bytes(d0_pd)
    asm.label("D0_IN_LO"); asm.bytes([(BUF_B + i * 32) & 0xFF for i in range(4)])
    asm.label("D0_IN_HI"); asm.bytes([(BUF_B + i * 32) >> 8 for i in range(4)])
    asm.label("D1_IN_LO"); asm.bytes([(BUF_A + i * 24) & 0xFF for i in range(16)])
    asm.label("D1_IN_HI"); asm.bytes([(BUF_A + i * 24) >> 8 for i in range(16)])
    asm.label("D2_IN_LO"); asm.bytes([(BUF_B + i * 12) & 0xFF for i in range(64)])
    asm.label("D2_IN_HI"); asm.bytes([(BUF_B + i * 12) >> 8 for i in range(64)])


def _validate_weight_domain(name: str, arr: np.ndarray, allowed: set[int]) -> None:
    uniq = {int(x) for x in np.unique(arr)}
    if not uniq.issubset(allowed):
        raise RuntimeError(f"Weight tensor {name} contains unsupported values {sorted(uniq - allowed)} (allowed: {sorted(allowed)})")


def _pack_2bit_ternary(vec) -> bytearray:
    """Pack 4 ternary weights {-1,0,+1} per byte: 0->0, +1->1, -1->2."""
    pk = bytearray()
    for i in range(0, len(vec), 4):
        b = 0
        for k in range(4):
            v = int(vec[i + k])
            if v == 1:
                code = 1
            elif v == -1:
                code = 2
            elif v == 0:
                code = 0
            else:
                raise RuntimeError(f"Non-ternary weight {v} in 2-bit packer")
            b |= (code << (k * 2))
        pk.append(b)
    return pk


def _emit_fc0_fc1_tables(asm: Asm6502, w_fc0, w_fc1_nhwc, emit_fc1_stream: bool = True, unroll_zd: bool = False):
    # H10/H11: Flat contiguous fixed-stride arrays (or unrolled Z+D functions on UNROM Bank 0!)
    if unroll_zd:
        zd_lbls = []
        for o in range(32):
            lbl = f"FC0_ZD_{o:02d}"
            zd_lbls.append(lbl)
            asm.label(lbl)
            asm.op("LDA", "imm", 0x80)
            for i in range(16):
                v = int(w_fc0[o, i])
                if v == 1:
                    asm.op("CLC"); asm.op("ADC", "zp", Z_BASE + i)
                elif v == -1:
                    asm.op("SEC"); asm.op("SBC", "zp", Z_BASE + i)
            asm.op("STA", "zp", TMP2)
            d_nz = [(i, int(w_fc0[o, 336 + i])) for i in range(8) if int(w_fc0[o, 336 + i]) != 0]
            if d_nz:
                asm.op("LDA", "zp", DIFF_LVL)
                for idx_k, (i, v) in enumerate(d_nz):
                    asm.op("CMP", "imm", i + 1); asm.op("BCC", "rel", f"fzd_r_{o}")
                    asm.op("INC" if v == 1 else "DEC", "zp", TMP2)
                asm.label(f"fzd_r_{o}")
            asm.op("RTS")
        _emit_ptr_table(asm, "FC0_ZD", zd_lbls)
    else:
        asm.label("W_FC0_Z_ALL")
        for o in range(32):
            asm.bytes(_pack_2bit_ternary(w_fc0[o, :16]))
        asm.label("W_FC0_D_ALL")
        for o in range(32):
            asm.bytes(_pack_2bit_ternary(w_fc0[o, 336:344]))
    asm.label("W_FC0_E_ALL")
    for o in range(32):
        ew = w_fc0[o, 16:336].reshape(10, 32)
        pk = bytearray()
        for t in range(10):
            # grp=0 (EDGE_BASE[0..3] == 0 sky pad) is folded into b_fc0 -> emit only grp=1..7 (70 B/oc)!
            for grp in range(1, 8):
                b = 0
                for k in range(4):
                    v = int(ew[t, grp * 4 + k])
                    b |= ((1 if v == 1 else (2 if v == -1 else 0)) << (k * 2))
                pk.append(b)
        asm.bytes(pk)
    if emit_fc1_stream:
        asm.label("W_FC1_2BIT")
        for o in range(128):
            asm.bytes(_pack_2bit_ternary(w_fc1_nhwc[o]))


def build_nrom40k(npz_path: Path, out_nes: Path) -> dict:
    d = np.load(npz_path)
    w_fc0, w_fc1, w_d0, w_d1, w_d2 = d["w_fc0"], d["w_fc1"], d["w_d0"], d["w_d1"], d["w_d2"]
    b_fc0, b_fc1, b_d0, b_d1, b_d2 = d["b_fc0"], d["b_fc1"], d["b_d0"], d["b_d1"], d["b_d2"]
    for nm, arr, dom in [
        ("w_fc0", w_fc0, {-1, 0, 1}),
        ("w_fc1", w_fc1, {-1, 0, 1}),
        ("w_d0", w_d0, {-1, 0, 1}),
        ("w_d1", w_d1, {-1, 0, 1}),
        ("w_d2", w_d2, {-2, -1, 0, 1, 2}),
    ]:
        _validate_weight_domain(f"nrom40k.{nm}", arr, dom)
    # H8: Fold constant sky-pad EDGE_BASE[0..3] == 0 contribution into b_fc0!
    b_fc0_eff = b_fc0.astype(np.int32) + w_fc0[:, 16:20].astype(np.int32).sum(axis=1)
    for nm, b_arr in [("b_fc0_eff", b_fc0_eff), ("b_fc1", b_fc1), ("b_d0", b_d0), ("b_d1", b_d1), ("b_d2", b_d2)]:
        if int(b_arr.min()) < -32768 or int(b_arr.max()) > 32767:
            raise RuntimeError(f"Bias {nm} out of signed 16-bit range: [{b_arr.min()}, {b_arr.max()}]")
    sh_fc0, sh_fc1, sh_d0, sh_d1 = int(d["sh_fc0"][0]), int(d["sh_fc1"][0]), int(d["sh_d0"][0]), int(d["sh_d1"][0])
    w_fc1_nhwc = np.transpose(w_fc1.reshape(32, 2, 2, 32), (1, 2, 0, 3)).reshape(128, 32)
    b_fc1_nhwc = np.transpose(b_fc1.reshape(32, 2, 2), (1, 2, 0)).reshape(128)

    # H10b: Priority order by exact cyc/B ROI:
    #   1) 40/40 Inlined D2_FINISH (34-75 cyc/B — beats EVERY D0 tap!)
    #   2) 0/1 Knapsack DP for NROM-40K Hybrid D0 taps (up to 33.6 cyc/B)
    d0_exec_cnt = [1, 2, 2, 1, 2, 4, 4, 2, 2, 4, 4, 2, 1, 2, 2, 1]
    d0_2bit_taps = {0, 3, 12, 15}  # 4 cold corner taps (exec 1x/screen -> +810 B PRG for only +0.03s!)
    # Probe base size (0 inlined D2_FINISH) and promote heaviest cold edge D0 taps to 2-bit ONLY if needed to fit 32,762 B!
    probe_min = Asm6502(origin=0x8000)
    _emit_common_engine(probe_min, sh_fc0, sh_fc1, sh_d0, sh_d1, b_fc0_eff, b_fc1_nhwc, b_d0, b_d1, b_d2, is_unrom=False, d0_unrolled=False, d0_hybrid=False)
    _emit_fc0_fc1_tables(probe_min, w_fc0, w_fc1_nhwc)
    _emit_d1_fused_parity_bank(probe_min, w_d1, b_d1, sh_d1, inline_finish=False)
    _emit_d2_fused_parity_bank(probe_min, w_d2, b_d2, inline_fin_count=0)
    edge_cands = sorted([1, 2, 4, 7, 8, 11, 13, 14], key=lambda t: int((w_d0[:, :, t >> 2, t & 3] != 0).sum()), reverse=True)
    while True:
        d0_spr_tmp = sum((24 * 8) if t in d0_2bit_taps else (int((w_d0[:, :, t >> 2, t & 3] != 0).sum()) + 48) for t in range(16))
        if len(probe_min.buf) + d0_spr_tmp + 16 * 3 <= 32762 or not edge_cands:
            break
        d0_2bit_taps.add(edge_cands.pop(0))
    d0_unr_cost, d0_spr_cost, d0_val = {}, {}, {}
    for tap in range(16):
        ky, kx = tap >> 2, tap & 3
        p = Asm6502(origin=0x8000); _emit_unrolled_tap_fn(p, "d0", w_d0, tap, 32, 24)
        d0_unr_cost[tap] = len(p.buf)
        nnz = int((w_d0[:, :, ky, kx] != 0).sum())
        d0_spr_cost[tap] = (24 * 8) if tap in d0_2bit_taps else (nnz + 48)
        d0_val[tap] = d0_exec_cnt[tap] * (24 * 850 if tap in d0_2bit_taps else (nnz * 21 + 24 * 30))

    # Probe base size WITH 40/40 inlined D2_FINISH already reserved!
    probe_asm = Asm6502(origin=0x8000)
    _emit_common_engine(probe_asm, sh_fc0, sh_fc1, sh_d0, sh_d1, b_fc0_eff, b_fc1_nhwc, b_d0, b_d1, b_d2, is_unrom=False, d0_unrolled=False, d0_hybrid=True)
    _emit_fc0_fc1_tables(probe_asm, w_fc0, w_fc1_nhwc)
    _emit_d1_fused_parity_bank(probe_asm, w_d1, b_d1, sh_d1, inline_finish=False)
    _emit_d2_fused_parity_bank(probe_asm, w_d2, b_d2, inline_fin_count=40)
    base_size = len(probe_asm.buf) + sum(d0_spr_cost.values()) + 16 * 5  # D0_FN + D0_STR + D0_IS_2BIT tables
    headroom = max(0, 32762 - base_size)
    dp_val = [0] * (headroom + 1)
    dp_mask = [0] * (headroom + 1)
    for tap in range(16):
        cost = d0_unr_cost[tap] - d0_spr_cost[tap]
        val = d0_val[tap]
        if cost <= headroom:
            for c in range(headroom, cost - 1, -1):
                nv = dp_val[c - cost] + val
                if nv > dp_val[c]:
                    dp_val[c] = nv
                    dp_mask[c] = dp_mask[c - cost] | (1 << tap)
    best_mask = dp_mask[headroom]
    unrolled_d0_taps: set[int] = {t for t in range(16) if (best_mask >> t) & 1}
    use_d0_hybrid = bool(unrolled_d0_taps)

    asm = Asm6502(origin=0x8000)
    _emit_common_engine(asm, sh_fc0, sh_fc1, sh_d0, sh_d1, b_fc0_eff, b_fc1_nhwc, b_d0, b_d1, b_d2, is_unrom=False, d0_unrolled=False, d0_hybrid=use_d0_hybrid)
    _emit_fc0_fc1_tables(asm, w_fc0, w_fc1_nhwc)

    d0_fn_lo, d0_fn_hi, d0_sl = [], [], []
    for tap in range(16):
        if tap in unrolled_d0_taps:
            l = f"D0_FN_{tap:02d}"; asm.label(l)
            _emit_unrolled_tap_fn(asm, "d0", w_d0, tap, 32, 24)
            d0_fn_lo.append(l); d0_fn_hi.append(l)
            d0_sl.append(None)
        else:
            ky, kx = tap >> 2, tap & 3
            l = f"W_D0_T_{tap:02d}"; asm.label(l)
            if tap in d0_2bit_taps:
                for oc in range(24):
                    asm.bytes(_pack_2bit_ternary(w_d0[:, oc, ky, kx]))
            else:
                for oc in range(24):
                    wv = w_d0[:, oc, ky, kx]
                    pos = [int(i) for i in range(32) if wv[i] == 1]
                    neg = [int(i) for i in range(32) if wv[i] == -1]
                    asm.bytes(pos + [0x80] + neg + [0x80])
            d0_fn_lo.append(None); d0_fn_hi.append(None)
            d0_sl.append(l)
    asm.label("D0_IS_2BIT"); asm.bytes([1 if t in d0_2bit_taps else 0 for t in range(16)])
    if use_d0_hybrid:
        asm.label("D0_FN_LO")
        for l in d0_fn_lo:
            if l is None: asm.buf.append(0)
            else: asm.fixups.append((len(asm.buf), "lo8", l, 0)); asm.buf.append(0)
        asm.label("D0_FN_HI")
        for l in d0_fn_hi:
            if l is None: asm.buf.append(0)
            else: asm.fixups.append((len(asm.buf), "hi8", l, 0)); asm.buf.append(0)
    asm.label("D0_STR_LO")
    for l in d0_sl:
        if l is None: asm.buf.append(0)
        else: asm.fixups.append((len(asm.buf), "lo8", l, 0)); asm.buf.append(0)
    asm.label("D0_STR_HI")
    for l in d0_sl:
        if l is None: asm.buf.append(0)
        else: asm.fixups.append((len(asm.buf), "hi8", l, 0)); asm.buf.append(0)

    # H6/H9: Fused 4-Tap Parity D1 + Auto-Inlined D2_FINISH filling ALL remaining 1985 ROM bytes (34-75 cyc/B)!
    _emit_d1_fused_parity_bank(asm, w_d1, b_d1, sh_d1, inline_finish=False)
    cur_len_before_d2 = len(asm.buf)
    best_inline_fin = -1
    for k_fin in range(40, -1, -1):
        p_d2 = Asm6502(origin=0x8000)
        _emit_d2_fused_parity_bank(p_d2, w_d2, b_d2, inline_fin_count=k_fin)
        if cur_len_before_d2 + len(p_d2.buf) <= 32762:
            best_inline_fin = k_fin
            break
    if best_inline_fin < 0:
        raise RuntimeError(f"NROM-256 overflow even with 0 inlined D2_FINISH: {cur_len_before_d2 + len(p_d2.buf)} > 32762")
    _emit_d2_fused_parity_bank(asm, w_d2, b_d2, inline_fin_count=best_inline_fin)
    print(f"[NROM-40K] Hybrid D0 unrolled {len(unrolled_d0_taps)}/16 taps: {sorted(unrolled_d0_taps)} | Inlined D2_FINISH: {best_inline_fin}/40")

    prg_body = asm.resolve()
    used = len(prg_body)
    print(f"[NROM-40K] PRG-ROM: {used:,} / 32,762 bytes ({100.0*used/32768:.1f}% of 1985 32 KB NROM-256)")
    if used > 32762:
        raise RuntimeError(f"NROM-256 overflow: {used} > 32762")
    prg = bytearray(32768); prg[:used] = prg_body
    struct.pack_into("<HHH", prg, 0x7FFA, asm.labels["NMI_RTI"], asm.labels["RESET"], asm.labels["IRQ_RTI"])
    hdr = b"NES\x1a" + bytes([2, 1, 0x01, 0x00, 0, 0, 0, 0, 0, 0, 0, 0])
    out_nes.write_bytes(hdr + prg + build_chr_rom())
    print(f"✅ Built PLAYABLE 1985 NROM-256 ROM: {out_nes.name} ({out_nes.stat().st_size:,} B)")
    prof = [asm.labels[k] for k in ("RUN_FC0", "RUN_FC1", "RUN_D0", "RUN_D1", "RUN_D2_ARGMAX", "REPAIR_COMPLETE_6502", "UPDATE_PREV_EDGE", "UPLOAD_TO_PPU")]
    return {"mapper": 0, "prg_used_bytes": used, "prg_cap_bytes": 32768, "chr_is_ram": False, "rom_bytes": out_nes.stat().st_size, "prof_addrs": prof}


def build_unrom128k(npz_path: Path, out_nes: Path) -> dict:
    """
    Build 128 KB Stock 1986 UNROM-128 (Mapper 2: 8 x 16 KB PRG banks + 8 KB CHR-RAM — exact Mega Man / Castlevania / Contra PCB!
    STILL 2 KB internal NES RAM ONLY, ZERO custom chips, ZERO multiplications!):
      - Bank 0 ($8000-$BFFF): FC0 tables + 100% Inlined Fused 4-Tap Parity D2!
      - Banks 1..3 ($8000-$BFFF): 100% UNROLLED D0 opcodes!
      - Bank 4 ($8000-$BFFF): 100% Inlined Fused 4-Tap Parity D1!
      - Bank 5 ($8000-$BFFF): 100% UNROLLED FC1 opcodes!
      - Bank 6 ($8000-$9FFF): 8 KB 2bpp CHR Pattern Tables (uploaded into stock UNROM CHR-RAM at RESET!)
      - Bank 7 ($C000-$FFFF, fixed): Complete 6502 Engine + Guardrail + Playable Giovanni + Neural Bosses/FX + 4-ch APU!
    """
    d = np.load(npz_path)
    w_fc0, w_fc1, w_d0, w_d1, w_d2 = d["w_fc0"], d["w_fc1"], d["w_d0"], d["w_d1"], d["w_d2"]
    b_fc0, b_fc1, b_d0, b_d1, b_d2 = d["b_fc0"], d["b_fc1"], d["b_d0"], d["b_d1"], d["b_d2"]
    for nm, arr, dom in [
        ("w_fc0", w_fc0, {-1, 0, 1}),
        ("w_fc1", w_fc1, {-2, -1, 0, 1, 2}),
        ("w_d0", w_d0, {-2, -1, 0, 1, 2}),
        ("w_d1", w_d1, {-2, -1, 0, 1, 2}),
        ("w_d2", w_d2, {-2, -1, 0, 1, 2}),
    ]:
        _validate_weight_domain(f"unrom128k.{nm}", arr, dom)
    b_fc0_eff = b_fc0.astype(np.int32) + w_fc0[:, 16:20].astype(np.int32).sum(axis=1)
    for nm, b_arr in [("b_fc0_eff", b_fc0_eff), ("b_fc1", b_fc1), ("b_d0", b_d0), ("b_d1", b_d1), ("b_d2", b_d2)]:
        if int(b_arr.min()) < -32768 or int(b_arr.max()) > 32767:
            raise RuntimeError(f"Bias {nm} out of signed 16-bit range: [{b_arr.min()}, {b_arr.max()}]")
    sh_fc0, sh_fc1, sh_d0, sh_d1 = int(d["sh_fc0"][0]), int(d["sh_fc1"][0]), int(d["sh_d0"][0]), int(d["sh_d1"][0])
    w_fc1_nhwc = np.transpose(w_fc1.reshape(32, 2, 2, 32), (1, 2, 0, 3)).reshape(128, 32)
    b_fc1_nhwc = np.transpose(b_fc1.reshape(32, 2, 2), (1, 2, 0)).reshape(128)

    banks_raw: list[bytes] = [b""] * 8

    # Bank 0 ($8000-$BFFF): Unrolled FC0 Z+D + FC0 E tables + Fused 4-Tap Parity D2 (100% Inlined D2_FINISH 40/40!)
    b0 = Asm6502(origin=0x8000)
    _emit_fc0_fc1_tables(b0, w_fc0, w_fc1_nhwc, emit_fc1_stream=False, unroll_zd=True)
    _emit_d2_fused_parity_bank(b0, w_d2, b_d2, inline_fin_count=40)
    b0_raw = b0.resolve()
    if len(b0_raw) > 16384:
        raise RuntimeError(f"UNROM Bank 0 overflow: {len(b0_raw)} > 16384")
    banks_raw[0] = b0_raw

    # H9: Sparse-skipped 16-tap unrolled D0 across Banks 1..3 (skips 75% border OOB taps!)
    def pack_unrolled_layer(tag: str, w_iohw: np.ndarray, in_c: int, out_c: int, start_bank: int, max_bank: int):
        cur_bank = start_bank
        cur_asm = Asm6502(origin=0x8000)
        fn_lo, fn_hi, fn_bnk = [], [], []
        for tap in range(16):
            probe = Asm6502(origin=0x8000)
            _emit_unrolled_tap_fn(probe, tag, w_iohw, tap, in_c, out_c)
            if len(cur_asm.buf) + len(probe.buf) > 16384:
                banks_raw[cur_bank] = cur_asm.resolve()
                cur_bank += 1
                if cur_bank > max_bank:
                    raise RuntimeError(f"UNROM bank overflow packing {tag} tap {tap} (cur_bank={cur_bank} > {max_bank})")
                cur_asm = Asm6502(origin=0x8000)
            addr = cur_asm.pc
            cur_asm.label(f"{tag.upper()}_FN_{tap:02d}")
            _emit_unrolled_tap_fn(cur_asm, tag, w_iohw, tap, in_c, out_c)
            fn_lo.append(addr & 0xFF)
            fn_hi.append((addr >> 8) & 0xFF)
            fn_bnk.append(cur_bank)
        banks_raw[cur_bank] = cur_asm.resolve()
        return fn_lo, fn_hi, fn_bnk, cur_bank

    d0_lo, d0_hi, d0_bnk, d0_last_bank = pack_unrolled_layer("d0", w_d0, 32, 24, start_bank=1, max_bank=3)
    d1_bank = d0_last_bank + 1
    fc1_bank = d1_bank + 1
    if fc1_bank >= 6:
        raise RuntimeError(f"UNROM bank overflow: Bank 6 is reserved for 8 KB CHR-RAM upload (fc1_bank={fc1_bank})")
    b_d1_asm = Asm6502(origin=0x8000)
    _emit_d1_fused_parity_bank(b_d1_asm, w_d1, b_d1, sh_d1, inline_finish=True)
    b_d1_raw = b_d1_asm.resolve()
    if len(b_d1_raw) > 16384:
        raise RuntimeError(f"Fused D1 bank overflow: {len(b_d1_raw)} > 16384")
    banks_raw[d1_bank] = b_d1_raw

    # Auto-size FC1 inline finish to fill Bank 5 up to 16,384 B!
    best_fc1_fin = 0
    for k_fc1 in range(128, -1, -1):
        p_fc1 = Asm6502(origin=0x8000)
        _emit_fc1_unrolled_bank(p_fc1, w_fc1_nhwc, b_fc1_nhwc, sh_fc1, inline_fin_limit=k_fc1)
        if len(p_fc1.buf) <= 16384:
            best_fc1_fin = k_fc1
            break
    b_fc1_asm = Asm6502(origin=0x8000)
    _emit_fc1_unrolled_bank(b_fc1_asm, w_fc1_nhwc, b_fc1_nhwc, sh_fc1, inline_fin_limit=best_fc1_fin)
    b_fc1_raw = b_fc1_asm.resolve()
    if len(b_fc1_raw) > 16384:
        raise RuntimeError(f"Unrolled FC1 bank overflow: {len(b_fc1_raw)} > 16384")
    banks_raw[fc1_bank] = b_fc1_raw

    # Bank 6 ($8000-$9FFF): Store full 8,192-byte CHR pattern table for authentic stock UNROM CHR-RAM upload at RESET!
    chr_bytes = build_chr_rom()
    if len(chr_bytes) != 8192:
        raise RuntimeError(f"CHR pattern table must be exactly 8192 bytes, got {len(chr_bytes)}")
    banks_raw[6] = chr_bytes

    # Fixed Bank 7 ($C000-$FFFF): Complete Engine + Guardrail + Playable Giovanni + APU SFX!
    ext_labels = {}
    for k in ("FC0_ZD_LO", "FC0_ZD_HI", "W_FC0_E_ALL"):
        ext_labels[k] = b0.labels[k]
    for p in range(4):
        ext_labels[f"D2_PAR_{p}"] = b0.labels[f"D2_PAR_{p}"]
        ext_labels[f"D1_PAR_{p}"] = b_d1_asm.labels[f"D1_PAR_{p}"]
    ext_labels["FC1_UNROLLED_FN"] = b_fc1_asm.labels["FC1_UNROLLED_FN"]
    ext_labels["__DATA_D0_FN_LO"] = d0_lo
    ext_labels["__DATA_D0_FN_HI"] = d0_hi
    ext_labels["__DATA_D0_FN_BANK"] = d0_bnk

    b7 = Asm6502(origin=0xC000)
    _emit_common_engine(b7, sh_fc0, sh_fc1, sh_d0, sh_d1, b_fc0_eff, b_fc1_nhwc, b_d0, b_d1, b_d2, is_unrom=True, d0_unrolled=True, ext_labels=ext_labels, d1_bank=d1_bank, fc1_bank=fc1_bank)
    b7_raw = b7.resolve()
    if len(b7_raw) > 16378:
        raise RuntimeError(f"Fixed Bank 7 overflow: {len(b7_raw)} > 16378")
    banks_raw[7] = b7_raw

    prg_128k = bytearray(131072)
    for bi, raw in enumerate(banks_raw):
        prg_128k[bi * 16384 : bi * 16384 + len(raw)] = raw
    struct.pack_into("<HHH", prg_128k, 0x1FFFA, b7.labels["NMI_RTI"], b7.labels["RESET"], b7.labels["IRQ_RTI"])

    # iNES 1.0 Mapper 2 (Stock 1986 UNROM-128): 8x16KB PRG, 0x8KB CHR-ROM (8 KB CHR-RAM on PCB!), flags6 = 0x21 (Mapper 2, vertical mirroring)
    hdr = b"NES\x1a" + bytes([8, 0, 0x21, 0x00, 0, 0, 0, 0, 0, 0, 0, 0])
    out_nes.write_bytes(hdr + prg_128k)
    used = sum(len(x) for x in banks_raw)
    bank_str = ", ".join(f"B{i}={len(x):,}" for i, x in enumerate(banks_raw) if len(x) > 0)
    print(f"[UNROM-128K] PRG-ROM (incl. 8 KB CHR in B6): {used:,} / 131,072 B ({100.0*used/131072:.1f}% of stock 1986 128 KB UNROM + 8 KB CHR-RAM | {bank_str})")
    print(f"✅ Built PLAYABLE 1986 Stock UNROM-128 ROM: {out_nes.name} ({out_nes.stat().st_size:,} B)")
    prof = [b7.labels[k] for k in ("RUN_FC0", "RUN_FC1", "RUN_D0", "RUN_D1", "RUN_D2_ARGMAX", "REPAIR_COMPLETE_6502", "UPDATE_PREV_EDGE", "UPLOAD_TO_PPU")]
    return {"mapper": 2, "prg_used_bytes": used, "prg_cap_bytes": 131072, "chr_is_ram": True, "d0_unrolled": True, "d1_unrolled": True, "d2_unrolled": True, "rom_bytes": out_nes.stat().st_size, "prof_addrs": prof}


# Backward-compatible alias
build_unrom136k = build_unrom128k


def verify_roms_parity_and_playtest(num_screens: int = 8, out_dir: Path = NES_DIR) -> dict:
    """
    Compile nes6502_emu.c (-O3 -Wall -Wextra -Werror) and verify BOTH shipped ROMs against
    the exact Python reference (identical $1985 16-bit LFSR, edge chaining, and difficulty schedule)
    for BOTH raw pre-guardrail neural argmax AND repaired guardrail output, plus 3-screen live playtest
    confirming Giovanni jump/movement AND Stage-3 Mecha-King Shroom leap -> landing -> shake -> projectile!
    """
    import json
    import subprocess
    import tempfile

    sys.path.insert(0, str(NES_DIR))
    from train_nes6502 import repair_6502_complete, run_exact_6502_forward_u5

    def _rom_lfsr_next(state: int) -> tuple[int, int]:
        lsb = state & 1
        state >>= 1
        if lsb:
            state ^= 0xB400
        return state, state & 0xFF

    z_lut = np.array([-2, -1, -1, 0, 0, 1, 1, 2], dtype=np.int32)
    emu_src = NES_DIR / "nes6502_emu.c"
    results = {}

    with tempfile.TemporaryDirectory(prefix="nes6502_verify_") as td:
        td_p = Path(td)
        emu_bin = td_p / "nes6502_emu"
        cc = os.environ.get("CC") or shutil.which("clang") or shutil.which("gcc")
        if not cc:
            raise RuntimeError("No C compiler (CC / clang / gcc) found to build nes6502_emu.c")
        subprocess.run([cc, "-O3", "-Wall", "-Wextra", "-Werror", str(emu_src), "-o", str(emu_bin)], check=True)

        targets = [
            ("nrom40k", CKPT_DIR / "nes6502_nrom32_v2.npz", out_dir / "super_giovanni_1985_nrom40k.nes"),
            ("unrom128k", CKPT_DIR / "nes6502_unrom64_v2.npz", out_dir / "super_giovanni_1986_unrom128k.nes"),
        ]
        for tag, npz_p, rom_p in targets:
            if not rom_p.exists():
                raise RuntimeError(f"Missing ROM to verify: {rom_p}")
            d = np.load(npz_p)
            int_model = {
                "weights": {k: d[f"w_{k}"].astype(np.int32) for k in ("fc0", "fc1", "d0", "d1", "d2")},
                "biases": {k: d[f"b_{k}"].astype(np.int32) for k in ("fc0", "fc1", "d0", "d1", "d2")},
                "shifts": {k: int(d[f"sh_{k}"][0]) for k in ("fc0", "fc1", "d0", "d1")},
            }
            int_model["shifts"]["d2"] = 0

            # 1) Exact parity run (N screens)
            p_res = subprocess.run(
                [str(emu_bin), str(rom_p), str(td_p / tag), str(num_screens)],
                check=True,
                capture_output=True,
                text=True,
            )
            p_data = json.loads(p_res.stdout)
            screens = p_data["screens"]
            if len(screens) != num_screens:
                raise RuntimeError(f"[{tag}] Expected {num_screens} screens, got {len(screens)}")

            lfsr = 0x1985
            diff_lvl = 3
            edge_ids = np.zeros(32, dtype=np.uint8)
            edge_ids[28:32] = 1
            raw_matches = rep_matches = total_tiles = 0

            for si, sc in enumerate(screens):
                z_int = np.zeros(16, dtype=np.int32)
                for zi in range(16):
                    lfsr, byte_val = _rom_lfsr_next(lfsr)
                    z_int[zi] = z_lut[byte_val & 7]
                py_raw = run_exact_6502_forward_u5(int_model, z_int, edge_ids, diff_lvl)
                py_rep = repair_6502_complete(py_raw)

                emu_raw = np.frombuffer(Path(sc["raw_tiles_bin"]).read_bytes(), dtype=np.uint8).reshape(14, 16)
                emu_rep = np.frombuffer(Path(sc["tiles_bin"]).read_bytes(), dtype=np.uint8).reshape(14, 16)

                rm = int((py_raw == emu_raw).sum())
                pm = int((py_rep == emu_rep).sum())
                raw_matches += rm
                rep_matches += pm
                total_tiles += 224
                if rm != 224 or pm != 224:
                    raise RuntimeError(f"[{tag}] Screen {si} PARITY MISMATCH: raw={rm}/224, repaired={pm}/224!")
                expected_z_hex = "".join(f"{int(v) & 0xFF:02X}" for v in z_int)
                if sc.get("z_hex") != expected_z_hex:
                    raise RuntimeError(f"[{tag}] Screen {si} Z_BASE ($E0..$EF) corrupted! got={sc.get('z_hex')} want={expected_z_hex}")
                if int(sc.get("bad_ppu_writes", 0)) != 0:
                    raise RuntimeError(f"[{tag}] Screen {si} had {sc['bad_ppu_writes']} mid-frame PPU/OAM writes!")
                if int(sc.get("bad_oam_enables", 0)) != 0:
                    raise RuntimeError(f"[{tag}] Screen {si} had {sc['bad_oam_enables']} decayed/dirty 2C02G OAM enables!")

                # Exact UPDATE_PREV_EDGE + difficulty wrap 3..7 -> 2..7
                edge_ids[:4] = 0
                for r in range(14):
                    edge_ids[4 + r * 2] = py_rep[r, 14]
                    edge_ids[4 + r * 2 + 1] = py_rep[r, 15]
                diff_lvl = 2 if diff_lvl + 1 == 8 else diff_lvl + 1
                if si == 0 and "start_pl_frame" in sc:
                    sf = int(sc["start_pl_frame"]) & 0xFF
                    lfsr = (lfsr & 0xFF00) | (((lfsr & 0xFF) ^ sf) | 1)

            # 2) Interactive 3-screen Playtest (incl. Stage 3 Boss + UNROM CHR-RAM byte-for-byte parity!)
            pt_res = subprocess.run(
                [str(emu_bin), str(rom_p), str(td_p / f"{tag}_pt"), "playtest"],
                check=True,
                capture_output=True,
                text=True,
            )
            pt_data = json.loads(pt_res.stdout)["screens"][0]
            if pt_data["screens_reached"] < 4 or pt_data["giovanni_max_x"] < 230 or pt_data["giovanni_min_y"] >= 191:
                raise RuntimeError(f"[{tag}] Playtest movement/jump FAILED: {pt_data}")
            if not pt_data["boss_spawned_proj"]:
                raise RuntimeError(f"[{tag}] Stage-3 Boss failed to fire projectile: {pt_data}")
            if pt_data["boss_saw_leap"] and not pt_data["boss_landed_shake"]:
                raise RuntimeError(f"[{tag}] Mecha-King Shroom leaped but failed to land & trigger seismic shake: {pt_data}")
            if int(pt_data.get("bad_ppu_writes", 0)) != 0:
                raise RuntimeError(f"[{tag}] Playtest had {pt_data['bad_ppu_writes']} mid-frame PPU/OAM writes!")
            if int(pt_data.get("bad_oam_enables", 0)) != 0:
                raise RuntimeError(f"[{tag}] Playtest had {pt_data['bad_oam_enables']} decayed/dirty 2C02G OAM enables!")
            chr_dump = Path(pt_data["chr_bin"]).read_bytes()
            if chr_dump != build_chr_rom():
                raise RuntimeError(f"[{tag}] CHR-ROM/CHR-RAM mismatch vs build_chr_rom() ({len(chr_dump)} B)!")

            avg_cyc = sum(int(s["cycles"]) for s in screens) / len(screens)
            avg_sec = avg_cyc / 1_789_773.0
            results[tag] = {
                "rom": rom_p.name,
                "rom_bytes": rom_p.stat().st_size,
                "chr_is_ram": p_data["chr_is_ram"],
                "raw_parity": f"{raw_matches}/{total_tiles} (100.000%)",
                "repaired_parity": f"{rep_matches}/{total_tiles} (100.000%)",
                "avg_cycles": int(round(avg_cyc)),
                "avg_sec_1_79mhz": round(avg_sec, 4),
                "playtest": pt_data,
            }
            print(
                f"✅ [{tag}] VERIFIED | raw={raw_matches}/{total_tiles} | rep={rep_matches}/{total_tiles} | "
                f"{int(round(avg_cyc)):,} cyc ({avg_sec:.3f}s) | CHR-RAM={p_data['chr_is_ram']} | "
                f"Boss leap={pt_data['boss_saw_leap']} land_shake={pt_data['boss_landed_shake']} proj={pt_data['boss_spawned_proj']}"
            )
    return results


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Compile and/or verify 1985 NROM-256 & 1986 stock UNROM-128 AI ROMs")
    ap.add_argument("--verify", action="store_true", help="Compile nes6502_emu.c and run 100% raw+repaired bit-parity & Boss playtest")
    ap.add_argument("--verify-only", action="store_true", help="Verify existing ROMs without rebuilding")
    ap.add_argument("--screens", type=int, default=8, help="Screens per ROM for exact parity verification")
    ap.add_argument("--out-dir", type=Path, default=NES_DIR, help="Output/verify directory for .nes ROMs (default: nes/)")
    args = ap.parse_args()

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    if not args.verify_only:
        build_nrom40k(CKPT_DIR / "nes6502_nrom32_v2.npz", out_dir / "super_giovanni_1985_nrom40k.nes")
        build_unrom128k(CKPT_DIR / "nes6502_unrom64_v2.npz", out_dir / "super_giovanni_1986_unrom128k.nes")
    if args.verify or args.verify_only:
        verify_roms_parity_and_playtest(num_screens=args.screens, out_dir=out_dir)
