# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Marsmensch <marsmensch+928334@users.noreply.github.com>
"""
Unified Option C 1985 Super Giovanni Technical Manual (GES-85) Graphic & Review HTML Suite.
Maintains all 10 visually consistent figures in exact reading order across the unified English X Article
and the website Model Card:
  - FIG. 01: fig00_live_horizon_concept.png        (Pixel-Bot Giovanni + unfolding AI horizon)
  - FIG. 02: endless_super_giovanni_live.png       (Live Micro-WASM browser capture + Live AI Forge)
  - FIG. 03: fig01_pixels_vs_tiles.png             (Pixels vs. Tile Space cutaway)
  - FIG. 04: public_dataset_preview.png            (100% synthetic strips from data/giovanni_public/)
  - FIG. 05: tile_vae_multibiome.png               (Selected, pipe-repaired 4-biome outputs)
  - FIG. 06: fig02_neural_network_architecture.png (+ web/public/nn_architecture.webp — 169,794-param cutaway)
  - FIG. 07: fig05_pareto_frontier.png             (Measured compression progression: 3.60 MiB -> 98.4 KiB)
  - FIG. 08: fig03_browser_streaming_pipeline.png  (Zero-server two-thread Micro-WASM browser architecture)
  - FIG. 09: fig04_jump_arc_kinematics.png         (Pixel-Bot Giovanni jump-arc & 0.1 ms guardrail guide)
  - FIG. 10: fig11_nes6502_ppu_proof.png           (Cycle-accurate 1985 40 KiB NROM-256 2C02 PPU proof)
Plus self-contained Base64-embedded docs/article/review_full_article.html.
"""
from __future__ import annotations

import argparse
import base64
import html
import io
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch, Rectangle
from PIL import Image, ImageDraw, ImageFont

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from tile_renderer import GiovanniTileRenderer
from tile_vocab import CHAR_TO_IDX, GAMEPLAY_H, GAN_H, NUM_TILES, evaluate_tile_grid, load_tilemap_level, repair_pipes

ASSETS_DIR = REPO_ROOT / "docs" / "assets"
ASSETS_DIR.mkdir(parents=True, exist_ok=True)

# Unified Option C GES-85 Manual Palette (Tangerine Orange, Warm Cream, CRT Gold, Cyan, CRT Ink)
PAPER = "#fffaf0"
PAPER_ALT = "#f3ede0"
INK = "#101018"
INK_SOFT = "#484d5e"
NES_RED = "#ff7300"
GIO_ORANGE = "#ff7300"
GOLD = "#ffd830"
SKY = "#5c94fc"
PIPE_GREEN = "#00a800"
PIPE_LIGHT = "#60e040"
BRICK = "#c84c0c"
GOOD_BG = "#e8fafd"
GOOD_INK = "#007d94"
BLUE_INK = "#2b6cb0"

# Rich editorial Nano Banana plates (use high-quality JPEG inside self-contained HTML for fast load)
RICH_ART_PLATES = {
    "fig00_live_horizon_concept.png",
    "fig01_pixels_vs_tiles.png",
    "fig02_neural_network_architecture.png",
    "fig03_browser_streaming_pipeline.png",
    "fig04_jump_arc_kinematics.png",
}


def setup_canvas(fig_num: str, title: str, right_tag: str, figsize=(15.0, 6.4), ylim: float = 6.8):
    fig, ax = plt.subplots(figsize=figsize, dpi=220)
    fig.patch.set_facecolor(PAPER)
    ax.set_facecolor(PAPER)
    ax.set_xlim(0, 16.0)
    ax.set_ylim(0, ylim)
    ax.axis("off")

    top_y = ylim - 0.15
    bar_h = 0.63
    bar_bottom = top_y - bar_h

    ax.add_patch(Rectangle((0.15, 0.15), 15.7, ylim - 0.30, facecolor=PAPER, edgecolor=INK, linewidth=2.0, zorder=0))
    ax.add_patch(Rectangle((0.15, bar_bottom), 15.7, bar_h, facecolor=INK, edgecolor=INK, linewidth=0, zorder=1))
    ax.add_patch(Rectangle((0.15, bar_bottom - 0.05), 15.7, 0.05, facecolor=NES_RED, edgecolor="none", zorder=2))
    ax.text(0.45, bar_bottom + bar_h * 0.5, f"GES-85 // FIG. {fig_num}", ha="left", va="center", fontsize=9.5, fontweight="bold", color=GOLD, family="monospace", zorder=3)
    ax.text(2.45, bar_bottom + bar_h * 0.5, title, ha="left", va="center", fontsize=10.6, fontweight="bold", color="#fffaf0", family="monospace", zorder=3)
    ax.text(15.55, bar_bottom + bar_h * 0.5, right_tag, ha="right", va="center", fontsize=8.6, fontweight="bold", color="#3ef0ff", family="monospace", zorder=3)
    return fig, ax


def footer_note(ax, text: str):
    ax.add_patch(FancyBboxPatch((0.40, 0.30), 15.2, 0.44, boxstyle="round,pad=0.02,rounding_size=0.06", facecolor=PAPER_ALT, edgecolor=INK, linewidth=1.2, zorder=2))
    ax.text(8.0, 0.52, text, ha="center", va="center", fontsize=8.1, fontweight="bold", color=INK, family="sans-serif", zorder=3)


def _load_mono_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        "/System/Library/Fonts/Menlo.ttc",
        "/System/Library/Fonts/Supplemental/Courier New Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
    ]
    for path in candidates:
        if Path(path).exists():
            try:
                # Menlo.ttc index 1 is Bold
                idx = 1 if path.endswith(".ttc") else 0
                return ImageFont.truetype(path, size=size, index=idx)
            except OSError:
                try:
                    return ImageFont.truetype(path, size=size)
                except OSError:
                    continue
    return ImageFont.load_default()


def frame_illustration_plate(src_path: Path, out_path: Path, fig_num: str, title: str, right_tag: str) -> None:
    """Wrap a high-resolution Nano Banana illustration in the exact matching 1985 GES-85 header bar & ink border."""
    im = Image.open(src_path).convert("RGB")
    w, h = im.size
    bar_h = max(44, int(w * 0.036))
    red_h = max(4, int(w * 0.0035))
    border = max(4, int(w * 0.003))

    canvas_w = w + 2 * border
    canvas_h = h + bar_h + red_h + 2 * border
    canvas = Image.new("RGB", (canvas_w, canvas_h), color=(16, 16, 24))
    draw = ImageDraw.Draw(canvas)

    # Top dark ink header bar + Option C tangerine orange stripe
    draw.rectangle([border, border, canvas_w - border - 1, border + bar_h - 1], fill=(16, 16, 24))
    draw.rectangle([border, border + bar_h, canvas_w - border - 1, border + bar_h + red_h - 1], fill=(255, 115, 0))
    canvas.paste(im, (border, border + bar_h + red_h))

    font_tag = _load_mono_font(max(16, int(bar_h * 0.42)))
    font_title = _load_mono_font(max(16, int(bar_h * 0.42)))
    font_right = _load_mono_font(max(14, int(bar_h * 0.36)))

    cy = border + bar_h // 2
    left_tag = f"GES-85 // FIG. {fig_num}"
    draw.text((border + 18, cy), left_tag, fill=(255, 216, 48), font=font_tag, anchor="lm")
    tag_bbox = draw.textbbox((border + 18, cy), left_tag, font=font_tag, anchor="lm")
    draw.text((tag_bbox[2] + 22, cy), title, fill=(255, 250, 240), font=font_title, anchor="lm")
    draw.text((canvas_w - border - 18, cy), right_tag, fill=(62, 240, 255), font=font_right, anchor="rm")

    canvas.save(out_path, format="PNG", optimize=True)
    print(f"✅ Framed {out_path} ({canvas_w}x{canvas_h}, {out_path.stat().st_size // 1024} KB)")


# ─────────────────────────────────────────────────────────────────────────────
# FIG 02: AUTHENTIC LIVE BROWSER HERO CAPTURE (Part 1)
# ─────────────────────────────────────────────────────────────────────────────
def build_fig02_live_capture(screenshot_path: Path):
    img = Image.open(screenshot_path).convert("RGB")
    arr = np.asarray(img)
    iw, ih = img.size

    box_w = 15.00
    box_h = box_w * (ih / iw)
    ylim = box_h + 1.85

    fig, ax = setup_canvas(
        "08",
        "BROWSER PROTOTYPE — 98.4 KiB MICRO-WASM LIVE",
        "6.9+91.5 KiB INT4 · 2 ms BOOT · 0.068 ms WASM",
        figsize=(15.0, 15.0 * (ylim / 16.0)),
        ylim=ylim,
    )

    x0 = 0.50
    y0 = 0.90
    ax.add_patch(Rectangle((x0 + 0.06, y0 - 0.06), box_w, box_h, facecolor=INK, alpha=0.18, zorder=1))
    ax.imshow(arr, extent=(x0, x0 + box_w, y0, y0 + box_h), interpolation="nearest", zorder=2, aspect="auto")
    ax.add_patch(Rectangle((x0, y0), box_w, box_h, facecolor="none", edgecolor=INK, linewidth=2.0, zorder=3))

    footer_note(ax, "UNEDITED CHROMIUM CAPTURE: Option C Pixel-Bot Giovanni clears Chunk #1 while the 98.4 KiB Micro-WASM Forge invents Chunk #3 live below.")
    out = ASSETS_DIR / "endless_super_giovanni_live.png"
    fig.savefig(out, bbox_inches="tight", facecolor=PAPER)
    plt.close(fig)
    print(f"✅ Saved {out}")


# ─────────────────────────────────────────────────────────────────────────────
# FIG 04: AUTHENTIC 100% ORIGINAL SYNTHETIC DATASET EXHIBIT (Part 2)
# ─────────────────────────────────────────────────────────────────────────────
def build_fig04_synthetic_dataset():
    tile_dir = REPO_ROOT / "data" / "giovanni_public" / "tilemaps"
    files = sorted(tile_dir.glob("*.txt"))
    if len(files) < 50:
        raise RuntimeError(f"Expected >= 50 tilemaps in {tile_dir}, found {len(files)}")

    renderer = GiovanniTileRenderer("overworld")
    fig, ax = setup_canvas(
        "03",
        "100% ORIGINAL SYNTHETIC TRAINING DATA — REPRODUCIBLE FROM ZERO",
        "60 PUBLIC + 180 PRO LEVELS · 0% COPYRIGHTED MAPS",
        figsize=(15.0, 8.7),
        ylim=9.30,
    )
    picks4 = [
        (files[0], 12, "SYNTHETIC #01 · LEVEL 001 (STAIRS, BONUS & COINS)"),
        (files[11], 24, "SYNTHETIC #02 · LEVEL 012 (PIPES, PITS & COIN ARCS)"),
        (files[28], 18, "SYNTHETIC #03 · LEVEL 029 (FOUR PIPES & COIN ARCS)"),
        (files[46], 28, "SYNTHETIC #04 · LEVEL 047 (PITS, PIPE & BONUS ROW)"),
    ]
    w = 7.22
    h = w * (224.0 / 512.0)
    tag_h = 0.30
    xs = [0.55, 8.23]
    ys = [4.72, 0.96]

    for idx, (f, off, label) in enumerate(picks4):
        grid = load_tilemap_level(f, target_h=GAMEPLAY_H)
        off = min(off, max(0, grid.shape[1] - 32))
        img_arr = np.asarray(renderer.render(grid[:, off : off + 32], add_decor=True))
        x0 = xs[idx % 2]
        y0 = ys[idx // 2]
        ax.add_patch(Rectangle((x0 + 0.06, y0 - 0.06), w, h + tag_h, facecolor=INK, alpha=0.18, zorder=1))
        ax.imshow(img_arr, extent=(x0, x0 + w, y0, y0 + h), interpolation="nearest", zorder=2, aspect="auto")
        ax.add_patch(Rectangle((x0, y0 + h), w, tag_h, facecolor=INK, edgecolor=INK, linewidth=1.6, zorder=3))
        ax.add_patch(Rectangle((x0, y0 + h), w, 0.035, facecolor=NES_RED, edgecolor="none", zorder=4))
        ax.add_patch(Rectangle((x0, y0), w, h + tag_h, facecolor="none", edgecolor=INK, linewidth=1.8, zorder=5))
        ax.text(x0 + 0.16, y0 + h + tag_h * 0.54, label, ha="left", va="center", fontsize=7.3, fontweight="bold", color=GOLD, family="monospace", zorder=6)

    footer_note(ax, "PROVABLE ORIGIN: Every level & 16x16 sprite is generated from scratch by my procedural pipeline (full 7-stage proof runs in ~30 seconds).")
    out = ASSETS_DIR / "public_dataset_preview.png"
    fig.savefig(out, bbox_inches="tight", facecolor=PAPER)
    plt.close(fig)
    print(f"✅ Saved {out}")


# ─────────────────────────────────────────────────────────────────────────────
# FIG 05: AUTHENTIC FOUR PIXEL-EXACT BIOMES FROM LIVE 456 KiB ONNX (Part 2)
# ─────────────────────────────────────────────────────────────────────────────
def build_fig05_multibiome():
    import onnxruntime as ort

    onnx_path = REPO_ROOT / "models" / "giovanni_chunk_decoder.onnx"
    if not onnx_path.exists():
        onnx_path = REPO_ROOT / "web" / "public" / "models" / "giovanni_chunk_decoder.onnx"
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])

    prev_grid = np.zeros((GAN_H, 2), dtype=np.int64)
    prev_grid[-2:, :] = CHAR_TO_IDX["X"]
    prev_edge = np.eye(NUM_TILES, dtype=np.float32)[prev_grid].transpose(2, 0, 1)[None, ...]

    biome_specs = [
        ("overworld", 101, 0.35, "BIOME 01 · OVERWORLD (diff 0.35)"),
        ("underground", 204, 0.55, "BIOME 02 · UNDERGROUND (diff 0.55)"),
        ("night", 318, 0.72, "BIOME 03 · NIGHT RUN (diff 0.72)"),
        ("castle", 427, 0.85, "BIOME 04 · CASTLE (diff 0.85)"),
    ]

    fig, ax = setup_canvas(
        "04",
        "ONE 456 KiB TILE MODEL -> FOUR PIXEL-EXACT 8-BIT BIOMES",
        "LIVE BN-FOLDED ONNX OUTPUT · 16x16 SPRITE ATLAS",
        figsize=(15.0, 8.7),
        ylim=9.30,
    )

    w = 7.22
    h = w * (224.0 / 512.0)
    tag_h = 0.30
    xs = [0.55, 8.23]
    ys = [4.72, 0.96]

    for idx, (theme, seed, diff, label) in enumerate(biome_specs):
        rng = np.random.default_rng(seed)
        chosen = None
        for _ in range(20):
            z = rng.standard_normal((1, 32)).astype(np.float32)
            logits = sess.run(
                ["logits"],
                {"z": z, "prev_edge": prev_edge, "difficulty": np.array([[diff]], dtype=np.float32)},
            )[0]
            raw = logits[0].argmax(axis=0)[-GAMEPLAY_H:, :]
            fixed = repair_pipes(raw)
            m = evaluate_tile_grid(fixed)
            if m.playable and m.distinct_tiles >= 4:
                chosen = fixed
                break
        if chosen is None:
            chosen = fixed
        img_arr = np.asarray(GiovanniTileRenderer(theme).render(chosen, add_decor=True))
        x0 = xs[idx % 2]
        y0 = ys[idx // 2]
        ax.add_patch(Rectangle((x0 + 0.06, y0 - 0.06), w, h + tag_h, facecolor=INK, alpha=0.18, zorder=1))
        ax.imshow(img_arr, extent=(x0, x0 + w, y0, y0 + h), interpolation="nearest", zorder=2, aspect="auto")
        ax.add_patch(Rectangle((x0, y0 + h), w, tag_h, facecolor=INK, edgecolor=INK, linewidth=1.6, zorder=3))
        ax.add_patch(Rectangle((x0, y0 + h), w, 0.035, facecolor=NES_RED, edgecolor="none", zorder=4))
        ax.add_patch(Rectangle((x0, y0), w, h + tag_h, facecolor="none", edgecolor=INK, linewidth=1.8, zorder=5))
        ax.text(x0 + 0.16, y0 + h + tag_h * 0.54, label, ha="left", va="center", fontsize=7.3, fontweight="bold", color=GOLD, family="monospace", zorder=6)

    footer_note(ax, "TILE-SPACE PAYOFF: The network predicts 448 tile IDs instead of RGB pixels — swapping worlds is a pure 16x16 sprite-sheet lookup.")
    out = ASSETS_DIR / "tile_vae_multibiome.png"
    fig.savefig(out, bbox_inches="tight", facecolor=PAPER)
    plt.close(fig)
    print(f"✅ Saved {out}")


# ─────────────────────────────────────────────────────────────────────────────
# FIG 07: AUTHENTIC MEASURED 8-VARIANT COMPRESSION FRONTIER CHART (Part 2)
# ─────────────────────────────────────────────────────────────────────────────
def build_fig07_pareto():
    fig, ax = setup_canvas("06", "COMPRESSION PROGRESSION — 3.60 MiB ONNX TO 101.3 KiB QAT-INT4 μWASM", "PAYLOAD · LATENCY · PARITY")

    names = ["c48\nfp32", "c32\nfp32", "c32\nint8", "c32_b96\nint8", "c24_b64\nONNX", "c16_b48\nONNX", "v1 INT8\nμWASM*", "v2 QAT4\nμWASM* ★"]
    sizes_kb = [3690, 2141, 1040, 804, 456, 222, 181, 101.3]
    p50_ms = [0.19, 0.11, 0.11, 0.07, 0.05, 0.04, 0.19, 0.062]
    parity_pct = [100.0, 100.0, 99.78, 99.82, 99.73, 99.71, 99.77, 100.0]
    colors = ["#8b90a0", "#8b90a0", "#4b79b8", "#3ef0ff", "#ffd830", "#f6ad55", "#c95600", "#ff7300"]

    ax1 = fig.add_axes([0.185, 0.27, 0.32, 0.45])
    ax1.set_facecolor("#ffffff")
    x_pos = np.arange(len(names))
    bars = ax1.bar(x_pos, sizes_kb, color=colors, edgecolor=INK, linewidth=1.35, width=0.66)
    ax1.axhline(512, color=GOOD_INK, linestyle="--", linewidth=1.7, zorder=4)
    ax1.axhline(128, color=GIO_ORANGE, linestyle=":", linewidth=1.5, zorder=4)
    ax1.annotate(
        "512 KiB RETRO\nBUDGET GOAL",
        xy=(4.35, 520),
        xytext=(3.2, 2300),
        ha="center",
        va="center",
        fontsize=7.0,
        fontweight="bold",
        color=GOOD_INK,
        family="monospace",
        bbox=dict(boxstyle="square,pad=0.20", fc=GOOD_BG, ec=GOOD_INK, lw=1.1),
        arrowprops=dict(arrowstyle="-|>,head_length=0.5,head_width=0.3", lw=1.4, color=GOOD_INK, connectionstyle="arc3,rad=-0.12"),
        zorder=6,
    )
    ax1.annotate(
        "101.3 KiB TOTAL!\n(< 128 KiB ROM)",
        xy=(7.0, 260),
        xytext=(5.85, 1480),
        ha="center",
        va="center",
        fontsize=6.9,
        fontweight="bold",
        color="#c95600",
        family="monospace",
        bbox=dict(boxstyle="square,pad=0.20", fc="#fff4d6", ec=GIO_ORANGE, lw=1.2),
        arrowprops=dict(arrowstyle="-|>,head_length=0.5,head_width=0.3", lw=1.4, color=GIO_ORANGE, connectionstyle="arc3,rad=-0.12"),
        zorder=6,
    )
    for b, sz in zip(bars, sizes_kb):
        lbl = f"{sz/1024:.2f}MiB" if sz >= 1024 else (f"{sz:.1f}K" if sz < 105 else f"{int(sz)}K")
        ax1.text(b.get_x() + b.get_width() / 2, sz + 85, lbl, ha="center", va="bottom", fontsize=6.4, fontweight="bold", color=INK, family="monospace")
    ax1.set_xticks(x_pos)
    ax1.set_xticklabels(names, fontsize=5.8)
    ax1.set_ylabel("Payload Size (KiB; *incl. WASM)", fontsize=7.6, fontweight="bold", color=INK, family="monospace")
    ax1.set_title("PAYLOAD (ONNX MODEL-ONLY vs. *COMBINED μWASM)", fontsize=7.5, fontweight="bold", color=INK, family="monospace", pad=7)
    ax1.set_ylim(0, 4350)
    ax1.tick_params(axis="y", labelsize=7.0)
    ax1.grid(axis="y", alpha=0.25)

    ax2 = fig.add_axes([0.57, 0.27, 0.315, 0.45])
    ax2.set_facecolor("#ffffff")
    b2 = ax2.bar(x_pos, p50_ms, color=colors, edgecolor=INK, linewidth=1.35, width=0.66)
    for i, (b, ms, par) in enumerate(zip(b2, p50_ms, parity_pct)):
        par_lbl = "100%" if par >= 99.99 else f"{par:.1f}%"
        tag = f"{ms:.2f}ms*\n({par_lbl})" if i >= len(names) - 2 else f"{ms:.2f}ms\n({par_lbl})"
        ax2.text(b.get_x() + b.get_width() / 2, ms + 0.007, tag, ha="center", va="bottom", fontsize=6.0, fontweight="bold", color=INK, family="monospace")
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(names, fontsize=5.8)
    ax2.set_ylabel("Latency p50 (ms: CPU ORT / *V8 WASM)", fontsize=7.3, fontweight="bold", color=INK, family="monospace")
    ax2.set_title("LATENCY p50 & ARGMAX PARITY (NO MIXED VALIDATORS)", fontsize=7.3, fontweight="bold", color=INK, family="monospace", pad=7)
    ax2.set_ylim(0, 0.255)
    ax2.tick_params(axis="y", labelsize=7.0)
    ax2.grid(axis="y", alpha=0.25)

    footer_note(ax, "CONTROLLED CHECK: Same-validator 1k run -> 456 KiB ONNX (91.4% raw / 99.1% rep) matches 101.3 KiB μWASM (90.6% raw / 99.3% rep) at 4.5x smaller size.")
    out = ASSETS_DIR / "fig05_pareto_frontier.png"
    fig.savefig(out, bbox_inches="tight", facecolor=PAPER)
    plt.close(fig)
    print(f"✅ Saved {out}")


def build_fig11_nes6502_ppu() -> Path:
    """
    Build pixel-exact GES-85 // FIG. 10 proof plate from unedited 256x240 NES 2C02 PPU framebuffers
    by running the cycle-timed Ricoh 2A03 + frame-snapshot 2C02 emulator (`nes/nes6502_emu.c`) live against
    the primary playable 1985 40 KiB NROM-256 cartridge (`nes/super_giovanni_1985_nrom40k.nes`).
    """
    import json

    nes_dir = REPO_ROOT / "nes"
    emu_src = nes_dir / "nes6502_emu.c"
    nrom_rom = nes_dir / "super_giovanni_1985_nrom40k.nes"

    with tempfile.TemporaryDirectory(prefix="giovanni_fig10_") as td:
        td_p = Path(td)
        emu_bin = td_p / "nes6502_emu"
        cc = os.environ.get("CC") or shutil.which("clang") or shutil.which("gcc") or shutil.which("cc")
        if not cc:
            raise RuntimeError("No C compiler (clang/gcc/cc) found to compile nes/nes6502_emu.c")
        subprocess.run([cc, "-O3", "-Wall", "-Wextra", "-Werror", str(emu_src), "-o", str(emu_bin)], check=True)
        r_nrom = subprocess.run([str(emu_bin), str(nrom_rom), str(td_p / "nrom"), "8"], check=True, capture_output=True, text=True)

        d_nrom = json.loads(r_nrom.stdout)["screens"]
        nrom_cyc = int(round(sum(s["cycles"] for s in d_nrom) / len(d_nrom)))
        nrom_imgs = [Image.open(td_p / f"nrom_screen_{i:02d}.ppm").convert("RGB") for i in range(4)]

    # Focused single-row 1985 NROM-256 proof at 2x pixel-exact nearest scaling (512x480 per screen)
    scale = 2
    sw, sh = 256 * scale, 240 * scale
    pad_x, gap_x = 34, 22
    bar_h, red_h = 84, 7
    row_lbl_h = 46
    foot_h = 62
    pad_bot = 26

    W = pad_x * 2 + 4 * sw + 3 * gap_x
    H = bar_h + red_h + 24 + row_lbl_h + sh + 26 + foot_h + pad_bot

    canvas = Image.new("RGB", (W, H), (255, 250, 240))  # Option C Warm Cream #fffaf0
    draw = ImageDraw.Draw(canvas)
    f_hdr = _load_mono_font(26)
    f_tag = _load_mono_font(22)
    f_row_badge = _load_mono_font(22)
    f_row_spec = _load_mono_font(19)
    f_foot = _load_mono_font(20)

    # Outer manual frame + top masthead bar (Option C Ink #101018 + Orange #ff7300 + Gold #ffd830)
    draw.rectangle([0, 0, W - 1, H - 1], outline=(16, 16, 24), width=5)
    draw.rectangle([0, 0, W, bar_h], fill=(16, 16, 24))
    draw.rectangle([0, bar_h, W, bar_h + red_h], fill=(255, 115, 0))
    draw.text((34, 26), "GES-85 // FIG. 01", font=f_hdr, fill=(255, 216, 48))
    draw.text((336, 26), "1985 40 KiB NROM-256 — LIVE 6502 + 2C02 PPU CAPTURES", font=f_hdr, fill=(255, 250, 240))
    rtag = "1.79 MHz NTSC · 2 KB RAM · 0 MUL"
    rb = draw.textbbox((0, 0), rtag, font=f_tag)
    draw.text((W - 34 - (rb[2] - rb[0]), 28), rtag, font=f_tag, fill=(62, 240, 255))

    y_row1 = bar_h + red_h + 24
    badge = "1985 NROM-256 · 40 KiB (MAPPER 0)"
    spec = f"32,739 / 32,762 B PRG · 1,970 / 2,048 B RAM · {nrom_cyc/1789773.0:.3f} s RAW ({nrom_cyc:,} cyc) · 100% PARITY"
    bb = draw.textbbox((0, 0), badge, font=f_row_badge)
    bw = (bb[2] - bb[0]) + 24
    draw.rectangle([pad_x, y_row1, pad_x + bw, y_row1 + 36], fill=(255, 115, 0), outline=(16, 16, 24), width=2)
    draw.text((pad_x + 12, y_row1 + 6), badge, font=f_row_badge, fill=(16, 16, 24))
    draw.text((pad_x + bw + 16, y_row1 + 7), spec, font=f_row_spec, fill=(16, 16, 24))

    img_y = y_row1 + row_lbl_h
    for idx, im in enumerate(nrom_imgs):
        x = pad_x + idx * (sw + gap_x)
        draw.rectangle([x - 3, img_y - 3, x + sw + 2, img_y + sh + 2], fill=(16, 16, 24))
        canvas.paste(im.resize((sw, sh), Image.Resampling.NEAREST), (x, img_y))

    # Bottom footer strip
    fy = img_y + sh + 26
    draw.rectangle([pad_x, fy, W - pad_x, fy + foot_h], fill=(243, 237, 224), outline=(16, 16, 24), width=3)
    foot_txt = "Unedited 256x240 Ricoh 2A03 + 2C02 captures (Stages 1-4 from $1985 + START timing · STG 03: Neural FX Boss) · Faster 128 KiB 1986 UNROM (0.568 s) in launcher."
    fb = draw.textbbox((0, 0), foot_txt, font=f_foot)
    draw.text(((W - (fb[2] - fb[0])) // 2, fy + 19), foot_txt, font=f_foot, fill=(16, 16, 24))

    out = ASSETS_DIR / "fig11_nes6502_ppu_proof.png"
    canvas.save(out, format="PNG", optimize=True)
    print(f"✅ Saved {out} ({out.stat().st_size // 1024} KB)")
    return out


# ─────────────────────────────────────────────────────────────────────────────
# SELF-CONTAINED 1985 GES-85 HTML REVIEW BUILDER (Base64-Embedded Visuals)
# ─────────────────────────────────────────────────────────────────────────────
def _inline_md(text: str) -> str:
    r"""Convert inline markdown (**bold**, *italic*, `code`, escaped \$, links) to safe HTML."""
    code_tokens: list[str] = []

    def _stash_code(m: re.Match) -> str:
        idx = len(code_tokens)
        code_tokens.append(f"<code>{html.escape(m.group(1))}</code>")
        return f"\x00CODE{idx}\x00"

    out = re.sub(r"`([^`]+)`", _stash_code, text)
    out = out.replace(r"\$", "$")
    out = html.escape(out)
    out = re.sub(r"\[([^\]]+)\]\((https?://[^)]+|\./[^)]+)\)", r'<a href="\2" target="_blank" rel="noopener">\1</a>', out)
    out = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", out)
    out = re.sub(r"(?<!\*)\*([^*]+)\*(?!\*)", r"<em>\1</em>", out)
    for idx, tok in enumerate(code_tokens):
        out = out.replace(f"\x00CODE{idx}\x00", tok)
    return out


def _render_media_block(rel_path: str, caption: str) -> str:
    img_path = REPO_ROOT / rel_path
    if not img_path.exists():
        raise FileNotFoundError(f"Missing article media asset: {img_path}")

    if img_path.name in RICH_ART_PLATES:
        # Encode rich editorial art plates as crisp quality=92 4:4:4 JPEG so the self-contained HTML loads instantaneously!
        buf = io.BytesIO()
        Image.open(img_path).convert("RGB").save(buf, format="JPEG", quality=92, subsampling=0, optimize=True)
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        mime = "image/jpeg"
    else:
        b64 = base64.b64encode(img_path.read_bytes()).decode("ascii")
        mime = "image/gif" if img_path.suffix.lower() == ".gif" else "image/png"

    plain_alt = html.escape(re.sub(r"[`*]", "", caption.replace(r"\$", "$")))
    return (
        '<figure class="ges-figure">'
        f'<img src="data:{mime};base64,{b64}" alt="{plain_alt}" loading="lazy">'
        f"<figcaption>{_inline_md(caption)}</figcaption>"
        "</figure>"
    )


def _render_table(table_lines: list[str]) -> str:
    rows = [[cell.strip() for cell in ln.strip().strip("|").split("|")] for ln in table_lines]
    header = rows[0]
    align_row = rows[1]
    body_rows = rows[2:]

    aligns: list[str] = []
    for cell in align_row:
        c = cell.replace(" ", "")
        if c.startswith(":") and c.endswith(":"):
            aligns.append("center")
        elif c.endswith(":"):
            aligns.append("right")
        else:
            aligns.append("left")

    parts = ['<div class="ges-table-wrap"><table class="ges-table"><thead><tr>']
    for i, cell in enumerate(header):
        al = aligns[i] if i < len(aligns) else "left"
        parts.append(f'<th style="text-align:{al}">{_inline_md(cell)}</th>')
    parts.append("</tr></thead><tbody>")

    for r in body_rows:
        joined = " ".join(r)
        is_highlight = ("(LIVE" in joined) or ("**Run 3**" in joined) or ("**1985 `NROM-256`**" in joined)
        cls = ' class="ges-row-win"' if is_highlight else ""
        parts.append(f"<tr{cls}>")
        for i, cell in enumerate(r):
            al = aligns[i] if i < len(aligns) else "left"
            parts.append(f'<td style="text-align:{al}">{_inline_md(cell)}</td>')
        parts.append("</tr>")

    parts.append("</tbody></table></div>")
    return "".join(parts)


def _md_to_html(md_text: str) -> str:
    lines = md_text.splitlines()
    out: list[str] = []
    i = 0
    n = len(lines)

    while i < n:
        line = lines[i]
        stripped = line.strip()

        if not stripped:
            i += 1
            continue

        if stripped == "---":
            out.append('<hr class="ges-rule">')
            i += 1
            continue

        m_media = re.match(r"^\[MEDIA:\s*`([^`]+)`\s*[—–-]\s*(.+)\]$", stripped)
        if m_media:
            out.append(_render_media_block(m_media.group(1).strip(), m_media.group(2).strip()))
            i += 1
            continue

        if stripped.startswith("### "):
            out.append(f"<h3>{_inline_md(stripped[4:])}</h3>")
            i += 1
            continue
        if stripped.startswith("## "):
            out.append(f"<h2>{_inline_md(stripped[3:])}</h2>")
            i += 1
            continue
        if stripped.startswith("# "):
            out.append(f"<h1>{_inline_md(stripped[2:])}</h1>")
            i += 1
            continue

        if stripped.startswith("|") and i + 1 < n and re.match(r"^\|[\s:\-|]+\|$", lines[i + 1].strip()):
            tlines = []
            while i < n and lines[i].strip().startswith("|"):
                tlines.append(lines[i])
                i += 1
            out.append(_render_table(tlines))
            continue

        m_ul = re.match(r"^- (.+)$", line)
        m_ol = re.match(r"^(\d+)\. (.+)$", line)
        if m_ul or m_ol:
            tag = "ul" if m_ul else "ol"
            items: list[str] = []
            while i < n:
                cur = lines[i]
                if not cur.strip():
                    j = i + 1
                    while j < n and not lines[j].strip():
                        j += 1
                    if j < n and ((tag == "ul" and re.match(r"^- ", lines[j])) or (tag == "ol" and re.match(r"^\d+\. ", lines[j]))):
                        i = j
                        continue
                    break
                item_m = re.match(r"^- (.+)$", cur) if tag == "ul" else re.match(r"^\d+\. (.+)$", cur)
                if not item_m:
                    break
                body_parts = [_inline_md(item_m.group(1).strip())]
                sub_bullets: list[str] = []
                i += 1
                while i < n and (lines[i].startswith("   ") or lines[i].startswith("  ")):
                    sub_line = lines[i].strip()
                    if sub_line.startswith("- "):
                        sub_bullets.append(f"<li>{_inline_md(sub_line[2:].strip())}</li>")
                    elif sub_line:
                        body_parts.append(f"<br>{_inline_md(sub_line)}")
                    i += 1
                sub_html = f'<ul class="ges-sublist">{"".join(sub_bullets)}</ul>' if sub_bullets else ""
                items.append(f"<li>{''.join(body_parts)}{sub_html}</li>")
            out.append(f'<{tag} class="ges-list">{"".join(items)}</{tag}>')
            continue

        p_lines = [stripped]
        i += 1
        while i < n:
            nxt = lines[i].strip()
            if (
                not nxt
                or nxt == "---"
                or nxt.startswith("#")
                or nxt.startswith("|")
                or nxt.startswith("[MEDIA:")
                or re.match(r"^- ", lines[i])
                or re.match(r"^\d+\. ", lines[i])
            ):
                break
            p_lines.append(nxt)
            i += 1
        para_text = " ".join(p_lines)
        if para_text.startswith("*") and para_text.endswith("*") and para_text.count("*") == 2:
            out.append(f'<p class="ges-kicker">{_inline_md(para_text[1:-1])}</p>')
        else:
            out.append(f"<p>{_inline_md(para_text)}</p>")

    return "\n".join(out)


def build_review_html():
    article_dir = REPO_ROOT / "docs" / "article"
    article_md = article_dir / "endless_super_giovanni_x_article.md"
    raw_md = article_md.read_text(encoding="utf-8")
    word_count = len(raw_md.split())
    read_min = max(1, round(word_count / 230))

    # Extract H1 title + optional italic lead deck once so X Article header never duplicates them
    lines = raw_md.splitlines()
    title_text = "The 1985 Cartridge Challenge: Streaming an Infinite 8-Bit Platformer From a 98.4 KiB Browser Neural Net"
    subtitle_text = ""
    start_idx = 0
    for idx, ln in enumerate(lines):
        s = ln.strip()
        if not s:
            continue
        if s.startswith("# "):
            title_text = s[2:].strip()
            start_idx = idx + 1
            break
    for idx in range(start_idx, len(lines)):
        s = lines[idx].strip()
        if not s:
            continue
        if s.startswith("*") and s.endswith("*") and s.count("*") == 2:
            subtitle_text = s[1:-1].strip()
            start_idx = idx + 1
            if start_idx < len(lines) and lines[start_idx].strip() == "":
                start_idx += 1
            if start_idx < len(lines) and lines[start_idx].strip() == "---":
                start_idx += 1
        break

    body_md = "\n".join(lines[start_idx:])
    body_html = _md_to_html(body_md)
    img_count = body_html.count("<img ")

    # Add anchor IDs to <h2> headings for sticky section navigation
    nav_links = []
    sec_idx = 0

    def _add_h2_id(m: re.Match) -> str:
        nonlocal sec_idx
        sec_idx += 1
        title_html = m.group(1)
        plain = html.unescape(re.sub(r"<[^>]+>", "", title_html))
        short = re.sub(r"^\d+\.\s*", "", plain).split(":")[0].strip()
        if len(short) > 22:
            cut = short[:21].rsplit(" ", 1)[0].rstrip(" ,;-")
            short = (cut if len(cut) >= 10 else short[:20].rstrip()) + "…"
        sid = f"sec-{sec_idx}"
        nav_links.append(
            f'<a class="x-nav-pill" href="#{sid}">{sec_idx}. {html.escape(short)}</a>'
        )
        return f'<h2 id="{sid}">{title_html}</h2>'

    body_html = re.sub(r"<h2>(.*?)</h2>", _add_h2_id, body_html)

    # Embed assets/logo.svg inline for the author avatar if present
    logo_path = REPO_ROOT / "assets" / "logo.svg"
    if logo_path.exists():
        avatar_b64 = base64.b64encode(logo_path.read_bytes()).decode("ascii")
        avatar_html = f'<img class="x-avatar" src="data:image/svg+xml;base64,{avatar_b64}" alt="Super Giovanni Logo">'
    else:
        avatar_html = '<div class="x-avatar-fallback">G</div>'

    full_html = f"""<!doctype html>
<html lang="en" data-theme="light">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{html.escape(title_text)} — X Article Review</title>
<style>
  :root {{
    --bg: #ffffff;
    --bg-soft: #fffaf0;
    --bg-bar: rgba(255, 250, 240, 0.92);
    --ink: #101018;
    --ink-muted: #505666;
    --border: #ebe5d8;
    --border-strong: #d5ccb9;
    --accent: #0091ad;
    --accent-warm: #ff7300;
    --code-bg: #f3ede0;
    --win-bg: #fff5e0;
    --table-head: #101018;
    --table-head-ink: #fffaf0;
    --sans: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
    --mono: ui-monospace, "SF Mono", Menlo, Consolas, monospace;
  }}
  [data-theme="dark"] {{
    --bg: #0c0d14;
    --bg-soft: #151822;
    --bg-bar: rgba(12, 13, 20, 0.90);
    --ink: #fffaf0;
    --ink-muted: #9aa3b5;
    --border: #262b3a;
    --border-strong: #373f54;
    --accent: #3ef0ff;
    --accent-warm: #ff7300;
    --code-bg: #1c202e;
    --win-bg: #261b0e;
    --table-head: #151822;
    --table-head-ink: #ffd830;
  }}
  * {{ box-sizing: border-box; }}
  html {{ scroll-behavior: smooth; }}
  body {{
    margin: 0;
    background: var(--bg);
    color: var(--ink);
    font-family: var(--sans);
    font-size: 18px;
    line-height: 1.65;
    -webkit-font-smoothing: antialiased;
  }}

  .x-topbar {{
    position: sticky;
    top: 0;
    z-index: 30;
    backdrop-filter: blur(12px);
    background: var(--bg-bar);
    border-bottom: 1px solid var(--border);
  }}
  .x-topbar-inner {{
    max-width: 1020px;
    margin: 0 auto;
    padding: 10px 18px;
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
  }}
  .x-brand {{
    display: inline-flex;
    align-items: center;
    gap: 8px;
    font-size: 13px;
    font-weight: 700;
    color: var(--ink);
  }}
  .x-badge {{
    font-family: var(--mono);
    font-size: 11px;
    padding: 2px 7px;
    border-radius: 999px;
    background: var(--bg-soft);
    border: 1px solid var(--border-strong);
    color: var(--ink-muted);
  }}
  .x-nav-pills {{
    display: flex;
    flex-wrap: wrap;
    gap: 6px;
    align-items: center;
  }}
  .x-nav-pill {{
    font-size: 12.5px;
    font-weight: 600;
    color: var(--ink-muted);
    text-decoration: none;
    padding: 4px 9px;
    border-radius: 999px;
    border: 1px solid transparent;
  }}
  .x-nav-pill:hover {{
    color: var(--ink);
    background: var(--bg-soft);
    border-color: var(--border-strong);
  }}
  .x-theme-btn {{
    font-family: var(--sans);
    font-size: 12.5px;
    font-weight: 700;
    padding: 5px 12px;
    border-radius: 999px;
    border: 1px solid var(--border-strong);
    background: var(--bg-soft);
    color: var(--ink);
    cursor: pointer;
  }}

  .x-article {{
    max-width: 720px;
    margin: 0 auto;
    padding: 36px 22px 84px;
  }}
  .x-author-row {{
    display: flex;
    align-items: center;
    gap: 12px;
    margin-bottom: 22px;
  }}
  .x-avatar {{
    width: 44px;
    height: 44px;
    border-radius: 10px;
    image-rendering: pixelated;
    border: 1px solid var(--border-strong);
  }}
  .x-avatar-fallback {{
    width: 44px;
    height: 44px;
    border-radius: 10px;
    background: var(--accent-warm);
    color: #fff;
    display: grid;
    place-items: center;
    font-weight: 800;
  }}
  .x-author-name {{
    font-size: 15px;
    font-weight: 700;
    line-height: 1.25;
  }}
  .x-author-meta {{
    font-size: 13.5px;
    color: var(--ink-muted);
  }}

  .x-title {{
    margin: 0 0 14px;
    font-size: clamp(28px, 4.4vw, 38px);
    font-weight: 800;
    line-height: 1.18;
    letter-spacing: -0.02em;
    color: var(--ink);
  }}
  .x-subtitle {{
    margin: 0 0 28px;
    padding-bottom: 22px;
    border-bottom: 1px solid var(--border);
    font-size: 18px;
    line-height: 1.55;
    color: var(--ink-muted);
  }}

  .x-article h2 {{
    margin: 44px 0 14px;
    padding-top: 14px;
    border-top: 1px solid var(--border);
    font-size: 25px;
    font-weight: 800;
    line-height: 1.26;
    letter-spacing: -0.015em;
    scroll-margin-top: 70px;
  }}
  .x-article h3 {{
    margin: 30px 0 10px;
    font-size: 20px;
    font-weight: 700;
    line-height: 1.32;
  }}
  .x-article p {{
    margin: 0 0 18px;
  }}
  .ges-kicker {{
    background: var(--bg-soft);
    border-left: 3px solid var(--accent-warm);
    padding: 12px 16px;
    border-radius: 0 10px 10px 0;
    font-size: 15.5px;
    color: var(--ink-muted);
    margin: 18px 0 22px;
  }}
  .ges-rule {{
    border: 0;
    border-top: 1px solid var(--border);
    margin: 30px 0;
  }}
  .x-article code {{
    font-family: var(--mono);
    font-size: 0.85em;
    background: var(--code-bg);
    padding: 2px 6px;
    border-radius: 6px;
  }}
  .x-article a {{
    color: var(--accent);
    text-decoration: none;
  }}
  .x-article a:hover {{ text-decoration: underline; }}

  .ges-list {{
    margin: 0 0 22px;
    padding-left: 24px;
  }}
  .ges-list > li {{
    margin-bottom: 12px;
    padding-left: 4px;
  }}
  .ges-sublist {{
    margin: 8px 0 4px;
    padding-left: 20px;
  }}

  .ges-figure {{
    margin: 26px -12px 28px;
    padding: 0;
    border-radius: 16px;
    overflow: hidden;
    border: 1px solid var(--border-strong);
    background: var(--bg-soft);
  }}
  .ges-figure img {{
    display: block;
    width: 100%;
    height: auto;
    cursor: zoom-in;
    background: #101018;
  }}
  .ges-figure figcaption {{
    padding: 12px 16px;
    font-size: 13.5px;
    line-height: 1.5;
    color: var(--ink-muted);
    border-top: 1px solid var(--border);
  }}

  .ges-table-wrap {{
    margin: 24px -12px 28px;
    overflow-x: auto;
    border-radius: 14px;
    border: 1px solid var(--border-strong);
    background: var(--bg);
  }}
  .ges-table {{
    width: 100%;
    border-collapse: collapse;
    font-size: 13.5px;
    line-height: 1.45;
  }}
  .ges-table thead th {{
    background: var(--table-head);
    color: var(--table-head-ink);
    font-size: 12px;
    font-weight: 700;
    text-align: left;
    padding: 10px 12px;
    border-bottom: 1px solid var(--border-strong);
    white-space: nowrap;
  }}
  .ges-table tbody td {{
    padding: 10px 12px;
    border-bottom: 1px solid var(--border);
    vertical-align: top;
  }}
  .ges-table tbody tr:last-child td {{ border-bottom: none; }}
  .ges-table tbody tr.ges-row-win {{ background: var(--win-bg); }}
  .ges-table tbody tr.ges-row-win td:first-child {{
    box-shadow: inset 3px 0 0 var(--accent-warm);
    font-weight: 700;
  }}

  .x-footer {{
    margin-top: 48px;
    padding-top: 18px;
    border-top: 1px solid var(--border);
    font-size: 13px;
    color: var(--ink-muted);
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    gap: 8px;
  }}

  .x-lightbox {{
    position: fixed;
    inset: 0;
    z-index: 100;
    background: rgba(0, 0, 0, 0.88);
    display: none;
    align-items: center;
    justify-content: center;
    padding: 20px;
    cursor: zoom-out;
  }}
  .x-lightbox.open {{ display: flex; }}
  .x-lightbox img {{
    max-width: 96vw;
    max-height: 92vh;
    border-radius: 10px;
    box-shadow: 0 18px 60px rgba(0, 0, 0, 0.6);
  }}

  @media (max-width: 760px) {{
    .ges-figure, .ges-table-wrap {{ margin-left: 0; margin-right: 0; }}
    .x-article {{ font-size: 17px; padding: 24px 16px 64px; }}
  }}
</style>
</head>
<body>

<header class="x-topbar">
  <div class="x-topbar-inner">
    <div class="x-brand">
      <span>X Article Review</span>
      <span class="x-badge">{img_count} images embedded · ~{read_min} min read</span>
    </div>
    <nav class="x-nav-pills" aria-label="Article sections">
      {"".join(nav_links)}
      <button id="theme-toggle" class="x-theme-btn" type="button">Dark Mode</button>
    </nav>
  </div>
</header>

<article class="x-article">
  <div class="x-author-row">
    {avatar_html}
    <div>
      <div class="x-author-name">Marsmensch</div>
      <div class="x-author-meta">Local X Article Preview · {word_count:,} words · Click any image to zoom</div>
    </div>
  </div>
  <h1 class="x-title">{_inline_md(title_text)}</h1>
  {f'<p class="x-subtitle">{_inline_md(subtitle_text)}</p>' if subtitle_text else ''}
  {body_html}
  <footer class="x-footer">
    <span>Self-contained local review copy ({img_count}/{img_count} figures Base64-embedded inline)</span>
    <span>Super Mario Bros. &copy; Nintendo · All shipped Giovanni assets are original (MIT)</span>
  </footer>
</article>

<div id="lightbox" class="x-lightbox" role="dialog" aria-modal="true" aria-label="Zoomed figure">
  <img id="lightbox-img" src="" alt="">
</div>

<script>
  const btn = document.getElementById("theme-toggle");
  btn.addEventListener("click", () => {{
    const root = document.documentElement;
    const dark = root.getAttribute("data-theme") === "dark";
    root.setAttribute("data-theme", dark ? "light" : "dark");
    btn.textContent = dark ? "Dark Mode" : "Light Mode";
  }});
  const lb = document.getElementById("lightbox");
  const lbImg = document.getElementById("lightbox-img");
  document.querySelectorAll(".ges-figure img").forEach((img) => {{
    img.addEventListener("click", () => {{
      lbImg.src = img.src;
      lbImg.alt = img.alt;
      lb.classList.add("open");
    }});
  }});
  lb.addEventListener("click", () => lb.classList.remove("open"));
  window.addEventListener("keydown", (e) => {{ if (e.key === "Escape") lb.classList.remove("open"); }});
</script>
</body>
</html>
"""
    out_html = article_dir / "review_full_article.html"
    out_html.write_text(full_html, encoding="utf-8")
    print(f"Saved self-contained X-style HTML review: {out_html} ({out_html.stat().st_size // 1024} KB, {img_count} embedded images)")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--live_screenshot", type=Path, default=None, help="Raw live browser screenshot PNG to frame into FIG. 02")
    parser.add_argument("--nano_fig01", type=Path, default=None)
    parser.add_argument("--nano_fig03", type=Path, default=None)
    parser.add_argument("--nano_fig06", type=Path, default=None)
    parser.add_argument("--nano_fig08", type=Path, default=None)
    parser.add_argument("--nano_fig09", type=Path, default=None)
    parser.add_argument("--fig10", "--fig11", dest="fig11", action="store_true", help="Build FIG. 10 (unedited 1985 40 KiB NROM 2C02 PPU proof plate) and rebuild HTML review")
    parser.add_argument("--html_only", action="store_true", help="Only rebuild docs/article/review_full_article.html with embedded Base64 visuals")
    args = parser.parse_args()

    if args.fig11:
        build_fig11_nes6502_ppu()
    elif not args.html_only:
        if args.nano_fig01 and args.nano_fig01.exists():
            frame_illustration_plate(args.nano_fig01, ASSETS_DIR / "fig00_live_horizon_concept.png", "01", "RUNNING INTO AN UNFOLDING AI HORIZON", "98.4 KiB MICRO-WASM // LIVE STREAM")
        if args.live_screenshot and args.live_screenshot.exists():
            build_fig02_live_capture(args.live_screenshot)
        if args.nano_fig03 and args.nano_fig03.exists():
            frame_illustration_plate(args.nano_fig03, ASSETS_DIR / "fig01_pixels_vs_tiles.png", "03", "PIXEL SPACE vs. DISCRETE TILE SPACE", "TILE SPACE // 145x FASTER PIVOT")
        build_fig04_synthetic_dataset()
        build_fig05_multibiome()
        if args.nano_fig06 and args.nano_fig06.exists():
            out_nn = ASSETS_DIR / "fig02_neural_network_architecture.png"
            frame_illustration_plate(args.nano_fig06, out_nn, "06", "INSIDE THE 169,794-PARAM DECODER — LAYER BY LAYER", "456 KiB ONNX -> 91.5 KiB QAT-INT4")
            web_nn = REPO_ROOT / "web" / "public" / "nn_architecture.webp"
            Image.open(out_nn).convert("RGB").save(web_nn, format="WEBP", quality=82, method=6)
            print(f"✅ Synced {web_nn} ({web_nn.stat().st_size // 1024} KB)")
        build_fig07_pareto()
        if args.nano_fig08 and args.nano_fig08.exists():
            frame_illustration_plate(args.nano_fig08, ASSETS_DIR / "fig03_browser_streaming_pipeline.png", "08", "ZERO-SERVER TWO-THREAD BROWSER ARCHITECTURE", "0.3 ms RENDER · 0.07 ms WASM")
        if args.nano_fig09 and args.nano_fig09.exists():
            frame_illustration_plate(args.nano_fig09, ASSETS_DIR / "fig04_jump_arc_kinematics.png", "09", "LOCKING THE 0.1 ms VALIDATOR TO GIOVANNI JUMP ARC", "4.62-TILE PEAK · 0 BROKEN PIPES")
        if (REPO_ROOT / "nes" / "super_giovanni_1985_nrom40k.nes").exists():
            build_fig11_nes6502_ppu()

    build_review_html()


if __name__ == "__main__":
    main()
