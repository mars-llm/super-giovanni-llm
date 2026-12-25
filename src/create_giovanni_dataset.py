# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Marsmensch <marsmensch+928334@users.noreply.github.com>
"""
100% Original, Procedural "Super Giovanni" Training Dataset Generator (MIT / CC0 safe).

Generates completely original, copyright-free jump-and-run level tilemaps (14×W, enemy-free)
plus optional razor-sharp 64×256 RGB training strips using our own procedural 16×16
GiovanniTileRenderer. Zero Nintendo ROMs, maps, or sprites are used.

Usage (from project root):
    ./venv/bin/python src/create_giovanni_dataset.py --num_levels 60 --export_images
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import List

import numpy as np
from PIL import Image

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from tile_renderer import BIOME_THEMES, GiovanniTileRenderer
from tile_vocab import (
    CHAR_TO_IDX,
    GAMEPLAY_H,
    evaluate_tile_grid,
    grid_to_ascii,
)
from utils import REPO_ROOT


SKY = CHAR_TO_IDX["-"]
GROUND = CHAR_TO_IDX["X"]
BRICK = CHAR_TO_IDX["S"]
QBLOCK = CHAR_TO_IDX["?"]
USED = CHAR_TO_IDX["Q"]
PIPE_TL = CHAR_TO_IDX["<"]
PIPE_TR = CHAR_TO_IDX[">"]
PIPE_BL = CHAR_TO_IDX["["]
PIPE_BR = CHAR_TO_IDX["]"]
COIN = CHAR_TO_IDX["o"]


def _place_pipe(grid: np.ndarray, col: int, height: int) -> None:
    """Stamp a grounded 2-wide pipe of height 2..4 starting from ground top (row 12)."""
    h, w = grid.shape
    if col < 1 or col + 2 >= w:
        return
    # Ensure solid ground beneath both pipe columns
    grid[h - 2 :, col : col + 2] = GROUND
    top_r = h - 2 - height
    if top_r < 2:
        return
    grid[top_r, col] = PIPE_TL
    grid[top_r, col + 1] = PIPE_TR
    for r in range(top_r + 1, h - 2):
        grid[r, col] = PIPE_BL
        grid[r, col + 1] = PIPE_BR


def _place_block_row(grid: np.ndarray, col: int, length: int, row: int, rng: random.Random) -> None:
    """Place a jumpable row of bricks & '?' blocks with optional coins above."""
    h, w = grid.shape
    end = min(w - 2, col + length)
    for c in range(col, end):
        roll = rng.random()
        if roll < 0.30:
            grid[row, c] = QBLOCK
        elif roll < 0.85:
            grid[row, c] = BRICK
        else:
            grid[row, c] = USED
        if row >= 3 and rng.random() < 0.35:
            grid[row - 2, c] = COIN


def _place_staircase(
    grid: np.ndarray, col: int, height: int, ascending: bool = True, flat_top: int = 1
) -> int:
    """Build a solid stone staircase of height 3..5. Returns next free column."""
    h, w = grid.shape
    base = h - 2
    total_w = height + flat_top - 1
    if col + total_w >= w - 1:
        return col
    grid[base:, col : col + total_w] = GROUND
    for step in range(height):
        c = col + step if ascending else col + (total_w - 1 - step)
        col_h = step + 1
        grid[base - col_h : base, c] = GROUND
    if flat_top > 1:
        for extra in range(1, flat_top):
            c = col + height - 1 + extra if ascending else col + extra - 1
            if 0 <= c < w:
                grid[base - height : base, c] = GROUND
    return col + total_w


def _place_coin_arc(grid: np.ndarray, start_c: int, span: int, base_row: int) -> None:
    """Place a parabolic arc of coins over a gap or open runway."""
    h, w = grid.shape
    for i in range(span):
        c = start_c + i
        if c < 1 or c >= w - 1:
            continue
        # Peak in the middle of the arc
        mid = (span - 1) / 2.0
        lift = int(round(2.0 * (1.0 - ((i - mid) / max(1.0, mid + 0.5)) ** 2)))
        r = max(2, min(h - 3, base_row - lift))
        if grid[r, c] == SKY:
            grid[r, c] = COIN


def generate_procedural_level(width: int, rng: random.Random, difficulty_tier: str = "medium") -> np.ndarray:
    """
    Compose one completely original, playable 14×W Super Giovanni level.
    difficulty_tier in {'easy', 'medium', 'hard'} controls motif weights & gap/pipe frequency.
    """
    grid = np.full((GAMEPLAY_H, width), SKY, dtype=np.int64)
    # Continuous 2-tile-thick ground foundation
    grid[GAMEPLAY_H - 2 :, :] = GROUND

    tier_weights = {
        "easy":   [10, 32,  6,  8,  4, 10, 30],  # gentle: blocks, coins, rare small gaps
        "medium": [20, 24, 16, 12, 10, 10,  8],  # balanced classic 8-bit pacing
        "hard":   [28, 12, 26, 14, 16, 14,  4],  # intense: pipes, gaps, twin stairs, high platforms
    }
    weights = tier_weights.get(difficulty_tier, tier_weights["medium"])
    min_gap_pad = 5 if difficulty_tier == "easy" else (4 if difficulty_tier == "medium" else 2)

    # Keep first 4 and last 4 columns safe flat runway
    c = 4
    while c < width - 8:
        motif = rng.choices(
            ["pipe_field", "block_row", "gap_jump", "stairs", "twin_stairs", "high_platforms", "coin_run"],
            weights=weights,
            k=1,
        )[0]

        if motif == "pipe_field":
            n_pipes = 1 if difficulty_tier == "easy" else rng.randint(1, 2)
            for _ in range(n_pipes):
                if c >= width - 8:
                    break
                ph = 2 if difficulty_tier == "easy" else rng.randint(2, 4)
                _place_pipe(grid, c, ph)
                if rng.random() < 0.5:
                    _place_coin_arc(grid, c - 1, 4, GAMEPLAY_H - 3 - ph)
                c += 2 + rng.randint(min_gap_pad, min_gap_pad + 3)

        elif motif == "block_row":
            length = rng.randint(3, 7)
            row = rng.choice([8, 9])
            _place_block_row(grid, c, length, row, rng)
            if rng.random() < 0.45 and c + length + 3 < width - 6:
                _place_block_row(grid, c + 2, rng.randint(3, 5), 5, rng)
            c += length + rng.randint(min_gap_pad, min_gap_pad + 2)

        elif motif == "gap_jump":
            gap_w = 2 if difficulty_tier == "easy" else rng.randint(2, 3)
            grid[GAMEPLAY_H - 2 :, c : c + gap_w] = SKY
            if rng.random() < 0.75:
                _place_coin_arc(grid, c - 1, gap_w + 2, GAMEPLAY_H - 4)
            c += gap_w + rng.randint(min_gap_pad, min_gap_pad + 2)

        elif motif == "stairs":
            asc = rng.random() < 0.65
            # Cap descending stairs (left-edge sheer cliff) <= 3 tiles (48 px) so every jump is strictly playable
            sh = rng.randint(2, 3) if (difficulty_tier == "easy" or not asc) else rng.randint(3, 5)
            c = _place_staircase(grid, c, sh, ascending=asc, flat_top=rng.randint(1, 2))
            c += rng.randint(min_gap_pad, min_gap_pad + 2)

        elif motif == "twin_stairs":
            sh = rng.randint(3, 4)
            c = _place_staircase(grid, c, sh, ascending=True, flat_top=1)
            gap_w = 2 if difficulty_tier != "hard" else rng.randint(2, 3)
            if c + gap_w + sh < width - 5:
                grid[GAMEPLAY_H - 2 :, c : c + gap_w] = SKY
                _place_coin_arc(grid, c, gap_w, GAMEPLAY_H - 2 - sh - 2)
                c += gap_w
                c = _place_staircase(grid, c, sh, ascending=False, flat_top=1)
            c += rng.randint(min_gap_pad, min_gap_pad + 2)

        elif motif == "high_platforms":
            span = rng.randint(6, 10)
            if c + span < width - 6:
                grid[9, c : c + 3] = BRICK
                grid[6, c + 3 : c + span] = BRICK
                if rng.random() < 0.6:
                    grid[6, c + 3 + (span - 3) // 2] = QBLOCK
                _place_coin_arc(grid, c + 4, max(3, span - 5), 4)
            c += span + rng.randint(min_gap_pad, min_gap_pad + 2)

        else:  # coin_run
            span = rng.randint(4, 6)
            _place_coin_arc(grid, c, span, GAMEPLAY_H - 4)
            if rng.random() < 0.5:
                grid[8, c + span // 2] = QBLOCK
            c += span + rng.randint(min_gap_pad, min_gap_pad + 2)

    return grid


def save_contact_sheet(imgs: List[Image.Image], out_path: Path, cols: int = 2, pad: int = 8) -> None:
    if not imgs:
        return
    w, h = imgs[0].size
    rows = (len(imgs) + cols - 1) // cols
    canvas = Image.new("RGB", (cols * w + (cols + 1) * pad, rows * h + (rows + 1) * pad), (20, 20, 26))
    for i, im in enumerate(imgs):
        r, c = divmod(i, cols)
        canvas.paste(im, (pad + c * (w + pad), pad + r * (h + pad)))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Create a 100% original public Super Giovanni dataset.")
    parser.add_argument("--output_dir", type=Path, default=REPO_ROOT / "data" / "giovanni_public")
    parser.add_argument("--num_levels", type=int, default=60, help="Number of full 14×W tilemap levels to create")
    parser.add_argument("--level_width", type=int, default=96, help="Width in tiles per level (default: 96)")
    parser.add_argument("--export_images", action="store_true",
                        help="Also export crisp 64×256 PNG strips for pixel-space DCGAN training")
    parser.add_argument("--theme", type=str, default="overworld", choices=[*BIOME_THEMES, "all"])
    parser.add_argument("--patches_per_level", type=int, default=4,
                        help="Number of 64×256 image strips to export per level when --export_images is set")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.level_width < 32:
        raise ValueError(f"--level_width must be >= 32, got {args.level_width}")

    rng = random.Random(args.seed)
    tilemap_dir = args.output_dir / "tilemaps"
    tilemap_dir.mkdir(parents=True, exist_ok=True)
    # Remove stale files from earlier runs in the same output_dir so trainers never mix datasets
    for old in tilemap_dir.glob("giovanni_level_*.txt"):
        old.unlink()

    renderers = {t: GiovanniTileRenderer(theme=t) for t in BIOME_THEMES}
    levels: List[np.ndarray] = []
    attempts = 0

    tiers = ("easy", "medium", "hard")
    while len(levels) < args.num_levels and attempts < args.num_levels * 5:
        attempts += 1
        tier = tiers[len(levels) % len(tiers)]
        grid = generate_procedural_level(args.level_width, rng, difficulty_tier=tier)
        metrics = evaluate_tile_grid(grid)
        if not metrics.playable or metrics.pipe_integrity < 1.0:
            continue
        idx = len(levels)
        (tilemap_dir / f"giovanni_level_{idx:03d}.txt").write_text(grid_to_ascii(grid) + "\n", encoding="utf-8")
        levels.append(grid)

    if len(levels) < args.num_levels:
        raise RuntimeError(f"Underproduced dataset: generated {len(levels)}/{args.num_levels} playable levels in {attempts} attempts")

    exported_images = 0
    preview_imgs: List[Image.Image] = []
    if args.export_images:
        img_dir = args.output_dir / "images"
        img_dir.mkdir(parents=True, exist_ok=True)
        for old in img_dir.glob("giovanni_*.png"):
            old.unlink()
        chunk_w = 32  # 14×32 tiles -> 224×512 native -> 64×256 NEAREST
        for idx, grid in enumerate(levels):
            theme = BIOME_THEMES[idx % len(BIOME_THEMES)] if args.theme == "all" else args.theme
            renderer = renderers[theme]
            max_start = max(0, grid.shape[1] - chunk_w)
            step = max(1, max_start // max(1, args.patches_per_level)) if max_start > 0 else 0
            for p_idx in range(args.patches_per_level):
                x0 = min(max_start, p_idx * step)
                sub = grid[:, x0 : x0 + chunk_w]
                native = renderer.render(sub, add_decor=True)
                if len(preview_imgs) < 12 and p_idx == 0:
                    preview_imgs.append(native)
                strip_64x256 = native.resize((256, 64), resample=Image.Resampling.NEAREST)
                strip_64x256.save(img_dir / f"giovanni_{theme}_{idx:03d}_p{p_idx:02d}.png")
                exported_images += 1
        save_contact_sheet(preview_imgs, args.output_dir / "preview_public_dataset.png", cols=2, pad=8)

    meta = {
        "name": "Super Giovanni Procedural Public Dataset",
        "license": "CC0-1.0 / MIT (100% original procedural levels & sprites, zero copyrighted assets)",
        "num_levels": len(levels),
        "level_shape_tiles": [GAMEPLAY_H, args.level_width],
        "playable_pct": 100.0,
        "pipe_integrity_pct": 100.0,
        "exported_64x256_images": exported_images,
        "theme": args.theme,
        "seed": args.seed,
    }
    (args.output_dir / "dataset_info.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    print(f"✅ Created {len(levels)} 100% original, playable Super Giovanni levels → {tilemap_dir}")
    if exported_images:
        print(f"🖼️  Exported {exported_images} crisp 64×256 PNGs → {args.output_dir / 'images'}")
        print(f"📋 Preview sheet → {args.output_dir / 'preview_public_dataset.png'}")


if __name__ == "__main__":
    main()
