# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Marsmensch <marsmensch+928334@users.noreply.github.com>
"""
Generate crisp 16x16 8-bit level strips from a trained Tile-Space VAE checkpoint.

Outputs:
- Crisp 224x512 PNG level images (clouds, bricks, '?' blocks, pipes, coins)
- Matching ASCII .txt tilemaps
- Overview contact sheet grid.png and JSON playability report (scores.json)

Usage (from project root):
    ./venv/bin/python src/generate_tile_levels.py --checkpoint checkpoints/tile_vae_public/tile_vae_epoch_060.pt --count 24 --playable_only --save_grid
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import sys
import time
from pathlib import Path
from typing import List

import numpy as np
import torch

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from tile_models import TileVAE
from tile_renderer import BIOME_THEMES, GiovanniTileRenderer
from tile_vocab import (
    GAMEPLAY_H,
    GAN_H,
    NUM_TILES,
    evaluate_tile_grid,
    grid_to_ascii,
    repair_pipes,
)
from utils import REPO_ROOT, get_device, load_checkpoint, sample_truncated_normal, set_seed


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate crisp Tile-Space Super Giovanni levels.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--count", type=int, default=24)
    parser.add_argument("--output_dir", type=Path, default=REPO_ROOT / "generated" / "tile_levels_24")
    parser.add_argument("--truncation", type=float, default=0.9)
    parser.add_argument("--playable_only", action="store_true",
                        help="Keep only levels that pass the Jump-Arc left-to-right playability validator")
    parser.add_argument("--no_pipe_repair", action="store_true",
                        help="Disable structural pipe pairing/grounding post-process")
    parser.add_argument("--theme", type=str, default="overworld",
                        choices=[*BIOME_THEMES, "all"],
                        help="Visual biome theme ('overworld', 'underground', 'night', 'castle', or 'all' to cycle)")
    parser.add_argument("--save_grid", action="store_true")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "mps", "cuda", "cpu"])
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    device = get_device(args.device)
    ckpt = load_checkpoint(args.checkpoint, device)

    model_type = ckpt.get("model_type", "tile_vae")
    if model_type != "tile_vae":
        raise ValueError(f"Unsupported checkpoint model_type={model_type!r}; expected 'tile_vae'.")
    nz = int(ckpt.get("nz", 32))
    model = TileVAE(
        nz=nz,
        base_ch=int(ckpt.get("base_ch", 64)),
        num_tiles=int(ckpt.get("num_tiles", NUM_TILES)),
    ).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    decode_fn = lambda z_in: model.decode(z_in)

    renderers = {t: GiovanniTileRenderer(theme=t) for t in BIOME_THEMES}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    txt_dir = args.output_dir / "tilemaps"
    txt_dir.mkdir(parents=True, exist_ok=True)

    kept_grids: List[np.ndarray] = []
    kept_imgs = []
    records = []
    total_generated = 0
    total_playable = 0

    t0 = time.time()
    with torch.no_grad():
        max_attempts = args.count * 10
        while len(kept_grids) < args.count and total_generated < max_attempts:
            batch = min(32, max_attempts - total_generated)
            z = sample_truncated_normal((batch, nz, 1, 1), args.truncation, device)
            probs = decode_fn(z)
            ids = probs.argmax(dim=1).cpu().numpy()

            for i in range(batch):
                total_generated += 1
                grid = ids[i, GAN_H - GAMEPLAY_H :, :]
                if not args.no_pipe_repair:
                    grid = repair_pipes(grid)
                metrics = evaluate_tile_grid(grid)
                if metrics.playable:
                    total_playable += 1
                if args.playable_only and not metrics.playable:
                    continue

                idx = len(kept_grids)
                chosen_theme = BIOME_THEMES[idx % len(BIOME_THEMES)] if args.theme == "all" else args.theme
                img = renderers[chosen_theme].render(grid, add_decor=True)
                img_path = args.output_dir / f"giovanni_{chosen_theme}_{idx:03d}.png"
                img.save(img_path)
                (txt_dir / f"giovanni_{chosen_theme}_{idx:03d}.txt").write_text(grid_to_ascii(grid) + "\n", encoding="utf-8")

                kept_grids.append(grid)
                kept_imgs.append(img)
                records.append({"file": img_path.name, "theme": chosen_theme, **asdict(metrics)})
                if len(kept_grids) >= args.count:
                    break

    elapsed_ms = (time.time() - t0) * 1000.0
    ms_per_level = elapsed_ms / max(1, total_generated)

    if args.save_grid and kept_imgs:
        from PIL import Image
        imgs = kept_imgs[:24]
        w, h = imgs[0].size
        cols, pad = 2, 8
        rows = (len(imgs) + cols - 1) // cols
        canvas = Image.new("RGB", (cols * w + (cols + 1) * pad, rows * h + (rows + 1) * pad), (20, 20, 26))
        for i, im in enumerate(imgs):
            r, c = divmod(i, cols)
            canvas.paste(im, (pad + c * (w + pad), pad + r * (h + pad)))
        canvas.save(args.output_dir / "grid.png")

    report = {
        "checkpoint": str(args.checkpoint),
        "device": str(device),
        "total_generated": total_generated,
        "kept": len(kept_grids),
        "playable_rate_pct": round(100.0 * total_playable / max(1, total_generated), 2),
        "avg_pipe_integrity": round(float(np.mean([r["pipe_integrity"] for r in records])), 4) if records else 0.0,
        "avg_ms_per_level_including_render": round(ms_per_level, 2),
        "items": records,
    }
    (args.output_dir / "scores.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"🚀 Generated {total_generated} candidates → kept {len(kept_grids)} levels in {elapsed_ms:.0f} ms ({ms_per_level:.1f} ms/level)")
    print(f"🎮 Playable rate: {report['playable_rate_pct']}% | Avg pipe integrity: {report['avg_pipe_integrity']:.3f}")
    print(f"🖼️  Outputs saved → {args.output_dir}")
    if len(kept_grids) < args.count:
        raise RuntimeError(
            f"Underproduced playable tile levels: kept {len(kept_grids)}/{args.count} after {total_generated} attempts"
        )


if __name__ == "__main__":
    main()
