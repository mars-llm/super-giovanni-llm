# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Marsmensch <marsmensch+928334@users.noreply.github.com>
"""
Lightweight 8-bit Platformer Visual Reward Scorer (zero pretrained weights).

Evaluates generated 64×256 (or similar) level strips on 5 interpretable visual criteria:
  1. ground_presence   (0.25): Bottom band distinct from sky/background (ground/lava/floor)
  2. sky_calmness      (0.20): Top band is coherent (sky/night/ceiling) rather than static noise
  3. mid_structure     (0.20): Middle band has meaningful platform/pipe/block variance (not blank/collapsed)
  4. nes_crispness     (0.20): High fraction of pixels concentrated in a compact NES-like color palette
  5. axis_edge_clarity (0.15): Sharp horizontal/vertical tile edges vs. blurry/muddy mush

Can be imported by generate.py (--oversample best-of-N filtering) and train_gan.py (article metrics),
or run standalone to rank a folder of generated images:
    python src/reward.py --input_dir generated/batch
"""
from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import List, Tuple, Union

import numpy as np
from PIL import Image
import torch


@dataclass
class RewardBreakdown:
    total: float
    ground_presence: float
    sky_calmness: float
    mid_structure: float
    nes_crispness: float
    axis_edge_clarity: float


def _to_uint8_hwc(img: Union[Image.Image, np.ndarray, torch.Tensor], input_range: str = "auto") -> np.ndarray:
    if isinstance(img, Image.Image):
        return np.asarray(img.convert("RGB"), dtype=np.uint8)
    if isinstance(img, torch.Tensor):
        t = img.detach().cpu()
        if t.ndim == 4:
            t = t[0]
        if input_range == "-1_1" or (input_range == "auto" and t.min() < -0.05):
            t = (t + 1.0) / 2.0
        t = t.clamp(0.0, 1.0)
        return (t.permute(1, 2, 0).numpy() * 255.0).round().astype(np.uint8)
    arr = np.asarray(img)
    if arr.dtype != np.uint8:
        if arr.max() <= 1.0:
            arr = (np.clip(arr, 0.0, 1.0) * 255.0).round().astype(np.uint8)
        else:
            arr = np.clip(arr, 0, 255).astype(np.uint8)
    return arr


def score_image(img: Union[Image.Image, np.ndarray, torch.Tensor], input_range: str = "auto") -> RewardBreakdown:
    """Compute a 0.0-1.0 8-bit platformer visual reward score with interpretable sub-scores."""
    rgb = _to_uint8_hwc(img, input_range=input_range)
    h, w, _ = rgb.shape
    f = rgb.astype(np.float32) / 255.0

    # Bands
    top_end = max(1, int(h * 0.35))
    bot_start = min(h - 1, int(h * 0.78))
    top_band = f[:top_end]
    mid_band = f[top_end:bot_start]
    bot_band = f[bot_start:]

    # 1) Ground presence: bottom band should differ clearly from dominant top/sky color
    sky_color = np.median(top_band.reshape(-1, 3), axis=0)
    bot_diff = np.linalg.norm(bot_band - sky_color, axis=2)
    non_sky_frac = float((bot_diff > 0.18).mean())
    # Ideal ground coverage in bottom band is ~45%..95% (allows pits/gaps!)
    if non_sky_frac < 0.15:
        ground_presence = non_sky_frac / 0.15 * 0.3
    elif non_sky_frac <= 0.95:
        ground_presence = min(1.0, 0.3 + (non_sky_frac - 0.15) / 0.55 * 0.7)
    else:
        ground_presence = 0.9

    # 2) Sky calmness: top band should have low pixel-to-pixel static noise
    top_dx = np.abs(np.diff(top_band, axis=1)).mean()
    top_dy = np.abs(np.diff(top_band, axis=0)).mean()
    top_grad = float(0.5 * (top_dx + top_dy))
    # Real NES sky has top_grad ~0.01–0.07; random noise has ~0.33
    sky_calmness = float(np.clip(1.0 - max(0.0, top_grad - 0.06) / 0.18, 0.0, 1.0))

    # 3) Mid-level structure: meaningful variance without being pure noise or flat blank
    global_std = float(f.std())
    mid_std = float(mid_band.std())
    if global_std < 0.08 or mid_std < 0.06:
        mid_structure = float(min(global_std / 0.08, mid_std / 0.06) * 0.3)
    else:
        # Penalize pure uniform noise (where pixel-to-pixel diff is huge everywhere)
        mid_dx = float(np.abs(np.diff(mid_band, axis=1)).mean())
        noise_penalty = float(np.clip(1.0 - max(0.0, mid_dx - 0.16) / 0.18, 0.0, 1.0))
        variance_score = float(np.clip((mid_std - 0.06) / 0.16, 0.0, 1.0))
        mid_structure = variance_score * noise_penalty

    # 4) NES palette crispness: quantize to 4-bit/channel (4096 bins) and measure
    #    concentration in the top-12 dominant color bins.
    q = (rgb >> 4).astype(np.int32)
    bins = (q[:, :, 0] << 8) | (q[:, :, 1] << 4) | q[:, :, 2]
    counts = np.bincount(bins.ravel(), minlength=4096)
    top12_frac = float(np.sort(counts)[-12:].sum()) / float(h * w)
    # Real NES maps: ~0.78–0.98 in top-12 quantized bins; muddy/noisy outputs: ~0.20–0.55
    nes_crispness = float(np.clip((top12_frac - 0.35) / 0.55, 0.0, 1.0))

    # 5) Axis-aligned edge clarity: sharp horizontal/vertical tile boundaries
    gx = np.abs(np.diff(f, axis=1)).mean(axis=2)
    gy = np.abs(np.diff(f, axis=0)).mean(axis=2)
    sharp_edge_frac = float(0.5 * ((gx > 0.15).mean() + (gy > 0.15).mean()))
    # Ideal sharp-edge density for 64×256 NES strips is ~0.04–0.22
    if sharp_edge_frac < 0.02:
        axis_edge_clarity = sharp_edge_frac / 0.02 * 0.3
    elif sharp_edge_frac <= 0.25:
        axis_edge_clarity = min(1.0, 0.4 + (sharp_edge_frac - 0.02) / 0.12 * 0.6)
    else:
        axis_edge_clarity = float(np.clip(1.0 - (sharp_edge_frac - 0.25) / 0.35, 0.0, 1.0))

    total = (
        0.25 * ground_presence
        + 0.20 * sky_calmness
        + 0.20 * mid_structure
        + 0.20 * nes_crispness
        + 0.15 * axis_edge_clarity
    )

    return RewardBreakdown(
        total=round(float(total), 4),
        ground_presence=round(float(ground_presence), 4),
        sky_calmness=round(float(sky_calmness), 4),
        mid_structure=round(float(mid_structure), 4),
        nes_crispness=round(float(nes_crispness), 4),
        axis_edge_clarity=round(float(axis_edge_clarity), 4),
    )


def score_batch(batch: torch.Tensor, input_range: str = "auto") -> List[RewardBreakdown]:
    """Score a (B, 3, H, W) tensor batch."""
    return [score_image(batch[i], input_range=input_range) for i in range(batch.size(0))]


def rank_folder(input_dir: Path) -> List[Tuple[Path, RewardBreakdown]]:
    exts = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}
    files = [
        p for p in sorted(input_dir.iterdir())
        if p.is_file() and p.suffix.lower() in exts and not p.name.endswith("grid.png")
    ]
    results: List[Tuple[Path, RewardBreakdown]] = []
    for p in files:
        with Image.open(p) as im:
            results.append((p, score_image(im)))
    results.sort(key=lambda item: item[1].total, reverse=True)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Score and rank 8-bit Super Giovanni level images.")
    parser.add_argument("--input_dir", type=Path, required=True, help="Folder of images to score")
    parser.add_argument("--top_k", type=int, default=10, help="Show top-K highest scoring images")
    parser.add_argument("--json_out", type=Path, default=None, help="Optional JSON report path")
    args = parser.parse_args()

    ranked = rank_folder(args.input_dir)
    if not ranked:
        raise SystemExit(f"No images found in {args.input_dir}")

    totals = [r.total for _, r in ranked]
    print(f"📊 Scored {len(ranked)} images in {args.input_dir}")
    print(f"   Mean: {np.mean(totals):.4f} | Median: {np.median(totals):.4f} | "
          f"Min: {np.min(totals):.4f} | Max: {np.max(totals):.4f}\n")

    print(f"🏆 Top {min(args.top_k, len(ranked))}:")
    for rank, (p, br) in enumerate(ranked[: args.top_k], start=1):
        print(
            f"  #{rank:2d} {p.name:30s} | total={br.total:.4f} "
            f"(ground={br.ground_presence:.2f}, sky={br.sky_calmness:.2f}, "
            f"mid={br.mid_structure:.2f}, crisp={br.nes_crispness:.2f}, edge={br.axis_edge_clarity:.2f})"
        )

    if args.json_out is not None:
        payload = {
            "count": len(ranked),
            "mean": round(float(np.mean(totals)), 4),
            "median": round(float(np.median(totals)), 4),
            "min": round(float(np.min(totals)), 4),
            "max": round(float(np.max(totals)), 4),
            "items": [{"file": p.name, **asdict(br)} for p, br in ranked],
        }
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"\n💾 JSON report saved → {args.json_out}")


if __name__ == "__main__":
    main()
