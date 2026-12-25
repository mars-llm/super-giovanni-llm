# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Marsmensch <marsmensch+928334@users.noreply.github.com>
"""
Batch generator for Super Giovanni 8-bit level strips from a trained Wide-DCGAN checkpoint.

Features:
- Automatically restores architecture & image_size from checkpoint metadata (prefers EMA weights)
- Generates dozens or hundreds of random level strips in one command
- Optional Best-of-N Reward Filtering (--oversample 4 generates 4× candidates and keeps the top --count)
- Proper rejection-resampling truncation trick (--truncation)
- Optional crisp nearest-neighbor upscaling (--upscale 2 or 4)
- Optional overview contact sheet (--save_grid) and latent interpolation (--interpolate N)

Usage (from project root):
    python src/generate.py --checkpoint checkpoints/gan_epoch_060.pt --count 50 --oversample 3 --upscale 2 --save_grid
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torchvision.utils import save_image

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from models import Generator
from reward import score_batch
from utils import REPO_ROOT, get_device, load_checkpoint, sample_truncated_normal, set_seed, snap_to_nes_palette


def load_generator_from_checkpoint(
    ckpt_path: Path, device: torch.device, use_raw: bool = False
) -> Generator:
    ckpt = load_checkpoint(ckpt_path, device)
    image_size = tuple(ckpt.get("image_size", [64, 256]))
    nz = int(ckpt.get("nz", 128))
    ngf = int(ckpt.get("ngf", 64))
    upsample_mode = str(ckpt.get("upsample_mode", "nearest"))
    refine = bool(ckpt.get("refine", False))

    netG = Generator(
        nz=nz, ngf=ngf, image_size=image_size, upsample_mode=upsample_mode, refine=refine
    ).to(device)

    if not use_raw and "generator_ema" in ckpt:
        print(f"✨ Loaded EMA weights ({image_size[0]}×{image_size[1]}, upsample={upsample_mode}, refine={refine})")
        netG.load_state_dict(ckpt["generator_ema"])
        # Re-normalize spectral_norm unit singular vectors in case of legacy EMA checkpoints
        with torch.no_grad():
            for m in netG.modules():
                if hasattr(m, "weight_u") and hasattr(m, "weight_v") and hasattr(m, "weight_orig"):
                    m.weight_u.copy_(F.normalize(m.weight_u, dim=0, eps=1e-12))
                    m.weight_v.copy_(F.normalize(m.weight_v, dim=0, eps=1e-12))
    else:
        print(f"⚙️  Loaded raw generator weights ({image_size[0]}×{image_size[1]}, upsample={upsample_mode}, refine={refine})")
        netG.load_state_dict(ckpt["generator"])

    netG.eval()
    return netG


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Super Giovanni 8-bit level strips.")
    parser.add_argument("--checkpoint", type=Path, required=True, help="Path to .pt checkpoint")
    parser.add_argument("--count", type=int, default=30, help="Number of level strips to save")
    parser.add_argument("--oversample", type=int, default=1,
                        help="Generate count * oversample candidates and keep top --count by visual reward")
    parser.add_argument("--batch_size", type=int, default=16, help="Generation batch size")
    parser.add_argument("--output_dir", type=Path, default=REPO_ROOT / "generated" / "batch")
    parser.add_argument("--truncation", type=float, default=0.85,
                        help="Rejection-truncation sigma (0.7-1.0; 0 disables truncation)")
    parser.add_argument("--upscale", type=int, default=1,
                        help="Nearest-neighbor integer upscale factor (e.g. 2 or 4 for crisp viewing)")
    parser.add_argument("--nes_palette", action="store_true",
                        help="Optional post-processing: snap pixels to the authentic 54-color NES PPU palette")
    parser.add_argument("--save_grid", action="store_true",
                        help="Also save an overview contact sheet grid.png")
    parser.add_argument("--interpolate", type=int, default=0,
                        help="If > 1, also generate an N-step latent interpolation sheet")
    parser.add_argument("--raw_weights", action="store_true",
                        help="Use non-EMA weights even if EMA weights exist")
    parser.add_argument("--device", type=str, default="auto",
                        choices=["auto", "mps", "cuda", "cpu"])
    parser.add_argument("--seed", type=int, default=None, help="Optional RNG seed")
    args = parser.parse_args()

    if args.count < 1:
        raise ValueError(f"--count must be >= 1 (got {args.count})")
    if args.batch_size < 1:
        raise ValueError(f"--batch_size must be >= 1 (got {args.batch_size})")

    if args.seed is not None:
        set_seed(args.seed)

    device = get_device(args.device)
    print(f"🚀 Device: {device}")

    netG = load_generator_from_checkpoint(args.checkpoint, device, use_raw=args.raw_weights)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    oversample = max(1, args.oversample)
    total_candidates = args.count * oversample
    print(f"🎨 Generating {total_candidates} candidates (keeping top {args.count}, oversample={oversample}×)...")

    candidates = []
    remaining = total_candidates

    with torch.no_grad():
        while remaining > 0:
            cur = min(args.batch_size, remaining)
            z = sample_truncated_normal((cur, netG.nz, 1, 1), args.truncation, device)
            fakes = netG(z).cpu()
            fakes_01 = ((fakes + 1.0) / 2.0).clamp(0.0, 1.0)
            if args.nes_palette:
                fakes_01 = snap_to_nes_palette(fakes_01)
            breakdowns = score_batch(fakes_01, input_range="0_1")
            for i in range(cur):
                candidates.append((fakes_01[i], breakdowns[i]))
            remaining -= cur

        all_totals = [b.total for _, b in candidates]
        if oversample > 1:
            candidates.sort(key=lambda item: item[1].total, reverse=True)
        selected = candidates[: args.count]
        selected_totals = [b.total for _, b in selected]

        saved_tensors = []
        score_records = []
        for idx, (img_01, br) in enumerate(selected):
            out_img = img_01.unsqueeze(0)
            if args.upscale > 1:
                out_img = F.interpolate(out_img, scale_factor=args.upscale, mode="nearest")
            out_img = out_img.squeeze(0)
            out_path = args.output_dir / f"giovanni_level_{idx:03d}.png"
            save_image(out_img, out_path)
            saved_tensors.append(out_img)
            score_records.append({"file": out_path.name, **asdict(br)})

        scores_path = args.output_dir / "scores.json"
        scores_path.write_text(
            json.dumps(
                {
                    "checkpoint": str(args.checkpoint),
                    "candidates_generated": total_candidates,
                    "kept": len(selected),
                    "oversample": oversample,
                    "truncation": args.truncation,
                    "candidates_mean_reward": round(float(np.mean(all_totals)), 4),
                    "kept_mean_reward": round(float(np.mean(selected_totals)), 4),
                    "kept_max_reward": round(float(np.max(selected_totals)), 4),
                    "items": score_records,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        print(
            f"🏆 Reward stats | All candidates mean: {np.mean(all_totals):.4f} → "
            f"Kept top-{len(selected)} mean: {np.mean(selected_totals):.4f} "
            f"(max: {np.max(selected_totals):.4f})"
        )

        if args.save_grid and saved_tensors:
            stacked = torch.stack(saved_tensors[:32], dim=0)
            nrow = 2 if netG.image_size[1] >= netG.image_size[0] * 2 else 4
            grid_path = args.output_dir / "grid.png"
            save_image(stacked, grid_path, nrow=nrow, padding=4)
            print(f"🖼️  Overview grid saved → {grid_path}")

        if args.interpolate > 1:
            z_start = sample_truncated_normal((1, netG.nz, 1, 1), args.truncation, device)
            z_end = sample_truncated_normal((1, netG.nz, 1, 1), args.truncation, device)
            alphas = torch.linspace(0.0, 1.0, args.interpolate, device=device).view(-1, 1, 1, 1)
            z_walk = (1.0 - alphas) * z_start + alphas * z_end
            walk_imgs = netG(z_walk).cpu()
            walk_imgs = ((walk_imgs + 1.0) / 2.0).clamp(0.0, 1.0)
            if args.nes_palette:
                walk_imgs = snap_to_nes_palette(walk_imgs)
            if args.upscale > 1:
                walk_imgs = F.interpolate(walk_imgs, scale_factor=args.upscale, mode="nearest")
            interp_path = args.output_dir / "interpolation_grid.png"
            save_image(walk_imgs, interp_path, nrow=2, padding=4)
            print(f"🎞️  Latent interpolation saved → {interp_path}")

    print(f"✅ Done! Saved {args.count} images + scores.json to {args.output_dir}")


if __name__ == "__main__":
    main()
