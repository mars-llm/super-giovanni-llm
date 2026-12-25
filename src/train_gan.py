# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Marsmensch <marsmensch+928334@users.noreply.github.com>
"""
Training script for the Super Giovanni Pixel-Space Wide-DCGAN (Apple Silicon MPS / CUDA / CPU).

Features:
- Automatic device detection (MPS > CUDA > CPU) with MPS-safe DataLoader settings
- Supports 64×256 (default), 64×128, and 64×64 level strips
- Spectral Normalization + Hinge Loss (default) or BCEWithLogitsLoss
- Light pixel-art-safe DiffAugment (small horizontal shift + subtle brightness jitter)
- Corrected Exponential Moving Average (EMA) for Generator weights (float tensors only)
- Checkpoint resume (--resume), loss curve plotting, and crisp nearest-upscaled previews

Usage (from project root):
    python src/train_gan.py --epochs 200 --batch_size 32
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import platform
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms, utils as vutils
from tqdm import tqdm

# Allow running both `python src/train_gan.py` and `cd src && python train_gan.py`
SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from models import Discriminator, Generator
from reward import score_batch
from utils import REPO_ROOT, get_device, load_checkpoint, set_seed


IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}


class FlatImageDataset(Dataset):
    """Loads all RGB images recursively from a folder (no class subfolders required)."""

    def __init__(self, root: Path, transform=None):
        self.root = Path(root)
        self.transform = transform
        if not self.root.exists():
            raise RuntimeError(f"Dataset directory does not exist: {self.root}")
        self.files = [
            p for p in sorted(self.root.rglob("*"))
            if p.is_file() and p.suffix.lower() in IMAGE_EXTS
        ]
        if not self.files:
            raise RuntimeError(
                f"No images found in {self.root}. Run `python src/create_giovanni_dataset.py --export_images` first."
            )

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, idx: int) -> torch.Tensor:
        with Image.open(self.files[idx]) as im:
            img = im.convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        return img


class EMA:
    """
    Exponential Moving Average of Generator learnable parameters.
    Buffers (spectral_norm singular vectors weight_u/weight_v, BatchNorm stats, and integer counters)
    are copied verbatim rather than linearly averaged so unit singular vectors never collapse in eval().
    """

    def __init__(self, model: nn.Module, decay: float = 0.999):
        self.decay = decay
        self.param_names = {name for name, _ in model.named_parameters()}
        self.shadow: Dict[str, torch.Tensor] = {
            k: v.detach().clone() for k, v in model.state_dict().items()
        }

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        for name, tensor in model.state_dict().items():
            if name in self.param_names and tensor.is_floating_point():
                self.shadow[name].mul_(self.decay).add_(tensor.detach(), alpha=1.0 - self.decay)
            else:
                self.shadow[name].copy_(tensor.detach())

    @torch.no_grad()
    def copy_to(self, model: nn.Module) -> None:
        model.load_state_dict(self.shadow)
        # Re-normalize spectral_norm unit singular vectors for the EMA weight_orig
        for m in model.modules():
            if hasattr(m, "weight_u") and hasattr(m, "weight_v") and hasattr(m, "weight_orig"):
                w_mat = m.weight_orig.reshape(m.weight_u.size(0), -1)
                u = F.normalize(m.weight_u, dim=0, eps=1e-12)
                for _ in range(3):
                    v = F.normalize(torch.mv(w_mat.t(), u), dim=0, eps=1e-12)
                    u = F.normalize(torch.mv(w_mat, v), dim=0, eps=1e-12)
                m.weight_u.copy_(u)
                m.weight_v.copy_(v)


def diff_augment(x: torch.Tensor, max_shift_x: int = 8, brightness: float = 0.0) -> torch.Tensor:
    """
    Differentiable pixel-art-safe augmentation applied to both real and fake batches
    before the Discriminator: integer horizontal roll (brightness jitter defaults to 0.0
    to keep NES palette colors crisp).
    """
    if max_shift_x > 0:
        shift = int(torch.randint(-max_shift_x, max_shift_x + 1, (1,)).item())
        if shift != 0:
            x = torch.roll(x, shifts=shift, dims=3)
    if brightness > 0:
        b = (torch.rand(x.size(0), 1, 1, 1, device=x.device) * 2.0 - 1.0) * brightness
        x = (x + b).clamp(-1.0, 1.0)
    return x


def save_preview_grid(
    netG: Generator,
    ema: EMA,
    fixed_noise: torch.Tensor,
    output_path: Path,
    upscale: int = 2,
) -> Tuple[float, float]:
    """
    Generate a crisp nearest-upscaled preview grid using EMA weights in eval() mode.
    Returns (mean_reward, max_reward) on the native-resolution EMA preview batch.
    """
    original_state = {k: v.detach().clone() for k, v in netG.state_dict().items()}
    was_training = netG.training
    ema.copy_to(netG)
    netG.eval()
    try:
        with torch.no_grad():
            native_samples = netG(fixed_noise).cpu()
            native_samples_01 = ((native_samples + 1.0) / 2.0).clamp(0.0, 1.0)
            rewards = [b.total for b in score_batch(native_samples_01, input_range="0_1")]
            mean_r = float(np.mean(rewards))
            max_r = float(np.max(rewards))
            vis = native_samples
            if upscale > 1:
                vis = F.interpolate(vis, scale_factor=upscale, mode="nearest")
            nrow = 2 if vis.size(3) >= vis.size(2) * 2 else 4
            vutils.save_image(
                vis,
                output_path,
                normalize=True,
                value_range=(-1.0, 1.0),
                nrow=nrow,
                padding=4,
            )
            return mean_r, max_r
    finally:
        netG.load_state_dict(original_state)
        netG.train(was_training)


def save_loss_curve(
    d_losses: List[float],
    g_losses: List[float],
    reward_points: List[Tuple[int, float]],
    output_path: Path,
) -> None:
    if not d_losses:
        return
    epochs = list(range(1, len(d_losses) + 1))
    if reward_points:
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 6.5), sharex=True)
    else:
        fig, ax1 = plt.subplots(figsize=(8, 4))
        ax2 = None

    ax1.plot(epochs, d_losses, label="Discriminator Loss")
    ax1.plot(epochs, g_losses, label="Generator Loss")
    ax1.set_ylabel("Hinge / BCE Loss")
    ax1.set_title("Super Giovanni Wide-DCGAN - Training Loss and Visual Reward")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    if ax2 is not None:
        r_epochs, r_vals = zip(*reward_points)
        ax2.plot(r_epochs, r_vals, marker="o", color="#2ca02c", label="EMA Preview Visual Reward")
        ax2.set_xlabel("Epoch")
        ax2.set_ylabel("Reward (0–1)")
        ax2.set_ylim(0.0, 1.0)
        ax2.legend()
        ax2.grid(True, alpha=0.3)
    else:
        ax1.set_xlabel("Epoch")

    fig.tight_layout()
    fig.savefig(output_path, dpi=130)
    plt.close(fig)


def append_metrics_csv(
    csv_path: Path,
    row: Dict[str, object],
) -> None:
    fieldnames = [
        "epoch", "d_loss", "g_loss", "epoch_sec", "imgs_per_sec",
        "ema_reward_mean", "ema_reward_max",
    ]
    write_header = not csv_path.exists()
    with csv_path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Super Giovanni Pixel-Space Wide-DCGAN")
    parser.add_argument("--data_dir", type=Path, default=REPO_ROOT / "data" / "giovanni_public" / "images")
    parser.add_argument("--checkpoint_dir", type=Path, default=REPO_ROOT / "checkpoints")
    parser.add_argument("--sample_dir", type=Path, default=REPO_ROOT / "generated")
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--image_size", type=int, nargs=2, default=[64, 256],
                        metavar=("H", "W"), help="Target H W (default: 64 256; also 64 128 or 64 64)")
    parser.add_argument("--nz", type=int, default=128, help="Latent vector dimension")
    parser.add_argument("--ngf", type=int, default=64, help="Generator base feature channels")
    parser.add_argument("--ndf", type=int, default=64, help="Discriminator base feature channels")
    parser.add_argument("--upsample_mode", type=str, default="nearest",
                        choices=["nearest", "transpose"],
                        help="Generator upsampling: 'nearest' avoids checkerboard artifacts")
    parser.add_argument("--refine", action="store_true",
                        help="Add a second 3×3 refinement conv per Generator upsampling stage (sharper pixel art)")
    parser.add_argument("--patchgan", action="store_true",
                        help="Use combined Global + 4×16 PatchGAN Discriminator to penalize local blur")
    parser.add_argument("--loss", type=str, default="hinge", choices=["hinge", "bce"],
                        help="GAN loss: 'hinge' (recommended with spectral norm) or 'bce'")
    parser.add_argument("--lr_g", type=float, default=0.0002, help="Generator learning rate")
    parser.add_argument("--lr_d", type=float, default=0.0001, help="Discriminator learning rate (TTUR: half of lr_g)")
    parser.add_argument("--brightness_jitter", type=float, default=0.0,
                        help="DiffAugment brightness jitter (0.0 recommended for crisp NES colors)")
    parser.add_argument("--ema_decay", type=float, default=0.995, help="EMA decay for Generator")
    parser.add_argument("--hflip_prob", type=float, default=0.25,
                        help="Random horizontal flip probability")
    parser.add_argument("--no_diffaugment", action="store_true",
                        help="Disable pixel-art-safe DiffAugment")
    parser.add_argument("--sample_every", type=int, default=5,
                        help="Save preview grid every N epochs")
    parser.add_argument("--save_every", type=int, default=20,
                        help="Save checkpoint every N epochs")
    parser.add_argument("--num_workers", type=int, default=0,
                        help="DataLoader worker processes (0 is safest on macOS/MPS)")
    parser.add_argument("--device", type=str, default="auto",
                        choices=["auto", "mps", "cuda", "cpu"])
    parser.add_argument("--resume", type=Path, default=None,
                        help="Path to checkpoint (.pt) to resume training from")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    device = get_device(args.device)

    resume_ckpt = load_checkpoint(args.resume, device) if args.resume is not None else None
    if resume_ckpt is not None:
        image_size: Tuple[int, int] = tuple(resume_ckpt.get("image_size", args.image_size))  # type: ignore[assignment]
        args.nz = int(resume_ckpt.get("nz", args.nz))
        args.ngf = int(resume_ckpt.get("ngf", args.ngf))
        args.ndf = int(resume_ckpt.get("ndf", args.ndf))
        args.upsample_mode = str(resume_ckpt.get("upsample_mode", args.upsample_mode))
        args.refine = bool(resume_ckpt.get("refine", args.refine))
        args.patchgan = bool(resume_ckpt.get("patchgan", args.patchgan))
    else:
        image_size = (args.image_size[0], args.image_size[1])

    print(f"🚀 Device: {device} | Target size: {image_size[0]}×{image_size[1]} | "
          f"Upsample: {args.upsample_mode} | Refine: {args.refine} | PatchGAN: {args.patchgan} | Loss: {args.loss}")

    args.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    args.sample_dir.mkdir(parents=True, exist_ok=True)

    transform_ops = [
        transforms.Resize(image_size, interpolation=transforms.InterpolationMode.NEAREST),
    ]
    if args.hflip_prob > 0:
        transform_ops.append(transforms.RandomHorizontalFlip(p=args.hflip_prob))
    transform_ops.extend([
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
    ])
    transform = transforms.Compose(transform_ops)

    dataset = FlatImageDataset(args.data_dir, transform=transform)
    effective_batch_size = min(args.batch_size, len(dataset))
    drop_last = len(dataset) >= args.batch_size
    dataloader = DataLoader(
        dataset,
        batch_size=effective_batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        drop_last=drop_last,
    )
    print(f"📊 Loaded {len(dataset)} images | Batch size: {effective_batch_size} | "
          f"Batches/epoch: {len(dataloader)}")

    netG = Generator(
        nz=args.nz, ngf=args.ngf, image_size=image_size,
        upsample_mode=args.upsample_mode, refine=args.refine,
    ).to(device)
    netD = Discriminator(ndf=args.ndf, image_size=image_size, patchgan=args.patchgan).to(device)
    ema = EMA(netG, decay=args.ema_decay)

    betas = (0.0, 0.9) if args.loss == "hinge" else (0.5, 0.999)
    optimizerD = optim.Adam(netD.parameters(), lr=args.lr_d, betas=betas)
    optimizerG = optim.Adam(netG.parameters(), lr=args.lr_g, betas=betas)
    bce_criterion = nn.BCEWithLogitsLoss()

    start_epoch = 0
    d_history: List[float] = []
    g_history: List[float] = []
    reward_points: List[Tuple[int, float]] = []

    if resume_ckpt is not None:
        ckpt = resume_ckpt
        netG.load_state_dict(ckpt["generator"])
        netD.load_state_dict(ckpt["discriminator"])
        if "generator_ema" in ckpt:
            ema.shadow = {k: v.to(device).clone() for k, v in ckpt["generator_ema"].items()}
        if "optimizer_g" in ckpt:
            optimizerG.load_state_dict(ckpt["optimizer_g"])
        if "optimizer_d" in ckpt:
            optimizerD.load_state_dict(ckpt["optimizer_d"])
        start_epoch = int(ckpt.get("epoch", 0))
        d_history = list(ckpt.get("d_losses", []))
        g_history = list(ckpt.get("g_losses", []))
        reward_points = [tuple(x) for x in ckpt.get("reward_points", [])]
        print(f"🔄 Resumed from {args.resume} at epoch {start_epoch}")

    fixed_noise = torch.randn(8 if image_size[1] >= 128 else 16, args.nz, 1, 1, device=device)
    g_params = count_parameters(netG)
    d_params = count_parameters(netD)
    print(f"🧠 Model params | Generator: {g_params:,} | Discriminator: {d_params:,} | Total: {g_params + d_params:,}")

    metrics_csv = args.sample_dir / "metrics.csv"
    if resume_ckpt is None and metrics_csv.exists():
        metrics_csv.unlink()
    run_start_ts = time.time()

    print("🎬 Starting training...\n")
    for epoch in range(start_epoch, args.epochs):
        ep_t0 = time.time()
        netG.train()
        netD.train()
        epoch_d_loss = 0.0
        epoch_g_loss = 0.0

        for real in tqdm(dataloader, desc=f"Epoch {epoch + 1}/{args.epochs}", leave=False):
            real = real.to(device)
            b_size = real.size(0)

            # ----- 1. Update Discriminator -----
            optimizerD.zero_grad(set_to_none=True)
            noise = torch.randn(b_size, args.nz, 1, 1, device=device)
            fake = netG(noise)

            real_in = real if args.no_diffaugment else diff_augment(real, brightness=args.brightness_jitter)
            fake_in_d = fake.detach() if args.no_diffaugment else diff_augment(fake.detach(), brightness=args.brightness_jitter)

            pred_real = netD(real_in)
            pred_fake = netD(fake_in_d)

            if args.loss == "hinge":
                loss_d = F.relu(1.0 - pred_real).mean() + F.relu(1.0 + pred_fake).mean()
            else:
                label_real = torch.full_like(pred_real, 0.9)
                label_fake = torch.zeros_like(pred_fake)
                loss_d = bce_criterion(pred_real, label_real) + bce_criterion(pred_fake, label_fake)

            if not math.isfinite(loss_d.item()):
                raise RuntimeError(f"Non-finite Discriminator loss at epoch {epoch + 1}: {loss_d.item()}")

            loss_d.backward()
            optimizerD.step()

            # ----- 2. Update Generator -----
            optimizerG.zero_grad(set_to_none=True)
            fake_in_g = fake if args.no_diffaugment else diff_augment(fake, brightness=args.brightness_jitter)
            pred_g = netD(fake_in_g)

            if args.loss == "hinge":
                loss_g = -pred_g.mean()
            else:
                label_g = torch.ones_like(pred_g)
                loss_g = bce_criterion(pred_g, label_g)

            if not math.isfinite(loss_g.item()):
                raise RuntimeError(f"Non-finite Generator loss at epoch {epoch + 1}: {loss_g.item()}")

            loss_g.backward()
            optimizerG.step()

            ema.update(netG)

            epoch_d_loss += loss_d.item()
            epoch_g_loss += loss_g.item()

        ep_sec = time.time() - ep_t0
        imgs_per_sec = (len(dataloader) * effective_batch_size) / max(ep_sec, 1e-6)
        avg_d = epoch_d_loss / len(dataloader)
        avg_g = epoch_g_loss / len(dataloader)
        d_history.append(avg_d)
        g_history.append(avg_g)

        ema_r_mean: Optional[float] = None
        ema_r_max: Optional[float] = None

        if (epoch + 1) % args.sample_every == 0 or epoch == start_epoch or (epoch + 1) == args.epochs:
            sample_path = args.sample_dir / f"sample_epoch_{epoch + 1:03d}.png"
            ema_r_mean, ema_r_max = save_preview_grid(netG, ema, fixed_noise, sample_path, upscale=2)
            reward_points.append((epoch + 1, round(ema_r_mean, 4)))
            save_loss_curve(d_history, g_history, reward_points, args.sample_dir / "loss_curve.png")

        reward_str = f" | EMA Reward: {ema_r_mean:.3f} (max {ema_r_max:.3f})" if ema_r_mean is not None else ""
        print(
            f"Epoch {epoch + 1:3d}/{args.epochs} | D: {avg_d:.4f} | G: {avg_g:.4f} | "
            f"{ep_sec:.1f}s ({imgs_per_sec:.1f} img/s){reward_str}"
        )

        append_metrics_csv(
            metrics_csv,
            {
                "epoch": epoch + 1,
                "d_loss": round(avg_d, 5),
                "g_loss": round(avg_g, 5),
                "epoch_sec": round(ep_sec, 2),
                "imgs_per_sec": round(imgs_per_sec, 2),
                "ema_reward_mean": round(ema_r_mean, 4) if ema_r_mean is not None else "",
                "ema_reward_max": round(ema_r_max, 4) if ema_r_max is not None else "",
            },
        )

        if (epoch + 1) % args.save_every == 0 or (epoch + 1) == args.epochs:
            ckpt_path = args.checkpoint_dir / f"gan_epoch_{epoch + 1:03d}.pt"
            torch.save(
                {
                    "epoch": epoch + 1,
                    "image_size": list(image_size),
                    "nz": args.nz,
                    "ngf": args.ngf,
                    "ndf": args.ndf,
                    "upsample_mode": args.upsample_mode,
                    "refine": args.refine,
                    "patchgan": args.patchgan,
                    "loss": args.loss,
                    "generator": netG.state_dict(),
                    "generator_ema": ema.shadow,
                    "discriminator": netD.state_dict(),
                    "optimizer_g": optimizerG.state_dict(),
                    "optimizer_d": optimizerD.state_dict(),
                    "d_losses": d_history,
                    "g_losses": g_history,
                    "reward_points": reward_points,
                },
                ckpt_path,
            )

    total_sec = time.time() - run_start_ts
    summary = {
        "device": str(device),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "image_size": list(image_size),
        "upsample_mode": args.upsample_mode,
        "refine": args.refine,
        "patchgan": args.patchgan,
        "loss": args.loss,
        "lr_g": args.lr_g,
        "lr_d": args.lr_d,
        "brightness_jitter": args.brightness_jitter,
        "diffaugment": not args.no_diffaugment,
        "data_dir": str(args.data_dir),
        "dataset_images": len(dataset),
        "batch_size": effective_batch_size,
        "generator_params": g_params,
        "discriminator_params": d_params,
        "total_params": g_params + d_params,
        "start_epoch": start_epoch,
        "end_epoch": args.epochs,
        "run_duration_sec": round(total_sec, 1),
        "final_d_loss": round(d_history[-1], 4) if d_history else None,
        "final_g_loss": round(g_history[-1], 4) if g_history else None,
        "reward_points": reward_points,
    }
    summary_path = args.sample_dir / "run_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n✅ Training finished!")
    print(f"   Checkpoints → {args.checkpoint_dir}")
    print(f"   Samples     → {args.sample_dir}")
    print(f"   Metrics     → {metrics_csv} & {summary_path}")


if __name__ == "__main__":
    main()
