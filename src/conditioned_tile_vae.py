# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Marsmensch <marsmensch+928334@users.noreply.github.com>
"""
Difficulty- & Seam-Conditioned Tile-Space VAE for "Endless Super Giovanni" (M4-Pro).

Generates continuous 14x32 playable level chunks conditioned on 3 ONNX inputs:
  - z          : float32[B, nz]            (latent style/structure vector)
  - prev_edge  : float32[B, 10, 16, 2]     (one-hot rightmost 2 columns of chunk N)
  - difficulty : float32[B, 1]             (continuous difficulty scalar in [0.0, 1.0])

Usage:
    ./venv/bin/python src/conditioned_tile_vae.py --tilemap_dir data/giovanni_pro/tilemaps --base_ch 48 --epochs 100
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path
from typing import List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from tile_vocab import CHAR_TO_IDX, GAMEPLAY_H, GAN_H, GAN_W, NUM_TILES, SOLID_IDS, load_tilemap_level
from train_gan import count_parameters
from utils import REPO_ROOT, get_device, set_seed


EDGE_W = 2


def compute_chunk_difficulty(grid_14x32: np.ndarray) -> float:
    """
    Deterministic objective difficulty score in [0.0, 1.0] for a (14, 32) tile chunk:
      - 45% pit columns in bottom row
      - 30% pipe count
      - 25% elevated solid obstacles (stairs, towers, high platforms)
    """
    h, _ = grid_14x32.shape
    pits = int((~np.isin(grid_14x32[h - 1], list(SOLID_IDS))).sum())
    pipes = int((grid_14x32 == CHAR_TO_IDX["<"]).sum())
    elevated = float(np.isin(grid_14x32[: h - 2], list(SOLID_IDS)).mean())

    pit_score = min(1.0, pits / 8.0)
    pipe_score = min(1.0, pipes / 3.0)
    elev_score = min(1.0, elevated / 0.14)
    return float(np.clip(0.45 * pit_score + 0.30 * pipe_score + 0.25 * elev_score, 0.0, 1.0))


class SeamPairTileDataset(Dataset):
    """Pre-encoded (prev_edge: C×16×2, target: C×16×32, difficulty: [1]) dataset for fast zero-copy epochs."""

    def __init__(self, tilemap_dir: Path, chunk_w: int = GAN_W, edge_w: int = EDGE_W, stride: int = 1):
        self.files = sorted(Path(tilemap_dir).glob("*.txt"))
        if not self.files:
            raise RuntimeError(f"No .txt tilemaps found in {tilemap_dir}")
        pe_list: List[np.ndarray] = []
        tg_list: List[np.ndarray] = []
        diff_list: List[float] = []
        for f in self.files:
            lvl = load_tilemap_level(f, target_h=GAN_H)
            w = lvl.shape[1]
            for x in range(edge_w, w - chunk_w + 1, stride):
                prev_edge = lvl[:, x - edge_w : x]
                target = lvl[:, x : x + chunk_w]
                diff = compute_chunk_difficulty(target[GAN_H - GAMEPLAY_H :, :])
                pe_list.append(prev_edge)
                tg_list.append(target)
                diff_list.append(diff)

        if not pe_list:
            raise RuntimeError(
                f"No tilemaps in {tilemap_dir} had width >= {edge_w + chunk_w}; cannot build seam pairs."
            )

        # Vectorized one-hot pre-encoding once upfront (avoids 1M+ per-item np.eye allocations)
        eye = np.eye(NUM_TILES, dtype=np.float32)
        pe_arr = np.stack(pe_list, axis=0)  # (N, 16, 2)
        tg_arr = np.stack(tg_list, axis=0)  # (N, 16, 32)
        self.prev_edges = torch.from_numpy(eye[pe_arr]).permute(0, 3, 1, 2).contiguous()
        self.targets = torch.from_numpy(eye[tg_arr]).permute(0, 3, 1, 2).contiguous()
        self.diffs = torch.tensor(diff_list, dtype=torch.float32).unsqueeze(1)
        self.diff_values = diff_list

    def __len__(self) -> int:
        return self.diffs.size(0)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.prev_edges[idx], self.targets[idx], self.diffs[idx]


class ConditionedTileDecoder(nn.Module):
    """
    Standalone ONNX-ready Decoder for browser Web Worker inference.
    Inputs:
      - z          : float32[B, nz]
      - prev_edge  : float32[B, num_tiles, 16, 2]
      - difficulty : float32[B, 1]
    Output:
      - logits     : float32[B, num_tiles, 16, 32]
    """

    def __init__(
        self,
        nz: int = 32,
        base_ch: int = 48,
        num_tiles: int = NUM_TILES,
        edge_w: int = EDGE_W,
        fc_bottleneck: int = 0,
    ):
        super().__init__()
        self.nz = nz
        self.base_ch = base_ch
        self.num_tiles = num_tiles
        self.edge_w = edge_w
        self.fc_bottleneck = fc_bottleneck

        edge_dim = num_tiles * GAN_H * edge_w
        flat_dim = base_ch * 4 * 2 * 4
        # Embed scalar difficulty into 16 features so it has strong leverage alongside z & prev_edge
        self.diff_embed = nn.Sequential(
            nn.Linear(1, 16),
            nn.ReLU(inplace=True),
        )
        in_dim = nz + edge_dim + 16
        if fc_bottleneck > 0:
            # Low-rank bottleneck crushes the dense FC parameter count by 3–5× for sub-512 KB cartridge-scale ONNX
            self.fc = nn.Sequential(
                nn.Linear(in_dim, fc_bottleneck),
                nn.ReLU(inplace=True),
                nn.Linear(fc_bottleneck, flat_dim),
                nn.ReLU(inplace=True),
            )
        else:
            self.fc = nn.Sequential(
                nn.Linear(in_dim, flat_dim),
                nn.ReLU(inplace=True),
            )
        self.deconv = nn.Sequential(
            nn.ConvTranspose2d(base_ch * 4, base_ch * 2, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(base_ch * 2),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(base_ch * 2, base_ch, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(base_ch),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(base_ch, num_tiles, kernel_size=4, stride=2, padding=1),
        )

    def forward(self, z: torch.Tensor, prev_edge: torch.Tensor, difficulty: torch.Tensor) -> torch.Tensor:
        edge_flat = prev_edge.flatten(1)
        d_emb = self.diff_embed(difficulty)
        h = self.fc(torch.cat([z, edge_flat, d_emb], dim=1))
        h = h.reshape(-1, self.base_ch * 4, 2, 4)
        return self.deconv(h)


class ConditionedTileVAE(nn.Module):
    """Full Conditional VAE (Encoder + ONNX-ready ConditionedTileDecoder)."""

    def __init__(
        self,
        nz: int = 32,
        base_ch: int = 48,
        num_tiles: int = NUM_TILES,
        edge_w: int = EDGE_W,
        fc_bottleneck: int = 0,
    ):
        super().__init__()
        self.nz = nz
        self.base_ch = base_ch
        self.num_tiles = num_tiles
        self.edge_w = edge_w
        self.fc_bottleneck = fc_bottleneck

        self.encoder = nn.Sequential(
            nn.Conv2d(num_tiles, base_ch, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(base_ch),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(base_ch, base_ch * 2, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(base_ch * 2),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(base_ch * 2, base_ch * 4, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(base_ch * 4),
            nn.LeakyReLU(0.2, inplace=True),
        )
        edge_dim = num_tiles * GAN_H * edge_w
        enc_flat = base_ch * 4 * 2 * 4 + edge_dim + 1
        self.fc_mu = nn.Linear(enc_flat, nz)
        self.fc_logvar = nn.Linear(enc_flat, nz)
        self.decoder = ConditionedTileDecoder(
            nz=nz, base_ch=base_ch, num_tiles=num_tiles, edge_w=edge_w, fc_bottleneck=fc_bottleneck
        )

    def encode(
        self, target: torch.Tensor, prev_edge: torch.Tensor, difficulty: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.encoder(target).reshape(target.size(0), -1)
        e = prev_edge.reshape(prev_edge.size(0), -1)
        cat = torch.cat([h, e, difficulty], dim=1)
        return self.fc_mu(cat), self.fc_logvar(cat).clamp(-20.0, 20.0)

    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        if not self.training:
            return mu
        return mu + torch.randn_like(logvar) * torch.exp(0.5 * logvar)

    def forward(
        self, target: torch.Tensor, prev_edge: torch.Tensor, difficulty: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mu, logvar = self.encode(target, prev_edge, difficulty)
        z = self.reparameterize(mu, logvar)
        logits = self.decoder(z, prev_edge, difficulty)
        return logits, mu, logvar


def _fold_decoder_bn_for_onnx(decoder_cpu: ConditionedTileDecoder) -> ConditionedTileDecoder:
    """Algebraically fold BatchNorm2d into ConvTranspose2d so ONNX exports have zero BN nodes & exact dynamic batching."""
    import copy

    folded = copy.deepcopy(decoder_cpu).to("cpu").eval()
    deconv_layers = list(folded.deconv.children())
    new_layers: List[nn.Module] = []
    i = 0
    while i < len(deconv_layers):
        layer = deconv_layers[i]
        if (
            isinstance(layer, nn.ConvTranspose2d)
            and i + 1 < len(deconv_layers)
            and isinstance(deconv_layers[i + 1], nn.BatchNorm2d)
        ):
            bn = deconv_layers[i + 1]
            conv = nn.ConvTranspose2d(
                layer.in_channels,
                layer.out_channels,
                kernel_size=layer.kernel_size,
                stride=layer.stride,
                padding=layer.padding,
                output_padding=layer.output_padding,
                groups=layer.groups,
                dilation=layer.dilation,
                bias=True,
            )
            with torch.no_grad():
                gamma = (bn.weight if bn.affine else torch.ones_like(bn.running_mean)).to(torch.float64)
                beta = (bn.bias if bn.affine else torch.zeros_like(bn.running_mean)).to(torch.float64)
                cb = (layer.bias if layer.bias is not None else torch.zeros_like(bn.running_mean)).to(torch.float64)
                inv_std = gamma / torch.sqrt(bn.running_var.to(torch.float64) + float(bn.eps))
                conv.weight.copy_((layer.weight.to(torch.float64) * inv_std.view(1, -1, 1, 1)).to(layer.weight.dtype))
                conv.bias.copy_(((cb - bn.running_mean.to(torch.float64)) * inv_std + beta).to(layer.weight.dtype))
            new_layers.append(conv)
            i += 2
        else:
            new_layers.append(layer)
            i += 1
    folded.deconv = nn.Sequential(*new_layers)
    return folded.eval()


def export_decoder_to_onnx(decoder: ConditionedTileDecoder, onnx_path: Path) -> float:
    """Export standalone BN-folded Decoder in eval mode to a single self-contained ONNX file."""
    decoder_cpu = _fold_decoder_bn_for_onnx(decoder)
    dummy_z = torch.zeros(1, decoder.nz, dtype=torch.float32)
    dummy_edge = torch.zeros(1, decoder.num_tiles, GAN_H, decoder.edge_w, dtype=torch.float32)
    dummy_diff = torch.full((1, 1), 0.5, dtype=torch.float32)
    onnx_path.parent.mkdir(parents=True, exist_ok=True)

    export_kwargs = dict(
        input_names=["z", "prev_edge", "difficulty"],
        output_names=["logits"],
        dynamic_axes={"z": {0: "batch"}, "prev_edge": {0: "batch"}, "difficulty": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=17,
        do_constant_folding=True,
    )
    try:
        torch.onnx.export(
            decoder_cpu, (dummy_z, dummy_edge, dummy_diff), str(onnx_path), dynamo=False, **export_kwargs
        )
    except TypeError:
        torch.onnx.export(
            decoder_cpu, (dummy_z, dummy_edge, dummy_diff), str(onnx_path), **export_kwargs
        )
    return onnx_path.stat().st_size / (1024 * 1024)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Difficulty- & Seam-Conditioned Tile-VAE.")
    parser.add_argument("--tilemap_dir", type=Path, default=REPO_ROOT / "data" / "giovanni_pro" / "tilemaps")
    parser.add_argument("--output_dir", type=Path, default=None, help="Checkpoint output directory (defaults to checkpoints/cartridge_c{base_ch}_b{fc_bottleneck} when bottleneck > 0, else checkpoints/conditioned_vae_c{base_ch})")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--nz", type=int, default=32)
    parser.add_argument("--base_ch", type=int, default=48)
    parser.add_argument("--fc_bottleneck", type=int, default=0, help="Optional low-rank FC bottleneck (e.g. 64 or 96) for sub-512 KB ONNX")
    parser.add_argument("--pipe_loss_weight", type=float, default=0.15, help="Differentiable pipe-pair horizontal consistency loss weight")
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--beta", type=float, default=0.015)
    parser.add_argument("--seam_weight", type=float, default=2.5)
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "mps", "cuda", "cpu"])
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.epochs < 1:
        raise ValueError(f"--epochs must be >= 1 (got {args.epochs})")
    if args.output_dir is None:
        if args.fc_bottleneck > 0:
            args.output_dir = REPO_ROOT / "checkpoints" / f"cartridge_c{args.base_ch}_b{args.fc_bottleneck}"
        else:
            args.output_dir = REPO_ROOT / "checkpoints" / f"conditioned_vae_c{args.base_ch}"
    set_seed(args.seed)
    device = get_device(args.device)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    dataset = SeamPairTileDataset(args.tilemap_dir, chunk_w=GAN_W, edge_w=EDGE_W, stride=1)
    drop_last = args.batch_size > 1 and (len(dataset) % args.batch_size == 1)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, drop_last=drop_last)

    model = ConditionedTileVAE(
        nz=args.nz, base_ch=args.base_ch, num_tiles=NUM_TILES, edge_w=EDGE_W, fc_bottleneck=args.fc_bottleneck
    ).to(device)
    total_params = count_parameters(model)
    dec_params = count_parameters(model.decoder)

    class_weights = torch.tensor([0.35, 1.0, 1.8, 4.0, 2.5, 5.0, 5.0, 4.0, 4.0, 3.0], device=device)
    spatial_w = torch.ones((1, GAN_H, GAN_W), device=device)
    spatial_w[:, :, :2] = args.seam_weight

    opt = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=min(1e-4, args.lr))

    diffs = dataset.diff_values
    print(f"🚀 Device: {device} | base_ch={args.base_ch} | Pairs: {len(dataset)} from {len(dataset.files)} levels")
    print(f"📈 Difficulty distribution: min={min(diffs):.2f}, mean={np.mean(diffs):.2f}, max={max(diffs):.2f}")
    print(f"🧠 Params | Full CVAE: {total_params:,} | Standalone ONNX Decoder: {dec_params:,}")

    t0 = time.time()
    final_acc = 0.0
    final_seam_acc = 0.0
    for epoch in range(args.epochs):
        model.train()
        r_sum, k_sum, acc_sum, seam_acc_sum, nb = 0.0, 0.0, 0.0, 0.0, 0
        kl_w = args.beta * min(1.0, (epoch + 1) / 15.0)

        for prev_edge, target, diff in tqdm(loader, desc=f"Epoch {epoch + 1}/{args.epochs}", leave=False):
            prev_edge = prev_edge.to(device)
            target = target.to(device)
            diff = diff.to(device)
            tgt_ids = target.argmax(dim=1)

            opt.zero_grad(set_to_none=True)
            logits, mu, logvar = model(target, prev_edge, diff)

            ce_map = F.cross_entropy(logits, tgt_ids, weight=class_weights, reduction="none")
            recon_loss = (ce_map * spatial_w).mean()
            kl_loss = -0.5 * torch.mean(1.0 + logvar - mu.pow(2) - logvar.exp())
            loss = recon_loss + kl_w * kl_loss
            if args.pipe_loss_weight > 0:
                probs = F.softmax(logits, dim=1)
                # Horizontal pipe-pair consistency + boundary penalty against dangling edge pipe halves
                pipe_top_diff = (probs[:, 5, :, :-1] - probs[:, 6, :, 1:]).abs().mean()
                pipe_bot_diff = (probs[:, 7, :, :-1] - probs[:, 8, :, 1:]).abs().mean()
                pipe_edge = (probs[:, 6, :, 0] + probs[:, 8, :, 0] + probs[:, 5, :, -1] + probs[:, 7, :, -1]).mean()
                loss = loss + args.pipe_loss_weight * (pipe_top_diff + pipe_bot_diff + 0.5 * pipe_edge)
            loss.backward()
            opt.step()

            preds = logits.argmax(dim=1)
            bs = target.size(0)
            r_sum += recon_loss.item() * bs
            k_sum += kl_loss.item() * bs
            acc_sum += float((preds[:, -GAMEPLAY_H:, :] == tgt_ids[:, -GAMEPLAY_H:, :]).float().mean().item()) * bs
            seam_acc_sum += float((preds[:, -GAMEPLAY_H:, :2] == tgt_ids[:, -GAMEPLAY_H:, :2]).float().mean().item()) * bs
            nb += bs

        scheduler.step()
        final_acc = 100.0 * acc_sum / max(1, nb)
        final_seam_acc = 100.0 * seam_acc_sum / max(1, nb)
        if (epoch + 1) % 20 == 0 or epoch == 0 or (epoch + 1) == args.epochs:
            print(
                f"Epoch {epoch + 1:3d}/{args.epochs} | Recon: {r_sum / max(1, nb):.4f} | KL: {k_sum / max(1, nb):.3f} | "
                f"Acc(14r): {final_acc:.2f}% | Seam(0..1) Acc: {final_seam_acc:.2f}%"
            )

    train_sec = time.time() - t0
    ckpt_path = args.output_dir / "conditioned_vae.pt"
    torch.save(
        {
            "model_type": "conditioned_tile_vae_v2_diff",
            "nz": args.nz,
            "base_ch": args.base_ch,
            "fc_bottleneck": args.fc_bottleneck,
            "num_tiles": NUM_TILES,
            "edge_w": EDGE_W,
            "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        },
        ckpt_path,
    )

    onnx_path = args.output_dir / "giovanni_chunk_decoder_fp32.onnx"
    onnx_mb = export_decoder_to_onnx(model.decoder, onnx_path)

    summary = {
        "device": str(device),
        "platform": platform.platform(),
        "torch_version": torch.__version__,
        "base_ch": args.base_ch,
        "fc_bottleneck": args.fc_bottleneck,
        "dataset_pairs": len(dataset),
        "full_params": total_params,
        "decoder_params": dec_params,
        "epochs": args.epochs,
        "train_sec": round(train_sec, 1),
        "final_acc_pct": round(final_acc, 2),
        "final_seam_acc_pct": round(final_seam_acc, 2),
        "onnx_fp32_path": str(onnx_path),
        "onnx_fp32_size_mb": round(onnx_mb, 3),
    }
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n✅ base_ch={args.base_ch} finished in {train_sec:.1f}s | ONNX FP32 → {onnx_path} ({onnx_mb:.2f} MB)")


if __name__ == "__main__":
    main()
