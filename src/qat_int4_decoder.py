# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Marsmensch <marsmensch+928334@users.noreply.github.com>
"""
Quantization-Aware Fine-Tuning (QAT) for Endless Super Giovanni's Sub-100 KB INT4 Micro-WASM Decoder.

Loads the trained c24_b64 FP32 ConditionedTileVAE, algebraically folds BatchNorm2d into ConvTranspose2d
so there is ZERO train/export mismatch, and fine-tunes with Straight-Through Estimator (STE):
  - Symmetric per-output-channel INT4 ([-7..7], 2 weights/byte) on fc0, fc2, d0, d1
  - Symmetric per-output-channel INT8 ([-127..127]) on the tiny 3.75 KB final d2 tile head
  - Dynamic per-tensor UINT8 ([0..255]) activation quantization on all ReLU activations
    matching the exact `uint8 x int4 -> int32` WebAssembly SIMD128 kernel (wasm_i32x4_dot_i16x8).

Produces a ~91.5 KB packed weights binary + ~3.5 KB C99 WASM SIMD kernel (< 96 KB total AI!).
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from conditioned_tile_vae import ConditionedTileVAE, EDGE_W, SeamPairTileDataset
from tile_vocab import GAMEPLAY_H, GAN_H, GAN_W, NUM_TILES
from utils import REPO_ROOT, get_device, set_seed


def fake_quant_sym_per_ch(w: torch.Tensor, qmax: int, ch_dim: int = 0) -> torch.Tensor:
    """Straight-through estimator (STE) symmetric per-output-channel quantization."""
    if qmax < 1:
        raise ValueError(f"qmax must be >= 1 (got {qmax}); bit-width must be >= 2")
    reduce_dims = tuple(i for i in range(w.ndim) if i != ch_dim)
    max_abs = w.detach().abs().amax(dim=reduce_dims, keepdim=True)
    scale = torch.where(max_abs > 1e-8, max_abs / float(qmax), torch.ones_like(max_abs))
    q = torch.clamp(torch.round(w / scale), -qmax, qmax) * scale
    return w + (q - w).detach()


def fake_quant_u8_act(x: torch.Tensor) -> torch.Tensor:
    """STE per-sample dynamic UINT8 quantization for non-negative ReLU activations."""
    dims = tuple(range(1, x.ndim))
    mx = x.detach().amax(dim=dims, keepdim=True)
    scale = torch.where(mx > 1e-8, mx / 255.0, torch.ones_like(mx))
    q = torch.clamp(torch.round(x / scale), 0.0, 255.0) * scale
    return x + (q - x).detach()


class FoldedQATDecoder(nn.Module):
    """Exact BN-folded decoder matching src/wasm/giovanni_decoder.c down to activation quantization."""

    def __init__(self, base_dec: nn.Module):
        super().__init__()
        if getattr(base_dec, "fc_bottleneck", 0) <= 0 or len(base_dec.fc) < 3:
            raise ValueError("FoldedQATDecoder requires a bottleneck ConditionedTileDecoder (fc_bottleneck > 0)")
        self.nz = base_dec.nz
        self.base_ch = base_dec.base_ch
        self.num_tiles = base_dec.num_tiles
        self.edge_w = base_dec.edge_w
        self.fc_bottleneck = base_dec.fc_bottleneck

        self.diff_lin = nn.Linear(1, 16)
        self.diff_lin.load_state_dict(base_dec.diff_embed[0].state_dict())

        self.fc0 = nn.Linear(base_dec.fc[0].in_features, base_dec.fc[0].out_features)
        self.fc0.load_state_dict(base_dec.fc[0].state_dict())

        self.fc2 = nn.Linear(base_dec.fc[2].in_features, base_dec.fc[2].out_features)
        self.fc2.load_state_dict(base_dec.fc[2].state_dict())

        self.d0 = self._fold_deconv_bn(base_dec.deconv[0], base_dec.deconv[1])
        self.d1 = self._fold_deconv_bn(base_dec.deconv[3], base_dec.deconv[4])
        self.d2 = nn.ConvTranspose2d(base_dec.base_ch, base_dec.num_tiles, kernel_size=4, stride=2, padding=1)
        self.d2.load_state_dict(base_dec.deconv[6].state_dict())

    @staticmethod
    def _fold_deconv_bn(conv: nn.ConvTranspose2d, bn: nn.BatchNorm2d) -> nn.ConvTranspose2d:
        if conv.groups != 1:
            raise ValueError(f"Unsupported grouped ConvTranspose2d (groups={conv.groups}); expected groups=1")
        if bn.running_mean is None or bn.running_var is None:
            raise ValueError("BatchNorm2d must have running stats enabled to fold into ConvTranspose2d")
        folded = nn.ConvTranspose2d(
            conv.in_channels,
            conv.out_channels,
            kernel_size=conv.kernel_size,
            stride=conv.stride,
            padding=conv.padding,
            output_padding=conv.output_padding,
            groups=conv.groups,
            dilation=conv.dilation,
            bias=True,
        )
        with torch.no_grad():
            gamma = (bn.weight if bn.affine else torch.ones_like(bn.running_mean)).to(torch.float64)
            beta = (bn.bias if bn.affine else torch.zeros_like(bn.running_mean)).to(torch.float64)
            conv_bias = (conv.bias if conv.bias is not None else torch.zeros_like(bn.running_mean)).to(torch.float64)
            inv_std = gamma / torch.sqrt(bn.running_var.to(torch.float64) + float(bn.eps))
            # ConvTranspose2d weight shape: (C_in, C_out, kH, kW)
            folded.weight.copy_((conv.weight.to(torch.float64) * inv_std.view(1, -1, 1, 1)).to(conv.weight.dtype))
            folded.bias.copy_(((conv_bias - bn.running_mean.to(torch.float64)) * inv_std + beta).to(conv.weight.dtype))
        return folded

    def forward(
        self,
        z: torch.Tensor,
        prev_edge: torch.Tensor,
        difficulty: torch.Tensor,
        quantize: bool = True,
        fc0_bits: int = 4,
        fc2_bits: int = 4,
        d0_bits: int = 4,
        d1_bits: int = 4,
        d2_bits: int = 8,
    ) -> torch.Tensor:
        edge_flat = prev_edge.reshape(prev_edge.size(0), -1)
        d_emb = F.relu(self.diff_lin(difficulty))
        inp = torch.cat([z, edge_flat, d_emb], dim=1)

        if quantize:
            w_fc0 = fake_quant_sym_per_ch(self.fc0.weight, (1 << (fc0_bits - 1)) - 1, ch_dim=0)
            w_fc2 = fake_quant_sym_per_ch(self.fc2.weight, (1 << (fc2_bits - 1)) - 1, ch_dim=0)
            # ConvTranspose2d output channel is dim=1!
            w_d0 = fake_quant_sym_per_ch(self.d0.weight, (1 << (d0_bits - 1)) - 1, ch_dim=1)
            w_d1 = fake_quant_sym_per_ch(self.d1.weight, (1 << (d1_bits - 1)) - 1, ch_dim=1)
            w_d2 = fake_quant_sym_per_ch(self.d2.weight, (1 << (d2_bits - 1)) - 1, ch_dim=1)
        else:
            w_fc0, w_fc2, w_d0, w_d1, w_d2 = (
                self.fc0.weight,
                self.fc2.weight,
                self.d0.weight,
                self.d1.weight,
                self.d2.weight,
            )

        h0 = F.relu(F.linear(inp, w_fc0, self.fc0.bias))
        if quantize:
            h0 = fake_quant_u8_act(h0)

        h1 = F.relu(F.linear(h0, w_fc2, self.fc2.bias)).reshape(z.size(0), self.base_ch * 4, 2, 4)
        if quantize:
            h1 = fake_quant_u8_act(h1)

        h2 = F.relu(F.conv_transpose2d(h1, w_d0, self.d0.bias, stride=2, padding=1))
        if quantize:
            h2 = fake_quant_u8_act(h2)

        h3 = F.relu(F.conv_transpose2d(h2, w_d1, self.d1.bias, stride=2, padding=1))
        if quantize:
            h3 = fake_quant_u8_act(h3)

        return F.conv_transpose2d(h3, w_d2, self.d2.bias, stride=2, padding=1)


def main() -> None:
    parser = argparse.ArgumentParser(description="QAT INT4+UINT8 fine-tuning for c24_b64 Giovanni decoder.")
    parser.add_argument("--base_ckpt", type=Path, default=REPO_ROOT / "checkpoints" / "cartridge_c24_b64" / "conditioned_vae.pt")
    parser.add_argument("--tilemap_dir", type=Path, default=REPO_ROOT / "data" / "giovanni_pro" / "tilemaps")
    parser.add_argument("--output_dir", type=Path, default=REPO_ROOT / "checkpoints" / "cartridge_c24_b64_qat4")
    parser.add_argument("--epochs", type=int, default=45)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=6e-4)
    parser.add_argument("--beta", type=float, default=0.015)
    parser.add_argument("--seam_weight", type=float, default=3.0)
    parser.add_argument("--pipe_loss_weight", type=float, default=0.25)
    parser.add_argument("--fc0_bits", type=int, default=4)
    parser.add_argument("--fc2_bits", type=int, default=4)
    parser.add_argument("--d0_bits", type=int, default=4)
    parser.add_argument("--d1_bits", type=int, default=4)
    parser.add_argument("--d2_bits", type=int, default=8)
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "mps", "cuda", "cpu"])
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.epochs < 1:
        raise ValueError(f"--epochs must be >= 1 (got {args.epochs})")
    for b_name, b_val in [("fc0", args.fc0_bits), ("fc2", args.fc2_bits), ("d0", args.d0_bits), ("d1", args.d1_bits), ("d2", args.d2_bits)]:
        if b_val < 2 or b_val > 8:
            raise ValueError(f"--{b_name}_bits must be in [2, 8] (got {b_val})")

    set_seed(args.seed)
    device = get_device(args.device)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    ckpt = torch.load(args.base_ckpt, map_location="cpu", weights_only=True)
    nz = int(ckpt.get("nz", 32))
    base_ch = int(ckpt.get("base_ch", 24))
    fc_bot = int(ckpt.get("fc_bottleneck", 64))
    edge_w = int(ckpt.get("edge_w", EDGE_W))
    vae = ConditionedTileVAE(nz=nz, base_ch=base_ch, num_tiles=NUM_TILES, edge_w=edge_w, fc_bottleneck=fc_bot)
    vae.load_state_dict(ckpt["state_dict"])
    vae.eval()

    qat_decoder = FoldedQATDecoder(vae.decoder).to(device)
    encoder = vae.encoder.to(device)
    fc_mu = vae.fc_mu.to(device)
    fc_logvar = vae.fc_logvar.to(device)

    dataset = SeamPairTileDataset(args.tilemap_dir, chunk_w=GAN_W, edge_w=edge_w, stride=1)
    drop_last = args.batch_size > 1 and (len(dataset) % args.batch_size == 1)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, drop_last=drop_last)

    class_weights = torch.tensor([0.35, 1.0, 1.8, 4.0, 2.5, 5.0, 5.0, 4.0, 4.0, 3.0], device=device)
    spatial_w = torch.ones((1, GAN_H, GAN_W), device=device)
    spatial_w[:, :, :2] = args.seam_weight

    # Fine-tune decoder at main LR and encoder gently at 0.25x LR so latent distribution stays smooth & calibrated
    opt = optim.AdamW(
        [
            {"params": qat_decoder.parameters(), "lr": args.lr},
            {"params": list(encoder.parameters()) + list(fc_mu.parameters()) + list(fc_logvar.parameters()), "lr": args.lr * 0.25},
        ],
        weight_decay=1e-4,
    )
    sched = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=min(5e-5, args.lr))

    print(
        f"🚀 QAT Fine-Tuning on {device} | bits=({args.fc0_bits},{args.fc2_bits},{args.d0_bits},{args.d1_bits},{args.d2_bits}) + UINT8 acts | "
        f"{len(dataset)} pairs | {args.epochs} epochs"
    )
    t0 = time.time()
    best_acc = -1.0
    best_state = {k: v.detach().cpu().clone() for k, v in qat_decoder.state_dict().items()}

    for epoch in range(args.epochs):
        qat_decoder.train()
        encoder.train()
        fc_mu.train()
        fc_logvar.train()
        r_sum, acc_sum, seam_sum, n_samples = 0.0, 0.0, 0.0, 0

        for prev_edge, target, diff in loader:
            bs = target.size(0)
            prev_edge = prev_edge.to(device)
            target = target.to(device)
            diff = diff.to(device)
            tgt_ids = target.argmax(dim=1)

            opt.zero_grad(set_to_none=True)
            h_enc = encoder(target).reshape(bs, -1)
            cat = torch.cat([h_enc, prev_edge.reshape(bs, -1), diff], dim=1)
            mu = fc_mu(cat)
            logvar = fc_logvar(cat).clamp(-20.0, 20.0)
            z = mu + torch.randn_like(logvar) * torch.exp(0.5 * logvar)

            logits = qat_decoder(
                z,
                prev_edge,
                diff,
                quantize=True,
                fc0_bits=args.fc0_bits,
                fc2_bits=args.fc2_bits,
                d0_bits=args.d0_bits,
                d1_bits=args.d1_bits,
                d2_bits=args.d2_bits,
            )

            ce_map = F.cross_entropy(logits, tgt_ids, weight=class_weights, reduction="none")
            recon_loss = (ce_map * spatial_w).mean()
            kl_loss = -0.5 * torch.mean(1.0 + logvar - mu.pow(2) - logvar.exp())
            loss = recon_loss + args.beta * kl_loss
            if args.pipe_loss_weight > 0:
                probs = F.softmax(logits, dim=1)
                pipe_top = (probs[:, 5, :, :-1] - probs[:, 6, :, 1:]).abs().mean()
                pipe_bot = (probs[:, 7, :, :-1] - probs[:, 8, :, 1:]).abs().mean()
                pipe_edge = (probs[:, 6, :, 0] + probs[:, 8, :, 0] + probs[:, 5, :, -1] + probs[:, 7, :, -1]).mean()
                loss = loss + args.pipe_loss_weight * (pipe_top + pipe_bot + 0.5 * pipe_edge)

            loss.backward()
            opt.step()

            preds = logits.argmax(dim=1)
            r_sum += recon_loss.item() * bs
            acc_sum += float((preds[:, -GAMEPLAY_H:, :] == tgt_ids[:, -GAMEPLAY_H:, :]).float().mean().item()) * bs
            seam_sum += float((preds[:, -GAMEPLAY_H:, :2] == tgt_ids[:, -GAMEPLAY_H:, :2]).float().mean().item()) * bs
            n_samples += bs

        sched.step()
        acc = 100.0 * acc_sum / max(1, n_samples)
        seam_acc = 100.0 * seam_sum / max(1, n_samples)
        if acc >= best_acc:
            best_acc = acc
            best_state = {k: v.detach().cpu().clone() for k, v in qat_decoder.state_dict().items()}
        if epoch == 0 or (epoch + 1) % 10 == 0 or (epoch + 1) == args.epochs:
            print(f"Epoch {epoch+1:2d}/{args.epochs} | Recon: {r_sum/max(1,n_samples):.4f} | QAT Acc(14r): {acc:.2f}% | Seam Acc: {seam_acc:.2f}%")

    train_sec = time.time() - t0
    qat_decoder.load_state_dict(best_state)
    qat_decoder.eval().cpu()

    # Check exact FP32 shadow vs. INT4+UINT8 self-parity on up to 200 random samples (gameplay rows only)
    n_eval = min(200, len(dataset))
    rng = np.random.default_rng(2026)
    zs = torch.from_numpy(rng.standard_normal((n_eval, nz)).astype(np.float32))
    diffs = torch.from_numpy(rng.uniform(0.0, 1.0, size=(n_eval, 1)).astype(np.float32))
    edges = dataset.prev_edges[:n_eval].clone()
    with torch.no_grad():
        l_fp32 = qat_decoder(zs, edges, diffs, quantize=False)
        l_q4 = qat_decoder(
            zs, edges, diffs, quantize=True,
            fc0_bits=args.fc0_bits, fc2_bits=args.fc2_bits,
            d0_bits=args.d0_bits, d1_bits=args.d1_bits, d2_bits=args.d2_bits,
        )
        self_parity = float((l_fp32.argmax(dim=1)[:, -GAMEPLAY_H:, :] == l_q4.argmax(dim=1)[:, -GAMEPLAY_H:, :]).float().mean().item() * 100.0)

    out_pt = args.output_dir / "folded_qat4_decoder.pt"
    torch.save(
        {
            "nz": nz,
            "base_ch": base_ch,
            "fc_bottleneck": fc_bot,
            "edge_w": edge_w,
            "bits": [args.fc0_bits, args.fc2_bits, args.d0_bits, args.d1_bits, args.d2_bits],
            "state_dict": best_state,
            "best_acc_pct": round(best_acc, 2),
            "self_parity_pct": round(self_parity, 3),
            "train_sec": round(train_sec, 1),
        },
        out_pt,
    )
    print(f"\n✅ QAT INT4 finished in {train_sec:.1f}s | Best Acc: {best_acc:.2f}% | Q4 vs own FP32 parity: {self_parity:.3f}% → {out_pt}")


if __name__ == "__main__":
    main()
