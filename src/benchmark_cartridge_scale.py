# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Marsmensch <marsmensch+928334@users.noreply.github.com>
"""
Benchmark Sub-512 KB Cartridge-Scale Conditioned Tile-VAE models (c32_b96, c24_b64, c16_b48 — FP32 & INT8) on:
  - Exact ONNX file size (KB)
  - Argmax parity vs PyTorch FP32 (%)
  - Single-thread CPU latency (p50 / p95 / p99 over 500 runs)
  - 1,000-chunk endless marathon (32,000 tiles, 999 seams):
    first-try playability, retries, fallbacks, broken pipes, uniqueness, difficulty ramp.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import torch
from onnxruntime.quantization import QuantType, quantize_dynamic

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from benchmark_m4_pro import benchmark_variant
from conditioned_tile_vae import ConditionedTileVAE, EDGE_W
from tile_vocab import NUM_TILES
from utils import REPO_ROOT


def quantize_to_int8(fp32_path: Path, int8_path: Path) -> None:
    """Apply ORT dynamic QUInt8 quantization (quantizes Linear/Gemm layers; ConvTranspose2d stays FP32)."""
    quantize_dynamic(
        model_input=str(fp32_path),
        model_output=str(int8_path),
        weight_type=QuantType.QUInt8,
    )


def load_decoder(ckpt_dir: Path, base_ch: int, fc_bottleneck: int) -> tuple[torch.nn.Module, int]:
    ckpt = torch.load(ckpt_dir / "conditioned_vae.pt", map_location="cpu", weights_only=True)
    nz = int(ckpt.get("nz", 32))
    actual_base_ch = int(ckpt.get("base_ch", base_ch))
    actual_bot = int(ckpt.get("fc_bottleneck", fc_bottleneck))
    actual_edge_w = int(ckpt.get("edge_w", EDGE_W))
    model = ConditionedTileVAE(
        nz=nz, base_ch=actual_base_ch, num_tiles=NUM_TILES, edge_w=actual_edge_w, fc_bottleneck=actual_bot
    )
    model.load_state_dict(ckpt["state_dict"])
    return model.decoder.eval(), nz


def main() -> None:
    configs = [
        ("c32_b96", [REPO_ROOT / "checkpoints" / "cartridge_c32_b96", REPO_ROOT / "checkpoints" / "conditioned_vae_c32_b96"], 32, 96),
        ("c24_b64", [REPO_ROOT / "checkpoints" / "cartridge_c24_b64", REPO_ROOT / "checkpoints" / "conditioned_vae"], 24, 64),
        ("c16_b48", [REPO_ROOT / "checkpoints" / "cartridge_c16_b48", REPO_ROOT / "checkpoints" / "conditioned_vae_c16_b48"], 16, 48),
    ]

    results: List[Dict[str, Any]] = []

    for name, candidate_dirs, base_ch, bot in configs:
        ckpt_dir = next((d for d in candidate_dirs if (d / "giovanni_chunk_decoder_fp32.onnx").exists()), None)
        if ckpt_dir is None:
            print(f"⚠️ Skipping missing {candidate_dirs[0] / 'giovanni_chunk_decoder_fp32.onnx'}")
            continue
        fp32_path = ckpt_dir / "giovanni_chunk_decoder_fp32.onnx"
        int8_path = ckpt_dir / "giovanni_chunk_decoder_int8.onnx"
        quantize_to_int8(fp32_path, int8_path)
        decoder, nz = load_decoder(ckpt_dir, base_ch=base_ch, fc_bottleneck=bot)

        for tag, path in [(f"{name}_fp32", fp32_path), (f"{name}_int8", int8_path)]:
            print(f"=== Benchmarking {tag} ({path.stat().st_size / 1024:.1f} KB) ===", flush=True)
            res = benchmark_variant(tag, path, decoder, nz=nz, n_marathon_chunks=1000)
            results.append(res)

    if not results:
        raise RuntimeError("No cartridge-scale ONNX checkpoints were found to benchmark.")

    print("\n" + "=" * 114)
    print(
        f"{'Variant':<16} | {'Size':>8} | {'Parity':>7} | {'p50/p99':>11} | "
        f"{'1st-Try':>7} | {'Retries':>7} | {'Fallb':>5} | {'Pipes':>5} | {'Unique':>7} | {'Diff 0.1→0.5→0.9'}"
    )
    print("-" * 114)
    for r in results:
        dm = r.get("difficulty_control", {})
        d_str = f"{dm.get('d_0.1', 0):.2f}→{dm.get('d_0.5', 0):.2f}→{dm.get('d_0.9', 0):.2f}"
        print(
            f"{r['name']:<16} | {r['size_kb']:6.1f}KB | {r['parity_argmax_match_pct']:6.2f}% | "
            f"{r['latency_p50_ms']:.2f}/{r['latency_p99_ms']:.2f}ms | "
            f"{r['marathon_first_try_playable_pct']:6.1f}% | "
            f"{r['marathon_total_retries']:7d} | "
            f"{r['marathon_fallbacks']:5d} | "
            f"{r['marathon_broken_pipes']:5d} | "
            f"{r['marathon_unique_chunks_pct']:6.1f}% | {d_str}"
        )
    print("=" * 114)

    out_json = REPO_ROOT / "generated" / "m4_pro" / "cartridge_scale_benchmarks.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(results, indent=2))
    print(f"\n💾 Saved results -> {out_json}")


if __name__ == "__main__":
    main()
