# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Marsmensch <marsmensch+928334@users.noreply.github.com>
"""
Shared utilities for device selection, deterministic seeding, repo-relative paths,
and safe checkpoint serialization.
"""
from __future__ import annotations

import random
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
import torch


REPO_ROOT = Path(__file__).resolve().parent.parent


def get_device(prefer: str = "auto") -> torch.device:
    """Select the best available compute device (MPS on Apple Silicon > CUDA > CPU)."""
    if prefer != "auto":
        return torch.device(prefer)
    if torch.backends.mps.is_built() and torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def set_seed(seed: int) -> None:
    """Set RNG seeds for reproducible experiments."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def sample_truncated_normal(
    shape: Tuple[int, ...],
    truncation: float,
    device: torch.device,
) -> torch.Tensor:
    """
    Proper rejection-resampling truncation trick.
    Unlike z.clamp(-t, t), this avoids piling probability mass at the boundaries.
    """
    z = torch.randn(shape, device=device)
    if truncation <= 0:
        return z
    # Resample elements outside [-truncation, truncation]
    for _ in range(10):
        mask = z.abs() > truncation
        if not mask.any():
            break
        z = torch.where(mask, torch.randn(shape, device=device), z)
    return z.clamp(-truncation, truncation)


def load_checkpoint(path: Path | str, device: torch.device) -> Dict[str, Any]:
    """Load a PyTorch 2.x checkpoint safely using weights_only=True."""
    return torch.load(path, map_location=device, weights_only=True)


# Authentic NES 2C02 PPU RGB palette (54 distinct hardware colors)
NES_PALETTE_RGB = [
    (84, 84, 84), (0, 30, 116), (8, 16, 144), (48, 0, 136), (68, 0, 100), (92, 0, 48),
    (84, 4, 0), (60, 24, 0), (32, 42, 0), (8, 58, 0), (0, 64, 0), (0, 60, 0),
    (0, 50, 60), (0, 0, 0),
    (152, 150, 152), (8, 76, 196), (48, 50, 236), (92, 30, 228), (136, 20, 176), (160, 20, 100),
    (152, 34, 32), (120, 60, 0), (84, 90, 0), (40, 114, 0), (8, 124, 0), (0, 118, 40),
    (0, 102, 120),
    (236, 238, 236), (76, 154, 236), (120, 124, 236), (176, 98, 236), (228, 84, 236), (236, 88, 180),
    (236, 106, 100), (212, 136, 32), (160, 170, 0), (116, 196, 0), (76, 208, 32), (56, 204, 108),
    (56, 180, 204), (60, 60, 60),
    (168, 204, 236), (188, 188, 236), (212, 178, 236), (236, 174, 236), (236, 174, 212),
    (236, 180, 176), (228, 196, 144), (204, 210, 120), (180, 222, 120), (168, 226, 144),
    (152, 226, 180), (160, 214, 228), (160, 162, 160), (92, 148, 252), (255, 255, 255),
]


def snap_to_nes_palette(img_01: torch.Tensor) -> torch.Tensor:
    """
    Quantize a (3, H, W) or (B, 3, H, W) tensor in [0, 1] to the nearest NES 2C02 PPU colors.
    """
    squeeze = img_01.ndim == 3
    if squeeze:
        img_01 = img_01.unsqueeze(0)
    b, c, h, w = img_01.shape
    palette = torch.tensor(NES_PALETTE_RGB, dtype=img_01.dtype, device=img_01.device) / 255.0
    flat = img_01.permute(0, 2, 3, 1).reshape(-1, 3)  # (N, 3)
    dists = torch.cdist(flat, palette)  # (N, P)
    idx = dists.argmin(dim=1)
    snapped = palette[idx].reshape(b, h, w, 3).permute(0, 3, 1, 2)
    return snapped.squeeze(0) if squeeze else snapped
