# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Marsmensch <marsmensch+928334@users.noreply.github.com>
"""
Clean, configurable Wide-DCGAN models for generating 8-bit Super Giovanni level strips.

Features:
- Exact spatial geometry for 64×256 (default), 64×128, and 64×64.
- Weight initialization happens BEFORE spectral_norm wrapping.
- Pixel-art-friendly upsampling: Upsample(nearest) + Conv2d(3×3), with optional
  second refinement conv per stage (refine=True) for razor-sharp pixel-art edges.
- Spectral-Normalized Discriminator supporting both classic global (1×1) output and
  combined Global + PatchGAN (4×16 = 64 local critics) output for punishing local blur.
"""
from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn
from torch.nn.utils import spectral_norm


def _init_conv(layer: nn.Module, use_sn: bool = True) -> nn.Module:
    """DCGAN normal weight init applied BEFORE optional spectral normalization."""
    nn.init.normal_(layer.weight.data, 0.0, 0.02)
    if getattr(layer, "bias", None) is not None:
        nn.init.constant_(layer.bias.data, 0.0)
    return spectral_norm(layer) if use_sn else layer


def _init_bn(num_features: int) -> nn.BatchNorm2d:
    bn = nn.BatchNorm2d(num_features)
    nn.init.normal_(bn.weight.data, 1.0, 0.02)
    nn.init.constant_(bn.bias.data, 0.0)
    return bn


def _validate_image_size(image_size: Tuple[int, int]) -> Tuple[int, int]:
    h, w = image_size
    if h != 64:
        raise ValueError(f"Generator/Discriminator require height == 64, got {image_size}")
    if w < 64 or w % 16 != 0:
        raise ValueError(
            f"Width must be >= 64 and divisible by 16 (e.g. 64, 128, 256), got {image_size}"
        )
    return h // 16, w // 16


class Generator(nn.Module):
    """
    Wide DCGAN Generator producing (B, nc, 64, W) images in [-1, 1].
    Default W=256 starts from a (4, 16) feature map and upsamples 4 times (×16).
    Set refine=True for an extra 3×3 conv per upsampling stage (sharper pixel art).
    """

    def __init__(
        self,
        nz: int = 128,
        ngf: int = 64,
        nc: int = 3,
        image_size: Tuple[int, int] = (64, 256),
        upsample_mode: str = "nearest",
        refine: bool = False,
    ):
        super().__init__()
        init_h, init_w = _validate_image_size(image_size)
        if upsample_mode not in ("nearest", "transpose"):
            raise ValueError(f"upsample_mode must be 'nearest' or 'transpose', got {upsample_mode}")

        self.nz = nz
        self.ngf = ngf
        self.nc = nc
        self.image_size = tuple(image_size)
        self.upsample_mode = upsample_mode
        self.refine = refine

        def up_block(in_ch: int, out_ch: int, final: bool = False) -> nn.Sequential:
            layers: list[nn.Module] = []
            if upsample_mode == "nearest":
                layers.append(nn.Upsample(scale_factor=2, mode="nearest"))
                layers.append(
                    _init_conv(
                        nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=final),
                        use_sn=True,
                    )
                )
            else:
                layers.append(
                    _init_conv(
                        nn.ConvTranspose2d(
                            in_ch, out_ch, kernel_size=4, stride=2, padding=1, bias=final
                        ),
                        use_sn=True,
                    )
                )

            if final:
                layers.append(nn.Tanh())
            else:
                layers.append(_init_bn(out_ch))
                layers.append(nn.ReLU(inplace=True))
                if refine:
                    layers.append(
                        _init_conv(
                            nn.Conv2d(out_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=False),
                            use_sn=True,
                        )
                    )
                    layers.append(_init_bn(out_ch))
                    layers.append(nn.ReLU(inplace=True))
            return nn.Sequential(*layers)

        self.main = nn.Sequential(
            # (nz, 1, 1) -> (ngf*8, 4, init_w)
            _init_conv(
                nn.ConvTranspose2d(
                    nz, ngf * 8, kernel_size=(init_h, init_w), stride=1, padding=0, bias=False
                ),
                use_sn=True,
            ),
            _init_bn(ngf * 8),
            nn.ReLU(inplace=True),
            # 4×init_w -> 8×(2*init_w)
            up_block(ngf * 8, ngf * 4),
            # -> 16×(4*init_w)
            up_block(ngf * 4, ngf * 2),
            # -> 32×(8*init_w)
            up_block(ngf * 2, ngf),
            # -> 64×(16*init_w) = (64, W)
            up_block(ngf, nc, final=True),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        if z.ndim == 2:
            z = z.unsqueeze(-1).unsqueeze(-1)
        return self.main(z)


class Discriminator(nn.Module):
    """
    Spectral-Normalized Wide DCGAN Discriminator.
    - patchgan=False: returns (B,) global logits.
    - patchgan=True:  returns (B, 1 + 4*(W/16)) combining global layout + local PatchGAN
                      critics so blurry local edges are directly penalized.
    """

    def __init__(
        self,
        ndf: int = 64,
        nc: int = 3,
        image_size: Tuple[int, int] = (64, 256),
        patchgan: bool = False,
    ):
        super().__init__()
        init_h, init_w = _validate_image_size(image_size)
        self.ndf = ndf
        self.nc = nc
        self.image_size = tuple(image_size)
        self.patchgan = patchgan

        self.features = nn.Sequential(
            # (nc, 64, W) -> (ndf, 32, W/2)
            _init_conv(nn.Conv2d(nc, ndf, kernel_size=4, stride=2, padding=1, bias=True)),
            nn.LeakyReLU(0.2, inplace=True),
            # -> (ndf*2, 16, W/4)
            _init_conv(nn.Conv2d(ndf, ndf * 2, kernel_size=4, stride=2, padding=1, bias=True)),
            nn.LeakyReLU(0.2, inplace=True),
            # -> (ndf*4, 8, W/8)
            _init_conv(nn.Conv2d(ndf * 2, ndf * 4, kernel_size=4, stride=2, padding=1, bias=True)),
            nn.LeakyReLU(0.2, inplace=True),
            # -> (ndf*8, 4, W/16)
            _init_conv(nn.Conv2d(ndf * 4, ndf * 8, kernel_size=4, stride=2, padding=1, bias=True)),
            nn.LeakyReLU(0.2, inplace=True),
        )

        self.global_head = _init_conv(
            nn.Conv2d(ndf * 8, 1, kernel_size=(init_h, init_w), stride=1, padding=0, bias=True)
        )
        self.patch_head = (
            _init_conv(nn.Conv2d(ndf * 8, 1, kernel_size=3, stride=1, padding=1, bias=True))
            if patchgan
            else None
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.features(x)
        global_logit = self.global_head(feat).view(x.size(0), 1)
        if self.patch_head is not None:
            patch_logits = self.patch_head(feat).flatten(1)
            return torch.cat([global_logit, patch_logits], dim=1)
        return global_logit.view(-1)
