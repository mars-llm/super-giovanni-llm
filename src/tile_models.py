# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Marsmensch <marsmensch+928334@users.noreply.github.com>
"""
Convolutional Variational Autoencoder (TileVAE) for discrete 16x32xC Super Giovanni tilemaps.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class TileVAE(nn.Module):
    """
    Convolutional Variational Autoencoder for discrete 16x32xC Super Giovanni tilemaps.
    Eliminates GAN mode collapse while providing a continuous N(0, I) latent space
    for sampling diverse, playable 8-bit level chunks.
    """

    def __init__(self, nz: int = 32, base_ch: int = 64, num_tiles: int = 10):
        super().__init__()
        self.nz = nz
        self.base_ch = base_ch
        self.num_tiles = num_tiles

        # Encoder: (C, 16, 32) -> (base_ch*4, 2, 4)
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
        flat_dim = base_ch * 4 * 2 * 4
        self.fc_mu = nn.Linear(flat_dim, nz)
        self.fc_logvar = nn.Linear(flat_dim, nz)

        # Decoder: nz -> (base_ch*4, 2, 4) -> (num_tiles, 16, 32)
        self.fc_dec = nn.Linear(nz, flat_dim)
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(base_ch * 4, base_ch * 2, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(base_ch * 2),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(base_ch * 2, base_ch, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(base_ch),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(base_ch, num_tiles, kernel_size=4, stride=2, padding=1),
        )

    def encode(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.encoder(x).flatten(1)
        return self.fc_mu(h), self.fc_logvar(h)

    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        std = torch.exp(0.5 * logvar)
        return mu + torch.randn_like(std) * std

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        if z.ndim == 4:
            z = z.view(z.size(0), -1)
        h = self.fc_dec(z).view(z.size(0), self.base_ch * 4, 2, 4)
        return self.decoder(h)  # raw logits (B, num_tiles, 16, 32)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        logits = self.decode(z)
        return logits, mu, logvar
