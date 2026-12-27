# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Marsmensch <marsmensch+928334@users.noreply.github.com>
"""
Smoke & invariant tests for Super Giovanni ML pipelines & cross-language contracts (QG1–QG4).

Run with:
    ./venv/bin/python tests/test_smoke.py
"""
from __future__ import annotations

import json
import re
import struct
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from conditioned_tile_vae import ConditionedTileVAE
from models import Discriminator, Generator
from qat_int4_decoder import FoldedQATDecoder
from reward import score_image
from tile_models import TileVAE
from tile_renderer import BIOME_THEMES, GiovanniTileRenderer
from tile_vocab import (
    CHAR_TO_IDX,
    GAMEPLAY_H,
    GAN_H,
    GAN_W,
    NUM_TILES,
    SOLID_IDS,
    TILE_CHARS,
    enforce_seam_safety,
    evaluate_tile_grid,
    is_stitched_playable,
    load_tilemap_level,
    repair_pipes,
)
from train_gan import EMA, diff_augment
from utils import sample_truncated_normal, snap_to_nes_palette


def _check(cond: bool, msg: str) -> None:
    """Assertion helper that stays active even under `python -O`."""
    if not cond:
        raise AssertionError(msg)


def test_model_shapes() -> None:
    for size in [(64, 64), (64, 128), (64, 256)]:
        for mode in ("nearest", "transpose"):
            netG = Generator(nz=64, ngf=32, image_size=size, upsample_mode=mode)
            netD = Discriminator(ndf=32, image_size=size)

            z = torch.randn(4, 64, 1, 1)
            fake = netG(z)
            _check(fake.shape == (4, 3, size[0], size[1]), f"Generator shape mismatch for {size} ({mode}): {fake.shape}")
            _check(float(fake.detach().min().item()) >= -1.0 and float(fake.detach().max().item()) <= 1.0, "Generator output outside [-1, 1]")

            logits = netD(fake)
            _check(logits.shape == (4,), f"Discriminator shape mismatch for {size} ({mode}): {logits.shape}")
            _check(bool(torch.isfinite(logits).all()), "Non-finite Discriminator logits")

    netG_v3 = Generator(nz=64, ngf=32, image_size=(64, 256), upsample_mode="nearest", refine=True)
    netD_v3 = Discriminator(ndf=32, image_size=(64, 256), patchgan=True)
    fake_v3 = netG_v3(torch.randn(4, 64, 1, 1))
    _check(fake_v3.shape == (4, 3, 64, 256), "v3 Generator shape mismatch")
    logits_v3 = netD_v3(fake_v3)
    _check(logits_v3.shape == (4, 1 + 4 * 16), f"Expected (4, 65), got {logits_v3.shape}")
    print("✅ test_model_shapes passed (64×64, 64×128, 64×256 × nearest/transpose + v3 refine/patchgan)")


def test_spectral_norm_and_ema_dtypes() -> None:
    netG = Generator(nz=64, ngf=32, image_size=(64, 256), upsample_mode="nearest")
    opt = torch.optim.Adam(netG.parameters(), lr=1e-2)
    ema = EMA(netG, decay=0.95)
    # Run multiple optimizer steps so spectral_norm u/v rotate and verify EMA never collapses unit norms!
    for _ in range(12):
        opt.zero_grad()
        loss = netG(torch.randn(2, 64, 1, 1)).pow(2).mean()
        loss.backward()
        opt.step()
        ema.update(netG)

    for k, v in ema.shadow.items():
        if "num_batches_tracked" in k:
            _check(v.dtype == torch.int64, f"EMA corrupted integer buffer {k}: {v.dtype}")
        if k.endswith(".weight_u") or k.endswith(".weight_v"):
            norm = float(v.norm().item())
            _check(abs(norm - 1.0) < 1e-4, f"EMA collapsed spectral_norm unit vector {k}: ||v||={norm:.6f}")

    ema.copy_to(netG)
    netG.eval()
    for m in netG.modules():
        if hasattr(m, "weight_u") and hasattr(m, "weight_v"):
            _check(abs(float(m.weight_u.norm().item()) - 1.0) < 1e-4, "weight_u not unit norm after ema.copy_to()")
            _check(abs(float(m.weight_v.norm().item()) - 1.0) < 1e-4, "weight_v not unit norm after ema.copy_to()")

    first_conv = netG.main[0]
    _check(hasattr(first_conv, "weight_orig"), "Expected spectral_norm weight_orig")
    print("✅ test_spectral_norm_and_ema_dtypes passed (int64 buffers + unit spectral_norm u/v preserved!)")


def test_truncation_and_diffaugment() -> None:
    z = sample_truncated_normal((8, 128, 1, 1), truncation=0.8, device=torch.device("cpu"))
    _check(float(z.abs().max().item()) <= 0.8 + 1e-6, "Truncation bound violated")

    x = torch.randn(4, 3, 64, 256).clamp(-1.0, 1.0)
    aug = diff_augment(x)
    _check(aug.shape == x.shape, "DiffAugment changed shape")
    _check(float(aug.min()) >= -1.0 and float(aug.max()) <= 1.0, "DiffAugment outside [-1, 1]")
    print("✅ test_truncation_and_diffaugment passed")


def test_reward_discriminates_real_vs_noise() -> None:
    rng = np.random.default_rng(42)
    noise = rng.integers(0, 256, size=(64, 256, 3), dtype=np.uint8)
    blank = np.zeros((64, 256, 3), dtype=np.uint8)

    r_noise = score_image(noise).total
    r_blank = score_image(blank).total
    _check(r_noise < 0.45, f"Random noise scored too high: {r_noise}")
    _check(r_blank < 0.45, f"Blank image scored too high: {r_blank}")

    # Deterministic positive synthetic Super Giovanni fixture (never skips on clean checkouts!)
    grid = np.zeros((GAMEPLAY_H, GAN_W), dtype=np.int64)
    grid[-2:, :] = CHAR_TO_IDX["X"]
    grid[-4, 8] = CHAR_TO_IDX["<"]
    grid[-4, 9] = CHAR_TO_IDX[">"]
    grid[-3, 8] = CHAR_TO_IDX["["]
    grid[-3, 9] = CHAR_TO_IDX["]"]
    grid[-5, 16:21] = [CHAR_TO_IDX["S"], CHAR_TO_IDX["?"], CHAR_TO_IDX["S"], CHAR_TO_IDX["?"], CHAR_TO_IDX["S"]]
    grid[-6, 24:27] = CHAR_TO_IDX["o"]
    synth_native = GiovanniTileRenderer(theme="overworld").render(grid, add_decor=True)
    synth_64x256 = synth_native.resize((256, 64), resample=Image.Resampling.NEAREST)
    r_synth = score_image(synth_64x256).total
    _check(r_synth > 0.70 and r_synth > max(r_noise, r_blank) + 0.25,
           f"Positive synthetic Giovanni strip scored too low: {r_synth:.3f} vs noise={r_noise:.3f}, blank={r_blank:.3f}")
    print(f"✅ test_reward_discriminates_real_vs_noise passed (synth={r_synth:.3f} vs noise={r_noise:.3f}, blank={r_blank:.3f})")


def test_tile_vae_renderer_and_playability() -> None:
    vae = TileVAE(nz=32, base_ch=32, num_tiles=NUM_TILES)
    x = torch.zeros(2, NUM_TILES, GAN_H, GAN_W)
    x[:, 0] = 1.0
    logits, mu, logvar = vae(x)
    _check(logits.shape == (2, NUM_TILES, GAN_H, GAN_W), "TileVAE logits shape mismatch")
    _check(mu.shape == (2, 32) and logvar.shape == (2, 32), "TileVAE latent shape mismatch")

    grid = np.zeros((GAMEPLAY_H, GAN_W), dtype=np.int64)
    grid[-2:, :] = CHAR_TO_IDX["X"]
    grid[-4, 10] = CHAR_TO_IDX["<"]  # broken unpaired pipe top over solid floor
    repaired = repair_pipes(grid)
    metrics = evaluate_tile_grid(repaired)
    _check(metrics.playable is True, "Valid repaired level failed playability")
    _check(metrics.pipe_integrity == 1.0, f"Repaired pipe integrity != 1.0: {metrics.pipe_integrity}")

    for theme in BIOME_THEMES:
        im = GiovanniTileRenderer(theme=theme).render(repaired, add_decor=True)
        _check(im.size == (GAN_W * 16, GAMEPLAY_H * 16), f"Renderer size mismatch for {theme}")

    rgb = torch.rand(2, 3, 16, 16)
    snapped = snap_to_nes_palette(rgb)
    _check(snapped.shape == rgb.shape and float(snapped.min()) >= 0.0 and float(snapped.max()) <= 1.0, "NES palette snap invalid")
    print("✅ test_tile_vae_renderer_and_playability passed (TileVAE, 4 biomes, playability, NES snap)")


def test_validator_rejects_wall_and_low_tunnel() -> None:
    # 1) Floor-to-ceiling wall at col 15 MUST be rejected
    wall = np.zeros((GAMEPLAY_H, GAN_W), dtype=np.int64)
    wall[-2:, :] = CHAR_TO_IDX["X"]
    wall[:, 15] = CHAR_TO_IDX["S"]
    _check(evaluate_tile_grid(wall).playable is False, "Validator accepted impassable floor-to-ceiling wall!")

    # 2) 1-tile-tall underpass (rows 0..10 solid at col 15, only row 11 open for 20px hero) MUST be rejected
    underpass = np.zeros((GAMEPLAY_H, GAN_W), dtype=np.int64)
    underpass[-2:, :] = CHAR_TO_IDX["X"]
    underpass[:11, 15] = CHAR_TO_IDX["S"]
    _check(evaluate_tile_grid(underpass).playable is False, "Validator accepted 1-tile underpass for 20px hero!")

    # 3) Floating sky pipe (both 1-row '<>' AND 2-row '<>'+'[]' over empty pit) MUST be stripped by repair_pipes()!
    floating = np.zeros((GAMEPLAY_H, GAN_W), dtype=np.int64)
    floating[3, 10] = CHAR_TO_IDX["<"]
    floating[3, 11] = CHAR_TO_IDX[">"]
    floating[4, 10] = CHAR_TO_IDX["["]
    floating[4, 11] = CHAR_TO_IDX["]"]
    rep_float = repair_pipes(floating)
    _check(int((rep_float == CHAR_TO_IDX["<"]).sum()) == 0, "repair_pipes kept 2-row floating sky pipe over void!")

    # 4) Floor-row (h-2) embedded pipe top MUST be rejected, and overheight pipe capped <= 4 tiles
    floor_pipe = np.zeros((GAMEPLAY_H, GAN_W), dtype=np.int64)
    floor_pipe[-2:, :] = CHAR_TO_IDX["X"]
    floor_pipe[GAMEPLAY_H - 2, 10] = CHAR_TO_IDX["<"]
    floor_pipe[GAMEPLAY_H - 2, 11] = CHAR_TO_IDX[">"]
    rep_fp = repair_pipes(floor_pipe)
    _check(int((rep_fp == CHAR_TO_IDX["<"]).sum()) == 0, "repair_pipes left pipe top embedded inside floor row h-2!")

    overheight = np.zeros((GAMEPLAY_H, GAN_W), dtype=np.int64)
    overheight[-2:, :] = CHAR_TO_IDX["X"]
    overheight[3, 12] = CHAR_TO_IDX["<"]
    overheight[3, 13] = CHAR_TO_IDX[">"]
    rep_oh = repair_pipes(overheight)
    top_rows = np.where(rep_oh[:, 12] == CHAR_TO_IDX["<"])[0]
    _check(len(top_rows) == 1 and int(top_rows[0]) >= GAMEPLAY_H - 6, f"Overheight pipe not capped: {top_rows}")
    print("✅ test_validator_rejects_wall_and_low_tunnel passed (wall, 1-tile underpass, 2-row floating, floor-pipe & overheight)")


def test_public_dataset_and_nes_weights_integrity() -> None:
    pub_dir = REPO_ROOT / "data" / "giovanni_public" / "tilemaps"
    txts = sorted(pub_dir.glob("*.txt"))
    _check(len(txts) >= 60, f"Expected >= 60 tracked public levels in {pub_dir}, got {len(txts)}")
    for p in txts:
        g = load_tilemap_level(p, target_h=GAMEPLAY_H)
        ev = evaluate_tile_grid(g)
        _check(ev.playable, f"Tracked public level {p.name} failed playability!")
        _check(ev.pipe_integrity == 1.0, f"Tracked public level {p.name} has broken pipes ({ev.pipe_integrity})!")

    for w_name in ("nes6502_nrom32_v2.npz", "nes6502_unrom64_v2.npz"):
        wp = REPO_ROOT / "nes" / "weights" / w_name
        _check(wp.exists() and wp.stat().st_size > 10_000, f"Missing tracked NES QAT weight archive: {wp}")
    print(f"✅ test_public_dataset_and_nes_weights_integrity passed ({len(txts)}/60 100% playable + 2 tracked NES weight archives)")


def test_python_typescript_tile_vocab_parity() -> None:
    ts_src = (REPO_ROOT / "web" / "src" / "ai" / "types.ts").read_text(encoding="utf-8")
    enum_match = re.search(r"export\s+(?:const\s+)?enum\s+Tile\s*\{([^}]+)\}", ts_src, re.S)
    _check(enum_match is not None, "Could not locate `export [const] enum Tile` in web/src/ai/types.ts")
    pairs = re.findall(r"(\w+)\s*=\s*(\d+)", enum_match.group(1))
    expected_names = ["Sky", "Ground", "Brick", "Question", "Used", "PipeTL", "PipeTR", "PipeBL", "PipeBR", "Coin"]
    _check([n for n, _ in pairs] == expected_names, f"Tile enum names drifted: {pairs}")
    _check([int(v) for _, v in pairs] == list(range(NUM_TILES)), f"Tile enum IDs drifted: {pairs}")
    _check(TILE_CHARS == ["-", "X", "S", "?", "Q", "<", ">", "[", "]", "o"], "Python TILE_CHARS drifted")
    _check(SOLID_IDS == set(range(1, 9)), "Python SOLID_IDS drifted from 1..8")
    _check(f"export const NUM_TILES = {NUM_TILES};" in ts_src, "TS NUM_TILES mismatch")
    _check(f"export const GAMEPLAY_H = {GAMEPLAY_H};" in ts_src, "TS GAMEPLAY_H mismatch")
    _check(f"export const CHUNK_W = {GAN_W};" in ts_src, "TS CHUNK_W mismatch")
    print("✅ test_python_typescript_tile_vocab_parity passed (10/10 exact ID & dimension parity)")


def test_conditioned_tile_vae_bottleneck() -> None:
    cvae = ConditionedTileVAE(nz=32, base_ch=24, num_tiles=10, fc_bottleneck=64).eval()
    dec_params = sum(p.numel() for p in cvae.decoder.parameters())
    _check(dec_params == 169_794, f"Expected exact 169,794 decoder params for c24_b64, got {dec_params}")
    with torch.no_grad():
        logits, mu, logvar = cvae(
            torch.zeros(2, 10, 16, 32),
            torch.zeros(2, 10, 16, 2),
            torch.full((2, 1), 0.5),
        )
    _check(logits.shape == (2, 10, 16, 32), f"Unexpected CVAE logits shape: {logits.shape}")
    _check(mu.shape == (2, 32) and logvar.shape == (2, 32), "Unexpected CVAE latent shape")
    print(f"✅ test_conditioned_tile_vae_bottleneck passed (c24_b64 -> [B, 10, 16, 32], exact {dec_params:,} decoder params)")


def test_qat_bn_fold_gio4_and_lockfile_hygiene() -> None:
    # 1) Verify FoldedQATDecoder exact FP32 BN-fold parity (before fake-quant activation)
    cvae = ConditionedTileVAE(nz=32, base_ch=24, num_tiles=10, fc_bottleneck=64).eval()
    for m in cvae.decoder.modules():
        if isinstance(m, torch.nn.BatchNorm2d):
            torch.nn.init.uniform_(m.weight, 0.5, 1.5)
            torch.nn.init.uniform_(m.bias, -0.3, 0.3)
            torch.nn.init.uniform_(m.running_mean, -0.5, 0.5)
            torch.nn.init.uniform_(m.running_var, 0.2, 2.0)
    folded = FoldedQATDecoder(cvae.decoder).eval()
    z = torch.randn(2, 32)
    edge = torch.zeros(2, 10, 16, 2)
    edge[:, 0, :14, :] = 1.0
    edge[:, 1, 14:, :] = 1.0
    diff = torch.tensor([[0.2], [0.8]])
    with torch.no_grad():
        ref = cvae.decoder(z, edge, diff)
        q_out = folded(z, edge, diff, quantize=False)
    max_fold_err = float((ref - q_out).abs().max().item())
    _check(max_fold_err < 1e-4, f"FoldedQATDecoder BN-fold drifted from FP32 decoder: {max_fold_err:.2e}")

    # 2) Verify shipped Micro-WASM binary + GIO4 weights header & size
    wasm_p = REPO_ROOT / "web" / "public" / "models" / "giovanni_decoder.wasm"
    gio4_p = REPO_ROOT / "web" / "public" / "models" / "giovanni_weights_q4.bin"
    _check(wasm_p.exists() and wasm_p.read_bytes()[:4] == b"\x00asm", f"Invalid shipped WASM: {wasm_p}")
    gio4 = gio4_p.read_bytes()
    _check(len(gio4) == 93_728 and gio4[:4] == b"GIO4", f"Invalid GIO4 weights: {len(gio4)} B")
    ver, bch, fcb = struct.unpack_from("<III", gio4, 4)
    _check((ver, bch, fcb) == (2, 24, 64), f"Unexpected GIO4 header: {(ver, bch, fcb)}")

    # 3) Verify web/package.json & web/package-lock.json stay in sync with zero onnxruntime bloat
    pkg = json.loads((REPO_ROOT / "web" / "package.json").read_text(encoding="utf-8"))
    lock = json.loads((REPO_ROOT / "web" / "package-lock.json").read_text(encoding="utf-8"))
    _check("onnxruntime-web" not in json.dumps(pkg), "Unexpected onnxruntime-web in web/package.json")
    _check("onnxruntime-web" not in json.dumps(lock), "Stale onnxruntime-web in web/package-lock.json")
    _check(lock.get("packages", {}).get("", {}).get("devDependencies", {}) == pkg.get("devDependencies", {}),
           "web/package-lock.json devDependencies drifted from web/package.json")
    print(f"✅ test_qat_bn_fold_gio4_and_lockfile_hygiene passed (BN-fold err={max_fold_err:.2e}, GIO4 v2, lockfile clean)")


def test_seam_safety_and_stitched_boundary_invariants() -> None:
    flat = np.zeros((GAMEPLAY_H, GAN_W), dtype=np.int64)
    flat[-2:, :] = CHAR_TO_IDX["X"]

    # 1) Col-31 impassable wall MUST be rejected by is_stitched_playable (virtual exit pad catches seam traps!)
    bad_exit = flat.copy()
    bad_exit[:, 31] = CHAR_TO_IDX["S"]
    _check(is_stitched_playable(flat, bad_exit) is False, "is_stitched_playable missed impassable col-31 wall!")

    # 2) Cross-seam pipe landing pad (PipeTR at prev col 30 -> col 0 of next chunk gets solid floor)
    prev_pipe = flat.copy()
    prev_pipe[9, 29] = CHAR_TO_IDX["<"]
    prev_pipe[9, 30] = CHAR_TO_IDX[">"]
    prev_pipe[10:12, 29] = CHAR_TO_IDX["["]
    prev_pipe[10:12, 30] = CHAR_TO_IDX["]"]
    next_pit = flat.copy()
    next_pit[12:, 0:2] = CHAR_TO_IDX["-"]
    rep_next = enforce_seam_safety(prev_pipe, next_pit)
    _check(int(rep_next[12, 0]) in SOLID_IDS, "enforce_seam_safety missed cross-seam pipe landing pad at col 0!")

    # 3) Row-8 headroom clear above >=2-tile pit without deleting pipes
    pit_roof = flat.copy()
    pit_roof[12:, 12:15] = CHAR_TO_IDX["-"]
    pit_roof[8, 12:15] = CHAR_TO_IDX["S"]
    rep_roof = enforce_seam_safety(flat, pit_roof)
    _check(int((rep_roof[8, 12:15] == CHAR_TO_IDX["-"]).all()), "enforce_seam_safety missed row-8 pit headroom clear!")

    # 4) 3-tile pit at start of prevTail still seeds cleanly in is_stitched_playable
    prev_pit_tail = flat.copy()
    prev_pit_tail[12:, 24:27] = CHAR_TO_IDX["-"]
    _check(is_stitched_playable(prev_pit_tail, flat) is True, "is_stitched_playable failed when prevTail cols 0..2 are a pit!")

    # 5) Coins (ID 9) are non-solid (wall of coins is completely playable)
    coin_wall = flat.copy()
    coin_wall[:, 15] = CHAR_TO_IDX["o"]
    _check(is_stitched_playable(flat, coin_wall) is True, "Coins were erroneously treated as solid!")

    # 6) Unreachable cavity beneath an elevated slab in prevChunk cannot mask an upper wall in nextChunk
    prev_cavity = flat.copy()
    prev_cavity[9:12, 21] = CHAR_TO_IDX["S"]
    prev_cavity[9, 22:32] = CHAR_TO_IDX["S"]
    next_upper_wall = flat.copy()
    next_upper_wall[9, 0:6] = CHAR_TO_IDX["S"]
    next_upper_wall[0:9, 1] = CHAR_TO_IDX["S"]
    _check(
        is_stitched_playable(prev_cavity, next_upper_wall) is False,
        "is_stitched_playable missed unreachable cavity + upper wall softlock!",
    )
    print("✅ test_seam_safety_and_stitched_boundary_invariants passed (col-31 wall, cross-seam pipe, row-8 pit, pit-tail seed, coins, cavity+wall)")


if __name__ == "__main__":
    test_model_shapes()
    test_spectral_norm_and_ema_dtypes()
    test_truncation_and_diffaugment()
    test_reward_discriminates_real_vs_noise()
    test_tile_vae_renderer_and_playability()
    test_validator_rejects_wall_and_low_tunnel()
    test_public_dataset_and_nes_weights_integrity()
    test_python_typescript_tile_vocab_parity()
    test_conditioned_tile_vae_bottleneck()
    test_qat_bn_fold_gio4_and_lockfile_hygiene()
    test_seam_safety_and_stitched_boundary_invariants()
    print("\n🎉 All QG1–QG4 smoke & invariant tests passed!")
