# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Marsmensch <marsmensch+928334@users.noreply.github.com>
"""
Static (enemy-free) tile vocabulary, ASCII tilemap loader, pipe-integrity repair,
and Jump-Arc playability validator for Super Giovanni.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset


# 10-class static level geometry vocabulary (no enemies / moving hazards)
TILE_CHARS: List[str] = ["-", "X", "S", "?", "Q", "<", ">", "[", "]", "o"]
CHAR_TO_IDX: Dict[str, int] = {ch: i for i, ch in enumerate(TILE_CHARS)}
IDX_TO_CHAR: Dict[int, str] = {i: ch for i, ch in enumerate(TILE_CHARS)}
NUM_TILES: int = len(TILE_CHARS)

SOLID_IDS = {
    CHAR_TO_IDX["X"],
    CHAR_TO_IDX["S"],
    CHAR_TO_IDX["?"],
    CHAR_TO_IDX["Q"],
    CHAR_TO_IDX["<"],
    CHAR_TO_IDX[">"],
    CHAR_TO_IDX["["],
    CHAR_TO_IDX["]"],
}

# Standard gameplay height (14 tiles) padded to 16 rows for clean power-of-2 DCGAN
GAMEPLAY_H = 14
GAN_H = 16
GAN_W = 32


def normalize_char(ch: str) -> str:
    """Map an input ASCII tile symbol to the 10-class static geometry vocabulary."""
    if ch in CHAR_TO_IDX:
        return ch
    if ch == "E":
        return "-"  # Strip enemies as planned
    if ch in ("B", "b"):
        return "X"  # Keep solid step geometry without shooting cannons
    return "-"


def load_tilemap_level(path: Path, target_h: int = GAN_H, strict: bool = False) -> np.ndarray:
    """Load one ASCII .txt tilemap as an int64 array of shape (target_h, W), bottom-aligned."""
    lines = [line.rstrip("\r\n") for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not lines:
        raise ValueError(f"Empty tilemap file: {path}")
    widths = {len(line) for line in lines}
    if strict and len(widths) > 1:
        bad_rows = [i + 1 for i, ln in enumerate(lines) if len(ln) != len(lines[0])]
        raise ValueError(f"Ragged tilemap {path}: row lengths vary at lines {bad_rows}")
    w = min(widths)
    grid = np.zeros((len(lines), w), dtype=np.int64)
    for r, line in enumerate(lines):
        for c in range(w):
            ch = line[c]
            if strict and ch not in CHAR_TO_IDX:
                raise ValueError(f"Unknown tile symbol {ch!r} at {path}:{r + 1}:{c + 1}")
            grid[r, c] = CHAR_TO_IDX[normalize_char(ch)]

    h = grid.shape[0]
    if h < target_h:
        pad = np.full((target_h - h, w), CHAR_TO_IDX["-"], dtype=np.int64)
        grid = np.vstack([pad, grid])
    elif h > target_h:
        # Trim top sky rows so ground stays anchored at the bottom
        grid = grid[h - target_h :, :]
    return grid


class TilemapDataset(Dataset):
    """Sliding-window one-hot tile chunk dataset (shape: NUM_TILES x 16 x 32)."""

    def __init__(self, tilemap_dir: Path, chunk_w: int = GAN_W, stride: int = 1):
        self.files = sorted(Path(tilemap_dir).glob("*.txt"))
        if not self.files:
            raise RuntimeError(f"No .txt tilemaps found in {tilemap_dir}")

        self.chunks: List[np.ndarray] = []
        for f in self.files:
            lvl = load_tilemap_level(f, target_h=GAN_H)
            w = lvl.shape[1]
            for x in range(0, w - chunk_w + 1, stride):
                self.chunks.append(lvl[:, x : x + chunk_w])
        if not self.chunks:
            raise RuntimeError(f"No .txt tilemaps in {tilemap_dir} had width >= {chunk_w}")

    def __len__(self) -> int:
        return len(self.chunks)

    def __getitem__(self, idx: int) -> torch.Tensor:
        grid = self.chunks[idx]  # (16, 32)
        onehot = np.eye(NUM_TILES, dtype=np.float32)[grid]  # (16, 32, C)
        return torch.from_numpy(onehot).permute(2, 0, 1)  # (C, 16, 32)


def grid_to_ascii(grid: np.ndarray) -> str:
    return "\n".join("".join(IDX_TO_CHAR[int(v)] for v in row) for row in grid)


def repair_pipes(grid: np.ndarray) -> np.ndarray:
    """
    Clean structural post-processing for pipes:
    - Ensures every pipe top '<' is paired with '>' to its right (keeping cols 0 and w-1 seam-safe).
    - Requires solid ground/pipe support beneath the anchor within 5 rows (drops floating sky pipes).
    - Caps pipe height <= 4 tiles above the 2-row ground floor and extends '[ ]' stems cleanly to ground.
    - Removes isolated broken pipe fragments.
    """
    out = grid.copy()
    h, w = out.shape
    sky = CHAR_TO_IDX["-"]
    ground = CHAR_TO_IDX["X"]
    tl, tr, bl, br = CHAR_TO_IDX["<"], CHAR_TO_IDX[">"], CHAR_TO_IDX["["], CHAR_TO_IDX["]"]
    pipe_ids = {tl, tr, bl, br}

    # First collect valid pipe-top anchors with genuine NON-PIPE solid support beneath (before clearing pipes)
    non_pipe_solid = SOLID_IDS - pipe_ids
    anchors: List[Tuple[int, int]] = []
    used_cols = set()
    c_start = 1 if w >= 8 else 0
    c_end = w - 2 if w >= 8 else w - 1
    for r in range(1, max(1, h - 2)):
        for c in range(c_start, c_end):
            if c in used_cols or (c + 1) in used_cols:
                continue
            if out[r, c] == tl and (out[r, c + 1] == tr or out[r, c + 1] == sky):
                # Require paired ground support in bottom 2 rows OR non-pipe solid support beneath within 5 rows
                has_ground_base = (
                    (out[h - 1, c] == ground and out[h - 1, c + 1] == ground)
                    or (h >= 2 and out[h - 2, c] == ground and out[h - 2, c + 1] == ground)
                )
                has_near_support = any(
                    int(out[rr, c]) in non_pipe_solid and int(out[rr, c + 1]) in non_pipe_solid
                    for rr in range(r + 1, min(h, r + 6))
                )
                if has_ground_base or has_near_support:
                    anchors.append((r, c))
                    used_cols.add(c)
                    used_cols.add(c + 1)

    # Clear all raw pipe tiles, then stamp clean, height-capped, grounded pipes
    for r in range(h):
        for c in range(w):
            if out[r, c] in pipe_ids:
                out[r, c] = sky

    min_pipe_top_row = max(1, h - 2 - 4)  # Max 4 tiles tall above 2-row floor (64 px < 74 px jump peak)
    for raw_r, c in anchors:
        r = max(min_pipe_top_row, raw_r)
        if r >= h - 2:
            continue
        out[r, c] = tl
        out[r, c + 1] = tr
        for rr in range(r + 1, h):
            if out[rr, c] == ground and out[rr, c + 1] == ground:
                break
            out[rr, c] = bl
            out[rr, c + 1] = br

    return out


def enforce_seam_safety(prev_chunk: np.ndarray, next_chunk: np.ndarray) -> np.ndarray:
    """
    Production seam & playability guardrail mirrored 1:1 with web/src/ai/validator.ts:
    - Repairs pipes (paired, grounded, max 4 tiles high, never touching seam cols 0 or W-1).
    - Keeps combined pit width across the seam <= 3 and clears post-pit landing pads.
    - Caps all interior pit widths <= 3 and widens 1-tile needle islands to >= 2 columns.
    - Guarantees solid takeoff + 2-tile landing pads around every pipe (including cross-seam pipes
      at prev_chunk col W-2 / W-1), clears head-bonk blocks above pits (row 8 for >=2-tile pits),
      caps sheer non-pipe cliffs (handling 1-tile crawlspaces as continuous walls) to <= 3 tiles,
      and re-grounds any pipe stem after edits.
    """
    out = repair_pipes(next_chunk)
    h, w = out.shape
    floor_row = h - 2
    sky = CHAR_TO_IDX["-"]
    ground = CHAR_TO_IDX["X"]
    tl, tr, bl, br = CHAR_TO_IDX["<"], CHAR_TO_IDX[">"], CHAR_TO_IDX["["], CHAR_TO_IDX["]"]
    pipe_ids = {tl, tr, bl, br}

    def is_solid(v: int) -> bool:
        return v in SOLID_IDS

    def is_pipe(v: int) -> bool:
        return v in pipe_ids

    def has_floor(grid: np.ndarray, c: int) -> bool:
        return is_solid(int(grid[h - 1, c])) or is_solid(int(grid[floor_row, c]))

    # Measure trailing pit width at end of prev_chunk
    prev_pit = 0
    for c in range(prev_chunk.shape[1] - 1, -1, -1):
        if not has_floor(prev_chunk, c):
            prev_pit += 1
        else:
            break

    # Measure leading pit width at start of next_chunk
    next_pit = 0
    for c in range(w):
        if not has_floor(out, c):
            next_pit += 1
        else:
            break

    if prev_pit + next_pit > 3:
        bridge_w = min(w, max(2, prev_pit + next_pit - 2))
        out[floor_row:, :bridge_w] = ground

    # Clear post-pit landing pad on cols 0..2 when prev_chunk ended in a pit
    if prev_pit > 0:
        for c in range(min(3, w)):
            for r in range(h):
                t = int(out[r, c])
                if is_pipe(t):
                    left_c = c if t in (tl, bl) else c - 1
                    for pr in range(h):
                        if left_c >= 0 and is_pipe(int(out[pr, left_c])):
                            out[pr, left_c] = sky
                        if left_c + 1 < w and is_pipe(int(out[pr, left_c + 1])):
                            out[pr, left_c + 1] = sky
            out[floor_row:, c] = ground
            for r in range(max(0, h - 5), max(0, h - 2)):
                if is_solid(int(out[r, c])):
                    out[r, c] = sky

    # Cap every interior pit width <= 3 tiles, then widen 1-tile needle islands in a second pass
    pit_run = 0
    for c in range(w):
        if not has_floor(out, c):
            pit_run += 1
            if pit_run > 3:
                out[floor_row:, c] = ground
                pit_run = 0
        else:
            pit_run = 0

    for c in range(1, w - 1):
        if has_floor(out, c) and not has_floor(out, c - 1) and not has_floor(out, c + 1):
            out[floor_row:, c + 1] = ground

    # Cross-seam pipe landing pad if prev_chunk has PipeTR at col W-2 or W-1
    prev_w = prev_chunk.shape[1]
    prev_tr_30 = prev_w >= 2 and bool((prev_chunk[:, prev_w - 2] == tr).any())
    prev_tr_31 = prev_w >= 1 and bool((prev_chunk[:, prev_w - 1] == tr).any())
    if prev_tr_30 or prev_tr_31:
        pad_cols = min(w, 2 if prev_tr_31 else 1)
        for cc in range(pad_cols):
            if not is_solid(int(out[floor_row, cc])):
                out[floor_row:, cc] = ground

    # Solid takeoff + 2-tile landing pad around every pipe in this chunk
    for c in range(w):
        has_tl = bool((out[:, c] == tl).any())
        has_tr = bool((out[:, c] == tr).any())
        if has_tl and c - 1 >= 0 and not is_solid(int(out[floor_row, c - 1])):
            out[floor_row:, c - 1] = ground
        if has_tr:
            for cc in range(c + 1, min(w, c + 3)):
                if not is_solid(int(out[floor_row, cc])):
                    out[floor_row:, cc] = ground

    def can_clear_non_pipe(r: int, c: int) -> bool:
        t = int(out[r, c])
        if not is_solid(t) or is_pipe(t):
            return False
        if r > 0 and is_pipe(int(out[r - 1, c])):
            return False
        return True

    # Clear low head-bonk blocks directly above every pit's takeoff lip, opening, and landing lip
    c = 0
    while c < w:
        if not has_floor(out, c):
            p0 = c
            while c < w and not has_floor(out, c):
                c += 1
            p1 = c - 1
            pit_w = p1 - p0 + 1
            top_clear = max(1, floor_row - (4 if pit_w >= 2 else 3))
            for cc in range(max(0, p0 - 1), min(w, p1 + 2)):
                for r in range(top_clear, floor_row):
                    if can_clear_non_pipe(r, cc):
                        out[r, cc] = sky
        else:
            c += 1

    # Cap sheer vertical cliffs > 3 tiles (treating 1-tile crawlspaces as continuous barriers)
    def col_surface(grid: np.ndarray, col: int) -> int:
        top = floor_row
        r = floor_row - 1
        while r >= 2:
            if is_solid(int(grid[r, col])):
                top = r
                r -= 1
            elif r - 1 >= 2 and is_solid(int(grid[r - 1, col])):
                top = r - 1
                r -= 2
            else:
                break
        return top

    max_step_up = 3
    prev_edge_top = col_surface(prev_chunk, prev_chunk.shape[1] - 1)
    for c in range(w):
        top_solid = col_surface(out, c)
        prev_top = prev_edge_top if c == 0 else col_surface(out, c - 1)
        if prev_top - top_solid > max_step_up:
            allowed_top = max(floor_row - 4, prev_top - max_step_up)
            for r in range(top_solid, allowed_top):
                if can_clear_non_pipe(r, c):
                    out[r, c] = sky
            top_solid = col_surface(out, c)

        if c > 0 and prev_top > top_solid:
            head_clear_top = max(1, top_solid - (3 if prev_top - top_solid >= 2 else 2))
            for r in range(head_clear_top, prev_top):
                if can_clear_non_pipe(r, c - 1):
                    out[r, c - 1] = sky
            if prev_top - top_solid >= 2:
                for r in range(head_clear_top, top_solid):
                    if can_clear_non_pipe(r, c):
                        out[r, c] = sky

    # Final unpaired pipe sweep & anti-floating-stem re-grounding
    for r in range(h):
        for c in range(w):
            v = int(out[r, c])
            if v == tl and (c + 1 >= w or int(out[r, c + 1]) != tr):
                out[r, c] = sky
            elif v == tr and (c - 1 < 0 or int(out[r, c - 1]) != tl):
                out[r, c] = sky
            elif v == bl and (c + 1 >= w or int(out[r, c + 1]) != br):
                out[r, c] = sky
            elif v == br and (c - 1 < 0 or int(out[r, c - 1]) != bl):
                out[r, c] = sky

    for c in range(w - 1):
        for r in range(1, h - 1):
            if int(out[r, c]) == tl and int(out[r, c + 1]) == tr:
                for rr in range(r + 1, h):
                    s_l = int(out[rr, c])
                    s_r = int(out[rr, c + 1])
                    if is_solid(s_l) and not is_pipe(s_l) and is_solid(s_r) and not is_pipe(s_r):
                        break
                    out[rr, c] = bl
                    out[rr, c + 1] = br

    return out


def _kinematic_bfs(
    solid: np.ndarray,
    pipe_top: np.ndarray,
    seed_col_limit: int,
    goal_col: int,
    max_seeded_cols: int = 3,
) -> bool:
    """Shared full-body (2-tile clearance) kinematic reachability BFS mirrored 1:1 with web/src/ai/validator.ts."""
    h, total_w = solid.shape
    standable = np.zeros((h, total_w), dtype=bool)
    for r in range(1, h - 1):
        for c in range(total_w):
            if not solid[r, c] and not solid[r - 1, c] and solid[r + 1, c]:
                standable[r, c] = True

    visited = np.zeros((h, total_w), dtype=bool)
    q: deque[Tuple[int, int]] = deque()
    seeded_cols = 0
    for c in range(min(seed_col_limit, total_w)):
        if seeded_cols >= max_seeded_cols:
            break
        for r in range(h - 2, 0, -1):
            if standable[r, c]:
                visited[r, c] = True
                q.append((r, c))
                seeded_cols += 1
                break

    while q:
        r, c = q.popleft()
        if c >= goal_col:
            return True
        for dc in range(-2, 5):
            nc = c + dc
            if nc < 0 or nc >= total_w:
                continue
            for dr in range(-4, 7):
                nr = r + dr
                if nr < 1 or nr >= h - 1:
                    continue
                if not standable[nr, nc] or visited[nr, nc]:
                    continue
                is_pipe_dest = bool(pipe_top[nr + 1, nc])
                min_dr = (-4 if is_pipe_dest else -3) if abs(dc) <= 2 else (-2 if abs(dc) == 3 else -1)
                if dr < min_dr:
                    continue

                is_step_walk = abs(dc) == 1 and dr == 0
                is_adj_climb = abs(dc) <= 1 and dr < 0
                if is_step_walk:
                    apex_r = r
                elif is_adj_climb or dr <= -4:
                    apex_r = nr
                else:
                    apex_r = max(1, min(r, nr) - (1 if (dr < 0 or abs(dc) >= 2) else 0))

                top_r = max(0, apex_r - 1)
                c_lo, c_hi = min(c, nc), max(c, nc)

                if solid[top_r : r + 1, c].any():
                    continue
                if solid[top_r : apex_r + 1, c_lo : c_hi + 1].any():
                    continue
                need_high_arc = abs(dc) >= 4 or (abs(dc) == 3 and dr <= -1)
                if need_high_arc and apex_r > 1 and c_hi - c_lo > 1:
                    if solid[apex_r - 2, c_lo + 1 : c_hi].any():
                        continue
                if solid[top_r : nr + 1, nc].any():
                    continue

                visited[nr, nc] = True
                q.append((nr, nc))

    return False


def is_stitched_playable(prev_chunk: np.ndarray, next_chunk: np.ndarray, tail_w: int = 8) -> bool:
    """
    Mirrors web/src/ai/validator.ts:isStitchedPlayable 1:1 across the full stitched
    (prev_chunk + next_chunk + 2-column virtual flat exit pad) strip, seeding from
    prev_chunk's left entry so unreachable cavities under elevated slabs cannot pass.
    """
    h = next_chunk.shape[0]
    pw = prev_chunk.shape[1]
    w = next_chunk.shape[1]
    exit_w = 2
    chunk_end = pw + w
    total_w = chunk_end + exit_w

    stitched = np.zeros((h, total_w), dtype=np.int64)
    stitched[:, :pw] = prev_chunk
    stitched[:, pw:chunk_end] = next_chunk
    stitched[h - 2 :, chunk_end:] = CHAR_TO_IDX["X"]

    tl, tr = CHAR_TO_IDX["<"], CHAR_TO_IDX[">"]
    solid = np.isin(stitched, list(SOLID_IDS))
    pipe_top = (stitched == tl) | (stitched == tr)
    return _kinematic_bfs(solid, pipe_top, seed_col_limit=min(tail_w, pw), goal_col=chunk_end, max_seeded_cols=3)


@dataclass
class TileMetrics:
    playable: bool
    pipe_integrity: float
    ground_ratio: float
    sky_ratio: float
    distinct_tiles: int


def evaluate_tile_grid(grid: np.ndarray) -> TileMetrics:
    """
    Evaluate structural quality & Jump-Arc left-to-right playability of a (14, W) tile grid.
    """
    h, w = grid.shape
    sky = CHAR_TO_IDX["-"]
    tl, tr, bl, br = CHAR_TO_IDX["<"], CHAR_TO_IDX[">"], CHAR_TO_IDX["["], CHAR_TO_IDX["]"]

    # 1) Pipe integrity: fraction of pipe tiles that are properly paired horizontally
    pipe_total = 0
    pipe_valid = 0
    for r in range(h):
        for c in range(w):
            v = int(grid[r, c])
            if v == tl:
                pipe_total += 1
                if c + 1 < w and grid[r, c + 1] == tr:
                    pipe_valid += 1
            elif v == tr:
                pipe_total += 1
                if c - 1 >= 0 and grid[r, c - 1] == tl:
                    pipe_valid += 1
            elif v == bl:
                pipe_total += 1
                if c + 1 < w and grid[r, c + 1] == br:
                    pipe_valid += 1
            elif v == br:
                pipe_total += 1
                if c - 1 >= 0 and grid[r, c - 1] == bl:
                    pipe_valid += 1
    pipe_integrity = 1.0 if pipe_total == 0 else pipe_valid / pipe_total

    # 2) Ground & sky ratios
    ground_ratio = float(np.isin(grid[-1], list(SOLID_IDS)).mean())
    sky_ratio = float((grid == sky).mean())
    distinct_tiles = int(np.unique(grid).size)

    # 3) Kinematic Reachability BFS from left edge to right edge (exact parity with web/src/ai/validator.ts)
    solid = np.isin(grid, list(SOLID_IDS))
    pipe_top = (grid == tl) | (grid == tr)
    playable = _kinematic_bfs(solid, pipe_top, seed_col_limit=min(8, w), goal_col=max(0, w - 3), max_seeded_cols=3)

    return TileMetrics(
        playable=playable,
        pipe_integrity=round(float(pipe_integrity), 4),
        ground_ratio=round(float(ground_ratio), 4),
        sky_ratio=round(float(sky_ratio), 4),
        distinct_tiles=distinct_tiles,
    )
