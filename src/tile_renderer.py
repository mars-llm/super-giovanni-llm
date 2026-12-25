# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Marsmensch <marsmensch+928334@users.noreply.github.com>
"""
100% original, procedural 16×16 NES-style pixel-art tile renderer for Super Giovanni.

Supports 4 distinct, razor-sharp biome themes (zero copyrighted Nintendo assets):
  - overworld   : Bright blue sky, terracotta bricks, green pipes, clouds & green hills
  - underground : Deep black cavern, teal stone bricks, emerald/teal pipes
  - night       : Starry midnight sky, slate/snowy bricks, crisp pixel stars & crescent moon
  - castle      : Dark fortress, gray stone masonry, glowing orange-red lava in bottom pits
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from PIL import Image

from tile_vocab import CHAR_TO_IDX, GAMEPLAY_H, GAN_H


TILE_PX = 16
BIOME_THEMES = ("overworld", "underground", "night", "castle")

BLACK = (16, 16, 24)
WHITE = (252, 252, 252)


@dataclass(frozen=True)
class ThemePalette:
    name: str
    sky: Tuple[int, int, int]
    cloud_shadow: Tuple[int, int, int]
    brick_base: Tuple[int, int, int]
    brick_light: Tuple[int, int, int]
    brick_dark: Tuple[int, int, int]
    ground_base: Tuple[int, int, int]
    ground_light: Tuple[int, int, int]
    ground_dark: Tuple[int, int, int]
    q_gold: Tuple[int, int, int]
    q_light: Tuple[int, int, int]
    q_dark: Tuple[int, int, int]
    used_base: Tuple[int, int, int]
    used_light: Tuple[int, int, int]
    used_dark: Tuple[int, int, int]
    pipe_mid: Tuple[int, int, int]
    pipe_light: Tuple[int, int, int]
    pipe_shine: Tuple[int, int, int]
    pipe_dark: Tuple[int, int, int]
    hill_green: Tuple[int, int, int]
    hill_dark: Tuple[int, int, int]
    hill_light: Tuple[int, int, int]
    coin_gold: Tuple[int, int, int]
    coin_shine: Tuple[int, int, int]
    coin_edge: Tuple[int, int, int]
    decor_mode: str  # "overworld" | "underground" | "night" | "castle"


THEMES: Dict[str, ThemePalette] = {
    "overworld": ThemePalette(
        name="overworld",
        sky=(92, 148, 252),
        cloud_shadow=(164, 212, 252),
        brick_base=(200, 76, 12),
        brick_light=(252, 188, 176),
        brick_dark=(116, 40, 0),
        ground_base=(188, 84, 24),
        ground_light=(248, 176, 128),
        ground_dark=(96, 36, 0),
        q_gold=(248, 184, 0),
        q_light=(252, 232, 128),
        q_dark=(172, 100, 0),
        used_base=(168, 112, 48),
        used_light=(220, 176, 112),
        used_dark=(96, 56, 16),
        pipe_mid=(0, 168, 0),
        pipe_light=(128, 224, 16),
        pipe_shine=(200, 248, 140),
        pipe_dark=(0, 96, 0),
        hill_green=(0, 168, 0),
        hill_dark=(0, 112, 0),
        hill_light=(128, 224, 16),
        coin_gold=(252, 204, 0),
        coin_shine=(255, 248, 192),
        coin_edge=(180, 108, 0),
        decor_mode="overworld",
    ),
    "underground": ThemePalette(
        name="underground",
        sky=(12, 14, 24),
        cloud_shadow=(44, 88, 112),
        brick_base=(0, 120, 148),
        brick_light=(112, 216, 232),
        brick_dark=(0, 64, 84),
        ground_base=(0, 104, 132),
        ground_light=(96, 200, 220),
        ground_dark=(0, 52, 72),
        q_gold=(240, 176, 32),
        q_light=(252, 228, 140),
        q_dark=(148, 88, 0),
        used_base=(64, 112, 128),
        used_light=(136, 188, 204),
        used_dark=(32, 60, 76),
        pipe_mid=(0, 168, 68),
        pipe_light=(96, 224, 128),
        pipe_shine=(184, 248, 196),
        pipe_dark=(0, 92, 40),
        hill_green=(0, 120, 88),
        hill_dark=(0, 72, 56),
        hill_light=(64, 184, 136),
        coin_gold=(252, 204, 0),
        coin_shine=(255, 248, 192),
        coin_edge=(180, 108, 0),
        decor_mode="underground",
    ),
    "night": ThemePalette(
        name="night",
        sky=(16, 20, 48),
        cloud_shadow=(120, 140, 196),
        brick_base=(136, 144, 176),
        brick_light=(224, 232, 252),
        brick_dark=(68, 76, 108),
        ground_base=(120, 132, 168),
        ground_light=(228, 236, 252),
        ground_dark=(56, 64, 96),
        q_gold=(248, 184, 0),
        q_light=(252, 236, 144),
        q_dark=(164, 96, 0),
        used_base=(96, 104, 136),
        used_light=(168, 176, 208),
        used_dark=(48, 52, 76),
        pipe_mid=(0, 152, 64),
        pipe_light=(96, 216, 128),
        pipe_shine=(192, 248, 204),
        pipe_dark=(0, 84, 36),
        hill_green=(32, 112, 72),
        hill_dark=(16, 68, 48),
        hill_light=(88, 176, 120),
        coin_gold=(252, 212, 32),
        coin_shine=(255, 252, 204),
        coin_edge=(184, 116, 0),
        decor_mode="night",
    ),
    "castle": ThemePalette(
        name="castle",
        sky=(16, 12, 16),
        cloud_shadow=(96, 96, 108),
        brick_base=(140, 140, 148),
        brick_light=(216, 216, 224),
        brick_dark=(72, 72, 80),
        ground_base=(124, 124, 132),
        ground_light=(204, 204, 212),
        ground_dark=(60, 60, 68),
        q_gold=(232, 140, 24),
        q_light=(252, 212, 112),
        q_dark=(140, 64, 0),
        used_base=(104, 104, 112),
        used_light=(172, 172, 180),
        used_dark=(52, 52, 60),
        pipe_mid=(116, 124, 132),
        pipe_light=(184, 192, 200),
        pipe_shine=(236, 240, 244),
        pipe_dark=(60, 64, 72),
        hill_green=(80, 80, 88),
        hill_dark=(48, 48, 56),
        hill_light=(128, 128, 136),
        coin_gold=(252, 204, 0),
        coin_shine=(255, 248, 192),
        coin_edge=(180, 108, 0),
        decor_mode="castle",
    ),
}


def _blank(color: Tuple[int, int, int]) -> np.ndarray:
    tile = np.empty((TILE_PX, TILE_PX, 3), dtype=np.uint8)
    tile[:, :] = color
    return tile


def _make_ground_tile(p: ThemePalette) -> np.ndarray:
    t = _blank(p.ground_base)
    t[0:2, :] = p.ground_light
    t[:, 0] = p.ground_light
    t[-1, :] = BLACK
    t[:, -1] = BLACK
    t[7, 1:15] = BLACK
    t[8, 1:15] = p.ground_light
    t[1:7, 9] = BLACK
    t[1:7, 10] = p.ground_light
    t[8:15, 4] = BLACK
    t[8:15, 5] = p.ground_light
    t[6, 1:9] = p.ground_dark
    t[14, 5:15] = p.ground_dark
    return t


def _make_stair_block_tile(p: ThemePalette) -> np.ndarray:
    t = _blank(p.ground_base)
    t[0, :] = BLACK
    t[-1, :] = BLACK
    t[:, 0] = BLACK
    t[:, -1] = BLACK
    t[1:3, 1:15] = p.ground_light
    t[1:15, 1:3] = p.ground_light
    t[13:15, 2:15] = p.ground_dark
    t[2:15, 13:15] = p.ground_dark
    t[4, 4:12] = p.ground_dark
    t[11, 4:12] = p.ground_light
    t[4:12, 4] = p.ground_dark
    t[4:12, 11] = p.ground_light
    return t


def _make_brick_tile(p: ThemePalette) -> np.ndarray:
    t = _blank(p.brick_base)
    for y in (0, 4, 8, 12):
        t[y, :] = BLACK
        if y + 1 < TILE_PX:
            t[y + 1, :] = p.brick_light
    t[0:4, 7] = BLACK
    t[4:8, 3] = BLACK
    t[4:8, 11] = BLACK
    t[8:12, 7] = BLACK
    t[12:16, 3] = BLACK
    t[12:16, 11] = BLACK
    t[:, 15] = BLACK
    t[15, :] = BLACK
    return t


def _make_question_tile(p: ThemePalette) -> np.ndarray:
    t = _blank(p.q_gold)
    t[0, :] = BLACK
    t[-1, :] = BLACK
    t[:, 0] = BLACK
    t[:, -1] = BLACK
    t[1, 1:15] = p.q_light
    t[1:15, 1] = p.q_light
    t[14, 1:15] = p.q_dark
    t[1:15, 14] = p.q_dark
    for ry, rx in ((2, 2), (2, 13), (13, 2), (13, 13)):
        t[ry, rx] = BLACK
    q_pixels = [
        (3, 6), (3, 7), (3, 8), (3, 9),
        (4, 5), (4, 6), (4, 9), (4, 10),
        (5, 5), (5, 10),
        (6, 9), (6, 10),
        (7, 8), (7, 9),
        (8, 7), (8, 8),
        (9, 7), (9, 8),
        (11, 7), (11, 8),
        (12, 7), (12, 8),
    ]
    for py, px in q_pixels:
        t[py + 1, px + 1] = BLACK
    for py, px in q_pixels:
        t[py, px] = WHITE
    return t


def _make_used_block_tile(p: ThemePalette) -> np.ndarray:
    t = _blank(p.used_base)
    t[0, :] = BLACK
    t[-1, :] = BLACK
    t[:, 0] = BLACK
    t[:, -1] = BLACK
    t[1, 1:15] = p.used_light
    t[1:15, 1] = p.used_light
    t[14, 1:15] = p.used_dark
    t[1:15, 14] = p.used_dark
    for ry, rx in ((3, 3), (3, 12), (12, 3), (12, 12)):
        t[ry, rx] = BLACK
    return t


def _make_pipe_tiles(p: ThemePalette) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    tl = _blank(p.pipe_mid)
    tl[0, :] = BLACK
    tl[:, 0] = BLACK
    tl[1:15, 1:3] = p.pipe_light
    tl[1:15, 3:5] = p.pipe_shine
    tl[1:15, 5:7] = p.pipe_light
    tl[1:15, 7:10] = p.pipe_mid
    tl[1:15, 10:12] = p.pipe_light
    tl[1:15, 12:16] = p.pipe_mid
    tl[1, 1:16] = p.pipe_shine
    tl[14, :] = BLACK
    tl[15, 0:2] = p.sky
    tl[15, 2] = BLACK
    tl[15, 3:16] = p.pipe_dark

    tr = _blank(p.pipe_mid)
    tr[0, :] = BLACK
    tr[:, 15] = BLACK
    tr[1:15, 0:6] = p.pipe_mid
    tr[1:15, 6:12] = p.pipe_dark
    tr[1:15, 12:14] = p.pipe_mid
    tr[1:15, 14] = p.pipe_dark
    tr[1, 0:15] = p.pipe_light
    tr[14, :] = BLACK
    tr[15, 14:16] = p.sky
    tr[15, 13] = BLACK
    tr[15, 0:13] = p.pipe_dark

    bl = _blank(p.sky)
    bl[:, 2] = BLACK
    bl[:, 3:5] = p.pipe_light
    bl[:, 5:7] = p.pipe_shine
    bl[:, 7:9] = p.pipe_light
    bl[:, 9:16] = p.pipe_mid

    br = _blank(p.sky)
    br[:, 0:6] = p.pipe_mid
    br[:, 6:11] = p.pipe_dark
    br[:, 11:13] = p.pipe_mid
    br[:, 13] = BLACK
    return tl, tr, bl, br


def _make_coin_tile(p: ThemePalette) -> np.ndarray:
    t = _blank(p.sky)
    for y in range(2, 14):
        for x in range(4, 12):
            dx = (x - 7.5) / 3.5
            dy = (y - 7.5) / 5.5
            d = dx * dx + dy * dy
            if d <= 1.0:
                if d >= 0.72:
                    t[y, x] = BLACK
                elif x <= 6 and y <= 9:
                    t[y, x] = p.coin_shine
                elif x >= 9:
                    t[y, x] = p.coin_edge
                else:
                    t[y, x] = p.coin_gold
    t[5:11, 7] = p.coin_edge
    t[5:11, 8] = p.coin_shine
    return t


def _make_lava_tile() -> np.ndarray:
    t = _blank((216, 40, 0))
    # Wavy bright orange/yellow lava crest along the top
    for x in range(TILE_PX):
        crest = 2 + (1 if (x % 4) in (1, 2) else 0)
        t[:crest, x] = (16, 12, 16)
        t[crest : crest + 2, x] = (252, 184, 32)
        t[crest + 2 : crest + 4, x] = (248, 96, 0)
    return t


def _stamp_cloud(canvas: np.ndarray, top_y: int, left_x: int, p: ThemePalette, width_tiles: int = 2) -> None:
    ch, cw, _ = canvas.shape
    w = width_tiles * TILE_PX
    h = TILE_PX
    if top_y < 0 or left_x < 0 or top_y + h > ch or left_x + w > cw:
        return
    mask = np.zeros((h, w), dtype=bool)
    centers = [(9, 7, 6, 5), (7, w // 2, 8, 6), (9, w - 8, 6, 5)]
    if width_tiles >= 3:
        centers.append((8, w // 3, 7, 5))
        centers.append((8, 2 * w // 3, 7, 5))
    yy, xx = np.ogrid[:h, :w]
    for cy, cx, rx, ry in centers:
        mask |= ((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2 <= 1.0
    mask[13:, :] = False
    mask[12, 4 : w - 4] = True
    outline = np.zeros_like(mask)
    outline[1:, :] |= mask[:-1, :]
    outline[:-1, :] |= mask[1:, :]
    outline[:, 1:] |= mask[:, :-1]
    outline[:, :-1] |= mask[:, 1:]
    outline &= ~mask
    patch = canvas[top_y : top_y + h, left_x : left_x + w]
    patch[outline] = BLACK
    patch[mask] = WHITE
    shadow = mask.copy()
    shadow[:10, :] = False
    patch[shadow] = p.cloud_shadow


def _stamp_hill(canvas: np.ndarray, base_y: int, left_x: int, p: ThemePalette) -> None:
    ch, cw, _ = canvas.shape
    w, h = 48, 22
    top_y = base_y - h
    if top_y < 0 or left_x < 0 or left_x + w > cw or base_y > ch:
        return
    patch = canvas[top_y:base_y, left_x : left_x + w]
    for row in range(h):
        span = int((row + 3) * (w / 2.0) / (h + 2))
        c0 = max(0, w // 2 - span)
        c1 = min(w, w // 2 + span)
        for col in range(c0, c1):
            if tuple(patch[row, col]) != p.sky:
                continue
            if col == c0 or col == c1 - 1 or row == 0:
                patch[row, col] = BLACK
            elif (row + col) % 7 == 0 and row > 4:
                patch[row, col] = p.hill_dark
            elif col < w // 2 - span // 2:
                patch[row, col] = p.hill_light
            else:
                patch[row, col] = p.hill_green


def _stamp_night_sky(canvas: np.ndarray, p: ThemePalette) -> None:
    """Crisp pixel stars and a crescent moon in the upper sky for the night theme."""
    ch, cw, _ = canvas.shape
    star_coords = [
        (12, 24), (20, 78), (10, 140), (28, 196), (14, 260),
        (24, 330), (12, 392), (30, 448), (16, 488), (38, 112), (42, 300),
    ]
    for sy, sx in star_coords:
        if sy + 2 < ch and sx + 2 < cw and tuple(canvas[sy, sx]) == p.sky:
            canvas[sy : sy + 2, sx : sx + 2] = (248, 244, 184)
    # Crescent moon at top-right
    cy, cx = 24, cw - 36
    if cy + 10 < ch and cx - 10 >= 0:
        for y in range(cy - 9, cy + 10):
            for x in range(cx - 9, cx + 10):
                d1 = (x - cx) ** 2 + (y - cy) ** 2
                d2 = (x - (cx + 4)) ** 2 + (y - (cy - 2)) ** 2
                if d1 <= 64 and d2 > 42 and tuple(canvas[y, x]) == p.sky:
                    canvas[y, x] = (252, 240, 168)


class GiovanniTileRenderer:
    """Renders a (H, W) discrete tile-ID array into a razor-sharp RGB PIL Image."""

    def __init__(self, theme: str = "overworld") -> None:
        if theme not in THEMES:
            raise ValueError(f"Unknown theme '{theme}'. Choose from: {list(THEMES)}")
        self.palette = THEMES[theme]
        p = self.palette
        tl, tr, bl, br = _make_pipe_tiles(p)
        self.ground_tile = _make_ground_tile(p)
        self.stair_tile = _make_stair_block_tile(p)
        self.lava_tile = _make_lava_tile()
        self.tiles: Dict[int, np.ndarray] = {
            CHAR_TO_IDX["-"]: _blank(p.sky),
            CHAR_TO_IDX["X"]: self.ground_tile,
            CHAR_TO_IDX["S"]: _make_brick_tile(p),
            CHAR_TO_IDX["?"]: _make_question_tile(p),
            CHAR_TO_IDX["Q"]: _make_used_block_tile(p),
            CHAR_TO_IDX["<"]: tl,
            CHAR_TO_IDX[">"]: tr,
            CHAR_TO_IDX["["]: bl,
            CHAR_TO_IDX["]"]: br,
            CHAR_TO_IDX["o"]: _make_coin_tile(p),
        }

    def render(self, grid: np.ndarray, add_decor: bool = True) -> Image.Image:
        p = self.palette
        h, w = grid.shape
        canvas = np.empty((h * TILE_PX, w * TILE_PX, 3), dtype=np.uint8)
        canvas[:, :] = p.sky

        sky_id = CHAR_TO_IDX["-"]
        x_id = CHAR_TO_IDX["X"]

        if add_decor and p.decor_mode == "night":
            _stamp_night_sky(canvas, p)

        # Background hills for overworld & night (stand cleanly atop the 2-row ground floor!)
        if add_decor and p.decor_mode in ("overworld", "night") and h >= 4:
            ground_y = (h - 2) * TILE_PX
            c = 1
            while c < w - 4:
                if (
                    grid[h - 2, c : c + 3].tolist() == [x_id, x_id, x_id]
                    and (grid[h - 4 : h - 2, c : c + 3] == sky_id).all()
                ):
                    _stamp_hill(canvas, ground_y, c * TILE_PX, p)
                    c += 9
                else:
                    c += 1

        # Stamp crisp 16×16 foreground tiles
        for r in range(h):
            for c in range(w):
                tid = int(grid[r, c])
                if tid == sky_id:
                    # Castle biome: fill empty bottom-row pits with glowing lava!
                    if p.decor_mode == "castle" and r == h - 1:
                        y0, x0 = r * TILE_PX, c * TILE_PX
                        canvas[y0 : y0 + TILE_PX, x0 : x0 + TILE_PX] = self.lava_tile
                    continue
                if tid == x_id and r < h - 2:
                    tile = self.stair_tile
                else:
                    tile = self.tiles[tid]
                y0, x0 = r * TILE_PX, c * TILE_PX
                canvas[y0 : y0 + TILE_PX, x0 : x0 + TILE_PX] = tile

        # Crisp clouds for overworld & night; stone ceiling trim for underground & castle
        if add_decor and h >= 5:
            if p.decor_mode in ("overworld", "night"):
                c = 1
                while c < w - 3:
                    row = 1 if (c // 5) % 2 == 0 else 2
                    cw = 2 if (c % 2 == 0) else 3
                    if c + cw < w and (grid[max(0, row - 1) : row + 2, c : c + cw] == sky_id).all():
                        _stamp_cloud(canvas, row * TILE_PX, c * TILE_PX, p, width_tiles=cw)
                        c += cw + 5
                    else:
                        c += 2
            elif p.decor_mode in ("underground", "castle"):
                # Architectural ceiling masonry row if top row is empty
                for c in range(w):
                    if grid[0, c] == sky_id:
                        canvas[0:TILE_PX, c * TILE_PX : (c + 1) * TILE_PX] = self.tiles[CHAR_TO_IDX["S"]]

        return Image.fromarray(canvas, mode="RGB")


def probs_to_gameplay_grids(probs) -> List[np.ndarray]:
    """Convert (B, C, 16, 32) tile probabilities or logits to (14, 32) discrete int64 grids."""
    ids = probs.argmax(dim=1).cpu().numpy()
    return [ids[i, GAN_H - GAMEPLAY_H :, :] for i in range(ids.shape[0])]


def save_rendered_sheet(
    grids: List[np.ndarray],
    renderer: GiovanniTileRenderer,
    output_path: Path,
    cols: int = 2,
    pad: int = 8,
) -> None:
    """Render a list of tile grids into a padded RGB contact sheet."""
    if not grids:
        return
    imgs = [renderer.render(g, add_decor=True) for g in grids]
    w, h = imgs[0].size
    rows = (len(imgs) + cols - 1) // cols
    canvas = Image.new("RGB", (cols * w + (cols + 1) * pad, rows * h + (rows + 1) * pad), (20, 20, 26))
    for i, im in enumerate(imgs):
        r, c = divmod(i, cols)
        canvas.paste(im, (pad + c * (w + pad), pad + r * (h + pad)))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output_path)
