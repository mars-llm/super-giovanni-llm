// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Marsmensch <marsmensch+928334@users.noreply.github.com>
/**
 * Classic 1985 8-Bit Platformer Pixel-Art Title Screen & Logo Renderer
 * Drawn natively at 480×224 logical resolution (2× integer-scaled) for razor-sharp retro pixels.
 * 100% original Overworld pixel art (hills, bushes, clouds, bricks, ?-blocks, coins, green pipe,
 * patrolling walker, and dominant-orange Super Giovanni).
 */
import { BIOME_COLORS, SpriteBank } from "./sprites";
import { WorldManager } from "./world";

const VIEW_W = 480;
const VIEW_H = 224;

// Variable-width bold 7-row bitmap font for iconic 3D-extruded title lettering ("SUPER GIOVANNI")
const HERO_FONT: Record<string, string[]> = {
  A: ["011110", "110011", "110011", "111111", "110011", "110011", "110011"],
  E: ["11111", "11000", "11000", "11110", "11000", "11000", "11111"],
  G: ["011110", "110011", "110000", "110111", "110011", "110011", "011110"],
  I: ["1111", "0110", "0110", "0110", "0110", "0110", "1111"],
  N: ["110011", "111011", "111111", "110111", "110011", "110011", "110011"],
  O: ["011110", "110011", "110011", "110011", "110011", "110011", "011110"],
  P: ["111110", "110011", "110011", "111110", "110000", "110000", "110000"],
  R: ["111110", "110011", "110011", "111110", "110110", "110011", "110011"],
  S: ["011110", "110011", "110000", "011110", "000011", "110011", "011110"],
  U: ["110011", "110011", "110011", "110011", "110011", "110011", "011110"],
  V: ["110011", "110011", "110011", "110011", "110011", "011110", "001100"],
  " ": ["000", "000", "000", "000", "000", "000", "000"],
};

// Crisp 5×7 arcade bitmap font for start menu & prompt (zero OS anti-aliasing blur)
const UI_FONT_5X7: Record<string, string[]> = {
  A: ["01110", "10001", "10001", "11111", "10001", "10001", "10001"],
  B: ["11110", "10001", "10001", "11110", "10001", "10001", "11110"],
  C: ["01110", "10001", "10000", "10000", "10000", "10001", "01110"],
  D: ["11110", "10001", "10001", "10001", "10001", "10001", "11110"],
  E: ["11111", "10000", "10000", "11110", "10000", "10000", "11111"],
  F: ["11111", "10000", "10000", "11110", "10000", "10000", "10000"],
  G: ["01110", "10001", "10000", "10111", "10001", "10001", "01110"],
  H: ["10001", "10001", "10001", "11111", "10001", "10001", "10001"],
  I: ["01110", "00100", "00100", "00100", "00100", "00100", "01110"],
  K: ["10001", "10010", "10100", "11000", "10100", "10010", "10001"],
  L: ["10000", "10000", "10000", "10000", "10000", "10000", "11111"],
  M: ["10001", "11011", "10101", "10101", "10001", "10001", "10001"],
  N: ["10001", "11001", "10101", "10011", "10001", "10001", "10001"],
  O: ["01110", "10001", "10001", "10001", "10001", "10001", "01110"],
  P: ["11110", "10001", "10001", "11110", "10000", "10000", "10000"],
  R: ["11110", "10001", "10001", "11110", "10100", "10010", "10001"],
  S: ["01111", "10000", "10000", "01110", "00001", "00001", "11110"],
  T: ["11111", "00100", "00100", "00100", "00100", "00100", "00100"],
  U: ["10001", "10001", "10001", "10001", "10001", "10001", "01110"],
  V: ["10001", "10001", "10001", "10001", "10001", "01010", "00100"],
  W: ["10001", "10001", "10001", "10101", "10101", "11011", "10001"],
  X: ["10001", "10001", "01010", "00100", "01010", "10001", "10001"],
  Y: ["10001", "10001", "01010", "00100", "00100", "00100", "00100"],
  "0": ["01110", "10011", "10101", "10101", "11001", "10001", "01110"],
  "1": ["00100", "01100", "00100", "00100", "00100", "00100", "01110"],
  "2": ["01110", "10001", "00001", "00110", "01000", "10000", "11111"],
  "3": ["11110", "00001", "00001", "01110", "00001", "00001", "11110"],
  "4": ["00010", "00110", "01010", "10010", "11111", "00010", "00010"],
  "5": ["11111", "10000", "11110", "00001", "00001", "10001", "01110"],
  "6": ["01110", "10000", "11110", "10001", "10001", "10001", "01110"],
  "7": ["11111", "00001", "00010", "00100", "01000", "01000", "01000"],
  "8": ["01110", "10001", "10001", "01110", "10001", "10001", "01110"],
  "9": ["01110", "10001", "10001", "01111", "00001", "00001", "01110"],
  "-": ["00000", "00000", "00000", "11111", "00000", "00000", "00000"],
  " ": ["00000", "00000", "00000", "00000", "00000", "00000", "00000"],
};

// Crisp 4×5 micro pixel font for badges, plaque subtitle, and bottom status bar
const MINI_FONT_4X5: Record<string, string[]> = {
  A: ["0110", "1001", "1111", "1001", "1001"],
  B: ["1110", "1001", "1110", "1001", "1110"],
  C: ["0111", "1000", "1000", "1000", "0111"],
  D: ["1110", "1001", "1001", "1001", "1110"],
  E: ["1111", "1000", "1110", "1000", "1111"],
  F: ["1111", "1000", "1110", "1000", "1000"],
  G: ["0111", "1000", "1011", "1001", "0111"],
  H: ["1001", "1001", "1111", "1001", "1001"],
  I: ["111", "010", "010", "010", "111"],
  K: ["1001", "1010", "1100", "1010", "1001"],
  L: ["1000", "1000", "1000", "1000", "1111"],
  M: ["10001", "11011", "10101", "10001", "10001"],
  N: ["1001", "1101", "1011", "1001", "1001"],
  O: ["0110", "1001", "1001", "1001", "0110"],
  P: ["1110", "1001", "1110", "1000", "1000"],
  R: ["1110", "1001", "1110", "1010", "1001"],
  S: ["0111", "1000", "0110", "0001", "1110"],
  T: ["111", "010", "010", "010", "010"],
  U: ["1001", "1001", "1001", "1001", "0110"],
  V: ["1001", "1001", "1001", "0110", "0110"],
  W: ["10001", "10001", "10101", "11011", "10001"],
  X: ["1001", "1001", "0110", "1001", "1001"],
  Y: ["1001", "1001", "0110", "0100", "0100"],
  "0": ["0110", "1011", "1101", "1001", "0110"],
  "1": ["010", "110", "010", "010", "111"],
  "2": ["1110", "0001", "0110", "1000", "1111"],
  "3": ["1110", "0001", "0110", "0001", "1110"],
  "4": ["1001", "1001", "1111", "0001", "0001"],
  "5": ["1111", "1000", "1110", "0001", "1110"],
  "6": ["0111", "1000", "1110", "1001", "0110"],
  "7": ["1111", "0001", "0010", "0100", "0100"],
  "8": ["0110", "1001", "0110", "1001", "0110"],
  "9": ["0110", "1001", "0111", "0001", "1110"],
  ":": ["0", "1", "0", "1", "0"],
  ".": ["0", "0", "0", "0", "1"],
  "-": ["000", "000", "111", "000", "000"],
  "#": ["01010", "11111", "01010", "11111", "01010"],
  "(": ["01", "10", "10", "10", "01"],
  ")": ["10", "01", "01", "01", "10"],
  "*": ["010", "111", "010", "000", "000"],
  "•": ["00", "00", "11", "11", "00"],
  " ": ["00", "00", "00", "00", "00"],
};

export interface TitleMenuBounds {
  item0: { x: number; y: number; w: number; h: number };
  item1: { x: number; y: number; w: number; h: number };
}

export const TITLE_MENU_BOUNDS: TitleMenuBounds = {
  item0: { x: 168, y: 117, w: 144, h: 18 },
  item1: { x: 168, y: 136, w: 144, h: 18 },
};

function measureVariableFont(
  font: Record<string, string[]>,
  text: string,
  scale: number,
  spacing: number
): number {
  if (text.length === 0) return 0;
  let w = 0;
  for (let i = 0; i < text.length; i++) {
    const glyph = font[text[i]] ?? font[" "];
    w += glyph[0].length * scale;
    if (i < text.length - 1) w += spacing;
  }
  return w;
}

function drawBitmapLine(
  ctx: CanvasRenderingContext2D,
  font: Record<string, string[]>,
  text: string,
  x: number,
  y: number,
  color: string,
  spacing: number,
  align: "left" | "center" | "right" = "left",
  shadowColor?: string
): void {
  const upper = text.toUpperCase();
  const totalW = measureVariableFont(font, upper, 1, spacing);
  let cursorX =
    align === "center"
      ? Math.round(x - totalW / 2)
      : align === "right"
      ? Math.round(x - totalW)
      : Math.round(x);
  const baseY = Math.round(y);

  for (let i = 0; i < upper.length; i++) {
    const glyph = font[upper[i]] ?? font[" "];
    const gw = glyph[0].length;
    if (shadowColor) {
      ctx.fillStyle = shadowColor;
      for (let r = 0; r < glyph.length; r++) {
        for (let c = 0; c < gw; c++) {
          if (glyph[r][c] === "1") {
            ctx.fillRect(cursorX + c + 1, baseY + r + 1, 1, 1);
          }
        }
      }
    }
    ctx.fillStyle = color;
    for (let r = 0; r < glyph.length; r++) {
      for (let c = 0; c < gw; c++) {
        if (glyph[r][c] === "1") {
          ctx.fillRect(cursorX + c, baseY + r, 1, 1);
        }
      }
    }
    cursorX += gw + spacing;
  }
}

function drawHeroBeveledText(
  ctx: CanvasRenderingContext2D,
  text: string,
  cx: number,
  topY: number,
  scale: number,
  spacing: number,
  palette: {
    specular: string;
    top: string;
    mid: string;
    bottom: string;
    outline: string;
    extrude: string;
    shadow: string;
  },
  extrudeDepth: number
): void {
  const totalW = measureVariableFont(HERO_FONT, text, scale, spacing);
  const startX = Math.round(cx - totalW / 2);

  // Pass 1: Soft plaque cast shadow
  ctx.fillStyle = palette.shadow;
  let gx = startX;
  for (let i = 0; i < text.length; i++) {
    const glyph = HERO_FONT[text[i]] ?? HERO_FONT[" "];
    for (let r = 0; r < glyph.length; r++) {
      for (let c = 0; c < glyph[r].length; c++) {
        if (glyph[r][c] === "1") {
          ctx.fillRect(
            gx + c * scale + extrudeDepth + 1,
            topY + r * scale + extrudeDepth + 2,
            scale,
            scale
          );
        }
      }
    }
    gx += glyph[0].length * scale + spacing;
  }

  // Pass 2: Stepped 3D extrusion body
  ctx.fillStyle = palette.extrude;
  for (let step = extrudeDepth; step >= 1; step--) {
    gx = startX;
    for (let i = 0; i < text.length; i++) {
      const glyph = HERO_FONT[text[i]] ?? HERO_FONT[" "];
      for (let r = 0; r < glyph.length; r++) {
        for (let c = 0; c < glyph[r].length; c++) {
          if (glyph[r][c] === "1") {
            ctx.fillRect(
              gx + c * scale + step - 1,
              topY + r * scale + step,
              scale + 2,
              scale + 1
            );
          }
        }
      }
      gx += glyph[0].length * scale + spacing;
    }
  }

  // Pass 3: Crisp 1px dark outline
  ctx.fillStyle = palette.outline;
  gx = startX;
  for (let i = 0; i < text.length; i++) {
    const glyph = HERO_FONT[text[i]] ?? HERO_FONT[" "];
    for (let r = 0; r < glyph.length; r++) {
      for (let c = 0; c < glyph[r].length; c++) {
        if (glyph[r][c] === "1") {
          ctx.fillRect(gx + c * scale - 1, topY + r * scale - 1, scale + 2, scale + 2);
        }
      }
    }
    gx += glyph[0].length * scale + spacing;
  }

  // Pass 4: 3-tone vertical gradient fill + top-edge specular gleam
  gx = startX;
  for (let i = 0; i < text.length; i++) {
    const glyph = HERO_FONT[text[i]] ?? HERO_FONT[" "];
    for (let r = 0; r < glyph.length; r++) {
      const rowColor = r <= 1 ? palette.top : r >= 5 ? palette.bottom : palette.mid;
      for (let c = 0; c < glyph[r].length; c++) {
        if (glyph[r][c] === "1") {
          const px = gx + c * scale;
          const py = topY + r * scale;
          ctx.fillStyle = rowColor;
          ctx.fillRect(px, py, scale, scale);
          // Specular gleam along exposed top edges
          if (r === 0 || glyph[r - 1][c] === "0") {
            ctx.fillStyle = palette.specular;
            ctx.fillRect(px, py, scale, 1);
          }
        }
      }
    }
    gx += glyph[0].length * scale + spacing;
  }
}

function drawRivet(ctx: CanvasRenderingContext2D, x: number, y: number): void {
  ctx.fillStyle = "#101018";
  ctx.fillRect(x, y, 5, 5);
  ctx.fillStyle = "#b06620";
  ctx.fillRect(x + 1, y + 1, 3, 3);
  ctx.fillStyle = "#ffe896";
  ctx.fillRect(x + 1, y + 1, 1, 1);
  ctx.fillStyle = "#5c2a08";
  ctx.fillRect(x + 3, y + 3, 1, 1);
}

function drawSparkle(ctx: CanvasRenderingContext2D, cx: number, cy: number, phase: number): void {
  const step = Math.floor(phase) % 4;
  if (step === 3) return;
  if (step === 1) {
    ctx.fillStyle = "#fff8c8";
    ctx.fillRect(cx, cy - 2, 1, 5);
    ctx.fillRect(cx - 2, cy, 5, 1);
    ctx.fillStyle = "#ffffff";
    ctx.fillRect(cx, cy, 1, 1);
  } else {
    ctx.fillStyle = "#ffe066";
    ctx.fillRect(cx, cy - 1, 1, 3);
    ctx.fillRect(cx - 1, cy, 3, 1);
  }
}

function drawMiniCapCursor(ctx: CanvasRenderingContext2D, x: number, y: number): void {
  // 8×7 tiny Option C Pixel-Bot visor cursor (orange helmet, twin gold antennae, cyan eyes)
  ctx.fillStyle = "#ffd830";
  ctx.fillRect(x + 1, y, 1, 1);
  ctx.fillRect(x + 6, y, 1, 1);
  ctx.fillStyle = "#101018";
  ctx.fillRect(x + 1, y + 1, 6, 6);
  ctx.fillStyle = "#ff7300";
  ctx.fillRect(x + 2, y + 1, 4, 5);
  ctx.fillStyle = "#101018";
  ctx.fillRect(x + 2, y + 2, 4, 3);
  ctx.fillStyle = "#3ef0ff";
  ctx.fillRect(x + 2, y + 3, 1, 1);
  ctx.fillRect(x + 5, y + 3, 1, 1);
}

function drawPixelCloud(ctx: CanvasRenderingContext2D, cx: number, cy: number, shadowColor: string, wide: boolean): void {
  const w = wide ? 36 : 26;
  ctx.fillStyle = "#101018";
  ctx.fillRect(cx - 1, cy + 3, w + 2, 9);
  ctx.fillRect(cx + 5, cy - 1, w - 10, 13);
  ctx.fillStyle = "#fcfcfc";
  ctx.fillRect(cx, cy + 4, w, 7);
  ctx.fillRect(cx + 6, cy, w - 12, 11);
  ctx.fillStyle = shadowColor;
  ctx.fillRect(cx, cy + 9, w, 2);
}

function drawPixelHill(
  ctx: CanvasRenderingContext2D,
  centerX: number,
  groundY: number,
  halfW: number,
  height: number
): void {
  // Classic lush green Overworld pixel hill (no pyramids)
  for (let row = 0; row < height; row++) {
    const frac = 1 - row / height;
    const w = Math.max(8, Math.round(halfW * 2 * Math.pow(frac, 0.72)));
    const x = Math.round(centerX - w / 2);
    const y = groundY - row - 1;
    ctx.fillStyle = "#101018";
    ctx.fillRect(x - 1, y, w + 2, 1);
    if (row === height - 1) {
      ctx.fillRect(x, y - 1, w, 1);
    }
    ctx.fillStyle = "#169628";
    ctx.fillRect(x, y, w, 1);
    ctx.fillStyle = "#36c640";
    ctx.fillRect(x + 1, y, Math.max(2, Math.floor(w * 0.26)), 1);
    ctx.fillStyle = "#0e6e1e";
    ctx.fillRect(x + w - Math.max(2, Math.floor(w * 0.2)), y, Math.max(2, Math.floor(w * 0.2)), 1);
  }
  // Classic retro hill ovals
  const spots: Array<[number, number]> = [
    [centerX - 8, groundY - Math.floor(height * 0.56)],
    [centerX + 5, groundY - Math.floor(height * 0.36)],
    [centerX - 3, groundY - Math.floor(height * 0.22)],
  ];
  for (const [sx, sy] of spots) {
    ctx.fillStyle = "#0e6e1e";
    ctx.fillRect(sx, sy, 3, 2);
    ctx.fillStyle = "#58e058";
    ctx.fillRect(sx, sy - 1, 2, 1);
  }
}

function drawPixelBush(ctx: CanvasRenderingContext2D, x: number, groundY: number, lobes: number): void {
  const totalW = lobes * 12 + 4;
  ctx.fillStyle = "#101018";
  ctx.fillRect(x - 1, groundY - 7, totalW + 2, 7);
  for (let i = 0; i < lobes; i++) {
    const lx = x + 2 + i * 12;
    const h = i % 2 === 1 ? 12 : 9;
    ctx.fillStyle = "#101018";
    ctx.fillRect(lx - 1, groundY - h - 1, 12, h + 1);
    ctx.fillStyle = "#28b830";
    ctx.fillRect(lx, groundY - h, 10, h);
    ctx.fillStyle = "#5ce058";
    ctx.fillRect(lx + 1, groundY - h + 1, 6, 2);
  }
  ctx.fillStyle = "#168420";
  ctx.fillRect(x, groundY - 3, totalW, 3);
}

interface TitleStaticCache {
  sprites: SpriteBank;
  backdrop: HTMLCanvasElement;
  plaque: HTMLCanvasElement;
}

let titleCache: TitleStaticCache | null = null;

function getTitleStaticCache(sprites: SpriteBank): TitleStaticCache {
  if (titleCache && titleCache.sprites === sprites) return titleCache;

  const theme = BIOME_COLORS.overworld;
  const groundY = VIEW_H - 32;

  // 1) Pre-bake static backdrop (sky, horizon dither, hills, bushes, ground, bricks, pipe) ONCE
  const backdrop = document.createElement("canvas");
  backdrop.width = VIEW_W;
  backdrop.height = VIEW_H;
  const bctx = backdrop.getContext("2d", { alpha: false })!;
  bctx.imageSmoothingEnabled = false;

  bctx.fillStyle = theme.sky;
  bctx.fillRect(0, 0, VIEW_W, VIEW_H);
  bctx.fillStyle = "#6ca0fc";
  bctx.fillRect(0, groundY - 30, VIEW_W, 30);
  for (let x = 0; x < VIEW_W; x += 2) {
    bctx.fillRect(x, groundY - 31, 1, 1);
  }

  drawPixelHill(bctx, 56, groundY, 42, 36);
  drawPixelHill(bctx, 422, groundY, 44, 38);
  drawPixelHill(bctx, 126, groundY, 22, 18);
  drawPixelBush(bctx, 10, groundY, 2);
  drawPixelBush(bctx, 118, groundY, 2);
  drawPixelBush(bctx, 304, groundY, 3);
  drawPixelBush(bctx, 440, groundY, 2);

  const overworld = sprites.biomes.overworld;
  for (let col = 0; col < 30; col++) {
    const tx = col * 16;
    bctx.drawImage(overworld.ground, tx, groundY);
    bctx.drawImage(overworld.ground, tx, groundY + 16);
  }

  bctx.drawImage(overworld.brick, 36, groundY - 54);
  bctx.drawImage(overworld.question, 52, groundY - 54);
  bctx.drawImage(overworld.brick, 68, groundY - 54);

  bctx.drawImage(overworld.pipeTL, 392, groundY - 32);
  bctx.drawImage(overworld.pipeTR, 408, groundY - 32);
  bctx.drawImage(overworld.pipeBL, 392, groundY - 16);
  bctx.drawImage(overworld.pipeBR, 408, groundY - 16);

  // 2) Pre-bake static 3D-extruded title plaque + menu frame ONCE onto transparent overlay
  const plaque = document.createElement("canvas");
  plaque.width = VIEW_W;
  plaque.height = VIEW_H;
  const pctx = plaque.getContext("2d")!;
  pctx.imageSmoothingEnabled = false;

  const px = 84;
  const py = 12;
  const pw = 312;
  const ph = 94;

  pctx.fillStyle = "rgba(12, 18, 38, 0.42)";
  pctx.fillRect(px + 4, py + 4, pw, ph);
  pctx.fillRect(px + 3, py + ph + 1, pw - 2, 2);

  pctx.fillStyle = "#101018";
  pctx.fillRect(px, py, pw, ph);

  pctx.fillStyle = "#f28e18";
  pctx.fillRect(px + 2, py + 2, pw - 4, ph - 4);
  pctx.fillStyle = "#ffe078";
  pctx.fillRect(px + 2, py + 2, pw - 4, 2);
  pctx.fillRect(px + 2, py + 2, 2, ph - 4);
  pctx.fillStyle = "#a64000";
  pctx.fillRect(px + 2, py + ph - 4, pw - 4, 2);
  pctx.fillRect(px + pw - 4, py + 2, 2, ph - 4);

  pctx.fillStyle = "#101018";
  pctx.fillRect(px + 5, py + 5, pw - 10, ph - 10);
  pctx.fillStyle = "#fff4d6";
  pctx.fillRect(px + 6, py + 6, pw - 12, ph - 12);

  pctx.fillStyle = "#ffffff";
  pctx.fillRect(px + 6, py + 6, pw - 12, 1);
  pctx.fillStyle = "#f6dfa4";
  pctx.fillRect(px + 6, py + ph - 21, pw - 12, 15);
  for (let x = px + 6; x < px + pw - 6; x += 2) {
    pctx.fillRect(x, py + ph - 22, 1, 1);
  }
  pctx.fillStyle = "#d9a24c";
  pctx.fillRect(px + 18, py + ph - 20, pw - 36, 1);

  drawRivet(pctx, px + 9, py + 9);
  drawRivet(pctx, px + pw - 14, py + 9);
  drawRivet(pctx, px + 9, py + ph - 14);
  drawRivet(pctx, px + pw - 14, py + ph - 14);

  const ribW = 86;
  const ribX = Math.round(VIEW_W / 2 - ribW / 2);
  const ribY = py - 5;
  pctx.fillStyle = "#101018";
  pctx.fillRect(ribX, ribY, ribW, 13);
  pctx.fillStyle = "#d82800";
  pctx.fillRect(ribX + 1, ribY + 1, ribW - 2, 11);
  pctx.fillStyle = "#f8b800";
  pctx.fillRect(ribX + 2, ribY + 2, ribW - 4, 1);
  pctx.fillStyle = "#8a1600";
  pctx.fillRect(ribX + 2, ribY + 10, ribW - 4, 1);
  pctx.fillStyle = "#f8b800";
  pctx.fillRect(ribX + 8, ribY + 5, 3, 1);
  pctx.fillRect(ribX + 9, ribY + 4, 1, 3);
  pctx.fillRect(ribX + ribW - 11, ribY + 5, 3, 1);
  pctx.fillRect(ribX + ribW - 10, ribY + 4, 1, 3);
  drawBitmapLine(pctx, MINI_FONT_4X5, "ENDLESS", VIEW_W / 2, ribY + 4, "#ffffff", 2, "center", "#101018");

  pctx.fillStyle = "#e0a244";
  pctx.fillRect(px + 50, py + 21, 54, 2);
  pctx.fillRect(px + pw - 104, py + 21, 54, 2);
  pctx.fillStyle = "#fffaf0";
  pctx.fillRect(px + 50, py + 20, 54, 1);
  pctx.fillRect(px + pw - 104, py + 20, 54, 1);

  drawHeroBeveledText(
    pctx,
    "SUPER",
    VIEW_W / 2,
    py + 13,
    2,
    5,
    {
      specular: "#fffbe0",
      top: "#ffe45e",
      mid: "#ffb703",
      bottom: "#d96b00",
      outline: "#101018",
      extrude: "#6e2e0c",
      shadow: "rgba(92, 42, 12, 0.28)",
    },
    2
  );

  drawHeroBeveledText(
    pctx,
    "GIOVANNI",
    VIEW_W / 2,
    py + 35,
    4,
    4,
    {
      specular: "#ffe8a3",
      top: "#ffa928",
      mid: "#ff6d00",
      bottom: "#c83800",
      outline: "#101018",
      extrude: "#5e1e08",
      shadow: "rgba(86, 30, 10, 0.30)",
    },
    3
  );

  drawBitmapLine(
    pctx,
    MINI_FONT_4X5,
    "LAND OF LIVE AI  •  98.4 KIB MICRO-WASM",
    VIEW_W / 2,
    py + ph - 14,
    "#683010",
    1,
    "center",
    "#fff6de"
  );

  const menuX = 166;
  const menuY = 114;
  const menuW = 148;
  const menuH = 44;
  pctx.fillStyle = "rgba(16, 16, 24, 0.52)";
  pctx.fillRect(menuX + 3, menuY + 3, menuW, menuH);
  pctx.fillStyle = "#101018";
  pctx.fillRect(menuX, menuY, menuW, menuH);
  pctx.fillStyle = "#18191e";
  pctx.fillRect(menuX + 1, menuY + 1, menuW - 2, menuH - 2);
  pctx.strokeStyle = "#f8b800";
  pctx.lineWidth = 1;
  pctx.strokeRect(menuX + 1.5, menuY + 1.5, menuW - 3, menuH - 3);

  titleCache = { sprites, backdrop, plaque };
  return titleCache;
}

export function renderTitleScreen(
  ctx: CanvasRenderingContext2D,
  sprites: SpriteBank,
  world: WorldManager,
  t: number,
  selectedOption: 0 | 1,
  highScore: number,
  bestChunk: number,
  reducedMotion = false
): void {
  const theme = BIOME_COLORS.overworld;
  const groundY = VIEW_H - 32;
  const cache = getTitleStaticCache(sprites);
  const animT = reducedMotion ? 0 : t;

  // 1) Blit cached static Overworld backdrop (sky, hills, bushes, ground, bricks, pipe)
  ctx.drawImage(cache.backdrop, 0, 0);

  // 2) Parallax Drifting Pixel Clouds (behind the cached title plaque)
  const cloudSpecs: Array<{ base: number; y: number; speed: number; wide: boolean }> = [
    { base: 24, y: 18, speed: 6, wide: true },
    { base: 162, y: 34, speed: 9, wide: false },
    { base: 288, y: 16, speed: 7, wide: true },
    { base: 416, y: 30, speed: 8, wide: false },
    { base: 492, y: 54, speed: 10, wide: true },
  ];
  for (const cl of cloudSpecs) {
    const span = VIEW_W + 84;
    const cx = (((cl.base - Math.floor(animT * cl.speed)) % span) + span) % span - 42;
    drawPixelCloud(ctx, cx, cl.y, theme.cloudShadow, cl.wide);
  }

  // 3) Dynamic Stage Sprites (coins, patrolling walker, hopping Giovanni)
  const overworld = sprites.biomes.overworld;
  const coinBob = Math.round(Math.sin(animT * 5) * 1.5);
  const coinFrameA = overworld.coinFrames[Math.floor(animT * 7) & 3];
  const coinFrameB = overworld.coinFrames[(Math.floor(animT * 7) + 2) & 3];
  ctx.drawImage(coinFrameA, 52, groundY - 74 + coinBob);
  ctx.drawImage(coinFrameB, 400, groundY - 54 - coinBob);

  const enemyDir = Math.cos(animT * 1.45) >= 0 ? 1 : -1;
  const enemyX = Math.round(356 + Math.sin(animT * 1.45) * 18);
  const enemySprite = Math.floor(animT * 7) % 2 === 0 ? sprites.chars.walkerA : sprites.chars.walkerB;
  if (enemyDir === 1) {
    ctx.save();
    ctx.translate(enemyX + 16, groundY - 16);
    ctx.scale(-1, 1);
    ctx.drawImage(enemySprite, 0, 0);
    ctx.restore();
  } else {
    ctx.drawImage(enemySprite, enemyX, groundY - 16);
  }

  const hopPhase = animT % 3.4;
  const hopOffset = !reducedMotion && hopPhase < 0.36 ? Math.round(Math.sin((hopPhase / 0.36) * Math.PI) * 11) : 0;
  const blink = !reducedMotion && hopOffset === 0 && animT % 3.4 > 1.75 && animT % 3.4 < 1.9;
  const gioSprite =
    hopOffset > 0
      ? hopPhase < 0.18
        ? sprites.chars.giovanniJump
        : sprites.chars.giovanniFall
      : blink
      ? sprites.chars.giovanniIdleBlink
      : sprites.chars.giovanniIdle;
  ctx.drawImage(gioSprite, 92, groundY - 22 - hopOffset);

  // 4) Blit cached 3D-extruded title plaque & start menu shell (1 drawImage instead of ~4,000 fillRects!)
  ctx.drawImage(cache.plaque, 0, 0);

  // Crisp twinkling retro sparkles on the plaque lettering
  const px = 84;
  const py = 12;
  const pw = 312;
  if (!reducedMotion) {
    drawSparkle(ctx, px + 48, py + 36, animT * 3.2);
    drawSparkle(ctx, px + pw - 46, py + 44, animT * 3.2 + 2);
  }

  // 5) Active Menu Selection & Cap Cursor
  const menuX = 166;
  const menuY = 114;
  const menuW = 148;
  const activeRowY = selectedOption === 0 ? menuY + 5 : menuY + 23;
  ctx.fillStyle = "rgba(216, 40, 0, 0.28)";
  ctx.fillRect(menuX + 5, activeRowY, menuW - 10, 15);
  ctx.fillStyle = "#d82800";
  ctx.fillRect(menuX + 5, activeRowY, 2, 15);

  const cursorBob = reducedMotion || Math.floor(animT * 4) % 2 === 0 ? 0 : 1;

  if (selectedOption === 0) {
    drawMiniCapCursor(ctx, menuX + 15 + cursorBob, menuY + 9);
  }
  drawBitmapLine(
    ctx,
    UI_FONT_5X7,
    "1 PLAYER GAME",
    menuX + 30,
    menuY + 9,
    selectedOption === 0 ? "#ffe570" : "#e4e4e0",
    2,
    "left",
    "#101018"
  );

  if (selectedOption === 1) {
    drawMiniCapCursor(ctx, menuX + 15 + cursorBob, menuY + 27);
  }
  drawBitmapLine(
    ctx,
    UI_FONT_5X7,
    "AI AUTO-RUNNER",
    menuX + 30,
    menuY + 27,
    selectedOption === 1 ? "#ffe570" : "#e4e4e0",
    2,
    "left",
    "#101018"
  );

  // Blinking "PRESS SPACE OR ENTER" prompt (steady under reduced-motion)
  if (reducedMotion || Math.floor(t * 2.2) % 2 === 0) {
    drawBitmapLine(
      ctx,
      UI_FONT_5X7,
      "PRESS SPACE OR ENTER",
      VIEW_W / 2,
      168,
      "#ffffff",
      1,
      "center",
      "#101018"
    );
  }

  // 9) Bottom Status Strip over lower ground course (1985 8-Bit Black + Red top trim)
  ctx.fillStyle = "#101018";
  ctx.fillRect(0, VIEW_H - 15, VIEW_W, 15);
  ctx.fillStyle = "#d82800";
  ctx.fillRect(0, VIEW_H - 15, VIEW_W, 1);

  const s = world.stats;
  const isReady = s.backend === "micro-wasm";
  const isFallback = Boolean(s.initError) && !isReady;
  const aiStatus = isReady
    ? `WASM READY (${s.modelLoadMs}MS)`
    : isFallback
    ? "FALLBACK ACTIVE"
    : "LOADING WASM...";

  // Square Red Power Status LED
  ctx.fillStyle = isReady ? "#d82800" : isFallback ? "#f8b800" : "#f8b800";
  ctx.fillRect(8, VIEW_H - 9, 4, 4);

  drawBitmapLine(
    ctx,
    MINI_FONT_4X5,
    aiStatus,
    16,
    VIEW_H - 9,
    isReady ? "#ffffff" : "#ffe388",
    1,
    "left"
  );

  drawBitmapLine(
    ctx,
    MINI_FONT_4X5,
    "GES-85  •  MARS-LLM",
    VIEW_W / 2,
    VIEW_H - 9,
    "#a8aab2",
    1,
    "center"
  );

  drawBitmapLine(
    ctx,
    MINI_FONT_4X5,
    `TOP ${String(highScore).padStart(6, "0")}  BEST CHK #${bestChunk}`,
    VIEW_W - 8,
    VIEW_H - 9,
    "#f8b800",
    1,
    "right"
  );
}
