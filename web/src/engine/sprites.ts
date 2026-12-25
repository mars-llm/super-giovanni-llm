// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Marsmensch <marsmensch+928334@users.noreply.github.com>
/**
 * 100% original, procedural 16×16 NES-style pixel-art sprite atlas for Endless Super Giovanni.
 * Pre-renders every tile and character sprite onto offscreen canvases once for blazing 60-FPS blitting.
 * Zero copyrighted Nintendo sprites.
 */
import { BiomeName, Tile, TILE_PX } from "../ai/types";

export interface ThemeColors {
  sky: string;
  cloudShadow: string;
  brickBase: string;
  brickLight: string;
  brickDark: string;
  groundBase: string;
  groundLight: string;
  groundDark: string;
  qGold: string;
  qLight: string;
  qDark: string;
  usedBase: string;
  usedLight: string;
  usedDark: string;
  pipeMid: string;
  pipeLight: string;
  pipeShine: string;
  pipeDark: string;
  hillGreen: string;
  hillLight: string;
  hillDark: string;
}

const BLACK = "#101018";
const WHITE = "#fcfcfc";

export const BIOME_COLORS: Record<BiomeName, ThemeColors> = {
  overworld: {
    sky: "#5c94fc",
    cloudShadow: "#a4d4fc",
    brickBase: "#c84c0c",
    brickLight: "#fcbcb0",
    brickDark: "#742800",
    groundBase: "#bc5418",
    groundLight: "#f8b080",
    groundDark: "#602400",
    qGold: "#f8b800",
    qLight: "#fce880",
    qDark: "#ac6400",
    usedBase: "#a87030",
    usedLight: "#dcb070",
    usedDark: "#603810",
    pipeMid: "#00a800",
    pipeLight: "#80e010",
    pipeShine: "#c8f88c",
    pipeDark: "#006000",
    hillGreen: "#00a800",
    hillLight: "#80e010",
    hillDark: "#007000",
  },
  underground: {
    sky: "#0c0e18",
    cloudShadow: "#2c5870",
    brickBase: "#007894",
    brickLight: "#70d8e8",
    brickDark: "#004054",
    groundBase: "#006884",
    groundLight: "#60c8dc",
    groundDark: "#003448",
    qGold: "#f0b020",
    qLight: "#fce48c",
    qDark: "#945800",
    usedBase: "#407080",
    usedLight: "#88bccc",
    usedDark: "#203c4c",
    pipeMid: "#00a844",
    pipeLight: "#60e080",
    pipeShine: "#b8f8c4",
    pipeDark: "#005c28",
    hillGreen: "#007858",
    hillLight: "#40b888",
    hillDark: "#004838",
  },
  night: {
    sky: "#101430",
    cloudShadow: "#788cc4",
    brickBase: "#8890b0",
    brickLight: "#e0e8fc",
    brickDark: "#444c6c",
    groundBase: "#7884a8",
    groundLight: "#e4ecfc",
    groundDark: "#384060",
    qGold: "#f8b800",
    qLight: "#fcec90",
    qDark: "#a46000",
    usedBase: "#606888",
    usedLight: "#a8b0d0",
    usedDark: "#30344c",
    pipeMid: "#009840",
    pipeLight: "#60d880",
    pipeShine: "#c0f8cc",
    pipeDark: "#005424",
    hillGreen: "#207048",
    hillLight: "#58b078",
    hillDark: "#104430",
  },
  castle: {
    sky: "#100c10",
    cloudShadow: "#60606c",
    brickBase: "#8c8c94",
    brickLight: "#d8d8e0",
    brickDark: "#484850",
    groundBase: "#7c7c84",
    groundLight: "#cccccc",
    groundDark: "#3c3c44",
    qGold: "#e88c18",
    qLight: "#fcd470",
    qDark: "#8c4000",
    usedBase: "#686870",
    usedLight: "#acacb4",
    usedDark: "#34343c",
    pipeMid: "#747c84",
    pipeLight: "#b8c0c8",
    pipeShine: "#ecf0f4",
    pipeDark: "#3c4048",
    hillGreen: "#505058",
    hillLight: "#808088",
    hillDark: "#303038",
  },
};

function makeCanvas(w = TILE_PX, h = TILE_PX): [HTMLCanvasElement, CanvasRenderingContext2D] {
  const c = document.createElement("canvas");
  c.width = w;
  c.height = h;
  const ctx = c.getContext("2d")!;
  ctx.imageSmoothingEnabled = false;
  return [c, ctx];
}

function rect(ctx: CanvasRenderingContext2D, x: number, y: number, w: number, h: number, fill: string): void {
  ctx.fillStyle = fill;
  ctx.fillRect(x, y, w, h);
}

export interface BiomeAtlas {
  ground: HTMLCanvasElement;
  stair: HTMLCanvasElement;
  brick: HTMLCanvasElement;
  question: HTMLCanvasElement;
  used: HTMLCanvasElement;
  pipeTL: HTMLCanvasElement;
  pipeTR: HTMLCanvasElement;
  pipeBL: HTMLCanvasElement;
  pipeBR: HTMLCanvasElement;
  coinFrames: HTMLCanvasElement[];
  coin: HTMLCanvasElement;
  lava: HTMLCanvasElement;
}

function buildBiomeAtlas(p: ThemeColors): BiomeAtlas {
  // Ground
  const [ground, g] = makeCanvas();
  rect(g, 0, 0, 16, 16, p.groundBase);
  rect(g, 0, 0, 16, 2, p.groundLight);
  rect(g, 0, 0, 1, 16, p.groundLight);
  rect(g, 0, 15, 16, 1, BLACK);
  rect(g, 15, 0, 1, 16, BLACK);
  rect(g, 1, 7, 14, 1, BLACK);
  rect(g, 1, 8, 14, 1, p.groundLight);
  rect(g, 9, 1, 1, 6, BLACK);
  rect(g, 10, 1, 1, 6, p.groundLight);
  rect(g, 4, 8, 1, 7, BLACK);
  rect(g, 5, 8, 1, 7, p.groundLight);
  rect(g, 1, 6, 8, 1, p.groundDark);
  rect(g, 5, 14, 10, 1, p.groundDark);

  // Stair / solid block
  const [stair, s] = makeCanvas();
  rect(s, 0, 0, 16, 16, p.groundBase);
  rect(s, 0, 0, 16, 1, BLACK);
  rect(s, 0, 15, 16, 1, BLACK);
  rect(s, 0, 0, 1, 16, BLACK);
  rect(s, 15, 0, 1, 16, BLACK);
  rect(s, 1, 1, 14, 2, p.groundLight);
  rect(s, 1, 1, 2, 14, p.groundLight);
  rect(s, 2, 13, 13, 2, p.groundDark);
  rect(s, 13, 2, 2, 13, p.groundDark);
  rect(s, 4, 4, 8, 1, p.groundDark);
  rect(s, 4, 11, 8, 1, p.groundLight);
  rect(s, 4, 4, 1, 8, p.groundDark);
  rect(s, 11, 4, 1, 8, p.groundLight);

  // Brick
  const [brick, b] = makeCanvas();
  rect(b, 0, 0, 16, 16, p.brickBase);
  for (const y of [0, 4, 8, 12]) {
    rect(b, 0, y, 16, 1, BLACK);
    rect(b, 0, y + 1, 16, 1, p.brickLight);
  }
  rect(b, 7, 0, 1, 4, BLACK);
  rect(b, 3, 4, 1, 4, BLACK);
  rect(b, 11, 4, 1, 4, BLACK);
  rect(b, 7, 8, 1, 4, BLACK);
  rect(b, 3, 12, 1, 4, BLACK);
  rect(b, 11, 12, 1, 4, BLACK);
  rect(b, 15, 0, 1, 16, BLACK);
  rect(b, 0, 15, 16, 1, BLACK);

  // Question '?'
  const [question, q] = makeCanvas();
  rect(q, 0, 0, 16, 16, p.qGold);
  rect(q, 0, 0, 16, 1, BLACK);
  rect(q, 0, 15, 16, 1, BLACK);
  rect(q, 0, 0, 1, 16, BLACK);
  rect(q, 15, 0, 1, 16, BLACK);
  rect(q, 1, 1, 14, 1, p.qLight);
  rect(q, 1, 1, 1, 14, p.qLight);
  rect(q, 1, 14, 14, 1, p.qDark);
  rect(q, 14, 1, 1, 14, p.qDark);
  for (const [rx, ry] of [[2, 2], [13, 2], [2, 13], [13, 13]]) {
    rect(q, rx, ry, 1, 1, BLACK);
  }
  const qPts: Array<[number, number]> = [
    [6, 3], [7, 3], [8, 3], [9, 3],
    [5, 4], [6, 4], [9, 4], [10, 4],
    [5, 5], [10, 5], [9, 6], [10, 6],
    [8, 7], [9, 7], [7, 8], [8, 8],
    [7, 9], [8, 9], [7, 11], [8, 11], [7, 12], [8, 12],
  ];
  for (const [px, py] of qPts) rect(q, px + 1, py + 1, 1, 1, BLACK);
  for (const [px, py] of qPts) rect(q, px, py, 1, 1, WHITE);

  // Used block
  const [used, u] = makeCanvas();
  rect(u, 0, 0, 16, 16, p.usedBase);
  rect(u, 0, 0, 16, 1, BLACK);
  rect(u, 0, 15, 16, 1, BLACK);
  rect(u, 0, 0, 1, 16, BLACK);
  rect(u, 15, 0, 1, 16, BLACK);
  rect(u, 1, 1, 14, 1, p.usedLight);
  rect(u, 1, 1, 1, 14, p.usedLight);
  rect(u, 1, 14, 14, 1, p.usedDark);
  rect(u, 14, 1, 1, 14, p.usedDark);
  for (const [rx, ry] of [[3, 3], [12, 3], [3, 12], [12, 12]]) rect(u, rx, ry, 1, 1, BLACK);

  // Pipe TL
  const [pipeTL, ptl] = makeCanvas();
  rect(ptl, 0, 0, 16, 15, p.pipeMid);
  rect(ptl, 0, 0, 16, 1, BLACK);
  rect(ptl, 0, 0, 1, 15, BLACK);
  rect(ptl, 1, 1, 2, 13, p.pipeLight);
  rect(ptl, 3, 1, 2, 13, p.pipeShine);
  rect(ptl, 5, 1, 2, 13, p.pipeLight);
  rect(ptl, 10, 1, 2, 13, p.pipeLight);
  rect(ptl, 1, 1, 15, 1, p.pipeShine);
  rect(ptl, 0, 14, 16, 1, BLACK);
  rect(ptl, 2, 15, 1, 1, BLACK);
  rect(ptl, 3, 15, 13, 1, p.pipeDark);

  // Pipe TR
  const [pipeTR, ptr] = makeCanvas();
  rect(ptr, 0, 0, 16, 15, p.pipeMid);
  rect(ptr, 0, 0, 16, 1, BLACK);
  rect(ptr, 15, 0, 1, 15, BLACK);
  rect(ptr, 6, 1, 6, 13, p.pipeDark);
  rect(ptr, 14, 1, 1, 13, p.pipeDark);
  rect(ptr, 0, 1, 15, 1, p.pipeLight);
  rect(ptr, 0, 14, 16, 1, BLACK);
  rect(ptr, 13, 15, 1, 1, BLACK);
  rect(ptr, 0, 15, 13, 1, p.pipeDark);

  // Pipe BL
  const [pipeBL, pbl] = makeCanvas();
  rect(pbl, 2, 0, 1, 16, BLACK);
  rect(pbl, 3, 0, 2, 16, p.pipeLight);
  rect(pbl, 5, 0, 2, 16, p.pipeShine);
  rect(pbl, 7, 0, 2, 16, p.pipeLight);
  rect(pbl, 9, 0, 7, 16, p.pipeMid);

  // Pipe BR
  const [pipeBR, pbr] = makeCanvas();
  rect(pbr, 0, 0, 6, 16, p.pipeMid);
  rect(pbr, 6, 0, 5, 16, p.pipeDark);
  rect(pbr, 11, 0, 2, 16, p.pipeMid);
  rect(pbr, 13, 0, 1, 16, BLACK);

  // 4-Frame Classic Spinning 8-Bit Gold Coin (rounded silhouette, specular gleam, embossed slot)
  function drawCoinFrame(phase: 0 | 1 | 2 | 3): HTMLCanvasElement {
    const [cv, cc] = makeCanvas();
    if (phase === 0) {
      // Full front face
      rect(cc, 5, 1, 6, 1, BLACK);
      rect(cc, 4, 2, 8, 1, BLACK);
      rect(cc, 3, 3, 10, 10, BLACK);
      rect(cc, 4, 13, 8, 1, BLACK);
      rect(cc, 5, 14, 6, 1, BLACK);
      // Rich gold body
      rect(cc, 5, 2, 6, 12, "#fccc00");
      rect(cc, 4, 3, 8, 10, "#fccc00");
      // Bright top-left specular rim
      rect(cc, 5, 2, 4, 1, "#fff8b8");
      rect(cc, 4, 3, 2, 7, "#fff8b8");
      // Deep warm right/bottom shade
      rect(cc, 10, 4, 2, 8, "#c87000");
      rect(cc, 6, 13, 5, 1, "#c87000");
      // Embossed center vertical glint
      rect(cc, 7, 4, 1, 8, "#b05c00");
      rect(cc, 8, 4, 1, 8, "#fff8b8");
    } else if (phase === 1 || phase === 3) {
      // 3/4 turn
      rect(cc, 6, 1, 4, 1, BLACK);
      rect(cc, 5, 2, 6, 12, BLACK);
      rect(cc, 6, 14, 4, 1, BLACK);
      rect(cc, 6, 2, 4, 12, "#fccc00");
      if (phase === 1) {
        rect(cc, 6, 2, 2, 10, "#fff8b8");
        rect(cc, 9, 3, 1, 10, "#c87000");
      } else {
        rect(cc, 6, 3, 1, 10, "#c87000");
        rect(cc, 8, 2, 2, 10, "#fff8b8");
      }
      rect(cc, 7, 4, 1, 8, "#b05c00");
    } else {
      // Edge-on gleaming vertical flash
      rect(cc, 6, 1, 4, 14, BLACK);
      rect(cc, 7, 2, 2, 12, "#fff8b8");
      rect(cc, 8, 4, 1, 8, "#fccc00");
    }
    return cv;
  }
  const coinFrames = [drawCoinFrame(0), drawCoinFrame(1), drawCoinFrame(2), drawCoinFrame(3)];
  const coin = coinFrames[0];

  // Lava (castle pits)
  const [lava, lv] = makeCanvas();
  rect(lv, 0, 3, 16, 13, "#d82800");
  for (let x = 0; x < 16; x++) {
    const crest = 2 + (x % 4 === 1 || x % 4 === 2 ? 1 : 0);
    rect(lv, x, crest, 1, 2, "#fcb820");
    rect(lv, x, crest + 2, 1, 2, "#f86000");
  }

  return { ground, stair, brick, question, used, pipeTL, pipeTR, pipeBL, pipeBR, coinFrames, coin, lava };
}

export interface CharacterSprites {
  giovanniIdle: HTMLCanvasElement;
  giovanniIdleBlink: HTMLCanvasElement;
  giovanniRun1: HTMLCanvasElement;
  giovanniRun2: HTMLCanvasElement;
  giovanniRun3: HTMLCanvasElement;
  giovanniSkid: HTMLCanvasElement;
  giovanniJump: HTMLCanvasElement;
  giovanniFall: HTMLCanvasElement;
  walkerA: HTMLCanvasElement;
  walkerB: HTMLCanvasElement;
  hopperCoil: HTMLCanvasElement;
  hopperJump: HTMLCanvasElement;
  hopperFall: HTMLCanvasElement;
  flyerUp: HTMLCanvasElement;
  flyerMid: HTMLCanvasElement;
  flyerDown: HTMLCanvasElement;
  swooperGlideA: HTMLCanvasElement;
  swooperGlideB: HTMLCanvasElement;
  swooperDive: HTMLCanvasElement;
  // 1985 6502 Hardware-Unified 24×16 Neural Super-Enemies + 8×8 Projectiles!
  mechaKingA: HTMLCanvasElement;
  mechaKingB: HTMLCanvasElement;
  mechaKingEnragedA: HTMLCanvasElement;
  mechaKingEnragedB: HTMLCanvasElement;
  stormWyvernUp: HTMLCanvasElement;
  stormWyvernDown: HTMLCanvasElement;
  stormWyvernEnragedUp: HTMLCanvasElement;
  stormWyvernEnragedDown: HTMLCanvasElement;
  emberOrbA: HTMLCanvasElement;
  emberOrbB: HTMLCanvasElement;
  lightningOrbA: HTMLCanvasElement;
  lightningOrbB: HTMLCanvasElement;
}

type GiovanniPose = "idle" | "blink" | "run1" | "run2" | "run3" | "skid" | "jump" | "fall";

/** 100% original GES-85 Pixel-Bot Giovanni (Option C: tangerine CRT helmet, twin gold antennae, cyan optics, thruster boots) & animated enemy sprites */
function buildCharacterSprites(): CharacterSprites {
  function drawGiovanni(pose: GiovanniPose): HTMLCanvasElement {
    const [c, ctx] = makeCanvas(20, 22);
    const bob = pose === "run2" ? -1 : pose === "skid" ? 1 : 0;

    const ORANGE = "#ff7300";
    const ORANGE_HI = "#ffaa33";
    const ORANGE_SH = "#c44400";
    const CREAM = "#fffaf0";
    const CREAM_SH = "#d8d0c0";
    const GOLD = "#ffd830";
    const GOLD_HI = "#fff6a8";
    const CYAN = "#3ef0ff";
    const CYAN_HI = "#d8feff";
    const JOINT = "#3c4252";

    // Twin gold antennae leaning outward atop the tangerine CRT helmet
    rect(ctx, 4, 1 + bob, 2, 2, BLACK);
    rect(ctx, 5, 2 + bob, 2, 2, BLACK);
    rect(ctx, 4, 1 + bob, 1, 1, GOLD_HI);
    rect(ctx, 5, 2 + bob, 1, 2, GOLD);
    rect(ctx, 14, 1 + bob, 2, 2, BLACK);
    rect(ctx, 13, 2 + bob, 2, 2, BLACK);
    rect(ctx, 15, 1 + bob, 1, 1, GOLD_HI);
    rect(ctx, 14, 2 + bob, 1, 2, GOLD);

    // Side cream ear-pod on back of helmet
    rect(ctx, 3, 5 + bob, 2, 4, BLACK);
    rect(ctx, 3, 6 + bob, 1, 2, CREAM);

    // Rounded tangerine-orange CRT-visor helmet (12x9)
    rect(ctx, 6, 2 + bob, 8, 1, BLACK);
    rect(ctx, 5, 3 + bob, 10, 1, BLACK);
    rect(ctx, 4, 4 + bob, 12, 6, BLACK);
    rect(ctx, 5, 10 + bob, 10, 1, BLACK);
    rect(ctx, 6, 3 + bob, 8, 1, ORANGE_HI);
    rect(ctx, 7, 3 + bob, 4, 1, GOLD_HI);
    rect(ctx, 5, 4 + bob, 10, 5, ORANGE);
    rect(ctx, 5, 9 + bob, 10, 1, ORANGE_SH);
    rect(ctx, 5, 4 + bob, 1, 5, ORANGE_HI);

    // Dark rounded CRT glass face-screen (facing right)
    rect(ctx, 7, 4 + bob, 8, 5, BLACK);
    rect(ctx, 8, 4 + bob, 6, 1, "#1c283b");

    // Expressive glowing cyan pixel eyes per pose
    if (pose === "blink") {
      // Happy pixel arcs ^ ^
      rect(ctx, 8, 6 + bob, 1, 1, CYAN);
      rect(ctx, 9, 5 + bob, 1, 1, CYAN_HI);
      rect(ctx, 10, 6 + bob, 1, 1, CYAN);
      rect(ctx, 12, 6 + bob, 1, 1, CYAN);
      rect(ctx, 13, 5 + bob, 1, 1, CYAN_HI);
      rect(ctx, 14, 6 + bob, 1, 1, CYAN);
    } else if (pose === "jump") {
      // Excited upward-shifted cyan optics
      rect(ctx, 8, 5 + bob, 2, 2, CYAN);
      rect(ctx, 8, 5 + bob, 1, 1, CYAN_HI);
      rect(ctx, 12, 5 + bob, 2, 2, CYAN);
      rect(ctx, 12, 5 + bob, 1, 1, CYAN_HI);
    } else if (pose === "skid") {
      // Wide alert cyan optics
      rect(ctx, 8, 5 + bob, 2, 3, CYAN);
      rect(ctx, 8, 5 + bob, 2, 1, CYAN_HI);
      rect(ctx, 12, 5 + bob, 2, 3, CYAN);
      rect(ctx, 12, 5 + bob, 2, 1, CYAN_HI);
    } else {
      // Standard cheerful cyan pixel optics
      rect(ctx, 8, 5 + bob, 2, 3, CYAN);
      rect(ctx, 8, 5 + bob, 1, 1, CYAN_HI);
      rect(ctx, 12, 5 + bob, 2, 3, CYAN);
      rect(ctx, 12, 5 + bob, 1, 1, CYAN_HI);
    }

    // Neck joint & modular cream/orange chest chassis with glowing cyan core
    rect(ctx, 8, 10 + bob, 4, 1, JOINT);
    rect(ctx, 5, 11 + bob, 10, 5, BLACK);
    rect(ctx, 6, 11 + bob, 8, 4, CREAM);
    rect(ctx, 6, 14 + bob, 8, 1, CREAM_SH);
    // Orange shoulder caps
    rect(ctx, 5, 11 + bob, 2, 2, ORANGE);
    rect(ctx, 13, 11 + bob, 2, 2, ORANGE);
    // Glowing cyan neural chest core
    rect(ctx, 9, 12 + bob, 3, 2, BLACK);
    rect(ctx, 9, 12 + bob, 3, 2, CYAN);
    rect(ctx, 10, 12 + bob, 1, 1, CYAN_HI);
    // Articulated waist pelvis
    rect(ctx, 7, 15 + bob, 6, 2, BLACK);
    rect(ctx, 8, 15 + bob, 4, 1, CREAM_SH);
    rect(ctx, 7, 16 + bob, 6, 1, JOINT);

    // Articulated arms & orange gauntlets per pose
    if (pose === "jump") {
      // Iconic Option C raised orange fist
      rect(ctx, 14, 9, 2, 3, JOINT);
      rect(ctx, 15, 6, 4, 4, BLACK);
      rect(ctx, 16, 7, 2, 2, ORANGE);
      rect(ctx, 16, 7, 2, 1, ORANGE_HI);
      // Trailing rear gauntlet
      rect(ctx, 2, 12, 3, 2, JOINT);
      rect(ctx, 1, 13, 3, 3, BLACK);
      rect(ctx, 2, 14, 2, 1, ORANGE);
    } else if (pose === "fall") {
      rect(ctx, 2, 11, 3, 2, JOINT);
      rect(ctx, 0, 10, 3, 3, BLACK);
      rect(ctx, 1, 11, 2, 1, ORANGE_HI);
      rect(ctx, 15, 11, 3, 2, JOINT);
      rect(ctx, 17, 10, 3, 3, BLACK);
      rect(ctx, 17, 11, 2, 1, ORANGE_HI);
    } else if (pose === "skid") {
      rect(ctx, 14, 11, 2, 2, JOINT);
      rect(ctx, 16, 10, 3, 3, BLACK);
      rect(ctx, 17, 11, 2, 1, ORANGE_HI);
      rect(ctx, 2, 13, 3, 2, JOINT);
      rect(ctx, 0, 14, 3, 3, BLACK);
      rect(ctx, 1, 15, 2, 1, ORANGE);
    } else if (pose === "run1") {
      rect(ctx, 14, 12, 2, 2, JOINT);
      rect(ctx, 16, 11, 3, 3, BLACK);
      rect(ctx, 16, 12, 2, 1, ORANGE_HI);
      rect(ctx, 2, 12, 3, 2, JOINT);
      rect(ctx, 1, 13, 3, 3, BLACK);
      rect(ctx, 2, 14, 1, 1, ORANGE);
    } else if (pose === "run2") {
      rect(ctx, 15, 10, 2, 2, JOINT);
      rect(ctx, 16, 9, 3, 3, BLACK);
      rect(ctx, 17, 10, 2, 1, ORANGE_HI);
      rect(ctx, 1, 11, 4, 2, JOINT);
      rect(ctx, 0, 11, 3, 3, BLACK);
      rect(ctx, 1, 12, 1, 1, ORANGE);
    } else if (pose === "run3") {
      rect(ctx, 13, 13, 2, 2, JOINT);
      rect(ctx, 14, 14, 3, 3, BLACK);
      rect(ctx, 15, 15, 1, 1, ORANGE);
      rect(ctx, 4, 13, 2, 2, JOINT);
      rect(ctx, 3, 14, 3, 3, BLACK);
      rect(ctx, 4, 15, 1, 1, ORANGE);
    } else {
      rect(ctx, 3, 12, 2, 2, JOINT);
      rect(ctx, 2, 13, 3, 4, BLACK);
      rect(ctx, 3, 14, 1, 2, ORANGE);
      rect(ctx, 15, 12, 2, 2, JOINT);
      rect(ctx, 15, 13, 3, 4, BLACK);
      rect(ctx, 16, 14, 1, 2, ORANGE);
    }

    // Articulated leg joints & orange thruster boots with cream toe caps
    const drawBoot = (x: number, y: number, w: number, spark = false) => {
      rect(ctx, x, y, w, 4, BLACK);
      rect(ctx, x + 1, y + 1, w - 2, 2, ORANGE);
      rect(ctx, x + 1, y + 1, w - 3, 1, ORANGE_HI);
      rect(ctx, x + w - 2, y + 2, 1, 1, CREAM);
      if (spark) {
        rect(ctx, x + 1, y + 4, 2, 2, GOLD);
        rect(ctx, x + 1, y + 4, 1, 1, GOLD_HI);
      }
    };

    if (pose === "idle" || pose === "blink") {
      rect(ctx, 6, 17, 2, 1, JOINT);
      rect(ctx, 12, 17, 2, 1, JOINT);
      drawBoot(4, 18, 5);
      drawBoot(11, 18, 5);
    } else if (pose === "run1") {
      rect(ctx, 5, 17, 2, 1, JOINT);
      rect(ctx, 13, 16, 2, 2, JOINT);
      drawBoot(3, 18, 5);
      drawBoot(13, 17, 5);
    } else if (pose === "run2") {
      rect(ctx, 3, 16, 3, 2, JOINT);
      rect(ctx, 14, 16, 3, 2, JOINT);
      drawBoot(1, 17, 5);
      drawBoot(14, 17, 5);
    } else if (pose === "run3") {
      rect(ctx, 8, 17, 4, 1, JOINT);
      drawBoot(6, 18, 5);
      drawBoot(10, 18, 5);
    } else if (pose === "skid") {
      rect(ctx, 5, 17, 2, 1, JOINT);
      rect(ctx, 13, 17, 2, 1, JOINT);
      drawBoot(3, 18, 5);
      drawBoot(13, 18, 6);
    } else if (pose === "jump") {
      // Thruster boots firing gold sparks mid-jump!
      rect(ctx, 5, 16, 2, 1, JOINT);
      rect(ctx, 12, 16, 2, 1, JOINT);
      drawBoot(3, 16, 5, true);
      drawBoot(11, 17, 5, true);
    } else {
      rect(ctx, 6, 17, 2, 1, JOINT);
      rect(ctx, 12, 17, 2, 1, JOINT);
      drawBoot(4, 18, 5);
      drawBoot(11, 18, 5);
    }
    return c;
  }

  function drawWalker(step: boolean): HTMLCanvasElement {
    const [c, ctx] = makeCanvas(16, 16);
    const tilt = step ? 0 : 1;
    // Original spiky plum beetle-walker with waddle bob & furrowed brows
    rect(ctx, 4 + tilt, 2, 2, 2, "#c77dff");
    rect(ctx, 10 - tilt, 2, 2, 2, "#c77dff");
    rect(ctx, 4, 3 + tilt, 8, 2, "#7b2cbf");
    rect(ctx, 2, 5 + tilt, 12, 6, "#9d4edd");
    rect(ctx, 3, 4 + tilt, 10, 1, "#c77dff");
    rect(ctx, 3, 6 + tilt, 4, 1, BLACK);
    rect(ctx, 9, 6 + tilt, 4, 1, BLACK);
    rect(ctx, 4, 7 + tilt, 3, 2, WHITE);
    rect(ctx, 9, 7 + tilt, 3, 2, WHITE);
    rect(ctx, step ? 4 : 5, 7 + tilt, 2, 2, BLACK);
    rect(ctx, step ? 9 : 10, 7 + tilt, 2, 2, BLACK);
    rect(ctx, 4, 11, 8, 2, "#f4d35e");
    if (step) {
      rect(ctx, 1, 13, 5, 3, BLACK);
      rect(ctx, 10, 12, 4, 3, BLACK);
    } else {
      rect(ctx, 2, 12, 4, 3, BLACK);
      rect(ctx, 10, 13, 5, 3, BLACK);
    }
    return c;
  }

  function drawHopper(pose: "coil" | "jump" | "fall"): HTMLCanvasElement {
    const [c, ctx] = makeCanvas(16, 16);
    const headY = pose === "coil" ? 4 : pose === "jump" ? 1 : 2;
    rect(ctx, 3, headY, 10, 7, "#e63946");
    rect(ctx, 4, headY + 1, 8, 2, "#ff758f");
    rect(ctx, 4, headY + 4, 3, 2, WHITE);
    rect(ctx, 9, headY + 4, 3, 2, WHITE);
    const pupilY = pose === "jump" ? headY + 3 : headY + 4;
    rect(ctx, 5, pupilY, 1, 2, BLACK);
    rect(ctx, 10, pupilY, 1, 2, BLACK);
    if (pose === "coil") {
      rect(ctx, 4, 11, 8, 2, "#ffd147");
      rect(ctx, 3, 13, 10, 1, "#a8dadc");
      rect(ctx, 4, 14, 8, 2, "#457b9d");
    } else if (pose === "jump") {
      rect(ctx, 6, 8, 4, 2, "#ffd147");
      rect(ctx, 5, 10, 6, 2, "#a8dadc");
      rect(ctx, 6, 12, 4, 2, "#ffd147");
      rect(ctx, 5, 14, 6, 2, "#457b9d");
    } else {
      rect(ctx, 5, 9, 6, 2, "#ffd147");
      rect(ctx, 4, 11, 8, 2, "#a8dadc");
      rect(ctx, 5, 13, 6, 2, "#457b9d");
    }
    return c;
  }

  function drawFlyer(wingPose: "up" | "mid" | "down"): HTMLCanvasElement {
    const [c, ctx] = makeCanvas(16, 16);
    if (wingPose === "up") {
      rect(ctx, 2, 0, 5, 5, WHITE);
      rect(ctx, 9, 0, 5, 5, WHITE);
      rect(ctx, 3, 1, 3, 3, "#a4d4fc");
      rect(ctx, 10, 1, 3, 3, "#a4d4fc");
    } else if (wingPose === "mid") {
      rect(ctx, 0, 4, 4, 4, WHITE);
      rect(ctx, 12, 4, 4, 4, WHITE);
      rect(ctx, 1, 5, 2, 2, "#a4d4fc");
      rect(ctx, 13, 5, 2, 2, "#a4d4fc");
    } else {
      rect(ctx, 1, 8, 4, 5, WHITE);
      rect(ctx, 11, 8, 4, 5, WHITE);
      rect(ctx, 2, 9, 2, 3, "#a4d4fc");
      rect(ctx, 12, 9, 2, 3, "#a4d4fc");
    }
    const bodyY = wingPose === "up" ? 5 : wingPose === "down" ? 4 : 5;
    rect(ctx, 3, bodyY, 10, 7, "#00b4d8");
    rect(ctx, 4, bodyY - 1, 8, 2, "#90e0ef");
    rect(ctx, 4, bodyY + 6, 8, 2, "#0077b6");
    rect(ctx, 4, bodyY + 2, 3, 2, WHITE);
    rect(ctx, 5, bodyY + 2, 1, 2, BLACK);
    rect(ctx, 2, bodyY + 3, 2, 2, "#ffd147");
    rect(ctx, 13, bodyY + 2, 2, 2, "#ffd147");
    return c;
  }

  function drawSwooper(pose: "glideA" | "glideB" | "dive"): HTMLCanvasElement {
    const [c, ctx] = makeCanvas(16, 16);
    if (pose === "dive") {
      rect(ctx, 2, 1, 3, 5, "#ff9f1c");
      rect(ctx, 11, 1, 3, 5, "#ff9f1c");
      rect(ctx, 3, 0, 2, 3, "#ffd166");
      rect(ctx, 11, 0, 2, 3, "#ffd166");
      rect(ctx, 4, 4, 8, 9, "#5a189a");
      rect(ctx, 5, 7, 2, 2, "#ff4d4d");
      rect(ctx, 9, 7, 2, 2, "#ff4d4d");
      rect(ctx, 6, 8, 1, 1, WHITE);
      rect(ctx, 10, 8, 1, 1, WHITE);
      rect(ctx, 6, 13, 4, 3, "#ff9f1c");
      return c;
    }
    const wingY = pose === "glideA" ? 2 : 5;
    rect(ctx, 0, wingY, 16, 3, "#ff9f1c");
    rect(ctx, 1, wingY - 1, 14, 2, "#ffd166");
    rect(ctx, 4, 5, 8, 7, "#5a189a");
    rect(ctx, 5, 6, 2, 2, "#ffef9f");
    rect(ctx, 9, 6, 2, 2, "#ffef9f");
    rect(ctx, 6, 7, 1, 1, BLACK);
    rect(ctx, 10, 7, 1, 1, BLACK);
    rect(ctx, 6, 12, 4, 2, "#ff9f1c");
    return c;
  }

  function drawPixelGrid(
    rows: readonly string[],
    palette: Record<string, string>
  ): HTMLCanvasElement {
    const h = rows.length;
    const w = rows[0].length;
    const [c, ctx] = makeCanvas(w, h);
    for (let y = 0; y < h; y++) {
      const row = rows[y];
      for (let x = 0; x < w; x++) {
        const col = palette[row[x]];
        if (col) rect(ctx, x, y, 1, 1, col);
      }
    }
    return c;
  }

  // Exact 1985 NES CHR-ROM 24×16 Super-Enemy pixel patterns (shared with 40 KB NROM & 136 KB UNROM!)
  const MECHA_KING_A = [
    ".....11....11....11.....",
    "....1331..1331..1331....",
    "....1323113223113231....",
    "...111222222222222111...",
    "..12222222333322222221..",
    ".1222222222222222222221.",
    "122211122222222221112221",
    "122131112222222211131221",
    "122133112211112211331221",
    ".1111112223333222111111.",
    "..12211111111111111221..",
    "..12213313313313311221..",
    "...111133333333331111...",
    "..1111111......111111...",
    ".1122221........122221..",
    ".111111..........11111..",
  ] as const;

  const MECHA_KING_B = [
    "........................",
    ".....11....11....11.....",
    "....1331..1331..1331....",
    "....1323113223113231....",
    "...111222222222222111...",
    "..12222222333322222221..",
    ".1222222222222222222221.",
    "122211122222222221112221",
    "122131112222222211131221",
    "122133112211112211331221",
    ".1111112223333222111111.",
    "..12211111111111111221..",
    "..12213313313313311221..",
    "....111111....1111111...",
    "....122221....1222211...",
    "....111111....1111111...",
  ] as const;

  const STORM_WYVERN_UP = [
    ".111................111.",
    "13321....11..11....12331",
    "132221..13211231..122231",
    ".122221.12222221.122221.",
    "..12222112222221122221..",
    "...122222231213222221...",
    "....1122223121322211....",
    ".....12222222222221.....",
    "....1222333333332221....",
    "...1221.13311331.1221...",
    "..1321...133331...1231..",
    "..111....112211....111..",
    "........11.11.11........",
    ".......131....131.......",
    ".......11......11.......",
    "........................",
  ] as const;

  const STORM_WYVERN_DN = [
    "........................",
    ".........11..11.........",
    "........13211231........",
    ".......1222222221.......",
    "......122312213221......",
    ".....12223122132221.....",
    "...112222222222222211...",
    "..12222233333333222221..",
    ".132221.13311331.122231.",
    "133221...133331...122331",
    "13221....112211....12231",
    ".121....11.11.11....121.",
    "..1....131....131....1..",
    ".......11......11.......",
    "........................",
    "........................",
  ] as const;

  const EMBER_A = ["..1111..", ".122321.", "12333321", "12332321", "12233321", "12222221", ".122221.", "..1111.."] as const;
  const EMBER_B = ["..1111..", ".122221.", "12233221", "12333321", "12323321", "12332221", ".123221.", "..1111.."] as const;
  const LIGHTNING_A = ["...111..", "..1331..", ".13321..", "1333331.", ".112331.", "..1331..", ".1321...", ".111...."] as const;
  const LIGHTNING_B = ["..111...", ".1331...", "1333331.", ".123321.", "..13331.", "...1331.", "..1321..", "..111..."] as const;

  const PAL_KING = { "1": BLACK, "2": "#e87810", "3": "#fce870" };
  const PAL_KING_RAGE = { "1": BLACK, "2": "#d82800", "3": "#fff0b0" };
  const PAL_WYVERN = { "1": BLACK, "2": "#00b840", "3": "#fce870" };
  const PAL_WYVERN_RAGE = { "1": BLACK, "2": "#ff6a00", "3": "#fff8c0" };
  const PAL_EMBER = { "1": BLACK, "2": "#ff5400", "3": "#fff078" };
  const PAL_LIGHTNING = { "1": BLACK, "2": "#58d8ff", "3": "#fff8b8" };

  return {
    giovanniIdle: drawGiovanni("idle"),
    giovanniIdleBlink: drawGiovanni("blink"),
    giovanniRun1: drawGiovanni("run1"),
    giovanniRun2: drawGiovanni("run2"),
    giovanniRun3: drawGiovanni("run3"),
    giovanniSkid: drawGiovanni("skid"),
    giovanniJump: drawGiovanni("jump"),
    giovanniFall: drawGiovanni("fall"),
    walkerA: drawWalker(true),
    walkerB: drawWalker(false),
    hopperCoil: drawHopper("coil"),
    hopperJump: drawHopper("jump"),
    hopperFall: drawHopper("fall"),
    flyerUp: drawFlyer("up"),
    flyerMid: drawFlyer("mid"),
    flyerDown: drawFlyer("down"),
    swooperGlideA: drawSwooper("glideA"),
    swooperGlideB: drawSwooper("glideB"),
    swooperDive: drawSwooper("dive"),
    mechaKingA: drawPixelGrid(MECHA_KING_A, PAL_KING),
    mechaKingB: drawPixelGrid(MECHA_KING_B, PAL_KING),
    mechaKingEnragedA: drawPixelGrid(MECHA_KING_A, PAL_KING_RAGE),
    mechaKingEnragedB: drawPixelGrid(MECHA_KING_B, PAL_KING_RAGE),
    stormWyvernUp: drawPixelGrid(STORM_WYVERN_UP, PAL_WYVERN),
    stormWyvernDown: drawPixelGrid(STORM_WYVERN_DN, PAL_WYVERN),
    stormWyvernEnragedUp: drawPixelGrid(STORM_WYVERN_UP, PAL_WYVERN_RAGE),
    stormWyvernEnragedDown: drawPixelGrid(STORM_WYVERN_DN, PAL_WYVERN_RAGE),
    emberOrbA: drawPixelGrid(EMBER_A, PAL_EMBER),
    emberOrbB: drawPixelGrid(EMBER_B, PAL_EMBER),
    lightningOrbA: drawPixelGrid(LIGHTNING_A, PAL_LIGHTNING),
    lightningOrbB: drawPixelGrid(LIGHTNING_B, PAL_LIGHTNING),
  };
}

export class SpriteBank {
  public readonly biomes: Record<BiomeName, BiomeAtlas>;
  public readonly chars: CharacterSprites;

  constructor() {
    this.biomes = {
      overworld: buildBiomeAtlas(BIOME_COLORS.overworld),
      underground: buildBiomeAtlas(BIOME_COLORS.underground),
      night: buildBiomeAtlas(BIOME_COLORS.night),
      castle: buildBiomeAtlas(BIOME_COLORS.castle),
    };
    this.chars = buildCharacterSprites();
  }

  getTileCanvas(biome: BiomeName, tileId: number, row: number, totalRows: number): HTMLCanvasElement | null {
    const a = this.biomes[biome];
    switch (tileId) {
      case Tile.Ground:
        return row < totalRows - 2 ? a.stair : a.ground;
      case Tile.Brick:
        return a.brick;
      case Tile.Question:
        return a.question;
      case Tile.Used:
        return a.used;
      case Tile.PipeTL:
        return a.pipeTL;
      case Tile.PipeTR:
        return a.pipeTR;
      case Tile.PipeBL:
        return a.pipeBL;
      case Tile.PipeBR:
        return a.pipeBR;
      case Tile.Coin:
        return a.coin;
      default:
        return null;
    }
  }
}
