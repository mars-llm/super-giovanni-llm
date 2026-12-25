// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Marsmensch <marsmensch+928334@users.noreply.github.com>
/**
 * Real-Time "Live AI Chunk Forge" Sneak-Peek Renderer with Spatial Context.
 * Visualizes each 14×32 chunk the exact moment the 98.4 KiB Micro-WASM Web Worker invents it,
 * with a phosphor scanline sweep AND a live bottom spatial strip showing where Giovanni is
 * relative to the newly forged chunk ("AHEAD IN XX TILES" -> "ENTERING NOW" -> "PASSED").
 */
import { CHUNK_W, GAMEPLAY_H, GeneratedChunk, Tile, TILE_PX } from "../ai/types";
import { BIOME_COLORS } from "./sprites";

const CELL = 5; // 5×5 px per tile -> 34 cols (2 seam + 32 new) = 170×70 tile map
const SEAM_COLS = 2;
const TOTAL_COLS = SEAM_COLS + CHUNK_W; // 34
const LOGICAL_W = TOTAL_COLS * CELL; // 170
const MAP_H = GAMEPLAY_H * CELL; // 70
const BAR_H = 12; // Bottom spatial orientation strip
const LOGICAL_H = MAP_H + BAR_H; // 82
const SWEEP_MS = 300;

export class LiveChunkSneakPeek {
  private ctx: CanvasRenderingContext2D;
  private latest: GeneratedChunk | null = null;
  private prevSeam: Uint8Array | null = null; // 14 * 2
  private revealStartMs = 0;
  private dirty = true;
  private lastTileCol = -1;
  private engineReady = false;

  constructor(private readonly canvas: HTMLCanvasElement) {
    // Native 170×82 1:1 pixel buffer (4× fewer pixels filled per redraw; CSS pixelated scales cleanly)
    this.canvas.width = LOGICAL_W;
    this.canvas.height = LOGICAL_H;
    const ctx = this.canvas.getContext("2d", { alpha: false });
    if (!ctx) throw new Error("Sneak-peek 2D context unavailable");
    this.ctx = ctx;
    this.ctx.imageSmoothingEnabled = false;
    this.drawIdle();
  }

  public setReady(ready: boolean): void {
    this.engineReady = ready;
    if (!this.latest) {
      this.dirty = true;
      this.drawIdle();
    }
  }

  public reset(alreadyReady = false): void {
    this.engineReady = alreadyReady;
    this.latest = null;
    this.prevSeam = null;
    this.revealStartMs = 0;
    this.lastTileCol = -1;
    this.dirty = true;
    this.drawIdle();
  }

  public pushChunk(chunk: GeneratedChunk, prevChunkTiles: Uint8Array): void {
    const seam = new Uint8Array(GAMEPLAY_H * SEAM_COLS);
    for (let r = 0; r < GAMEPLAY_H; r++) {
      seam[r * SEAM_COLS] = prevChunkTiles[r * CHUNK_W + (CHUNK_W - 2)];
      seam[r * SEAM_COLS + 1] = prevChunkTiles[r * CHUNK_W + (CHUNK_W - 1)];
    }
    this.latest = chunk;
    this.prevSeam = seam;
    this.revealStartMs = performance.now();
    this.dirty = true;
  }

  public update(nowMs: number, playerX: number, running: boolean): void {
    const playerCol = running ? Math.floor(playerX / TILE_PX) : 0;
    const colChanged = playerCol !== this.lastTileCol;
    if (!this.dirty && !colChanged) return;

    this.lastTileCol = playerCol;
    if (!this.latest || !this.prevSeam) {
      this.drawIdle();
      this.dirty = false;
      return;
    }

    const elapsed = nowMs - this.revealStartMs;
    const progress = Math.min(1, elapsed / SWEEP_MS);
    this.drawChunk(this.latest, this.prevSeam, progress, playerCol, running);

    if (progress >= 1) {
      this.dirty = false;
    }
  }

  private drawIdle(): void {
    const ctx = this.ctx;
    ctx.fillStyle = "#101418";
    ctx.fillRect(0, 0, LOGICAL_W, LOGICAL_H);
    ctx.fillStyle = "rgba(62, 240, 255, 0.14)";
    for (let y = 0; y < MAP_H; y += 5) {
      ctx.fillRect(0, y, LOGICAL_W, 1);
    }
    ctx.fillStyle = "#3ef0ff";
    ctx.font = "bold 7.5px monospace";
    ctx.textAlign = "center";
    ctx.fillText(
      this.engineReady ? "98.4 KiB MICRO-WASM READY" : "BOOTING 98.4 KiB MICRO-WASM...",
      LOGICAL_W / 2,
      MAP_H / 2 + 2
    );
    ctx.textAlign = "left";
  }

  private tileColor(biome: GeneratedChunk["biome"], tid: number): string {
    const p = BIOME_COLORS[biome];
    switch (tid) {
      case Tile.Ground:
        return p.groundBase;
      case Tile.Brick:
        return p.brickBase;
      case Tile.Question:
        return p.qGold;
      case Tile.Used:
        return p.usedBase;
      case Tile.PipeTL:
      case Tile.PipeTR:
        return p.pipeLight;
      case Tile.PipeBL:
      case Tile.PipeBR:
        return p.pipeMid;
      case Tile.Coin:
        return "#ffe64d";
      default:
        return p.sky;
    }
  }

  private drawChunk(
    chunk: GeneratedChunk,
    prevSeam: Uint8Array,
    progress: number,
    playerCol: number,
    running: boolean
  ): void {
    const ctx = this.ctx;
    const p = BIOME_COLORS[chunk.biome];
    const revealedCols = Math.ceil(progress * CHUNK_W);

    ctx.fillStyle = "#101318";
    ctx.fillRect(0, 0, LOGICAL_W, LOGICAL_H);

    // 1) Left 2 columns: prev_edge seam input
    for (let r = 0; r < GAMEPLAY_H; r++) {
      for (let sc = 0; sc < SEAM_COLS; sc++) {
        const tid = prevSeam[r * SEAM_COLS + sc];
        ctx.fillStyle = this.tileColor(chunk.biome, tid);
        ctx.fillRect(sc * CELL, r * CELL, CELL, CELL);
      }
    }
    ctx.fillStyle = "rgba(255, 216, 48, 0.14)";
    ctx.fillRect(0, 0, SEAM_COLS * CELL, MAP_H);
    ctx.fillStyle = "#ffd830";
    ctx.fillRect(SEAM_COLS * CELL - 1, 0, 1, MAP_H);

    // 2) Newly generated 32 columns (swept left-to-right in real time, tinted on Neural FX chunks!)
    const fxSky =
      chunk.neuralEvent.fx === "inferno"
        ? "#4c0e0c"
        : chunk.neuralEvent.fx === "storm"
        ? "#081844"
        : chunk.neuralEvent.fx === "twilight"
        ? "#220c48"
        : p.sky;
    for (let c = 0; c < revealedCols; c++) {
      const x = (SEAM_COLS + c) * CELL;
      ctx.fillStyle = fxSky;
      ctx.fillRect(x, 0, CELL, MAP_H);

      for (let r = 0; r < GAMEPLAY_H; r++) {
        const tid = chunk.tiles[r * CHUNK_W + c];
        if (tid === Tile.Sky) continue;
        ctx.fillStyle = this.tileColor(chunk.biome, tid);
        if (tid === Tile.Coin) {
          ctx.fillRect(x + 1, r * CELL + 1, CELL - 2, CELL - 2);
        } else {
          ctx.fillRect(x, r * CELL, CELL, CELL);
          if (tid === Tile.Question || tid === Tile.PipeTL || tid === Tile.PipeTR) {
            ctx.fillStyle = "rgba(255,255,255,0.35)";
            ctx.fillRect(x, r * CELL, CELL, 1);
          }
        }
      }
    }

    // 3) Enemy & Neural Super-Enemy spawn markers inside revealed region
    for (const e of chunk.enemies) {
      if (e.col >= revealedCols) continue;
      const ex = (SEAM_COLS + e.col) * CELL + 1;
      const ey = e.row * CELL + 1;
      ctx.fillStyle = e.kind === "walker" ? "#c77dff" : e.kind === "hopper" ? "#ff4d6d" : "#48cae4";
      ctx.fillRect(ex, ey, 3, 3);
    }
    const ev = chunk.neuralEvent;
    if (ev.bossKind && ev.bossCol !== undefined && ev.bossRow !== undefined && ev.bossCol < revealedCols) {
      const bx = (SEAM_COLS + ev.bossCol) * CELL;
      const by = ev.bossRow * CELL;
      ctx.fillStyle = "#101018";
      ctx.fillRect(bx - 1, by - 1, 9, 7);
      ctx.fillStyle = ev.bossKind === "mecha-king" ? "#fce870" : "#58f287";
      ctx.fillRect(bx, by, 7, 5);
      ctx.fillStyle = "#ff4d4d";
      ctx.fillRect(bx + 2, by + 1, 3, 2);
    }

    // 4) If Giovanni is currently inside THIS previewed chunk, show his live orange marker!
    const chunkStartCol = chunk.chunkIndex * CHUNK_W;
    const localPlayerCol = playerCol - chunkStartCol;
    if (running && localPlayerCol >= 0 && localPlayerCol < CHUNK_W) {
      const gx = (SEAM_COLS + localPlayerCol) * CELL;
      ctx.fillStyle = "#ff7300";
      ctx.fillRect(gx, 0, 2, MAP_H);
      ctx.fillStyle = "#3ef0ff";
      ctx.fillRect(gx, MAP_H - 12, 3, 5);
    }

    // 5) Unrevealed matrix area + glowing Option C cyan scanline head during sweep
    if (progress < 1) {
      const scanX = (SEAM_COLS + revealedCols) * CELL;
      ctx.fillStyle = "rgba(16, 16, 24, 0.92)";
      ctx.fillRect(scanX, 0, LOGICAL_W - scanX, MAP_H);
      ctx.fillStyle = "#3ef0ff";
      ctx.fillRect(scanX - 1, 0, 2, MAP_H);
      ctx.fillStyle = "rgba(62, 240, 255, 0.28)";
      ctx.fillRect(Math.max(SEAM_COLS * CELL, scanX - 8), 0, 7, MAP_H);
    }

    // 6) Crisp top badge inside monitor: Chunk # + Biome/Neural Boss Event + Inference ms
    ctx.fillStyle = "rgba(16, 16, 24, 0.90)";
    ctx.fillRect(SEAM_COLS * CELL + 2, 2, 146, 11);
    ctx.font = "bold 6.5px monospace";
    const isBossChunk = ev.fx !== "none" && ev.bossKind !== undefined;
    ctx.fillStyle = progress < 1 ? "#3ef0ff" : chunk.usedFallback ? "#ff7300" : isBossChunk ? "#ff7300" : "#ffd830";
    const bossTag = ev.bossKind === "mecha-king" ? "KING" : "WYVN";
    const statusTxt =
      progress < 1
        ? `SYNTH CHUNK #${chunk.chunkIndex}...`
        : chunk.usedFallback
        ? `#${chunk.chunkIndex} FALLBACK BRIDGE`
        : isBossChunk
        ? `#${chunk.chunkIndex} ${ev.fx.toUpperCase()}·${bossTag} ${chunk.inferMs.toFixed(1)}ms`
        : `#${chunk.chunkIndex} ${chunk.biome.toUpperCase()} · ${chunk.inferMs.toFixed(1)}ms ✓`;
    ctx.fillText(statusTxt, SEAM_COLS * CELL + 5, 10);

    // Tiny SEAM label bottom-left of map
    ctx.fillStyle = "rgba(16, 16, 24, 0.88)";
    ctx.fillRect(0, MAP_H - 9, 24, 9);
    ctx.fillStyle = "#ffd830";
    ctx.font = "bold 6px monospace";
    ctx.fillText("SEAM", 2, MAP_H - 2);

    // 7) Spatial Context Footer Strip: connects Giovanni's position to this upcoming chunk!
    ctx.fillStyle = "#101018";
    ctx.fillRect(0, MAP_H, LOGICAL_W, BAR_H);
    ctx.fillStyle = "#2b3040";
    ctx.fillRect(0, MAP_H, LOGICAL_W, 1);

    const tilesAhead = chunkStartCol - playerCol;
    const playerChunk = Math.max(0, Math.floor(playerCol / CHUNK_W));

    // Orange dot for Giovanni on the left
    ctx.fillStyle = "#ff7300";
    ctx.fillRect(4, MAP_H + 4, 4, 4);

    ctx.font = "bold 6.5px monospace";
    if (!running) {
      ctx.fillStyle = "#fffaf0";
      ctx.fillText(`READY AHEAD: CHUNK #${chunk.chunkIndex}`, 12, MAP_H + 9);
    } else if (tilesAhead > 0) {
      ctx.fillStyle = "#3ef0ff";
      ctx.fillText(`GIO #${playerChunk} ──▶ #${chunk.chunkIndex} IN ${tilesAhead} TILES`, 12, MAP_H + 9);
    } else if (tilesAhead > -CHUNK_W) {
      ctx.fillStyle = "#ffd830";
      ctx.fillText(`GIO NOW RUNNING IN CHUNK #${chunk.chunkIndex}`, 12, MAP_H + 9);
    } else {
      ctx.fillStyle = "#9aa2b2";
      ctx.fillText(`CHUNK #${chunk.chunkIndex} CLEARED ✓`, 12, MAP_H + 9);
    }
  }
}
