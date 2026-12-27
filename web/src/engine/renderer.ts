// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Marsmensch <marsmensch+928334@users.noreply.github.com>
/**
 * Crisp 2× Integer-Scaled HTML5 Canvas Renderer (480×224 logical -> 960×448 display)
 * with 4 Biome Backdrops, Arcade HUD, and Live AI Telemetry Overlay (toggleable with H).
 */
import { BiomeName, CHUNK_W, GAMEPLAY_H, NeuralFxKind, Tile, TILE_PX } from "../ai/types";
import { GameEngine } from "./physics";
import { BIOME_COLORS, SpriteBank } from "./sprites";
import { renderTitleScreen } from "./titleScreen";
import { ActiveChunk, WorldManager } from "./world";

const FX_SKY_COLORS: Record<Exclude<NeuralFxKind, "none">, string> = {
  inferno: "#4c0e0c",
  storm: "#081844",
  twilight: "#220c48",
};

const VIEW_W = 480; // 30 tiles wide (native 1:1 pixel art -> hardware GPU scaled via CSS pixelated)
const VIEW_H = GAMEPLAY_H * TILE_PX; // 224 px (14 tiles tall)
const CHUNK_PX_W = CHUNK_W * TILE_PX; // 512 px

interface ChunkLayerCache {
  canvas: HTMLCanvasElement;
  ctx: CanvasRenderingContext2D;
  chunk: ActiveChunk | null;
  version: number;
  biome: BiomeName;
  lastUsedTick: number;
}

export class GameRenderer {
  private ctx: CanvasRenderingContext2D;
  private sprites = new SpriteBank();
  private cloudSprites: Record<"overworld" | "night", HTMLCanvasElement[]>;
  private moonSprite: HTMLCanvasElement;
  // 4-canvas static ring pool (eliminates per-chunk canvas allocation & GC pauses!)
  private chunkPool: ChunkLayerCache[] = [];
  private renderTick = 0;
  public showAiHud = false;
  public reducedMotion = false;
  public fps = 60;
  public lastRenderMs = 0;

  constructor(private readonly canvas: HTMLCanvasElement) {
    // Native 480×224 1:1 pixel buffer (4× fewer pixels filled/frame; hardware nearest-neighbor scaled via CSS!)
    this.canvas.width = VIEW_W;
    this.canvas.height = VIEW_H;
    const ctx = this.canvas.getContext("2d", { alpha: false });
    if (!ctx) throw new Error("2D canvas context unavailable");
    this.ctx = ctx;
    this.ctx.imageSmoothingEnabled = false;
    for (let i = 0; i < 4; i++) {
      const c = document.createElement("canvas");
      c.width = CHUNK_PX_W;
      c.height = VIEW_H;
      const g = c.getContext("2d")!;
      g.imageSmoothingEnabled = false;
      this.chunkPool.push({ canvas: c, ctx: g, chunk: null, version: -1, biome: "overworld", lastUsedTick: 0 });
    }
    this.cloudSprites = {
      overworld: [
        this.makeCloudSprite(BIOME_COLORS.overworld.cloudShadow, 0),
        this.makeCloudSprite(BIOME_COLORS.overworld.cloudShadow, 1),
        this.makeCloudSprite(BIOME_COLORS.overworld.cloudShadow, 2),
      ],
      night: [
        this.makeCloudSprite(BIOME_COLORS.night.cloudShadow, 0),
        this.makeCloudSprite(BIOME_COLORS.night.cloudShadow, 1),
        this.makeCloudSprite(BIOME_COLORS.night.cloudShadow, 2),
      ],
    };
    this.moonSprite = this.makeCrescentMoonSprite();
  }

  private makeCrescentMoonSprite(): HTMLCanvasElement {
    const c = document.createElement("canvas");
    c.width = 24;
    c.height = 24;
    const g = c.getContext("2d")!;
    g.fillStyle = "#fcf0a8";
    g.beginPath();
    g.arc(12, 12, 10, 0, Math.PI * 2);
    g.fill();
    g.globalCompositeOperation = "destination-out";
    g.beginPath();
    g.arc(16, 10, 8, 0, Math.PI * 2);
    g.fill();
    g.globalCompositeOperation = "source-over";
    return c;
  }

  private getOrBakeChunkLayer(ch: ActiveChunk): HTMLCanvasElement {
    this.renderTick++;
    let entry: ChunkLayerCache | undefined;
    for (let i = 0; i < this.chunkPool.length; i++) {
      if (this.chunkPool[i].chunk === ch) {
        entry = this.chunkPool[i];
        break;
      }
    }
    if (!entry) {
      // Reuse least-recently-used pooled canvas slot (zero heap allocation!)
      entry = this.chunkPool[0];
      for (let i = 1; i < this.chunkPool.length; i++) {
        if (this.chunkPool[i].lastUsedTick < entry.lastUsedTick) entry = this.chunkPool[i];
      }
      entry.chunk = ch;
      entry.version = -1;
    }
    entry.lastUsedTick = this.renderTick;

    if (entry.version !== ch.staticVersion || entry.biome !== ch.biome) {
      const g = entry.ctx;
      g.clearRect(0, 0, CHUNK_PX_W, VIEW_H);
      const isCeilingBiome = ch.biome === "underground" || ch.biome === "castle";
      const ceilingBrick = this.sprites.biomes[ch.biome].brick;
      const castleLava = this.sprites.biomes.castle.lava;

      // Bake varied horizon props (bushes, grassy hills, picket fences) behind outdoor terrain
      if (!isCeilingBiome) {
        for (let localC = 2; localC < CHUNK_W - 4; localC += 6) {
          const h = ((ch.chunkIndex * 31 + localC * 17) >>> 0) % 7;
          const groundOk =
            ch.tiles[(GAMEPLAY_H - 2) * CHUNK_W + localC] === Tile.Ground &&
            ch.tiles[(GAMEPLAY_H - 2) * CHUNK_W + localC + 1] === Tile.Ground &&
            ch.tiles[(GAMEPLAY_H - 3) * CHUNK_W + localC] === Tile.Sky &&
            ch.tiles[(GAMEPLAY_H - 3) * CHUNK_W + localC + 1] === Tile.Sky;
          if (!groundOk) continue;
          const bx = localC * TILE_PX;
          const by = (GAMEPLAY_H - 2) * TILE_PX;
          if (h === 0 || h === 1) {
            // Rounded grassy hill
            g.fillStyle = ch.biome === "night" ? "#1e5e46" : "#2fa844";
            g.fillRect(bx + 2, by - 12, 28, 12);
            g.fillRect(bx + 6, by - 18, 20, 6);
            g.fillStyle = ch.biome === "night" ? "#2d8a62" : "#56d458";
            g.fillRect(bx + 8, by - 16, 8, 4);
          } else if (h === 2 || h === 3) {
            // 2-puff horizon bush
            g.fillStyle = ch.biome === "night" ? "#1d6a50" : "#34b848";
            g.fillRect(bx + 2, by - 8, 26, 8);
            g.fillRect(bx + 6, by - 12, 18, 4);
            g.fillStyle = ch.biome === "night" ? "#3ca078" : "#74e860";
            g.fillRect(bx + 8, by - 10, 6, 3);
          } else if (h === 4) {
            // Low wooden fence
            g.fillStyle = ch.biome === "night" ? "#6c6482" : "#c88642";
            g.fillRect(bx + 2, by - 9, 28, 2);
            g.fillRect(bx + 2, by - 4, 28, 2);
            for (let p = 0; p < 4; p++) g.fillRect(bx + 4 + p * 7, by - 12, 3, 12);
          }
        }
      }

      for (let localC = 0; localC < CHUNK_W; localC++) {
        const sx = localC * TILE_PX;
        if (isCeilingBiome && ch.tiles[localC] === Tile.Sky) {
          g.drawImage(ceilingBrick, 0, 12, TILE_PX, 4, sx, 0, TILE_PX, 4);
        }
        for (let r = 0; r < GAMEPLAY_H; r++) {
          const tid = ch.tiles[r * CHUNK_W + localC];
          if (tid === Tile.Coin) continue; // Coins animate dynamically
          const sy = r * TILE_PX;
          if (tid === Tile.Sky) {
            if (ch.biome === "castle" && r === GAMEPLAY_H - 1) {
              g.drawImage(castleLava, sx, sy);
            }
            continue;
          }
          const sprite = this.sprites.getTileCanvas(ch.biome, tid, r, GAMEPLAY_H);
          if (sprite) {
            g.drawImage(sprite, sx, sy);
            // Deterministic subtle brick/stone weathering accents for visual variety
            const vHash = ((ch.chunkIndex * 19 + localC * 13 + r * 7) >>> 0) & 7;
            if ((tid === Tile.Brick || tid === Tile.Ground) && vHash === 0) {
              g.fillStyle = "rgba(16, 16, 24, 0.24)";
              g.fillRect(sx + 3, sy + 5, 4, 2);
              g.fillRect(sx + 10, sy + 11, 3, 2);
            } else if (tid === Tile.Ground && r === GAMEPLAY_H - 2 && vHash === 1 && !isCeilingBiome) {
              g.fillStyle = ch.biome === "night" ? "#48b080" : "#7ae858";
              g.fillRect(sx + 2, sy, 3, 2);
              g.fillRect(sx + 11, sy, 2, 2);
            }
          }
        }
      }
      entry.version = ch.staticVersion;
      entry.biome = ch.biome;
    }

    return entry.canvas;
  }

  private makeCloudSprite(shadowColor: string, variant: 0 | 1 | 2): HTMLCanvasElement {
    const dims: Record<0 | 1 | 2, [number, number]> = { 0: [24, 11], 1: [34, 13], 2: [46, 14] };
    const [w, h] = dims[variant];
    const c = document.createElement("canvas");
    c.width = w;
    c.height = h;
    const g = c.getContext("2d")!;
    g.fillStyle = "#101018";
    g.fillRect(0, 4, w, h - 4);
    g.fillRect(5, 0, w - 10, h);
    if (variant === 2) g.fillRect(14, 0, 18, h);
    g.fillStyle = "#fcfcfc";
    g.fillRect(1, 5, w - 2, h - 6);
    g.fillRect(6, 1, w - 12, h - 2);
    g.fillStyle = shadowColor;
    g.fillRect(1, h - 3, w - 2, 2);
    return c;
  }

  public renderTitle(
    world: WorldManager,
    t: number,
    selectedOption: 0 | 1,
    highScore: number,
    bestChunk: number
  ): void {
    renderTitleScreen(this.ctx, this.sprites, world, t, selectedOption, highScore, bestChunk, this.reducedMotion);
  }

  public render(engine: GameEngine, alpha = 1): void {
    const ctx = this.ctx;
    const biome = engine.world.stats.currentBiome;
    const activeFx = engine.world.stats.currentFx;
    const theme = BIOME_COLORS[biome];
    const interpCamX = engine.prevCameraX + (engine.cameraX - engine.prevCameraX) * alpha;
    const camX = Math.round(interpCamX);
    // 1985 2C02-style vertical screen shake on Boss Seismic Stomp / Hit (disabled under reduced-motion)
    const shakeY = !this.reducedMotion && engine.shakeTimer > 0 ? Math.round(Math.sin(engine.elapsedSec * 72) * 2.6) : 0;

    ctx.save();
    if (shakeY !== 0) ctx.translate(0, shakeY);

    // 1) Per-chunk Sky Backdrop (with 1985 2C02-style Neural FX Atmosphere swaps!)
    ctx.fillStyle = activeFx !== "none" ? FX_SKY_COLORS[activeFx] : theme.sky;
    ctx.fillRect(0, -4, VIEW_W, VIEW_H + 8);

    const activeChunks = engine.world.chunks;
    for (let i = 0; i < activeChunks.length; i++) {
      const ch = activeChunks[i];
      const sx = ch.startCol * TILE_PX - camX;
      if (sx + CHUNK_PX_W < 0 || sx > VIEW_W) continue;
      const chunkSky = ch.neuralEvent.fx !== "none" ? FX_SKY_COLORS[ch.neuralEvent.fx] : BIOME_COLORS[ch.biome].sky;
      ctx.fillStyle = chunkSky;
      ctx.fillRect(sx, -4, CHUNK_PX_W, VIEW_H + 8);
    }

    this.drawBackdrop(ctx, biome, activeFx, camX, engine.elapsedSec);

    // 2) Blit Pre-Baked Static Chunk Layers (2 drawImage calls/frame instead of ~180!) + Dynamic Spinning Coins
    const coinPhaseBase = engine.elapsedSec * 7;
    const coinBobBase = engine.elapsedSec * 6;
    for (let i = 0; i < activeChunks.length; i++) {
      const ch = activeChunks[i];
      const chunkSx = ch.startCol * TILE_PX - camX;
      if (chunkSx + CHUNK_PX_W < 0 || chunkSx > VIEW_W) continue;

      ctx.drawImage(this.getOrBakeChunkLayer(ch), chunkSx, 0);

      // Draw only visible spinning coins in this chunk
      const cStart = Math.max(0, Math.floor(-chunkSx / TILE_PX));
      const cEnd = Math.min(CHUNK_W - 1, Math.ceil((VIEW_W - chunkSx) / TILE_PX));
      const coinFrames = this.sprites.biomes[ch.biome].coinFrames;
      const tiles = ch.tiles;
      for (let localC = cStart; localC <= cEnd; localC++) {
        const worldCol = ch.startCol + localC;
        const sx = chunkSx + localC * TILE_PX;
        for (let r = 0; r < GAMEPLAY_H; r++) {
          if (tiles[r * CHUNK_W + localC] === Tile.Coin) {
            const coinIdx = Math.floor(coinPhaseBase + worldCol * 0.4) & 3;
            const bob = Math.round(Math.sin(coinBobBase + worldCol) * 1.5);
            ctx.drawImage(coinFrames[coinIdx], sx, r * TILE_PX + bob);
          }
        }
      }

      // Subtle chunk seam marker when Live AI HUD is enabled
      if (this.showAiHud && ch.chunkIndex > 0 && chunkSx >= 0 && chunkSx < VIEW_W) {
        ctx.fillStyle = "rgba(248, 184, 0, 0.35)";
        ctx.fillRect(chunkSx, 18, 1, VIEW_H - 18);
        const labelY = chunkSx > VIEW_W - 245 ? 84 : 22;
        ctx.fillStyle = "rgba(16, 18, 28, 0.85)";
        ctx.fillRect(chunkSx + 2, labelY, 44, 11);
        ctx.fillStyle = "#ffe388";
        ctx.font = "bold 7px monospace";
        ctx.fillText(`CHUNK #${ch.chunkIndex}`, chunkSx + 4, labelY + 8);
      }
    }

    // 3) Enemies (expressive multi-frame animations + directional facing)
    const walkFrame = Math.floor(engine.elapsedSec * 7.5) % 2 === 0;
    const flapIdx = Math.floor(engine.elapsedSec * 11) % 4; // 0: up, 1: mid, 2: down, 3: mid
    const swoopFlap = Math.floor(engine.elapsedSec * 6.5) % 2 === 0;
    for (const e of engine.enemies) {
      if (!e.alive) continue;
      const ex = e.prevX + (e.x - e.prevX) * alpha;
      const ey = e.prevY + (e.y - e.prevY) * alpha;
      const sx = Math.round(ex - camX) - 1;
      if (sx < -20 || sx > VIEW_W + 20) continue;
      const sy = Math.round(ey) - 2;

      let spr: HTMLCanvasElement;
      if (e.kind === "walker") {
        spr = walkFrame ? this.sprites.chars.walkerA : this.sprites.chars.walkerB;
      } else if (e.kind === "hopper") {
        const nearRest = Math.abs(e.y - e.baseY) < 3 && Math.abs(e.vy) < 35;
        spr = nearRest
          ? this.sprites.chars.hopperCoil
          : e.vy < -35
          ? this.sprites.chars.hopperJump
          : this.sprites.chars.hopperFall;
      } else if (e.kind === "flyer") {
        spr =
          flapIdx === 0
            ? this.sprites.chars.flyerUp
            : flapIdx === 2
            ? this.sprites.chars.flyerDown
            : this.sprites.chars.flyerMid;
      } else {
        spr =
          e.vy > 25
            ? this.sprites.chars.swooperDive
            : swoopFlap
            ? this.sprites.chars.swooperGlideA
            : this.sprites.chars.swooperGlideB;
      }

      if (e.vx > 0 && (e.kind === "walker" || e.kind === "flyer")) {
        ctx.save();
        ctx.translate(sx + 16, sy);
        ctx.scale(-1, 1);
        ctx.drawImage(spr, 0, 0);
        ctx.restore();
      } else {
        ctx.drawImage(spr, sx, sy);
      }
    }

    // 3B) Neural-Driven 24×16 Super-Enemies (Mecha-King Shroom & Storm-Wyvern) + 8×8 Projectiles!
    const bossFrame = Math.floor(engine.elapsedSec * 7.5) % 2 === 0;
    const rageBlink = Math.floor(engine.elapsedSec * 14) % 2 === 0;
    let hudBossLabel = "";
    let hudBossHp = 0;
    for (const b of engine.bosses) {
      if (!b.alive) continue;
      const bx = b.prevX + (b.x - b.prevX) * alpha;
      const by = b.prevY + (b.y - b.prevY) * alpha;
      const sx = Math.round(bx - camX);
      if (sx < -32 || sx > VIEW_W + 32 || by > VIEW_H + 32) continue;
      hudBossLabel = b.kind === "mecha-king" ? "KING" : "WYVN";
      hudBossHp = b.hp;
      if (b.hitInv > 0 && Math.floor(b.hitInv * 26) % 2 === 0) continue;
      const enraged = b.hp === 1 && rageBlink;
      const spr =
        b.kind === "mecha-king"
          ? enraged
            ? bossFrame
              ? this.sprites.chars.mechaKingEnragedA
              : this.sprites.chars.mechaKingEnragedB
            : bossFrame
            ? this.sprites.chars.mechaKingA
            : this.sprites.chars.mechaKingB
          : enraged
          ? bossFrame
            ? this.sprites.chars.stormWyvernEnragedUp
            : this.sprites.chars.stormWyvernEnragedDown
          : bossFrame
          ? this.sprites.chars.stormWyvernUp
          : this.sprites.chars.stormWyvernDown;
      ctx.drawImage(spr, sx, Math.round(by));
      // Clear 280ms crackling charge telegraph before Storm-Wyvern fires lightning!
      if (b.telegraphTimer > 0 && b.kind === "storm-wyvern") {
        const pulse = Math.floor(engine.elapsedSec * 28) % 2 === 0;
        ctx.fillStyle = pulse ? "#ffffff" : "#fce870";
        ctx.fillRect(sx + 9, Math.round(by) + 12, 6, 4);
        ctx.fillStyle = "#58f2ff";
        ctx.fillRect(sx + 10, Math.round(by) + 13, 4, 2);
      }
      // Compact 2-HP pip bar right above the Super-Enemy crown/horns
      for (let hpIdx = 0; hpIdx < b.maxHp; hpIdx++) {
        ctx.fillStyle = "#101018";
        ctx.fillRect(sx + 5 + hpIdx * 8, Math.round(by) - 5, 6, 3);
        ctx.fillStyle = hpIdx < b.hp ? (b.hp === 1 ? "#ff4d4d" : "#fce870") : "#3c3f48";
        ctx.fillRect(sx + 6 + hpIdx * 8, Math.round(by) - 4, 4, 1);
      }
    }

    const projFrame = Math.floor(engine.elapsedSec * 12) % 2 === 0;
    for (const pr of engine.projectiles) {
      if (!pr.alive) continue;
      const px0 = Math.round(pr.prevX + (pr.x - pr.prevX) * alpha - camX);
      if (px0 < -12 || px0 > VIEW_W + 12) continue;
      const py0 = Math.round(pr.prevY + (pr.y - pr.prevY) * alpha);
      const spr =
        pr.kind === "ember"
          ? projFrame
            ? this.sprites.chars.emberOrbA
            : this.sprites.chars.emberOrbB
          : projFrame
          ? this.sprites.chars.lightningOrbA
          : this.sprites.chars.lightningOrbB;
      ctx.drawImage(spr, px0, py0);
    }

    // 3C) Original ?-Block Power-Ups (Power Core Shield & 1-UP Core)
    for (const it of engine.powerUps) {
      if (!it.alive) continue;
      const ix0 = Math.round(it.prevX + (it.x - it.prevX) * alpha - camX);
      const iy0 = Math.round(it.prevY + (it.y - it.prevY) * alpha);
      if (ix0 < -14 || ix0 > VIEW_W + 14) continue;
      const isOneUp = it.kind === "one_up";
      ctx.fillStyle = "#101018";
      ctx.fillRect(ix0 - 1, iy0 - 1, 12, 12);
      ctx.fillStyle = isOneUp ? "#3cd856" : "#ff7a18";
      ctx.fillRect(ix0, iy0, 10, 6);
      ctx.fillStyle = isOneUp ? "#fff0a6" : "#48e0ff";
      ctx.fillRect(ix0 + 2, iy0 + 1, 6, 4);
      ctx.fillStyle = "#f4efe0";
      ctx.fillRect(ix0 + 1, iy0 + 6, 8, 4);
    }

    // 4) Super Giovanni (20×22 dominant-orange hero with 4-beat stride, skid, jump/fall & idle blink)
    const p = engine.player;
    const ix = p.prevX + (p.x - p.prevX) * alpha;
    const iy = p.prevY + (p.y - p.prevY) * alpha;
    const px = Math.round(ix - camX) - 3;
    const py = Math.round(iy) - 2;
    if (engine.powerShield) {
      // Crisp Overcharge Shield aura ring
      ctx.strokeStyle = Math.floor(engine.elapsedSec * 10) % 2 === 0 ? "#48e0ff" : "#ffae42";
      ctx.lineWidth = 1;
      ctx.strokeRect(px + 1, py + 1, 18, 20);
    }
    let pSprite: HTMLCanvasElement;
    if (!p.onGround) {
      pSprite = p.vy < -25 ? this.sprites.chars.giovanniJump : this.sprites.chars.giovanniFall;
    } else if (p.skidding) {
      pSprite = this.sprites.chars.giovanniSkid;
    } else if (Math.abs(p.vx) > 12) {
      const cycle = Math.floor(p.animTime) % 4;
      pSprite =
        cycle === 0
          ? this.sprites.chars.giovanniRun1
          : cycle === 1
          ? this.sprites.chars.giovanniRun2
          : cycle === 2
          ? this.sprites.chars.giovanniRun3
          : this.sprites.chars.giovanniRun2;
    } else {
      const blink = engine.elapsedSec % 3.6 > 3.46;
      pSprite = blink ? this.sprites.chars.giovanniIdleBlink : this.sprites.chars.giovanniIdle;
    }

    ctx.save();
    if (p.facing === -1) {
      ctx.translate(px + 20, py);
      ctx.scale(-1, 1);
      ctx.drawImage(pSprite, 0, 0);
    } else {
      ctx.drawImage(pSprite, px, py);
    }
    ctx.restore();

    // 5) Particles + 2C02 Lightning Flash Overlay
    for (const pt of engine.particles) {
      ctx.fillStyle = pt.color;
      ctx.fillRect(Math.round(pt.x - camX), Math.round(pt.y), pt.size, pt.size);
    }

    if (!this.reducedMotion && engine.flashTimer > 0) {
      ctx.fillStyle = "rgba(255, 255, 255, 0.36)";
      ctx.fillRect(0, -4, VIEW_W, VIEW_H + 8);
    }

    ctx.restore();

    // 6) Classic Arcade Top HUD (steady during screen shake; shows live Neural BOSS HP on FX chunks!)
    ctx.fillStyle = "rgba(12, 14, 24, 0.78)";
    ctx.fillRect(0, 0, VIEW_W, 18);
    ctx.fillStyle = "#ffffff";
    ctx.font = "bold 8.5px monospace";
    ctx.fillText(`SCORE ${String(engine.score).padStart(6, "0")}`, 6, 12);
    ctx.fillStyle = "#fccc00";
    ctx.fillText(`C:${String(engine.coins).padStart(2, "0")} ${engine.lives}UP${engine.powerShield ? "*" : ""}`, 90, 12);
    ctx.fillStyle = "#8bb5ff";
    ctx.fillText(`${engine.distanceM}m`, 156, 12);
    ctx.fillStyle = "#ffe388";
    ctx.fillText(`CHK #${engine.currentChunk} (MAX #${engine.bestChunk})`, 198, 12);
    if (hudBossLabel) {
      ctx.fillStyle = hudBossHp === 1 ? "#ff6b4a" : "#fce870";
      ctx.fillText(`${hudBossLabel} ${hudBossHp}HP`, 322, 12);
    } else if (activeFx !== "none") {
      ctx.fillStyle = "#ffae42";
      ctx.fillText(`FX:${activeFx.toUpperCase()}`, 322, 12);
    } else {
      ctx.fillStyle = "#c8f88c";
      ctx.fillText(`${biome.toUpperCase()}`, 322, 12);
    }
    ctx.fillStyle = "#d0d8f0";
    ctx.fillText(`HI ${String(Math.max(engine.highScore, engine.score)).padStart(6, "0")}`, 404, 12);

    // 7) Live AI Telemetry HUD (toggle with H)
    if (this.showAiHud) {
      this.drawAiHud(ctx, engine);
    }
  }

  private drawBackdrop(
    ctx: CanvasRenderingContext2D,
    biome: BiomeName,
    activeFx: NeuralFxKind,
    camX: number,
    elapsedSec: number
  ): void {
    const isIndoor = biome === "underground" || biome === "castle";
    if (!isIndoor && (biome === "night" || activeFx === "twilight")) {
      // Twinkling parallax stars + transparent crescent moon sprite (no opaque sky cutout across seams!)
      ctx.fillStyle = "#f8f4b8";
      for (let i = 0; i < 18; i++) {
        const sx = ((i * 73 - Math.floor(camX * 0.12)) % VIEW_W + VIEW_W) % VIEW_W;
        const sy = 22 + ((i * 37) % 86);
        const tw = ((Math.floor(elapsedSec * 5) + i) & 3) === 0 ? 1 : 2;
        ctx.fillRect(sx, sy, tw, tw);
      }
      ctx.drawImage(this.moonSprite, VIEW_W - 56, 30);
    } else if (isIndoor && activeFx === "twilight") {
      // Indoor cavern twilight motes (no stars/moon inside subterranean tunnels or castles)
      ctx.fillStyle = "#c98eff";
      for (let i = 0; i < 12; i++) {
        const mx = ((i * 53 - Math.floor(camX * 0.2)) % VIEW_W + VIEW_W) % VIEW_W;
        const my = 26 + ((i * 29 + Math.floor(elapsedSec * 12)) % 140);
        ctx.fillRect(mx, my, 2, 2);
      }
    }

    if (biome === "overworld" || biome === "night") {
      // 3 distinct pre-rendered cloud sizes (small, medium, wide) at varied parallax speeds
      const clouds = this.cloudSprites[biome];
      for (let i = 0; i < 6; i++) {
        const variant = (i * 2 + (i >> 1)) % 3;
        const speed = variant === 0 ? 0.18 : variant === 1 ? 0.25 : 0.31;
        const cx = ((i * 98 - Math.floor(camX * speed)) % (VIEW_W + 72) + (VIEW_W + 72)) % (VIEW_W + 72) - 42;
        const cy = 22 + (i % 3) * 16;
        ctx.drawImage(clouds[variant], cx, cy);
      }
    }

    // Zero-allocation stateless 1985 2C02-inspired weather particles for active Neural FX chunks!
    if (activeFx === "inferno") {
      for (let i = 0; i < 14; i++) {
        const px = ((i * 41 + Math.floor(elapsedSec * 22) - Math.floor(camX * 0.35)) % VIEW_W + VIEW_W) % VIEW_W;
        const py = 22 + (((190 - Math.floor(elapsedSec * (34 + (i % 3) * 12)) + i * 29) % 165) + 165) % 165;
        ctx.fillStyle = (i & 1) === 0 ? "#fce870" : "#ff6a00";
        ctx.fillRect(px, py, 2, 2);
      }
    } else if (activeFx === "storm") {
      ctx.fillStyle = "#fce870";
      for (let i = 0; i < 14; i++) {
        const px = ((i * 43 - Math.floor(elapsedSec * 120) - Math.floor(camX * 0.4)) % VIEW_W + VIEW_W) % VIEW_W;
        const py = 20 + ((Math.floor(elapsedSec * 165) + i * 31) % 175);
        ctx.fillRect(px, py, 1, 3);
        ctx.fillRect(px - 1, py + 3, 1, 3);
      }
    }
  }

  private drawAiHud(ctx: CanvasRenderingContext2D, engine: GameEngine): void {
    const s = engine.world.stats;
    const x = VIEW_W - 208;
    const y = 22;
    const w = 202;
    const h = 68;

    ctx.fillStyle = "rgba(16, 16, 24, 0.92)";
    ctx.fillRect(x, y, w, h);
    ctx.strokeStyle = "#ff7300";
    ctx.lineWidth = 1;
    ctx.strokeRect(x + 0.5, y + 0.5, w - 1, h - 1);

    ctx.font = "bold 7.5px monospace";
    ctx.fillStyle = "#ffd830";
    const backendLabel = s.backend === "micro-wasm" ? "MICRO-WASM (6.9+91.5 KiB INT4)" : "FALLBACK";
    ctx.fillText(`AI: ${backendLabel}`, x + 6, y + 11);

    ctx.fillStyle = "#f8f8f6";
    const fbSuffix = s.fallbackCount > 0 ? ` | FB:${s.fallbackCount}` : "";
    ctx.fillText(
      `CHK: ${s.chunksGenerated} | RAM: ${s.activeChunks} | DIFF: ${s.currentDifficulty.toFixed(2)}${fbSuffix}`,
      x + 6,
      y + 22
    );
    ctx.fillStyle = "#88e858";
    ctx.fillText(
      `INFER: ${s.lastInferMs.toFixed(2)}ms (avg ${s.avgInferMs.toFixed(2)} / p95 ${s.p95InferMs.toFixed(2)})`,
      x + 6,
      y + 33
    );
    ctx.fillStyle = "#ffe388";
    ctx.fillText(
      `VALID: ${s.lastValidateMs.toFixed(1)}ms | REND: ${this.lastRenderMs.toFixed(1)}ms | FPS: ${Math.round(this.fps)}`,
      x + 6,
      y + 44
    );
    ctx.fillStyle = "#8fd4ff";
    ctx.fillText(
      `NN: FC0 ${s.lastFc0Energy} · MGN ${s.lastAvgMargin.toFixed(1)} · FX ${s.currentFx.toUpperCase()}`,
      x + 6,
      y + 55
    );
    ctx.fillStyle = engine.autoRunner ? "#3ef0ff" : "#a8aab2";
    ctx.fillText(
      `AUTO-RUN: ${engine.autoRunner ? "ON" : "OFF"} | BOSS KO: ${engine.bossesDefeated}`,
      x + 6,
      y + 65
    );
  }
}
