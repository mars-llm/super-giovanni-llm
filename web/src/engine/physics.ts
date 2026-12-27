// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Marsmensch <marsmensch+928334@users.noreply.github.com>
/**
 * 60-Hz Fixed-Timestep Platformer Physics, Entities, Collisions, and Built-in Auto-Runner AI.
 */
import {
  BossKind,
  CHUNK_W,
  EnemyKind,
  EnemySpawn,
  GAMEPLAY_H,
  NeuralEvent,
  Tile,
  TILE_PX,
} from "../ai/types";
import { RetroAudio } from "../audio";
import { WorldManager } from "./world";

export interface InputState {
  left: boolean;
  right: boolean;
  jump: boolean;
  sprint: boolean;
}

export interface Player {
  x: number;
  y: number;
  prevX: number;
  prevY: number;
  w: number;
  h: number;
  vx: number;
  vy: number;
  facing: 1 | -1;
  onGround: boolean;
  skidding: boolean;
  coyoteTimer: number;
  jumpBuffer: number;
  animTime: number;
  alive: boolean;
}

export interface Enemy {
  id: number;
  kind: EnemyKind;
  x: number;
  y: number;
  prevX: number;
  prevY: number;
  w: number;
  h: number;
  vx: number;
  vy: number;
  baseY: number;
  phase: number;
  alive: boolean;
}

export interface SuperEnemy {
  id: number;
  kind: BossKind;
  x: number;
  y: number;
  spawnX: number;
  prevX: number;
  prevY: number;
  w: number;
  h: number;
  vx: number;
  vy: number;
  baseY: number;
  phase: number;
  hp: number;
  maxHp: number;
  hitInv: number;
  abilityTimer: number;
  abilityCd: number;
  telegraphTimer: number;
  speedScale: number;
  diveScale: number;
  alive: boolean;
}

export interface BossProjectile {
  kind: "ember" | "lightning";
  x: number;
  y: number;
  prevX: number;
  prevY: number;
  vx: number;
  vy: number;
  life: number;
  alive: boolean;
}

export interface Particle {
  x: number;
  y: number;
  vx: number;
  vy: number;
  life: number;
  maxLife: number;
  color: string;
  size: number;
  kind: "brick" | "coin" | "spark";
}

export interface PowerUp {
  kind: "power_core" | "one_up";
  x: number;
  y: number;
  prevX: number;
  prevY: number;
  vx: number;
  vy: number;
  alive: boolean;
}

export class GameEngine {
  public player: Player;
  public enemies: Enemy[] = [];
  public bosses: SuperEnemy[] = [];
  public projectiles: BossProjectile[] = [];
  public particles: Particle[] = [];
  public powerUps: PowerUp[] = [];
  public cameraX = 0;
  public prevCameraX = 0;

  public score = 0;
  public coins = 0;
  public lives = 3;
  public powerShield = false;
  public stomps = 0;
  public bossesDefeated = 0;
  public shakeTimer = 0;
  public flashTimer = 0;
  public distanceM = 0;
  public currentChunk = 0;
  public maxChunk = 0;
  public bestChunk = 0;
  public highScore = 0;
  public autoRunner = false;
  public autoRecoveries = 0;
  public fallFreeChunks = 0;
  public running = false;
  public paused = false;
  public gameOver = false;
  public elapsedSec = 0;
  private qBlockHits = 0;

  private nextEnemyId = 1;
  private prevJumpHeld = false;
  private stuckTimer = 0;
  private backupTimer = 0;
  private lastProgressX = 0;
  private noProgressTimer = 0;
  private lastRecoveryChunk = 0;
  private stormFlashCd = 2.4;
  private playerInvTimer = 0;
  private canCutJump = false;
  private usedAutoRunnerThisRun = false;

  constructor(
    public readonly world: WorldManager,
    private readonly audio: RetroAudio
  ) {
    this.highScore = this.safeGetStorageInt("giovanni_highscore");
    this.bestChunk = this.safeGetStorageInt("giovanni_best_chunk");
    this.player = this.makeInitialPlayer();

    this.world.onEnemiesSpawned = (startCol: number, spawns: EnemySpawn[]) => {
      for (const sp of spawns) {
        // Center Pipe-Hoppers cleanly on the 2-wide pipe top
        const xOffset = sp.kind === "hopper" ? TILE_PX * 0.5 : 0;
        const x = (startCol + sp.col) * TILE_PX + xOffset;
        const y = sp.row * TILE_PX;
        const vx = sp.kind === "walker" ? -38 : sp.kind === "flyer" ? -48 : 0;
        this.enemies.push({
          id: this.nextEnemyId++,
          kind: sp.kind,
          x,
          y,
          prevX: x,
          prevY: y,
          w: sp.kind === "hopper" ? 12 : 14,
          h: sp.kind === "hopper" ? 12 : 14,
          vx,
          vy: 0,
          baseY: y,
          phase: Math.random() * Math.PI * 2,
          alive: true,
        });
      }
    };

    this.world.onBossSpawned = (startCol: number, ev: NeuralEvent) => {
      if (!ev.bossKind || ev.bossCol === undefined || ev.bossRow === undefined) return;
      const x = (startCol + ev.bossCol) * TILE_PX;
      const y = ev.bossRow * TILE_PX;
      this.bosses.push({
        id: this.nextEnemyId++,
        kind: ev.bossKind,
        x,
        y,
        spawnX: x,
        prevX: x,
        prevY: y,
        w: 24,
        h: 16,
        vx: (ev.bossKind === "mecha-king" ? -42 : -46) * ev.speedScale,
        vy: 0,
        baseY: y,
        phase: 0,
        hp: 2,
        maxHp: 2,
        hitInv: 0,
        abilityTimer: ev.abilityCd * 0.65,
        abilityCd: ev.abilityCd,
        telegraphTimer: 0,
        speedScale: ev.speedScale,
        diveScale: ev.diveScale,
        alive: true,
      });
    };
  }

  private makeInitialPlayer(): Player {
    const startX = 3 * TILE_PX;
    const startY = (GAMEPLAY_H - 2) * TILE_PX - 20;
    return {
      x: startX,
      y: startY,
      prevX: startX,
      prevY: startY,
      w: 14,
      h: 20,
      vx: 0,
      vy: 0,
      facing: 1,
      onGround: false,
      skidding: false,
      coyoteTimer: 0,
      jumpBuffer: 0,
      animTime: 0,
      alive: true,
    };
  }

  public startNewRun(): void {
    this.enemies = [];
    this.bosses = [];
    this.projectiles = [];
    this.particles = [];
    this.powerUps = [];
    this.world.reset();
    this.player = this.makeInitialPlayer();
    this.cameraX = 0;
    this.prevCameraX = 0;
    this.score = 0;
    this.coins = 0;
    this.lives = 3;
    this.powerShield = false;
    this.qBlockHits = 0;
    this.stomps = 0;
    this.bossesDefeated = 0;
    this.shakeTimer = 0;
    this.flashTimer = 0;
    this.stormFlashCd = 2.4;
    this.playerInvTimer = 0;
    this.distanceM = 0;
    this.currentChunk = 0;
    this.maxChunk = 0;
    this.autoRecoveries = 0;
    this.fallFreeChunks = 0;
    this.lastRecoveryChunk = 0;
    this.elapsedSec = 0;
    this.stuckTimer = 0;
    this.backupTimer = 0;
    this.lastProgressX = 3 * TILE_PX;
    this.noProgressTimer = 0;
    this.running = true;
    this.paused = false;
    this.gameOver = false;
    this.prevJumpHeld = false;
    this.canCutJump = false;
    this.usedAutoRunnerThisRun = this.autoRunner;
  }

  public get usedAutoRunner(): boolean {
    return this.usedAutoRunnerThisRun;
  }

  private hasGroundAt(col: number): boolean {
    return (
      this.world.isSolid(col, GAMEPLAY_H - 2) ||
      this.world.isSolid(col, GAMEPLAY_H - 1) ||
      this.world.isSolid(col, GAMEPLAY_H - 3)
    );
  }

  /** Kinematic lookahead Auto-Runner: predicts landing column + mid-air pit steering to prevent pit falls! */
  private computeAutoInput(): InputState {
    const p = this.player;
    const col = Math.floor((p.x + p.w * 0.5) / TILE_PX);
    const footRow = Math.floor((p.y + p.h + 1) / TILE_PX);

    if (this.backupTimer > 0) {
      if (!this.hasGroundAt(col - 1)) {
        this.backupTimer = 0;
      } else {
        return { left: true, right: false, jump: false, sprint: false };
      }
    }

    // Immediate pit detection (jump cleanly at the pit lip!)
    const pitAtNext = !this.hasGroundAt(col + 1);
    const pitAtTwo = !this.hasGroundAt(col + 2);

    // Predict full-jump landing column: T_air = 2*365/900 = 0.81s
    const projSpeed = Math.max(125, Math.abs(p.vx));
    const landingCol = Math.floor((p.x + projSpeed * 0.72) / TILE_PX);
    // Strict landing check: treat ANY pit column around the predicted touch-down as unsafe
    const landingIsPit = !this.hasGroundAt(landingCol) || !this.hasGroundAt(landingCol - 1);

    // Mid-air pit-avoidance steering:
    // If descending right above a safe takeoff ledge directly before a pit, ease off sprint so we don't overshoot into the hole;
    // if descending directly over a pit, keep full sprint right to reach the far landing edge!
    if (!p.onGround) {
      const overPit = !this.hasGroundAt(col);
      const pitRightAhead = this.hasGroundAt(col) && !this.hasGroundAt(col + 1);
      if (p.vy > 40 && pitRightAhead && p.vx > 90) {
        return { left: false, right: false, jump: false, sprint: false };
      }
      return { left: false, right: true, jump: p.vy < 0 || overPit, sprint: true };
    }

    // Wall/pipe/stair ahead (1..3 tiles)
    const wallAhead =
      this.world.isSolid(col + 1, footRow - 1) ||
      this.world.isSolid(col + 1, footRow - 2) ||
      this.world.isSolid(col + 2, footRow - 1) ||
      this.world.isSolid(col + 2, footRow - 2) ||
      this.world.isSolid(col + 3, footRow - 1);

    // Nearby ground/low-air enemy, Super-Enemy, or incoming Boss projectile ahead
    let enemyAhead = false;
    for (const e of this.enemies) {
      if (!e.alive) continue;
      const dx = e.x - p.x;
      if (dx > 2 && dx < 46 && Math.abs(e.y - p.y) < 26) {
        enemyAhead = true;
        break;
      }
    }
    if (!enemyAhead) {
      for (const b of this.bosses) {
        if (!b.alive) continue;
        const dx = b.x - p.x;
        if (dx > 2 && dx < 58 && Math.abs(b.y - p.y) < 34) {
          enemyAhead = true;
          break;
        }
      }
    }
    if (!enemyAhead) {
      for (const pr of this.projectiles) {
        if (!pr.alive) continue;
        const dx = pr.x - p.x;
        if (dx > -4 && dx < 44 && Math.abs(pr.y - p.y) < 30) {
          enemyAhead = true;
          break;
        }
      }
    }

    // Always jump at a pit lip; only jump early for enemies/walls if landing zone is solid!
    const safeEarlyJump = (wallAhead || enemyAhead) && !landingIsPit;
    const safeTwoAheadJump = pitAtTwo && p.vx > 142 && this.hasGroundAt(col + 5);
    const wantJump = p.onGround && (pitAtNext || safeTwoAheadJump || safeEarlyJump);

    return { left: false, right: true, jump: wantJump, sprint: true };
  }

  private safeGetStorageInt(key: string): number {
    try {
      return Number(localStorage.getItem(key) ?? "0") || 0;
    } catch {
      return 0;
    }
  }

  private safeSetStorage(key: string, value: string): void {
    try {
      localStorage.setItem(key, value);
    } catch {
      // Storage restricted (e.g. private mode / sandboxed iframe) — keep in-memory score safely
    }
  }

  public collapseInterpolation(): void {
    this.player.prevX = this.player.x;
    this.player.prevY = this.player.y;
    this.prevCameraX = this.cameraX;
    for (let i = 0; i < this.enemies.length; i++) {
      this.enemies[i].prevX = this.enemies[i].x;
      this.enemies[i].prevY = this.enemies[i].y;
    }
    for (let i = 0; i < this.bosses.length; i++) {
      this.bosses[i].prevX = this.bosses[i].x;
      this.bosses[i].prevY = this.bosses[i].y;
    }
    for (let i = 0; i < this.projectiles.length; i++) {
      this.projectiles[i].prevX = this.projectiles[i].x;
      this.projectiles[i].prevY = this.projectiles[i].y;
    }
  }

  public togglePause(): boolean {
    if (!this.running || this.gameOver) return false;
    this.paused = !this.paused;
    if (!this.paused) {
      this.collapseInterpolation();
    }
    this.audio.pause(this.paused);
    return this.paused;
  }

  public step(dt: number, rawInput: InputState): void {
    if (!this.running || this.paused || this.gameOver) return;
    this.elapsedSec += dt;

    // Snapshot previous positions for silky-smooth >60Hz (120Hz/144Hz/ProMotion) render interpolation
    const p = this.player;
    p.prevX = p.x;
    p.prevY = p.y;
    this.prevCameraX = this.cameraX;
    for (let i = 0; i < this.enemies.length; i++) {
      const e = this.enemies[i];
      e.prevX = e.x;
      e.prevY = e.y;
    }
    for (let i = 0; i < this.bosses.length; i++) {
      const b = this.bosses[i];
      b.prevX = b.x;
      b.prevY = b.y;
    }
    for (let i = 0; i < this.projectiles.length; i++) {
      const pr = this.projectiles[i];
      pr.prevX = pr.x;
      pr.prevY = pr.y;
    }
    if (this.shakeTimer > 0) this.shakeTimer = Math.max(0, this.shakeTimer - dt);
    if (this.flashTimer > 0) this.flashTimer = Math.max(0, this.flashTimer - dt);
    if (this.playerInvTimer > 0) this.playerInvTimer = Math.max(0, this.playerInvTimer - dt);

    if (this.autoRunner) this.usedAutoRunnerThisRun = true;
    const input = this.autoRunner ? this.computeAutoInput() : rawInput;

    // Horizontal movement
    const maxSpeed = input.sprint ? 165 : 122;
    const accel = p.onGround ? 980 : 620;
    const friction = p.onGround ? 900 : 120;

    if (input.right && !input.left) {
      p.skidding = p.onGround && p.vx < -55;
      p.vx = Math.min(maxSpeed, p.vx + accel * dt);
      p.facing = 1;
    } else if (input.left && !input.right) {
      p.skidding = p.onGround && p.vx > 55;
      p.vx = Math.max(-maxSpeed, p.vx - accel * dt);
      p.facing = -1;
    } else {
      p.skidding = false;
      if (Math.abs(p.vx) <= friction * dt) p.vx = 0;
      else p.vx -= Math.sign(p.vx) * friction * dt;
    }

    // Coyote-time (0.10s / 6 frames) & jump-buffer (0.11s) to prevent unfair pit-lip deaths
    if (p.onGround) p.coyoteTimer = 0.1;
    else p.coyoteTimer = Math.max(0, p.coyoteTimer - dt);

    const jumpJustPressed = input.jump && !this.prevJumpHeld;
    this.prevJumpHeld = input.jump;
    if (jumpJustPressed) p.jumpBuffer = 0.11;
    else p.jumpBuffer = Math.max(0, p.jumpBuffer - dt);

    if (p.jumpBuffer > 0 && p.coyoteTimer > 0) {
      // v0 = -365, g = 900 -> 60-Hz peak = 71.0 px (4.44 tiles; continuous 74.0 px) — clears 4-tile pipes cleanly!
      p.vy = -365;
      p.onGround = false;
      p.skidding = false;
      p.coyoteTimer = 0;
      p.jumpBuffer = 0;
      this.canCutJump = true;
      this.spawnDust(p.x + p.w * 0.5, p.y + p.h, 3);
      this.audio.jump();
    }

    // Variable jump height applies ONLY to player-initiated jumps (never crushes enemy/boss stomp bounces!)
    if (p.vy >= 0 || p.onGround) {
      this.canCutJump = false;
    } else if (this.canCutJump && !input.jump && p.vy < -140) {
      p.vy *= 0.62;
    }

    // Gravity
    p.vy = Math.min(480, p.vy + 900 * dt);

    // Move & resolve X
    p.x += p.vx * dt;
    // Prevent running backwards off left camera edge OR past generated frontier
    if (p.x < this.cameraX + 4) {
      p.x = this.cameraX + 4;
      p.vx = Math.max(0, p.vx);
    }
    const maxFrontierX = this.world.getMaxSafeWorldX() - p.w;
    if (p.x > maxFrontierX) {
      p.x = maxFrontierX;
      p.vx = Math.min(0, p.vx);
    }
    this.resolveHorizontal(p);

    // Move & resolve Y (with subtle landing dust puff)
    const wasOnGround = p.onGround;
    const preLandVy = p.vy;
    p.y += p.vy * dt;
    p.onGround = false;
    this.resolveVertical(p);
    if (!wasOnGround && p.onGround && preLandVy > 130) {
      this.spawnDust(p.x + p.w * 0.5, p.y + p.h, 3);
    }

    // Collect overlapping coins
    this.collectCoins(p);

    // Speed-proportional 4-beat NES stride animation timer
    if (Math.abs(p.vx) > 12 && p.onGround) p.animTime += dt * (4.5 + Math.abs(p.vx) * 0.055);
    else p.animTime = 0;

    // Camera smoothly follows Giovanni forward (classic one-way Mario scroll)
    const targetCam = Math.max(this.cameraX, p.x - 145);
    this.cameraX += (targetCam - this.cameraX) * Math.min(1, dt * 10);

    // Distance, currentChunk, maxChunk, bestChunk & score tracking
    const newDist = Math.max(this.distanceM, Math.floor(p.x / TILE_PX) - 3);
    if (newDist > this.distanceM) {
      this.score += (newDist - this.distanceM) * 10;
      this.distanceM = newDist;
    }
    this.currentChunk = Math.max(0, Math.floor(p.x / (CHUNK_W * TILE_PX)));
    if (this.currentChunk > this.maxChunk) {
      this.maxChunk = this.currentChunk;
      this.fallFreeChunks = Math.max(0, this.maxChunk - this.lastRecoveryChunk);
      if (!this.usedAutoRunnerThisRun && this.maxChunk > this.bestChunk) {
        this.bestChunk = this.maxChunk;
        this.safeSetStorage("giovanni_best_chunk", String(this.bestChunk));
      }
    }

    if (this.backupTimer > 0) this.backupTimer = Math.max(0, this.backupTimer - dt);

    if (Math.abs(p.vx) < 8 && p.onGround) {
      this.stuckTimer += dt;
      if (this.autoRunner && this.stuckTimer > 0.28 && this.backupTimer === 0) {
        // Step back briefly to get a clean running start over the obstacle
        this.backupTimer = 0.26;
        this.stuckTimer = 0;
      }
    } else {
      this.stuckTimer = 0;
    }

    // Track horizontal progress in Auto-Runner (anti-freeze safety net)
    if (p.x > this.lastProgressX + 6) {
      this.lastProgressX = p.x;
      this.noProgressTimer = 0;
    } else if (this.autoRunner) {
      this.noProgressTimer += dt;
      if (this.noProgressTimer > 2.2) {
        this.autoRecoveries++;
        this.noProgressTimer = 0;
        p.y = Math.max(2 * TILE_PX, p.y - 4 * TILE_PX);
        p.x = Math.min(this.world.getMaxSafeWorldX() - p.w, p.x + 2 * TILE_PX);
        p.vy = -120;
        p.prevX = p.x;
        p.prevY = p.y;
      }
    }

    // Stream AI chunks ahead & evict old ones
    this.world.updateStreaming(this.cameraX, p.x);

    // Update enemies, neural Super-Enemies, projectiles, power-ups & ambient 2C02 FX (stop immediately on death!)
    this.updatePowerUps(dt);
    this.updateEnemies(dt);
    if (this.gameOver) return;
    this.updateBossesAndFx(dt);
    if (this.gameOver) return;
    this.updateParticles(dt);

    if (!this.usedAutoRunnerThisRun && this.score > this.highScore) {
      this.highScore = this.score;
      this.safeSetStorage("giovanni_highscore", String(this.highScore));
    }

    // Pit / Lava fall check
    if (p.y > GAMEPLAY_H * TILE_PX + 24) {
      if (this.autoRunner) {
        // Recover onto nearest solid column ahead so endless benchmark tracks honest recoveries
        this.autoRecoveries++;
        this.lastRecoveryChunk = this.currentChunk;
        this.fallFreeChunks = 0;
        let safeCol = Math.floor(p.x / TILE_PX) + 2;
        for (let offset = 0; offset < 12; offset++) {
          if (this.world.isSolid(safeCol + offset, GAMEPLAY_H - 2)) {
            safeCol += offset;
            break;
          }
        }
        p.x = Math.min(this.world.getMaxSafeWorldX() - p.w, safeCol * TILE_PX);
        p.y = 4 * TILE_PX;
        p.vy = 0;
        p.prevX = p.x;
        p.prevY = p.y;
      } else {
        this.handlePlayerDamage(true);
      }
    }
  }

  private resolveHorizontal(p: Player): void {
    const topRow = Math.floor((p.y + 1) / TILE_PX);
    const botRow = Math.floor((p.y + p.h - 1) / TILE_PX);

    if (p.vx > 0) {
      const rightCol = Math.floor((p.x + p.w) / TILE_PX);
      for (let r = topRow; r <= botRow; r++) {
        if (this.world.isSolid(rightCol, r)) {
          // Ledge-lip forgiveness: if descending and boots only clip the top 4 px of an open ledge,
          // pop Giovanni cleanly onto the ledge instead of bonking him down into a pit!
          const ledgeTopY = r * TILE_PX;
          const bootOverlap = p.y + p.h - ledgeTopY;
          const leftCol = Math.floor((p.x + 1) / TILE_PX);
          if (
            !p.onGround &&
            p.vy > 0 &&
            r === botRow &&
            bootOverlap > 0 &&
            bootOverlap <= 4.5 &&
            !this.world.isSolid(rightCol, r - 1) &&
            !this.world.isSolid(rightCol, r - 2) &&
            !this.world.isSolid(leftCol, r - 2)
          ) {
            p.y = ledgeTopY - p.h;
            p.x = Math.max(p.x, rightCol * TILE_PX - p.w + 1.01);
            p.vy = 0;
            p.onGround = true;
            this.canCutJump = false;
            break;
          }
          p.x = rightCol * TILE_PX - p.w - 0.01;
          p.vx = 0;
          break;
        }
      }
    } else if (p.vx < 0) {
      const leftCol = Math.floor(p.x / TILE_PX);
      for (let r = topRow; r <= botRow; r++) {
        if (this.world.isSolid(leftCol, r)) {
          p.x = (leftCol + 1) * TILE_PX + 0.01;
          p.vx = 0;
          break;
        }
      }
    }
  }

  private resolveVertical(p: Player): void {
    const leftCol = Math.floor((p.x + 1) / TILE_PX);
    const rightCol = Math.floor((p.x + p.w - 1) / TILE_PX);

    if (p.vy >= 0) {
      const botRow = Math.floor((p.y + p.h) / TILE_PX);
      for (let c = leftCol; c <= rightCol; c++) {
        if (this.world.isSolid(c, botRow)) {
          p.y = botRow * TILE_PX - p.h;
          p.vy = 0;
          p.onGround = true;
          break;
        }
      }
    } else {
      const topRow = Math.floor(p.y / TILE_PX);
      for (let c = leftCol; c <= rightCol; c++) {
        if (this.world.isSolid(c, topRow)) {
          p.y = (topRow + 1) * TILE_PX + 0.01;
          p.vy = 0;
          this.hitBlockFromBelow(c, topRow);
          break;
        }
      }
    }
  }

  private hitBlockFromBelow(col: number, row: number): void {
    const t = this.world.getTile(col, row);
    const wx = col * TILE_PX + 8;
    const wy = row * TILE_PX;

    if (t === Tile.Question) {
      this.world.setTile(col, row, Tile.Used);
      this.qBlockHits += 1;
      const spawnOneUp = this.qBlockHits % 10 === 0;
      const spawnPower = !spawnOneUp && this.qBlockHits % 3 === 1 && !this.powerShield;
      if ((spawnOneUp || spawnPower) && this.powerUps.length < 3) {
        const px = col * TILE_PX + 3;
        const py = Math.max(TILE_PX, (row - 1) * TILE_PX + 2);
        this.powerUps.push({
          kind: spawnOneUp ? "one_up" : "power_core",
          x: px,
          y: py,
          prevX: px,
          prevY: py,
          vx: 58,
          vy: -95,
          alive: true,
        });
        this.score += 100;
        this.audio.coin();
      } else {
        this.coins += 1;
        this.score += 200;
        this.audio.coin();
        this.particles.push({
          x: wx,
          y: wy - 4,
          vx: 0,
          vy: -170,
          life: 0.45,
          maxLife: 0.45,
          color: "#fccc00",
          size: 6,
          kind: "coin",
        });
      }
    } else if (t === Tile.Brick) {
      this.world.setTile(col, row, Tile.Sky);
      this.score += this.powerShield ? 100 : 50;
      this.audio.brickBreak();
      for (const [vx, vy] of [[-70, -180], [70, -180], [-45, -120], [45, -120]]) {
        this.particles.push({
          x: wx,
          y: wy + 8,
          vx,
          vy,
          life: 0.55,
          maxLife: 0.55,
          color: "#c84c0c",
          size: 5,
          kind: "brick",
        });
      }
    } else {
      this.audio.bump();
    }
  }

  private collectCoins(p: Player): void {
    const c0 = Math.floor(p.x / TILE_PX);
    const c1 = Math.floor((p.x + p.w) / TILE_PX);
    const r0 = Math.floor(p.y / TILE_PX);
    const r1 = Math.floor((p.y + p.h) / TILE_PX);

    for (let r = r0; r <= r1; r++) {
      for (let c = c0; c <= c1; c++) {
        if (this.world.getTile(c, r) === Tile.Coin) {
          this.world.setTile(c, r, Tile.Sky);
          this.coins += 1;
          this.score += 100;
          this.audio.coin();
          this.particles.push({
            x: c * TILE_PX + 8,
            y: r * TILE_PX + 6,
            vx: 0,
            vy: -90,
            life: 0.3,
            maxLife: 0.3,
            color: "#fff8c0",
            size: 4,
            kind: "spark",
          });
        }
      }
    }
  }

  private updateEnemies(dt: number): void {
    const p = this.player;
    for (const e of this.enemies) {
      if (!e.alive) continue;
      if (e.x < this.cameraX - 96) {
        e.alive = false;
        continue;
      }
      // Only activate enemies near viewport
      if (e.x > this.cameraX + 560) continue;

      if (e.kind === "walker") {
        e.vy = Math.min(400, e.vy + 820 * dt);
        e.x += e.vx * dt;

        // Reverse at walls or ledge drop-offs
        const frontCol = Math.floor((e.vx > 0 ? e.x + e.w : e.x) / TILE_PX);
        const midRow = Math.floor((e.y + e.h * 0.5) / TILE_PX);
        const belowRow = Math.floor((e.y + e.h + 2) / TILE_PX);
        if (this.world.isSolid(frontCol, midRow) || !this.world.isSolid(frontCol, belowRow)) {
          e.vx = -e.vx;
          e.x += e.vx * dt * 2;
        }

        e.y += e.vy * dt;
        const botRow = Math.floor((e.y + e.h) / TILE_PX);
        const col = Math.floor((e.x + e.w * 0.5) / TILE_PX);
        if (this.world.isSolid(col, botRow)) {
          e.y = botRow * TILE_PX - e.h;
          e.vy = 0;
        }
      } else if (e.kind === "hopper") {
        // Pipe-Hopper: smooth rhythmic hop on pipe top
        e.phase += dt * 3.4;
        const hop = Math.max(0, Math.sin(e.phase)) * 22;
        const nextY = e.baseY - hop;
        e.vy = (nextY - e.y) / dt;
        e.y = nextY;
      } else if (e.kind === "flyer") {
        // Sky-Flyer: smooth horizontal glide + sine-wave bob in the sky
        e.phase += dt * 4.2;
        e.x += e.vx * dt;
        const nextY = e.baseY + Math.sin(e.phase) * 16;
        e.vy = (nextY - e.y) / dt;
        e.y = nextY;
      } else {
        // Sky-Swooper: hovers high, then dives in a parabolic arc when Giovanni approaches!
        e.phase += dt * 3.0;
        const dx = e.x - p.x;
        let nextY: number;
        if (dx < 130 && dx > -40) {
          e.x -= 64 * dt;
          nextY = e.baseY + Math.sin(Math.min(Math.PI, ((130 - dx) / 170) * Math.PI)) * 68;
        } else {
          nextY = e.baseY + Math.sin(e.phase) * 6;
        }
        e.vy = (nextY - e.y) / dt;
        e.y = nextY;
      }

      // Player vs Enemy AABB
      const overlap =
        p.x < e.x + e.w - 2 &&
        p.x + p.w > e.x + 2 &&
        p.y < e.y + e.h - 2 &&
        p.y + p.h > e.y + 2;

      if (overlap) {
        const stomp = p.vy > 0 && p.prevY + p.h <= e.prevY + e.h * 0.68;
        if (stomp) {
          e.alive = false;
          this.stomps++;
          this.canCutJump = false;
          this.playerInvTimer = Math.max(this.playerInvTimer, 0.12);
          p.vy = e.kind === "flyer" || e.kind === "swooper" ? -290 : -245;
          this.score += e.kind === "swooper" ? 400 : e.kind === "flyer" ? 350 : 250;
          this.audio.stomp();
          const pColor =
            e.kind === "walker"
              ? "#c77dff"
              : e.kind === "hopper"
              ? "#ff758f"
              : e.kind === "flyer"
              ? "#90e0ef"
              : "#ffd166";
          for (let i = 0; i < 6; i++) {
            this.particles.push({
              x: e.x + 7,
              y: e.y + 7,
              vx: (Math.random() - 0.5) * 140,
              vy: -60 - Math.random() * 110,
              life: 0.35,
              maxLife: 0.35,
              color: pColor,
              size: 4,
              kind: "spark",
            });
          }
        } else if (this.autoRunner) {
          if (this.playerInvTimer <= 0) {
            this.autoRecoveries++;
            this.playerInvTimer = 0.55;
            this.canCutJump = false;
            p.vy = -230;
            this.audio.bump();
          }
        } else if (this.playerInvTimer <= 0) {
          this.handlePlayerDamage(false);
          if (this.gameOver) return;
        }
      }
    }

    // Zero-allocation in-place enemy compaction (immediately drops culled/stomped enemies)
    let write = 0;
    const list = this.enemies;
    for (let i = 0; i < list.length; i++) {
      if (list[i].alive) {
        if (write !== i) list[write] = list[i];
        write++;
      }
    }
    list.length = write;
  }

  /** Neural-Driven 24×16 Super-Enemies (Mecha-King Shroom & Storm-Wyvern) + 2C02 Hardware FX! */
  private updateBossesAndFx(dt: number): void {
    const p = this.player;

    // Periodic ambient 2C02 lightning flash + thunder during Midnight Storm chunks
    if (this.world.stats.currentFx === "storm") {
      this.stormFlashCd -= dt;
      if (this.stormFlashCd <= 0) {
        this.stormFlashCd = 2.6 + Math.random() * 1.4;
        this.flashTimer = 0.13;
        this.audio.thunder();
      }
    }

    for (const b of this.bosses) {
      if (!b.alive) continue;
      if (b.x < this.cameraX - 110 || b.y > GAMEPLAY_H * TILE_PX + 32) {
        b.alive = false;
        continue;
      }
      // Activate once near viewport
      if (b.x > this.cameraX + 510) continue;
      if (b.hitInv > 0) b.hitInv = Math.max(0, b.hitInv - dt);
      const bossOnScreen = b.x >= this.cameraX - 4 && b.x <= this.cameraX + 472;

      const rageMult = b.hp === 1 ? 1.32 : 1.0;

      if (b.kind === "mecha-king") {
        // Horizontal patrol with wall & grounded pit-edge awareness (never reverses in mid-air!)
        b.x += b.vx * rageMult * dt;
        const frontCol = Math.floor((b.vx > 0 ? b.x + b.w : b.x) / TILE_PX);
        const midRow = Math.floor((b.y + b.h * 0.5) / TILE_PX);
        const belowRow = Math.floor((b.y + b.h + 2) / TILE_PX);
        const hitWall = this.world.isSolid(frontCol, midRow);
        const pitEdgeWhileGrounded = b.vy === 0 && !this.world.isSolid(frontCol, belowRow);
        if (hitWall || pitEdgeWhileGrounded) {
          b.vx = -b.vx;
          b.x += b.vx * dt * 2;
        }

        // Seismic Stomp Leap physics (dual-edge landing check for full 24px sprite width)
        const wasAir = b.vy !== 0;
        b.vy = Math.min(440, b.vy + 820 * dt);
        b.y += b.vy * dt;
        const botRow = Math.floor((b.y + b.h) / TILE_PX);
        const colL = Math.floor((b.x + 2) / TILE_PX);
        const colR = Math.floor((b.x + b.w - 3) / TILE_PX);
        const colMid = Math.floor((b.x + b.w * 0.5) / TILE_PX);
        if (b.vy >= 0 && (this.world.isSolid(colL, botRow) || this.world.isSolid(colR, botRow))) {
          b.y = botRow * TILE_PX - b.h;
          if (wasAir && b.vy > 110 && bossOnScreen) {
            // Seismic Landing: 2C02 screen shake + 2A03 Noise crash + Rolling Ground Ember (if floor solid)
            this.shakeTimer = 0.24;
            this.audio.thunder();
            const dir = p.x < b.x ? -1 : 1;
            if (this.world.isSolid(colMid, botRow)) {
              this.projectiles.push({
                kind: "ember",
                x: b.x + 8,
                y: b.y + 8,
                prevX: b.x + 8,
                prevY: b.y + 8,
                vx: dir * 108 * b.speedScale,
                vy: 0,
                life: 2.4,
                alive: true,
              });
            }
            for (let k = 0; k < 5; k++) {
              this.particles.push({
                x: b.x + 12,
                y: b.y + b.h,
                vx: (Math.random() - 0.5) * 120,
                vy: -40 - Math.random() * 65,
                life: 0.3,
                maxLife: 0.3,
                color: "#ff9500",
                size: 3,
                kind: "spark",
              });
            }
          }
          b.vy = 0;
        }

        b.abilityTimer -= dt * rageMult;
        if (b.abilityTimer <= 0 && b.vy === 0 && bossOnScreen) {
          b.abilityTimer = b.abilityCd;
          b.vy = -245; // Launch seismic stomp leap!
        }
      } else {
        // STORM-WYVERN: bounded around its spawn chunk (never stacks infinitely across chunks!)
        b.phase += dt * (3.2 * b.speedScale * rageMult);
        b.x += b.vx * rageMult * dt;
        const leftBound = b.spawnX - 140;
        const rightBound = b.spawnX + 140;
        if (b.x < leftBound) b.vx = Math.abs(b.vx);
        else if (b.x > rightBound) b.vx = -Math.abs(b.vx);

        const nextY = Math.max(24, Math.min(148, b.baseY + Math.sin(b.phase) * (20 * b.diveScale)));
        b.vy = (nextY - b.y) / Math.max(dt, 0.001);
        b.y = nextY;

        if (b.telegraphTimer > 0) {
          b.telegraphTimer = Math.max(0, b.telegraphTimer - dt);
          if (b.telegraphTimer === 0 && bossOnScreen) {
            this.flashTimer = 0.14;
            this.audio.thunder();
            const dir = p.x < b.x ? -1 : 1;
            this.projectiles.push({
              kind: "lightning",
              x: b.x + 8,
              y: b.y + 12,
              prevX: b.x + 8,
              prevY: b.y + 12,
              vx: dir * 95 * b.speedScale,
              vy: 82 * b.diveScale,
              life: 2.2,
              alive: true,
            });
          }
        } else {
          b.abilityTimer -= dt * rageMult;
          if (b.abilityTimer <= 0 && bossOnScreen && Math.abs(b.x - p.x) < 250) {
            b.abilityTimer = b.abilityCd;
            b.telegraphTimer = 0.28; // Clear 280ms visual charge warning before firing!
          }
        }
      }

      // Player vs 24×16 Super-Enemy AABB (2-HP stomp battle!)
      if (b.hitInv > 0) continue;
      const overlap =
        p.x < b.x + b.w - 2 &&
        p.x + p.w > b.x + 2 &&
        p.y < b.y + b.h - 2 &&
        p.y + p.h > b.y + 2;

      if (overlap) {
        const stomp = p.vy > 0 && p.prevY + p.h <= b.prevY + b.h * 0.72;
        if (stomp) {
          b.hp--;
          b.hitInv = 0.42;
          b.telegraphTimer = 0;
          this.playerInvTimer = 0.35;
          this.canCutJump = false;
          p.vy = -305;
          this.shakeTimer = 0.24;
          this.flashTimer = 0.14;
          if (b.hp <= 0) {
            b.alive = false;
            this.stomps++;
            this.bossesDefeated++;
            this.score += 500;
            this.audio.bossKo();
            for (let i = 0; i < 12; i++) {
              this.particles.push({
                x: b.x + 12,
                y: b.y + 8,
                vx: (Math.random() - 0.5) * 185,
                vy: -70 - Math.random() * 140,
                life: 0.52,
                maxLife: 0.52,
                color: i % 2 === 0 ? "#fce870" : "#ff6a00",
                size: 4,
                kind: "spark",
              });
            }
          } else {
            this.score += 200;
            this.audio.bossHit();
            for (let i = 0; i < 6; i++) {
              this.particles.push({
                x: b.x + 12,
                y: b.y + 6,
                vx: (Math.random() - 0.5) * 140,
                vy: -55 - Math.random() * 90,
                life: 0.32,
                maxLife: 0.32,
                color: "#fff0b0",
                size: 3,
                kind: "spark",
              });
            }
          }
        } else if (this.autoRunner) {
          if (this.playerInvTimer <= 0) {
            this.autoRecoveries++;
            this.playerInvTimer = 0.55;
            this.canCutJump = false;
            p.vy = -245;
            this.audio.bump();
          }
        } else if (this.playerInvTimer <= 0) {
          this.handlePlayerDamage(false);
          if (this.gameOver) return;
        }
      }
    }

    // Update & collide Boss Projectiles (both embers & lightning orbs stop cleanly on solid walls/floor!)
    for (const pr of this.projectiles) {
      if (!pr.alive) continue;
      pr.life -= dt;
      pr.x += pr.vx * dt;
      pr.y += pr.vy * dt;
      if (pr.life <= 0 || pr.x < this.cameraX - 32 || pr.x > this.cameraX + 520 || pr.y > GAMEPLAY_H * TILE_PX) {
        pr.alive = false;
        continue;
      }
      const prCol = Math.floor((pr.x + 4) / TILE_PX);
      const prRow = Math.floor((pr.y + 4) / TILE_PX);
      if (this.world.isSolid(prCol, prRow)) {
        pr.alive = false;
        this.particles.push({
          x: pr.x + 4,
          y: pr.y + 4,
          vx: -pr.vx * 0.25,
          vy: -45,
          life: 0.2,
          maxLife: 0.2,
          color: pr.kind === "ember" ? "#ff9500" : "#fce870",
          size: 3,
          kind: "spark",
        });
        continue;
      }
      const hit =
        p.x < pr.x + 7 &&
        p.x + p.w > pr.x + 1 &&
        p.y < pr.y + 7 &&
        p.y + p.h > pr.y + 1;
      if (hit) {
        pr.alive = false;
        if (this.autoRunner) {
          if (this.playerInvTimer <= 0) {
            this.autoRecoveries++;
            this.playerInvTimer = 0.45;
            this.canCutJump = false;
            p.vy = -210;
            this.audio.bump();
          }
        } else if (this.playerInvTimer <= 0) {
          this.handlePlayerDamage(false);
          if (this.gameOver) return;
        }
      }
    }

    // Zero-allocation in-place compaction for bosses & projectiles
    let bw = 0;
    for (let i = 0; i < this.bosses.length; i++) {
      if (this.bosses[i].alive) {
        if (bw !== i) this.bosses[bw] = this.bosses[i];
        bw++;
      }
    }
    this.bosses.length = bw;

    let pw = 0;
    for (let i = 0; i < this.projectiles.length; i++) {
      if (this.projectiles[i].alive) {
        if (pw !== i) this.projectiles[pw] = this.projectiles[i];
        pw++;
      }
    }
    this.projectiles.length = pw;
  }

  private spawnDust(x: number, y: number, count: number): void {
    for (let i = 0; i < count; i++) {
      this.particles.push({
        x: x + (Math.random() - 0.5) * 8,
        y: y - 2,
        vx: (Math.random() - 0.5) * 55,
        vy: -15 - Math.random() * 28,
        life: 0.22,
        maxLife: 0.22,
        color: "#f4efe0",
        size: 2,
        kind: "spark",
      });
    }
  }

  private updateParticles(dt: number): void {
    // Zero-allocation in-place compaction (eliminates 60 Hz GC pressure)
    let write = 0;
    const list = this.particles;
    for (let i = 0; i < list.length; i++) {
      const pt = list[i];
      pt.life -= dt;
      if (pt.life <= 0) continue;
      pt.x += pt.vx * dt;
      pt.y += pt.vy * dt;
      if (pt.kind === "brick" || pt.kind === "coin") {
        pt.vy += 520 * dt;
      }
      if (write !== i) list[write] = pt;
      write++;
    }
    list.length = write;
  }

  private handlePlayerDamage(isPit: boolean): void {
    const p = this.player;
    if (!isPit && this.powerShield) {
      this.powerShield = false;
      this.playerInvTimer = 1.25;
      this.canCutJump = false;
      p.vy = -215;
      this.shakeTimer = 0.14;
      this.audio.bump();
      for (let i = 0; i < 8; i++) {
        this.particles.push({
          x: p.x + p.w * 0.5,
          y: p.y + p.h * 0.5,
          vx: (Math.random() - 0.5) * 160,
          vy: -40 - Math.random() * 110,
          life: 0.32,
          maxLife: 0.32,
          color: i % 2 === 0 ? "#48d8ff" : "#ff8c2b",
          size: 3,
          kind: "spark",
        });
      }
      return;
    }
    if (this.lives > 1) {
      this.lives -= 1;
      this.powerShield = false;
      this.playerInvTimer = 1.35;
      this.canCutJump = false;
      this.audio.bump();
      if (isPit) {
        let safeCol = Math.max(2, Math.floor(p.x / TILE_PX) - 2);
        for (let off = 0; off < 14; off++) {
          if (this.world.isSolid(safeCol + off, GAMEPLAY_H - 2)) {
            safeCol += off;
            break;
          }
        }
        p.x = Math.min(this.world.getMaxSafeWorldX() - p.w, safeCol * TILE_PX);
        p.y = 4 * TILE_PX;
        p.vx = 0;
        p.vy = 0;
        p.prevX = p.x;
        p.prevY = p.y;
      } else {
        p.vy = -225;
      }
      return;
    }
    this.lives = 0;
    this.triggerGameOver();
  }

  private updatePowerUps(dt: number): void {
    const p = this.player;
    for (const it of this.powerUps) {
      if (!it.alive) continue;
      it.prevX = it.x;
      it.prevY = it.y;
      if (it.x < this.cameraX - 64 || it.y > GAMEPLAY_H * TILE_PX + 24) {
        it.alive = false;
        continue;
      }
      const nextX = it.x + it.vx * dt;
      const sideCol = Math.floor((it.vx > 0 ? nextX + 10 : nextX) / TILE_PX);
      const midRow = Math.floor((it.y + 5) / TILE_PX);
      if (this.world.isSolid(sideCol, midRow)) {
        it.vx = -it.vx;
      } else {
        it.x = nextX;
      }
      it.vy = Math.min(360, it.vy + 780 * dt);
      it.y += it.vy * dt;
      const botRow = Math.floor((it.y + 10) / TILE_PX);
      const cMid = Math.floor((it.x + 5) / TILE_PX);
      if (it.vy >= 0 && this.world.isSolid(cMid, botRow)) {
        it.y = botRow * TILE_PX - 10;
        it.vy = 0;
      }
      const overlap =
        p.x < it.x + 10 &&
        p.x + p.w > it.x &&
        p.y < it.y + 10 &&
        p.y + p.h > it.y;
      if (overlap) {
        it.alive = false;
        if (it.kind === "one_up") {
          this.lives = Math.min(9, this.lives + 1);
          this.score += 1000;
          this.audio.bossKo();
        } else {
          this.powerShield = true;
          this.score += 500;
          this.audio.bossHit();
        }
        for (let i = 0; i < 8; i++) {
          this.particles.push({
            x: it.x + 5,
            y: it.y + 5,
            vx: (Math.random() - 0.5) * 140,
            vy: -50 - Math.random() * 100,
            life: 0.36,
            maxLife: 0.36,
            color: it.kind === "one_up" ? "#56e36a" : "#48d8ff",
            size: 3,
            kind: "spark",
          });
        }
      }
    }
    let w = 0;
    for (let i = 0; i < this.powerUps.length; i++) {
      if (this.powerUps[i].alive) {
        if (w !== i) this.powerUps[w] = this.powerUps[i];
        w++;
      }
    }
    this.powerUps.length = w;
  }

  private triggerGameOver(): void {
    if (this.gameOver) return;
    this.gameOver = true;
    this.running = false;
    this.player.alive = false;
    this.shakeTimer = 0;
    this.flashTimer = 0;
    this.audio.gameOver();
    if (!this.usedAutoRunnerThisRun && this.score > this.highScore) {
      this.highScore = this.score;
      this.safeSetStorage("giovanni_highscore", String(this.highScore));
    }
  }
}
