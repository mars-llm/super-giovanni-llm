// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Marsmensch <marsmensch+928334@users.noreply.github.com>
/**
 * Sliding-Window Endless World Manager.
 * Streams AI-generated chunks ahead of Giovanni from the Micro-WASM Web Worker and evicts
 * old chunks behind the camera so memory stays flat forever (max 4 chunks in RAM).
 */
import {
  BIOME_ORDER,
  BiomeName,
  CHUNK_W,
  EnemySpawn,
  GAMEPLAY_H,
  GeneratedChunk,
  isSolidTile,
  NeuralEvent,
  NeuralFxKind,
  Tile,
  TILE_PX,
  WorkerRequest,
  WorkerResponse,
} from "../ai/types";
import { makeSafeFlatChunk } from "../ai/validator";

const CALM_NEURAL_EVENT: NeuralEvent = {
  fx: "none",
  speedScale: 1,
  abilityCd: 2,
  diveScale: 1,
  fc0Energy: 0,
  d1Energy: 0,
  avgMargin: 0,
};

export interface ActiveChunk {
  chunkIndex: number;
  startCol: number; // world tile column where this chunk begins
  biome: BiomeName;
  difficulty: number;
  tiles: Uint8Array; // 14 * 32 mutable copy (coins collected, bricks broken)
  neuralEvent: NeuralEvent;
  staticVersion: number; // bumped ONLY when solid/static tiles change (brick break / '?' hit)
}

export interface TelemetryStats {
  ready: boolean;
  backend: "micro-wasm" | "procedural-fallback";
  modelLoadMs: number;
  initError?: string;
  chunksGenerated: number;
  activeChunks: number;
  lastInferMs: number;
  lastValidateMs: number;
  avgInferMs: number;
  p95InferMs: number;
  totalRetries: number;
  fallbackCount: number;
  currentBiome: BiomeName;
  currentDifficulty: number;
  currentFx: NeuralFxKind;
  lastFc0Energy: number;
  lastD1Energy: number;
  lastAvgMargin: number;
}

export class WorldManager {
  private worker: Worker | null = null;
  private workerFailed = false;
  private initTimeoutId: number | null = null;
  private requestTimeoutId: number | null = null;
  public chunks: ActiveChunk[] = [];
  private runId = 0;
  private nextChunkIndex = 0;
  private pendingRequests = 0;
  private inferSamples: number[] = [];

  public onEnemiesSpawned: ((startCol: number, spawns: EnemySpawn[]) => void) | null = null;
  public onBossSpawned: ((startCol: number, event: NeuralEvent) => void) | null = null;
  public onChunkGenerated: ((gen: GeneratedChunk, prevChunkTiles: Uint8Array) => void) | null = null;
  public onReady: ((stats: TelemetryStats) => void) | null = null;

  public stats: TelemetryStats = {
    ready: false,
    backend: "procedural-fallback",
    modelLoadMs: 0,
    chunksGenerated: 0,
    activeChunks: 0,
    lastInferMs: 0,
    lastValidateMs: 0,
    avgInferMs: 0,
    p95InferMs: 0,
    totalRetries: 0,
    fallbackCount: 0,
    currentBiome: "overworld",
    currentDifficulty: 0.05,
    currentFx: "none",
    lastFc0Energy: 0,
    lastD1Energy: 0,
    lastAvgMargin: 0,
  };

  private initialized = false;

  constructor() {
    // Initialize Chunk 0 immediately so gameplay can start safely even before Worker boot finishes
    this.reset();
  }

  /** Explicitly start the Micro-WASM Web Worker AFTER callbacks (onReady/onChunkGenerated/onEnemiesSpawned) are bound. */
  public init(): void {
    if (this.initialized) return;
    this.initialized = true;
    try {
      const worker = new Worker(new URL("../ai/levelWorker.ts", import.meta.url), {
        type: "module",
      });
      this.worker = worker;
      worker.addEventListener("message", (ev: MessageEvent<WorkerResponse>) => {
        this.handleWorkerMessage(ev.data);
      });
      worker.addEventListener("error", (ev) => {
        this.handleWorkerFault(ev.message || "Worker runtime error");
      });
      worker.addEventListener("messageerror", () => {
        this.handleWorkerFault("Worker message deserialization error");
      });

      this.initTimeoutId = window.setTimeout(() => {
        if (!this.stats.ready && !this.workerFailed) {
          this.handleWorkerFault("Worker init timeout (8 s)");
        }
      }, 8000);

      const base = new URL(".", window.location.href).href;
      const initReq: WorkerRequest = {
        type: "init",
        wasmUrl: new URL("models/giovanni_decoder.wasm?v=8", base).href,
        weightsUrl: new URL("models/giovanni_weights_q4.bin?v=8", base).href,
      };
      worker.postMessage(initReq);
    } catch (err) {
      this.handleWorkerFault(err instanceof Error ? err.message : "Failed to construct Worker");
    }
  }

  private clearInitWatchdog(): void {
    if (this.initTimeoutId !== null) {
      window.clearTimeout(this.initTimeoutId);
      this.initTimeoutId = null;
    }
  }

  private clearRequestWatchdog(): void {
    if (this.requestTimeoutId !== null) {
      window.clearTimeout(this.requestTimeoutId);
      this.requestTimeoutId = null;
    }
  }

  private handleWorkerFault(reason: string): void {
    if (this.workerFailed) return;
    this.clearInitWatchdog();
    this.clearRequestWatchdog();
    this.workerFailed = true;
    const neededChunk = this.pendingRequests > 0 || this.chunks.length <= 1;
    this.pendingRequests = 0;
    if (this.worker) {
      try {
        this.worker.terminate();
      } catch {
        // ignore termination error
      }
      this.worker = null;
    }
    this.stats.ready = true;
    this.stats.backend = "procedural-fallback";
    this.stats.initError = reason;
    this.onReady?.(this.stats);
    if (neededChunk) {
      this.emitMainThreadFallbackChunk();
    }
  }

  private emitMainThreadFallbackChunk(): void {
    const reqIdx = this.nextChunkIndex;
    const chunk: GeneratedChunk = {
      runId: this.runId,
      chunkIndex: reqIdx,
      biome: this.biomeForChunk(reqIdx),
      difficulty: this.difficultyForChunk(reqIdx),
      tiles: makeSafeFlatChunk(),
      enemies: [],
      neuralEvent: CALM_NEURAL_EVENT,
      inferMs: 0,
      validateMs: 0,
      retries: 0,
      usedFallback: true,
      backend: "procedural-fallback",
    };
    this.acceptChunk(chunk);
  }

  private handleWorkerMessage(msg: WorkerResponse): void {
    if (msg.type === "ready") {
      this.clearInitWatchdog();
      this.stats.ready = true;
      this.stats.backend = msg.backend;
      this.stats.modelLoadMs = msg.loadMs;
      this.stats.initError = msg.error;
      // Preserve an already-active run if player pressed Start before Worker finished booting!
      if (this.chunks.length === 0) {
        this.reset();
      } else if (this.chunks.length === 1 && this.pendingRequests === 0) {
        this.requestNextChunk();
      }
      this.onReady?.(this.stats);
      return;
    }

    if (msg.type === "chunk") {
      // Strictly reject stale chunks (wrong runId OR superseded chunkIndex) BEFORE touching watchdog/pending state!
      if (msg.chunk.runId !== this.runId || msg.chunk.chunkIndex !== this.nextChunkIndex) return;
      this.clearRequestWatchdog();
      this.pendingRequests = Math.max(0, this.pendingRequests - 1);
      this.acceptChunk(msg.chunk);
    }
  }

  private acceptChunk(gen: GeneratedChunk): void {
    // Ignore stale chunks from before a restart
    if (gen.chunkIndex !== this.nextChunkIndex) return;

    const prevTiles = this.chunks[this.chunks.length - 1]?.tiles ?? makeSafeFlatChunk();
    const startCol = gen.chunkIndex * CHUNK_W;
    this.chunks.push({
      chunkIndex: gen.chunkIndex,
      startCol,
      biome: gen.biome,
      difficulty: gen.difficulty,
      tiles: gen.tiles,
      neuralEvent: gen.neuralEvent,
      staticVersion: 1,
    });
    this.nextChunkIndex++;

    this.stats.chunksGenerated++;
    this.stats.activeChunks = this.chunks.length;
    this.stats.lastInferMs = gen.inferMs;
    this.stats.lastValidateMs = gen.validateMs;
    this.stats.lastFc0Energy = gen.neuralEvent.fc0Energy;
    this.stats.lastD1Energy = gen.neuralEvent.d1Energy;
    this.stats.lastAvgMargin = gen.neuralEvent.avgMargin;
    this.stats.totalRetries += gen.retries;
    if (gen.usedFallback) this.stats.fallbackCount++;

    // Exclude fallback bridges from neural inference latency samples so avg/p95 reflect genuine Micro-WASM speed
    if (gen.backend === "micro-wasm" && !gen.usedFallback) {
      this.inferSamples.push(gen.inferMs);
      if (this.inferSamples.length > 200) this.inferSamples.shift();
      const sum = this.inferSamples.reduce((a, b) => a + b, 0);
      this.stats.avgInferMs = Number((sum / this.inferSamples.length).toFixed(2));
      const sorted = [...this.inferSamples].sort((a, b) => a - b);
      this.stats.p95InferMs = Number(sorted[Math.floor(sorted.length * 0.95)].toFixed(2));
    }

    this.onEnemiesSpawned?.(startCol, gen.enemies);
    if (gen.neuralEvent.bossKind) {
      this.onBossSpawned?.(startCol, gen.neuralEvent);
    }
    this.onChunkGenerated?.(gen, prevTiles);
  }

  public reset(): void {
    this.clearRequestWatchdog();
    this.runId++;
    this.chunks = [];
    this.nextChunkIndex = 1;
    this.pendingRequests = 0;
    this.inferSamples = [];

    // Chunk 0 is always an instant, safe welcoming runway so gameplay begins immediately
    const startTiles = makeSafeFlatChunk();
    this.chunks.push({
      chunkIndex: 0,
      startCol: 0,
      biome: "overworld",
      difficulty: 0.05,
      tiles: startTiles,
      neuralEvent: CALM_NEURAL_EVENT,
      staticVersion: 1,
    });

    this.stats.chunksGenerated = 0;
    this.stats.activeChunks = 1;
    this.stats.lastInferMs = 0;
    this.stats.lastValidateMs = 0;
    this.stats.avgInferMs = 0;
    this.stats.p95InferMs = 0;
    this.stats.totalRetries = 0;
    this.stats.fallbackCount = 0;
    this.stats.currentBiome = "overworld";
    this.stats.currentDifficulty = 0.05;
    this.stats.currentFx = "none";
    this.stats.lastFc0Energy = 0;
    this.stats.lastD1Energy = 0;
    this.stats.lastAvgMargin = 0;

    // Immediately prefetch Chunk 1
    if (this.stats.ready) {
      this.requestNextChunk();
    }
  }

  private biomeForChunk(chunkIndex: number): BiomeName {
    // Cycle biomes cleanly every 3 chunks (~96 tiles): Overworld -> Underground -> Night -> Castle
    return BIOME_ORDER[Math.floor(chunkIndex / 3) % BIOME_ORDER.length];
  }

  private difficultyForChunk(chunkIndex: number): number {
    // Start lively at 0.42 right from chunk 1 (pipes, blocks, stairs, gaps) and ramp to 0.95
    return Number(Math.min(0.95, 0.36 + chunkIndex * 0.06).toFixed(2));
  }

  private requestNextChunk(): void {
    if (this.pendingRequests > 0 || this.chunks.length === 0) return;
    if (this.workerFailed || !this.worker) {
      this.emitMainThreadFallbackChunk();
      return;
    }
    if (!this.stats.ready) return;
    const last = this.chunks[this.chunks.length - 1];
    const reqIdx = this.nextChunkIndex;
    const difficulty = this.difficultyForChunk(reqIdx);
    const biome = this.biomeForChunk(reqIdx);
    const expectedRun = this.runId;

    this.pendingRequests++;
    this.clearRequestWatchdog();
    this.requestTimeoutId = window.setTimeout(() => {
      if (this.runId === expectedRun && this.pendingRequests > 0) {
        this.pendingRequests = 0;
        this.emitMainThreadFallbackChunk();
      }
    }, 2500);

    const req: WorkerRequest = {
      type: "generate",
      runId: this.runId,
      chunkIndex: reqIdx,
      prevChunk: new Uint8Array(last.tiles),
      difficulty,
      biome,
    };
    this.worker.postMessage(req, [req.prevChunk.buffer]);
  }

  /** Rightmost safe world pixel coordinate inside generated terrain (prevents running into ungenerated sky). */
  public getMaxSafeWorldX(): number {
    if (this.chunks.length === 0) return CHUNK_W * TILE_PX;
    const last = this.chunks[this.chunks.length - 1];
    return (last.startCol + CHUNK_W - 1) * TILE_PX;
  }

  public dispose(): void {
    this.clearInitWatchdog();
    this.clearRequestWatchdog();
    this.worker?.terminate();
    this.worker = null;
    this.chunks = [];
    this.inferSamples = [];
  }

  /** Called every frame to prefetch ahead and evict old chunks behind the camera. */
  public updateStreaming(cameraX: number, playerX: number): void {
    // Update current biome/difficulty display based on Giovanni's position
    const playerCol = Math.floor(playerX / TILE_PX);
    const curChunk = this.findChunkByCol(playerCol);
    if (curChunk) {
      this.stats.currentBiome = curChunk.biome;
      this.stats.currentDifficulty = curChunk.difficulty;
      this.stats.currentFx = curChunk.neuralEvent.fx;
    }

    // Prefetch when Giovanni is within 1.8 chunks of the generated frontier
    const frontierPx = this.nextChunkIndex * CHUNK_W * TILE_PX;
    if (frontierPx - playerX < CHUNK_W * TILE_PX * 1.8) {
      this.requestNextChunk();
    }

    // Evict chunks completely behind the camera (keep at most 4 active chunks in memory)
    while (this.chunks.length > 3) {
      const oldest = this.chunks[0];
      const oldestEndPx = (oldest.startCol + CHUNK_W) * TILE_PX;
      if (oldestEndPx < cameraX - 256) {
        this.chunks.shift();
      } else {
        break;
      }
    }
    this.stats.activeChunks = this.chunks.length;
  }

  /** O(1) direct chunk index lookup (chunks are contiguous 32-col blocks). */
  public findChunkByCol(worldCol: number): ActiveChunk | null {
    const chunks = this.chunks;
    if (chunks.length === 0 || worldCol < 0) return null;
    const idx = (worldCol >> 5) - chunks[0].chunkIndex;
    if (idx < 0 || idx >= chunks.length) return null;
    return chunks[idx];
  }

  public getTile(worldCol: number, row: number): number {
    if (row < 0 || row >= GAMEPLAY_H) return Tile.Sky;
    const ch = this.findChunkByCol(worldCol);
    if (!ch) return Tile.Sky;
    return ch.tiles[row * CHUNK_W + (worldCol - ch.startCol)];
  }

  public setTile(worldCol: number, row: number, value: number): void {
    if (row < 0 || row >= GAMEPLAY_H) return;
    const ch = this.findChunkByCol(worldCol);
    if (!ch) return;
    const flat = row * CHUNK_W + (worldCol - ch.startCol);
    const prev = ch.tiles[flat];
    if (prev === value) return;
    ch.tiles[flat] = value;
    // Coins are rendered dynamically; only bump static layer cache when non-coin tiles mutate
    if (prev !== Tile.Coin && value !== Tile.Coin) {
      ch.staticVersion++;
    }
  }

  public isSolid(worldCol: number, row: number): boolean {
    return isSolidTile(this.getTile(worldCol, row));
  }
}
