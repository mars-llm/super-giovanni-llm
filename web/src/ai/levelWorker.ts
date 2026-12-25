// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Marsmensch <marsmensch+928334@users.noreply.github.com>
/**
 * Dedicated Module Web Worker for Endless Super Giovanni's Sub-100 KiB Micro-WASM Engine (v2 / GIO4).
 *
 * Replaces the 14.8 MiB ONNX Runtime Web bundle with:
 *   - giovanni_decoder.wasm    (6.87 KiB hand-written C99 -> WASM SIMD128 kernel, 0 dependencies)
 *   - giovanni_weights_q4.bin  (91.53 KiB QAT INT4+INT8 weights with BatchNorm folded)
 * Total browser AI payload: 98.40 KiB (fits inside a 1986 128 KiB cartridge!), 128 KiB linear RAM, ~0.068 ms / chunk.
 */
import {
  BossKind,
  CHUNK_W,
  EDGE_W,
  GAMEPLAY_H,
  GAN_H,
  GeneratedChunk,
  isSolidTile,
  LATENT_DIM,
  NeuralEvent,
  NeuralFxKind,
  Tile,
  WorkerRequest,
  WorkerResponse,
} from "./types";
import {
  enforceSeamSafety,
  isStitchedPlayable,
  makeSafeFlatChunk,
  spawnEnemiesForChunk,
} from "./validator";

interface MicroWasmExports {
  infer_chunk(
    zPtr: number,
    edgeIdsPtr: number,
    difficulty: number,
    weightsPtr: number,
    weightsLen: number,
    scratchPtr: number,
    scratchLen: number,
    outTilesPtr: number
  ): number;
}

// Fixed 16-byte-aligned static offsets inside TWO 64 KiB WebAssembly pages (128 KiB total linear RAM!):
//   0      ..  93,727 : giovanni_weights_q4.bin (93,728 bytes = 91.53 KiB)
//   94,208 ..  94,335 : z (32 floats)
//   94,336 ..  94,367 : prev_edge_ids (32 bytes = 16 x 2 sparse tile IDs in 0..9!)
//   94,400 .. 113,231 : scratch activation buffer (18,832 bytes = 18.39 KiB; telemetry at +18816..+18831)
//   113,664.. 114,111 : out_tiles (448 bytes = 14 x 32)
const EXPECTED_WEIGHTS_BYTES = 93728;
const EXPECTED_SCRATCH_BYTES = 18832;
const MODEL_CACHE_NAME = "giovanni-wasm-v8-98kib";
const FETCH_TIMEOUT_MS = 7000;
const OFF_WEIGHTS = 0;
const OFF_Z = 94208;
const OFF_EDGE = 94336;
const OFF_SCRATCH = 94400;
const OFF_NEURAL_STATS = OFF_SCRATCH + 18816; // 4 x uint32_t exported by giovanni_decoder.c
const OFF_OUT = 113664;

let wasmExports: MicroWasmExports | null = null;
let wasmMemU8: Uint8Array | null = null;
let wasmMemF32: Float32Array | null = null;
let wasmMemU32: Uint32Array | null = null;
let activeBackend: "micro-wasm" | "procedural-fallback" = "procedural-fallback";
let queue: Promise<void> = Promise.resolve();
let bossRunId = -1;
let bossCooldown = 2;
let lastBossChunkIndex = -1;

const BOSS_GAP_LUT = [2, 3, 4, 3] as const;
const FX_CYCLE: readonly NeuralFxKind[] = ["inferno", "storm", "twilight"];

function gaussianRandom(): number {
  let u = 0;
  let v = 0;
  while (u === 0) u = Math.random();
  while (v === 0) v = Math.random();
  return Math.sqrt(-2.0 * Math.log(u)) * Math.cos(2.0 * Math.PI * v);
}

function sampleLatentInto(out: Float32Array, offsetFloats: number, truncation = 1.1): void {
  for (let i = 0; i < LATENT_DIM; i++) {
    let val = gaussianRandom();
    for (let k = 0; k < 6 && Math.abs(val) > truncation; k++) {
      val = gaussianRandom();
    }
    out[offsetFloats + i] = Math.max(-truncation, Math.min(truncation, val));
  }
}

/** Write rightmost EDGE_W=2 columns of a 14×32 chunk directly as 32 compact tile IDs (sparse one-hot) */
function encodeRightEdgeIdsInto(prevChunk: Uint8Array, out: Uint8Array, offsetBytes: number): void {
  const topPad = GAN_H - GAMEPLAY_H; // 2 sky rows
  for (let r = 0; r < GAN_H; r++) {
    for (let e = 0; e < EDGE_W; e++) {
      out[offsetBytes + r * EDGE_W + e] =
        r < topPad
          ? Tile.Sky
          : prevChunk[(r - topPad) * CHUNK_W + (CHUNK_W - EDGE_W + e)];
    }
  }
}

function isValidGio4Weights(buf: ArrayBuffer): boolean {
  if (buf.byteLength !== EXPECTED_WEIGHTS_BYTES) return false;
  const u8 = new Uint8Array(buf, 0, 16);
  if (u8[0] !== 0x47 || u8[1] !== 0x49 || u8[2] !== 0x4f || u8[3] !== 0x34) return false;
  const view = new DataView(buf, 0, 16);
  return (
    view.getUint32(4, true) === 2 &&
    view.getUint32(8, true) === 24 &&
    view.getUint32(12, true) === 64
  );
}

async function pruneOldCaches(): Promise<void> {
  if (typeof caches === "undefined") return;
  try {
    const keys = await caches.keys();
    await Promise.all(
      keys
        .filter((k) => k.startsWith("giovanni-") && k !== MODEL_CACHE_NAME)
        .map((k) => caches.delete(k))
    );
  } catch {
    // Non-fatal
  }
}

async function fetchValidatedBinary(
  url: string,
  validator: (buf: ArrayBuffer) => boolean,
  label: string
): Promise<ArrayBuffer> {
  let cache: Cache | null = null;
  const useCache = typeof caches !== "undefined" && !import.meta.env.DEV;
  if (useCache) {
    try {
      cache = await caches.open(MODEL_CACHE_NAME);
      const hit = await cache.match(url);
      if (hit) {
        const hitBuf = await hit.arrayBuffer();
        if (validator(hitBuf)) return hitBuf;
        await cache.delete(url);
      }
    } catch {
      cache = null;
    }
  }
  const ctrl = new AbortController();
  const timer = setTimeout(() => ctrl.abort(), FETCH_TIMEOUT_MS);
  let resp: Response;
  let buf: ArrayBuffer;
  try {
    resp = await fetch(url, { signal: ctrl.signal });
    if (!resp.ok) throw new Error(`HTTP ${resp.status} loading ${url}`);
    buf = await resp.arrayBuffer();
  } finally {
    clearTimeout(timer);
  }
  if (!validator(buf)) {
    throw new Error(`Invalid or corrupted ${label} payload (${buf.byteLength} bytes)`);
  }
  if (cache) {
    try {
      await cache.put(
        url,
        new Response(buf.slice(0), {
          headers: { "Content-Type": resp.headers.get("Content-Type") ?? "application/octet-stream" },
        })
      );
    } catch {
      // Cache write failure is non-fatal
    }
  }
  return buf;
}

async function initEngine(wasmUrl: string, weightsUrl: string): Promise<void> {
  const t0 = performance.now();
  try {
    void pruneOldCaches();
    const [wasmBuf, weightsBuf] = await Promise.all([
      fetchValidatedBinary(wasmUrl, (b) => WebAssembly.validate(b), "WASM kernel"),
      fetchValidatedBinary(weightsUrl, isValidGio4Weights, "GIO4 weights"),
    ]);

    const memory = new WebAssembly.Memory({ initial: 2, maximum: 2 }); // Exact 128 KiB bounded linear RAM!
    const table = new WebAssembly.Table({ initial: 0, element: "anyfunc" });
    const stackPointer = new WebAssembly.Global({ value: "i32", mutable: true }, 131072);

    const { instance } = await WebAssembly.instantiate(wasmBuf, {
      env: {
        __linear_memory: memory,
        __indirect_function_table: table,
        __stack_pointer: stackPointer,
      },
    });

    const u8 = new Uint8Array(memory.buffer);
    const f32 = new Float32Array(memory.buffer);
    const u32 = new Uint32Array(memory.buffer);
    const weights = new Uint8Array(weightsBuf);

    u8.set(weights, OFF_WEIGHTS);

    wasmExports = instance.exports as unknown as MicroWasmExports;
    wasmMemU8 = u8;
    wasmMemF32 = f32;
    wasmMemU32 = u32;

    // Warmup single pass & verify clean 0 return code before reporting ready
    f32.fill(0, OFF_Z >> 2, (OFF_Z >> 2) + LATENT_DIM);
    u8.fill(0, OFF_EDGE, OFF_EDGE + GAN_H * EDGE_W);
    const rc = wasmExports.infer_chunk(
      OFF_Z,
      OFF_EDGE,
      0.2,
      OFF_WEIGHTS,
      EXPECTED_WEIGHTS_BYTES,
      OFF_SCRATCH,
      EXPECTED_SCRATCH_BYTES,
      OFF_OUT
    );
    if (rc !== 0) {
      throw new Error(`Micro-WASM warmup failed with contract error code ${rc}`);
    }

    activeBackend = "micro-wasm";
    const msg: WorkerResponse = {
      type: "ready",
      backend: "micro-wasm",
      loadMs: Math.max(1, Math.round(performance.now() - t0)),
    };
    self.postMessage(msg);
  } catch (err) {
    wasmExports = null;
    wasmMemU8 = null;
    wasmMemF32 = null;
    wasmMemU32 = null;
    activeBackend = "procedural-fallback";
    const msg: WorkerResponse = {
      type: "ready",
      backend: "procedural-fallback",
      loadMs: Math.round(performance.now() - t0),
      error: err instanceof Error ? err.message : String(err),
    };
    self.postMessage(msg);
  }
}

function buildNeuralEvent(
  runId: number,
  chunkIndex: number,
  tiles: Uint8Array,
  difficulty: number,
  fc0Energy: number,
  d1Energy: number,
  avgMargin: number,
  latentHash: number
): NeuralEvent {
  if (runId !== bossRunId || chunkIndex <= 1) {
    bossRunId = runId;
    bossCooldown = 2; // First Neural Super-Enemy & 2C02 FX chunk arrives on Chunk #2!
    lastBossChunkIndex = -1;
  }
  const isDuplicateChunk = runId === bossRunId && chunkIndex === lastBossChunkIndex;
  lastBossChunkIndex = chunkIndex;

  // Scan generated tile geometry (exact browser counterpart of 6502 ANALYZE_NEURAL_STAGE!)
  let nnObst = 0;
  let nnAir = 0;
  for (let r = 0; r < GAMEPLAY_H; r++) {
    for (let c = 0; c < CHUNK_W; c++) {
      const t = tiles[r * CHUNK_W + c];
      if (t === Tile.Sky) continue;
      if (t === Tile.Ground) {
        if (r < GAMEPLAY_H - 2) nnObst++;
      } else if (t === Tile.Coin) {
        nnAir++;
      } else {
        nnObst++;
        if (r < 10) nnAir++;
      }
    }
  }

  const speedScale = Number(
    Math.max(1.0, Math.min(1.48, 1.0 + ((fc0Energy - 5400) / 3000) * 0.28 + difficulty * 0.18)).toFixed(2)
  );
  const abilityCd = Number(
    Math.max(1.2, Math.min(2.15, 2.05 - difficulty * 0.48 - (avgMargin < 18.1 ? 0.22 : 0))).toFixed(2)
  );
  const diveScale = Number(
    Math.max(1.0, Math.min(1.65, 1.0 + (nnAir / 28) * 0.4 + ((d1Energy - 55000) / 40000) * 0.25)).toFixed(2)
  );

  if (!isDuplicateChunk) {
    bossCooldown--;
  }
  if (bossCooldown > 0) {
    return {
      fx: "none",
      speedScale,
      abilityCd,
      diveScale,
      fc0Energy,
      d1Energy,
      avgMargin,
    };
  }

  // Semi-random 2..4 chunk cadence driven by neural hidden-state hash (mirrors 1985 6502 BOSS_GAP_LUT!)
  const mix = (latentHash ^ (nnObst * 31) ^ (nnAir * 17) ^ chunkIndex) >>> 0;
  bossCooldown = BOSS_GAP_LUT[mix & 3];
  const fx: NeuralFxKind = FX_CYCLE[(mix + chunkIndex) % 3];

  // Choose Super-Enemy archetype from neural stage verticality + logit confidence margin
  let bossKind: BossKind =
    nnAir >= 14 || (avgMargin < 18.2 && (mix & 1) === 1) ? "storm-wyvern" : "mecha-king";
  let bossCol = 18;
  let bossRow = 4;

  if (bossKind === "mecha-king") {
    let foundCol = -1;
    // Scan cols 14..26 for a safe 3-tile-wide solid ground runway with clear headroom
    for (const c of [18, 20, 16, 22, 14, 24, 15, 21, 25, 17, 19, 23]) {
      const solidUnder =
        isSolidTile(tiles[(GAMEPLAY_H - 2) * CHUNK_W + c - 1]) &&
        isSolidTile(tiles[(GAMEPLAY_H - 2) * CHUNK_W + c]) &&
        isSolidTile(tiles[(GAMEPLAY_H - 2) * CHUNK_W + c + 1]);
      const clearAbove =
        !isSolidTile(tiles[(GAMEPLAY_H - 3) * CHUNK_W + c - 1]) &&
        !isSolidTile(tiles[(GAMEPLAY_H - 3) * CHUNK_W + c]) &&
        !isSolidTile(tiles[(GAMEPLAY_H - 3) * CHUNK_W + c + 1]) &&
        !isSolidTile(tiles[(GAMEPLAY_H - 4) * CHUNK_W + c]) &&
        !isSolidTile(tiles[(GAMEPLAY_H - 4) * CHUNK_W + c + 1]);
      if (solidUnder && clearAbove) {
        foundCol = c;
        break;
      }
    }
    if (foundCol >= 0) {
      bossCol = foundCol;
      bossRow = GAMEPLAY_H - 3;
    } else {
      bossKind = "storm-wyvern";
    }
  }

  if (bossKind === "storm-wyvern") {
    bossCol = 17 + (mix % 6);
    bossRow = 3 + (nnAir % 3);
  }

  return {
    fx,
    bossKind,
    bossCol,
    bossRow,
    speedScale,
    abilityCd,
    diveScale,
    fc0Energy,
    d1Energy,
    avgMargin,
  };
}

async function handleGenerate(req: Extract<WorkerRequest, { type: "generate" }>): Promise<void> {
  const { runId, chunkIndex, prevChunk, difficulty, biome } = req;
  let chosen: Uint8Array | null = null;
  let retries = 0;
  let usedFallback = false;
  let inferMs = 0;
  let validateMs = 0;
  let fc0Energy = 0;
  let d1Energy = 0;
  let avgMargin = 0;
  let latentHash = (chunkIndex * 2654435761) >>> 0;

  if (wasmExports && wasmMemU8 && wasmMemF32 && wasmMemU32) {
    const zOff = OFF_Z >> 2;
    const statsOff = OFF_NEURAL_STATS >> 2;
    encodeRightEdgeIdsInto(prevChunk, wasmMemU8, OFF_EDGE);
    const dClamped = Math.max(0, Math.min(1, difficulty));

    for (let attempt = 0; attempt < 8; attempt++) {
      const tInf = performance.now();
      sampleLatentInto(wasmMemF32, zOff, 1.1);
      const rc = wasmExports.infer_chunk(
        OFF_Z,
        OFF_EDGE,
        dClamped,
        OFF_WEIGHTS,
        EXPECTED_WEIGHTS_BYTES,
        OFF_SCRATCH,
        EXPECTED_SCRATCH_BYTES,
        OFF_OUT
      );
      if (rc !== 0) {
        inferMs += performance.now() - tInf;
        continue;
      }
      // Copy 448-byte tile grid & 16-byte neural activation telemetry out of WASM linear memory
      const rawTiles = wasmMemU8.slice(OFF_OUT, OFF_OUT + GAMEPLAY_H * CHUNK_W);
      fc0Energy = wasmMemU32[statsOff];
      d1Energy = wasmMemU32[statsOff + 1];
      avgMargin = Number((wasmMemU32[statsOff + 2] / (GAMEPLAY_H * CHUNK_W * 16)).toFixed(2));
      latentHash = wasmMemU32[statsOff + 3] >>> 0;
      inferMs += performance.now() - tInf;

      const tVal = performance.now();
      const repaired = enforceSeamSafety(prevChunk, rawTiles);
      const ok = isStitchedPlayable(prevChunk, repaired);
      validateMs += performance.now() - tVal;

      if (ok) {
        chosen = repaired;
        retries = attempt;
        break;
      }
    }
  }

  if (!chosen) {
    chosen = makeSafeFlatChunk();
    usedFallback = true;
    retries = wasmExports ? 8 : 0;
    fc0Energy = 0;
    d1Energy = 0;
    avgMargin = 0;
  }

  const neuralEvent: NeuralEvent = usedFallback
    ? {
        fx: "none",
        speedScale: 1,
        abilityCd: 2,
        diveScale: 1,
        fc0Energy: 0,
        d1Energy: 0,
        avgMargin: 0,
      }
    : buildNeuralEvent(
        runId,
        chunkIndex,
        chosen,
        difficulty,
        fc0Energy,
        d1Energy,
        avgMargin,
        latentHash
      );
  // Keep regular enemies clear of the Super-Enemy spotlight zone on boss chunks
  const rawEnemies = spawnEnemiesForChunk(chosen, chunkIndex, difficulty);
  const enemies =
    neuralEvent.bossKind && neuralEvent.bossCol !== undefined
      ? rawEnemies.filter((e) => Math.abs(e.col - neuralEvent.bossCol!) > 4)
      : rawEnemies;

  const chunk: GeneratedChunk = {
    runId,
    chunkIndex,
    biome,
    difficulty,
    tiles: chosen,
    enemies,
    neuralEvent,
    inferMs: Number(inferMs.toFixed(2)),
    validateMs: Number(validateMs.toFixed(2)),
    retries,
    usedFallback,
    backend: activeBackend,
  };

  const resp: WorkerResponse = { type: "chunk", chunk };
  self.postMessage(resp, [chunk.tiles.buffer]);
}

self.addEventListener("message", (ev: MessageEvent<WorkerRequest>) => {
  const data = ev.data;
  if (data.type === "init") {
    queue = queue
      .then(() => initEngine(data.wasmUrl, data.weightsUrl))
      .catch(() => {
        /* initEngine handles and reports errors itself; never poison queue */
      });
  } else if (data.type === "generate") {
    queue = queue
      .then(() => handleGenerate(data))
      .catch(() => {
        // Recover cleanly with a safe fallback chunk so main thread never wedges
        const fallbackTiles = makeSafeFlatChunk();
        const chunk: GeneratedChunk = {
          runId: data.runId,
          chunkIndex: data.chunkIndex,
          biome: data.biome,
          difficulty: data.difficulty,
          tiles: fallbackTiles,
          enemies: [],
          neuralEvent: {
            fx: "none",
            speedScale: 1,
            abilityCd: 2,
            diveScale: 1,
            fc0Energy: 0,
            d1Energy: 0,
            avgMargin: 0,
          },
          inferMs: 0,
          validateMs: 0,
          retries: 0,
          usedFallback: true,
          backend: activeBackend,
        };
        const resp: WorkerResponse = { type: "chunk", chunk };
        self.postMessage(resp, [chunk.tiles.buffer]);
      });
  }
});
