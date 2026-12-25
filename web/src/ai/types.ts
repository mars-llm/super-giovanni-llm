// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Marsmensch <marsmensch+928334@users.noreply.github.com>
/**
 * Shared tile constants, biome definitions, and Web Worker message protocol
 * for Endless Super Giovanni.
 */

export const GAMEPLAY_H = 14;
export const GAN_H = 16;
export const CHUNK_W = 32;
export const EDGE_W = 2;
export const NUM_TILES = 10;
export const LATENT_DIM = 32;
export const TILE_PX = 16;

// Matches Python tile_vocab.py exactly: ['-', 'X', 'S', '?', 'Q', '<', '>', '[', ']', 'o']
export const enum Tile {
  Sky = 0,
  Ground = 1,
  Brick = 2,
  Question = 3,
  Used = 4,
  PipeTL = 5,
  PipeTR = 6,
  PipeBL = 7,
  PipeBR = 8,
  Coin = 9,
}

export function isSolidTile(t: number): boolean {
  return t >= Tile.Ground && t <= Tile.PipeBR;
}

export function isPipeTile(t: number): boolean {
  return t >= Tile.PipeTL && t <= Tile.PipeBR;
}

export type BiomeName = "overworld" | "underground" | "night" | "castle";

export const BIOME_ORDER: readonly BiomeName[] = [
  "overworld",
  "underground",
  "night",
  "castle",
];

export type EnemyKind = "walker" | "hopper" | "flyer" | "swooper";
export type NeuralFxKind = "none" | "inferno" | "storm" | "twilight";
export type BossKind = "mecha-king" | "storm-wyvern";

export interface EnemySpawn {
  kind: EnemyKind;
  col: number; // column relative to chunk [0..31]
  row: number; // row [0..13]
}

export interface NeuralEvent {
  fx: NeuralFxKind;
  bossKind?: BossKind;
  bossCol?: number;
  bossRow?: number;
  /** Neural-scaled abilities driven directly by Micro-WASM internal activations (0 extra weights!) */
  speedScale: number;
  abilityCd: number;
  diveScale: number;
  fc0Energy: number;
  d1Energy: number;
  avgMargin: number;
}

export interface GeneratedChunk {
  runId: number;
  chunkIndex: number;
  biome: BiomeName;
  difficulty: number;
  /** Row-major Uint8Array of length GAMEPLAY_H * CHUNK_W (14 * 32 = 448) */
  tiles: Uint8Array;
  enemies: EnemySpawn[];
  neuralEvent: NeuralEvent;
  inferMs: number;
  validateMs: number;
  retries: number;
  usedFallback: boolean;
  backend: "micro-wasm" | "procedural-fallback";
}

export type WorkerRequest =
  | { type: "init"; wasmUrl: string; weightsUrl: string }
  | {
      type: "generate";
      runId: number;
      chunkIndex: number;
      prevChunk: Uint8Array; // 14 * 32
      difficulty: number;
      biome: BiomeName;
    };

export type WorkerResponse =
  | { type: "ready"; backend: "micro-wasm" | "procedural-fallback"; loadMs: number; error?: string }
  | { type: "chunk"; chunk: GeneratedChunk };
