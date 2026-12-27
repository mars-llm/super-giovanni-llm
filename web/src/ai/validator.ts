// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Marsmensch <marsmensch+928334@users.noreply.github.com>
/**
 * Fast, deterministic pipe repair, seam-continuity guard, Jump-Arc BFS playability
 * validator, and fair distance-scaling enemy spawner (mirrors verify_onnx_qg4.py).
 */
import {
  CHUNK_W,
  EnemySpawn,
  GAMEPLAY_H,
  isPipeTile,
  isSolidTile,
  Tile,
} from "./types";

function idx(r: number, c: number, w = CHUNK_W): number {
  return r * w + c;
}

/**
 * Ensures every pipe top '<' is cleanly paired with '>' and grounded down to solid floor,
 * removing isolated broken fragments.
 */
export function repairPipes(raw: Uint8Array): Uint8Array {
  const out = new Uint8Array(raw);
  const anchors: Array<[number, number]> = [];
  const usedCols = new Set<number>();

  // Keep col 0 and col CHUNK_W-1 pipe-free, reject floor-embedded tops (r >= GAMEPLAY_H - 2),
  // and require non-pipe solid support beneath (matches src/tile_vocab.py:repair_pipes 1:1!)
  for (let r = 1; r < GAMEPLAY_H - 2; r++) {
    for (let c = 1; c < CHUNK_W - 2; c++) {
      if (usedCols.has(c) || usedCols.has(c + 1)) continue;
      const tL = out[idx(r, c)];
      const tR = out[idx(r, c + 1)];
      if (tL === Tile.PipeTL && (tR === Tile.PipeTR || tR === Tile.Sky)) {
        const hasGroundBase =
          (out[idx(GAMEPLAY_H - 1, c)] === Tile.Ground && out[idx(GAMEPLAY_H - 1, c + 1)] === Tile.Ground) ||
          (out[idx(GAMEPLAY_H - 2, c)] === Tile.Ground && out[idx(GAMEPLAY_H - 2, c + 1)] === Tile.Ground);
        let hasNonPipeSupport = false;
        const maxR = Math.min(GAMEPLAY_H, r + 6);
        for (let rr = r + 1; rr < maxR; rr++) {
          const sL = out[idx(rr, c)];
          const sR = out[idx(rr, c + 1)];
          if (isSolidTile(sL) && !isPipeTile(sL) && isSolidTile(sR) && !isPipeTile(sR)) {
            hasNonPipeSupport = true;
            break;
          }
        }
        if (hasGroundBase || hasNonPipeSupport) {
          anchors.push([r, c]);
          usedCols.add(c);
          usedCols.add(c + 1);
        }
      }
    }
  }

  for (let i = 0; i < out.length; i++) {
    if (isPipeTile(out[i])) out[i] = Tile.Sky;
  }

  const minPipeTopRow = GAMEPLAY_H - 2 - 4; // Max pipe height = 4 tiles (64 px < 71 px 60-Hz peak)
  for (const [rawR, c] of anchors) {
    const r = Math.max(minPipeTopRow, rawR);
    if (r >= GAMEPLAY_H - 2) continue;
    out[idx(r, c)] = Tile.PipeTL;
    out[idx(r, c + 1)] = Tile.PipeTR;
    for (let rr = r + 1; rr < GAMEPLAY_H; rr++) {
      if (out[idx(rr, c)] === Tile.Ground && out[idx(rr, c + 1)] === Tile.Ground) {
        break;
      }
      out[idx(rr, c)] = Tile.PipeBL;
      out[idx(rr, c + 1)] = Tile.PipeBR;
    }
  }

  return out;
}

/**
 * Guards the boundary between prevChunk and nextChunk so combined pit width across
 * the seam never exceeds 3 tiles (guaranteed jumpable!).
 */
export function enforceSeamSafety(prevChunk: Uint8Array, nextChunk: Uint8Array): Uint8Array {
  const out = repairPipes(nextChunk);

  let prevPit = 0;
  for (let c = CHUNK_W - 1; c >= 0; c--) {
    const solidBottom =
      isSolidTile(prevChunk[idx(GAMEPLAY_H - 1, c)]) ||
      isSolidTile(prevChunk[idx(GAMEPLAY_H - 2, c)]);
    if (!solidBottom) prevPit++;
    else break;
  }

  let nextPit = 0;
  for (let c = 0; c < CHUNK_W; c++) {
    const solidBottom =
      isSolidTile(out[idx(GAMEPLAY_H - 1, c)]) ||
      isSolidTile(out[idx(GAMEPLAY_H - 2, c)]);
    if (!solidBottom) nextPit++;
    else break;
  }

  if (prevPit + nextPit > 3) {
    const bridgeW = Math.min(CHUNK_W, Math.max(2, prevPit + nextPit - 2));
    for (let c = 0; c < bridgeW; c++) {
      out[idx(GAMEPLAY_H - 2, c)] = Tile.Ground;
      out[idx(GAMEPLAY_H - 1, c)] = Tile.Ground;
    }
  }

  // If the previous chunk ended with a pit, guarantee a clean, obstacle-free landing pad on cols 0..2
  // (removing whole pipes across ALL rows 0..GAMEPLAY_H-1 so no floor-row PipeBR can survive and create a 4-tile pit!).
  if (prevPit > 0) {
    for (let c = 0; c < 3; c++) {
      for (let r = 0; r < GAMEPLAY_H; r++) {
        const t = out[idx(r, c)];
        if (isPipeTile(t)) {
          const leftC = t === Tile.PipeTL || t === Tile.PipeBL ? c : c - 1;
          for (let pr = 0; pr < GAMEPLAY_H; pr++) {
            if (leftC >= 0 && isPipeTile(out[idx(pr, leftC)])) out[idx(pr, leftC)] = Tile.Sky;
            if (leftC + 1 < CHUNK_W && isPipeTile(out[idx(pr, leftC + 1)])) out[idx(pr, leftC + 1)] = Tile.Sky;
          }
        }
      }
      out[idx(GAMEPLAY_H - 2, c)] = Tile.Ground;
      out[idx(GAMEPLAY_H - 1, c)] = Tile.Ground;
      for (let r = GAMEPLAY_H - 5; r <= GAMEPLAY_H - 3; r++) {
        if (isSolidTile(out[idx(r, c)])) {
          out[idx(r, c)] = Tile.Sky;
        }
      }
    }
  }

  // Cap EVERY pit width across the entire chunk to <= 3 tiles, then widen 1-tile needle islands
  // in a dedicated second pass so bridging >3-tile pits can never leave a 1-tile needle island!
  const floorRow = GAMEPLAY_H - 2;
  const colHasFloor = (col: number): boolean =>
    isSolidTile(out[idx(GAMEPLAY_H - 1, col)]) || isSolidTile(out[idx(floorRow, col)]);

  let pitRun = 0;
  for (let c = 0; c < CHUNK_W; c++) {
    if (!colHasFloor(c)) {
      pitRun++;
      if (pitRun > 3) {
        out[idx(floorRow, c)] = Tile.Ground;
        out[idx(GAMEPLAY_H - 1, c)] = Tile.Ground;
        pitRun = 0;
      }
    } else {
      pitRun = 0;
    }
  }
  for (let c = 1; c < CHUNK_W - 1; c++) {
    if (colHasFloor(c) && !colHasFloor(c - 1) && !colHasFloor(c + 1)) {
      out[idx(floorRow, c + 1)] = Tile.Ground;
      out[idx(GAMEPLAY_H - 1, c + 1)] = Tile.Ground;
    }
  }

  // Anti-Pit-Trap Pass (prevents blind & unfair pit deaths!):
  // 1) Guarantee >= 1 solid takeoff tile before every pipe and >= 2 solid landing tiles after every pipe
  //    (including cross-seam pipes whose right edge sits at prevChunk col 30 or col 31!)
  let prevPipeTRAt30 = false;
  let prevPipeTRAt31 = false;
  for (let r = 0; r < GAMEPLAY_H; r++) {
    if (prevChunk[idx(r, CHUNK_W - 2)] === Tile.PipeTR) prevPipeTRAt30 = true;
    if (prevChunk[idx(r, CHUNK_W - 1)] === Tile.PipeTR) prevPipeTRAt31 = true;
  }
  if (prevPipeTRAt30 || prevPipeTRAt31) {
    const padCols = prevPipeTRAt31 ? 2 : 1;
    for (let cc = 0; cc < padCols; cc++) {
      if (!isSolidTile(out[idx(floorRow, cc)])) {
        out[idx(floorRow, cc)] = Tile.Ground;
        out[idx(GAMEPLAY_H - 1, cc)] = Tile.Ground;
      }
    }
  }

  for (let c = 0; c < CHUNK_W; c++) {
    let hasPipeTL = false;
    let hasPipeTR = false;
    for (let r = 0; r < GAMEPLAY_H; r++) {
      const t = out[idx(r, c)];
      if (t === Tile.PipeTL) hasPipeTL = true;
      if (t === Tile.PipeTR) hasPipeTR = true;
    }
    if (hasPipeTL && c - 1 >= 0 && !isSolidTile(out[idx(floorRow, c - 1)])) {
      out[idx(floorRow, c - 1)] = Tile.Ground;
      out[idx(GAMEPLAY_H - 1, c - 1)] = Tile.Ground;
    }
    if (hasPipeTR) {
      for (let cc = c + 1; cc <= Math.min(CHUNK_W - 1, c + 2); cc++) {
        if (!isSolidTile(out[idx(floorRow, cc)])) {
          out[idx(floorRow, cc)] = Tile.Ground;
          out[idx(GAMEPLAY_H - 1, cc)] = Tile.Ground;
        }
      }
    }
  }

  // 2) Clear low head-bonk blocks directly above every pit's takeoff lip, opening, and landing lip
  //    (extending to floorRow - 4 = row 8 over >=2-tile pits, without ever removing support beneath a pipe!)
  const canClearNonPipe = (r: number, c: number): boolean => {
    const t = out[idx(r, c)];
    if (!isSolidTile(t) || isPipeTile(t)) return false;
    if (r > 0 && isPipeTile(out[idx(r - 1, c)])) return false;
    return true;
  };

  for (let c = 0; c < CHUNK_W; ) {
    const hasFloor =
      isSolidTile(out[idx(GAMEPLAY_H - 1, c)]) || isSolidTile(out[idx(floorRow, c)]);
    if (!hasFloor) {
      const p0 = c;
      while (
        c < CHUNK_W &&
        !isSolidTile(out[idx(GAMEPLAY_H - 1, c)]) &&
        !isSolidTile(out[idx(floorRow, c)])
      ) {
        c++;
      }
      const p1 = c - 1;
      const pitW = p1 - p0 + 1;
      const topClearRow = Math.max(1, floorRow - (pitW >= 2 ? 4 : 3));
      for (let cc = Math.max(0, p0 - 1); cc <= Math.min(CHUNK_W - 1, p1 + 1); cc++) {
        for (let r = topClearRow; r < floorRow; r++) {
          if (canClearNonPipe(r, cc)) {
            out[idx(r, cc)] = Tile.Sky;
          }
        }
      }
    } else {
      c++;
    }
  }

  // Guarantee no sheer vertical cliff > 3 tiles exists anywhere in the chunk (including across col 0)
  // AND clear low launch headroom before any step-up or pipe.
  // Treats 1-tile unwalkable crawlspaces (solid-sky-solid) as continuous barrier walls!
  const colSurface = (grid: Uint8Array, col: number): number => {
    let top = floorRow;
    for (let r = floorRow - 1; r >= 2; r--) {
      if (isSolidTile(grid[idx(r, col)])) {
        top = r;
      } else if (r - 1 >= 2 && isSolidTile(grid[idx(r - 1, col)])) {
        top = r - 1;
        r--;
      } else {
        break;
      }
    }
    return top;
  };

  const maxStepUp = 3; // 48 px — easily cleared by Giovanni's 71 px 60-Hz discrete jump!
  const prevEdgeTop = colSurface(prevChunk, CHUNK_W - 1);
  for (let c = 0; c < CHUNK_W; c++) {
    let topSolid = colSurface(out, c);
    const prevTop = c === 0 ? prevEdgeTop : colSurface(out, c - 1);

    // If step-up from left neighbor exceeds maxStepUp (prevTop - topSolid > 3), cap the excess
    if (prevTop - topSolid > maxStepUp) {
      const allowedTop = Math.max(floorRow - 4, prevTop - maxStepUp);
      for (let r = topSolid; r < allowedTop; r++) {
        if (canClearNonPipe(r, c)) {
          out[idx(r, c)] = Tile.Sky;
        }
      }
      topSolid = colSurface(out, c);
    }

    // Clear low head-bonk blocks directly above takeoff column c-1 (and crest roof above steep >=2-tile steps)
    if (c > 0 && prevTop > topSolid) {
      const headClearTop = Math.max(1, topSolid - (prevTop - topSolid >= 2 ? 3 : 2));
      for (let r = headClearTop; r < prevTop; r++) {
        if (canClearNonPipe(r, c - 1)) {
          out[idx(r, c - 1)] = Tile.Sky;
        }
      }
      if (prevTop - topSolid >= 2) {
        for (let r = headClearTop; r < topSolid; r++) {
          if (canClearNonPipe(r, c)) {
            out[idx(r, c)] = Tile.Sky;
          }
        }
      }
    }
  }

  // Final pipe-integrity & anti-floating-stem check so no seam edit can ever leave an unpaired or floating pipe!
  for (let r = 0; r < GAMEPLAY_H; r++) {
    for (let c = 0; c < CHUNK_W; c++) {
      const t = out[idx(r, c)];
      if (t === Tile.PipeTL && (c + 1 >= CHUNK_W || out[idx(r, c + 1)] !== Tile.PipeTR)) out[idx(r, c)] = Tile.Sky;
      else if (t === Tile.PipeTR && (c === 0 || out[idx(r, c - 1)] !== Tile.PipeTL)) out[idx(r, c)] = Tile.Sky;
      else if (t === Tile.PipeBL && (c + 1 >= CHUNK_W || out[idx(r, c + 1)] !== Tile.PipeBR)) out[idx(r, c)] = Tile.Sky;
      else if (t === Tile.PipeBR && (c === 0 || out[idx(r, c - 1)] !== Tile.PipeBL)) out[idx(r, c)] = Tile.Sky;
    }
  }
  for (let c = 0; c < CHUNK_W - 1; c++) {
    for (let r = 1; r < GAMEPLAY_H - 1; r++) {
      if (out[idx(r, c)] === Tile.PipeTL && out[idx(r, c + 1)] === Tile.PipeTR) {
        // Re-ground stem down to solid floor if anything beneath became sky
        for (let rr = r + 1; rr < GAMEPLAY_H; rr++) {
          const sL = out[idx(rr, c)];
          const sR = out[idx(rr, c + 1)];
          if (isSolidTile(sL) && !isPipeTile(sL) && isSolidTile(sR) && !isPipeTile(sR)) break;
          out[idx(rr, c)] = Tile.PipeBL;
          out[idx(rr, c + 1)] = Tile.PipeBR;
        }
      }
    }
  }

  return out;
}

/**
 * Kinematic Reachability BFS validator across the full stitched (prevChunk + nextChunk) strip.
 * Seeding from prevChunk's left entry (rather than only its last 8 columns) ensures an
 * unreachable lower cavity under an elevated slab in prevChunk can never mask an upper wall
 * in nextChunk. Enforces full 2-tile vertical body clearance (32 px >= Giovanni's 20 px height).
 */
export function isStitchedPlayable(prevChunk: Uint8Array, nextChunk: Uint8Array): boolean {
  const prevW = CHUNK_W;
  const seedLimit = 8;
  const exitW = 2; // Virtual flat-ground exit pad guarantees col 30/31 walls or roofs can NEVER trap the next chunk!
  const chunkEnd = prevW + CHUNK_W;
  const totalW = chunkEnd + exitW;
  const solid = new Uint8Array(GAMEPLAY_H * totalW);
  const pipeTop = new Uint8Array(GAMEPLAY_H * totalW);

  for (let r = 0; r < GAMEPLAY_H; r++) {
    for (let c = 0; c < prevW; c++) {
      const t = prevChunk[idx(r, c)];
      solid[idx(r, c, totalW)] = isSolidTile(t) ? 1 : 0;
      pipeTop[idx(r, c, totalW)] = t === Tile.PipeTL || t === Tile.PipeTR ? 1 : 0;
    }
    for (let c = 0; c < CHUNK_W; c++) {
      const t = nextChunk[idx(r, c)];
      solid[idx(r, prevW + c, totalW)] = isSolidTile(t) ? 1 : 0;
      pipeTop[idx(r, prevW + c, totalW)] = t === Tile.PipeTL || t === Tile.PipeTR ? 1 : 0;
    }
    if (r >= GAMEPLAY_H - 2) {
      for (let c = 0; c < exitW; c++) {
        solid[idx(r, chunkEnd + c, totalW)] = 1;
      }
    }
  }

  // Giovanni is 20 px tall (> 1 tile = 16 px), so standing at row r on floor r+1 requires
  // BOTH row r AND row r-1 to be non-solid!
  const standable = new Uint8Array(GAMEPLAY_H * totalW);
  for (let r = 1; r < GAMEPLAY_H - 1; r++) {
    for (let c = 0; c < totalW; c++) {
      if (
        !solid[idx(r, c, totalW)] &&
        !solid[idx(r - 1, c, totalW)] &&
        solid[idx(r + 1, c, totalW)]
      ) {
        standable[idx(r, c, totalW)] = 1;
      }
    }
  }

  const visited = new Uint8Array(GAMEPLAY_H * totalW);
  const queueR: number[] = [];
  const queueC: number[] = [];

  // Seed BFS from up to 3 lowest standable columns at prevChunk's left entry
  let seededCols = 0;
  for (let c = 0; c < seedLimit && seededCols < 3; c++) {
    for (let r = GAMEPLAY_H - 2; r >= 1; r--) {
      const k = idx(r, c, totalW);
      if (standable[k]) {
        visited[k] = 1;
        queueR.push(r);
        queueC.push(c);
        seededCols++;
        break;
      }
    }
  }

  let head = 0;
  while (head < queueR.length) {
    const r = queueR[head];
    const c = queueC[head];
    head++;

    if (c >= chunkEnd) return true;

    // Physics-matched kinematic envelope:
    // Giovanni peaks at 4.62 tiles (74 px), allowing 4-tile jumps onto pipe tops (64 px, +10 px margin)
    // and conservative <= 3-tile step-ups on non-pipe cliffs.
    for (let dc = -2; dc <= 4; dc++) {
      const nc = c + dc;
      if (nc < 0 || nc >= totalW) continue;
      for (let dr = -4; dr <= 6; dr++) {
        const nr = r + dr;
        if (nr < 1 || nr >= GAMEPLAY_H - 1) continue;
        const nk = idx(nr, nc, totalW);
        if (!standable[nk] || visited[nk]) continue;
        const isPipeDest = pipeTop[idx(nr + 1, nc, totalW)] === 1;
        const minDr = Math.abs(dc) <= 2 ? (isPipeDest ? -4 : -3) : Math.abs(dc) === 3 ? -2 : -1;
        if (dr < minDr) continue;

        const isStepWalk = Math.abs(dc) === 1 && dr === 0;
        const isAdjClimb = Math.abs(dc) <= 1 && dr < 0;
        // Real discrete 60-Hz peak is 71.0 px (4.44 tiles) and Giovanni is 20 px tall (<= 32 px = 2 tiles):
        // adjacent climbs (|dc| <= 1) and full 4-tile pipe jumps (dr <= -4) clear with 2-tile headroom (nr-1..nr);
        // wider horizontal jumps (|dc| >= 2) require extra arc clearance above min(r, nr).
        const apexR = isStepWalk
          ? r
          : isAdjClimb || dr <= -4
          ? nr
          : Math.max(1, Math.min(r, nr) - (dr < 0 || Math.abs(dc) >= 2 ? 1 : 0));

        // 1) Vertical launch clearance at takeoff col c (full 2-tile body from r up to apexR)
        let blocked = false;
        for (let rr = Math.max(0, apexR - 1); rr <= r; rr++) {
          if (solid[idx(rr, c, totalW)]) {
            blocked = true;
            break;
          }
        }
        if (blocked) continue;

        // 2) Horizontal full-body corridor across [cLo..cHi] at (apexR - 1, apexR),
        //    plus extra ceiling clearance (apexR - 2) across the interior of wide/high jumps!
        const cLo = Math.min(c, nc);
        const cHi = Math.max(c, nc);
        const needHighArc = Math.abs(dc) >= 4 || (Math.abs(dc) === 3 && dr <= -1);
        for (let cc = cLo; cc <= cHi; cc++) {
          if (solid[idx(apexR, cc, totalW)] || (apexR > 0 && solid[idx(apexR - 1, cc, totalW)])) {
            blocked = true;
            break;
          }
          if (needHighArc && cc > cLo && cc < cHi && apexR > 1 && solid[idx(apexR - 2, cc, totalW)]) {
            blocked = true;
            break;
          }
        }
        if (blocked) continue;

        // 3) Vertical descent clearance at landing col nc (from apexR down to nr)
        for (let rr = Math.max(0, apexR - 1); rr <= nr; rr++) {
          if (solid[idx(rr, nc, totalW)]) {
            blocked = true;
            break;
          }
        }
        if (!blocked) {
          visited[nk] = 1;
          queueR.push(nr);
          queueC.push(nc);
        }
      }
    }
  }

  return false;
}

/**
 * Fair, distance-scaling enemy spawner layered cleanly on top of AI-generated static geometry.
 * Places patrolling Walkers on safe flat spans and Pipe-Hoppers on pipe tops at higher difficulty.
 */
export function spawnEnemiesForChunk(
  tiles: Uint8Array,
  chunkIndex: number,
  difficulty: number
): EnemySpawn[] {
  // Chunk 0 is always a safe welcoming runway
  if (chunkIndex === 0) return [];

  const enemies: EnemySpawn[] = [];
  const maxWalkers = Math.min(4, 2 + Math.floor(difficulty * 2.5));
  let lastEnemyCol = 2;

  // 1) Patrolling Walkers on safe 3-wide solid ground/platform stretches
  for (let c = 4; c < CHUNK_W - 3 && enemies.length < maxWalkers; c++) {
    if (c - lastEnemyCol < 6) continue;
    const standR = GAMEPLAY_H - 3;
    const isClear =
      !isSolidTile(tiles[idx(standR, c)]) &&
      !isSolidTile(tiles[idx(standR - 1, c)]) &&
      isSolidTile(tiles[idx(standR + 1, c)]) &&
      isSolidTile(tiles[idx(standR + 1, c - 1)]) &&
      isSolidTile(tiles[idx(standR + 1, c + 1)]);

    if (isClear && (enemies.length === 0 || Math.random() < 0.45 + difficulty * 0.25)) {
      enemies.push({ kind: "walker", col: c, row: standR });
      lastEnemyCol = c;
    }
  }

  // 2) Pipe-Hoppers on pipe tops starting from chunk 1+
  for (let r = 2; r < GAMEPLAY_H - 2; r++) {
    for (let c = 2; c < CHUNK_W - 2; c++) {
      if (tiles[idx(r, c)] === Tile.PipeTL && tiles[idx(r, c + 1)] === Tile.PipeTR) {
        if (Math.random() < 0.45 + difficulty * 0.35) {
          enemies.push({ kind: "hopper", col: c, row: r - 1 });
        }
      }
    }
  }

  // 3) Sky-Flyers (sine-wave winged gliders in open mid-upper sky)
  const maxFlyers = 1 + (difficulty > 0.55 ? 1 : 0);
  let flyersAdded = 0;
  for (let c = 7; c < CHUNK_W - 5 && flyersAdded < maxFlyers; c += 11) {
    const flyRow = 4 + (c % 2); // rows 4..5
    if (
      !isSolidTile(tiles[idx(flyRow, c)]) &&
      !isSolidTile(tiles[idx(flyRow + 1, c)]) &&
      Math.random() < 0.55 + difficulty * 0.35
    ) {
      enemies.push({ kind: "flyer", col: c, row: flyRow });
      flyersAdded++;
    }
  }

  // 4) Sky-Swoopers (high-altitude dive-bombers starting from chunk 2+)
  if (chunkIndex >= 2) {
    for (let c = 14; c < CHUNK_W - 6; c += 14) {
      const swoopRow = 3;
      if (
        !isSolidTile(tiles[idx(swoopRow, c)]) &&
        !isSolidTile(tiles[idx(swoopRow + 1, c)]) &&
        Math.random() < 0.35 + difficulty * 0.4
      ) {
        enemies.push({ kind: "swooper", col: c, row: swoopRow });
        break;
      }
    }
  }

  return enemies;
}

export function makeSafeFlatChunk(): Uint8Array {
  const tiles = new Uint8Array(GAMEPLAY_H * CHUNK_W);
  for (let c = 0; c < CHUNK_W; c++) {
    tiles[idx(GAMEPLAY_H - 2, c)] = Tile.Ground;
    tiles[idx(GAMEPLAY_H - 1, c)] = Tile.Ground;
  }
  // A friendly '?' block + coin arc on the safe chunk
  tiles[idx(9, 10)] = Tile.Brick;
  tiles[idx(9, 11)] = Tile.Question;
  tiles[idx(9, 12)] = Tile.Brick;
  tiles[idx(9, 13)] = Tile.Question;
  tiles[idx(9, 14)] = Tile.Brick;
  for (let c = 18; c <= 22; c++) {
    tiles[idx(9, c)] = Tile.Coin;
  }
  return tiles;
}
