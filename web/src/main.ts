// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Marsmensch <marsmensch+928334@users.noreply.github.com>
/// <reference types="vite/client" />
/**
 * Entry point for Endless Super Giovanni.
 * Wires 60-Hz fixed-timestep game loop, keyboard & touch input, Live-KI-HUD, and Auto-Runner.
 */
import "./style.css";
import { RetroAudio } from "./audio";
import { GameEngine, InputState } from "./engine/physics";
import { GameRenderer } from "./engine/renderer";
import { LiveChunkSneakPeek } from "./engine/sneakPeek";
import { TITLE_MENU_BOUNDS } from "./engine/titleScreen";
import { WorldManager } from "./engine/world";

const canvas = document.getElementById("game-canvas") as HTMLCanvasElement;
const sneakCanvas = document.getElementById("ai-sneak-canvas") as HTMLCanvasElement | null;
const sneakStatus = document.getElementById("sneak-status") as HTMLParagraphElement | null;
const overlay = document.getElementById("overlay") as HTMLDivElement;
const overlayTitle = document.getElementById("overlay-title") as HTMLHeadingElement;
const overlaySubtitle = document.getElementById("overlay-subtitle") as HTMLParagraphElement;
const overlayStats = document.getElementById("overlay-stats") as HTMLDivElement;
const pauseVeil = document.getElementById("pause-veil") as HTMLDivElement | null;
const btnStart = document.getElementById("btn-start") as HTMLButtonElement;
const btnTitle = document.getElementById("btn-title") as HTMLButtonElement;
const btnPause = document.getElementById("btn-pause") as HTMLButtonElement | null;
const btnHelp = document.getElementById("btn-help") as HTMLButtonElement | null;
const btnHelpClose = document.getElementById("btn-help-close") as HTMLButtonElement | null;
const btnAutorun = document.getElementById("btn-autorun") as HTMLButtonElement;
const btnHud = document.getElementById("btn-hud") as HTMLButtonElement;
const btnBgm = document.getElementById("btn-bgm") as HTMLButtonElement | null;
const btnMute = document.getElementById("btn-mute") as HTMLButtonElement;
const btnRestart = document.getElementById("btn-restart") as HTMLButtonElement;
const aiStatusBadge = document.getElementById("ai-status-badge") as HTMLSpanElement | null;
const statChunk = document.getElementById("stat-chunk") as HTMLSpanElement;
const statCombat = document.getElementById("stat-combat") as HTMLSpanElement;
const statPace = document.getElementById("stat-pace") as HTMLSpanElement;
const statInfer = document.getElementById("stat-infer") as HTMLSpanElement;
const statThroughput = document.getElementById("stat-throughput") as HTMLSpanElement;
const statHealth = document.getElementById("stat-health") as HTMLSpanElement;

const audio = new RetroAudio();
const world = new WorldManager();
const engine = new GameEngine(world, audio);
const renderer = new GameRenderer(canvas);
const sneakPeek = sneakCanvas ? new LiveChunkSneakPeek(sneakCanvas) : null;

const reducedMotionQuery = window.matchMedia("(prefers-reduced-motion: reduce)");
renderer.reducedMotion = reducedMotionQuery.matches;
reducedMotionQuery.addEventListener?.("change", (ev) => {
  renderer.reducedMotion = ev.matches;
});

world.onChunkGenerated = (gen, prevChunkTiles) => {
  sneakPeek?.pushChunk(gen, prevChunkTiles);
  if (sneakStatus) {
    const ev = gen.neuralEvent;
    const bossNote =
      ev.bossKind && ev.fx !== "none"
        ? ` · NEURAL ${ev.fx.toUpperCase()} + ${ev.bossKind === "mecha-king" ? "MECHA-KING" : "STORM-WYVERN"}`
        : "";
    if (gen.usedFallback) {
      sneakStatus.textContent = `Fallback bridge Chunk #${gen.chunkIndex} (${gen.biome.toUpperCase()} · diff ${gen.difficulty.toFixed(2)}) — validator retries exhausted`;
    } else {
      sneakStatus.textContent = `Invented Chunk #${gen.chunkIndex} (${gen.biome.toUpperCase()} · diff ${gen.difficulty.toFixed(2)}${bossNote}) — ${gen.inferMs.toFixed(2)} ms WASM · ${gen.validateMs.toFixed(1)} ms check ✓`;
    }
  }
};

// Expose lightweight read-only telemetry hook for browser benchmarks / DevTools
declare global {
  interface Window {
    __GIOVANNI_TELEMETRY__?: () => Record<string, unknown>;
  }
}
window.__GIOVANNI_TELEMETRY__ = () => ({
  running: engine.running,
  paused: engine.paused,
  gameOver: engine.gameOver,
  autoRunner: engine.autoRunner,
  usedAutoRunner: engine.usedAutoRunner,
  autoRecoveries: engine.autoRecoveries,
  fps: Math.round(renderer.fps),
  score: engine.score,
  coins: engine.coins,
  stomps: engine.stomps,
  bossesDefeated: engine.bossesDefeated,
  activeBosses: engine.bosses.length,
  distanceM: engine.distanceM,
  currentChunk: engine.currentChunk,
  maxChunk: engine.maxChunk,
  bestChunk: engine.bestChunk,
  fallFreeChunks: engine.fallFreeChunks,
  elapsedSec: Number(engine.elapsedSec.toFixed(1)),
  ...world.stats,
});

const input: InputState = { left: false, right: false, jump: false, sprint: false };
let onTitleScreen = true;
let titleOption: 0 | 1 = 0; // 0 = 1 PLAYER GAME, 1 = AI AUTO-RUNNER
let titleElapsed = 0;
let helpMode = false;

function setHelpMode(next: boolean): void {
  helpMode = next;
  document.body.classList.toggle("help-mode", helpMode);
  if (btnHelp) {
    btnHelp.setAttribute("aria-pressed", String(helpMode));
  }
}

function setPillLabel(btn: HTMLButtonElement | null, label: string): void {
  if (!btn) return;
  const spans = btn.querySelectorAll("span");
  const labelSpan = spans.length >= 2 ? spans[1] : null;
  if (labelSpan && labelSpan.textContent !== label) {
    labelSpan.textContent = label;
  }
}

function clearInput(): void {
  input.left = false;
  input.right = false;
  input.jump = false;
  input.sprint = false;
}

function toggleBgm(): void {
  if (audio.muted) {
    audio.setMuted(false);
    audio.setBgmEnabled(true);
  } else {
    audio.setBgmEnabled(!audio.bgmEnabled);
  }
  syncButtons();
}

function syncButtons(): void {
  const canPause = engine.running && !engine.gameOver;
  if (btnPause) {
    btnPause.disabled = !canPause;
    btnPause.classList.toggle("active", engine.paused && canPause);
    btnPause.setAttribute("aria-pressed", String(engine.paused && canPause));
    setPillLabel(btnPause, engine.paused && canPause ? "RESUME" : "PAUSE");
  }
  if (pauseVeil) {
    pauseVeil.hidden = !(engine.paused && canPause);
  }

  btnAutorun.classList.toggle("active", engine.autoRunner);
  btnAutorun.setAttribute("aria-pressed", String(engine.autoRunner));
  setPillLabel(btnAutorun, "AUTO-RUN");

  btnHud.classList.toggle("active", renderer.showAiHud);
  btnHud.setAttribute("aria-pressed", String(renderer.showAiHud));
  setPillLabel(btnHud, "HUD");

  if (btnBgm) {
    const bgmOn = audio.bgmEnabled && !audio.muted;
    btnBgm.classList.toggle("active", bgmOn);
    btnBgm.setAttribute("aria-pressed", String(bgmOn));
    setPillLabel(btnBgm, bgmOn ? "BGM ON" : "BGM OFF");
  }

  btnMute.classList.toggle("active", audio.muted);
  btnMute.setAttribute("aria-pressed", String(audio.muted));
  setPillLabel(btnMute, audio.muted ? "MUTED" : "AUDIO");
}

function handleTogglePause(): void {
  if (!engine.running || engine.gameOver) return;
  engine.togglePause();
  accumulator = 0;
  syncButtons();
}

function startGame(autoRunOverride?: boolean): void {
  if (document.activeElement instanceof HTMLElement && document.activeElement !== document.body) {
    document.activeElement.blur();
  }
  clearInput();
  if (typeof autoRunOverride === "boolean") {
    engine.autoRunner = autoRunOverride;
  }
  onTitleScreen = false;
  overlay.hidden = true;
  accumulator = 0;
  sneakPeek?.reset(world.stats.ready);
  if (sneakStatus) {
    sneakStatus.textContent = "Forging Chunk #1 ahead of Giovanni in Web Worker…";
  }
  audio.startGame();
  engine.startNewRun();
  audio.startBgm(world.stats.currentBiome, true);
  syncButtons();
}

function returnToTitle(): void {
  clearInput();
  onTitleScreen = true;
  engine.running = false;
  engine.paused = false;
  engine.gameOver = false;
  audio.stopBgm();
  overlay.hidden = true;
  sneakPeek?.reset(world.stats.backend === "micro-wasm");
  if (sneakStatus) {
    sneakStatus.textContent =
      world.stats.backend === "micro-wasm"
        ? "98.4 KiB Micro-WASM AI ready — press Start to stream live chunks."
        : world.stats.ready
        ? "Fallback bridge active — press Start to run."
        : "Booting 98.4 KiB Micro-WASM Web Worker…";
  }
  titleOption = engine.autoRunner ? 1 : 0;
  syncButtons();
}

function makeStatBox(labelText: string, valueText: string): HTMLDivElement {
  const box = document.createElement("div");
  box.className = "stat-box";
  const label = document.createElement("span");
  label.className = "label";
  label.textContent = labelText;
  const value = document.createElement("span");
  value.className = "value";
  value.textContent = valueText;
  box.append(label, value);
  return box;
}

function setStatusBadgeText(badge: HTMLElement, text: string): void {
  const led = document.createElement("span");
  led.className = "power-led";
  led.setAttribute("aria-hidden", "true");
  const label = document.createElement("span");
  label.className = "power-text";
  label.textContent = text;
  badge.replaceChildren(led, label);
}

function showGameOver(): void {
  overlayTitle.textContent = engine.usedAutoRunner ? "AUTO-RUN ENDED" : "GAME OVER";
  const recordNote = engine.usedAutoRunner ? " (Auto-Run demo — personal best unchanged)" : "";
  overlaySubtitle.textContent = `Giovanni reached Chunk #${engine.maxChunk} (${engine.distanceM}m · Best #${engine.bestChunk}) at ${world.stats.avgInferMs.toFixed(2)} ms avg Micro-WASM inference${recordNote}.`;
  overlayStats.hidden = false;
  overlayStats.replaceChildren(
    makeStatBox("SCORE", String(engine.score)),
    makeStatBox("MAX / BEST CHUNK", `#${engine.maxChunk} / #${engine.bestChunk}`),
    makeStatBox("WASM AVG / P95", `${world.stats.avgInferMs.toFixed(2)} / ${world.stats.p95InferMs.toFixed(2)} ms`),
  );
  btnStart.textContent = "PLAY AGAIN (ENTER)";
  overlay.hidden = false;
  btnStart.focus();
}

world.onReady = (stats) => {
  const isWasm = stats.backend === "micro-wasm";
  sneakPeek?.setReady(isWasm);
  if (isWasm) {
    if (overlay.hidden) {
      overlaySubtitle.textContent = `98.4 KiB zero-dependency Micro-WASM AI (6.9 KiB kernel + 91.5 KiB INT4) loaded in ${stats.modelLoadMs} ms inside Web Worker — ready for live streaming.`;
    }
    if (onTitleScreen && sneakStatus) {
      sneakStatus.textContent = `98.4 KiB Micro-WASM AI ready (${stats.modelLoadMs} ms boot) — press Start to stream live chunks.`;
    }
    if (aiStatusBadge) {
      aiStatusBadge.classList.remove("is-fallback");
      aiStatusBadge.classList.add("is-ready");
      setStatusBadgeText(aiStatusBadge, `WASM READY · ${stats.modelLoadMs}MS`);
    }
  } else {
    if (overlay.hidden) {
      overlaySubtitle.textContent = `Fallback generator active (${stats.initError ?? "Micro-WASM runtime unavailable"}).`;
    }
    if (onTitleScreen && sneakStatus) {
      sneakStatus.textContent = `Fallback bridge active (${stats.initError ?? "Micro-WASM unavailable"}).`;
    }
    if (aiStatusBadge) {
      aiStatusBadge.classList.remove("is-ready");
      aiStatusBadge.classList.add("is-fallback");
      setStatusBadgeText(aiStatusBadge, "FALLBACK ACTIVE");
    }
  }
};

// Boot the Micro-WASM Web Worker strictly AFTER binding onReady & onChunkGenerated!
world.init();

btnStart.addEventListener("click", (e) => {
  if (e.detail > 0) btnStart.blur();
  startGame();
});
btnTitle.addEventListener("click", (e) => {
  if (e.detail > 0) btnTitle.blur();
  returnToTitle();
});
btnRestart.addEventListener("click", (e) => {
  if (e.detail > 0) btnRestart.blur();
  startGame();
});
btnPause?.addEventListener("click", (e) => {
  if (e.detail > 0) btnPause.blur();
  handleTogglePause();
});
pauseVeil?.addEventListener("click", () => {
  handleTogglePause();
});
btnHelp?.addEventListener("click", (e) => {
  if (e.detail > 0) btnHelp.blur();
  setHelpMode(!helpMode);
});
btnHelpClose?.addEventListener("click", (e) => {
  if (e.detail > 0) btnHelpClose.blur();
  setHelpMode(false);
});

// Wire 3-tab Instruction Booklet switcher with WAI-ARIA roving tabindex & Arrow/Home/End navigation
const manualTabs = Array.from(document.querySelectorAll<HTMLButtonElement>(".manual-tab"));
const manualPanels = Array.from(document.querySelectorAll<HTMLElement>(".tab-panel"));
function selectManualTab(tabKey: string, focusTab = false): void {
  for (const tab of manualTabs) {
    const active = tab.dataset.tab === tabKey;
    tab.classList.toggle("is-active", active);
    tab.setAttribute("aria-selected", String(active));
    tab.tabIndex = active ? 0 : -1;
    if (active && focusTab) tab.focus();
  }
  for (const panel of manualPanels) {
    panel.hidden = panel.id !== `tab-panel-${tabKey}`;
  }
}
for (let i = 0; i < manualTabs.length; i++) {
  const tab = manualTabs[i];
  tab.tabIndex = tab.getAttribute("aria-selected") === "true" ? 0 : -1;
  tab.addEventListener("click", () => {
    if (tab.dataset.tab) selectManualTab(tab.dataset.tab);
  });
  tab.addEventListener("keydown", (e) => {
    let nextIdx = -1;
    if (e.code === "ArrowRight") nextIdx = (i + 1) % manualTabs.length;
    else if (e.code === "ArrowLeft") nextIdx = (i - 1 + manualTabs.length) % manualTabs.length;
    else if (e.code === "Home") nextIdx = 0;
    else if (e.code === "End") nextIdx = manualTabs.length - 1;
    if (nextIdx >= 0) {
      e.preventDefault();
      const targetTab = manualTabs[nextIdx];
      if (targetTab.dataset.tab) selectManualTab(targetTab.dataset.tab, true);
    }
  });
}
btnAutorun.addEventListener("click", (e) => {
  if (e.detail > 0) btnAutorun.blur();
  engine.autoRunner = !engine.autoRunner;
  titleOption = engine.autoRunner ? 1 : 0;
  if (engine.autoRunner && !engine.running) startGame(true);
  syncButtons();
});
btnHud.addEventListener("click", (e) => {
  if (e.detail > 0) btnHud.blur();
  renderer.showAiHud = !renderer.showAiHud;
  syncButtons();
});
btnBgm?.addEventListener("click", (e) => {
  if (e.detail > 0) btnBgm.blur();
  toggleBgm();
});
btnMute.addEventListener("click", (e) => {
  if (e.detail > 0) btnMute.blur();
  audio.setMuted(!audio.muted);
  syncButtons();
});

function canvasPoint(e: PointerEvent | MouseEvent): { x: number; y: number } {
  const rect = canvas.getBoundingClientRect();
  return {
    x: ((e.clientX - rect.left) / rect.width) * 480,
    y: ((e.clientY - rect.top) / rect.height) * 224,
  };
}

function hitBox(pt: { x: number; y: number }, box: { x: number; y: number; w: number; h: number }): boolean {
  return pt.x >= box.x && pt.x <= box.x + box.w && pt.y >= box.y && pt.y <= box.y + box.h;
}

canvas.addEventListener("mousemove", (e) => {
  if (!onTitleScreen) {
    canvas.style.cursor = "default";
    return;
  }
  const pt = canvasPoint(e);
  if (hitBox(pt, TITLE_MENU_BOUNDS.item0)) {
    if (titleOption !== 0) {
      titleOption = 0;
      audio.menuMove(true);
    }
    canvas.style.cursor = "pointer";
  } else if (hitBox(pt, TITLE_MENU_BOUNDS.item1)) {
    if (titleOption !== 1) {
      titleOption = 1;
      audio.menuMove(true);
    }
    canvas.style.cursor = "pointer";
  } else {
    canvas.style.cursor = "pointer";
  }
});

canvas.addEventListener("click", (e) => {
  if (document.activeElement instanceof HTMLElement && document.activeElement !== document.body) {
    document.activeElement.blur();
  }
  if (!onTitleScreen) return;
  const pt = canvasPoint(e);
  if (hitBox(pt, TITLE_MENU_BOUNDS.item0)) {
    titleOption = 0;
    startGame(false);
  } else if (hitBox(pt, TITLE_MENU_BOUNDS.item1)) {
    titleOption = 1;
    startGame(true);
  } else {
    startGame(titleOption === 1);
  }
});

window.addEventListener("keydown", (e) => {
  // Modal dialog focus trap when Game Over overlay is visible
  if (!overlay.hidden && e.code === "Tab") {
    const focusables = [btnStart, btnTitle];
    const idx = focusables.indexOf(document.activeElement as HTMLButtonElement);
    e.preventDefault();
    const next = e.shiftKey
      ? focusables[(idx <= 0 ? focusables.length : idx) - 1]
      : focusables[(idx + 1) % focusables.length];
    next.focus();
    return;
  }

  const targetEl = e.target as HTMLElement | null;
  const targetTag = targetEl?.tagName;
  const isTextInput = targetTag === "INPUT" || targetTag === "SELECT" || targetTag === "TEXTAREA";
  const isTabRole = targetEl?.getAttribute("role") === "tab";
  const isNonTextControl =
    targetTag === "BUTTON" || targetTag === "A" || targetTag === "SUMMARY" || isTabRole;

  if (e.code === "Escape") {
    if (e.repeat) return;
    if (helpMode) {
      e.preventDefault();
      setHelpMode(false);
      return;
    }
    if (!onTitleScreen && engine.running && !engine.gameOver) {
      e.preventDefault();
      handleTogglePause();
      return;
    }
    if (!onTitleScreen && engine.gameOver) {
      e.preventDefault();
      returnToTitle();
      return;
    }
  }

  if (isTextInput) return;

  // Let native buttons/links/summaries/tabs handle ONLY their native activation/navigation keys
  // without ever killing gameplay controls (Arrows/WASD/P/R/B/H/M/N/?)!
  if (isNonTextControl) {
    const isNativeActionKey =
      e.code === "Enter" ||
      e.code === "Tab" ||
      (e.code === "Space" && (!engine.running || onTitleScreen || !overlay.hidden));
    const isTabArrowKey =
      isTabRole &&
      (e.code === "ArrowLeft" || e.code === "ArrowRight" || e.code === "Home" || e.code === "End");
    if (isNativeActionKey || isTabArrowKey) {
      return;
    }
  }

  if (e.key === "?" || (e.code === "Slash" && e.shiftKey)) {
    if (e.repeat) return;
    e.preventDefault();
    setHelpMode(!helpMode);
    return;
  }

  if (e.code === "KeyP" && !onTitleScreen && engine.running && !engine.gameOver) {
    if (e.repeat) return;
    e.preventDefault();
    handleTogglePause();
    return;
  }

  if (onTitleScreen) {
    if (e.code === "ArrowUp" || e.code === "KeyW" || e.code === "ArrowDown" || e.code === "KeyS") {
      if (e.repeat) return;
      e.preventDefault();
      titleOption = titleOption === 0 ? 1 : 0;
      audio.menuMove();
      return;
    }
    if (e.code === "Space" || e.code === "Enter") {
      if (e.repeat) return;
      e.preventDefault();
      startGame(titleOption === 1);
      return;
    }
  }

  if (engine.paused) {
    if (e.repeat) return;
    if (e.code === "KeyR") startGame();
    if (e.code === "KeyH") {
      renderer.showAiHud = !renderer.showAiHud;
      syncButtons();
    }
    if (e.code === "KeyB") {
      engine.autoRunner = !engine.autoRunner;
      titleOption = engine.autoRunner ? 1 : 0;
      syncButtons();
    }
    if (e.code === "KeyN") toggleBgm();
    if (e.code === "KeyM") {
      audio.setMuted(!audio.muted);
      syncButtons();
    }
    return;
  }

  if (e.code === "ArrowLeft" || e.code === "KeyA") {
    if (e.code === "ArrowLeft" && engine.running) e.preventDefault();
    input.left = true;
  }
  if (e.code === "ArrowRight" || e.code === "KeyD") {
    if (e.code === "ArrowRight" && engine.running) e.preventDefault();
    input.right = true;
  }
  if (e.code === "ArrowDown" && engine.running) {
    e.preventDefault();
  }
  if (e.code === "Space" || e.code === "ArrowUp" || e.code === "KeyW") {
    if (!engine.running) {
      if (e.code === "Space" && overlay.hidden) {
        if (e.repeat) return;
        e.preventDefault();
        startGame();
      }
      return;
    }
    e.preventDefault();
    input.jump = true;
  }
  if (e.code === "ShiftLeft" || e.code === "ShiftRight") input.sprint = true;
  if (e.repeat) return;
  if (e.code === "Enter" && !engine.running) startGame();
  if (e.code === "KeyR") startGame();
  if (e.code === "KeyH") {
    renderer.showAiHud = !renderer.showAiHud;
    syncButtons();
  }
  if (e.code === "KeyB") {
    engine.autoRunner = !engine.autoRunner;
    titleOption = engine.autoRunner ? 1 : 0;
    if (engine.autoRunner && !engine.running) startGame(true);
    syncButtons();
  }
  if (e.code === "KeyN") toggleBgm();
  if (e.code === "KeyM") {
    audio.setMuted(!audio.muted);
    syncButtons();
  }
});

window.addEventListener("keyup", (e) => {
  if (e.code === "ArrowLeft" || e.code === "KeyA") input.left = false;
  if (e.code === "ArrowRight" || e.code === "KeyD") input.right = false;
  if (e.code === "Space" || e.code === "ArrowUp" || e.code === "KeyW") input.jump = false;
  if (e.code === "ShiftLeft" || e.code === "ShiftRight") input.sprint = false;
});

window.addEventListener("blur", clearInput);

function bindTouch(id: string, key: keyof InputState): void {
  const el = document.getElementById(id);
  if (!el) return;
  const activePointers = new Set<number>();
  el.addEventListener("pointerdown", (e) => {
    e.preventDefault();
    if (!overlay.hidden || engine.paused) return;
    if (!engine.running) {
      startGame();
      return; // Wake tap starts run cleanly without triggering a frame-0 jump or backward walk!
    }
    activePointers.add(e.pointerId);
    try {
      el.setPointerCapture(e.pointerId);
    } catch {
      // ignore if capture unsupported
    }
    input[key] = true;
  });
  const release = (e: PointerEvent) => {
    activePointers.delete(e.pointerId);
    if (activePointers.size === 0) {
      input[key] = false;
    }
  };
  el.addEventListener("pointerup", release);
  el.addEventListener("pointercancel", release);
  el.addEventListener("lostpointercapture", release);
}
bindTouch("touch-left", "left");
bindTouch("touch-right", "right");
bindTouch("touch-sprint", "sprint");
bindTouch("touch-jump", "jump");

// 60-Hz Fixed-Timestep Loop
const FIXED_DT = 1 / 60;
let accumulator = 0;
let lastTime = performance.now();
let frames = 0;
let fpsClock = performance.now();
let shownGameOver = false;

let rafId = 0;
let disposed = false;

function loop(now: number): void {
  if (disposed) return;
  if (document.hidden) {
    lastTime = now;
    rafId = requestAnimationFrame(loop);
    return;
  }
  const delta = Math.min(0.1, (now - lastTime) / 1000);
  lastTime = now;

  if (onTitleScreen) {
    titleElapsed += delta;
    renderer.renderTitle(world, titleElapsed, titleOption, engine.highScore, engine.bestChunk);
  } else {
    if (!engine.paused) {
      accumulator += delta;
      while (accumulator >= FIXED_DT) {
        engine.step(FIXED_DT, input);
        accumulator -= FIXED_DT;
      }
    }

    if (engine.gameOver && !shownGameOver) {
      shownGameOver = true;
      showGameOver();
      syncButtons();
    } else if (!engine.gameOver) {
      shownGameOver = false;
    }

    const alpha = engine.running && !engine.paused ? accumulator / FIXED_DT : 1;
    const tRender = performance.now();
    renderer.render(engine, alpha);
    renderer.lastRenderMs = performance.now() - tRender;
  }

  sneakPeek?.update(now, engine.player.x, engine.running);

  frames++;
  if (now - fpsClock >= 250) {
    renderer.fps = (frames * 1000) / (now - fpsClock);
    frames = 0;
    fpsClock = now;

    const s = world.stats;
    audio.setBiome(s.currentBiome);
    const speedMps = engine.elapsedSec > 0.5 ? engine.distanceM / engine.elapsedSec : 0;
    const throughput = s.avgInferMs > 0 ? Math.round(1000 / s.avgInferMs) : 0;
    const vChunk = `#${engine.maxChunk} / #${engine.bestChunk}`;
    const vCombat = `${engine.stomps} / ${engine.coins}`;
    const vPace = `${speedMps.toFixed(1)} m/s · ${engine.fallFreeChunks} chk`;
    const vInfer = `${s.avgInferMs.toFixed(2)} / ${s.p95InferMs.toFixed(2)} ms`;
    const vThrough =
      throughput > 0
        ? `${throughput} chk/s`
        : s.chunksGenerated > 0 && s.backend === "micro-wasm"
        ? ">10k chk/s"
        : "—";
    const vHealth = `${s.totalRetries} ret · ${s.fallbackCount} fb · ${s.activeChunks} chk`;
    if (statChunk.textContent !== vChunk) statChunk.textContent = vChunk;
    if (statCombat.textContent !== vCombat) statCombat.textContent = vCombat;
    if (statPace.textContent !== vPace) statPace.textContent = vPace;
    if (statInfer.textContent !== vInfer) statInfer.textContent = vInfer;
    if (statThroughput.textContent !== vThrough) statThroughput.textContent = vThrough;
    if (statHealth.textContent !== vHealth) statHealth.textContent = vHealth;
  }

  rafId = requestAnimationFrame(loop);
}

syncButtons();
rafId = requestAnimationFrame(loop);

// Clean teardown on Vite HMR reloads & non-persisted page unload; BFCache-safe suspend/resume!
let suspendedForBfcache = false;

function teardown(): void {
  if (disposed) return;
  disposed = true;
  cancelAnimationFrame(rafId);
  world.dispose();
  audio.dispose();
}

window.addEventListener("visibilitychange", () => {
  if (document.hidden) {
    audio.suspend();
    clearInput();
  } else {
    lastTime = performance.now();
    if (!engine.paused && engine.running && !engine.gameOver) {
      audio.resumeIfActive();
    }
  }
});

window.addEventListener("pagehide", (ev) => {
  if (ev.persisted) {
    suspendedForBfcache = true;
    cancelAnimationFrame(rafId);
    audio.suspend();
    clearInput();
  } else {
    teardown();
  }
});

window.addEventListener("pageshow", (ev) => {
  if ((ev.persisted || suspendedForBfcache) && !disposed) {
    suspendedForBfcache = false;
    lastTime = performance.now();
    accumulator = 0;
    if (!engine.paused && engine.running && !engine.gameOver) {
      audio.resumeIfActive();
    }
    rafId = requestAnimationFrame(loop);
  }
});

if (import.meta.hot) {
  import.meta.hot.dispose(() => {
    teardown();
  });
}

const nesLauncherLink = document.getElementById("nes-launcher-link") as HTMLAnchorElement | null;
const articleGuideLink = document.getElementById("article-guide-link") as HTMLAnchorElement | null;
if (
  (window.location.hostname === "127.0.0.1" || window.location.hostname === "localhost") &&
  (window.location.port === "5173" || window.location.port === "4173")
) {
  if (nesLauncherLink) nesLauncherLink.href = "http://127.0.0.1:4174/launcher/";
  if (articleGuideLink) {
    articleGuideLink.href = "https://mars-llm.github.io/super-giovanni-llm/";
  }
}
