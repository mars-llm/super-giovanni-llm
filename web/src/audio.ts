// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Marsmensch <marsmensch+928334@users.noreply.github.com>
/**
 * Procedural 1985 NES 2A03-style 8-bit Audio Engine (Web Audio API).
 * Zero external audio files — authentic 25%/12.5% duty-cycle Pulse waves,
 * Triangle bass, LFSR Noise drums, lookahead scheduler, 4 original biome
 * chiptune themes, plus crisp retro SFX.
 */
import type { BiomeName } from "./ai/types";

interface BiomeTrack {
  bpm: number;
  /** 128 sixteenth-note steps (8 bars): 0 = rest, >0 = MIDI note, -1 = tie/sustain */
  lead: readonly number[];
  /** 128 sixteenth-note steps for 12.5% duty harmony / arpeggio channel */
  arp: readonly number[];
  /** 128 sixteenth-note steps for NES Triangle bassline */
  bass: readonly number[];
  /** 16-step drum pattern repeated each bar: 0=rest, 1=kick, 2=snare, 3=hihat, 4=kick+hat */
  drums: readonly number[];
}

// Helper to precompute MIDI note -> frequency (Hz) once at module load
const MIDI_HZ = new Float32Array(128);
for (let m = 0; m < 128; m++) {
  MIDI_HZ[m] = 440 * Math.pow(2, (m - 69) / 12);
}

// 100% original 1985 8-bit biome compositions (8 bars = 128 sixteenth-note steps each)
const TRACKS: Record<BiomeName, BiomeTrack> = {
  // OVERWORLD (146 BPM, C Major / A Minor / F Major / G Major — bright sunlit adventure)
  overworld: {
    bpm: 146,
    lead: [
      // Bar 1 (C): C5 - E5 - G5 - E5 | A5 - G5 - E5 - D5
      72, 0, 76, 0, 79, -1, 76, 0, 81, 0, 79, 0, 76, 0, 74, 0,
      // Bar 2 (G): D5 - G5 - B5 - A5 | G5 - - - D5 - E5 -
      74, 0, 79, 0, 83, 0, 81, 0, 79, -1, -1, 0, 74, 0, 76, 0,
      // Bar 3 (Am): E5 - A5 - G5 - E5 | C5 - D5 - E5 - - -
      76, 0, 81, 0, 79, 0, 76, 0, 72, 0, 74, 0, 76, -1, 0, 0,
      // Bar 4 (F -> G): F5 - A5 - G5 - F5 | G5 - - - - - 0 0
      77, 0, 81, 0, 79, 0, 77, 0, 79, -1, -1, -1, 74, 0, 0, 0,
      // Bar 5 (C): E5 - G5 - C6 - B5 | A5 - G5 - E5 - C5
      76, 0, 79, 0, 84, 0, 83, 0, 81, 0, 79, 0, 76, 0, 72, 0,
      // Bar 6 (Em): B4 - E5 - G5 - F#5 | G5 - B5 - E5 - - -
      71, 0, 76, 0, 79, 0, 78, 0, 79, 0, 83, 0, 76, -1, 0, 0,
      // Bar 7 (F): A5 - G5 - F5 - E5 | F5 - A5 - C6 - A5
      81, 0, 79, 0, 77, 0, 76, 0, 77, 0, 81, 0, 84, 0, 81, 0,
      // Bar 8 (G7 -> C): G5 - F5 - E5 - D5 | G5 - A5 - B5 - 0 0
      79, 0, 77, 0, 76, 0, 74, 0, 79, 0, 81, 0, 83, 0, 79, 0,
    ],
    arp: [
      // Sparkling 12.5% duty chord arpeggios matching each bar's harmony
      60, 64, 67, 64, 60, 64, 67, 64, 60, 64, 67, 72, 67, 64, 60, 64,
      59, 62, 67, 62, 59, 62, 67, 62, 59, 62, 67, 71, 67, 62, 59, 62,
      57, 60, 64, 60, 57, 60, 64, 60, 57, 60, 64, 69, 64, 60, 57, 60,
      53, 57, 60, 57, 53, 57, 60, 65, 55, 59, 62, 67, 62, 59, 55, 59,
      60, 64, 67, 72, 67, 64, 60, 64, 60, 64, 67, 72, 67, 64, 60, 64,
      52, 55, 59, 64, 59, 55, 52, 55, 52, 55, 59, 64, 59, 55, 52, 55,
      53, 57, 60, 65, 60, 57, 53, 57, 53, 57, 60, 65, 60, 57, 53, 57,
      55, 59, 62, 65, 67, 65, 62, 59, 55, 59, 62, 67, 62, 59, 55, 0,
    ],
    bass: [
      // Bouncy NES Triangle octave-walking bass
      48, 0, 36, 0, 48, 0, 40, 0, 43, 0, 48, 0, 43, 0, 40, 0,
      43, 0, 31, 0, 43, 0, 35, 0, 38, 0, 43, 0, 38, 0, 35, 0,
      45, 0, 33, 0, 45, 0, 36, 0, 40, 0, 45, 0, 40, 0, 36, 0,
      41, 0, 36, 0, 41, 0, 45, 0, 43, 0, 38, 0, 43, 0, 47, 0,
      48, 0, 36, 0, 48, 0, 40, 0, 43, 0, 48, 0, 43, 0, 40, 0,
      40, 0, 28, 0, 40, 0, 35, 0, 38, 0, 40, 0, 35, 0, 31, 0,
      41, 0, 29, 0, 41, 0, 36, 0, 45, 0, 41, 0, 36, 0, 33, 0,
      43, 0, 31, 0, 38, 0, 43, 0, 47, 0, 43, 0, 38, 0, 35, 0,
    ],
    drums: [1, 0, 3, 0, 2, 0, 3, 0, 1, 0, 3, 1, 2, 0, 3, 3],
  },

  // UNDERGROUND (128 BPM, C Minor — funky syncopated cavern groove)
  underground: {
    bpm: 128,
    lead: [
      // Bar 1 (Cm)
      60, 0, 63, 0, 67, 0, 0, 63, 65, 0, 63, 0, 60, 0, 0, 0,
      // Bar 2 (Cm -> Fm)
      60, 0, 63, 0, 67, 0, 70, 0, 68, -1, 67, 0, 65, 0, 0, 0,
      // Bar 3 (Ab -> Eb)
      68, 0, 72, 0, 70, 0, 68, 0, 67, 0, 63, 0, 67, 0, 0, 0,
      // Bar 4 (G7)
      65, 0, 63, 0, 62, 0, 65, 0, 67, -1, 0, 0, 59, 0, 0, 0,
      // Bar 5 (Cm high echo)
      72, 0, 75, 0, 79, 0, 0, 75, 77, 0, 75, 0, 72, 0, 0, 0,
      // Bar 6 (Fm)
      77, 0, 75, 0, 72, 0, 68, 0, 70, 0, 68, 0, 65, 0, 0, 0,
      // Bar 7 (Ab -> G)
      68, 0, 67, 0, 65, 0, 63, 0, 62, 0, 65, 0, 67, 0, 71, 0,
      // Bar 8 (Cm turnaround)
      72, 0, 0, 67, 63, 0, 60, 0, 67, 0, 65, 0, 62, 0, 59, 0,
    ],
    arp: [
      0, 0, 55, 0, 0, 0, 51, 0, 0, 0, 55, 0, 51, 0, 0, 0,
      0, 0, 55, 0, 0, 0, 58, 0, 0, 0, 56, 0, 53, 0, 0, 0,
      0, 0, 56, 0, 0, 0, 60, 0, 0, 0, 55, 0, 51, 0, 0, 0,
      0, 0, 53, 0, 0, 0, 50, 0, 55, 0, 59, 0, 55, 0, 0, 0,
      60, 0, 63, 0, 67, 0, 63, 0, 60, 0, 63, 0, 67, 0, 0, 0,
      53, 0, 56, 0, 60, 0, 56, 0, 53, 0, 56, 0, 60, 0, 0, 0,
      56, 0, 60, 0, 63, 0, 60, 0, 55, 0, 59, 0, 62, 0, 59, 0,
      60, 0, 55, 0, 51, 0, 48, 0, 55, 0, 53, 0, 50, 0, 47, 0,
    ],
    bass: [
      36, 0, 36, 0, 39, 0, 41, 0, 43, 0, 0, 41, 39, 0, 36, 0,
      36, 0, 36, 0, 39, 0, 43, 0, 41, 0, 36, 0, 41, 0, 44, 0,
      44, 0, 32, 0, 44, 0, 39, 0, 39, 0, 31, 0, 39, 0, 43, 0,
      43, 0, 31, 0, 38, 0, 41, 0, 43, 0, 38, 0, 35, 0, 31, 0,
      36, 0, 48, 0, 39, 0, 41, 0, 43, 0, 0, 41, 39, 0, 36, 0,
      41, 0, 29, 0, 41, 0, 36, 0, 44, 0, 41, 0, 36, 0, 32, 0,
      44, 0, 32, 0, 39, 0, 36, 0, 43, 0, 38, 0, 35, 0, 31, 0,
      36, 0, 0, 39, 43, 0, 36, 0, 38, 0, 41, 0, 43, 0, 31, 0,
    ],
    drums: [1, 0, 3, 3, 2, 0, 3, 0, 0, 1, 3, 0, 2, 0, 3, 1],
  },

  // NIGHT (138 BPM, G Major / E Minor — twinkling starlight sprint)
  night: {
    bpm: 138,
    lead: [
      // Bar 1 (G)
      79, 0, 83, 0, 86, 0, 83, 0, 81, 0, 79, 0, 76, 0, 74, 0,
      // Bar 2 (Em)
      76, 0, 79, 0, 83, 0, 79, 0, 78, -1, 76, 0, 74, 0, 0, 0,
      // Bar 3 (C)
      72, 0, 76, 0, 79, 0, 84, 0, 83, 0, 81, 0, 79, 0, 76, 0,
      // Bar 4 (D)
      78, 0, 81, 0, 86, -1, 0, 0, 81, 0, 78, 0, 74, 0, 0, 0,
      // Bar 5 (G -> Bm)
      83, 0, 86, 0, 91, 0, 86, 0, 83, 0, 81, 0, 79, 0, 78, 0,
      // Bar 6 (Em -> C)
      79, 0, 83, 0, 88, 0, 86, 0, 84, 0, 83, 0, 81, 0, 79, 0,
      // Bar 7 (Am -> D)
      81, 0, 84, 0, 83, 0, 81, 0, 78, 0, 81, 0, 86, 0, 81, 0,
      // Bar 8 (G turnaround)
      79, -1, 74, 0, 79, 0, 83, 0, 86, 0, 83, 0, 81, 0, 78, 0,
    ],
    arp: [
      67, 71, 74, 79, 74, 71, 67, 71, 67, 71, 74, 79, 74, 71, 67, 71,
      64, 67, 71, 76, 71, 67, 64, 67, 64, 67, 71, 76, 71, 67, 64, 67,
      60, 64, 67, 72, 67, 64, 60, 64, 60, 64, 67, 72, 67, 64, 60, 64,
      62, 66, 69, 74, 69, 66, 62, 66, 62, 66, 69, 74, 69, 66, 62, 66,
      67, 71, 74, 79, 74, 71, 67, 71, 66, 71, 74, 78, 74, 71, 66, 71,
      64, 67, 71, 76, 71, 67, 64, 67, 60, 64, 67, 72, 67, 64, 60, 64,
      57, 60, 64, 69, 64, 60, 57, 60, 62, 66, 69, 74, 69, 66, 62, 66,
      67, 71, 74, 79, 74, 71, 67, 71, 62, 66, 69, 74, 69, 66, 62, 0,
    ],
    bass: [
      43, 0, 31, 0, 43, 0, 38, 0, 43, 0, 31, 0, 38, 0, 43, 0,
      40, 0, 28, 0, 40, 0, 35, 0, 40, 0, 28, 0, 35, 0, 40, 0,
      36, 0, 48, 0, 36, 0, 43, 0, 36, 0, 48, 0, 43, 0, 40, 0,
      38, 0, 50, 0, 38, 0, 45, 0, 38, 0, 45, 0, 42, 0, 38, 0,
      43, 0, 31, 0, 43, 0, 38, 0, 47, 0, 35, 0, 42, 0, 47, 0,
      40, 0, 28, 0, 40, 0, 35, 0, 36, 0, 48, 0, 43, 0, 40, 0,
      45, 0, 33, 0, 45, 0, 40, 0, 38, 0, 50, 0, 45, 0, 42, 0,
      43, 0, 31, 0, 38, 0, 43, 0, 45, 0, 42, 0, 38, 0, 33, 0,
    ],
    drums: [1, 3, 3, 3, 2, 3, 3, 0, 1, 3, 3, 1, 2, 3, 3, 3],
  },

  // CASTLE (154 BPM, D Harmonic Minor — urgent fortress march)
  castle: {
    bpm: 154,
    lead: [
      // Bar 1 (Dm)
      74, 0, 77, 0, 81, -1, 79, 0, 77, 0, 76, 0, 74, 0, 73, 0,
      // Bar 2 (Dm -> A7)
      74, 0, 77, 0, 81, 0, 82, 0, 81, -1, -1, 0, 73, 0, 0, 0,
      // Bar 3 (Bb)
      82, 0, 81, 0, 79, 0, 77, 0, 79, 0, 77, 0, 76, 0, 74, 0,
      // Bar 4 (A7)
      73, 0, 76, 0, 81, -1, 79, 0, 76, 0, 73, 0, 69, 0, 0, 0,
      // Bar 5 (Dm high drive)
      86, 0, 85, 0, 86, 0, 81, 0, 82, 0, 81, 0, 79, 0, 77, 0,
      // Bar 6 (Gm)
      79, 0, 82, 0, 86, 0, 82, 0, 81, 0, 79, 0, 77, 0, 76, 0,
      // Bar 7 (Bb -> A7)
      77, 0, 79, 0, 81, 0, 82, 0, 85, -1, 81, 0, 76, 0, 73, 0,
      // Bar 8 (Dm cadence)
      74, 0, 77, 0, 81, 0, 86, 0, 85, 0, 81, 0, 79, 0, 76, 0,
    ],
    arp: [
      // Relentless 16th-note castle pulse ostinato
      62, 65, 69, 65, 62, 65, 69, 65, 62, 65, 69, 74, 69, 65, 62, 65,
      62, 65, 69, 65, 62, 65, 69, 65, 61, 64, 69, 73, 69, 64, 61, 64,
      58, 62, 65, 70, 65, 62, 58, 62, 58, 62, 65, 70, 65, 62, 58, 62,
      57, 61, 64, 69, 64, 61, 57, 61, 57, 61, 64, 69, 64, 61, 57, 61,
      62, 65, 69, 74, 69, 65, 62, 65, 62, 65, 69, 74, 69, 65, 62, 65,
      55, 58, 62, 67, 62, 58, 55, 58, 55, 58, 62, 67, 62, 58, 55, 58,
      58, 62, 65, 70, 65, 62, 58, 62, 57, 61, 64, 69, 64, 61, 57, 61,
      62, 65, 69, 74, 69, 65, 62, 65, 61, 64, 69, 73, 69, 64, 61, 64,
    ],
    bass: [
      38, 38, 50, 38, 38, 38, 50, 38, 38, 38, 50, 38, 45, 0, 41, 0,
      38, 38, 50, 38, 38, 38, 50, 38, 45, 45, 33, 45, 43, 0, 40, 0,
      46, 46, 34, 46, 46, 46, 34, 46, 46, 46, 34, 46, 41, 0, 38, 0,
      45, 45, 33, 45, 45, 45, 33, 45, 45, 0, 40, 0, 37, 0, 33, 0,
      38, 38, 50, 38, 38, 38, 50, 38, 38, 38, 50, 38, 45, 0, 41, 0,
      43, 43, 31, 43, 43, 43, 31, 43, 43, 43, 31, 43, 38, 0, 34, 0,
      46, 46, 34, 46, 41, 41, 34, 41, 45, 45, 33, 45, 40, 0, 37, 0,
      38, 38, 50, 38, 45, 0, 41, 0, 45, 45, 33, 45, 37, 0, 40, 0,
    ],
    drums: [1, 3, 1, 3, 2, 3, 1, 3, 1, 3, 1, 1, 2, 3, 2, 3],
  },
};

export class RetroAudio {
  private ctx: AudioContext | null = null;
  private pulse25: PeriodicWave | null = null;
  private pulse12: PeriodicWave | null = null;
  private noiseBuf: AudioBuffer | null = null;
  private bgmGain: GainNode | null = null;
  private bgmFilter: BiquadFilterNode | null = null;
  private masterGain: GainNode | null = null;

  public muted = false;
  public bgmEnabled = true;

  private bgmPlaying = false;
  private bgmPaused = false;
  private bgmBiome: BiomeName = "overworld";
  private pendingBiome: BiomeName = "overworld";
  private bgmStep = 0;
  private nextStepTime = 0;
  private schedulerId: number | null = null;

  private buildPulseWave(ctx: AudioContext, duty: number): PeriodicWave {
    const harmonics = 28;
    const real = new Float32Array(harmonics + 1);
    const imag = new Float32Array(harmonics + 1);
    for (let n = 1; n <= harmonics; n++) {
      // Exact Fourier series for a pulse wave of given duty cycle (0.25 or 0.125)
      imag[n] = (2 / (n * Math.PI)) * Math.sin(n * Math.PI * duty);
    }
    return ctx.createPeriodicWave(real, imag, { disableNormalization: false });
  }

  private ensureContext(): AudioContext | null {
    if (this.muted) return null;
    if (!this.ctx && typeof AudioContext !== "undefined") {
      try {
        const ctx = new AudioContext();
        this.ctx = ctx;
        this.pulse25 = this.buildPulseWave(ctx, 0.25);
        this.pulse12 = this.buildPulseWave(ctx, 0.125);

        // Pre-bake 0.5 s LFSR-like crisp 8-bit noise buffer once
        const len = Math.floor(ctx.sampleRate * 0.5);
        const buf = ctx.createBuffer(1, len, ctx.sampleRate);
        const ch = buf.getChannelData(0);
        let lfsr = 0x7fff;
        for (let i = 0; i < len; i++) {
          // Hold each LFSR sample for 2 audio frames for gritty 1985 2A03 noise texture
          if ((i & 1) === 0) {
            const bit = ((lfsr >> 0) ^ (lfsr >> 1)) & 1;
            lfsr = (lfsr >> 1) | (bit << 14);
          }
          ch[i] = (lfsr & 1) ? 0.8 : -0.8;
        }
        this.noiseBuf = buf;

        // Master gain silences all SFX+BGM cleanly on mute without freezing stale lookahead notes
        const master = ctx.createGain();
        master.gain.value = this.muted ? 0.0001 : 1.0;
        master.connect(ctx.destination);
        this.masterGain = master;

        // Warm CRT-speaker lowpass + master BGM bus (keeps SFX crisp on top)
        const filter = ctx.createBiquadFilter();
        filter.type = "lowpass";
        filter.frequency.value = 5200;
        const gain = ctx.createGain();
        gain.gain.value = this.bgmEnabled && !this.muted ? 0.12 : 0.0001;
        filter.connect(gain);
        gain.connect(master);
        this.bgmFilter = filter;
        this.bgmGain = gain;
      } catch {
        this.ctx = null;
        return null;
      }
    }
    if (this.ctx && this.ctx.state === "suspended") {
      void this.ctx.resume().catch(() => {});
    }
    return this.ctx;
  }

  private syncBgmGain(): void {
    if (!this.ctx || !this.bgmGain) return;
    const now = this.ctx.currentTime;
    const target = this.bgmEnabled && !this.muted && this.bgmPlaying && !this.bgmPaused ? 0.12 : 0.0001;
    this.bgmGain.gain.cancelScheduledValues(now);
    this.bgmGain.gain.setValueAtTime(Math.max(0.0001, this.bgmGain.gain.value), now);
    this.bgmGain.gain.setTargetAtTime(target, now, 0.015);
    if (this.masterGain) {
      this.masterGain.gain.cancelScheduledValues(now);
      this.masterGain.gain.setValueAtTime(Math.max(0.0001, this.masterGain.gain.value), now);
      this.masterGain.gain.setTargetAtTime(this.muted ? 0.0001 : 1.0, now, 0.01);
    }
  }

  setMuted(next: boolean): void {
    this.muted = next;
    if (this.muted) {
      // Stop scheduling & ramp masterGain to 0 instead of freezing stale oscillators via suspend()
      this.stopScheduler();
      this.syncBgmGain();
    } else {
      const ctx = this.ensureContext();
      if (ctx) {
        this.syncBgmGain();
        if (this.bgmPlaying && !this.bgmPaused && this.bgmEnabled) {
          this.nextStepTime = ctx.currentTime + 0.04;
          this.startScheduler();
        }
      }
    }
  }

  setBgmEnabled(next: boolean): void {
    this.bgmEnabled = next;
    if (!this.bgmEnabled) {
      this.stopScheduler();
      this.syncBgmGain();
    } else if (this.bgmPlaying && !this.bgmPaused && !this.muted) {
      const ctx = this.ensureContext();
      if (ctx) {
        this.nextStepTime = ctx.currentTime + 0.04;
        this.syncBgmGain();
        this.startScheduler();
      }
    }
  }

  setBiome(biome: BiomeName): void {
    this.pendingBiome = biome;
  }

  startBgm(biome: BiomeName = "overworld", resetPhrase = false): void {
    this.bgmBiome = biome;
    this.pendingBiome = biome;
    if (resetPhrase) this.bgmStep = 0;
    this.bgmPlaying = true;
    this.bgmPaused = false;
    if (this.muted || !this.bgmEnabled) return;
    const ctx = this.ensureContext();
    if (!ctx) return;
    // Slight delay after startGame() fanfare so the melody enters right on the downbeat
    this.nextStepTime = ctx.currentTime + (resetPhrase ? 0.34 : 0.04);
    this.syncBgmGain();
    this.startScheduler();
  }

  stopBgm(): void {
    this.bgmPlaying = false;
    this.bgmPaused = false;
    this.stopScheduler();
    this.syncBgmGain();
  }

  private startScheduler(): void {
    if (this.schedulerId !== null || typeof window === "undefined") return;
    this.schedulerId = window.setInterval(() => this.scheduleAhead(), 25);
  }

  private stopScheduler(): void {
    if (this.schedulerId !== null && typeof window !== "undefined") {
      window.clearInterval(this.schedulerId);
      this.schedulerId = null;
    }
  }

  private scheduleAhead(): void {
    if (!this.bgmPlaying || this.bgmPaused || !this.bgmEnabled || this.muted || !this.ctx || !this.bgmFilter) return;
    if (this.ctx.state !== "running") return;

    const now = this.ctx.currentTime;
    // Recover cleanly if tab resumed after suspension
    if (this.nextStepTime < now - 0.15) {
      this.nextStepTime = now + 0.03;
    }

    const lookahead = 0.12;
    while (this.nextStepTime < now + lookahead) {
      // Switch biome themes cleanly on 16-step bar boundaries
      if ((this.bgmStep & 15) === 0 && this.pendingBiome !== this.bgmBiome) {
        this.bgmBiome = this.pendingBiome;
        this.bgmStep = 0;
      }

      const track = TRACKS[this.bgmBiome];
      const stepDur = 60 / track.bpm / 4; // 16th-note duration
      const step = this.bgmStep & 127;

      // 1. Pulse 1 (25% duty lead melody)
      const leadMidi = track.lead[step];
      if (leadMidi > 0) {
        let lenSteps = 1;
        while (lenSteps < 8 && track.lead[(step + lenSteps) & 127] === -1) {
          lenSteps++;
        }
        this.scheduleBgmVoice(
          MIDI_HZ[leadMidi],
          this.nextStepTime,
          stepDur * (lenSteps === 1 ? 0.84 : lenSteps - 0.1),
          "pulse25",
          0.28
        );
      }

      // 2. Pulse 2 (12.5% duty harmony / arpeggio)
      const arpMidi = track.arp[step];
      if (arpMidi > 0) {
        this.scheduleBgmVoice(MIDI_HZ[arpMidi], this.nextStepTime, stepDur * 0.68, "pulse12", 0.15);
      }

      // 3. Triangle (NES Bassline)
      const bassMidi = track.bass[step];
      if (bassMidi > 0) {
        this.scheduleBgmVoice(MIDI_HZ[bassMidi], this.nextStepTime, stepDur * 0.88, "triangle", 0.44);
      }

      // 4. Noise + Kick Drum Channel
      const drum = track.drums[step & 15];
      if (drum === 1 || drum === 4) this.scheduleKick(this.nextStepTime);
      if (drum === 2) this.scheduleNoiseDrum(this.nextStepTime, 0.065, 1900, "bandpass", 0.22);
      if (drum === 3 || drum === 4) this.scheduleNoiseDrum(this.nextStepTime, 0.028, 6400, "highpass", 0.11);

      this.nextStepTime += stepDur;
      this.bgmStep = (step + 1) & 127;
    }
  }

  private scheduleBgmVoice(
    freq: number,
    when: number,
    dur: number,
    voice: "pulse25" | "pulse12" | "triangle",
    peak: number
  ): void {
    const ctx = this.ctx;
    const dest = this.bgmFilter;
    if (!ctx || !dest) return;
    const osc = ctx.createOscillator();
    const g = ctx.createGain();

    if (voice === "pulse25" && this.pulse25) osc.setPeriodicWave(this.pulse25);
    else if (voice === "pulse12" && this.pulse12) osc.setPeriodicWave(this.pulse12);
    else osc.type = "triangle";

    osc.frequency.setValueAtTime(freq, when);
    // Crisp 8-bit envelope (zero click attack, punchy decay)
    g.gain.setValueAtTime(0.001, when);
    g.gain.linearRampToValueAtTime(peak, when + 0.005);
    if (voice === "triangle") {
      g.gain.setValueAtTime(peak, when + Math.max(0.01, dur - 0.012));
      g.gain.exponentialRampToValueAtTime(0.001, when + dur);
    } else {
      g.gain.exponentialRampToValueAtTime(peak * 0.42, when + dur * 0.72);
      g.gain.exponentialRampToValueAtTime(0.001, when + dur);
    }

    osc.connect(g);
    g.connect(dest);
    osc.onended = () => {
      osc.disconnect();
      g.disconnect();
    };
    osc.start(when);
    osc.stop(when + dur + 0.01);
  }

  private scheduleKick(when: number): void {
    const ctx = this.ctx;
    const dest = this.bgmFilter;
    if (!ctx || !dest) return;
    const osc = ctx.createOscillator();
    const g = ctx.createGain();
    osc.type = "triangle";
    osc.frequency.setValueAtTime(145, when);
    osc.frequency.exponentialRampToValueAtTime(46, when + 0.06);
    g.gain.setValueAtTime(0.001, when);
    g.gain.linearRampToValueAtTime(0.45, when + 0.003);
    g.gain.exponentialRampToValueAtTime(0.001, when + 0.068);
    osc.connect(g);
    g.connect(dest);
    osc.onended = () => {
      osc.disconnect();
      g.disconnect();
    };
    osc.start(when);
    osc.stop(when + 0.075);
  }

  private scheduleNoiseDrum(
    when: number,
    dur: number,
    freq: number,
    filterType: BiquadFilterType,
    peak: number
  ): void {
    const ctx = this.ctx;
    const dest = this.bgmFilter;
    if (!ctx || !dest || !this.noiseBuf) return;
    const src = ctx.createBufferSource();
    src.buffer = this.noiseBuf;
    const filt = ctx.createBiquadFilter();
    filt.type = filterType;
    filt.frequency.setValueAtTime(freq, when);
    const g = ctx.createGain();
    g.gain.setValueAtTime(0.001, when);
    g.gain.linearRampToValueAtTime(peak, when + 0.003);
    g.gain.exponentialRampToValueAtTime(0.001, when + dur);
    src.connect(filt);
    filt.connect(g);
    g.connect(dest);
    src.onended = () => {
      src.disconnect();
      filt.disconnect();
      g.disconnect();
    };
    src.start(when, Math.random() * 0.25, dur + 0.01);
  }

  private tone(
    freqStart: number,
    freqEnd: number,
    duration: number,
    type: OscillatorType = "square",
    gainPeak = 0.09,
    delay = 0,
    onlyIfRunning = false
  ): void {
    if (onlyIfRunning && (!this.ctx || this.ctx.state !== "running")) return;
    const ctx = this.ensureContext();
    if (!ctx || !this.masterGain) return;
    const now = ctx.currentTime + delay;
    const osc = ctx.createOscillator();
    const gain = ctx.createGain();
    if (type === "square" && this.pulse25) {
      osc.setPeriodicWave(this.pulse25);
    } else {
      osc.type = type;
    }
    osc.frequency.setValueAtTime(freqStart, now);
    if (freqEnd !== freqStart) {
      osc.frequency.exponentialRampToValueAtTime(Math.max(40, freqEnd), now + duration);
    }
    gain.gain.setValueAtTime(0.001, now);
    gain.gain.linearRampToValueAtTime(gainPeak, now + 0.003);
    gain.gain.exponentialRampToValueAtTime(0.001, now + duration);
    osc.connect(gain);
    gain.connect(this.masterGain);
    osc.onended = () => {
      osc.disconnect();
      gain.disconnect();
    };
    osc.start(now);
    osc.stop(now + duration + 0.01);
  }

  suspend(): void {
    this.stopScheduler();
    this.syncBgmGain();
    if (this.ctx && this.ctx.state === "running") {
      void this.ctx.suspend().catch(() => {});
    }
  }

  resumeIfActive(): void {
    if (this.muted) return;
    if (this.ctx && this.ctx.state === "suspended") {
      void this.ctx.resume().catch(() => {});
    }
    if (this.bgmPlaying && !this.bgmPaused && this.bgmEnabled) {
      const ctx = this.ensureContext();
      if (ctx) {
        this.nextStepTime = ctx.currentTime + 0.04;
        this.syncBgmGain();
        this.startScheduler();
      }
    }
  }

  dispose(): void {
    this.stopBgm();
    if (this.ctx) {
      void this.ctx.close();
      this.ctx = null;
      this.masterGain = null;
      this.bgmGain = null;
      this.bgmFilter = null;
      this.pulse25 = null;
      this.pulse12 = null;
      this.noiseBuf = null;
    }
  }

  jump(): void {
    this.tone(240, 640, 0.13, "square", 0.075);
  }

  coin(): void {
    this.tone(988, 988, 0.06, "square", 0.075, 0);
    this.tone(1319, 1319, 0.16, "square", 0.075, 0.06);
  }

  bump(): void {
    this.tone(180, 90, 0.08, "triangle", 0.12);
  }

  brickBreak(): void {
    this.tone(260, 80, 0.11, "sawtooth", 0.09);
  }

  stomp(): void {
    this.tone(520, 140, 0.12, "square", 0.09);
    this.tone(420, 740, 0.08, "square", 0.065, 0.05);
  }

  /** Authentic 1985 2A03 Noise-channel thunder / seismic stomp rumble (zero extra buffers!) */
  thunder(): void {
    const ctx = this.ensureContext();
    if (!ctx || !this.noiseBuf || !this.masterGain) return;
    const now = ctx.currentTime;
    const src = ctx.createBufferSource();
    src.buffer = this.noiseBuf;
    const filt = ctx.createBiquadFilter();
    filt.type = "lowpass";
    filt.frequency.setValueAtTime(920, now);
    filt.frequency.exponentialRampToValueAtTime(160, now + 0.28);
    const g = ctx.createGain();
    g.gain.setValueAtTime(0.001, now);
    g.gain.linearRampToValueAtTime(0.16, now + 0.004);
    g.gain.exponentialRampToValueAtTime(0.001, now + 0.3);
    src.connect(filt);
    filt.connect(g);
    g.connect(this.masterGain);
    src.onended = () => {
      src.disconnect();
      filt.disconnect();
      g.disconnect();
    };
    src.start(now, 0, 0.31);
    this.tone(110, 44, 0.16, "triangle", 0.14);
  }

  bossHit(): void {
    this.thunder();
    this.tone(620, 220, 0.14, "square", 0.09);
    this.tone(440, 880, 0.1, "square", 0.075, 0.06);
  }

  bossKo(): void {
    this.thunder();
    this.tone(523, 523, 0.07, "square", 0.09, 0);
    this.tone(659, 659, 0.07, "square", 0.09, 0.06);
    this.tone(784, 784, 0.07, "square", 0.09, 0.12);
    this.tone(1047, 1319, 0.22, "square", 0.095, 0.18);
  }

  menuMove(fromHover = false): void {
    this.tone(660, 880, 0.05, "square", 0.06, 0, fromHover);
  }

  startGame(): void {
    this.tone(523, 523, 0.07, "square", 0.08, 0);
    this.tone(659, 659, 0.07, "square", 0.08, 0.07);
    this.tone(784, 784, 0.07, "square", 0.08, 0.14);
    this.tone(1047, 1047, 0.18, "square", 0.08, 0.21);
  }

  pause(paused: boolean): void {
    this.bgmPaused = paused;
    if (paused) {
      this.stopScheduler();
      this.syncBgmGain();
      this.tone(659, 659, 0.055, "square", 0.07, 0);
      this.tone(523, 523, 0.09, "square", 0.07, 0.06);
    } else {
      this.tone(523, 523, 0.055, "square", 0.07, 0);
      this.tone(659, 659, 0.09, "square", 0.07, 0.06);
      if (this.bgmPlaying && this.bgmEnabled && !this.muted && this.ctx) {
        this.nextStepTime = this.ctx.currentTime + 0.14;
        this.syncBgmGain();
        this.startScheduler();
      }
    }
  }

  gameOver(): void {
    this.stopBgm();
    this.tone(392, 370, 0.16, "sawtooth", 0.09, 0);
    this.tone(349, 330, 0.16, "sawtooth", 0.09, 0.18);
    this.tone(311, 260, 0.32, "sawtooth", 0.09, 0.36);
  }
}
