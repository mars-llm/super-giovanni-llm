// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Marsmensch <marsmensch+928334@users.noreply.github.com>
// Real-time Sample-Rate-Aware Ring-Buffer AudioWorklet for the Ricoh 2A03 Hardware APU
class NesApuProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this.ringSize = 32768;
    this.ring = new Float32Array(this.ringSize);
    this.rPtr = 0;
    this.wPtr = 0;
    this.muted = false;
    this.muteGain = 1.0;
    this.muteStep = 1.0 / Math.max(1, Math.round(sampleRate * 0.005));
    this.maxBuf = Math.max(2048, Math.round(sampleRate * 0.085));
    this.targetBuf = Math.max(1024, Math.round(sampleRate * 0.035));
    this.lastSample = 0.0;

    this.port.onmessage = (e) => {
      const msg = e.data;
      if (!msg) return;
      if (msg.type === "mute") {
        this.muted = !!msg.value;
        return;
      }
      if (msg.type === "clear") {
        this.rPtr = 0;
        this.wPtr = 0;
        // Keep lastSample so output decays smoothly without an audible DC click!
        return;
      }
      if (msg instanceof Float32Array) {
        const mask = this.ringSize - 1;
        const len = msg.length;
        const avail = (this.wPtr - this.rPtr) & mask;
        // Prevent wrap-around overwrite and bound queue latency across 44.1 / 48 / 96 kHz
        if (avail + len >= this.ringSize - 1 || avail > this.maxBuf) {
          this.rPtr = (this.wPtr - Math.min(avail, this.targetBuf)) & mask;
        }
        for (let i = 0; i < len; i++) {
          this.ring[this.wPtr] = msg[i];
          this.wPtr = (this.wPtr + 1) & mask;
        }
        // Recycle transferable buffer back to main thread (zero per-frame GC allocation)
        this.port.postMessage({ type: "recycle", buf: msg.buffer }, [msg.buffer]);
      }
    };
  }

  process(_inputs, outputs) {
    const out = outputs[0]?.[0];
    if (!out) return true;
    const mask = this.ringSize - 1;
    const targetGain = this.muted ? 0.0 : 1.0;
    for (let i = 0; i < out.length; i++) {
      if (this.rPtr !== this.wPtr) {
        this.lastSample = this.ring[this.rPtr];
        this.rPtr = (this.rPtr + 1) & mask;
      } else {
        this.lastSample *= 0.992;
      }
      if (this.muteGain < targetGain) {
        this.muteGain = Math.min(targetGain, this.muteGain + this.muteStep);
      } else if (this.muteGain > targetGain) {
        this.muteGain = Math.max(targetGain, this.muteGain - this.muteStep);
      }
      out[i] = this.lastSample * this.muteGain;
    }
    return true;
  }
}

registerProcessor("nes-apu-processor", NesApuProcessor);
