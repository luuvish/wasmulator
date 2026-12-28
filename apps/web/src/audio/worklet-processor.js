// SPDX-License-Identifier: MIT
// AudioWorkletProcessor supporting 48 kHz (and host-adapted sample rates) stereo pull playback
// in both Mode A (SharedArrayBuffer lock-free SPSC ring buffer) and Mode B (Transferable MessagePort).

const HDR_WRITE = 0;
const HDR_READ = 1;
const HDR_CAPACITY = 2;
const HDR_UNDERRUNS = 4;
const HDR_OVERRUNS = 5;
const HDR_MUTED = 6;
const HEADER_BYTES = 32;
const CHANNELS = 2;

class WasmulatorAudioWorkletProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this.mode = "idle";
    this.muted = false;
    this.gain = 1.0;

    // Mode A (SAB)
    this.sabHdr = null;
    this.sabSamples = null;
    this.sabCapacity = 4096;

    // Mode B (MessagePort ring buffer)
    this.audioPort = null;
    this.portCapacity = 4096;
    this.portRing = new Float32Array(4096 * CHANNELS);
    this.portWrite = 0;
    this.portRead = 0;
    this.portUnderruns = 0;
    this.portOverruns = 0;
    this.quantaCounter = 0;

    this.port.onmessage = (ev) => this.handleControlMessage(ev.data);
  }

  handleControlMessage(msg) {
    if (!msg || typeof msg !== "object") return;
    if (msg.type === "init-sab" && msg.audioSab) {
      this.mode = "sab";
      this.sabHdr = new Int32Array(msg.audioSab, 0, 8);
      this.sabCapacity = Atomics.load(this.sabHdr, HDR_CAPACITY) || 4096;
      this.sabSamples = new Float32Array(msg.audioSab, HEADER_BYTES, this.sabCapacity * CHANNELS);
    } else if (msg.type === "init-port" && msg.port) {
      this.mode = "port";
      this.portCapacity = msg.capacityFrames || 4096;
      this.portRing = new Float32Array(this.portCapacity * CHANNELS);
      this.portWrite = 0;
      this.portRead = 0;
      this.portUnderruns = 0;
      this.portOverruns = 0;
      this.audioPort = msg.port;
      this.audioPort.onmessage = (ev) => this.handlePortAudioChunk(ev.data);
    } else if (msg.type === "mute") {
      this.muted = Boolean(msg.muted);
    } else if (msg.type === "clear") {
      this.portRead = this.portWrite;
      if (this.sabHdr) {
        const w = Atomics.load(this.sabHdr, HDR_WRITE);
        Atomics.store(this.sabHdr, HDR_READ, w);
      }
    }
  }

  handlePortAudioChunk(msg) {
    if (!msg) return;
    if (msg.type === "clear") {
      this.portRead = this.portWrite;
      return;
    }
    const samples = msg.samples instanceof Float32Array ? msg.samples : null;
    if (!samples || samples.length < 2) return;
    const frames = samples.length >> 1;
    const cap = this.portCapacity;
    const used = this.portWrite - this.portRead;
    const free = Math.max(0, cap - used);
    const toWrite = Math.min(frames, free);
    if (toWrite < frames) {
      this.portOverruns++;
    }
    for (let i = 0; i < toWrite; i++) {
      const slot = ((this.portWrite + i) % cap) * CHANNELS;
      const src = i * CHANNELS;
      this.portRing[slot] = samples[src];
      this.portRing[slot + 1] = samples[src + 1];
    }
    this.portWrite += toWrite;
  }

  process(_inputs, outputs) {
    const out = outputs[0];
    if (!out || out.length === 0) return true;
    const outL = out[0];
    const outR = out.length > 1 ? out[1] : out[0];
    const frameCount = outL.length;

    const sabMuted = this.sabHdr ? Atomics.load(this.sabHdr, HDR_MUTED) !== 0 : false;
    const targetGain = this.muted || sabMuted ? 0.0 : 1.0;

    if (this.mode === "sab" && this.sabHdr && this.sabSamples) {
      const cap = this.sabCapacity;
      const w = Atomics.load(this.sabHdr, HDR_WRITE);
      const r = Atomics.load(this.sabHdr, HDR_READ);
      const avail = Math.max(0, (w - r) | 0);
      const toRead = Math.min(frameCount, avail);

      for (let i = 0; i < toRead; i++) {
        this.gain += (targetGain - this.gain) * 0.08;
        const slot = (((r + i) % cap) + cap) % cap;
        const base = slot * CHANNELS;
        outL[i] = this.sabSamples[base] * this.gain;
        outR[i] = this.sabSamples[base + 1] * this.gain;
      }
      if (toRead < frameCount) {
        for (let i = toRead; i < frameCount; i++) {
          outL[i] = 0;
          outR[i] = 0;
        }
        if (targetGain > 0) {
          Atomics.add(this.sabHdr, HDR_UNDERRUNS, 1);
        }
      }
      if (toRead > 0) {
        Atomics.store(this.sabHdr, HDR_READ, (r + toRead) | 0);
      }
    } else if (this.mode === "port") {
      const cap = this.portCapacity;
      const avail = Math.max(0, this.portWrite - this.portRead);
      const toRead = Math.min(frameCount, avail);

      for (let i = 0; i < toRead; i++) {
        this.gain += (targetGain - this.gain) * 0.08;
        const slot = ((this.portRead + i) % cap) * CHANNELS;
        outL[i] = this.portRing[slot] * this.gain;
        outR[i] = this.portRing[slot + 1] * this.gain;
      }
      if (toRead < frameCount) {
        for (let i = toRead; i < frameCount; i++) {
          outL[i] = 0;
          outR[i] = 0;
        }
        if (targetGain > 0) {
          this.portUnderruns++;
        }
      }
      this.portRead += toRead;

      // Report DRC fill watermark back to Worker every 4 quanta (~10.7 ms at 48 kHz)
      this.quantaCounter++;
      if (this.quantaCounter >= 4 && this.audioPort) {
        this.quantaCounter = 0;
        this.audioPort.postMessage({
          type: "fill",
          fillFrames: Math.max(0, this.portWrite - this.portRead),
          capacityFrames: cap,
          underruns: this.portUnderruns,
          overruns: this.portOverruns,
        });
      }
    } else {
      outL.fill(0);
      if (outR !== outL) outR.fill(0);
    }

    return true;
  }
}

registerProcessor("wasmulator-audio-worklet", WasmulatorAudioWorkletProcessor);
