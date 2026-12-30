// SPDX-License-Identifier: MIT
// AudioWorkletProcessor supporting 48 kHz (and host-adapted sample rates) stereo pull playback
// in both Mode A (SharedArrayBuffer lock-free SPSC ring buffer) and Mode B (Transferable MessagePort).

const HDR_WRITE = 0;
const HDR_READ = 1;
const HDR_CAPACITY = 2;
const HDR_WATERMARK = 3;
const HDR_UNDERRUNS = 4;
const HDR_OVERRUNS = 5;
const HDR_MUTED = 6;
const HEADER_BYTES = 32;
const CHANNELS = 2;
const DEFAULT_CAPACITY_FRAMES = 8192;
const DEFAULT_WATERMARK_FRAMES = 2048;

class WasmulatorAudioWorkletProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this.mode = "idle";
    this.muted = false;
    this.gain = 1.0;
    this.primed = false;

    // Mode A (SAB)
    this.sabHdr = null;
    this.sabSamples = null;
    this.sabCapacity = DEFAULT_CAPACITY_FRAMES;
    this.sabWatermark = DEFAULT_WATERMARK_FRAMES;

    // Mode B (MessagePort ring buffer)
    this.audioPort = null;
    this.portCapacity = DEFAULT_CAPACITY_FRAMES;
    this.portWatermark = DEFAULT_WATERMARK_FRAMES;
    this.portRing = new Float32Array(DEFAULT_CAPACITY_FRAMES * CHANNELS);
    this.portWrite = 0;
    this.portRead = 0;
    this.portUnderruns = 0;
    this.portOverruns = 0;
    this.quantaCounter = 0;
    this.bridgePortActive = false;

    this.port.onmessage = (ev) => this.handleControlMessage(ev.data);
  }

  handleControlMessage(msg) {
    if (!msg || typeof msg !== "object") return;
    if (msg.type === "init-sab" && msg.audioSab) {
      this.mode = "sab";
      this.primed = false;
      this.sabHdr = new Int32Array(msg.audioSab, 0, 8);
      this.sabCapacity = Atomics.load(this.sabHdr, HDR_CAPACITY) || DEFAULT_CAPACITY_FRAMES;
      this.sabWatermark = Atomics.load(this.sabHdr, HDR_WATERMARK) || DEFAULT_WATERMARK_FRAMES;
      this.sabSamples = new Float32Array(msg.audioSab, HEADER_BYTES, this.sabCapacity * CHANNELS);
    } else if (msg.type === "init-port" && msg.port) {
      this.mode = "port";
      this.primed = false;
      this.portCapacity = msg.capacityFrames || DEFAULT_CAPACITY_FRAMES;
      this.portWatermark = msg.watermarkFrames || DEFAULT_WATERMARK_FRAMES;
      this.portRing = new Float32Array(this.portCapacity * CHANNELS);
      this.portWrite = 0;
      this.portRead = 0;
      this.portUnderruns = 0;
      this.portOverruns = 0;
      this.audioPort = msg.port;
      this.audioPort.onmessage = (ev) => this.handlePortAudioChunk(ev.data);
    } else if (msg.type === "bridge-pcm") {
      this.bridgePortActive = true;
      if (this.mode !== "port") {
        this.mode = "port";
        this.primed = false;
      }
      this.handlePortAudioChunk(msg);
    } else if (msg.type === "mute") {
      this.muted = Boolean(msg.muted);
    } else if (msg.type === "clear") {
      this.primed = false;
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
      this.primed = false;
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
      const watermark = Math.min(cap, this.sabWatermark);
      const w = Atomics.load(this.sabHdr, HDR_WRITE);
      const r = Atomics.load(this.sabHdr, HDR_READ);
      const avail = Math.max(0, (w - r) | 0);

      // Startup / post-clear priming: wait until buffered audio reaches the target
      // watermark once before draining so initial playback starts glitch-free with 0 underruns.
      if (!this.primed) {
        if (avail < watermark) {
          outL.fill(0);
          if (outR !== outL) outR.fill(0);
          return true;
        }
        this.primed = true;
      }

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
      const watermark = Math.min(cap, this.portWatermark);
      const avail = Math.max(0, this.portWrite - this.portRead);

      if (!this.primed && avail < watermark) {
        outL.fill(0);
        if (outR !== outL) outR.fill(0);
      } else {
        this.primed = true;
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
      }

      // Report DRC fill watermark back to Worker (or main-thread Local Native Bridge) every 4 quanta (~10.7 ms at 48 kHz)
      this.quantaCounter++;
      if (this.quantaCounter >= 4) {
        this.quantaCounter = 0;
        const fillReport = {
          type: "fill",
          fillFrames: Math.max(0, this.portWrite - this.portRead),
          capacityFrames: cap,
          underruns: this.portUnderruns,
          overruns: this.portOverruns,
        };
        if (this.audioPort) {
          this.audioPort.postMessage(fillReport);
        }
        if (this.bridgePortActive && this.port && typeof this.port.postMessage === "function") {
          this.port.postMessage({
            type: "bridge-fill",
            fillFrames: fillReport.fillFrames,
            capacityFrames: cap,
          });
        }
      }
    } else {
      outL.fill(0);
      if (outR !== outL) outR.fill(0);
    }

    return true;
  }
}

registerProcessor("wasmulator-audio-worklet", WasmulatorAudioWorkletProcessor);
