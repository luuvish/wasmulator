// SPDX-License-Identifier: MIT
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import test from "node:test";
import { INPUT_FRAME_BYTES } from "../src/abi/input-frame.js";
import {
  AUDIO_RING_CAPACITY_FRAMES,
  AUDIO_TARGET_WATERMARK_FRAMES,
  createAudioRingSab,
  createInputSlotSab,
  INPUT_SLOT_HEADER_BYTES,
  INPUT_SLOT_SAB_BYTES,
  SabAudioRingBuffer,
  SabInputSlot,
} from "../src/transport/sab-ring-buffer.js";
import {
  computeDrcRatioFromFill,
  detectTransportCapabilities,
} from "../src/transport/transport.js";

interface WorkletProcessorLike {
  port: { onmessage: ((ev: { data: unknown }) => void) | null };
  primed: boolean;
  sabCapacity: number;
  sabWatermark: number;
  portCapacity: number;
  portWatermark: number;
  portUnderruns: number;
  portOverruns: number;
  process(inputs: Float32Array[][], outputs: Float32Array[][]): boolean;
}

function loadAudioWorkletProcessor(): new () => WorkletProcessorLike {
  const src = readFileSync(resolve(process.cwd(), "src/audio/worklet-processor.js"), "utf8");
  let registered: (new () => WorkletProcessorLike) | null = null;
  class BaseAudioWorkletProcessor {
    port: { onmessage: ((ev: { data: unknown }) => void) | null } = { onmessage: null };
  }
  const run = new Function("AudioWorkletProcessor", "registerProcessor", src) as (
    base: typeof BaseAudioWorkletProcessor,
    reg: (name: string, ctor: new () => WorkletProcessorLike) => void,
  ) => void;
  run(BaseAudioWorkletProcessor, (name, ctor) => {
    if (name === "wasmulator-audio-worklet") {
      registered = ctor;
    }
  });
  if (!registered) {
    throw new Error("worklet-processor.js did not register wasmulator-audio-worklet");
  }
  return registered;
}

test("SabAudioRingBuffer handles wrap-around, underrun, mute, and 8192/2048 DRC watermark", () => {
  const sab = createAudioRingSab(AUDIO_RING_CAPACITY_FRAMES, AUDIO_TARGET_WATERMARK_FRAMES, 48000);
  const ring = new SabAudioRingBuffer(sab);

  assert.equal(AUDIO_RING_CAPACITY_FRAMES, 8192);
  assert.equal(AUDIO_TARGET_WATERMARK_FRAMES, 2048);
  assert.equal(ring.capacityFrames, 8192);
  assert.equal(ring.targetWatermarkFrames, 2048);
  assert.equal(ring.availableReadFrames(), 0);

  // Fill and verify wrap-around across multiple writes/reads past 8192-frame boundary
  const chunkFrames = 1200;
  const interleaved = new Float32Array(chunkFrames * 2);
  for (let i = 0; i < chunkFrames; i++) {
    interleaved[i * 2] = i * 0.0005;
    interleaved[i * 2 + 1] = -i * 0.0005;
  }

  for (let round = 0; round < 12; round++) {
    const written = ring.writeStereoInterleaved(interleaved, chunkFrames);
    assert.equal(written, chunkFrames);

    const outL = new Float32Array(chunkFrames);
    const outR = new Float32Array(chunkFrames);
    const read = ring.readDeinterleaved(outL, outR);
    assert.equal(read, chunkFrames);
    assert.ok(Math.abs(outL[200]! - 0.1) < 1e-6);
    assert.ok(Math.abs(outR[200]! + 0.1) < 1e-6);
  }

  // Empty buffer DRC skews up (+0.5%); at 2048 watermark DRC = 1.0; at >=4096 skews down (-0.5%)
  assert.ok(Math.abs(ring.computeDrcRatio(0.005) - 1.005) < 1e-6);
  ring.writeStereoInterleaved(new Float32Array(2048 * 2), 2048);
  assert.ok(Math.abs(ring.computeDrcRatio(0.005) - 1.0) < 1e-6);
  ring.writeStereoInterleaved(new Float32Array(2048 * 2), 2048);
  assert.ok(Math.abs(ring.computeDrcRatio(0.005) - 0.995) < 1e-6);

  // Muted read outputs silence without incrementing underruns
  ring.clear();
  ring.setMuted(true);
  const silL = new Float32Array(128).fill(1);
  const silR = new Float32Array(128).fill(1);
  ring.readDeinterleaved(silL, silR);
  assert.equal(silL[0], 0);
  assert.equal(ring.underruns, 0);
});

test("AudioWorkletProcessor primes to watermark with zero underruns (SAB & MessagePort) and emulator-worker uses pre-write DRC", () => {
  // 1. Verify emulator-worker.ts computes DRC ratio BEFORE writeStereoInterleaved
  const workerSrc = readFileSync(resolve(process.cwd(), "src/worker/emulator-worker.ts"), "utf8");
  const pushFnStart = workerSrc.indexOf("function pushAudioToTransport");
  assert.ok(pushFnStart >= 0);
  const pushFnEnd = workerSrc.indexOf("\n}\n", pushFnStart);
  const pushFnBody = workerSrc.slice(pushFnStart, pushFnEnd);
  const drcIdx = pushFnBody.indexOf("sabAudio.computeDrcRatio(");
  const writeIdx = pushFnBody.indexOf("sabAudio.writeStereoInterleaved(");
  assert.ok(drcIdx > 0 && writeIdx > 0, "pushAudioToTransport must call both computeDrcRatio and writeStereoInterleaved");
  assert.ok(drcIdx < writeIdx, "pre-write DRC must call computeDrcRatio BEFORE writeStereoInterleaved");

  // 2. Mode A (SAB) priming + post-clear re-priming + 20s underrun-free DRC simulation
  const ProcessorCtor = loadAudioWorkletProcessor();
  const sab = createAudioRingSab(AUDIO_RING_CAPACITY_FRAMES, AUDIO_TARGET_WATERMARK_FRAMES, 48000);
  const ring = new SabAudioRingBuffer(sab);
  const proc = new ProcessorCtor();
  proc.port.onmessage?.({ data: { type: "init-sab", audioSab: sab } });

  assert.equal(proc.sabCapacity, 8192);
  assert.equal(proc.sabWatermark, 2048);
  assert.equal(proc.primed, false);

  const outL = new Float32Array(128);
  const outR = new Float32Array(128);

  // Write 1024 frames (< 2048 watermark): worklet must output silence without draining or counting underruns
  const halfChunk = new Float32Array(1024 * 2);
  for (let i = 0; i < 1024; i++) {
    halfChunk[i * 2] = 0.5;
    halfChunk[i * 2 + 1] = -0.25;
  }
  ring.writeStereoInterleaved(halfChunk, 1024);

  for (let q = 0; q < 4; q++) {
    outL.fill(9);
    outR.fill(9);
    proc.process([], [[outL, outR]]);
    assert.equal(proc.primed, false);
    assert.equal(outL[0], 0);
    assert.equal(outR[0], 0);
    assert.equal(ring.availableReadFrames(), 1024, "Priming must not consume frames before reaching watermark");
    assert.equal(ring.underruns, 0, "Priming must not count underruns");
  }

  // Write another 1024 frames (total 2048 == watermark): worklet primes and drains cleanly
  ring.writeStereoInterleaved(halfChunk, 1024);
  proc.process([], [[outL, outR]]);
  assert.equal(proc.primed, true);
  assert.ok(Math.abs(outL[0]! - 0.5) < 1e-6);
  assert.ok(Math.abs(outR[0]! + 0.25) < 1e-6);
  assert.equal(ring.availableReadFrames(), 2048 - 128);
  assert.equal(ring.underruns, 0);

  // Control "clear" resets priming so subsequent startup after pause/reset causes 0 underruns
  proc.port.onmessage?.({ data: { type: "clear" } });
  assert.equal(proc.primed, false);
  assert.equal(ring.availableReadFrames(), 0);
  proc.process([], [[outL, outR]]);
  assert.equal(outL[0], 0);
  assert.equal(ring.underruns, 0);

  // 20-second steady-state simulation at NDS 59.8261 Hz -> 48 kHz with pre-write DRC + jitter
  const sampleBuf = new Float32Array(1024 * 2);
  for (let i = 0; i < 1024; i++) {
    sampleBuf[i * 2] = 0.25;
    sampleBuf[i * 2 + 1] = -0.25;
  }
  const framePeriodMs = (1000 * 560190) / 33513982; // 16.7151 ms (NDS native)
  const quantumMs = (128 / 48000) * 1000; // 2.6667 ms
  let nextFrameMs = 0;
  let nextQuantumMs = 0;
  let fracSamples = 0;
  let minTroughAfterPrime = Number.POSITIVE_INFINITY;

  for (let step = 0; step < 1200; step++) {
    // Advance worklet quanta up to current frame timestamp
    while (nextQuantumMs <= nextFrameMs) {
      proc.process([], [[outL, outR]]);
      nextQuantumMs += quantumMs;
    }
    // Pre-write DRC regulates trough headroom to 2048 frames (~42.7 ms)
    const drc = ring.computeDrcRatio(0.005);
    if (proc.primed) {
      minTroughAfterPrime = Math.min(minTroughAfterPrime, ring.availableReadFrames());
    }
    const exactFrames = (48000 * framePeriodMs * drc) / 1000 + fracSamples;
    const produceFrames = Math.floor(exactFrames);
    fracSamples = exactFrames - produceFrames;
    ring.writeStereoInterleaved(sampleBuf, produceFrames);
    // Inject periodic +/- 4 ms scheduling jitter (including every-6th-frame spike)
    const jitter = step % 6 === 5 ? 4.0 : step % 6 === 0 ? -4.0 : 0;
    nextFrameMs += framePeriodMs + jitter;
  }
  assert.equal(proc.primed, true);
  assert.equal(ring.underruns, 0, "Pre-write DRC + 2048 watermark + priming should yield 0 underruns over 20s");
  assert.equal(ring.overruns, 0, "8192 ring capacity should yield 0 overruns over 20s");
  assert.ok(minTroughAfterPrime >= 1200, `Expected healthy trough headroom >= 1200 frames, got ${minTroughAfterPrime}`);

  // 3. Mode B (MessagePort) priming, fill telemetry, and port "clear" re-priming
  const portProc = new ProcessorCtor();
  const fillReports: Array<{ type: string; fillFrames: number; capacityFrames: number; underruns: number }> = [];
  const fakePort: {
    onmessage: ((ev: { data: unknown }) => void) | null;
    postMessage: (data: { type: string; fillFrames: number; capacityFrames: number; underruns: number }) => void;
  } = {
    onmessage: null,
    postMessage: (data) => fillReports.push(data),
  };
  portProc.port.onmessage?.({
    data: {
      type: "init-port",
      port: fakePort,
      capacityFrames: AUDIO_RING_CAPACITY_FRAMES,
      watermarkFrames: AUDIO_TARGET_WATERMARK_FRAMES,
    },
  });
  assert.equal(portProc.portCapacity, 8192);
  assert.equal(portProc.portWatermark, 2048);
  assert.equal(portProc.primed, false);

  fakePort.onmessage?.({ data: { type: "samples", samples: halfChunk } });
  for (let q = 0; q < 4; q++) {
    outL.fill(7);
    outR.fill(7);
    portProc.process([], [[outL, outR]]);
    assert.equal(outL[0], 0);
    assert.equal(portProc.primed, false);
    assert.equal(portProc.portUnderruns, 0);
  }
  assert.equal(fillReports.length, 1);
  assert.equal(fillReports[0]!.fillFrames, 1024);
  assert.equal(fillReports[0]!.capacityFrames, 8192);

  // Reach 2048 watermark -> primes and outputs samples
  fakePort.onmessage?.({ data: { type: "samples", samples: halfChunk } });
  portProc.process([], [[outL, outR]]);
  assert.equal(portProc.primed, true);
  assert.ok(Math.abs(outL[0]! - 0.5) < 1e-6);
  assert.equal(portProc.portUnderruns, 0);

  // Port "clear" message re-arms priming cleanly
  fakePort.onmessage?.({ data: { type: "clear" } });
  assert.equal(portProc.primed, false);
  portProc.process([], [[outL, outR]]);
  assert.equal(outL[0], 0);
  assert.equal(portProc.portUnderruns, 0);
});

test("SabInputSlot writes and reads tear-free 128-byte InputFrames aligned with Phase 4.5 ABI", () => {
  assert.equal(INPUT_FRAME_BYTES, 128);
  assert.equal(INPUT_SLOT_HEADER_BYTES, 4);
  assert.equal(INPUT_SLOT_SAB_BYTES, 132);

  const sab = createInputSlotSab();
  assert.equal(sab.byteLength, 132);
  const slot = new SabInputSlot(sab);
  const payload = new Uint8Array(INPUT_FRAME_BYTES);
  for (let i = 0; i < INPUT_FRAME_BYTES; i++) payload[i] = (i * 7 + 3) & 0xff;

  slot.write(payload);
  const out = new Uint8Array(INPUT_FRAME_BYTES);
  slot.read(out);
  assert.deepEqual(out, payload);

  // Verify seqlock counter sits at [0..4) and payload occupies [4..132)
  const seq = Atomics.load(new Int32Array(sab, 0, 1), 0);
  assert.equal(seq, 2);
  assert.deepEqual(new Uint8Array(sab, 4, 128), payload);

  // Undersized SAB or read/write buffers throw RangeError cleanly
  assert.throws(() => new SabInputSlot(new SharedArrayBuffer(68)), /too small/);
  assert.throws(() => slot.write(new Uint8Array(64)), /too small/);
  assert.throws(() => slot.read(new Uint8Array(64)), /too small/);
});

test("detectTransportCapabilities selects SAB only when crossOriginIsolated && SharedArrayBuffer", () => {
  assert.equal(
    detectTransportCapabilities({ crossOriginIsolated: true, SharedArrayBuffer }).mode,
    "sab",
  );
  assert.equal(
    detectTransportCapabilities({ crossOriginIsolated: false, SharedArrayBuffer }).mode,
    "transferable",
  );
  assert.equal(
    detectTransportCapabilities({ crossOriginIsolated: true, SharedArrayBuffer: undefined }).mode,
    "transferable",
  );

  // Mode B DRC computation matches Mode A around the 2048-frame watermark
  assert.ok(Math.abs(computeDrcRatioFromFill(2048, 2048, 0.005) - 1.0) < 1e-9);
  assert.ok(Math.abs(computeDrcRatioFromFill(0, 2048, 0.005) - 1.005) < 1e-9);
  assert.ok(Math.abs(computeDrcRatioFromFill(4096, 2048, 0.005) - 0.995) < 1e-9);
});
