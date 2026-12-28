// SPDX-License-Identifier: MIT
import assert from "node:assert/strict";
import test from "node:test";
import { INPUT_FRAME_BYTES } from "../src/abi/input-frame.js";
import {
  AUDIO_RING_CAPACITY_FRAMES,
  AUDIO_TARGET_WATERMARK_FRAMES,
  createAudioRingSab,
  createInputSlotSab,
  SabAudioRingBuffer,
  SabInputSlot,
} from "../src/transport/sab-ring-buffer.js";
import {
  computeDrcRatioFromFill,
  detectTransportCapabilities,
} from "../src/transport/transport.js";

test("SabAudioRingBuffer handles wrap-around, underrun, mute, and DRC watermark", () => {
  const sab = createAudioRingSab(AUDIO_RING_CAPACITY_FRAMES, AUDIO_TARGET_WATERMARK_FRAMES, 48000);
  const ring = new SabAudioRingBuffer(sab);

  assert.equal(ring.capacityFrames, 4096);
  assert.equal(ring.targetWatermarkFrames, 1024);
  assert.equal(ring.availableReadFrames(), 0);

  // Fill slightly above watermark and verify wrap-around across multiple writes/reads
  const chunkFrames = 600;
  const interleaved = new Float32Array(chunkFrames * 2);
  for (let i = 0; i < chunkFrames; i++) {
    interleaved[i * 2] = i * 0.001;
    interleaved[i * 2 + 1] = -i * 0.001;
  }

  for (let round = 0; round < 10; round++) {
    const written = ring.writeStereoInterleaved(interleaved, chunkFrames);
    assert.equal(written, chunkFrames);

    const outL = new Float32Array(chunkFrames);
    const outR = new Float32Array(chunkFrames);
    const read = ring.readDeinterleaved(outL, outR);
    assert.equal(read, chunkFrames);
    assert.ok(Math.abs(outL[100]! - 0.1) < 1e-6);
    assert.ok(Math.abs(outR[100]! + 0.1) < 1e-6);
  }

  // Empty buffer DRC skews up (+0.5% to refill); overfull skews down (-0.5% to drain)
  assert.ok(Math.abs(ring.computeDrcRatio(0.005) - 1.005) < 1e-6);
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

test("SabInputSlot writes and reads tear-free 64-byte InputFrames", () => {
  const slot = new SabInputSlot(createInputSlotSab());
  const payload = new Uint8Array(INPUT_FRAME_BYTES);
  for (let i = 0; i < INPUT_FRAME_BYTES; i++) payload[i] = (i * 7) & 0xff;

  slot.write(payload);
  const out = new Uint8Array(INPUT_FRAME_BYTES);
  slot.read(out);
  assert.deepEqual(out, payload);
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

  // Mode B DRC computation matches Mode A
  assert.ok(Math.abs(computeDrcRatioFromFill(1024, 1024, 0.005) - 1.0) < 1e-9);
  assert.ok(Math.abs(computeDrcRatioFromFill(0, 1024, 0.005) - 1.005) < 1e-9);
  assert.ok(Math.abs(computeDrcRatioFromFill(2048, 1024, 0.005) - 0.995) < 1e-9);
});
