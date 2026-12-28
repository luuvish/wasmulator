// SPDX-License-Identifier: MIT
import assert from "node:assert/strict";
import test from "node:test";
import {
  computeDisplayViewport,
  createDefaultCalibration,
  generateNtscYiqPalette,
  parsePalFile,
} from "../src/renderer/calibration.js";

test("Display calibration computes 8:7, 1:1, 4:3 PAR and NES 8px overscan crop", () => {
  const cal = createDefaultCalibration();
  cal.overscanCrop = true;
  cal.parMode = "8:7";
  const vpNtsc = computeDisplayViewport(1000, 1000, 256, 240, cal);
  assert.ok(Math.abs(vpNtsc.uvMinY - 8 / 240) < 1e-6);
  assert.ok(Math.abs(vpNtsc.uvMaxY - 232 / 240) < 1e-6);
  const expectedNtscAspect = (256 * (8 / 7)) / 224;
  assert.ok(Math.abs(vpNtsc.width / vpNtsc.height - expectedNtscAspect) < 0.02);

  cal.overscanCrop = false;
  cal.parMode = "1:1";
  const vpSq = computeDisplayViewport(1000, 1000, 256, 240, cal);
  assert.equal(vpSq.uvMinY, 0);
  assert.equal(vpSq.uvMaxY, 1);
  assert.ok(Math.abs(vpSq.width / vpSq.height - 256 / 240) < 0.02);

  cal.parMode = "4:3";
  const vp43 = computeDisplayViewport(1000, 1000, 256, 240, cal);
  assert.ok(Math.abs(vp43.width / vp43.height - 4 / 3) < 0.02);
});

test("Mathematical NTSC YIQ palette and user .pal parser behave cleanly", () => {
  const yiq = generateNtscYiqPalette();
  assert.equal(yiq.byteLength, 192);
  // Color 0x0F is black, color 0x20 is white
  assert.equal(yiq[0x0f * 3], 0);
  assert.equal(yiq[0x0f * 3 + 1], 0);
  assert.equal(yiq[0x0f * 3 + 2], 0);
  assert.ok(yiq[0x20 * 3]! > 230 && yiq[0x20 * 3 + 1]! > 230 && yiq[0x20 * 3 + 2]! > 230);

  // Valid 192B and 1536B .pal files
  const pal192 = new Uint8Array(192).fill(0x55);
  assert.equal(parsePalFile(pal192).byteLength, 192);

  const pal1536 = new Uint8Array(1536);
  pal1536[3] = 0xab;
  const parsed = parsePalFile(pal1536);
  assert.equal(parsed.byteLength, 192);
  assert.equal(parsed[3], 0xab);

  // Invalid sizes rejected
  assert.throws(() => parsePalFile(new Uint8Array(100)));
});
