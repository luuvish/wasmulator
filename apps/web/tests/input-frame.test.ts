// SPDX-License-Identifier: MIT
import assert from "node:assert/strict";
import test from "node:test";
import {
  createEmptyInputFrame,
  INPUT_FRAME_BYTES,
  KeyboardLayoutCode,
  MIC_FLAG,
  packInputFrame,
  PAD_BIT,
  padButtonBit,
  POINTER_FLAG,
  unpackInputFrame,
} from "../src/abi/input-frame.js";

test("InputFrame packs and unpacks deterministically matching crates/core-api 64-byte layout", () => {
  const src = createEmptyInputFrame();
  src.pad0Buttons = PAD_BIT.UP | PAD_BIT.A | PAD_BIT.START;
  src.pad1Buttons = PAD_BIT.DOWN | PAD_BIT.B;
  src.pad0Axes = [-16384, 32767, 100, -200];
  src.pad1Axes = [1234, -5678, 0, 0];
  src.pointerX = 128;
  src.pointerY = 96;
  src.pointerButtons = 0x01;
  src.pointerFlags = POINTER_FLAG.ACTIVE | (1 << POINTER_FLAG.DISPLAY_ID_SHIFT);
  src.micLevel = 200;
  src.micFlags = MIC_FLAG.SYNTHETIC_BLOW;
  src.keyboardMatrix[0] = 0xa5;
  src.keyboardMatrix[10] = 0x5a;
  src.keyboardLayout = KeyboardLayoutCode.Korean2Bulsik;
  src.systemFlags = 0x0003;

  const buf = new Uint8Array(INPUT_FRAME_BYTES);
  buf.fill(0xff); // Verify reserved tail bytes are zeroed
  packInputFrame(src, buf, 0);

  // Verify exact byte offsets matching crates/core-api/src/input.rs
  const dv = new DataView(buf.buffer);
  assert.equal(dv.getUint32(0, true), src.pad0Buttons);
  assert.equal(dv.getUint32(4, true), src.pad1Buttons);
  assert.equal(dv.getInt16(8, true), -16384);
  assert.equal(dv.getInt16(10, true), 32767);
  assert.equal(dv.getInt16(16, true), 1234);
  assert.equal(dv.getInt16(24, true), 128);
  assert.equal(dv.getInt16(26, true), 96);
  assert.equal(buf[28], 1);
  assert.equal(buf[29], src.pointerFlags);
  assert.equal(buf[30], 200);
  assert.equal(buf[31], MIC_FLAG.SYNTHETIC_BLOW);
  assert.equal(buf[32], 0xa5);
  assert.equal(buf[42], 0x5a);
  assert.equal(buf[48], KeyboardLayoutCode.Korean2Bulsik);
  assert.equal(buf[49], 0);
  assert.equal(dv.getUint16(50, true), 0x0003);
  for (let i = 52; i < INPUT_FRAME_BYTES; i++) {
    assert.equal(buf[i], 0, `reserved byte ${i} must be zero`);
  }

  const dst = unpackInputFrame(buf);
  assert.equal(dst.pad0Buttons, src.pad0Buttons);
  assert.equal(dst.pad1Buttons, src.pad1Buttons);
  assert.deepEqual(dst.pad0Axes, src.pad0Axes);
  assert.deepEqual(dst.pad1Axes, src.pad1Axes);
  assert.equal(dst.pointerX, 128);
  assert.equal(dst.pointerY, 96);
  assert.equal(dst.pointerButtons, 1);
  assert.equal(dst.pointerFlags, src.pointerFlags);
  assert.equal(dst.micLevel, 200);
  assert.equal(dst.micFlags, MIC_FLAG.SYNTHETIC_BLOW);
  assert.equal(dst.keyboardMatrix[0], 0xa5);
  assert.equal(dst.keyboardMatrix[10], 0x5a);
  assert.equal(dst.keyboardLayout, KeyboardLayoutCode.Korean2Bulsik);
  assert.equal(dst.systemFlags, 3);
});

test("padButtonBit resolves standard and neutral compass aliases matching Rust button_bits", () => {
  assert.equal(padButtonBit("A"), PAD_BIT.A);
  assert.equal(padButtonBit("SELECT"), 1 << 10);
  assert.equal(padButtonBit("START"), 1 << 11);
  assert.equal(padButtonBit("N"), PAD_BIT.Y);
  assert.equal(padButtonBit("S"), PAD_BIT.B);
  assert.equal(padButtonBit("E"), PAD_BIT.A);
  assert.equal(padButtonBit("W"), PAD_BIT.X);
});
