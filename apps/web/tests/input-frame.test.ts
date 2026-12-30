// SPDX-License-Identifier: MIT
import assert from "node:assert/strict";
import test from "node:test";
import {
  AXIS_INDEX,
  BUTTON_BITS,
  createEmptyInputFrame,
  getAxisValue,
  INPUT_AXES_PER_PORT,
  INPUT_FRAME_BYTES,
  INPUT_FRAME_V1_BYTES,
  INPUT_PORT_COUNT,
  isButtonPressed,
  KeyboardLayoutCode,
  MIC_FLAG,
  packInputFrame,
  PAD_BIT,
  padButtonBit,
  POINTER_FLAG,
  setAxisValue,
  setButtonPressed,
  unpackInputFrame,
  unpackInputFrameV1,
  upgradeInputFrameV1Bytes,
} from "../src/abi/input-frame.js";

test("InputFrame packs and unpacks deterministically matching crates/core/api 128-byte Phase 4.5 layout", () => {
  assert.equal(INPUT_FRAME_BYTES, 128);
  assert.equal(INPUT_FRAME_V1_BYTES, 64);
  assert.equal(INPUT_PORT_COUNT, 4);
  assert.equal(INPUT_AXES_PER_PORT, 6);

  const src = createEmptyInputFrame();
  src.padButtons = [
    BUTTON_BITS.UP | BUTTON_BITS.A | BUTTON_BITS.START | BUTTON_BITS.L2 | BUTTON_BITS.MODE,
    BUTTON_BITS.DOWN | BUTTON_BITS.B | BUTTON_BITS.R2 | BUTTON_BITS.L3,
    BUTTON_BITS.LEFT | BUTTON_BITS.C_UP | BUTTON_BITS.C_RIGHT | BUTTON_BITS.Z,
    BUTTON_BITS.RIGHT | BUTTON_BITS.R3 | BUTTON_BITS.C_DOWN | BUTTON_BITS.C_LEFT,
  ];
  src.padAxes = [
    [-16384, 32767, 100, -200, 12345, 32767],
    [1234, -5678, -32768, 4321, 0, 20000],
    [300, -400, 500, -600, 700, 800],
    [-900, 1000, -1100, 1200, 1300, 1400],
  ];
  src.pointerX = 128;
  src.pointerY = 96;
  src.pointerButtons = 0x01;
  src.pointerFlags = POINTER_FLAG.ACTIVE | (1 << POINTER_FLAG.DISPLAY_ID_SHIFT);
  src.micLevel = 200;
  src.micFlags = MIC_FLAG.SYNTHETIC_BLOW;
  src.keyboardMatrix[0] = 0xa5;
  src.keyboardMatrix[10] = 0x5a;
  src.keyboardMatrix[15] = 0x3c;
  src.keyboardLayout = KeyboardLayoutCode.Korean2Bulsik;
  src.reserved0 = 0;
  src.systemFlags = 0x1234;

  const buf = new Uint8Array(INPUT_FRAME_BYTES);
  buf.fill(0xff); // Verify reserved tail bytes 92..128 are zeroed
  packInputFrame(src, buf, 0);

  // Verify exact little-endian byte offsets matching crates/core/api/src/input.rs
  const dv = new DataView(buf.buffer);
  // 0..16: pad_buttons [u32; 4] LE
  assert.equal(dv.getUint32(0, true), src.padButtons[0]);
  assert.equal(dv.getUint32(4, true), src.padButtons[1]);
  assert.equal(dv.getUint32(8, true), src.padButtons[2]);
  assert.equal(dv.getUint32(12, true), src.padButtons[3]);

  // 16..64: pad_axes [[i16; 6]; 4] LE
  for (let p = 0; p < 4; p++) {
    for (let a = 0; a < 6; a++) {
      const off = 16 + (p * 6 + a) * 2;
      assert.equal(dv.getInt16(off, true), src.padAxes[p]![a], `port ${p} axis ${a} at offset ${off}`);
    }
  }

  // 64..72: pointer + mic
  assert.equal(dv.getInt16(64, true), 128);
  assert.equal(dv.getInt16(66, true), 96);
  assert.equal(buf[68], 1);
  assert.equal(buf[69], src.pointerFlags);
  assert.equal(buf[70], 200);
  assert.equal(buf[71], MIC_FLAG.SYNTHETIC_BLOW);

  // 72..88: keyboard_matrix [u8; 16]
  assert.equal(buf[72], 0xa5);
  assert.equal(buf[82], 0x5a);
  assert.equal(buf[87], 0x3c);

  // 88..92: keyboard_layout, reserved0, system_flags (u16 LE)
  assert.equal(buf[88], KeyboardLayoutCode.Korean2Bulsik);
  assert.equal(buf[89], 0);
  assert.equal(dv.getUint16(90, true), 0x1234);

  // 92..128: reserved 36 zero bytes
  for (let i = 92; i < INPUT_FRAME_BYTES; i++) {
    assert.equal(buf[i], 0, `reserved byte ${i} must be zero`);
  }

  const dst = unpackInputFrame(buf);
  assert.deepEqual(dst.padButtons, src.padButtons);
  assert.deepEqual(dst.padAxes, src.padAxes);
  assert.equal(dst.pointerX, 128);
  assert.equal(dst.pointerY, 96);
  assert.equal(dst.pointerButtons, 1);
  assert.equal(dst.pointerFlags, src.pointerFlags);
  assert.equal(dst.micLevel, 200);
  assert.equal(dst.micFlags, MIC_FLAG.SYNTHETIC_BLOW);
  assert.equal(dst.keyboardMatrix[0], 0xa5);
  assert.equal(dst.keyboardMatrix[10], 0x5a);
  assert.equal(dst.keyboardMatrix[15], 0x3c);
  assert.equal(dst.keyboardLayout, KeyboardLayoutCode.Korean2Bulsik);
  assert.equal(dst.reserved0, 0);
  assert.equal(dst.systemFlags, 0x1234);

  // Verify helper accessors across ports 0..3 and axes 0..5
  assert.equal(isButtonPressed(dst, 2, BUTTON_BITS.Z), true);
  assert.equal(isButtonPressed(dst, 3, BUTTON_BITS.R3), true);
  assert.equal(isButtonPressed(dst, 4, BUTTON_BITS.A), false);
  setButtonPressed(dst, 2, BUTTON_BITS.Z, false);
  assert.equal(isButtonPressed(dst, 2, BUTTON_BITS.Z), false);
  setAxisValue(dst, 3, AXIS_INDEX.RT, 30000);
  assert.equal(getAxisValue(dst, 3, AXIS_INDEX.RT), 30000);
  assert.equal(getAxisValue(dst, 4, 0), 0);
});

test("unpackInputFrameV1 upgrades legacy 64-byte v1 InputFrame into 128-byte v2 cleanly", () => {
  // Build a legacy 64-byte v1 wire buffer manually using v1 offsets
  const v1 = new Uint8Array(INPUT_FRAME_V1_BYTES);
  const dv = new DataView(v1.buffer);
  dv.setUint32(0, BUTTON_BITS.A | BUTTON_BITS.START, true); // pad0_buttons
  dv.setUint32(4, BUTTON_BITS.B | BUTTON_BITS.LEFT, true); // pad1_buttons
  // pad0_axes [LX, LY, RX, RY]
  dv.setInt16(8, -1000, true);
  dv.setInt16(10, 2000, true);
  dv.setInt16(12, -3000, true);
  dv.setInt16(14, 4000, true);
  // pad1_axes [LX, LY, RX, RY]
  dv.setInt16(16, 111, true);
  dv.setInt16(18, -222, true);
  dv.setInt16(20, 333, true);
  dv.setInt16(22, -444, true);
  // pointer + mic
  dv.setInt16(24, -45, true);
  dv.setInt16(26, 90, true);
  v1[28] = 0x03;
  v1[29] = POINTER_FLAG.ACTIVE | POINTER_FLAG.RELATIVE;
  v1[30] = 180;
  v1[31] = MIC_FLAG.LIVE_MIC;
  // keyboard_matrix
  v1[32 + 5] = 0x77;
  v1[48] = KeyboardLayoutCode.Jis;
  v1[49] = 0;
  dv.setUint16(50, 0x00ab, true);
  // Non-zero garbage in legacy v1 reserved tail 52..64 must NOT leak into v2
  for (let i = 52; i < 64; i++) v1[i] = 0xee;

  // Also pass a pre-dirtied `out` struct to prove ports 2..3 and LT/RT are explicitly zeroed
  const dirtyOut = createEmptyInputFrame();
  dirtyOut.padButtons = [0xffffffff, 0xffffffff, 0xdeadbeef, 0xcafebabe];
  dirtyOut.padAxes[0] = [9, 9, 9, 9, 9999, 8888];
  dirtyOut.padAxes[1] = [9, 9, 9, 9, 7777, 6666];
  dirtyOut.padAxes[2] = [1, 2, 3, 4, 5, 6];
  dirtyOut.padAxes[3] = [7, 8, 9, 10, 11, 12];

  const upgraded = unpackInputFrameV1(v1, 0, dirtyOut);
  assert.deepEqual(upgraded.padButtons, [
    BUTTON_BITS.A | BUTTON_BITS.START,
    BUTTON_BITS.B | BUTTON_BITS.LEFT,
    0,
    0,
  ]);
  assert.deepEqual(upgraded.padAxes, [
    [-1000, 2000, -3000, 4000, 0, 0],
    [111, -222, 333, -444, 0, 0],
    [0, 0, 0, 0, 0, 0],
    [0, 0, 0, 0, 0, 0],
  ]);
  assert.equal(upgraded.pointerX, -45);
  assert.equal(upgraded.pointerY, 90);
  assert.equal(upgraded.pointerButtons, 0x03);
  assert.equal(upgraded.pointerFlags, POINTER_FLAG.ACTIVE | POINTER_FLAG.RELATIVE);
  assert.equal(upgraded.micLevel, 180);
  assert.equal(upgraded.micFlags, MIC_FLAG.LIVE_MIC);
  assert.equal(upgraded.keyboardMatrix[5], 0x77);
  assert.equal(upgraded.keyboardLayout, KeyboardLayoutCode.Jis);
  assert.equal(upgraded.systemFlags, 0x00ab);

  // upgradeInputFrameV1Bytes produces a canonical 128-byte buffer with zeroed reserved 92..128
  const rawV2 = upgradeInputFrameV1Bytes(v1);
  assert.equal(rawV2.byteLength, INPUT_FRAME_BYTES);
  for (let i = 92; i < INPUT_FRAME_BYTES; i++) {
    assert.equal(rawV2[i], 0);
  }
  const reparsed = unpackInputFrame(rawV2);
  assert.deepEqual(reparsed.padButtons, upgraded.padButtons);
  assert.deepEqual(reparsed.padAxes, upgraded.padAxes);
  assert.equal(reparsed.systemFlags, 0x00ab);

  assert.throws(() => unpackInputFrameV1(new Uint8Array(63)), /too small/);
  assert.throws(() => unpackInputFrame(new Uint8Array(127)), /too small/);
});

test("BUTTON_BITS and padButtonBit match Rust button_bits 0..=24 and neutral compass aliases", () => {
  assert.equal(PAD_BIT, BUTTON_BITS);
  const expected: ReadonlyArray<readonly [keyof typeof BUTTON_BITS, number]> = [
    ["UP", 1 << 0],
    ["DOWN", 1 << 1],
    ["LEFT", 1 << 2],
    ["RIGHT", 1 << 3],
    ["A", 1 << 4],
    ["B", 1 << 5],
    ["X", 1 << 6],
    ["Y", 1 << 7],
    ["L", 1 << 8],
    ["R", 1 << 9],
    ["SELECT", 1 << 10],
    ["START", 1 << 11],
    ["HOME", 1 << 12],
    ["HOLD", 1 << 13],
    ["LID", 1 << 14],
    ["L2", 1 << 15],
    ["R2", 1 << 16],
    ["L3", 1 << 17],
    ["R3", 1 << 18],
    ["C_UP", 1 << 19],
    ["C_DOWN", 1 << 20],
    ["C_LEFT", 1 << 21],
    ["C_RIGHT", 1 << 22],
    ["Z", 1 << 23],
    ["MODE", 1 << 24],
  ];
  for (const [name, bit] of expected) {
    assert.equal(BUTTON_BITS[name], bit, `BUTTON_BITS.${name} mismatch`);
    assert.equal(padButtonBit(name), bit, `padButtonBit("${name}") mismatch`);
  }

  assert.equal(padButtonBit("N"), BUTTON_BITS.Y);
  assert.equal(padButtonBit("S"), BUTTON_BITS.B);
  assert.equal(padButtonBit("E"), BUTTON_BITS.A);
  assert.equal(padButtonBit("W"), BUTTON_BITS.X);
  assert.equal(padButtonBit("L1"), BUTTON_BITS.L);
  assert.equal(padButtonBit("R1"), BUTTON_BITS.R);
});
