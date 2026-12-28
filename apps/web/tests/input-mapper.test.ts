// SPDX-License-Identifier: MIT
import assert from "node:assert/strict";
import test from "node:test";
import { PAD_BIT, unpackInputFrame } from "../src/abi/input-frame.js";
import { createSystemDescriptor } from "../src/abi/mock-core.js";
import { applyAnalogDeadzone, InputManager } from "../src/input/input-manager.js";
import {
  deriveVirtualPadLayout,
  renderVirtualPadSvgMarkup,
} from "../src/input/virtual-pad-svg.js";

test("InputManager dynamically maps 2P split keyboard + 2 Web Gamepads into InputFrame", () => {
  const nesDesc = createSystemDescriptor("nes");
  const mgr = new InputManager(nesDesc);
  assert.equal(mgr.getBindings().ports.length, 2);

  // P1 keyboard Right + A; P2 keyboard Up + B
  mgr.setKeyState("ArrowRight", true);
  mgr.setKeyState("KeyX", true);
  mgr.setKeyState("KeyI", true);
  mgr.setKeyState("KeyU", true);

  // Simulate 2 connected Web Gamepads adding START on P1 and A on P2
  const makePad = (pressedIndices: number[], axes = [0, 0]) => ({
    buttons: Array.from({ length: 17 }, (_, i) => ({
      pressed: pressedIndices.includes(i),
      value: pressedIndices.includes(i) ? 1 : 0,
    })),
    axes,
  });

  const packed = mgr.samplePacked([makePad([9]), makePad([0])]);
  const decoded = unpackInputFrame(packed);

  assert.equal(decoded.pad0Buttons & PAD_BIT.RIGHT, PAD_BIT.RIGHT);
  assert.equal(decoded.pad0Buttons & PAD_BIT.A, PAD_BIT.A);
  assert.equal(decoded.pad0Buttons & PAD_BIT.START, PAD_BIT.START);

  assert.equal(decoded.pad1Buttons & PAD_BIT.UP, PAD_BIT.UP);
  assert.equal(decoded.pad1Buttons & PAD_BIT.B, PAD_BIT.B);
  assert.equal(decoded.pad1Buttons & PAD_BIT.A, PAD_BIT.A);
});

test("Analog deadzone zeroes drift inside threshold and rescales smoothly to full range", () => {
  assert.deepEqual(applyAnalogDeadzone(0.05, -0.05, 0.15), [0, 0]);
  const [x, y] = applyAnalogDeadzone(1.0, 0.0, 0.15);
  assert.equal(x, 32767);
  assert.equal(y, 0);
});

test("Virtual touch pad generator produces neutral MIT SVG with zero vendor symbols", () => {
  const nesSvg = renderVirtualPadSvgMarkup(createSystemDescriptor("nes"));
  assert.ok(nesSvg.includes('data-btn="UP"'));
  assert.ok(nesSvg.includes('data-btn="A"'));
  assert.ok(nesSvg.includes('data-btn="B"'));

  const pspLayout = deriveVirtualPadLayout(createSystemDescriptor("psp"));
  assert.equal(pspLayout.hasShoulders, true);
  assert.deepEqual(
    pspLayout.actionButtons.map((b) => b.label),
    ["N", "S", "W", "E"],
  );
  const pspSvg = renderVirtualPadSvgMarkup(createSystemDescriptor("psp"));
  // Strictly neutral labels — no proprietary trademark names
  assert.ok(!/nintendo|sony|playstation|famicom|gameboy/i.test(pspSvg));
});
