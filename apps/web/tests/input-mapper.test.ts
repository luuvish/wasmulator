// SPDX-License-Identifier: MIT
import assert from "node:assert/strict";
import test from "node:test";
import {
  AXIS_INDEX,
  BUTTON_BITS,
  INPUT_FRAME_BYTES,
  PAD_BIT,
  unpackInputFrame,
} from "../src/abi/input-frame.js";
import { createSystemDescriptor } from "../src/abi/mock-core.js";
import {
  createZeroRumbleState,
  SystemId,
  type DisplayDescriptor,
  type RumbleState,
  type SystemDescriptor,
  type VideoSurfaceView,
} from "../src/abi/types.js";
import {
  WasmHybridCore,
  type WasmBridgeMachineInstance,
} from "../src/abi/wasm-loader.js";
import {
  analogTriggerToI16,
  applyAnalogDeadzone,
  GamepadRumbleController,
  InputManager,
  type DualRumbleEffectParams,
  type GamepadLike,
} from "../src/input/input-manager.js";
import {
  deriveVirtualPadLayout,
  renderVirtualPadSvgMarkup,
} from "../src/input/virtual-pad-svg.js";
import {
  computeDualScreenLayout,
  createDefaultCalibration,
  describeSecondaryDisplay,
  mapClientPointToDualScreenTouch,
} from "../src/renderer/calibration.js";
import { WebGl2Backend } from "../src/renderer/webgl2-backend.js";
import { WebGpuBackend } from "../src/renderer/webgpu-backend.js";
import { resolveSecondaryDisplayUiPolicy } from "../src/ui/shell-policy.js";

function makeStandardPad(
  pressedIndices: readonly number[],
  opts: {
    axes?: readonly number[];
    ltValue?: number;
    rtValue?: number;
    buttonCount?: number;
    vibrationActuator?: GamepadLike["vibrationActuator"];
  } = {},
): GamepadLike {
  const count = Math.max(opts.buttonCount ?? 23, 17);
  const buttons = Array.from({ length: count }, (_, i) => {
    const pressed = pressedIndices.includes(i);
    let value = pressed ? 1 : 0;
    if (i === 6 && opts.ltValue !== undefined) value = opts.ltValue;
    if (i === 7 && opts.rtValue !== undefined) value = opts.rtValue;
    return { pressed, value };
  });
  return {
    buttons,
    axes: opts.axes ?? [0, 0, 0, 0],
    vibrationActuator: opts.vibrationActuator,
  };
}

test("InputManager dynamically maps 2P split keyboard + 2 Web Gamepads into 128B InputFrame", () => {
  const nesDesc = createSystemDescriptor("nes");
  const mgr = new InputManager(nesDesc);
  assert.equal(mgr.getBindings().ports.length, 2);

  // P1 keyboard Right + A; P2 keyboard Up + B
  mgr.setKeyState("ArrowRight", true);
  mgr.setKeyState("KeyX", true);
  mgr.setKeyState("KeyI", true);
  mgr.setKeyState("KeyU", true);

  const packed = mgr.samplePacked([makeStandardPad([9]), makeStandardPad([0])]);
  assert.equal(packed.byteLength, INPUT_FRAME_BYTES);
  const decoded = unpackInputFrame(packed);

  assert.equal(decoded.padButtons[0] & PAD_BIT.RIGHT, PAD_BIT.RIGHT);
  assert.equal(decoded.padButtons[0] & PAD_BIT.A, PAD_BIT.A);
  assert.equal(decoded.padButtons[0] & PAD_BIT.START, PAD_BIT.START);

  assert.equal(decoded.padButtons[1] & PAD_BIT.UP, PAD_BIT.UP);
  assert.equal(decoded.padButtons[1] & PAD_BIT.B, PAD_BIT.B);
  assert.equal(decoded.padButtons[1] & PAD_BIT.A, PAD_BIT.A);
  assert.equal(decoded.padButtons[2], 0);
  assert.equal(decoded.padButtons[3], 0);
});

test("InputManager polls up to 4 Web Gamepads mapping 6 axes (LX/LY/RX/RY/LT/RT) and extended buttons", () => {
  // 4P analog descriptor (covering N64/DC/PS1 4P style extended controls)
  const fourPlayerDesc: SystemDescriptor = {
    id: SystemId.Psp,
    slug: "psp",
    displayName: "4P-Test",
    nativeFpsNum: 60,
    nativeFpsDen: 1,
    displays: [
      {
        id: 0,
        maxWidth: 640,
        maxHeight: 480,
        parNum: 1,
        parDen: 1,
        aspectNum: 4,
        aspectDen: 3,
        touchCapable: false,
      },
    ],
    inputPorts: [0, 1, 2, 3].map((portId) => ({
      portId,
      label: `Player ${portId + 1}`,
      device: {
        kind: "gamepad" as const,
        buttons: [
          "UP",
          "DOWN",
          "LEFT",
          "RIGHT",
          "A",
          "B",
          "X",
          "Y",
          "L",
          "R",
          "L2",
          "R2",
          "L3",
          "R3",
          "C_UP",
          "C_DOWN",
          "C_LEFT",
          "C_RIGHT",
          "Z",
          "MODE",
          "START",
        ],
        axes: ["LX", "LY", "RX", "RY", "LT", "RT"],
      },
    })),
    mediaSlots: [],
    firmwareSlots: [],
    supportsGpu3d: true,
    supportsSaveState: true,
    defaultRewindStride: 4,
  };

  const mgr = new InputManager(fourPlayerDesc);
  assert.equal(mgr.getBindings().ports.length, 4);

  const p0 = makeStandardPad([6, 10, 17], {
    axes: [1.0, 0.0, 0.0, -1.0],
    ltValue: 0.75,
    rtValue: 0.25,
  });
  const p1 = makeStandardPad([7, 11], {
    axes: [-1.0, 0.0, 1.0, 0.0],
    ltValue: 0.0,
    rtValue: 1.0,
  });
  const p2 = makeStandardPad([18, 19, 22], {
    axes: [0.0, 1.0, 0.0, 0.0],
    ltValue: 0.5,
    rtValue: 0.5,
  });
  const p3 = makeStandardPad([0, 9, 20, 21], {
    axes: [0.0, -1.0, -1.0, 0.0],
    ltValue: 1.0,
    rtValue: 0.0,
  });

  const packed = mgr.samplePacked([p0, p1, p2, p3]);
  const frame = unpackInputFrame(packed);

  // Port 0: L2, L3, MODE, plus right-stick up -> C_UP
  assert.ok((frame.padButtons[0] & BUTTON_BITS.L2) !== 0);
  assert.ok((frame.padButtons[0] & BUTTON_BITS.L3) !== 0);
  assert.ok((frame.padButtons[0] & BUTTON_BITS.MODE) !== 0);
  assert.ok((frame.padButtons[0] & BUTTON_BITS.C_UP) !== 0);
  assert.equal(frame.padAxes[0][AXIS_INDEX.LX], 32767);
  assert.equal(frame.padAxes[0][AXIS_INDEX.LY], 0);
  assert.equal(frame.padAxes[0][AXIS_INDEX.RX], 0);
  assert.equal(frame.padAxes[0][AXIS_INDEX.RY], -32767);
  assert.equal(frame.padAxes[0][AXIS_INDEX.LT], analogTriggerToI16(0.75));
  assert.equal(frame.padAxes[0][AXIS_INDEX.RT], analogTriggerToI16(0.25));

  // Port 1: R2, R3, right-stick right -> C_RIGHT, RT full
  assert.ok((frame.padButtons[1] & BUTTON_BITS.R2) !== 0);
  assert.ok((frame.padButtons[1] & BUTTON_BITS.R3) !== 0);
  assert.ok((frame.padButtons[1] & BUTTON_BITS.C_RIGHT) !== 0);
  assert.equal(frame.padAxes[1][AXIS_INDEX.LX], -32767);
  assert.equal(frame.padAxes[1][AXIS_INDEX.RX], 32767);
  assert.equal(frame.padAxes[1][AXIS_INDEX.LT], 0);
  assert.equal(frame.padAxes[1][AXIS_INDEX.RT], 32767);

  // Port 2: Z, C_UP, C_RIGHT + analog triggers >= 0.5 also assert L2/R2
  assert.ok((frame.padButtons[2] & BUTTON_BITS.Z) !== 0);
  assert.ok((frame.padButtons[2] & BUTTON_BITS.C_UP) !== 0);
  assert.ok((frame.padButtons[2] & BUTTON_BITS.C_RIGHT) !== 0);
  assert.ok((frame.padButtons[2] & BUTTON_BITS.L2) !== 0);
  assert.ok((frame.padButtons[2] & BUTTON_BITS.R2) !== 0);
  assert.equal(frame.padAxes[2][AXIS_INDEX.LY], 32767);
  assert.equal(frame.padAxes[2][AXIS_INDEX.LT], analogTriggerToI16(0.5));
  assert.equal(frame.padAxes[2][AXIS_INDEX.RT], analogTriggerToI16(0.5));

  // Port 3: A, START, C_DOWN, C_LEFT, LT full
  assert.ok((frame.padButtons[3] & BUTTON_BITS.A) !== 0);
  assert.ok((frame.padButtons[3] & BUTTON_BITS.START) !== 0);
  assert.ok((frame.padButtons[3] & BUTTON_BITS.C_DOWN) !== 0);
  assert.ok((frame.padButtons[3] & BUTTON_BITS.C_LEFT) !== 0);
  assert.equal(frame.padAxes[3][AXIS_INDEX.LY], -32767);
  assert.equal(frame.padAxes[3][AXIS_INDEX.RX], -32767);
  assert.equal(frame.padAxes[3][AXIS_INDEX.LT], 32767);
  assert.equal(frame.padAxes[3][AXIS_INDEX.RT], 0);
});

test("GamepadRumbleController dispatches 4P dual-rumble safely on change and guards missing actuators", () => {
  const calls: Array<{ port: number; kind: "play" | "reset"; params?: DualRumbleEffectParams }> = [];
  const makeActuatedPad = (port: number, opts: { withReset?: boolean; throwOnPlay?: boolean; rejectPromise?: boolean } = {}): GamepadLike =>
    makeStandardPad([], {
      vibrationActuator: {
        type: "dual-rumble",
        playEffect: (type, params) => {
          assert.equal(type, "dual-rumble");
          calls.push({ port, kind: "play", params });
          if (opts.throwOnPlay) throw new Error("Simulated browser haptic error");
          if (opts.rejectPromise) return Promise.reject(new Error("Tab not focused"));
          return Promise.resolve("complete");
        },
        ...(opts.withReset
          ? {
              reset: () => {
                calls.push({ port, kind: "reset" });
                return Promise.resolve("complete");
              },
            }
          : {}),
      },
    });

  const pads: Array<GamepadLike | null> = [
    makeActuatedPad(0, { withReset: true }),
    makeStandardPad([], { vibrationActuator: undefined }), // no vibrationActuator
    makeActuatedPad(2, { throwOnPlay: true }), // throws synchronously -> must be caught
    makeActuatedPad(3, { rejectPromise: true }), // rejects asynchronously -> must be caught
  ];

  const ctrl = new GamepadRumbleController(200, 150);

  // Zero rumble initially -> zero dispatches
  assert.equal(ctrl.applyRumble(createZeroRumbleState(), pads, 100), 0);
  assert.equal(calls.length, 0);

  // Non-zero change across all 4 ports
  const r1: RumbleState = [
    [255, 128],
    [100, 50],
    [64, 64],
    [0, 255],
  ];
  const dispatched1 = ctrl.applyRumble(r1, pads, 1000);
  // Port 0 and Port 3 succeed; Port 1 has no actuator; Port 2 throws cleanly
  assert.equal(dispatched1, 2);
  assert.equal(calls.filter((c) => c.port === 0 && c.kind === "play").length, 1);
  const p0Call = calls.find((c) => c.port === 0)!;
  assert.equal(p0Call.params?.duration, 200);
  assert.ok(Math.abs((p0Call.params?.strongMagnitude ?? 0) - 1.0) < 1e-6);
  assert.ok(Math.abs((p0Call.params?.weakMagnitude ?? 0) - 128 / 255) < 1e-6);

  // Same rumble 16ms later -> NO redundant playEffect calls
  assert.equal(ctrl.applyRumble(r1, pads, 1016), 0);

  // Sustained rumble after refreshIntervalMs (150ms) -> refreshes cleanly
  assert.equal(ctrl.applyRumble(r1, pads, 1200), 2);

  // Transition back to zeros -> Port 0 calls reset(), Port 3 calls zero-duration playEffect
  const stopDispatched = ctrl.stopAll(pads);
  assert.equal(stopDispatched, 2);
  assert.ok(calls.some((c) => c.port === 0 && c.kind === "reset"));
  assert.ok(
    calls.some(
      (c) =>
        c.port === 3 &&
        c.kind === "play" &&
        c.params?.duration === 0 &&
        c.params.strongMagnitude === 0 &&
        c.params.weakMagnitude === 0,
    ),
  );

  // Calling InputManager.applyRumble in Node without navigator.getGamepads never throws
  const mgr = new InputManager(createSystemDescriptor("nes"));
  assert.equal(mgr.applyRumble(r1), 0);
  assert.equal(mgr.stopAllRumble(), 0);
});

test("Secondary display (display_id = 1) supports non-touch auxiliary LCD (Dreamcast VMU 48x32) without assuming NDS touch", async () => {
  const dcVmuDisplays: readonly DisplayDescriptor[] = [
    {
      id: 0,
      label: "Main CRT/VGA",
      maxWidth: 640,
      maxHeight: 480,
      parNum: 1,
      parDen: 1,
      aspectNum: 4,
      aspectDen: 3,
      touchCapable: false,
    },
    {
      id: 1,
      label: "VMU LCD",
      maxWidth: 48,
      maxHeight: 32,
      parNum: 1,
      parDen: 1,
      aspectNum: 3,
      aspectDen: 2,
      touchCapable: false,
    },
  ];

  // 1. Metadata & UI policy distinguish auxiliary LCD (48x32 non-touch) from NDS touch (256x192)
  const vmuMeta = describeSecondaryDisplay(dcVmuDisplays);
  assert.deepEqual(vmuMeta, {
    displayId: 1,
    label: "VMU LCD",
    width: 48,
    height: 32,
    touchCapable: false,
    role: "auxiliary-lcd",
  });

  const vmuPolicy = resolveSecondaryDisplayUiPolicy(dcVmuDisplays);
  assert.equal(vmuPolicy.hasSecondaryDisplay, true);
  assert.equal(vmuPolicy.role, "auxiliary-lcd");
  assert.equal(vmuPolicy.touchCapable, false);
  assert.equal(vmuPolicy.showDualLayoutControls, true);
  assert.equal(vmuPolicy.showHingeGapControl, false);
  assert.equal(vmuPolicy.enableTouchProjection, false);
  assert.ok(vmuPolicy.sectionTitle.includes("48×32"));

  const ndsPolicy = resolveSecondaryDisplayUiPolicy(createSystemDescriptor("nds").displays);
  assert.equal(ndsPolicy.hasSecondaryDisplay, true);
  assert.equal(ndsPolicy.role, "touch-screen");
  assert.equal(ndsPolicy.touchCapable, true);
  assert.equal(ndsPolicy.showHingeGapControl, true);
  assert.equal(ndsPolicy.enableTouchProjection, true);

  // 2. Touch projection NEVER fires on a non-touch VMU Display 1
  const cal = createDefaultCalibration();
  cal.dualScreenLayout = "side-by-side";
  cal.hingeGapPx = 8;
  const dualVmu = computeDualScreenLayout(1280, 720, cal, 640, 480, 48, 32);
  assert.ok(dualVmu.top.width > dualVmu.bottom.width);
  assert.ok(Math.abs(dualVmu.top.width / dualVmu.top.height - 640 / 480) < 0.02);
  assert.ok(Math.abs(dualVmu.bottom.width / dualVmu.bottom.height - 48 / 32) < 0.05);

  const hit = mapClientPointToDualScreenTouch(
    dualVmu.bottom.x + dualVmu.bottom.width * 0.5,
    dualVmu.bottom.y + dualVmu.bottom.height * 0.5,
    { left: 0, top: 0, width: 1280, height: 720 },
    1280,
    720,
    cal,
    false,
    dcVmuDisplays[1],
    dcVmuDisplays[0],
  );
  assert.equal(hit.insideDisplay1, false, "Non-touch VMU Display 1 must never accept touch hits");

  // 3. InputManager rejects absolute touch when Display 1 has touchCapable === false
  const vmuDesc: SystemDescriptor = {
    ...createSystemDescriptor("nds"),
    displays: dcVmuDisplays,
  };
  const mgr = new InputManager(vmuDesc);
  assert.equal(mgr.hasAbsoluteTouch(), false);
  mgr.setAbsoluteTouch(24, 16, true, 1);
  const packed = unpackInputFrame(mgr.samplePacked([]));
  assert.equal(packed.pointerButtons, 0);
  assert.equal(packed.pointerFlags, 0);

  // 4. WasmHybridCore exposes dynamic 48x32 Display 1 surface from linear memory & handles 0x0 inactive Display 1
  const memory = new WebAssembly.Memory({ initial: 32, maximum: 40 });
  const v0Ptr = 16384;
  const v1Ptr = v0Ptr + 640 * 480 * 4;
  new Uint8Array(memory.buffer, v1Ptr, 4).set([0x22, 0x44, 0x66, 0xff]);
  let v1Active = true;

  const vmuBridge: WasmBridgeMachineInstance = {
    descriptor_json: () =>
      JSON.stringify({
        display_name: "DC-VMU-Test",
        displays: [
          {
            id: 0,
            label: "Main CRT/VGA",
            max_width: 640,
            max_height: 480,
            par_num: 1,
            par_den: 1,
            aspect_num: 4,
            aspect_den: 3,
            touch_capable: false,
          },
          {
            id: 1,
            label: "VMU LCD",
            max_width: 48,
            max_height: 32,
            par_num: 1,
            par_den: 1,
            aspect_num: 3,
            aspect_den: 2,
            touch_capable: false,
          },
        ],
      }),
    hot_buffer_layout_json: () => "{}",
    memory_epoch: () => 1,
    input_buffer_ptr: () => 0,
    input_buffer_len: () => INPUT_FRAME_BYTES,
    video_buffer_ptr: (id) => (id === 0 ? v0Ptr : v1Ptr),
    video_buffer_len: (id) => (id === 0 ? 640 * 480 * 4 : v1Active ? 48 * 32 * 4 : 0),
    video_width: (id) => (id === 0 ? 640 : v1Active ? 48 : 0),
    video_height: (id) => (id === 0 ? 480 : v1Active ? 32 : 0),
    video_format: () => 0,
    video_field: () => 0,
    audio_buffer_ptr: () => 4096,
    audio_buffer_capacity_samples: () => 256,
    audio_samples_written: () => 0,
    gpu_cmd_buffer_ptr: () => 0,
    gpu_cmd_buffer_len: () => 0,
    block_io_buffer_ptr: () => 0,
    block_io_buffer_len: () => 0,
    set_audio_sample_rate_hz: () => {},
    frame_number: () => BigInt(1),
    persistent_dirty: () => false,
    run_frame: () => 0,
    reset: () => {},
    mount_media: () => {},
    eject_media: () => {},
    mount_firmware: () => {},
    flush_persistent_storage: () => {},
    save_state: () => new Uint8Array(64),
    load_state: () => {},
    add_cheat: () => 1,
    remove_cheat: () => true,
    set_cheat_enabled: () => true,
    clear_cheats: () => {},
    cheats_json: () => "{}",
    set_rewind_config: () => {},
    rewind_frames: () => BigInt(0),
    rewind_memory_bytes: () => 0,
    start_movie_recording: () => {},
    stop_movie_recording: () => new Uint8Array(0),
    load_movie: () => BigInt(0),
    stop_movie_playback: () => {},
    debug_memory_regions_json: () => "[]",
    debug_read_memory: () => new Uint8Array(0),
    debug_write_memory: () => 0,
  };

  const hybrid = new WasmHybridCore("nds", memory, vmuBridge);
  assert.equal(hybrid.descriptor.displays[1]?.maxWidth, 48);
  assert.equal(hybrid.descriptor.displays[1]?.maxHeight, 32);
  assert.equal(hybrid.descriptor.displays[1]?.touchCapable, false);
  assert.equal(hybrid.descriptor.displays[1]?.label, "VMU LCD");

  const vmuSurf = hybrid.getVideoSurface(1);
  assert.equal(vmuSurf.width, 48);
  assert.equal(vmuSurf.height, 32);
  assert.equal(vmuSurf.pixels.byteLength, 48 * 32 * 4);
  assert.deepEqual(Array.from(vmuSurf.pixels.subarray(0, 4)), [0x22, 0x44, 0x66, 0xff]);

  // Inactive Display 1 returns 0x0 safely without throwing
  v1Active = false;
  const inactiveSurf = hybrid.getVideoSurface(1);
  assert.equal(inactiveSurf.width, 0);
  assert.equal(inactiveSurf.height, 0);
  assert.equal(inactiveSurf.pixels.byteLength, 0);

  // 5. WebGL2 & WebGPU presentDual2D present 640x480 primary + 48x32 VMU auxiliary LCD cleanly
  const primarySurf: VideoSurfaceView = {
    displayId: 0,
    width: 640,
    height: 480,
    strideBytes: 640 * 4,
    format: "rgba8888",
    pixels: new Uint8Array(640 * 480 * 4),
    interlacedField: "progressive",
  };
  const auxSurf: VideoSurfaceView = {
    displayId: 1,
    width: 48,
    height: 32,
    strideBytes: 48 * 4,
    format: "rgba8888",
    pixels: new Uint8Array(48 * 32 * 4),
    interlacedField: "progressive",
  };

  const glViewports: Array<[number, number, number, number]> = [];
  const fakeGl = {
    TEXTURE_2D: 0x0de1,
    TEXTURE0: 0x84c0,
    TEXTURE_WRAP_S: 0x2802,
    TEXTURE_WRAP_T: 0x2803,
    TEXTURE_MIN_FILTER: 0x2801,
    TEXTURE_MAG_FILTER: 0x2800,
    CLAMP_TO_EDGE: 0x812f,
    NEAREST: 0x2600,
    LINEAR: 0x2601,
    UNPACK_ALIGNMENT: 0x0cf5,
    UNPACK_ROW_LENGTH: 0x0cf2,
    RGBA8: 0x8058,
    RGBA: 0x1908,
    UNSIGNED_BYTE: 0x1401,
    COLOR_BUFFER_BIT: 0x4000,
    TRIANGLES: 0x0004,
    VERTEX_SHADER: 0x8b31,
    FRAGMENT_SHADER: 0x8b30,
    COMPILE_STATUS: 0x8b81,
    LINK_STATUS: 0x8b82,
    FRAMEBUFFER: 0x8d40,
    DEPTH_TEST: 0x0b71,
    SCISSOR_TEST: 0x0c11,
    BLEND: 0x0be2,
    createVertexArray: () => ({}),
    createTexture: () => ({}),
    bindTexture: () => {},
    bindFramebuffer: () => {},
    disable: () => {},
    texParameteri: () => {},
    pixelStorei: () => {},
    texImage2D: () => {},
    texSubImage2D: () => {},
    viewport: (x: number, y: number, w: number, h: number) => glViewports.push([x, y, w, h]),
    clearColor: () => {},
    clear: () => {},
    useProgram: () => {},
    bindVertexArray: () => {},
    activeTexture: () => {},
    uniform1i: () => {},
    uniform2f: () => {},
    uniform4f: () => {},
    uniform1ui: () => {},
    drawArrays: () => {},
    createShader: () => ({}),
    shaderSource: () => {},
    compileShader: () => {},
    getShaderParameter: () => true,
    getShaderInfoLog: () => "",
    deleteShader: () => {},
    createProgram: () => ({}),
    attachShader: () => {},
    linkProgram: () => {},
    getProgramParameter: () => true,
    getProgramInfoLog: () => "",
    deleteProgram: () => {},
    getUniformLocation: () => ({}),
    deleteTexture: () => {},
    deleteVertexArray: () => {},
  };
  const glBackend = WebGl2Backend.create({
    width: 1280,
    height: 720,
    getContext: (k: string) => (k === "webgl2" ? fakeGl : null),
  } as unknown as HTMLCanvasElement);
  assert.ok(glBackend !== null);
  glBackend.setCalibration(cal);
  const glMetrics = glBackend.presentDual2D(primarySurf, auxSurf, 1);
  assert.equal(glMetrics.sourceWidth, 640);
  assert.equal(glMetrics.sourceHeight, 480 + 32);
  // Expect full clear viewport + 640x480 primary + 48x32 VMU auxiliary panel
  assert.equal(glViewports.length, 3);
  assert.equal(glViewports[2]![2], dualVmu.bottom.width);
  assert.equal(glViewports[2]![3], dualVmu.bottom.height);
  glBackend.dispose();

  // Verify WebGpuBackend.presentDual2D writes both 640x480 and 48x32 textures cleanly
  const writtenSizes: Array<readonly [number, number]> = [];
  const fakeDevice = {
    queue: {
      writeBuffer: () => {},
      writeTexture: (
        _dst: unknown,
        _data: unknown,
        _layout: unknown,
        size: readonly [number, number],
      ) => {
        writtenSizes.push(size);
      },
      submit: () => {},
    },
    createBuffer: () => ({ destroy: () => {} }),
    createSampler: () => ({}),
    createBindGroupLayout: () => ({}),
    createPipelineLayout: () => ({}),
    createShaderModule: () => ({}),
    createRenderPipeline: () => ({}),
    createTexture: () => ({ createView: () => ({}), destroy: () => {} }),
    createBindGroup: () => ({}),
    createCommandEncoder: () => ({
      beginRenderPass: () => ({
        setPipeline: () => {},
        setBindGroup: () => {},
        setViewport: () => {},
        draw: () => {},
        end: () => {},
      }),
      finish: () => ({}),
    }),
    destroy: () => {},
  };
  const prevNav = (globalThis as { navigator?: unknown }).navigator;
  const prevGpuBuf = (globalThis as { GPUBufferUsage?: unknown }).GPUBufferUsage;
  const prevGpuTex = (globalThis as { GPUTextureUsage?: unknown }).GPUTextureUsage;
  const prevGpuStage = (globalThis as { GPUShaderStage?: unknown }).GPUShaderStage;
  try {
    Object.defineProperty(globalThis, "GPUBufferUsage", {
      value: { UNIFORM: 1, COPY_DST: 2 },
      configurable: true,
    });
    Object.defineProperty(globalThis, "GPUTextureUsage", {
      value: { TEXTURE_BINDING: 1, COPY_DST: 2, RENDER_ATTACHMENT: 4 },
      configurable: true,
    });
    Object.defineProperty(globalThis, "GPUShaderStage", {
      value: { VERTEX: 1, FRAGMENT: 2 },
      configurable: true,
    });
    Object.defineProperty(globalThis, "navigator", {
      value: {
        gpu: {
          getPreferredCanvasFormat: () => "bgra8unorm",
          requestAdapter: async () => ({ requestDevice: async () => fakeDevice }),
        },
      },
      configurable: true,
    });
    const gpuBackend = await WebGpuBackend.create({
      width: 1280,
      height: 720,
      getContext: (k: string) =>
        k === "webgpu"
          ? { configure: () => {}, getCurrentTexture: () => ({ createView: () => ({}) }) }
          : null,
    } as unknown as HTMLCanvasElement);
    assert.ok(gpuBackend !== null);
    gpuBackend.setCalibration(cal);
    gpuBackend.presentDual2D(primarySurf, auxSurf, 1);
    assert.deepEqual(writtenSizes, [
      [640, 480],
      [48, 32],
    ]);
    gpuBackend.dispose();
  } finally {
    Object.defineProperty(globalThis, "navigator", { value: prevNav, configurable: true });
    Object.defineProperty(globalThis, "GPUBufferUsage", { value: prevGpuBuf, configurable: true });
    Object.defineProperty(globalThis, "GPUTextureUsage", { value: prevGpuTex, configurable: true });
    Object.defineProperty(globalThis, "GPUShaderStage", { value: prevGpuStage, configurable: true });
  }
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
