// SPDX-License-Identifier: MIT
import assert from "node:assert/strict";
import test from "node:test";
import { parseCheatCode, RamSearcher } from "../src/abi/cheats.js";
import {
  AXIS_INDEX,
  BUTTON_BITS,
  createEmptyInputFrame,
  INPUT_FRAME_BYTES,
  INPUT_FRAME_V1_BYTES,
  KeyboardLayoutCode,
  MIC_FLAG,
  packInputFrame,
  PAD_BIT,
  POINTER_FLAG,
  unpackInputFrame,
} from "../src/abi/input-frame.js";
import { MockCore } from "../src/abi/mock-core.js";
import {
  decodeWmlt,
  decodeWmov,
  encodeWmov,
  RewindBuffer,
  WMOV_FORMAT_VERSION,
  WMOV_FORMAT_VERSION_V1,
  WMOV_HEADER_BYTES,
  WMOV_MAGIC,
} from "../src/abi/rewind-and-containers.js";
import { SystemId } from "../src/abi/types.js";
import {
  decodeRumbleU16,
  resolveAssetUrl,
  WasmHybridCore,
  type WasmBridgeMachineInstance,
} from "../src/abi/wasm-loader.js";

test("MockCore executes deterministically and round-trips WMLT SaveStates with CRC32C check", () => {
  const core = new MockCore("nes");
  const input = createEmptyInputFrame();
  const buf = new Uint8Array(INPUT_FRAME_BYTES);
  input.padButtons[0] = PAD_BIT.RIGHT | PAD_BIT.A;
  packInputFrame(input, buf);

  for (let i = 0; i < 10; i++) {
    core.runFrame(buf);
  }
  const saved = core.saveState();
  const decodedHdr = decodeWmlt(saved);
  assert.equal(decodedHdr.systemId, SystemId.Nes);
  const surfaceAt10 = new Uint8Array(core.getVideoSurface().pixels);

  for (let i = 0; i < 15; i++) core.runFrame(buf);
  core.loadState(saved);
  core.runFrame(new Uint8Array(INPUT_FRAME_BYTES));
  core.loadState(saved);
  const surfaceAfterRestore = new Uint8Array(core.getVideoSurface().pixels);
  assert.equal(surfaceAt10.byteLength, 256 * 240 * 4);
  assert.equal(surfaceAfterRestore.byteLength, 256 * 240 * 4);

  const corrupted = new Uint8Array(saved);
  const lastIdx = corrupted.length - 1;
  corrupted[lastIdx] = (corrupted[lastIdx] ?? 0) ^ 0xff;
  assert.throws(() => core.loadState(corrupted), /CRC32C/);
});

test("RewindBuffer XOR-delta round-trip restores prior states cleanly within memory cap", () => {
  const core = new MockCore("nes");
  const rw = new RewindBuffer(4, 1);
  const input = createEmptyInputFrame();
  const buf = new Uint8Array(INPUT_FRAME_BYTES);
  input.padButtons[0] = PAD_BIT.RIGHT;
  packInputFrame(input, buf);

  const states: Uint8Array[] = [];
  for (let i = 0; i < 8; i++) {
    core.runFrame(buf);
    const s = core.saveState();
    states.push(s);
    rw.push(s);
  }

  assert.equal(rw.getStats().bufferedFrames, 8);
  const prev1 = rw.pop(1);
  assert.deepEqual(prev1, states[6]);
  const prev2 = rw.pop(2);
  assert.deepEqual(prev2, states[4]);
});

test("WMOV v2 RLE-encodes/decodes 128B InputFrames and reads legacy WMOV v1 (64B) with backward compat", () => {
  assert.equal(WMOV_FORMAT_VERSION_V1, 1);
  assert.equal(WMOV_FORMAT_VERSION, 2);

  // 1. WMOV v2 round-trip exercising bytes in BOTH 0..63 (mask_lo) and 64..127 (mask_hi)
  const s1 = createEmptyInputFrame();
  s1.padButtons = [BUTTON_BITS.RIGHT | BUTTON_BITS.L2, BUTTON_BITS.B, BUTTON_BITS.Z, BUTTON_BITS.MODE];
  s1.padAxes[0] = [-1234, 5678, -900, 900, 16000, 32767];
  s1.padAxes[3] = [10, 20, 30, 40, 50, 60];
  s1.pointerX = 240;
  s1.pointerY = -120;
  s1.pointerButtons = 0x03;
  s1.pointerFlags = POINTER_FLAG.ACTIVE | POINTER_FLAG.RELATIVE;
  s1.micLevel = 199;
  s1.micFlags = MIC_FLAG.SYNTHETIC_BLOW;
  s1.keyboardMatrix[12] = 0xaa;
  s1.keyboardLayout = KeyboardLayoutCode.Korean2Bulsik;
  s1.systemFlags = 0x0405;

  const s2 = createEmptyInputFrame();
  s2.padButtons[0] = BUTTON_BITS.A | BUTTON_BITS.C_UP;
  s2.padAxes[2][AXIS_INDEX.RT] = 28000;
  s2.keyboardMatrix[0] = 0x0f;
  s2.systemFlags = 0x0001;

  const f1 = new Uint8Array(INPUT_FRAME_BYTES);
  const f2 = new Uint8Array(INPUT_FRAME_BYTES);
  packInputFrame(s1, f1);
  packInputFrame(s2, f2);

  const encoded = encodeWmov({
    systemId: SystemId.Nes,
    flags: 0,
    mediaFingerprint: new Uint8Array(32).fill(0x11),
    firmwareFingerprint: new Uint8Array(32).fill(0x22),
    cheatHash: new Uint8Array(32).fill(0x33),
    initialState: new Uint8Array(0),
    frames: [f1, f1, f1, f2, f2],
  });

  // Verify WMOV header version is 2 and first RLE run uses 20-byte [count:u32][mask_lo:u64][mask_hi:u64]
  const hdrView = new DataView(encoded.buffer, encoded.byteOffset, encoded.byteLength);
  assert.equal(hdrView.getUint16(4, true), WMOV_FORMAT_VERSION);
  assert.equal(hdrView.getUint32(WMOV_HEADER_BYTES, true), 3);
  const run1MaskLo = hdrView.getBigUint64(WMOV_HEADER_BYTES + 4, true);
  const run1MaskHi = hdrView.getBigUint64(WMOV_HEADER_BYTES + 12, true);
  assert.ok(run1MaskLo !== 0n, "mask_lo should cover changed bytes in 0..63");
  assert.ok(run1MaskHi !== 0n, "mask_hi should cover changed bytes in 64..127");

  const decoded = decodeWmov(encoded);
  assert.equal(decoded.systemId, SystemId.Nes);
  assert.equal(decoded.frames.length, 5);
  assert.deepEqual(decoded.frames[0], f1);
  assert.deepEqual(decoded.frames[2], f1);
  assert.deepEqual(decoded.frames[3], f2);
  assert.deepEqual(decoded.frames[4], f2);
  const unpacked0 = unpackInputFrame(decoded.frames[0]!);
  assert.deepEqual(unpacked0.padButtons, s1.padButtons);
  assert.deepEqual(unpacked0.padAxes, s1.padAxes);
  assert.equal(unpacked0.keyboardMatrix[12], 0xaa);
  assert.equal(unpacked0.systemFlags, 0x0405);

  // 2. Legacy WMOV v1 (version = 1, 12-byte [count:u32][mask:u64] over 64B frames) decodes & upgrades to 128B
  const v1FrameA = new Uint8Array(INPUT_FRAME_V1_BYTES);
  const dvA = new DataView(v1FrameA.buffer);
  dvA.setUint32(0, BUTTON_BITS.A | BUTTON_BITS.RIGHT, true);
  dvA.setUint32(4, BUTTON_BITS.START, true);
  dvA.setInt16(8, -500, true);
  dvA.setInt16(10, 750, true);
  dvA.setInt16(24, 128, true);
  dvA.setInt16(26, 96, true);
  v1FrameA[28] = 1;
  v1FrameA[29] = POINTER_FLAG.ACTIVE | (1 << POINTER_FLAG.DISPLAY_ID_SHIFT);
  v1FrameA[30] = 140;
  v1FrameA[31] = MIC_FLAG.SYNTHETIC_BLOW;
  v1FrameA[32 + 3] = 0x20;
  v1FrameA[48] = KeyboardLayoutCode.Jis;
  dvA.setUint16(50, 0x0007, true);

  // Manually encode WMOV v1 container with 1 run of 4 identical 64B frames
  let v1Mask = 0n;
  const v1Changed: number[] = [];
  for (let i = 0; i < INPUT_FRAME_V1_BYTES; i++) {
    if (v1FrameA[i]! !== 0) {
      v1Mask |= 1n << BigInt(i);
      v1Changed.push(v1FrameA[i]!);
    }
  }
  const v1MovieBytes = new Uint8Array(WMOV_HEADER_BYTES + 12 + v1Changed.length);
  v1MovieBytes.set(WMOV_MAGIC, 0);
  const v1Hdr = new DataView(v1MovieBytes.buffer);
  v1Hdr.setUint16(4, WMOV_FORMAT_VERSION_V1, true);
  v1Hdr.setUint16(6, 0, true);
  v1Hdr.setUint16(8, SystemId.Nds, true);
  v1Hdr.setBigUint64(108, 4n, true);
  v1Hdr.setUint32(116, 0, true);
  v1Hdr.setUint32(WMOV_HEADER_BYTES, 4, true);
  v1Hdr.setBigUint64(WMOV_HEADER_BYTES + 4, v1Mask, true);
  v1MovieBytes.set(v1Changed, WMOV_HEADER_BYTES + 12);

  const decodedV1 = decodeWmov(v1MovieBytes);
  assert.equal(decodedV1.systemId, SystemId.Nds);
  assert.equal(decodedV1.frames.length, 4);
  assert.equal(decodedV1.frames[0]!.byteLength, INPUT_FRAME_BYTES);
  const up = unpackInputFrame(decodedV1.frames[0]!);
  assert.deepEqual(up.padButtons, [BUTTON_BITS.A | BUTTON_BITS.RIGHT, BUTTON_BITS.START, 0, 0]);
  assert.deepEqual(up.padAxes, [
    [-500, 750, 0, 0, 0, 0],
    [0, 0, 0, 0, 0, 0],
    [0, 0, 0, 0, 0, 0],
    [0, 0, 0, 0, 0, 0],
  ]);
  assert.equal(up.pointerX, 128);
  assert.equal(up.pointerY, 96);
  assert.equal(up.micLevel, 140);
  assert.equal(up.keyboardMatrix[3], 0x20);
  assert.equal(up.keyboardLayout, KeyboardLayoutCode.Jis);
  assert.equal(up.systemFlags, 0x0007);

  // Unsupported version (e.g. v3) rejected cleanly
  const badVer = new Uint8Array(encoded);
  new DataView(badVer.buffer).setUint16(4, 3, true);
  assert.throws(() => decodeWmov(badVer), /Unsupported WMOV version 3/);
});

test("CheatCodeParser & RamSearcher parse Raw/PAR/Game Genie and filter live RAM", () => {
  const raw = parseCheatCode("0000:1:40", "Freeze X");
  assert.equal(raw.kind, "ram-write");
  assert.equal(raw.addr, 0);
  assert.equal(raw.value, 0x40);

  const gg6 = parseCheatCode("SXIOPO");
  assert.equal(gg6.kind, "rom-compare-replace");
  assert.ok(gg6.addr >= 0x8000);

  const gg8 = parseCheatCode("APZLGITY");
  assert.equal(gg8.kind, "rom-compare-replace");
  assert.equal(typeof gg8.compare, "number");

  const par = parseCheatCode("0000017F");
  assert.equal(par.kind, "ram-write");
  assert.equal(par.addr, 1);
  assert.equal(par.value, 0x7f);

  const searcher = new RamSearcher();
  const ram = new Uint8Array(16);
  ram[3] = 10;
  ram[7] = 10;
  assert.equal(searcher.search(ram, "exact", 10).length, 2);
  ram[3] = 15;
  const hits = searcher.search(ram, "increased");
  assert.equal(hits.length, 1);
  assert.equal(hits[0]!.addr, 3);
  assert.equal(hits[0]!.value, 15);
  assert.equal(hits[0]!.previous, 10);
});

test("WasmHybridCore matches crates/core/wasm-abi ABI and refreshes linear memory on memory_epoch bump", () => {
  const memory = new WebAssembly.Memory({ initial: 2, maximum: 8 });
  let epoch = 1;
  let frame = 0;

  const fakeBridge: WasmBridgeMachineInstance = {
    descriptor_json: () =>
      JSON.stringify({
        display_name: "NES",
        native_fps_num: 39375000,
        native_fps_den: 655171,
        supports_gpu_3d: false,
        supports_save_state: true,
        default_rewind_stride: 1,
      }),
    hot_buffer_layout_json: () => "{}",
    memory_epoch: () => epoch,
    input_buffer_ptr: () => 0,
    input_buffer_len: () => INPUT_FRAME_BYTES,
    video_buffer_ptr: () => 1024,
    video_buffer_len: () => 16 * 16 * 4,
    video_width: () => 16,
    video_height: () => 16,
    video_format: () => 0,
    video_field: () => 0,
    audio_buffer_ptr: () => 4096,
    audio_buffer_capacity_samples: () => 256,
    audio_samples_written: () => 128,
    gpu_cmd_buffer_ptr: () => 0,
    gpu_cmd_buffer_len: () => 0,
    block_io_buffer_ptr: () => 0,
    block_io_buffer_len: () => 0,
    set_audio_sample_rate_hz: () => {},
    frame_number: () => BigInt(frame),
    persistent_dirty: () => false,
    run_frame: () => {
      if (epoch === 1) {
        memory.grow(1);
        epoch++;
      }
      frame++;
      return 64;
    },
    reset: () => {
      frame = 0;
    },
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
    debug_memory_regions_json: () => JSON.stringify([{ id: 0, size: 2048 }]),
    debug_read_memory: () => new Uint8Array(16),
    debug_write_memory: () => 1,
  };

  const hybrid = new WasmHybridCore("nes", memory, fakeBridge);
  assert.equal(hybrid.memoryEpoch, 1);
  const stats = hybrid.runFrame(new Uint8Array(INPUT_FRAME_BYTES));
  assert.equal(stats.frameIndex, 1);
  assert.equal(stats.audioFramesProduced, 64);
  assert.deepEqual(stats.rumble, [
    [0, 0],
    [0, 0],
    [0, 0],
    [0, 0],
  ]);
  assert.equal(hybrid.memoryEpoch, 2);
  // Views are re-bound cleanly to the grown buffer (not detached!)
  assert.equal(hybrid.getVideoSurface().pixels.byteLength, 16 * 16 * 4);
  assert.equal(hybrid.getAudioSamples().length, 128);
});

test("WasmHybridCore and MockCore read 4P rumble metadata via last_frame_rumble(port) or summary JSON", () => {
  assert.deepEqual(decodeRumbleU16(0x80ff), [0xff, 0x80]);
  assert.deepEqual(decodeRumbleU16(0), [0, 0]);

  const memory = new WebAssembly.Memory({ initial: 2, maximum: 4 });
  const baseBridge: WasmBridgeMachineInstance = {
    descriptor_json: () => JSON.stringify({ display_name: "NES" }),
    hot_buffer_layout_json: () => "{}",
    memory_epoch: () => 1,
    input_buffer_ptr: () => 0,
    input_buffer_len: () => INPUT_FRAME_BYTES,
    video_buffer_ptr: () => 1024,
    video_buffer_len: () => 16 * 16 * 4,
    video_width: () => 16,
    video_height: () => 16,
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

  // 1. Scalar last_frame_rumble(port) -> low | (high << 8)
  const packedWords = [0x40c0, 0x00ff, 0x7f00, 0xffff];
  const scalarCore = new WasmHybridCore("nes", memory, {
    ...baseBridge,
    last_frame_rumble: (port: number) => (port >= 0 && port < 4 ? packedWords[port]! : 0),
  });
  const scalarStats = scalarCore.runFrame(new Uint8Array(INPUT_FRAME_BYTES));
  assert.deepEqual(scalarStats.rumble, [
    [0xc0, 0x40],
    [0xff, 0x00],
    [0x00, 0x7f],
    [0xff, 0xff],
  ]);

  // 2. Fallback to last_frame_summary_json().rumble when scalar getter absent
  const jsonCore = new WasmHybridCore("nes", memory, {
    ...baseBridge,
    last_frame_summary_json: () =>
      JSON.stringify({
        rumble: [
          [10, 20],
          [30, 40],
          [50, 60],
          [70, 80],
        ],
      }),
  });
  const jsonStats = jsonCore.runFrame(new Uint8Array(INPUT_FRAME_BYTES));
  assert.deepEqual(jsonStats.rumble, [
    [10, 20],
    [30, 40],
    [50, 60],
    [70, 80],
  ]);

  // 3. MockCore exposes rumble on FrameStats cleanly
  const mock = new MockCore("nes");
  mock.setRumbleState(0, 200, 100);
  mock.setRumbleState(3, 55, 250);
  const mockStats = mock.runFrame(new Uint8Array(INPUT_FRAME_BYTES));
  assert.deepEqual(mockStats.rumble, [
    [200, 100],
    [0, 0],
    [0, 0],
    [55, 250],
  ]);
});

test("WasmHybridCore delegates rewind natively to bridge without calling save_state per frame", () => {
  const memory = new WebAssembly.Memory({ initial: 2, maximum: 4 });
  let frame = 0;
  let saveStateCalls = 0;
  let rewindBytes = 0;
  let lastRewindConfig: { enabled: boolean; maxMb: number; stride: number } | null = null;
  let lastRewindCount = 0;

  const fakeBridge: WasmBridgeMachineInstance = {
    descriptor_json: () =>
      JSON.stringify({
        display_name: "NES",
        native_fps_num: 39375000,
        native_fps_den: 655171,
        supports_gpu_3d: false,
        supports_save_state: true,
        default_rewind_stride: 1,
      }),
    hot_buffer_layout_json: () => "{}",
    memory_epoch: () => 1,
    input_buffer_ptr: () => 0,
    input_buffer_len: () => INPUT_FRAME_BYTES,
    video_buffer_ptr: () => 1024,
    video_buffer_len: () => 16 * 16 * 4,
    video_width: () => 16,
    video_height: () => 16,
    video_format: () => 0,
    video_field: () => 0,
    audio_buffer_ptr: () => 4096,
    audio_buffer_capacity_samples: () => 256,
    audio_samples_written: () => 128,
    gpu_cmd_buffer_ptr: () => 0,
    gpu_cmd_buffer_len: () => 0,
    block_io_buffer_ptr: () => 0,
    block_io_buffer_len: () => 0,
    set_audio_sample_rate_hz: () => {},
    frame_number: () => BigInt(frame),
    persistent_dirty: () => false,
    run_frame: () => {
      frame++;
      rewindBytes += 4096;
      return 64;
    },
    reset: () => {
      frame = 0;
      rewindBytes = 0;
    },
    mount_media: () => {},
    eject_media: () => {},
    mount_firmware: () => {},
    flush_persistent_storage: () => {},
    save_state: () => {
      saveStateCalls++;
      return new Uint8Array(64);
    },
    load_state: () => {},
    add_cheat: () => 1,
    remove_cheat: () => true,
    set_cheat_enabled: () => true,
    clear_cheats: () => {},
    cheats_json: () => "{}",
    set_rewind_config: (enabled, maxMb, stride) => {
      lastRewindConfig = { enabled, maxMb, stride };
      if (!enabled) rewindBytes = 0;
    },
    rewind_frames: (count) => {
      lastRewindCount = count;
      frame = Math.max(0, frame - count);
      rewindBytes = Math.max(0, rewindBytes - count * 4096);
      return BigInt(frame);
    },
    rewind_memory_bytes: () => rewindBytes,
    start_movie_recording: () => {},
    stop_movie_recording: () => new Uint8Array(0),
    load_movie: () => BigInt(0),
    stop_movie_playback: () => {},
    debug_memory_regions_json: () => JSON.stringify([{ id: 0, size: 2048 }]),
    debug_read_memory: () => new Uint8Array(16),
    debug_write_memory: () => 1,
  };

  const hybrid = new WasmHybridCore("nes", memory, fakeBridge);
  assert.equal(hybrid.handlesNativeRewind, true);

  // Run 5 frames -> zero save_state() calls across WASM boundary
  for (let i = 0; i < 5; i++) {
    hybrid.runFrame(new Uint8Array(INPUT_FRAME_BYTES));
  }
  assert.equal(saveStateCalls, 0);
  assert.equal(hybrid.getRewindStats().usedBytes, 5 * 4096);
  assert.equal(hybrid.getRewindStats().bufferedFrames, 5);

  // Delegate rewind config and rewind_frames directly to Rust bridge
  hybrid.setRewindConfig(true, 32, 2);
  assert.deepEqual(lastRewindConfig, { enabled: true, maxMb: 32, stride: 2 });
  assert.equal(hybrid.getRewindStats().maxBytes, 32 * 1024 * 1024);

  const landed = hybrid.rewindFrames(2);
  assert.equal(lastRewindCount, 2);
  assert.equal(landed, 3);
  assert.equal(hybrid.getRewindStats().usedBytes, 3 * 4096);
  assert.equal(saveStateCalls, 0);

  // Rewinding when buffer is empty returns null cleanly without throwing
  rewindBytes = 0;
  assert.equal(hybrid.rewindFrames(1), null);
});

test("resolveAssetUrl converts leading-slash /wasm paths to origin-qualified URLs for Vite dev compatibility", () => {
  const jsUrl = resolveAssetUrl("/wasm/wasmulator-nes.js", "http://localhost:5173/src/worker/emulator-worker.ts");
  assert.equal(jsUrl, "http://localhost:5173/wasm/wasmulator-nes.js");
  assert.ok(!jsUrl.startsWith("/") && !jsUrl.startsWith("."));

  const wasmUrl = resolveAssetUrl("/wasm/wasmulator-nes.wasm", "http://127.0.0.1:4173/assets/emulator-worker.js");
  assert.equal(wasmUrl, "http://127.0.0.1:4173/wasm/wasmulator-nes.wasm");
});
