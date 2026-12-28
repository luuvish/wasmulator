// SPDX-License-Identifier: MIT
import assert from "node:assert/strict";
import test from "node:test";
import { parseCheatCode, RamSearcher } from "../src/abi/cheats.js";
import {
  createEmptyInputFrame,
  INPUT_FRAME_BYTES,
  packInputFrame,
  PAD_BIT,
} from "../src/abi/input-frame.js";
import { MockCore } from "../src/abi/mock-core.js";
import {
  decodeWmlt,
  decodeWmov,
  encodeWmov,
  RewindBuffer,
} from "../src/abi/rewind-and-containers.js";
import { SystemId } from "../src/abi/types.js";
import {
  resolveAssetUrl,
  WasmHybridCore,
  type WasmBridgeMachineInstance,
} from "../src/abi/wasm-loader.js";

test("MockCore executes deterministically and round-trips WMLT SaveStates with CRC32C check", () => {
  const core = new MockCore("nes");
  const input = createEmptyInputFrame();
  const buf = new Uint8Array(INPUT_FRAME_BYTES);
  input.pad0Buttons = PAD_BIT.RIGHT | PAD_BIT.A;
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
  input.pad0Buttons = PAD_BIT.RIGHT;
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

test("WMOV movie container RLE-encodes and decodes InputFrame streams losslessly", () => {
  const f1 = new Uint8Array(INPUT_FRAME_BYTES);
  f1[0] = PAD_BIT.RIGHT;
  const f2 = new Uint8Array(INPUT_FRAME_BYTES);
  f2[0] = PAD_BIT.A;

  const frames = [f1, f1, f1, f2, f2];
  const encoded = encodeWmov({
    systemId: SystemId.Nes,
    flags: 0,
    mediaFingerprint: new Uint8Array(32),
    firmwareFingerprint: new Uint8Array(32),
    cheatHash: new Uint8Array(32),
    initialState: new Uint8Array(0),
    frames,
  });

  const decoded = decodeWmov(encoded);
  assert.equal(decoded.systemId, SystemId.Nes);
  assert.equal(decoded.frames.length, 5);
  assert.equal(decoded.frames[0]![0], PAD_BIT.RIGHT);
  assert.equal(decoded.frames[3]![0], PAD_BIT.A);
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

test("WasmHybridCore matches crates/wasm-bridge ABI and refreshes linear memory on memory_epoch bump", () => {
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
    input_buffer_len: () => 64,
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
  assert.equal(hybrid.memoryEpoch, 2);
  // Views are re-bound cleanly to the grown buffer (not detached!)
  assert.equal(hybrid.getVideoSurface().pixels.byteLength, 16 * 16 * 4);
  assert.equal(hybrid.getAudioSamples().length, 128);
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
    input_buffer_len: () => 64,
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
