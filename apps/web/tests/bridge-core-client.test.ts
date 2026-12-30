// SPDX-License-Identifier: MIT
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import test from "node:test";
import {
  BUTTON_BITS,
  createEmptyInputFrame,
  INPUT_FRAME_BYTES,
  packInputFrame,
  unpackInputFrame,
} from "../src/abi/input-frame.js";
import {
  WasmHybridCore,
  type BridgeDragFileLike,
  type EmulatorWorkerClientLike,
} from "../src/bridge/core-instance.js";
import {
  BRIDGE_INLINE_MEDIA_LIMIT_BYTES,
  isLoopbackHost,
  LocalBridgeCore,
  parseBridgeFragment,
  parseBridgeFragmentResult,
  parseBridgeHostPort,
  type BridgeAudioSink,
  type BridgeFrameTelemetry,
  type BridgeWebSocketLike,
} from "../src/bridge/local-bridge-core.js";
import {
  BridgeAudioSampleFormat,
  BridgeBlockReadStatus,
  BridgeGpuBackendCode,
  BridgeJitMode,
  BridgeMsgType,
  BridgeVideoCodec,
  decodeBase64,
  decodeBridgeMessage,
  encodeAudioPacket,
  encodeAuthOk,
  encodeBase64,
  encodeBlockReadReq,
  encodeControlResp,
  encodeError,
  encodeFrameMeta,
  encodeVideoPacket,
  type DecodedBridgeMessage,
} from "../src/bridge/protocol.js";

function expectMsg<T extends BridgeMsgType>(
  msg: DecodedBridgeMessage,
  expected: T,
): Extract<DecodedBridgeMessage, { type: T }> {
  assert.equal(msg.type, expected);
  return msg as Extract<DecodedBridgeMessage, { type: T }>;
}

class MockBridgeWebSocket implements BridgeWebSocketLike {
  binaryType = "arraybuffer";
  readyState = 0; // CONNECTING
  onopen: ((ev: unknown) => void) | null = null;
  onclose: ((ev: { code?: number; reason?: string }) => void) | null = null;
  onerror: ((ev: unknown) => void) | null = null;
  onmessage: ((ev: { data: unknown }) => void) | null = null;

  readonly url: string;
  readonly sent: Uint8Array[] = [];
  closeCalls = 0;

  constructor(url: string) {
    this.url = url;
  }

  send(data: Uint8Array | ArrayBuffer): void {
    const bytes = data instanceof Uint8Array ? new Uint8Array(data) : new Uint8Array(data);
    this.sent.push(bytes);
  }

  close(code = 1000, reason = ""): void {
    this.closeCalls++;
    this.readyState = 3; // CLOSED
    this.onclose?.({ code, reason });
  }

  simulateOpen(): void {
    this.readyState = 1; // OPEN
    this.onopen?.({});
  }

  simulateServerBytes(bytes: Uint8Array): void {
    this.onmessage?.({ data: bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength) });
  }
}

test("parseBridgeFragment enforces strict loopback hosts and immediately strips tokens via history.replaceState", () => {
  assert.equal(isLoopbackHost("127.0.0.1"), true);
  assert.equal(isLoopbackHost("localhost"), true);
  assert.equal(isLoopbackHost("LOCALHOST"), true);
  assert.equal(isLoopbackHost("0.0.0.0"), false);
  assert.equal(isLoopbackHost("192.168.1.42"), false);
  assert.equal(isLoopbackHost("127.0.0.1.evil.example"), false);

  const replaceCalls: Array<{ state: unknown; url: string }> = [];
  const makeMockWin = (hash: string) => ({
    location: { pathname: "/app/", search: "?sys=psp", hash },
    history: {
      state: { tab: 1 },
      replaceState(state: unknown, _unused: string, url?: string | URL | null) {
        replaceCalls.push({ state, url: String(url ?? "") });
      },
    },
  });

  // 1. Valid 127.0.0.1 fragment -> parsed AND immediately stripped from history
  const win1 = makeMockWin("#bridge=127.0.0.1:17890&token=oneTimeSecret_123");
  const cfg1 = parseBridgeFragment(win1.location.hash, win1);
  assert.deepEqual(cfg1, {
    host: "127.0.0.1",
    port: 17890,
    hostPort: "127.0.0.1:17890",
    token: "oneTimeSecret_123",
    wsUrl: "ws://127.0.0.1:17890/ws",
  });
  assert.equal(replaceCalls.length, 1);
  assert.equal(replaceCalls[0]!.url, "/app/?sys=psp");

  // 2. Valid localhost fragment
  const win2 = makeMockWin("#bridge=localhost:18080&token=tok-abc");
  const cfg2 = parseBridgeFragment(win2.location.hash, win2);
  assert.equal(cfg2?.wsUrl, "ws://localhost:18080/ws");
  assert.equal(cfg2?.token, "tok-abc");

  // 3. Non-loopback host in fragment -> REJECTED, and token is STILL stripped from history!
  const beforeStripCount = replaceCalls.length;
  const winLan = makeMockWin("#bridge=192.168.1.50:17890&token=leaked-tok");
  const lanRes = parseBridgeFragmentResult(winLan.location.hash, winLan);
  assert.equal(lanRes.kind, "rejected");
  if (lanRes.kind === "rejected") {
    assert.ok(lanRes.reason.includes("non-loopback"));
  }
  assert.equal(replaceCalls.length, beforeStripCount + 1);

  for (const badHash of [
    "#bridge=evil.com:17890&token=abc",
    "#bridge=0.0.0.0:17890&token=abc",
    "#bridge=127.0.0.1.evil.com:17890&token=abc",
    "#bridge=127.0.0.1:99999&token=abc",
    "#bridge=127.0.0.1:17890",
  ]) {
    assert.equal(parseBridgeFragment(badHash, undefined), null, `expected reject for ${badHash}`);
  }

  // 4. Unrelated hash does NOT call replaceState
  const beforeNoop = replaceCalls.length;
  const winNone = makeMockWin("#section-help");
  assert.equal(parseBridgeFragment(winNone.location.hash, winNone), null);
  assert.equal(replaceCalls.length, beforeNoop);

  // 5. Explicit user entry may opt into non-loopback host when allowNonLoopback=true
  assert.throws(() => parseBridgeHostPort("10.0.0.5:17890", false), /non-loopback/);
  const explicitLan = parseBridgeHostPort("10.0.0.5:17890", true);
  assert.equal(explicitLan.wsUrl, "ws://10.0.0.5:17890/ws");
});

test("LocalBridgeCore executes Hello/AuthOk handshake, InputPacket->Video/Audio/FrameMeta dispatch, and Control RPCs", async () => {
  let ws!: MockBridgeWebSocket;
  const pushedAudio: Float32Array[] = [];
  const metaEvents: BridgeFrameTelemetry[] = [];
  let audioCleared = 0;

  const audioSink: BridgeAudioSink = {
    pushStereoFloat32(samples) {
      pushedAudio.push(samples);
    },
    getWatermark() {
      return { bufferedFrames: 2048, capacityFrames: 8192 };
    },
    clear() {
      audioCleared++;
    },
  };

  const bridge = new LocalBridgeCore({
    audioSink,
    webCodecsCapabilities: { h264: true, av1: false },
    watermarkIntervalPackets: 2,
    webSocketFactory(url) {
      ws = new MockBridgeWebSocket(url);
      return ws;
    },
    callbacks: {
      onFrameMeta(meta) {
        metaEvents.push(meta);
      },
    },
  });

  // 1. Connect + Hello/AuthOk handshake
  const connectPromise = bridge.connect({
    hostPort: "127.0.0.1:17890",
    token: "pair-token-xyz",
  });

  // Allow microtask for wsFactory invocation
  await Promise.resolve();
  assert.equal(ws.url, "ws://127.0.0.1:17890/ws");
  ws.simulateOpen();

  assert.equal(ws.sent.length, 1);
  const helloMsg = expectMsg(decodeBridgeMessage(ws.sent[0]!), BridgeMsgType.Hello);
  assert.equal(helloMsg.payload.protocolVersion, 1);
  assert.equal(helloMsg.payload.token, "pair-token-xyz");
  assert.equal(helloMsg.payload.clientName, "wasmulator-web");
  assert.equal(helloMsg.payload.supportsWebCodecsH264, true);
  assert.equal(helloMsg.payload.supportsWebCodecsAv1, false);

  ws.simulateServerBytes(
    encodeAuthOk({
      protocolVersion: 1,
      sessionToken: "sess-999",
      hostKind: "rust-cli",
      gpuBackend: "wgpu-metal",
      jitBackend: "cranelift",
      availableSystems: ["nes", "nds", "psp"],
      rewindCapMb: 256,
      hasLocalLibrary: true,
    }),
  );

  const auth = await connectPromise;
  assert.equal(bridge.connected, true);
  assert.equal(bridge.sessionToken, "sess-999");
  assert.equal(auth.gpuBackend, "wgpu-metal");
  assert.equal(auth.jitBackend, "cranelift");

  // 2. Step sends 140B InputPacket with canonical 128B InputFrame
  const inputFrame = createEmptyInputFrame();
  inputFrame.padButtons[0] = BUTTON_BITS.B | BUTTON_BITS.RIGHT;
  const packed = new Uint8Array(INPUT_FRAME_BYTES);
  packInputFrame(inputFrame, packed);

  const sentCountBefore = ws.sent.length;
  assert.equal(bridge.step(1, 0, false, packed), true);
  assert.equal(ws.sent.length, sentCountBefore + 1);
  const inputMsg = expectMsg(decodeBridgeMessage(ws.sent[ws.sent.length - 1]!), BridgeMsgType.InputPacket);
  assert.equal(inputMsg.payload.inputSeq, 1);
  assert.equal(unpackInputFrame(inputMsg.payload.inputFrame).padButtons[0], BUTTON_BITS.B | BUTTON_BITS.RIGHT);

  // 3. Server sends VideoPacket (4x2 RawRgba) -> VideoPresenter updates display 0 framebuffer
  const rgba = new Uint8Array(4 * 2 * 4);
  rgba.fill(0xab);
  ws.simulateServerBytes(
    encodeVideoPacket({
      frameSeq: 1,
      displayId: 0,
      codec: BridgeVideoCodec.RawRgba,
      width: 4,
      height: 2,
      tileSize: 32,
      tileCount: 0,
      uncompressedLen: rgba.byteLength,
      keyframe: true,
      payload: rgba,
    }),
  );
  const fb = bridge.videoPresenter.getDisplayFramebuffer(0);
  assert.ok(fb);
  assert.equal(fb.width, 4);
  assert.equal(fb.height, 2);
  assert.equal(fb.rgba[0], 0xab);

  // 4. Server sends 2 AudioPackets -> pushed to audioSink AND emits periodic AudioWatermark
  const pcm = new Uint8Array(2 * 2 * 4);
  const pcmDv = new DataView(pcm.buffer);
  pcmDv.setFloat32(0, 0.5, true);
  pcmDv.setFloat32(4, -0.5, true);
  pcmDv.setFloat32(8, 0.25, true);
  pcmDv.setFloat32(12, -0.25, true);
  const wmSentBefore = ws.sent.length;
  ws.simulateServerBytes(
    encodeAudioPacket({
      frameSeq: 1,
      sampleRate: 48000,
      channels: 2,
      sampleFormat: BridgeAudioSampleFormat.F32Le,
      sampleFrames: 2,
      pcmBytes: pcm,
    }),
  );
  ws.simulateServerBytes(
    encodeAudioPacket({
      frameSeq: 2,
      sampleRate: 48000,
      channels: 2,
      sampleFormat: BridgeAudioSampleFormat.F32Le,
      sampleFrames: 2,
      pcmBytes: pcm,
    }),
  );
  assert.equal(pushedAudio.length, 2);
  assert.deepEqual(Array.from(pushedAudio[0]!), [0.5, -0.5, 0.25, -0.25]);
  assert.equal(ws.sent.length, wmSentBefore + 1);
  const wmMsg = expectMsg(decodeBridgeMessage(ws.sent[ws.sent.length - 1]!), BridgeMsgType.AudioWatermark);
  assert.deepEqual(wmMsg.payload, { bufferedFrames: 2048, capacityFrames: 8192 });

  // 5. Server sends FrameMeta -> updates rumble & HUD telemetry
  ws.simulateServerBytes(
    encodeFrameMeta({
      frameSeq: 1,
      rumble: [
        [200, 100],
        [0, 0],
        [0, 0],
        [50, 25],
      ],
      coreMs: 3.25,
      gpuMs: 1.5,
      encodeMs: 0.25,
      jitMode: BridgeJitMode.Cranelift,
      videoTier: BridgeVideoCodec.Lz4DirtyTiles,
      gpuBackend: BridgeGpuBackendCode.Metal,
      flags: 0,
      persistentDirty: false,
      rewindActive: false,
      rewindUsedKiB: 4096,
      rewindCapKiB: 262144,
      rewindFrames: 120,
      cyclesExecuted: 500_000n,
    }),
  );
  assert.equal(metaEvents.length, 1);
  assert.deepEqual(metaEvents[0]!.rumble[0], [200, 100]);
  assert.deepEqual(metaEvents[0]!.rumble[3], [50, 25]);
  assert.equal(metaEvents[0]!.gpuLabel, "Host wgpu (Metal)");
  assert.equal(metaEvents[0]!.jitLabel, "Cranelift");
  assert.equal(metaEvents[0]!.videoModeLabel, "Native Bridge [Raw/LZ4]");
  assert.equal(metaEvents[0]!.audioFillPct, 25);

  // 6. Control RPCs: listLibrary (both `items`+`inferredSystem` and `entries`), loadLocalBridgeFile, saveState (`wmltBase64`), setVideoMode
  const libPromise = bridge.listLibrary();
  const libReq = expectMsg(decodeBridgeMessage(ws.sent[ws.sent.length - 1]!), BridgeMsgType.ControlReq);
  assert.equal(libReq.payload.op, "list_library");
  ws.simulateServerBytes(
    encodeControlResp({
      reqId: libReq.payload.reqId,
      ok: true,
      result: {
        items: [
          {
            relPath: "psp/demo.iso",
            name: "demo.iso",
            sizeBytes: 1_500_000_000,
            inferredSystem: "psp",
          },
        ],
      },
    }),
  );
  const lib = await libPromise;
  assert.equal(lib.length, 1);
  assert.equal(lib[0]!.relPath, "psp/demo.iso");
  assert.equal(lib[0]!.systemSlug, "psp");

  const bootPromise = bridge.loadLocalBridgeFile("psp", "psp/demo.iso");
  const bootReq = expectMsg(decodeBridgeMessage(ws.sent[ws.sent.length - 1]!), BridgeMsgType.ControlReq);
  assert.equal(bootReq.payload.op, "load_system");
  assert.deepEqual(bootReq.payload.params, {
    system: "psp",
    path: "psp/demo.iso",
    relPath: "psp/demo.iso",
  });
  ws.simulateServerBytes(encodeControlResp({ reqId: bootReq.payload.reqId, ok: true, result: {} }));
  const bootDesc = await bootPromise;
  assert.equal(bootDesc.slug, "psp");

  const savePromise = bridge.saveState();
  const saveReq = expectMsg(decodeBridgeMessage(ws.sent[ws.sent.length - 1]!), BridgeMsgType.ControlReq);
  assert.equal(saveReq.payload.op, "save_state");
  const wmltBytes = new Uint8Array([0x57, 0x4d, 0x4c, 0x54, 0x01, 0x02]);
  ws.simulateServerBytes(
    encodeControlResp({
      reqId: saveReq.payload.reqId,
      ok: true,
      result: { wmltBase64: encodeBase64(wmltBytes) },
    }),
  );
  const saved = await savePromise;
  assert.deepEqual(Array.from(saved), Array.from(wmltBytes));

  // 7. Post-handshake BridgeMsgType.Error decrements inFlightFrames so isBusy never wedges
  assert.equal(bridge.isBusy, false);
  bridge.step(2, 0, false, packed);
  assert.equal(bridge.isBusy, true);
  ws.simulateServerBytes(encodeError({ code: "EXEC_ERROR", message: "No machine loaded" }));
  assert.equal(bridge.isBusy, false);

  const modePromise = bridge.setVideoMode("force-lossless");
  const modeReq = expectMsg(decodeBridgeMessage(ws.sent[ws.sent.length - 1]!), BridgeMsgType.ControlReq);
  assert.equal(modeReq.payload.op, "set_video_mode");
  assert.deepEqual(modeReq.payload.params, { mode: "force-lossless" });
  ws.simulateServerBytes(encodeControlResp({ reqId: modeReq.payload.reqId, ok: true }));
  await modePromise;
  assert.equal(bridge.videoMode, "force-lossless");

  bridge.disconnect("test complete");
  assert.equal(bridge.connected, false);
  assert.ok(audioCleared >= 1);
});

test("LocalBridgeCore handles Dual Media drag-and-drop: inline (<=64 MiB) and >64 MiB virtual Blob BlockReadReq/Resp", async () => {
  let ws!: MockBridgeWebSocket;
  const bridge = new LocalBridgeCore({
    webCodecsCapabilities: { h264: false, av1: false },
    webSocketFactory(url) {
      ws = new MockBridgeWebSocket(url);
      return ws;
    },
  });

  const connP = bridge.connect({ hostPort: "localhost:17890", token: "tok" });
  await Promise.resolve();
  ws.simulateOpen();
  ws.simulateServerBytes(
    encodeAuthOk({
      protocolVersion: 1,
      sessionToken: "sess-drag",
      hostKind: "napi-node",
      gpuBackend: "wgpu-vulkan",
      jitBackend: "cranelift",
      availableSystems: ["nes", "psp"],
      rewindCapMb: 256,
      hasLocalLibrary: false,
    }),
  );
  await connP;

  // 1. Small file (<= 64 MiB) -> mode: "inline" with base64 bytes
  const smallPayload = new Uint8Array([0x4e, 0x45, 0x53, 0x1a, 0x01, 0x01, 0x00, 0x00]);
  const smallFile: BridgeDragFileLike = {
    name: "homebrew.nes",
    size: smallPayload.byteLength,
    async arrayBuffer() {
      return smallPayload.buffer.slice(0);
    },
    slice(start = 0, end = smallPayload.byteLength) {
      return {
        async arrayBuffer() {
          return smallPayload.slice(start, end).buffer;
        },
      };
    },
  };
  const inlineP = bridge.mountDragFile(0, smallFile, "nes");
  await new Promise((r) => setTimeout(r, 0));
  const inlineReq = expectMsg(decodeBridgeMessage(ws.sent[ws.sent.length - 1]!), BridgeMsgType.ControlReq);
  assert.equal(inlineReq.payload.op, "mount_drag_media");
  assert.equal(inlineReq.payload.params?.mode, "inline");
  assert.equal(inlineReq.payload.params?.fileName, "homebrew.nes");
  assert.equal(inlineReq.payload.params?.system, "nes");
  assert.deepEqual(
    Array.from(decodeBase64(String(inlineReq.payload.params?.dataBase64))),
    Array.from(smallPayload),
  );
  ws.simulateServerBytes(encodeControlResp({ reqId: inlineReq.payload.reqId, ok: true }));
  assert.equal(await inlineP, "inline");

  // 2. Virtual 4.7 GiB (> 64 MiB) disc image -> mode: "remote-chunks" with ZERO full-file read!
  const virtualDiscSize = 4_700_000_000; // > 4 GiB AND > BRIDGE_INLINE_MEDIA_LIMIT_BYTES
  assert.ok(virtualDiscSize > BRIDGE_INLINE_MEDIA_LIMIT_BYTES);
  const hugeVirtualFile: BridgeDragFileLike = {
    name: "huge-disc.iso",
    size: virtualDiscSize,
    async arrayBuffer() {
      throw new Error("BUG: arrayBuffer() must NEVER be called for >64 MiB files!");
    },
    slice(start = 0, end = virtualDiscSize) {
      return {
        async arrayBuffer() {
          const len = Math.max(0, Math.min(virtualDiscSize, end) - start);
          const buf = new Uint8Array(len);
          for (let i = 0; i < len; i++) {
            buf[i] = ((start + i) * 17 + 3) & 0xff;
          }
          return buf.buffer;
        },
      };
    },
  };

  const remoteP = bridge.mountDragFile(0, hugeVirtualFile, "psp");
  await new Promise((r) => setTimeout(r, 0));
  const remoteReq = expectMsg(decodeBridgeMessage(ws.sent[ws.sent.length - 1]!), BridgeMsgType.ControlReq);
  assert.equal(remoteReq.payload.op, "mount_drag_media");
  assert.deepEqual(remoteReq.payload.params, {
    mode: "remote-chunks",
    slotId: 0,
    fileName: "huge-disc.iso",
    sizeBytes: virtualDiscSize,
    system: "psp",
  });
  ws.simulateServerBytes(encodeControlResp({ reqId: remoteReq.payload.reqId, ok: true }));
  assert.equal(await remoteP, "remote-chunks");

  // 3. Bridge requests a 64 KiB block past 4 GiB offset -> LocalBridgeCore replies with BlockReadResp(Ok)
  const highOffset = 4_500_000_000n;
  const sentBeforeRead = ws.sent.length;
  ws.simulateServerBytes(
    encodeBlockReadReq({ reqId: 501, slotId: 0, offset: highOffset, length: 64 }),
  );
  await new Promise((r) => setTimeout(r, 5));
  assert.equal(ws.sent.length, sentBeforeRead + 1);
  const respOk = expectMsg(decodeBridgeMessage(ws.sent[ws.sent.length - 1]!), BridgeMsgType.BlockReadResp);
  assert.equal(respOk.payload.reqId, 501);
  assert.equal(respOk.payload.status, BridgeBlockReadStatus.Ok);
  assert.equal(respOk.payload.data.byteLength, 64);
  for (let i = 0; i < 64; i++) {
    assert.equal(respOk.payload.data[i], ((Number(highOffset) + i) * 17 + 3) & 0xff);
  }

  // 4. Bridge requests past EOF -> BlockReadResp(Eof)
  ws.simulateServerBytes(
    encodeBlockReadReq({ reqId: 502, slotId: 0, offset: BigInt(virtualDiscSize), length: 64 }),
  );
  await new Promise((r) => setTimeout(r, 5));
  const respEof = expectMsg(decodeBridgeMessage(ws.sent[ws.sent.length - 1]!), BridgeMsgType.BlockReadResp);
  assert.equal(respEof.payload.reqId, 502);
  assert.equal(respEof.payload.status, BridgeBlockReadStatus.Eof);
  assert.equal(respEof.payload.data.byteLength, 0);

  // 5. Bridge requests unmounted slot -> BlockReadResp(IoError)
  ws.simulateServerBytes(
    encodeBlockReadReq({ reqId: 503, slotId: 3, offset: 0n, length: 64 }),
  );
  await new Promise((r) => setTimeout(r, 5));
  const respErr = expectMsg(decodeBridgeMessage(ws.sent[ws.sent.length - 1]!), BridgeMsgType.BlockReadResp);
  assert.equal(respErr.payload.reqId, 503);
  assert.equal(respErr.payload.status, BridgeBlockReadStatus.IoError);

  bridge.disconnect();
});

test("LocalBridgeCore rejects handshake cleanly on Bridge Error frame and WasmHybridCore adapts EmulatorWorkerClient", async () => {
  let ws!: MockBridgeWebSocket;
  const bridge = new LocalBridgeCore({
    webCodecsCapabilities: { h264: false, av1: false },
    webSocketFactory(url) {
      ws = new MockBridgeWebSocket(url);
      return ws;
    },
  });

  const connP = bridge.connect({ hostPort: "127.0.0.1:17890", token: "bad-tok" });
  await Promise.resolve();
  ws.simulateOpen();
  ws.simulateServerBytes(encodeError({ code: "AUTH_INVALID", message: "Token already used" }));

  let caughtMsg = "";
  try {
    await connP;
  } catch (err) {
    caughtMsg = err instanceof Error ? err.message : String(err);
  }
  assert.ok(caughtMsg.includes("AUTH_INVALID"));
  assert.equal(bridge.connected, false);

  // WasmHybridCore delegates cleanly to EmulatorWorkerClientLike
  const calls: string[] = [];
  const fakeWorker: EmulatorWorkerClientLike = {
    isBusy: false,
    loadSystem(s) {
      calls.push(`load:${s}`);
    },
    reset(k) {
      calls.push(`reset:${k}`);
    },
    step(steps) {
      calls.push(`step:${steps}`);
      return true;
    },
    rewindStep(steps) {
      calls.push(`rewind:${steps}`);
      return true;
    },
    mountMediaFile() {
      calls.push("mountFile");
    },
    mountMediaBytes() {
      calls.push("mountBytes");
    },
    ejectMedia(slot) {
      calls.push(`eject:${slot}`);
    },
    mountFirmware(k) {
      calls.push(`fw:${k}`);
    },
    async saveState() {
      return new Uint8Array([1, 2, 3]);
    },
    async loadState() {
      calls.push("loadState");
    },
    syncCheats() {
      calls.push("syncCheats");
    },
    setRewindConfig() {
      calls.push("rewindCfg");
    },
    resize() {
      calls.push("resize");
    },
    dispose() {
      calls.push("dispose");
    },
  };

  const hybrid = new WasmHybridCore(fakeWorker);
  assert.equal(hybrid.kind, "wasm");
  assert.equal(hybrid.connected, true);
  hybrid.loadSystem("psp");
  hybrid.reset("soft");
  hybrid.step(1, 0, false, new Uint8Array(INPUT_FRAME_BYTES));
  hybrid.rewindStep(2);
  hybrid.ejectMedia(0);
  hybrid.mountFirmware("psx-bios", new Uint8Array(4));
  assert.deepEqual(Array.from(await hybrid.saveState()), [1, 2, 3]);
  await hybrid.loadState(new Uint8Array(4));
  hybrid.syncCheats([]);
  hybrid.setRewindConfig(true, 64);
  hybrid.resize(640, 480);
  hybrid.dispose();
  assert.equal(hybrid.connected, false);
  assert.deepEqual(calls, [
    "load:psp",
    "reset:soft",
    "step:1",
    "rewind:2",
    "eject:0",
    "fw:psx-bios",
    "loadState",
    "syncCheats",
    "rewindCfg",
    "resize",
    "dispose",
  ]);
});

test("UI components and AppShell wire Local Native Bridge panel, badges, HUD telemetry, and fragment stripping cleanly", () => {
  const toolbarSrc = readFileSync(resolve(process.cwd(), "src/ui/components/wmul-toolbar.ts"), "utf8");
  const hudSrc = readFileSync(resolve(process.cwd(), "src/ui/components/wmul-hud.ts"), "utf8");
  const bridgePanelSrc = readFileSync(resolve(process.cwd(), "src/ui/components/wmul-bridge-panel.ts"), "utf8");
  const shellSrc = readFileSync(resolve(process.cwd(), "src/ui/app-shell.ts"), "utf8");

  assert.ok(toolbarSrc.includes('data-panel="bridge"'));
  assert.ok(toolbarSrc.includes("Pure WASM"));
  assert.ok(toolbarSrc.includes("Native Bridge"));

  assert.ok(hudSrc.includes("runtimeModeLabel"));
  assert.ok(hudSrc.includes("gpuLabel"));
  assert.ok(hudSrc.includes("cpuJitLabel"));

  assert.ok(bridgePanelSrc.includes("127.0.0.1:17890"));
  assert.ok(bridgePanelSrc.includes("force-lossless"));
  assert.ok(bridgePanelSrc.includes("wmul:bridge-connect"));
  assert.ok(bridgePanelSrc.includes("wmul:bridge-boot-library"));

  assert.ok(shellSrc.includes("parseBridgeFragmentResult"));
  assert.ok(shellSrc.includes("new WasmHybridCore(this.workerClient)"));
  assert.ok(shellSrc.includes("new LocalBridgeCore("));
  assert.ok(shellSrc.includes("wmul-bridge-panel"));
  assert.ok(shellSrc.includes("!this.bridgeSystemLoaded"));
  assert.ok(shellSrc.includes("mountDragFile(targetSlot, file, this.systemSlug)"));
});
