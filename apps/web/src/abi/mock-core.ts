// SPDX-License-Identifier: MIT
// Built-in clean-room interactive test-pattern mock core adapter (used until per-system .wasm is placed in public/wasm/).

import { generateNtscYiqPalette } from "../renderer/calibration.js";
import { createEmptyInputFrame, PAD_BIT, unpackInputFrame } from "./input-frame.js";
import { decodeWmlt, encodeWmlt } from "./rewind-and-containers.js";
import {
  SystemId,
  systemIdFromSlug,
  type CheatEntry,
  type CoreInstance,
  type FrameStats,
  type ResetKind,
  type SystemDescriptor,
  type SystemSlug,
  type VideoSurfaceView,
} from "./types.js";

const MOCK_SCHEMA_VERSION = 1;
const MOCK_WRAM_SIZE = 2048;
const MOCK_BATTERY_RAM_SIZE = 8192;

export function createSystemDescriptor(slug: SystemSlug): SystemDescriptor {
  switch (slug) {
    case "nes":
      return {
        id: SystemId.Nes,
        slug: "nes",
        displayName: "NES",
        nativeFpsNum: 39375000,
        nativeFpsDen: 655171,
        displays: [
          {
            id: 0,
            maxWidth: 256,
            maxHeight: 240,
            parNum: 8,
            parDen: 7,
            aspectNum: 4,
            aspectDen: 3,
            touchCapable: false,
          },
        ],
        inputPorts: [
          {
            portId: 0,
            label: "Player 1 Pad",
            device: {
              kind: "gamepad",
              buttons: ["UP", "DOWN", "LEFT", "RIGHT", "B", "A", "SELECT", "START"],
              axes: [],
            },
          },
          {
            portId: 1,
            label: "Player 2 Pad",
            device: {
              kind: "gamepad",
              buttons: ["UP", "DOWN", "LEFT", "RIGHT", "B", "A", "SELECT", "START"],
              axes: [],
            },
          },
        ],
        mediaSlots: [
          {
            slotId: 0,
            label: "Cartridge",
            extensions: [".nes", ".unf", ".fds"],
            writable: false,
            required: true,
          },
        ],
        firmwareSlots: [],
        supportsGpu3d: false,
        supportsSaveState: true,
        defaultRewindStride: 1,
      };
    case "msx":
      return {
        id: SystemId.Msx,
        slug: "msx",
        displayName: "MSX2+",
        nativeFpsNum: 60,
        nativeFpsDen: 1,
        displays: [
          {
            id: 0,
            maxWidth: 256,
            maxHeight: 212,
            parNum: 1,
            parDen: 1,
            aspectNum: 4,
            aspectDen: 3,
            touchCapable: false,
          },
        ],
        inputPorts: [
          {
            portId: 0,
            label: "Port A Pad",
            device: { kind: "gamepad", buttons: ["UP", "DOWN", "LEFT", "RIGHT", "A", "B"], axes: [] },
          },
          {
            portId: 1,
            label: "Port B Pad",
            device: { kind: "gamepad", buttons: ["UP", "DOWN", "LEFT", "RIGHT", "A", "B"], axes: [] },
          },
          {
            portId: 2,
            label: "MSX Keyboard",
            device: { kind: "keyboard-matrix", rows: 11, cols: 8, layouts: ["intl", "jis", "korean-2bulsik"] },
          },
        ],
        mediaSlots: [
          { slotId: 0, label: "Cartridge A", extensions: [".rom", ".mx1", ".mx2"], writable: false, required: false },
          { slotId: 1, label: "Floppy A", extensions: [".dsk"], writable: true, required: false },
          { slotId: 2, label: "Cassette", extensions: [".cas"], writable: false, required: false },
        ],
        firmwareSlots: [
          { slotId: 0, key: "msx-main-bios", label: "MAIN BIOS (or C-BIOS)", required: false },
          { slotId: 1, key: "msx-sub-bios", label: "SUB BIOS", required: false },
          { slotId: 2, key: "msx-hangul-rom", label: "Hangul / Kanji ROM", required: false },
          { slotId: 3, key: "msx-opl4-wavebank", label: "OPL4 Wavebank (BYO/Open)", required: false },
        ],
        supportsGpu3d: false,
        supportsSaveState: true,
        defaultRewindStride: 1,
      };
    case "snes":
      return {
        id: SystemId.Snes,
        slug: "snes",
        displayName: "SNES",
        nativeFpsNum: 39375000,
        nativeFpsDen: 655171,
        displays: [
          {
            id: 0,
            maxWidth: 256,
            maxHeight: 224,
            parNum: 8,
            parDen: 7,
            aspectNum: 4,
            aspectDen: 3,
            touchCapable: false,
          },
        ],
        inputPorts: [
          {
            portId: 0,
            label: "Player 1 Pad",
            device: {
              kind: "gamepad",
              buttons: ["UP", "DOWN", "LEFT", "RIGHT", "B", "A", "Y", "X", "L", "R", "SELECT", "START"],
              axes: [],
            },
          },
          {
            portId: 1,
            label: "Player 2 Pad",
            device: {
              kind: "gamepad",
              buttons: ["UP", "DOWN", "LEFT", "RIGHT", "B", "A", "Y", "X", "L", "R", "SELECT", "START"],
              axes: [],
            },
          },
        ],
        mediaSlots: [
          { slotId: 0, label: "Cartridge", extensions: [".sfc", ".smc"], writable: false, required: true },
        ],
        firmwareSlots: [
          { slotId: 0, key: "snes-dsp-lle", label: "Optional BYO DSP uPD77C25", required: false },
        ],
        supportsGpu3d: false,
        supportsSaveState: true,
        defaultRewindStride: 1,
      };
    case "nds":
      return {
        id: SystemId.Nds,
        slug: "nds",
        displayName: "NDS",
        nativeFpsNum: 33513982,
        nativeFpsDen: 560190,
        displays: [
          { id: 0, maxWidth: 256, maxHeight: 192, parNum: 1, parDen: 1, aspectNum: 4, aspectDen: 3, touchCapable: false },
          { id: 1, maxWidth: 256, maxHeight: 192, parNum: 1, parDen: 1, aspectNum: 4, aspectDen: 3, touchCapable: true },
        ],
        inputPorts: [
          {
            portId: 0,
            label: "Handheld Pad",
            device: {
              kind: "gamepad",
              buttons: ["UP", "DOWN", "LEFT", "RIGHT", "B", "A", "Y", "X", "L", "R", "SELECT", "START", "LID"],
              axes: [],
            },
          },
          {
            portId: 1,
            label: "Touch Screen",
            device: { kind: "pointer", displayId: 1, relative: false, buttons: 1 },
          },
          { portId: 2, label: "Microphone", device: { kind: "microphone" } },
        ],
        mediaSlots: [
          { slotId: 0, label: "Game Card", extensions: [".nds", ".srl"], writable: false, required: true },
        ],
        firmwareSlots: [
          { slotId: 0, key: "nds-bios7", label: "Optional BYO ARM7 BIOS", required: false },
          { slotId: 1, key: "nds-bios9", label: "Optional BYO ARM9 BIOS", required: false },
          { slotId: 2, key: "nds-firmware", label: "Optional BYO Firmware", required: false },
        ],
        supportsGpu3d: true,
        supportsSaveState: true,
        defaultRewindStride: 6,
      };
    case "psp":
      return {
        id: SystemId.Psp,
        slug: "psp",
        displayName: "PSP",
        nativeFpsNum: 60000,
        nativeFpsDen: 1001,
        displays: [
          { id: 0, maxWidth: 480, maxHeight: 272, parNum: 1, parDen: 1, aspectNum: 16, aspectDen: 9, touchCapable: false },
        ],
        inputPorts: [
          {
            portId: 0,
            label: "Handheld Controls",
            device: {
              kind: "gamepad",
              buttons: ["UP", "DOWN", "LEFT", "RIGHT", "N", "S", "E", "W", "L", "R", "SELECT", "START", "HOME"],
              axes: ["ANALOG_X", "ANALOG_Y"],
            },
          },
        ],
        mediaSlots: [
          { slotId: 0, label: "Disc / Homebrew", extensions: [".iso", ".cso", ".pbp", ".elf", ".prx"], writable: false, required: true },
        ],
        firmwareSlots: [
          { slotId: 0, key: "psp-font", label: "Optional BYO Font", required: false },
        ],
        supportsGpu3d: true,
        supportsSaveState: true,
        defaultRewindStride: 8,
      };
  }
}

export class MockCore implements CoreInstance {
  readonly isMock = true;
  readonly handlesNativeRewind = false;
  readonly descriptor: SystemDescriptor;
  readonly memoryEpoch = 1;

  private readonly width: number;
  private readonly height: number;
  private readonly rgba: Uint8Array;
  private readonly wram = new Uint8Array(MOCK_WRAM_SIZE);
  private readonly batteryRam = new Uint8Array(MOCK_BATTERY_RAM_SIZE);
  private batteryDirty = false;
  private paletteRgb: Uint8Array = generateNtscYiqPalette();
  private sampleRate = 48000;
  private drcRatio = 1.0;
  private audioBuffer = new Float32Array(2048 * 2);
  private lastAudioFrames = 0;
  private phase = 0;

  private frameIndex = 0;
  private p1X = 96;
  private p1Y = 120;
  private p2X = 160;
  private p2Y = 120;
  private mediaFingerprint = new Uint8Array(32);
  private mediaColorSeed = 0;
  private activeCheats: readonly CheatEntry[] = [];
  private readonly decodedInput = createEmptyInputFrame();

  constructor(slug: SystemSlug = "nes") {
    this.descriptor = createSystemDescriptor(slug);
    const primary = this.descriptor.displays[0]!;
    this.width = primary.maxWidth;
    this.height = primary.maxHeight;
    this.rgba = new Uint8Array(this.width * this.height * 4);
    this.reset("hard");
  }

  reset(kind: ResetKind): void {
    this.frameIndex = 0;
    this.p1X = Math.floor(this.width * 0.35);
    this.p1Y = Math.floor(this.height * 0.5);
    this.p2X = Math.floor(this.width * 0.65);
    this.p2Y = Math.floor(this.height * 0.5);
    this.phase = 0;
    if (kind === "hard") {
      this.wram.fill(0);
    }
    this.syncWramFromState();
  }

  mountMedia(_slotId: number, name: string, bytes: Uint8Array): void {
    // Compute lightweight deterministic fingerprint from filename & header bytes
    this.mediaFingerprint.fill(0);
    let hash = 0x811c9dc5;
    for (let i = 0; i < name.length; i++) {
      hash = Math.imul(hash ^ name.charCodeAt(i), 0x01000193) >>> 0;
    }
    const sampleLimit = Math.min(bytes.byteLength, 4096);
    for (let i = 0; i < sampleLimit; i++) {
      hash = Math.imul(hash ^ bytes[i]!, 0x01000193) >>> 0;
      this.mediaFingerprint[i & 31] = (this.mediaFingerprint[i & 31]! ^ bytes[i]!) & 0xff;
    }
    this.mediaColorSeed = hash & 0x3f;
    this.reset("hard");
  }

  ejectMedia(_slotId: number): void {
    this.mediaFingerprint.fill(0);
    this.mediaColorSeed = 0;
    this.reset("hard");
  }

  setPalette(rgb192: Uint8Array | null): void {
    this.paletteRgb = rgb192 ? new Uint8Array(rgb192.subarray(0, 192)) : generateNtscYiqPalette();
  }

  setAudioSampleRate(sampleRate: number): void {
    this.sampleRate = Math.max(8000, Math.min(192000, sampleRate | 0));
  }

  setDrcRatio(ratio: number): void {
    this.drcRatio = Math.max(0.95, Math.min(1.05, ratio));
  }

  syncCheats(cheats: readonly CheatEntry[]): void {
    this.activeCheats = cheats;
  }

  readRam(offset: number, length: number): Uint8Array {
    const start = Math.max(0, Math.min(this.wram.length, offset | 0));
    const end = Math.max(start, Math.min(this.wram.length, start + (length | 0)));
    return new Uint8Array(this.wram.subarray(start, end));
  }

  writeRam(offset: number, data: Uint8Array): void {
    const start = Math.max(0, Math.min(this.wram.length, offset | 0));
    const count = Math.min(data.length, this.wram.length - start);
    this.wram.set(data.subarray(0, count), start);
    this.syncStateFromWram();
  }

  getRamSize(): number {
    return this.wram.length;
  }

  getBatteryRam(): Uint8Array | null {
    return new Uint8Array(this.batteryRam);
  }

  loadBatteryRam(bytes: Uint8Array): void {
    this.batteryRam.fill(0);
    this.batteryRam.set(bytes.subarray(0, this.batteryRam.length));
    this.batteryDirty = false;
  }

  consumeBatteryDirty(): boolean {
    const wasDirty = this.batteryDirty;
    this.batteryDirty = false;
    return wasDirty;
  }

  runFrame(inputBytes: Uint8Array, skipVideo = false): FrameStats {
    const t0 = performance.now();
    unpackInputFrame(inputBytes, 0, this.decodedInput);

    // Apply RAM cheats before frame update (zero hot-loop cost pattern)
    for (const cheat of this.activeCheats) {
      if (!cheat.enabled || cheat.kind !== "ram-write") continue;
      if (cheat.addr < this.wram.length) {
        this.wram[cheat.addr] = cheat.value & 0xff;
      }
    }
    this.syncStateFromWram();

    // Update Player 1 & Player 2 sprite positions from live input
    const p1 = this.decodedInput.pad0Buttons;
    const p2 = this.decodedInput.pad1Buttons;
    const speed = (p1 & PAD_BIT.B) !== 0 ? 3 : 2;
    if ((p1 & PAD_BIT.LEFT) !== 0) this.p1X = (this.p1X - speed + this.width) % this.width;
    if ((p1 & PAD_BIT.RIGHT) !== 0) this.p1X = (this.p1X + speed) % this.width;
    if ((p1 & PAD_BIT.UP) !== 0) this.p1Y = (this.p1Y - speed + this.height) % this.height;
    if ((p1 & PAD_BIT.DOWN) !== 0) this.p1Y = (this.p1Y + speed) % this.height;

    if ((p2 & PAD_BIT.LEFT) !== 0) this.p2X = (this.p2X - 2 + this.width) % this.width;
    if ((p2 & PAD_BIT.RIGHT) !== 0) this.p2X = (this.p2X + 2) % this.width;
    if ((p2 & PAD_BIT.UP) !== 0) this.p2Y = (this.p2Y - 2 + this.height) % this.height;
    if ((p2 & PAD_BIT.DOWN) !== 0) this.p2Y = (this.p2Y + 2) % this.height;

    // Persist score-like counter to battery RAM when Start is pressed so OPFS debounced flush can be observed
    if ((p1 & PAD_BIT.START) !== 0) {
      this.batteryRam[0] = ((this.batteryRam[0] ?? 0) + 1) & 0xff;
      this.batteryDirty = true;
    }

    this.frameIndex++;
    this.syncWramFromState();

    // Re-apply RAM freezes after update
    for (const cheat of this.activeCheats) {
      if (!cheat.enabled || cheat.kind !== "ram-write") continue;
      if (cheat.addr < this.wram.length) {
        this.wram[cheat.addr] = cheat.value & 0xff;
      }
    }
    this.syncStateFromWram();

    if (!skipVideo) {
      this.renderTestPattern(p1, p2);
    }

    // Generate clean 48 kHz (or host sampleRate) stereo audio
    const fps = this.descriptor.nativeFpsNum / this.descriptor.nativeFpsDen;
    const framesToGen = Math.max(
      128,
      Math.min(2048, Math.round((this.sampleRate / fps) * this.drcRatio)),
    );
    this.lastAudioFrames = framesToGen;

    const toneActive = (p1 & (PAD_BIT.A | PAD_BIT.B)) !== 0 || (p2 & (PAD_BIT.A | PAD_BIT.B)) !== 0;
    const freqHz = (p1 & PAD_BIT.A) !== 0 ? 440 : (p1 & PAD_BIT.B) !== 0 ? 330 : 523.25;
    const phaseStep = (2 * Math.PI * freqHz) / this.sampleRate;

    for (let i = 0; i < framesToGen; i++) {
      let s = 0;
      if (toneActive) {
        s = Math.sin(this.phase) >= 0 ? 0.08 : -0.08;
        this.phase += phaseStep;
        if (this.phase >= 2 * Math.PI) this.phase -= 2 * Math.PI;
      }
      this.audioBuffer[i * 2] = s;
      this.audioBuffer[i * 2 + 1] = s;
    }

    return {
      frameIndex: this.frameIndex,
      cyclesExecuted: 29780,
      audioFramesProduced: framesToGen,
      workerMs: performance.now() - t0,
      dirtyPagesCount: 1,
    };
  }

  getVideoSurface(_displayId = 0): VideoSurfaceView {
    return {
      displayId: 0,
      width: this.width,
      height: this.height,
      strideBytes: this.width * 4,
      format: "rgba8888",
      pixels: this.rgba,
      interlacedField: "progressive",
    };
  }

  getAudioSamples(): Float32Array {
    return this.audioBuffer.subarray(0, this.lastAudioFrames * 2);
  }

  saveState(): Uint8Array {
    // Guest state payload: [frameIndex u32, p1X u16, p1Y u16, p2X u16, p2Y u16, wram (2048 bytes)]
    const payload = new Uint8Array(12 + this.wram.length);
    const view = new DataView(payload.buffer);
    view.setUint32(0, this.frameIndex >>> 0, true);
    view.setUint16(4, this.p1X & 0xffff, true);
    view.setUint16(6, this.p1Y & 0xffff, true);
    view.setUint16(8, this.p2X & 0xffff, true);
    view.setUint16(10, this.p2Y & 0xffff, true);
    payload.set(this.wram, 12);

    return encodeWmlt({
      systemId: systemIdFromSlug(this.descriptor.slug),
      schemaVersion: MOCK_SCHEMA_VERSION,
      mediaFingerprint: this.mediaFingerprint,
      payload,
    });
  }

  loadState(bytes: Uint8Array): void {
    const container = decodeWmlt(bytes);
    if (container.systemId !== this.descriptor.id) {
      throw new Error(
        `SaveState system mismatch (expected ${this.descriptor.id}, got ${container.systemId})`,
      );
    }
    if (container.schemaVersion !== MOCK_SCHEMA_VERSION) {
      throw new Error(
        `SaveState schema mismatch (expected v${MOCK_SCHEMA_VERSION}, got v${container.schemaVersion})`,
      );
    }
    if (container.payload.byteLength < 12 + this.wram.length) {
      throw new Error("SaveState payload size mismatch");
    }
    const view = new DataView(
      container.payload.buffer,
      container.payload.byteOffset,
      12,
    );
    this.frameIndex = view.getUint32(0, true);
    this.p1X = view.getUint16(4, true) % this.width;
    this.p1Y = view.getUint16(6, true) % this.height;
    this.p2X = view.getUint16(8, true) % this.width;
    this.p2Y = view.getUint16(10, true) % this.height;
    this.wram.set(container.payload.subarray(12, 12 + this.wram.length));
  }

  dispose(): void {
    // Nothing to release in mock adapter
  }

  private syncWramFromState(): void {
    this.wram[0] = this.p1X & 0xff;
    this.wram[1] = this.p1Y & 0xff;
    this.wram[2] = this.p2X & 0xff;
    this.wram[3] = this.p2Y & 0xff;
    this.wram[4] = this.frameIndex & 0xff;
    this.wram[5] = (this.frameIndex >> 8) & 0xff;
  }

  private syncStateFromWram(): void {
    this.p1X = this.wram[0]! % this.width;
    this.p1Y = this.wram[1]! % this.height;
    this.p2X = this.wram[2]! % this.width;
    this.p2Y = this.wram[3]! % this.height;
  }

  private setPixelPal(x: number, y: number, palIdx: number): void {
    if (x < 0 || x >= this.width || y < 0 || y >= this.height) return;
    const p = (palIdx & 0x3f) * 3;
    const off = (y * this.width + x) * 4;
    this.rgba[off] = this.paletteRgb[p]!;
    this.rgba[off + 1] = this.paletteRgb[p + 1]!;
    this.rgba[off + 2] = this.paletteRgb[p + 2]!;
    this.rgba[off + 3] = 255;
  }

  private renderTestPattern(p1Buttons: number, p2Buttons: number): void {
    const w = this.width;
    const h = this.height;
    const scroll = this.frameIndex & 0xff;

    // 1. Background grid + 64-color NES palette bar strip at top + overscan marker border
    for (let y = 0; y < h; y++) {
      const inOverscan = h === 240 && (y < 8 || y >= h - 8);
      for (let x = 0; x < w; x++) {
        let palIdx = 0x0f; // dark background
        if (inOverscan) {
          // Visible checkerboard inside top/bottom 8px overscan region to verify crop toggle
          palIdx = ((x >> 3) + (y >> 2)) % 2 === 0 ? 0x16 : 0x00;
        } else if (y >= 16 && y < 48) {
          // Full 64-color palette swatch (16 cols x 4 rows)
          const row = Math.floor((y - 16) / 8) & 3;
          const col = Math.floor((x * 16) / w) & 15;
          palIdx = ((row << 4) | col) ^ (this.mediaColorSeed & 0x00);
        } else if (y === 52 || y === h - 16) {
          palIdx = 0x20; // crisp white rule
        } else {
          // Subtle scrolling checkerboard grid
          const gx = (x + (scroll >> 1)) & 15;
          const gy = y & 15;
          if (gx === 0 || gy === 0) {
            palIdx = (0x01 + (this.mediaColorSeed & 0x0b)) & 0x3f;
          } else {
            palIdx = 0x0f;
          }
        }
        this.setPixelPal(x, y, palIdx);
      }
    }

    // 2. Scanline pulse marker on left edge to make 60fps pacing visibly fluid
    const scanY = 56 + (this.frameIndex * 2) % Math.max(16, h - 76);
    for (let x = 4; x < 12; x++) {
      this.setPixelPal(x, scanY, 0x2a);
      this.setPixelPal(x, scanY + 1, 0x2a);
    }

    // 3. Draw Player 1 controllable 12x12 sprite (bright cyan/gold when A pressed)
    const p1Color = (p1Buttons & PAD_BIT.A) !== 0 ? 0x28 : (p1Buttons & PAD_BIT.B) !== 0 ? 0x16 : 0x2c;
    this.drawSquare(this.p1X - 6, this.p1Y - 6, 12, p1Color, 0x30);

    // 4. Draw Player 2 controllable 12x12 sprite (coral/green)
    const p2Color = (p2Buttons & PAD_BIT.A) !== 0 ? 0x2a : 0x24;
    this.drawSquare(this.p2X - 6, this.p2Y - 6, 12, p2Color, 0x30);
  }

  private drawSquare(x0: number, y0: number, size: number, fillPal: number, borderPal: number): void {
    for (let dy = 0; dy < size; dy++) {
      for (let dx = 0; dx < size; dx++) {
        const isBorder = dx === 0 || dy === 0 || dx === size - 1 || dy === size - 1;
        this.setPixelPal(x0 + dx, y0 + dy, isBorder ? borderPal : fillPal);
      }
    }
  }
}
