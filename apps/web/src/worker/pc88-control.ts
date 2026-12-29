// SPDX-License-Identifier: MIT
// Pure NEC PC-8801 worker protocol control dispatcher & rewind-step presentation helper
// shared by emulator-worker.ts and Node unit tests.

import type { RewindBuffer } from "../abi/rewind-and-containers.js";
import {
  DEFAULT_PC88_RUNTIME_CONFIG,
  PC88_MEDIA_SLOT,
  type CoreInstance,
  type Pc88BootMode,
  type Pc88DiskSlotInfo,
  type Pc88MachineProfile,
  type Pc88RuntimeConfig,
  type VideoSurfaceView,
} from "../abi/types.js";
import type { MainToWorkerMessage, WorkerToMainMessage } from "./protocol.js";

export type Pc88ControlMessage = Extract<
  MainToWorkerMessage,
  { type: "set-pc88-profile" } | { type: "pc88-select-disk" }
>;

export interface Pc88ControlDispatchResult {
  readonly response?: WorkerToMainMessage;
  readonly clearRewind?: boolean;
}

export interface RewindStepResult {
  readonly ok: boolean;
  readonly landedFrame: number;
  readonly surface?: VideoSurfaceView;
  readonly error?: string;
}

export function normalizePc88RuntimeConfig(
  config: Partial<Pc88RuntimeConfig> | null | undefined,
): Pc88RuntimeConfig {
  if (!config || typeof config !== "object") {
    return { ...DEFAULT_PC88_RUNTIME_CONFIG };
  }
  const profile: Pc88MachineProfile = config.profile === "ma" ? "ma" : "mk2sr";
  const mode: Pc88BootMode =
    config.mode === "v1h" || config.mode === "v1s" || config.mode === "n"
      ? config.mode
      : "v2";
  const scanlines200 =
    typeof config.scanlines200 === "boolean"
      ? config.scanlines200
      : DEFAULT_PC88_RUNTIME_CONFIG.scanlines200;
  return { profile, mode, scanlines200 };
}

export function getPc88RuntimeConfig(core: CoreInstance): Pc88RuntimeConfig | undefined {
  if (core.descriptor.slug !== "pc88") {
    return undefined;
  }
  return normalizePc88RuntimeConfig(core.getPc88Config?.());
}

/**
 * Queries multi-disk `.d88` archive status for PC-8801 Floppy Drive 1 (`0`) or Drive 2 (`1`).
 */
export function queryPc88DiskInfo(core: CoreInstance, slotId: number): Pc88DiskSlotInfo | null {
  if (core.descriptor.slug !== "pc88") {
    return null;
  }
  if (slotId !== PC88_MEDIA_SLOT.DRIVE_1 && slotId !== PC88_MEDIA_SLOT.DRIVE_2) {
    return null;
  }
  return core.getPc88DiskInfo?.(slotId) ?? null;
}

/**
 * Executes a PC-8801 worker control message (`set-pc88-profile` or `pc88-select-disk`) against
 * a live `CoreInstance` (`WasmHybridCore` or `MockCore`) and returns the typed reply.
 */
export function dispatchPc88ControlMessage(
  core: CoreInstance,
  msg: Pc88ControlMessage,
): Pc88ControlDispatchResult {
  if (msg.type === "pc88-select-disk") {
    const info =
      core.selectPc88Disk?.(msg.slotId, msg.diskIndex) ?? queryPc88DiskInfo(core, msg.slotId);
    return {
      clearRewind: false,
      ...(info ? { response: { type: "pc88-disk-info", info } } : {}),
    };
  }

  const prev = normalizePc88RuntimeConfig(core.getPc88Config?.());
  const next = normalizePc88RuntimeConfig({
    profile: msg.profile,
    mode: msg.mode,
    scanlines200: msg.scanlines200,
  });

  core.setPc88Profile?.(next.profile, next.mode, next.scanlines200);
  const updated = normalizePc88RuntimeConfig(core.getPc88Config?.() ?? next);
  const hardwareChanged = prev.profile !== updated.profile || prev.mode !== updated.mode;

  return {
    clearRewind: hardwareChanged,
    response: {
      type: "pc88-profile-updated",
      profile: updated.profile,
      mode: updated.mode,
      scanlines200: updated.scanlines200,
      displayName: core.descriptor.displayName,
      nativeFpsNum: core.descriptor.nativeFpsNum,
      nativeFpsDen: core.descriptor.nativeFpsDen,
    },
  };
}

/**
 * Executes one worker rewind step against either a native-rewind WASM core or a host
 * `RewindBuffer`-backed core and immediately captures the refreshed primary video surface
 * so holding Rewind always pushes fresh frames to the main thread instead of freezing.
 */
export function executeCoreRewindStep(
  core: CoreInstance,
  rewindBuffer: RewindBuffer,
  steps: number,
): RewindStepResult {
  let landedFrame = 0;
  if (core.handlesNativeRewind && core.rewindFrames) {
    try {
      const landed = core.rewindFrames(steps);
      if (landed === null) {
        return { ok: false, landedFrame: 0 };
      }
      landedFrame = landed;
    } catch (err) {
      return {
        ok: false,
        landedFrame: 0,
        error: err instanceof Error ? err.message : String(err),
      };
    }
  } else {
    const restored = rewindBuffer.pop(steps);
    if (!restored) {
      return { ok: false, landedFrame: 0 };
    }
    try {
      core.loadState(restored);
    } catch (err) {
      return {
        ok: false,
        landedFrame: 0,
        error: err instanceof Error ? err.message : String(err),
      };
    }
  }

  return {
    ok: true,
    landedFrame,
    surface: core.getVideoSurface(0),
  };
}
