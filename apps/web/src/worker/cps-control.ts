// SPDX-License-Identifier: MIT
// Pure Capcom CPS-1 / CPS-2 worker protocol control dispatcher, TATE 90°/270° D-pad rotation
// helper, and unencrypted multi-file ROM bundle helper shared by emulator-worker.ts, app-shell.ts,
// and Node unit tests. Strictly zero Kabuki/CPS-2 XOR keys or QSound DSP ROMs.

import { CPS_BUTTON_BITS } from "../abi/input-frame.js";
import {
  DEFAULT_CPS_RUNTIME_CONFIG,
  type CoreInstance,
  type CpsBoardProfile,
  type CpsPlayers,
  type CpsRegion,
  type CpsRotation,
  type CpsRuntimeConfig,
} from "../abi/types.js";
import { packUncompressedRomBundleZip, type RomBundleEntry } from "./neogeo-control.js";
import type { MainToWorkerMessage, WorkerToMainMessage } from "./protocol.js";

export { packUncompressedRomBundleZip, type RomBundleEntry };

export type CpsControlMessage = Extract<
  MainToWorkerMessage,
  | { type: "set-cps-config" }
  | { type: "set-cps-board" }
  | { type: "set-cps-rotation" }
  | { type: "set-cps-players" }
  | { type: "set-cps-region" }
  | { type: "set-cps-qsound-echo" }
  | { type: "set-cps-dips" }
>;

export interface CpsControlDispatchResult {
  readonly response?: WorkerToMainMessage;
  readonly clearRewind?: boolean;
  readonly recommendedRewindStride?: number;
}

/** Recommended 1-frame Dirty-Page XOR+lz4 rewind stride for Capcom CPS-1 / CPS-2. */
export const CPS_REWIND_STRIDE_DEFAULT = 1;

export function recommendedCpsRewindStride(): number {
  return CPS_REWIND_STRIDE_DEFAULT;
}

export function normalizeCpsBoard(board: unknown): CpsBoardProfile {
  return board === "cps1" || board === "cps1-qsound" || board === "cps2" ? board : "auto";
}

export function normalizeCpsRotation(rotation: unknown): CpsRotation {
  return rotation === "tate-cw" || rotation === "tate-ccw" ? rotation : "normal";
}

export function normalizeCpsPlayers(players: unknown): CpsPlayers {
  return Number(players) === 4 ? 4 : 2;
}

export function normalizeCpsRegion(region: unknown): CpsRegion {
  return region === "jp" || region === "eu" ? region : "us";
}

export function normalizeCpsDipByte(value: unknown, fallback = 0xff): number {
  const n = Number(value);
  if (!Number.isFinite(n)) return fallback & 0xff;
  return Math.max(0, Math.min(255, Math.trunc(n)));
}

export function normalizeCpsRuntimeConfig(
  config: Partial<CpsRuntimeConfig> | null | undefined,
): CpsRuntimeConfig {
  if (!config || typeof config !== "object") {
    return { ...DEFAULT_CPS_RUNTIME_CONFIG };
  }
  return {
    board: normalizeCpsBoard(config.board),
    rotation: normalizeCpsRotation(config.rotation),
    tateRotateControls:
      typeof config.tateRotateControls === "boolean"
        ? config.tateRotateControls
        : DEFAULT_CPS_RUNTIME_CONFIG.tateRotateControls,
    players: normalizeCpsPlayers(config.players),
    region: normalizeCpsRegion(config.region),
    qsoundEcho:
      typeof config.qsoundEcho === "boolean"
        ? config.qsoundEcho
        : DEFAULT_CPS_RUNTIME_CONFIG.qsoundEcho,
    dipA: normalizeCpsDipByte(config.dipA, DEFAULT_CPS_RUNTIME_CONFIG.dipA),
    dipB: normalizeCpsDipByte(config.dipB, DEFAULT_CPS_RUNTIME_CONFIG.dipB),
    dipC: normalizeCpsDipByte(config.dipC, DEFAULT_CPS_RUNTIME_CONFIG.dipC),
  };
}

/**
 * Rotates CPS D-pad bits (`0:UP, 1:DOWN, 2:LEFT, 3:RIGHT`) to match screen orientation in
 * TATE vertical mode while preserving all action/system buttons (`bits 4..13`) verbatim:
 * - `"tate-cw"` (90° CW): screen UP -> hardware LEFT, RIGHT -> UP, DOWN -> RIGHT, LEFT -> DOWN
 * - `"tate-ccw"` (270° CCW): screen UP -> hardware RIGHT, RIGHT -> DOWN, DOWN -> LEFT, LEFT -> UP
 */
export function rotateCpsDpadBits(
  buttons: number,
  rotation: CpsRotation,
  tateRotateControls: boolean,
): number {
  const raw = buttons >>> 0;
  if (!tateRotateControls || rotation === "normal") {
    return raw;
  }
  const dpadMask =
    CPS_BUTTON_BITS.UP |
    CPS_BUTTON_BITS.DOWN |
    CPS_BUTTON_BITS.LEFT |
    CPS_BUTTON_BITS.RIGHT;
  const nonDpad = raw & ~dpadMask;
  const up = (raw & CPS_BUTTON_BITS.UP) !== 0;
  const down = (raw & CPS_BUTTON_BITS.DOWN) !== 0;
  const left = (raw & CPS_BUTTON_BITS.LEFT) !== 0;
  const right = (raw & CPS_BUTTON_BITS.RIGHT) !== 0;

  let rotated = 0;
  if (rotation === "tate-cw") {
    if (up) rotated |= CPS_BUTTON_BITS.LEFT;
    if (right) rotated |= CPS_BUTTON_BITS.UP;
    if (down) rotated |= CPS_BUTTON_BITS.RIGHT;
    if (left) rotated |= CPS_BUTTON_BITS.DOWN;
  } else {
    if (up) rotated |= CPS_BUTTON_BITS.RIGHT;
    if (right) rotated |= CPS_BUTTON_BITS.DOWN;
    if (down) rotated |= CPS_BUTTON_BITS.LEFT;
    if (left) rotated |= CPS_BUTTON_BITS.UP;
  }
  return (nonDpad | rotated) >>> 0;
}

export function getCpsRuntimeConfig(core: CoreInstance): CpsRuntimeConfig | undefined {
  if (core.descriptor.slug !== "cps") {
    return undefined;
  }
  return normalizeCpsRuntimeConfig(core.getCpsConfig?.());
}

/**
 * Executes a Capcom CPS-1 / CPS-2 worker protocol control message against a live `CoreInstance`
 * (`WasmHybridCore` or `MockCore`) and returns the typed `WorkerToMainMessage` reply.
 */
export function dispatchCpsControlMessage(
  core: CoreInstance,
  msg: CpsControlMessage,
): CpsControlDispatchResult {
  switch (msg.type) {
    case "set-cps-config": {
      const prev = getCpsRuntimeConfig(core);
      const normalized = normalizeCpsRuntimeConfig(msg.config);
      if (core.setCpsConfig) {
        core.setCpsConfig(normalized);
      } else {
        core.setCpsBoard?.(normalized.board);
        core.setCpsRotation?.(normalized.rotation, normalized.tateRotateControls);
        core.setCpsPlayers?.(normalized.players);
        core.setCpsRegion?.(normalized.region);
        core.setCpsQsoundEcho?.(normalized.qsoundEcho);
        core.setCpsDips?.(normalized.dipA, normalized.dipB, normalized.dipC);
      }
      const effective = getCpsRuntimeConfig(core) ?? normalized;
      const clearRewind =
        !prev ||
        prev.board !== effective.board ||
        prev.region !== effective.region ||
        prev.players !== effective.players;
      const recommendedRewindStride = recommendedCpsRewindStride();
      return {
        clearRewind,
        recommendedRewindStride,
        response: {
          type: "cps-config-updated",
          config: effective,
          nativeFpsNum: core.descriptor.nativeFpsNum,
          nativeFpsDen: core.descriptor.nativeFpsDen,
          recommendedRewindStride,
        },
      };
    }

    case "set-cps-board": {
      const board = normalizeCpsBoard(msg.board);
      core.setCpsBoard?.(board);
      const effective = getCpsRuntimeConfig(core);
      return {
        clearRewind: true,
        response: {
          type: "cps-board-updated",
          board: effective?.board ?? board,
        },
      };
    }

    case "set-cps-rotation": {
      const rotation = normalizeCpsRotation(msg.rotation);
      const tateRotateControls =
        typeof msg.tateRotateControls === "boolean"
          ? msg.tateRotateControls
          : (getCpsRuntimeConfig(core)?.tateRotateControls ??
            DEFAULT_CPS_RUNTIME_CONFIG.tateRotateControls);
      core.setCpsRotation?.(rotation, tateRotateControls);
      const effective = getCpsRuntimeConfig(core);
      return {
        response: {
          type: "cps-rotation-updated",
          rotation: effective?.rotation ?? rotation,
          tateRotateControls: effective?.tateRotateControls ?? tateRotateControls,
        },
      };
    }

    case "set-cps-players": {
      const players = normalizeCpsPlayers(msg.players);
      core.setCpsPlayers?.(players);
      const effective = getCpsRuntimeConfig(core);
      return {
        clearRewind: true,
        response: {
          type: "cps-players-updated",
          players: effective?.players ?? players,
        },
      };
    }

    case "set-cps-region": {
      const region = normalizeCpsRegion(msg.region);
      core.setCpsRegion?.(region);
      const effective = getCpsRuntimeConfig(core);
      return {
        clearRewind: true,
        response: {
          type: "cps-region-updated",
          region: effective?.region ?? region,
        },
      };
    }

    case "set-cps-qsound-echo": {
      const enabled = Boolean(msg.enabled);
      core.setCpsQsoundEcho?.(enabled);
      const effective = getCpsRuntimeConfig(core);
      return {
        response: {
          type: "cps-qsound-echo-updated",
          enabled: effective?.qsoundEcho ?? enabled,
        },
      };
    }

    case "set-cps-dips": {
      const dipA = normalizeCpsDipByte(msg.dipA, DEFAULT_CPS_RUNTIME_CONFIG.dipA);
      const dipB = normalizeCpsDipByte(msg.dipB, DEFAULT_CPS_RUNTIME_CONFIG.dipB);
      const dipC = normalizeCpsDipByte(msg.dipC, DEFAULT_CPS_RUNTIME_CONFIG.dipC);
      core.setCpsDips?.(dipA, dipB, dipC);
      const effective = getCpsRuntimeConfig(core);
      return {
        response: {
          type: "cps-dips-updated",
          dipA: effective?.dipA ?? dipA,
          dipB: effective?.dipB ?? dipB,
          dipC: effective?.dipC ?? dipC,
        },
      };
    }
  }
}
