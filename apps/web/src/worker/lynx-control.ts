// SPDX-License-Identifier: MIT
// Pure Atari Lynx worker protocol control dispatcher, dynamic Left-90° / Right-90° TATE
// D-Pad remapping helper (`rotateLynxInputBits` — used ONLY inside MockCore so sys-lynx owns
// real rotation with zero double-rotation), TATE hotkey cycle helper, and LocalServer
// camelCase payload builder.

import { LYNX_BUTTON_BITS } from "../abi/input-frame.js";
import {
  DEFAULT_LYNX_RUNTIME_CONFIG,
  LYNX_MEDIA_SLOT,
  type CoreInstance,
  type LynxBiosMode,
  type LynxEffectiveOrientation,
  type LynxModel,
  type LynxOrientation,
  type LynxRuntimeConfig,
  type RewindStats,
} from "../abi/types.js";
import type { MainToWorkerMessage, WorkerToMainMessage } from "./protocol.js";

export type LynxControlMessage = Extract<
  MainToWorkerMessage,
  | { type: "set-lynx-config" }
  | { type: "set-lynx-model" }
  | { type: "set-lynx-orientation" }
  | { type: "set-lynx-video-options" }
  | { type: "set-lynx-bios-mode" }
>;

export interface LynxControlDispatchResult {
  readonly response?: WorkerToMainMessage;
  readonly clearRewind?: boolean;
  readonly recommendedRewindStride?: number;
}

/** Atari Lynx uses 1-frame stride Dirty-Page XOR+lz4 Rewind (< 0.10 ms/frame over 64 KiB RAM). */
export const LYNX_REWIND_STRIDE_DEFAULT = 1;

export function recommendedLynxRewindStride(): number {
  return LYNX_REWIND_STRIDE_DEFAULT;
}

export function normalizeLynxModel(model: unknown): LynxModel {
  return model === "lynx1" ? "lynx1" : "lynx2";
}

export function normalizeLynxOrientation(orientation: unknown): LynxOrientation {
  return orientation === "normal" || orientation === "left-90" || orientation === "right-90"
    ? orientation
    : "auto";
}

export function normalizeLynxBiosMode(mode: unknown): LynxBiosMode {
  return mode === "hle" || mode === "bios" ? mode : "auto";
}

export function normalizeLynxRuntimeConfig(
  config: Partial<LynxRuntimeConfig> | null | undefined,
): LynxRuntimeConfig {
  if (!config || typeof config !== "object") {
    return { ...DEFAULT_LYNX_RUNTIME_CONFIG };
  }
  return {
    model: normalizeLynxModel(config.model),
    orientation: normalizeLynxOrientation(config.orientation),
    autoRotateControls:
      typeof config.autoRotateControls === "boolean"
        ? config.autoRotateControls
        : DEFAULT_LYNX_RUNTIME_CONFIG.autoRotateControls,
    lcdColorCorrection:
      typeof config.lcdColorCorrection === "boolean"
        ? config.lcdColorCorrection
        : DEFAULT_LYNX_RUNTIME_CONFIG.lcdColorCorrection,
    lcdGrid:
      typeof config.lcdGrid === "boolean"
        ? config.lcdGrid
        : DEFAULT_LYNX_RUNTIME_CONFIG.lcdGrid,
    biosMode: normalizeLynxBiosMode(config.biosMode),
  };
}

/**
 * Resolves the active Atari Lynx screen orientation (`normal` / `left-90` / `right-90`)
 * from user preference and optional `.lnx` header byte 58 (`0=normal, 1=left-90, 2=right-90`).
 */
export function resolveLynxEffectiveOrientation(
  orientation: LynxOrientation,
  cartHeaderOrientation: LynxEffectiveOrientation = "normal",
): LynxEffectiveOrientation {
  if (orientation === "normal" || orientation === "left-90" || orientation === "right-90") {
    return orientation;
  }
  return cartHeaderOrientation;
}

/**
 * Cycles Atari Lynx TATE orientation cleanly for the `Alt+R` instant TATE rotation hotkey:
 * `normal -> left-90 -> right-90 -> normal`.
 */
export function cycleLynxOrientation(
  current: LynxOrientation,
  cartHeaderOrientation: LynxEffectiveOrientation = "normal",
): LynxEffectiveOrientation {
  const effective = resolveLynxEffectiveOrientation(current, cartHeaderOrientation);
  if (effective === "normal") return "left-90";
  if (effective === "left-90") return "right-90";
  return "normal";
}

/**
 * Dynamic TATE Left-90° / Right-90° D-Pad input rotation helper for Atari Lynx.
 *
 * IMPORTANT: Used ONLY inside `MockCore("lynx")` — NEVER applied before sending `InputFrame` to
 * `WasmulatorLynx` or `LocalServerCore`, so `sys-lynx` owns the real hardware rotation with zero
 * double-rotation.
 *
 * Exact contract matching `sys-lynx`:
 * - `left-90` (90° CCW): `UP -> RIGHT`, `DOWN -> LEFT`, `LEFT -> UP`, `RIGHT -> DOWN`
 * - `right-90` (90° CW): `UP -> LEFT`, `DOWN -> RIGHT`, `LEFT -> DOWN`, `RIGHT -> UP`
 * - Preserves `A(4)`, `B(5)`, `OPT1(6)`, `OPT2(7)`, `PAUSE(8)` and higher bits verbatim.
 */
export function rotateLynxInputBits(
  buttons: number,
  effectiveOrientation: LynxEffectiveOrientation,
  autoRotateControls: boolean,
): number {
  const raw = buttons >>> 0;
  if (!autoRotateControls || effectiveOrientation === "normal") {
    return raw;
  }
  const dpadMask =
    LYNX_BUTTON_BITS.UP |
    LYNX_BUTTON_BITS.DOWN |
    LYNX_BUTTON_BITS.LEFT |
    LYNX_BUTTON_BITS.RIGHT;
  const preserved = raw & ~dpadMask;
  let rotated = 0;

  if (effectiveOrientation === "left-90") {
    if ((raw & LYNX_BUTTON_BITS.UP) !== 0) rotated |= LYNX_BUTTON_BITS.RIGHT;
    if ((raw & LYNX_BUTTON_BITS.DOWN) !== 0) rotated |= LYNX_BUTTON_BITS.LEFT;
    if ((raw & LYNX_BUTTON_BITS.LEFT) !== 0) rotated |= LYNX_BUTTON_BITS.UP;
    if ((raw & LYNX_BUTTON_BITS.RIGHT) !== 0) rotated |= LYNX_BUTTON_BITS.DOWN;
  } else {
    if ((raw & LYNX_BUTTON_BITS.UP) !== 0) rotated |= LYNX_BUTTON_BITS.LEFT;
    if ((raw & LYNX_BUTTON_BITS.DOWN) !== 0) rotated |= LYNX_BUTTON_BITS.RIGHT;
    if ((raw & LYNX_BUTTON_BITS.LEFT) !== 0) rotated |= LYNX_BUTTON_BITS.DOWN;
    if ((raw & LYNX_BUTTON_BITS.RIGHT) !== 0) rotated |= LYNX_BUTTON_BITS.UP;
  }

  return (preserved | rotated) >>> 0;
}

export interface LynxServerConfigPatch {
  lynxModel?: LynxModel;
  lynxOrientation?: LynxOrientation;
  lynxAutoRotateControls?: boolean;
  lynxLcdColorCorrection?: boolean;
  lynxLcdGrid?: boolean;
  lynxBiosMode?: LynxBiosMode;
}

/**
 * Builds the locked camelCase Local Native Server `set_config` JSON payload for Atari Lynx:
 * `{ lynxModel, lynxOrientation, lynxAutoRotateControls, lynxLcdColorCorrection, lynxLcdGrid, lynxBiosMode }`.
 */
export function buildLynxServerConfigPayload(
  config: LynxRuntimeConfig,
): LynxServerConfigPatch & Record<string, unknown> {
  const norm = normalizeLynxRuntimeConfig(config);
  return {
    lynxModel: norm.model,
    lynxOrientation: norm.orientation,
    lynxAutoRotateControls: norm.autoRotateControls,
    lynxLcdColorCorrection: norm.lcdColorCorrection,
    lynxLcdGrid: norm.lcdGrid,
    lynxBiosMode: norm.biosMode,
  };
}

export function getLynxRuntimeConfig(core: CoreInstance): LynxRuntimeConfig | undefined {
  if (core.descriptor.slug !== "lynx") {
    return undefined;
  }
  return normalizeLynxRuntimeConfig(core.getLynxConfig?.());
}

/** Parses a canonical effective orientation token (`"normal" | "left-90" | "right-90"`). */
export function parseLynxEffectiveOrientationValue(
  value: unknown,
): LynxEffectiveOrientation | null {
  if (typeof value !== "string") return null;
  const norm = value.trim().toLowerCase();
  if (norm === "normal" || norm === "left-90" || norm === "right-90") {
    return norm;
  }
  return null;
}

/**
 * Extracts `effective_orientation` (Rust `video_options_json`) or `effectiveOrientation`
 * (camelCase JSON) from an arbitrary options/response object, returning `null` if absent.
 */
export function parseLynxEffectiveOrientationFromObject(
  obj: unknown,
): LynxEffectiveOrientation | null {
  if (!obj || typeof obj !== "object") return null;
  const rec = obj as Record<string, unknown>;
  return (
    parseLynxEffectiveOrientationValue(rec.effective_orientation) ??
    parseLynxEffectiveOrientationValue(rec.effectiveOrientation)
  );
}

/**
 * Parses `"effective_orientation"` / `"effectiveOrientation"` from `WasmulatorLynx.video_options_json()`,
 * falling back cleanly to `null` when absent or malformed.
 */
export function parseLynxEffectiveOrientationFromVideoOptionsJson(
  jsonText: string | null | undefined,
): LynxEffectiveOrientation | null {
  if (typeof jsonText !== "string" || jsonText.trim().length === 0) {
    return null;
  }
  try {
    return parseLynxEffectiveOrientationFromObject(JSON.parse(jsonText));
  } catch {
    return null;
  }
}

export function getLynxEffectiveOrientation(core: CoreInstance): LynxEffectiveOrientation {
  const reported = core.getLynxEffectiveOrientation?.();
  if (reported === "normal" || reported === "left-90" || reported === "right-90") {
    return reported;
  }
  const cfg = getLynxRuntimeConfig(core);
  if (cfg && cfg.orientation !== "auto") {
    return cfg.orientation;
  }
  return "normal";
}

/**
 * Resolves the UI's active Lynx orientation across frame-dimension telemetry while preserving
 * `"right-90"` vs `"left-90"` in `"auto"` mode (never clobbering a Right-90 cart back to
 * `"left-90"` just because `height > width`).
 */
export function resolveLynxOrientationFromFrameDimensions(
  width: number,
  height: number,
  configuredOrientation: LynxOrientation,
  currentEffectiveOrientation: LynxEffectiveOrientation,
  reportedEffectiveOrientation?: LynxEffectiveOrientation | null,
): LynxEffectiveOrientation {
  if (reportedEffectiveOrientation) {
    return reportedEffectiveOrientation;
  }
  if (configuredOrientation !== "auto") {
    return configuredOrientation;
  }
  if (height > width) {
    return currentEffectiveOrientation === "right-90" ? "right-90" : "left-90";
  }
  return "normal";
}

/**
 * Builds a `"lynx-orientation-updated"` worker message after mounting or ejecting
 * `LYNX_MEDIA_SLOT.CART`, propagating the core's resolved `effectiveOrientation`
 * (`"normal" | "left-90" | "right-90"`) to `app-shell.ts` in `"auto"` mode.
 */
export function buildLynxOrientationUpdateMessageAfterMediaChange(
  core: CoreInstance,
  slotId: number,
  rewindStats?: RewindStats,
): WorkerToMainMessage | null {
  if (core.descriptor.slug !== "lynx" || slotId !== LYNX_MEDIA_SLOT.CART) {
    return null;
  }
  const cfg = getLynxRuntimeConfig(core) ?? DEFAULT_LYNX_RUNTIME_CONFIG;
  return {
    type: "lynx-orientation-updated",
    orientation: cfg.orientation,
    autoRotateControls: cfg.autoRotateControls,
    effectiveOrientation: getLynxEffectiveOrientation(core),
    ...(rewindStats ? { rewindStats } : {}),
  };
}

/**
 * Executes an Atari Lynx worker protocol control message against a live `CoreInstance`
 * (`WasmHybridCore` or `MockCore`) and returns the typed `WorkerToMainMessage` reply.
 * Live orientation & video toggles preserve rewind history (no reset / no rewind clear).
 */
export function dispatchLynxControlMessage(
  core: CoreInstance,
  msg: LynxControlMessage,
): LynxControlDispatchResult {
  const stride = recommendedLynxRewindStride();
  switch (msg.type) {
    case "set-lynx-config": {
      const prev = getLynxRuntimeConfig(core);
      const normalized = normalizeLynxRuntimeConfig(msg.config);
      if (core.setLynxConfig) {
        core.setLynxConfig(normalized);
      } else {
        core.setLynxModel?.(normalized.model);
        core.setLynxOrientation?.(normalized.orientation, normalized.autoRotateControls);
        core.setLynxVideoOptions?.(normalized.lcdColorCorrection, normalized.lcdGrid);
        core.setLynxBiosMode?.(normalized.biosMode);
      }
      const effective = getLynxRuntimeConfig(core) ?? normalized;
      const clearRewind =
        !prev || prev.model !== effective.model || prev.biosMode !== effective.biosMode;
      return {
        clearRewind,
        recommendedRewindStride: stride,
        response: {
          type: "lynx-config-updated",
          config: effective,
          effectiveOrientation: getLynxEffectiveOrientation(core),
          displayName: core.descriptor.displayName,
          nativeFpsNum: core.descriptor.nativeFpsNum,
          nativeFpsDen: core.descriptor.nativeFpsDen,
          recommendedRewindStride: stride,
        },
      };
    }

    case "set-lynx-model": {
      const model = normalizeLynxModel(msg.model);
      core.setLynxModel?.(model);
      const effective = getLynxRuntimeConfig(core)?.model ?? model;
      return {
        clearRewind: true,
        recommendedRewindStride: stride,
        response: {
          type: "lynx-model-updated",
          model: effective,
          displayName: core.descriptor.displayName,
        },
      };
    }

    case "set-lynx-orientation": {
      const orientation = normalizeLynxOrientation(msg.orientation);
      const autoRotateControls =
        typeof msg.autoRotateControls === "boolean"
          ? msg.autoRotateControls
          : (getLynxRuntimeConfig(core)?.autoRotateControls ??
            DEFAULT_LYNX_RUNTIME_CONFIG.autoRotateControls);
      core.setLynxOrientation?.(orientation, autoRotateControls);
      const effective = getLynxRuntimeConfig(core);
      return {
        response: {
          type: "lynx-orientation-updated",
          orientation: effective?.orientation ?? orientation,
          autoRotateControls: effective?.autoRotateControls ?? autoRotateControls,
          effectiveOrientation: getLynxEffectiveOrientation(core),
        },
      };
    }

    case "set-lynx-video-options": {
      const lcdColorCorrection = Boolean(msg.lcdColorCorrection);
      const lcdGrid = Boolean(msg.lcdGrid);
      core.setLynxVideoOptions?.(lcdColorCorrection, lcdGrid);
      const effective = getLynxRuntimeConfig(core);
      return {
        response: {
          type: "lynx-video-options-updated",
          lcdColorCorrection: effective?.lcdColorCorrection ?? lcdColorCorrection,
          lcdGrid: effective?.lcdGrid ?? lcdGrid,
        },
      };
    }

    case "set-lynx-bios-mode": {
      const biosMode = normalizeLynxBiosMode(msg.biosMode);
      core.setLynxBiosMode?.(biosMode);
      const effective = getLynxRuntimeConfig(core)?.biosMode ?? biosMode;
      return {
        clearRewind: true,
        recommendedRewindStride: stride,
        response: {
          type: "lynx-bios-mode-updated",
          biosMode: effective,
        },
      };
    }
  }
}
