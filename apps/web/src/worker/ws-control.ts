// SPDX-License-Identifier: MIT
// Pure Bandai WonderSwan / Color worker protocol control dispatcher, dynamic TATE 90° CCW
// dual-D-pad rotation helper (`rotateWsInputBits` — used ONLY inside MockCore so sys-ws owns
// real rotation with zero double-rotation), and LocalServer camelCase payload builder.

import { WS_BUTTON_BITS } from "../abi/input-frame.js";
import {
  DEFAULT_WS_RUNTIME_CONFIG,
  type CoreInstance,
  type WsModel,
  type WsMonoPalette,
  type WsOrientation,
  type WsRuntimeConfig,
} from "../abi/types.js";
import type { MainToWorkerMessage, WorkerToMainMessage } from "./protocol.js";

export type WsControlMessage = Extract<
  MainToWorkerMessage,
  | { type: "set-ws-config" }
  | { type: "set-ws-model" }
  | { type: "set-ws-orientation" }
  | { type: "set-ws-video-options" }
  | { type: "set-ws-mono-palette" }
>;

export interface WsControlDispatchResult {
  readonly response?: WorkerToMainMessage;
  readonly clearRewind?: boolean;
  readonly recommendedRewindStride?: number;
}

/** Recommended 1-frame Dirty-Page XOR+lz4 rewind stride for Bandai WonderSwan / Color. */
export const WS_REWIND_STRIDE_DEFAULT = 1;

export function recommendedWsRewindStride(): number {
  return WS_REWIND_STRIDE_DEFAULT;
}

export function normalizeWsModel(model: unknown): WsModel {
  return model === "mono" || model === "color" || model === "swancrystal" ? model : "auto";
}

export function normalizeWsOrientation(orientation: unknown): WsOrientation {
  return orientation === "horizontal" || orientation === "vertical" ? orientation : "auto";
}

export function normalizeWsMonoPalette(palette: unknown): WsMonoPalette {
  return palette === "grayscale" || palette === "amber" ? palette : "classic";
}

export function normalizeWsRuntimeConfig(
  config: Partial<WsRuntimeConfig> | null | undefined,
): WsRuntimeConfig {
  if (!config || typeof config !== "object") {
    return { ...DEFAULT_WS_RUNTIME_CONFIG };
  }
  return {
    model: normalizeWsModel(config.model),
    orientation: normalizeWsOrientation(config.orientation),
    autoRotateControls:
      typeof config.autoRotateControls === "boolean"
        ? config.autoRotateControls
        : DEFAULT_WS_RUNTIME_CONFIG.autoRotateControls,
    lcdColorCorrection:
      typeof config.lcdColorCorrection === "boolean"
        ? config.lcdColorCorrection
        : DEFAULT_WS_RUNTIME_CONFIG.lcdColorCorrection,
    lcdPersistence:
      typeof config.lcdPersistence === "boolean"
        ? config.lcdPersistence
        : DEFAULT_WS_RUNTIME_CONFIG.lcdPersistence,
    monoPalette: normalizeWsMonoPalette(config.monoPalette),
  };
}

/**
 * Resolves whether WonderSwan is effectively in Vertical TATE (`144×224`) orientation from the
 * user's orientation preference and optional cartridge footer vertical flag.
 */
export function resolveWsEffectiveVertical(
  orientation: WsOrientation,
  cartHeaderVertical = false,
): boolean {
  if (orientation === "vertical") return true;
  if (orientation === "horizontal") return false;
  return Boolean(cartHeaderVertical);
}

/**
 * Dynamic TATE 90° CCW dual-D-pad input rotation helper for Bandai WonderSwan / Color.
 *
 * IMPORTANT: Used ONLY inside `MockCore("ws")` — NEVER applied before sending `InputFrame` to
 * `WasmulatorWs` or `LocalServerCore`, so `sys-ws` owns the real hardware rotation with zero
 * double-rotation.
 *
 * When `effectiveVertical && autoRotateControls`:
 * - `X1(Up) -> Y4`, `X2(Right) -> Y1`, `X3(Down) -> Y2`, `X4(Left) -> Y3`
 * - `Y1 -> X4`, `Y2 -> X1`, `Y3 -> X2`, `Y4 -> X3`
 * - Preserves `A(8)`, `B(9)`, `START(10)` and any higher bits verbatim.
 */
export function rotateWsInputBits(
  buttons: number,
  effectiveVertical: boolean,
  autoRotateControls: boolean,
): number {
  const raw = buttons >>> 0;
  if (!effectiveVertical || !autoRotateControls) {
    return raw;
  }
  const dpadMask =
    WS_BUTTON_BITS.X1 |
    WS_BUTTON_BITS.X2 |
    WS_BUTTON_BITS.X3 |
    WS_BUTTON_BITS.X4 |
    WS_BUTTON_BITS.Y1 |
    WS_BUTTON_BITS.Y2 |
    WS_BUTTON_BITS.Y3 |
    WS_BUTTON_BITS.Y4;
  const preserved = raw & ~dpadMask;
  let rotated = 0;

  if ((raw & WS_BUTTON_BITS.X1) !== 0) rotated |= WS_BUTTON_BITS.Y4;
  if ((raw & WS_BUTTON_BITS.X2) !== 0) rotated |= WS_BUTTON_BITS.Y1;
  if ((raw & WS_BUTTON_BITS.X3) !== 0) rotated |= WS_BUTTON_BITS.Y2;
  if ((raw & WS_BUTTON_BITS.X4) !== 0) rotated |= WS_BUTTON_BITS.Y3;
  if ((raw & WS_BUTTON_BITS.Y1) !== 0) rotated |= WS_BUTTON_BITS.X4;
  if ((raw & WS_BUTTON_BITS.Y2) !== 0) rotated |= WS_BUTTON_BITS.X1;
  if ((raw & WS_BUTTON_BITS.Y3) !== 0) rotated |= WS_BUTTON_BITS.X2;
  if ((raw & WS_BUTTON_BITS.Y4) !== 0) rotated |= WS_BUTTON_BITS.X3;

  return (preserved | rotated) >>> 0;
}

export interface WsServerConfigPatch {
  wsModel?: WsModel;
  wsOrientation?: WsOrientation;
  wsAutoRotateControls?: boolean;
  wsLcdColorCorrection?: boolean;
  wsLcdPersistence?: boolean;
  wsMonoPalette?: WsMonoPalette;
}

/**
 * Builds the locked camelCase Local Native Server `set_config` JSON payload for WonderSwan / Color.
 */
export function buildWsServerConfigPayload(
  config: WsRuntimeConfig,
): WsServerConfigPatch & Record<string, unknown> {
  const norm = normalizeWsRuntimeConfig(config);
  return {
    wsModel: norm.model,
    wsOrientation: norm.orientation,
    wsAutoRotateControls: norm.autoRotateControls,
    wsLcdColorCorrection: norm.lcdColorCorrection,
    wsLcdPersistence: norm.lcdPersistence,
    wsMonoPalette: norm.monoPalette,
  };
}

export function getWsRuntimeConfig(core: CoreInstance): WsRuntimeConfig | undefined {
  if (core.descriptor.slug !== "ws") {
    return undefined;
  }
  return normalizeWsRuntimeConfig(core.getWsConfig?.());
}

/**
 * Executes a WonderSwan / Color worker protocol control message against a live `CoreInstance`
 * (`WasmHybridCore` or `MockCore`) and returns the typed `WorkerToMainMessage` reply.
 */
export function dispatchWsControlMessage(
  core: CoreInstance,
  msg: WsControlMessage,
): WsControlDispatchResult {
  switch (msg.type) {
    case "set-ws-config": {
      const prev = getWsRuntimeConfig(core);
      const normalized = normalizeWsRuntimeConfig(msg.config);
      if (core.setWsConfig) {
        core.setWsConfig(normalized);
      } else {
        core.setWsModel?.(normalized.model);
        core.setWsOrientation?.(normalized.orientation, normalized.autoRotateControls);
        core.setWsVideoOptions?.(normalized.lcdColorCorrection, normalized.lcdPersistence);
        core.setWsMonoPalette?.(normalized.monoPalette);
      }
      const effective = getWsRuntimeConfig(core) ?? normalized;
      const clearRewind = !prev || prev.model !== effective.model;
      const recommendedRewindStride = recommendedWsRewindStride();
      return {
        clearRewind,
        recommendedRewindStride,
        response: {
          type: "ws-config-updated",
          config: effective,
          nativeFpsNum: core.descriptor.nativeFpsNum,
          nativeFpsDen: core.descriptor.nativeFpsDen,
          recommendedRewindStride,
        },
      };
    }

    case "set-ws-model": {
      const model = normalizeWsModel(msg.model);
      core.setWsModel?.(model);
      const effective = getWsRuntimeConfig(core);
      return {
        clearRewind: true,
        response: {
          type: "ws-model-updated",
          model: effective?.model ?? model,
        },
      };
    }

    case "set-ws-orientation": {
      const orientation = normalizeWsOrientation(msg.orientation);
      const autoRotateControls =
        typeof msg.autoRotateControls === "boolean"
          ? msg.autoRotateControls
          : (getWsRuntimeConfig(core)?.autoRotateControls ??
            DEFAULT_WS_RUNTIME_CONFIG.autoRotateControls);
      core.setWsOrientation?.(orientation, autoRotateControls);
      const effective = getWsRuntimeConfig(core);
      return {
        response: {
          type: "ws-orientation-updated",
          orientation: effective?.orientation ?? orientation,
          autoRotateControls: effective?.autoRotateControls ?? autoRotateControls,
        },
      };
    }

    case "set-ws-video-options": {
      const lcdColorCorrection = Boolean(msg.lcdColorCorrection);
      const lcdPersistence = Boolean(msg.lcdPersistence);
      core.setWsVideoOptions?.(lcdColorCorrection, lcdPersistence);
      const effective = getWsRuntimeConfig(core);
      return {
        response: {
          type: "ws-video-options-updated",
          lcdColorCorrection: effective?.lcdColorCorrection ?? lcdColorCorrection,
          lcdPersistence: effective?.lcdPersistence ?? lcdPersistence,
        },
      };
    }

    case "set-ws-mono-palette": {
      const monoPalette = normalizeWsMonoPalette(msg.monoPalette);
      core.setWsMonoPalette?.(monoPalette);
      const effective = getWsRuntimeConfig(core);
      return {
        response: {
          type: "ws-mono-palette-updated",
          monoPalette: effective?.monoPalette ?? monoPalette,
        },
      };
    }
  }
}
