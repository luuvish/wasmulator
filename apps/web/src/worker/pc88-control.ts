// SPDX-License-Identifier: MIT
// Pure NEC PC-8801 worker protocol control dispatcher shared by emulator-worker.ts and Node unit tests.

import {
  DEFAULT_PC88_RUNTIME_CONFIG,
  type CoreInstance,
  type Pc88BootMode,
  type Pc88MachineProfile,
  type Pc88RuntimeConfig,
} from "../abi/types.js";
import type { MainToWorkerMessage, WorkerToMainMessage } from "./protocol.js";

export type Pc88ControlMessage = Extract<
  MainToWorkerMessage,
  { type: "set-pc88-profile" }
>;

export interface Pc88ControlDispatchResult {
  readonly response?: WorkerToMainMessage;
  readonly clearRewind?: boolean;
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
 * Executes a PC-8801 worker control message (`set-pc88-profile`) against a live `CoreInstance`
 * (`WasmHybridCore` or `MockCore`) and returns the typed `WorkerToMainMessage` reply.
 */
export function dispatchPc88ControlMessage(
  core: CoreInstance,
  msg: Pc88ControlMessage,
): Pc88ControlDispatchResult {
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
