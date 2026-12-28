// SPDX-License-Identifier: MIT
// Pure UI shell interaction policies (shortcut routing & initial floppy boot vs hot-swap reset)
// kept free of browser/Vite-only imports so Node unit tests exercise them directly.

import {
  DEFAULT_MSX_EXPANSION_AUDIO,
  MSX_MEDIA_SLOT,
  type MsxExpansionAudioConfig,
  type SystemSlug,
} from "../abi/types.js";

export const MSX_EXPANSION_AUDIO_STORAGE_KEY = "msx-expansion-audio";

/**
 * Resolves the effective MSX expansion audio configuration from persisted OPFS settings
 * and whether an OPL4 PCM wavebank is loaded.
 *
 * Defaults to `{ msxAudio: false, moonsound: false }`, automatically enabling
 * `moonsound: true` when `opl4_wavebank` firmware is loaded and no explicit user toggle
 * has been saved yet.
 */
export function resolveMsxExpansionAudioConfig(
  persisted: Partial<MsxExpansionAudioConfig> | null | undefined,
  opl4WavebankLoaded: boolean,
): MsxExpansionAudioConfig {
  if (persisted && typeof persisted === "object") {
    return {
      msxAudio: Boolean(persisted.msxAudio),
      moonsound: Boolean(persisted.moonsound),
    };
  }
  return {
    msxAudio: DEFAULT_MSX_EXPANSION_AUDIO.msxAudio,
    moonsound: opl4WavebankLoaded || DEFAULT_MSX_EXPANSION_AUDIO.moonsound,
  };
}

export type GlobalShortcutAction =
  | "toggle-pause"
  | "quick-save"
  | "quick-load"
  | "rewind"
  | "fast-forward";

/**
 * Resolves a host global emulator shortcut key (`keydown`).
 *
 * On systems with a KeyboardMatrix (e.g. MSX), `Space` is NEVER hijacked for Pause because
 * Space is the primary MSX action/start key; `KeyP` pauses/resumes instead while Keyboard
 * Capture is OFF.
 */
export function resolveGlobalShortcut(
  code: string,
  hasKeyboardMatrix: boolean,
  keyboardCaptured: boolean,
): GlobalShortcutAction | null {
  if (keyboardCaptured) return null;
  if (hasKeyboardMatrix) {
    if (code === "KeyP") return "toggle-pause";
  } else if (code === "Space") {
    return "toggle-pause";
  }
  if (code === "F5") return "quick-save";
  if (code === "F7") return "quick-load";
  if (code === "Backspace") return "rewind";
  if (code === "Tab") return "fast-forward";
  return null;
}

/**
 * Determines whether mounting media into `slotId` should automatically hard-reset the machine.
 *
 * On MSX, inserting a disk into an empty Floppy A slot with no cartridge mounted is an initial
 * floppy boot and triggers a hard reset so the `.dsk` boots immediately. Replacing an already
 * mounted floppy (`Swap`) or mounting Floppy B stays a pure hot-swap with NO reset.
 */
export function shouldHardResetOnMediaMount(
  systemSlug: SystemSlug,
  slotId: number,
  occupiedSlotsBeforeMount: ReadonlySet<number>,
): boolean {
  if (systemSlug !== "msx") return false;
  if (slotId !== MSX_MEDIA_SLOT.FLOPPY_A) return false;
  if (occupiedSlotsBeforeMount.has(MSX_MEDIA_SLOT.FLOPPY_A)) return false;
  if (
    occupiedSlotsBeforeMount.has(MSX_MEDIA_SLOT.CART_A) ||
    occupiedSlotsBeforeMount.has(MSX_MEDIA_SLOT.CART_B)
  ) {
    return false;
  }
  return true;
}
