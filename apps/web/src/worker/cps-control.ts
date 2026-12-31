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
import {
  buildUncompressedRomBundleZipParts,
  compareNaturalRomNames,
  computeBlobCrc32Streaming,
  createStreamingRomBundleZipFile,
  packUncompressedRomBundleZip,
  sortRomFilesNatural,
  type RomBundleEntry,
  type StreamableRomFileLike,
  type StreamingRomBundleZipParts,
} from "./neogeo-control.js";
import type { MainToWorkerMessage, WorkerToMainMessage } from "./protocol.js";

export {
  buildUncompressedRomBundleZipParts,
  compareNaturalRomNames,
  computeBlobCrc32Streaming,
  createStreamingRomBundleZipFile,
  packUncompressedRomBundleZip,
  sortRomFilesNatural,
  type RomBundleEntry,
  type StreamableRomFileLike,
  type StreamingRomBundleZipParts,
};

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

export type CpsRomPartKind = "p" | "g" | "z" | "o" | "q" | "other";

export interface CpsBundleClassification<T extends { readonly name: string }> {
  readonly pFiles: T[];
  readonly gFiles: T[];
  readonly zFiles: T[];
  readonly oFiles: T[];
  readonly qFiles: T[];
  readonly otherFiles: T[];
  readonly hasCpsSpecificTag: boolean;
  readonly looksLikeCpsBundle: boolean;
}

const CPS_EXCLUDED_CONTAINER_OR_SAVE_RE =
  /\.(?:cps|cps1|cps2|neo|zip|mem|mcr|nv|nvram|eep|sav|srm|key|xor|enc)$/i;

function hasCpsPartTag(lowerBase: string, letter: string): boolean {
  const extRe = new RegExp(`\\.(?:${letter}\\d+|${letter}rom\\d*)$`, "i");
  if (extRe.test(lowerBase)) return true;
  const stemTagRe = new RegExp(`(?:^|[-_.])${letter}\\d+(?:[-_.]|\\.(?:bin|rom)$)`, "i");
  if (stemTagRe.test(lowerBase)) return true;
  const stemWordRe = new RegExp(`^${letter}rom\\d*(?:\\.(?:bin|rom))?$`, "i");
  return stemWordRe.test(lowerBase);
}

/**
 * Returns `true` when `filename` carries an unambiguous CPS-specific part tag (`g`/`z`/`o`/`q`),
 * CPS/ccps keyword (`gfx`, `tile`, `chr`, `z80`, `audiocpu`, `soundcpu`, `oki`, `adpcm`,
 * `qsound`, `qsnd`, `ccps`), or MAME CPS-2 bank suffix (`*.11m`..`*.20m`) that distinguishes
 * CPS bundles from Neo Geo `p`/`c`/`s`/`m`/`v` sets during cross-system drops.
 */
export function hasCpsSpecificPartTag(filename: string): boolean {
  const base = filename.trim().split(/[/\\]/).pop()?.toLowerCase() ?? "";
  if (!base || CPS_EXCLUDED_CONTAINER_OR_SAVE_RE.test(base)) return false;
  if (
    hasCpsPartTag(base, "g") ||
    hasCpsPartTag(base, "z") ||
    hasCpsPartTag(base, "o") ||
    hasCpsPartTag(base, "q")
  ) {
    return true;
  }
  if (
    base.includes("gfx") ||
    base.includes("tile") ||
    base.includes("chr") ||
    base.includes("z80") ||
    base.includes("audiocpu") ||
    base.includes("soundcpu") ||
    base.includes("oki") ||
    base.includes("adpcm") ||
    base.includes("qsound") ||
    base.includes("qsnd") ||
    base.includes("ccps")
  ) {
    return true;
  }
  // MAME CPS-2 QSound sample (`*.11m`..`*.12m`) & GFX (`*.13m`..`*.20m`) suffixes
  if (/\.(?:1[1-9]|20)m$/i.test(base)) {
    return true;
  }
  return false;
}

/**
 * Classifies a filename inside a dropped unencrypted Capcom CPS-1 / CPS-1.5 / CPS-2 ROM set
 * recognizing `P`/`G`/`Z`/`O`/`Q` parts, shared `C`/`M`/`V` aliases, and MAME/`ccps` conventions.
 */
export function classifyCpsRomPartName(filename: string): CpsRomPartKind {
  const base = filename.trim().split(/[/\\]/).pop()?.toLowerCase() ?? "";
  if (!base || CPS_EXCLUDED_CONTAINER_OR_SAVE_RE.test(base)) return "other";

  const hasQsoundWord = base.includes("qsound") || base.includes("qsnd");
  const isCpuProgHint =
    base.includes("z80") ||
    base.includes("audiocpu") ||
    base.includes("soundcpu") ||
    (hasQsoundWord && (base.includes("prog") || base.includes("cpu")));

  // 1. Explicit Z80 / audio CPU program (including `cps2_qsound_prog.bin` & MAME `.01`/`.02`)
  if (
    isCpuProgHint ||
    hasCpsPartTag(base, "z") ||
    /\.(?:01|02)[a-z]?$/i.test(base)
  ) {
    return "z";
  }

  // 2. OKI MSM6295 ADPCM samples (checked before generic `snd` so `snd_oki.bin` maps to `o`)
  if (
    base.includes("oki") ||
    base.includes("adpcm") ||
    hasCpsPartTag(base, "o")
  ) {
    return "o";
  }

  // 3. QSound PCM samples (including MAME CPS-2 `*.11m` / `*.12m`)
  if (
    hasQsoundWord ||
    hasCpsPartTag(base, "q") ||
    /\.(?:11|12)m$/i.test(base)
  ) {
    return "q";
  }

  // 4. Generic sample / PCM / V-tag aliases -> OKI/sample
  if (base.includes("sample") || base.includes("pcm") || hasCpsPartTag(base, "v")) {
    return "o";
  }

  // 5. Generic `snd` / M-tag aliases -> Z80 sound program
  if (base.includes("snd") || hasCpsPartTag(base, "m")) {
    return "z";
  }

  // 6. GFX tile ROMs (`g`/`c` tags, `gfx`/`tile`/`chr`/`obj`/`spr`, MAME `*.13m`..`*.20m`)
  if (
    base.includes("gfx") ||
    base.includes("tile") ||
    base.includes("chr") ||
    base.includes("obj") ||
    base.includes("spr") ||
    hasCpsPartTag(base, "g") ||
    hasCpsPartTag(base, "c") ||
    /\.(?:1[3-9]|20)m$/i.test(base)
  ) {
    return "g";
  }

  // 7. 68000 Main Program ROMs (`p` tag, `prog`/`main`/`68k`/`m68k`, MAME CPS-2 `.03`..`.10`)
  if (
    base.includes("prog") ||
    base.includes("main") ||
    base.includes("68k") ||
    base.includes("m68k") ||
    hasCpsPartTag(base, "p") ||
    /\.(?:0[3-9]|10)[a-z]?$/i.test(base)
  ) {
    return "p";
  }

  return "other";
}

export function classifyCpsBundleFiles<T extends { readonly name: string }>(
  files: readonly T[],
): CpsBundleClassification<T> {
  const pFiles: T[] = [];
  const gFiles: T[] = [];
  const zFiles: T[] = [];
  const oFiles: T[] = [];
  const qFiles: T[] = [];
  const otherFiles: T[] = [];
  let hasCpsSpecificTag = false;

  for (const file of sortRomFilesNatural(files)) {
    if (hasCpsSpecificPartTag(file.name)) {
      hasCpsSpecificTag = true;
    }
    const kind = classifyCpsRomPartName(file.name);
    if (kind === "p") pFiles.push(file);
    else if (kind === "g") gFiles.push(file);
    else if (kind === "z") zFiles.push(file);
    else if (kind === "o") oFiles.push(file);
    else if (kind === "q") qFiles.push(file);
    else otherFiles.push(file);
  }

  const recognizedCount =
    pFiles.length + gFiles.length + zFiles.length + oFiles.length + qFiles.length;
  const looksLikeCpsBundle =
    files.length > 1 &&
    recognizedCount >= 2 &&
    hasCpsSpecificTag &&
    (pFiles.length > 0 || gFiles.length > 0 || oFiles.length > 0 || qFiles.length > 0);

  return {
    pFiles,
    gFiles,
    zFiles,
    oFiles,
    qFiles,
    otherFiles,
    hasCpsSpecificTag,
    looksLikeCpsBundle,
  };
}
