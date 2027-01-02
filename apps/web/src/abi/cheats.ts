// SPDX-License-Identifier: MIT
// Universal Cheat Code parser (Raw, NES Game Genie, GB/GBC Game Genie, GB/GBC GameShark,
// GBA GameShark / Action Replay v1/v3, Pro Action Replay, Action Replay DS, PSP CWCheat)
// & interactive RAM Searcher.

import type { CheatEntry, RamSearchHit, RamSearchOp, SystemSlug } from "./types.js";

const NES_GAME_GENIE_ALPHABET = "APZLGITYEOXUKSVN";
const MD_GAME_GENIE_ALPHABET = "ABCDEFGHJKLMNPRSTVWXYZ0123456789";
const GBA_MAX_SLIDE_EXPANSION = 256;

function decodeNesGameGenieNibble(ch: string): number {
  const idx = NES_GAME_GENIE_ALPHABET.indexOf(ch.toUpperCase());
  if (idx < 0) {
    throw new Error(`Invalid Game Genie character '${ch}'`);
  }
  return idx;
}

function isAllNesGameGenieChars(str: string): boolean {
  for (let i = 0; i < str.length; i++) {
    if (!NES_GAME_GENIE_ALPHABET.includes(str[i]!)) {
      return false;
    }
  }
  return true;
}
function makeCheatId(): string {
  return `cheat-${Date.now()}-${Math.random().toString(36).slice(2, 7)}`;
}

/**
 * Clean-room GB / GBC Game Genie decoder (`XXX-XXX` 6-hex or `XXX-XXX-XXX` 9-hex):
 * - Replacement byte: `AB` (`d[0..1]`)
 * - 16-bit ROM address (`$0000..$7FFF`): `((F ^ 0xF) << 12) | (C << 8) | (D << 4) | E`
 * - Optional 9-char compare byte (`GHI`): `ROR2((G << 4) | I) ^ 0xBA` (`H` is check/decoy nibble)
 */
export function parseGbGameGenieCode(rawCode: string, name?: string): CheatEntry {
  const trimmed = rawCode.trim().toUpperCase();
  if (!trimmed) {
    throw new Error("GB Game Genie code cannot be empty");
  }
  const hex = trimmed.replace(/[-\s]+/g, "");
  if (!/^[0-9A-F]{6}$/.test(hex) && !/^[0-9A-F]{9}$/.test(hex)) {
    throw new Error(
      `Invalid GB/GBC Game Genie code '${rawCode}'. Expected XXX-XXX (6 hex) or XXX-XXX-XXX (9 hex).`,
    );
  }

  const d: number[] = [];
  for (let i = 0; i < hex.length; i++) {
    d.push(Number.parseInt(hex[i]!, 16));
  }

  const value = ((d[0]! << 4) | d[1]!) & 0xff;
  const addr = (((d[5]! ^ 0xf) << 12) | (d[2]! << 8) | (d[3]! << 4) | d[4]!) & 0xffff;
  if (addr > 0x7fff) {
    throw new Error(
      `Invalid GB/GBC Game Genie ROM address $${addr.toString(16).toUpperCase().padStart(4, "0")} (must be $0000-$7FFF; 6th hex digit must be 8-F).`,
    );
  }

  const formatted =
    hex.length === 6
      ? `${hex.slice(0, 3)}-${hex.slice(3, 6)}`
      : `${hex.slice(0, 3)}-${hex.slice(3, 6)}-${hex.slice(6, 9)}`;

  if (hex.length === 6) {
    return {
      id: makeCheatId(),
      name: name?.trim() || `GB GG ${formatted}`,
      code: formatted,
      kind: "rom-compare-replace",
      enabled: true,
      addr,
      size: 1,
      value,
    };
  }

  const gi = ((d[6]! << 4) | d[8]!) & 0xff;
  const rotated = ((gi >>> 2) | ((gi << 6) & 0xff)) & 0xff;
  const compare = (rotated ^ 0xba) & 0xff;

  return {
    id: makeCheatId(),
    name: name?.trim() || `GB GG ${formatted}`,
    code: formatted,
    kind: "rom-compare-replace",
    enabled: true,
    addr,
    size: 1,
    value,
    compare,
  };
}

/**
 * Clean-room GB / GBC GameShark decoder (`BBVVLLHH`, standard `01XXYYYY`) matching
 * `crates/core/runtime/src/cheat.rs::GbGameSharkDecoder`:
 * - `BB`: `01` (standard RAM write), `90..97` (CGB WRAM bank; SVBK maps `0 -> 1` in
 *   `$D000-$DFFF` and Echo `$F000-$FDFF`), or `80..8F` (Cartridge SRAM bank `0..15`,
 *   strictly requiring `$A000-$BFFF`)
 * - `VV`: 8-bit value to write
 * - `LLHH`: 16-bit target RAM address in little-endian byte order (`(HH << 8) | LL`, `$8000..$FFFF`)
 */
export function parseGbGameSharkCode(rawCode: string, name?: string): CheatEntry {
  const trimmed = rawCode.trim().toUpperCase();
  if (!trimmed) {
    throw new Error("GB GameShark code cannot be empty");
  }
  const hex = trimmed.replace(/[\s-]+/g, "");
  if (!/^[0-9A-F]{8}$/.test(hex)) {
    throw new Error(
      `Invalid GB/GBC GameShark code '${rawCode}'. Expected 8 hex digits (e.g. 01XXYYYY).`,
    );
  }

  const typeByte = Number.parseInt(hex.slice(0, 2), 16);
  const isStandard = typeByte === 0x01;
  const isCgbWramBank = typeByte >= 0x90 && typeByte <= 0x97;
  const isSramBank = typeByte >= 0x80 && typeByte <= 0x8f;
  if (!isStandard && !isCgbWramBank && !isSramBank) {
    throw new Error(
      `Unsupported GB/GBC GameShark bank/type prefix '0x${hex.slice(0, 2)}' (expected 01, 80-8F, or 90-97).`,
    );
  }

  const value = Number.parseInt(hex.slice(2, 4), 16) & 0xff;
  const addrLo = Number.parseInt(hex.slice(4, 6), 16) & 0xff;
  const addrHi = Number.parseInt(hex.slice(6, 8), 16) & 0xff;
  const addr16 = ((addrHi << 8) | addrLo) & 0xffff;

  if (addr16 < 0x8000) {
    throw new Error(
      `Invalid GB/GBC GameShark RAM address $${addr16.toString(16).toUpperCase().padStart(4, "0")} (must target writable RAM $8000-$FFFF).`,
    );
  }

  if (isSramBank) {
    if (addr16 < 0xa000 || addr16 > 0xbfff) {
      throw new Error(
        `Invalid GB/GBC GameShark SRAM bank code 0x${hex.slice(0, 2)}: address $${addr16.toString(16).toUpperCase().padStart(4, "0")} must be in $A000-$BFFF.`,
      );
    }
    return {
      id: makeCheatId(),
      name: name?.trim() || `GameShark ${hex}`,
      code: hex,
      kind: "ram-write",
      enabled: true,
      addr: addr16,
      size: 1,
      value,
      bank: typeByte & 0x0f,
    };
  }

  if (isCgbWramBank) {
    // CGB SVBK hardware maps bank 0 -> bank 1 inside the switchable $D000-$DFFF window
    // (and its Echo mirror $F000-$FDFF). Non-banked windows ($C000-$CFFF, etc.) ignore SVBK.
    const wramBank = (typeByte & 0x07) === 0 ? 1 : typeByte & 0x07;
    if (addr16 >= 0xd000 && addr16 <= 0xdfff) {
      return {
        id: makeCheatId(),
        name: name?.trim() || `GameShark ${hex}`,
        code: hex,
        kind: "ram-write",
        enabled: true,
        addr: addr16,
        size: 1,
        value,
        bank: wramBank,
      };
    }
    if (addr16 >= 0xf000 && addr16 <= 0xfdff) {
      return {
        id: makeCheatId(),
        name: name?.trim() || `GameShark ${hex}`,
        code: hex,
        kind: "ram-write",
        enabled: true,
        addr: (addr16 - 0x2000) & 0xffff,
        size: 1,
        value,
        bank: wramBank,
      };
    }
    return {
      id: makeCheatId(),
      name: name?.trim() || `GameShark ${hex}`,
      code: hex,
      kind: "ram-write",
      enabled: true,
      addr: addr16,
      size: 1,
      value,
    };
  }

  return {
    id: makeCheatId(),
    name: name?.trim() || `GameShark ${hex}`,
    code: hex,
    kind: "ram-write",
    enabled: true,
    addr: addr16,
    size: 1,
    value,
  };
}

function tokenizeGbaHexPairs(rawCode: string): Array<readonly [number, number, string, string]> | null {
  const trimmed = rawCode.trim().toUpperCase();
  if (!trimmed) return null;

  // Support 16-hex contiguous single line, `XXXXXXXX YYYYYYYY`, `XXXXXXXX:YYYYYYYY`,
  // or multi-line pairs separated by whitespace/semicolons/newlines.
  const rawTokens = trimmed
    .split(/[\s;,:]+/)
    .map((t) => t.trim())
    .filter((t) => t.length > 0);
  if (rawTokens.length === 0) return null;

  const words: string[] = [];
  for (const tok of rawTokens) {
    if (/^[0-9A-F]{16}$/.test(tok)) {
      words.push(tok.slice(0, 8), tok.slice(8, 16));
    } else if (/^[0-9A-F]{8}$/.test(tok)) {
      words.push(tok);
    } else {
      return null;
    }
  }
  if (words.length < 2 || (words.length & 1) !== 0) {
    return null;
  }

  const pairs: Array<readonly [number, number, string, string]> = [];
  for (let i = 0; i < words.length; i += 2) {
    const w0Hex = words[i]!;
    const w1Hex = words[i + 1]!;
    pairs.push([
      Number.parseInt(w0Hex, 16) >>> 0,
      Number.parseInt(w1Hex, 16) >>> 0,
      w0Hex,
      w1Hex,
    ]);
  }
  return pairs;
}

/**
 * Decodes GBA GameShark / Action Replay v1/v3 raw decrypted 8-hex + 8-hex lines
 * (`XXXXXXXX YYYYYYYY` single-line or multi-line), matching Rust `GbaCheatDecoder`:
 * - `0AAAAAAA 000000VV`: 8-bit RAM write
 * - `1AAAAAAA 0000VVVV`: 16-bit RAM write
 * - `2AAAAAAA VVVVVVVV`: 32-bit RAM write
 * - `4AAAAAAA VVVVVVVV` + `CCCCSSSS DDDDDDDD`: slide / serial patch write (8/16/32-bit)
 * - `6AAAAAAA 0000VVVV`: 16-bit ROM patch
 * - `8AAAAAAA 000000CC`: 8-bit equality conditional
 * - `7AAAAAAA 0000CCCC` / `9AAAAAAA 0000CCCC` / `DAAAAAAA 0000CCCC`: 16-bit equality conditional
 * - `AAAAAAAA CCCCCCCC`: 32-bit equality conditional
 * - `D0000000 00000000`: end-if (pop conditional stack)
 * - `D2000000 00000000`: full terminator (clear conditional stack)
 * - `EAAAAAAA NNNNNNNN` + `ceil(N / 8)` LE 8-byte data lines: multi-byte patch block (U32/U16/U8)
 */
export function parseGbaCheatLines(rawCode: string, name?: string): CheatEntry[] {
  const pairs = tokenizeGbaHexPairs(rawCode);
  if (!pairs) {
    throw new Error(
      `Invalid GBA GameShark / Action Replay code '${rawCode}'. Expected 8-hex + 8-hex pairs (XXXXXXXX YYYYYYYY).`,
    );
  }

  const normalizedScript = pairs.map((p) => `${p[2]} ${p[3]}`).join("\n");
  const isMultiLine = pairs.length > 1;
  const entries: CheatEntry[] = [];
  const condStack: Array<{ readonly addr: number; readonly size: 1 | 2 | 4; readonly expected: number }> = [];

  for (let idx = 0; idx < pairs.length; idx++) {
    const [w0, w1, w0Hex, w1Hex] = pairs[idx]!;
    const op = (w0 >>> 28) & 0xf;
    const addr = (w0 & 0x0fffffff) >>> 0;
    const lineCode = `${w0Hex} ${w1Hex}`;
    const entryCode = isMultiLine ? normalizedScript : lineCode;

    if (op === 0 || op === 1 || op === 2) {
      const size: 1 | 2 | 4 = op === 0 ? 1 : op === 1 ? 2 : 4;
      const mask = size === 4 ? 0xffffffff : size === 2 ? 0xffff : 0xff;
      const topCond = condStack.length > 0 ? condStack[condStack.length - 1] : undefined;
      const compare =
        topCond && topCond.addr === addr && topCond.size === size ? topCond.expected : undefined;
      entries.push({
        id: makeCheatId(),
        name: name?.trim() || `GBA GS/AR ${w0Hex} ${w1Hex}`,
        code: entryCode,
        kind: "ram-write",
        enabled: true,
        addr,
        size,
        value: (w1 & mask) >>> 0,
        ...(compare !== undefined ? { compare } : {}),
      });
      continue;
    }

    if (op === 4) {
      const next = pairs[idx + 1];
      if (!next) {
        throw new Error(
          `Incomplete GBA GameShark / Action Replay slide code '${lineCode}' (missing parameter line).`,
        );
      }
      idx++;
      const [param0, param1] = next;
      const rawCount = (param0 >>> 16) & 0xffff;
      const count = Math.max(1, Math.min(GBA_MAX_SLIDE_EXPANSION, rawCount || 1));
      const addrStep = param0 & 0xffff;
      const valStep = param1 >>> 0;
      const size: 1 | 2 | 4 =
        w1 > 0xffff || valStep > 0xffff
          ? 4
          : addrStep === 1 || (addrStep & 1) !== 0
            ? 1
            : addrStep === 4 || (addrStep >= 4 && (addrStep & 3) === 0 && w1 > 0xff)
              ? 4
              : 2;
      const mask = size === 4 ? 0xffffffff : size === 2 ? 0xffff : 0xff;
      for (let step = 0; step < count; step++) {
        entries.push({
          id: makeCheatId(),
          name:
            count === 1
              ? name?.trim() || `GBA GS/AR Slide ${w0Hex}`
              : `${name?.trim() || `GBA GS/AR Slide ${w0Hex}`} #${step + 1}`,
          code: entryCode,
          kind: "ram-write",
          enabled: true,
          addr: (addr + step * addrStep) >>> 0,
          size,
          value: ((w1 + step * valStep) & mask) >>> 0,
        });
      }
      continue;
    }

    if (op === 6) {
      entries.push({
        id: makeCheatId(),
        name: name?.trim() || `GBA ROM Patch ${w0Hex} ${w1Hex}`,
        code: entryCode,
        kind: "rom-compare-replace",
        enabled: true,
        addr,
        size: 2,
        value: w1 & 0xffff,
      });
      continue;
    }

    if (op === 0x8) {
      condStack.push({ addr, size: 1, expected: w1 & 0xff });
      continue;
    }

    if (op === 0x7 || op === 0x9) {
      condStack.push({ addr, size: 2, expected: w1 & 0xffff });
      continue;
    }

    if (op === 0xa) {
      condStack.push({ addr, size: 4, expected: w1 >>> 0 });
      continue;
    }

    if (op === 0xd) {
      if (w0 === 0xd0000000 && w1 === 0) {
        condStack.pop();
        continue;
      }
      if (w0 === 0xd2000000 && w1 === 0) {
        condStack.length = 0;
        continue;
      }
      condStack.push({ addr, size: 2, expected: w1 & 0xffff });
      continue;
    }

    if (op === 0xe) {
      const byteLen = w1 >>> 0;
      const dataLines = Math.ceil(byteLen / 8);
      const remainingLines = pairs.length - (idx + 1);
      if (dataLines > remainingLines) {
        throw new Error(
          `Truncated GBA 0xE multi-byte patch block '${lineCode}': needs ${dataLines} data line(s) for ${byteLen} bytes, only ${remainingLines} available.`,
        );
      }
      const patch = new Uint8Array(dataLines * 8);
      for (let line = 0; line < dataLines; line++) {
        const [d0, d1] = pairs[idx + 1 + line]!;
        const off = line * 8;
        patch[off] = d0 & 0xff;
        patch[off + 1] = (d0 >>> 8) & 0xff;
        patch[off + 2] = (d0 >>> 16) & 0xff;
        patch[off + 3] = (d0 >>> 24) & 0xff;
        patch[off + 4] = d1 & 0xff;
        patch[off + 5] = (d1 >>> 8) & 0xff;
        patch[off + 6] = (d1 >>> 16) & 0xff;
        patch[off + 7] = (d1 >>> 24) & 0xff;
      }
      idx += dataLines;
      const trimmedPatch = patch.subarray(0, byteLen);

      let pos = 0;
      let chunkIdx = 0;
      while (pos + 4 <= trimmedPatch.length) {
        const val =
          (trimmedPatch[pos]! |
            (trimmedPatch[pos + 1]! << 8) |
            (trimmedPatch[pos + 2]! << 16) |
            (trimmedPatch[pos + 3]! << 24)) >>>
          0;
        entries.push({
          id: makeCheatId(),
          name:
            chunkIdx === 0 && pos + 4 === trimmedPatch.length
              ? name?.trim() || `GBA Patch ${w0Hex}`
              : `${name?.trim() || `GBA Patch ${w0Hex}`} #${chunkIdx + 1}`,
          code: entryCode,
          kind: "ram-write",
          enabled: true,
          addr: (addr + pos) >>> 0,
          size: 4,
          value: val,
        });
        pos += 4;
        chunkIdx++;
      }
      if (pos + 2 <= trimmedPatch.length) {
        const val = (trimmedPatch[pos]! | (trimmedPatch[pos + 1]! << 8)) >>> 0;
        entries.push({
          id: makeCheatId(),
          name:
            chunkIdx === 0 && pos + 2 === trimmedPatch.length
              ? name?.trim() || `GBA Patch ${w0Hex}`
              : `${name?.trim() || `GBA Patch ${w0Hex}`} #${chunkIdx + 1}`,
          code: entryCode,
          kind: "ram-write",
          enabled: true,
          addr: (addr + pos) >>> 0,
          size: 2,
          value: val,
        });
        pos += 2;
        chunkIdx++;
      }
      if (pos < trimmedPatch.length) {
        entries.push({
          id: makeCheatId(),
          name:
            chunkIdx === 0
              ? name?.trim() || `GBA Patch ${w0Hex}`
              : `${name?.trim() || `GBA Patch ${w0Hex}`} #${chunkIdx + 1}`,
          code: entryCode,
          kind: "ram-write",
          enabled: true,
          addr: (addr + pos) >>> 0,
          size: 1,
          value: trimmedPatch[pos]!,
        });
      }
      continue;
    }

    throw new Error(
      `Unsupported GBA GameShark / Action Replay opcode 0x${op.toString(16).toUpperCase()} in '${lineCode}'.`,
    );
  }

  if (entries.length === 0) {
    throw new Error(`GBA GameShark / Action Replay code '${rawCode}' produced no write operations.`);
  }

  return entries;
}

/**
 * Parses a single GBA GameShark / Action Replay v1/v3 cheat code (8-hex + 8-hex format)
 * into a structured `CheatEntry` preserving the normalized script string on `entry.code`.
 */
export function parseGbaCheatCode(rawCode: string, name?: string): CheatEntry {
  const entries = parseGbaCheatLines(rawCode, name);
  return entries[0]!;
}

export const PSX_MAIN_RAM_MASK = 0x001fffff;

export type PsxGameSharkCondOp = "eq" | "ne" | "lt" | "gt";

export interface PsxGameSharkCondition {
  readonly addr: number;
  readonly size: 1 | 2;
  readonly op: PsxGameSharkCondOp;
  readonly value: number;
}

export type PsxGameSharkAction =
  | { readonly kind: "write"; readonly addr: number; readonly size: 1 | 2; readonly value: number }
  | { readonly kind: "inc"; readonly addr: number; readonly size: 1 | 2; readonly delta: number }
  | { readonly kind: "dec"; readonly addr: number; readonly size: 1 | 2; readonly delta: number }
  | {
      readonly kind: "slide";
      readonly addr: number;
      readonly size: 1 | 2;
      readonly baseValue: number;
      readonly count: number;
      readonly addrStep: number;
      readonly valueStep: number;
    };

export interface PsxGameSharkStep {
  readonly conditions: readonly PsxGameSharkCondition[];
  readonly action: PsxGameSharkAction;
}

export interface PsxGameSharkProgram {
  readonly normalizedCode: string;
  readonly steps: readonly PsxGameSharkStep[];
  readonly hasDynamicOps: boolean;
}

function stripOptionalHexPrefix(tok: string): string {
  if (tok.startsWith("0X") || tok.startsWith("0x")) {
    return tok.slice(2);
  }
  return tok;
}

function assertAllHex(hex: string, context: string): void {
  for (let i = 0; i < hex.length; i++) {
    const ch = hex[i]!;
    if (!/^[0-9A-Fa-f]$/.test(ch)) {
      throw new Error(`Invalid character '${ch}' in PSX GameShark code '${context}'.`);
    }
  }
}

function tokenizePsxGameSharkLines(
  rawCode: string,
): Array<readonly [number, number, string, string]> {
  const stripped = rawCode
    .split(/\r?\n/)
    .map((line) => {
      const hashIdx = line.indexOf("#");
      const slashIdx = line.indexOf("//");
      let end = line.length;
      if (hashIdx >= 0 && hashIdx < end) end = hashIdx;
      if (slashIdx >= 0 && slashIdx < end) end = slashIdx;
      return line.slice(0, end);
    })
    .join("\n");

  const tokens = stripped
    .split(/[\s;]+/)
    .map((t) => t.trim())
    .filter((t) => t.length > 0);

  if (tokens.length === 0) {
    throw new Error("PSX GameShark code cannot be empty.");
  }

  const pairs: Array<readonly [number, number, string, string]> = [];
  for (let i = 0; i < tokens.length; i++) {
    const rawTok = tokens[i]!;
    const dashIdx = rawTok.indexOf("-");
    let w0Hex: string;
    let w1Hex: string;

    if (dashIdx >= 0) {
      const lhs = stripOptionalHexPrefix(rawTok.slice(0, dashIdx)).toUpperCase();
      const rhs = stripOptionalHexPrefix(rawTok.slice(dashIdx + 1)).toUpperCase();
      assertAllHex(lhs, rawTok);
      assertAllHex(rhs, rawTok);
      if (lhs.length !== 8 || rhs.length !== 4) {
        throw new Error(
          `Invalid PSX GameShark code length in '${rawTok}': expected 8-hex + 4-hex (TTAAAAAA-VVVV).`,
        );
      }
      w0Hex = lhs;
      w1Hex = rhs;
    } else {
      const clean = stripOptionalHexPrefix(rawTok).toUpperCase();
      assertAllHex(clean, rawTok);
      if (clean.length === 12) {
        w0Hex = clean.slice(0, 8);
        w1Hex = clean.slice(8, 12);
      } else if (clean.length === 8) {
        const nextTok = tokens[i + 1];
        if (!nextTok) {
          throw new Error(
            `Invalid PSX GameShark code length in '${rawTok}': missing 4-hex value word (TTAAAAAA VVVV).`,
          );
        }
        const rhs = stripOptionalHexPrefix(nextTok).toUpperCase();
        assertAllHex(rhs, nextTok);
        if (rhs.length !== 4) {
          throw new Error(
            `Invalid PSX GameShark value length in '${nextTok}': expected 4 hex digits (got ${rhs.length}).`,
          );
        }
        i++;
        w0Hex = clean;
        w1Hex = rhs;
      } else {
        throw new Error(
          `Invalid PSX GameShark code length in '${rawTok}': expected 8-hex + 4-hex or 12-hex (got ${clean.length}).`,
        );
      }
    }

    pairs.push([
      Number.parseInt(w0Hex, 16) >>> 0,
      Number.parseInt(w1Hex, 16) & 0xffff,
      w0Hex,
      w1Hex,
    ]);
  }

  return pairs;
}

/**
 * Clean-room PS1 / PSX GameShark & Action Replay decoder matching
 * `crates/core/runtime/src/cheat.rs::PsxGameSharkDecoder` 100% identically:
 * - Syntax: `TTAAAAAA VVVV`, `TTAAAAAA-VVVV`, or contiguous `TTAAAAAAVVVV` (optional `0x`, `#`/`//` comments)
 * - Address masking: `addr = w0 & 0x001F_FFFF` (2 MiB PSX Main RAM offset; no bit-0 clearing on decode)
 * - Opcodes:
 *   - `30`: 8-bit RAM write (`VV`)
 *   - `80`: 16-bit LE RAM write (`VVVV`)
 *   - `10` / `11`: 16-bit LE wrapping inc / dec (`VVVV`)
 *   - `20` / `21`: 8-bit wrapping inc / dec (`VV`)
 *   - `D0`/`D1`/`D2`/`D3`: 16-bit unsigned conditional (`==`, `!=`, `<`, `>`) guarding next logical op
 *   - `E0`/`E1`/`E2`/`E3`: 8-bit unsigned conditional (`==`, `!=`, `<`, `>`) guarding next logical op
 *   - `50`: Multi-write slide (`5000NNSS VVVV` + `80`/`30` base line; `NN` in `1..=255`, byte2 == 0)
 */
export class PsxGameSharkDecoder {
  static decodeProgram(rawCode: string): PsxGameSharkProgram {
    const pairs = tokenizePsxGameSharkLines(rawCode);
    const normalizedCode = pairs.map((p) => `${p[2]} ${p[3]}`).join("\n");
    const steps: PsxGameSharkStep[] = [];
    let pendingConds: PsxGameSharkCondition[] = [];
    let hasDynamicOps = false;

    const flushConds = (): readonly PsxGameSharkCondition[] => {
      const captured = pendingConds;
      pendingConds = [];
      return captured;
    };

    for (let idx = 0; idx < pairs.length; idx++) {
      const [w0, w1, w0Hex, w1Hex] = pairs[idx]!;
      const tt = (w0 >>> 24) & 0xff;
      const addr = (w0 & PSX_MAIN_RAM_MASK) >>> 0;
      const val16 = w1 & 0xffff;
      const val8 = w1 & 0xff;
      const lineStr = `${w0Hex} ${w1Hex}`;

      switch (tt) {
        case 0x30: {
          const conds = flushConds();
          const staticSameAddrEq =
            conds.length === 1 &&
            conds[0]!.op === "eq" &&
            conds[0]!.size === 1 &&
            conds[0]!.addr === addr;
          if (conds.length > 0 && !staticSameAddrEq) hasDynamicOps = true;
          steps.push({
            conditions: conds,
            action: { kind: "write", addr, size: 1, value: val8 },
          });
          break;
        }
        case 0x80: {
          const conds = flushConds();
          const staticSameAddrEq =
            conds.length === 1 &&
            conds[0]!.op === "eq" &&
            conds[0]!.size === 2 &&
            conds[0]!.addr === addr;
          if (conds.length > 0 && !staticSameAddrEq) hasDynamicOps = true;
          steps.push({
            conditions: conds,
            action: { kind: "write", addr, size: 2, value: val16 },
          });
          break;
        }
        case 0x10:
          hasDynamicOps = true;
          steps.push({
            conditions: flushConds(),
            action: { kind: "inc", addr, size: 2, delta: val16 },
          });
          break;
        case 0x11:
          hasDynamicOps = true;
          steps.push({
            conditions: flushConds(),
            action: { kind: "dec", addr, size: 2, delta: val16 },
          });
          break;
        case 0x20:
          hasDynamicOps = true;
          steps.push({
            conditions: flushConds(),
            action: { kind: "inc", addr, size: 1, delta: val8 },
          });
          break;
        case 0x21:
          hasDynamicOps = true;
          steps.push({
            conditions: flushConds(),
            action: { kind: "dec", addr, size: 1, delta: val8 },
          });
          break;
        case 0xd0:
        case 0xd1:
        case 0xd2:
        case 0xd3: {
          const op: PsxGameSharkCondOp =
            tt === 0xd0 ? "eq" : tt === 0xd1 ? "ne" : tt === 0xd2 ? "lt" : "gt";
          pendingConds.push({ addr, size: 2, op, value: val16 });
          break;
        }
        case 0xe0:
        case 0xe1:
        case 0xe2:
        case 0xe3: {
          const op: PsxGameSharkCondOp =
            tt === 0xe0 ? "eq" : tt === 0xe1 ? "ne" : tt === 0xe2 ? "lt" : "gt";
          pendingConds.push({ addr, size: 1, op, value: val8 });
          break;
        }
        case 0x50: {
          const midByte = (w0 >>> 16) & 0xff;
          if (midByte !== 0) {
            throw new Error(
              `Invalid PSX GameShark 50 slide header '${lineStr}': byte 2 must be 00 (got ${midByte.toString(16).toUpperCase().padStart(2, "0")}).`,
            );
          }
          const count = (w0 >>> 8) & 0xff;
          if (count === 0) {
            throw new Error(
              `Invalid PSX GameShark 50 slide count 0 in '${lineStr}' (expected 1..255).`,
            );
          }
          const addrStep = w0 & 0xff;
          const next = pairs[idx + 1];
          if (!next) {
            throw new Error(
              `Incomplete PSX GameShark 50 slide code '${lineStr}': missing base 80/30 line.`,
            );
          }
          idx++;
          const [baseW0, baseW1, baseW0Hex, baseW1Hex] = next;
          const baseTt = (baseW0 >>> 24) & 0xff;
          if (baseTt !== 0x80 && baseTt !== 0x30) {
            throw new Error(
              `Invalid PSX GameShark 50 slide base opcode '${baseW0Hex} ${baseW1Hex}': expected 80 or 30.`,
            );
          }
          const baseAddr = (baseW0 & PSX_MAIN_RAM_MASK) >>> 0;
          const size: 1 | 2 = baseTt === 0x80 ? 2 : 1;
          const mask = size === 2 ? 0xffff : 0xff;
          const baseVal = baseW1 & mask;
          const conds = flushConds();
          if (conds.length > 0) hasDynamicOps = true;

          // Keep the 50 slide as a single atomic step so any guarding conditional(s)
          // evaluate ONCE for the entire slide (matching Rust `SlideWrite` 100% even
          // when an early write overwrites the tested address).
          steps.push({
            conditions: conds,
            action: {
              kind: "slide",
              addr: baseAddr,
              size,
              baseValue: baseVal,
              count,
              addrStep,
              valueStep: val16,
            },
          });
          break;
        }
        default:
          throw new Error(
            `Unsupported PSX GameShark opcode 0x${tt.toString(16).toUpperCase().padStart(2, "0")} in '${lineStr}'.`,
          );
      }
    }

    if (pendingConds.length > 0) {
      throw new Error(
        "Invalid PSX GameShark syntax: trailing conditional code without a guarded operation.",
      );
    }

    if (steps.length === 0) {
      throw new Error(`PSX GameShark code '${rawCode}' produced no operations.`);
    }

    return { normalizedCode, steps, hasDynamicOps };
  }

  static decodeLines(rawCode: string, name?: string): CheatEntry[] {
    const program = PsxGameSharkDecoder.decodeProgram(rawCode);
    const expanded: Array<{
      readonly addr: number;
      readonly size: 1 | 2;
      readonly value: number;
      readonly compare?: number;
    }> = [];

    for (const step of program.steps) {
      const act = step.action;
      if (act.kind === "slide") {
        const mask = act.size === 2 ? 0xffff : 0xff;
        for (let i = 0; i < act.count; i++) {
          expanded.push({
            addr: ((act.addr + i * act.addrStep) & PSX_MAIN_RAM_MASK) >>> 0,
            size: act.size,
            value: (act.baseValue + i * act.valueStep) & mask,
          });
        }
      } else {
        const cond0 = step.conditions.length === 1 ? step.conditions[0] : undefined;
        const compare =
          act.kind === "write" &&
          cond0 &&
          cond0.op === "eq" &&
          cond0.addr === act.addr &&
          cond0.size === act.size
            ? cond0.value
            : undefined;
        expanded.push({
          addr: act.addr,
          size: act.size,
          value: act.kind === "write" ? act.value : act.delta,
          ...(compare !== undefined ? { compare } : {}),
        });
      }
    }

    return expanded.map((item, idx) => {
      const baseName =
        name?.trim() || `PSX GS ${item.addr.toString(16).toUpperCase().padStart(6, "0")}`;
      const label = expanded.length === 1 ? baseName : `${baseName} #${idx + 1}`;
      return {
        id: makeCheatId(),
        name: label,
        code: program.normalizedCode,
        kind: "ram-write",
        enabled: true,
        addr: item.addr,
        size: item.size,
        value: item.value,
        ...(item.compare !== undefined ? { compare: item.compare } : {}),
      };
    });
  }

  static decode(rawCode: string, name?: string): CheatEntry {
    return PsxGameSharkDecoder.decodeLines(rawCode, name)[0]!;
  }

  /**
   * Executes a decoded PSX GameShark program against a PSX Main RAM byte slice (little-endian),
   * supporting all `30`/`80`/`10`/`11`/`20`/`21`/`D0..D3`/`E0..E3`/`50` semantics identically to Rust.
   */
  static applyProgram(ram: Uint8Array, program: PsxGameSharkProgram): number {
    const readVal = (addr: number, size: 1 | 2): number | null => {
      if (size === 2) {
        if (addr + 1 >= ram.byteLength) return null;
        return (ram[addr]! | (ram[addr + 1]! << 8)) & 0xffff;
      }
      if (addr >= ram.byteLength) return null;
      return ram[addr]! & 0xff;
    };

    const writeVal = (addr: number, size: 1 | 2, value: number): boolean => {
      if (size === 2) {
        if (addr + 1 >= ram.byteLength) return false;
        ram[addr] = value & 0xff;
        ram[addr + 1] = (value >>> 8) & 0xff;
        return true;
      }
      if (addr >= ram.byteLength) return false;
      ram[addr] = value & 0xff;
      return true;
    };

    let applied = 0;
    for (const step of program.steps) {
      let condPass = true;
      for (const c of step.conditions) {
        const cur = readVal(c.addr, c.size);
        if (cur === null) {
          condPass = false;
          break;
        }
        if (c.op === "eq" && cur !== c.value) condPass = false;
        else if (c.op === "ne" && cur === c.value) condPass = false;
        else if (c.op === "lt" && !(cur < c.value)) condPass = false;
        else if (c.op === "gt" && !(cur > c.value)) condPass = false;
        if (!condPass) break;
      }
      if (!condPass) continue;

      const act = step.action;
      if (act.kind === "write") {
        if (writeVal(act.addr, act.size, act.value)) applied++;
      } else if (act.kind === "slide") {
        const mask = act.size === 2 ? 0xffff : 0xff;
        for (let i = 0; i < act.count; i++) {
          const slideAddr = ((act.addr + i * act.addrStep) & PSX_MAIN_RAM_MASK) >>> 0;
          const slideVal = (act.baseValue + i * act.valueStep) & mask;
          if (writeVal(slideAddr, act.size, slideVal)) applied++;
        }
      } else {
        const cur = readVal(act.addr, act.size);
        if (cur === null) continue;
        const mask = act.size === 2 ? 0xffff : 0xff;
        const next =
          act.kind === "inc" ? (cur + act.delta) & mask : (cur - act.delta) & mask;
        if (writeVal(act.addr, act.size, next)) applied++;
      }
    }
    return applied;
  }
}

/**
 * Clean-room Sega Mega Drive / Genesis Game Genie decoder (`XXXX-XXXX`, 8 chars from
 * `ABCDEFGHJKLMNPRSTVWXYZ0123456789`) matching `crates/core/runtime/src/cheat.rs::MdGameGenieDecoder`
 * bit-for-bit:
 * - Unscrambles 40 bits (8 × 5-bit alphabet indices `n[0..7]`) into a 24-bit ROM address
 *   (`0x000000..=0xFFFFFF`) and 16-bit big-endian replacement word (`0x0000..=0xFFFF`).
 * - Produces a CoW ROM patch (`kind: "rom-compare-replace"`, `size: 2`, no compare byte).
 */
export class MdGameGenieDecoder {
  static readonly ALPHABET = MD_GAME_GENIE_ALPHABET;

  static decodeWord(rawCode: string): {
    readonly addr: number;
    readonly value: number;
    readonly normalizedCode: string;
  } {
    const trimmed = rawCode.trim().toUpperCase();
    if (!trimmed) {
      throw new Error("MD Game Genie code cannot be empty.");
    }
    const clean = trimmed.replace(/[-\s]+/g, "");
    if (clean.length !== 8) {
      throw new Error(
        `Invalid MD Game Genie code length in '${rawCode}': expected 8 characters (XXXX-XXXX), got ${clean.length}.`,
      );
    }

    const n: number[] = [];
    for (let i = 0; i < 8; i++) {
      const ch = clean[i]!;
      const idx = MD_GAME_GENIE_ALPHABET.indexOf(ch);
      if (idx < 0) {
        throw new Error(
          `Invalid MD Game Genie character '${ch}' in '${rawCode}' (allowed: ${MD_GAME_GENIE_ALPHABET}).`,
        );
      }
      n.push(idx);
    }

    const addr =
      (((n[3]! & 0x0f) << 20) |
        ((n[4]! >>> 1) << 16) |
        ((n[1]! & 0x03) << 14) |
        (n[2]! << 9) |
        ((n[3]! >>> 4) << 8) |
        ((n[6]! & 0x07) << 5) |
        n[7]!) >>>
      0;

    const value =
      (((n[5]! & 0x01) << 15) |
        ((n[6]! >>> 3) << 13) |
        ((n[4]! & 0x01) << 12) |
        ((n[5]! >>> 1) << 8) |
        (n[0]! << 3) |
        (n[1]! >>> 2)) &
      0xffff;

    return {
      addr,
      value,
      normalizedCode: `${clean.slice(0, 4)}-${clean.slice(4, 8)}`,
    };
  }

  static decode(rawCode: string, name?: string): CheatEntry {
    const { addr, value, normalizedCode } = MdGameGenieDecoder.decodeWord(rawCode);
    return {
      id: makeCheatId(),
      name: name?.trim() || `MD GG ${normalizedCode}`,
      code: normalizedCode,
      kind: "rom-compare-replace",
      enabled: true,
      addr,
      size: 2,
      value,
    };
  }
}

/**
 * Clean-room Sega Mega Drive / Genesis Pro Action Replay decoder (`AAAAAA:VVVV` / `AAAAAA:VV`,
 * also accepting `-` separator) matching `crates/core/runtime/src/cheat.rs::MdParDecoder` 100%:
 * - `0xFF0000..=0xFFFFFF`: 64 KiB 68k Work RAM write (`kind: "ram-write"`, `addr = rawAddr & 0xFFFF`,
 *   `size: 1` for 2-hex `VV` or `size: 2` for 4-hex `VVVV`).
 * - `< 0x400000`: CoW Cartridge ROM patch (`kind: "rom-compare-replace"`, `addr = rawAddr`,
 *   `size: 1` for 2-hex `VV` or `size: 2` big-endian for 4-hex `VVVV`).
 * - `0x400000..=0xFEFFFF`: rejected with range error.
 */
export class MdParDecoder {
  static readonly STRICT_RE = /^([0-9A-F]{6})[:-]([0-9A-F]{2}(?:[0-9A-F]{2})?)$/;

  static decode(rawCode: string, name?: string): CheatEntry {
    const trimmed = rawCode.trim().toUpperCase();
    if (!trimmed) {
      throw new Error("MD Pro Action Replay code cannot be empty.");
    }
    const clean = trimmed.replace(/\s+/g, "");
    const match = MdParDecoder.STRICT_RE.exec(clean);
    if (!match) {
      throw new Error(
        `Invalid MD Pro Action Replay code '${rawCode}'. Expected AAAAAA:VVVV or AAAAAA:VV (6-hex address + 2/4-hex value).`,
      );
    }

    const addrHex = match[1]!;
    const valHex = match[2]!;
    const rawAddr = Number.parseInt(addrHex, 16) >>> 0;
    const size: 1 | 2 = valHex.length === 4 ? 2 : 1;
    const value = Number.parseInt(valHex, 16) & (size === 2 ? 0xffff : 0xff);
    const normalized = `${addrHex}:${valHex}`;

    if (rawAddr >= 0xff0000 && rawAddr <= 0xffffff) {
      return {
        id: makeCheatId(),
        name: name?.trim() || `MD PAR ${normalized}`,
        code: normalized,
        kind: "ram-write",
        enabled: true,
        addr: rawAddr & 0xffff,
        size,
        value,
      };
    }

    if (rawAddr < 0x400000) {
      return {
        id: makeCheatId(),
        name: name?.trim() || `MD PAR ${normalized}`,
        code: normalized,
        kind: "rom-compare-replace",
        enabled: true,
        addr: rawAddr,
        size,
        value,
      };
    }

    throw new Error(
      `Invalid MD Pro Action Replay address $${addrHex}: expected cartridge ROM ($000000-$3FFFFF) or 68k Work RAM ($FF0000-$FFFFFF).`,
    );
  }
}

/**
 * Clean-room Sega Master System / Game Gear Game Genie decoder (`XXX-XXX` 6-hex or
 * `XXX-XXX-XXX` 9-hex) matching `crates/core/runtime/src/cheat.rs::SmsGameGenieDecoder` 100%:
 * - Replacement byte: `(n[0] << 4) | n[1]`
 * - 16-bit ROM address (`$0000..=$BFFF`, all 3 16 KiB ROM slots):
 *   `((n[5] ^ 0xF) << 12) | (n[2] << 8) | (n[3] << 4) | n[4]` (rejects `>= $C000`)
 * - Optional 9-char compare byte (`GHI`): `ROR2((n[6] << 4) | n[8]) ^ 0xBA` (`n[7]` validated as hex).
 */
export class SmsGameGenieDecoder {
  static decode(rawCode: string, name?: string): CheatEntry {
    const trimmed = rawCode.trim().toUpperCase();
    if (!trimmed) {
      throw new Error("SMS/GG Game Genie code cannot be empty.");
    }
    const hex = trimmed.replace(/[-\s]+/g, "");
    if (!/^[0-9A-F]{6}$/.test(hex) && !/^[0-9A-F]{9}$/.test(hex)) {
      throw new Error(
        `Invalid SMS/GG Game Genie code '${rawCode}'. Expected XXX-XXX (6 hex) or XXX-XXX-XXX (9 hex).`,
      );
    }

    const n: number[] = [];
    for (let i = 0; i < hex.length; i++) {
      n.push(Number.parseInt(hex[i]!, 16));
    }

    const value = ((n[0]! << 4) | n[1]!) & 0xff;
    const addr = (((n[5]! ^ 0xf) << 12) | (n[2]! << 8) | (n[3]! << 4) | n[4]!) & 0xffff;
    if (addr >= 0xc000) {
      throw new Error(
        `Invalid SMS/GG Game Genie ROM address $${addr.toString(16).toUpperCase().padStart(4, "0")} (must be $0000-$BFFF).`,
      );
    }

    const formatted =
      hex.length === 6
        ? `${hex.slice(0, 3)}-${hex.slice(3, 6)}`
        : `${hex.slice(0, 3)}-${hex.slice(3, 6)}-${hex.slice(6, 9)}`;

    if (hex.length === 6) {
      return {
        id: makeCheatId(),
        name: name?.trim() || `SMS GG ${formatted}`,
        code: formatted,
        kind: "rom-compare-replace",
        enabled: true,
        addr,
        size: 1,
        value,
      };
    }

    const rawCmp = ((n[6]! << 4) | n[8]!) & 0xff;
    const rotated = ((rawCmp >>> 2) | ((rawCmp << 6) & 0xff)) & 0xff;
    const compare = (rotated ^ 0xba) & 0xff;

    return {
      id: makeCheatId(),
      name: name?.trim() || `SMS GG ${formatted}`,
      code: formatted,
      kind: "rom-compare-replace",
      enabled: true,
      addr,
      size: 1,
      value,
      compare,
    };
  }
}

/**
 * Clean-room Sega Master System / Game Gear Pro Action Replay decoder (`00AAAA-VV` / `00AAAAVV`)
 * matching `crates/core/runtime/src/cheat.rs::SmsParDecoder` 100%:
 * - Requires 8 hex digits (after stripping `-`/whitespace) with leading byte `00`.
 * - Requires 16-bit Work RAM address in `$C000..=$DFFF` -> normalized to `addr & 0x1FFF`
 *   (8 KiB Z80 Work RAM offset), `size: 1`, `kind: "ram-write"`.
 */
export class SmsParDecoder {
  static decode(rawCode: string, name?: string): CheatEntry {
    const trimmed = rawCode.trim().toUpperCase();
    if (!trimmed) {
      throw new Error("SMS/GG Pro Action Replay code cannot be empty.");
    }
    const hex = trimmed.replace(/[-\s]+/g, "");
    if (!/^[0-9A-F]{8}$/.test(hex)) {
      throw new Error(
        `Invalid SMS/GG Pro Action Replay code '${rawCode}'. Expected 8 hex digits (00AAAA-VV or 00AAAAVV).`,
      );
    }

    const prefix = Number.parseInt(hex.slice(0, 2), 16) & 0xff;
    if (prefix !== 0x00) {
      throw new Error(
        `Invalid SMS/GG Pro Action Replay prefix '0x${hex.slice(0, 2)}' (expected 00).`,
      );
    }

    const addr16 = Number.parseInt(hex.slice(2, 6), 16) & 0xffff;
    if (addr16 < 0xc000 || addr16 > 0xdfff) {
      throw new Error(
        `Invalid SMS/GG Pro Action Replay RAM address $${hex.slice(2, 6)} (must target Work RAM $C000-$DFFF).`,
      );
    }

    const value = Number.parseInt(hex.slice(6, 8), 16) & 0xff;
    const normalized = `00${hex.slice(2, 6)}-${hex.slice(6, 8)}`;

    return {
      id: makeCheatId(),
      name: name?.trim() || `SMS PAR ${normalized}`,
      code: normalized,
      kind: "ram-write",
      enabled: true,
      addr: addr16 & 0x1fff,
      size: 1,
      value,
    };
  }
}

/**
 * Returns a system-appropriate cheat syntax hint for `<wmul-cheat-panel>`.
 */
export function getCheatFormatHint(systemSlug?: SystemSlug): string {
  switch (systemSlug) {
    case "md":
      return "Supports Mega Drive Game Genie (XXXX-XXXX), Pro Action Replay (AAAAAA:VVVV or AAAAAA:VV), and Raw RAM/ROM (ADDR:VAL / ADDR:SIZE:VAL).";
    case "sms":
      return "Supports SMS/GG Game Genie (XXX-XXX or XXX-XXX-XXX), Pro Action Replay (00AAAA-VV or 00AAAAVV), and Raw RAM (ADDR:VAL / ADDR:SIZE:VAL).";
    case "pce":
      return "Supports PCE Raw RAM/ROM cheats (2000:FF, 2000:2:03E7, 2000:1:FF=01, ROM:14BC:00=03) and 8-hex AAAAAAVV.";
    case "gb":
      return "Supports GB/GBC Game Genie (XXX-XXX or XXX-XXX-XXX), GameShark (01XXYYYY), and Raw RAM (C000:FF or C000:1:FF).";
    case "gba":
      return "Supports GBA GameShark / Action Replay (02001234 000000FF) and Raw RAM (ADDR:VAL / ADDR:SIZE:VAL).";
    case "psp":
      return "Supports PSP CWCheat (_L 0x0AAAAAAA 0x000000VV) and Raw RAM (ADDR:VAL / ADDR:SIZE:VAL).";
    case "nds":
      return "Supports Action Replay DS (XXXXXXXX YYYYYYYY) and Raw RAM (ADDR:VAL / ADDR:SIZE:VAL).";
    case "psx":
      return "Supports PSX GameShark / Action Replay (80012345 03E7, 30/80/10/11/20/21/D0-D3/E0-E3/50) and Raw RAM (ADDR:VAL / ADDR:SIZE:VAL).";
    case "pc88":
      return "Supports Raw RAM cheats (ADDR:VAL or ADDR:SIZE:VAL, e.g. C000:FF) across PC-8801 Main RAM.";
    case "x68k":
      return "Supports X68000 (24-bit $000000–$BFFFFF) & X68030 (32-bit $01000000+) Raw RAM/ROM cheats (001000:FF, 001000:2:03E7, 01000000:4:DEADBEEF, ROM:FF0000:4E=71).";
    case "pc98":
      return "Supports Raw RAM cheats (ADDR:VAL or ADDR:SIZE:VAL, e.g. 00100:FF or 00100:2:03E7) across PC-9801 / PC-9821 Conventional & Extended RAM.";
    case "n64":
      return "Supports N64 GameShark / Pro Action Replay (80/81/A0/A1/D0/D1/D2/D3/50, e.g. 8033B21E 0008, 8133B21E 03E7) and Raw RDRAM (ADDR:VAL / ADDR:SIZE:VAL).";
    case "dc":
      return "Supports Dreamcast CodeBreaker / Action Replay (00/01/02/03/04/0C/0D/0E, e.g. 01012340 000003E7, 02012340 12345678) and Raw 16 MiB Main RAM (ADDR:VAL / ADDR:SIZE:VAL).";
    case "saturn":
      return "Supports Saturn Action Replay (160XXXXX VVVV 16-bit, 360XXXXX 00VV 8-bit, D0/D1 conditionals) and Raw 2 MiB Work RAM (ADDR:VAL / ADDR:SIZE:VAL).";
    case "32x":
      return "Supports Sega 32X / Mega Drive Pro Action Replay (AAAAAA:VVVV / AAAAAA:VV), Game Genie (XXXX-XXXX), and Raw 68k/SH-2 RAM (ADDR:VAL / ADDR:SIZE:VAL).";
    case "neogeo":
      return "Supports Neo Geo 68k WRAM ($100000–$10FFFF / $0000–$FFFF) & Z80 RAM ($F800–$FFFF) cheats: ADDR:VAL, ADDR=VAL, ADDR-VAL, ADDR:VAL:CMP, ADDR:SIZE:VAL[=CMP], Z80:ADDR:VAL[=CMP], 1:ADDR:SIZE:VAL, 8-hex AAAAAAVV, and ROM:ADDR:VAL[=CMP].";
    case "cps":
      return "Supports CPS-1 / CPS-2 68k WRAM ($FF0000–$FFFFFF / $0000–$FFFF) & Z80 RAM ($D000–$D7FF / $C000–$CFFF / $F000–$FFFF) cheats: ADDR:VAL, ADDR=VAL, ADDR-VAL, ADDR:VAL:CMP, ADDR:SIZE:VAL[=CMP], Z80:ADDR:VAL[=CMP], 1:ADDR:SIZE:VAL, 8-hex AAAAAAVV, and ROM:ADDR:VAL[=CMP].";
    case "ws":
      return "Supports WonderSwan / Color Internal RAM ($0000–$FFFF, 16 KiB Mono / 64 KiB Color) & Cart SRAM ($10000–$1FFFF / SRAM:ADDR) Raw cheats: ADDR:VAL, ADDR=VAL, ADDR-VAL, ADDR:VAL:CMP, ADDR:SIZE:VAL[=CMP], SRAM:ADDR:VAL[=CMP], 1:ADDR:SIZE:VAL, and ROM:ADDR:VAL[=CMP].";
    case "ngp":
      return "Supports Neo Geo Pocket TLCS-900H Main RAM ($004000–$006FFF / $0000–$2FFF) & Z80 Shared Sound RAM ($007000–$007FFF / Z80:0000–0FFF) Raw cheats: ADDR:VAL, ADDR=VAL, ADDR-VAL, ADDR:VAL:CMP, ADDR:SIZE:VAL[=CMP], Z80:ADDR:VAL[=CMP], 1:ADDR:SIZE:VAL, and ROM:ADDR:VAL[=CMP].";
    case "vb":
      return "Supports Virtual Boy V810 Work RAM ($05000000–$0500FFFF / $0000–$FFFF) & Cart SRAM ($06000000–$0600FFFF / SRAM:ADDR) Raw cheats: ADDR:VAL, ADDR=VAL, ADDR-VAL, ADDR:VAL:CMP, ADDR:SIZE:VAL[=CMP], SRAM:ADDR:VAL[=CMP], 1:ADDR:SIZE:VAL, and ROM:ADDR:VAL[=CMP].";
    case "dos":
      return "Supports MS-DOS Linear Physical Raw RAM cheats ($00000000–$03FFFFFF, up to 64 MiB): ADDR:VAL, ADDR=VAL, ADDR-VAL, ADDR:VAL:CMP, ADDR:SIZE:VAL[=CMP], RAM:ADDR:VAL[=CMP], 0:ADDR:SIZE:VAL[=CMP], and 8-hex AAAAAAVV.";
    case "fmtowns":
      return "Supports FM Towns 386DX Linear Physical Raw RAM cheats ($00000000–$01FFFFFF, up to 32 MiB): ADDR:VAL, ADDR=VAL, ADDR-VAL, ADDR:VAL:CMP, ADDR:SIZE:VAL[=CMP], RAM:ADDR:VAL[=CMP], 0:ADDR:SIZE:VAL[=CMP], and 8-hex AAAAAAVV.";
    case "mcd":
      return "Supports Mega-CD Action Replay (10/00/30 bus, 11/01/31 PRG, 12/02/32 Word, D0–D3/E0–E1 conditionals), PAR (AAAAAA:VVVV / AAAAAA:VV), and Raw RAM across Main 68k WRAM (MAIN:/WRAM: $FF0000–$FFFFFF), Sub 68k PRG-RAM (PRG: $000000–$07FFFF), and Shared Word RAM (WORD: $200000–$23FFFF / $080000–$0DFFFF).";
    case "c64":
      return "Supports Commodore 64 Raw RAM ($0000–$FFFF): POKE <dec_addr>,<dec_val> (e.g. POKE 53280,0), Action Replay (AAAAVV / AAAA:VV), RAM:AAAA:VV, 0:AAAA:SIZE:VV[=CMP], AAAA=VV, AAAA-VV, and AAAA:VV:CMP.";
    case "amiga":
      return "Supports Amiga 24-bit Action Replay (AAAAAA:VVVV / AAAAAA:VV) and multi-region Raw RAM across Chip RAM (CHIP:/0: $000000–$1FFFFF), Fast RAM (FAST:/1: $200000–$9FFFFF), and Slow RAM (SLOW:/2: $C00000–$D7FFFF): ADDR:VAL[=CMP], ADDR:SIZE:VAL[=CMP], ADDR=VAL, ADDR-VAL.";
    case "coleco":
      return "Supports ColecoVision Base 1 KiB Work RAM ($6000–$7FFF) & Super Game Module 32 KiB RAM ($0000–$7FFF) on region 0: AAAAVV, AAAAAAVV, RAM:/SGM:/0:ADDR:SIZE:VAL[=CMP], ADDR:VAL[=CMP], ADDR=VAL, ADDR-VAL, ADDR:VAL:CMP, and CoW MegaCart ROM:ADDR:VAL[=CMP].";
    case "atari":
      return "Supports Atari 2600 RIOT RAM (4-hex AAVV / RIOT: $0080–$00FF), Atari 7800 4 KiB Work RAM ($0000–$2FFF including $2800–$2FFF mirror, region 0), Cart EXRAM / Superchip (CART:/EXRAM:/1: $4000–$7FFF or 0000–3FFF), AAAAVV, AAAAAAVV, Raw RAM, and CoW ROM:ADDR:VAL[=CMP].";
    case "lynx":
      return "Supports Atari Lynx 64 KiB unified Main RAM ($0000–$FFFF, region 0): 6-hex AAAAVV, 8-hex AAAAAAVV, RAM:/0:ADDR:SIZE:VAL[=CMP], ADDR:VAL[=CMP], ADDR=VAL, ADDR-VAL, ADDR:VAL:CMP, and CoW Cartridge ROM:ADDR:VAL[=CMP].";
    default:
      return "Supports Raw (0000:FF), DC CodeBreaker/AR (00/01/02/03/04/0C-0E), N64 GameShark/PAR (80/81/A0/A1/D0-D3/50), MD Game Genie (XXXX-XXXX), MD PAR (FF0000:0099), SMS/GG Game Genie & PAR (00C000-FF), PSX GameShark, GBA GameShark/AR, GB/GBC Game Genie & GameShark, PSP CWCheat, ARDS, Pro Action Replay, and NES Game Genie.";
  }
}

/**
 * Returns a system-appropriate cheat input placeholder for `<wmul-cheat-panel>`.
 */
export function getCheatPlaceholder(systemSlug?: SystemSlug): string {
  switch (systemSlug) {
    case "md":
      return "Code (e.g. REBT-A6XJ, FF1234:0099, 001234:4E71, 0010:99)";
    case "sms":
      return "Code (e.g. 001-50F, 001-50F-E6A, 00C010-99, 0010:99)";
    case "pce":
      return "Code (e.g. 2000:FF, 2000:2:03E7, 0010:99)";
    case "gb":
      return "Code (e.g. C000:FF, 001-50F, 001-50F-E6A, 01FF50C0)";
    case "gba":
      return "Code (e.g. 02001234 000000FF, 02000010:2:1234)";
    case "psp":
      return "Code (e.g. _L 0x00000000 0x000000FF, 0000:80)";
    case "nds":
      return "Code (e.g. 02001234 000003E7, 0000:80)";
    case "psx":
      return "Code (e.g. 80012340 03E7, 30012345 0063, 0000:80)";
    case "pc88":
      return "Code (e.g. C000:FF, C000:2:1234)";
    case "x68k":
      return "Code (e.g. 001000:FF, 001000:2:03E7, 01000000:4:12345678, ROM:FF0000:4E=71)";
    case "pc98":
      return "Code (e.g. 00100:FF, 00100:2:03E7, 001000:4:0000FFFF)";
    case "n64":
      return "Code (e.g. 8033B21E 0008, 8133B21E 03E7, D033B21E 0000, 0010:FF)";
    case "dc":
      return "Code (e.g. 00012340 00000063, 01012340 000003E7, 02012340 12345678, 001000:FF)";
    case "saturn":
      return "Code (e.g. 16012340 03E7, 36012345 0063, 06012340:2:03E7, 001000:FF)";
    case "32x":
      return "Code (e.g. FF1234:0099, REBT-A6XJ, 0010:99)";
    case "neogeo":
      return "Code (e.g. 100100:99, 100100=99, 100100:99:01, Z80:F810:55, 10010099)";
    case "cps":
      return "Code (e.g. FF0100:99, FF0100=99, FF0100:03E7:0001, Z80:D010:55, FF010099)";
    case "ws":
      return "Code (e.g. 0100:99, 0100=99, 0100:2:03E7, SRAM:0010:FF, ROM:000100:90)";
    case "ngp":
      return "Code (e.g. 004100:99, 0100=99, 004100:2:03E7, Z80:0010:55, ROM:000100:00)";
    case "vb":
      return "Code (e.g. 05000100:99, 0100=99, 05000100:4:000003E7, SRAM:0010:FF)";
    case "dos":
      return "Code (e.g. 00100:FF, RAM:00100:2:03E7, 00100000:4:0000FFFF, 00100=99)";
    case "fmtowns":
      return "Code (e.g. 00010000:FF, RAM:00010000:2:03E7, 00010000:4:0000FFFF, 00100=99)";
    case "mcd":
      return "Code (e.g. FF1234:0099, 006010:4E71, 10FF0020 03E7, PRG:001000:FF, WORD:000100:2:03E7)";
    case "c64":
      return "Code (e.g. POKE 53280,0, 0400:41, 0810FF, RAM:C000:FF, 0:0400:2:03E7)";
    case "amiga":
      return "Code (e.g. 001000:0099, 200100:4E71, C00100:FF, CHIP:001000:2:03E7, FAST:000100:FF)";
    case "coleco":
      return "Code (e.g. 7020:09, 702009, SGM:2040:16:03E7=0005, ROM:8123:00=3D)";
    case "atari":
      return "Code (e.g. A409, RIOT:01A4:05, 182003, EXRAM:0100:16:1234=0001, ROM:F012:EA=C6)";
    case "lynx":
      return "Code (e.g. 020009, RAM:0300:16:1388=0064, 0:0400:8:EA=CE, ROM:010200:EA=CE)";
    default:
      return "Code (e.g. 0000:80, REBT-A6XJ, 00C010-99, 80012340 03E7, 02001234 000000FF, SXIOPO)";
  }
}

/**
 * Parses a user cheat code into a structured CheatEntry:
 * - Raw RAM: `ADDR:VAL` (1-byte) or `ADDR:SIZE:VAL` (hex addr, size 1|2|4, hex val)
 * - GB / GBC Game Genie: `XXX-XXX` (6 hex) or `XXX-XXX-XXX` (9 hex) ROM compare-and-replace
 * - GB / GBC GameShark: `01XXYYYY` (and `80-8F` SRAM `$A000-$BFFF`, `90-97` CGB WRAM bank prefixes, little-endian RAM addr)
 * - GBA GameShark / Action Replay v1/v3 (when `systemSlug === "gba"`): `XXXXXXXX YYYYYYYY`
 *   (types `0`/`1`/`2`=8/16/32-bit RAM write, `4`=slide, `6`=16-bit ROM patch, `7`/`8`/`9`/`A`/`D`=conditionals + `D0`/`D2` terminators, `E`=multi-byte patch)
 * - PSP CWCheat: `_L 0x0AAAAAAA 0x000000VV` (8-bit), `_L 0x1AAAAAAA 0x0000VVVV` (16-bit), `_L 0x2AAAAAAA 0xVVVVVVVV` (32-bit)
 * - Action Replay DS (ARDS): `XXXXXXXX YYYYYYYY` (16 hex digits)
 * - NES Game Genie: 6 or 8 letters from `APZLGITYEOXUKSVN` (ROM compare-and-replace)
 * - Pro Action Replay: 8 hex digits `AAAAAAVV` or `AAAAAA:VV`
 */
export function parseCheatCode(
  rawCode: string,
  name?: string,
  systemSlug?: SystemSlug,
): CheatEntry {
  const trimmedUpper = rawCode.trim().toUpperCase();
  if (!trimmedUpper) {
    throw new Error("Cheat code cannot be empty");
  }

  // SNK Neo Geo & Capcom CPS-1 / CPS-2 explicit mode (1:1 parity with Rust NeoGeoCheatDecoder & CpsCheatDecoder)
  if (systemSlug === "neogeo") {
    return NeoGeoCheatDecoder.decode(rawCode, name);
  }
  if (systemSlug === "cps") {
    return CpsCheatDecoder.decode(rawCode, name);
  }
  // Phase 18 Handheld explicit modes (WonderSwan / Neo Geo Pocket / Virtual Boy Raw RAM decoders)
  if (systemSlug === "ws") {
    return WsCheatDecoder.decode(rawCode, name);
  }
  if (systemSlug === "ngp") {
    return NgpCheatDecoder.decode(rawCode, name);
  }
  if (systemSlug === "vb") {
    return VbCheatDecoder.decode(rawCode, name);
  }
  // Phase 19 explicit modes (MS-DOS, FM Towns, Sega Mega-CD)
  if (systemSlug === "dos") {
    return DosCheatDecoder.decode(rawCode, name);
  }
  if (systemSlug === "fmtowns") {
    return FmTownsCheatDecoder.decode(rawCode, name);
  }
  if (systemSlug === "mcd") {
    return McdCheatDecoder.decode(rawCode, name);
  }
  // Phase 20 explicit modes (Commodore 64, Commodore Amiga 500/1200)
  if (systemSlug === "c64") {
    return C64CheatDecoder.decode(rawCode, name);
  }
  if (systemSlug === "amiga") {
    return AmigaCheatDecoder.decode(rawCode, name);
  }
  // Phase 21 explicit modes (ColecoVision, Atari 2600/7800, Atari Lynx)
  if (systemSlug === "coleco") {
    return ColecoCheatDecoder.decode(rawCode, name);
  }
  if (systemSlug === "atari") {
    return AtariCheatDecoder.decode(rawCode, name);
  }
  if (systemSlug === "lynx") {
    return LynxCheatDecoder.decode(rawCode, name);
  }

  // PSP CWCheat format: `_L 0x0AAAAAAA 0x000000VV` (type 0=8-bit, 1=16-bit, 2=32-bit RAM write)
  const cwMatch = /^(?:_L\s+)?0X([0-9A-F]{8})\s+0X([0-9A-F]{8})$/.exec(trimmedUpper);
  if (cwMatch) {
    const cmdWord = Number.parseInt(cwMatch[1]!, 16) >>> 0;
    const valWord = Number.parseInt(cwMatch[2]!, 16) >>> 0;
    const op = (cmdWord >>> 28) & 0xf;
    const addr = cmdWord & 0x0fffffff;
    if (op === 0 || op === 1 || op === 2) {
      const size: 1 | 2 | 4 = op === 0 ? 1 : op === 1 ? 2 : 4;
      const mask = size === 4 ? 0xffffffff : size === 2 ? 0xffff : 0xff;
      const normalized = `_L 0x${cwMatch[1]!} 0x${cwMatch[2]!}`;
      return {
        id: makeCheatId(),
        name: name?.trim() || `CWCheat 0x${addr.toString(16).toUpperCase().padStart(7, "0")}`,
        code: normalized,
        kind: "ram-write",
        enabled: true,
        addr: addr >>> 0,
        size,
        value: (valWord & mask) >>> 0,
      };
    }
  }

  // GBA GameShark / Action Replay v1/v3 (8-hex + 8-hex single-line or multi-line pairs)
  if (systemSlug === "gba" && tokenizeGbaHexPairs(trimmedUpper) !== null) {
    return parseGbaCheatCode(trimmedUpper, name);
  }

  const cleaned = trimmedUpper.replace(/\s+/g, "");

  // Mega Drive / Sega 32X explicit PAR routing (strict 6-hex + ':'|'-' + 2|4-hex without '=' takes priority over generic ADDR:VAL)
  if (
    (systemSlug === "md" || systemSlug === "32x") &&
    !cleaned.includes("=") &&
    MdParDecoder.STRICT_RE.test(cleaned)
  ) {
    return MdParDecoder.decode(rawCode, name);
  }

  // Raw format: ADDR:VAL, ADDR:SIZE:VAL, REGION:ADDR:SIZE:VAL, or ROM:ADDR:VAL (optional =COMP suffix, $/0x prefix)
  const eqIdx = cleaned.indexOf("=");
  const rawMain = eqIdx >= 0 ? cleaned.slice(0, eqIdx) : cleaned;
  const rawCmp = eqIdx >= 0 ? cleaned.slice(eqIdx + 1) : undefined;
  const parts = rawMain.split(":");
  const stripHexPrefix = (tok: string): string => tok.replace(/^(?:\$|0X)/, "");
  const parseRawWidth = (tok: string): 1 | 2 | 4 | null => {
    if (tok === "1" || tok === "8" || tok === "U8") return 1;
    if (tok === "2" || tok === "16" || tok === "U16") return 2;
    if (tok === "4" || tok === "32" || tok === "U32") return 4;
    return null;
  };
  let compareVal: number | undefined;
  if (rawCmp !== undefined) {
    const cmpHex = stripHexPrefix(rawCmp);
    if (!/^[0-9A-F]{1,8}$/.test(cmpHex)) {
      throw new Error(`Invalid raw cheat compare value '${rawCmp}'.`);
    }
    compareVal = Number.parseInt(cmpHex, 16) >>> 0;
  }

  if (parts.length === 3 && parts[0] === "ROM") {
    const addrHex = stripHexPrefix(parts[1]!);
    const valHex = stripHexPrefix(parts[2]!);
    if (!/^[0-9A-F]{1,8}$/.test(addrHex) || !/^[0-9A-F]{1,2}$/.test(valHex)) {
      throw new Error("Invalid raw ROM cheat syntax. Expected ROM:HEX_ADDR:HEX_BYTE[=CMP]");
    }
    const addr = Number.parseInt(addrHex, 16) >>> 0;
    const value = Number.parseInt(valHex, 16) & 0xff;
    if (compareVal !== undefined && compareVal > 0xff) {
      throw new Error("Raw ROM cheat compare value must fit in 8 bits (00..FF)");
    }
    return {
      id: makeCheatId(),
      name: name?.trim() || `ROM $${addr.toString(16).toUpperCase().padStart(4, "0")}`,
      code:
        compareVal !== undefined
          ? `ROM:${addrHex}:${valHex}=${stripHexPrefix(rawCmp!)}`
          : `ROM:${addrHex}:${valHex}`,
      kind: "rom-compare-replace",
      enabled: true,
      addr,
      size: 1,
      value,
      ...(compareVal !== undefined ? { compare: compareVal & 0xff } : {}),
    };
  }

  if (parts.length === 4 && parts[0] === "ROM") {
    const addrHex = stripHexPrefix(parts[1]!);
    const sizeNum = parseRawWidth(parts[2]!);
    const valHex = stripHexPrefix(parts[3]!);
    if (sizeNum !== 1) {
      throw new Error(
        `Invalid raw ROM cheat width '${parts[2]!}': ROM compare-replace patches are strictly 8-bit (use 1, 8, or U8).`,
      );
    }
    if (!/^[0-9A-F]{1,8}$/.test(addrHex) || !/^[0-9A-F]{1,2}$/.test(valHex)) {
      throw new Error(
        "Invalid raw ROM cheat syntax. Expected ROM:HEX_ADDR:8:HEX_BYTE[=CMP]",
      );
    }
    const addr = Number.parseInt(addrHex, 16) >>> 0;
    const value = Number.parseInt(valHex, 16) & 0xff;
    if (compareVal !== undefined && compareVal > 0xff) {
      throw new Error("Raw ROM cheat compare value must fit in 8 bits (00..FF)");
    }
    return {
      id: makeCheatId(),
      name: name?.trim() || `ROM $${addr.toString(16).toUpperCase().padStart(6, "0")}`,
      code:
        compareVal !== undefined
          ? `ROM:${addrHex}:${parts[2]!}:${valHex}=${stripHexPrefix(rawCmp!)}`
          : `ROM:${addrHex}:${parts[2]!}:${valHex}`,
      kind: "rom-compare-replace",
      enabled: true,
      addr,
      size: 1,
      value,
      ...(compareVal !== undefined ? { compare: compareVal & 0xff } : {}),
    };
  }

  if (parts.length === 4) {
    const regHex = stripHexPrefix(parts[0]!);
    const addrHex = stripHexPrefix(parts[1]!);
    const sizeNum = parseRawWidth(parts[2]!);
    const valHex = stripHexPrefix(parts[3]!);
    if (
      !/^[0-9A-F]{1,2}$/.test(regHex) ||
      !/^[0-9A-F]{1,8}$/.test(addrHex) ||
      !/^[0-9A-F]{1,8}$/.test(valHex) ||
      sizeNum === null
    ) {
      throw new Error("Invalid raw cheat syntax. Expected REGION:HEX_ADDR:SIZE(1|2|4|8|16|32):HEX_VAL");
    }
    const regionId = Number.parseInt(regHex, 16) & 0xff;
    const addr = Number.parseInt(addrHex, 16) >>> 0;
    const value = Number.parseInt(valHex, 16) >>> 0;
    return {
      id: makeCheatId(),
      name: name?.trim() || `RAM[${regionId}] $${addr.toString(16).toUpperCase().padStart(4, "0")}`,
      code:
        compareVal !== undefined
          ? `${regHex}:${addrHex}:${parts[2]!}:${valHex}=${stripHexPrefix(rawCmp!)}`
          : `${regHex}:${addrHex}:${parts[2]!}:${valHex}`,
      kind: "ram-write",
      enabled: true,
      addr,
      size: sizeNum,
      value,
      bank: regionId,
      ...(compareVal !== undefined ? { compare: compareVal } : {}),
    };
  }

  if (parts.length === 3) {
    const addrHex = stripHexPrefix(parts[0]!);
    const valHex = stripHexPrefix(parts[2]!);
    const sizeNum = parseRawWidth(parts[1]!);
    if (
      !/^[0-9A-F]{1,8}$/.test(addrHex) ||
      !/^[0-9A-F]{1,8}$/.test(valHex) ||
      sizeNum === null
    ) {
      throw new Error("Invalid raw cheat syntax. Expected HEX_ADDR:SIZE(1|2|4|8|16|32):HEX_VAL");
    }
    const addr = Number.parseInt(addrHex, 16);
    const value = Number.parseInt(valHex, 16);
    return {
      id: makeCheatId(),
      name: name?.trim() || `RAM $${addr.toString(16).toUpperCase().padStart(4, "0")}`,
      code:
        compareVal !== undefined
          ? `${addrHex}:${parts[1]!}:${valHex}=${stripHexPrefix(rawCmp!)}`
          : `${addrHex}:${parts[1]!}:${valHex}`,
      kind: "ram-write",
      enabled: true,
      addr: addr >>> 0,
      size: sizeNum,
      value: value >>> 0,
      ...(compareVal !== undefined ? { compare: compareVal } : {}),
    };
  }

  if (parts.length === 2) {
    const addrHex = stripHexPrefix(parts[0]!);
    const valHex = stripHexPrefix(parts[1]!);
    if (/^[0-9A-F]{1,8}$/.test(addrHex) && /^[0-9A-F]{1,8}$/.test(valHex)) {
      const addr = Number.parseInt(addrHex, 16);
      const value = Number.parseInt(valHex, 16);
      return {
        id: makeCheatId(),
        name: name?.trim() || `RAM $${addr.toString(16).toUpperCase().padStart(4, "0")}`,
        code:
          compareVal !== undefined
            ? `${addrHex}:${valHex}=${stripHexPrefix(rawCmp!)}`
            : `${addrHex}:${valHex}`,
        kind: "ram-write",
        enabled: true,
        addr: addr >>> 0,
        size: value > 0xffff ? 4 : value > 0xff ? 2 : 1,
        value: value >>> 0,
        ...(compareVal !== undefined ? { compare: compareVal } : {}),
      };
    }
  }

  // X68000 / X68030 explicit mode: 24-bit (68000) & 32-bit (68030) Raw RAM/ROM cheats
  if (systemSlug === "x68k") {
    throw new Error(
      `Unrecognized X68000/X68030 cheat '${rawCode}'. Use 24-bit (68000) or 32-bit (68030) Raw RAM/ROM format (e.g. 001000:FF, 001000:2:03E7, 01000000:4:DEADBEEF, ROM:FF0000:4E=71).`,
    );
  }

  // PC-9801 / PC-9821 explicit mode: 20-bit Conventional & Extended Raw RAM cheats
  if (systemSlug === "pc98") {
    throw new Error(
      `Unrecognized PC-9801/PC-9821 cheat '${rawCode}'. Use 20-bit Conventional or Extended Raw RAM format (e.g. 00100:FF, 00100:2:03E7, 001000:4:0000FFFF).`,
    );
  }

  // PCE explicit mode: Raw RAM/ROM colon syntax (above) + 8-hex non-hyphenated AAAAAAVV (matching Rust wasmulator-runtime)
  if (systemSlug === "pce") {
    if (rawCmp === undefined && /^[0-9A-F]{8}$/.test(cleaned)) {
      const addr = Number.parseInt(cleaned.slice(0, 6), 16) >>> 0;
      const value = Number.parseInt(cleaned.slice(6, 8), 16) & 0xff;
      return {
        id: makeCheatId(),
        name: name?.trim() || `PCE $${addr.toString(16).toUpperCase().padStart(6, "0")}`,
        code: cleaned,
        kind: "ram-write",
        enabled: true,
        addr,
        size: 1,
        value,
      };
    }
    throw new Error(
      `Unrecognized PCE cheat '${rawCode}'. Use Raw RAM/ROM format (2000:FF, 2000:2:03E7, ROM:14BC:00=03) or 8-hex AAAAAAVV.`,
    );
  }

  // GB / GBC explicit mode: prioritize GB Game Genie (6/9 hex) and GB/GBC GameShark (8 hex)
  if (systemSlug === "gb") {
    const gbHex = cleaned.replace(/-/g, "");
    if (/^[0-9A-F]{6}$/.test(gbHex) || /^[0-9A-F]{9}$/.test(gbHex)) {
      return parseGbGameGenieCode(cleaned, name);
    }
    if (/^[0-9A-F]{8}$/.test(gbHex)) {
      return parseGbGameSharkCode(gbHex, name);
    }
    throw new Error(
      `Unrecognized GB/GBC cheat '${rawCode}'. Use Raw (C000:FF or C000:1:FF), Game Genie (XXX-XXX / XXX-XXX-XXX), or GameShark (01XXYYYY).`,
    );
  }

  // PSX explicit mode: route non-raw syntax to PsxGameSharkDecoder (matches Rust 100%)
  if (systemSlug === "psx") {
    return PsxGameSharkDecoder.decode(rawCode, name);
  }

  // N64 explicit mode: route non-raw syntax to N64GameSharkDecoder (80/81/A0/A1/D0/D1/D2/D3/50)
  if (systemSlug === "n64") {
    return N64GameSharkDecoder.decode(rawCode, name);
  }

  // Dreamcast explicit mode: route non-raw syntax to DcCodeBreakerDecoder (00/01/02/03/04/0C/0D/0E)
  if (systemSlug === "dc") {
    return DcCodeBreakerDecoder.decode(rawCode, name);
  }

  // Sega Saturn explicit mode: route non-raw Action Replay codes (`160XXXXX VVVV`, `360XXXXX 00VV`, `060XXXXX VVVV`)
  if (systemSlug === "saturn") {
    return SaturnActionReplayDecoder.decode(rawCode, name);
  }

  // Mega Drive & Sega 32X explicit mode: non-raw codes route to MdGameGenieDecoder (matching Rust 100%)
  if (systemSlug === "md" || systemSlug === "32x") {
    return MdGameGenieDecoder.decode(rawCode, name);
  }

  // SMS / Game Gear explicit mode: 6/9 hex -> SmsGameGenieDecoder, 8 hex -> SmsParDecoder (matching Rust 100%)
  if (systemSlug === "sms") {
    const smsHex = cleaned.replace(/-/g, "");
    if (/^[0-9A-F]{6}$/.test(smsHex) || /^[0-9A-F]{9}$/.test(smsHex)) {
      return SmsGameGenieDecoder.decode(rawCode, name);
    }
    if (/^[0-9A-F]{8}$/.test(smsHex)) {
      return SmsParDecoder.decode(rawCode, name);
    }
    throw new Error(
      `Unrecognized SMS/GG cheat '${rawCode}'. Use Raw (0010:99), Game Genie (XXX-XXX / XXX-XXX-XXX), or Pro Action Replay (00AAAA-VV / 00AAAAVV).`,
    );
  }

  // Unambiguous GB / GBC Game Genie formats in generic mode: XXX-XXX, XXX-XXX-XXX, or 9 hex digits
  if (
    /^[0-9A-F]{3}-[0-9A-F]{3}$/.test(cleaned) ||
    /^[0-9A-F]{3}-[0-9A-F]{3}-[0-9A-F]{3}$/.test(cleaned) ||
    /^[0-9A-F]{9}$/.test(cleaned)
  ) {
    return parseGbGameGenieCode(cleaned, name);
  }

  // 16-hex Action Replay DS (ARDS): XXXXXXXX YYYYYYYY (types 0=32-bit, 1=16-bit, 2=8-bit RAM write)
  if (/^[0-9A-F]{16}$/.test(cleaned)) {
    const cmdWord = Number.parseInt(cleaned.slice(0, 8), 16) >>> 0;
    const valWord = Number.parseInt(cleaned.slice(8, 16), 16) >>> 0;
    const op = (cmdWord >>> 28) & 0xf;
    const addr = cmdWord & 0x0fffffff;
    if (op === 0 || op === 1 || op === 2) {
      const size: 1 | 2 | 4 = op === 0 ? 4 : op === 1 ? 2 : 1;
      const mask = size === 4 ? 0xffffffff : size === 2 ? 0xffff : 0xff;
      return {
        id: makeCheatId(),
        name: name?.trim() || `ARDS ${cleaned.slice(0, 8)} ${cleaned.slice(8, 16)}`,
        code: `${cleaned.slice(0, 8)} ${cleaned.slice(8, 16)}`,
        kind: "ram-write",
        enabled: true,
        addr: addr >>> 0,
        size,
        value: (valWord & mask) >>> 0,
      };
    }
  }

  // 8-hex code: detect GB/GBC GameShark (`01XXYYYY` targeting RAM $8000-$FFFF) when not explicitly NES/SNES,
  // otherwise decode as Pro Action Replay (`AAAAAAVV`).
  if (/^[0-9A-F]{8}$/.test(cleaned)) {
    if (
      systemSlug === undefined &&
      cleaned.startsWith("01") &&
      Number.parseInt(cleaned.slice(6, 8), 16) >= 0x80
    ) {
      return parseGbGameSharkCode(cleaned, name);
    }
    const addr = Number.parseInt(cleaned.slice(0, 6), 16);
    const value = Number.parseInt(cleaned.slice(6, 8), 16);
    return {
      id: makeCheatId(),
      name: name?.trim() || `PAR ${cleaned}`,
      code: cleaned,
      kind: "ram-write",
      enabled: true,
      addr: addr >>> 0,
      size: 1,
      value: value & 0xff,
    };
  }

  // 6-hex dashless GB Game Genie (only when it contains hex chars outside the NES GG alphabet)
  if (/^[0-9A-F]{6}$/.test(cleaned) && !isAllNesGameGenieChars(cleaned)) {
    return parseGbGameGenieCode(cleaned, name);
  }

  // NES Game Genie (6 or 8 letters)
  const ggClean = cleaned.replace(/-/g, "");
  if (ggClean.length === 6 || ggClean.length === 8) {
    const n: number[] = [];
    for (let i = 0; i < ggClean.length; i++) {
      n.push(decodeNesGameGenieNibble(ggClean[i]!));
    }
    const addr =
      0x8000 |
      ((n[3]! & 7) << 12) |
      ((n[5]! & 7) << 8) |
      ((n[4]! & 8) << 8) |
      ((n[2]! & 7) << 4) |
      ((n[1]! & 8) << 4) |
      (n[4]! & 7) |
      (n[3]! & 8);

    if (ggClean.length === 6) {
      const value = ((n[1]! & 7) << 4) | ((n[0]! & 8) << 4) | (n[0]! & 7) | (n[5]! & 8);
      return {
        id: makeCheatId(),
        name: name?.trim() || `GG ${ggClean}`,
        code: ggClean,
        kind: "rom-compare-replace",
        enabled: true,
        addr,
        size: 1,
        value: value & 0xff,
      };
    }

    const value = ((n[1]! & 7) << 4) | ((n[0]! & 8) << 4) | (n[0]! & 7) | (n[7]! & 8);
    const compare = ((n[7]! & 7) << 4) | ((n[6]! & 8) << 4) | (n[6]! & 7) | (n[5]! & 8);
    return {
      id: makeCheatId(),
      name: name?.trim() || `GG ${ggClean}`,
      code: ggClean,
      kind: "rom-compare-replace",
      enabled: true,
      addr,
      size: 1,
      value: value & 0xff,
      compare: compare & 0xff,
    };
  }

  throw new Error(
    `Unrecognized cheat code '${rawCode}'. Use ADDR:VAL, ADDR:SIZE:VAL, GBA GameShark/AR (XXXXXXXX YYYYYYYY), GB Game Genie (XXX-XXX / XXX-XXX-XXX), GB GameShark (01XXYYYY), PSP CWCheat (_L 0x0AAAAAAA 0x000000VV), 16-hex ARDS, 8-hex PAR, or 6/8-char NES Game Genie.`,
  );
}

/**
 * Non-throwing validation wrapper returning either the parsed `CheatEntry` or a user-facing error.
 */
export function validateCheatCode(
  rawCode: string,
  systemSlug?: SystemSlug,
): { readonly ok: boolean; readonly entry?: CheatEntry; readonly error?: string } {
  try {
    const entry = parseCheatCode(rawCode, undefined, systemSlug);
    return { ok: true, entry };
  } catch (err) {
    return {
      ok: false,
      error: err instanceof Error ? err.message : String(err),
    };
  }
}

/**
 * Interactive RAM value searcher (exact, changed, unchanged, increased, decreased, lt, gt).
 */
export class RamSearcher {
  private candidates: number[] | null = null;
  private prevSnapshot: Uint8Array | null = null;

  reset(): void {
    this.candidates = null;
    this.prevSnapshot = null;
  }

  get candidateCount(): number {
    return this.candidates ? this.candidates.length : 0;
  }

  search(ram: Uint8Array, op: RamSearchOp, targetValue = 0, limit = 64): RamSearchHit[] {
    const nextCandidates: number[] = [];
    const hits: RamSearchHit[] = [];

    if (this.candidates === null || this.prevSnapshot === null || this.prevSnapshot.length !== ram.length) {
      // Initial pass
      for (let addr = 0; addr < ram.length; addr++) {
        const cur = ram[addr]!;
        let match = false;
        switch (op) {
          case "exact":
            match = cur === (targetValue & 0xff);
            break;
          case "lt":
            match = cur < (targetValue & 0xff);
            break;
          case "gt":
            match = cur > (targetValue & 0xff);
            break;
          default:
            // Snapshot-based relative filters establish baseline on first call
            match = true;
            break;
        }
        if (match) {
          nextCandidates.push(addr);
          if (hits.length < limit) {
            hits.push({ addr, value: cur, previous: cur });
          }
        }
      }
    } else {
      for (const addr of this.candidates) {
        const cur = ram[addr] ?? 0;
        const prev = this.prevSnapshot[addr] ?? 0;
        let match = false;
        switch (op) {
          case "exact":
            match = cur === (targetValue & 0xff);
            break;
          case "changed":
            match = cur !== prev;
            break;
          case "unchanged":
            match = cur === prev;
            break;
          case "increased":
            match = cur > prev;
            break;
          case "decreased":
            match = cur < prev;
            break;
          case "lt":
            match = cur < (targetValue & 0xff);
            break;
          case "gt":
            match = cur > (targetValue & 0xff);
            break;
        }
        if (match) {
          nextCandidates.push(addr);
          if (hits.length < limit) {
            hits.push({ addr, value: cur, previous: prev });
          }
        }
      }
    }

    this.candidates = nextCandidates;
    this.prevSnapshot = new Uint8Array(ram);
    return hits;
  }
}

export const N64_RDRAM_MASK = 0x007fffff; // 8 MiB Expansion Pak RDRAM address mask

export type N64GameSharkCondOp = "eq" | "ne";

export interface N64GameSharkCondition {
  readonly addr: number;
  readonly size: 1 | 2;
  readonly op: N64GameSharkCondOp;
  readonly value: number;
}

export type N64GameSharkAction =
  | {
      readonly kind: "write";
      readonly addr: number;
      readonly size: 1 | 2;
      readonly value: number;
      readonly uncached: boolean;
    }
  | {
      readonly kind: "slide";
      readonly addr: number;
      readonly size: 1 | 2;
      readonly baseValue: number;
      readonly count: number;
      readonly addrStep: number;
      readonly valueStep: number;
      readonly uncached: boolean;
    };

export interface N64GameSharkStep {
  readonly conditions: readonly N64GameSharkCondition[];
  readonly action: N64GameSharkAction;
}

export interface N64GameSharkProgram {
  readonly normalizedCode: string;
  readonly steps: readonly N64GameSharkStep[];
  readonly hasDynamicOps: boolean;
}

/**
 * Clean-room Nintendo 64 GameShark / Pro Action Replay decoder supporting:
 * - `80AAAAAA 00VV`: 8-bit constant RAM write (KSEG0 cached)
 * - `81AAAAAA VVVV`: 16-bit big-endian constant RAM write (KSEG0 cached)
 * - `A0AAAAAA 00VV`: 8-bit uncached constant RAM write (KSEG1)
 * - `A1AAAAAA VVVV`: 16-bit big-endian uncached constant RAM write (KSEG1)
 * - `D0AAAAAA 00VV`: 8-bit equal conditional (`RAM[addr] == VV`)
 * - `D1AAAAAA VVVV`: 16-bit big-endian equal conditional (`RAM16_BE[addr] == VVVV`)
 * - `D2AAAAAA 00VV`: 8-bit not-equal conditional (`RAM[addr] != VV`)
 * - `D3AAAAAA VVVV`: 16-bit big-endian not-equal conditional (`RAM16_BE[addr] != VVVV`)
 * - `5000NNSS VVVV` + `80`/`81`/`A0`/`A1` base write: repeater / patch slide (`NN` in `1..=255`)
 */
export class N64GameSharkDecoder {
  static decodeProgram(rawCode: string): N64GameSharkProgram {
    const pairs = tokenizePsxGameSharkLines(rawCode);
    const normalizedCode = pairs.map((p) => `${p[2]} ${p[3]}`).join("\n");
    const steps: N64GameSharkStep[] = [];
    let pendingConds: N64GameSharkCondition[] = [];
    let hasDynamicOps = false;

    const flushConds = (): readonly N64GameSharkCondition[] => {
      const captured = pendingConds;
      pendingConds = [];
      return captured;
    };

    for (let idx = 0; idx < pairs.length; idx++) {
      const [w0, w1, w0Hex, w1Hex] = pairs[idx]!;
      const tt = (w0 >>> 24) & 0xff;
      const addr = (w0 & N64_RDRAM_MASK) >>> 0;
      const val16 = w1 & 0xffff;
      const val8 = w1 & 0xff;
      const lineStr = `${w0Hex} ${w1Hex}`;

      switch (tt) {
        case 0x80:
        case 0xa0: {
          const conds = flushConds();
          if (conds.length > 0) hasDynamicOps = true;
          steps.push({
            conditions: conds,
            action: { kind: "write", addr, size: 1, value: val8, uncached: tt === 0xa0 },
          });
          break;
        }
        case 0x81:
        case 0xa1: {
          const conds = flushConds();
          if (conds.length > 0) hasDynamicOps = true;
          steps.push({
            conditions: conds,
            action: { kind: "write", addr: addr & ~1, size: 2, value: val16, uncached: tt === 0xa1 },
          });
          break;
        }
        case 0xd0:
          pendingConds.push({ addr, size: 1, op: "eq", value: val8 });
          break;
        case 0xd1:
          pendingConds.push({ addr: addr & ~1, size: 2, op: "eq", value: val16 });
          break;
        case 0xd2:
          pendingConds.push({ addr, size: 1, op: "ne", value: val8 });
          break;
        case 0xd3:
          pendingConds.push({ addr: addr & ~1, size: 2, op: "ne", value: val16 });
          break;
        case 0x50: {
          const midByte = (w0 >>> 16) & 0xff;
          if (midByte !== 0) {
            throw new Error(
              `Invalid N64 GameShark 50 repeater header '${lineStr}': byte 2 must be 00.`,
            );
          }
          const count = (w0 >>> 8) & 0xff;
          if (count === 0) {
            throw new Error(`Invalid N64 GameShark 50 repeater count 0 in '${lineStr}' (expected 1..255).`);
          }
          const addrStep = w0 & 0xff;
          const next = pairs[idx + 1];
          if (!next) {
            throw new Error(
              `Incomplete N64 GameShark 50 repeater '${lineStr}': missing base 80/81/A0/A1 line.`,
            );
          }
          idx++;
          const [baseW0, baseW1, baseW0Hex, baseW1Hex] = next;
          const baseTt = (baseW0 >>> 24) & 0xff;
          if (baseTt !== 0x80 && baseTt !== 0x81 && baseTt !== 0xa0 && baseTt !== 0xa1) {
            throw new Error(
              `Invalid N64 GameShark 50 repeater base opcode '${baseW0Hex} ${baseW1Hex}': expected 80, 81, A0, or A1.`,
            );
          }
          const size: 1 | 2 = baseTt === 0x81 || baseTt === 0xa1 ? 2 : 1;
          const baseAddr = (baseW0 & N64_RDRAM_MASK) >>> 0;
          const conds = flushConds();
          hasDynamicOps = true;
          steps.push({
            conditions: conds,
            action: {
              kind: "slide",
              addr: size === 2 ? baseAddr & ~1 : baseAddr,
              size,
              baseValue: size === 2 ? baseW1 & 0xffff : baseW1 & 0xff,
              count,
              addrStep,
              valueStep: val16,
              uncached: baseTt === 0xa0 || baseTt === 0xa1,
            },
          });
          break;
        }
        default:
          throw new Error(
            `Unsupported N64 GameShark opcode 0x${tt.toString(16).toUpperCase().padStart(2, "0")} in '${lineStr}'.`,
          );
      }
    }

    if (pendingConds.length > 0) {
      throw new Error(
        `N64 GameShark conditional code '${normalizedCode}' has no following write operation.`,
      );
    }
    if (steps.length === 0) {
      throw new Error(`N64 GameShark code '${rawCode}' produced no write operations.`);
    }

    return { normalizedCode, steps, hasDynamicOps };
  }

  static decode(rawCode: string, name?: string): CheatEntry {
    const prog = N64GameSharkDecoder.decodeProgram(rawCode);
    const first = prog.steps[0]!;
    const addr = first.action.addr;
    const size = first.action.size;
    const value = first.action.kind === "write" ? first.action.value : first.action.baseValue;
    const firstCond = first.conditions[0];
    const compare =
      first.conditions.length === 1 &&
      firstCond?.op === "eq" &&
      firstCond.addr === addr &&
      firstCond.size === size
        ? firstCond.value
        : undefined;
    return {
      id: makeCheatId(),
      name:
        name?.trim() ||
        `N64 GS $${addr.toString(16).toUpperCase().padStart(6, "0")}`,
      code: prog.normalizedCode,
      kind: "ram-write",
      enabled: true,
      addr,
      size,
      value,
      ...(compare !== undefined ? { compare } : {}),
    };
  }

  /**
   * Executes a decoded N64 GameShark / PAR program against big-endian N64 RDRAM.
   * Returns the number of memory write operations executed.
   */
  static applyToRam(program: N64GameSharkProgram, ram: Uint8Array): number {
    const len = ram.byteLength;
    if (len === 0) return 0;
    const readBe = (addr: number, size: 1 | 2): number => {
      if (size === 1) return ram[addr % len]!;
      const hi = ram[addr % len]!;
      const lo = ram[(addr + 1) % len]!;
      return ((hi << 8) | lo) & 0xffff;
    };
    const writeBe = (addr: number, size: 1 | 2, val: number): void => {
      if (size === 1) {
        ram[addr % len] = val & 0xff;
      } else {
        ram[addr % len] = (val >>> 8) & 0xff;
        ram[(addr + 1) % len] = val & 0xff;
      }
    };

    let writes = 0;
    for (const step of program.steps) {
      let condOk = true;
      for (const cond of step.conditions) {
        const cur = readBe(cond.addr, cond.size);
        if (cond.op === "eq" ? cur !== cond.value : cur === cond.value) {
          condOk = false;
          break;
        }
      }
      if (!condOk) continue;

      if (step.action.kind === "write") {
        writeBe(step.action.addr, step.action.size, step.action.value);
        writes++;
      } else {
        const mask = step.action.size === 2 ? 0xffff : 0xff;
        for (let i = 0; i < step.action.count; i++) {
          const curAddr = (step.action.addr + i * step.action.addrStep) & N64_RDRAM_MASK;
          const curVal = (step.action.baseValue + i * step.action.valueStep) & mask;
          writeBe(curAddr, step.action.size, curVal);
          writes++;
        }
      }
    }
    return writes;
  }
}

export const DC_MAIN_RAM_MASK = 0x00ffffff; // 16 MiB Dreamcast SH-4 Main RAM (0x8C000000..0x8CFFFFFF)
const DC_MAX_SLIDE_COUNT = 256;

export type DcCodeBreakerCondOp = "eq" | "ne" | "lt" | "gt";

export interface DcCodeBreakerCondition {
  readonly addr: number;
  readonly size: 2 | 4;
  readonly op: DcCodeBreakerCondOp;
  readonly value: number;
}

export type DcCodeBreakerAction =
  | { readonly kind: "write"; readonly addr: number; readonly size: 1 | 2 | 4; readonly value: number }
  | { readonly kind: "inc"; readonly addr: number; readonly size: 1 | 2; readonly delta: number }
  | { readonly kind: "dec"; readonly addr: number; readonly size: 1 | 2; readonly delta: number }
  | {
      readonly kind: "slide";
      readonly addr: number;
      readonly size: 4;
      readonly baseValue: number;
      readonly count: number;
      readonly addrStepBytes: number;
      readonly valueStep: number;
    };

export interface DcCodeBreakerStep {
  readonly conditions: readonly DcCodeBreakerCondition[];
  readonly action: DcCodeBreakerAction;
}

export interface DcCodeBreakerProgram {
  readonly normalizedCode: string;
  readonly steps: readonly DcCodeBreakerStep[];
  readonly hasDynamicOps: boolean;
}

function tokenizeDcCodeBreakerLines(
  rawCode: string,
): Array<readonly [number, number, string, string]> {
  const stripped = rawCode
    .split(/\r?\n/)
    .map((line) => {
      const hashIdx = line.indexOf("#");
      const slashIdx = line.indexOf("//");
      let end = line.length;
      if (hashIdx >= 0 && hashIdx < end) end = hashIdx;
      if (slashIdx >= 0 && slashIdx < end) end = slashIdx;
      return line.slice(0, end);
    })
    .join("\n");

  const tokens = stripped
    .split(/[\s;,:]+/)
    .map((t) => stripOptionalHexPrefix(t.trim()).toUpperCase())
    .filter((t) => t.length > 0);

  if (tokens.length === 0) {
    throw new Error("Dreamcast CodeBreaker / Action Replay code cannot be empty.");
  }

  const words: string[] = [];
  for (const tok of tokens) {
    if (!/^[0-9A-F]+$/.test(tok)) {
      throw new Error(`Invalid hexadecimal token '${tok}' in Dreamcast CodeBreaker code.`);
    }
    if (tok.length === 16) {
      words.push(tok.slice(0, 8), tok.slice(8, 16));
    } else if (tok.length === 8) {
      words.push(tok);
    } else {
      throw new Error(
        `Invalid Dreamcast CodeBreaker token length '${tok}': expected 8-hex + 8-hex pairs (TTAAAAAA VVVVVVVV).`,
      );
    }
  }

  if (words.length < 2 || (words.length & 1) !== 0) {
    throw new Error(
      `Incomplete Dreamcast CodeBreaker code '${rawCode}': expected pairs of 8-hex words (TTAAAAAA VVVVVVVV).`,
    );
  }

  const pairs: Array<readonly [number, number, string, string]> = [];
  for (let i = 0; i < words.length; i += 2) {
    const w0Hex = words[i]!;
    const w1Hex = words[i + 1]!;
    pairs.push([
      Number.parseInt(w0Hex, 16) >>> 0,
      Number.parseInt(w1Hex, 16) >>> 0,
      w0Hex,
      w1Hex,
    ]);
  }
  return pairs;
}

/**
 * Clean-room Sega Dreamcast CodeBreaker / Action Replay decoder targeting SH-4 16 MiB
 * little-endian Main RAM (`0x8C000000..0x8CFFFFFF`, masked to `0x00FFFFFF`):
 * - `00AAAAAA 000000VV`: 8-bit constant RAM write
 * - `01AAAAAA 0000VVVV`: 16-bit little-endian constant RAM write
 * - `02AAAAAA VVVVVVVV`: 32-bit little-endian constant RAM write
 * - `030000VV AAAAAAAA` / `030100VV AAAAAAAA`: 8-bit RAM increment / decrement
 * - `0302VVVV AAAAAAAA` / `0303VVVV AAAAAAAA`: 16-bit little-endian RAM increment / decrement
 * - `04AAAAAA VVVVVVVV` + `CCCCSSSS DDDDDDDD`: 32-bit little-endian serial slide (`CCCC` count, `SSSS * 4` byte stride)
 * - `0CAAAAAA VVVVVVVV`: 32-bit little-endian equal conditional (`RAM32_LE[addr] == VVVVVVVV`)
 * - `0DAAAAAA 000SVVVV`: 16-bit little-endian conditional (`S=0: eq`, `1: ne`, `2: lt`, `3: gt`)
 * - `0EAAAAAA 0000VVVV`: 16-bit little-endian not-equal conditional (`RAM16_LE[addr] != VVVV`)
 */
export class DcCodeBreakerDecoder {
  static decodeProgram(rawCode: string): DcCodeBreakerProgram {
    const pairs = tokenizeDcCodeBreakerLines(rawCode);
    const normalizedCode = pairs.map((p) => `${p[2]} ${p[3]}`).join("\n");
    const steps: DcCodeBreakerStep[] = [];
    let pendingConds: DcCodeBreakerCondition[] = [];
    let hasDynamicOps = false;

    const flushConds = (): readonly DcCodeBreakerCondition[] => {
      const captured = pendingConds;
      pendingConds = [];
      return captured;
    };

    for (let idx = 0; idx < pairs.length; idx++) {
      const [w0, w1, w0Hex, w1Hex] = pairs[idx]!;
      const tt = (w0 >>> 24) & 0xff;
      const addr = (w0 & DC_MAIN_RAM_MASK) >>> 0;
      const lineStr = `${w0Hex} ${w1Hex}`;

      switch (tt) {
        case 0x00: {
          const conds = flushConds();
          if (conds.length > 0) hasDynamicOps = true;
          steps.push({
            conditions: conds,
            action: { kind: "write", addr, size: 1, value: w1 & 0xff },
          });
          break;
        }
        case 0x01: {
          const conds = flushConds();
          if (conds.length > 0) hasDynamicOps = true;
          steps.push({
            conditions: conds,
            action: { kind: "write", addr: (addr & ~1) >>> 0, size: 2, value: w1 & 0xffff },
          });
          break;
        }
        case 0x02: {
          const conds = flushConds();
          if (conds.length > 0) hasDynamicOps = true;
          steps.push({
            conditions: conds,
            action: { kind: "write", addr: (addr & ~3) >>> 0, size: 4, value: w1 >>> 0 },
          });
          break;
        }
        case 0x03: {
          const subOp = (w0 >>> 16) & 0xff;
          const targetAddr = (w1 & DC_MAIN_RAM_MASK) >>> 0;
          const conds = flushConds();
          hasDynamicOps = true;
          if (subOp === 0x00) {
            steps.push({
              conditions: conds,
              action: { kind: "inc", addr: targetAddr, size: 1, delta: w0 & 0xff },
            });
          } else if (subOp === 0x01) {
            steps.push({
              conditions: conds,
              action: { kind: "dec", addr: targetAddr, size: 1, delta: w0 & 0xff },
            });
          } else if (subOp === 0x02) {
            steps.push({
              conditions: conds,
              action: {
                kind: "inc",
                addr: (targetAddr & ~1) >>> 0,
                size: 2,
                delta: w0 & 0xffff,
              },
            });
          } else if (subOp === 0x03) {
            steps.push({
              conditions: conds,
              action: {
                kind: "dec",
                addr: (targetAddr & ~1) >>> 0,
                size: 2,
                delta: w0 & 0xffff,
              },
            });
          } else {
            throw new Error(
              `Unsupported Dreamcast CodeBreaker 03 sub-opcode 0x${subOp.toString(16).toUpperCase().padStart(2, "0")} in '${lineStr}'.`,
            );
          }
          break;
        }
        case 0x04: {
          const next = pairs[idx + 1];
          if (!next) {
            throw new Error(
              `Incomplete Dreamcast CodeBreaker 04 slide '${lineStr}': missing parameter line (CCCCSSSS DDDDDDDD).`,
            );
          }
          idx++;
          const [param0, param1] = next;
          const count = (param0 >>> 16) & 0xffff;
          if (count === 0 || count > DC_MAX_SLIDE_COUNT) {
            throw new Error(
              `Invalid Dreamcast CodeBreaker 04 slide count ${count} in '${lineStr}' (expected 1..${DC_MAX_SLIDE_COUNT}).`,
            );
          }
          const wordStride = param0 & 0xffff;
          const conds = flushConds();
          hasDynamicOps = true;
          steps.push({
            conditions: conds,
            action: {
              kind: "slide",
              addr: (addr & ~3) >>> 0,
              size: 4,
              baseValue: w1 >>> 0,
              count,
              addrStepBytes: wordStride * 4,
              valueStep: param1 >>> 0,
            },
          });
          break;
        }
        case 0x0c: {
          pendingConds.push({
            addr: (addr & ~3) >>> 0,
            size: 4,
            op: "eq",
            value: w1 >>> 0,
          });
          break;
        }
        case 0x0d: {
          const cmpMode = (w1 >>> 16) & 0xffff;
          let op: DcCodeBreakerCondOp;
          if (cmpMode === 0) op = "eq";
          else if (cmpMode === 1) op = "ne";
          else if (cmpMode === 2) op = "lt";
          else if (cmpMode === 3) op = "gt";
          else {
            throw new Error(
              `Unsupported Dreamcast CodeBreaker 0D condition mode 0x${cmpMode.toString(16).toUpperCase().padStart(4, "0")} in '${lineStr}'.`,
            );
          }
          pendingConds.push({
            addr: (addr & ~1) >>> 0,
            size: 2,
            op,
            value: w1 & 0xffff,
          });
          break;
        }
        case 0x0e: {
          pendingConds.push({
            addr: (addr & ~1) >>> 0,
            size: 2,
            op: "ne",
            value: w1 & 0xffff,
          });
          break;
        }
        default:
          throw new Error(
            `Unsupported Dreamcast CodeBreaker opcode 0x${tt.toString(16).toUpperCase().padStart(2, "0")} in '${lineStr}'.`,
          );
      }
    }

    if (pendingConds.length > 0) {
      throw new Error(
        `Dreamcast CodeBreaker conditional code '${normalizedCode}' has no following write operation.`,
      );
    }
    if (steps.length === 0) {
      throw new Error(`Dreamcast CodeBreaker code '${rawCode}' produced no write operations.`);
    }

    return { normalizedCode, steps, hasDynamicOps };
  }

  static decode(rawCode: string, name?: string): CheatEntry {
    const prog = DcCodeBreakerDecoder.decodeProgram(rawCode);
    const first = prog.steps[0]!;
    const addr = first.action.addr;
    const size = first.action.size;
    const value =
      first.action.kind === "write"
        ? first.action.value
        : first.action.kind === "slide"
          ? first.action.baseValue
          : first.action.delta;
    const firstCond = first.conditions[0];
    const compare =
      first.conditions.length === 1 &&
      firstCond?.op === "eq" &&
      firstCond.addr === addr &&
      firstCond.size === size
        ? firstCond.value
        : undefined;
    return {
      id: makeCheatId(),
      name:
        name?.trim() ||
        `DC CB $${addr.toString(16).toUpperCase().padStart(6, "0")}`,
      code: prog.normalizedCode,
      kind: "ram-write",
      enabled: true,
      addr,
      size,
      value,
      ...(compare !== undefined ? { compare } : {}),
    };
  }

  /**
   * Executes a decoded Dreamcast CodeBreaker / Action Replay program against little-endian
   * 16 MiB SH-4 Main RAM. Returns the number of memory write operations executed.
   */
  static applyToRam(program: DcCodeBreakerProgram, ram: Uint8Array): number {
    const len = ram.byteLength;
    if (len === 0) return 0;
    const readLe = (addr: number, size: 1 | 2 | 4): number => {
      if (size === 1) return ram[addr % len]!;
      if (size === 2) {
        return (ram[addr % len]! | (ram[(addr + 1) % len]! << 8)) & 0xffff;
      }
      return (
        (ram[addr % len]! |
          (ram[(addr + 1) % len]! << 8) |
          (ram[(addr + 2) % len]! << 16) |
          (ram[(addr + 3) % len]! << 24)) >>>
        0
      );
    };
    const writeLe = (addr: number, size: 1 | 2 | 4, val: number): void => {
      ram[addr % len] = val & 0xff;
      if (size >= 2) {
        ram[(addr + 1) % len] = (val >>> 8) & 0xff;
      }
      if (size === 4) {
        ram[(addr + 2) % len] = (val >>> 16) & 0xff;
        ram[(addr + 3) % len] = (val >>> 24) & 0xff;
      }
    };

    let writes = 0;
    for (const step of program.steps) {
      let condOk = true;
      for (const cond of step.conditions) {
        const cur = readLe(cond.addr, cond.size);
        if (cond.op === "eq" && cur !== cond.value) condOk = false;
        else if (cond.op === "ne" && cur === cond.value) condOk = false;
        else if (cond.op === "lt" && !(cur < cond.value)) condOk = false;
        else if (cond.op === "gt" && !(cur > cond.value)) condOk = false;
        if (!condOk) break;
      }
      if (!condOk) continue;

      const act = step.action;
      if (act.kind === "write") {
        writeLe(act.addr, act.size, act.value);
        writes++;
      } else if (act.kind === "inc") {
        const mask = act.size === 2 ? 0xffff : 0xff;
        const cur = readLe(act.addr, act.size);
        writeLe(act.addr, act.size, (cur + act.delta) & mask);
        writes++;
      } else if (act.kind === "dec") {
        const mask = act.size === 2 ? 0xffff : 0xff;
        const cur = readLe(act.addr, act.size);
        writeLe(act.addr, act.size, (cur - act.delta) & mask);
        writes++;
      } else {
        for (let i = 0; i < act.count; i++) {
          const curAddr = (act.addr + i * act.addrStepBytes) & DC_MAIN_RAM_MASK;
          const curVal = (act.baseValue + i * act.valueStep) >>> 0;
          writeLe(curAddr, 4, curVal);
          writes++;
        }
      }
    }
    return writes;
  }
}

export const SATURN_WORK_RAM_H_MASK = 0x000fffff; // 1 MiB Work RAM High (0x06000000..0x060FFFFF)

export interface SaturnActionReplayCondition {
  readonly addr: number;
  readonly size: 1 | 2;
  readonly op: "eq" | "ne";
  readonly value: number;
}

export interface SaturnActionReplayStep {
  readonly conditions: readonly SaturnActionReplayCondition[];
  readonly addr: number;
  readonly size: 1 | 2;
  readonly value: number;
}

export interface SaturnActionReplayProgram {
  readonly normalizedCode: string;
  readonly steps: readonly SaturnActionReplayStep[];
}

/**
 * Clean-room Sega Saturn Action Replay decoder (`160XXXXX VVVV` 16-bit BE write,
 * `360XXXXX 00VV` 8-bit write, `060XXXXX VVVV` 16-bit write, `D0`/`D1` conditionals).
 */
export class SaturnActionReplayDecoder {
  static decodeProgram(rawCode: string): SaturnActionReplayProgram {
    const pairs = tokenizePsxGameSharkLines(rawCode);
    const normalizedCode = pairs.map((p) => `${p[2]} ${p[3]}`).join("\n");
    const steps: SaturnActionReplayStep[] = [];
    let pendingConds: SaturnActionReplayCondition[] = [];

    for (let i = 0; i < pairs.length; i++) {
      const [w0, w1, w0Hex, w1Hex] = pairs[i]!;
      const tt = (w0 >>> 24) & 0xff;
      const addr = (w0 & SATURN_WORK_RAM_H_MASK) >>> 0;
      if (tt === 0xd0) {
        pendingConds.push({
          addr: (addr & ~1) >>> 0,
          size: 2,
          op: "eq",
          value: w1 & 0xffff,
        });
        continue;
      }
      if (tt === 0xd1) {
        pendingConds.push({
          addr: (addr & ~1) >>> 0,
          size: 2,
          op: "ne",
          value: w1 & 0xffff,
        });
        continue;
      }
      if (tt === 0x16 || tt === 0x06 || tt === 0x10) {
        steps.push({
          conditions: pendingConds,
          addr: (addr & ~1) >>> 0,
          size: 2,
          value: w1 & 0xffff,
        });
        pendingConds = [];
        continue;
      }
      if (tt === 0x36 || tt === 0x30) {
        steps.push({
          conditions: pendingConds,
          addr,
          size: 1,
          value: w1 & 0xff,
        });
        pendingConds = [];
        continue;
      }
      throw new Error(
        `Unsupported Saturn Action Replay opcode 0x${tt.toString(16).toUpperCase().padStart(2, "0")} in '${w0Hex} ${w1Hex}'.`,
      );
    }
    if (pendingConds.length > 0) {
      throw new Error(
        `Saturn Action Replay conditional code '${normalizedCode}' has no following write operation.`,
      );
    }
    if (steps.length === 0) {
      throw new Error(`Saturn Action Replay code '${rawCode}' produced no write operations.`);
    }
    return { normalizedCode, steps };
  }

  static decode(rawCode: string, name?: string): CheatEntry {
    const prog = SaturnActionReplayDecoder.decodeProgram(rawCode);
    const first = prog.steps[0]!;
    const firstCond = first.conditions[0];
    const compare =
      first.conditions.length === 1 && firstCond?.op === "eq" ? firstCond.value : undefined;
    return {
      id: makeCheatId(),
      name:
        name?.trim() ||
        `Saturn AR $${first.addr.toString(16).toUpperCase().padStart(6, "0")}`,
      code: prog.normalizedCode,
      kind: "ram-write",
      enabled: true,
      addr: first.addr,
      size: first.size,
      value: first.value,
      ...(compare !== undefined ? { compare } : {}),
    };
  }

  /**
   * Executes a decoded Saturn Action Replay program against SH-2 big-endian Work RAM.
   */
  static applyToRam(program: SaturnActionReplayProgram, ram: Uint8Array): number {
    const len = ram.byteLength;
    if (len === 0) return 0;
    const readBe = (addr: number, size: 1 | 2): number => {
      if (size === 1) return ram[addr % len]!;
      return ((ram[addr % len]! << 8) | ram[(addr + 1) % len]!) & 0xffff;
    };
    const writeBe = (addr: number, size: 1 | 2, val: number): void => {
      if (size === 1) {
        ram[addr % len] = val & 0xff;
      } else {
        ram[addr % len] = (val >>> 8) & 0xff;
        ram[(addr + 1) % len] = val & 0xff;
      }
    };
    let writes = 0;
    for (const step of program.steps) {
      let ok = true;
      for (const cond of step.conditions) {
        const cur = readBe(cond.addr, cond.size);
        if (cond.op === "eq" && cur !== cond.value) ok = false;
        else if (cond.op === "ne" && cur === cond.value) ok = false;
        if (!ok) break;
      }
      if (!ok) continue;
      writeBe(step.addr, step.size, step.value);
      writes++;
    }
    return writes;
  }
}

function parseM68kZ80Hex(raw: string): { readonly value: number; readonly len: number } {
  const trimmed = raw.trim();
  const hex = trimmed.replace(/^(?:\$|0x|0X)/, "");
  if (hex.length === 0) {
    throw new Error(`Empty hex value '${raw}'`);
  }
  if (!/^[0-9A-Fa-f]+$/.test(hex)) {
    throw new Error(`Invalid hex value '${raw}'`);
  }
  if (hex.length > 8) {
    throw new Error(`Hex value '${raw}' exceeds 8 hex digits`);
  }
  return {
    value: Number.parseInt(hex, 16) >>> 0,
    len: hex.length,
  };
}

function parseExplicitM68kWidth(raw: string): 1 | 2 | 4 | null {
  const tok = raw.trim().toUpperCase();
  if (tok === "1" || tok === "8" || tok === "U8") return 1;
  if (tok === "2" || tok === "16" || tok === "U16") return 2;
  if (tok === "4" || tok === "32" || tok === "U32") return 4;
  return null;
}

function inferM68kWidthFromHexLen(len: number): 1 | 2 | 4 {
  if (len >= 1 && len <= 2) return 1;
  if (len >= 3 && len <= 4) return 2;
  if (len >= 5 && len <= 8) return 4;
  throw new Error(`Hex value length ${len} out of range (expected 1..8 hex digits)`);
}

function validateM68kValueForWidth(val: number, width: 1 | 2 | 4, label: string): void {
  if (width === 1 && val > 0xff) {
    throw new Error(`${label} 0x${val.toString(16).toUpperCase()} exceeds 8-bit width (0x00..=0xFF)`);
  }
  if (width === 2 && val > 0xffff) {
    throw new Error(
      `${label} 0x${val.toString(16).toUpperCase()} exceeds 16-bit width (0x0000..=0xFFFF)`,
    );
  }
}

function decodeM68kZ80RawCheat(
  rawCode: string,
  name: string | undefined,
  systemName: string,
  m68kRangeDesc: string,
  z80RangeDesc: string,
  resolveM68k: (rawAddr: number) => { readonly regionId: number; readonly addr: number } | null,
  resolveZ80: (rawAddr: number) => number | null,
): CheatEntry {
  const trimmed = rawCode.trim();
  if (!trimmed) {
    throw new Error("Cheat code cannot be empty");
  }
  const canonicalCode = trimmed.toUpperCase();

  const makeRamEntry = (
    regionId: number,
    addr: number,
    size: 1 | 2 | 4,
    value: number,
    compare?: number,
  ): CheatEntry => ({
    id: makeCheatId(),
    name:
      name?.trim() ||
      (regionId === 1
        ? `${systemName} Z80 $${addr.toString(16).toUpperCase().padStart(4, "0")}`
        : `${systemName} WRAM $${addr.toString(16).toUpperCase().padStart(4, "0")}`),
    code: canonicalCode,
    kind: "ram-write",
    enabled: true,
    addr: addr >>> 0,
    size,
    value: value >>> 0,
    bank: regionId,
    ...(compare !== undefined ? { compare: compare >>> 0 } : {}),
  });

  if (!trimmed.includes(":")) {
    const eqIdx = trimmed.indexOf("=");
    if (eqIdx >= 0) {
      const lhs = trimmed.slice(0, eqIdx);
      const rhs = trimmed.slice(eqIdx + 1);
      if (rhs.includes("=")) {
        throw new Error(`Invalid ${systemName} cheat '${rawCode}': unexpected multiple '=' separators`);
      }
      const { value: rawAddr } = parseM68kZ80Hex(lhs);
      const { value, len: vLen } = parseM68kZ80Hex(rhs);
      const size = inferM68kWidthFromHexLen(vLen);
      const resolved = resolveM68k(rawAddr);
      if (!resolved) {
        throw new Error(
          `${systemName} 68k WRAM address 0x${rawAddr.toString(16).toUpperCase().padStart(6, "0")} out of range (${m68kRangeDesc})`,
        );
      }
      return makeRamEntry(resolved.regionId, resolved.addr, size, value);
    }

    const dashIdx = trimmed.indexOf("-");
    if (dashIdx >= 0) {
      const lhs = trimmed.slice(0, dashIdx);
      const rhs = trimmed.slice(dashIdx + 1);
      if (rhs.includes("-")) {
        throw new Error(`Unrecognized ${systemName} cheat format '${rawCode}'`);
      }
      const { value: rawAddr } = parseM68kZ80Hex(lhs);
      const { value, len: vLen } = parseM68kZ80Hex(rhs);
      const size = inferM68kWidthFromHexLen(vLen);
      const resolved = resolveM68k(rawAddr);
      if (!resolved) {
        throw new Error(
          `${systemName} 68k WRAM address 0x${rawAddr.toString(16).toUpperCase().padStart(6, "0")} out of range (${m68kRangeDesc})`,
        );
      }
      return makeRamEntry(resolved.regionId, resolved.addr, size, value);
    }

    // Contiguous 8-hex `AAAAAAVV` shorthand (e.g. `10010099` / `FF010099`)
    if (/^[0-9A-Fa-f]{8}$/.test(trimmed)) {
      const raw = Number.parseInt(trimmed, 16) >>> 0;
      const rawAddr = (raw >>> 8) & 0x00ffffff;
      const value = raw & 0xff;
      const resolved = resolveM68k(rawAddr);
      if (!resolved) {
        throw new Error(
          `${systemName} 68k WRAM address 0x${rawAddr.toString(16).toUpperCase().padStart(6, "0")} out of range (${m68kRangeDesc})`,
        );
      }
      return makeRamEntry(resolved.regionId, resolved.addr, 1, value);
    }

    throw new Error(
      `Unrecognized ${systemName} cheat '${rawCode}'. Expected ADDR:VAL, ADDR=VAL, ADDR-VAL, ADDR:VAL:CMP, Z80:ADDR:VAL[=CMP], 1:ADDR:SIZE:VAL, or 8-hex AAAAAAVV.`,
    );
  }

  let mainPart = trimmed;
  let eqCompare: { readonly value: number; readonly len: number } | undefined;
  const eqIdx = trimmed.indexOf("=");
  if (eqIdx >= 0) {
    const rhs = trimmed.slice(eqIdx + 1);
    if (rhs.includes("=") || rhs.includes(":")) {
      throw new Error(`Invalid compare suffix in ${systemName} cheat '${rawCode}'`);
    }
    mainPart = trimmed.slice(0, eqIdx);
    eqCompare = parseM68kZ80Hex(rhs);
  }

  const parts = mainPart.split(":").map((p) => p.trim());
  const headUpper = (parts[0] ?? "").toUpperCase();

  // ROM:ADDR:VAL[=CMP] or ROM:ADDR:SIZE(1|8|U8):VAL[=CMP]
  if (headUpper === "ROM" && (parts.length === 3 || parts.length === 4)) {
    const addr = parseM68kZ80Hex(parts[1]!).value;
    let valTok: string;
    if (parts.length === 4) {
      if (parseExplicitM68kWidth(parts[2]!) !== 1) {
        throw new Error("ROM compare-and-replace cheat width must be 8-bit (1/8/u8)");
      }
      valTok = parts[3]!;
    } else {
      valTok = parts[2]!;
    }
    const value = parseM68kZ80Hex(valTok).value;
    if (value > 0xff) {
      throw new Error("ROM cheat replacement value must fit in u8 (00..=FF)");
    }
    let compare: number | undefined;
    if (eqCompare !== undefined) {
      if (eqCompare.value > 0xff) {
        throw new Error("ROM cheat compare value must fit in u8 (00..=FF)");
      }
      compare = eqCompare.value & 0xff;
    }
    return {
      id: makeCheatId(),
      name: name?.trim() || `${systemName} ROM $${addr.toString(16).toUpperCase().padStart(6, "0")}`,
      code: canonicalCode,
      kind: "rom-compare-replace",
      enabled: true,
      addr: addr >>> 0,
      size: 1,
      value: value & 0xff,
      ...(compare !== undefined ? { compare } : {}),
    };
  }

  const decodeMidLast = (
    regionId: number,
    addr: number,
    mid: string,
    last: string,
  ): CheatEntry => {
    const explicitWidth = parseExplicitM68kWidth(mid);
    if (explicitWidth !== null) {
      const { value } = parseM68kZ80Hex(last);
      validateM68kValueForWidth(value, explicitWidth, "value");
      let compare: number | undefined;
      if (eqCompare !== undefined) {
        validateM68kValueForWidth(eqCompare.value, explicitWidth, "compare");
        compare = eqCompare.value;
      }
      return makeRamEntry(regionId, addr, explicitWidth, value, compare);
    }
    if (eqCompare === undefined) {
      const { value, len: vLen } = parseM68kZ80Hex(mid);
      const { value: cmp, len: cLen } = parseM68kZ80Hex(last);
      const size = inferM68kWidthFromHexLen(Math.max(vLen, cLen));
      return makeRamEntry(regionId, addr, size, value, cmp);
    }
    throw new Error(`Invalid width '${mid}' (expected 8/16/32 or 1/2/4)`);
  };

  // Z80:ADDR=VAL, Z80:ADDR:VAL[=CMP], Z80:ADDR:SIZE:VAL[=CMP], Z80:ADDR:VAL:CMP
  if (headUpper === "Z80" && (parts.length === 2 || parts.length === 3 || parts.length === 4)) {
    const { value: rawAddr } = parseM68kZ80Hex(parts[1]!);
    const addr = resolveZ80(rawAddr);
    if (addr === null) {
      throw new Error(
        `${systemName} Z80 RAM address 0x${rawAddr.toString(16).toUpperCase().padStart(4, "0")} out of range (${z80RangeDesc})`,
      );
    }
    if (parts.length === 2) {
      if (eqCompare === undefined) {
        throw new Error(`Missing value in ${systemName} Z80 cheat '${rawCode}'`);
      }
      const size = inferM68kWidthFromHexLen(eqCompare.len);
      return makeRamEntry(1, addr, size, eqCompare.value);
    }
    if (parts.length === 3) {
      const { value, len: vLen } = parseM68kZ80Hex(parts[2]!);
      if (eqCompare !== undefined) {
        const size = inferM68kWidthFromHexLen(Math.max(vLen, eqCompare.len));
        return makeRamEntry(1, addr, size, value, eqCompare.value);
      }
      const size = inferM68kWidthFromHexLen(vLen);
      return makeRamEntry(1, addr, size, value);
    }
    return decodeMidLast(1, addr, parts[2]!, parts[3]!);
  }

  // ADDR:VAL[=CMP]
  if (parts.length === 2) {
    const { value: rawAddr } = parseM68kZ80Hex(parts[0]!);
    const resolved = resolveM68k(rawAddr);
    if (!resolved) {
      throw new Error(
        `${systemName} 68k WRAM address 0x${rawAddr.toString(16).toUpperCase().padStart(6, "0")} out of range (${m68kRangeDesc})`,
      );
    }
    const { value, len: vLen } = parseM68kZ80Hex(parts[1]!);
    if (eqCompare !== undefined) {
      const size = inferM68kWidthFromHexLen(Math.max(vLen, eqCompare.len));
      return makeRamEntry(resolved.regionId, resolved.addr, size, value, eqCompare.value);
    }
    const size = inferM68kWidthFromHexLen(vLen);
    return makeRamEntry(resolved.regionId, resolved.addr, size, value);
  }

  // ADDR:SIZE:VAL[=CMP] or ADDR:VAL:CMP
  if (parts.length === 3) {
    const { value: rawAddr } = parseM68kZ80Hex(parts[0]!);
    const resolved = resolveM68k(rawAddr);
    if (!resolved) {
      throw new Error(
        `${systemName} 68k WRAM address 0x${rawAddr.toString(16).toUpperCase().padStart(6, "0")} out of range (${m68kRangeDesc})`,
      );
    }
    return decodeMidLast(resolved.regionId, resolved.addr, parts[1]!, parts[2]!);
  }

  // REGION:ADDR:SIZE:VAL[=CMP] or REGION:ADDR:VAL:CMP
  if (parts.length === 4) {
    const regVal = parseM68kZ80Hex(parts[0]!).value;
    if (regVal > 0xff) {
      throw new Error("region_id must fit in u8");
    }
    const regionId = regVal & 0xff;
    const { value: rawAddr } = parseM68kZ80Hex(parts[1]!);
    let addr: number;
    if (regionId === 0) {
      const resolved = resolveM68k(rawAddr);
      if (!resolved) {
        throw new Error(
          `${systemName} 68k WRAM address 0x${rawAddr.toString(16).toUpperCase().padStart(6, "0")} out of range (${m68kRangeDesc})`,
        );
      }
      addr = resolved.addr;
    } else if (regionId === 1) {
      const resolvedZ80 = resolveZ80(rawAddr);
      if (resolvedZ80 === null) {
        throw new Error(
          `${systemName} Z80 RAM address 0x${rawAddr.toString(16).toUpperCase().padStart(4, "0")} out of range (${z80RangeDesc})`,
        );
      }
      addr = resolvedZ80;
    } else {
      throw new Error(
        `Unsupported ${systemName} cheat region ${regionId} (expected 0 = 68k WRAM or 1 = Z80 RAM)`,
      );
    }
    return decodeMidLast(regionId, addr, parts[2]!, parts[3]!);
  }

  throw new Error(
    `Invalid ${systemName} cheat syntax '${rawCode}' (expected ADDR:VAL, ADDR=VAL, ADDR-VAL, ADDR:VAL:CMP, ADDR:SIZE:VAL[=CMP], Z80:ADDR:VAL[=CMP], REGION:ADDR:SIZE:VAL[=CMP], or ROM:ADDR:VAL[=CMP])`,
  );
}

/**
 * Clean-room SNK Neo Geo cheat decoder matching Rust `wasmulator_runtime::NeoGeoCheatDecoder` 1:1.
 * Normalizes 68k WRAM `$100000..=$10FFFF` / `$0000..=$FFFF` -> region 0 (`$0000..=$FFFF`)
 * and Z80 Sound RAM `$F800..=$FFFF` / `$0000..=$07FF` -> region 1 (`$0000..=$07FF`).
 */
export class NeoGeoCheatDecoder {
  static resolveRamAddress(rawAddr: number): { readonly regionId: 0; readonly addr: number } | null {
    const a = rawAddr >>> 0;
    if (a >= 0x100000 && a <= 0x10ffff) {
      return { regionId: 0, addr: a & 0xffff };
    }
    if (a <= 0xffff) {
      return { regionId: 0, addr: a };
    }
    return null;
  }

  static resolveZ80RamAddress(rawAddr: number): number | null {
    const a = rawAddr >>> 0;
    if (a >= 0xf800 && a <= 0xffff) {
      return a & 0x07ff;
    }
    if (a <= 0x07ff) {
      return a;
    }
    return null;
  }

  static decode(rawCode: string, name?: string): CheatEntry {
    return decodeM68kZ80RawCheat(
      rawCode,
      name,
      "Neo Geo",
      "0x100000..=0x10FFFF or 0x0000..=0xFFFF",
      "0xF800..=0xFFFF or 0x0000..=0x07FF",
      NeoGeoCheatDecoder.resolveRamAddress,
      NeoGeoCheatDecoder.resolveZ80RamAddress,
    );
  }
}

/**
 * Clean-room Capcom CPS-1 / CPS-2 cheat decoder matching Rust `wasmulator_runtime::CpsCheatDecoder` 1:1.
 * Normalizes 68k WRAM `$FF0000..=$FFFFFF` / `$0000..=$FFFF` -> region 0 (`$0000..=$FFFF`)
 * and Z80 Sound RAM `$D000..=$D7FF` / `$C000..=$CFFF` / `$F000..=$FFFF` / `$0000..=$0FFF` -> region 1.
 */
export class CpsCheatDecoder {
  static resolveRamAddress(rawAddr: number): { readonly regionId: 0; readonly addr: number } | null {
    const a = rawAddr >>> 0;
    if (a >= 0xff0000 && a <= 0xffffff) {
      return { regionId: 0, addr: a & 0xffff };
    }
    if (a <= 0xffff) {
      return { regionId: 0, addr: a };
    }
    return null;
  }

  static resolveZ80RamAddress(rawAddr: number): number | null {
    const a = rawAddr >>> 0;
    if (a >= 0xd000 && a <= 0xd7ff) {
      return a & 0x07ff;
    }
    if ((a >= 0xc000 && a <= 0xcfff) || (a >= 0xf000 && a <= 0xffff)) {
      return a & 0x0fff;
    }
    if (a <= 0x0fff) {
      return a;
    }
    return null;
  }

  static decode(rawCode: string, name?: string): CheatEntry {
    return decodeM68kZ80RawCheat(
      rawCode,
      name,
      "CPS",
      "0xFF0000..=0xFFFFFF or 0x0000..=0xFFFF",
      "0xD000..=0xD7FF, 0xC000..=0xCFFF, 0xF000..=0xFFFF, or 0x0000..=0x0FFF",
      CpsCheatDecoder.resolveRamAddress,
      CpsCheatDecoder.resolveZ80RamAddress,
    );
  }
}

function decodeHandheldTwoRegionRawCheat(
  rawCode: string,
  name: string | undefined,
  systemName: string,
  secondaryTag: string,
  primaryRangeDesc: string,
  secondaryRangeDesc: string,
  resolvePrimary: (rawAddr: number) => { readonly regionId: number; readonly addr: number } | null,
  resolveSecondary: (rawAddr: number) => number | null,
): CheatEntry {
  const trimmed = rawCode.trim();
  if (!trimmed) {
    throw new Error("Cheat code cannot be empty");
  }
  const canonicalCode = trimmed.toUpperCase();
  const secTagUpper = secondaryTag.toUpperCase();

  const makeRamEntry = (
    regionId: number,
    addr: number,
    size: 1 | 2 | 4,
    value: number,
    compare?: number,
  ): CheatEntry => ({
    id: makeCheatId(),
    name:
      name?.trim() ||
      (regionId === 1
        ? `${systemName} ${secTagUpper} $${addr.toString(16).toUpperCase().padStart(4, "0")}`
        : `${systemName} RAM $${addr.toString(16).toUpperCase().padStart(4, "0")}`),
    code: canonicalCode,
    kind: "ram-write",
    enabled: true,
    addr: addr >>> 0,
    size,
    value: value >>> 0,
    bank: regionId,
    ...(compare !== undefined ? { compare: compare >>> 0 } : {}),
  });

  if (!trimmed.includes(":")) {
    const eqIdx = trimmed.indexOf("=");
    if (eqIdx >= 0) {
      const lhs = trimmed.slice(0, eqIdx);
      const rhs = trimmed.slice(eqIdx + 1);
      if (rhs.includes("=")) {
        throw new Error(`Invalid ${systemName} cheat '${rawCode}': unexpected multiple '=' separators`);
      }
      const { value: rawAddr } = parseM68kZ80Hex(lhs);
      const { value, len: vLen } = parseM68kZ80Hex(rhs);
      const size = inferM68kWidthFromHexLen(vLen);
      const resolved = resolvePrimary(rawAddr);
      if (!resolved) {
        throw new Error(
          `${systemName} RAM address 0x${rawAddr.toString(16).toUpperCase()} out of range (${primaryRangeDesc})`,
        );
      }
      return makeRamEntry(resolved.regionId, resolved.addr, size, value);
    }

    const dashIdx = trimmed.indexOf("-");
    if (dashIdx >= 0) {
      const lhs = trimmed.slice(0, dashIdx);
      const rhs = trimmed.slice(dashIdx + 1);
      if (rhs.includes("-")) {
        throw new Error(`Unrecognized ${systemName} cheat format '${rawCode}'`);
      }
      const { value: rawAddr } = parseM68kZ80Hex(lhs);
      const { value, len: vLen } = parseM68kZ80Hex(rhs);
      const size = inferM68kWidthFromHexLen(vLen);
      const resolved = resolvePrimary(rawAddr);
      if (!resolved) {
        throw new Error(
          `${systemName} RAM address 0x${rawAddr.toString(16).toUpperCase()} out of range (${primaryRangeDesc})`,
        );
      }
      return makeRamEntry(resolved.regionId, resolved.addr, size, value);
    }

    // Contiguous 8-hex `AAAAAAVV` shorthand
    if (/^[0-9A-Fa-f]{8}$/.test(trimmed)) {
      const raw = Number.parseInt(trimmed, 16) >>> 0;
      const rawAddr = (raw >>> 8) & 0x00ffffff;
      const value = raw & 0xff;
      const resolved = resolvePrimary(rawAddr);
      if (!resolved) {
        throw new Error(
          `${systemName} RAM address 0x${rawAddr.toString(16).toUpperCase()} out of range (${primaryRangeDesc})`,
        );
      }
      return makeRamEntry(resolved.regionId, resolved.addr, 1, value);
    }

    throw new Error(
      `Unrecognized ${systemName} cheat '${rawCode}'. Expected ADDR:VAL, ADDR=VAL, ADDR-VAL, ADDR:VAL:CMP, ADDR:SIZE:VAL[=CMP], ${secTagUpper}:ADDR:VAL[=CMP], 1:ADDR:SIZE:VAL, or ROM:ADDR:VAL[=CMP].`,
    );
  }

  let mainPart = trimmed;
  let eqCompare: { readonly value: number; readonly len: number } | undefined;
  const eqIdx = trimmed.indexOf("=");
  if (eqIdx >= 0) {
    const rhs = trimmed.slice(eqIdx + 1);
    if (rhs.includes("=") || rhs.includes(":")) {
      throw new Error(`Invalid compare suffix in ${systemName} cheat '${rawCode}'`);
    }
    mainPart = trimmed.slice(0, eqIdx);
    eqCompare = parseM68kZ80Hex(rhs);
  }

  const parts = mainPart.split(":").map((p) => p.trim());
  const headUpper = (parts[0] ?? "").toUpperCase();

  // ROM:ADDR:VAL[=CMP] or ROM:ADDR:SIZE(1|8|U8):VAL[=CMP]
  if (headUpper === "ROM" && (parts.length === 3 || parts.length === 4)) {
    const addr = parseM68kZ80Hex(parts[1]!).value;
    let valTok: string;
    if (parts.length === 4) {
      if (parseExplicitM68kWidth(parts[2]!) !== 1) {
        throw new Error("ROM compare-and-replace cheat width must be 8-bit (1/8/u8)");
      }
      valTok = parts[3]!;
    } else {
      valTok = parts[2]!;
    }
    const value = parseM68kZ80Hex(valTok).value;
    if (value > 0xff) {
      throw new Error("ROM cheat replacement value must fit in u8 (00..=FF)");
    }
    let compare: number | undefined;
    if (eqCompare !== undefined) {
      if (eqCompare.value > 0xff) {
        throw new Error("ROM cheat compare value must fit in u8 (00..=FF)");
      }
      compare = eqCompare.value & 0xff;
    }
    return {
      id: makeCheatId(),
      name: name?.trim() || `${systemName} ROM $${addr.toString(16).toUpperCase().padStart(6, "0")}`,
      code: canonicalCode,
      kind: "rom-compare-replace",
      enabled: true,
      addr: addr >>> 0,
      size: 1,
      value: value & 0xff,
      ...(compare !== undefined ? { compare } : {}),
    };
  }

  const decodeMidLast = (
    regionId: number,
    addr: number,
    mid: string,
    last: string,
  ): CheatEntry => {
    const explicitWidth = parseExplicitM68kWidth(mid);
    if (explicitWidth !== null) {
      const { value } = parseM68kZ80Hex(last);
      validateM68kValueForWidth(value, explicitWidth, "value");
      let compare: number | undefined;
      if (eqCompare !== undefined) {
        validateM68kValueForWidth(eqCompare.value, explicitWidth, "compare");
        compare = eqCompare.value;
      }
      return makeRamEntry(regionId, addr, explicitWidth, value, compare);
    }
    if (eqCompare === undefined) {
      const { value, len: vLen } = parseM68kZ80Hex(mid);
      const { value: cmp, len: cLen } = parseM68kZ80Hex(last);
      const size = inferM68kWidthFromHexLen(Math.max(vLen, cLen));
      return makeRamEntry(regionId, addr, size, value, cmp);
    }
    throw new Error(`Invalid width '${mid}' (expected 8/16/32 or 1/2/4)`);
  };

  if (headUpper === secTagUpper && (parts.length === 2 || parts.length === 3 || parts.length === 4)) {
    const { value: rawAddr } = parseM68kZ80Hex(parts[1]!);
    const addr = resolveSecondary(rawAddr);
    if (addr === null) {
      throw new Error(
        `${systemName} ${secTagUpper} address 0x${rawAddr.toString(16).toUpperCase()} out of range (${secondaryRangeDesc})`,
      );
    }
    if (parts.length === 2) {
      if (eqCompare === undefined) {
        throw new Error(`Missing value in ${systemName} ${secTagUpper} cheat '${rawCode}'`);
      }
      const size = inferM68kWidthFromHexLen(eqCompare.len);
      return makeRamEntry(1, addr, size, eqCompare.value);
    }
    if (parts.length === 3) {
      const { value, len: vLen } = parseM68kZ80Hex(parts[2]!);
      if (eqCompare !== undefined) {
        const size = inferM68kWidthFromHexLen(Math.max(vLen, eqCompare.len));
        return makeRamEntry(1, addr, size, value, eqCompare.value);
      }
      const size = inferM68kWidthFromHexLen(vLen);
      return makeRamEntry(1, addr, size, value);
    }
    return decodeMidLast(1, addr, parts[2]!, parts[3]!);
  }

  if (parts.length === 2) {
    const { value: rawAddr } = parseM68kZ80Hex(parts[0]!);
    const resolved = resolvePrimary(rawAddr);
    if (!resolved) {
      throw new Error(
        `${systemName} RAM address 0x${rawAddr.toString(16).toUpperCase()} out of range (${primaryRangeDesc})`,
      );
    }
    const { value, len: vLen } = parseM68kZ80Hex(parts[1]!);
    if (eqCompare !== undefined) {
      const size = inferM68kWidthFromHexLen(Math.max(vLen, eqCompare.len));
      return makeRamEntry(resolved.regionId, resolved.addr, size, value, eqCompare.value);
    }
    const size = inferM68kWidthFromHexLen(vLen);
    return makeRamEntry(resolved.regionId, resolved.addr, size, value);
  }

  if (parts.length === 3) {
    const { value: rawAddr } = parseM68kZ80Hex(parts[0]!);
    const resolved = resolvePrimary(rawAddr);
    if (!resolved) {
      throw new Error(
        `${systemName} RAM address 0x${rawAddr.toString(16).toUpperCase()} out of range (${primaryRangeDesc})`,
      );
    }
    return decodeMidLast(resolved.regionId, resolved.addr, parts[1]!, parts[2]!);
  }

  if (parts.length === 4) {
    const regVal = parseM68kZ80Hex(parts[0]!).value;
    if (regVal > 0xff) {
      throw new Error("region_id must fit in u8");
    }
    const regionId = regVal & 0xff;
    const { value: rawAddr } = parseM68kZ80Hex(parts[1]!);
    let addr: number;
    if (regionId === 0) {
      const resolved = resolvePrimary(rawAddr);
      if (!resolved || resolved.regionId !== 0) {
        throw new Error(
          `${systemName} RAM address 0x${rawAddr.toString(16).toUpperCase()} out of range (${primaryRangeDesc})`,
        );
      }
      addr = resolved.addr;
    } else if (regionId === 1) {
      const resolvedSec = resolveSecondary(rawAddr);
      if (resolvedSec === null) {
        throw new Error(
          `${systemName} ${secTagUpper} address 0x${rawAddr.toString(16).toUpperCase()} out of range (${secondaryRangeDesc})`,
        );
      }
      addr = resolvedSec;
    } else {
      throw new Error(
        `Unsupported ${systemName} cheat region ${regionId} (expected 0 = Main RAM or 1 = ${secTagUpper})`,
      );
    }
    return decodeMidLast(regionId, addr, parts[2]!, parts[3]!);
  }

  throw new Error(
    `Invalid ${systemName} cheat syntax '${rawCode}' (expected ADDR:VAL, ADDR=VAL, ADDR-VAL, ADDR:VAL:CMP, ADDR:SIZE:VAL[=CMP], ${secTagUpper}:ADDR:VAL[=CMP], REGION:ADDR:SIZE:VAL[=CMP], or ROM:ADDR:VAL[=CMP])`,
  );
}

/**
 * Clean-room Bandai WonderSwan / Color Raw RAM cheat decoder:
 * - Region 0: Internal RAM (`$0000..=$FFFF`: 16 KiB Mono / 64 KiB Color)
 * - Region 1: Cartridge SRAM (`$10000..=$1FFFF` or `SRAM:$0000..=$FFFF`)
 */
export class WsCheatDecoder {
  static resolveRamAddress(rawAddr: number): { readonly regionId: 0 | 1; readonly addr: number } | null {
    const a = rawAddr >>> 0;
    if (a <= 0xffff) {
      return { regionId: 0, addr: a };
    }
    if (a >= 0x10000 && a <= 0x1ffff) {
      return { regionId: 1, addr: a & 0xffff };
    }
    return null;
  }

  static resolveSramAddress(rawAddr: number): number | null {
    const a = rawAddr >>> 0;
    if (a >= 0x10000 && a <= 0x1ffff) {
      return a & 0xffff;
    }
    if (a <= 0xffff) {
      return a;
    }
    return null;
  }

  static decode(rawCode: string, name?: string): CheatEntry {
    return decodeHandheldTwoRegionRawCheat(
      rawCode,
      name,
      "WonderSwan",
      "SRAM",
      "0x0000..=0xFFFF (Internal RAM) or 0x10000..=0x1FFFF (Cart SRAM)",
      "0x10000..=0x1FFFF or 0x0000..=0xFFFF",
      WsCheatDecoder.resolveRamAddress,
      WsCheatDecoder.resolveSramAddress,
    );
  }
}

/**
 * Clean-room SNK Neo Geo Pocket / Color Raw RAM cheat decoder:
 * - Region 0: TLCS-900H 12 KiB Main RAM (`$004000..=$006FFF` or `$0000..=$2FFF` -> `$0000..=$2FFF`)
 * - Region 1: Z80 4 KiB Shared Sound RAM (`$007000..=$007FFF` or `Z80:$0000..=$0FFF` -> `$0000..=$0FFF`)
 */
export class NgpCheatDecoder {
  static resolveRamAddress(rawAddr: number): { readonly regionId: 0 | 1; readonly addr: number } | null {
    const a = rawAddr >>> 0;
    if (a >= 0x004000 && a <= 0x006fff) {
      return { regionId: 0, addr: a - 0x004000 };
    }
    if (a <= 0x2fff) {
      return { regionId: 0, addr: a };
    }
    if (a >= 0x007000 && a <= 0x007fff) {
      return { regionId: 1, addr: a - 0x007000 };
    }
    return null;
  }

  static resolveZ80RamAddress(rawAddr: number): number | null {
    const a = rawAddr >>> 0;
    if (a >= 0x007000 && a <= 0x007fff) {
      return a - 0x007000;
    }
    if (a <= 0x0fff) {
      return a;
    }
    return null;
  }

  static decode(rawCode: string, name?: string): CheatEntry {
    return decodeHandheldTwoRegionRawCheat(
      rawCode,
      name,
      "NGP",
      "Z80",
      "0x004000..=0x006FFF (12 KiB Main RAM), 0x0000..=0x2FFF, or 0x007000..=0x007FFF (4 KiB Z80 RAM)",
      "0x007000..=0x007FFF or 0x0000..=0x0FFF",
      NgpCheatDecoder.resolveRamAddress,
      NgpCheatDecoder.resolveZ80RamAddress,
    );
  }
}

/**
 * Clean-room Nintendo Virtual Boy Raw RAM cheat decoder:
 * - Region 0: V810 64 KiB Work RAM (`$05000000..=$0500FFFF` or `$0000..=$FFFF` -> `$0000..=$FFFF`)
 * - Region 1: Cartridge Battery SRAM (`$06000000..=$0600FFFF` or `SRAM:$0000..=$FFFF` -> `$0000..=$FFFF`)
 */
export class VbCheatDecoder {
  static resolveRamAddress(rawAddr: number): { readonly regionId: 0 | 1; readonly addr: number } | null {
    const a = rawAddr >>> 0;
    if (a >= 0x05000000 && a <= 0x0500ffff) {
      return { regionId: 0, addr: a & 0xffff };
    }
    if (a <= 0xffff) {
      return { regionId: 0, addr: a };
    }
    if (a >= 0x06000000 && a <= 0x0600ffff) {
      return { regionId: 1, addr: a & 0xffff };
    }
    return null;
  }

  static resolveSramAddress(rawAddr: number): number | null {
    const a = rawAddr >>> 0;
    if (a >= 0x06000000 && a <= 0x0600ffff) {
      return a & 0xffff;
    }
    if (a <= 0xffff) {
      return a;
    }
    return null;
  }

  static decode(rawCode: string, name?: string): CheatEntry {
    return decodeHandheldTwoRegionRawCheat(
      rawCode,
      name,
      "Virtual Boy",
      "SRAM",
      "0x05000000..=0x0500FFFF (64 KiB WRAM), 0x0000..=0xFFFF, or 0x06000000..=0x0600FFFF (Cart SRAM)",
      "0x06000000..=0x0600FFFF or 0x0000..=0xFFFF",
      VbCheatDecoder.resolveRamAddress,
      VbCheatDecoder.resolveSramAddress,
    );
  }
}

export const DOS_CHEAT_REGION_RAM = 0 as const;
export const DOS_RAM_MAX_ADDR = 0x03ffffff;
export const FMTOWNS_CHEAT_REGION_RAM = 0 as const;
export const FMTOWNS_RAM_MAX_ADDR = 0x01ffffff;
export const MCD_CHEAT_REGION_MAIN_WRAM = 0 as const;
export const MCD_CHEAT_REGION_PRG_RAM = 1 as const;
export const MCD_CHEAT_REGION_WORD_RAM = 2 as const;

function decodeSingleRegionRawCheat(
  rawCode: string,
  name: string | undefined,
  systemName: string,
  regionId: number,
  maxAddr: number,
  rangeDesc: string,
): CheatEntry {
  const trimmed = rawCode.trim();
  if (!trimmed) {
    throw new Error(`${systemName} cheat code cannot be empty`);
  }
  const canonicalCode = trimmed.toUpperCase();
  const validateAddr = (rawAddr: number): number => {
    const a = rawAddr >>> 0;
    if (a <= maxAddr) {
      return a;
    }
    throw new Error(
      `${systemName} RAM address 0x${a.toString(16).toUpperCase().padStart(8, "0")} out of range (${rangeDesc})`,
    );
  };
  const makeEntry = (
    addr: number,
    size: 1 | 2 | 4,
    value: number,
    compare?: number,
  ): CheatEntry => ({
    id: makeCheatId(),
    name: name?.trim() || `${systemName} RAM $${addr.toString(16).toUpperCase().padStart(6, "0")}`,
    code: canonicalCode,
    kind: "ram-write",
    enabled: true,
    addr: addr >>> 0,
    size,
    value: value >>> 0,
    bank: regionId,
    ...(compare !== undefined ? { compare: compare >>> 0 } : {}),
  });

  if (!trimmed.includes(":")) {
    const eqIdx = trimmed.indexOf("=");
    if (eqIdx >= 0) {
      const lhs = trimmed.slice(0, eqIdx);
      const rhs = trimmed.slice(eqIdx + 1);
      if (rhs.includes("=")) {
        throw new Error(
          `Invalid ${systemName} cheat '${rawCode}': unexpected multiple '=' separators`,
        );
      }
      const addr = validateAddr(parseM68kZ80Hex(lhs).value);
      const { value, len } = parseM68kZ80Hex(rhs);
      const size = inferM68kWidthFromHexLen(len);
      return makeEntry(addr, size, value);
    }

    const dashIdx = trimmed.indexOf("-");
    if (dashIdx >= 0) {
      const lhs = trimmed.slice(0, dashIdx);
      const rhs = trimmed.slice(dashIdx + 1);
      if (rhs.includes("-")) {
        throw new Error(`Unsupported ${systemName} cheat format '${rawCode}'`);
      }
      const addr = validateAddr(parseM68kZ80Hex(lhs).value);
      const { value, len } = parseM68kZ80Hex(rhs);
      const size = inferM68kWidthFromHexLen(len);
      return makeEntry(addr, size, value);
    }

    if (/^[0-9A-Fa-f]{8}$/.test(trimmed)) {
      const raw = Number.parseInt(trimmed, 16) >>> 0;
      const addr = validateAddr((raw >>> 8) & 0x00ffffff);
      const value = raw & 0xff;
      return makeEntry(addr, 1, value);
    }

    throw new Error(`Unsupported ${systemName} cheat format '${rawCode}'`);
  }

  let mainPart = trimmed;
  let eqCompare: { readonly value: number; readonly len: number } | null = null;
  const eqIdx = trimmed.indexOf("=");
  if (eqIdx >= 0) {
    mainPart = trimmed.slice(0, eqIdx);
    const rhs = trimmed.slice(eqIdx + 1);
    if (rhs.includes("=") || rhs.includes(":")) {
      throw new Error(`Invalid compare suffix in ${systemName} cheat '${rawCode}'`);
    }
    eqCompare = parseM68kZ80Hex(rhs);
  }

  const decodeMidLast = (addr: number, mid: string, last: string): CheatEntry => {
    const explicit = parseExplicitM68kWidth(mid);
    if (explicit !== null) {
      const { value } = parseM68kZ80Hex(last);
      validateM68kValueForWidth(value, explicit, "value");
      let compare: number | undefined;
      if (eqCompare !== null) {
        validateM68kValueForWidth(eqCompare.value, explicit, "compare");
        compare = eqCompare.value;
      }
      return makeEntry(addr, explicit, value, compare);
    }
    if (eqCompare === null) {
      const v = parseM68kZ80Hex(mid);
      const c = parseM68kZ80Hex(last);
      const size = inferM68kWidthFromHexLen(Math.max(v.len, c.len));
      return makeEntry(addr, size, v.value, c.value);
    }
    throw new Error(`Invalid width '${mid}' (expected 8/16/32 or 1/2/4)`);
  };

  const parts = mainPart.split(":").map((p) => p.trim());
  const firstUpper = parts[0]?.toUpperCase() ?? "";

  if (parts.length === 2 && firstUpper === "RAM") {
    if (eqCompare === null) {
      throw new Error(`Missing value in ${systemName} RAM cheat '${rawCode}'`);
    }
    const addr = validateAddr(parseM68kZ80Hex(parts[1]!).value);
    const size = inferM68kWidthFromHexLen(eqCompare.len);
    return makeEntry(addr, size, eqCompare.value);
  }

  if (parts.length === 3 && firstUpper === "RAM") {
    const addr = validateAddr(parseM68kZ80Hex(parts[1]!).value);
    const v = parseM68kZ80Hex(parts[2]!);
    if (eqCompare !== null) {
      const size = inferM68kWidthFromHexLen(Math.max(v.len, eqCompare.len));
      return makeEntry(addr, size, v.value, eqCompare.value);
    }
    const size = inferM68kWidthFromHexLen(v.len);
    return makeEntry(addr, size, v.value);
  }

  if (parts.length === 4 && firstUpper === "RAM") {
    const addr = validateAddr(parseM68kZ80Hex(parts[1]!).value);
    return decodeMidLast(addr, parts[2]!, parts[3]!);
  }

  if (parts.length === 2) {
    const addr = validateAddr(parseM68kZ80Hex(parts[0]!).value);
    const v = parseM68kZ80Hex(parts[1]!);
    if (eqCompare !== null) {
      const size = inferM68kWidthFromHexLen(Math.max(v.len, eqCompare.len));
      return makeEntry(addr, size, v.value, eqCompare.value);
    }
    const size = inferM68kWidthFromHexLen(v.len);
    return makeEntry(addr, size, v.value);
  }

  if (parts.length === 3) {
    const addr = validateAddr(parseM68kZ80Hex(parts[0]!).value);
    return decodeMidLast(addr, parts[1]!, parts[2]!);
  }

  if (parts.length === 4) {
    const regVal = parseM68kZ80Hex(parts[0]!).value;
    if (regVal > 0xff) {
      throw new Error("region_id must fit in u8");
    }
    if (regVal !== regionId) {
      throw new Error(
        `Unsupported ${systemName} cheat region ${regVal} (expected ${regionId} = Main RAM)`,
      );
    }
    const addr = validateAddr(parseM68kZ80Hex(parts[1]!).value);
    return decodeMidLast(addr, parts[2]!, parts[3]!);
  }

  throw new Error(
    `Invalid ${systemName} cheat syntax '${rawCode}' (expected ADDR:VAL, ADDR=VAL, ADDR-VAL, ADDR:VAL:CMP, ADDR:SIZE:VAL[=CMP], RAM:ADDR:VAL[=CMP], or 0:ADDR:SIZE:VAL[=CMP])`,
  );
}

/**
 * Clean-room IBM PC / MS-DOS Raw RAM cheat decoder matching Rust
 * `crates/core/runtime/src/cheat_p19.rs::DosCheatDecoder` 1:1:
 * - Region 0 ONLY: Conventional + Extended RAM (`0x00000000..=0x03FFFFFF`, up to 64 MiB).
 */
export class DosCheatDecoder {
  static resolveRamAddress(rawAddr: number): { readonly regionId: 0; readonly addr: number } | null {
    const a = rawAddr >>> 0;
    if (a <= DOS_RAM_MAX_ADDR) {
      return { regionId: DOS_CHEAT_REGION_RAM, addr: a };
    }
    return null;
  }

  static realModeLinear(seg: number, off: number): number {
    return (((seg & 0xffff) << 4) + (off & 0xffff)) >>> 0;
  }

  static decode(rawCode: string, name?: string): CheatEntry {
    return decodeSingleRegionRawCheat(
      rawCode,
      name,
      "DOS",
      DOS_CHEAT_REGION_RAM,
      DOS_RAM_MAX_ADDR,
      "0x00000000..=0x03FFFFFF (64 MiB Main RAM)",
    );
  }
}

/**
 * Clean-room Fujitsu FM Towns Raw RAM cheat decoder matching Rust
 * `crates/core/runtime/src/cheat_p19.rs::FmTownsCheatDecoder` 1:1:
 * - Region 0 ONLY: 80386DX Main RAM (`0x00000000..=0x01FFFFFF`, up to 32 MiB).
 */
export class FmTownsCheatDecoder {
  static resolveRamAddress(rawAddr: number): { readonly regionId: 0; readonly addr: number } | null {
    const a = rawAddr >>> 0;
    if (a <= FMTOWNS_RAM_MAX_ADDR) {
      return { regionId: FMTOWNS_CHEAT_REGION_RAM, addr: a };
    }
    return null;
  }

  static decode(rawCode: string, name?: string): CheatEntry {
    return decodeSingleRegionRawCheat(
      rawCode,
      name,
      "FM Towns",
      FMTOWNS_CHEAT_REGION_RAM,
      FMTOWNS_RAM_MAX_ADDR,
      "0x00000000..=0x01FFFFFF (32 MiB Main RAM)",
    );
  }
}

export type McdActionReplayCondOp = "eq" | "ne" | "lt" | "gt";

export interface McdActionReplayCondition {
  readonly regionId: 0 | 1 | 2;
  readonly addr: number;
  readonly size: 1 | 2 | 4;
  readonly op: McdActionReplayCondOp;
  readonly expected: number;
}

export interface McdActionReplayStep {
  readonly conditions: readonly McdActionReplayCondition[];
  readonly regionId: 0 | 1 | 2;
  readonly addr: number;
  readonly size: 1 | 2 | 4;
  readonly value: number;
}

export interface McdActionReplayProgram {
  readonly normalizedCode: string;
  readonly steps: readonly McdActionReplayStep[];
}

/**
 * Clean-room Sega Mega-CD / Sega CD Action Replay, PAR, and Multi-Region Raw RAM decoder
 * matching Rust `crates/core/runtime/src/cheat_p19.rs::McdActionReplayDecoder` 1:1:
 * - Region 0 (`MAIN:` / `WRAM:`): Main 68k 64 KiB Work RAM (`$FF0000..=$FFFFFF` or `$0000..=$FFFF`)
 * - Region 1 (`PRG:`): Sub 68k 512 KiB PRG-RAM (`$000000..=$07FFFF`)
 * - Region 2 (`WORD:`): Shared 256 KiB Word RAM (`$200000..=$23FFFF`, `$080000..=$0BFFFF`,
 *   `$0C0000..=$0DFFFF` 1M window `& 0x1FFFF`, or `$00000..=$3FFFF`)
 * - 6/8-hex PAR (`AAAAAA:VVVV` / `AAAAAA:VV` / `AAAAAAAA:VVVVVVVV`, `:` or `-`) resolved via 24-bit bus addr
 * - 12-hex Action Replay (`10/00/30` bus addr24, `11/01/31` PRG-RAM, `12/02/32` Word RAM,
 *   `D0..D3` 16-bit BE & `E0/E1` 8-bit conditionals)
 */
export class McdCheatDecoder {
  static resolveMainWramAddress(rawAddr: number): number | null {
    const a = rawAddr >>> 0;
    if (a >= 0xff0000 && a <= 0xffffff) return a & 0xffff;
    if (a <= 0xffff) return a;
    return null;
  }

  static resolvePrgRamAddress(rawAddr: number): number | null {
    const a = rawAddr >>> 0;
    if (a <= 0x7ffff) return a & 0x7ffff;
    return null;
  }

  static resolveWordRamAddress(rawAddr: number): number | null {
    const a = rawAddr >>> 0;
    if ((a >= 0x200000 && a <= 0x23ffff) || (a >= 0x080000 && a <= 0x0bffff)) {
      return a & 0x3ffff;
    }
    if (a >= 0x0c0000 && a <= 0x0dffff) {
      return a & 0x1ffff;
    }
    if (a <= 0x3ffff) {
      return a;
    }
    return null;
  }

  static resolveRamAddress(rawAddr: number): { readonly regionId: 0 | 1 | 2; readonly addr: number } | null {
    const a = rawAddr >>> 0;
    if (a >= 0xff0000 && a <= 0xffffff) {
      return { regionId: MCD_CHEAT_REGION_MAIN_WRAM, addr: a & 0xffff };
    }
    if ((a >= 0x200000 && a <= 0x23ffff) || (a >= 0x080000 && a <= 0x0bffff)) {
      return { regionId: MCD_CHEAT_REGION_WORD_RAM, addr: a & 0x3ffff };
    }
    if (a >= 0x0c0000 && a <= 0x0dffff) {
      return { regionId: MCD_CHEAT_REGION_WORD_RAM, addr: a & 0x1ffff };
    }
    if (a > 0xffff && a <= 0x7ffff) {
      return { regionId: MCD_CHEAT_REGION_PRG_RAM, addr: a & 0x7ffff };
    }
    if (a <= 0xffff) {
      return { regionId: MCD_CHEAT_REGION_MAIN_WRAM, addr: a };
    }
    return null;
  }

  static resolveBusAddr24(addr24: number): { readonly regionId: 0 | 1 | 2; readonly addr: number } | null {
    const a = addr24 >>> 0;
    if (a >= 0xff0000 && a <= 0xffffff) {
      return { regionId: MCD_CHEAT_REGION_MAIN_WRAM, addr: a & 0xffff };
    }
    if (a <= 0x7ffff) {
      return { regionId: MCD_CHEAT_REGION_PRG_RAM, addr: a & 0x7ffff };
    }
    if ((a >= 0x200000 && a <= 0x23ffff) || (a >= 0x080000 && a <= 0x0bffff)) {
      return { regionId: MCD_CHEAT_REGION_WORD_RAM, addr: a & 0x3ffff };
    }
    if (a >= 0x0c0000 && a <= 0x0dffff) {
      return { regionId: MCD_CHEAT_REGION_WORD_RAM, addr: a & 0x1ffff };
    }
    return null;
  }

  static looksLikeMcdPar(rawCode: string): boolean {
    const trimmed = rawCode.trim();
    if (trimmed.includes("=") || trimmed.includes("\n") || trimmed.includes(";")) {
      return false;
    }
    const sepIdx = trimmed.includes(":") ? trimmed.indexOf(":") : trimmed.indexOf("-");
    if (sepIdx <= 0) return false;
    const lhs = trimmed.slice(0, sepIdx).trim();
    const rhs = trimmed.slice(sepIdx + 1).trim();
    const validPair =
      (lhs.length === 6 && (rhs.length === 2 || rhs.length === 4)) ||
      (lhs.length === 8 && (rhs.length === 2 || rhs.length === 4 || rhs.length === 8));
    return validPair && /^[0-9A-Fa-f]+$/.test(lhs) && /^[0-9A-Fa-f]+$/.test(rhs);
  }

  private static decodeMcdPar(rawCode: string, name?: string): CheatEntry {
    const trimmed = rawCode.trim();
    const sepIdx = trimmed.includes(":") ? trimmed.indexOf(":") : trimmed.indexOf("-");
    if (sepIdx <= 0) {
      throw new Error(
        `Invalid Mega-CD PAR code '${rawCode}' (expected AAAAAA:VVVV or AAAAAA:VV)`,
      );
    }
    const lhs = trimmed.slice(0, sepIdx).trim();
    const rhs = trimmed.slice(sepIdx + 1).trim();
    if (!/^[0-9A-Fa-f]+$/.test(lhs) || !/^[0-9A-Fa-f]+$/.test(rhs)) {
      throw new Error(`Invalid Mega-CD PAR hex in '${rawCode}'`);
    }
    const rawAddr = Number.parseInt(lhs, 16) >>> 0;
    const value = Number.parseInt(rhs, 16) >>> 0;
    const size: 1 | 2 | 4 = rhs.length === 2 ? 1 : rhs.length === 4 ? 2 : 4;
    const resolved = McdCheatDecoder.resolveBusAddr24(rawAddr);
    if (!resolved) {
      throw new Error(
        `Mega-CD PAR address 0x${rawAddr.toString(16).toUpperCase().padStart(6, "0")} out of Main WRAM (0xFF0000..=0xFFFFFF), PRG-RAM (0x000000..=0x07FFFF), and Word RAM (0x200000..=0x23FFFF / 0x080000..=0x0DFFFF) ranges`,
      );
    }
    const regionLabel =
      resolved.regionId === 0 ? "MAIN" : resolved.regionId === 1 ? "PRG" : "WORD";
    return {
      id: makeCheatId(),
      name:
        name?.trim() ||
        `Mega-CD ${regionLabel} $${resolved.addr.toString(16).toUpperCase().padStart(5, "0")}`,
      code: trimmed.toUpperCase(),
      kind: "ram-write",
      enabled: true,
      addr: resolved.addr,
      size,
      value,
      bank: resolved.regionId,
    };
  }

  private static decodeRawColon(rawCode: string, name?: string): CheatEntry {
    const trimmed = rawCode.trim();
    const canonicalCode = trimmed.toUpperCase();
    let mainPart = trimmed;
    let eqCompare: { readonly value: number; readonly len: number } | null = null;
    const eqIdx = trimmed.indexOf("=");
    if (eqIdx >= 0) {
      mainPart = trimmed.slice(0, eqIdx);
      const rhs = trimmed.slice(eqIdx + 1);
      if (rhs.includes("=") || rhs.includes(":")) {
        throw new Error(`Invalid compare suffix in Mega-CD cheat '${rawCode}'`);
      }
      eqCompare = parseM68kZ80Hex(rhs);
    }

    const makeEntry = (
      regionId: 0 | 1 | 2,
      addr: number,
      size: 1 | 2 | 4,
      value: number,
      compare?: number,
    ): CheatEntry => {
      const tag = regionId === 0 ? "MAIN" : regionId === 1 ? "PRG" : "WORD";
      return {
        id: makeCheatId(),
        name:
          name?.trim() || `Mega-CD ${tag} $${addr.toString(16).toUpperCase().padStart(5, "0")}`,
        code: canonicalCode,
        kind: "ram-write",
        enabled: true,
        addr: addr >>> 0,
        size,
        value: value >>> 0,
        bank: regionId,
        ...(compare !== undefined ? { compare: compare >>> 0 } : {}),
      };
    };

    const decodeMidLast = (
      regionId: 0 | 1 | 2,
      addr: number,
      mid: string,
      last: string,
    ): CheatEntry => {
      const explicit = parseExplicitM68kWidth(mid);
      if (explicit !== null) {
        const { value } = parseM68kZ80Hex(last);
        validateM68kValueForWidth(value, explicit, "value");
        let compare: number | undefined;
        if (eqCompare !== null) {
          validateM68kValueForWidth(eqCompare.value, explicit, "compare");
          compare = eqCompare.value;
        }
        return makeEntry(regionId, addr, explicit, value, compare);
      }
      if (eqCompare === null) {
        const v = parseM68kZ80Hex(mid);
        const c = parseM68kZ80Hex(last);
        const size = inferM68kWidthFromHexLen(Math.max(v.len, c.len));
        return makeEntry(regionId, addr, size, v.value, c.value);
      }
      throw new Error(`Invalid width '${mid}' (expected 8/16/32 or 1/2/4)`);
    };

    const resolveTagged = (
      tag: string,
      rawAddr: number,
    ): { readonly regionId: 0 | 1 | 2; readonly addr: number } => {
      const upper = tag.toUpperCase();
      if (upper === "MAIN" || upper === "WRAM") {
        const addr = McdCheatDecoder.resolveMainWramAddress(rawAddr);
        if (addr === null) {
          throw new Error(
            `Mega-CD Main WRAM address 0x${(rawAddr >>> 0).toString(16).toUpperCase().padStart(6, "0")} out of range (0xFF0000..=0xFFFFFF or 0x0000..=0xFFFF)`,
          );
        }
        return { regionId: MCD_CHEAT_REGION_MAIN_WRAM, addr };
      }
      if (upper === "PRG") {
        const addr = McdCheatDecoder.resolvePrgRamAddress(rawAddr);
        if (addr === null) {
          throw new Error(
            `Mega-CD PRG-RAM address 0x${(rawAddr >>> 0).toString(16).toUpperCase().padStart(6, "0")} out of range (0x000000..=0x07FFFF)`,
          );
        }
        return { regionId: MCD_CHEAT_REGION_PRG_RAM, addr };
      }
      if (upper === "WORD") {
        const addr = McdCheatDecoder.resolveWordRamAddress(rawAddr);
        if (addr === null) {
          throw new Error(
            `Mega-CD Word RAM address 0x${(rawAddr >>> 0).toString(16).toUpperCase().padStart(6, "0")} out of range (0x200000..=0x23FFFF, 0x080000..=0x0DFFFF, or 0x00000..=0x3FFFF)`,
          );
        }
        return { regionId: MCD_CHEAT_REGION_WORD_RAM, addr };
      }
      throw new Error(`Unsupported Mega-CD cheat tag '${tag}' (expected MAIN, WRAM, PRG, or WORD)`);
    };

    const parts = mainPart.split(":").map((p) => p.trim());
    const firstUpper = parts[0]?.toUpperCase() ?? "";
    const isTag =
      firstUpper === "MAIN" ||
      firstUpper === "WRAM" ||
      firstUpper === "PRG" ||
      firstUpper === "WORD";

    if (parts.length === 2 && isTag) {
      if (eqCompare === null) {
        throw new Error(`Missing value in Mega-CD ${parts[0]} cheat '${rawCode}'`);
      }
      const { regionId, addr } = resolveTagged(parts[0]!, parseM68kZ80Hex(parts[1]!).value);
      const size = inferM68kWidthFromHexLen(eqCompare.len);
      return makeEntry(regionId, addr, size, eqCompare.value);
    }

    if (parts.length === 3 && isTag) {
      const { regionId, addr } = resolveTagged(parts[0]!, parseM68kZ80Hex(parts[1]!).value);
      const v = parseM68kZ80Hex(parts[2]!);
      if (eqCompare !== null) {
        const size = inferM68kWidthFromHexLen(Math.max(v.len, eqCompare.len));
        return makeEntry(regionId, addr, size, v.value, eqCompare.value);
      }
      const size = inferM68kWidthFromHexLen(v.len);
      return makeEntry(regionId, addr, size, v.value);
    }

    if (parts.length === 4 && isTag) {
      const { regionId, addr } = resolveTagged(parts[0]!, parseM68kZ80Hex(parts[1]!).value);
      return decodeMidLast(regionId, addr, parts[2]!, parts[3]!);
    }

    if (parts.length === 2) {
      const rawAddr = parseM68kZ80Hex(parts[0]!).value;
      const resolved = McdCheatDecoder.resolveRamAddress(rawAddr);
      if (!resolved) {
        throw new Error(
          `Mega-CD RAM address 0x${rawAddr.toString(16).toUpperCase().padStart(6, "0")} out of Main WRAM / PRG-RAM / Word RAM ranges`,
        );
      }
      const v = parseM68kZ80Hex(parts[1]!);
      if (eqCompare !== null) {
        const size = inferM68kWidthFromHexLen(Math.max(v.len, eqCompare.len));
        return makeEntry(resolved.regionId, resolved.addr, size, v.value, eqCompare.value);
      }
      const size = inferM68kWidthFromHexLen(v.len);
      return makeEntry(resolved.regionId, resolved.addr, size, v.value);
    }

    if (parts.length === 3) {
      const rawAddr = parseM68kZ80Hex(parts[0]!).value;
      const resolved = McdCheatDecoder.resolveRamAddress(rawAddr);
      if (!resolved) {
        throw new Error(
          `Mega-CD RAM address 0x${rawAddr.toString(16).toUpperCase().padStart(6, "0")} out of Main WRAM / PRG-RAM / Word RAM ranges`,
        );
      }
      return decodeMidLast(resolved.regionId, resolved.addr, parts[1]!, parts[2]!);
    }

    if (parts.length === 4) {
      const regVal = parseM68kZ80Hex(parts[0]!).value;
      if (regVal > 0xff) {
        throw new Error("region_id must fit in u8");
      }
      const rawAddr = parseM68kZ80Hex(parts[1]!).value;
      let regionId: 0 | 1 | 2;
      let addr: number | null;
      if (regVal === MCD_CHEAT_REGION_MAIN_WRAM) {
        regionId = MCD_CHEAT_REGION_MAIN_WRAM;
        addr = McdCheatDecoder.resolveMainWramAddress(rawAddr);
      } else if (regVal === MCD_CHEAT_REGION_PRG_RAM) {
        regionId = MCD_CHEAT_REGION_PRG_RAM;
        addr = McdCheatDecoder.resolvePrgRamAddress(rawAddr);
      } else if (regVal === MCD_CHEAT_REGION_WORD_RAM) {
        regionId = MCD_CHEAT_REGION_WORD_RAM;
        addr = McdCheatDecoder.resolveWordRamAddress(rawAddr);
      } else {
        throw new Error(
          `Unsupported Mega-CD cheat region ${regVal} (expected 0 = Main WRAM, 1 = PRG-RAM, or 2 = Word RAM)`,
        );
      }
      if (addr === null) {
        throw new Error(
          `Mega-CD region ${regionId} address 0x${rawAddr.toString(16).toUpperCase().padStart(6, "0")} out of range`,
        );
      }
      return decodeMidLast(regionId, addr, parts[2]!, parts[3]!);
    }

    throw new Error(`Invalid Mega-CD cheat syntax '${rawCode}'`);
  }

  /**
   * Parses a Mega-CD 12-hex Action Replay script, 6/8-hex PAR, or Raw Main/PRG/Word RAM cheat
   * into an executable Big-Endian program matching Rust `McdActionReplayDecoder::parse_program`.
   */
  static decodeProgram(rawCode: string): McdActionReplayProgram {
    const trimmed = rawCode.trim();
    if (!trimmed) {
      throw new Error("Mega-CD cheat code cannot be empty");
    }
    if (McdCheatDecoder.looksLikeMcdPar(trimmed)) {
      const entry = McdCheatDecoder.decodeMcdPar(trimmed);
      return {
        normalizedCode: entry.code,
        steps: [
          {
            conditions: [],
            regionId: (entry.bank ?? 0) as 0 | 1 | 2,
            addr: entry.addr,
            size: entry.size,
            value: entry.value,
          },
        ],
      };
    }
    if (trimmed.includes(":")) {
      const entry = McdCheatDecoder.decodeRawColon(trimmed);
      const regionId = (entry.bank ?? 0) as 0 | 1 | 2;
      return {
        normalizedCode: entry.code,
        steps: [
          {
            conditions:
              entry.compare !== undefined
                ? [
                    {
                      regionId,
                      addr: entry.addr,
                      size: entry.size,
                      op: "eq",
                      expected: entry.compare,
                    },
                  ]
                : [],
            regionId,
            addr: entry.addr,
            size: entry.size,
            value: entry.value,
          },
        ],
      };
    }

    const pairs = tokenizePsxGameSharkLines(trimmed);
    const normalizedCode = pairs.map((p) => `${p[2]} ${p[3]}`).join("\n");
    const steps: McdActionReplayStep[] = [];
    let pendingConds: McdActionReplayCondition[] = [];

    for (let i = 0; i < pairs.length; i++) {
      const [w0, w1, w0Hex, w1Hex] = pairs[i]!;
      const tt = (w0 >>> 24) & 0xff;
      const addr24 = w0 & 0x00ffffff;

      if (tt === 0x10 || tt === 0x00) {
        const resolved = McdCheatDecoder.resolveBusAddr24(addr24);
        if (!resolved) {
          throw new Error(
            `Mega-CD Action Replay address '${w0Hex} ${w1Hex}' out of Main WRAM / PRG-RAM / Word RAM range`,
          );
        }
        steps.push({
          conditions: pendingConds,
          regionId: resolved.regionId,
          addr: (resolved.addr & ~1) >>> 0,
          size: 2,
          value: w1 & 0xffff,
        });
        pendingConds = [];
        continue;
      }
      if (tt === 0x30) {
        const resolved = McdCheatDecoder.resolveBusAddr24(addr24);
        if (!resolved) {
          throw new Error(
            `Mega-CD Action Replay address '${w0Hex} ${w1Hex}' out of Main WRAM / PRG-RAM / Word RAM range`,
          );
        }
        steps.push({
          conditions: pendingConds,
          regionId: resolved.regionId,
          addr: resolved.addr,
          size: 1,
          value: w1 & 0xff,
        });
        pendingConds = [];
        continue;
      }
      if (tt === 0x11 || tt === 0x01) {
        const off = McdCheatDecoder.resolvePrgRamAddress(addr24);
        if (off === null) {
          throw new Error(
            `Mega-CD Action Replay PRG-RAM address '${w0Hex} ${w1Hex}' out of 512 KiB range (0x000000..=0x07FFFF)`,
          );
        }
        steps.push({
          conditions: pendingConds,
          regionId: MCD_CHEAT_REGION_PRG_RAM,
          addr: (off & ~1) >>> 0,
          size: 2,
          value: w1 & 0xffff,
        });
        pendingConds = [];
        continue;
      }
      if (tt === 0x31) {
        const off = McdCheatDecoder.resolvePrgRamAddress(addr24);
        if (off === null) {
          throw new Error(
            `Mega-CD Action Replay PRG-RAM address '${w0Hex} ${w1Hex}' out of 512 KiB range (0x000000..=0x07FFFF)`,
          );
        }
        steps.push({
          conditions: pendingConds,
          regionId: MCD_CHEAT_REGION_PRG_RAM,
          addr: off,
          size: 1,
          value: w1 & 0xff,
        });
        pendingConds = [];
        continue;
      }
      if (tt === 0x12 || tt === 0x02) {
        const off = McdCheatDecoder.resolveWordRamAddress(addr24);
        if (off === null) {
          throw new Error(
            `Mega-CD Action Replay Word RAM address '${w0Hex} ${w1Hex}' out of 256 KiB range`,
          );
        }
        steps.push({
          conditions: pendingConds,
          regionId: MCD_CHEAT_REGION_WORD_RAM,
          addr: (off & ~1) >>> 0,
          size: 2,
          value: w1 & 0xffff,
        });
        pendingConds = [];
        continue;
      }
      if (tt === 0x32) {
        const off = McdCheatDecoder.resolveWordRamAddress(addr24);
        if (off === null) {
          throw new Error(
            `Mega-CD Action Replay Word RAM address '${w0Hex} ${w1Hex}' out of 256 KiB range`,
          );
        }
        steps.push({
          conditions: pendingConds,
          regionId: MCD_CHEAT_REGION_WORD_RAM,
          addr: off,
          size: 1,
          value: w1 & 0xff,
        });
        pendingConds = [];
        continue;
      }
      if (tt >= 0xd0 && tt <= 0xd3) {
        const resolved = McdCheatDecoder.resolveBusAddr24(addr24);
        if (!resolved) {
          throw new Error(
            `Mega-CD Action Replay conditional address '${w0Hex} ${w1Hex}' out of Main WRAM / PRG-RAM / Word RAM range`,
          );
        }
        const op: McdActionReplayCondOp =
          tt === 0xd0 ? "eq" : tt === 0xd1 ? "ne" : tt === 0xd2 ? "lt" : "gt";
        pendingConds.push({
          regionId: resolved.regionId,
          addr: (resolved.addr & ~1) >>> 0,
          size: 2,
          op,
          expected: w1 & 0xffff,
        });
        continue;
      }
      if (tt === 0xe0 || tt === 0xe1) {
        const resolved = McdCheatDecoder.resolveBusAddr24(addr24);
        if (!resolved) {
          throw new Error(
            `Mega-CD Action Replay conditional address '${w0Hex} ${w1Hex}' out of Main WRAM / PRG-RAM / Word RAM range`,
          );
        }
        pendingConds.push({
          regionId: resolved.regionId,
          addr: resolved.addr,
          size: 1,
          op: tt === 0xe0 ? "eq" : "ne",
          expected: w1 & 0xff,
        });
        continue;
      }
      throw new Error(
        `Unsupported Mega-CD Action Replay opcode 0x${tt.toString(16).toUpperCase().padStart(2, "0")} in '${w0Hex} ${w1Hex}'`,
      );
    }

    if (pendingConds.length > 0) {
      throw new Error(
        `Mega-CD Action Replay conditional code '${normalizedCode}' has no following write operation`,
      );
    }
    if (steps.length === 0) {
      throw new Error(`Mega-CD Action Replay script '${rawCode}' produced no write operations`);
    }
    return { normalizedCode, steps };
  }

  /**
   * Executes a decoded Mega-CD Action Replay program in Big-Endian 68000 byte order against
   * Main 68k WRAM (region 0), Sub 68k PRG-RAM (region 1), and Shared Word RAM (region 2).
   */
  static applyToRam(
    program: McdActionReplayProgram,
    mainWram: Uint8Array,
    prgRam: Uint8Array = new Uint8Array(0),
    wordRam: Uint8Array = new Uint8Array(0),
  ): number {
    const bankFor = (regionId: 0 | 1 | 2): Uint8Array =>
      regionId === 0 ? mainWram : regionId === 1 ? prgRam : wordRam;
    const readBe = (buf: Uint8Array, addr: number, size: 1 | 2 | 4): number | null => {
      if (addr + size > buf.byteLength) return null;
      if (size === 1) return buf[addr]!;
      if (size === 2) return ((buf[addr]! << 8) | buf[addr + 1]!) >>> 0;
      return (
        ((buf[addr]! << 24) |
          (buf[addr + 1]! << 16) |
          (buf[addr + 2]! << 8) |
          buf[addr + 3]!) >>>
        0
      );
    };
    const writeBe = (buf: Uint8Array, addr: number, value: number, size: 1 | 2 | 4): boolean => {
      if (addr + size > buf.byteLength) return false;
      if (size === 1) {
        buf[addr] = value & 0xff;
      } else if (size === 2) {
        buf[addr] = (value >>> 8) & 0xff;
        buf[addr + 1] = value & 0xff;
      } else {
        buf[addr] = (value >>> 24) & 0xff;
        buf[addr + 1] = (value >>> 16) & 0xff;
        buf[addr + 2] = (value >>> 8) & 0xff;
        buf[addr + 3] = value & 0xff;
      }
      return true;
    };

    let writes = 0;
    for (const step of program.steps) {
      let ok = true;
      for (const cond of step.conditions) {
        const cur = readBe(bankFor(cond.regionId), cond.addr, cond.size);
        if (cur === null) {
          ok = false;
          break;
        }
        if (cond.op === "eq" && cur !== cond.expected) ok = false;
        else if (cond.op === "ne" && cur === cond.expected) ok = false;
        else if (cond.op === "lt" && !(cur < cond.expected)) ok = false;
        else if (cond.op === "gt" && !(cur > cond.expected)) ok = false;
        if (!ok) break;
      }
      if (!ok) continue;
      if (writeBe(bankFor(step.regionId), step.addr, step.value, step.size)) {
        writes++;
      }
    }
    return writes;
  }

  static decode(rawCode: string, name?: string): CheatEntry {
    const trimmed = rawCode.trim();
    if (!trimmed) {
      throw new Error("Mega-CD cheat code cannot be empty");
    }
    if (McdCheatDecoder.looksLikeMcdPar(trimmed)) {
      return McdCheatDecoder.decodeMcdPar(trimmed, name);
    }
    if (trimmed.includes(":")) {
      return McdCheatDecoder.decodeRawColon(trimmed, name);
    }
    const prog = McdCheatDecoder.decodeProgram(trimmed);
    const first = prog.steps[0]!;
    const firstCond = first.conditions[0];
    const compare =
      first.conditions.length === 1 &&
      firstCond?.op === "eq" &&
      firstCond.regionId === first.regionId &&
      firstCond.addr === first.addr &&
      firstCond.size === first.size
        ? firstCond.expected
        : undefined;
    const regionLabel =
      first.regionId === 0 ? "MAIN" : first.regionId === 1 ? "PRG" : "WORD";
    return {
      id: makeCheatId(),
      name:
        name?.trim() ||
        `Mega-CD AR ${regionLabel} $${first.addr.toString(16).toUpperCase().padStart(5, "0")}`,
      code: prog.normalizedCode,
      kind: "ram-write",
      enabled: true,
      addr: first.addr,
      size: first.size,
      value: first.value,
      bank: first.regionId,
      ...(compare !== undefined ? { compare } : {}),
    };
  }
}

export const McdActionReplayDecoder = McdCheatDecoder;

// ---------------------------------------------------------------------------
// Phase 20: Commodore 64 & Commodore Amiga 500/1200 Cheat Decoders
// ---------------------------------------------------------------------------

export const C64_CHEAT_REGION_RAM = 0 as const;
export const C64_RAM_MAX_ADDR = 0xffff;

export const AMIGA_CHEAT_REGION_CHIP_RAM = 0 as const;
export const AMIGA_CHEAT_REGION_FAST_RAM = 1 as const;
export const AMIGA_CHEAT_REGION_SLOW_RAM = 2 as const;

export const AMIGA_CHIP_RAM_MAX_ADDR = 0x1fffff;
export const AMIGA_FAST_RAM_BASE = 0x200000;
export const AMIGA_FAST_RAM_END = 0x9fffff;
export const AMIGA_FAST_RAM_MAX_OFFSET = 0x7fffff;
export const AMIGA_SLOW_RAM_BASE = 0xc00000;
export const AMIGA_SLOW_RAM_END = 0xd7ffff;
export const AMIGA_SLOW_RAM_MAX_OFFSET = 0x17ffff;

/**
 * Clean-room Commodore 64 cheat decoder matching Rust
 * `crates/core/runtime/src/cheat_p20.rs::C64CheatDecoder` 1:1:
 * - Region 0 (`C64_CHEAT_REGION_RAM = 0`): 64 KiB Main RAM (`0x0000..=0xFFFF`).
 * - Accepts `POKE <dec_addr>,<dec_val>` (`0..=65535`, `0..=255`), Action Replay 6-hex `AAAAVV`,
 *   and Raw RAM (`RAM:AAAA:VV`, `0:AAAA:SIZE:VV[=CMP]`, `AAAA:VV`, `AAAA=VV`, `AAAA-VV`,
 *   `AAAA:VV:CMP`, `AAAA:VV=CMP`, `AAAA:SIZE:VAL[=CMP]`).
 */
export class C64CheatDecoder {
  static resolveRamAddress(rawAddr: number): { readonly regionId: 0; readonly addr: number } | null {
    const a = rawAddr >>> 0;
    if (a <= C64_RAM_MAX_ADDR) {
      return { regionId: C64_CHEAT_REGION_RAM, addr: a };
    }
    return null;
  }

  static decode(rawCode: string, name?: string): CheatEntry {
    const trimmed = rawCode.trim();
    if (!trimmed) {
      throw new Error("C64 cheat code cannot be empty");
    }

    // Classic C64 BASIC `POKE <dec_addr>,<dec_val>` (0..=65535, 0..=255)
    if (/^poke\b/i.test(trimmed)) {
      const pokeMatch = /^poke\s+(\d+)\s*,\s*(\d+)$/i.exec(trimmed);
      if (!pokeMatch) {
        throw new Error(
          `Invalid C64 POKE syntax '${rawCode}' (expected 'POKE <0..65535>,<0..255>')`,
        );
      }
      const addr = Number.parseInt(pokeMatch[1]!, 10);
      const value = Number.parseInt(pokeMatch[2]!, 10);
      if (!Number.isInteger(addr) || addr < 0 || addr > C64_RAM_MAX_ADDR) {
        throw new Error(
          `C64 POKE address ${pokeMatch[1]} out of 64 KiB RAM range (0..=65535)`,
        );
      }
      if (!Number.isInteger(value) || value < 0 || value > 0xff) {
        throw new Error(`C64 POKE value ${pokeMatch[2]} out of byte range (0..=255)`);
      }
      return {
        id: makeCheatId(),
        name: name?.trim() || `C64 POKE ${addr},${value}`,
        code: `POKE ${addr},${value}`,
        kind: "ram-write",
        enabled: true,
        addr: addr >>> 0,
        size: 1,
        value: value >>> 0,
        bank: C64_CHEAT_REGION_RAM,
      };
    }

    // Contiguous 6-hex C64 Action Replay `AAAAVV` (16-bit addr + 8-bit value)
    if (/^[0-9A-Fa-f]{6}$/.test(trimmed)) {
      const raw = Number.parseInt(trimmed, 16) >>> 0;
      const addr = (raw >>> 8) & 0xffff;
      const value = raw & 0xff;
      return {
        id: makeCheatId(),
        name: name?.trim() || `C64 RAM $${addr.toString(16).toUpperCase().padStart(4, "0")}`,
        code: trimmed.toUpperCase(),
        kind: "ram-write",
        enabled: true,
        addr,
        size: 1,
        value,
        bank: C64_CHEAT_REGION_RAM,
      };
    }

    // Reject contiguous 8-hex (not a valid 16-bit C64 Action Replay code; use 6-hex `AAAAVV`)
    if (!trimmed.includes(":") && !trimmed.includes("=") && !trimmed.includes("-")) {
      throw new Error(
        `Unsupported C64 cheat format '${rawCode}' (expected POKE <addr>,<val>, 6-hex AAAAVV, AAAA:VV, AAAA=VV, AAAA-VV, RAM:AAAA:VV, or 0:AAAA:SIZE:VV[=CMP])`,
      );
    }

    // Handle 3-part `0:AAAA:VV[=CMP]` (matching Rust C64CheatDecoder 1:1) when the middle token
    // is an address rather than an explicit width (`1`/`2`/`4`/`8`/`16`/`32`/`u8`/`u16`/`u32`).
    if (trimmed.includes(":")) {
      let mainPart = trimmed;
      let eqCompare: { readonly value: number; readonly len: number } | null = null;
      const eqIdx = trimmed.indexOf("=");
      if (eqIdx >= 0) {
        mainPart = trimmed.slice(0, eqIdx);
        const rhs = trimmed.slice(eqIdx + 1);
        if (rhs.includes("=") || rhs.includes(":")) {
          throw new Error(`Invalid compare suffix in C64 cheat '${rawCode}'`);
        }
        eqCompare = parseM68kZ80Hex(rhs);
      }
      const parts = mainPart.split(":").map((p) => p.trim());
      if (parts.length === 3 && parts[0] === "0" && parseExplicitM68kWidth(parts[1]!) === null) {
        const addr = parseM68kZ80Hex(parts[1]!).value >>> 0;
        if (addr > C64_RAM_MAX_ADDR) {
          throw new Error(
            `C64 RAM address 0x${addr.toString(16).toUpperCase().padStart(4, "0")} out of range (0x0000..=0xFFFF)`,
          );
        }
        const v = parseM68kZ80Hex(parts[2]!);
        const size =
          eqCompare !== null
            ? inferM68kWidthFromHexLen(Math.max(v.len, eqCompare.len))
            : inferM68kWidthFromHexLen(v.len);
        return {
          id: makeCheatId(),
          name: name?.trim() || `C64 RAM $${addr.toString(16).toUpperCase().padStart(4, "0")}`,
          code: trimmed.toUpperCase(),
          kind: "ram-write",
          enabled: true,
          addr,
          size,
          value: v.value >>> 0,
          bank: C64_CHEAT_REGION_RAM,
          ...(eqCompare !== null ? { compare: eqCompare.value >>> 0 } : {}),
        };
      }
    }

    return decodeSingleRegionRawCheat(
      rawCode,
      name,
      "C64",
      C64_CHEAT_REGION_RAM,
      C64_RAM_MAX_ADDR,
      "0x0000..=0xFFFF (64 KiB Main RAM)",
    );
  }
}

/**
 * Clean-room Commodore Amiga 500 / 1200 cheat decoder matching Rust
 * `crates/core/runtime/src/cheat_p20.rs::AmigaCheatDecoder` 1:1:
 * - Region 0 (`CHIP:` / `0:`): Chip RAM (`0x000000..=0x1FFFFF`, up to 2 MiB)
 * - Region 1 (`FAST:` / `1:`): Fast RAM (`0x200000..=0x9FFFFF` physical or `0x000000..=0x1FFFFF` offset)
 * - Region 2 (`SLOW:` / `2:`): Slow/Ranger RAM (`0xC00000..=0xD7FFFF` physical or `0x000000..=0x17FFFF` offset)
 * - Supports `CHIP:`/`FAST:`/`SLOW:`/`RAM:`/`0:`/`1:`/`2:` tags, `ADDR:VAL[=CMP]`,
 *   `ADDR:SIZE:VAL[=CMP]`, `ADDR=VAL`, `ADDR-VAL`, `ADDR:VAL:CMP`, 8-hex `AAAAAAVV`, and
 *   24-bit Action Replay `AAAAAA:VVVV` / `AAAAAA:VV` auto-routed by physical bus address.
 */
export class AmigaCheatDecoder {
  static resolveChipRamAddress(rawAddr: number): number | null {
    const a = rawAddr >>> 0;
    return a <= AMIGA_CHIP_RAM_MAX_ADDR ? a : null;
  }

  static resolveFastRamAddress(rawAddr: number): number | null {
    const a = rawAddr >>> 0;
    if (a >= AMIGA_FAST_RAM_BASE && a <= AMIGA_FAST_RAM_END) {
      return (a - AMIGA_FAST_RAM_BASE) >>> 0;
    }
    if (a <= AMIGA_CHIP_RAM_MAX_ADDR) {
      return a;
    }
    return null;
  }

  static resolveSlowRamAddress(rawAddr: number): number | null {
    const a = rawAddr >>> 0;
    if (a >= AMIGA_SLOW_RAM_BASE && a <= AMIGA_SLOW_RAM_END) {
      return (a - AMIGA_SLOW_RAM_BASE) >>> 0;
    }
    if (a <= AMIGA_SLOW_RAM_MAX_OFFSET) {
      return a;
    }
    return null;
  }

  static resolveRamAddress(
    rawAddr: number,
  ): { readonly regionId: 0 | 1 | 2; readonly addr: number } | null {
    const a = rawAddr >>> 0;
    if (a <= AMIGA_CHIP_RAM_MAX_ADDR) {
      return { regionId: AMIGA_CHEAT_REGION_CHIP_RAM, addr: a };
    }
    if (a >= AMIGA_FAST_RAM_BASE && a <= AMIGA_FAST_RAM_END) {
      return { regionId: AMIGA_CHEAT_REGION_FAST_RAM, addr: (a - AMIGA_FAST_RAM_BASE) >>> 0 };
    }
    if (a >= AMIGA_SLOW_RAM_BASE && a <= AMIGA_SLOW_RAM_END) {
      return { regionId: AMIGA_CHEAT_REGION_SLOW_RAM, addr: (a - AMIGA_SLOW_RAM_BASE) >>> 0 };
    }
    return null;
  }

  static decode(rawCode: string, name?: string): CheatEntry {
    const trimmed = rawCode.trim();
    if (!trimmed) {
      throw new Error("Amiga cheat code cannot be empty");
    }
    const canonicalCode = trimmed.toUpperCase();

    const makeEntry = (
      regionId: 0 | 1 | 2,
      addr: number,
      size: 1 | 2 | 4,
      value: number,
      compare?: number,
    ): CheatEntry => {
      const tag = regionId === 0 ? "CHIP" : regionId === 1 ? "FAST" : "SLOW";
      return {
        id: makeCheatId(),
        name:
          name?.trim() || `Amiga ${tag} $${addr.toString(16).toUpperCase().padStart(6, "0")}`,
        code: canonicalCode,
        kind: "ram-write",
        enabled: true,
        addr: addr >>> 0,
        size,
        value: value >>> 0,
        bank: regionId,
        ...(compare !== undefined ? { compare: compare >>> 0 } : {}),
      };
    };

    const resolveBusOrThrow = (
      rawAddr: number,
    ): { readonly regionId: 0 | 1 | 2; readonly addr: number } => {
      const resolved = AmigaCheatDecoder.resolveRamAddress(rawAddr);
      if (!resolved) {
        throw new Error(
          `Amiga RAM address 0x${(rawAddr >>> 0).toString(16).toUpperCase().padStart(6, "0")} out of Chip (0x000000..=0x1FFFFF), Fast (0x200000..=0x9FFFFF), and Slow (0xC00000..=0xD7FFFF) RAM ranges`,
        );
      }
      return resolved;
    };

    const resolveRegionOrThrow = (
      tag: string,
      rawAddr: number,
    ): { readonly regionId: 0 | 1 | 2; readonly addr: number } => {
      const upper = tag.toUpperCase();
      if (upper === "RAM") {
        return resolveBusOrThrow(rawAddr);
      }
      if (upper === "CHIP" || upper === "0") {
        const addr = AmigaCheatDecoder.resolveChipRamAddress(rawAddr);
        if (addr === null) {
          throw new Error(
            `Amiga Chip RAM address 0x${(rawAddr >>> 0).toString(16).toUpperCase().padStart(6, "0")} out of range (0x000000..=0x1FFFFF)`,
          );
        }
        return { regionId: AMIGA_CHEAT_REGION_CHIP_RAM, addr };
      }
      if (upper === "FAST" || upper === "1") {
        const addr = AmigaCheatDecoder.resolveFastRamAddress(rawAddr);
        if (addr === null) {
          throw new Error(
            `Amiga Fast RAM address 0x${(rawAddr >>> 0).toString(16).toUpperCase().padStart(6, "0")} out of range (0x200000..=0x9FFFFF or 0x000000..=0x1FFFFF)`,
          );
        }
        return { regionId: AMIGA_CHEAT_REGION_FAST_RAM, addr };
      }
      if (upper === "SLOW" || upper === "2") {
        const addr = AmigaCheatDecoder.resolveSlowRamAddress(rawAddr);
        if (addr === null) {
          throw new Error(
            `Amiga Slow RAM address 0x${(rawAddr >>> 0).toString(16).toUpperCase().padStart(6, "0")} out of range (0xC00000..=0xD7FFFF or 0x000000..=0x17FFFF)`,
          );
        }
        return { regionId: AMIGA_CHEAT_REGION_SLOW_RAM, addr };
      }
      throw new Error(
        `Unsupported Amiga cheat region '${tag}' (expected CHIP/0, FAST/1, SLOW/2, or RAM)`,
      );
    };

    // Colon-less forms: ADDR=VAL, ADDR-VAL, or contiguous 8-hex AAAAAAVV
    if (!trimmed.includes(":")) {
      const eqIdx = trimmed.indexOf("=");
      if (eqIdx >= 0) {
        const lhs = trimmed.slice(0, eqIdx);
        const rhs = trimmed.slice(eqIdx + 1);
        if (rhs.includes("=")) {
          throw new Error(`Invalid Amiga cheat '${rawCode}': unexpected multiple '=' separators`);
        }
        const resolved = resolveBusOrThrow(parseM68kZ80Hex(lhs).value);
        const v = parseM68kZ80Hex(rhs);
        const size = inferM68kWidthFromHexLen(v.len);
        return makeEntry(resolved.regionId, resolved.addr, size, v.value);
      }

      const dashIdx = trimmed.indexOf("-");
      if (dashIdx >= 0) {
        const lhs = trimmed.slice(0, dashIdx);
        const rhs = trimmed.slice(dashIdx + 1);
        if (rhs.includes("-")) {
          throw new Error(`Invalid Amiga cheat '${rawCode}': unexpected multiple '-' separators`);
        }
        const resolved = resolveBusOrThrow(parseM68kZ80Hex(lhs).value);
        const v = parseM68kZ80Hex(rhs);
        const size = inferM68kWidthFromHexLen(v.len);
        return makeEntry(resolved.regionId, resolved.addr, size, v.value);
      }

      if (/^[0-9A-Fa-f]{8}$/.test(trimmed)) {
        const raw = Number.parseInt(trimmed, 16) >>> 0;
        const resolved = resolveBusOrThrow((raw >>> 8) & 0x00ffffff);
        return makeEntry(resolved.regionId, resolved.addr, 1, raw & 0xff);
      }

      throw new Error(
        `Invalid Amiga cheat syntax '${rawCode}' (expected AAAAAA:VVVV, AAAAAA:VV, ADDR=VAL, ADDR-VAL, CHIP:/FAST:/SLOW:/RAM:ADDR:VAL[=CMP], or REGION:ADDR:SIZE:VAL[=CMP])`,
      );
    }

    // Colon-separated forms (with optional `=CMP` suffix)
    let mainPart = trimmed;
    let eqCompare: { readonly value: number; readonly len: number } | null = null;
    const eqIdx = trimmed.indexOf("=");
    if (eqIdx >= 0) {
      mainPart = trimmed.slice(0, eqIdx);
      const rhs = trimmed.slice(eqIdx + 1);
      if (rhs.includes("=") || rhs.includes(":")) {
        throw new Error(`Invalid compare suffix in Amiga cheat '${rawCode}'`);
      }
      eqCompare = parseM68kZ80Hex(rhs);
    }

    const decodeMidLast = (
      regionId: 0 | 1 | 2,
      addr: number,
      mid: string,
      last: string,
    ): CheatEntry => {
      const explicit = parseExplicitM68kWidth(mid);
      if (explicit !== null) {
        const { value } = parseM68kZ80Hex(last);
        validateM68kValueForWidth(value, explicit, "value");
        let compare: number | undefined;
        if (eqCompare !== null) {
          validateM68kValueForWidth(eqCompare.value, explicit, "compare");
          compare = eqCompare.value;
        }
        return makeEntry(regionId, addr, explicit, value, compare);
      }
      if (eqCompare === null) {
        const v = parseM68kZ80Hex(mid);
        const c = parseM68kZ80Hex(last);
        const size = inferM68kWidthFromHexLen(Math.max(v.len, c.len));
        return makeEntry(regionId, addr, size, v.value, c.value);
      }
      throw new Error(`Invalid width '${mid}' (expected 8/16/32 or 1/2/4)`);
    };

    const parts = mainPart.split(":").map((p) => p.trim());
    const firstUpper = parts[0]?.toUpperCase() ?? "";
    const isNamedTag =
      firstUpper === "CHIP" ||
      firstUpper === "FAST" ||
      firstUpper === "SLOW" ||
      firstUpper === "RAM";
    const isNumericRegionTag =
      parts[0] === "0" || parts[0] === "1" || parts[0] === "2";

    if (parts.length === 2 && (isNamedTag || isNumericRegionTag)) {
      if (eqCompare === null) {
        if (isNamedTag) {
          throw new Error(`Missing value in Amiga ${parts[0]} cheat '${rawCode}'`);
        }
        // Unprefixed `0:FF` / `1:FF` / `2:FF` -> Chip RAM offset 0/1/2
        const resolved = resolveBusOrThrow(parseM68kZ80Hex(parts[0]!).value);
        const v = parseM68kZ80Hex(parts[1]!);
        const size = inferM68kWidthFromHexLen(v.len);
        return makeEntry(resolved.regionId, resolved.addr, size, v.value);
      }
      if (isNamedTag) {
        const { regionId, addr } = resolveRegionOrThrow(
          parts[0]!,
          parseM68kZ80Hex(parts[1]!).value,
        );
        const size = inferM68kWidthFromHexLen(eqCompare.len);
        return makeEntry(regionId, addr, size, eqCompare.value);
      }
    }

    if (parts.length === 3 && isNamedTag) {
      const { regionId, addr } = resolveRegionOrThrow(
        parts[0]!,
        parseM68kZ80Hex(parts[1]!).value,
      );
      const v = parseM68kZ80Hex(parts[2]!);
      if (eqCompare !== null) {
        const size = inferM68kWidthFromHexLen(Math.max(v.len, eqCompare.len));
        return makeEntry(regionId, addr, size, v.value, eqCompare.value);
      }
      const size = inferM68kWidthFromHexLen(v.len);
      return makeEntry(regionId, addr, size, v.value);
    }

    if (parts.length === 4 && isNamedTag) {
      const { regionId, addr } = resolveRegionOrThrow(
        parts[0]!,
        parseM68kZ80Hex(parts[1]!).value,
      );
      return decodeMidLast(regionId, addr, parts[2]!, parts[3]!);
    }

    if (parts.length === 2) {
      const resolved = resolveBusOrThrow(parseM68kZ80Hex(parts[0]!).value);
      const v = parseM68kZ80Hex(parts[1]!);
      if (eqCompare !== null) {
        const size = inferM68kWidthFromHexLen(Math.max(v.len, eqCompare.len));
        return makeEntry(resolved.regionId, resolved.addr, size, v.value, eqCompare.value);
      }
      const size = inferM68kWidthFromHexLen(v.len);
      return makeEntry(resolved.regionId, resolved.addr, size, v.value);
    }

    if (parts.length === 3) {
      // Support `0:ADDR:VAL[=CMP]`, `1:ADDR:VAL[=CMP]`, `2:ADDR:VAL[=CMP]` cleanly when the
      // middle token is an address rather than an explicit width (`1`/`2`/`4`/`8`/`16`/`32`).
      if (isNumericRegionTag && parseExplicitM68kWidth(parts[1]!) === null) {
        const { regionId, addr } = resolveRegionOrThrow(
          parts[0]!,
          parseM68kZ80Hex(parts[1]!).value,
        );
        const v = parseM68kZ80Hex(parts[2]!);
        if (eqCompare !== null) {
          const size = inferM68kWidthFromHexLen(Math.max(v.len, eqCompare.len));
          return makeEntry(regionId, addr, size, v.value, eqCompare.value);
        }
        const size = inferM68kWidthFromHexLen(v.len);
        return makeEntry(regionId, addr, size, v.value);
      }
      const resolved = resolveBusOrThrow(parseM68kZ80Hex(parts[0]!).value);
      return decodeMidLast(resolved.regionId, resolved.addr, parts[1]!, parts[2]!);
    }

    if (parts.length === 4) {
      const regVal = parseM68kZ80Hex(parts[0]!).value;
      if (regVal > 0xff) {
        throw new Error("region_id must fit in u8");
      }
      const rawAddr = parseM68kZ80Hex(parts[1]!).value;
      const { regionId, addr } = resolveRegionOrThrow(String(regVal), rawAddr);
      return decodeMidLast(regionId, addr, parts[2]!, parts[3]!);
    }

    throw new Error(`Invalid Amiga cheat syntax '${rawCode}'`);
  }
}

// ---------------------------------------------------------------------------
// Phase 21: ColecoVision, Atari 2600/7800, and Atari Lynx Cheat Decoders
// Exact 1:1 mirrors of crates/core/runtime/src/cheat_p21.rs
// ---------------------------------------------------------------------------

export const COLECO_CHEAT_REGION_RAM = 0 as const;
export const COLECO_BASE_RAM_BASE = 0x6000;
export const COLECO_BASE_RAM_END = 0x7fff;
export const COLECO_BASE_RAM_MASK = 0x03ff;
export const COLECO_RAM_MAX_ADDR = 0x7fff;
export const COLECO_ROM_BASE = 0x8000;
export const COLECO_ROM_MAX_ADDR = 0x0fffff;

export const ATARI_CHEAT_REGION_RAM = 0 as const;
export const ATARI_CHEAT_REGION_CART_RAM = 1 as const;
export const ATARI_RIOT_RAM_BASE = 0x0080;
export const ATARI_RIOT_RAM_END = 0x00ff;
export const ATARI_RIOT_RAM_MASK = 0x007f;
export const ATARI_7800_WORK_RAM_BASE = 0x1800;
export const ATARI_7800_WORK_RAM_END = 0x27ff;
export const ATARI_WORK_RAM_MAX_ADDR = 0x2fff;
export const ATARI_CART_RAM_BASE = 0x4000;
export const ATARI_CART_RAM_END = 0x7fff;
export const ATARI_CART_RAM_MASK = 0x3fff;
export const ATARI_ROM_MAX_ADDR = 0x07ffff;

export const LYNX_CHEAT_REGION_RAM = 0 as const;
export const LYNX_RAM_MAX_ADDR = 0xffff;
export const LYNX_ROM_MAX_ADDR = 0x1fffff;

function decodeP21RomPatch(
  systemName: string,
  maxRomAddr: number,
  addrStr: string,
  valStr: string,
  eqCompare: { readonly value: number; readonly len: number } | null,
  rawCode: string,
  name?: string,
): CheatEntry {
  const addr = parseM68kZ80Hex(addrStr).value >>> 0;
  if (addr > maxRomAddr) {
    throw new Error(
      `${systemName} ROM address 0x${addr.toString(16).toUpperCase().padStart(6, "0")} out of range (0x0000..=0x${maxRomAddr.toString(16).toUpperCase().padStart(6, "0")})`,
    );
  }
  const rawVal = parseM68kZ80Hex(valStr).value >>> 0;
  if (rawVal > 0xff) {
    throw new Error(`${systemName} ROM cheat replacement value must fit in u8 (00..=FF)`);
  }
  let compare: number | undefined;
  if (eqCompare !== null) {
    const rawCmp = eqCompare.value >>> 0;
    if (rawCmp > 0xff) {
      throw new Error(`${systemName} ROM cheat compare value must fit in u8 (00..=FF)`);
    }
    compare = rawCmp;
  }
  return {
    id: makeCheatId(),
    name:
      name?.trim() ||
      `${systemName} ROM $${addr.toString(16).toUpperCase().padStart(4, "0")}`,
    code: rawCode.trim().toUpperCase(),
    kind: "rom-compare-replace",
    enabled: true,
    addr,
    size: 1,
    value: rawVal,
    ...(compare !== undefined ? { compare } : {}),
  };
}

/**
 * Clean-room ColecoVision cheat decoder matching Rust
 * `crates/core/runtime/src/cheat_p21.rs::ColecoCheatDecoder` 1:1.
 */
export class ColecoCheatDecoder {
  static resolveRamAddress(
    rawAddr: number,
  ): { readonly regionId: 0; readonly addr: number } | null {
    const a = rawAddr >>> 0;
    return a <= COLECO_RAM_MAX_ADDR
      ? { regionId: COLECO_CHEAT_REGION_RAM, addr: a }
      : null;
  }

  static baseRamOffset(addr: number): number {
    return (addr & COLECO_BASE_RAM_MASK) >>> 0;
  }

  static decode(rawCode: string, name?: string): CheatEntry {
    const trimmed = rawCode.trim();
    if (!trimmed) {
      throw new Error("ColecoVision cheat code cannot be empty");
    }
    const canonicalCode = trimmed.toUpperCase();

    const validateAddr = (rawAddr: number): number => {
      const a = rawAddr >>> 0;
      if (a <= COLECO_RAM_MAX_ADDR) return a;
      throw new Error(
        `ColecoVision RAM address 0x${a.toString(16).toUpperCase().padStart(4, "0")} out of range (0x0000..=0x7FFF; use ROM:ADDR:VAL for cartridge ROM)`,
      );
    };

    const makeRamEntry = (
      addr: number,
      size: 1 | 2 | 4,
      value: number,
      compare?: number,
    ): CheatEntry => ({
      id: makeCheatId(),
      name:
        name?.trim() ||
        `ColecoVision RAM $${addr.toString(16).toUpperCase().padStart(4, "0")}`,
      code: canonicalCode,
      kind: "ram-write",
      enabled: true,
      addr: addr >>> 0,
      size,
      value: value >>> 0,
      bank: COLECO_CHEAT_REGION_RAM,
      ...(compare !== undefined ? { compare: compare >>> 0 } : {}),
    });

    if (!trimmed.includes(":")) {
      const eqIdx = trimmed.indexOf("=");
      if (eqIdx >= 0) {
        const lhs = trimmed.slice(0, eqIdx);
        const rhs = trimmed.slice(eqIdx + 1);
        if (rhs.includes("=")) {
          throw new Error(
            `Invalid ColecoVision cheat '${rawCode}': unexpected multiple '=' separators`,
          );
        }
        const addr = validateAddr(parseM68kZ80Hex(lhs).value);
        const v = parseM68kZ80Hex(rhs);
        const size = inferM68kWidthFromHexLen(v.len);
        return makeRamEntry(addr, size, v.value);
      }

      const dashIdx = trimmed.indexOf("-");
      if (dashIdx >= 0) {
        const lhs = trimmed.slice(0, dashIdx);
        const rhs = trimmed.slice(dashIdx + 1);
        if (rhs.includes("-")) {
          throw new Error(`Unsupported ColecoVision cheat format '${rawCode}'`);
        }
        const addr = validateAddr(parseM68kZ80Hex(lhs).value);
        const v = parseM68kZ80Hex(rhs);
        const size = inferM68kWidthFromHexLen(v.len);
        return makeRamEntry(addr, size, v.value);
      }

      if (/^[0-9A-Fa-f]{6}$/.test(trimmed) || /^[0-9A-Fa-f]{8}$/.test(trimmed)) {
        const raw = Number.parseInt(trimmed, 16) >>> 0;
        const addr = validateAddr((raw >>> 8) & 0x00ffffff);
        return makeRamEntry(addr, 1, raw & 0xff);
      }

      throw new Error(`Unsupported ColecoVision cheat format '${rawCode}'`);
    }

    let mainPart = trimmed;
    let eqCompare: { readonly value: number; readonly len: number } | null = null;
    const eqIdx = trimmed.indexOf("=");
    if (eqIdx >= 0) {
      mainPart = trimmed.slice(0, eqIdx);
      const rhs = trimmed.slice(eqIdx + 1);
      if (rhs.includes("=") || rhs.includes(":")) {
        throw new Error(`Invalid compare suffix in ColecoVision cheat '${rawCode}'`);
      }
      eqCompare = parseM68kZ80Hex(rhs);
    }

    const decodeMidLast = (addr: number, mid: string, last: string): CheatEntry => {
      const explicit = parseExplicitM68kWidth(mid);
      if (explicit !== null) {
        const { value } = parseM68kZ80Hex(last);
        validateM68kValueForWidth(value, explicit, "value");
        let compare: number | undefined;
        if (eqCompare !== null) {
          validateM68kValueForWidth(eqCompare.value, explicit, "compare");
          compare = eqCompare.value;
        }
        return makeRamEntry(addr, explicit, value, compare);
      }
      if (eqCompare === null) {
        const v = parseM68kZ80Hex(mid);
        const c = parseM68kZ80Hex(last);
        const size = inferM68kWidthFromHexLen(Math.max(v.len, c.len));
        return makeRamEntry(addr, size, v.value, c.value);
      }
      throw new Error(`Invalid width '${mid}' (expected 8/16/32 or 1/2/4)`);
    };

    const parts = mainPart.split(":").map((p) => p.trim());
    const firstUpper = parts[0]?.toUpperCase() ?? "";
    const isRamTag = firstUpper === "RAM" || firstUpper === "SGM";

    if (parts.length === 3 && firstUpper === "ROM") {
      return decodeP21RomPatch(
        "ColecoVision",
        COLECO_ROM_MAX_ADDR,
        parts[1]!,
        parts[2]!,
        eqCompare,
        rawCode,
        name,
      );
    }
    if (parts.length === 4 && firstUpper === "ROM") {
      const explicit = parseExplicitM68kWidth(parts[2]!);
      if (explicit !== null) {
        if (explicit !== 1) {
          throw new Error("ColecoVision ROM cheat width must be 8-bit (1/8/u8)");
        }
        return decodeP21RomPatch(
          "ColecoVision",
          COLECO_ROM_MAX_ADDR,
          parts[1]!,
          parts[3]!,
          eqCompare,
          rawCode,
          name,
        );
      }
      if (eqCompare === null) {
        const cmp = parseM68kZ80Hex(parts[3]!);
        return decodeP21RomPatch(
          "ColecoVision",
          COLECO_ROM_MAX_ADDR,
          parts[1]!,
          parts[2]!,
          cmp,
          rawCode,
          name,
        );
      }
      throw new Error(
        `Invalid width '${parts[2]}' in ColecoVision ROM cheat (expected 8/1/u8)`,
      );
    }

    if (parts.length === 2 && isRamTag) {
      if (eqCompare === null) {
        throw new Error(`Missing value in ColecoVision ${parts[0]} cheat '${rawCode}'`);
      }
      const addr = validateAddr(parseM68kZ80Hex(parts[1]!).value);
      const size = inferM68kWidthFromHexLen(eqCompare.len);
      return makeRamEntry(addr, size, eqCompare.value);
    }
    if (parts.length === 3 && isRamTag) {
      const addr = validateAddr(parseM68kZ80Hex(parts[1]!).value);
      const v = parseM68kZ80Hex(parts[2]!);
      if (eqCompare !== null) {
        const size = inferM68kWidthFromHexLen(Math.max(v.len, eqCompare.len));
        return makeRamEntry(addr, size, v.value, eqCompare.value);
      }
      return makeRamEntry(addr, inferM68kWidthFromHexLen(v.len), v.value);
    }
    if (parts.length === 4 && isRamTag) {
      const addr = validateAddr(parseM68kZ80Hex(parts[1]!).value);
      return decodeMidLast(addr, parts[2]!, parts[3]!);
    }

    if (parts.length === 2) {
      const addr = validateAddr(parseM68kZ80Hex(parts[0]!).value);
      const v = parseM68kZ80Hex(parts[1]!);
      if (eqCompare !== null) {
        const size = inferM68kWidthFromHexLen(Math.max(v.len, eqCompare.len));
        return makeRamEntry(addr, size, v.value, eqCompare.value);
      }
      return makeRamEntry(addr, inferM68kWidthFromHexLen(v.len), v.value);
    }
    if (parts.length === 3 && parts[0] === "0" && parseExplicitM68kWidth(parts[1]!) === null) {
      const addr = validateAddr(parseM68kZ80Hex(parts[1]!).value);
      const v = parseM68kZ80Hex(parts[2]!);
      if (eqCompare !== null) {
        const size = inferM68kWidthFromHexLen(Math.max(v.len, eqCompare.len));
        return makeRamEntry(addr, size, v.value, eqCompare.value);
      }
      return makeRamEntry(addr, inferM68kWidthFromHexLen(v.len), v.value);
    }
    if (parts.length === 3) {
      const addr = validateAddr(parseM68kZ80Hex(parts[0]!).value);
      return decodeMidLast(addr, parts[1]!, parts[2]!);
    }
    if (parts.length === 4) {
      const regVal = parseM68kZ80Hex(parts[0]!).value;
      if (regVal > 0xff) {
        throw new Error("region_id must fit in u8");
      }
      if (regVal !== COLECO_CHEAT_REGION_RAM) {
        throw new Error(
          `Unsupported ColecoVision cheat region ${regVal} (expected 0 = Work/SGM RAM)`,
        );
      }
      const addr = validateAddr(parseM68kZ80Hex(parts[1]!).value);
      return decodeMidLast(addr, parts[2]!, parts[3]!);
    }

    throw new Error(`Invalid ColecoVision cheat syntax '${rawCode}'`);
  }
}

/**
 * Clean-room Atari 2600 (VCS) & Atari 7800 (ProSystem) cheat decoder matching Rust
 * `crates/core/runtime/src/cheat_p21.rs::AtariCheatDecoder` 1:1.
 */
export class AtariCheatDecoder {
  static resolveBusAddress(
    rawAddr: number,
  ): { readonly regionId: 0 | 1; readonly addr: number } | null {
    const a = rawAddr >>> 0;
    if (a <= ATARI_WORK_RAM_MAX_ADDR) {
      return { regionId: ATARI_CHEAT_REGION_RAM, addr: a };
    }
    if (a >= ATARI_CART_RAM_BASE && a <= ATARI_CART_RAM_END) {
      return { regionId: ATARI_CHEAT_REGION_CART_RAM, addr: (a - ATARI_CART_RAM_BASE) >>> 0 };
    }
    return null;
  }

  static resolveRiotAddress(rawAddr: number): number | null {
    const a = rawAddr >>> 0;
    if (a >= ATARI_RIOT_RAM_BASE && a <= ATARI_RIOT_RAM_END) {
      return a;
    }
    if (a >= 0x0180 && a <= 0x01ff) {
      return (a - 0x0100) >>> 0;
    }
    if (a <= ATARI_RIOT_RAM_MASK) {
      return (ATARI_RIOT_RAM_BASE + a) >>> 0;
    }
    return null;
  }

  static resolveCartRamAddress(rawAddr: number): number | null {
    const a = rawAddr >>> 0;
    if (a >= ATARI_CART_RAM_BASE && a <= ATARI_CART_RAM_END) {
      return (a - ATARI_CART_RAM_BASE) >>> 0;
    }
    if (a <= ATARI_CART_RAM_MASK) {
      return a;
    }
    return null;
  }

  static decode(rawCode: string, name?: string): CheatEntry {
    const trimmed = rawCode.trim();
    if (!trimmed) {
      throw new Error("Atari cheat code cannot be empty");
    }
    const canonicalCode = trimmed.toUpperCase();

    const resolveBusOrThrow = (rawAddr: number): { readonly regionId: 0 | 1; readonly addr: number } => {
      const resolved = AtariCheatDecoder.resolveBusAddress(rawAddr);
      if (!resolved) {
        throw new Error(
          `Atari bus address 0x${(rawAddr >>> 0).toString(16).toUpperCase().padStart(4, "0")} out of Work RAM (0x0000..=0x2FFF) and Cart EXRAM (0x4000..=0x7FFF) ranges (use ROM:ADDR:VAL for cartridge ROM)`,
        );
      }
      return resolved;
    };

    const resolveForRegion = (
      regionId: number,
      rawAddr: number,
    ): { readonly regionId: 0 | 1; readonly addr: number } => {
      const a = rawAddr >>> 0;
      if (regionId === ATARI_CHEAT_REGION_RAM) {
        if (a <= ATARI_WORK_RAM_MAX_ADDR) {
          return { regionId: ATARI_CHEAT_REGION_RAM, addr: a };
        }
        throw new Error(
          `Atari Work RAM address 0x${a.toString(16).toUpperCase().padStart(4, "0")} out of range (0x0000..=0x2FFF)`,
        );
      }
      if (regionId === ATARI_CHEAT_REGION_CART_RAM) {
        const off = AtariCheatDecoder.resolveCartRamAddress(a);
        if (off === null) {
          throw new Error(
            `Atari Cart RAM address 0x${a.toString(16).toUpperCase().padStart(4, "0")} out of range (0x4000..=0x7FFF or 0x0000..=0x3FFF)`,
          );
        }
        return { regionId: ATARI_CHEAT_REGION_CART_RAM, addr: off };
      }
      throw new Error(
        `Unsupported Atari cheat region ${regionId} (expected 0 = Work/RIOT RAM or 1 = Cart EXRAM)`,
      );
    };

    const resolveNamedTag = (
      tag: string,
      rawAddr: number,
    ): { readonly regionId: 0 | 1; readonly addr: number } => {
      const upper = tag.toUpperCase();
      if (upper === "RIOT") {
        const resolved = AtariCheatDecoder.resolveRiotAddress(rawAddr);
        if (resolved === null) {
          throw new Error(
            `Atari 2600 RIOT RAM address 0x${(rawAddr >>> 0).toString(16).toUpperCase().padStart(4, "0")} out of range (0x0080..=0x00FF, 0x0180..=0x01FF, or 0x00..=0x7F)`,
          );
        }
        return { regionId: ATARI_CHEAT_REGION_RAM, addr: resolved };
      }
      if (upper === "CART" || upper === "EXRAM") {
        return resolveForRegion(ATARI_CHEAT_REGION_CART_RAM, rawAddr);
      }
      if (upper === "RAM") {
        return resolveBusOrThrow(rawAddr);
      }
      throw new Error(
        `Unsupported Atari cheat tag '${tag}' (expected RAM, RIOT, CART, EXRAM, or ROM)`,
      );
    };

    const makeRamEntry = (
      regionId: 0 | 1,
      addr: number,
      size: 1 | 2 | 4,
      value: number,
      compare?: number,
    ): CheatEntry => {
      const regionLabel = regionId === ATARI_CHEAT_REGION_CART_RAM ? "CART" : "RAM";
      return {
        id: makeCheatId(),
        name:
          name?.trim() ||
          `Atari ${regionLabel} $${addr.toString(16).toUpperCase().padStart(4, "0")}`,
        code: canonicalCode,
        kind: "ram-write",
        enabled: true,
        addr: addr >>> 0,
        size,
        value: value >>> 0,
        bank: regionId,
        ...(compare !== undefined ? { compare: compare >>> 0 } : {}),
      };
    };

    if (!trimmed.includes(":")) {
      const eqIdx = trimmed.indexOf("=");
      if (eqIdx >= 0) {
        const lhs = trimmed.slice(0, eqIdx);
        const rhs = trimmed.slice(eqIdx + 1);
        if (rhs.includes("=")) {
          throw new Error(`Invalid Atari cheat '${rawCode}': unexpected multiple '=' separators`);
        }
        const { regionId, addr } = resolveBusOrThrow(parseM68kZ80Hex(lhs).value);
        const v = parseM68kZ80Hex(rhs);
        return makeRamEntry(regionId, addr, inferM68kWidthFromHexLen(v.len), v.value);
      }

      const dashIdx = trimmed.indexOf("-");
      if (dashIdx >= 0) {
        const lhs = trimmed.slice(0, dashIdx);
        const rhs = trimmed.slice(dashIdx + 1);
        if (rhs.includes("-")) {
          throw new Error(`Unsupported Atari cheat format '${rawCode}'`);
        }
        const { regionId, addr } = resolveBusOrThrow(parseM68kZ80Hex(lhs).value);
        const v = parseM68kZ80Hex(rhs);
        return makeRamEntry(regionId, addr, inferM68kWidthFromHexLen(v.len), v.value);
      }

      // 4-hex Atari 2600 RIOT shorthand `AAVV` (`AA` in `0x80..=0xFF`).
      if (/^[0-9A-Fa-f]{4}$/.test(trimmed)) {
        const raw = Number.parseInt(trimmed, 16) >>> 0;
        const rawAddr = (raw >>> 8) & 0xff;
        if (rawAddr < ATARI_RIOT_RAM_BASE || rawAddr > ATARI_RIOT_RAM_END) {
          throw new Error(
            `Atari 2600 4-hex RIOT address 0x${rawAddr.toString(16).toUpperCase().padStart(2, "0")} out of range (0x80..=0xFF)`,
          );
        }
        return makeRamEntry(ATARI_CHEAT_REGION_RAM, rawAddr, 1, raw & 0xff);
      }

      if (/^[0-9A-Fa-f]{6}$/.test(trimmed) || /^[0-9A-Fa-f]{8}$/.test(trimmed)) {
        const raw = Number.parseInt(trimmed, 16) >>> 0;
        const { regionId, addr } = resolveBusOrThrow((raw >>> 8) & 0x00ffffff);
        return makeRamEntry(regionId, addr, 1, raw & 0xff);
      }

      throw new Error(`Unsupported Atari cheat format '${rawCode}'`);
    }

    let mainPart = trimmed;
    let eqCompare: { readonly value: number; readonly len: number } | null = null;
    const eqIdx = trimmed.indexOf("=");
    if (eqIdx >= 0) {
      mainPart = trimmed.slice(0, eqIdx);
      const rhs = trimmed.slice(eqIdx + 1);
      if (rhs.includes("=") || rhs.includes(":")) {
        throw new Error(`Invalid compare suffix in Atari cheat '${rawCode}'`);
      }
      eqCompare = parseM68kZ80Hex(rhs);
    }

    const decodeMidLast = (
      regionId: 0 | 1,
      addr: number,
      mid: string,
      last: string,
    ): CheatEntry => {
      const explicit = parseExplicitM68kWidth(mid);
      if (explicit !== null) {
        const { value } = parseM68kZ80Hex(last);
        validateM68kValueForWidth(value, explicit, "value");
        let compare: number | undefined;
        if (eqCompare !== null) {
          validateM68kValueForWidth(eqCompare.value, explicit, "compare");
          compare = eqCompare.value;
        }
        return makeRamEntry(regionId, addr, explicit, value, compare);
      }
      if (eqCompare === null) {
        const v = parseM68kZ80Hex(mid);
        const c = parseM68kZ80Hex(last);
        const size = inferM68kWidthFromHexLen(Math.max(v.len, c.len));
        return makeRamEntry(regionId, addr, size, v.value, c.value);
      }
      throw new Error(`Invalid width '${mid}' (expected 8/16/32 or 1/2/4)`);
    };

    const parts = mainPart.split(":").map((p) => p.trim());
    const firstUpper = parts[0]?.toUpperCase() ?? "";
    const isNamedTag =
      firstUpper === "RAM" ||
      firstUpper === "RIOT" ||
      firstUpper === "CART" ||
      firstUpper === "EXRAM";
    const shortRegion = parts[0] === "0" ? 0 : parts[0] === "1" ? 1 : null;

    if (parts.length === 3 && firstUpper === "ROM") {
      return decodeP21RomPatch(
        "Atari",
        ATARI_ROM_MAX_ADDR,
        parts[1]!,
        parts[2]!,
        eqCompare,
        rawCode,
        name,
      );
    }
    if (parts.length === 4 && firstUpper === "ROM") {
      const explicit = parseExplicitM68kWidth(parts[2]!);
      if (explicit !== null) {
        if (explicit !== 1) {
          throw new Error("Atari ROM cheat width must be 8-bit (1/8/u8)");
        }
        return decodeP21RomPatch(
          "Atari",
          ATARI_ROM_MAX_ADDR,
          parts[1]!,
          parts[3]!,
          eqCompare,
          rawCode,
          name,
        );
      }
      if (eqCompare === null) {
        const cmp = parseM68kZ80Hex(parts[3]!);
        return decodeP21RomPatch(
          "Atari",
          ATARI_ROM_MAX_ADDR,
          parts[1]!,
          parts[2]!,
          cmp,
          rawCode,
          name,
        );
      }
      throw new Error(`Invalid width '${parts[2]}' in Atari ROM cheat (expected 8/1/u8)`);
    }

    if (parts.length === 2 && isNamedTag) {
      if (eqCompare === null) {
        throw new Error(`Missing value in Atari ${parts[0]} cheat '${rawCode}'`);
      }
      const { regionId, addr } = resolveNamedTag(parts[0]!, parseM68kZ80Hex(parts[1]!).value);
      return makeRamEntry(regionId, addr, inferM68kWidthFromHexLen(eqCompare.len), eqCompare.value);
    }
    if (parts.length === 3 && isNamedTag) {
      const { regionId, addr } = resolveNamedTag(parts[0]!, parseM68kZ80Hex(parts[1]!).value);
      const v = parseM68kZ80Hex(parts[2]!);
      if (eqCompare !== null) {
        const size = inferM68kWidthFromHexLen(Math.max(v.len, eqCompare.len));
        return makeRamEntry(regionId, addr, size, v.value, eqCompare.value);
      }
      return makeRamEntry(regionId, addr, inferM68kWidthFromHexLen(v.len), v.value);
    }
    if (parts.length === 4 && isNamedTag) {
      const { regionId, addr } = resolveNamedTag(parts[0]!, parseM68kZ80Hex(parts[1]!).value);
      return decodeMidLast(regionId, addr, parts[2]!, parts[3]!);
    }

    if (parts.length === 2) {
      const { regionId, addr } = resolveBusOrThrow(parseM68kZ80Hex(parts[0]!).value);
      const v = parseM68kZ80Hex(parts[1]!);
      if (eqCompare !== null) {
        const size = inferM68kWidthFromHexLen(Math.max(v.len, eqCompare.len));
        return makeRamEntry(regionId, addr, size, v.value, eqCompare.value);
      }
      return makeRamEntry(regionId, addr, inferM68kWidthFromHexLen(v.len), v.value);
    }
    if (
      parts.length === 3 &&
      shortRegion !== null &&
      parseExplicitM68kWidth(parts[1]!) === null
    ) {
      const { regionId, addr } = resolveForRegion(shortRegion, parseM68kZ80Hex(parts[1]!).value);
      const v = parseM68kZ80Hex(parts[2]!);
      if (eqCompare !== null) {
        const size = inferM68kWidthFromHexLen(Math.max(v.len, eqCompare.len));
        return makeRamEntry(regionId, addr, size, v.value, eqCompare.value);
      }
      return makeRamEntry(regionId, addr, inferM68kWidthFromHexLen(v.len), v.value);
    }
    if (parts.length === 3) {
      const { regionId, addr } = resolveBusOrThrow(parseM68kZ80Hex(parts[0]!).value);
      return decodeMidLast(regionId, addr, parts[1]!, parts[2]!);
    }
    if (parts.length === 4) {
      const regVal = parseM68kZ80Hex(parts[0]!).value;
      if (regVal > 0xff) {
        throw new Error("region_id must fit in u8");
      }
      const { regionId, addr } = resolveForRegion(regVal, parseM68kZ80Hex(parts[1]!).value);
      return decodeMidLast(regionId, addr, parts[2]!, parts[3]!);
    }

    throw new Error(`Invalid Atari cheat syntax '${rawCode}'`);
  }
}

/**
 * Clean-room Atari Lynx cheat decoder matching Rust
 * `crates/core/runtime/src/cheat_p21.rs::LynxCheatDecoder` 1:1.
 */
export class LynxCheatDecoder {
  static resolveRamAddress(
    rawAddr: number,
  ): { readonly regionId: 0; readonly addr: number } | null {
    const a = rawAddr >>> 0;
    return a <= LYNX_RAM_MAX_ADDR
      ? { regionId: LYNX_CHEAT_REGION_RAM, addr: a }
      : null;
  }

  static decode(rawCode: string, name?: string): CheatEntry {
    const trimmed = rawCode.trim();
    if (!trimmed) {
      throw new Error("Atari Lynx cheat code cannot be empty");
    }
    const canonicalCode = trimmed.toUpperCase();

    const validateAddr = (rawAddr: number): number => {
      const a = rawAddr >>> 0;
      if (a <= LYNX_RAM_MAX_ADDR) return a;
      throw new Error(
        `Atari Lynx RAM address 0x${a.toString(16).toUpperCase().padStart(4, "0")} out of range (0x0000..=0xFFFF, 64 KiB unified RAM)`,
      );
    };

    const makeRamEntry = (
      addr: number,
      size: 1 | 2 | 4,
      value: number,
      compare?: number,
    ): CheatEntry => ({
      id: makeCheatId(),
      name:
        name?.trim() ||
        `Atari Lynx RAM $${addr.toString(16).toUpperCase().padStart(4, "0")}`,
      code: canonicalCode,
      kind: "ram-write",
      enabled: true,
      addr: addr >>> 0,
      size,
      value: value >>> 0,
      bank: LYNX_CHEAT_REGION_RAM,
      ...(compare !== undefined ? { compare: compare >>> 0 } : {}),
    });

    if (!trimmed.includes(":")) {
      const eqIdx = trimmed.indexOf("=");
      if (eqIdx >= 0) {
        const lhs = trimmed.slice(0, eqIdx);
        const rhs = trimmed.slice(eqIdx + 1);
        if (rhs.includes("=")) {
          throw new Error(
            `Invalid Atari Lynx cheat '${rawCode}': unexpected multiple '=' separators`,
          );
        }
        const addr = validateAddr(parseM68kZ80Hex(lhs).value);
        const v = parseM68kZ80Hex(rhs);
        return makeRamEntry(addr, inferM68kWidthFromHexLen(v.len), v.value);
      }

      const dashIdx = trimmed.indexOf("-");
      if (dashIdx >= 0) {
        const lhs = trimmed.slice(0, dashIdx);
        const rhs = trimmed.slice(dashIdx + 1);
        if (rhs.includes("-")) {
          throw new Error(`Unsupported Atari Lynx cheat format '${rawCode}'`);
        }
        const addr = validateAddr(parseM68kZ80Hex(lhs).value);
        const v = parseM68kZ80Hex(rhs);
        return makeRamEntry(addr, inferM68kWidthFromHexLen(v.len), v.value);
      }

      if (/^[0-9A-Fa-f]{6}$/.test(trimmed) || /^[0-9A-Fa-f]{8}$/.test(trimmed)) {
        const raw = Number.parseInt(trimmed, 16) >>> 0;
        const addr = validateAddr((raw >>> 8) & 0x00ffffff);
        return makeRamEntry(addr, 1, raw & 0xff);
      }

      throw new Error(`Unsupported Atari Lynx cheat format '${rawCode}'`);
    }

    let mainPart = trimmed;
    let eqCompare: { readonly value: number; readonly len: number } | null = null;
    const eqIdx = trimmed.indexOf("=");
    if (eqIdx >= 0) {
      mainPart = trimmed.slice(0, eqIdx);
      const rhs = trimmed.slice(eqIdx + 1);
      if (rhs.includes("=") || rhs.includes(":")) {
        throw new Error(`Invalid compare suffix in Atari Lynx cheat '${rawCode}'`);
      }
      eqCompare = parseM68kZ80Hex(rhs);
    }

    const decodeMidLast = (addr: number, mid: string, last: string): CheatEntry => {
      const explicit = parseExplicitM68kWidth(mid);
      if (explicit !== null) {
        const { value } = parseM68kZ80Hex(last);
        validateM68kValueForWidth(value, explicit, "value");
        let compare: number | undefined;
        if (eqCompare !== null) {
          validateM68kValueForWidth(eqCompare.value, explicit, "compare");
          compare = eqCompare.value;
        }
        return makeRamEntry(addr, explicit, value, compare);
      }
      if (eqCompare === null) {
        const v = parseM68kZ80Hex(mid);
        const c = parseM68kZ80Hex(last);
        const size = inferM68kWidthFromHexLen(Math.max(v.len, c.len));
        return makeRamEntry(addr, size, v.value, c.value);
      }
      throw new Error(`Invalid width '${mid}' (expected 8/16/32 or 1/2/4)`);
    };

    const parts = mainPart.split(":").map((p) => p.trim());
    const firstUpper = parts[0]?.toUpperCase() ?? "";

    if (parts.length === 3 && firstUpper === "ROM") {
      return decodeP21RomPatch(
        "Atari Lynx",
        LYNX_ROM_MAX_ADDR,
        parts[1]!,
        parts[2]!,
        eqCompare,
        rawCode,
        name,
      );
    }
    if (parts.length === 4 && firstUpper === "ROM") {
      const explicit = parseExplicitM68kWidth(parts[2]!);
      if (explicit !== null) {
        if (explicit !== 1) {
          throw new Error("Atari Lynx ROM cheat width must be 8-bit (1/8/u8)");
        }
        return decodeP21RomPatch(
          "Atari Lynx",
          LYNX_ROM_MAX_ADDR,
          parts[1]!,
          parts[3]!,
          eqCompare,
          rawCode,
          name,
        );
      }
      if (eqCompare === null) {
        const cmp = parseM68kZ80Hex(parts[3]!);
        return decodeP21RomPatch(
          "Atari Lynx",
          LYNX_ROM_MAX_ADDR,
          parts[1]!,
          parts[2]!,
          cmp,
          rawCode,
          name,
        );
      }
      throw new Error(
        `Invalid width '${parts[2]}' in Atari Lynx ROM cheat (expected 8/1/u8)`,
      );
    }

    if (parts.length === 2 && firstUpper === "RAM") {
      if (eqCompare === null) {
        throw new Error(`Missing value in Atari Lynx RAM cheat '${rawCode}'`);
      }
      const addr = validateAddr(parseM68kZ80Hex(parts[1]!).value);
      return makeRamEntry(addr, inferM68kWidthFromHexLen(eqCompare.len), eqCompare.value);
    }
    if (parts.length === 3 && firstUpper === "RAM") {
      const addr = validateAddr(parseM68kZ80Hex(parts[1]!).value);
      const v = parseM68kZ80Hex(parts[2]!);
      if (eqCompare !== null) {
        const size = inferM68kWidthFromHexLen(Math.max(v.len, eqCompare.len));
        return makeRamEntry(addr, size, v.value, eqCompare.value);
      }
      return makeRamEntry(addr, inferM68kWidthFromHexLen(v.len), v.value);
    }
    if (parts.length === 4 && firstUpper === "RAM") {
      const addr = validateAddr(parseM68kZ80Hex(parts[1]!).value);
      return decodeMidLast(addr, parts[2]!, parts[3]!);
    }

    if (parts.length === 2) {
      const addr = validateAddr(parseM68kZ80Hex(parts[0]!).value);
      const v = parseM68kZ80Hex(parts[1]!);
      if (eqCompare !== null) {
        const size = inferM68kWidthFromHexLen(Math.max(v.len, eqCompare.len));
        return makeRamEntry(addr, size, v.value, eqCompare.value);
      }
      return makeRamEntry(addr, inferM68kWidthFromHexLen(v.len), v.value);
    }
    if (parts.length === 3 && parts[0] === "0" && parseExplicitM68kWidth(parts[1]!) === null) {
      const addr = validateAddr(parseM68kZ80Hex(parts[1]!).value);
      const v = parseM68kZ80Hex(parts[2]!);
      if (eqCompare !== null) {
        const size = inferM68kWidthFromHexLen(Math.max(v.len, eqCompare.len));
        return makeRamEntry(addr, size, v.value, eqCompare.value);
      }
      return makeRamEntry(addr, inferM68kWidthFromHexLen(v.len), v.value);
    }
    if (parts.length === 3) {
      const addr = validateAddr(parseM68kZ80Hex(parts[0]!).value);
      return decodeMidLast(addr, parts[1]!, parts[2]!);
    }
    if (parts.length === 4) {
      const regVal = parseM68kZ80Hex(parts[0]!).value;
      if (regVal > 0xff) {
        throw new Error("region_id must fit in u8");
      }
      if (regVal !== LYNX_CHEAT_REGION_RAM) {
        throw new Error(
          `Unsupported Atari Lynx cheat region ${regVal} (expected 0 = 64 KiB Main RAM)`,
        );
      }
      const addr = validateAddr(parseM68kZ80Hex(parts[1]!).value);
      return decodeMidLast(addr, parts[2]!, parts[3]!);
    }

    throw new Error(`Invalid Atari Lynx cheat syntax '${rawCode}'`);
  }
}
