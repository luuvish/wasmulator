// SPDX-License-Identifier: MIT
// Universal Cheat Code parser (Raw, NES Game Genie, GB/GBC Game Genie, GB/GBC GameShark,
// GBA GameShark / Action Replay v1/v3, Pro Action Replay, Action Replay DS, PSP CWCheat)
// & interactive RAM Searcher.

import type { CheatEntry, RamSearchHit, RamSearchOp, SystemSlug } from "./types.js";

const NES_GAME_GENIE_ALPHABET = "APZLGITYEOXUKSVN";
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
 * `crates/runtime-common/src/cheat.rs::GbGameSharkDecoder`:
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

/**
 * Returns a system-appropriate cheat syntax hint for `<wmul-cheat-panel>`.
 */
export function getCheatFormatHint(systemSlug?: SystemSlug): string {
  switch (systemSlug) {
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
    default:
      return "Supports Raw (0000:FF), GBA GameShark/AR (02001234 000000FF), GB/GBC Game Genie (XXX-XXX / XXX-XXX-XXX), GB GameShark (01XXYYYY), PSP CWCheat, ARDS, Pro Action Replay, and NES Game Genie.";
  }
}

/**
 * Returns a system-appropriate cheat input placeholder for `<wmul-cheat-panel>`.
 */
export function getCheatPlaceholder(systemSlug?: SystemSlug): string {
  switch (systemSlug) {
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
    default:
      return "Code (e.g. 0000:80, 02001234 000000FF, _L 0x00000000 0x000000FF, SXIOPO)";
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

  // PCE explicit mode: Raw RAM/ROM colon syntax (above) + 8-hex non-hyphenated AAAAAAVV (matching Rust runtime-common)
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
