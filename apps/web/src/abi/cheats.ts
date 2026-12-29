// SPDX-License-Identifier: MIT
// Universal Cheat Code parser (Raw, NES Game Genie, Pro Action Replay, Action Replay DS,
// PSP CWCheat, GBA GameShark / Action Replay v1/v3) & interactive RAM Searcher.

import type { CheatEntry, RamSearchHit, RamSearchOp, SystemSlug } from "./types.js";

const GAME_GENIE_ALPHABET = "APZLGITYEOXUKSVN";
const GBA_MAX_SLIDE_EXPANSION = 256;

function decodeGameGenieNibble(ch: string): number {
  const idx = GAME_GENIE_ALPHABET.indexOf(ch.toUpperCase());
  if (idx < 0) {
    throw new Error(`Invalid Game Genie character '${ch}'`);
  }
  return idx;
}

function makeCheatId(): string {
  return `cheat-${Date.now()}-${Math.random().toString(36).slice(2, 7)}`;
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
 * Parses a user cheat code into a structured CheatEntry:
 * - Raw RAM: `ADDR:VAL` (1-byte) or `ADDR:SIZE:VAL` (hex addr, size 1|2|4, hex val)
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

  // Raw format: ADDR:SIZE:VAL or ADDR:VAL
  const parts = cleaned.split(":");
  if (parts.length === 3) {
    const addr = Number.parseInt(parts[0]!, 16);
    const sizeNum = Number.parseInt(parts[1]!, 10);
    const value = Number.parseInt(parts[2]!, 16);
    if (!Number.isFinite(addr) || !Number.isFinite(value) || (sizeNum !== 1 && sizeNum !== 2 && sizeNum !== 4)) {
      throw new Error("Invalid raw cheat syntax. Expected HEX_ADDR:SIZE(1|2|4):HEX_VAL");
    }
    return {
      id: makeCheatId(),
      name: name?.trim() || `RAM $${addr.toString(16).toUpperCase().padStart(4, "0")}`,
      code: cleaned,
      kind: "ram-write",
      enabled: true,
      addr: addr >>> 0,
      size: sizeNum,
      value: value >>> 0,
    };
  }

  if (parts.length === 2 && /^[0-9A-F]{1,8}$/.test(parts[0]!) && /^[0-9A-F]{1,8}$/.test(parts[1]!)) {
    const addr = Number.parseInt(parts[0]!, 16);
    const value = Number.parseInt(parts[1]!, 16);
    return {
      id: makeCheatId(),
      name: name?.trim() || `RAM $${addr.toString(16).toUpperCase().padStart(4, "0")}`,
      code: cleaned,
      kind: "ram-write",
      enabled: true,
      addr: addr >>> 0,
      size: value > 0xffff ? 4 : value > 0xff ? 2 : 1,
      value: value >>> 0,
    };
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

  // 8-hex Pro Action Replay: AAAAAAVV
  if (/^[0-9A-F]{8}$/.test(cleaned)) {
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

  // NES Game Genie (6 or 8 letters)
  const ggClean = cleaned.replace(/-/g, "");
  if (ggClean.length === 6 || ggClean.length === 8) {
    const n: number[] = [];
    for (let i = 0; i < ggClean.length; i++) {
      n.push(decodeGameGenieNibble(ggClean[i]!));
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
    `Unrecognized cheat code '${rawCode}'. Use ADDR:VAL, ADDR:SIZE:VAL, GBA GameShark/AR (XXXXXXXX YYYYYYYY), PSP CWCheat (_L 0x0AAAAAAA 0x000000VV), 16-hex ARDS, 8-hex PAR, or 6/8-char NES Game Genie.`,
  );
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
