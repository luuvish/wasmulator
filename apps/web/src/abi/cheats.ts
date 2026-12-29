// SPDX-License-Identifier: MIT
// Universal Cheat Code parser (Raw, NES Game Genie, GB/GBC Game Genie, GB/GBC GameShark,
// Pro Action Replay, Action Replay DS, PSP CWCheat) & interactive RAM Searcher.

import type { CheatEntry, RamSearchHit, RamSearchOp, SystemSlug } from "./types.js";

const NES_GAME_GENIE_ALPHABET = "APZLGITYEOXUKSVN";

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

/**
 * Returns a system-appropriate cheat syntax hint for `<wmul-cheat-panel>`.
 */
export function getCheatFormatHint(systemSlug?: SystemSlug): string {
  switch (systemSlug) {
    case "gb":
      return "Supports GB/GBC Game Genie (XXX-XXX or XXX-XXX-XXX), GameShark (01XXYYYY), and Raw RAM (C000:FF or C000:1:FF).";
    case "psp":
      return "Supports PSP CWCheat (_L 0x0AAAAAAA 0x000000VV) and Raw RAM (ADDR:VAL / ADDR:SIZE:VAL).";
    case "nds":
      return "Supports Action Replay DS (XXXXXXXX YYYYYYYY) and Raw RAM (ADDR:VAL / ADDR:SIZE:VAL).";
    default:
      return "Supports Raw (0000:FF), GB/GBC Game Genie (XXX-XXX / XXX-XXX-XXX), GB GameShark (01XXYYYY), PSP CWCheat, ARDS, Pro Action Replay, and NES Game Genie.";
  }
}

/**
 * Returns a system-appropriate cheat input placeholder for `<wmul-cheat-panel>`.
 */
export function getCheatPlaceholder(systemSlug?: SystemSlug): string {
  switch (systemSlug) {
    case "gb":
      return "Code (e.g. C000:FF, 001-50F, 001-50F-E6A, 01FF50C0)";
    case "psp":
      return "Code (e.g. _L 0x00000000 0x000000FF, 0000:80)";
    case "nds":
      return "Code (e.g. 02001234 000003E7, 0000:80)";
    default:
      return "Code (e.g. 0000:80, _L 0x00000000 0x000000FF, SXIOPO)";
  }
}

/**
 * Parses a user cheat code into a structured CheatEntry:
 * - Raw RAM: `ADDR:VAL` (1-byte) or `ADDR:SIZE:VAL` (hex addr, size 1|2|4, hex val)
 * - GB / GBC Game Genie: `XXX-XXX` (6 hex) or `XXX-XXX-XXX` (9 hex) ROM compare-and-replace
 * - GB / GBC GameShark: `01XXYYYY` (and `80-8F` SRAM `$A000-$BFFF`, `90-97` CGB WRAM bank prefixes, little-endian RAM addr)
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
    `Unrecognized cheat code '${rawCode}'. Use ADDR:VAL, ADDR:SIZE:VAL, GB Game Genie (XXX-XXX / XXX-XXX-XXX), GB GameShark (01XXYYYY), PSP CWCheat, 16-hex ARDS, 8-hex PAR, or 6/8-char NES Game Genie.`,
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
