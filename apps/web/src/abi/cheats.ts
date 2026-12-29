// SPDX-License-Identifier: MIT
// Universal Cheat Code parser (Raw, NES Game Genie, Pro Action Replay) & interactive RAM Searcher.

import type { CheatEntry, RamSearchHit, RamSearchOp } from "./types.js";

const GAME_GENIE_ALPHABET = "APZLGITYEOXUKSVN";

function decodeGameGenieNibble(ch: string): number {
  const idx = GAME_GENIE_ALPHABET.indexOf(ch.toUpperCase());
  if (idx < 0) {
    throw new Error(`Invalid Game Genie character '${ch}'`);
  }
  return idx;
}

/**
 * Parses a user cheat code into a structured CheatEntry:
 * - Raw RAM: `ADDR:VAL` (1-byte) or `ADDR:SIZE:VAL` (hex addr, size 1|2|4, hex val)
 * - PSP CWCheat: `_L 0x0AAAAAAA 0x000000VV` (8-bit), `_L 0x1AAAAAAA 0x0000VVVV` (16-bit), `_L 0x2AAAAAAA 0xVVVVVVVV` (32-bit)
 * - Action Replay DS (ARDS): `XXXXXXXX YYYYYYYY` (16 hex digits)
 * - NES Game Genie: 6 or 8 letters from `APZLGITYEOXUKSVN` (ROM compare-and-replace)
 * - Pro Action Replay: 8 hex digits `AAAAAAVV` or `AAAAAA:VV`
 */
export function parseCheatCode(rawCode: string, name?: string): CheatEntry {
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
        id: `cheat-${Date.now()}-${Math.random().toString(36).slice(2, 7)}`,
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
      id: `cheat-${Date.now()}-${Math.random().toString(36).slice(2, 7)}`,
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
      id: `cheat-${Date.now()}-${Math.random().toString(36).slice(2, 7)}`,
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
        id: `cheat-${Date.now()}-${Math.random().toString(36).slice(2, 7)}`,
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
      id: `cheat-${Date.now()}-${Math.random().toString(36).slice(2, 7)}`,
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
        id: `cheat-${Date.now()}-${Math.random().toString(36).slice(2, 7)}`,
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
      id: `cheat-${Date.now()}-${Math.random().toString(36).slice(2, 7)}`,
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
    `Unrecognized cheat code '${rawCode}'. Use ADDR:VAL, ADDR:SIZE:VAL, PSP CWCheat (_L 0x0AAAAAAA 0x000000VV), 16-hex ARDS, 8-hex PAR, or 6/8-char NES Game Genie.`,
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
