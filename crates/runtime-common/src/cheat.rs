// SPDX-License-Identifier: MIT
//! Clean-room Universal Cheat Engine: NES/SNES Game Genie, Pro Action Replay, Action Replay DS
//! (`ArdsCheatDecoder`), Raw memory cheats, CoW Fastmem ROM patch coordinator, per-frame RAM
//! applicator, and interactive RAM Searcher.

use wasmulator_core_api::{
    CheatCodeDecoder, CheatDecodeError, CheatEntry, CheatKind, CheatTable, CheatWidth,
    DebugInspector, SystemId,
};

use crate::fastmem::FastmemPageTable;
use crate::hash::Sha256;

/// Decodes raw memory cheat syntax:
/// - `ADDR:VAL` (defaults to region `0`, 8-bit)
/// - `ADDR:SIZE:VAL` (`SIZE` in `8`/`1`, `16`/`2`, `32`/`4`)
/// - `REGION:ADDR:SIZE:VAL`
/// - Optional compare suffix `=COMP` (e.g. `075A:8:03=01` writes `03` only if current value is `01`).
#[derive(Copy, Clone, Debug, Default)]
pub struct RawCheatDecoder;

impl RawCheatDecoder {
    fn parse_hex(s: &str) -> Result<u32, CheatDecodeError> {
        let trimmed = s.trim().trim_start_matches("0x").trim_start_matches("0X");
        u32::from_str_radix(trimmed, 16)
            .map_err(|_| CheatDecodeError::InvalidSyntax(format!("invalid hex '{s}'")))
    }

    fn parse_width(s: &str) -> Result<CheatWidth, CheatDecodeError> {
        match s.trim() {
            "1" | "8" | "u8" | "U8" => Ok(CheatWidth::U8),
            "2" | "16" | "u16" | "U16" => Ok(CheatWidth::U16),
            "4" | "32" | "u32" | "U32" => Ok(CheatWidth::U32),
            other => Err(CheatDecodeError::InvalidSyntax(format!(
                "invalid width '{other}' (expected 8/16/32 or 1/2/4)"
            ))),
        }
    }
}

impl CheatCodeDecoder for RawCheatDecoder {
    fn format_name(&self) -> &'static str {
        "Raw"
    }

    fn decode(&self, code: &str) -> Result<CheatKind, CheatDecodeError> {
        let cleaned = code.trim();
        if cleaned.is_empty() {
            return Err(CheatDecodeError::EmptyCode);
        }
        let (main_part, compare) = if let Some((lhs, rhs)) = cleaned.split_once('=') {
            (lhs, Some(Self::parse_hex(rhs)?))
        } else {
            (cleaned, None)
        };

        let parts: Vec<&str> = main_part.split(':').collect();
        let (region_id, addr, width, value) = match parts.as_slice() {
            [a, v] => (
                0u8,
                Self::parse_hex(a)?,
                CheatWidth::U8,
                Self::parse_hex(v)?,
            ),
            [a, sz, v] => (
                0u8,
                Self::parse_hex(a)?,
                Self::parse_width(sz)?,
                Self::parse_hex(v)?,
            ),
            [r, a, sz, v] => {
                let reg = u8::try_from(Self::parse_hex(r)?).map_err(|_| {
                    CheatDecodeError::InvalidSyntax(String::from("region_id must fit in u8"))
                })?;
                (
                    reg,
                    Self::parse_hex(a)?,
                    Self::parse_width(sz)?,
                    Self::parse_hex(v)?,
                )
            }
            _ => {
                return Err(CheatDecodeError::InvalidSyntax(String::from(
                    "expected ADDR:VAL, ADDR:SIZE:VAL, or REGION:ADDR:SIZE:VAL",
                )));
            }
        };

        Ok(CheatKind::RamWrite {
            region_id,
            addr,
            value,
            width,
            compare,
        })
    }
}

/// Clean-room 6-character and 8-character NES Game Genie decoder (`APZLGITYEOXUKSVN` alphabet).
#[derive(Copy, Clone, Debug, Default)]
pub struct NesGameGenieDecoder;

impl NesGameGenieDecoder {
    fn decode_char(c: char) -> Result<u8, CheatDecodeError> {
        match c.to_ascii_uppercase() {
            'A' => Ok(0x0),
            'P' => Ok(0x1),
            'Z' => Ok(0x2),
            'L' => Ok(0x3),
            'G' => Ok(0x4),
            'I' => Ok(0x5),
            'T' => Ok(0x6),
            'Y' => Ok(0x7),
            'E' => Ok(0x8),
            'O' => Ok(0x9),
            'X' => Ok(0xA),
            'U' => Ok(0xB),
            'K' => Ok(0xC),
            'S' => Ok(0xD),
            'V' => Ok(0xE),
            'N' => Ok(0xF),
            other => Err(CheatDecodeError::InvalidCharacter(other)),
        }
    }
}

impl CheatCodeDecoder for NesGameGenieDecoder {
    fn format_name(&self) -> &'static str {
        "NES Game Genie"
    }

    fn decode(&self, code: &str) -> Result<CheatKind, CheatDecodeError> {
        let chars: Vec<char> = code
            .trim()
            .chars()
            .filter(|&c| c != '-' && !c.is_ascii_whitespace())
            .collect();
        if chars.is_empty() {
            return Err(CheatDecodeError::EmptyCode);
        }
        if chars.len() != 6 && chars.len() != 8 {
            return Err(CheatDecodeError::InvalidLength {
                expected: "6 or 8",
                actual: chars.len(),
            });
        }

        let mut n = [0u16; 8];
        for (i, &ch) in chars.iter().enumerate() {
            n[i] = Self::decode_char(ch)? as u16;
        }

        let address = 0x8000u16
            | ((n[3] & 7) << 12)
            | ((n[5] & 7) << 8)
            | ((n[4] & 8) << 8)
            | ((n[2] & 7) << 4)
            | ((n[1] & 8) << 4)
            | (n[4] & 7)
            | (n[3] & 8);

        if chars.len() == 6 {
            let value = (((n[1] & 7) << 4) | ((n[0] & 8) << 4) | (n[0] & 7) | (n[5] & 8)) as u8;
            Ok(CheatKind::RomCompareReplace {
                addr: address as u32,
                value,
                compare: None,
            })
        } else {
            let value = (((n[1] & 7) << 4) | ((n[0] & 8) << 4) | (n[0] & 7) | (n[7] & 8)) as u8;
            let compare = (((n[7] & 7) << 4) | ((n[6] & 8) << 4) | (n[6] & 7) | (n[5] & 8)) as u8;
            Ok(CheatKind::RomCompareReplace {
                addr: address as u32,
                value,
                compare: Some(compare),
            })
        }
    }
}

/// Clean-room 8-character SNES Game Genie decoder (`XXXX-XXXX`, `DF4709156BC8A23E` alphabet).
#[derive(Copy, Clone, Debug, Default)]
pub struct SnesGameGenieDecoder;

impl SnesGameGenieDecoder {
    fn decode_char(c: char) -> Result<u32, CheatDecodeError> {
        match c.to_ascii_uppercase() {
            'D' => Ok(0x0),
            'F' => Ok(0x1),
            '4' => Ok(0x2),
            '7' => Ok(0x3),
            '0' => Ok(0x4),
            '9' => Ok(0x5),
            '1' => Ok(0x6),
            '5' => Ok(0x7),
            '6' => Ok(0x8),
            'B' => Ok(0x9),
            'C' => Ok(0xA),
            '8' => Ok(0xB),
            'A' => Ok(0xC),
            '2' => Ok(0xD),
            '3' => Ok(0xE),
            'E' => Ok(0xF),
            other => Err(CheatDecodeError::InvalidCharacter(other)),
        }
    }
}

impl CheatCodeDecoder for SnesGameGenieDecoder {
    fn format_name(&self) -> &'static str {
        "SNES Game Genie"
    }

    fn decode(&self, code: &str) -> Result<CheatKind, CheatDecodeError> {
        let chars: Vec<char> = code
            .trim()
            .chars()
            .filter(|&c| c != '-' && !c.is_ascii_whitespace())
            .collect();
        if chars.is_empty() {
            return Err(CheatDecodeError::EmptyCode);
        }
        if chars.len() != 8 {
            return Err(CheatDecodeError::InvalidLength {
                expected: "8",
                actual: chars.len(),
            });
        }

        let mut n = [0u32; 8];
        for (i, &ch) in chars.iter().enumerate() {
            n[i] = Self::decode_char(ch)?;
        }

        let value = ((n[0] << 4) | n[1]) as u8;
        let x = (n[2] << 20) | (n[3] << 16) | (n[4] << 12) | (n[5] << 8) | (n[6] << 4) | n[7];
        let addr = ((x & 0x003C00) << 10)
            | ((x & 0x00003C) << 14)
            | ((x & 0xF00000) >> 8)
            | ((x & 0x000003) << 10)
            | ((x & 0x00C000) >> 6)
            | ((x & 0x0F0000) >> 12)
            | ((x & 0x0003C0) >> 6);

        Ok(CheatKind::RomCompareReplace {
            addr,
            value,
            compare: None,
        })
    }
}

/// Clean-room 8-hex-digit Pro Action Replay decoder (`AAAAAAVV` or `AAAAAA:VV`).
#[derive(Copy, Clone, Debug, Default)]
pub struct ProActionReplayDecoder;

impl CheatCodeDecoder for ProActionReplayDecoder {
    fn format_name(&self) -> &'static str {
        "Pro Action Replay"
    }

    fn decode(&self, code: &str) -> Result<CheatKind, CheatDecodeError> {
        let hex: String = code
            .trim()
            .chars()
            .filter(|&c| c != ':' && c != '-' && !c.is_ascii_whitespace())
            .collect();
        if hex.is_empty() {
            return Err(CheatDecodeError::EmptyCode);
        }
        if hex.len() != 8 {
            return Err(CheatDecodeError::InvalidLength {
                expected: "8 hex digits",
                actual: hex.len(),
            });
        }
        let raw = u32::from_str_radix(&hex, 16)
            .map_err(|_| CheatDecodeError::InvalidSyntax(format!("non-hex PAR code '{code}'")))?;
        let addr = (raw >> 8) & 0x00FF_FFFF;
        let value = raw & 0xFF;
        Ok(CheatKind::RamWrite {
            region_id: 0,
            addr,
            value,
            width: CheatWidth::U8,
            compare: None,
        })
    }
}

/// Clean-room Action Replay DS (ARDS) cheat decoder supporting standard 8+8 hex lines
/// (`XXXXXXXX YYYYYYYY` — single-line or multi-line separated by `;`, newlines, or whitespace).
///
/// Supported ARDS opcodes:
/// - `0x0`: 32-bit RAM write (`[addr + offset] = YYYYYYYY`)
/// - `0x1`: 16-bit RAM write (`[addr + offset] = YYYY`)
/// - `0x2`: 8-bit RAM write (`[addr + offset] = YY`)
/// - `0x3..=0xA`: 32-bit and 16-bit masked conditionals (exact `0x5` / unmasked `0x9` equality
///   guards targeting the same address and width map directly to `CheatKind::RamWrite { compare }`)
/// - `0xD0000000 00000000`: End-if block terminator
/// - `0xD1000000 00000000`: End-repeat terminator
/// - `0xD2000000 00000000`: Full terminator (resets offset register and active conditional stack)
/// - `0xD3000000 YYYYYYYY`: Set offset register (`offset = YYYYYYYY`)
/// - `0xDC000000 YYYYYYYY`: Add to offset register (`offset += YYYYYYYY`)
/// - `0xE`: Multi-byte patch block (`EXXXXXXX NNNNNNNN` followed by `ceil(N / 8)` 8-byte data lines)
#[derive(Copy, Clone, Debug, Default)]
pub struct ArdsCheatDecoder;

#[derive(Copy, Clone, Debug)]
enum ArdsCondition {
    Equal {
        addr: u32,
        width: CheatWidth,
        expected: u32,
    },
    Other,
}

impl ArdsCheatDecoder {
    /// Parses a single-line or multi-line Action Replay DS script into zero or more clean
    /// [`CheatKind::RamWrite`] entries.
    pub fn decode_script(code: &str) -> Result<Vec<CheatKind>, CheatDecodeError> {
        let tokens: Vec<&str> = code
            .split(|c: char| c.is_ascii_whitespace() || c == ';')
            .filter(|tok| !tok.is_empty())
            .collect();
        if tokens.is_empty() {
            return Err(CheatDecodeError::EmptyCode);
        }

        let mut words = Vec::with_capacity(tokens.len());
        for tok in tokens {
            if let Some(bad) = tok.chars().find(|c| !c.is_ascii_hexdigit()) {
                return Err(CheatDecodeError::InvalidCharacter(bad));
            }
            if tok.len() != 8 {
                return Err(CheatDecodeError::InvalidLength {
                    expected: "8 hex digits per ARDS word",
                    actual: tok.len(),
                });
            }
            let val = u32::from_str_radix(tok, 16).map_err(|_| {
                CheatDecodeError::InvalidSyntax(format!("invalid ARDS hex '{tok}'"))
            })?;
            words.push(val);
        }

        if words.len() % 2 != 0 {
            return Err(CheatDecodeError::InvalidLength {
                expected: "pairs of 8-hex ARDS words (XXXXXXXX YYYYYYYY)",
                actual: words.len(),
            });
        }

        let lines: Vec<(u32, u32)> = words
            .chunks_exact(2)
            .map(|pair| (pair[0], pair[1]))
            .collect();

        let mut writes = Vec::new();
        let mut offset = 0u32;
        let mut cond_stack: Vec<ArdsCondition> = Vec::new();
        let mut idx = 0usize;

        while idx < lines.len() {
            let (w0, w1) = lines[idx];
            idx += 1;
            let op = (w0 >> 28) & 0xF;
            let addr_28 = w0 & 0x0FFF_FFFF;

            match op {
                0x0 => {
                    let addr = offset.wrapping_add(addr_28);
                    let compare = match cond_stack.last().copied() {
                        Some(ArdsCondition::Equal {
                            addr: ca,
                            width: CheatWidth::U32,
                            expected,
                        }) if ca == addr => Some(expected),
                        _ => None,
                    };
                    writes.push(CheatKind::RamWrite {
                        region_id: 0,
                        addr,
                        value: w1,
                        width: CheatWidth::U32,
                        compare,
                    });
                }
                0x1 => {
                    let addr = offset.wrapping_add(addr_28);
                    let compare = match cond_stack.last().copied() {
                        Some(ArdsCondition::Equal {
                            addr: ca,
                            width: CheatWidth::U16,
                            expected,
                        }) if ca == addr => Some(expected),
                        _ => None,
                    };
                    writes.push(CheatKind::RamWrite {
                        region_id: 0,
                        addr,
                        value: w1 & 0xFFFF,
                        width: CheatWidth::U16,
                        compare,
                    });
                }
                0x2 => {
                    let addr = offset.wrapping_add(addr_28);
                    writes.push(CheatKind::RamWrite {
                        region_id: 0,
                        addr,
                        value: w1 & 0xFF,
                        width: CheatWidth::U8,
                        compare: None,
                    });
                }
                0x3..=0xA => {
                    let check_addr = if addr_28 == 0 { offset } else { addr_28 };
                    let cond = match op {
                        0x5 => ArdsCondition::Equal {
                            addr: check_addr,
                            width: CheatWidth::U32,
                            expected: w1,
                        },
                        0x9 if (w1 >> 16) == 0 => ArdsCondition::Equal {
                            addr: check_addr,
                            width: CheatWidth::U16,
                            expected: w1 & 0xFFFF,
                        },
                        _ => ArdsCondition::Other,
                    };
                    cond_stack.push(cond);
                }
                0xD => {
                    let sub = (w0 >> 24) & 0xFF;
                    let low24 = w0 & 0x00FF_FFFF;
                    match sub {
                        0xD0 if low24 == 0 && w1 == 0 => {
                            let _ = cond_stack.pop();
                        }
                        0xD1 if low24 == 0 && w1 == 0 => {}
                        0xD2 if low24 == 0 && w1 == 0 => {
                            offset = 0;
                            cond_stack.clear();
                        }
                        0xD3 if low24 == 0 => {
                            offset = w1;
                        }
                        0xDC if low24 == 0 => {
                            offset = offset.wrapping_add(w1);
                        }
                        _ => {
                            return Err(CheatDecodeError::UnsupportedFormat(format!(
                                "unsupported ARDS control code {w0:08X} {w1:08X}"
                            )));
                        }
                    }
                }
                0xE => {
                    let base_addr = offset.wrapping_add(addr_28);
                    let byte_len = w1 as u64;
                    let data_lines_u64 = byte_len.div_ceil(8);
                    let remaining_lines = (lines.len() - idx) as u64;
                    if data_lines_u64 > remaining_lines {
                        return Err(CheatDecodeError::InvalidSyntax(format!(
                            "truncated ARDS 0xE patch block: needs {data_lines_u64} data lines for {byte_len} bytes, only {remaining_lines} available"
                        )));
                    }
                    let data_lines = data_lines_u64 as usize;
                    let mut patch = Vec::with_capacity(data_lines * 8);
                    for &(d0, d1) in &lines[idx..idx + data_lines] {
                        patch.extend_from_slice(&d0.to_le_bytes());
                        patch.extend_from_slice(&d1.to_le_bytes());
                    }
                    idx += data_lines;
                    patch.truncate(byte_len as usize);

                    let mut pos = 0usize;
                    while pos + 4 <= patch.len() {
                        let val = u32::from_le_bytes([
                            patch[pos],
                            patch[pos + 1],
                            patch[pos + 2],
                            patch[pos + 3],
                        ]);
                        writes.push(CheatKind::RamWrite {
                            region_id: 0,
                            addr: base_addr.wrapping_add(pos as u32),
                            value: val,
                            width: CheatWidth::U32,
                            compare: None,
                        });
                        pos += 4;
                    }
                    if pos + 2 <= patch.len() {
                        let val = u16::from_le_bytes([patch[pos], patch[pos + 1]]) as u32;
                        writes.push(CheatKind::RamWrite {
                            region_id: 0,
                            addr: base_addr.wrapping_add(pos as u32),
                            value: val,
                            width: CheatWidth::U16,
                            compare: None,
                        });
                        pos += 2;
                    }
                    if pos < patch.len() {
                        writes.push(CheatKind::RamWrite {
                            region_id: 0,
                            addr: base_addr.wrapping_add(pos as u32),
                            value: patch[pos] as u32,
                            width: CheatWidth::U8,
                            compare: None,
                        });
                    }
                }
                _ => {
                    return Err(CheatDecodeError::UnsupportedFormat(format!(
                        "unsupported ARDS opcode 0x{op:X} in '{w0:08X} {w1:08X}'"
                    )));
                }
            }
        }

        Ok(writes)
    }
}

impl CheatCodeDecoder for ArdsCheatDecoder {
    fn format_name(&self) -> &'static str {
        "Action Replay DS"
    }

    fn decode(&self, code: &str) -> Result<CheatKind, CheatDecodeError> {
        let writes = Self::decode_script(code)?;
        match writes.as_slice() {
            [single] => Ok(*single),
            [] => Err(CheatDecodeError::InvalidSyntax(String::from(
                "ARDS script produced no RAM write operations",
            ))),
            many => Err(CheatDecodeError::InvalidSyntax(format!(
                "ARDS script produced {} writes; use ArdsCheatDecoder::decode_script",
                many.len()
            ))),
        }
    }
}

/// Platform-wide Cheat Engine coordinating decoding, per-frame RAM application, and CoW ROM
/// patching with zero hot-loop cost.
#[derive(Clone, Debug, Default)]
pub struct CheatEngine {
    table: CheatTable,
    last_rom_sync_revision: u64,
}

impl CheatEngine {
    pub fn new() -> Self {
        Self {
            table: CheatTable::new(),
            last_rom_sync_revision: u64::MAX,
        }
    }

    #[inline]
    pub fn table(&self) -> &CheatTable {
        &self.table
    }

    #[inline]
    pub fn table_mut(&mut self) -> &mut CheatTable {
        &mut self.table
    }

    /// Replaces the entire cheat table (e.g. from Web UI or CLI config).
    pub fn replace_table(&mut self, table: CheatTable) {
        self.table = table;
        self.last_rom_sync_revision = u64::MAX;
    }

    /// Auto-detects format (`Raw`, `NES Game Genie`, `SNES Game Genie`, `Pro Action Replay`,
    /// `Action Replay DS`) for `system`, decodes `code`, and adds enabled entry/entries to the
    /// table (returning the first added entry ID).
    pub fn parse_and_add(
        &mut self,
        system: SystemId,
        name: impl Into<String>,
        code: &str,
    ) -> Result<u32, CheatDecodeError> {
        let trimmed = code.trim();
        if trimmed.is_empty() {
            return Err(CheatDecodeError::EmptyCode);
        }
        if system == SystemId::Nds && !trimmed.contains(':') {
            let stripped: String = trimmed
                .chars()
                .filter(|&c| c != '-' && !c.is_ascii_whitespace())
                .collect();
            if !(stripped.len() == 8 && stripped.chars().all(|c| c.is_ascii_hexdigit())) {
                let kinds = ArdsCheatDecoder::decode_script(trimmed)?;
                if kinds.is_empty() {
                    return Err(CheatDecodeError::InvalidSyntax(String::from(
                        "ARDS script produced no RAM write operations",
                    )));
                }
                let label = name.into();
                let mut first_id = 0u32;
                for (i, kind) in kinds.into_iter().enumerate() {
                    let id = self.table.add(CheatEntry {
                        id: 0,
                        name: label.clone(),
                        raw_code: trimmed.to_string(),
                        enabled: true,
                        kind,
                    });
                    if i == 0 {
                        first_id = id;
                    }
                }
                return Ok(first_id);
            }
        }
        let kind = Self::decode_for_system(system, code)?;
        let id = self.table.add(CheatEntry {
            id: 0,
            name: name.into(),
            raw_code: trimmed.to_string(),
            enabled: true,
            kind,
        });
        Ok(id)
    }

    /// Decodes a user-entered code string using system-appropriate format detection.
    pub fn decode_for_system(system: SystemId, code: &str) -> Result<CheatKind, CheatDecodeError> {
        let trimmed = code.trim();
        if trimmed.is_empty() {
            return Err(CheatDecodeError::EmptyCode);
        }

        // Raw syntax always contains ':' (with 2..4 segments or '=' compare).
        if trimmed.contains(':') {
            // Distinguish `AAAAAA:VV` (6-hex + 2-hex PAR) from Raw `ADDR:VAL`? Both map cleanly to
            // an 8-bit RAM write at `addr`, so Raw handles both seamlessly!
            return RawCheatDecoder.decode(trimmed);
        }

        let stripped: String = trimmed
            .chars()
            .filter(|&c| c != '-' && !c.is_ascii_whitespace())
            .collect();
        match system {
            SystemId::Nes => {
                if (stripped.len() == 6 || stripped.len() == 8)
                    && stripped.chars().all(|c| c.is_ascii_alphabetic())
                {
                    NesGameGenieDecoder.decode(trimmed)
                } else if stripped.len() == 8 && stripped.chars().all(|c| c.is_ascii_hexdigit()) {
                    ProActionReplayDecoder.decode(trimmed)
                } else {
                    Err(CheatDecodeError::UnsupportedFormat(trimmed.to_string()))
                }
            }
            SystemId::Snes => {
                if trimmed.contains('-') && stripped.len() == 8 {
                    SnesGameGenieDecoder.decode(trimmed)
                } else if stripped.len() == 8 && stripped.chars().all(|c| c.is_ascii_hexdigit()) {
                    ProActionReplayDecoder.decode(trimmed)
                } else {
                    Err(CheatDecodeError::UnsupportedFormat(trimmed.to_string()))
                }
            }
            SystemId::Nds => {
                if stripped.len() == 8 && stripped.chars().all(|c| c.is_ascii_hexdigit()) {
                    ProActionReplayDecoder.decode(trimmed)
                } else {
                    ArdsCheatDecoder.decode(trimmed)
                }
            }
            SystemId::Msx | SystemId::Psp => {
                if stripped.len() == 8 && stripped.chars().all(|c| c.is_ascii_hexdigit()) {
                    ProActionReplayDecoder.decode(trimmed)
                } else {
                    Err(CheatDecodeError::UnsupportedFormat(trimmed.to_string()))
                }
            }
        }
    }

    /// Applies all enabled `CheatKind::RamWrite` entries once per frame against `target` via
    /// caller-supplied `(read, write)` callbacks (single `&mut T` avoids split-borrow conflicts).
    pub fn apply_frame_ram_cheats<T, R, W>(
        &self,
        target: &mut T,
        mut read: R,
        mut write: W,
    ) -> usize
    where
        R: FnMut(&T, u8, u32, CheatWidth) -> Option<u32>,
        W: FnMut(&mut T, u8, u32, u32, CheatWidth),
    {
        let mut applied = 0usize;
        for entry in self.table.active_ram_cheats() {
            if let CheatKind::RamWrite {
                region_id,
                addr,
                value,
                width,
                compare,
            } = entry.kind
            {
                if let Some(expected) = compare {
                    if read(target, region_id, addr, width) != Some(expected) {
                        continue;
                    }
                }
                write(target, region_id, addr, value, width);
                applied += 1;
            }
        }
        applied
    }

    /// Applies all enabled `CheatKind::RamWrite` entries through a core's [`DebugInspector`].
    pub fn apply_frame_to_inspector(&self, inspector: &mut dyn DebugInspector) -> usize {
        let mut applied = 0usize;
        for entry in self.table.active_ram_cheats() {
            if let CheatKind::RamWrite {
                region_id,
                addr,
                value,
                width,
                compare,
            } = entry.kind
            {
                let n = width.byte_len();
                if let Some(expected) = compare {
                    let mut cur = [0u8; 4];
                    if inspector.read_memory(region_id, addr, &mut cur[..n]) != n {
                        continue;
                    }
                    let actual = u32::from_le_bytes(cur);
                    if actual != expected {
                        continue;
                    }
                }
                let bytes = value.to_le_bytes();
                if inspector.write_memory(region_id, addr, &bytes[..n]) == n {
                    applied += 1;
                }
            }
        }
        applied
    }

    /// Synchronizes CoW ROM patch pages in `page_table` ONLY when the cheat table revision has
    /// changed (O(1) no-op on every normal frame).
    pub fn sync_rom_cheats(&mut self, page_table: &mut FastmemPageTable, rom: &[u8]) -> usize {
        let rev = self.table.revision();
        if rev == self.last_rom_sync_revision {
            return 0;
        }
        self.last_rom_sync_revision = rev;
        page_table.apply_rom_cheats(rom, self.table.entries())
    }

    /// Computes a deterministic SHA-256 hash of all currently active cheats (for `WMOV` headers).
    /// Returns all zeros when no cheats are enabled.
    pub fn active_table_hash(&self) -> [u8; 32] {
        if !self.table.has_active_cheats() {
            return [0u8; 32];
        }
        let mut hasher = Sha256::new();
        for entry in self.table.active_entries() {
            match entry.kind {
                CheatKind::RamWrite {
                    region_id,
                    addr,
                    value,
                    width,
                    compare,
                } => {
                    hasher.update(&[1, region_id, width as u8]);
                    hasher.update(&addr.to_le_bytes());
                    hasher.update(&value.to_le_bytes());
                    match compare {
                        Some(c) => {
                            hasher.update(&[1]);
                            hasher.update(&c.to_le_bytes());
                        }
                        None => hasher.update(&[0]),
                    }
                }
                CheatKind::RomCompareReplace {
                    addr,
                    value,
                    compare,
                } => {
                    hasher.update(&[2, value]);
                    hasher.update(&addr.to_le_bytes());
                    match compare {
                        Some(c) => hasher.update(&[1, c]),
                        None => hasher.update(&[0]),
                    }
                }
            }
        }
        hasher.finalize()
    }
}

/// Element width and endianness for interactive [`RamSearcher`].
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum SearchWidth {
    U8,
    U16Le,
    U16Be,
    U32Le,
    U32Be,
}

impl SearchWidth {
    #[inline]
    pub const fn byte_len(self) -> usize {
        match self {
            Self::U8 => 1,
            Self::U16Le | Self::U16Be => 2,
            Self::U32Le | Self::U32Be => 4,
        }
    }

    #[inline]
    fn read(self, mem: &[u8], offset: usize) -> Option<u32> {
        match self {
            Self::U8 => mem.get(offset).map(|&b| b as u32),
            Self::U16Le => {
                let s = mem.get(offset..offset + 2)?;
                Some(u16::from_le_bytes([s[0], s[1]]) as u32)
            }
            Self::U16Be => {
                let s = mem.get(offset..offset + 2)?;
                Some(u16::from_be_bytes([s[0], s[1]]) as u32)
            }
            Self::U32Le => {
                let s = mem.get(offset..offset + 4)?;
                Some(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
            }
            Self::U32Be => {
                let s = mem.get(offset..offset + 4)?;
                Some(u32::from_be_bytes([s[0], s[1], s[2], s[3]]))
            }
        }
    }
}

/// Comparison predicate applied during interactive RAM cheat searching.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum SearchFilter {
    Exact(u32),
    NotEqual(u32),
    GreaterThan(u32),
    LessThan(u32),
    Changed,
    Unchanged,
    Increased,
    Decreased,
    IncreasedBy(u32),
    DecreasedBy(u32),
}

/// Matching address candidate tracked by [`RamSearcher`].
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct RamCandidate {
    pub offset: u32,
    pub previous: u32,
    pub current: u32,
}

/// Interactive RAM value search engine for Web UI (`<wmul-cheat-panel>`) and CLI TUI.
#[derive(Clone, Debug)]
pub struct RamSearcher {
    width: SearchWidth,
    candidates: Vec<RamCandidate>,
}

impl RamSearcher {
    pub fn new(width: SearchWidth) -> Self {
        Self {
            width,
            candidates: Vec::new(),
        }
    }

    #[inline]
    pub const fn width(&self) -> SearchWidth {
        self.width
    }

    #[inline]
    pub fn candidates(&self) -> &[RamCandidate] {
        &self.candidates
    }

    /// Initializes the candidate list from an initial RAM snapshot, optionally applying an
    /// immediate `initial_filter` (e.g. `Some(SearchFilter::Exact(3))`).
    pub fn start(&mut self, mem: &[u8], width: SearchWidth, initial_filter: Option<SearchFilter>) {
        self.width = width;
        self.candidates.clear();
        let step = width.byte_len();
        if mem.len() < step {
            return;
        }
        for offset in 0..=mem.len() - step {
            if let Some(val) = width.read(mem, offset) {
                let keep = match initial_filter {
                    Some(SearchFilter::Exact(target)) => val == target,
                    Some(SearchFilter::NotEqual(target)) => val != target,
                    Some(SearchFilter::GreaterThan(target)) => val > target,
                    Some(SearchFilter::LessThan(target)) => val < target,
                    _ => true,
                };
                if keep {
                    self.candidates.push(RamCandidate {
                        offset: offset as u32,
                        previous: val,
                        current: val,
                    });
                }
            }
        }
    }

    /// Refines the candidate list against a newer RAM snapshot and returns the surviving matches.
    pub fn filter(&mut self, mem: &[u8], filter: SearchFilter) -> &[RamCandidate] {
        let width = self.width;
        self.candidates.retain_mut(|cand| {
            let Some(new_val) = width.read(mem, cand.offset as usize) else {
                return false;
            };
            let prev = cand.current;
            let keep = match filter {
                SearchFilter::Exact(v) => new_val == v,
                SearchFilter::NotEqual(v) => new_val != v,
                SearchFilter::GreaterThan(v) => new_val > v,
                SearchFilter::LessThan(v) => new_val < v,
                SearchFilter::Changed => new_val != prev,
                SearchFilter::Unchanged => new_val == prev,
                SearchFilter::Increased => new_val > prev,
                SearchFilter::Decreased => new_val < prev,
                SearchFilter::IncreasedBy(d) => new_val == prev.wrapping_add(d),
                SearchFilter::DecreasedBy(d) => prev == new_val.wrapping_add(d),
            };
            if keep {
                cand.previous = prev;
                cand.current = new_val;
            }
            keep
        });
        &self.candidates
    }
}

impl Default for RamSearcher {
    fn default() -> Self {
        Self::new(SearchWidth::U8)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fastmem::PAGE_SIZE;

    #[test]
    fn nes_game_genie_6_and_8_char_decode() {
        let c6 = NesGameGenieDecoder.decode("GOSSIP").unwrap();
        assert_eq!(
            c6,
            CheatKind::RomCompareReplace {
                addr: 0xD1DD,
                value: 0x14,
                compare: None
            }
        );

        let c8 = NesGameGenieDecoder.decode("APZLGITY").unwrap();
        assert_eq!(
            c8,
            CheatKind::RomCompareReplace {
                addr: 0xB524,
                value: 0x10,
                compare: Some(0x76)
            }
        );
    }

    #[test]
    fn snes_game_genie_par_and_raw_decode() {
        let snes = SnesGameGenieDecoder.decode("3C6D-4DDD").unwrap();
        assert_eq!(
            snes,
            CheatKind::RomCompareReplace {
                addr: 0x80_8000,
                value: 0xEA,
                compare: None
            }
        );

        let par = ProActionReplayDecoder.decode("7E0DBE63").unwrap();
        assert_eq!(
            par,
            CheatKind::RamWrite {
                region_id: 0,
                addr: 0x7E_0DBE,
                value: 0x63,
                width: CheatWidth::U8,
                compare: None,
            }
        );

        let raw = RawCheatDecoder.decode("01:075A:16:03E7=0005").unwrap();
        assert_eq!(
            raw,
            CheatKind::RamWrite {
                region_id: 1,
                addr: 0x075A,
                value: 0x03E7,
                width: CheatWidth::U16,
                compare: Some(5),
            }
        );
    }

    #[test]
    fn cheat_engine_ram_apply_and_cow_sync() {
        let mut engine = CheatEngine::new();
        assert_eq!(engine.active_table_hash(), [0u8; 32]);

        engine
            .parse_and_add(SystemId::Nes, "Lives", "075A:8:09")
            .unwrap();
        engine
            .parse_and_add(SystemId::Nes, "GG6", "GOSSIP")
            .unwrap();
        assert_ne!(engine.active_table_hash(), [0u8; 32]);

        let mut wram = vec![0u8; 0x800];
        let applied = engine.apply_frame_ram_cheats(
            &mut wram,
            |ram, _, addr, _| ram.get(addr as usize).map(|&b| b as u32),
            |ram, _, addr, val, _| {
                if let Some(slot) = ram.get_mut(addr as usize) {
                    *slot = val as u8;
                }
            },
        );
        assert_eq!(applied, 1);
        assert_eq!(wram[0x75A], 9);

        let rom = vec![0x33u8; PAGE_SIZE * 8];
        let mut pt = FastmemPageTable::new(16, 1);
        // Map $D000..$DFFF to rom page 5.
        pt.map_rom_page(0xD, PAGE_SIZE * 5);
        assert_eq!(engine.sync_rom_cheats(&mut pt, &rom), 1);
        assert_eq!(pt.read_u8(0xD1DD, &wram, &rom), Some(0x14));
        // Second sync with unchanged revision is a zero-work no-op.
        assert_eq!(engine.sync_rom_cheats(&mut pt, &rom), 0);
    }

    #[test]
    fn ram_searcher_narrows_candidates() {
        let mut mem = vec![0u8; 64];
        mem[10] = 3;
        mem[25] = 3;
        mem[40] = 5;

        let mut searcher = RamSearcher::default();
        searcher.start(&mem, SearchWidth::U8, Some(SearchFilter::Exact(3)));
        assert_eq!(searcher.candidates().len(), 2);

        mem[10] = 2; // decreased by 1
        mem[25] = 3; // unchanged
        let matches = searcher.filter(&mem, SearchFilter::DecreasedBy(1));
        assert_eq!(matches.len(), 1);
        assert_eq!(
            matches[0],
            RamCandidate {
                offset: 10,
                previous: 3,
                current: 2
            }
        );
    }

    #[test]
    fn ards_decodes_8_16_32_bit_writes() {
        assert_eq!(ArdsCheatDecoder.format_name(), "Action Replay DS");

        let w32 = ArdsCheatDecoder.decode("020A1234 12345678").unwrap();
        assert_eq!(
            w32,
            CheatKind::RamWrite {
                region_id: 0,
                addr: 0x020A_1234,
                value: 0x1234_5678,
                width: CheatWidth::U32,
                compare: None,
            }
        );

        let w16 = ArdsCheatDecoder.decode("120A1238 ABCD03E7").unwrap();
        assert_eq!(
            w16,
            CheatKind::RamWrite {
                region_id: 0,
                addr: 0x020A_1238,
                value: 0x03E7,
                width: CheatWidth::U16,
                compare: None,
            }
        );

        let w8 = ArdsCheatDecoder.decode("220A123A FFFFFF63").unwrap();
        assert_eq!(
            w8,
            CheatKind::RamWrite {
                region_id: 0,
                addr: 0x020A_123A,
                value: 0x63,
                width: CheatWidth::U8,
                compare: None,
            }
        );
    }

    #[test]
    fn ards_decodes_offset_conditionals_patch_block_and_terminator() {
        // D3 sets offset, DC adds to offset, D2 resets offset and clears conditionals.
        let offset_script = "\
            D3000000 02000000\n\
            000A1000 DEADBEEF\n\
            DC000000 00000100\n\
            100A1004 00001234; 200A1006 0000007F\n\
            D2000000 00000000\n\
            220B0000 00000001";
        let writes = ArdsCheatDecoder::decode_script(offset_script).unwrap();
        assert_eq!(
            writes,
            vec![
                CheatKind::RamWrite {
                    region_id: 0,
                    addr: 0x020A_1000,
                    value: 0xDEAD_BEEF,
                    width: CheatWidth::U32,
                    compare: None,
                },
                CheatKind::RamWrite {
                    region_id: 0,
                    addr: 0x020A_1104,
                    value: 0x1234,
                    width: CheatWidth::U16,
                    compare: None,
                },
                CheatKind::RamWrite {
                    region_id: 0,
                    addr: 0x020A_1106,
                    value: 0x7F,
                    width: CheatWidth::U8,
                    compare: None,
                },
                CheatKind::RamWrite {
                    region_id: 0,
                    addr: 0x020B_0000,
                    value: 0x01,
                    width: CheatWidth::U8,
                    compare: None,
                },
            ]
        );

        // Single offset-adjusted write also works via CheatCodeDecoder::decode.
        let single_offset = ArdsCheatDecoder
            .decode("D3000000 02000000; 00000040 00000099; D2000000 00000000")
            .unwrap();
        assert_eq!(
            single_offset,
            CheatKind::RamWrite {
                region_id: 0,
                addr: 0x0200_0040,
                value: 0x99,
                width: CheatWidth::U32,
                compare: None,
            }
        );

        // Conditionals 0x3..=0xA: exact 0x5 and unmasked 0x9 preserve `compare`, others parse cleanly.
        let cond_script = "\
            52001000 00000005\n\
            02001000 00000009\n\
            D0000000 00000000\n\
            92001004 0000000A\n\
            12001004 000000FF\n\
            D0000000 00000000\n\
            94000130 FFFB0000\n\
            32001008 00000010\n\
            4200100C 00000020\n\
            62001010 00000000\n\
            72001014 00000001\n\
            82001018 00000002\n\
            A200101C 00000003\n\
            22001020 00000042\n\
            D2000000 00000000";
        let cond_writes = ArdsCheatDecoder::decode_script(cond_script).unwrap();
        assert_eq!(
            cond_writes,
            vec![
                CheatKind::RamWrite {
                    region_id: 0,
                    addr: 0x0200_1000,
                    value: 9,
                    width: CheatWidth::U32,
                    compare: Some(5),
                },
                CheatKind::RamWrite {
                    region_id: 0,
                    addr: 0x0200_1004,
                    value: 0xFF,
                    width: CheatWidth::U16,
                    compare: Some(0x0A),
                },
                CheatKind::RamWrite {
                    region_id: 0,
                    addr: 0x0200_1020,
                    value: 0x42,
                    width: CheatWidth::U8,
                    compare: None,
                },
            ]
        );

        // 0xE patch block: 7 bytes -> 1x U32 + 1x U16 + 1x U8 with offset adjustment.
        let patch_script = "\
            D3000000 02000000\n\
            E0000200 00000007\n\
            44332211 00776655\n\
            D2000000 00000000";
        let patch_writes = ArdsCheatDecoder::decode_script(patch_script).unwrap();
        assert_eq!(
            patch_writes,
            vec![
                CheatKind::RamWrite {
                    region_id: 0,
                    addr: 0x0200_0200,
                    value: 0x4433_2211,
                    width: CheatWidth::U32,
                    compare: None,
                },
                CheatKind::RamWrite {
                    region_id: 0,
                    addr: 0x0200_0204,
                    value: 0x6655,
                    width: CheatWidth::U16,
                    compare: None,
                },
                CheatKind::RamWrite {
                    region_id: 0,
                    addr: 0x0200_0206,
                    value: 0x77,
                    width: CheatWidth::U8,
                    compare: None,
                },
            ]
        );

        // CheatEngine::parse_and_add integrates multi-entry ARDS scripts for SystemId::Nds.
        let mut engine = CheatEngine::new();
        let first_id = engine
            .parse_and_add(SystemId::Nds, "NDS Patch", patch_script)
            .unwrap();
        assert_eq!(first_id, 1);
        assert_eq!(engine.table().entries().len(), 3);
    }

    #[test]
    fn ards_rejects_invalid_codes() {
        assert_eq!(
            ArdsCheatDecoder::decode_script("   ; \n  "),
            Err(CheatDecodeError::EmptyCode)
        );
        // Odd number of words.
        assert!(matches!(
            ArdsCheatDecoder::decode_script("020A1234"),
            Err(CheatDecodeError::InvalidLength { .. })
        ));
        // Word not 8 hex digits.
        assert!(matches!(
            ArdsCheatDecoder::decode_script("020A123 00000001"),
            Err(CheatDecodeError::InvalidLength { .. })
        ));
        // Non-hex character.
        assert_eq!(
            ArdsCheatDecoder::decode_script("020A123G 00000001"),
            Err(CheatDecodeError::InvalidCharacter('G'))
        );
        // Unsupported opcodes (0xB, 0xC, 0xF, bad 0xD subtype, malformed D2).
        assert!(matches!(
            ArdsCheatDecoder::decode_script("F2000000 00000000"),
            Err(CheatDecodeError::UnsupportedFormat(_))
        ));
        assert!(matches!(
            ArdsCheatDecoder::decode_script("B2000000 00000000"),
            Err(CheatDecodeError::UnsupportedFormat(_))
        ));
        assert!(matches!(
            ArdsCheatDecoder::decode_script("D2000001 00000000"),
            Err(CheatDecodeError::UnsupportedFormat(_))
        ));
        // Truncated 0xE patch block and overflow-guarded huge length.
        assert!(matches!(
            ArdsCheatDecoder::decode_script("E2000100 00000010\n11223344 55667788"),
            Err(CheatDecodeError::InvalidSyntax(_))
        ));
        assert!(matches!(
            ArdsCheatDecoder::decode_script("E2000100 FFFFFFFF"),
            Err(CheatDecodeError::InvalidSyntax(_))
        ));
        // Single-entry decode rejects empty-effect control-only scripts and multi-write scripts.
        assert!(matches!(
            ArdsCheatDecoder.decode("D2000000 00000000"),
            Err(CheatDecodeError::InvalidSyntax(_))
        ));
        assert!(matches!(
            ArdsCheatDecoder.decode("02000000 00000001\n02000004 00000002"),
            Err(CheatDecodeError::InvalidSyntax(_))
        ));
    }
}
