// SPDX-License-Identifier: MIT
//! Clean-room Universal Cheat Engine: NES/SNES Game Genie, Pro Action Replay, Raw memory cheats,
//! CoW Fastmem ROM patch coordinator, per-frame RAM applicator, and interactive RAM Searcher.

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

    /// Auto-detects format (`Raw`, `NES Game Genie`, `SNES Game Genie`, `Pro Action Replay`) for
    /// `system`, decodes `code`, and adds an enabled entry to the table.
    pub fn parse_and_add(
        &mut self,
        system: SystemId,
        name: impl Into<String>,
        code: &str,
    ) -> Result<u32, CheatDecodeError> {
        let kind = Self::decode_for_system(system, code)?;
        let id = self.table.add(CheatEntry {
            id: 0,
            name: name.into(),
            raw_code: code.trim().to_string(),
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
            SystemId::Msx | SystemId::Nds | SystemId::Psp => {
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
}
