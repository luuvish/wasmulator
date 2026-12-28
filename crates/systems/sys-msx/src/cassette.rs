// SPDX-License-Identifier: MIT
//! Clean-room MSX `.cas` cassette tape image loader, block parser, BIOS fast-load interface, and
//! realtime FSK pulse streaming controlled by PPI motor relay.

use serde::{Deserialize, Serialize};
use wasmulator_core_api::CoreError;
use wasmulator_runtime_common::sha256;

use crate::profile::MSX_Z80_CLOCK_HZ;

/// Standard 8-byte MSX `.cas` block header signature (`1F A6 DE BA CC 13 7D 74`).
pub const CAS_HEADER: [u8; 8] = [0x1F, 0xA6, 0xDE, 0xBA, 0xCC, 0x13, 0x7D, 0x74];

/// Supported MSX cassette FSK baud rates.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum CassetteBaud {
    /// Standard 1200 baud (1200 Hz = bit 0, 2400 Hz = bit 1).
    #[default]
    Baud1200,
    /// High-speed 2400 baud (2400 Hz = bit 0, 4800 Hz = bit 1).
    Baud2400,
}

impl CassetteBaud {
    /// Half-period of a `0` bit in Z80 cycles (`clock / (2 * baud)`).
    #[inline]
    pub const fn zero_half_period_cycles(self) -> u32 {
        match self {
            Self::Baud1200 => MSX_Z80_CLOCK_HZ / 2400,
            Self::Baud2400 => MSX_Z80_CLOCK_HZ / 4800,
        }
    }

    /// Quarter-period of a `1` bit in Z80 cycles (`clock / (4 * baud)`).
    #[inline]
    pub const fn one_quarter_period_cycles(self) -> u32 {
        match self {
            Self::Baud1200 => MSX_Z80_CLOCK_HZ / 4800,
            Self::Baud2400 => MSX_Z80_CLOCK_HZ / 9600,
        }
    }
}

/// Classification of a parsed `.cas` tape block based on standard MSX header markers.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum CasBlockKind {
    /// Tokenized MSX-BASIC header block (`10 × 0xD3` + 6-byte filename).
    Basic,
    /// ASCII program/text header block (`10 × 0xEA` + 6-byte filename).
    Ascii,
    /// Binary (`BLOAD`) header block (`10 × 0xD0` + 6-byte filename).
    Binary,
    /// Data payload or custom-loader block.
    Data,
}

/// Metadata for a single parsed `.cas` block.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CasBlock {
    pub index: usize,
    /// Byte offset of the 8-byte `CAS_HEADER` in the `.cas` file.
    pub header_offset: usize,
    /// Byte offset of the payload immediately following `CAS_HEADER`.
    pub payload_offset: usize,
    /// Payload length in bytes (excluding the 8-byte header).
    pub payload_len: usize,
    pub kind: CasBlockKind,
    /// 6-byte MSX tape filename decoded for `Basic`/`Ascii`/`Binary` header blocks.
    pub filename: Option<String>,
}

/// Internal realtime FSK carrier/byte streaming phase.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
enum StreamStage {
    #[default]
    Idle,
    /// Emitting header carrier pulses (`remaining_pulses` half-cycles of `1` tone).
    HeaderCarrier { remaining_half_cycles: u32 },
    /// Emitting 11-bit framed byte (`1 start (0) + 8 data LSB-first + 2 stop (1, 1)`).
    ByteBits {
        byte: u8,
        /// `0..11`: 0 = start bit, 1..=8 = data bits, 9..=10 = stop bits.
        bit_index: u8,
        /// Sub-phase within current bit (`0..2` for bit 0, `0..4` for bit 1).
        sub_phase: u8,
    },
}

/// Serializable guest SaveState snapshot for [`CassetteDeck`] (excludes static `.cas` image bytes).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct CassetteSaveState {
    pub byte_pos: usize,
    pub current_block: usize,
    pub motor_on: bool,
    pub baud: CassetteBaud,
    pub signal_level: bool,
    pub cas_out_level: bool,
    pub cycle_accum: u32,
    stage: StreamStage,
}

/// MSX Cassette Deck supporting `.cas` images, block indexing, BIOS fast-load, and realtime FSK.
#[derive(Clone, Debug, Default)]
pub struct CassetteDeck {
    raw: Vec<u8>,
    fingerprint: [u8; 32],
    blocks: Vec<CasBlock>,
    byte_pos: usize,
    current_block: usize,
    motor_on: bool,
    baud: CassetteBaud,
    signal_level: bool,
    cas_out_level: bool,
    cycle_accum: u32,
    stage: StreamStage,
}

impl CassetteDeck {
    /// Creates an empty cassette deck with no tape inserted.
    pub fn new() -> Self {
        Self::default()
    }

    /// Loads and parses a standard MSX `.cas` byte stream.
    pub fn load_cas_bytes(&mut self, data: Vec<u8>) -> Result<(), CoreError> {
        let blocks = parse_cas_blocks(&data)?;
        self.fingerprint = sha256(&data);
        self.raw = data;
        self.blocks = blocks;
        self.rewind();
        Ok(())
    }

    /// Ejects the currently mounted `.cas` image.
    pub fn eject(&mut self) {
        self.raw.clear();
        self.fingerprint = [0u8; 32];
        self.blocks.clear();
        self.byte_pos = 0;
        self.current_block = 0;
        self.motor_on = false;
        self.signal_level = false;
        self.cycle_accum = 0;
        self.stage = StreamStage::Idle;
    }

    #[inline]
    pub fn is_loaded(&self) -> bool {
        !self.raw.is_empty()
    }

    #[inline]
    pub fn fingerprint(&self) -> [u8; 32] {
        self.fingerprint
    }

    #[inline]
    pub fn blocks(&self) -> &[CasBlock] {
        &self.blocks
    }

    #[inline]
    pub fn block_count(&self) -> usize {
        self.blocks.len()
    }

    #[inline]
    pub fn current_block_index(&self) -> usize {
        self.current_block
    }

    #[inline]
    pub fn position_bytes(&self) -> usize {
        self.byte_pos
    }

    #[inline]
    pub fn total_bytes(&self) -> usize {
        self.raw.len()
    }

    #[inline]
    pub fn motor_on(&self) -> bool {
        self.motor_on
    }

    #[inline]
    pub fn set_motor(&mut self, on: bool) {
        self.motor_on = on;
        if !on {
            self.cycle_accum = 0;
        }
    }

    #[inline]
    pub fn baud(&self) -> CassetteBaud {
        self.baud
    }

    #[inline]
    pub fn set_baud(&mut self, baud: CassetteBaud) {
        self.baud = baud;
    }

    /// Current FSK tape input level (wired to PSG Port A bit 7 on MSX).
    #[inline]
    pub fn signal_level(&self) -> bool {
        self.signal_level
    }

    /// Records the PPI Port C bit 5 (`CASOUT`) write signal level.
    #[inline]
    pub fn set_cas_out(&mut self, level: bool) {
        self.cas_out_level = level;
    }

    #[inline]
    pub fn cas_out(&self) -> bool {
        self.cas_out_level
    }

    /// Rewinds the tape back to offset 0 / block 0.
    pub fn rewind(&mut self) {
        self.byte_pos = 0;
        self.current_block = 0;
        self.cycle_accum = 0;
        self.signal_level = false;
        self.stage = StreamStage::Idle;
    }

    /// Seeks directly to the start of block `index` (returns `false` if out of range).
    pub fn seek_block(&mut self, index: usize) -> bool {
        if let Some(block) = self.blocks.get(index) {
            self.byte_pos = block.header_offset;
            self.current_block = index;
            self.cycle_accum = 0;
            self.signal_level = false;
            self.stage = StreamStage::Idle;
            true
        } else {
            false
        }
    }

    /// Fast-forwards to the next tape block (clamps at last block).
    pub fn fast_forward_block(&mut self) -> bool {
        if self.blocks.is_empty() {
            return false;
        }
        let next = (self.current_block + 1).min(self.blocks.len() - 1);
        self.seek_block(next)
    }

    /// Rewinds to the previous tape block (or start of current block if mid-block).
    pub fn rewind_block(&mut self) -> bool {
        if self.blocks.is_empty() {
            return false;
        }
        if let Some(cur) = self.blocks.get(self.current_block) {
            if self.byte_pos > cur.header_offset {
                return self.seek_block(self.current_block);
            }
        }
        let prev = self.current_block.saturating_sub(1);
        self.seek_block(prev)
    }

    /// BIOS fast-load `TAPION`: locates and consumes the next 8-byte `CAS_HEADER`, positioning the
    /// cursor at the first payload byte. Returns `Ok(true)` if a header was found, `Ok(false)` at EOF.
    pub fn bios_read_header(&mut self) -> bool {
        if !self.is_loaded() {
            return false;
        }
        for (idx, block) in self.blocks.iter().enumerate() {
            if block.header_offset >= self.byte_pos {
                self.current_block = idx;
                self.byte_pos = block.payload_offset;
                self.stage = StreamStage::Idle;
                self.cycle_accum = 0;
                return true;
            }
        }
        self.byte_pos = self.raw.len();
        false
    }

    /// BIOS fast-load `TAPIN`: reads the next payload byte from the current block, returning `None`
    /// when the next `CAS_HEADER` or EOF is reached.
    pub fn bios_read_byte(&mut self) -> Option<u8> {
        if !self.is_loaded() || self.byte_pos >= self.raw.len() {
            return None;
        }
        let block = self.blocks.get(self.current_block)?;
        let block_end = block.payload_offset + block.payload_len;
        if self.byte_pos < block.payload_offset {
            // Skip header if positioned right at block header.
            if self.byte_pos == block.header_offset {
                self.byte_pos = block.payload_offset;
            } else {
                return None;
            }
        }
        if self.byte_pos >= block_end {
            return None;
        }
        let byte = self.raw[self.byte_pos];
        self.byte_pos += 1;
        Some(byte)
    }

    /// Convenience helper returning the entire payload slice of block `index`.
    pub fn block_payload(&self, index: usize) -> Option<&[u8]> {
        let block = self.blocks.get(index)?;
        self.raw
            .get(block.payload_offset..block.payload_offset + block.payload_len)
    }

    /// Advances realtime FSK tape playback by `z80_cycles` when motor is on and a tape is loaded.
    pub fn tick(&mut self, z80_cycles: u32) {
        if !self.motor_on || !self.is_loaded() || z80_cycles == 0 {
            return;
        }
        self.cycle_accum = self.cycle_accum.saturating_add(z80_cycles);

        loop {
            match self.stage {
                StreamStage::Idle => {
                    if self.byte_pos >= self.raw.len() {
                        self.cycle_accum = 0;
                        self.signal_level = false;
                        return;
                    }
                    // Check whether we are positioned on a CAS_HEADER boundary.
                    if self.raw[self.byte_pos..].starts_with(&CAS_HEADER) {
                        // Update current_block index for accurate transport reporting.
                        if let Some((idx, _)) = self
                            .blocks
                            .iter()
                            .enumerate()
                            .find(|(_, b)| b.header_offset == self.byte_pos)
                        {
                            self.current_block = idx;
                        }
                        self.byte_pos += CAS_HEADER.len();
                        // Short carrier burst (~160 half-cycles of 2400 Hz = ~33 ms) so realtime
                        // loops lock onto header pulses cleanly without excessive waiting.
                        self.stage = StreamStage::HeaderCarrier {
                            remaining_half_cycles: 160,
                        };
                    } else {
                        let byte = self.raw[self.byte_pos];
                        self.byte_pos += 1;
                        self.stage = StreamStage::ByteBits {
                            byte,
                            bit_index: 0,
                            sub_phase: 0,
                        };
                    }
                }
                StreamStage::HeaderCarrier {
                    remaining_half_cycles,
                } => {
                    let step = self.baud.one_quarter_period_cycles();
                    if self.cycle_accum < step {
                        return;
                    }
                    self.cycle_accum -= step;
                    self.signal_level = !self.signal_level;
                    if remaining_half_cycles <= 1 {
                        self.stage = StreamStage::Idle;
                    } else {
                        self.stage = StreamStage::HeaderCarrier {
                            remaining_half_cycles: remaining_half_cycles - 1,
                        };
                    }
                }
                StreamStage::ByteBits {
                    byte,
                    bit_index,
                    sub_phase,
                } => {
                    let bit_is_one = match bit_index {
                        0 => false,                                    // start bit (0)
                        1..=8 => ((byte >> (bit_index - 1)) & 1) != 0, // 8 data bits LSB-first
                        _ => true,                                     // 2 stop bits (1, 1)
                    };
                    let (step, total_sub) = if bit_is_one {
                        (self.baud.one_quarter_period_cycles(), 4u8)
                    } else {
                        (self.baud.zero_half_period_cycles(), 2u8)
                    };
                    if self.cycle_accum < step {
                        return;
                    }
                    self.cycle_accum -= step;
                    // Alternating square wave: sub_phase 0 -> high, 1 -> low, 2 -> high, 3 -> low.
                    self.signal_level = (sub_phase & 1) == 0;
                    let next_sub = sub_phase + 1;
                    if next_sub < total_sub {
                        self.stage = StreamStage::ByteBits {
                            byte,
                            bit_index,
                            sub_phase: next_sub,
                        };
                    } else if bit_index + 1 < 11 {
                        self.stage = StreamStage::ByteBits {
                            byte,
                            bit_index: bit_index + 1,
                            sub_phase: 0,
                        };
                    } else {
                        self.stage = StreamStage::Idle;
                    }
                }
            }
        }
    }

    /// Captures deterministic SaveState (guest transport/FSK state without duplicating `.cas` ROM).
    pub fn save_state(&self) -> CassetteSaveState {
        CassetteSaveState {
            byte_pos: self.byte_pos,
            current_block: self.current_block,
            motor_on: self.motor_on,
            baud: self.baud,
            signal_level: self.signal_level,
            cas_out_level: self.cas_out_level,
            cycle_accum: self.cycle_accum,
            stage: self.stage,
        }
    }

    /// Restores deterministic SaveState against the currently mounted `.cas` image.
    pub fn load_state(&mut self, state: CassetteSaveState) {
        self.byte_pos = state.byte_pos.min(self.raw.len());
        self.current_block = if self.blocks.is_empty() {
            0
        } else {
            state.current_block.min(self.blocks.len() - 1)
        };
        self.motor_on = state.motor_on;
        self.baud = state.baud;
        self.signal_level = state.signal_level;
        self.cas_out_level = state.cas_out_level;
        self.cycle_accum = state.cycle_accum;
        self.stage = state.stage;
    }
}

/// Parses a standard MSX `.cas` buffer into indexed blocks.
pub fn parse_cas_blocks(data: &[u8]) -> Result<Vec<CasBlock>, CoreError> {
    if data.len() < CAS_HEADER.len() {
        return Err(CoreError::InvalidMedia(String::from(
            ".cas image is shorter than the 8-byte MSX cassette header",
        )));
    }

    // Standard MSX .cas headers sit on 8-byte boundaries; scan 8-byte aligned first.
    let mut header_offsets = Vec::new();
    let mut pos = 0usize;
    while pos + CAS_HEADER.len() <= data.len() {
        if data[pos..pos + CAS_HEADER.len()] == CAS_HEADER {
            header_offsets.push(pos);
            pos += CAS_HEADER.len();
        } else {
            pos += 8;
        }
    }

    // Fallback unaligned scan if no aligned header was found.
    if header_offsets.is_empty() {
        let mut p = 0usize;
        while p + CAS_HEADER.len() <= data.len() {
            if data[p..p + CAS_HEADER.len()] == CAS_HEADER {
                header_offsets.push(p);
                p += CAS_HEADER.len();
            } else {
                p += 1;
            }
        }
    }

    if header_offsets.is_empty() {
        return Err(CoreError::InvalidMedia(String::from(
            "missing standard MSX .cas header signature (1F A6 DE BA CC 13 7D 74)",
        )));
    }

    let mut blocks = Vec::with_capacity(header_offsets.len());
    for (idx, &hdr_off) in header_offsets.iter().enumerate() {
        let payload_offset = hdr_off + CAS_HEADER.len();
        let next_off = header_offsets.get(idx + 1).copied().unwrap_or(data.len());
        let payload_len = next_off.saturating_sub(payload_offset);
        let payload = &data[payload_offset..payload_offset + payload_len];
        let (kind, filename) = classify_block(payload);
        blocks.push(CasBlock {
            index: idx,
            header_offset: hdr_off,
            payload_offset,
            payload_len,
            kind,
            filename,
        });
    }

    Ok(blocks)
}

fn classify_block(payload: &[u8]) -> (CasBlockKind, Option<String>) {
    if payload.len() >= 16 {
        let marker = payload[0];
        if payload[..10].iter().all(|&b| b == marker) {
            let kind = match marker {
                0xD3 => Some(CasBlockKind::Basic),
                0xEA => Some(CasBlockKind::Ascii),
                0xD0 => Some(CasBlockKind::Binary),
                _ => None,
            };
            if let Some(k) = kind {
                let name: String = payload[10..16]
                    .iter()
                    .map(|&b| {
                        if (0x20..=0x7E).contains(&b) {
                            b as char
                        } else {
                            ' '
                        }
                    })
                    .collect::<String>()
                    .trim_end()
                    .to_string();
                return (k, Some(name));
            }
        }
    }
    (CasBlockKind::Data, None)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn build_synthetic_cas() -> Vec<u8> {
        let mut out = Vec::new();
        // Block 0: Binary file header ("HELLO ")
        out.extend_from_slice(&CAS_HEADER);
        out.extend_from_slice(&[0xD0; 10]);
        out.extend_from_slice(b"HELLO ");
        // Pad to 8-byte boundary (8 + 16 = 24, already 8-byte aligned)
        assert_eq!(out.len() % 8, 0);

        // Block 1: Binary payload (start/end/exec + 4 data bytes)
        out.extend_from_slice(&CAS_HEADER);
        out.extend_from_slice(&[0x00, 0xC0, 0x03, 0xC0, 0x00, 0xC0, 0x11, 0x22, 0x33, 0x44]);
        // Pad to 8-byte boundary
        while out.len() % 8 != 0 {
            out.push(0x00);
        }

        // Block 2: BASIC header ("PROG1 ")
        out.extend_from_slice(&CAS_HEADER);
        out.extend_from_slice(&[0xD3; 10]);
        out.extend_from_slice(b"PROG1 ");
        out
    }

    #[test]
    fn cas_header_parsing_bios_load_and_rewind() {
        let cas = build_synthetic_cas();
        let mut deck = CassetteDeck::new();
        deck.load_cas_bytes(cas).expect("valid .cas");

        assert!(deck.is_loaded());
        assert_eq!(deck.block_count(), 3);
        assert_eq!(deck.blocks()[0].kind, CasBlockKind::Binary);
        assert_eq!(deck.blocks()[0].filename.as_deref(), Some("HELLO"));
        assert_eq!(deck.blocks()[1].kind, CasBlockKind::Data);
        assert_eq!(deck.blocks()[2].kind, CasBlockKind::Basic);
        assert_eq!(deck.blocks()[2].filename.as_deref(), Some("PROG1"));

        // BIOS fast-load block 0
        assert!(deck.bios_read_header());
        let mut b0 = Vec::new();
        while let Some(byte) = deck.bios_read_byte() {
            b0.push(byte);
        }
        assert_eq!(b0.len(), 16);
        assert_eq!(&b0[10..16], b"HELLO ");

        // BIOS fast-load block 1
        assert!(deck.bios_read_header());
        assert_eq!(deck.current_block_index(), 1);
        assert_eq!(deck.bios_read_byte(), Some(0x00));
        assert_eq!(deck.bios_read_byte(), Some(0xC0));

        // Rewind & fast-forward block controls
        assert!(deck.fast_forward_block());
        assert_eq!(deck.current_block_index(), 2);
        assert!(deck.rewind_block());
        assert_eq!(deck.current_block_index(), 1);
        deck.rewind();
        assert_eq!(deck.position_bytes(), 0);
        assert_eq!(deck.current_block_index(), 0);
    }

    #[test]
    fn cas_realtime_motor_fsk_and_savestate() {
        let cas = build_synthetic_cas();
        let mut deck = CassetteDeck::new();
        deck.load_cas_bytes(cas).expect("load .cas");

        // Motor OFF: ticking must not advance position or toggle signal
        deck.tick(100_000);
        assert_eq!(deck.position_bytes(), 0);

        // Motor ON: ticking produces alternating FSK carrier and byte pulses
        deck.set_motor(true);
        let mut transitions = 0u32;
        let mut prev = deck.signal_level();
        for _ in 0..400 {
            deck.tick(500);
            let cur = deck.signal_level();
            if cur != prev {
                transitions += 1;
                prev = cur;
            }
        }
        assert!(transitions > 50, "expected FSK pulse transitions");
        assert!(deck.position_bytes() > 8);

        // SaveState round-trip preserves exact streaming position and phase
        let snap = deck.save_state();
        let bytes = postcard::to_allocvec(&snap).expect("serialize CassetteSaveState");
        let decoded: CassetteSaveState =
            postcard::from_bytes(&bytes).expect("deserialize CassetteSaveState");

        let mut clone_deck = deck.clone();
        clone_deck.rewind();
        clone_deck.load_state(decoded);
        assert_eq!(clone_deck.save_state(), deck.save_state());

        // Reject invalid .cas without header
        let mut bad = CassetteDeck::new();
        assert!(bad.load_cas_bytes(vec![0u8; 32]).is_err());
    }
}
