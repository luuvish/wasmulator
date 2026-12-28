// SPDX-License-Identifier: MIT
//! Clean-room MSX `.cas` cassette tape image loader, block parser, BIOS fast-load interface, and
//! realtime FSK pulse streaming controlled by PPI motor relay.

use serde::{Deserialize, Serialize};
use wasmulator_core_api::CoreError;
use wasmulator_runtime_common::sha256;

use crate::profile::MSX_Z80_CLOCK_HZ;

/// Standard 8-byte MSX `.cas` block header signature (`1F A6 DE BA CC 13 7D 74`).
pub const CAS_HEADER: [u8; 8] = [0x1F, 0xA6, 0xDE, 0xBA, 0xCC, 0x13, 0x7D, 0x74];

/// Mechanical cassette motor relay spin-up duration in Z80 cycles (~2.8 ms at 3.58 MHz).
/// Prevents brief boot-time PPI `OUT ($AB), $82` motor-ON glitches (~60 µs) from advancing tape
/// position past Block 0's `CAS_HEADER`.
const CAS_MOTOR_SPINUP_CYCLES: u32 = 10_000;

/// Realistic 2400 Hz carrier pilot half-cycles for a long header (file header / Block 0).
/// Real MSX BIOS `TAPION` (`$1A63`: `LD HL, $0457`) requires 1,111 full cycles (2,222 half-cycles)
/// at 1200 baud, so 4,800 half-cycles (2,400 full cycles ≈ 1.0 s) locks reliably with margin.
const CAS_LONG_HEADER_HALF_CYCLES: u32 = 4_800;

/// Realistic 2400 Hz carrier pilot half-cycles for a short data-block header.
/// Exceeds `TAPION`'s 2,222 half-cycle lock threshold so multi-block realtime FSK loads succeed.
const CAS_SHORT_HEADER_HALF_CYCLES: u32 = 2_800;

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
    /// Motor relay spin-up delay before tape transport starts advancing.
    MotorSpinUp { remaining_cycles: u32 },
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
        if on && !self.motor_on {
            self.motor_on = true;
            self.cycle_accum = 0;
            if matches!(self.stage, StreamStage::Idle) {
                self.stage = StreamStage::MotorSpinUp {
                    remaining_cycles: CAS_MOTOR_SPINUP_CYCLES,
                };
            }
        } else if !on {
            self.motor_on = false;
            self.cycle_accum = 0;
            // Cancelling during spin-up or before carrier completes preserves CAS_HEADER position.
            if matches!(
                self.stage,
                StreamStage::MotorSpinUp { .. } | StreamStage::HeaderCarrier { .. }
            ) {
                self.stage = StreamStage::Idle;
                self.signal_level = false;
            }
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
                StreamStage::MotorSpinUp { remaining_cycles } => {
                    if self.cycle_accum < remaining_cycles {
                        self.stage = StreamStage::MotorSpinUp {
                            remaining_cycles: remaining_cycles - self.cycle_accum,
                        };
                        self.cycle_accum = 0;
                        return;
                    }
                    self.cycle_accum -= remaining_cycles;
                    self.stage = StreamStage::Idle;
                }
                StreamStage::Idle => {
                    if self.byte_pos >= self.raw.len() {
                        self.cycle_accum = 0;
                        self.signal_level = false;
                        return;
                    }
                    // Check whether we are positioned on a CAS_HEADER boundary.
                    if self.raw[self.byte_pos..].starts_with(&CAS_HEADER) {
                        // Update current_block index for accurate transport reporting, but defer
                        // consuming the 8-byte CAS_HEADER until the carrier pilot finishes so a
                        // brief motor pulse never skips Block 0!
                        let mut is_long_header = true;
                        if let Some((idx, block)) = self
                            .blocks
                            .iter()
                            .enumerate()
                            .find(|(_, b)| b.header_offset == self.byte_pos)
                        {
                            self.current_block = idx;
                            is_long_header = idx == 0 || block.kind != CasBlockKind::Data;
                        }
                        let base_half_cycles = if is_long_header {
                            CAS_LONG_HEADER_HALF_CYCLES
                        } else {
                            CAS_SHORT_HEADER_HALF_CYCLES
                        };
                        let half_cycles = match self.baud {
                            CassetteBaud::Baud1200 => base_half_cycles,
                            CassetteBaud::Baud2400 => base_half_cycles * 2,
                        };
                        self.stage = StreamStage::HeaderCarrier {
                            remaining_half_cycles: half_cycles,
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
                    // Drive current half-cycle level first (even -> high, odd -> low), so the
                    // final carrier half-cycle ends low right before ByteBits start-bit rising edge.
                    self.signal_level = (remaining_half_cycles & 1) == 0;
                    let step = self.baud.one_quarter_period_cycles();
                    if self.cycle_accum < step {
                        return;
                    }
                    self.cycle_accum -= step;
                    if remaining_half_cycles <= 1 {
                        if self.raw[self.byte_pos..].starts_with(&CAS_HEADER) {
                            self.byte_pos += CAS_HEADER.len();
                        }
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
                    // Assert square-wave level for this exact sub-phase before waiting `step` cycles.
                    self.signal_level = (sub_phase & 1) == 0;
                    if self.cycle_accum < step {
                        return;
                    }
                    self.cycle_accum -= step;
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

    // Scan byte-by-byte across the entire .cas buffer so both standard 8-byte aligned and
    // real-world unaligned multi-block .cas images (e.g., headers at offsets 0, 24, 39, 50)
    // are discovered cleanly without merging or dropping unaligned blocks.
    let mut header_offsets = Vec::new();
    let mut pos = 0usize;
    while pos + CAS_HEADER.len() <= data.len() {
        if data[pos..pos + CAS_HEADER.len()] == CAS_HEADER {
            header_offsets.push(pos);
            pos += CAS_HEADER.len();
        } else {
            pos += 1;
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

        // Brief motor-ON glitch (like MSX BIOS boot `OUT ($AB), $82` for ~228 cycles) must NOT
        // consume Block 0's CAS_HEADER.
        deck.set_motor(true);
        deck.tick(500);
        deck.set_motor(false);
        assert_eq!(
            deck.position_bytes(),
            0,
            "brief motor glitch must preserve Block 0 CAS_HEADER"
        );

        // Motor ON sustained: ticking emits full 2400 Hz carrier pilot (>= 2,400 half-cycles)
        // and then advances into framed byte FSK pulses.
        deck.set_motor(true);
        let mut transitions = 0u32;
        let mut prev = deck.signal_level();
        for _ in 0..8_000 {
            deck.tick(500);
            let cur = deck.signal_level();
            if cur != prev {
                transitions += 1;
                prev = cur;
            }
        }
        assert!(
            transitions >= 4_800,
            "expected >= 4,800 carrier+data FSK transitions, got {transitions}"
        );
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

    #[test]
    fn cas_unaligned_multiblock_scan_and_fsk_pulse_widths() {
        // CAS-3: Build a 4-block synthetic .cas with headers at unaligned offsets 0, 24, 39, 50.
        let mut unaligned = Vec::new();
        unaligned.extend_from_slice(&CAS_HEADER); // offset 0
        unaligned.extend_from_slice(&[0x23u8; 16]); // len 16 -> next at 24
        assert_eq!(unaligned.len(), 24);
        unaligned.extend_from_slice(&CAS_HEADER); // offset 24
        unaligned.extend_from_slice(b"SAMPLE!"); // len 7 -> next at 39 (unaligned!)
        assert_eq!(unaligned.len(), 39);
        unaligned.extend_from_slice(&CAS_HEADER); // offset 39
        unaligned.extend_from_slice(&[0x00, 0x40, 0x00]); // len 3 -> next at 50 (unaligned!)
        assert_eq!(unaligned.len(), 50);
        unaligned.extend_from_slice(&CAS_HEADER); // offset 50
        unaligned.extend_from_slice(&[0xBF, 0xB2, 0x98, 0x84]);

        let blocks = parse_cas_blocks(&unaligned).expect("parse unaligned multi-block .cas");
        assert_eq!(blocks.len(), 4);
        assert_eq!(
            blocks.iter().map(|b| b.header_offset).collect::<Vec<_>>(),
            vec![0, 24, 39, 50]
        );
        assert_eq!(
            blocks.iter().map(|b| b.payload_len).collect::<Vec<_>>(),
            vec![16, 7, 3, 4]
        );

        // Verify BIOS fast-load reads first byte of every unaligned block in sequence.
        let mut deck = CassetteDeck::new();
        deck.load_cas_bytes(unaligned).unwrap();
        let expected_first = [0x23u8, b'S', 0x00, 0xBF];
        for &exp in &expected_first {
            assert!(deck.bios_read_header());
            assert_eq!(deck.bios_read_byte(), Some(exp));
        }

        // CAS-2: Verify realtime FSK decodes exact byte 0xD0 after spin-up + >= 4800 pilot half-cycles.
        let mut single = Vec::new();
        single.extend_from_slice(&CAS_HEADER);
        single.push(0xD0);
        let mut fsk = CassetteDeck::new();
        fsk.load_cas_bytes(single).unwrap();
        fsk.set_motor(true);

        // Measure edge durations across spin-up + pilot + 1 framed byte (1 start + 8 data + 2 stop).
        let mut half_periods = Vec::new();
        let mut cur_len = 0u32;
        let mut prev = fsk.signal_level();
        let mut saw_first_edge = false;
        for _ in 0..450_000 {
            fsk.tick(10);
            cur_len += 10;
            let lvl = fsk.signal_level();
            if lvl != prev {
                if saw_first_edge {
                    half_periods.push(cur_len);
                }
                saw_first_edge = true;
                cur_len = 0;
                prev = lvl;
            }
        }
        // Pilot emits 4,800 half-cycles of ~746 cycles (2400 Hz), followed by start bit 0 (~1491 cycles).
        let short_pilot_count = half_periods.iter().take_while(|&&d| d < 1100).count();
        assert!(
            short_pilot_count >= 4_790,
            "long header carrier must exceed MSX BIOS TAPION threshold (2,222 half-cycles), got {short_pilot_count}"
        );
        let long_pulse_count = half_periods[short_pilot_count..]
            .iter()
            .filter(|&&d| (1200..=1800).contains(&d))
            .count();
        // 0xD0 = 0b1101_0000 -> 1 start bit ('0') + 5 zero data bits = 6 zero bits * 2 half-cycles = 12 long pulses!
        assert_eq!(
            long_pulse_count, 12,
            "0xD0 framed as 1 start + 8 data + 2 stop must emit 12 half-cycles of 1200 Hz"
        );
    }
}
