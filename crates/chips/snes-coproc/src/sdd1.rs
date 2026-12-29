// SPDX-License-Identifier: MIT
//! Clean-room SNES S-DD1 decompression ASIC and 4-bank MMC mapper (`$4800..=$4807`).
//!
//! 100% algorithmic Golomb-Rice run-length coder, context-adaptive MPS/LPS probability
//! estimator, and SNES bitplane interleaver supporting all 4 modes:
//! - Mode 0: 4bpp SNES planar tiles (32 B/tile)
//! - Mode 1: 8bpp SNES planar tiles (64 B/tile)
//! - Mode 2: 2bpp SNES planar tiles (16 B/tile)
//! - Mode 3: Raw non-interleaved linear byte stream
//!
//! Contains ZERO proprietary lookup dumps or extracted tables.

use crate::serde_arrays;
use alloc::vec;
use alloc::vec::Vec;
use serde::{Deserialize, Serialize};
use wasmulator_core_api::RegisterEntry;

/// Number of adaptive probability contexts in the S-DD1 estimator.
const NUM_CONTEXTS: usize = 33;
/// Number of probability evolution states (`0..=32`).
const MAX_PROB_STATE: u8 = 32;

/// S-DD1 bitplane interleaving mode encoded in bits 5..4 of the stream header byte.
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum Sdd1BitplaneMode {
    /// Mode 0: 4bpp SNES tiles (2 plane pairs × 8 rows = 32 bytes/tile).
    #[default]
    Bpp4 = 0,
    /// Mode 1: 8bpp SNES tiles (4 plane pairs × 8 rows = 64 bytes/tile).
    Bpp8 = 1,
    /// Mode 2: 2bpp SNES tiles (1 plane pair × 8 rows = 16 bytes/tile).
    Bpp2 = 2,
    /// Mode 3: Raw non-interleaved byte stream.
    Raw = 3,
}

impl Sdd1BitplaneMode {
    #[inline]
    pub const fn from_bits(bits: u8) -> Self {
        match bits & 0x03 {
            0 => Self::Bpp4,
            1 => Self::Bpp8,
            2 => Self::Bpp2,
            _ => Self::Raw,
        }
    }

    /// Number of bitplanes decoded in parallel for this mode.
    #[inline]
    pub const fn planes(self) -> usize {
        match self {
            Self::Bpp4 => 4,
            Self::Bpp8 => 8,
            Self::Bpp2 => 2,
            Self::Raw => 1,
        }
    }
}

/// Algorithmic Golomb-Rice parameter `k in 0..=7` derived from evolution state `s in 0..=32`
/// and header `code_len_mode` (`0..=3`). Zero proprietary lookup tables.
#[inline]
const fn golomb_k(state: u8, code_len_mode: u8) -> u8 {
    let base = match state {
        0..=2 => 0,
        3..=5 => 1,
        6..=9 => 2,
        10..=14 => 3,
        15..=20 => 4,
        21..=26 => 5,
        27..=30 => 6,
        _ => 7,
    };
    let shift = code_len_mode & 0x03;
    // Mode 0 = full range (0..7), modes 1..3 cap/bias toward shorter runs.
    let adjusted = if shift == 0 {
        base
    } else if base > shift {
        base - (shift >> 1)
    } else {
        base
    };
    if adjusted > 7 {
        7
    } else {
        adjusted
    }
}

/// Algorithmic next state after observing an MPS (Most Probable Symbol).
#[inline]
const fn next_state_mps(state: u8) -> u8 {
    if state < MAX_PROB_STATE {
        state + 1
    } else {
        MAX_PROB_STATE
    }
}

/// Algorithmic next state after observing an LPS (Least Probable Symbol).
#[inline]
const fn next_state_lps(state: u8) -> u8 {
    if state == 0 {
        0
    } else if state < 6 {
        state - 1
    } else if state < 16 {
        state - 2
    } else {
        state - 3
    }
}

/// Algorithmic bitplane context index (`0..33`) from plane index and recent decoded bits.
#[inline]
const fn context_index(mode: Sdd1BitplaneMode, plane: usize, prev_bits: &[u16; 8]) -> usize {
    match mode {
        Sdd1BitplaneMode::Raw => (prev_bits[0] & 0x1F) as usize,
        _ => {
            let group = plane & 0x03;
            let local = (prev_bits[plane] & 0x07) as usize;
            (group << 3) | local
        }
    }
}

/// Per-context adaptive MPS/LPS probability state.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
struct ContextState {
    state: u8,
    mps: bool,
}

impl ContextState {
    #[inline]
    fn update(&mut self, is_lps: bool) {
        if is_lps {
            if self.state == 0 {
                self.mps = !self.mps;
            } else {
                self.state = next_state_lps(self.state);
            }
        } else {
            self.state = next_state_mps(self.state);
        }
    }
}

/// Streaming Golomb-Rice + MPS/LPS + SNES bitplane decoder state (fully serializable).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
struct StreamDecoder {
    active: bool,
    start_snes_addr: u32,
    rom_cursor: usize,
    bit_buf: u8,
    bits_left: u8,
    code_len_mode: u8,
    mode: Sdd1BitplaneMode,
    /// Pending MPS run counters per Golomb channel `k = 0..8`.
    mps_count: [u8; 8],
    /// Pending terminating LPS flag per Golomb channel `k = 0..8`.
    lps_pending: [bool; 8],
    /// 33 context probability estimators.
    #[serde(with = "serde_arrays")]
    contexts: [ContextState; NUM_CONTEXTS],
    /// Previous decoded bit history per bitplane (up to 8 planes).
    prev_bits: [u16; 8],
    /// Output byte queue for the current SNES tile/byte group (max 64 bytes for 8bpp tile).
    #[serde(with = "serde_arrays")]
    out_tile: [u8; 64],
    out_len: u8,
    out_pos: u8,
}

impl Default for StreamDecoder {
    fn default() -> Self {
        Self {
            active: false,
            start_snes_addr: 0xFFFF_FFFF,
            rom_cursor: 0,
            bit_buf: 0,
            bits_left: 0,
            code_len_mode: 0,
            mode: Sdd1BitplaneMode::Bpp4,
            mps_count: [0; 8],
            lps_pending: [false; 8],
            contexts: [ContextState::default(); NUM_CONTEXTS],
            prev_bits: [0; 8],
            out_tile: [0; 64],
            out_len: 0,
            out_pos: 0,
        }
    }
}

impl StreamDecoder {
    fn init(&mut self, snes_addr: u32, flat_offset: usize, rom: &[u8]) {
        *self = Self::default();
        self.active = true;
        self.start_snes_addr = snes_addr;
        self.rom_cursor = flat_offset;

        let header = if rom.is_empty() {
            0
        } else {
            let b = rom[self.rom_cursor % rom.len()];
            self.rom_cursor = self.rom_cursor.wrapping_add(1);
            b
        };

        self.code_len_mode = (header >> 6) & 0x03;
        self.mode = Sdd1BitplaneMode::from_bits((header >> 4) & 0x03);
        // Low 4 bits of header byte are the first 4 bits of the Golomb bitstream (MSB-first).
        self.bit_buf = header << 4;
        self.bits_left = 4;
    }

    #[inline]
    fn read_bit(&mut self, rom: &[u8]) -> u8 {
        if self.bits_left == 0 {
            self.bit_buf = if rom.is_empty() {
                0
            } else {
                let b = rom[self.rom_cursor % rom.len()];
                self.rom_cursor = self.rom_cursor.wrapping_add(1);
                b
            };
            self.bits_left = 8;
        }
        let bit = (self.bit_buf >> 7) & 1;
        self.bit_buf <<= 1;
        self.bits_left -= 1;
        bit
    }

    fn read_golomb_is_lps(&mut self, k: u8, rom: &[u8]) -> bool {
        let ch = (k & 7) as usize;
        if self.mps_count[ch] > 0 {
            self.mps_count[ch] -= 1;
            return false;
        }
        if self.lps_pending[ch] {
            self.lps_pending[ch] = false;
            return true;
        }

        // Pull next Golomb-Rice codeword for channel `k`.
        let flag = self.read_bit(rom);
        if flag == 0 {
            // Full run of (1 << k) MPS symbols; consume 1 now, keep (1 << k) - 1 pending.
            self.mps_count[ch] = (1u8 << k) - 1;
            self.lps_pending[ch] = false;
            false
        } else {
            let mut rem = 0u8;
            for _ in 0..k {
                rem = (rem << 1) | self.read_bit(rom);
            }
            if rem == 0 {
                true
            } else {
                self.mps_count[ch] = rem - 1;
                self.lps_pending[ch] = true;
                false
            }
        }
    }

    fn decode_bit(&mut self, plane: usize, rom: &[u8]) -> u8 {
        let ctx_idx = context_index(self.mode, plane, &self.prev_bits);
        let ctx = self.contexts[ctx_idx];
        let k = golomb_k(ctx.state, self.code_len_mode);
        let is_lps = self.read_golomb_is_lps(k, rom);
        let bit = u8::from(ctx.mps ^ is_lps);
        self.contexts[ctx_idx].update(is_lps);
        self.prev_bits[plane] = (self.prev_bits[plane] << 1) | (bit as u16);
        bit
    }

    fn refill_output(&mut self, rom: &[u8]) {
        self.out_pos = 0;
        match self.mode {
            Sdd1BitplaneMode::Raw => {
                let mut byte = 0u8;
                for _ in 0..8 {
                    let bit = self.decode_bit(0, rom);
                    byte = (byte << 1) | bit;
                }
                self.out_tile[0] = byte;
                self.out_len = 1;
            }
            Sdd1BitplaneMode::Bpp2 | Sdd1BitplaneMode::Bpp4 | Sdd1BitplaneMode::Bpp8 => {
                let planes = self.mode.planes();
                let plane_pairs = planes / 2;
                self.out_len = (planes * 8) as u8;
                // Decode 8 rows × 8 pixels across all bitplanes, interleaving into SNES planar tile layout.
                for row in 0..8usize {
                    let mut row_planes = [0u8; 8];
                    for _px in 0..8usize {
                        for (p, rp) in row_planes.iter_mut().enumerate().take(planes) {
                            let bit = self.decode_bit(p, rom);
                            *rp = (*rp << 1) | bit;
                        }
                    }
                    for pair in 0..plane_pairs {
                        let base = pair * 16 + row * 2;
                        self.out_tile[base] = row_planes[pair * 2];
                        self.out_tile[base + 1] = row_planes[pair * 2 + 1];
                    }
                }
            }
        }
    }

    fn next_byte(&mut self, rom: &[u8]) -> u8 {
        if self.out_pos >= self.out_len {
            self.refill_output(rom);
        }
        let b = self.out_tile[self.out_pos as usize];
        self.out_pos += 1;
        b
    }
}

/// Clean-room S-DD1 decompression ASIC + 4-bank MMC mapper (`$4800..=$4807`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Sdd1 {
    /// `$4800`: DMA channel decompression enable mask (bits 0..7).
    dma_enable: u8,
    /// `$4801`: DMA channel active/run mask (bits 0..7).
    dma_run: u8,
    /// `$4804..=$4807`: 4 × 1 MiB ROM bank registers mapping `$C0..$FF`.
    mmc: [u8; 4],
    /// Streaming decompressor state.
    decoder: StreamDecoder,
}

impl Default for Sdd1 {
    fn default() -> Self {
        Self::new()
    }
}

impl Sdd1 {
    /// Creates a new S-DD1 chip with power-on default MMC banks `[0, 1, 2, 3]`.
    pub fn new() -> Self {
        Self {
            dma_enable: 0,
            dma_run: 0,
            mmc: [0, 1, 2, 3],
            decoder: StreamDecoder::default(),
        }
    }

    /// Resets S-DD1 registers and stream decoder to power-on state.
    pub fn reset(&mut self) {
        self.dma_enable = 0;
        self.dma_run = 0;
        self.mmc = [0, 1, 2, 3];
        self.decoder = StreamDecoder::default();
    }

    /// Reads an S-DD1 MMIO register (`$4800..=$4807`).
    #[inline]
    pub fn read_mmio(&self, addr: u16) -> u8 {
        match addr {
            0x4800 => self.dma_enable,
            0x4801 => self.dma_run,
            0x4804 => self.mmc[0],
            0x4805 => self.mmc[1],
            0x4806 => self.mmc[2],
            0x4807 => self.mmc[3],
            _ => 0x00,
        }
    }

    /// Writes an S-DD1 MMIO register (`$4800..=$4807`).
    #[inline]
    pub fn write_mmio(&mut self, addr: u16, value: u8) {
        match addr {
            0x4800 => {
                self.dma_enable = value;
                if (self.dma_enable & self.dma_run) == 0 {
                    self.decoder.active = false;
                }
            }
            0x4801 => {
                self.dma_run = value;
                if (self.dma_enable & self.dma_run) == 0 {
                    self.decoder.active = false;
                }
            }
            0x4804 => self.mmc[0] = value & 0x07,
            0x4805 => self.mmc[1] = value & 0x07,
            0x4806 => self.mmc[2] = value & 0x07,
            0x4807 => self.mmc[3] = value & 0x07,
            _ => {}
        }
    }

    /// Returns `true` when DMA channel `ch` (`0..=7`) is armed for S-DD1 decompression.
    #[inline]
    pub const fn is_dma_channel_active(&self, ch: u8) -> bool {
        let bit = 1u8 << (ch & 7);
        (self.dma_enable & self.dma_run & bit) != 0
    }

    /// Returns `true` if any DMA channel is currently armed for S-DD1 decompression.
    #[inline]
    pub const fn any_dma_active(&self) -> bool {
        (self.dma_enable & self.dma_run) != 0
    }

    /// Maps a 24-bit SNES address through the S-DD1 MMC banks into a flat ROM byte offset.
    pub fn map_rom_addr(&self, snes_addr: u32, rom_len: usize) -> usize {
        if rom_len == 0 {
            return 0;
        }
        let bank = ((snes_addr >> 16) & 0xFF) as usize;
        let offset = (snes_addr & 0xFFFF) as usize;
        let flat = if bank >= 0xC0 {
            let mmc_slot = (bank - 0xC0) >> 4;
            let mapped_mb = (self.mmc[mmc_slot] as usize) << 20;
            let within_mb = ((bank & 0x0F) << 16) | offset;
            mapped_mb | within_mb
        } else {
            // LoROM banks $00..$3F / $80..$BF map linearly to the lower 1 MiB.
            let lo_bank = bank & 0x3F;
            (lo_bank << 15) | (offset & 0x7FFF)
        };
        flat % rom_len
    }

    /// Reads an uncompressed byte from cartridge ROM through the S-DD1 MMC mapper.
    #[inline]
    pub fn read_rom(&self, rom: &[u8], snes_addr: u32) -> u8 {
        if rom.is_empty() {
            return 0x00;
        }
        let off = self.map_rom_addr(snes_addr, rom.len());
        rom[off]
    }

    /// Explicitly starts (or resets) a decompression DMA stream at `snes_addr`.
    pub fn start_stream(&mut self, rom: &[u8], snes_addr: u32) {
        let flat = self.map_rom_addr(snes_addr, rom.len());
        self.decoder.init(snes_addr, flat, rom);
    }

    /// DMA streaming hook: reads the next decompressed byte for a stream starting at `snes_addr`.
    ///
    /// Automatically initializes the stream when inactive or when `snes_addr` changes to a new
    /// transfer source (note: SNES S-DD1 DMAs use fixed-address or incrementing source; callers
    /// can either pass the stream's base `snes_addr` repeatedly or call [`Self::start_stream`]
    /// at DMA start).
    pub fn read_decompressed_byte(&mut self, rom: &[u8], snes_addr: u32) -> u8 {
        if !self.decoder.active || self.decoder.start_snes_addr != snes_addr {
            self.start_stream(rom, snes_addr);
        }
        self.decoder.next_byte(rom)
    }

    /// Ends the current DMA decompression stream (e.g., when DMA finishes and clears `$4801`).
    pub fn finish_stream(&mut self) {
        self.decoder.active = false;
    }

    /// Clean-room algorithmic S-DD1 encoder producing a compressed stream decodable by [`Sdd1`].
    ///
    /// Supports all 4 modes (`Bpp4`, `Bpp8`, `Bpp2`, `Raw`) and code-length modes `0..=3`.
    pub fn compress(data: &[u8], mode: Sdd1BitplaneMode, code_len_mode: u8) -> Vec<u8> {
        #[derive(Copy, Clone)]
        struct Codeword {
            k: u8,
            run: u8,
            lps: bool,
        }

        let cl_mode = code_len_mode & 0x03;
        let mut contexts = [ContextState::default(); NUM_CONTEXTS];
        let mut prev_bits = [0u16; 8];
        let mut codewords: Vec<Codeword> = Vec::new();
        let mut pending_slot: [Option<usize>; 8] = [None; 8];

        let mut encode_bit = |plane: usize, bit: u8| {
            let ctx_idx = context_index(mode, plane, &prev_bits);
            let ctx = contexts[ctx_idx];
            let k = golomb_k(ctx.state, cl_mode);
            let is_lps = (bit != 0) ^ ctx.mps;
            contexts[ctx_idx].update(is_lps);
            prev_bits[plane] = (prev_bits[plane] << 1) | (bit as u16);

            let ch = (k & 7) as usize;
            let slot = match pending_slot[ch] {
                Some(idx) => idx,
                None => {
                    let idx = codewords.len();
                    codewords.push(Codeword {
                        k,
                        run: 0,
                        lps: false,
                    });
                    pending_slot[ch] = Some(idx);
                    idx
                }
            };

            if is_lps {
                codewords[slot].lps = true;
                pending_slot[ch] = None;
            } else {
                codewords[slot].run += 1;
                if codewords[slot].run == (1u8 << k) {
                    pending_slot[ch] = None;
                }
            }
        };

        match mode {
            Sdd1BitplaneMode::Raw => {
                for &byte in data {
                    for b in (0..8).rev() {
                        encode_bit(0, (byte >> b) & 1);
                    }
                }
            }
            Sdd1BitplaneMode::Bpp2 | Sdd1BitplaneMode::Bpp4 | Sdd1BitplaneMode::Bpp8 => {
                let planes = mode.planes();
                let tile_bytes = planes * 8;
                let plane_pairs = planes / 2;
                let mut offset = 0;
                while offset < data.len() {
                    let mut tile = [0u8; 64];
                    let take = (data.len() - offset).min(tile_bytes);
                    tile[..take].copy_from_slice(&data[offset..offset + take]);
                    offset += take;

                    for row in 0..8usize {
                        let mut row_planes = [0u8; 8];
                        for pair in 0..plane_pairs {
                            let base = pair * 16 + row * 2;
                            row_planes[pair * 2] = tile[base];
                            row_planes[pair * 2 + 1] = tile[base + 1];
                        }
                        for bit_pos in (0..8).rev() {
                            for (p, &rp) in row_planes.iter().enumerate().take(planes) {
                                encode_bit(p, (rp >> bit_pos) & 1);
                            }
                        }
                    }
                }
            }
        }

        // Pack header byte (cl_mode << 6 | mode << 4 | first 4 bitstream bits) and remaining bits.
        let mut out = Vec::new();
        let mut cur_byte = (cl_mode << 6) | ((mode as u8) << 4);
        let mut bits_in_byte = 4u8;

        let mut push_bit = |bit: u8| {
            cur_byte |= (bit & 1) << (7 - bits_in_byte);
            bits_in_byte += 1;
            if bits_in_byte == 8 {
                out.push(cur_byte);
                cur_byte = 0;
                bits_in_byte = 0;
            }
        };

        for cw in codewords {
            if !cw.lps {
                push_bit(0);
            } else {
                push_bit(1);
                for b in (0..cw.k).rev() {
                    push_bit((cw.run >> b) & 1);
                }
            }
        }
        if bits_in_byte > 0 || out.is_empty() {
            out.push(cur_byte);
        }
        out
    }

    /// Produces a structured register snapshot for debug inspection.
    pub fn debug_registers(&self) -> Vec<RegisterEntry> {
        vec![
            RegisterEntry::new("DMAEN", self.dma_enable as u32, 8),
            RegisterEntry::new("DMARUN", self.dma_run as u32, 8),
            RegisterEntry::new("MMC0", self.mmc[0] as u32, 8),
            RegisterEntry::new("MMC1", self.mmc[1] as u32, 8),
            RegisterEntry::new("MMC2", self.mmc[2] as u32, 8),
            RegisterEntry::new("MMC3", self.mmc[3] as u32, 8),
            RegisterEntry::new("ACTIVE", self.decoder.active as u32, 1),
            RegisterEntry::new("MODE", self.decoder.mode as u32, 2),
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_sdd1_roundtrip_all_modes() {
        // Test tile-aligned payloads across 2bpp (16B), 4bpp (32B), 8bpp (64B), and raw mode 3.
        let mut pattern = Vec::with_capacity(256);
        for i in 0..256usize {
            // Mix structured runs (typical tile graphics) and high-entropy bytes.
            let b = if i < 64 {
                0x00
            } else if i < 128 {
                if (i & 3) == 0 {
                    0xFF
                } else {
                    0xAA
                }
            } else {
                ((i * 73 + 19) ^ (i >> 2)) as u8
            };
            pattern.push(b);
        }

        let modes = [
            (Sdd1BitplaneMode::Bpp4, 256),
            (Sdd1BitplaneMode::Bpp8, 256),
            (Sdd1BitplaneMode::Bpp2, 256),
            (Sdd1BitplaneMode::Raw, 256),
        ];

        for &(mode, len) in &modes {
            for cl_mode in 0u8..4 {
                let compressed = Sdd1::compress(&pattern[..len], mode, cl_mode);
                let mut rom = vec![0u8; 4096];
                rom[0x100..0x100 + compressed.len()].copy_from_slice(&compressed);

                let mut sdd1 = Sdd1::new();
                sdd1.write_mmio(0x4804, 0); // bank $C0 -> MB 0
                sdd1.write_mmio(0x4800, 0x01); // enable ch 0
                sdd1.write_mmio(0x4801, 0x01); // run ch 0
                assert!(sdd1.is_dma_channel_active(0));

                let mut out = Vec::with_capacity(len);
                // Split mid-stream with SaveState round-trip to verify streaming determinism!
                for _ in 0..(len / 2) {
                    out.push(sdd1.read_decompressed_byte(&rom, 0xC0_0100));
                }
                let snap = postcard::to_allocvec(&sdd1).unwrap();
                let mut resumed: Sdd1 = postcard::from_bytes(&snap).unwrap();
                for _ in (len / 2)..len {
                    out.push(resumed.read_decompressed_byte(&rom, 0xC0_0100));
                }
                assert_eq!(
                    out,
                    pattern[..len],
                    "mismatch in mode={mode:?} cl={cl_mode}"
                );
            }
        }

        // Verify genuine compression ratio on structured tile data.
        let zeros = [0u8; 256];
        let compressed_zeros = Sdd1::compress(&zeros, Sdd1BitplaneMode::Bpp4, 0);
        assert!(compressed_zeros.len() < 32);
    }

    #[test]
    fn test_sdd1_mmc_4bank_mapping_and_serde() {
        // 4 MiB synthetic ROM with distinct signatures at the start of each 1 MiB bank.
        let mut rom = vec![0u8; 4 * 1024 * 1024];
        rom[0x00_0000] = 0xA0;
        rom[0x10_0000] = 0xB1;
        rom[0x20_0000] = 0xC2;
        rom[0x30_0000] = 0xD3;

        let mut sdd1 = Sdd1::new();
        // Default mapping: $C0->0, $D0->1, $E0->2, $F0->3
        assert_eq!(sdd1.read_rom(&rom, 0xC0_0000), 0xA0);
        assert_eq!(sdd1.read_rom(&rom, 0xD0_0000), 0xB1);
        assert_eq!(sdd1.read_rom(&rom, 0xE0_0000), 0xC2);
        assert_eq!(sdd1.read_rom(&rom, 0xF0_0000), 0xD3);

        // Remap $C0 -> bank 3, $F0 -> bank 1
        sdd1.write_mmio(0x4804, 3);
        sdd1.write_mmio(0x4807, 1);
        assert_eq!(sdd1.read_rom(&rom, 0xC0_0000), 0xD3);
        assert_eq!(sdd1.read_rom(&rom, 0xF0_0000), 0xB1);

        // Serde round-trip
        let bytes = postcard::to_allocvec(&sdd1).unwrap();
        let restored: Sdd1 = postcard::from_bytes(&bytes).unwrap();
        assert_eq!(sdd1, restored);
    }
}
