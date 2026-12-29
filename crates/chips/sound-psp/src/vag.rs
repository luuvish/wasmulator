// SPDX-License-Identifier: MIT
//! Clean-room Sony VAG / SPU 4-bit ADPCM block decoder and `.vag` container header parser.
//!
//! Each 16-byte VAG block encodes 28 signed 16-bit PCM samples using a 2-tap fixed-point
//! linear prediction filter (filters `0..=4`, `1/64` scaling) and a shift factor (`0..=12`).
//! Zero heap allocations occur in [`VagDecoder::decode_block`].

use alloc::vec::Vec;

/// Byte length of one encoded VAG ADPCM block.
pub const VAG_BLOCK_BYTES: usize = 16;

/// Number of signed 16-bit PCM samples decoded from one VAG block.
pub const VAG_BLOCK_SAMPLES: usize = 28;

/// Byte length of a standard big-endian `VAGp` file header.
pub const VAG_FILE_HEADER_BYTES: usize = 48;

/// Fixed-point (`1/64`) prediction filter coefficients `(f0, f1)` for filters `0..=4`.
pub const VAG_FILTER_COEFFS: [(i32, i32); 5] = [(0, 0), (60, 0), (115, -52), (98, -55), (122, -60)];

/// VAG block control flags (byte 1 of a 16-byte VAG block).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct VagBlockFlags(pub u8);

impl VagBlockFlags {
    /// Bit 0 (`0x01`): End of waveform / loop end.
    pub const LOOP_END: u8 = 0x01;
    /// Bit 1 (`0x02`): Loop region / repeat flag (with `LOOP_END`, jumps to loop start).
    pub const LOOP_REPEAT: u8 = 0x02;
    /// Bit 2 (`0x04`): Loop start block marker.
    pub const LOOP_START: u8 = 0x04;
    /// End-of-stream silent terminator (`0x07`) used by standard `.vag` files.
    pub const END_MARKER: u8 = 0x07;

    /// Raw flag byte.
    #[inline]
    pub const fn raw(self) -> u8 {
        self.0
    }

    /// Returns `true` if `LOOP_END` (bit 0) is set.
    #[inline]
    pub const fn is_loop_end(self) -> bool {
        (self.0 & Self::LOOP_END) != 0
    }

    /// Returns `true` if `LOOP_REPEAT` (bit 1) is set.
    #[inline]
    pub const fn is_loop_repeat(self) -> bool {
        (self.0 & Self::LOOP_REPEAT) != 0
    }

    /// Returns `true` if `LOOP_START` (bit 2) is set.
    #[inline]
    pub const fn is_loop_start(self) -> bool {
        (self.0 & Self::LOOP_START) != 0
    }

    /// Returns `true` if this block is the `0x07` playback-end terminator marker.
    #[inline]
    pub const fn is_end_marker(self) -> bool {
        self.0 == Self::END_MARKER
    }

    /// Returns `true` when playback should jump to the saved loop-start offset after this block.
    #[inline]
    pub const fn should_jump_to_loop(self) -> bool {
        self.is_loop_end() && self.is_loop_repeat() && !self.is_end_marker()
    }

    /// Returns `true` when playback should stop (one-shot end) after this block.
    #[inline]
    pub const fn should_stop_after_block(self) -> bool {
        (self.is_loop_end() && !self.is_loop_repeat()) || self.is_end_marker()
    }
}

/// Decoded header metadata from a single 16-byte VAG ADPCM block.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct VagBlockHeader {
    /// Prediction filter index clamped/normalized to `0..=4`.
    pub predict: u8,
    /// Shift factor normalized to `0..=12`.
    pub shift: u8,
    /// Control / loop flags from block byte 1.
    pub flags: VagBlockFlags,
}

impl VagBlockHeader {
    /// Parse the 2-byte header prefix from a 16-byte VAG block.
    #[inline]
    pub const fn parse(predict_shift: u8, flags: u8) -> Self {
        let raw_predict = (predict_shift >> 4) & 0x0F;
        let predict = if raw_predict <= 4 { raw_predict } else { 0 };
        let raw_shift = predict_shift & 0x0F;
        let shift = if raw_shift <= 12 { raw_shift } else { 12 };
        Self {
            predict,
            shift,
            flags: VagBlockFlags(flags),
        }
    }
}

/// Parsed metadata from a 48-byte big-endian `VAGp` file header.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct VagFileHeader {
    pub version: u32,
    pub data_size: u32,
    pub sample_rate: u32,
    pub name: [u8; 16],
}

impl VagFileHeader {
    /// Parse a 48-byte `VAGp` header from `data`. Returns `None` if magic or length does not match.
    pub fn parse(data: &[u8]) -> Option<Self> {
        if data.len() < VAG_FILE_HEADER_BYTES || &data[0..4] != b"VAGp" {
            return None;
        }
        let version = u32::from_be_bytes([data[4], data[5], data[6], data[7]]);
        let data_size = u32::from_be_bytes([data[12], data[13], data[14], data[15]]);
        let sample_rate = u32::from_be_bytes([data[16], data[17], data[18], data[19]]);
        let mut name = [0u8; 16];
        name.copy_from_slice(&data[32..48]);
        Some(Self {
            version,
            data_size,
            sample_rate,
            name,
        })
    }
}

/// Stateful Sony VAG 4-bit ADPCM block decoder.
///
/// Maintains the 2-sample prediction history `(prev1, prev2)` across consecutive 16-byte blocks.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct VagDecoder {
    prev1: i32,
    prev2: i32,
}

impl VagDecoder {
    /// Create a new decoder with zeroed prediction history.
    #[inline]
    pub const fn new() -> Self {
        Self { prev1: 0, prev2: 0 }
    }

    /// Reset prediction history `(prev1, prev2)` to `(0, 0)`.
    #[inline]
    pub fn reset(&mut self) {
        self.prev1 = 0;
        self.prev2 = 0;
    }

    /// Return the most recent decoded sample (`s[n - 1]`).
    #[inline]
    pub const fn prev1(&self) -> i32 {
        self.prev1
    }

    /// Return the second most recent decoded sample (`s[n - 2]`).
    #[inline]
    pub const fn prev2(&self) -> i32 {
        self.prev2
    }

    /// Explicitly restore `(prev1, prev2)` prediction history (e.g., at a loop point).
    #[inline]
    pub fn set_history(&mut self, prev1: i32, prev2: i32) {
        self.prev1 = prev1.clamp(i16::MIN as i32, i16::MAX as i32);
        self.prev2 = prev2.clamp(i16::MIN as i32, i16::MAX as i32);
    }

    /// Decode a single 16-byte VAG block into 28 signed 16-bit PCM samples.
    ///
    /// Performs zero heap allocations and clamps every output sample to `i16::MIN..=i16::MAX`.
    /// When `flags == 0x07` (`END_MARKER`), outputs 28 zero samples without corrupting history.
    #[inline]
    pub fn decode_block(
        &mut self,
        block: &[u8; VAG_BLOCK_BYTES],
        out: &mut [i16; VAG_BLOCK_SAMPLES],
    ) -> VagBlockHeader {
        let header = VagBlockHeader::parse(block[0], block[1]);
        if header.flags.is_end_marker() {
            out.fill(0);
            return header;
        }

        let (f0, f1) = VAG_FILTER_COEFFS[usize::from(header.predict)];
        let shift = header.shift;
        let mut s1 = self.prev1;
        let mut s2 = self.prev2;

        let mut out_idx = 0usize;
        for &byte in &block[2..VAG_BLOCK_BYTES] {
            // Low nibble first (signed 4-bit two's complement, placed at bits 15..12).
            let lo_nibble = (i32::from(byte & 0x0F) << 28) >> 28;
            let lo_delta = (lo_nibble << 12) >> shift;
            let lo_pred = (s1 * f0 + s2 * f1 + 32) >> 6;
            let lo_sample = (lo_delta + lo_pred).clamp(i16::MIN as i32, i16::MAX as i32);
            s2 = s1;
            s1 = lo_sample;
            out[out_idx] = lo_sample as i16;
            out_idx += 1;

            // High nibble second.
            let hi_nibble = (i32::from((byte >> 4) & 0x0F) << 28) >> 28;
            let hi_delta = (hi_nibble << 12) >> shift;
            let hi_pred = (s1 * f0 + s2 * f1 + 32) >> 6;
            let hi_sample = (hi_delta + hi_pred).clamp(i16::MIN as i32, i16::MAX as i32);
            s2 = s1;
            s1 = hi_sample;
            out[out_idx] = hi_sample as i16;
            out_idx += 1;
        }

        self.prev1 = s1;
        self.prev2 = s2;
        header
    }

    /// Decode consecutive complete 16-byte VAG blocks from `data` and append PCM samples to `out`.
    ///
    /// Stops early if a block carries `END_MARKER` (`0x07`) or `LOOP_END` without `LOOP_REPEAT`.
    /// Returns the number of blocks consumed.
    pub fn decode_stream(&mut self, data: &[u8], out: &mut Vec<i16>) -> usize {
        let mut blocks_decoded = 0usize;
        let mut scratch = [0i16; VAG_BLOCK_SAMPLES];
        for chunk in data.chunks_exact(VAG_BLOCK_BYTES) {
            let mut block = [0u8; VAG_BLOCK_BYTES];
            block.copy_from_slice(chunk);
            let hdr = self.decode_block(&block, &mut scratch);
            blocks_decoded += 1;
            if hdr.flags.is_end_marker() {
                break;
            }
            out.extend_from_slice(&scratch);
            if hdr.flags.should_stop_after_block() {
                break;
            }
        }
        blocks_decoded
    }
}

/// Encode 28 PCM16 samples into one 16-byte VAG ADPCM block by minimizing squared reconstruction error
/// across all valid `(predict 0..=4, shift 0..=12)` candidates.
///
/// Updates `(prev1, prev2)` to the exact decoded state of the emitted block. Useful for clean-room
/// testing and synthetic waveform generation.
pub fn encode_vag_block(
    samples: &[i16; VAG_BLOCK_SAMPLES],
    flags: VagBlockFlags,
    prev1: &mut i32,
    prev2: &mut i32,
) -> [u8; VAG_BLOCK_BYTES] {
    let mut best_err = u64::MAX;
    let mut best_block = [0u8; VAG_BLOCK_BYTES];
    let mut best_s1 = *prev1;
    let mut best_s2 = *prev2;

    for predict in 0u8..5 {
        let (f0, f1) = VAG_FILTER_COEFFS[usize::from(predict)];
        for shift in 0u8..=12 {
            let mut block = [0u8; VAG_BLOCK_BYTES];
            block[0] = (predict << 4) | shift;
            block[1] = flags.0;

            let mut s1 = *prev1;
            let mut s2 = *prev2;
            let mut err: u64 = 0;
            let step = 1i32 << (12 - shift);

            for (i, &target) in samples.iter().enumerate() {
                let pred = (s1 * f0 + s2 * f1 + 32) >> 6;
                let residual = i32::from(target) - pred;
                // Round to nearest signed 4-bit nibble in -8..=7.
                let half = step >> 1;
                let q = if residual >= 0 {
                    (residual + half) / step
                } else {
                    (residual - half) / step
                }
                .clamp(-8, 7);

                let recon = ((q << 12) >> shift) + pred;
                let clamped = recon.clamp(i16::MIN as i32, i16::MAX as i32);
                let diff = i64::from(target) - i64::from(clamped);
                err = err.saturating_add((diff * diff) as u64);

                s2 = s1;
                s1 = clamped;

                let nibble = (q as u8) & 0x0F;
                let byte_idx = 2 + (i >> 1);
                if (i & 1) == 0 {
                    block[byte_idx] |= nibble;
                } else {
                    block[byte_idx] |= nibble << 4;
                }
            }

            if err < best_err {
                best_err = err;
                best_block = block;
                best_s1 = s1;
                best_s2 = s2;
            }
        }
    }

    *prev1 = best_s1;
    *prev2 = best_s2;
    best_block
}
