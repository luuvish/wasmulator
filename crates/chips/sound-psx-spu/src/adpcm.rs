// SPDX-License-Identifier: MIT
//! Clean-room Sony PlayStation 1 (PSX) SPU 4-bit ADPCM 16-byte block decoder and encoder.
//!
//! Each 16-byte ADPCM block encodes 28 signed 16-bit PCM samples using a 2-tap fixed-point
//! prediction filter (`0..=4`, `1/64` scaling) and a shift factor (`0..=12`; hardware treats
//! invalid shift values `13..=15` as shift `9`). Zero heap allocations occur during decoding.

/// Byte size of one encoded PSX SPU ADPCM block.
pub const ADPCM_BLOCK_BYTES: usize = 16;

/// Number of signed 16-bit PCM samples decoded from one 16-byte ADPCM block.
pub const ADPCM_BLOCK_SAMPLES: usize = 28;

/// PSX SPU ADPCM 2-tap fixed-point (`1/64`) filter coefficients `(f0, f1)` for filters `0..=4`.
pub const ADPCM_FILTER_COEFFS: [(i32, i32); 5] =
    [(0, 0), (60, 0), (115, -52), (98, -55), (122, -60)];

/// Control flags stored in byte 1 of every 16-byte PSX SPU ADPCM block.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct AdpcmFlags(pub u8);

impl AdpcmFlags {
    /// Bit 0 (`0x01`): Loop End — jump to `repeat_addr` and set voice `ENDX` flag after block.
    pub const LOOP_END: u8 = 0x01;
    /// Bit 1 (`0x02`): Loop Repeat — keep ADSR envelope running on `LOOP_END` (otherwise silence).
    pub const LOOP_REPEAT: u8 = 0x02;
    /// Bit 2 (`0x04`): Loop Start — copy current block address into voice `repeat_addr`.
    pub const LOOP_START: u8 = 0x04;

    /// Raw flag byte.
    #[inline]
    pub const fn raw(self) -> u8 {
        self.0
    }

    /// Returns `true` when `LOOP_END` (bit 0) is set.
    #[inline]
    pub const fn is_loop_end(self) -> bool {
        (self.0 & Self::LOOP_END) != 0
    }

    /// Returns `true` when `LOOP_REPEAT` (bit 1) is set.
    #[inline]
    pub const fn is_loop_repeat(self) -> bool {
        (self.0 & Self::LOOP_REPEAT) != 0
    }

    /// Returns `true` when `LOOP_START` (bit 2) is set.
    #[inline]
    pub const fn is_loop_start(self) -> bool {
        (self.0 & Self::LOOP_START) != 0
    }

    /// Returns `true` when reaching the end of this block should silence the voice (`LOOP_END` without `LOOP_REPEAT`).
    #[inline]
    pub const fn should_mute_on_end(self) -> bool {
        self.is_loop_end() && !self.is_loop_repeat()
    }
}

/// Parsed 2-byte header prefix from a 16-byte PSX ADPCM block.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct AdpcmHeader {
    /// Filter index in `0..=4`.
    pub filter: u8,
    /// Shift factor in `0..=12` (hardware maps invalid shifts `13..=15` to `9`).
    pub shift: u8,
    /// Block loop/control flags from byte 1.
    pub flags: AdpcmFlags,
}

impl AdpcmHeader {
    /// Parses bytes 0 and 1 of a 16-byte PSX SPU ADPCM block.
    #[inline]
    pub const fn parse(shift_filter: u8, flags: u8) -> Self {
        let raw_shift = shift_filter & 0x0F;
        let shift = if raw_shift <= 12 { raw_shift } else { 9 };
        let raw_filter = (shift_filter >> 4) & 0x07;
        let filter = if raw_filter <= 4 { raw_filter } else { 4 };
        Self {
            filter,
            shift,
            flags: AdpcmFlags(flags),
        }
    }
}

/// Stateful PSX SPU 4-bit ADPCM decoder maintaining 2-sample prediction history `(old, older)`.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct AdpcmDecoder {
    old: i32,
    older: i32,
}

impl AdpcmDecoder {
    /// Creates a new decoder with zeroed prediction history.
    #[inline]
    pub const fn new() -> Self {
        Self { old: 0, older: 0 }
    }

    /// Resets prediction history `(old, older)` to `(0, 0)`.
    #[inline]
    pub fn reset(&mut self) {
        self.old = 0;
        self.older = 0;
    }

    /// Returns the most recent decoded sample `s[n - 1]`.
    #[inline]
    pub const fn old(&self) -> i32 {
        self.old
    }

    /// Returns the second most recent decoded sample `s[n - 2]`.
    #[inline]
    pub const fn older(&self) -> i32 {
        self.older
    }

    /// Sets prediction history explicitly (clamped to signed 16-bit range).
    #[inline]
    pub fn set_history(&mut self, old: i32, older: i32) {
        self.old = old.clamp(i16::MIN as i32, i16::MAX as i32);
        self.older = older.clamp(i16::MIN as i32, i16::MAX as i32);
    }

    /// Decodes one 16-byte PSX ADPCM block into 28 signed 16-bit PCM samples.
    #[inline]
    pub fn decode_block(
        &mut self,
        block: &[u8; ADPCM_BLOCK_BYTES],
        out: &mut [i16; ADPCM_BLOCK_SAMPLES],
    ) -> AdpcmHeader {
        let header = AdpcmHeader::parse(block[0], block[1]);
        let (f0, f1) = ADPCM_FILTER_COEFFS[usize::from(header.filter)];
        let shift = header.shift;
        let mut s1 = self.old;
        let mut s2 = self.older;

        let mut out_idx = 0usize;
        for &byte in &block[2..ADPCM_BLOCK_BYTES] {
            // Low nibble first (4-bit two's complement in -8..=7).
            let lo_nib = (i32::from(byte & 0x0F) << 28) >> 28;
            let lo_shifted = (lo_nib << 12) >> shift;
            let lo_pred = (s1 * f0 + s2 * f1 + 32) >> 6;
            let lo_sample = (lo_shifted + lo_pred).clamp(i16::MIN as i32, i16::MAX as i32);
            s2 = s1;
            s1 = lo_sample;
            out[out_idx] = lo_sample as i16;
            out_idx += 1;

            // High nibble second.
            let hi_nib = (i32::from((byte >> 4) & 0x0F) << 28) >> 28;
            let hi_shifted = (hi_nib << 12) >> shift;
            let hi_pred = (s1 * f0 + s2 * f1 + 32) >> 6;
            let hi_sample = (hi_shifted + hi_pred).clamp(i16::MIN as i32, i16::MAX as i32);
            s2 = s1;
            s1 = hi_sample;
            out[out_idx] = hi_sample as i16;
            out_idx += 1;
        }

        self.old = s1;
        self.older = s2;
        header
    }
}

/// Encodes 28 signed 16-bit PCM samples into one 16-byte PSX SPU ADPCM block by minimizing
/// squared reconstruction error across all valid `(filter 0..=4, shift 0..=12)` pairs.
///
/// Updates `(old, older)` to match the exact decoded state of the emitted block.
pub fn encode_adpcm_block(
    samples: &[i16; ADPCM_BLOCK_SAMPLES],
    flags: AdpcmFlags,
    old: &mut i32,
    older: &mut i32,
) -> [u8; ADPCM_BLOCK_BYTES] {
    let mut best_err = u64::MAX;
    let mut best_block = [0u8; ADPCM_BLOCK_BYTES];
    let mut best_s1 = *old;
    let mut best_s2 = *older;

    for filter in 0u8..5 {
        let (f0, f1) = ADPCM_FILTER_COEFFS[usize::from(filter)];
        for shift in 0u8..=12 {
            let mut block = [0u8; ADPCM_BLOCK_BYTES];
            block[0] = (filter << 4) | shift;
            block[1] = flags.0;

            let mut s1 = *old;
            let mut s2 = *older;
            let mut err: u64 = 0;
            let step = 1i32 << (12 - shift);
            let half = step >> 1;

            for (i, &target) in samples.iter().enumerate() {
                let pred = (s1 * f0 + s2 * f1 + 32) >> 6;
                let residual = i32::from(target) - pred;
                let q = if residual >= 0 {
                    (residual + half) / step
                } else {
                    (residual - half) / step
                }
                .clamp(-8, 7);

                let recon = (((q << 12) >> shift) + pred).clamp(i16::MIN as i32, i16::MAX as i32);
                let diff = i64::from(target) - i64::from(recon);
                err = err.saturating_add((diff * diff) as u64);

                s2 = s1;
                s1 = recon;

                let nib = (q as u8) & 0x0F;
                let byte_idx = 2 + (i >> 1);
                if (i & 1) == 0 {
                    block[byte_idx] |= nib;
                } else {
                    block[byte_idx] |= nib << 4;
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

    *old = best_s1;
    *older = best_s2;
    best_block
}
