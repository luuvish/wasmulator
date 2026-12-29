// SPDX-License-Identifier: MIT
//! Clean-room CD-ROM XA-ADPCM (4-bit / 8-bit, 37.8 / 18.9 kHz, mono / stereo) decoder,
//! deterministic 6->7 / 3->7 zig-zag 44.1 kHz resampler, and Red Book CD-DA PCM reader.

use alloc::vec::Vec;
use serde::{Deserialize, Serialize};

use crate::error::CdError;
use crate::msf::{MODE2_FORM2_DATA_SIZE, RAW_SECTOR_SIZE};
use crate::sector::{extract_form2_data_2324, parse_xa_subheader, XaSubheader};
use crate::CdImage;

/// Number of 128-byte sound groups inside one 2324-byte Mode 2 Form 2 XA-ADPCM sector.
pub const XA_SOUND_GROUPS_PER_SECTOR: usize = 18;
/// Byte size of one XA-ADPCM sound group.
pub const XA_SOUND_GROUP_BYTES: usize = 128;
/// Number of samples per sound unit.
pub const XA_SAMPLES_PER_UNIT: usize = 28;
/// Number of stereo sample pairs in one 2352-byte Red Book CD-DA sector (`2352 / 4 = 588`).
pub const CDDA_STEREO_SAMPLES_PER_SECTOR: usize = RAW_SECTOR_SIZE / 4;

/// CD-ROM XA-ADPCM filter coefficient table (positive tap `f0`, divided by 64).
pub const XA_FILTER_POS: [i32; 4] = [0, 60, 115, 98];
/// CD-ROM XA-ADPCM filter coefficient table (negative tap `f1`, divided by 64).
pub const XA_FILTER_NEG: [i32; 4] = [0, 0, -52, -55];

/// Clean-room 7-phase symmetric Catmull-Rom cubic polyphase kernel scaled by `32768` (`2^15`).
///
/// Every phase sums identically to `32768` for exact DC gain preservation and deterministic
/// integer-only `37.8 kHz -> 44.1 kHz` (6-to-7) and `18.9 kHz -> 44.1 kHz` (3-to-7) resampling.
const ZIGZAG_CUBIC_PHASE_TAPS: [[i32; 4]; 7] = [
    [0, 32768, 0, 0],             // phase 0/7
    [-1720, 31239, 3535, -286],   // phase 1/7
    [-2388, 27227, 8884, -955],   // phase 2/7
    [-2293, 21591, 15190, -1720], // phase 3/7
    [-1720, 15190, 21591, -2293], // phase 4/7
    [-955, 8884, 27227, -2388],   // phase 5/7
    [-286, 3535, 31239, -1720],   // phase 6/7
];

/// Sample step schedule `(base_input_index, phase)` mapping 6 input samples @ 37.8 kHz to 7 @ 44.1 kHz.
const SCHEDULE_6_TO_7: [(usize, usize); 7] =
    [(0, 0), (0, 6), (1, 5), (2, 4), (3, 3), (4, 2), (5, 1)];

/// Sample step schedule `(base_input_index, phase)` mapping 3 input samples @ 18.9 kHz to 7 @ 44.1 kHz.
const SCHEDULE_3_TO_7: [(usize, usize); 7] =
    [(0, 0), (0, 3), (0, 6), (1, 2), (1, 5), (2, 1), (2, 4)];

/// Decoded XA-ADPCM stream format extracted from `XaSubheader::codinginfo`.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct XaFormat {
    pub stereo: bool,
    pub sample_rate_hz: u32,
    pub bits_per_sample: u8,
    pub emphasis: bool,
}

impl XaFormat {
    /// Extracts XA-ADPCM format parameters from a raw `codinginfo` byte.
    #[inline]
    pub const fn from_codinginfo(codinginfo: u8) -> Self {
        Self {
            stereo: (codinginfo & 0x01) != 0,
            sample_rate_hz: if ((codinginfo >> 2) & 0x01) != 0 {
                18_900
            } else {
                37_800
            },
            bits_per_sample: if ((codinginfo >> 4) & 0x01) != 0 {
                8
            } else {
                4
            },
            emphasis: (codinginfo & 0x40) != 0,
        }
    }

    /// Extracts XA-ADPCM format parameters from an [`XaSubheader`].
    #[inline]
    pub const fn from_subheader(sub: XaSubheader) -> Self {
        Self::from_codinginfo(sub.codinginfo)
    }

    /// Encodes this format back into a `codinginfo` byte.
    #[inline]
    pub const fn to_codinginfo(self) -> u8 {
        let mut b = 0u8;
        if self.stereo {
            b |= 0x01;
        }
        if self.sample_rate_hz <= 18_900 {
            b |= 0x04;
        }
        if self.bits_per_sample == 8 {
            b |= 0x10;
        }
        if self.emphasis {
            b |= 0x40;
        }
        b
    }
}

/// Persistent 2-tap ADPCM prediction filter state for one channel.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct XaChannelState {
    pub old: i32,
    pub older: i32,
}

impl XaChannelState {
    /// Resets prediction history to zero.
    #[inline]
    pub fn reset(&mut self) {
        self.old = 0;
        self.older = 0;
    }

    /// Decodes a single signed 4-bit sample (`-8..=7`) using XA filter & shift parameter byte.
    #[inline]
    pub fn decode_sample_4bit(&mut self, nibble_signed: i32, param: u8) -> i16 {
        let raw_shift = param & 0x0F;
        let eff_shift = if raw_shift > 12 { 9 } else { raw_shift };
        let filter = ((param >> 4) & 0x03) as usize;
        let scaled = (nibble_signed << 12) >> eff_shift;
        self.apply_filter(scaled, filter)
    }

    /// Decodes a single signed 8-bit sample (`-128..=127`) using XA filter & shift parameter byte.
    #[inline]
    pub fn decode_sample_8bit(&mut self, byte_signed: i32, param: u8) -> i16 {
        let raw_shift = param & 0x0F;
        let eff_shift = if raw_shift > 8 { 8 } else { raw_shift };
        let filter = ((param >> 4) & 0x03) as usize;
        let scaled = (byte_signed << 8) >> eff_shift;
        self.apply_filter(scaled, filter)
    }

    #[inline]
    fn apply_filter(&mut self, scaled: i32, filter: usize) -> i16 {
        let f0 = XA_FILTER_POS[filter];
        let f1 = XA_FILTER_NEG[filter];
        let pred = (self.old * f0 + self.older * f1 + 32) >> 6;
        let sample = (scaled + pred).clamp(i16::MIN as i32, i16::MAX as i32);
        self.older = self.old;
        self.old = sample;
        sample as i16
    }
}

/// Deterministic integer polyphase zig-zag resampler converting 37.8 kHz (6->7) or
/// 18.9 kHz (3->7) stereo XA-ADPCM audio to 44.1 kHz stereo PCM.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct XaZigZagResampler {
    /// Sliding 4-sample history window for `[left, right]` (`hist[0]` oldest .. `hist[3]` newest).
    hist_l: [i32; 4],
    hist_r: [i32; 4],
    /// Pending input batch buffer (up to 6 stereo frames).
    batch_l: [i32; 6],
    batch_r: [i32; 6],
    batch_len: usize,
}

impl Default for XaZigZagResampler {
    fn default() -> Self {
        Self::new()
    }
}

impl XaZigZagResampler {
    /// Creates a zero-initialized zig-zag resampler.
    pub const fn new() -> Self {
        Self {
            hist_l: [0; 4],
            hist_r: [0; 4],
            batch_l: [0; 6],
            batch_r: [0; 6],
            batch_len: 0,
        }
    }

    /// Resets filter history and pending batch state.
    pub fn reset(&mut self) {
        self.hist_l = [0; 4];
        self.hist_r = [0; 4];
        self.batch_l = [0; 6];
        self.batch_r = [0; 6];
        self.batch_len = 0;
    }

    /// Resamples stereo pairs from `sample_rate_hz` (`37800` or `18900`) to `44100 Hz`,
    /// appending interleaved `(left, right)` output samples to `out`.
    pub fn resample_stereo(
        &mut self,
        input: &[(i16, i16)],
        sample_rate_hz: u32,
        out: &mut Vec<(i16, i16)>,
    ) {
        let half_rate = sample_rate_hz <= 18_900;
        let block_in = if half_rate { 3usize } else { 6usize };
        let schedule = if half_rate {
            &SCHEDULE_3_TO_7
        } else {
            &SCHEDULE_6_TO_7
        };

        for &(l, r) in input {
            self.batch_l[self.batch_len] = l as i32;
            self.batch_r[self.batch_len] = r as i32;
            self.batch_len += 1;

            if self.batch_len == block_in {
                // Build contiguous 9-sample (6-in) or 6-sample (3-in) tap window:
                // indices 0..3 = previous history `[x[-3], x[-2], x[-1]]`, 3.. = current block.
                let mut win_l = [0i32; 10];
                let mut win_r = [0i32; 10];
                // Keep 3 past samples in `hist[1..4]` plus `block_in` new samples + 1 lookahead duplicate
                // Actually shift smoothly: history holds `[x[-2], x[-1], x[0], x[1]]` (1-sample latency).
                win_l[0..4].copy_from_slice(&self.hist_l);
                win_r[0..4].copy_from_slice(&self.hist_r);
                win_l[4..(block_in + 4)].copy_from_slice(&self.batch_l[..block_in]);
                win_r[4..(block_in + 4)].copy_from_slice(&self.batch_r[..block_in]);

                // Evaluate 7 polyphase output samples centered at `base + 2` (using taps `base+1..=base+4`).
                for &(base, phase) in schedule {
                    let taps = ZIGZAG_CUBIC_PHASE_TAPS[phase];
                    let acc_l = win_l[base + 1] * taps[0]
                        + win_l[base + 2] * taps[1]
                        + win_l[base + 3] * taps[2]
                        + win_l[base + 4] * taps[3];
                    let acc_r = win_r[base + 1] * taps[0]
                        + win_r[base + 2] * taps[1]
                        + win_r[base + 3] * taps[2]
                        + win_r[base + 4] * taps[3];
                    let out_l =
                        ((acc_l + 16_384) >> 15).clamp(i16::MIN as i32, i16::MAX as i32) as i16;
                    let out_r =
                        ((acc_r + 16_384) >> 15).clamp(i16::MIN as i32, i16::MAX as i32) as i16;
                    out.push((out_l, out_r));
                }

                // Advance 4-sample history window by `block_in` samples.
                let new_start = block_in;
                self.hist_l
                    .copy_from_slice(&win_l[new_start..new_start + 4]);
                self.hist_r
                    .copy_from_slice(&win_r[new_start..new_start + 4]);
                self.batch_len = 0;
            }
        }
    }
}

/// Complete stateful CD-ROM XA-ADPCM decoder + 44.1 kHz zig-zag resampler.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct XaAdpcmDecoder {
    pub left: XaChannelState,
    pub right: XaChannelState,
    pub resampler: XaZigZagResampler,
}

impl XaAdpcmDecoder {
    /// Creates a reset XA-ADPCM decoder.
    pub const fn new() -> Self {
        Self {
            left: XaChannelState { old: 0, older: 0 },
            right: XaChannelState { old: 0, older: 0 },
            resampler: XaZigZagResampler::new(),
        }
    }

    /// Resets ADPCM prediction states and resampler history.
    pub fn reset(&mut self) {
        self.left.reset();
        self.right.reset();
        self.resampler.reset();
    }

    /// Decodes a 2324-byte Mode 2 Form 2 XA-ADPCM sector into native-rate stereo `(L, R)` pairs
    /// (`37.8 kHz` or `18.9 kHz`; mono streams duplicate the decoded sample into both L and R).
    ///
    /// Sample counts appended to `out`:
    /// - 4-bit stereo: `18 * 4 * 28 = 2016` pairs
    /// - 4-bit mono:   `18 * 8 * 28 = 4032` pairs
    /// - 8-bit stereo: `18 * 2 * 28 = 1008` pairs
    /// - 8-bit mono:   `18 * 4 * 28 = 2016` pairs
    pub fn decode_form2_sector(
        &mut self,
        data: &[u8; MODE2_FORM2_DATA_SIZE],
        codinginfo: u8,
        out: &mut Vec<(i16, i16)>,
    ) {
        let fmt = XaFormat::from_codinginfo(codinginfo);
        for g in 0..XA_SOUND_GROUPS_PER_SECTOR {
            let group = &data[g * XA_SOUND_GROUP_BYTES..(g + 1) * XA_SOUND_GROUP_BYTES];
            self.decode_sound_group(group, fmt, out);
        }
    }

    /// Decodes a 2324-byte Form 2 XA-ADPCM sector AND resamples it directly to 44.1 kHz stereo PCM.
    pub fn decode_form2_sector_44100(
        &mut self,
        data: &[u8; MODE2_FORM2_DATA_SIZE],
        codinginfo: u8,
        out_44100: &mut Vec<(i16, i16)>,
    ) {
        let fmt = XaFormat::from_codinginfo(codinginfo);
        let mut native = Vec::with_capacity(4032);
        self.decode_form2_sector(data, codinginfo, &mut native);
        self.resampler
            .resample_stereo(&native, fmt.sample_rate_hz, out_44100);
    }

    /// Decodes a full raw 2352-byte Mode 2 Form 2 XA-ADPCM sector (using its embedded subheader)
    /// into native-rate stereo `(L, R)` pairs.
    pub fn decode_raw_sector_2352(
        &mut self,
        sector: &[u8; RAW_SECTOR_SIZE],
        out: &mut Vec<(i16, i16)>,
    ) -> XaFormat {
        let sub = parse_xa_subheader(sector);
        let fmt = XaFormat::from_subheader(sub);
        let payload = extract_form2_data_2324(sector);
        self.decode_form2_sector(payload, sub.codinginfo, out);
        fmt
    }

    /// Decodes one 128-byte XA-ADPCM sound group into native-rate stereo `(L, R)` pairs.
    pub fn decode_sound_group(&mut self, group: &[u8], fmt: XaFormat, out: &mut Vec<(i16, i16)>) {
        debug_assert!(group.len() >= XA_SOUND_GROUP_BYTES);
        // Header parameter bytes: units 0..4 live at `group[4..8]` (mirror of `0..4`),
        // units 4..8 live at `group[8..12]` (mirror of `12..16`) -> `group[4 + u]`.
        if fmt.bits_per_sample == 4 {
            if fmt.stereo {
                // 4 stereo unit-pairs: (0,1), (2,3), (4,5), (6,7).
                for pair in 0..4usize {
                    let param_l = group[4 + pair * 2];
                    let param_r = group[4 + pair * 2 + 1];
                    for row in 0..XA_SAMPLES_PER_UNIT {
                        let byte = group[16 + row * 4 + pair];
                        let nib_l = sign_extend_nibble(byte & 0x0F);
                        let nib_r = sign_extend_nibble(byte >> 4);
                        let l = self.left.decode_sample_4bit(nib_l, param_l);
                        let r = self.right.decode_sample_4bit(nib_r, param_r);
                        out.push((l, r));
                    }
                }
            } else {
                // 8 mono units decoded sequentially (0..8).
                for unit in 0..8usize {
                    let param = group[4 + unit];
                    let byte_col = unit / 2;
                    let high_nib = (unit & 1) != 0;
                    for row in 0..XA_SAMPLES_PER_UNIT {
                        let byte = group[16 + row * 4 + byte_col];
                        let raw_nib = if high_nib { byte >> 4 } else { byte & 0x0F };
                        let s = self
                            .left
                            .decode_sample_4bit(sign_extend_nibble(raw_nib), param);
                        out.push((s, s));
                    }
                }
            }
        } else {
            // 8-bit XA-ADPCM: 4 units per sound group.
            if fmt.stereo {
                // 2 stereo unit-pairs: (0,1) and (2,3).
                for pair in 0..2usize {
                    let param_l = group[4 + pair * 2];
                    let param_r = group[4 + pair * 2 + 1];
                    for row in 0..XA_SAMPLES_PER_UNIT {
                        let b_l = group[16 + row * 4 + pair * 2] as i8 as i32;
                        let b_r = group[16 + row * 4 + pair * 2 + 1] as i8 as i32;
                        let l = self.left.decode_sample_8bit(b_l, param_l);
                        let r = self.right.decode_sample_8bit(b_r, param_r);
                        out.push((l, r));
                    }
                }
            } else {
                // 4 mono units decoded sequentially (0..4).
                for unit in 0..4usize {
                    let param = group[4 + unit];
                    for row in 0..XA_SAMPLES_PER_UNIT {
                        let b = group[16 + row * 4 + unit] as i8 as i32;
                        let s = self.left.decode_sample_8bit(b, param);
                        out.push((s, s));
                    }
                }
            }
        }
    }
}

#[inline]
const fn sign_extend_nibble(nib: u8) -> i32 {
    let v = (nib & 0x0F) as i32;
    if v >= 8 {
        v - 16
    } else {
        v
    }
}

// ============================================================================
// Red Book CD-DA Stereo 16-bit PCM Reader
// ============================================================================

/// Decodes a 2352-byte Red Book CD-DA sector into `1176` interleaved `[L0, R0, L1, R1, ...]`
/// signed 16-bit little-endian PCM samples (`588` stereo pairs @ 44.1 kHz).
pub fn decode_cdda_sector(
    sector: &[u8; RAW_SECTOR_SIZE],
    out_interleaved: &mut [i16; CDDA_STEREO_SAMPLES_PER_SECTOR * 2],
) {
    for (dst, src) in out_interleaved.iter_mut().zip(sector.chunks_exact(2)) {
        *dst = i16::from_le_bytes([src[0], src[1]]);
    }
}

/// Decodes a 2352-byte Red Book CD-DA sector into `588` `(left, right)` stereo PCM pairs.
pub fn decode_cdda_sector_stereo(
    sector: &[u8; RAW_SECTOR_SIZE],
    out_pairs: &mut [(i16, i16); CDDA_STEREO_SAMPLES_PER_SECTOR],
) {
    for (dst, src) in out_pairs.iter_mut().zip(sector.chunks_exact(4)) {
        let l = i16::from_le_bytes([src[0], src[1]]);
        let r = i16::from_le_bytes([src[2], src[3]]);
        *dst = (l, r);
    }
}

/// Reads and decodes one Red Book CD-DA audio sector from any [`CdImage`] at `lba`.
pub fn read_cdda_sector_stereo<I: CdImage + ?Sized>(
    disc: &mut I,
    lba: u32,
    out_pairs: &mut [(i16, i16); CDDA_STEREO_SAMPLES_PER_SECTOR],
) -> Result<(), CdError> {
    let mut raw = [0u8; RAW_SECTOR_SIZE];
    disc.read_sector_2352(lba, &mut raw)?;
    decode_cdda_sector_stereo(&raw, out_pairs);
    Ok(())
}
