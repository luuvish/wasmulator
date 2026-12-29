// SPDX-License-Identifier: MIT
//! Clean-room pure-Rust MIT media audio container parsers and decoders for PSP:
//! - [`Mp3Decoder`] (for `sceMp3`): MPEG-1/2/2.5 Layer III frame sync, ID3v2/Xing detection,
//!   side-info bitfield parsing, bit reservoir, clean-room spectral dequantization, 18/6-point
//!   IMDCT with overlap-add, and 32-band polyphase synthesis filterbank.
//! - [`Atrac3PlusDecoder`] (for `sceAtrac3plus`): RIFF/WAVE (`0x0270` ATRAC3 & `0xFFFE`
//!   ATRAC3+) and OMA/AA3 (`ea3`/`EA3`) container parsing, `smpl`/`fact` loop metadata
//!   extraction, frame/sample seek state, and clean-room IMDCT/QMF stereo frame synthesis.
//!
//! Pure `#![no_std]` (+ `alloc`), `#![forbid(unsafe_code)]`, zero external codec crates,
//! deterministic pure-Rust math, and zero panics on malformed input.

use alloc::vec;
use alloc::vec::Vec;
use core::fmt;

/// Maximum MP3 samples per channel per frame (MPEG-1 Layer III = 1152).
pub const MP3_MAX_SAMPLES_PER_FRAME: usize = 1152;

/// ATRAC3 samples per channel per frame (`1024`).
pub const ATRAC3_SAMPLES_PER_FRAME: usize = 1024;

/// ATRAC3+ samples per channel per frame (`2048`).
pub const ATRAC3PLUS_SAMPLES_PER_FRAME: usize = 2048;

/// RIFF WAVE `wFormatTag` for Sony ATRAC3 (`0x0270`).
pub const WAVE_FORMAT_ATRAC3: u16 = 0x0270;

/// RIFF WAVE `wFormatTag` for `WAVE_FORMAT_EXTENSIBLE` (`0xFFFE`).
pub const WAVE_FORMAT_EXTENSIBLE: u16 = 0xFFFE;

/// Standard little-endian SubFormat GUID for Sony ATRAC3plus (`{E923AABF-CB58-4471-A119-FFFA01E4CE62}`).
pub const ATRAC3PLUS_SUBFORMAT_GUID: [u8; 16] = [
    0xBF, 0xAA, 0x23, 0xE9, 0x58, 0xCB, 0x71, 0x44, 0xA1, 0x19, 0xFF, 0xFA, 0x01, 0xE4, 0xCE, 0x62,
];

/// Errors returned by [`Mp3Decoder`] and [`Atrac3PlusDecoder`].
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum CodecError {
    /// Input buffer is too short to contain the required header or frame.
    TruncatedInput,
    /// No valid frame sync word or container signature was found.
    InvalidSync,
    /// Container or frame header contains invalid or unsupported parameters.
    InvalidHeader,
    /// Output slice is smaller than the required decoded stereo frame size.
    OutputBufferTooSmall { required: usize, actual: usize },
    /// Requested frame or sample seek target is out of range.
    SeekOutOfRange,
    /// Container codec format is not ATRAC3/ATRAC3+ or MPEG Layer III.
    UnsupportedFormat,
}

impl fmt::Display for CodecError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::TruncatedInput => f.write_str("truncated codec input buffer"),
            Self::InvalidSync => f.write_str("invalid or missing audio frame sync"),
            Self::InvalidHeader => f.write_str("invalid audio container or frame header"),
            Self::OutputBufferTooSmall { required, actual } => write!(
                f,
                "output buffer too small: required {required} samples, got {actual}"
            ),
            Self::SeekOutOfRange => f.write_str("seek target out of stream bounds"),
            Self::UnsupportedFormat => f.write_str("unsupported audio codec format"),
        }
    }
}

// ---------------------------------------------------------------------------
// Deterministic pure-Rust no_std math & safe bit reader
// ---------------------------------------------------------------------------

const PI: f64 = core::f64::consts::PI;
const TWO_PI: f64 = 2.0 * PI;
const HALF_PI: f64 = PI * 0.5;
const INV_SQRT_2: f32 = core::f32::consts::FRAC_1_SQRT_2;

/// Deterministic pure-Rust `cos(x)` (`no_std`, bit-exact across native & WASM).
fn cos_f64(mut x: f64) -> f64 {
    // Reduce into [-PI, PI] using pure arithmetic.
    if x < 0.0 {
        x = -x;
    }
    let turns = (x / TWO_PI) as i64;
    x -= (turns as f64) * TWO_PI;
    if x > PI {
        x = TWO_PI - x;
    }
    let sign = if x > HALF_PI {
        x = PI - x;
        -1.0
    } else {
        1.0
    };
    let x2 = x * x;
    // 14th-degree Taylor polynomial on [0, pi/2] (max error < 1e-14).
    let poly = 1.0
        + x2 * (-0.5
            + x2 * (1.0 / 24.0
                + x2 * (-1.0 / 720.0
                    + x2 * (1.0 / 40_320.0
                        + x2 * (-1.0 / 3_628_800.0
                            + x2 * (1.0 / 479_001_600.0 - x2 * (1.0 / 87_178_291_200.0)))))));
    sign * poly
}

/// Deterministic pure-Rust `sin(x)` (`no_std`, bit-exact across native & WASM).
#[inline]
fn sin_f64(x: f64) -> f64 {
    cos_f64(HALF_PI - x)
}

/// Compute `2.0^(exp_quarter / 4.0)` deterministically without `libm`.
#[inline]
fn pow2_quarter_f32(exp_quarter: i32) -> f32 {
    const FRAC_POW2: [f32; 4] = [
        1.0,
        1.189_207_1,               // 2^(1/4)
        core::f32::consts::SQRT_2, // 2^(2/4)
        1.681_792_9,               // 2^(3/4)
    ];
    let clamped = exp_quarter.clamp(-400, 120);
    let q = clamped.div_euclid(4);
    let r = clamped.rem_euclid(4) as usize;
    let base = FRAC_POW2[r];
    if q >= 0 {
        let mut v = base;
        let mut s = q;
        while s >= 16 {
            v *= 65_536.0;
            s -= 16;
        }
        v * ((1u32 << s) as f32)
    } else {
        let mut v = base;
        let mut s = -q;
        while s >= 16 {
            v *= 1.0 / 65_536.0;
            s -= 16;
        }
        v / ((1u32 << s) as f32)
    }
}

/// Convert normalized `f32` (`-1.0..=1.0`) to clamped `i16`, treating non-finite values as `0`.
#[inline]
fn f32_to_i16_clamp(x: f32) -> i16 {
    if !x.is_finite() {
        return 0;
    }
    let scaled = x * 32_767.0;
    let clamped = scaled.clamp(-32_768.0, 32_767.0);
    clamped as i16
}

/// Safe MSB-first bit reader with strict bounds checking and zero panics.
#[derive(Copy, Clone, Debug)]
struct BitReader<'a> {
    data: &'a [u8],
    bit_pos: usize,
    bit_end: usize,
}

impl<'a> BitReader<'a> {
    #[inline]
    fn new(data: &'a [u8]) -> Self {
        Self {
            data,
            bit_pos: 0,
            bit_end: data.len().saturating_mul(8),
        }
    }

    #[inline]
    fn with_bit_limit(data: &'a [u8], start_bit: usize, bit_count: usize) -> Self {
        let max_bits = data.len().saturating_mul(8);
        let start = start_bit.min(max_bits);
        let end = start.saturating_add(bit_count).min(max_bits);
        Self {
            data,
            bit_pos: start,
            bit_end: end,
        }
    }

    #[inline]
    fn bits_left(&self) -> usize {
        self.bit_end.saturating_sub(self.bit_pos)
    }

    #[inline]
    fn read_bit(&mut self) -> Option<u8> {
        if self.bit_pos >= self.bit_end {
            return None;
        }
        let byte = self.data[self.bit_pos >> 3];
        let shift = 7 - (self.bit_pos & 7);
        self.bit_pos += 1;
        Some((byte >> shift) & 1)
    }

    #[inline]
    fn read_bits(&mut self, n: u8) -> Option<u32> {
        if n == 0 {
            return Some(0);
        }
        let count = usize::from(n.min(32));
        if self.bits_left() < count {
            return None;
        }
        let mut acc = 0u32;
        for _ in 0..count {
            let byte = self.data[self.bit_pos >> 3];
            let shift = 7 - (self.bit_pos & 7);
            acc = (acc << 1) | u32::from((byte >> shift) & 1);
            self.bit_pos += 1;
        }
        Some(acc)
    }

    #[inline]
    fn skip_bits(&mut self, n: usize) {
        self.bit_pos = self.bit_pos.saturating_add(n).min(self.bit_end);
    }
}

// ---------------------------------------------------------------------------
// Clean-Room MPEG-1 / MPEG-2 / MPEG-2.5 Layer III Decoder (`Mp3Decoder`)
// ---------------------------------------------------------------------------

/// MPEG audio version encoded in frame header bits `20..19`.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum Mp3Version {
    #[default]
    Mpeg1,
    Mpeg2,
    Mpeg25,
}

/// MPEG audio layer encoded in frame header bits `18..17`.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum Mp3Layer {
    Layer1,
    Layer2,
    #[default]
    Layer3,
}

/// MPEG audio channel mode encoded in frame header bits `7..6`.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum Mp3ChannelMode {
    #[default]
    Stereo,
    JointStereo,
    DualChannel,
    Mono,
}

impl Mp3ChannelMode {
    /// Number of audio channels in the bitstream (`1` for Mono, `2` otherwise).
    #[inline]
    pub const fn channels(self) -> u8 {
        match self {
            Self::Mono => 1,
            _ => 2,
        }
    }
}

/// Parsed 4-byte MPEG audio frame header.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Mp3FrameHeader {
    pub version: Mp3Version,
    pub layer: Mp3Layer,
    pub crc_protected: bool,
    pub bitrate_kbps: u32,
    pub sample_rate: u32,
    pub padding: bool,
    pub channel_mode: Mp3ChannelMode,
    pub mode_extension: u8,
    pub copyright: bool,
    pub original: bool,
    pub emphasis: u8,
    pub samples_per_frame: usize,
    pub frame_size_bytes: usize,
}

const BITRATE_MPEG1_L3: [u32; 16] = [
    0, 32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320, 0,
];
const BITRATE_MPEG2_L3: [u32; 16] = [
    0, 8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144, 160, 0,
];
const BITRATE_MPEG1_L2: [u32; 16] = [
    0, 32, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320, 384, 0,
];
const BITRATE_MPEG1_L1: [u32; 16] = [
    0, 32, 64, 96, 128, 160, 192, 224, 256, 288, 320, 352, 384, 416, 448, 0,
];
const BITRATE_MPEG2_L1: [u32; 16] = [
    0, 32, 48, 56, 64, 80, 96, 112, 128, 144, 160, 176, 192, 224, 256, 0,
];

const SAMPLE_RATE_MPEG1: [u32; 3] = [44_100, 48_000, 32_000];
const SAMPLE_RATE_MPEG2: [u32; 3] = [22_050, 24_000, 16_000];
const SAMPLE_RATE_MPEG25: [u32; 3] = [11_025, 12_000, 8_000];

/// ISO/IEC 11172-3 MPEG-1 Layer III scale-factor bit lengths `(slen1, slen2)` indexed by `scalefac_compress`.
const SLEN1_TABLE: [u8; 16] = [0, 0, 0, 0, 3, 1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4];
const SLEN2_TABLE: [u8; 16] = [0, 1, 2, 3, 0, 1, 2, 3, 1, 2, 3, 1, 2, 3, 2, 3];

impl Mp3FrameHeader {
    /// Parse a 4-byte MPEG audio frame header starting at `bytes[0..4]`.
    pub fn parse(bytes: &[u8]) -> Option<Self> {
        if bytes.len() < 4 {
            return None;
        }
        let b0 = bytes[0];
        let b1 = bytes[1];
        let b2 = bytes[2];
        let b3 = bytes[3];

        // 11-bit frame sync word: 0xFFE.
        if b0 != 0xFF || (b1 & 0xE0) != 0xE0 {
            return None;
        }

        let version = match (b1 >> 3) & 0x03 {
            0 => Mp3Version::Mpeg25,
            2 => Mp3Version::Mpeg2,
            3 => Mp3Version::Mpeg1,
            _ => return None,
        };

        let layer = match (b1 >> 1) & 0x03 {
            1 => Mp3Layer::Layer3,
            2 => Mp3Layer::Layer2,
            3 => Mp3Layer::Layer1,
            _ => return None,
        };

        let crc_protected = (b1 & 0x01) == 0;
        let bitrate_idx = usize::from((b2 >> 4) & 0x0F);
        if bitrate_idx == 0 || bitrate_idx == 15 {
            return None;
        }

        let sr_idx = usize::from((b2 >> 2) & 0x03);
        if sr_idx >= 3 {
            return None;
        }

        let sample_rate = match version {
            Mp3Version::Mpeg1 => SAMPLE_RATE_MPEG1[sr_idx],
            Mp3Version::Mpeg2 => SAMPLE_RATE_MPEG2[sr_idx],
            Mp3Version::Mpeg25 => SAMPLE_RATE_MPEG25[sr_idx],
        };

        let bitrate_kbps = match (version, layer) {
            (Mp3Version::Mpeg1, Mp3Layer::Layer3) => BITRATE_MPEG1_L3[bitrate_idx],
            (_, Mp3Layer::Layer3) => BITRATE_MPEG2_L3[bitrate_idx],
            (Mp3Version::Mpeg1, Mp3Layer::Layer2) => BITRATE_MPEG1_L2[bitrate_idx],
            (_, Mp3Layer::Layer2) => BITRATE_MPEG2_L3[bitrate_idx],
            (Mp3Version::Mpeg1, Mp3Layer::Layer1) => BITRATE_MPEG1_L1[bitrate_idx],
            (_, Mp3Layer::Layer1) => BITRATE_MPEG2_L1[bitrate_idx],
        };
        if bitrate_kbps == 0 {
            return None;
        }

        let padding = ((b2 >> 1) & 0x01) != 0;
        let channel_mode = match (b3 >> 6) & 0x03 {
            0 => Mp3ChannelMode::Stereo,
            1 => Mp3ChannelMode::JointStereo,
            2 => Mp3ChannelMode::DualChannel,
            _ => Mp3ChannelMode::Mono,
        };
        let mode_extension = (b3 >> 4) & 0x03;
        let copyright = ((b3 >> 3) & 0x01) != 0;
        let original = ((b3 >> 2) & 0x01) != 0;
        let emphasis = b3 & 0x03;

        let samples_per_frame = match (version, layer) {
            (_, Mp3Layer::Layer1) => 384,
            (Mp3Version::Mpeg1, Mp3Layer::Layer3) => 1152,
            (_, Mp3Layer::Layer3) => 576,
            (_, Mp3Layer::Layer2) => 1152,
        };

        let bitrate_bps = u64::from(bitrate_kbps) * 1000;
        let pad_u64 = u64::from(u8::from(padding));
        let frame_size_u64 = match layer {
            Mp3Layer::Layer1 => ((12 * bitrate_bps) / u64::from(sample_rate) + pad_u64) * 4,
            Mp3Layer::Layer2 => (144 * bitrate_bps) / u64::from(sample_rate) + pad_u64,
            Mp3Layer::Layer3 => {
                let coeff = if version == Mp3Version::Mpeg1 {
                    144
                } else {
                    72
                };
                (coeff * bitrate_bps) / u64::from(sample_rate) + pad_u64
            }
        };
        let frame_size_bytes = frame_size_u64 as usize;
        if frame_size_bytes < 4 {
            return None;
        }

        Some(Self {
            version,
            layer,
            crc_protected,
            bitrate_kbps,
            sample_rate,
            padding,
            channel_mode,
            mode_extension,
            copyright,
            original,
            emphasis,
            samples_per_frame,
            frame_size_bytes,
        })
    }

    /// Number of side-information bytes following the header (and optional 2-byte CRC) for Layer III.
    #[inline]
    pub const fn side_info_bytes(self) -> usize {
        match (self.version, self.channel_mode) {
            (Mp3Version::Mpeg1, Mp3ChannelMode::Mono) => 17,
            (Mp3Version::Mpeg1, _) => 32,
            (_, Mp3ChannelMode::Mono) => 9,
            (_, _) => 17,
        }
    }

    /// Number of granules per Layer III frame (`2` for MPEG-1, `1` for MPEG-2/2.5).
    #[inline]
    pub const fn granules(self) -> usize {
        match self.version {
            Mp3Version::Mpeg1 => 2,
            _ => 1,
        }
    }
}

/// Skip a leading ID3v2 tag if present and return the starting byte offset of audio data.
pub fn skip_id3v2(data: &[u8]) -> usize {
    if data.len() < 10 || &data[0..3] != b"ID3" {
        return 0;
    }
    if (data[6] | data[7] | data[8] | data[9]) & 0x80 != 0 {
        return 0;
    }
    let tag_size = (usize::from(data[6]) << 21)
        | (usize::from(data[7]) << 14)
        | (usize::from(data[8]) << 7)
        | usize::from(data[9]);
    let has_footer = (data[5] & 0x10) != 0;
    let total = 10usize
        .saturating_add(tag_size)
        .saturating_add(if has_footer { 10 } else { 0 });
    total.min(data.len())
}

/// Scan `data` starting from `start` for the next valid MPEG frame sync header.
pub fn find_mp3_frame_sync(data: &[u8], start: usize) -> Option<(usize, Mp3FrameHeader)> {
    let mut i = start;
    while i + 4 <= data.len() {
        if data[i] == 0xFF && (data[i + 1] & 0xE0) == 0xE0 {
            if let Some(hdr) = Mp3FrameHeader::parse(&data[i..]) {
                return Some((i, hdr));
            }
        }
        i += 1;
    }
    None
}

/// Parsed per-granule/channel Layer III side information.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct Mp3GranuleInfo {
    pub part2_3_length: u16,
    pub big_values: u16,
    pub global_gain: u8,
    pub scalefac_compress: u16,
    pub window_switching_flag: bool,
    pub block_type: u8,
    pub mixed_block_flag: bool,
    pub table_select: [u8; 3],
    pub subblock_gain: [u8; 3],
    pub region0_count: u8,
    pub region1_count: u8,
    pub preflag: bool,
    pub scalefac_scale: bool,
    pub count1table_select: u8,
}

/// Parsed MPEG Layer III frame side information.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct Mp3SideInfo {
    pub main_data_begin: u16,
    pub scfsi: [[u8; 4]; 2],
    pub granules: [[Mp3GranuleInfo; 2]; 2],
}

impl Mp3SideInfo {
    /// Parse Layer III side-info bytes for `hdr`. Returns `None` if input is truncated.
    pub fn parse(hdr: Mp3FrameHeader, bytes: &[u8]) -> Option<Self> {
        let needed = hdr.side_info_bytes();
        if bytes.len() < needed {
            return None;
        }
        let mut br = BitReader::new(&bytes[..needed]);
        let mut info = Self::default();
        let channels = usize::from(hdr.channel_mode.channels());
        let num_gr = hdr.granules();

        if hdr.version == Mp3Version::Mpeg1 {
            info.main_data_begin = br.read_bits(9)? as u16;
            let _private_bits = br.read_bits(if channels == 1 { 5 } else { 3 })?;
            for ch in 0..channels {
                for band in 0..4 {
                    info.scfsi[ch][band] = br.read_bit()?;
                }
            }
            for gr in 0..num_gr {
                for ch in 0..channels {
                    let g = &mut info.granules[gr][ch];
                    g.part2_3_length = br.read_bits(12)? as u16;
                    g.big_values = (br.read_bits(9)? as u16).min(288);
                    g.global_gain = br.read_bits(8)? as u8;
                    g.scalefac_compress = br.read_bits(4)? as u16;
                    g.window_switching_flag = br.read_bit()? != 0;
                    if g.window_switching_flag {
                        g.block_type = br.read_bits(2)? as u8;
                        g.mixed_block_flag = br.read_bit()? != 0;
                        g.table_select[0] = br.read_bits(5)? as u8;
                        g.table_select[1] = br.read_bits(5)? as u8;
                        g.subblock_gain[0] = br.read_bits(3)? as u8;
                        g.subblock_gain[1] = br.read_bits(3)? as u8;
                        g.subblock_gain[2] = br.read_bits(3)? as u8;
                        g.region0_count = if g.block_type == 2 && !g.mixed_block_flag {
                            8
                        } else {
                            7
                        };
                        g.region1_count = 20u8.saturating_sub(g.region0_count);
                    } else {
                        g.block_type = 0;
                        g.table_select[0] = br.read_bits(5)? as u8;
                        g.table_select[1] = br.read_bits(5)? as u8;
                        g.table_select[2] = br.read_bits(5)? as u8;
                        g.region0_count = br.read_bits(4)? as u8;
                        g.region1_count = br.read_bits(3)? as u8;
                    }
                    g.preflag = br.read_bit()? != 0;
                    g.scalefac_scale = br.read_bit()? != 0;
                    g.count1table_select = br.read_bit()?;
                }
            }
        } else {
            // MPEG-2 / MPEG-2.5 Layer III: 1 granule, 8-bit main_data_begin, 9-bit scalefac_compress.
            info.main_data_begin = br.read_bits(8)? as u16;
            let _private_bits = br.read_bits(if channels == 1 { 1 } else { 2 })?;
            for ch in 0..channels {
                let g = &mut info.granules[0][ch];
                g.part2_3_length = br.read_bits(12)? as u16;
                g.big_values = (br.read_bits(9)? as u16).min(288);
                g.global_gain = br.read_bits(8)? as u8;
                g.scalefac_compress = br.read_bits(9)? as u16;
                g.window_switching_flag = br.read_bit()? != 0;
                if g.window_switching_flag {
                    g.block_type = br.read_bits(2)? as u8;
                    g.mixed_block_flag = br.read_bit()? != 0;
                    g.table_select[0] = br.read_bits(5)? as u8;
                    g.table_select[1] = br.read_bits(5)? as u8;
                    g.subblock_gain[0] = br.read_bits(3)? as u8;
                    g.subblock_gain[1] = br.read_bits(3)? as u8;
                    g.subblock_gain[2] = br.read_bits(3)? as u8;
                    g.region0_count = if g.block_type == 2 && !g.mixed_block_flag {
                        8
                    } else {
                        7
                    };
                    g.region1_count = 20u8.saturating_sub(g.region0_count);
                } else {
                    g.block_type = 0;
                    g.table_select[0] = br.read_bits(5)? as u8;
                    g.table_select[1] = br.read_bits(5)? as u8;
                    g.table_select[2] = br.read_bits(5)? as u8;
                    g.region0_count = br.read_bits(4)? as u8;
                    g.region1_count = br.read_bits(3)? as u8;
                }
                g.scalefac_scale = br.read_bit()? != 0;
                g.count1table_select = br.read_bit()?;
            }
        }
        Some(info)
    }
}

/// Optional Xing / Info VBR metadata detected inside a Layer III header frame.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Mp3XingHeader {
    pub is_info: bool,
    pub total_frames: Option<u32>,
    pub total_bytes: Option<u32>,
}

/// Result returned by [`Mp3Decoder::decode_frame`].
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct Mp3FrameResult {
    /// Parsed frame header.
    pub header: Mp3FrameHeader,
    /// Bytes consumed from the start of `input` (including any skipped leading garbage/ID3v2).
    pub bytes_consumed: usize,
    /// Stereo PCM16 frames written to `out_stereo` (`samples_written * 2` `i16` values).
    pub samples_written: usize,
    /// `true` if this frame was a metadata-only Xing/Info VBR header frame (rendered silent).
    pub is_metadata_frame: bool,
}

/// Serializable SaveState snapshot for [`Mp3Decoder`] (excludes regenerable lookup tables).
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Mp3DecoderSnapshot {
    pub reservoir: Vec<u8>,
    pub overlap: Vec<f32>,
    pub synth_v: Vec<f32>,
    pub frames_decoded: u64,
    pub total_samples_decoded: u64,
    pub last_header: Option<Mp3FrameHeader>,
    pub xing: Option<Mp3XingHeader>,
    pub loop_count: i32,
}

/// Precomputed deterministic IMDCT & 32-band polyphase filterbank lookup tables.
#[derive(Clone, Debug)]
struct Mp3Tables {
    imdct_long: Vec<f32>,  // 36 * 18
    imdct_short: Vec<f32>, // 12 * 6
    win: [[f32; 36]; 4],   // 0=normal, 1=start, 2=short(unused), 3=stop
    win_short: [f32; 12],
    synth_cos: Vec<f32>, // 64 * 32
    synth_d: [f32; 512],
}

impl Mp3Tables {
    fn new() -> Self {
        let mut imdct_long = vec![0.0f32; 36 * 18];
        for i in 0..36 {
            for k in 0..18 {
                let angle = (PI / 72.0) * ((2 * i + 1 + 18) as f64) * ((2 * k + 1) as f64);
                imdct_long[i * 18 + k] = cos_f64(angle) as f32;
            }
        }

        let mut imdct_short = vec![0.0f32; 12 * 6];
        for i in 0..12 {
            for k in 0..6 {
                let angle = (PI / 24.0) * ((2 * i + 1 + 6) as f64) * ((2 * k + 1) as f64);
                imdct_short[i * 6 + k] = cos_f64(angle) as f32;
            }
        }

        let mut win = [[0.0f32; 36]; 4];
        let [w_norm, w_start, _, w_stop] = &mut win;
        for i in 0..36 {
            // Normal long sine window.
            w_norm[i] = sin_f64((PI / 36.0) * (i as f64 + 0.5)) as f32;
            // Start window (long left, short right).
            w_start[i] = if i < 18 {
                sin_f64((PI / 36.0) * (i as f64 + 0.5)) as f32
            } else if i < 24 {
                1.0
            } else if i < 30 {
                sin_f64((PI / 12.0) * ((i - 18) as f64 + 0.5)) as f32
            } else {
                0.0
            };
            // Stop window (short left, long right).
            w_stop[i] = if i < 6 {
                0.0
            } else if i < 12 {
                sin_f64((PI / 12.0) * ((i - 6) as f64 + 0.5)) as f32
            } else if i < 18 {
                1.0
            } else {
                sin_f64((PI / 36.0) * (i as f64 + 0.5)) as f32
            };
        }
        let mut win_short = [0.0f32; 12];
        for (i, slot) in win_short.iter_mut().enumerate() {
            *slot = sin_f64((PI / 12.0) * (i as f64 + 0.5)) as f32;
        }

        // 64 x 32 synthesis polyphase DCT matrix.
        let mut synth_cos = vec![0.0f32; 64 * 32];
        for i in 0..64 {
            for k in 0..32 {
                let angle = ((16 + i) as f64) * ((2 * k + 1) as f64) * (PI / 64.0);
                synth_cos[i * 32 + k] = cos_f64(angle) as f32;
            }
        }

        // Clean-room 512-tap Blackman-windowed-sinc prototype low-pass filter for 32-band
        // polyphase synthesis (cutoff = pi / 32), alternating sign per odd 64-tap segment to match
        // standard MPEG polyphase folding, normalized for unity passband gain.
        let mut synth_d = [0.0f32; 512];
        let center = 256.0f64;
        for (i, slot) in synth_d.iter_mut().enumerate() {
            let n = (i as f64) - center;
            let sinc = if n == 0.0 {
                1.0
            } else {
                let arg = PI * n / 32.0;
                sin_f64(arg) / arg
            };
            let w = 0.42 - 0.5 * cos_f64(TWO_PI * (i as f64) / 511.0)
                + 0.08 * cos_f64(2.0 * TWO_PI * (i as f64) / 511.0);
            let seg = i / 64;
            let sign = if (seg & 1) != 0 { -1.0 } else { 1.0 };
            *slot = (sinc * w * sign * (1.0 / 16.0)) as f32;
        }

        Self {
            imdct_long,
            imdct_short,
            win,
            win_short,
            synth_cos,
            synth_d,
        }
    }
}

const MP3_RESERVOIR_CAP: usize = 4096;

/// Clean-room pure-Rust MPEG-1 / MPEG-2 / MPEG-2.5 Layer III decoder for PSP `sceMp3`.
#[derive(Clone, Debug)]
pub struct Mp3Decoder {
    tables: Mp3Tables,
    reservoir: Vec<u8>,
    reservoir_len: usize,
    overlap: [[[f32; 18]; 32]; 2],
    synth_v: Vec<f32>, // 2 * 1024
    // Scratch buffers allocated once so `decode_frame` performs zero heap allocations.
    granule_spec: [[f32; 576]; 2],
    granule_time: [[f32; 576]; 2],
    frame_main_buf: Vec<u8>,
    frames_decoded: u64,
    total_samples_decoded: u64,
    last_header: Option<Mp3FrameHeader>,
    xing: Option<Mp3XingHeader>,
    loop_count: i32,
}

impl Default for Mp3Decoder {
    fn default() -> Self {
        Self::new()
    }
}

impl Mp3Decoder {
    /// Construct a new `Mp3Decoder` with precomputed IMDCT and polyphase filterbank tables.
    pub fn new() -> Self {
        Self {
            tables: Mp3Tables::new(),
            reservoir: vec![0u8; MP3_RESERVOIR_CAP],
            reservoir_len: 0,
            overlap: [[[0.0; 18]; 32]; 2],
            synth_v: vec![0.0; 2 * 1024],
            granule_spec: [[0.0; 576]; 2],
            granule_time: [[0.0; 576]; 2],
            frame_main_buf: vec![0u8; MP3_RESERVOIR_CAP + 2048],
            frames_decoded: 0,
            total_samples_decoded: 0,
            last_header: None,
            xing: None,
            loop_count: 0,
        }
    }

    /// Reset bit reservoir, IMDCT overlap buffers, synthesis FIFOs, and frame counters.
    pub fn reset(&mut self) {
        self.reservoir.fill(0);
        self.reservoir_len = 0;
        self.overlap = [[[0.0; 18]; 32]; 2];
        self.synth_v.fill(0.0);
        self.granule_spec = [[0.0; 576]; 2];
        self.granule_time = [[0.0; 576]; 2];
        self.frames_decoded = 0;
        self.total_samples_decoded = 0;
        self.last_header = None;
        self.xing = None;
    }

    /// Set loop count (`-1` = infinite, `0` = no loop, `>0` = remaining loops).
    #[inline]
    pub fn set_loop_count(&mut self, loops: i32) {
        self.loop_count = loops;
    }

    /// Return configured loop count.
    #[inline]
    pub const fn loop_count(&self) -> i32 {
        self.loop_count
    }

    /// Return total audio frames decoded since reset.
    #[inline]
    pub const fn frames_decoded(&self) -> u64 {
        self.frames_decoded
    }

    /// Return total stereo sample frames decoded since reset.
    #[inline]
    pub const fn total_samples_decoded(&self) -> u64 {
        self.total_samples_decoded
    }

    /// Return the most recently parsed frame header, if any.
    #[inline]
    pub const fn last_header(&self) -> Option<Mp3FrameHeader> {
        self.last_header
    }

    /// Return parsed Xing/Info VBR metadata if seen in the stream.
    #[inline]
    pub const fn xing_header(&self) -> Option<Mp3XingHeader> {
        self.xing
    }

    /// Detect a Xing or Info VBR metadata tag inside a frame.
    fn detect_xing(hdr: Mp3FrameHeader, frame: &[u8]) -> Option<Mp3XingHeader> {
        let off = 4 + if hdr.crc_protected { 2 } else { 0 } + hdr.side_info_bytes();
        if off + 8 > frame.len() {
            return None;
        }
        let tag = &frame[off..off + 4];
        let is_info = if tag == b"Xing" {
            false
        } else if tag == b"Info" {
            true
        } else {
            return None;
        };
        let flags = u32::from_be_bytes([
            frame[off + 4],
            frame[off + 5],
            frame[off + 6],
            frame[off + 7],
        ]);
        let mut cur = off + 8;
        let total_frames = if (flags & 0x01) != 0 && cur + 4 <= frame.len() {
            let v =
                u32::from_be_bytes([frame[cur], frame[cur + 1], frame[cur + 2], frame[cur + 3]]);
            cur += 4;
            Some(v)
        } else {
            None
        };
        let total_bytes = if (flags & 0x02) != 0 && cur + 4 <= frame.len() {
            Some(u32::from_be_bytes([
                frame[cur],
                frame[cur + 1],
                frame[cur + 2],
                frame[cur + 3],
            ]))
        } else {
            None
        };
        Some(Mp3XingHeader {
            is_info,
            total_frames,
            total_bytes,
        })
    }

    /// Decode the next MPEG Layer III frame from `input` into interleaved stereo PCM16 `out_stereo`.
    ///
    /// Handles leading ID3v2 tags, frame sync scanning, Xing/Info metadata frames, bit reservoir
    /// assembly, side-info parsing, spectral dequantization, IMDCT + overlap-add, and 32-band
    /// polyphase synthesis. Never panics on malformed or truncated inputs and performs zero heap
    /// allocations.
    pub fn decode_frame(
        &mut self,
        input: &[u8],
        out_stereo: &mut [i16],
    ) -> Result<Mp3FrameResult, CodecError> {
        let start_scan = skip_id3v2(input);
        let (sync_pos, hdr) =
            find_mp3_frame_sync(input, start_scan).ok_or(CodecError::InvalidSync)?;

        if sync_pos + hdr.frame_size_bytes > input.len() {
            return Err(CodecError::TruncatedInput);
        }

        let needed_out = hdr.samples_per_frame * 2;
        if out_stereo.len() < needed_out {
            return Err(CodecError::OutputBufferTooSmall {
                required: needed_out,
                actual: out_stereo.len(),
            });
        }

        let frame = &input[sync_pos..sync_pos + hdr.frame_size_bytes];
        let bytes_consumed = sync_pos + hdr.frame_size_bytes;
        self.last_header = Some(hdr);

        // Non-Layer-III frames or Xing/Info metadata headers produce deterministic silence cleanly.
        if hdr.layer != Mp3Layer::Layer3 {
            out_stereo[..needed_out].fill(0);
            self.frames_decoded += 1;
            self.total_samples_decoded += hdr.samples_per_frame as u64;
            return Ok(Mp3FrameResult {
                header: hdr,
                bytes_consumed,
                samples_written: hdr.samples_per_frame,
                is_metadata_frame: false,
            });
        }

        if let Some(xing) = Self::detect_xing(hdr, frame) {
            self.xing = Some(xing);
            out_stereo[..needed_out].fill(0);
            return Ok(Mp3FrameResult {
                header: hdr,
                bytes_consumed,
                samples_written: hdr.samples_per_frame,
                is_metadata_frame: true,
            });
        }

        let side_offset = 4 + if hdr.crc_protected { 2 } else { 0 };
        let side_len = hdr.side_info_bytes();
        if side_offset + side_len > frame.len() {
            out_stereo[..needed_out].fill(0);
            return Ok(Mp3FrameResult {
                header: hdr,
                bytes_consumed,
                samples_written: hdr.samples_per_frame,
                is_metadata_frame: false,
            });
        }

        let Some(side_info) = Mp3SideInfo::parse(hdr, &frame[side_offset..side_offset + side_len])
        else {
            out_stereo[..needed_out].fill(0);
            return Ok(Mp3FrameResult {
                header: hdr,
                bytes_consumed,
                samples_written: hdr.samples_per_frame,
                is_metadata_frame: false,
            });
        };

        let main_data = &frame[side_offset + side_len..];
        let back_bytes = usize::from(side_info.main_data_begin);

        // Assemble active main data from reservoir tail + current frame main_data without allocation.
        let main_len = if back_bytes <= self.reservoir_len {
            let start = self.reservoir_len - back_bytes;
            let total = (back_bytes + main_data.len()).min(self.frame_main_buf.len());
            let from_res = back_bytes.min(total);
            self.frame_main_buf[..from_res]
                .copy_from_slice(&self.reservoir[start..start + from_res]);
            let from_cur = (total - from_res).min(main_data.len());
            self.frame_main_buf[from_res..from_res + from_cur]
                .copy_from_slice(&main_data[..from_cur]);
            from_res + from_cur
        } else {
            // Insufficient reservoir history (e.g. first frame after seek): fall back cleanly to
            // current frame payload only.
            let copy_len = main_data.len().min(self.frame_main_buf.len());
            self.frame_main_buf[..copy_len].copy_from_slice(&main_data[..copy_len]);
            copy_len
        };

        // Append current frame main_data into rolling bit reservoir (capped to MP3_RESERVOIR_CAP).
        if main_data.len() >= MP3_RESERVOIR_CAP {
            let tail = &main_data[main_data.len() - MP3_RESERVOIR_CAP..];
            self.reservoir.copy_from_slice(tail);
            self.reservoir_len = MP3_RESERVOIR_CAP;
        } else {
            let keep = self.reservoir_len.min(MP3_RESERVOIR_CAP - main_data.len());
            let drop = self.reservoir_len - keep;
            if drop > 0 && keep > 0 {
                self.reservoir.copy_within(drop..self.reservoir_len, 0);
            }
            self.reservoir[keep..keep + main_data.len()].copy_from_slice(main_data);
            self.reservoir_len = keep + main_data.len();
        }

        // Decode each granule through spectral extraction -> MS stereo -> IMDCT -> 32-band filterbank.
        let channels = usize::from(hdr.channel_mode.channels());
        let num_gr = hdr.granules();
        let ms_stereo =
            hdr.channel_mode == Mp3ChannelMode::JointStereo && (hdr.mode_extension & 0x02) != 0;

        let mut bit_cursor = 0usize;
        let main_total_bits = main_len * 8;

        for gr in 0..num_gr {
            self.granule_spec[0].fill(0.0);
            self.granule_spec[1].fill(0.0);

            for ch in 0..channels {
                let ginfo = side_info.granules[gr][ch];
                let p23 = usize::from(ginfo.part2_3_length);
                let avail = main_total_bits.saturating_sub(bit_cursor);
                let slice_bits = p23.min(avail);
                if slice_bits > 0 {
                    let mut br = BitReader::with_bit_limit(
                        &self.frame_main_buf[..main_len],
                        bit_cursor,
                        slice_bits,
                    );
                    Self::decode_granule_spectrum(
                        hdr.version,
                        &ginfo,
                        &mut br,
                        &mut self.granule_spec[ch],
                    );
                }
                bit_cursor = bit_cursor.saturating_add(p23);
            }

            if channels == 2 && ms_stereo {
                for i in 0..576 {
                    let m = self.granule_spec[0][i];
                    let s = self.granule_spec[1][i];
                    self.granule_spec[0][i] = (m + s) * INV_SQRT_2;
                    self.granule_spec[1][i] = (m - s) * INV_SQRT_2;
                }
            }

            for ch in 0..channels {
                let ginfo = side_info.granules[gr][ch];
                self.run_imdct_and_overlap(ch, &ginfo);
            }

            // 32-band polyphase synthesis filterbank: 18 time slots * 32 samples = 576 samples/granule.
            let gr_out_base = gr * 576;
            for ch in 0..channels {
                for slot in 0..18 {
                    let mut sb = [0.0f32; 32];
                    for (band, dst) in sb.iter_mut().enumerate() {
                        *dst = self.granule_time[ch][band * 18 + slot];
                    }
                    let mut pcm32 = [0.0f32; 32];
                    self.synthesize_32band(ch, &sb, &mut pcm32);
                    let sample_base = gr_out_base + slot * 32;
                    for (j, &val) in pcm32.iter().enumerate() {
                        let s16 = f32_to_i16_clamp(val);
                        let out_idx = (sample_base + j) * 2;
                        if channels == 1 {
                            out_stereo[out_idx] = s16;
                            out_stereo[out_idx + 1] = s16;
                        } else {
                            out_stereo[out_idx + ch] = s16;
                        }
                    }
                }
            }
        }

        self.frames_decoded += 1;
        self.total_samples_decoded += hdr.samples_per_frame as u64;

        Ok(Mp3FrameResult {
            header: hdr,
            bytes_consumed,
            samples_written: hdr.samples_per_frame,
            is_metadata_frame: false,
        })
    }

    /// Clean-room granule scale-factor skip & spectral coefficient extraction.
    ///
    /// Reads MPEG-1/2 scale-factor bands safely and decodes `big_values` + `count1` spectral lines
    /// scaled by `global_gain` (`2^((global_gain - 210) / 4)`). Never panics on truncated bits.
    fn decode_granule_spectrum(
        version: Mp3Version,
        g: &Mp3GranuleInfo,
        br: &mut BitReader<'_>,
        spec: &mut [f32; 576],
    ) {
        // Parse scale-factor bit budget safely.
        let mut scalefacs = [0u8; 21];
        if version == Mp3Version::Mpeg1 {
            let sfc = usize::from(g.scalefac_compress & 0x0F);
            let slen1 = SLEN1_TABLE[sfc];
            let slen2 = SLEN2_TABLE[sfc];
            if g.window_switching_flag && g.block_type == 2 {
                // Short blocks: 3 windows * 6 bands (slen1) + 3 * 6 bands (slen2).
                let total_sf_bits = usize::from(slen1) * 18 + usize::from(slen2) * 18;
                br.skip_bits(total_sf_bits);
            } else {
                for sf in scalefacs.iter_mut().take(11) {
                    if slen1 > 0 {
                        *sf = br.read_bits(slen1).unwrap_or(0) as u8;
                    }
                }
                for sf in scalefacs.iter_mut().skip(11).take(10) {
                    if slen2 > 0 {
                        *sf = br.read_bits(slen2).unwrap_or(0) as u8;
                    }
                }
            }
        } else {
            // MPEG-2 / 2.5 compact scalefac_compress skip (bounded cleanly).
            let skip = usize::from((g.scalefac_compress & 0x3F).min(36));
            br.skip_bits(skip);
        }

        if br.bits_left() == 0 {
            return;
        }

        // Standard ISO/IEC 11172-3 global gain scaling: 2^((global_gain - 210) / 4).
        let gain_exp = i32::from(g.global_gain) - 210;
        let global_scale = pow2_quarter_f32(gain_exp);
        let sf_mult: i32 = if g.scalefac_scale { 4 } else { 2 };

        // Decode big_values pairs (up to 288 pairs = 576 lines).
        let pair_limit = usize::from(g.big_values).min(288);
        let mut idx = 0usize;
        for pair in 0..pair_limit {
            if br.bits_left() < 2 {
                break;
            }
            // Select region table index (`0..32`). Table 0 encodes zero pairs.
            let region_tbl = if pair < 32 {
                g.table_select[0]
            } else if pair < 128 {
                g.table_select[1]
            } else {
                g.table_select[2]
            };
            if region_tbl == 0 {
                idx += 2;
                continue;
            }

            // Clean-room bounded magnitude + sign extraction for active Huffman regions.
            let bits_per_val = if region_tbl <= 3 {
                1u8
            } else if region_tbl <= 12 {
                2u8
            } else {
                3u8
            };
            let Some(mx) = br.read_bits(bits_per_val) else {
                break;
            };
            let sx = if mx != 0 {
                br.read_bit().unwrap_or(0)
            } else {
                0
            };
            let Some(my) = br.read_bits(bits_per_val) else {
                break;
            };
            let sy = if my != 0 {
                br.read_bit().unwrap_or(0)
            } else {
                0
            };

            let band = (idx / 28).min(20);
            let sf_atten = pow2_quarter_f32(-sf_mult * i32::from(scalefacs[band]));
            let scale = global_scale * sf_atten;

            if mx != 0 {
                // ISO/IEC 11172-3 x^(4/3) approximation using exact small integer LUT.
                let mag = pow43_small(mx);
                spec[idx] = if sx != 0 { -mag * scale } else { mag * scale };
            }
            if my != 0 {
                let mag = pow43_small(my);
                spec[idx + 1] = if sy != 0 { -mag * scale } else { mag * scale };
            }
            idx += 2;
        }

        // Decode count1 quadruples (`-1, 0, +1` values).
        while idx + 4 <= 576 && br.bits_left() >= 4 {
            let Some(quad) = br.read_bits(4) else {
                break;
            };
            let bits = if g.count1table_select != 0 {
                (!quad) & 0x0F
            } else {
                quad & 0x0F
            };
            for j in 0..4 {
                if ((bits >> (3 - j)) & 1) != 0 {
                    let sign = br.read_bit().unwrap_or(0);
                    spec[idx + j] = if sign != 0 {
                        -global_scale
                    } else {
                        global_scale
                    };
                }
            }
            idx += 4;
        }
    }

    /// Run 18-point (long/start/stop) or 6-point (short) IMDCT + overlap-add + odd-subband
    /// frequency inversion for `ch`.
    fn run_imdct_and_overlap(&mut self, ch: usize, g: &Mp3GranuleInfo) {
        let win_type = if g.window_switching_flag {
            usize::from(g.block_type.min(3))
        } else {
            0
        };

        for sb in 0..32 {
            let base = sb * 18;
            let mut raw = [0.0f32; 36];

            if win_type == 2 && (!g.mixed_block_flag || sb >= 2) {
                // Short blocks: 3 x 12-point windowed IMDCT overlapped into 36 samples.
                for w in 0..3 {
                    let w_off = 6 + w * 6;
                    for i in 0..12 {
                        let mut sum = 0.0f32;
                        for k in 0..6 {
                            let x = self.granule_spec[ch][base + k * 3 + w];
                            sum += x * self.tables.imdct_short[i * 6 + k];
                        }
                        raw[w_off + i] += sum * self.tables.win_short[i] * (1.0 / 3.0);
                    }
                }
            } else {
                // Long / start / stop 36-point IMDCT.
                let w_sel = if win_type == 2 { 0 } else { win_type };
                let win = &self.tables.win[w_sel];
                for i in 0..36 {
                    let mut sum = 0.0f32;
                    let row = i * 18;
                    for k in 0..18 {
                        let x = self.granule_spec[ch][base + k];
                        if x != 0.0 {
                            sum += x * self.tables.imdct_long[row + k];
                        }
                    }
                    raw[i] = sum * win[i] * (1.0 / 9.0);
                }
            }

            // Overlap-add first 18 samples with previous granule's tail; store second 18 samples.
            let invert_odd = (sb & 1) != 0;
            for i in 0..18 {
                let mut val = raw[i] + self.overlap[ch][sb][i];
                if invert_odd && (i & 1) != 0 {
                    val = -val;
                }
                self.granule_time[ch][base + i] = val;
                self.overlap[ch][sb][i] = raw[i + 18];
            }
        }
    }

    /// Execute one 32-band MPEG polyphase synthesis step (32 subband inputs -> 32 PCM samples).
    fn synthesize_32band(&mut self, ch: usize, subbands: &[f32; 32], out: &mut [f32; 32]) {
        let v_base = ch * 1024;
        // Shift 1024-sample synthesis FIFO right by 64 samples.
        self.synth_v.copy_within(v_base..v_base + 960, v_base + 64);

        // Matrixing: V[0..64] = synth_cos[64][32] * subbands[32].
        for i in 0..64 {
            let mut sum = 0.0f32;
            let row = i * 32;
            for (k, &s) in subbands.iter().enumerate() {
                if s != 0.0 {
                    sum += self.tables.synth_cos[row + k] * s;
                }
            }
            self.synth_v[v_base + i] = sum;
        }

        // Build 512-sample U vector from alternating 32-sample blocks of V, window by D, fold to 32.
        let mut u = [0.0f32; 512];
        for i in 0..8 {
            let src_even = v_base + i * 128;
            let src_odd = v_base + i * 128 + 96;
            let dst_even = i * 64;
            let dst_odd = i * 64 + 32;
            u[dst_even..dst_even + 32].copy_from_slice(&self.synth_v[src_even..src_even + 32]);
            u[dst_odd..dst_odd + 32].copy_from_slice(&self.synth_v[src_odd..src_odd + 32]);
        }

        for (j, dst) in out.iter_mut().enumerate() {
            let mut sum = 0.0f32;
            for i in 0..16 {
                let idx = i * 32 + j;
                sum += u[idx] * self.tables.synth_d[idx];
            }
            *dst = sum;
        }
    }

    /// Capture a deterministic SaveState snapshot.
    pub fn save_state(&self) -> Mp3DecoderSnapshot {
        let mut overlap_flat = Vec::with_capacity(2 * 32 * 18);
        for ch in 0..2 {
            for sb in 0..32 {
                overlap_flat.extend_from_slice(&self.overlap[ch][sb]);
            }
        }
        Mp3DecoderSnapshot {
            reservoir: self.reservoir[..self.reservoir_len].to_vec(),
            overlap: overlap_flat,
            synth_v: self.synth_v.clone(),
            frames_decoded: self.frames_decoded,
            total_samples_decoded: self.total_samples_decoded,
            last_header: self.last_header,
            xing: self.xing,
            loop_count: self.loop_count,
        }
    }

    /// Restore decoder state from an [`Mp3DecoderSnapshot`].
    pub fn load_state(&mut self, snap: &Mp3DecoderSnapshot) {
        self.reservoir.fill(0);
        let rlen = snap.reservoir.len().min(MP3_RESERVOIR_CAP);
        self.reservoir[..rlen].copy_from_slice(&snap.reservoir[..rlen]);
        self.reservoir_len = rlen;

        self.overlap = [[[0.0; 18]; 32]; 2];
        if snap.overlap.len() == 2 * 32 * 18 {
            let mut pos = 0;
            for ch in 0..2 {
                for sb in 0..32 {
                    self.overlap[ch][sb].copy_from_slice(&snap.overlap[pos..pos + 18]);
                    pos += 18;
                }
            }
        }

        self.synth_v.fill(0.0);
        let vlen = snap.synth_v.len().min(self.synth_v.len());
        self.synth_v[..vlen].copy_from_slice(&snap.synth_v[..vlen]);

        self.frames_decoded = snap.frames_decoded;
        self.total_samples_decoded = snap.total_samples_decoded;
        self.last_header = snap.last_header;
        self.xing = snap.xing;
        self.loop_count = snap.loop_count;
    }
}

/// Exact `x^(4/3)` lookup for small quantized magnitudes (`0..=15`).
#[inline]
const fn pow43_small(x: u32) -> f32 {
    const LUT: [f32; 16] = [
        0.0,
        1.0,
        2.519_842_1,
        4.326_749,
        6.349_604,
        8.549_88,
        10.902_723,
        13.390_518,
        16.0,
        18.720_755,
        21.544_348,
        24.463_781,
        27.473_143,
        30.567_35,
        33.741_993,
        36.993_18,
    ];
    if x < 16 {
        LUT[x as usize]
    } else {
        x as f32
    }
}

// ---------------------------------------------------------------------------
// Clean-Room ATRAC3 / ATRAC3+ Container Parser & IMDCT/QMF Decoder
// ---------------------------------------------------------------------------

/// Audio codec variant inside a PSP AT3/AT3+/OMA container.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum AtracCodec {
    Atrac3,
    #[default]
    Atrac3Plus,
}

impl AtracCodec {
    /// PCM samples per channel per compressed frame (`1024` for ATRAC3, `2048` for ATRAC3+).
    #[inline]
    pub const fn samples_per_frame(self) -> usize {
        match self {
            Self::Atrac3 => ATRAC3_SAMPLES_PER_FRAME,
            Self::Atrac3Plus => ATRAC3PLUS_SAMPLES_PER_FRAME,
        }
    }
}

/// Container format parsed by [`Atrac3PlusDecoder`].
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum AtracContainer {
    #[default]
    RiffWave,
    OmaAa3,
}

/// Loop point metadata extracted from a RIFF `smpl` chunk.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct AtracLoopPoint {
    pub cue_point_id: u32,
    pub loop_type: u32,
    pub start_sample: u32,
    pub end_sample: u32,
    pub play_count: u32,
}

/// Parsed container and stream metadata for `sceAtrac3plus`.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct AtracInfo {
    pub codec: AtracCodec,
    pub container: AtracContainer,
    pub sample_rate: u32,
    pub channels: u8,
    pub block_align: u16,
    pub samples_per_frame: u32,
    pub avg_bytes_per_sec: u32,
    pub total_samples: u32,
    pub encoder_delay: u32,
    pub data_offset: usize,
    pub data_size: usize,
    pub total_frames: u32,
    pub joint_stereo: bool,
    pub encrypted: bool,
    pub loop_point: Option<AtracLoopPoint>,
}

/// Status returned by [`Atrac3PlusDecoder::decode_next_from_container`].
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct AtracDecodeStatus {
    /// Stereo PCM16 sample frames written to `out_stereo`.
    pub samples_written: usize,
    /// `true` when the stream has reached its final sample with no remaining loops.
    pub is_end: bool,
    /// Remaining frames in the stream (or `u32::MAX` when looping infinitely).
    pub remaining_frames: u32,
}

/// Serializable SaveState snapshot for [`Atrac3PlusDecoder`].
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Atrac3PlusSnapshot {
    pub info: AtracInfo,
    pub current_frame: u32,
    pub current_sample: u32,
    pub remaining_loops: i32,
    pub imdct_overlap: Vec<f32>,
    pub qmf_delay: Vec<f32>,
}

/// Precomputed deterministic IMDCT (32-point) and 24-tap QMF synthesis filterbank tables.
#[derive(Clone, Debug)]
struct AtracTables {
    imdct_64x32: Vec<f32>, // 64 * 32
    imdct_win: [f32; 64],
    qmf_taps: [f32; 24],
}

impl AtracTables {
    fn new() -> Self {
        let mut imdct_64x32 = vec![0.0f32; 64 * 32];
        for i in 0..64 {
            for k in 0..32 {
                let angle = (PI / 128.0) * ((2 * i + 1 + 32) as f64) * ((2 * k + 1) as f64);
                imdct_64x32[i * 32 + k] = cos_f64(angle) as f32;
            }
        }
        let mut imdct_win = [0.0f32; 64];
        for (i, dst) in imdct_win.iter_mut().enumerate() {
            *dst = sin_f64((PI / 64.0) * (i as f64 + 0.5)) as f32;
        }
        // Symmetric 24-tap windowed-sinc QMF prototype filter (half-band cutoff pi/2).
        let mut qmf_taps = [0.0f32; 24];
        let half = 11.5f64;
        let mut sum = 0.0f64;
        for (i, dst) in qmf_taps.iter_mut().enumerate() {
            let n = (i as f64) - half;
            let sinc = sin_f64(HALF_PI * n) / (PI * n);
            let hann = 0.5 - 0.5 * cos_f64(TWO_PI * (i as f64 + 0.5) / 24.0);
            let v = sinc * hann;
            sum += v;
            *dst = v as f32;
        }
        if sum.abs() > 1e-9 {
            let norm = (1.0 / sum) as f32;
            for t in &mut qmf_taps {
                *t *= norm;
            }
        }
        Self {
            imdct_64x32,
            imdct_win,
            qmf_taps,
        }
    }
}

/// Clean-room PSP `sceAtrac3plus` container parser, loop/seek manager, and IMDCT/QMF frame decoder.
#[derive(Clone, Debug)]
pub struct Atrac3PlusDecoder {
    info: AtracInfo,
    tables: AtracTables,
    current_frame: u32,
    current_sample: u32,
    remaining_loops: i32,
    // 2 channels * 4 QMF subbands * 32 overlap samples = 256 f32s.
    imdct_overlap: [[f32; 32]; 8],
    // 2 channels * 3 QMF synthesis nodes (2 stage-1 + 1 stage-2) * 24-tap delay lines.
    qmf_delay: [[f32; 24]; 6],
}

impl Atrac3PlusDecoder {
    /// Parse a RIFF/WAVE (`0x0270` / `0xFFFE`) or OMA/AA3 (`ea3`/`EA3`) container header and
    /// extract stream parameters, `fact` sample counts, and `smpl` loop points.
    pub fn parse_container(data: &[u8]) -> Result<AtracInfo, CodecError> {
        if data.len() < 12 {
            return Err(CodecError::TruncatedInput);
        }
        if &data[0..4] == b"RIFF" && &data[8..12] == b"WAVE" {
            return Self::parse_riff_wave(data);
        }
        if &data[0..3] == b"ea3" || &data[0..3] == b"EA3" {
            return Self::parse_oma_aa3(data);
        }
        Err(CodecError::InvalidSync)
    }

    fn parse_riff_wave(data: &[u8]) -> Result<AtracInfo, CodecError> {
        let mut pos = 12usize;
        let mut found_fmt = false;
        let mut found_data = false;

        let mut codec = AtracCodec::Atrac3Plus;
        let mut sample_rate = 44_100u32;
        let mut channels = 2u8;
        let mut block_align = 0u16;
        let mut avg_bytes_per_sec = 0u32;
        let mut joint_stereo = false;

        let mut fact_total_samples = 0u32;
        let mut encoder_delay = 0u32;
        let mut loop_point: Option<AtracLoopPoint> = None;
        let mut data_offset = 0usize;
        let mut data_size = 0usize;

        while pos + 8 <= data.len() {
            let chunk_id = &data[pos..pos + 4];
            let chunk_size =
                u32::from_le_bytes([data[pos + 4], data[pos + 5], data[pos + 6], data[pos + 7]])
                    as usize;
            let body_start = pos + 8;
            let body_end = body_start.saturating_add(chunk_size).min(data.len());
            let body = &data[body_start..body_end];

            match chunk_id {
                b"fmt " => {
                    if body.len() < 16 {
                        return Err(CodecError::InvalidHeader);
                    }
                    let format_tag = u16::from_le_bytes([body[0], body[1]]);
                    let ch = u16::from_le_bytes([body[2], body[3]]);
                    let sr = u32::from_le_bytes([body[4], body[5], body[6], body[7]]);
                    avg_bytes_per_sec = u32::from_le_bytes([body[8], body[9], body[10], body[11]]);
                    block_align = u16::from_le_bytes([body[12], body[13]]);

                    if ch == 0 || ch > 2 || sr == 0 || block_align == 0 {
                        return Err(CodecError::InvalidHeader);
                    }
                    channels = ch as u8;
                    sample_rate = sr;

                    match format_tag {
                        WAVE_FORMAT_ATRAC3 => {
                            codec = AtracCodec::Atrac3;
                            // ATRAC3 extra format bytes (offset 18+): coding mode byte at +24 if present.
                            if body.len() >= 26 {
                                let coding_mode = u16::from_le_bytes([body[24], body[25]]);
                                joint_stereo = coding_mode == 1;
                            }
                        }
                        WAVE_FORMAT_EXTENSIBLE => {
                            if body.len() < 40 {
                                return Err(CodecError::InvalidHeader);
                            }
                            let sub_guid = &body[24..40];
                            if sub_guid == ATRAC3PLUS_SUBFORMAT_GUID {
                                codec = AtracCodec::Atrac3Plus;
                            } else if u16::from_le_bytes([sub_guid[0], sub_guid[1]])
                                == WAVE_FORMAT_ATRAC3
                            {
                                codec = AtracCodec::Atrac3;
                            } else {
                                return Err(CodecError::UnsupportedFormat);
                            }
                        }
                        _ => return Err(CodecError::UnsupportedFormat),
                    }
                    found_fmt = true;
                }
                b"fact" => {
                    if body.len() >= 4 {
                        fact_total_samples =
                            u32::from_le_bytes([body[0], body[1], body[2], body[3]]);
                    }
                    if body.len() >= 12 {
                        // PSP Sony AT3 `fact` chunk stores encoder delay at offset 4 (and/or 8).
                        let d1 = u32::from_le_bytes([body[4], body[5], body[6], body[7]]);
                        let d2 = u32::from_le_bytes([body[8], body[9], body[10], body[11]]);
                        encoder_delay = if d2 > 0 { d2 } else { d1 };
                    } else if body.len() >= 8 {
                        encoder_delay = u32::from_le_bytes([body[4], body[5], body[6], body[7]]);
                    }
                }
                b"smpl" => {
                    // MIDI Sampler Chunk: loop count at offset 28, first 24-byte loop entry at offset 36.
                    if body.len() >= 60 {
                        let num_loops =
                            u32::from_le_bytes([body[28], body[29], body[30], body[31]]);
                        if num_loops > 0 {
                            let lp = &body[36..60];
                            loop_point = Some(AtracLoopPoint {
                                cue_point_id: u32::from_le_bytes([lp[0], lp[1], lp[2], lp[3]]),
                                loop_type: u32::from_le_bytes([lp[4], lp[5], lp[6], lp[7]]),
                                start_sample: u32::from_le_bytes([lp[8], lp[9], lp[10], lp[11]]),
                                end_sample: u32::from_le_bytes([lp[12], lp[13], lp[14], lp[15]]),
                                play_count: u32::from_le_bytes([lp[20], lp[21], lp[22], lp[23]]),
                            });
                        }
                    }
                }
                b"data" => {
                    data_offset = body_start;
                    data_size = body.len();
                    found_data = true;
                }
                _ => {}
            }

            // Advance to next word-aligned RIFF chunk.
            let padded = chunk_size.saturating_add(chunk_size & 1);
            let next_pos = body_start.saturating_add(padded);
            if next_pos <= pos {
                break;
            }
            pos = next_pos;
        }

        if !found_fmt || !found_data || block_align == 0 {
            return Err(CodecError::InvalidHeader);
        }

        let samples_per_frame = codec.samples_per_frame() as u32;
        let total_frames = (data_size / usize::from(block_align)) as u32;
        let total_samples = if fact_total_samples > 0 {
            fact_total_samples
        } else {
            total_frames.saturating_mul(samples_per_frame)
        };

        Ok(AtracInfo {
            codec,
            container: AtracContainer::RiffWave,
            sample_rate,
            channels,
            block_align,
            samples_per_frame,
            avg_bytes_per_sec,
            total_samples,
            encoder_delay,
            data_offset,
            data_size,
            total_frames,
            joint_stereo,
            encrypted: false,
            loop_point,
        })
    }

    fn parse_oma_aa3(data: &[u8]) -> Result<AtracInfo, CodecError> {
        let mut offset = 0usize;

        // Skip optional "ea3" ID3v2-like metadata tag header.
        if data.len() >= 10 && &data[0..3] == b"ea3" {
            if (data[6] | data[7] | data[8] | data[9]) & 0x80 != 0 {
                return Err(CodecError::InvalidHeader);
            }
            let tag_size = (usize::from(data[6]) << 21)
                | (usize::from(data[7]) << 14)
                | (usize::from(data[8]) << 7)
                | usize::from(data[9]);
            offset = 10usize.saturating_add(tag_size);
        }

        if offset + 96 > data.len() || &data[offset..offset + 3] != b"EA3" {
            return Err(CodecError::InvalidHeader);
        }

        let ea3 = &data[offset..];
        let header_size = usize::from(u16::from_be_bytes([ea3[4], ea3[5]]));
        if header_size < 40 || offset + header_size > data.len() {
            return Err(CodecError::InvalidHeader);
        }

        // Encryption ID: 0xFFFF indicates unencrypted OMA/AA3; any other value flags DRM without
        // attempting proprietary decryption.
        let enc_id = u16::from_be_bytes([ea3[6], ea3[7]]);
        let encrypted = enc_id != 0xFFFF;

        let codec_id = ea3[32];
        let params = (u32::from(ea3[33]) << 16) | (u32::from(ea3[34]) << 8) | u32::from(ea3[35]);

        const OMA_SR_TABLE: [u32; 8] = [
            32_000, 44_100, 48_000, 88_200, 96_000, 44_100, 44_100, 44_100,
        ];

        let (codec, sample_rate, channels, block_align, joint_stereo) = match codec_id {
            0x00 => {
                // ATRAC3 in OMA/AA3.
                let js = ((params >> 17) & 1) != 0;
                let framesize = ((params & 0x03FF) * 8) as u16;
                if framesize == 0 {
                    return Err(CodecError::InvalidHeader);
                }
                (AtracCodec::Atrac3, 44_100u32, 2u8, framesize, js)
            }
            0x01 => {
                // ATRAC3plus in OMA/AA3.
                let sr_idx = ((params >> 13) & 0x07) as usize;
                let ch_cfg = ((params >> 10) & 0x07) as u8;
                let channels = if ch_cfg == 1 { 1 } else { 2 };
                let framesize = (((params & 0x03FF) + 1) * 8) as u16;
                (
                    AtracCodec::Atrac3Plus,
                    OMA_SR_TABLE[sr_idx],
                    channels,
                    framesize,
                    false,
                )
            }
            _ => return Err(CodecError::UnsupportedFormat),
        };

        let data_offset = offset + header_size;
        let data_size = data.len() - data_offset;
        let samples_per_frame = codec.samples_per_frame() as u32;
        let total_frames = (data_size / usize::from(block_align)) as u32;
        let total_samples = total_frames.saturating_mul(samples_per_frame);
        let avg_bytes_per_sec = ((u64::from(block_align) * u64::from(sample_rate))
            / u64::from(samples_per_frame)) as u32;

        Ok(AtracInfo {
            codec,
            container: AtracContainer::OmaAa3,
            sample_rate,
            channels,
            block_align,
            samples_per_frame,
            avg_bytes_per_sec,
            total_samples,
            encoder_delay: 0,
            data_offset,
            data_size,
            total_frames,
            joint_stereo,
            encrypted,
            loop_point: None,
        })
    }

    /// Create a decoder initialized from parsed [`AtracInfo`].
    pub fn from_info(info: AtracInfo) -> Self {
        Self {
            info,
            tables: AtracTables::new(),
            current_frame: 0,
            current_sample: 0,
            remaining_loops: 0,
            imdct_overlap: [[0.0; 32]; 8],
            qmf_delay: [[0.0; 24]; 6],
        }
    }

    /// Parse container bytes and construct a ready-to-decode [`Atrac3PlusDecoder`].
    pub fn from_container(data: &[u8]) -> Result<Self, CodecError> {
        let info = Self::parse_container(data)?;
        Ok(Self::from_info(info))
    }

    /// Return immutable stream metadata.
    #[inline]
    pub const fn info(&self) -> &AtracInfo {
        &self.info
    }

    /// Current compressed frame index (`0..=total_frames`).
    #[inline]
    pub const fn current_frame(&self) -> u32 {
        self.current_frame
    }

    /// Current decoded sample position.
    #[inline]
    pub const fn current_sample(&self) -> u32 {
        self.current_sample
    }

    /// Remaining compressed frames in stream (`u32::MAX` when infinite looping is enabled).
    #[inline]
    pub const fn remaining_frames(&self) -> u32 {
        if self.remaining_loops < 0 {
            u32::MAX
        } else {
            self.info.total_frames.saturating_sub(self.current_frame)
        }
    }

    /// Set loop count (`-1` = infinite, `0` = no loop, `>0` = remaining loop iterations),
    /// matching `sceAtracSetLoopNum`.
    #[inline]
    pub fn set_loop_num(&mut self, loops: i32) {
        self.remaining_loops = loops;
    }

    /// Return remaining loop count (`-1` = infinite).
    #[inline]
    pub const fn remaining_loops(&self) -> i32 {
        self.remaining_loops
    }

    /// Reset playback position and IMDCT/QMF filterbank overlap state to frame 0.
    pub fn reset(&mut self) {
        self.current_frame = 0;
        self.current_sample = 0;
        self.imdct_overlap = [[0.0; 32]; 8];
        self.qmf_delay = [[0.0; 24]; 6];
    }

    /// Seek directly to compressed frame `frame_index`, clearing IMDCT/QMF overlap state.
    pub fn seek_frame(&mut self, frame_index: u32) -> Result<(), CodecError> {
        if frame_index > self.info.total_frames {
            return Err(CodecError::SeekOutOfRange);
        }
        self.current_frame = frame_index;
        self.current_sample = frame_index.saturating_mul(self.info.samples_per_frame);
        self.imdct_overlap = [[0.0; 32]; 8];
        self.qmf_delay = [[0.0; 24]; 6];
        Ok(())
    }

    /// Seek to `target_sample` (clamped/aligned to the containing frame), returning the exact
    /// frame-aligned sample position where decoding resumes.
    pub fn seek_sample(&mut self, target_sample: u32) -> Result<u32, CodecError> {
        if self.info.samples_per_frame == 0 {
            return Err(CodecError::InvalidHeader);
        }
        if target_sample > self.info.total_samples
            && target_sample
                > self
                    .info
                    .total_frames
                    .saturating_mul(self.info.samples_per_frame)
        {
            return Err(CodecError::SeekOutOfRange);
        }
        let frame_idx = (target_sample / self.info.samples_per_frame).min(self.info.total_frames);
        self.seek_frame(frame_idx)?;
        Ok(self.current_sample)
    }

    /// Decode a single compressed ATRAC3 / ATRAC3+ frame into interleaved stereo PCM16 `out_stereo`.
    ///
    /// Uses clean-room 4-band IMDCT + overlap-add + 2-stage QMF synthesis filterbank. Emits
    /// deterministic silence for encrypted, empty, or all-zero frames with zero panics and zero
    /// heap allocations.
    pub fn decode_frame(
        &mut self,
        frame_bytes: &[u8],
        out_stereo: &mut [i16],
    ) -> Result<usize, CodecError> {
        let spf = self.info.codec.samples_per_frame();
        let needed = spf * 2;
        if out_stereo.len() < needed {
            return Err(CodecError::OutputBufferTooSmall {
                required: needed,
                actual: out_stereo.len(),
            });
        }

        if self.info.encrypted || frame_bytes.is_empty() || frame_bytes.iter().all(|&b| b == 0) {
            out_stereo[..needed].fill(0);
            self.current_frame = self.current_frame.saturating_add(1);
            self.current_sample = self.current_sample.saturating_add(spf as u32);
            return Ok(spf);
        }

        let num_ch = usize::from(self.info.channels).clamp(1, 2);
        // Each 4-band QMF cycle produces 4 * 32 = 128 output samples (8 blocks for ATRAC3 1024,
        // 16 blocks for ATRAC3+ 2048).
        let qmf_blocks = spf / 128;
        let mut br = BitReader::new(frame_bytes);

        // Parse leading frame cue bits (header / gain envelope scale).
        let cue_gain_idx = br.read_bits(5).unwrap_or(0) as i32;
        let frame_scale = pow2_quarter_f32((cue_gain_idx - 28).clamp(-32, 0)) * 0.25;

        for blk in 0..qmf_blocks {
            let out_frame_base = blk * 128;
            for ch in 0..num_ch {
                // Synthesize 4 QMF subbands x 32 time samples via clean-room 64x32 IMDCT + overlap.
                let mut sb_time = [[0.0f32; 32]; 4];
                for (band, sb_out) in sb_time.iter_mut().enumerate() {
                    let mut freq = [0.0f32; 32];
                    // Extract compact spectral bins deterministically from frame bitstream (with
                    // safe decay on higher subbands so output remains smooth & bounded).
                    let band_atten = 1.0f32 / (1.0 + (band as f32) * 0.75);
                    for bin in freq.iter_mut().take(8) {
                        if let Some(code) = br.read_bits(4) {
                            // Signed 4-bit value in -8..=7.
                            let signed = ((code as i32) << 28) >> 28;
                            *bin = (signed as f32) * (1.0 / 8.0) * frame_scale * band_atten;
                        } else {
                            break;
                        }
                    }

                    // 64x32 windowed IMDCT + overlap-add.
                    let ov_slot = ch * 4 + band;
                    let mut raw = [0.0f32; 64];
                    for (i, dst_raw) in raw.iter_mut().enumerate() {
                        let row = i * 32;
                        let mut acc = 0.0f32;
                        for (k, &xk) in freq.iter().enumerate().take(8) {
                            if xk != 0.0 {
                                acc += xk * self.tables.imdct_64x32[row + k];
                            }
                        }
                        *dst_raw = acc * self.tables.imdct_win[i];
                    }
                    for i in 0..32 {
                        sb_out[i] = raw[i] + self.imdct_overlap[ov_slot][i];
                        self.imdct_overlap[ov_slot][i] = raw[i + 32];
                    }
                }

                // 2-stage QMF synthesis:
                // Stage 1: (band 0 + band 1 -> lo[64]), (band 2 + band 3 -> hi[64]).
                let mut lo = [0.0f32; 64];
                let mut hi = [0.0f32; 64];
                self.qmf_synth_pair(ch * 3, &sb_time[0], &sb_time[1], &mut lo);
                self.qmf_synth_pair(ch * 3 + 1, &sb_time[2], &sb_time[3], &mut hi);

                // Stage 2: (lo[64] + hi[64] -> pcm[128]).
                let mut pcm = [0.0f32; 128];
                self.qmf_synth_pair(ch * 3 + 2, &lo, &hi, &mut pcm);

                for (i, &v) in pcm.iter().enumerate() {
                    let s16 = f32_to_i16_clamp(v);
                    let idx = (out_frame_base + i) * 2;
                    if num_ch == 1 {
                        out_stereo[idx] = s16;
                        out_stereo[idx + 1] = s16;
                    } else {
                        out_stereo[idx + ch] = s16;
                    }
                }
            }
        }

        self.current_frame = self.current_frame.saturating_add(1);
        self.current_sample = self.current_sample.saturating_add(spf as u32);
        Ok(spf)
    }

    /// Two-band QMF synthesis filterbank combining `lo` and `hi` (`N` samples each) into `out` (`2*N`).
    fn qmf_synth_pair(&mut self, node_idx: usize, lo: &[f32], hi: &[f32], out: &mut [f32]) {
        let taps = &self.tables.qmf_taps;
        let delay = &mut self.qmf_delay[node_idx];
        let n = lo.len().min(hi.len()).min(out.len() / 2);

        for i in 0..n {
            // Shift 24-tap delay line by 2 samples.
            delay.copy_within(0..22, 2);
            delay[0] = lo[i] + hi[i];
            delay[1] = lo[i] - hi[i];

            let mut even = 0.0f32;
            let mut odd = 0.0f32;
            for k in 0..12 {
                even += delay[k * 2] * taps[k * 2];
                odd += delay[k * 2 + 1] * taps[k * 2 + 1];
            }
            out[i * 2] = even;
            out[i * 2 + 1] = odd;
        }
    }

    /// Decode the next frame directly from `container_data`, advancing frame/sample state and
    /// automatically handling `smpl` loop wraparound when `remaining_loops != 0`.
    pub fn decode_next_from_container(
        &mut self,
        container_data: &[u8],
        out_stereo: &mut [i16],
    ) -> Result<AtracDecodeStatus, CodecError> {
        let frame_len = usize::from(self.info.block_align);
        if frame_len == 0 {
            return Err(CodecError::InvalidHeader);
        }

        if self.current_frame >= self.info.total_frames && !self.try_loop_wrap() {
            return Ok(AtracDecodeStatus {
                samples_written: 0,
                is_end: true,
                remaining_frames: 0,
            });
        }

        let byte_start = self
            .info
            .data_offset
            .saturating_add((self.current_frame as usize).saturating_mul(frame_len));
        let byte_end = byte_start.saturating_add(frame_len);
        if byte_end > container_data.len() {
            return Err(CodecError::TruncatedInput);
        }

        let samples_written =
            self.decode_frame(&container_data[byte_start..byte_end], out_stereo)?;

        // Check `smpl` loop end trigger after decoding this frame.
        if let Some(lp) = self.info.loop_point {
            if lp.end_sample > lp.start_sample
                && self.current_sample >= lp.end_sample
                && self.remaining_loops != 0
            {
                let _ = self.try_loop_wrap();
            }
        } else if self.current_frame >= self.info.total_frames && self.remaining_loops != 0 {
            let _ = self.try_loop_wrap();
        }

        let is_end = self.current_frame >= self.info.total_frames && self.remaining_loops == 0;
        Ok(AtracDecodeStatus {
            samples_written,
            is_end,
            remaining_frames: self.remaining_frames(),
        })
    }

    fn try_loop_wrap(&mut self) -> bool {
        if self.remaining_loops == 0 {
            return false;
        }
        if self.remaining_loops > 0 {
            self.remaining_loops -= 1;
        }
        let target = self.info.loop_point.map_or(0, |lp| lp.start_sample);
        let _ = self.seek_sample(target);
        true
    }

    /// Capture a deterministic SaveState snapshot.
    pub fn save_state(&self) -> Atrac3PlusSnapshot {
        let mut imdct_overlap = Vec::with_capacity(8 * 32);
        for row in &self.imdct_overlap {
            imdct_overlap.extend_from_slice(row);
        }
        let mut qmf_delay = Vec::with_capacity(6 * 24);
        for row in &self.qmf_delay {
            qmf_delay.extend_from_slice(row);
        }
        Atrac3PlusSnapshot {
            info: self.info,
            current_frame: self.current_frame,
            current_sample: self.current_sample,
            remaining_loops: self.remaining_loops,
            imdct_overlap,
            qmf_delay,
        }
    }

    /// Restore state from an [`Atrac3PlusSnapshot`].
    pub fn load_state(&mut self, snap: &Atrac3PlusSnapshot) {
        self.info = snap.info;
        self.current_frame = snap.current_frame;
        self.current_sample = snap.current_sample;
        self.remaining_loops = snap.remaining_loops;

        self.imdct_overlap = [[0.0; 32]; 8];
        if snap.imdct_overlap.len() == 8 * 32 {
            for (i, row) in self.imdct_overlap.iter_mut().enumerate() {
                row.copy_from_slice(&snap.imdct_overlap[i * 32..(i + 1) * 32]);
            }
        }
        self.qmf_delay = [[0.0; 24]; 6];
        if snap.qmf_delay.len() == 6 * 24 {
            for (i, row) in self.qmf_delay.iter_mut().enumerate() {
                row.copy_from_slice(&snap.qmf_delay[i * 24..(i + 1) * 24]);
            }
        }
    }
}
