// SPDX-License-Identifier: MIT
//! Clean-room Sony S-DSP 8-channel 32 kHz SNES audio synthesizer.
//!
//! Implements the complete S-DSP register map (`$00..=$7F`), BRR 9-byte block
//! ADPCM decoder with all 4 prediction filters (16-bit clamp + 15-bit wrap),
//! exact 512-entry Blackman-windowed sinc ("Gaussian") 4-point interpolation
//! (3-term 15-bit wrap + 4th-term 15-bit clamp), pitch modulation (`PMON`),
//! 15-bit LFSR noise (`NON`), hardware counter rate table, ADSR & GAIN
//! envelopes, and 8-tap FIR ARAM echo ring buffer with `FLG.5` (`ECEN`) write
//! protection.

/// S-DSP output sample rate in Hz (`1_024_000 / 32`).
pub const SDSP_SAMPLE_RATE_HZ: u32 = 32_000;

/// Global envelope/noise counter wrap period (`0x7800 = 30_720`, exact LCM of all 31 active rates).
const COUNTER_RANGE: u16 = 0x7800;

/// Hardware S-DSP global counter periods for rates `0..=31` (`0` = never ticks).
const COUNTER_RATE: [u16; 32] = [
    0, 2048, 1536, 1280, 1024, 768, 640, 512, 384, 320, 256, 192, 160, 128, 96, 80, 64, 48, 40, 32,
    24, 20, 16, 12, 10, 8, 6, 5, 4, 3, 2, 1,
];

/// Hardware S-DSP global counter phase offsets for rates `0..=31`.
const COUNTER_OFFSET: [u16; 32] = [
    0, 0, 1040, 536, 0, 1040, 536, 0, 1040, 536, 0, 1040, 536, 0, 1040, 536, 0, 1040, 536, 0, 1040,
    536, 0, 1040, 536, 0, 1040, 536, 0, 1040, 536, 0,
];

/// Exact 512-entry SNES S-DSP 4-point Gaussian interpolation lookup table.
///
/// Analytically generated from the Blackman-windowed sinc kernel:
/// `w(n) = sin(pi * k * 1.28 / 1024) * (0.42 + 0.50*cos(2*pi*k/1023) + 0.08*cos(4*pi*k/1023)) / k`
/// for `k = 0.5 + n`, indexed in reverse (`table[511 - n]`), normalized per 4-tap phase to `2048`
/// (`0x800`) and rounded to nearest integer. Values span `0x000..=0x519` (`0..=1305`), and 4-tap
/// phase sums fall strictly in `0x7FF..=0x801`.
#[rustfmt::skip]
pub const GAUSS_TABLE: [i16; 512] = [
    0x000, 0x000, 0x000, 0x000, 0x000, 0x000, 0x000, 0x000, 0x000, 0x000, 0x000, 0x000, 0x000, 0x000, 0x000, 0x000,
    0x001, 0x001, 0x001, 0x001, 0x001, 0x001, 0x001, 0x001, 0x001, 0x001, 0x001, 0x002, 0x002, 0x002, 0x002, 0x002,
    0x002, 0x002, 0x003, 0x003, 0x003, 0x003, 0x003, 0x004, 0x004, 0x004, 0x004, 0x004, 0x005, 0x005, 0x005, 0x005,
    0x006, 0x006, 0x006, 0x006, 0x007, 0x007, 0x007, 0x008, 0x008, 0x008, 0x009, 0x009, 0x009, 0x00A, 0x00A, 0x00A,
    0x00B, 0x00B, 0x00B, 0x00C, 0x00C, 0x00D, 0x00D, 0x00E, 0x00E, 0x00F, 0x00F, 0x00F, 0x010, 0x010, 0x011, 0x011,
    0x012, 0x013, 0x013, 0x014, 0x014, 0x015, 0x015, 0x016, 0x017, 0x017, 0x018, 0x018, 0x019, 0x01A, 0x01B, 0x01B,
    0x01C, 0x01D, 0x01D, 0x01E, 0x01F, 0x020, 0x020, 0x021, 0x022, 0x023, 0x024, 0x024, 0x025, 0x026, 0x027, 0x028,
    0x029, 0x02A, 0x02B, 0x02C, 0x02D, 0x02E, 0x02F, 0x030, 0x031, 0x032, 0x033, 0x034, 0x035, 0x036, 0x037, 0x038,
    0x03A, 0x03B, 0x03C, 0x03D, 0x03E, 0x040, 0x041, 0x042, 0x043, 0x045, 0x046, 0x047, 0x049, 0x04A, 0x04C, 0x04D,
    0x04E, 0x050, 0x051, 0x053, 0x054, 0x056, 0x057, 0x059, 0x05A, 0x05C, 0x05E, 0x05F, 0x061, 0x063, 0x064, 0x066,
    0x068, 0x06A, 0x06B, 0x06D, 0x06F, 0x071, 0x073, 0x075, 0x076, 0x078, 0x07A, 0x07C, 0x07E, 0x080, 0x082, 0x084,
    0x086, 0x089, 0x08B, 0x08D, 0x08F, 0x091, 0x093, 0x096, 0x098, 0x09A, 0x09C, 0x09F, 0x0A1, 0x0A3, 0x0A6, 0x0A8,
    0x0AB, 0x0AD, 0x0AF, 0x0B2, 0x0B4, 0x0B7, 0x0BA, 0x0BC, 0x0BF, 0x0C1, 0x0C4, 0x0C7, 0x0C9, 0x0CC, 0x0CF, 0x0D2,
    0x0D4, 0x0D7, 0x0DA, 0x0DD, 0x0E0, 0x0E3, 0x0E6, 0x0E9, 0x0EC, 0x0EF, 0x0F2, 0x0F5, 0x0F8, 0x0FB, 0x0FE, 0x101,
    0x104, 0x107, 0x10B, 0x10E, 0x111, 0x114, 0x118, 0x11B, 0x11E, 0x122, 0x125, 0x129, 0x12C, 0x130, 0x133, 0x137,
    0x13A, 0x13E, 0x141, 0x145, 0x148, 0x14C, 0x150, 0x153, 0x157, 0x15B, 0x15F, 0x162, 0x166, 0x16A, 0x16E, 0x172,
    0x176, 0x17A, 0x17D, 0x181, 0x185, 0x189, 0x18D, 0x191, 0x195, 0x19A, 0x19E, 0x1A2, 0x1A6, 0x1AA, 0x1AE, 0x1B2,
    0x1B7, 0x1BB, 0x1BF, 0x1C3, 0x1C8, 0x1CC, 0x1D0, 0x1D5, 0x1D9, 0x1DD, 0x1E2, 0x1E6, 0x1EB, 0x1EF, 0x1F3, 0x1F8,
    0x1FC, 0x201, 0x205, 0x20A, 0x20F, 0x213, 0x218, 0x21C, 0x221, 0x226, 0x22A, 0x22F, 0x233, 0x238, 0x23D, 0x241,
    0x246, 0x24B, 0x250, 0x254, 0x259, 0x25E, 0x263, 0x267, 0x26C, 0x271, 0x276, 0x27B, 0x280, 0x284, 0x289, 0x28E,
    0x293, 0x298, 0x29D, 0x2A2, 0x2A6, 0x2AB, 0x2B0, 0x2B5, 0x2BA, 0x2BF, 0x2C4, 0x2C9, 0x2CE, 0x2D3, 0x2D8, 0x2DC,
    0x2E1, 0x2E6, 0x2EB, 0x2F0, 0x2F5, 0x2FA, 0x2FF, 0x304, 0x309, 0x30E, 0x313, 0x318, 0x31D, 0x322, 0x326, 0x32B,
    0x330, 0x335, 0x33A, 0x33F, 0x344, 0x349, 0x34E, 0x353, 0x357, 0x35C, 0x361, 0x366, 0x36B, 0x370, 0x374, 0x379,
    0x37E, 0x383, 0x388, 0x38C, 0x391, 0x396, 0x39B, 0x39F, 0x3A4, 0x3A9, 0x3AD, 0x3B2, 0x3B7, 0x3BB, 0x3C0, 0x3C5,
    0x3C9, 0x3CE, 0x3D2, 0x3D7, 0x3DC, 0x3E0, 0x3E5, 0x3E9, 0x3ED, 0x3F2, 0x3F6, 0x3FB, 0x3FF, 0x403, 0x408, 0x40C,
    0x410, 0x415, 0x419, 0x41D, 0x421, 0x425, 0x42A, 0x42E, 0x432, 0x436, 0x43A, 0x43E, 0x442, 0x446, 0x44A, 0x44E,
    0x452, 0x455, 0x459, 0x45D, 0x461, 0x465, 0x468, 0x46C, 0x470, 0x473, 0x477, 0x47A, 0x47E, 0x481, 0x485, 0x488,
    0x48C, 0x48F, 0x492, 0x496, 0x499, 0x49C, 0x49F, 0x4A2, 0x4A6, 0x4A9, 0x4AC, 0x4AF, 0x4B2, 0x4B5, 0x4B7, 0x4BA,
    0x4BD, 0x4C0, 0x4C3, 0x4C5, 0x4C8, 0x4CB, 0x4CD, 0x4D0, 0x4D2, 0x4D5, 0x4D7, 0x4D9, 0x4DC, 0x4DE, 0x4E0, 0x4E3,
    0x4E5, 0x4E7, 0x4E9, 0x4EB, 0x4ED, 0x4EF, 0x4F1, 0x4F3, 0x4F5, 0x4F6, 0x4F8, 0x4FA, 0x4FB, 0x4FD, 0x4FF, 0x500,
    0x502, 0x503, 0x504, 0x506, 0x507, 0x508, 0x50A, 0x50B, 0x50C, 0x50D, 0x50E, 0x50F, 0x510, 0x511, 0x511, 0x512,
    0x513, 0x514, 0x514, 0x515, 0x516, 0x516, 0x517, 0x517, 0x517, 0x518, 0x518, 0x518, 0x518, 0x518, 0x519, 0x519,
];

/// S-DSP global register indices (`$00..=$7F`).
pub mod reg {
    /// Main volume left (`i8`).
    pub const MVOLL: u8 = 0x0C;
    /// Main volume right (`i8`).
    pub const MVOLR: u8 = 0x1C;
    /// Echo volume left (`i8`).
    pub const EVOLL: u8 = 0x2C;
    /// Echo volume right (`i8`).
    pub const EVOLR: u8 = 0x3C;
    /// Key On flags (bits `0..=7`).
    pub const KON: u8 = 0x4C;
    /// Key Off flags (bits `0..=7`).
    pub const KOFF: u8 = 0x5C;
    /// DSP flags: bit 7 Soft Reset, bit 6 Mute, bit 5 Echo Write Disable (`ECEN`), bits 4..0 Noise Clock.
    pub const FLG: u8 = 0x6C;
    /// Voice End flags (any write clears all bits to `0`).
    pub const ENDX: u8 = 0x7C;
    /// Echo feedback volume (`i8`).
    pub const EFB: u8 = 0x0D;
    /// Pitch modulation enable (bits `1..=7`).
    pub const PMON: u8 = 0x2D;
    /// Noise enable (bits `0..=7`).
    pub const NON: u8 = 0x3D;
    /// Echo enable (bits `0..=7`).
    pub const EON: u8 = 0x4D;
    /// Sample directory page (`DIR << 8`).
    pub const DIR: u8 = 0x5D;
    /// Echo buffer start page (`ESA << 8`).
    pub const ESA: u8 = 0x6D;
    /// Echo delay (`EDL & 0x0F`, buffer length = `EDL << 11` or `4` when `EDL == 0`).
    pub const EDL: u8 = 0x7D;
}

/// Active envelope stage for one S-DSP voice.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum EnvMode {
    /// Voice is releasing (`env -= 8` per sample down to `0`).
    #[default]
    Release,
    /// ADSR Attack phase (`+32` per tick, or `+1024` at rate 31, until `>= 0x7E0`).
    Attack,
    /// ADSR Decay phase (exponential decrease until `(env >> 8) <= SL`).
    Decay,
    /// ADSR Sustain phase (exponential decrease at rate `SR`).
    Sustain,
}

/// Internal runtime state for one of the 8 S-DSP voices.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct SDspVoice {
    /// 12-sample decoded BRR ring buffer storing signed 15-bit samples (`-16384..=16383`).
    pub brr_buf: [i16; 12],
    /// Ring buffer group cursor (`0`, `4`, or `8`), pointing to the oldest 4-sample group.
    pub buf_pos: u8,
    /// Current 9-byte BRR block base address in 64 KiB ARAM.
    pub brr_addr: u16,
    /// Byte offset inside the current 9-byte BRR block (`1`, `3`, `5`, `7`).
    pub brr_offset: u8,
    /// 16-bit fractional pitch counter (bits `13..12` = sample index, bits `11..4` = Gaussian phase).
    pub pitch_counter: u16,
    /// Remaining KON startup mute/preload delay samples (`5` down to `0`).
    pub kon_delay: u8,
    /// Current 11-bit envelope height (`0..=0x7FF`).
    pub env: i32,
    /// Current ADSR/Release envelope phase.
    pub env_mode: EnvMode,
    /// Post-envelope 15-bit signed sample output (`-16384..=16383`), exposed to the next voice for `PMON`.
    pub out_15: i16,
}

impl Default for SDspVoice {
    fn default() -> Self {
        Self::new()
    }
}

impl SDspVoice {
    /// Construct a silent voice in hardware reset state.
    pub const fn new() -> Self {
        Self {
            brr_buf: [0; 12],
            buf_pos: 0,
            brr_addr: 0,
            brr_offset: 1,
            pitch_counter: 0,
            kon_delay: 0,
            env: 0,
            env_mode: EnvMode::Release,
            out_15: 0,
        }
    }
}

/// Sign-extend the lower 15 bits of `v` into a signed 32-bit integer (`-16384..=16383`).
#[inline]
pub const fn wrap_i15(v: i32) -> i32 {
    (v << 17) >> 17
}

/// Clamp `v` to signed 16-bit range (`-32768..=32767`).
#[inline]
pub const fn clamp_i16(v: i32) -> i32 {
    if v > 0x7FFF {
        0x7FFF
    } else if v < -0x8000 {
        -0x8000
    } else {
        v
    }
}

/// Clamp `v` to signed 15-bit range (`-16384..=16383`).
#[inline]
pub const fn clamp_i15(v: i32) -> i32 {
    if v > 0x3FFF {
        0x3FFF
    } else if v < -0x4000 {
        -0x4000
    } else {
        v
    }
}

/// Decode a single 4-bit signed BRR nibble with `shift` (`0..=15`), `filter` (`0..=3`),
/// and previous two 15-bit signed samples `p1` (t-1) and `p2` (t-2).
///
/// Implements exact SNES S-DSP integer shift/filter arithmetic:
/// - `shift <= 12`: `(nibble << shift) >> 1`
/// - `shift >= 13`: `-2048` if `nibble < 0`, else `0`
/// - Filter 0: `0`
/// - Filter 1: `p1 + ((-p1) >> 4)` (`15/16 * p1`)
/// - Filter 2: `(p1 << 1) + ((-3 * p1) >> 5) - p2 + (p2 >> 4)` (`61/32 * p1 - 15/16 * p2`)
/// - Filter 3: `(p1 << 1) + ((-13 * p1) >> 6) - p2 + ((3 * p2) >> 4)` (`115/64 * p1 - 13/16 * p2`)
/// - Hardware overflow: 16-bit signed clamp followed by 15-bit signed wrap (`-16384..=16383`).
#[inline]
pub const fn decode_brr_sample(nibble_4bit: u8, shift: u8, filter: u8, p1: i16, p2: i16) -> i16 {
    // Sign-extend 4-bit nibble (-8..=7)
    let n = (((nibble_4bit & 0x0F) as i8) << 4) >> 4;
    let n32 = n as i32;

    let mut s = if shift <= 12 {
        (n32 << shift) >> 1
    } else if n32 < 0 {
        -0x800
    } else {
        0
    };

    let x = p1 as i32;
    let y = p2 as i32;
    match filter & 0x03 {
        0 => {}
        1 => {
            s += x + ((-x) >> 4);
        }
        2 => {
            s += (x << 1) + ((-3 * x) >> 5) - y + (y >> 4);
        }
        _ => {
            s += (x << 1) + ((-13 * x) >> 6) - y + ((3 * y) >> 4);
        }
    }

    // S-DSP clamps intermediate result to signed 16-bit, then wraps (truncates) to signed 15-bit.
    let clamped16 = clamp_i16(s);
    wrap_i15(clamped16) as i16
}

/// Perform SNES S-DSP 4-point Gaussian interpolation on 4 consecutive signed 15-bit
/// samples (`s0` oldest .. `s3` newest) at 8-bit fractional phase `frac` (`0..=255`).
///
/// Mirrors hardware 3-term 15-bit signed wrap followed by 4th-term addition and
/// 15-bit signed clamp (`-16384..=16383`).
#[inline]
pub const fn gaussian_interpolate(s0: i16, s1: i16, s2: i16, s3: i16, frac: u8) -> i16 {
    let i = frac as usize;
    let mut out = (GAUSS_TABLE[255 - i] as i32 * s0 as i32) >> 11;
    out += (GAUSS_TABLE[511 - i] as i32 * s1 as i32) >> 11;
    out += (GAUSS_TABLE[256 + i] as i32 * s2 as i32) >> 11;
    // Hardware wraps the 3-term sum at signed 15-bit before adding the 4th term.
    out = wrap_i15(out);
    out += (GAUSS_TABLE[i] as i32 * s3 as i32) >> 11;
    clamp_i15(out) as i16
}

/// Clean-room Sony S-DSP 8-channel 32 kHz audio processor.
///
/// Serializable directly via `serde` for the WMLT `SDSP` SaveState section.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct SDsp {
    /// Complete 128-byte S-DSP register file (`$00..=$7F`).
    #[cfg_attr(feature = "serde", serde(with = "crate::serde_arrays"))]
    regs: [u8; 128],
    /// State for all 8 hardware voices.
    voices: [SDspVoice; 8],
    /// Global envelope/noise divider counter (`0..0x7800`, decrements each sample).
    pub counter: u16,
    /// 15-bit LFSR noise shift register (reset value `0x4000`).
    pub noise: i16,
    /// Latched pending Key-On bits written to `$4C` (`KON`), consumed on the next sample tick.
    pub kon_pending: u8,
    /// 8-sample FIR history buffer (left channel, signed 15-bit samples).
    pub echo_hist_l: [i16; 8],
    /// 8-sample FIR history buffer (right channel, signed 15-bit samples).
    pub echo_hist_r: [i16; 8],
    /// Current write cursor in the 8-sample FIR history ring (`0..=7`).
    pub echo_hist_pos: u8,
    /// Current byte offset inside the ARAM echo ring buffer.
    pub echo_offset: u16,
    /// Latched echo ring buffer length in bytes (`4` when `EDL==0`, else `EDL << 11`).
    pub echo_length: u16,
    /// Total 32 kHz stereo frames generated.
    pub sample_count: u64,
}

impl Default for SDsp {
    fn default() -> Self {
        Self::new()
    }
}

impl SDsp {
    /// Construct an S-DSP in deterministic hardware power-on / reset state.
    ///
    /// Matches SNES reset: `FLG = $E0` (Soft Reset, Mute, Echo Write Disable),
    /// `noise = 0x4000`, `echo_length = 4`, all voices in `Release` with `env = 0`.
    pub const fn new() -> Self {
        let mut regs = [0u8; 128];
        regs[reg::FLG as usize] = 0xE0;
        Self {
            regs,
            voices: [SDspVoice::new(); 8],
            counter: 0,
            noise: 0x4000,
            kon_pending: 0,
            echo_hist_l: [0; 8],
            echo_hist_r: [0; 8],
            echo_hist_pos: 0,
            echo_offset: 0,
            echo_length: 4,
            sample_count: 0,
        }
    }

    /// Reset the S-DSP back to power-on state.
    pub fn reset(&mut self) {
        *self = Self::new();
    }

    /// Read one S-DSP register (`addr & 0x7F`).
    #[inline]
    pub const fn read_reg(&self, addr: u8) -> u8 {
        self.regs[(addr & 0x7F) as usize]
    }

    /// Write one S-DSP register (`addr` must be `< 0x80`; writes with bit 7 set are ignored).
    #[inline]
    pub fn write_reg(&mut self, addr: u8, val: u8) {
        if (addr & 0x80) != 0 {
            return;
        }
        match addr {
            reg::ENDX => {
                // Writing ANY value to ENDX ($7C) clears all voice-end flags to 0.
                self.regs[reg::ENDX as usize] = 0;
            }
            reg::KON => {
                self.regs[reg::KON as usize] = val;
                self.kon_pending |= val;
            }
            _ => {
                self.regs[addr as usize] = val;
            }
        }
    }

    /// Borrow the 128-byte register file for inspection or debugging.
    #[inline]
    pub const fn regs(&self) -> &[u8; 128] {
        &self.regs
    }

    /// Borrow all 8 voice states for inspection or debugging.
    #[inline]
    pub const fn voices(&self) -> &[SDspVoice; 8] {
        &self.voices
    }

    /// Query whether the global hardware divider fires for `rate` (`0..=31`) on the current tick.
    #[inline]
    const fn read_counter(&self, rate: usize) -> bool {
        let period = COUNTER_RATE[rate];
        if period == 0 {
            return false;
        }
        self.counter
            .wrapping_add(COUNTER_OFFSET[rate])
            .is_multiple_of(period)
    }

    /// Advance the global hardware counter by one 32 kHz sample tick.
    #[inline]
    fn tick_counter(&mut self) {
        if self.counter == 0 {
            self.counter = COUNTER_RANGE - 1;
        } else {
            self.counter -= 1;
        }
    }

    /// Decode the next 4 BRR samples (2 ARAM bytes) into `voices[v].brr_buf` and advance block state.
    fn decode_brr_group(&mut self, v: usize, aram: &[u8; 65536]) {
        let voice = &mut self.voices[v];
        let header = aram[voice.brr_addr as usize];
        let shift = header >> 4;
        let filter = (header >> 2) & 0x03;

        let b0 = aram[voice.brr_addr.wrapping_add(u16::from(voice.brr_offset)) as usize];
        let b1 = aram[voice.brr_addr.wrapping_add(u16::from(voice.brr_offset + 1)) as usize];
        let nibbles = [b0 >> 4, b0 & 0x0F, b1 >> 4, b1 & 0x0F];

        let base_pos = usize::from(voice.buf_pos);
        for (k, &nib) in nibbles.iter().enumerate() {
            let idx = (base_pos + k) % 12;
            let p1 = voice.brr_buf[(idx + 11) % 12];
            let p2 = voice.brr_buf[(idx + 10) % 12];
            voice.brr_buf[idx] = decode_brr_sample(nib, shift, filter, p1, p2);
        }

        voice.buf_pos = ((base_pos + 4) % 12) as u8;
        voice.brr_offset += 2;

        if voice.brr_offset >= 9 {
            voice.brr_offset = 1;
            let end_flag = (header & 0x01) != 0;
            let loop_flag = (header & 0x02) != 0;
            if end_flag {
                self.regs[reg::ENDX as usize] |= 1u8 << v;
                if loop_flag {
                    let srcn = self.regs[(v << 4) | 4];
                    let dir_entry = (u16::from(self.regs[reg::DIR as usize]) << 8)
                        .wrapping_add(u16::from(srcn) << 2);
                    let lo = aram[dir_entry.wrapping_add(2) as usize];
                    let hi = aram[dir_entry.wrapping_add(3) as usize];
                    voice.brr_addr = u16::from_le_bytes([lo, hi]);
                } else {
                    voice.env_mode = EnvMode::Release;
                    voice.env = 0;
                    voice.brr_addr = voice.brr_addr.wrapping_add(9);
                }
            } else {
                voice.brr_addr = voice.brr_addr.wrapping_add(9);
            }
        }
    }

    /// Key-on voice `v`: load BRR start pointer from directory and begin 5-sample startup sequence.
    fn trigger_key_on(&mut self, v: usize, aram: &[u8; 65536]) {
        let srcn = self.regs[(v << 4) | 4];
        let dir_entry =
            (u16::from(self.regs[reg::DIR as usize]) << 8).wrapping_add(u16::from(srcn) << 2);
        let lo = aram[dir_entry as usize];
        let hi = aram[dir_entry.wrapping_add(1) as usize];

        let voice = &mut self.voices[v];
        voice.brr_buf = [0; 12];
        voice.buf_pos = 0;
        voice.brr_addr = u16::from_le_bytes([lo, hi]);
        voice.brr_offset = 1;
        voice.pitch_counter = 0;
        voice.kon_delay = 5;
        voice.env = 0;
        voice.env_mode = EnvMode::Attack;
        voice.out_15 = 0;

        self.regs[reg::ENDX as usize] &= !(1u8 << v);
    }

    /// Update envelope generator (Release / ADSR / GAIN) for voice `v`.
    fn update_voice_envelope(&mut self, v: usize) {
        let base = v << 4;
        let adsr1 = self.regs[base | 5];
        let adsr2 = self.regs[base | 6];
        let gain = self.regs[base | 7];
        let mode = self.voices[v].env_mode;
        let mut env = self.voices[v].env;

        if mode == EnvMode::Release {
            env -= 8;
            if env < 0 {
                env = 0;
            }
            self.voices[v].env = env;
            return;
        }

        let (rate, new_env, next_mode) = if (adsr1 & 0x80) != 0 {
            match mode {
                EnvMode::Attack => {
                    let ar = usize::from(adsr1 & 0x0F);
                    let rate = (ar << 1) + 1;
                    let step = if ar == 15 { 1024 } else { 32 };
                    let next = (env + step).min(0x7FF);
                    let next_m = if next >= 0x7E0 {
                        EnvMode::Decay
                    } else {
                        EnvMode::Attack
                    };
                    (rate, next, next_m)
                }
                EnvMode::Decay => {
                    let dr = usize::from((adsr1 >> 4) & 0x07);
                    let sl = i32::from((adsr2 >> 5) & 0x07);
                    let rate = (dr << 1) + 16;
                    let next = (env - (((env - 1) >> 8) + 1)).max(0);
                    let next_m = if (next >> 8) <= sl {
                        EnvMode::Sustain
                    } else {
                        EnvMode::Decay
                    };
                    (rate, next, next_m)
                }
                EnvMode::Sustain | EnvMode::Release => {
                    let rate = usize::from(adsr2 & 0x1F);
                    let next = (env - (((env - 1) >> 8) + 1)).max(0);
                    (rate, next, EnvMode::Sustain)
                }
            }
        } else if (gain & 0x80) == 0 {
            // Direct GAIN mode: immediate 7-bit level shifted to 11-bit envelope.
            let target = i32::from(gain & 0x7F) << 4;
            (31, target, mode)
        } else {
            // Custom GAIN modes.
            let rate = usize::from(gain & 0x1F);
            let next = match (gain >> 5) & 0x03 {
                0 => env - 32,                     // Linear decrease
                1 => env - (((env - 1) >> 8) + 1), // Exponential decrease
                2 => env + 32,                     // Linear increase
                _ => {
                    // Bent line increase (+32 below 0x600, +8 at/above 0x600)
                    if env < 0x600 {
                        env + 32
                    } else {
                        env + 8
                    }
                }
            };
            (rate, next.clamp(0, 0x7FF), mode)
        };

        if self.read_counter(rate) {
            self.voices[v].env = new_env;
            self.voices[v].env_mode = next_mode;
        }
    }

    /// Generate one 32 kHz stereo sample pair `(left, right)` as signed 16-bit PCM.
    ///
    /// Reads BRR blocks and reads/writes the echo ring buffer directly in `aram`
    /// with zero heap allocation and zero dynamic dispatch.
    pub fn step_sample_i16(&mut self, aram: &mut [u8; 65536]) -> (i16, i16) {
        self.tick_counter();

        let flg = self.regs[reg::FLG as usize];
        let soft_reset = (flg & 0x80) != 0;
        let muted = (flg & 0x40) != 0;
        let echo_write_disabled = (flg & 0x20) != 0;
        let noise_rate = usize::from(flg & 0x1F);

        // Update 15-bit LFSR noise generator.
        if self.read_counter(noise_rate) {
            let feedback = ((self.noise << 13) ^ (self.noise << 14)) & 0x4000;
            self.noise = (feedback | ((self.noise >> 1) & 0x3FFF)) & 0x7FFF;
        }
        let noise_15 = wrap_i15(i32::from(self.noise)) as i16;

        let kon = if soft_reset {
            self.kon_pending = 0;
            0
        } else {
            let pending = self.kon_pending;
            self.kon_pending = 0;
            pending
        };
        let koff = self.regs[reg::KOFF as usize];
        let pmon = self.regs[reg::PMON as usize];
        let non = self.regs[reg::NON as usize];
        let eon = self.regs[reg::EON as usize];

        let mut main_l = 0i32;
        let mut main_r = 0i32;
        let mut echo_l = 0i32;
        let mut echo_r = 0i32;
        let mut prev_voice_out_15 = 0i16;

        for v in 0..8 {
            let mask = 1u8 << v;
            let base = v << 4;

            if soft_reset {
                self.voices[v].env_mode = EnvMode::Release;
                self.voices[v].env = 0;
                self.voices[v].kon_delay = 0;
                self.voices[v].out_15 = 0;
                self.regs[base | 8] = 0;
                self.regs[base | 9] = 0;
                prev_voice_out_15 = 0;
                continue;
            }

            if (kon & mask) != 0 {
                self.trigger_key_on(v, aram);
            }

            if self.voices[v].kon_delay > 0 {
                // During the 5-sample KON startup window, preload 3×4 = 12 BRR samples
                // while outputting silence and holding envelope at 0.
                let delay = self.voices[v].kon_delay;
                if delay >= 3 {
                    self.decode_brr_group(v, aram);
                }
                self.voices[v].kon_delay = delay - 1;
                self.voices[v].out_15 = 0;
                self.regs[base | 8] = 0;
                self.regs[base | 9] = 0;
                prev_voice_out_15 = 0;
                continue;
            }

            // Compute effective 14-bit pitch with optional pitch modulation from voice (v - 1).
            let raw_pitch =
                (u16::from(self.regs[base | 3] & 0x3F) << 8) | u16::from(self.regs[base | 2]);
            let mut pitch = i32::from(raw_pitch);
            if v > 0 && (pmon & mask) != 0 {
                let mod_factor = i32::from(prev_voice_out_15) >> 4;
                pitch += (mod_factor * pitch) >> 10;
            }
            let pitch = pitch.clamp(0, 0x3FFF) as u32;

            // Produce 15-bit signed sample via Gaussian interpolation or LFSR noise.
            let sample_15 = if (non & mask) != 0 {
                noise_15
            } else {
                let voice = &self.voices[v];
                let sample_idx = usize::from(voice.pitch_counter >> 12);
                let frac = ((voice.pitch_counter >> 4) & 0xFF) as u8;
                let start = usize::from(voice.buf_pos) + sample_idx;
                let s0 = voice.brr_buf[start % 12];
                let s1 = voice.brr_buf[(start + 1) % 12];
                let s2 = voice.brr_buf[(start + 2) % 12];
                let s3 = voice.brr_buf[(start + 3) % 12];
                gaussian_interpolate(s0, s1, s2, s3, frac)
            };

            // Apply 11-bit envelope -> signed 15-bit post-envelope sample.
            let env = self.voices[v].env;
            let out_15 = ((i32::from(sample_15) * env) >> 11) as i16;
            self.voices[v].out_15 = out_15;
            prev_voice_out_15 = out_15;

            // Convert 15-bit signed sample to 16-bit even representation (`out_15 << 1`).
            let out_16 = i32::from(out_15) << 1;

            // Expose ENVX and OUTX to SPC700 reads.
            self.regs[base | 8] = (env >> 4) as u8;
            self.regs[base | 9] = (out_16 >> 8) as u8;

            // Mix into main stereo bus and (if EON enabled) echo bus with per-voice 16-bit clamp.
            let vl = (out_16 * i32::from(self.regs[base] as i8)) >> 7;
            let vr = (out_16 * i32::from(self.regs[base | 1] as i8)) >> 7;
            main_l = clamp_i16(main_l + vl);
            main_r = clamp_i16(main_r + vr);
            if (eon & mask) != 0 {
                echo_l = clamp_i16(echo_l + vl);
                echo_r = clamp_i16(echo_r + vr);
            }

            // Advance pitch counter and decode next 4-sample BRR group on 0x4000 overflow.
            let next_pc = u32::from(self.voices[v].pitch_counter) + pitch;
            if next_pc >= 0x4000 {
                self.voices[v].pitch_counter = (next_pc & 0x3FFF) as u16;
                self.decode_brr_group(v, aram);
            } else {
                self.voices[v].pitch_counter = next_pc as u16;
            }

            // Level-sensitive KOFF transitions voice into Release.
            if (koff & mask) != 0 {
                self.voices[v].env_mode = EnvMode::Release;
            }

            // Advance envelope generator for next sample.
            self.update_voice_envelope(v);
        }

        // ---- Echo Unit (8-tap FIR filter + ARAM ring buffer) ----
        // Always reads echo samples from ARAM even when ECEN (FLG.5) disables writes.
        let echo_base = u16::from(self.regs[reg::ESA as usize]) << 8;
        let echo_addr = echo_base.wrapping_add(self.echo_offset);
        let el_raw = i16::from_le_bytes([
            aram[echo_addr as usize],
            aram[echo_addr.wrapping_add(1) as usize],
        ]);
        let er_raw = i16::from_le_bytes([
            aram[echo_addr.wrapping_add(2) as usize],
            aram[echo_addr.wrapping_add(3) as usize],
        ]);

        let hist_pos = usize::from(self.echo_hist_pos);
        self.echo_hist_l[hist_pos] = el_raw >> 1;
        self.echo_hist_r[hist_pos] = er_raw >> 1;

        // 8-tap FIR: sum taps 0..=6 with 16-bit wrap, then add tap 7 and clamp to 16-bit.
        let mut fir_l = 0i32;
        let mut fir_r = 0i32;
        for tap in 0..7usize {
            let coeff = i32::from(self.regs[(tap << 4) | 0x0F] as i8);
            let idx = (hist_pos + 1 + tap) & 7;
            fir_l += (i32::from(self.echo_hist_l[idx]) * coeff) >> 6;
            fir_r += (i32::from(self.echo_hist_r[idx]) * coeff) >> 6;
        }
        fir_l = i32::from(fir_l as i16);
        fir_r = i32::from(fir_r as i16);

        let coeff7 = i32::from(self.regs[0x7F] as i8);
        fir_l = clamp_i16(fir_l + ((i32::from(self.echo_hist_l[hist_pos]) * coeff7) >> 6)) & !1;
        fir_r = clamp_i16(fir_r + ((i32::from(self.echo_hist_r[hist_pos]) * coeff7) >> 6)) & !1;

        self.echo_hist_pos = ((hist_pos + 1) & 7) as u8;

        // Final stereo mix: main * MVOL + fir * EVOL.
        let mvol_l = i32::from(self.regs[reg::MVOLL as usize] as i8);
        let mvol_r = i32::from(self.regs[reg::MVOLR as usize] as i8);
        let evol_l = i32::from(self.regs[reg::EVOLL as usize] as i8);
        let evol_r = i32::from(self.regs[reg::EVOLR as usize] as i8);

        let mut final_l = clamp_i16(((main_l * mvol_l) >> 7) + ((fir_l * evol_l) >> 7));
        let mut final_r = clamp_i16(((main_r * mvol_r) >> 7) + ((fir_r * evol_r) >> 7));
        if soft_reset || muted {
            final_l = 0;
            final_r = 0;
        }

        // Write feedback back to ARAM ring buffer unless ECEN (FLG bit 5) is set.
        if !echo_write_disabled {
            let efb = i32::from(self.regs[reg::EFB as usize] as i8);
            let fb_l = (clamp_i16(echo_l + ((fir_l * efb) >> 7)) & !1) as i16;
            let fb_r = (clamp_i16(echo_r + ((fir_r * efb) >> 7)) & !1) as i16;
            let [l0, l1] = fb_l.to_le_bytes();
            let [r0, r1] = fb_r.to_le_bytes();
            aram[echo_addr as usize] = l0;
            aram[echo_addr.wrapping_add(1) as usize] = l1;
            aram[echo_addr.wrapping_add(2) as usize] = r0;
            aram[echo_addr.wrapping_add(3) as usize] = r1;
        }

        // Reload echo ring length from EDL only at offset 0, then advance by 4 bytes.
        if self.echo_offset == 0 {
            let edl = self.regs[reg::EDL as usize] & 0x0F;
            self.echo_length = if edl == 0 { 4 } else { u16::from(edl) << 11 };
        }
        self.echo_offset = self.echo_offset.wrapping_add(4);
        if self.echo_offset >= self.echo_length {
            self.echo_offset = 0;
        }

        self.sample_count = self.sample_count.wrapping_add(1);
        (final_l as i16, final_r as i16)
    }

    /// Generate one 32 kHz stereo sample pair normalized to `[-1.0, 1.0]` `f32`.
    #[inline]
    pub fn step_sample_f32(&mut self, aram: &mut [u8; 65536]) -> (f32, f32) {
        let (l, r) = self.step_sample_i16(aram);
        (f32::from(l) / 32768.0, f32::from(r) / 32768.0)
    }
}
