// SPDX-License-Identifier: MIT
//! 128-Step Programmable Sega Dreamcast Yamaha AICA DSP (`0x3000..=0x45FF`,
//! `EFSDL`/`EFPAN` `0x2000..=0x2047`, and `RBP`/`RBL` `0x2804`).
//!
//! Executes all 128 microprogram steps per `44.1 kHz` audio sample with:
//! - 24-bit signed MAC (`X * Y >> 12 + B` -> 26-bit `ACC` -> `SHIFT` -> 24-bit `SHIFTED`)
//! - `COEF[128]` 13-bit signed coefficients (`0x3000..=0x31FC`, bits `15:3`)
//! - `MADRS[64]` 16-bit Wave RAM delay offsets (`0x3200..=0x32FC`)
//! - `MPRO[128]` 64-bit microinstructions (`0x3400..=0x3BFC`, 4 × 16-bit words per step)
//! - `TEMP[128]` 24-bit ring-indexed scratch RAM (`0x4000..=0x43FC`)
//! - `MEMS[32]` 24-bit Wave RAM delay input registers (`0x4400..=0x44FC`)
//! - `MIXS[16]` 20-bit channel mix inputs (`0x4500..=0x457C`)
//! - `EFREG[16]` 16-bit effect outputs (`0x4580..=0x45BC`)
//! - `EXTS[2]` 16-bit external CD-DA stereo inputs (`0x45C0..=0x45C4`)
//! - Wave RAM delay reads/writes supporting both 16-bit AICA floating-point (`PACK`/`UNPACK`)
//!   and raw 16-bit linear (`NOFL`) formats.

#[cfg(feature = "serde")]
use serde::{Deserialize, Serialize};

use crate::{AICA_DSP_STEPS, AICA_RAM_MASK};

/// Sign-extend a 24-bit value to `i32`.
#[inline]
pub const fn sign_extend_24(v: i32) -> i32 {
    (v << 8) >> 8
}

/// Sign-extend a 20-bit value to `i32`.
#[inline]
pub const fn sign_extend_20(v: i32) -> i32 {
    (v << 12) >> 12
}

/// Sign-extend a 13-bit value to `i32`.
#[inline]
pub const fn sign_extend_13(v: i32) -> i32 {
    (v << 19) >> 19
}

/// Clamp an `i32` to signed 24-bit range `[-8_388_608, +8_388_607]`.
#[inline]
pub const fn clamp_i24(v: i32) -> i32 {
    if v < -0x0080_0000 {
        -0x0080_0000
    } else if v > 0x007F_FFFF {
        0x007F_FFFF
    } else {
        v
    }
}

/// Clamp an `i32` to signed 26-bit range `[-33_554_432, +33_554_431]`.
#[inline]
pub const fn clamp_i26(v: i32) -> i32 {
    if v < -0x0200_0000 {
        -0x0200_0000
    } else if v > 0x01FF_FFFF {
        0x01FF_FFFF
    } else {
        v
    }
}

/// Compress a 24-bit signed DSP sample into AICA 16-bit floating-point format
/// (`S[15] | E[14:11] | M[10:0]`, preserving `PACK(0) == 0`, exact sign, and 12-bit precision
/// across the full 24-bit dynamic range).
#[inline]
pub const fn pack_aica_float(val24: i32) -> u16 {
    let clamped = clamp_i24(val24);
    let sign = if clamped < 0 { 1u16 } else { 0u16 };
    // One's-complement magnitude in 0..=0x7F_FFFF so -0x80_0000 maps cleanly to 0x7F_FFFF.
    let mag: u32 = if clamped < 0 {
        (!clamped as u32) & 0x007F_FFFF
    } else {
        (clamped as u32) & 0x007F_FFFF
    };

    if mag < 0x800 {
        // Denormal (E = 0): exact 11-bit representation.
        (sign << 15) | (mag as u16)
    } else {
        // Find highest set bit in 11..=22 -> E in 1..=12, shift = E - 1 in 0..=11.
        let top_bit = 31 - mag.leading_zeros(); // 11..=22
        let exp = (top_bit - 10) as u16; // 1..=12
        let shift = top_bit - 11; // 0..=11
        let mant = ((mag >> shift) & 0x7FF) as u16;
        (sign << 15) | (exp << 11) | mant
    }
}

/// Decompress an AICA 16-bit floating-point Wave RAM word back into a 24-bit signed DSP sample.
#[inline]
pub const fn unpack_aica_float(packed: u16) -> i32 {
    let sign = (packed >> 15) != 0;
    let exp = (packed >> 11) & 0x0F;
    let mant = (packed & 0x7FF) as u32;

    let mag: u32 = if exp == 0 {
        mant
    } else {
        let clamped_exp = if exp > 12 { 12 } else { exp };
        let shift = (clamped_exp - 1) as u32;
        (0x800 | mant) << shift
    };

    if sign {
        -((mag as i32) + 1)
    } else {
        mag as i32
    }
}

/// Decoded 64-bit AICA DSP `MPRO` microinstruction.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct DspOp {
    /// `TEMP` read address (`0..=127`).
    pub tra: u8,
    /// `TEMP` write trigger.
    pub twt: bool,
    /// `TEMP` write address (`0..=127`).
    pub twa: u8,
    /// Multiplier `X` select (`false` = `TEMP`, `true` = `INPUTS`).
    pub xsel: bool,
    /// Multiplier `Y` select (`0=FRC_REG, 1=COEF[step], 2=Y_REG[23:11], 3=Y_REG[15:4]`).
    pub ysel: u8,
    /// Input Read Address (`0x00..=0x1F` `MEMS`, `0x20..=0x2F` `MIXS`, `0x30..=0x31` `EXTS`).
    pub ira: u8,
    /// `MEMS` write trigger (stores Wave RAM read result).
    pub iwt: bool,
    /// `MEMS` write address (`0..=31`).
    pub iwa: u8,
    /// Wave RAM table mode (`false` = ring buffer with `MDEC_CT & RBL`, `true` = flat table).
    pub table: bool,
    /// Wave RAM write trigger.
    pub mwt: bool,
    /// Wave RAM read trigger.
    pub mrd: bool,
    /// `EFREG` write trigger.
    pub ewt: bool,
    /// `EFREG` write address (`0..=15`).
    pub ewa: u8,
    /// Load `ADRS_REG`.
    pub adrl: bool,
    /// Load `FRC_REG`.
    pub frcl: bool,
    /// Shifter mode (`0=clamp, 1=clamp(<<1), 2=wrap(<<1), 3=wrap`).
    pub shift: u8,
    /// Load `Y_REG` from `INPUTS`.
    pub yrl: bool,
    /// Negate adder `B` input.
    pub negb: bool,
    /// Force adder `B` input to `0`.
    pub zero: bool,
    /// Adder `B` select (`false` = `TEMP`, `true` = `ACC`).
    pub bsel: bool,
    /// Disable 16-bit float compression (`true` = raw 16-bit linear PCM in Wave RAM).
    pub nofl: bool,
    /// `MADRS` index (`0..=63`).
    pub masa: u8,
    /// Add `ADRS_REG` to Wave RAM address.
    pub adreb: bool,
    /// Add `+1` to Wave RAM address.
    pub nxadr: bool,
}

impl DspOp {
    /// Decode four 16-bit `MPRO` words into a [`DspOp`].
    #[inline]
    pub const fn decode(w: [u16; 4]) -> Self {
        Self {
            tra: ((w[0] >> 9) & 0x7F) as u8,
            twt: ((w[0] >> 8) & 1) != 0,
            twa: ((w[0] >> 1) & 0x7F) as u8,

            xsel: ((w[1] >> 15) & 1) != 0,
            ysel: ((w[1] >> 13) & 3) as u8,
            ira: ((w[1] >> 7) & 0x3F) as u8,
            iwt: ((w[1] >> 6) & 1) != 0,
            iwa: ((w[1] >> 1) & 0x1F) as u8,

            table: ((w[2] >> 15) & 1) != 0,
            mwt: ((w[2] >> 14) & 1) != 0,
            mrd: ((w[2] >> 13) & 1) != 0,
            ewt: ((w[2] >> 12) & 1) != 0,
            ewa: ((w[2] >> 8) & 0x0F) as u8,
            adrl: ((w[2] >> 7) & 1) != 0,
            frcl: ((w[2] >> 6) & 1) != 0,
            shift: ((w[2] >> 4) & 3) as u8,
            yrl: ((w[2] >> 3) & 1) != 0,
            negb: ((w[2] >> 2) & 1) != 0,
            zero: ((w[2] >> 1) & 1) != 0,
            bsel: (w[2] & 1) != 0,

            nofl: ((w[3] >> 15) & 1) != 0,
            masa: ((w[3] >> 9) & 0x3F) as u8,
            adreb: ((w[3] >> 8) & 1) != 0,
            nxadr: ((w[3] >> 7) & 1) != 0,
        }
    }

    /// Encode this [`DspOp`] into four 16-bit `MPRO` words (`[word0, word1, word2, word3]`).
    #[inline]
    pub const fn encode(&self) -> [u16; 4] {
        let w0 = (((self.tra & 0x7F) as u16) << 9)
            | ((self.twt as u16) << 8)
            | (((self.twa & 0x7F) as u16) << 1);
        let w1 = ((self.xsel as u16) << 15)
            | (((self.ysel & 3) as u16) << 13)
            | (((self.ira & 0x3F) as u16) << 7)
            | ((self.iwt as u16) << 6)
            | (((self.iwa & 0x1F) as u16) << 1);
        let w2 = ((self.table as u16) << 15)
            | ((self.mwt as u16) << 14)
            | ((self.mrd as u16) << 13)
            | ((self.ewt as u16) << 12)
            | (((self.ewa & 0x0F) as u16) << 8)
            | ((self.adrl as u16) << 7)
            | ((self.frcl as u16) << 6)
            | (((self.shift & 3) as u16) << 4)
            | ((self.yrl as u16) << 3)
            | ((self.negb as u16) << 2)
            | ((self.zero as u16) << 1)
            | (self.bsel as u16);
        let w3 = ((self.nofl as u16) << 15)
            | (((self.masa & 0x3F) as u16) << 9)
            | ((self.adreb as u16) << 8)
            | ((self.nxadr as u16) << 7);
        [w0, w1, w2, w3]
    }
}

/// Complete state of the 128-step Yamaha AICA programmable DSP.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct Dsp {
    /// `COEF[128]` (`0x3000..=0x31FC`, 13-bit signed in bits `15:3`).
    #[cfg_attr(feature = "serde", serde(with = "crate::serde_helpers::array_fixed"))]
    pub coef: [u16; 128],
    /// `MADRS[64]` (`0x3200..=0x32FC`, 16-bit Wave RAM delay offsets).
    #[cfg_attr(feature = "serde", serde(with = "crate::serde_helpers::array_fixed"))]
    pub madrs: [u16; 64],
    /// `MPRO[128]` (`0x3400..=0x3BFC`, 4 × 16-bit words per step).
    #[cfg_attr(feature = "serde", serde(with = "crate::serde_helpers::array_fixed"))]
    pub mpro: [[u16; 4]; AICA_DSP_STEPS],
    /// `TEMP[128]` (`0x4000..=0x43FC`, 24-bit signed scratch ring RAM).
    #[cfg_attr(feature = "serde", serde(with = "crate::serde_helpers::array_fixed"))]
    pub temp: [i32; 128],
    /// `MEMS[32]` (`0x4400..=0x44FC`, 24-bit signed Wave RAM input registers).
    pub mems: [i32; 32],
    /// `MIXS[16]` (`0x4500..=0x457C`, 20-bit signed channel mix inputs).
    pub mixs: [i32; 16],
    /// `EFREG[16]` (`0x4580..=0x45BC`, 16-bit signed effect outputs).
    pub efreg: [i16; 16],
    /// `EXTS[2]` (`0x45C0..=0x45C4`, 16-bit signed external CD-DA stereo inputs).
    pub exts: [i16; 2],
    /// `EFSDL[18]` (`0x2000..=0x2047` bits `11:8`: 16 `EFREG` + 2 `EXTS` output levels).
    pub efsdl: [u8; 18],
    /// `EFPAN[18]` (`0x2000..=0x2047` bits `4:0`: 16 `EFREG` + 2 `EXTS` output pans).
    pub efpan: [u8; 18],
    /// Ring Buffer Pointer (`0x2804` bits `11:0`, byte address = `rbp << 11`).
    pub rbp: u16,
    /// Ring Buffer Length (`0x2804` bits `14:13`: `0=8K, 1=16K, 2=32K, 3=64K` samples).
    pub rbl: u8,
    /// Decrementing 16-bit ring buffer counter (`MDEC_CT`).
    pub mdec_ct: u32,
    /// Cached flag: true when any `MPRO` word is non-zero (avoids 128-step loop when DSP is idle).
    #[cfg_attr(feature = "serde", serde(skip))]
    pub mpro_active: bool,
}

impl Default for Dsp {
    fn default() -> Self {
        Self::new()
    }
}

impl Dsp {
    /// Construct a fresh, zeroed DSP state.
    pub const fn new() -> Self {
        Self {
            coef: [0; 128],
            madrs: [0; 64],
            mpro: [[0; 4]; AICA_DSP_STEPS],
            temp: [0; 128],
            mems: [0; 32],
            mixs: [0; 16],
            efreg: [0; 16],
            exts: [0; 2],
            efsdl: [0; 18],
            efpan: [0; 18],
            rbp: 0,
            rbl: 0,
            mdec_ct: 0,
            mpro_active: false,
        }
    }

    /// Reset all DSP memory, registers, and counters.
    pub fn reset(&mut self) {
        *self = Self::new();
    }

    /// Recompute cached `mpro_active` flag (called on `post_load_restore`).
    pub fn recompute_mpro_active(&mut self) {
        self.mpro_active = self.mpro.iter().any(|w| (w[0] | w[1] | w[2] | w[3]) != 0);
    }

    /// Read `EFSDL`/`EFPAN` register at `0x2000..=0x2047` (`idx = (offset - 0x2000) >> 2`).
    #[inline]
    pub fn read_ef_mix(&self, idx: usize) -> u16 {
        if idx < 18 {
            (u16::from(self.efsdl[idx] & 0x0F) << 8) | u16::from(self.efpan[idx] & 0x1F)
        } else {
            0
        }
    }

    /// Write masked `EFSDL`/`EFPAN` register at `0x2000..=0x2047`.
    #[inline]
    pub fn write_ef_mix(&mut self, idx: usize, val: u16, mask: u16) {
        if idx < 18 {
            let next = (self.read_ef_mix(idx) & !mask) | (val & mask);
            self.efsdl[idx] = ((next >> 8) & 0x0F) as u8;
            self.efpan[idx] = (next & 0x1F) as u8;
        }
    }

    /// Read `RBP`/`RBL` register (`0x2804`).
    #[inline]
    pub const fn read_ring_reg(&self) -> u16 {
        (((self.rbl & 3) as u16) << 13) | (self.rbp & 0x0FFF)
    }

    /// Write masked `RBP`/`RBL` register (`0x2804`).
    #[inline]
    pub fn write_ring_reg(&mut self, val: u16, mask: u16) {
        let next = (self.read_ring_reg() & !mask) | (val & mask);
        self.rbl = ((next >> 13) & 3) as u8;
        self.rbp = next & 0x0FFF;
    }

    /// Read a 16-bit DSP register in `0x3000..=0x45FF`.
    pub fn read_reg(&self, aligned_offset: u32) -> u16 {
        match aligned_offset {
            0x3000..=0x31FC => {
                let idx = ((aligned_offset - 0x3000) >> 2) as usize;
                self.coef[idx] & 0xFFF8
            }
            0x3200..=0x32FC => {
                let idx = ((aligned_offset - 0x3200) >> 2) as usize;
                self.madrs[idx]
            }
            0x3400..=0x3BFC => {
                let rel = ((aligned_offset - 0x3400) >> 2) as usize;
                let step = rel >> 2;
                let word = rel & 3;
                self.mpro[step][word]
            }
            0x4000..=0x43FC => {
                let rel = ((aligned_offset - 0x4000) >> 2) as usize;
                let idx = rel >> 1;
                if (rel & 1) == 0 {
                    (self.temp[idx] & 0xFF) as u16
                } else {
                    ((self.temp[idx] >> 8) & 0xFFFF) as u16
                }
            }
            0x4400..=0x44FC => {
                let rel = ((aligned_offset - 0x4400) >> 2) as usize;
                let idx = rel >> 1;
                if (rel & 1) == 0 {
                    (self.mems[idx] & 0xFF) as u16
                } else {
                    ((self.mems[idx] >> 8) & 0xFFFF) as u16
                }
            }
            0x4500..=0x457C => {
                let rel = ((aligned_offset - 0x4500) >> 2) as usize;
                let idx = rel >> 1;
                if (rel & 1) == 0 {
                    (self.mixs[idx] & 0x0F) as u16
                } else {
                    ((self.mixs[idx] >> 4) & 0xFFFF) as u16
                }
            }
            0x4580..=0x45BC => {
                let idx = ((aligned_offset - 0x4580) >> 2) as usize;
                self.efreg[idx] as u16
            }
            0x45C0..=0x45C4 => {
                let idx = ((aligned_offset - 0x45C0) >> 2) as usize;
                self.exts[idx] as u16
            }
            _ => 0,
        }
    }

    /// Write a masked 16-bit DSP register in `0x3000..=0x45FF`.
    pub fn write_reg(&mut self, aligned_offset: u32, val: u16, mask: u16) {
        let cur = self.read_reg(aligned_offset);
        let next = (cur & !mask) | (val & mask);

        match aligned_offset {
            0x3000..=0x31FC => {
                let idx = ((aligned_offset - 0x3000) >> 2) as usize;
                self.coef[idx] = next & 0xFFF8;
            }
            0x3200..=0x32FC => {
                let idx = ((aligned_offset - 0x3200) >> 2) as usize;
                self.madrs[idx] = next;
            }
            0x3400..=0x3BFC => {
                let rel = ((aligned_offset - 0x3400) >> 2) as usize;
                let step = rel >> 2;
                let word = rel & 3;
                self.mpro[step][word] = next;
                if next != 0 {
                    self.mpro_active = true;
                } else {
                    self.recompute_mpro_active();
                }
            }
            0x4000..=0x43FC => {
                let rel = ((aligned_offset - 0x4000) >> 2) as usize;
                let idx = rel >> 1;
                let cur_raw = self.temp[idx] & 0x00FF_FFFF;
                let updated = if (rel & 1) == 0 {
                    (cur_raw & 0x00FF_FF00) | i32::from(next & 0xFF)
                } else {
                    (cur_raw & 0x0000_00FF) | (i32::from(next) << 8)
                };
                self.temp[idx] = sign_extend_24(updated);
            }
            0x4400..=0x44FC => {
                let rel = ((aligned_offset - 0x4400) >> 2) as usize;
                let idx = rel >> 1;
                let cur_raw = self.mems[idx] & 0x00FF_FFFF;
                let updated = if (rel & 1) == 0 {
                    (cur_raw & 0x00FF_FF00) | i32::from(next & 0xFF)
                } else {
                    (cur_raw & 0x0000_00FF) | (i32::from(next) << 8)
                };
                self.mems[idx] = sign_extend_24(updated);
            }
            0x4500..=0x457C => {
                let rel = ((aligned_offset - 0x4500) >> 2) as usize;
                let idx = rel >> 1;
                let cur_raw = self.mixs[idx] & 0x000F_FFFF;
                let updated = if (rel & 1) == 0 {
                    (cur_raw & 0x000F_FFF0) | i32::from(next & 0x0F)
                } else {
                    (cur_raw & 0x0000_000F) | (i32::from(next) << 4)
                };
                self.mixs[idx] = sign_extend_20(updated);
            }
            0x4580..=0x45BC => {
                let idx = ((aligned_offset - 0x4580) >> 2) as usize;
                self.efreg[idx] = next as i16;
            }
            0x45C0..=0x45C4 => {
                let idx = ((aligned_offset - 0x45C0) >> 2) as usize;
                self.exts[idx] = next as i16;
            }
            _ => {}
        }
    }

    /// Program a single `MPRO` step (`0..128`) directly from a [`DspOp`].
    #[inline]
    pub fn set_op(&mut self, step: usize, op: DspOp) {
        if step < AICA_DSP_STEPS {
            let words = op.encode();
            self.mpro[step] = words;
            if (words[0] | words[1] | words[2] | words[3]) != 0 {
                self.mpro_active = true;
            } else {
                self.recompute_mpro_active();
            }
        }
    }

    /// Read `INPUTS` (24-bit signed) selected by 6-bit `IRA`.
    #[inline]
    fn read_inputs(&self, ira: u8) -> i32 {
        match ira {
            0x00..=0x1F => self.mems[usize::from(ira)],
            0x20..=0x2F => sign_extend_20(self.mixs[usize::from(ira - 0x20)]) << 4,
            0x30..=0x31 => i32::from(self.exts[usize::from(ira - 0x30)]) << 8,
            _ => 0,
        }
    }

    /// Compute Wave RAM byte address for a DSP `MRD`/`MWT` operation.
    #[inline]
    fn compute_ram_addr(&self, op: DspOp, adrs_reg: i32, rbp_bytes: usize, rbl_mask: u32) -> usize {
        let mut addr = u32::from(self.madrs[usize::from(op.masa & 0x3F)]);
        if op.adreb {
            addr = addr.wrapping_add((adrs_reg & 0x0FFF) as u32);
        }
        if op.nxadr {
            addr = addr.wrapping_add(1);
        }
        if !op.table {
            addr = addr.wrapping_add(self.mdec_ct) & rbl_mask;
        } else {
            addr &= 0xFFFF;
        }
        (rbp_bytes + ((addr as usize) << 1)) & AICA_RAM_MASK
    }

    /// Read one 16-bit sample from Wave RAM and convert to 24-bit signed DSP format.
    #[inline]
    fn read_ram_sample(wave_ram: &[u8], byte_addr: usize, nofl: bool) -> i32 {
        let lo = wave_ram[byte_addr];
        let hi = wave_ram[(byte_addr + 1) & AICA_RAM_MASK];
        let word = u16::from_le_bytes([lo, hi]);
        if nofl {
            i32::from(word as i16) << 8
        } else {
            unpack_aica_float(word)
        }
    }

    /// Write one 24-bit signed DSP sample into Wave RAM (raw 16-bit if `nofl`, else 16-bit float).
    #[inline]
    fn write_ram_sample(wave_ram: &mut [u8], byte_addr: usize, val24: i32, nofl: bool) {
        let word: u16 = if nofl {
            ((clamp_i24(val24) >> 8) as i16) as u16
        } else {
            pack_aica_float(val24)
        };
        let bytes = word.to_le_bytes();
        wave_ram[byte_addr] = bytes[0];
        wave_ram[(byte_addr + 1) & AICA_RAM_MASK] = bytes[1];
    }

    /// Execute one full 128-step DSP cycle (called once per `44.1 kHz` sample).
    pub fn step(&mut self, wave_ram: &mut [u8]) {
        if !self.mpro_active {
            self.mdec_ct = self.mdec_ct.wrapping_sub(1) & 0xFFFF;
            self.mixs = [0; 16];
            return;
        }

        let rbp_bytes = (usize::from(self.rbp & 0x0FFF) << 11) & AICA_RAM_MASK;
        let rbl_mask: u32 = (0x2000u32 << (self.rbl & 3)) - 1;

        let mut acc: i32 = 0;
        let mut y_reg: i32 = 0;
        let mut frc_reg: i32 = 0;
        let mut adrs_reg: i32 = 0;
        let mut mem_rd_val: i32 = 0;
        let mut mem_rd_pending = false;

        for step in 0..AICA_DSP_STEPS {
            let op = DspOp::decode(self.mpro[step]);

            let tra_idx = (usize::from(op.tra) + (self.mdec_ct as usize)) & 0x7F;
            let twa_idx = (usize::from(op.twa) + (self.mdec_ct as usize)) & 0x7F;

            let temp_val = self.temp[tra_idx];
            let inputs = self.read_inputs(op.ira);

            // 1. Shifter operates on previous step's accumulated MAC value.
            let shifted = match op.shift {
                0 => clamp_i24(acc),
                1 => clamp_i24(acc.wrapping_shl(1)),
                2 => sign_extend_24(acc.wrapping_shl(1)),
                _ => sign_extend_24(acc),
            };

            // 2. Writebacks driven by `shifted` / `inputs`.
            if op.twt {
                self.temp[twa_idx] = shifted;
            }
            if op.ewt {
                self.efreg[usize::from(op.ewa & 0x0F)] = (shifted >> 8) as i16;
            }
            if op.frcl {
                if op.shift == 3 {
                    frc_reg = shifted & 0x0FFF;
                } else {
                    frc_reg = sign_extend_13(shifted >> 11);
                }
            }
            if op.adrl {
                if op.shift == 3 {
                    adrs_reg = (shifted >> 12) & 0x0FFF;
                } else {
                    adrs_reg = (inputs >> 16) & 0x0FFF;
                }
            }
            if op.yrl {
                y_reg = inputs;
            }

            // 3. Wave RAM read (`MRD`), `MEMS` store (`IWT`), and Wave RAM write (`MWT`).
            let mut mrd_done = false;
            if op.iwt {
                if mem_rd_pending {
                    self.mems[usize::from(op.iwa & 0x1F)] = mem_rd_val;
                    mem_rd_pending = false;
                } else if op.mrd {
                    let addr = self.compute_ram_addr(op, adrs_reg, rbp_bytes, rbl_mask);
                    let val = Self::read_ram_sample(wave_ram, addr, op.nofl);
                    mem_rd_val = val;
                    self.mems[usize::from(op.iwa & 0x1F)] = val;
                    mrd_done = true;
                } else {
                    self.mems[usize::from(op.iwa & 0x1F)] = mem_rd_val;
                }
            }
            if op.mrd && !mrd_done {
                let addr = self.compute_ram_addr(op, adrs_reg, rbp_bytes, rbl_mask);
                mem_rd_val = Self::read_ram_sample(wave_ram, addr, op.nofl);
                mem_rd_pending = true;
            }
            if op.mwt {
                let addr = self.compute_ram_addr(op, adrs_reg, rbp_bytes, rbl_mask);
                Self::write_ram_sample(wave_ram, addr, shifted, op.nofl);
            }

            // 4. 24x13 MAC updating `acc` for the next step.
            let x: i32 = if op.xsel { inputs } else { temp_val };
            let y: i32 = match op.ysel {
                0 => frc_reg,
                1 => sign_extend_13(i32::from(self.coef[step] >> 3)),
                2 => sign_extend_13(y_reg >> 11),
                _ => (y_reg >> 4) & 0x0FFF,
            };
            let mut b: i32 = if op.zero {
                0
            } else if op.bsel {
                acc
            } else {
                temp_val
            };
            if op.negb {
                b = -b;
            }

            let prod = ((i64::from(x) * i64::from(y)) >> 12) as i32;
            acc = clamp_i26(prod.wrapping_add(b));
        }

        // Decrement ring buffer index and clear MIXS for the next sample's channel accumulation.
        self.mdec_ct = self.mdec_ct.wrapping_sub(1) & 0xFFFF;
        self.mixs = [0; 16];
    }
}
