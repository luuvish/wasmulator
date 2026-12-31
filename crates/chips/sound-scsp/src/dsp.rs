// SPDX-License-Identifier: MIT
//! 128-Step Programmable Sega Saturn Yamaha YMF292-F SCSP DSP (`0x100700..=0x100FFF`,
//! ring buffer `RBP`/`RBL` at `0x100402`).
//!
//! Executes all 128 microprogram steps per `44.1 kHz` audio sample with:
//! - 24×13-bit signed MAC (`X * Y >> 12 + B` -> 26-bit `ACC` -> `SHIFT` -> 24-bit `SHIFTED`)
//! - `COEF[64]` 13-bit signed coefficients (`0x700..=0x77F`, bits `15:3`)
//! - `MADRS[32]` 16-bit Sound RAM delay offsets (`0x780..=0x7BF`)
//! - `MPRO[128]` 64-bit microinstructions (`0x800..=0xBFF`, 4 × 16-bit words per step)
//! - `TEMP[128]` 24-bit ring-indexed scratch RAM (`0xC00..=0xDFF`, `+0`=low 8, `+2`=high 16)
//! - `MEMS[32]` 24-bit Sound RAM delay input registers (`0xE00..=0xE7F`, `+0`=low 8, `+2`=high 16)
//! - `MIXS[16]` 20-bit slot mix inputs (`0xE80..=0xEBF`, `+0`=low 4, `+2`=high 16)
//! - `EFREG[16]` 16-bit effect outputs (`0xEC0..=0xEDF`)
//! - `EXTS[2]` 16-bit external CD-DA stereo inputs (`0xEE0..=0xEE3`)
//! - Big-endian Sound RAM delay reads/writes supporting both 16-bit SCSP floating-point
//!   (`PACK`/`UNPACK`) and raw 16-bit linear (`NOFL`) formats.

#[cfg(feature = "serde")]
use serde::{Deserialize, Serialize};

use crate::{SCSP_DSP_STEPS, SCSP_RAM_MASK};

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

/// Encode a 13-bit signed DSP coefficient (`-4096..=+4095`) into SCSP `COEF` register bits `15:3`.
#[inline]
pub const fn encode_dsp_coef(signed_13bit: i16) -> u16 {
    ((signed_13bit as u16) & 0x1FFF) << 3
}

/// Compress a 24-bit signed DSP sample into Yamaha SCSP 16-bit floating-point format
/// (`S[15] | E[14:11] | M[10:0]`, preserving `PACK(0) == 0`, exact sign, and 12-bit precision
/// across the full 24-bit dynamic range).
#[inline]
pub const fn pack_scsp_float(val24: i32) -> u16 {
    let clamped = clamp_i24(val24);
    let sign = if clamped < 0 { 1u16 } else { 0u16 };
    let mag: u32 = if clamped < 0 {
        (!clamped as u32) & 0x007F_FFFF
    } else {
        (clamped as u32) & 0x007F_FFFF
    };

    if mag < 0x800 {
        (sign << 15) | (mag as u16)
    } else {
        let top_bit = 31 - mag.leading_zeros();
        let exp = (top_bit - 10) as u16;
        let shift = top_bit - 11;
        let mant = ((mag >> shift) & 0x7FF) as u16;
        (sign << 15) | (exp << 11) | mant
    }
}

/// Decompress a Yamaha SCSP 16-bit floating-point Sound RAM word back into a 24-bit signed sample.
#[inline]
pub const fn unpack_scsp_float(packed: u16) -> i32 {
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

/// Decoded 64-bit Yamaha YMF292-F SCSP DSP `MPRO` microinstruction.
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
    /// Multiplier `Y` select (`0=FRC_REG, 1=COEF[coef], 2=Y_REG[23:11], 3=Y_REG[15:4]`).
    pub ysel: u8,
    /// Input Read Address (`0x00..=0x1F` `MEMS`, `0x20..=0x2F` `MIXS`, `0x30..=0x31` `EXTS`).
    pub ira: u8,
    /// `MEMS` write trigger (stores Sound RAM read result).
    pub iwt: bool,
    /// `MEMS` write address (`0..=31`).
    pub iwa: u8,
    /// Sound RAM table mode (`false` = ring buffer with `MDEC_CT & RBL`, `true` = flat table).
    pub table: bool,
    /// Sound RAM write trigger.
    pub mwt: bool,
    /// Sound RAM read trigger.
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
    /// Disable 16-bit float compression (`true` = raw 16-bit linear PCM in Sound RAM).
    pub nofl: bool,
    /// `COEF` index (`0..=63`, word 3 bits `14:9`).
    pub coef: u8,
    /// `MADRS` index (`0..=31`, word 3 bits `8:4`).
    pub masa: u8,
    /// Add `ADRS_REG` to Sound RAM address (word 3 bit `3`).
    pub adreb: bool,
    /// Add `+1` to Sound RAM address (word 3 bit `2`).
    pub nxadr: bool,
}

impl DspOp {
    /// Decode four 16-bit big-endian SCSP `MPRO` words into a [`DspOp`].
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
            coef: ((w[3] >> 9) & 0x3F) as u8,
            masa: ((w[3] >> 4) & 0x1F) as u8,
            adreb: ((w[3] >> 3) & 1) != 0,
            nxadr: ((w[3] >> 2) & 1) != 0,
        }
    }

    /// Encode this [`DspOp`] into four 16-bit SCSP `MPRO` words (`[word0, word1, word2, word3]`).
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
            | (((self.coef & 0x3F) as u16) << 9)
            | (((self.masa & 0x1F) as u16) << 4)
            | ((self.adreb as u16) << 3)
            | ((self.nxadr as u16) << 2);
        [w0, w1, w2, w3]
    }
}

/// Complete state of the 128-step Yamaha YMF292-F SCSP programmable DSP.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct Dsp {
    /// `COEF[64]` (`0x700..=0x77F`, 13-bit signed in bits `15:3`).
    #[cfg_attr(feature = "serde", serde(with = "crate::serde_helpers::array_fixed"))]
    pub coef: [u16; 64],
    /// `MADRS[32]` (`0x780..=0x7BF`, 16-bit Sound RAM delay offsets).
    pub madrs: [u16; 32],
    /// `MPRO[128]` (`0x800..=0xBFF`, 4 × 16-bit words per step).
    #[cfg_attr(feature = "serde", serde(with = "crate::serde_helpers::array_fixed"))]
    pub mpro: [[u16; 4]; SCSP_DSP_STEPS],
    /// `TEMP[128]` (`0xC00..=0xDFF`, 24-bit signed scratch ring RAM).
    #[cfg_attr(feature = "serde", serde(with = "crate::serde_helpers::array_fixed"))]
    pub temp: [i32; 128],
    /// `MEMS[32]` (`0xE00..=0xE7F`, 24-bit signed Sound RAM input registers).
    pub mems: [i32; 32],
    /// `MIXS[16]` (`0xE80..=0xEBF`, 20-bit signed slot mix inputs).
    pub mixs: [i32; 16],
    /// `EFREG[16]` (`0xEC0..=0xEDF`, 16-bit signed effect outputs).
    pub efreg: [i16; 16],
    /// `EXTS[2]` (`0xEE0..=0xEE3`, 16-bit signed external CD-DA stereo inputs).
    pub exts: [i16; 2],
    /// Ring Buffer Pointer (`0x402` bits `6:0`, 4K-word / 8 KiB base: `rbp << 13` bytes).
    pub rbp: u8,
    /// Ring Buffer Length (`0x402` bits `8:7`: `0=8K, 1=16K, 2=32K, 3=64K` samples).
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
    /// Construct a fresh, zeroed SCSP DSP state.
    pub const fn new() -> Self {
        Self {
            coef: [0; 64],
            madrs: [0; 32],
            mpro: [[0; 4]; SCSP_DSP_STEPS],
            temp: [0; 128],
            mems: [0; 32],
            mixs: [0; 16],
            efreg: [0; 16],
            exts: [0; 2],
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

    /// Read `RBP`/`RBL` register (`0x402`).
    #[inline]
    pub const fn read_ring_reg(&self) -> u16 {
        (((self.rbl & 3) as u16) << 7) | ((self.rbp & 0x7F) as u16)
    }

    /// Write masked `RBP`/`RBL` register (`0x402`).
    #[inline]
    pub fn write_ring_reg(&mut self, val: u16, mask: u16) {
        let next = (self.read_ring_reg() & !mask) | (val & mask);
        self.rbl = ((next >> 7) & 3) as u8;
        self.rbp = (next & 0x7F) as u8;
    }

    /// Read a 16-bit DSP register at aligned even offset in `0x700..=0xFFE`.
    pub fn read_reg(&self, aligned_offset: u32) -> u16 {
        match aligned_offset {
            0x700..=0x77E => {
                let idx = ((aligned_offset - 0x700) >> 1) as usize;
                self.coef[idx] & 0xFFF8
            }
            0x780..=0x7BE => {
                let idx = ((aligned_offset - 0x780) >> 1) as usize;
                self.madrs[idx]
            }
            0x800..=0xBFE => {
                let rel = ((aligned_offset - 0x800) >> 1) as usize;
                let step = rel >> 2;
                let word = rel & 3;
                self.mpro[step][word]
            }
            0xC00..=0xDFE => {
                let rel = ((aligned_offset - 0xC00) >> 1) as usize;
                let idx = rel >> 1;
                if (rel & 1) == 0 {
                    (self.temp[idx] & 0xFF) as u16
                } else {
                    ((self.temp[idx] >> 8) & 0xFFFF) as u16
                }
            }
            0xE00..=0xE7E => {
                let rel = ((aligned_offset - 0xE00) >> 1) as usize;
                let idx = rel >> 1;
                if (rel & 1) == 0 {
                    (self.mems[idx] & 0xFF) as u16
                } else {
                    ((self.mems[idx] >> 8) & 0xFFFF) as u16
                }
            }
            0xE80..=0xEBE => {
                let rel = ((aligned_offset - 0xE80) >> 1) as usize;
                let idx = rel >> 1;
                if (rel & 1) == 0 {
                    (self.mixs[idx] & 0x0F) as u16
                } else {
                    ((self.mixs[idx] >> 4) & 0xFFFF) as u16
                }
            }
            0xEC0..=0xEDE => {
                let idx = ((aligned_offset - 0xEC0) >> 1) as usize;
                self.efreg[idx] as u16
            }
            0xEE0..=0xEE2 => {
                let idx = ((aligned_offset - 0xEE0) >> 1) as usize;
                self.exts[idx] as u16
            }
            _ => 0,
        }
    }

    /// Write a masked 16-bit DSP register at aligned even offset in `0x700..=0xFFE`.
    pub fn write_reg(&mut self, aligned_offset: u32, val: u16, mask: u16) {
        let cur = self.read_reg(aligned_offset);
        let next = (cur & !mask) | (val & mask);

        match aligned_offset {
            0x700..=0x77E => {
                let idx = ((aligned_offset - 0x700) >> 1) as usize;
                self.coef[idx] = next & 0xFFF8;
            }
            0x780..=0x7BE => {
                let idx = ((aligned_offset - 0x780) >> 1) as usize;
                self.madrs[idx] = next;
            }
            0x800..=0xBFE => {
                let rel = ((aligned_offset - 0x800) >> 1) as usize;
                let step = rel >> 2;
                let word = rel & 3;
                self.mpro[step][word] = next;
                if next != 0 {
                    self.mpro_active = true;
                } else {
                    self.recompute_mpro_active();
                }
            }
            0xC00..=0xDFE => {
                let rel = ((aligned_offset - 0xC00) >> 1) as usize;
                let idx = rel >> 1;
                let cur_raw = self.temp[idx] & 0x00FF_FFFF;
                let updated = if (rel & 1) == 0 {
                    (cur_raw & 0x00FF_FF00) | i32::from(next & 0xFF)
                } else {
                    (cur_raw & 0x0000_00FF) | (i32::from(next) << 8)
                };
                self.temp[idx] = sign_extend_24(updated);
            }
            0xE00..=0xE7E => {
                let rel = ((aligned_offset - 0xE00) >> 1) as usize;
                let idx = rel >> 1;
                let cur_raw = self.mems[idx] & 0x00FF_FFFF;
                let updated = if (rel & 1) == 0 {
                    (cur_raw & 0x00FF_FF00) | i32::from(next & 0xFF)
                } else {
                    (cur_raw & 0x0000_00FF) | (i32::from(next) << 8)
                };
                self.mems[idx] = sign_extend_24(updated);
            }
            0xE80..=0xEBE => {
                let rel = ((aligned_offset - 0xE80) >> 1) as usize;
                let idx = rel >> 1;
                let cur_raw = self.mixs[idx] & 0x000F_FFFF;
                let updated = if (rel & 1) == 0 {
                    (cur_raw & 0x000F_FFF0) | i32::from(next & 0x0F)
                } else {
                    (cur_raw & 0x0000_000F) | (i32::from(next) << 4)
                };
                self.mixs[idx] = sign_extend_20(updated);
            }
            0xEC0..=0xEDE => {
                let idx = ((aligned_offset - 0xEC0) >> 1) as usize;
                self.efreg[idx] = next as i16;
            }
            0xEE0..=0xEE2 => {
                let idx = ((aligned_offset - 0xEE0) >> 1) as usize;
                self.exts[idx] = next as i16;
            }
            _ => {}
        }
    }

    /// Program a single `MPRO` step (`0..128`) directly from a [`DspOp`].
    #[inline]
    pub fn set_op(&mut self, step: usize, op: DspOp) {
        if step < SCSP_DSP_STEPS {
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

    /// Compute Sound RAM byte address for a DSP `MRD`/`MWT` operation.
    #[inline]
    fn compute_ram_addr(&self, op: DspOp, adrs_reg: i32, rbp_bytes: usize, rbl_mask: u32) -> usize {
        let mut addr = u32::from(self.madrs[usize::from(op.masa & 0x1F)]);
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
        (rbp_bytes + ((addr as usize) << 1)) & SCSP_RAM_MASK
    }

    /// Read one big-endian 16-bit sample from Sound RAM and convert to 24-bit signed DSP format.
    #[inline]
    fn read_ram_sample(sound_ram: &[u8], byte_addr: usize, nofl: bool) -> i32 {
        let hi = sound_ram[byte_addr];
        let lo = sound_ram[(byte_addr + 1) & SCSP_RAM_MASK];
        let word = u16::from_be_bytes([hi, lo]);
        if nofl {
            i32::from(word as i16) << 8
        } else {
            unpack_scsp_float(word)
        }
    }

    /// Write one 24-bit signed DSP sample into Sound RAM (big-endian; raw 16-bit if `nofl`, else
    /// 16-bit SCSP float).
    #[inline]
    fn write_ram_sample(sound_ram: &mut [u8], byte_addr: usize, val24: i32, nofl: bool) {
        let word: u16 = if nofl {
            ((clamp_i24(val24) >> 8) as i16) as u16
        } else {
            pack_scsp_float(val24)
        };
        let bytes = word.to_be_bytes();
        sound_ram[byte_addr] = bytes[0];
        sound_ram[(byte_addr + 1) & SCSP_RAM_MASK] = bytes[1];
    }

    /// Execute one full 128-step SCSP DSP cycle (called once per `44.1 kHz` sample).
    ///
    /// When no `MPRO` step is active (default/passthrough state), `exts[0..2]` remain intact
    /// so external CD-DA stereo continues routing through slots `16`/`17` (`EFSDL`/`EFPAN`).
    pub fn step(&mut self, sound_ram: &mut [u8]) {
        if !self.mpro_active {
            self.mdec_ct = self.mdec_ct.wrapping_sub(1) & 0xFFFF;
            self.mixs = [0; 16];
            return;
        }

        let rbp_bytes = (usize::from(self.rbp & 0x7F) << 13) & SCSP_RAM_MASK;
        let rbl_mask: u32 = (0x2000u32 << (self.rbl & 3)) - 1;

        let mut acc: i32 = 0;
        let mut y_reg: i32 = 0;
        let mut frc_reg: i32 = 0;
        let mut adrs_reg: i32 = 0;
        let mut mem_rd_val: i32 = 0;
        let mut mem_rd_pending = false;

        for step in 0..SCSP_DSP_STEPS {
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

            // 3. Sound RAM read (`MRD`), `MEMS` store (`IWT`), and Sound RAM write (`MWT`).
            let mut mrd_done = false;
            if op.iwt {
                if mem_rd_pending {
                    self.mems[usize::from(op.iwa & 0x1F)] = mem_rd_val;
                    mem_rd_pending = false;
                } else if op.mrd {
                    let addr = self.compute_ram_addr(op, adrs_reg, rbp_bytes, rbl_mask);
                    let val = Self::read_ram_sample(sound_ram, addr, op.nofl);
                    mem_rd_val = val;
                    self.mems[usize::from(op.iwa & 0x1F)] = val;
                    mrd_done = true;
                } else {
                    self.mems[usize::from(op.iwa & 0x1F)] = mem_rd_val;
                }
            }
            if op.mrd && !mrd_done {
                let addr = self.compute_ram_addr(op, adrs_reg, rbp_bytes, rbl_mask);
                mem_rd_val = Self::read_ram_sample(sound_ram, addr, op.nofl);
                mem_rd_pending = true;
            }
            if op.mwt {
                let addr = self.compute_ram_addr(op, adrs_reg, rbp_bytes, rbl_mask);
                Self::write_ram_sample(sound_ram, addr, shifted, op.nofl);
            }

            // 4. 24x13 MAC updating `acc` for the next step.
            let x: i32 = if op.xsel { inputs } else { temp_val };
            let y: i32 = match op.ysel {
                0 => frc_reg,
                1 => sign_extend_13(i32::from(self.coef[usize::from(op.coef & 0x3F)] >> 3)),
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

        // Decrement ring buffer index and clear MIXS for the next sample's slot accumulation.
        self.mdec_ct = self.mdec_ct.wrapping_sub(1) & 0xFFFF;
        self.mixs = [0; 16];
    }
}
