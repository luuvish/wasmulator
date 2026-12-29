// SPDX-License-Identifier: MIT
//! MIPS32 / Allegrex COP1 Floating-Point Unit (32 × IEEE 754 `f32`).
//!
//! Stores all 32 single-precision FPRs as raw `u32` IEEE 754 bit patterns so
//! register transfers (`mfc1`/`mtc1`/`lwc1`/`swc1`/`mov.s`/`abs.s`/`neg.s`),
//! equality checks, and `serde` SaveStates preserve NaN payloads and `-0.0`
//! bit-for-bit.

use crate::math::{cvt_f32_to_i32, sqrt_f32, RoundMode};

/// FCR31 (FCSR) bit masks.
pub mod fcr31 {
    /// Rounding mode field mask (`RM[1:0]`).
    pub const RM_MASK: u32 = 0x0000_0003;
    /// Condition code bit `C` (bit 23).
    pub const C: u32 = 1 << 23;
    /// Flush-to-zero bit `FS` (bit 24).
    pub const FS: u32 = 1 << 24;
    /// Writable bits via `CTC1` (`FS`, `C`, `Cause`, `Enables`, `Flags`, `RM`).
    pub const WRITE_MASK: u32 = 0x0183_FFFF;
}

/// Pure guest-only COP1 FPU architectural state.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct FpuState {
    /// 32 single-precision FPRs stored as raw IEEE 754 `u32` bit patterns.
    pub fpr: [u32; 32],
    /// FPU Implementation/Revision register (`FCR0`, read-only via `CFC1 $rt, $0`).
    pub fcr0: u32,
    /// FPU Control/Status register (`FCR31`, read/write via `CFC1`/`CTC1 $rt, $31`).
    pub fcr31: u32,
}

impl Default for FpuState {
    fn default() -> Self {
        Self::new()
    }
}

impl FpuState {
    /// Allegrex FPU implementation/revision ID (`S` single-precision supported).
    pub const DEFAULT_FCR0: u32 = 0x0000_3351;

    /// Construct deterministic zeroed FPU state.
    pub const fn new() -> Self {
        Self {
            fpr: [0; 32],
            fcr0: Self::DEFAULT_FCR0,
            fcr31: 0,
        }
    }

    /// Reset FPU registers to initial state.
    pub fn reset(&mut self) {
        *self = Self::new();
    }

    /// Read FPR `idx` as raw `u32` bits.
    #[inline(always)]
    pub const fn read_bits(&self, idx: usize) -> u32 {
        self.fpr[idx & 31]
    }

    /// Write FPR `idx` as raw `u32` bits.
    #[inline(always)]
    pub fn write_bits(&mut self, idx: usize, val: u32) {
        self.fpr[idx & 31] = val;
    }

    /// Read FPR `idx` as `f32`.
    #[inline(always)]
    pub const fn read_f32(&self, idx: usize) -> f32 {
        f32::from_bits(self.fpr[idx & 31])
    }

    /// Write FPR `idx` from `f32`.
    #[inline(always)]
    pub fn write_f32(&mut self, idx: usize, val: f32) {
        self.fpr[idx & 31] = val.to_bits();
    }

    /// Read FPU control register (`CFC1`).
    #[inline(always)]
    pub const fn read_fcr(&self, fs: usize) -> u32 {
        match fs & 31 {
            0 => self.fcr0,
            31 => self.fcr31,
            _ => 0,
        }
    }

    /// Write FPU control register (`CTC1`).
    #[inline(always)]
    pub fn write_fcr(&mut self, fs: usize, val: u32) {
        if (fs & 31) == 31 {
            self.fcr31 = val & fcr31::WRITE_MASK;
        }
    }

    /// Current FPU condition flag (`FCR31.C`, bit 23).
    #[inline(always)]
    pub const fn cond(&self) -> bool {
        (self.fcr31 & fcr31::C) != 0
    }

    /// Update FPU condition flag (`FCR31.C`, bit 23).
    #[inline(always)]
    pub fn set_cond(&mut self, cond: bool) {
        if cond {
            self.fcr31 |= fcr31::C;
        } else {
            self.fcr31 &= !fcr31::C;
        }
    }

    /// Current FPU rounding mode (`FCR31[1:0]`).
    #[inline(always)]
    pub const fn round_mode(&self) -> RoundMode {
        RoundMode::from_fcr31(self.fcr31)
    }

    /// Execute a `COP1` `FMT.S` (`fmt == 0x10`) instruction.
    ///
    /// Returns `true` if recognized, `false` if reserved/unknown.
    #[inline]
    pub fn exec_fmt_s(&mut self, funct: u8, fd: usize, fs: usize, ft: usize, gpr_rt: u32) -> bool {
        match funct {
            // ADD.S
            0x00 => {
                let r = self.read_f32(fs) + self.read_f32(ft);
                self.write_f32(fd, r);
            }
            // SUB.S
            0x01 => {
                let r = self.read_f32(fs) - self.read_f32(ft);
                self.write_f32(fd, r);
            }
            // MUL.S
            0x02 => {
                let r = self.read_f32(fs) * self.read_f32(ft);
                self.write_f32(fd, r);
            }
            // DIV.S
            0x03 => {
                let r = self.read_f32(fs) / self.read_f32(ft);
                self.write_f32(fd, r);
            }
            // SQRT.S
            0x04 => {
                let r = sqrt_f32(self.read_f32(fs));
                self.write_f32(fd, r);
            }
            // ABS.S (bit-exact clear sign bit)
            0x05 => {
                self.write_bits(fd, self.read_bits(fs) & 0x7FFF_FFFF);
            }
            // MOV.S (bit-exact copy)
            0x06 => {
                self.write_bits(fd, self.read_bits(fs));
            }
            // NEG.S (bit-exact flip sign bit)
            0x07 => {
                self.write_bits(fd, self.read_bits(fs) ^ 0x8000_0000);
            }
            // ROUND.W.S
            0x0C => {
                let i = cvt_f32_to_i32(self.read_f32(fs), RoundMode::NearestEven);
                self.write_bits(fd, i as u32);
            }
            // TRUNC.W.S
            0x0D => {
                let i = cvt_f32_to_i32(self.read_f32(fs), RoundMode::Trunc);
                self.write_bits(fd, i as u32);
            }
            // CEIL.W.S
            0x0E => {
                let i = cvt_f32_to_i32(self.read_f32(fs), RoundMode::Ceil);
                self.write_bits(fd, i as u32);
            }
            // FLOOR.W.S
            0x0F => {
                let i = cvt_f32_to_i32(self.read_f32(fs), RoundMode::Floor);
                self.write_bits(fd, i as u32);
            }
            // MOVCF.S (`MOVF.S` if ft[0] == 0, `MOVT.S` if ft[0] == 1)
            0x11 => {
                let want = (ft & 1) != 0;
                if self.cond() == want {
                    self.write_bits(fd, self.read_bits(fs));
                }
            }
            // MOVZ.S
            0x12 => {
                if gpr_rt == 0 {
                    self.write_bits(fd, self.read_bits(fs));
                }
            }
            // MOVN.S
            0x13 => {
                if gpr_rt != 0 {
                    self.write_bits(fd, self.read_bits(fs));
                }
            }
            // CVT.W.S (uses FCR31 rounding mode)
            0x24 => {
                let mode = self.round_mode();
                let i = cvt_f32_to_i32(self.read_f32(fs), mode);
                self.write_bits(fd, i as u32);
            }
            // C.cond.S (`0x30..=0x3F`)
            0x30..=0x3F => {
                let a = self.read_f32(fs);
                let b = self.read_f32(ft);
                let unordered = a.is_nan() || b.is_nan();
                let cond = if unordered {
                    (funct & 0x01) != 0
                } else {
                    ((funct & 0x02) != 0 && a == b) || ((funct & 0x04) != 0 && a < b)
                };
                self.set_cond(cond);
            }
            _ => return false,
        }
        true
    }

    /// Execute a `COP1` `FMT.W` (`fmt == 0x14`) instruction (`CVT.S.W`).
    #[inline]
    pub fn exec_fmt_w(&mut self, funct: u8, fd: usize, fs: usize) -> bool {
        if funct == 0x20 {
            let i = self.read_bits(fs) as i32;
            self.write_f32(fd, i as f32);
            true
        } else {
            false
        }
    }
}
