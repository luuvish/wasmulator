// SPDX-License-Identifier: MIT
//! NEC VR4300i COP1 IEEE-754 Floating-Point Unit (`FR=1` 32×64-bit & `FR=0`
//! 16×64-bit paired FPR modes, `FCR0 = 0x0000_0B00`, `FCR31` rounding modes,
//! `FS` flush-to-zero, exception flags/enables/cause, and full single/double/
//! word/long ISA).

use crate::math::{
    add_f32, add_f64, cmp_f32, cmp_f64, cvt_f32_to_f64, cvt_f32_to_i32, cvt_f32_to_i64,
    cvt_f64_to_f32, cvt_f64_to_i32, cvt_f64_to_i64, cvt_i32_to_f32, cvt_i32_to_f64, cvt_i64_to_f32,
    cvt_i64_to_f64, div_f32, div_f64, flush_input_f32, flush_input_f64, is_nan_f32, is_nan_f64,
    is_snan_f32, is_snan_f64, mul_f32, mul_f64, sqrt_f32, sqrt_f64, sub_f32, sub_f64, FpFlags,
    RoundMode, VR4300_QNAN_F32, VR4300_QNAN_F64,
};

/// `FCR31` (FCSR) bit masks.
pub mod fcr31 {
    /// Rounding mode field mask (`RM[1:0]`, bits 1..=0).
    pub const RM_MASK: u32 = 0x0000_0003;
    /// Sticky IEEE exception flags (`Flags[6:2]`: `I, U, O, Z, V`).
    pub const FLAGS_MASK: u32 = 0x0000_007C;
    /// Trap enable bits (`Enables[11:7]`: `I, U, O, Z, V`).
    pub const ENABLES_MASK: u32 = 0x0000_0F80;
    /// Current instruction exception cause (`Cause[17:12]`: `I, U, O, Z, V, E`).
    pub const CAUSE_MASK: u32 = 0x0003_F000;
    /// Unimplemented operation cause bit (`Cause.E`, bit 17).
    pub const CAUSE_E: u32 = 1 << 17;
    /// Condition code bit `C` (bit 23).
    pub const C: u32 = 1 << 23;
    /// Flush subnormals to zero (`FS`, bit 24).
    pub const FS: u32 = 1 << 24;
    /// Writable bits via `CTC1` (`FS`, `C`, `Cause`, `Enables`, `Flags`, `RM`).
    pub const WRITE_MASK: u32 = 0x0183_FFFF;
}

/// Outcome of executing a COP1 computational instruction.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum FpuExecOutcome {
    /// Instruction executed normally.
    Ok,
    /// Instruction raised an enabled IEEE-754 Floating-Point exception (`ExcCode = 15`).
    Trap,
    /// Unrecognized / reserved format or funct field (`ReservedInstruction`).
    Reserved,
}

/// Pure guest-only NEC VR4300i COP1 FPU architectural state.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct FpuState {
    /// 32 × 64-bit FPRs stored as raw IEEE-754 bit patterns.
    ///
    /// - In `FR = 1` mode: all 32 registers are independent 64-bit slots.
    /// - In `FR = 0` mode: 16 paired 64-bit registers (`0, 2, ..., 30`); even
    ///   single/word accesses touch bits `31..0` of `fpr[r & !1]` and odd
    ///   single/word accesses touch bits `63..32` of `fpr[r & !1]`.
    pub fpr: [u64; 32],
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
    /// NEC VR4300i FPU implementation/revision ID (`0x0000_0B00`).
    pub const DEFAULT_FCR0: u32 = 0x0000_0B00;

    /// Construct deterministic reset VR4300i FPU state.
    pub const fn new() -> Self {
        Self {
            fpr: [0; 32],
            fcr0: Self::DEFAULT_FCR0,
            fcr31: 0,
        }
    }

    /// Reset FPU registers to deterministic initial state.
    pub fn reset(&mut self) {
        *self = Self::new();
    }

    // ---- FR-Aware Register Accessors ----

    /// Read 32-bit single/word FPR value honoring `Status.FR`.
    #[inline(always)]
    pub const fn read_f32_bits(&self, idx: usize, fr: bool) -> u32 {
        let r = idx & 31;
        if fr || (r & 1) == 0 {
            self.fpr[r] as u32
        } else {
            (self.fpr[r & !1] >> 32) as u32
        }
    }

    /// Write 32-bit single/word FPR value honoring `Status.FR`.
    #[inline(always)]
    pub fn write_f32_bits(&mut self, idx: usize, fr: bool, val: u32) {
        let r = idx & 31;
        if fr || (r & 1) == 0 {
            self.fpr[r] = (self.fpr[r] & 0xFFFF_FFFF_0000_0000) | u64::from(val);
        } else {
            let even = r & !1;
            self.fpr[even] = (self.fpr[even] & 0x0000_0000_FFFF_FFFF) | (u64::from(val) << 32);
        }
    }

    /// Read 64-bit double/long FPR value honoring `Status.FR`.
    #[inline(always)]
    pub const fn read_f64_bits(&self, idx: usize, fr: bool) -> u64 {
        let r = if fr { idx & 31 } else { idx & 30 };
        self.fpr[r]
    }

    /// Write 64-bit double/long FPR value honoring `Status.FR`.
    #[inline(always)]
    pub fn write_f64_bits(&mut self, idx: usize, fr: bool, val: u64) {
        let r = if fr { idx & 31 } else { idx & 30 };
        self.fpr[r] = val;
    }

    /// Read FPR `idx` as `f32` honoring `Status.FR`.
    #[inline(always)]
    pub const fn read_f32(&self, idx: usize, fr: bool) -> f32 {
        f32::from_bits(self.read_f32_bits(idx, fr))
    }

    /// Write FPR `idx` from `f32` honoring `Status.FR`.
    #[inline(always)]
    pub fn write_f32(&mut self, idx: usize, fr: bool, val: f32) {
        self.write_f32_bits(idx, fr, val.to_bits());
    }

    /// Read FPR `idx` as `f64` honoring `Status.FR`.
    #[inline(always)]
    pub const fn read_f64(&self, idx: usize, fr: bool) -> f64 {
        f64::from_bits(self.read_f64_bits(idx, fr))
    }

    /// Write FPR `idx` from `f64` honoring `Status.FR`.
    #[inline(always)]
    pub fn write_f64(&mut self, idx: usize, fr: bool, val: f64) {
        self.write_f64_bits(idx, fr, val.to_bits());
    }

    // ---- Control Registers (`FCR0`, `FCR31`) ----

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
    ///
    /// Returns `true` if the newly written `FCR31` immediately triggers an FPU trap
    /// (`(Cause & Enables) != 0 || Cause.E != 0`).
    #[inline]
    pub fn write_fcr(&mut self, fs: usize, val: u32) -> bool {
        if (fs & 31) == 31 {
            self.fcr31 = val & fcr31::WRITE_MASK;
            self.has_enabled_cause()
        } else {
            false
        }
    }

    /// Current FPU condition flag (`FCR31.C`, bit 23).
    #[inline(always)]
    pub const fn cond(&self) -> bool {
        (self.fcr31 & fcr31::C) != 0
    }

    /// Set FPU condition flag (`FCR31.C`, bit 23).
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

    /// True if `FCR31.FS` (flush subnormals to zero, bit 24) is set.
    #[inline(always)]
    pub const fn flush_subnormal(&self) -> bool {
        (self.fcr31 & fcr31::FS) != 0
    }

    /// True if `FCR31.Cause` has an enabled trap bit or `Cause.E` set.
    #[inline(always)]
    const fn has_enabled_cause(&self) -> bool {
        let cause = (self.fcr31 & fcr31::CAUSE_MASK) >> 12;
        let enables = (self.fcr31 & fcr31::ENABLES_MASK) >> 7;
        ((cause & 0x1F) & enables) != 0 || (self.fcr31 & fcr31::CAUSE_E) != 0
    }

    /// Commit IEEE-754 exception `flags` to `FCR31.Cause` (and sticky `FCR31.Flags`
    /// if no trap fires). Returns `true` if a `FloatingPoint` exception must be raised
    /// (in which case the caller MUST NOT write `fd` or `FCR31.C`).
    #[inline]
    fn commit_flags(&mut self, flags: FpFlags) -> bool {
        // Clear previous instruction's Cause bits, install new Cause bits.
        let cause_bits = u32::from(flags.0 & 0x3F) << 12;
        self.fcr31 = (self.fcr31 & !fcr31::CAUSE_MASK) | cause_bits;

        let enables = (self.fcr31 & fcr31::ENABLES_MASK) >> 7;
        let trap = ((u32::from(flags.0) & 0x1F) & enables) != 0 || flags.contains(FpFlags::UNIMPLEMENTED);
        if trap {
            true
        } else {
            // Untrapped: OR non-E exception flags into sticky Flags[6:2].
            let sticky_bits = u32::from(flags.0 & 0x1F) << 2;
            self.fcr31 |= sticky_bits;
            false
        }
    }

    // ---- Computational Operations ----

    /// Execute a `COP1` `FMT.S` (`fmt == 0x10`) instruction.
    pub fn exec_fmt_s(&mut self, funct: u8, fd: usize, fs: usize, ft: usize, fr: bool) -> FpuExecOutcome {
        let mode = self.round_mode();
        let fs_flag = self.flush_subnormal();
        let a = self.read_f32_bits(fs, fr);
        let b = self.read_f32_bits(ft, fr);

        match funct {
            // ADD.S
            0x00 => {
                let (res, flags) = add_f32(a, b, mode, fs_flag);
                if self.commit_flags(flags) {
                    return FpuExecOutcome::Trap;
                }
                self.write_f32_bits(fd, fr, res);
            }
            // SUB.S
            0x01 => {
                let (res, flags) = sub_f32(a, b, mode, fs_flag);
                if self.commit_flags(flags) {
                    return FpuExecOutcome::Trap;
                }
                self.write_f32_bits(fd, fr, res);
            }
            // MUL.S
            0x02 => {
                let (res, flags) = mul_f32(a, b, mode, fs_flag);
                if self.commit_flags(flags) {
                    return FpuExecOutcome::Trap;
                }
                self.write_f32_bits(fd, fr, res);
            }
            // DIV.S
            0x03 => {
                let (res, flags) = div_f32(a, b, mode, fs_flag);
                if self.commit_flags(flags) {
                    return FpuExecOutcome::Trap;
                }
                self.write_f32_bits(fd, fr, res);
            }
            // SQRT.S
            0x04 => {
                let (res, flags) = sqrt_f32(a, mode, fs_flag);
                if self.commit_flags(flags) {
                    return FpuExecOutcome::Trap;
                }
                self.write_f32_bits(fd, fr, res);
            }
            // ABS.S
            0x05 => {
                let (res, flags) = if is_nan_f32(a) {
                    let fl = if is_snan_f32(a) {
                        FpFlags(FpFlags::INVALID)
                    } else {
                        FpFlags::NONE
                    };
                    (VR4300_QNAN_F32, fl)
                } else {
                    (flush_input_f32(a, fs_flag) & 0x7FFF_FFFF, FpFlags::NONE)
                };
                if self.commit_flags(flags) {
                    return FpuExecOutcome::Trap;
                }
                self.write_f32_bits(fd, fr, res);
            }
            // MOV.S (non-arithmetic bit-exact copy; clears Cause, never traps)
            0x06 => {
                self.fcr31 &= !fcr31::CAUSE_MASK;
                self.write_f32_bits(fd, fr, a);
            }
            // NEG.S
            0x07 => {
                let (res, flags) = if is_nan_f32(a) {
                    let fl = if is_snan_f32(a) {
                        FpFlags(FpFlags::INVALID)
                    } else {
                        FpFlags::NONE
                    };
                    (VR4300_QNAN_F32, fl)
                } else {
                    (flush_input_f32(a, fs_flag) ^ 0x8000_0000, FpFlags::NONE)
                };
                if self.commit_flags(flags) {
                    return FpuExecOutcome::Trap;
                }
                self.write_f32_bits(fd, fr, res);
            }
            // ROUND.L.S / TRUNC.L.S / CEIL.L.S / FLOOR.L.S
            0x08..=0x0B => {
                let rmode = match funct {
                    0x08 => RoundMode::NearestEven,
                    0x09 => RoundMode::Trunc,
                    0x0A => RoundMode::Ceil,
                    _ => RoundMode::Floor,
                };
                let (res, flags) = cvt_f32_to_i64(a, rmode, fs_flag);
                if self.commit_flags(flags) {
                    return FpuExecOutcome::Trap;
                }
                self.write_f64_bits(fd, fr, res as u64);
            }
            // ROUND.W.S / TRUNC.W.S / CEIL.W.S / FLOOR.W.S
            0x0C..=0x0F => {
                let rmode = match funct {
                    0x0C => RoundMode::NearestEven,
                    0x0D => RoundMode::Trunc,
                    0x0E => RoundMode::Ceil,
                    _ => RoundMode::Floor,
                };
                let (res, flags) = cvt_f32_to_i32(a, rmode, fs_flag);
                if self.commit_flags(flags) {
                    return FpuExecOutcome::Trap;
                }
                self.write_f32_bits(fd, fr, res as u32);
            }
            // CVT.D.S
            0x21 => {
                let (res, flags) = cvt_f32_to_f64(a, fs_flag);
                if self.commit_flags(flags) {
                    return FpuExecOutcome::Trap;
                }
                self.write_f64_bits(fd, fr, res);
            }
            // CVT.W.S
            0x24 => {
                let (res, flags) = cvt_f32_to_i32(a, mode, fs_flag);
                if self.commit_flags(flags) {
                    return FpuExecOutcome::Trap;
                }
                self.write_f32_bits(fd, fr, res as u32);
            }
            // CVT.L.S
            0x25 => {
                let (res, flags) = cvt_f32_to_i64(a, mode, fs_flag);
                if self.commit_flags(flags) {
                    return FpuExecOutcome::Trap;
                }
                self.write_f64_bits(fd, fr, res as u64);
            }
            // C.cond.S (`0x30..=0x3F`)
            0x30..=0x3F => {
                let (cond, flags) = cmp_f32(a, b, funct & 0x0F, fs_flag);
                if self.commit_flags(flags) {
                    return FpuExecOutcome::Trap;
                }
                self.set_cond(cond);
            }
            _ => return FpuExecOutcome::Reserved,
        }
        FpuExecOutcome::Ok
    }

    /// Execute a `COP1` `FMT.D` (`fmt == 0x11`) instruction.
    pub fn exec_fmt_d(&mut self, funct: u8, fd: usize, fs: usize, ft: usize, fr: bool) -> FpuExecOutcome {
        let mode = self.round_mode();
        let fs_flag = self.flush_subnormal();
        let a = self.read_f64_bits(fs, fr);
        let b = self.read_f64_bits(ft, fr);

        match funct {
            // ADD.D
            0x00 => {
                let (res, flags) = add_f64(a, b, mode, fs_flag);
                if self.commit_flags(flags) {
                    return FpuExecOutcome::Trap;
                }
                self.write_f64_bits(fd, fr, res);
            }
            // SUB.D
            0x01 => {
                let (res, flags) = sub_f64(a, b, mode, fs_flag);
                if self.commit_flags(flags) {
                    return FpuExecOutcome::Trap;
                }
                self.write_f64_bits(fd, fr, res);
            }
            // MUL.D
            0x02 => {
                let (res, flags) = mul_f64(a, b, mode, fs_flag);
                if self.commit_flags(flags) {
                    return FpuExecOutcome::Trap;
                }
                self.write_f64_bits(fd, fr, res);
            }
            // DIV.D
            0x03 => {
                let (res, flags) = div_f64(a, b, mode, fs_flag);
                if self.commit_flags(flags) {
                    return FpuExecOutcome::Trap;
                }
                self.write_f64_bits(fd, fr, res);
            }
            // SQRT.D
            0x04 => {
                let (res, flags) = sqrt_f64(a, mode, fs_flag);
                if self.commit_flags(flags) {
                    return FpuExecOutcome::Trap;
                }
                self.write_f64_bits(fd, fr, res);
            }
            // ABS.D
            0x05 => {
                let (res, flags) = if is_nan_f64(a) {
                    let fl = if is_snan_f64(a) {
                        FpFlags(FpFlags::INVALID)
                    } else {
                        FpFlags::NONE
                    };
                    (VR4300_QNAN_F64, fl)
                } else {
                    (
                        flush_input_f64(a, fs_flag) & 0x7FFF_FFFF_FFFF_FFFF,
                        FpFlags::NONE,
                    )
                };
                if self.commit_flags(flags) {
                    return FpuExecOutcome::Trap;
                }
                self.write_f64_bits(fd, fr, res);
            }
            // MOV.D
            0x06 => {
                self.fcr31 &= !fcr31::CAUSE_MASK;
                self.write_f64_bits(fd, fr, a);
            }
            // NEG.D
            0x07 => {
                let (res, flags) = if is_nan_f64(a) {
                    let fl = if is_snan_f64(a) {
                        FpFlags(FpFlags::INVALID)
                    } else {
                        FpFlags::NONE
                    };
                    (VR4300_QNAN_F64, fl)
                } else {
                    (
                        flush_input_f64(a, fs_flag) ^ 0x8000_0000_0000_0000,
                        FpFlags::NONE,
                    )
                };
                if self.commit_flags(flags) {
                    return FpuExecOutcome::Trap;
                }
                self.write_f64_bits(fd, fr, res);
            }
            // ROUND.L.D / TRUNC.L.D / CEIL.L.D / FLOOR.L.D
            0x08..=0x0B => {
                let rmode = match funct {
                    0x08 => RoundMode::NearestEven,
                    0x09 => RoundMode::Trunc,
                    0x0A => RoundMode::Ceil,
                    _ => RoundMode::Floor,
                };
                let (res, flags) = cvt_f64_to_i64(a, rmode, fs_flag);
                if self.commit_flags(flags) {
                    return FpuExecOutcome::Trap;
                }
                self.write_f64_bits(fd, fr, res as u64);
            }
            // ROUND.W.D / TRUNC.W.D / CEIL.W.D / FLOOR.W.D
            0x0C..=0x0F => {
                let rmode = match funct {
                    0x0C => RoundMode::NearestEven,
                    0x0D => RoundMode::Trunc,
                    0x0E => RoundMode::Ceil,
                    _ => RoundMode::Floor,
                };
                let (res, flags) = cvt_f64_to_i32(a, rmode, fs_flag);
                if self.commit_flags(flags) {
                    return FpuExecOutcome::Trap;
                }
                self.write_f32_bits(fd, fr, res as u32);
            }
            // CVT.S.D
            0x20 => {
                let (res, flags) = cvt_f64_to_f32(a, mode, fs_flag);
                if self.commit_flags(flags) {
                    return FpuExecOutcome::Trap;
                }
                self.write_f32_bits(fd, fr, res);
            }
            // CVT.W.D
            0x24 => {
                let (res, flags) = cvt_f64_to_i32(a, mode, fs_flag);
                if self.commit_flags(flags) {
                    return FpuExecOutcome::Trap;
                }
                self.write_f32_bits(fd, fr, res as u32);
            }
            // CVT.L.D
            0x25 => {
                let (res, flags) = cvt_f64_to_i64(a, mode, fs_flag);
                if self.commit_flags(flags) {
                    return FpuExecOutcome::Trap;
                }
                self.write_f64_bits(fd, fr, res as u64);
            }
            // C.cond.D (`0x30..=0x3F`)
            0x30..=0x3F => {
                let (cond, flags) = cmp_f64(a, b, funct & 0x0F, fs_flag);
                if self.commit_flags(flags) {
                    return FpuExecOutcome::Trap;
                }
                self.set_cond(cond);
            }
            _ => return FpuExecOutcome::Reserved,
        }
        FpuExecOutcome::Ok
    }

    /// Execute a `COP1` `FMT.W` (`fmt == 0x14`) instruction (`CVT.S.W`, `CVT.D.W`).
    pub fn exec_fmt_w(&mut self, funct: u8, fd: usize, fs: usize, fr: bool) -> FpuExecOutcome {
        let mode = self.round_mode();
        let val = self.read_f32_bits(fs, fr) as i32;
        match funct {
            // CVT.S.W
            0x20 => {
                let (res, flags) = cvt_i32_to_f32(val, mode);
                if self.commit_flags(flags) {
                    return FpuExecOutcome::Trap;
                }
                self.write_f32_bits(fd, fr, res);
            }
            // CVT.D.W
            0x21 => {
                let (res, flags) = cvt_i32_to_f64(val);
                if self.commit_flags(flags) {
                    return FpuExecOutcome::Trap;
                }
                self.write_f64_bits(fd, fr, res);
            }
            _ => return FpuExecOutcome::Reserved,
        }
        FpuExecOutcome::Ok
    }

    /// Execute a `COP1` `FMT.L` (`fmt == 0x15`) instruction (`CVT.S.L`, `CVT.D.L`).
    pub fn exec_fmt_l(&mut self, funct: u8, fd: usize, fs: usize, fr: bool) -> FpuExecOutcome {
        let mode = self.round_mode();
        let val = self.read_f64_bits(fs, fr) as i64;
        match funct {
            // CVT.S.L
            0x20 => {
                let (res, flags) = cvt_i64_to_f32(val, mode);
                if self.commit_flags(flags) {
                    return FpuExecOutcome::Trap;
                }
                self.write_f32_bits(fd, fr, res);
            }
            // CVT.D.L
            0x21 => {
                let (res, flags) = cvt_i64_to_f64(val, mode);
                if self.commit_flags(flags) {
                    return FpuExecOutcome::Trap;
                }
                self.write_f64_bits(fd, fr, res);
            }
            _ => return FpuExecOutcome::Reserved,
        }
        FpuExecOutcome::Ok
    }
}
