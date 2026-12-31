// SPDX-License-Identifier: MIT
//! Bit-exact pure-integer `#![no_std]` IEEE-754 single-precision FPU for NEC V810 (NVC).
//!
//! Implements all 8 V810 Format VII (`0x3E`) floating-point instructions:
//! `CMPF.S`, `CVT.WS`, `CVT.SW`, `ADDF.S`, `SUBF.S`, `MULF.S`, `DIVF.S`, `TRNC.SW`.
//!
//! Pure integer soft-float guarantees 100% bit-identical results and exact sticky
//! `PSW` flags (`FPR`/`FUD`/`FOV`/`FZD`/`FIV`/`FRO`) across x86_64, aarch64, and
//! `wasm32-unknown-unknown` with zero `std` or `libm` dependency.

use crate::state::{ecode, psw_bit, vec_addr};

/// Architectural NEC V810 trapping floating-point exception kind.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum FpuTrap {
    /// Floating-point Reserved Operand (`FRO`, `EICC = 0xFF60`).
    ReservedOperand,
    /// Floating-point Overflow (`FOV`, `EICC = 0xFF64`).
    Overflow,
    /// Floating-point Zero Divide (`FZD`, `EICC = 0xFF68`).
    ZeroDivide,
    /// Floating-point Invalid Operation (`FIV`, `EICC = 0xFF70`).
    InvalidOp,
}

impl FpuTrap {
    /// Exception cause code (`ECR.EICC`).
    #[inline(always)]
    pub const fn ecode(self) -> u16 {
        match self {
            Self::ReservedOperand => ecode::FPU_FRO,
            Self::Overflow => ecode::FPU_FOV,
            Self::ZeroDivide => ecode::FPU_FZD,
            Self::InvalidOp => ecode::FPU_FIV,
        }
    }

    /// Handler vector address (`0xFFFF_FF60`).
    #[inline(always)]
    pub const fn vector(self) -> u32 {
        vec_addr::FPU_EXCEPTION
    }
}

/// Result of executing one V810 FPU operation.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct FpuOutcome {
    /// Destination GPR value to store (`None` for `CMPF.S` or trapping aborts).
    pub result: Option<u32>,
    /// `PSW.Z` flag value (applied when `trap.is_none()`).
    pub z: bool,
    /// `PSW.S` flag value (applied when `trap.is_none()`).
    pub s: bool,
    /// Optional `PSW.CY` flag value (`None` preserves `PSW.CY`, for `CVT.SW`/`TRNC.SW`).
    pub cy: Option<bool>,
    /// Sticky FPU flags to OR into `PSW` (`FPR | FUD | FOV | FZD | FIV | FRO`).
    pub fp_flags: u32,
    /// Trapping V810 FPU exception, if triggered.
    pub trap: Option<FpuTrap>,
}

impl FpuOutcome {
    #[inline(always)]
    const fn trapped(trap: FpuTrap, fp_flags: u32) -> Self {
        Self {
            result: None,
            z: false,
            s: false,
            cy: None,
            fp_flags,
            trap: Some(trap),
        }
    }

    #[inline(always)]
    const fn float_value(bits: u32, fp_flags: u32) -> Self {
        let is_zero = (bits & 0x7FFF_FFFF) == 0;
        let is_neg = !is_zero && ((bits >> 31) != 0);
        Self {
            result: Some(bits),
            z: is_zero,
            s: is_neg,
            cy: Some(is_neg),
            fp_flags,
            trap: None,
        }
    }

    #[inline(always)]
    const fn int_value(val: i32, fp_flags: u32) -> Self {
        Self {
            result: Some(val as u32),
            z: val == 0,
            s: val < 0,
            cy: None,
            fp_flags,
            trap: None,
        }
    }
}

/// Unpacked classification helpers for IEEE-754 single-precision (`u32` bit pattern).
#[inline(always)]
const fn f32_sign(bits: u32) -> bool {
    (bits >> 31) != 0
}

#[inline(always)]
const fn f32_exp(bits: u32) -> u32 {
    (bits >> 23) & 0xFF
}

#[inline(always)]
const fn f32_frac(bits: u32) -> u32 {
    bits & 0x007F_FFFF
}

#[inline(always)]
const fn is_zero(bits: u32) -> bool {
    (bits & 0x7FFF_FFFF) == 0
}

#[inline(always)]
const fn is_subnormal(bits: u32) -> bool {
    f32_exp(bits) == 0 && f32_frac(bits) != 0
}

#[inline(always)]
const fn is_inf(bits: u32) -> bool {
    f32_exp(bits) == 0xFF && f32_frac(bits) == 0
}

#[inline(always)]
const fn is_nan(bits: u32) -> bool {
    f32_exp(bits) == 0xFF && f32_frac(bits) != 0
}

/// NEC V810 reserved operands: subnormal (denormal) values and NaNs.
#[inline(always)]
const fn is_reserved_operand(bits: u32) -> bool {
    is_subnormal(bits) || is_nan(bits)
}

#[inline(always)]
const fn inf_bits(sign: bool) -> u32 {
    ((sign as u32) << 31) | 0x7F80_0000
}

#[inline(always)]
const fn zero_bits(sign: bool) -> u32 {
    (sign as u32) << 31
}

/// Round and pack a normalized significand (`0x4000_0000 <= sig < 0x8000_0000`, bit 30 = implicit `1`,
/// bits `29..7` = 23 fraction bits, bit `6` = guard, bit `5` = round, bits `4..0` = sticky)
/// using IEEE-754 Round-to-Nearest, Ties-to-Even.
#[inline]
const fn pack_round_nearest_even(sign: bool, mut exp_unbiased: i32, sig: u64) -> FpuOutcome {
    let mut q = (sig >> 7) as u32;
    let rem = sig & 0x7F;
    let inexact = rem != 0;
    let round_up = rem > 0x40 || (rem == 0x40 && (q & 1) != 0);
    if round_up {
        q += 1;
        if q == 0x0100_0000 {
            q >>= 1;
            exp_unbiased += 1;
        }
    }

    let biased_exp = exp_unbiased + 127;
    if biased_exp >= 255 {
        return FpuOutcome::trapped(FpuTrap::Overflow, psw_bit::FOV | psw_bit::FPR);
    }
    if biased_exp <= 0 {
        // NEC V810 flushes underflowed non-zero results to signed zero with FUD + FPR (no trap).
        return FpuOutcome::float_value(zero_bits(sign), psw_bit::FUD | psw_bit::FPR);
    }

    let bits = ((sign as u32) << 31) | ((biased_exp as u32) << 23) | (q & 0x007F_FFFF);
    let fp_flags = if inexact { psw_bit::FPR } else { 0 };
    FpuOutcome::float_value(bits, fp_flags)
}

/// `CMPF.S reg1, reg2`: compare single-precision `reg2` (`a`) against `reg1` (`b`).
pub const fn cmpf_s(a_bits: u32, b_bits: u32) -> FpuOutcome {
    if is_reserved_operand(a_bits) || is_reserved_operand(b_bits) {
        return FpuOutcome::trapped(FpuTrap::ReservedOperand, psw_bit::FRO);
    }

    if (is_zero(a_bits) && is_zero(b_bits)) || a_bits == b_bits {
        return FpuOutcome {
            result: None,
            z: true,
            s: false,
            cy: Some(false),
            fp_flags: 0,
            trap: None,
        };
    }

    let a_sign = f32_sign(a_bits);
    let b_sign = f32_sign(b_bits);
    let lt = if a_sign != b_sign {
        a_sign
    } else if !a_sign {
        a_bits < b_bits
    } else {
        a_bits > b_bits
    };

    FpuOutcome {
        result: None,
        z: false,
        s: lt,
        cy: Some(lt),
        fp_flags: 0,
        trap: None,
    }
}

/// `ADDF.S reg1, reg2` (`is_sub == false`: `a + b`) and `SUBF.S reg1, reg2` (`is_sub == true`: `a - b`).
pub const fn add_subf_s(a_bits: u32, b_bits: u32, is_sub: bool) -> FpuOutcome {
    if is_reserved_operand(a_bits) || is_reserved_operand(b_bits) {
        return FpuOutcome::trapped(FpuTrap::ReservedOperand, psw_bit::FRO);
    }

    let b_eff = if is_sub { b_bits ^ 0x8000_0000 } else { b_bits };
    let a_sign = f32_sign(a_bits);
    let b_sign = f32_sign(b_eff);

    if is_inf(a_bits) && is_inf(b_eff) {
        if a_sign != b_sign {
            return FpuOutcome::trapped(FpuTrap::InvalidOp, psw_bit::FIV);
        }
        return FpuOutcome::float_value(a_bits, 0);
    }
    if is_inf(a_bits) {
        return FpuOutcome::float_value(a_bits, 0);
    }
    if is_inf(b_eff) {
        return FpuOutcome::float_value(b_eff, 0);
    }

    if is_zero(a_bits) && is_zero(b_eff) {
        // IEEE-754 RNE: only (-0.0) + (-0.0) yields -0.0; all other zero sums yield +0.0.
        return FpuOutcome::float_value(zero_bits(a_sign && b_sign), 0);
    }
    if is_zero(a_bits) {
        return FpuOutcome::float_value(b_eff, 0);
    }
    if is_zero(b_eff) {
        return FpuOutcome::float_value(a_bits, 0);
    }

    let mut maj_sign = a_sign;
    let mut min_sign = b_sign;
    let mut maj_exp = (f32_exp(a_bits) as i32) - 127;
    let mut min_exp = (f32_exp(b_eff) as i32) - 127;
    let mut maj_sig = ((0x0080_0000u32 | f32_frac(a_bits)) as u64) << 7;
    let mut min_sig = ((0x0080_0000u32 | f32_frac(b_eff)) as u64) << 7;

    if maj_exp < min_exp || (maj_exp == min_exp && maj_sig < min_sig) {
        let tmp_s = maj_sign;
        maj_sign = min_sign;
        min_sign = tmp_s;

        let tmp_e = maj_exp;
        maj_exp = min_exp;
        min_exp = tmp_e;

        let tmp_m = maj_sig;
        maj_sig = min_sig;
        min_sig = tmp_m;
    }

    let diff = (maj_exp - min_exp) as u32;
    let min_aligned = if diff == 0 {
        min_sig
    } else if diff < 32 {
        let lost = min_sig & ((1u64 << diff) - 1);
        (min_sig >> diff) | (if lost != 0 { 1 } else { 0 })
    } else {
        1
    };

    if maj_sign == min_sign {
        let mut sum = maj_sig + min_aligned;
        let mut res_exp = maj_exp;
        if sum >= (1u64 << 31) {
            let sticky = sum & 1;
            sum = (sum >> 1) | sticky;
            res_exp += 1;
        }
        pack_round_nearest_even(maj_sign, res_exp, sum)
    } else {
        let diff_sig = maj_sig - min_aligned;
        if diff_sig == 0 {
            // Exact cancellation under RNE always yields +0.0.
            return FpuOutcome::float_value(0, 0);
        }
        let lead = diff_sig.leading_zeros();
        let shift = lead - 33;
        let norm_sig = diff_sig << shift;
        let res_exp = maj_exp - (shift as i32);
        pack_round_nearest_even(maj_sign, res_exp, norm_sig)
    }
}

/// `MULF.S reg1, reg2`: single-precision `reg2 * reg1`.
pub const fn mulf_s(a_bits: u32, b_bits: u32) -> FpuOutcome {
    if is_reserved_operand(a_bits) || is_reserved_operand(b_bits) {
        return FpuOutcome::trapped(FpuTrap::ReservedOperand, psw_bit::FRO);
    }

    let res_sign = f32_sign(a_bits) ^ f32_sign(b_bits);
    if (is_inf(a_bits) && is_zero(b_bits)) || (is_zero(a_bits) && is_inf(b_bits)) {
        return FpuOutcome::trapped(FpuTrap::InvalidOp, psw_bit::FIV);
    }
    if is_inf(a_bits) || is_inf(b_bits) {
        return FpuOutcome::float_value(inf_bits(res_sign), 0);
    }
    if is_zero(a_bits) || is_zero(b_bits) {
        return FpuOutcome::float_value(zero_bits(res_sign), 0);
    }

    let a_exp = (f32_exp(a_bits) as i32) - 127;
    let b_exp = (f32_exp(b_bits) as i32) - 127;
    let a_sig = (0x0080_0000u32 | f32_frac(a_bits)) as u64;
    let b_sig = (0x0080_0000u32 | f32_frac(b_bits)) as u64;

    let prod = a_sig * b_sig;
    let mut res_exp = a_exp + b_exp;
    let sig = if (prod >> 47) != 0 {
        res_exp += 1;
        let sticky = (prod & ((1u64 << 17) - 1)) != 0;
        (prod >> 17) | (if sticky { 1 } else { 0 })
    } else {
        let sticky = (prod & ((1u64 << 16) - 1)) != 0;
        (prod >> 16) | (if sticky { 1 } else { 0 })
    };

    pack_round_nearest_even(res_sign, res_exp, sig)
}

/// `DIVF.S reg1, reg2`: single-precision `reg2 / reg1` (`a / b`).
pub const fn divf_s(a_bits: u32, b_bits: u32) -> FpuOutcome {
    if is_reserved_operand(a_bits) || is_reserved_operand(b_bits) {
        return FpuOutcome::trapped(FpuTrap::ReservedOperand, psw_bit::FRO);
    }

    let res_sign = f32_sign(a_bits) ^ f32_sign(b_bits);
    if (is_zero(a_bits) && is_zero(b_bits)) || (is_inf(a_bits) && is_inf(b_bits)) {
        return FpuOutcome::trapped(FpuTrap::InvalidOp, psw_bit::FIV);
    }
    if is_inf(a_bits) {
        return FpuOutcome::float_value(inf_bits(res_sign), 0);
    }
    if is_zero(b_bits) {
        return FpuOutcome::trapped(FpuTrap::ZeroDivide, psw_bit::FZD);
    }
    if is_inf(b_bits) || is_zero(a_bits) {
        return FpuOutcome::float_value(zero_bits(res_sign), 0);
    }

    let a_exp = (f32_exp(a_bits) as i32) - 127;
    let b_exp = (f32_exp(b_bits) as i32) - 127;
    let mut a_sig = (0x0080_0000u32 | f32_frac(a_bits)) as u64;
    let b_sig = (0x0080_0000u32 | f32_frac(b_bits)) as u64;

    let mut res_exp = a_exp - b_exp;
    if a_sig < b_sig {
        a_sig <<= 1;
        res_exp -= 1;
    }

    let num = a_sig << 30;
    let q = num / b_sig;
    let rem = num % b_sig;
    let sig = q | (if rem != 0 { 1 } else { 0 });

    pack_round_nearest_even(res_sign, res_exp, sig)
}

/// `CVT.WS reg1, reg2`: convert signed 32-bit integer `reg1` to single-precision float.
pub const fn cvt_ws(val: u32) -> FpuOutcome {
    let v = val as i32;
    if v == 0 {
        return FpuOutcome::float_value(0, 0);
    }
    let sign = v < 0;
    let mag = v.unsigned_abs() as u64;
    let lead = mag.leading_zeros();
    let exp_unbiased = 63 - (lead as i32);

    if lead == 32 {
        // Exact i32::MIN (-2^31) = 0xCF00_0000.
        return FpuOutcome::float_value(0xCF00_0000, 0);
    }

    let sig = mag << (lead - 33);
    pack_round_nearest_even(sign, exp_unbiased, sig)
}

/// `CVT.SW` (`truncate == false`, round-to-nearest-even) and `TRNC.SW` (`truncate == true`,
/// round-toward-zero): convert single-precision float `reg1` to signed 32-bit integer.
pub const fn cvt_sw(bits: u32, truncate: bool) -> FpuOutcome {
    if is_reserved_operand(bits) {
        return FpuOutcome::trapped(FpuTrap::ReservedOperand, psw_bit::FRO);
    }
    if is_inf(bits) {
        return FpuOutcome::trapped(FpuTrap::InvalidOp, psw_bit::FIV);
    }
    if is_zero(bits) {
        return FpuOutcome::int_value(0, 0);
    }

    let sign = f32_sign(bits);
    let exp_unbiased = (f32_exp(bits) as i32) - 127;
    let frac = f32_frac(bits);
    let sig = (0x0080_0000u32 | frac) as u64;

    if exp_unbiased >= 32 {
        return FpuOutcome::trapped(FpuTrap::InvalidOp, psw_bit::FIV);
    }
    if exp_unbiased == 31 {
        if sign && frac == 0 {
            return FpuOutcome::int_value(i32::MIN, 0);
        }
        return FpuOutcome::trapped(FpuTrap::InvalidOp, psw_bit::FIV);
    }

    let (int_mag, inexact) = if exp_unbiased >= 23 {
        (sig << (exp_unbiased - 23), false)
    } else if exp_unbiased >= -1 {
        let shift = (23 - exp_unbiased) as u32;
        let int_part = sig >> shift;
        let rem = sig & ((1u64 << shift) - 1);
        let inexact = rem != 0;
        let mag = if truncate {
            int_part
        } else {
            let half = 1u64 << (shift - 1);
            let round_up = rem > half || (rem == half && (int_part & 1) != 0);
            int_part + (if round_up { 1 } else { 0 })
        };
        (mag, inexact)
    } else {
        // Magnitude < 0.5: rounds to 0 under both RNE and truncation, always inexact.
        (0u64, true)
    };

    let res_i32 = if sign {
        (int_mag as i32).wrapping_neg()
    } else {
        int_mag as i32
    };
    let fp_flags = if inexact { psw_bit::FPR } else { 0 };
    FpuOutcome::int_value(res_i32, fp_flags)
}
