// SPDX-License-Identifier: MIT
//! Pure-`core` (`no_std`) deterministic IEEE-754 single- and double-precision
//! floating-point arithmetic for NEC VR4300i COP1 FPU.
//!
//! All arithmetic operations (`add`, `sub`, `mul`, `div`, `sqrt`) and
//! conversions (`f32 <-> f64`, `i32/i64 <-> f32/f64`) are computed in pure
//! integer / bit-exact IEEE-754 arithmetic supporting all four rounding modes
//! (`RN`, `RZ`, `RP`, `RM`), `FCR31.FS` flush-to-zero, and exact IEEE-754
//! exception flag reporting (`Invalid`, `DivByZero`, `Overflow`, `Underflow`,
//! `Inexact`), guaranteeing 100% bit-exact determinism across `x86_64`,
//! `aarch64`, and `wasm32-unknown-unknown` without `std` or `unsafe`.

/// IEEE-754 / MIPS III FPU rounding modes (`FCR31[1:0]`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum RoundMode {
    /// Round to nearest, ties to even (`RN`, `0`).
    NearestEven = 0,
    /// Round toward zero / truncate (`RZ`, `1`).
    Trunc = 1,
    /// Round toward `+infinity` / ceil (`RP`, `2`).
    Ceil = 2,
    /// Round toward `-infinity` / floor (`RM`, `3`).
    Floor = 3,
}

impl RoundMode {
    /// Decode 2-bit MIPS `FCR31[1:0]` rounding mode.
    #[inline(always)]
    pub const fn from_fcr31(fcr31: u32) -> Self {
        match fcr31 & 3 {
            0 => Self::NearestEven,
            1 => Self::Trunc,
            2 => Self::Ceil,
            _ => Self::Floor,
        }
    }
}

/// IEEE-754 exception bitflags returned by FPU operations.
///
/// Bit positions match `FCR31` `Flags[6:2]` / `Cause[17:12]` shifted down to `0..=5`.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct FpFlags(pub u8);

impl FpFlags {
    pub const NONE: Self = Self(0);
    /// Inexact (`I`, `FCR31` flag bit 2 / cause bit 12).
    pub const INEXACT: u8 = 1 << 0;
    /// Underflow (`U`, `FCR31` flag bit 3 / cause bit 13).
    pub const UNDERFLOW: u8 = 1 << 1;
    /// Overflow (`O`, `FCR31` flag bit 4 / cause bit 14).
    pub const OVERFLOW: u8 = 1 << 2;
    /// Divide by Zero (`Z`, `FCR31` flag bit 5 / cause bit 15).
    pub const DIV_BY_ZERO: u8 = 1 << 3;
    /// Invalid Operation (`V`, `FCR31` flag bit 6 / cause bit 16).
    pub const INVALID: u8 = 1 << 4;
    /// Unimplemented Operation (`E`, `FCR31` cause bit 17 — never sticky in Flags).
    pub const UNIMPLEMENTED: u8 = 1 << 5;

    #[inline(always)]
    pub const fn with(self, bit: u8) -> Self {
        Self(self.0 | bit)
    }

    #[inline(always)]
    pub const fn contains(self, bit: u8) -> bool {
        (self.0 & bit) != 0
    }
}

/// Canonical VR4300i quiet NaN (`f32`).
pub const VR4300_QNAN_F32: u32 = 0x7FBF_FFFF;
/// Canonical VR4300i quiet NaN (`f64`).
pub const VR4300_QNAN_F64: u64 = 0x7FF7_FFFF_FFFF_FFFF;

/// Canonical `i32` overflow / NaN result for `CVT.W.*` / `ROUND.W.*` on VR4300i.
pub const VR4300_INT32_INVALID: i32 = i32::MAX;
/// Canonical `i64` overflow / NaN result for `CVT.L.*` / `ROUND.L.*` on VR4300i.
pub const VR4300_INT64_INVALID: i64 = i64::MAX;

/// Check whether `f32` bits represent a NaN.
#[inline(always)]
pub const fn is_nan_f32(bits: u32) -> bool {
    (bits & 0x7FFF_FFFF) > 0x7F80_0000
}

/// Check whether `f32` bits represent a signaling NaN (MIPS III convention: bit 22 == 1 is sNaN).
///
/// Note: MIPS I–III (including VR4300i) uses bit 22 = `1` for signaling NaN and `0` for quiet NaN,
/// opposite of modern IEEE 754-2008 / x86. We treat both non-quiet NaNs carefully.
#[inline(always)]
pub const fn is_snan_f32(bits: u32) -> bool {
    is_nan_f32(bits) && (bits & 0x0040_0000) != 0
}

/// Check whether `f32` bits represent a subnormal (non-zero, exponent == 0).
#[inline(always)]
pub const fn is_subnormal_f32(bits: u32) -> bool {
    (bits & 0x7F80_0000) == 0 && (bits & 0x007F_FFFF) != 0
}

/// Check whether `f64` bits represent a NaN.
#[inline(always)]
pub const fn is_nan_f64(bits: u64) -> bool {
    (bits & 0x7FFF_FFFF_FFFF_FFFF) > 0x7FF0_0000_0000_0000
}

/// Check whether `f64` bits represent a signaling NaN (MIPS III convention: bit 51 == 1 is sNaN).
#[inline(always)]
pub const fn is_snan_f64(bits: u64) -> bool {
    is_nan_f64(bits) && (bits & 0x0008_0000_0000_0000) != 0
}

/// Check whether `f64` bits represent a subnormal (non-zero, exponent == 0).
#[inline(always)]
pub const fn is_subnormal_f64(bits: u64) -> bool {
    (bits & 0x7FF0_0000_0000_0000) == 0 && (bits & 0x000F_FFFF_FFFF_FFFF) != 0
}

/// Flush a subnormal `f32` input to signed zero when `flush_subnormal` is true.
#[inline(always)]
pub const fn flush_input_f32(bits: u32, flush_subnormal: bool) -> u32 {
    if flush_subnormal && is_subnormal_f32(bits) {
        bits & 0x8000_0000
    } else {
        bits
    }
}

/// Flush a subnormal `f64` input to signed zero when `flush_subnormal` is true.
#[inline(always)]
pub const fn flush_input_f64(bits: u64, flush_subnormal: bool) -> u64 {
    if flush_subnormal && is_subnormal_f64(bits) {
        bits & 0x8000_0000_0000_0000
    } else {
        bits
    }
}

/// Determine whether an exact non-zero tail `(guard, round, sticky)` increments the
/// magnitude LSB `lsb_odd` under `mode` and `sign` (`true` = negative).
#[inline(always)]
const fn should_round_up(
    sign: bool,
    lsb_odd: bool,
    guard: bool,
    round: bool,
    sticky: bool,
    mode: RoundMode,
) -> bool {
    let any_rem = guard || round || sticky;
    if !any_rem {
        return false;
    }
    match mode {
        RoundMode::NearestEven => guard && (round || sticky || lsb_odd),
        RoundMode::Trunc => false,
        RoundMode::Ceil => !sign,
        RoundMode::Floor => sign,
    }
}

/// Overflow result under `mode` and `sign` for `f32`.
#[inline(always)]
const fn overflow_f32(sign: bool, mode: RoundMode) -> u32 {
    let s = if sign { 0x8000_0000u32 } else { 0 };
    match mode {
        RoundMode::NearestEven => s | 0x7F80_0000,
        RoundMode::Trunc => s | 0x7F7F_FFFF,
        RoundMode::Ceil => {
            if sign {
                s | 0x7F7F_FFFF
            } else {
                s | 0x7F80_0000
            }
        }
        RoundMode::Floor => {
            if sign {
                s | 0x7F80_0000
            } else {
                s | 0x7F7F_FFFF
            }
        }
    }
}

/// Overflow result under `mode` and `sign` for `f64`.
#[inline(always)]
const fn overflow_f64(sign: bool, mode: RoundMode) -> u64 {
    let s = if sign { 0x8000_0000_0000_0000u64 } else { 0 };
    match mode {
        RoundMode::NearestEven => s | 0x7FF0_0000_0000_0000,
        RoundMode::Trunc => s | 0x7FEF_FFFF_FFFF_FFFF,
        RoundMode::Ceil => {
            if sign {
                s | 0x7FEF_FFFF_FFFF_FFFF
            } else {
                s | 0x7FF0_0000_0000_0000
            }
        }
        RoundMode::Floor => {
            if sign {
                s | 0x7FF0_0000_0000_0000
            } else {
                s | 0x7FEF_FFFF_FFFF_FFFF
            }
        }
    }
}

/// Flush-to-zero result for a subnormal `f32` output when `FS == 1` on VR4300i.
#[inline(always)]
const fn flush_subnormal_out_f32(sign: bool, mode: RoundMode) -> u32 {
    let s = if sign { 0x8000_0000u32 } else { 0 };
    match mode {
        RoundMode::NearestEven | RoundMode::Trunc => s,
        RoundMode::Ceil => {
            if sign {
                s
            } else {
                0x0080_0000 // +min normal
            }
        }
        RoundMode::Floor => {
            if sign {
                0x8080_0000 // -min normal
            } else {
                s
            }
        }
    }
}

/// Flush-to-zero result for a subnormal `f64` output when `FS == 1` on VR4300i.
#[inline(always)]
const fn flush_subnormal_out_f64(sign: bool, mode: RoundMode) -> u64 {
    let s = if sign { 0x8000_0000_0000_0000u64 } else { 0 };
    match mode {
        RoundMode::NearestEven | RoundMode::Trunc => s,
        RoundMode::Ceil => {
            if sign {
                s
            } else {
                0x0010_0000_0000_0000 // +min normal
            }
        }
        RoundMode::Floor => {
            if sign {
                0x8010_0000_0000_0000 // -min normal
            } else {
                s
            }
        }
    }
}

/// Shift `val` right by `shift`, OR-ing any shifted-out non-zero bits into bit 0 (sticky).
#[inline(always)]
const fn shr_sticky_u64(val: u64, shift: u32) -> u64 {
    if shift == 0 {
        val
    } else if shift >= 64 {
        if val != 0 {
            1
        } else {
            0
        }
    } else {
        let mask = (1u64 << shift) - 1;
        let sticky = if (val & mask) != 0 { 1 } else { 0 };
        (val >> shift) | sticky
    }
}

/// Shift `val` right by `shift`, OR-ing any shifted-out non-zero bits into bit 0 (sticky).
#[inline(always)]
const fn shr_sticky_u128(val: u128, shift: u32) -> u128 {
    if shift == 0 {
        val
    } else if shift >= 128 {
        if val != 0 {
            1
        } else {
            0
        }
    } else {
        let mask = (1u128 << shift) - 1;
        let sticky = if (val & mask) != 0 { 1 } else { 0 };
        (val >> shift) | sticky
    }
}

/// Round and pack a normalized non-zero `f32` significand with 3 trailing bits:
/// `sig_grs` has bit 26 set (`[2^26, 2^27)`), representing `sig[23:0]` in bits `26..=3`,
/// guard in bit 2, round in bit 1, sticky in bit 0, at unbiased exponent `exp`.
fn round_pack_f32(
    sign: bool,
    mut exp: i32,
    mut sig_grs: u64,
    mode: RoundMode,
    flush_subnormal: bool,
) -> (u32, FpFlags) {
    debug_assert!(sig_grs != 0);
    // Normalize so bit 26 is the MSB.
    let lz = sig_grs.leading_zeros();
    let msb = 63 - lz;
    if msb > 26 {
        let sh = msb - 26;
        sig_grs = shr_sticky_u64(sig_grs, sh);
        exp += sh as i32;
    } else if msb < 26 {
        let sh = 26 - msb;
        sig_grs <<= sh;
        exp -= sh as i32;
    }

    let mut flags = FpFlags::NONE;
    let s_bit = if sign { 0x8000_0000u32 } else { 0 };

    // Handle subnormal / underflow (`exp < -126`).
    if exp < -126 {
        let shift = (-126 - exp) as u32;
        let sub_grs = shr_sticky_u64(sig_grs, shift);
        let mant = (sub_grs >> 3) as u32;
        let guard = (sub_grs & 4) != 0;
        let round = (sub_grs & 2) != 0;
        let sticky = (sub_grs & 1) != 0;
        let inexact = guard || round || sticky;

        if flush_subnormal {
            flags = flags.with(FpFlags::UNDERFLOW).with(FpFlags::INEXACT);
            return (flush_subnormal_out_f32(sign, mode), flags);
        }

        let inc = should_round_up(sign, (mant & 1) != 0, guard, round, sticky, mode);
        let rounded_mant = mant + u32::from(inc);
        if inexact {
            flags = flags.with(FpFlags::INEXACT).with(FpFlags::UNDERFLOW);
        }
        if rounded_mant >= 0x0080_0000 {
            // Rounded up to minimum normal.
            return (s_bit | 0x0080_0000, flags);
        }
        return (s_bit | rounded_mant, flags);
    }

    let mant = (sig_grs >> 3) as u32; // bit 23 is implicit 1
    let guard = (sig_grs & 4) != 0;
    let round = (sig_grs & 2) != 0;
    let sticky = (sig_grs & 1) != 0;
    let inexact = guard || round || sticky;
    if inexact {
        flags = flags.with(FpFlags::INEXACT);
    }

    let inc = should_round_up(sign, (mant & 1) != 0, guard, round, sticky, mode);
    let mut rounded_mant = mant + u32::from(inc);
    if rounded_mant >= 0x0100_0000 {
        rounded_mant >>= 1;
        exp += 1;
    }

    if exp > 127 {
        flags = flags.with(FpFlags::OVERFLOW).with(FpFlags::INEXACT);
        return (overflow_f32(sign, mode), flags);
    }

    let biased = ((exp + 127) as u32) << 23;
    (s_bit | biased | (rounded_mant & 0x007F_FFFF), flags)
}

/// Round and pack a normalized non-zero `f64` significand with 3 trailing bits:
/// `sig_grs` has bit 55 set (`[2^55, 2^56)`), representing `sig[52:0]` in bits `55..=3`,
/// guard in bit 2, round in bit 1, sticky in bit 0, at unbiased exponent `exp`.
fn round_pack_f64(
    sign: bool,
    mut exp: i32,
    mut sig_grs: u128,
    mode: RoundMode,
    flush_subnormal: bool,
) -> (u64, FpFlags) {
    debug_assert!(sig_grs != 0);
    let lz = sig_grs.leading_zeros();
    let msb = 127 - lz;
    if msb > 55 {
        let sh = msb - 55;
        sig_grs = shr_sticky_u128(sig_grs, sh);
        exp += sh as i32;
    } else if msb < 55 {
        let sh = 55 - msb;
        sig_grs <<= sh;
        exp -= sh as i32;
    }

    let mut flags = FpFlags::NONE;
    let s_bit = if sign { 0x8000_0000_0000_0000u64 } else { 0 };

    if exp < -1022 {
        let shift = (-1022 - exp) as u32;
        let sub_grs = shr_sticky_u128(sig_grs, shift);
        let mant = (sub_grs >> 3) as u64;
        let guard = (sub_grs & 4) != 0;
        let round = (sub_grs & 2) != 0;
        let sticky = (sub_grs & 1) != 0;
        let inexact = guard || round || sticky;

        if flush_subnormal {
            flags = flags.with(FpFlags::UNDERFLOW).with(FpFlags::INEXACT);
            return (flush_subnormal_out_f64(sign, mode), flags);
        }

        let inc = should_round_up(sign, (mant & 1) != 0, guard, round, sticky, mode);
        let rounded_mant = mant + u64::from(inc);
        if inexact {
            flags = flags.with(FpFlags::INEXACT).with(FpFlags::UNDERFLOW);
        }
        if rounded_mant >= 0x0010_0000_0000_0000 {
            return (s_bit | 0x0010_0000_0000_0000, flags);
        }
        return (s_bit | rounded_mant, flags);
    }

    let mant = (sig_grs >> 3) as u64; // bit 52 is implicit 1
    let guard = (sig_grs & 4) != 0;
    let round = (sig_grs & 2) != 0;
    let sticky = (sig_grs & 1) != 0;
    let inexact = guard || round || sticky;
    if inexact {
        flags = flags.with(FpFlags::INEXACT);
    }

    let inc = should_round_up(sign, (mant & 1) != 0, guard, round, sticky, mode);
    let mut rounded_mant = mant + u64::from(inc);
    if rounded_mant >= 0x0020_0000_0000_0000 {
        rounded_mant >>= 1;
        exp += 1;
    }

    if exp > 1023 {
        flags = flags.with(FpFlags::OVERFLOW).with(FpFlags::INEXACT);
        return (overflow_f64(sign, mode), flags);
    }

    let biased = ((exp + 1023) as u64) << 52;
    (s_bit | biased | (rounded_mant & 0x000F_FFFF_FFFF_FFFF), flags)
}

/// Unpack a finite non-zero `f32` into `(sign, unbiased_exp, normalized_24bit_sig)`.
#[inline]
fn unpack_nonzero_f32(bits: u32) -> (bool, i32, u64) {
    let sign = (bits & 0x8000_0000) != 0;
    let exp_raw = ((bits >> 23) & 0xFF) as i32;
    let frac = u64::from(bits & 0x007F_FFFF);
    if exp_raw == 0 {
        // Subnormal: normalize so bit 23 is set.
        let lz = (frac as u32).leading_zeros(); // >= 9
        let sh = lz - 8;
        (sign, -126 - sh as i32, frac << sh)
    } else {
        (sign, exp_raw - 127, frac | 0x0080_0000)
    }
}

/// Unpack a finite non-zero `f64` into `(sign, unbiased_exp, normalized_53bit_sig)`.
#[inline]
fn unpack_nonzero_f64(bits: u64) -> (bool, i32, u128) {
    let sign = (bits & 0x8000_0000_0000_0000) != 0;
    let exp_raw = ((bits >> 52) & 0x7FF) as i32;
    let frac = u128::from(bits & 0x000F_FFFF_FFFF_FFFF);
    if exp_raw == 0 {
        let lz = (frac as u64).leading_zeros(); // >= 12
        let sh = lz - 11;
        (sign, -1022 - sh as i32, frac << sh)
    } else {
        (sign, exp_raw - 1023, frac | 0x0010_0000_0000_0000)
    }
}

/// Propagate NaN inputs for a binary `f32` operation.
#[inline]
const fn nan_binop_f32(a: u32, b: u32) -> (u32, FpFlags) {
    let sig = is_snan_f32(a) || is_snan_f32(b);
    let flags = if sig {
        FpFlags(FpFlags::INVALID)
    } else {
        FpFlags::NONE
    };
    (VR4300_QNAN_F32, flags)
}

/// Propagate NaN inputs for a binary `f64` operation.
#[inline]
const fn nan_binop_f64(a: u64, b: u64) -> (u64, FpFlags) {
    let sig = is_snan_f64(a) || is_snan_f64(b);
    let flags = if sig {
        FpFlags(FpFlags::INVALID)
    } else {
        FpFlags::NONE
    };
    (VR4300_QNAN_F64, flags)
}

// ============================================================================
// Single-Precision (`f32`) Exact IEEE-754 Operations
// ============================================================================

/// Exact IEEE-754 `f32` addition with rounding mode & flush-to-zero.
pub fn add_f32(a_raw: u32, b_raw: u32, mode: RoundMode, fs: bool) -> (u32, FpFlags) {
    if is_nan_f32(a_raw) || is_nan_f32(b_raw) {
        return nan_binop_f32(a_raw, b_raw);
    }
    let a = flush_input_f32(a_raw, fs);
    let b = flush_input_f32(b_raw, fs);
    let a_abs = a & 0x7FFF_FFFF;
    let b_abs = b & 0x7FFF_FFFF;
    let sa = (a & 0x8000_0000) != 0;
    let sb = (b & 0x8000_0000) != 0;

    // Infinity handling.
    if a_abs == 0x7F80_0000 || b_abs == 0x7F80_0000 {
        if a_abs == 0x7F80_0000 && b_abs == 0x7F80_0000 && sa != sb {
            return (VR4300_QNAN_F32, FpFlags(FpFlags::INVALID));
        }
        return (if a_abs == 0x7F80_0000 { a } else { b }, FpFlags::NONE);
    }

    // Zero handling.
    if a_abs == 0 && b_abs == 0 {
        let neg_zero = if sa == sb {
            sa
        } else {
            mode == RoundMode::Floor
        };
        return (if neg_zero { 0x8000_0000 } else { 0 }, FpFlags::NONE);
    }
    if a_abs == 0 {
        return (b, FpFlags::NONE);
    }
    if b_abs == 0 {
        return (a, FpFlags::NONE);
    }

    let (sa, ea, ma) = unpack_nonzero_f32(a);
    let (sb, eb, mb) = unpack_nonzero_f32(b);

    // Order so `big` has larger magnitude.
    let (s_big, e_big, m_big, s_sml, e_sml, m_sml) = if ea > eb || (ea == eb && ma >= mb) {
        (sa, ea, ma, sb, eb, mb)
    } else {
        (sb, eb, mb, sa, ea, ma)
    };

    let diff = (e_big - e_sml) as u32;
    let big_grs = m_big << 3;
    let sml_grs = shr_sticky_u64(m_sml << 3, diff);

    let res_grs = if s_big == s_sml {
        big_grs + sml_grs
    } else {
        if big_grs == sml_grs {
            let neg_zero = mode == RoundMode::Floor;
            return (if neg_zero { 0x8000_0000 } else { 0 }, FpFlags::NONE);
        }
        big_grs - sml_grs
    };

    round_pack_f32(s_big, e_big, res_grs, mode, fs)
}

/// Exact IEEE-754 `f32` subtraction with rounding mode & flush-to-zero.
#[inline]
pub fn sub_f32(a: u32, b: u32, mode: RoundMode, fs: bool) -> (u32, FpFlags) {
    if is_nan_f32(a) || is_nan_f32(b) {
        return nan_binop_f32(a, b);
    }
    add_f32(a, b ^ 0x8000_0000, mode, fs)
}

/// Exact IEEE-754 `f32` multiplication with rounding mode & flush-to-zero.
pub fn mul_f32(a_raw: u32, b_raw: u32, mode: RoundMode, fs: bool) -> (u32, FpFlags) {
    if is_nan_f32(a_raw) || is_nan_f32(b_raw) {
        return nan_binop_f32(a_raw, b_raw);
    }
    let a = flush_input_f32(a_raw, fs);
    let b = flush_input_f32(b_raw, fs);
    let a_abs = a & 0x7FFF_FFFF;
    let b_abs = b & 0x7FFF_FFFF;
    let sign = ((a ^ b) & 0x8000_0000) != 0;
    let s_bit = if sign { 0x8000_0000u32 } else { 0 };

    if a_abs == 0x7F80_0000 || b_abs == 0x7F80_0000 {
        if a_abs == 0 || b_abs == 0 {
            return (VR4300_QNAN_F32, FpFlags(FpFlags::INVALID));
        }
        return (s_bit | 0x7F80_0000, FpFlags::NONE);
    }
    if a_abs == 0 || b_abs == 0 {
        return (s_bit, FpFlags::NONE);
    }

    let (_, ea, ma) = unpack_nonzero_f32(a);
    let (_, eb, mb) = unpack_nonzero_f32(b);
    let prod = ma * mb; // 47 or 48 bits: [2^46, 2^48)
    // Shift right by 20 (sticky) so [2^26, 2^28), matching `round_pack_f32`.
    let sig_grs = shr_sticky_u64(prod, 20);
    round_pack_f32(sign, ea + eb, sig_grs, mode, fs)
}

/// Exact IEEE-754 `f32` division with rounding mode & flush-to-zero.
pub fn div_f32(a_raw: u32, b_raw: u32, mode: RoundMode, fs: bool) -> (u32, FpFlags) {
    if is_nan_f32(a_raw) || is_nan_f32(b_raw) {
        return nan_binop_f32(a_raw, b_raw);
    }
    let a = flush_input_f32(a_raw, fs);
    let b = flush_input_f32(b_raw, fs);
    let a_abs = a & 0x7FFF_FFFF;
    let b_abs = b & 0x7FFF_FFFF;
    let sign = ((a ^ b) & 0x8000_0000) != 0;
    let s_bit = if sign { 0x8000_0000u32 } else { 0 };

    if a_abs == 0x7F80_0000 {
        if b_abs == 0x7F80_0000 {
            return (VR4300_QNAN_F32, FpFlags(FpFlags::INVALID));
        }
        return (s_bit | 0x7F80_0000, FpFlags::NONE);
    }
    if b_abs == 0x7F80_0000 {
        return (s_bit, FpFlags::NONE);
    }
    if b_abs == 0 {
        if a_abs == 0 {
            return (VR4300_QNAN_F32, FpFlags(FpFlags::INVALID));
        }
        return (s_bit | 0x7F80_0000, FpFlags(FpFlags::DIV_BY_ZERO));
    }
    if a_abs == 0 {
        return (s_bit, FpFlags::NONE);
    }

    let (_, ea, mut ma) = unpack_nonzero_f32(a);
    let (_, eb, mb) = unpack_nonzero_f32(b);
    let mut exp = ea - eb;
    if ma < mb {
        ma <<= 1;
        exp -= 1;
    }
    // `mb <= ma < 2 * mb`, so `(ma << 25) / mb` is in `[2^25, 2^26)` (26 bits: sig24 + guard + round).
    let num = ma << 25;
    let q = num / mb;
    let rem = num % mb;
    let sig_grs = (q << 1) | u64::from(rem != 0);
    round_pack_f32(sign, exp, sig_grs, mode, fs)
}

/// Exact integer square root for `u64`.
fn isqrt_u64(n: u64) -> u64 {
    if n < 2 {
        return n;
    }
    let shift = ((63 - n.leading_zeros()) / 2) * 2;
    let mut bit = 1u64 << shift;
    let mut rem = n;
    let mut res = 0u64;
    while bit != 0 {
        let trial = res + bit;
        if rem >= trial {
            rem -= trial;
            res = (res >> 1) + bit;
        } else {
            res >>= 1;
        }
        bit >>= 2;
    }
    res
}

/// Exact integer square root for `u128`.
fn isqrt_u128(n: u128) -> u128 {
    if n < 2 {
        return n;
    }
    let shift = ((127 - n.leading_zeros()) / 2) * 2;
    let mut bit = 1u128 << shift;
    let mut rem = n;
    let mut res = 0u128;
    while bit != 0 {
        let trial = res + bit;
        if rem >= trial {
            rem -= trial;
            res = (res >> 1) + bit;
        } else {
            res >>= 1;
        }
        bit >>= 2;
    }
    res
}

/// Exact IEEE-754 `f32` square root with rounding mode & flush-to-zero.
pub fn sqrt_f32(a_raw: u32, mode: RoundMode, fs: bool) -> (u32, FpFlags) {
    if is_nan_f32(a_raw) {
        let flags = if is_snan_f32(a_raw) {
            FpFlags(FpFlags::INVALID)
        } else {
            FpFlags::NONE
        };
        return (VR4300_QNAN_F32, flags);
    }
    let a = flush_input_f32(a_raw, fs);
    let a_abs = a & 0x7FFF_FFFF;
    if a_abs == 0 {
        return (a, FpFlags::NONE); // preserves -0.0
    }
    if (a & 0x8000_0000) != 0 {
        return (VR4300_QNAN_F32, FpFlags(FpFlags::INVALID));
    }
    if a_abs == 0x7F80_0000 {
        return (a, FpFlags::NONE);
    }

    let (_, ea, ma) = unpack_nonzero_f32(a);
    let exp = ea.div_euclid(2);
    let m_adj = if ea.rem_euclid(2) != 0 { ma << 1 } else { ma };
    // `m_adj` in `[2^23, 2^25)`. Shift left by 27 -> `[2^50, 2^52)`.
    // `isqrt` is in `[2^25, 2^26)` (24 sig bits + guard + round).
    let rad = m_adj << 27;
    let r = isqrt_u64(rad);
    let sticky = u64::from(r * r != rad);
    let sig_grs = (r << 1) | sticky;
    round_pack_f32(false, exp, sig_grs, mode, fs)
}

// ============================================================================
// Double-Precision (`f64`) Exact IEEE-754 Operations
// ============================================================================

/// Exact IEEE-754 `f64` addition with rounding mode & flush-to-zero.
pub fn add_f64(a_raw: u64, b_raw: u64, mode: RoundMode, fs: bool) -> (u64, FpFlags) {
    if is_nan_f64(a_raw) || is_nan_f64(b_raw) {
        return nan_binop_f64(a_raw, b_raw);
    }
    let a = flush_input_f64(a_raw, fs);
    let b = flush_input_f64(b_raw, fs);
    let a_abs = a & 0x7FFF_FFFF_FFFF_FFFF;
    let b_abs = b & 0x7FFF_FFFF_FFFF_FFFF;
    let sa = (a & 0x8000_0000_0000_0000) != 0;
    let sb = (b & 0x8000_0000_0000_0000) != 0;

    if a_abs == 0x7FF0_0000_0000_0000 || b_abs == 0x7FF0_0000_0000_0000 {
        if a_abs == 0x7FF0_0000_0000_0000 && b_abs == 0x7FF0_0000_0000_0000 && sa != sb {
            return (VR4300_QNAN_F64, FpFlags(FpFlags::INVALID));
        }
        return (
            if a_abs == 0x7FF0_0000_0000_0000 { a } else { b },
            FpFlags::NONE,
        );
    }

    if a_abs == 0 && b_abs == 0 {
        let neg_zero = if sa == sb {
            sa
        } else {
            mode == RoundMode::Floor
        };
        return (
            if neg_zero { 0x8000_0000_0000_0000 } else { 0 },
            FpFlags::NONE,
        );
    }
    if a_abs == 0 {
        return (b, FpFlags::NONE);
    }
    if b_abs == 0 {
        return (a, FpFlags::NONE);
    }

    let (sa, ea, ma) = unpack_nonzero_f64(a);
    let (sb, eb, mb) = unpack_nonzero_f64(b);

    let (s_big, e_big, m_big, s_sml, e_sml, m_sml) = if ea > eb || (ea == eb && ma >= mb) {
        (sa, ea, ma, sb, eb, mb)
    } else {
        (sb, eb, mb, sa, ea, ma)
    };

    let diff = (e_big - e_sml) as u32;
    let big_grs = m_big << 3;
    let sml_grs = shr_sticky_u128(m_sml << 3, diff);

    let res_grs = if s_big == s_sml {
        big_grs + sml_grs
    } else {
        if big_grs == sml_grs {
            let neg_zero = mode == RoundMode::Floor;
            return (
                if neg_zero { 0x8000_0000_0000_0000 } else { 0 },
                FpFlags::NONE,
            );
        }
        big_grs - sml_grs
    };

    round_pack_f64(s_big, e_big, res_grs, mode, fs)
}

/// Exact IEEE-754 `f64` subtraction with rounding mode & flush-to-zero.
#[inline]
pub fn sub_f64(a: u64, b: u64, mode: RoundMode, fs: bool) -> (u64, FpFlags) {
    if is_nan_f64(a) || is_nan_f64(b) {
        return nan_binop_f64(a, b);
    }
    add_f64(a, b ^ 0x8000_0000_0000_0000, mode, fs)
}

/// Exact IEEE-754 `f64` multiplication with rounding mode & flush-to-zero.
pub fn mul_f64(a_raw: u64, b_raw: u64, mode: RoundMode, fs: bool) -> (u64, FpFlags) {
    if is_nan_f64(a_raw) || is_nan_f64(b_raw) {
        return nan_binop_f64(a_raw, b_raw);
    }
    let a = flush_input_f64(a_raw, fs);
    let b = flush_input_f64(b_raw, fs);
    let a_abs = a & 0x7FFF_FFFF_FFFF_FFFF;
    let b_abs = b & 0x7FFF_FFFF_FFFF_FFFF;
    let sign = ((a ^ b) & 0x8000_0000_0000_0000) != 0;
    let s_bit = if sign { 0x8000_0000_0000_0000u64 } else { 0 };

    if a_abs == 0x7FF0_0000_0000_0000 || b_abs == 0x7FF0_0000_0000_0000 {
        if a_abs == 0 || b_abs == 0 {
            return (VR4300_QNAN_F64, FpFlags(FpFlags::INVALID));
        }
        return (s_bit | 0x7FF0_0000_0000_0000, FpFlags::NONE);
    }
    if a_abs == 0 || b_abs == 0 {
        return (s_bit, FpFlags::NONE);
    }

    let (_, ea, ma) = unpack_nonzero_f64(a);
    let (_, eb, mb) = unpack_nonzero_f64(b);
    let prod = ma * mb; // [2^104, 2^106)
    // Shift right by 49 (sticky) -> [2^55, 2^57).
    let sig_grs = shr_sticky_u128(prod, 49);
    round_pack_f64(sign, ea + eb, sig_grs, mode, fs)
}

/// Exact IEEE-754 `f64` division with rounding mode & flush-to-zero.
pub fn div_f64(a_raw: u64, b_raw: u64, mode: RoundMode, fs: bool) -> (u64, FpFlags) {
    if is_nan_f64(a_raw) || is_nan_f64(b_raw) {
        return nan_binop_f64(a_raw, b_raw);
    }
    let a = flush_input_f64(a_raw, fs);
    let b = flush_input_f64(b_raw, fs);
    let a_abs = a & 0x7FFF_FFFF_FFFF_FFFF;
    let b_abs = b & 0x7FFF_FFFF_FFFF_FFFF;
    let sign = ((a ^ b) & 0x8000_0000_0000_0000) != 0;
    let s_bit = if sign { 0x8000_0000_0000_0000u64 } else { 0 };

    if a_abs == 0x7FF0_0000_0000_0000 {
        if b_abs == 0x7FF0_0000_0000_0000 {
            return (VR4300_QNAN_F64, FpFlags(FpFlags::INVALID));
        }
        return (s_bit | 0x7FF0_0000_0000_0000, FpFlags::NONE);
    }
    if b_abs == 0x7FF0_0000_0000_0000 {
        return (s_bit, FpFlags::NONE);
    }
    if b_abs == 0 {
        if a_abs == 0 {
            return (VR4300_QNAN_F64, FpFlags(FpFlags::INVALID));
        }
        return (s_bit | 0x7FF0_0000_0000_0000, FpFlags(FpFlags::DIV_BY_ZERO));
    }
    if a_abs == 0 {
        return (s_bit, FpFlags::NONE);
    }

    let (_, ea, mut ma) = unpack_nonzero_f64(a);
    let (_, eb, mb) = unpack_nonzero_f64(b);
    let mut exp = ea - eb;
    if ma < mb {
        ma <<= 1;
        exp -= 1;
    }
    let num = ma << 54;
    let q = num / mb;
    let rem = num % mb;
    let sig_grs = (q << 1) | u128::from(rem != 0);
    round_pack_f64(sign, exp, sig_grs, mode, fs)
}

/// Exact IEEE-754 `f64` square root with rounding mode & flush-to-zero.
pub fn sqrt_f64(a_raw: u64, mode: RoundMode, fs: bool) -> (u64, FpFlags) {
    if is_nan_f64(a_raw) {
        let flags = if is_snan_f64(a_raw) {
            FpFlags(FpFlags::INVALID)
        } else {
            FpFlags::NONE
        };
        return (VR4300_QNAN_F64, flags);
    }
    let a = flush_input_f64(a_raw, fs);
    let a_abs = a & 0x7FFF_FFFF_FFFF_FFFF;
    if a_abs == 0 {
        return (a, FpFlags::NONE);
    }
    if (a & 0x8000_0000_0000_0000) != 0 {
        return (VR4300_QNAN_F64, FpFlags(FpFlags::INVALID));
    }
    if a_abs == 0x7FF0_0000_0000_0000 {
        return (a, FpFlags::NONE);
    }

    let (_, ea, ma) = unpack_nonzero_f64(a);
    let exp = ea.div_euclid(2);
    let m_adj = if ea.rem_euclid(2) != 0 { ma << 1 } else { ma };
    // `m_adj` in `[2^52, 2^54)`. Shift left by 56 -> `[2^108, 2^110)`.
    // `isqrt` is in `[2^54, 2^55)` (53 sig bits + guard + round).
    let rad = m_adj << 56;
    let r = isqrt_u128(rad);
    let sticky = u128::from(r * r != rad);
    let sig_grs = (r << 1) | sticky;
    round_pack_f64(false, exp, sig_grs, mode, fs)
}

// ============================================================================
// Conversions (`CVT.*`, `ROUND.*`, `TRUNC.*`, `CEIL.*`, `FLOOR.*`)
// ============================================================================

/// Convert `f64` to `f32` (`CVT.S.D`) with exact rounding mode & flush-to-zero.
pub fn cvt_f64_to_f32(a_raw: u64, mode: RoundMode, fs: bool) -> (u32, FpFlags) {
    if is_nan_f64(a_raw) {
        let flags = if is_snan_f64(a_raw) {
            FpFlags(FpFlags::INVALID)
        } else {
            FpFlags::NONE
        };
        return (VR4300_QNAN_F32, flags);
    }
    let a = flush_input_f64(a_raw, fs);
    let sign = (a & 0x8000_0000_0000_0000) != 0;
    let s_bit = if sign { 0x8000_0000u32 } else { 0 };
    let a_abs = a & 0x7FFF_FFFF_FFFF_FFFF;
    if a_abs == 0 {
        return (s_bit, FpFlags::NONE);
    }
    if a_abs == 0x7FF0_0000_0000_0000 {
        return (s_bit | 0x7F80_0000, FpFlags::NONE);
    }
    let (_, ea, ma) = unpack_nonzero_f64(a); // bit 52 set
    let sig_grs = shr_sticky_u64(ma as u64, 26); // bit 26 set, 3 trailing grs bits
    round_pack_f32(sign, ea, sig_grs, mode, fs)
}

/// Convert `f32` to `f64` (`CVT.D.S`, exact for all finite numbers).
pub fn cvt_f32_to_f64(a_raw: u32, fs: bool) -> (u64, FpFlags) {
    if is_nan_f32(a_raw) {
        let flags = if is_snan_f32(a_raw) {
            FpFlags(FpFlags::INVALID)
        } else {
            FpFlags::NONE
        };
        return (VR4300_QNAN_F64, flags);
    }
    let a = flush_input_f32(a_raw, fs);
    let sign = (a & 0x8000_0000) != 0;
    let s_bit = if sign { 0x8000_0000_0000_0000u64 } else { 0 };
    let a_abs = a & 0x7FFF_FFFF;
    if a_abs == 0 {
        return (s_bit, FpFlags::NONE);
    }
    if a_abs == 0x7F80_0000 {
        return (s_bit | 0x7FF0_0000_0000_0000, FpFlags::NONE);
    }
    let (_, ea, ma) = unpack_nonzero_f32(a); // bit 23 set
    let biased = ((ea + 1023) as u64) << 52;
    let frac = (ma & 0x007F_FFFF) << 29;
    (s_bit | biased | frac, FpFlags::NONE)
}

/// Convert signed 32-bit integer to `f32` (`CVT.S.W`) with exact rounding mode.
pub fn cvt_i32_to_f32(val: i32, mode: RoundMode) -> (u32, FpFlags) {
    if val == 0 {
        return (0, FpFlags::NONE);
    }
    let sign = val < 0;
    let mag = val.unsigned_abs() as u64;
    round_pack_f32(sign, 26, mag, mode, false)
}

/// Convert signed 32-bit integer to `f64` (`CVT.D.W`, always exact).
#[inline]
pub fn cvt_i32_to_f64(val: i32) -> (u64, FpFlags) {
    ((val as f64).to_bits(), FpFlags::NONE)
}

/// Convert signed 64-bit integer to `f32` (`CVT.S.L`) with exact rounding mode.
pub fn cvt_i64_to_f32(val: i64, mode: RoundMode) -> (u32, FpFlags) {
    if val == 0 {
        return (0, FpFlags::NONE);
    }
    let sign = val < 0;
    let mag = val.unsigned_abs();
    round_pack_f32(sign, 26, mag, mode, false)
}

/// Convert signed 64-bit integer to `f64` (`CVT.D.L`) with exact rounding mode.
pub fn cvt_i64_to_f64(val: i64, mode: RoundMode) -> (u64, FpFlags) {
    if val == 0 {
        return (0, FpFlags::NONE);
    }
    let sign = val < 0;
    let mag = u128::from(val.unsigned_abs());
    round_pack_f64(sign, 55, mag, mode, false)
}

/// Bounds & overflow sentinel for `float_to_int`.
struct IntBounds {
    min_val: i64,
    max_val: i64,
    invalid_val: i64,
}

/// Round a finite non-zero float `(sign, exp, sig)` with `sig` having bit `p_minus_1` set
/// into a signed integer within `bounds`, returning `(result, flags)`.
fn float_to_int(
    sign: bool,
    exp: i32,
    sig: u128,
    p_minus_1: i32,
    mode: RoundMode,
    bounds: IntBounds,
) -> (i64, FpFlags) {
    let IntBounds {
        min_val,
        max_val,
        invalid_val,
    } = bounds;
    // Integer value = (-1)^sign * sig * 2^(exp - p_minus_1).
    let shift = exp - p_minus_1;
    let (mag_rounded, inexact): (u128, bool) = if shift >= 0 {
        if shift >= 64 {
            return (invalid_val, FpFlags(FpFlags::INVALID));
        }
        (sig << (shift as u32), false)
    } else {
        let rshift = (-shift) as u32;
        if rshift > 120 {
            let inc = should_round_up(sign, false, false, false, sig != 0, mode);
            (u128::from(inc), sig != 0)
        } else {
            let int_part = if rshift >= 128 { 0 } else { sig >> rshift };
            let guard = if (1..=128).contains(&rshift) {
                ((sig >> (rshift - 1)) & 1) != 0
            } else {
                false
            };
            let round = if (2..=128).contains(&rshift) {
                ((sig >> (rshift - 2)) & 1) != 0
            } else {
                false
            };
            let sticky = if rshift >= 3 {
                let sticky_mask = (1u128 << (rshift - 2)) - 1;
                (sig & sticky_mask) != 0
            } else {
                false
            };
            let inexact = guard || round || sticky;
            let inc = should_round_up(sign, (int_part & 1) != 0, guard, round, sticky, mode);
            (int_part + u128::from(inc), inexact)
        }
    };

    let flags = if inexact {
        FpFlags(FpFlags::INEXACT)
    } else {
        FpFlags::NONE
    };

    if sign {
        let min_mag = min_val.unsigned_abs() as u128;
        if mag_rounded > min_mag {
            return (invalid_val, FpFlags(FpFlags::INVALID));
        }
        if mag_rounded == min_mag {
            (min_val, flags)
        } else {
            (-(mag_rounded as i64), flags)
        }
    } else {
        if mag_rounded > max_val as u128 {
            return (invalid_val, FpFlags(FpFlags::INVALID));
        }
        (mag_rounded as i64, flags)
    }
}

/// Convert `f32` to signed 32-bit integer (`ROUND/TRUNC/CEIL/FLOOR/CVT.W.S`).
pub fn cvt_f32_to_i32(a_raw: u32, mode: RoundMode, fs: bool) -> (i32, FpFlags) {
    if is_nan_f32(a_raw) || (a_raw & 0x7FFF_FFFF) == 0x7F80_0000 {
        return (VR4300_INT32_INVALID, FpFlags(FpFlags::INVALID));
    }
    let a = flush_input_f32(a_raw, fs);
    if (a & 0x7FFF_FFFF) == 0 {
        return (0, FpFlags::NONE);
    }
    let (sign, exp, ma) = unpack_nonzero_f32(a);
    let (v, flags) = float_to_int(
        sign,
        exp,
        u128::from(ma),
        23,
        mode,
        IntBounds {
            min_val: i64::from(i32::MIN),
            max_val: i64::from(i32::MAX),
            invalid_val: i64::from(VR4300_INT32_INVALID),
        },
    );
    (v as i32, flags)
}

/// Convert `f64` to signed 32-bit integer (`ROUND/TRUNC/CEIL/FLOOR/CVT.W.D`).
pub fn cvt_f64_to_i32(a_raw: u64, mode: RoundMode, fs: bool) -> (i32, FpFlags) {
    if is_nan_f64(a_raw) || (a_raw & 0x7FFF_FFFF_FFFF_FFFF) == 0x7FF0_0000_0000_0000 {
        return (VR4300_INT32_INVALID, FpFlags(FpFlags::INVALID));
    }
    let a = flush_input_f64(a_raw, fs);
    if (a & 0x7FFF_FFFF_FFFF_FFFF) == 0 {
        return (0, FpFlags::NONE);
    }
    let (sign, exp, ma) = unpack_nonzero_f64(a);
    let (v, flags) = float_to_int(
        sign,
        exp,
        ma,
        52,
        mode,
        IntBounds {
            min_val: i64::from(i32::MIN),
            max_val: i64::from(i32::MAX),
            invalid_val: i64::from(VR4300_INT32_INVALID),
        },
    );
    (v as i32, flags)
}

/// Convert `f32` to signed 64-bit integer (`ROUND/TRUNC/CEIL/FLOOR/CVT.L.S`).
pub fn cvt_f32_to_i64(a_raw: u32, mode: RoundMode, fs: bool) -> (i64, FpFlags) {
    if is_nan_f32(a_raw) || (a_raw & 0x7FFF_FFFF) == 0x7F80_0000 {
        return (VR4300_INT64_INVALID, FpFlags(FpFlags::INVALID));
    }
    let a = flush_input_f32(a_raw, fs);
    if (a & 0x7FFF_FFFF) == 0 {
        return (0, FpFlags::NONE);
    }
    let (sign, exp, ma) = unpack_nonzero_f32(a);
    // On VR4300i, `f32`/`f64` -> `i64` range check accepts up to 63-bit signed integers.
    float_to_int(
        sign,
        exp,
        u128::from(ma),
        23,
        mode,
        IntBounds {
            min_val: i64::MIN,
            max_val: i64::MAX,
            invalid_val: VR4300_INT64_INVALID,
        },
    )
}

/// Convert `f64` to signed 64-bit integer (`ROUND/TRUNC/CEIL/FLOOR/CVT.L.D`).
pub fn cvt_f64_to_i64(a_raw: u64, mode: RoundMode, fs: bool) -> (i64, FpFlags) {
    if is_nan_f64(a_raw) || (a_raw & 0x7FFF_FFFF_FFFF_FFFF) == 0x7FF0_0000_0000_0000 {
        return (VR4300_INT64_INVALID, FpFlags(FpFlags::INVALID));
    }
    let a = flush_input_f64(a_raw, fs);
    if (a & 0x7FFF_FFFF_FFFF_FFFF) == 0 {
        return (0, FpFlags::NONE);
    }
    let (sign, exp, ma) = unpack_nonzero_f64(a);
    float_to_int(
        sign,
        exp,
        ma,
        52,
        mode,
        IntBounds {
            min_val: i64::MIN,
            max_val: i64::MAX,
            invalid_val: VR4300_INT64_INVALID,
        },
    )
}

/// Compare two `f32` values (honoring `FS` flush-to-zero for subnormals) for `C.cond.S`.
#[inline]
pub fn cmp_f32(a_raw: u32, b_raw: u32, cond_bits: u8, fs: bool) -> (bool, FpFlags) {
    let a_nan = is_nan_f32(a_raw);
    let b_nan = is_nan_f32(b_raw);
    if a_nan || b_nan {
        let signaling = (cond_bits & 0x08) != 0 || is_snan_f32(a_raw) || is_snan_f32(b_raw);
        let flags = if signaling {
            FpFlags(FpFlags::INVALID)
        } else {
            FpFlags::NONE
        };
        return ((cond_bits & 0x01) != 0, flags);
    }
    let a = f32::from_bits(flush_input_f32(a_raw, fs));
    let b = f32::from_bits(flush_input_f32(b_raw, fs));
    let res = ((cond_bits & 0x02) != 0 && a == b) || ((cond_bits & 0x04) != 0 && a < b);
    (res, FpFlags::NONE)
}

/// Compare two `f64` values (honoring `FS` flush-to-zero for subnormals) for `C.cond.D`.
#[inline]
pub fn cmp_f64(a_raw: u64, b_raw: u64, cond_bits: u8, fs: bool) -> (bool, FpFlags) {
    let a_nan = is_nan_f64(a_raw);
    let b_nan = is_nan_f64(b_raw);
    if a_nan || b_nan {
        let signaling = (cond_bits & 0x08) != 0 || is_snan_f64(a_raw) || is_snan_f64(b_raw);
        let flags = if signaling {
            FpFlags(FpFlags::INVALID)
        } else {
            FpFlags::NONE
        };
        return ((cond_bits & 0x01) != 0, flags);
    }
    let a = f64::from_bits(flush_input_f64(a_raw, fs));
    let b = f64::from_bits(flush_input_f64(b_raw, fs));
    let res = ((cond_bits & 0x02) != 0 && a == b) || ((cond_bits & 0x04) != 0 && a < b);
    (res, FpFlags::NONE)
}
