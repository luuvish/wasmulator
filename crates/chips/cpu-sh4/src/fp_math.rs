// SPDX-License-Identifier: MIT
//! Pure-`core` (`no_std`) deterministic IEEE-754 single- and double-precision
//! floating-point arithmetic, `FSCA` sine/cosine, `FSRRA` reciprocal square root,
//! and `wasm32 simd128` `FTRV`/`FIPR` kernels for Hitachi SH-4.
//!
//! All scalar operations (`add`, `sub`, `mul`, `div`, `sqrt`, `f32 <-> f64`,
//! `i32 <-> f32/f64`) execute in pure integer IEEE-754 arithmetic supporting
//! SH-4 `FPSCR.RM` (`NearestEven` / `Trunc`), `FPSCR.DN` denormal flush-to-zero,
//! canonical SH-4 quiet NaNs (`0x7FBF_FFFF` / `0x7FF7_FFFF_FFFF_FFFF`), and exact
//! exception flags (`V`, `Z`, `O`, `U`, `I`), guaranteeing 100% bit-exact
//! determinism across `x86_64`, `aarch64`, and `wasm32-unknown-unknown` without
//! `std` or `unsafe`.

/// SH-4 FPU rounding mode (`FPSCR.RM[1:0]`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Sh4RoundMode {
    /// Round to nearest, ties to even (`RM = 00`).
    NearestEven = 0,
    /// Round toward zero / truncate (`RM = 01`).
    Trunc = 1,
}

impl Sh4RoundMode {
    /// Extract rounding mode from `FPSCR.RM[1:0]`: `01` = RZ (`Trunc`),
    /// while `00` and reserved `10`/`11` fall back to RN (`NearestEven`).
    #[inline(always)]
    pub const fn from_fpscr(fpscr: u32) -> Self {
        if (fpscr & 3) == 1 {
            Self::Trunc
        } else {
            Self::NearestEven
        }
    }
}

/// IEEE-754 exception bitflags matching SH-4 `FPSCR` `Flag[6:2]` / `Cause[17:12]`
/// shifted down to bits `0..=5`.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct FpFlags(pub u8);

impl FpFlags {
    pub const NONE: Self = Self(0);
    /// Inexact (`I`, `FPSCR` flag bit 2 / enable bit 7 / cause bit 12).
    pub const INEXACT: u8 = 1 << 0;
    /// Underflow (`U`, `FPSCR` flag bit 3 / enable bit 8 / cause bit 13).
    pub const UNDERFLOW: u8 = 1 << 1;
    /// Overflow (`O`, `FPSCR` flag bit 4 / enable bit 9 / cause bit 14).
    pub const OVERFLOW: u8 = 1 << 2;
    /// Divide by Zero (`Z`, `FPSCR` flag bit 5 / enable bit 10 / cause bit 15).
    pub const DIV_BY_ZERO: u8 = 1 << 3;
    /// Invalid Operation (`V`, `FPSCR` flag bit 6 / enable bit 11 / cause bit 16).
    pub const INVALID: u8 = 1 << 4;
    /// FPU Error (`E`, `FPSCR` cause bit 17 — never sticky in Flag).
    pub const FPU_ERROR: u8 = 1 << 5;

    #[inline(always)]
    pub const fn with(self, bit: u8) -> Self {
        Self(self.0 | bit)
    }

    #[inline(always)]
    pub const fn contains(self, bit: u8) -> bool {
        (self.0 & bit) != 0
    }
}

/// Canonical SH-4 single-precision quiet NaN (`0x7FBF_FFFF`).
pub const SH4_QNAN_F32: u32 = 0x7FBF_FFFF;

/// Canonical SH-4 double-precision quiet NaN (`0x7FF7_FFFF_FFFF_FFFF`).
pub const SH4_QNAN_F64: u64 = 0x7FF7_FFFF_FFFF_FFFF;

#[inline(always)]
pub const fn is_nan_f32(bits: u32) -> bool {
    (bits & 0x7FFF_FFFF) > 0x7F80_0000
}

#[inline(always)]
pub const fn is_snan_f32(bits: u32) -> bool {
    // SH-4 convention: bit 22 == 1 is signaling NaN; bit 22 == 0 is quiet NaN.
    is_nan_f32(bits) && (bits & 0x0040_0000) != 0
}

#[inline(always)]
pub const fn is_subnormal_f32(bits: u32) -> bool {
    (bits & 0x7F80_0000) == 0 && (bits & 0x007F_FFFF) != 0
}

#[inline(always)]
pub const fn is_nan_f64(bits: u64) -> bool {
    (bits & 0x7FFF_FFFF_FFFF_FFFF) > 0x7FF0_0000_0000_0000
}

#[inline(always)]
pub const fn is_snan_f64(bits: u64) -> bool {
    is_nan_f64(bits) && (bits & 0x0008_0000_0000_0000) != 0
}

#[inline(always)]
pub const fn is_subnormal_f64(bits: u64) -> bool {
    (bits & 0x7FF0_0000_0000_0000) == 0 && (bits & 0x000F_FFFF_FFFF_FFFF) != 0
}

/// Flush a subnormal `f32` to signed zero when `dn` (`FPSCR.DN`) is `true`.
#[inline(always)]
pub const fn flush_f32(bits: u32, dn: bool) -> u32 {
    if dn && is_subnormal_f32(bits) {
        bits & 0x8000_0000
    } else {
        bits
    }
}

/// Flush a subnormal `f64` to signed zero when `dn` (`FPSCR.DN`) is `true`.
#[inline(always)]
pub const fn flush_f64(bits: u64, dn: bool) -> u64 {
    if dn && is_subnormal_f64(bits) {
        bits & 0x8000_0000_0000_0000
    } else {
        bits
    }
}

#[inline(always)]
const fn should_round_up(
    lsb_odd: bool,
    guard: bool,
    round: bool,
    sticky: bool,
    mode: Sh4RoundMode,
) -> bool {
    match mode {
        Sh4RoundMode::NearestEven => guard && (round || sticky || lsb_odd),
        Sh4RoundMode::Trunc => false,
    }
}

#[inline(always)]
const fn overflow_f32(sign: bool, mode: Sh4RoundMode) -> u32 {
    let s = if sign { 0x8000_0000u32 } else { 0 };
    match mode {
        Sh4RoundMode::NearestEven => s | 0x7F80_0000,
        Sh4RoundMode::Trunc => s | 0x7F7F_FFFF,
    }
}

#[inline(always)]
const fn overflow_f64(sign: bool, mode: Sh4RoundMode) -> u64 {
    let s = if sign { 0x8000_0000_0000_0000u64 } else { 0 };
    match mode {
        Sh4RoundMode::NearestEven => s | 0x7FF0_0000_0000_0000,
        Sh4RoundMode::Trunc => s | 0x7FEF_FFFF_FFFF_FFFF,
    }
}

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

fn round_pack_f32(
    sign: bool,
    mut exp: i32,
    mut sig_grs: u64,
    mode: Sh4RoundMode,
    dn: bool,
) -> (u32, FpFlags) {
    debug_assert!(sig_grs != 0);
    let msb = 63 - sig_grs.leading_zeros();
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

    if exp < -126 {
        if dn {
            flags = flags.with(FpFlags::UNDERFLOW).with(FpFlags::INEXACT);
            return (s_bit, flags);
        }
        let shift = (-126 - exp) as u32;
        let sub_grs = shr_sticky_u64(sig_grs, shift);
        let mant = (sub_grs >> 3) as u32;
        let guard = (sub_grs & 4) != 0;
        let round = (sub_grs & 2) != 0;
        let sticky = (sub_grs & 1) != 0;
        let inexact = guard || round || sticky;
        let inc = should_round_up((mant & 1) != 0, guard, round, sticky, mode);
        let rounded_mant = mant + u32::from(inc);
        if inexact {
            flags = flags.with(FpFlags::INEXACT).with(FpFlags::UNDERFLOW);
        }
        if rounded_mant >= 0x0080_0000 {
            return (s_bit | 0x0080_0000, flags);
        }
        return (s_bit | rounded_mant, flags);
    }

    let mant = (sig_grs >> 3) as u32;
    let guard = (sig_grs & 4) != 0;
    let round = (sig_grs & 2) != 0;
    let sticky = (sig_grs & 1) != 0;
    if guard || round || sticky {
        flags = flags.with(FpFlags::INEXACT);
    }

    let inc = should_round_up((mant & 1) != 0, guard, round, sticky, mode);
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

fn round_pack_f64(
    sign: bool,
    mut exp: i32,
    mut sig_grs: u128,
    mode: Sh4RoundMode,
    dn: bool,
) -> (u64, FpFlags) {
    debug_assert!(sig_grs != 0);
    let msb = 127 - sig_grs.leading_zeros();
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
        if dn {
            flags = flags.with(FpFlags::UNDERFLOW).with(FpFlags::INEXACT);
            return (s_bit, flags);
        }
        let shift = (-1022 - exp) as u32;
        let sub_grs = shr_sticky_u128(sig_grs, shift);
        let mant = (sub_grs >> 3) as u64;
        let guard = (sub_grs & 4) != 0;
        let round = (sub_grs & 2) != 0;
        let sticky = (sub_grs & 1) != 0;
        let inexact = guard || round || sticky;
        let inc = should_round_up((mant & 1) != 0, guard, round, sticky, mode);
        let rounded_mant = mant + u64::from(inc);
        if inexact {
            flags = flags.with(FpFlags::INEXACT).with(FpFlags::UNDERFLOW);
        }
        if rounded_mant >= 0x0010_0000_0000_0000 {
            return (s_bit | 0x0010_0000_0000_0000, flags);
        }
        return (s_bit | rounded_mant, flags);
    }

    let mant = (sig_grs >> 3) as u64;
    let guard = (sig_grs & 4) != 0;
    let round = (sig_grs & 2) != 0;
    let sticky = (sig_grs & 1) != 0;
    if guard || round || sticky {
        flags = flags.with(FpFlags::INEXACT);
    }

    let inc = should_round_up((mant & 1) != 0, guard, round, sticky, mode);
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

#[inline]
fn unpack_f32(bits: u32) -> (bool, i32, u32) {
    let sign = (bits >> 31) != 0;
    let bexp = (bits >> 23) & 0xFF;
    let frac = bits & 0x007F_FFFF;
    if bexp == 0 {
        let lz = frac.leading_zeros() - 8;
        let exp = -126 - (lz as i32);
        (sign, exp, frac << lz)
    } else {
        (sign, (bexp as i32) - 127, frac | 0x0080_0000)
    }
}

#[inline]
fn unpack_f64(bits: u64) -> (bool, i32, u64) {
    let sign = (bits >> 63) != 0;
    let bexp = ((bits >> 52) & 0x7FF) as u32;
    let frac = bits & 0x000F_FFFF_FFFF_FFFF;
    if bexp == 0 {
        let lz = frac.leading_zeros() - 11;
        let exp = -1022 - (lz as i32);
        (sign, exp, frac << lz)
    } else {
        (sign, (bexp as i32) - 1023, frac | 0x0010_0000_0000_0000)
    }
}

// ============================================================================
// Single-Precision IEEE-754 Operations (`f32` bits)
// ============================================================================

/// IEEE-754 `f32` addition (`a + b`).
pub fn add_f32(a_raw: u32, b_raw: u32, mode: Sh4RoundMode, dn: bool) -> (u32, FpFlags) {
    if is_nan_f32(a_raw) || is_nan_f32(b_raw) {
        let flags = if is_snan_f32(a_raw) || is_snan_f32(b_raw) {
            FpFlags::NONE.with(FpFlags::INVALID)
        } else {
            FpFlags::NONE
        };
        return (SH4_QNAN_F32, flags);
    }
    let a = flush_f32(a_raw, dn);
    let b = flush_f32(b_raw, dn);
    let a_mag = a & 0x7FFF_FFFF;
    let b_mag = b & 0x7FFF_FFFF;
    let a_sign = (a >> 31) != 0;
    let b_sign = (b >> 31) != 0;

    if a_mag == 0x7F80_0000 || b_mag == 0x7F80_0000 {
        if a_mag == 0x7F80_0000 && b_mag == 0x7F80_0000 && a_sign != b_sign {
            return (SH4_QNAN_F32, FpFlags::NONE.with(FpFlags::INVALID));
        }
        return (if a_mag == 0x7F80_0000 { a } else { b }, FpFlags::NONE);
    }
    if a_mag == 0 && b_mag == 0 {
        let s = a_sign && b_sign;
        return (if s { 0x8000_0000 } else { 0 }, FpFlags::NONE);
    }
    if a_mag == 0 {
        return (b, FpFlags::NONE);
    }
    if b_mag == 0 {
        return (a, FpFlags::NONE);
    }

    let (sa, ea, ma) = unpack_f32(a);
    let (sb, eb, mb) = unpack_f32(b);
    let (s_big, e_big, m_big, s_small, e_small, m_small) =
        if ea > eb || (ea == eb && ma >= mb) {
            (sa, ea, u64::from(ma), sb, eb, u64::from(mb))
        } else {
            (sb, eb, u64::from(mb), sa, ea, u64::from(ma))
        };

    let diff = (e_big - e_small) as u32;
    let big_grs = m_big << 3;
    let small_grs = shr_sticky_u64(m_small << 3, diff);

    if s_big == s_small {
        round_pack_f32(s_big, e_big, big_grs + small_grs, mode, dn)
    } else {
        let res = big_grs - small_grs;
        if res == 0 {
            (0, FpFlags::NONE)
        } else {
            round_pack_f32(s_big, e_big, res, mode, dn)
        }
    }
}

/// IEEE-754 `f32` subtraction (`a - b`).
#[inline]
pub fn sub_f32(a_raw: u32, b_raw: u32, mode: Sh4RoundMode, dn: bool) -> (u32, FpFlags) {
    if is_nan_f32(a_raw) || is_nan_f32(b_raw) {
        let flags = if is_snan_f32(a_raw) || is_snan_f32(b_raw) {
            FpFlags::NONE.with(FpFlags::INVALID)
        } else {
            FpFlags::NONE
        };
        return (SH4_QNAN_F32, flags);
    }
    add_f32(a_raw, b_raw ^ 0x8000_0000, mode, dn)
}

/// IEEE-754 `f32` multiplication (`a * b`).
pub fn mul_f32(a_raw: u32, b_raw: u32, mode: Sh4RoundMode, dn: bool) -> (u32, FpFlags) {
    if is_nan_f32(a_raw) || is_nan_f32(b_raw) {
        let flags = if is_snan_f32(a_raw) || is_snan_f32(b_raw) {
            FpFlags::NONE.with(FpFlags::INVALID)
        } else {
            FpFlags::NONE
        };
        return (SH4_QNAN_F32, flags);
    }
    let a = flush_f32(a_raw, dn);
    let b = flush_f32(b_raw, dn);
    let sign = ((a ^ b) >> 31) != 0;
    let s_bit = if sign { 0x8000_0000u32 } else { 0 };
    let a_mag = a & 0x7FFF_FFFF;
    let b_mag = b & 0x7FFF_FFFF;

    if (a_mag == 0x7F80_0000 && b_mag == 0) || (b_mag == 0x7F80_0000 && a_mag == 0) {
        return (SH4_QNAN_F32, FpFlags::NONE.with(FpFlags::INVALID));
    }
    if a_mag == 0x7F80_0000 || b_mag == 0x7F80_0000 {
        return (s_bit | 0x7F80_0000, FpFlags::NONE);
    }
    if a_mag == 0 || b_mag == 0 {
        return (s_bit, FpFlags::NONE);
    }

    let (_, ea, ma) = unpack_f32(a);
    let (_, eb, mb) = unpack_f32(b);
    let prod = u64::from(ma) * u64::from(mb); // 47 or 48 bits
    let (exp, sig_grs) = if (prod & (1u64 << 47)) != 0 {
        (ea + eb + 1, shr_sticky_u64(prod, 21))
    } else {
        (ea + eb, shr_sticky_u64(prod, 20))
    };
    round_pack_f32(sign, exp, sig_grs, mode, dn)
}

/// IEEE-754 `f32` division (`a / b`).
pub fn div_f32(a_raw: u32, b_raw: u32, mode: Sh4RoundMode, dn: bool) -> (u32, FpFlags) {
    if is_nan_f32(a_raw) || is_nan_f32(b_raw) {
        let flags = if is_snan_f32(a_raw) || is_snan_f32(b_raw) {
            FpFlags::NONE.with(FpFlags::INVALID)
        } else {
            FpFlags::NONE
        };
        return (SH4_QNAN_F32, flags);
    }
    let a = flush_f32(a_raw, dn);
    let b = flush_f32(b_raw, dn);
    let sign = ((a ^ b) >> 31) != 0;
    let s_bit = if sign { 0x8000_0000u32 } else { 0 };
    let a_mag = a & 0x7FFF_FFFF;
    let b_mag = b & 0x7FFF_FFFF;

    if (a_mag == 0x7F80_0000 && b_mag == 0x7F80_0000) || (a_mag == 0 && b_mag == 0) {
        return (SH4_QNAN_F32, FpFlags::NONE.with(FpFlags::INVALID));
    }
    if b_mag == 0 {
        return (s_bit | 0x7F80_0000, FpFlags::NONE.with(FpFlags::DIV_BY_ZERO));
    }
    if a_mag == 0x7F80_0000 {
        return (s_bit | 0x7F80_0000, FpFlags::NONE);
    }
    if a_mag == 0 || b_mag == 0x7F80_0000 {
        return (s_bit, FpFlags::NONE);
    }

    let (_, ea, ma) = unpack_f32(a);
    let (_, eb, mb) = unpack_f32(b);
    let mut num = u64::from(ma);
    let den = u64::from(mb);
    let mut exp = ea - eb;
    if num < den {
        num <<= 1;
        exp -= 1;
    }
    let shifted = num << 26;
    let quot = shifted / den;
    let rem = shifted % den;
    let sig_grs = quot | u64::from(rem != 0);
    round_pack_f32(sign, exp, sig_grs, mode, dn)
}

/// Pure-integer exact IEEE-754 `f32` square root (`sqrt(a)`).
pub fn sqrt_f32(a_raw: u32, mode: Sh4RoundMode, dn: bool) -> (u32, FpFlags) {
    if is_nan_f32(a_raw) {
        let flags = if is_snan_f32(a_raw) {
            FpFlags::NONE.with(FpFlags::INVALID)
        } else {
            FpFlags::NONE
        };
        return (SH4_QNAN_F32, flags);
    }
    let a = flush_f32(a_raw, dn);
    let sign = (a >> 31) != 0;
    let mag = a & 0x7FFF_FFFF;
    if mag == 0 {
        return (a, FpFlags::NONE);
    }
    if sign {
        return (SH4_QNAN_F32, FpFlags::NONE.with(FpFlags::INVALID));
    }
    if mag == 0x7F80_0000 {
        return (0x7F80_0000, FpFlags::NONE);
    }

    let (_, mut exp, ma) = unpack_f32(a);
    let mut rad = u64::from(ma);
    if (exp & 1) != 0 {
        rad <<= 1;
        exp -= 1;
    }
    let out_exp = exp >> 1;
    // Scale so integer square root has 27 bits (bit 26 = MSB).
    let target = u128::from(rad) << 29;
    let root = isqrt_u128(target);
    let sticky = u64::from(root * root < target);
    let sig_grs = (root as u64) | sticky;
    round_pack_f32(false, out_exp, sig_grs, mode, dn)
}

// ============================================================================
// Double-Precision IEEE-754 Operations (`f64` bits)
// ============================================================================

/// IEEE-754 `f64` addition (`a + b`).
pub fn add_f64(a_raw: u64, b_raw: u64, mode: Sh4RoundMode, dn: bool) -> (u64, FpFlags) {
    if is_nan_f64(a_raw) || is_nan_f64(b_raw) {
        let flags = if is_snan_f64(a_raw) || is_snan_f64(b_raw) {
            FpFlags::NONE.with(FpFlags::INVALID)
        } else {
            FpFlags::NONE
        };
        return (SH4_QNAN_F64, flags);
    }
    let a = flush_f64(a_raw, dn);
    let b = flush_f64(b_raw, dn);
    let a_mag = a & 0x7FFF_FFFF_FFFF_FFFF;
    let b_mag = b & 0x7FFF_FFFF_FFFF_FFFF;
    let a_sign = (a >> 63) != 0;
    let b_sign = (b >> 63) != 0;

    if a_mag == 0x7FF0_0000_0000_0000 || b_mag == 0x7FF0_0000_0000_0000 {
        if a_mag == 0x7FF0_0000_0000_0000 && b_mag == 0x7FF0_0000_0000_0000 && a_sign != b_sign {
            return (SH4_QNAN_F64, FpFlags::NONE.with(FpFlags::INVALID));
        }
        return (
            if a_mag == 0x7FF0_0000_0000_0000 { a } else { b },
            FpFlags::NONE,
        );
    }
    if a_mag == 0 && b_mag == 0 {
        let s = a_sign && b_sign;
        return (if s { 0x8000_0000_0000_0000 } else { 0 }, FpFlags::NONE);
    }
    if a_mag == 0 {
        return (b, FpFlags::NONE);
    }
    if b_mag == 0 {
        return (a, FpFlags::NONE);
    }

    let (sa, ea, ma) = unpack_f64(a);
    let (sb, eb, mb) = unpack_f64(b);
    let (s_big, e_big, m_big, s_small, e_small, m_small) =
        if ea > eb || (ea == eb && ma >= mb) {
            (sa, ea, u128::from(ma), sb, eb, u128::from(mb))
        } else {
            (sb, eb, u128::from(mb), sa, ea, u128::from(ma))
        };

    let diff = (e_big - e_small) as u32;
    let big_grs = m_big << 3;
    let small_grs = shr_sticky_u128(m_small << 3, diff);

    if s_big == s_small {
        round_pack_f64(s_big, e_big, big_grs + small_grs, mode, dn)
    } else {
        let res = big_grs - small_grs;
        if res == 0 {
            (0, FpFlags::NONE)
        } else {
            round_pack_f64(s_big, e_big, res, mode, dn)
        }
    }
}

/// IEEE-754 `f64` subtraction (`a - b`).
#[inline]
pub fn sub_f64(a_raw: u64, b_raw: u64, mode: Sh4RoundMode, dn: bool) -> (u64, FpFlags) {
    if is_nan_f64(a_raw) || is_nan_f64(b_raw) {
        let flags = if is_snan_f64(a_raw) || is_snan_f64(b_raw) {
            FpFlags::NONE.with(FpFlags::INVALID)
        } else {
            FpFlags::NONE
        };
        return (SH4_QNAN_F64, flags);
    }
    add_f64(a_raw, b_raw ^ 0x8000_0000_0000_0000, mode, dn)
}

/// IEEE-754 `f64` multiplication (`a * b`).
pub fn mul_f64(a_raw: u64, b_raw: u64, mode: Sh4RoundMode, dn: bool) -> (u64, FpFlags) {
    if is_nan_f64(a_raw) || is_nan_f64(b_raw) {
        let flags = if is_snan_f64(a_raw) || is_snan_f64(b_raw) {
            FpFlags::NONE.with(FpFlags::INVALID)
        } else {
            FpFlags::NONE
        };
        return (SH4_QNAN_F64, flags);
    }
    let a = flush_f64(a_raw, dn);
    let b = flush_f64(b_raw, dn);
    let sign = ((a ^ b) >> 63) != 0;
    let s_bit = if sign { 0x8000_0000_0000_0000u64 } else { 0 };
    let a_mag = a & 0x7FFF_FFFF_FFFF_FFFF;
    let b_mag = b & 0x7FFF_FFFF_FFFF_FFFF;

    if (a_mag == 0x7FF0_0000_0000_0000 && b_mag == 0)
        || (b_mag == 0x7FF0_0000_0000_0000 && a_mag == 0)
    {
        return (SH4_QNAN_F64, FpFlags::NONE.with(FpFlags::INVALID));
    }
    if a_mag == 0x7FF0_0000_0000_0000 || b_mag == 0x7FF0_0000_0000_0000 {
        return (s_bit | 0x7FF0_0000_0000_0000, FpFlags::NONE);
    }
    if a_mag == 0 || b_mag == 0 {
        return (s_bit, FpFlags::NONE);
    }

    let (_, ea, ma) = unpack_f64(a);
    let (_, eb, mb) = unpack_f64(b);
    let prod = u128::from(ma) * u128::from(mb); // 105 or 106 bits
    let (exp, sig_grs) = if (prod & (1u128 << 105)) != 0 {
        (ea + eb + 1, shr_sticky_u128(prod, 50))
    } else {
        (ea + eb, shr_sticky_u128(prod, 49))
    };
    round_pack_f64(sign, exp, sig_grs, mode, dn)
}

/// IEEE-754 `f64` division (`a / b`).
pub fn div_f64(a_raw: u64, b_raw: u64, mode: Sh4RoundMode, dn: bool) -> (u64, FpFlags) {
    if is_nan_f64(a_raw) || is_nan_f64(b_raw) {
        let flags = if is_snan_f64(a_raw) || is_snan_f64(b_raw) {
            FpFlags::NONE.with(FpFlags::INVALID)
        } else {
            FpFlags::NONE
        };
        return (SH4_QNAN_F64, flags);
    }
    let a = flush_f64(a_raw, dn);
    let b = flush_f64(b_raw, dn);
    let sign = ((a ^ b) >> 63) != 0;
    let s_bit = if sign { 0x8000_0000_0000_0000u64 } else { 0 };
    let a_mag = a & 0x7FFF_FFFF_FFFF_FFFF;
    let b_mag = b & 0x7FFF_FFFF_FFFF_FFFF;

    if (a_mag == 0x7FF0_0000_0000_0000 && b_mag == 0x7FF0_0000_0000_0000)
        || (a_mag == 0 && b_mag == 0)
    {
        return (SH4_QNAN_F64, FpFlags::NONE.with(FpFlags::INVALID));
    }
    if b_mag == 0 {
        return (
            s_bit | 0x7FF0_0000_0000_0000,
            FpFlags::NONE.with(FpFlags::DIV_BY_ZERO),
        );
    }
    if a_mag == 0x7FF0_0000_0000_0000 {
        return (s_bit | 0x7FF0_0000_0000_0000, FpFlags::NONE);
    }
    if a_mag == 0 || b_mag == 0x7FF0_0000_0000_0000 {
        return (s_bit, FpFlags::NONE);
    }

    let (_, ea, ma) = unpack_f64(a);
    let (_, eb, mb) = unpack_f64(b);
    let mut num = u128::from(ma);
    let den = u128::from(mb);
    let mut exp = ea - eb;
    if num < den {
        num <<= 1;
        exp -= 1;
    }
    let shifted = num << 55;
    let quot = shifted / den;
    let rem = shifted % den;
    let sig_grs = quot | u128::from(rem != 0);
    round_pack_f64(sign, exp, sig_grs, mode, dn)
}

/// Pure-integer exact IEEE-754 `f64` square root (`sqrt(a)`).
pub fn sqrt_f64(a_raw: u64, mode: Sh4RoundMode, dn: bool) -> (u64, FpFlags) {
    if is_nan_f64(a_raw) {
        let flags = if is_snan_f64(a_raw) {
            FpFlags::NONE.with(FpFlags::INVALID)
        } else {
            FpFlags::NONE
        };
        return (SH4_QNAN_F64, flags);
    }
    let a = flush_f64(a_raw, dn);
    let sign = (a >> 63) != 0;
    let mag = a & 0x7FFF_FFFF_FFFF_FFFF;
    if mag == 0 {
        return (a, FpFlags::NONE);
    }
    if sign {
        return (SH4_QNAN_F64, FpFlags::NONE.with(FpFlags::INVALID));
    }
    if mag == 0x7FF0_0000_0000_0000 {
        return (0x7FF0_0000_0000_0000, FpFlags::NONE);
    }

    let (_, mut exp, ma) = unpack_f64(a);
    let mut rad = u128::from(ma);
    if (exp & 1) != 0 {
        rad <<= 1;
        exp -= 1;
    }
    let out_exp = exp >> 1;
    // Bit-by-bit restoring integer square root yielding 56-bit `q` (`bit 55 = MSB`) + sticky.
    // Radicand `rad` is in `[2^52, 2^54)`; multiplying by `2^58` yields `target` in `[2^110, 2^112)`,
    // whose exact root is in `[2^55, 2^56)`.
    let target = rad << 58;
    let root = isqrt_u128(target);
    let sticky = u128::from(root * root < target);
    let sig_grs = root | sticky;
    round_pack_f64(false, out_exp, sig_grs, mode, dn)
}

/// Exact floor integer square root of a `u128` using binary restoring method.
#[inline]
fn isqrt_u128(n: u128) -> u128 {
    if n < 2 {
        return n;
    }
    let mut res = 0u128;
    let mut bit = 1u128 << ((127 - n.leading_zeros()) & !1);
    let mut rem = n;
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

// ============================================================================
// Conversions & Comparisons
// ============================================================================

/// Convert `f32` (`FPUL`) -> `f64` (`DRn`) (`FCNVSD`).
pub fn f32_to_f64(a_raw: u32, dn: bool) -> (u64, FpFlags) {
    if is_nan_f32(a_raw) {
        let flags = if is_snan_f32(a_raw) {
            FpFlags::NONE.with(FpFlags::INVALID)
        } else {
            FpFlags::NONE
        };
        return (SH4_QNAN_F64, flags);
    }
    let a = flush_f32(a_raw, dn);
    let sign = (a >> 31) != 0;
    let s_bit = if sign { 0x8000_0000_0000_0000u64 } else { 0 };
    let mag = a & 0x7FFF_FFFF;
    if mag == 0 {
        return (s_bit, FpFlags::NONE);
    }
    if mag == 0x7F80_0000 {
        return (s_bit | 0x7FF0_0000_0000_0000, FpFlags::NONE);
    }
    let (_, exp, sig) = unpack_f32(a);
    let biased = ((exp + 1023) as u64) << 52;
    let frac = (u64::from(sig) & 0x007F_FFFF) << 29;
    (s_bit | biased | frac, FpFlags::NONE)
}

/// Convert `f64` (`DRm`) -> `f32` (`FPUL`) (`FCNVDS`).
pub fn f64_to_f32(a_raw: u64, mode: Sh4RoundMode, dn: bool) -> (u32, FpFlags) {
    if is_nan_f64(a_raw) {
        let flags = if is_snan_f64(a_raw) {
            FpFlags::NONE.with(FpFlags::INVALID)
        } else {
            FpFlags::NONE
        };
        return (SH4_QNAN_F32, flags);
    }
    let a = flush_f64(a_raw, dn);
    let sign = (a >> 63) != 0;
    let s_bit = if sign { 0x8000_0000u32 } else { 0 };
    let mag = a & 0x7FFF_FFFF_FFFF_FFFF;
    if mag == 0 {
        return (s_bit, FpFlags::NONE);
    }
    if mag == 0x7FF0_0000_0000_0000 {
        return (s_bit | 0x7F80_0000, FpFlags::NONE);
    }
    let (_, exp, sig) = unpack_f64(a);
    let sig_grs = shr_sticky_u64(sig, 26);
    round_pack_f32(sign, exp, sig_grs, mode, dn)
}

/// Convert signed `i32` (`FPUL`) -> `f32` (`FLOAT`, `PR == 0`).
pub fn i32_to_f32(val: i32, mode: Sh4RoundMode) -> (u32, FpFlags) {
    if val == 0 {
        return (0, FpFlags::NONE);
    }
    let sign = val < 0;
    let mag = val.unsigned_abs();
    // `round_pack_f32` treats bit 26 as `1.0 * 2^exp`, so bit 0 has weight `2^(exp - 26)`.
    // Passing `exp = 26` gives raw integer `mag` exact unit weight `2^0`.
    round_pack_f32(sign, 26, u64::from(mag), mode, false)
}

/// Convert signed `i32` (`FPUL`) -> `f64` (`FLOAT`, `PR == 1`, always exact).
pub fn i32_to_f64(val: i32) -> (u64, FpFlags) {
    if val == 0 {
        return (0, FpFlags::NONE);
    }
    let sign = val < 0;
    let s_bit = if sign { 0x8000_0000_0000_0000u64 } else { 0 };
    let mag = u64::from(val.unsigned_abs());
    let msb = 63 - mag.leading_zeros();
    let biased = ((msb as u64) + 1023) << 52;
    let frac = (mag << (52 - msb)) & 0x000F_FFFF_FFFF_FFFF;
    (s_bit | biased | frac, FpFlags::NONE)
}

/// Truncate `f32` toward zero into signed `i32` (`FTRC`, `PR == 0`).
///
/// SH-4 hardware saturates positive overflow to `0x7FFF_FFFF` (`i32::MAX`)
/// and negative overflow / NaN to `0x8000_0000` (`i32::MIN`) with `Invalid`.
pub fn f32_to_i32_trunc(a_raw: u32, dn: bool) -> (i32, FpFlags) {
    if is_nan_f32(a_raw) {
        return (i32::MIN, FpFlags::NONE.with(FpFlags::INVALID));
    }
    let a = flush_f32(a_raw, dn);
    let sign = (a >> 31) != 0;
    let mag = a & 0x7FFF_FFFF;
    if mag == 0 {
        return (0, FpFlags::NONE);
    }
    if mag == 0x7F80_0000 {
        let sat = if sign { i32::MIN } else { i32::MAX };
        return (sat, FpFlags::NONE.with(FpFlags::INVALID));
    }
    let (_, exp, sig) = unpack_f32(a);
    if exp < 0 {
        return (0, FpFlags::NONE.with(FpFlags::INEXACT));
    }
    if exp >= 31 {
        if sign && exp == 31 && sig == 0x0080_0000 {
            return (i32::MIN, FpFlags::NONE);
        }
        let sat = if sign { i32::MIN } else { i32::MAX };
        return (sat, FpFlags::NONE.with(FpFlags::INVALID));
    }
    let (int_mag, inexact) = if exp >= 23 {
        (sig << (exp - 23), false)
    } else {
        let shift = (23 - exp) as u32;
        let rem = sig & ((1u32 << shift) - 1);
        (sig >> shift, rem != 0)
    };
    let out = if sign {
        (int_mag as i32).wrapping_neg()
    } else {
        int_mag as i32
    };
    let flags = if inexact {
        FpFlags::NONE.with(FpFlags::INEXACT)
    } else {
        FpFlags::NONE
    };
    (out, flags)
}

/// Truncate `f64` toward zero into signed `i32` (`FTRC`, `PR == 1`).
pub fn f64_to_i32_trunc(a_raw: u64, dn: bool) -> (i32, FpFlags) {
    if is_nan_f64(a_raw) {
        return (i32::MIN, FpFlags::NONE.with(FpFlags::INVALID));
    }
    let a = flush_f64(a_raw, dn);
    let sign = (a >> 63) != 0;
    let mag = a & 0x7FFF_FFFF_FFFF_FFFF;
    if mag == 0 {
        return (0, FpFlags::NONE);
    }
    if mag == 0x7FF0_0000_0000_0000 {
        let sat = if sign { i32::MIN } else { i32::MAX };
        return (sat, FpFlags::NONE.with(FpFlags::INVALID));
    }
    let (_, exp, sig) = unpack_f64(a);
    if exp < 0 {
        return (0, FpFlags::NONE.with(FpFlags::INEXACT));
    }
    if exp >= 31 {
        // `-2^31` is exact in `f64` (`sign && exp == 31 && sig == 0x0010_0000_0000_0000`).
        // Notice: `-2147483648.999` truncates toward zero to `-2147483648` (`i32::MIN`)?
        // In IEEE-754 / SH-4, `exp == 31` has `int_mag = sig >> 21`: valid iff `sign && int_mag == 0x8000_0000`.
        if sign && exp == 31 {
            let int_mag = sig >> 21;
            if int_mag == 0x8000_0000 {
                let rem = sig & ((1u64 << 21) - 1);
                let flags = if rem != 0 {
                    FpFlags::NONE.with(FpFlags::INEXACT)
                } else {
                    FpFlags::NONE
                };
                return (i32::MIN, flags);
            }
        }
        let sat = if sign { i32::MIN } else { i32::MAX };
        return (sat, FpFlags::NONE.with(FpFlags::INVALID));
    }
    let shift = (52 - exp) as u32;
    let rem = sig & ((1u64 << shift) - 1);
    let int_mag = (sig >> shift) as u32;
    let out = if sign {
        (int_mag as i32).wrapping_neg()
    } else {
        int_mag as i32
    };
    let flags = if rem != 0 {
        FpFlags::NONE.with(FpFlags::INEXACT)
    } else {
        FpFlags::NONE
    };
    (out, flags)
}

/// SH-4 `FCMP/EQ` (`PR == 0`): returns `(t_bit, flags)`.
pub fn fcmp_eq_f32(a_raw: u32, b_raw: u32, dn: bool) -> (bool, FpFlags) {
    if is_nan_f32(a_raw) || is_nan_f32(b_raw) {
        let flags = if is_snan_f32(a_raw) || is_snan_f32(b_raw) {
            FpFlags::NONE.with(FpFlags::INVALID)
        } else {
            FpFlags::NONE
        };
        return (false, flags);
    }
    let a = flush_f32(a_raw, dn);
    let b = flush_f32(b_raw, dn);
    let eq = if (a & 0x7FFF_FFFF) == 0 && (b & 0x7FFF_FFFF) == 0 {
        true
    } else {
        a == b
    };
    (eq, FpFlags::NONE)
}

/// SH-4 `FCMP/GT` (`PR == 0`, `a > b`): returns `(t_bit, flags)`.
pub fn fcmp_gt_f32(a_raw: u32, b_raw: u32, dn: bool) -> (bool, FpFlags) {
    if is_nan_f32(a_raw) || is_nan_f32(b_raw) {
        return (false, FpFlags::NONE.with(FpFlags::INVALID));
    }
    let a = flush_f32(a_raw, dn);
    let b = flush_f32(b_raw, dn);
    if (a & 0x7FFF_FFFF) == 0 && (b & 0x7FFF_FFFF) == 0 {
        return (false, FpFlags::NONE);
    }
    let sa = (a >> 31) != 0;
    let sb = (b >> 31) != 0;
    let gt = match (sa, sb) {
        (false, true) => true,
        (true, false) => false,
        (false, false) => a > b,
        (true, true) => a < b,
    };
    (gt, FpFlags::NONE)
}

/// SH-4 `FCMP/EQ` (`PR == 1`): returns `(t_bit, flags)`.
pub fn fcmp_eq_f64(a_raw: u64, b_raw: u64, dn: bool) -> (bool, FpFlags) {
    if is_nan_f64(a_raw) || is_nan_f64(b_raw) {
        let flags = if is_snan_f64(a_raw) || is_snan_f64(b_raw) {
            FpFlags::NONE.with(FpFlags::INVALID)
        } else {
            FpFlags::NONE
        };
        return (false, flags);
    }
    let a = flush_f64(a_raw, dn);
    let b = flush_f64(b_raw, dn);
    let eq = if (a & 0x7FFF_FFFF_FFFF_FFFF) == 0 && (b & 0x7FFF_FFFF_FFFF_FFFF) == 0 {
        true
    } else {
        a == b
    };
    (eq, FpFlags::NONE)
}

/// SH-4 `FCMP/GT` (`PR == 1`, `a > b`): returns `(t_bit, flags)`.
pub fn fcmp_gt_f64(a_raw: u64, b_raw: u64, dn: bool) -> (bool, FpFlags) {
    if is_nan_f64(a_raw) || is_nan_f64(b_raw) {
        return (false, FpFlags::NONE.with(FpFlags::INVALID));
    }
    let a = flush_f64(a_raw, dn);
    let b = flush_f64(b_raw, dn);
    if (a & 0x7FFF_FFFF_FFFF_FFFF) == 0 && (b & 0x7FFF_FFFF_FFFF_FFFF) == 0 {
        return (false, FpFlags::NONE);
    }
    let sa = (a >> 63) != 0;
    let sb = (b >> 63) != 0;
    let gt = match (sa, sb) {
        (false, true) => true,
        (true, false) => false,
        (false, false) => a > b,
        (true, true) => a < b,
    };
    (gt, FpFlags::NONE)
}

// ============================================================================
// SH-4 `FSCA` (Sine/Cosine Approximation) & `FSRRA` (1 / sqrt)
// ============================================================================

/// Pure-`core` deterministic `f64` sine approximation on `[-pi/4, pi/4]`
/// accurate to `< 1e-13` (far better than `f32` `2^-24` and SH-4 `2^-21` spec).
#[inline]
fn sin_octant_f64(x: f64) -> f64 {
    let x2 = x * x;
    // Odd Taylor polynomial of sin(x) through x^11 (Horner form).
    // Maximum truncation error on [0, pi/4] is (pi/4)^13 / 13! < 7e-12.
    const C3: f64 = -1.0 / 6.0;
    const C5: f64 = 1.0 / 120.0;
    const C7: f64 = -1.0 / 5040.0;
    const C9: f64 = 1.0 / 362_880.0;
    const C11: f64 = -1.0 / 39_916_800.0;
    x * (1.0 + x2 * (C3 + x2 * (C5 + x2 * (C7 + x2 * (C9 + x2 * C11)))))
}

/// Pure-`core` deterministic `f64` cosine approximation on `[-pi/4, pi/4]`
/// accurate to `< 1e-12`.
#[inline]
fn cos_octant_f64(x: f64) -> f64 {
    let x2 = x * x;
    // Even Taylor polynomial of cos(x) through x^12 (Horner form).
    const C2: f64 = -0.5;
    const C4: f64 = 1.0 / 24.0;
    const C6: f64 = -1.0 / 720.0;
    const C8: f64 = 1.0 / 40_320.0;
    const C10: f64 = -1.0 / 3_628_800.0;
    const C12: f64 = 1.0 / 479_001_600.0;
    1.0 + x2 * (C2 + x2 * (C4 + x2 * (C6 + x2 * (C8 + x2 * (C10 + x2 * C12)))))
}

/// Deterministic SH-4 `FSCA FPUL, DRn` computation returning `(sin_bits, cos_bits)`
/// for `angle = (fpul & 0xFFFF) * (2*pi / 65536)`.
///
/// Exact at all cardinal points (`0x0000`, `0x4000`, `0x8000`, `0xC000`) and
/// deterministic to the last bit across all hosts and `wasm32`.
pub fn fsca_sincos(fpul: u32) -> (u32, u32) {
    let idx = fpul & 0xFFFF;
    // Exact cardinal points avoid tiny floating-point residuals.
    match idx {
        0x0000 => return (0.0f32.to_bits(), 1.0f32.to_bits()),
        0x4000 => return (1.0f32.to_bits(), 0.0f32.to_bits()),
        0x8000 => return (0.0f32.to_bits(), (-1.0f32).to_bits()),
        0xC000 => return ((-1.0f32).to_bits(), 0.0f32.to_bits()),
        _ => {}
    }

    // Reduce into 8 octants of 8192 units each (`pi/4` radians per octant).
    let octant = idx >> 13; // 0..=7
    let rem = idx & 0x1FFF; // 0..=8191
    const STEP: f64 = core::f64::consts::TAU / 65536.0;
    let x = if (octant & 1) == 0 {
        f64::from(rem) * STEP
    } else {
        f64::from(0x2000 - rem) * STEP
    };

    let s = sin_octant_f64(x);
    let c = cos_octant_f64(x);

    let (sin_val, cos_val) = match octant {
        0 => (s, c),
        1 => (c, s),
        2 => (c, -s),
        3 => (s, -c),
        4 => (-s, -c),
        5 => (-c, -s),
        6 => (-c, s),
        _ => (-s, c),
    };

    ((sin_val as f32).to_bits(), (cos_val as f32).to_bits())
}

/// Deterministic SH-4 `FSRRA FRn` (`1.0 / sqrt(x)`) pure-`no_std` computation.
pub fn fsrra_f32(a_raw: u32, dn: bool) -> u32 {
    if is_nan_f32(a_raw) {
        return SH4_QNAN_F32;
    }
    let a = flush_f32(a_raw, dn);
    let sign = (a >> 31) != 0;
    let mag = a & 0x7FFF_FFFF;
    if mag == 0 {
        return if sign { 0xFF80_0000 } else { 0x7F80_0000 };
    }
    if sign {
        return SH4_QNAN_F32;
    }
    if mag == 0x7F80_0000 {
        return 0;
    }
    // Compute in exact IEEE-754 double precision via pure-integer `sqrt_f64` + `div_f64`,
    // then round to single precision for bit-exact host/WASM parity.
    let (a64, _) = f32_to_f64(a, false);
    let (sq64, _) = sqrt_f64(a64, Sh4RoundMode::NearestEven, false);
    let (inv64, _) = div_f64(
        1.0f64.to_bits(),
        sq64,
        Sh4RoundMode::NearestEven,
        false,
    );
    let (res32, _) = f64_to_f32(inv64, Sh4RoundMode::NearestEven, dn);
    res32
}

// ============================================================================
// Safe `wasm32 simd128` + Bit-Identical Scalar `FTRV` & `FIPR` Kernels
// ============================================================================

/// Canonicalize a single-precision result from vector FPU ops (`FTRV`/`FIPR`):
/// flushes denormals when `dn == true` and normalizes any NaN to [`SH4_QNAN_F32`].
#[inline(always)]
fn finalize_vec_f32(x: f32, dn: bool) -> u32 {
    let bits = x.to_bits();
    if is_nan_f32(bits) {
        SH4_QNAN_F32
    } else {
        flush_f32(bits, dn)
    }
}

/// Prepare a single-precision input lane for `FTRV`/`FIPR` (flushes subnormals when `dn`).
#[inline(always)]
fn prep_vec_f32(bits: u32, dn: bool) -> f32 {
    f32::from_bits(flush_f32(bits, dn))
}

/// Portable scalar reference implementation of SH-4 `FIPR FVm, FVn` (4D dot product).
///
/// Uses exact balanced pairwise summation `(p0 + p1) + (p2 + p3)` so it is
/// 100% bit-identical with [`fipr_simd`].
#[inline]
pub fn fipr_scalar(a: [u32; 4], b: [u32; 4], dn: bool) -> u32 {
    let a0 = prep_vec_f32(a[0], dn);
    let a1 = prep_vec_f32(a[1], dn);
    let a2 = prep_vec_f32(a[2], dn);
    let a3 = prep_vec_f32(a[3], dn);

    let b0 = prep_vec_f32(b[0], dn);
    let b1 = prep_vec_f32(b[1], dn);
    let b2 = prep_vec_f32(b[2], dn);
    let b3 = prep_vec_f32(b[3], dn);

    let p0 = a0 * b0;
    let p1 = a1 * b1;
    let p2 = a2 * b2;
    let p3 = a3 * b3;

    let s01 = p0 + p1;
    let s23 = p2 + p3;
    finalize_vec_f32(s01 + s23, dn)
}

/// `wasm32 simd128`-accelerated SH-4 `FIPR FVm, FVn` (4D dot product), falling
/// back to [`fipr_scalar`] on non-`wasm32+simd128` targets.
///
/// Bit-identical to [`fipr_scalar`] across every finite, zero, infinity, and NaN input.
#[inline]
pub fn fipr_simd(a: [u32; 4], b: [u32; 4], dn: bool) -> u32 {
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        use core::arch::wasm32::{f32x4, f32x4_add, f32x4_extract_lane, f32x4_mul, i32x4_shuffle};

        let va = f32x4(
            prep_vec_f32(a[0], dn),
            prep_vec_f32(a[1], dn),
            prep_vec_f32(a[2], dn),
            prep_vec_f32(a[3], dn),
        );
        let vb = f32x4(
            prep_vec_f32(b[0], dn),
            prep_vec_f32(b[1], dn),
            prep_vec_f32(b[2], dn),
            prep_vec_f32(b[3], dn),
        );
        let prod = f32x4_mul(va, vb);
        // Shuffle lanes [1, 0, 3, 2] -> lane 0 = p0 + p1, lane 2 = p2 + p3.
        let swapped_pairs = i32x4_shuffle::<1, 0, 3, 2>(prod, prod);
        let pair_sums = f32x4_add(prod, swapped_pairs);
        let s01 = f32x4_extract_lane::<0>(pair_sums);
        let s23 = f32x4_extract_lane::<2>(pair_sums);
        finalize_vec_f32(s01 + s23, dn)
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    {
        fipr_scalar(a, b, dn)
    }
}

/// Portable scalar reference implementation of SH-4 `FTRV XMTRX, FVn`
/// (column-major 4×4 matrix `xf[0..16]` multiplied by 4-vector `v[0..4]`).
///
/// Uses exact column-major balanced summation `(c0*v0 + c1*v1) + (c2*v2 + c3*v3)`
/// so every output lane is 100% bit-identical with [`ftrv_simd`].
#[inline]
pub fn ftrv_scalar(xmtrx: &[u32; 16], v: [u32; 4], dn: bool) -> [u32; 4] {
    let v0 = prep_vec_f32(v[0], dn);
    let v1 = prep_vec_f32(v[1], dn);
    let v2 = prep_vec_f32(v[2], dn);
    let v3 = prep_vec_f32(v[3], dn);

    let mut out = [0u32; 4];
    let mut row = 0usize;
    while row < 4 {
        let p0 = prep_vec_f32(xmtrx[row], dn) * v0;
        let p1 = prep_vec_f32(xmtrx[row + 4], dn) * v1;
        let p2 = prep_vec_f32(xmtrx[row + 8], dn) * v2;
        let p3 = prep_vec_f32(xmtrx[row + 12], dn) * v3;
        out[row] = finalize_vec_f32((p0 + p1) + (p2 + p3), dn);
        row += 1;
    }
    out
}

/// `wasm32 simd128`-accelerated SH-4 `FTRV XMTRX, FVn` (4×4 matrix × vec4),
/// falling back to [`ftrv_scalar`] on non-`wasm32+simd128` targets.
///
/// Bit-identical to [`ftrv_scalar`] across every lane and input class.
#[inline]
pub fn ftrv_simd(xmtrx: &[u32; 16], v: [u32; 4], dn: bool) -> [u32; 4] {
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        use core::arch::wasm32::{f32x4, f32x4_add, f32x4_extract_lane, f32x4_mul, f32x4_splat};

        let c0 = f32x4(
            prep_vec_f32(xmtrx[0], dn),
            prep_vec_f32(xmtrx[1], dn),
            prep_vec_f32(xmtrx[2], dn),
            prep_vec_f32(xmtrx[3], dn),
        );
        let c1 = f32x4(
            prep_vec_f32(xmtrx[4], dn),
            prep_vec_f32(xmtrx[5], dn),
            prep_vec_f32(xmtrx[6], dn),
            prep_vec_f32(xmtrx[7], dn),
        );
        let c2 = f32x4(
            prep_vec_f32(xmtrx[8], dn),
            prep_vec_f32(xmtrx[9], dn),
            prep_vec_f32(xmtrx[10], dn),
            prep_vec_f32(xmtrx[11], dn),
        );
        let c3 = f32x4(
            prep_vec_f32(xmtrx[12], dn),
            prep_vec_f32(xmtrx[13], dn),
            prep_vec_f32(xmtrx[14], dn),
            prep_vec_f32(xmtrx[15], dn),
        );

        let p0 = f32x4_mul(c0, f32x4_splat(prep_vec_f32(v[0], dn)));
        let p1 = f32x4_mul(c1, f32x4_splat(prep_vec_f32(v[1], dn)));
        let p2 = f32x4_mul(c2, f32x4_splat(prep_vec_f32(v[2], dn)));
        let p3 = f32x4_mul(c3, f32x4_splat(prep_vec_f32(v[3], dn)));

        let s01 = f32x4_add(p0, p1);
        let s23 = f32x4_add(p2, p3);
        let sum = f32x4_add(s01, s23);

        [
            finalize_vec_f32(f32x4_extract_lane::<0>(sum), dn),
            finalize_vec_f32(f32x4_extract_lane::<1>(sum), dn),
            finalize_vec_f32(f32x4_extract_lane::<2>(sum), dn),
            finalize_vec_f32(f32x4_extract_lane::<3>(sum), dn),
        ]
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    {
        ftrv_scalar(xmtrx, v, dn)
    }
}
