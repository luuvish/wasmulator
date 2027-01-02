// SPDX-License-Identifier: MIT
//! Deterministic pure-`core` (`no_std`) IEEE 754-854 80-bit extended-precision
//! (`Ext80`) arithmetic, 80-bit packed BCD conversion, and pure-Rust transcendental
//! functions for the 80387 x87 FPU.
//!
//! All arithmetic and transcendental routines operate exclusively on integer/`u128`
//! operations and basic IEEE 754 `f64` `+`/`-`/`*`/`/`, guaranteeing bit-identical
//! determinism across `x86_64`, `aarch64`, and `wasm32-unknown-unknown` without
//! `std` or platform `libm`.

use serde::{Deserialize, Serialize};

/// x87 FPU rounding control (`CW[11:10]`).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[repr(u8)]
pub enum FpuRound {
    /// Round to nearest, ties to even (`00`).
    NearestEven = 0,
    /// Round down toward `-infinity` (`01`).
    Down = 1,
    /// Round up toward `+infinity` (`10`).
    Up = 2,
    /// Round toward zero / truncate (`11`).
    Trunc = 3,
}

impl FpuRound {
    #[inline(always)]
    pub const fn from_cw(cw: u16) -> Self {
        match (cw >> 10) & 3 {
            0 => Self::NearestEven,
            1 => Self::Down,
            2 => Self::Up,
            _ => Self::Trunc,
        }
    }
}

/// x87 FPU precision control (`CW[9:8]`).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[repr(u8)]
pub enum FpuPrec {
    /// 24-bit single precision (`00`).
    Single24 = 0,
    /// 53-bit double precision (`10`).
    Double53 = 2,
    /// 64-bit extended precision (`11`).
    Extended64 = 3,
}

impl FpuPrec {
    #[inline(always)]
    pub const fn from_cw(cw: u16) -> Self {
        match (cw >> 8) & 3 {
            0 => Self::Single24,
            2 => Self::Double53,
            _ => Self::Extended64,
        }
    }
}

/// IEEE 754-854 80-bit extended-precision floating-point value.
///
/// Layout matches x87 10-byte memory format:
/// - `sig`: 64-bit significand with explicit integer bit at bit 63
/// - `exp`: 15-bit biased exponent (`0x0000` = zero/denormal, `0x3FFF` = 2^0, `0x7FFF` = Inf/NaN)
/// - `sign`: `true` if negative
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Ext80 {
    pub sig: u64,
    pub exp: u16,
    pub sign: bool,
}

impl Ext80 {
    pub const BIAS: i32 = 16383;

    pub const ZERO: Self = Self {
        sig: 0,
        exp: 0,
        sign: false,
    };
    pub const NEG_ZERO: Self = Self {
        sig: 0,
        exp: 0,
        sign: true,
    };
    pub const ONE: Self = Self {
        sig: 0x8000_0000_0000_0000,
        exp: 0x3FFF,
        sign: false,
    };
    pub const POS_INF: Self = Self {
        sig: 0x8000_0000_0000_0000,
        exp: 0x7FFF,
        sign: false,
    };
    pub const NEG_INF: Self = Self {
        sig: 0x8000_0000_0000_0000,
        exp: 0x7FFF,
        sign: true,
    };
    /// Canonical x87 real indefinite quiet NaN (`-QNaN`).
    pub const INDEFINITE: Self = Self {
        sig: 0xC000_0000_0000_0000,
        exp: 0x7FFF,
        sign: true,
    };

    // Exact 80-bit x87 hardware constants (Intel 80387 manual):
    /// `FLDPI` ($\pi$).
    pub const PI: Self = Self {
        sig: 0xC90F_DAA2_2168_C235,
        exp: 0x4000,
        sign: false,
    };
    /// `FLDL2T` ($\log_2 10$).
    pub const L2T: Self = Self {
        sig: 0xD49A_784B_CD1B_8AFE,
        exp: 0x4000,
        sign: false,
    };
    /// `FLDL2E` ($\log_2 e$).
    pub const L2E: Self = Self {
        sig: 0xB8AA_3B29_5C17_F0BC,
        exp: 0x3FFF,
        sign: false,
    };
    /// `FLDLG2` ($\log_{10} 2$).
    pub const LG2: Self = Self {
        sig: 0x9A20_9A84_FBCF_F799,
        exp: 0x3FFD,
        sign: false,
    };
    /// `FLDLN2` ($\ln 2$).
    pub const LN2: Self = Self {
        sig: 0xB172_17F7_D1CF_79AC,
        exp: 0x3FFE,
        sign: false,
    };

    /// Decode from 10-byte x87 little-endian memory image (`m80fp`).
    #[inline]
    pub const fn from_bytes(b: [u8; 10]) -> Self {
        let sig = u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]);
        let exp_sign = u16::from_le_bytes([b[8], b[9]]);
        Self {
            sig,
            exp: exp_sign & 0x7FFF,
            sign: (exp_sign & 0x8000) != 0,
        }
    }

    /// Encode into 10-byte x87 little-endian memory image (`m80fp`).
    #[inline]
    pub const fn to_bytes(self) -> [u8; 10] {
        let s = self.sig.to_le_bytes();
        let es = ((if self.sign { 0x8000u16 } else { 0 }) | (self.exp & 0x7FFF)).to_le_bytes();
        [s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7], es[0], es[1]]
    }

    #[inline(always)]
    pub const fn is_zero(self) -> bool {
        self.exp == 0 && self.sig == 0
    }

    #[inline(always)]
    pub const fn is_denormal(self) -> bool {
        self.exp == 0 && self.sig != 0
    }

    #[inline(always)]
    pub const fn is_inf(self) -> bool {
        self.exp == 0x7FFF && (self.sig & 0x7FFF_FFFF_FFFF_FFFF) == 0
    }

    #[inline(always)]
    pub const fn is_nan(self) -> bool {
        self.exp == 0x7FFF && (self.sig & 0x7FFF_FFFF_FFFF_FFFF) != 0
    }

    #[inline(always)]
    pub const fn is_snan(self) -> bool {
        self.is_nan() && (self.sig & 0x4000_0000_0000_0000) == 0
    }

    #[inline(always)]
    pub const fn is_unsupported(self) -> bool {
        self.exp != 0 && self.exp != 0x7FFF && (self.sig & 0x8000_0000_0000_0000) == 0
    }

    /// Return x87 2-bit Tag Word code (`00` valid, `01` zero, `10` special).
    #[inline]
    pub const fn tag_bits(self) -> u8 {
        if self.is_zero() {
            1
        } else if self.exp == 0x7FFF || self.exp == 0 || (self.sig & 0x8000_0000_0000_0000) == 0 {
            2
        } else {
            0
        }
    }

    #[inline(always)]
    pub const fn neg(self) -> Self {
        Self {
            sig: self.sig,
            exp: self.exp,
            sign: !self.sign,
        }
    }

    #[inline(always)]
    pub const fn abs(self) -> Self {
        Self {
            sig: self.sig,
            exp: self.exp,
            sign: false,
        }
    }

    /// Convert an IEEE 754 `f32` losslessly into [`Ext80`].
    pub fn from_f32(v: f32) -> Self {
        let bits = v.to_bits();
        let sign = (bits >> 31) != 0;
        let exp = ((bits >> 23) & 0xFF) as i32;
        let frac = bits & 0x007F_FFFF;
        if exp == 0 {
            if frac == 0 {
                return Self {
                    sig: 0,
                    exp: 0,
                    sign,
                };
            }
            // Normalize subnormal f32 into normal Ext80.
            let lz = frac.leading_zeros() - 9; // frac is 23 bits -> shift so bit 22 moves to bit 63
            let sig = u64::from(frac) << (41 + lz);
            let e = (Self::BIAS - 126 - lz as i32) as u16;
            Self { sig, exp: e, sign }
        } else if exp == 0xFF {
            if frac == 0 {
                Self {
                    sig: 0x8000_0000_0000_0000,
                    exp: 0x7FFF,
                    sign,
                }
            } else {
                // Convert SNaN to QNaN on load? Preserve payload, quiet bit at bit 62.
                let sig = 0xC000_0000_0000_0000 | (u64::from(frac) << 40);
                Self {
                    sig,
                    exp: 0x7FFF,
                    sign,
                }
            }
        } else {
            let sig = 0x8000_0000_0000_0000 | (u64::from(frac) << 40);
            let e = (exp - 127 + Self::BIAS) as u16;
            Self { sig, exp: e, sign }
        }
    }

    /// Convert an IEEE 754 `f64` losslessly into [`Ext80`].
    pub fn from_f64(v: f64) -> Self {
        let bits = v.to_bits();
        let sign = (bits >> 63) != 0;
        let exp = ((bits >> 52) & 0x7FF) as i32;
        let frac = bits & 0x000F_FFFF_FFFF_FFFF;
        if exp == 0 {
            if frac == 0 {
                return Self {
                    sig: 0,
                    exp: 0,
                    sign,
                };
            }
            let lz = frac.leading_zeros() - 12;
            let sig = frac << (12 + lz);
            let e = (Self::BIAS - 1022 - lz as i32) as u16;
            Self { sig, exp: e, sign }
        } else if exp == 0x7FF {
            if frac == 0 {
                Self {
                    sig: 0x8000_0000_0000_0000,
                    exp: 0x7FFF,
                    sign,
                }
            } else {
                let sig = 0xC000_0000_0000_0000 | (frac << 11);
                Self {
                    sig,
                    exp: 0x7FFF,
                    sign,
                }
            }
        } else {
            let sig = 0x8000_0000_0000_0000 | (frac << 11);
            let e = (exp - 1023 + Self::BIAS) as u16;
            Self { sig, exp: e, sign }
        }
    }

    /// Convert [`Ext80`] to IEEE 754 `f64` respecting `round`.
    pub fn to_f64(self, round: FpuRound) -> f64 {
        let sign_bit = if self.sign { 1u64 << 63 } else { 0 };
        if self.is_zero() {
            return f64::from_bits(sign_bit);
        }
        if self.is_inf() {
            return f64::from_bits(sign_bit | (0x7FFu64 << 52));
        }
        if self.is_nan() {
            let payload = (self.sig >> 11) & 0x0007_FFFF_FFFF_FFFF;
            return f64::from_bits(sign_bit | (0x7FFu64 << 52) | (1u64 << 51) | payload);
        }

        let (unbiased_exp, sig) = self.normalize_finite();
        let mut exp64 = unbiased_exp + 1023;

        if exp64 >= 0x7FF {
            return match round {
                FpuRound::Trunc => f64::from_bits(sign_bit | 0x7FEF_FFFF_FFFF_FFFF),
                FpuRound::Down if !self.sign => f64::from_bits(0x7FEF_FFFF_FFFF_FFFF),
                FpuRound::Up if self.sign => f64::from_bits(sign_bit | 0x7FEF_FFFF_FFFF_FFFF),
                _ => f64::from_bits(sign_bit | (0x7FFu64 << 52)),
            };
        }

        if exp64 <= 0 {
            // Subnormal or underflow to zero.
            let shift = (1 - exp64) as u32;
            if shift >= 64 {
                let inc = should_round_up(self.sign, round, false, false, true);
                return f64::from_bits(sign_bit | u64::from(inc));
            }
            let total_shift = 11 + shift;
            if total_shift >= 64 {
                let half = if total_shift == 64 {
                    (sig & 0x8000_0000_0000_0000) != 0
                } else {
                    false
                };
                let sticky = if total_shift == 64 {
                    (sig & 0x7FFF_FFFF_FFFF_FFFF) != 0
                } else {
                    sig != 0
                };
                let inc = should_round_up(self.sign, round, false, half, sticky);
                return f64::from_bits(sign_bit | u64::from(inc));
            }
            let frac = sig >> total_shift;
            let rem_mask = (1u64 << total_shift) - 1;
            let rem = sig & rem_mask;
            let half_bit = 1u64 << (total_shift - 1);
            let inc = should_round_up(
                self.sign,
                round,
                (frac & 1) != 0,
                (rem & half_bit) != 0,
                (rem & (half_bit - 1)) != 0,
            );
            let res = frac + u64::from(inc);
            return f64::from_bits(sign_bit | res);
        }

        // Normal f64: keep top 53 bits (`sig >> 11`).
        let mut mant = sig >> 11;
        let rem = sig & 0x7FF;
        let inc = should_round_up(
            self.sign,
            round,
            (mant & 1) != 0,
            (rem & 0x400) != 0,
            (rem & 0x3FF) != 0,
        );
        if inc {
            mant += 1;
            if mant >= (1u64 << 53) {
                mant >>= 1;
                exp64 += 1;
                if exp64 >= 0x7FF {
                    return f64::from_bits(sign_bit | (0x7FFu64 << 52));
                }
            }
        }
        let frac = mant & 0x000F_FFFF_FFFF_FFFF;
        f64::from_bits(sign_bit | ((exp64 as u64) << 52) | frac)
    }

    /// Convert [`Ext80`] to IEEE 754 `f32` respecting `round`.
    pub fn to_f32(self, round: FpuRound) -> f32 {
        let sign_bit = if self.sign { 1u32 << 31 } else { 0 };
        if self.is_zero() {
            return f32::from_bits(sign_bit);
        }
        if self.is_inf() {
            return f32::from_bits(sign_bit | (0xFFu32 << 23));
        }
        if self.is_nan() {
            let payload = ((self.sig >> 40) as u32) & 0x003F_FFFF;
            return f32::from_bits(sign_bit | (0xFFu32 << 23) | (1u32 << 22) | payload);
        }

        let (unbiased_exp, sig) = self.normalize_finite();
        let mut exp32 = unbiased_exp + 127;

        if exp32 >= 0xFF {
            return match round {
                FpuRound::Trunc => f32::from_bits(sign_bit | 0x7F7F_FFFF),
                FpuRound::Down if !self.sign => f32::from_bits(0x7F7F_FFFF),
                FpuRound::Up if self.sign => f32::from_bits(sign_bit | 0x7F7F_FFFF),
                _ => f32::from_bits(sign_bit | (0xFFu32 << 23)),
            };
        }

        if exp32 <= 0 {
            let shift = (1 - exp32) as u32;
            let total_shift = 40 + shift;
            if total_shift >= 64 {
                let half = total_shift == 64 && (sig & 0x8000_0000_0000_0000) != 0;
                let sticky = if total_shift == 64 {
                    (sig & 0x7FFF_FFFF_FFFF_FFFF) != 0
                } else {
                    sig != 0
                };
                let inc = should_round_up(self.sign, round, false, half, sticky);
                return f32::from_bits(sign_bit | u32::from(inc));
            }
            let frac = (sig >> total_shift) as u32;
            let rem_mask = (1u64 << total_shift) - 1;
            let rem = sig & rem_mask;
            let half_bit = 1u64 << (total_shift - 1);
            let inc = should_round_up(
                self.sign,
                round,
                (frac & 1) != 0,
                (rem & half_bit) != 0,
                (rem & (half_bit - 1)) != 0,
            );
            return f32::from_bits(sign_bit | (frac + u32::from(inc)));
        }

        let mut mant = (sig >> 40) as u32;
        let rem = sig & ((1u64 << 40) - 1);
        let inc = should_round_up(
            self.sign,
            round,
            (mant & 1) != 0,
            (rem & (1u64 << 39)) != 0,
            (rem & ((1u64 << 39) - 1)) != 0,
        );
        if inc {
            mant += 1;
            if mant >= (1u32 << 24) {
                mant >>= 1;
                exp32 += 1;
                if exp32 >= 0xFF {
                    return f32::from_bits(sign_bit | (0xFFu32 << 23));
                }
            }
        }
        f32::from_bits(sign_bit | ((exp32 as u32) << 23) | (mant & 0x007F_FFFF))
    }

    /// Exact conversion from signed 64-bit integer to [`Ext80`] (lossless!).
    pub fn from_i64(val: i64) -> Self {
        if val == 0 {
            return Self::ZERO;
        }
        let sign = val < 0;
        let mag = val.unsigned_abs();
        let lz = mag.leading_zeros();
        let sig = mag << lz;
        let exp = (Self::BIAS + 63 - lz as i32) as u16;
        Self { sig, exp, sign }
    }

    /// Exact conversion from [`Ext80`] to signed 64-bit integer respecting `round`.
    /// Returns `(value, overflow_or_invalid)`.
    pub fn to_i64(self, round: FpuRound) -> (i64, bool) {
        if self.is_nan() || self.is_inf() {
            return (i64::MIN, true);
        }
        if self.is_zero() {
            return (0, false);
        }
        let (exp, sig) = self.normalize_finite();
        if exp < 0 {
            // 0 < |x| < 1
            let half = exp == -1 && (sig & 0x8000_0000_0000_0000) != 0;
            let sticky = if exp == -1 {
                (sig & 0x7FFF_FFFF_FFFF_FFFF) != 0
            } else {
                true
            };
            let inc = should_round_up(self.sign, round, false, half, sticky);
            if inc {
                return (if self.sign { -1 } else { 1 }, false);
            }
            return (0, false);
        }
        if exp > 63 {
            return (i64::MIN, true);
        }
        let shift = (63 - exp) as u32;
        let mut mag = if shift == 0 { sig } else { sig >> shift };
        if shift > 0 {
            let rem_mask = (1u64 << shift) - 1;
            let rem = sig & rem_mask;
            let half_bit = 1u64 << (shift - 1);
            let inc = should_round_up(
                self.sign,
                round,
                (mag & 1) != 0,
                (rem & half_bit) != 0,
                (rem & (half_bit - 1)) != 0,
            );
            if inc {
                let (next, ov) = mag.overflowing_add(1);
                if ov {
                    return (i64::MIN, true);
                }
                mag = next;
            }
        }
        if self.sign {
            if mag > (1u64 << 63) {
                (i64::MIN, true)
            } else if mag == (1u64 << 63) {
                (i64::MIN, false)
            } else {
                (-(mag as i64), false)
            }
        } else if mag >= (1u64 << 63) {
            (i64::MIN, true)
        } else {
            (mag as i64, false)
        }
    }

    /// Decode an 80-bit x87 packed BCD value (`FBLD`) into an exact [`Ext80`].
    pub fn from_bcd80(bytes: [u8; 10]) -> Self {
        let sign = (bytes[9] & 0x80) != 0;
        let mut val: u64 = 0;
        let mut mul: u64 = 1;
        for &b in &bytes[..9] {
            let lo = u64::from(b & 0x0F);
            let hi = u64::from((b >> 4) & 0x0F);
            val = val.wrapping_add(lo.wrapping_mul(mul));
            mul = mul.wrapping_mul(10);
            val = val.wrapping_add(hi.wrapping_mul(mul));
            mul = mul.wrapping_mul(10);
        }
        if val == 0 {
            return Self {
                sig: 0,
                exp: 0,
                sign,
            };
        }
        let lz = val.leading_zeros();
        let sig = val << lz;
        let exp = (Self::BIAS + 63 - lz as i32) as u16;
        Self { sig, exp, sign }
    }

    /// Encode [`Ext80`] into an 80-bit x87 packed BCD value (`FBSTP`).
    /// Returns `(bcd_bytes, invalid_flag)`.
    pub fn to_bcd80(self, round: FpuRound) -> ([u8; 10], bool) {
        const BCD_MAX: u64 = 999_999_999_999_999_999; // 10^18 - 1
        let (v, invalid) = self.to_i64(round);
        if invalid || v.unsigned_abs() > BCD_MAX {
            // x87 BCD indefinite value: 0xFFFF_C000_0000_0000_0000
            return (
                [0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xC0, 0xFF, 0xFF],
                true,
            );
        }
        let mut mag = v.unsigned_abs();
        let mut out = [0u8; 10];
        for byte in out.iter_mut().take(9) {
            let d0 = (mag % 10) as u8;
            mag /= 10;
            let d1 = (mag % 10) as u8;
            mag /= 10;
            *byte = d0 | (d1 << 4);
        }
        if self.sign && v <= 0 {
            out[9] = 0x80;
        }
        (out, false)
    }

    /// Normalize a non-zero finite [`Ext80`] into `(unbiased_exp, normalized_sig_with_bit63)`.
    #[inline]
    pub fn normalize_finite(self) -> (i32, u64) {
        debug_assert!(!self.is_zero() && self.exp != 0x7FFF);
        let mut exp = if self.exp == 0 {
            1 - Self::BIAS
        } else {
            i32::from(self.exp) - Self::BIAS
        };
        let lz = self.sig.leading_zeros();
        let sig = self.sig << lz;
        exp -= lz as i32;
        (exp, sig)
    }

    /// Pack a normalized `(sign, unbiased_exp, sig_hi, round_tail)` into [`Ext80`] with
    /// rounding and precision control.
    fn pack(
        sign: bool,
        mut exp: i32,
        mut sig: u64,
        mut tail: u64,
        round: FpuRound,
        prec: FpuPrec,
    ) -> Self {
        if sig == 0 && tail == 0 {
            return Self {
                sig: 0,
                exp: 0,
                sign,
            };
        }
        // Normalize so bit 63 of `sig` is 1.
        if sig == 0 {
            let lz = tail.leading_zeros();
            sig = tail << lz;
            tail = 0;
            exp -= 64 + lz as i32;
        } else if (sig & 0x8000_0000_0000_0000) == 0 {
            let lz = sig.leading_zeros();
            sig = (sig << lz) | (tail >> (64 - lz));
            tail <<= lz;
            exp -= lz as i32;
        }

        // Handle subnormal / underflow before rounding.
        let min_exp = 1 - Self::BIAS;
        if exp < min_exp {
            let shift = (min_exp - exp) as u32;
            if shift >= 64 {
                let half = shift == 64 && (sig & 0x8000_0000_0000_0000) != 0;
                let sticky = if shift == 64 {
                    (sig & 0x7FFF_FFFF_FFFF_FFFF) != 0 || tail != 0
                } else {
                    sig != 0 || tail != 0
                };
                let inc = should_round_up(sign, round, false, half, sticky);
                return Self {
                    sig: u64::from(inc),
                    exp: 0,
                    sign,
                };
            }
            let shifted_out = (sig << (64 - shift)) | u64::from(tail != 0);
            sig >>= shift;
            tail = shifted_out;
            let inc = should_round_up(
                sign,
                round,
                (sig & 1) != 0,
                (tail & 0x8000_0000_0000_0000) != 0,
                (tail & 0x7FFF_FFFF_FFFF_FFFF) != 0,
            );
            if inc {
                sig += 1;
                if (sig & 0x8000_0000_0000_0000) != 0 {
                    return Self { sig, exp: 1, sign };
                }
            }
            return Self { sig, exp: 0, sign };
        }

        // Apply precision control rounding (24, 53, or 64 bits).
        let drop_bits: u32 = match prec {
            FpuPrec::Single24 => 40,
            FpuPrec::Double53 => 11,
            FpuPrec::Extended64 => 0,
        };
        if drop_bits == 0 {
            let inc = should_round_up(
                sign,
                round,
                (sig & 1) != 0,
                (tail & 0x8000_0000_0000_0000) != 0,
                (tail & 0x7FFF_FFFF_FFFF_FFFF) != 0,
            );
            if inc {
                let (next, ov) = sig.overflowing_add(1);
                if ov {
                    sig = 0x8000_0000_0000_0000;
                    exp += 1;
                } else {
                    sig = next;
                }
            }
        } else {
            let keep_mask = !((1u64 << drop_bits) - 1);
            let half_bit = 1u64 << (drop_bits - 1);
            let rem = sig & !keep_mask;
            let lsb = (sig & (1u64 << drop_bits)) != 0;
            let half = (rem & half_bit) != 0;
            let sticky = (rem & (half_bit - 1)) != 0 || tail != 0;
            sig &= keep_mask;
            if should_round_up(sign, round, lsb, half, sticky) {
                let (next, ov) = sig.overflowing_add(1u64 << drop_bits);
                if ov {
                    sig = 0x8000_0000_0000_0000;
                    exp += 1;
                } else {
                    sig = next;
                }
            }
        }

        let biased = exp + Self::BIAS;
        if biased >= 0x7FFF {
            return match round {
                FpuRound::Trunc => Self {
                    sig: u64::MAX,
                    exp: 0x7FFE,
                    sign,
                },
                FpuRound::Down if !sign => Self {
                    sig: u64::MAX,
                    exp: 0x7FFE,
                    sign: false,
                },
                FpuRound::Up if sign => Self {
                    sig: u64::MAX,
                    exp: 0x7FFE,
                    sign: true,
                },
                _ => Self {
                    sig: 0x8000_0000_0000_0000,
                    exp: 0x7FFF,
                    sign,
                },
            };
        }

        Self {
            sig,
            exp: biased as u16,
            sign,
        }
    }

    /// Compare two [`Ext80`] values, returning `(c3, c2, c0)` x87 condition code bits.
    /// - Greater: `(0, 0, 0)`
    /// - Less: `(0, 0, 1)`
    /// - Equal: `(1, 0, 0)`
    /// - Unordered (NaN): `(1, 1, 1)`
    pub fn compare(self, other: Self) -> (bool, bool, bool) {
        if self.is_nan() || other.is_nan() {
            return (true, true, true);
        }
        if self.is_zero() && other.is_zero() {
            return (true, false, false);
        }
        if self.sign != other.sign {
            return if self.sign {
                (false, false, true)
            } else {
                (false, false, false)
            };
        }
        // Same sign: compare magnitude.
        let mag_cmp = if self.is_inf() && other.is_inf() {
            core::cmp::Ordering::Equal
        } else if self.is_inf() || other.is_zero() {
            core::cmp::Ordering::Greater
        } else if other.is_inf() || self.is_zero() {
            core::cmp::Ordering::Less
        } else {
            let (ea, sa) = self.normalize_finite();
            let (eb, sb) = other.normalize_finite();
            ea.cmp(&eb).then_with(|| sa.cmp(&sb))
        };
        let ord = if self.sign {
            mag_cmp.reverse()
        } else {
            mag_cmp
        };
        match ord {
            core::cmp::Ordering::Greater => (false, false, false),
            core::cmp::Ordering::Less => (false, false, true),
            core::cmp::Ordering::Equal => (true, false, false),
        }
    }

    /// Exact 80-bit addition.
    pub fn add(self, other: Self, round: FpuRound, prec: FpuPrec) -> Self {
        if self.is_nan() || other.is_nan() {
            return propagate_nan(self, other);
        }
        if self.is_inf() || other.is_inf() {
            if self.is_inf() && other.is_inf() && self.sign != other.sign {
                return Self::INDEFINITE;
            }
            return if self.is_inf() { self } else { other };
        }
        if self.is_zero() && other.is_zero() {
            let sign = if self.sign == other.sign {
                self.sign
            } else {
                round == FpuRound::Down
            };
            return Self {
                sig: 0,
                exp: 0,
                sign,
            };
        }
        if self.is_zero() {
            return other;
        }
        if other.is_zero() {
            return self;
        }

        let (ea, sa) = self.normalize_finite();
        let (eb, sb) = other.normalize_finite();

        // Ensure `a` has the larger magnitude.
        let (sign_a, exp_a, sig_a, sign_b, exp_b, sig_b) = if ea > eb || (ea == eb && sa >= sb) {
            (self.sign, ea, sa, other.sign, eb, sb)
        } else {
            (other.sign, eb, sb, self.sign, ea, sa)
        };

        let diff = (exp_a - exp_b) as u32;
        let (b_hi, b_lo) = if diff == 0 {
            (sig_b, 0u64)
        } else if diff < 64 {
            (sig_b >> diff, sig_b << (64 - diff))
        } else if diff < 128 {
            let s = diff - 64;
            let lo = (sig_b >> s) | u64::from(s > 0 && (sig_b << (64 - s)) != 0);
            (0u64, lo)
        } else {
            (0u64, 1u64)
        };

        if sign_a == sign_b {
            let (sum_hi, carry) = sig_a.overflowing_add(b_hi);
            if carry {
                let new_hi = 0x8000_0000_0000_0000 | (sum_hi >> 1);
                let new_lo = ((sum_hi & 1) << 63) | (b_lo >> 1) | (b_lo & 1);
                Self::pack(sign_a, exp_a + 1, new_hi, new_lo, round, prec)
            } else {
                Self::pack(sign_a, exp_a, sum_hi, b_lo, round, prec)
            }
        } else {
            // Exact subtraction: a >= b in magnitude.
            let (diff_lo, borrow) = 0u64.overflowing_sub(b_lo);
            let diff_hi = sig_a.wrapping_sub(b_hi).wrapping_sub(u64::from(borrow));
            if diff_hi == 0 && diff_lo == 0 {
                return Self {
                    sig: 0,
                    exp: 0,
                    sign: round == FpuRound::Down,
                };
            }
            Self::pack(sign_a, exp_a, diff_hi, diff_lo, round, prec)
        }
    }

    /// Exact 80-bit subtraction (`self - other`).
    #[inline]
    pub fn sub(self, other: Self, round: FpuRound, prec: FpuPrec) -> Self {
        self.add(other.neg(), round, prec)
    }

    /// Exact 80-bit multiplication using 128-bit significand product.
    pub fn mul(self, other: Self, round: FpuRound, prec: FpuPrec) -> Self {
        if self.is_nan() || other.is_nan() {
            return propagate_nan(self, other);
        }
        let sign = self.sign ^ other.sign;
        if (self.is_inf() && other.is_zero()) || (self.is_zero() && other.is_inf()) {
            return Self::INDEFINITE;
        }
        if self.is_inf() || other.is_inf() {
            return Self {
                sig: 0x8000_0000_0000_0000,
                exp: 0x7FFF,
                sign,
            };
        }
        if self.is_zero() || other.is_zero() {
            return Self {
                sig: 0,
                exp: 0,
                sign,
            };
        }

        let (ea, sa) = self.normalize_finite();
        let (eb, sb) = other.normalize_finite();
        let prod = u128::from(sa) * u128::from(sb);
        let mut hi = (prod >> 64) as u64;
        let mut lo = prod as u64;
        let mut exp = ea + eb + 1;
        if (hi & 0x8000_0000_0000_0000) == 0 {
            hi = (hi << 1) | (lo >> 63);
            lo <<= 1;
            exp -= 1;
        }
        Self::pack(sign, exp, hi, lo, round, prec)
    }

    /// Exact 80-bit division (`self / other`) with exact remainder sticky bit.
    pub fn div(self, other: Self, round: FpuRound, prec: FpuPrec) -> Self {
        if self.is_nan() || other.is_nan() {
            return propagate_nan(self, other);
        }
        let sign = self.sign ^ other.sign;
        if (self.is_zero() && other.is_zero()) || (self.is_inf() && other.is_inf()) {
            return Self::INDEFINITE;
        }
        if self.is_inf() || other.is_zero() {
            return Self {
                sig: 0x8000_0000_0000_0000,
                exp: 0x7FFF,
                sign,
            };
        }
        if self.is_zero() || other.is_inf() {
            return Self {
                sig: 0,
                exp: 0,
                sign,
            };
        }

        let (ea, sa) = self.normalize_finite();
        let (eb, sb) = other.normalize_finite();
        let mut exp = ea - eb;

        // Long binary division producing 64 quotient bits + guard bit + sticky bit.
        let mut rem: u128 = u128::from(sa);
        let div: u128 = u128::from(sb);
        if rem < div {
            rem <<= 1;
            exp -= 1;
        }
        let mut q: u64 = 0;
        for bit in (0..64).rev() {
            if rem >= div {
                rem -= div;
                q |= 1u64 << bit;
            }
            rem <<= 1;
        }
        let guard = rem >= div;
        if guard {
            rem -= div;
        }
        let tail = (if guard { 0x8000_0000_0000_0000u64 } else { 0 }) | u64::from(rem != 0);
        Self::pack(sign, exp, q, tail, round, prec)
    }

    /// Exact 80-bit square root (`FSQRT`) via digit-by-digit 128-bit integer root.
    pub fn sqrt(self, round: FpuRound, prec: FpuPrec) -> Self {
        if self.is_nan() {
            return Self {
                sig: self.sig | 0x4000_0000_0000_0000,
                exp: 0x7FFF,
                sign: self.sign,
            };
        }
        if self.is_zero() {
            return self;
        }
        if self.sign {
            return Self::INDEFINITE;
        }
        if self.is_inf() {
            return Self::POS_INF;
        }

        let (mut exp, sig) = self.normalize_finite();
        // Make exponent even:
        // - even exp: sqrt((sig / 2^63) * 2^(2k)) = sqrt(sig * 2^63) / 2^63 * 2^k
        // - odd  exp: sqrt((sig / 2^63) * 2^(2k+1)) = sqrt(sig * 2^64) / 2^63 * 2^k
        let rad: u128 = if (exp & 1) != 0 {
            exp -= 1;
            u128::from(sig) << 64
        } else {
            u128::from(sig) << 63
        };
        let out_exp = exp >> 1;

        // Compute 65-bit integer square root of `rad << 2` (128-bit radicand -> 64 bits + guard).
        let mut rem: u128 = 0;
        let mut root: u128 = 0;
        // Process 64 pairs of bits from `rad`, then 1 extra pair of 0s for the guard bit.
        for i in (0..64).rev() {
            let pair = (rad >> (i * 2)) & 3;
            rem = (rem << 2) | pair;
            let cand = (root << 2) | 1;
            root <<= 1;
            if rem >= cand {
                rem -= cand;
                root |= 1;
            }
        }
        // Guard bit:
        rem <<= 2;
        let cand = (root << 2) | 1;
        let guard = rem >= cand;
        if guard {
            rem -= cand;
        }
        let q = root as u64;
        let tail = (if guard { 0x8000_0000_0000_0000u64 } else { 0 }) | u64::from(rem != 0);
        Self::pack(false, out_exp, q, tail, round, prec)
    }

    /// Round to integer value (`FRNDINT`) respecting `round`.
    pub fn round_to_int(self, round: FpuRound) -> Self {
        if self.is_nan() || self.is_inf() || self.is_zero() {
            return self;
        }
        let (exp, sig) = self.normalize_finite();
        if exp >= 63 {
            return self;
        }
        if exp < 0 {
            let half = exp == -1 && sig == 0x8000_0000_0000_0000;
            let gt_half = exp == -1 && sig > 0x8000_0000_0000_0000;
            let inc = should_round_up(
                self.sign,
                round,
                false,
                half || gt_half,
                gt_half || exp < -1,
            );
            if inc {
                return Self {
                    sig: 0x8000_0000_0000_0000,
                    exp: Self::BIAS as u16,
                    sign: self.sign,
                };
            }
            return Self {
                sig: 0,
                exp: 0,
                sign: self.sign,
            };
        }
        let frac_bits = (63 - exp) as u32;
        let mask = !((1u64 << frac_bits) - 1);
        let half_bit = 1u64 << (frac_bits - 1);
        let rem = sig & !mask;
        let mut int_sig = sig & mask;
        let lsb = (int_sig & (1u64 << frac_bits)) != 0;
        let half = (rem & half_bit) != 0;
        let sticky = (rem & (half_bit - 1)) != 0;
        let mut out_exp = exp;
        if should_round_up(self.sign, round, lsb, half, sticky) {
            let (next, ov) = int_sig.overflowing_add(1u64 << frac_bits);
            if ov {
                int_sig = 0x8000_0000_0000_0000;
                out_exp += 1;
            } else {
                int_sig = next;
            }
        }
        Self {
            sig: int_sig,
            exp: (out_exp + Self::BIAS) as u16,
            sign: self.sign,
        }
    }

    /// Scale `self` by $2^{\text{trunc}(scale)}$ (`FSCALE`).
    pub fn scale(self, scale: Self, round: FpuRound, prec: FpuPrec) -> Self {
        if self.is_nan() || scale.is_nan() {
            return propagate_nan(self, scale);
        }
        if self.is_inf() && scale.is_inf() && scale.sign {
            return Self::INDEFINITE;
        }
        if self.is_zero() && scale.is_inf() && !scale.sign {
            return Self::INDEFINITE;
        }
        if self.is_zero() || self.is_inf() || scale.is_zero() {
            return self;
        }
        if scale.is_inf() {
            return if scale.sign {
                Self {
                    sig: 0,
                    exp: 0,
                    sign: self.sign,
                }
            } else {
                Self {
                    sig: 0x8000_0000_0000_0000,
                    exp: 0x7FFF,
                    sign: self.sign,
                }
            };
        }
        let (n, overflow) = scale.to_i64(FpuRound::Trunc);
        let shift = if overflow {
            if scale.sign {
                -65536i32
            } else {
                65536i32
            }
        } else {
            n.clamp(-65536, 65536) as i32
        };
        let (exp, sig) = self.normalize_finite();
        Self::pack(self.sign, exp.saturating_add(shift), sig, 0, round, prec)
    }

    /// Extract exponent and significand (`FXTRACT`): returns `(exponent_ext80, significand_ext80)`.
    pub fn extract(self) -> (Self, Self) {
        if self.is_nan() {
            let q = Self {
                sig: self.sig | 0x4000_0000_0000_0000,
                exp: 0x7FFF,
                sign: self.sign,
            };
            return (q, q);
        }
        if self.is_zero() {
            return (Self::NEG_INF, self);
        }
        if self.is_inf() {
            return (Self::POS_INF, self);
        }
        let (exp, sig) = self.normalize_finite();
        let exp_val = Self::from_i64(i64::from(exp));
        let sig_val = Self {
            sig,
            exp: Self::BIAS as u16,
            sign: self.sign,
        };
        (exp_val, sig_val)
    }

    /// Exact 80-bit extended-precision partial remainder (`FPREM` when `ieee == false`,
    /// `FPREM1` when `ieee == true`) using iterative `u128` long division with zero `f64`
    /// precision loss across the full 64-bit significand and 15-bit exponent range.
    ///
    /// Returns `(remainder, low_3_bits_of_quotient, complete)`:
    /// - When `exp_diff >= 64`, performs an incomplete 60-bit exponent reduction (within the
    ///   80387's `32..=63` step specification while keeping the subtracted multiple a multiple of
    ///   16 so final `Q2:Q1:Q0` and `FPREM1` ties-to-even remain exact across partial iterations)
    ///   and returns `complete == false` (`C2 = 1`) unless the remainder reaches exact zero.
    /// - When `exp_diff < 64`, returns the exact final remainder, exact `|Q| & 7`, and
    ///   `complete == true` (`C2 = 0`).
    pub fn partial_rem(self, modulus: Self, ieee: bool) -> (Self, u8, bool) {
        if self.is_nan() || modulus.is_nan() {
            return (propagate_nan(self, modulus), 0, true);
        }
        if self.is_inf() || modulus.is_zero() {
            return (Self::INDEFINITE, 0, true);
        }
        if self.is_zero() || modulus.is_inf() {
            return (self, 0, true);
        }

        let (exp_a, sig_a) = self.normalize_finite();
        let (exp_b, sig_b) = modulus.normalize_finite();
        let exp_diff = exp_a - exp_b;

        if exp_diff < 0 {
            // |self| < |modulus|: truncated quotient is 0 (even).
            // For IEEE FPREM1, round up to |q| = 1 only when strictly |self| > |modulus| / 2.
            if ieee && exp_diff == -1 && sig_a > sig_b {
                let diff_sig = ((u128::from(sig_b) << 1) - u128::from(sig_a)) as u64;
                let rem = Self::pack(
                    !self.sign,
                    exp_b - 1,
                    diff_sig,
                    0,
                    FpuRound::NearestEven,
                    FpuPrec::Extended64,
                );
                return (rem, 1, true);
            }
            return (self, 0, true);
        }

        let div = u128::from(sig_b);
        if exp_diff >= 64 {
            // Incomplete 80387 partial reduction by N = 60 steps (within 32..=63).
            // Since exp_diff - 60 >= 4, the subtracted multiple of |modulus| is a multiple of 16,
            // preserving exact low-3 quotient bits and IEEE ties-to-even on the final step.
            const PARTIAL_STEPS: u32 = 60;
            let mut rem = u128::from(sig_a);
            for step in 0..=PARTIAL_STEPS {
                if rem >= div {
                    rem -= div;
                }
                if step < PARTIAL_STEPS {
                    rem <<= 1;
                }
            }
            if rem == 0 {
                return (
                    Self {
                        sig: 0,
                        exp: 0,
                        sign: self.sign,
                    },
                    0,
                    true,
                );
            }
            let partial = Self::pack(
                self.sign,
                exp_a - (PARTIAL_STEPS as i32),
                rem as u64,
                0,
                FpuRound::NearestEven,
                FpuPrec::Extended64,
            );
            return (partial, 0, false);
        }

        // Complete reduction: 0 <= exp_diff <= 63 -> exact (exp_diff + 1) binary division steps.
        let steps = exp_diff as u32;
        let mut rem = u128::from(sig_a);
        let mut q_low = 0u8;
        for step in 0..=steps {
            let bit = if rem >= div {
                rem -= div;
                1u8
            } else {
                0u8
            };
            q_low = ((q_low << 1) | bit) & 7;
            if step < steps {
                rem <<= 1;
            }
        }

        let mut res_sign = self.sign;
        if ieee && rem != 0 {
            let double_rem = rem << 1;
            if double_rem > div || (double_rem == div && (q_low & 1) != 0) {
                q_low = q_low.wrapping_add(1) & 7;
                rem = div - rem;
                res_sign = !self.sign;
            }
        }

        if rem == 0 {
            return (
                Self {
                    sig: 0,
                    exp: 0,
                    sign: self.sign,
                },
                q_low,
                true,
            );
        }

        let res = Self::pack(
            res_sign,
            exp_b,
            rem as u64,
            0,
            FpuRound::NearestEven,
            FpuPrec::Extended64,
        );
        (res, q_low, true)
    }
}

#[inline]
fn propagate_nan(a: Ext80, b: Ext80) -> Ext80 {
    let pick = if a.is_nan() && b.is_nan() {
        let pa = a.sig & 0x3FFF_FFFF_FFFF_FFFF;
        let pb = b.sig & 0x3FFF_FFFF_FFFF_FFFF;
        if pa >= pb {
            a
        } else {
            b
        }
    } else if a.is_nan() {
        a
    } else {
        b
    };
    Ext80 {
        sig: pick.sig | 0x4000_0000_0000_0000,
        exp: 0x7FFF,
        sign: pick.sign,
    }
}

#[inline(always)]
fn should_round_up(sign: bool, round: FpuRound, lsb_odd: bool, half: bool, sticky: bool) -> bool {
    match round {
        FpuRound::NearestEven => half && (sticky || lsb_odd),
        FpuRound::Down => sign && (half || sticky),
        FpuRound::Up => !sign && (half || sticky),
        FpuRound::Trunc => false,
    }
}

// ============================================================================
// Pure-Rust `#![no_std]` Deterministic IEEE 754 `f64` Math & Transcendentals
// ============================================================================

/// Pure-`core` `f64` truncation toward zero.
pub fn f64_trunc(x: f64) -> f64 {
    let bits = x.to_bits();
    let exp = ((bits >> 52) & 0x7FF) as i32 - 1023;
    if exp < 0 {
        return f64::from_bits(bits & (1u64 << 63));
    }
    if exp >= 52 {
        return x;
    }
    let mask = (1u64 << (52 - exp)) - 1;
    f64::from_bits(bits & !mask)
}

/// Pure-`core` `f64` round to nearest integer, ties to even.
pub fn f64_round_even(x: f64) -> f64 {
    let bits = x.to_bits();
    let sign = bits & (1u64 << 63);
    let abs_bits = bits & 0x7FFF_FFFF_FFFF_FFFF;
    let exp = ((abs_bits >> 52) & 0x7FF) as i32 - 1023;
    if exp >= 52 {
        return x;
    }
    if exp < -1 {
        return f64::from_bits(sign);
    }
    if exp == -1 {
        if (abs_bits & 0x000F_FFFF_FFFF_FFFF) == 0 {
            return f64::from_bits(sign);
        }
        return f64::from_bits(sign | (1023u64 << 52));
    }
    let shift = (52 - exp) as u32;
    let half = 1u64 << (shift - 1);
    let mask = (1u64 << shift) - 1;
    let frac = abs_bits & mask;
    let trunc = abs_bits & !mask;
    let round_up = if frac > half {
        true
    } else if frac < half {
        false
    } else if shift == 52 {
        true
    } else {
        (trunc & (1u64 << shift)) != 0
    };
    let rounded = if round_up {
        trunc + (1u64 << shift)
    } else {
        trunc
    };
    f64::from_bits(sign | rounded)
}

/// Evaluate a polynomial via Horner's method (`c[0] + x*(c[1] + x*(c[2] + ...))`).
#[inline]
fn eval_horner(x: f64, coeffs: &[f64]) -> f64 {
    let mut acc = 0.0;
    let mut i = coeffs.len();
    while i > 0 {
        i -= 1;
        acc = acc * x + coeffs[i];
    }
    acc
}

/// Pure-`core` deterministic `(sin(x), cos(x))` using Cody-Waite $\pi/2$ reduction
/// and degree-13/14 Taylor-minimax polynomials on $[-\pi/4, \pi/4]$.
pub fn f64_sin_cos(x: f64) -> (f64, f64) {
    if !x.is_finite() {
        return (f64::NAN, f64::NAN);
    }
    if x == 0.0 {
        return (x, 1.0);
    }

    const INV_FRAC_PI_2: f64 = core::f64::consts::FRAC_2_PI;
    // 3-part Cody-Waite split of PI/2 (exact IEEE f64 bit patterns) for high accuracy.
    const PIO2_1: f64 = f64::from_bits(0x3FF9_21FB_5440_0000);
    const PIO2_2: f64 = f64::from_bits(0x3DD0_B461_1A60_0000);
    const PIO2_3: f64 = f64::from_bits(0x3BA3_198A_2E03_7073);

    const SIN_COEFFS: [f64; 8] = [
        1.0,
        -1.0 / 6.0,
        1.0 / 120.0,
        -1.0 / 5_040.0,
        1.0 / 362_880.0,
        -1.0 / 39_916_800.0,
        1.0 / 6_227_020_800.0,
        -1.0 / 1_307_674_368_000.0,
    ];
    const COS_COEFFS: [f64; 8] = [
        1.0,
        -0.5,
        1.0 / 24.0,
        -1.0 / 720.0,
        1.0 / 40_320.0,
        -1.0 / 3_628_800.0,
        1.0 / 479_001_600.0,
        -1.0 / 87_178_291_200.0,
    ];

    let kf = f64_round_even(x * INV_FRAC_PI_2);
    let r = ((x - kf * PIO2_1) - kf * PIO2_2) - kf * PIO2_3;
    let r2 = r * r;

    let s = r * eval_horner(r2, &SIN_COEFFS);
    let c = eval_horner(r2, &COS_COEFFS);

    let q = (kf as i64).rem_euclid(4) as u8;
    match q {
        0 => (s, c),
        1 => (c, -s),
        2 => (-s, -c),
        _ => (-c, s),
    }
}

/// Pure-`core` deterministic `atan(z)` for $z \in [0, 1]$.
fn f64_atan_unit(z: f64) -> f64 {
    // Reduce to [0, tan(pi/8) = sqrt(2)-1] for rapid convergence.
    const TAN_PI_8: f64 = 0.414_213_562_373_095_03;
    let (u, offset) = if z > TAN_PI_8 {
        ((z - 1.0) / (z + 1.0), core::f64::consts::FRAC_PI_4)
    } else {
        (z, 0.0)
    };
    // Reduce once more via tan(pi/16) so |v| <= 0.1989 => v^23/23 < 1e-17.
    const TAN_PI_16: f64 = 0.198_912_367_379_658;
    let (v, extra) = if u > TAN_PI_16 {
        (
            (u - TAN_PI_8) / (1.0 + u * TAN_PI_8),
            core::f64::consts::FRAC_PI_8,
        )
    } else if u < -TAN_PI_16 {
        (
            (u + TAN_PI_8) / (1.0 - u * TAN_PI_8),
            -core::f64::consts::FRAC_PI_8,
        )
    } else {
        (u, 0.0)
    };
    const ATAN_COEFFS: [f64; 12] = [
        1.0,
        -1.0 / 3.0,
        1.0 / 5.0,
        -1.0 / 7.0,
        1.0 / 9.0,
        -1.0 / 11.0,
        1.0 / 13.0,
        -1.0 / 15.0,
        1.0 / 17.0,
        -1.0 / 19.0,
        1.0 / 21.0,
        -1.0 / 23.0,
    ];
    let poly = v * eval_horner(v * v, &ATAN_COEFFS);
    offset + extra + poly
}

/// Pure-`core` deterministic `atan2(y, x)` (`FPATAN`).
pub fn f64_atan2(y: f64, x: f64) -> f64 {
    if y.is_nan() || x.is_nan() {
        return f64::NAN;
    }
    if y == 0.0 {
        let neg_y = y.is_sign_negative();
        return if x.is_sign_negative() {
            if neg_y {
                -core::f64::consts::PI
            } else {
                core::f64::consts::PI
            }
        } else {
            y
        };
    }
    if x == 0.0 {
        return if y.is_sign_negative() {
            -core::f64::consts::FRAC_PI_2
        } else {
            core::f64::consts::FRAC_PI_2
        };
    }
    if x.is_infinite() && y.is_infinite() {
        let a = if x > 0.0 {
            core::f64::consts::FRAC_PI_4
        } else {
            3.0 * core::f64::consts::FRAC_PI_4
        };
        return if y < 0.0 { -a } else { a };
    }
    if x.is_infinite() {
        let a = if x > 0.0 { 0.0 } else { core::f64::consts::PI };
        return if y < 0.0 { -a } else { a };
    }
    if y.is_infinite() {
        return if y < 0.0 {
            -core::f64::consts::FRAC_PI_2
        } else {
            core::f64::consts::FRAC_PI_2
        };
    }

    let ay = y.abs();
    let ax = x.abs();
    let angle = if ay <= ax {
        f64_atan_unit(ay / ax)
    } else {
        core::f64::consts::FRAC_PI_2 - f64_atan_unit(ax / ay)
    };
    let res = if x < 0.0 {
        core::f64::consts::PI - angle
    } else {
        angle
    };
    if y < 0.0 {
        -res
    } else {
        res
    }
}

/// Pure-`core` deterministic `2^x - 1` (`F2XM1`, for $x \in [-1, 1]$).
pub fn f64_exp2m1(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    if x == 0.0 {
        return x;
    }
    const EXP_COEFFS: [f64; 16] = [
        1.0,
        1.0 / 2.0,
        1.0 / 6.0,
        1.0 / 24.0,
        1.0 / 120.0,
        1.0 / 720.0,
        1.0 / 5_040.0,
        1.0 / 40_320.0,
        1.0 / 362_880.0,
        1.0 / 3_628_800.0,
        1.0 / 39_916_800.0,
        1.0 / 479_001_600.0,
        1.0 / 6_227_020_800.0,
        1.0 / 87_178_291_200.0,
        1.0 / 1_307_674_368_000.0,
        1.0 / 20_922_789_888_000.0,
    ];
    let u = x * core::f64::consts::LN_2;
    u * eval_horner(u, &EXP_COEFFS)
}

/// Pure-`core` deterministic `log2(x)` (`FYL2X`).
pub fn f64_log2(x: f64) -> f64 {
    if x.is_nan() || x < 0.0 {
        return f64::NAN;
    }
    if x == 0.0 {
        return f64::NEG_INFINITY;
    }
    if x.is_infinite() {
        return f64::INFINITY;
    }
    let mut bits = x.to_bits();
    let mut exp = ((bits >> 52) & 0x7FF) as i32 - 1023;
    if exp == -1023 {
        // Subnormal: scale by 2^54.
        let scaled = x * f64::from_bits((1023 + 54u64) << 52);
        bits = scaled.to_bits();
        exp = ((bits >> 52) & 0x7FF) as i32 - 1023 - 54;
    }
    let mut m = f64::from_bits((bits & 0x000F_FFFF_FFFF_FFFF) | (1023u64 << 52));
    // Rebalance m into [sqrt(0.5), sqrt(2)] so |t| <= 0.171573.
    if m > core::f64::consts::SQRT_2 {
        m *= 0.5;
        exp += 1;
    }
    const LOG_COEFFS: [f64; 9] = [
        1.0,
        1.0 / 3.0,
        1.0 / 5.0,
        1.0 / 7.0,
        1.0 / 9.0,
        1.0 / 11.0,
        1.0 / 13.0,
        1.0 / 15.0,
        1.0 / 17.0,
    ];
    let t = (m - 1.0) / (m + 1.0);
    let ln_m = 2.0 * t * eval_horner(t * t, &LOG_COEFFS);
    f64::from(exp) + ln_m * core::f64::consts::LOG2_E
}

/// Pure-`core` deterministic `log2(1 + x)` (`FYL2XP1`) without cancellation near `x == 0`.
pub fn f64_log2p1(x: f64) -> f64 {
    if x.is_nan() || x < -1.0 {
        return f64::NAN;
    }
    if x == -1.0 {
        return f64::NEG_INFINITY;
    }
    if x.abs() < 0.25 {
        const LOG_COEFFS: [f64; 8] = [
            1.0,
            1.0 / 3.0,
            1.0 / 5.0,
            1.0 / 7.0,
            1.0 / 9.0,
            1.0 / 11.0,
            1.0 / 13.0,
            1.0 / 15.0,
        ];
        let t = x / (2.0 + x);
        let ln_1px = 2.0 * t * eval_horner(t * t, &LOG_COEFFS);
        ln_1px * core::f64::consts::LOG2_E
    } else {
        f64_log2(1.0 + x)
    }
}
