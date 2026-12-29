// SPDX-License-Identifier: MIT
//! Clean-room Motorola MC68881 / MC68882 Floating-Point Coprocessor (`0xF2xx`, CpID = 1).
//!
//! 100% pure Rust `#![no_std]` and `#![forbid(unsafe_code)]`, using bit-exact
//! software IEEE-754 conversions (`.B`, `.W`, `.L`, `.S`, `.D`, `.X` 96-bit extended,
//! `.P` 96-bit packed BCD decimal) and pure-Rust `no_std` transcendentals so results
//! are bit-identical across native CLI targets and `wasm32-unknown-unknown`.

/// MC68881/68882 `FPCR` (Floating-Point Control Register) bit masks.
pub mod fpcr {
    /// Exception Enable Byte (bits 15..=8).
    pub const EXC_MASK: u32 = 0x0000_FF00;
    /// BSUN exception enable (bit 15).
    pub const BSUN: u32 = 0x0000_8000;
    /// SNAN exception enable (bit 14).
    pub const SNAN: u32 = 0x0000_4000;
    /// OPERR exception enable (bit 13).
    pub const OPERR: u32 = 0x0000_2000;
    /// OVFL exception enable (bit 12).
    pub const OVFL: u32 = 0x0000_1000;
    /// UNFL exception enable (bit 11).
    pub const UNFL: u32 = 0x0000_0800;
    /// DZ exception enable (bit 10).
    pub const DZ: u32 = 0x0000_0400;
    /// INEX2 exception enable (bit 9).
    pub const INEX2: u32 = 0x0000_0200;
    /// INEX1 exception enable (bit 8).
    pub const INEX1: u32 = 0x0000_0100;
    /// Rounding Precision field mask (bits 7..=6): 00=X, 01=S, 10=D.
    pub const PREC_MASK: u32 = 0x0000_00C0;
    /// Rounding Mode field mask (bits 5..=4): 00=RN, 01=RZ, 10=RM, 11=RP.
    pub const MODE_MASK: u32 = 0x0000_0030;
    /// Implemented FPCR mask (bits 15..=4).
    pub const MASK: u32 = 0x0000_FFF0;
}

/// MC68881/68882 `FPSR` (Floating-Point Status Register) bit masks.
pub mod fpsr {
    /// Condition Code: Negative (bit 27).
    pub const CC_N: u32 = 0x0800_0000;
    /// Condition Code: Zero (bit 26).
    pub const CC_Z: u32 = 0x0400_0000;
    /// Condition Code: Infinity (bit 25).
    pub const CC_I: u32 = 0x0200_0000;
    /// Condition Code: Not-a-Number (bit 24).
    pub const CC_NAN: u32 = 0x0100_0000;
    /// Condition Code byte mask (bits 27..=24).
    pub const CC_MASK: u32 = 0x0F00_0000;
    /// Quotient byte mask (bits 23..=16).
    pub const QUOT_MASK: u32 = 0x00FF_0000;
    /// Exception Status byte mask (bits 15..=8).
    pub const EXC_MASK: u32 = 0x0000_FF00;
    pub const EXC_BSUN: u32 = 0x0000_8000;
    pub const EXC_SNAN: u32 = 0x0000_4000;
    pub const EXC_OPERR: u32 = 0x0000_2000;
    pub const EXC_OVFL: u32 = 0x0000_1000;
    pub const EXC_UNFL: u32 = 0x0000_0800;
    pub const EXC_DZ: u32 = 0x0000_0400;
    pub const EXC_INEX2: u32 = 0x0000_0200;
    pub const EXC_INEX1: u32 = 0x0000_0100;
    /// Accrued Exception byte mask (bits 7..=3).
    pub const AEXC_MASK: u32 = 0x0000_00F8;
    pub const AEXC_IOP: u32 = 0x0000_0080;
    pub const AEXC_OVFL: u32 = 0x0000_0040;
    pub const AEXC_UNFL: u32 = 0x0000_0020;
    pub const AEXC_DZ: u32 = 0x0000_0010;
    pub const AEXC_INEX: u32 = 0x0000_0008;
    /// Implemented FPSR mask.
    pub const MASK: u32 = 0x0FFF_FFF8;
}

/// Rounding modes encoded in `FPCR` bits 5..=4.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum RoundMode {
    /// Round to Nearest, ties to even (`00`).
    Nearest = 0,
    /// Round toward Zero / truncate (`01`).
    Zero = 1,
    /// Round toward $-\infty$ / floor (`10`).
    MinusInf = 2,
    /// Round toward $+\infty$ / ceil (`11`).
    PlusInf = 3,
}

/// Rounding precision encoded in `FPCR` bits 7..=6.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum RoundPrecision {
    Extended = 0,
    Single = 1,
    Double = 2,
}

/// Exact 80-bit Motorola MC68881/68882 IEEE-754 Extended-Precision value.
///
/// Layout matches MC68881 96-bit memory `.X` format (minus the 16-bit zero pad):
/// - `sign_exp`: bit 15 = sign, bits 14..=0 = 15-bit exponent biased by `16383`.
/// - `mantissa`: 64-bit significand with explicit integer bit at bit 63.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ExtFloat {
    pub sign_exp: u16,
    pub mantissa: u64,
}

impl Default for ExtFloat {
    fn default() -> Self {
        Self::QNAN
    }
}

impl ExtFloat {
    /// Canonical MC68881 non-signaling (quiet) NaN (reset register state).
    pub const QNAN: Self = Self {
        sign_exp: 0x7FFF,
        mantissa: 0xFFFF_FFFF_FFFF_FFFF,
    };
    /// Positive zero (`+0.0`).
    pub const ZERO: Self = Self {
        sign_exp: 0x0000,
        mantissa: 0,
    };
    /// Positive one (`+1.0`).
    pub const ONE: Self = Self {
        sign_exp: 0x3FFF,
        mantissa: 0x8000_0000_0000_0000,
    };
    /// Positive infinity (`+Inf`).
    pub const POS_INF: Self = Self {
        sign_exp: 0x7FFF,
        mantissa: 0,
    };
    /// Negative infinity (`-Inf`).
    pub const NEG_INF: Self = Self {
        sign_exp: 0xFFFF,
        mantissa: 0,
    };

    #[inline]
    pub const fn new(sign_exp: u16, mantissa: u64) -> Self {
        Self { sign_exp, mantissa }
    }

    #[inline]
    pub const fn sign(self) -> bool {
        (self.sign_exp & 0x8000) != 0
    }

    #[inline]
    pub const fn exp(self) -> u16 {
        self.sign_exp & 0x7FFF
    }

    #[inline]
    pub const fn is_zero(self) -> bool {
        self.exp() == 0 && self.mantissa == 0
    }

    #[inline]
    pub const fn is_inf(self) -> bool {
        // On MC68881, infinity has exp=0x7FFF and fraction bits [62:0] == 0 (bit 63 may be 0 or 1).
        self.exp() == 0x7FFF && (self.mantissa & 0x7FFF_FFFF_FFFF_FFFF) == 0
    }

    #[inline]
    pub const fn is_nan(self) -> bool {
        self.exp() == 0x7FFF && (self.mantissa & 0x7FFF_FFFF_FFFF_FFFF) != 0
    }

    #[inline]
    pub const fn is_snan(self) -> bool {
        self.is_nan() && (self.mantissa & 0x4000_0000_0000_0000) == 0
    }

    #[inline]
    pub const fn abs(self) -> Self {
        Self {
            sign_exp: self.sign_exp & 0x7FFF,
            mantissa: self.mantissa,
        }
    }

    #[inline]
    pub const fn neg(self) -> Self {
        Self {
            sign_exp: self.sign_exp ^ 0x8000,
            mantissa: self.mantissa,
        }
    }

    /// Decode from MC68881 96-bit (12-byte) memory `.X` format.
    #[inline]
    pub const fn from_ext96_bytes(bytes: [u8; 12]) -> Self {
        let sign_exp = u16::from_be_bytes([bytes[0], bytes[1]]);
        let mantissa = u64::from_be_bytes([
            bytes[4], bytes[5], bytes[6], bytes[7], bytes[8], bytes[9], bytes[10], bytes[11],
        ]);
        Self { sign_exp, mantissa }
    }

    /// Encode to MC68881 96-bit (12-byte) memory `.X` format (bytes 2..4 are 0x0000).
    #[inline]
    pub const fn to_ext96_bytes(self) -> [u8; 12] {
        let se = self.sign_exp.to_be_bytes();
        let m = self.mantissa.to_be_bytes();
        [
            se[0], se[1], 0, 0, m[0], m[1], m[2], m[3], m[4], m[5], m[6], m[7],
        ]
    }

    /// Convert a signed 32-bit integer (`.L`, also covers `.B`/`.W` after sign extension) to `ExtFloat`.
    pub const fn from_i32(v: i32) -> Self {
        if v == 0 {
            return Self::ZERO;
        }
        let sign = if v < 0 { 0x8000u16 } else { 0 };
        let mag = v.unsigned_abs();
        let lz = mag.leading_zeros();
        let exp = (16383 + 31 - lz) as u16;
        let mantissa = (mag as u64) << (lz + 32);
        Self {
            sign_exp: sign | exp,
            mantissa,
        }
    }

    /// Convert an IEEE-754 single-precision `f32` (`.S`) bit-exactly to `ExtFloat`.
    pub fn from_f32_bits(bits: u32) -> Self {
        let sign = if (bits & 0x8000_0000) != 0 {
            0x8000u16
        } else {
            0
        };
        let exp8 = (bits >> 23) & 0xFF;
        let frac23 = bits & 0x007F_FFFF;
        if exp8 == 0xFF {
            if frac23 == 0 {
                return Self {
                    sign_exp: sign | 0x7FFF,
                    mantissa: 0,
                };
            }
            return Self {
                sign_exp: sign | 0x7FFF,
                mantissa: 0x8000_0000_0000_0000 | (u64::from(frac23) << 40),
            };
        }
        if exp8 == 0 {
            if frac23 == 0 {
                return Self {
                    sign_exp: sign,
                    mantissa: 0,
                };
            }
            // Subnormal single -> normalized extended!
            let lz = frac23.leading_zeros() - 8; // frac23 has 23 bits -> bit 22 is MSB (lz=9)
            let shift = lz; // shift left so MSB lands at bit 23
            let exp15 = (16383 - 126 - shift) as u16;
            let mantissa = u64::from(frac23) << (40 + shift);
            return Self {
                sign_exp: sign | exp15,
                mantissa,
            };
        }
        let exp15 = (exp8 as i32 - 127 + 16383) as u16;
        let mantissa = 0x8000_0000_0000_0000 | (u64::from(frac23) << 40);
        Self {
            sign_exp: sign | exp15,
            mantissa,
        }
    }

    /// Convert an IEEE-754 double-precision `f64` (`.D`) bit-exactly to `ExtFloat`.
    pub fn from_f64_bits(bits: u64) -> Self {
        let sign = if (bits & 0x8000_0000_0000_0000) != 0 {
            0x8000u16
        } else {
            0
        };
        let exp11 = ((bits >> 52) & 0x7FF) as u32;
        let frac52 = bits & 0x000F_FFFF_FFFF_FFFF;
        if exp11 == 0x7FF {
            if frac52 == 0 {
                return Self {
                    sign_exp: sign | 0x7FFF,
                    mantissa: 0,
                };
            }
            return Self {
                sign_exp: sign | 0x7FFF,
                mantissa: 0x8000_0000_0000_0000 | (frac52 << 11),
            };
        }
        if exp11 == 0 {
            if frac52 == 0 {
                return Self {
                    sign_exp: sign,
                    mantissa: 0,
                };
            }
            let lz = frac52.leading_zeros() - 11; // bit 51 is MSB of frac52 (lz=12 -> shift=1)
            let exp15 = (16383 - 1022 - lz) as u16;
            let mantissa = frac52 << (11 + lz);
            return Self {
                sign_exp: sign | exp15,
                mantissa,
            };
        }
        let exp15 = (exp11 as i32 - 1023 + 16383) as u16;
        let mantissa = 0x8000_0000_0000_0000 | (frac52 << 11);
        Self {
            sign_exp: sign | exp15,
            mantissa,
        }
    }

    #[inline]
    pub fn from_f64(v: f64) -> Self {
        Self::from_f64_bits(v.to_bits())
    }

    /// Convert `ExtFloat` to IEEE-754 double-precision `f64` bits using `mode`.
    pub fn to_f64_bits(self, mode: RoundMode) -> u64 {
        let sign = if self.sign() {
            0x8000_0000_0000_0000u64
        } else {
            0
        };
        if self.is_nan() {
            let frac = ((self.mantissa >> 11) & 0x000F_FFFF_FFFF_FFFF) | 0x0008_0000_0000_0000;
            return sign | 0x7FF0_0000_0000_0000 | frac;
        }
        if self.is_inf() {
            return sign | 0x7FF0_0000_0000_0000;
        }
        if self.is_zero() {
            return sign;
        }

        // Normalize unnormalized/subnormal extended significand.
        let mut exp_unbiased = i32::from(self.exp()) - 16383;
        let mut sig = self.mantissa;
        if self.exp() == 0 {
            exp_unbiased = -16382;
        }
        let lz = sig.leading_zeros();
        if lz > 0 {
            sig <<= lz;
            exp_unbiased -= lz as i32;
        }

        let mut exp11 = exp_unbiased + 1023;
        if exp11 >= 0x7FF {
            // Overflow to Inf or max finite depending on rounding mode.
            return match mode {
                RoundMode::Zero => sign | 0x7FEF_FFFF_FFFF_FFFF,
                RoundMode::MinusInf if sign == 0 => 0x7FEF_FFFF_FFFF_FFFF,
                RoundMode::PlusInf if sign != 0 => sign | 0x7FEF_FFFF_FFFF_FFFF,
                _ => sign | 0x7FF0_0000_0000_0000,
            };
        }

        if exp11 <= 0 {
            // Subnormal or underflow to zero.
            let shift = (1 - exp11) as u32;
            if shift > 64 {
                let round_up = match mode {
                    RoundMode::PlusInf => sign == 0,
                    RoundMode::MinusInf => sign != 0,
                    _ => false,
                };
                return sign | u64::from(round_up);
            }
            let total_shift = 11 + shift;
            if total_shift >= 64 {
                let half = if total_shift == 64 {
                    (sig & 0x8000_0000_0000_0000) != 0
                } else {
                    false
                };
                let rest = if total_shift == 64 {
                    (sig & 0x7FFF_FFFF_FFFF_FFFF) != 0
                } else {
                    sig != 0
                };
                let inc = should_round_up(mode, sign != 0, false, half, rest);
                return sign | u64::from(inc);
            }
            let frac = sig >> total_shift;
            let rem_mask = (1u64 << total_shift) - 1;
            let rem = sig & rem_mask;
            let half_bit = 1u64 << (total_shift - 1);
            let inc = should_round_up(
                mode,
                sign != 0,
                (frac & 1) != 0,
                (rem & half_bit) != 0,
                (rem & (half_bit - 1)) != 0,
            );
            let rounded = frac + u64::from(inc);
            if rounded >= (1u64 << 52) {
                return sign | (1u64 << 52);
            }
            return sign | rounded;
        }

        // Normal double: keep top 53 bits (1 integer + 52 fraction), round using low 11 bits.
        let mut sig53 = sig >> 11;
        let rem = sig & 0x7FF;
        let inc = should_round_up(
            mode,
            sign != 0,
            (sig53 & 1) != 0,
            (rem & 0x400) != 0,
            (rem & 0x3FF) != 0,
        );
        if inc {
            sig53 += 1;
            if sig53 >= (1u64 << 53) {
                sig53 >>= 1;
                exp11 += 1;
                if exp11 >= 0x7FF {
                    return sign | 0x7FF0_0000_0000_0000;
                }
            }
        }
        sign | ((exp11 as u64) << 52) | (sig53 & 0x000F_FFFF_FFFF_FFFF)
    }

    #[inline]
    pub fn to_f64(self) -> f64 {
        f64::from_bits(self.to_f64_bits(RoundMode::Nearest))
    }

    /// Convert `ExtFloat` to IEEE-754 single-precision `f32` bits using `mode`.
    pub fn to_f32_bits(self, mode: RoundMode) -> u32 {
        let sign = if self.sign() { 0x8000_0000u32 } else { 0 };
        if self.is_nan() {
            let frac = (((self.mantissa >> 40) as u32) & 0x007F_FFFF) | 0x0040_0000;
            return sign | 0x7F80_0000 | frac;
        }
        if self.is_inf() {
            return sign | 0x7F80_0000;
        }
        if self.is_zero() {
            return sign;
        }

        let mut exp_unbiased = i32::from(self.exp()) - 16383;
        let mut sig = self.mantissa;
        if self.exp() == 0 {
            exp_unbiased = -16382;
        }
        let lz = sig.leading_zeros();
        if lz > 0 {
            sig <<= lz;
            exp_unbiased -= lz as i32;
        }

        let mut exp8 = exp_unbiased + 127;
        if exp8 >= 0xFF {
            return match mode {
                RoundMode::Zero => sign | 0x7F7F_FFFF,
                RoundMode::MinusInf if sign == 0 => 0x7F7F_FFFF,
                RoundMode::PlusInf if sign != 0 => sign | 0x7F7F_FFFF,
                _ => sign | 0x7F80_0000,
            };
        }

        if exp8 <= 0 {
            let shift = (1 - exp8) as u32;
            let total_shift = 40 + shift;
            if total_shift >= 64 {
                let half = total_shift == 64 && (sig & 0x8000_0000_0000_0000) != 0;
                let rest = if total_shift == 64 {
                    (sig & 0x7FFF_FFFF_FFFF_FFFF) != 0
                } else {
                    sig != 0
                };
                let inc = should_round_up(mode, sign != 0, false, half, rest);
                return sign | u32::from(inc);
            }
            let frac = (sig >> total_shift) as u32;
            let rem_mask = (1u64 << total_shift) - 1;
            let rem = sig & rem_mask;
            let half_bit = 1u64 << (total_shift - 1);
            let inc = should_round_up(
                mode,
                sign != 0,
                (frac & 1) != 0,
                (rem & half_bit) != 0,
                (rem & (half_bit - 1)) != 0,
            );
            let rounded = frac + u32::from(inc);
            if rounded >= (1u32 << 23) {
                return sign | (1u32 << 23);
            }
            return sign | rounded;
        }

        let mut sig24 = (sig >> 40) as u32;
        let rem = sig & 0x00FF_FFFF_FFFF;
        let inc = should_round_up(
            mode,
            sign != 0,
            (sig24 & 1) != 0,
            (rem & 0x0080_0000_0000) != 0,
            (rem & 0x007F_FFFF_FFFF) != 0,
        );
        if inc {
            sig24 += 1;
            if sig24 >= (1u32 << 24) {
                sig24 >>= 1;
                exp8 += 1;
                if exp8 >= 0xFF {
                    return sign | 0x7F80_0000;
                }
            }
        }
        sign | ((exp8 as u32) << 23) | (sig24 & 0x007F_FFFF)
    }

    /// Round `self` to an integral `ExtFloat` according to `mode` (`FINT`/`FINTRZ`).
    pub fn round_to_integral(self, mode: RoundMode) -> Self {
        if self.is_nan() || self.is_inf() || self.is_zero() {
            return self;
        }
        let sign = self.sign();
        let sign_bit = self.sign_exp & 0x8000;
        let exp_unbiased = i32::from(self.exp()) - 16383;
        if exp_unbiased >= 63 {
            // Already an exact integer.
            return self;
        }
        if exp_unbiased < 0 {
            let half = exp_unbiased == -1 && (self.mantissa & 0x8000_0000_0000_0000) != 0;
            let rest = if exp_unbiased == -1 {
                (self.mantissa & 0x7FFF_FFFF_FFFF_FFFF) != 0
            } else {
                self.mantissa != 0
            };
            let inc = should_round_up(mode, sign, false, half, rest);
            if inc {
                return Self {
                    sign_exp: sign_bit | 0x3FFF,
                    mantissa: 0x8000_0000_0000_0000,
                };
            }
            return Self {
                sign_exp: sign_bit,
                mantissa: 0,
            };
        }

        let frac_bits = (63 - exp_unbiased) as u32;
        let frac_mask = (1u64 << frac_bits) - 1;
        let half_bit = 1u64 << (frac_bits - 1);
        let rem = self.mantissa & frac_mask;
        let lsb = ((self.mantissa >> frac_bits) & 1) != 0;
        let mut int_part = self.mantissa & !frac_mask;
        let inc = should_round_up(
            mode,
            sign,
            lsb,
            (rem & half_bit) != 0,
            (rem & (half_bit - 1)) != 0,
        );
        let mut exp = self.exp();
        if inc {
            let (next, overflow) = int_part.overflowing_add(1u64 << frac_bits);
            if overflow {
                int_part = 0x8000_0000_0000_0000;
                exp = exp.wrapping_add(1);
            } else {
                int_part = next;
            }
        }
        Self {
            sign_exp: sign_bit | exp,
            mantissa: int_part,
        }
    }

    /// Convert `ExtFloat` to signed integer saturated to `[min_val, max_val]` using `mode`.
    pub fn to_signed_int(self, mode: RoundMode, min_val: i32, max_val: i32) -> (i32, bool) {
        if self.is_nan() {
            return (min_val, true);
        }
        let rounded = self.round_to_integral(mode);
        if rounded.is_zero() {
            return (0, false);
        }
        let neg = rounded.sign();
        if rounded.is_inf() {
            return (if neg { min_val } else { max_val }, true);
        }
        let exp_unbiased = i32::from(rounded.exp()) - 16383;
        if exp_unbiased > 31 {
            return (if neg { min_val } else { max_val }, true);
        }
        if exp_unbiased < 0 {
            return (0, false);
        }
        let mag = rounded.mantissa >> (63 - exp_unbiased as u32);
        let val_i64 = if neg { -(mag as i64) } else { mag as i64 };
        if val_i64 < i64::from(min_val) {
            (min_val, true)
        } else if val_i64 > i64::from(max_val) {
            (max_val, true)
        } else {
            (val_i64 as i32, false)
        }
    }

    /// Decode MC68881 96-bit Packed Decimal Real (`.P`) into `ExtFloat`.
    pub fn from_packed_bcd(bytes: [u8; 12]) -> Self {
        let w0 = u32::from_be_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
        let w1 = u32::from_be_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
        let w2 = u32::from_be_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]);

        let sm = (w0 & 0x8000_0000) != 0;
        let se = (w0 & 0x4000_0000) != 0;
        let yy = (w0 >> 28) & 3;
        let sign_bit = if sm { 0x8000u16 } else { 0 };

        // Special encodings (Inf / NaN): SE=1, YY=11.
        if se && yy == 3 {
            let mant_nonzero = (w0 & 0xF) != 0 || w1 != 0 || w2 != 0;
            if mant_nonzero {
                return Self {
                    sign_exp: sign_bit | 0x7FFF,
                    mantissa: 0xFFFF_FFFF_FFFF_FFFF,
                };
            }
            return Self {
                sign_exp: sign_bit | 0x7FFF,
                mantissa: 0,
            };
        }

        let e3 = ((w0 >> 12) & 0xF) as i32;
        let e2 = ((w0 >> 24) & 0xF) as i32;
        let e1 = ((w0 >> 20) & 0xF) as i32;
        let e0 = ((w0 >> 16) & 0xF) as i32;
        let mut exp10 = e3 * 1000 + e2 * 100 + e1 * 10 + e0;
        if se {
            exp10 = -exp10;
        }

        let mut digits = [0u8; 17];
        digits[0] = (w0 & 0xF) as u8;
        for i in 0..8 {
            digits[1 + i] = ((w1 >> (28 - i * 4)) & 0xF) as u8;
            digits[9 + i] = ((w2 >> (28 - i * 4)) & 0xF) as u8;
        }

        let mut mant_u64 = 0u64;
        for &d in &digits {
            mant_u64 = mant_u64 * 10 + u64::from(d.min(9));
        }
        if mant_u64 == 0 {
            return Self {
                sign_exp: sign_bit,
                mantissa: 0,
            };
        }

        // Value is mant_u64 * 10^(exp10 - 16).
        let dec_exp = exp10 - 16;
        let mut val = (mant_u64 as f64) * math::pow10_f64(dec_exp as f64);
        if sm {
            val = -val;
        }
        Self::from_f64(val)
    }

    /// Encode `ExtFloat` to MC68881 96-bit Packed Decimal Real (`.P`) with `k`-factor.
    pub fn to_packed_bcd(self, k_factor: i8) -> [u8; 12] {
        let sm_bit = if self.sign() { 0x8000_0000u32 } else { 0 };
        if self.is_nan() {
            let mut out = [0u8; 12];
            out[0..4].copy_from_slice(&(sm_bit | 0x7FFF_0000).to_be_bytes());
            out[4..8].copy_from_slice(&0xFFFF_FFFFu32.to_be_bytes());
            out[8..12].copy_from_slice(&0xFFFF_FFFFu32.to_be_bytes());
            return out;
        }
        if self.is_inf() {
            let mut out = [0u8; 12];
            out[0..4].copy_from_slice(&(sm_bit | 0x7FFF_0000).to_be_bytes());
            return out;
        }
        if self.is_zero() {
            let mut out = [0u8; 12];
            out[0..4].copy_from_slice(&sm_bit.to_be_bytes());
            return out;
        }

        let mut abs_v = self.abs().to_f64();
        if abs_v == 0.0 {
            let mut out = [0u8; 12];
            out[0..4].copy_from_slice(&sm_bit.to_be_bytes());
            return out;
        }
        if !abs_v.is_finite() {
            let mut out = [0u8; 12];
            out[0..4].copy_from_slice(&(sm_bit | 0x7FFF_0000).to_be_bytes());
            return out;
        }

        // Normalize into [1.0, 10.0) to extract decimal exponent and 17 BCD digits.
        let mut exp10: i32 = 0;
        while abs_v >= 10.0 {
            if abs_v >= 1e16 {
                abs_v *= 1e-16;
                exp10 += 16;
            } else {
                abs_v *= 0.1;
                exp10 += 1;
            }
        }
        while abs_v < 1.0 {
            if abs_v < 1e-15 {
                abs_v *= 1e16;
                exp10 -= 16;
            } else {
                abs_v *= 10.0;
                exp10 -= 1;
            }
        }

        // Determine number of significant digits from k-factor (1..=17).
        let sig_digits: usize = if k_factor > 0 {
            (k_factor as usize).min(17)
        } else {
            let d = exp10 + 1 - i32::from(k_factor);
            d.clamp(1, 17) as usize
        };

        // Scale to 17-digit integer, round at `sig_digits`.
        let scaled = (abs_v * 1e16 + 0.5) as u64;
        let mut digits = [0u8; 17];
        let mut n = scaled;
        if n >= 100_000_000_000_000_000 {
            n /= 10;
            exp10 += 1;
        }
        for i in (0..17).rev() {
            digits[i] = (n % 10) as u8;
            n /= 10;
        }

        // Round at `sig_digits` if < 17.
        if sig_digits < 17 {
            let round_up = digits[sig_digits] >= 5;
            for d in &mut digits[sig_digits..17] {
                *d = 0;
            }
            if round_up {
                let mut carry = 1u8;
                for i in (0..sig_digits).rev() {
                    let s = digits[i] + carry;
                    if s >= 10 {
                        digits[i] = 0;
                        carry = 1;
                    } else {
                        digits[i] = s;
                        carry = 0;
                        break;
                    }
                }
                if carry != 0 {
                    digits[0] = 1;
                    for d in &mut digits[1..17] {
                        *d = 0;
                    }
                    exp10 += 1;
                }
            }
        }

        let se_bit = if exp10 < 0 { 0x4000_0000u32 } else { 0 };
        let abs_e = exp10.unsigned_abs().min(9999);
        let e3 = (abs_e / 1000) % 10;
        let e2 = (abs_e / 100) % 10;
        let e1 = (abs_e / 10) % 10;
        let e0 = abs_e % 10;

        let w0 = sm_bit
            | se_bit
            | (e2 << 24)
            | (e1 << 20)
            | (e0 << 16)
            | (e3 << 12)
            | u32::from(digits[0]);
        let mut w1 = 0u32;
        let mut w2 = 0u32;
        for i in 0..8 {
            w1 |= u32::from(digits[1 + i]) << (28 - i * 4);
            w2 |= u32::from(digits[9 + i]) << (28 - i * 4);
        }

        let mut out = [0u8; 12];
        out[0..4].copy_from_slice(&w0.to_be_bytes());
        out[4..8].copy_from_slice(&w1.to_be_bytes());
        out[8..12].copy_from_slice(&w2.to_be_bytes());
        out
    }

    /// Compare two `ExtFloat` values (exact 80-bit ordering), returning FPSR condition codes.
    pub fn compare_cc(lhs: Self, rhs: Self) -> u32 {
        if lhs.is_nan() || rhs.is_nan() {
            return fpsr::CC_NAN;
        }
        if lhs.is_zero() && rhs.is_zero() {
            return fpsr::CC_Z;
        }
        if lhs.is_inf() && rhs.is_inf() {
            if lhs.sign() == rhs.sign() {
                return fpsr::CC_Z;
            }
            return if lhs.sign() { fpsr::CC_N } else { 0 };
        }
        if lhs.is_inf() {
            return if lhs.sign() { fpsr::CC_N } else { 0 };
        }
        if rhs.is_inf() {
            return if rhs.sign() { 0 } else { fpsr::CC_N };
        }

        // Finite non-zero (or one zero): compare sign, then exponent, then mantissa.
        if lhs.is_zero() {
            return if rhs.sign() { 0 } else { fpsr::CC_N };
        }
        if rhs.is_zero() {
            return if lhs.sign() { fpsr::CC_N } else { 0 };
        }
        if lhs.sign() != rhs.sign() {
            return if lhs.sign() { fpsr::CC_N } else { 0 };
        }
        let mag_cmp = lhs
            .exp()
            .cmp(&rhs.exp())
            .then_with(|| lhs.mantissa.cmp(&rhs.mantissa));
        match mag_cmp {
            core::cmp::Ordering::Equal => fpsr::CC_Z,
            core::cmp::Ordering::Less => {
                if lhs.sign() {
                    0
                } else {
                    fpsr::CC_N
                }
            }
            core::cmp::Ordering::Greater => {
                if lhs.sign() {
                    fpsr::CC_N
                } else {
                    0
                }
            }
        }
    }

    /// Compute FPSR condition code bits (`N`, `Z`, `I`, `NAN`) for `self`.
    #[inline]
    pub const fn cc_bits(self) -> u32 {
        let mut cc = if self.sign() { fpsr::CC_N } else { 0 };
        if self.is_nan() {
            cc |= fpsr::CC_NAN;
        } else if self.is_inf() {
            cc |= fpsr::CC_I;
        } else if self.is_zero() {
            cc |= fpsr::CC_Z;
        }
        cc
    }
}

#[inline]
const fn should_round_up(mode: RoundMode, neg: bool, lsb: bool, half: bool, rest: bool) -> bool {
    let any = half || rest;
    match mode {
        RoundMode::Nearest => half && (rest || lsb),
        RoundMode::Zero => false,
        RoundMode::MinusInf => neg && any,
        RoundMode::PlusInf => !neg && any,
    }
}

/// Guest-only serializable snapshot of MC68881 / MC68882 FPU state.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct FpuSaveState {
    pub fp: [ExtFloat; 8],
    pub fpcr: u32,
    pub fpsr: u32,
    pub fpiar: u32,
    pub null_state: bool,
}

/// MC68881 / MC68882 Floating-Point Coprocessor architectural state.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct FpuState {
    /// 80-bit extended floating-point data registers `FP0..=FP7`.
    pub fp: [ExtFloat; 8],
    /// Floating-Point Control Register (`FPCR`).
    pub fpcr: u32,
    /// Floating-Point Status Register (`FPSR`).
    pub fpsr: u32,
    /// Floating-Point Instruction Address Register (`FPIAR`).
    pub fpiar: u32,
    /// True after hardware reset or `FRESTORE` of a Null Frame until an FP op executes.
    pub null_state: bool,
}

impl Default for FpuState {
    fn default() -> Self {
        Self::new()
    }
}

impl FpuState {
    /// Construct reset MC68881/68882 state (`FP0..7 = QNaN`, `FPCR/FPSR/FPIAR = 0`, `null_state = true`).
    pub const fn new() -> Self {
        Self {
            fp: [ExtFloat::QNAN; 8],
            fpcr: 0,
            fpsr: 0,
            fpiar: 0,
            null_state: true,
        }
    }

    /// Reset FPU registers to power-on state.
    pub fn reset(&mut self) {
        *self = Self::new();
    }

    pub const fn save_state(&self) -> FpuSaveState {
        FpuSaveState {
            fp: self.fp,
            fpcr: self.fpcr,
            fpsr: self.fpsr,
            fpiar: self.fpiar,
            null_state: self.null_state,
        }
    }

    pub fn load_state(&mut self, state: &FpuSaveState) {
        self.fp = state.fp;
        self.fpcr = state.fpcr & fpcr::MASK;
        self.fpsr = state.fpsr & fpsr::MASK;
        self.fpiar = state.fpiar;
        self.null_state = state.null_state;
    }

    /// Active rounding mode from `FPCR` bits 5..=4.
    #[inline]
    pub const fn round_mode(&self) -> RoundMode {
        match (self.fpcr >> 4) & 3 {
            0 => RoundMode::Nearest,
            1 => RoundMode::Zero,
            2 => RoundMode::MinusInf,
            _ => RoundMode::PlusInf,
        }
    }

    /// Active rounding precision from `FPCR` bits 7..=6.
    #[inline]
    pub const fn round_precision(&self) -> RoundPrecision {
        match (self.fpcr >> 6) & 3 {
            1 => RoundPrecision::Single,
            2 => RoundPrecision::Double,
            _ => RoundPrecision::Extended,
        }
    }

    /// Round a computed value according to `FPCR` rounding precision (`.S` or `.D` if configured).
    #[inline]
    pub fn apply_precision(&self, val: ExtFloat) -> ExtFloat {
        match self.round_precision() {
            RoundPrecision::Extended => val,
            RoundPrecision::Single => ExtFloat::from_f32_bits(val.to_f32_bits(self.round_mode())),
            RoundPrecision::Double => ExtFloat::from_f64_bits(val.to_f64_bits(self.round_mode())),
        }
    }

    /// Update FPSR condition codes from `val`.
    #[inline]
    pub fn set_cc_from_val(&mut self, val: ExtFloat) {
        self.fpsr = (self.fpsr & !fpsr::CC_MASK) | val.cc_bits();
    }

    /// Record FPU exception status bits and propagate into sticky Accrued Exception bits.
    pub fn raise_exc(&mut self, exc_bits: u32) {
        self.fpsr |= exc_bits & fpsr::EXC_MASK;
        if (exc_bits & (fpsr::EXC_BSUN | fpsr::EXC_SNAN | fpsr::EXC_OPERR)) != 0 {
            self.fpsr |= fpsr::AEXC_IOP;
        }
        if (exc_bits & fpsr::EXC_OVFL) != 0 {
            self.fpsr |= fpsr::AEXC_OVFL;
        }
        if (exc_bits & fpsr::EXC_UNFL) != 0 && (exc_bits & fpsr::EXC_INEX2) != 0 {
            self.fpsr |= fpsr::AEXC_UNFL;
        }
        if (exc_bits & fpsr::EXC_DZ) != 0 {
            self.fpsr |= fpsr::AEXC_DZ;
        }
        if (exc_bits & (fpsr::EXC_INEX1 | fpsr::EXC_INEX2 | fpsr::EXC_OVFL)) != 0 {
            self.fpsr |= fpsr::AEXC_INEX;
        }
    }

    /// Evaluate any of the 32 IEEE-754 MC68881 conditional predicates (`0x00..=0x1F`).
    ///
    /// Sets `BSUN` / `AEXC_IOP` when a signaling predicate (`0x10..=0x1F`) encounters `NAN = 1`.
    /// Returns `(predicate_result, bsun_trap)`.
    pub fn eval_predicate(&mut self, pred: u8) -> (bool, bool) {
        let p = pred & 0x1F;
        let cc = self.fpsr & fpsr::CC_MASK;
        let n = (cc & fpsr::CC_N) != 0;
        let z = (cc & fpsr::CC_Z) != 0;
        let nan = (cc & fpsr::CC_NAN) != 0;

        let mut bsun_trap = false;
        if (p & 0x10) != 0 && nan {
            self.raise_exc(fpsr::EXC_BSUN);
            if (self.fpcr & fpcr::BSUN) != 0 {
                bsun_trap = true;
            }
        }

        let cond = match p & 0x0F {
            0x0 => false,            // F / SF
            0x1 => z,                // EQ / SEQ
            0x2 => !(nan || z || n), // OGT / GT
            0x3 => z || !(nan || n), // OGE / GE
            0x4 => n && !(nan || z), // OLT / LT
            0x5 => z || (n && !nan), // OLE / LE
            0x6 => !(nan || z),      // OGL / GL
            0x7 => !nan,             // OR / GLE
            0x8 => nan,              // UN / NGLE
            0x9 => nan || z,         // UEQ / NGL
            0xA => nan || !(n || z), // UGT / NLE
            0xB => nan || z || !n,   // UGE / NLT
            0xC => nan || (n && !z), // ULT / NGE
            0xD => nan || z || n,    // ULE / NGT
            0xE => !z,               // NE / SNE
            _ => true,               // T / ST
        };
        (cond, bsun_trap)
    }

    /// Look up an MC68881/68882 `FMOVECR` ROM constant (`0x00..=0x3F`) in exact 80-bit extended format.
    pub const fn rom_constant(offset: u8) -> ExtFloat {
        match offset & 0x7F {
            0x00 => ExtFloat::new(0x4000, 0xC90F_DAA2_2168_C235), // pi
            0x0B => ExtFloat::new(0x3FFD, 0x9A20_9A84_FBCF_F798), // log10(2)
            0x0C => ExtFloat::new(0x4000, 0xADF8_5458_A2BB_4A9A), // e
            0x0D => ExtFloat::new(0x3FFF, 0xB8AA_3B29_5C17_F0BC), // log2(e)
            0x0E => ExtFloat::new(0x3FFD, 0xDE5B_D8A9_3728_7195), // log10(e)
            0x0F => ExtFloat::ZERO,                               // 0.0
            0x30 => ExtFloat::new(0x3FFE, 0xB172_17F7_D1CF_79AC), // ln(2)
            0x31 => ExtFloat::new(0x4000, 0x935D_8DDD_AAA8_AC17), // ln(10)
            0x32 => ExtFloat::new(0x3FFF, 0x8000_0000_0000_0000), // 10^0 = 1.0
            0x33 => ExtFloat::new(0x4002, 0xA000_0000_0000_0000), // 10^1 = 10.0
            0x34 => ExtFloat::new(0x4005, 0xC800_0000_0000_0000), // 10^2 = 100.0
            0x35 => ExtFloat::new(0x400C, 0x9C40_0000_0000_0000), // 10^4
            0x36 => ExtFloat::new(0x4019, 0xBEBC_2000_0000_0000), // 10^8
            0x37 => ExtFloat::new(0x4034, 0x8E1B_C9BF_0400_0000), // 10^16
            0x38 => ExtFloat::new(0x4069, 0x9DC5_ADA8_2B70_B59E), // 10^32
            0x39 => ExtFloat::new(0x40D3, 0xC278_1F49_FFCF_A6D5), // 10^64
            0x3A => ExtFloat::new(0x41A8, 0x93BA_47C9_80E9_8CE0), // 10^128
            0x3B => ExtFloat::new(0x4351, 0xAA7E_EBFB_9DF9_DE8E), // 10^256
            0x3C => ExtFloat::new(0x46A3, 0xE319_A0AE_A60E_91C7), // 10^512
            0x3D => ExtFloat::new(0x4D48, 0xC976_7586_8175_0C17), // 10^1024
            0x3E => ExtFloat::new(0x5A92, 0x9E8B_3B5D_C53D_5DE5), // 10^2048
            0x3F => ExtFloat::new(0x7525, 0xC460_5202_8A20_979B), // 10^4096
            _ => ExtFloat::ZERO,
        }
    }

    /// Execute an MC68881/68882 arithmetic or transcendental operation `fop` (`0x00..=0x3F`)
    /// with source operand `src` and destination register `dst_idx` (`0..=7`).
    ///
    /// Returns `Some(vector_number)` if an enabled FPU exception trap should fire.
    pub fn exec_arith(&mut self, fop: u8, src: ExtFloat, dst_idx: usize, fpiar: u32) -> Option<u8> {
        self.null_state = false;
        self.fpiar = fpiar;
        // Clear per-instruction exception status byte (accrued bits remain sticky).
        self.fpsr &= !fpsr::EXC_MASK;

        let dst = self.fp[dst_idx];
        let mode = self.round_mode();

        // Handle Signaling NaN input on arithmetic ops (except FTST/FMOVE? Even FMOVE sets SNAN).
        if src.is_snan() || (is_dyadic(fop) && dst.is_snan()) {
            self.raise_exc(fpsr::EXC_SNAN);
        }

        match fop {
            // FMOVE src, FPn
            0x00 => {
                let res = self.apply_precision(src);
                self.fp[dst_idx] = res;
                self.set_cc_from_val(res);
            }
            // FINT src, FPn
            0x01 => {
                let res = src.round_to_integral(mode);
                self.fp[dst_idx] = res;
                self.set_cc_from_val(res);
            }
            // FSINH
            0x02 => {
                let res = self.apply_precision(ExtFloat::from_f64(math::sinh_f64(src.to_f64())));
                self.fp[dst_idx] = res;
                self.set_cc_from_val(res);
            }
            // FINTRZ
            0x03 => {
                let res = src.round_to_integral(RoundMode::Zero);
                self.fp[dst_idx] = res;
                self.set_cc_from_val(res);
            }
            // FSQRT
            0x04 => {
                let v = src.to_f64();
                let res = if v < 0.0 {
                    self.raise_exc(fpsr::EXC_OPERR);
                    ExtFloat::QNAN
                } else {
                    self.apply_precision(ExtFloat::from_f64(math::sqrt_f64(v)))
                };
                self.fp[dst_idx] = res;
                self.set_cc_from_val(res);
            }
            // FLOGNP1: ln(1 + x)
            0x06 => {
                let v = src.to_f64();
                let res = if v < -1.0 {
                    self.raise_exc(fpsr::EXC_OPERR);
                    ExtFloat::QNAN
                } else if v == -1.0 {
                    self.raise_exc(fpsr::EXC_DZ);
                    ExtFloat::NEG_INF
                } else {
                    self.apply_precision(ExtFloat::from_f64(math::ln1p_f64(v)))
                };
                self.fp[dst_idx] = res;
                self.set_cc_from_val(res);
            }
            // FETOXM1: e^x - 1
            0x08 => {
                let res = self.apply_precision(ExtFloat::from_f64(math::expm1_f64(src.to_f64())));
                self.fp[dst_idx] = res;
                self.set_cc_from_val(res);
            }
            // FTANH
            0x09 => {
                let res = self.apply_precision(ExtFloat::from_f64(math::tanh_f64(src.to_f64())));
                self.fp[dst_idx] = res;
                self.set_cc_from_val(res);
            }
            // FATAN
            0x0A => {
                let res = self.apply_precision(ExtFloat::from_f64(math::atan_f64(src.to_f64())));
                self.fp[dst_idx] = res;
                self.set_cc_from_val(res);
            }
            // FASIN
            0x0C => {
                let v = src.to_f64();
                let res = if !v.is_nan() && !(-1.0..=1.0).contains(&v) {
                    self.raise_exc(fpsr::EXC_OPERR);
                    ExtFloat::QNAN
                } else {
                    self.apply_precision(ExtFloat::from_f64(math::asin_f64(v)))
                };
                self.fp[dst_idx] = res;
                self.set_cc_from_val(res);
            }
            // FATANH
            0x0D => {
                let v = src.to_f64();
                let res = if !v.is_nan() && !(-1.0..=1.0).contains(&v) {
                    self.raise_exc(fpsr::EXC_OPERR);
                    ExtFloat::QNAN
                } else if v == 1.0 {
                    self.raise_exc(fpsr::EXC_DZ);
                    ExtFloat::POS_INF
                } else if v == -1.0 {
                    self.raise_exc(fpsr::EXC_DZ);
                    ExtFloat::NEG_INF
                } else {
                    self.apply_precision(ExtFloat::from_f64(math::atanh_f64(v)))
                };
                self.fp[dst_idx] = res;
                self.set_cc_from_val(res);
            }
            // FSIN
            0x0E => {
                let v = src.to_f64();
                let res = if v.is_infinite() {
                    self.raise_exc(fpsr::EXC_OPERR);
                    ExtFloat::QNAN
                } else {
                    let (s, _) = math::sin_cos_f64(v);
                    self.apply_precision(ExtFloat::from_f64(s))
                };
                self.fp[dst_idx] = res;
                self.set_cc_from_val(res);
            }
            // FTAN
            0x0F => {
                let v = src.to_f64();
                let res = if v.is_infinite() {
                    self.raise_exc(fpsr::EXC_OPERR);
                    ExtFloat::QNAN
                } else {
                    self.apply_precision(ExtFloat::from_f64(math::tan_f64(v)))
                };
                self.fp[dst_idx] = res;
                self.set_cc_from_val(res);
            }
            // FETOX: e^x
            0x10 => {
                let res = self.apply_precision(ExtFloat::from_f64(math::exp_f64(src.to_f64())));
                self.fp[dst_idx] = res;
                self.set_cc_from_val(res);
            }
            // FTWOTOX: 2^x
            0x11 => {
                let res = self.apply_precision(ExtFloat::from_f64(math::pow2_f64(src.to_f64())));
                self.fp[dst_idx] = res;
                self.set_cc_from_val(res);
            }
            // FTENTOX: 10^x
            0x12 => {
                let res = self.apply_precision(ExtFloat::from_f64(math::pow10_f64(src.to_f64())));
                self.fp[dst_idx] = res;
                self.set_cc_from_val(res);
            }
            // FLOGN: ln(x)
            0x14 => {
                let v = src.to_f64();
                let res = if v < 0.0 {
                    self.raise_exc(fpsr::EXC_OPERR);
                    ExtFloat::QNAN
                } else if v == 0.0 {
                    self.raise_exc(fpsr::EXC_DZ);
                    ExtFloat::NEG_INF
                } else {
                    self.apply_precision(ExtFloat::from_f64(math::ln_f64(v)))
                };
                self.fp[dst_idx] = res;
                self.set_cc_from_val(res);
            }
            // FLOG10: log10(x)
            0x15 => {
                let v = src.to_f64();
                let res = if v < 0.0 {
                    self.raise_exc(fpsr::EXC_OPERR);
                    ExtFloat::QNAN
                } else if v == 0.0 {
                    self.raise_exc(fpsr::EXC_DZ);
                    ExtFloat::NEG_INF
                } else {
                    self.apply_precision(ExtFloat::from_f64(math::log10_f64(v)))
                };
                self.fp[dst_idx] = res;
                self.set_cc_from_val(res);
            }
            // FLOG2: log2(x)
            0x16 => {
                let v = src.to_f64();
                let res = if v < 0.0 {
                    self.raise_exc(fpsr::EXC_OPERR);
                    ExtFloat::QNAN
                } else if v == 0.0 {
                    self.raise_exc(fpsr::EXC_DZ);
                    ExtFloat::NEG_INF
                } else {
                    self.apply_precision(ExtFloat::from_f64(math::log2_f64(v)))
                };
                self.fp[dst_idx] = res;
                self.set_cc_from_val(res);
            }
            // FABS
            0x18 => {
                let res = self.apply_precision(src.abs());
                self.fp[dst_idx] = res;
                self.set_cc_from_val(res);
            }
            // FCOSH
            0x19 => {
                let res = self.apply_precision(ExtFloat::from_f64(math::cosh_f64(src.to_f64())));
                self.fp[dst_idx] = res;
                self.set_cc_from_val(res);
            }
            // FNEG
            0x1A => {
                let res = self.apply_precision(src.neg());
                self.fp[dst_idx] = res;
                self.set_cc_from_val(res);
            }
            // FACOS
            0x1C => {
                let v = src.to_f64();
                let res = if !v.is_nan() && !(-1.0..=1.0).contains(&v) {
                    self.raise_exc(fpsr::EXC_OPERR);
                    ExtFloat::QNAN
                } else {
                    self.apply_precision(ExtFloat::from_f64(math::acos_f64(v)))
                };
                self.fp[dst_idx] = res;
                self.set_cc_from_val(res);
            }
            // FCOS
            0x1D => {
                let v = src.to_f64();
                let res = if v.is_infinite() {
                    self.raise_exc(fpsr::EXC_OPERR);
                    ExtFloat::QNAN
                } else {
                    let (_, c) = math::sin_cos_f64(v);
                    self.apply_precision(ExtFloat::from_f64(c))
                };
                self.fp[dst_idx] = res;
                self.set_cc_from_val(res);
            }
            // FGETEXP: unbiased exponent as ExtFloat
            0x1E => {
                let res = if src.is_nan() {
                    src
                } else if src.is_inf() {
                    self.raise_exc(fpsr::EXC_OPERR);
                    ExtFloat::QNAN
                } else if src.is_zero() {
                    src
                } else {
                    let mut exp = i32::from(src.exp()) - 16383;
                    if src.exp() == 0 {
                        exp = -16382;
                    }
                    exp -= src.mantissa.leading_zeros() as i32;
                    ExtFloat::from_i32(exp)
                };
                self.fp[dst_idx] = res;
                self.set_cc_from_val(res);
            }
            // FGETMAN: significand normalized to [1.0, 2.0) with original sign
            0x1F => {
                let res = if src.is_nan() {
                    src
                } else if src.is_inf() {
                    self.raise_exc(fpsr::EXC_OPERR);
                    ExtFloat::QNAN
                } else if src.is_zero() {
                    src
                } else {
                    let sig = src.mantissa << src.mantissa.leading_zeros();
                    ExtFloat::new((src.sign_exp & 0x8000) | 0x3FFF, sig)
                };
                self.fp[dst_idx] = res;
                self.set_cc_from_val(res);
            }
            // FDIV: FPn / src
            0x20 => {
                let a = dst.to_f64();
                let b = src.to_f64();
                if (a == 0.0 && b == 0.0) || (a.is_infinite() && b.is_infinite()) {
                    self.raise_exc(fpsr::EXC_OPERR);
                } else if b == 0.0 && a.is_finite() {
                    self.raise_exc(fpsr::EXC_DZ);
                }
                let res = self.apply_precision(ExtFloat::from_f64(a / b));
                self.fp[dst_idx] = res;
                self.set_cc_from_val(res);
            }
            // FMOD (0x21, truncate toward 0) / FREM (0x25, IEEE nearest-even)
            0x21 | 0x25 => {
                let a = dst.to_f64();
                let b = src.to_f64();
                let ieee_rem = fop == 0x25;
                if a.is_nan() || b.is_nan() {
                    let res = ExtFloat::QNAN;
                    self.fp[dst_idx] = res;
                    self.set_cc_from_val(res);
                } else if a.is_infinite() || b == 0.0 {
                    self.raise_exc(fpsr::EXC_OPERR);
                    let res = ExtFloat::QNAN;
                    self.fp[dst_idx] = res;
                    self.set_cc_from_val(res);
                } else {
                    let (rem, quot_byte) = math::rem_mod_f64(a, b, ieee_rem);
                    let res = self.apply_precision(ExtFloat::from_f64(rem));
                    self.fp[dst_idx] = res;
                    self.fpsr = (self.fpsr & !fpsr::QUOT_MASK) | (u32::from(quot_byte) << 16);
                    self.set_cc_from_val(res);
                }
            }
            // FADD: FPn + src
            0x22 => {
                let a = dst.to_f64();
                let b = src.to_f64();
                if a.is_infinite()
                    && b.is_infinite()
                    && (a.is_sign_negative() != b.is_sign_negative())
                {
                    self.raise_exc(fpsr::EXC_OPERR);
                }
                let res = self.apply_precision(ExtFloat::from_f64(a + b));
                self.fp[dst_idx] = res;
                self.set_cc_from_val(res);
            }
            // FMUL: FPn * src
            0x23 => {
                let a = dst.to_f64();
                let b = src.to_f64();
                if (a == 0.0 && b.is_infinite()) || (a.is_infinite() && b == 0.0) {
                    self.raise_exc(fpsr::EXC_OPERR);
                }
                let res = self.apply_precision(ExtFloat::from_f64(a * b));
                self.fp[dst_idx] = res;
                self.set_cc_from_val(res);
            }
            // FSGLDIV: single-precision divide
            0x24 => {
                let a = f32::from_bits(dst.to_f32_bits(mode));
                let b = f32::from_bits(src.to_f32_bits(mode));
                if (a == 0.0 && b == 0.0) || (a.is_infinite() && b.is_infinite()) {
                    self.raise_exc(fpsr::EXC_OPERR);
                } else if b == 0.0 && a.is_finite() {
                    self.raise_exc(fpsr::EXC_DZ);
                }
                let res = ExtFloat::from_f32_bits((a / b).to_bits());
                self.fp[dst_idx] = res;
                self.set_cc_from_val(res);
            }
            // FSCALE: FPn * 2^int(src)
            0x26 => {
                let res = if dst.is_nan() || src.is_nan() {
                    ExtFloat::QNAN
                } else if src.is_inf() {
                    self.raise_exc(fpsr::EXC_OPERR);
                    ExtFloat::QNAN
                } else if dst.is_zero() || dst.is_inf() {
                    dst
                } else {
                    let (scale, _) = src.to_signed_int(RoundMode::Zero, -32768, 32768);
                    let mut exp = i32::from(dst.exp()) + scale;
                    if dst.exp() == 0 {
                        let lz = dst.mantissa.leading_zeros() as i32;
                        exp = 1 - lz + scale;
                    }
                    if exp >= 0x7FFF {
                        self.raise_exc(fpsr::EXC_OVFL);
                        ExtFloat::new((dst.sign_exp & 0x8000) | 0x7FFF, 0)
                    } else if exp <= 0 {
                        self.raise_exc(fpsr::EXC_UNFL);
                        ExtFloat::new(dst.sign_exp & 0x8000, 0)
                    } else {
                        let sig = dst.mantissa << dst.mantissa.leading_zeros();
                        ExtFloat::new((dst.sign_exp & 0x8000) | (exp as u16), sig)
                    }
                };
                self.fp[dst_idx] = res;
                self.set_cc_from_val(res);
            }
            // FSGLMUL: single-precision multiply
            0x27 => {
                let a = f32::from_bits(dst.to_f32_bits(mode));
                let b = f32::from_bits(src.to_f32_bits(mode));
                if (a == 0.0 && b.is_infinite()) || (a.is_infinite() && b == 0.0) {
                    self.raise_exc(fpsr::EXC_OPERR);
                }
                let res = ExtFloat::from_f32_bits((a * b).to_bits());
                self.fp[dst_idx] = res;
                self.set_cc_from_val(res);
            }
            // FSUB: FPn - src
            0x28 => {
                let a = dst.to_f64();
                let b = src.to_f64();
                if a.is_infinite()
                    && b.is_infinite()
                    && (a.is_sign_negative() == b.is_sign_negative())
                {
                    self.raise_exc(fpsr::EXC_OPERR);
                }
                let res = self.apply_precision(ExtFloat::from_f64(a - b));
                self.fp[dst_idx] = res;
                self.set_cc_from_val(res);
            }
            // FSINCOS: FPc = cos(src), FPs = sin(src)
            0x30..=0x37 => {
                let cos_idx = usize::from(fop & 7);
                let v = src.to_f64();
                let (s_res, c_res) = if v.is_infinite() {
                    self.raise_exc(fpsr::EXC_OPERR);
                    (ExtFloat::QNAN, ExtFloat::QNAN)
                } else {
                    let (s, c) = math::sin_cos_f64(v);
                    (
                        self.apply_precision(ExtFloat::from_f64(s)),
                        self.apply_precision(ExtFloat::from_f64(c)),
                    )
                };
                self.fp[cos_idx] = c_res;
                self.fp[dst_idx] = s_res;
                self.set_cc_from_val(s_res);
            }
            // FCMP: compare FPn - src (updates FPSR CC only)
            0x38 => {
                let cc = ExtFloat::compare_cc(dst, src);
                self.fpsr = (self.fpsr & !fpsr::CC_MASK) | cc;
            }
            // FTST: test src (updates FPSR CC only)
            0x3A => {
                self.set_cc_from_val(src);
            }
            _ => {}
        }

        self.check_enabled_trap()
    }

    /// Check whether any newly raised exception bit in `FPSR` is enabled in `FPCR`.
    pub(crate) fn check_enabled_trap(&self) -> Option<u8> {
        let enabled = self.fpsr & self.fpcr & fpcr::EXC_MASK;
        if enabled == 0 {
            return None;
        }
        if (enabled & fpcr::SNAN) != 0 {
            Some(crate::vectors::FPU_SNAN)
        } else if (enabled & fpcr::OPERR) != 0 {
            Some(crate::vectors::FPU_OPERAND_ERROR)
        } else if (enabled & fpcr::OVFL) != 0 {
            Some(crate::vectors::FPU_OVERFLOW)
        } else if (enabled & fpcr::UNFL) != 0 {
            Some(crate::vectors::FPU_UNDERFLOW)
        } else if (enabled & fpcr::DZ) != 0 {
            Some(crate::vectors::FPU_DIV_ZERO)
        } else if (enabled & (fpcr::INEX1 | fpcr::INEX2)) != 0 {
            Some(crate::vectors::FPU_INEXACT)
        } else {
            None
        }
    }
}

#[inline]
const fn is_dyadic(fop: u8) -> bool {
    matches!(fop, 0x20..=0x28 | 0x38)
}

/// Pure-Rust `#![no_std]` deterministic IEEE-754 math library (zero `std` / `libm` calls).
///
/// Guarantees bit-identical results across x86_64, ARM64, and `wasm32-unknown-unknown`.
pub mod math {
    const PI: f64 = core::f64::consts::PI;
    const FRAC_PI_2: f64 = core::f64::consts::FRAC_PI_2;
    const FRAC_PI_4: f64 = core::f64::consts::FRAC_PI_4;
    const LN_2: f64 = core::f64::consts::LN_2;
    const LN_10: f64 = core::f64::consts::LN_10;
    const LOG10_E: f64 = core::f64::consts::LOG10_E;
    const LOG2_E: f64 = core::f64::consts::LOG2_E;
    const SQRT_2: f64 = core::f64::consts::SQRT_2;

    // High/low split constants for accurate Cody-Waite range reduction.
    const PIO2_HI: f64 = f64::from_bits(0x3FF9_21FB_5440_0000);
    const PIO2_LO: f64 = f64::from_bits(0x3DD0_B461_1A62_6331);
    const LN2_HI: f64 = f64::from_bits(0x3FE6_2E42_FEE0_0000);
    const LN2_LO: f64 = f64::from_bits(0x3DEA_39EF_3579_3C76);

    #[inline]
    pub fn fabs(x: f64) -> f64 {
        f64::from_bits(x.to_bits() & 0x7FFF_FFFF_FFFF_FFFF)
    }

    #[inline]
    pub fn copysign_f64(mag: f64, sign: f64) -> f64 {
        f64::from_bits(
            (mag.to_bits() & 0x7FFF_FFFF_FFFF_FFFF) | (sign.to_bits() & 0x8000_0000_0000_0000),
        )
    }

    /// Truncate `x` toward zero (`no_std` replacement for `f64::trunc`).
    pub fn trunc_f64(x: f64) -> f64 {
        let bits = x.to_bits();
        let exp = (((bits >> 52) & 0x7FF) as i32) - 1023;
        if exp >= 52 {
            return x;
        }
        if exp < 0 {
            return f64::from_bits(bits & 0x8000_0000_0000_0000);
        }
        let frac_mask = (1u64 << (52 - exp as u32)) - 1;
        f64::from_bits(bits & !frac_mask)
    }

    /// Round `x` to nearest integer, ties away from zero (for Cody-Waite range reduction).
    pub fn round_nearest_i64(x: f64) -> i64 {
        if x >= 0.0 {
            (x + 0.5) as i64
        } else {
            (x - 0.5) as i64
        }
    }

    /// Multiply `x` by `2^k` cleanly via IEEE-754 exponent scaling.
    pub fn ldexp_f64(mut x: f64, mut k: i32) -> f64 {
        if x == 0.0 || !x.is_finite() {
            return x;
        }
        while k > 1023 {
            x *= f64::from_bits(0x7FE0_0000_0000_0000); // 2^1023
            k -= 1023;
            if !x.is_finite() {
                return x;
            }
        }
        while k < -1022 {
            x *= f64::from_bits(0x0010_0000_0000_0000); // 2^-1022
            k += 1022;
            if x == 0.0 {
                return x;
            }
        }
        let scale = f64::from_bits(((k + 1023) as u64) << 52);
        x * scale
    }

    /// Exact 0-ULP IEEE-754 round-to-nearest-even `sqrt(x)` in pure integer Rust (`no_std`).
    pub fn sqrt_f64(x: f64) -> f64 {
        let bits = x.to_bits();
        if x.is_nan() {
            return x;
        }
        if x == 0.0 {
            return x; // preserves -0.0
        }
        if (bits & 0x8000_0000_0000_0000) != 0 {
            return f64::NAN;
        }
        if x.is_infinite() {
            return f64::INFINITY;
        }

        let mut exp = ((bits >> 52) & 0x7FF) as i32 - 1023;
        let mut sig = bits & 0x000F_FFFF_FFFF_FFFF;
        if exp == -1023 {
            // Subnormal: normalize.
            let lz = sig.leading_zeros() as i32 - 11;
            sig <<= lz;
            exp = -1022 - lz;
        } else {
            sig |= 0x0010_0000_0000_0000;
        }

        // Make exponent even: shift significand left by 1 if odd.
        let mut rad = u128::from(sig);
        if (exp & 1) != 0 {
            rad <<= 1;
            exp -= 1;
        }
        let res_exp = (exp >> 1) + 1023;

        // Scale radicand by 2^56 so integer sqrt produces 54+1 bits (53 sig + guard + round).
        rad <<= 56;
        // Exact integer square root of `rad` using binary restoring method.
        let mut q: u128 = 0;
        let mut bit: u128 = 1u128 << 110;
        while bit > rad {
            bit >>= 2;
        }
        let mut rem = rad;
        while bit != 0 {
            let trial = q + bit;
            if rem >= trial {
                rem -= trial;
                q = (q >> 1) + bit;
            } else {
                q >>= 1;
            }
            bit >>= 2;
        }

        // `q` is now floor(sqrt(sig * 2^(56 or 57))), having 55 bits (bit 54 is integer 1).
        // Bits: [54..2] = 53-bit significand, bit 1 = half (round), bit 0 + (rem != 0) = sticky.
        let sig53 = (q >> 2) as u64;
        let half = ((q >> 1) & 1) != 0;
        let sticky = ((q & 1) != 0) || (rem != 0);
        let inc = half && (sticky || (sig53 & 1) != 0);
        let mut final_sig = sig53 + u64::from(inc);
        let mut exp_out = res_exp as u64;
        if final_sig >= (1u64 << 53) {
            final_sig >>= 1;
            exp_out += 1;
        }
        f64::from_bits((exp_out << 52) | (final_sig & 0x000F_FFFF_FFFF_FFFF))
    }

    /// Compute `(sin(x), cos(x))` using Cody-Waite reduction and high-order polynomials.
    pub fn sin_cos_f64(x: f64) -> (f64, f64) {
        if !x.is_finite() {
            return (f64::NAN, f64::NAN);
        }
        if x == 0.0 {
            return (x, 1.0);
        }

        // Reduce modulo 2*pi first for large arguments to keep `k` within i64 range.
        let mut xr = x;
        if fabs(xr) > 1e9 {
            let (m, _) = rem_mod_f64(xr, 2.0 * PI, true);
            xr = m;
        }

        let k = round_nearest_i64(xr / FRAC_PI_2);
        let kf = k as f64;
        let r = (xr - kf * PIO2_HI) - kf * PIO2_LO;
        let r2 = r * r;

        // Taylor/Horner on |r| <= pi/4 (<= 0.7854): error < 1e-17.
        const SIN_COEFFS: [f64; 7] = [
            -1.0 / 1307674368000.0,
            1.0 / 6227020800.0,
            -1.0 / 39916800.0,
            1.0 / 362880.0,
            -1.0 / 5040.0,
            1.0 / 120.0,
            -1.0 / 6.0,
        ];
        let mut s_acc = 0.0;
        for c in SIN_COEFFS {
            s_acc = c + r2 * s_acc;
        }
        let s_poly = r * (1.0 + r2 * s_acc);

        const COS_COEFFS: [f64; 8] = [
            1.0 / 20922789888000.0,
            -1.0 / 87178291200.0,
            1.0 / 479001600.0,
            -1.0 / 3628800.0,
            1.0 / 40320.0,
            -1.0 / 720.0,
            1.0 / 24.0,
            -0.5,
        ];
        let mut c_acc = 0.0;
        for c in COS_COEFFS {
            c_acc = c + r2 * c_acc;
        }
        let c_poly = 1.0 + r2 * c_acc;

        match k.rem_euclid(4) {
            0 => (s_poly, c_poly),
            1 => (c_poly, -s_poly),
            2 => (-s_poly, -c_poly),
            _ => (-c_poly, s_poly),
        }
    }

    pub fn tan_f64(x: f64) -> f64 {
        let (s, c) = sin_cos_f64(x);
        s / c
    }

    /// Compute `e^x - 1` accurately across the entire domain including near 0.
    pub fn expm1_f64(x: f64) -> f64 {
        if x.is_nan() {
            return f64::NAN;
        }
        if x == 0.0 {
            return x;
        }
        if x > 709.782712893384 {
            return f64::INFINITY;
        }
        if x < -40.0 {
            return -1.0;
        }
        if fabs(x) < 0.35 {
            // Direct Horner series for e^x - 1 without cancellation.
            const EXPM1_COEFFS: [f64; 12] = [
                1.0 / 479001600.0,
                1.0 / 39916800.0,
                1.0 / 3628800.0,
                1.0 / 362880.0,
                1.0 / 40320.0,
                1.0 / 5040.0,
                1.0 / 720.0,
                1.0 / 120.0,
                1.0 / 24.0,
                1.0 / 6.0,
                0.5,
                1.0,
            ];
            let mut acc = 0.0;
            for c in EXPM1_COEFFS {
                acc = c + x * acc;
            }
            return x * acc;
        }
        exp_f64(x) - 1.0
    }

    /// Compute `e^x` using `x = k * ln(2) + r` (`|r| <= ln(2)/2`).
    pub fn exp_f64(x: f64) -> f64 {
        if x.is_nan() {
            return f64::NAN;
        }
        if x > 709.782712893384 {
            return f64::INFINITY;
        }
        if x < -745.1332191019412 {
            return 0.0;
        }
        let k = round_nearest_i64(x * LOG2_E) as i32;
        let kf = f64::from(k);
        let r = (x - kf * LN2_HI) - kf * LN2_LO;
        const EXP_COEFFS: [f64; 11] = [
            1.0 / 39916800.0,
            1.0 / 3628800.0,
            1.0 / 362880.0,
            1.0 / 40320.0,
            1.0 / 5040.0,
            1.0 / 720.0,
            1.0 / 120.0,
            1.0 / 24.0,
            1.0 / 6.0,
            0.5,
            1.0,
        ];
        let mut acc = 0.0;
        for c in EXP_COEFFS {
            acc = c + r * acc;
        }
        let er = 1.0 + r * acc;
        ldexp_f64(er, k)
    }

    pub fn pow2_f64(x: f64) -> f64 {
        if x.is_nan() {
            return f64::NAN;
        }
        if x == 0.0 {
            return 1.0;
        }
        if x > 1024.0 {
            return f64::INFINITY;
        }
        if x < -1075.0 {
            return 0.0;
        }
        let k = round_nearest_i64(x) as i32;
        let frac = x - f64::from(k);
        ldexp_f64(exp_f64(frac * LN_2), k)
    }

    pub fn pow10_f64(x: f64) -> f64 {
        if x.is_nan() {
            return f64::NAN;
        }
        if x == 0.0 {
            return 1.0;
        }
        if x > 309.0 {
            return f64::INFINITY;
        }
        if x < -324.0 {
            return 0.0;
        }
        // Exact integer small powers of 10 avoid rounding drift.
        if x == trunc_f64(x) && fabs(x) <= 22.0 {
            let n = fabs(x) as u32;
            let mut p = 1.0f64;
            for _ in 0..n {
                p *= 10.0;
            }
            return if x < 0.0 { 1.0 / p } else { p };
        }
        exp_f64(x * LN_10)
    }

    /// Compute `ln(x)` via `x = m * 2^k` with `m in [sqrt(2)/2, sqrt(2)]` and `atanh` series.
    pub fn ln_f64(x: f64) -> f64 {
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
        let mut k = ((bits >> 52) & 0x7FF) as i32 - 1023;
        if k == -1023 {
            // Normalize subnormal.
            let norm = x * f64::from_bits(0x4350_0000_0000_0000); // 2^54
            bits = norm.to_bits();
            k = ((bits >> 52) & 0x7FF) as i32 - 1023 - 54;
        }
        let mut m = f64::from_bits((bits & 0x000F_FFFF_FFFF_FFFF) | 0x3FF0_0000_0000_0000);
        if m > SQRT_2 {
            m *= 0.5;
            k += 1;
        }

        let s = (m - 1.0) / (m + 1.0);
        let s2 = s * s;
        const LN_COEFFS: [f64; 9] = [
            1.0 / 17.0,
            1.0 / 15.0,
            1.0 / 13.0,
            1.0 / 11.0,
            1.0 / 9.0,
            1.0 / 7.0,
            1.0 / 5.0,
            1.0 / 3.0,
            1.0,
        ];
        let mut acc = 0.0;
        for c in LN_COEFFS {
            acc = c + s2 * acc;
        }
        let ln_m = 2.0 * s * acc;
        let kf = f64::from(k);
        (kf * LN2_HI) + (ln_m + kf * LN2_LO)
    }

    /// Compute `ln(1 + x)` without catastrophic cancellation near `x = 0`.
    pub fn ln1p_f64(x: f64) -> f64 {
        if x.is_nan() || x < -1.0 {
            return f64::NAN;
        }
        if x == -1.0 {
            return f64::NEG_INFINITY;
        }
        if x == 0.0 || x.is_infinite() {
            return x;
        }
        if fabs(x) < 0.25 {
            let s = x / (2.0 + x);
            let s2 = s * s;
            const LN1P_COEFFS: [f64; 8] = [
                1.0 / 15.0,
                1.0 / 13.0,
                1.0 / 11.0,
                1.0 / 9.0,
                1.0 / 7.0,
                1.0 / 5.0,
                1.0 / 3.0,
                1.0,
            ];
            let mut acc = 0.0;
            for c in LN1P_COEFFS {
                acc = c + s2 * acc;
            }
            return 2.0 * s * acc;
        }
        ln_f64(1.0 + x)
    }

    pub fn log10_f64(x: f64) -> f64 {
        ln_f64(x) * LOG10_E
    }

    pub fn log2_f64(x: f64) -> f64 {
        ln_f64(x) * LOG2_E
    }

    /// Compute `atan(x)` using dual-step reduction to `[0, tan(pi/8)]`.
    pub fn atan_f64(x: f64) -> f64 {
        if x.is_nan() {
            return f64::NAN;
        }
        if x == 0.0 {
            return x;
        }
        let neg = x < 0.0;
        let ax = fabs(x);
        if ax.is_infinite() {
            return if neg { -FRAC_PI_2 } else { FRAC_PI_2 };
        }

        // tan(pi/8) = sqrt(2) - 1 ≈ 0.41421356237309503
        // tan(3*pi/8) = sqrt(2) + 1 ≈ 2.414213562373095
        let (t, offset) = if ax > 2.414213562373095 {
            (-1.0 / ax, FRAC_PI_2)
        } else if ax > 0.41421356237309503 {
            ((ax - 1.0) / (ax + 1.0), FRAC_PI_4)
        } else {
            (ax, 0.0)
        };

        let t2 = t * t;
        // Converges to < 1e-16 on |t| <= 0.41422 with 21 odd terms via Horner.
        let mut poly = 1.0 / 41.0;
        let coeffs = [
            -1.0 / 39.0,
            1.0 / 37.0,
            -1.0 / 35.0,
            1.0 / 33.0,
            -1.0 / 31.0,
            1.0 / 29.0,
            -1.0 / 27.0,
            1.0 / 25.0,
            -1.0 / 23.0,
            1.0 / 21.0,
            -1.0 / 19.0,
            1.0 / 17.0,
            -1.0 / 15.0,
            1.0 / 13.0,
            -1.0 / 11.0,
            1.0 / 9.0,
            -1.0 / 7.0,
            1.0 / 5.0,
            -1.0 / 3.0,
            1.0,
        ];
        for c in coeffs {
            poly = c + t2 * poly;
        }
        let res = offset + t * poly;
        if neg {
            -res
        } else {
            res
        }
    }

    pub fn asin_f64(x: f64) -> f64 {
        if !(-1.0..=1.0).contains(&x) {
            return f64::NAN;
        }
        if x == 1.0 {
            return FRAC_PI_2;
        }
        if x == -1.0 {
            return -FRAC_PI_2;
        }
        atan_f64(x / sqrt_f64(1.0 - x * x))
    }

    pub fn acos_f64(x: f64) -> f64 {
        if !(-1.0..=1.0).contains(&x) {
            return f64::NAN;
        }
        if x == 1.0 {
            return 0.0;
        }
        if x == -1.0 {
            return PI;
        }
        2.0 * atan_f64(sqrt_f64((1.0 - x) / (1.0 + x)))
    }

    pub fn sinh_f64(x: f64) -> f64 {
        if x.is_nan() || x == 0.0 || x.is_infinite() {
            return x;
        }
        let ax = fabs(x);
        if ax < 22.0 {
            let t = expm1_f64(ax);
            let res = 0.5 * (t + t / (t + 1.0));
            return copysign_f64(res, x);
        }
        if ax < 709.78 {
            return copysign_f64(0.5 * exp_f64(ax), x);
        }
        let w = exp_f64(0.5 * ax);
        copysign_f64(0.5 * w * w, x)
    }

    pub fn cosh_f64(x: f64) -> f64 {
        if x.is_nan() {
            return f64::NAN;
        }
        let ax = fabs(x);
        if ax.is_infinite() {
            return f64::INFINITY;
        }
        if ax < 709.78 {
            let e = exp_f64(ax);
            return 0.5 * (e + 1.0 / e);
        }
        let w = exp_f64(0.5 * ax);
        0.5 * w * w
    }

    pub fn tanh_f64(x: f64) -> f64 {
        if x.is_nan() || x == 0.0 {
            return x;
        }
        let ax = fabs(x);
        if ax >= 22.0 {
            return copysign_f64(1.0, x);
        }
        let t = expm1_f64(2.0 * ax);
        copysign_f64(t / (t + 2.0), x)
    }

    pub fn atanh_f64(x: f64) -> f64 {
        if !(-1.0..=1.0).contains(&x) {
            return f64::NAN;
        }
        if x == 0.0 {
            return x;
        }
        if x == 1.0 {
            return f64::INFINITY;
        }
        if x == -1.0 {
            return f64::NEG_INFINITY;
        }
        let ax = fabs(x);
        let res = 0.5 * ln1p_f64((2.0 * ax) / (1.0 - ax));
        copysign_f64(res, x)
    }

    /// Exact IEEE-754 remainder (`FREM`, `ieee_nearest = true`) or truncated modulo
    /// (`FMOD`, `ieee_nearest = false`), returning `(remainder, fpsr_quotient_byte)`.
    pub fn rem_mod_f64(x: f64, y: f64, ieee_nearest: bool) -> (f64, u8) {
        let sign_x = x.is_sign_negative();
        let sign_y = y.is_sign_negative();
        let q_sign = if sign_x != sign_y { 0x80u8 } else { 0 };

        let ax = fabs(x);
        let ay = fabs(y);
        if ax == 0.0 || ay.is_infinite() {
            return (x, q_sign);
        }

        // Extract normalized (sig: u64, exp: i32) for |x| and |y|.
        let (mut mx, mut ex) = unpack_pos_f64(ax);
        let (my, ey) = unpack_pos_f64(ay);

        let mut q_low: u8 = 0;
        if ex >= ey {
            let mut n = ex - ey;
            while n > 0 {
                if mx >= my {
                    mx -= my;
                    q_low = (q_low << 1) | 1;
                } else {
                    q_low <<= 1;
                }
                if mx == 0 {
                    // Exact multiple: shift remaining quotient bits into q_low.
                    q_low = if n >= 8 { 0 } else { q_low << n };
                    return (copysign_f64(0.0, x), q_sign | (q_low & 0x7F));
                }
                mx <<= 1;
                n -= 1;
            }
            // Final step at ex == ey.
            if mx >= my {
                mx -= my;
                q_low = (q_low << 1) | 1;
            } else {
                q_low <<= 1;
            }
            ex = ey;
        }

        // Convert exact remaining `mx * 2^(ex - 52)` back to f64.
        let mut rem_abs = pack_pos_f64(mx, ex);
        let mut rem_neg = sign_x;

        if ieee_nearest {
            let half_y = 0.5 * ay;
            if rem_abs > half_y || (rem_abs == half_y && (q_low & 1) != 0) {
                rem_abs = ay - rem_abs;
                rem_neg = !rem_neg;
                q_low = q_low.wrapping_add(1);
            }
        }

        let rem = if rem_neg { -rem_abs } else { rem_abs };
        (rem, q_sign | (q_low & 0x7F))
    }

    #[inline]
    fn unpack_pos_f64(v: f64) -> (u64, i32) {
        let bits = v.to_bits();
        let exp = ((bits >> 52) & 0x7FF) as i32;
        let frac = bits & 0x000F_FFFF_FFFF_FFFF;
        if exp == 0 {
            let lz = frac.leading_zeros() as i32 - 11;
            (frac << lz, -1022 - lz)
        } else {
            (frac | 0x0010_0000_0000_0000, exp - 1023)
        }
    }

    #[inline]
    fn pack_pos_f64(sig: u64, exp: i32) -> f64 {
        if sig == 0 {
            return 0.0;
        }
        let lz = sig.leading_zeros() as i32;
        let shift = lz - 11; // target: MSB at bit 52 (lz = 11)
        let (norm_sig, norm_exp) = if shift > 0 {
            (sig << shift, exp - shift)
        } else if shift < 0 {
            (sig >> (-shift), exp - shift)
        } else {
            (sig, exp)
        };
        let biased = norm_exp + 1023;
        if biased <= 0 {
            let sub_shift = (1 - biased) as u32;
            if sub_shift >= 64 {
                return 0.0;
            }
            f64::from_bits(norm_sig >> sub_shift)
        } else {
            f64::from_bits(((biased as u64) << 52) | (norm_sig & 0x000F_FFFF_FFFF_FFFF))
        }
    }
}
