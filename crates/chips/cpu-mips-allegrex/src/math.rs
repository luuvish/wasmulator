// SPDX-License-Identifier: MIT
//! Pure-`core` (`no_std`) deterministic IEEE 754 single-precision math helpers.
//!
//! Implementing rounding, square root, transcendental, and half-float routines
//! purely in Rust `core` guarantees identical bit-exact results across native
//! CLI targets (x86_64/aarch64) and `wasm32-unknown-unknown + simd128`, without
//! depending on `std` or platform `libm` variations.

/// IEEE 754 / MIPS FPU rounding modes (`FCR31[1:0]`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum RoundMode {
    /// Round to nearest, ties to even (`RN`, 0).
    NearestEven = 0,
    /// Round toward zero / truncate (`RZ`, 1).
    Trunc = 1,
    /// Round toward +infinity / ceil (`RP`, 2).
    Ceil = 2,
    /// Round toward -infinity / floor (`RM`, 3).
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

/// Truncate `x` toward zero (pure `core` IEEE 754 exact).
#[inline]
pub fn trunc_f32(x: f32) -> f32 {
    let bits = x.to_bits();
    let exp = ((bits >> 23) & 0xFF) as i32 - 127;
    if exp < 0 {
        return f32::from_bits(bits & 0x8000_0000);
    }
    if exp >= 23 {
        return x;
    }
    let frac_mask = (1u32 << (23 - exp)) - 1;
    f32::from_bits(bits & !frac_mask)
}

/// Floor `x` toward -infinity (pure `core` IEEE 754 exact).
#[inline]
pub fn floor_f32(x: f32) -> f32 {
    if x.is_nan() || x.is_infinite() || x == 0.0 {
        return x;
    }
    let t = trunc_f32(x);
    if x < t {
        t - 1.0
    } else {
        t
    }
}

/// Ceil `x` toward +infinity (pure `core` IEEE 754 exact).
#[inline]
pub fn ceil_f32(x: f32) -> f32 {
    if x.is_nan() || x.is_infinite() || x == 0.0 {
        return x;
    }
    let t = trunc_f32(x);
    if x > t {
        t + 1.0
    } else {
        t
    }
}

/// Round `x` to nearest integer, ties to even (pure `core` IEEE 754 exact).
#[inline]
pub fn round_even_f32(x: f32) -> f32 {
    let bits = x.to_bits();
    let sign = bits & 0x8000_0000;
    let abs_bits = bits & 0x7FFF_FFFF;
    let exp = ((abs_bits >> 23) & 0xFF) as i32 - 127;

    // Already integer, infinity, or NaN.
    if exp >= 23 {
        return x;
    }
    // |x| < 0.5 -> signed zero (including exact 0.5 ties to 0.0 which is even).
    if exp < -1 {
        return f32::from_bits(sign);
    }
    if exp == -1 {
        // |x| in [0.5, 1.0): exact 0.5 has mantissa == 0 -> ties to even 0.0.
        if (abs_bits & 0x007F_FFFF) == 0 {
            return f32::from_bits(sign);
        }
        return f32::from_bits(sign | 0x3F80_0000); // +-1.0
    }

    // 0 <= exp < 23: integer unit bit is at `shift = 23 - exp` (1..=23).
    let shift = (23 - exp) as u32;
    let half = 1u32 << (shift - 1);
    let frac_mask = (1u32 << shift) - 1;
    let frac = abs_bits & frac_mask;
    let truncated = abs_bits & !frac_mask;

    let round_up = if frac > half {
        true
    } else if frac < half {
        false
    } else {
        // Exact tie: round up only if LSB of integer part is odd.
        // When `shift == 23` (exp == 0, |x| == 1.5), implicit integer bit is 1 (odd).
        if shift == 23 {
            true
        } else {
            (truncated & (1u32 << shift)) != 0
        }
    };

    let rounded = if round_up {
        truncated + (1u32 << shift)
    } else {
        truncated
    };
    f32::from_bits(sign | rounded)
}

/// Convert `f32` to signed 32-bit integer using MIPS32 / Allegrex saturation
/// semantics (`NaN` and positive overflow saturate to `i32::MAX`, negative
/// overflow saturates to `i32::MIN`).
#[inline]
pub fn cvt_f32_to_i32(x: f32, mode: RoundMode) -> i32 {
    if x.is_nan() {
        return i32::MAX;
    }
    let rounded = match mode {
        RoundMode::NearestEven => round_even_f32(x),
        RoundMode::Trunc => trunc_f32(x),
        RoundMode::Ceil => ceil_f32(x),
        RoundMode::Floor => floor_f32(x),
    };
    let d = f64::from(rounded);
    if d >= 2_147_483_647.0 {
        i32::MAX
    } else if d <= -2_147_483_648.0 {
        i32::MIN
    } else {
        d as i32
    }
}

/// Scale `x` by `2^exp` (`ldexpf`), handling overflow/underflow cleanly.
#[inline]
pub fn ldexp_f32(x: f32, exp: i32) -> f32 {
    if x == 0.0 || x.is_nan() || x.is_infinite() || exp == 0 {
        return x;
    }
    let d = f64::from(x);
    let clamped = exp.clamp(-300, 300);
    let scale = f64::from_bits(((1023i64 + i64::from(clamped)) as u64) << 52);
    (d * scale) as f32
}

/// Correctly rounded IEEE 754 `sqrt(x)` for `f32` in pure `core`.
///
/// Computes a 53-bit `f64` square root via Newton-Raphson from an IEEE bit-shift
/// initial estimate and rounds to `f32`, which is guaranteed correctly rounded
/// (<= 0.5 ULP, matching hardware `sqrtss`/`f32x4.sqrt` bit-for-bit).
#[inline]
pub fn sqrt_f32(x: f32) -> f32 {
    let bits = x.to_bits();
    // +0.0 and -0.0 return x unchanged (preserving -0.0 per IEEE 754).
    if (bits & 0x7FFF_FFFF) == 0 {
        return x;
    }
    // Negative values (other than -0.0) and NaN return quiet NaN.
    if x.is_nan() || (bits & 0x8000_0000) != 0 {
        return f32::NAN;
    }
    if x.is_infinite() {
        return f32::INFINITY;
    }

    let d = f64::from(x);
    sqrt_f64_pos(d) as f32
}

/// High-precision positive `f64` square root (53-bit accurate).
#[inline]
fn sqrt_f64_pos(d: f64) -> f64 {
    // Initial estimate by halving the biased IEEE 754 exponent (`(db >> 1) + (1023 << 51)`).
    let db = d.to_bits();
    let guess_bits = (db >> 1).wrapping_add(0x1FF8_0000_0000_0000);
    let mut y = f64::from_bits(guess_bits);
    // 6 Newton-Raphson iterations give full 53-bit convergence from any starting error.
    y = 0.5 * (y + d / y);
    y = 0.5 * (y + d / y);
    y = 0.5 * (y + d / y);
    y = 0.5 * (y + d / y);
    y = 0.5 * (y + d / y);
    y = 0.5 * (y + d / y);
    y
}

/// Truncate `f64` toward zero (helper for range reduction).
#[inline]
fn floor_f64(x: f64) -> f64 {
    let bits = x.to_bits();
    let exp = ((bits >> 52) & 0x7FF) as i32 - 1023;
    if exp >= 52 {
        return x;
    }
    let trunc = if exp < 0 {
        f64::from_bits(bits & 0x8000_0000_0000_0000)
    } else {
        let mask = (1u64 << (52 - exp)) - 1;
        f64::from_bits(bits & !mask)
    };
    if x < trunc {
        trunc - 1.0
    } else {
        trunc
    }
}

/// Polynomial `sin(r)` for `|r| <= pi/4` (~53-bit accurate in `f64`).
#[inline]
fn sin_poly_f64(r: f64) -> f64 {
    let r2 = r * r;
    // Taylor series of sin(r) up to r^13/13! (error < 1e-12 on |r| <= pi/4).
    const C3: f64 = -1.0 / 6.0;
    const C5: f64 = 1.0 / 120.0;
    const C7: f64 = -1.0 / 5_040.0;
    const C9: f64 = 1.0 / 362_880.0;
    const C11: f64 = -1.0 / 39_916_800.0;
    const C13: f64 = 1.0 / 6_227_020_800.0;
    r * (1.0 + r2 * (C3 + r2 * (C5 + r2 * (C7 + r2 * (C9 + r2 * (C11 + r2 * C13))))))
}

/// Polynomial `cos(r)` for `|r| <= pi/4` (~53-bit accurate in `f64`).
#[inline]
fn cos_poly_f64(r: f64) -> f64 {
    let r2 = r * r;
    const C2: f64 = -1.0 / 2.0;
    const C4: f64 = 1.0 / 24.0;
    const C6: f64 = -1.0 / 720.0;
    const C8: f64 = 1.0 / 40_320.0;
    const C10: f64 = -1.0 / 3_628_800.0;
    const C12: f64 = 1.0 / 479_001_600.0;
    1.0 + r2 * (C2 + r2 * (C4 + r2 * (C6 + r2 * (C8 + r2 * (C10 + r2 * C12)))))
}

/// VFPU `vsin(x) = sin(x * pi / 2)` where `x` is in quadrant (90-degree) units.
#[inline]
pub fn sin_quadrant_f32(x: f32) -> f32 {
    if x.is_nan() || x.is_infinite() {
        return f32::NAN;
    }
    if x == 0.0 {
        return x;
    }
    // Exact modulo-4 reduction (no pi cancellation!).
    let d = f64::from(x);
    let mut q = d - 4.0 * floor_f64(d * 0.25); // [0.0, 4.0)
    let sign = if q >= 2.0 {
        q -= 2.0;
        -1.0
    } else {
        1.0
    };
    // q in [0.0, 2.0); fold around 1.0 (sin(pi - a) = sin(a)).
    if q > 1.0 {
        q = 2.0 - q;
    }
    // Exact quadrant endpoints.
    if q == 0.0 {
        return if sign < 0.0 { -0.0 } else { 0.0 };
    }
    if q == 1.0 {
        return sign as f32;
    }
    let val = if q <= 0.5 {
        sin_poly_f64(q * core::f64::consts::FRAC_PI_2)
    } else {
        cos_poly_f64((1.0 - q) * core::f64::consts::FRAC_PI_2)
    };
    (sign * val) as f32
}

/// VFPU `vcos(x) = cos(x * pi / 2)` where `x` is in quadrant (90-degree) units.
#[inline]
pub fn cos_quadrant_f32(x: f32) -> f32 {
    if x.is_nan() || x.is_infinite() {
        return f32::NAN;
    }
    let d = f64::from(x).abs();
    let mut q = d - 4.0 * floor_f64(d * 0.25); // [0.0, 4.0)
    if q > 2.0 {
        q = 4.0 - q;
    }
    // q in [0.0, 2.0]; cos((2 - q)*pi/2) = -cos(q*pi/2).
    let (sign, u) = if q > 1.0 { (-1.0, 2.0 - q) } else { (1.0, q) };
    if u == 0.0 {
        return sign as f32;
    }
    if u == 1.0 {
        return 0.0;
    }
    let val = if u <= 0.5 {
        cos_poly_f64(u * core::f64::consts::FRAC_PI_2)
    } else {
        sin_poly_f64((1.0 - u) * core::f64::consts::FRAC_PI_2)
    };
    (sign * val) as f32
}

/// Polynomial `asin(z)` for `0 <= z <= 0.5` (~53-bit accurate in `f64`).
#[inline]
fn asin_poly_f64(z: f64) -> f64 {
    let z2 = z * z;
    // Series sum_{k=0..10} (2k)! / (4^k (k!)^2 (2k+1)) * z^(2k+1)
    let mut term = z;
    let mut sum = z;
    let mut k = 1u32;
    while k <= 14 {
        let num = f64::from(2 * k - 1);
        let den = f64::from(2 * k);
        term *= (num * num) / (den * f64::from(2 * k + 1)) * z2;
        sum += term;
        k += 1;
    }
    sum
}

/// VFPU `vasin(x) = asin(x) * (2 / pi)` returning quadrant units in `[-1.0, 1.0]`.
#[inline]
pub fn asin_quadrant_f32(x: f32) -> f32 {
    if x.is_nan() || !(-1.0..=1.0).contains(&x) {
        return f32::NAN;
    }
    if x == 0.0 {
        return x;
    }
    if x == 1.0 {
        return 1.0;
    }
    if x == -1.0 {
        return -1.0;
    }
    let sign = if x < 0.0 { -1.0 } else { 1.0 };
    let a = f64::from(x).abs();
    let rad = if a <= 0.5 {
        asin_poly_f64(a)
    } else {
        let s = sqrt_f64_pos(0.5 * (1.0 - a));
        core::f64::consts::FRAC_PI_2 - 2.0 * asin_poly_f64(s)
    };
    (sign * rad * core::f64::consts::FRAC_2_PI) as f32
}

/// VFPU `vexp2(x) = 2^x` in pure `core`.
#[inline]
pub fn exp2_f32(x: f32) -> f32 {
    if x.is_nan() {
        return f32::NAN;
    }
    if x >= 128.0 {
        return f32::INFINITY;
    }
    if x <= -150.0 {
        return 0.0;
    }
    let d = f64::from(x);
    let k_f = floor_f64(d + 0.5);
    let k = k_f as i64;
    let f = d - k_f; // [-0.5, 0.5]
    let y = f * core::f64::consts::LN_2;

    // Taylor polynomial of exp(y) up to y^11 / 11! (error < 1e-13 on |y| <= 0.35).
    let mut sum = 1.0;
    let mut term = 1.0;
    let mut i = 1u32;
    while i <= 11 {
        term *= y / f64::from(i);
        sum += term;
        i += 1;
    }

    // Multiply by 2^k via exact IEEE 754 f64 exponent adjustment.
    let scale = f64::from_bits(((1023i64 + k) as u64) << 52);
    (sum * scale) as f32
}

/// VFPU `vlog2(x) = log2(x)` in pure `core`.
#[inline]
pub fn log2_f32(x: f32) -> f32 {
    if x.is_nan() || x < 0.0 {
        return f32::NAN;
    }
    if x == 0.0 {
        return f32::NEG_INFINITY;
    }
    if x.is_infinite() {
        return f32::INFINITY;
    }

    let d = f64::from(x);
    let bits = d.to_bits();
    let mut exp = ((bits >> 52) & 0x7FF) as i32 - 1023;
    let mut m = f64::from_bits((bits & 0x000F_FFFF_FFFF_FFFF) | 0x3FF0_0000_0000_0000);
    // Center mantissa around 1.0 in [sqrt(0.5), sqrt(2.0)].
    if m > core::f64::consts::SQRT_2 {
        m *= 0.5;
        exp += 1;
    }
    // Exact powers of 2 have m == 1.0.
    if m == 1.0 {
        return exp as f32;
    }

    let u = (m - 1.0) / (m + 1.0);
    let u2 = u * u;
    let mut u_pow = u;
    let mut ln_m = 0.0;
    let mut i = 0u32;
    while i < 8 {
        ln_m += u_pow / f64::from(2 * i + 1);
        u_pow *= u2;
        i += 1;
    }
    ln_m *= 2.0;

    (f64::from(exp) + ln_m * core::f64::consts::LOG2_E) as f32
}

/// Convert IEEE 754 binary16 (half-precision float) bits to `f32` (`vfim.s` / `vh2f`).
#[inline]
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = (u32::from(bits & 0x8000)) << 16;
    let exp = u32::from((bits >> 10) & 0x1F);
    let frac = u32::from(bits & 0x03FF);

    let out_bits = if exp == 0 {
        if frac == 0 {
            sign
        } else {
            // Normalize subnormal half-float.
            let mut f = frac;
            let mut e: i32 = -14;
            while (f & 0x0400) == 0 {
                f <<= 1;
                e -= 1;
            }
            f &= 0x03FF;
            let f32_exp = ((e + 127) as u32) << 23;
            sign | f32_exp | (f << 13)
        }
    } else if exp == 31 {
        // Infinity or NaN.
        sign | 0x7F80_0000 | (frac << 13)
    } else {
        sign | ((exp + 112) << 23) | (frac << 13)
    };
    f32::from_bits(out_bits)
}

/// Convert `f32` to IEEE 754 binary16 (half-precision float) bits (`vf2h`).
#[inline]
pub fn f32_to_f16(x: f32) -> u16 {
    let bits = x.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let frac = bits & 0x007F_FFFF;

    if exp == 255 {
        // Inf or NaN.
        if frac == 0 {
            return sign | 0x7C00;
        }
        let nan_frac = ((frac >> 13) as u16).max(1);
        return sign | 0x7C00 | nan_frac;
    }

    let unbiased = exp - 127;
    if unbiased > 15 {
        // Overflow to infinity.
        return sign | 0x7C00;
    }
    if unbiased < -24 {
        // Underflow to signed zero.
        return sign;
    }
    if unbiased < -14 {
        // Subnormal half-float.
        let mant = frac | 0x0080_0000;
        let shift = (-14 - unbiased + 13) as u32;
        return sign | ((mant >> shift) as u16);
    }

    let h_exp = ((unbiased + 15) as u16) << 10;
    let h_frac = (frac >> 13) as u16;
    sign | h_exp | h_frac
}
