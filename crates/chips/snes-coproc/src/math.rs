// SPDX-License-Identifier: MIT
//! Clean-room deterministic `#![no_std]` fixed-point and integer math primitives.
//!
//! All trigonometric and root routines are computed algebraically using exact integer
//! arithmetic (zero `std` float dependencies, zero lookup dumps, bit-exact across native
//! and `wasm32` targets).

/// `1.0` in Q32 fixed-point.
const Q32_ONE: i128 = 1i128 << 32;
/// `π` in Q32 fixed-point (`round(π * 2^32)`).
const Q32_PI: i128 = 13_493_037_705;
/// `π / 6` in Q32 fixed-point (`round((π / 6) * 2^32)`).
const Q32_PI_OVER_6: i128 = 2_248_839_617;
/// `√3` in Q32 fixed-point (`round(√3 * 2^32)`).
const Q32_SQRT3: i128 = 7_439_101_574;
/// `tan(π / 12) = 2 - √3` in Q32 fixed-point.
const Q32_TAN_PI_12: i128 = 1_150_833_018;

/// Exact floor integer square root of a `u64` (`floor(sqrt(n))`).
#[inline]
pub const fn isqrt_u64(n: u64) -> u32 {
    if n < 2 {
        return n as u32;
    }
    let mut rem = n;
    let mut root: u64 = 0;
    // Highest power of 4 <= u64::MAX is 1 << 62.
    let mut bit: u64 = 1u64 << 62;
    while bit > rem {
        bit >>= 2;
    }
    while bit != 0 {
        if rem >= root + bit {
            rem -= root + bit;
            root = (root >> 1) + bit;
        } else {
            root >>= 1;
        }
        bit >>= 2;
    }
    root as u32
}

/// Exact floor integer square root of a `u32` (`floor(sqrt(n))`).
#[inline]
pub const fn isqrt_u32(n: u32) -> u16 {
    isqrt_u64(n as u64) as u16
}

/// Evaluates `sin(x)` in Q32 for `x in [0, π/4]` using degree-9 Taylor expansion.
#[inline]
const fn sin_octant_q32(x: i128) -> i128 {
    let x2 = (x * x) >> 32;
    let x3 = (x2 * x) >> 32;
    let x5 = (x3 * x2) >> 32;
    let x7 = (x5 * x2) >> 32;
    let x9 = (x7 * x2) >> 32;
    x - x3 / 6 + x5 / 120 - x7 / 5040 + x9 / 362_880
}

/// Evaluates `cos(x)` in Q32 for `x in [0, π/4]` using degree-8 Taylor expansion.
#[inline]
const fn cos_octant_q32(x: i128) -> i128 {
    let x2 = (x * x) >> 32;
    let x4 = (x2 * x2) >> 32;
    let x6 = (x4 * x2) >> 32;
    let x8 = (x6 * x2) >> 32;
    Q32_ONE - x2 / 2 + x4 / 24 - x6 / 720 + x8 / 40_320
}

/// Computes `sin(angle)` in Q30 signed fixed-point (`[-2^30, +2^30]`) where
/// `angle: u16` spans `[0, 2π)` (`0x4000` = 90°, `0x8000` = 180°, `0xC000` = 270°).
#[inline]
pub const fn sin_q30(angle: u16) -> i32 {
    let quadrant = angle >> 14;
    let q_angle = angle & 0x3FFF;
    // Reflect quadrants 1 and 3 so `a` is in `[0, 0x4000]` representing `[0, π/2]`.
    let a = if (quadrant & 1) != 0 {
        0x4000 - q_angle
    } else {
        q_angle
    };
    let val_q32 = if a <= 0x2000 {
        let rad = ((a as i128) * Q32_PI) / 32_768;
        sin_octant_q32(rad)
    } else {
        let comp = 0x4000 - a;
        let rad = ((comp as i128) * Q32_PI) / 32_768;
        cos_octant_q32(rad)
    };
    let mag_q30 = ((val_q32 + 2) >> 2) as i32;
    if quadrant >= 2 {
        -mag_q30
    } else {
        mag_q30
    }
}

/// Computes `cos(angle)` in Q30 signed fixed-point (`[-2^30, +2^30]`).
#[inline]
pub const fn cos_q30(angle: u16) -> i32 {
    sin_q30(angle.wrapping_add(0x4000))
}

/// Computes `sin(angle)` in DSP-1 Q15 fixed-point (`[-32767, +32767]`).
#[inline]
pub const fn sin_q15(angle: u16) -> i16 {
    let v = sin_q30(angle) as i64;
    let scaled = if v >= 0 {
        (v + (1 << 14)) >> 15
    } else {
        -((-v + (1 << 14)) >> 15)
    };
    clamp_q15(scaled)
}

/// Computes `cos(angle)` in DSP-1 Q15 fixed-point (`[-32767, +32767]`).
#[inline]
pub const fn cos_q15(angle: u16) -> i16 {
    sin_q15(angle.wrapping_add(0x4000))
}

/// Clamps an `i64` to symmetric Q15 range `[-32767, 32767]`.
#[inline]
pub const fn clamp_q15(v: i64) -> i16 {
    if v > 32_767 {
        32_767
    } else if v < -32_767 {
        -32_767
    } else {
        v as i16
    }
}

/// Clamps an `i64` to signed 16-bit range `[-32768, 32767]`.
#[inline]
pub const fn clamp_i16(v: i64) -> i16 {
    if v > 32_767 {
        32_767
    } else if v < -32_768 {
        -32_768
    } else {
        v as i16
    }
}

/// Signed Q15 multiply `((a * b) >> 15)` matching DSP-1 fractional multiplication.
#[inline]
pub const fn mul_q15(a: i16, b: i16) -> i16 {
    (((a as i32) * (b as i32)) >> 15) as i16
}

/// Signed multiply of a 16-bit value by a Q30 fixed-point value, returning clamped `i16`.
#[inline]
pub const fn mul_i16_q30(v: i16, q30: i32) -> i16 {
    let prod = (v as i64) * (q30 as i64);
    let rounded = if prod >= 0 {
        (prod + (1 << 29)) >> 30
    } else {
        -((-prod + (1 << 29)) >> 30)
    };
    clamp_i16(rounded)
}

/// Evaluates `atan(t)` in Q32 radians for `t in [0, 1]` using range reduction to `[-tan(π/12), tan(π/12)]`.
#[inline]
const fn atan_unit_q32(t: i128) -> i128 {
    let (u, offset) = if t > Q32_TAN_PI_12 {
        // atan(t) = π/6 + atan((t * √3 - 1) / (t + √3))
        let num = ((t * Q32_SQRT3) >> 32) - Q32_ONE;
        let den = t + Q32_SQRT3;
        ((num << 32) / den, Q32_PI_OVER_6)
    } else {
        (t, 0)
    };
    let u2 = (u * u) >> 32;
    let u3 = (u2 * u) >> 32;
    let u5 = (u3 * u2) >> 32;
    let u7 = (u5 * u2) >> 32;
    let u9 = (u7 * u2) >> 32;
    let u11 = (u9 * u2) >> 32;
    offset + u - u3 / 3 + u5 / 5 - u7 / 7 + u9 / 9 - u11 / 11
}

/// Computes `atan2(y, x)` as a 16-bit angle in `0..65536` representing `[0, 2π)`.
///
/// `atan2_u16(0, 1) == 0x0000`, `atan2_u16(1, 0) == 0x4000`,
/// `atan2_u16(0, -1) == 0x8000`, `atan2_u16(-1, 0) == 0xC000`.
pub const fn atan2_u16(y: i32, x: i32) -> u16 {
    if x == 0 && y == 0 {
        return 0;
    }
    if x == 0 {
        return if y > 0 { 0x4000 } else { 0xC000 };
    }
    if y == 0 {
        return if x > 0 { 0x0000 } else { 0x8000 };
    }

    let ax = (x as i64).abs() as i128;
    let ay = (y as i64).abs() as i128;

    let first_quad_angle: u16 = if ay <= ax {
        let t = (ay << 32) / ax;
        let rad = atan_unit_q32(t);
        ((rad * 32_768 + (Q32_PI / 2)) / Q32_PI) as u16
    } else {
        let t = (ax << 32) / ay;
        let rad = atan_unit_q32(t);
        let a = ((rad * 32_768 + (Q32_PI / 2)) / Q32_PI) as u16;
        0x4000u16.wrapping_sub(a)
    };

    match (x >= 0, y >= 0) {
        (true, true) => first_quad_angle,
        (false, true) => 0x8000u16.wrapping_sub(first_quad_angle),
        (false, false) => 0x8000u16.wrapping_add(first_quad_angle),
        (true, false) => 0u16.wrapping_sub(first_quad_angle),
    }
}

/// Computes `atan2(y, x)` as a signed 16-bit angle (`[-32768, 32767]`).
#[inline]
pub const fn atan2_i16(y: i32, x: i32) -> i16 {
    atan2_u16(y, x) as i16
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_isqrt_exact_and_boundaries() {
        assert_eq!(isqrt_u32(0), 0);
        assert_eq!(isqrt_u32(1), 1);
        assert_eq!(isqrt_u32(2), 1);
        assert_eq!(isqrt_u32(4), 2);
        assert_eq!(isqrt_u32(65_535), 255);
        assert_eq!(isqrt_u32(65_536), 256);
        assert_eq!(isqrt_u64(u64::MAX), u32::MAX);
        assert_eq!(isqrt_u64(1_000_000_000_000), 1_000_000);
    }

    #[test]
    fn test_trig_cardinal_and_octants() {
        assert_eq!(sin_q15(0x0000), 0);
        assert_eq!(cos_q15(0x0000), 32_767);
        assert_eq!(sin_q15(0x4000), 32_767);
        assert_eq!(cos_q15(0x4000), 0);
        assert_eq!(sin_q15(0x8000), 0);
        assert_eq!(cos_q15(0x8000), -32_767);
        assert_eq!(sin_q15(0xC000), -32_767);
        assert_eq!(cos_q15(0xC000), 0);

        // 45 degrees: sin = cos = sqrt(2)/2 * 32768 = 23170.47
        assert!((sin_q15(0x2000) - 23_170).abs() <= 1);
        assert!((cos_q15(0x2000) - 23_170).abs() <= 1);

        // 30 degrees (0x1555): sin = 0.5 (16384), cos = sqrt(3)/2 (28378)
        assert!((sin_q15(0x1555) - 16_384).abs() <= 2);
        assert!((cos_q15(0x1555) - 28_378).abs() <= 2);
    }

    #[test]
    fn test_atan2_all_quadrants() {
        assert_eq!(atan2_u16(0, 100), 0x0000);
        assert_eq!(atan2_u16(100, 0), 0x4000);
        assert_eq!(atan2_u16(0, -100), 0x8000);
        assert_eq!(atan2_u16(-100, 0), 0xC000);
        assert!((atan2_u16(100, 100) as i32 - 0x2000).abs() <= 1);
        assert!((atan2_u16(100, -100) as i32 - 0x6000).abs() <= 1);
        assert!((atan2_u16(-100, -100) as i32 - 0xA000).abs() <= 1);
        assert!((atan2_u16(-100, 100) as i32 - 0xE000).abs() <= 1);
    }
}
