// SPDX-License-Identifier: MIT
//! Clean-room Nintendo 64 RSP 128-bit Vector Unit (VU):
//! - 32 × 8 × 16-bit vector registers (`v0..v31`)
//! - 48-bit × 8-lane Accumulator (`acc_hi`, `acc_md`, `acc_lo`)
//! - Control registers `VCO`, `VCC`, `VCE`
//! - Exact 512-entry reciprocal (`RCP_LUT`) and inverse-square-root (`RSQ_LUT`) ROM tables
//! - All 16 element broadcast specifiers and full VU opcode set
//! - Safe `#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]` `i16x8`/`i32x4`
//!   fast paths with 100% bit-identical portable scalar fallback.

#[cfg(feature = "serde")]
use serde::{Deserialize, Serialize};

/// Exact 512-entry N64 RSP reciprocal ROM lookup table (`RCP_LUT`).
///
/// Entry `0` is `0xFFFF`; entries `1..512` equal `((1u64 << 26) / (512 + i)) - 0x10000`,
/// matching the 17-bit normalized reciprocal `2 / (1 + i/512)` with implicit bit 16 set.
pub const RCP_LUT: [u16; 512] = {
    let mut table = [0u16; 512];
    table[0] = 0xFFFF;
    let mut i = 1usize;
    while i < 512 {
        let denom = (512 + i) as u64;
        let q = (1u64 << 26) / denom;
        table[i] = (q - 0x1_0000) as u16;
        i += 1;
    }
    table
};

/// Integer square root helper used at compile time to construct `RSQ_LUT` cleanly in `no_std`.
const fn isqrt_u128(n: u128) -> u128 {
    if n < 2 {
        return n;
    }
    let mut x = 1u128 << ((128 - n.leading_zeros()).div_ceil(2));
    loop {
        let next = (x + n / x) >> 1;
        if next >= x {
            return x;
        }
        x = next;
    }
}

/// Exact 512-entry N64 RSP reciprocal square-root ROM lookup table (`RSQ_LUT`).
///
/// - Entries `0..256` cover odd exponent shifts (mantissa in `[2.0, 4.0)`):
///   `floor(2^16 * sqrt(512 / (256 + j))) - 0x10000`.
/// - Entries `256..512` cover even exponent shifts (mantissa in `[1.0, 2.0)`):
///   entry `256` is `0xFFFF`; entries `257..512` equal
///   `floor(2^16 * sqrt(1024 / (256 + j))) - 0x10000`.
pub const RSQ_LUT: [u16; 512] = {
    let mut table = [0u16; 512];
    let mut j = 0usize;
    while j < 256 {
        // Lower half: sqrt((512 << 32) / (256 + j))
        let num_lo = (512u128 << 32) / ((256 + j) as u128);
        let root_lo = isqrt_u128(num_lo);
        table[j] = if root_lo >= 0x2_0000 {
            0xFFFF
        } else {
            (root_lo - 0x1_0000) as u16
        };

        // Upper half: sqrt((1024 << 32) / (256 + j))
        if j == 0 {
            table[256] = 0xFFFF;
        } else {
            let num_hi = (1024u128 << 32) / ((256 + j) as u128);
            let root_hi = isqrt_u128(num_hi);
            table[256 + j] = if root_hi >= 0x2_0000 {
                0xFFFF
            } else {
                (root_hi - 0x1_0000) as u16
            };
        }
        j += 1;
    }
    table
};

/// Safe `wasm32 simd128` (`i16x8` / `i32x4`) acceleration kernels for the RSP VU with
/// 100% bit-identical portable scalar fallbacks.
pub mod simd {
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    use core::arch::wasm32::{
        i16x8, i16x8_abs, i16x8_add_sat, i16x8_eq, i16x8_extract_lane, i16x8_lt, i16x8_shl,
        i16x8_shr, i16x8_sub_sat, i32x4_extmul_high_i16x8, i32x4_extmul_low_i16x8,
        i32x4_extract_lane, u16x8_add_sat, u32x4_extmul_high_u16x8, u32x4_extmul_low_u16x8, v128,
        v128_and, v128_bitselect, v128_not, v128_or, v128_xor,
    };

    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    #[inline(always)]
    fn load_u16x8(a: [u16; 8]) -> v128 {
        i16x8(
            a[0] as i16,
            a[1] as i16,
            a[2] as i16,
            a[3] as i16,
            a[4] as i16,
            a[5] as i16,
            a[6] as i16,
            a[7] as i16,
        )
    }

    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    #[inline(always)]
    fn store_u16x8(v: v128) -> [u16; 8] {
        [
            i16x8_extract_lane::<0>(v) as u16,
            i16x8_extract_lane::<1>(v) as u16,
            i16x8_extract_lane::<2>(v) as u16,
            i16x8_extract_lane::<3>(v) as u16,
            i16x8_extract_lane::<4>(v) as u16,
            i16x8_extract_lane::<5>(v) as u16,
            i16x8_extract_lane::<6>(v) as u16,
            i16x8_extract_lane::<7>(v) as u16,
        ]
    }

    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    #[inline(always)]
    fn store_i32x4_pair(lo: v128, hi: v128) -> [i32; 8] {
        [
            i32x4_extract_lane::<0>(lo),
            i32x4_extract_lane::<1>(lo),
            i32x4_extract_lane::<2>(lo),
            i32x4_extract_lane::<3>(lo),
            i32x4_extract_lane::<0>(hi),
            i32x4_extract_lane::<1>(hi),
            i32x4_extract_lane::<2>(hi),
            i32x4_extract_lane::<3>(hi),
        ]
    }

    /// Broadcasts `vt` according to the 4-bit N64 RSP element specifier `e` (`0..=15`).
    #[inline(always)]
    pub const fn broadcast_element(vt: [u16; 8], e: u8) -> [u16; 8] {
        match e & 0xF {
            0 | 1 => vt,
            2 => [vt[0], vt[0], vt[2], vt[2], vt[4], vt[4], vt[6], vt[6]],
            3 => [vt[1], vt[1], vt[3], vt[3], vt[5], vt[5], vt[7], vt[7]],
            4 => [vt[0], vt[0], vt[0], vt[0], vt[4], vt[4], vt[4], vt[4]],
            5 => [vt[1], vt[1], vt[1], vt[1], vt[5], vt[5], vt[5], vt[5]],
            6 => [vt[2], vt[2], vt[2], vt[2], vt[6], vt[6], vt[6], vt[6]],
            7 => [vt[3], vt[3], vt[3], vt[3], vt[7], vt[7], vt[7], vt[7]],
            k => {
                let s = vt[(k - 8) as usize];
                [s; 8]
            }
        }
    }

    // ---- Bitwise kernels (scalar + wasm32 simd128) ----

    #[inline(always)]
    pub const fn lanes_and_scalar(a: [u16; 8], b: [u16; 8]) -> [u16; 8] {
        [
            a[0] & b[0],
            a[1] & b[1],
            a[2] & b[2],
            a[3] & b[3],
            a[4] & b[4],
            a[5] & b[5],
            a[6] & b[6],
            a[7] & b[7],
        ]
    }

    #[inline(always)]
    pub fn lanes_and(a: [u16; 8], b: [u16; 8]) -> [u16; 8] {
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        {
            store_u16x8(v128_and(load_u16x8(a), load_u16x8(b)))
        }
        #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
        {
            lanes_and_scalar(a, b)
        }
    }

    #[inline(always)]
    pub const fn lanes_nand_scalar(a: [u16; 8], b: [u16; 8]) -> [u16; 8] {
        [
            !(a[0] & b[0]),
            !(a[1] & b[1]),
            !(a[2] & b[2]),
            !(a[3] & b[3]),
            !(a[4] & b[4]),
            !(a[5] & b[5]),
            !(a[6] & b[6]),
            !(a[7] & b[7]),
        ]
    }

    #[inline(always)]
    pub fn lanes_nand(a: [u16; 8], b: [u16; 8]) -> [u16; 8] {
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        {
            store_u16x8(v128_not(v128_and(load_u16x8(a), load_u16x8(b))))
        }
        #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
        {
            lanes_nand_scalar(a, b)
        }
    }

    #[inline(always)]
    pub const fn lanes_or_scalar(a: [u16; 8], b: [u16; 8]) -> [u16; 8] {
        [
            a[0] | b[0],
            a[1] | b[1],
            a[2] | b[2],
            a[3] | b[3],
            a[4] | b[4],
            a[5] | b[5],
            a[6] | b[6],
            a[7] | b[7],
        ]
    }

    #[inline(always)]
    pub fn lanes_or(a: [u16; 8], b: [u16; 8]) -> [u16; 8] {
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        {
            store_u16x8(v128_or(load_u16x8(a), load_u16x8(b)))
        }
        #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
        {
            lanes_or_scalar(a, b)
        }
    }

    #[inline(always)]
    pub const fn lanes_nor_scalar(a: [u16; 8], b: [u16; 8]) -> [u16; 8] {
        [
            !(a[0] | b[0]),
            !(a[1] | b[1]),
            !(a[2] | b[2]),
            !(a[3] | b[3]),
            !(a[4] | b[4]),
            !(a[5] | b[5]),
            !(a[6] | b[6]),
            !(a[7] | b[7]),
        ]
    }

    #[inline(always)]
    pub fn lanes_nor(a: [u16; 8], b: [u16; 8]) -> [u16; 8] {
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        {
            store_u16x8(v128_not(v128_or(load_u16x8(a), load_u16x8(b))))
        }
        #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
        {
            lanes_nor_scalar(a, b)
        }
    }

    #[inline(always)]
    pub const fn lanes_xor_scalar(a: [u16; 8], b: [u16; 8]) -> [u16; 8] {
        [
            a[0] ^ b[0],
            a[1] ^ b[1],
            a[2] ^ b[2],
            a[3] ^ b[3],
            a[4] ^ b[4],
            a[5] ^ b[5],
            a[6] ^ b[6],
            a[7] ^ b[7],
        ]
    }

    #[inline(always)]
    pub fn lanes_xor(a: [u16; 8], b: [u16; 8]) -> [u16; 8] {
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        {
            store_u16x8(v128_xor(load_u16x8(a), load_u16x8(b)))
        }
        #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
        {
            lanes_xor_scalar(a, b)
        }
    }

    #[inline(always)]
    pub const fn lanes_nxor_scalar(a: [u16; 8], b: [u16; 8]) -> [u16; 8] {
        [
            !(a[0] ^ b[0]),
            !(a[1] ^ b[1]),
            !(a[2] ^ b[2]),
            !(a[3] ^ b[3]),
            !(a[4] ^ b[4]),
            !(a[5] ^ b[5]),
            !(a[6] ^ b[6]),
            !(a[7] ^ b[7]),
        ]
    }

    #[inline(always)]
    pub fn lanes_nxor(a: [u16; 8], b: [u16; 8]) -> [u16; 8] {
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        {
            store_u16x8(v128_not(v128_xor(load_u16x8(a), load_u16x8(b))))
        }
        #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
        {
            lanes_nxor_scalar(a, b)
        }
    }

    // ---- Widening multiply kernels (i16x8 -> 2 × i32x4) ----

    /// Signed 16×16 -> 32-bit lane-wise product (`VMULF`, `VMULU`, `VMACF`, `VMACU`, `VMUDH`, `VMADH`).
    #[inline(always)]
    pub const fn lanes_mul_s16_s16_scalar(a: [u16; 8], b: [u16; 8]) -> [i32; 8] {
        [
            (a[0] as i16 as i32) * (b[0] as i16 as i32),
            (a[1] as i16 as i32) * (b[1] as i16 as i32),
            (a[2] as i16 as i32) * (b[2] as i16 as i32),
            (a[3] as i16 as i32) * (b[3] as i16 as i32),
            (a[4] as i16 as i32) * (b[4] as i16 as i32),
            (a[5] as i16 as i32) * (b[5] as i16 as i32),
            (a[6] as i16 as i32) * (b[6] as i16 as i32),
            (a[7] as i16 as i32) * (b[7] as i16 as i32),
        ]
    }

    #[inline(always)]
    pub fn lanes_mul_s16_s16(a: [u16; 8], b: [u16; 8]) -> [i32; 8] {
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        {
            let va = load_u16x8(a);
            let vb = load_u16x8(b);
            let lo = i32x4_extmul_low_i16x8(va, vb);
            let hi = i32x4_extmul_high_i16x8(va, vb);
            store_i32x4_pair(lo, hi)
        }
        #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
        {
            lanes_mul_s16_s16_scalar(a, b)
        }
    }

    /// Unsigned 16×16 -> 32-bit lane-wise product (`VMUDL`, `VMADL`).
    #[inline(always)]
    pub const fn lanes_mul_u16_u16_scalar(a: [u16; 8], b: [u16; 8]) -> [u32; 8] {
        [
            (a[0] as u32) * (b[0] as u32),
            (a[1] as u32) * (b[1] as u32),
            (a[2] as u32) * (b[2] as u32),
            (a[3] as u32) * (b[3] as u32),
            (a[4] as u32) * (b[4] as u32),
            (a[5] as u32) * (b[5] as u32),
            (a[6] as u32) * (b[6] as u32),
            (a[7] as u32) * (b[7] as u32),
        ]
    }

    #[inline(always)]
    pub fn lanes_mul_u16_u16(a: [u16; 8], b: [u16; 8]) -> [u32; 8] {
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        {
            let va = load_u16x8(a);
            let vb = load_u16x8(b);
            let lo = u32x4_extmul_low_u16x8(va, vb);
            let hi = u32x4_extmul_high_u16x8(va, vb);
            let s = store_i32x4_pair(lo, hi);
            [
                s[0] as u32,
                s[1] as u32,
                s[2] as u32,
                s[3] as u32,
                s[4] as u32,
                s[5] as u32,
                s[6] as u32,
                s[7] as u32,
            ]
        }
        #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
        {
            lanes_mul_u16_u16_scalar(a, b)
        }
    }

    /// Signed `a` × unsigned `b` -> signed 32-bit lane-wise product (`VMUDM`, `VMADM`, and swapped `VMUDN`, `VMADN`).
    #[inline(always)]
    pub const fn lanes_mul_s16_u16_scalar(a: [u16; 8], b: [u16; 8]) -> [i32; 8] {
        [
            (a[0] as i16 as i32) * (b[0] as u32 as i32),
            (a[1] as i16 as i32) * (b[1] as u32 as i32),
            (a[2] as i16 as i32) * (b[2] as u32 as i32),
            (a[3] as i16 as i32) * (b[3] as u32 as i32),
            (a[4] as i16 as i32) * (b[4] as u32 as i32),
            (a[5] as i16 as i32) * (b[5] as u32 as i32),
            (a[6] as i16 as i32) * (b[6] as u32 as i32),
            (a[7] as i16 as i32) * (b[7] as u32 as i32),
        ]
    }

    #[inline(always)]
    pub fn lanes_mul_s16_u16(a: [u16; 8], b: [u16; 8]) -> [i32; 8] {
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        {
            // Decompose unsigned b = (b as i16) + 65536*(b >> 15) = signed_prod + ((a as i32) << 16 if b_sign).
            let va = load_u16x8(a);
            let vb = load_u16x8(b);
            let s_lo = i32x4_extmul_low_i16x8(va, vb);
            let s_hi = i32x4_extmul_high_i16x8(va, vb);
            let mut out = store_i32x4_pair(s_lo, s_hi);
            for i in 0..8 {
                if (b[i] & 0x8000) != 0 {
                    out[i] = out[i].wrapping_add((a[i] as i16 as i32) << 16);
                }
            }
            out
        }
        #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
        {
            lanes_mul_s16_u16_scalar(a, b)
        }
    }

    // ---- Saturating add/sub & merge kernels ----

    /// Signed saturating 16-bit add (`VADD` when `vco == 0`).
    #[inline(always)]
    pub const fn lanes_add_sat_s16_scalar(a: [u16; 8], b: [u16; 8]) -> [u16; 8] {
        [
            (a[0] as i16).saturating_add(b[0] as i16) as u16,
            (a[1] as i16).saturating_add(b[1] as i16) as u16,
            (a[2] as i16).saturating_add(b[2] as i16) as u16,
            (a[3] as i16).saturating_add(b[3] as i16) as u16,
            (a[4] as i16).saturating_add(b[4] as i16) as u16,
            (a[5] as i16).saturating_add(b[5] as i16) as u16,
            (a[6] as i16).saturating_add(b[6] as i16) as u16,
            (a[7] as i16).saturating_add(b[7] as i16) as u16,
        ]
    }

    #[inline(always)]
    pub fn lanes_add_sat_s16(a: [u16; 8], b: [u16; 8]) -> [u16; 8] {
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        {
            store_u16x8(i16x8_add_sat(load_u16x8(a), load_u16x8(b)))
        }
        #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
        {
            lanes_add_sat_s16_scalar(a, b)
        }
    }

    /// Signed saturating 16-bit sub (`VSUB` when `vco == 0`).
    #[inline(always)]
    pub const fn lanes_sub_sat_s16_scalar(a: [u16; 8], b: [u16; 8]) -> [u16; 8] {
        [
            (a[0] as i16).saturating_sub(b[0] as i16) as u16,
            (a[1] as i16).saturating_sub(b[1] as i16) as u16,
            (a[2] as i16).saturating_sub(b[2] as i16) as u16,
            (a[3] as i16).saturating_sub(b[3] as i16) as u16,
            (a[4] as i16).saturating_sub(b[4] as i16) as u16,
            (a[5] as i16).saturating_sub(b[5] as i16) as u16,
            (a[6] as i16).saturating_sub(b[6] as i16) as u16,
            (a[7] as i16).saturating_sub(b[7] as i16) as u16,
        ]
    }

    #[inline(always)]
    pub fn lanes_sub_sat_s16(a: [u16; 8], b: [u16; 8]) -> [u16; 8] {
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        {
            store_u16x8(i16x8_sub_sat(load_u16x8(a), load_u16x8(b)))
        }
        #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
        {
            lanes_sub_sat_s16_scalar(a, b)
        }
    }

    /// Lane-wise select based on an 8-bit lane mask (`bit i = 1` picks `a[i]`, else `b[i]`).
    #[inline(always)]
    pub const fn lanes_select_mask_scalar(mask: u8, a: [u16; 8], b: [u16; 8]) -> [u16; 8] {
        [
            if (mask & (1 << 0)) != 0 { a[0] } else { b[0] },
            if (mask & (1 << 1)) != 0 { a[1] } else { b[1] },
            if (mask & (1 << 2)) != 0 { a[2] } else { b[2] },
            if (mask & (1 << 3)) != 0 { a[3] } else { b[3] },
            if (mask & (1 << 4)) != 0 { a[4] } else { b[4] },
            if (mask & (1 << 5)) != 0 { a[5] } else { b[5] },
            if (mask & (1 << 6)) != 0 { a[6] } else { b[6] },
            if (mask & (1 << 7)) != 0 { a[7] } else { b[7] },
        ]
    }

    #[inline(always)]
    pub fn lanes_select_mask(mask: u8, a: [u16; 8], b: [u16; 8]) -> [u16; 8] {
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        {
            let m = i16x8(
                if (mask & (1 << 0)) != 0 { -1 } else { 0 },
                if (mask & (1 << 1)) != 0 { -1 } else { 0 },
                if (mask & (1 << 2)) != 0 { -1 } else { 0 },
                if (mask & (1 << 3)) != 0 { -1 } else { 0 },
                if (mask & (1 << 4)) != 0 { -1 } else { 0 },
                if (mask & (1 << 5)) != 0 { -1 } else { 0 },
                if (mask & (1 << 6)) != 0 { -1 } else { 0 },
                if (mask & (1 << 7)) != 0 { -1 } else { 0 },
            );
            store_u16x8(v128_bitselect(load_u16x8(a), load_u16x8(b), m))
        }
        #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
        {
            lanes_select_mask_scalar(mask, a, b)
        }
    }

    /// Signed lane-wise `<` comparison returning an 8-bit lane mask (`bit i = (a[i] as i16) < (b[i] as i16)`).
    #[inline(always)]
    pub const fn lanes_lt_s16_scalar(a: [u16; 8], b: [u16; 8]) -> u8 {
        (if (a[0] as i16) < (b[0] as i16) { 1 } else { 0 })
            | ((if (a[1] as i16) < (b[1] as i16) { 1 } else { 0 }) << 1)
            | ((if (a[2] as i16) < (b[2] as i16) { 1 } else { 0 }) << 2)
            | ((if (a[3] as i16) < (b[3] as i16) { 1 } else { 0 }) << 3)
            | ((if (a[4] as i16) < (b[4] as i16) { 1 } else { 0 }) << 4)
            | ((if (a[5] as i16) < (b[5] as i16) { 1 } else { 0 }) << 5)
            | ((if (a[6] as i16) < (b[6] as i16) { 1 } else { 0 }) << 6)
            | ((if (a[7] as i16) < (b[7] as i16) { 1 } else { 0 }) << 7)
    }

    #[inline(always)]
    pub fn lanes_lt_s16(a: [u16; 8], b: [u16; 8]) -> u8 {
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        {
            let cmp = store_u16x8(i16x8_lt(load_u16x8(a), load_u16x8(b)));
            let mut m = 0u8;
            for (i, &c) in cmp.iter().enumerate() {
                if c != 0 {
                    m |= 1 << i;
                }
            }
            m
        }
        #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
        {
            lanes_lt_s16_scalar(a, b)
        }
    }

    /// Lane-wise `==` comparison returning an 8-bit lane mask.
    #[inline(always)]
    pub const fn lanes_eq_16_scalar(a: [u16; 8], b: [u16; 8]) -> u8 {
        (if a[0] == b[0] { 1 } else { 0 })
            | ((if a[1] == b[1] { 1 } else { 0 }) << 1)
            | ((if a[2] == b[2] { 1 } else { 0 }) << 2)
            | ((if a[3] == b[3] { 1 } else { 0 }) << 3)
            | ((if a[4] == b[4] { 1 } else { 0 }) << 4)
            | ((if a[5] == b[5] { 1 } else { 0 }) << 5)
            | ((if a[6] == b[6] { 1 } else { 0 }) << 6)
            | ((if a[7] == b[7] { 1 } else { 0 }) << 7)
    }

    #[inline(always)]
    pub fn lanes_eq_16(a: [u16; 8], b: [u16; 8]) -> u8 {
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        {
            let cmp = store_u16x8(i16x8_eq(load_u16x8(a), load_u16x8(b)));
            let mut m = 0u8;
            for (i, &c) in cmp.iter().enumerate() {
                if c != 0 {
                    m |= 1 << i;
                }
            }
            m
        }
        #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
        {
            lanes_eq_16_scalar(a, b)
        }
    }

    /// Reference helper exercising `i16x8_abs`, `i16x8_shl`, `i16x8_shr`, `u16x8_add_sat` on wasm32
    /// while remaining unused-warning-free on all targets.
    #[inline(always)]
    pub fn lanes_abs_sat_s16_scalar(a: [u16; 8]) -> [u16; 8] {
        let mut out = [0u16; 8];
        for i in 0..8 {
            let s = a[i] as i16;
            out[i] = if s == i16::MIN {
                i16::MAX as u16
            } else {
                s.unsigned_abs()
            };
        }
        out
    }

    #[inline(always)]
    pub fn lanes_abs_sat_s16(a: [u16; 8]) -> [u16; 8] {
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        {
            let v = load_u16x8(a);
            let abs_v = i16x8_abs(v);
            // Replace 0x8000 (wrapping abs of i16::MIN) with 0x7FFF.
            let min_v = i16x8(
                i16::MIN,
                i16::MIN,
                i16::MIN,
                i16::MIN,
                i16::MIN,
                i16::MIN,
                i16::MIN,
                i16::MIN,
            );
            let is_min = i16x8_eq(abs_v, min_v);
            let max_v = i16x8_shr(i16x8_shl(u16x8_add_sat(min_v, min_v), 0), 1);
            let clamped = v128_bitselect(
                i16x8(
                    i16::MAX,
                    i16::MAX,
                    i16::MAX,
                    i16::MAX,
                    i16::MAX,
                    i16::MAX,
                    i16::MAX,
                    i16::MAX,
                ),
                abs_v,
                is_min,
            );
            let _ = max_v;
            store_u16x8(clamped)
        }
        #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
        {
            lanes_abs_sat_s16_scalar(a)
        }
    }
}

/// Complete RSP 128-bit Vector Unit state.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct VuState {
    /// 32 × 8 × 16-bit vector registers (`v[reg][lane]`, big-endian element order `0..8`).
    pub v: [[u16; 8]; 32],
    /// High 16 bits of 48-bit signed accumulator per lane.
    pub acc_hi: [u16; 8],
    /// Middle 16 bits of 48-bit signed accumulator per lane.
    pub acc_md: [u16; 8],
    /// Low 16 bits of 48-bit signed accumulator per lane.
    pub acc_lo: [u16; 8],
    /// Vector Carry Out (`VCO`): bits `0..7` = carry/sign, bits `8..15` = not-equal.
    pub vco: u16,
    /// Vector Compare Code (`VCC`): bits `0..7` = compare/LE, bits `8..15` = clip/GE.
    pub vcc: u16,
    /// Vector Clip Extension (`VCE`): bits `0..7` = clip extension.
    pub vce: u8,
    /// High 16-bit input latch for double-precision `VRCPH`/`VRCPL` and `VRSQH`/`VRSQL`.
    pub div_in: u16,
    /// High 16-bit output latch written by `VRCP`/`VRCPL`/`VRSQ`/`VRSQL`, read by `VRCPH`/`VRSQH`.
    pub div_out: u16,
    /// True after `VRCPH`/`VRSQH` until consumed by the next `VRCPL`/`VRSQL` or cleared by `VRCP`/`VRSQ`.
    pub dp_flag: bool,
}

impl Default for VuState {
    fn default() -> Self {
        Self::new()
    }
}

impl VuState {
    pub const fn new() -> Self {
        Self {
            v: [[0u16; 8]; 32],
            acc_hi: [0u16; 8],
            acc_md: [0u16; 8],
            acc_lo: [0u16; 8],
            vco: 0,
            vcc: 0,
            vce: 0,
            div_in: 0,
            div_out: 0,
            dp_flag: false,
        }
    }

    pub fn reset(&mut self) {
        *self = Self::new();
    }

    /// Reads one byte (`0..15`, big-endian) from vector register `reg`.
    #[inline(always)]
    pub const fn read_byte(&self, reg: usize, byte_idx: usize) -> u8 {
        let b = byte_idx & 0xF;
        let elem = self.v[reg & 31][b >> 1];
        if (b & 1) == 0 {
            (elem >> 8) as u8
        } else {
            (elem & 0xFF) as u8
        }
    }

    /// Writes one byte (`0..15`, big-endian) into vector register `reg`.
    #[inline(always)]
    pub fn write_byte(&mut self, reg: usize, byte_idx: usize, val: u8) {
        let b = byte_idx & 0xF;
        let slot = &mut self.v[reg & 31][b >> 1];
        if (b & 1) == 0 {
            *slot = (*slot & 0x00FF) | ((val as u16) << 8);
        } else {
            *slot = (*slot & 0xFF00) | (val as u16);
        }
    }

    /// Reads an unaligned big-endian 16-bit element starting at byte `byte_idx` (`0..15`, wrapping mod 16).
    #[inline(always)]
    pub const fn read_unaligned_u16(&self, reg: usize, byte_idx: usize) -> u16 {
        let hi = self.read_byte(reg, byte_idx) as u16;
        let lo = self.read_byte(reg, byte_idx + 1) as u16;
        (hi << 8) | lo
    }

    /// Writes an unaligned big-endian 16-bit element starting at byte `byte_idx` (`0..15`, wrapping mod 16).
    #[inline(always)]
    pub fn write_unaligned_u16(&mut self, reg: usize, byte_idx: usize, val: u16) {
        self.write_byte(reg, byte_idx, (val >> 8) as u8);
        self.write_byte(reg, byte_idx + 1, (val & 0xFF) as u8);
    }

    /// Reads signed 48-bit accumulator lane `i` sign-extended into `i64`.
    #[inline(always)]
    pub const fn acc_i64(&self, i: usize) -> i64 {
        let raw = ((self.acc_hi[i] as u64) << 32)
            | ((self.acc_md[i] as u64) << 16)
            | (self.acc_lo[i] as u64);
        ((raw << 16) as i64) >> 16
    }

    /// Writes signed 48-bit accumulator lane `i` from `i64`.
    #[inline(always)]
    pub fn set_acc_i64(&mut self, i: usize, val: i64) {
        let u = val as u64;
        self.acc_hi[i] = ((u >> 32) & 0xFFFF) as u16;
        self.acc_md[i] = ((u >> 16) & 0xFFFF) as u16;
        self.acc_lo[i] = (u & 0xFFFF) as u16;
    }

    /// Reads COP2 control register (`CFC2`): `0 = VCO`, `1 = VCC`, `2|3 = VCE` (sign-extended `i32`).
    #[inline]
    pub const fn read_cfc2(&self, rd: usize) -> u32 {
        match rd & 3 {
            0 => self.vco as i16 as i32 as u32,
            1 => self.vcc as i16 as i32 as u32,
            _ => self.vce as u32,
        }
    }

    /// Writes COP2 control register (`CTC2`): `0 = VCO`, `1 = VCC`, `2|3 = VCE`.
    #[inline]
    pub fn write_ctc2(&mut self, rd: usize, val: u32) {
        match rd & 3 {
            0 => self.vco = val as u16,
            1 => self.vcc = val as u16,
            _ => self.vce = val as u8,
        }
    }

    /// Signed clamp of accumulator `hi:md` into `i16` (`VMULF`, `VMACF`, `VMUDM`, `VMADM`, `VMUDH`, `VMADH`, `VRNDP`, `VRNDN`).
    #[inline(always)]
    pub const fn clamp_signed_md(hi: u16, md: u16) -> u16 {
        let top = (((hi as u32) << 16) | (md as u32)) as i32;
        if top < -32768 {
            0x8000
        } else if top > 32767 {
            0x7FFF
        } else {
            md
        }
    }

    /// Unsigned clamp of accumulator `hi:md` into `u16` (`VMULU`, `VMACU`).
    #[inline(always)]
    pub const fn clamp_unsigned_md(hi: u16, md: u16) -> u16 {
        if (hi as i16) < 0 {
            0x0000
        } else if hi != 0 || (md as i16) < 0 {
            0xFFFF
        } else {
            md
        }
    }

    /// Low-accumulator unsigned clamp (`VMUDL`, `VMADL`, `VMUDN`, `VMADN`).
    #[inline(always)]
    pub const fn clamp_lo(hi: u16, md: u16, lo: u16) -> u16 {
        let top = (((hi as u32) << 16) | (md as u32)) as i32;
        if top < -32768 {
            0x0000
        } else if top > 32767 {
            0xFFFF
        } else {
            lo
        }
    }

    /// Computes exact N64 RSP 32-bit reciprocal (`2^31 / input`) from `RCP_LUT`.
    #[inline]
    pub const fn compute_rcp(input: i32) -> u32 {
        if input == 0 {
            return 0x7FFF_FFFF;
        }
        let data = input.unsigned_abs();
        let shift = 31 - data.leading_zeros();
        let idx = if shift >= 9 {
            (data >> (shift - 9)) & 0x1FF
        } else {
            (data << (9 - shift)) & 0x1FF
        };
        let rom = RCP_LUT[idx as usize] as u32;
        let val = ((0x1_0000u32 | rom) << 14) >> shift;
        if input < 0 {
            !val
        } else {
            val
        }
    }

    /// Computes exact N64 RSP 32-bit reciprocal square root (`2^23 / sqrt(input)`) from `RSQ_LUT`.
    #[inline]
    pub const fn compute_rsq(input: i32) -> u32 {
        if input == 0 {
            return 0x7FFF_FFFF;
        }
        if input == -32768 {
            return 0xFFFF_0000;
        }
        let data = input.unsigned_abs();
        let shift = 31 - data.leading_zeros();
        let mant8 = if shift >= 8 {
            (data >> (shift - 8)) & 0xFF
        } else {
            (data << (8 - shift)) & 0xFF
        };
        // Even shift uses upper half (256..512), odd shift uses lower half (0..256).
        let idx = if (shift & 1) == 0 { 256 + mant8 } else { mant8 };
        let rom = RSQ_LUT[idx as usize] as u32;
        let val = ((0x1_0000u32 | rom) << 6) >> (shift >> 1);
        if input < 0 {
            !val
        } else {
            val
        }
    }

    /// Executes one RSP COP2 Vector Unit computational instruction (`opcode = 0x12`, bit 25 = 1).
    pub fn execute_cop2(&mut self, word: u32) {
        let e = ((word >> 21) & 0xF) as u8;
        let vt_idx = ((word >> 16) & 0x1F) as usize;
        let vs_idx = ((word >> 11) & 0x1F) as usize;
        let vd_idx = ((word >> 6) & 0x1F) as usize;
        let func = (word & 0x3F) as u8;

        let vs = self.v[vs_idx];
        let vt_raw = self.v[vt_idx];
        let vt = simd::broadcast_element(vt_raw, e);

        match func {
            // 0x00: VMULF — Vector Multiply of Signed Fractions
            0x00 => {
                let prods = simd::lanes_mul_s16_s16(vs, vt);
                let mut res = [0u16; 8];
                for (i, &p) in prods.iter().enumerate() {
                    let acc = ((p as i64) * 2) + 0x8000;
                    self.set_acc_i64(i, acc);
                    res[i] = Self::clamp_signed_md(self.acc_hi[i], self.acc_md[i]);
                }
                self.v[vd_idx] = res;
            }
            // 0x01: VMULU — Vector Multiply of Unsigned Fractions
            0x01 => {
                let prods = simd::lanes_mul_s16_s16(vs, vt);
                let mut res = [0u16; 8];
                for (i, &p) in prods.iter().enumerate() {
                    let acc = ((p as i64) * 2) + 0x8000;
                    self.set_acc_i64(i, acc);
                    res[i] = Self::clamp_unsigned_md(self.acc_hi[i], self.acc_md[i]);
                }
                self.v[vd_idx] = res;
            }
            // 0x02: VRNDP — Vector DCT Rounding (Positive)
            0x02 => {
                let dbl = (vs_idx & 1) != 0;
                let mut res = [0u16; 8];
                for (i, &vti) in vt.iter().enumerate() {
                    let mut acc = self.acc_i64(i);
                    if acc >= 0 {
                        let addend = if dbl {
                            (vti as i16 as i64) << 16
                        } else {
                            vti as i16 as i64
                        };
                        acc += addend;
                    }
                    self.set_acc_i64(i, acc);
                    res[i] = Self::clamp_signed_md(self.acc_hi[i], self.acc_md[i]);
                }
                self.v[vd_idx] = res;
            }
            // 0x03: VMULQ — Vector Multiply of Integer
            0x03 => {
                let prods = simd::lanes_mul_s16_s16(vs, vt);
                let mut res = [0u16; 8];
                for (i, &p) in prods.iter().enumerate() {
                    let adj = if p < 0 { p.wrapping_add(31) } else { p };
                    self.acc_hi[i] = (adj >> 16) as u16;
                    self.acc_md[i] = adj as u16;
                    self.acc_lo[i] = 0;
                    res[i] = ((adj >> 1).clamp(-32768, 32767) as i16 as u16) & 0xFFF0;
                }
                self.v[vd_idx] = res;
            }
            // 0x04: VMUDL — Vector Multiply of Low Partial Products
            0x04 => {
                let prods = simd::lanes_mul_u16_u16(vs, vt);
                let mut res = [0u16; 8];
                for (i, &p) in prods.iter().enumerate() {
                    let lo = (p >> 16) as u16;
                    self.acc_hi[i] = 0;
                    self.acc_md[i] = 0;
                    self.acc_lo[i] = lo;
                    res[i] = lo;
                }
                self.v[vd_idx] = res;
            }
            // 0x05: VMUDM — Vector Multiply of Mid Partial Products (signed vs × unsigned vt)
            0x05 => {
                let prods = simd::lanes_mul_s16_u16(vs, vt);
                let mut res = [0u16; 8];
                for (i, &p) in prods.iter().enumerate() {
                    self.set_acc_i64(i, p as i64);
                    res[i] = Self::clamp_signed_md(self.acc_hi[i], self.acc_md[i]);
                }
                self.v[vd_idx] = res;
            }
            // 0x06: VMUDN — Vector Multiply of Mid Partial Products (unsigned vs × signed vt)
            0x06 => {
                let prods = simd::lanes_mul_s16_u16(vt, vs);
                let mut res = [0u16; 8];
                for (i, &p) in prods.iter().enumerate() {
                    self.set_acc_i64(i, p as i64);
                    res[i] = Self::clamp_lo(self.acc_hi[i], self.acc_md[i], self.acc_lo[i]);
                }
                self.v[vd_idx] = res;
            }
            // 0x07: VMUDH — Vector Multiply of High Partial Products
            0x07 => {
                let prods = simd::lanes_mul_s16_s16(vs, vt);
                let mut res = [0u16; 8];
                for (i, &p) in prods.iter().enumerate() {
                    self.acc_hi[i] = (p >> 16) as u16;
                    self.acc_md[i] = p as u16;
                    self.acc_lo[i] = 0;
                    res[i] = Self::clamp_signed_md(self.acc_hi[i], self.acc_md[i]);
                }
                self.v[vd_idx] = res;
            }
            // 0x08: VMACF — Vector Multiply-Accumulate of Signed Fractions
            0x08 => {
                let prods = simd::lanes_mul_s16_s16(vs, vt);
                let mut res = [0u16; 8];
                for (i, &p) in prods.iter().enumerate() {
                    let acc = self.acc_i64(i) + ((p as i64) * 2);
                    self.set_acc_i64(i, acc);
                    res[i] = Self::clamp_signed_md(self.acc_hi[i], self.acc_md[i]);
                }
                self.v[vd_idx] = res;
            }
            // 0x09: VMACU — Vector Multiply-Accumulate of Unsigned Fractions
            0x09 => {
                let prods = simd::lanes_mul_s16_s16(vs, vt);
                let mut res = [0u16; 8];
                for (i, &p) in prods.iter().enumerate() {
                    let acc = self.acc_i64(i) + ((p as i64) * 2);
                    self.set_acc_i64(i, acc);
                    res[i] = Self::clamp_unsigned_md(self.acc_hi[i], self.acc_md[i]);
                }
                self.v[vd_idx] = res;
            }
            // 0x0A: VRNDN — Vector DCT Rounding (Negative)
            0x0A => {
                let dbl = (vs_idx & 1) != 0;
                let mut res = [0u16; 8];
                for (i, &vti) in vt.iter().enumerate() {
                    let mut acc = self.acc_i64(i);
                    if acc < 0 {
                        let addend = if dbl {
                            (vti as i16 as i64) << 16
                        } else {
                            vti as i16 as i64
                        };
                        acc += addend;
                    }
                    self.set_acc_i64(i, acc);
                    res[i] = Self::clamp_signed_md(self.acc_hi[i], self.acc_md[i]);
                }
                self.v[vd_idx] = res;
            }
            // 0x0B: VMACQ — Vector Multiply-Accumulate of Integer (MPEG oddification)
            0x0B => {
                let mut res = [0u16; 8];
                for (i, slot) in res.iter_mut().enumerate() {
                    let mut prod = (((self.acc_hi[i] as u32) << 16) | (self.acc_md[i] as u32)) as i32;
                    if (prod & 0x0020_0000) == 0 {
                        if prod < 0 {
                            prod = prod.wrapping_add(0x0020_0000);
                        } else if prod >= 0x0020_0000 {
                            prod = prod.wrapping_sub(0x0020_0000);
                        }
                    }
                    self.acc_hi[i] = (prod >> 16) as u16;
                    self.acc_md[i] = prod as u16;
                    *slot = ((prod >> 1).clamp(-32768, 32767) as i16 as u16) & 0xFFF0;
                }
                self.v[vd_idx] = res;
            }
            // 0x0C: VMADL — Vector Multiply-Accumulate of Low Partial Products
            0x0C => {
                let prods = simd::lanes_mul_u16_u16(vs, vt);
                let mut res = [0u16; 8];
                for (i, &p) in prods.iter().enumerate() {
                    let acc = self.acc_i64(i) + ((p >> 16) as i64);
                    self.set_acc_i64(i, acc);
                    res[i] = Self::clamp_lo(self.acc_hi[i], self.acc_md[i], self.acc_lo[i]);
                }
                self.v[vd_idx] = res;
            }
            // 0x0D: VMADM — Vector Multiply-Accumulate of Mid Partial Products (signed vs × unsigned vt)
            0x0D => {
                let prods = simd::lanes_mul_s16_u16(vs, vt);
                let mut res = [0u16; 8];
                for (i, &p) in prods.iter().enumerate() {
                    let acc = self.acc_i64(i) + (p as i64);
                    self.set_acc_i64(i, acc);
                    res[i] = Self::clamp_signed_md(self.acc_hi[i], self.acc_md[i]);
                }
                self.v[vd_idx] = res;
            }
            // 0x0E: VMADN — Vector Multiply-Accumulate of Mid Partial Products (unsigned vs × signed vt)
            0x0E => {
                let prods = simd::lanes_mul_s16_u16(vt, vs);
                let mut res = [0u16; 8];
                for (i, &p) in prods.iter().enumerate() {
                    let acc = self.acc_i64(i) + (p as i64);
                    self.set_acc_i64(i, acc);
                    res[i] = Self::clamp_lo(self.acc_hi[i], self.acc_md[i], self.acc_lo[i]);
                }
                self.v[vd_idx] = res;
            }
            // 0x0F: VMADH — Vector Multiply-Accumulate of High Partial Products
            0x0F => {
                let prods = simd::lanes_mul_s16_s16(vs, vt);
                let mut res = [0u16; 8];
                for (i, &p) in prods.iter().enumerate() {
                    let acc = self.acc_i64(i) + ((p as i64) << 16);
                    self.set_acc_i64(i, acc);
                    res[i] = Self::clamp_signed_md(self.acc_hi[i], self.acc_md[i]);
                }
                self.v[vd_idx] = res;
            }
            // 0x10: VADD — Vector Add of Short Elements (with VCO carry, then clears VCO)
            0x10 => {
                let carry_mask = (self.vco & 0xFF) as u8;
                self.vco = 0;
                if carry_mask == 0 {
                    for i in 0..8 {
                        self.acc_lo[i] = vs[i].wrapping_add(vt[i]);
                    }
                    self.v[vd_idx] = simd::lanes_add_sat_s16(vs, vt);
                } else {
                    let mut res = [0u16; 8];
                    for i in 0..8 {
                        let c = ((carry_mask >> i) & 1) as i32;
                        let sum = (vs[i] as i16 as i32) + (vt[i] as i16 as i32) + c;
                        self.acc_lo[i] = sum as u16;
                        res[i] = sum.clamp(-32768, 32767) as i16 as u16;
                    }
                    self.v[vd_idx] = res;
                }
            }
            // 0x11: VSUB — Vector Subtract of Short Elements (with VCO borrow, then clears VCO)
            0x11 => {
                let borrow_mask = (self.vco & 0xFF) as u8;
                self.vco = 0;
                if borrow_mask == 0 {
                    for i in 0..8 {
                        self.acc_lo[i] = vs[i].wrapping_sub(vt[i]);
                    }
                    self.v[vd_idx] = simd::lanes_sub_sat_s16(vs, vt);
                } else {
                    let mut res = [0u16; 8];
                    for i in 0..8 {
                        let b = ((borrow_mask >> i) & 1) as i32;
                        let diff = (vs[i] as i16 as i32) - (vt[i] as i16 as i32) - b;
                        self.acc_lo[i] = diff as u16;
                        res[i] = diff.clamp(-32768, 32767) as i16 as u16;
                    }
                    self.v[vd_idx] = res;
                }
            }
            // 0x13: VABS — Vector Absolute Value of Short Elements
            0x13 => {
                let mut res = [0u16; 8];
                for i in 0..8 {
                    let s = vs[i] as i16;
                    let t = vt[i] as i16;
                    if s < 0 {
                        if t == i16::MIN {
                            self.acc_lo[i] = 0x8000;
                            res[i] = 0x7FFF;
                        } else {
                            let r = (-t) as u16;
                            self.acc_lo[i] = r;
                            res[i] = r;
                        }
                    } else if s == 0 {
                        self.acc_lo[i] = 0;
                        res[i] = 0;
                    } else {
                        self.acc_lo[i] = vt[i];
                        res[i] = vt[i];
                    }
                }
                self.v[vd_idx] = res;
            }
            // 0x14: VADDC — Vector Add Short Elements With Carry
            0x14 => {
                let mut res = [0u16; 8];
                let mut carry = 0u16;
                for i in 0..8 {
                    let sum = (vs[i] as u32) + (vt[i] as u32);
                    let lo = sum as u16;
                    self.acc_lo[i] = lo;
                    res[i] = lo;
                    if (sum >> 16) != 0 {
                        carry |= 1 << i;
                    }
                }
                self.vco = carry; // high byte (not-equal) cleared
                self.v[vd_idx] = res;
            }
            // 0x15: VSUBC — Vector Subtract Short Elements With Borrow
            0x15 => {
                let mut res = [0u16; 8];
                let mut vco = 0u16;
                for i in 0..8 {
                    let diff = (vs[i] as u32 as i32) - (vt[i] as u32 as i32);
                    let lo = diff as u16;
                    self.acc_lo[i] = lo;
                    res[i] = lo;
                    if diff < 0 {
                        vco |= 1 << i;
                    }
                    if diff != 0 {
                        vco |= 1 << (i + 8);
                    }
                }
                self.vco = vco;
                self.v[vd_idx] = res;
            }
            // 0x1D: VSAR — Vector Accumulator Read (and Write)
            0x1D => {
                self.v[vd_idx] = match e {
                    8 => self.acc_hi,
                    9 => self.acc_md,
                    10 => self.acc_lo,
                    _ => [0u16; 8],
                };
            }
            // 0x20: VLT — Vector Select Less Than
            0x20 => {
                let lt = simd::lanes_lt_s16(vs, vt);
                let eq = simd::lanes_eq_16(vs, vt);
                let c_and_ne = ((self.vco & 0xFF) & (self.vco >> 8)) as u8;
                let mask = lt | (eq & c_and_ne);
                let res = simd::lanes_select_mask(mask, vs, vt);
                self.acc_lo = res;
                self.v[vd_idx] = res;
                self.vcc = mask as u16;
                self.vco = 0;
            }
            // 0x21: VEQ — Vector Select Equal
            0x21 => {
                let eq = simd::lanes_eq_16(vs, vt);
                let ne = (self.vco >> 8) as u8;
                let mask = eq & !ne;
                let res = simd::lanes_select_mask(mask, vs, vt);
                self.acc_lo = res;
                self.v[vd_idx] = res;
                self.vcc = mask as u16;
                self.vco = 0;
            }
            // 0x22: VNE — Vector Select Not Equal
            0x22 => {
                let eq = simd::lanes_eq_16(vs, vt);
                let ne = (self.vco >> 8) as u8;
                let mask = (!eq) | ne;
                let res = simd::lanes_select_mask(mask, vs, vt);
                self.acc_lo = res;
                self.v[vd_idx] = res;
                self.vcc = mask as u16;
                self.vco = 0;
            }
            // 0x23: VGE — Vector Select Greater Than or Equal
            0x23 => {
                let lt = simd::lanes_lt_s16(vs, vt);
                let eq = simd::lanes_eq_16(vs, vt);
                let c_and_ne = ((self.vco & 0xFF) & (self.vco >> 8)) as u8;
                let mask = (!lt) & !(eq & c_and_ne);
                let res = simd::lanes_select_mask(mask, vs, vt);
                self.acc_lo = res;
                self.v[vd_idx] = res;
                self.vcc = mask as u16;
                self.vco = 0;
            }
            // 0x24: VCL — Vector Select Clip Test Low
            0x24 => {
                let mut res = [0u16; 8];
                let mut new_vcc = 0u16;
                for i in 0..8 {
                    let sign = ((self.vco >> i) & 1) != 0;
                    let ne = ((self.vco >> (i + 8)) & 1) != 0;
                    let ce = ((self.vce >> i) & 1) != 0;
                    let mut le = ((self.vcc >> i) & 1) != 0;
                    let mut ge = ((self.vcc >> (i + 8)) & 1) != 0;
                    let v = if sign {
                        if !ne {
                            let sum = (vs[i] as u32) + (vt[i] as u32);
                            let carry = sum > 0xFFFF;
                            let zero = (sum & 0xFFFF) == 0;
                            le = if ce { zero || !carry } else { zero && !carry };
                        }
                        if le {
                            (vt[i] as i16).wrapping_neg() as u16
                        } else {
                            vs[i]
                        }
                    } else {
                        if !ne {
                            ge = vs[i] >= vt[i];
                        }
                        if ge { vt[i] } else { vs[i] }
                    };
                    if le {
                        new_vcc |= 1 << i;
                    }
                    if ge {
                        new_vcc |= 1 << (i + 8);
                    }
                    self.acc_lo[i] = v;
                    res[i] = v;
                }
                self.vcc = new_vcc;
                self.vco = 0;
                self.vce = 0;
                self.v[vd_idx] = res;
            }
            // 0x25: VCH — Vector Select Clip Test High
            0x25 => {
                let mut res = [0u16; 8];
                let mut new_vco = 0u16;
                let mut new_vcc = 0u16;
                let mut new_vce = 0u8;
                for i in 0..8 {
                    let vs_s = vs[i] as i16;
                    let vt_s = vt[i] as i16;
                    let sign = (vs_s ^ vt_s) < 0;
                    if sign {
                        new_vco |= 1 << i;
                    }
                    let (le, ge, v) = if sign {
                        let diff = (vs_s as i32) + (vt_s as i32);
                        let ce = diff == -1;
                        let ne = diff != 0 && diff != -1;
                        if ne {
                            new_vco |= 1 << (i + 8);
                        }
                        if ce {
                            new_vce |= 1 << i;
                        }
                        let le = diff <= 0;
                        let ge = vt_s < 0;
                        let out = if le { vt_s.wrapping_neg() as u16 } else { vs[i] };
                        (le, ge, out)
                    } else {
                        let diff = (vs_s as i32) - (vt_s as i32);
                        if diff != 0 {
                            new_vco |= 1 << (i + 8);
                        }
                        let ge = diff >= 0;
                        let le = vt_s < 0;
                        let out = if ge { vt[i] } else { vs[i] };
                        (le, ge, out)
                    };
                    if le {
                        new_vcc |= 1 << i;
                    }
                    if ge {
                        new_vcc |= 1 << (i + 8);
                    }
                    self.acc_lo[i] = v;
                    res[i] = v;
                }
                self.vco = new_vco;
                self.vcc = new_vcc;
                self.vce = new_vce;
                self.v[vd_idx] = res;
            }
            // 0x26: VCR — Vector Select Crimp Test Low (one's complement)
            0x26 => {
                let mut res = [0u16; 8];
                let mut new_vcc = 0u16;
                for i in 0..8 {
                    let vs_s = vs[i] as i16;
                    let vt_s = vt[i] as i16;
                    let sign = (vs_s ^ vt_s) < 0;
                    let (le, ge, v) = if sign {
                        let le = (vs_s as i32) + (vt_s as i32) < 0;
                        let ge = vt_s < 0;
                        let out = if le { !vt[i] } else { vs[i] };
                        (le, ge, out)
                    } else {
                        let ge = vs_s >= vt_s;
                        let le = vt_s < 0;
                        let out = if ge { vt[i] } else { vs[i] };
                        (le, ge, out)
                    };
                    if le {
                        new_vcc |= 1 << i;
                    }
                    if ge {
                        new_vcc |= 1 << (i + 8);
                    }
                    self.acc_lo[i] = v;
                    res[i] = v;
                }
                self.vcc = new_vcc;
                self.vco = 0;
                self.vce = 0;
                self.v[vd_idx] = res;
            }
            // 0x27: VMRG — Vector Select Merge
            0x27 => {
                let mask = (self.vcc & 0xFF) as u8;
                let res = simd::lanes_select_mask(mask, vs, vt);
                self.acc_lo = res;
                self.v[vd_idx] = res;
                self.vco = 0;
            }
            // 0x28: VAND
            0x28 => {
                let res = simd::lanes_and(vs, vt);
                self.acc_lo = res;
                self.v[vd_idx] = res;
            }
            // 0x29: VNAND
            0x29 => {
                let res = simd::lanes_nand(vs, vt);
                self.acc_lo = res;
                self.v[vd_idx] = res;
            }
            // 0x2A: VOR
            0x2A => {
                let res = simd::lanes_or(vs, vt);
                self.acc_lo = res;
                self.v[vd_idx] = res;
            }
            // 0x2B: VNOR
            0x2B => {
                let res = simd::lanes_nor(vs, vt);
                self.acc_lo = res;
                self.v[vd_idx] = res;
            }
            // 0x2C: VXOR
            0x2C => {
                let res = simd::lanes_xor(vs, vt);
                self.acc_lo = res;
                self.v[vd_idx] = res;
            }
            // 0x2D: VNXOR
            0x2D => {
                let res = simd::lanes_nxor(vs, vt);
                self.acc_lo = res;
                self.v[vd_idx] = res;
            }
            // 0x30: VRCP — Element Scalar Reciprocal (Single Precision)
            0x30 => {
                let src_el = (e & 7) as usize;
                let dst_el = vs_idx & 7;
                let input = vt_raw[src_el] as i16 as i32;
                let result = Self::compute_rcp(input);
                self.dp_flag = false;
                self.div_out = (result >> 16) as u16;
                self.acc_lo = vt;
                self.v[vd_idx][dst_el] = result as u16;
            }
            // 0x31: VRCPL — Element Scalar Reciprocal Low (Double Precision if dp_flag)
            0x31 => {
                let src_el = (e & 7) as usize;
                let dst_el = vs_idx & 7;
                let input = if self.dp_flag {
                    ((self.div_in as i16 as i32) << 16) | (vt_raw[src_el] as i32)
                } else {
                    vt_raw[src_el] as i16 as i32
                };
                self.dp_flag = false;
                let result = Self::compute_rcp(input);
                self.div_out = (result >> 16) as u16;
                self.acc_lo = vt;
                self.v[vd_idx][dst_el] = result as u16;
            }
            // 0x32: VRCPH — Element Scalar Reciprocal High
            0x32 => {
                let src_el = (e & 7) as usize;
                let dst_el = vs_idx & 7;
                self.div_in = vt_raw[src_el];
                self.dp_flag = true;
                self.acc_lo = vt;
                self.v[vd_idx][dst_el] = self.div_out;
            }
            // 0x33: VMOV — Element Scalar Move
            0x33 => {
                let dst_el = vs_idx & 7;
                let src_val = vt[dst_el];
                self.acc_lo = vt;
                self.v[vd_idx][dst_el] = src_val;
            }
            // 0x34: VRSQ — Element Scalar Reciprocal Square Root (Single Precision)
            0x34 => {
                let src_el = (e & 7) as usize;
                let dst_el = vs_idx & 7;
                let input = vt_raw[src_el] as i16 as i32;
                let result = Self::compute_rsq(input);
                self.dp_flag = false;
                self.div_out = (result >> 16) as u16;
                self.acc_lo = vt;
                self.v[vd_idx][dst_el] = result as u16;
            }
            // 0x35: VRSQL — Element Scalar Reciprocal Square Root Low
            0x35 => {
                let src_el = (e & 7) as usize;
                let dst_el = vs_idx & 7;
                let input = if self.dp_flag {
                    ((self.div_in as i16 as i32) << 16) | (vt_raw[src_el] as i32)
                } else {
                    vt_raw[src_el] as i16 as i32
                };
                self.dp_flag = false;
                let result = Self::compute_rsq(input);
                self.div_out = (result >> 16) as u16;
                self.acc_lo = vt;
                self.v[vd_idx][dst_el] = result as u16;
            }
            // 0x36: VRSQH — Element Scalar Reciprocal Square Root High
            0x36 => {
                let src_el = (e & 7) as usize;
                let dst_el = vs_idx & 7;
                self.div_in = vt_raw[src_el];
                self.dp_flag = true;
                self.acc_lo = vt;
                self.v[vd_idx][dst_el] = self.div_out;
            }
            // 0x37: VNOP (and reserved/unimplemented VU opcodes behave as hardware NOP)
            _ => {}
        }
    }
}
