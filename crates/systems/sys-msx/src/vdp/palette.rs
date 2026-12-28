// SPDX-License-Identifier: MIT
//! TMS9918A fixed palette, V9938/V9958 512-color RGB333 palette, Screen 8 GRB332 LUT, and
//! bit-exact `wasm32 + simd128` / scalar YJK & YAE (Screen 10/11/12) decoders.

/// 3-bit (`0..=7`) to 8-bit (`0..=255`) linear expansion table (`round(c * 255 / 7)`).
pub const LUT_3TO8: [u8; 8] = [0, 36, 73, 109, 146, 182, 219, 255];
/// 2-bit (`0..=3`) to 8-bit (`0..=255`) linear expansion table (`c * 85`).
pub const LUT_2TO8: [u8; 4] = [0, 85, 170, 255];

/// Canonical TMS9918A 16-color RGBA8888 palette (derived from TMS9918A datasheet Y, R-Y, B-Y levels).
pub const TMS9918A_PALETTE: [[u8; 4]; 16] = [
    [0x00, 0x00, 0x00, 0xFF], // 0: Transparent (renders as backdrop)
    [0x00, 0x00, 0x00, 0xFF], // 1: Black
    [0x21, 0xC8, 0x42, 0xFF], // 2: Medium Green
    [0x5E, 0xDC, 0x78, 0xFF], // 3: Light Green
    [0x54, 0x55, 0xED, 0xFF], // 4: Dark Blue
    [0x7D, 0x76, 0xFC, 0xFF], // 5: Light Blue
    [0xD4, 0x52, 0x4D, 0xFF], // 6: Dark Red
    [0x42, 0xEB, 0xF5, 0xFF], // 7: Cyan
    [0xFC, 0x55, 0x54, 0xFF], // 8: Medium Red
    [0xFF, 0x79, 0x78, 0xFF], // 9: Light Red
    [0xD4, 0xC1, 0x54, 0xFF], // 10: Dark Yellow
    [0xE6, 0xCE, 0x80, 0xFF], // 11: Light Yellow
    [0x21, 0xB0, 0x3B, 0xFF], // 12: Dark Green
    [0xC9, 0x5B, 0xBA, 0xFF], // 13: Magenta
    [0xCC, 0xCC, 0xCC, 0xFF], // 14: Gray
    [0xFF, 0xFF, 0xFF, 0xFF], // 15: White
];

/// Default power-on V9938 / V9958 16-entry RGB333 palette (`(R3, G3, B3)` in `0..=7`).
pub const V9938_DEFAULT_RGB333: [(u8, u8, u8); 16] = [
    (0, 0, 0), // 0: Transparent
    (0, 0, 0), // 1: Black
    (1, 6, 1), // 2: Medium Green
    (3, 7, 3), // 3: Light Green
    (1, 1, 7), // 4: Dark Blue
    (2, 3, 7), // 5: Light Blue
    (5, 1, 1), // 6: Dark Red
    (2, 6, 7), // 7: Cyan
    (7, 1, 1), // 8: Medium Red
    (7, 3, 3), // 9: Light Red
    (6, 6, 1), // 10: Dark Yellow
    (6, 6, 4), // 11: Light Yellow
    (1, 4, 1), // 12: Dark Green
    (6, 2, 5), // 13: Magenta
    (5, 5, 5), // 14: Gray
    (7, 7, 7), // 15: White
];

/// V9938 / V9958 fixed Screen 8 (G7) 16-color sprite lookup mapped to GRB332 bytes.
pub const G7_SPRITE_GRB332: [u8; 16] = [
    0x00, // 0: G=0, R=0, B=0
    0x02, // 1: G=0, R=0, B=2
    0x0C, // 2: G=0, R=3, B=0
    0x0E, // 3: G=0, R=3, B=2
    0x60, // 4: G=3, R=0, B=0
    0x62, // 5: G=3, R=0, B=2
    0x6C, // 6: G=3, R=3, B=0
    0x6E, // 7: G=3, R=3, B=2
    0x9D, // 8: G=4, R=7, B=1 (light orange)
    0x03, // 9: G=0, R=0, B=3
    0x1C, // 10: G=0, R=7, B=0
    0x1F, // 11: G=0, R=7, B=3
    0xE0, // 12: G=7, R=0, B=0
    0xE3, // 13: G=7, R=0, B=3
    0xFC, // 14: G=7, R=7, B=0
    0xFF, // 15: G=7, R=7, B=3
];

/// Converts a V9938/V9958 RGB333 triple (`0..=7` each) into RGBA8888.
#[inline(always)]
pub const fn rgb333_to_rgba(r3: u8, g3: u8, b3: u8) -> [u8; 4] {
    [
        LUT_3TO8[(r3 & 7) as usize],
        LUT_3TO8[(g3 & 7) as usize],
        LUT_3TO8[(b3 & 7) as usize],
        0xFF,
    ]
}

/// Converts a Screen 8 (G7) byte (`G2 G1 G0 R2 R1 R0 B1 B0`) into RGBA8888.
#[inline(always)]
pub const fn grb332_to_rgba(byte: u8) -> [u8; 4] {
    let g = ((byte >> 5) & 0x07) as usize;
    let r = ((byte >> 2) & 0x07) as usize;
    let b = (byte & 0x03) as usize;
    [LUT_3TO8[r], LUT_3TO8[g], LUT_2TO8[b], 0xFF]
}

/// Precomputed 256-entry Screen 8 GRB332 -> RGBA8888 lookup table.
pub const GRB332_LUT: [[u8; 4]; 256] = {
    let mut lut = [[0u8; 4]; 256];
    let mut i = 0usize;
    while i < 256 {
        lut[i] = grb332_to_rgba(i as u8);
        i += 1;
    }
    lut
};

/// Decodes a 6-bit two's complement signed value (`0..64` -> `-32..=31`).
#[inline(always)]
const fn sign_extend_6bit(raw: u8) -> i32 {
    (((raw << 2) as i8) >> 2) as i32
}

/// Exact scalar V9958 Screen 12 (YJK) decoder for a 4-pixel group `[p0, p1, p2, p3]`.
///
/// Produces bit-identical RGBA8888 output to the `wasm32 + simd128` vectorized implementation:
/// - `J = sign_ext6((p2 & 7) | ((p3 & 7) << 3))` (`-32..=31`)
/// - `K = sign_ext6((p0 & 7) | ((p1 & 7) << 3))` (`-32..=31`)
/// - `R5 = clamp(Y + J, 0, 31)`
/// - `G5 = clamp(Y + K, 0, 31)`
/// - `B5 = clamp((5*Y - 2*J - K) >> 2, 0, 31)`
/// - `C8 = (C5 << 3) | (C5 >> 2)`
#[inline(always)]
pub fn decode_yjk_4px_scalar(bytes: [u8; 4]) -> [[u8; 4]; 4] {
    let k = sign_extend_6bit((bytes[0] & 0x07) | ((bytes[1] & 0x07) << 3));
    let j = sign_extend_6bit((bytes[2] & 0x07) | ((bytes[3] & 0x07) << 3));

    let mut out = [[0u8; 4]; 4];
    let mut i = 0usize;
    while i < 4 {
        let y = i32::from(bytes[i] >> 3);
        let r5 = (y + j).clamp(0, 31) as u8;
        let g5 = (y + k).clamp(0, 31) as u8;
        let b5 = ((y * 5 - j * 2 - k) >> 2).clamp(0, 31) as u8;
        out[i] = [
            (r5 << 3) | (r5 >> 2),
            (g5 << 3) | (g5 >> 2),
            (b5 << 3) | (b5 >> 2),
            0xFF,
        ];
        i += 1;
    }
    out
}

/// `wasm32 + simd128` 4-pixel-wide YJK-to-RGBA8888 decoder writing 16 bytes directly into `dst`.
///
/// Uses 4-lane `i32x4` integer arithmetic that is mathematically bit-identical to
/// [`decode_yjk_4px_scalar`] for all `2^32` possible 4-byte inputs.
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline(always)]
pub fn write_yjk_4px_rgba(bytes: [u8; 4], dst: &mut [u8; 16]) {
    use core::arch::wasm32::*;
    let k = sign_extend_6bit((bytes[0] & 0x07) | ((bytes[1] & 0x07) << 3));
    let j = sign_extend_6bit((bytes[2] & 0x07) | ((bytes[3] & 0x07) << 3));

    let y_vec = i32x4(
        i32::from(bytes[0] >> 3),
        i32::from(bytes[1] >> 3),
        i32::from(bytes[2] >> 3),
        i32::from(bytes[3] >> 3),
    );
    let j_vec = i32x4_splat(j);
    let k_vec = i32x4_splat(k);
    let zero = i32x4_splat(0);
    let max31 = i32x4_splat(31);
    let alpha = i32x4_splat(0xFF00_0000u32 as i32);

    // R5 = clamp(Y + J, 0, 31)
    let r5 = i32x4_min(i32x4_max(i32x4_add(y_vec, j_vec), zero), max31);
    // G5 = clamp(Y + K, 0, 31)
    let g5 = i32x4_min(i32x4_max(i32x4_add(y_vec, k_vec), zero), max31);
    // B5 = clamp((5*Y - 2*J - K) >> 2, 0, 31)
    let y5 = i32x4_add(i32x4_shl(y_vec, 2), y_vec);
    let b_num = i32x4_sub(i32x4_sub(y5, i32x4_shl(j_vec, 1)), k_vec);
    let b5 = i32x4_min(i32x4_max(i32x4_shr(b_num, 2), zero), max31);

    // Expand 5-bit -> 8-bit: (c5 << 3) | (c5 >> 2)
    let r8 = v128_or(i32x4_shl(r5, 3), u32x4_shr(r5, 2));
    let g8 = v128_or(i32x4_shl(g5, 3), u32x4_shr(g5, 2));
    let b8 = v128_or(i32x4_shl(b5, 3), u32x4_shr(b5, 2));

    // Pack little-endian RGBA8888: R | (G << 8) | (B << 16) | (0xFF << 24)
    let rgba = v128_or(
        v128_or(r8, i32x4_shl(g8, 8)),
        v128_or(i32x4_shl(b8, 16), alpha),
    );

    // SAFETY: `dst` is `&mut [u8; 16]`, valid for an unaligned 16-byte WebAssembly `v128_store`.
    unsafe {
        v128_store(dst.as_mut_ptr() as *mut v128, rgba);
    }
}

/// Scalar fallback for [`write_yjk_4px_rgba`] (exact bit-identical RGBA8888 output).
#[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
#[inline(always)]
pub fn write_yjk_4px_rgba(bytes: [u8; 4], dst: &mut [u8; 16]) {
    let pixels = decode_yjk_4px_scalar(bytes);
    dst[0..4].copy_from_slice(&pixels[0]);
    dst[4..8].copy_from_slice(&pixels[1]);
    dst[8..12].copy_from_slice(&pixels[2]);
    dst[12..16].copy_from_slice(&pixels[3]);
}

/// Decodes a 4-pixel Screen 10/11 (YAE: YJK + 16-color palette attribute) group into 16 RGBA bytes.
///
/// For each pixel byte `p`:
/// - If bit 3 (`0x08`) is set: selects 16-color palette entry `palette[(p >> 4) & 0x0F]`.
/// - If bit 3 (`0x08`) is clear: uses YJK color (note bit 3 = 0 automatically yields 4-bit even Y).
#[inline(always)]
pub fn write_yae_4px_rgba(bytes: [u8; 4], palette: &[[u8; 4]; 16], dst: &mut [u8; 16]) {
    write_yjk_4px_rgba(bytes, dst);
    if (bytes[0] & 0x08) != 0 {
        dst[0..4].copy_from_slice(&palette[(bytes[0] >> 4) as usize]);
    }
    if (bytes[1] & 0x08) != 0 {
        dst[4..8].copy_from_slice(&palette[(bytes[1] >> 4) as usize]);
    }
    if (bytes[2] & 0x08) != 0 {
        dst[8..12].copy_from_slice(&palette[(bytes[2] >> 4) as usize]);
    }
    if (bytes[3] & 0x08) != 0 {
        dst[12..16].copy_from_slice(&palette[(bytes[3] >> 4) as usize]);
    }
}

/// Decodes a full 256-pixel Screen 12 (YJK) scanline into a 1024-byte RGBA8888 output slice.
#[inline]
pub fn decode_yjk_scanline(src: &[u8; 256], dst: &mut [u8]) {
    debug_assert!(dst.len() >= 256 * 4);
    for g in 0..64 {
        let s = g * 4;
        let d = g * 16;
        let bytes = [src[s], src[s + 1], src[s + 2], src[s + 3]];
        let out: &mut [u8; 16] = (&mut dst[d..d + 16]).try_into().unwrap();
        write_yjk_4px_rgba(bytes, out);
    }
}

/// Decodes a full 256-pixel Screen 10/11 (YAE) scanline into a 1024-byte RGBA8888 output slice.
#[inline]
pub fn decode_yae_scanline(src: &[u8; 256], palette: &[[u8; 4]; 16], dst: &mut [u8]) {
    debug_assert!(dst.len() >= 256 * 4);
    for g in 0..64 {
        let s = g * 4;
        let d = g * 16;
        let bytes = [src[s], src[s + 1], src[s + 2], src[s + 3]];
        let out: &mut [u8; 16] = (&mut dst[d..d + 16]).try_into().unwrap();
        write_yae_4px_rgba(bytes, palette, out);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn yjk_distinct_color_count_is_19268_and_bit_exact() {
        // Verify V9958 YJK spans all 19,268 distinct 15-bit RGB colors across Y in 0..32, J,K in -32..32.
        let mut seen = vec![false; 32 * 32 * 32];
        let mut count = 0usize;
        for y in 0..32i32 {
            for j in -32..32i32 {
                for k in -32..32i32 {
                    let r5 = (y + j).clamp(0, 31) as usize;
                    let g5 = (y + k).clamp(0, 31) as usize;
                    let b5 = ((y * 5 - j * 2 - k) >> 2).clamp(0, 31) as usize;
                    let idx = (r5 << 10) | (g5 << 5) | b5;
                    if !seen[idx] {
                        seen[idx] = true;
                        count += 1;
                    }
                }
            }
        }
        assert_eq!(count, 19_268);

        // Verify write_yjk_4px_rgba matches decode_yjk_4px_scalar bit-for-bit across edge cases
        let test_groups = [
            [0x00, 0x00, 0x00, 0x00], // pure black
            [0xF8, 0xF8, 0xF8, 0xF8], // pure white (Y=31, J=0, K=0)
            [0x84, 0x83, 0x87, 0x83], // positive J/K saturation
            [0x24, 0x24, 0x24, 0x24], // negative J/K clamping
            [0x19, 0x5E, 0xA3, 0xFF], // mixed chroma/luma
        ];
        for grp in test_groups {
            let scalar = decode_yjk_4px_scalar(grp);
            let mut out = [0u8; 16];
            write_yjk_4px_rgba(grp, &mut out);
            for i in 0..4 {
                assert_eq!(&out[i * 4..i * 4 + 4], &scalar[i]);
            }
        }
    }

    #[test]
    fn yae_attribute_bit_selects_palette_without_breaking_shared_jk() {
        let mut pal = [[0u8; 4]; 16];
        for (i, entry) in pal.iter_mut().enumerate() {
            *entry = rgb333_to_rgba(
                V9938_DEFAULT_RGB333[i].0,
                V9938_DEFAULT_RGB333[i].1,
                V9938_DEFAULT_RGB333[i].2,
            );
        }
        // Pixel 0: YAE=1 (bit 3 set), palette index 15 (white: 0xF8)
        // Pixel 1: YAE=0 (bit 3 clear), Y=16 (0x80)
        // Pixel 2: YAE=1, palette index 4 (dark blue: 0x48)
        // Pixel 3: YAE=0, Y=0 (0x00)
        let bytes = [0xF8, 0x80, 0x48, 0x00];
        let mut out = [0u8; 16];
        write_yae_4px_rgba(bytes, &pal, &mut out);
        assert_eq!(&out[0..4], &pal[15]);
        assert_eq!(&out[8..12], &pal[4]);
        // Pixel 1 & 3 decoded via YJK (J=0, K=0 -> grey Y=16 and black Y=0)
        let yjk = decode_yjk_4px_scalar(bytes);
        assert_eq!(&out[4..8], &yjk[1]);
        assert_eq!(&out[12..16], &yjk[3]);
    }
}
