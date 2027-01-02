// SPDX-License-Identifier: MIT
//! Tier 1 verification tests for `wasmulator-jis-font`.

use wasmulator_jis_font::{
    ank_8x16, ank_8x16_row, ank_8x8, ank_8x8_row, decode_jis_16x16, decode_jis_row,
    fmtowns_font16_read, fmtowns_jis_to_rom_offset, fmtowns_rom_offset_to_jis, has_jis_glyph,
    jis_16x16, jis_to_sjis, kuten_16x16, pc88_jis_to_rom_addr, pc88_kanji_rom_read,
    pc88_rom_addr_to_jis, pc98_cg_port_to_jis, pc98_cg_read, sjis_to_jis, FALLBACK_GLYPH_16X16,
    FMTOWNS_ANK16_ROM_OFFSET, FMTOWNS_ANK8_ROM_OFFSET, FMTOWNS_FONT16_ROM_SIZE, JIS_GLYPH_COUNT,
    JIS_L1_COUNT, JIS_L2_COUNT, JIS_NON_KANJI_COUNT,
};

fn is_non_blank(bytes: &[u8]) -> bool {
    bytes.iter().any(|&b| b != 0)
}

#[test]
fn ank_ascii_katakana_and_semigraphics_coverage() {
    // Space and NUL must be blank
    assert!(!is_non_blank(&ank_8x8(0x00)));
    assert!(!is_non_blank(&ank_8x16(0x00)));
    assert!(!is_non_blank(&ank_8x8(b' ')));
    assert!(!is_non_blank(&ank_8x16(b' ')));

    // Required spot checks: 'A', '0', Katakana 0xB1 ('ｱ')
    for &code in &[b'A', b'0', 0xB1] {
        assert!(is_non_blank(&ank_8x8(code)), "ank_8x8(0x{code:02X}) blank");
        assert!(
            is_non_blank(&ank_8x16(code)),
            "ank_8x16(0x{code:02X}) blank"
        );
    }

    // All printable ASCII 0x21..=0x7E
    for code in 0x21..=0x7E {
        assert!(
            is_non_blank(&ank_8x8(code)),
            "ank_8x8 ASCII 0x{code:02X} blank"
        );
        assert!(
            is_non_blank(&ank_8x16(code)),
            "ank_8x16 ASCII 0x{code:02X} blank"
        );
    }

    // All JIS X 0201 half-width Katakana 0xA1..=0xDF
    for code in 0xA1..=0xDF {
        assert!(
            is_non_blank(&ank_8x8(code)),
            "ank_8x8 Katakana 0x{code:02X} blank"
        );
        assert!(
            is_non_blank(&ank_8x16(code)),
            "ank_8x16 Katakana 0x{code:02X} blank"
        );
    }

    // All PC-88/PC-98 box-drawing & semigraphics 0x80..=0x9F and 0xE0..=0xFE
    // (0xFF is intentionally blank to match real PC-8801 CG-ROM line-terminator glyph)
    for code in (0x80..=0x9F).chain(0xE0..=0xFE) {
        assert!(
            is_non_blank(&ank_8x8(code)),
            "ank_8x8 semigraphic 0x{code:02X} blank"
        );
        assert!(
            is_non_blank(&ank_8x16(code)),
            "ank_8x16 semigraphic 0x{code:02X} blank"
        );
    }
    assert_eq!(ank_8x8(0xFF), [0u8; 8], "ank_8x8[0xFF] must be blank");
    assert_eq!(ank_8x16(0xFF), [0u8; 16], "ank_8x16[0xFF] must be blank");

    // Row accessors match array accessors
    for code in 0u8..=255 {
        let g8 = ank_8x8(code);
        for (r, &expected) in g8.iter().enumerate() {
            assert_eq!(ank_8x8_row(code, r as u8), expected);
        }
        let g16 = ank_8x16(code);
        for (r, &expected) in g16.iter().enumerate() {
            assert_eq!(ank_8x16_row(code, r as u8), expected);
        }
    }
}

#[test]
fn jis_x_0208_key_glyphs_and_kuten_lookup() {
    // Ideographic space 0x2121 is mapped and blank
    assert!(has_jis_glyph(0x2121));
    let mut buf = [0xFFu8; 32];
    assert!(decode_jis_16x16(0x2121, &mut buf));
    assert!(!is_non_blank(&buf));

    // Hiragana 'あ', Katakana 'ア', Box '─', Level 1 ('亜', '日', '本'), Level 2 ('弌', '熙')
    let samples: &[(u16, u8, u8, &str)] = &[
        (0x2422, 4, 2, "Hiragana あ"),
        (0x2522, 5, 2, "Katakana ア"),
        (0x2821, 8, 1, "Box ─"),
        (0x3021, 16, 1, "Level 1 亜"),
        (0x467C, 38, 92, "Level 1 日"),
        (0x4B5C, 43, 60, "Level 1 本"),
        (0x5021, 48, 1, "Level 2 弌"),
        (0x7426, 84, 6, "Level 2 熙"),
    ];

    for &(jis, ku, ten, label) in samples {
        assert!(has_jis_glyph(jis), "missing {label} (0x{jis:04X})");
        let mut out = [0u8; 32];
        assert!(decode_jis_16x16(jis, &mut out), "decode failed for {label}");
        assert!(is_non_blank(&out), "{label} decoded blank");
        assert_ne!(
            out, FALLBACK_GLYPH_16X16,
            "{label} matched fallback box unexpectedly"
        );
        assert_eq!(jis_16x16(jis), out);
        assert_eq!(kuten_16x16(ku, ten), out, "kuten mismatch for {label}");
    }

    // Distinct glyphs must produce distinct bitmaps
    assert_ne!(jis_16x16(0x2422), jis_16x16(0x2522));
    assert_ne!(jis_16x16(0x3021), jis_16x16(0x467C));
    assert_ne!(jis_16x16(0x467C), jis_16x16(0x4B5C));
    assert_ne!(jis_16x16(0x5021), jis_16x16(0x7426));

    // Unmapped codes return false and write clean fallback box
    for &invalid in &[
        0x0000, 0x2020, 0x2921, 0x2F7E, 0x4F54, 0x7427, 0x7521, 0xFFFF,
    ] {
        assert!(
            !has_jis_glyph(invalid),
            "0x{invalid:04X} should be unmapped"
        );
        let mut out = [0u8; 32];
        assert!(!decode_jis_16x16(invalid, &mut out));
        assert_eq!(out, FALLBACK_GLYPH_16X16);
        assert_eq!(jis_16x16(invalid), FALLBACK_GLYPH_16X16);
        assert_eq!(decode_jis_row(invalid, 0), None);
    }

    // Invalid Ku-Ten coordinates return fallback
    assert_eq!(kuten_16x16(0, 1), FALLBACK_GLYPH_16X16);
    assert_eq!(kuten_16x16(1, 0), FALLBACK_GLYPH_16X16);
    assert_eq!(kuten_16x16(95, 1), FALLBACK_GLYPH_16X16);
    assert_eq!(kuten_16x16(1, 95), FALLBACK_GLYPH_16X16);
}

#[test]
fn total_glyph_count_and_row_decoder_parity() {
    let mut mapped = 0usize;
    let mut non_empty = 0usize;
    let mut non_kanji = 0usize;
    let mut level1 = 0usize;
    let mut level2 = 0usize;

    for ku in 1u8..=94 {
        for ten in 1u8..=94 {
            let jis = (((ku + 0x20) as u16) << 8) | ((ten + 0x20) as u16);
            if has_jis_glyph(jis) {
                mapped += 1;
                if ku <= 8 {
                    non_kanji += 1;
                } else if ku <= 47 {
                    level1 += 1;
                } else {
                    level2 += 1;
                }
                let glyph = jis_16x16(jis);
                if is_non_blank(&glyph) {
                    non_empty += 1;
                }
                for row in 0u8..16 {
                    let expected = (glyph[(row as usize) * 2], glyph[(row as usize) * 2 + 1]);
                    assert_eq!(
                        decode_jis_row(jis, row),
                        Some(expected),
                        "row {row} mismatch for JIS 0x{jis:04X}"
                    );
                }
            }
        }
    }

    assert_eq!(non_kanji, JIS_NON_KANJI_COUNT);
    assert_eq!(non_kanji + level1, JIS_L1_COUNT);
    assert_eq!(level2, JIS_L2_COUNT);
    assert_eq!(mapped, JIS_GLYPH_COUNT);
    assert_eq!(mapped, 6_879);
    assert!(
        non_empty >= 6_800,
        "expected >= 6,800 non-empty 16x16 glyphs, got {non_empty}"
    );
    assert_eq!(non_empty, 6_878); // all 6,879 except 0x2121 ideographic space
}

#[test]
fn sjis_jis_roundtrip_exhaustive() {
    // Known reference vectors
    let vectors: &[(u16, u16)] = &[
        (0x2121, 0x8140), // '　'
        (0x2422, 0x82A0), // 'あ'
        (0x2522, 0x8341), // 'ア'
        (0x3021, 0x889F), // '亜'
        (0x467C, 0x93FA), // '日'
        (0x4B5C, 0x967B), // '本'
        (0x5021, 0x989F), // '弌'
        (0x5E7E, 0x9FFC), // Ku 62 Ten 94 (boundary before 0xE0)
        (0x5F21, 0xE040), // Ku 63 Ten 1 (boundary at 0xE0)
        (0x7426, 0xEAA4), // '熙'
        (0x7E7E, 0xEFFC), // Ku 94 Ten 94
    ];

    for &(jis, sjis) in vectors {
        assert_eq!(jis_to_sjis(jis), Some(sjis), "jis_to_sjis(0x{jis:04X})");
        assert_eq!(sjis_to_jis(sjis), Some(jis), "sjis_to_jis(0x{sjis:04X})");
    }

    // Exhaustive round-trip across all 94 * 94 = 8,836 valid Ku-Ten codes
    let mut count = 0usize;
    for hi in 0x21u8..=0x7E {
        for lo in 0x21u8..=0x7E {
            let jis = ((hi as u16) << 8) | (lo as u16);
            let sjis = jis_to_sjis(jis).expect("valid JIS must map to Shift-JIS");
            let back = sjis_to_jis(sjis).expect("valid Shift-JIS must map back to JIS");
            assert_eq!(
                back, jis,
                "round-trip failed for JIS 0x{jis:04X} -> SJIS 0x{sjis:04X}"
            );
            // Trail byte must never be 0x7F
            assert_ne!(sjis & 0xFF, 0x7F);
            count += 1;
        }
    }
    assert_eq!(count, 94 * 94);

    // Invalid inputs must return None
    for &bad_jis in &[0x0000, 0x2021, 0x2120, 0x217F, 0x7F21, 0x8080, 0xFFFF] {
        assert_eq!(jis_to_sjis(bad_jis), None);
    }
    for &bad_sjis in &[
        0x0000, 0x8040, 0x813F, 0x817F, 0x81FD, 0xA040, 0xDF40, 0xE07F, 0xF040, 0xFFFF,
    ] {
        assert_eq!(sjis_to_jis(bad_sjis), None);
    }
}

#[test]
fn pc88_kanji_rom_level1_and_level2_mapping() {
    // 1. Half-width ANK region (Level 1 0x0000..=0x07FF)
    for &code in &[b'A', b'0', 0xB1, 0x87, 0xE9] {
        let (level2, base) = pc88_jis_to_rom_addr(code as u16).expect("ANK addr");
        assert!(!level2);
        assert_eq!(base, (code as u16) << 3);
        let glyph = ank_8x16(code);
        for pair in 0u16..8 {
            let (left_odd, right_even) = pc88_kanji_rom_read(false, (base + pair) as u32);
            assert_eq!(right_even, glyph[(pair as usize) * 2]);
            assert_eq!(left_odd, glyph[(pair as usize) * 2 + 1]);
        }
    }

    // 2. Quarter-width ANK region (Level 1 0x0800..=0x0BFF)
    let (level2, base) = pc88_jis_to_rom_addr(0x0141).expect("Quarter ANK 'A'");
    assert!(!level2);
    assert_eq!(base, 0x0800 | (0x41 << 2));
    let glyph8 = ank_8x8(b'A');
    for pair in 0u16..4 {
        let (left_odd, right_even) = pc88_kanji_rom_read(false, (base + pair) as u32);
        assert_eq!(right_even, glyph8[(pair as usize) * 2]);
        assert_eq!(left_odd, glyph8[(pair as usize) * 2 + 1]);
    }

    // 3. Unused regions return (0, 0)
    assert_eq!(pc88_kanji_rom_read(false, 0x0C00), (0, 0));
    assert_eq!(pc88_kanji_rom_read(false, 0x0FFF), (0, 0));
    assert_eq!(pc88_kanji_rom_read(true, 0x0000), (0, 0));
    assert_eq!(pc88_kanji_rom_read(true, 0x0FFF), (0, 0));

    // 4. Verified hardware addresses for famous JIS codes
    let known: &[(u16, bool, u16)] = &[
        (0x2422, false, 0x1820), // Non-Kanji 'あ' -> L1 0x1820..=0x182F
        (0x2522, false, 0x1A20), // Non-Kanji 'ア' -> L1 0x1A20..=0x1A2F
        (0x3021, false, 0x6010), // Level 1 '亜' -> L1 0x6010..=0x601F
        (0x467C, false, 0xCDC0), // Level 1 '日' -> L1 0xCDC0..=0xCDCF
        (0x4B5C, false, 0x97C0), // Level 1 '本' -> L1 0x97C0..=0x97CF
        (0x5021, true, 0x4010),  // Level 2 '弌' -> L2 0x4010..=0x401F
        (0x7426, true, 0x1860),  // Level 2 '熙' -> L2 0x1860..=0x186F
    ];
    for &(jis, exp_l2, exp_base) in known {
        assert_eq!(
            pc88_jis_to_rom_addr(jis),
            Some((exp_l2, exp_base)),
            "JIS 0x{jis:04X} base addr"
        );
        let glyph = jis_16x16(jis);
        for row in 0u16..16 {
            let addr = (exp_base + row) as u32;
            assert_eq!(pc88_rom_addr_to_jis(exp_l2, addr), Some((jis, row as u8)));
            let (l, r) = pc88_kanji_rom_read(exp_l2, addr);
            assert_eq!(l, glyph[(row as usize) * 2]);
            assert_eq!(r, glyph[(row as usize) * 2 + 1]);
        }
    }

    // 5. Exhaustive verification across ALL hardware-mapped JIS glyphs (Ku 1..7, 16..47, 48..84)
    let mut verified_rom_glyphs = 0usize;
    for ku in (1u8..=7).chain(16..=47).chain(48..=84) {
        for ten in 1u8..=94 {
            let jis = (((ku + 0x20) as u16) << 8) | ((ten + 0x20) as u16);
            if !has_jis_glyph(jis) {
                continue;
            }
            let (level2, base) = pc88_jis_to_rom_addr(jis).expect("hardware JIS addr");
            assert_eq!(level2, ku >= 48);
            let glyph = jis_16x16(jis);
            for row in 0u16..16 {
                let (l, r) = pc88_kanji_rom_read(level2, (base + row) as u32);
                assert_eq!(
                    (l, r),
                    (glyph[(row as usize) * 2], glyph[(row as usize) * 2 + 1])
                );
            }
            verified_rom_glyphs += 1;
        }
    }
    // 6,879 total - 32 Ku 8 box-drawing glyphs (JIS-83 addition outside PC-8801-01 0x20..0x27)
    assert_eq!(verified_rom_glyphs, JIS_GLYPH_COUNT - 32);
}

#[test]
fn pc98_cg_rom_read_and_port_conversion() {
    // ANK mode (port $A1 == 0)
    assert_eq!(pc98_cg_port_to_jis(0x00, b'A'), 0x0041);
    let a16 = ank_8x16(b'A');
    for (row, &expected) in a16.iter().enumerate() {
        assert_eq!(pc98_cg_read(0x0041, row as u8, false), expected);
        assert_eq!(pc98_cg_read(0x0041, row as u8, true), 0);
    }

    // Kanji mode (authentic PC-98 hardware: port $A1 = jis_lo, port $A3 = jis_hi - 0x20)
    assert_eq!(pc98_cg_port_to_jis(0x21, 0x10), 0x3021); // '亜'
    assert_eq!(pc98_cg_port_to_jis(0x26, 0x54), 0x7426); // '熙'
    assert_eq!(pc98_cg_port_to_jis(0x2A, 0x05), 0x252A); // 'オ'
    assert_eq!(pc98_cg_port_to_jis(0x7C, 0x26), 0x467C); // '日'

    for &jis in &[0x2422u16, 0x3021, 0x467C, 0x5021, 0x7426] {
        let glyph = jis_16x16(jis);
        for row in 0u8..16 {
            assert_eq!(pc98_cg_read(jis, row, false), glyph[(row as usize) * 2]);
            assert_eq!(pc98_cg_read(jis, row, true), glyph[(row as usize) * 2 + 1]);
        }
    }

    // Unmapped JIS returns 0
    assert_eq!(pc98_cg_read(0x2921, 0, false), 0);
    assert_eq!(pc98_cg_read(0x2921, 0, true), 0);
}

#[test]
fn fmtowns_font16_rom_32col_block_offsets_and_ank() {
    assert_eq!(FMTOWNS_FONT16_ROM_SIZE, 0x4_0000);
    assert_eq!(FMTOWNS_ANK8_ROM_OFFSET, 0x3_D000);
    assert_eq!(FMTOWNS_ANK16_ROM_OFFSET, 0x3_D800);

    // Required spot checks:
    // - 0x3021 ('亜', Level 1 start): 0x08000 + (0 << 15) + (0 << 10) + (1 << 5) = 0x08020
    assert_eq!(fmtowns_jis_to_rom_offset(0x3021), Some(0x0_8020));
    // - 0x4959 ('富', Fujitsu / smoke_rom): hi=0x49 (row 25=0x19), lo=0x59 (grp 1, col 25=0x19)
    //   0x08000 + 0x08000 + (0x19 << 10) + (0x19 << 5) = 0x16720
    assert_eq!(fmtowns_jis_to_rom_offset(0x4959), Some(0x1_6720));
    // - Non-Kanji 0x2122 ('、'): (0 << 13) + (1 << 10) + (2 << 5) = 0x00440
    assert_eq!(fmtowns_jis_to_rom_offset(0x2122), Some(0x0_0440));
    // - Non-Kanji 0x2422 ('あ'): (0 << 13) + (4 << 10) + (2 << 5) = 0x01040
    assert_eq!(fmtowns_jis_to_rom_offset(0x2422), Some(0x0_1040));
    // - Ku 8 box-drawing 0x2821 / 0x2840 inside 0x06000..0x07FFF
    assert_eq!(fmtowns_jis_to_rom_offset(0x2821), Some(0x0_6020));
    assert_eq!(fmtowns_jis_to_rom_offset(0x2840), Some(0x0_6400));
    // - Level 2a start 0x5021 ('弌'): 0x20020
    assert_eq!(fmtowns_jis_to_rom_offset(0x5021), Some(0x2_0020));
    // - Level 2b start 0x7021 & last JIS X 0208 char 0x7426 ('熙'): 0x38020 / 0x390C0
    assert_eq!(fmtowns_jis_to_rom_offset(0x7021), Some(0x3_8020));
    assert_eq!(fmtowns_jis_to_rom_offset(0x737E), Some(0x3_CFC0));
    assert_eq!(fmtowns_jis_to_rom_offset(0x7426), Some(0x3_90C0));

    // Boundary & collision rejections: Ku 84 col_group 2 must not overlap ANK at 0x3D000.
    assert_eq!(fmtowns_jis_to_rom_offset(0x7460), None);
    assert_eq!(fmtowns_jis_to_rom_offset(0x2921), None);
    assert_eq!(fmtowns_jis_to_rom_offset(0x7521), None);
    assert_eq!(fmtowns_jis_to_rom_offset(0x301F), None);
    assert_eq!(fmtowns_jis_to_rom_offset(0x3080), None);

    // Exhaustive round-trip verification across ALL 6,879 JIS X 0208 glyphs!
    let mut verified = 0usize;
    for ku in 1u8..=84 {
        for ten in 1u8..=94 {
            let jis = (((ku + 0x20) as u16) << 8) | ((ten + 0x20) as u16);
            if !has_jis_glyph(jis) {
                continue;
            }
            let base = fmtowns_jis_to_rom_offset(jis).expect("FM Towns JIS ROM offset");
            assert!(
                base + 32 <= FMTOWNS_ANK8_ROM_OFFSET,
                "JIS 0x{jis:04X} offset 0x{base:05X} overlaps ANK region"
            );
            let glyph = jis_16x16(jis);
            for row in 0u32..16 {
                let off_l = base + row * 2;
                let off_r = off_l + 1;
                assert_eq!(
                    fmtowns_rom_offset_to_jis(off_l),
                    Some((jis, row as u8, false))
                );
                assert_eq!(
                    fmtowns_rom_offset_to_jis(off_r),
                    Some((jis, row as u8, true))
                );
                assert_eq!(fmtowns_font16_read(off_l), glyph[(row as usize) * 2]);
                assert_eq!(fmtowns_font16_read(off_r), glyph[(row as usize) * 2 + 1]);
            }
            verified += 1;
        }
    }
    assert_eq!(verified, JIS_GLYPH_COUNT);

    // Verify 8x8 ANK at 0x3D000..0x3D7FF and 8x16 ANK at 0x3D800..0x3E7FF.
    for code in 0u8..=255 {
        for row in 0u8..8 {
            let off8 = FMTOWNS_ANK8_ROM_OFFSET + u32::from(code) * 8 + u32::from(row);
            assert_eq!(fmtowns_rom_offset_to_jis(off8), None);
            assert_eq!(fmtowns_font16_read(off8), ank_8x8_row(code, row));
        }
        for row in 0u8..16 {
            let off16 = FMTOWNS_ANK16_ROM_OFFSET + u32::from(code) * 16 + u32::from(row);
            assert_eq!(fmtowns_rom_offset_to_jis(off16), None);
            assert_eq!(fmtowns_font16_read(off16), ank_8x16_row(code, row));
        }
    }
    // Unmapped tail 0x3E800..0x3FFFF reads 0.
    assert_eq!(fmtowns_font16_read(0x3_E800), 0);
    assert_eq!(fmtowns_font16_read(0x3_FFFF), 0);
}

fn fnv1a64_update(mut hash: u64, bytes: &[u8]) -> u64 {
    for &b in bytes {
        hash ^= b as u64;
        hash = hash.wrapping_mul(0x0000_0100_0000_01B3);
    }
    hash
}

#[test]
fn golden_bdf_bit_exact_checksum_and_decode_throughput() {
    // Verify all 6,879 JIS X 0208 16x16 glyphs match upstream Public Domain shnmk16.bdf bit-for-bit
    let mut jis_hash: u64 = 0xCBF2_9CE4_8422_2325;
    let mut decoded_count = 0usize;
    let mut buf = [0u8; 32];
    for ku in 1u8..=84 {
        for ten in 1u8..=94 {
            let jis = (((ku + 0x20) as u16) << 8) | ((ten + 0x20) as u16);
            if decode_jis_16x16(jis, &mut buf) {
                jis_hash = fnv1a64_update(jis_hash, &buf);
                decoded_count += 1;
            }
        }
    }
    assert_eq!(decoded_count, JIS_GLYPH_COUNT);
    assert_eq!(jis_hash, 0xBC52_CFFA_9997_4A65);

    // Verify all JIS X 0201 8x16 ASCII + Katakana glyphs match upstream Public Domain shnm8x16r.bdf
    let mut ank_hash: u64 = 0xCBF2_9CE4_8422_2325;
    for code in (0x20u8..=0x7E).chain(0xA1..=0xDF) {
        let g = ank_8x16(code);
        ank_hash = fnv1a64_update(ank_hash, &g);
    }
    assert_eq!(ank_hash, 0xD094_281E_6589_36DA);
}
