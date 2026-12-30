// SPDX-License-Identifier: MIT
//! Deterministic Nintendo 64 LLE Reference Software RDP Rasterizer:
//! - Direct RDRAM `ColorImage` (`RGBA5551` / `RGBA8888` / `I8`) and `ZImage` (14.2 Z+dZ) read/write
//! - `FillRectangle`, `TextureRectangle`, `TextureRectangleFlip`, and `Fill..ShadeZbufTexture` Triangles
//! - Full 2-cycle Color Combiner, Alpha Compare, Bayer/Magic Dither, 2-cycle Blender, Scissor,
//!   and all 4 cycle modes (`1-Cycle`, `2-Cycle`, `Copy`, `Fill`).

use crate::memory::RcpMemory;
use crate::rdp::tmem::{ImageSize, Tmem};
use crate::rdp::{CycleType, Rdp};

/// 4×4 Bayer dither matrix (0..7 scaled).
const BAYER_4X4: [[i32; 4]; 4] = [
    [0, 4, 1, 5],
    [4, 0, 5, 1],
    [3, 7, 2, 6],
    [7, 3, 6, 2],
];

/// 4×4 Magic-square dither matrix (0..7 scaled).
const MAGIC_4X4: [[i32; 4]; 4] = [
    [0, 6, 1, 7],
    [4, 2, 5, 3],
    [3, 5, 2, 4],
    [7, 1, 6, 0],
];

/// Z-buffer 14.2 band bases (`exp = 0..8`).
const Z_BASE: [u32; 8] = [
    0x0_0000, 0x2_0000, 0x3_0000, 0x3_8000, 0x3_C000, 0x3_E000, 0x3_F000, 0x3_F800,
];
/// Z-buffer 14.2 band shifts (`exp = 0..8`).
const Z_SHIFT: [u32; 8] = [6, 5, 4, 3, 2, 1, 0, 0];

/// Encodes an 18-bit unsigned depth `z18` (`0..=0x3_FFFF`) and 2-bit `dz_lo` into an N64 16-bit
/// `ZImage` word (`GPACK_ZDZ` compatible).
#[inline]
pub const fn encode_z_word(z18: u32, dz_lo: u8) -> u16 {
    let z = if z18 > 0x3_FFFF { 0x3_FFFF } else { z18 };
    let (exp, mant) = if z < 0x2_0000 {
        (0u32, (z >> 6) & 0x7FF)
    } else if z < 0x3_0000 {
        (1u32, ((z - 0x2_0000) >> 5) & 0x7FF)
    } else if z < 0x3_8000 {
        (2u32, ((z - 0x3_0000) >> 4) & 0x7FF)
    } else if z < 0x3_C000 {
        (3u32, ((z - 0x3_8000) >> 3) & 0x7FF)
    } else if z < 0x3_E000 {
        (4u32, ((z - 0x3_C000) >> 2) & 0x7FF)
    } else if z < 0x3_F000 {
        (5u32, ((z - 0x3_E000) >> 1) & 0x7FF)
    } else if z < 0x3_F800 {
        (6u32, (z - 0x3_F000) & 0x7FF)
    } else {
        (7u32, (z - 0x3_F800) & 0x7FF)
    };
    let z14 = (exp << 11) | mant;
    ((z14 << 2) | ((dz_lo as u32) & 3)) as u16
}

/// Decodes a 16-bit N64 `ZImage` word into `(z18, dz_lo)`.
#[inline]
pub const fn decode_z_word(raw: u16) -> (u32, u8) {
    let z14 = (raw >> 2) as u32;
    let exp = ((z14 >> 11) & 7) as usize;
    let mant = z14 & 0x7FF;
    let z18 = Z_BASE[exp] + (mant << Z_SHIFT[exp]);
    (z18, (raw & 3) as u8)
}

/// Evaluates one RGB channel mux `A` (4-bit selector).
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn cc_rgb_a(
    sel: u8,
    combined: [i32; 4],
    tex0: [i32; 4],
    tex1: [i32; 4],
    prim: [i32; 4],
    shade: [i32; 4],
    env: [i32; 4],
    noise: i32,
) -> [i32; 3] {
    match sel & 0xF {
        0 => [combined[0], combined[1], combined[2]],
        1 => [tex0[0], tex0[1], tex0[2]],
        2 => [tex1[0], tex1[1], tex1[2]],
        3 => [prim[0], prim[1], prim[2]],
        4 => [shade[0], shade[1], shade[2]],
        5 => [env[0], env[1], env[2]],
        6 => [255, 255, 255],
        7 => [noise, noise, noise],
        _ => [0, 0, 0],
    }
}

/// Evaluates one RGB channel mux `B` (4-bit selector).
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn cc_rgb_b(
    sel: u8,
    combined: [i32; 4],
    tex0: [i32; 4],
    tex1: [i32; 4],
    prim: [i32; 4],
    shade: [i32; 4],
    env: [i32; 4],
    key_center: [u8; 3],
    k4: i16,
) -> [i32; 3] {
    match sel & 0xF {
        0 => [combined[0], combined[1], combined[2]],
        1 => [tex0[0], tex0[1], tex0[2]],
        2 => [tex1[0], tex1[1], tex1[2]],
        3 => [prim[0], prim[1], prim[2]],
        4 => [shade[0], shade[1], shade[2]],
        5 => [env[0], env[1], env[2]],
        6 => [
            key_center[0] as i32,
            key_center[1] as i32,
            key_center[2] as i32,
        ],
        7 => [k4 as i32, k4 as i32, k4 as i32],
        _ => [0, 0, 0],
    }
}

/// Evaluates one RGB channel mux `C` (5-bit selector).
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn cc_rgb_c(
    sel: u8,
    combined: [i32; 4],
    tex0: [i32; 4],
    tex1: [i32; 4],
    prim: [i32; 4],
    shade: [i32; 4],
    env: [i32; 4],
    key_scale: [u8; 3],
    lod_frac: i32,
    prim_lod_frac: i32,
    k5: i16,
) -> [i32; 3] {
    match sel & 0x1F {
        0 => [combined[0], combined[1], combined[2]],
        1 => [tex0[0], tex0[1], tex0[2]],
        2 => [tex1[0], tex1[1], tex1[2]],
        3 => [prim[0], prim[1], prim[2]],
        4 => [shade[0], shade[1], shade[2]],
        5 => [env[0], env[1], env[2]],
        6 => [
            key_scale[0] as i32,
            key_scale[1] as i32,
            key_scale[2] as i32,
        ],
        7 => [combined[3], combined[3], combined[3]],
        8 => [tex0[3], tex0[3], tex0[3]],
        9 => [tex1[3], tex1[3], tex1[3]],
        10 => [prim[3], prim[3], prim[3]],
        11 => [shade[3], shade[3], shade[3]],
        12 => [env[3], env[3], env[3]],
        13 => [lod_frac, lod_frac, lod_frac],
        14 => [prim_lod_frac, prim_lod_frac, prim_lod_frac],
        15 => [k5 as i32, k5 as i32, k5 as i32],
        _ => [0, 0, 0],
    }
}

/// Evaluates one RGB channel mux `D` (3-bit selector).
#[inline(always)]
fn cc_rgb_d(
    sel: u8,
    combined: [i32; 4],
    tex0: [i32; 4],
    tex1: [i32; 4],
    prim: [i32; 4],
    shade: [i32; 4],
    env: [i32; 4],
) -> [i32; 3] {
    match sel & 7 {
        0 => [combined[0], combined[1], combined[2]],
        1 => [tex0[0], tex0[1], tex0[2]],
        2 => [tex1[0], tex1[1], tex1[2]],
        3 => [prim[0], prim[1], prim[2]],
        4 => [shade[0], shade[1], shade[2]],
        5 => [env[0], env[1], env[2]],
        6 => [255, 255, 255],
        _ => [0, 0, 0],
    }
}

/// Evaluates alpha mux `A`, `B`, or `D` (3-bit selector).
#[inline(always)]
fn cc_alpha_abd(
    sel: u8,
    combined_a: i32,
    tex0_a: i32,
    tex1_a: i32,
    prim_a: i32,
    shade_a: i32,
    env_a: i32,
) -> i32 {
    match sel & 7 {
        0 => combined_a,
        1 => tex0_a,
        2 => tex1_a,
        3 => prim_a,
        4 => shade_a,
        5 => env_a,
        6 => 255,
        _ => 0,
    }
}

/// Evaluates alpha mux `C` (3-bit selector).
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn cc_alpha_c(
    sel: u8,
    lod_frac: i32,
    tex0_a: i32,
    tex1_a: i32,
    prim_a: i32,
    shade_a: i32,
    env_a: i32,
    prim_lod_frac: i32,
) -> i32 {
    match sel & 7 {
        0 => lod_frac,
        1 => tex0_a,
        2 => tex1_a,
        3 => prim_a,
        4 => shade_a,
        5 => env_a,
        6 => prim_lod_frac,
        _ => 0,
    }
}

/// Evaluates the N64 RDP 1-cycle or 2-cycle Color Combiner `(A - B) * C + D`.
pub fn evaluate_combiner(
    rdp: &mut Rdp,
    tex0: [u8; 4],
    tex1: [u8; 4],
    shade: [u8; 4],
    lod_frac: u8,
) -> [u8; 4] {
    let t0 = [
        tex0[0] as i32,
        tex0[1] as i32,
        tex0[2] as i32,
        tex0[3] as i32,
    ];
    let t1 = [
        tex1[0] as i32,
        tex1[1] as i32,
        tex1[2] as i32,
        tex1[3] as i32,
    ];
    let sh = [
        shade[0] as i32,
        shade[1] as i32,
        shade[2] as i32,
        shade[3] as i32,
    ];
    let pr = [
        rdp.colors.prim_color[0] as i32,
        rdp.colors.prim_color[1] as i32,
        rdp.colors.prim_color[2] as i32,
        rdp.colors.prim_color[3] as i32,
    ];
    let en = [
        rdp.colors.env_color[0] as i32,
        rdp.colors.env_color[1] as i32,
        rdp.colors.env_color[2] as i32,
        rdp.colors.env_color[3] as i32,
    ];
    let prim_lod = rdp.colors.prim_lod_frac as i32;
    let lod = lod_frac as i32;
    let c = rdp.combine;
    let key_c = rdp.key.center;
    let key_s = rdp.key.scale;
    let k4 = rdp.convert.k4;
    let k5 = rdp.convert.k5;
    let two_cycle = rdp.other_modes.cycle_type() == CycleType::TwoCycle;
    let need_noise = if two_cycle {
        c.sub_a_rgb0() == 7 || c.sub_a_rgb1() == 7
    } else {
        c.sub_a_rgb1() == 7
    };
    let noise = if need_noise {
        rdp.next_noise() as i32
    } else {
        0
    };

    // On real N64 hardware, `CycleType::TwoCycle` evaluates Cycle 0 -> Cycle 1, whereas
    // `CycleType::OneCycle` evaluates Cycle 1 directly (with `COMBINED` = 0).
    let comb = if two_cycle {
        let zero_comb = [0i32; 4];
        let a0 = cc_rgb_a(c.sub_a_rgb0(), zero_comb, t0, t1, pr, sh, en, noise);
        let b0 = cc_rgb_b(c.sub_b_rgb0(), zero_comb, t0, t1, pr, sh, en, key_c, k4);
        let m0 = cc_rgb_c(
            c.mul_rgb0(),
            zero_comb,
            t0,
            t1,
            pr,
            sh,
            en,
            key_s,
            lod,
            prim_lod,
            k5,
        );
        let d0 = cc_rgb_d(c.add_rgb0(), zero_comb, t0, t1, pr, sh, en);

        let aa0 = cc_alpha_abd(c.sub_a_a0(), 0, t0[3], t1[3], pr[3], sh[3], en[3]);
        let ba0 = cc_alpha_abd(c.sub_b_a0(), 0, t0[3], t1[3], pr[3], sh[3], en[3]);
        let ma0 = cc_alpha_c(c.mul_a0(), lod, t0[3], t1[3], pr[3], sh[3], en[3], prim_lod);
        let da0 = cc_alpha_abd(c.add_a0(), 0, t0[3], t1[3], pr[3], sh[3], en[3]);

        let mut c0 = [0i32; 4];
        for ch in 0..3 {
            let v = (((a0[ch] - b0[ch]) * m0[ch] + 128) / 255) + d0[ch];
            c0[ch] = v.clamp(0, 255);
        }
        c0[3] = ((((aa0 - ba0) * ma0 + 128) / 255) + da0).clamp(0, 255);
        c0
    } else {
        [0i32; 4]
    };

    // Cycle 1 (evaluated in both 1-Cycle and 2-Cycle modes).
    let a1 = cc_rgb_a(c.sub_a_rgb1(), comb, t0, t1, pr, sh, en, noise);
    let b1 = cc_rgb_b(c.sub_b_rgb1(), comb, t0, t1, pr, sh, en, key_c, k4);
    let m1 = cc_rgb_c(
        c.mul_rgb1(),
        comb,
        t0,
        t1,
        pr,
        sh,
        en,
        key_s,
        lod,
        prim_lod,
        k5,
    );
    let d1 = cc_rgb_d(c.add_rgb1(), comb, t0, t1, pr, sh, en);

    let aa1 = cc_alpha_abd(c.sub_a_a1(), comb[3], t0[3], t1[3], pr[3], sh[3], en[3]);
    let ba1 = cc_alpha_abd(c.sub_b_a1(), comb[3], t0[3], t1[3], pr[3], sh[3], en[3]);
    let ma1 = cc_alpha_c(c.mul_a1(), lod, t0[3], t1[3], pr[3], sh[3], en[3], prim_lod);
    let da1 = cc_alpha_abd(c.add_a1(), comb[3], t0[3], t1[3], pr[3], sh[3], en[3]);

    let mut out = [0u8; 4];
    for ch in 0..3 {
        let v = (((a1[ch] - b1[ch]) * m1[ch] + 128) / 255) + d1[ch];
        out[ch] = v.clamp(0, 255) as u8;
    }
    out[3] = ((((aa1 - ba1) * ma1 + 128) / 255) + da1).clamp(0, 255) as u8;
    out
}

/// Evaluates one blender cycle `(P * A + M * B) / (A + B)`.
#[inline]
#[allow(clippy::too_many_arguments)]
fn blend_cycle(
    p_sel: u8,
    a_sel: u8,
    m_sel: u8,
    b_sel: u8,
    input_rgb: [i32; 3],
    input_a: i32,
    mem_rgb: [i32; 3],
    mem_a: i32,
    blend_col: [u8; 4],
    fog_col: [u8; 4],
    shade_a: i32,
) -> [i32; 3] {
    let pick_rgb = |sel: u8| -> [i32; 3] {
        match sel & 3 {
            0 => input_rgb,
            1 => mem_rgb,
            2 => [
                blend_col[0] as i32,
                blend_col[1] as i32,
                blend_col[2] as i32,
            ],
            _ => [fog_col[0] as i32, fog_col[1] as i32, fog_col[2] as i32],
        }
    };
    let p = pick_rgb(p_sel);
    let m = pick_rgb(m_sel);
    let a = match a_sel & 3 {
        0 => input_a,
        1 => fog_col[3] as i32,
        2 => shade_a,
        _ => 0,
    };
    let b = match b_sel & 3 {
        0 => 255 - a,
        1 => mem_a,
        2 => 255,
        _ => 0,
    };
    let denom = a + b;
    if denom == 0 {
        return p;
    }
    [
        ((p[0] * a + m[0] * b + (denom >> 1)) / denom).clamp(0, 255),
        ((p[1] * a + m[1] * b + (denom >> 1)) / denom).clamp(0, 255),
        ((p[2] * a + m[2] * b + (denom >> 1)) / denom).clamp(0, 255),
    ]
}

/// Reads current color pixel `(x, y)` from RDRAM `ColorImage`.
#[inline]
fn read_fb_pixel<M: RcpMemory>(rdp: &Rdp, mem: &M, x: i32, y: i32) -> [u8; 4] {
    let w = rdp.color_image.width as usize;
    let idx = (y as usize) * w + (x as usize);
    let base = rdp.color_image.dram_addr;
    match rdp.color_image.size {
        ImageSize::Bpp16 => {
            let raw = mem.read_u16_be(base.wrapping_add((idx * 2) as u32));
            Tmem::unpack_rgba16(raw)
        }
        ImageSize::Bpp32 => {
            let a = base.wrapping_add((idx * 4) as u32);
            [
                mem.read_u8(a),
                mem.read_u8(a.wrapping_add(1)),
                mem.read_u8(a.wrapping_add(2)),
                mem.read_u8(a.wrapping_add(3)),
            ]
        }
        ImageSize::Bpp8 => {
            let v = mem.read_u8(base.wrapping_add(idx as u32));
            [v, v, v, 0xFF]
        }
        ImageSize::Bpp4 => [0, 0, 0, 0xFF],
    }
}

/// Writes one shaded/blended RGBA pixel at `(x, y)` into RDRAM `ColorImage`.
#[inline]
fn write_fb_pixel<M: RcpMemory>(rdp: &mut Rdp, mem: &mut M, x: i32, y: i32, rgba: [u8; 4]) {
    let w = rdp.color_image.width as usize;
    let idx = (y as usize) * w + (x as usize);
    let base = rdp.color_image.dram_addr;
    match rdp.color_image.size {
        ImageSize::Bpp16 => {
            let packed = Tmem::pack_rgba16(rgba);
            mem.write_u16_be(base.wrapping_add((idx * 2) as u32), packed);
        }
        ImageSize::Bpp32 => {
            let a = base.wrapping_add((idx * 4) as u32);
            mem.write_u8(a, rgba[0]);
            mem.write_u8(a.wrapping_add(1), rgba[1]);
            mem.write_u8(a.wrapping_add(2), rgba[2]);
            mem.write_u8(a.wrapping_add(3), rgba[3]);
        }
        ImageSize::Bpp8 => {
            mem.write_u8(base.wrapping_add(idx as u32), rgba[0]);
        }
        ImageSize::Bpp4 => {}
    }
    rdp.pixels_written = rdp.pixels_written.wrapping_add(1);
}

/// Writes one `CycleType::Fill` pixel directly into RDRAM `ColorImage` using `rdp.colors.fill_color`
/// (even/odd `x & 1` 16-bit halfword selection for `Bpp16`, matching real N64 hardware).
#[inline]
fn write_fill_pixel<M: RcpMemory>(rdp: &mut Rdp, mem: &mut M, x: i32, y: i32) {
    let fb_w = rdp.color_image.width as usize;
    let base = rdp.color_image.dram_addr;
    let fc = rdp.colors.fill_color;
    let idx = (y as usize) * fb_w + (x as usize);
    match rdp.color_image.size {
        ImageSize::Bpp16 => {
            let word = if (x & 1) == 0 {
                (fc >> 16) as u16
            } else {
                fc as u16
            };
            mem.write_u16_be(base.wrapping_add((idx * 2) as u32), word);
        }
        ImageSize::Bpp32 => {
            mem.write_u32_be(base.wrapping_add((idx * 4) as u32), fc);
        }
        ImageSize::Bpp8 => {
            let shift = 24 - ((x & 3) * 8);
            mem.write_u8(base.wrapping_add(idx as u32), (fc >> shift) as u8);
        }
        ImageSize::Bpp4 => {}
    }
    rdp.pixels_written = rdp.pixels_written.wrapping_add(1);
}

/// Selects blender Operand `P` (`m1a`) when `force_blend == 0`.
#[inline(always)]
const fn blender_operand_p(
    p_sel: u8,
    input_rgb: [i32; 3],
    mem_rgb: [i32; 3],
    blend_col: [u8; 4],
    fog_col: [u8; 4],
) -> [i32; 3] {
    match p_sel & 3 {
        0 => input_rgb,
        1 => mem_rgb,
        2 => [
            blend_col[0] as i32,
            blend_col[1] as i32,
            blend_col[2] as i32,
        ],
        _ => [fog_col[0] as i32, fog_col[1] as i32, fog_col[2] as i32],
    }
}

/// Full per-pixel pipeline (Z-test, CC, alpha-compare, dither, 1/2-cycle blender, Z-write, FB-write).
#[allow(clippy::too_many_arguments)]
fn shade_and_write_pixel<M: RcpMemory>(
    rdp: &mut Rdp,
    mem: &mut M,
    x: i32,
    y: i32,
    tex0: [u8; 4],
    tex1: [u8; 4],
    shade: [u8; 4],
    z18: u32,
    dz_lo: u8,
) {
    let om = rdp.other_modes;
    let w = rdp.color_image.width as usize;
    if x < 0 || y < 0 || (x as usize) >= w {
        return;
    }

    // 1. Z-buffer compare (if enabled)
    let z_eff = if om.z_source_sel_prim() {
        (rdp.colors.prim_z as u32) << 2
    } else {
        z18.min(0x3_FFFF)
    };
    let z_addr = rdp
        .z_image_addr
        .wrapping_add((((y as usize) * w + (x as usize)) * 2) as u32);
    if om.z_compare_en() {
        let old_word = mem.read_u16_be(z_addr);
        let (old_z, _) = decode_z_word(old_word);
        let pass = match om.z_mode() {
            // 3 = Decal: pass when approximately equal or closer
            3 => z_eff <= old_z.saturating_add(64),
            // 0 = Opaque, 1 = Interpenetrating, 2 = Translucent: strictly closer
            _ => z_eff < old_z,
        };
        if !pass {
            return;
        }
    }

    // 2. Color Combiner (1-cycle or 2-cycle; `LOD_FRACTION` defaults to 0xFF when `!tex_lod_en`)
    let lod_frac = if om.tex_lod_en() { 0 } else { 0xFF };
    let cc = evaluate_combiner(rdp, tex0, tex1, shade, lod_frac);

    // 3. Alpha Compare
    if om.alpha_compare_en() {
        let threshold = if om.dither_alpha_en() {
            rdp.next_noise()
        } else {
            rdp.colors.blend_color[3]
        };
        if cc[3] < threshold {
            return;
        }
    }

    // 4. Coverage × Alpha transparency discard (cutout sprites/decals)
    if om.cvg_x_alpha() && cc[3] == 0 {
        return;
    }

    // 5. RGB Dither (when 16-bit target & Bayer/Magic dither enabled)
    let mut rgb = [cc[0] as i32, cc[1] as i32, cc[2] as i32];
    if rdp.color_image.size == ImageSize::Bpp16 {
        let dither = match om.rgb_dither_sel() {
            0 => MAGIC_4X4[(y as usize) & 3][(x as usize) & 3],
            1 => BAYER_4X4[(y as usize) & 3][(x as usize) & 3],
            _ => 0,
        };
        if dither != 0 {
            for c in &mut rgb {
                *c = (*c + dither).clamp(0, 255);
            }
        }
    }

    // 6. Blender (1-cycle or 2-cycle)
    let mem_px = if om.force_blend()
        || om.image_read_en()
        || om.cycle_type() == CycleType::TwoCycle
        || (om.blend_m1a_0() & 3) == 1
    {
        read_fb_pixel(rdp, mem, x, y)
    } else {
        [0, 0, 0, 255]
    };
    let mem_rgb = [mem_px[0] as i32, mem_px[1] as i32, mem_px[2] as i32];
    let mem_a = mem_px[3] as i32;

    let final_rgb = match om.cycle_type() {
        CycleType::TwoCycle => {
            let c0 = blend_cycle(
                om.blend_m1a_0(),
                om.blend_m1b_0(),
                om.blend_m2a_0(),
                om.blend_m2b_0(),
                rgb,
                cc[3] as i32,
                mem_rgb,
                mem_a,
                rdp.colors.blend_color,
                rdp.colors.fog_color,
                shade[3] as i32,
            );
            if om.force_blend() {
                blend_cycle(
                    om.blend_m1a_1(),
                    om.blend_m1b_1(),
                    om.blend_m2a_1(),
                    om.blend_m2b_1(),
                    c0,
                    cc[3] as i32,
                    mem_rgb,
                    mem_a,
                    rdp.colors.blend_color,
                    rdp.colors.fog_color,
                    shade[3] as i32,
                )
            } else {
                blender_operand_p(
                    om.blend_m1a_1(),
                    c0,
                    mem_rgb,
                    rdp.colors.blend_color,
                    rdp.colors.fog_color,
                )
            }
        }
        CycleType::OneCycle => {
            if om.force_blend() {
                blend_cycle(
                    om.blend_m1a_0(),
                    om.blend_m1b_0(),
                    om.blend_m2a_0(),
                    om.blend_m2b_0(),
                    rgb,
                    cc[3] as i32,
                    mem_rgb,
                    mem_a,
                    rdp.colors.blend_color,
                    rdp.colors.fog_color,
                    shade[3] as i32,
                )
            } else {
                blender_operand_p(
                    om.blend_m1a_0(),
                    rgb,
                    mem_rgb,
                    rdp.colors.blend_color,
                    rdp.colors.fog_color,
                )
            }
        }
        _ => rgb,
    };

    // 7. Z-buffer update
    if om.z_update_en() {
        mem.write_u16_be(z_addr, encode_z_word(z_eff, dz_lo));
    }

    // 8. Framebuffer write
    write_fb_pixel(
        rdp,
        mem,
        x,
        y,
        [
            final_rgb[0] as u8,
            final_rgb[1] as u8,
            final_rgb[2] as u8,
            0xFF,
        ],
    );
}

/// Rasterizes RDP `FillRectangle` (`0x36`) directly into RDRAM `ColorImage`.
pub fn rasterize_fill_rect<M: RcpMemory>(rdp: &mut Rdp, w0: u64, mem: &mut M) {
    let xl = (((w0 >> 44) & 0xFFF) >> 2) as i32;
    let yl = (((w0 >> 32) & 0xFFF) >> 2) as i32;
    let xh = (((w0 >> 12) & 0xFFF) >> 2) as i32;
    let yh = ((w0 & 0xFFF) >> 2) as i32;

    let cycle = rdp.other_modes.cycle_type();
    // Fill and Copy modes are inclusive of (xl, yl); 1-cycle & 2-cycle modes are exclusive.
    let (x_end, y_end) = match cycle {
        CycleType::Fill | CycleType::Copy => (xl + 1, yl + 1),
        _ => (xl, yl),
    };

    let min_x = xh.max(rdp.scissor.min_x()).max(0);
    let min_y = yh.max(rdp.scissor.min_y()).max(0);
    let max_x = x_end
        .min(rdp.scissor.max_x())
        .min(rdp.color_image.width as i32);
    let max_y = y_end.min(rdp.scissor.max_y());

    if min_x >= max_x || min_y >= max_y {
        return;
    }

    if cycle == CycleType::Fill {
        for y in min_y..max_y {
            for x in min_x..max_x {
                write_fill_pixel(rdp, mem, x, y);
            }
        }
    } else {
        for y in min_y..max_y {
            for x in min_x..max_x {
                shade_and_write_pixel(
                    rdp,
                    mem,
                    x,
                    y,
                    [0, 0, 0, 255],
                    [0, 0, 0, 255],
                    [255, 255, 255, 255],
                    0,
                    0,
                );
            }
        }
    }
}

/// Rasterizes RDP `TextureRectangle` (`0x24`) and `TextureRectangleFlip` (`0x25`) into RDRAM.
pub fn rasterize_texture_rect<M: RcpMemory>(
    rdp: &mut Rdp,
    w0: u64,
    w1: u64,
    flip: bool,
    mem: &mut M,
) {
    let xl = (((w0 >> 44) & 0xFFF) >> 2) as i32;
    let yl = (((w0 >> 32) & 0xFFF) >> 2) as i32;
    let tile_idx = ((w0 >> 24) & 7) as usize;
    let xh = (((w0 >> 12) & 0xFFF) >> 2) as i32;
    let yh = ((w0 & 0xFFF) >> 2) as i32;

    let s_start = ((w1 >> 48) & 0xFFFF) as i16 as i32; // s10.5
    let t_start = ((w1 >> 32) & 0xFFFF) as i16 as i32; // s10.5
    let mut dsdx = ((w1 >> 16) & 0xFFFF) as i16 as i32; // s5.10
    let dtdy = (w1 & 0xFFFF) as i16 as i32; // s5.10

    let cycle = rdp.other_modes.cycle_type();
    let (x_end, y_end) = match cycle {
        CycleType::Fill | CycleType::Copy => {
            // In Copy mode, hardware outputs 4 texels per cycle so `dsdx` is programmed 4× larger.
            dsdx >>= 2;
            (xl + 1, yl + 1)
        }
        _ => (xl, yl),
    };

    let min_x = xh.max(rdp.scissor.min_x()).max(0);
    let min_y = yh.max(rdp.scissor.min_y()).max(0);
    let max_x = x_end
        .min(rdp.scissor.max_x())
        .min(rdp.color_image.width as i32);
    let max_y = y_end.min(rdp.scissor.max_y());

    if min_x >= max_x || min_y >= max_y {
        return;
    }

    let tile0 = rdp.tiles[tile_idx];
    let tile1 = rdp.tiles[(tile_idx + 1) & 7];
    let bilinear = rdp.other_modes.bilinear() && cycle != CycleType::Copy;
    let tlut_en = rdp.other_modes.tlut_en();
    let tlut_ia16 = rdp.other_modes.tlut_ia16();
    let conv = rdp.convert;

    for y in min_y..max_y {
        let dy = y - yh;
        for x in min_x..max_x {
            let dx = x - xh;
            let (s_fix, t_fix) = if flip {
                (s_start + ((dy * dsdx) >> 5), t_start + ((dx * dtdy) >> 5))
            } else {
                (s_start + ((dx * dsdx) >> 5), t_start + ((dy * dtdy) >> 5))
            };

            let tex0 = rdp
                .tmem
                .sample_tile(&tile0, s_fix, t_fix, bilinear, tlut_en, tlut_ia16, &conv);

            if cycle == CycleType::Copy {
                // Copy mode writes texels directly (honoring alpha compare threshold if enabled).
                if rdp.other_modes.alpha_compare_en() && tex0[3] < rdp.colors.blend_color[3] {
                    continue;
                }
                if rdp.other_modes.cvg_x_alpha() && tex0[3] == 0 {
                    continue;
                }
                write_fb_pixel(rdp, mem, x, y, tex0);
            } else if cycle == CycleType::Fill {
                write_fill_pixel(rdp, mem, x, y);
            } else {
                let tex1 = if cycle == CycleType::TwoCycle {
                    rdp
                        .tmem
                        .sample_tile(&tile1, s_fix, t_fix, bilinear, tlut_en, tlut_ia16, &conv)
                } else {
                    tex0
                };
                shade_and_write_pixel(
                    rdp,
                    mem,
                    x,
                    y,
                    tex0,
                    tex1,
                    [255, 255, 255, 255],
                    0,
                    0,
                );
            }
        }
    }
}

/// Combines 16-bit signed integer part + 16-bit unsigned fraction part into `s15.16` `i32`.
#[inline(always)]
const fn combine_16_16(int_part: u64, frac_part: u64) -> i32 {
    (((int_part & 0xFFFF) << 16) | (frac_part & 0xFFFF)) as i32
}

/// Sign-extends a 14-bit `s11.2` triangle Y coordinate.
#[inline(always)]
const fn sext14(raw: u64) -> i32 {
    ((((raw & 0x3FFF) as i16) << 2) >> 2) as i32
}

/// Rasterizes all 8 RDP triangle commands (`0x08..=0x0F`: Fill, Shade, Texture, Z-Buffer combinations)
/// directly into RDRAM `ColorImage` & `ZImage`.
pub fn rasterize_triangle<M: RcpMemory>(rdp: &mut Rdp, words: &[u64], mem: &mut M) {
    if words.len() < 4 {
        return;
    }
    let w0 = words[0];
    let op = ((w0 >> 56) & 0x3F) as u8;
    let lft = ((w0 >> 55) & 1) != 0;
    let tile_idx = ((w0 >> 48) & 7) as usize;
    let has_shade = (op & 4) != 0;
    let has_tex = (op & 2) != 0;
    let has_z = (op & 1) != 0;

    // Edge coefficients (words 0..4)
    let yl = sext14(w0 >> 32);
    let ym = sext14(w0 >> 16);
    let yh = sext14(w0);

    let xl_start = (words[1] >> 32) as i32; // s15.16
    let dxldy = words[1] as i32;
    let xh_start = (words[2] >> 32) as i32;
    let dxhdy = words[2] as i32;
    let xm_start = (words[3] >> 32) as i32;
    let dxmdy = words[3] as i32;

    let mut offset = 4usize;

    // Shade coefficients (8 words = words[off..off+8])
    let (
        mut r_edge,
        mut g_edge,
        mut b_edge,
        mut a_edge,
        drdx,
        dgdx,
        dbdx,
        dadx,
        drde,
        dgde,
        dbde,
        dade,
    ) = if has_shade && words.len() >= offset + 8 {
        let s = &words[offset..offset + 8];
        offset += 8;
        (
            combine_16_16(s[0] >> 48, s[2] >> 48) as i64,
            combine_16_16(s[0] >> 32, s[2] >> 32) as i64,
            combine_16_16(s[0] >> 16, s[2] >> 16) as i64,
            combine_16_16(s[0], s[2]) as i64,
            combine_16_16(s[1] >> 48, s[3] >> 48) as i64,
            combine_16_16(s[1] >> 32, s[3] >> 32) as i64,
            combine_16_16(s[1] >> 16, s[3] >> 16) as i64,
            combine_16_16(s[1], s[3]) as i64,
            combine_16_16(s[4] >> 48, s[6] >> 48) as i64,
            combine_16_16(s[4] >> 32, s[6] >> 32) as i64,
            combine_16_16(s[4] >> 16, s[6] >> 16) as i64,
            combine_16_16(s[4], s[6]) as i64,
        )
    } else {
        (
            255i64 << 16,
            255i64 << 16,
            255i64 << 16,
            255i64 << 16,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
        )
    };

    // Texture coefficients (8 words = words[off..off+8])
    let (mut s_edge, mut t_edge, mut w_edge, dsdx, dtdx, dwdx, dsde, dtde, dwde) =
        if has_tex && words.len() >= offset + 8 {
            let tx = &words[offset..offset + 8];
            offset += 8;
            (
                combine_16_16(tx[0] >> 48, tx[2] >> 48) as i64,
                combine_16_16(tx[0] >> 32, tx[2] >> 32) as i64,
                combine_16_16(tx[0] >> 16, tx[2] >> 16) as i64,
                combine_16_16(tx[1] >> 48, tx[3] >> 48) as i64,
                combine_16_16(tx[1] >> 32, tx[3] >> 32) as i64,
                combine_16_16(tx[1] >> 16, tx[3] >> 16) as i64,
                combine_16_16(tx[4] >> 48, tx[6] >> 48) as i64,
                combine_16_16(tx[4] >> 32, tx[6] >> 32) as i64,
                combine_16_16(tx[4] >> 16, tx[6] >> 16) as i64,
            )
        } else {
            (0, 0, 1i64 << 16, 0, 0, 0, 0, 0, 0)
        };

    // Depth coefficients (2 words = words[off..off+2])
    let (mut z_edge, dzdx, dzde) = if has_z && words.len() >= offset + 2 {
        let z0 = words[offset];
        let z1 = words[offset + 1];
        (
            ((z0 >> 32) as i32) as i64,
            (z0 as i32) as i64,
            ((z1 >> 32) as i32) as i64,
        )
    } else {
        (0, 0, 0)
    };

    let sc_min_x = rdp.scissor.min_x().max(0);
    let sc_max_x = rdp.scissor.max_x().min(rdp.color_image.width as i32);
    let sc_min_y = rdp.scissor.min_y().max(0);
    let sc_max_y = rdp.scissor.max_y();

    let y_start = yh >> 2;
    let y_end = yl >> 2;
    if y_end < sc_min_y || y_start >= sc_max_y {
        return;
    }

    let cycle = rdp.other_modes.cycle_type();
    let is_fill = cycle == CycleType::Fill;
    let tile0 = rdp.tiles[tile_idx];
    let tile1 = rdp.tiles[(tile_idx + 1) & 7];
    let bilinear = rdp.other_modes.bilinear();
    let persp = rdp.other_modes.persp_tex_en();
    let tlut_en = rdp.other_modes.tlut_en();
    let tlut_ia16 = rdp.other_modes.tlut_ia16();
    let two_cycle = cycle == CycleType::TwoCycle;
    let conv = rdp.convert;

    // Advance initial edge attributes if y_start < sc_min_y.
    let first_y = y_start.max(sc_min_y);
    let last_y = y_end.min(sc_max_y - 1);
    let skip_lines = (first_y - y_start) as i64;
    if skip_lines > 0 {
        r_edge += drde * skip_lines;
        g_edge += dgde * skip_lines;
        b_edge += dbde * skip_lines;
        a_edge += dade * skip_lines;
        s_edge += dsde * skip_lines;
        t_edge += dtde * skip_lines;
        w_edge += dwde * skip_lines;
        z_edge += dzde * skip_lines;
    }

    for y in first_y..=last_y {
        // Sample scanline center at `(y * 4) + 2`, clamped to `[yh, yl]` so subpixel apexes render cleanly.
        let y_q = (y * 4 + 2).clamp(yh, yl);
        let dy_h = (y_q - yh) as i64;
        let xh_cur = (xh_start as i64) + ((dy_h * (dxhdy as i64)) >> 2);
        let x_minor_cur = if y_q < ym {
            (xm_start as i64) + ((dy_h * (dxmdy as i64)) >> 2)
        } else {
            let dy_l = (y_q - ym) as i64;
            (xl_start as i64) + ((dy_l * (dxldy as i64)) >> 2)
        };

        let xh_px = (xh_cur >> 16) as i32;
        let (span_l, span_r) = if lft {
            (xh_px, (x_minor_cur >> 16) as i32)
        } else {
            ((x_minor_cur >> 16) as i32, xh_px)
        };

        let x0 = span_l.max(sc_min_x);
        let x1 = span_r.min(sc_max_x - 1);
        if x0 <= x1 {
            if is_fill {
                for x in x0..=x1 {
                    write_fill_pixel(rdp, mem, x, y);
                }
            } else {
                for x in x0..=x1 {
                    let dx = (x - xh_px) as i64;
                    let sh_px = if has_shade {
                        [
                            ((r_edge + dx * drdx) >> 16).clamp(0, 255) as u8,
                            ((g_edge + dx * dgdx) >> 16).clamp(0, 255) as u8,
                            ((b_edge + dx * dbdx) >> 16).clamp(0, 255) as u8,
                            ((a_edge + dx * dadx) >> 16).clamp(0, 255) as u8,
                        ]
                    } else {
                        [255, 255, 255, 255]
                    };

                    let (tex0, tex1) = if has_tex {
                        let s_cur = s_edge + dx * dsdx;
                        let t_cur = t_edge + dx * dtdx;
                        let w_cur = w_edge + dx * dwdx;
                        let (s_fix, t_fix) = if persp && w_cur != 0 {
                            // Perspective division: (s / w) in s10.5 (both s and w are s15.16, target is s10.5).
                            let wf = w_cur as f64;
                            let sf = ((s_cur as f64 / wf) * 32.0) as i32;
                            let tf = ((t_cur as f64 / wf) * 32.0) as i32;
                            (sf, tf)
                        } else {
                            ((s_cur >> 16) as i32, (t_cur >> 16) as i32)
                        };
                        let c0 = rdp.tmem.sample_tile(
                            &tile0, s_fix, t_fix, bilinear, tlut_en, tlut_ia16, &conv,
                        );
                        let c1 = if two_cycle {
                            rdp.tmem.sample_tile(
                                &tile1, s_fix, t_fix, bilinear, tlut_en, tlut_ia16, &conv,
                            )
                        } else {
                            c0
                        };
                        (c0, c1)
                    } else {
                        ([255, 255, 255, 255], [255, 255, 255, 255])
                    };

                    let z18 = if has_z {
                        ((z_edge + dx * dzdx) >> 13).clamp(0, 0x3_FFFF) as u32
                    } else {
                        0
                    };

                    shade_and_write_pixel(rdp, mem, x, y, tex0, tex1, sh_px, z18, 0);
                }
            }
        }

        r_edge += drde;
        g_edge += dgde;
        b_edge += dbde;
        a_edge += dade;
        s_edge += dsde;
        t_edge += dtde;
        w_edge += dwde;
        z_edge += dzde;
    }
}
