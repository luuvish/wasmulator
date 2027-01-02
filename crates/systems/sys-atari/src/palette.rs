// SPDX-License-Identifier: MIT
//! Clean-room mathematical YIQ / YUV palettes for Atari 2600 TIA (128-color NTSC, 104-color PAL)
//! and Atari 7800 MARIA (256-color NTSC & PAL), plus phosphor-persistence temporal blending and
//! NTSC 320-mode composite artifact-color synthesis.

use crate::profile::AtariRegion;

/// Packs `(r, g, b, 255)` into little-endian RGBA8888 `u32` (matches `PixelFormat::Rgba8888`).
#[inline]
pub const fn pack_rgba(r: u8, g: u8, b: u8) -> u32 {
    u32::from_le_bytes([r, g, b, 0xFF])
}

/// Unpacks a little-endian RGBA8888 `u32` into `[r, g, b, a]`.
#[inline]
pub const fn unpack_rgba(px: u32) -> [u8; 4] {
    px.to_le_bytes()
}

/// Blends two RGBA8888 pixels 50/50 for CRT phosphor persistence (bit-exact integer math).
#[inline]
pub const fn blend_phosphor_50(curr: u32, prev: u32) -> u32 {
    // Bit-exact average of each byte without overflow: ((a ^ b) >> 1) + (a & b), alpha forced 0xFF.
    ((curr & prev) + (((curr ^ prev) & 0xFEFE_FEFE) >> 1)) | 0xFF00_0000
}

/// Computes a single NTSC/PAL YIQ color entry from hue phase angle (degrees), saturation, and
/// luminance `[0.0..=1.0]`.
fn yiq_to_rgba(y: f32, angle_deg: f32, sat: f32) -> u32 {
    let rad = angle_deg.to_radians();
    let i = sat * rad.cos();
    let q = sat * rad.sin();
    let r = (y + 0.956 * i + 0.621 * q).clamp(0.0, 1.0);
    let g = (y - 0.272 * i - 0.647 * q).clamp(0.0, 1.0);
    let b = (y - 1.106 * i + 1.703 * q).clamp(0.0, 1.0);
    pack_rgba(
        (r * 255.0 + 0.5) as u8,
        (g * 255.0 + 0.5) as u8,
        (b * 255.0 + 0.5) as u8,
    )
}

/// Generates the clean-room 128-entry NTSC TIA palette (`16` hues × `8` luminances).
///
/// Hue `0` is achromatic grayscale; hues `1..=15` step cleanly around the NTSC color burst
/// delay line (~25.7°/step starting at golden-yellow hue 1).
pub fn build_tia_ntsc_palette() -> [u32; 128] {
    let mut table = [pack_rgba(0, 0, 0); 128];
    for hue in 0u8..16 {
        for lum in 0u8..8 {
            let idx = ((hue as usize) << 3) | (lum as usize);
            let y = if hue == 0 {
                (f32::from(lum) / 7.0) * 0.92
            } else {
                0.08 + (f32::from(lum) / 7.0) * 0.80
            };
            if hue == 0 {
                let g = (y * 255.0 + 0.5) as u8;
                table[idx] = pack_rgba(g, g, g);
            } else {
                // NTSC TIA color burst delay line: Hue 1 ~ yellow/gold, progressing through
                // orange, red, magenta, purple, blue, cyan, teal, green, olive.
                let angle_deg = 33.0 - f32::from(hue - 1) * 24.5;
                table[idx] = yiq_to_rgba(y, angle_deg, 0.28);
            }
        }
    }
    table
}

/// Generates the clean-room 128-entry PAL TIA palette (`104` unique colors: hues `0, 1, 14, 15`
/// are achromatic grayscale; hues `2..=13` are 12 chroma hues × 8 luminances = 96 chroma + 8 gray).
pub fn build_tia_pal_palette() -> [u32; 128] {
    // PAL TIA hue-to-angle mapping (standard PAL delay-line alternating phase order).
    const PAL_HUE_ANGLES: [Option<f32>; 16] = [
        None,        // 0x0x: grayscale
        None,        // 0x1x: grayscale
        Some(28.0),  // 0x2x: gold / yellow-orange
        Some(150.0), // 0x3x: yellow-green
        Some(5.0),   // 0x4x: orange-red
        Some(182.0), // 0x5x: green
        Some(338.0), // 0x6x: red-magenta
        Some(212.0), // 0x7x: teal-green
        Some(305.0), // 0x8x: purple-magenta
        Some(242.0), // 0x9x: cyan-blue
        Some(275.0), // 0xAx: violet-blue
        Some(258.0), // 0xBx: cobalt blue
        Some(288.0), // 0xCx: indigo
        Some(230.0), // 0xDx: sky blue
        None,        // 0xEx: grayscale
        None,        // 0xFx: grayscale
    ];

    let mut table = [pack_rgba(0, 0, 0); 128];
    for hue in 0u8..16 {
        for lum in 0u8..8 {
            let idx = ((hue as usize) << 3) | (lum as usize);
            match PAL_HUE_ANGLES[usize::from(hue)] {
                None => {
                    let y = (f32::from(lum) / 7.0) * 0.92;
                    let g = (y * 255.0 + 0.5) as u8;
                    table[idx] = pack_rgba(g, g, g);
                }
                Some(angle_deg) => {
                    let y = 0.08 + (f32::from(lum) / 7.0) * 0.80;
                    table[idx] = yiq_to_rgba(y, angle_deg, 0.27);
                }
            }
        }
    }
    table
}

/// Generates the clean-room 256-entry Atari 7800 MARIA NTSC palette (`16` hues × `16` luminances).
pub fn build_maria_ntsc_palette() -> [u32; 256] {
    let mut table = [pack_rgba(0, 0, 0); 256];
    for hue in 0u8..16 {
        for lum in 0u8..16 {
            let idx = ((hue as usize) << 4) | (lum as usize);
            if hue == 0 {
                let y = (f32::from(lum) / 15.0) * 0.95;
                let g = (y * 255.0 + 0.5) as u8;
                table[idx] = pack_rgba(g, g, g);
            } else {
                let y = 0.06 + (f32::from(lum) / 15.0) * 0.84;
                let angle_deg = 33.0 - f32::from(hue - 1) * 24.5;
                table[idx] = yiq_to_rgba(y, angle_deg, 0.28);
            }
        }
    }
    table
}

/// Generates the clean-room 256-entry Atari 7800 MARIA PAL palette (`16` hues × `16` luminances).
pub fn build_maria_pal_palette() -> [u32; 256] {
    let mut table = [pack_rgba(0, 0, 0); 256];
    for hue in 0u8..16 {
        for lum in 0u8..16 {
            let idx = ((hue as usize) << 4) | (lum as usize);
            if hue == 0 {
                let y = (f32::from(lum) / 15.0) * 0.95;
                let g = (y * 255.0 + 0.5) as u8;
                table[idx] = pack_rgba(g, g, g);
            } else {
                let y = 0.06 + (f32::from(lum) / 15.0) * 0.84;
                // PAL MARIA shifts chroma order slightly relative to NTSC.
                let angle_deg = 12.0 - f32::from(hue - 1) * 24.0;
                table[idx] = yiq_to_rgba(y, angle_deg, 0.27);
            }
        }
    }
    table
}

/// Runtime palette cache holding precomputed TIA (128) and MARIA (256) RGBA8888 tables.
#[derive(Clone, Debug)]
pub struct AtariPalettes {
    pub tia_ntsc: [u32; 128],
    pub tia_pal: [u32; 128],
    pub maria_ntsc: [u32; 256],
    pub maria_pal: [u32; 256],
}

impl Default for AtariPalettes {
    fn default() -> Self {
        Self::new()
    }
}

impl AtariPalettes {
    pub fn new() -> Self {
        Self {
            tia_ntsc: build_tia_ntsc_palette(),
            tia_pal: build_tia_pal_palette(),
            maria_ntsc: build_maria_ntsc_palette(),
            maria_pal: build_maria_pal_palette(),
        }
    }

    #[inline]
    pub fn tia(&self, region: AtariRegion) -> &[u32; 128] {
        match region {
            AtariRegion::Ntsc => &self.tia_ntsc,
            AtariRegion::Pal => &self.tia_pal,
        }
    }

    #[inline]
    pub fn maria(&self, region: AtariRegion) -> &[u32; 256] {
        match region {
            AtariRegion::Ntsc => &self.maria_ntsc,
            AtariRegion::Pal => &self.maria_pal,
        }
    }
}

/// Applies clean-room NTSC composite artifact-color synthesis to a 320-pixel Atari 7800 scanline.
///
/// On NTSC composite monitors, alternating high-frequency `320`-mode pixel pairs (`7.16 MHz` dot
/// clock = `2×` the `3.58 MHz` color subcarrier) produce characteristic orange/amber (even-dot
/// high) and cyan/blue (odd-dot high) artifact hues while preserving solid white (`11`) and black
/// (`00`).
pub fn apply_ntsc_artifact_line(line: &mut [u32; 320]) {
    let mut prev = line[0];
    let mut out = [0u32; 320];
    for x in 0..320 {
        let curr = line[x];
        let next = line[(x + 1).min(319)];
        let [cr, cg, cb, _] = unpack_rgba(curr);
        let [pr, pg, pb, _] = unpack_rgba(prev);
        let [nr, ng, nb, _] = unpack_rgba(next);

        let y_c = (u32::from(cr) * 77 + u32::from(cg) * 150 + u32::from(cb) * 29) >> 8;
        let y_p = (u32::from(pr) * 77 + u32::from(pg) * 150 + u32::from(pb) * 29) >> 8;
        let y_n = (u32::from(nr) * 77 + u32::from(ng) * 150 + u32::from(nb) * 29) >> 8;

        // Detect sharp luma contrast characteristic of 1-pixel alternating 320-mode patterns.
        let avg_nb = (y_p + y_n) >> 1;
        let diff = y_c as i32 - avg_nb as i32;
        if diff.abs() >= 36 {
            let luma = ((y_c + avg_nb) >> 1) as i32;
            // Even pixels skew warm (orange/brown), odd pixels skew cool (cyan/blue).
            let sign = if (x & 1) == 0 { diff } else { -diff };
            let boost = (sign * 3) >> 2;
            let r = (luma + boost).clamp(0, 255) as u8;
            let g = (luma + (boost >> 3)).clamp(0, 255) as u8;
            let b = (luma - boost).clamp(0, 255) as u8;
            out[x] = pack_rgba(r, g, b);
        } else {
            out[x] = curr;
        }
        prev = curr;
    }
    line.copy_from_slice(&out);
}
