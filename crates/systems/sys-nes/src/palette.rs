// SPDX-License-Identifier: MIT
//! Mathematical NTSC YIQ 64-color × 8-emphasis palette generator and custom `.pal` loader.
//!
//! Generates all 512 color entries (`64` base NES colors × `8` PPU `$2001` emphasis bit
//! combinations) purely from Ricoh 2C02 composite video voltage levels and NTSC YIQ
//! demodulation math — zero embedded third-party lookup tables.

use core::f64::consts::TAU;

/// Total entries in a full NES palette table (64 base colors × 8 emphasis combinations).
pub const FULL_PALETTE_ENTRIES: usize = 512;

/// Complete NES RGBA8888 palette LUT (`[emphasis << 6 | color_idx] -> [R, G, B, 255]`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NesPalette {
    /// 512 entries stored as `[R, G, B, A]` (`A` is always `0xFF`).
    rgba: [[u8; 4]; FULL_PALETTE_ENTRIES],
}

impl Default for NesPalette {
    fn default() -> Self {
        Self::ntsc_mathematical()
    }
}

impl NesPalette {
    /// Synthesizes the 512-entry NTSC YIQ palette mathematically from 2C02 DAC voltage levels.
    pub fn ntsc_mathematical() -> Self {
        // Normalized 2C02 DAC voltage levels for luma rows 0..=3 (sync/blank = 0.518, white = 1.962).
        const LOW_VOLTS: [f64; 4] = [0.350, 0.518, 0.962, 1.550];
        const HIGH_VOLTS: [f64; 4] = [1.094, 1.506, 1.962, 1.962];
        const BLACK_LEVEL: f64 = 0.518;
        const WHITE_LEVEL: f64 = 1.962;
        const ATTENUATION: f64 = 0.746;
        // Phase alignment placing NTSC colorburst reference so:
        // hue 2 = blue (+133 deg), hue 6 = red (+13 deg), hue 8 = yellow (-47 deg), hue A = green (-107 deg).
        const HUE_PHASE_OFFSET_RAD: f64 = 2.059_488_5;

        let span = WHITE_LEVEL - BLACK_LEVEL;
        let mut rgba = [[0u8; 4]; FULL_PALETTE_ENTRIES];

        for emphasis in 0u8..8 {
            let emp_r = (emphasis & 0x01) != 0;
            let emp_g = (emphasis & 0x02) != 0;
            let emp_b = (emphasis & 0x04) != 0;

            for color in 0u8..64 {
                let level = usize::from((color >> 4) & 0x03);
                let chroma = color & 0x0F;

                let (lo, hi) = match chroma {
                    0x00 => (HIGH_VOLTS[level], HIGH_VOLTS[level]),
                    0x0D => (LOW_VOLTS[level], LOW_VOLTS[level]),
                    0x0E | 0x0F => (BLACK_LEVEL, BLACK_LEVEL),
                    _ => (LOW_VOLTS[level], HIGH_VOLTS[level]),
                };

                let mut y_acc = 0.0f64;
                let mut i_acc = 0.0f64;
                let mut q_acc = 0.0f64;

                for p in 0..12u8 {
                    let wave_high = if chroma == 0 || chroma >= 0x0D {
                        false
                    } else {
                        ((p + chroma) % 12) < 6
                    };
                    let mut signal = if wave_high { hi } else { lo };

                    // Color emphasis attenuates complementary subcarrier half-cycles (not $xE/$xF).
                    if chroma < 0x0E {
                        let atten = (emp_r && ((p + 4) % 12) < 6)
                            || (emp_g && ((p + 10) % 12) < 6)
                            || (emp_b && ((p + 6) % 12) < 6);
                        if atten {
                            signal *= ATTENUATION;
                        }
                    }

                    let norm = (signal - BLACK_LEVEL) / span;
                    let angle = TAU * (f64::from(p) / 12.0) + HUE_PHASE_OFFSET_RAD;
                    y_acc += norm;
                    i_acc += norm * angle.cos();
                    q_acc += norm * angle.sin();
                }

                let y = y_acc / 12.0;
                // Subcarrier demodulation gain for a 50% duty square wave.
                let i = (i_acc / 6.0) * 1.10;
                let q = (q_acc / 6.0) * 1.10;

                // Standard FCC NTSC YIQ -> RGB matrix.
                let r = y + 0.956 * i + 0.621 * q;
                let g = y - 0.272 * i - 0.647 * q;
                let b = y - 1.107 * i + 1.704 * q;

                let idx = (usize::from(emphasis) << 6) | usize::from(color);
                rgba[idx] = [to_u8(r), to_u8(g), to_u8(b), 0xFF];
            }
        }

        Self { rgba }
    }

    /// Loads a user-supplied `.pal` file (either 192 bytes for 64 RGB triples or 1536 bytes for
    /// 512 RGB triples covering all 8 emphasis combinations).
    ///
    /// Returns `None` if `bytes.len()` is neither `192` nor `1536`.
    pub fn from_pal_bytes(bytes: &[u8]) -> Option<Self> {
        let mut rgba = [[0u8; 4]; FULL_PALETTE_ENTRIES];
        match bytes.len() {
            192 => {
                // 64 base colors: generate attenuated emphasis variants mathematically.
                for emphasis in 0u8..8 {
                    let r_scale = if (emphasis & 0x01) != 0 {
                        1.0
                    } else if emphasis != 0 {
                        0.82
                    } else {
                        1.0
                    };
                    let g_scale = if (emphasis & 0x02) != 0 {
                        1.0
                    } else if emphasis != 0 {
                        0.82
                    } else {
                        1.0
                    };
                    let b_scale = if (emphasis & 0x04) != 0 {
                        1.0
                    } else if emphasis != 0 {
                        0.82
                    } else {
                        1.0
                    };
                    for c in 0..64usize {
                        let base = c * 3;
                        let r =
                            ((f64::from(bytes[base]) * r_scale).round() as i32).clamp(0, 255) as u8;
                        let g = ((f64::from(bytes[base + 1]) * g_scale).round() as i32)
                            .clamp(0, 255) as u8;
                        let b = ((f64::from(bytes[base + 2]) * b_scale).round() as i32)
                            .clamp(0, 255) as u8;
                        let idx = (usize::from(emphasis) << 6) | c;
                        rgba[idx] = [r, g, b, 0xFF];
                    }
                }
                Some(Self { rgba })
            }
            1536 => {
                for (i, rgb) in bytes.chunks_exact(3).enumerate() {
                    rgba[i] = [rgb[0], rgb[1], rgb[2], 0xFF];
                }
                Some(Self { rgba })
            }
            _ => None,
        }
    }

    /// Looks up an RGBA8888 pixel for a 6-bit NES color (`0..64`) and 3-bit emphasis (`0..8`).
    #[inline(always)]
    pub fn lookup(&self, color: u8, emphasis: u8) -> [u8; 4] {
        let idx = (usize::from(emphasis & 0x07) << 6) | usize::from(color & 0x3F);
        self.rgba[idx]
    }

    /// Looks up a packed `0xRRGGBBAA` `u32` (used by `VideoDebugSnapshot`).
    #[inline(always)]
    pub fn lookup_packed_rgba(&self, color: u8, emphasis: u8) -> u32 {
        let [r, g, b, a] = self.lookup(color, emphasis);
        u32::from_be_bytes([r, g, b, a])
    }
}

#[inline]
fn to_u8(v: f64) -> u8 {
    let clamped = v.clamp(0.0, 1.0);
    // Subtle sRGB-compatible gamma shaping keeping shadows rich and highlights crisp.
    let gamma = clamped.powf(0.92);
    (gamma * 255.0 + 0.5).clamp(0.0, 255.0) as u8
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ntsc_palette_chromatic_sanity() {
        let pal = NesPalette::ntsc_mathematical();
        // $0F is canonical black, $20 and $30 are canonical white.
        assert_eq!(pal.lookup(0x0F, 0), [0, 0, 0, 255]);
        assert_eq!(pal.lookup(0x20, 0), [255, 255, 255, 255]);
        assert_eq!(pal.lookup(0x30, 0), [255, 255, 255, 255]);

        // Hue alignment sanity:
        // $12 = blue, $16 = red, $1A = green, $28 = yellow (red+green > blue).
        let blue = pal.lookup(0x12, 0);
        assert!(blue[2] > blue[0] && blue[2] > blue[1], "blue={blue:?}");

        let red = pal.lookup(0x16, 0);
        assert!(red[0] > red[1] && red[0] > red[2], "red={red:?}");

        let green = pal.lookup(0x1A, 0);
        assert!(
            green[1] > green[0] && green[1] > green[2],
            "green={green:?}"
        );

        let yellow = pal.lookup(0x28, 0);
        assert!(
            yellow[0] > yellow[2] && yellow[1] > yellow[2],
            "yellow={yellow:?}"
        );

        // Emphasis dims white when all 3 emphasis bits are set.
        let emp_white = pal.lookup(0x20, 0x07);
        assert!(emp_white[0] < 240 && emp_white[1] < 240 && emp_white[2] < 240);
    }

    #[test]
    fn custom_pal_loader_supports_192_and_1536_bytes() {
        let mut pal192 = vec![0u8; 192];
        pal192[3] = 0x12;
        pal192[4] = 0x34;
        pal192[5] = 0x56;
        let loaded = NesPalette::from_pal_bytes(&pal192).unwrap();
        assert_eq!(loaded.lookup(1, 0), [0x12, 0x34, 0x56, 0xFF]);

        let mut pal1536 = vec![0u8; 1536];
        let idx = (5 * 64 + 7) * 3;
        pal1536[idx] = 0xAA;
        pal1536[idx + 1] = 0xBB;
        pal1536[idx + 2] = 0xCC;
        let loaded2 = NesPalette::from_pal_bytes(&pal1536).unwrap();
        assert_eq!(loaded2.lookup(7, 5), [0xAA, 0xBB, 0xCC, 0xFF]);

        assert!(NesPalette::from_pal_bytes(&[0u8; 100]).is_none());
    }
}
