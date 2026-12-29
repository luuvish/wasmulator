// SPDX-License-Identifier: MIT
//! HuC6260 Video Color Encoder (VCE):
//! - 512-entry 9-bit GRB (`GGG_RRR_BBB`, 512 unique colors) Color RAM (16 BG + 16 OBJ 16-color palettes)
//! - Dynamic dot-clock horizontal width switching: `5.37 MHz` (`256` px), `7.16 MHz` (`341` px),
//!   and `10.74 MHz` (`512` px)
//! - `262` / `263` scanline vertical frame mode (`CR` bit 2) and B&W grayscale flag (`CR` bit 7)
//! - Clean-room precomputed 512-entry RGBA8888 LUTs for both direct RGB and NTSC Composite color space
//!   matching `apps/web/src/renderer/calibration.ts`.

use serde::{Deserialize, Serialize};

use crate::profile::{PceColorSpace, PCE_LINES_PER_FRAME_262, PCE_LINES_PER_FRAME_263};

/// Total VCE Color RAM palette entries (256 BG + 256 Sprite = 512 entries).
pub const VCE_CRAM_ENTRIES: usize = 512;

/// HuC6260 dot-clock divider mode derived from VCE Control Register `$0400` bits `0..=1`.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[repr(u8)]
pub enum VceDotClock {
    /// `5.37 MHz` (`21.477 MHz / 4`), nominal `256` px wide.
    #[default]
    Mhz5_37 = 0,
    /// `7.16 MHz` (`21.477 MHz / 3`), nominal `341` px wide.
    Mhz7_16 = 1,
    /// `10.74 MHz` (`21.477 MHz / 2`), nominal `512` px wide.
    Mhz10_74 = 2,
}

impl VceDotClock {
    #[inline]
    pub const fn from_cr(cr: u8) -> Self {
        match cr & 0x03 {
            0 => Self::Mhz5_37,
            1 => Self::Mhz7_16,
            _ => Self::Mhz10_74,
        }
    }

    /// Nominal horizontal resolution width in pixels for this dot-clock mode.
    #[inline]
    pub const fn nominal_width(self) -> u16 {
        match self {
            Self::Mhz5_37 => 256,
            Self::Mhz7_16 => 341,
            Self::Mhz10_74 => 512,
        }
    }

    /// Master clocks per pixel dot (`4`, `3`, or `2`).
    #[inline]
    pub const fn master_divider(self) -> u8 {
        match self {
            Self::Mhz5_37 => 4,
            Self::Mhz7_16 => 3,
            Self::Mhz10_74 => 2,
        }
    }
}

/// Serializable HuC6260 VCE state (excludes recomputable LUTs).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct VceSaveState {
    pub cr: u8,
    pub cta: u16,
    pub cram: Vec<u16>,
}

/// Clean-room HuC6260 Video Color Encoder.
#[derive(Clone, Debug)]
pub struct Vce {
    /// Control Register (`$0400`): bits 0..1 = dot clock, bit 2 = 263 lines/blur, bit 7 = grayscale.
    pub cr: u8,
    /// 9-bit Color Table Address (`0..=511`, auto-incremented on `$0405` access).
    pub cta: u16,
    /// 512 × 9-bit GRB palette entries (`0x000..=0x1FF`: bits 8..6 = G, 5..3 = R, 2..0 = B).
    pub cram: [u16; VCE_CRAM_ENTRIES],
    /// Active color space (`Rgb` or `Composite`).
    color_space: PceColorSpace,
    /// Precomputed RGBA8888 LUT for direct 9-bit RGB (`512` entries).
    rgb_lut: [[u8; 4]; 512],
    /// Precomputed RGBA8888 LUT for NTSC composite color space (`512` entries).
    composite_lut: [[u8; 4]; 512],
    /// Precomputed RGBA8888 LUT for VCE grayscale (`CR` bit 7 = 1).
    gray_lut: [[u8; 4]; 512],
}

impl Default for Vce {
    fn default() -> Self {
        Self::new()
    }
}

impl Vce {
    pub fn new() -> Self {
        let mut rgb_lut = [[0u8; 4]; 512];
        let mut composite_lut = [[0u8; 4]; 512];
        let mut gray_lut = [[0u8; 4]; 512];

        for color9 in 0..512u16 {
            let [r, g, b] = grb333_to_rgb888(color9);
            rgb_lut[color9 as usize] = [r, g, b, 0xFF];
            let [cr, cg, cb] = apply_composite_color_space(r, g, b);
            composite_lut[color9 as usize] = [cr, cg, cb, 0xFF];
            let y =
                ((77u32 * u32::from(r) + 150u32 * u32::from(g) + 29u32 * u32::from(b)) >> 8) as u8;
            gray_lut[color9 as usize] = [y, y, y, 0xFF];
        }

        Self {
            cr: 0,
            cta: 0,
            cram: [0u16; VCE_CRAM_ENTRIES],
            color_space: PceColorSpace::Rgb,
            rgb_lut,
            composite_lut,
            gray_lut,
        }
    }

    pub fn reset(&mut self) {
        self.cr = 0;
        self.cta = 0;
        self.cram.fill(0);
    }

    #[inline]
    pub fn set_color_space(&mut self, color_space: PceColorSpace) {
        self.color_space = color_space;
    }

    #[inline]
    pub const fn color_space(&self) -> PceColorSpace {
        self.color_space
    }

    #[inline]
    pub const fn dot_clock(&self) -> VceDotClock {
        VceDotClock::from_cr(self.cr)
    }

    #[inline]
    pub const fn scanlines_per_frame(&self) -> u16 {
        if (self.cr & 0x04) != 0 {
            PCE_LINES_PER_FRAME_263
        } else {
            PCE_LINES_PER_FRAME_262
        }
    }

    #[inline]
    pub const fn is_grayscale(&self) -> bool {
        (self.cr & 0x80) != 0
    }

    /// Resolves a VCE palette index (`0..=511`) to an RGBA8888 pixel using the active LUT.
    #[inline(always)]
    pub fn lookup_rgba(&self, palette_index: u16) -> [u8; 4] {
        let color9 = (self.cram[(palette_index & 0x01FF) as usize] & 0x01FF) as usize;
        if self.is_grayscale() {
            self.gray_lut[color9]
        } else {
            match self.color_space {
                PceColorSpace::Rgb => self.rgb_lut[color9],
                PceColorSpace::Composite => self.composite_lut[color9],
            }
        }
    }

    /// CPU read from VCE register offset (`$0400..=$07FF` in hardware bank `$FF`).
    #[inline]
    pub fn read(&mut self, offset: u16) -> u8 {
        match offset & 0x07 {
            0x04 => (self.cram[self.cta as usize] & 0x00FF) as u8,
            0x05 => {
                let hi = ((self.cram[self.cta as usize] >> 8) & 0x01) as u8;
                self.cta = (self.cta + 1) & 0x01FF;
                0xFE | hi
            }
            _ => 0xFF,
        }
    }

    /// Side-effect-free peek for debugger inspection.
    #[inline]
    pub fn peek(&self, offset: u16) -> u8 {
        match offset & 0x07 {
            0x04 => (self.cram[self.cta as usize] & 0x00FF) as u8,
            0x05 => 0xFE | (((self.cram[self.cta as usize] >> 8) & 0x01) as u8),
            _ => 0xFF,
        }
    }

    /// CPU write to VCE register offset (`$0400..=$07FF` in hardware bank `$FF`).
    #[inline]
    pub fn write(&mut self, offset: u16, val: u8) {
        match offset & 0x07 {
            0x00 => {
                self.cr = val;
            }
            0x02 => {
                self.cta = (self.cta & 0x0100) | u16::from(val);
            }
            0x03 => {
                self.cta = (self.cta & 0x00FF) | (u16::from(val & 0x01) << 8);
            }
            0x04 => {
                let idx = self.cta as usize;
                self.cram[idx] = (self.cram[idx] & 0x0100) | u16::from(val);
            }
            0x05 => {
                let idx = self.cta as usize;
                self.cram[idx] = (self.cram[idx] & 0x00FF) | (u16::from(val & 0x01) << 8);
                self.cta = (self.cta + 1) & 0x01FF;
            }
            _ => {}
        }
    }

    /// Exports CRAM as raw little-endian bytes (`1024` bytes) for `DebugInspector`.
    pub fn cram_as_le_bytes(&self, offset: usize, out: &mut [u8]) -> usize {
        let total = VCE_CRAM_ENTRIES * 2;
        if offset >= total {
            return 0;
        }
        let n = out.len().min(total - offset);
        for (i, dst) in out[..n].iter_mut().enumerate() {
            let pos = offset + i;
            let entry = self.cram[pos >> 1];
            *dst = if (pos & 1) == 0 {
                (entry & 0xFF) as u8
            } else {
                ((entry >> 8) & 0x01) as u8
            };
        }
        n
    }

    /// Writes CRAM from raw little-endian bytes for `DebugInspector`.
    pub fn write_cram_le_bytes(&mut self, offset: usize, data: &[u8]) -> usize {
        let total = VCE_CRAM_ENTRIES * 2;
        if offset >= total {
            return 0;
        }
        let n = data.len().min(total - offset);
        for (i, &b) in data[..n].iter().enumerate() {
            let pos = offset + i;
            let entry = &mut self.cram[pos >> 1];
            if (pos & 1) == 0 {
                *entry = (*entry & 0x0100) | u16::from(b);
            } else {
                *entry = (*entry & 0x00FF) | (u16::from(b & 0x01) << 8);
            }
        }
        n
    }

    pub fn save_state(&self) -> VceSaveState {
        VceSaveState {
            cr: self.cr,
            cta: self.cta,
            cram: self.cram.to_vec(),
        }
    }

    pub fn load_state(&mut self, st: &VceSaveState) {
        self.cr = st.cr;
        self.cta = st.cta & 0x01FF;
        if st.cram.len() == VCE_CRAM_ENTRIES {
            for (dst, &src) in self.cram.iter_mut().zip(st.cram.iter()) {
                *dst = src & 0x01FF;
            }
        }
    }
}

/// Expands a HuC6260 9-bit GRB (`GGG_RRR_BBB`) entry to 8-bit linear RGB (`[r, g, b]`).
#[inline]
pub fn grb333_to_rgb888(color9: u16) -> [u8; 3] {
    let g3 = ((color9 >> 6) & 0x07) as u32;
    let r3 = ((color9 >> 3) & 0x07) as u32;
    let b3 = (color9 & 0x07) as u32;
    [
        ((r3 * 255 + 3) / 7) as u8,
        ((g3 * 255 + 3) / 7) as u8,
        ((b3 * 255 + 3) / 7) as u8,
    ]
}

/// Clean-room NTSC composite chroma phase (+4.5 deg) & gamma curve matching
/// `apps/web/src/renderer/calibration.ts::applyPceCompositeColorSpaceRgb`.
fn apply_composite_color_space(r: u8, g: u8, b: u8) -> [u8; 3] {
    let rn = f64::from(r) / 255.0;
    let gn = f64::from(g) / 255.0;
    let bn = f64::from(b) / 255.0;

    let y = 0.299 * rn + 0.587 * gn + 0.114 * bn;
    let i = 0.5959 * rn - 0.2746 * gn - 0.3213 * bn;
    let q = 0.2115 * rn - 0.5227 * gn + 0.3112 * bn;

    let phase_rad = 4.5_f64.to_radians();
    let cos_p = phase_rad.cos();
    let sin_p = phase_rad.sin();
    let sat = 1.06;
    let ir = (i * cos_p - q * sin_p) * sat;
    let qr = (i * sin_p + q * cos_p) * sat;
    let yc = y.powf(1.05);

    let cr = yc + 0.956 * ir + 0.621 * qr;
    let cg = yc - 0.272 * ir - 0.647 * qr;
    let cb = yc - 1.106 * ir + 1.703 * qr;

    let clamp = |v: f64| -> u8 { (v.clamp(0.0, 1.0) * 255.0).round() as u8 };
    [clamp(cr), clamp(cg), clamp(cb)]
}
