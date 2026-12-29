// SPDX-License-Identifier: MIT
//! Clean-room Sharp X68000 / X68030 Multi-Layer Video Subsystem:
//! - **CRTC** (`$E80000..$E80481`): `R00`–`R23` programmable timing (`256×256`, `512×512`,
//!   `768×512`, `1024×512`, progressive & interlaced), `R09` raster compare IRQ, hardware scroll
//!   per plane, parallel TVRAM plane write masks (`R21`/`R23`), and 4-line text raster copy (`R22`).
//! - **Text Plane (`TVRAM`, 512 KiB)**: `1024×1024` 4-plane planar bitmap (`$E00000..$E7FFFF`),
//!   16-color text palette (`$E82200..$E8221F`).
//! - **Graphics Plane (`GVRAM`, 512 KiB)**: 4p×16c / 2p×256c / 1p×65536c RGB555I / `1024×1024` 16c.
//! - **Cynthia Sprite/BG Engine (`$EB0000..$EBFFFF`)**: 128 `16×16` sprites (16/line authentic
//!   limit or 128/line extended toggle) + `BG0`/`BG1` scrollable `8×8` or `16×16` tilemaps.
//! - **Vicon Video Controller (`$E82000..$E826FF`)**: 512-entry GRB555I palette, dynamic layer
//!   priority (`R1`), special-priority half-color translucency (`R2`), color-0 transparency, and
//!   live layer visibility toggles (`X68kVideoOptions`).

use serde::{Deserialize, Serialize};
use wasmulator_core_api::InterlaceField;

use crate::profile::{X68kVideoOptions, X68K_DISPLAY_MAX_HEIGHT, X68K_DISPLAY_MAX_WIDTH};

/// Total GVRAM size in bytes (`512 KiB` = `262,144` × `u16` pixel words).
pub const GVRAM_BYTES: usize = 512 * 1024;
/// Total GVRAM size in 16-bit words (`512 × 512`).
pub const GVRAM_WORDS: usize = GVRAM_BYTES / 2;
/// Total TVRAM size in bytes (`512 KiB` = `4` planes × `128 KiB`).
pub const TVRAM_BYTES: usize = 512 * 1024;
/// Single TVRAM bitplane size (`128 KiB` = `1024` lines × `128` bytes/line).
pub const TVRAM_PLANE_BYTES: usize = 128 * 1024;
/// Cynthia PCG + BG shared RAM size (`32 KiB` at `$EB8000..$EBFFFF`).
pub const CYNTHIA_RAM_BYTES: usize = 32 * 1024;
/// Number of hardware Cynthia sprites (`128`).
pub const CYNTHIA_SPRITE_COUNT: usize = 128;
/// Authentic per-scanline Cynthia sprite limit (`16`).
pub const CYNTHIA_HW_SPRITE_LIMIT: usize = 16;

/// Converts a Sharp X68000 16-bit `GRB555I` color (`GGGG_GRRR_RRBB_BBBI`) into packed RGBA8888
/// (`[r, g, b, 255]`, returned as `u32` little-endian `0xFF_BB_GG_RR` for fast bulk copy).
#[inline(always)]
pub const fn grb555i_to_rgba_u32(word: u16) -> u32 {
    let i = word & 1;
    let g6 = (((word >> 11) & 0x1F) << 1) | i;
    let r6 = (((word >> 6) & 0x1F) << 1) | i;
    let b6 = (((word >> 1) & 0x1F) << 1) | i;
    let r8 = ((r6 << 2) | (r6 >> 4)) as u32;
    let g8 = ((g6 << 2) | (g6 >> 4)) as u32;
    let b8 = ((b6 << 2) | (b6 >> 4)) as u32;
    0xFF00_0000 | (b8 << 16) | (g8 << 8) | r8
}

/// Blends two packed RGBA8888 colors at 50% / 50% (Vicon half-color translucency).
#[inline(always)]
const fn blend_half_rgba(a: u32, b: u32) -> u32 {
    let r = (((a & 0xFF) + (b & 0xFF)) >> 1) & 0xFF;
    let g = ((((a >> 8) & 0xFF) + ((b >> 8) & 0xFF)) >> 1) & 0xFF;
    let bl = ((((a >> 16) & 0xFF) + ((b >> 16) & 0xFF)) >> 1) & 0xFF;
    0xFF00_0000 | (bl << 16) | (g << 8) | r
}

/// Applies X68000 System Port contrast (`0..=15`) to a packed RGBA8888 color.
#[inline(always)]
const fn apply_contrast(rgba: u32, contrast: u8) -> u32 {
    if contrast >= 15 {
        return rgba;
    }
    let scale = (contrast as u32) + 1;
    let r = ((rgba & 0xFF) * scale) >> 4;
    let g = (((rgba >> 8) & 0xFF) * scale) >> 4;
    let b = (((rgba >> 16) & 0xFF) * scale) >> 4;
    0xFF00_0000 | (b << 16) | (g << 8) | r
}

/// Single Cynthia hardware sprite entry (`8` bytes at `$EB0000 + idx * 8`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct CynthiaSprite {
    pub x: u16,
    pub y: u16,
    pub attr: u16,
    pub prio: u16,
}

/// Serializable SaveState snapshot of video register state (excluding large bulk VRAM arrays
/// which are saved in dedicated TLV sections for clean diffing/inspection).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct X68kVideoRegState {
    pub crtc_regs: [u16; 24],
    pub crtc_ctrl: u8,
    pub gpal: Vec<u16>,
    pub tpal: Vec<u16>,
    pub vicon_r0: u16,
    pub vicon_r1: u16,
    pub vicon_r2: u16,
    pub bg_scroll_x: [u16; 2],
    pub bg_scroll_y: [u16; 2],
    pub bg_ctrl: u16,
    pub sp_htotal: u16,
    pub sp_hdisp: u16,
    pub sp_vdisp: u16,
    pub sp_res: u16,
    pub sprites: Vec<CynthiaSprite>,
    pub interlace_odd: bool,
    pub active_width: u16,
    pub active_height: u16,
    pub interlaced: bool,
}

/// Complete Sharp X68000 / X68030 Video Subsystem (CRTC + Vicon + Cynthia + GVRAM + TVRAM).
pub struct X68kVideo {
    /// CRTC registers `R00..R23` (`$E80000..$E8002E`).
    pub crtc_regs: [u16; 24],
    /// CRTC control port (`$E80481`).
    pub crtc_ctrl: u8,
    /// Vicon GVRAM palette (`256 × u16` GRB555I at `$E82000..$E821FF`).
    pub gpal: [u16; 256],
    /// Vicon Text / Sprite / BG palette (`256 × u16` GRB555I at `$E82200..$E823FF`).
    pub tpal: [u16; 256],
    /// Vicon Screen Mode (`R0` at `$E82400`).
    pub vicon_r0: u16,
    /// Vicon Layer Priority (`R1` at `$E82500`).
    pub vicon_r1: u16,
    /// Vicon Display Control / Special Priority (`R2` at `$E82600`).
    pub vicon_r2: u16,

    /// Cynthia 128 sprites (`$EB0000..$EB03FF`).
    pub sprites: [CynthiaSprite; CYNTHIA_SPRITE_COUNT],
    /// Cynthia BG0/BG1 scroll registers (`$EB0800..$EB0807`).
    pub bg_scroll_x: [u16; 2],
    pub bg_scroll_y: [u16; 2],
    /// Cynthia BG Control (`$EB0808`).
    pub bg_ctrl: u16,
    /// Cynthia timing & resolution registers (`$EB080A..$EB0811`).
    pub sp_htotal: u16,
    pub sp_hdisp: u16,
    pub sp_vdisp: u16,
    pub sp_res: u16,

    /// 512 KiB Graphics VRAM stored as `262,144` native 16-bit words (`$C00000..$DFFFFF`).
    pub gvram: Vec<u16>,
    /// 512 KiB Text VRAM stored as 4 contiguous 128 KiB planes (`$E00000..$E7FFFF`).
    pub tvram: Vec<u8>,
    /// 32 KiB Cynthia PCG & BG tilemap RAM (`$EB8000..$EBFFFF`).
    pub cynthia_ram: Vec<u8>,

    /// Live host layer visibility and extended sprite limit options.
    pub options: X68kVideoOptions,
    /// Active frame resolution and interlace state.
    pub active_width: u16,
    pub active_height: u16,
    pub interlaced: bool,
    pub interlace_odd: bool,

    /// Pre-allocated RGBA8888 framebuffer (`1024 × 512 × 4` bytes) rendered scanline-by-scanline.
    pub framebuffer: Vec<u8>,
    /// Pre-allocated per-scanline scratch buffers (zero heap allocation in render hot loop).
    line_gr: [u32; X68K_DISPLAY_MAX_WIDTH as usize],
    line_gr_opaque: [u8; X68K_DISPLAY_MAX_WIDTH as usize],
    line_gr_special: [u8; X68K_DISPLAY_MAX_WIDTH as usize],
    line_tx: [u32; X68K_DISPLAY_MAX_WIDTH as usize],
    line_tx_opaque: [u8; X68K_DISPLAY_MAX_WIDTH as usize],
    line_sp: [u32; X68K_DISPLAY_MAX_WIDTH as usize],
    line_sp_opaque: [u8; X68K_DISPLAY_MAX_WIDTH as usize],
}

impl Default for X68kVideo {
    fn default() -> Self {
        Self::new()
    }
}

impl X68kVideo {
    pub fn new() -> Self {
        let mut v = Self {
            crtc_regs: [0; 24],
            crtc_ctrl: 0,
            gpal: [0; 256],
            tpal: [0; 256],
            vicon_r0: 0,
            vicon_r1: 0x06E4,
            vicon_r2: 0x0020, // Text enabled by default
            sprites: [CynthiaSprite::default(); CYNTHIA_SPRITE_COUNT],
            bg_scroll_x: [0; 2],
            bg_scroll_y: [0; 2],
            bg_ctrl: 0,
            sp_htotal: 0x0011,
            sp_hdisp: 0x0004,
            sp_vdisp: 0x0028,
            sp_res: 0x0015,
            gvram: vec![0u16; GVRAM_WORDS],
            tvram: vec![0u8; TVRAM_BYTES],
            cynthia_ram: vec![0u8; CYNTHIA_RAM_BYTES],
            options: X68kVideoOptions::default(),
            active_width: 512,
            active_height: 512,
            interlaced: false,
            interlace_odd: false,
            framebuffer: vec![
                0u8;
                (X68K_DISPLAY_MAX_WIDTH as usize)
                    * (X68K_DISPLAY_MAX_HEIGHT as usize)
                    * 4
            ],
            line_gr: [0; X68K_DISPLAY_MAX_WIDTH as usize],
            line_gr_opaque: [0; X68K_DISPLAY_MAX_WIDTH as usize],
            line_gr_special: [0; X68K_DISPLAY_MAX_WIDTH as usize],
            line_tx: [0; X68K_DISPLAY_MAX_WIDTH as usize],
            line_tx_opaque: [0; X68K_DISPLAY_MAX_WIDTH as usize],
            line_sp: [0; X68K_DISPLAY_MAX_WIDTH as usize],
            line_sp_opaque: [0; X68K_DISPLAY_MAX_WIDTH as usize],
        };
        v.reset();
        v
    }

    pub fn reset(&mut self) {
        self.crtc_regs = [
            0x005B, // R00 H-Total
            0x0009, // R01 H-Sync End
            0x0011, // R02 H-Disp Start
            0x0051, // R03 H-Disp End (512 px)
            0x0237, // R04 V-Total (567)
            0x0005, // R05 V-Sync End
            0x0028, // R06 V-Disp Start (40)
            0x0228, // R07 V-Disp End (552 -> 512 lines)
            0x001B, // R08 Ext Sync
            0x0000, // R09 Raster IRQ Compare
            0, 0, 0, 0, 0, 0, 0, 0, 0, 0,      // R10..R19 Scroll X/Y
            0x0015, // R20 Mode (31 kHz 512x512 16c)
            0x0000, // R21 Text parallel mask
            0x0000, // R22 Raster copy src/dst
            0x0000, // R23 Text bitmask
        ];
        self.crtc_ctrl = 0;
        self.gpal.fill(0);
        self.tpal.fill(0);
        self.reset_default_text_palette();
        self.vicon_r0 = 0x0000;
        self.vicon_r1 = 0x06E4;
        self.vicon_r2 = 0x0021; // Text + GP0 ON
        self.sprites.fill(CynthiaSprite::default());
        self.bg_scroll_x = [0; 2];
        self.bg_scroll_y = [0; 2];
        self.bg_ctrl = 0;
        self.sp_htotal = 0x0011;
        self.sp_hdisp = 0x0004;
        self.sp_vdisp = 0x0028;
        self.sp_res = 0x0015;
        self.gvram.fill(0);
        self.tvram.fill(0);
        self.cynthia_ram.fill(0);
        self.active_width = 512;
        self.active_height = 512;
        self.interlaced = false;
        self.interlace_odd = false;
        self.framebuffer.fill(0);
    }

    /// Loads standard X68000 default 16-color Text palette (`0..=15`) into `tpal`.
    pub fn reset_default_text_palette(&mut self) {
        const DEFAULTS: [u16; 16] = [
            0x0000, // 0: Black
            0x003E, // 1: Blue
            0x07C0, // 2: Red
            0x07FE, // 3: Magenta
            0xF800, // 4: Green
            0xF83E, // 5: Cyan
            0xFFC0, // 6: Yellow
            0xFFFE, // 7: White
            0x5294, // 8: Dark Gray
            0x001E, // 9: Dim Blue
            0x03C0, // 10: Dim Red
            0x03DE, // 11: Dim Magenta
            0x7800, // 12: Dim Green
            0x781E, // 13: Dim Cyan
            0x7BC0, // 14: Dim Yellow
            0xB5B6, // 15: Light Gray
        ];
        self.tpal[0..16].copy_from_slice(&DEFAULTS);
    }

    /// Recomputes dynamic active `(width, height, interlaced)` from CRTC `R02/R03`, `R06/R07`, and `R20`.
    pub fn update_active_geometry(&mut self) {
        let r20 = self.crtc_regs[20];
        let h_mode = r20 & 0x03;
        let v_mode = (r20 >> 2) & 0x03;
        let is_31k = (r20 & 0x10) != 0;

        let crtc_w = self.crtc_regs[3]
            .saturating_sub(self.crtc_regs[2])
            .saturating_mul(8);
        let raw_h = self.crtc_regs[7].saturating_sub(self.crtc_regs[6]);

        let width = if (256..=1024).contains(&crtc_w) && crtc_w.is_multiple_of(64) {
            crtc_w
        } else {
            match h_mode {
                0 => 256,
                1 => 512,
                2 => 768,
                _ => {
                    if (r20 & 0x0400) != 0 {
                        1024
                    } else {
                        512
                    }
                }
            }
        };

        let interlaced = v_mode == 2;
        let height = if interlaced {
            512
        } else if (200..=512).contains(&raw_h) {
            if !is_31k && v_mode == 0 && raw_h <= 288 {
                256
            } else if raw_h >= 480 {
                512
            } else if raw_h <= 264 {
                256
            } else {
                raw_h.min(X68K_DISPLAY_MAX_HEIGHT)
            }
        } else if v_mode == 0 && !is_31k {
            256
        } else {
            512
        };

        self.active_width = width.clamp(256, X68K_DISPLAY_MAX_WIDTH);
        self.active_height = height.clamp(256, X68K_DISPLAY_MAX_HEIGHT);
        self.interlaced = interlaced;
    }

    /// Returns total raster lines per frame (`V-Total + 1`, clamped to sane CRT bounds `262..=600`).
    #[inline]
    pub fn total_scanlines(&self) -> u16 {
        let r04 = self.crtc_regs[4].saturating_add(1);
        if (260..=625).contains(&r04) {
            r04
        } else if self.active_height <= 256 {
            262
        } else {
            568
        }
    }

    /// Returns the first visible scanline (`R06`, clamped within frame).
    #[inline]
    pub fn vdisp_start(&self) -> u16 {
        let total = self.total_scanlines();
        let start = self.crtc_regs[6];
        if start < total && total - start >= self.active_height {
            start
        } else {
            total.saturating_sub(self.active_height) / 2
        }
    }

    /// Returns the CRTC `R09` raster compare scanline.
    #[inline]
    pub const fn raster_compare_line(&self) -> u16 {
        self.crtc_regs[9] & 0x03FF
    }

    /// Returns the active interlace field tag for [`wasmulator_core_api::VideoSink::present`].
    #[inline]
    pub const fn interlace_field(&self) -> InterlaceField {
        if !self.interlaced {
            InterlaceField::Progressive
        } else if self.interlace_odd {
            InterlaceField::Odd
        } else {
            InterlaceField::Even
        }
    }

    // =========================================================================
    // CRTC Register I/O (`$E80000..$E80481`)
    // =========================================================================

    #[inline]
    pub const fn read_crtc16(&self, offset: usize) -> u16 {
        if offset < 0x30 {
            self.crtc_regs[offset >> 1]
        } else if offset == 0x480 {
            self.crtc_ctrl as u16
        } else {
            0x0000
        }
    }

    #[inline]
    pub const fn read_crtc8(&self, offset: usize) -> u8 {
        let w = self.read_crtc16(offset & !1);
        if (offset & 1) == 0 {
            (w >> 8) as u8
        } else {
            w as u8
        }
    }

    pub fn write_crtc16(&mut self, offset: usize, val: u16) {
        if offset < 0x30 {
            let idx = offset >> 1;
            self.crtc_regs[idx] = val;
            if matches!(idx, 0..=8 | 20) {
                self.update_active_geometry();
            }
        } else if offset == 0x480 {
            self.write_crtc_ctrl(val as u8);
        }
    }

    pub fn write_crtc8(&mut self, offset: usize, val: u8) {
        if offset < 0x30 {
            let idx = offset >> 1;
            let cur = self.crtc_regs[idx];
            let next = if (offset & 1) == 0 {
                (cur & 0x00FF) | (u16::from(val) << 8)
            } else {
                (cur & 0xFF00) | u16::from(val)
            };
            self.crtc_regs[idx] = next;
            if matches!(idx, 0..=8 | 20) {
                self.update_active_geometry();
            }
        } else if offset == 0x481 || offset == 0x480 {
            self.write_crtc_ctrl(val);
        }
    }

    fn write_crtc_ctrl(&mut self, val: u8) {
        self.crtc_ctrl = val;
        if (val & 0x08) != 0 {
            // Execute CRTC 4-line TVRAM Raster Copy (R22 hi -> R22 lo, planes R21 bits 3..0)
            self.execute_raster_copy();
            self.crtc_ctrl &= !0x08;
        }
        if (val & 0x02) != 0 {
            // Fast Clear GVRAM
            let mask = self.crtc_regs[21] & 0x000F;
            if mask == 0x000F || mask == 0 {
                self.gvram.fill(0);
            } else {
                let mut clear_bits = 0u16;
                if (mask & 1) != 0 {
                    clear_bits |= 0x000F;
                }
                if (mask & 2) != 0 {
                    clear_bits |= 0x00F0;
                }
                if (mask & 4) != 0 {
                    clear_bits |= 0x0F00;
                }
                if (mask & 8) != 0 {
                    clear_bits |= 0xF000;
                }
                let keep = !clear_bits;
                for w in &mut self.gvram {
                    *w &= keep;
                }
            }
            self.crtc_ctrl &= !0x02;
        }
    }

    fn execute_raster_copy(&mut self) {
        let src_block = usize::from((self.crtc_regs[22] >> 8) & 0xFF);
        let dst_block = usize::from(self.crtc_regs[22] & 0xFF);
        if src_block == dst_block {
            return;
        }
        let src_off = src_block * 4 * 128;
        let dst_off = dst_block * 4 * 128;
        let plane_mask = self.crtc_regs[21] & 0x000F;
        let active_mask = if plane_mask == 0 { 0x000F } else { plane_mask };
        for plane in 0..4usize {
            if (active_mask & (1 << plane)) != 0 {
                let base = plane * TVRAM_PLANE_BYTES;
                self.tvram
                    .copy_within(base + src_off..base + src_off + 512, base + dst_off);
            }
        }
    }

    // =========================================================================
    // Vicon / Palette Register I/O (`$E82000..$E826FF`)
    // =========================================================================

    #[inline]
    pub const fn read_vicon16(&self, offset: usize) -> u16 {
        if offset < 0x200 {
            self.gpal[offset >> 1]
        } else if offset < 0x400 {
            self.tpal[(offset - 0x200) >> 1]
        } else if offset < 0x500 {
            self.vicon_r0
        } else if offset < 0x600 {
            self.vicon_r1
        } else if offset < 0x700 {
            self.vicon_r2
        } else {
            0x0000
        }
    }

    #[inline]
    pub const fn read_vicon8(&self, offset: usize) -> u8 {
        let w = self.read_vicon16(offset & !1);
        if (offset & 1) == 0 {
            (w >> 8) as u8
        } else {
            w as u8
        }
    }

    #[inline]
    pub fn write_vicon16(&mut self, offset: usize, val: u16) {
        if offset < 0x200 {
            self.gpal[offset >> 1] = val;
        } else if offset < 0x400 {
            self.tpal[(offset - 0x200) >> 1] = val;
        } else if offset < 0x500 {
            self.vicon_r0 = val & 0x0007;
        } else if offset < 0x600 {
            self.vicon_r1 = val & 0x3FFF;
        } else if offset < 0x700 {
            self.vicon_r2 = val & 0x7FFF;
        }
    }

    #[inline]
    pub fn write_vicon8(&mut self, offset: usize, val: u8) {
        let cur = self.read_vicon16(offset & !1);
        let next = if (offset & 1) == 0 {
            (cur & 0x00FF) | (u16::from(val) << 8)
        } else {
            (cur & 0xFF00) | u16::from(val)
        };
        self.write_vicon16(offset & !1, next);
    }

    // =========================================================================
    // GVRAM Bus Access (`$C00000..$DFFFFF`, 2 MiB logical aperture -> 512 KiB RAM)
    // =========================================================================

    #[inline(always)]
    const fn gvram_bus_mode(&self) -> u8 {
        // CRTC R20 bits 10..8 control GVRAM memory organization:
        // bit 10 (0x0400) = 1024x1024 16c; bits 9..8: 0=16c, 1=256c, 2/3=65536c
        let r20 = self.crtc_regs[20];
        if (r20 & 0x0400) != 0 {
            4
        } else {
            ((r20 >> 8) & 0x03) as u8
        }
    }

    /// Reads one 16-bit word from GVRAM aperture (`offset = addr - 0xC00000`, `0..0x200000`).
    #[inline]
    pub fn read_gvram16(&self, offset: usize) -> u16 {
        let mode = self.gvram_bus_mode();
        match mode {
            0 => {
                // 4 pages x 512 KiB (16-color nibbles)
                let page = (offset >> 19) & 0x03;
                let idx = (offset >> 1) & 0x3_FFFF;
                let shift = page * 4;
                (self.gvram[idx] >> shift) & 0x000F
            }
            1 => {
                // 2 pages x 512 KiB (256-color bytes)
                let page = (offset >> 19) & 0x01;
                let idx = (offset >> 1) & 0x3_FFFF;
                let shift = page * 8;
                (self.gvram[idx] >> shift) & 0x00FF
            }
            4 => {
                // 1024x1024 16-color unified plane
                let x = (offset >> 1) & 0x3FF;
                let y = (offset >> 11) & 0x3FF;
                let page = ((y >> 9) << 1) | (x >> 9);
                let idx = ((y & 511) << 9) | (x & 511);
                (self.gvram[idx] >> (page * 4)) & 0x000F
            }
            _ => {
                // 65536-color 16-bit direct RGB555I
                let idx = (offset >> 1) & 0x3_FFFF;
                self.gvram[idx]
            }
        }
    }

    #[inline]
    pub fn read_gvram8(&self, offset: usize) -> u8 {
        let w = self.read_gvram16(offset & !1);
        if (offset & 1) == 0 {
            (w >> 8) as u8
        } else {
            w as u8
        }
    }

    /// Writes one 16-bit word to GVRAM aperture (`offset = addr - 0xC00000`).
    #[inline]
    pub fn write_gvram16(&mut self, offset: usize, val: u16) {
        let mode = self.gvram_bus_mode();
        match mode {
            0 => {
                let page = (offset >> 19) & 0x03;
                let idx = (offset >> 1) & 0x3_FFFF;
                let shift = page * 4;
                let mask = !(0x000Fu16 << shift);
                self.gvram[idx] = (self.gvram[idx] & mask) | ((val & 0x000F) << shift);
            }
            1 => {
                let page = (offset >> 19) & 0x01;
                let idx = (offset >> 1) & 0x3_FFFF;
                let shift = page * 8;
                let mask = !(0x00FFu16 << shift);
                self.gvram[idx] = (self.gvram[idx] & mask) | ((val & 0x00FF) << shift);
            }
            4 => {
                let x = (offset >> 1) & 0x3FF;
                let y = (offset >> 11) & 0x3FF;
                let page = ((y >> 9) << 1) | (x >> 9);
                let idx = ((y & 511) << 9) | (x & 511);
                let shift = page * 4;
                let mask = !(0x000Fu16 << shift);
                self.gvram[idx] = (self.gvram[idx] & mask) | ((val & 0x000F) << shift);
            }
            _ => {
                let idx = (offset >> 1) & 0x3_FFFF;
                self.gvram[idx] = val;
            }
        }
    }

    #[inline]
    pub fn write_gvram8(&mut self, offset: usize, val: u8) {
        let mode = self.gvram_bus_mode();
        if mode == 2 || mode == 3 {
            let idx = (offset >> 1) & 0x3_FFFF;
            let cur = self.gvram[idx];
            self.gvram[idx] = if (offset & 1) == 0 {
                (cur & 0x00FF) | (u16::from(val) << 8)
            } else {
                (cur & 0xFF00) | u16::from(val)
            };
        } else if (offset & 1) == 1 {
            // In 16c / 256c modes, low (odd) byte carries the pixel index.
            self.write_gvram16(offset & !1, u16::from(val));
        }
    }

    // =========================================================================
    // TVRAM Bus Access (`$E00000..$E7FFFF`, 4 × 128 KiB planar + R21/R23 mask)
    // =========================================================================

    #[inline]
    pub fn read_tvram8(&self, offset: usize) -> u8 {
        self.tvram[offset & (TVRAM_BYTES - 1)]
    }

    #[inline]
    pub fn read_tvram16(&self, offset: usize) -> u16 {
        let off = offset & (TVRAM_BYTES - 2);
        u16::from_be_bytes([self.tvram[off], self.tvram[off + 1]])
    }

    #[inline]
    pub fn write_tvram8(&mut self, offset: usize, val: u8) {
        let r21 = self.crtc_regs[21];
        let use_mask = (r21 & 0x0100) != 0;
        let bit_mask = if use_mask {
            let r23 = self.crtc_regs[23];
            if (offset & 1) == 0 {
                (r23 >> 8) as u8
            } else {
                r23 as u8
            }
        } else {
            0x00
        };

        if (r21 & 0x0200) != 0 {
            let plane_off = offset & (TVRAM_PLANE_BYTES - 1);
            let plane_sel = (r21 >> 4) & 0x0F;
            for plane in 0..4usize {
                if (plane_sel & (1 << plane)) != 0 {
                    let idx = plane * TVRAM_PLANE_BYTES + plane_off;
                    let old = self.tvram[idx];
                    self.tvram[idx] = (old & bit_mask) | (val & !bit_mask);
                }
            }
        } else {
            let idx = offset & (TVRAM_BYTES - 1);
            let old = self.tvram[idx];
            self.tvram[idx] = (old & bit_mask) | (val & !bit_mask);
        }
    }

    #[inline]
    pub fn write_tvram16(&mut self, offset: usize, val: u16) {
        let r21 = self.crtc_regs[21];
        let bit_mask = if (r21 & 0x0100) != 0 {
            self.crtc_regs[23]
        } else {
            0x0000
        };

        if (r21 & 0x0200) != 0 {
            let plane_off = offset & (TVRAM_PLANE_BYTES - 2);
            let plane_sel = (r21 >> 4) & 0x0F;
            for plane in 0..4usize {
                if (plane_sel & (1 << plane)) != 0 {
                    let idx = plane * TVRAM_PLANE_BYTES + plane_off;
                    let old = u16::from_be_bytes([self.tvram[idx], self.tvram[idx + 1]]);
                    let next = (old & bit_mask) | (val & !bit_mask);
                    let [hi, lo] = next.to_be_bytes();
                    self.tvram[idx] = hi;
                    self.tvram[idx + 1] = lo;
                }
            }
        } else {
            let idx = offset & (TVRAM_BYTES - 2);
            let old = u16::from_be_bytes([self.tvram[idx], self.tvram[idx + 1]]);
            let next = (old & bit_mask) | (val & !bit_mask);
            let [hi, lo] = next.to_be_bytes();
            self.tvram[idx] = hi;
            self.tvram[idx + 1] = lo;
        }
    }

    // =========================================================================
    // Cynthia Sprite / BG Access (`$EB0000..$EBFFFF`)
    // =========================================================================

    pub fn read_cynthia16(&self, offset: usize) -> u16 {
        if offset < 0x0400 {
            let spr = &self.sprites[offset >> 3];
            match (offset >> 1) & 3 {
                0 => spr.x,
                1 => spr.y,
                2 => spr.attr,
                _ => spr.prio,
            }
        } else if (0x0800..0x0812).contains(&offset) {
            match offset {
                0x0800 => self.bg_scroll_x[0],
                0x0802 => self.bg_scroll_y[0],
                0x0804 => self.bg_scroll_x[1],
                0x0806 => self.bg_scroll_y[1],
                0x0808 => self.bg_ctrl,
                0x080A => self.sp_htotal,
                0x080C => self.sp_hdisp,
                0x080E => self.sp_vdisp,
                0x0810 => self.sp_res,
                _ => 0,
            }
        } else if (0x8000..0x10000).contains(&offset) {
            let rel = (offset - 0x8000) & (CYNTHIA_RAM_BYTES - 2);
            u16::from_be_bytes([self.cynthia_ram[rel], self.cynthia_ram[rel + 1]])
        } else {
            0x0000
        }
    }

    #[inline]
    pub fn read_cynthia8(&self, offset: usize) -> u8 {
        if (0x8000..0x10000).contains(&offset) {
            return self.cynthia_ram[(offset - 0x8000) & (CYNTHIA_RAM_BYTES - 1)];
        }
        let w = self.read_cynthia16(offset & !1);
        if (offset & 1) == 0 {
            (w >> 8) as u8
        } else {
            w as u8
        }
    }

    pub fn write_cynthia16(&mut self, offset: usize, val: u16) {
        if offset < 0x0400 {
            let spr = &mut self.sprites[offset >> 3];
            match (offset >> 1) & 3 {
                0 => spr.x = val & 0x03FF,
                1 => spr.y = val & 0x03FF,
                2 => spr.attr = val,
                _ => spr.prio = val & 0x0003,
            }
        } else if (0x0800..0x0812).contains(&offset) {
            match offset {
                0x0800 => self.bg_scroll_x[0] = val & 0x03FF,
                0x0802 => self.bg_scroll_y[0] = val & 0x03FF,
                0x0804 => self.bg_scroll_x[1] = val & 0x03FF,
                0x0806 => self.bg_scroll_y[1] = val & 0x03FF,
                0x0808 => self.bg_ctrl = val,
                0x080A => self.sp_htotal = val & 0x00FF,
                0x080C => self.sp_hdisp = val & 0x003F,
                0x080E => self.sp_vdisp = val & 0x00FF,
                0x0810 => self.sp_res = val & 0x001F,
                _ => {}
            }
        } else if (0x8000..0x10000).contains(&offset) {
            let rel = (offset - 0x8000) & (CYNTHIA_RAM_BYTES - 2);
            let [hi, lo] = val.to_be_bytes();
            self.cynthia_ram[rel] = hi;
            self.cynthia_ram[rel + 1] = lo;
        }
    }

    pub fn write_cynthia8(&mut self, offset: usize, val: u8) {
        if (0x8000..0x10000).contains(&offset) {
            self.cynthia_ram[(offset - 0x8000) & (CYNTHIA_RAM_BYTES - 1)] = val;
            return;
        }
        let cur = self.read_cynthia16(offset & !1);
        let next = if (offset & 1) == 0 {
            (cur & 0x00FF) | (u16::from(val) << 8)
        } else {
            (cur & 0xFF00) | u16::from(val)
        };
        self.write_cynthia16(offset & !1, next);
    }

    // =========================================================================
    // Scanline Multi-Layer Compositor (Text + GVRAM + Cynthia Sprite/BG + Vicon)
    // =========================================================================

    /// Renders visible display row `y` (`0..active_height`) into `self.framebuffer` with
    /// full Vicon priority, special-priority translucency, color-0 transparency, and contrast.
    pub fn render_scanline(&mut self, y: u16, contrast: u8) {
        let w = usize::from(self.active_width).min(X68K_DISPLAY_MAX_WIDTH as usize);
        let h = usize::from(self.active_height).min(X68K_DISPLAY_MAX_HEIGHT as usize);
        let y_usize = usize::from(y);
        if y_usize >= h || w == 0 {
            return;
        }

        // Clear scratch opaque masks for this scanline.
        self.line_gr_opaque[..w].fill(0);
        self.line_gr_special[..w].fill(0);
        self.line_tx_opaque[..w].fill(0);
        self.line_sp_opaque[..w].fill(0);

        let r2 = self.vicon_r2;

        // 1) Graphics Plane (GVRAM)
        let gr_enabled = self.options.gvram_enabled && (r2 & 0x001F) != 0;
        if gr_enabled {
            self.render_gvram_line(y_usize, w);
        }

        // 2) Text Plane (TVRAM 4-plane 1024x1024)
        let tx_enabled = self.options.text_enabled && (r2 & 0x0020) != 0;
        if tx_enabled {
            self.render_text_line(y_usize, w);
        }

        // 3) Cynthia Sprite + BG0/BG1 Engine
        let cynthia_on = (r2 & 0x0040) != 0 && (self.bg_ctrl & 0x0200) != 0;
        if cynthia_on && (self.options.sprites_enabled || self.options.bg_enabled) {
            self.render_cynthia_line(y_usize, w);
        }

        // 4) Vicon Compositing (R1 layer priority + R2 special-priority/half-color translucency)
        // Lower 2-bit priority number in Vicon R1 means higher visual priority (drawn on top):
        //   bits 13..12 = SP, bits 11..10 = TX, bits 9..8 = GR
        let sp_prio = ((self.vicon_r1 >> 12) & 0x03) as u8;
        let tx_prio = ((self.vicon_r1 >> 10) & 0x03) as u8;
        let gr_prio = ((self.vicon_r1 >> 8) & 0x03) as u8;

        // Sort the 3 layers from back (lowest priority / highest prio value) to front.
        // Layer IDs: 0 = GR, 1 = TX, 2 = SP.
        let mut order = [(gr_prio, 0u8), (tx_prio, 1u8), (sp_prio, 2u8)];
        // Stable descending sort by prio (back-to-front); ties break GR < TX < SP (SP on top).
        if order[0].0 < order[1].0 {
            order.swap(0, 1);
        }
        if order[1].0 < order[2].0 {
            order.swap(1, 2);
        }
        if order[0].0 < order[1].0 {
            order.swap(0, 1);
        }

        let half_color = (r2 & 0x0100) != 0 && (r2 & 0x0200) == 0;
        let backdrop_word = if gr_enabled && (self.vicon_r0 & 0x03) != 3 {
            self.gpal[0]
        } else {
            self.tpal[0]
        };
        let backdrop = grb555i_to_rgba_u32(backdrop_word);

        let row_byte_off = y_usize * w * 4;
        let dst_row = &mut self.framebuffer[row_byte_off..row_byte_off + w * 4];

        for x in 0..w {
            let mut color = backdrop;
            for &(_, layer) in &order {
                match layer {
                    0 => {
                        if self.line_gr_opaque[x] != 0 {
                            let c = self.line_gr[x];
                            if half_color && self.line_gr_special[x] != 0 {
                                color = blend_half_rgba(c, color);
                            } else {
                                color = c;
                            }
                        }
                    }
                    1 => {
                        if self.line_tx_opaque[x] != 0 {
                            color = self.line_tx[x];
                        }
                    }
                    _ => {
                        if self.line_sp_opaque[x] != 0 {
                            color = self.line_sp[x];
                        }
                    }
                }
            }
            let final_rgba = apply_contrast(color, contrast);
            let px = x * 4;
            let bytes = final_rgba.to_le_bytes();
            dst_row[px] = bytes[0];
            dst_row[px + 1] = bytes[1];
            dst_row[px + 2] = bytes[2];
            dst_row[px + 3] = bytes[3];
        }
    }

    fn render_gvram_line(&mut self, y: usize, w: usize) {
        let mode_1024 = (self.vicon_r0 & 0x04) != 0 || (self.crtc_regs[20] & 0x0400) != 0;
        let depth = (self.vicon_r0 & 0x03) as u8;
        let r2 = self.vicon_r2;

        if mode_1024 {
            let sx = usize::from(self.crtc_regs[12] & 0x3FF);
            let sy = (y + usize::from(self.crtc_regs[13] & 0x3FF)) & 0x3FF;
            let row_base = (sy & 511) << 9;
            let y_quad = (sy >> 9) << 1;
            for x in 0..w {
                let gx = (x + sx) & 0x3FF;
                let page = y_quad | (gx >> 9);
                let idx = row_base | (gx & 511);
                let ci = ((self.gvram[idx] >> (page * 4)) & 0x0F) as usize;
                if ci != 0 {
                    let word = self.gpal[ci];
                    self.line_gr[x] = grb555i_to_rgba_u32(word);
                    self.line_gr_opaque[x] = 1;
                    self.line_gr_special[x] = (word & 1) as u8;
                }
            }
            return;
        }

        match depth {
            3 => {
                // 65536-color direct GRB555I (512x512 single page)
                let sx = usize::from(self.crtc_regs[12] & 0x1FF);
                let sy = (y + usize::from(self.crtc_regs[13] & 0x1FF)) & 0x1FF;
                let row_base = sy << 9;
                for x in 0..w {
                    let word = self.gvram[row_base | ((x + sx) & 0x1FF)];
                    if word != 0 {
                        self.line_gr[x] = grb555i_to_rgba_u32(word);
                        self.line_gr_opaque[x] = 1;
                        self.line_gr_special[x] = (word & 1) as u8;
                    }
                }
            }
            1 | 2 => {
                // 256-color (2 pages: GP0 = low byte, GP1 = high byte)
                let gp0_prio = (self.vicon_r1 & 0x03) as u8;
                let gp1_prio = ((self.vicon_r1 >> 2) & 0x03) as u8;
                let pages = if gp0_prio <= gp1_prio {
                    [1usize, 0usize] // back-to-front
                } else {
                    [0usize, 1usize]
                };
                for p in pages {
                    if (r2 & (1 << p)) == 0 {
                        continue;
                    }
                    let sx = usize::from(self.crtc_regs[12 + p * 2] & 0x1FF);
                    let sy = (y + usize::from(self.crtc_regs[13 + p * 2] & 0x1FF)) & 0x1FF;
                    let row_base = sy << 9;
                    let shift = p * 8;
                    for x in 0..w {
                        let ci =
                            ((self.gvram[row_base | ((x + sx) & 0x1FF)] >> shift) & 0xFF) as usize;
                        if ci != 0 {
                            let word = self.gpal[ci];
                            self.line_gr[x] = grb555i_to_rgba_u32(word);
                            self.line_gr_opaque[x] = 1;
                            self.line_gr_special[x] = (word & 1) as u8;
                        }
                    }
                }
            }
            _ => {
                // 16-color (4 pages GP0..GP3, ordered back-to-front by Vicon R1 bits 7..0)
                let mut pages = [
                    (((self.vicon_r1 >> 6) & 0x03) as u8, 3usize),
                    (((self.vicon_r1 >> 4) & 0x03) as u8, 2usize),
                    (((self.vicon_r1 >> 2) & 0x03) as u8, 1usize),
                    ((self.vicon_r1 & 0x03) as u8, 0usize),
                ];
                // Simple 4-element insertion sort descending (higher prio number = further back)
                for i in 1..4 {
                    let mut j = i;
                    while j > 0 && pages[j - 1].0 < pages[j].0 {
                        pages.swap(j - 1, j);
                        j -= 1;
                    }
                }
                for &(_, p) in &pages {
                    if (r2 & (1 << p)) == 0 {
                        continue;
                    }
                    let sx = usize::from(self.crtc_regs[12 + p * 2] & 0x1FF);
                    let sy = (y + usize::from(self.crtc_regs[13 + p * 2] & 0x1FF)) & 0x1FF;
                    let row_base = sy << 9;
                    let shift = p * 4;
                    for x in 0..w {
                        let ci =
                            ((self.gvram[row_base | ((x + sx) & 0x1FF)] >> shift) & 0x0F) as usize;
                        if ci != 0 {
                            let word = self.gpal[ci];
                            self.line_gr[x] = grb555i_to_rgba_u32(word);
                            self.line_gr_opaque[x] = 1;
                            self.line_gr_special[x] = (word & 1) as u8;
                        }
                    }
                }
            }
        }
    }

    fn render_text_line(&mut self, y: usize, w: usize) {
        let sx = usize::from(self.crtc_regs[10] & 0x3FF);
        let sy = (y + usize::from(self.crtc_regs[11] & 0x3FF)) & 0x3FF;
        let row_off = sy * 128;

        let p0 = &self.tvram[row_off..row_off + 128];
        let p1 = &self.tvram[TVRAM_PLANE_BYTES + row_off..TVRAM_PLANE_BYTES + row_off + 128];
        let p2 =
            &self.tvram[TVRAM_PLANE_BYTES * 2 + row_off..TVRAM_PLANE_BYTES * 2 + row_off + 128];
        let p3 =
            &self.tvram[TVRAM_PLANE_BYTES * 3 + row_off..TVRAM_PLANE_BYTES * 3 + row_off + 128];

        for x in 0..w {
            let tx = (x + sx) & 0x3FF;
            let byte_idx = tx >> 3;
            let bit = 7 - (tx & 7);
            let ci = (((p0[byte_idx] >> bit) & 1)
                | (((p1[byte_idx] >> bit) & 1) << 1)
                | (((p2[byte_idx] >> bit) & 1) << 2)
                | (((p3[byte_idx] >> bit) & 1) << 3)) as usize;
            if ci != 0 {
                self.line_tx[x] = grb555i_to_rgba_u32(self.tpal[ci]);
                self.line_tx_opaque[x] = 1;
            }
        }
    }

    fn render_cynthia_line(&mut self, y: usize, w: usize) {
        // Cynthia draws sprites/BG in back-to-front priority order:
        //   prio 1 sprites -> BG1 -> prio 2 sprites -> BG0 -> prio 3 sprites
        let bg_16x16 = (self.sp_res & 0x0010) != 0 && (self.sp_res & 0x0003) != 0;
        let bg1_on = self.options.bg_enabled && (self.bg_ctrl & 0x0008) != 0;
        let bg0_on = self.options.bg_enabled && (self.bg_ctrl & 0x0001) != 0;

        if self.options.sprites_enabled {
            self.render_sprites_prio(y, w, 1);
        }
        if bg1_on {
            let map_area = ((self.bg_ctrl >> 4) & 0x03) as usize;
            self.render_bg_layer(y, w, 1, map_area, bg_16x16);
        }
        if self.options.sprites_enabled {
            self.render_sprites_prio(y, w, 2);
        }
        if bg0_on {
            let map_area = ((self.bg_ctrl >> 1) & 0x03) as usize;
            self.render_bg_layer(y, w, 0, map_area, bg_16x16);
        }
        if self.options.sprites_enabled {
            self.render_sprites_prio(y, w, 3);
        }
    }

    fn render_bg_layer(&mut self, y: usize, w: usize, bg_idx: usize, area: usize, is_16x16: bool) {
        // Area 0 -> $EBC000 (cynthia_ram offset 0x4000), Area 1 -> $EBE000 (offset 0x6000)
        let map_base = if (area & 1) == 0 {
            0x4000usize
        } else {
            0x6000usize
        };
        let sx = usize::from(self.bg_scroll_x[bg_idx] & 0x3FF);
        let sy = y.wrapping_add(usize::from(self.bg_scroll_y[bg_idx] & 0x3FF));

        if is_16x16 {
            let map_y = (sy >> 4) & 63;
            let fine_y = sy & 15;
            for x in 0..w {
                let bx = x.wrapping_add(sx);
                let map_x = (bx >> 4) & 63;
                let fine_x = bx & 15;
                let entry_off = map_base + (map_y * 64 + map_x) * 2;
                let entry = u16::from_be_bytes([
                    self.cynthia_ram[entry_off],
                    self.cynthia_ram[entry_off + 1],
                ]);
                let pcg = usize::from(entry & 0xFF);
                let pal_bank = usize::from((entry >> 8) & 0x0F);
                let hflip = (entry & 0x4000) != 0;
                let vflip = (entry & 0x8000) != 0;

                let px = if hflip { 15 - fine_x } else { fine_x };
                let py = if vflip { 15 - fine_y } else { fine_y };
                let ci = self.sample_pcg_16x16(pcg, px, py);
                if ci != 0 {
                    let word = self.tpal[pal_bank * 16 + ci];
                    self.line_sp[x] = grb555i_to_rgba_u32(word);
                    self.line_sp_opaque[x] = 1;
                }
            }
        } else {
            let map_y = (sy >> 3) & 63;
            let fine_y = sy & 7;
            for x in 0..w {
                let bx = x.wrapping_add(sx);
                let map_x = (bx >> 3) & 63;
                let fine_x = bx & 7;
                let entry_off = map_base + (map_y * 64 + map_x) * 2;
                let entry = u16::from_be_bytes([
                    self.cynthia_ram[entry_off],
                    self.cynthia_ram[entry_off + 1],
                ]);
                let pcg = usize::from(entry & 0xFF);
                let pal_bank = usize::from((entry >> 8) & 0x0F);
                let hflip = (entry & 0x4000) != 0;
                let vflip = (entry & 0x8000) != 0;

                let px = if hflip { 7 - fine_x } else { fine_x };
                let py = if vflip { 7 - fine_y } else { fine_y };
                // Note: 8x8 tile pattern index maps 32 bytes/tile into PCG RAM ($EB8000)
                let ci = self.sample_pcg_8x8(pcg, px, py);
                if ci != 0 {
                    let word = self.tpal[pal_bank * 16 + ci];
                    self.line_sp[x] = grb555i_to_rgba_u32(word);
                    self.line_sp_opaque[x] = 1;
                }
            }
        }
    }

    fn render_sprites_prio(&mut self, y: usize, w: usize, target_prio: u16) {
        let limit = if self.options.extended_sprite_limit {
            CYNTHIA_SPRITE_COUNT
        } else {
            CYNTHIA_HW_SPRITE_LIMIT
        };

        // Collect up to `limit` active sprites intersecting scanline `y` (lowest index = highest priority).
        let mut active = [0u8; CYNTHIA_SPRITE_COUNT];
        let mut count = 0usize;
        let y_i32 = y as i32;
        for (idx, spr) in self.sprites.iter().enumerate() {
            if (spr.prio & 0x03) == 0 {
                continue;
            }
            let sy = (i32::from(spr.y & 0x3FF)) - 16;
            if y_i32 >= sy && y_i32 < sy + 16 {
                if count < limit {
                    active[count] = idx as u8;
                    count += 1;
                }
                if count >= limit {
                    break;
                }
            }
        }

        // Draw back-to-front so lower sprite indices override higher sprite indices cleanly.
        for &raw_idx in active[..count].iter().rev() {
            let spr = self.sprites[usize::from(raw_idx)];
            if (spr.prio & 0x03) != target_prio {
                continue;
            }
            let sx = (i32::from(spr.x & 0x3FF)) - 16;
            let sy = (i32::from(spr.y & 0x3FF)) - 16;
            let fine_y = (y_i32 - sy) as usize;
            let pcg = usize::from(spr.attr & 0x00FF);
            let pal_bank = usize::from((spr.attr >> 8) & 0x000F);
            let hflip = (spr.attr & 0x4000) != 0;
            let vflip = (spr.attr & 0x8000) != 0;
            let py = if vflip { 15 - fine_y } else { fine_y };

            for col in 0..16i32 {
                let dst_x = sx + col;
                if dst_x < 0 || dst_x >= w as i32 {
                    continue;
                }
                let px = if hflip {
                    15 - (col as usize)
                } else {
                    col as usize
                };
                let ci = self.sample_pcg_16x16(pcg, px, py);
                if ci != 0 {
                    let word = self.tpal[pal_bank * 16 + ci];
                    self.line_sp[dst_x as usize] = grb555i_to_rgba_u32(word);
                    self.line_sp_opaque[dst_x as usize] = 1;
                }
            }
        }
    }

    #[inline(always)]
    fn sample_pcg_16x16(&self, pcg: usize, px: usize, py: usize) -> usize {
        // 16x16 PCG = 128 bytes: [TL 0..32][BL 32..64][TR 64..96][BR 96..128]
        let quad_off = ((px >> 3) << 6) | ((py >> 3) << 5);
        let row_off = (py & 7) * 4;
        let col_off = (px & 7) >> 1;
        let byte =
            self.cynthia_ram[(pcg * 128 + quad_off + row_off + col_off) & (CYNTHIA_RAM_BYTES - 1)];
        let nibble = if (px & 1) == 0 {
            (byte >> 4) & 0x0F
        } else {
            byte & 0x0F
        };
        usize::from(nibble)
    }

    #[inline(always)]
    fn sample_pcg_8x8(&self, pcg: usize, px: usize, py: usize) -> usize {
        // 8x8 tile = 32 bytes (8 rows x 4 bytes)
        let off = (pcg * 32 + py * 4 + (px >> 1)) & (CYNTHIA_RAM_BYTES - 1);
        let byte = self.cynthia_ram[off];
        let nibble = if (px & 1) == 0 {
            (byte >> 4) & 0x0F
        } else {
            byte & 0x0F
        };
        usize::from(nibble)
    }

    /// Exports active RGBA8888 framebuffer slice (`active_width × active_height × 4` bytes).
    #[inline]
    pub fn active_framebuffer_slice(&self) -> &[u8] {
        let len = usize::from(self.active_width) * usize::from(self.active_height) * 4;
        &self.framebuffer[..len]
    }

    pub fn save_reg_state(&self) -> X68kVideoRegState {
        X68kVideoRegState {
            crtc_regs: self.crtc_regs,
            crtc_ctrl: self.crtc_ctrl,
            gpal: self.gpal.to_vec(),
            tpal: self.tpal.to_vec(),
            vicon_r0: self.vicon_r0,
            vicon_r1: self.vicon_r1,
            vicon_r2: self.vicon_r2,
            bg_scroll_x: self.bg_scroll_x,
            bg_scroll_y: self.bg_scroll_y,
            bg_ctrl: self.bg_ctrl,
            sp_htotal: self.sp_htotal,
            sp_hdisp: self.sp_hdisp,
            sp_vdisp: self.sp_vdisp,
            sp_res: self.sp_res,
            sprites: self.sprites.to_vec(),
            interlace_odd: self.interlace_odd,
            active_width: self.active_width,
            active_height: self.active_height,
            interlaced: self.interlaced,
        }
    }

    pub fn load_reg_state(&mut self, state: &X68kVideoRegState) {
        self.crtc_regs = state.crtc_regs;
        self.crtc_ctrl = state.crtc_ctrl;
        let gn = state.gpal.len().min(256);
        self.gpal[..gn].copy_from_slice(&state.gpal[..gn]);
        let tn = state.tpal.len().min(256);
        self.tpal[..tn].copy_from_slice(&state.tpal[..tn]);
        self.vicon_r0 = state.vicon_r0;
        self.vicon_r1 = state.vicon_r1;
        self.vicon_r2 = state.vicon_r2;
        self.bg_scroll_x = state.bg_scroll_x;
        self.bg_scroll_y = state.bg_scroll_y;
        self.bg_ctrl = state.bg_ctrl;
        self.sp_htotal = state.sp_htotal;
        self.sp_hdisp = state.sp_hdisp;
        self.sp_vdisp = state.sp_vdisp;
        self.sp_res = state.sp_res;
        let n = state.sprites.len().min(CYNTHIA_SPRITE_COUNT);
        self.sprites[..n].copy_from_slice(&state.sprites[..n]);
        self.interlace_odd = state.interlace_odd;
        self.active_width = state.active_width;
        self.active_height = state.active_height;
        self.interlaced = state.interlaced;
    }

    /// Serializes GVRAM (`262,144 × u16`) into big-endian bytes for TLV SaveState.
    pub fn gvram_to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(GVRAM_BYTES);
        for &w in &self.gvram {
            out.extend_from_slice(&w.to_be_bytes());
        }
        out
    }

    /// Restores GVRAM from big-endian bytes.
    pub fn gvram_from_bytes(&mut self, bytes: &[u8]) {
        for (dst, chunk) in self.gvram.iter_mut().zip(bytes.chunks_exact(2)) {
            *dst = u16::from_be_bytes([chunk[0], chunk[1]]);
        }
    }
}
