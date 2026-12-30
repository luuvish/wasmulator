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
/// Authentic per-scanline Cynthia sprite limit (`32`).
pub const CYNTHIA_HW_SPRITE_LIMIT: usize = 32;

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
    /// Cached RGBA8888 palette LUTs synchronized lazily with `gpal` / `tpal` (zero per-pixel
    /// `grb555i_to_rgba_u32` conversion in scanline hot loops, even if HLE mutates `gpal`/`tpal`).
    gpal_shadow: [u16; 256],
    gpal_rgba: [u32; 256],
    tpal_shadow: [u16; 256],
    tpal_rgba: [u32; 256],
    /// Pre-allocated per-scanline scratch buffers (`0u32` = transparent, non-zero = opaque RGBA8888).
    line_gr: [u32; X68K_DISPLAY_MAX_WIDTH as usize],
    line_gr_special: [u8; X68K_DISPLAY_MAX_WIDTH as usize],
    line_tx: [u32; X68K_DISPLAY_MAX_WIDTH as usize],
    line_sp: [u32; X68K_DISPLAY_MAX_WIDTH as usize],
    line_out: [u32; X68K_DISPLAY_MAX_WIDTH as usize],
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
            gpal_shadow: [0; 256],
            gpal_rgba: [grb555i_to_rgba_u32(0); 256],
            tpal_shadow: [0; 256],
            tpal_rgba: [grb555i_to_rgba_u32(0); 256],
            line_gr: [0; X68K_DISPLAY_MAX_WIDTH as usize],
            line_gr_special: [0; X68K_DISPLAY_MAX_WIDTH as usize],
            line_tx: [0; X68K_DISPLAY_MAX_WIDTH as usize],
            line_sp: [0; X68K_DISPLAY_MAX_WIDTH as usize],
            line_out: [0; X68K_DISPLAY_MAX_WIDTH as usize],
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
        self.sync_gpal_rgba();
        self.sync_tpal_rgba();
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
        for (i, &w) in DEFAULTS.iter().enumerate() {
            self.tpal_shadow[i] = w;
            self.tpal_rgba[i] = grb555i_to_rgba_u32(w);
        }
    }

    #[inline]
    fn sync_gpal_rgba(&mut self) {
        for i in 0..256 {
            let w = self.gpal[i];
            self.gpal_shadow[i] = w;
            self.gpal_rgba[i] = grb555i_to_rgba_u32(w);
        }
    }

    #[inline]
    fn sync_tpal_rgba(&mut self) {
        for i in 0..256 {
            let w = self.tpal[i];
            self.tpal_shadow[i] = w;
            self.tpal_rgba[i] = grb555i_to_rgba_u32(w);
        }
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
        let scan_doubled = is_31k && v_mode == 0;
        let height = if interlaced {
            512
        } else if scan_doubled {
            // 31.5 kHz 256-line scan-doubled mode: CRTC emits 2 raster lines per logical row.
            if (400..=528).contains(&raw_h) {
                (raw_h / 2).clamp(200, 256)
            } else if (200..=288).contains(&raw_h) {
                raw_h.min(256)
            } else {
                256
            }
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
        self.active_height = height.clamp(200, X68K_DISPLAY_MAX_HEIGHT);
        self.interlaced = interlaced;
    }

    /// Returns `true` when CRTC `R20` configures 31.5 kHz 256-line vertical scan-doubling
    /// (two hardware raster scanlines per logical output row).
    #[inline]
    pub const fn is_vertical_scan_doubled(&self) -> bool {
        let r20 = self.crtc_regs[20];
        (r20 & 0x0010) != 0 && ((r20 >> 2) & 0x03) == 0
    }

    /// Returns the number of visible hardware raster lines (`active_height * 2` when scan-doubled).
    #[inline]
    pub const fn vdisp_raster_lines(&self) -> u16 {
        if self.is_vertical_scan_doubled() {
            self.active_height.saturating_mul(2)
        } else {
            self.active_height
        }
    }

    /// Returns total raster lines per frame (`V-Total + 1`, clamped to sane CRT bounds `262..=625`).
    #[inline]
    pub fn total_scanlines(&self) -> u16 {
        let r04 = self.crtc_regs[4].saturating_add(1);
        if (260..=625).contains(&r04) {
            r04
        } else if self.active_height <= 256 && !self.is_vertical_scan_doubled() {
            262
        } else {
            568
        }
    }

    /// Returns the first visible scanline (`R06`, clamped within frame).
    #[inline]
    pub fn vdisp_start(&self) -> u16 {
        let total = self.total_scanlines();
        let vis = self.vdisp_raster_lines();
        let start = self.crtc_regs[6];
        if start < total && total - start >= vis {
            start
        } else {
            total.saturating_sub(vis) / 2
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
            let idx = offset >> 1;
            self.gpal[idx] = val;
            self.gpal_shadow[idx] = val;
            self.gpal_rgba[idx] = grb555i_to_rgba_u32(val);
        } else if offset < 0x400 {
            let idx = (offset - 0x200) >> 1;
            self.tpal[idx] = val;
            self.tpal_shadow[idx] = val;
            self.tpal_rgba[idx] = grb555i_to_rgba_u32(val);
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

        // Keep cached RGBA palette LUTs coherent even if HLE IOCS wrote `gpal`/`tpal` directly.
        if self.gpal != self.gpal_shadow {
            self.sync_gpal_rgba();
        }
        if self.tpal != self.tpal_shadow {
            self.sync_tpal_rgba();
        }

        let r2 = self.vicon_r2;
        let half_color = (r2 & 0x0100) != 0 && (r2 & 0x0200) == 0;

        // 1) Graphics Plane (GVRAM)
        let gr_enabled = self.options.gvram_enabled && (r2 & 0x001F) != 0;
        if gr_enabled {
            self.render_gvram_line(y_usize, w, half_color);
        }

        // 2) Text Plane (TVRAM 4-plane 1024x1024)
        let tx_enabled = self.options.text_enabled && (r2 & 0x0020) != 0;
        if tx_enabled {
            self.line_tx[..w].fill(0);
            self.render_text_line(y_usize, w);
        }

        // 3) Cynthia Sprite + BG0/BG1 Engine
        let cynthia_on = (r2 & 0x0040) != 0
            && (self.bg_ctrl & 0x0200) != 0
            && (self.options.sprites_enabled || self.options.bg_enabled);
        if cynthia_on {
            self.line_sp[..w].fill(0);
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
        // Hardware Vicon R1 tie-breaking precedence (front-to-back): TX > SP > GR.
        let mut order = [(gr_prio, 0u8), (sp_prio, 2u8), (tx_prio, 1u8)];
        // Stable descending sort by prio (back-to-front); equal prio preserves GR < SP < TX (TX on top).
        if order[0].0 < order[1].0 {
            order.swap(0, 1);
        }
        if order[1].0 < order[2].0 {
            order.swap(1, 2);
        }
        if order[0].0 < order[1].0 {
            order.swap(0, 1);
        }

        let backdrop = if gr_enabled && (self.vicon_r0 & 0x03) != 3 {
            self.gpal_rgba[0]
        } else {
            self.tpal_rgba[0]
        };

        self.line_out[..w].fill(backdrop);

        // Layer-outer back-to-front composition (zero inner `match`, skips disabled layers).
        for &(_, layer) in &order {
            match layer {
                0 if gr_enabled => {
                    if half_color {
                        for ((dst, &c), &sp) in self.line_out[..w]
                            .iter_mut()
                            .zip(&self.line_gr[..w])
                            .zip(&self.line_gr_special[..w])
                        {
                            if c != 0 {
                                *dst = if sp != 0 { blend_half_rgba(c, *dst) } else { c };
                            }
                        }
                    } else {
                        for (dst, &c) in self.line_out[..w].iter_mut().zip(&self.line_gr[..w]) {
                            if c != 0 {
                                *dst = c;
                            }
                        }
                    }
                }
                1 if tx_enabled => {
                    for (dst, &c) in self.line_out[..w].iter_mut().zip(&self.line_tx[..w]) {
                        if c != 0 {
                            *dst = c;
                        }
                    }
                }
                2 if cynthia_on => {
                    for (dst, &c) in self.line_out[..w].iter_mut().zip(&self.line_sp[..w]) {
                        if c != 0 {
                            *dst = c;
                        }
                    }
                }
                _ => {}
            }
        }

        let row_byte_off = y_usize * w * 4;
        let dst_row = &mut self.framebuffer[row_byte_off..row_byte_off + w * 4];
        if contrast >= 15 {
            for (chunk, &rgba) in dst_row.chunks_exact_mut(4).zip(&self.line_out[..w]) {
                chunk.copy_from_slice(&rgba.to_le_bytes());
            }
        } else {
            for (chunk, &rgba) in dst_row.chunks_exact_mut(4).zip(&self.line_out[..w]) {
                chunk.copy_from_slice(&apply_contrast(rgba, contrast).to_le_bytes());
            }
        }
    }

    fn render_gvram_line(&mut self, y: usize, w: usize, half_color: bool) {
        let mode_1024 = (self.vicon_r0 & 0x04) != 0 || (self.crtc_regs[20] & 0x0400) != 0;
        let depth = (self.vicon_r0 & 0x03) as u8;
        let r2 = self.vicon_r2;

        if mode_1024 {
            self.line_gr[..w].fill(0);
            if half_color {
                self.line_gr_special[..w].fill(0);
            }
            let sx = usize::from(self.crtc_regs[12] & 0x3FF);
            let sy = (y + usize::from(self.crtc_regs[13] & 0x3FF)) & 0x3FF;
            let row_base = (sy & 511) << 9;
            let y_quad = (sy >> 9) << 1;
            let gvram_row = &self.gvram[row_base..row_base + 512];
            for x in 0..w {
                let gx = (x + sx) & 0x3FF;
                let page = y_quad | (gx >> 9);
                let ci = ((gvram_row[gx & 511] >> (page * 4)) & 0x0F) as usize;
                if ci != 0 {
                    self.line_gr[x] = self.gpal_rgba[ci];
                    if half_color {
                        self.line_gr_special[x] = (self.gpal[ci] & 1) as u8;
                    }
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
                let gvram_row = &self.gvram[row_base..row_base + 512];
                if sx == 0 && w <= 512 {
                    if half_color {
                        for ((dst, sp), &word) in self.line_gr[..w]
                            .iter_mut()
                            .zip(&mut self.line_gr_special[..w])
                            .zip(&gvram_row[..w])
                        {
                            if word != 0 {
                                *dst = grb555i_to_rgba_u32(word);
                                *sp = (word & 1) as u8;
                            } else {
                                *dst = 0;
                                *sp = 0;
                            }
                        }
                    } else {
                        for (dst, &word) in self.line_gr[..w].iter_mut().zip(&gvram_row[..w]) {
                            *dst = if word != 0 {
                                grb555i_to_rgba_u32(word)
                            } else {
                                0
                            };
                        }
                    }
                } else {
                    for x in 0..w {
                        let word = gvram_row[(x + sx) & 0x1FF];
                        if word != 0 {
                            self.line_gr[x] = grb555i_to_rgba_u32(word);
                            if half_color {
                                self.line_gr_special[x] = (word & 1) as u8;
                            }
                        } else {
                            self.line_gr[x] = 0;
                            if half_color {
                                self.line_gr_special[x] = 0;
                            }
                        }
                    }
                }
            }
            1 | 2 => {
                // 256-color (2 pages: GP0 = low byte = Planes 0+1, GP1 = high byte = Planes 2+3).
                // On Sharp X68000 hardware:
                // - Page 0 (Planes 0+1) scrolls via CRTC R12/R13 (low nibble) & R14/R15 (high nibble),
                //   enabled by Vicon R2 bits 1..0 (GR0/GR1) with priority in Vicon R1 bits 1..0.
                // - Page 1 (Planes 2+3) scrolls via CRTC R16/R17 (low nibble) & R18/R19 (high nibble),
                //   enabled by Vicon R2 bits 3..2 (GR2/GR3) with priority in Vicon R1 bits 5..4.
                self.line_gr[..w].fill(0);
                if half_color {
                    self.line_gr_special[..w].fill(0);
                }
                let gp0_prio = (self.vicon_r1 & 0x03) as u8;
                let gp1_prio = ((self.vicon_r1 >> 4) & 0x03) as u8;
                let pages = if gp0_prio <= gp1_prio {
                    [1usize, 0usize] // back-to-front
                } else {
                    [0usize, 1usize]
                };
                for p in pages {
                    let en_mask = if p == 0 { 0x0003 } else { 0x000C };
                    if (r2 & en_mask) == 0 {
                        continue;
                    }
                    let reg_lo = 12 + p * 4;
                    let sx_lo = usize::from(self.crtc_regs[reg_lo] & 0x1FF);
                    let sy_lo = (y + usize::from(self.crtc_regs[reg_lo + 1] & 0x1FF)) & 0x1FF;
                    let sx_hi = usize::from(self.crtc_regs[reg_lo + 2] & 0x1FF);
                    let sy_hi = (y + usize::from(self.crtc_regs[reg_lo + 3] & 0x1FF)) & 0x1FF;
                    let shift = p * 8;
                    if sx_lo == sx_hi && sy_lo == sy_hi {
                        let row_base = sy_lo << 9;
                        let gvram_row = &self.gvram[row_base..row_base + 512];
                        if sx_lo == 0 && w <= 512 {
                            for (x, &word) in gvram_row[..w].iter().enumerate() {
                                let ci = ((word >> shift) & 0xFF) as usize;
                                if ci != 0 {
                                    self.line_gr[x] = self.gpal_rgba[ci];
                                    if half_color {
                                        self.line_gr_special[x] = (self.gpal[ci] & 1) as u8;
                                    }
                                }
                            }
                        } else {
                            for x in 0..w {
                                let ci =
                                    ((gvram_row[(x + sx_lo) & 0x1FF] >> shift) & 0xFF) as usize;
                                if ci != 0 {
                                    self.line_gr[x] = self.gpal_rgba[ci];
                                    if half_color {
                                        self.line_gr_special[x] = (self.gpal[ci] & 1) as u8;
                                    }
                                }
                            }
                        }
                    } else {
                        let row_lo = &self.gvram[(sy_lo << 9)..(sy_lo << 9) + 512];
                        let row_hi = &self.gvram[(sy_hi << 9)..(sy_hi << 9) + 512];
                        for x in 0..w {
                            let lo = ((row_lo[(x + sx_lo) & 0x1FF] >> shift) & 0x0F) as usize;
                            let hi = ((row_hi[(x + sx_hi) & 0x1FF] >> (shift + 4)) & 0x0F) as usize;
                            let ci = lo | (hi << 4);
                            if ci != 0 {
                                self.line_gr[x] = self.gpal_rgba[ci];
                                if half_color {
                                    self.line_gr_special[x] = (self.gpal[ci] & 1) as u8;
                                }
                            }
                        }
                    }
                }
            }
            _ => {
                // 16-color (4 pages GP0..GP3, ordered back-to-front by Vicon R1 bits 7..0)
                self.line_gr[..w].fill(0);
                if half_color {
                    self.line_gr_special[..w].fill(0);
                }
                let mut pages = [
                    (((self.vicon_r1 >> 6) & 0x03) as u8, 3usize),
                    (((self.vicon_r1 >> 4) & 0x03) as u8, 2usize),
                    (((self.vicon_r1 >> 2) & 0x03) as u8, 1usize),
                    ((self.vicon_r1 & 0x03) as u8, 0usize),
                ];
                // Stable 4-element descending sort (higher prio number = further back)
                for i in 1..4 {
                    let mut j = i;
                    while j > 0 && pages[j - 1].0 < pages[j].0 {
                        pages.swap(j - 1, j);
                        j -= 1;
                    }
                }

                // Collect enabled pages in front-to-back order (highest visual priority first)
                let mut enabled_shifts = [0u8; 4];
                let mut enabled_pages = [0usize; 4];
                let mut enabled_count = 0usize;
                for &(_, p) in pages.iter().rev() {
                    if (r2 & (1 << p)) != 0 {
                        enabled_pages[enabled_count] = p;
                        enabled_shifts[enabled_count] = (p * 4) as u8;
                        enabled_count += 1;
                    }
                }
                if enabled_count == 0 {
                    return;
                }

                // Fast single-pass path when all enabled pages share identical scroll coordinates
                let p0 = enabled_pages[0];
                let sx0 = usize::from(self.crtc_regs[12 + p0 * 2] & 0x1FF);
                let sy0 = usize::from(self.crtc_regs[13 + p0 * 2] & 0x1FF);
                let uniform_scroll = enabled_pages[1..enabled_count].iter().all(|&p| {
                    usize::from(self.crtc_regs[12 + p * 2] & 0x1FF) == sx0
                        && usize::from(self.crtc_regs[13 + p * 2] & 0x1FF) == sy0
                });

                if uniform_scroll && sx0 == 0 && w <= 512 {
                    let row_base = ((y + sy0) & 0x1FF) << 9;
                    let gvram_row = &self.gvram[row_base..row_base + 512];
                    let shifts = &enabled_shifts[..enabled_count];
                    let gpal_rgba = &self.gpal_rgba;
                    if !half_color {
                        for (dst, &word) in self.line_gr[..w].iter_mut().zip(&gvram_row[..w]) {
                            if word == 0 {
                                continue;
                            }
                            for &sh in shifts {
                                let ci = ((word >> sh) & 0x0F) as usize;
                                if ci != 0 {
                                    *dst = gpal_rgba[ci];
                                    break;
                                }
                            }
                        }
                    } else {
                        let gpal = &self.gpal;
                        for ((dst, sp), &word) in self.line_gr[..w]
                            .iter_mut()
                            .zip(&mut self.line_gr_special[..w])
                            .zip(&gvram_row[..w])
                        {
                            if word == 0 {
                                continue;
                            }
                            for &sh in shifts {
                                let ci = ((word >> sh) & 0x0F) as usize;
                                if ci != 0 {
                                    *dst = gpal_rgba[ci];
                                    *sp = (gpal[ci] & 1) as u8;
                                    break;
                                }
                            }
                        }
                    }
                    return;
                }

                // General path (independent per-page scroll or width > 512)
                for &(_, p) in &pages {
                    if (r2 & (1 << p)) == 0 {
                        continue;
                    }
                    let sx = usize::from(self.crtc_regs[12 + p * 2] & 0x1FF);
                    let sy = (y + usize::from(self.crtc_regs[13 + p * 2] & 0x1FF)) & 0x1FF;
                    let row_base = sy << 9;
                    let gvram_row = &self.gvram[row_base..row_base + 512];
                    let shift = p * 4;
                    for x in 0..w {
                        let ci = ((gvram_row[(x + sx) & 0x1FF] >> shift) & 0x0F) as usize;
                        if ci != 0 {
                            self.line_gr[x] = self.gpal_rgba[ci];
                            if half_color {
                                self.line_gr_special[x] = (self.gpal[ci] & 1) as u8;
                            }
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
        let tpal_rgba = &self.tpal_rgba;

        if (sx & 7) == 0 && (w & 7) == 0 {
            let start_byte = sx >> 3;
            let num_bytes = w >> 3;
            for bx in 0..num_bytes {
                let idx = (start_byte + bx) & 127;
                let b0 = p0[idx];
                let b1 = p1[idx];
                let b2 = p2[idx];
                let b3 = p3[idx];
                if (b0 | b1 | b2 | b3) == 0 {
                    continue;
                }
                let x_base = bx << 3;
                let dst = &mut self.line_tx[x_base..x_base + 8];
                for (bit_i, slot) in dst.iter_mut().enumerate() {
                    let shift = 7 - bit_i;
                    let ci = (((b0 >> shift) & 1)
                        | (((b1 >> shift) & 1) << 1)
                        | (((b2 >> shift) & 1) << 2)
                        | (((b3 >> shift) & 1) << 3)) as usize;
                    if ci != 0 {
                        *slot = tpal_rgba[ci];
                    }
                }
            }
        } else {
            for x in 0..w {
                let tx = (x + sx) & 0x3FF;
                let byte_idx = tx >> 3;
                let bit = 7 - (tx & 7);
                let ci = (((p0[byte_idx] >> bit) & 1)
                    | (((p1[byte_idx] >> bit) & 1) << 1)
                    | (((p2[byte_idx] >> bit) & 1) << 2)
                    | (((p3[byte_idx] >> bit) & 1) << 3)) as usize;
                if ci != 0 {
                    self.line_tx[x] = tpal_rgba[ci];
                }
            }
        }
    }

    fn render_cynthia_line(&mut self, y: usize, w: usize) {
        // Cynthia draws sprites/BG in back-to-front priority order:
        //   prio 1 sprites -> BG1 -> prio 2 sprites -> BG0 -> prio 3 sprites
        let bg_16x16 = (self.sp_res & 0x0010) != 0 && (self.sp_res & 0x0003) != 0;
        let bg1_on = self.options.bg_enabled && (self.bg_ctrl & 0x0008) != 0;
        let bg0_on = self.options.bg_enabled && (self.bg_ctrl & 0x0001) != 0;

        // Collect active sprites intersecting scanline `y` ONCE instead of scanning 128 sprites 3x!
        let mut active = [(0u8, 0u8); CYNTHIA_SPRITE_COUNT];
        let mut count = 0usize;
        let mut prio_mask = 0u8;
        if self.options.sprites_enabled {
            let limit = if self.options.extended_sprite_limit {
                CYNTHIA_SPRITE_COUNT
            } else {
                CYNTHIA_HW_SPRITE_LIMIT
            };
            let y_i32 = y as i32;
            for (idx, spr) in self.sprites.iter().enumerate() {
                let prio = (spr.prio & 0x03) as u8;
                if prio == 0 {
                    continue;
                }
                let sy = (i32::from(spr.y & 0x3FF)) - 16;
                if y_i32 >= sy && y_i32 < sy + 16 {
                    active[count] = (idx as u8, prio);
                    prio_mask |= 1u8 << prio;
                    count += 1;
                    if count >= limit {
                        break;
                    }
                }
            }
        }
        let active_slice = &active[..count];

        if (prio_mask & (1 << 1)) != 0 {
            self.draw_sprites_prio(y, w, active_slice, 1);
        }
        if bg1_on {
            let map_area = ((self.bg_ctrl >> 4) & 0x03) as usize;
            self.render_bg_layer(y, w, 1, map_area, bg_16x16);
        }
        if (prio_mask & (1 << 2)) != 0 {
            self.draw_sprites_prio(y, w, active_slice, 2);
        }
        if bg0_on {
            let map_area = ((self.bg_ctrl >> 1) & 0x03) as usize;
            self.render_bg_layer(y, w, 0, map_area, bg_16x16);
        }
        if (prio_mask & (1 << 3)) != 0 {
            self.draw_sprites_prio(y, w, active_slice, 3);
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
        let ram = &self.cynthia_ram;
        let tpal_rgba = &self.tpal_rgba;

        if is_16x16 {
            let map_y = (sy >> 4) & 63;
            let fine_y = sy & 15;
            let row_map_base = map_base + map_y * 128;
            let mut x = 0usize;
            while x < w {
                let bx = x.wrapping_add(sx);
                let map_x = (bx >> 4) & 63;
                let fine_x0 = bx & 15;
                let span = (16 - fine_x0).min(w - x);
                let entry_off = row_map_base + map_x * 2;
                let entry = u16::from_be_bytes([ram[entry_off], ram[entry_off + 1]]);
                let pcg = usize::from(entry & 0xFF);
                let pal = &tpal_rgba[usize::from((entry >> 8) & 0x0F) * 16..];
                let hflip = (entry & 0x4000) != 0;
                let vflip = (entry & 0x8000) != 0;
                let py = if vflip { 15 - fine_y } else { fine_y };
                let py_off = ((py >> 3) << 5) + (py & 7) * 4;
                let pcg_base = pcg * 128 + py_off;
                let l_off = pcg_base & (CYNTHIA_RAM_BYTES - 1);
                let r_off = (pcg_base + 64) & (CYNTHIA_RAM_BYTES - 1);
                let left4 = [ram[l_off], ram[l_off + 1], ram[l_off + 2], ram[l_off + 3]];
                let right4 = [ram[r_off], ram[r_off + 1], ram[r_off + 2], ram[r_off + 3]];
                if u32::from_ne_bytes(left4) != 0 || u32::from_ne_bytes(right4) != 0 {
                    let dst = &mut self.line_sp[x..x + span];
                    if span == 16 && !hflip {
                        for i in 0..4usize {
                            let b = left4[i];
                            if b != 0 {
                                let hi = usize::from(b >> 4);
                                let lo = usize::from(b & 0x0F);
                                if hi != 0 {
                                    dst[i * 2] = pal[hi];
                                }
                                if lo != 0 {
                                    dst[i * 2 + 1] = pal[lo];
                                }
                            }
                            let b2 = right4[i];
                            if b2 != 0 {
                                let hi = usize::from(b2 >> 4);
                                let lo = usize::from(b2 & 0x0F);
                                if hi != 0 {
                                    dst[8 + i * 2] = pal[hi];
                                }
                                if lo != 0 {
                                    dst[8 + i * 2 + 1] = pal[lo];
                                }
                            }
                        }
                    } else if span == 16 {
                        for i in 0..4usize {
                            let b = right4[3 - i];
                            if b != 0 {
                                let lo = usize::from(b & 0x0F);
                                let hi = usize::from(b >> 4);
                                if lo != 0 {
                                    dst[i * 2] = pal[lo];
                                }
                                if hi != 0 {
                                    dst[i * 2 + 1] = pal[hi];
                                }
                            }
                            let b2 = left4[3 - i];
                            if b2 != 0 {
                                let lo = usize::from(b2 & 0x0F);
                                let hi = usize::from(b2 >> 4);
                                if lo != 0 {
                                    dst[8 + i * 2] = pal[lo];
                                }
                                if hi != 0 {
                                    dst[8 + i * 2 + 1] = pal[hi];
                                }
                            }
                        }
                    } else {
                        for (i, d) in dst.iter_mut().enumerate() {
                            let fx = fine_x0 + i;
                            let px = if hflip { 15 - fx } else { fx };
                            let b = if px < 8 {
                                left4[px >> 1]
                            } else {
                                right4[(px - 8) >> 1]
                            };
                            let ci = usize::from(if (px & 1) == 0 { b >> 4 } else { b & 0x0F });
                            if ci != 0 {
                                *d = pal[ci];
                            }
                        }
                    }
                }
                x += span;
            }
        } else {
            let map_y = (sy >> 3) & 63;
            let fine_y = sy & 7;
            let row_map_base = map_base + map_y * 128;
            let mut x = 0usize;
            while x < w {
                let bx = x.wrapping_add(sx);
                let map_x = (bx >> 3) & 63;
                let fine_x0 = bx & 7;
                let span = (8 - fine_x0).min(w - x);
                let entry_off = row_map_base + map_x * 2;
                let entry = u16::from_be_bytes([ram[entry_off], ram[entry_off + 1]]);
                let pcg = usize::from(entry & 0xFF);
                let pal = &tpal_rgba[usize::from((entry >> 8) & 0x0F) * 16..];
                let hflip = (entry & 0x4000) != 0;
                let vflip = (entry & 0x8000) != 0;
                let py = if vflip { 7 - fine_y } else { fine_y };
                let row_off = (pcg * 32 + py * 4) & (CYNTHIA_RAM_BYTES - 1);
                let row4 = [
                    ram[row_off],
                    ram[row_off + 1],
                    ram[row_off + 2],
                    ram[row_off + 3],
                ];
                if u32::from_ne_bytes(row4) != 0 {
                    let dst = &mut self.line_sp[x..x + span];
                    if span == 8 && !hflip {
                        for i in 0..4usize {
                            let b = row4[i];
                            if b != 0 {
                                let hi = usize::from(b >> 4);
                                let lo = usize::from(b & 0x0F);
                                if hi != 0 {
                                    dst[i * 2] = pal[hi];
                                }
                                if lo != 0 {
                                    dst[i * 2 + 1] = pal[lo];
                                }
                            }
                        }
                    } else {
                        for (i, d) in dst.iter_mut().enumerate() {
                            let fx = fine_x0 + i;
                            let px = if hflip { 7 - fx } else { fx };
                            let b = row4[px >> 1];
                            let ci = usize::from(if (px & 1) == 0 { b >> 4 } else { b & 0x0F });
                            if ci != 0 {
                                *d = pal[ci];
                            }
                        }
                    }
                }
                x += span;
            }
        }
    }

    fn draw_sprites_prio(&mut self, y: usize, w: usize, active: &[(u8, u8)], target_prio: u8) {
        let y_i32 = y as i32;
        let w_i32 = w as i32;
        let ram = &self.cynthia_ram;
        let tpal_rgba = &self.tpal_rgba;

        // Draw back-to-front so lower sprite indices override higher sprite indices cleanly.
        for &(raw_idx, prio) in active.iter().rev() {
            if prio != target_prio {
                continue;
            }
            let spr = self.sprites[usize::from(raw_idx)];
            let sx = (i32::from(spr.x & 0x3FF)) - 16;
            if sx >= w_i32 || sx + 16 <= 0 {
                continue;
            }
            let sy = (i32::from(spr.y & 0x3FF)) - 16;
            let fine_y = (y_i32 - sy) as usize;
            let pcg = usize::from(spr.attr & 0x00FF);
            let pal = &tpal_rgba[usize::from((spr.attr >> 8) & 0x000F) * 16..];
            let hflip = (spr.attr & 0x4000) != 0;
            let vflip = (spr.attr & 0x8000) != 0;
            let py = if vflip { 15 - fine_y } else { fine_y };

            let py_off = ((py >> 3) << 5) + (py & 7) * 4;
            let pcg_base = pcg * 128 + py_off;
            let l_off = pcg_base & (CYNTHIA_RAM_BYTES - 1);
            let r_off = (pcg_base + 64) & (CYNTHIA_RAM_BYTES - 1);
            let left4 = [ram[l_off], ram[l_off + 1], ram[l_off + 2], ram[l_off + 3]];
            let right4 = [ram[r_off], ram[r_off + 1], ram[r_off + 2], ram[r_off + 3]];
            if u32::from_ne_bytes(left4) == 0 && u32::from_ne_bytes(right4) == 0 {
                continue;
            }

            let col_start = (-sx).max(0) as usize;
            let col_end = (w_i32 - sx).min(16) as usize;
            let dst_base = (sx + col_start as i32) as usize;
            let dst = &mut self.line_sp[dst_base..dst_base + (col_end - col_start)];
            if col_start == 0 && col_end == 16 && !hflip {
                for i in 0..4usize {
                    let b = left4[i];
                    if b != 0 {
                        let hi = usize::from(b >> 4);
                        let lo = usize::from(b & 0x0F);
                        if hi != 0 {
                            dst[i * 2] = pal[hi];
                        }
                        if lo != 0 {
                            dst[i * 2 + 1] = pal[lo];
                        }
                    }
                    let b2 = right4[i];
                    if b2 != 0 {
                        let hi = usize::from(b2 >> 4);
                        let lo = usize::from(b2 & 0x0F);
                        if hi != 0 {
                            dst[8 + i * 2] = pal[hi];
                        }
                        if lo != 0 {
                            dst[8 + i * 2 + 1] = pal[lo];
                        }
                    }
                }
            } else {
                for (i, d) in dst.iter_mut().enumerate() {
                    let col = col_start + i;
                    let px = if hflip { 15 - col } else { col };
                    let b = if px < 8 {
                        left4[px >> 1]
                    } else {
                        right4[(px - 8) >> 1]
                    };
                    let ci = usize::from(if (px & 1) == 0 { b >> 4 } else { b & 0x0F });
                    if ci != 0 {
                        *d = pal[ci];
                    }
                }
            }
        }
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
        self.sync_gpal_rgba();
        self.sync_tpal_rgba();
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
