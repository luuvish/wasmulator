// SPDX-License-Identifier: MIT
//! Clean-room GBA Scanline 2D Picture Processing Unit (`240 × 160`):
//! - BG Modes 0–5 (Text 4bpp/8bpp, Affine BG2/BG3 with latched reference points & wrapping,
//!   Mode 3 15-bit bitmap, Mode 4 8-bit double-buffered paletted bitmap, Mode 5 160×128 15-bit
//!   double-buffered bitmap)
//! - 128 OAM sprites (regular & affine + double-size + 1D/2D VRAM mapping + semi-transparent
//!   + OBJ window + OBJ mosaic)
//! - Windows (`WIN0` / `WIN1` / `OBJWIN` / `WINOUT`), BG/OBJ mosaic, 5-bit color math
//!   (alpha blending, brightness increase/decrease), `DISPSTAT` VBlank/HBlank/VCount flags & IRQs
//! - Toggleable reflective GBA TFT LCD color-correction LUT (`lcd_color_correction`)
//!
//! Zero `dyn` and zero heap allocations in the hot scanline loop.

use serde::{Deserialize, Serialize};
use wasmulator_core_api::{InterlaceField, PixelFormat, VideoSink};

use crate::profile::{GBA_SCREEN_HEIGHT, GBA_SCREEN_WIDTH};

/// Palette RAM size (`1 KiB`: `512 B` BG + `512 B` OBJ).
pub const PALETTE_RAM_BYTES: usize = 1024;
/// VRAM size (`96 KiB`: `64 KiB` BG + `32 KiB` OBJ, mirrored inside `128 KiB`).
pub const VRAM_BYTES: usize = 96 * 1024;
/// OAM size (`1 KiB`: `128` sprite entries interleaved with `32` affine matrices).
pub const OAM_BYTES: usize = 1024;

const SCREEN_W: usize = GBA_SCREEN_WIDTH as usize;
const SCREEN_H: usize = GBA_SCREEN_HEIGHT as usize;
const FRAMEBUFFER_BYTES: usize = SCREEN_W * SCREEN_H * 4;

/// Debug layer visibility masks (`BG0..BG3` + `OBJ`).
pub mod layer_mask {
    pub const BG0: u8 = 1 << 0;
    pub const BG1: u8 = 1 << 1;
    pub const BG2: u8 = 1 << 2;
    pub const BG3: u8 = 1 << 3;
    pub const OBJ: u8 = 1 << 4;
    pub const ALL: u8 = BG0 | BG1 | BG2 | BG3 | OBJ;
}

mod layer_id {
    pub const OBJ: u8 = 4;
    pub const BACKDROP: u8 = 5;
}

/// Precomputed 5-bit linear-light gamma curve modeling the GBA's unlit reflective TFT LCD
/// response (~gamma 3.4 compressed into sRGB range, integer fixed-point `0..=255`).
const GBA_LCD_GAMMA_5TO8: [u8; 32] = [
    0, 2, 5, 9, 13, 18, 24, 30, 37, 44, 52, 61, 70, 80, 90, 101, 112, 124, 136, 148, 161, 174, 187,
    200, 212, 223, 233, 241, 247, 251, 254, 255,
];

/// Converts a GBA 15-bit `RGB555` color (`0bbbbbgggggrrrrr`) to `RGBA8888`, optionally applying
/// the clean-room reflective GBA LCD gamma & gamut color-correction LUT.
#[inline]
pub const fn rgb555_to_rgba8888(c: u16, lcd_color_correction: bool) -> [u8; 4] {
    let r5 = (c & 0x1F) as usize;
    let g5 = ((c >> 5) & 0x1F) as usize;
    let b5 = ((c >> 10) & 0x1F) as usize;
    if !lcd_color_correction {
        let r = ((r5 << 3) | (r5 >> 2)) as u8;
        let g = ((g5 << 3) | (g5 >> 2)) as u8;
        let b = ((b5 << 3) | (b5 >> 2)) as u8;
        [r, g, b, 0xFF]
    } else {
        let lr = GBA_LCD_GAMMA_5TO8[r5] as u32;
        let lg = GBA_LCD_GAMMA_5TO8[g5] as u32;
        let lb = GBA_LCD_GAMMA_5TO8[b5] as u32;
        // Clean-room reflective GBA LCD primary gamut matrix (integer fixed-point /32):
        // slightly desaturated warm greens and lifted shadow-mid contrast.
        let rr = (lr * 26 + lg * 4 + lb * 2) >> 5;
        let gg = (lr * 2 + lg * 23 + lb * 7) >> 5;
        let bb = (lr * 4 + lg * 5 + lb * 23) >> 5;
        let r = if rr > 255 { 255 } else { rr } as u8;
        let g = if gg > 255 { 255 } else { gg } as u8;
        let b = if bb > 255 { 255 } else { bb } as u8;
        [r, g, b, 0xFF]
    }
}

/// Normalizes a GBA VRAM offset within the `128 KiB` window (`0x0601_8000..` mirrors `0x0601_0000..`).
#[inline(always)]
pub const fn normalize_vram_offset(addr: u32) -> usize {
    let off = (addr as usize) & 0x1_FFFF;
    if off >= VRAM_BYTES {
        off - 0x8000
    } else {
        off
    }
}

/// Affine background registers (`BG2` or `BG3`) with hardware latched internal reference point.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct BgAffineRegs {
    pub pa: i16,
    pub pb: i16,
    pub pc: i16,
    pub pd: i16,
    pub x: i32,
    pub y: i32,
    pub ref_x: i32,
    pub ref_y: i32,
    /// Latched mosaic-row affine reference point (updated on vertical mosaic boundaries).
    pub mosaic_ref_x: i32,
    pub mosaic_ref_y: i32,
}

impl Default for BgAffineRegs {
    fn default() -> Self {
        Self {
            pa: 0x0100,
            pb: 0,
            pc: 0,
            pd: 0x0100,
            x: 0,
            y: 0,
            ref_x: 0,
            ref_y: 0,
            mosaic_ref_x: 0,
            mosaic_ref_y: 0,
        }
    }
}

/// Serializable PPU register snapshot (kept separate from raw `PPU_MEM` binary section).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct GbaPpuRegs {
    pub dispcnt: u16,
    pub greenswap: u16,
    pub dispstat: u16,
    pub bgcnt: [u16; 4],
    pub bghofs: [u16; 4],
    pub bgvofs: [u16; 4],
    pub affine: [BgAffineRegs; 2],
    pub win0h: u16,
    pub win1h: u16,
    pub win0v: u16,
    pub win1v: u16,
    pub winin: u16,
    pub winout: u16,
    pub mosaic: u16,
    pub bldcnt: u16,
    pub bldalpha: u16,
    pub bldy: u16,
}

impl Default for GbaPpuRegs {
    fn default() -> Self {
        Self {
            dispcnt: 0x0080, // Forced blank on cold reset
            greenswap: 0,
            dispstat: 0,
            bgcnt: [0; 4],
            bghofs: [0; 4],
            bgvofs: [0; 4],
            affine: [BgAffineRegs::default(), BgAffineRegs::default()],
            win0h: 0,
            win1h: 0,
            win0v: 0,
            win1v: 0,
            winin: 0,
            winout: 0,
            mosaic: 0,
            bldcnt: 0,
            bldalpha: 0,
            bldy: 0,
        }
    }
}

/// Complete clean-room GBA 2D PPU (`240 × 160` RGBA8888).
#[derive(Clone, Debug)]
pub struct GbaPpu {
    pub regs: GbaPpuRegs,
    pub palette: Vec<u8>,
    pub vram: Vec<u8>,
    pub oam: Vec<u8>,
    framebuffer: Vec<u8>,
    debug_hidden_mask: u8,
}

impl Default for GbaPpu {
    fn default() -> Self {
        Self::new()
    }
}

impl GbaPpu {
    /// Constructs a new GBA PPU with zeroed PAL/VRAM/OAM and pre-allocated `240×160` RGBA buffer.
    pub fn new() -> Self {
        Self {
            regs: GbaPpuRegs::default(),
            palette: vec![0u8; PALETTE_RAM_BYTES],
            vram: vec![0u8; VRAM_BYTES],
            oam: vec![0u8; OAM_BYTES],
            framebuffer: vec![0xFFu8; FRAMEBUFFER_BYTES],
            debug_hidden_mask: 0,
        }
    }

    /// Resets PPU registers and (on hard reset) PAL/VRAM/OAM memory.
    pub fn reset(&mut self, hard: bool) {
        self.regs = GbaPpuRegs::default();
        if hard {
            self.palette.fill(0);
            self.vram.fill(0);
            self.oam.fill(0);
            self.framebuffer.fill(0xFF);
        }
    }

    /// Returns the debug visible-layer mask (`layer_mask::BG0..OBJ`).
    #[inline]
    pub const fn debug_layer_mask(&self) -> u8 {
        (!self.debug_hidden_mask) & layer_mask::ALL
    }

    /// Sets the debug visible-layer mask (`layer_mask::BG0..OBJ`).
    #[inline]
    pub fn set_debug_layer_mask(&mut self, mask: u8) {
        self.debug_hidden_mask = (!mask) & layer_mask::ALL;
    }

    /// Raw `240×160` RGBA8888 framebuffer slice.
    #[inline]
    pub fn framebuffer(&self) -> &[u8] {
        &self.framebuffer
    }

    /// Returns `true` when `DISPCNT` is in bitmap modes `3..=5` (`0x0600_0000..0x0601_3FFF` BG).
    #[inline(always)]
    pub const fn is_bitmap_mode(&self) -> bool {
        (self.regs.dispcnt & 7) >= 3
    }

    /// Reloads internal BG2/BG3 affine reference latches (performed at VBlank scanline 160).
    #[inline]
    pub fn reload_affine_refs(&mut self) {
        for aff in &mut self.regs.affine {
            aff.ref_x = aff.x;
            aff.ref_y = aff.y;
            aff.mosaic_ref_x = aff.x;
            aff.mosaic_ref_y = aff.y;
        }
    }

    /// Advances internal BG2/BG3 affine reference latches by one visible scanline (`PB`, `PD`).
    #[inline]
    pub fn step_affine_refs(&mut self, next_y: u16) {
        let bg_v_mos = ((self.regs.mosaic >> 4) & 0xF) + 1;
        for (i, aff) in self.regs.affine.iter_mut().enumerate() {
            aff.ref_x = aff.ref_x.wrapping_add(i32::from(aff.pb));
            aff.ref_y = aff.ref_y.wrapping_add(i32::from(aff.pd));
            let mosaic_en = (self.regs.bgcnt[i + 2] & (1 << 6)) != 0;
            if !mosaic_en || bg_v_mos <= 1 || next_y.is_multiple_of(bg_v_mos) {
                aff.mosaic_ref_x = aff.ref_x;
                aff.mosaic_ref_y = aff.ref_y;
            }
        }
    }

    // ---- Memory Accessors (with exact GBA 8-bit PAL/VRAM/OAM quirks) ----

    #[inline(always)]
    pub fn read_palette_u8(&self, addr: u32) -> u8 {
        self.palette[(addr as usize) & (PALETTE_RAM_BYTES - 1)]
    }

    #[inline(always)]
    pub fn read_palette_u16(&self, addr: u32) -> u16 {
        let off = (addr as usize) & (PALETTE_RAM_BYTES - 2);
        u16::from_le_bytes([self.palette[off], self.palette[off + 1]])
    }

    #[inline(always)]
    pub fn read_palette_u32(&self, addr: u32) -> u32 {
        let off = (addr as usize) & (PALETTE_RAM_BYTES - 4);
        u32::from_le_bytes([
            self.palette[off],
            self.palette[off + 1],
            self.palette[off + 2],
            self.palette[off + 3],
        ])
    }

    /// 8-bit write to GBA Palette RAM mirrors the byte across the entire aligned 16-bit halfword.
    #[inline(always)]
    pub fn write_palette_u8(&mut self, addr: u32, val: u8) {
        let off = (addr as usize) & (PALETTE_RAM_BYTES - 2);
        self.palette[off] = val;
        self.palette[off + 1] = val;
    }

    #[inline(always)]
    pub fn write_palette_u16(&mut self, addr: u32, val: u16) {
        let off = (addr as usize) & (PALETTE_RAM_BYTES - 2);
        let le = val.to_le_bytes();
        self.palette[off] = le[0];
        self.palette[off + 1] = le[1];
    }

    #[inline(always)]
    pub fn write_palette_u32(&mut self, addr: u32, val: u32) {
        let off = (addr as usize) & (PALETTE_RAM_BYTES - 4);
        self.palette[off..off + 4].copy_from_slice(&val.to_le_bytes());
    }

    #[inline(always)]
    pub fn read_vram_u8(&self, addr: u32) -> u8 {
        self.vram[normalize_vram_offset(addr)]
    }

    #[inline(always)]
    pub fn read_vram_u16(&self, addr: u32) -> u16 {
        let off = normalize_vram_offset(addr) & !1;
        u16::from_le_bytes([self.vram[off], self.vram[off + 1]])
    }

    #[inline(always)]
    pub fn read_vram_u32(&self, addr: u32) -> u32 {
        let off = normalize_vram_offset(addr) & !3;
        u32::from_le_bytes([
            self.vram[off],
            self.vram[off + 1],
            self.vram[off + 2],
            self.vram[off + 3],
        ])
    }

    /// 8-bit write to BG VRAM mirrors into halfword; 8-bit write to OBJ VRAM is ignored on GBA.
    #[inline(always)]
    pub fn write_vram_u8(&mut self, addr: u32, val: u8) {
        let off = normalize_vram_offset(addr);
        let obj_start = if self.is_bitmap_mode() {
            0x14000
        } else {
            0x10000
        };
        if off < obj_start {
            let aligned = off & !1;
            self.vram[aligned] = val;
            self.vram[aligned + 1] = val;
        }
    }

    #[inline(always)]
    pub fn write_vram_u16(&mut self, addr: u32, val: u16) {
        let off = normalize_vram_offset(addr) & !1;
        let le = val.to_le_bytes();
        self.vram[off] = le[0];
        self.vram[off + 1] = le[1];
    }

    #[inline(always)]
    pub fn write_vram_u32(&mut self, addr: u32, val: u32) {
        let off = normalize_vram_offset(addr) & !3;
        self.vram[off..off + 4].copy_from_slice(&val.to_le_bytes());
    }

    #[inline(always)]
    pub fn read_oam_u8(&self, addr: u32) -> u8 {
        self.oam[(addr as usize) & (OAM_BYTES - 1)]
    }

    #[inline(always)]
    pub fn read_oam_u16(&self, addr: u32) -> u16 {
        let off = (addr as usize) & (OAM_BYTES - 2);
        u16::from_le_bytes([self.oam[off], self.oam[off + 1]])
    }

    #[inline(always)]
    pub fn read_oam_u32(&self, addr: u32) -> u32 {
        let off = (addr as usize) & (OAM_BYTES - 4);
        u32::from_le_bytes([
            self.oam[off],
            self.oam[off + 1],
            self.oam[off + 2],
            self.oam[off + 3],
        ])
    }

    /// 8-bit writes to GBA OAM are completely ignored by hardware.
    #[inline(always)]
    pub fn write_oam_u8(&mut self, _addr: u32, _val: u8) {}

    #[inline(always)]
    pub fn write_oam_u16(&mut self, addr: u32, val: u16) {
        let off = (addr as usize) & (OAM_BYTES - 2);
        let le = val.to_le_bytes();
        self.oam[off] = le[0];
        self.oam[off + 1] = le[1];
    }

    #[inline(always)]
    pub fn write_oam_u32(&mut self, addr: u32, val: u32) {
        let off = (addr as usize) & (OAM_BYTES - 4);
        self.oam[off..off + 4].copy_from_slice(&val.to_le_bytes());
    }

    // ---- I/O Register Access (`0x0400_0000..=0x0400_0056`) ----

    /// Reads a 16-bit LCD I/O register (returns `None` for write-only offsets so bus returns open bus).
    pub fn read_io16(&self, offset: u32, vcount: u16, in_hblank: bool) -> Option<u16> {
        match offset & 0x3FE {
            0x00 => Some(self.regs.dispcnt),
            0x02 => Some(self.regs.greenswap),
            0x04 => {
                let vblank_flag = u16::from((160..227).contains(&vcount));
                let hblank_flag = u16::from(in_hblank) << 1;
                let lyc = (self.regs.dispstat >> 8) & 0xFF;
                let vmatch_flag = u16::from(vcount == lyc) << 2;
                Some((self.regs.dispstat & 0xFF38) | vblank_flag | hblank_flag | vmatch_flag)
            }
            0x06 => Some(vcount),
            0x08 => Some(self.regs.bgcnt[0]),
            0x0A => Some(self.regs.bgcnt[1]),
            0x0C => Some(self.regs.bgcnt[2]),
            0x0E => Some(self.regs.bgcnt[3]),
            0x48 => Some(self.regs.winin),
            0x4A => Some(self.regs.winout),
            0x50 => Some(self.regs.bldcnt),
            0x52 => Some(self.regs.bldalpha),
            _ => None,
        }
    }

    /// Writes a 16-bit LCD I/O register.
    pub fn write_io16(&mut self, offset: u32, val: u16) {
        match offset & 0x3FE {
            0x00 => self.regs.dispcnt = val,
            0x02 => self.regs.greenswap = val & 1,
            0x04 => self.regs.dispstat = val & 0xFF38,
            0x08 => self.regs.bgcnt[0] = val & 0xDFFF,
            0x0A => self.regs.bgcnt[1] = val & 0xDFFF,
            0x0C => self.regs.bgcnt[2] = val,
            0x0E => self.regs.bgcnt[3] = val,
            0x10 => self.regs.bghofs[0] = val & 0x01FF,
            0x12 => self.regs.bgvofs[0] = val & 0x01FF,
            0x14 => self.regs.bghofs[1] = val & 0x01FF,
            0x16 => self.regs.bgvofs[1] = val & 0x01FF,
            0x18 => self.regs.bghofs[2] = val & 0x01FF,
            0x1A => self.regs.bgvofs[2] = val & 0x01FF,
            0x1C => self.regs.bghofs[3] = val & 0x01FF,
            0x1E => self.regs.bgvofs[3] = val & 0x01FF,
            0x20 => self.regs.affine[0].pa = val as i16,
            0x22 => self.regs.affine[0].pb = val as i16,
            0x24 => self.regs.affine[0].pc = val as i16,
            0x26 => self.regs.affine[0].pd = val as i16,
            0x28 => {
                let x = sign_extend_28((self.regs.affine[0].x & !0xFFFF) | i32::from(val));
                self.regs.affine[0].x = x;
                self.regs.affine[0].ref_x = x;
                self.regs.affine[0].mosaic_ref_x = x;
            }
            0x2A => {
                let x = sign_extend_28((self.regs.affine[0].x & 0xFFFF) | (i32::from(val) << 16));
                self.regs.affine[0].x = x;
                self.regs.affine[0].ref_x = x;
                self.regs.affine[0].mosaic_ref_x = x;
            }
            0x2C => {
                let y = sign_extend_28((self.regs.affine[0].y & !0xFFFF) | i32::from(val));
                self.regs.affine[0].y = y;
                self.regs.affine[0].ref_y = y;
                self.regs.affine[0].mosaic_ref_y = y;
            }
            0x2E => {
                let y = sign_extend_28((self.regs.affine[0].y & 0xFFFF) | (i32::from(val) << 16));
                self.regs.affine[0].y = y;
                self.regs.affine[0].ref_y = y;
                self.regs.affine[0].mosaic_ref_y = y;
            }
            0x30 => self.regs.affine[1].pa = val as i16,
            0x32 => self.regs.affine[1].pb = val as i16,
            0x34 => self.regs.affine[1].pc = val as i16,
            0x36 => self.regs.affine[1].pd = val as i16,
            0x38 => {
                let x = sign_extend_28((self.regs.affine[1].x & !0xFFFF) | i32::from(val));
                self.regs.affine[1].x = x;
                self.regs.affine[1].ref_x = x;
                self.regs.affine[1].mosaic_ref_x = x;
            }
            0x3A => {
                let x = sign_extend_28((self.regs.affine[1].x & 0xFFFF) | (i32::from(val) << 16));
                self.regs.affine[1].x = x;
                self.regs.affine[1].ref_x = x;
                self.regs.affine[1].mosaic_ref_x = x;
            }
            0x3C => {
                let y = sign_extend_28((self.regs.affine[1].y & !0xFFFF) | i32::from(val));
                self.regs.affine[1].y = y;
                self.regs.affine[1].ref_y = y;
                self.regs.affine[1].mosaic_ref_y = y;
            }
            0x3E => {
                let y = sign_extend_28((self.regs.affine[1].y & 0xFFFF) | (i32::from(val) << 16));
                self.regs.affine[1].y = y;
                self.regs.affine[1].ref_y = y;
                self.regs.affine[1].mosaic_ref_y = y;
            }
            0x40 => self.regs.win0h = val,
            0x42 => self.regs.win1h = val,
            0x44 => self.regs.win0v = val,
            0x46 => self.regs.win1v = val,
            0x48 => self.regs.winin = val & 0x3F3F,
            0x4A => self.regs.winout = val & 0x3F3F,
            0x4C => self.regs.mosaic = val,
            0x50 => self.regs.bldcnt = val & 0x3FFF,
            0x52 => self.regs.bldalpha = val & 0x1F1F,
            0x54 => self.regs.bldy = val & 0x001F,
            _ => {}
        }
    }

    /// Writes a 32-bit LCD I/O register.
    pub fn write_io32(&mut self, offset: u32, val: u32) {
        let off = offset & 0x3FC;
        match off {
            0x28 => {
                let x = sign_extend_28(val as i32);
                self.regs.affine[0].x = x;
                self.regs.affine[0].ref_x = x;
                self.regs.affine[0].mosaic_ref_x = x;
            }
            0x2C => {
                let y = sign_extend_28(val as i32);
                self.regs.affine[0].y = y;
                self.regs.affine[0].ref_y = y;
                self.regs.affine[0].mosaic_ref_y = y;
            }
            0x38 => {
                let x = sign_extend_28(val as i32);
                self.regs.affine[1].x = x;
                self.regs.affine[1].ref_x = x;
                self.regs.affine[1].mosaic_ref_x = x;
            }
            0x3C => {
                let y = sign_extend_28(val as i32);
                self.regs.affine[1].y = y;
                self.regs.affine[1].ref_y = y;
                self.regs.affine[1].mosaic_ref_y = y;
            }
            _ => {
                self.write_io16(off, (val & 0xFFFF) as u16);
                self.write_io16(off + 2, ((val >> 16) & 0xFFFF) as u16);
            }
        }
    }

    // ---- Scanline Rendering (`y = 0..160`, zero heap allocations) ----

    /// Renders visible scanline `y` (`0..160`) into the internal `240×160` RGBA8888 framebuffer
    /// (unless `present_video` is `false`, in which case pixel rendering is skipped while affine
    /// reference latches still advance deterministically!).
    pub fn render_scanline(&mut self, y: u16, present_video: bool, lcd_color_correction: bool) {
        if y >= GBA_SCREEN_HEIGHT {
            return;
        }
        if present_video {
            let mut line_rgb555 = [0u16; SCREEN_W];
            self.compose_scanline_rgb555(y, &mut line_rgb555);
            let row_start = (y as usize) * SCREEN_W * 4;
            let row = &mut self.framebuffer[row_start..row_start + SCREEN_W * 4];
            for (x, &c) in line_rgb555.iter().enumerate() {
                let rgba = rgb555_to_rgba8888(c, lcd_color_correction);
                let dst = x * 4;
                row[dst..dst + 4].copy_from_slice(&rgba);
            }
        }
        self.step_affine_refs(y + 1);
    }

    /// Presents the rendered `240×160` RGBA8888 framebuffer into `sink`.
    pub fn present(&self, sink: &mut dyn VideoSink) {
        let w = GBA_SCREEN_WIDTH;
        let h = GBA_SCREEN_HEIGHT;
        if let Some(mut surface) = sink.surface_mut(0, w, h, PixelFormat::Rgba8888) {
            let row_bytes = SCREEN_W * 4;
            if surface.stride_bytes as usize == row_bytes {
                surface.pixels[..FRAMEBUFFER_BYTES].copy_from_slice(&self.framebuffer);
            } else {
                for y in 0..SCREEN_H {
                    if let Some(dst_row) = surface.row_mut(y as u16) {
                        let s = y * row_bytes;
                        dst_row.copy_from_slice(&self.framebuffer[s..s + row_bytes]);
                    }
                }
            }
        }
        sink.present(0, w, h, PixelFormat::Rgba8888, InterlaceField::Progressive);
    }

    fn compose_scanline_rgb555(&self, y: u16, out_rgb555: &mut [u16; SCREEN_W]) {
        // Forced blank (`DISPCNT` bit 7) renders pure white (`0x7FFF`).
        if (self.regs.dispcnt & (1 << 7)) != 0 {
            out_rgb555.fill(0x7FFF);
            return;
        }

        let backdrop = self.read_palette_u16(0) & 0x7FFF;
        let mut top_col = [backdrop; SCREEN_W];
        let mut top_id = [layer_id::BACKDROP; SCREEN_W];
        let mut top_prio = [4u8; SCREEN_W];
        let mut top_semi = [false; SCREEN_W];

        let mut bot_col = [backdrop; SCREEN_W];
        let mut bot_id = [layer_id::BACKDROP; SCREEN_W];
        let mut bot_prio = [4u8; SCREEN_W];

        // 1. Evaluate 128 OAM sprites (also builds OBJ Window mask when enabled).
        let mut obj_col = [0u16; SCREEN_W];
        let mut obj_prio = [4u8; SCREEN_W];
        let mut obj_semi = [false; SCREEN_W];
        let mut obj_present = [false; SCREEN_W];
        let mut obj_win = [false; SCREEN_W];

        let obj_enabled = (self.regs.dispcnt & (1 << 12)) != 0;
        let obj_win_enabled = (self.regs.dispcnt & (1 << 15)) != 0;
        if obj_enabled || obj_win_enabled {
            self.render_sprites_scanline(
                y,
                &mut obj_col,
                &mut obj_prio,
                &mut obj_semi,
                &mut obj_present,
                &mut obj_win,
            );
        }

        // 2. Evaluate window enable mask per pixel (`bits 0..3 = BG0..3, bit 4 = OBJ, bit 5 = FX`).
        let mut win_mask = [0x3Fu8; SCREEN_W];
        if (self.regs.dispcnt & 0xE000) != 0 {
            self.compute_window_mask(y, &obj_win, &mut win_mask);
        }

        // 3. Insert OBJ pixels into top/bottom layer stack.
        if obj_enabled && (self.debug_hidden_mask & layer_mask::OBJ) == 0 {
            for x in 0..SCREEN_W {
                if obj_present[x] && (win_mask[x] & (1 << 4)) != 0 {
                    insert_pixel(
                        x,
                        obj_col[x],
                        layer_id::OBJ,
                        obj_prio[x],
                        obj_semi[x],
                        &mut top_col,
                        &mut top_id,
                        &mut top_prio,
                        &mut top_semi,
                        &mut bot_col,
                        &mut bot_id,
                        &mut bot_prio,
                    );
                }
            }
        }

        // 4. Evaluate active BG layers according to `DISPCNT` Mode `0..=5`.
        let mode = self.regs.dispcnt & 7;
        let mut bg_line = [0u16; SCREEN_W];
        let mut bg_opaque = [false; SCREEN_W];
        let bg_h_mos = ((self.regs.mosaic & 0xF) + 1) as usize;

        for bg in 0..4usize {
            if (self.regs.dispcnt & (1 << (8 + bg))) == 0
                || (self.debug_hidden_mask & (1u8 << bg)) != 0
            {
                continue;
            }
            let kind = match (mode, bg) {
                (0, _) => BgKind::Text,
                (1, 0..=1) => BgKind::Text,
                (1, 2) => BgKind::Affine,
                (2, 2..=3) => BgKind::Affine,
                (3, 2) => BgKind::Mode3Bitmap,
                (4, 2) => BgKind::Mode4Bitmap,
                (5, 2) => BgKind::Mode5Bitmap,
                _ => BgKind::Disabled,
            };
            if kind == BgKind::Disabled {
                continue;
            }

            bg_opaque.fill(false);
            match kind {
                BgKind::Text => self.render_bg_text(bg, y, &mut bg_line, &mut bg_opaque),
                BgKind::Affine => self.render_bg_affine(bg, &mut bg_line, &mut bg_opaque),
                BgKind::Mode3Bitmap => self.render_bg_mode3(&mut bg_line, &mut bg_opaque),
                BgKind::Mode4Bitmap => self.render_bg_mode4(&mut bg_line, &mut bg_opaque),
                BgKind::Mode5Bitmap => self.render_bg_mode5(&mut bg_line, &mut bg_opaque),
                BgKind::Disabled => {}
            }

            // Apply horizontal BG mosaic if enabled for this BG layer.
            if (self.regs.bgcnt[bg] & (1 << 6)) != 0 && bg_h_mos > 1 {
                let mut x = 0usize;
                while x < SCREEN_W {
                    let hold_col = bg_line[x];
                    let hold_op = bg_opaque[x];
                    let end = (x + bg_h_mos).min(SCREEN_W);
                    for k in x + 1..end {
                        bg_line[k] = hold_col;
                        bg_opaque[k] = hold_op;
                    }
                    x = end;
                }
            }

            let prio = (self.regs.bgcnt[bg] & 3) as u8;
            let lid = bg as u8;
            let wbit = 1u8 << bg;
            for x in 0..SCREEN_W {
                if bg_opaque[x] && (win_mask[x] & wbit) != 0 {
                    insert_pixel(
                        x,
                        bg_line[x],
                        lid,
                        prio,
                        false,
                        &mut top_col,
                        &mut top_id,
                        &mut top_prio,
                        &mut top_semi,
                        &mut bot_col,
                        &mut bot_id,
                        &mut bot_prio,
                    );
                }
            }
        }

        // 5. Apply 5-bit GBA Color Special Effects (`BLDCNT`, `BLDALPHA`, `BLDY`).
        let bld_mode = (self.regs.bldcnt >> 6) & 3;
        let eva = (self.regs.bldalpha & 0x1F).min(16);
        let evb = ((self.regs.bldalpha >> 8) & 0x1F).min(16);
        let evy = (self.regs.bldy & 0x1F).min(16);

        for x in 0..SCREEN_W {
            let mut c = top_col[x];
            let fx_en = (win_mask[x] & (1 << 5)) != 0;
            let top_target = (self.regs.bldcnt & (1u16 << top_id[x])) != 0;
            let bot_target = (self.regs.bldcnt & (1u16 << (8 + bot_id[x]))) != 0;

            if top_semi[x] && bot_target {
                c = blend_alpha_555(c, bot_col[x], eva, evb);
            } else if fx_en && top_target {
                match bld_mode {
                    1 if bot_target => c = blend_alpha_555(c, bot_col[x], eva, evb),
                    2 => c = blend_bright_inc_555(c, evy),
                    3 => c = blend_bright_dec_555(c, evy),
                    _ => {}
                }
            }
            out_rgb555[x] = c;
        }
    }

    fn compute_window_mask(
        &self,
        y: u16,
        obj_win: &[bool; SCREEN_W],
        mask_out: &mut [u8; SCREEN_W],
    ) {
        let win0_en = (self.regs.dispcnt & (1 << 13)) != 0;
        let win1_en = (self.regs.dispcnt & (1 << 14)) != 0;
        let objw_en = (self.regs.dispcnt & (1 << 15)) != 0;

        let w0_y = win0_en && in_window_range(y, self.regs.win0v);
        let w1_y = win1_en && in_window_range(y, self.regs.win1v);

        let w0_bits = (self.regs.winin & 0x3F) as u8;
        let w1_bits = ((self.regs.winin >> 8) & 0x3F) as u8;
        let out_bits = (self.regs.winout & 0x3F) as u8;
        let obj_bits = ((self.regs.winout >> 8) & 0x3F) as u8;

        for x in 0..SCREEN_W {
            let x16 = x as u16;
            mask_out[x] = if w0_y && in_window_range(x16, self.regs.win0h) {
                w0_bits
            } else if w1_y && in_window_range(x16, self.regs.win1h) {
                w1_bits
            } else if objw_en && obj_win[x] {
                obj_bits
            } else {
                out_bits
            };
        }
    }

    fn render_bg_text(
        &self,
        bg: usize,
        y: u16,
        out_col: &mut [u16; SCREEN_W],
        out_opaque: &mut [bool; SCREEN_W],
    ) {
        let cnt = self.regs.bgcnt[bg];
        let is_8bpp = (cnt & (1 << 7)) != 0;
        let mosaic_en = (cnt & (1 << 6)) != 0;
        let bg_v_mos = ((self.regs.mosaic >> 4) & 0xF) + 1;
        let eff_y = if mosaic_en && bg_v_mos > 1 {
            y - (y % bg_v_mos)
        } else {
            y
        };

        let char_base = (((cnt >> 2) & 3) as usize) * 0x4000;
        let screen_base = (((cnt >> 8) & 0x1F) as usize) * 0x800;
        let size = (cnt >> 14) & 3;
        let map_w_mask: usize = if (size & 1) != 0 { 511 } else { 255 };
        let map_h_mask: usize = if (size & 2) != 0 { 511 } else { 255 };

        let sy = (eff_y as usize + self.regs.bgvofs[bg] as usize) & map_h_mask;
        let tile_y = (sy >> 3) & 31;
        let fine_y = sy & 7;
        let y_block_off = if sy >= 256 {
            if (size & 1) != 0 {
                0x1000usize
            } else {
                0x800usize
            }
        } else {
            0
        };

        let hofs = self.regs.bghofs[bg] as usize;
        for x in 0..SCREEN_W {
            let sx = (x + hofs) & map_w_mask;
            let tile_x = (sx >> 3) & 31;
            let fine_x = sx & 7;
            let x_block_off = if sx >= 256 { 0x800usize } else { 0 };

            let entry_off =
                (screen_base + y_block_off + x_block_off + (tile_y * 32 + tile_x) * 2) & 0xFFFF;
            let entry = u16::from_le_bytes([self.vram[entry_off], self.vram[entry_off + 1]]);
            let tile_num = (entry & 0x03FF) as usize;
            let hflip = (entry & (1 << 10)) != 0;
            let vflip = (entry & (1 << 11)) != 0;
            let pal_num = ((entry >> 12) & 0x0F) as usize;

            let px_x = if hflip { 7 - fine_x } else { fine_x };
            let px_y = if vflip { 7 - fine_y } else { fine_y };

            let color = if !is_8bpp {
                let addr = char_base + tile_num * 32 + px_y * 4 + (px_x >> 1);
                if addr >= 0x10000 {
                    continue;
                }
                let byte = self.vram[addr];
                let idx = if (px_x & 1) != 0 {
                    (byte >> 4) as usize
                } else {
                    (byte & 0x0F) as usize
                };
                if idx == 0 {
                    continue;
                }
                self.read_palette_u16(((pal_num * 16 + idx) * 2) as u32) & 0x7FFF
            } else {
                let addr = char_base + tile_num * 64 + px_y * 8 + px_x;
                if addr >= 0x10000 {
                    continue;
                }
                let idx = self.vram[addr] as usize;
                if idx == 0 {
                    continue;
                }
                self.read_palette_u16((idx * 2) as u32) & 0x7FFF
            };

            out_col[x] = color;
            out_opaque[x] = true;
        }
    }

    fn render_bg_affine(
        &self,
        bg: usize,
        out_col: &mut [u16; SCREEN_W],
        out_opaque: &mut [bool; SCREEN_W],
    ) {
        let aff = &self.regs.affine[bg - 2];
        let cnt = self.regs.bgcnt[bg];
        let wrap = (cnt & (1 << 13)) != 0;
        let mosaic_en = (cnt & (1 << 6)) != 0;
        let dim: i32 = 128 << ((cnt >> 14) & 3);
        let tiles_per_row = (dim >> 3) as usize;

        let char_base = (((cnt >> 2) & 3) as usize) * 0x4000;
        let screen_base = (((cnt >> 8) & 0x1F) as usize) * 0x800;

        let mut cx = if mosaic_en {
            aff.mosaic_ref_x
        } else {
            aff.ref_x
        };
        let mut cy = if mosaic_en {
            aff.mosaic_ref_y
        } else {
            aff.ref_y
        };
        let pa = i32::from(aff.pa);
        let pc = i32::from(aff.pc);

        for x in 0..SCREEN_W {
            let mut tx = cx >> 8;
            let mut ty = cy >> 8;
            cx = cx.wrapping_add(pa);
            cy = cy.wrapping_add(pc);

            if wrap {
                tx &= dim - 1;
                ty &= dim - 1;
            } else if tx < 0 || ty < 0 || tx >= dim || ty >= dim {
                continue;
            }

            let map_addr =
                (screen_base + ((ty as usize) >> 3) * tiles_per_row + ((tx as usize) >> 3))
                    & 0xFFFF;
            let tile_idx = self.vram[map_addr] as usize;
            let tile_addr =
                char_base + tile_idx * 64 + ((ty as usize) & 7) * 8 + ((tx as usize) & 7);
            if tile_addr >= 0x10000 {
                continue;
            }
            let cidx = self.vram[tile_addr] as usize;
            if cidx == 0 {
                continue;
            }
            out_col[x] = self.read_palette_u16((cidx * 2) as u32) & 0x7FFF;
            out_opaque[x] = true;
        }
    }

    fn render_bg_mode3(&self, out_col: &mut [u16; SCREEN_W], out_opaque: &mut [bool; SCREEN_W]) {
        let aff = &self.regs.affine[0];
        let mosaic_en = (self.regs.bgcnt[2] & (1 << 6)) != 0;
        let mut cx = if mosaic_en {
            aff.mosaic_ref_x
        } else {
            aff.ref_x
        };
        let mut cy = if mosaic_en {
            aff.mosaic_ref_y
        } else {
            aff.ref_y
        };
        let pa = i32::from(aff.pa);
        let pc = i32::from(aff.pc);

        for x in 0..SCREEN_W {
            let tx = cx >> 8;
            let ty = cy >> 8;
            cx = cx.wrapping_add(pa);
            cy = cy.wrapping_add(pc);
            if !(0..240).contains(&tx) || !(0..160).contains(&ty) {
                continue;
            }
            let off = ((ty as usize) * 240 + (tx as usize)) * 2;
            let c = u16::from_le_bytes([self.vram[off], self.vram[off + 1]]) & 0x7FFF;
            out_col[x] = c;
            out_opaque[x] = true;
        }
    }

    fn render_bg_mode4(&self, out_col: &mut [u16; SCREEN_W], out_opaque: &mut [bool; SCREEN_W]) {
        let aff = &self.regs.affine[0];
        let mosaic_en = (self.regs.bgcnt[2] & (1 << 6)) != 0;
        let frame_base: usize = if (self.regs.dispcnt & (1 << 4)) != 0 {
            0xA000
        } else {
            0x0000
        };
        let mut cx = if mosaic_en {
            aff.mosaic_ref_x
        } else {
            aff.ref_x
        };
        let mut cy = if mosaic_en {
            aff.mosaic_ref_y
        } else {
            aff.ref_y
        };
        let pa = i32::from(aff.pa);
        let pc = i32::from(aff.pc);

        for x in 0..SCREEN_W {
            let tx = cx >> 8;
            let ty = cy >> 8;
            cx = cx.wrapping_add(pa);
            cy = cy.wrapping_add(pc);
            if !(0..240).contains(&tx) || !(0..160).contains(&ty) {
                continue;
            }
            let idx = self.vram[frame_base + (ty as usize) * 240 + (tx as usize)] as usize;
            if idx == 0 {
                continue;
            }
            out_col[x] = self.read_palette_u16((idx * 2) as u32) & 0x7FFF;
            out_opaque[x] = true;
        }
    }

    fn render_bg_mode5(&self, out_col: &mut [u16; SCREEN_W], out_opaque: &mut [bool; SCREEN_W]) {
        let aff = &self.regs.affine[0];
        let mosaic_en = (self.regs.bgcnt[2] & (1 << 6)) != 0;
        let frame_base: usize = if (self.regs.dispcnt & (1 << 4)) != 0 {
            0xA000
        } else {
            0x0000
        };
        let mut cx = if mosaic_en {
            aff.mosaic_ref_x
        } else {
            aff.ref_x
        };
        let mut cy = if mosaic_en {
            aff.mosaic_ref_y
        } else {
            aff.ref_y
        };
        let pa = i32::from(aff.pa);
        let pc = i32::from(aff.pc);

        for x in 0..SCREEN_W {
            let tx = cx >> 8;
            let ty = cy >> 8;
            cx = cx.wrapping_add(pa);
            cy = cy.wrapping_add(pc);
            if !(0..160).contains(&tx) || !(0..128).contains(&ty) {
                continue;
            }
            let off = frame_base + ((ty as usize) * 160 + (tx as usize)) * 2;
            let c = u16::from_le_bytes([self.vram[off], self.vram[off + 1]]) & 0x7FFF;
            out_col[x] = c;
            out_opaque[x] = true;
        }
    }

    fn render_sprites_scanline(
        &self,
        y: u16,
        out_col: &mut [u16; SCREEN_W],
        out_prio: &mut [u8; SCREEN_W],
        out_semi: &mut [bool; SCREEN_W],
        out_present: &mut [bool; SCREEN_W],
        out_win: &mut [bool; SCREEN_W],
    ) {
        let tile_1d = (self.regs.dispcnt & (1 << 6)) != 0;
        let bitmap_mode = self.is_bitmap_mode();
        let obj_h_mos = (((self.regs.mosaic >> 8) & 0xF) + 1) as usize;
        let obj_v_mos = (((self.regs.mosaic >> 12) & 0xF) + 1) as i32;
        let mut obj_mosaic_flag = [false; SCREEN_W];

        let y_i32 = i32::from(y);

        for idx in 0..128usize {
            let base = (idx * 8) as u32;
            let attr0 = self.read_oam_u16(base);
            let rot_scale = (attr0 & (1 << 8)) != 0;
            let double_or_disable = (attr0 & (1 << 9)) != 0;
            if !rot_scale && double_or_disable {
                continue;
            }

            let obj_mode = (attr0 >> 10) & 3;
            if obj_mode == 3 {
                continue; // Prohibited mode on GBA
            }
            let mosaic = (attr0 & (1 << 12)) != 0;
            let is_8bpp = (attr0 & (1 << 13)) != 0;
            let shape = (attr0 >> 14) & 3;

            let attr1 = self.read_oam_u16(base + 2);
            let size = (attr1 >> 14) & 3;
            let (spr_w, spr_h) = sprite_dimensions(shape, size);
            if spr_w == 0 {
                continue;
            }
            let (bound_w, bound_h) = if rot_scale && double_or_disable {
                (spr_w * 2, spr_h * 2)
            } else {
                (spr_w, spr_h)
            };

            let mut spr_y = i32::from(attr0 & 0xFF);
            if spr_y >= 160 {
                spr_y -= 256;
            }
            let eff_y = if mosaic && obj_v_mos > 1 {
                y_i32 - (y_i32 % obj_v_mos)
            } else {
                y_i32
            };
            let local_y = eff_y - spr_y;
            if local_y < 0 || local_y >= bound_h {
                continue;
            }

            let mut spr_x = i32::from(attr1 & 0x1FF);
            if spr_x >= 256 {
                spr_x -= 512;
            }

            let attr2 = self.read_oam_u16(base + 4);
            let tile_num = (attr2 & 0x03FF) as usize;
            if bitmap_mode && tile_num < 512 {
                continue; // Bitmap modes reserve 0x10000..0x13FFF for BG
            }
            let prio = ((attr2 >> 10) & 3) as u8;
            let pal_num = ((attr2 >> 12) & 0x0F) as usize;

            let (pa, pb, pc, pd) = if rot_scale {
                let param_idx = ((attr1 >> 9) & 0x1F) as u32;
                let pbase = param_idx * 32;
                (
                    i32::from(self.read_oam_u16(pbase + 6) as i16),
                    i32::from(self.read_oam_u16(pbase + 14) as i16),
                    i32::from(self.read_oam_u16(pbase + 22) as i16),
                    i32::from(self.read_oam_u16(pbase + 30) as i16),
                )
            } else {
                (0x100, 0, 0, 0x100)
            };

            let hflip = !rot_scale && (attr1 & (1 << 12)) != 0;
            let vflip = !rot_scale && (attr1 & (1 << 13)) != 0;
            let half_bw = bound_w / 2;
            let half_bh = bound_h / 2;
            let half_sw = spr_w / 2;
            let half_sh = spr_h / 2;

            for lx in 0..bound_w {
                let sx = spr_x + lx;
                if sx < 0 || sx >= SCREEN_W as i32 {
                    continue;
                }
                let ux = sx as usize;

                if obj_mode != 2 && out_present[ux] && prio >= out_prio[ux] {
                    continue;
                }

                let (tex_x, tex_y) = if rot_scale {
                    let dx = lx - half_bw;
                    let dy = local_y - half_bh;
                    let rx = ((pa * dx + pb * dy) >> 8) + half_sw;
                    let ry = ((pc * dx + pd * dy) >> 8) + half_sh;
                    if rx < 0 || ry < 0 || rx >= spr_w || ry >= spr_h {
                        continue;
                    }
                    (rx as usize, ry as usize)
                } else {
                    let rx = if hflip {
                        (spr_w - 1 - lx) as usize
                    } else {
                        lx as usize
                    };
                    let ry = if vflip {
                        (spr_h - 1 - local_y) as usize
                    } else {
                        local_y as usize
                    };
                    (rx, ry)
                };

                let tx = tex_x >> 3;
                let ty = tex_y >> 3;
                let fx = tex_x & 7;
                let fy = tex_y & 7;

                let color = if !is_8bpp {
                    let tile_idx = if tile_1d {
                        tile_num + ty * ((spr_w as usize) >> 3) + tx
                    } else {
                        (tile_num & !0x1F) + ty * 32 + ((tile_num + tx) & 0x1F)
                    };
                    let vram_off = 0x10000 + ((tile_idx * 32 + fy * 4 + (fx >> 1)) & 0x7FFF);
                    let byte = self.vram[vram_off];
                    let cidx = if (fx & 1) != 0 {
                        (byte >> 4) as usize
                    } else {
                        (byte & 0x0F) as usize
                    };
                    if cidx == 0 {
                        continue;
                    }
                    self.read_palette_u16((0x200 + (pal_num * 16 + cidx) * 2) as u32) & 0x7FFF
                } else {
                    let tile_idx = if tile_1d {
                        tile_num + (ty * ((spr_w as usize) >> 3) + tx) * 2
                    } else {
                        (tile_num & !0x1F) + ty * 32 + (((tile_num & !1) + tx * 2) & 0x1F)
                    };
                    let vram_off = 0x10000 + ((tile_idx * 32 + fy * 8 + fx) & 0x7FFF);
                    let cidx = self.vram[vram_off] as usize;
                    if cidx == 0 {
                        continue;
                    }
                    self.read_palette_u16((0x200 + cidx * 2) as u32) & 0x7FFF
                };

                if obj_mode == 2 {
                    out_win[ux] = true;
                } else {
                    out_col[ux] = color;
                    out_prio[ux] = prio;
                    out_semi[ux] = obj_mode == 1;
                    out_present[ux] = true;
                    obj_mosaic_flag[ux] = mosaic;
                }
            }
        }

        // Apply horizontal OBJ mosaic for pixels belonging to mosaic-flagged sprites.
        if obj_h_mos > 1 {
            let mut x = 0usize;
            while x < SCREEN_W {
                if obj_mosaic_flag[x] {
                    let hold_col = out_col[x];
                    let hold_prio = out_prio[x];
                    let hold_semi = out_semi[x];
                    let hold_pres = out_present[x];
                    let end = (x + obj_h_mos).min(SCREEN_W);
                    for k in x + 1..end {
                        if obj_mosaic_flag[k] {
                            out_col[k] = hold_col;
                            out_prio[k] = hold_prio;
                            out_semi[k] = hold_semi;
                            out_present[k] = hold_pres;
                        }
                    }
                    x = end;
                } else {
                    x += 1;
                }
            }
        }
    }

    /// Renders a 128×128 RGBA8888 4bpp tile atlas from BG VRAM (`0x0600_0000`) for `DebugInspector`.
    pub fn render_tile_atlas_rgba(&self) -> Vec<u8> {
        let mut out = vec![0u8; 128 * 128 * 4];
        for ty in 0..16usize {
            for tx in 0..16usize {
                let tile = ty * 16 + tx;
                for py in 0..8usize {
                    for px in 0..8usize {
                        let byte = self.vram[tile * 32 + py * 4 + (px >> 1)];
                        let idx = if (px & 1) != 0 {
                            (byte >> 4) as usize
                        } else {
                            (byte & 0x0F) as usize
                        };
                        let c = self.read_palette_u16((idx * 2) as u32);
                        let rgba = rgb555_to_rgba8888(c, false);
                        let off = ((ty * 8 + py) * 128 + (tx * 8 + px)) * 4;
                        out[off..off + 4].copy_from_slice(&rgba);
                    }
                }
            }
        }
        out
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum BgKind {
    Disabled,
    Text,
    Affine,
    Mode3Bitmap,
    Mode4Bitmap,
    Mode5Bitmap,
}

#[inline]
const fn sign_extend_28(v: i32) -> i32 {
    (v << 4) >> 4
}

#[inline]
const fn in_window_range(coord: u16, bounds: u16) -> bool {
    let start = (bounds >> 8) & 0xFF;
    let end = bounds & 0xFF;
    if start == end {
        false
    } else if start < end {
        coord >= start && coord < end
    } else {
        coord >= start || coord < end
    }
}

#[inline]
const fn sprite_dimensions(shape: u16, size: u16) -> (i32, i32) {
    match (shape, size) {
        (0, 0) => (8, 8),
        (0, 1) => (16, 16),
        (0, 2) => (32, 32),
        (0, 3) => (64, 64),
        (1, 0) => (16, 8),
        (1, 1) => (32, 8),
        (1, 2) => (32, 16),
        (1, 3) => (64, 32),
        (2, 0) => (8, 16),
        (2, 1) => (8, 32),
        (2, 2) => (16, 32),
        (2, 3) => (32, 64),
        _ => (0, 0),
    }
}

#[inline]
const fn blend_alpha_555(c1: u16, c2: u16, eva: u16, evb: u16) -> u16 {
    let r1 = c1 & 0x1F;
    let g1 = (c1 >> 5) & 0x1F;
    let b1 = (c1 >> 10) & 0x1F;
    let r2 = c2 & 0x1F;
    let g2 = (c2 >> 5) & 0x1F;
    let b2 = (c2 >> 10) & 0x1F;
    let r = (r1 * eva + r2 * evb) >> 4;
    let g = (g1 * eva + g2 * evb) >> 4;
    let b = (b1 * eva + b2 * evb) >> 4;
    let rc = if r > 31 { 31 } else { r };
    let gc = if g > 31 { 31 } else { g };
    let bc = if b > 31 { 31 } else { b };
    rc | (gc << 5) | (bc << 10)
}

#[inline]
const fn blend_bright_inc_555(c: u16, evy: u16) -> u16 {
    let r = c & 0x1F;
    let g = (c >> 5) & 0x1F;
    let b = (c >> 10) & 0x1F;
    let rn = r + (((31 - r) * evy) >> 4);
    let gn = g + (((31 - g) * evy) >> 4);
    let bn = b + (((31 - b) * evy) >> 4);
    rn | (gn << 5) | (bn << 10)
}

#[inline]
const fn blend_bright_dec_555(c: u16, evy: u16) -> u16 {
    let r = c & 0x1F;
    let g = (c >> 5) & 0x1F;
    let b = (c >> 10) & 0x1F;
    let rn = r.saturating_sub((r * evy) >> 4);
    let gn = g.saturating_sub((g * evy) >> 4);
    let bn = b.saturating_sub((b * evy) >> 4);
    rn | (gn << 5) | (bn << 10)
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn insert_pixel(
    x: usize,
    color: u16,
    id: u8,
    prio: u8,
    semi: bool,
    top_col: &mut [u16; SCREEN_W],
    top_id: &mut [u8; SCREEN_W],
    top_prio: &mut [u8; SCREEN_W],
    top_semi: &mut [bool; SCREEN_W],
    bot_col: &mut [u16; SCREEN_W],
    bot_id: &mut [u8; SCREEN_W],
    bot_prio: &mut [u8; SCREEN_W],
) {
    // Lower priority wins; on tie: OBJ < BG0 < BG1 < BG2 < BG3 < BACKDROP.
    let beats = |new_p: u8, new_id: u8, cur_p: u8, cur_id: u8| -> bool {
        if new_p != cur_p {
            new_p < cur_p
        } else if new_id == layer_id::OBJ {
            cur_id != layer_id::OBJ
        } else if cur_id == layer_id::OBJ {
            false
        } else {
            new_id < cur_id
        }
    };

    if beats(prio, id, top_prio[x], top_id[x]) {
        bot_col[x] = top_col[x];
        bot_id[x] = top_id[x];
        bot_prio[x] = top_prio[x];
        top_col[x] = color;
        top_id[x] = id;
        top_prio[x] = prio;
        top_semi[x] = semi;
    } else if beats(prio, id, bot_prio[x], bot_id[x]) {
        bot_col[x] = color;
        bot_id[x] = id;
        bot_prio[x] = prio;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mode3_mode4_mode5_and_lcd_color_correction() {
        let mut ppu = GbaPpu::new();
        // Mode 3: pure red at (10, 5)
        ppu.write_io16(0x00, 0x0403); // Mode 3 | BG2
        ppu.write_vram_u16(((5 * 240 + 10) * 2) as u32, 0x001F);
        ppu.reload_affine_refs();
        for y in 0..6u16 {
            ppu.render_scanline(y, true, false);
        }
        let off = (5 * 240 + 10) * 4;
        assert_eq!(&ppu.framebuffer()[off..off + 4], &[255, 0, 0, 255]);

        // With reflective LCD color correction enabled, pure red is gamut-mapped (non-zero G/B)
        ppu.reload_affine_refs();
        for y in 0..6u16 {
            ppu.render_scanline(y, true, true);
        }
        let corr = &ppu.framebuffer()[off..off + 4];
        assert!(corr[0] > 180 && corr[1] > 0 && corr[2] > 0 && corr[3] == 255);

        // Mode 4 double-buffered page 1 (`0xA000`)
        ppu.write_palette_u16(2, 0x03E0); // index 1 = green
        ppu.write_vram_u16(0xA000, 0x0101); // pixels (0,0) & (1,0) = index 1
        ppu.write_io16(0x00, 0x0414); // Mode 4 | Page 1 | BG2
        ppu.reload_affine_refs();
        ppu.render_scanline(0, true, false);
        assert_eq!(&ppu.framebuffer()[0..4], &[0, 255, 0, 255]);

        // Mode 5 (`160x128`) page 1 (`0xA000`)
        ppu.write_vram_u16(0xA000, 0x7C00); // pure blue at (0,0)
        ppu.write_io16(0x00, 0x0415); // Mode 5 | Page 1 | BG2
        ppu.reload_affine_refs();
        ppu.render_scanline(0, true, false);
        assert_eq!(&ppu.framebuffer()[0..4], &[0, 0, 255, 255]);
    }

    #[test]
    fn vram_oam_8bit_write_quirks() {
        let mut ppu = GbaPpu::new();
        ppu.write_io16(0x00, 0x0000); // Mode 0
        ppu.write_palette_u8(0, 0xAB);
        assert_eq!(ppu.read_palette_u16(0), 0xABAB);
        ppu.write_vram_u8(0x0000, 0xCD);
        assert_eq!(ppu.read_vram_u16(0x0000), 0xCDCD);
        ppu.write_vram_u8(0x10000, 0xEF); // OBJ VRAM ignores 8-bit writes
        assert_eq!(ppu.read_vram_u16(0x10000), 0x0000);
        ppu.write_oam_u8(0x0000, 0x99); // OAM ignores 8-bit writes
        assert_eq!(ppu.read_oam_u16(0x0000), 0x0000);
    }
}
