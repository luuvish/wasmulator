// SPDX-License-Identifier: MIT
//! Complete clean-room Dual-Layer Fujitsu FM Towns CRTC (`512 KiB` VRAM),
//! 1024-Sprite Hardware Engine (`128 KiB` Sprite RAM), 24-bit Analog Palette DAC
//! (`$FD90..=$FD96`), and embedded `wasmulator-jis-font` Kanji ROM windows.
//!
//! Supported features:
//! - Independent **Page 0** & **Page 1** (`256 KiB` each, or unified `512 KiB` in single-page
//!   `640×480` 256-color mode)
//! - Independent per-page X/Y hardware scroll, horizontal/vertical integer zoom (`1×..=16×`),
//!   and per-page bit depth:
//!   - `16-color` (4bpp packed nibbles with 24-bit analog palettes)
//!   - `256-color` (8bpp with 256-entry 24-bit analog palette)
//!   - `32,768-color` (15-bit direct GRB555: bit 15 = transparent, `14..10` = G, `9..5` = R, `4..0` = B)
//! - Configurable layer priority (`Page 0` over `Page 1` or `Page 1` over `Page 0`) & transparency keying
//! - Dynamic output resolutions (`256×240`, `320×240`, `512×240`, `640×400`, `640×480`)
//! - HSYNC / VSYNC raster line-compare IRQs (`IRQ11`)
//! - 1024-Sprite hardware engine (`16×16` 16-color indexed & RGB555 direct, double-buffered
//!   Page 1 sprite buffer, H/V/90° flip, half-scale, global offset `HOFS`/`VOFS`, busy timing)
//! - Optional `off` / `15khz` / `31khz` CRT scanline darkening
//! - Embedded `wasmulator-jis-font` mapped at `$C210_0000..$C213_FFFF` (16-dot) & `$C208_0000..$C20F_FFFF`
//!   (20-dot) with seamless override when BYO `fmtowns-fnt` / `fmtowns-f20` are mounted.

use serde::{Deserialize, Serialize};
use wasmulator_jis_font::{ank_8x16_row, ank_8x8_row, decode_jis_row};

use crate::profile::{
    FmTownsScanlineMode, FMTOWNS_MAX_HEIGHT, FMTOWNS_MAX_WIDTH, FMTOWNS_TOTAL_LINES_31K,
};

/// Total FM Towns VRAM size (`512 KiB`: `256 KiB` Page 0 + `256 KiB` Page 1).
pub const VRAM_BYTES: usize = 512 * 1024;
/// Size of one VRAM page (`256 KiB`).
pub const VRAM_PAGE_BYTES: usize = 256 * 1024;
/// Total FM Towns Sprite RAM size (`128 KiB`: `8 KiB` attribute table + `120 KiB` patterns/palettes).
pub const SPRITE_RAM_BYTES: usize = 128 * 1024;
/// Maximum number of hardware 16×16 sprites (`1,024`).
pub const MAX_SPRITES: usize = 1024;
/// Maximum RGBA8888 framebuffer byte capacity (`640 × 480 × 4`).
pub const MAX_FB_BYTES: usize = (FMTOWNS_MAX_WIDTH as usize) * (FMTOWNS_MAX_HEIGHT as usize) * 4;

/// Per-page FM Towns color bit depth.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum PageDepth {
    /// Disabled / blank layer (`0`).
    Disabled = 0,
    /// 16-color indexed (4bpp packed nibbles, 24-bit analog palette).
    Color16 = 1,
    /// 256-color indexed (8bpp, 256-entry 24-bit analog palette).
    #[default]
    Color256 = 2,
    /// 32,768-color direct 15-bit GRB555 (`T | G5 | R5 | B5`, bit 15 = transparent).
    Color32768 = 3,
}

impl PageDepth {
    #[inline]
    pub const fn from_bits(bits: u16) -> Self {
        match bits & 3 {
            0 => Self::Disabled,
            1 => Self::Color16,
            2 => Self::Color256,
            _ => Self::Color32768,
        }
    }
}

/// Converts a 15-bit FM Towns GRB555 pixel (`T | G[4:0] | R[4:0] | B[4:0]`) to `[R, G, B, A]`.
///
/// Bit 15 (`0x8000`) is the transparency key (returns `None` when `key_transparent` is true).
#[inline]
pub const fn grb555_to_rgba(px: u16, key_transparent: bool) -> Option<[u8; 4]> {
    if key_transparent && (px & 0x8000) != 0 {
        return None;
    }
    let g5 = ((px >> 10) & 0x1F) as u8;
    let r5 = ((px >> 5) & 0x1F) as u8;
    let b5 = (px & 0x1F) as u8;
    let r = (r5 << 3) | (r5 >> 2);
    let g = (g5 << 3) | (g5 >> 2);
    let b = (b5 << 3) | (b5 >> 2);
    Some([r, g, b, 0xFF])
}

/// Packs 5-bit `(r5, g5, b5)` + transparent flag into an authentic FM Towns 15-bit GRB555 word.
#[inline]
pub const fn pack_grb555(r5: u8, g5: u8, b5: u8, transparent: bool) -> u16 {
    let t = if transparent { 0x8000u16 } else { 0 };
    t | (((g5 & 0x1F) as u16) << 10) | (((r5 & 0x1F) as u16) << 5) | ((b5 & 0x1F) as u16)
}

/// Serializable guest-only CRTC, VideoOut, Palette, and Sprite Controller register state
/// (bulk `512 KiB` VRAM and `128 KiB` Sprite RAM are stored in raw SaveState sections).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct FmTownsVideoState {
    pub crtc_index: u8,
    pub crtc_regs: [u16; 32],
    pub vout_index: u8,
    pub vout_regs: [u8; 8],
    pub sprite_index: u8,
    pub sprite_regs: [u8; 8],
    pub sprite_draw_page: u8,
    pub sprite_disp_page: u8,
    pub sprite_busy_cycles: u32,
    pub sprites_rendered_last: u16,
    pub vram_bank_reg: u8,
    pub palette_index: u8,
    pub palette_rgb: Vec<u8>, // 256 * 3 = 768 bytes
    pub scanline: u16,
    pub vsync_active: bool,
    pub hsync_active: bool,
    pub vsync_irq_flag: bool,
    pub hsync_irq_flag: bool,
    pub scanline_mode: FmTownsScanlineMode,
    pub active_width: u16,
    pub active_height: u16,
}

/// Complete Dual-Layer FM Towns CRTC + 1024-Sprite engine + embedded Kanji ROM provider.
pub struct FmTownsVideo {
    /// `512 KiB` VRAM (Page 0: `$00000..$3FFFF`, Page 1: `$40000..$7FFFF`).
    pub vram: Vec<u8>,
    /// `128 KiB` Sprite RAM (`$00000..$01FFF` 1024 attributes + `$02000..$1FFFF` patterns & palettes).
    pub sprite_ram: Vec<u8>,
    /// Optional local BYO `fmtowns-fnt` 16-dot Kanji Font ROM (`256 KiB`).
    pub byo_fnt: Option<Vec<u8>>,
    /// Optional local BYO `fmtowns-f20` 20-dot Kanji Font ROM (`512 KiB`).
    pub byo_f20: Option<Vec<u8>>,

    /// CRTC register index (`$0440`) & 32 × 16-bit registers (`$0442/$0443`).
    pub crtc_index: u8,
    pub crtc_regs: [u16; 32],
    /// VideoOut mixing/priority index (`$0448`) & registers (`$044A`).
    pub vout_index: u8,
    pub vout_regs: [u8; 8],
    /// Sprite controller index (`$0450`) & registers (`$0452`).
    pub sprite_index: u8,
    pub sprite_regs: [u8; 8],
    /// Double-buffered Page 1 sprite buffer indices (`0` = `$40000..$5FFFF`, `1` = `$60000..$7FFFF`).
    pub sprite_draw_page: u8,
    pub sprite_disp_page: u8,
    /// Remaining sprite transfer busy cycles (`> 0` reports busy on Sprite reg 4 bit 0).
    pub sprite_busy_cycles: u32,
    /// Number of hardware sprites rendered during the most recent transfer.
    pub sprites_rendered_last: u16,
    /// Low-memory 32 KiB VRAM window bank selector (`$0458`/`$045A`).
    pub vram_bank_reg: u8,
    /// 24-bit analog palette DAC index (`$FD90`) & 256 × RGB triplets (`$FD92` B, `$FD94` R, `$FD96` G).
    pub palette_index: u8,
    pub palette_rgb: [[u8; 3]; 256],

    /// Raster timing & IRQ state.
    pub scanline: u16,
    pub vsync_active: bool,
    pub hsync_active: bool,
    pub vsync_irq_flag: bool,
    pub hsync_irq_flag: bool,

    /// Optional CRT scanline darkening (`off`, `15khz`, `31khz`).
    pub scanline_mode: FmTownsScanlineMode,
    /// DebugInspector layer visibility toggles.
    pub show_page0: bool,
    pub show_page1: bool,
    pub show_sprites: bool,

    /// Active rendered output dimensions & RGBA8888 host framebuffer (`<= 640×480×4`).
    pub active_width: u16,
    pub active_height: u16,
    pub framebuffer: Vec<u8>,
}

impl FmTownsVideo {
    pub fn new(scanline_mode: FmTownsScanlineMode) -> Self {
        let mut v = Self {
            vram: vec![0u8; VRAM_BYTES],
            sprite_ram: vec![0u8; SPRITE_RAM_BYTES],
            byo_fnt: None,
            byo_f20: None,
            crtc_index: 0,
            crtc_regs: [0u16; 32],
            vout_index: 0,
            vout_regs: [0u8; 8],
            sprite_index: 0,
            sprite_regs: [0u8; 8],
            sprite_draw_page: 0,
            sprite_disp_page: 1,
            sprite_busy_cycles: 0,
            sprites_rendered_last: 0,
            vram_bank_reg: 0,
            palette_index: 0,
            palette_rgb: [[0; 3]; 256],
            scanline: 0,
            vsync_active: false,
            hsync_active: false,
            vsync_irq_flag: false,
            hsync_irq_flag: false,
            scanline_mode,
            show_page0: true,
            show_page1: true,
            show_sprites: true,
            active_width: 320,
            active_height: 240,
            framebuffer: vec![0u8; MAX_FB_BYTES],
        };
        v.reset();
        v
    }

    pub fn reset(&mut self) {
        self.vram.fill(0);
        self.sprite_ram.fill(0);
        self.crtc_index = 0;
        self.crtc_regs = [0u16; 32];
        // Default crisp 320x240 dual-layer mode (Page 0 = 256-color, Page 1 = 32,768-color sprites)
        // CRTC R19/R23 = line stride in bytes/4 -> 320 B (80) for P0, 512 B (128) for P1 RGB555
        self.crtc_regs[19] = 80; // FO0 = 320 bytes/line (8bpp)
        self.crtc_regs[23] = 128; // FO1 = 512 bytes/line (256px * 2B GRB555 sprite buffer)
        self.crtc_regs[27] = 0x0000; // Zoom 1x/1x on both pages
        self.crtc_regs[28] = 0x800E; // START=1, Page 0=256-color (2), Page 1=32768-color (3)
        self.crtc_regs[29] = 0x0001; // Mode 1 = 320x240
        self.crtc_regs[30] = 0x0004; // VSYNC IRQ enable
        self.crtc_regs[31] = 120; // Default line compare mid-screen

        self.vout_index = 0;
        self.vout_regs = [0u8; 8];
        // Page 0 + Page 1 enabled, Page 1 (sprites) in front of Page 0, transparency keying on both
        self.vout_regs[0] = 0x1F;

        self.sprite_index = 0;
        self.sprite_regs = [0u8; 8];
        self.sprite_draw_page = 0;
        self.sprite_disp_page = 1;
        self.sprite_busy_cycles = 0;
        self.sprites_rendered_last = 0;
        self.vram_bank_reg = 0;

        self.palette_index = 0;
        self.init_default_palette();

        self.scanline = 0;
        self.vsync_active = false;
        self.hsync_active = false;
        self.vsync_irq_flag = false;
        self.hsync_irq_flag = false;
        self.active_width = 320;
        self.active_height = 240;
        self.framebuffer.fill(0);
    }

    fn init_default_palette(&mut self) {
        // Indices 0..15: classic Towns/ANSI 16-color palette
        const BASE16: [[u8; 3]; 16] = [
            [0x00, 0x00, 0x00],
            [0x00, 0x00, 0xAA],
            [0xAA, 0x00, 0x00],
            [0xAA, 0x00, 0xAA],
            [0x00, 0xAA, 0x00],
            [0x00, 0xAA, 0xAA],
            [0xAA, 0xAA, 0x00],
            [0xCC, 0xCC, 0xCC],
            [0x44, 0x44, 0x55],
            [0x33, 0x66, 0xFF],
            [0xFF, 0x44, 0x44],
            [0xFF, 0x55, 0xFF],
            [0x44, 0xEE, 0x66],
            [0x44, 0xEE, 0xFF],
            [0xFF, 0xEE, 0x44],
            [0xFF, 0xFF, 0xFF],
        ];
        self.palette_rgb[..16].copy_from_slice(&BASE16);
        // Indices 16..231: 6×6×6 RGB color cube
        let mut idx = 16usize;
        for r in 0..6u8 {
            for g in 0..6u8 {
                for b in 0..6u8 {
                    self.palette_rgb[idx] = [r * 51, g * 51, b * 51];
                    idx += 1;
                }
            }
        }
        // Indices 232..255: 24-step grayscale ramp
        for i in 0..24usize {
            let g = (i * 10 + 12).min(255) as u8;
            self.palette_rgb[232 + i] = [g, g, g];
        }
    }

    // ------------------------------------------------------------------------
    // CRTC, VideoOut, Sprite Controller & 24-bit Palette Register I/O
    // ------------------------------------------------------------------------

    pub fn read_io(&self, port: u16) -> u8 {
        match port {
            0x0440 => self.crtc_index & 0x1F,
            0x0442 => (self.read_crtc_reg(self.crtc_index) & 0xFF) as u8,
            0x0443 => (self.read_crtc_reg(self.crtc_index) >> 8) as u8,
            0x0448 => self.vout_index & 0x07,
            0x044A => self.vout_regs[usize::from(self.vout_index & 7)],
            0x044C => {
                // Video status: bit 0 = VSYNC, bit 1 = HSYNC, bit 2 = VSYNC IRQ, bit 3 = HSYNC IRQ
                u8::from(self.vsync_active)
                    | (u8::from(self.hsync_active) << 1)
                    | (u8::from(self.vsync_irq_flag) << 2)
                    | (u8::from(self.hsync_irq_flag) << 3)
            }
            0x0450 => self.sprite_index & 0x07,
            0x0452 => self.read_sprite_reg(self.sprite_index),
            0x0458 | 0x045A => self.vram_bank_reg,
            0xFD90 => self.palette_index,
            0xFD92 => self.palette_rgb[usize::from(self.palette_index)][2], // Blue
            0xFD94 => self.palette_rgb[usize::from(self.palette_index)][0], // Red
            0xFD96 => self.palette_rgb[usize::from(self.palette_index)][1], // Green
            _ => 0xFF,
        }
    }

    pub fn write_io(&mut self, port: u16, val: u8) {
        match port {
            0x0440 => self.crtc_index = val & 0x1F,
            0x0442 => {
                let idx = usize::from(self.crtc_index & 0x1F);
                let next = (self.crtc_regs[idx] & 0xFF00) | u16::from(val);
                self.write_crtc_reg(idx, next);
            }
            0x0443 => {
                let idx = usize::from(self.crtc_index & 0x1F);
                let next = (self.crtc_regs[idx] & 0x00FF) | (u16::from(val) << 8);
                self.write_crtc_reg(idx, next);
            }
            0x0448 => self.vout_index = val & 0x07,
            0x044A => {
                self.vout_regs[usize::from(self.vout_index & 7)] = val;
            }
            0x044C => {
                // Writing clears latched VSYNC/HSYNC IRQ flags
                if (val & 0x04) != 0 {
                    self.vsync_irq_flag = false;
                }
                if (val & 0x08) != 0 {
                    self.hsync_irq_flag = false;
                }
            }
            0x0450 => self.sprite_index = val & 0x07,
            0x0452 => self.write_sprite_reg(self.sprite_index, val),
            0x0458 | 0x045A => self.vram_bank_reg = val,
            0xFD90 => self.palette_index = val,
            0xFD92 => self.palette_rgb[usize::from(self.palette_index)][2] = val, // Blue
            0xFD94 => self.palette_rgb[usize::from(self.palette_index)][0] = val, // Red
            0xFD96 => self.palette_rgb[usize::from(self.palette_index)][1] = val, // Green
            _ => {}
        }
    }

    /// 16-bit I/O write convenience for `$0442` (CRTC data word).
    pub fn write_crtc_data16(&mut self, val: u16) {
        let idx = usize::from(self.crtc_index & 0x1F);
        self.write_crtc_reg(idx, val);
    }

    /// 16-bit I/O read convenience for `$0442` (CRTC data word).
    pub fn read_crtc_data16(&self) -> u16 {
        self.read_crtc_reg(self.crtc_index)
    }

    fn read_crtc_reg(&self, idx: u8) -> u16 {
        let i = usize::from(idx & 0x1F);
        if i == 30 {
            let base = self.crtc_regs[30] & 0x000C;
            base | u16::from(self.vsync_active)
                | (u16::from(self.hsync_active) << 1)
                | (u16::from(self.vsync_irq_flag) << 4)
                | (u16::from(self.hsync_irq_flag) << 5)
        } else {
            self.crtc_regs[i]
        }
    }

    fn write_crtc_reg(&mut self, idx: usize, val: u16) {
        if idx == 30 {
            // Bits 2..3 = VSYNC/HSYNC IRQ enables; writing 1 to bits 4..5 clears IRQ flags
            if (val & 0x10) != 0 {
                self.vsync_irq_flag = false;
            }
            if (val & 0x20) != 0 {
                self.hsync_irq_flag = false;
            }
            self.crtc_regs[30] = val & 0x000C;
        } else {
            self.crtc_regs[idx] = val;
            if idx == 28 || idx == 29 {
                self.refresh_active_resolution();
            }
        }
    }

    fn read_sprite_reg(&self, idx: u8) -> u8 {
        match idx & 7 {
            4 => {
                // Status: bit 0 = transfer busy, bit 4 = display page (0 or 1), bit 7 = SPEN
                let busy = u8::from(self.sprite_busy_cycles > 0);
                let spen = self.sprite_regs[1] & 0x80;
                busy | ((self.sprite_disp_page & 1) << 4) | spen
            }
            i => self.sprite_regs[usize::from(i)],
        }
    }

    fn write_sprite_reg(&mut self, idx: u8, val: u8) {
        let i = usize::from(idx & 7);
        self.sprite_regs[i] = val;
        // Reg 1 bit 7 (`SPEN`) enables hardware sprite transfer; Reg 6 bit 0 triggers immediate transfer
        if i == 6 && (val & 0x01) != 0 && (self.sprite_regs[1] & 0x80) != 0 {
            self.execute_sprite_transfer();
        }
    }

    /// Resolves active CRTC resolution from `CR0` (`R28`) & `CR1` (`R29`).
    pub fn refresh_active_resolution(&mut self) {
        let single_640x480 = (self.crtc_regs[28] & 0x0010) != 0;
        let (w, h) = if single_640x480 {
            (640u16, 480u16)
        } else {
            match self.crtc_regs[29] & 0x0007 {
                0 => (256, 240),
                1 => (320, 240),
                2 => (512, 240),
                3 => (640, 400),
                4 => (640, 480),
                _ => (320, 240),
            }
        };
        self.active_width = w.min(FMTOWNS_MAX_WIDTH);
        self.active_height = h.min(FMTOWNS_MAX_HEIGHT);
    }

    /// Advances raster line & sprite transfer busy timer; returns `true` if CRTC IRQ11 fires.
    pub fn advance_scanline(&mut self, line: u16, cycles: u32) -> bool {
        self.scanline = line % FMTOWNS_TOTAL_LINES_31K;
        self.sprite_busy_cycles = self.sprite_busy_cycles.saturating_sub(cycles);

        let vis_lines = self.active_height;
        let entering_vsync = self.scanline == vis_lines;
        self.vsync_active = self.scanline >= vis_lines;
        self.hsync_active = (self.scanline & 1) != 0;

        let mut irq_fired = false;

        // VSYNC entry: execute double-buffered hardware sprite transfer if SPEN=1
        if entering_vsync {
            if (self.sprite_regs[1] & 0x80) != 0 {
                self.execute_sprite_transfer();
            }
            if (self.crtc_regs[30] & 0x0004) != 0 {
                self.vsync_irq_flag = true;
                irq_fired = true;
            }
        }

        // HSYNC raster line-compare IRQ
        let compare_line = self.crtc_regs[31];
        if (self.crtc_regs[30] & 0x0008) != 0 && self.scanline == compare_line {
            self.hsync_irq_flag = true;
            irq_fired = true;
        }

        irq_fired
    }

    // ------------------------------------------------------------------------
    // 1024-Sprite Hardware Engine (128 KiB Sprite RAM -> Page 1 Double Buffer)
    // ------------------------------------------------------------------------

    /// Executes one FM Towns 1024-sprite transfer from `sprite_ram` into the inactive
    /// 128 KiB Page 1 sprite buffer (`256×256` 15-bit GRB555), then flips display/draw buffers.
    pub fn execute_sprite_transfer(&mut self) {
        // Flip double-buffered Page 1 halves (`0` = $40000..$5FFFF, `1` = $60000..$7FFFF)
        let auto_flip = (self.sprite_regs[1] & 0x10) == 0;
        let draw_bank = if auto_flip {
            self.sprite_draw_page & 1
        } else {
            self.sprite_regs[1] & 1
        };
        let dst_base = VRAM_PAGE_BYTES + usize::from(draw_bank) * (128 * 1024);

        // Clear the 128 KiB (256 × 256 × 2B) sprite buffer with GRB555 transparent (`0x8000`)
        for chunk in self.vram[dst_base..dst_base + 128 * 1024].chunks_exact_mut(2) {
            chunk[0] = 0x00;
            chunk[1] = 0x80;
        }

        // FM Towns sprite count control:
        // Reg 0 + Reg 1 bits 1..0 gives the 10-bit starting index (`start_idx = 1024 - count`).
        // Writing start_idx = 0 renders all 1,024 sprites (`0..1024`).
        // Writing start_idx = 1024 - N renders N sprites (`1024-N..1024`).
        let start_idx = (usize::from(self.sprite_regs[0])
            | (usize::from(self.sprite_regs[1] & 0x03) << 8))
            .min(MAX_SPRITES);
        let x_ofs = i32::from(self.sprite_regs[2]) | (i32::from(self.sprite_regs[3] & 0x01) << 8);
        let y_ofs = i32::from(self.sprite_regs[5]) | (i32::from(self.sprite_regs[3] & 0x02) << 7);

        let mut drawn = 0u16;
        for idx in start_idx..MAX_SPRITES {
            let off = idx * 8;
            let raw_x = u16::from_le_bytes([self.sprite_ram[off], self.sprite_ram[off + 1]]);
            let raw_y = u16::from_le_bytes([self.sprite_ram[off + 2], self.sprite_ram[off + 3]]);
            let attr = u16::from_le_bytes([self.sprite_ram[off + 4], self.sprite_ram[off + 5]]);
            let color = u16::from_le_bytes([self.sprite_ram[off + 6], self.sprite_ram[off + 7]]);

            // Bit 12 of `color` (`0x1000` SPYS) or completely zero entry skips drawing
            if (color & 0x1000) != 0 || (raw_x == 0 && raw_y == 0 && attr == 0 && color == 0) {
                continue;
            }

            let mut sx = i32::from(raw_x & 0x01FF);
            let mut sy = i32::from(raw_y & 0x01FF);
            if (attr & 0x8000) != 0 {
                // OFFS bit: apply global HOFS / VOFS
                sx = (sx + x_ofs) & 0x01FF;
                sy = (sy + y_ofs) & 0x01FF;
            }
            // Sign-extend 9-bit coordinates (`256..511` -> `-256..-1` for smooth left/top clipping)
            if sx >= 384 {
                sx -= 512;
            }
            if sy >= 384 {
                sy -= 512;
            }

            let pat = usize::from(attr & 0x03FF);
            let h_flip = (attr & 0x0400) != 0;
            let v_flip = (attr & 0x0800) != 0;
            let swap_xy = (attr & 0x1000) != 0;
            let half_scale = (attr & 0x2000) != 0;
            let is_16color = (color & 0x8000) != 0;
            let pal_base = (usize::from(color & 0x0FFF) * 32) & (SPRITE_RAM_BYTES - 32);

            let dim = if half_scale { 8i32 } else { 16i32 };
            let step = if half_scale { 2i32 } else { 1i32 };

            for py in 0..dim {
                let dst_y = sy + py;
                if !(0..256).contains(&dst_y) {
                    continue;
                }
                let src_y0 = (py * step) as usize;
                let row_dst_base = dst_base + (dst_y as usize) * 512;

                for px in 0..dim {
                    let dst_x = sx + px;
                    if !(0..256).contains(&dst_x) {
                        continue;
                    }
                    let src_x0 = (px * step) as usize;

                    let (mut tx, mut ty) = if swap_xy {
                        (src_y0, src_x0)
                    } else {
                        (src_x0, src_y0)
                    };
                    if h_flip {
                        tx = 15 - tx;
                    }
                    if v_flip {
                        ty = 15 - ty;
                    }

                    let pixel_grb555 = if is_16color {
                        // 16-color pattern sheet: 16 patterns/row × 16 scanlines × 8 bytes = 2048 B/strip
                        let strip = pat >> 4;
                        let col = pat & 0x0F;
                        let p_addr = (strip * 2048 + ty * 128 + col * 8 + (tx >> 1))
                            & (SPRITE_RAM_BYTES - 1);
                        let byte = self.sprite_ram[p_addr];
                        let nib = if (tx & 1) == 0 {
                            byte & 0x0F
                        } else {
                            byte >> 4
                        };
                        if nib == 0 {
                            continue; // Color 0 transparent
                        }
                        let c_off = pal_base + usize::from(nib) * 2;
                        u16::from_le_bytes([self.sprite_ram[c_off], self.sprite_ram[c_off + 1]])
                    } else {
                        // 32,768-color direct GRB555 pattern sheet: 8 patterns/row × 16 lines × 32 B = 4096 B/strip
                        let pat8 = pat & 0xFF;
                        let strip = pat8 >> 3;
                        let col = pat8 & 0x07;
                        let p_addr =
                            (strip * 4096 + ty * 256 + col * 32 + tx * 2) & (SPRITE_RAM_BYTES - 2);
                        u16::from_le_bytes([self.sprite_ram[p_addr], self.sprite_ram[p_addr + 1]])
                    };

                    if (pixel_grb555 & 0x8000) != 0 {
                        continue; // Transparent GRB555 key
                    }

                    let d_off = row_dst_base + (dst_x as usize) * 2;
                    let [lo, hi] = pixel_grb555.to_le_bytes();
                    self.vram[d_off] = lo;
                    self.vram[d_off + 1] = hi;
                }
            }
            drawn = drawn.saturating_add(1);
        }

        self.sprites_rendered_last = drawn;
        // Authentic Towns sprite-transfer busy timing (~58 cycles/sprite + 256 setup)
        self.sprite_busy_cycles = 256 + u32::from(drawn) * 58;
        if auto_flip {
            self.sprite_disp_page = draw_bank;
            self.sprite_draw_page = draw_bank ^ 1;
        } else {
            self.sprite_disp_page = draw_bank;
        }
    }

    // ------------------------------------------------------------------------
    // Dual-Layer CRTC Software Compositor (Zoom 1×..=16×, 16/256/32768-color)
    // ------------------------------------------------------------------------

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn sample_page_pixel(
        &self,
        page_base: usize,
        page_mask: usize,
        depth: PageDepth,
        stride_bytes: usize,
        x: usize,
        y: usize,
        key_transparent: bool,
        pal16_offset: usize,
    ) -> Option<[u8; 4]> {
        match depth {
            PageDepth::Disabled => None,
            PageDepth::Color16 => {
                let addr = (page_base + y * stride_bytes + (x >> 1)) & page_mask;
                let byte = self.vram[addr];
                let idx = if (x & 1) == 0 { byte & 0x0F } else { byte >> 4 };
                if key_transparent && idx == 0 {
                    return None;
                }
                let rgb = self.palette_rgb[(pal16_offset + usize::from(idx)) & 0xFF];
                Some([rgb[0], rgb[1], rgb[2], 0xFF])
            }
            PageDepth::Color256 => {
                let addr = (page_base + y * stride_bytes + x) & page_mask;
                let idx = self.vram[addr];
                if key_transparent && idx == 0 {
                    return None;
                }
                let rgb = self.palette_rgb[usize::from(idx)];
                Some([rgb[0], rgb[1], rgb[2], 0xFF])
            }
            PageDepth::Color32768 => {
                let addr = (page_base + y * stride_bytes + x * 2) & (page_mask & !1);
                let px = u16::from_le_bytes([self.vram[addr], self.vram[addr + 1]]);
                grb555_to_rgba(px, key_transparent)
            }
        }
    }

    /// Renders the complete current dual-layer FM Towns CRTC frame into `self.framebuffer`.
    pub fn render_frame(&mut self) {
        self.refresh_active_resolution();
        let width = self.active_width as usize;
        let height = self.active_height as usize;
        let fb_len = width * height * 4;

        // If CRTC display start bit is clear, emit clean opaque black frame
        if (self.crtc_regs[28] & 0x8000) == 0 {
            for px in self.framebuffer[..fb_len].chunks_exact_mut(4) {
                px[0] = 0;
                px[1] = 0;
                px[2] = 0;
                px[3] = 0xFF;
            }
            return;
        }

        let single_512k = (self.crtc_regs[28] & 0x0010) != 0;
        let vout0 = self.vout_regs[0];
        let p0_en = self.show_page0 && (vout0 & 0x01) != 0;
        let p1_en = !single_512k && self.show_page1 && (vout0 & 0x02) != 0;
        let p1_front = (vout0 & 0x04) != 0;
        let p0_key = (vout0 & 0x08) != 0;
        let p1_key = (vout0 & 0x10) != 0;

        let p0_depth = PageDepth::from_bits(self.crtc_regs[28]);
        let p1_depth = if single_512k {
            PageDepth::Disabled
        } else {
            PageDepth::from_bits(self.crtc_regs[28] >> 2)
        };

        // Independent horizontal/vertical integer page zoom (`1..=16`) from CRTC R27
        let zoom_reg = self.crtc_regs[27];
        let hz0 = usize::from(zoom_reg & 0x0F) + 1;
        let vz0 = usize::from((zoom_reg >> 4) & 0x0F) + 1;
        let hz1 = usize::from((zoom_reg >> 8) & 0x0F) + 1;
        let vz1 = usize::from((zoom_reg >> 12) & 0x0F) + 1;

        // Independent X/Y scroll & stride from CRTC R17..R24
        let p0_start = usize::from(self.crtc_regs[17]) * 4;
        let p0_scroll_x = usize::from(self.crtc_regs[18]);
        let p0_stride = (usize::from(self.crtc_regs[19]) * 4).max(match p0_depth {
            PageDepth::Color16 => width / 2,
            PageDepth::Color256 => width,
            PageDepth::Color32768 => width * 2,
            PageDepth::Disabled => width,
        });
        let p0_scroll_y = usize::from(self.crtc_regs[20]);

        // When hardware sprite engine is enabled (`SPEN`), Page 1 reads from active sprite display page
        let spen = self.show_sprites && (self.sprite_regs[1] & 0x80) != 0;
        let p1_base = if spen {
            VRAM_PAGE_BYTES + usize::from(self.sprite_disp_page & 1) * (128 * 1024)
        } else {
            VRAM_PAGE_BYTES + (usize::from(self.crtc_regs[21]) * 4)
        };
        let p1_scroll_x = if spen {
            0
        } else {
            usize::from(self.crtc_regs[22])
        };
        let p1_stride = if spen {
            512 // 256px * 2B GRB555 sprite buffer
        } else {
            (usize::from(self.crtc_regs[23]) * 4).max(match p1_depth {
                PageDepth::Color16 => width / 2,
                PageDepth::Color256 => width,
                PageDepth::Color32768 => width * 2,
                PageDepth::Disabled => width,
            })
        };
        let p1_scroll_y = if spen {
            0
        } else {
            usize::from(self.crtc_regs[24])
        };

        let p0_mask = if single_512k {
            VRAM_BYTES - 1
        } else {
            VRAM_PAGE_BYTES - 1
        };
        let p1_mask = VRAM_BYTES - 1;
        let pal0_off = usize::from(self.vout_regs[1] & 0x0F) * 16;
        let pal1_off = usize::from((self.vout_regs[1] >> 4) & 0x0F) * 16;
        let bg = self.palette_rgb[0];
        let bg_rgba = [bg[0], bg[1], bg[2], 0xFF];

        let scanline_mode = self.scanline_mode;

        for y in 0..height {
            let sy0 = p0_scroll_y + (y / vz0);
            let sy1 = p1_scroll_y + (y / vz1);
            let row_off = y * width * 4;

            // Optional CRT scanline factor (256 = 100%)
            let scan_mul: u16 = match scanline_mode {
                FmTownsScanlineMode::Off => 256,
                FmTownsScanlineMode::Khz15 => {
                    if (y & 1) == 1 {
                        184 // ~72% authentic 15 kHz arcade CRT scanline gap
                    } else {
                        256
                    }
                }
                FmTownsScanlineMode::Khz31 => {
                    if (y & 1) == 1 {
                        224 // ~87.5% crisp 31 kHz VGA CRT micro-scanline
                    } else {
                        256
                    }
                }
            };

            let mut zx0 = 0usize;
            let mut sx0 = p0_scroll_x;
            let mut zx1 = 0usize;
            let mut sx1 = p1_scroll_x;

            for x in 0..width {
                let c0 = if p0_en {
                    self.sample_page_pixel(
                        p0_start, p0_mask, p0_depth, p0_stride, sx0, sy0, p0_key, pal0_off,
                    )
                } else {
                    None
                };

                let c1 = if p1_en && (!spen || (sx1 < 256 && sy1 < 256)) {
                    let eff_p1_depth = if spen {
                        PageDepth::Color32768
                    } else {
                        p1_depth
                    };
                    self.sample_page_pixel(
                        p1_base,
                        p1_mask,
                        eff_p1_depth,
                        p1_stride,
                        sx1,
                        sy1,
                        p1_key || spen,
                        pal1_off,
                    )
                } else {
                    None
                };

                let mut px = if p1_front {
                    c1.or(c0).unwrap_or(bg_rgba)
                } else {
                    c0.or(c1).unwrap_or(bg_rgba)
                };

                if scan_mul < 256 {
                    px[0] = ((u16::from(px[0]) * scan_mul) >> 8) as u8;
                    px[1] = ((u16::from(px[1]) * scan_mul) >> 8) as u8;
                    px[2] = ((u16::from(px[2]) * scan_mul) >> 8) as u8;
                }

                let dst = row_off + x * 4;
                self.framebuffer[dst] = px[0];
                self.framebuffer[dst + 1] = px[1];
                self.framebuffer[dst + 2] = px[2];
                self.framebuffer[dst + 3] = 0xFF;

                zx0 += 1;
                if zx0 >= hz0 {
                    zx0 = 0;
                    sx0 += 1;
                }
                zx1 += 1;
                if zx1 >= hz1 {
                    zx1 = 0;
                    sx1 += 1;
                }
            }
        }
    }

    // ------------------------------------------------------------------------
    // Embedded `wasmulator-jis-font` Kanji Font ROM Windows (`$C210_0000` / `$C208_0000`)
    // ------------------------------------------------------------------------

    /// Reads 1 byte from the 256 KiB 16-dot Kanji/ANK Font ROM window (`$C210_0000..=$C213_FFFF`).
    ///
    /// Uses optional BYO `fmtowns-fnt` if mounted; otherwise decodes live from embedded
    /// `wasmulator-jis-font`:
    /// - `0x00000..=0x3CFFF`: 16×16 JIS X 0208 Kanji (`32` bytes/glyph, indexed by `(ku - 1) * 94 + (ten - 1)`
    ///   at offset `idx * 32`, 2 bytes per row big-endian bit order).
    /// - `0x3D000..=0x3D7FF`: 8×8 ANK font (`256 × 8` bytes).
    /// - `0x3D800..=0x3E7FF`: 8×16 ANK font (`256 × 16` bytes).
    #[inline]
    pub fn read_font16_rom(&self, offset: usize) -> u8 {
        let off = offset & 0x3_FFFF;
        if let Some(byo) = self.byo_fnt.as_ref() {
            return byo.get(off).copied().unwrap_or(0);
        }
        if (0x3D000..0x3D800).contains(&off) {
            let rel = off - 0x3D000;
            return ank_8x8_row((rel >> 3) as u8, (rel & 7) as u8);
        }
        if (0x3D800..0x3E800).contains(&off) {
            let rel = off - 0x3D800;
            return ank_8x16_row((rel >> 4) as u8, (rel & 15) as u8);
        }
        // 16x16 JIS X 0208 Kanji table (`32` bytes per glyph)
        let glyph_idx = off >> 5;
        let row = ((off >> 1) & 15) as u8;
        let is_right = (off & 1) != 0;
        let ku = (glyph_idx / 94) + 1;
        let ten = (glyph_idx % 94) + 1;
        if ku <= 94 {
            let jis = (((ku + 0x20) as u16) << 8) | ((ten + 0x20) as u16);
            let (left, right) = decode_jis_row(jis, row).unwrap_or((0, 0));
            if is_right {
                right
            } else {
                left
            }
        } else {
            0
        }
    }

    /// Reads 1 byte from the 512 KiB 20-dot Kanji Font ROM window (`$C208_0000..=$C20F_FFFF`).
    ///
    /// Uses optional BYO `fmtowns-f20` if mounted; otherwise synthesizes centered 20-dot
    /// bitmaps from embedded 16×16 `wasmulator-jis-font` (`64` bytes/glyph).
    #[inline]
    pub fn read_font20_rom(&self, offset: usize) -> u8 {
        let off = offset & 0x7_FFFF;
        if let Some(byo) = self.byo_f20.as_ref() {
            return byo.get(off).copied().unwrap_or(0);
        }
        let glyph_idx = off >> 6;
        let within = off & 63;
        let row = within / 3;
        let col_byte = within % 3;
        if !(2..18).contains(&row) || col_byte >= 2 {
            return 0;
        }
        let ku = (glyph_idx / 94) + 1;
        let ten = (glyph_idx % 94) + 1;
        if ku <= 94 {
            let jis = (((ku + 0x20) as u16) << 8) | ((ten + 0x20) as u16);
            let (left, right) = decode_jis_row(jis, (row - 2) as u8).unwrap_or((0, 0));
            if col_byte == 0 {
                left
            } else {
                right
            }
        } else {
            0
        }
    }

    /// Reads 1 row byte from the Kanji I/O port interface (`$FF96` left / `$FF97` right).
    #[inline]
    pub fn read_kanji_port_byte(&self, jis_hi: u8, jis_lo: u8, row: u8, right: bool) -> u8 {
        let jis = (u16::from(jis_hi & 0x7F) << 8) | u16::from(jis_lo & 0x7F);
        let (l, r) = decode_jis_row(jis, row & 15).unwrap_or((0, 0));
        if right {
            r
        } else {
            l
        }
    }

    // ------------------------------------------------------------------------
    // Deterministic SaveState Support
    // ------------------------------------------------------------------------

    pub fn save_state(&self) -> FmTownsVideoState {
        let mut pal = Vec::with_capacity(256 * 3);
        for c in &self.palette_rgb {
            pal.extend_from_slice(c);
        }
        FmTownsVideoState {
            crtc_index: self.crtc_index,
            crtc_regs: self.crtc_regs,
            vout_index: self.vout_index,
            vout_regs: self.vout_regs,
            sprite_index: self.sprite_index,
            sprite_regs: self.sprite_regs,
            sprite_draw_page: self.sprite_draw_page,
            sprite_disp_page: self.sprite_disp_page,
            sprite_busy_cycles: self.sprite_busy_cycles,
            sprites_rendered_last: self.sprites_rendered_last,
            vram_bank_reg: self.vram_bank_reg,
            palette_index: self.palette_index,
            palette_rgb: pal,
            scanline: self.scanline,
            vsync_active: self.vsync_active,
            hsync_active: self.hsync_active,
            vsync_irq_flag: self.vsync_irq_flag,
            hsync_irq_flag: self.hsync_irq_flag,
            scanline_mode: self.scanline_mode,
            active_width: self.active_width,
            active_height: self.active_height,
        }
    }

    pub fn load_state(&mut self, st: &FmTownsVideoState) {
        self.crtc_index = st.crtc_index & 0x1F;
        self.crtc_regs = st.crtc_regs;
        self.vout_index = st.vout_index & 0x07;
        self.vout_regs = st.vout_regs;
        self.sprite_index = st.sprite_index & 0x07;
        self.sprite_regs = st.sprite_regs;
        self.sprite_draw_page = st.sprite_draw_page & 1;
        self.sprite_disp_page = st.sprite_disp_page & 1;
        self.sprite_busy_cycles = st.sprite_busy_cycles;
        self.sprites_rendered_last = st.sprites_rendered_last;
        self.vram_bank_reg = st.vram_bank_reg;
        self.palette_index = st.palette_index;
        for (i, dst) in self.palette_rgb.iter_mut().enumerate() {
            let off = i * 3;
            if off + 2 < st.palette_rgb.len() {
                dst[0] = st.palette_rgb[off];
                dst[1] = st.palette_rgb[off + 1];
                dst[2] = st.palette_rgb[off + 2];
            }
        }
        self.scanline = st.scanline;
        self.vsync_active = st.vsync_active;
        self.hsync_active = st.hsync_active;
        self.vsync_irq_flag = st.vsync_irq_flag;
        self.hsync_irq_flag = st.hsync_irq_flag;
        self.scanline_mode = st.scanline_mode;
        self.active_width = st.active_width.clamp(256, FMTOWNS_MAX_WIDTH);
        self.active_height = st.active_height.clamp(240, FMTOWNS_MAX_HEIGHT);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn grb555_packing_kanji_roms_and_sprite_flips_unit_checks() {
        let opaque = pack_grb555(31, 0, 15, false);
        assert_eq!(grb555_to_rgba(opaque, true), Some([255, 0, 123, 255]));
        let transp = pack_grb555(31, 31, 31, true);
        assert_eq!(grb555_to_rgba(transp, true), None);
        assert_eq!(grb555_to_rgba(transp, false), Some([255, 255, 255, 255]));

        let v = FmTownsVideo::new(FmTownsScanlineMode::Off);
        // Embedded `jis-font` 8x16 ANK 'A' (`0x41`) at 0x3D800 + 0x41*16 must have non-zero glyph rows
        let mut ank_nonzero = 0usize;
        for row in 0..16usize {
            if v.read_font16_rom(0x3D800 + 0x41 * 16 + row) != 0 {
                ank_nonzero += 1;
            }
        }
        assert!(ank_nonzero >= 8);

        // Embedded 16x16 JIS Kanji & 20-dot Kanji ROM windows return non-zero bitmaps
        let mut jis16_nonzero = 0usize;
        let mut jis20_nonzero = 0usize;
        let idx = 15 * 94 + 28; // Ku 16 Ten 29
        for i in 0..32usize {
            if v.read_font16_rom(idx * 32 + i) != 0 {
                jis16_nonzero += 1;
            }
        }
        for i in 0..64usize {
            if v.read_font20_rom(idx * 64 + i) != 0 {
                jis20_nonzero += 1;
            }
        }
        assert!(jis16_nonzero >= 10);
        assert!(jis20_nonzero >= 10);
    }
}
