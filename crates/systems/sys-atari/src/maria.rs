// SPDX-License-Identifier: MIT
//! Clean-room Atari 7800 MARIA display-list object renderer (`$0020..=$003F`).
//!
//! Features:
//! - Full Display List List (`DLL`) and Display List (`DL`) evaluation (`4`-byte & `5`-byte
//!   extended headers, indirect character/tile mode via `CHBASE`, vertical offset addressing,
//!   holey DMA `H8`/`H16`, kangaroo transparency mode `KM`, and `DLI` raster NMI interrupts)
//! - All 6 MARIA video modes: `160A`, `160B`, `320A`, `320B`, `320C`, `320D`
//! - 8 palettes (`P0..P7` × 3 colors + `BACKGRND`) drawn from 256-color NTSC/PAL MARIA palette
//! - Realistic per-scanline MARIA DMA cycle budget halting Atari 6502C "SALLY" via `HALT`
//! - Dynamic `160×240` (pure 160-mode frames) and `320×240` (when any 320-mode scanline is active)
//!   output with optional NTSC composite artifact-color synthesis.

use serde::{Deserialize, Serialize};

use crate::palette::{apply_ntsc_artifact_line, AtariPalettes};
use crate::profile::{AtariRegion, A7800_HEIGHT, A7800_WIDTH_160, A7800_WIDTH_320};

/// MARIA register offsets (`addr - 0x20`, covering `$0020..=$003F`).
pub mod reg {
    pub const BACKGRND: u8 = 0x00; // $20
    pub const P0C1: u8 = 0x01; // $21
    pub const P0C2: u8 = 0x02; // $22
    pub const P0C3: u8 = 0x03; // $23
    pub const WSYNC: u8 = 0x04; // $24
    pub const P1C1: u8 = 0x05; // $25
    pub const P1C2: u8 = 0x06; // $26
    pub const P1C3: u8 = 0x07; // $27
    pub const MSTAT: u8 = 0x08; // $28
    pub const P2C1: u8 = 0x09; // $29
    pub const P2C2: u8 = 0x0A; // $2A
    pub const P2C3: u8 = 0x0B; // $2B
    pub const DPPH: u8 = 0x0C; // $2C
    pub const P3C1: u8 = 0x0D; // $2D
    pub const P3C2: u8 = 0x0E; // $2E
    pub const P3C3: u8 = 0x0F; // $2F
    pub const DPPL: u8 = 0x10; // $30
    pub const P4C1: u8 = 0x11; // $31
    pub const P4C2: u8 = 0x12; // $32
    pub const P4C3: u8 = 0x13; // $33
    pub const CHBASE: u8 = 0x14; // $34
    pub const P5C1: u8 = 0x15; // $35
    pub const P5C2: u8 = 0x16; // $36
    pub const P5C3: u8 = 0x17; // $37
    pub const OFFSET: u8 = 0x18; // $38
    pub const P6C1: u8 = 0x19; // $39
    pub const P6C2: u8 = 0x1A; // $3A
    pub const P6C3: u8 = 0x1B; // $3B
    pub const CTRL: u8 = 0x1C; // $3C
    pub const P7C1: u8 = 0x1D; // $3D
    pub const P7C2: u8 = 0x1E; // $3E
    pub const P7C3: u8 = 0x1F; // $3F
}

/// MARIA indexed framebuffer pixel count (`320 × 240`).
pub const MARIA_FB_PIXELS: usize = (A7800_WIDTH_320 as usize) * (A7800_HEIGHT as usize);

/// Maximum per-scanline MARIA DMA clock budget (~404 MARIA clocks ≈ 101 SALLY cycles).
const MARIA_SCANLINE_DMA_BUDGET: u16 = 404;

/// Serializable SaveState snapshot of [`Maria`] (excluding framebuffer indices saved separately).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct MariaState {
    pub region: AtariRegion,
    pub regs: [u8; 32],
    pub scanline: u16,
    pub vblank: bool,
    pub wsync_halt: bool,
    pub dll_ptr: u16,
    pub dl_ptr: u16,
    pub zone_offset: u8,
    pub zone_dli: bool,
    pub zone_h16: bool,
    pub zone_h8: bool,
    pub dma_active_zone: bool,
    pub frame_used_320: bool,
    pub last_frame_used_320: bool,
    pub last_dma_cycles: u16,
    pub total_frame_dma_cycles: u32,
    pub last_dli_count: u16,
    pub frame_complete: bool,
}

/// Atari 7800 MARIA display-list renderer.
#[derive(Clone, Debug)]
pub struct Maria {
    pub region: AtariRegion,
    /// Raw 32-byte register file (`$0020..=$003F`).
    pub regs: [u8; 32],
    /// Current hardware scanline (`0..262` NTSC / `0..312` PAL).
    pub scanline: u16,
    /// True during VBlank (`MSTAT` bit 7).
    pub vblank: bool,
    /// True after `STA WSYNC` (`$24`), halting SALLY until end of current scanline.
    pub wsync_halt: bool,
    /// Active Display List List pointer being stepped across zones.
    pub dll_ptr: u16,
    /// Active Display List pointer for the current zone.
    pub dl_ptr: u16,
    /// Vertical line offset counting DOWN from `DLL[0] & 0x0F` to `0`.
    pub zone_offset: u8,
    /// DLI NMI flag for the current zone (`DLL[0] & 0x80`).
    pub zone_dli: bool,
    /// Holey DMA 16-line flag (`DLL[0] & 0x40`).
    pub zone_h16: bool,
    /// Holey DMA 8-line flag (`DLL[0] & 0x20`).
    pub zone_h8: bool,
    pub dma_active_zone: bool,
    /// Tracks whether any visible scanline in the in-progress frame used a `320`-mode.
    pub frame_used_320: bool,
    /// Latched width mode of the most recently completed frame (`false` -> 160px, `true` -> 320px).
    pub last_frame_used_320: bool,
    /// MARIA SALLY-equivalent DMA stall cycles charged on the most recent scanline.
    pub last_dma_cycles: u16,
    /// Cumulative SALLY DMA cycles stolen across the current frame (for debug telemetry).
    pub total_frame_dma_cycles: u32,
    /// Count of DLI interrupts triggered in the most recent frame.
    pub last_dli_count: u16,
    pub frame_complete: bool,
    /// 256-color MARIA palette index framebuffer (`320 × 240`, 160-mode pixels doubled).
    pub fb_indices: Box<[u8; MARIA_FB_PIXELS]>,
    /// Per-scanline flag recording whether line `y` was rendered in a 320-mode (for NTSC artifact).
    pub line_is_320: Box<[bool; A7800_HEIGHT as usize]>,
}

impl Maria {
    pub fn new(region: AtariRegion) -> Self {
        let mut m = Self {
            region,
            regs: [0u8; 32],
            scanline: 0,
            vblank: true,
            wsync_halt: false,
            dll_ptr: 0,
            dl_ptr: 0,
            zone_offset: 0,
            zone_dli: false,
            zone_h16: false,
            zone_h8: false,
            dma_active_zone: false,
            frame_used_320: false,
            last_frame_used_320: false,
            last_dma_cycles: 0,
            total_frame_dma_cycles: 0,
            last_dli_count: 0,
            frame_complete: false,
            fb_indices: Box::new([0u8; MARIA_FB_PIXELS]),
            line_is_320: Box::new([false; A7800_HEIGHT as usize]),
        };
        m.reset(region);
        m
    }

    pub fn reset(&mut self, region: AtariRegion) {
        self.region = region;
        self.regs.fill(0);
        self.scanline = 0;
        self.vblank = true;
        self.wsync_halt = false;
        self.dll_ptr = 0;
        self.dl_ptr = 0;
        self.zone_offset = 0;
        self.zone_dli = false;
        self.zone_h16 = false;
        self.zone_h8 = false;
        self.dma_active_zone = false;
        self.frame_used_320 = false;
        self.last_frame_used_320 = false;
        self.last_dma_cycles = 0;
        self.total_frame_dma_cycles = 0;
        self.last_dli_count = 0;
        self.frame_complete = false;
        self.fb_indices.fill(0);
        self.line_is_320.fill(false);
    }

    #[inline]
    pub fn read(&self, offset: u8) -> u8 {
        match offset & 0x1F {
            reg::MSTAT => {
                if self.vblank {
                    0x80
                } else {
                    0x00
                }
            }
            other => self.regs[usize::from(other)],
        }
    }

    #[inline]
    pub fn write(&mut self, offset: u8, val: u8) {
        let idx = offset & 0x1F;
        self.regs[usize::from(idx)] = val;
        if idx == reg::WSYNC {
            self.wsync_halt = true;
        }
    }

    /// Returns the color register value for `(palette 0..7, color_idx 1..3)`, respecting Color Kill.
    #[inline]
    fn palette_color(&self, palette: u8, color_idx: u8) -> u8 {
        let raw = if color_idx == 0 {
            self.regs[usize::from(reg::BACKGRND)]
        } else {
            let reg_idx = ((palette & 0x07) << 2) | (color_idx & 0x03);
            self.regs[usize::from(reg_idx)]
        };
        if (self.regs[usize::from(reg::CTRL)] & 0x80) != 0 {
            raw & 0x0F // Color Kill: strip hue nibble, keep luminance
        } else {
            raw
        }
    }

    #[inline]
    fn bg_color(&self) -> u8 {
        let raw = self.regs[usize::from(reg::BACKGRND)];
        if (self.regs[usize::from(reg::CTRL)] & 0x80) != 0 {
            raw & 0x0F
        } else {
            raw
        }
    }

    #[inline]
    fn border_color(&self) -> u8 {
        let ctrl = self.regs[usize::from(reg::CTRL)];
        if (ctrl & 0x08) != 0 {
            self.bg_color()
        } else {
            0x00
        }
    }

    /// Checks MARIA Holey DMA (`H16` bit 12 / `H8` bit 11 in upper `$8000..=$FFFF` space).
    #[inline]
    fn is_holey(&self, addr: u16) -> bool {
        if (addr & 0x8000) == 0 {
            return false;
        }
        (self.zone_h16 && (addr & 0x1000) != 0) || (self.zone_h8 && (addr & 0x0800) != 0)
    }

    /// Active scanline range `(first_visible, visible_end)` for NTSC (`262`) or PAL (`312`).
    #[inline]
    const fn visible_scanline_range(&self) -> (u16, u16) {
        match self.region {
            AtariRegion::Ntsc => (16, 16 + A7800_HEIGHT), // lines 16..256 (240 visible)
            AtariRegion::Pal => (36, 36 + A7800_HEIGHT),  // lines 36..276 (240 visible)
        }
    }

    /// Evaluates one scanline of MARIA DMA using the zero-overhead memory reader closure `read_mem`.
    ///
    /// Returns `(sally_halt_cycles, trigger_dli_nmi)`.
    pub fn process_scanline<F>(&mut self, mut read_mem: F) -> (u16, bool)
    where
        F: FnMut(u16) -> u8,
    {
        self.wsync_halt = false;
        let total_lines = self.region.lines_per_frame();
        let (vis_start, vis_end) = self.visible_scanline_range();
        let line = self.scanline;

        let mut maria_clocks: u16 = 0;
        let mut trigger_dli = false;

        let ctrl = self.regs[usize::from(reg::CTRL)];
        let dma_enabled = ((ctrl >> 5) & 0x03) == 0x02;

        if line == 0 {
            self.frame_used_320 = false;
            self.total_frame_dma_cycles = 0;
            self.last_dli_count = 0;
        }

        if line < vis_start || line >= vis_end {
            self.vblank = true;
            // On the scanline immediately preceding the first active line, latch DPPH/DPPL
            if line + 1 == vis_start && dma_enabled {
                self.dll_ptr = u16::from_be_bytes([
                    self.regs[usize::from(reg::DPPH)],
                    self.regs[usize::from(reg::DPPL)],
                ]);
                self.load_next_dll(&mut read_mem);
                maria_clocks = maria_clocks.saturating_add(20);
                self.dma_active_zone = true;
            }
        } else {
            self.vblank = false;
            let fb_y = usize::from(line - vis_start);
            let row_base = fb_y * (A7800_WIDTH_320 as usize);
            let rm = ctrl & 0x03;
            let is_320_mode = rm == 0x02 || rm == 0x03;
            let kangaroo = (ctrl & 0x04) != 0;
            let cw_two_byte = (ctrl & 0x10) != 0;

            if dma_enabled && self.dma_active_zone {
                self.line_is_320[fb_y] = is_320_mode;
                if is_320_mode {
                    self.frame_used_320 = true;
                }

                // Clear scanline to BACKGRND
                let bg = self.bg_color();
                self.fb_indices[row_base..row_base + (A7800_WIDTH_320 as usize)].fill(bg);

                // Startup + shutdown DMA overhead
                maria_clocks = maria_clocks.saturating_add(20);

                // Render Display List objects for current zone & zone_offset
                let dl_clocks = self.render_display_list(
                    row_base,
                    rm,
                    kangaroo,
                    cw_two_byte,
                    &mut read_mem,
                );
                maria_clocks = maria_clocks.saturating_add(dl_clocks);

                // Advance zone vertical offset; load next DLL entry at zone boundary
                if self.zone_offset == 0 {
                    // Load next DLL entry for the upcoming scanline
                    self.load_next_dll(&mut read_mem);
                    maria_clocks = maria_clocks.saturating_add(10);
                    // On real 7800, DLI NMI fires on the last line of a zone if the *upcoming*
                    // or current zone requests DLI; trigger if the newly fetched zone has DLI!
                    if self.zone_dli {
                        trigger_dli = true;
                        self.last_dli_count = self.last_dli_count.saturating_add(1);
                    }
                } else {
                    self.zone_offset -= 1;
                }
            } else {
                // DMA off: fill scanline with border color
                self.line_is_320[fb_y] = false;
                let border = self.border_color();
                self.fb_indices[row_base..row_base + (A7800_WIDTH_320 as usize)].fill(border);
            }
        }

        // Advance scanline counter
        self.scanline += 1;
        if self.scanline >= total_lines {
            self.scanline = 0;
            self.last_frame_used_320 = self.frame_used_320;
            self.frame_complete = true;
        }

        // Convert MARIA master clocks (7.16 MHz) to stolen SALLY cycles (1.79 MHz = ÷4)
        let sally_halt = (maria_clocks.min(MARIA_SCANLINE_DMA_BUDGET) + 3) >> 2;
        self.last_dma_cycles = sally_halt;
        self.total_frame_dma_cycles = self.total_frame_dma_cycles.saturating_add(u32::from(sally_halt));

        (sally_halt, trigger_dli)
    }

    #[inline]
    fn load_next_dll<F>(&mut self, read_mem: &mut F)
    where
        F: FnMut(u16) -> u8,
    {
        let b0 = read_mem(self.dll_ptr);
        let b1 = read_mem(self.dll_ptr.wrapping_add(1));
        let b2 = read_mem(self.dll_ptr.wrapping_add(2));
        self.dll_ptr = self.dll_ptr.wrapping_add(3);
        self.zone_dli = (b0 & 0x80) != 0;
        self.zone_h16 = (b0 & 0x40) != 0;
        self.zone_h8 = (b0 & 0x20) != 0;
        self.zone_offset = b0 & 0x0F;
        self.dl_ptr = u16::from_be_bytes([b1, b2]);
    }

    fn render_display_list<F>(
        &mut self,
        row_base: usize,
        rm: u8,
        kangaroo: bool,
        cw_two_byte: bool,
        read_mem: &mut F,
    ) -> u16
    where
        F: FnMut(u16) -> u8,
    {
        let mut clocks: u16 = 0;
        let mut dl = self.dl_ptr;
        let chbase = u16::from(self.regs[usize::from(reg::CHBASE)]) << 8;
        let z_off = u16::from(self.zone_offset);

        // Guard against runaway display lists exceeding scanline DMA budget
        let mut objects = 0u8;
        while clocks < MARIA_SCANLINE_DMA_BUDGET && objects < 64 {
            objects += 1;
            let b0 = read_mem(dl);
            let b1 = read_mem(dl.wrapping_add(1));

            // End of Display List: bits 0..4 == 0 AND bit 6 == 0 (i.e. width == 0 and not 5-byte)
            if (b1 & 0x5F) == 0 {
                clocks = clocks.saturating_add(4);
                break;
            }

            let is_5byte = (b1 & 0x1F) == 0 && (b1 & 0x40) != 0;
            let (low_addr, high_addr, write_mode, indirect, palette, width_bytes, hpos) = if is_5byte
            {
                let b2 = read_mem(dl.wrapping_add(2));
                let b3 = read_mem(dl.wrapping_add(3));
                let b4 = read_mem(dl.wrapping_add(4));
                dl = dl.wrapping_add(5);
                clocks = clocks.saturating_add(10);
                let wm = (b1 & 0x80) != 0;
                let ind = (b1 & 0x20) != 0;
                let pal = (b3 >> 5) & 0x07;
                let w5 = b3 & 0x1F;
                let width = if w5 == 0 { 32u8 } else { 32 - w5 };
                (b0, b2, wm, ind, pal, width, b4)
            } else {
                let b2 = read_mem(dl.wrapping_add(2));
                let b3 = read_mem(dl.wrapping_add(3));
                dl = dl.wrapping_add(4);
                clocks = clocks.saturating_add(8);
                let pal = (b1 >> 5) & 0x07;
                let w5 = b1 & 0x1F;
                let width = 32 - w5;
                (b0, b2, false, false, pal, width, b3)
            };

            // Horizontal position is in 160-mode pixels (`0..159` visible; `>=160` wraps mod 256!)
            let mut x_dot = u16::from(hpos) * 2;
            let base_data_addr = u16::from_be_bytes([high_addr, low_addr]);

            for i in 0..u16::from(width_bytes) {
                if clocks >= MARIA_SCANLINE_DMA_BUDGET {
                    break;
                }
                if indirect {
                    let ch_addr = base_data_addr.wrapping_add(i);
                    let ch = read_mem(ch_addr);
                    let gfx_addr = chbase.wrapping_add(z_off << 8).wrapping_add(u16::from(ch));
                    clocks = clocks.saturating_add(6);
                    let byte0 = if self.is_holey(gfx_addr) {
                        0
                    } else {
                        read_mem(gfx_addr)
                    };
                    self.plot_byte(row_base, &mut x_dot, byte0, rm, write_mode, palette, kangaroo);
                    if cw_two_byte && clocks < MARIA_SCANLINE_DMA_BUDGET {
                        let gfx_addr2 = gfx_addr.wrapping_add(1);
                        clocks = clocks.saturating_add(3);
                        let byte1 = if self.is_holey(gfx_addr2) {
                            0
                        } else {
                            read_mem(gfx_addr2)
                        };
                        self.plot_byte(
                            row_base,
                            &mut x_dot,
                            byte1,
                            rm,
                            write_mode,
                            palette,
                            kangaroo,
                        );
                    }
                } else {
                    // Direct mode: vertical offset adds to the HIGH byte of the graphics address
                    let gfx_addr =
                        u16::from_be_bytes([high_addr.wrapping_add(self.zone_offset), low_addr])
                            .wrapping_add(i);
                    clocks = clocks.saturating_add(3);
                    let byte = if self.is_holey(gfx_addr) {
                        0
                    } else {
                        read_mem(gfx_addr)
                    };
                    self.plot_byte(row_base, &mut x_dot, byte, rm, write_mode, palette, kangaroo);
                }
            }
        }

        clocks
    }

    #[inline]
    fn write_dot_320(&mut self, row_base: usize, x_dot: u16, color_idx: u8, pal: u8, kangaroo: bool) {
        let x = (x_dot & 0x1FF) as usize; // 512-dot wrap space (0..320 visible)
        if x < (A7800_WIDTH_320 as usize) {
            if color_idx != 0 {
                self.fb_indices[row_base + x] = self.palette_color(pal, color_idx);
            } else if kangaroo {
                self.fb_indices[row_base + x] = self.bg_color();
            }
        }
    }

    #[inline]
    fn write_pixel_160(
        &mut self,
        row_base: usize,
        x_dot: u16,
        color_idx: u8,
        pal: u8,
        kangaroo: bool,
    ) {
        let x = (x_dot & 0x1FF) as usize;
        if x + 1 < (A7800_WIDTH_320 as usize) {
            if color_idx != 0 {
                let c = self.palette_color(pal, color_idx);
                self.fb_indices[row_base + x] = c;
                self.fb_indices[row_base + x + 1] = c;
            } else if kangaroo {
                let bg = self.bg_color();
                self.fb_indices[row_base + x] = bg;
                self.fb_indices[row_base + x + 1] = bg;
            }
        }
    }

    /// Plots 1 graphics byte across all 6 MARIA video modes (`160A`, `160B`, `320A`, `320B`, `320C`, `320D`).
    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn plot_byte(
        &mut self,
        row_base: usize,
        x_dot: &mut u16,
        byte: u8,
        rm: u8,
        write_mode: bool,
        palette: u8,
        kangaroo: bool,
    ) {
        match (rm, write_mode) {
            // 160A: 4 pixels/byte, 2bpp -> 8 dots (4 × 2)
            (0x00, false) => {
                for shift in [6u8, 4, 2, 0] {
                    let c = (byte >> shift) & 0x03;
                    self.write_pixel_160(row_base, *x_dot, c, palette, kangaroo);
                    *x_dot = x_dot.wrapping_add(2);
                }
            }
            // 160B: 2 pixels/byte, 4bpp (bits 7,6,3,2 -> px0; bits 5,4,1,0 -> px1) -> 4 dots (2 × 2)
            (0x00, true) => {
                let p0_lo = (byte >> 6) & 0x03;
                let p0_hi = (byte >> 2) & 0x03;
                let p0_pal = (palette & 0x04) | p0_hi;
                self.write_pixel_160(row_base, *x_dot, p0_lo, p0_pal, kangaroo);
                *x_dot = x_dot.wrapping_add(2);

                let p1_lo = (byte >> 4) & 0x03;
                let p1_hi = byte & 0x03;
                let p1_pal = (palette & 0x04) | p1_hi;
                self.write_pixel_160(row_base, *x_dot, p1_lo, p1_pal, kangaroo);
                *x_dot = x_dot.wrapping_add(2);
            }
            // 320D: 8 pixels/byte, 1bpp interleaved with palette bits 1/0 -> 8 dots
            (0x02, false) => {
                let pal_base = palette & 0x04;
                let even_lo = (palette >> 1) & 0x01;
                let odd_lo = palette & 0x01;
                for i in 0u8..8 {
                    let bit = (byte >> (7 - i)) & 0x01;
                    let c = (bit << 1) | if (i & 1) == 0 { even_lo } else { odd_lo };
                    self.write_dot_320(row_base, *x_dot, c, pal_base, kangaroo);
                    *x_dot = x_dot.wrapping_add(1);
                }
            }
            // 320B: 4 pixels/byte, 2bpp split nibbles `(7,3), (6,2), (5,1), (4,0)` -> 4 dots
            (0x02, true) => {
                for i in 0u8..4 {
                    let hi = (byte >> (7 - i)) & 0x01;
                    let lo = (byte >> (3 - i)) & 0x01;
                    let c = (hi << 1) | lo;
                    self.write_dot_320(row_base, *x_dot, c, palette, kangaroo);
                    *x_dot = x_dot.wrapping_add(1);
                }
            }
            // 320A: 8 pixels/byte, 1bpp using color 2 of selected palette -> 8 dots
            (0x03, false) => {
                for i in 0u8..8 {
                    let bit = (byte >> (7 - i)) & 0x01;
                    let c = if bit != 0 { 2 } else { 0 };
                    self.write_dot_320(row_base, *x_dot, c, palette, kangaroo);
                    *x_dot = x_dot.wrapping_add(1);
                }
            }
            // 320C: 4 pixels/byte, upper nibble 4×1bpp dots, lower nibble selects sub-palette
            // for left pair (bits 3..2) and right pair (bits 1..0), color 2 -> 4 dots
            (0x03, true) => {
                let pal_left = (palette & 0x04) | ((byte >> 2) & 0x03);
                let pal_right = (palette & 0x04) | (byte & 0x03);
                for i in 0u8..4 {
                    let bit = (byte >> (7 - i)) & 0x01;
                    let pal_use = if i < 2 { pal_left } else { pal_right };
                    let c = if bit != 0 { 2 } else { 0 };
                    self.write_dot_320(row_base, *x_dot, c, pal_use, kangaroo);
                    *x_dot = x_dot.wrapping_add(1);
                }
            }
            // RM == 01 is unused/reserved on real MARIA -> advance 8 dots transparently
            _ => {
                *x_dot = x_dot.wrapping_add(8);
            }
        }
    }

    /// Returns the active display dimensions for the completed frame (`160×240` or `320×240`).
    #[inline]
    pub const fn active_dimensions(&self) -> (u16, u16) {
        if self.last_frame_used_320 {
            (A7800_WIDTH_320, A7800_HEIGHT)
        } else {
            (A7800_WIDTH_160, A7800_HEIGHT)
        }
    }

    /// Converts the indexed MARIA framebuffer into packed RGBA8888 pixels with optional NTSC
    /// 320-mode composite artifact-color synthesis.
    pub fn render_rgba_to(
        &self,
        palettes: &AtariPalettes,
        artifact_colors: bool,
        dst: &mut [u8],
        stride_bytes: usize,
    ) -> (u16, u16) {
        let pal = palettes.maria(self.region);
        let h = A7800_HEIGHT as usize;

        if self.last_frame_used_320 {
            let w = A7800_WIDTH_320 as usize;
            let apply_artifact = artifact_colors && self.region == AtariRegion::Ntsc;
            let mut line_buf = [0u32; A7800_WIDTH_320 as usize];

            for y in 0..h {
                let src_row = y * w;
                let dst_row = y * stride_bytes;
                if dst_row + w * 4 > dst.len() {
                    break;
                }
                for x in 0..w {
                    line_buf[x] = pal[usize::from(self.fb_indices[src_row + x])];
                }
                if apply_artifact && self.line_is_320[y] {
                    apply_ntsc_artifact_line(&mut line_buf);
                }
                for (x, &rgba) in line_buf.iter().enumerate() {
                    let off = dst_row + x * 4;
                    dst[off..off + 4].copy_from_slice(&rgba.to_le_bytes());
                }
            }
            (A7800_WIDTH_320, A7800_HEIGHT)
        } else {
            let w = A7800_WIDTH_160 as usize;
            for y in 0..h {
                let src_row = y * (A7800_WIDTH_320 as usize);
                let dst_row = y * stride_bytes;
                if dst_row + w * 4 > dst.len() {
                    break;
                }
                for x in 0..w {
                    // In pure 160-mode every pixel pair (2*x, 2*x+1) shares the same color index
                    let rgba = pal[usize::from(self.fb_indices[src_row + x * 2])];
                    let off = dst_row + x * 4;
                    dst[off..off + 4].copy_from_slice(&rgba.to_le_bytes());
                }
            }
            (A7800_WIDTH_160, A7800_HEIGHT)
        }
    }

    pub fn save_state(&self) -> MariaState {
        MariaState {
            region: self.region,
            regs: self.regs,
            scanline: self.scanline,
            vblank: self.vblank,
            wsync_halt: self.wsync_halt,
            dll_ptr: self.dll_ptr,
            dl_ptr: self.dl_ptr,
            zone_offset: self.zone_offset,
            zone_dli: self.zone_dli,
            zone_h16: self.zone_h16,
            zone_h8: self.zone_h8,
            dma_active_zone: self.dma_active_zone,
            frame_used_320: self.frame_used_320,
            last_frame_used_320: self.last_frame_used_320,
            last_dma_cycles: self.last_dma_cycles,
            total_frame_dma_cycles: self.total_frame_dma_cycles,
            last_dli_count: self.last_dli_count,
            frame_complete: self.frame_complete,
        }
    }

    pub fn load_state(&mut self, s: &MariaState) {
        self.region = s.region;
        self.regs = s.regs;
        self.scanline = s.scanline % self.region.lines_per_frame();
        self.vblank = s.vblank;
        self.wsync_halt = s.wsync_halt;
        self.dll_ptr = s.dll_ptr;
        self.dl_ptr = s.dl_ptr;
        self.zone_offset = s.zone_offset & 0x0F;
        self.zone_dli = s.zone_dli;
        self.zone_h16 = s.zone_h16;
        self.zone_h8 = s.zone_h8;
        self.dma_active_zone = s.dma_active_zone;
        self.frame_used_320 = s.frame_used_320;
        self.last_frame_used_320 = s.last_frame_used_320;
        self.last_dma_cycles = s.last_dma_cycles;
        self.total_frame_dma_cycles = s.total_frame_dma_cycles;
        self.last_dli_count = s.last_dli_count;
        self.frame_complete = s.frame_complete;
    }
}
