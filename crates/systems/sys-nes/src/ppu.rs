// SPDX-License-Identifier: MIT
//! Clean-room Ricoh 2C02 (NTSC) / 2C07 (PAL) catch-up PPU renderer.
//!
//! Features:
//! - Dot-exact catch-up synchronization on `$2000`/`$2001`/`$2002`/`$2005`/`$2006`/`$2007` writes
//!   and reads, including VBL/NMI suppression races (`$2002` at scanline 241 dots 0..2).
//! - Exact Loopy `v`/`t`/`x`/`w` scroll registers, 2-tile BG shift pipeline, Sprite-0 Hit,
//!   Sprite Overflow (with hardware diagonal OAM bug), and odd-frame dot skip on NTSC.
//! - Native MMC3 A12 observation, MMC2/MMC4 CHR latch updates, and MMC5 Extended Attributes +
//!   Vertical Split Screen rendering.
//! - Zero heap allocations inside `run_frame()`.

use serde::{Deserialize, Serialize};

use crate::mappers::{Cartridge, Mapper};
use crate::palette::NesPalette;
use crate::NesRegion;

/// Full NES visible display width in pixels.
pub const NES_WIDTH: usize = 256;
/// Full NES visible display height in scanlines.
pub const NES_HEIGHT: usize = 240;

/// Evaluated sprite latched for rendering on the upcoming scanline.
#[derive(Copy, Clone, Debug, Default, Serialize, Deserialize)]
struct EvaluatedSprite {
    x: u8,
    attr: u8,
    pat_lo: u8,
    pat_hi: u8,
    is_sprite0: bool,
}

/// Complete Ricoh 2C02 / 2C07 PPU hardware state.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Ppu {
    region: NesRegion,
    // Control / Mask / Status / OAM registers
    pub ctrl: u8,
    pub mask: u8,
    pub oam_addr: u8,
    pub io_latch: u8,
    pub read_buffer: u8,

    // Status flags
    pub vblank_flag: bool,
    pub sprite0_hit: bool,
    pub sprite_overflow: bool,
    pub suppress_vbl: bool,
    pub nmi_line: bool,

    // Loopy internal VRAM scroll registers
    pub v: u16,
    pub t: u16,
    pub fine_x: u8,
    pub write_toggle: bool,

    // Scanline / dot / frame timing
    pub scanline: u16,
    pub dot: u16,
    pub frame: u64,
    pub odd_frame: bool,
    pub total_dots: u64,
    pub frame_complete: bool,
    /// Latched at pre-render dot 338: whether NTSC odd-frame dot 340 will be skipped.
    skip_odd_dot: bool,

    // Background 16-bit shift registers + next-tile latches
    bg_pat_lo: u16,
    bg_pat_hi: u16,
    bg_attr_lo: u16,
    bg_attr_hi: u16,
    /// MMC5 Extended Attribute per-tile 2-bit palette (shifted alongside BG shift regs).
    next_nt_byte: u8,
    next_attr_bits: u8,
    next_tile_lo: u8,
    next_tile_hi: u8,

    // Evaluated sprites: active (drawn on current scanline) & next (evaluated during current line)
    active_sprites: [EvaluatedSprite; 8],
    active_sprite_count: u8,
    next_sprites: [EvaluatedSprite; 8],
    next_sprite_count: u8,
    /// Dot on current scanline when Sprite Overflow flag should assert (`u16::MAX` if none).
    pending_overflow_dot: u16,

    // Internal VRAM (4 KiB allocated so Four-Screen mirroring works seamlessly without extra Vec)
    pub ciram: Vec<u8>,
    pub palette_ram: [u8; 32],
    pub oam: Vec<u8>,

    /// Pre-allocated RGBA8888 framebuffer (`256 * 240 * 4` bytes; skipped in SaveState).
    #[serde(skip, default = "default_framebuffer")]
    framebuffer: Vec<u8>,
}

fn default_framebuffer() -> Vec<u8> {
    vec![0u8; NES_WIDTH * NES_HEIGHT * 4]
}

impl Ppu {
    pub fn new(region: NesRegion) -> Self {
        Self {
            region,
            ctrl: 0,
            mask: 0,
            oam_addr: 0,
            io_latch: 0,
            read_buffer: 0,
            vblank_flag: false,
            sprite0_hit: false,
            sprite_overflow: false,
            suppress_vbl: false,
            nmi_line: false,
            v: 0,
            t: 0,
            fine_x: 0,
            write_toggle: false,
            // Power-on starts at pre-render scanline (dot 0) so first VBlank arrives cleanly.
            scanline: 0,
            dot: 0,
            frame: 0,
            odd_frame: false,
            total_dots: 0,
            frame_complete: false,
            skip_odd_dot: false,
            bg_pat_lo: 0,
            bg_pat_hi: 0,
            bg_attr_lo: 0,
            bg_attr_hi: 0,
            next_nt_byte: 0,
            next_attr_bits: 0,
            next_tile_lo: 0,
            next_tile_hi: 0,
            active_sprites: [EvaluatedSprite::default(); 8],
            active_sprite_count: 0,
            next_sprites: [EvaluatedSprite::default(); 8],
            next_sprite_count: 0,
            pending_overflow_dot: u16::MAX,
            ciram: vec![0u8; 4096],
            palette_ram: [
                0x09, 0x01, 0x00, 0x01, 0x00, 0x02, 0x02, 0x0D, 0x08, 0x10, 0x08, 0x24, 0x00, 0x00,
                0x04, 0x2C, 0x09, 0x01, 0x34, 0x03, 0x00, 0x04, 0x00, 0x14, 0x08, 0x3A, 0x00, 0x02,
                0x00, 0x20, 0x2C, 0x08,
            ],
            oam: vec![0xFFu8; 256],
            framebuffer: default_framebuffer(),
        }
    }

    pub fn reset(&mut self, hard: bool) {
        self.ctrl = 0;
        self.mask = 0;
        self.io_latch = 0;
        self.read_buffer = 0;
        self.vblank_flag = false;
        self.sprite0_hit = false;
        self.sprite_overflow = false;
        self.suppress_vbl = false;
        self.nmi_line = false;
        self.t = 0;
        self.fine_x = 0;
        self.write_toggle = false;
        self.scanline = 0;
        self.dot = 0;
        self.odd_frame = false;
        self.frame_complete = false;
        self.skip_odd_dot = false;
        self.bg_pat_lo = 0;
        self.bg_pat_hi = 0;
        self.bg_attr_lo = 0;
        self.bg_attr_hi = 0;
        self.active_sprite_count = 0;
        self.next_sprite_count = 0;
        self.pending_overflow_dot = u16::MAX;
        if hard {
            self.oam_addr = 0;
            self.v = 0;
            self.frame = 0;
            self.total_dots = 0;
            self.ciram.fill(0);
            self.oam.fill(0xFF);
            self.framebuffer.fill(0);
        }
    }

    #[inline(always)]
    pub const fn pre_render_scanline(&self) -> u16 {
        match self.region {
            NesRegion::Ntsc => 261,
            NesRegion::Pal => 311,
        }
    }

    #[inline(always)]
    pub const fn total_scanlines(&self) -> u16 {
        match self.region {
            NesRegion::Ntsc => 262,
            NesRegion::Pal => 312,
        }
    }

    #[inline(always)]
    pub const fn rendering_enabled(&self) -> bool {
        (self.mask & 0x18) != 0
    }

    #[inline(always)]
    pub fn framebuffer(&self) -> &[u8] {
        &self.framebuffer
    }

    #[inline(always)]
    fn emphasis_bits(&self) -> u8 {
        let raw = (self.mask >> 5) & 0x07;
        match self.region {
            NesRegion::Ntsc => raw,
            // PAL 2C07 swaps Red (bit 0) and Green (bit 1) emphasis bits.
            NesRegion::Pal => (raw & 0x04) | ((raw & 0x01) << 1) | ((raw & 0x02) >> 1),
        }
    }

    #[inline(always)]
    fn update_nmi_line(&mut self) {
        self.nmi_line = self.vblank_flag && (self.ctrl & 0x80) != 0;
    }

    #[inline(always)]
    pub fn palette_index(addr: u16) -> usize {
        let idx = usize::from(addr & 0x1F);
        if (idx & 0x13) == 0x10 {
            idx & 0x0F
        } else {
            idx
        }
    }

    // ---- CPU Register Interface ($2000..=$2007) ----

    /// Reads a PPU register (`reg = addr & 7`) with exact hardware side effects.
    pub fn cpu_read(&mut self, reg: u8, mut cart: Option<&mut Cartridge>) -> u8 {
        match reg & 7 {
            2 => {
                // $2002 PPUSTATUS
                let mut val = self.io_latch & 0x1F;
                if self.sprite_overflow {
                    val |= 0x20;
                }
                if self.sprite0_hit {
                    val |= 0x40;
                }
                if self.vblank_flag {
                    val |= 0x80;
                }

                // Exact VBL/NMI suppression race on scanline 241 dots 0..=2:
                if self.scanline == 241 && self.dot == 0 {
                    // Reading 1 PPU dot BEFORE VBL sets: returns VBL=0 and suppresses VBL+NMI!
                    self.suppress_vbl = true;
                    val &= !0x80;
                }

                self.vblank_flag = false;
                self.write_toggle = false;
                self.update_nmi_line();
                self.io_latch = val;
                val
            }
            4 => {
                // $2004 OAMDATA (bits 2..4 of attribute byte 2 are unimplemented -> read as 0)
                let mut val = self.oam[usize::from(self.oam_addr)];
                if (self.oam_addr & 0x03) == 2 {
                    val &= 0xE3;
                }
                self.io_latch = val;
                val
            }
            7 => {
                // $2007 PPUDATA
                let addr = self.v & 0x3FFF;
                let fetched = self.read_vram_with_cart(addr, cart.as_deref_mut(), false);
                let result = if addr >= 0x3F00 {
                    // Palette read returns immediately (masked if grayscale) while updating
                    // read_buffer with the mirrored nametable byte underneath ($2F00..$2FFF)!
                    let underlying =
                        self.read_vram_with_cart(addr - 0x1000, cart.as_deref_mut(), false);
                    self.read_buffer = underlying;
                    let mut pal = self.palette_ram[Self::palette_index(addr)] & 0x3F;
                    if (self.mask & 0x01) != 0 {
                        pal &= 0x30;
                    }
                    pal | (self.io_latch & 0xC0)
                } else {
                    let buffered = self.read_buffer;
                    self.read_buffer = fetched;
                    buffered
                };

                self.increment_vram_addr(cart);
                self.io_latch = result;
                result
            }
            // Write-only registers ($2000, $2001, $2003, $2005, $2006) return PPU open bus.
            _ => self.io_latch,
        }
    }

    /// Side-effect-free PPU register peek for debugger/disassembler.
    pub fn cpu_peek(&self, reg: u8) -> u8 {
        match reg & 7 {
            2 => {
                let mut val = self.io_latch & 0x1F;
                if self.sprite_overflow {
                    val |= 0x20;
                }
                if self.sprite0_hit {
                    val |= 0x40;
                }
                if self.vblank_flag {
                    val |= 0x80;
                }
                val
            }
            4 => {
                let mut val = self.oam[usize::from(self.oam_addr)];
                if (self.oam_addr & 0x03) == 2 {
                    val &= 0xE3;
                }
                val
            }
            7 => self.read_buffer,
            _ => self.io_latch,
        }
    }

    /// Writes a PPU register (`reg = addr & 7`).
    pub fn cpu_write(&mut self, reg: u8, val: u8, mut cart: Option<&mut Cartridge>) {
        self.io_latch = val;
        match reg & 7 {
            0 => {
                // $2000 PPUCTRL
                self.ctrl = val;
                self.t = (self.t & !0x0C00) | (u16::from(val & 0x03) << 10);
                self.update_nmi_line();
            }
            1 => {
                // $2001 PPUMASK
                self.mask = val;
            }
            3 => {
                // $2003 OAMADDR
                self.oam_addr = val;
            }
            4 => {
                // $2004 OAMDATA
                let mut stored = val;
                if (self.oam_addr & 0x03) == 2 {
                    stored &= 0xE3;
                }
                self.oam[usize::from(self.oam_addr)] = stored;
                self.oam_addr = self.oam_addr.wrapping_add(1);
            }
            5 => {
                // $2005 PPUSCROLL
                if !self.write_toggle {
                    self.t = (self.t & !0x001F) | u16::from(val >> 3);
                    self.fine_x = val & 0x07;
                    self.write_toggle = true;
                } else {
                    self.t = (self.t & !0x73E0)
                        | (u16::from(val & 0x07) << 12)
                        | (u16::from(val & 0xF8) << 2);
                    self.write_toggle = false;
                }
            }
            6 => {
                // $2006 PPUADDR
                if !self.write_toggle {
                    self.t = (self.t & 0x00FF) | (u16::from(val & 0x3F) << 8);
                    self.write_toggle = true;
                } else {
                    self.t = (self.t & 0xFF00) | u16::from(val);
                    self.v = self.t;
                    self.write_toggle = false;
                    if let Some(c) = cart.as_deref_mut() {
                        c.mapper.observe_ppu_addr(self.v & 0x3FFF, self.total_dots);
                    }
                }
            }
            7 => {
                // $2007 PPUDATA
                let addr = self.v & 0x3FFF;
                self.write_vram_with_cart(addr, val, cart.as_deref_mut());
                self.increment_vram_addr(cart);
            }
            _ => {}
        }
    }

    #[inline]
    fn increment_vram_addr(&mut self, cart: Option<&mut Cartridge>) {
        let rendering_line = self.rendering_enabled()
            && (self.scanline < 240 || self.scanline == self.pre_render_scanline());
        if rendering_line {
            // Hardware quirk during active rendering: $2007 access clocks both coarse X and Y.
            self.inc_coarse_x();
            self.inc_y();
        } else {
            let inc: u16 = if (self.ctrl & 0x04) != 0 { 32 } else { 1 };
            self.v = self.v.wrapping_add(inc) & 0x7FFF;
        }
        if let Some(c) = cart {
            c.mapper.observe_ppu_addr(self.v & 0x3FFF, self.total_dots);
        }
    }

    // ---- Internal VRAM Bus ($0000..=$3FFF) ----

    #[inline]
    fn read_vram_with_cart(
        &self,
        addr: u16,
        cart: Option<&mut Cartridge>,
        is_ppu_fetch: bool,
    ) -> u8 {
        let a = addr & 0x3FFF;
        match a {
            0x0000..=0x1FFF => {
                if let Some(c) = cart {
                    let mmc5_bg = is_ppu_fetch && (self.ctrl & 0x20) != 0;
                    c.read_chr(a, &self.ciram, mmc5_bg, is_ppu_fetch)
                } else {
                    0
                }
            }
            0x2000..=0x3EFF => {
                let nt_addr = 0x2000 | (a & 0x0FFF);
                if let Some(c) = cart {
                    c.read_nametable(nt_addr, &self.ciram)
                } else {
                    self.ciram[usize::from(a & 0x07FF)]
                }
            }
            _ => self.palette_ram[Self::palette_index(a)] & 0x3F,
        }
    }

    #[inline]
    fn write_vram_with_cart(&mut self, addr: u16, val: u8, cart: Option<&mut Cartridge>) {
        let a = addr & 0x3FFF;
        match a {
            0x0000..=0x1FFF => {
                if let Some(c) = cart {
                    c.write_chr(a, val, &mut self.ciram);
                }
            }
            0x2000..=0x3EFF => {
                let nt_addr = 0x2000 | (a & 0x0FFF);
                if let Some(c) = cart {
                    c.write_nametable(nt_addr, val, &mut self.ciram);
                } else {
                    self.ciram[usize::from(a & 0x07FF)] = val;
                }
            }
            _ => {
                self.palette_ram[Self::palette_index(a)] = val & 0x3F;
            }
        }
    }

    // ---- Loopy Scroll Increments ----

    #[inline(always)]
    fn inc_coarse_x(&mut self) {
        if (self.v & 0x001F) == 31 {
            self.v &= !0x001F;
            self.v ^= 0x0400;
        } else {
            self.v += 1;
        }
    }

    #[inline(always)]
    fn inc_y(&mut self) {
        if (self.v & 0x7000) != 0x7000 {
            self.v += 0x1000;
        } else {
            self.v &= !0x7000;
            let mut y = (self.v & 0x03E0) >> 5;
            if y == 29 {
                y = 0;
                self.v ^= 0x0800;
            } else if y == 31 {
                y = 0;
            } else {
                y += 1;
            }
            self.v = (self.v & !0x03E0) | (y << 5);
        }
    }

    #[inline(always)]
    fn copy_x(&mut self) {
        self.v = (self.v & !0x041F) | (self.t & 0x041F);
    }

    #[inline(always)]
    fn copy_y(&mut self) {
        self.v = (self.v & !0x7BE0) | (self.t & 0x7BE0);
    }

    // ---- Fast Catch-Up Execution ----

    /// Advances the PPU by `dots` PPU cycles, rendering pixels and triggering VBL/NMI/MMC3/MMC5
    /// hardware events at their exact dot positions.
    pub fn step_dots(
        &mut self,
        mut dots: u32,
        mut cart: Option<&mut Cartridge>,
        palette: &NesPalette,
        present_video: bool,
    ) {
        let pre_render = self.pre_render_scanline();
        let total_lines = self.total_scanlines();

        while dots > 0 {
            let sl = self.scanline;
            let cur_dot = self.dot;

            // Fast path 1: Post-render & VBlank scanlines (240..pre_render) — zero pixel rendering!
            if sl >= 240 && sl < pre_render {
                if sl == 241 && cur_dot == 0 {
                    // Advance to dot 1
                    self.dot = 1;
                    self.total_dots += 1;
                    dots -= 1;
                    if !self.suppress_vbl {
                        self.vblank_flag = true;
                        self.update_nmi_line();
                    }
                    self.suppress_vbl = false;
                    continue;
                }
                if sl == 240 && cur_dot == 0 {
                    if let Some(c) = cart.as_deref_mut() {
                        c.mapper.notify_scanline(sl, false);
                    }
                }
                let rem_in_line = u32::from(341 - cur_dot);
                let step = dots.min(rem_in_line);
                self.dot += step as u16;
                self.total_dots += u64::from(step);
                dots -= step;
                if self.dot >= 341 {
                    self.dot = 0;
                    self.scanline += 1;
                    if self.scanline == 241 {
                        // Do not overshoot dot 1 of scanline 241 on next iteration.
                        continue;
                    }
                }
                continue;
            }

            let rendering = self.rendering_enabled();

            // Fast path 2: Rendering disabled on visible or pre-render scanline.
            if !rendering {
                if sl == pre_render && cur_dot == 0 {
                    // Exact pre-render dot 0 -> 1 clear (6820 PPU dots after VBL set at 241, 0->1).
                    self.dot = 1;
                    self.total_dots += 1;
                    dots -= 1;
                    self.vblank_flag = false;
                    self.sprite0_hit = false;
                    self.sprite_overflow = false;
                    self.suppress_vbl = false;
                    self.skip_odd_dot = false;
                    self.update_nmi_line();
                    continue;
                }
                let line_len: u16 = if sl == pre_render
                    && self.region == NesRegion::Ntsc
                    && self.odd_frame
                    && self.skip_odd_dot
                {
                    340
                } else {
                    341
                };
                let rem_in_line = u32::from(line_len.saturating_sub(cur_dot));
                if rem_in_line == 0 {
                    self.advance_scanline(total_lines, pre_render, false);
                    continue;
                }
                let step = dots.min(rem_in_line);
                let end_dot = cur_dot + step as u16;
                if sl < 240 {
                    if cur_dot == 0 {
                        if let Some(c) = cart.as_deref_mut() {
                            c.mapper.notify_scanline(sl, false);
                        }
                    }
                    if present_video {
                        let x_start = cur_dot.saturating_sub(1).min(256) as usize;
                        let x_end = end_dot.saturating_sub(1).min(256) as usize;
                        if x_start < x_end {
                            // Palette-RAM address backdrop quirk when rendering is off & v in $3F00..$3FFF.
                            let bg_color_idx = if (self.v & 0x3FFF) >= 0x3F00 {
                                self.palette_ram[Self::palette_index(self.v)] & 0x3F
                            } else {
                                self.palette_ram[0] & 0x3F
                            };
                            let masked = if (self.mask & 0x01) != 0 {
                                bg_color_idx & 0x30
                            } else {
                                bg_color_idx
                            };
                            let rgba = palette.lookup(masked, self.emphasis_bits());
                            let row_base = usize::from(sl) * NES_WIDTH * 4;
                            let slice =
                                &mut self.framebuffer[row_base + x_start * 4..row_base + x_end * 4];
                            for px in slice.chunks_exact_mut(4) {
                                px.copy_from_slice(&rgba);
                            }
                        }
                    }
                }

                self.dot = end_dot;
                self.total_dots += u64::from(step);
                dots -= step;
                if self.dot >= line_len {
                    self.advance_scanline(total_lines, pre_render, false);
                }
                continue;
            }

            // Path 3: Rendering enabled on visible scanline (0..240) or pre-render scanline.
            // Odd NTSC frames skip dot 340 on the pre-render line when BG was enabled at dot 337/338.
            let line_len: u16 = if sl == pre_render
                && self.region == NesRegion::Ntsc
                && self.odd_frame
                && self.skip_odd_dot
            {
                340
            } else {
                341
            };
            let seg_limit = if sl == pre_render && cur_dot <= 337 {
                338u16
            } else {
                line_len
            };
            let rem_in_seg = u32::from(seg_limit.saturating_sub(cur_dot));
            if rem_in_seg == 0 {
                self.advance_scanline(total_lines, pre_render, true);
                continue;
            }
            let step = dots.min(rem_in_seg);
            let target_dot = cur_dot + step as u16;

            if sl == pre_render {
                self.step_pre_render_segment(cur_dot, target_dot, cart.as_deref_mut());
            } else {
                self.step_visible_segment(
                    sl,
                    cur_dot,
                    target_dot,
                    cart.as_deref_mut(),
                    palette,
                    present_video,
                );
            }

            dots -= step;
            if self.dot >= line_len {
                self.advance_scanline(total_lines, pre_render, true);
            }
        }
    }

    #[inline]
    fn advance_scanline(&mut self, total_lines: u16, pre_render: u16, rendering: bool) {
        self.dot = 0;
        self.scanline += 1;
        if self.scanline >= total_lines {
            self.scanline = 0;
            self.frame = self.frame.wrapping_add(1);
            self.odd_frame = !self.odd_frame;
            self.frame_complete = true;
            // Scanline 0 never has sprites evaluated on pre-render line.
            self.active_sprite_count = 0;
        } else if self.scanline == pre_render {
            let _ = rendering;
        }
    }

    fn step_pre_render_segment(
        &mut self,
        start_dot: u16,
        end_dot: u16,
        mut cart: Option<&mut Cartridge>,
    ) {
        let mut d = start_dot;
        while d < end_dot {
            match d {
                0 => {
                    // Exact pre-render dot 0 -> 1 clear (6820 dots after VBL set at 241, 0->1).
                    self.vblank_flag = false;
                    self.sprite0_hit = false;
                    self.sprite_overflow = false;
                    self.suppress_vbl = false;
                    self.skip_odd_dot = false;
                    self.update_nmi_line();
                }
                4 | 252 => {
                    // Pre-render scanline still performs 32 dummy BG tile fetches (dots 1..256),
                    // driving A12 for MMC3 when BG pattern table is $1000 ($2000 bit 4 = 1)!
                    let bg_addr = if (self.ctrl & 0x10) != 0 {
                        0x1000
                    } else {
                        0x0000
                    };
                    if let Some(c) = cart.as_deref_mut() {
                        c.mapper.observe_ppu_addr(bg_addr, self.total_dots);
                    }
                }
                256 => {
                    self.inc_y();
                }
                257 => {
                    self.copy_x();
                    self.oam_addr = 0;
                    // Pre-render line clears sprites for scanline 0 and still runs dummy sprite fetches
                    // (which pulse A12 for MMC3!).
                    self.next_sprite_count = 0;
                }
                260 | 268 | 276 | 284 | 292 | 300 | 308 | 316 => {
                    if (280..=304).contains(&d) {
                        self.copy_y();
                    }
                    // Notify MMC3 A12 during dummy sprite pattern fetches on pre-render line.
                    let spr_addr = if (self.ctrl & 0x28) != 0 {
                        0x1FF0
                    } else {
                        0x0FF0
                    };
                    if let Some(c) = cart.as_deref_mut() {
                        c.mapper.observe_ppu_addr(spr_addr, self.total_dots);
                    }
                }
                280..=304 => {
                    self.copy_y();
                }
                321 | 329 => {
                    self.shift_bg_8();
                }
                324 | 332 => {
                    self.fetch_next_bg_tile(cart.as_deref_mut(), false);
                }
                328 | 336 => {
                    self.load_bg_shifters();
                    self.inc_coarse_x();
                }
                337 => {
                    // Hardware samples BG enable bit ($2001 bit 3) at dot 337/338 to decide
                    // whether odd NTSC frame skips dot 340!
                    self.skip_odd_dot = (self.mask & 0x08) != 0;
                }
                _ => {
                    // Jump cleanly over idle/intermediate dots inside pre-render scanline.
                    let next_stop = if d < 4 {
                        4
                    } else if d < 252 {
                        252
                    } else if d < 256 {
                        256
                    } else if d < 257 {
                        257
                    } else if d < 260 {
                        260
                    } else if d < 280 {
                        // Next multiple of 8 + 4 in 260..=316
                        ((d - 252) / 8 + 1) * 8 + 252
                    } else if d < 305 {
                        d + 1
                    } else if d < 308 {
                        308
                    } else if d < 316 {
                        316
                    } else if d < 321 {
                        321
                    } else if d < 324 {
                        324
                    } else if d < 328 {
                        328
                    } else if d < 329 {
                        329
                    } else if d < 332 {
                        332
                    } else if d < 336 {
                        336
                    } else if d < 337 {
                        337
                    } else {
                        end_dot
                    };
                    let jump = end_dot.min(next_stop) - d;
                    d += jump;
                    self.total_dots += u64::from(jump);
                    continue;
                }
            }

            d += 1;
            self.total_dots += 1;
        }
        self.dot = end_dot;
    }

    fn step_visible_segment(
        &mut self,
        sl: u16,
        start_dot: u16,
        end_dot: u16,
        mut cart: Option<&mut Cartridge>,
        palette: &NesPalette,
        present_video: bool,
    ) {
        let mut d = start_dot;
        let show_bg = (self.mask & 0x08) != 0;
        let show_spr = (self.mask & 0x10) != 0;
        let show_bg_left = (self.mask & 0x02) != 0;
        let show_spr_left = (self.mask & 0x04) != 0;
        let grayscale_mask = if (self.mask & 0x01) != 0 { 0x30 } else { 0x3F };
        let emp = self.emphasis_bits();
        let row_base = usize::from(sl) * NES_WIDTH * 4;
        let fine_x_bit = 0x8000u16 >> self.fine_x;

        // Check MMC5 vertical split screen config once per segment.
        let mmc5_split = cart.as_deref().and_then(|c| {
            if let Mapper::Mmc5(m) = &c.mapper {
                let (en, right, thresh, scroll, bank) = m.split_config();
                if en {
                    Some((right, thresh, scroll, bank))
                } else {
                    None
                }
            } else {
                None
            }
        });

        while d < end_dot {
            if d == 0 {
                if let Some(c) = cart.as_deref_mut() {
                    c.mapper.notify_scanline(sl, true);
                }
                // Evaluate OAM for current scanline `sl` (prepares sprites for `sl + 1` and
                // computes exact dot for sprite overflow flag).
                self.evaluate_sprites_for_scanline(sl);
                d = 1;
                self.total_dots += 1;
                continue;
            }

            if d <= 256 {
                // Trigger sprite overflow on its exact evaluation dot.
                if d == self.pending_overflow_dot {
                    self.sprite_overflow = true;
                    self.pending_overflow_dot = u16::MAX;
                }

                let x = (d - 1) as u8;

                // 1. Background pixel from 16-bit shift registers (or MMC5 vertical split override)
                let mut bg_pixel = 0u8;
                let mut bg_pal = 0u8;
                if show_bg && (show_bg_left || x >= 8) {
                    if let Some((right_side, threshold, split_scroll, split_bank)) = mmc5_split {
                        let tile_col = x >> 3;
                        let in_split = if right_side {
                            tile_col >= threshold
                        } else {
                            tile_col < threshold
                        };
                        if in_split {
                            if let Some(c) = cart.as_deref() {
                                if let Mapper::Mmc5(m) = &c.mapper {
                                    let sy = (sl + u16::from(split_scroll)) % 240;
                                    let ty = (sy >> 3) as usize;
                                    let tx = usize::from(tile_col);
                                    let nt_idx = ty * 32 + tx;
                                    let tile_id = m.exram()[nt_idx & 0x03FF];
                                    let attr_byte = m.exram()[960 + (ty >> 2) * 8 + (tx >> 2)];
                                    let attr_shift = ((ty & 2) << 1) | (tx & 2);
                                    bg_pal = (attr_byte >> attr_shift) & 0x03;
                                    let fine_y = sy & 7;
                                    let pat_addr = (u16::from(tile_id) << 4) | fine_y;
                                    let lo = c.read_chr_4k_bank(u16::from(split_bank), pat_addr);
                                    let hi =
                                        c.read_chr_4k_bank(u16::from(split_bank), pat_addr + 8);
                                    let bit = 7 - (x & 7);
                                    bg_pixel = (((hi >> bit) & 1) << 1) | ((lo >> bit) & 1);
                                }
                            }
                        } else {
                            let p0 = u8::from((self.bg_pat_lo & fine_x_bit) != 0);
                            let p1 = u8::from((self.bg_pat_hi & fine_x_bit) != 0);
                            bg_pixel = (p1 << 1) | p0;
                            if bg_pixel != 0 {
                                let a0 = u8::from((self.bg_attr_lo & fine_x_bit) != 0);
                                let a1 = u8::from((self.bg_attr_hi & fine_x_bit) != 0);
                                bg_pal = (a1 << 1) | a0;
                            }
                        }
                    } else {
                        let p0 = u8::from((self.bg_pat_lo & fine_x_bit) != 0);
                        let p1 = u8::from((self.bg_pat_hi & fine_x_bit) != 0);
                        bg_pixel = (p1 << 1) | p0;
                        if bg_pixel != 0 {
                            let a0 = u8::from((self.bg_attr_lo & fine_x_bit) != 0);
                            let a1 = u8::from((self.bg_attr_hi & fine_x_bit) != 0);
                            bg_pal = (a1 << 1) | a0;
                        }
                    }
                }

                // 2. Foreground sprite pixel evaluation (first opaque sprite wins)
                let mut spr_pixel = 0u8;
                let mut spr_pal = 0u8;
                let mut spr_behind_bg = false;
                let mut spr_is_zero = false;
                if show_spr && (show_spr_left || x >= 8) && self.active_sprite_count > 0 {
                    let count = usize::from(self.active_sprite_count);
                    for i in 0..count {
                        let sp = self.active_sprites[i];
                        if x >= sp.x && (x - sp.x) < 8 {
                            let dx = x - sp.x;
                            let bit = 7 - dx;
                            let px = (((sp.pat_hi >> bit) & 1) << 1) | ((sp.pat_lo >> bit) & 1);
                            if px != 0 {
                                spr_pixel = px;
                                spr_pal = (sp.attr & 0x03) + 4;
                                spr_behind_bg = (sp.attr & 0x20) != 0;
                                spr_is_zero = sp.is_sprite0;
                                break;
                            }
                        }
                    }
                }

                // 3. Sprite-0 Hit detection (never on x == 255!)
                if spr_is_zero && bg_pixel != 0 && spr_pixel != 0 && x != 255 {
                    self.sprite0_hit = true;
                }

                // 4. Priority multiplexer & RGBA output
                if present_video {
                    let pal_entry = match (bg_pixel != 0, spr_pixel != 0) {
                        (false, false) => 0usize,
                        (false, true) => usize::from((spr_pal << 2) | spr_pixel),
                        (true, false) => usize::from((bg_pal << 2) | bg_pixel),
                        (true, true) => {
                            if spr_behind_bg {
                                usize::from((bg_pal << 2) | bg_pixel)
                            } else {
                                usize::from((spr_pal << 2) | spr_pixel)
                            }
                        }
                    };
                    let color = self.palette_ram[pal_entry] & grayscale_mask;
                    let rgba = palette.lookup(color, emp);
                    let off = row_base + usize::from(x) * 4;
                    self.framebuffer[off..off + 4].copy_from_slice(&rgba);
                }

                // 5. Advance BG shifters by 1 pixel
                self.bg_pat_lo <<= 1;
                self.bg_pat_hi <<= 1;
                self.bg_attr_lo <<= 1;
                self.bg_attr_hi <<= 1;

                // 6. Tile fetches & scroll increments on exact 8-dot cycle boundaries
                match d & 7 {
                    4 => {
                        self.fetch_next_bg_tile(cart.as_deref_mut(), true);
                    }
                    0 => {
                        self.load_bg_shifters();
                        if d == 256 {
                            self.inc_y();
                        } else {
                            self.inc_coarse_x();
                        }
                    }
                    _ => {}
                }

                d += 1;
                self.total_dots += 1;
                continue;
            }

            // HBlank (dots 257..341)
            match d {
                257 => {
                    self.copy_x();
                    self.oam_addr = 0;
                }
                260 | 268 | 276 | 284 | 292 | 300 | 308 | 316 => {
                    let sprite_idx = usize::from((d - 260) / 8);
                    self.fetch_sprite_pattern(sl, sprite_idx, cart.as_deref_mut());
                    if d == 316 {
                        self.active_sprites = self.next_sprites;
                        self.active_sprite_count = self.next_sprite_count;
                    }
                }
                321 | 329 => {
                    self.shift_bg_8();
                }
                324 | 332 => {
                    self.fetch_next_bg_tile(cart.as_deref_mut(), true);
                }
                328 | 336 => {
                    self.load_bg_shifters();
                    self.inc_coarse_x();
                }
                _ => {
                    let next_stop = if d < 260 {
                        260
                    } else if d < 316 {
                        ((d - 252) / 8 + 1) * 8 + 252
                    } else if d < 321 {
                        321
                    } else if d < 324 {
                        324
                    } else if d < 328 {
                        328
                    } else if d < 329 {
                        329
                    } else if d < 332 {
                        332
                    } else if d < 336 {
                        336
                    } else {
                        341
                    };
                    let jump = end_dot.min(next_stop) - d;
                    d += jump;
                    self.total_dots += u64::from(jump);
                    continue;
                }
            }

            d += 1;
            self.total_dots += 1;
        }

        self.dot = end_dot;
    }

    /// Fetches the next background tile (nametable, attribute, pattern low/high) for current `v`,
    /// supporting MMC5 Extended Attributes (ExRAM Mode 1), MMC2/MMC4 CHR latches, and MMC3 A12.
    fn fetch_next_bg_tile(&mut self, cart: Option<&mut Cartridge>, visible_line: bool) {
        let v = self.v;
        let nt_addr = 0x2000 | (v & 0x0FFF);
        let attr_addr = 0x23C0 | (v & 0x0C00) | ((v >> 4) & 0x38) | ((v >> 2) & 0x07);
        let fine_y = (v >> 12) & 0x07;

        let nt_byte = if let Some(c) = cart.as_deref() {
            c.read_nametable(nt_addr, &self.ciram)
        } else {
            self.ciram[usize::from(nt_addr & 0x07FF)]
        };

        // Check MMC5 Extended Attribute Mode 1 (per-tile 4 KiB CHR bank + 2-bit palette).
        let mmc5_ex = if visible_line {
            cart.as_deref().and_then(|c| {
                if let Mapper::Mmc5(m) = &c.mapper {
                    if m.exram_mode() == 1 {
                        return Some(m.read_extended_attr(usize::from(v & 0x03FF)));
                    }
                }
                None
            })
        } else {
            None
        };

        let bg_table_base: u16 = if (self.ctrl & 0x10) != 0 {
            0x1000
        } else {
            0x0000
        };
        let pat_addr = bg_table_base | (u16::from(nt_byte) << 4) | fine_y;

        if let Some((bank_4k, ex_pal)) = mmc5_ex {
            self.next_nt_byte = nt_byte;
            self.next_attr_bits = ex_pal;
            if let Some(c) = cart.as_deref() {
                let in_4k = (u16::from(nt_byte) << 4) | fine_y;
                self.next_tile_lo = c.read_chr_4k_bank(bank_4k, in_4k);
                self.next_tile_hi = c.read_chr_4k_bank(bank_4k, in_4k + 8);
            } else {
                self.next_tile_lo = 0;
                self.next_tile_hi = 0;
            }
            return;
        }

        let attr_byte = if let Some(c) = cart.as_deref() {
            c.read_nametable(attr_addr, &self.ciram)
        } else {
            self.ciram[usize::from(attr_addr & 0x07FF)]
        };
        let shift = ((v >> 4) & 0x04) | (v & 0x02);
        self.next_nt_byte = nt_byte;
        self.next_attr_bits = (attr_byte >> shift) & 0x03;

        if let Some(c) = cart {
            c.mapper.observe_ppu_addr(pat_addr, self.total_dots);
            let mmc5_bg = (self.ctrl & 0x20) != 0;
            self.next_tile_lo = c.read_chr(pat_addr, &self.ciram, mmc5_bg, true);
            self.next_tile_hi = c.read_chr(pat_addr + 8, &self.ciram, mmc5_bg, true);
        } else {
            self.next_tile_lo = 0;
            self.next_tile_hi = 0;
        }
    }

    #[inline(always)]
    fn load_bg_shifters(&mut self) {
        self.bg_pat_lo = (self.bg_pat_lo & 0xFF00) | u16::from(self.next_tile_lo);
        self.bg_pat_hi = (self.bg_pat_hi & 0xFF00) | u16::from(self.next_tile_hi);
        let a0: u16 = if (self.next_attr_bits & 0x01) != 0 {
            0x00FF
        } else {
            0x0000
        };
        let a1: u16 = if (self.next_attr_bits & 0x02) != 0 {
            0x00FF
        } else {
            0x0000
        };
        self.bg_attr_lo = (self.bg_attr_lo & 0xFF00) | a0;
        self.bg_attr_hi = (self.bg_attr_hi & 0xFF00) | a1;
    }

    #[inline(always)]
    fn shift_bg_8(&mut self) {
        self.bg_pat_lo <<= 8;
        self.bg_pat_hi <<= 8;
        self.bg_attr_lo <<= 8;
        self.bg_attr_hi <<= 8;
    }

    /// Evaluates OAM entries on visible scanline `sl` for rendering on scanline `sl + 1`,
    /// accurately emulating the 8-sprite limit and the 2C02 diagonal sprite-overflow bug.
    fn evaluate_sprites_for_scanline(&mut self, sl: u16) {
        let sprite_h: u16 = if (self.ctrl & 0x20) != 0 { 16 } else { 8 };
        let mut count = 0usize;
        self.pending_overflow_dot = u16::MAX;

        // Hardware OAM evaluation starts from OAMADDR (typically 0) across 64 entries.
        let mut n = usize::from(self.oam_addr >> 2);
        let mut m = usize::from(self.oam_addr & 3);
        let mut eval_dot: u16 = 65;

        while n < 64 {
            let base = n * 4;
            let spr_y = u16::from(self.oam[base + m]);
            let in_range = sl >= spr_y && sl < spr_y + sprite_h;

            if count < 8 {
                if in_range {
                    let attr = self.oam[base + 2];
                    let x = self.oam[base + 3];
                    self.next_sprites[count] = EvaluatedSprite {
                        x,
                        attr,
                        pat_lo: 0, // Filled during dots 260..=316 fetch phase
                        pat_hi: 0,
                        // Store OAM index temporarily in pat_lo/pat_hi? Better: keep tile & row in pat_lo/hi!
                        is_sprite0: n == 0,
                    };
                    // Stash OAM index in `pat_lo` until `fetch_sprite_pattern` overwrites it!
                    self.next_sprites[count].pat_lo = n as u8;
                    count += 1;
                    eval_dot = eval_dot.saturating_add(8);
                } else {
                    eval_dot = eval_dot.saturating_add(2);
                }
                n += 1;
                m = 0;
            } else {
                // Already found 8 sprites: hardware diagonal OAM overflow check!
                if in_range {
                    if !self.sprite_overflow {
                        self.pending_overflow_dot = eval_dot.min(255);
                    }
                    break;
                } else {
                    // Hardware bug: increments both sprite index `n` AND byte offset `m`!
                    n += 1;
                    m = (m + 1) & 3;
                    eval_dot = eval_dot.saturating_add(2);
                }
            }
        }

        self.next_sprite_count = count as u8;
    }

    /// Fetches CHR pattern bytes for one sprite slot (`0..8`) during dots `260..=316`,
    /// driving MMC3 A12 and MMC2/MMC4 CHR latches even for dummy/empty sprite slots.
    fn fetch_sprite_pattern(&mut self, sl: u16, slot: usize, cart: Option<&mut Cartridge>) {
        let is_8x16 = (self.ctrl & 0x20) != 0;
        let sprite_h: u16 = if is_8x16 { 16 } else { 8 };

        if slot >= usize::from(self.next_sprite_count) {
            // Dummy fetch for empty sprite slot ($FF tile in active sprite table).
            let dummy_addr = if is_8x16 || (self.ctrl & 0x08) != 0 {
                0x1FF0
            } else {
                0x0FF0
            };
            if let Some(c) = cart {
                c.mapper.observe_ppu_addr(dummy_addr, self.total_dots);
                let _ = c.read_chr(dummy_addr, &self.ciram, false, true);
            }
            return;
        }

        let oam_idx = usize::from(self.next_sprites[slot].pat_lo);
        let base = oam_idx * 4;
        let spr_y = u16::from(self.oam[base]);
        let tile = self.oam[base + 1];
        let attr = self.oam[base + 2];
        let flip_v = (attr & 0x80) != 0;
        let flip_h = (attr & 0x40) != 0;

        let mut row = sl.saturating_sub(spr_y);
        if flip_v {
            row = (sprite_h - 1).saturating_sub(row);
        }

        let pat_addr = if is_8x16 {
            let table = u16::from(tile & 1) << 12;
            let top_tile = u16::from(tile & 0xFE);
            let tile_idx = if row < 8 { top_tile } else { top_tile + 1 };
            table | (tile_idx << 4) | (row & 7)
        } else {
            let table = if (self.ctrl & 0x08) != 0 {
                0x1000
            } else {
                0x0000
            };
            table | (u16::from(tile) << 4) | (row & 7)
        };

        let (mut lo, mut hi) = if let Some(c) = cart {
            c.mapper.observe_ppu_addr(pat_addr, self.total_dots);
            (
                c.read_chr(pat_addr, &self.ciram, false, true),
                c.read_chr(pat_addr + 8, &self.ciram, false, true),
            )
        } else {
            (0, 0)
        };

        if flip_h {
            lo = lo.reverse_bits();
            hi = hi.reverse_bits();
        }
        self.next_sprites[slot].pat_lo = lo;
        self.next_sprites[slot].pat_hi = hi;
    }

    /// Reconstructs a 256×128 RGBA pattern table atlas (`$0000..$0FFF` left, `$1000..$1FFF` right)
    /// for [`wasmulator_core_api::VideoDebugSnapshot`].
    pub fn render_pattern_atlas(&self, cart: Option<&Cartridge>, palette: &NesPalette) -> Vec<u8> {
        let width = 256usize;
        let height = 128usize;
        let mut rgba = vec![0u8; width * height * 4];
        let emp = self.emphasis_bits();
        let colors = [
            palette.lookup(self.palette_ram[0] & 0x3F, emp),
            palette.lookup(self.palette_ram[1] & 0x3F, emp),
            palette.lookup(self.palette_ram[2] & 0x3F, emp),
            palette.lookup(self.palette_ram[3] & 0x3F, emp),
        ];

        for table in 0..2usize {
            for tile_y in 0..16usize {
                for tile_x in 0..16usize {
                    let tile_idx = tile_y * 16 + tile_x;
                    let base_addr = (table as u16 * 0x1000) + (tile_idx as u16 * 16);
                    for row in 0..8usize {
                        let (lo, hi) = if let Some(c) = cart {
                            (
                                c.peek_chr(base_addr + row as u16, &self.ciram, false),
                                c.peek_chr(base_addr + row as u16 + 8, &self.ciram, false),
                            )
                        } else {
                            (0, 0)
                        };
                        let py = tile_y * 8 + row;
                        for col in 0..8usize {
                            let bit = 7 - col;
                            let px_val = (((hi >> bit) & 1) << 1) | ((lo >> bit) & 1);
                            let px = table * 128 + tile_x * 8 + col;
                            let off = (py * width + px) * 4;
                            rgba[off..off + 4].copy_from_slice(&colors[usize::from(px_val)]);
                        }
                    }
                }
            }
        }
        rgba
    }
}
