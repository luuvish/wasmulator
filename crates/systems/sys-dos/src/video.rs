// SPDX-License-Identifier: MIT
//! Complete clean-room IBM PC CGA, EGA, Register-Accurate VGA, and SVGA VESA VBE 2.0
//! video subsystem (`#![forbid(unsafe_code)]`, zero `dyn` in hot render loops):
//! - **CGA (`$3D8/$3D9`, Motorola 6845 CRTC)**: `320×200` 4-color, `640×200` 2-color,
//!   tweaked `160×100` text, and optional mathematical **NTSC Composite Artifact-Color Decoder**
//!   (YIQ phase demodulation across 4-dot colorburst cycles).
//! - **EGA**: `320×200` & `640×350` 16-of-64 planar graphics with 6-bit EGA palette registers.
//! - **Register-Accurate VGA**: Sequencer (`$3C4/$3C5`), CRTC (`$3D4/$3D5`), Graphics Controller
//!   (`$3CE/$3CF`, Write Modes 0–3, Read Modes 0–1, 4×8-bit Latches, Barrel Shifter/ALU, Bit Mask),
//!   Attribute Controller (`$3C0/$3C1`, Horizontal Pel Panning `AR13`), 18-bit DAC (`$3C6..$3C9`),
//!   **Mode 13h (`320×200` 256-color)**, **Unchained Mode X (`320×240`, page flipping, split-screen
//!   Line Compare `CR18`, smooth pel panning)**, **`640×480` 16-color planar**, and **`80×25` text**
//!   using our clean-room CP437 8×8/8×14/8×16 bitmap font loaded into VGA Plane 2 (with full
//!   guest soft-font override support).
//! - **SVGA VESA VBE 2.0**: Bochs/VBE-compatible I/O ports (`$01CE/$01CF`) + `INT 10h AX=4Fxxh`,
//!   `4 MiB` VRAM, 64 KiB banked window & Linear Framebuffer (`0xE000_0000`) up to `640×480` and
//!   `800×600` 256-color / 16-bit / 32-bit modes.

use serde::{Deserialize, Serialize};

use crate::cp437_font::{glyph_8x14, glyph_8x16, glyph_8x8};
use crate::profile::{DOS_DISPLAY_MAX_HEIGHT, DOS_DISPLAY_MAX_WIDTH};

/// Total SVGA VRAM (`4 MiB`), with first `256 KiB` interleaved as 4×64 KiB VGA planes
/// (`idx = (plane_offset << 2) | plane`, making Chain-4 Mode 13h linear `vram[addr]`!).
pub const DOS_VRAM_BYTES: usize = 4 * 1024 * 1024;
/// Granularity of sparse VRAM SaveState chunk tracking (`64 KiB` × `64` = `4 MiB`).
pub const VRAM_CHUNK_BYTES: usize = 64 * 1024;
/// Physical base address of the SVGA VESA VBE 2.0 Linear Framebuffer (LFB).
pub const VBE_LFB_PHYS_BASE: u32 = 0xE000_0000;
/// Maximum RGBA8888 framebuffer byte capacity (`800 × 600 × 4 = 1,920,000 B`).
pub const DOS_FB_MAX_BYTES: usize =
    (DOS_DISPLAY_MAX_WIDTH as usize) * (DOS_DISPLAY_MAX_HEIGHT as usize) * 4;

/// Active high-level video rendering mode resolved from registers / VBE.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum VideoModeKind {
    Text80x25,
    Text40x25,
    Cga320x200,
    Cga640x200,
    EgaVgaPlanar16,
    VgaMode13h,
    VgaModeX,
    VbeLinear,
}

/// Compact serializable SaveState snapshot of [`DosVideo`] registers (excluding `4 MiB` VRAM
/// and host RGBA framebuffer which are serialized sparsely / re-rendered on load).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DosVideoState {
    pub misc_out: u8,
    pub feature_ctrl: u8,
    pub seq_idx: u8,
    pub seq_regs: [u8; 8],
    pub crtc_idx: u8,
    pub crtc_regs: [u8; 32],
    pub gc_idx: u8,
    pub gc_regs: [u8; 16],
    pub gc_latches: [u8; 4],
    pub attr_idx: u8,
    pub attr_flip_flop: bool,
    pub attr_regs: [u8; 32],
    pub dac_mask: u8,
    pub dac_write_idx: u8,
    pub dac_read_idx: u8,
    pub dac_sub: u8,
    pub dac_state: u8,
    pub dac_rgb6: Vec<u8>, // 256 * 3 = 768 bytes (6-bit VGA DAC values)
    pub cga_mode_ctrl: u8,
    pub cga_color_sel: u8,
    pub cga_composite: bool,
    pub vbe_idx: u16,
    pub vbe_regs: [u16; 16],
    pub vbe_mode: u16,
    pub bios_mode: u8,
    pub in_vblank: bool,
    pub in_hblank: bool,
    pub blink_counter: u32,
    pub vram_touched: u64,
}

/// Complete CGA / EGA / VGA / SVGA VESA VBE 2.0 video engine.
pub struct DosVideo {
    /// Unified `4 MiB` VRAM:
    /// - Standard VGA/EGA/CGA uses `0..262_144` interleaved `(offset << 2) | plane`
    /// - SVGA VBE 2.0 uses linear `0..4_194_304` (banked `$A0000` or LFB `0xE000_0000`)
    pub vram: Vec<u8>,
    /// Bitset of modified 64 KiB VRAM chunks (`64` chunks = `4 MiB`) for fast SaveStates.
    pub vram_touched: u64,
    /// Pre-allocated RGBA8888 output framebuffer (up to `800 × 600`).
    pub framebuffer: Vec<u8>,
    pub active_width: u16,
    pub active_height: u16,

    // VGA Core Registers
    pub misc_out: u8,
    pub feature_ctrl: u8,
    pub seq_idx: u8,
    pub seq_regs: [u8; 8],
    pub crtc_idx: u8,
    pub crtc_regs: [u8; 32],
    pub gc_idx: u8,
    pub gc_regs: [u8; 16],
    pub gc_latches: [u8; 4],
    pub attr_idx: u8,
    pub attr_flip_flop: bool,
    pub attr_regs: [u8; 32],

    // 18-bit VGA DAC (256 entries × 6-bit RGB + expanded 8-bit LUT)
    pub dac_mask: u8,
    pub dac_write_idx: u8,
    pub dac_read_idx: u8,
    pub dac_sub: u8,
    pub dac_state: u8,
    pub dac_rgb6: [[u8; 3]; 256],
    pub dac_rgba: [[u8; 4]; 256],

    // CGA Registers & Composite Option
    pub cga_mode_ctrl: u8,
    pub cga_color_sel: u8,
    pub cga_composite: bool,

    // SVGA VESA VBE 2.0 (Bochs VBE DISPI compatible + INT 10h 4Fxxh)
    pub vbe_idx: u16,
    pub vbe_regs: [u16; 16],
    pub vbe_mode: u16,
    pub bios_mode: u8,

    // Timing & Cursor Blink
    pub in_vblank: bool,
    pub in_hblank: bool,
    pub blink_counter: u32,
}

/// VBE DISPI register indices (`$01CE` / `$01CF`).
pub mod vbe_reg {
    pub const ID: usize = 0;
    pub const XRES: usize = 1;
    pub const YRES: usize = 2;
    pub const BPP: usize = 3;
    pub const ENABLE: usize = 4;
    pub const BANK: usize = 5;
    pub const VIRT_WIDTH: usize = 6;
    pub const VIRT_HEIGHT: usize = 7;
    pub const X_OFFSET: usize = 8;
    pub const Y_OFFSET: usize = 9;
}

impl Default for DosVideo {
    fn default() -> Self {
        Self::new(false)
    }
}

impl DosVideo {
    pub fn new(cga_composite: bool) -> Self {
        let mut vid = Self {
            vram: vec![0u8; DOS_VRAM_BYTES],
            vram_touched: 0,
            framebuffer: vec![0u8; DOS_FB_MAX_BYTES],
            active_width: 640,
            active_height: 400,
            misc_out: 0x67,
            feature_ctrl: 0,
            seq_idx: 0,
            seq_regs: [0; 8],
            crtc_idx: 0,
            crtc_regs: [0; 32],
            gc_idx: 0,
            gc_regs: [0; 16],
            gc_latches: [0; 4],
            attr_idx: 0,
            attr_flip_flop: false,
            attr_regs: [0; 32],
            dac_mask: 0xFF,
            dac_write_idx: 0,
            dac_read_idx: 0,
            dac_sub: 0,
            dac_state: 0,
            dac_rgb6: [[0; 3]; 256],
            dac_rgba: [[0, 0, 0, 0xFF]; 256],
            cga_mode_ctrl: 0x29,
            cga_color_sel: 0x30,
            cga_composite,
            vbe_idx: 0,
            vbe_regs: [0; 16],
            vbe_mode: 0,
            bios_mode: 0x03,
            in_vblank: false,
            in_hblank: false,
            blink_counter: 0,
        };
        vid.reset();
        vid
    }

    pub fn reset(&mut self) {
        self.vram.fill(0);
        self.vram_touched = 0;
        self.framebuffer.fill(0);
        self.vbe_idx = 0;
        self.vbe_regs = [0; 16];
        self.vbe_regs[vbe_reg::ID] = 0xB0C5;
        self.vbe_mode = 0;
        self.in_vblank = false;
        self.in_hblank = false;
        self.blink_counter = 0;
        self.init_default_vga_palette();
        self.set_bios_mode(0x03, true);
    }

    /// Initializes the standard 256-entry 18-bit VGA DAC palette (16 CGA/EGA colors,
    /// 16 grayscale ramp, and 216 HSV/RGB color cube matching standard VGA BIOS defaults).
    pub fn init_default_vga_palette(&mut self) {
        const EGA16: [[u8; 3]; 16] = [
            [0x00, 0x00, 0x00],
            [0x00, 0x00, 0x2A],
            [0x00, 0x2A, 0x00],
            [0x00, 0x2A, 0x2A],
            [0x2A, 0x00, 0x00],
            [0x2A, 0x00, 0x2A],
            [0x2A, 0x15, 0x00],
            [0x2A, 0x2A, 0x2A],
            [0x15, 0x15, 0x15],
            [0x15, 0x15, 0x3F],
            [0x15, 0x3F, 0x15],
            [0x15, 0x3F, 0x3F],
            [0x3F, 0x15, 0x15],
            [0x3F, 0x15, 0x3F],
            [0x3F, 0x3F, 0x15],
            [0x3F, 0x3F, 0x3F],
        ];
        for (i, rgb) in EGA16.iter().enumerate() {
            self.set_dac_rgb6(i as u8, rgb[0], rgb[1], rgb[2]);
        }
        // 16..31: grayscale ramp
        for i in 0..16u8 {
            let v = ((u16::from(i) * 63) / 15) as u8;
            self.set_dac_rgb6(16 + i, v, v, v);
        }
        // 32..247: 3×3×24 vivid VGA 256-color wheel (saturated / mid / dark × 3 sat levels)
        let mut idx = 32usize;
        for bright in 0..3u8 {
            let hi = match bright {
                0 => 63u8,
                1 => 45u8,
                _ => 28u8,
            };
            for sat in 0..3u8 {
                let lo = match sat {
                    0 => 0u8,
                    1 => hi / 2,
                    _ => (hi * 3) / 4,
                };
                for h in 0..24u8 {
                    let sector = h / 4;
                    let frac = h % 4;
                    let up = lo + ((u16::from(hi - lo) * u16::from(frac)) / 4) as u8;
                    let dn = hi - ((u16::from(hi - lo) * u16::from(frac)) / 4) as u8;
                    let (r, g, b) = match sector {
                        0 => (lo, up, hi),
                        1 => (lo, hi, dn),
                        2 => (up, hi, lo),
                        3 => (hi, dn, lo),
                        4 => (hi, lo, up),
                        _ => (dn, lo, hi),
                    };
                    if idx < 256 {
                        self.set_dac_rgb6(idx as u8, r, g, b);
                        idx += 1;
                    }
                }
            }
        }
        while idx < 256 {
            self.set_dac_rgb6(idx as u8, 0, 0, 0);
            idx += 1;
        }
    }

    #[inline]
    pub fn set_dac_rgb6(&mut self, index: u8, r6: u8, g6: u8, b6: u8) {
        let r6 = r6 & 0x3F;
        let g6 = g6 & 0x3F;
        let b6 = b6 & 0x3F;
        let i = usize::from(index);
        self.dac_rgb6[i] = [r6, g6, b6];
        self.dac_rgba[i] = [
            (r6 << 2) | (r6 >> 4),
            (g6 << 2) | (g6 >> 4),
            (b6 << 2) | (b6 >> 4),
            0xFF,
        ];
    }

    /// Loads our clean-room CP437 8×8, 8×14, or 8×16 font into VGA Plane 2 character block `block` (`0..8`)
    /// using the authentic IBM VGA `SR03` Plane 2 block offset map (`((idx & 3) * 16384) + ((idx >> 2) * 8192)`).
    pub fn load_cp437_font_to_plane2(&mut self, char_height: u8, block: u8) {
        let block_base = vga_font_block_offset(block);
        for ch in 0..256usize {
            let glyph_off = block_base + ch * 32;
            match char_height {
                8 => {
                    let g = glyph_8x8(ch as u8);
                    for (row, &bits) in g.iter().enumerate() {
                        self.write_vga_plane_byte(2, glyph_off + row, bits);
                    }
                }
                14 => {
                    let g = glyph_8x14(ch as u8);
                    for (row, &bits) in g.iter().enumerate() {
                        self.write_vga_plane_byte(2, glyph_off + row, bits);
                    }
                }
                _ => {
                    let g = glyph_8x16(ch as u8);
                    for (row, &bits) in g.iter().enumerate() {
                        self.write_vga_plane_byte(2, glyph_off + row, bits);
                    }
                }
            }
        }
    }

    #[inline]
    fn mark_vram_touched(&mut self, addr: usize) {
        let chunk = addr / VRAM_CHUNK_BYTES;
        if chunk < 64 {
            self.vram_touched |= 1u64 << chunk;
        }
    }

    #[inline]
    pub fn read_vga_plane_byte(&self, plane: usize, offset: usize) -> u8 {
        let idx = ((offset & 0xFFFF) << 2) | (plane & 3);
        self.vram[idx]
    }

    #[inline]
    pub fn write_vga_plane_byte(&mut self, plane: usize, offset: usize, val: u8) {
        let idx = ((offset & 0xFFFF) << 2) | (plane & 3);
        self.vram[idx] = val;
        self.mark_vram_touched(idx);
    }

    /// Configures all VGA/CGA/EGA registers cleanly for a standard BIOS video mode (`INT 10h AH=00h`).
    pub fn set_bios_mode(&mut self, mode: u8, clear_vram: bool) {
        let mode_num = mode & 0x7F;
        self.bios_mode = mode_num;
        self.vbe_regs[vbe_reg::ENABLE] = 0;
        self.vbe_mode = 0;
        self.attr_flip_flop = false;
        self.dac_mask = 0xFF;

        if clear_vram {
            self.vram[..256 * 1024].fill(0);
            self.vram_touched &= !0x0F;
        }

        // Standard 16-color Attribute Controller identity palette mapping
        for i in 0..16 {
            self.attr_regs[i] = i as u8;
        }
        self.attr_regs[0x11] = 0x00; // overscan
        self.attr_regs[0x12] = 0x0F; // color plane enable
        self.attr_regs[0x13] = 0x00; // horizontal pel pan = 0
        self.attr_regs[0x14] = 0x00; // color select
        self.gc_regs = [0; 16];
        self.gc_regs[8] = 0xFF; // Bit mask = all bits
        self.crtc_regs = [0; 32];
        self.crtc_regs[0x18] = 0xFF; // Line Compare = 0x3FF (disabled)
        self.crtc_regs[0x07] = 0x1F;
        self.crtc_regs[0x09] = 0x4F; // bit 6 = Line Compare bit 9

        match mode_num {
            0x00 | 0x01 => {
                // 40x25 Text
                self.misc_out = 0x67;
                self.seq_regs[2] = 0x03; // planes 0,1
                self.seq_regs[3] = 0x00;
                self.seq_regs[4] = 0x02; // odd/even
                self.gc_regs[5] = 0x10;
                self.gc_regs[6] = 0x0E; // $B8000 text
                self.attr_regs[0x10] = 0x0C; // text + blink
                self.crtc_regs[0x01] = 39;
                self.crtc_regs[0x09] = 0x4F; // 16 scanlines/char
                self.crtc_regs[0x0A] = 0x0D;
                self.crtc_regs[0x0B] = 0x0E;
                self.crtc_regs[0x12] = 0x8F; // 400 lines
                self.crtc_regs[0x13] = 20;
                self.cga_mode_ctrl = 0x28;
                self.load_cp437_font_to_plane2(16, 0);
                self.active_width = 320;
                self.active_height = 400;
            }
            0x02 | 0x03 | 0x07 => {
                // 80x25 Color/Mono Text (640x400 with 8x16 CP437 font)
                self.misc_out = 0x67;
                self.seq_regs[2] = 0x03;
                self.seq_regs[3] = 0x00;
                self.seq_regs[4] = 0x02;
                self.gc_regs[5] = 0x10;
                self.gc_regs[6] = if mode_num == 0x07 { 0x0A } else { 0x0E };
                self.attr_regs[0x10] = 0x0C;
                self.crtc_regs[0x01] = 79;
                self.crtc_regs[0x09] = 0x4F; // 16 scanlines/char
                self.crtc_regs[0x0A] = 0x0D;
                self.crtc_regs[0x0B] = 0x0E;
                self.crtc_regs[0x12] = 0x8F;
                self.crtc_regs[0x13] = 40;
                self.cga_mode_ctrl = 0x29;
                self.load_cp437_font_to_plane2(16, 0);
                if clear_vram {
                    for cell in 0..(80 * 25) {
                        self.write_vga_plane_byte(0, cell, b' ');
                        self.write_vga_plane_byte(1, cell, 0x07);
                    }
                }
                self.active_width = 640;
                self.active_height = 400;
            }
            0x04 | 0x05 => {
                // CGA 320x200 4-color
                self.misc_out = 0x63;
                self.seq_regs[2] = 0x03;
                self.seq_regs[4] = 0x02;
                self.gc_regs[5] = 0x30;
                self.gc_regs[6] = 0x0F; // $B8000 graphics
                self.attr_regs[0x10] = 0x01;
                self.crtc_regs[0x01] = 39;
                self.crtc_regs[0x12] = 0xC7; // 200 lines
                self.crtc_regs[0x13] = 20;
                self.cga_mode_ctrl = if mode_num == 0x05 { 0x0E } else { 0x0A };
                self.cga_color_sel = 0x30; // Palette 1 bright (Cyan/Magenta/White)
                self.active_width = 320;
                self.active_height = 200;
            }
            0x06 => {
                // CGA 640x200 2-color (16-color under NTSC composite!)
                self.misc_out = 0x63;
                self.seq_regs[2] = 0x01;
                self.seq_regs[4] = 0x06;
                self.gc_regs[5] = 0x00;
                self.gc_regs[6] = 0x0F; // $B8000 graphics
                self.attr_regs[0x10] = 0x01;
                self.crtc_regs[0x01] = 79;
                self.crtc_regs[0x12] = 0xC7;
                self.crtc_regs[0x13] = 40;
                self.cga_mode_ctrl = 0x1A; // 640x200 hires graphics + video enable
                self.cga_color_sel = 0x0F; // Bright white foreground
                self.active_width = 640;
                self.active_height = 200;
            }
            0x0D => {
                // EGA 320x200 16-color planar ($A0000)
                self.misc_out = 0x63;
                self.seq_regs[2] = 0x0F;
                self.seq_regs[4] = 0x06; // planar (no odd/even, no chain4)
                self.gc_regs[5] = 0x00;
                self.gc_regs[6] = 0x05; // $A0000 64K graphics
                self.attr_regs[0x10] = 0x01;
                self.crtc_regs[0x01] = 39;
                self.crtc_regs[0x09] = 0xC0; // double scan -> 200 lines
                self.crtc_regs[0x12] = 0x8F;
                self.crtc_regs[0x13] = 20;
                self.active_width = 320;
                self.active_height = 200;
            }
            0x0E => {
                // EGA 640x200 16-color planar ($A0000)
                self.misc_out = 0x63;
                self.seq_regs[2] = 0x0F;
                self.seq_regs[4] = 0x06;
                self.gc_regs[5] = 0x00;
                self.gc_regs[6] = 0x05;
                self.attr_regs[0x10] = 0x01;
                self.crtc_regs[0x01] = 79;
                self.crtc_regs[0x09] = 0xC0;
                self.crtc_regs[0x12] = 0x8F;
                self.crtc_regs[0x13] = 40;
                self.active_width = 640;
                self.active_height = 200;
            }
            0x10 => {
                // EGA 640x350 16-color planar ($A0000)
                self.misc_out = 0xA3;
                self.seq_regs[2] = 0x0F;
                self.seq_regs[4] = 0x06;
                self.gc_regs[5] = 0x00;
                self.gc_regs[6] = 0x05;
                self.attr_regs[0x10] = 0x01;
                self.crtc_regs[0x01] = 79;
                self.crtc_regs[0x07] = 0x1F;
                self.crtc_regs[0x09] = 0x40;
                self.crtc_regs[0x12] = 0x5D; // 349 -> 350 lines
                self.crtc_regs[0x13] = 40;
                self.active_width = 640;
                self.active_height = 350;
            }
            0x11 | 0x12 => {
                // VGA 640x480 2-color / 16-color planar ($A0000)
                self.misc_out = 0xE3;
                self.seq_regs[2] = 0x0F;
                self.seq_regs[4] = 0x06;
                self.gc_regs[5] = 0x00;
                self.gc_regs[6] = 0x05;
                self.attr_regs[0x10] = 0x01;
                self.crtc_regs[0x01] = 79;
                self.crtc_regs[0x07] = 0x1F; // bit 1 = VDE bit 8 -> 256+223+1 = 480
                self.crtc_regs[0x09] = 0x40;
                self.crtc_regs[0x12] = 0xDF; // 479 -> 480 lines
                self.crtc_regs[0x13] = 40;
                self.active_width = 640;
                self.active_height = 480;
            }
            0x13 => {
                // VGA Mode 13h: 320x200 256-color Chain-4 linear ($A0000)
                self.misc_out = 0x63;
                self.seq_regs[2] = 0x0F;
                self.seq_regs[4] = 0x0E; // Chain-4 + Extended Memory + No Odd/Even
                self.gc_regs[5] = 0x40; // 256-color shift
                self.gc_regs[6] = 0x05; // $A0000 64K graphics
                self.attr_regs[0x10] = 0x41; // 256-color graphics
                self.crtc_regs[0x01] = 39;
                self.crtc_regs[0x07] = 0x1F;
                self.crtc_regs[0x09] = 0x41; // Max scanline = 1 (double scan 200->400)
                self.crtc_regs[0x12] = 0x8F; // 400 scanlines
                self.crtc_regs[0x13] = 40; // 320 bytes / 8 = 40
                self.crtc_regs[0x14] = 0x40; // DW mode
                self.crtc_regs[0x17] = 0xA3;
                self.active_width = 320;
                self.active_height = 200;
            }
            _ => {
                // Fallback to 80x25 text
                self.set_bios_mode(0x03, clear_vram);
            }
        }
    }

    /// Configures a clean-room SVGA VESA VBE 2.0 mode (`0x100`, `0x101`, `0x103`, `0x111`, `0x112`, etc.).
    pub fn set_vbe_mode(&mut self, mode: u16, clear_vram: bool) -> bool {
        let m = mode & 0x01FF;
        let Some((w, h, bpp)) = vbe_mode_geometry(m) else {
            return false;
        };
        self.vbe_mode = m;
        self.vbe_regs[vbe_reg::XRES] = w;
        self.vbe_regs[vbe_reg::YRES] = h;
        self.vbe_regs[vbe_reg::BPP] = bpp;
        self.vbe_regs[vbe_reg::VIRT_WIDTH] = w;
        self.vbe_regs[vbe_reg::VIRT_HEIGHT] = h;
        self.vbe_regs[vbe_reg::X_OFFSET] = 0;
        self.vbe_regs[vbe_reg::Y_OFFSET] = 0;
        self.vbe_regs[vbe_reg::BANK] = 0;
        self.vbe_regs[vbe_reg::ENABLE] = 0x0041; // VBE_DISPI_ENABLED | LFB_ENABLED
        self.active_width = w;
        self.active_height = h;
        if clear_vram {
            let bytes = usize::from(w) * usize::from(h) * usize::from(bpp.div_ceil(8));
            self.vram[..bytes.min(DOS_VRAM_BYTES)].fill(0);
        }
        true
    }

    #[inline]
    pub const fn is_vbe_enabled(&self) -> bool {
        (self.vbe_regs[vbe_reg::ENABLE] & 0x0001) != 0
            && self.vbe_regs[vbe_reg::XRES] > 0
            && self.vbe_regs[vbe_reg::YRES] > 0
    }

    /// Returns `true` when active video timing is ~70.086 Hz (VGA 400-line text / Mode 13h).
    #[inline]
    pub const fn is_70hz_mode(&self) -> bool {
        !self.is_vbe_enabled() && matches!(self.bios_mode, 0x00..=0x03 | 0x07 | 0x13)
    }

    /// Determines current rendering mode directly from live VGA/CGA/VBE hardware registers!
    pub fn resolved_mode(&self) -> VideoModeKind {
        if self.is_vbe_enabled() {
            return VideoModeKind::VbeLinear;
        }
        let is_cga_aperture = ((self.gc_regs[6] >> 2) & 0x03) == 3;
        let is_256 = (self.attr_regs[0x10] & 0x40) != 0 || (self.gc_regs[5] & 0x40) != 0;
        let is_gfx = (self.gc_regs[6] & 0x01) != 0
            || (self.attr_regs[0x10] & 0x01) != 0
            || (is_cga_aperture && !is_256 && (self.cga_mode_ctrl & 0x02) != 0);
        if !is_gfx {
            return if self.crtc_regs[0x01] <= 45 {
                VideoModeKind::Text40x25
            } else {
                VideoModeKind::Text80x25
            };
        }
        if is_256 {
            let chain4 = (self.seq_regs[4] & 0x08) != 0;
            return if chain4 {
                VideoModeKind::VgaMode13h
            } else {
                VideoModeKind::VgaModeX
            };
        }
        // CGA memory map ($B8000 = gc_regs[6] bits 3..2 == 3)
        if is_cga_aperture {
            if (self.cga_mode_ctrl & 0x10) != 0 {
                return VideoModeKind::Cga640x200;
            }
            return VideoModeKind::Cga320x200;
        }
        VideoModeKind::EgaVgaPlanar16
    }

    /// Resolves a 4-bit 16-color attribute/pixel index through `AR00..0F`, `AR10` bit 7 (`P54S`),
    /// `AR14` Color Select (`C76`/`C54`), and `dac_mask` into an 8-bit VGA DAC palette index.
    #[inline]
    fn resolve_vga_16color_dac_idx(&self, color4: usize) -> usize {
        let pal = self.attr_regs[color4 & 0x0F];
        let c76 = (self.attr_regs[0x14] & 0x0C) << 4;
        let low6 = if (self.attr_regs[0x10] & 0x80) != 0 {
            ((self.attr_regs[0x14] & 0x03) << 4) | (pal & 0x0F)
        } else {
            pal & 0x3F
        };
        usize::from((c76 | low6) & self.dac_mask)
    }

    /// Computes active VGA vertical display end scanlines from CRTC `CR12` + `CR07` overflow.
    #[inline]
    fn crtc_vde_lines(&self) -> u16 {
        let low = u16::from(self.crtc_regs[0x12]);
        let b8 = u16::from((self.crtc_regs[0x07] >> 1) & 1) << 8;
        let b9 = u16::from((self.crtc_regs[0x07] >> 6) & 1) << 9;
        (low | b8 | b9) + 1
    }

    /// Computes active VGA split-screen Line Compare scanline from `CR18`, `CR07` bit 4, `CR09` bit 6.
    #[inline]
    fn crtc_line_compare(&self) -> u16 {
        let low = u16::from(self.crtc_regs[0x18]);
        let b8 = u16::from((self.crtc_regs[0x07] >> 4) & 1) << 8;
        let b9 = u16::from((self.crtc_regs[0x09] >> 6) & 1) << 9;
        low | b8 | b9
    }

    /// Computes CRTC Start Address (`CR0C` << 8 | `CR0D`).
    #[inline]
    fn crtc_start_addr(&self) -> usize {
        (usize::from(self.crtc_regs[0x0C]) << 8) | usize::from(self.crtc_regs[0x0D])
    }

    // ========================================================================
    // Register I/O ($3B0..=$3DF, VBE $01CE/$01CF)
    // ========================================================================

    pub fn read_port(&mut self, port: u16) -> u8 {
        match port {
            0x3C0 => self.attr_idx,
            0x3C1 => self.attr_regs[usize::from(self.attr_idx & 0x1F)],
            0x3C2 => 0x10, // Input Status 0 (switch sense)
            0x3C4 => self.seq_idx,
            0x3C5 => self.seq_regs[usize::from(self.seq_idx & 0x07)],
            0x3C6 => self.dac_mask,
            0x3C7 => self.dac_state,
            0x3C8 => self.dac_write_idx,
            0x3C9 => {
                let c = self.dac_rgb6[usize::from(self.dac_read_idx)][usize::from(self.dac_sub)];
                self.dac_sub += 1;
                if self.dac_sub >= 3 {
                    self.dac_sub = 0;
                    self.dac_read_idx = self.dac_read_idx.wrapping_add(1);
                }
                c
            }
            0x3CA => self.feature_ctrl,
            0x3CC => self.misc_out,
            0x3CE => self.gc_idx,
            0x3CF => self.gc_regs[usize::from(self.gc_idx & 0x0F)],
            0x3B4 | 0x3D4 => self.crtc_idx,
            0x3B5 | 0x3D5 => self.crtc_regs[usize::from(self.crtc_idx & 0x1F)],
            0x3D8 => self.cga_mode_ctrl,
            0x3D9 => self.cga_color_sel,
            0x3BA | 0x3DA => {
                // Reading Input Status 1 resets Attribute Controller flip-flop to index mode
                self.attr_flip_flop = false;
                // Deterministic toggle of Display Enable (bit 0) so HBlank polling loops advance
                self.in_hblank = !self.in_hblank;
                let mut st = 0u8;
                if self.in_hblank || self.in_vblank {
                    st |= 0x01;
                }
                if self.in_vblank {
                    st |= 0x08;
                }
                st
            }
            _ => 0xFF,
        }
    }

    pub fn write_port(&mut self, port: u16, val: u8) {
        match port {
            0x3C0 => {
                if !self.attr_flip_flop {
                    self.attr_idx = val;
                } else {
                    let idx = usize::from(self.attr_idx & 0x1F);
                    self.attr_regs[idx] = val;
                }
                self.attr_flip_flop = !self.attr_flip_flop;
            }
            0x3C2 => self.misc_out = val,
            0x3C4 => self.seq_idx = val,
            0x3C5 => {
                let idx = usize::from(self.seq_idx & 0x07);
                self.seq_regs[idx] = val;
            }
            0x3C6 => self.dac_mask = val,
            0x3C7 => {
                self.dac_read_idx = val;
                self.dac_sub = 0;
                self.dac_state = 0x03;
            }
            0x3C8 => {
                self.dac_write_idx = val;
                self.dac_sub = 0;
                self.dac_state = 0x00;
            }
            0x3C9 => {
                let idx = usize::from(self.dac_write_idx);
                let sub = usize::from(self.dac_sub);
                self.dac_rgb6[idx][sub] = val & 0x3F;
                self.dac_sub += 1;
                if self.dac_sub >= 3 {
                    let [r6, g6, b6] = self.dac_rgb6[idx];
                    self.set_dac_rgb6(self.dac_write_idx, r6, g6, b6);
                    self.dac_sub = 0;
                    self.dac_write_idx = self.dac_write_idx.wrapping_add(1);
                }
            }
            0x3CE => self.gc_idx = val,
            0x3CF => {
                let idx = usize::from(self.gc_idx & 0x0F);
                self.gc_regs[idx] = val;
            }
            0x3B4 | 0x3D4 => self.crtc_idx = val,
            0x3B5 | 0x3D5 => {
                let idx = usize::from(self.crtc_idx & 0x1F);
                // Protect CR00..CR07 when CR11 bit 7 is set (except CR07 bit 4 = Line Compare!)
                if idx <= 7 && (self.crtc_regs[0x11] & 0x80) != 0 {
                    if idx == 7 {
                        self.crtc_regs[7] = (self.crtc_regs[7] & !0x10) | (val & 0x10);
                    }
                } else {
                    self.crtc_regs[idx] = val;
                }
            }
            0x3D8 => {
                self.cga_mode_ctrl = val;
                // Mirror CGA `$3D8` blink (bit 5) and graphics mode (bit 1) when in CGA aperture
                if ((self.gc_regs[6] >> 2) & 0x03) == 3 && (self.attr_regs[0x10] & 0x40) == 0 {
                    if (val & 0x20) != 0 {
                        self.attr_regs[0x10] |= 0x08;
                    } else {
                        self.attr_regs[0x10] &= !0x08;
                    }
                    if (val & 0x02) != 0 {
                        self.gc_regs[6] |= 0x01;
                        self.attr_regs[0x10] |= 0x01;
                    } else {
                        self.gc_regs[6] &= !0x01;
                        self.attr_regs[0x10] &= !0x01;
                        if (val & 0x01) != 0 {
                            self.crtc_regs[0x01] = 79;
                        } else {
                            self.crtc_regs[0x01] = 39;
                        }
                    }
                }
            }
            0x3D9 => self.cga_color_sel = val,
            0x3BA | 0x3DA => self.feature_ctrl = val,
            _ => {}
        }
    }

    /// Reads 16-bit SVGA VBE DISPI port (`$01CE` / `$01CF`).
    pub fn read_vbe_port16(&self, port: u16) -> u16 {
        match port {
            0x01CE => self.vbe_idx,
            0x01CF => {
                let idx = usize::from(self.vbe_idx);
                if idx < self.vbe_regs.len() {
                    self.vbe_regs[idx]
                } else {
                    0
                }
            }
            _ => 0xFFFF,
        }
    }

    /// Writes 16-bit SVGA VBE DISPI port (`$01CE` / `$01CF`).
    pub fn write_vbe_port16(&mut self, port: u16, val: u16) {
        match port {
            0x01CE => self.vbe_idx = val,
            0x01CF => {
                let idx = usize::from(self.vbe_idx);
                if idx < self.vbe_regs.len() && idx != vbe_reg::ID {
                    self.vbe_regs[idx] = val;
                    if idx == vbe_reg::ENABLE && (val & 1) != 0 {
                        let w = self.vbe_regs[vbe_reg::XRES].clamp(320, DOS_DISPLAY_MAX_WIDTH);
                        let h = self.vbe_regs[vbe_reg::YRES].clamp(200, DOS_DISPLAY_MAX_HEIGHT);
                        if self.vbe_regs[vbe_reg::VIRT_WIDTH] < w {
                            self.vbe_regs[vbe_reg::VIRT_WIDTH] = w;
                        }
                        if self.vbe_regs[vbe_reg::VIRT_HEIGHT] < h {
                            self.vbe_regs[vbe_reg::VIRT_HEIGHT] = h;
                        }
                        self.active_width = w;
                        self.active_height = h;
                        if (val & 0x80) == 0 {
                            let bpp = self.vbe_regs[vbe_reg::BPP].div_ceil(8).max(1) as usize;
                            let bytes = (usize::from(w) * usize::from(h) * bpp).min(DOS_VRAM_BYTES);
                            self.vram[..bytes].fill(0);
                        }
                    }
                }
            }
            _ => {}
        }
    }

    // ========================================================================
    // Video Memory Access ($A0000..=$BFFFF & VBE LFB $E0000000..=$E03FFFFF)
    // ========================================================================

    /// Maps CPU physical address `0xA0000..=0xBFFFF` to local offset within the active VGA aperture.
    #[inline]
    fn vga_window_offset(&self, phys_addr: u32) -> Option<usize> {
        match (self.gc_regs[6] >> 2) & 0x03 {
            0 => Some((phys_addr - 0x000A_0000) as usize), // 128K at A0000..BFFFF
            1 => {
                if phys_addr < 0x000B_0000 {
                    Some((phys_addr - 0x000A_0000) as usize)
                } else {
                    None
                }
            }
            2 => {
                if (0x000B_0000..0x000B_8000).contains(&phys_addr) {
                    Some((phys_addr - 0x000B_0000) as usize)
                } else {
                    None
                }
            }
            _ => {
                if (0x000B_8000..0x000C_0000).contains(&phys_addr) {
                    Some((phys_addr - 0x000B_8000) as usize)
                } else {
                    None
                }
            }
        }
    }

    /// Reads 1 byte from `$A0000..=$BFFFF` with full VGA Latch loading, Read Mode 0/1,
    /// Chain-4, Odd/Even, and SVGA VBE Banked Window support.
    pub fn read_vram8(&mut self, phys_addr: u32) -> u8 {
        // SVGA VBE 2.0 64 KiB banked window at $A0000..$AFFFF
        if self.is_vbe_enabled() && phys_addr < 0x000B_0000 {
            let bank = usize::from(self.vbe_regs[vbe_reg::BANK]);
            let off = (bank << 16) | ((phys_addr - 0x000A_0000) as usize);
            return self.vram.get(off).copied().unwrap_or(0xFF);
        }

        let Some(win_off) = self.vga_window_offset(phys_addr) else {
            return 0xFF;
        };

        // Chain-4 (Mode 13h): linear 1:1 into interleaved vram[win_off]
        if (self.seq_regs[4] & 0x08) != 0 {
            let plane_off = (win_off >> 2) & 0xFFFF;
            for p in 0..4 {
                self.gc_latches[p] = self.read_vga_plane_byte(p, plane_off);
            }
            return self.vram[win_off & 0x3FFFF];
        }

        // Odd/Even mode (Text / CGA): even CPU addr -> Plane 0, odd -> Plane 1
        if (self.seq_regs[4] & 0x04) == 0 {
            let plane = win_off & 1;
            let plane_off = (win_off >> 1) & 0xFFFF;
            self.gc_latches[0] = self.read_vga_plane_byte(0, plane_off);
            self.gc_latches[1] = self.read_vga_plane_byte(1, plane_off);
            return self.gc_latches[plane];
        }

        // Planar EGA/VGA/Mode X: load all 4 hardware latches
        let plane_off = win_off & 0xFFFF;
        for p in 0..4 {
            self.gc_latches[p] = self.read_vga_plane_byte(p, plane_off);
        }

        if (self.gc_regs[5] & 0x08) == 0 {
            // Read Mode 0: return byte from Read Map Select (GR04)
            self.gc_latches[usize::from(self.gc_regs[4] & 3)]
        } else {
            // Read Mode 1: Color Compare (GR02) masked by Color Don't Care (GR07)
            let cmp = self.gc_regs[2];
            let cdc = self.gc_regs[7];
            let mut result = 0xFFu8;
            for p in 0..4 {
                if (cdc & (1 << p)) != 0 {
                    let expected = if (cmp & (1 << p)) != 0 { 0xFF } else { 0x00 };
                    result &= !(self.gc_latches[p] ^ expected);
                }
            }
            result
        }
    }

    /// Side-effect-free peek for debugger / disassembler.
    pub fn peek_vram8(&self, phys_addr: u32) -> u8 {
        if self.is_vbe_enabled() && phys_addr < 0x000B_0000 {
            let bank = usize::from(self.vbe_regs[vbe_reg::BANK]);
            let off = (bank << 16) | ((phys_addr - 0x000A_0000) as usize);
            return self.vram.get(off).copied().unwrap_or(0xFF);
        }
        let Some(win_off) = self.vga_window_offset(phys_addr) else {
            return 0xFF;
        };
        if (self.seq_regs[4] & 0x08) != 0 {
            return self.vram[win_off & 0x3FFFF];
        }
        if (self.seq_regs[4] & 0x04) == 0 {
            return self.read_vga_plane_byte(win_off & 1, (win_off >> 1) & 0xFFFF);
        }
        self.read_vga_plane_byte(usize::from(self.gc_regs[4] & 3), win_off & 0xFFFF)
    }

    /// Writes 1 byte to `$A0000..=$BFFFF` implementing full register-accurate VGA Write Modes 0–3,
    /// Barrel Shifter + ALU (NOP/AND/OR/XOR), Set/Reset, Bit Mask, Sequencer Map Mask,
    /// Odd/Even, Chain-4, and SVGA VBE Banked Window.
    pub fn write_vram8(&mut self, phys_addr: u32, val: u8) {
        // SVGA VBE 2.0 64 KiB banked window
        if self.is_vbe_enabled() && phys_addr < 0x000B_0000 {
            let bank = usize::from(self.vbe_regs[vbe_reg::BANK]);
            let off = (bank << 16) | ((phys_addr - 0x000A_0000) as usize);
            if off < DOS_VRAM_BYTES {
                self.vram[off] = val;
                self.mark_vram_touched(off);
            }
            return;
        }

        let Some(win_off) = self.vga_window_offset(phys_addr) else {
            // Drop writes outside the active GR06 aperture so $B8000 writes cannot corrupt Mode 13h/X VRAM
            return;
        };

        let map_mask = self.seq_regs[2] & 0x0F;

        // Chain-4 (Mode 13h)
        if (self.seq_regs[4] & 0x08) != 0 {
            let plane = win_off & 3;
            if (map_mask & (1 << plane)) != 0 {
                let idx = win_off & 0x3FFFF;
                self.vram[idx] = val;
                self.mark_vram_touched(idx);
            }
            return;
        }

        // Odd/Even mode (Text / CGA)
        if (self.seq_regs[4] & 0x04) == 0 {
            let plane = win_off & 1;
            if (map_mask & (1 << plane)) != 0 {
                self.write_vga_plane_byte(plane, (win_off >> 1) & 0xFFFF, val);
            }
            return;
        }

        // Register-accurate VGA Planar Write Modes 0, 1, 2, 3
        let plane_off = win_off & 0xFFFF;
        let write_mode = self.gc_regs[5] & 0x03;
        let rot_count = self.gc_regs[3] & 0x07;
        let alu_op = (self.gc_regs[3] >> 3) & 0x03;
        let set_reset = self.gc_regs[0];
        let enable_sr = self.gc_regs[1];
        let bit_mask = self.gc_regs[8];

        let apply_alu = |src: u8, latch: u8| -> u8 {
            match alu_op {
                0 => src,
                1 => src & latch,
                2 => src | latch,
                _ => src ^ latch,
            }
        };

        for p in 0..4usize {
            if (map_mask & (1 << p)) == 0 {
                continue;
            }
            let latch = self.gc_latches[p];
            let sr_byte = if (set_reset & (1 << p)) != 0 {
                0xFF
            } else {
                0x00
            };
            let out_byte = match write_mode {
                0 => {
                    let src = if (enable_sr & (1 << p)) != 0 {
                        sr_byte
                    } else {
                        val.rotate_right(u32::from(rot_count))
                    };
                    let alu = apply_alu(src, latch);
                    (alu & bit_mask) | (latch & !bit_mask)
                }
                1 => latch, // Write Mode 1: direct latch copy (fast Mode X VRAM->VRAM blits!)
                2 => {
                    let src = if (val & (1 << p)) != 0 { 0xFF } else { 0x00 };
                    let alu = apply_alu(src, latch);
                    (alu & bit_mask) | (latch & !bit_mask)
                }
                _ => {
                    // Write Mode 3: Set/Reset passes through ALU before masking with (rotated CPU data & bit_mask)
                    let eff_mask = val.rotate_right(u32::from(rot_count)) & bit_mask;
                    let alu = apply_alu(sr_byte, latch);
                    (alu & eff_mask) | (latch & !eff_mask)
                }
            };
            self.write_vga_plane_byte(p, plane_off, out_byte);
        }
    }

    /// Reads 1 byte from the SVGA VESA VBE 2.0 Linear Framebuffer (`0xE000_0000..=0xE03F_FFFF`).
    #[inline]
    pub fn read_lfb8(&self, offset: usize) -> u8 {
        self.vram.get(offset).copied().unwrap_or(0xFF)
    }

    /// Writes 1 byte to the SVGA VESA VBE 2.0 Linear Framebuffer (`0xE000_0000..=0xE03F_FFFF`).
    #[inline]
    pub fn write_lfb8(&mut self, offset: usize, val: u8) {
        if offset < DOS_VRAM_BYTES {
            self.vram[offset] = val;
            self.mark_vram_touched(offset);
        }
    }

    // ========================================================================
    // Full Framebuffer Rendering (CGA + Composite, EGA, VGA Text/13h/ModeX, VBE)
    // ========================================================================

    /// Renders the active video mode into `self.framebuffer` (RGBA8888) and updates
    /// `self.active_width` / `self.active_height`.
    pub fn render_frame(&mut self) {
        match self.resolved_mode() {
            VideoModeKind::Text80x25 => self.render_text_mode(80),
            VideoModeKind::Text40x25 => self.render_text_mode(40),
            VideoModeKind::Cga320x200 => self.render_cga_320x200(),
            VideoModeKind::Cga640x200 => self.render_cga_640x200(),
            VideoModeKind::EgaVgaPlanar16 => self.render_planar_16(),
            VideoModeKind::VgaMode13h => self.render_mode_13h(),
            VideoModeKind::VgaModeX => self.render_mode_x(),
            VideoModeKind::VbeLinear => self.render_vbe_linear(),
        }
    }

    fn render_text_mode(&mut self, default_cols: usize) {
        let char_h = usize::from((self.crtc_regs[0x09] & 0x1F) + 1);
        let vde = usize::from(self.crtc_vde_lines());
        let cr_cols = usize::from(self.crtc_regs[0x01]) + 1;
        let cols = if cr_cols >= 20 { cr_cols } else { default_cols }
            .clamp(1, (DOS_DISPLAY_MAX_WIDTH as usize) / 8);
        let rows = (vde / char_h)
            .max(1)
            .min((DOS_DISPLAY_MAX_HEIGHT as usize) / char_h);
        let width = (cols * 8).min(DOS_DISPLAY_MAX_WIDTH as usize);
        let height = (rows * char_h).min(DOS_DISPLAY_MAX_HEIGHT as usize);
        self.active_width = width as u16;
        self.active_height = height as u16;

        let start_addr = self.crtc_start_addr();
        let row_stride = (usize::from(self.crtc_regs[0x13]) * 2).max(cols);
        let cursor_pos =
            (usize::from(self.crtc_regs[0x0E]) << 8) | usize::from(self.crtc_regs[0x0F]);
        let cursor_start = usize::from(self.crtc_regs[0x0A] & 0x1F);
        let cursor_end = usize::from(self.crtc_regs[0x0B] & 0x1F);
        let cursor_enabled = (self.crtc_regs[0x0A] & 0x20) == 0;
        let blink_on = (self.blink_counter & 0x10) == 0;
        let blink_attr_enabled = (self.attr_regs[0x10] & 0x08) != 0;

        // Authentic IBM VGA SR03 font block offsets: ((idx & 3) * 16384) + ((idx >> 2) * 8192)
        let sr3 = self.seq_regs[3];
        let idx_a = ((sr3 & 0x10) >> 2) | (sr3 & 0x03);
        let idx_b = ((sr3 & 0x20) >> 3) | ((sr3 >> 2) & 0x03);
        let font_a = vga_font_block_offset(idx_a);
        let font_b = vga_font_block_offset(idx_b);

        for row in 0..rows {
            for col in 0..cols {
                let cell_addr = (start_addr + row * row_stride + col) & 0x3FFF;
                let ch = self.read_vga_plane_byte(0, cell_addr);
                let attr = self.read_vga_plane_byte(1, cell_addr);
                let fg_idx = self.resolve_vga_16color_dac_idx(usize::from(attr & 0x0F));
                let bg_raw = if blink_attr_enabled {
                    (attr >> 4) & 0x07
                } else {
                    (attr >> 4) & 0x0F
                };
                let bg_idx = self.resolve_vga_16color_dac_idx(usize::from(bg_raw));
                let fg = self.dac_rgba[fg_idx];
                let bg = self.dac_rgba[bg_idx];
                let char_blink_hide = blink_attr_enabled && (attr & 0x80) != 0 && !blink_on;
                let is_cursor = cursor_enabled && blink_on && cell_addr == cursor_pos;

                let font_base = if (attr & 0x08) != 0 { font_b } else { font_a };
                let glyph_off = font_base + usize::from(ch) * 32;

                for sy in 0..char_h {
                    let y = row * char_h + sy;
                    if y >= height {
                        break;
                    }
                    let bits = if char_blink_hide {
                        0x00
                    } else {
                        self.read_vga_plane_byte(2, glyph_off + (sy & 31))
                    };
                    let cursor_row = is_cursor && sy >= cursor_start && sy <= cursor_end;
                    let row_dst = (y * width + col * 8) * 4;
                    for sx in 0..8usize {
                        let px = if cursor_row || (bits & (0x80 >> sx)) != 0 {
                            fg
                        } else {
                            bg
                        };
                        let off = row_dst + sx * 4;
                        self.framebuffer[off..off + 4].copy_from_slice(&px);
                    }
                }
            }
        }
    }

    fn render_cga_320x200(&mut self) {
        let width = 320usize;
        let height = 200usize;
        self.active_width = 320;
        self.active_height = 200;

        let bg_idx = usize::from(self.cga_color_sel & 0x0F);
        let intensity = if (self.cga_color_sel & 0x10) != 0 {
            8
        } else {
            0
        };
        let pal1 = (self.cga_color_sel & 0x20) != 0;
        let bw_mode = (self.cga_mode_ctrl & 0x04) != 0;
        let video_en = (self.cga_mode_ctrl & 0x08) != 0;
        let pal = [
            CGA_RGB[bg_idx],
            CGA_RGB[(if bw_mode || pal1 { 3 } else { 2 }) + intensity],
            CGA_RGB[(if bw_mode {
                4
            } else if pal1 {
                5
            } else {
                4
            }) + intensity],
            CGA_RGB[(if bw_mode || pal1 { 7 } else { 6 }) + intensity],
        ];

        if !video_en {
            let blank = CGA_RGB[bg_idx];
            for px in self.framebuffer[..width * height * 4].chunks_exact_mut(4) {
                px.copy_from_slice(&blank);
            }
            return;
        }

        let start_bytes = (self.crtc_start_addr() * 2) & 0x1FFF;
        for y in 0..height {
            let bank_off = if (y & 1) != 0 { 0x2000 } else { 0x0000 };
            let line_base = (start_bytes + (y >> 1) * 80) & 0x1FFF;
            let dst_row = y * width * 4;
            for bx in 0..80usize {
                let cpu_off = bank_off + ((line_base + bx) & 0x1FFF);
                let byte = self.read_vga_plane_byte(cpu_off & 1, cpu_off >> 1);
                for p in 0..4usize {
                    let c = usize::from((byte >> (6 - p * 2)) & 0x03);
                    let off = dst_row + (bx * 4 + p) * 4;
                    self.framebuffer[off..off + 4].copy_from_slice(&pal[c]);
                }
            }
        }
        if self.cga_composite {
            self.apply_cga_composite_320();
        }
    }

    fn render_cga_640x200(&mut self) {
        let width = 640usize;
        let height = 200usize;
        self.active_width = 640;
        self.active_height = 200;

        let fg = CGA_RGB[usize::from(self.cga_color_sel & 0x0F)];
        let bg = CGA_RGB[0];
        if (self.cga_mode_ctrl & 0x08) == 0 {
            for px in self.framebuffer[..width * height * 4].chunks_exact_mut(4) {
                px.copy_from_slice(&bg);
            }
            return;
        }

        let start_bytes = (self.crtc_start_addr() * 2) & 0x1FFF;

        if self.cga_composite {
            // Mathematical NTSC composite artifact-color demodulator:
            // Every 4 hires pixels span 1 full 3.579545 MHz NTSC colorburst cycle!
            // Sliding 4-pixel YIQ window decodes authentic 16+ artifact hues cleanly.
            let mut luma_bits = [0u8; 640];
            for y in 0..height {
                let bank_off = if (y & 1) != 0 { 0x2000 } else { 0x0000 };
                let line_base = (start_bytes + (y >> 1) * 80) & 0x1FFF;
                for bx in 0..80usize {
                    let cpu_off = bank_off + ((line_base + bx) & 0x1FFF);
                    let byte = self.read_vga_plane_byte(cpu_off & 1, cpu_off >> 1);
                    for bit in 0..8usize {
                        luma_bits[bx * 8 + bit] = (byte >> (7 - bit)) & 1;
                    }
                }
                let dst_row = y * width * 4;
                for x in 0..width {
                    // Build 4-dot aligned phase nibble centered on pixel x
                    let x0 = x & !3;
                    let pat = (luma_bits[x0] << 3)
                        | (luma_bits[x0 + 1] << 2)
                        | (luma_bits[x0 + 2] << 1)
                        | luma_bits[x0 + 3];
                    let rgba = ntsc_cga_composite_color(pat);
                    let off = dst_row + x * 4;
                    self.framebuffer[off..off + 4].copy_from_slice(&rgba);
                }
            }
            return;
        }

        for y in 0..height {
            let bank_off = if (y & 1) != 0 { 0x2000 } else { 0x0000 };
            let line_base = (start_bytes + (y >> 1) * 80) & 0x1FFF;
            let dst_row = y * width * 4;
            for bx in 0..80usize {
                let cpu_off = bank_off + ((line_base + bx) & 0x1FFF);
                let byte = self.read_vga_plane_byte(cpu_off & 1, cpu_off >> 1);
                for bit in 0..8usize {
                    let px = if (byte & (0x80 >> bit)) != 0 { fg } else { bg };
                    let off = dst_row + (bx * 8 + bit) * 4;
                    self.framebuffer[off..off + 4].copy_from_slice(&px);
                }
            }
        }
    }

    fn apply_cga_composite_320(&mut self) {
        // Blend adjacent 320px CGA dot pairs through NTSC chroma low-pass filter
        let width = 320usize;
        let height = 200usize;
        for y in 0..height {
            let row = y * width * 4;
            for x in 0..width {
                let x_prev = x.saturating_sub(1);
                let x_next = (x + 1).min(width - 1);
                let i0 = row + x_prev * 4;
                let i1 = row + x * 4;
                let i2 = row + x_next * 4;
                let r = ((u16::from(self.framebuffer[i0])
                    + u16::from(self.framebuffer[i1]) * 2
                    + u16::from(self.framebuffer[i2]))
                    >> 2) as u8;
                let g = ((u16::from(self.framebuffer[i0 + 1])
                    + u16::from(self.framebuffer[i1 + 1]) * 2
                    + u16::from(self.framebuffer[i2 + 1]))
                    >> 2) as u8;
                let b = ((u16::from(self.framebuffer[i0 + 2])
                    + u16::from(self.framebuffer[i1 + 2]) * 2
                    + u16::from(self.framebuffer[i2 + 2]))
                    >> 2) as u8;
                // Slight NTSC warm tint shift on phase edges
                self.framebuffer[i1] = r;
                self.framebuffer[i1 + 1] = g;
                self.framebuffer[i1 + 2] = b;
            }
        }
    }

    fn render_planar_16(&mut self) {
        let h_chars = usize::from(self.crtc_regs[0x01]) + 1;
        let width = (h_chars * 8).clamp(320, 640);
        let raw_vde = usize::from(self.crtc_vde_lines());
        let double_scan = (self.crtc_regs[0x09] & 0x80) != 0 || (self.crtc_regs[0x09] & 0x1F) == 1;
        let height = if double_scan && raw_vde >= 350 {
            (raw_vde / 2).clamp(200, 480)
        } else {
            raw_vde.clamp(200, 480)
        };
        self.active_width = width as u16;
        self.active_height = height as u16;

        let stride = (usize::from(self.crtc_regs[0x13]) * 2).max(width / 8);
        let start_addr = self.crtc_start_addr();
        let pel_pan = usize::from(self.attr_regs[0x13] & 0x07);
        let plane_en = self.attr_regs[0x12] & 0x0F;
        let split_scan = usize::from(self.crtc_line_compare()) + 1;
        let split_y = if double_scan {
            split_scan.div_ceil(2)
        } else {
            split_scan
        };
        let pan_compat = (self.attr_regs[0x10] & 0x20) != 0;

        let mut pal_rgba = [[0u8; 4]; 16];
        for (i, slot) in pal_rgba.iter_mut().enumerate() {
            let dac_idx = self.resolve_vga_16color_dac_idx(i);
            *slot = self.dac_rgba[dac_idx];
        }

        for y in 0..height {
            let (line_addr, row_pan) = if y >= split_y {
                ((y - split_y) * stride, if pan_compat { 0 } else { pel_pan })
            } else {
                (start_addr + y * stride, pel_pan)
            };
            let dst_row = y * width * 4;
            for x in 0..width {
                let sx = x + row_pan;
                let byte_off = (line_addr + (sx >> 3)) & 0xFFFF;
                let bit = 7 - (sx & 7);
                let idx = byte_off << 2;
                let mut color = 0usize;
                if (plane_en & 1) != 0 && ((self.vram[idx] >> bit) & 1) != 0 {
                    color |= 1;
                }
                if (plane_en & 2) != 0 && ((self.vram[idx + 1] >> bit) & 1) != 0 {
                    color |= 2;
                }
                if (plane_en & 4) != 0 && ((self.vram[idx + 2] >> bit) & 1) != 0 {
                    color |= 4;
                }
                if (plane_en & 8) != 0 && ((self.vram[idx + 3] >> bit) & 1) != 0 {
                    color |= 8;
                }
                let dst = dst_row + x * 4;
                self.framebuffer[dst..dst + 4].copy_from_slice(&pal_rgba[color]);
            }
        }
    }

    fn render_mode_13h(&mut self) {
        let h_chars = usize::from(self.crtc_regs[0x01]) + 1;
        let width = (h_chars * 8).clamp(320, DOS_DISPLAY_MAX_WIDTH as usize);
        let raw_vde = usize::from(self.crtc_vde_lines());
        let double_scan = (self.crtc_regs[0x09] & 0x80) != 0 || (self.crtc_regs[0x09] & 0x1F) == 1;
        let height = if double_scan {
            (raw_vde / 2).clamp(200, 240)
        } else {
            raw_vde.clamp(200, 480)
        };
        self.active_width = width as u16;
        self.active_height = height as u16;

        let start_px = self.crtc_start_addr() * 4;
        let stride_px = (usize::from(self.crtc_regs[0x13]) * 8).max(width);
        let pel_pan = usize::from((self.attr_regs[0x13] >> 1) & 0x03);
        let split_scan = usize::from(self.crtc_line_compare()) + 1;
        let split_y = if double_scan {
            split_scan.div_ceil(2)
        } else {
            split_scan
        };
        let pan_compat = (self.attr_regs[0x10] & 0x20) != 0;
        let dac_mask = self.dac_mask;

        for y in 0..height {
            let (src_row, row_pan) = if y >= split_y {
                (
                    (y - split_y) * stride_px,
                    if pan_compat { 0 } else { pel_pan },
                )
            } else {
                (start_px + y * stride_px, pel_pan)
            };
            let dst_row = y * width * 4;
            for x in 0..width {
                let c = self.vram[(src_row + x + row_pan) & 0x3FFFF] & dac_mask;
                let px = self.dac_rgba[usize::from(c)];
                let dst = dst_row + x * 4;
                self.framebuffer[dst..dst + 4].copy_from_slice(&px);
            }
        }
    }

    /// Renders unchained planar VGA Mode X (`320×200`, `320×240`, `360×240`, etc.) with full support for:
    /// - Dynamic width from CRTC Horizontal Display End (`CR01`)
    /// - Page flipping via CRTC Start Address (`CR0C`/`CR0D`)
    /// - Split-Screen Line Compare (`line_cmp + 1` via `CR18` + `CR07` bit 4 + `CR09` bit 6)
    /// - Smooth horizontal pixel panning (`AR13` bits `2..1` = `0..3` pixel shift).
    fn render_mode_x(&mut self) {
        let h_chars = usize::from(self.crtc_regs[0x01]) + 1;
        let width = (h_chars * 8).clamp(320, DOS_DISPLAY_MAX_WIDTH as usize);
        let raw_vde = usize::from(self.crtc_vde_lines());
        let double_scan = (self.crtc_regs[0x09] & 0x80) != 0 || (self.crtc_regs[0x09] & 0x1F) == 1;
        let height = if double_scan {
            (raw_vde / 2).clamp(200, 240)
        } else {
            raw_vde.clamp(200, 480)
        };
        self.active_width = width as u16;
        self.active_height = height as u16;

        // In unchained Mode X: 1 planar address = 4 horizontal pixels across planes 0..3.
        // Because vram is stored interleaved `(plane_off << 2) | plane`, consecutive pixels
        // are directly adjacent in `self.vram`!
        let start_px = self.crtc_start_addr() * 4;
        let stride_px = (usize::from(self.crtc_regs[0x13]) * 8).max(width);
        let pel_pan = usize::from((self.attr_regs[0x13] >> 1) & 0x03);
        let split_scan = usize::from(self.crtc_line_compare()) + 1;
        let split_y = if double_scan {
            split_scan.div_ceil(2)
        } else {
            split_scan
        };
        let pan_compat = (self.attr_regs[0x10] & 0x20) != 0;
        let dac_mask = self.dac_mask;

        for y in 0..height {
            let (src_row, row_pan) = if y >= split_y {
                (
                    (y - split_y) * stride_px,
                    if pan_compat { 0 } else { pel_pan },
                )
            } else {
                (start_px + y * stride_px, pel_pan)
            };
            let dst_row = y * width * 4;
            for x in 0..width {
                let c = self.vram[(src_row + x + row_pan) & 0x3FFFF] & dac_mask;
                let px = self.dac_rgba[usize::from(c)];
                let dst = dst_row + x * 4;
                self.framebuffer[dst..dst + 4].copy_from_slice(&px);
            }
        }
    }

    fn render_vbe_linear(&mut self) {
        let width = usize::from(self.vbe_regs[vbe_reg::XRES].clamp(320, DOS_DISPLAY_MAX_WIDTH));
        let height = usize::from(self.vbe_regs[vbe_reg::YRES].clamp(200, DOS_DISPLAY_MAX_HEIGHT));
        let bpp = self.vbe_regs[vbe_reg::BPP];
        let virt_w = usize::from(self.vbe_regs[vbe_reg::VIRT_WIDTH]).max(width);
        let x_off = usize::from(self.vbe_regs[vbe_reg::X_OFFSET]);
        let y_off = usize::from(self.vbe_regs[vbe_reg::Y_OFFSET]);
        self.active_width = width as u16;
        self.active_height = height as u16;

        match bpp {
            8 => {
                let dac_mask = self.dac_mask;
                for y in 0..height {
                    let src_row = (y + y_off) * virt_w + x_off;
                    let dst_row = y * width * 4;
                    for x in 0..width {
                        let idx = (src_row + x) & (DOS_VRAM_BYTES - 1);
                        let c = self.vram[idx] & dac_mask;
                        let px = self.dac_rgba[usize::from(c)];
                        let dst = dst_row + x * 4;
                        self.framebuffer[dst..dst + 4].copy_from_slice(&px);
                    }
                }
            }
            15 => {
                // 15-bit 5:5:5 RGB (VBE modes 0x110 / 0x113)
                for y in 0..height {
                    let src_row = ((y + y_off) * virt_w + x_off) * 2;
                    let dst_row = y * width * 4;
                    for x in 0..width {
                        let idx = (src_row + x * 2) & (DOS_VRAM_BYTES - 2);
                        let px16 = u16::from_le_bytes([self.vram[idx], self.vram[idx + 1]]);
                        let r5 = ((px16 >> 10) & 0x1F) as u8;
                        let g5 = ((px16 >> 5) & 0x1F) as u8;
                        let b5 = (px16 & 0x1F) as u8;
                        let dst = dst_row + x * 4;
                        self.framebuffer[dst] = (r5 << 3) | (r5 >> 2);
                        self.framebuffer[dst + 1] = (g5 << 3) | (g5 >> 2);
                        self.framebuffer[dst + 2] = (b5 << 3) | (b5 >> 2);
                        self.framebuffer[dst + 3] = 0xFF;
                    }
                }
            }
            16 => {
                for y in 0..height {
                    let src_row = ((y + y_off) * virt_w + x_off) * 2;
                    let dst_row = y * width * 4;
                    for x in 0..width {
                        let idx = (src_row + x * 2) & (DOS_VRAM_BYTES - 2);
                        let px16 = u16::from_le_bytes([self.vram[idx], self.vram[idx + 1]]);
                        let r5 = ((px16 >> 11) & 0x1F) as u8;
                        let g6 = ((px16 >> 5) & 0x3F) as u8;
                        let b5 = (px16 & 0x1F) as u8;
                        let dst = dst_row + x * 4;
                        self.framebuffer[dst] = (r5 << 3) | (r5 >> 2);
                        self.framebuffer[dst + 1] = (g6 << 2) | (g6 >> 4);
                        self.framebuffer[dst + 2] = (b5 << 3) | (b5 >> 2);
                        self.framebuffer[dst + 3] = 0xFF;
                    }
                }
            }
            24 => {
                for y in 0..height {
                    let src_row = ((y + y_off) * virt_w + x_off) * 3;
                    let dst_row = y * width * 4;
                    for x in 0..width {
                        let idx = src_row + x * 3;
                        if idx + 2 < DOS_VRAM_BYTES {
                            let dst = dst_row + x * 4;
                            self.framebuffer[dst] = self.vram[idx + 2];
                            self.framebuffer[dst + 1] = self.vram[idx + 1];
                            self.framebuffer[dst + 2] = self.vram[idx];
                            self.framebuffer[dst + 3] = 0xFF;
                        }
                    }
                }
            }
            _ => {
                // 32-bit BGRA/BGRX
                for y in 0..height {
                    let src_row = ((y + y_off) * virt_w + x_off) * 4;
                    let dst_row = y * width * 4;
                    for x in 0..width {
                        let idx = (src_row + x * 4) & (DOS_VRAM_BYTES - 4);
                        let dst = dst_row + x * 4;
                        self.framebuffer[dst] = self.vram[idx + 2];
                        self.framebuffer[dst + 1] = self.vram[idx + 1];
                        self.framebuffer[dst + 2] = self.vram[idx];
                        self.framebuffer[dst + 3] = 0xFF;
                    }
                }
            }
        }
    }

    pub fn save_state(&self) -> DosVideoState {
        let mut dac_rgb6 = Vec::with_capacity(768);
        for rgb in &self.dac_rgb6 {
            dac_rgb6.extend_from_slice(rgb);
        }
        DosVideoState {
            misc_out: self.misc_out,
            feature_ctrl: self.feature_ctrl,
            seq_idx: self.seq_idx,
            seq_regs: self.seq_regs,
            crtc_idx: self.crtc_idx,
            crtc_regs: self.crtc_regs,
            gc_idx: self.gc_idx,
            gc_regs: self.gc_regs,
            gc_latches: self.gc_latches,
            attr_idx: self.attr_idx,
            attr_flip_flop: self.attr_flip_flop,
            attr_regs: self.attr_regs,
            dac_mask: self.dac_mask,
            dac_write_idx: self.dac_write_idx,
            dac_read_idx: self.dac_read_idx,
            dac_sub: self.dac_sub,
            dac_state: self.dac_state,
            dac_rgb6,
            cga_mode_ctrl: self.cga_mode_ctrl,
            cga_color_sel: self.cga_color_sel,
            cga_composite: self.cga_composite,
            vbe_idx: self.vbe_idx,
            vbe_regs: self.vbe_regs,
            vbe_mode: self.vbe_mode,
            bios_mode: self.bios_mode,
            in_vblank: self.in_vblank,
            in_hblank: self.in_hblank,
            blink_counter: self.blink_counter,
            vram_touched: self.vram_touched,
        }
    }

    pub fn load_state(&mut self, st: &DosVideoState) {
        self.misc_out = st.misc_out;
        self.feature_ctrl = st.feature_ctrl;
        self.seq_idx = st.seq_idx;
        self.seq_regs = st.seq_regs;
        self.crtc_idx = st.crtc_idx;
        self.crtc_regs = st.crtc_regs;
        self.gc_idx = st.gc_idx;
        self.gc_regs = st.gc_regs;
        self.gc_latches = st.gc_latches;
        self.attr_idx = st.attr_idx;
        self.attr_flip_flop = st.attr_flip_flop;
        self.attr_regs = st.attr_regs;
        self.dac_mask = st.dac_mask;
        self.dac_write_idx = st.dac_write_idx;
        self.dac_read_idx = st.dac_read_idx;
        self.dac_sub = st.dac_sub;
        self.dac_state = st.dac_state;
        for i in 0..256 {
            let base = i * 3;
            if base + 2 < st.dac_rgb6.len() {
                self.set_dac_rgb6(
                    i as u8,
                    st.dac_rgb6[base],
                    st.dac_rgb6[base + 1],
                    st.dac_rgb6[base + 2],
                );
            }
        }
        self.cga_mode_ctrl = st.cga_mode_ctrl;
        self.cga_color_sel = st.cga_color_sel;
        self.cga_composite = st.cga_composite;
        self.vbe_idx = st.vbe_idx;
        self.vbe_regs = st.vbe_regs;
        self.vbe_mode = st.vbe_mode;
        self.bios_mode = st.bios_mode;
        self.in_vblank = st.in_vblank;
        self.in_hblank = st.in_hblank;
        self.blink_counter = st.blink_counter;
        self.vram_touched = st.vram_touched;
    }
}

/// Authentic IBM VGA Plane 2 character font block byte offset for 3-bit `SR03` block index `0..=7`.
#[inline]
pub const fn vga_font_block_offset(idx: u8) -> usize {
    let i = idx & 7;
    ((i & 3) as usize) * 16_384 + (((i >> 2) & 1) as usize) * 8_192
}

/// Resolves standard VESA VBE 2.0 mode number to `(width, height, bpp)`.
pub const fn vbe_mode_geometry(mode: u16) -> Option<(u16, u16, u16)> {
    match mode & 0x01FF {
        0x100 => Some((640, 400, 8)),
        0x101 => Some((640, 480, 8)),
        0x103 => Some((800, 600, 8)),
        0x110 => Some((640, 480, 15)),
        0x111 => Some((640, 480, 16)),
        0x112 => Some((640, 480, 24)),
        0x113 => Some((800, 600, 15)),
        0x114 => Some((800, 600, 16)),
        0x115 => Some((800, 600, 24)),
        0x120 => Some((640, 480, 32)),
        0x121 => Some((800, 600, 32)),
        _ => None,
    }
}

/// Standard 16-color CGA RGBI RGBA8888 palette (authentic brown `#AA5500` at index 6).
const CGA_RGB: [[u8; 4]; 16] = [
    [0x00, 0x00, 0x00, 0xFF],
    [0x00, 0x00, 0xAA, 0xFF],
    [0x00, 0xAA, 0x00, 0xFF],
    [0x00, 0xAA, 0xAA, 0xFF],
    [0xAA, 0x00, 0x00, 0xFF],
    [0xAA, 0x00, 0xAA, 0xFF],
    [0xAA, 0x55, 0x00, 0xFF],
    [0xAA, 0xAA, 0xAA, 0xFF],
    [0x55, 0x55, 0x55, 0xFF],
    [0x55, 0x55, 0xFF, 0xFF],
    [0x55, 0xFF, 0x55, 0xFF],
    [0x55, 0xFF, 0xFF, 0xFF],
    [0xFF, 0x55, 0x55, 0xFF],
    [0xFF, 0x55, 0xFF, 0xFF],
    [0xFF, 0xFF, 0x55, 0xFF],
    [0xFF, 0xFF, 0xFF, 0xFF],
];

/// Mathematical NTSC YIQ composite color demodulator for 4-dot CGA hires bit patterns (`0..16`).
///
/// Each 4-bit pattern spans one 3.579545 MHz NTSC subcarrier cycle (`cos/sin` at 0°, 90°, 180°, 270°):
/// - `Y = (b0 + b1 + b2 + b3) / 4`
/// - `I = ((b0 - b2) * cos(φ) + (b1 - b3) * sin(φ)) * 0.55`
/// - `Q = ((b1 - b3) * cos(φ) - (b0 - b2) * sin(φ)) * 0.55`
fn ntsc_cga_composite_color(pattern: u8) -> [u8; 4] {
    let b0 = f32::from((pattern >> 3) & 1);
    let b1 = f32::from((pattern >> 2) & 1);
    let b2 = f32::from((pattern >> 1) & 1);
    let b3 = f32::from(pattern & 1);

    let y = (b0 + b1 + b2 + b3) * 0.25;
    // IBM CGA colorburst phase offset (~33° -> cos≈0.8387, sin≈0.5446)
    let c0 = b0 - b2;
    let c1 = b1 - b3;
    let i = (c0 * 0.8387 + c1 * 0.5446) * 0.45;
    let q = (c1 * 0.8387 - c0 * 0.5446) * 0.45;

    let r = (y + 0.956 * i + 0.621 * q).clamp(0.0, 1.0);
    let g = (y - 0.272 * i - 0.647 * q).clamp(0.0, 1.0);
    let b = (y - 1.106 * i + 1.703 * q).clamp(0.0, 1.0);

    [
        (r * 255.0 + 0.5) as u8,
        (g * 255.0 + 0.5) as u8,
        (b * 255.0 + 0.5) as u8,
        0xFF,
    ]
}
