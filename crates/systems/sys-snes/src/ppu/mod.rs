// SPDX-License-Identifier: MIT
//! Clean-room performance-first scanline + tile-cache SNES PPU (`S-PPU1` + `S-PPU2`).
//!
//! - `64 KiB` VRAM, `512 B` CGRAM (`256 × 15-bit BGR555`), `544 B` OAM (`128` sprites).
//! - Full `$2100..=$213F` register interface including VRAM prefetch/remapping, dual-latch BG
//!   scrolls, signed 16×8 multiplier, H/V counter latching, and PPU1/PPU2 MDR open bus.
//! - BG Modes 0–7, Mode 7 affine + EXTBG, Offset-Per-Tile (Modes 2/4/6), Direct Color, Mosaic,
//!   32 sprites/line & 34 slivers/line limits, Dual Clip Windows, Main/Sub Color Math, Hi-Res
//!   (512px Modes 5/6), Pseudo-HiRes blending, and Interlace Bob/Weave deinterlacing.
//! - Separate SaveState snapshots for `"PPU"`, `"VRAM"`, `"CGRAM"`, and `"OAM"`.

pub mod regs;
pub mod render;
pub mod tile_cache;

use wasmulator_core_api::{
    CoreError, InterlaceField, PixelFormat, SaveStateReader, SaveStateWriter, VideoSink,
};

use crate::profile::{
    SnesDeinterlaceMode, SnesRegion, SnesVideoOptions, SNES_MAX_FIELD_HEIGHT, SNES_MAX_HEIGHT,
    SNES_MAX_WIDTH,
};
use regs::{sign_extend_13, PpuRegs};
use tile_cache::TileCache;

/// VRAM size in bytes (`64 KiB` = `32_768` 16-bit words).
pub const VRAM_BYTES: usize = 65_536;
/// CGRAM size in bytes (`512 B` = `256` 15-bit BGR555 palette entries).
pub const CGRAM_BYTES: usize = 512;
/// OAM size in bytes (`512 B` low table + `32 B` high table).
pub const OAM_BYTES: usize = 544;

/// Layer visibility debug mask bits for TUI / debugger inspection.
pub mod layer_mask {
    pub const BG1: u8 = 1 << 0;
    pub const BG2: u8 = 1 << 1;
    pub const BG3: u8 = 1 << 2;
    pub const BG4: u8 = 1 << 3;
    pub const OBJ: u8 = 1 << 4;
    pub const ALL: u8 = 0x1F;
}

/// Type alias for the serializable `"PPU"` register snapshot section.
pub type PpuRegsSnapshot = PpuRegs;

/// Complete SNES S-PPU1 / S-PPU2 state with lazy tile cache and Bob/Weave presentation buffers.
#[derive(Clone, Debug)]
pub struct Ppu {
    pub regs: PpuRegs,
    vram: Vec<u8>,
    cgram: [u16; 256],
    oam: [u8; OAM_BYTES],
    tile_cache: TileCache,

    /// Debug layer visibility mask (`BG1..BG4`, `OBJ`; default `layer_mask::ALL`).
    debug_layer_mask: u8,

    /// Current field scanline buffer (`512 × 239 × 4` RGBA8888; non-hires lines use `0..256*4`).
    field_buf: Vec<u8>,
    /// Per-scanline flag recording whether `field_buf[row]` contains 512px or 256px pixels.
    line_is_hires: [bool; SNES_MAX_FIELD_HEIGHT as usize],
    /// Persistent two-field woven buffer (`512 × 478 × 4` RGBA8888) for `Weave` deinterlacing.
    weave_buf: Vec<u8>,
    /// Tracks width (`256` or `512`) of each row stored in `weave_buf`.
    weave_row_hires: [bool; (SNES_MAX_FIELD_HEIGHT as usize) * 2],
    /// Reusable scratch row for Bob vertical interpolation (zero per-frame heap allocation).
    bob_row_scratch: Vec<u8>,
}

impl Default for Ppu {
    fn default() -> Self {
        Self::new(SnesRegion::Ntsc)
    }
}

impl Ppu {
    /// Allocates a new SNES PPU configured for `region`.
    pub fn new(region: SnesRegion) -> Self {
        let max_w = usize::from(SNES_MAX_WIDTH);
        let max_field_h = usize::from(SNES_MAX_FIELD_HEIGHT);
        Self {
            regs: PpuRegs::new(region),
            vram: vec![0u8; VRAM_BYTES],
            cgram: [0u16; 256],
            oam: [0u8; OAM_BYTES],
            tile_cache: TileCache::new(),
            debug_layer_mask: layer_mask::ALL,
            field_buf: vec![0u8; max_w * max_field_h * 4],
            line_is_hires: [false; SNES_MAX_FIELD_HEIGHT as usize],
            weave_buf: vec![0u8; max_w * max_field_h * 2 * 4],
            weave_row_hires: [false; (SNES_MAX_FIELD_HEIGHT as usize) * 2],
            bob_row_scratch: vec![0u8; max_w * 4],
        }
    }

    /// Resets the PPU (`hard` clears VRAM/CGRAM/OAM/framebuffers; soft preserves RAM contents
    /// while resetting registers and enabling forced blank).
    pub fn reset(&mut self, hard: bool) {
        let region = self.regs.region;
        self.regs = PpuRegs::new(region);
        if hard {
            self.vram.fill(0);
            self.cgram.fill(0);
            self.oam.fill(0);
            self.field_buf.fill(0);
            self.weave_buf.fill(0);
            self.line_is_hires.fill(false);
            self.weave_row_hires.fill(false);
            self.tile_cache.invalidate_all();
        }
    }

    /// Returns the active video region (`Ntsc` or `Pal`).
    #[inline]
    pub const fn region(&self) -> SnesRegion {
        self.regs.region
    }

    /// Updates the video timing region (`STAT78` PAL bit updates immediately).
    #[inline]
    pub fn set_region(&mut self, region: SnesRegion) {
        self.regs.region = region;
    }

    /// Returns the active debug layer visibility mask (`layer_mask::BG1..OBJ`).
    #[inline]
    pub const fn debug_layer_mask(&self) -> u8 {
        self.debug_layer_mask
    }

    /// Sets the debug layer visibility mask (`BG1=bit0 .. BG4=bit3, OBJ=bit4`).
    #[inline]
    pub fn set_debug_layer_mask(&mut self, mask: u8) {
        self.debug_layer_mask = mask & layer_mask::ALL;
    }

    /// Updates the live beam coordinates used by `$2137` (`SLHV`) H/V counter latching.
    #[inline]
    pub fn set_hv_counters(&mut self, h_dot: u16, v_line: u16) {
        self.regs.h_counter = h_dot;
        self.regs.v_counter = v_line;
    }

    /// Externally latches H/V counters (e.g., from `$4201` WRIO bit 7 falling edge).
    #[inline]
    pub fn latch_hv_counters(&mut self) {
        self.regs.latch_hv();
    }

    /// Number of visible scanlines in the current field (`224` standard, `239` overscan).
    #[inline]
    pub const fn visible_scanlines(&self) -> u16 {
        self.regs.visible_lines()
    }

    /// Raw internal output dimensions `(width, height)` before clamping to descriptor `max_height`.
    #[inline]
    pub const fn raw_dimensions(&self) -> (u16, u16) {
        let w = if self.regs.frame_hires { 512 } else { 256 };
        let base_h = self.regs.visible_lines();
        let h = if self.regs.interlace() {
            base_h * 2
        } else {
            base_h
        };
        (w, h)
    }

    /// Presented output dimensions `(width, height)` guaranteed `<= (512, 448)` to match
    /// [`crate::profile::SNES_DESCRIPTOR`].
    #[inline]
    pub const fn presented_dimensions(&self) -> (u16, u16) {
        let (w, h) = self.raw_dimensions();
        let clamped_h = if h > SNES_MAX_HEIGHT {
            SNES_MAX_HEIGHT
        } else {
            h
        };
        (w, clamped_h)
    }

    /// Current interlace field parity for presentation (`Progressive`, `Even`, or `Odd`).
    #[inline]
    pub const fn current_interlace_field(&self) -> InterlaceField {
        if !self.regs.interlace() {
            InterlaceField::Progressive
        } else if self.regs.interlace_odd_field {
            InterlaceField::Odd
        } else {
            InterlaceField::Even
        }
    }

    /// Returns the rendered RGBA8888 slice for visible row `row` (`0..visible_scanlines()`).
    /// Width is 512px (`2048` bytes) if `line_is_hires[row]`, otherwise 256px (`1024` bytes).
    pub fn scanline_rgba(&self, row: usize) -> &[u8] {
        let stride = usize::from(SNES_MAX_WIDTH) * 4;
        let len = if self.line_is_hires[row] {
            512 * 4
        } else {
            256 * 4
        };
        &self.field_buf[row * stride..row * stride + len]
    }

    #[inline]
    fn read_vram_word(&self, word_addr: u16) -> u16 {
        let idx = usize::from(word_addr & 0x7FFF) * 2;
        u16::from_le_bytes([self.vram[idx], self.vram[idx + 1]])
    }

    /// Writes a PPU register (`$2100..=$213F`).
    pub fn write_register(&mut self, addr: u16, val: u8) {
        let reg = (addr & 0x3F) as u8;
        match reg {
            // $2100 INIDISP
            0x00 => self.regs.inidisp = val,
            // $2101 OBSEL
            0x01 => self.regs.obsel = val,
            // $2102 OAMADDL
            0x02 => {
                self.regs.oam_reload_addr = (self.regs.oam_reload_addr & 0x0100) | u16::from(val);
                self.regs.oam_addr = (self.regs.oam_reload_addr << 1) & 0x03FF;
            }
            // $2103 OAMADDH
            0x03 => {
                self.regs.oam_reload_addr =
                    (self.regs.oam_reload_addr & 0x00FF) | (u16::from(val & 0x01) << 8);
                self.regs.oam_priority_rotation = (val & 0x80) != 0;
                self.regs.oam_addr = (self.regs.oam_reload_addr << 1) & 0x03FF;
            }
            // $2104 OAMDATA
            0x04 => {
                let addr = usize::from(self.regs.oam_addr & 0x03FF);
                if (addr & 1) == 0 {
                    self.regs.oam_latch = val;
                }
                if addr < 512 {
                    if (addr & 1) != 0 {
                        self.oam[addr - 1] = self.regs.oam_latch;
                        self.oam[addr] = val;
                    }
                } else {
                    self.oam[512 + (addr & 0x1F)] = val;
                }
                self.regs.oam_addr = (self.regs.oam_addr + 1) & 0x03FF;
            }
            // $2105 BGMODE
            0x05 => self.regs.bgmode = val,
            // $2106 MOSAIC
            0x06 => {
                self.regs.mosaic = val;
                self.regs.mosaic_start_y = self.regs.v_counter.max(1);
            }
            // $2107..=$210A BG1SC..BG4SC
            0x07..=0x0A => self.regs.bg_sc[usize::from(reg - 0x07)] = val,
            // $210B BG12NBA, $210C BG34NBA
            0x0B => self.regs.bg_nba[0] = val,
            0x0C => self.regs.bg_nba[1] = val,
            // $210D..=$2114 BG1..4 HOFS/VOFS (+ M7HOFS/M7VOFS on $210D/$210E)
            0x0D..=0x14 => self.regs.write_bg_scroll(reg, val),
            // $2115 VMAIN
            0x15 => self.regs.vmain = val,
            // $2116 VMADDL
            0x16 => {
                self.regs.vram_addr = (self.regs.vram_addr & 0x7F00) | u16::from(val);
                let word = self.regs.remapped_vram_word_addr();
                self.regs.vram_prefetch = self.read_vram_word(word);
            }
            // $2117 VMADDH
            0x17 => {
                self.regs.vram_addr = (self.regs.vram_addr & 0x00FF) | (u16::from(val & 0x7F) << 8);
                let word = self.regs.remapped_vram_word_addr();
                self.regs.vram_prefetch = self.read_vram_word(word);
            }
            // $2118 VMDATAL
            0x18 => {
                let word = self.regs.remapped_vram_word_addr();
                self.vram[usize::from(word) * 2] = val;
                self.tile_cache.mark_dirty_word(word);
                if !self.regs.vram_inc_on_high() {
                    self.regs.vram_addr =
                        self.regs.vram_addr.wrapping_add(self.regs.vram_inc_step()) & 0x7FFF;
                }
            }
            // $2119 VMDATAH
            0x19 => {
                let word = self.regs.remapped_vram_word_addr();
                self.vram[usize::from(word) * 2 + 1] = val;
                self.tile_cache.mark_dirty_word(word);
                if self.regs.vram_inc_on_high() {
                    self.regs.vram_addr =
                        self.regs.vram_addr.wrapping_add(self.regs.vram_inc_step()) & 0x7FFF;
                }
            }
            // $211A M7SEL
            0x1A => self.regs.m7sel = val,
            // $211B M7A (updates 16×8 signed multiplier)
            0x1B => {
                self.regs.m7a = ((u16::from(val) << 8) | u16::from(self.regs.m7_latch)) as i16;
                self.regs.m7_latch = val;
                self.regs.update_mpy();
            }
            // $211C M7B (updates 16×8 signed multiplier)
            0x1C => {
                self.regs.m7b = ((u16::from(val) << 8) | u16::from(self.regs.m7_latch)) as i16;
                self.regs.m7_latch = val;
                self.regs.update_mpy();
            }
            // $211D M7C
            0x1D => {
                self.regs.m7c = ((u16::from(val) << 8) | u16::from(self.regs.m7_latch)) as i16;
                self.regs.m7_latch = val;
            }
            // $211E M7D
            0x1E => {
                self.regs.m7d = ((u16::from(val) << 8) | u16::from(self.regs.m7_latch)) as i16;
                self.regs.m7_latch = val;
            }
            // $211F M7X
            0x1F => {
                let raw = (u16::from(val) << 8) | u16::from(self.regs.m7_latch);
                self.regs.m7x = sign_extend_13(raw);
                self.regs.m7_latch = val;
            }
            // $2120 M7Y
            0x20 => {
                let raw = (u16::from(val) << 8) | u16::from(self.regs.m7_latch);
                self.regs.m7y = sign_extend_13(raw);
                self.regs.m7_latch = val;
            }
            // $2121 CGADD
            0x21 => self.regs.cgram_addr = u16::from(val) << 1,
            // $2122 CGDATA
            0x22 => {
                let addr = usize::from(self.regs.cgram_addr & 0x01FF);
                if (addr & 1) == 0 {
                    self.regs.cgram_latch = val;
                } else {
                    self.cgram[addr >> 1] =
                        (u16::from(val & 0x7F) << 8) | u16::from(self.regs.cgram_latch);
                }
                self.regs.cgram_addr = (self.regs.cgram_addr + 1) & 0x01FF;
            }
            // $2123..=$212B Windows
            0x23 => self.regs.w12sel = val,
            0x24 => self.regs.w34sel = val,
            0x25 => self.regs.wobjsel = val,
            0x26 => self.regs.wh0 = val,
            0x27 => self.regs.wh1 = val,
            0x28 => self.regs.wh2 = val,
            0x29 => self.regs.wh3 = val,
            0x2A => self.regs.wbglog = val,
            0x2B => self.regs.wobjlog = val,
            // $212C..=$212F TM/TS/TMW/TSW
            0x2C => self.regs.tm = val,
            0x2D => self.regs.ts = val,
            0x2E => self.regs.tmw = val,
            0x2F => self.regs.tsw = val,
            // $2130 CGWSEL
            0x30 => self.regs.cgwsel = val,
            // $2131 CGADSUB
            0x31 => self.regs.cgadsub = val,
            // $2132 COLDATA
            0x32 => {
                let intensity = val & 0x1F;
                if (val & 0x20) != 0 {
                    self.regs.fixed_r = intensity;
                }
                if (val & 0x40) != 0 {
                    self.regs.fixed_g = intensity;
                }
                if (val & 0x80) != 0 {
                    self.regs.fixed_b = intensity;
                }
            }
            // $2133 SETINI
            0x33 => self.regs.setini = val,
            _ => {}
        }
    }

    /// Reads a PPU register (`$2100..=$213F`), returning exact PPU1/PPU2 MDR or `open_bus`
    /// values on unmapped/write-only addresses.
    pub fn read_register(&mut self, addr: u16, open_bus: u8) -> u8 {
        let reg = (addr & 0x3F) as u8;
        match reg {
            // $2134..=$2136 MPYL/M/H (signed 24-bit M7A * M7B_hi product)
            0x34 => {
                let v = (self.regs.mpy_result & 0xFF) as u8;
                self.regs.ppu1_mdr = v;
                v
            }
            0x35 => {
                let v = ((self.regs.mpy_result >> 8) & 0xFF) as u8;
                self.regs.ppu1_mdr = v;
                v
            }
            0x36 => {
                let v = ((self.regs.mpy_result >> 16) & 0xFF) as u8;
                self.regs.ppu1_mdr = v;
                v
            }
            // $2137 SLHV: latch H/V beam counters; returns CPU open bus
            0x37 => {
                self.regs.latch_hv();
                open_bus
            }
            // $2138 OAMDATAREAD
            0x38 => {
                let a = usize::from(self.regs.oam_addr & 0x03FF);
                let v = if a < 512 {
                    self.oam[a]
                } else {
                    self.oam[512 + (a & 0x1F)]
                };
                self.regs.oam_addr = (self.regs.oam_addr + 1) & 0x03FF;
                self.regs.ppu1_mdr = v;
                v
            }
            // $2139 VMDATALREAD (prefetch buffer returned first; reload before increment!)
            0x39 => {
                let v = (self.regs.vram_prefetch & 0xFF) as u8;
                if !self.regs.vram_inc_on_high() {
                    let word = self.regs.remapped_vram_word_addr();
                    self.regs.vram_prefetch = self.read_vram_word(word);
                    self.regs.vram_addr =
                        self.regs.vram_addr.wrapping_add(self.regs.vram_inc_step()) & 0x7FFF;
                }
                self.regs.ppu1_mdr = v;
                v
            }
            // $213A VMDATAHREAD
            0x3A => {
                let v = ((self.regs.vram_prefetch >> 8) & 0xFF) as u8;
                if self.regs.vram_inc_on_high() {
                    let word = self.regs.remapped_vram_word_addr();
                    self.regs.vram_prefetch = self.read_vram_word(word);
                    self.regs.vram_addr =
                        self.regs.vram_addr.wrapping_add(self.regs.vram_inc_step()) & 0x7FFF;
                }
                self.regs.ppu1_mdr = v;
                v
            }
            // $213B CGDATAREAD (bit 7 of high byte comes from PPU2 MDR)
            0x3B => {
                let a = usize::from(self.regs.cgram_addr & 0x01FF);
                let entry = self.cgram[a >> 1];
                let v = if (a & 1) == 0 {
                    (entry & 0xFF) as u8
                } else {
                    ((entry >> 8) as u8 & 0x7F) | (self.regs.ppu2_mdr & 0x80)
                };
                self.regs.cgram_addr = (self.regs.cgram_addr + 1) & 0x01FF;
                self.regs.ppu2_mdr = v;
                v
            }
            // $213C OPHCT (9-bit H-counter latch, 2-byte toggle)
            0x3C => {
                let v = if !self.regs.ophct_high {
                    (self.regs.h_latch & 0xFF) as u8
                } else {
                    (self.regs.ppu2_mdr & 0xFE) | (((self.regs.h_latch >> 8) & 1) as u8)
                };
                self.regs.ophct_high = !self.regs.ophct_high;
                self.regs.ppu2_mdr = v;
                v
            }
            // $213D OPVCT (9-bit V-counter latch, 2-byte toggle)
            0x3D => {
                let v = if !self.regs.opvct_high {
                    (self.regs.v_latch & 0xFF) as u8
                } else {
                    (self.regs.ppu2_mdr & 0xFE) | (((self.regs.v_latch >> 8) & 1) as u8)
                };
                self.regs.opvct_high = !self.regs.opvct_high;
                self.regs.ppu2_mdr = v;
                v
            }
            // $213E STAT77 (PPU1 status: bit 7 Time Over, bit 6 Range Over, bits 3..0 rev 1)
            0x3E => {
                let v = (u8::from(self.regs.obj_time_over) << 7)
                    | (u8::from(self.regs.obj_range_over) << 6)
                    | (self.regs.ppu1_mdr & 0x10)
                    | 0x01;
                self.regs.ppu1_mdr = v;
                v
            }
            // $213F STAT78 (PPU2 status: bit 7 interlace field, bit 6 HV latched, bit 4 PAL, bits 3..0 rev 3)
            0x3F => {
                let v = (u8::from(self.regs.interlace_odd_field) << 7)
                    | (u8::from(self.regs.hv_latched) << 6)
                    | (self.regs.ppu2_mdr & 0x20)
                    | self.regs.region.stat78_pal_bit()
                    | 0x03;
                self.regs.hv_latched = false;
                self.regs.ophct_high = false;
                self.regs.opvct_high = false;
                self.regs.ppu2_mdr = v;
                v
            }
            // Write-only PPU1 addresses return PPU1 MDR open bus on hardware.
            0x04..=0x06 | 0x08..=0x0A | 0x14..=0x16 | 0x18..=0x1A | 0x24..=0x26 | 0x28..=0x2A => {
                self.regs.ppu1_mdr
            }
            _ => open_bus,
        }
    }

    /// Initializes per-frame PPU state at scanline 0, dot 0.
    pub fn begin_frame(&mut self) {
        self.regs.frame_hires = false;
        self.regs.mosaic_start_y = 1;
        if !self.regs.forced_blank() {
            self.regs.obj_range_over = false;
            self.regs.obj_time_over = false;
            self.regs.oam_addr = (self.regs.oam_reload_addr << 1) & 0x03FF;
        }
    }

    /// Renders a single visible scanline (`line` in `1..=visible_scanlines()`).
    pub fn render_scanline(&mut self, line: u16, video_opts: SnesVideoOptions) {
        if line == 0 || line > SNES_MAX_FIELD_HEIGHT {
            return;
        }
        self.regs.v_counter = line;
        let row = usize::from(line - 1);
        let stride = usize::from(SNES_MAX_WIDTH) * 4;
        let dst = &mut self.field_buf[row * stride..row * stride + stride];
        let is_hires = render::render_scanline(
            &mut self.regs,
            &self.vram,
            &self.cgram,
            &self.oam,
            &mut self.tile_cache,
            line,
            self.debug_layer_mask,
            video_opts,
            dst,
        );
        self.line_is_hires[row] = is_hires;
        if is_hires {
            self.regs.frame_hires = true;
        }
    }

    /// Advances frame counters and toggles interlace field parity (`STAT78` bit 7).
    pub fn end_frame(&mut self) {
        self.regs.frame_count = self.regs.frame_count.wrapping_add(1);
        self.regs.interlace_odd_field = !self.regs.interlace_odd_field;
    }

    /// Copies one `field_buf` row (expanding 256 -> 512 if `target_hires && !src_hires`) into `dst`.
    #[inline]
    fn write_field_row_scaled(&self, row: usize, target_hires: bool, dst: &mut [u8]) {
        let stride = usize::from(SNES_MAX_WIDTH) * 4;
        let src = &self.field_buf[row * stride..];
        let src_hires = self.line_is_hires[row];
        if !target_hires {
            dst[..256 * 4].copy_from_slice(&src[..256 * 4]);
        } else if src_hires {
            dst[..512 * 4].copy_from_slice(&src[..512 * 4]);
        } else {
            for x in 0..256usize {
                let p = &src[x * 4..x * 4 + 4];
                let d = x * 8;
                dst[d..d + 4].copy_from_slice(p);
                dst[d + 4..d + 8].copy_from_slice(p);
            }
        }
    }

    /// Copies one `weave_buf` row (expanding 256 -> 512 if needed) into `dst`.
    #[inline]
    fn write_weave_row_scaled(&self, weave_y: usize, target_hires: bool, dst: &mut [u8]) {
        let stride = usize::from(SNES_MAX_WIDTH) * 4;
        let src = &self.weave_buf[weave_y * stride..];
        let src_hires = self.weave_row_hires[weave_y];
        if !target_hires {
            dst[..256 * 4].copy_from_slice(&src[..256 * 4]);
        } else if src_hires {
            dst[..512 * 4].copy_from_slice(&src[..512 * 4]);
        } else {
            for x in 0..256usize {
                let p = &src[x * 4..x * 4 + 4];
                let d = x * 8;
                dst[d..d + 4].copy_from_slice(p);
                dst[d + 4..d + 8].copy_from_slice(p);
            }
        }
    }

    /// Presents the rendered frame into `sink`, applying progressive presentation or
    /// Bob/Weave deinterlacing when `SETINI` interlace is active.
    ///
    /// Overscan + Interlace (`478` internal lines) is cleanly center-cropped to `448` lines
    /// (`SNES_MAX_HEIGHT`) so `VideoSink::surface_mut` never fails on standard `512 × 448`
    /// host framebuffers.
    pub fn present_to_sink<S: VideoSink + ?Sized>(
        &mut self,
        sink: &mut S,
        video_opts: SnesVideoOptions,
    ) {
        let target_hires = self.regs.frame_hires;
        let out_w: u16 = if target_hires { 512 } else { 256 };
        let field_h = usize::from(self.regs.visible_lines());
        let interlaced = self.regs.interlace();
        let field = self.current_interlace_field();

        if !interlaced {
            let out_h = field_h as u16;
            if let Some(mut surface) = sink.surface_mut(0, out_w, out_h, PixelFormat::Rgba8888) {
                for y in 0..field_h {
                    if let Some(dst_row) = surface.row_mut(y as u16) {
                        self.write_field_row_scaled(y, target_hires, dst_row);
                    }
                }
            }
            sink.present(0, out_w, out_h, PixelFormat::Rgba8888, field);
            return;
        }

        // Update persistent two-field weave buffer with the active field's scanlines.
        let field_offset = usize::from(self.regs.interlace_odd_field);
        let stride = usize::from(SNES_MAX_WIDTH) * 4;
        for y in 0..field_h {
            let weave_y = y * 2 + field_offset;
            let src_start = y * stride;
            let dst_start = weave_y * stride;
            let copy_bytes = if self.line_is_hires[y] {
                512 * 4
            } else {
                256 * 4
            };
            self.weave_buf[dst_start..dst_start + copy_bytes]
                .copy_from_slice(&self.field_buf[src_start..src_start + copy_bytes]);
            self.weave_row_hires[weave_y] = self.line_is_hires[y];
        }

        // Clamp/center-crop 478-line overscan+interlace to <= 448 lines (matching SNES_DESCRIPTOR).
        let raw_h = field_h * 2;
        let out_h = raw_h.min(usize::from(SNES_MAX_HEIGHT));
        let crop_top = (raw_h - out_h) / 2;

        if let Some(mut surface) = sink.surface_mut(0, out_w, out_h as u16, PixelFormat::Rgba8888) {
            match video_opts.deinterlace {
                SnesDeinterlaceMode::Weave => {
                    for out_y in 0..out_h {
                        let weave_y = crop_top + out_y;
                        if let Some(dst_row) = surface.row_mut(out_y as u16) {
                            self.write_weave_row_scaled(weave_y, target_hires, dst_row);
                        }
                    }
                }
                SnesDeinterlaceMode::Bob => {
                    let row_bytes = usize::from(out_w) * 4;
                    let mut row_a = [0u8; 512 * 4];
                    let mut row_b = [0u8; 512 * 4];

                    for out_y in 0..out_h {
                        let full_y = crop_top + out_y;
                        let Some(dst_row) = surface.row_mut(out_y as u16) else {
                            continue;
                        };
                        if (full_y & 1) == field_offset {
                            // Exact line present in the active field.
                            let f_row = (full_y >> 1).min(field_h - 1);
                            self.write_field_row_scaled(f_row, target_hires, dst_row);
                        } else {
                            // Interpolate vertically between adjacent scanlines of the active field.
                            let (f0, f1) = if field_offset == 0 {
                                // Even field: odd line `2*k+1` interpolates field lines `k` and `k+1`.
                                let k = full_y >> 1;
                                (k.min(field_h - 1), (k + 1).min(field_h - 1))
                            } else {
                                // Odd field: even line `2*k` interpolates field lines `k-1` and `k`.
                                let k = full_y >> 1;
                                (k.saturating_sub(1).min(field_h - 1), k.min(field_h - 1))
                            };
                            self.write_field_row_scaled(f0, target_hires, &mut row_a[..row_bytes]);
                            if f0 == f1 {
                                dst_row[..row_bytes].copy_from_slice(&row_a[..row_bytes]);
                            } else {
                                self.write_field_row_scaled(
                                    f1,
                                    target_hires,
                                    &mut row_b[..row_bytes],
                                );
                                for i in 0..row_bytes {
                                    self.bob_row_scratch[i] =
                                        ((u16::from(row_a[i]) + u16::from(row_b[i])) >> 1) as u8;
                                }
                                dst_row[..row_bytes]
                                    .copy_from_slice(&self.bob_row_scratch[..row_bytes]);
                            }
                        }
                    }
                }
            }
        }

        sink.present(0, out_w, out_h as u16, PixelFormat::Rgba8888, field);
    }

    // -------------------------------------------------------------------------
    // SaveState & Memory Inspection Accessors (4 WMLT Sections: PPU/VRAM/CGRAM/OAM)
    // -------------------------------------------------------------------------

    /// Returns a serializable snapshot of PPU registers, latches, and counters (`"PPU"` section).
    #[inline]
    pub fn regs_snapshot(&self) -> PpuRegsSnapshot {
        self.regs.clone()
    }

    /// Restores PPU registers, latches, and counters from a snapshot.
    #[inline]
    pub fn load_regs_snapshot(&mut self, snap: PpuRegsSnapshot) {
        self.regs = snap;
    }

    /// Returns raw 64 KiB VRAM bytes (`"VRAM"` section).
    #[inline]
    pub fn vram_bytes(&self) -> &[u8] {
        &self.vram
    }

    /// Loads 64 KiB VRAM bytes and invalidates the decoded tile cache.
    pub fn load_vram_bytes(&mut self, bytes: &[u8]) -> Result<(), CoreError> {
        if bytes.len() != VRAM_BYTES {
            return Err(CoreError::InvalidState(format!(
                "invalid VRAM section length: expected {VRAM_BYTES}, got {}",
                bytes.len()
            )));
        }
        self.vram.copy_from_slice(bytes);
        self.tile_cache.invalidate_all();
        Ok(())
    }

    /// Exports 512-byte little-endian CGRAM (`"CGRAM"` section).
    pub fn cgram_bytes(&self) -> [u8; CGRAM_BYTES] {
        let mut out = [0u8; CGRAM_BYTES];
        for (i, &entry) in self.cgram.iter().enumerate() {
            let le = entry.to_le_bytes();
            out[i * 2] = le[0];
            out[i * 2 + 1] = le[1];
        }
        out
    }

    /// Direct immutable access to the 256 15-bit BGR555 CGRAM palette entries.
    #[inline]
    pub const fn cgram_u16(&self) -> &[u16; 256] {
        &self.cgram
    }

    /// Loads 512-byte little-endian CGRAM.
    pub fn load_cgram_bytes(&mut self, bytes: &[u8]) -> Result<(), CoreError> {
        if bytes.len() != CGRAM_BYTES {
            return Err(CoreError::InvalidState(format!(
                "invalid CGRAM section length: expected {CGRAM_BYTES}, got {}",
                bytes.len()
            )));
        }
        for i in 0..256 {
            self.cgram[i] = u16::from_le_bytes([bytes[i * 2], bytes[i * 2 + 1]]) & 0x7FFF;
        }
        Ok(())
    }

    /// Returns raw 544-byte OAM (`"OAM"` section).
    #[inline]
    pub const fn oam_bytes(&self) -> &[u8; OAM_BYTES] {
        &self.oam
    }

    /// Loads 544-byte OAM.
    pub fn load_oam_bytes(&mut self, bytes: &[u8]) -> Result<(), CoreError> {
        if bytes.len() != OAM_BYTES {
            return Err(CoreError::InvalidState(format!(
                "invalid OAM section length: expected {OAM_BYTES}, got {}",
                bytes.len()
            )));
        }
        self.oam.copy_from_slice(bytes);
        Ok(())
    }

    /// Writes the 4 canonical SNES PPU WMLT SaveState sections (`"PPU"`, `"VRAM"`, `"CGRAM"`, `"OAM"`).
    pub fn save_sections(&self, writer: &mut SaveStateWriter) -> Result<(), CoreError> {
        writer.write_section_serde("PPU", 1, &self.regs)?;
        writer.write_section_bytes("VRAM", 1, &self.vram)?;
        writer.write_section_bytes("CGRAM", 1, &self.cgram_bytes())?;
        writer.write_section_bytes("OAM", 1, &self.oam)?;
        Ok(())
    }

    /// Restores the 4 canonical SNES PPU WMLT SaveState sections (`"PPU"`, `"VRAM"`, `"CGRAM"`, `"OAM"`).
    pub fn load_sections(&mut self, reader: &SaveStateReader) -> Result<(), CoreError> {
        let regs: PpuRegs = reader.read_section_exact_version("PPU", 1)?;
        let (vram_ver, vram_data) = reader.read_section_bytes("VRAM")?;
        if vram_ver != 1 {
            return Err(CoreError::InvalidState(format!(
                "unsupported VRAM section version {vram_ver}"
            )));
        }
        let (cgram_ver, cgram_data) = reader.read_section_bytes("CGRAM")?;
        if cgram_ver != 1 {
            return Err(CoreError::InvalidState(format!(
                "unsupported CGRAM section version {cgram_ver}"
            )));
        }
        let (oam_ver, oam_data) = reader.read_section_bytes("OAM")?;
        if oam_ver != 1 {
            return Err(CoreError::InvalidState(format!(
                "unsupported OAM section version {oam_ver}"
            )));
        }
        self.load_regs_snapshot(regs);
        self.load_vram_bytes(vram_data)?;
        self.load_cgram_bytes(cgram_data)?;
        self.load_oam_bytes(oam_data)?;
        Ok(())
    }

    /// Side-effect-free peek of a PPU register (`$2100..=$213F`) for debuggers/disassemblers.
    pub fn peek_register(&self, addr: u16, open_bus: u8) -> u8 {
        let reg = (addr & 0x3F) as u8;
        match reg {
            0x34 => (self.regs.mpy_result & 0xFF) as u8,
            0x35 => ((self.regs.mpy_result >> 8) & 0xFF) as u8,
            0x36 => ((self.regs.mpy_result >> 16) & 0xFF) as u8,
            0x38 => {
                let a = usize::from(self.regs.oam_addr & 0x03FF);
                if a < 512 {
                    self.oam[a]
                } else {
                    self.oam[512 + (a & 0x1F)]
                }
            }
            0x39 => (self.regs.vram_prefetch & 0xFF) as u8,
            0x3A => ((self.regs.vram_prefetch >> 8) & 0xFF) as u8,
            0x3B => {
                let a = usize::from(self.regs.cgram_addr & 0x01FF);
                let entry = self.cgram[a >> 1];
                if (a & 1) == 0 {
                    (entry & 0xFF) as u8
                } else {
                    ((entry >> 8) as u8 & 0x7F) | (self.regs.ppu2_mdr & 0x80)
                }
            }
            0x3C => {
                if !self.regs.ophct_high {
                    (self.regs.h_latch & 0xFF) as u8
                } else {
                    (self.regs.ppu2_mdr & 0xFE) | (((self.regs.h_latch >> 8) & 1) as u8)
                }
            }
            0x3D => {
                if !self.regs.opvct_high {
                    (self.regs.v_latch & 0xFF) as u8
                } else {
                    (self.regs.ppu2_mdr & 0xFE) | (((self.regs.v_latch >> 8) & 1) as u8)
                }
            }
            0x3E => {
                (u8::from(self.regs.obj_time_over) << 7)
                    | (u8::from(self.regs.obj_range_over) << 6)
                    | (self.regs.ppu1_mdr & 0x10)
                    | 0x01
            }
            0x3F => {
                (u8::from(self.regs.interlace_odd_field) << 7)
                    | (u8::from(self.regs.hv_latched) << 6)
                    | (self.regs.ppu2_mdr & 0x20)
                    | self.regs.region.stat78_pal_bit()
                    | 0x03
            }
            0x04..=0x06 | 0x08..=0x0A | 0x14..=0x16 | 0x18..=0x1A | 0x24..=0x26 | 0x28..=0x2A => {
                self.regs.ppu1_mdr
            }
            _ => open_bus,
        }
    }

    /// Writes bytes directly into VRAM for `DebugInspector::write_memory` and invalidates dirty tiles.
    pub fn write_vram_debug(&mut self, offset: usize, data: &[u8]) -> usize {
        if offset >= VRAM_BYTES {
            return 0;
        }
        let n = data.len().min(VRAM_BYTES - offset);
        self.vram[offset..offset + n].copy_from_slice(&data[..n]);
        for byte_idx in offset..offset + n {
            self.tile_cache.mark_dirty_word((byte_idx >> 1) as u16);
        }
        n
    }

    /// Writes bytes directly into little-endian CGRAM for `DebugInspector::write_memory`.
    pub fn write_cgram_debug(&mut self, offset: usize, data: &[u8]) -> usize {
        if offset >= CGRAM_BYTES {
            return 0;
        }
        let mut raw = self.cgram_bytes();
        let n = data.len().min(CGRAM_BYTES - offset);
        raw[offset..offset + n].copy_from_slice(&data[..n]);
        for i in 0..256 {
            self.cgram[i] = u16::from_le_bytes([raw[i * 2], raw[i * 2 + 1]]) & 0x7FFF;
        }
        n
    }

    /// Writes bytes directly into OAM for `DebugInspector::write_memory`.
    pub fn write_oam_debug(&mut self, offset: usize, data: &[u8]) -> usize {
        if offset >= OAM_BYTES {
            return 0;
        }
        let n = data.len().min(OAM_BYTES - offset);
        self.oam[offset..offset + n].copy_from_slice(&data[..n]);
        n
    }

    /// Renders a `128 × 128` RGBA8888 atlas of 256 4bpp VRAM tiles starting at BG1's character
    /// base word address for [`wasmulator_core_api::VideoDebugSnapshot`].
    pub fn render_tile_atlas_rgba(&self) -> Vec<u8> {
        let mut rgba = vec![0u8; 128 * 128 * 4];
        let chr_base_byte = (usize::from(self.regs.bg_chr_base_word(0)) * 2) & (VRAM_BYTES - 1);
        let bright = self.regs.brightness().max(15);
        for tile_idx in 0..256usize {
            let tx = (tile_idx & 15) * 8;
            let ty = (tile_idx >> 4) * 8;
            let tile_base = (chr_base_byte + tile_idx * 32) & (VRAM_BYTES - 1);
            for row in 0..8usize {
                let p0 = self.vram[(tile_base + row * 2) & (VRAM_BYTES - 1)];
                let p1 = self.vram[(tile_base + row * 2 + 1) & (VRAM_BYTES - 1)];
                let p2 = self.vram[(tile_base + 16 + row * 2) & (VRAM_BYTES - 1)];
                let p3 = self.vram[(tile_base + 16 + row * 2 + 1) & (VRAM_BYTES - 1)];
                let dst_y = ty + row;
                for col in 0..8usize {
                    let shift = 7 - col;
                    let c = ((p0 >> shift) & 1)
                        | (((p1 >> shift) & 1) << 1)
                        | (((p2 >> shift) & 1) << 2)
                        | (((p3 >> shift) & 1) << 3);
                    let px = tile_cache::bgr555_to_rgba(self.cgram[usize::from(c)], bright);
                    let off = (dst_y * 128 + tx + col) * 4;
                    rgba[off..off + 4].copy_from_slice(&px);
                }
            }
        }
        rgba
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use wasmulator_core_api::{OwnedFramebuffer, SystemId};

    fn write_cgram_entry(ppu: &mut Ppu, idx: u8, bgr555: u16) {
        ppu.write_register(0x2121, idx);
        ppu.write_register(0x2122, (bgr555 & 0xFF) as u8);
        ppu.write_register(0x2122, ((bgr555 >> 8) & 0x7F) as u8);
    }

    fn write_vram_word(ppu: &mut Ppu, word_addr: u16, val: u16) {
        ppu.write_register(0x2115, 0x80); // inc on high, step +1
        ppu.write_register(0x2116, (word_addr & 0xFF) as u8);
        ppu.write_register(0x2117, ((word_addr >> 8) & 0x7F) as u8);
        ppu.write_register(0x2118, (val & 0xFF) as u8);
        ppu.write_register(0x2119, (val >> 8) as u8);
    }

    /// Writes a solid 8×8 2bpp tile filled with `color` (`0..=3`) at word address `base_word`.
    fn write_solid_2bpp_tile(ppu: &mut Ppu, base_word: u16, color: u8) {
        let p0 = if (color & 1) != 0 { 0xFF } else { 0x00 };
        let p1 = if (color & 2) != 0 { 0xFF } else { 0x00 };
        let w = u16::from_le_bytes([p0, p1]);
        for r in 0..8u16 {
            write_vram_word(ppu, base_word + r, w);
        }
    }

    /// Writes a solid 8×8 4bpp tile filled with `color` (`0..=15`) at word address `base_word`.
    fn write_solid_4bpp_tile(ppu: &mut Ppu, base_word: u16, color: u8) {
        let p0 = if (color & 1) != 0 { 0xFF } else { 0x00 };
        let p1 = if (color & 2) != 0 { 0xFF } else { 0x00 };
        let p2 = if (color & 4) != 0 { 0xFF } else { 0x00 };
        let p3 = if (color & 8) != 0 { 0xFF } else { 0x00 };
        let w01 = u16::from_le_bytes([p0, p1]);
        let w23 = u16::from_le_bytes([p2, p3]);
        for r in 0..8u16 {
            write_vram_word(ppu, base_word + r, w01);
            write_vram_word(ppu, base_word + 8 + r, w23);
        }
    }

    /// Writes a solid 8×8 8bpp tile filled with `color` (`0..=255`) at word address `base_word`.
    fn write_solid_8bpp_tile(ppu: &mut Ppu, base_word: u16, color: u8) {
        for plane_pair in 0..4u16 {
            let p_lo = if (color & (1 << (plane_pair * 2))) != 0 {
                0xFF
            } else {
                0x00
            };
            let p_hi = if (color & (1 << (plane_pair * 2 + 1))) != 0 {
                0xFF
            } else {
                0x00
            };
            let w = u16::from_le_bytes([p_lo, p_hi]);
            for r in 0..8u16 {
                write_vram_word(ppu, base_word + plane_pair * 8 + r, w);
            }
        }
    }

    fn write_oam_sprite(ppu: &mut Ppu, idx: u16, x: i16, y: u8, tile: u8, attr: u8, large: bool) {
        // Write 4 bytes in low OAM table
        ppu.write_register(0x2102, ((idx * 2) & 0xFF) as u8);
        ppu.write_register(0x2103, (((idx * 2) >> 8) & 1) as u8);
        ppu.write_register(0x2104, (x & 0xFF) as u8);
        ppu.write_register(0x2104, y);
        ppu.write_register(0x2104, tile);
        ppu.write_register(0x2104, attr);

        // Update high OAM table entry (2 bits per sprite)
        let hi_byte_idx = 512 + (idx as usize >> 2);
        let shift = (idx as usize & 3) * 2;
        let x_msb = if x < 0 { 1u8 } else { 0u8 };
        let bits = x_msb | (u8::from(large) << 1);
        let mut cur = ppu.oam[hi_byte_idx];
        cur &= !(0x03 << shift);
        cur |= bits << shift;
        ppu.oam[hi_byte_idx] = cur;
    }

    fn hide_all_sprites(ppu: &mut Ppu) {
        // Place all 128 sprites at Y = 240 (off-screen on 224-line display), matching real games.
        for i in 0..128u16 {
            write_oam_sprite(ppu, i, 0, 240, 0, 0, false);
        }
    }

    #[test]
    fn vram_prefetch_remap_multiplier_and_hv_latches() {
        let mut ppu = Ppu::new(SnesRegion::Pal);
        assert_eq!(ppu.read_register(0x213F, 0x00) & 0x1F, 0x13); // PAL + PPU2 rev 3

        // VRAM write + prefetch + dummy-read quirk check
        write_vram_word(&mut ppu, 0x0000, 0x1234);
        write_vram_word(&mut ppu, 0x0001, 0xABCD);
        ppu.write_register(0x2115, 0x80);
        ppu.write_register(0x2116, 0x00);
        ppu.write_register(0x2117, 0x00);
        // First word (prefetched by VMADD)
        assert_eq!(ppu.read_register(0x2139, 0), 0x34);
        assert_eq!(ppu.read_register(0x213A, 0), 0x12);
        // Second word (real read #0 after dummy)
        assert_eq!(ppu.read_register(0x2139, 0), 0x34);
        assert_eq!(ppu.read_register(0x213A, 0), 0x12);
        // Third word (word 1)
        assert_eq!(ppu.read_register(0x2139, 0), 0xCD);
        assert_eq!(ppu.read_register(0x213A, 0), 0xAB);

        // VRAM address remap modes (8-bit, 9-bit, 10-bit rotation) & step sizes (+1/+32/+128)
        ppu.write_register(0x2115, 0x04); // 8-bit remap, inc low, +1
        ppu.write_register(0x2116, 0b001_00010); // BBB=1, ccccc=2 -> cccccBBB = 0b00010_001 = 0x11
        ppu.write_register(0x2117, 0x01);
        assert_eq!(ppu.regs.remapped_vram_word_addr(), 0x0111);

        ppu.write_register(0x2115, 0x08); // 9-bit remap
        ppu.write_register(0x2116, 0b01_000011);
        ppu.write_register(0x2117, 0b0000_0001); // BBB = 0b101 = 5, cccccc = 3 -> 0b000011_101 = 0x1D
        assert_eq!(ppu.regs.remapped_vram_word_addr(), 0x001D);

        ppu.write_register(0x2115, 0x0C); // 10-bit remap
        ppu.write_register(0x2116, 0b1_0000001);
        ppu.write_register(0x2117, 0b0000_0010); // BBB = 0b101 = 5, ccccccc = 1 -> 0b0000001_101 = 0x0D
        assert_eq!(ppu.regs.remapped_vram_word_addr(), 0x000D);

        // OAM low-table word-commit vs high-table immediate write + OAMDATAREAD ($2138)
        ppu.write_register(0x2102, 0x00);
        ppu.write_register(0x2103, 0x00);
        ppu.write_register(0x2104, 0x55); // even write latches only
        assert_eq!(ppu.oam[0], 0x00);
        ppu.write_register(0x2104, 0xAA); // odd write commits both bytes
        assert_eq!(ppu.oam[0], 0x55);
        assert_eq!(ppu.oam[1], 0xAA);
        // High table at word 0x100 (byte 512) writes immediately on even byte
        ppu.write_register(0x2102, 0x00);
        ppu.write_register(0x2103, 0x01);
        ppu.write_register(0x2104, 0xCC);
        assert_eq!(ppu.oam[512], 0xCC);
        // Read back via $2138
        ppu.write_register(0x2102, 0x00);
        ppu.write_register(0x2103, 0x00);
        assert_eq!(ppu.read_register(0x2138, 0), 0x55);
        assert_eq!(ppu.read_register(0x2138, 0), 0xAA);

        // CGRAM write + readback ($213B)
        write_cgram_entry(&mut ppu, 7, 0x5678);
        ppu.write_register(0x2121, 7);
        assert_eq!(ppu.read_register(0x213B, 0), 0x78);
        assert_eq!(ppu.read_register(0x213B, 0) & 0x7F, 0x56);

        // Signed 16×8 hardware multiplier: -300 * 50 = -15000 (0xFFC568)
        ppu.write_register(0x211B, ((-300i16) as u16 & 0xFF) as u8);
        ppu.write_register(0x211B, (((-300i16) as u16 >> 8) & 0xFF) as u8);
        ppu.write_register(0x211C, 50u8);
        let lo = ppu.read_register(0x2134, 0);
        let mid = ppu.read_register(0x2135, 0);
        let hi = ppu.read_register(0x2136, 0);
        let raw24 = u32::from(lo) | (u32::from(mid) << 8) | (u32::from(hi) << 16);
        assert_eq!(raw24, ((-15_000i32) as u32) & 0x00FF_FFFF);

        // H/V beam counter latch ($2137 -> $213C/$213D + $213F reset)
        ppu.set_hv_counters(0x12A, 0x105);
        assert_eq!(ppu.read_register(0x2137, 0x5A), 0x5A); // open bus returned
        assert_eq!(ppu.read_register(0x213C, 0), 0x2A);
        assert_eq!(ppu.read_register(0x213C, 0) & 1, 1);
        assert_eq!(ppu.read_register(0x213D, 0), 0x05);
        assert_eq!(ppu.read_register(0x213D, 0) & 1, 1);
        let stat78 = ppu.read_register(0x213F, 0);
        assert_ne!(stat78 & 0x40, 0); // HV latched flag was set
        assert_eq!(ppu.read_register(0x213F, 0) & 0x40, 0); // Cleared by read

        // Dual-latch BG1HOFS quirk check (normal + interleaved VOFS)
        ppu.write_register(0x210D, 0x35); // low byte
        ppu.write_register(0x210D, 0x01); // high byte -> 0x0135
        assert_eq!(ppu.regs.bg_hofs[0], 0x0135);
        ppu.write_register(0x210D, 0x23); // bg_ofs_latch = 0x23, bg_hofs_latch = 0x23 (low3 = 3)
        ppu.write_register(0x210E, 0x40); // bg_ofs_latch = 0x40, bg_hofs_latch still 0x23
        ppu.write_register(0x210D, 0x02); // (2 << 8) | (0x40 & !7) | (0x23 & 7) = 0x0243
        assert_eq!(ppu.regs.bg_hofs[0], 0x0243);
    }

    #[test]
    fn render_bg_modes_0_1_2_3_4_5_6_and_bg3_priority_direct_color_opt_mosaic() {
        let opts = SnesVideoOptions::default();

        // Mode 0: 4 separate 2bpp palette banks (BG1=0..31, BG2=32..63, BG3=64..95, BG4=96..127)
        let mut ppu = Ppu::new(SnesRegion::Ntsc);
        ppu.write_register(0x2100, 0x0F); // Full brightness, unblank
        ppu.write_register(0x2105, 0x00); // Mode 0
        ppu.write_register(0x2107, 0x00); // BG1 map @ $0000
        ppu.write_register(0x2108, 0x04); // BG2 map @ $0400
        ppu.write_register(0x210B, 0x11); // BG1 & BG2 chr @ $1000
        ppu.write_register(0x212C, 0x03); // TM = BG1 | BG2
        write_cgram_entry(&mut ppu, 1, 0x001F); // BG1 pal 0 color 1 = Red
        write_cgram_entry(&mut ppu, 33, 0x03E0); // BG2 pal 0 color 1 = Green (offset +32!)
        write_solid_2bpp_tile(&mut ppu, 0x1008, 1); // tile 1 = color 1
        write_vram_word(&mut ppu, 0x0000, 0x0001); // BG1 col 0: low prio
        write_vram_word(&mut ppu, 0x0400, 0x2001); // BG2 col 0: HIGH prio (beats BG1 low!)
        ppu.begin_frame();
        ppu.render_scanline(1, opts);
        assert_eq!(&ppu.scanline_rgba(0)[0..4], &[0, 255, 0, 255]); // BG2 high prio wins!

        // Mode 1: BG3 priority bit ($2105 bit 3) elevates BG3.1 over BG1.1!
        ppu.reset(true);
        ppu.write_register(0x2100, 0x0F);
        ppu.write_register(0x2105, 0x09); // Mode 1 + BG3 priority!
        ppu.write_register(0x2107, 0x00); // BG1 map @ $0000
        ppu.write_register(0x2109, 0x08); // BG3 map @ $0800
        ppu.write_register(0x210B, 0x01); // BG1 chr @ $1000
        ppu.write_register(0x210C, 0x02); // BG3 chr @ $2000
        ppu.write_register(0x212C, 0x05); // TM = BG1 | BG3
        write_cgram_entry(&mut ppu, 1, 0x001F); // Red
        write_cgram_entry(&mut ppu, 2, 0x7C00); // Blue
        write_solid_4bpp_tile(&mut ppu, 0x1010, 1); // BG1 tile 1 = Red
        write_solid_2bpp_tile(&mut ppu, 0x2008, 2); // BG3 tile 1 = Blue
        write_vram_word(&mut ppu, 0x0000, 0x2001); // BG1 high prio
        write_vram_word(&mut ppu, 0x0800, 0x2001); // BG3 high prio
        ppu.begin_frame();
        ppu.render_scanline(1, opts);
        assert_eq!(&ppu.scanline_rgba(0)[0..4], &[0, 0, 255, 255]); // BG3.1 beats BG1.1!
                                                                    // Debug layer mask hiding BG3 reveals BG1 underneath!
        ppu.set_debug_layer_mask(layer_mask::ALL & !layer_mask::BG3);
        ppu.render_scanline(1, opts);
        assert_eq!(&ppu.scanline_rgba(0)[0..4], &[255, 0, 0, 255]);
        ppu.set_debug_layer_mask(layer_mask::ALL);

        // Mode 3 Direct Color (8bpp BG1 with CGWSEL bit 0)
        ppu.reset(true);
        ppu.write_register(0x2100, 0x0F);
        ppu.write_register(0x2105, 0x03); // Mode 3
        ppu.write_register(0x2107, 0x00); // BG1 map @ $0000
        ppu.write_register(0x210B, 0x01); // BG1 chr @ $1000
        ppu.write_register(0x212C, 0x01); // TM = BG1
        ppu.write_register(0x2130, 0x01); // Direct color enabled
        write_solid_8bpp_tile(&mut ppu, 0x1020, 0x07); // BB=0, GGG=0, RRR=7 -> R=28 (+pal bit 0 -> 30!)
        write_vram_word(&mut ppu, 0x0000, 0x0401); // tile 1, palette=1 (r_lsb=1 -> r5=30)
        ppu.begin_frame();
        ppu.render_scanline(1, opts);
        let px = &ppu.scanline_rgba(0)[0..4];
        assert!(px[0] >= 240 && px[1] == 0 && px[2] == 0);

        // Mode 2 Offset-Per-Tile + Mosaic check
        ppu.reset(true);
        ppu.write_register(0x2100, 0x0F);
        ppu.write_register(0x2105, 0x02); // Mode 2 (OPT)
        ppu.write_register(0x2107, 0x00); // BG1 map @ $0000
        ppu.write_register(0x2109, 0x08); // BG3 OPT map @ $0800
        ppu.write_register(0x210B, 0x01); // BG1 chr @ $1000
        ppu.write_register(0x212C, 0x01); // TM = BG1
        write_cgram_entry(&mut ppu, 1, 0x001F); // Red
        write_cgram_entry(&mut ppu, 2, 0x03E0); // Green
        write_solid_4bpp_tile(&mut ppu, 0x1010, 1); // Tile 1 = Red
        write_solid_4bpp_tile(&mut ppu, 0x1020, 2); // Tile 2 = Green
                                                    // Row 0 of BG1 = tile 1 (Red), Row 1 of BG1 = tile 2 (Green)
        for col in 0..4u16 {
            write_vram_word(&mut ppu, col, 0x0001);
            write_vram_word(&mut ppu, 32 + col, 0x0002);
        }
        // BG3 OPT col 0 (controls BG1 screen col 1, x=8..15): V-offset = +8 for BG1 (bit 13 set)
        write_vram_word(&mut ppu, 0x0800 + 32, 0x2000 | 8);
        ppu.begin_frame();
        ppu.render_scanline(1, opts);
        assert_eq!(&ppu.scanline_rgba(0)[0..4], &[255, 0, 0, 255]); // col 0 unaffected (Red)
        assert_eq!(&ppu.scanline_rgba(0)[8 * 4..8 * 4 + 4], &[0, 255, 0, 255]); // col 1 shifted to Green!

        // Mosaic 16px on BG1 stretches col 0's Red pixel across x=0..15!
        ppu.write_register(0x2106, 0xF1); // size 16, enable BG1
        ppu.render_scanline(1, opts);
        assert_eq!(&ppu.scanline_rgba(0)[8 * 4..8 * 4 + 4], &[255, 0, 0, 255]);

        // Mode 4 OPT vertical override bit 15
        ppu.reset(true);
        ppu.write_register(0x2100, 0x0F);
        ppu.write_register(0x2105, 0x04); // Mode 4
        ppu.write_register(0x2107, 0x00);
        ppu.write_register(0x2109, 0x08);
        ppu.write_register(0x210B, 0x01);
        ppu.write_register(0x212C, 0x01);
        write_cgram_entry(&mut ppu, 1, 0x001F);
        write_cgram_entry(&mut ppu, 2, 0x7C00);
        write_solid_8bpp_tile(&mut ppu, 0x1020, 1); // Tile 1 Red
        write_solid_8bpp_tile(&mut ppu, 0x1040, 2); // Tile 2 Blue
        for col in 0..4u16 {
            write_vram_word(&mut ppu, col, 0x0001);
            write_vram_word(&mut ppu, 32 + col, 0x0002);
        }
        // Mode 4 single-row OPT: bit 15 = 1 (vertical), bit 13 = BG1, offset = 8
        write_vram_word(&mut ppu, 0x0800, 0x8000 | 0x2000 | 8);
        ppu.begin_frame();
        ppu.render_scanline(1, opts);
        assert_eq!(&ppu.scanline_rgba(0)[0..4], &[255, 0, 0, 255]);
        assert_eq!(&ppu.scanline_rgba(0)[8 * 4..8 * 4 + 4], &[0, 0, 255, 255]);

        // Mode 5 Hi-Res 512px output
        ppu.reset(true);
        ppu.write_register(0x2100, 0x0F);
        ppu.write_register(0x2105, 0x05); // Mode 5 (512px Hi-Res)
        ppu.write_register(0x2107, 0x00);
        ppu.write_register(0x210B, 0x01);
        ppu.write_register(0x212C, 0x01);
        ppu.write_register(0x212D, 0x01);
        write_cgram_entry(&mut ppu, 1, 0x001F); // Red
                                                // Left 8px subtile of 16px hires tile: alternating color 1 (even=1, odd=0 -> 0b1010_1010)
        for r in 0..8u16 {
            write_vram_word(&mut ppu, 0x1010 + r, 0x00AA);
        }
        write_vram_word(&mut ppu, 0x0000, 0x0001);
        ppu.begin_frame();
        ppu.render_scanline(1, opts);
        assert!(ppu.regs.frame_hires);
        assert_eq!(ppu.scanline_rgba(0).len(), 512 * 4);
        assert_eq!(&ppu.scanline_rgba(0)[0..4], &[255, 0, 0, 255]); // Even hires pixel = Red
        assert_eq!(&ppu.scanline_rgba(0)[4..8], &[0, 0, 0, 255]); // Odd hires pixel = Backdrop
    }

    #[test]
    fn render_mode7_affine_and_extbg() {
        let mut ppu = Ppu::new(SnesRegion::Ntsc);
        ppu.write_register(0x2100, 0x0F);
        ppu.write_register(0x2105, 0x07); // Mode 7
        ppu.write_register(0x212C, 0x01); // TM = BG1
        ppu.write_register(0x211A, 0x80); // Screen-over = 2 (transparent outside 1024×1024)
                                          // Identity affine matrix: M7A = 0x0100 (1.0), M7D = 0x0100 (1.0)
        ppu.write_register(0x211B, 0x00);
        ppu.write_register(0x211B, 0x01);
        ppu.write_register(0x211E, 0x00);
        ppu.write_register(0x211E, 0x01);

        write_cgram_entry(&mut ppu, 5, 0x03E0); // Color 5 = Green
        write_cgram_entry(&mut ppu, 0x85, 0x001F); // Color 0x85 = Red (bit 7 set for EXTBG high prio!)

        // Mode 7 tilemap entry (0, 0) = tile 1 (low byte of VRAM word 0)
        // Mode 7 tile 1 pixel (0, 1) = color 0x85 (high byte of VRAM word 64 + 8)
        ppu.vram[0] = 1;
        for row in 0..8 {
            for col in 0..8 {
                ppu.vram[(64 + row * 8 + col) * 2 + 1] = 0x85;
            }
        }
        ppu.begin_frame();
        ppu.render_scanline(1, SnesVideoOptions::default());
        assert_eq!(&ppu.scanline_rgba(0)[0..4], &[255, 0, 0, 255]); // BG1 color 0x85 = Red

        // Enable Mode 7 EXTBG (SETINI bit 6) + BG2 on TM (BG1 off) -> BG2 reads color 5 (0x85 & 0x7F = Green) with high prio!
        ppu.write_register(0x2133, 0x40);
        ppu.write_register(0x212C, 0x02); // BG2 only
        ppu.render_scanline(1, SnesVideoOptions::default());
        assert_eq!(&ppu.scanline_rgba(0)[0..4], &[0, 255, 0, 255]); // EXTBG Green

        // Mode 7 screen-over clipping (out-of-bounds via negative HOFS = -8):
        // Tile 0 filled with color 6 (Blue)
        write_cgram_entry(&mut ppu, 6, 0x7C00);
        for i in 0..64 {
            ppu.vram[i * 2 + 1] = 6;
        }
        ppu.write_register(0x2133, 0x00); // EXTBG off
        ppu.write_register(0x212C, 0x01); // BG1 on
                                          // Set M7HOFS = -8 (0x1FF8)
        ppu.write_register(0x210D, 0xF8);
        ppu.write_register(0x210D, 0x1F);
        // screen_over = 2 (transparent outside 0..1024 -> Backdrop Black at x=0)
        ppu.write_register(0x211A, 0x80);
        ppu.render_scanline(1, SnesVideoOptions::default());
        assert_eq!(&ppu.scanline_rgba(0)[0..4], &[0, 0, 0, 255]);
        // screen_over = 3 (fill with tile 0 -> Blue at x=0)
        ppu.write_register(0x211A, 0xC0);
        ppu.render_scanline(1, SnesVideoOptions::default());
        assert_eq!(&ppu.scanline_rgba(0)[0..4], &[0, 0, 255, 255]);
        // screen_over = 0 (wrap -> maps tx=-8 -> 1016, tilemap col 127 = tile 0 -> Blue; and x=8 maps tx=0 -> tile 1 Red!)
        ppu.write_register(0x211A, 0x00);
        ppu.render_scanline(1, SnesVideoOptions::default());
        assert_eq!(&ppu.scanline_rgba(0)[0..4], &[0, 0, 255, 255]);
        assert_eq!(&ppu.scanline_rgba(0)[8 * 4..8 * 4 + 4], &[255, 0, 0, 255]);
    }

    #[test]
    fn sprites_32_range_over_and_34_time_over_limits() {
        let mut ppu = Ppu::new(SnesRegion::Ntsc);
        ppu.write_register(0x2100, 0x0F);
        ppu.write_register(0x2101, 0x00); // 8×8 small, 16×16 large
        ppu.write_register(0x212C, 0x10); // TM = OBJ
        write_cgram_entry(&mut ppu, 129, 0x7FFF); // Sprite pal 0 color 1 = White
        write_solid_4bpp_tile(&mut ppu, 0x0000, 1);

        // Place 33 small 8×8 sprites on Y=0 (active on line 1) -> triggers Range Over (bit 6)!
        hide_all_sprites(&mut ppu);
        for i in 0..33u16 {
            write_oam_sprite(&mut ppu, i, (i as i16) * 4, 0, 0, 0x30, false);
        }
        ppu.begin_frame();
        ppu.render_scanline(1, SnesVideoOptions::default());
        let stat77 = ppu.read_register(0x213E, 0);
        assert_ne!(stat77 & 0x40, 0, "expected STAT77 Range Over (>32 sprites)");
        assert_eq!(stat77 & 0x80, 0, "32 8x8 sprites = 32 slivers <= 34");

        // Place 18 large 16×16 sprites on Y=0 -> 36 slivers > 34 triggers Time Over (bit 7)!
        ppu.reset(true);
        hide_all_sprites(&mut ppu);
        ppu.write_register(0x2100, 0x0F);
        ppu.write_register(0x2101, 0x00); // large = 16×16 (2 slivers each)
        ppu.write_register(0x212C, 0x10);
        write_cgram_entry(&mut ppu, 129, 0x7FFF);
        write_solid_4bpp_tile(&mut ppu, 0x0000, 1);
        for i in 0..18u16 {
            write_oam_sprite(&mut ppu, i, (i as i16) * 8, 0, 0, 0x30, true);
        }
        ppu.begin_frame();
        ppu.render_scanline(1, SnesVideoOptions::default());
        let stat77 = ppu.read_register(0x213E, 0);
        assert_eq!(stat77 & 0x40, 0, "18 sprites <= 32");
        assert_ne!(stat77 & 0x80, 0, "expected STAT77 Time Over (>34 slivers)");

        // Priority rotation ($2103 bit 7) + OBJ Color Math palette 0..3 vs 4..7 eligibility!
        ppu.reset(true);
        hide_all_sprites(&mut ppu);
        ppu.write_register(0x2100, 0x0F);
        ppu.write_register(0x2101, 0x00);
        ppu.write_register(0x212C, 0x10); // TM = OBJ
        ppu.write_register(0x2130, 0x00); // Add fixed color
        ppu.write_register(0x2131, 0x10); // CGADSUB: enable OBJ color math
        ppu.write_register(0x2132, 0x80 | 31); // Fixed Blue = 31
        write_cgram_entry(&mut ppu, 128 + 3 * 16 + 1, 0x001F); // Pal 3 color 1 = Red (NOT math eligible)
        write_cgram_entry(&mut ppu, 128 + 4 * 16 + 1, 0x001F); // Pal 4 color 1 = Red (math eligible!)
        write_solid_4bpp_tile(&mut ppu, 0x0000, 1);

        // Sprite 0 (Pal 3) at x=0, Sprite 1 (Pal 4) at x=0 (overlapping)
        write_oam_sprite(&mut ppu, 0, 0, 0, 0, 0x30 | (3 << 1), false);
        write_oam_sprite(&mut ppu, 1, 0, 0, 0, 0x30 | (4 << 1), false);
        // Without priority rotation: Sprite 0 wins -> Pal 3 (no math) -> pure Red!
        ppu.begin_frame();
        ppu.render_scanline(1, SnesVideoOptions::default());
        assert_eq!(&ppu.scanline_rgba(0)[0..4], &[255, 0, 0, 255]);

        // With priority rotation starting at sprite 1 (OAMADD = 2 -> sprite (2>>1)=1):
        // Sprite 1 wins -> Pal 4 (math eligible!) -> Red + Fixed Blue = Magenta!
        ppu.write_register(0x2102, 0x02);
        ppu.write_register(0x2103, 0x80);
        ppu.begin_frame();
        ppu.render_scanline(1, SnesVideoOptions::default());
        assert_eq!(&ppu.scanline_rgba(0)[0..4], &[255, 0, 255, 255]);
    }

    #[test]
    fn bg_16x16_tiles_64x64_tilemap_mode6_and_window_logic_ops() {
        let opts = SnesVideoOptions::default();

        // 16×16 BG1 tiles + 64×64 tilemap + H/V flip
        let mut ppu = Ppu::new(SnesRegion::Ntsc);
        hide_all_sprites(&mut ppu);
        ppu.write_register(0x2100, 0x0F);
        ppu.write_register(0x2105, 0x10); // Mode 0, BG1 = 16×16 tiles
        ppu.write_register(0x2107, 0x03); // BG1 map @ $0000, size 64×64
        ppu.write_register(0x210B, 0x02); // BG1 chr @ $2000
        ppu.write_register(0x212C, 0x01);
        write_cgram_entry(&mut ppu, 1, 0x001F); // Red
        write_cgram_entry(&mut ppu, 2, 0x03E0); // Green
        write_cgram_entry(&mut ppu, 3, 0x7C00); // Blue
                                                // Subtiles of 16×16 tile 0: TL=tile 0 (Red), TR=tile 1 (Green), BL=tile 16 (Blue)
        write_solid_2bpp_tile(&mut ppu, 0x2000, 1);
        write_solid_2bpp_tile(&mut ppu, 0x2008, 2);
        write_solid_2bpp_tile(&mut ppu, 0x2000 + 16 * 8, 3);
        // Place H-flipped tile 0 in bottom-right 64×64 quadrant (page_x=1, page_y=1 -> +$0C00)
        write_vram_word(&mut ppu, 0x0C00, 0x4000); // H-flip -> TR (Green) at x=0..7, TL (Red) at x=8..15
                                                   // Scroll directly to quadrant (x=512, y=512)
        ppu.write_register(0x210D, 0x00);
        ppu.write_register(0x210D, 0x02); // HOFS = 512
        ppu.write_register(0x210E, 0xFF);
        ppu.write_register(0x210E, 0x01); // VOFS = 511 (so line 1 -> y=512)
        ppu.begin_frame();
        ppu.render_scanline(1, opts);
        assert_eq!(&ppu.scanline_rgba(0)[0..4], &[0, 255, 0, 255]); // Green (H-flipped TR)
        assert_eq!(&ppu.scanline_rgba(0)[8 * 4..8 * 4 + 4], &[255, 0, 0, 255]); // Red (H-flipped TL)
        ppu.render_scanline(9, opts);
        assert_eq!(&ppu.scanline_rgba(8)[8 * 4..8 * 4 + 4], &[0, 0, 255, 255]); // Blue (H-flipped BL)

        // Dual window AND / XOR / XNOR + Color Math Subtract + Clip-to-Black
        ppu.reset(true);
        hide_all_sprites(&mut ppu);
        ppu.write_register(0x2100, 0x0F);
        ppu.write_register(0x2105, 0x00);
        ppu.write_register(0x2107, 0x00);
        ppu.write_register(0x210B, 0x01);
        ppu.write_register(0x212C, 0x01);
        write_cgram_entry(&mut ppu, 0, 0x0000);
        write_cgram_entry(&mut ppu, 1, 0x7FFF); // White (31,31,31)
        write_solid_2bpp_tile(&mut ppu, 0x1008, 1);
        for col in 0..32u16 {
            write_vram_word(&mut ppu, col, 0x0001);
        }
        // W1 = [10..30], W2 = [20..40], BG1 combine = XOR (op=2), mask BG1 on Main
        ppu.write_register(0x2123, 0x0A); // W1 enable + W2 enable for BG1
        ppu.write_register(0x2126, 10);
        ppu.write_register(0x2127, 30);
        ppu.write_register(0x2128, 20);
        ppu.write_register(0x2129, 40);
        ppu.write_register(0x212A, 0x02); // BG1 logic = XOR
        ppu.write_register(0x212E, 0x01); // TMW = BG1
                                          // Color math: Subtract Fixed Green (31) from BG1 -> White - Green = Magenta!
        ppu.write_register(0x2130, 0x00);
        ppu.write_register(0x2131, 0x81); // Sub + BG1 enabled
        ppu.write_register(0x2132, 0x40 | 31); // Fixed Green = 31
        ppu.begin_frame();
        ppu.render_scanline(1, opts);
        // x=5: outside both -> XOR=false -> visible Magenta
        assert_eq!(&ppu.scanline_rgba(0)[5 * 4..5 * 4 + 4], &[255, 0, 255, 255]);
        // x=15: inside W1 only -> XOR=true -> masked Black
        assert_eq!(&ppu.scanline_rgba(0)[15 * 4..15 * 4 + 4], &[0, 0, 0, 255]);
        // x=25: inside W1 AND W2 -> XOR=false -> visible Magenta!
        assert_eq!(
            &ppu.scanline_rgba(0)[25 * 4..25 * 4 + 4],
            &[255, 0, 255, 255]
        );

        // Mode 6 (Hi-Res 512px + OPT)
        ppu.reset(true);
        hide_all_sprites(&mut ppu);
        ppu.write_register(0x2100, 0x0F);
        ppu.write_register(0x2105, 0x06); // Mode 6
        ppu.write_register(0x2107, 0x00);
        ppu.write_register(0x2109, 0x08); // BG3 OPT
        ppu.write_register(0x210B, 0x01);
        ppu.write_register(0x212C, 0x01);
        ppu.write_register(0x212D, 0x01);
        write_cgram_entry(&mut ppu, 1, 0x001F); // Red
        write_cgram_entry(&mut ppu, 2, 0x03E0); // Green
        write_solid_4bpp_tile(&mut ppu, 0x1010, 1);
        write_solid_4bpp_tile(&mut ppu, 0x1010 + 16, 1);
        write_solid_4bpp_tile(&mut ppu, 0x1030, 2);
        write_solid_4bpp_tile(&mut ppu, 0x1030 + 16, 2);
        for col in 0..4u16 {
            write_vram_word(&mut ppu, col, 0x0001);
            write_vram_word(&mut ppu, 32 + col, 0x0003);
        }
        // OPT V-offset = +8 for col 1 (x=8..15 -> hires x=16..31)
        write_vram_word(&mut ppu, 0x0800 + 32, 0x2000 | 8);
        ppu.begin_frame();
        ppu.render_scanline(1, opts);
        assert!(ppu.regs.frame_hires);
        assert_eq!(&ppu.scanline_rgba(0)[0..4], &[255, 0, 0, 255]);
        assert_eq!(&ppu.scanline_rgba(0)[16 * 4..16 * 4 + 4], &[0, 255, 0, 255]);
    }

    #[test]
    fn windows_color_math_and_pseudo_hires_blending() {
        let mut ppu = Ppu::new(SnesRegion::Ntsc);
        ppu.write_register(0x2100, 0x0F);
        ppu.write_register(0x2105, 0x00); // Mode 0
        ppu.write_register(0x2107, 0x00); // BG1 map @ $0000
        ppu.write_register(0x2108, 0x04); // BG2 map @ $0400
        ppu.write_register(0x210B, 0x11); // BG1/2 chr @ $1000
        write_cgram_entry(&mut ppu, 0, 0x0000); // Backdrop Black
        write_cgram_entry(&mut ppu, 1, 0x001F); // BG1 = Pure Red (31, 0, 0)
        write_cgram_entry(&mut ppu, 33, 0x7C00); // BG2 = Pure Blue (0, 0, 31)
        write_solid_2bpp_tile(&mut ppu, 0x1008, 1);
        for col in 0..32u16 {
            write_vram_word(&mut ppu, col, 0x0001);
            write_vram_word(&mut ppu, 0x0400 + col, 0x0001);
        }

        // Main = BG1 (Red), Sub = BG2 (Blue), Color Math = Add + Half SubScreen on BG1
        ppu.write_register(0x212C, 0x01); // TM = BG1
        ppu.write_register(0x212D, 0x02); // TS = BG2
        ppu.write_register(0x2130, 0x02); // CGWSEL: add_subscreen = 1
        ppu.write_register(0x2131, 0x41); // CGADSUB: half=1, enable BG1

        // Dual clip window masking BG1 on x=10..=20
        ppu.write_register(0x2123, 0x02); // W1 enable for BG1
        ppu.write_register(0x2126, 10); // WH0
        ppu.write_register(0x2127, 20); // WH1
        ppu.write_register(0x212E, 0x01); // TMW: mask BG1 on Main screen

        ppu.begin_frame();
        ppu.render_scanline(1, SnesVideoOptions::default());
        // Outside window (x=5): (Red + Blue) / 2 -> (~123, 0, ~123)
        let blended = &ppu.scanline_rgba(0)[5 * 4..5 * 4 + 4];
        assert!(blended[0] > 110 && blended[0] < 135);
        assert_eq!(blended[1], 0);
        assert!(blended[2] > 110 && blended[2] < 135);
        // Inside window (x=15): BG1 masked -> Backdrop Black
        assert_eq!(&ppu.scanline_rgba(0)[15 * 4..15 * 4 + 4], &[0, 0, 0, 255]);

        // Pseudo-HiRes unblended vs blended
        ppu.write_register(0x212E, 0x00); // disable window mask
        ppu.write_register(0x2131, 0x00); // disable color math so Main=Red, Sub=Blue directly
        ppu.write_register(0x2133, 0x08); // SETINI: Pseudo-HiRes ON
        ppu.begin_frame();
        ppu.render_scanline(
            1,
            SnesVideoOptions::default().with_pseudo_hires_blend(false),
        );
        assert_eq!(&ppu.scanline_rgba(0)[0..4], &[0, 0, 255, 255]); // Even = Sub (Blue)
        assert_eq!(&ppu.scanline_rgba(0)[4..8], &[255, 0, 0, 255]); // Odd = Main (Red)

        ppu.begin_frame();
        ppu.render_scanline(1, SnesVideoOptions::default().with_pseudo_hires_blend(true));
        assert_eq!(&ppu.scanline_rgba(0)[0..4], &[127, 0, 127, 255]); // Blended 50/50
        assert_eq!(&ppu.scanline_rgba(0)[4..8], &[127, 0, 127, 255]);
    }

    #[test]
    fn interlace_weave_bob_overscan_clamp_and_savestate_sections() {
        let mut ppu = Ppu::new(SnesRegion::Ntsc);
        let mut fb = OwnedFramebuffer::new_single(512, 448);

        ppu.write_register(0x2100, 0x0F);
        // Enable Interlace + Overscan (239 × 2 = 478 internal -> must clamp/crop cleanly to 448!)
        ppu.write_register(0x2133, 0x05);

        // Even field: pure Red backdrop
        write_cgram_entry(&mut ppu, 0, 0x001F);
        ppu.begin_frame();
        for line in 1..=ppu.visible_scanlines() {
            ppu.render_scanline(line, SnesVideoOptions::default());
        }
        fb.begin_frame();
        ppu.present_to_sink(
            &mut fb,
            SnesVideoOptions::default().with_deinterlace(SnesDeinterlaceMode::Weave),
        );
        let meta0 = fb.meta(0).unwrap();
        assert!(meta0.presented);
        assert_eq!((meta0.width, meta0.height), (256, 448));
        assert_eq!(meta0.field, InterlaceField::Even);
        ppu.end_frame();

        // Odd field: pure Blue backdrop
        write_cgram_entry(&mut ppu, 0, 0x7C00);
        ppu.begin_frame();
        for line in 1..=ppu.visible_scanlines() {
            ppu.render_scanline(line, SnesVideoOptions::default());
        }
        // Weave presentation: alternating Red (even) and Blue (odd) rows!
        fb.begin_frame();
        ppu.present_to_sink(
            &mut fb,
            SnesVideoOptions::default().with_deinterlace(SnesDeinterlaceMode::Weave),
        );
        let meta1 = fb.meta(0).unwrap();
        assert_eq!(meta1.field, InterlaceField::Odd);
        let pixels_weave = fb.presented_pixels(0).unwrap();
        // crop_top = (478 - 448) / 2 = 15 (odd!), so out_y=0 maps to weave_y=15 (Odd -> Blue), out_y=1 maps to weave_y=16 (Even -> Red)!
        assert_eq!(&pixels_weave[0..4], &[0, 0, 255, 255]);
        assert_eq!(&pixels_weave[256 * 4..256 * 4 + 4], &[255, 0, 0, 255]);

        // Bob presentation on Odd field: all lines derive smoothly from Odd field (Blue)!
        fb.begin_frame();
        ppu.present_to_sink(
            &mut fb,
            SnesVideoOptions::default().with_deinterlace(SnesDeinterlaceMode::Bob),
        );
        let pixels_bob = fb.presented_pixels(0).unwrap();
        assert_eq!(&pixels_bob[0..4], &[0, 0, 255, 255]);
        assert_eq!(&pixels_bob[256 * 4..256 * 4 + 4], &[0, 0, 255, 255]);

        // Separate 4-section WMLT SaveState round-trip (`PPU`, `VRAM`, `CGRAM`, `OAM`)
        let mut writer = SaveStateWriter::new(SystemId::Snes, 1);
        ppu.save_sections(&mut writer).unwrap();
        assert_eq!(writer.section_count(), 4);

        let reader =
            SaveStateReader::from_payload(SystemId::Snes, 1, writer.into_payload()).unwrap();
        let tags: Vec<&str> = reader.sections().iter().map(|s| s.tag.as_str()).collect();
        assert_eq!(tags, vec!["PPU", "VRAM", "CGRAM", "OAM"]);

        let mut restored = Ppu::new(SnesRegion::Pal);
        restored.load_sections(&reader).unwrap();
        assert_eq!(restored.regs, ppu.regs);
        assert_eq!(restored.vram_bytes(), ppu.vram_bytes());
        assert_eq!(restored.cgram_bytes(), ppu.cgram_bytes());
        assert_eq!(restored.oam_bytes(), ppu.oam_bytes());
    }
}
