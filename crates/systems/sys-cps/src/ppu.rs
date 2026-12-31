// SPDX-License-Identifier: MIT
//! Capcom CPS-A / CPS-B (CPS-1) & CPS-2 PPU scanline renderer (`384×224` + optional
//! `90°`/`270°` TATE vertical rotation to `224×384`).
//!
//! Features:
//! - `192 KiB` GFX RAM (`$900000..$92FFFF`) + CPS-2 dual-bank `2×8 KiB` Object RAM
//!   (`$708000..$70BFFF`), plus VBlank frame-buffered Object RAM snapshot (`256` CPS-1 / `1024` CPS-2).
//! - **Scroll 1** (`8×8` tiles, `64×64` = `512×512`), **Scroll 2** (`16×16` tiles, `64×64` = `1024×1024`
//!   with **per-scanline Rowscroll** table), and **Scroll 3** (`32×32` tiles, `64×64` = `2048×2048`).
//! - **Object (Sprite) Layer**: multi-tile `w×h` (`1..=16 × 1..=16`) block grouping, H/V flip,
//!   5-bit palette index, and CPS-2 3-bit per-sprite priority (`0..=7`).
//! - **Dual CPS-1 Starfield Planes**, exact CPS-B layer-order & 4-bit **priority masks** (`mask 0..3`),
//!   CPS-2 per-layer 8-level priority, and `6` palette pages × `32` 16-color palettes (`12-bit RGB444`
//!   + `4-bit` brightness attenuation, color `15` = transparent).
//! - **CPS-2 Dual Programmable Scanline Raster IRQs (`IRQ0`/`IRQ1`)**.
//! - Zero heap allocations and zero `dyn` dispatch in per-scanline rendering hot loops.

use alloc::boxed::Box;
use alloc::vec;
use alloc::vec::Vec;
use serde::{Deserialize, Serialize};
use wasmulator_core_api::{InterlaceField, PixelFormat, VideoSink};

use crate::profile::{
    CpsEffectiveBoard, CpsRotation, CPS_ACTIVE_LINES, CPS_DISPLAY_HEIGHT, CPS_DISPLAY_WIDTH,
    CPS_TATE_DISPLAY_HEIGHT, CPS_TATE_DISPLAY_WIDTH,
};

/// Size of CPS-1 / CPS-2 GFX RAM (`192 KiB` at `$900000..$92FFFF`).
pub const CPS_GFX_RAM_BYTES: usize = 192 * 1024;
/// Size of one CPS-2 Object RAM bank (`8 KiB` = `1024` sprites × `8` bytes).
pub const CPS2_OBJ_BANK_BYTES: usize = 8 * 1024;
/// Total size of both CPS-2 Object RAM banks (`16 KiB`).
pub const CPS2_OBJ_RAM_TOTAL_BYTES: usize = CPS2_OBJ_BANK_BYTES * 2;
/// Size of CPS-1 VBlank-latched Object RAM snapshot (`2 KiB` = `256` sprites × `8` bytes).
pub const CPS1_OBJ_SNAPSHOT_BYTES: usize = 256 * 8;

/// Number of palette pages (`6`: Obj, Scroll1, Scroll2, Scroll3, Star1, Star2).
pub const CPS_PALETTE_PAGES: usize = 6;
/// Palettes per page (`32`), 16 colors per palette -> `3072` total palette entries.
pub const CPS_PALETTE_ENTRIES: usize = CPS_PALETTE_PAGES * 32 * 16;

const FB_PIXELS: usize = (CPS_DISPLAY_WIDTH as usize) * (CPS_DISPLAY_HEIGHT as usize);
const LINE_W: usize = CPS_DISPLAY_WIDTH as usize;

/// Precomputed `[brightness 0..=15][channel 0..=15] -> u8` DAC table (`bright=15, c=15 -> 255`).
const BRIGHT_LUT: [[u8; 16]; 16] = {
    let mut tbl = [[0u8; 16]; 16];
    let mut b = 0usize;
    while b < 16 {
        let mut c = 0usize;
        while c < 16 {
            tbl[b][c] = ((c * b * 255 + 112) / 225) as u8;
            c += 1;
        }
        b += 1;
    }
    tbl
};

/// Clean-room deterministic pseudo-random starfield coordinates (`(x, y, color_idx)` × `128`)
/// for Plane 1 and Plane 2 (zero proprietary star ROMs).
const STARFIELD_COUNT: usize = 128;

const fn build_starfield_table(seed: u32) -> [(u8, u8, u8); STARFIELD_COUNT] {
    let mut out = [(0u8, 0u8, 0u8); STARFIELD_COUNT];
    let mut state = seed;
    let mut i = 0usize;
    while i < STARFIELD_COUNT {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        let x = ((state >> 24) & 0xFF) as u8;
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        let y = ((state >> 24) & 0xFF) as u8;
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        // Pick an opaque color `0..=14` in palette 0..7 of star palette page.
        let color = ((state >> 24) % 15) as u8;
        let pal = ((state >> 16) & 0x07) as u8;
        out[i] = (x, y, (pal << 4) | color);
        i += 1;
    }
    out
}

const STARFIELD_1: [(u8, u8, u8); STARFIELD_COUNT] = build_starfield_table(0xC051_1111);
const STARFIELD_2: [(u8, u8, u8); STARFIELD_COUNT] = build_starfield_table(0xC051_2222);

/// Converts a 16-bit CPS palette word (`BBBB_RRRR_GGGG_BBBB`: 4-bit brightness + RGB444) into
/// packed little-endian `RGBA8888` (`0xAABBGGRR` byte order -> `[R, G, B, 0xFF]`).
#[inline(always)]
pub const fn cps_color_to_rgba_u32(word: u16) -> u32 {
    let bright = ((word >> 12) & 0x0F) as usize;
    let r = BRIGHT_LUT[bright][((word >> 8) & 0x0F) as usize];
    let g = BRIGHT_LUT[bright][((word >> 4) & 0x0F) as usize];
    let b = BRIGHT_LUT[bright][(word & 0x0F) as usize];
    u32::from_le_bytes([r, g, b, 0xFF])
}

/// Live debug visibility toggles for CPS video layers.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CpsLayerMask {
    pub scroll1: bool,
    pub scroll2: bool,
    pub scroll3: bool,
    pub objects: bool,
    pub starfield: bool,
}

impl Default for CpsLayerMask {
    #[inline]
    fn default() -> Self {
        Self {
            scroll1: true,
            scroll2: true,
            scroll3: true,
            objects: true,
            starfield: true,
        }
    }
}

/// Deterministic guest-only SaveState snapshot of [`CpsPpu`] registers and frame-buffered objects.
///
/// Note: `gfx_ram` (`192 KiB`) and `cps2_obj_ram` (`16 KiB`) are persisted inside `"MAIN_RAM"`
/// for O(dirty) 4 KiB Rewind delta compression and omitted here to prevent duplication.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CpsPpuSaveState {
    pub board: CpsEffectiveBoard,
    pub cpsa: [u16; 32],
    pub cpsb: [u16; 32],
    pub frg: [u16; 8],
    pub cpsb_id: u16,
    pub layer_ctrl: u16,
    pub priority_mask: [u16; 4],
    pub palette_ctrl: u16,
    pub mult_a: u16,
    pub mult_b: u16,
    pub obj_bank: u8,
    pub obj_x_offset: u16,
    pub obj_y_offset: u16,
    pub cps2_layer_pri: u16,
    pub irq0_line: u16,
    pub irq1_line: u16,
    pub irq_ctrl: u16,
    pub irq_status: u16,
    pub vblank_irq_pending: bool,
    pub raster_irq_pending: bool,
    pub current_line: u16,
    pub layer_mask: CpsLayerMask,
    pub cps1_obj_snapshot: Vec<u8>,
}

/// Capcom CPS-A / CPS-B & CPS-2 PPU core.
pub struct CpsPpu {
    pub board: CpsEffectiveBoard,
    /// `192 KiB` GFX RAM (`$900000..$92FFFF`).
    pub gfx_ram: Box<[u8; CPS_GFX_RAM_BYTES]>,
    /// CPS-2 dual-bank Object RAM (`2 × 8 KiB` at `$708000..$70BFFF`).
    pub cps2_obj_ram: Box<[[u8; CPS2_OBJ_BANK_BYTES]; 2]>,
    /// CPS-1 VBlank frame-buffered Object RAM snapshot (`256` sprites × `8` bytes).
    pub cps1_obj_snapshot: Box<[u8; CPS1_OBJ_SNAPSHOT_BYTES]>,

    /// CPS-A registers (`$800100..$80013F`, 32 × 16-bit words).
    pub cpsa: [u16; 32],
    /// CPS-B raw register file (`$800140..$80017F`, 32 × 16-bit words).
    pub cpsb: [u16; 32],
    /// CPS-2 FRG registers (`$400000..$40000F`, 8 × 16-bit words).
    pub frg: [u16; 8],

    pub cpsb_id: u16,
    pub layer_ctrl: u16,
    pub priority_mask: [u16; 4],
    pub palette_ctrl: u16,
    pub mult_a: u16,
    pub mult_b: u16,

    /// CPS-2 CPU-visible Object RAM bank (`0` or `1`; PPU reads the buffered/selected bank).
    pub obj_bank: u8,
    pub obj_x_offset: u16,
    pub obj_y_offset: u16,
    /// CPS-2 per-layer 3-bit priority thresholds (`bits 3..0`=L0, `7..4`=S1, `11..8`=S2, `15..12`=S3).
    pub cps2_layer_pri: u16,

    /// CPS-2 programmable scanline raster IRQ 0 & IRQ 1 target lines (`0..=261`, bit 15 = enable).
    pub irq0_line: u16,
    pub irq1_line: u16,
    /// CPS-2 raster IRQ control (`bit 4 = IRQ0 enable`, `bit 5 = IRQ1 enable`).
    pub irq_ctrl: u16,
    /// CPS-2 raster IRQ pending status (`bit 0 = IRQ0 pending`, `bit 1 = IRQ1 pending`).
    pub irq_status: u16,

    /// Level 2 VBlank interrupt pending line to 68000.
    pub vblank_irq_pending: bool,
    /// Level 4 CPS-2 scanline raster interrupt pending line to 68000.
    pub raster_irq_pending: bool,

    pub current_line: u16,
    pub layer_mask: CpsLayerMask,

    /// Cached RGBA8888 palette LUT (`3072` entries = `6` pages × `32` palettes × `16` colors).
    palette_rgba: Box<[u32; CPS_PALETTE_ENTRIES]>,
    palette_dirty: bool,

    /// Native `384 × 224` landscape RGBA8888 framebuffer (`u32` packed `[R,G,B,A]` LE).
    pub framebuffer: Box<[u32; FB_PIXELS]>,
    /// Reusable per-scanline high-priority mask buffer (`0` = transparent, nonzero = RGBA pixel).
    hi_mask_line: [u32; LINE_W],
    /// Reusable per-scanline priority tag buffer for CPS-2 sprite/layer interleaving.
    line_buf: [u32; LINE_W],
}

impl CpsPpu {
    pub fn new(board: CpsEffectiveBoard) -> Self {
        let mut ppu = Self {
            board,
            gfx_ram: Box::new([0u8; CPS_GFX_RAM_BYTES]),
            cps2_obj_ram: Box::new([[0u8; CPS2_OBJ_BANK_BYTES]; 2]),
            cps1_obj_snapshot: Box::new([0u8; CPS1_OBJ_SNAPSHOT_BYTES]),
            cpsa: [0u16; 32],
            cpsb: [0u16; 32],
            frg: [0u16; 8],
            cpsb_id: 0x0000,
            layer_ctrl: 0x12CE, // Default: Scroll3 -> Scroll2 -> Scroll1 -> Obj, all enabled
            priority_mask: [0u16; 4],
            palette_ctrl: 0x003F, // All 6 palette pages active
            mult_a: 0,
            mult_b: 0,
            obj_bank: 0,
            obj_x_offset: 64,
            obj_y_offset: 16,
            cps2_layer_pri: 0x1240, // Scroll3=1, Scroll2=2, Scroll1=4
            irq0_line: 0x01FF,
            irq1_line: 0x01FF,
            irq_ctrl: 0,
            irq_status: 0,
            vblank_irq_pending: false,
            raster_irq_pending: false,
            current_line: 0,
            layer_mask: CpsLayerMask::default(),
            palette_rgba: Box::new([0xFF00_0000u32; CPS_PALETTE_ENTRIES]),
            palette_dirty: true,
            framebuffer: Box::new([0xFF00_0000u32; FB_PIXELS]),
            hi_mask_line: [0u32; LINE_W],
            line_buf: [0xFF00_0000u32; LINE_W],
        };
        ppu.reset(true);
        ppu
    }

    pub fn reset(&mut self, hard: bool) {
        if hard {
            self.gfx_ram.fill(0);
            self.cps2_obj_ram[0].fill(0);
            self.cps2_obj_ram[1].fill(0);
            self.cps1_obj_snapshot.fill(0);
            self.framebuffer.fill(0xFF00_0000u32);
        }
        self.cpsa.fill(0);
        self.cpsb.fill(0);
        self.frg.fill(0);
        self.layer_ctrl = 0x12CE;
        self.priority_mask = [0u16; 4];
        self.palette_ctrl = 0x003F;
        self.mult_a = 0;
        self.mult_b = 0;
        self.obj_bank = 0;
        self.obj_x_offset = 64;
        self.obj_y_offset = 16;
        self.cps2_layer_pri = 0x1240;
        self.irq0_line = 0x01FF;
        self.irq1_line = 0x01FF;
        self.irq_ctrl = 0;
        self.irq_status = 0;
        self.vblank_irq_pending = false;
        self.raster_irq_pending = false;
        self.current_line = 0;
        self.palette_dirty = true;
    }

    /// Computes GFX RAM byte offset (`0..192 KiB`) from a CPS-A base register (`(reg << 8) & 0x3FFFF`,
    /// folded cleanly into `0..192 KiB`).
    #[inline(always)]
    fn gfx_base_offset(reg_val: u16) -> usize {
        let raw = (usize::from(reg_val) << 8) & 0x3_FFFF;
        if raw < CPS_GFX_RAM_BYTES {
            raw
        } else {
            raw - CPS_GFX_RAM_BYTES
        }
    }

    #[inline(always)]
    pub fn read_gfx_u8(&self, offset: usize) -> u8 {
        let off = if offset < CPS_GFX_RAM_BYTES {
            offset
        } else {
            offset % CPS_GFX_RAM_BYTES
        };
        self.gfx_ram[off]
    }

    #[inline(always)]
    pub fn read_gfx_u16(&self, offset: usize) -> u16 {
        let even = offset & !1;
        let off = if even < CPS_GFX_RAM_BYTES {
            even
        } else {
            even % CPS_GFX_RAM_BYTES
        };
        u16::from_be_bytes([self.gfx_ram[off], self.gfx_ram[off + 1]])
    }

    #[inline(always)]
    fn mark_palette_dirty_if_in_range(&mut self, off: usize) {
        let pal_base = Self::gfx_base_offset(self.cpsa[5]);
        let rel = if off >= pal_base {
            off - pal_base
        } else {
            off + CPS_GFX_RAM_BYTES - pal_base
        };
        if rel < CPS_PALETTE_ENTRIES * 2 {
            self.palette_dirty = true;
        }
    }

    #[inline(always)]
    pub fn write_gfx_u8(&mut self, offset: usize, val: u8) {
        let off = if offset < CPS_GFX_RAM_BYTES {
            offset
        } else {
            offset % CPS_GFX_RAM_BYTES
        };
        if self.gfx_ram[off] != val {
            self.gfx_ram[off] = val;
            self.mark_palette_dirty_if_in_range(off);
        }
    }

    #[inline(always)]
    pub fn write_gfx_u16(&mut self, offset: usize, val: u16) {
        let even = offset & !1;
        let off = if even < CPS_GFX_RAM_BYTES {
            even
        } else {
            even % CPS_GFX_RAM_BYTES
        };
        let [hi, lo] = val.to_be_bytes();
        if self.gfx_ram[off] != hi || self.gfx_ram[off + 1] != lo {
            self.gfx_ram[off] = hi;
            self.gfx_ram[off + 1] = lo;
            self.mark_palette_dirty_if_in_range(off);
        }
    }

    /// Reads CPS-A register word (`reg_off = addr - 0x800100`, even `0x00..=0x3E`).
    #[inline]
    pub fn read_cpsa_u16(&self, reg_off: u32) -> u16 {
        let idx = ((reg_off >> 1) as usize) & 0x1F;
        self.cpsa[idx]
    }

    /// Writes CPS-A register word (`reg_off = addr - 0x800100`, even `0x00..=0x3E`).
    #[inline]
    pub fn write_cpsa_u16(&mut self, reg_off: u32, val: u16) {
        let idx = ((reg_off >> 1) as usize) & 0x1F;
        self.cpsa[idx] = val;
        if idx == 5 {
            // Palette base changed -> force LUT refresh on next scanline.
            self.palette_dirty = true;
        }
    }

    /// Reads CPS-B register word (`reg_off = addr - 0x800140`, even `0x00..=0x3E`).
    pub fn read_cpsb_u16(&self, reg_off: u32) -> u16 {
        let off = reg_off & 0x3E;
        match off {
            // Hardware 16x16 unsigned multiplier results (`$800144` low, `$800146` high)
            0x04 => ((u32::from(self.mult_a) * u32::from(self.mult_b)) & 0xFFFF) as u16,
            0x06 => ((u32::from(self.mult_a) * u32::from(self.mult_b)) >> 16) as u16,
            // CPS-B ID register (`$800160`)
            0x20 => self.cpsb_id,
            // Standard CPS-B-21 / CPS-2 layer control & priority mask readbacks
            0x26 => self.layer_ctrl,
            0x28 => self.priority_mask[0],
            0x2A => self.priority_mask[1],
            0x2C => self.priority_mask[2],
            0x2E => self.priority_mask[3],
            0x30 => self.palette_ctrl,
            _ => self.cpsb[(off >> 1) as usize],
        }
    }

    /// Writes CPS-B register word (`reg_off = addr - 0x800140`, even `0x00..=0x3E`).
    pub fn write_cpsb_u16(&mut self, reg_off: u32, val: u16) {
        let off = reg_off & 0x3E;
        self.cpsb[(off >> 1) as usize] = val;
        match off {
            0x00 => self.mult_a = val,
            0x02 => self.mult_b = val,
            // Layer control (`$800166` standard CPS-B-21/CPS-2)
            0x26 => self.layer_ctrl = val,
            // 4 × 16-bit priority masks (`$800168..$80016E`)
            0x28 => self.priority_mask[0] = val,
            0x2A => self.priority_mask[1] = val,
            0x2C => self.priority_mask[2] = val,
            0x2E => self.priority_mask[3] = val,
            // Palette page control (`$800170`)
            0x30 => {
                self.palette_ctrl = val & 0x003F;
                self.palette_dirty = true;
            }
            _ => {}
        }
    }

    /// Reads CPS-2 FRG register (`reg_off = addr - 0x400000`, even `0x00..=0x0E`).
    pub fn read_frg_u16(&self, reg_off: u32) -> u16 {
        let off = reg_off & 0x0E;
        match off {
            0x00 => u16::from(self.obj_bank),
            0x04 => self.irq0_line,
            0x06 => self.irq1_line,
            0x08 => self.obj_x_offset,
            0x0A => self.obj_y_offset,
            0x0C => (self.irq_ctrl & 0x00F0) | (self.irq_status & 0x0003),
            0x0E => self.cps2_layer_pri,
            _ => self.frg[(off >> 1) as usize],
        }
    }

    /// Writes CPS-2 FRG register (`reg_off = addr - 0x400000`, even `0x00..=0x0E`).
    pub fn write_frg_u16(&mut self, reg_off: u32, val: u16) {
        let off = reg_off & 0x0E;
        self.frg[(off >> 1) as usize] = val;
        match off {
            0x00 => {
                self.obj_bank = (val & 1) as u8;
            }
            0x04 => {
                self.irq0_line = val;
                if (val & 0x8000) != 0 {
                    self.irq_ctrl |= 0x0010;
                } else {
                    self.irq_ctrl &= !0x0010;
                }
            }
            0x06 => {
                self.irq1_line = val;
                if (val & 0x8000) != 0 {
                    self.irq_ctrl |= 0x0020;
                } else {
                    self.irq_ctrl &= !0x0020;
                }
            }
            0x08 => self.obj_x_offset = val,
            0x0A => self.obj_y_offset = val,
            0x0C => {
                // Writing 1 to bits 0..1 acknowledges pending IRQ0/IRQ1; bits 4..5 set enables.
                self.irq_status &= !(val & 0x0003);
                if self.irq_status == 0 {
                    self.raster_irq_pending = false;
                }
                if (val & 0x00F0) != 0 || (val & 0x8000) != 0 {
                    self.irq_ctrl = val & 0x0030;
                }
            }
            0x0E => self.cps2_layer_pri = val,
            _ => {}
        }
    }

    /// Reads CPS-2 Banked Object RAM (`$708000..$70BFFF`).
    #[inline(always)]
    pub fn read_cps2_obj_u8(&self, offset: usize) -> u8 {
        let bank = usize::from(self.obj_bank & 1);
        self.cps2_obj_ram[bank][offset & (CPS2_OBJ_BANK_BYTES - 1)]
    }

    /// Writes CPS-2 Banked Object RAM (`$708000..$70BFFF`).
    #[inline(always)]
    pub fn write_cps2_obj_u8(&mut self, offset: usize, val: u8) {
        let bank = usize::from(self.obj_bank & 1);
        self.cps2_obj_ram[bank][offset & (CPS2_OBJ_BANK_BYTES - 1)] = val;
    }

    /// Returns the active 68000 interrupt priority level (`4` for CPS-2 Raster IRQ, `2` for VBlank, `0` none).
    #[inline]
    pub const fn irq_level(&self) -> u8 {
        if self.raster_irq_pending {
            4
        } else if self.vblank_irq_pending {
            2
        } else {
            0
        }
    }

    /// Acknowledges an accepted 68000 interrupt level (autovectored).
    #[inline]
    pub fn ack_irq(&mut self, level: u8) {
        if level == 4 {
            self.raster_irq_pending = false;
            self.irq_status = 0;
        } else if level == 2 {
            self.vblank_irq_pending = false;
        }
    }

    /// Evaluates scanline start events (`line = 0..262`):
    /// - Triggers CPS-2 programmable scanline raster IRQs (`IRQ0`/`IRQ1`, Level 4)
    /// - Triggers VBlank IRQ (Level 2) and snapshots frame-buffered CPS-1 Object RAM at `line == 224`.
    pub fn begin_scanline(&mut self, line: u16) {
        self.current_line = line;

        if self.board.is_cps2() {
            let irq0_en = (self.irq0_line & 0x8000) != 0 || (self.irq_ctrl & 0x0010) != 0;
            let irq1_en = (self.irq1_line & 0x8000) != 0 || (self.irq_ctrl & 0x0020) != 0;
            if irq0_en && (self.irq0_line & 0x01FF) == line {
                self.irq_status |= 0x0001;
                self.raster_irq_pending = true;
            }
            if irq1_en && (self.irq1_line & 0x01FF) == line {
                self.irq_status |= 0x0002;
                self.raster_irq_pending = true;
            }
        }

        if line == CPS_ACTIVE_LINES {
            self.snapshot_cps1_objects();
            self.vblank_irq_pending = true;
        }
    }

    /// Latches the active CPS-1 Object table from GFX RAM into `cps1_obj_snapshot` at VBlank.
    pub fn snapshot_cps1_objects(&mut self) {
        let base = Self::gfx_base_offset(self.cpsa[0]);
        for i in 0..CPS1_OBJ_SNAPSHOT_BYTES {
            self.cps1_obj_snapshot[i] = self.gfx_ram[(base + i) % CPS_GFX_RAM_BYTES];
        }
    }

    /// Rebuilds the `3072`-entry RGBA8888 palette cache from GFX RAM when dirty.
    pub fn refresh_palette_cache(&mut self) {
        if !self.palette_dirty {
            return;
        }
        let base = Self::gfx_base_offset(self.cpsa[5]);
        let ctrl = if self.palette_ctrl == 0 {
            0x003F
        } else {
            self.palette_ctrl
        };
        for page in 0..CPS_PALETTE_PAGES {
            if (ctrl & (1u16 << page)) == 0 {
                continue;
            }
            let page_entry_base = page * 512;
            for i in 0..512usize {
                let entry = page_entry_base + i;
                let off = (base + entry * 2) % CPS_GFX_RAM_BYTES;
                let word = u16::from_be_bytes([self.gfx_ram[off], self.gfx_ram[off + 1]]);
                self.palette_rgba[entry] = cps_color_to_rgba_u32(word);
            }
        }
        self.palette_dirty = false;
    }

    /// Returns a copy of the decoded RGBA8888 palette table (`3072` entries) for `DebugInspector`.
    pub fn palette_rgba_snapshot(&self) -> Vec<u32> {
        let base = Self::gfx_base_offset(self.cpsa[5]);
        let mut out = vec![0xFF00_0000u32; CPS_PALETTE_ENTRIES];
        for (entry, slot) in out.iter_mut().enumerate() {
            let off = (base + entry * 2) % CPS_GFX_RAM_BYTES;
            let word = u16::from_be_bytes([self.gfx_ram[off], self.gfx_ram[off + 1]]);
            *slot = cps_color_to_rgba_u32(word);
        }
        out
    }

    /// Renders active scanline `y` (`0..224`) into `self.framebuffer`.
    pub fn render_scanline(&mut self, y: u16, gfx_rom: &[u8], present_video: bool) {
        if !present_video || y >= CPS_ACTIVE_LINES {
            return;
        }
        self.refresh_palette_cache();

        // Backdrop color (palette entry 0xBFF if non-black, else opaque black).
        let backdrop = self.palette_rgba[0xBFF];
        self.line_buf.fill(backdrop);

        // 1. Dual CPS-1 Starfield planes behind all scroll/sprite layers.
        if self.layer_mask.starfield {
            if (self.layer_ctrl & 0x0010) != 0 {
                self.render_starfield_line(y, &STARFIELD_1, self.cpsa[12], self.cpsa[13], 4);
            }
            if (self.layer_ctrl & 0x0020) != 0 {
                self.render_starfield_line(y, &STARFIELD_2, self.cpsa[14], self.cpsa[15], 5);
            }
        }

        if self.board.is_cps2() {
            self.render_scanline_cps2(y, gfx_rom);
        } else {
            self.render_scanline_cps1(y, gfx_rom);
        }

        let dst_start = usize::from(y) * LINE_W;
        self.framebuffer[dst_start..dst_start + LINE_W].copy_from_slice(&self.line_buf);
    }

    fn render_scanline_cps1(&mut self, y: u16, gfx_rom: &[u8]) {
        // Extract 4-slot back-to-front draw order from `layer_ctrl` bits `13..6`.
        let mut order = [
            ((self.layer_ctrl >> 12) & 3) as u8,
            ((self.layer_ctrl >> 10) & 3) as u8,
            ((self.layer_ctrl >> 8) & 3) as u8,
            ((self.layer_ctrl >> 6) & 3) as u8,
        ];
        if order == [0, 0, 0, 0] {
            order = [3, 2, 1, 0];
        }

        self.hi_mask_line.fill(0);
        let mut objects_drawn = false;

        for &layer_id in &order {
            match layer_id {
                0 => {
                    if self.layer_mask.objects {
                        self.render_objects_line_cps1(y, gfx_rom);
                    }
                    // Apply priority-masked scroll pixels collected from layers behind Objects!
                    for x in 0..LINE_W {
                        let px = self.hi_mask_line[x];
                        if px != 0 {
                            self.line_buf[x] = px;
                        }
                    }
                    self.hi_mask_line.fill(0);
                    objects_drawn = true;
                }
                1 if self.layer_mask.scroll1 && (self.layer_ctrl & 0x0002) != 0 => {
                    self.render_scroll1_line(y, gfx_rom, !objects_drawn);
                }
                2 if self.layer_mask.scroll2 && (self.layer_ctrl & 0x0004) != 0 => {
                    self.render_scroll2_line(y, gfx_rom, !objects_drawn);
                }
                3 if self.layer_mask.scroll3 && (self.layer_ctrl & 0x0008) != 0 => {
                    self.render_scroll3_line(y, gfx_rom, !objects_drawn);
                }
                _ => {}
            }
        }

        // Flush any remaining high-priority mask pixels if Objects were omitted from layer order.
        if !objects_drawn {
            for x in 0..LINE_W {
                let px = self.hi_mask_line[x];
                if px != 0 {
                    self.line_buf[x] = px;
                }
            }
        }
    }

    fn render_scanline_cps2(&mut self, y: u16, gfx_rom: &[u8]) {
        let s1_pri = ((self.cps2_layer_pri >> 4) & 0x07) as u8;
        let s2_pri = ((self.cps2_layer_pri >> 8) & 0x07) as u8;
        let s3_pri = ((self.cps2_layer_pri >> 12) & 0x07) as u8;

        // Pre-scan CPS-2 active sprites once to find count & which priorities (`0..=7`) are present.
        let (obj_count, obj_pri_mask) = if self.layer_mask.objects && gfx_rom.len() >= 128 {
            self.scan_cps2_objects_mask(y)
        } else {
            (0, 0)
        };

        for pri in 0..8u8 {
            let has_scroll = (pri == s3_pri
                && self.layer_mask.scroll3
                && (self.layer_ctrl & 0x0008) != 0)
                || (pri == s2_pri && self.layer_mask.scroll2 && (self.layer_ctrl & 0x0004) != 0)
                || (pri == s1_pri && self.layer_mask.scroll1 && (self.layer_ctrl & 0x0002) != 0);
            let has_obj = (obj_pri_mask & (1u8 << pri)) != 0;
            if !has_scroll && !has_obj {
                continue;
            }
            if has_scroll {
                self.hi_mask_line.fill(0);
                if pri == s3_pri && self.layer_mask.scroll3 && (self.layer_ctrl & 0x0008) != 0 {
                    self.render_scroll3_line(y, gfx_rom, true);
                }
                if pri == s2_pri && self.layer_mask.scroll2 && (self.layer_ctrl & 0x0004) != 0 {
                    self.render_scroll2_line(y, gfx_rom, true);
                }
                if pri == s1_pri && self.layer_mask.scroll1 && (self.layer_ctrl & 0x0002) != 0 {
                    self.render_scroll1_line(y, gfx_rom, true);
                }
            }
            if has_obj {
                self.render_objects_line_cps2(y, gfx_rom, pri, obj_count);
            }
            if has_scroll {
                for x in 0..LINE_W {
                    let px = self.hi_mask_line[x];
                    if px != 0 {
                        self.line_buf[x] = px;
                    }
                }
            }
        }
    }

    /// Scans CPS-2 active Object RAM bank once for scanline `y`, returning `(sprite_count, pri_mask)`.
    fn scan_cps2_objects_mask(&self, y: u16) -> (usize, u8) {
        let bank = usize::from(self.obj_bank & 1);
        let obj_ram = &self.cps2_obj_ram[bank];
        let line_i = i32::from(y);
        let y_bias = i32::from(self.obj_y_offset & 0x01FF);
        let mut count = 0usize;
        let mut mask = 0u8;
        while count < 1024 {
            let off = count * 8;
            let attr = u16::from_be_bytes([obj_ram[off + 6], obj_ram[off + 7]]);
            if attr == 0x8000 || (attr & 0xFF00) == 0xFF00 {
                break;
            }
            let raw_y = u16::from_be_bytes([obj_ram[off + 2], obj_ram[off + 3]]);
            let y0 = Self::sign_extend_9(raw_y) - y_bias;
            let h_tiles = i32::from((attr >> 12) & 0x0F) + 1;
            let rel_y = line_i - y0;
            if rel_y >= 0 && rel_y < h_tiles * 16 {
                let pri = ((raw_y >> 13) & 0x07) as u8;
                mask |= 1u8 << pri;
            }
            count += 1;
        }
        (count, mask)
    }

    fn render_starfield_line(
        &mut self,
        y: u16,
        stars: &[(u8, u8, u8); STARFIELD_COUNT],
        scroll_x: u16,
        scroll_y: u16,
        pal_page: usize,
    ) {
        let sy = (y.wrapping_add(scroll_y) & 0xFF) as u8;
        let pal_page_base = pal_page * 512;
        for &(sx_star, sy_star, pal_col) in stars {
            if sy_star != sy {
                continue;
            }
            let x0 = usize::from(sx_star.wrapping_sub((scroll_x & 0xFF) as u8));
            let pal_idx = pal_page_base + usize::from(pal_col);
            let rgba = self.palette_rgba[pal_idx % CPS_PALETTE_ENTRIES];
            if x0 < LINE_W {
                self.line_buf[x0] = rgba;
            }
            if x0 + 256 < LINE_W {
                self.line_buf[x0 + 256] = rgba;
            }
        }
    }

    /// Scroll 1: `8×8` tiles, `64×64` column-major map (`512×512`), `64`-byte tile stride in GFX ROM.
    fn render_scroll1_line(&mut self, y: u16, gfx_rom: &[u8], collect_hi_mask: bool) {
        if gfx_rom.len() < 64 {
            return;
        }
        let tile_count = gfx_rom.len() / 64;
        let map_base = Self::gfx_base_offset(self.cpsa[1]);
        let scroll_x = usize::from(self.cpsa[6]);
        let scroll_y = usize::from(self.cpsa[7]);
        let map_y = (usize::from(y) + scroll_y) & 511;
        let ty = map_y >> 3;
        let fine_y = map_y & 7;
        let pal_page_base = 512; // Page 1 = Scroll 1

        let mut sx = 0usize;
        while sx < LINE_W {
            let map_x = (sx + scroll_x) & 511;
            let tx = map_x >> 3;
            let fine_x_start = map_x & 7;
            let span = (8 - fine_x_start).min(LINE_W - sx);

            let raw_off = map_base + (((tx << 6) | ty) << 2);
            let cell_off = if raw_off < CPS_GFX_RAM_BYTES {
                raw_off
            } else {
                raw_off - CPS_GFX_RAM_BYTES
            };
            let code = usize::from(u16::from_be_bytes([
                self.gfx_ram[cell_off],
                self.gfx_ram[cell_off + 1],
            ])) % tile_count;
            let attr = u16::from_be_bytes([self.gfx_ram[cell_off + 2], self.gfx_ram[cell_off + 3]]);

            let pal_base = pal_page_base + usize::from(attr & 0x1F) * 16;
            let hflip = (attr & 0x20) != 0;
            let vflip = (attr & 0x40) != 0;
            let group = usize::from((attr >> 7) & 0x03);
            let pri_mask = self.priority_mask[group];
            let row = if vflip { 7 - fine_y } else { fine_y };
            let row_off = code * 64 + row * 8;

            for i in 0..span {
                let fx = fine_x_start + i;
                let px_x = if hflip { 7 - fx } else { fx };
                let b = gfx_rom[row_off + (px_x >> 1)];
                let color = if (px_x & 1) == 0 { b >> 4 } else { b & 0x0F };
                if color != 0x0F {
                    let rgba = self.palette_rgba[pal_base + usize::from(color)];
                    if collect_hi_mask && (pri_mask & (1u16 << color)) != 0 {
                        self.hi_mask_line[sx + i] = rgba;
                    } else {
                        self.line_buf[sx + i] = rgba;
                    }
                }
            }
            sx += span;
        }
    }

    /// Scroll 2: `16×16` tiles, `64×64` column-major map (`1024×1024`) with per-scanline Rowscroll!
    fn render_scroll2_line(&mut self, y: u16, gfx_rom: &[u8], collect_hi_mask: bool) {
        if gfx_rom.len() < 128 {
            return;
        }
        let tile_count = gfx_rom.len() / 128;
        let map_base = Self::gfx_base_offset(self.cpsa[2]);
        let mut scroll_x = i32::from(self.cpsa[8]);
        let scroll_y = usize::from(self.cpsa[9]);

        // Per-scanline Rowscroll (`video_control` `$800122` bit 0).
        if (self.cpsa[17] & 0x0001) != 0 {
            let rs_base = Self::gfx_base_offset(self.cpsa[4]);
            let rs_start = usize::from(self.cpsa[16]);
            let rs_idx = (usize::from(y) + rs_start) & 0x03FF;
            let rs_raw = rs_base + rs_idx * 2;
            let rs_off = if rs_raw < CPS_GFX_RAM_BYTES {
                rs_raw
            } else {
                rs_raw - CPS_GFX_RAM_BYTES
            };
            let delta = u16::from_be_bytes([self.gfx_ram[rs_off], self.gfx_ram[rs_off + 1]]) as i16;
            scroll_x = scroll_x.wrapping_add(i32::from(delta));
        }
        let eff_scroll_x = (scroll_x & 1023) as usize;
        let map_y = (usize::from(y) + scroll_y) & 1023;
        let ty = map_y >> 4;
        let fine_y = map_y & 15;
        let pal_page_base = 2 * 512; // Page 2 = Scroll 2

        let mut sx = 0usize;
        while sx < LINE_W {
            let map_x = (sx + eff_scroll_x) & 1023;
            let tx = map_x >> 4;
            let fine_x_start = map_x & 15;
            let span = (16 - fine_x_start).min(LINE_W - sx);

            let raw_off = map_base + (((tx << 6) | ty) << 2);
            let cell_off = if raw_off < CPS_GFX_RAM_BYTES {
                raw_off
            } else {
                raw_off - CPS_GFX_RAM_BYTES
            };
            let code = usize::from(u16::from_be_bytes([
                self.gfx_ram[cell_off],
                self.gfx_ram[cell_off + 1],
            ])) % tile_count;
            let attr = u16::from_be_bytes([self.gfx_ram[cell_off + 2], self.gfx_ram[cell_off + 3]]);

            let pal_base = pal_page_base + usize::from(attr & 0x1F) * 16;
            let hflip = (attr & 0x20) != 0;
            let vflip = (attr & 0x40) != 0;
            let group = usize::from((attr >> 7) & 0x03);
            let pri_mask = self.priority_mask[group];
            let row = if vflip { 15 - fine_y } else { fine_y };
            let row_off = code * 128 + row * 8;

            for i in 0..span {
                let fx = fine_x_start + i;
                let px_x = if hflip { 15 - fx } else { fx };
                let b = gfx_rom[row_off + (px_x >> 1)];
                let color = if (px_x & 1) == 0 { b >> 4 } else { b & 0x0F };
                if color != 0x0F {
                    let rgba = self.palette_rgba[pal_base + usize::from(color)];
                    if collect_hi_mask && (pri_mask & (1u16 << color)) != 0 {
                        self.hi_mask_line[sx + i] = rgba;
                    } else {
                        self.line_buf[sx + i] = rgba;
                    }
                }
            }
            sx += span;
        }
    }

    /// Scroll 3: `32×32` tiles, `64×64` column-major map (`2048×2048`), `512`-byte tile stride.
    fn render_scroll3_line(&mut self, y: u16, gfx_rom: &[u8], collect_hi_mask: bool) {
        if gfx_rom.len() < 512 {
            return;
        }
        let tile_count = gfx_rom.len() / 512;
        let map_base = Self::gfx_base_offset(self.cpsa[3]);
        let scroll_x = usize::from(self.cpsa[10]);
        let scroll_y = usize::from(self.cpsa[11]);
        let map_y = (usize::from(y) + scroll_y) & 2047;
        let ty = map_y >> 5;
        let fine_y = map_y & 31;
        let pal_page_base = 3 * 512; // Page 3 = Scroll 3

        let mut sx = 0usize;
        while sx < LINE_W {
            let map_x = (sx + scroll_x) & 2047;
            let tx = map_x >> 5;
            let fine_x_start = map_x & 31;
            let span = (32 - fine_x_start).min(LINE_W - sx);

            let raw_off = map_base + (((tx << 6) | ty) << 2);
            let cell_off = if raw_off < CPS_GFX_RAM_BYTES {
                raw_off
            } else {
                raw_off - CPS_GFX_RAM_BYTES
            };
            let code = usize::from(u16::from_be_bytes([
                self.gfx_ram[cell_off],
                self.gfx_ram[cell_off + 1],
            ])) % tile_count;
            let attr = u16::from_be_bytes([self.gfx_ram[cell_off + 2], self.gfx_ram[cell_off + 3]]);

            let pal_base = pal_page_base + usize::from(attr & 0x1F) * 16;
            let hflip = (attr & 0x20) != 0;
            let vflip = (attr & 0x40) != 0;
            let group = usize::from((attr >> 7) & 0x03);
            let pri_mask = self.priority_mask[group];
            let row = if vflip { 31 - fine_y } else { fine_y };
            let row_off = code * 512 + row * 16;

            for i in 0..span {
                let fx = fine_x_start + i;
                let px_x = if hflip { 31 - fx } else { fx };
                let b = gfx_rom[row_off + (px_x >> 1)];
                let color = if (px_x & 1) == 0 { b >> 4 } else { b & 0x0F };
                if color != 0x0F {
                    let rgba = self.palette_rgba[pal_base + usize::from(color)];
                    if collect_hi_mask && (pri_mask & (1u16 << color)) != 0 {
                        self.hi_mask_line[sx + i] = rgba;
                    } else {
                        self.line_buf[sx + i] = rgba;
                    }
                }
            }
            sx += span;
        }
    }

    #[inline]
    fn sign_extend_10(raw: u16) -> i32 {
        let v = i32::from(raw & 0x03FF);
        if v >= 0x0200 {
            v - 0x0400
        } else {
            v
        }
    }

    #[inline]
    fn sign_extend_9(raw: u16) -> i32 {
        let v = i32::from(raw & 0x01FF);
        if v >= 0x0100 {
            v - 0x0200
        } else {
            v
        }
    }

    /// Renders up to `256` CPS-1 hardware sprites with `w×h` multi-tile block grouping.
    fn render_objects_line_cps1(&mut self, y: u16, gfx_rom: &[u8]) {
        if gfx_rom.len() < 128 {
            return;
        }
        let tile_count = gfx_rom.len() / 128;
        let line_i = i32::from(y);

        // Scan until termination sentinel (`attr & 0xFF00 == 0xFF00`).
        let mut count = 0usize;
        while count < 256 {
            let off = count * 8;
            let attr = u16::from_be_bytes([
                self.cps1_obj_snapshot[off + 6],
                self.cps1_obj_snapshot[off + 7],
            ]);
            if (attr & 0xFF00) == 0xFF00 {
                break;
            }
            count += 1;
        }

        // Draw back-to-front so lower sprite indices appear in front (standard CPS-1 OAM priority).
        for idx in (0..count).rev() {
            let off = idx * 8;
            let raw_x =
                u16::from_be_bytes([self.cps1_obj_snapshot[off], self.cps1_obj_snapshot[off + 1]]);
            let raw_y = u16::from_be_bytes([
                self.cps1_obj_snapshot[off + 2],
                self.cps1_obj_snapshot[off + 3],
            ]);
            let code = usize::from(u16::from_be_bytes([
                self.cps1_obj_snapshot[off + 4],
                self.cps1_obj_snapshot[off + 5],
            ]));
            let attr = u16::from_be_bytes([
                self.cps1_obj_snapshot[off + 6],
                self.cps1_obj_snapshot[off + 7],
            ]);

            if code == 0 && raw_x == 0 && raw_y == 0 && attr == 0 {
                continue;
            }
            let x0 = Self::sign_extend_10(raw_x) - 64;
            let y0 = Self::sign_extend_9(raw_y) - 16;
            self.draw_sprite_block_line(line_i, x0, y0, code, attr, gfx_rom, tile_count);
        }
    }

    /// Renders up to `count` CPS-2 hardware sprites matching `target_pri` (`0..=7`) from active Object RAM.
    fn render_objects_line_cps2(&mut self, y: u16, gfx_rom: &[u8], target_pri: u8, count: usize) {
        if gfx_rom.len() < 128 || count == 0 {
            return;
        }
        let tile_count = gfx_rom.len() / 128;
        let line_i = i32::from(y);
        let bank = usize::from(self.obj_bank & 1);
        let x_bias = i32::from(self.obj_x_offset & 0x03FF);
        let y_bias = i32::from(self.obj_y_offset & 0x01FF);

        for idx in (0..count).rev() {
            let off = idx * 8;
            let raw_x = u16::from_be_bytes([
                self.cps2_obj_ram[bank][off],
                self.cps2_obj_ram[bank][off + 1],
            ]);
            let raw_y = u16::from_be_bytes([
                self.cps2_obj_ram[bank][off + 2],
                self.cps2_obj_ram[bank][off + 3],
            ]);
            let spr_pri = ((raw_y >> 13) & 0x07) as u8;
            if spr_pri != target_pri {
                continue;
            }
            let code_lo = usize::from(u16::from_be_bytes([
                self.cps2_obj_ram[bank][off + 4],
                self.cps2_obj_ram[bank][off + 5],
            ]));
            let code_hi = usize::from((raw_y >> 9) & 0x03) << 16;
            let code = code_hi | code_lo;
            let attr = u16::from_be_bytes([
                self.cps2_obj_ram[bank][off + 6],
                self.cps2_obj_ram[bank][off + 7],
            ]);
            if code == 0 && raw_x == 0 && raw_y == 0 && attr == 0 {
                continue;
            }
            let x0 = Self::sign_extend_10(raw_x) - x_bias;
            let y0 = Self::sign_extend_9(raw_y) - y_bias;
            self.draw_sprite_block_line(line_i, x0, y0, code, attr, gfx_rom, tile_count);
        }
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn draw_sprite_block_line(
        &mut self,
        line_i: i32,
        x0: i32,
        y0: i32,
        base_code: usize,
        attr: u16,
        gfx_rom: &[u8],
        tile_count: usize,
    ) {
        let w_tiles = usize::from((attr >> 8) & 0x0F) + 1;
        let h_tiles = usize::from((attr >> 12) & 0x0F) + 1;
        let total_h = (h_tiles as i32) * 16;
        let rel_y = line_i - y0;
        if rel_y < 0 || rel_y >= total_h {
            return;
        }
        let total_w = (w_tiles as i32) * 16;
        if x0 + total_w <= 0 || x0 >= LINE_W as i32 {
            return;
        }

        let pal_base = usize::from(attr & 0x1F) * 16; // Page 0 = Objects
        let hflip = (attr & 0x20) != 0;
        let vflip = (attr & 0x40) != 0;

        let by = (rel_y as usize) >> 4;
        let fine_y = (rel_y as usize) & 15;
        let tile_by = if vflip { h_tiles - 1 - by } else { by };
        let row = if vflip { 15 - fine_y } else { fine_y };

        for bx in 0..w_tiles {
            let tile_x = x0 + (bx as i32) * 16;
            if tile_x + 16 <= 0 || tile_x >= LINE_W as i32 {
                continue;
            }
            let tile_bx = if hflip { w_tiles - 1 - bx } else { bx };
            let tile_code = (base_code + tile_bx + tile_by * 16) % tile_count;
            let row_off = tile_code * 128 + row * 8;

            let start_px = (-tile_x).max(0) as usize;
            let end_px = ((LINE_W as i32) - tile_x).min(16) as usize;
            for px in start_px..end_px {
                let src_x = if hflip { 15 - px } else { px };
                let b = gfx_rom[row_off + (src_x >> 1)];
                let color = if (src_x & 1) == 0 { b >> 4 } else { b & 0x0F };
                if color != 0x0F {
                    let dst_x = (tile_x + px as i32) as usize;
                    self.line_buf[dst_x] = self.palette_rgba[pal_base + usize::from(color)];
                }
            }
        }
    }

    /// Presents the rendered frame to `video` applying `Normal` (`384×224`), `TateCw` (`90° CW`,
    /// `224×384`), or `TateCcw` (`270° CCW`, `224×384`) rotation cleanly with zero allocations.
    pub fn present_to_sink(&self, video: &mut dyn VideoSink, rotation: CpsRotation) {
        let (out_w, out_h) = rotation.output_dimensions();
        if let Some(mut surface) = video.surface_mut(0, out_w, out_h, PixelFormat::Rgba8888) {
            match rotation {
                CpsRotation::Normal => {
                    let src_w = CPS_DISPLAY_WIDTH as usize;
                    let src_h = CPS_DISPLAY_HEIGHT as usize;
                    for y in 0..src_h {
                        if let Some(dst_row) = surface.row_mut(y as u16) {
                            let row_base = y * src_w;
                            for x in 0..src_w {
                                let px = self.framebuffer[row_base + x].to_le_bytes();
                                let off = x * 4;
                                if off + 4 <= dst_row.len() {
                                    dst_row[off..off + 4].copy_from_slice(&px);
                                }
                            }
                        }
                    }
                }
                CpsRotation::TateCw => {
                    // 90° CW: (dx, dy) in 224×384 <- (sx = dy, sy = 223 - dx) in 384×224
                    let w = CPS_TATE_DISPLAY_WIDTH as usize;
                    let h = CPS_TATE_DISPLAY_HEIGHT as usize;
                    let src_w = CPS_DISPLAY_WIDTH as usize;
                    let max_sy = (CPS_DISPLAY_HEIGHT as usize) - 1;
                    for dy in 0..h {
                        if let Some(dst_row) = surface.row_mut(dy as u16) {
                            for dx in 0..w {
                                let sy = max_sy - dx;
                                let px = self.framebuffer[sy * src_w + dy].to_le_bytes();
                                let off = dx * 4;
                                if off + 4 <= dst_row.len() {
                                    dst_row[off..off + 4].copy_from_slice(&px);
                                }
                            }
                        }
                    }
                }
                CpsRotation::TateCcw => {
                    // 270° CCW: (dx, dy) in 224×384 <- (sx = 383 - dy, sy = dx) in 384×224
                    let w = CPS_TATE_DISPLAY_WIDTH as usize;
                    let h = CPS_TATE_DISPLAY_HEIGHT as usize;
                    let src_w = CPS_DISPLAY_WIDTH as usize;
                    let max_sx = src_w - 1;
                    for dy in 0..h {
                        if let Some(dst_row) = surface.row_mut(dy as u16) {
                            let sx = max_sx - dy;
                            for dx in 0..w {
                                let px = self.framebuffer[dx * src_w + sx].to_le_bytes();
                                let off = dx * 4;
                                if off + 4 <= dst_row.len() {
                                    dst_row[off..off + 4].copy_from_slice(&px);
                                }
                            }
                        }
                    }
                }
            }
        }
        video.present(
            0,
            out_w,
            out_h,
            PixelFormat::Rgba8888,
            InterlaceField::Progressive,
        );
    }

    pub fn save_state(&self) -> CpsPpuSaveState {
        CpsPpuSaveState {
            board: self.board,
            cpsa: self.cpsa,
            cpsb: self.cpsb,
            frg: self.frg,
            cpsb_id: self.cpsb_id,
            layer_ctrl: self.layer_ctrl,
            priority_mask: self.priority_mask,
            palette_ctrl: self.palette_ctrl,
            mult_a: self.mult_a,
            mult_b: self.mult_b,
            obj_bank: self.obj_bank,
            obj_x_offset: self.obj_x_offset,
            obj_y_offset: self.obj_y_offset,
            cps2_layer_pri: self.cps2_layer_pri,
            irq0_line: self.irq0_line,
            irq1_line: self.irq1_line,
            irq_ctrl: self.irq_ctrl,
            irq_status: self.irq_status,
            vblank_irq_pending: self.vblank_irq_pending,
            raster_irq_pending: self.raster_irq_pending,
            current_line: self.current_line,
            layer_mask: self.layer_mask,
            cps1_obj_snapshot: self.cps1_obj_snapshot.to_vec(),
        }
    }

    pub fn load_state(&mut self, st: &CpsPpuSaveState) {
        self.board = st.board;
        self.cpsa = st.cpsa;
        self.cpsb = st.cpsb;
        self.frg = st.frg;
        self.cpsb_id = st.cpsb_id;
        self.layer_ctrl = st.layer_ctrl;
        self.priority_mask = st.priority_mask;
        self.palette_ctrl = st.palette_ctrl;
        self.mult_a = st.mult_a;
        self.mult_b = st.mult_b;
        self.obj_bank = st.obj_bank & 1;
        self.obj_x_offset = st.obj_x_offset;
        self.obj_y_offset = st.obj_y_offset;
        self.cps2_layer_pri = st.cps2_layer_pri;
        self.irq0_line = st.irq0_line;
        self.irq1_line = st.irq1_line;
        self.irq_ctrl = st.irq_ctrl;
        self.irq_status = st.irq_status;
        self.vblank_irq_pending = st.vblank_irq_pending;
        self.raster_irq_pending = st.raster_irq_pending;
        self.current_line = st.current_line;
        self.layer_mask = st.layer_mask;
        self.cps1_obj_snapshot.fill(0);
        let n = st.cps1_obj_snapshot.len().min(CPS1_OBJ_SNAPSHOT_BYTES);
        self.cps1_obj_snapshot[..n].copy_from_slice(&st.cps1_obj_snapshot[..n]);
        self.palette_dirty = true;
    }
}
