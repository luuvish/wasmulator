// SPDX-License-Identifier: MIT
//! SNK Neo Geo LSPC2 Sprite-Driven Video Engine (`320×224` native / `304×224` overscan crop):
//! - `64 KiB` Lower VRAM (`$0000..$7FFF`: `SCB1` `$0000..$6FFF` + `40×32` Fix map `$7000..$74FF`)
//!   + `4 KiB` Upper Fast VRAM (`$8000..$87FF`: `SCB2` shrink, `SCB3` Y/sticky/height, `SCB4` X)
//! - Memory-mapped register interface `$3C0000..$3C000E` (`VRAMADDR`, `VRAMRW` with latched read
//!   buffer, signed `VRAMMOD` with bit-15-preserving wrap, `LSPCMODE`, 32-bit reloadable pixel
//!   timer `TIMERHIGH`/`TIMERLOW`, `IRQACK`, `TIMERSTOP`)
//! - 380 Hardware Sprites (`0..=380`), authentic `96` sprites/scanline limit toggle, sticky
//!   horizontal chaining, clean-room exact 4-bit X shrink (`1..=16 px`) & 8-bit Y shrink
//!   (`1..=256 / 512 px`), 4-frame & 8-frame tile auto-animation
//! - Top-priority `40×32` (`8×8`) Fix layer (Cart S-ROM or Clean-Room BIOS SFIX via `$3A000B`/`$3A001B`)
//! - Dual-bank `2 × 4096` 16-bit Palette RAM (`$400000..$401FFF`: `RGB555` + dark bit + RGB LSBs,
//!   backdrop entry `4095`, and `$3A0001`/`$3A0011` shadow mode)
//! - Scanline Raster IRQ (`IPL2`, ack bit 1), VBlank IRQ (`IPL1`, ack bit 2), Cold Boot (`IPL3`, ack bit 0).

use alloc::vec;
use alloc::vec::Vec;
use serde::{Deserialize, Serialize};

use crate::profile::{
    NEOGEO_ACTIVE_LINE_START, NEOGEO_DISPLAY_HEIGHT, NEOGEO_DISPLAY_WIDTH, NEOGEO_VCOUNTER_START,
};
use crate::storage::NeoGeoCartridge;

/// Lower VRAM size in 16-bit words (`$0000..$7FFF` = `32,768` words = `64 KiB`).
pub const LSPC2_VRAM_LOW_WORDS: usize = 0x8000;
/// Upper fast VRAM size in 16-bit words (`$8000..$87FF` = `2,048` words = `4 KiB`).
pub const LSPC2_VRAM_HIGH_WORDS: usize = 0x0800;
/// Palette entries per bank (`256` palettes × `16` colors = `4,096` words = `8 KiB`).
pub const LSPC2_PALETTE_ENTRIES: usize = 4096;
/// Backdrop palette index (entry `4095` = `$401FFE` in active palette bank).
pub const LSPC2_BACKDROP_INDEX: usize = 4095;
/// Maximum hardware sprites per frame (`0..=380`, 380 user sprites + slot 0).
pub const LSPC2_MAX_SPRITES: usize = 381;
/// Hardware per-scanline sprite limit on real LSPC2 silicon.
pub const LSPC2_SCANLINE_SPRITE_LIMIT: usize = 96;

/// IRQ pending bitmask bits matching `REG_IRQACK` (`$3C000C`):
/// - Bit 2 (`0x04`): VBlank interrupt (`68k IPL 1`, `$000064`)
/// - Bit 1 (`0x02`): Scanline/Pixel Timer Raster interrupt (`68k IPL 2`, `$000068`)
/// - Bit 0 (`0x01`): Cold Boot / Pending interrupt (`68k IPL 3`, `$00006C`)
pub mod lspc_irq {
    pub const COLD_BOOT: u8 = 0x01;
    pub const TIMER: u8 = 0x02;
    pub const VBLANK: u8 = 0x04;
}

/// Compile-time clean-room Neo Geo LSPC2 4-bit horizontal shrink table (`h_shrink = 0..=15` ->
/// `h_shrink + 1` ascending source pixel columns from `0..=15`).
const fn build_x_shrink_table() -> [[u8; 16]; 16] {
    // Exact LSPC2 silicon activation order: `8, 4, 12, 2, 14, 6, 10, 0, 9, 3, 15, 7, 13, 1, 5, 11`.
    const COL_PRIORITY: [u8; 16] = [7, 13, 3, 9, 1, 14, 5, 11, 0, 8, 6, 15, 2, 12, 4, 10];
    let mut table = [[0u8; 16]; 16];
    let mut h = 0usize;
    while h < 16 {
        let mut out_idx = 0usize;
        let mut col = 0usize;
        while col < 16 {
            if (COL_PRIORITY[col] as usize) <= h {
                table[h][out_idx] = col as u8;
                out_idx += 1;
            }
            col += 1;
        }
        h += 1;
    }
    table
}

/// Precomputed LSPC2 horizontal shrink source-column LUT (`X_SHRINK_TABLE[h_shrink][0..=h_shrink]`).
pub const X_SHRINK_TABLE: [[u8; 16]; 16] = build_x_shrink_table();

/// 4-bit bit-reversal activation priority matching Neo Geo `000-lo.lo` vertical decimation.
const Y_SHRINK_REV4: [u8; 16] = [0, 8, 4, 12, 2, 10, 6, 14, 1, 9, 5, 13, 3, 11, 7, 15];

/// Clean-room row-selection table for `000-lo.lo` vertical shrinking:
/// `Y_ROW_LUT[count][k]` gives the `k`-th ascending row (`0..16`) among the `count` (`1..=16`)
/// rows with lowest `Y_SHRINK_REV4[row]` activation priority.
const fn build_y_row_lut() -> [[u8; 16]; 17] {
    let mut lut = [[0u8; 16]; 17];
    let mut count = 1usize;
    while count <= 16 {
        let mut out = 0usize;
        let mut r = 0usize;
        while r < 16 {
            if (Y_SHRINK_REV4[r] as usize) < count {
                lut[count][out] = r as u8;
                out += 1;
            }
            r += 1;
        }
        count += 1;
    }
    lut
}

const Y_ROW_LUT: [[u8; 16]; 17] = build_y_row_lut();

/// Clean-room top-half `000-lo.lo` lookup: maps `(v_shrink, idx)` with `idx <= v_shrink` to
/// `(tile_in_top_half: 0..16, row_in_tile: 0..16)`.
#[inline]
const fn y_shrink_top_entry(v_shrink: u8, idx: u16) -> (u8, u8) {
    let zoom_y = (v_shrink as u16) + 1;
    let base_rows = (zoom_y >> 4) as u8;
    let rem_tiles = (zoom_y & 15) as u8;
    let mut rem = idx;
    let mut t = 0usize;
    while t < 16 {
        let extra = if Y_SHRINK_REV4[t] < rem_tiles { 1 } else { 0 };
        let rows_in_t = base_rows + extra;
        if rem < (rows_in_t as u16) {
            return (t as u8, Y_ROW_LUT[rows_in_t as usize][rem as usize]);
        }
        rem -= rows_in_t as u16;
        t += 1;
    }
    (15, 15)
}

/// Clean-room vertical shrink coordinate mapper for Neo Geo LSPC2 sprites (`000-lo.lo` semantics).
///
/// Maps vertical offset `dy` (`0..512`, relative to sprite top) under 8-bit `v_shrink` (`0..=255`)
/// and 6-bit `height` (`0..=63`) to `Some((tile_in_strip: 0..32, row_in_tile: 0..16))`, or `None`
/// if `dy` falls outside the shrunk sprite's active vertical span.
///
/// Top half (`dy < zoom_y`) indexes forward; bottom half (`zoom_y <= dy < 2 * zoom_y`) mirrors
/// symmetrically from the end and complements `(tile = 31 - t, row = 15 - r)`, matching real LSPC2
/// `000-lo.lo` hardware.
#[inline]
pub const fn map_y_shrink(v_shrink: u8, dy: u16, height: u8) -> Option<(u8, u8)> {
    if height == 0 {
        return None;
    }
    let zoom_y = (v_shrink as u16) + 1; // 1..=256 scanlines per 16-tile half
    let full_period = zoom_y * 2; // 2..=512 scanlines per 32-tile strip

    if height >= 33 {
        // Full-height wrapping strip (tiles 0..31 wrap seamlessly with mirrored bottom half).
        let wrapped = dy % full_period;
        if wrapped < zoom_y {
            Some(y_shrink_top_entry(v_shrink, wrapped))
        } else {
            let rev_idx = (full_period - 1) - wrapped;
            let (t, r) = y_shrink_top_entry(v_shrink, rev_idx);
            Some((31 - t, 15 - r))
        }
    } else {
        if dy >= full_period {
            return None;
        }
        if dy < zoom_y {
            let (tile, row) = y_shrink_top_entry(v_shrink, dy);
            if tile < height {
                Some((tile, row))
            } else {
                None
            }
        } else {
            if height <= 16 {
                return None;
            }
            let rev_idx = (full_period - 1) - dy;
            let (t, r) = y_shrink_top_entry(v_shrink, rev_idx);
            let tile = 31 - t;
            if tile < height {
                Some((tile, 15 - r))
            } else {
                None
            }
        }
    }
}

/// Converts a 16-bit SNK Neo Geo Palette RAM word into packed little-endian RGBA8888 `u32`
/// (`[R, G, B, 0xFF]`).
///
/// Bit layout (`D R0 G0 B0 | R4 R3 R2 R1 | G4 G3 G2 G1 | B4 B3 B2 B1`):
/// - Bit 15: Dark bit (`D`, subtracts 1 step on the 6-bit resistor DAC when set; `$8000` = `0/63`,
///   `$0000` = `1/63`)
/// - Bits 14/13/12: R/G/B LSB (`R0`/`G0`/`B0`)
/// - Bits `11..8` / `7..4` / `3..0`: R/G/B upper 4 bits (`4..1`)
/// - When `shadow` (`$3A0011`) is active, output RGB intensity is halved (`>> 1`).
#[inline]
pub const fn neogeo_color_to_rgba_u32(word: u16, shadow: bool) -> u32 {
    let dark = ((word >> 15) & 1) as u32;
    let r5 = (((word >> 7) & 0x1E) | ((word >> 14) & 1)) as u32;
    let g5 = (((word >> 3) & 0x1E) | ((word >> 13) & 1)) as u32;
    let b5 = (((word << 1) & 0x1E) | ((word >> 12) & 1)) as u32;

    let r6 = (r5 << 1) | (dark ^ 1);
    let g6 = (g5 << 1) | (dark ^ 1);
    let b6 = (b5 << 1) | (dark ^ 1);

    let mut r8 = ((r6 * 255 + 31) / 63) as u8;
    let mut g8 = ((g6 * 255 + 31) / 63) as u8;
    let mut b8 = ((b6 * 255 + 31) / 63) as u8;
    if shadow {
        r8 >>= 1;
        g8 >>= 1;
        b8 >>= 1;
    }
    u32::from_le_bytes([r8, g8, b8, 0xFF])
}

/// Guest-only deterministic SaveState snapshot of [`Lspc2`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Lspc2SaveState {
    pub vram_low: Vec<u16>,
    pub vram_high: Vec<u16>,
    pub palette_bank0: Vec<u16>,
    pub palette_bank1: Vec<u16>,
    pub palette_bank: u8,
    pub shadow_mode: bool,
    pub use_bios_fix: bool,
    pub vram_addr: u16,
    pub vram_mod: i16,
    pub vram_read_buf: u16,
    pub lspc_mode: u16,
    pub timer_reload: u32,
    pub timer_counter: u32,
    pub timer_stopped: bool,
    pub irq_pending: u8,
    pub aa_counter: u8,
    pub aa_frame_countdown: u16,
    pub current_line: u16,
    pub line_pixel: u16,
    pub sprite_limit: bool,
}

/// Complete SNK Neo Geo LSPC2 Video Engine state & scanline rasterizer.
pub struct Lspc2 {
    /// `$0000..$7FFF` lower VRAM (`SCB1` + `40×32` Fix layer).
    pub vram_low: Vec<u16>,
    /// `$8000..$87FF` upper fast VRAM (`SCB2` + `SCB3` + `SCB4`).
    pub vram_high: Vec<u16>,
    /// Dual-bank `2 × 4096` 16-bit Palette RAM (`$400000..$401FFF`).
    pub palette_ram: [Vec<u16>; 2],
    /// Pre-decoded RGBA8888 LUT (`normal` + `shadow`) updated on palette writes.
    palette_rgba_normal: [Vec<u32>; 2],
    palette_rgba_shadow: [Vec<u32>; 2],

    /// Active Palette RAM bank (`0` via `$3A001F`, `1` via `$3A000F`).
    pub palette_bank: u8,
    /// Global shadow darken mode (`false` via `$3A0001`, `true` via `$3A0011`).
    pub shadow_mode: bool,
    /// Fix layer source (`true` = BIOS SFIX via `$3A000B`, `false` = Cart S-ROM via `$3A001B`).
    pub use_bios_fix: bool,

    /// LSPC2 VRAM pointer (`$3C0000` write).
    pub vram_addr: u16,
    /// Signed 16-bit VRAM auto-increment modulo (`$3C0004`).
    pub vram_mod: i16,
    /// Latched VRAM read word returned by `$3C0000` / `$3C0002` reads.
    pub vram_read_buf: u16,
    /// `REG_LSPCMODE` (`$3C0006` write).
    pub lspc_mode: u16,
    /// 32-bit raster pixel timer reload register (`$3C0008` high, `$3C000A` low).
    pub timer_reload: u32,
    /// 32-bit raster pixel timer active down-counter.
    pub timer_counter: u32,
    /// `REG_TIMERSTOP` (`$3C000E` bit 0).
    pub timer_stopped: bool,
    /// Active unacknowledged IRQ flags (`lspc_irq::VBLANK | TIMER | COLD_BOOT`).
    pub irq_pending: u8,

    /// 3-bit hardware sprite tile auto-animation counter (`0..=7`).
    pub aa_counter: u8,
    /// Frame countdown until next `aa_counter` increment.
    pub aa_frame_countdown: u16,

    /// Current scanline index within frame (`0..264`).
    pub current_line: u16,
    /// Current horizontal dot offset within scanline (`0..384`).
    pub line_pixel: u16,
    /// Authentic `96` sprites/scanline hardware limit (`true` default).
    pub sprite_limit: bool,

    /// Diagnostic telemetry from the most recent frame.
    pub max_sprites_on_line: u16,
    pub total_sprites_drawn_frame: u32,
    pub raster_irqs_this_frame: u32,

    /// Native `320 × 224` RGBA8888 output framebuffer (`286,720` bytes).
    pub framebuffer: Vec<u8>,
}

impl Lspc2 {
    pub fn new(sprite_limit: bool) -> Self {
        let mut lspc = Self {
            vram_low: vec![0u16; LSPC2_VRAM_LOW_WORDS],
            vram_high: vec![0u16; LSPC2_VRAM_HIGH_WORDS],
            palette_ram: [
                vec![0u16; LSPC2_PALETTE_ENTRIES],
                vec![0u16; LSPC2_PALETTE_ENTRIES],
            ],
            palette_rgba_normal: [
                vec![0xFF00_0000u32; LSPC2_PALETTE_ENTRIES],
                vec![0xFF00_0000u32; LSPC2_PALETTE_ENTRIES],
            ],
            palette_rgba_shadow: [
                vec![0xFF00_0000u32; LSPC2_PALETTE_ENTRIES],
                vec![0xFF00_0000u32; LSPC2_PALETTE_ENTRIES],
            ],
            palette_bank: 0,
            shadow_mode: false,
            use_bios_fix: true,
            vram_addr: 0,
            vram_mod: 1,
            vram_read_buf: 0,
            lspc_mode: 0,
            timer_reload: 0,
            timer_counter: 0,
            timer_stopped: false,
            irq_pending: 0,
            aa_counter: 0,
            aa_frame_countdown: 0,
            current_line: 0,
            line_pixel: 0,
            sprite_limit,
            max_sprites_on_line: 0,
            total_sprites_drawn_frame: 0,
            raster_irqs_this_frame: 0,
            framebuffer: vec![
                0u8;
                usize::from(NEOGEO_DISPLAY_WIDTH)
                    * usize::from(NEOGEO_DISPLAY_HEIGHT)
                    * 4
            ],
        };
        lspc.rebuild_palette_luts();
        lspc
    }

    pub fn reset(&mut self, hard: bool) {
        if hard {
            self.vram_low.fill(0);
            self.vram_high.fill(0);
            self.palette_ram[0].fill(0);
            self.palette_ram[1].fill(0);
            self.framebuffer.fill(0);
            self.rebuild_palette_luts();
        }
        self.palette_bank = 0;
        self.shadow_mode = false;
        self.use_bios_fix = true;
        self.vram_addr = 0;
        self.vram_mod = 1;
        self.vram_read_buf = self.read_vram_word(0);
        self.lspc_mode = 0;
        self.timer_reload = 0;
        self.timer_counter = 0;
        self.timer_stopped = false;
        self.irq_pending = 0;
        self.aa_counter = 0;
        self.aa_frame_countdown = 0;
        self.current_line = 0;
        self.line_pixel = 0;
        self.max_sprites_on_line = 0;
        self.total_sprites_drawn_frame = 0;
        self.raster_irqs_this_frame = 0;
    }

    /// Rebuilds the pre-decoded normal and shadow RGBA8888 LUTs for both palette banks.
    pub fn rebuild_palette_luts(&mut self) {
        for bank in 0..2usize {
            for i in 0..LSPC2_PALETTE_ENTRIES {
                let w = self.palette_ram[bank][i];
                self.palette_rgba_normal[bank][i] = neogeo_color_to_rgba_u32(w, false);
                self.palette_rgba_shadow[bank][i] = neogeo_color_to_rgba_u32(w, true);
            }
        }
    }

    // ---- VRAM & Palette Access ----

    #[inline]
    pub fn read_vram_word(&self, addr: u16) -> u16 {
        if (addr & 0x8000) == 0 {
            self.vram_low[usize::from(addr & 0x7FFF)]
        } else {
            self.vram_high[usize::from(addr & 0x07FF)]
        }
    }

    #[inline]
    pub fn write_vram_word(&mut self, addr: u16, val: u16) {
        if (addr & 0x8000) == 0 {
            self.vram_low[usize::from(addr & 0x7FFF)] = val;
        } else {
            self.vram_high[usize::from(addr & 0x07FF)] = val;
        }
    }

    #[inline]
    pub fn read_palette_word(&self, word_idx: usize) -> u16 {
        let bank = usize::from(self.palette_bank & 1);
        self.palette_ram[bank][word_idx & 0x0FFF]
    }

    #[inline]
    pub fn write_palette_word(&mut self, word_idx: usize, val: u16) {
        let bank = usize::from(self.palette_bank & 1);
        let idx = word_idx & 0x0FFF;
        self.palette_ram[bank][idx] = val;
        self.palette_rgba_normal[bank][idx] = neogeo_color_to_rgba_u32(val, false);
        self.palette_rgba_shadow[bank][idx] = neogeo_color_to_rgba_u32(val, true);
    }

    #[inline]
    fn active_palette_rgba(&self) -> &[u32] {
        let bank = usize::from(self.palette_bank & 1);
        if self.shadow_mode {
            &self.palette_rgba_shadow[bank]
        } else {
            &self.palette_rgba_normal[bank]
        }
    }

    // ---- 68000 Register Interface (`$3C0000..$3C000E`) ----

    /// Returns the 9-bit hardware vertical raster counter (`$0F8..=$1FF`) for `current_line`.
    #[inline]
    pub const fn vcounter(&self) -> u16 {
        NEOGEO_VCOUNTER_START + self.current_line
    }

    /// Reads an LSPC2 16-bit register (`reg_offset = addr & 0x0E`).
    #[inline]
    pub fn read_reg16(&self, reg_offset: u32) -> u16 {
        match reg_offset & 0x0E {
            0x00 | 0x02 => self.vram_read_buf,
            0x04 => self.vram_mod as u16,
            0x06 => {
                // REG_LSPCMODE read: bits 15..7 = 9-bit vcounter, bit 3 = PAL(0), bits 2..0 = aa_counter.
                ((self.vcounter() & 0x01FF) << 7) | u16::from(self.aa_counter & 0x07)
            }
            _ => 0xFFFF,
        }
    }

    /// Writes an LSPC2 16-bit register (`reg_offset = addr & 0x0E`).
    #[inline]
    pub fn write_reg16(&mut self, reg_offset: u32, val: u16) {
        match reg_offset & 0x0E {
            0x00 => {
                // REG_VRAMADDR: set VRAM cursor and immediately prefetch read buffer.
                self.vram_addr = val;
                self.vram_read_buf = self.read_vram_word(val);
            }
            0x02 => {
                // REG_VRAMRW: write at current cursor, then auto-increment preserving bit 15.
                self.write_vram_word(self.vram_addr, val);
                let high_bit = self.vram_addr & 0x8000;
                let next_lo = self.vram_addr.wrapping_add(self.vram_mod as u16) & 0x7FFF;
                self.vram_addr = high_bit | next_lo;
                self.vram_read_buf = self.read_vram_word(self.vram_addr);
            }
            0x04 => {
                // REG_VRAMMOD: signed 16-bit auto-increment step.
                self.vram_mod = val as i16;
            }
            0x06 => {
                // REG_LSPCMODE: AA speed (15..8), timer reload flags (7..5), timer IRQ en (4), AA disable (3).
                self.lspc_mode = val;
            }
            0x08 => {
                // REG_TIMERHIGH: upper 16 bits of 32-bit timer reload.
                self.timer_reload = (self.timer_reload & 0x0000_FFFF) | (u32::from(val) << 16);
            }
            0x0A => {
                // REG_TIMERLOW: lower 16 bits of 32-bit timer reload; immediate reload if bit 5 set.
                self.timer_reload = (self.timer_reload & 0xFFFF_0000) | u32::from(val);
                if (self.lspc_mode & 0x0020) != 0 {
                    self.timer_counter = self.timer_reload;
                }
            }
            0x0C => {
                // REG_IRQACK: bit 2 = VBlank (IPL1), bit 1 = Timer (IPL2), bit 0 = ColdBoot (IPL3).
                self.irq_pending &= !((val as u8) & 0x07);
            }
            0x0E => {
                // REG_TIMERSTOP: bit 0 pauses timer only during PAL extra blanking lines (ignored in NTSC).
                self.timer_stopped = (val & 0x0001) != 0;
            }
            _ => {}
        }
    }

    // ---- Interrupts & Pixel Timer ----

    /// Returns the highest active 68000 interrupt priority level (`0`, `1`, `2`, or `3`).
    #[inline]
    pub const fn irq_level(&self) -> u8 {
        if (self.irq_pending & lspc_irq::COLD_BOOT) != 0 {
            3
        } else if (self.irq_pending & lspc_irq::TIMER) != 0 {
            2
        } else if (self.irq_pending & lspc_irq::VBLANK) != 0 {
            1
        } else {
            0
        }
    }

    /// Returns whether the LSPC2 scanline raster timer IRQ is enabled (`LSPCMODE` bit 4).
    #[inline]
    pub const fn timer_irq_enabled(&self) -> bool {
        (self.lspc_mode & 0x0010) != 0
    }

    /// Resets per-frame raster counters at the start of frame line 0 (`vline = $0F8`).
    pub fn begin_frame(&mut self) {
        self.current_line = 0;
        self.line_pixel = 0;
        self.max_sprites_on_line = 0;
        self.total_sprites_drawn_frame = 0;
        self.raster_irqs_this_frame = 0;
    }

    /// Asserts VBlank IRQ (`IPL1`, acked by `$3C000C` bit 2) and steps auto-animation at
    /// `NEOGEO_VBLANK_IRQ_LINE` (hardware `vline = $1F0`, immediately after active line 223).
    pub fn on_vblank_start(&mut self) {
        self.irq_pending |= lspc_irq::VBLANK;

        // Hardware auto-animation counter ticks every `(aa_speed + 1)` frames when enabled.
        let aa_disabled = (self.lspc_mode & 0x0008) != 0;
        if !aa_disabled {
            if self.aa_frame_countdown == 0 {
                self.aa_counter = (self.aa_counter + 1) & 0x07;
                self.aa_frame_countdown = (self.lspc_mode >> 8) & 0xFF;
            } else {
                self.aa_frame_countdown -= 1;
            }
        }
    }

    /// Called at scanline `NEOGEO_TIMER_VBLANK_RELOAD_LINE` (`vline = $100`): reloads the 32-bit
    /// pixel timer when `LSPCMODE` bit 6 is set.
    #[inline]
    pub fn on_vblank_end_timer_reload(&mut self) {
        if (self.lspc_mode & 0x0040) != 0 {
            self.timer_counter = self.timer_reload;
        }
    }

    /// Computes how many pixel ticks (`<= max_pixels`) remain until the next timer underflow
    /// (or returns `max_pixels` if the timer will not fire during this slice).
    #[inline]
    pub fn pixels_until_timer_event(&self, max_pixels: u32) -> u32 {
        // REG_TIMERSTOP only affects PAL extra blanking lines; ignored in NTSC 60 Hz mode.
        if max_pixels == 0 {
            return 0;
        }
        // Only split scanline if timer IRQ or auto-reload can trigger within `max_pixels`.
        if self.timer_irq_enabled() && self.timer_counter < max_pixels {
            (self.timer_counter + 1).min(max_pixels)
        } else {
            max_pixels
        }
    }

    /// Advances the 32-bit pixel timer by `pixels` (`6.0 MHz` pixel clock), asserting Timer IRQ
    /// (`IPL2`) when the counter underflows past zero.
    #[inline]
    pub fn step_timer_pixels(&mut self, pixels: u32) {
        // REG_TIMERSTOP only pauses during PAL extra blanking lines; ignored in NTSC 60 Hz mode.
        if pixels == 0 {
            return;
        }
        let mut rem = pixels;
        while rem > 0 {
            if self.timer_counter >= rem {
                self.timer_counter -= rem;
                return;
            }
            // Counter reaches 0 and wraps/reloads on the next tick.
            rem -= self.timer_counter + 1;
            if self.timer_irq_enabled() {
                self.irq_pending |= lspc_irq::TIMER;
                self.raster_irqs_this_frame = self.raster_irqs_this_frame.saturating_add(1);
            }
            if (self.lspc_mode & 0x0080) != 0 {
                // Bit 7: auto-reload timer when counter reaches zero (repetitive mode).
                self.timer_counter = self.timer_reload;
                // Guard against reload == 0 spinning forever inside a single slice.
                if self.timer_reload == 0 {
                    break;
                }
            } else {
                self.timer_counter = u32::MAX;
                break;
            }
        }
    }

    // ---- Scanline Rasterizer (`320 × 224` RGBA8888) ----

    /// Renders active scanline `screen_y` (`0..224`, corresponding to `current_line = 24..248`)
    /// into `self.framebuffer`:
    /// 1. Backdrop fill (active palette entry `4095`)
    /// 2. Sprites `0..=380` with sticky horizontal chaining, exact X/Y shrink, 4/8-frame
    ///    auto-animation, H/V flip, and `96`/line hardware limit (`self.sprite_limit`)
    /// 3. Top-priority `40 × 32` (`8×8`) Fix layer (rows `2..30`, Cart S-ROM or BIOS SFIX)
    pub fn render_scanline(
        &mut self,
        screen_y: u16,
        cart: &mut NeoGeoCartridge,
        bios_sfix: &[u8],
        present_video: bool,
    ) {
        if !present_video || screen_y >= NEOGEO_DISPLAY_HEIGHT {
            return;
        }

        let mut line_buf = [0u32; NEOGEO_DISPLAY_WIDTH as usize];
        let pal_lut = self.active_palette_rgba();
        let backdrop = pal_lut[LSPC2_BACKDROP_INDEX];
        line_buf.fill(backdrop);

        // ---- Pass 1: Hardware Sprites (`0..=380`) ----
        let aa_disabled = (self.lspc_mode & 0x0008) != 0;
        let aa_cnt = u32::from(self.aa_counter & 0x07);
        let max_on_line = if self.sprite_limit {
            LSPC2_SCANLINE_SPRITE_LIMIT
        } else {
            LSPC2_MAX_SPRITES
        };

        let mut chain_x: i32 = 0;
        let mut chain_raw_y: u16 = 0;
        let mut chain_v_shrink: u8 = 0xFF;
        let mut chain_height: u8 = 0;
        let mut prev_h_shrink: u8 = 0x0F;
        let mut sprites_on_line: usize = 0;

        for s in 0..LSPC2_MAX_SPRITES {
            let scb2 = self.vram_high[s];
            let scb3 = self.vram_high[0x200 + s];
            let scb4 = self.vram_high[0x400 + s];

            let sticky = (scb3 & 0x0040) != 0;
            let h_shrink = ((scb2 >> 8) & 0x0F) as u8;

            let (x, raw_y, v_shrink, height) = if sticky {
                (
                    (chain_x + i32::from(prev_h_shrink) + 1) & 0x1FF,
                    chain_raw_y,
                    chain_v_shrink,
                    chain_height,
                )
            } else {
                (
                    i32::from((scb4 >> 7) & 0x1FF),
                    (scb3 >> 7) & 0x1FF,
                    (scb2 & 0xFF) as u8,
                    (scb3 & 0x3F) as u8,
                )
            };

            chain_x = x;
            chain_raw_y = raw_y;
            chain_v_shrink = v_shrink;
            chain_height = height;
            prev_h_shrink = h_shrink;

            if height == 0 {
                continue;
            }

            // Screen top Y = (496 - raw_y) mod 512; dy = (screen_y - top_y) mod 512.
            let top_y = (496u16.wrapping_sub(raw_y)) & 0x01FF;
            let dy = screen_y.wrapping_sub(top_y) & 0x01FF;
            let Some((tile_in_strip, tile_row)) = map_y_shrink(v_shrink, dy, height) else {
                continue;
            };

            if sprites_on_line >= max_on_line {
                break;
            }
            sprites_on_line += 1;

            // Horizontal off-screen fast reject (`x` in `320..496` cannot intersect `0..320`).
            let width = usize::from(h_shrink) + 1;
            if x >= 320 && x + (width as i32) <= 512 {
                continue;
            }

            // Read SCB1 tile number, palette, flips, and auto-animation bits.
            let scb1_base = s * 64 + usize::from(tile_in_strip) * 2;
            let word0 = self.vram_low[scb1_base];
            let word1 = self.vram_low[scb1_base + 1];

            let mut tile_num = (u32::from(word1 & 0x00F0) << 12) | u32::from(word0);
            if !aa_disabled {
                if (word1 & 0x0008) != 0 {
                    tile_num = (tile_num & !0x07) | aa_cnt;
                } else if (word1 & 0x0004) != 0 {
                    tile_num = (tile_num & !0x03) | (aa_cnt & 0x03);
                }
            }

            let h_flip = (word1 & 0x0001) != 0;
            let v_flip = (word1 & 0x0002) != 0;
            let row = if v_flip { 15 - tile_row } else { tile_row };
            let pal_base = usize::from((word1 >> 8) & 0xFF) * 16;

            // Fetch left (`+64`) and right (`+0`) 4-byte bitplane quads via 64 KiB C-ROM LRU cache.
            let tile_base = u64::from(tile_num) * 128;
            let row_off = u64::from(row) * 4;
            let right_q = cart.read_c_bitplanes(tile_base + row_off);
            let left_q = cart.read_c_bitplanes(tile_base + 64 + row_off);

            if left_q == [0; 4] && right_q == [0; 4] {
                continue;
            }

            // Decode the 16 4-bit color indices for this tile scanline once.
            let mut px16 = [0u8; 16];
            decode_bitplane_8px(left_q, &mut px16[0..8]);
            decode_bitplane_8px(right_q, &mut px16[8..16]);

            let pal_lut = self.active_palette_rgba();
            if h_shrink == 15 {
                // Fast unshrunk 16px path (most common case).
                for dx in 0..16usize {
                    let sx = ((x + dx as i32) & 0x1FF) as usize;
                    if sx < 320 {
                        let src_col = if h_flip { 15 - dx } else { dx };
                        let ci = px16[src_col];
                        if ci != 0 {
                            line_buf[sx] = pal_lut[pal_base + usize::from(ci)];
                        }
                    }
                }
            } else {
                let cols = &X_SHRINK_TABLE[usize::from(h_shrink)];
                for (dx, &raw_col) in cols.iter().take(width).enumerate() {
                    let sx = ((x + dx as i32) & 0x1FF) as usize;
                    if sx < 320 {
                        let src_col = if h_flip {
                            15 - usize::from(raw_col)
                        } else {
                            usize::from(raw_col)
                        };
                        let ci = px16[src_col];
                        if ci != 0 {
                            line_buf[sx] = pal_lut[pal_base + usize::from(ci)];
                        }
                    }
                }
            }
        }

        if (sprites_on_line as u16) > self.max_sprites_on_line {
            self.max_sprites_on_line = sprites_on_line as u16;
        }
        self.total_sprites_drawn_frame = self
            .total_sprites_drawn_frame
            .saturating_add(sprites_on_line as u32);

        // ---- Pass 2: Top-Priority Fix Layer (`40 × 32` of `8×8`, visible rows `2..30`) ----
        let fix_row = (usize::from(screen_y) >> 3) + 2; // rows 2..30
        let tile_y = usize::from(screen_y) & 7;
        let use_cart_srom = !self.use_bios_fix && !cart.s_rom.is_empty();
        let srom: &[u8] = if use_cart_srom {
            &cart.s_rom
        } else {
            bios_sfix
        };

        if !srom.is_empty() {
            let srom_len = srom.len();
            let pal_lut = self.active_palette_rgba();
            for col in 0..40usize {
                let entry = self.vram_low[0x7000 + col * 32 + fix_row];
                let tile_idx = usize::from(entry & 0x0FFF);
                let pal_base = usize::from((entry >> 12) & 0x0F) * 16;
                let base_off = (tile_idx * 32) % srom_len;
                if base_off + 32 > srom_len {
                    continue;
                }
                let t = &srom[base_off..base_off + 32];
                // Exact Neo Geo S-ROM 4 column-strip layout:
                // strip 2 (16+y) -> x=0,1; strip 3 (24+y) -> x=2,3;
                // strip 0 (0+y)  -> x=4,5; strip 1 (8+y)  -> x=6,7.
                let b01 = t[16 + tile_y];
                let b23 = t[24 + tile_y];
                let b45 = t[tile_y];
                let b67 = t[8 + tile_y];
                if (b01 | b23 | b45 | b67) == 0 {
                    continue;
                }
                let sx_base = col * 8;
                let pixels = [
                    b01 & 0x0F,
                    b01 >> 4,
                    b23 & 0x0F,
                    b23 >> 4,
                    b45 & 0x0F,
                    b45 >> 4,
                    b67 & 0x0F,
                    b67 >> 4,
                ];
                for (dx, &ci) in pixels.iter().enumerate() {
                    if ci != 0 {
                        line_buf[sx_base + dx] = pal_lut[pal_base + usize::from(ci)];
                    }
                }
            }
        }

        // Flush working scanline into the `320 × 224` RGBA8888 framebuffer.
        let dst_off = usize::from(screen_y) * usize::from(NEOGEO_DISPLAY_WIDTH) * 4;
        let dst_row =
            &mut self.framebuffer[dst_off..dst_off + usize::from(NEOGEO_DISPLAY_WIDTH) * 4];
        for (dst, &px) in dst_row.chunks_exact_mut(4).zip(line_buf.iter()) {
            dst.copy_from_slice(&px.to_le_bytes());
        }
    }

    /// Returns the active palette bank decoded as `4096` `u32` RGBA values (for `DebugInspector`).
    pub fn palette_rgba_u32(&self) -> Vec<u32> {
        self.active_palette_rgba().to_vec()
    }

    /// Helper computing the visible scanline `0..224` from `current_line` (`24..248`).
    #[inline]
    pub const fn visible_y_for_line(line: u16) -> Option<u16> {
        if line >= NEOGEO_ACTIVE_LINE_START
            && line < NEOGEO_ACTIVE_LINE_START + NEOGEO_DISPLAY_HEIGHT
        {
            Some(line - NEOGEO_ACTIVE_LINE_START)
        } else {
            None
        }
    }

    pub fn save_state(&self) -> Lspc2SaveState {
        Lspc2SaveState {
            vram_low: self.vram_low.clone(),
            vram_high: self.vram_high.clone(),
            palette_bank0: self.palette_ram[0].clone(),
            palette_bank1: self.palette_ram[1].clone(),
            palette_bank: self.palette_bank,
            shadow_mode: self.shadow_mode,
            use_bios_fix: self.use_bios_fix,
            vram_addr: self.vram_addr,
            vram_mod: self.vram_mod,
            vram_read_buf: self.vram_read_buf,
            lspc_mode: self.lspc_mode,
            timer_reload: self.timer_reload,
            timer_counter: self.timer_counter,
            timer_stopped: self.timer_stopped,
            irq_pending: self.irq_pending,
            aa_counter: self.aa_counter,
            aa_frame_countdown: self.aa_frame_countdown,
            current_line: self.current_line,
            line_pixel: self.line_pixel,
            sprite_limit: self.sprite_limit,
        }
    }

    pub fn load_state(&mut self, st: &Lspc2SaveState) {
        if st.vram_low.len() == LSPC2_VRAM_LOW_WORDS {
            self.vram_low.copy_from_slice(&st.vram_low);
        }
        if st.vram_high.len() == LSPC2_VRAM_HIGH_WORDS {
            self.vram_high.copy_from_slice(&st.vram_high);
        }
        if st.palette_bank0.len() == LSPC2_PALETTE_ENTRIES {
            self.palette_ram[0].copy_from_slice(&st.palette_bank0);
        }
        if st.palette_bank1.len() == LSPC2_PALETTE_ENTRIES {
            self.palette_ram[1].copy_from_slice(&st.palette_bank1);
        }
        self.palette_bank = st.palette_bank & 1;
        self.shadow_mode = st.shadow_mode;
        self.use_bios_fix = st.use_bios_fix;
        self.vram_addr = st.vram_addr;
        self.vram_mod = st.vram_mod;
        self.vram_read_buf = st.vram_read_buf;
        self.lspc_mode = st.lspc_mode;
        self.timer_reload = st.timer_reload;
        self.timer_counter = st.timer_counter;
        self.timer_stopped = st.timer_stopped;
        self.irq_pending = st.irq_pending & 0x07;
        self.aa_counter = st.aa_counter & 0x07;
        self.aa_frame_countdown = st.aa_frame_countdown;
        self.current_line = st.current_line;
        self.line_pixel = st.line_pixel;
        self.sprite_limit = st.sprite_limit;
        self.rebuild_palette_luts();
    }
}

/// Decodes 4 bitplane bytes (`[bp0, bp1, bp2, bp3]`, bit 0 = leftmost pixel .. bit 7 = rightmost)
/// into 8 4-bit color indices (`0..=15`).
#[inline]
fn decode_bitplane_8px(q: [u8; 4], out: &mut [u8]) {
    let b0 = q[0];
    let b1 = q[1];
    let b2 = q[2];
    let b3 = q[3];
    for (bit, slot) in out.iter_mut().take(8).enumerate() {
        *slot = ((b0 >> bit) & 1)
            | (((b1 >> bit) & 1) << 1)
            | (((b2 >> bit) & 1) << 2)
            | (((b3 >> bit) & 1) << 3);
    }
}
