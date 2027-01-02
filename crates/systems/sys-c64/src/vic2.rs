// SPDX-License-Identifier: MIT
//! Cycle/scanline/badline-accurate MOS 6569 (PAL) / 6567R8 (NTSC) VIC-II video controller:
//! - Exact badline condition (`DEN` latched on `$30`, `raster 0x30..=0xF7`, `(raster & 7) == YSCROLL`),
//!   40-cycle `BA`/`RDY` badline stalls & sprite DMA stalls, internal `VC`/`VCBASE`/`RC` counters,
//!   idle-state ghostbyte fetches (`$3FFF`/`$39FF`), and exact raster-compare IRQs (`$D012` + `$D011` bit 7).
//! - All 5 graphics modes: Standard Text, Multicolor Text, ECM, Hires Bitmap (`320×200`),
//!   Multicolor Bitmap (`160×200`), plus invalid black modes and mid-frame `FLP`/`FLD`/`FLI`/`AFLI`
//!   raster splits.
//! - 8 hardware sprites (`24×21` hires / `12×21` multicolor, X/Y expansion, priority, sprite-sprite
//!   & sprite-background collision latches/IRQs, raster-split multiplexing).
//! - Authentic `vert_border_ff` & `main_border_ff` flip-flops supporting top/bottom and left/right
//!   border opening (`384×272` PAL / `384×242` NTSC when `show_borders = true`, `320×200` when `false`).
//! - Mathematical 16-color PAL (YUV) and NTSC (YIQ) palettes.

use serde::{Deserialize, Serialize};

use crate::profile::{
    C64Region, C64_ACTIVE_HEIGHT, C64_ACTIVE_WIDTH, C64_MAX_HEIGHT, C64_MAX_WIDTH,
    C64_NTSC_BORDERS_HEIGHT, C64_PAL_BORDERS_HEIGHT,
};

/// VIC-II register offsets (`addr & 0x3F`).
pub mod reg {
    pub const S0X: u8 = 0x00;
    pub const S0Y: u8 = 0x01;
    pub const MSBX: u8 = 0x10;
    pub const CTRL1: u8 = 0x11;
    pub const RASTER: u8 = 0x12;
    pub const LPX: u8 = 0x13;
    pub const LPY: u8 = 0x14;
    pub const SPR_EN: u8 = 0x15;
    pub const CTRL2: u8 = 0x16;
    pub const SPR_Y_EXP: u8 = 0x17;
    pub const MEMPTR: u8 = 0x18;
    pub const IRR: u8 = 0x19;
    pub const IMR: u8 = 0x1A;
    pub const SPR_PRI: u8 = 0x1B;
    pub const SPR_MC: u8 = 0x1C;
    pub const SPR_X_EXP: u8 = 0x1D;
    pub const SPR_SPR_COL: u8 = 0x1E;
    pub const SPR_BG_COL: u8 = 0x1F;
    pub const EC: u8 = 0x20;
    pub const B0C: u8 = 0x21;
    pub const B1C: u8 = 0x22;
    pub const B2C: u8 = 0x23;
    pub const B3C: u8 = 0x24;
    pub const MM0: u8 = 0x25;
    pub const MM1: u8 = 0x26;
    pub const S0C: u8 = 0x27;
}

/// VIC-II IRQ flag bits (`$D019` / `$D01A`).
pub mod irq_bits {
    pub const RASTER: u8 = 1 << 0;
    pub const SPR_BG: u8 = 1 << 1;
    pub const SPR_SPR: u8 = 1 << 2;
    pub const LIGHTPEN: u8 = 1 << 3;
}

/// Maximum RGBA8888 framebuffer size (`384 × 272 × 4 = 417,792` bytes).
pub const VIC_FB_PIXELS: usize = (C64_MAX_WIDTH as usize) * (C64_MAX_HEIGHT as usize);

/// Precomputed bitmask of sprites (`0..8`) asserting `BA` low on each scanline cycle.
const fn build_sprite_ba_table<const CPL: usize>() -> [u8; CPL] {
    let mut table = [0u8; CPL];
    let mut cyc = 0usize;
    while cyc < CPL {
        let mut mask = 0u8;
        let mut s = 0usize;
        while s < 8 {
            let start = 55 + s * 2;
            let end = start + 5;
            let c_wrap = if cyc < 15 && start >= 55 {
                cyc + CPL
            } else {
                cyc
            };
            if c_wrap >= start && c_wrap < end {
                mask |= 1u8 << s;
            }
            s += 1;
        }
        table[cyc] = mask;
        cyc += 1;
    }
    table
}

const SPRITE_BA_PAL: [u8; 63] = build_sprite_ba_table::<63>();
const SPRITE_BA_NTSC: [u8; 65] = build_sprite_ba_table::<65>();

/// Mathematical 16-color PAL 6569 RGBA8888 palette (derived from PAL YUV luma/chroma angles).
pub const PALETTE_PAL_RGBA: [[u8; 4]; 16] = [
    [0x00, 0x00, 0x00, 0xFF], // 0: Black
    [0xFF, 0xFF, 0xFF, 0xFF], // 1: White
    [0x81, 0x33, 0x38, 0xFF], // 2: Red
    [0x75, 0xCE, 0xC8, 0xFF], // 3: Cyan
    [0x8E, 0x3C, 0x97, 0xFF], // 4: Purple
    [0x56, 0xAC, 0x4D, 0xFF], // 5: Green
    [0x2E, 0x2C, 0x9B, 0xFF], // 6: Blue
    [0xED, 0xF1, 0x71, 0xFF], // 7: Yellow
    [0x8E, 0x50, 0x29, 0xFF], // 8: Orange
    [0x55, 0x38, 0x00, 0xFF], // 9: Brown
    [0xC4, 0x6C, 0x71, 0xFF], // 10: Light Red
    [0x4A, 0x4A, 0x4A, 0xFF], // 11: Dark Grey
    [0x7B, 0x7B, 0x7B, 0xFF], // 12: Medium Grey
    [0xA9, 0xFF, 0x9F, 0xFF], // 13: Light Green
    [0x70, 0x6D, 0xEB, 0xFF], // 14: Light Blue
    [0xB2, 0xB2, 0xB2, 0xFF], // 15: Light Grey
];

/// Mathematical 16-color NTSC 6567R8 RGBA8888 palette (derived from NTSC YIQ luma/chroma phase).
pub const PALETTE_NTSC_RGBA: [[u8; 4]; 16] = [
    [0x00, 0x00, 0x00, 0xFF], // 0: Black
    [0xFF, 0xFF, 0xFF, 0xFF], // 1: White
    [0x88, 0x39, 0x32, 0xFF], // 2: Red
    [0x67, 0xB6, 0xBD, 0xFF], // 3: Cyan
    [0x8B, 0x3F, 0x96, 0xFF], // 4: Purple
    [0x55, 0xA0, 0x49, 0xFF], // 5: Green
    [0x40, 0x31, 0x8D, 0xFF], // 6: Blue
    [0xBF, 0xCE, 0x72, 0xFF], // 7: Yellow
    [0x8B, 0x54, 0x29, 0xFF], // 8: Orange
    [0x57, 0x42, 0x00, 0xFF], // 9: Brown
    [0xB8, 0x69, 0x62, 0xFF], // 10: Light Red
    [0x50, 0x50, 0x50, 0xFF], // 11: Dark Grey
    [0x78, 0x78, 0x78, 0xFF], // 12: Medium Grey
    [0x94, 0xE0, 0x89, 0xFF], // 13: Light Green
    [0x78, 0x69, 0xC4, 0xFF], // 14: Light Blue
    [0x9F, 0x9F, 0x9F, 0xFF], // 15: Light Grey
];

/// Returns the active 16-color RGBA palette for `region`.
#[inline]
pub const fn palette_for_region(region: C64Region) -> &'static [[u8; 4]; 16] {
    match region {
        C64Region::Pal => &PALETTE_PAL_RGBA,
        C64Region::Ntsc => &PALETTE_NTSC_RGBA,
    }
}

/// Packed `0xRRGGBBAA` palette entries for `DebugInspector`.
pub fn packed_palette_u32(region: C64Region) -> Vec<u32> {
    palette_for_region(region)
        .iter()
        .map(|&[r, g, b, a]| u32::from_be_bytes([r, g, b, a]))
        .collect()
}

/// Serializable hardware state snapshot of [`Vic2`] (excluding the derived RGBA framebuffer).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Vic2State {
    pub region: C64Region,
    pub regs: Vec<u8>,
    pub raster: u16,
    pub cycle: u16,
    pub raster_irq_line: u16,
    pub irq_latch: u8,
    pub irq_enable: u8,
    pub den_latched: bool,
    pub badline: bool,
    pub display_state: bool,
    pub vc: u16,
    pub vcbase: u16,
    pub rc: u8,
    pub main_border_ff: bool,
    pub vert_border_ff: bool,
    pub c_data: Vec<u8>,
    pub c_color: Vec<u8>,
    pub spr_dma: [bool; 8],
    pub spr_display: [bool; 8],
    pub spr_y_exp_ff: [bool; 8],
    pub spr_mc: [u8; 8],
    pub spr_mc_base: [u8; 8],
    pub spr_shift: [u32; 8],
    pub spr_shift_active: [bool; 8],
    pub spr_x_exp_toggle: [bool; 8],
    pub spr_mc_toggle: [bool; 8],
    pub spr_mc_color_latch: [u8; 8],
    pub spr_spr_col: u8,
    pub spr_bg_col: u8,
    pub xscroll_pipe_color: [u8; 8],
    pub xscroll_pipe_fg: [bool; 8],
    pub ba_low: bool,
    pub last_bus_byte: u8,
    pub frame_complete: bool,
}

/// Scanline/badline/cycle-accurate MOS 6569 / 6567R8 VIC-II video controller.
#[derive(Clone, Debug)]
pub struct Vic2 {
    pub region: C64Region,
    /// Raw registers `$D000..=$D02E` (47 registers).
    pub regs: [u8; 47],
    /// Current raster scanline (`0..312` PAL, `0..263` NTSC).
    pub raster: u16,
    /// Current cycle within scanline (`0..63` PAL, `0..65` NTSC).
    pub cycle: u16,
    /// 9-bit raster IRQ compare target (`$D012` + `$D011 bit 7`).
    pub raster_irq_line: u16,
    /// Pending interrupt flags (`$D019` bits `0..3`).
    pub irq_latch: u8,
    /// Interrupt enable mask (`$D01A` bits `0..3`).
    pub irq_enable: u8,
    /// `DEN` latched at raster `$30` (cleared at `$F8`).
    pub den_latched: bool,
    /// True if current scanline satisfies the badline condition.
    pub badline: bool,
    /// True in Display State (character/bitmap fetches), false in Idle State (ghostbyte fetches).
    pub display_state: bool,
    /// 10-bit Video Counter (`0..1023`).
    pub vc: u16,
    /// 10-bit Video Counter Base (`0..1023`).
    pub vcbase: u16,
    /// 3-bit Row Counter (`0..7`).
    pub rc: u8,
    /// Main border flip-flop (`true` = currently outputting border color).
    pub main_border_ff: bool,
    /// Vertical border flip-flop (`true` = outside vertical active window).
    pub vert_border_ff: bool,
    /// 40-column character code / bitmap color line buffer (`c-access`).
    pub c_data: [u8; 40],
    /// 40-column Color RAM line buffer (`c-access`, 4-bit nibbles).
    pub c_color: [u8; 40],

    // 8 Hardware Sprites
    pub spr_dma: [bool; 8],
    pub spr_display: [bool; 8],
    pub spr_y_exp_ff: [bool; 8],
    pub spr_mc: [u8; 8],
    pub spr_mc_base: [u8; 8],
    pub spr_shift: [u32; 8],
    pub spr_shift_active: [bool; 8],
    pub spr_x_exp_toggle: [bool; 8],
    pub spr_mc_toggle: [bool; 8],
    pub spr_mc_color_latch: [u8; 8],
    pub spr_spr_col: u8,
    pub spr_bg_col: u8,

    // 8-pixel XSCROLL pipeline (color index + foreground flag for sprite priority/collision)
    xscroll_pipe_color: [u8; 8],
    xscroll_pipe_fg: [bool; 8],

    /// True when VIC-II holds `BA` low (stalls MOS 6510 read cycles via `RDY`).
    pub ba_low: bool,
    /// Last byte fetched by VIC-II on its data bus (used for open-bus / color RAM upper nibble).
    pub last_bus_byte: u8,
    /// Set to `true` on raster wrap (`lines_per_frame -> 0`), consumed by machine frame loop.
    pub frame_complete: bool,

    /// Internal `384 × 272` color-index framebuffer (`0..=15`) rendered live every cycle.
    /// Converted cleanly to RGBA8888 (cropped or full borders) on frame presentation.
    pub fb_indices: Box<[u8; VIC_FB_PIXELS]>,

    // Derived non-serialized hot-path caches (rebuilt on reset/load_state/set_region/line start)
    spr_dma_mask: u8,
    spr_display_mask: u8,
    spr_shifting_mask: u8,
    /// Bit `col_block` (`0..48`) is set when at least one unactivated displayed sprite starts in
    /// visible cycle `12 + col_block`, enabling an O(1) sprite-overlap skip per cycle.
    spr_start_cycle_bits: u64,
    cur_row_offset: Option<usize>,
}

impl Default for Vic2 {
    fn default() -> Self {
        Self::new(C64Region::Pal)
    }
}

impl Vic2 {
    pub fn new(region: C64Region) -> Self {
        let mut vic = Self {
            region,
            regs: [0u8; 47],
            raster: 0,
            cycle: 0,
            raster_irq_line: 0,
            irq_latch: 0,
            irq_enable: 0,
            den_latched: false,
            badline: false,
            display_state: false,
            vc: 0,
            vcbase: 0,
            rc: 0,
            main_border_ff: true,
            vert_border_ff: true,
            c_data: [0u8; 40],
            c_color: [0u8; 40],
            spr_dma: [false; 8],
            spr_display: [false; 8],
            spr_y_exp_ff: [true; 8],
            spr_mc: [0u8; 8],
            spr_mc_base: [0u8; 8],
            spr_shift: [0u32; 8],
            spr_shift_active: [false; 8],
            spr_x_exp_toggle: [false; 8],
            spr_mc_toggle: [false; 8],
            spr_mc_color_latch: [0u8; 8],
            spr_spr_col: 0,
            spr_bg_col: 0,
            xscroll_pipe_color: [0u8; 8],
            xscroll_pipe_fg: [false; 8],
            ba_low: false,
            last_bus_byte: 0xFF,
            frame_complete: false,
            fb_indices: vec![0u8; VIC_FB_PIXELS]
                .into_boxed_slice()
                .try_into()
                .unwrap(),
            spr_dma_mask: 0,
            spr_display_mask: 0,
            spr_shifting_mask: 0,
            spr_start_cycle_bits: 0,
            cur_row_offset: None,
        };
        vic.reset();
        vic
    }

    #[inline]
    fn rebuild_spr_start_cycle_bits(&mut self) {
        if self.spr_display_mask == 0 {
            self.spr_start_cycle_bits = 0;
            return;
        }
        let cpl_x8 = self.region.cycles_per_line() * 8;
        let wrap_start = cpl_x8 - 8;
        let mut bits = 0u64;
        let mut m = self.spr_display_mask;
        while m != 0 {
            let s = m.trailing_zeros() as usize;
            m &= m - 1;
            if !self.spr_shift_active[s] {
                let sx = self.sprite_x(s);
                if sx >= wrap_start && sx < cpl_x8 {
                    bits |= 1u64 << 0;
                } else if sx < 47 * 8 {
                    let col_block = usize::from(sx >> 3) + 1;
                    bits |= 1u64 << col_block;
                }
            }
        }
        self.spr_start_cycle_bits = bits;
    }

    #[inline]
    fn rebuild_caches(&mut self) {
        let mut dma = 0u8;
        let mut disp = 0u8;
        let mut shifting = 0u8;
        for i in 0..8 {
            if self.spr_dma[i] {
                dma |= 1u8 << i;
            }
            if self.spr_display[i] {
                disp |= 1u8 << i;
                if self.spr_shift_active[i]
                    && (self.spr_shift[i] != 0 || self.spr_mc_color_latch[i] != 0)
                {
                    shifting |= 1u8 << i;
                }
            }
        }
        self.spr_dma_mask = dma;
        self.spr_display_mask = disp;
        self.spr_shifting_mask = shifting;
        self.rebuild_spr_start_cycle_bits();
        self.cur_row_offset = self.visible_fb_y().map(|y| y * usize::from(C64_MAX_WIDTH));
    }

    pub fn reset(&mut self) {
        self.regs.fill(0);
        // Authentic power-on defaults (screen enabled, 25 rows, 40 cols, standard blue/light-blue)
        self.regs[usize::from(reg::CTRL1)] = 0x1B;
        self.regs[usize::from(reg::CTRL2)] = 0x08;
        self.regs[usize::from(reg::MEMPTR)] = 0x14;
        self.regs[usize::from(reg::EC)] = 0x0E;
        self.regs[usize::from(reg::B0C)] = 0x06;
        self.raster = 0;
        self.cycle = 0;
        self.raster_irq_line = 0;
        self.irq_latch = 0;
        self.irq_enable = 0;
        self.den_latched = false;
        self.badline = false;
        self.display_state = false;
        self.vc = 0;
        self.vcbase = 0;
        self.rc = 0;
        self.main_border_ff = true;
        self.vert_border_ff = true;
        self.c_data.fill(0);
        self.c_color.fill(0);
        self.spr_dma = [false; 8];
        self.spr_display = [false; 8];
        self.spr_y_exp_ff = [true; 8];
        self.spr_mc = [0; 8];
        self.spr_mc_base = [0; 8];
        self.spr_shift = [0; 8];
        self.spr_shift_active = [false; 8];
        self.spr_x_exp_toggle = [false; 8];
        self.spr_mc_toggle = [false; 8];
        self.spr_mc_color_latch = [0; 8];
        self.spr_spr_col = 0;
        self.spr_bg_col = 0;
        self.xscroll_pipe_color = [0; 8];
        self.xscroll_pipe_fg = [false; 8];
        self.ba_low = false;
        self.last_bus_byte = 0xFF;
        self.frame_complete = false;
        self.fb_indices.fill(0x0E);
        self.rebuild_caches();
    }

    pub fn set_region(&mut self, region: C64Region) {
        self.region = region;
        self.rebuild_spr_start_cycle_bits();
        self.cur_row_offset = self.visible_fb_y().map(|y| y * usize::from(C64_MAX_WIDTH));
    }

    pub fn save_state(&self) -> Vic2State {
        Vic2State {
            region: self.region,
            regs: self.regs.to_vec(),
            raster: self.raster,
            cycle: self.cycle,
            raster_irq_line: self.raster_irq_line,
            irq_latch: self.irq_latch,
            irq_enable: self.irq_enable,
            den_latched: self.den_latched,
            badline: self.badline,
            display_state: self.display_state,
            vc: self.vc,
            vcbase: self.vcbase,
            rc: self.rc,
            main_border_ff: self.main_border_ff,
            vert_border_ff: self.vert_border_ff,
            c_data: self.c_data.to_vec(),
            c_color: self.c_color.to_vec(),
            spr_dma: self.spr_dma,
            spr_display: self.spr_display,
            spr_y_exp_ff: self.spr_y_exp_ff,
            spr_mc: self.spr_mc,
            spr_mc_base: self.spr_mc_base,
            spr_shift: self.spr_shift,
            spr_shift_active: self.spr_shift_active,
            spr_x_exp_toggle: self.spr_x_exp_toggle,
            spr_mc_toggle: self.spr_mc_toggle,
            spr_mc_color_latch: self.spr_mc_color_latch,
            spr_spr_col: self.spr_spr_col,
            spr_bg_col: self.spr_bg_col,
            xscroll_pipe_color: self.xscroll_pipe_color,
            xscroll_pipe_fg: self.xscroll_pipe_fg,
            ba_low: self.ba_low,
            last_bus_byte: self.last_bus_byte,
            frame_complete: self.frame_complete,
        }
    }

    pub fn load_state(&mut self, s: &Vic2State) {
        self.region = s.region;
        if s.regs.len() == self.regs.len() {
            self.regs.copy_from_slice(&s.regs);
        }
        self.raster = s.raster;
        self.cycle = s.cycle;
        self.raster_irq_line = s.raster_irq_line;
        self.irq_latch = s.irq_latch;
        self.irq_enable = s.irq_enable;
        self.den_latched = s.den_latched;
        self.badline = s.badline;
        self.display_state = s.display_state;
        self.vc = s.vc;
        self.vcbase = s.vcbase;
        self.rc = s.rc;
        self.main_border_ff = s.main_border_ff;
        self.vert_border_ff = s.vert_border_ff;
        if s.c_data.len() == self.c_data.len() {
            self.c_data.copy_from_slice(&s.c_data);
        }
        if s.c_color.len() == self.c_color.len() {
            self.c_color.copy_from_slice(&s.c_color);
        }
        self.spr_dma = s.spr_dma;
        self.spr_display = s.spr_display;
        self.spr_y_exp_ff = s.spr_y_exp_ff;
        self.spr_mc = s.spr_mc;
        self.spr_mc_base = s.spr_mc_base;
        self.spr_shift = s.spr_shift;
        self.spr_shift_active = s.spr_shift_active;
        self.spr_x_exp_toggle = s.spr_x_exp_toggle;
        self.spr_mc_toggle = s.spr_mc_toggle;
        self.spr_mc_color_latch = s.spr_mc_color_latch;
        self.spr_spr_col = s.spr_spr_col;
        self.spr_bg_col = s.spr_bg_col;
        self.xscroll_pipe_color = s.xscroll_pipe_color;
        self.xscroll_pipe_fg = s.xscroll_pipe_fg;
        self.ba_low = s.ba_low;
        self.last_bus_byte = s.last_bus_byte;
        self.frame_complete = s.frame_complete;
        self.rebuild_caches();
    }

    /// True if VIC-II is asserting IRQ to MOS 6510.
    #[inline]
    pub const fn irq_out(&self) -> bool {
        (self.irq_latch & self.irq_enable & 0x0F) != 0
    }

    /// Video Matrix (Screen RAM) offset inside the 16 KiB VIC bank (`0x0000..=0x3C00`).
    #[inline]
    pub const fn video_matrix_offset(&self) -> u16 {
        ((self.regs[reg::MEMPTR as usize] as u16 & 0xF0) << 6) & 0x3C00
    }

    /// Character Generator offset inside the 16 KiB VIC bank (`0x0000..=0x3800`).
    #[inline]
    pub const fn char_base_offset(&self) -> u16 {
        ((self.regs[reg::MEMPTR as usize] as u16 & 0x0E) << 10) & 0x3800
    }

    /// Bitmap offset inside the 16 KiB VIC bank (`0x0000` or `0x2000`).
    #[inline]
    pub const fn bitmap_base_offset(&self) -> u16 {
        ((self.regs[reg::MEMPTR as usize] as u16 & 0x08) << 10) & 0x2000
    }

    #[inline]
    const fn ctrl1(&self) -> u8 {
        self.regs[reg::CTRL1 as usize]
    }

    #[inline]
    const fn ctrl2(&self) -> u8 {
        self.regs[reg::CTRL2 as usize]
    }

    #[inline]
    const fn rsel(&self) -> bool {
        (self.ctrl1() & 0x08) != 0
    }

    #[inline]
    const fn csel(&self) -> bool {
        (self.ctrl2() & 0x08) != 0
    }

    #[inline]
    const fn den(&self) -> bool {
        (self.ctrl1() & 0x10) != 0
    }

    #[inline]
    const fn yscroll(&self) -> u16 {
        (self.ctrl1() & 0x07) as u16
    }

    #[inline]
    const fn xscroll(&self) -> usize {
        (self.ctrl2() & 0x07) as usize
    }

    #[inline]
    const fn top_border_line(&self) -> u16 {
        if self.rsel() {
            51
        } else {
            55
        }
    }

    #[inline]
    const fn bottom_border_line(&self) -> u16 {
        if self.rsel() {
            251
        } else {
            247
        }
    }

    #[inline]
    const fn sprite_x(&self, idx: usize) -> u16 {
        let lo = self.regs[idx * 2] as u16;
        let hi = ((self.regs[reg::MSBX as usize] >> idx) & 1) as u16;
        (hi << 8) | lo
    }

    #[inline]
    const fn sprite_y(&self, idx: usize) -> u8 {
        self.regs[idx * 2 + 1]
    }

    #[inline]
    fn check_raster_irq(&mut self, prev_match: bool) {
        let now_match = self.raster == self.raster_irq_line;
        if now_match && !prev_match {
            self.irq_latch |= irq_bits::RASTER;
        }
    }

    #[inline]
    fn evaluate_badline(&mut self) {
        if self.raster == 0x30 && self.den() {
            self.den_latched = true;
        }
        let is_bad = self.den_latched
            && self.raster >= 0x30
            && self.raster <= 0xF7
            && (self.raster & 7) == self.yscroll();
        if is_bad && !self.badline {
            self.badline = true;
            // Mid-line YSCROLL write triggering badline (FLI/line-crunch) enters display state!
            if self.cycle >= 14 && self.cycle <= 54 {
                self.display_state = true;
            }
        } else if !is_bad && self.cycle < 15 {
            self.badline = false;
        }
    }

    /// Side-effect-free register peek (`addr & 0x3F`).
    pub fn peek(&self, addr: u8) -> u8 {
        let r = addr & 0x3F;
        match r {
            0x00..=0x10 => self.regs[usize::from(r)],
            reg::CTRL1 => {
                (self.regs[usize::from(reg::CTRL1)] & 0x7F) | (((self.raster >> 8) as u8) << 7)
            }
            reg::RASTER => (self.raster & 0xFF) as u8,
            reg::LPX | reg::LPY | reg::SPR_EN => self.regs[usize::from(r)],
            reg::CTRL2 => self.regs[usize::from(reg::CTRL2)] | 0xC0,
            reg::SPR_Y_EXP => self.regs[usize::from(reg::SPR_Y_EXP)],
            reg::MEMPTR => self.regs[usize::from(reg::MEMPTR)] | 0x01,
            reg::IRR => (self.irq_latch & 0x0F) | 0x70 | if self.irq_out() { 0x80 } else { 0x00 },
            reg::IMR => (self.irq_enable & 0x0F) | 0xF0,
            reg::SPR_PRI | reg::SPR_MC | reg::SPR_X_EXP => self.regs[usize::from(r)],
            reg::SPR_SPR_COL => self.spr_spr_col,
            reg::SPR_BG_COL => self.spr_bg_col,
            reg::EC..=0x2E => (self.regs[usize::from(r)] & 0x0F) | 0xF0,
            _ => 0xFF,
        }
    }

    /// CPU read of a VIC-II register (`addr & 0x3F`); clears `$D01E`/`$D01F` collision latches.
    pub fn read(&mut self, addr: u8) -> u8 {
        let r = addr & 0x3F;
        match r {
            reg::SPR_SPR_COL => {
                let v = self.spr_spr_col;
                self.spr_spr_col = 0;
                v
            }
            reg::SPR_BG_COL => {
                let v = self.spr_bg_col;
                self.spr_bg_col = 0;
                v
            }
            _ => self.peek(r),
        }
    }

    /// CPU write to a VIC-II register (`addr & 0x3F`).
    pub fn write(&mut self, addr: u8, val: u8) {
        let r = addr & 0x3F;
        match r {
            reg::CTRL1 => {
                let prev_match = self.raster == self.raster_irq_line;
                self.regs[usize::from(reg::CTRL1)] = val;
                self.raster_irq_line =
                    (self.raster_irq_line & 0x00FF) | (u16::from((val >> 7) & 1) << 8);
                self.check_raster_irq(prev_match);
                // Re-evaluate vertical border and badline immediately (supports FLP/FLD/FLI & border open!)
                if self.raster == self.top_border_line() && self.den() {
                    self.vert_border_ff = false;
                }
                self.evaluate_badline();
            }
            reg::RASTER => {
                let prev_match = self.raster == self.raster_irq_line;
                self.raster_irq_line = (self.raster_irq_line & 0x0100) | u16::from(val);
                self.regs[usize::from(reg::RASTER)] = val;
                self.check_raster_irq(prev_match);
            }
            reg::SPR_Y_EXP => {
                let old = self.regs[usize::from(reg::SPR_Y_EXP)];
                self.regs[usize::from(reg::SPR_Y_EXP)] = val;
                // Clearing Y-expansion bit sets expansion flip-flop to true (supports sprite crunching!)
                for i in 0..8 {
                    let bit = 1u8 << i;
                    if (old & bit) != 0 && (val & bit) == 0 {
                        self.spr_y_exp_ff[i] = true;
                    }
                }
            }
            reg::IRR => {
                self.irq_latch &= !(val & 0x0F);
            }
            reg::IMR => {
                self.irq_enable = val & 0x0F;
                self.regs[usize::from(reg::IMR)] = self.irq_enable;
            }
            reg::SPR_SPR_COL | reg::SPR_BG_COL | reg::LPX | reg::LPY => {
                // Read-only hardware latches
            }
            0x00..=0x2E => {
                self.regs[usize::from(r)] = val;
                if r <= reg::MSBX && self.spr_display_mask != 0 && (r == reg::MSBX || (r & 1) == 0)
                {
                    self.rebuild_spr_start_cycle_bits();
                }
            }
            _ => {}
        }
    }

    /// Maps current raster line to framebuffer Y row (`0..272` PAL / `0..242` NTSC), or `None` if VBlank.
    #[inline]
    fn visible_fb_y(&self) -> Option<usize> {
        match self.region {
            C64Region::Pal => {
                // Visible PAL lines 15..=286 -> 272 rows (active 51..=250 -> rows 36..236)
                if (15..=286).contains(&self.raster) {
                    Some((self.raster - 15) as usize)
                } else {
                    None
                }
            }
            C64Region::Ntsc => {
                // Visible NTSC lines 28..=262 (235 lines) + 0..=6 (7 lines) = 242 rows
                // Active 51..=250 -> rows 23..223
                if self.raster >= 28 {
                    Some((self.raster - 28) as usize)
                } else if self.raster <= 6 {
                    Some((263 - 28 + self.raster) as usize)
                } else {
                    None
                }
            }
        }
    }

    /// Handles scanline start (`cyc == 0`), outlined to keep `step_cycle` compact.
    #[inline(never)]
    fn handle_line_start(&mut self) {
        if self.raster == 0 {
            self.vcbase = 0;
            self.den_latched = false;
        }
        if self.raster == 0xF8 {
            self.den_latched = false;
        }
        self.badline = false;
        self.evaluate_badline();
        // Reset horizontal pixel XSCROLL pipeline & sprite shifters at line start
        let bg0 = self.regs[usize::from(reg::B0C)] & 0x0F;
        self.xscroll_pipe_color = [bg0; 8];
        self.xscroll_pipe_fg = [false; 8];
        self.spr_shift_active = [false; 8];
        self.spr_x_exp_toggle = [false; 8];
        self.spr_mc_toggle = [false; 8];
        self.spr_mc_color_latch = [0; 8];
        self.spr_shifting_mask = 0;
        self.rebuild_spr_start_cycle_bits();
        self.cur_row_offset = self.visible_fb_y().map(|y| y * usize::from(C64_MAX_WIDTH));

        // Check raster IRQ at cycle 0 of each scanline
        if self.raster == self.raster_irq_line {
            self.irq_latch |= irq_bits::RASTER;
        }

        // Top/bottom vertical border flip-flop updates at start of line
        if self.raster == self.top_border_line() && self.den() {
            self.vert_border_ff = false;
        }
        if self.raster == self.bottom_border_line() {
            self.vert_border_ff = true;
        }
    }

    /// Handles sprite Y-expansion & DMA trigger checks at cycle 55.
    #[inline(never)]
    fn handle_cycle_55(&mut self) {
        let y_exp = self.regs[usize::from(reg::SPR_Y_EXP)];
        if self.spr_dma_mask != 0 && y_exp != 0 {
            let mut m = self.spr_dma_mask & y_exp;
            while m != 0 {
                let i = m.trailing_zeros() as usize;
                m &= m - 1;
                self.spr_y_exp_ff[i] = !self.spr_y_exp_ff[i];
            }
        }
        let en = self.regs[usize::from(reg::SPR_EN)];
        let candidates = en & !self.spr_dma_mask;
        if candidates != 0 {
            let r_lo = (self.raster & 0xFF) as u8;
            let mut m = candidates;
            while m != 0 {
                let i = m.trailing_zeros() as usize;
                m &= m - 1;
                if self.sprite_y(i) == r_lo {
                    self.spr_dma[i] = true;
                    self.spr_dma_mask |= 1u8 << i;
                    self.spr_mc_base[i] = 0;
                    self.spr_y_exp_ff[i] = (y_exp & (1u8 << i)) == 0;
                }
            }
        }
    }

    /// Handles row counter advance & sprite DMA pointer/data fetches at cycle 58.
    #[inline]
    fn handle_cycle_58<F>(&mut self, vic_read: &mut F)
    where
        F: FnMut(u16) -> u8,
    {
        // Advance display/row counters
        if self.rc == 7 {
            self.display_state = false;
            self.vcbase = self.vc;
        }
        if self.display_state || self.badline {
            self.rc = (self.rc + 1) & 7;
        }

        // Fast path when zero sprites have DMA active
        if self.spr_dma_mask == 0 {
            self.spr_mc = self.spr_mc_base;
            if self.spr_display_mask != 0 {
                self.spr_display = [false; 8];
                self.spr_display_mask = 0;
                self.spr_shifting_mask = 0;
                self.spr_start_cycle_bits = 0;
            }
            self.spr_shift = [0; 8];
            return;
        }

        // Sprite display activation & MC counter load for next scanline
        let en = self.regs[usize::from(reg::SPR_EN)];
        let r_lo = (self.raster & 0xFF) as u8;
        let mut disp_mask = 0u8;
        for i in 0..8 {
            self.spr_mc[i] = self.spr_mc_base[i];
            if self.spr_dma[i] {
                if (en & (1u8 << i)) != 0 && self.sprite_y(i) == r_lo {
                    self.spr_display[i] = true;
                }
                if self.spr_display[i] {
                    disp_mask |= 1u8 << i;
                }
            } else {
                self.spr_display[i] = false;
            }
        }
        self.spr_display_mask = disp_mask;

        // Fetch 24-bit shift data for every DMA-active sprite from current video matrix pointer
        let ptr_base = self.video_matrix_offset().wrapping_add(0x03F8) & 0x3FFF;
        for i in 0..8 {
            if self.spr_dma[i] {
                let ptr = vic_read((ptr_base + i as u16) & 0x3FFF);
                let base = u16::from(ptr) << 6;
                let mc = u16::from(self.spr_mc[i]);
                let b0 = vic_read((base + mc) & 0x3FFF);
                let b1 = vic_read((base + ((mc + 1) & 63)) & 0x3FFF);
                let b2 = vic_read((base + ((mc + 2) & 63)) & 0x3FFF);
                self.spr_shift[i] = (u32::from(b0) << 16) | (u32::from(b1) << 8) | u32::from(b2);
                self.last_bus_byte = b2;
                if self.spr_y_exp_ff[i] {
                    self.spr_mc_base[i] = self.spr_mc_base[i].wrapping_add(3);
                    if self.spr_mc_base[i] >= 63 {
                        self.spr_dma[i] = false;
                        self.spr_dma_mask &= !(1u8 << i);
                    }
                }
            } else {
                self.spr_shift[i] = 0;
            }
        }

        // Refresh active shifting & start-cycle caches for cycles 58..=59 on the current scanline
        let mut shifting = 0u8;
        let mut m = self.spr_display_mask;
        while m != 0 {
            let i = m.trailing_zeros() as usize;
            m &= m - 1;
            if self.spr_shift_active[i]
                && (self.spr_shift[i] != 0 || self.spr_mc_color_latch[i] != 0)
            {
                shifting |= 1u8 << i;
            }
        }
        self.spr_shifting_mask = shifting;
        self.rebuild_spr_start_cycle_bits();
    }

    /// Computes exact 8-pixel output through the XSCROLL delay pipeline and updates the
    /// pipeline state in O(1) without per-pixel `copy_within`.
    #[inline]
    fn shift_xscroll_8px(
        &mut self,
        raw_colors: [u8; 8],
        raw_fg: [bool; 8],
        xscroll: usize,
    ) -> ([u8; 8], [bool; 8]) {
        let (out_c, out_fg) = if xscroll == 0 {
            (raw_colors, raw_fg)
        } else {
            let d = 8 - xscroll; // 1..=7
            let mut oc = [0u8; 8];
            let mut ofg = [false; 8];
            for sub in 0..=d {
                oc[sub] = self.xscroll_pipe_color[d - sub];
                ofg[sub] = self.xscroll_pipe_fg[d - sub];
            }
            for sub in (d + 1)..8 {
                oc[sub] = raw_colors[sub - (d + 1)];
                ofg[sub] = raw_fg[sub - (d + 1)];
            }
            (oc, ofg)
        };
        self.xscroll_pipe_color = [
            raw_colors[7],
            raw_colors[6],
            raw_colors[5],
            raw_colors[4],
            raw_colors[3],
            raw_colors[2],
            raw_colors[1],
            raw_colors[0],
        ];
        self.xscroll_pipe_fg = [
            raw_fg[7], raw_fg[6], raw_fg[5], raw_fg[4], raw_fg[3], raw_fg[2], raw_fg[1], raw_fg[0],
        ];
        (out_c, out_fg)
    }

    /// Slow-path 8-pixel renderer for cycles containing active sprites or horizontal border edges.
    ///
    /// Sprite loops are inverted (outer loop per active sprite in priority order 0..7, inner loop
    /// keeping `shift` and toggles register-resident) while border-edge and collision updates run
    /// in exact left-to-right sub-pixel order `0..8`.
    #[inline(never)]
    fn render_8px_with_sprites_or_border(
        &mut self,
        bg_colors: [u8; 8],
        bg_fgs: [bool; 8],
        base_fb_x: usize,
        start_spr_x: u16,
        cycle_spr_mask: u8,
        has_border_edge: bool,
    ) {
        let border_col = self.regs[usize::from(reg::EC)] & 0x0F;
        let row_offset = self.cur_row_offset;

        // Fast border-edge-only path (no sprites active in this 8-pixel cycle)
        if cycle_spr_mask == 0 {
            let left_x: i32 = if self.csel() { 24 } else { 31 };
            let right_x: i32 = if self.csel() { 344 } else { 335 };
            let mut out_px = [0u8; 8];
            for sub in 0..8usize {
                let vic_x: i32 = ((base_fb_x + sub) as i32) - 8;
                if vic_x == right_x {
                    self.main_border_ff = true;
                }
                if vic_x == left_x {
                    if self.raster == self.bottom_border_line() {
                        self.vert_border_ff = true;
                    }
                    if self.raster == self.top_border_line() && self.den() {
                        self.vert_border_ff = false;
                    }
                    if !self.vert_border_ff {
                        self.main_border_ff = false;
                    }
                }
                out_px[sub] = if self.main_border_ff {
                    border_col
                } else {
                    bg_colors[sub]
                };
            }
            if let Some(off) = row_offset {
                self.fb_indices[off + base_fb_x..off + base_fb_x + 8].copy_from_slice(&out_px);
            }
            return;
        }

        // Evaluate active sprites outer-looped by sprite index (ascending priority 0..7)
        let spr_pri = self.regs[usize::from(reg::SPR_PRI)];
        let spr_mc = self.regs[usize::from(reg::SPR_MC)];
        let spr_x_exp = self.regs[usize::from(reg::SPR_X_EXP)];
        let mm0 = self.regs[usize::from(reg::MM0)] & 0x0F;
        let mm1 = self.regs[usize::from(reg::MM1)] & 0x0F;

        let mut px_col_mask = [0u8; 8];
        let mut px_win_color = [0u8; 8];
        let mut px_win_behind = [false; 8];

        let mut mask = cycle_spr_mask;
        while mask != 0 {
            let s = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            let bit_mask = 1u8 << s;
            let is_mc = (spr_mc & bit_mask) != 0;
            let is_x_exp = (spr_x_exp & bit_mask) != 0;
            let behind_fg = (spr_pri & bit_mask) != 0;
            let s_col = self.regs[usize::from(reg::S0C) + s] & 0x0F;

            let start_sub = if self.spr_shift_active[s] {
                0usize
            } else {
                let delta = self.sprite_x(s).wrapping_sub(start_spr_x) as usize;
                self.spr_shift_active[s] = true;
                self.spr_x_exp_toggle[s] = false;
                self.spr_mc_toggle[s] = false;
                self.spr_mc_color_latch[s] = 0;
                delta
            };

            let mut shift = self.spr_shift[s];
            if !is_mc && !is_x_exp {
                // Common fast case: hires non-expanded sprite
                for sub in start_sub..8 {
                    let bit_set = (shift & 0x0080_0000) != 0;
                    shift <<= 1;
                    if bit_set {
                        if px_col_mask[sub] == 0 {
                            px_win_color[sub] = s_col;
                            px_win_behind[sub] = behind_fg;
                        }
                        px_col_mask[sub] |= bit_mask;
                    }
                }
            } else if !is_mc {
                // Hires X-expanded sprite
                let mut x_tog = self.spr_x_exp_toggle[s];
                for sub in start_sub..8 {
                    let bit_set = (shift & 0x0080_0000) != 0;
                    x_tog = !x_tog;
                    if !x_tog {
                        shift <<= 1;
                    }
                    if bit_set {
                        if px_col_mask[sub] == 0 {
                            px_win_color[sub] = s_col;
                            px_win_behind[sub] = behind_fg;
                        }
                        px_col_mask[sub] |= bit_mask;
                    }
                }
                self.spr_x_exp_toggle[s] = x_tog;
            } else {
                // Multicolor sprite (normal or X-expanded)
                let mut x_tog = self.spr_x_exp_toggle[s];
                let mut mc_tog = self.spr_mc_toggle[s];
                let mut mc_latch = self.spr_mc_color_latch[s];
                for sub in start_sub..8 {
                    if !x_tog && !mc_tog {
                        mc_latch = ((shift >> 22) & 0x03) as u8;
                    }
                    let pair = mc_latch;
                    let advance_bit = if is_x_exp {
                        x_tog = !x_tog;
                        !x_tog
                    } else {
                        true
                    };
                    if advance_bit {
                        mc_tog = !mc_tog;
                        if !mc_tog {
                            shift <<= 2;
                        }
                    }
                    let scol = match pair {
                        0 => continue,
                        1 => mm0,
                        2 => s_col,
                        _ => mm1,
                    };
                    if px_col_mask[sub] == 0 {
                        px_win_color[sub] = scol;
                        px_win_behind[sub] = behind_fg;
                    }
                    px_col_mask[sub] |= bit_mask;
                }
                self.spr_x_exp_toggle[s] = x_tog;
                self.spr_mc_toggle[s] = mc_tog;
                self.spr_mc_color_latch[s] = mc_latch;
            }
            self.spr_shift[s] = shift;
            if shift != 0 || self.spr_mc_color_latch[s] != 0 {
                self.spr_shifting_mask |= bit_mask;
            } else {
                self.spr_shifting_mask &= !bit_mask;
            }
        }

        // Composite & evaluate collisions in exact sub-pixel order 0..8
        let left_x: i32 = if self.csel() { 24 } else { 31 };
        let right_x: i32 = if self.csel() { 344 } else { 335 };
        let mut out_px = [0u8; 8];

        for sub in 0..8usize {
            if has_border_edge {
                let vic_x: i32 = ((base_fb_x + sub) as i32) - 8;
                if vic_x == right_x {
                    self.main_border_ff = true;
                }
                if vic_x == left_x {
                    if self.raster == self.bottom_border_line() {
                        self.vert_border_ff = true;
                    }
                    if self.raster == self.top_border_line() && self.den() {
                        self.vert_border_ff = false;
                    }
                    if !self.vert_border_ff {
                        self.main_border_ff = false;
                    }
                }
            }

            let spr_collision_mask = px_col_mask[sub];
            let bg_col = bg_colors[sub];
            let bg_is_fg = bg_fgs[sub];

            if spr_collision_mask != 0 {
                if (spr_collision_mask & (spr_collision_mask - 1)) != 0 {
                    let was_zero = self.spr_spr_col == 0;
                    self.spr_spr_col |= spr_collision_mask;
                    if was_zero {
                        self.irq_latch |= irq_bits::SPR_SPR;
                    }
                }
                if bg_is_fg && !self.main_border_ff {
                    let was_zero = self.spr_bg_col == 0;
                    self.spr_bg_col |= spr_collision_mask;
                    if was_zero {
                        self.irq_latch |= irq_bits::SPR_BG;
                    }
                }
            }

            out_px[sub] = if self.main_border_ff {
                border_col
            } else if spr_collision_mask != 0 {
                if px_win_behind[sub] && bg_is_fg {
                    bg_col
                } else {
                    px_win_color[sub]
                }
            } else {
                bg_col
            };
        }

        if let Some(off) = row_offset {
            self.fb_indices[off + base_fb_x..off + base_fb_x + 8].copy_from_slice(&out_px);
        }
    }

    /// Advance the VIC-II by **one exact Φ2 clock cycle** (8 pixels), using static-dispatch
    /// closure `vic_read(addr14)` for VIC-II's 14-bit bank address space and `color_ram` (`1 KiB`).
    #[inline]
    pub fn step_cycle<F>(&mut self, mut vic_read: F, color_ram: &[u8; 1024])
    where
        F: FnMut(u16) -> u8,
    {
        let cycles_per_line = self.region.cycles_per_line();
        let lines_per_frame = self.region.lines_per_frame();
        let cyc = self.cycle;

        // 1. Key line milestones (cycle 0 / 14 / 55 / 58)
        match cyc {
            0 => self.handle_line_start(),
            14 => {
                self.vc = self.vcbase;
                if self.badline {
                    self.rc = 0;
                    self.display_state = true;
                }
            }
            55 => self.handle_cycle_55(),
            58 => self.handle_cycle_58(&mut vic_read),
            _ => {}
        }

        // 2. c-access (cycles 15..=54): fetch 40-col video matrix + color RAM on badline
        if self.badline && (15..=54).contains(&cyc) {
            let col = usize::from(cyc - 15);
            let vm_addr = self.video_matrix_offset().wrapping_add(self.vc & 0x03FF) & 0x3FFF;
            let ch = vic_read(vm_addr);
            let cr = color_ram[usize::from(self.vc & 0x03FF)] & 0x0F;
            self.c_data[col] = ch;
            self.c_color[col] = cr;
            self.last_bus_byte = ch;
        }

        // 3. Compute BA / RDY bus-stall line for MOS 6510 in O(1)
        let badline_ba = self.badline && (12..=54).contains(&cyc);
        let sprite_ba = if self.spr_dma_mask == 0 {
            false
        } else {
            let mask = match self.region {
                C64Region::Pal => SPRITE_BA_PAL[usize::from(cyc)],
                C64Region::Ntsc => SPRITE_BA_NTSC[usize::from(cyc)],
            };
            (self.spr_dma_mask & mask) != 0
        };
        self.ba_low = badline_ba || sprite_ba;

        // 4. Visible 8-pixel rendering across cycles 12..=59 (`384` px = 48 cycles × 8 px)
        if (12..=59).contains(&cyc) {
            let col_block = usize::from(cyc - 12);
            let base_fb_x = col_block * 8;
            let is_active_g = (16..=55).contains(&cyc);
            let has_border_edge = cyc == 16 || cyc == 54 || cyc == 56;

            // O(1) sprite-overlap check using precomputed line start-cycle bits + active shifting mask
            let start_spr_x = if cyc == 12 {
                cycles_per_line * 8 - 8
            } else {
                (cyc - 13) * 8
            };
            let mut cycle_spr_mask = self.spr_shifting_mask;
            if (self.spr_start_cycle_bits & (1u64 << col_block)) != 0 {
                let mut m = self.spr_display_mask & !cycle_spr_mask;
                while m != 0 {
                    let s = m.trailing_zeros() as usize;
                    m &= m - 1;
                    if !self.spr_shift_active[s] && self.sprite_x(s).wrapping_sub(start_spr_x) < 8 {
                        cycle_spr_mask |= 1u8 << s;
                    }
                }
            }

            // Ultra-fast border path: outside 40-col g-access with solid border & zero sprites
            if !is_active_g && self.main_border_ff && !has_border_edge && cycle_spr_mask == 0 {
                let ghost_addr = if (self.ctrl1() & 0x40) != 0 {
                    0x39FF
                } else {
                    0x3FFF
                };
                self.last_bus_byte = vic_read(ghost_addr);
                if let Some(off) = self.cur_row_offset {
                    let border_col = self.regs[usize::from(reg::EC)] & 0x0F;
                    self.fb_indices[off + base_fb_x..off + base_fb_x + 8].fill(border_col);
                }
            } else {
                let (raw_colors, raw_fg) = if is_active_g {
                    let col = usize::from(cyc - 16);
                    self.fetch_and_decode_8px(col, &mut vic_read)
                } else {
                    let ghost_addr = if (self.ctrl1() & 0x40) != 0 {
                        0x39FF
                    } else {
                        0x3FFF
                    };
                    let ghost = vic_read(ghost_addr);
                    self.last_bus_byte = ghost;
                    let bg0 = self.regs[usize::from(reg::B0C)] & 0x0F;
                    let mut cols = [bg0; 8];
                    let mut fgs = [false; 8];
                    if ghost != 0 {
                        for bit in 0..8 {
                            let set = (ghost & (0x80 >> bit)) != 0;
                            cols[bit] = if set { 0 } else { bg0 };
                            fgs[bit] = set;
                        }
                    }
                    (cols, fgs)
                };

                if cycle_spr_mask == 0 && !has_border_edge {
                    if is_active_g {
                        if self.main_border_ff {
                            // Pure border: only update xscroll pipe state (reversed raw) & fill border
                            self.xscroll_pipe_color = [
                                raw_colors[7],
                                raw_colors[6],
                                raw_colors[5],
                                raw_colors[4],
                                raw_colors[3],
                                raw_colors[2],
                                raw_colors[1],
                                raw_colors[0],
                            ];
                            self.xscroll_pipe_fg = [
                                raw_fg[7], raw_fg[6], raw_fg[5], raw_fg[4], raw_fg[3], raw_fg[2],
                                raw_fg[1], raw_fg[0],
                            ];
                            if let Some(off) = self.cur_row_offset {
                                let border_col = self.regs[usize::from(reg::EC)] & 0x0F;
                                self.fb_indices[off + base_fb_x..off + base_fb_x + 8]
                                    .fill(border_col);
                            }
                        } else {
                            let xscroll = self.xscroll();
                            let (bg_colors, _) =
                                self.shift_xscroll_8px(raw_colors, raw_fg, xscroll);
                            if let Some(off) = self.cur_row_offset {
                                self.fb_indices[off + base_fb_x..off + base_fb_x + 8]
                                    .copy_from_slice(&bg_colors);
                            }
                        }
                    } else if let Some(off) = self.cur_row_offset {
                        if self.main_border_ff {
                            let border_col = self.regs[usize::from(reg::EC)] & 0x0F;
                            self.fb_indices[off + base_fb_x..off + base_fb_x + 8].fill(border_col);
                        } else {
                            self.fb_indices[off + base_fb_x..off + base_fb_x + 8]
                                .copy_from_slice(&raw_colors);
                        }
                    }
                } else {
                    let (bg_colors, bg_fgs) = if is_active_g {
                        let xscroll = self.xscroll();
                        self.shift_xscroll_8px(raw_colors, raw_fg, xscroll)
                    } else {
                        (raw_colors, raw_fg)
                    };
                    self.render_8px_with_sprites_or_border(
                        bg_colors,
                        bg_fgs,
                        base_fb_x,
                        start_spr_x,
                        cycle_spr_mask,
                        has_border_edge,
                    );
                }
            }
        }

        // 5. Advance cycle / scanline counters
        self.cycle += 1;
        if self.cycle >= cycles_per_line {
            self.cycle = 0;
            self.raster += 1;
            if self.raster >= lines_per_frame {
                self.raster = 0;
                self.frame_complete = true;
            }
        }
    }

    /// Performs one `g-access` and decodes 8 pixels `(color_indices, is_foreground)` for all 5 VIC-II modes.
    #[inline]
    fn fetch_and_decode_8px<F>(&mut self, col: usize, vic_read: &mut F) -> ([u8; 8], [bool; 8])
    where
        F: FnMut(u16) -> u8,
    {
        let ecm = (self.ctrl1() & 0x40) != 0;
        let bmm = (self.ctrl1() & 0x20) != 0;
        let mcm = (self.ctrl2() & 0x10) != 0;
        let bg0 = self.regs[usize::from(reg::B0C)] & 0x0F;

        if !self.display_state {
            // Idle state: fetch ghostbyte from `$3FFF` (or `$39FF` if ECM)
            let ghost_addr = if ecm { 0x39FF } else { 0x3FFF };
            let ghost = vic_read(ghost_addr);
            self.last_bus_byte = ghost;
            if ghost == 0 {
                return ([bg0; 8], [false; 8]);
            }
            if ghost == 0xFF && !(mcm && bmm) {
                return ([0; 8], [true; 8]);
            }
            let mut cols = [bg0; 8];
            let mut fgs = [false; 8];
            if mcm && bmm {
                // Idle multicolor bitmap uses 2-bit pairs (all color nibbles 0)
                for p in 0..4 {
                    let pair = (ghost >> (6 - p * 2)) & 0x03;
                    let c = if pair == 0 { bg0 } else { 0 };
                    let fg = pair >= 2;
                    cols[p * 2] = c;
                    cols[p * 2 + 1] = c;
                    fgs[p * 2] = fg;
                    fgs[p * 2 + 1] = fg;
                }
            } else {
                for bit in 0..8 {
                    let set = (ghost & (0x80 >> bit)) != 0;
                    cols[bit] = if set { 0 } else { bg0 };
                    fgs[bit] = set;
                }
            }
            return (cols, fgs);
        }

        let ch = self.c_data[col];
        let cr = self.c_color[col] & 0x0F;
        let rc = u16::from(self.rc & 7);

        let g_addr = if bmm {
            let mut addr = self.bitmap_base_offset() | ((self.vc & 0x03FF) << 3) | rc;
            if ecm {
                addr &= 0x39FF;
            }
            addr
        } else {
            let ch_idx = if ecm {
                u16::from(ch & 0x3F)
            } else {
                u16::from(ch)
            };
            (self.char_base_offset() | (ch_idx << 3) | rc) & 0x3FFF
        };
        let g_byte = vic_read(g_addr);
        self.last_bus_byte = g_byte;
        self.vc = (self.vc + 1) & 0x03FF;

        let mut cols = [0u8; 8];
        let mut fgs = [false; 8];

        match (ecm, bmm, mcm) {
            // Mode 0: Standard Text
            (false, false, false) => {
                if g_byte == 0 {
                    return ([bg0; 8], [false; 8]);
                }
                if g_byte == 0xFF {
                    return ([cr; 8], [true; 8]);
                }
                cols = [
                    if (g_byte & 0x80) != 0 { cr } else { bg0 },
                    if (g_byte & 0x40) != 0 { cr } else { bg0 },
                    if (g_byte & 0x20) != 0 { cr } else { bg0 },
                    if (g_byte & 0x10) != 0 { cr } else { bg0 },
                    if (g_byte & 0x08) != 0 { cr } else { bg0 },
                    if (g_byte & 0x04) != 0 { cr } else { bg0 },
                    if (g_byte & 0x02) != 0 { cr } else { bg0 },
                    if (g_byte & 0x01) != 0 { cr } else { bg0 },
                ];
                fgs = [
                    (g_byte & 0x80) != 0,
                    (g_byte & 0x40) != 0,
                    (g_byte & 0x20) != 0,
                    (g_byte & 0x10) != 0,
                    (g_byte & 0x08) != 0,
                    (g_byte & 0x04) != 0,
                    (g_byte & 0x02) != 0,
                    (g_byte & 0x01) != 0,
                ];
            }
            // Mode 1: Multicolor Text
            (false, false, true) => {
                if (cr & 0x08) == 0 {
                    // Hires char when Color RAM bit 3 == 0
                    for bit in 0..8 {
                        let set = (g_byte & (0x80 >> bit)) != 0;
                        cols[bit] = if set { cr & 0x07 } else { bg0 };
                        fgs[bit] = set;
                    }
                } else {
                    let bg1 = self.regs[usize::from(reg::B1C)] & 0x0F;
                    let bg2 = self.regs[usize::from(reg::B2C)] & 0x0F;
                    let fg = cr & 0x07;
                    for p in 0..4 {
                        let pair = (g_byte >> (6 - p * 2)) & 0x03;
                        let (c, is_fg) = match pair {
                            0 => (bg0, false),
                            1 => (bg1, false),
                            2 => (bg2, true),
                            _ => (fg, true),
                        };
                        cols[p * 2] = c;
                        cols[p * 2 + 1] = c;
                        fgs[p * 2] = is_fg;
                        fgs[p * 2 + 1] = is_fg;
                    }
                }
            }
            // Mode 2: Hires Bitmap (320×200)
            (false, true, false) => {
                let bg = ch & 0x0F;
                let fg = (ch >> 4) & 0x0F;
                for bit in 0..8 {
                    let set = (g_byte & (0x80 >> bit)) != 0;
                    cols[bit] = if set { fg } else { bg };
                    fgs[bit] = set;
                }
            }
            // Mode 3: Multicolor Bitmap (160×200)
            (false, true, true) => {
                let c1 = (ch >> 4) & 0x0F;
                let c2 = ch & 0x0F;
                let c3 = cr;
                for p in 0..4 {
                    let pair = (g_byte >> (6 - p * 2)) & 0x03;
                    let (c, is_fg) = match pair {
                        0 => (bg0, false),
                        1 => (c1, false),
                        2 => (c2, true),
                        _ => (c3, true),
                    };
                    cols[p * 2] = c;
                    cols[p * 2 + 1] = c;
                    fgs[p * 2] = is_fg;
                    fgs[p * 2 + 1] = is_fg;
                }
            }
            // Mode 4: Extended Background Color Mode (ECM)
            (true, false, false) => {
                let bg_sel = usize::from((ch >> 6) & 0x03);
                let bg = self.regs[usize::from(reg::B0C) + bg_sel] & 0x0F;
                for bit in 0..8 {
                    let set = (g_byte & (0x80 >> bit)) != 0;
                    cols[bit] = if set { cr } else { bg };
                    fgs[bit] = set;
                }
            }
            // Invalid modes (ECM=1 with BMM=1 or MCM=1): display black, foreground still collides!
            (true, _, _) => {
                if mcm {
                    for p in 0..4 {
                        let pair = (g_byte >> (6 - p * 2)) & 0x03;
                        let is_fg = pair >= 2;
                        fgs[p * 2] = is_fg;
                        fgs[p * 2 + 1] = is_fg;
                    }
                } else {
                    for (bit, slot) in fgs.iter_mut().enumerate() {
                        *slot = (g_byte & (0x80 >> bit)) != 0;
                    }
                }
            }
        }

        (cols, fgs)
    }

    /// Renders the internal indexed framebuffer into a caller-supplied RGBA8888 output slice,
    /// cropping cleanly to `320×200` when `show_borders == false` or `384×272` (PAL) / `384×242`
    /// (NTSC) when `show_borders == true`.
    pub fn copy_rgba_to(&self, show_borders: bool, dst: &mut [u8], dst_stride_bytes: usize) {
        let pal = palette_for_region(self.region);
        let (out_w, out_h, src_x0, src_y0) = if show_borders {
            let h = match self.region {
                C64Region::Pal => C64_PAL_BORDERS_HEIGHT,
                C64Region::Ntsc => C64_NTSC_BORDERS_HEIGHT,
            };
            (usize::from(C64_MAX_WIDTH), usize::from(h), 0usize, 0usize)
        } else {
            let y0 = match self.region {
                C64Region::Pal => 36usize,  // raster 51 - 15
                C64Region::Ntsc => 23usize, // raster 51 - 28
            };
            (
                usize::from(C64_ACTIVE_WIDTH),
                usize::from(C64_ACTIVE_HEIGHT),
                32usize,
                y0,
            )
        };

        let src_stride = usize::from(C64_MAX_WIDTH);
        for y in 0..out_h {
            let src_row = (src_y0 + y) * src_stride + src_x0;
            let dst_row = y * dst_stride_bytes;
            if dst_row + out_w * 4 > dst.len() {
                break;
            }
            let src_slice = &self.fb_indices[src_row..src_row + out_w];
            let dst_slice = &mut dst[dst_row..dst_row + out_w * 4];
            let mut dst_chunks = dst_slice.chunks_exact_mut(16);
            let mut src_chunks = src_slice.chunks_exact(4);
            for (d4, s4) in dst_chunks.by_ref().zip(src_chunks.by_ref()) {
                d4[0..4].copy_from_slice(&pal[usize::from(s4[0] & 0x0F)]);
                d4[4..8].copy_from_slice(&pal[usize::from(s4[1] & 0x0F)]);
                d4[8..12].copy_from_slice(&pal[usize::from(s4[2] & 0x0F)]);
                d4[12..16].copy_from_slice(&pal[usize::from(s4[3] & 0x0F)]);
            }
            for (dst_px, &idx) in dst_chunks
                .into_remainder()
                .chunks_exact_mut(4)
                .zip(src_chunks.remainder().iter())
            {
                dst_px.copy_from_slice(&pal[usize::from(idx & 0x0F)]);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vic2_badline_triggers_40_cycle_ba_stall_and_raster_irq() {
        let mut vic = Vic2::new(C64Region::Pal);
        let mem = [0x20u8; 16384];
        let cram = [0x0Eu8; 1024];
        vic.write(reg::CTRL1, 0x1B); // DEN=1, RSEL=1, YSCROLL=3
        vic.write(reg::RASTER, 0x33); // Raster IRQ at line 0x33 (badline!)
        vic.write(reg::IMR, irq_bits::RASTER);

        let mut badline_ba_cycles = 0u32;
        let mut raster_irq_fired = false;

        for _ in 0..C64Region::Pal.cycles_per_frame() {
            let cur_raster = vic.raster;
            vic.step_cycle(|a| mem[usize::from(a)], &cram);
            if cur_raster == 0x33 {
                if vic.ba_low {
                    badline_ba_cycles += 1;
                }
                if vic.irq_out() {
                    raster_irq_fired = true;
                }
            }
        }
        assert!(raster_irq_fired, "raster IRQ at $33 must fire");
        assert!(
            badline_ba_cycles >= 40,
            "badline must hold BA low for >= 40 cycles, got {badline_ba_cycles}"
        );
    }

    #[test]
    fn vic2_top_bottom_border_opening_shows_ghostbyte_in_opened_border() {
        let mut vic = Vic2::new(C64Region::Pal);
        let mut mem = [0x00u8; 16384];
        mem[0x3FFF] = 0xAA; // Ghostbyte alternating stripes
        let cram = [0x01u8; 1024];
        vic.write(reg::EC, 0x06); // Blue border
        vic.write(reg::B0C, 0x01); // White background

        for _ in 0..C64Region::Pal.cycles_per_frame() {
            // Open bottom border by switching RSEL 1 -> 0 at line 249, then restoring at 252
            if vic.raster == 249 && vic.cycle == 10 {
                vic.write(reg::CTRL1, 0x13); // RSEL=0
            } else if vic.raster == 252 && vic.cycle == 10 {
                vic.write(reg::CTRL1, 0x1B); // RSEL=1
            }
            vic.step_cycle(|a| mem[usize::from(a)], &cram);
        }

        // Line 260 (fb_y = 260 - 15 = 245) is inside bottom border; with border open, ghostbyte
        // (`0xAA`: black/white alternating) must appear instead of solid blue border (`0x06`)!
        let row = (260 - 15) * usize::from(C64_MAX_WIDTH);
        let slice = &vic.fb_indices[row + 40..row + 56];
        assert!(
            slice.contains(&0x00) && slice.contains(&0x01),
            "expected ghostbyte (0x00/0x01) in opened bottom border, got {slice:?}"
        );
    }

    #[test]
    fn vic2_sprite_collision_triggers_irq() {
        let mut vic = Vic2::new(C64Region::Pal);
        let mut mem = [0x00u8; 16384];
        // Sprite 0 & 1 pointers at $07F8/$07F9 -> block 13 ($0340) filled with solid $FF
        mem[0x07F8] = 13;
        mem[0x07F9] = 13;
        mem[0x0340..0x0380].fill(0xFF);
        let cram = [0x01u8; 1024];

        vic.write(reg::SPR_EN, 0x03);
        vic.write(0x00, 100);
        vic.write(0x01, 100);
        vic.write(0x02, 104);
        vic.write(0x03, 100);
        vic.write(reg::S0C, 0x02);
        vic.write(reg::S0C + 1, 0x05);
        vic.write(reg::IMR, irq_bits::SPR_SPR);

        for _ in 0..C64Region::Pal.cycles_per_frame() {
            vic.step_cycle(|a| mem[usize::from(a)], &cram);
        }
        assert!(vic.irq_out(), "sprite-sprite collision must trigger IRQ");
        let col = vic.read(reg::SPR_SPR_COL);
        assert_eq!(col & 0x03, 0x03);
        assert_eq!(vic.read(reg::SPR_SPR_COL), 0, "reading $D01E clears latch");
    }
}
