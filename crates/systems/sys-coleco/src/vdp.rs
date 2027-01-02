// SPDX-License-Identifier: MIT
//! Clean-room scanline & mid-line catch-up **Texas Instruments TMS9918A / TMS9928A / TMS9929A**
//! Video Display Processor for ColecoVision (`16 KiB` VRAM, registers `R0..=R7`).
//!
//! Features:
//! - All 4 hardware video modes:
//!   - **Graphics I** (`256×192`, 32×24 tiles, 32 color groups)
//!   - **Graphics II** (`256×192`, 32×24 tiles across 3 pattern/color banks with exact TMS9918A
//!     `R3`/`R4` mask quirks)
//!   - **Multicolor** (`64×48` 4×4 color blocks)
//!   - **Text Mode** (`40×24` 6×8 characters centered with 8px side borders, sprites suppressed)
//! - 32 hardware sprites (`8×8` / `16×16`, `1×` / `2×` magnified, `$D0` terminator, Early Clock
//!   32px left shift, exact 4-sprites-per-scanline 5th-sprite status flag & index latch, exact
//!   sprite collision latch including transparent-color-0 silicon rule, plus optional no-sprite-limit
//!   visual toggle that preserves authentic hardware status flags).
//! - Mid-line catch-up span rendering on mid-scanline register / VRAM writes.
//! - Direct VBlank `/INT` -> Z80 `/NMI` line output (`(status & 0x80) != 0 && (regs[1] & 0x20) != 0`).
//! - Authentic 15-color + transparent composite palette with optional `288×216` overscan border
//!   (`16px` L/R + `12px` T/B, per-scanline sampled backdrop color).

use serde::{Deserialize, Serialize};

use crate::profile::{
    ColecoRegion, COLECO_ACTIVE_HEIGHT, COLECO_ACTIVE_WIDTH, COLECO_OVERSCAN_HEIGHT,
    COLECO_OVERSCAN_LEFT, COLECO_OVERSCAN_TOP, COLECO_OVERSCAN_WIDTH, COLECO_VRAM_BYTES,
    TMS9918A_PALETTE,
};

/// Active framebuffer pixel count (`256 × 192 = 49,152` palette-index bytes).
pub const VDP_ACTIVE_PIXELS: usize =
    (COLECO_ACTIVE_WIDTH as usize) * (COLECO_ACTIVE_HEIGHT as usize);

/// Decoded TMS9918A display mode from `R0` bit 1 (`M2`) and `R1` bits 4,3 (`M1`, `M3`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum TmsMode {
    #[default]
    Graphics1 = 0,
    Graphics2 = 1,
    Multicolor = 2,
    Text = 3,
}

impl TmsMode {
    #[inline]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Graphics1 => "Graphics I (256x192)",
            Self::Graphics2 => "Graphics II (256x192)",
            Self::Multicolor => "Multicolor (64x48)",
            Self::Text => "Text (40x24)",
        }
    }
}

/// Guest-only deterministic SaveState snapshot of [`Tms9918a`] (excludes host `sprite_limit` toggle).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Tms9918aState {
    pub vram: Vec<u8>,
    pub regs: [u8; 8],
    pub status: u8,
    pub addr_reg: u16,
    pub ctrl_latch: bool,
    pub ctrl_latch_byte: u8,
    pub read_buffer: u8,
    pub scanline: u16,
    pub line_cycle: u32,
    pub rendered_x: u16,
    pub line_sprites_eval: bool,
    pub line_sprites: Vec<u8>,
    pub frame_count: u64,
    pub region: ColecoRegion,
    pub border_colors: Vec<u8>,
    pub next_top_border: [u8; COLECO_OVERSCAN_TOP as usize],
    pub has_next_top_border: bool,
}

/// Complete scanline / mid-line catch-up TI TMS9918A VDP.
pub struct Tms9918a {
    pub vram: [u8; COLECO_VRAM_BYTES],
    pub regs: [u8; 8],
    /// Status register: `bit 7 = F (VBlank)`, `bit 6 = 5S`, `bit 5 = C (Collision)`, `bits 4..0 = 5th sprite`.
    pub status: u8,
    pub addr_reg: u16,
    pub ctrl_latch: bool,
    pub ctrl_latch_byte: u8,
    pub read_buffer: u8,

    pub scanline: u16,
    pub line_cycle: u32,
    /// Horizontal active pixel cursor already rendered on `self.scanline` (`0..=256`).
    pub rendered_x: u16,
    line_sprites_eval: bool,
    line_sprites: [u8; 256],

    pub frame_count: u64,
    pub region: ColecoRegion,
    /// Host visual toggle: `true` enforces 4 sprites/line; `false` draws up to 32/line while keeping exact hardware 5S/C flags.
    pub sprite_limit: bool,
    /// Frame-level presentation toggle (`FrameContext::present_video`).
    pub present_video: bool,

    /// Active `256 × 192` palette index buffer (`0..=15`, zero heap allocations per frame).
    pub fb_active: Vec<u8>,
    /// Per-scanline backdrop color (`0..=15`) across all `216` overscan rows (`12 top + 192 active + 12 bottom`).
    pub border_colors: [u8; COLECO_OVERSCAN_HEIGHT as usize],
    /// Staged top-overscan border colors captured during the final 12 VBlank lines of the preceding frame.
    next_top_border: [u8; COLECO_OVERSCAN_TOP as usize],
    /// True once `next_top_border` has been populated by a preceding frame's VBlank lines.
    has_next_top_border: bool,
}

impl Tms9918a {
    /// Creates a new TMS9918A VDP in deterministic power-on state.
    pub fn new(region: ColecoRegion, sprite_limit: bool) -> Self {
        Self {
            vram: [0u8; COLECO_VRAM_BYTES],
            regs: [0u8; 8],
            status: 0,
            addr_reg: 0,
            ctrl_latch: false,
            ctrl_latch_byte: 0,
            read_buffer: 0,
            scanline: 0,
            line_cycle: 0,
            rendered_x: 0,
            line_sprites_eval: false,
            line_sprites: [0u8; 256],
            frame_count: 0,
            region,
            sprite_limit,
            present_video: true,
            fb_active: vec![0u8; VDP_ACTIVE_PIXELS],
            border_colors: [0u8; COLECO_OVERSCAN_HEIGHT as usize],
            next_top_border: [0u8; COLECO_OVERSCAN_TOP as usize],
            has_next_top_border: false,
        }
    }

    /// Resets VDP registers, VRAM (on hard reset), status, and scanline counters.
    pub fn reset(&mut self, region: ColecoRegion, hard: bool) {
        self.region = region;
        if hard {
            self.vram.fill(0);
            self.frame_count = 0;
        }
        self.regs = [0u8; 8];
        self.status = 0;
        self.addr_reg = 0;
        self.ctrl_latch = false;
        self.ctrl_latch_byte = 0;
        self.read_buffer = 0;
        self.scanline = 0;
        self.line_cycle = 0;
        self.rendered_x = 0;
        self.line_sprites_eval = false;
        self.line_sprites.fill(0);
        self.fb_active.fill(0);
        self.border_colors.fill(0);
        self.next_top_border.fill(0);
        self.has_next_top_border = false;
    }

    /// Returns `true` when undocumented `M1 && M3` bits are both set (`R1 & 0x18 == 0x18`),
    /// which blanks active video output and suppresses sprites on real TMS9918A silicon.
    #[inline]
    pub const fn is_undocumented_blank(&self) -> bool {
        (self.regs[1] & 0x18) == 0x18
    }

    /// Decodes the active [`TmsMode`] from `R0` bit 1 (`M2`) and `R1` bits 4,3 (`M1`, `M3`).
    #[inline]
    pub const fn mode(&self) -> TmsMode {
        let m2 = (self.regs[0] & 0x02) != 0;
        let m1 = (self.regs[1] & 0x10) != 0;
        let m3 = (self.regs[1] & 0x08) != 0;
        if m1 && !m3 {
            TmsMode::Text
        } else if m3 && !m1 {
            TmsMode::Multicolor
        } else if m2 {
            TmsMode::Graphics2
        } else {
            TmsMode::Graphics1
        }
    }

    /// Returns whether the display output is enabled (`R1` bit 6 = `BLANK`).
    #[inline]
    pub const fn display_enabled(&self) -> bool {
        (self.regs[1] & 0x40) != 0
    }

    /// Returns whether VBlank interrupts are enabled (`R1` bit 5 = `IE`).
    #[inline]
    pub const fn vblank_irq_enabled(&self) -> bool {
        (self.regs[1] & 0x20) != 0
    }

    /// Returns the live VDP `/INT` output wired directly to ColecoVision Z80 `/NMI`.
    #[inline(always)]
    pub const fn nmi_line(&self) -> bool {
        (self.status & 0x80) != 0 && (self.regs[1] & 0x20) != 0
    }

    /// Returns `true` if `16×16` sprites are enabled (`R1` bit 1).
    #[inline]
    pub const fn sprites_16x16(&self) -> bool {
        (self.regs[1] & 0x02) != 0
    }

    /// Returns `true` if `2×` sprite magnification is enabled (`R1` bit 0).
    #[inline]
    pub const fn sprites_magnified(&self) -> bool {
        (self.regs[1] & 0x01) != 0
    }

    /// Returns the backdrop color index (`0..=15` from `R7` low nibble).
    #[inline]
    pub const fn backdrop_color(&self) -> u8 {
        self.regs[7] & 0x0F
    }

    /// Name Table base address in 16 KiB VRAM (`(R2 & 0x0F) << 10`).
    #[inline]
    pub const fn name_table_base(&self) -> u16 {
        ((self.regs[2] & 0x0F) as u16) << 10
    }

    /// Color Table base address in 16 KiB VRAM (mode-aware).
    #[inline]
    pub const fn color_table_base(&self) -> u16 {
        if matches!(self.mode(), TmsMode::Graphics2) {
            ((self.regs[3] & 0x80) as u16) << 6
        } else {
            (self.regs[3] as u16) << 6
        }
    }

    /// Pattern Generator Table base address in 16 KiB VRAM (mode-aware).
    #[inline]
    pub const fn pattern_table_base(&self) -> u16 {
        if matches!(self.mode(), TmsMode::Graphics2) {
            ((self.regs[4] & 0x04) as u16) << 11
        } else {
            ((self.regs[4] & 0x07) as u16) << 11
        }
    }

    /// Sprite Attribute Table (SAT) base address in 16 KiB VRAM (`(R5 & 0x7F) << 7`).
    #[inline]
    pub const fn sprite_attr_base(&self) -> u16 {
        ((self.regs[5] & 0x7F) as u16) << 7
    }

    /// Sprite Pattern Generator Table base address in 16 KiB VRAM (`(R6 & 0x07) << 11`).
    #[inline]
    pub const fn sprite_pattern_base(&self) -> u16 {
        ((self.regs[6] & 0x07) as u16) << 11
    }

    // ========================================================================
    // VDP I/O Ports ($BE Data, $BF Control/Status)
    // ========================================================================

    /// Reads the VDP Data Port (`$BE` / even `$A0..$BE`): returns prefetched byte, then fetches next.
    pub fn read_data(&mut self) -> u8 {
        self.ctrl_latch = false;
        let val = self.read_buffer;
        let idx = usize::from(self.addr_reg & 0x3FFF);
        self.read_buffer = self.vram[idx];
        self.addr_reg = (self.addr_reg + 1) & 0x3FFF;
        val
    }

    /// Writes the VDP Data Port (`$BE` / even `$A0..$BE`) with mid-line catch-up.
    pub fn write_data(&mut self, val: u8) {
        self.catch_up_midline();
        self.ctrl_latch = false;
        self.read_buffer = val;
        let idx = usize::from(self.addr_reg & 0x3FFF);
        self.vram[idx] = val;
        self.addr_reg = (self.addr_reg + 1) & 0x3FFF;
    }

    /// Reads the VDP Status Register (`$BF` / odd `$A1..$BF`), clearing `F`, `5S`, `C`, and control
    /// latch while preserving bits `4..0` (5th/last sprite index) per authentic TMS9918A hardware.
    pub fn read_status(&mut self) -> u8 {
        self.ctrl_latch = false;
        let out = self.status;
        self.status &= 0x1F;
        out
    }

    /// Side-effect-free peek of the VDP status register (used by `DebugInspector`).
    #[inline]
    pub const fn peek_status(&self) -> u8 {
        self.status
    }

    /// Writes the VDP Control Port (`$BF` / odd `$A1..$BF`) with 2-byte latch and mid-line catch-up.
    ///
    /// Authentic TI TMS9918A behavior: Byte 1 latches into the temporary byte buffer without
    /// modifying `addr_reg`; Byte 2 updates `addr_reg` ONLY on `code == 0 | 1` (preserving the
    /// active VRAM pointer across register writes `code == 2` and ignoring `code == 3`).
    pub fn write_control(&mut self, val: u8) {
        if !self.ctrl_latch {
            self.ctrl_latch_byte = val;
            self.ctrl_latch = true;
        } else {
            self.ctrl_latch = false;
            let code = (val >> 6) & 0x03;
            match code {
                0 => {
                    // VRAM read address setup + immediate prefetch + post-increment.
                    self.addr_reg =
                        (u16::from(val & 0x3F) << 8) | u16::from(self.ctrl_latch_byte);
                    let idx = usize::from(self.addr_reg & 0x3FFF);
                    self.read_buffer = self.vram[idx];
                    self.addr_reg = (self.addr_reg + 1) & 0x3FFF;
                }
                1 => {
                    // VRAM write address setup.
                    self.addr_reg =
                        (u16::from(val & 0x3F) << 8) | u16::from(self.ctrl_latch_byte);
                }
                2 => {
                    // Register write (`R0..=R7`). Catch up active scanline before changing regs.
                    self.catch_up_midline();
                    let reg = usize::from(val & 0x07);
                    self.regs[reg] = self.ctrl_latch_byte;
                }
                _ => {
                    // Code 3 is ignored on real TI TMS9918A (preserves active `addr_reg` & regs).
                }
            }
        }
    }

    /// Direct register write helper used by Clean-Room HLE OS7 BIOS (`WRITE_REGISTER`).
    pub fn write_register_direct(&mut self, reg: u8, val: u8) {
        self.catch_up_midline();
        self.ctrl_latch = false;
        self.regs[usize::from(reg & 0x07)] = val;
    }

    /// Direct VRAM write helper used by Clean-Room HLE OS7 BIOS (`FILL_VRAM`, `WRITE_VRAM`, `LOAD_ASCII`).
    #[inline]
    pub fn write_vram_byte(&mut self, addr: u16, val: u8) {
        self.catch_up_midline();
        self.ctrl_latch = false;
        self.vram[usize::from(addr & 0x3FFF)] = val;
    }

    /// Direct VRAM read helper used by Clean-Room HLE OS7 BIOS (`READ_VRAM`).
    #[inline]
    pub const fn read_vram_byte(&self, addr: u16) -> u8 {
        self.vram[(addr & 0x3FFF) as usize]
    }

    // ========================================================================
    // Mid-Line Catch-Up & Scanline Rasterizer
    // ========================================================================

    /// Converts current scanline Z80 cycle (`0..228`) into active pixel X (`0..=256`).
    #[inline]
    const fn cycle_to_active_x(line_cycle: u32) -> u16 {
        // Active 256 pixels span roughly Z80 cycles 30..=200 (171 Z80 cycles ≈ 256.5 dot clocks).
        if line_cycle <= 30 {
            0
        } else {
            let x = ((line_cycle - 30) * 3) / 2;
            if x > 256 {
                256
            } else {
                x as u16
            }
        }
    }

    /// Catches up active scanline rendering up to `self.line_cycle` before a mid-line VDP mutation.
    #[inline]
    fn catch_up_midline(&mut self) {
        if self.scanline >= COLECO_ACTIVE_HEIGHT || !self.present_video {
            return;
        }
        let target_x = Self::cycle_to_active_x(self.line_cycle);
        if target_x > self.rendered_x {
            let y = usize::from(self.scanline);
            self.render_active_span(y, usize::from(self.rendered_x), usize::from(target_x));
            self.rendered_x = target_x;
        }
    }

    /// Finishes `self.scanline` and advances to the next scanline.
    ///
    /// Returns `true` when the frame wraps back to scanline `0`.
    pub fn end_scanline(&mut self) -> bool {
        let y = self.scanline;
        let total_lines = self.region.total_scanlines();
        let bd = self.backdrop_color();

        if y < COLECO_ACTIVE_HEIGHT {
            let uy = usize::from(y);
            if uy == 0 {
                // Commit top overscan rows captured during the preceding frame's final 12 VBlank
                // lines so the presented frame's top border matches its own pre-line-0 R7.
                let top = usize::from(COLECO_OVERSCAN_TOP);
                if self.has_next_top_border {
                    self.border_colors[..top].copy_from_slice(&self.next_top_border);
                } else {
                    self.border_colors[..top].fill(bd);
                }
            }
            self.border_colors[usize::from(COLECO_OVERSCAN_TOP) + uy] = bd;

            // Always evaluate hardware sprites on active lines so 5th-sprite & collision flags are exact
            // even when `present_video == false` (e.g., headless Rewind micro-replay).
            if !self.line_sprites_eval {
                self.eval_line_sprites(uy);
            }
            if self.present_video && self.rendered_x < COLECO_ACTIVE_WIDTH {
                self.render_active_span(uy, usize::from(self.rendered_x), 256);
            }
        } else if y < COLECO_ACTIVE_HEIGHT + 12 {
            // Bottom overscan border (12 scanlines below active display).
            let bottom_idx = usize::from(COLECO_OVERSCAN_TOP)
                + usize::from(COLECO_ACTIVE_HEIGHT)
                + usize::from(y - COLECO_ACTIVE_HEIGHT);
            if bottom_idx < self.border_colors.len() {
                self.border_colors[bottom_idx] = bd;
            }
        } else if y >= total_lines.saturating_sub(COLECO_OVERSCAN_TOP) {
            // Stage top overscan border for the NEXT frame (do not overwrite current frame's
            // `border_colors[0..12]` before `present_video` displays this frame!).
            let top_idx = usize::from(y - (total_lines - COLECO_OVERSCAN_TOP));
            if top_idx < self.next_top_border.len() {
                self.next_top_border[top_idx] = bd;
                self.has_next_top_border = true;
            }
        }

        // Raise VBlank F flag upon entering scanline 192 (after active line 191 completes).
        if y == COLECO_ACTIVE_HEIGHT - 1 {
            self.status |= 0x80;
        }

        // Advance to next scanline and reset per-line catch-up latches.
        self.rendered_x = 0;
        self.line_sprites_eval = false;
        self.scanline += 1;
        if self.scanline >= total_lines {
            self.scanline = 0;
            self.frame_count = self.frame_count.wrapping_add(1);
            true
        } else {
            false
        }
    }

    /// Evaluates up to 32 TMS9918A hardware sprites on scanline `y`, updating `5S`, `C`, and `line_sprites`.
    fn eval_line_sprites(&mut self, y: usize) {
        self.line_sprites_eval = true;
        self.line_sprites.fill(0);

        // Display blanked (`R1` bit 6 == 0), Text mode (`M1 == 1`), or undocumented `M1 && M3`:
        // sprites are suppressed.
        if !self.display_enabled()
            || self.is_undocumented_blank()
            || matches!(self.mode(), TmsMode::Text)
        {
            return;
        }

        let sat_base = usize::from(self.sprite_attr_base());
        let pat_base = usize::from(self.sprite_pattern_base());
        let size16 = self.sprites_16x16();
        let mag = self.sprites_magnified();
        let base_dim: u8 = if size16 { 16 } else { 8 };
        let eff_dim: u8 = if mag { base_dim * 2 } else { base_dim };
        // Authentic TMS9918A Graphics II `R4 & 0x03 != 0x03` 8-sprite cloning quirk:
        // SAT indices wrap modulo 8 across the 32 sprite slots.
        let g2_clone_8 =
            matches!(self.mode(), TmsMode::Graphics2) && (self.regs[4] & 0x03) != 0x03;

        let mut active_indices = [0u8; 32];
        let mut active_rows = [0u8; 32];
        let mut active_count = 0usize;
        let max_draw = if self.sprite_limit { 4 } else { 32 };
        let mut overflow_recorded = (self.status & 0x40) != 0;
        let mut last_idx = 0u8;

        for i in 0..32usize {
            let sat_idx = if g2_clone_8 { i & 7 } else { i };
            last_idx = i as u8;
            let y_raw = self.vram[(sat_base + sat_idx * 4) & 0x3FFF];
            if y_raw == 0xD0 {
                break;
            }
            // Hardware sprite Y starts at `(y_raw + 1) mod 256` (`0xFF` starts at scanline `0`).
            let diff = (y as u8).wrapping_sub(y_raw.wrapping_add(1));
            if diff < eff_dim {
                if active_count >= 4 && !overflow_recorded {
                    self.status = (self.status & 0xE0) | 0x40 | (i as u8 & 0x1F);
                    overflow_recorded = true;
                }
                if active_count < max_draw {
                    active_indices[active_count] = sat_idx as u8;
                    active_rows[active_count] = if mag { diff >> 1 } else { diff };
                    active_count += 1;
                } else {
                    break;
                }
            }
        }
        if !overflow_recorded {
            self.status = (self.status & 0xE0) | (last_idx & 0x1F);
        }

        // Rasterize sprites in ascending index order (lower index = higher priority).
        // `occupied` tracks hardware collision strictly across the first 4 sprites (even color 0!),
        // kept separate from visual priority so transparent (`color == 0`) sprites never mask
        // lower-priority visible sprites behind them.
        let mut occupied = [false; 256];
        let dim = i32::from(eff_dim);
        for s in 0..active_count {
            let idx = usize::from(active_indices[s]);
            let row = usize::from(active_rows[s]);
            let entry = (sat_base + idx * 4) & 0x3FFF;
            let raw_x = i32::from(self.vram[(entry + 1) & 0x3FFF]);
            let mut pat = usize::from(self.vram[(entry + 2) & 0x3FFF]);
            let attr = self.vram[(entry + 3) & 0x3FFF];
            let color = attr & 0x0F;
            let sx = if (attr & 0x80) != 0 {
                raw_x - 32
            } else {
                raw_x
            };
            if size16 {
                pat &= 0xFC;
            }

            for px in 0..dim {
                let screen_x = sx + px;
                if !(0..256).contains(&screen_x) {
                    continue;
                }
                let src_x = if mag { (px >> 1) as usize } else { px as usize };
                let bit_byte = if size16 {
                    let q_pat =
                        pat + (if src_x >= 8 { 2 } else { 0 }) + (if row >= 8 { 1 } else { 0 });
                    self.vram[(pat_base + q_pat * 8 + (row & 7)) & 0x3FFF]
                } else {
                    self.vram[(pat_base + pat * 8 + (row & 7)) & 0x3FFF]
                };
                if ((bit_byte >> (7 - (src_x & 7))) & 1) != 0 {
                    let ux = screen_x as usize;
                    if s < 4 {
                        if occupied[ux] {
                            self.status |= 0x20; // Hardware TMS9918A collision latch
                        } else {
                            occupied[ux] = true;
                        }
                    }
                    if color != 0 && self.line_sprites[ux] == 0 {
                        self.line_sprites[ux] = color;
                    }
                }
            }
        }
    }

    /// Renders active scanline `y` over horizontal pixel span `[x_start..x_end)`.
    fn render_active_span(&mut self, y: usize, x_start: usize, x_end: usize) {
        let x0 = x_start.min(256);
        let x1 = x_end.min(256);
        if x0 >= x1 {
            return;
        }

        let row_base = y * 256;
        let bd = self.backdrop_color();

        if !self.display_enabled() || self.is_undocumented_blank() {
            self.fb_active[row_base + x0..row_base + x1].fill(bd);
            return;
        }

        if !self.line_sprites_eval {
            self.eval_line_sprites(y);
        }

        let mode = self.mode();
        let name_base = usize::from(self.name_table_base());

        match mode {
            TmsMode::Text => {
                // 40×24 Text Mode: 8px left border, 40 × 6px glyphs (`8..248`), 8px right border.
                let pat_base = usize::from(self.pattern_table_base());
                let fg_raw = (self.regs[7] >> 4) & 0x0F;
                let fg = if fg_raw == 0 { bd } else { fg_raw };
                let tile_row = y >> 3;
                let fine_y = y & 7;
                for x in x0..x1 {
                    let c = if !(8..248).contains(&x) {
                        bd
                    } else {
                        let rel = x - 8;
                        let col = rel / 6;
                        let px = rel % 6;
                        let ch = usize::from(self.vram[(name_base + tile_row * 40 + col) & 0x3FFF]);
                        let bits = self.vram[(pat_base + ch * 8 + fine_y) & 0x3FFF];
                        if ((bits >> (7 - px)) & 1) != 0 {
                            fg
                        } else {
                            bd
                        }
                    };
                    self.fb_active[row_base + x] = c;
                }
            }
            TmsMode::Graphics1 => {
                let color_base = usize::from(self.color_table_base());
                let pat_base = usize::from(self.pattern_table_base());
                let tile_row = y >> 3;
                let fine_y = y & 7;

                let first_col = x0 >> 3;
                let last_col = (x1 - 1) >> 3;
                for col in first_col..=last_col {
                    let ch = usize::from(self.vram[(name_base + tile_row * 32 + col) & 0x3FFF]);
                    let bits = self.vram[(pat_base + ch * 8 + fine_y) & 0x3FFF];
                    let cbyte = self.vram[(color_base + (ch >> 3)) & 0x3FFF];
                    let fg = (cbyte >> 4) & 0x0F;
                    let bg = cbyte & 0x0F;
                    let fg_eff = if fg == 0 { bd } else { fg };
                    let bg_eff = if bg == 0 { bd } else { bg };

                    let cx0 = (col * 8).max(x0);
                    let cx1 = (col * 8 + 8).min(x1);
                    for x in cx0..cx1 {
                        let sp = self.line_sprites[x];
                        self.fb_active[row_base + x] = if sp != 0 {
                            sp
                        } else if ((bits >> (7 - (x & 7))) & 1) != 0 {
                            fg_eff
                        } else {
                            bg_eff
                        };
                    }
                }
            }
            TmsMode::Graphics2 => {
                let color_base = (usize::from(self.regs[3] & 0x80)) << 6;
                let color_mask = ((usize::from(self.regs[3] & 0x7F)) << 3) | 0x07;
                let pat_base = (usize::from(self.regs[4] & 0x04)) << 11;
                let pat_mask = ((usize::from(self.regs[4] & 0x03)) << 8) | (color_mask & 0xFF);
                let tile_row = y >> 3;
                let fine_y = y & 7;
                let bank = (tile_row >> 3) & 3;

                let first_col = x0 >> 3;
                let last_col = (x1 - 1) >> 3;
                for col in first_col..=last_col {
                    let ch = usize::from(self.vram[(name_base + tile_row * 32 + col) & 0x3FFF]);
                    let full_idx = (bank << 8) | ch;
                    let p_idx = full_idx & pat_mask;
                    let c_idx = full_idx & color_mask;
                    let bits = self.vram[(pat_base + p_idx * 8 + fine_y) & 0x3FFF];
                    let cbyte = self.vram[(color_base + c_idx * 8 + fine_y) & 0x3FFF];
                    let fg = (cbyte >> 4) & 0x0F;
                    let bg = cbyte & 0x0F;
                    let fg_eff = if fg == 0 { bd } else { fg };
                    let bg_eff = if bg == 0 { bd } else { bg };

                    let cx0 = (col * 8).max(x0);
                    let cx1 = (col * 8 + 8).min(x1);
                    for x in cx0..cx1 {
                        let sp = self.line_sprites[x];
                        self.fb_active[row_base + x] = if sp != 0 {
                            sp
                        } else if ((bits >> (7 - (x & 7))) & 1) != 0 {
                            fg_eff
                        } else {
                            bg_eff
                        };
                    }
                }
            }
            TmsMode::Multicolor => {
                // 64×48 Multicolor Mode: each name entry points to 8 bytes (2 bytes per tile row mod 4).
                let pat_base = usize::from(self.pattern_table_base());
                let tile_row = y >> 3;
                let sub_row = (tile_row & 3) * 2 + ((y >> 2) & 1);

                let first_col = x0 >> 3;
                let last_col = (x1 - 1) >> 3;
                for col in first_col..=last_col {
                    let ch = usize::from(self.vram[(name_base + tile_row * 32 + col) & 0x3FFF]);
                    let cbyte = self.vram[(pat_base + ch * 8 + sub_row) & 0x3FFF];
                    let left = (cbyte >> 4) & 0x0F;
                    let right = cbyte & 0x0F;
                    let l_eff = if left == 0 { bd } else { left };
                    let r_eff = if right == 0 { bd } else { right };

                    let cx0 = (col * 8).max(x0);
                    let cx1 = (col * 8 + 8).min(x1);
                    for x in cx0..cx1 {
                        let sp = self.line_sprites[x];
                        self.fb_active[row_base + x] = if sp != 0 {
                            sp
                        } else if (x & 7) < 4 {
                            l_eff
                        } else {
                            r_eff
                        };
                    }
                }
            }
        }
    }

    // ========================================================================
    // RGBA8888 Presentation & Debug Tile Atlas
    // ========================================================================

    /// Converts the palette-indexed framebuffer into RGBA8888 inside `dst` with `dst_stride`.
    /// - `overscan_border == false`: `256 × 192`
    /// - `overscan_border == true`: `288 × 216` (`16px` L/R + `12px` T/B backdrop borders)
    pub fn copy_rgba_to(&self, overscan_border: bool, dst: &mut [u8], dst_stride: usize) {
        if !overscan_border {
            let row_bytes = (COLECO_ACTIVE_WIDTH as usize) * 4;
            for y in 0..usize::from(COLECO_ACTIVE_HEIGHT) {
                let dst_off = y * dst_stride;
                if dst_off + row_bytes > dst.len() {
                    break;
                }
                let src = &self.fb_active[y * 256..y * 256 + 256];
                let out = &mut dst[dst_off..dst_off + row_bytes];
                for (x, &idx) in src.iter().enumerate() {
                    let rgba = TMS9918A_PALETTE[usize::from(idx & 0x0F)];
                    let o = x * 4;
                    out[o..o + 4].copy_from_slice(&rgba);
                }
            }
            return;
        }

        let total_w = usize::from(COLECO_OVERSCAN_WIDTH);
        let total_h = usize::from(COLECO_OVERSCAN_HEIGHT);
        let top = usize::from(COLECO_OVERSCAN_TOP);
        let left = usize::from(COLECO_OVERSCAN_LEFT);
        let active_h = usize::from(COLECO_ACTIVE_HEIGHT);
        let row_bytes = total_w * 4;

        for oy in 0..total_h {
            let dst_off = oy * dst_stride;
            if dst_off + row_bytes > dst.len() {
                break;
            }
            let out = &mut dst[dst_off..dst_off + row_bytes];
            let border_rgba = TMS9918A_PALETTE[usize::from(self.border_colors[oy] & 0x0F)];

            if oy < top || oy >= top + active_h {
                for px in out.chunks_exact_mut(4) {
                    px.copy_from_slice(&border_rgba);
                }
            } else {
                // Left 16px border
                for px in out[..left * 4].chunks_exact_mut(4) {
                    px.copy_from_slice(&border_rgba);
                }
                // Center 256px active line
                let ay = oy - top;
                let src = &self.fb_active[ay * 256..ay * 256 + 256];
                let center = &mut out[left * 4..(left + 256) * 4];
                for (x, &idx) in src.iter().enumerate() {
                    let rgba = TMS9918A_PALETTE[usize::from(idx & 0x0F)];
                    let o = x * 4;
                    center[o..o + 4].copy_from_slice(&rgba);
                }
                // Right 16px border
                for px in out[(left + 256) * 4..].chunks_exact_mut(4) {
                    px.copy_from_slice(&border_rgba);
                }
            }
        }
    }

    /// Renders all 256 patterns of the active Pattern Generator Table into a `128 × 128` RGBA8888
    /// tile atlas for [`wasmulator_core_api::DebugInspector`].
    pub fn render_pattern_atlas(&self) -> Vec<u8> {
        let w = 128usize;
        let h = 128usize;
        let mut out = vec![0u8; w * h * 4];
        let pat_base = usize::from(self.pattern_table_base());
        let color_base = usize::from(self.color_table_base());
        let is_g2 = matches!(self.mode(), TmsMode::Graphics2);
        let bd = self.backdrop_color();

        for ch in 0..256usize {
            let tx = (ch & 15) * 8;
            let ty = (ch >> 4) * 8;
            for py in 0..8usize {
                let bits = self.vram[(pat_base + ch * 8 + py) & 0x3FFF];
                let cbyte = if is_g2 {
                    self.vram[(color_base + ch * 8 + py) & 0x3FFF]
                } else {
                    self.vram[(color_base + (ch >> 3)) & 0x3FFF]
                };
                let fg_raw = (cbyte >> 4) & 0x0F;
                let bg_raw = cbyte & 0x0F;
                let fg = if fg_raw == 0 { 15 } else { fg_raw };
                let bg = if bg_raw == 0 { bd } else { bg_raw };
                for px in 0..8usize {
                    let c = if ((bits >> (7 - px)) & 1) != 0 {
                        fg
                    } else {
                        bg
                    };
                    let rgba = TMS9918A_PALETTE[usize::from(c & 0x0F)];
                    let off = ((ty + py) * w + (tx + px)) * 4;
                    out[off..off + 4].copy_from_slice(&rgba);
                }
            }
        }
        out
    }

    // ========================================================================
    // Deterministic SaveState Snapshots
    // ========================================================================

    pub fn save_state(&self) -> Tms9918aState {
        Tms9918aState {
            vram: self.vram.to_vec(),
            regs: self.regs,
            status: self.status,
            addr_reg: self.addr_reg,
            ctrl_latch: self.ctrl_latch,
            ctrl_latch_byte: self.ctrl_latch_byte,
            read_buffer: self.read_buffer,
            scanline: self.scanline,
            line_cycle: self.line_cycle,
            rendered_x: self.rendered_x,
            line_sprites_eval: self.line_sprites_eval,
            line_sprites: self.line_sprites.to_vec(),
            frame_count: self.frame_count,
            region: self.region,
            border_colors: self.border_colors.to_vec(),
            next_top_border: self.next_top_border,
            has_next_top_border: self.has_next_top_border,
        }
    }

    pub fn load_state(&mut self, state: &Tms9918aState) {
        if state.vram.len() == COLECO_VRAM_BYTES {
            self.vram.copy_from_slice(&state.vram);
        }
        self.regs = state.regs;
        self.status = state.status;
        self.addr_reg = state.addr_reg & 0x3FFF;
        self.ctrl_latch = state.ctrl_latch;
        self.ctrl_latch_byte = state.ctrl_latch_byte;
        self.read_buffer = state.read_buffer;
        self.scanline = state.scanline;
        self.line_cycle = state.line_cycle;
        self.rendered_x = state.rendered_x.min(COLECO_ACTIVE_WIDTH);
        self.line_sprites_eval = state.line_sprites_eval;
        if state.line_sprites.len() == 256 {
            self.line_sprites.copy_from_slice(&state.line_sprites);
        }
        self.frame_count = state.frame_count;
        self.region = state.region;
        if state.border_colors.len() == self.border_colors.len() {
            self.border_colors.copy_from_slice(&state.border_colors);
        }
        self.next_top_border = state.next_top_border;
        self.has_next_top_border = state.has_next_top_border;
    }
}
