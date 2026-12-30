// SPDX-License-Identifier: MIT
//! Clean-room scanline-accurate **Sega Master System / Game Gear VDP (Mode 4)** and
//! **Legacy TMS9918A (SG-1000 / Mark III Modes 0–3)** Video Display Processor.
//!
//! Features:
//! - 16 KiB VRAM, 32-byte 6-bit SMS CRAM (`--BBGGRR`), 64-byte latched 12-bit Game Gear CRAM
//!   (`0000BBBBGGGGRRRR`), registers `R0..=R10`, read-ahead buffer, and address/code latch.
//! - Sega Mode 4: 192 / 224 (SMS2) / 240 (SMS2 PAL) active scanlines, 32×28 / 32×32 tilemap,
//!   H/V flip, palette select, BG-in-front-of-sprites priority, `R0` bit 6 top-2-rows H-scroll lock,
//!   `R0` bit 7 right-8-columns V-scroll lock, `R0` bit 5 left-column-0 blanking, `R8` fine H-scroll,
//!   `R9` frame-latched V-scroll, 64 sprites (8×8 / 8×16, zoom, `$D0` terminator in 192-line mode,
//!   `EC` 8px left shift, optional 8/line hardware limit toggle, `OVR` & `COL` status flags),
//!   `HINT` (`R10` line counter), `VINT`, and exact V/H counters (`$7E`/`$7F`).
//! - Legacy TMS9918A: Mode 0 Text (40×24), Mode 1 Graphics I, Mode 2 Graphics II, Mode 3 Multicolor,
//!   32 sprites (8×8 / 16×16, magnify, EC 32px shift, 4/line limit + 5th sprite index), TMS9918A palette.
//! - Game Gear `160×144` centered viewport extraction `(48, 24)` and optional LCD color correction.

use serde::{Deserialize, Serialize};

use crate::profile::{
    GgColorLut, SmsEffectiveProfile, GG_DISPLAY_HEIGHT, GG_DISPLAY_WIDTH, GG_VIEWPORT_X,
    GG_VIEWPORT_Y, SMS_CRAM_LUT, SMS_DISPLAY_MAX_HEIGHT, SMS_DISPLAY_MAX_WIDTH,
    SMS_Z80_CYCLES_PER_LINE, TMS9918A_PALETTE,
};

/// 16 KiB VDP Video RAM capacity.
pub const VRAM_BYTES: usize = 16 * 1024;
/// 64-byte CRAM capacity (`32` bytes SMS, `64` bytes Game Gear).
pub const CRAM_BYTES: usize = 64;

/// Decoded VDP rendering mode.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum VdpMode {
    Mode4_192,
    Mode4_224,
    Mode4_240,
    TmsMode0Text,
    TmsMode1Graphics1,
    TmsMode2Graphics2,
    TmsMode3Multicolor,
}

impl VdpMode {
    #[inline]
    pub const fn is_mode4(self) -> bool {
        matches!(self, Self::Mode4_192 | Self::Mode4_224 | Self::Mode4_240)
    }

    #[inline]
    pub const fn active_height(self) -> u16 {
        match self {
            Self::Mode4_224 => 224,
            Self::Mode4_240 => 240,
            _ => 192,
        }
    }
}

/// Guest-only SaveState snapshot of [`Vdp`] (excludes host RGBA framebuffer and color LUT).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct VdpSaveState {
    pub vram: Vec<u8>,
    pub cram: Vec<u8>,
    pub regs: [u8; 11],
    pub status: u8,
    pub addr_reg: u16,
    pub code_reg: u8,
    pub ctrl_latch: bool,
    pub ctrl_latch_byte: u8,
    pub read_buffer: u8,
    pub gg_cram_latch: u8,
    pub v_scroll_latch: u8,
    pub line_counter: u8,
    pub line_irq_pending: bool,
    pub h_counter_latch: u8,
    pub scanline: u16,
    pub line_cycle: u32,
    pub frame_count: u64,
    pub active_height: u16,
    pub profile: SmsEffectiveProfile,
}

/// Complete Sega Mode 4 + Legacy TMS9918A VDP.
pub struct Vdp {
    pub vram: [u8; VRAM_BYTES],
    pub cram: [u8; CRAM_BYTES],
    pub regs: [u8; 11],
    /// Status register (`bit 7 = VINT`, `bit 6 = OVR`, `bit 5 = COL`, `bits 4..0 = 5th sprite`).
    pub status: u8,
    pub addr_reg: u16,
    pub code_reg: u8,
    pub ctrl_latch: bool,
    pub ctrl_latch_byte: u8,
    pub read_buffer: u8,
    /// Even-byte latch for 12-bit Game Gear CRAM writes.
    pub gg_cram_latch: u8,
    /// Frame-latched vertical scroll (`R9` sampled at scanline 0).
    pub v_scroll_latch: u8,
    /// `HINT` line interrupt down-counter (`R10`).
    pub line_counter: u8,
    pub line_irq_pending: bool,
    /// Latched H-counter returned on port `$7F` reads.
    pub h_counter_latch: u8,

    pub scanline: u16,
    pub line_cycle: u32,
    pub frame_count: u64,
    pub active_height: u16,

    pub profile: SmsEffectiveProfile,
    pub sprite_limit: bool,
    pub gg_lcd_cc: bool,
    pub present_video: bool,

    /// Pre-decoded 32-entry RGBA8888 Mode 4 palette (indices `0..16` BG, `16..32` Sprite).
    cached_palette: [[u8; 4]; 32],
    /// Full internal `256 × 240` RGBA8888 canvas (zero per-frame allocations).
    framebuffer: Vec<u8>,
}

impl Vdp {
    /// Creates a new VDP configured for `profile`.
    pub fn new(profile: SmsEffectiveProfile) -> Self {
        let mut vdp = Self {
            vram: [0u8; VRAM_BYTES],
            cram: [0u8; CRAM_BYTES],
            regs: [0u8; 11],
            status: 0,
            addr_reg: 0,
            code_reg: 0,
            ctrl_latch: false,
            ctrl_latch_byte: 0,
            read_buffer: 0,
            gg_cram_latch: 0,
            v_scroll_latch: 0,
            line_counter: 0xFF,
            line_irq_pending: false,
            h_counter_latch: 0,
            scanline: 0,
            line_cycle: 0,
            frame_count: 0,
            active_height: 192,
            profile,
            sprite_limit: true,
            gg_lcd_cc: true,
            present_video: true,
            cached_palette: [[0, 0, 0, 0xFF]; 32],
            framebuffer: vec![0u8; SMS_DISPLAY_MAX_WIDTH * SMS_DISPLAY_MAX_HEIGHT * 4],
        };
        vdp.reset(profile, true);
        vdp
    }

    /// Resets VDP registers and timing. When `direct_boot` is true, applies clean-room post-BIOS
    /// register defaults matching Sega SMS / Game Gear boot state.
    pub fn reset(&mut self, profile: SmsEffectiveProfile, direct_boot: bool) {
        self.profile = profile;
        self.vram.fill(0);
        self.cram.fill(0);
        self.regs = if direct_boot && !profile.is_sg1000() {
            // Standard SMS/GG post-boot register defaults (Mode 4 enabled, standard tables, R10=0xFF).
            [
                0x36, // R0: Mode 4 (M4=1), M2=1, left-col blank off/on configured by game
                0x80, // R1: Display off initially until game enables bit 6
                0xFF, // R2: Name table at $3800
                0xFF, // R3: Color table (unused in Mode 4)
                0xFF, // R4: Pattern table (unused in Mode 4)
                0xFF, // R5: SAT at $3F00
                0xFB, // R6: Sprite pattern base $0000
                0x00, // R7: Backdrop color 0
                0x00, // R8: H-scroll = 0
                0x00, // R9: V-scroll = 0
                0xFF, // R10: Line counter = 255
            ]
        } else {
            [
                0x00, 0x00, 0x0E, 0x00, 0x00, 0x7E, 0x00, 0x00, 0x00, 0x00, 0xFF,
            ]
        };
        self.status = 0;
        self.addr_reg = 0;
        self.code_reg = 0;
        self.ctrl_latch = false;
        self.ctrl_latch_byte = 0;
        self.read_buffer = 0;
        self.gg_cram_latch = 0;
        self.v_scroll_latch = 0;
        self.line_counter = self.regs[10];
        self.line_irq_pending = false;
        self.h_counter_latch = 0;
        self.scanline = 0;
        self.line_cycle = 0;
        self.frame_count = 0;
        self.active_height = 192;
        self.rebuild_palette_cache();
        self.clear_framebuffer_black();
    }

    /// Recomputes the 32-entry RGBA8888 Mode 4 palette cache from CRAM and `gg_lcd_cc`.
    pub fn rebuild_palette_cache(&mut self) {
        if self.profile.is_game_gear() {
            let lut = GgColorLut::global();
            for i in 0..32usize {
                let raw12 = u16::from_le_bytes([self.cram[i * 2], self.cram[i * 2 + 1]]) & 0x0FFF;
                self.cached_palette[i] = lut.lookup(raw12, self.gg_lcd_cc);
            }
        } else {
            for i in 0..32usize {
                self.cached_palette[i] = SMS_CRAM_LUT[usize::from(self.cram[i] & 0x3F)];
            }
        }
    }

    #[inline]
    fn update_palette_entry(&mut self, index: usize) {
        let idx = index & 0x1F;
        if self.profile.is_game_gear() {
            let raw12 = u16::from_le_bytes([self.cram[idx * 2], self.cram[idx * 2 + 1]]) & 0x0FFF;
            self.cached_palette[idx] = GgColorLut::global().lookup(raw12, self.gg_lcd_cc);
        } else {
            self.cached_palette[idx] = SMS_CRAM_LUT[usize::from(self.cram[idx] & 0x3F)];
        }
    }

    /// Updates Game Gear LCD color correction flag and refreshes palette cache immediately.
    pub fn set_gg_lcd_cc(&mut self, enabled: bool) {
        if self.gg_lcd_cc != enabled {
            self.gg_lcd_cc = enabled;
            self.rebuild_palette_cache();
        }
    }

    /// Clears the internal RGBA framebuffer to opaque black.
    pub fn clear_framebuffer_black(&mut self) {
        for px in self.framebuffer.chunks_exact_mut(4) {
            px[0] = 0;
            px[1] = 0;
            px[2] = 0;
            px[3] = 0xFF;
        }
    }

    /// Returns the decoded current display mode from `R0` and `R1`.
    #[inline]
    pub const fn mode(&self) -> VdpMode {
        let m4 = (self.regs[0] & 0x04) != 0 && !self.profile.is_sg1000();
        let m2 = (self.regs[0] & 0x02) != 0;
        let m1 = (self.regs[1] & 0x10) != 0;
        let m3 = (self.regs[1] & 0x08) != 0;

        if m4 {
            if m2 && m1 && !m3 {
                VdpMode::Mode4_224
            } else if m2 && m3 && !m1 {
                VdpMode::Mode4_240
            } else {
                VdpMode::Mode4_192
            }
        } else if m1 && !m2 && !m3 {
            VdpMode::TmsMode0Text
        } else if m3 && !m1 && !m2 {
            VdpMode::TmsMode3Multicolor
        } else if m2 && !m1 && !m3 {
            VdpMode::TmsMode2Graphics2
        } else {
            VdpMode::TmsMode1Graphics1
        }
    }

    /// Returns `true` when either VBlank IRQ (`VINT`) or Line IRQ (`HINT`) is asserted and enabled.
    #[inline(always)]
    pub const fn irq_pending(&self) -> bool {
        let vint = (self.status & 0x80) != 0 && (self.regs[1] & 0x20) != 0;
        let hint = self.line_irq_pending && (self.regs[0] & 0x10) != 0;
        vint || hint
    }

    /// Returns the presented output dimensions `(width, height)` for the current profile & mode.
    #[inline]
    pub const fn output_dimensions(&self) -> (u16, u16) {
        if self.profile.is_game_gear() {
            (GG_DISPLAY_WIDTH as u16, GG_DISPLAY_HEIGHT as u16)
        } else {
            (SMS_DISPLAY_MAX_WIDTH as u16, self.active_height)
        }
    }

    /// Raw internal `256 × 240` RGBA8888 canvas slice.
    #[inline]
    pub fn raw_framebuffer(&self) -> &[u8] {
        &self.framebuffer
    }

    /// Copies the active frame (`256×192/224/240` for SMS/SG-1000, or `160×144` centered crop at
    /// `(48, 24)` for Game Gear) into `dst` with row stride `dst_stride`.
    pub fn copy_output_frame(&self, dst: &mut [u8], dst_stride: usize) {
        if self.profile.is_game_gear() {
            let src_stride = SMS_DISPLAY_MAX_WIDTH * 4;
            let row_bytes = GG_DISPLAY_WIDTH * 4;
            for y in 0..GG_DISPLAY_HEIGHT {
                let src_off = (GG_VIEWPORT_Y + y) * src_stride + GG_VIEWPORT_X * 4;
                let dst_off = y * dst_stride;
                if dst_off + row_bytes <= dst.len() {
                    dst[dst_off..dst_off + row_bytes]
                        .copy_from_slice(&self.framebuffer[src_off..src_off + row_bytes]);
                }
            }
        } else {
            let h = usize::from(self.active_height).min(SMS_DISPLAY_MAX_HEIGHT);
            let row_bytes = SMS_DISPLAY_MAX_WIDTH * 4;
            if dst_stride == row_bytes && h * row_bytes <= dst.len() {
                dst[..h * row_bytes].copy_from_slice(&self.framebuffer[..h * row_bytes]);
            } else {
                for y in 0..h {
                    let src_off = y * row_bytes;
                    let dst_off = y * dst_stride;
                    if dst_off + row_bytes <= dst.len() {
                        dst[dst_off..dst_off + row_bytes]
                            .copy_from_slice(&self.framebuffer[src_off..src_off + row_bytes]);
                    }
                }
            }
        }
    }

    // ========================================================================
    // VDP I/O Ports ($7E V-Counter, $7F H-Counter, $BE Data, $BF Control/Status)
    // ========================================================================

    /// Reads the VDP V-Counter (`$7E`) using exact NTSC/PAL jump tables for 192/224/240-line modes.
    #[inline]
    pub const fn read_v_counter(&self) -> u8 {
        let y = self.scanline;
        if self.profile.is_pal() {
            match self.active_height {
                240 => {
                    if y <= 0x10A {
                        (y & 0xFF) as u8
                    } else {
                        (y - 0x39) as u8
                    }
                }
                224 => {
                    if y <= 0x102 {
                        (y & 0xFF) as u8
                    } else {
                        (y - 0x39) as u8
                    }
                }
                _ => {
                    // PAL 192-line: 0x00..=0xF2 (0..=242), then 0xBA..=0xFF (243..=312)
                    if y <= 0xF2 {
                        y as u8
                    } else {
                        (y - 0x39) as u8
                    }
                }
            }
        } else {
            match self.active_height {
                224 | 240 => {
                    // NTSC 224-line: 0x00..=0xEA (0..=234), then 0xE5..=0xFF (235..=261)
                    if y <= 0xEA {
                        y as u8
                    } else {
                        (y - 6) as u8
                    }
                }
                _ => {
                    // NTSC 192-line: 0x00..=0xDA (0..=218), then 0xD5..=0xFF (219..=261)
                    if y <= 0xDA {
                        y as u8
                    } else {
                        (y - 6) as u8
                    }
                }
            }
        }
    }

    /// Computes live 8-bit H-counter value from current scanline Z80 cycle (`0..228`).
    #[inline]
    pub const fn compute_live_h_counter(&self) -> u8 {
        // 228 Z80 cycles = 342 dot clocks; H-counter increments every 2 dot clocks (171 steps).
        let clamped = if self.line_cycle >= SMS_Z80_CYCLES_PER_LINE {
            SMS_Z80_CYCLES_PER_LINE - 1
        } else {
            self.line_cycle
        };
        let dot = (clamped * 342) / SMS_Z80_CYCLES_PER_LINE;
        let step = dot >> 1; // 0..170
        if step <= 0x93 {
            step as u8
        } else {
            // Jump from 0x93 to 0xE9..0xFF during HBlank/sync
            (step + 0x55) as u8
        }
    }

    /// Latches the current H-counter (triggered on TH pin `1 -> 0` edge).
    #[inline]
    pub fn latch_h_counter(&mut self) {
        self.h_counter_latch = self.compute_live_h_counter();
    }

    /// Reads the latched VDP H-Counter (`$7F`).
    #[inline]
    pub const fn read_h_counter(&self) -> u8 {
        self.h_counter_latch
    }

    /// Reads the VDP Data Port (`$BE`): returns buffered byte, then prefetches next VRAM byte.
    pub fn read_data(&mut self) -> u8 {
        self.ctrl_latch = false;
        let val = self.read_buffer;
        let idx = usize::from(self.addr_reg & 0x3FFF);
        self.read_buffer = self.vram[idx];
        self.addr_reg = (self.addr_reg + 1) & 0x3FFF;
        val
    }

    /// Writes the VDP Data Port (`$BE`) to VRAM or CRAM.
    /// Returns `Some(vram_addr)` when VRAM was modified (for dirty-page tracking).
    pub fn write_data(&mut self, val: u8) -> Option<usize> {
        self.ctrl_latch = false;
        self.read_buffer = val;
        let addr = usize::from(self.addr_reg & 0x3FFF);
        self.addr_reg = (self.addr_reg + 1) & 0x3FFF;

        if self.code_reg == 3 {
            if self.profile.is_game_gear() {
                if (addr & 1) == 0 {
                    // Game Gear 12-bit CRAM: even byte latches without modifying CRAM yet.
                    self.gg_cram_latch = val;
                } else {
                    let base = addr & 0x3E;
                    self.cram[base] = self.gg_cram_latch;
                    self.cram[base + 1] = val & 0x0F;
                    self.update_palette_entry(base >> 1);
                }
            } else {
                let idx = addr & 0x1F;
                self.cram[idx] = val & 0x3F;
                self.update_palette_entry(idx);
            }
            None
        } else {
            self.vram[addr] = val;
            Some(addr)
        }
    }

    /// Reads the VDP Status Port (`$BF`), clearing `VINT`, `OVR`, `COL`, `HINT`, and control latch.
    pub fn read_status(&mut self) -> u8 {
        self.ctrl_latch = false;
        let out = self.status;
        self.status = 0;
        self.line_irq_pending = false;
        out
    }

    /// Side-effect-free peek of status register for debugger.
    #[inline]
    pub const fn peek_status(&self) -> u8 {
        self.status
    }

    /// Writes the VDP Control Port (`$BF`) (2-byte address/code/register latch protocol).
    pub fn write_control(&mut self, val: u8) {
        if !self.ctrl_latch {
            self.ctrl_latch_byte = val;
            self.addr_reg = (self.addr_reg & 0x3F00) | u16::from(val);
            self.ctrl_latch = true;
        } else {
            self.addr_reg = (u16::from(val & 0x3F) << 8) | u16::from(self.ctrl_latch_byte);
            self.code_reg = (val >> 6) & 0x03;
            self.ctrl_latch = false;

            match self.code_reg {
                0 => {
                    // Code 0: VRAM Read — immediate prefetch + address increment.
                    let idx = usize::from(self.addr_reg & 0x3FFF);
                    self.read_buffer = self.vram[idx];
                    self.addr_reg = (self.addr_reg + 1) & 0x3FFF;
                }
                2 => {
                    // Code 2: VDP Register Write (`R0..=R10` on SMS/GG, `R0..=R7` on SG-1000 TMS9918A).
                    let reg = usize::from(val & if self.profile.is_sg1000() { 0x07 } else { 0x0F });
                    if reg < self.regs.len() {
                        self.regs[reg] = self.ctrl_latch_byte;
                        if reg == 0 || reg == 1 {
                            self.active_height = self.mode().active_height();
                        }
                    }
                }
                _ => {}
            }
        }
    }

    // ========================================================================
    // Scanline Timing & Rasterization
    // ========================================================================

    /// Advances the VDP through one complete scanline (`self.scanline`) and increments to the next.
    ///
    /// Returns `true` when the frame wraps around back to scanline `0`.
    pub fn end_scanline(&mut self) -> bool {
        let y = self.scanline;
        let mode = self.mode();
        self.active_height = mode.active_height();

        if y == 0 {
            // Mode 4 latches V-scroll (R9) once at the start of active display.
            self.v_scroll_latch = self.regs[9];
        }

        // Render active display scanline (and always evaluate sprite OVR/COL flags).
        if y < self.active_height {
            if mode.is_mode4() {
                self.render_mode4_scanline(usize::from(y), mode);
            } else {
                self.render_tms_scanline(usize::from(y), mode);
            }
        }

        // HINT line counter behavior:
        // Decrements on scanlines 0..=active_height (active lines + first bottom-border line),
        // reloads with R10 on underflow (triggering HINT) and on all lines outside 0..=active_height.
        if y <= self.active_height {
            if self.line_counter == 0 {
                self.line_counter = self.regs[10];
                self.line_irq_pending = true;
            } else {
                self.line_counter -= 1;
            }
        } else {
            self.line_counter = self.regs[10];
        }

        // Raise VBlank VINT flag upon entering VBlank (after last active line finishes).
        if y == self.active_height {
            self.status |= 0x80;
        }

        // Advance to next scanline.
        let total_lines = self.profile.total_scanlines();
        self.scanline += 1;
        if self.scanline >= total_lines {
            self.scanline = 0;
            self.frame_count = self.frame_count.wrapping_add(1);
            true
        } else {
            false
        }
    }

    // ========================================================================
    // Sega Mode 4 Scanline Renderer (192 / 224 / 240 lines)
    // ========================================================================

    fn render_mode4_scanline(&mut self, y: usize, mode: VdpMode) {
        let row_base = y * SMS_DISPLAY_MAX_WIDTH * 4;
        let backdrop = self.cached_palette[16 + usize::from(self.regs[7] & 0x0F)];

        // Display blanking (`R1` bit 6 = 0): entire scanline renders as backdrop color.
        // Hardware still scans SAT Y-table for sprite overflow (OVR), while suppressing COL.
        if (self.regs[1] & 0x40) == 0 {
            self.eval_mode4_sprite_overflow_only(y, mode);
            if self.present_video {
                let row = &mut self.framebuffer[row_base..row_base + SMS_DISPLAY_MAX_WIDTH * 4];
                for px in row.chunks_exact_mut(4) {
                    px.copy_from_slice(&backdrop);
                }
            }
            return;
        }

        // 1. Evaluate Mode 4 sprites (64 entries in SAT) first for accurate OVR & COL flags.
        let mut sp_pixels = [0u8; 256];
        self.eval_mode4_sprites(y, mode, &mut sp_pixels);

        if !self.present_video {
            return;
        }

        // 2. Render Mode 4 background tilemap into stack buffers (`bg_pal_idx`, `bg_prio`).
        let mut bg_pal_idx = [0u8; 256];
        let mut bg_raw_color = [0u8; 256];
        let mut bg_prio = [false; 256];

        let (name_base, map_height_px) = match mode {
            VdpMode::Mode4_224 | VdpMode::Mode4_240 => {
                // SMS2 224/240-line name table: ((R2 & 0x0C) << 10) | 0x0700, 32×32 tiles (256 px)
                (
                    ((usize::from(self.regs[2] & 0x0C)) << 10) | 0x0700,
                    256usize,
                )
            }
            _ => {
                // Standard 192-line name table: (R2 & 0x0E) << 10, 32×28 tiles (224 px)
                ((usize::from(self.regs[2] & 0x0E)) << 10, 224usize)
            }
        };

        let h_scroll_lock = (self.regs[0] & 0x40) != 0 && y < 16;
        let h_scroll = if h_scroll_lock { 0u8 } else { self.regs[8] };
        let v_scroll_lock_en = (self.regs[0] & 0x80) != 0;
        let v_scroll_active = usize::from(self.v_scroll_latch);

        // Compute both scrolled and locked Y coordinates once per scanline.
        // In 192-line mode (28 rows = 224 px):
        // - R9 < 224 wraps cleanly at 224 (`0..223`).
        // - R9 >= 224 (`224..255`) counts through rows 28..31 and wraps at 256 -> 0 (hardware quirk).
        let y_sum = y + v_scroll_active;
        let y_scrolled = if map_height_px == 256 {
            y_sum & 255
        } else if v_scroll_active >= 224 {
            if y_sum >= 256 {
                y_sum - 256
            } else {
                y_sum
            }
        } else if y_sum >= 224 {
            y_sum - 224
        } else {
            y_sum
        };
        let y_locked = if map_height_px == 256 {
            y & 255
        } else if y >= 224 {
            y - 224
        } else {
            y
        };

        let coarse_x_start = usize::from((32u8.wrapping_sub(h_scroll >> 3)) & 31);
        let fine_x = usize::from(h_scroll & 7);

        // Render 32 (or 33 when fine_x != 0) tile columns cleanly without per-pixel division.
        let mut screen_col = 0usize;
        while screen_col < 32 {
            let screen_x_start = screen_col * 8 + fine_x;
            if screen_x_start >= 256 {
                break;
            }
            let tile_col = (coarse_x_start + screen_col) & 31;
            let eff_y = if v_scroll_lock_en && screen_col >= 24 {
                y_locked
            } else {
                y_scrolled
            };
            let tile_row = eff_y >> 3;
            let fine_y = eff_y & 7;

            let entry_addr = (name_base + (tile_row * 32 + tile_col) * 2) & 0x3FFF;
            let word = u16::from_le_bytes([self.vram[entry_addr], self.vram[entry_addr + 1]]);
            let pattern = usize::from(word & 0x01FF);
            let h_flip = (word & 0x0200) != 0;
            let v_flip = (word & 0x0400) != 0;
            let pal_base = if (word & 0x0800) != 0 { 16u8 } else { 0u8 };
            let prio = (word & 0x1000) != 0;

            let py = if v_flip { 7 - fine_y } else { fine_y };
            let paddr = (pattern * 32 + py * 4) & 0x3FFF;
            let bp0 = self.vram[paddr];
            let bp1 = self.vram[paddr + 1];
            let bp2 = self.vram[paddr + 2];
            let bp3 = self.vram[paddr + 3];

            let max_px = (256 - screen_x_start).min(8);
            for px in 0..max_px {
                let bit = if h_flip { px } else { 7 - px };
                let c = ((bp0 >> bit) & 1)
                    | (((bp1 >> bit) & 1) << 1)
                    | (((bp2 >> bit) & 1) << 2)
                    | (((bp3 >> bit) & 1) << 3);
                let sx = screen_x_start + px;
                bg_raw_color[sx] = c;
                bg_pal_idx[sx] = pal_base + c;
                bg_prio[sx] = prio;
            }
            screen_col += 1;
        }

        // Handle leading fine_x wrap-around pixels (`0..fine_x`) from previous tile column.
        if fine_x > 0 {
            let tile_col = (coarse_x_start + 31) & 31;
            let eff_y = y_scrolled;
            let tile_row = eff_y >> 3;
            let fine_y = eff_y & 7;
            let entry_addr = (name_base + (tile_row * 32 + tile_col) * 2) & 0x3FFF;
            let word = u16::from_le_bytes([self.vram[entry_addr], self.vram[entry_addr + 1]]);
            let pattern = usize::from(word & 0x01FF);
            let h_flip = (word & 0x0200) != 0;
            let v_flip = (word & 0x0400) != 0;
            let pal_base = if (word & 0x0800) != 0 { 16u8 } else { 0u8 };
            let prio = (word & 0x1000) != 0;

            let py = if v_flip { 7 - fine_y } else { fine_y };
            let paddr = (pattern * 32 + py * 4) & 0x3FFF;
            let bp0 = self.vram[paddr];
            let bp1 = self.vram[paddr + 1];
            let bp2 = self.vram[paddr + 2];
            let bp3 = self.vram[paddr + 3];

            for sx in 0..fine_x {
                let px = 8 - fine_x + sx;
                let bit = if h_flip { px } else { 7 - px };
                let c = ((bp0 >> bit) & 1)
                    | (((bp1 >> bit) & 1) << 1)
                    | (((bp2 >> bit) & 1) << 2)
                    | (((bp3 >> bit) & 1) << 3);
                bg_raw_color[sx] = c;
                bg_pal_idx[sx] = pal_base + c;
                bg_prio[sx] = prio;
            }
        }

        // 3. Composite background + sprites + left-column-0 blanking (`R0` bit 5).
        let left_blank = (self.regs[0] & 0x20) != 0;
        let row = &mut self.framebuffer[row_base..row_base + SMS_DISPLAY_MAX_WIDTH * 4];
        for x in 0..256usize {
            let rgba = if left_blank && x < 8 {
                backdrop
            } else {
                let sp = sp_pixels[x];
                if sp != 0 && !(bg_prio[x] && bg_raw_color[x] != 0) {
                    self.cached_palette[16 + usize::from(sp)]
                } else {
                    self.cached_palette[usize::from(bg_pal_idx[x])]
                }
            };
            let dst = x * 4;
            row[dst..dst + 4].copy_from_slice(&rgba);
        }
    }

    /// Evaluates SAT Y-coordinates for Mode 4 sprite overflow (`OVR`) when display is blanked.
    fn eval_mode4_sprite_overflow_only(&mut self, y: usize, mode: VdpMode) {
        let sat_base = (usize::from(self.regs[5] & 0x7E)) << 7;
        let tall = (self.regs[1] & 0x02) != 0;
        let zoom = (self.regs[1] & 0x01) != 0;
        let base_h: u8 = if tall { 16 } else { 8 };
        let eff_h: u8 = if zoom { base_h * 2 } else { base_h };
        let stop_at_d0 = matches!(mode, VdpMode::Mode4_192);
        let mut active_count = 0usize;

        for i in 0..64usize {
            let y_raw = self.vram[(sat_base + i) & 0x3FFF];
            if stop_at_d0 && y_raw == 0xD0 {
                break;
            }
            let diff = (y as u8).wrapping_sub(y_raw.wrapping_add(1));
            if diff < eff_h {
                if active_count >= 8 {
                    self.status |= 0x40;
                    break;
                }
                active_count += 1;
            }
        }
    }

    /// Evaluates Mode 4 sprites for scanline `y`, updating `OVR`/`COL` status bits and `sp_pixels`.
    fn eval_mode4_sprites(&mut self, y: usize, mode: VdpMode, sp_pixels: &mut [u8; 256]) {
        let sat_base = (usize::from(self.regs[5] & 0x7E)) << 7;
        let tile_base = if (self.regs[6] & 0x04) != 0 {
            256usize
        } else {
            0usize
        };
        let tall = (self.regs[1] & 0x02) != 0;
        let zoom = (self.regs[1] & 0x01) != 0;
        let base_h: u8 = if tall { 16 } else { 8 };
        let eff_h: u8 = if zoom { base_h * 2 } else { base_h };
        let eff_w: i32 = if zoom { 16 } else { 8 };
        let x_shift: i32 = if (self.regs[0] & 0x08) != 0 { -8 } else { 0 };
        let stop_at_d0 = matches!(mode, VdpMode::Mode4_192);

        let mut active_indices = [0u8; 64];
        let mut active_rows = [0u8; 64];
        let mut active_count = 0usize;
        let max_sprites = if self.sprite_limit { 8 } else { 64 };

        for i in 0..64usize {
            let y_raw = self.vram[(sat_base + i) & 0x3FFF];
            if stop_at_d0 && y_raw == 0xD0 {
                break;
            }
            // Hardware Y starts at y_raw + 1 (wrapping mod 256 so 0xFF starts at scanline 0).
            let diff = (y as u8).wrapping_sub(y_raw.wrapping_add(1));
            if diff < eff_h {
                if active_count >= 8 {
                    self.status |= 0x40; // Sprite overflow flag (always reflects >8 hardware limit)
                }
                if active_count < max_sprites {
                    active_indices[active_count] = i as u8;
                    active_rows[active_count] = if zoom { diff >> 1 } else { diff };
                    active_count += 1;
                } else {
                    break;
                }
            }
        }

        // Draw active sprites in ascending index order (lower index = higher priority).
        for s in 0..active_count {
            let idx = usize::from(active_indices[s]);
            let row = usize::from(active_rows[s]);
            let xn_base = (sat_base + 0x80 + idx * 2) & 0x3FFF;
            let sx = i32::from(self.vram[xn_base]) + x_shift;
            let mut tile = usize::from(self.vram[(xn_base + 1) & 0x3FFF]);
            if tall {
                tile &= !1;
                if row >= 8 {
                    tile |= 1;
                }
            }
            let pattern = tile_base + tile;
            let paddr = (pattern * 32 + (row & 7) * 4) & 0x3FFF;
            let bp0 = self.vram[paddr];
            let bp1 = self.vram[paddr + 1];
            let bp2 = self.vram[paddr + 2];
            let bp3 = self.vram[paddr + 3];

            for px in 0..eff_w {
                let screen_x = sx + px;
                if !(0..256).contains(&screen_x) {
                    continue;
                }
                let src_px = if zoom { px >> 1 } else { px };
                let bit = (7 - src_px) as u32;
                let color = ((bp0 >> bit) & 1)
                    | (((bp1 >> bit) & 1) << 1)
                    | (((bp2 >> bit) & 1) << 2)
                    | (((bp3 >> bit) & 1) << 3);
                if color != 0 {
                    let ux = screen_x as usize;
                    if sp_pixels[ux] != 0 {
                        // Hardware only detects collisions among the 8 active hardware sprites.
                        if s < 8 {
                            self.status |= 0x20; // Sprite collision flag
                        }
                    } else {
                        sp_pixels[ux] = color;
                    }
                }
            }
        }
    }

    // ========================================================================
    // Legacy TMS9918A Scanline Renderer (SG-1000 / Mark III Modes 0..3)
    // ========================================================================

    fn render_tms_scanline(&mut self, y: usize, mode: VdpMode) {
        let row_base = y * SMS_DISPLAY_MAX_WIDTH * 4;
        let bd_idx = usize::from(self.regs[7] & 0x0F);
        let backdrop = TMS9918A_PALETTE[bd_idx];

        if (self.regs[1] & 0x40) == 0 {
            if self.present_video {
                let row = &mut self.framebuffer[row_base..row_base + SMS_DISPLAY_MAX_WIDTH * 4];
                for px in row.chunks_exact_mut(4) {
                    px.copy_from_slice(&backdrop);
                }
            }
            return;
        }

        // Evaluate TMS9918A sprites (disabled in Mode 0 Text).
        let mut sp_pixels = [0u8; 256];
        if !matches!(mode, VdpMode::TmsMode0Text) {
            self.eval_tms_sprites(y, &mut sp_pixels);
        }

        if !self.present_video {
            return;
        }

        let mut line_colors = [bd_idx as u8; 256];
        let name_base = (usize::from(self.regs[2] & 0x0F)) << 10;

        match mode {
            VdpMode::TmsMode0Text => {
                // 40×24 text mode: 6×8 characters centered with 8px side borders.
                let pat_base = (usize::from(self.regs[4] & 0x07)) << 11;
                let fg = (self.regs[7] >> 4) & 0x0F;
                let bg = self.regs[7] & 0x0F;
                let fg_eff = if fg == 0 { bg } else { fg };
                let tile_row = y >> 3;
                let fine_y = y & 7;
                for col in 0..40usize {
                    let ch = usize::from(self.vram[(name_base + tile_row * 40 + col) & 0x3FFF]);
                    let bits = self.vram[(pat_base + ch * 8 + fine_y) & 0x3FFF];
                    let x0 = 8 + col * 6;
                    for px in 0..6usize {
                        let c = if ((bits >> (7 - px)) & 1) != 0 {
                            fg_eff
                        } else {
                            bg
                        };
                        line_colors[x0 + px] = c;
                    }
                }
            }
            VdpMode::TmsMode1Graphics1 => {
                let color_base = usize::from(self.regs[3]) << 6;
                let pat_base = (usize::from(self.regs[4] & 0x07)) << 11;
                let tile_row = y >> 3;
                let fine_y = y & 7;
                for col in 0..32usize {
                    let ch = usize::from(self.vram[(name_base + tile_row * 32 + col) & 0x3FFF]);
                    let bits = self.vram[(pat_base + ch * 8 + fine_y) & 0x3FFF];
                    let cbyte = self.vram[(color_base + (ch >> 3)) & 0x3FFF];
                    let fg = (cbyte >> 4) & 0x0F;
                    let bg = cbyte & 0x0F;
                    let x0 = col * 8;
                    for px in 0..8usize {
                        let raw = if ((bits >> (7 - px)) & 1) != 0 {
                            fg
                        } else {
                            bg
                        };
                        line_colors[x0 + px] = if raw == 0 { bd_idx as u8 } else { raw };
                    }
                }
            }
            VdpMode::TmsMode2Graphics2 => {
                let color_base = (usize::from(self.regs[3] & 0x80)) << 6;
                let color_mask = ((usize::from(self.regs[3] & 0x7F)) << 3) | 0x07;
                let pat_base = (usize::from(self.regs[4] & 0x04)) << 11;
                // TI TMS9918A silicon applies R3 lower mask bits to pattern index bits 7..3 too.
                let pat_mask = ((usize::from(self.regs[4] & 0x03)) << 8) | (color_mask & 0xFF);
                let tile_row = y >> 3;
                let fine_y = y & 7;
                let bank = (tile_row >> 3) & 3;
                for col in 0..32usize {
                    let ch = usize::from(self.vram[(name_base + tile_row * 32 + col) & 0x3FFF]);
                    let idx_full = (bank << 8) | ch;
                    let p_idx = idx_full & pat_mask;
                    let c_idx = idx_full & color_mask;
                    let bits = self.vram[(pat_base + p_idx * 8 + fine_y) & 0x3FFF];
                    let cbyte = self.vram[(color_base + c_idx * 8 + fine_y) & 0x3FFF];
                    let fg = (cbyte >> 4) & 0x0F;
                    let bg = cbyte & 0x0F;
                    let x0 = col * 8;
                    for px in 0..8usize {
                        let raw = if ((bits >> (7 - px)) & 1) != 0 {
                            fg
                        } else {
                            bg
                        };
                        line_colors[x0 + px] = if raw == 0 { bd_idx as u8 } else { raw };
                    }
                }
            }
            VdpMode::TmsMode3Multicolor => {
                let pat_base = (usize::from(self.regs[4] & 0x07)) << 11;
                let tile_row = y >> 3;
                let sub_row = (tile_row & 3) * 2 + ((y >> 2) & 1);
                for col in 0..32usize {
                    let ch = usize::from(self.vram[(name_base + tile_row * 32 + col) & 0x3FFF]);
                    let cbyte = self.vram[(pat_base + ch * 8 + sub_row) & 0x3FFF];
                    let left = (cbyte >> 4) & 0x0F;
                    let right = cbyte & 0x0F;
                    let l_eff = if left == 0 { bd_idx as u8 } else { left };
                    let r_eff = if right == 0 { bd_idx as u8 } else { right };
                    let x0 = col * 8;
                    for px in 0..4usize {
                        line_colors[x0 + px] = l_eff;
                        line_colors[x0 + 4 + px] = r_eff;
                    }
                }
            }
            _ => {}
        }

        let row = &mut self.framebuffer[row_base..row_base + SMS_DISPLAY_MAX_WIDTH * 4];
        for x in 0..256usize {
            let sp = sp_pixels[x];
            let c_idx = if sp != 0 { sp } else { line_colors[x] };
            let rgba = TMS9918A_PALETTE[usize::from(c_idx & 0x0F)];
            let dst = x * 4;
            row[dst..dst + 4].copy_from_slice(&rgba);
        }
    }

    fn eval_tms_sprites(&mut self, y: usize, sp_pixels: &mut [u8; 256]) {
        let sat_base = (usize::from(self.regs[5] & 0x7F)) << 7;
        let pat_base = (usize::from(self.regs[6] & 0x07)) << 11;
        let size16 = (self.regs[1] & 0x02) != 0;
        let mag = (self.regs[1] & 0x01) != 0;
        let base_dim: u8 = if size16 { 16 } else { 8 };
        let eff_dim: u8 = if mag { base_dim * 2 } else { base_dim };

        let mut active_indices = [0u8; 32];
        let mut active_rows = [0u8; 32];
        let mut active_count = 0usize;
        let max_sprites = if self.sprite_limit { 4 } else { 32 };
        let mut overflow_recorded = (self.status & 0x40) != 0;

        let mut last_idx = 0u8;
        for i in 0..32usize {
            last_idx = i as u8;
            let y_raw = self.vram[(sat_base + i * 4) & 0x3FFF];
            if y_raw == 0xD0 {
                break;
            }
            let diff = (y as u8).wrapping_sub(y_raw.wrapping_add(1));
            if diff < eff_dim {
                if active_count >= 4 && !overflow_recorded {
                    self.status = (self.status & 0xE0) | 0x40 | (i as u8 & 0x1F);
                    overflow_recorded = true;
                }
                if active_count < max_sprites {
                    active_indices[active_count] = i as u8;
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

        let mut occupied = [false; 256];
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

            let dim = i32::from(eff_dim);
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
                    if occupied[ux] {
                        self.status |= 0x20; // TMS9918A sprite collision (even color 0!)
                    } else {
                        occupied[ux] = true;
                        if color != 0 {
                            sp_pixels[ux] = color;
                        }
                    }
                }
            }
        }
    }

    // ========================================================================
    // Debug Tile Atlas & SaveState Snapshots
    // ========================================================================

    /// Renders all 512 Mode 4 tiles into a `128 × 256` RGBA8888 atlas for `DebugInspector`.
    pub fn render_tile_atlas(&self) -> Vec<u8> {
        let w = 128usize;
        let h = 256usize;
        let mut out = vec![0u8; w * h * 4];
        for tile in 0..512usize {
            let tx = (tile & 15) * 8;
            let ty = (tile >> 4) * 8;
            for py in 0..8usize {
                let paddr = (tile * 32 + py * 4) & 0x3FFF;
                let bp0 = self.vram[paddr];
                let bp1 = self.vram[paddr + 1];
                let bp2 = self.vram[paddr + 2];
                let bp3 = self.vram[paddr + 3];
                for px in 0..8usize {
                    let bit = 7 - px;
                    let c = ((bp0 >> bit) & 1)
                        | (((bp1 >> bit) & 1) << 1)
                        | (((bp2 >> bit) & 1) << 2)
                        | (((bp3 >> bit) & 1) << 3);
                    let rgba = if self.profile.is_sg1000() {
                        TMS9918A_PALETTE[usize::from(c)]
                    } else {
                        self.cached_palette[usize::from(c)]
                    };
                    let off = ((ty + py) * w + (tx + px)) * 4;
                    out[off..off + 4].copy_from_slice(&rgba);
                }
            }
        }
        out
    }

    /// Returns the active 32-entry RGBA8888 palette cache for `DebugInspector`.
    #[inline]
    pub fn cached_palette_rgba(&self) -> &[[u8; 4]; 32] {
        &self.cached_palette
    }

    /// Captures guest-only SaveState snapshot.
    pub fn save_state(&self) -> VdpSaveState {
        VdpSaveState {
            vram: self.vram.to_vec(),
            cram: self.cram.to_vec(),
            regs: self.regs,
            status: self.status,
            addr_reg: self.addr_reg,
            code_reg: self.code_reg,
            ctrl_latch: self.ctrl_latch,
            ctrl_latch_byte: self.ctrl_latch_byte,
            read_buffer: self.read_buffer,
            gg_cram_latch: self.gg_cram_latch,
            v_scroll_latch: self.v_scroll_latch,
            line_counter: self.line_counter,
            line_irq_pending: self.line_irq_pending,
            h_counter_latch: self.h_counter_latch,
            scanline: self.scanline,
            line_cycle: self.line_cycle,
            frame_count: self.frame_count,
            active_height: self.active_height,
            profile: self.profile,
        }
    }

    /// Restores guest-only SaveState snapshot while preserving host visual options (`sprite_limit`, `gg_lcd_cc`).
    pub fn load_state(&mut self, state: VdpSaveState) {
        if state.vram.len() == VRAM_BYTES {
            self.vram.copy_from_slice(&state.vram);
        }
        if state.cram.len() == CRAM_BYTES {
            self.cram.copy_from_slice(&state.cram);
        }
        self.regs = state.regs;
        self.status = state.status;
        self.addr_reg = state.addr_reg;
        self.code_reg = state.code_reg;
        self.ctrl_latch = state.ctrl_latch;
        self.ctrl_latch_byte = state.ctrl_latch_byte;
        self.read_buffer = state.read_buffer;
        self.gg_cram_latch = state.gg_cram_latch;
        self.v_scroll_latch = state.v_scroll_latch;
        self.line_counter = state.line_counter;
        self.line_irq_pending = state.line_irq_pending;
        self.h_counter_latch = state.h_counter_latch;
        self.scanline = state.scanline;
        self.line_cycle = state.line_cycle;
        self.frame_count = state.frame_count;
        self.active_height = state.active_height;
        self.profile = state.profile;
        self.rebuild_palette_cache();
    }
}
