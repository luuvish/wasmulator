// SPDX-License-Identifier: MIT
//! HuC6270 Video Display Controller (VDC):
//! - 64 KiB VRAM (`32,768 × u16`) + 256-word SATB (`64` sprites × 4 words)
//! - Background tilemap (`32×32`, `64×32`, `128×32`, `32×64`, `64×64`, `128×64`)
//! - 64 Sprites (`16×16`..`32×64`, X/Y flip, BG/FG priority, 16-sprite-unit/line limit + toggleable no-limit)
//! - Sprite 0 collision (`CR`) & overflow (`OR`) flags + IRQs
//! - Raster Counter (`RCR`) IRQ + exact mid-frame `BXR`/`BYR` scroll splits
//! - VRAM-to-VRAM DMA (`SOUR`/`DESR`/`LENR`/`DCR`) & VRAM-to-SATB DMA (`DVSSR`) + completion IRQs

use serde::{Deserialize, Serialize};

use crate::profile::PCE_DISPLAY_MAX_WIDTH;

/// VRAM word count (`32,768` 16-bit words = `64 KiB`).
pub const VDC_VRAM_WORDS: usize = 32_768;
/// SATB word count (`256` 16-bit words = `64` sprites × 4 words = `512` bytes).
pub const VDC_SATB_WORDS: usize = 256;
/// Maximum sprites in SATB.
pub const VDC_MAX_SPRITES: usize = 64;
/// Authentic hardware sprite-cell limit per scanline (16 × 16-px units).
pub const VDC_HW_SPRITE_CELL_LIMIT: usize = 16;

/// VDC Status Register (`SR`) bit masks.
pub mod status_bits {
    /// Sprite 0 collision detected.
    pub const CR: u8 = 1 << 0;
    /// More than 16 sprite cells on a scanline (overflow).
    pub const OR: u8 = 1 << 1;
    /// Raster line compare (`RCR`) matched.
    pub const RR: u8 = 1 << 2;
    /// VRAM-to-SATB DMA finished.
    pub const DS: u8 = 1 << 3;
    /// VRAM-to-VRAM DMA finished.
    pub const DV: u8 = 1 << 4;
    /// Vertical Blanking (`VBlank`) started.
    pub const VD: u8 = 1 << 5;
    /// VRAM-to-VRAM DMA currently busy.
    pub const BSY: u8 = 1 << 6;
}

/// VDC Control Register (`R05` `CR`) bit masks.
pub mod cr_bits {
    pub const IRQ_CR: u16 = 1 << 0;
    pub const IRQ_OR: u16 = 1 << 1;
    pub const IRQ_RR: u16 = 1 << 2;
    pub const IRQ_VD: u16 = 1 << 3;
    pub const SPR_ENABLE: u16 = 1 << 6;
    pub const BG_ENABLE: u16 = 1 << 7;
}

/// VDC DMA Control Register (`R0F` `DCR`) bit masks.
pub mod dcr_bits {
    pub const IRQ_SATB_DMA: u16 = 1 << 0;
    pub const IRQ_VRAM_DMA: u16 = 1 << 1;
    pub const SRC_DEC: u16 = 1 << 2;
    pub const DST_DEC: u16 = 1 << 3;
    pub const AUTO_SATB_DMA: u16 = 1 << 4;
}

/// Decoded single pixel output by one HuC6270 VDC for a scanline (consumed by VCE or SGX VPC).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct VdcPixel {
    /// 9-bit VCE palette index (`0..=255` BG, `256..=511` Sprite).
    pub palette_index: u16,
    /// `true` if this pixel came from an opaque sprite.
    pub is_sprite: bool,
    /// `true` if non-transparent (non-zero color index in BG or Sprite).
    pub opaque: bool,
}

/// Serializable HuC6270 VDC state snapshot.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct VdcSaveState {
    pub ar: u8,
    pub status: u8,
    pub regs: [u16; 32],
    pub read_latch: u16,
    pub write_latch_lo: u8,
    pub vram: Vec<u16>,
    pub satb: Vec<u16>,
    pub byr_counter: u16,
    pub byr_dirty: bool,
    pub satb_dma_pending: bool,
    pub satb_dma_cycles_left: u32,
    pub vram_dma_active: bool,
    pub vram_dma_src: u16,
    pub vram_dma_dst: u16,
    pub vram_dma_remaining: u32,
    pub vram_dma_cycle_accum: u32,
    pub vdisplay_active: bool,
    pub active_line: u16,
    pub rcr_counter: u16,
    pub irq_pending: bool,
}

/// Clean-room HuC6270 Video Display Controller (instantiated once for PCE, twice for SuperGrafx).
#[derive(Clone, Debug)]
pub struct Vdc {
    /// Address Register (`AR`, bits `0..=4`).
    pub ar: u8,
    /// Status Register (`SR`, bits `0..=6`).
    pub status: u8,
    /// Register file (`R00..=R1F`).
    pub regs: [u16; 32],
    /// VRAM read buffer prefetched on `MARR` high write and `VRR` high read.
    pub read_latch: u16,
    /// Low byte latch for `VWR` (`R02`) writes.
    pub write_latch_lo: u8,
    /// 64 KiB VRAM (`32,768` 16-bit words).
    pub vram: Vec<u16>,
    /// 512-byte Sprite Attribute Table Buffer (`256` 16-bit words).
    pub satb: [u16; VDC_SATB_WORDS],
    /// Active internal vertical scroll counter (`BYR` latch + per-line increment).
    pub byr_counter: u16,
    /// Set when `BYR` was explicitly written so the next line starts at `byr_counter` without pre-increment.
    pub byr_dirty: bool,
    /// Set when `DVSSR` high byte was written or auto-SATB DMA is enabled.
    pub satb_dma_pending: bool,
    /// Remaining master cycles until an active VRAM-to-SATB DMA completes and raises `DS`.
    pub satb_dma_cycles_left: u32,
    /// True while a VRAM-to-VRAM DMA transfer is in progress (`BSY` bit).
    pub vram_dma_active: bool,
    pub vram_dma_src: u16,
    pub vram_dma_dst: u16,
    pub vram_dma_remaining: u32,
    pub vram_dma_cycle_accum: u32,
    /// Whether the VDC is currently in active vertical display lines.
    pub vdisplay_active: bool,
    /// Current active scanline index (`0..vdw+1`).
    pub active_line: u16,
    /// Current hardware RCR counter (`64` on first active line).
    pub rcr_counter: u16,
    /// True if any enabled VDC interrupt condition is asserted (`IRQ1` output line).
    pub irq_pending: bool,
    /// Runtime display option: enforce 16 sprite cells/scanline (`true`) or no-limit (`false`).
    pub sprite_limit: bool,
    /// Pre-allocated per-scanline pixel buffer (zero hot-loop heap alloc).
    line_buf: [VdcPixel; PCE_DISPLAY_MAX_WIDTH],
    /// Pre-allocated sprite occupancy buffer for Sprite 0 collision detection (`0` = empty, `1` = spr0, `2` = other).
    spr_occ: [u8; PCE_DISPLAY_MAX_WIDTH],
    /// Pre-allocated matched sprite indices for the current scanline.
    line_sprites: [u8; VDC_MAX_SPRITES],
}

impl Default for Vdc {
    fn default() -> Self {
        Self::new()
    }
}

impl Vdc {
    pub fn new() -> Self {
        let mut v = Self {
            ar: 0,
            status: 0,
            regs: [0u16; 32],
            read_latch: 0,
            write_latch_lo: 0,
            vram: vec![0u16; VDC_VRAM_WORDS],
            satb: [0u16; VDC_SATB_WORDS],
            byr_counter: 0,
            byr_dirty: false,
            satb_dma_pending: false,
            satb_dma_cycles_left: 0,
            vram_dma_active: false,
            vram_dma_src: 0,
            vram_dma_dst: 0,
            vram_dma_remaining: 0,
            vram_dma_cycle_accum: 0,
            vdisplay_active: false,
            active_line: 0,
            rcr_counter: 0,
            irq_pending: false,
            sprite_limit: true,
            line_buf: [VdcPixel::default(); PCE_DISPLAY_MAX_WIDTH],
            spr_occ: [0u8; PCE_DISPLAY_MAX_WIDTH],
            line_sprites: [0u8; VDC_MAX_SPRITES],
        };
        v.reset();
        v
    }

    pub fn reset(&mut self) {
        self.ar = 0;
        self.status = 0;
        self.regs.fill(0);
        // Safe power-on display geometry defaults (256x240 active) until guest programs HSR/HDR/VPR/VDR.
        self.regs[0x0A] = 0x0202; // HSR: HSW=2, HDS=2
        self.regs[0x0B] = 0x041F; // HDR: HDW=31 (256 px), HDE=4
        self.regs[0x0C] = 0x0F02; // VPR: VSW=2, VDS=15
        self.regs[0x0D] = 0x00EF; // VDR: VDW=239 (240 lines)
        self.regs[0x0E] = 0x0003; // VCR: 3
        self.read_latch = 0;
        self.write_latch_lo = 0;
        self.vram.fill(0);
        self.satb.fill(0);
        self.byr_counter = 0;
        self.byr_dirty = false;
        self.satb_dma_pending = false;
        self.satb_dma_cycles_left = 0;
        self.vram_dma_active = false;
        self.vram_dma_src = 0;
        self.vram_dma_dst = 0;
        self.vram_dma_remaining = 0;
        self.vram_dma_cycle_accum = 0;
        self.vdisplay_active = false;
        self.active_line = 0;
        self.rcr_counter = 0;
        self.irq_pending = false;
        self.line_buf.fill(VdcPixel::default());
    }

    /// Returns whether this VDC is currently asserting its `IRQ1` output line.
    #[inline]
    pub const fn irq_line(&self) -> bool {
        self.irq_pending
    }

    /// Configured VRAM address auto-increment (`+1`, `+32`, `+64`, or `+128`) from `CR` bits `11..=12`.
    #[inline]
    pub const fn vram_increment(&self) -> u16 {
        match (self.regs[0x05] >> 11) & 0x03 {
            0 => 1,
            1 => 32,
            2 => 64,
            _ => 128,
        }
    }

    /// Configured virtual background map dimensions `(width_tiles, height_tiles)` from `MWR` (`R09`).
    #[inline]
    pub const fn bg_tilemap_size(&self) -> (u16, u16) {
        let mwr = self.regs[0x09];
        let w = match (mwr >> 4) & 0x03 {
            0 => 32,
            1 => 64,
            _ => 128,
        };
        let h = if (mwr & 0x40) != 0 { 64 } else { 32 };
        (w, h)
    }

    /// Active horizontal display width in pixels from `HDR` (`R0B` bits `0..=6`: `(HDW + 1) * 8`).
    #[inline]
    pub const fn display_width_px(&self) -> u16 {
        let hdw = (self.regs[0x0B] & 0x7F) + 1;
        let px = hdw.saturating_mul(8);
        if px > PCE_DISPLAY_MAX_WIDTH as u16 {
            PCE_DISPLAY_MAX_WIDTH as u16
        } else if px < 8 {
            256
        } else {
            px
        }
    }

    /// Vertical display start scanline (`VSW + VDS + 2`) clamped to sane frame bounds.
    #[inline]
    pub const fn v_display_start(&self) -> u16 {
        let vsw = self.regs[0x0C] & 0x1F;
        let vds = (self.regs[0x0C] >> 8) & 0xFF;
        let start = vsw + vds + 2;
        if start > 48 {
            19
        } else {
            start
        }
    }

    /// Active vertical display height in scanlines from `VDR` (`R0D` bits `0..=8`: `VDW + 1`, clamped `224..=242`).
    #[inline]
    pub const fn display_height_px(&self) -> u16 {
        let vdw = (self.regs[0x0D] & 0x01FF) + 1;
        if vdw > 242 {
            242
        } else if vdw < 16 {
            224
        } else {
            vdw
        }
    }

    /// Number of active display scanlines actually rendered (`(VDW + 1).min(242)`).
    #[inline]
    pub const fn active_display_lines(&self) -> u16 {
        let vdw = (self.regs[0x0D] & 0x01FF) + 1;
        if vdw > 242 {
            242
        } else {
            vdw
        }
    }

    /// CPU read from VDC port (`offset & 3`: 0 = Status, 2 = Data Lo, 3 = Data Hi).
    #[inline]
    pub fn read(&mut self, offset: u16) -> u8 {
        match offset & 0x03 {
            0 => {
                let mut sr = self.status & 0x3F;
                if self.vram_dma_active || self.satb_dma_cycles_left > 0 {
                    sr |= status_bits::BSY;
                }
                // Reading Status Register clears all latched IRQ flags and releases IRQ1.
                self.status &= !0x3F;
                self.irq_pending = false;
                sr
            }
            1 => 0x00,
            2 => (self.read_latch & 0x00FF) as u8,
            _ => {
                let hi = (self.read_latch >> 8) as u8;
                if self.ar == 0x02 {
                    // `MARR` (`R01`) already points to the next VRAM word after the initial
                    // prefetch on `MARR` high-byte write (or prior `VRR` high-byte read).
                    // Fetch `VRAM[MARR]` into `read_latch` first, then advance `MARR += inc`.
                    let next_addr = (self.regs[0x01] & 0x7FFF) as usize;
                    self.read_latch = self.vram[next_addr];
                    let inc = self.vram_increment();
                    self.regs[0x01] = self.regs[0x01].wrapping_add(inc);
                }
                hi
            }
        }
    }

    /// Side-effect-free peek for debugger inspection.
    #[inline]
    pub fn peek(&self, offset: u16) -> u8 {
        match offset & 0x03 {
            0 => {
                let mut sr = self.status & 0x3F;
                if self.vram_dma_active || self.satb_dma_cycles_left > 0 {
                    sr |= status_bits::BSY;
                }
                sr
            }
            1 => 0x00,
            2 => (self.read_latch & 0x00FF) as u8,
            _ => (self.read_latch >> 8) as u8,
        }
    }

    /// CPU write to VDC port (`offset & 3`: 0 = AR, 2 = Data Lo, 3 = Data Hi).
    #[inline]
    pub fn write(&mut self, offset: u16, val: u8) {
        match offset & 0x03 {
            0 => {
                self.ar = val & 0x1F;
            }
            1 => {}
            2 => {
                let reg = self.ar as usize;
                if reg == 0x02 {
                    self.write_latch_lo = val;
                } else {
                    self.regs[reg] = (self.regs[reg] & 0xFF00) | u16::from(val);
                    if reg == 0x08 {
                        self.byr_counter = self.regs[0x08] & 0x01FF;
                        self.byr_dirty = true;
                    }
                }
            }
            _ => {
                let reg = self.ar as usize;
                if reg == 0x02 {
                    let word = u16::from_le_bytes([self.write_latch_lo, val]);
                    let addr = (self.regs[0x00] & 0x7FFF) as usize;
                    self.vram[addr] = word;
                    self.regs[0x00] = self.regs[0x00].wrapping_add(self.vram_increment());
                } else {
                    self.regs[reg] = (self.regs[reg] & 0x00FF) | (u16::from(val) << 8);
                    match reg {
                        0x01 => {
                            // MARR high byte write immediately prefetches VRAM[MARR] and increments MARR!
                            let addr = (self.regs[0x01] & 0x7FFF) as usize;
                            self.read_latch = self.vram[addr];
                            self.regs[0x01] = self.regs[0x01].wrapping_add(self.vram_increment());
                        }
                        0x08 => {
                            // BYR write latches internal vertical scroll counter immediately for mid-frame splits.
                            self.byr_counter = self.regs[0x08] & 0x01FF;
                            self.byr_dirty = true;
                        }
                        0x12 => {
                            // LENR high byte write triggers VRAM-to-VRAM DMA (`LENR + 1` words).
                            self.start_vram_dma();
                        }
                        0x13 => {
                            // DVSSR high byte write requests VRAM-to-SATB DMA on next VBlank.
                            self.satb_dma_pending = true;
                        }
                        _ => {}
                    }
                }
            }
        }
    }

    /// Initiates a VRAM-to-VRAM DMA transfer (`SOUR -> DESR`, `LENR + 1` words).
    fn start_vram_dma(&mut self) {
        self.vram_dma_src = self.regs[0x10];
        self.vram_dma_dst = self.regs[0x11];
        self.vram_dma_remaining = u32::from(self.regs[0x12]) + 1;
        self.vram_dma_cycle_accum = 0;
        self.vram_dma_active = true;
    }

    /// Advances active VRAM-to-VRAM and VRAM-to-SATB DMAs by `master_cycles`.
    #[inline]
    pub fn tick_dma(&mut self, master_cycles: u32) {
        if self.satb_dma_cycles_left > 0 {
            if master_cycles >= self.satb_dma_cycles_left {
                self.satb_dma_cycles_left = 0;
                self.status |= status_bits::DS;
                if (self.regs[0x0F] & dcr_bits::IRQ_SATB_DMA) != 0 {
                    self.irq_pending = true;
                }
            } else {
                self.satb_dma_cycles_left -= master_cycles;
            }
        }

        if !self.vram_dma_active {
            return;
        }
        // When VBlank OR both BG and SPR are disabled (e.g. SuperGrafx offscreen VDC buffer clear),
        // VRAM-to-VRAM DMA gets full VRAM bandwidth (2 master clocks/word); during active display
        // with BG/SPR enabled, DMA runs during HBlank/free slots (~16 master clocks/word).
        let display_on = (self.regs[0x05] & (cr_bits::BG_ENABLE | cr_bits::SPR_ENABLE)) != 0;
        let cycles_per_word = if self.vdisplay_active && display_on {
            16
        } else {
            2
        };
        self.vram_dma_cycle_accum += master_cycles;
        let words = (self.vram_dma_cycle_accum / cycles_per_word).min(self.vram_dma_remaining);
        if words == 0 {
            return;
        }
        self.vram_dma_cycle_accum -= words * cycles_per_word;

        let dcr = self.regs[0x0F];
        let src_step: u16 = if (dcr & dcr_bits::SRC_DEC) != 0 {
            0xFFFF
        } else {
            1
        };
        let dst_step: u16 = if (dcr & dcr_bits::DST_DEC) != 0 {
            0xFFFF
        } else {
            1
        };

        for _ in 0..words {
            let val = self.vram[(self.vram_dma_src & 0x7FFF) as usize];
            self.vram[(self.vram_dma_dst & 0x7FFF) as usize] = val;
            self.vram_dma_src = self.vram_dma_src.wrapping_add(src_step);
            self.vram_dma_dst = self.vram_dma_dst.wrapping_add(dst_step);
        }

        self.regs[0x10] = self.vram_dma_src;
        self.regs[0x11] = self.vram_dma_dst;
        self.vram_dma_remaining -= words;
        if self.vram_dma_remaining == 0 {
            self.regs[0x12] = 0xFFFF;
            self.vram_dma_active = false;
            self.status |= status_bits::DV;
            if (dcr & dcr_bits::IRQ_VRAM_DMA) != 0 {
                self.irq_pending = true;
            }
        } else {
            self.regs[0x12] = (self.vram_dma_remaining - 1) as u16;
        }
    }

    /// Executes VRAM-to-SATB DMA copy (256 words from `DVSSR`) and schedules `DS` IRQ completion.
    fn execute_satb_dma(&mut self) {
        let base = self.regs[0x13];
        for i in 0..VDC_SATB_WORDS {
            let src = base.wrapping_add(i as u16) & 0x7FFF;
            self.satb[i] = self.vram[src as usize];
        }
        self.satb_dma_pending = false;
        // Authentic 256-word SATB DMA takes ~1024 master clocks (~0.75 scanline).
        self.satb_dma_cycles_left = 1024;
    }

    /// Begins a scanline (`scanline` in `0..total_lines`), updating `RCR` compare, `VBlank` IRQ,
    /// `BYR` scroll counter, and VRAM-to-SATB DMA.
    ///
    /// Returns `Some(active_y)` if this scanline is inside the active vertical display window.
    pub fn begin_scanline(&mut self, scanline: u16) -> Option<u16> {
        let v_start = self.v_display_start();
        let v_lines = self.active_display_lines();
        let v_end = v_start.saturating_add(v_lines);

        if scanline == v_start {
            self.vdisplay_active = true;
            self.active_line = 0;
            self.rcr_counter = 64;
            self.byr_counter = self.regs[0x08] & 0x01FF;
            self.byr_dirty = false;
        } else if scanline > v_start && scanline < v_end {
            self.vdisplay_active = true;
            self.active_line = scanline - v_start;
            self.rcr_counter = 64 + self.active_line;
            if self.byr_dirty {
                self.byr_dirty = false;
            } else {
                self.byr_counter = self.byr_counter.wrapping_add(1) & 0x01FF;
            }
        } else {
            let was_active = self.vdisplay_active;
            self.vdisplay_active = false;
            if scanline == v_end || (was_active && scanline >= v_end) {
                self.rcr_counter = 64 + v_lines;
                // Entering VBlank: latch VD flag & assert IRQ1 if enabled.
                self.status |= status_bits::VD;
                if (self.regs[0x05] & cr_bits::IRQ_VD) != 0 {
                    self.irq_pending = true;
                }
                // Run VRAM-to-SATB DMA if requested or Auto-SATB is enabled.
                if self.satb_dma_pending || (self.regs[0x0F] & dcr_bits::AUTO_SATB_DMA) != 0 {
                    self.execute_satb_dma();
                }
            } else if scanline > v_end {
                self.rcr_counter = 64 + (scanline - v_start);
            } else {
                // Pre-active lines before v_start (`rcr_counter` counts up toward 64).
                let diff = v_start - scanline;
                self.rcr_counter = 64u16.saturating_sub(diff);
            }
        }

        // Check Raster Line Compare (RCR): triggers when `rcr_counter == (R06 & 0x03FF)`.
        let rcr_target = self.regs[0x06] & 0x03FF;
        if self.rcr_counter == rcr_target {
            self.status |= status_bits::RR;
            if (self.regs[0x05] & cr_bits::IRQ_RR) != 0 {
                self.irq_pending = true;
            }
        }

        if self.vdisplay_active {
            Some(self.active_line)
        } else {
            None
        }
    }

    /// Renders the current active scanline (`width_px` in `1..=512`) into `self.line_buf` and
    /// returns the rendered pixel slice. Performs zero heap allocations.
    pub fn render_scanline(&mut self, active_y: u16, width_px: usize) -> &[VdcPixel] {
        let width = width_px.min(PCE_DISPLAY_MAX_WIDTH);
        let cr = self.regs[0x05];
        let bg_on = (cr & cr_bits::BG_ENABLE) != 0;
        let spr_on = (cr & cr_bits::SPR_ENABLE) != 0;

        // Clear scanline to overscan/backdrop color 0 (transparent).
        for px in &mut self.line_buf[..width] {
            *px = VdcPixel {
                palette_index: 0,
                is_sprite: false,
                opaque: false,
            };
        }

        // 1. Background layer (4bpp planar 8x8 tiles).
        if bg_on {
            let (map_w_tiles, map_h_tiles) = self.bg_tilemap_size();
            let map_w_mask = (map_w_tiles as usize) - 1;
            let map_h_mask = (map_h_tiles as usize) - 1;
            let bxr = (self.regs[0x07] & 0x03FF) as usize;
            let y_scrolled = (self.byr_counter & 0x01FF) as usize;
            let tile_y = (y_scrolled >> 3) & map_h_mask;
            let fine_y = y_scrolled & 7;
            let row_bat_base = tile_y * (map_w_tiles as usize);

            let mut x = 0usize;
            while x < width {
                let x_scrolled = bxr + x;
                let tile_x = (x_scrolled >> 3) & map_w_mask;
                let fine_x_start = x_scrolled & 7;

                let bat_addr = (row_bat_base + tile_x) & 0x7FFF;
                let bat_entry = self.vram[bat_addr];
                let tile_id = (bat_entry & 0x0FFF) as usize;
                let pal_base = ((bat_entry >> 12) & 0x0F) << 4;

                let pat_base = (tile_id << 4) & 0x7FFF;
                let w01 = self.vram[(pat_base + fine_y) & 0x7FFF];
                let w23 = self.vram[(pat_base + 8 + fine_y) & 0x7FFF];
                let p0 = (w01 & 0xFF) as u8;
                let p1 = (w01 >> 8) as u8;
                let p2 = (w23 & 0xFF) as u8;
                let p3 = (w23 >> 8) as u8;

                let pixels_in_tile = (8 - fine_x_start).min(width - x);
                for dx in 0..pixels_in_tile {
                    let shift = 7 - (fine_x_start + dx);
                    let color = ((p0 >> shift) & 1)
                        | (((p1 >> shift) & 1) << 1)
                        | (((p2 >> shift) & 1) << 2)
                        | (((p3 >> shift) & 1) << 3);
                    if color != 0 {
                        self.line_buf[x + dx] = VdcPixel {
                            palette_index: pal_base | u16::from(color),
                            is_sprite: false,
                            opaque: true,
                        };
                    }
                }
                x += pixels_in_tile;
            }
        }

        // 2. Sprite layer (64 sprites from SATB, 16x16..32x64, 16-cell limit + Sprite 0 collision).
        if spr_on {
            self.render_sprites_on_line(active_y, width, cr);
        }

        &self.line_buf[..width]
    }

    fn render_sprites_on_line(&mut self, active_y: u16, width: usize, cr: u16) {
        let line_y = i32::from(active_y);
        let mut matched_count = 0usize;
        let mut cell_units = 0usize;
        let mut overflowed = false;

        // First pass: evaluate SATB entries in hardware priority order (0 = highest priority).
        for idx in 0..VDC_MAX_SPRITES {
            let base = idx * 4;
            let raw_y = i32::from(self.satb[base] & 0x03FF) - 64;
            let attr = self.satb[base + 3];
            let spr_h = match (attr >> 12) & 0x03 {
                0 => 16i32,
                1 => 32i32,
                _ => 64i32,
            };
            if line_y < raw_y || line_y >= raw_y + spr_h {
                continue;
            }

            let cells_x = if (attr & 0x0100) != 0 { 2usize } else { 1usize };
            if cell_units + cells_x > VDC_HW_SPRITE_CELL_LIMIT {
                overflowed = true;
                if self.sprite_limit {
                    // Hardware stops evaluating once 16 16-px sprite units are consumed.
                    break;
                }
            }
            cell_units += cells_x;
            self.line_sprites[matched_count] = idx as u8;
            matched_count += 1;
        }

        if overflowed {
            self.status |= status_bits::OR;
            if (cr & cr_bits::IRQ_OR) != 0 {
                self.irq_pending = true;
            }
        }

        if matched_count == 0 {
            return;
        }

        self.spr_occ[..width].fill(0);
        let mut sprite0_collided = false;

        // Draw in priority order (index 0 first; higher-priority opaque sprite wins per pixel).
        for m in 0..matched_count {
            let spr_idx = usize::from(self.line_sprites[m]);
            let base = spr_idx * 4;
            let raw_y = i32::from(self.satb[base] & 0x03FF) - 64;
            let raw_x = i32::from(self.satb[base + 1] & 0x03FF) - 32;
            let pat_word = self.satb[base + 2];
            let attr = self.satb[base + 3];

            let pal_base = 256u16 + ((attr & 0x0F) << 4);
            let fg_priority = (attr & 0x0080) != 0;
            let cgx = (attr & 0x0100) != 0;
            let x_flip = (attr & 0x0800) != 0;
            let cgy = (attr >> 12) & 0x03;
            let y_flip = (attr & 0x8000) != 0;

            let spr_w = if cgx { 32i32 } else { 16i32 };
            let spr_h = match cgy {
                0 => 16i32,
                1 => 32i32,
                _ => 64i32,
            };

            // Skip completely off-screen sprites horizontally.
            if raw_x + spr_w <= 0 || raw_x >= width as i32 {
                continue;
            }

            let mut local_y = line_y - raw_y;
            if y_flip {
                local_y = (spr_h - 1) - local_y;
            }
            let cell_y = (local_y >> 4) as u16;
            let row_in_cell = (local_y & 15) as usize;

            let mut base_pat = (pat_word >> 1) & 0x03FF;
            if cgx {
                base_pat &= !0x0001;
            }
            match cgy {
                1 => base_pat &= !0x0002,
                2 | 3 => base_pat &= !0x0006,
                _ => {}
            }

            let cells_x = if cgx { 2i32 } else { 1i32 };
            for cx_draw in 0..cells_x {
                let cell_x_pat = if x_flip {
                    (cells_x - 1 - cx_draw) as u16
                } else {
                    cx_draw as u16
                };
                let cell_pat = base_pat.wrapping_add(cell_x_pat + cell_y * 2);
                let vram_cell_base = (usize::from(cell_pat) * 64) & 0x7FFF;

                let p0 = self.vram[(vram_cell_base + row_in_cell) & 0x7FFF];
                let p1 = self.vram[(vram_cell_base + 16 + row_in_cell) & 0x7FFF];
                let p2 = self.vram[(vram_cell_base + 32 + row_in_cell) & 0x7FFF];
                let p3 = self.vram[(vram_cell_base + 48 + row_in_cell) & 0x7FFF];

                if (p0 | p1 | p2 | p3) == 0 {
                    continue;
                }

                let cell_screen_x = raw_x + cx_draw * 16;
                for px in 0..16i32 {
                    let sx = cell_screen_x + px;
                    if sx < 0 || sx >= width as i32 {
                        continue;
                    }
                    let bit = if x_flip { px } else { 15 - px };
                    let color = ((p0 >> bit) & 1)
                        | (((p1 >> bit) & 1) << 1)
                        | (((p2 >> bit) & 1) << 2)
                        | (((p3 >> bit) & 1) << 3);
                    if color == 0 {
                        continue;
                    }

                    let sx_u = sx as usize;
                    let prev_occ = self.spr_occ[sx_u];
                    if prev_occ == 0 {
                        self.spr_occ[sx_u] = if spr_idx == 0 { 1 } else { 2 };
                        // Sprite pixel wins if foreground priority OR background pixel is transparent.
                        if fg_priority || !self.line_buf[sx_u].opaque {
                            self.line_buf[sx_u] = VdcPixel {
                                palette_index: pal_base | color,
                                is_sprite: true,
                                opaque: true,
                            };
                        }
                    } else if prev_occ == 1 && spr_idx != 0 {
                        // Opaque Sprite 0 overlaps with another opaque sprite -> Sprite 0 collision!
                        sprite0_collided = true;
                    }
                }
            }
        }

        if sprite0_collided {
            self.status |= status_bits::CR;
            if (cr & cr_bits::IRQ_CR) != 0 {
                self.irq_pending = true;
            }
        }
    }

    /// Reads raw little-endian VRAM bytes for `DebugInspector`.
    pub fn read_vram_bytes(&self, offset: usize, out: &mut [u8]) -> usize {
        let total = VDC_VRAM_WORDS * 2;
        if offset >= total {
            return 0;
        }
        let n = out.len().min(total - offset);
        for (i, dst) in out[..n].iter_mut().enumerate() {
            let pos = offset + i;
            let w = self.vram[pos >> 1];
            *dst = if (pos & 1) == 0 {
                (w & 0xFF) as u8
            } else {
                (w >> 8) as u8
            };
        }
        n
    }

    /// Writes raw little-endian VRAM bytes for `DebugInspector`.
    pub fn write_vram_bytes(&mut self, offset: usize, data: &[u8]) -> usize {
        let total = VDC_VRAM_WORDS * 2;
        if offset >= total {
            return 0;
        }
        let n = data.len().min(total - offset);
        for (i, &b) in data[..n].iter().enumerate() {
            let pos = offset + i;
            let w = &mut self.vram[pos >> 1];
            if (pos & 1) == 0 {
                *w = (*w & 0xFF00) | u16::from(b);
            } else {
                *w = (*w & 0x00FF) | (u16::from(b) << 8);
            }
        }
        n
    }

    /// Reads raw little-endian SATB bytes (`512` bytes) for `DebugInspector`.
    pub fn read_satb_bytes(&self, offset: usize, out: &mut [u8]) -> usize {
        let total = VDC_SATB_WORDS * 2;
        if offset >= total {
            return 0;
        }
        let n = out.len().min(total - offset);
        for (i, dst) in out[..n].iter_mut().enumerate() {
            let pos = offset + i;
            let w = self.satb[pos >> 1];
            *dst = if (pos & 1) == 0 {
                (w & 0xFF) as u8
            } else {
                (w >> 8) as u8
            };
        }
        n
    }

    /// Writes raw little-endian SATB bytes (`512` bytes) for `DebugInspector`.
    pub fn write_satb_bytes(&mut self, offset: usize, data: &[u8]) -> usize {
        let total = VDC_SATB_WORDS * 2;
        if offset >= total {
            return 0;
        }
        let n = data.len().min(total - offset);
        for (i, &b) in data[..n].iter().enumerate() {
            let pos = offset + i;
            let w = &mut self.satb[pos >> 1];
            if (pos & 1) == 0 {
                *w = (*w & 0xFF00) | u16::from(b);
            } else {
                *w = (*w & 0x00FF) | (u16::from(b) << 8);
            }
        }
        n
    }

    pub fn save_state(&self) -> VdcSaveState {
        VdcSaveState {
            ar: self.ar,
            status: self.status,
            regs: self.regs,
            read_latch: self.read_latch,
            write_latch_lo: self.write_latch_lo,
            vram: self.vram.clone(),
            satb: self.satb.to_vec(),
            byr_counter: self.byr_counter,
            byr_dirty: self.byr_dirty,
            satb_dma_pending: self.satb_dma_pending,
            satb_dma_cycles_left: self.satb_dma_cycles_left,
            vram_dma_active: self.vram_dma_active,
            vram_dma_src: self.vram_dma_src,
            vram_dma_dst: self.vram_dma_dst,
            vram_dma_remaining: self.vram_dma_remaining,
            vram_dma_cycle_accum: self.vram_dma_cycle_accum,
            vdisplay_active: self.vdisplay_active,
            active_line: self.active_line,
            rcr_counter: self.rcr_counter,
            irq_pending: self.irq_pending,
        }
    }

    pub fn load_state(&mut self, st: &VdcSaveState) {
        self.ar = st.ar & 0x1F;
        self.status = st.status;
        self.regs = st.regs;
        self.read_latch = st.read_latch;
        self.write_latch_lo = st.write_latch_lo;
        if st.vram.len() == VDC_VRAM_WORDS {
            self.vram.copy_from_slice(&st.vram);
        }
        if st.satb.len() == VDC_SATB_WORDS {
            self.satb.copy_from_slice(&st.satb);
        }
        self.byr_counter = st.byr_counter & 0x01FF;
        self.byr_dirty = st.byr_dirty;
        self.satb_dma_pending = st.satb_dma_pending;
        self.satb_dma_cycles_left = st.satb_dma_cycles_left;
        self.vram_dma_active = st.vram_dma_active;
        self.vram_dma_src = st.vram_dma_src;
        self.vram_dma_dst = st.vram_dma_dst;
        self.vram_dma_remaining = st.vram_dma_remaining;
        self.vram_dma_cycle_accum = st.vram_dma_cycle_accum;
        self.vdisplay_active = st.vdisplay_active;
        self.active_line = st.active_line;
        self.rcr_counter = st.rcr_counter;
        self.irq_pending = st.irq_pending;
    }
}
