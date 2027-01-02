// SPDX-License-Identifier: MIT
//! Scanline / event-accurate Yamaha YM7101 VDP (Sega Mega Drive / Genesis Mode 5):
//! - 64 KiB VRAM, 64×9-bit CRAM (nonlinear hardware 3-bit DAC LUT + Shadow & Highlight LUTs),
//!   40×10-bit VSRAM (80 bytes)
//! - Registers `R0..=R23`, 2-word control latch (`CD0..CD5`), read-ahead buffer, 4-entry FIFO
//! - Accurate HV counter (`H32` 256px / `H40` 320px, `V28` 224px / `V30` 240px PAL, Interlace 1/2)
//! - All 3 DMA modes: 68k→VDP (128 KiB source wrap + bus-freeze stall), VRAM Fill, VRAM Copy
//! - Planes A, B, and Window (`R17`/`R18`), H-scroll (full/cell/line), V-scroll (full/2-cell)
//! - 80/64 sprites (1×1..4×4 cells, link traversal, sprite masking, overflow/collision flags,
//!   authentic per-line sprite/pixel limit toggle)
//! - Shadow & Highlight mode (`R12` bit 3, priority rules, sprite operators `0x3E`/`0x3F`)
//! - Interlace Mode 2 (`320×448` / `320×480`, Weave & Bob deinterlacing) + Composite blend pass
//! - `HINT` (IRQ 4), `VINT` (IRQ 6), and External `TH` IRQ (IRQ 2).

use serde::{Deserialize, Serialize};
use wasmulator_core_api::{InterlaceField, PixelFormat, VideoSink};

use crate::profile::{
    MdVideoOptions, MD_DISPLAY_MAX_HEIGHT, MD_DISPLAY_MAX_WIDTH, MD_MASTER_CYCLES_PER_LINE,
};

/// VDP Video RAM capacity (`64 KiB`).
pub const VDP_VRAM_BYTES: usize = 65_536;
/// VDP Color RAM entry count (`64` × 9-bit entries = 128 bytes).
pub const VDP_CRAM_ENTRIES: usize = 64;
/// VDP Vertical Scroll RAM entry count (`40` × 10-bit words = 80 bytes).
pub const VDP_VSRAM_ENTRIES: usize = 40;

/// Bit 4 of `MdVdp::line_meta`: set when an opaque Plane B, Plane A, Window, or Sprite pixel
/// covers the pixel; clear (`0`) when pure backdrop (`/YS` transparent for Sega 32X mixing).
const LINE_META_OPAQUE: u8 = 0x10;

/// Hardware nonlinear 3-bit YM7101 DAC curve matching `apps/web/src/renderer/calibration.ts`.
pub const VDP_DAC_NORMAL_LUT: [u8; 8] = [0, 52, 87, 116, 144, 172, 206, 255];
/// Hardware Shadow intensity 3-bit DAC curve (half-range).
pub const VDP_DAC_SHADOW_LUT: [u8; 8] = [0, 29, 52, 70, 87, 101, 116, 130];
/// Hardware Highlight intensity 3-bit DAC curve (upper-half shifted).
pub const VDP_DAC_HIGHLIGHT_LUT: [u8; 8] = [130, 144, 158, 172, 187, 206, 228, 255];

/// Pending 68k → VDP DMA request handed to the bus for execution.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct Pending68kDma {
    pub src_addr: u32,
    pub length_words: u32,
}

/// Guest-only deterministic SaveState snapshot of [`MdVdp`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct VdpSaveState {
    pub regs: [u8; 24],
    pub vram: Vec<u8>,
    pub cram: Vec<u16>,
    pub vsram: Vec<u16>,
    pub addr: u16,
    pub code: u8,
    pub pending_ctrl: bool,
    pub read_buffer: u16,
    pub fifo_len: u8,
    pub dma_fill_pending: bool,
    pub dma_busy: bool,
    pub is_pal: bool,
    pub in_vblank: bool,
    pub in_hblank: bool,
    pub odd_frame: bool,
    pub vint_flag: bool,
    pub vint_pending: bool,
    pub hint_pending: bool,
    pub hint_counter: u8,
    pub sprite_overflow: bool,
    pub sprite_collision: bool,
    pub hv_latched: u16,
    pub current_line: u16,
    pub line_master_pos: u16,
    pub options: MdVideoOptions,
}

/// Compact per-line sprite descriptor collected during scanline sprite evaluation.
#[derive(Copy, Clone, Debug, Default)]
struct ActiveSprite {
    x: i16,
    y_in_sprite: u16,
    width_cells: u8,
    height_cells: u8,
    tile_index: u16,
    pal_base: u8,
    hflip: bool,
    vflip: bool,
    high_prio: bool,
}

/// Clean-room Yamaha YM7101 VDP implementation with zero per-scanline heap allocations.
pub struct MdVdp {
    /// Registers `R0..=R23`.
    pub regs: [u8; 24],
    /// 64 KiB Video RAM.
    pub vram: Box<[u8; VDP_VRAM_BYTES]>,
    /// 64 × 9-bit Color RAM (`0000_BBB0_GGG0_RRR0`, masked to `0x0EEE`).
    pub cram: [u16; VDP_CRAM_ENTRIES],
    /// Precomputed RGBA8888 lookup tables: `[0] = Shadow`, `[1] = Normal`, `[2] = Highlight`.
    cram_rgba: [[[u8; 4]; VDP_CRAM_ENTRIES]; 3],
    /// 40 × 10-bit Vertical Scroll RAM (`80` bytes).
    pub vsram: [u16; VDP_VSRAM_ENTRIES],

    /// 16-bit VDP address register.
    pub addr: u16,
    /// 6-bit command code (`CD5..CD0`).
    pub code: u8,
    /// True when the first word of a 2-word control port command has been latched.
    pub pending_ctrl: bool,
    /// Prefetched read-ahead word returned by next data port read.
    pub read_buffer: u16,
    /// Number of entries currently queued in the 4-entry VDP write FIFO (`0..=4`).
    pub fifo_len: u8,
    /// Armed VRAM Fill DMA waiting for its trigger word on the data port.
    pub dma_fill_pending: bool,
    /// Pending 68k → VDP DMA transfer waiting for `MdBus` to pump words.
    pub pending_68k_dma: Option<Pending68kDma>,
    /// DMA busy status flag (status bit 1).
    pub dma_busy: bool,

    /// Active TV standard (`true` = PAL, status bit 0).
    pub is_pal: bool,
    /// True during vertical blanking interval (status bit 3).
    pub in_vblank: bool,
    /// True during horizontal blanking interval (status bit 2).
    pub in_hblank: bool,
    /// Interlace odd-frame toggle (status bit 4).
    pub odd_frame: bool,
    /// VINT occurred flag (status bit 7, cleared on VINT ack or status/end-of-vblank).
    pub vint_flag: bool,
    /// Latched VINT interrupt request (Level 6).
    pub vint_pending: bool,
    /// Latched HINT interrupt request (Level 4).
    pub hint_pending: bool,
    /// Down-counter for H-Interrupts (reloaded from `R10`).
    pub hint_counter: u8,
    /// Sprite overflow flag (status bit 6, cleared on status read).
    pub sprite_overflow: bool,
    /// Sprite pixel collision flag (status bit 5, cleared on status read).
    pub sprite_collision: bool,
    /// Latched HV counter value when `R0` bit 1 (`M3`) is set.
    pub hv_latched: u16,

    /// Current scanline (`0..262` NTSC / `0..313` PAL).
    pub current_line: u16,
    /// Current master-cycle offset within the scanline (`0..3420`).
    pub line_master_pos: u16,
    /// Runtime display options (`deinterlace_bob`, `composite_blend`, `sprite_limit`).
    pub options: MdVideoOptions,

    /// Pre-allocated RGBA8888 output framebuffer (`320 * 480 * 4` bytes = `614_400` B).
    pub framebuffer: Vec<u8>,
    /// Active rendered output width for the current frame (`256` or `320`).
    pub frame_width: u16,
    /// Active rendered output height for the current frame (`224`, `240`, `448`, or `480`).
    pub frame_height: u16,

    // Pre-allocated scanline scratch buffers (zero heap allocation in hot paths).
    line_color: [u8; 320],
    /// Priority, backdrop & Shadow/Highlight state per pixel:
    /// - bit 0: BG high priority
    /// - bit 1: sprite pixel already drawn (collision / priority guard)
    /// - bits 3..2: pixel intensity (`0` = shadow, `1` = normal, `2` = highlight)
    /// - bit 4 (`LINE_META_OPAQUE`): `1` = opaque BG/Window/Sprite pixel, `0` = backdrop (`/YS`)
    line_meta: [u8; 320],
    line_sprites: [ActiveSprite; 80],
}

impl MdVdp {
    pub fn new(is_pal: bool, options: MdVideoOptions) -> Self {
        let mut vdp = Self {
            regs: [0; 24],
            vram: Box::new([0u8; VDP_VRAM_BYTES]),
            cram: [0u16; VDP_CRAM_ENTRIES],
            cram_rgba: [[[0, 0, 0, 255]; VDP_CRAM_ENTRIES]; 3],
            vsram: [0u16; VDP_VSRAM_ENTRIES],
            addr: 0,
            code: 0,
            pending_ctrl: false,
            read_buffer: 0,
            fifo_len: 0,
            dma_fill_pending: false,
            pending_68k_dma: None,
            dma_busy: false,
            is_pal,
            in_vblank: false,
            in_hblank: false,
            odd_frame: false,
            vint_flag: false,
            vint_pending: false,
            hint_pending: false,
            hint_counter: 0,
            sprite_overflow: false,
            sprite_collision: false,
            hv_latched: 0,
            current_line: 0,
            line_master_pos: 0,
            options,
            framebuffer: vec![
                0u8;
                usize::from(MD_DISPLAY_MAX_WIDTH)
                    * usize::from(MD_DISPLAY_MAX_HEIGHT)
                    * 4
            ],
            frame_width: 320,
            frame_height: 224,
            line_color: [0; 320],
            line_meta: [0; 320],
            line_sprites: [ActiveSprite::default(); 80],
        };
        vdp.rebuild_cram_luts();
        vdp
    }

    pub fn reset(&mut self, is_pal: bool) {
        self.regs = [0; 24];
        self.regs[1] = 0x04; // Mode 5 active
        self.vram.fill(0);
        self.cram.fill(0);
        self.vsram.fill(0);
        self.addr = 0;
        self.code = 0;
        self.pending_ctrl = false;
        self.read_buffer = 0;
        self.fifo_len = 0;
        self.dma_fill_pending = false;
        self.pending_68k_dma = None;
        self.dma_busy = false;
        self.is_pal = is_pal;
        self.in_vblank = false;
        self.in_hblank = false;
        self.odd_frame = false;
        self.vint_flag = false;
        self.vint_pending = false;
        self.hint_pending = false;
        self.hint_counter = 0;
        self.sprite_overflow = false;
        self.sprite_collision = false;
        self.hv_latched = 0;
        self.current_line = 0;
        self.line_master_pos = 0;
        self.frame_width = 320;
        self.frame_height = 224;
        self.framebuffer.fill(0);
        self.rebuild_cram_luts();
    }

    // ---- Mode / Geometry Helpers ----

    /// Returns `true` when `H40` (320px) horizontal mode is active (`R12` bit 0 or bit 7).
    #[inline]
    pub const fn is_h40(&self) -> bool {
        (self.regs[12] & 0x81) != 0
    }

    /// Active horizontal display resolution in pixels (`320` for H40, `256` for H32).
    #[inline]
    pub const fn active_width(&self) -> u16 {
        if self.is_h40() {
            320
        } else {
            256
        }
    }

    /// Returns `true` when `V30` (240 active lines, PAL) is selected (`R1` bit 3).
    #[inline]
    pub const fn is_v30(&self) -> bool {
        self.is_pal && (self.regs[1] & 0x08) != 0
    }

    /// Active vertical scanlines per field (`240` for PAL V30, `224` for V28).
    #[inline]
    pub const fn active_height(&self) -> u16 {
        if self.is_v30() {
            240
        } else {
            224
        }
    }

    /// Interlace mode (`R12` bits 2..1): `0` = off, `1` = Mode 1, `3` = Mode 2 (double-res 8×16).
    #[inline]
    pub const fn interlace_mode(&self) -> u8 {
        (self.regs[12] >> 1) & 0x03
    }

    /// True when Interlace Mode 2 (double vertical resolution 8×16 cells) is enabled.
    #[inline]
    pub const fn is_interlace_mode2(&self) -> bool {
        self.interlace_mode() == 0x03
    }

    /// True when Shadow & Highlight mode is enabled (`R12` bit 3).
    #[inline]
    pub const fn is_shadow_highlight(&self) -> bool {
        (self.regs[12] & 0x08) != 0
    }

    /// True when active display output is enabled (`R1` bit 6).
    #[inline]
    pub const fn display_enabled(&self) -> bool {
        (self.regs[1] & 0x40) != 0
    }

    /// True when VINT IRQ (68k Level 6) is currently asserted.
    #[inline]
    pub const fn vint_irq_asserted(&self) -> bool {
        self.vint_pending && (self.regs[1] & 0x20) != 0
    }

    /// True when HINT IRQ (68k Level 4) is currently asserted.
    #[inline]
    pub const fn hint_irq_asserted(&self) -> bool {
        self.hint_pending && (self.regs[0] & 0x10) != 0
    }

    /// True when External TH IRQ (68k Level 2) is enabled in `R11` bit 3 (`IE2`).
    #[inline]
    pub const fn ext_irq_enabled(&self) -> bool {
        (self.regs[11] & 0x08) != 0
    }

    /// Current scanline index (`0..262` NTSC / `0..313` PAL).
    #[inline]
    pub const fn current_scanline(&self) -> u16 {
        self.current_line
    }

    /// True while the VDP is inside the vertical blanking interval.
    #[inline]
    pub const fn in_vblank(&self) -> bool {
        self.in_vblank
    }

    /// True while the VDP is inside the horizontal blanking interval.
    #[inline]
    pub const fn in_hblank(&self) -> bool {
        self.in_hblank
    }

    /// Sets the horizontal blanking status flag (used by composite machines stepping scanlines).
    #[inline]
    pub fn set_hblank(&mut self, in_hblank: bool) {
        self.in_hblank = in_hblank;
    }

    /// Updates runtime VDP video options (`deinterlace_bob`, `composite_blend`, `sprite_limit`).
    #[inline]
    pub fn set_video_options(&mut self, options: MdVideoOptions) {
        self.options = options;
    }

    /// Copies the active rendered framebuffer (`256/320 × 224/240/448/480` RGBA8888) into `video`
    /// and presents display `0` with the active [`InterlaceField`].
    pub fn present_to_video_sink(&self, video: &mut dyn VideoSink) {
        let w = self.frame_width.clamp(256, 320);
        let h = self.frame_height.clamp(224, 480);
        let field = self.present_field();
        if let Some(mut surface) = video.surface_mut(0, w, h, PixelFormat::Rgba8888) {
            let src_stride = usize::from(MD_DISPLAY_MAX_WIDTH) * 4;
            let copy_row = usize::from(w) * 4;
            let src = &self.framebuffer;
            if surface.stride_bytes as usize == src_stride
                && copy_row == src_stride
                && surface.pixels.len() >= usize::from(h) * src_stride
            {
                let total = usize::from(h) * src_stride;
                surface.pixels[..total].copy_from_slice(&src[..total]);
            } else {
                for y in 0..usize::from(h) {
                    if let Some(dst_row) = surface.row_mut(y as u16) {
                        let start = y * src_stride;
                        let n = dst_row.len().min(copy_row);
                        dst_row[..n].copy_from_slice(&src[start..start + n]);
                    }
                }
            }
        }
        video.present(0, w, h, PixelFormat::Rgba8888, field);
    }

    /// True when the VDP VINT status flag (status bit 7) is set.
    #[inline]
    pub const fn vint_flag(&self) -> bool {
        self.vint_flag
    }

    /// True when the VDP VINT interrupt latch (68k Level 6) is pending.
    #[inline]
    pub const fn vint_pending(&self) -> bool {
        self.vint_pending
    }

    /// True when the VDP HINT interrupt latch (68k Level 4) is pending.
    #[inline]
    pub const fn hint_pending(&self) -> bool {
        self.hint_pending
    }

    /// Clears the VDP VINT latch and status bit (called on 68k Level 6 IRQ acknowledge).
    #[inline]
    pub fn clear_vint_latch(&mut self) {
        self.vint_pending = false;
        self.vint_flag = false;
    }

    /// Clears the VDP HINT latch (called on 68k Level 4 IRQ acknowledge).
    #[inline]
    pub fn clear_hint_latch(&mut self) {
        self.hint_pending = false;
    }

    /// Active backdrop CRAM palette index (`R7 & 0x3F`).
    #[inline]
    pub const fn backdrop_color_index(&self) -> u8 {
        self.regs[7] & 0x3F
    }

    /// Normal-intensity RGBA8888 color of the current backdrop CRAM entry (`R7 & 0x3F`).
    #[inline]
    pub const fn backdrop_rgba(&self) -> [u8; 4] {
        self.cram_rgba[1][(self.regs[7] & 0x3F) as usize]
    }

    /// Returns `true` when pixel `x` of the most recently evaluated scanline is pure Mega Drive
    /// backdrop (`/YS` transparent — no opaque Plane A, Plane B, Window, or Sprite pixel).
    #[inline]
    pub fn last_scanline_is_backdrop(&self, x: usize) -> bool {
        x >= usize::from(self.active_width()) || (self.line_meta[x] & LINE_META_OPAQUE) == 0
    }

    /// Copies the backdrop (`/YS`) mask from the most recently evaluated scanline into
    /// `out_is_backdrop`, returning the number of pixels written (`<= active_width()`).
    pub fn last_scanline_backdrop_flags(&self, out_is_backdrop: &mut [bool]) -> usize {
        let width = usize::from(self.active_width()).min(out_is_backdrop.len());
        for (x, slot) in out_is_backdrop[..width].iter_mut().enumerate() {
            *slot = (self.line_meta[x] & LINE_META_OPAQUE) == 0;
        }
        width
    }

    /// Returns the committed RGBA8888 slice for scanline `line` in `self.framebuffer`
    /// (`active_width() * 4` bytes), or an empty slice if `line` is out of bounds.
    pub fn last_scanline_rgba(&self, line: u16) -> &[u8] {
        let target_row = if self.is_interlace_mode2() {
            usize::from(line) * 2 + usize::from(self.odd_frame)
        } else {
            usize::from(line)
        };
        if target_row >= usize::from(MD_DISPLAY_MAX_HEIGHT) {
            return &[];
        }
        let width = usize::from(self.active_width());
        let row_start = target_row * usize::from(MD_DISPLAY_MAX_WIDTH) * 4;
        &self.framebuffer[row_start..row_start + width * 4]
    }

    /// Output [`InterlaceField`] reported to [`wasmulator_core_api::VideoSink::present`].
    #[inline]
    pub const fn present_field(&self) -> InterlaceField {
        if self.interlace_mode() == 0 {
            InterlaceField::Progressive
        } else if self.odd_frame {
            InterlaceField::Odd
        } else {
            InterlaceField::Even
        }
    }

    // ---- Color Conversion & CRAM LUTs ----

    /// Converts a raw Mega Drive 9-bit CRAM word (`0000_BBB0_GGG0_RRR0`) into RGBA8888
    /// at `[shadow, normal, highlight]` intensity levels using the hardware 3-bit DAC curves.
    #[inline]
    pub const fn cram_word_to_rgba(word: u16, intensity: usize) -> [u8; 4] {
        let r3 = ((word >> 1) & 0x07) as usize;
        let g3 = ((word >> 5) & 0x07) as usize;
        let b3 = ((word >> 9) & 0x07) as usize;
        let lut = match intensity {
            0 => &VDP_DAC_SHADOW_LUT,
            2 => &VDP_DAC_HIGHLIGHT_LUT,
            _ => &VDP_DAC_NORMAL_LUT,
        };
        [lut[r3], lut[g3], lut[b3], 255]
    }

    #[inline]
    fn update_cram_entry(&mut self, index: usize, word: u16) {
        let masked = word & 0x0EEE;
        self.cram[index] = masked;
        self.cram_rgba[0][index] = Self::cram_word_to_rgba(masked, 0);
        self.cram_rgba[1][index] = Self::cram_word_to_rgba(masked, 1);
        self.cram_rgba[2][index] = Self::cram_word_to_rgba(masked, 2);
    }

    pub fn rebuild_cram_luts(&mut self) {
        for i in 0..VDP_CRAM_ENTRIES {
            let w = self.cram[i] & 0x0EEE;
            self.cram[i] = w;
            self.cram_rgba[0][i] = Self::cram_word_to_rgba(w, 0);
            self.cram_rgba[1][i] = Self::cram_word_to_rgba(w, 1);
            self.cram_rgba[2][i] = Self::cram_word_to_rgba(w, 2);
        }
    }

    /// Returns packed `0xRRGGBBAA` normal-intensity palette entries for `DebugInspector`.
    pub fn palette_rgba_u32(&self) -> Vec<u32> {
        self.cram_rgba[1]
            .iter()
            .map(|&[r, g, b, a]| u32::from_be_bytes([r, g, b, a]))
            .collect()
    }

    // ---- 68000 Register / Data / Control / HV Port Interface ----

    /// Reads the 16-bit VDP Status Register (`$C00004` / `$C00006`).
    pub fn read_control(&mut self) -> u16 {
        self.pending_ctrl = false;
        let mut status = 0x3400u16; // Unused upper bits (open-bus signature)
        if self.is_pal {
            status |= 1 << 0;
        }
        if self.dma_busy {
            status |= 1 << 1;
        }
        if self.in_hblank {
            status |= 1 << 2;
        }
        if self.in_vblank || !self.display_enabled() {
            status |= 1 << 3;
        }
        if self.odd_frame && self.interlace_mode() != 0 {
            status |= 1 << 4;
        }
        if self.sprite_collision {
            status |= 1 << 5;
        }
        if self.sprite_overflow {
            status |= 1 << 6;
        }
        if self.vint_flag {
            status |= 1 << 7;
        }
        if self.fifo_len >= 4 {
            status |= 1 << 8;
        }
        if self.fifo_len == 0 {
            status |= 1 << 9;
        }

        // Reading VDP status clears sprite collision and sprite overflow latches.
        // VINT occurred flag (bit 7) is cleared on VINT IRQ6 ack or active display start.
        self.sprite_collision = false;
        self.sprite_overflow = false;
        status
    }

    /// Side-effect-free peek of the VDP status word for debuggers.
    pub fn peek_control(&self) -> u16 {
        let mut status = 0x3400u16;
        if self.is_pal {
            status |= 1 << 0;
        }
        if self.dma_busy {
            status |= 1 << 1;
        }
        if self.in_hblank {
            status |= 1 << 2;
        }
        if self.in_vblank || !self.display_enabled() {
            status |= 1 << 3;
        }
        if self.odd_frame && self.interlace_mode() != 0 {
            status |= 1 << 4;
        }
        if self.sprite_collision {
            status |= 1 << 5;
        }
        if self.sprite_overflow {
            status |= 1 << 6;
        }
        if self.vint_flag {
            status |= 1 << 7;
        }
        if self.fifo_len >= 4 {
            status |= 1 << 8;
        }
        if self.fifo_len == 0 {
            status |= 1 << 9;
        }
        status
    }

    /// Writes a 16-bit word to the VDP Control Port (`$C00004` / `$C00006`).
    pub fn write_control(&mut self, val: u16) {
        if !self.pending_ctrl {
            // Register write (`100R_RRRR DDDD_DDDD`)
            if (val & 0xC000) == 0x8000 {
                let reg = ((val >> 8) & 0x1F) as usize;
                let data = (val & 0xFF) as u8;
                if reg < 24 {
                    let prev_m3 = (self.regs[0] & 0x02) != 0;
                    self.regs[reg] = data;
                    // Latch HV counter on rising edge of `R0` bit 1 (`M3`).
                    if reg == 0 && !prev_m3 && (data & 0x02) != 0 {
                        self.hv_latched = self.compute_hv_counter();
                    }
                }
                // Hardware quirk: register writes also clear `code` lower bits & reset command latch.
                self.code &= 0x3C;
                self.addr = (self.addr & 0xC000) | (val & 0x3FFF);
                return;
            }

            // First word of 2-word address/command write
            self.addr = (self.addr & 0xC000) | (val & 0x3FFF);
            self.code = (self.code & 0x3C) | (((val >> 14) as u8) & 0x03);
            self.pending_ctrl = true;
        } else {
            // Second word of 2-word address/command write
            self.addr = (self.addr & 0x3FFF) | ((val & 0x0003) << 14);
            self.code = (self.code & 0x03) | (((val >> 2) as u8) & 0x3C);
            self.pending_ctrl = false;

            // Check DMA trigger (`CD5` set & `R1` bit 4 `M1` DMA enable set)
            let mut triggered_dma = false;
            if (self.code & 0x20) != 0 && (self.regs[1] & 0x10) != 0 {
                triggered_dma = true;
                match self.regs[23] & 0xC0 {
                    0x80 => {
                        // Mode 2: VRAM Fill (executes on next Data Port write)
                        self.dma_fill_pending = true;
                        self.dma_busy = true;
                    }
                    0xC0 => {
                        // Mode 3: VRAM Copy (executes immediately)
                        self.execute_vram_copy_dma();
                    }
                    _ => {
                        // Mode 1: 68k -> VDP memory transfer
                        let len = self.dma_length_words();
                        let src_addr = self.dma_source_addr_68k();
                        self.dma_busy = true;
                        self.pending_68k_dma = Some(Pending68kDma {
                            src_addr,
                            length_words: len,
                        });
                    }
                }
            }

            // Read commands (`CD0 == 0` when not a DMA trigger) immediately fill the read-ahead
            // buffer and advance `addr` by `R15`.
            if !triggered_dma && (self.code & 0x01) == 0 {
                self.prefetch_read_buffer();
            }
        }
    }

    /// Reads a 16-bit word from the VDP Data Port (`$C00000` / `$C00002`).
    pub fn read_data(&mut self) -> u16 {
        self.pending_ctrl = false;
        let out = self.read_buffer;
        self.prefetch_read_buffer();
        out
    }

    fn prefetch_read_buffer(&mut self) {
        match self.code & 0x0F {
            0x00 => {
                // VRAM word read
                let a = usize::from(self.addr & !1);
                self.read_buffer = u16::from_be_bytes([self.vram[a], self.vram[a + 1]]);
            }
            0x04 => {
                // VSRAM word read
                let idx = usize::from((self.addr >> 1) & 0x3F);
                self.read_buffer = if idx < VDP_VSRAM_ENTRIES {
                    self.vsram[idx] & 0x03FF
                } else {
                    0
                };
            }
            0x08 => {
                // CRAM word read
                let idx = usize::from((self.addr >> 1) & 0x3F);
                self.read_buffer = self.cram[idx] & 0x0EEE;
            }
            0x0C => {
                // Undocumented 8-bit VRAM read (reads `vram[addr ^ 1]` into low byte)
                let b = self.vram[usize::from(self.addr ^ 1)];
                self.read_buffer = u16::from(b);
            }
            _ => {}
        }
        self.addr = self.addr.wrapping_add(u16::from(self.regs[15]));
    }

    /// Writes a 16-bit word to the VDP Data Port (`$C00000` / `$C00002`).
    pub fn write_data(&mut self, val: u16) {
        self.pending_ctrl = false;
        if self.fifo_len < 4 {
            self.fifo_len += 1;
        }
        self.commit_data_word(val);

        if self.dma_fill_pending {
            self.dma_fill_pending = false;
            self.execute_vram_fill_dma(val);
        }
    }

    /// Writes a single word into the currently targeted VDP RAM (`VRAM`/`CRAM`/`VSRAM`) and
    /// increments `self.addr` by auto-increment register `R15`.
    #[inline]
    pub fn commit_data_word(&mut self, val: u16) {
        match self.code & 0x0F {
            0x01 => {
                // VRAM write (odd address swaps high/low byte per hardware)
                let even = usize::from(self.addr & !1);
                let [hi, lo] = val.to_be_bytes();
                if (self.addr & 1) == 0 {
                    self.vram[even] = hi;
                    self.vram[even + 1] = lo;
                } else {
                    self.vram[even] = lo;
                    self.vram[even + 1] = hi;
                }
            }
            0x03 => {
                // CRAM write
                let idx = usize::from((self.addr >> 1) & 0x3F);
                self.update_cram_entry(idx, val);
            }
            0x05 => {
                // VSRAM write
                let idx = usize::from((self.addr >> 1) & 0x3F);
                if idx < VDP_VSRAM_ENTRIES {
                    self.vsram[idx] = val & 0x03FF;
                }
            }
            _ => {}
        }
        self.addr = self.addr.wrapping_add(u16::from(self.regs[15]));
    }

    /// Drains queued FIFO writes at scanline boundary.
    #[inline]
    pub fn drain_fifo_scanline(&mut self) {
        self.fifo_len = 0;
    }

    /// Returns the 16-bit HV Counter (`$C00008`..`$C0000E`).
    #[inline]
    pub fn read_hv_counter(&self) -> u16 {
        if (self.regs[0] & 0x02) != 0 {
            self.hv_latched
        } else {
            self.compute_hv_counter()
        }
    }

    fn compute_hv_counter(&self) -> u16 {
        let mut v = self.current_line;
        if self.is_pal {
            if self.is_v30() {
                if v > 0x10A {
                    v = v.wrapping_sub(56);
                }
            } else if v > 0x102 {
                v = v.wrapping_sub(57);
            }
        } else if v > 0xEA {
            v = v.wrapping_sub(6);
        }

        let v_byte = if self.is_interlace_mode2() {
            // Interlace Mode 2: bit 0 of V counter is replaced by bit 8 of V counter
            ((v & 0xFE) | ((v >> 8) & 1)) as u8
        } else {
            (v & 0xFF) as u8
        };

        // H counter progresses smoothly across active & HBlank over 3420 master cycles.
        let pos = u32::from(self.line_master_pos).min(MD_MASTER_CYCLES_PER_LINE - 1);
        let h_byte = if self.is_h40() {
            // 420 pixel slots -> maps `0x00..=0xB6`, then jumps to `0xE4..=0xFF`
            let slot = (pos * 210) / MD_MASTER_CYCLES_PER_LINE;
            if slot <= 0xB6 {
                slot as u8
            } else {
                (0xE4 + (slot - 0xB7)).min(0xFF) as u8
            }
        } else {
            // H32: 342 pixel slots -> maps `0x00..=0x93`, then jumps to `0xE9..=0xFF`
            let slot = (pos * 171) / MD_MASTER_CYCLES_PER_LINE;
            if slot <= 0x93 {
                slot as u8
            } else {
                (0xE9 + (slot - 0x94)).min(0xFF) as u8
            }
        };

        (u16::from(v_byte) << 8) | u16::from(h_byte)
    }

    // ---- DMA Helpers ----

    #[inline]
    fn dma_length_words(&self) -> u32 {
        let raw = (u32::from(self.regs[20]) << 8) | u32::from(self.regs[19]);
        if raw == 0 {
            0x1_0000
        } else {
            raw
        }
    }

    #[inline]
    fn dma_source_addr_68k(&self) -> u32 {
        ((u32::from(self.regs[23] & 0x7F)) << 17)
            | ((u32::from(self.regs[22])) << 9)
            | ((u32::from(self.regs[21])) << 1)
    }

    /// Finalizes 68k→VDP DMA registers after `MdBus` transfers all words.
    pub fn finish_68k_dma(&mut self, final_src_addr: u32) {
        self.regs[19] = 0;
        self.regs[20] = 0;
        self.regs[21] = ((final_src_addr >> 1) & 0xFF) as u8;
        self.regs[22] = ((final_src_addr >> 9) & 0xFF) as u8;
        self.code &= !0x20;
        self.dma_busy = false;
    }

    fn execute_vram_fill_dma(&mut self, trigger_word: u16) {
        let len = self.dma_length_words();
        let inc = u16::from(self.regs[15]);
        let fill_byte = (trigger_word >> 8) as u8;

        match self.code & 0x0F {
            0x01 => {
                for _ in 0..len {
                    self.vram[usize::from(self.addr ^ 1)] = fill_byte;
                    self.addr = self.addr.wrapping_add(inc);
                }
            }
            0x03 => {
                for _ in 0..len {
                    let idx = usize::from((self.addr >> 1) & 0x3F);
                    self.update_cram_entry(idx, trigger_word);
                    self.addr = self.addr.wrapping_add(inc);
                }
            }
            0x05 => {
                for _ in 0..len {
                    let idx = usize::from((self.addr >> 1) & 0x3F);
                    if idx < VDP_VSRAM_ENTRIES {
                        self.vsram[idx] = trigger_word & 0x03FF;
                    }
                    self.addr = self.addr.wrapping_add(inc);
                }
            }
            _ => {}
        }

        self.regs[19] = 0;
        self.regs[20] = 0;
        self.code &= !0x20;
        self.dma_busy = false;
    }

    fn execute_vram_copy_dma(&mut self) {
        let len = self.dma_length_words();
        let inc = u16::from(self.regs[15]);
        let mut src = (u16::from(self.regs[22]) << 8) | u16::from(self.regs[21]);

        for _ in 0..len {
            let b = self.vram[usize::from(src ^ 1)];
            self.vram[usize::from(self.addr ^ 1)] = b;
            src = src.wrapping_add(1);
            self.addr = self.addr.wrapping_add(inc);
        }

        self.regs[19] = 0;
        self.regs[20] = 0;
        self.regs[21] = (src & 0xFF) as u8;
        self.regs[22] = (src >> 8) as u8;
        self.code &= !0x20;
        self.dma_busy = false;
    }

    // ---- Scanline Timing & Interrupts ----

    /// Called at the beginning of scanline `line`.
    #[inline]
    pub fn begin_scanline(&mut self, line: u16) {
        self.current_line = line;
        self.line_master_pos = 0;
        self.in_hblank = false;
        let act_h = self.active_height();
        self.in_vblank = line >= act_h;
        if line == 0 {
            self.vint_flag = false;
            self.frame_width = self.active_width();
            self.frame_height = if self.is_interlace_mode2() {
                act_h * 2
            } else {
                act_h
            };
        }
    }

    /// Triggered at the start of VBlank (`line == active_height`).
    #[inline]
    pub fn enter_vblank(&mut self) {
        self.in_vblank = true;
        self.vint_flag = true;
        self.vint_pending = true;
    }

    /// Updates `HINT` counter at the end of scanline `line`.
    #[inline]
    pub fn step_hint_counter(&mut self, line: u16) {
        let act_h = self.active_height();
        if line < act_h {
            if self.hint_counter == 0 {
                self.hint_counter = self.regs[10];
                self.hint_pending = true;
            } else {
                self.hint_counter -= 1;
            }
        } else {
            self.hint_counter = self.regs[10];
        }
    }

    /// Called at frame completion to flip the interlace odd-frame bit.
    #[inline]
    pub fn end_frame(&mut self) {
        self.odd_frame = !self.odd_frame;
    }

    // ---- High-Performance Scanline Renderer ----

    /// Evaluates sprites and renders active scanline `y` (`0..active_height`).
    ///
    /// Even when `write_pixels == false`, sprite overflow and collision flags are still evaluated
    /// so guest hardware status remains 100% deterministic during frameskip/rewind micro-replay.
    pub fn render_scanline(&mut self, y: u16, write_pixels: bool) {
        let (width, interlace2, display_on) = self.evaluate_scanline(y);
        if !write_pixels {
            return;
        }
        if !display_on {
            let bg = self.cram_rgba[1][usize::from(self.regs[7] & 0x3F)];
            self.write_solid_scanline(y, width, interlace2, bg);
            return;
        }
        // Color lookup into RGBA8888 output row(s) + optional composite/dither blend.
        self.commit_scanline_rgba(y, width, interlace2);
    }

    /// Evaluates sprites and renders active scanline `line` (`0..active_height`) into caller-owned
    /// `out_rgba` (`>= active_width() * 4` bytes) and `out_is_backdrop` (`>= active_width()`),
    /// returning the active display width in pixels (`256` H32 / `320` H40).
    ///
    /// Each `out_is_backdrop[x]` entry is `true` when Mega Drive pixel `x` is pure backdrop
    /// (`/YS` transparent — display blanked or no opaque Plane A, Plane B, Window, or Sprite
    /// pixel drawn) and `false` when covered by an opaque Mega Drive layer, enabling exact
    /// Sega 32X `PRI` + Through-bit per-pixel compositing.
    ///
    /// When `out_rgba` is non-empty, `self.framebuffer` is also updated for debug inspection.
    /// Passing an empty `out_rgba` skips RGBA conversion while still updating sprite overflow,
    /// sprite collision, and `out_is_backdrop`.
    pub fn render_scanline_with_backdrop(
        &mut self,
        line: u16,
        out_rgba: &mut [u8],
        out_is_backdrop: &mut [bool],
    ) -> usize {
        let (width, interlace2, display_on) = self.evaluate_scanline(line);

        let mask_len = out_is_backdrop.len().min(width);
        if !display_on {
            out_is_backdrop[..mask_len].fill(true);
        } else {
            for (x, slot) in out_is_backdrop[..mask_len].iter_mut().enumerate() {
                *slot = (self.line_meta[x] & LINE_META_OPAQUE) == 0;
            }
        }

        if !out_rgba.is_empty() {
            let rgba_pixels = (out_rgba.len() / 4).min(width);
            if !display_on {
                let bg = self.cram_rgba[1][usize::from(self.regs[7] & 0x3F)];
                for px in out_rgba[..rgba_pixels * 4].chunks_exact_mut(4) {
                    px.copy_from_slice(&bg);
                }
                self.write_solid_scanline(line, width, interlace2, bg);
            } else {
                self.commit_scanline_rgba(line, width, interlace2);
                let src = self.last_scanline_rgba(line);
                let copy_bytes = src.len().min(rgba_pixels * 4);
                out_rgba[..copy_bytes].copy_from_slice(&src[..copy_bytes]);
            }
        }

        width
    }

    /// Evaluates Planes A/B, Window, and Sprites for scanline `y` into `line_color`/`line_meta`.
    /// Returns `(active_width, interlace_mode2, display_enabled)`.
    fn evaluate_scanline(&mut self, y: u16) -> (usize, bool, bool) {
        let width = usize::from(self.active_width());
        let interlace2 = self.is_interlace_mode2();
        let sh_mode = self.is_shadow_highlight();

        // When display is blanked (`R1` bit 6 == 0), every pixel is solid backdrop (`/YS = 1`).
        if !self.display_enabled() {
            let backdrop_idx = self.regs[7] & 0x3F;
            self.line_color[..width].fill(backdrop_idx);
            self.line_meta[..width].fill(1 << 2);
            return (width, interlace2, false);
        }

        // 1. Initialize backdrop color (`R7 & 0x3F`), low priority; Shadow intensity if S/H enabled.
        let backdrop_idx = self.regs[7] & 0x3F;
        let base_intensity = if sh_mode { 0u8 } else { 1u8 };
        let init_meta = base_intensity << 2;
        self.line_color[..width].fill(backdrop_idx);
        self.line_meta[..width].fill(init_meta);

        // 2. Plane B
        let plane_b_base = usize::from(self.regs[4] & 0x07) << 13;
        self.render_plane(y, width, plane_b_base, 1, 0, width, interlace2, sh_mode);

        // 3. Window & Plane A horizontal/vertical split (`R17`/`R18`)
        let (win_start, win_end, plane_a_start, plane_a_end) = self.compute_window_split(y, width);
        if plane_a_start < plane_a_end {
            let plane_a_base = usize::from(self.regs[2] & 0x38) << 10;
            self.render_plane(
                y,
                width,
                plane_a_base,
                0,
                plane_a_start,
                plane_a_end,
                interlace2,
                sh_mode,
            );
        }
        if win_start < win_end {
            self.render_window(y, win_start, win_end, interlace2, sh_mode);
        }

        // 4. Sprites (always evaluated for overflow & collision determinism!)
        self.render_sprites(y, width, interlace2, sh_mode);

        (width, interlace2, true)
    }

    #[inline]
    fn plane_dimensions(&self) -> (usize, usize) {
        let w_cells = match self.regs[16] & 0x03 {
            0x01 => 64,
            0x03 => 128,
            _ => 32,
        };
        let mut h_cells = match (self.regs[16] >> 4) & 0x03 {
            0x01 => 64,
            0x03 => 128,
            _ => 32,
        };
        // Hardware plane nametable size cap: 8 KiB (4096 entries max -> 128x32 or 64x64)
        if w_cells == 128 && h_cells > 32 {
            h_cells = 32;
        } else if w_cells == 64 && h_cells == 128 {
            h_cells = 64;
        }
        (w_cells, h_cells)
    }

    #[inline]
    fn read_hscroll(&self, y: u16, plane_idx: usize) -> u16 {
        let hscroll_base = usize::from(self.regs[13] & 0x3F) << 10;
        let mode = self.regs[11] & 0x03;
        let row_off = match mode {
            0x00 => 0usize,                 // Full screen
            0x01 => usize::from(y & 0x07),  // Invalid/8-line wrap
            0x02 => usize::from(y & !0x07), // Per 8-pixel cell row
            _ => usize::from(y),            // Per scanline
        };
        let addr = (hscroll_base + row_off * 4 + plane_idx * 2) & 0xFFFE;
        u16::from_be_bytes([self.vram[addr], self.vram[addr + 1]]) & 0x03FF
    }

    #[inline]
    fn read_vscroll(&self, col_2cell: usize, plane_idx: usize) -> u16 {
        let idx = if (self.regs[11] & 0x04) != 0 {
            // 2-cell (16px) column vertical scroll
            (col_2cell * 2 + plane_idx).min(VDP_VSRAM_ENTRIES - 1)
        } else {
            // Full-screen vertical scroll
            plane_idx
        };
        self.vsram[idx] & 0x03FF
    }

    #[allow(clippy::too_many_arguments)]
    fn render_plane(
        &mut self,
        y: u16,
        _width: usize,
        nametable_base: usize,
        plane_idx: usize,
        x_start: usize,
        x_end: usize,
        interlace2: bool,
        sh_mode: bool,
    ) {
        let (w_cells, h_cells) = self.plane_dimensions();
        let w_px_mask = (w_cells * 8) - 1;
        let cell_h = if interlace2 { 16usize } else { 8usize };
        let h_px_mask = (h_cells * cell_h) - 1;
        let tile_shift = if interlace2 { 6usize } else { 5usize }; // 64 bytes/tile vs 32 bytes/tile
        let field_y = if interlace2 {
            usize::from(y) * 2 + usize::from(self.odd_frame)
        } else {
            usize::from(y)
        };

        let hscroll = usize::from(self.read_hscroll(y, plane_idx));
        let per_col_vscroll = (self.regs[11] & 0x04) != 0;
        let mut cached_col = usize::MAX;
        let mut vscroll = usize::from(self.read_vscroll(0, plane_idx));

        let mut x = x_start;
        while x < x_end {
            let col_2cell = x >> 4;
            if per_col_vscroll && col_2cell != cached_col {
                cached_col = col_2cell;
                vscroll = usize::from(self.read_vscroll(col_2cell, plane_idx));
            }

            let world_x = x.wrapping_sub(hscroll) & w_px_mask;
            let world_y = field_y.wrapping_add(vscroll) & h_px_mask;

            let tile_x = world_x >> 3;
            let tile_y = if interlace2 {
                world_y >> 4
            } else {
                world_y >> 3
            };
            let nt_addr = (nametable_base + (tile_y * w_cells + tile_x) * 2) & 0xFFFE;
            let entry = u16::from_be_bytes([self.vram[nt_addr], self.vram[nt_addr + 1]]);

            let high_prio = (entry & 0x8000) != 0;
            let pal_base = (((entry >> 13) & 0x03) as u8) << 4;
            let vflip = (entry & 0x1000) != 0;
            let hflip = (entry & 0x0800) != 0;
            let tile_id = usize::from(entry & 0x07FF);

            let row_in_tile = world_y & (cell_h - 1);
            let fy = if vflip {
                (cell_h - 1) - row_in_tile
            } else {
                row_in_tile
            };
            let pat_addr = ((tile_id << tile_shift) + fy * 4) & 0xFFFC;
            let row_pixels = u32::from_be_bytes([
                self.vram[pat_addr],
                self.vram[pat_addr + 1],
                self.vram[pat_addr + 2],
                self.vram[pat_addr + 3],
            ]);

            // Step through consecutive pixels belonging to the same 8px tile (and 16px V-scroll column).
            let fine_x_start = world_x & 7;
            let tile_rem = 8 - fine_x_start;
            let col_rem = if per_col_vscroll { 16 - (x & 15) } else { 8 };
            let span = tile_rem.min(col_rem).min(x_end - x);

            for i in 0..span {
                let px_x = x + i;
                let fx = fine_x_start + i;
                let shift = if hflip { fx * 4 } else { (7 - fx) * 4 };
                let color_nibble = ((row_pixels >> shift) & 0x0F) as u8;

                let old_meta = self.line_meta[px_x];
                let old_high = (old_meta & 1) != 0;
                let mut intensity = (old_meta >> 2) & 0x03;

                // In S/H mode, any high-priority BG tile promotes pixel from Shadow (0) to Normal (1).
                if sh_mode && high_prio && intensity == 0 {
                    intensity = 1;
                }

                if color_nibble != 0 && (high_prio || !old_high) {
                    self.line_color[px_x] = pal_base | color_nibble;
                    let new_high = u8::from(high_prio || old_high);
                    self.line_meta[px_x] =
                        (old_meta & 0x02) | LINE_META_OPAQUE | new_high | (intensity << 2);
                } else if sh_mode && high_prio {
                    let new_high = u8::from(old_high);
                    self.line_meta[px_x] =
                        (old_meta & (LINE_META_OPAQUE | 0x02)) | new_high | (intensity << 2);
                }
            }
            x += span;
        }
    }

    fn compute_window_split(&self, y: u16, width: usize) -> (usize, usize, usize, usize) {
        let vp = usize::from(self.regs[18] & 0x1F) * 8;
        let down = (self.regs[18] & 0x80) != 0;
        let y_us = usize::from(y);
        let in_v_window = if down { y_us >= vp } else { y_us < vp };
        if in_v_window {
            return (0, width, 0, 0);
        }

        let hp = (usize::from(self.regs[17] & 0x1F) * 16).min(width);
        let right = (self.regs[17] & 0x80) != 0;
        if right {
            (hp, width, 0, hp)
        } else {
            (0, hp, hp, width)
        }
    }

    fn render_window(
        &mut self,
        y: u16,
        x_start: usize,
        x_end: usize,
        interlace2: bool,
        sh_mode: bool,
    ) {
        let h40 = self.is_h40();
        let win_base = if h40 {
            usize::from(self.regs[3] & 0x3C) << 10
        } else {
            usize::from(self.regs[3] & 0x3E) << 10
        };
        let w_cells = if h40 { 64usize } else { 32usize };
        let cell_h = if interlace2 { 16usize } else { 8usize };
        let tile_shift = if interlace2 { 6usize } else { 5usize };
        let field_y = if interlace2 {
            usize::from(y) * 2 + usize::from(self.odd_frame)
        } else {
            usize::from(y)
        };
        let tile_y = if interlace2 {
            field_y >> 4
        } else {
            field_y >> 3
        };
        let row_in_tile = field_y & (cell_h - 1);

        let mut x = x_start;
        while x < x_end {
            let tile_x = x >> 3;
            let nt_addr = (win_base + (tile_y * w_cells + tile_x) * 2) & 0xFFFE;
            let entry = u16::from_be_bytes([self.vram[nt_addr], self.vram[nt_addr + 1]]);

            let high_prio = (entry & 0x8000) != 0;
            let pal_base = (((entry >> 13) & 0x03) as u8) << 4;
            let vflip = (entry & 0x1000) != 0;
            let hflip = (entry & 0x0800) != 0;
            let tile_id = usize::from(entry & 0x07FF);

            let fy = if vflip {
                (cell_h - 1) - row_in_tile
            } else {
                row_in_tile
            };
            let pat_addr = ((tile_id << tile_shift) + fy * 4) & 0xFFFC;
            let row_pixels = u32::from_be_bytes([
                self.vram[pat_addr],
                self.vram[pat_addr + 1],
                self.vram[pat_addr + 2],
                self.vram[pat_addr + 3],
            ]);

            let fine_x_start = x & 7;
            let span = (8 - fine_x_start).min(x_end - x);
            for i in 0..span {
                let px_x = x + i;
                let fx = fine_x_start + i;
                let shift = if hflip { fx * 4 } else { (7 - fx) * 4 };
                let color_nibble = ((row_pixels >> shift) & 0x0F) as u8;

                let old_meta = self.line_meta[px_x];
                let old_high = (old_meta & 1) != 0;
                let mut intensity = (old_meta >> 2) & 0x03;

                if sh_mode && high_prio && intensity == 0 {
                    intensity = 1;
                }

                if color_nibble != 0 && (high_prio || !old_high) {
                    self.line_color[px_x] = pal_base | color_nibble;
                    let new_high = u8::from(high_prio || old_high);
                    self.line_meta[px_x] =
                        (old_meta & 0x02) | LINE_META_OPAQUE | new_high | (intensity << 2);
                } else if sh_mode && high_prio {
                    self.line_meta[px_x] =
                        (old_meta & (LINE_META_OPAQUE | 0x02)) | (old_meta & 1) | (intensity << 2);
                }
            }
            x += span;
        }
    }

    fn render_sprites(&mut self, y: u16, width: usize, interlace2: bool, sh_mode: bool) {
        let h40 = self.is_h40();
        let sat_base = if h40 {
            usize::from(self.regs[5] & 0x7E) << 9
        } else {
            usize::from(self.regs[5] & 0x7F) << 9
        };
        let max_total_sprites: usize = if h40 { 80 } else { 64 };
        let max_per_line: usize = if self.options.sprite_limit {
            if h40 {
                20
            } else {
                16
            }
        } else {
            max_total_sprites
        };
        let max_pixels_per_line: usize = if self.options.sprite_limit {
            width
        } else {
            usize::MAX
        };

        let cell_h: u16 = if interlace2 { 16 } else { 8 };
        let y_origin: i32 = if interlace2 { 256 } else { 128 };
        let scan_y: i32 = if interlace2 {
            i32::from(y) * 2 + i32::from(self.odd_frame)
        } else {
            i32::from(y)
        };

        // Pass 1: Walk sprite link chain from index 0 and collect sprites intersecting scanline `y`.
        let mut count = 0usize;
        let mut sprite_idx = 0usize;
        let mut visited = 0usize;
        let mut saw_nonzero_x = false;

        while visited < max_total_sprites {
            visited += 1;
            let entry_addr = (sat_base + sprite_idx * 8) & 0xFFF8;
            let w0 = u16::from_be_bytes([self.vram[entry_addr], self.vram[entry_addr + 1]]);
            let w1 = u16::from_be_bytes([self.vram[entry_addr + 2], self.vram[entry_addr + 3]]);
            let w2 = u16::from_be_bytes([self.vram[entry_addr + 4], self.vram[entry_addr + 5]]);
            let w3 = u16::from_be_bytes([self.vram[entry_addr + 6], self.vram[entry_addr + 7]]);

            let raw_y = if interlace2 {
                i32::from(w0 & 0x03FF)
            } else {
                i32::from(w0 & 0x01FF)
            };
            let spr_y = raw_y - y_origin;
            let w_cells = (((w1 >> 10) & 0x03) + 1) as u8;
            let h_cells = (((w1 >> 8) & 0x03) + 1) as u8;
            let spr_h_px = i32::from(h_cells) * i32::from(cell_h);
            let link = usize::from((w1 & 0x7F) as u8);

            if scan_y >= spr_y && scan_y < spr_y + spr_h_px {
                if count >= max_per_line {
                    self.sprite_overflow = true;
                    break;
                }
                let raw_x = w3 & 0x01FF;
                if raw_x == 0 {
                    // Sprite X == 0 hardware masking: stops further lower-priority sprites on this line.
                    if saw_nonzero_x {
                        break;
                    }
                } else {
                    saw_nonzero_x = true;
                    self.line_sprites[count] = ActiveSprite {
                        x: (raw_x as i16) - 128,
                        y_in_sprite: (scan_y - spr_y) as u16,
                        width_cells: w_cells,
                        height_cells: h_cells,
                        tile_index: w2 & 0x07FF,
                        pal_base: (((w2 >> 13) & 0x03) as u8) << 4,
                        hflip: (w2 & 0x0800) != 0,
                        vflip: (w2 & 0x1000) != 0,
                        high_prio: (w2 & 0x8000) != 0,
                    };
                    count += 1;
                }
            }

            if link == 0 || link >= max_total_sprites {
                break;
            }
            sprite_idx = link;
        }

        // Pass 2: Rasterize collected sprites in priority order (index 0 = highest).
        let tile_shift = if interlace2 { 6usize } else { 5usize };
        let mut pixels_budget = 0usize;

        for i in 0..count {
            let spr = self.line_sprites[i];
            let spr_w_px = usize::from(spr.width_cells) * 8;
            if pixels_budget >= max_pixels_per_line {
                self.sprite_overflow = true;
                break;
            }
            let spr_h_px = usize::from(spr.height_cells) * usize::from(cell_h);
            let local_y = if spr.vflip {
                spr_h_px - 1 - usize::from(spr.y_in_sprite)
            } else {
                usize::from(spr.y_in_sprite)
            };
            let cell_row = if interlace2 {
                local_y >> 4
            } else {
                local_y >> 3
            };
            let fine_y = local_y & (usize::from(cell_h) - 1);

            // Mega Drive sprites are stored column-major (height_cells per column).
            for cell_col in 0..usize::from(spr.width_cells) {
                if pixels_budget >= max_pixels_per_line {
                    self.sprite_overflow = true;
                    break;
                }
                pixels_budget += 8;

                let src_col = if spr.hflip {
                    usize::from(spr.width_cells) - 1 - cell_col
                } else {
                    cell_col
                };
                let tile_id = usize::from(spr.tile_index)
                    .wrapping_add(src_col * usize::from(spr.height_cells) + cell_row)
                    & 0x07FF;
                let pat_addr = ((tile_id << tile_shift) + fine_y * 4) & 0xFFFC;
                let row_pixels = u32::from_be_bytes([
                    self.vram[pat_addr],
                    self.vram[pat_addr + 1],
                    self.vram[pat_addr + 2],
                    self.vram[pat_addr + 3],
                ]);
                if row_pixels == 0 {
                    continue;
                }

                let cell_screen_x = i32::from(spr.x) + (cell_col as i32) * 8;
                for px in 0..8usize {
                    let sx = cell_screen_x + (px as i32);
                    if sx < 0 || (sx as usize) >= width {
                        continue;
                    }
                    let shift = if spr.hflip { px * 4 } else { (7 - px) * 4 };
                    let color_nibble = ((row_pixels >> shift) & 0x0F) as u8;
                    if color_nibble == 0 {
                        continue;
                    }
                    let sx_u = sx as usize;
                    let meta = self.line_meta[sx_u];
                    if (meta & 0x02) != 0 {
                        // Two opaque sprite pixels overlapped -> set sprite collision flag!
                        self.sprite_collision = true;
                        continue;
                    }

                    // Mark sprite pixel occupied so lower-priority sprites cannot overwrite it.
                    let bg_high = (meta & 0x01) != 0;
                    let mut intensity = (meta >> 2) & 0x03;
                    let color_idx = spr.pal_base | color_nibble;

                    if sh_mode && (color_idx == 0x3E || color_idx == 0x3F) {
                        // Shadow / Highlight sprite operator pixel: modifies underlying BG intensity
                        // without replacing the pixel's color (only when sprite wins priority).
                        if spr.high_prio || !bg_high {
                            if color_idx == 0x3E {
                                // Highlight operator: Shadow -> Normal, Normal -> Highlight
                                intensity = (intensity + 1).min(2);
                            } else {
                                // Shadow operator: Highlight -> Normal, Normal -> Shadow
                                intensity = intensity.saturating_sub(1);
                            }
                        }
                        self.line_meta[sx_u] =
                            (meta & (LINE_META_OPAQUE | 0x01)) | 0x02 | (intensity << 2);
                    } else if spr.high_prio || !bg_high {
                        self.line_color[sx_u] = color_idx;
                        let spr_intensity = if sh_mode {
                            // High-priority sprite or palette index 0x0E/0x1E/0x2E forces Normal intensity.
                            let force_normal = spr.high_prio || color_nibble == 0x0E;
                            if force_normal {
                                1u8
                            } else {
                                intensity
                            }
                        } else {
                            intensity
                        };
                        self.line_meta[sx_u] =
                            (meta & 0x01) | LINE_META_OPAQUE | 0x02 | (spr_intensity << 2);
                    } else {
                        self.line_meta[sx_u] =
                            (meta & (LINE_META_OPAQUE | 0x01)) | 0x02 | (intensity << 2);
                    }
                }
            }
            let _ = spr_w_px;
        }
    }

    fn write_solid_scanline(&mut self, y: u16, width: usize, interlace2: bool, rgba: [u8; 4]) {
        if interlace2 {
            let field = usize::from(self.odd_frame);
            let row0 = usize::from(y) * 2 + field;
            self.fill_fb_row(row0, width, rgba);
            if self.options.deinterlace_bob {
                let row1 = usize::from(y) * 2 + (field ^ 1);
                self.fill_fb_row(row1, width, rgba);
            }
        } else {
            self.fill_fb_row(usize::from(y), width, rgba);
        }
    }

    #[inline]
    fn fill_fb_row(&mut self, row: usize, width: usize, rgba: [u8; 4]) {
        if row >= usize::from(MD_DISPLAY_MAX_HEIGHT) {
            return;
        }
        let row_start = row * usize::from(MD_DISPLAY_MAX_WIDTH) * 4;
        let slice = &mut self.framebuffer[row_start..row_start + width * 4];
        for px in slice.chunks_exact_mut(4) {
            px.copy_from_slice(&rgba);
        }
    }

    fn commit_scanline_rgba(&mut self, y: u16, width: usize, interlace2: bool) {
        let target_row = if interlace2 {
            usize::from(y) * 2 + usize::from(self.odd_frame)
        } else {
            usize::from(y)
        };
        if target_row >= usize::from(MD_DISPLAY_MAX_HEIGHT) {
            return;
        }

        let stride = usize::from(MD_DISPLAY_MAX_WIDTH) * 4;
        let row_start = target_row * stride;

        if self.options.composite_blend {
            // Optional horizontal composite/dither blend pass (smooths 1px vertical dithering).
            let mut prev = [0u8; 4];
            for x in 0..width {
                let idx = usize::from(self.line_color[x] & 0x3F);
                let intensity = usize::from((self.line_meta[x] >> 2) & 0x03).min(2);
                let cur = self.cram_rgba[intensity][idx];
                let out = if x == 0 {
                    cur
                } else {
                    [
                        ((u16::from(prev[0]) + u16::from(cur[0])) >> 1) as u8,
                        ((u16::from(prev[1]) + u16::from(cur[1])) >> 1) as u8,
                        ((u16::from(prev[2]) + u16::from(cur[2])) >> 1) as u8,
                        255,
                    ]
                };
                prev = cur;
                let off = row_start + x * 4;
                self.framebuffer[off..off + 4].copy_from_slice(&out);
            }
        } else {
            for x in 0..width {
                let idx = usize::from(self.line_color[x] & 0x3F);
                let intensity = usize::from((self.line_meta[x] >> 2) & 0x03).min(2);
                let rgba = self.cram_rgba[intensity][idx];
                let off = row_start + x * 4;
                self.framebuffer[off..off + 4].copy_from_slice(&rgba);
            }
        }

        // Bob deinterlacing duplicates active field scanline onto the paired field row.
        if interlace2 && self.options.deinterlace_bob {
            let pair_row = usize::from(y) * 2 + (usize::from(self.odd_frame) ^ 1);
            if pair_row < usize::from(MD_DISPLAY_MAX_HEIGHT) {
                let pair_start = pair_row * stride;
                let byte_len = width * 4;
                self.framebuffer
                    .copy_within(row_start..row_start + byte_len, pair_start);
            }
        }
    }

    pub fn save_state(&self) -> VdpSaveState {
        VdpSaveState {
            regs: self.regs,
            vram: self.vram.to_vec(),
            cram: self.cram.to_vec(),
            vsram: self.vsram.to_vec(),
            addr: self.addr,
            code: self.code,
            pending_ctrl: self.pending_ctrl,
            read_buffer: self.read_buffer,
            fifo_len: self.fifo_len,
            dma_fill_pending: self.dma_fill_pending,
            dma_busy: self.dma_busy,
            is_pal: self.is_pal,
            in_vblank: self.in_vblank,
            in_hblank: self.in_hblank,
            odd_frame: self.odd_frame,
            vint_flag: self.vint_flag,
            vint_pending: self.vint_pending,
            hint_pending: self.hint_pending,
            hint_counter: self.hint_counter,
            sprite_overflow: self.sprite_overflow,
            sprite_collision: self.sprite_collision,
            hv_latched: self.hv_latched,
            current_line: self.current_line,
            line_master_pos: self.line_master_pos,
            options: self.options,
        }
    }

    pub fn load_state(&mut self, st: &VdpSaveState) {
        self.regs = st.regs;
        self.vram.fill(0);
        let nv = st.vram.len().min(VDP_VRAM_BYTES);
        self.vram[..nv].copy_from_slice(&st.vram[..nv]);
        self.cram.fill(0);
        let nc = st.cram.len().min(VDP_CRAM_ENTRIES);
        self.cram[..nc].copy_from_slice(&st.cram[..nc]);
        self.vsram.fill(0);
        let nvs = st.vsram.len().min(VDP_VSRAM_ENTRIES);
        self.vsram[..nvs].copy_from_slice(&st.vsram[..nvs]);
        self.addr = st.addr;
        self.code = st.code;
        self.pending_ctrl = st.pending_ctrl;
        self.read_buffer = st.read_buffer;
        self.fifo_len = st.fifo_len;
        self.dma_fill_pending = st.dma_fill_pending;
        self.pending_68k_dma = None;
        self.dma_busy = st.dma_busy;
        self.is_pal = st.is_pal;
        self.in_vblank = st.in_vblank;
        self.in_hblank = st.in_hblank;
        self.odd_frame = st.odd_frame;
        self.vint_flag = st.vint_flag;
        self.vint_pending = st.vint_pending;
        self.hint_pending = st.hint_pending;
        self.hint_counter = st.hint_counter;
        self.sprite_overflow = st.sprite_overflow;
        self.sprite_collision = st.sprite_collision;
        self.hv_latched = st.hv_latched;
        self.current_line = st.current_line;
        self.line_master_pos = st.line_master_pos;
        self.options = st.options;
        self.rebuild_cram_luts();
    }
}
