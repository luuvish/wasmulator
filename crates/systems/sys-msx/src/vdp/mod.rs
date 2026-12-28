// SPDX-License-Identifier: MIT
//! Unified Clean-Room Scanline/Catch-Up **TMS9918A / V9938 / V9958** Video Display Processor.
//!
//! - Supports all MSX1/MSX2/MSX2+ display modes: Screen 0 (40-col & 80-col with blink),
//!   Screen 1, Screen 2, Screen 3, Screen 4, Screen 5 (`256×212` 16c), Screen 6 (`512×212` 4c),
//!   Screen 7 (`512×212` 16c), Screen 8 (`256×212` RGB332), Screen 10/11 (V9958 YAE), Screen 12
//!   (V9958 YJK 19,268-color), plus interlaced `256×424` / `512×424`.
//! - Programmable 16-entry RGB333 (512-color) palette, vertical scroll (`R#23`), V9958 2-page
//!   horizontal smooth scroll (`R#25..=R#27`), Sprite Mode 1 & Mode 2, full VDP Command Engine
//!   (all 12 commands + 10 logical ops), Status `S#0..=S#9`, VBlank & Line IRQs, and bit-exact
//!   `wasm32 + simd128` / scalar YJK/YAE conversion.

pub mod commands;
pub mod palette;
mod render;
mod sprites;

use serde::{Deserialize, Serialize};
use wasmulator_core_api::{CoreError, InterlaceField};

use crate::profile::{MsxRegion, MSX_Z80_CYCLES_PER_LINE};
use commands::VdpCommandEngine;
use palette::{rgb333_to_rgba, TMS9918A_PALETTE, V9938_DEFAULT_RGB333};

/// Maximum MSX VDP output framebuffer width (`512` pixels in Screen 0 80-col, 6, 7).
pub const VDP_MAX_WIDTH: usize = 512;
/// Maximum MSX VDP output framebuffer height (`424` scanlines in interlaced 212-line modes).
pub const VDP_MAX_HEIGHT: usize = 424;
/// Z80 cycle offset within a 228-cycle scanline where HSync + left border ends and active pixels
/// begin (~42 dot clocks = `28` Z80 cycles, strictly greater than the 23-cycle maximum Z80
/// instruction length so frame-wrap instruction overshoot cannot overwrite Frame N row 0 before
/// presentation).
pub const VDP_ACTIVE_START_CYCLE: u32 = 28;
/// Z80 cycle offset within a 228-cycle scanline where active display ends and HBlank begins
/// (`256 / 342 * 228 ≈ 171`, rounded to `172` matching V9938/V9958 HR and FH timing).
pub const VDP_HBLANK_START_CYCLE: u32 = 172;

/// VDP silicon generation.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum VdpChip {
    /// Texas Instruments TMS9918A / TMS9929A (MSX1, 16 KiB VRAM, Screens 0..3, Sprite Mode 1).
    Tms9918a,
    /// Yamaha V9938 (MSX2, 128 KiB VRAM, Screens 0..8, Sprite Mode 2, VDP commands, Line IRQ).
    V9938,
    /// Yamaha V9958 (MSX2+, 128 KiB VRAM + H-scroll R#25..R#27 + YJK/YAE Screens 10/11/12).
    #[default]
    V9958,
}

impl VdpChip {
    #[inline]
    pub const fn vram_size(self) -> usize {
        match self {
            Self::Tms9918a => 16 * 1024,
            Self::V9938 | Self::V9958 => 128 * 1024,
        }
    }

    /// 5-bit VDP hardware ID reported in `S#1` bits `5..=1` (`0` = V9938, `2` = V9958).
    #[inline]
    pub const fn status1_id_bits(self) -> u8 {
        match self {
            Self::Tms9918a | Self::V9938 => 0x00,
            Self::V9958 => 0x04, // ID = 2 << 1
        }
    }
}

/// Decoded MSX display mode from `R#0`/`R#1`/`R#25`.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ScreenMode {
    /// Screen 0 (40-column text, `256px` with 8px side borders).
    Text1,
    /// Screen 0 (80-column text with blink attribute table, `512px` with 16px side borders).
    Text2,
    /// Screen 1 (Graphics 1: 32×24 tiles, 32-byte color table).
    Graphics1,
    /// Screen 2 (Graphics 2: 32×24 tiles, 3-bank pattern & color tables, Sprite Mode 1).
    Graphics2,
    /// Screen 3 (Multicolor: 64×48 4×4 color blocks).
    Multicolor,
    /// Screen 4 (Graphics 3: Screen 2 tile layout + Sprite Mode 2).
    Graphics3,
    /// Screen 5 (Graphics 4: `256×212` 4bpp 16-color bitmap).
    Graphics4,
    /// Screen 6 (Graphics 5: `512×212` 2bpp 4-color bitmap).
    Graphics5,
    /// Screen 7 (Graphics 6: `512×212` 4bpp 16-color bitmap, interleaved VRAM).
    Graphics6,
    /// Screen 8 (Graphics 7: `256×212` 8bpp GRB332 bitmap, interleaved VRAM).
    Graphics7,
    /// Screen 10 / 11 (V9958 YAE: YJK + 16-color palette attribute, interleaved VRAM).
    Yae,
    /// Screen 12 (V9958 YJK: 19,268-color bitmap, interleaved VRAM).
    Yjk,
}

impl ScreenMode {
    /// Horizontal output width in pixels (`256` or `512`).
    #[inline]
    pub const fn pixel_width(self) -> u16 {
        match self {
            Self::Text2 | Self::Graphics5 | Self::Graphics6 => 512,
            _ => 256,
        }
    }

    /// Returns `true` for modes using Sprite Mode 2 (8 sprites/line, color table at `SAT - 0x200`).
    #[inline]
    pub const fn uses_sprite_mode_2(self) -> bool {
        matches!(
            self,
            Self::Graphics3
                | Self::Graphics4
                | Self::Graphics5
                | Self::Graphics6
                | Self::Graphics7
                | Self::Yae
                | Self::Yjk
        )
    }

    /// Returns `true` for V9938/V9958 modes using dual-bank interleaved DRAM addressing.
    #[inline]
    pub const fn is_interleaved_vram(self) -> bool {
        matches!(
            self,
            Self::Graphics6 | Self::Graphics7 | Self::Yae | Self::Yjk
        )
    }
}

/// Read-only inspection snapshot for CLI/TUI video debugger and tests.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VdpInspectorSnapshot {
    pub chip: VdpChip,
    pub screen_mode: ScreenMode,
    pub width: u16,
    pub height: u16,
    pub interlace_field: InterlaceField,
    pub scanline: u16,
    pub frame_count: u64,
    pub irq_line: bool,
    pub vram_size: usize,
    pub registers: Vec<u8>,
    pub palette_rgb333: [(u8, u8, u8); 16],
    pub palette_rgba: [[u8; 4]; 16],
}

mod serde_regs_64 {
    use serde::{Deserialize, Deserializer, Serialize, Serializer};

    pub fn serialize<S: Serializer>(regs: &[u8; 64], s: S) -> Result<S::Ok, S::Error> {
        let lo: &[u8; 32] = regs[0..32].try_into().unwrap();
        let hi: &[u8; 32] = regs[32..64].try_into().unwrap();
        (lo, hi).serialize(s)
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<[u8; 64], D::Error> {
        let (lo, hi): ([u8; 32], [u8; 32]) = Deserialize::deserialize(d)?;
        let mut out = [0u8; 64];
        out[0..32].copy_from_slice(&lo);
        out[32..64].copy_from_slice(&hi);
        Ok(out)
    }
}

fn default_vdp_framebuffer() -> Vec<u8> {
    vec![0u8; VDP_MAX_WIDTH * VDP_MAX_HEIGHT * 4]
}

/// Serializable VDP register/status/command state excluding VRAM bytes (saved separately in `"VRAM"`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct VdpCoreState {
    pub chip: VdpChip,
    pub region: MsxRegion,
    #[serde(with = "serde_regs_64")]
    pub regs: [u8; 64],
    pub palette_rgb333: [(u8, u8, u8); 16],
    pub vram_addr: u32,
    pub read_buffer: u8,
    pub control_latch: bool,
    pub control_first: u8,
    pub palette_latch: bool,
    pub palette_first: u8,
    pub status_vblank: bool,
    pub status_5th_sprite: bool,
    pub status_collision: bool,
    pub status_5th_sprite_num: u8,
    pub status_line_irq: bool,
    pub in_vblank: bool,
    pub in_hblank: bool,
    pub collision_x: u16,
    pub collision_y: u16,
    pub scanline: u16,
    pub line_cycle: u32,
    pub frame_count: u64,
    pub frame_complete: bool,
    pub odd_field: bool,
    pub blink_counter: u16,
    pub blink_phase_alt: bool,
    pub cmd: VdpCommandEngine,
}

/// Complete unified TMS9918A / V9938 / V9958 Video Display Processor state.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Vdp {
    pub(crate) chip: VdpChip,
    pub(crate) region: MsxRegion,
    #[serde(with = "serde_regs_64")]
    pub(crate) regs: [u8; 64],
    pub(crate) vram: Vec<u8>,
    pub(crate) vram_mask: u32,
    pub(crate) palette_rgb333: [(u8, u8, u8); 16],
    pub(crate) palette_rgba: [[u8; 4]; 16],

    // Port $98/$99/$9A address & latch state
    pub(crate) vram_addr: u32,
    pub(crate) read_buffer: u8,
    pub(crate) control_latch: bool,
    pub(crate) control_first: u8,
    pub(crate) palette_latch: bool,
    pub(crate) palette_first: u8,

    // Status register flags (S#0..S#6)
    pub(crate) status_vblank: bool,
    pub(crate) status_5th_sprite: bool,
    pub(crate) status_collision: bool,
    pub(crate) status_5th_sprite_num: u8,
    pub(crate) status_line_irq: bool,
    pub(crate) in_vblank: bool,
    pub(crate) in_hblank: bool,
    pub(crate) collision_x: u16,
    pub(crate) collision_y: u16,

    // Scanline, frame, interlace & Text 2 blink state
    pub(crate) scanline: u16,
    pub(crate) line_cycle: u32,
    pub(crate) frame_count: u64,
    pub(crate) frame_complete: bool,
    pub(crate) odd_field: bool,
    pub(crate) blink_counter: u16,
    pub(crate) blink_phase_alt: bool,

    // Hardware VDP Command Engine (V9938/V9958)
    pub(crate) cmd: VdpCommandEngine,

    /// Pre-allocated RGBA8888 framebuffer (`512 × 424 × 4` bytes; skipped in SaveState).
    #[serde(skip, default = "default_vdp_framebuffer")]
    pub(crate) framebuffer: Vec<u8>,
}

impl Vdp {
    /// Creates a new VDP for `chip` and `region` with deterministic power-on state.
    pub fn new(chip: VdpChip, region: MsxRegion) -> Self {
        let vram_len = chip.vram_size();
        let mut vdp = Self {
            chip,
            region,
            regs: [0u8; 64],
            vram: vec![0u8; vram_len],
            vram_mask: (vram_len - 1) as u32,
            palette_rgb333: V9938_DEFAULT_RGB333,
            palette_rgba: TMS9918A_PALETTE,
            vram_addr: 0,
            read_buffer: 0,
            control_latch: false,
            control_first: 0,
            palette_latch: false,
            palette_first: 0,
            status_vblank: false,
            status_5th_sprite: false,
            status_collision: false,
            status_5th_sprite_num: 31,
            status_line_irq: false,
            in_vblank: false,
            in_hblank: false,
            collision_x: 0,
            collision_y: 0,
            scanline: 0,
            line_cycle: 0,
            frame_count: 0,
            frame_complete: false,
            odd_field: false,
            blink_counter: 0,
            blink_phase_alt: false,
            cmd: VdpCommandEngine::default(),
            framebuffer: default_vdp_framebuffer(),
        };
        vdp.reset(true);
        vdp
    }

    /// Resets VDP registers, palette, status flags, command engine, and (on hard reset) VRAM.
    pub fn reset(&mut self, hard: bool) {
        self.regs = [0u8; 64];
        if self.region == MsxRegion::Pal && self.chip != VdpChip::Tms9918a {
            self.regs[9] = 0x02; // NT = 1 (PAL 50 Hz bit)
        }
        self.palette_rgb333 = V9938_DEFAULT_RGB333;
        self.rebuild_palette_rgba();

        self.vram_addr = 0;
        self.read_buffer = 0;
        self.control_latch = false;
        self.control_first = 0;
        self.palette_latch = false;
        self.palette_first = 0;

        self.status_vblank = false;
        self.status_5th_sprite = false;
        self.status_collision = false;
        self.status_5th_sprite_num = 31;
        self.status_line_irq = false;
        self.in_vblank = false;
        self.in_hblank = false;
        self.collision_x = 0;
        self.collision_y = 0;

        self.scanline = 0;
        self.line_cycle = 0;
        self.frame_complete = false;
        self.odd_field = false;
        self.blink_counter = 0;
        self.blink_phase_alt = false;
        self.cmd.reset();

        if hard {
            self.frame_count = 0;
            self.vram.fill(0);
            self.framebuffer.fill(0);
        }
    }

    fn rebuild_palette_rgba(&mut self) {
        if self.chip == VdpChip::Tms9918a {
            self.palette_rgba = TMS9918A_PALETTE;
        } else {
            for (i, &(r, g, b)) in self.palette_rgb333.iter().enumerate() {
                self.palette_rgba[i] = rgb333_to_rgba(r, g, b);
            }
        }
    }

    #[inline]
    pub const fn chip(&self) -> VdpChip {
        self.chip
    }

    #[inline]
    pub const fn region(&self) -> MsxRegion {
        self.region
    }

    /// Decodes the active [`ScreenMode`] from `R#0`, `R#1`, and (on V9958) `R#25`.
    #[inline]
    pub fn screen_mode(&self) -> ScreenMode {
        let m1 = (self.regs[1] >> 4) & 1;
        let m2 = (self.regs[1] >> 3) & 1;
        let m3 = (self.regs[0] >> 1) & 1;
        let (m4, m5) = if self.chip == VdpChip::Tms9918a {
            (0, 0)
        } else {
            ((self.regs[0] >> 2) & 1, (self.regs[0] >> 3) & 1)
        };
        let bits = (m5 << 4) | (m4 << 3) | (m3 << 2) | (m2 << 1) | m1;
        match bits {
            0b00001 => ScreenMode::Text1,
            0b01001 => ScreenMode::Text2,
            0b00000 => ScreenMode::Graphics1,
            0b00100 => ScreenMode::Graphics2,
            0b00010 => ScreenMode::Multicolor,
            0b01000 => ScreenMode::Graphics3,
            0b01100 => ScreenMode::Graphics4,
            0b10000 => ScreenMode::Graphics5,
            0b10100 => ScreenMode::Graphics6,
            0b11100 => {
                if self.chip == VdpChip::V9958 && (self.regs[25] & 0x08) != 0 {
                    if (self.regs[25] & 0x10) != 0 {
                        ScreenMode::Yae
                    } else {
                        ScreenMode::Yjk
                    }
                } else {
                    ScreenMode::Graphics7
                }
            }
            _ => ScreenMode::Graphics1,
        }
    }

    /// Active vertical line count per field (`192` or `212`).
    #[inline]
    pub const fn active_lines(&self) -> u16 {
        if !matches!(self.chip, VdpChip::Tms9918a) && (self.regs[9] & 0x80) != 0 {
            212
        } else {
            192
        }
    }

    /// Returns `true` when V9938/V9958 interlace mode (`R#9` bit 3 `IL`) is enabled.
    #[inline]
    pub const fn is_interlaced(&self) -> bool {
        !matches!(self.chip, VdpChip::Tms9918a) && (self.regs[9] & 0x08) != 0
    }

    /// Current framebuffer dimensions `(width, height)` (up to `512 × 424`).
    #[inline]
    pub fn output_dimensions(&self) -> (u16, u16) {
        let w = self.screen_mode().pixel_width();
        let h = if self.is_interlaced() {
            self.active_lines() * 2
        } else {
            self.active_lines()
        };
        (w, h)
    }

    /// Current [`InterlaceField`] (`Progressive`, `Even`, or `Odd`).
    #[inline]
    pub const fn interlace_field(&self) -> InterlaceField {
        if !self.is_interlaced() {
            InterlaceField::Progressive
        } else if self.odd_field {
            InterlaceField::Odd
        } else {
            InterlaceField::Even
        }
    }

    /// Active IRQ output line asserted to Z80 `/INT` (`(F && IE0) || (FH && IE1)`).
    #[inline]
    pub const fn irq_line(&self) -> bool {
        let vblank_irq = self.status_vblank && (self.regs[1] & 0x20) != 0;
        let line_irq = !matches!(self.chip, VdpChip::Tms9918a)
            && self.status_line_irq
            && (self.regs[0] & 0x10) != 0;
        vblank_irq || line_irq
    }

    #[inline]
    pub const fn scanline(&self) -> u16 {
        self.scanline
    }

    #[inline]
    pub const fn frame_count(&self) -> u64 {
        self.frame_count
    }

    #[inline]
    pub const fn frame_complete(&self) -> bool {
        self.frame_complete
    }

    #[inline]
    pub fn clear_frame_complete(&mut self) {
        self.frame_complete = false;
    }

    /// Maps a logical 17-bit VRAM address onto physical DRAM accounting for V9938/V9958
    /// dual-bank interleaving in Screen 7 / 8 / 10 / 11 / 12.
    #[inline(always)]
    pub(crate) fn physical_vram_addr(&self, logical: u32) -> usize {
        let a = logical & self.vram_mask;
        if self.chip != VdpChip::Tms9918a && self.screen_mode().is_interleaved_vram() {
            (((a & 1) << 16) | ((a >> 1) & 0xFFFF)) as usize
        } else {
            a as usize
        }
    }

    #[inline(always)]
    pub(crate) fn vram_read_logical(&self, logical: u32) -> u8 {
        let idx = self.physical_vram_addr(logical);
        self.vram[idx]
    }

    #[inline(always)]
    pub(crate) fn vram_write_logical(&mut self, logical: u32, value: u8) {
        let idx = self.physical_vram_addr(logical);
        self.vram[idx] = value;
    }

    // --- Table base address helpers ---

    #[inline]
    pub(crate) fn name_table_base(&self) -> u32 {
        let mask = if self.chip == VdpChip::Tms9918a {
            0x0F
        } else {
            0x7F
        };
        (u32::from(self.regs[2] & mask) << 10) & self.vram_mask
    }

    #[inline]
    pub(crate) fn color_table_base(&self) -> u32 {
        if self.chip == VdpChip::Tms9918a {
            (u32::from(self.regs[3]) << 6) & self.vram_mask
        } else {
            ((u32::from(self.regs[10] & 0x07) << 14) | (u32::from(self.regs[3]) << 6))
                & self.vram_mask
        }
    }

    #[inline]
    pub(crate) fn pattern_gen_base(&self) -> u32 {
        let mask = if self.chip == VdpChip::Tms9918a {
            0x07
        } else {
            0x3F
        };
        (u32::from(self.regs[4] & mask) << 11) & self.vram_mask
    }

    #[inline]
    pub(crate) fn sprite_attr_base_mode1(&self) -> u32 {
        if self.chip == VdpChip::Tms9918a {
            (u32::from(self.regs[5] & 0x7F) << 7) & self.vram_mask
        } else {
            ((u32::from(self.regs[11] & 0x03) << 15) | (u32::from(self.regs[5]) << 7))
                & self.vram_mask
        }
    }

    #[inline]
    pub(crate) fn sprite_attr_base_mode2(&self) -> u32 {
        ((u32::from(self.regs[11] & 0x03) << 15) | (u32::from(self.regs[5] & 0xFC) << 7))
            & self.vram_mask
    }

    #[inline]
    pub(crate) fn sprite_gen_base(&self) -> u32 {
        let mask = if self.chip == VdpChip::Tms9918a {
            0x07
        } else {
            0x3F
        };
        (u32::from(self.regs[6] & mask) << 11) & self.vram_mask
    }

    // --- Z80 I/O Ports ($98..=$9B) ---

    /// Reads VDP I/O port (`port & 0x03`: `0=$98`, `1=$99`).
    pub fn read_port(&mut self, port: u8) -> u8 {
        match port & 0x03 {
            0 => self.read_data(),
            1 => self.read_status(),
            _ => 0xFF,
        }
    }

    /// Writes VDP I/O port (`port & 0x03`: `0=$98`, `1=$99`, `2=$9A`, `3=$9B`).
    pub fn write_port(&mut self, port: u8, value: u8) {
        match port & 0x03 {
            0 => self.write_data(value),
            1 => self.write_control(value),
            2 => self.write_palette(value),
            3 => self.write_indirect_register(value),
            _ => {}
        }
    }

    /// Port `$98` read: returns prefetched VRAM byte, reloads buffer, and auto-increments address.
    pub fn read_data(&mut self) -> u8 {
        self.control_latch = false;
        let out = self.read_buffer;
        self.read_buffer = self.vram_read_logical(self.vram_addr);
        self.vram_addr = (self.vram_addr.wrapping_add(1)) & self.vram_mask;
        out
    }

    /// Port `$98` write: writes VRAM byte, updates buffer, and auto-increments address.
    pub fn write_data(&mut self, value: u8) {
        self.control_latch = false;
        self.vram_write_logical(self.vram_addr, value);
        self.read_buffer = value;
        self.vram_addr = (self.vram_addr.wrapping_add(1)) & self.vram_mask;
    }

    /// Port `$99` read: returns selected status register `S#0..=S#9` (`R#15 & 0x0F`).
    pub fn read_status(&mut self) -> u8 {
        self.control_latch = false;
        let sel = if self.chip == VdpChip::Tms9918a {
            0
        } else {
            self.regs[15] & 0x0F
        };
        match sel {
            0 => {
                let val = (u8::from(self.status_vblank) << 7)
                    | (u8::from(self.status_5th_sprite) << 6)
                    | (u8::from(self.status_collision) << 5)
                    | (self.status_5th_sprite_num & 0x1F);
                self.status_vblank = false;
                self.status_5th_sprite = false;
                self.status_collision = false;
                val
            }
            1 => {
                let val = self.chip.status1_id_bits() | u8::from(self.status_line_irq);
                self.status_line_irq = false;
                val
            }
            2 => {
                (u8::from(self.cmd.transfer_ready) << 7)
                    | (u8::from(self.in_vblank) << 6)
                    | (u8::from(self.in_hblank) << 5)
                    | (u8::from(self.cmd.border_detected) << 4)
                    | 0x0C
                    | (u8::from(self.odd_field) << 1)
                    | u8::from(self.cmd.executing)
            }
            3 => (self.collision_x & 0xFF) as u8,
            4 => 0xFE | (((self.collision_x >> 8) as u8) & 0x01),
            5 => (self.collision_y & 0xFF) as u8,
            6 => 0xFC | (((self.collision_y >> 8) as u8) & 0x03),
            7 => self.command_read_color(),
            8 => (self.cmd.search_x & 0xFF) as u8,
            9 => 0xFE | (((self.cmd.search_x >> 8) as u8) & 0x01),
            _ => 0xFF,
        }
    }

    /// Port `$99` write: 2-byte control latch for VRAM address setup or direct register write.
    ///
    /// First byte latches into `control_first` without disturbing `vram_addr` so register writes
    /// (such as C-BIOS `INIPLT` calling `SETWRT` followed by `WRTVDP R#16`) preserve the active
    /// VRAM address pointer.
    pub fn write_control(&mut self, value: u8) {
        if !self.control_latch {
            self.control_first = value;
            self.control_latch = true;
        } else {
            self.control_latch = false;
            if (value & 0x80) != 0 {
                let reg_mask = if self.chip == VdpChip::Tms9918a {
                    0x07
                } else {
                    0x3F
                };
                self.write_register(value & reg_mask, self.control_first);
            } else {
                let high_bank = if self.chip == VdpChip::Tms9918a {
                    0u32
                } else {
                    u32::from(self.regs[14] & 0x07) << 14
                };
                self.vram_addr =
                    (high_bank | (u32::from(value & 0x3F) << 8) | u32::from(self.control_first))
                        & self.vram_mask;
                if (value & 0x40) == 0 {
                    // Read address setup immediately prefetches into read_buffer.
                    self.read_buffer = self.vram_read_logical(self.vram_addr);
                    self.vram_addr = (self.vram_addr.wrapping_add(1)) & self.vram_mask;
                }
            }
        }
    }

    /// Port `$9A` write (V9938/V9958): 2-byte RGB333 palette write (`0RRR0BBB`, then `00000GGG`).
    pub fn write_palette(&mut self, value: u8) {
        if self.chip == VdpChip::Tms9918a {
            return;
        }
        if !self.palette_latch {
            self.palette_first = value;
            self.palette_latch = true;
        } else {
            self.palette_latch = false;
            let idx = (self.regs[16] & 0x0F) as usize;
            let r3 = (self.palette_first >> 4) & 0x07;
            let b3 = self.palette_first & 0x07;
            let g3 = value & 0x07;
            self.palette_rgb333[idx] = (r3, g3, b3);
            self.palette_rgba[idx] = rgb333_to_rgba(r3, g3, b3);
            self.regs[16] = (self.regs[16].wrapping_add(1)) & 0x0F;
        }
    }

    /// Port `$9B` write (V9938/V9958): indirect register write indexed by `R#17`.
    pub fn write_indirect_register(&mut self, value: u8) {
        if self.chip == VdpChip::Tms9918a {
            return;
        }
        let target = self.regs[17] & 0x3F;
        // Hardware ignores indirect write to R#17 itself.
        if target != 17 {
            self.write_register(target, value);
        }
        if (self.regs[17] & 0x80) == 0 {
            self.regs[17] = (self.regs[17] & 0xC0) | ((target + 1) & 0x3F);
        }
    }

    /// Direct register write `R#reg = value`.
    pub fn write_register(&mut self, reg: u8, value: u8) {
        let r = (reg & 0x3F) as usize;
        if self.chip == VdpChip::Tms9918a && r > 7 {
            return;
        }
        if self.chip == VdpChip::V9938 && (25..=27).contains(&r) {
            return;
        }
        self.regs[r] = value;

        match r {
            0 => {
                // Per V9938/V9958 spec, clearing IE1 (R#0 bit 4) immediately clears any latched
                // horizontal line IRQ flag (FH) so it cannot persist into VBlank.
                if (value & 0x10) == 0 {
                    self.status_line_irq = false;
                }
            }
            14 => {
                // High 3 bits of 17-bit VRAM address (`A16..A14`).
                self.vram_addr =
                    ((u32::from(value & 0x07) << 14) | (self.vram_addr & 0x3FFF)) & self.vram_mask;
            }
            16 => {
                self.regs[16] = value & 0x0F;
                self.palette_latch = false;
            }
            44 => {
                self.command_write_color(value);
            }
            46 => {
                self.start_command(value);
            }
            _ => {}
        }
    }

    /// Direct read of internal VDP register `R#reg`.
    #[inline]
    pub const fn register(&self, reg: u8) -> u8 {
        self.regs[(reg & 0x3F) as usize]
    }

    // --- Scanline & Cycle Advancement ---

    /// Advances the VDP by `z80_cycles` CPU cycles (updating active scanline rendering at
    /// `VDP_ACTIVE_START_CYCLE`, HBlank Line IRQ at `VDP_HBLANK_START_CYCLE`, VDP commands,
    /// scanline counters, VBlank IRQ, and interlace fields).
    pub fn step_cycles(&mut self, z80_cycles: u32) {
        if z80_cycles == 0 {
            return;
        }
        self.step_command(z80_cycles);
        let mut remaining = z80_cycles;
        while remaining > 0 {
            // Phase 1: HSync + left border (`0..VDP_ACTIVE_START_CYCLE`). Rendering at cycle 28
            // (> 23-cycle max Z80 instruction) ensures frame-wrap overshoot into scanline 0 never
            // overwrites Frame N's row 0 (or next interlace field) before frame presentation.
            if self.line_cycle < VDP_ACTIVE_START_CYCLE {
                let to_active = VDP_ACTIVE_START_CYCLE - self.line_cycle;
                if remaining < to_active {
                    self.line_cycle += remaining;
                    self.in_hblank = false;
                    break;
                }
                remaining -= to_active;
                self.line_cycle = VDP_ACTIVE_START_CYCLE;
                self.in_hblank = false;
                if self.scanline < self.active_lines() {
                    self.in_vblank = false;
                    self.render_scanline(self.scanline);
                }
                if remaining == 0 {
                    break;
                }
            }

            // Phase 2: Active display (`VDP_ACTIVE_START_CYCLE..VDP_HBLANK_START_CYCLE`).
            // Crossing into HBlank asserts V9938/V9958 Horizontal Line IRQ (`FH`) so the Z80 has
            // the full HBlank + left-border window before the next scanline begins active display.
            if self.line_cycle < VDP_HBLANK_START_CYCLE {
                let to_hblank = VDP_HBLANK_START_CYCLE - self.line_cycle;
                if remaining < to_hblank {
                    self.line_cycle += remaining;
                    self.in_hblank = false;
                    break;
                }
                remaining -= to_hblank;
                self.line_cycle = VDP_HBLANK_START_CYCLE;
                self.in_hblank = true;
                self.update_line_irq_for_scanline(self.scanline);
                if remaining == 0 {
                    break;
                }
            }

            // Phase 3: HBlank (`VDP_HBLANK_START_CYCLE..MSX_Z80_CYCLES_PER_LINE`).
            let to_end = MSX_Z80_CYCLES_PER_LINE - self.line_cycle;
            if remaining < to_end {
                self.line_cycle += remaining;
                self.in_hblank = true;
                break;
            }
            remaining -= to_end;
            self.line_cycle = 0;
            self.in_hblank = false;
            self.advance_scanline_counter();
        }
    }

    /// Advances exactly one full scanline (`228` Z80 cycles), rendering active lines and updating
    /// VDP commands, Line IRQ, VBlank IRQ, and interlace fields.
    pub fn step_scanline(&mut self) {
        self.step_cycles(MSX_Z80_CYCLES_PER_LINE);
    }

    /// Evaluates V9938/V9958 Horizontal Line Interrupt (`FH`, `S#1` bit 0) for `scanline`.
    ///
    /// - When `IE1 == 1` (`R#0` bit 4), `FH` latches `true` on match (`(scanline + R#23) & 0xFF == R#19`)
    ///   and remains latched until `S#1` is read or `IE1` is cleared.
    /// - When `IE1 == 0`, `FH` never latches across scanlines (it only reflects a live match on
    ///   the current active scanline and clears immediately on subsequent scanlines and VBlank).
    #[inline]
    fn update_line_irq_for_scanline(&mut self, scanline: u16) {
        if self.chip == VdpChip::Tms9918a {
            return;
        }
        let ie1 = (self.regs[0] & 0x10) != 0;
        let active = self.active_lines();
        if scanline < active {
            let target_y = (scanline as u8).wrapping_add(self.regs[23]);
            let matched = target_y == self.regs[19];
            if ie1 {
                if matched {
                    self.status_line_irq = true;
                }
            } else {
                self.status_line_irq = matched;
            }
        } else if !ie1 {
            self.status_line_irq = false;
        }
    }

    fn advance_scanline_counter(&mut self) {
        let active = self.active_lines();
        self.scanline += 1;
        if self.scanline == active {
            // VBlank begins immediately upon completion of the last active display scanline.
            self.in_vblank = true;
            self.status_vblank = true;
            if (self.regs[0] & 0x10) == 0 {
                self.status_line_irq = false;
            }
            self.update_blink();
        } else if self.scanline >= self.region.lines_per_frame() {
            self.scanline = 0;
            self.in_vblank = false;
            self.frame_count = self.frame_count.wrapping_add(1);
            self.frame_complete = true;
            if self.is_interlaced() {
                self.odd_field = !self.odd_field;
            } else {
                self.odd_field = false;
            }
        }
    }

    /// Renders a complete frame from the current scanline until `frame_complete` asserts.
    pub fn run_frame(&mut self) {
        self.frame_complete = false;
        let max_lines = self.region.lines_per_frame() + 1;
        for _ in 0..max_lines {
            self.step_scanline();
            if self.frame_complete {
                break;
            }
        }
    }

    fn update_blink(&mut self) {
        let on_units = (self.regs[13] >> 4) & 0x0F;
        let off_units = self.regs[13] & 0x0F;
        if on_units == 0 && off_units == 0 {
            self.blink_phase_alt = false;
            self.blink_counter = 0;
            return;
        }
        if on_units == 0 {
            self.blink_phase_alt = false;
            return;
        }
        if off_units == 0 {
            self.blink_phase_alt = true;
            return;
        }
        if self.blink_counter == 0 {
            self.blink_phase_alt = !self.blink_phase_alt;
            let units = if self.blink_phase_alt {
                on_units
            } else {
                off_units
            };
            self.blink_counter = u16::from(units) * 10;
        }
        self.blink_counter = self.blink_counter.saturating_sub(1);
    }

    // --- Framebuffer & Inspector Helpers ---

    /// Direct read-only view of the active `width × height × 4` RGBA8888 framebuffer bytes.
    #[inline]
    pub fn active_framebuffer(&self) -> &[u8] {
        let (w, h) = self.output_dimensions();
        let len = usize::from(w) * usize::from(h) * 4;
        &self.framebuffer[..len]
    }

    /// Full backing framebuffer slice (`512 × 424 × 4` bytes).
    #[inline]
    pub fn framebuffer(&self) -> &[u8] {
        &self.framebuffer
    }

    /// Reads the rendered RGBA8888 pixel at `(x, y)` in the active framebuffer.
    #[inline]
    pub fn pixel_rgba(&self, x: u16, y: u16) -> [u8; 4] {
        let (w, h) = self.output_dimensions();
        if x >= w || y >= h {
            return [0, 0, 0, 0];
        }
        let off = (usize::from(y) * usize::from(w) + usize::from(x)) * 4;
        [
            self.framebuffer[off],
            self.framebuffer[off + 1],
            self.framebuffer[off + 2],
            self.framebuffer[off + 3],
        ]
    }

    #[inline]
    pub fn vram(&self) -> &[u8] {
        &self.vram
    }

    #[inline]
    pub fn vram_mut(&mut self) -> &mut [u8] {
        &mut self.vram
    }

    #[inline]
    pub fn registers(&self) -> &[u8; 64] {
        &self.regs
    }

    #[inline]
    pub fn palette_rgb333(&self) -> &[(u8, u8, u8); 16] {
        &self.palette_rgb333
    }

    #[inline]
    pub fn palette_rgba(&self) -> &[[u8; 4]; 16] {
        &self.palette_rgba
    }

    /// Updates a single RGB333 palette entry (used by `DebugInspector` palette edits).
    #[inline]
    pub fn set_palette_rgb333_entry(&mut self, idx: usize, r3: u8, g3: u8, b3: u8) {
        if idx < 16 {
            let r = r3 & 0x07;
            let g = g3 & 0x07;
            let b = b3 & 0x07;
            self.palette_rgb333[idx] = (r, g, b);
            if self.chip != VdpChip::Tms9918a {
                self.palette_rgba[idx] = rgb333_to_rgba(r, g, b);
            }
        }
    }

    /// Returns the remaining Z80 cycles until the end of the current scanline (`1..=228`).
    #[inline]
    pub const fn cycles_until_line_end(&self) -> u32 {
        MSX_Z80_CYCLES_PER_LINE.saturating_sub(self.line_cycle)
    }

    /// Returns the remaining Z80 cycles until the next VDP timing boundary that can raise an IRQ:
    /// HBlank entry (`172`) when `IE1 == 1` matches the current active scanline, otherwise end of
    /// the current scanline (`228`).
    #[inline]
    pub const fn cycles_until_next_event(&self) -> u32 {
        if !matches!(self.chip, VdpChip::Tms9918a)
            && (self.regs[0] & 0x10) != 0
            && self.line_cycle < VDP_HBLANK_START_CYCLE
        {
            let active = if (self.regs[9] & 0x80) != 0 { 212 } else { 192 };
            if self.scanline < active {
                let target_y = (self.scanline as u8).wrapping_add(self.regs[23]);
                if target_y == self.regs[19] {
                    return VDP_HBLANK_START_CYCLE - self.line_cycle;
                }
            }
        }
        self.cycles_until_line_end()
    }

    /// Captures all VDP register/status/command state excluding VRAM bytes (for `"VDP"` section).
    pub fn save_core_state(&self) -> VdpCoreState {
        VdpCoreState {
            chip: self.chip,
            region: self.region,
            regs: self.regs,
            palette_rgb333: self.palette_rgb333,
            vram_addr: self.vram_addr,
            read_buffer: self.read_buffer,
            control_latch: self.control_latch,
            control_first: self.control_first,
            palette_latch: self.palette_latch,
            palette_first: self.palette_first,
            status_vblank: self.status_vblank,
            status_5th_sprite: self.status_5th_sprite,
            status_collision: self.status_collision,
            status_5th_sprite_num: self.status_5th_sprite_num,
            status_line_irq: self.status_line_irq,
            in_vblank: self.in_vblank,
            in_hblank: self.in_hblank,
            collision_x: self.collision_x,
            collision_y: self.collision_y,
            scanline: self.scanline,
            line_cycle: self.line_cycle,
            frame_count: self.frame_count,
            frame_complete: self.frame_complete,
            odd_field: self.odd_field,
            blink_counter: self.blink_counter,
            blink_phase_alt: self.blink_phase_alt,
            cmd: self.cmd.clone(),
        }
    }

    /// Restores VDP core state and VRAM bytes atomically (for `"VDP"` + `"VRAM"` SaveState sections).
    pub fn load_core_state(&mut self, state: VdpCoreState, vram: &[u8]) -> Result<(), CoreError> {
        let expected_vram = state.chip.vram_size();
        if vram.len() != expected_vram {
            return Err(CoreError::InvalidState(format!(
                "MSX VRAM size mismatch in SaveState: expected {} bytes for {:?}, got {}",
                expected_vram,
                state.chip,
                vram.len()
            )));
        }
        self.chip = state.chip;
        self.region = state.region;
        self.regs = state.regs;
        self.vram.resize(expected_vram, 0);
        self.vram.copy_from_slice(vram);
        self.vram_mask = (expected_vram - 1) as u32;
        self.palette_rgb333 = state.palette_rgb333;
        self.rebuild_palette_rgba();

        self.vram_addr = state.vram_addr & self.vram_mask;
        self.read_buffer = state.read_buffer;
        self.control_latch = state.control_latch;
        self.control_first = state.control_first;
        self.palette_latch = state.palette_latch;
        self.palette_first = state.palette_first;
        self.status_vblank = state.status_vblank;
        self.status_5th_sprite = state.status_5th_sprite;
        self.status_collision = state.status_collision;
        self.status_5th_sprite_num = state.status_5th_sprite_num;
        self.status_line_irq = state.status_line_irq;
        self.in_vblank = state.in_vblank;
        self.in_hblank = state.in_hblank;
        self.collision_x = state.collision_x;
        self.collision_y = state.collision_y;
        self.scanline = state.scanline;
        self.line_cycle = state.line_cycle;
        self.frame_count = state.frame_count;
        self.frame_complete = state.frame_complete;
        self.odd_field = state.odd_field;
        self.blink_counter = state.blink_counter;
        self.blink_phase_alt = state.blink_phase_alt;
        self.cmd = state.cmd;
        Ok(())
    }

    /// Renders a 128×128 RGBA8888 atlas of the active 256-tile Pattern Generator Table for TUI/Web debuggers.
    pub fn render_pattern_atlas(&self) -> Vec<u8> {
        let mut out = vec![0u8; 128 * 128 * 4];
        let pgt = self.pattern_gen_base();
        let fg = self.palette_rgba[15];
        let bg = self.palette_rgba[1];
        for tile in 0..256u32 {
            let tx = (tile & 15) as usize * 8;
            let ty = (tile >> 4) as usize * 8;
            for row in 0..8u32 {
                let pat = self.vram_read_logical((pgt + tile * 8 + row) & self.vram_mask);
                let py = ty + row as usize;
                for col in 0..8usize {
                    let px = tx + col;
                    let off = (py * 128 + px) * 4;
                    let color = if (pat & (0x80 >> col)) != 0 { fg } else { bg };
                    out[off..off + 4].copy_from_slice(&color);
                }
            }
        }
        out
    }

    /// Builds a structured inspector snapshot for CLI/TUI video debugging.
    pub fn inspect(&self) -> VdpInspectorSnapshot {
        let (width, height) = self.output_dimensions();
        VdpInspectorSnapshot {
            chip: self.chip,
            screen_mode: self.screen_mode(),
            width,
            height,
            interlace_field: self.interlace_field(),
            scanline: self.scanline,
            frame_count: self.frame_count,
            irq_line: self.irq_line(),
            vram_size: self.vram.len(),
            registers: self.regs[..47].to_vec(),
            palette_rgb333: self.palette_rgb333,
            palette_rgba: self.palette_rgba,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use palette::{decode_yjk_4px_scalar, GRB332_LUT};

    fn set_vram_write_addr(vdp: &mut Vdp, addr: u32) {
        if vdp.chip() != VdpChip::Tms9918a {
            vdp.write_register(14, ((addr >> 14) & 0x07) as u8);
        }
        vdp.write_port(1, (addr & 0xFF) as u8);
        vdp.write_port(1, 0x40 | (((addr >> 8) & 0x3F) as u8));
    }

    fn set_vram_read_addr(vdp: &mut Vdp, addr: u32) {
        if vdp.chip() != VdpChip::Tms9918a {
            vdp.write_register(14, ((addr >> 14) & 0x07) as u8);
        }
        vdp.write_port(1, (addr & 0xFF) as u8);
        vdp.write_port(1, ((addr >> 8) & 0x3F) as u8);
    }

    #[test]
    fn screen0_40col_and_80col_with_blink() {
        // Screen 0 40-col on TMS9918A
        let mut v1 = Vdp::new(VdpChip::Tms9918a, MsxRegion::Ntsc);
        v1.write_register(0, 0x00);
        v1.write_register(1, 0x50); // BL=1, M1=1 -> Text1
        v1.write_register(2, 0x00); // PNT = $0000
        v1.write_register(4, 0x01); // PGT = $0800
        v1.write_register(7, 0xF4); // White on Dark Blue
        set_vram_write_addr(&mut v1, 0x0000);
        v1.write_port(0, 65); // 'A' at col 0 row 0
        set_vram_write_addr(&mut v1, 0x0800 + 65 * 8);
        v1.write_port(0, 0xFC); // top row of 'A': all 6px foreground
        v1.run_frame();
        assert_eq!(v1.screen_mode(), ScreenMode::Text1);
        assert_eq!(v1.output_dimensions(), (256, 192));
        assert_eq!(v1.pixel_rgba(0, 0), TMS9918A_PALETTE[4]); // 8px left border
        assert_eq!(v1.pixel_rgba(8, 0), TMS9918A_PALETTE[15]); // first char pixel

        // Screen 0 80-col on V9938 with blink
        let mut v2 = Vdp::new(VdpChip::V9938, MsxRegion::Ntsc);
        v2.write_register(0, 0x04); // M4=1
        v2.write_register(1, 0x50); // BL=1, M1=1 -> Text2
        v2.write_register(2, 0x00); // PNT = $0000
        v2.write_register(3, 0x20); // Blink CT = $0800
        v2.write_register(4, 0x02); // PGT = $1000
        v2.write_register(7, 0xF4); // Normal: White on Blue
        v2.write_register(12, 0x81); // Blink alt: Red on Black
        v2.write_register(13, 0x10); // Always alternate blink phase (ON=1, OFF=0)
        set_vram_write_addr(&mut v2, 0x0000);
        v2.write_port(0, 1); // char 1 at col 0 row 0
        set_vram_write_addr(&mut v2, 0x0800);
        v2.write_port(0, 0x80); // blink bit set on char 0
        set_vram_write_addr(&mut v2, 0x1000 + 8);
        v2.write_port(0, 0x80); // pixel 0 foreground, pixel 1 background
        v2.run_frame(); // updates blink at VBlank
        v2.run_frame(); // renders with blink active
        assert_eq!(v2.screen_mode(), ScreenMode::Text2);
        assert_eq!(v2.output_dimensions(), (512, 192));
        assert_eq!(v2.pixel_rgba(16, 0), v2.palette_rgba()[8]); // alt fg
        assert_eq!(v2.pixel_rgba(17, 0), v2.palette_rgba()[1]); // alt bg
    }

    #[test]
    fn screens_1_2_3_4_and_sprite_mode_1_and_2() {
        // Screen 1 + Sprite Mode 1 (5th sprite overflow + collision)
        let mut v1 = Vdp::new(VdpChip::Tms9918a, MsxRegion::Ntsc);
        v1.write_register(0, 0x00);
        v1.write_register(1, 0x40); // BL=1, Graphics 1
        v1.write_register(2, 0x06); // PNT = $1800
        v1.write_register(3, 0x80); // CT = $2000
        v1.write_register(4, 0x00); // PGT = $0000
        v1.write_register(5, 0x36); // SAT = $1B00
        v1.write_register(6, 0x07); // SGT = $3800
        v1.write_register(7, 0x01); // Backdrop Black

        // Tile 1 = solid 0xFF, Color group 0 = Cyan (7) on Black (1)
        set_vram_write_addr(&mut v1, 0x0008);
        for _ in 0..8 {
            v1.write_port(0, 0xFF);
        }
        set_vram_write_addr(&mut v1, 0x1800);
        v1.write_port(0, 1);
        set_vram_write_addr(&mut v1, 0x2000);
        v1.write_port(0, 0x71);

        // Sprite pattern 0 = 8x8 solid block
        set_vram_write_addr(&mut v1, 0x3800);
        for _ in 0..8 {
            v1.write_port(0, 0xFF);
        }
        // Place 5 sprites on scanline 10 (raw_y = 9); sprite 0 & 1 overlap at X=20 -> collision!
        set_vram_write_addr(&mut v1, 0x1B00);
        for i in 0..5u8 {
            v1.write_port(0, 9); // Y -> starts at line 10
            v1.write_port(0, if i < 2 { 20 } else { 40 + i * 16 }); // X
            v1.write_port(0, 0); // pattern 0
            v1.write_port(0, 8 + i); // color
        }
        v1.write_port(0, 208); // terminator

        v1.run_frame();
        assert_eq!(v1.pixel_rgba(0, 0), TMS9918A_PALETTE[7]); // BG tile 1
        assert_eq!(v1.pixel_rgba(20, 10), TMS9918A_PALETTE[8]); // Sprite 0 priority over Sprite 1
        let s0 = v1.read_port(1);
        assert_ne!(s0 & 0x80, 0, "VBlank F flag");
        assert_ne!(s0 & 0x40, 0, "5th sprite overflow flag");
        assert_ne!(s0 & 0x20, 0, "sprite collision C flag");
        assert_eq!(s0 & 0x1F, 4, "5th sprite index is 4");

        // Screen 2 (Graphics 2) with 3-bank pattern & color table masking
        v1.write_register(0, 0x02); // M3=1 -> Graphics 2
        v1.write_register(3, 0xFF); // CT = $2000, full 3-bank mask
        v1.write_register(4, 0x03); // PGT = $0000, full 3-bank mask
        set_vram_write_addr(&mut v1, 0x1800);
        v1.write_port(0, 1); // third 0 tile 1
        set_vram_write_addr(&mut v1, 0x1800 + 256);
        v1.write_port(0, 1); // third 1 tile 1 (uses bank 1 -> tile index 257!)
        set_vram_write_addr(&mut v1, 0x0800 + 8); // bank 1 pattern 1
        v1.write_port(0, 0xFF);
        set_vram_write_addr(&mut v1, 0x2800 + 8); // bank 1 color 1
        v1.write_port(0, 0xA1); // Dark Yellow (10) on Black
        assert_eq!(v1.screen_mode(), ScreenMode::Graphics2);
        v1.run_frame();
        assert_eq!(v1.pixel_rgba(0, 64), TMS9918A_PALETTE[10]);

        // Screen 3 (Multicolor)
        v1.write_register(0, 0x00);
        v1.write_register(1, 0x48); // BL=1, M2=1 -> Multicolor
        v1.write_register(4, 0x00); // PGT = $0000
        set_vram_write_addr(&mut v1, 0x1800);
        v1.write_port(0, 2); // pattern 2
        set_vram_write_addr(&mut v1, 0x0010);
        v1.write_port(0, 0x62); // left = Dark Red (6), right = Medium Green (2)
        v1.run_frame();
        assert_eq!(v1.screen_mode(), ScreenMode::Multicolor);
        assert_eq!(v1.pixel_rgba(0, 0), TMS9918A_PALETTE[6]);
        assert_eq!(v1.pixel_rgba(4, 0), TMS9918A_PALETTE[2]);

        // Screen 4 (Graphics 3) + Sprite Mode 2 (CC color combine + IC ignore collision + 8/line)
        let mut v2 = Vdp::new(VdpChip::V9938, MsxRegion::Ntsc);
        v2.write_register(0, 0x04); // M4=1 -> Graphics 3 (Screen 4)
        v2.write_register(1, 0x40); // BL=1
        v2.write_register(5, 0x3C); // SAT = $1E00 (SCT = $1C00)
        v2.write_register(6, 0x07); // SGT = $3800
        v2.write_register(7, 0x01);
        assert_eq!(v2.screen_mode(), ScreenMode::Graphics3);

        set_vram_write_addr(&mut v2, 0x3800);
        for _ in 0..8 {
            v2.write_port(0, 0xFF);
        }
        // Sprite 0: color 2 at X=30, Y=19 (line 20)
        // Sprite 1: CC=1, color 4 at X=30, Y=19 -> ORs to color 6 (2 | 4) with NO collision!
        set_vram_write_addr(&mut v2, 0x1E00);
        v2.write_port(0, 19);
        v2.write_port(0, 30);
        v2.write_port(0, 0);
        v2.write_port(0, 0);
        v2.write_port(0, 19);
        v2.write_port(0, 30);
        v2.write_port(0, 0);
        v2.write_port(0, 0);
        v2.write_port(0, 216); // Sprite Mode 2 terminator!

        // SCT entries at $1C00 (sprite 0) and $1C10 (sprite 1)
        set_vram_write_addr(&mut v2, 0x1C00);
        v2.write_port(0, 0x02); // color 2
        set_vram_write_addr(&mut v2, 0x1C10);
        v2.write_port(0, 0x44); // CC=1 (0x40) | color 4

        v2.run_frame();
        assert_eq!(v2.pixel_rgba(30, 20), v2.palette_rgba()[6]);
        let s0_m2 = v2.read_port(1);
        assert_eq!(s0_m2 & 0x20, 0, "CC sprite must not cause collision");
    }

    #[test]
    fn screens_5_6_7_8_10_12_palette_scroll_interlace_and_line_irq() {
        let mut v = Vdp::new(VdpChip::V9958, MsxRegion::Ntsc);
        // Custom RGB333 palette entry 3 via port $9A: R=7, G=2, B=5
        v.write_register(16, 3);
        v.write_port(2, (7 << 4) | 5);
        v.write_port(2, 2);
        assert_eq!(v.palette_rgb333()[3], (7, 2, 5));

        // Screen 5 (256x212 4bpp) + Line IRQ at line 50 with VScroll R#23 = 10 -> fires on scanline 40
        v.write_register(0, 0x16); // IE1=1, M4=1, M3=1 -> Graphics 4 (Screen 5)
        v.write_register(1, 0x40); // BL=1
        v.write_register(9, 0x80); // LN=1 (212 lines)
        v.write_register(19, 50); // Line IRQ target = 50
        v.write_register(23, 10); // VScroll = 10
        assert_eq!(v.screen_mode(), ScreenMode::Graphics4);
        assert_eq!(v.output_dimensions(), (256, 212));

        // Write pixel (0, 10) = color 3 -> appears at screen (0, 0) due to VScroll = 10
        set_vram_write_addr(&mut v, 10 * 128);
        v.write_port(0, 0x30);
        for _ in 0..40 {
            v.step_scanline();
        }
        assert!(!v.irq_line());
        // Entering HBlank (cycle 172) of scanline 40 asserts FH BEFORE scanline 41 renders!
        v.step_cycles(VDP_HBLANK_START_CYCLE);
        assert_eq!(v.scanline(), 40);
        assert!(v.irq_line());
        v.write_register(15, 1); // select S#1
        let s1 = v.read_port(1);
        assert_eq!(s1 & 0x01, 1, "FH line IRQ flag");
        assert_eq!(s1 & 0x3E, 0x04, "V9958 ID = 2");
        assert!(!v.irq_line(), "reading S#1 clears FH");
        assert_eq!(v.pixel_rgba(0, 0), v.palette_rgba()[3]);

        // Screen 6 (512x212 2bpp) + Interlace (IL=1, EO=1 -> 512x424!)
        v.reset(true);
        v.write_register(0, 0x08); // M5=1 -> Graphics 5 (Screen 6)
        v.write_register(1, 0x40);
        v.write_register(2, 0x3F); // page 1 (interlaces page 0 even & page 1 odd)
        v.write_register(9, 0x8C); // LN=1, IL=1, EO=1 -> 512x424!
        assert_eq!(v.screen_mode(), ScreenMode::Graphics5);
        assert_eq!(v.output_dimensions(), (512, 424));
        set_vram_write_addr(&mut v, 0x00000); // page 0 (even) pixel (0,0)=color 2
        v.write_port(0, 0x80);
        set_vram_write_addr(&mut v, 0x08000); // page 1 (odd) pixel (0,0)=color 3
        v.write_port(0, 0xC0);
        assert_eq!(v.interlace_field(), InterlaceField::Even);
        v.run_frame(); // renders even field into rows 0, 2, 4, ... and flips to Odd
        assert_eq!(v.interlace_field(), InterlaceField::Odd);
        v.run_frame(); // renders odd field into rows 1, 3, 5, ...
        assert_eq!(v.pixel_rgba(0, 0), v.palette_rgba()[2]);
        assert_eq!(v.pixel_rgba(0, 1), v.palette_rgba()[3]);

        // Screen 7 (512x212 4bpp interleaved)
        v.reset(true);
        v.write_register(0, 0x0A); // M5=1, M3=1 -> Graphics 6
        v.write_register(1, 0x40);
        v.write_register(9, 0x80);
        assert_eq!(v.screen_mode(), ScreenMode::Graphics6);
        set_vram_write_addr(&mut v, 0);
        v.write_port(0, 0x5A); // pixel 0 = 5, pixel 1 = 10
        v.run_frame();
        assert_eq!(v.pixel_rgba(0, 0), v.palette_rgba()[5]);
        assert_eq!(v.pixel_rgba(1, 0), v.palette_rgba()[10]);

        // Screen 8 (256x212 GRB332) + V9958 2-page H-scroll (R#25 SP2=1, MSK=1, R#26, R#27)
        v.reset(true);
        v.write_register(0, 0x0E); // G7
        v.write_register(1, 0x40);
        v.write_register(7, 0x1C); // backdrop = pure red GRB332
        v.write_register(9, 0x80);
        v.write_register(25, 0x03); // SP2=1 (2-page H-scroll), MSK=1 (mask left 8px)
        v.write_register(26, 32); // scroll by 32*8 = 256px -> shows Page 1!
        v.write_register(27, 0);
        // Write 0xE0 (pure green) at Page 1 pixel (10, 0) -> VRAM $10000 + 10
        set_vram_write_addr(&mut v, 0x10000 + 10);
        v.write_port(0, 0xE0);
        v.run_frame();
        assert_eq!(v.screen_mode(), ScreenMode::Graphics7);
        assert_eq!(v.pixel_rgba(0, 0), GRB332_LUT[0x1C]); // left 8px masked with backdrop
        assert_eq!(v.pixel_rgba(10, 0), GRB332_LUT[0xE0]); // scrolled in from Page 1!

        // Screen 12 (V9958 YJK) & Screen 10/11 (V9958 YAE)
        v.reset(true);
        v.write_register(0, 0x0E); // G7
        v.write_register(1, 0x40);
        v.write_register(9, 0x80);
        v.write_register(25, 0x08); // YJK=1, YAE=0 -> Screen 12
        assert_eq!(v.screen_mode(), ScreenMode::Yjk);
        let grp = [0xF8u8, 0x80, 0x40, 0x00];
        set_vram_write_addr(&mut v, 0);
        for &b in &grp {
            v.write_port(0, b);
        }
        v.run_frame();
        let expected = decode_yjk_4px_scalar(grp);
        for (x, &rgba) in expected.iter().enumerate() {
            assert_eq!(v.pixel_rgba(x as u16, 0), rgba);
        }

        // Switch to Screen 10/11 (YAE: R#25 = 0x18) -> byte 0 (0xF8 has bit 3 set!) selects palette[15]
        v.write_register(25, 0x18);
        assert_eq!(v.screen_mode(), ScreenMode::Yae);
        v.run_frame();
        assert_eq!(v.pixel_rgba(0, 0), v.palette_rgba()[15]);
        assert_eq!(v.pixel_rgba(1, 0), expected[1]);
    }

    #[test]
    fn vdp_command_engine_all_12_commands_and_savestate() {
        let mut v = Vdp::new(VdpChip::V9958, MsxRegion::Ntsc);
        // Screen 8 (8bpp 256px) for clean pixel/byte verification across all 12 commands
        v.write_register(0, 0x0E);
        v.write_register(1, 0x40);
        v.write_register(9, 0x80);

        // Helper to write 16-bit coord register pair
        let set_pair = |vdp: &mut Vdp, r_lo: u8, val: u16| {
            vdp.write_register(r_lo, (val & 0xFF) as u8);
            vdp.write_register(r_lo + 1, ((val >> 8) & 0x03) as u8);
        };

        // 1. PSET + 2. POINT (with XOR logical op)
        set_pair(&mut v, 36, 10); // DX=10
        set_pair(&mut v, 38, 20); // DY=20
        v.write_register(44, 0xAA);
        v.write_register(46, 0x50); // PSET IMP
        v.write_register(44, 0x0F);
        v.write_register(46, 0x53); // PSET XOR -> 0xA5
        set_pair(&mut v, 32, 10); // SX=10
        set_pair(&mut v, 34, 20); // SY=20
        v.write_register(46, 0x40); // POINT
        v.write_register(15, 7);
        assert_eq!(v.read_port(1), 0xA5);

        // 3. HMMV: fill 4x2 rect at (0,0) with 0x33
        set_pair(&mut v, 36, 0);
        set_pair(&mut v, 38, 0);
        set_pair(&mut v, 40, 4);
        set_pair(&mut v, 42, 2);
        v.write_register(44, 0x33);
        v.write_register(45, 0x00);
        v.write_register(46, 0xC0); // HMMV
        v.finish_command();

        // 4. HMMM: copy 4x2 rect from (0,0) to (16,0)
        set_pair(&mut v, 32, 0);
        set_pair(&mut v, 34, 0);
        set_pair(&mut v, 36, 16);
        set_pair(&mut v, 38, 0);
        set_pair(&mut v, 40, 4);
        set_pair(&mut v, 42, 2);
        v.write_register(46, 0xD0); // HMMM
        v.finish_command();

        // 5. YMMM: copy from (16, 0) to (16, 5) for 1 line
        set_pair(&mut v, 34, 0);
        set_pair(&mut v, 36, 16);
        set_pair(&mut v, 38, 5);
        set_pair(&mut v, 42, 1);
        v.write_register(45, 0x00);
        v.write_register(46, 0xE0); // YMMM
        v.finish_command();

        set_vram_read_addr(&mut v, 5 * 256 + 19);
        assert_eq!(v.read_port(0), 0x33);

        // 6. LMMV (OR op): OR 0x0C onto (16, 5) 2x1 -> 0x3F
        set_pair(&mut v, 36, 16);
        set_pair(&mut v, 38, 5);
        set_pair(&mut v, 40, 2);
        set_pair(&mut v, 42, 1);
        v.write_register(44, 0x0C);
        v.write_register(46, 0x82); // LMMV OR
        v.finish_command();

        // 7. LMMM (TIMP op): copy 2x1 from (16,5) to (30,5)
        set_pair(&mut v, 32, 16);
        set_pair(&mut v, 34, 5);
        set_pair(&mut v, 36, 30);
        set_pair(&mut v, 38, 5);
        set_pair(&mut v, 40, 2);
        set_pair(&mut v, 42, 1);
        v.write_register(46, 0x98); // LMMM TIMP
        v.finish_command();

        // 8. SRCH: search right from (25, 5) for color 0x3F -> finds X=30!
        set_pair(&mut v, 32, 25);
        set_pair(&mut v, 34, 5);
        v.write_register(44, 0x3F);
        v.write_register(45, 0x00); // EQ=0 (match ==), DIX=0 (right)
        v.write_register(46, 0x60); // SRCH
        v.finish_command();
        v.write_register(15, 2);
        assert_ne!(v.read_port(1) & 0x10, 0, "BD match flag");
        v.write_register(15, 8);
        let found_lo = v.read_port(1);
        v.write_register(15, 9);
        let found_hi = v.read_port(1) & 1;
        assert_eq!(u16::from(found_lo) | (u16::from(found_hi) << 8), 30);

        // 9. LINE: diagonal line from (0, 10) len 4,4 color 0x77
        set_pair(&mut v, 36, 0);
        set_pair(&mut v, 38, 10);
        set_pair(&mut v, 40, 4);
        set_pair(&mut v, 42, 4);
        v.write_register(44, 0x77);
        v.write_register(45, 0x00);
        v.write_register(46, 0x70); // LINE IMP
        v.finish_command();
        set_vram_read_addr(&mut v, 14 * 256 + 4);
        assert_eq!(v.read_port(0), 0x77);

        // 10. LMMC (CPU -> VRAM 2x1 at (40, 10))
        set_pair(&mut v, 36, 40);
        set_pair(&mut v, 38, 10);
        set_pair(&mut v, 40, 2);
        set_pair(&mut v, 42, 1);
        v.write_register(44, 0x12); // first pixel
        v.write_register(46, 0xB0); // LMMC IMP
        v.write_register(44, 0x34); // second pixel finishes command
        v.write_register(15, 2);
        assert_eq!(v.read_port(1) & 0x01, 0, "LMMC finished (CE=0)");

        // 11. HMMC (CPU -> VRAM 2x1 at (50, 10))
        set_pair(&mut v, 36, 50);
        set_pair(&mut v, 38, 10);
        set_pair(&mut v, 40, 2);
        set_pair(&mut v, 42, 1);
        v.write_register(44, 0x56);
        v.write_register(46, 0xF0); // HMMC
        v.write_register(44, 0x78);

        // 12. LMCM (VRAM -> CPU 2x1 from (40, 10) -> reads 0x12, 0x34 via S#7)
        set_pair(&mut v, 32, 40);
        set_pair(&mut v, 34, 10);
        set_pair(&mut v, 40, 2);
        set_pair(&mut v, 42, 1);
        v.write_register(46, 0xA0); // LMCM
        v.write_register(15, 7);
        assert_eq!(v.read_port(1), 0x12);
        assert_eq!(v.read_port(1), 0x34);
        v.write_register(15, 2);
        assert_eq!(v.read_port(1) & 0x01, 0, "LMCM finished (CE=0)");

        // Indirect register write ($9B via R#17 auto-increment)
        v.write_register(17, 36); // DX low, auto-increment enabled
        v.write_port(3, 0x22);
        v.write_port(3, 0x01);
        assert_eq!(v.register(36), 0x22);
        assert_eq!(v.register(37), 0x01);

        // SaveState round-trip
        let encoded = postcard::to_allocvec(&v).expect("serialize Vdp");
        let decoded: Vdp = postcard::from_bytes(&encoded).expect("deserialize Vdp");
        assert_eq!(decoded.registers(), v.registers());
        assert_eq!(decoded.vram(), v.vram());
        assert_eq!(decoded.palette_rgb333(), v.palette_rgb333());
    }

    #[test]
    fn logical_ops_all_10_and_screen5_6_7_commands_and_stop() {
        use commands::LogicalOp;

        // Verify all 10 V9938 logical ops on 4bpp pixels
        assert_eq!(LogicalOp::Imp.apply(0x5, 0x3, 0xF), 0x3);
        assert_eq!(LogicalOp::And.apply(0x5, 0x3, 0xF), 0x1);
        assert_eq!(LogicalOp::Or.apply(0x5, 0x3, 0xF), 0x7);
        assert_eq!(LogicalOp::Xor.apply(0x5, 0x3, 0xF), 0x6);
        assert_eq!(LogicalOp::Not.apply(0x5, 0x3, 0xF), 0xC);
        assert_eq!(LogicalOp::Timp.apply(0x5, 0x0, 0xF), 0x5);
        assert_eq!(LogicalOp::Timp.apply(0x5, 0x3, 0xF), 0x3);
        assert_eq!(LogicalOp::Tand.apply(0x5, 0x0, 0xF), 0x5);
        assert_eq!(LogicalOp::Tand.apply(0x5, 0x3, 0xF), 0x1);
        assert_eq!(LogicalOp::Tor.apply(0x5, 0x0, 0xF), 0x5);
        assert_eq!(LogicalOp::Tor.apply(0x5, 0x3, 0xF), 0x7);
        assert_eq!(LogicalOp::Txor.apply(0x5, 0x0, 0xF), 0x5);
        assert_eq!(LogicalOp::Txor.apply(0x5, 0x3, 0xF), 0x6);
        assert_eq!(LogicalOp::Tnot.apply(0x5, 0x0, 0xF), 0x5);
        assert_eq!(LogicalOp::Tnot.apply(0x5, 0x3, 0xF), 0xC);

        // Screen 5 (4bpp 256px): LMMV + STOP + SRCH miss + Y-major LINE
        let mut v = Vdp::new(VdpChip::V9958, MsxRegion::Ntsc);
        v.write_register(0, 0x06); // Screen 5 (G4)
        v.write_register(1, 0x40);
        v.write_register(9, 0x80);

        // LMMV 64x64 then STOP mid-command
        v.write_register(36, 0);
        v.write_register(38, 0);
        v.write_register(40, 64);
        v.write_register(42, 64);
        v.write_register(44, 0x09);
        v.write_register(46, 0x80); // LMMV IMP
        v.write_register(15, 2);
        assert_eq!(v.read_port(1) & 0x01, 1, "CE=1 while running");
        v.step_cycles(200);
        v.write_register(46, 0x00); // STOP
        assert_eq!(v.read_port(1) & 0x01, 0, "STOP clears CE");

        // SRCH miss clears BD
        v.write_register(32, 0);
        v.write_register(34, 100);
        v.write_register(44, 0x0F);
        v.write_register(45, 0x00);
        v.write_register(46, 0x60); // SRCH for color 15 on empty row 100
        v.finish_command();
        v.write_register(15, 2);
        assert_eq!(v.read_port(1) & 0x10, 0, "BD=0 on miss");

        // Y-major LINE with DIX=1, DIY=1 (up-left from (20, 20) by maj=4, min=2)
        v.write_register(36, 20);
        v.write_register(38, 20);
        v.write_register(40, 4);
        v.write_register(42, 2);
        v.write_register(44, 0x0E);
        v.write_register(45, 0x0D); // MAJ=1 (Y-major), DIX=1 (left), DIY=1 (up)
        v.write_register(46, 0x70); // LINE IMP
        v.finish_command();
        v.write_register(32, 20);
        v.write_register(34, 20);
        v.write_register(46, 0x40); // POINT start
        v.write_register(15, 7);
        assert_eq!(v.read_port(1), 0x0E);
        v.write_register(32, 18);
        v.write_register(34, 16);
        v.write_register(46, 0x40); // POINT end
        assert_eq!(v.read_port(1), 0x0E);

        // Screen 6 (2bpp 512px) PSET + POINT at X=301
        v.write_register(0, 0x08); // G5
        v.write_register(36, (301 & 0xFF) as u8);
        v.write_register(37, (301 >> 8) as u8);
        v.write_register(38, 12);
        v.write_register(39, 0);
        v.write_register(44, 0x03);
        v.write_register(46, 0x50); // PSET IMP
        v.write_register(32, (301 & 0xFF) as u8);
        v.write_register(33, (301 >> 8) as u8);
        v.write_register(34, 12);
        v.write_register(35, 0);
        v.write_register(46, 0x40); // POINT
        v.write_register(15, 7);
        assert_eq!(v.read_port(1), 0x03);
    }

    #[test]
    fn sprite_mode2_overflow_ic_ec_and_yjk_smooth_hscroll_and_step_cycles() {
        let mut v = Vdp::new(VdpChip::V9958, MsxRegion::Ntsc);
        v.write_register(0, 0x0E); // Screen 8
        v.write_register(1, 0x62); // BL=1, IE0=1 (VBlank IRQ), 16x16 sprites
        v.write_register(5, 0xF4); // SAT = $7A00 (SCT = $7800)
        v.write_register(6, 0x0E); // SGT = $7000
        v.write_register(9, 0x80); // 212 lines

        // Fill sprite pattern 0 (32 bytes for 16x16 solid)
        set_vram_write_addr(&mut v, 0x7000);
        for _ in 0..32 {
            v.write_port(0, 0xFF);
        }
        // Place 9 sprites on scanline 10 (raw_y=9): sprite 0 & 1 overlap with IC=1 (no collision),
        // sprite 0 has EC=1 on row 0 (shifts left 32px -> X=40-32=8), sprite 8 triggers 9th overflow!
        set_vram_write_addr(&mut v, 0x7A00);
        for i in 0..9u8 {
            v.write_port(0, 9);
            v.write_port(0, if i < 2 { 40 } else { 60 + i * 20 });
            v.write_port(0, 0);
            v.write_port(0, 0);
        }
        v.write_port(0, 216);

        // SCT for sprites 0..8
        for i in 0..9u32 {
            set_vram_write_addr(&mut v, 0x7800 + i * 16);
            let attr = if i == 0 {
                0x80 | 0x20 | 0x0F // EC=1, IC=1, color 15 (white in G7)
            } else if i == 1 {
                0x20 | 0x0A // IC=1, color 10
            } else {
                0x0F
            };
            v.write_port(0, attr);
        }

        // Advance frame via `step_cycles` and confirm HBlank (HR), VBlank (VR), and VBlank IRQ
        v.step_cycles(180);
        v.write_register(15, 2);
        assert_ne!(v.read_port(1) & 0x20, 0, "HR set during HBlank");
        v.step_cycles(212 * MSX_Z80_CYCLES_PER_LINE);
        assert!(v.irq_line(), "VBlank IRQ asserted when IE0=1");
        v.write_register(15, 0);
        let s0 = v.read_port(1);
        assert_ne!(s0 & 0x80, 0, "F VBlank flag");
        assert_ne!(s0 & 0x40, 0, "9th sprite overflow flag");
        assert_eq!(s0 & 0x20, 0, "IC=1 suppresses collision");
        assert_eq!(s0 & 0x1F, 8, "9th sprite index is 8");
        // Sprite 0 row 0 shifted left by 32px via EC=1 -> visible at X=8..23!
        assert_eq!(v.pixel_rgba(8, 10), GRB332_LUT[0xFF]);

        // Screen 12 (YJK) smooth fine H-scroll: (R#26=1, R#27=7) shifts viewport right by +1px
        v.reset(true);
        v.write_register(0, 0x0E);
        v.write_register(1, 0x40);
        v.write_register(9, 0x80);
        v.write_register(25, 0x08); // YJK
        v.write_register(26, 1);
        v.write_register(27, 7);
        let grp0 = [0x00u8, 0xF8, 0x80, 0x40]; // px0=black, px1=white, px2=mid, px3=dark
        set_vram_write_addr(&mut v, 0);
        for &b in &grp0 {
            v.write_port(0, b);
        }
        v.run_frame();
        let dec0 = decode_yjk_4px_scalar(grp0);
        // Screen X=0 samples VRAM pixel 1 (`dec0[1]`), X=1 samples pixel 2 (`dec0[2]`)!
        assert_eq!(v.pixel_rgba(0, 0), dec0[1]);
        assert_eq!(v.pixel_rgba(1, 0), dec0[2]);
        assert_eq!(v.pixel_rgba(2, 0), dec0[3]);

        // Inspector snapshot sanity check
        let snap = v.inspect();
        assert_eq!(snap.chip, VdpChip::V9958);
        assert_eq!(snap.screen_mode, ScreenMode::Yjk);
        assert_eq!(snap.vram_size, 128 * 1024);
    }

    #[test]
    fn write_control_register_preserves_active_vram_address() {
        let mut v = Vdp::new(VdpChip::V9938, MsxRegion::Ntsc);
        // Set VRAM write address to $2020 (Screen 1 palette table address in MSX2 BIOS / C-BIOS).
        set_vram_write_addr(&mut v, 0x2020);
        // Write VDP register R#16 = 0 via port $99 (matching C-BIOS Sub ROM INIPLT sequence).
        v.write_port(1, 0x00);
        v.write_port(1, 0x90);
        // Subsequent port $98 write must land at $2020, NOT $2000 (Screen 1 color table)!
        v.write_port(0, 0xAB);
        v.write_port(0, 0xCD);
        assert_eq!(v.vram()[0x2000], 0x00, "$2000 must not be clobbered");
        assert_eq!(v.vram()[0x2020], 0xAB);
        assert_eq!(v.vram()[0x2021], 0xCD);
    }

    #[test]
    fn vdp_line_irq_ie1_latch_and_hblank_split_timing() {
        // VDP-1: When IE1 == 0, FH (S#1 bit 0) must NOT remain latched across scanlines/VBlank,
        // and clearing IE1 via R#0 must immediately clear a latched FH.
        let mut v = Vdp::new(VdpChip::V9958, MsxRegion::Ntsc);
        v.write_register(0, 0x06); // Screen 5 (G4), IE1 = 0
        v.write_register(1, 0x40); // BL = 1
        v.write_register(9, 0x80); // 212 lines
        v.write_register(19, 10); // Line target = 10
        v.write_register(23, 0);

        for _ in 0..10 {
            v.step_scanline();
        }
        v.step_cycles(VDP_HBLANK_START_CYCLE);
        v.write_register(15, 1);
        assert_eq!(
            v.read_port(1) & 0x01,
            1,
            "FH reflects live match on scanline 10 when IE1 == 0"
        );
        // Advancing past scanline 10 without reading S#1 clears FH on scanline 11 and VBlank
        v.reset(true);
        v.write_register(0, 0x06); // IE1 = 0
        v.write_register(1, 0x40);
        v.write_register(9, 0x80);
        v.write_register(19, 10);
        for _ in 0..212 {
            v.step_scanline();
        }
        v.write_register(15, 1);
        assert_eq!(
            v.read_port(1) & 0x01,
            0,
            "FH must NOT stay latched into VBlank when IE1 == 0"
        );

        // When IE1 == 1, FH latches across scanlines until S#1 is read OR R#0 clears IE1.
        v.reset(true);
        v.write_register(0, 0x16); // IE1 = 1
        v.write_register(1, 0x40);
        v.write_register(9, 0x80);
        v.write_register(19, 10);
        for _ in 0..15 {
            v.step_scanline();
        }
        assert!(v.irq_line(), "FH stays latched across lines while IE1 == 1");
        v.write_register(0, 0x06); // clear IE1
        assert!(!v.irq_line());
        v.write_register(15, 1);
        assert_eq!(
            v.read_port(1) & 0x01,
            0,
            "clearing IE1 in R#0 must clear latched FH"
        );

        // VDP-3: HBlank Line IRQ timing — FH fires at cycle 172 of line 10 AFTER line 10 renders
        // and BEFORE line 11 renders, so updating backdrop/R#7 in HBlank splits cleanly at y=11.
        v.reset(true);
        v.write_register(0, 0x16); // Screen 5, IE1 = 1
        v.write_register(1, 0x40); // BL = 1
        v.write_register(7, 0x04); // Blue backdrop
        v.write_register(9, 0x80);
        v.write_register(19, 10);
        for _ in 0..10 {
            v.step_scanline();
        }
        // Step into HBlank (172 cycles) of scanline 10
        assert_eq!(v.cycles_until_next_event(), VDP_HBLANK_START_CYCLE);
        v.step_cycles(VDP_HBLANK_START_CYCLE);
        assert_eq!(v.scanline(), 10);
        assert!(
            v.irq_line(),
            "FH must assert at HBlank start of target line"
        );
        // Update backdrop to color 8 (Red) during HBlank of scanline 10
        v.write_register(7, 0x08);
        v.write_register(15, 1);
        let _ = v.read_port(1); // ack FH
                                // Finish scanline 10 and enter active display of scanline 11
        v.step_cycles(MSX_Z80_CYCLES_PER_LINE - VDP_HBLANK_START_CYCLE + VDP_ACTIVE_START_CYCLE);
        assert_eq!(v.pixel_rgba(0, 10), v.palette_rgba()[4]);
        assert_eq!(v.pixel_rgba(0, 11), v.palette_rgba()[8]);

        // Frame-wrap Z80 instruction overshoot (<= 23 cycles past end of scanline 261) must set
        // frame_complete and flip interlace odd_field WITHOUT immediately clobbering Frame N row 0!
        v.reset(true);
        v.write_register(0, 0x06); // Screen 5
        v.write_register(1, 0x40); // BL = 1
        v.write_register(7, 0x04); // Frame N backdrop = Blue
        v.write_register(9, 0x80); // 212 lines
        for _ in 0..261 {
            v.step_scanline();
        }
        // Change backdrop during last VBlank line (scanline 261) before frame-wrap overshoot.
        v.step_cycles(220);
        v.write_register(7, 0x08); // Frame N+1 backdrop = Red
        v.step_cycles(23); // Max Z80 instruction overshoots 15 cycles into scanline 0 (< 28)!
        assert!(v.frame_complete());
        assert_eq!(v.scanline(), 0);
        assert_eq!(
            v.pixel_rgba(0, 0),
            v.palette_rgba()[4],
            "Frame N row 0 must NOT be overwritten by Frame N+1 during frame-wrap overshoot"
        );
        // Once Frame N+1 crosses VDP_ACTIVE_START_CYCLE, row 0 updates to Frame N+1's Red backdrop.
        v.step_cycles(VDP_ACTIVE_START_CYCLE);
        assert_eq!(v.pixel_rgba(0, 0), v.palette_rgba()[8]);
    }

    #[test]
    fn vdp_screen4_v9958_smooth_hscroll_and_command_edge_clipping() {
        // VDP-2: V9958 smooth horizontal scroll (R#25 SP2/MSK, R#26 coarse, R#27 fine) in Screen 4.
        let mut v = Vdp::new(VdpChip::V9958, MsxRegion::Ntsc);
        v.write_register(0, 0x04); // M4=1 -> Screen 4 (Graphics 3)
        v.write_register(1, 0x40); // BL=1
        v.write_register(2, 0x06); // PNT page 0 = $1800, paired page 1 = $1C00
        v.write_register(3, 0xFF); // CT = $2000
        v.write_register(4, 0x03); // PGT = $0000
        v.write_register(7, 0x01); // Black backdrop
        v.write_register(9, 0x80); // 212 lines

        // Pattern 1 = solid 0xFF (color 10 yellow), Pattern 2 = solid 0xFF (color 6 red)
        set_vram_write_addr(&mut v, 8);
        for _ in 0..8 {
            v.write_port(0, 0xFF);
        }
        set_vram_write_addr(&mut v, 16);
        for _ in 0..8 {
            v.write_port(0, 0xFF);
        }
        set_vram_write_addr(&mut v, 0x2000 + 8);
        for _ in 0..8 {
            v.write_port(0, 0xA1); // fg=10, bg=1
        }
        set_vram_write_addr(&mut v, 0x2000 + 16);
        for _ in 0..8 {
            v.write_port(0, 0x61); // fg=6, bg=1
        }
        // Page 0 ($1800) col 2 = tile 1 (yellow); Page 1 ($1C00) col 2 = tile 2 (red)
        set_vram_write_addr(&mut v, 0x1800 + 2);
        v.write_port(0, 1);
        set_vram_write_addr(&mut v, 0x1C00 + 2);
        v.write_port(0, 2);

        // SP2=1, MSK=1, coarse=32 (+256px -> Page 1), fine=3 (+3px right shift)
        v.write_register(25, 0x03); // SP2=1, MSK=1
        v.write_register(26, 32); // Page 1
        v.write_register(27, 3); // Shift right by 3px -> col 2 (x=16..23) moves to screen x=19..26
        v.run_frame();
        assert_eq!(
            v.pixel_rgba(0, 0),
            v.palette_rgba()[1],
            "MSK masks left 8px"
        );
        assert_eq!(
            v.pixel_rgba(18, 0),
            v.palette_rgba()[1],
            "pixel just before shifted tile 2"
        );
        assert_eq!(
            v.pixel_rgba(19, 0),
            v.palette_rgba()[6],
            "Page 1 tile 2 scrolled smoothly to x=19"
        );
        assert_eq!(
            v.pixel_rgba(26, 0),
            v.palette_rgba()[6],
            "Page 1 tile 2 ends at x=26"
        );

        // V9938 horizontal screen-edge clipping (Super Lode Runner BLTVM LMMC regression):
        // Writing an 8x2 LMMC block at DX=254 must clip at X=255 per row without wrapping to X=0
        // or hanging with CE=1 waiting for clipped pixels.
        v.reset(true);
        v.write_register(0, 0x06); // Screen 5 (4bpp 256px)
        v.write_register(1, 0x40);
        v.write_register(9, 0x80);
        v.write_register(36, 254); // DX=254
        v.write_register(37, 0);
        v.write_register(38, 10); // DY=10
        v.write_register(39, 0);
        v.write_register(40, 8); // NX=8 (6 pixels clipped past X=255!)
        v.write_register(41, 0);
        v.write_register(42, 2); // NY=2
        v.write_register(43, 0);
        v.write_register(45, 0x00); // DIX=0 (right), DIY=0 (down)
        v.write_register(44, 0x09); // row 0, X=254
        v.write_register(46, 0xB0); // LMMC IMP -> writes (254,10)
        v.write_register(44, 0x0A); // writes (255,10) -> clips row 0, advances to (254,11)
        v.write_register(44, 0x0B); // writes (254,11)
        v.write_register(44, 0x0C); // writes (255,11) -> clips row 1, finishes command!
        v.write_register(15, 2);
        assert_eq!(
            v.read_port(1) & 0x01,
            0,
            "LMMC must terminate cleanly (CE=0) after horizontal edge clipping"
        );
        // Verify pixel (0, 10) and (0, 11) were NOT overwritten by horizontal wrap
        assert_eq!(v.vram()[10 * 128], 0x00);
        assert_eq!(v.vram()[11 * 128], 0x00);
        // Verify pixels (254..255, 10) == (0x9, 0xA) and (254..255, 11) == (0xB, 0xC)
        assert_eq!(v.vram()[10 * 128 + 127], 0x9A);
        assert_eq!(v.vram()[11 * 128 + 127], 0xBC);
    }
}
