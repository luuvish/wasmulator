// SPDX-License-Identifier: MIT
//! NEC PC-8801 video subsystem: μPD3301 CRTC, μPD8257 DMAC, 48 KiB planar GVRAM (B/R/G),
//! 4 KiB TVRAM, PC-8801mkII SR/MA Hardware ALU (`$32`/`$34`/`$35`), digital 8-color & analog
//! 512-color RGB333 palette (`$52..=$5B`), and 640x400 RGBA8888 renderer using `wasmulator-jis-font`.
//!
//! Zero heap allocations in per-scanline / per-frame hot paths.

use serde::{Deserialize, Serialize};
use wasmulator_jis_font::{ank_8x16_row, ank_8x8_row};

use crate::profile::{PC88_DISPLAY_HEIGHT, PC88_DISPLAY_WIDTH};

/// Size of one planar GVRAM bitplane (`16 KiB` = `200 * 80` visible + `384` spare bytes).
pub const GVRAM_PLANE_SIZE: usize = 16_384;
/// Total planar GVRAM size (`3 * 16 KiB = 48 KiB`: Plane 0=Blue, Plane 1=Red, Plane 2=Green).
pub const GVRAM_TOTAL_SIZE: usize = GVRAM_PLANE_SIZE * 3;
/// High-speed Text VRAM size (`4 KiB`, `$F000..=$FFFF`).
pub const TVRAM_SIZE: usize = 4_096;
/// Pre-allocated RGBA8888 output framebuffer size (`640 * 400 * 4 = 1,024,000` bytes).
pub const FRAMEBUFFER_LEN: usize =
    (PC88_DISPLAY_WIDTH as usize) * (PC88_DISPLAY_HEIGHT as usize) * 4;

/// Exact 3-bit-to-8-bit analog DAC table (`round(v * 255 / 7)`).
const DAC3_TO_U8: [u8; 8] = [0, 36, 73, 109, 146, 182, 219, 255];

/// Standard 8-color digital GRB palette (`bit 0 = B, bit 1 = R, bit 2 = G`) as 3-bit RGB triples.
const DIGITAL_PALETTE_RGB333: [[u8; 3]; 8] = [
    [0, 0, 0], // 0: Black
    [0, 0, 7], // 1: Blue
    [7, 0, 0], // 2: Red
    [7, 0, 7], // 3: Magenta
    [0, 7, 0], // 4: Green
    [0, 7, 7], // 5: Cyan
    [7, 7, 0], // 6: Yellow
    [7, 7, 7], // 7: White
];

/// PC-8801mkII SR / MA Hardware ALU (`$32` bit 6 enable, `$34` ALU1 ops, `$35` ALU2 compare/copy).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct HardwareAlu {
    /// Port `$34`: nibble-split 2-bit logic op per plane `p` (`0=B, 1=R, 2=G`):
    /// `op = (((alu1 >> (4 + p)) & 1) << 1) | ((alu1 >> p) & 1)`.
    /// `00` = Reset (`v & !d`), `01` = Set (`v | d`), `10` = XOR (`v ^ d`), `11` = NOP (`v`).
    pub alu1: u8,
    /// Port `$35`: `bits 2..0` = color compare (B/R/G), `bits 5..4` = write source (`GD`),
    /// `bit 7` = `GAM` (gates ALU GVRAM mapping at `$C000..=$FFFF` when `$32` bit 6 == `1`).
    pub alu2: u8,
    /// Internal 3-plane read latch populated on every ALU GVRAM read (`[B, R, G]`).
    pub latch: [u8; 3],
}

impl HardwareAlu {
    pub const fn new() -> Self {
        Self {
            alu1: 0,
            alu2: 0,
            latch: [0; 3],
        }
    }

    /// Reads `$C000..=$FFFF` (`off = addr & 0x3FFF`) in Hardware ALU mode.
    ///
    /// Always latches all 3 planes `[B, R, G]` into `self.latch` and returns the 8-pixel
    /// color-compare bitmask where bit `k` is `1` iff pixel `k`'s `(B, R, G)` matches `alu2 & 0x07`.
    #[inline]
    pub fn read_gvram(&mut self, gvram: &[u8], off: usize) -> u8 {
        let b = gvram[off];
        let r = gvram[GVRAM_PLANE_SIZE + off];
        let g = gvram[GVRAM_PLANE_SIZE * 2 + off];
        self.latch = [b, r, g];

        let cmp_b = if (self.alu2 & 0x01) != 0 { 0xFF } else { 0x00 };
        let cmp_r = if (self.alu2 & 0x02) != 0 { 0xFF } else { 0x00 };
        let cmp_g = if (self.alu2 & 0x04) != 0 { 0xFF } else { 0x00 };
        (!(b ^ cmp_b)) & (!(r ^ cmp_r)) & (!(g ^ cmp_g))
    }

    /// Writes `$C000..=$FFFF` (`off = addr & 0x3FFF`) in Hardware ALU mode.
    ///
    /// - `GD == 0` (`alu2[5:4] == 00`): applies per-plane nibble-split `$34` (`ALU1`) op using CPU `val`.
    /// - `GD == 1` (`alu2[5:4] == 01`): copies all 3 latched planes `latch[0..3]` to `off`
    ///   (single-write 3-plane VRAM-to-VRAM block transfer).
    /// - `GD == 2` (`alu2[5:4] == 10`): copies `latch[0]` (Blue) into Plane 1 (Red).
    /// - `GD == 3` (`alu2[5:4] == 11`): copies `latch[1]` (Red) into Plane 0 (Blue).
    #[inline]
    pub fn write_gvram(&self, gvram: &mut [u8], off: usize, val: u8) {
        let gd = (self.alu2 >> 4) & 0x03;
        match gd {
            0 => {
                for plane in 0..3usize {
                    let idx = plane * GVRAM_PLANE_SIZE + off;
                    let op = (((self.alu1 >> (4 + plane)) & 1) << 1) | ((self.alu1 >> plane) & 1);
                    let cur = gvram[idx];
                    gvram[idx] = match op {
                        0 => cur & !val, // RESET
                        1 => cur | val,  // SET
                        2 => cur ^ val,  // XOR / INVERT
                        _ => cur,        // NOP
                    };
                }
            }
            1 => {
                gvram[off] = self.latch[0];
                gvram[GVRAM_PLANE_SIZE + off] = self.latch[1];
                gvram[GVRAM_PLANE_SIZE * 2 + off] = self.latch[2];
            }
            2 => {
                gvram[GVRAM_PLANE_SIZE + off] = self.latch[0];
            }
            _ => {
                gvram[off] = self.latch[1];
            }
        }
    }
}

/// NEC μPD3301 Programmable CRT Controller (`$50` Data, `$51` Command/Status).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CrtcUpd3301 {
    pub display_enabled: bool,
    pub cols: u8,
    pub rows: u8,
    pub lines_per_row: u8,
    pub attr_pairs_per_row: u8,
    pub color_attr_mode: bool,
    pub cursor_visible: bool,
    pub cursor_x: u8,
    pub cursor_y: u8,
    pub irq_mask: u8,
    pub status: u8,
    // Command parameter sequencing
    cmd_active: u8,
    param_idx: u8,
    param_expected: u8,
    params: [u8; 5],
}

impl Default for CrtcUpd3301 {
    fn default() -> Self {
        Self::new()
    }
}

impl CrtcUpd3301 {
    pub const fn new() -> Self {
        Self {
            display_enabled: true,
            cols: 80,
            rows: 25,
            lines_per_row: 16,
            attr_pairs_per_row: 20,
            color_attr_mode: true,
            cursor_visible: true,
            cursor_x: 0,
            cursor_y: 0,
            irq_mask: 0x03,
            status: 0x10,
            cmd_active: 0,
            param_idx: 0,
            param_expected: 0,
            params: [0; 5],
        }
    }

    pub fn write_command(&mut self, cmd: u8) {
        self.param_idx = 0;
        self.param_expected = 0;
        self.cmd_active = cmd;

        match cmd & 0xE0 {
            0x00 => {
                // Reset CRTC: expects 5 parameter bytes on $50
                self.display_enabled = false;
                self.status &= !0x10;
                self.param_expected = 5;
            }
            0x20 => {
                // Start Display
                self.display_enabled = true;
                self.status |= 0x10;
            }
            0x40 => {
                // Set Interrupt Mask (bit 0 = VBlank/End of Display, bit 1 = Special Char)
                self.irq_mask = cmd & 0x03;
            }
            0x80 => {
                // Load Cursor Position: bit 0 enables cursor, followed by (x, y) on $50
                self.cursor_visible = (cmd & 0x01) != 0;
                self.param_expected = 2;
            }
            0xA0 | 0xC0 => {
                // Reset Interrupt / Counters
                self.status &= !0x07;
            }
            _ => {}
        }
    }

    pub fn write_param(&mut self, val: u8) {
        if self.param_idx < self.param_expected {
            let idx = usize::from(self.param_idx);
            if idx < self.params.len() {
                self.params[idx] = val;
            }
            self.param_idx += 1;
            if self.param_idx == self.param_expected {
                self.commit_params();
            }
        }
    }

    fn commit_params(&mut self) {
        match self.cmd_active & 0xE0 {
            0x00 => {
                // Reset parameters:
                // p0 bits 6..0 = chars/line - 2
                // p1 bits 5..0 = rows - 1
                // p2 bits 4..0 = lines/row - 1
                // p4 bits 4..0 = attribute pairs/row - 1, bit 5 = color attr mode (1 = color)
                let cols = ((self.params[0] & 0x7F).saturating_add(2)).clamp(40, 80);
                let rows = ((self.params[1] & 0x3F).saturating_add(1)).clamp(1, 25);
                let lpr = ((self.params[2] & 0x1F).saturating_add(1)).clamp(8, 20);
                let attrs = ((self.params[4] & 0x1F).saturating_add(1)).min(20);
                self.cols = cols;
                self.rows = rows;
                self.lines_per_row = lpr;
                self.attr_pairs_per_row = attrs;
                self.color_attr_mode = (self.params[4] & 0x20) != 0;
            }
            0x80 => {
                self.cursor_x = self.params[0] & 0x7F;
                self.cursor_y = self.params[1] & 0x3F;
            }
            _ => {}
        }
    }

    #[inline]
    pub const fn read_status(&self) -> u8 {
        self.status
    }

    #[inline]
    pub const fn read_data(&self) -> u8 {
        0x00
    }
}

/// NEC μPD8257 4-channel DMA Controller (`$60..=$68`, Channel 2 drives CRTC text refresh).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DmacUpd8257 {
    pub addr: [u16; 4],
    pub count: [u16; 4],
    pub mode: u8,
    pub high_byte_ff: bool,
}

impl Default for DmacUpd8257 {
    fn default() -> Self {
        Self::new()
    }
}

impl DmacUpd8257 {
    pub const fn new() -> Self {
        Self {
            addr: [0, 0, 0xF3C8, 0],
            count: [0, 0, 0x4BB7, 0], // 80+40=120 bytes * 25 rows = 3000 bytes
            mode: 0x84,               // Auto-load + Ch2 CRTC DMA enabled
            high_byte_ff: false,
        }
    }

    pub fn write_port(&mut self, reg: u8, val: u8) {
        if reg == 8 {
            self.mode = val;
            self.high_byte_ff = false;
            return;
        }
        let ch = usize::from((reg >> 1) & 0x03);
        let is_count = (reg & 1) != 0;
        let target = if is_count {
            &mut self.count[ch]
        } else {
            &mut self.addr[ch]
        };
        if !self.high_byte_ff {
            *target = (*target & 0xFF00) | u16::from(val);
        } else {
            *target = (*target & 0x00FF) | (u16::from(val) << 8);
        }
        self.high_byte_ff = !self.high_byte_ff;
    }

    pub fn read_port(&mut self, reg: u8) -> u8 {
        if reg == 8 {
            return self.mode & 0x0F;
        }
        let ch = usize::from((reg >> 1) & 0x03);
        let is_count = (reg & 1) != 0;
        let val = if is_count {
            self.count[ch]
        } else {
            self.addr[ch]
        };
        let byte = if !self.high_byte_ff {
            (val & 0xFF) as u8
        } else {
            (val >> 8) as u8
        };
        self.high_byte_ff = !self.high_byte_ff;
        byte
    }

    /// Returns `true` when CRTC Channel 2 text DMA is enabled.
    #[inline]
    pub const fn text_dma_enabled(&self) -> bool {
        (self.mode & 0x04) != 0
    }

    /// Active CRTC text DMA base address (default `$F3C8`).
    #[inline]
    pub const fn text_dma_addr(&self) -> u16 {
        self.addr[2]
    }
}

/// Serializable SaveState snapshot for [`Pc88Video`] registers & raster state
/// (excludes `gvram`/`tvram` stored in separate raw byte sections and host `framebuffer`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Pc88VideoState {
    pub alu: HardwareAlu,
    pub crtc: CrtcUpd3301,
    pub dmac: DmacUpd8257,
    pub palette_rgb333: [[u8; 3]; 8],
    pub bg_color_rgb333: [u8; 3],
    pub analog_palette: bool,
    pub alu_mode: bool,
    pub gvram_bank: u8,
    pub port_30: u8,
    pub port_31: u8,
    pub port_32: u8,
    pub port_53: u8,
    pub scanlines_200: bool,
    pub mode_15khz: bool,
    pub scanline: u16,
    pub line_cycles: u32,
    pub frame_complete: bool,
    pub vrtc: bool,
    pub hrtc: bool,
    pub blink_frame: u32,
}

/// Complete PC-8801 video engine.
pub struct Pc88Video {
    pub gvram: Vec<u8>,
    pub tvram: Vec<u8>,
    pub framebuffer: Vec<u8>,
    pub alu: HardwareAlu,
    pub crtc: CrtcUpd3301,
    pub dmac: DmacUpd8257,
    /// Active 8-entry RGB333 palette (`[R, G, B]` in `0..=7`).
    pub palette_rgb333: [[u8; 3]; 8],
    /// Background / border color (`$52`).
    pub bg_color_rgb333: [u8; 3],
    /// `$32` bit 5: `true` = Analog 512-color RGB333 palette, `false` = Digital 8-color.
    pub analog_palette: bool,
    /// `$32` bit 6: `true` = Hardware ALU expanded GVRAM mode (gated by `$35` bit 7 `GAM`).
    pub alu_mode: bool,
    /// Active GVRAM bank selected via `$5C..=$5F` (`0=B, 1=R, 2=G, 3=Main RAM`).
    pub gvram_bank: u8,
    pub port_30: u8,
    pub port_31: u8,
    pub port_32: u8,
    /// `$53` plane display disable mask (`bit 0 = Text off, 4 = B off, 5 = R off, 6 = G off`).
    pub port_53: u8,
    pub scanlines_200: bool,
    pub mode_15khz: bool,

    // Raster timing state
    pub scanline: u16,
    pub line_cycles: u32,
    pub frame_complete: bool,
    pub vrtc: bool,
    pub hrtc: bool,
    pub blink_frame: u32,
}

impl Pc88Video {
    pub fn new(scanlines_200: bool, mode_15khz: bool) -> Self {
        let mut v = Self {
            gvram: vec![0u8; GVRAM_TOTAL_SIZE],
            tvram: vec![0u8; TVRAM_SIZE],
            framebuffer: vec![0u8; FRAMEBUFFER_LEN],
            alu: HardwareAlu::new(),
            crtc: CrtcUpd3301::new(),
            dmac: DmacUpd8257::new(),
            palette_rgb333: DIGITAL_PALETTE_RGB333,
            bg_color_rgb333: [0, 0, 0],
            analog_palette: false,
            alu_mode: false,
            gvram_bank: 3,
            port_30: 0x01, // 80-col color text
            port_31: 0x19, // 200-line color graphics enabled (bit0=1, bit3=1, bit4=1)
            port_32: 0x80, // Primary OPN/OPNA INT4 masked at power-on (bit 7 = 1)
            port_53: 0x00,
            scanlines_200,
            mode_15khz,
            scanline: 0,
            line_cycles: 0,
            frame_complete: false,
            vrtc: false,
            hrtc: false,
            blink_frame: 0,
        };
        v.clear_tvram_spaces();
        v
    }

    pub fn reset(&mut self, hard: bool, mode_15khz: bool) {
        self.mode_15khz = mode_15khz;
        self.alu = HardwareAlu::new();
        self.crtc = CrtcUpd3301::new();
        self.dmac = DmacUpd8257::new();
        self.palette_rgb333 = DIGITAL_PALETTE_RGB333;
        self.bg_color_rgb333 = [0, 0, 0];
        self.analog_palette = false;
        self.alu_mode = false;
        self.gvram_bank = 3;
        self.port_30 = 0x01;
        self.port_31 = 0x19;
        self.port_32 = 0x80;
        self.port_53 = 0x00;
        self.scanline = 0;
        self.line_cycles = 0;
        self.frame_complete = false;
        self.vrtc = false;
        self.hrtc = false;
        if hard {
            self.gvram.fill(0);
            self.clear_tvram_spaces();
            self.framebuffer.fill(0);
            self.blink_frame = 0;
        }
    }

    /// Initializes TVRAM `$F3C8..` with spaces and default white color attributes.
    pub fn clear_tvram_spaces(&mut self) {
        self.tvram.fill(0);
        let base = 0x03C8usize; // $F3C8 - $F000
        for row in 0..25usize {
            let row_off = base + row * 120;
            if row_off + 120 <= self.tvram.len() {
                self.tvram[row_off..row_off + 80].fill(b' ');
                // Authentic μPD3301 end-of-line sentinel pair: col 0x80, color 7 (White)
                for pair in 0..20usize {
                    self.tvram[row_off + 80 + pair * 2] = 0x80;
                    self.tvram[row_off + 80 + pair * 2 + 1] = 0xE8;
                }
            }
        }
    }

    /// Writes border / background color port `$52`.
    pub fn write_bg_color(&mut self, val: u8) {
        let idx = usize::from((val >> 4) & 0x07);
        self.bg_color_rgb333 = DIGITAL_PALETTE_RGB333[idx];
    }

    /// Writes palette entry `index` (`0..=7`, ports `$54..=$5B`).
    ///
    /// - Analog mode (`$32` bit 5 == 1):
    ///   - Bit 6 == `0`: sets Blue (`bits 2..0`) and Red (`bits 5..3`).
    ///   - Bit 6 == `1`: sets Green (`bits 2..0`).
    /// - Digital mode (`$32` bit 5 == 0):
    ///   - Bits `2..0` map directly to 8-color GRB (`B=0, R=1, G=2`).
    pub fn write_palette(&mut self, index: usize, val: u8) {
        if index >= 8 {
            return;
        }
        if self.analog_palette {
            if (val & 0x40) == 0 {
                let b = val & 0x07;
                let r = (val >> 3) & 0x07;
                self.palette_rgb333[index][0] = r;
                self.palette_rgb333[index][2] = b;
            } else {
                let g = val & 0x07;
                self.palette_rgb333[index][1] = g;
            }
        } else {
            self.palette_rgb333[index] = DIGITAL_PALETTE_RGB333[usize::from(val & 0x07)];
        }
    }

    /// Returns resolved `[R, G, B, 255]` for palette index `0..=7`.
    #[inline]
    pub const fn palette_rgba(&self, index: usize) -> [u8; 4] {
        let rgb = self.palette_rgb333[index & 7];
        [
            DAC3_TO_U8[(rgb[0] & 7) as usize],
            DAC3_TO_U8[(rgb[1] & 7) as usize],
            DAC3_TO_U8[(rgb[2] & 7) as usize],
            0xFF,
        ]
    }

    /// Returns `true` when Hardware ALU GVRAM is actively mapped into `$C000..=$FFFF`
    /// (`$32` bit 6 == `1` AND `$35` bit 7 `GAM` == `1`).
    #[inline]
    pub const fn is_alu_gvram_mapped(&self) -> bool {
        self.alu_mode && (self.alu.alu2 & 0x80) != 0
    }

    /// Reads GVRAM at `off = addr & 0x3FFF` (either via Hardware ALU or selected bank `0..=2`).
    #[inline]
    pub fn read_gvram(&mut self, off: usize) -> u8 {
        if self.is_alu_gvram_mapped() {
            self.alu.read_gvram(&self.gvram, off)
        } else {
            let plane = usize::from(self.gvram_bank.min(2));
            self.gvram[plane * GVRAM_PLANE_SIZE + off]
        }
    }

    /// Side-effect-free peek of GVRAM for disassembler / debugger.
    #[inline]
    pub fn peek_gvram(&self, off: usize) -> u8 {
        let plane = usize::from(self.gvram_bank.min(2));
        self.gvram[plane * GVRAM_PLANE_SIZE + off]
    }

    /// Writes GVRAM at `off = addr & 0x3FFF` (either via Hardware ALU or selected bank `0..=2`).
    #[inline]
    pub fn write_gvram(&mut self, off: usize, val: u8) {
        if self.is_alu_gvram_mapped() {
            self.alu.write_gvram(&mut self.gvram, off, val);
        } else {
            let plane = usize::from(self.gvram_bank.min(2));
            self.gvram[plane * GVRAM_PLANE_SIZE + off] = val;
        }
    }

    /// Advances raster scanline timing by `cycles` Main CPU T-states.
    ///
    /// Returns `true` if a VRTC rising edge (entry into VBlank) occurred during this step.
    #[inline]
    pub fn step_cycles(
        &mut self,
        cycles: u32,
        cycles_per_line: u32,
        total_lines: u16,
        visible_lines: u16,
    ) -> bool {
        let mut vrtc_rising = false;
        self.line_cycles += cycles;

        while self.line_cycles >= cycles_per_line {
            self.line_cycles -= cycles_per_line;
            self.scanline += 1;

            if self.scanline == visible_lines {
                if !self.vrtc {
                    self.vrtc = true;
                    vrtc_rising = true;
                    self.crtc.status |= 0x01;
                }
            } else if self.scanline >= total_lines {
                self.scanline = 0;
                self.vrtc = false;
                self.frame_complete = true;
                self.blink_frame = self.blink_frame.wrapping_add(1);
            }
        }

        // HBlank occupies roughly the final ~22% of each scanline.
        let active_end = (cycles_per_line * 78) / 100;
        self.hrtc = self.line_cycles >= active_end;
        vrtc_rising
    }

    /// Renders the complete 640x400 RGBA8888 framebuffer combining planar GVRAM (200-line 8/512-color
    /// with optional scanlines or 400-line high-res mono) and μPD3301 CRTC text/attributes.
    ///
    /// Zero heap allocations in the rendering hot loop.
    pub fn render_frame(&mut self, main_ram: &[u8]) {
        let mut pal = [[0u8; 4]; 8];
        for (i, slot) in pal.iter_mut().enumerate() {
            *slot = self.palette_rgba(i);
        }
        let bg_rgba = [
            DAC3_TO_U8[(self.bg_color_rgb333[0] & 7) as usize],
            DAC3_TO_U8[(self.bg_color_rgb333[1] & 7) as usize],
            DAC3_TO_U8[(self.bg_color_rgb333[2] & 7) as usize],
            0xFF,
        ];

        let graphics_on = (self.port_31 & 0x08) != 0;
        let color_graphics = (self.port_31 & 0x10) != 0;
        let mode_200line = (self.port_31 & 0x01) != 0 || self.mode_15khz;
        let mask_b = (self.port_53 & 0x10) == 0;
        let mask_r = (self.port_53 & 0x20) == 0;
        let mask_g = (self.port_53 & 0x40) == 0;
        let scanlines_200 = self.scanlines_200;

        let fb = &mut self.framebuffer;
        let gvram = &self.gvram;

        // 1. Graphics Layer (640x200 color/mono OR 640x400 high-res monochrome)
        if !graphics_on {
            for px in fb.chunks_exact_mut(4) {
                px.copy_from_slice(&bg_rgba);
            }
        } else if !color_graphics && !mode_200line {
            // 640x400 High-Resolution Monochrome (Lines 0..200 = Plane 0, Lines 200..400 = Plane 1)
            let fg_mono = pal[7];
            for y in 0..400usize {
                let (plane_base, row_in_plane) = if y < 200 {
                    (0usize, y)
                } else {
                    (GVRAM_PLANE_SIZE, y - 200)
                };
                let row_src = plane_base + row_in_plane * 80;
                let row_dst = y * 640 * 4;
                for col_byte in 0..80usize {
                    let bits = gvram[row_src + col_byte];
                    let base_x = row_dst + col_byte * 32;
                    for bit in 0..8usize {
                        let px = if ((bits >> (7 - bit)) & 1) != 0 {
                            fg_mono
                        } else {
                            bg_rgba
                        };
                        let dst = base_x + bit * 4;
                        fb[dst..dst + 4].copy_from_slice(&px);
                    }
                }
            }
        } else {
            // 640x200 8-Color (Digital or 512-Color Analog) line-doubled / scanlined to 640x400
            for y200 in 0..200usize {
                let src_row = y200 * 80;
                let even_dst_row = (y200 * 2) * 640 * 4;
                let odd_dst_row = even_dst_row + 640 * 4;

                for col_byte in 0..80usize {
                    let b_byte = if mask_b { gvram[src_row + col_byte] } else { 0 };
                    let r_byte = if mask_r {
                        gvram[GVRAM_PLANE_SIZE + src_row + col_byte]
                    } else {
                        0
                    };
                    let g_byte = if mask_g {
                        gvram[GVRAM_PLANE_SIZE * 2 + src_row + col_byte]
                    } else {
                        0
                    };

                    let base_even = even_dst_row + col_byte * 32;
                    let base_odd = odd_dst_row + col_byte * 32;

                    for bit in 0..8usize {
                        let shift = 7 - bit;
                        let color_idx = (((b_byte >> shift) & 1)
                            | (((r_byte >> shift) & 1) << 1)
                            | (((g_byte >> shift) & 1) << 2))
                            as usize;
                        let rgba = if color_idx == 0 {
                            if self.analog_palette {
                                pal[0]
                            } else {
                                bg_rgba
                            }
                        } else if color_graphics {
                            pal[color_idx]
                        } else {
                            // Monochrome 200-line mode: any set plane renders bright white/pal[7]
                            pal[7]
                        };
                        let dx = bit * 4;
                        fb[base_even + dx..base_even + dx + 4].copy_from_slice(&rgba);
                        if scanlines_200 {
                            // Authentic CRT dark scanline on odd lines in 200-line mode
                            fb[base_odd + dx] = rgba[0] >> 2;
                            fb[base_odd + dx + 1] = rgba[1] >> 2;
                            fb[base_odd + dx + 2] = rgba[2] >> 2;
                            fb[base_odd + dx + 3] = 0xFF;
                        } else {
                            fb[base_odd + dx..base_odd + dx + 4].copy_from_slice(&rgba);
                        }
                    }
                }
            }
        }

        // 2. μPD3301 CRTC + μPD8257 DMAC Text Overlay (80x25, 80x20, 40x25, 40x20)
        let text_enabled =
            self.crtc.display_enabled && self.dmac.text_dma_enabled() && (self.port_53 & 0x01) == 0;
        if !text_enabled {
            return;
        }

        let is_80_col = (self.port_30 & 0x01) != 0;
        let visible_cols: usize = if is_80_col { 80 } else { 40 };
        let rows = usize::from(self.crtc.rows.clamp(1, 25));
        let row_height: usize = if rows <= 20 { 20 } else { 16 };
        let use_8x16 = !self.mode_15khz && row_height >= 16;
        let dma_base = self.dmac.text_dma_addr();
        // In High-Speed mode, the CRTC/DMAC reads dedicated High-Speed TVRAM for `$F000..=$FFFF`
        // regardless of `$32` bit 4 (which only controls Main CPU banking at `$F000..=$FFFF`).
        let use_tvram = dma_base >= 0xF000;
        // Port `$30` bit 1 (`0` = color text attributes, `1` = monochrome attributes).
        let color_attr_mode = (self.port_30 & 0x02) == 0;
        let blink_hide = (self.blink_frame & 0x10) != 0;

        // Reusable per-column attribute arrays (stack-allocated, zero heap allocation).
        let mut col_color = [7u8; 80];
        let mut col_attr = [0u8; 80];

        let read_text_byte = |addr16: u16| -> u8 {
            if use_tvram && addr16 >= 0xF000 {
                self.tvram[usize::from(addr16 - 0xF000)]
            } else {
                main_ram[usize::from(addr16)]
            }
        };

        let apply_attr_byte = |attr_byte: u8, cur_color: &mut u8, cur_attr: &mut u8| {
            if color_attr_mode {
                if (attr_byte & 0x08) != 0 {
                    // Color attribute byte: bits 7..5 = GRB color, bit 4 = semigraphics
                    *cur_color = (attr_byte >> 5) & 0x07;
                    if (attr_byte & 0x10) != 0 {
                        *cur_attr |= 0x80;
                    } else {
                        *cur_attr &= !0x80;
                    }
                } else {
                    // Decoration attribute byte:
                    // bit 0 = secret, bit 1 = blink, bit 2 = reverse, bit 4 = upperline, bit 5 = underline
                    *cur_attr = (*cur_attr & 0x80) | (attr_byte & 0x37);
                }
            } else {
                // Monochrome attribute mode: bit 7 = semigraphics, bits 5,4,2,1,0 = decorations
                *cur_color = 7;
                *cur_attr = attr_byte & 0xB7;
            }
        };

        for row in 0..rows {
            let row_addr = dma_base.wrapping_add((row * 120) as u16);

            // Parse μPD3301 attribute pairs (20 pairs = 40 bytes after the 80 character bytes).
            // On real μPD3301 hardware, each pair `(col_k, attr_k)` applies `attr_k` UP TO
            // column `col_k` (spanning `[col_cursor .. col_k)`), with `col_k >= 0x80` terminating
            // the row through column 80.
            let mut cur_color = 7u8;
            let mut cur_attr = 0u8;
            let mut col_cursor = 0usize;
            let mut pair_idx = 0usize;
            let max_pairs = usize::from(self.crtc.attr_pairs_per_row.min(20));

            while col_cursor < 80 {
                if pair_idx >= max_pairs {
                    for c in col_cursor..80 {
                        col_color[c] = cur_color;
                        col_attr[c] = cur_attr;
                    }
                    break;
                }
                let raw_pos = usize::from(read_text_byte(
                    row_addr.wrapping_add((80 + pair_idx * 2) as u16),
                ));
                let attr_byte =
                    read_text_byte(row_addr.wrapping_add((80 + pair_idx * 2 + 1) as u16));
                apply_attr_byte(attr_byte, &mut cur_color, &mut cur_attr);
                pair_idx += 1;

                // Absorb any additional pairs sharing the exact same end column (e.g. color + deco).
                while pair_idx < max_pairs {
                    let next_pos = usize::from(read_text_byte(
                        row_addr.wrapping_add((80 + pair_idx * 2) as u16),
                    ));
                    if next_pos != raw_pos {
                        break;
                    }
                    let next_attr =
                        read_text_byte(row_addr.wrapping_add((80 + pair_idx * 2 + 1) as u16));
                    apply_attr_byte(next_attr, &mut cur_color, &mut cur_attr);
                    pair_idx += 1;
                }

                let end_col = if raw_pos >= 0x80 { 80 } else { raw_pos.min(80) };
                if end_col > col_cursor {
                    for c in col_cursor..end_col {
                        col_color[c] = cur_color;
                        col_attr[c] = cur_attr;
                    }
                    col_cursor = end_col;
                }
                if raw_pos >= 0x80 {
                    break;
                }
            }

            let y_top = row * row_height;
            if y_top >= 400 {
                break;
            }

            for col in 0..visible_cols {
                let buf_col = if is_80_col { col } else { col * 2 };
                let ch = read_text_byte(row_addr.wrapping_add(buf_col as u16));
                let color_idx = usize::from(col_color[buf_col] & 0x07);
                let attr = col_attr[buf_col];

                let secret = (attr & 0x01) != 0;
                let blink = (attr & 0x02) != 0;
                let reverse = (attr & 0x04) != 0;
                let upperline = (attr & 0x10) != 0;
                let underline = (attr & 0x20) != 0;
                let semigraph = (attr & 0x80) != 0;

                let is_cursor = self.crtc.cursor_visible
                    && !blink_hide
                    && usize::from(self.crtc.cursor_y) == row
                    && usize::from(self.crtc.cursor_x) == col;

                // Fast skip transparent blanks with no decoration/reverse/cursor
                if ch == b' ' && !reverse && !underline && !upperline && !is_cursor && !semigraph {
                    continue;
                }

                let fg_rgb = DIGITAL_PALETTE_RGB333[color_idx];
                let fg_rgba = [
                    DAC3_TO_U8[fg_rgb[0] as usize],
                    DAC3_TO_U8[fg_rgb[1] as usize],
                    DAC3_TO_U8[fg_rgb[2] as usize],
                    0xFF,
                ];
                let cell_w = if is_80_col { 8usize } else { 16usize };
                let x_left = col * cell_w;

                for dy in 0..row_height {
                    let py = y_top + dy;
                    if py >= 400 {
                        break;
                    }
                    let mut bits = if secret || (blink && blink_hide) {
                        0x00u8
                    } else if semigraph {
                        // 2x4 PC-88 semigraphics block character (each nibble = 4 vertical segments)
                        let seg = ((dy * 4) / row_height).min(3);
                        let left_on = ((ch >> seg) & 1) != 0;
                        let right_on = ((ch >> (seg + 4)) & 1) != 0;
                        (if left_on { 0xF0 } else { 0 }) | (if right_on { 0x0F } else { 0 })
                    } else if use_8x16 {
                        if dy < 16 {
                            ank_8x16_row(ch, dy as u8)
                        } else {
                            0
                        }
                    } else {
                        let g_row = (dy / 2).min(7) as u8;
                        ank_8x8_row(ch, g_row)
                    };

                    if upperline && dy == 0 {
                        bits = 0xFF;
                    }
                    if underline && dy + 1 == row_height {
                        bits = 0xFF;
                    }
                    if reverse ^ is_cursor {
                        bits = !bits;
                    }
                    if bits == 0 {
                        continue;
                    }

                    let row_off = py * 640 * 4;
                    if is_80_col {
                        for bx in 0..8usize {
                            if ((bits >> (7 - bx)) & 1) != 0 {
                                let off = row_off + (x_left + bx) * 4;
                                self.framebuffer[off..off + 4].copy_from_slice(&fg_rgba);
                            }
                        }
                    } else {
                        for bx in 0..8usize {
                            if ((bits >> (7 - bx)) & 1) != 0 {
                                let off0 = row_off + (x_left + bx * 2) * 4;
                                self.framebuffer[off0..off0 + 4].copy_from_slice(&fg_rgba);
                                self.framebuffer[off0 + 4..off0 + 8].copy_from_slice(&fg_rgba);
                            }
                        }
                    }
                }
            }
        }
    }

    pub fn save_state(&self) -> Pc88VideoState {
        Pc88VideoState {
            alu: self.alu,
            crtc: self.crtc,
            dmac: self.dmac,
            palette_rgb333: self.palette_rgb333,
            bg_color_rgb333: self.bg_color_rgb333,
            analog_palette: self.analog_palette,
            alu_mode: self.alu_mode,
            gvram_bank: self.gvram_bank,
            port_30: self.port_30,
            port_31: self.port_31,
            port_32: self.port_32,
            port_53: self.port_53,
            scanlines_200: self.scanlines_200,
            mode_15khz: self.mode_15khz,
            scanline: self.scanline,
            line_cycles: self.line_cycles,
            frame_complete: self.frame_complete,
            vrtc: self.vrtc,
            hrtc: self.hrtc,
            blink_frame: self.blink_frame,
        }
    }

    pub fn load_state(&mut self, state: &Pc88VideoState) {
        self.alu = state.alu;
        self.crtc = state.crtc;
        self.dmac = state.dmac;
        self.palette_rgb333 = state.palette_rgb333;
        self.bg_color_rgb333 = state.bg_color_rgb333;
        self.analog_palette = state.analog_palette;
        self.alu_mode = state.alu_mode;
        self.gvram_bank = state.gvram_bank.min(3);
        self.port_30 = state.port_30;
        self.port_31 = state.port_31;
        self.port_32 = state.port_32;
        self.port_53 = state.port_53;
        self.scanlines_200 = state.scanlines_200;
        self.mode_15khz = state.mode_15khz;
        self.scanline = state.scanline;
        self.line_cycles = state.line_cycles;
        self.frame_complete = state.frame_complete;
        self.vrtc = state.vrtc;
        self.hrtc = state.hrtc;
        self.blink_frame = state.blink_frame;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hardware_alu_ops_vram_copy_and_color_compare() {
        let mut video = Pc88Video::new(false, false);
        video.alu_mode = true;

        // Nibble-split ALU1: Plane B=SET(01), Plane R=RESET(00), Plane G=SET(01) -> lo=0b101=5, hi=0 -> 0x05
        video.alu.alu1 = 0x05;
        video.alu.alu2 = 0x80; // GAM=1 (ALU GVRAM mapped), GD=0 (CPU write), compare color 0
        assert!(video.is_alu_gvram_mapped());
        video.write_gvram(0x0000, 0xF0); // top 4 pixels -> color 5 (B=1, R=0, G=1)
        assert_eq!(video.gvram[0x0000], 0xF0);
        assert_eq!(video.gvram[GVRAM_PLANE_SIZE], 0x00);
        assert_eq!(video.gvram[GVRAM_PLANE_SIZE * 2], 0xF0);

        // Color compare against color 5 (GAM=1 + B=1, R=0, G=1 -> 0x85)
        video.alu.alu2 = 0x85;
        let cmp = video.read_gvram(0x0000);
        assert_eq!(cmp, 0xF0);
        assert_eq!(video.alu.latch, [0xF0, 0x00, 0xF0]);

        // VRAM-to-VRAM 3-plane copy via GAM=1 + GD=1 ($35 = 0x90)
        video.alu.alu2 = 0x90;
        video.write_gvram(0x0010, 0x00);
        assert_eq!(video.gvram[0x0010], 0xF0);
        assert_eq!(video.gvram[GVRAM_PLANE_SIZE + 0x0010], 0x00);
        assert_eq!(video.gvram[GVRAM_PLANE_SIZE * 2 + 0x0010], 0xF0);

        // XOR op on Plane R, NOP on B & G ($34: B=11, R=10, G=11 -> hi=0b111=7, lo=0b101=5 => 0x75)
        video.alu.alu2 = 0x80;
        video.alu.alu1 = 0x75;
        video.write_gvram(0x0010, 0xAA);
        assert_eq!(video.gvram[0x0010], 0xF0);
        assert_eq!(video.gvram[GVRAM_PLANE_SIZE + 0x0010], 0xAA);
        assert_eq!(video.gvram[GVRAM_PLANE_SIZE * 2 + 0x0010], 0xF0);

        // GAM=0 ($35 = 0x00) unmaps ALU GVRAM even while $32 bit 6 == 1
        video.alu.alu2 = 0x00;
        assert!(!video.is_alu_gvram_mapped());
    }

    #[test]
    fn analog_512_color_palette_and_scanlines_render() {
        let mut video = Pc88Video::new(true, false);
        video.crtc.display_enabled = false;
        video.analog_palette = true;
        // Palette 1: R=5 (bits 5..3), B=3 (bits 2..0) => (5<<3)|3 = 0x2B; G=6 => 0x40|6 = 0x46
        video.write_palette(1, 0x2B);
        video.write_palette(1, 0x46);
        assert_eq!(video.palette_rgb333[1], [5, 6, 3]);
        assert_eq!(video.palette_rgba(1), [182, 219, 109, 255]);

        // Set pixel (0, 0) in Plane B to color 1
        video.gvram[0] = 0x80;
        let main_ram = vec![0u8; 65_536];
        video.render_frame(&main_ram);

        // Even scanline y=0 gets full analog color; odd scanline y=1 gets CRT darkened scanline
        assert_eq!(&video.framebuffer[0..4], &[182, 219, 109, 255]);
        let odd_off = 640 * 4;
        assert_eq!(
            &video.framebuffer[odd_off..odd_off + 4],
            &[182 >> 2, 219 >> 2, 109 >> 2, 255]
        );
    }
}
