// SPDX-License-Identifier: MIT
//! Complete clean-room NEC PC-9801 / PC-9821 video subsystem:
//! - Master uPD7220 Text GDC (`$60/$62`): 80×25 / 80×20 TVRAM (`$A0000`) & AVRAM (`$A2000`),
//!   8 digital colors, reverse, blink, underline, vertical line, secret, smooth scroll, cursor,
//!   CG ports (`$A1/$A3/$A5/$A9`), user CG RAM (`$A4000`), embedded `wasmulator-jis-font`,
//!   and optional BYO `pc98-font` (`262_144` / `294_912` B).
//! - Slave uPD7220 Graphics GDC (`$A0/$A2`, `$A4/$A6`): `640×400` 4-plane planar VRAM
//!   (`$A8000`/`$B0000`/`$B8000`/`$E0000`, 2 pages), 16-of-4096 GRB444 analog palette.
//! - GRCG (`$7C/$7E` TDW/RMW/TCR) & EGC (`$6A=0x05/0x07`, `$4A0..=$4AE` full 16-bit ROP + shifter).
//! - PC-9821 PEGC (`$6A=0x21`, `$E0004/$E0006/$E0100/$E0102`, `$9A8`): `640×400` & `640×480`
//!   256-color packed-pixel `512 KiB` VRAM (banked `$A8000/$B0000` + linear `$F00000`), 24-bit GRB palette.

use serde::{Deserialize, Serialize};
use wasmulator_jis_font::{ank_8x16_row, pc98_cg_port_to_jis, pc98_cg_read};

use crate::profile::{
    Pc98Profile, PC98_24K_HEIGHT, PC98_31K_HEIGHT, PC98_MAX_HEIGHT, PC98_MAX_WIDTH,
};

/// Text VRAM size (`$A0000..=$A1FFF`, 8 KiB = 4096 16-bit LE character cells).
pub const TVRAM_BYTES: usize = 8192;
/// Attribute VRAM size (`$A2000..=$A3FFF`, 8 KiB = 4096 16-bit LE attribute cells).
pub const AVRAM_BYTES: usize = 8192;
/// User-defined CG RAM size (`$A4000..=$A4FFF`, 4 KiB).
pub const CGRAM_BYTES: usize = 4096;
/// Single planar GVRAM plane size (`32 KiB`, `80 × 400 = 32,000` active bytes).
pub const GVRAM_PLANE_BYTES: usize = 32 * 1024;
/// Total planar GVRAM size (`2` pages × `4` planes × `32 KiB` = `256 KiB`).
pub const GVRAM_TOTAL_BYTES: usize = 2 * 4 * GVRAM_PLANE_BYTES;
/// PC-9821 PEGC packed-pixel VRAM size (`512 KiB`).
pub const PEGC_VRAM_BYTES: usize = 512 * 1024;
/// Full RGBA8888 framebuffer capacity (`640 × 480 × 4`).
pub const FRAMEBUFFER_MAX_BYTES: usize = (PC98_MAX_WIDTH as usize) * (PC98_MAX_HEIGHT as usize) * 4;

/// Standard 8-color digital text palette `(R, G, B)` indexed by `(G<<2 | R<<1 | B)`.
const DIGITAL_TEXT_RGB: [[u8; 3]; 8] = [
    [0x00, 0x00, 0x00], // 0: Black
    [0x00, 0x00, 0xFF], // 1: Blue
    [0xFF, 0x00, 0x00], // 2: Red
    [0xFF, 0x00, 0xFF], // 3: Magenta
    [0x00, 0xFF, 0x00], // 4: Green
    [0x00, 0xFF, 0xFF], // 5: Cyan
    [0xFF, 0xFF, 0x00], // 6: Yellow
    [0xFF, 0xFF, 0xFF], // 7: White
];

/// Default PC-98 16-color analog palette `(R, G, B)`.
fn default_pc98_palette() -> [[u8; 3]; 256] {
    let mut pal = [[0u8; 3]; 256];
    let base16: [[u8; 3]; 16] = [
        [0x00, 0x00, 0x00],
        [0x00, 0x00, 0x77],
        [0x77, 0x00, 0x00],
        [0x77, 0x00, 0x77],
        [0x00, 0x77, 0x00],
        [0x00, 0x77, 0x77],
        [0x77, 0x77, 0x00],
        [0x77, 0x77, 0x77],
        [0x44, 0x44, 0x44],
        [0x00, 0x00, 0xFF],
        [0xFF, 0x00, 0x00],
        [0xFF, 0x00, 0xFF],
        [0x00, 0xFF, 0x00],
        [0x00, 0xFF, 0xFF],
        [0xFF, 0xFF, 0x00],
        [0xFF, 0xFF, 0xFF],
    ];
    pal[..16].copy_from_slice(&base16);
    for (i, slot) in pal.iter_mut().enumerate().skip(16) {
        let v = i as u8;
        let r = ((v >> 5) & 7) * 36;
        let g = ((v >> 2) & 7) * 36;
        let b = (v & 3) * 85;
        *slot = [r, g, b];
    }
    pal
}

/// Clean-room NEC μPD7220 GDC register & command state (shared by Master Text and Slave Graphics).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Upd7220 {
    #[serde(default)]
    pub is_master: bool,
    pub display_enabled: bool,
    pub pitch: u16,
    pub cursor_addr: u32,
    pub cursor_enabled: bool,
    pub cursor_blink: bool,
    pub cursor_start: u8,
    pub cursor_end: u8,
    pub lines_per_row: u8,
    #[serde(default = "default_active_lines")]
    pub active_lines: u16,
    pub scroll_start: [u32; 4],
    pub scroll_lines: [u16; 4],
    pub cur_cmd: u8,
    pub params: [u8; 16],
    pub param_count: u8,
    pub read_buf: [u8; 8],
    pub read_idx: u8,
    pub read_len: u8,
    pub vsync_active: bool,
    pub hblank_active: bool,
    pub draw_dir: u8,
    pub vect_dc: u16,
}

const fn default_active_lines() -> u16 {
    400
}

impl Upd7220 {
    pub fn new(is_master: bool) -> Self {
        Self {
            is_master,
            display_enabled: is_master,
            pitch: if is_master { 80 } else { 40 },
            cursor_addr: 0,
            cursor_enabled: is_master,
            cursor_blink: true,
            cursor_start: 14,
            cursor_end: 15,
            lines_per_row: if is_master { 16 } else { 1 },
            active_lines: 400,
            scroll_start: [0; 4],
            scroll_lines: [400, 0, 0, 0],
            cur_cmd: 0,
            params: [0; 16],
            param_count: 0,
            read_buf: [0; 8],
            read_idx: 0,
            read_len: 0,
            vsync_active: false,
            hblank_active: false,
            draw_dir: 0,
            vect_dc: 0,
        }
    }

    /// Reads GDC status register (`$60` Master / `$A0` Slave).
    #[inline]
    pub fn read_status(&self) -> u8 {
        let mut st = 0x04; // FIFO empty
        if self.read_idx < self.read_len {
            st |= 0x01; // Data ready
        }
        if self.vsync_active {
            st |= 0x20;
        }
        if self.hblank_active {
            st |= 0x40;
        }
        st
    }

    /// Reads GDC parameter/data FIFO (`$62` Master / `$A2` Slave).
    #[inline]
    pub fn read_data(&mut self) -> u8 {
        if self.read_idx < self.read_len {
            let b = self.read_buf[usize::from(self.read_idx)];
            self.read_idx += 1;
            b
        } else {
            0xFF
        }
    }

    /// Writes GDC command port (`$62` Master / `$A2` Slave).
    pub fn write_cmd(&mut self, cmd: u8) {
        self.cur_cmd = cmd;
        self.param_count = 0;
        match cmd {
            0x00 | 0x01 | 0x09 => {
                // RESET
                self.display_enabled = false;
                self.read_idx = 0;
                self.read_len = 0;
            }
            0x0C | 0x0E => {
                // STOP / SYNC display off
                self.display_enabled = false;
            }
            0x0D | 0x0F | 0x6B => {
                // START / SYNC display on
                self.display_enabled = true;
            }
            0xE0 => {
                // CSRR: Read Cursor Address (5 bytes)
                let a = self.cursor_addr;
                self.read_buf[0] = (a & 0xFF) as u8;
                self.read_buf[1] = ((a >> 8) & 0xFF) as u8;
                self.read_buf[2] = ((a >> 16) & 0x03) as u8;
                self.read_buf[3] = 0x01;
                self.read_buf[4] = 0x00;
                self.read_idx = 0;
                self.read_len = 5;
            }
            _ => {}
        }
    }

    /// Writes GDC parameter port (`$60` Master / `$A0` Slave).
    pub fn write_param(&mut self, val: u8) {
        let idx = usize::from(self.param_count);
        if idx < self.params.len() {
            self.params[idx] = val;
            self.param_count += 1;
        }
        let n = self.param_count;
        match self.cur_cmd {
            0x0E | 0x0F => {
                // SYNC: P7 (AL low) & P8 bits 1..0 (AL high) specify active display lines (e.g. 200 or 400).
                if n == 8 {
                    let al = u16::from(self.params[6]) | ((u16::from(self.params[7]) & 0x03) << 8);
                    if al > 0 {
                        self.active_lines = al;
                    }
                }
            }
            0x46 => {
                // ZOOM (1 parameter byte: display/character zoom factor; does NOT touch cursor_addr).
            }
            0x47 => {
                // PITCH
                if n == 1 && val > 0 {
                    self.pitch = u16::from(val);
                }
            }
            0x49 => {
                // CSRW: Set Cursor Address (2 or 3 bytes LE)
                if n == 1 {
                    self.cursor_addr = (self.cursor_addr & !0xFF) | u32::from(val);
                } else if n == 2 {
                    self.cursor_addr = (self.cursor_addr & !0xFF00) | (u32::from(val) << 8);
                } else if n == 3 {
                    self.cursor_addr =
                        (self.cursor_addr & 0xFFFF) | ((u32::from(val) & 0x03) << 16);
                }
            }
            0x4B => {
                // CSRFORM
                if n == 1 {
                    self.cursor_enabled = (val & 0x80) != 0;
                    let lr = val & 0x1F;
                    // On Master text GDC, software frequently sends `CSRFORM 0x00` (`LR=0`)
                    // solely to hide the cursor; preserve existing text row height unless
                    // a valid text row height (`LR >= 7`, i.e., >= 8 scanlines) is supplied.
                    if !self.is_master || lr >= 7 {
                        self.lines_per_row = lr.saturating_add(1).max(1);
                    }
                } else if n == 2 {
                    self.cursor_start = val & 0x1F;
                    self.cursor_blink = (val & 0x20) == 0;
                } else if n == 3 {
                    self.cursor_end = (val >> 3) & 0x1F;
                }
            }
            0x4C => {
                // VECTW
                if n == 1 {
                    self.draw_dir = val & 0x07;
                } else if n == 3 {
                    self.vect_dc = u16::from_le_bytes([self.params[1], self.params[2]]) & 0x3FFF;
                }
            }
            0x70..=0x7F => {
                // SCROLL partition table: 4 bytes per partition
                let base_part = usize::from((self.cur_cmd & 0x0F) >> 2);
                let completed = usize::from(n) / 4;
                if n.is_multiple_of(4) && completed > 0 {
                    let p = base_part + completed - 1;
                    if p < 4 {
                        let off = (completed - 1) * 4;
                        let lo = u32::from(self.params[off]);
                        let hi = u32::from(self.params[off + 1]);
                        let b2 = u32::from(self.params[off + 2]);
                        let b3 = u32::from(self.params[off + 3]);
                        let start = lo | (hi << 8) | ((b2 & 0x03) << 16);
                        let lines = (((b2 >> 4) & 0x0F) | ((b3 & 0x3F) << 4)) as u16;
                        self.scroll_start[p] = start;
                        self.scroll_lines[p] = lines;
                    }
                }
            }
            _ => {}
        }
    }
}

/// Clean-room NEC PC-9801 Enhanced Graphic Charger (EGC, `$4A0..=$4AE`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct EgcState {
    pub access: u16,
    pub fgbg: u16,
    pub ope: u16,
    pub fgc: u16,
    pub mask: u16,
    pub bgc: u16,
    pub sft: u16,
    pub leng: u16,
    pub pat: [u16; 4],
    pub fg_pat: [u16; 4],
    pub bg_pat: [u16; 4],
    pub last_vram: [u16; 4],
    // Bit shifter FIFO state (up to 64 bits per plane, MSB-first pixel stream)
    pub shift_buf: [u64; 4],
    pub shift_count: i32,
    pub remain_bits: i32,
    pub src_skip: i32,
    pub dst_skip: i32,
}

impl Default for EgcState {
    fn default() -> Self {
        Self::new()
    }
}

impl EgcState {
    pub fn new() -> Self {
        Self {
            access: 0xFFF0,
            fgbg: 0x00FF,
            ope: 0x0000,
            fgc: 0,
            mask: 0xFFFF,
            bgc: 0,
            sft: 0,
            leng: 0x000F,
            pat: [0; 4],
            fg_pat: [0; 4],
            bg_pat: [0xFFFF; 4],
            last_vram: [0; 4],
            shift_buf: [0; 4],
            shift_count: 0,
            remain_bits: 16,
            src_skip: 0,
            dst_skip: 0,
        }
    }

    #[inline]
    fn expand_color(color: u16) -> [u16; 4] {
        [
            if (color & 1) != 0 { 0xFFFF } else { 0 },
            if (color & 2) != 0 { 0xFFFF } else { 0 },
            if (color & 4) != 0 { 0xFFFF } else { 0 },
            if (color & 8) != 0 { 0xFFFF } else { 0 },
        ]
    }

    pub fn reset_shifter(&mut self) {
        self.shift_buf = [0; 4];
        self.shift_count = 0;
        self.remain_bits = i32::from(self.leng & 0x0FFF) + 1;
        self.src_skip = i32::from(self.sft & 0x0F);
        self.dst_skip = i32::from((self.sft >> 4) & 0x0F);
    }

    pub fn write_reg16(&mut self, port: u16, val: u16) {
        match port & 0x0E {
            0x00 => self.access = val,
            0x02 => self.fgbg = val,
            0x04 => self.ope = val,
            0x06 => {
                self.fgc = val & 0x0F;
                self.fg_pat = Self::expand_color(self.fgc);
            }
            0x08 => self.mask = val,
            0x0A => {
                self.bgc = val & 0x0F;
                self.bg_pat = Self::expand_color(self.bgc);
            }
            0x0C => {
                self.sft = val;
                self.reset_shifter();
            }
            0x0E => {
                self.leng = val & 0x0FFF;
                self.reset_shifter();
            }
            _ => {}
        }
    }

    pub fn write_reg8(&mut self, port: u16, val: u8) {
        let base = port & 0x0E;
        let is_hi = (port & 1) != 0;
        let cur = match base {
            0x00 => self.access,
            0x02 => self.fgbg,
            0x04 => self.ope,
            0x06 => self.fgc,
            0x08 => self.mask,
            0x0A => self.bgc,
            0x0C => self.sft,
            _ => self.leng,
        };
        let next = if is_hi {
            (cur & 0x00FF) | (u16::from(val) << 8)
        } else {
            (cur & 0xFF00) | u16::from(val)
        };
        self.write_reg16(base, next);
    }

    /// Evaluates all 256 PC-98 EGC 3-input ROPs (`P`=bit2, `S`=bit1, `D`=bit0) across 16 pixels.
    #[inline]
    pub const fn eval_rop16(rop: u8, p: u16, s: u16, d: u16) -> u16 {
        let mut out = 0u16;
        if (rop & 0x01) != 0 {
            out |= !p & !s & !d;
        }
        if (rop & 0x02) != 0 {
            out |= !p & !s & d;
        }
        if (rop & 0x04) != 0 {
            out |= !p & s & !d;
        }
        if (rop & 0x08) != 0 {
            out |= !p & s & d;
        }
        if (rop & 0x10) != 0 {
            out |= p & !s & !d;
        }
        if (rop & 0x20) != 0 {
            out |= p & !s & d;
        }
        if (rop & 0x40) != 0 {
            out |= p & s & !d;
        }
        if (rop & 0x80) != 0 {
            out |= p & s & d;
        }
        out
    }

    #[inline]
    fn active_pattern(&self) -> [u16; 4] {
        match (self.fgbg >> 13) & 3 {
            1 => self.bg_pat,
            2 => self.fg_pat,
            _ => self.pat,
        }
    }

    /// Pushes `nbits` (8 or 16, MSB-first pixel stream) into each plane's bit shifter.
    fn shift_push(&mut self, planes: [u16; 4], nbits: i32) {
        let mut feed = planes;
        let mut avail = nbits;
        if self.src_skip > 0 {
            if self.src_skip >= avail {
                self.src_skip -= avail;
                return;
            }
            let skip = self.src_skip as u32;
            for p in &mut feed {
                *p = p.wrapping_shl(skip);
            }
            avail -= self.src_skip;
            self.src_skip = 0;
        }
        let mask = if avail >= 16 {
            0xFFFFu64
        } else {
            ((1u64 << (avail as u32)) - 1) << (16 - avail as u32)
        };
        let keep_shift = (16 - avail) as u32;
        for (i, &w) in feed.iter().enumerate() {
            let bits = (u64::from(w) & mask) >> keep_shift;
            if self.shift_count + avail <= 64 {
                self.shift_buf[i] = (self.shift_buf[i] << (avail as u32)) | bits;
            } else {
                self.shift_buf[i] = bits;
            }
        }
        self.shift_count = (self.shift_count + avail).min(64);
    }

    /// Extracts an aligned 8- or 16-bit pixel slice + active bit-length mask from shifter.
    fn shift_pop(&mut self, width_bits: i32) -> ([u16; 4], u16) {
        let pad_left = self.dst_skip.min(width_bits);
        let active = (width_bits - pad_left).min(self.remain_bits.max(0));
        self.dst_skip = (self.dst_skip - pad_left).max(0);
        self.remain_bits -= active;

        let mut out = [0u16; 4];
        let mut len_mask = 0u16;
        if active > 0 {
            // Construct MSB-first mask starting after `pad_left` bits of width `active`.
            let top_bits = if active >= 16 {
                0xFFFFu16
            } else {
                (((1u32 << (active as u32)) - 1) << (16 - active as u32)) as u16
            };
            len_mask = top_bits >> (pad_left as u32);

            let take = active.min(self.shift_count);
            if take > 0 {
                let rem_in_buf = (self.shift_count - take) as u32;
                let take_mask = (1u64 << (take as u32)) - 1;
                for (i, dst_plane) in out.iter_mut().enumerate() {
                    let extracted = ((self.shift_buf[i] >> rem_in_buf) & take_mask) as u16;
                    // Align MSB of `extracted` (which sits at bit `take-1`) to `15 - pad_left`
                    let pos_shift = (16 - pad_left - take).max(0) as u32;
                    *dst_plane = extracted.wrapping_shl(pos_shift);
                }
                self.shift_count -= take;
                if self.shift_count == 0 {
                    self.shift_buf = [0; 4];
                } else {
                    let keep = (1u64 << (self.shift_count as u32)) - 1;
                    for b in &mut self.shift_buf {
                        *b &= keep;
                    }
                }
            }
        }
        if self.remain_bits <= 0 {
            self.reset_shifter();
        }
        (out, len_mask)
    }
}

/// Serializable SaveState snapshot for [`Pc98Video`] (excluding BYO font ROM & framebuffer).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Pc98VideoState {
    pub master_gdc: Upd7220,
    pub slave_gdc: Upd7220,
    pub egc: EgcState,
    pub mode_ff1: u8,
    pub analog_16_mode: bool,
    pub egc_ext_enable: bool,
    pub egc_enable: bool,
    pub pegc_enable: bool,
    pub pegc_256_mode: bool,
    pub pegc_linear_enable: bool,
    pub pegc_bank: [u16; 2],
    pub mode_31k: bool,
    pub disp_page: u8,
    pub draw_page: u8,
    pub grcg_mode: u8,
    pub grcg_tile: [u8; 4],
    pub grcg_tile_idx: u8,
    pub pal_idx: u8,
    pub palette_rgb: Vec<[u8; 3]>,
    pub digital_pal: [u8; 4],
    pub cg_code_hi: u8,
    pub cg_code_lo: u8,
    pub cg_line: u8,
    pub crtc_regs: [u8; 6],
    pub blink_counter: u16,
    pub scanlines_24k: bool,
    pub show_text: bool,
    pub show_graphics: bool,
    pub show_pegc: bool,
    pub pegc_touched: bool,
}

/// Unified NEC PC-9801 / PC-9821 video subsystem.
pub struct Pc98Video {
    pub has_egc: bool,
    pub has_pegc: bool,
    pub scanlines_24k: bool,

    pub master_gdc: Upd7220,
    pub slave_gdc: Upd7220,
    pub egc: EgcState,

    pub mode_ff1: u8,
    pub analog_16_mode: bool,
    pub egc_ext_enable: bool,
    pub egc_enable: bool,
    pub pegc_enable: bool,
    pub pegc_256_mode: bool,
    pub pegc_linear_enable: bool,
    pub pegc_bank: [u16; 2],
    pub mode_31k: bool,
    pub disp_page: u8,
    pub draw_page: u8,

    pub grcg_mode: u8,
    pub grcg_tile: [u8; 4],
    pub grcg_tile_idx: u8,

    pub pal_idx: u8,
    pub palette_rgb: [[u8; 3]; 256],
    pub digital_pal: [u8; 4],

    pub cg_code_hi: u8,
    pub cg_code_lo: u8,
    pub cg_line: u8,
    pub crtc_regs: [u8; 6],
    pub blink_counter: u16,

    // Debug layer visibility toggles
    pub show_text: bool,
    pub show_graphics: bool,
    pub show_pegc: bool,

    // Video RAM buffers
    pub tvram: Vec<u8>,
    pub avram: Vec<u8>,
    pub cgram: Vec<u8>,
    pub gvram: Vec<u8>,
    pub pegc_vram: Vec<u8>,
    pub pegc_touched: bool,

    // Optional BYO `pc98-font` (`262_144` or `294_912` B)
    pub byo_font: Option<Vec<u8>>,

    // Pre-allocated RGBA8888 output framebuffer (640 × 480 × 4)
    pub framebuffer: Vec<u8>,
}

impl Pc98Video {
    pub fn new(profile: Pc98Profile, scanlines_24k: bool) -> Self {
        let mut vid = Self {
            has_egc: profile.has_egc(),
            has_pegc: profile.has_pegc(),
            scanlines_24k,
            master_gdc: Upd7220::new(true),
            slave_gdc: Upd7220::new(false),
            egc: EgcState::new(),
            mode_ff1: 0x80, // Display enabled, 80-col, attr mode
            analog_16_mode: false,
            egc_ext_enable: false,
            egc_enable: false,
            pegc_enable: false,
            pegc_256_mode: false,
            pegc_linear_enable: false,
            pegc_bank: [0, 1],
            mode_31k: false,
            disp_page: 0,
            draw_page: 0,
            grcg_mode: 0,
            grcg_tile: [0; 4],
            grcg_tile_idx: 0,
            pal_idx: 0,
            palette_rgb: default_pc98_palette(),
            digital_pal: [0x37, 0x15, 0x26, 0x04],
            cg_code_hi: 0,
            cg_code_lo: 0,
            cg_line: 0,
            crtc_regs: [0; 6],
            blink_counter: 0,
            show_text: true,
            show_graphics: true,
            show_pegc: true,
            tvram: vec![0u8; TVRAM_BYTES],
            avram: vec![0u8; AVRAM_BYTES],
            cgram: vec![0u8; CGRAM_BYTES],
            gvram: vec![0u8; GVRAM_TOTAL_BYTES],
            pegc_vram: vec![0u8; PEGC_VRAM_BYTES],
            pegc_touched: false,
            byo_font: None,
            framebuffer: vec![0u8; FRAMEBUFFER_MAX_BYTES],
        };
        vid.clear_text(0x20, 0xE1);
        vid
    }

    pub fn reconfigure(&mut self, profile: Pc98Profile, scanlines_24k: bool) {
        self.has_egc = profile.has_egc();
        self.has_pegc = profile.has_pegc();
        self.scanlines_24k = scanlines_24k;
        if !self.has_egc {
            self.egc_enable = false;
        }
        if !self.has_pegc {
            self.pegc_enable = false;
            self.pegc_256_mode = false;
            self.pegc_linear_enable = false;
            self.mode_31k = false;
        }
    }

    pub fn reset(&mut self) {
        self.master_gdc = Upd7220::new(true);
        self.slave_gdc = Upd7220::new(false);
        self.egc = EgcState::new();
        self.mode_ff1 = 0x80;
        self.analog_16_mode = false;
        self.egc_ext_enable = false;
        self.egc_enable = false;
        self.pegc_enable = false;
        self.pegc_256_mode = false;
        self.pegc_linear_enable = false;
        self.pegc_bank = [0, 1];
        self.mode_31k = false;
        self.disp_page = 0;
        self.draw_page = 0;
        self.grcg_mode = 0;
        self.grcg_tile = [0; 4];
        self.grcg_tile_idx = 0;
        self.pal_idx = 0;
        self.palette_rgb = default_pc98_palette();
        self.digital_pal = [0x37, 0x15, 0x26, 0x04];
        self.cg_code_hi = 0;
        self.cg_code_lo = 0;
        self.cg_line = 0;
        self.crtc_regs = [0; 6];
        self.blink_counter = 0;
        self.tvram.fill(0);
        self.avram.fill(0);
        self.cgram.fill(0);
        self.gvram.fill(0);
        self.pegc_vram.fill(0);
        self.pegc_touched = false;
        self.clear_text(0x20, 0xE1);
    }

    /// Clears TVRAM (`$A0000`) and AVRAM (`$A2000`) with `(ch, attr)`.
    pub fn clear_text(&mut self, ch: u8, attr: u8) {
        for cell in 0..2000usize {
            self.tvram[cell * 2] = ch;
            self.tvram[cell * 2 + 1] = 0x00;
            self.avram[cell * 2] = attr;
            self.avram[cell * 2 + 1] = 0x00;
        }
    }

    /// Active raster height (`480` in 31.4 kHz PEGC mode, `400` in 24.8 kHz mode).
    #[inline]
    pub const fn active_height(&self) -> u16 {
        if self.mode_31k && self.has_pegc {
            PC98_31K_HEIGHT
        } else {
            PC98_24K_HEIGHT
        }
    }

    /// True when PC-9821 PEGC 256-color packed-pixel mode is active.
    #[inline]
    pub const fn is_pegc_256_active(&self) -> bool {
        self.has_pegc && self.pegc_enable && self.pegc_256_mode
    }

    /// True when EGC blitter intercepts planar GVRAM accesses.
    #[inline]
    pub const fn is_egc_active(&self) -> bool {
        self.has_egc && self.egc_ext_enable && self.egc_enable && !self.is_pegc_256_active()
    }

    /// True when GRCG intercepts planar GVRAM accesses.
    #[inline]
    pub const fn is_grcg_active(&self) -> bool {
        (self.grcg_mode & 0x80) != 0 && !self.is_egc_active() && !self.is_pegc_256_active()
    }

    // ---- Mode F/F, Palette, GRCG, CG Port Handlers ----

    /// Writes Mode F/F1 (`$68`): bit 0 = value, bits `3..1` = bit index (`0..=7`).
    pub fn write_mode_ff1(&mut self, val: u8) {
        let bit = (val >> 1) & 0x07;
        if (val & 0x01) != 0 {
            self.mode_ff1 |= 1u8 << bit;
        } else {
            self.mode_ff1 &= !(1u8 << bit);
        }
    }

    /// Writes Mode F/F2 (`$6A`): selects 16-color analog palette, EGC unlock/enable, and PEGC 256-color.
    pub fn write_mode_ff2(&mut self, val: u8) {
        match val {
            0x00 => self.analog_16_mode = false,
            0x01 => self.analog_16_mode = true,
            0x04 => self.egc_ext_enable = false,
            0x05 => self.egc_ext_enable = true,
            0x06 => self.egc_enable = false,
            0x07 => {
                if self.has_egc && self.egc_ext_enable {
                    self.egc_enable = true;
                }
            }
            0x20 => self.pegc_enable = false,
            0x21 if self.has_pegc => self.pegc_enable = true,
            _ => {}
        }
    }

    /// Writes port `$9A8` (PC-9821 31.4 kHz 640×480 vs 24.8 kHz 640×400 sync switch).
    #[inline]
    pub fn write_sync_9a8(&mut self, val: u8) {
        if self.has_pegc {
            self.mode_31k = (val & 0x01) != 0;
        }
    }

    #[inline]
    pub const fn read_sync_9a8(&self) -> u8 {
        if self.mode_31k && self.has_pegc {
            1
        } else {
            0
        }
    }

    /// Writes GRCG mode port `$7C`.
    #[inline]
    pub fn write_grcg_mode(&mut self, val: u8) {
        self.grcg_mode = val;
        self.grcg_tile_idx = 0;
    }

    /// Writes GRCG tile data port `$7E`.
    #[inline]
    pub fn write_grcg_tile(&mut self, val: u8) {
        self.grcg_tile[usize::from(self.grcg_tile_idx & 3)] = val;
        self.grcg_tile_idx = (self.grcg_tile_idx + 1) & 3;
    }

    /// Writes palette ports `$A8`, `$AA`, `$AC`, `$AE` (Index / G / R / B).
    pub fn write_palette(&mut self, port: u16, val: u8) {
        if self.is_pegc_256_active() || self.pegc_enable {
            match port {
                0xA8 => self.pal_idx = val,
                0xAA => self.palette_rgb[usize::from(self.pal_idx)][1] = val, // Green
                0xAC => self.palette_rgb[usize::from(self.pal_idx)][0] = val, // Red
                0xAE => self.palette_rgb[usize::from(self.pal_idx)][2] = val, // Blue
                _ => {}
            }
        } else if self.analog_16_mode {
            let idx = usize::from(self.pal_idx & 0x0F);
            match port {
                0xA8 => self.pal_idx = val & 0x0F,
                0xAA => self.palette_rgb[idx][1] = (val & 0x0F) * 17, // Green
                0xAC => self.palette_rgb[idx][0] = (val & 0x0F) * 17, // Red
                0xAE => self.palette_rgb[idx][2] = (val & 0x0F) * 17, // Blue
                _ => {}
            }
        } else {
            let slot = match port {
                0xA8 => 0,
                0xAA => 1,
                0xAC => 2,
                0xAE => 3,
                _ => return,
            };
            self.digital_pal[slot] = val;
        }
    }

    pub fn read_palette(&self, port: u16) -> u8 {
        if self.is_pegc_256_active() || self.pegc_enable {
            match port {
                0xA8 => self.pal_idx,
                0xAA => self.palette_rgb[usize::from(self.pal_idx)][1],
                0xAC => self.palette_rgb[usize::from(self.pal_idx)][0],
                0xAE => self.palette_rgb[usize::from(self.pal_idx)][2],
                _ => 0xFF,
            }
        } else if self.analog_16_mode {
            let idx = usize::from(self.pal_idx & 0x0F);
            match port {
                0xA8 => self.pal_idx & 0x0F,
                0xAA => self.palette_rgb[idx][1] >> 4,
                0xAC => self.palette_rgb[idx][0] >> 4,
                0xAE => self.palette_rgb[idx][2] >> 4,
                _ => 0xFF,
            }
        } else {
            match port {
                0xA8 => self.digital_pal[0],
                0xAA => self.digital_pal[1],
                0xAC => self.digital_pal[2],
                0xAE => self.digital_pal[3],
                _ => 0xFF,
            }
        }
    }

    // ---- Character Generator (CG ROM / CG RAM / Embedded jis-font / BYO pc98-font) ----

    /// Computes user CG RAM offset for PC-98 Gaiji (`$A1 = 0x56` or `0x57`, i.e., JIS `0x76xx`/`0x77xx`).
    #[inline]
    fn cgram_offset(code_hi: u8, code_lo: u8, row: u8, right_half: bool) -> Option<usize> {
        let hi = code_hi & 0x7F;
        if hi == 0x56 || hi == 0x57 {
            let ch_idx =
                (usize::from(hi - 0x56) * 96) + usize::from(code_lo & 0x7F).saturating_sub(0x20);
            let off = ch_idx * 32 + usize::from(row & 0x0F) * 2 + usize::from(right_half);
            if off < CGRAM_BYTES {
                return Some(off);
            }
        }
        None
    }

    /// Looks up a single 8-pixel glyph row from CG RAM, optional BYO `pc98-font`, or embedded `jis-font`.
    pub fn read_cg_glyph(&self, code_hi: u8, code_lo: u8, row: u8, right_half: bool) -> u8 {
        let hi = code_hi & 0x7F;
        let r = row & 0x0F;

        // 1. User-defined CG RAM (`$A4000`) for Gaiji codes `0x56xx`/`0x57xx`.
        if let Some(off) = Self::cgram_offset(hi, code_lo, r, right_half) {
            let b = self.cgram[off];
            if b != 0 {
                return b;
            }
        }

        // 2. Optional BYO `pc98-font` (`294_912` B standard or `262_144` B Kanji-only).
        if let Some(font) = self.byo_font.as_deref() {
            if hi == 0 {
                if font.len() >= 294_912 {
                    // Standard 288 KiB Anex86/NP2 font.rom: 8×8 ANK (2 KiB) + 8×16 ANK (4 KiB) at +0x800
                    let off = 0x800 + usize::from(code_lo) * 16 + usize::from(r);
                    if off < font.len() {
                        return font[off];
                    }
                }
            } else {
                let base = if font.len() >= 294_912 { 0x1800 } else { 0 };
                let ku_off = usize::from(hi.saturating_sub(1));
                let ten_off = usize::from((code_lo & 0x7F).saturating_sub(0x20));
                if ku_off < 96 && ten_off < 96 {
                    let glyph_idx = ku_off * 96 + ten_off;
                    let off = base + glyph_idx * 32 + usize::from(r) * 2 + usize::from(right_half);
                    if off < font.len() {
                        return font[off];
                    }
                }
            }
        }

        // 3. Embedded clean-room permissive `wasmulator-jis-font`!
        if hi == 0 {
            ank_8x16_row(code_lo, r)
        } else {
            let jis = pc98_cg_port_to_jis(code_lo, hi);
            pc98_cg_read(jis, r, right_half)
        }
    }

    /// Reads CG data port `$A9` using current `$A1` (`cg_code_lo`), `$A3` (`cg_code_hi`), `$A5` (`cg_line`).
    ///
    /// Authentic PC-98 CG ports match TVRAM character words:
    /// - ANK: `$A1 = 0x00`, `$A3 = ank_code` (`0x00..=0xFF`).
    /// - JIS Kanji: `$A1 = jis_lo` (`0x21..=0x7E`), `$A3 = jis_hi - 0x20` (`0x01..=0x5F`).
    /// - `$A5` bit 5 (`0x20`): `1` = left half, `0` = right half.
    #[inline]
    pub fn read_cg_port_a9(&self) -> u8 {
        let row = self.cg_line & 0x0F;
        if self.cg_code_lo == 0 {
            self.read_cg_glyph(0, self.cg_code_hi, row, false)
        } else {
            let hi = self.cg_code_hi & 0x7F;
            if hi == 0 {
                self.read_cg_glyph(0, self.cg_code_lo, row, false)
            } else {
                let right_half = (self.cg_line & 0x20) == 0;
                self.read_cg_glyph(hi, self.cg_code_lo, row, right_half)
            }
        }
    }

    /// Writes CG data port `$A9` into user CG RAM (`$A4000`).
    pub fn write_cg_port_a9(&mut self, val: u8) {
        let row = self.cg_line & 0x0F;
        let right_half = (self.cg_line & 0x20) == 0;
        if let Some(off) = Self::cgram_offset(self.cg_code_hi, self.cg_code_lo, row, right_half) {
            self.cgram[off] = val;
        }
    }

    // ---- Planar GVRAM + GRCG + EGC + PEGC Memory Access ----

    #[inline]
    fn gvram_plane_offset(&self, plane: usize, off: usize) -> usize {
        let page = usize::from(self.draw_page & 1);
        (page * 4 + (plane & 3)) * GVRAM_PLANE_BYTES + (off & (GVRAM_PLANE_BYTES - 1))
    }

    /// Reads 8-bit from planar GVRAM (`plane = 0..4`, `off = 0..32768`), honoring GRCG TCR and EGC.
    pub fn read_gvram8(&mut self, plane: usize, off: usize) -> u8 {
        let off = off & (GVRAM_PLANE_BYTES - 1);
        if self.is_egc_active() {
            return self.egc_read8(off);
        }
        if self.is_grcg_active() && (self.grcg_mode & 0x40) == 0 {
            // GRCG TCR (Tile Compare Read)
            let mut result = 0xFFu8;
            for p in 0..4usize {
                if (self.grcg_mode & (1u8 << p)) == 0 {
                    let b = self.gvram[self.gvram_plane_offset(p, off)];
                    result &= !(b ^ self.grcg_tile[p]);
                }
            }
            return result;
        }
        self.gvram[self.gvram_plane_offset(plane, off)]
    }

    /// Writes 8-bit to planar GVRAM (`plane = 0..4`, `off = 0..32768`), honoring GRCG TDW/RMW and EGC.
    pub fn write_gvram8(&mut self, plane: usize, off: usize, val: u8) {
        let off = off & (GVRAM_PLANE_BYTES - 1);
        if self.is_egc_active() {
            self.egc_write8(off, val);
            return;
        }
        if self.is_grcg_active() {
            let rmw = (self.grcg_mode & 0x40) != 0;
            for p in 0..4usize {
                if (self.grcg_mode & (1u8 << p)) == 0 {
                    let idx = self.gvram_plane_offset(p, off);
                    if rmw {
                        let cur = self.gvram[idx];
                        self.gvram[idx] = (cur & !val) | (self.grcg_tile[p] & val);
                    } else {
                        // TDW: Tile Data Write
                        self.gvram[idx] = self.grcg_tile[p];
                    }
                }
            }
            return;
        }
        let idx = self.gvram_plane_offset(plane, off);
        self.gvram[idx] = val;
    }

    /// Reads 16-bit LE word from planar GVRAM (uses native 16-bit EGC when active).
    pub fn read_gvram16(&mut self, plane: usize, off: usize) -> u16 {
        let off = off & (GVRAM_PLANE_BYTES - 1);
        if self.is_egc_active() {
            return self.egc_read16(off);
        }
        let lo = self.read_gvram8(plane, off);
        let hi = self.read_gvram8(plane, (off + 1) & (GVRAM_PLANE_BYTES - 1));
        u16::from_le_bytes([lo, hi])
    }

    /// Writes 16-bit LE word to planar GVRAM (uses native 16-bit EGC when active).
    pub fn write_gvram16(&mut self, plane: usize, off: usize, val: u16) {
        let off = off & (GVRAM_PLANE_BYTES - 1);
        if self.is_egc_active() {
            self.egc_write16(off, val);
            return;
        }
        let [lo, hi] = val.to_le_bytes();
        self.write_gvram8(plane, off, lo);
        self.write_gvram8(plane, (off + 1) & (GVRAM_PLANE_BYTES - 1), hi);
    }

    fn egc_read8(&mut self, off: usize) -> u8 {
        let mut planes = [0u16; 4];
        for (p, slot) in planes.iter_mut().enumerate() {
            let b = self.gvram[self.gvram_plane_offset(p, off)];
            *slot = u16::from(b) << 8;
            self.egc.last_vram[p] = u16::from(b) | (u16::from(b) << 8);
        }
        if ((self.egc.ope >> 8) & 3) == 1 {
            self.egc.pat = self.egc.last_vram;
        }
        if (self.egc.ope & 0x0400) == 0 {
            self.egc.shift_push(planes, 8);
        }
        if (self.egc.fgbg & 0x1000) != 0 {
            // Color compare read
            let pat = self.egc.active_pattern();
            let mut eq = 0xFFu8;
            for p in 0..4 {
                if (self.egc.access & (1u16 << p)) == 0 {
                    let b = (planes[p] >> 8) as u8;
                    let pb = (pat[p] >> 8) as u8;
                    eq &= !(b ^ pb);
                }
            }
            eq
        } else {
            let read_plane = usize::from((self.egc.fgbg >> 8) & 3);
            (planes[read_plane] >> 8) as u8
        }
    }

    fn egc_read16(&mut self, off: usize) -> u16 {
        let off1 = (off + 1) & (GVRAM_PLANE_BYTES - 1);
        let mut planes_be = [0u16; 4];
        for (p, slot) in planes_be.iter_mut().enumerate() {
            let b0 = self.gvram[self.gvram_plane_offset(p, off)];
            let b1 = self.gvram[self.gvram_plane_offset(p, off1)];
            // MSB-first pixel stream: b0 is pixels 0..7 (high byte), b1 is pixels 8..15 (low byte)
            *slot = (u16::from(b0) << 8) | u16::from(b1);
            self.egc.last_vram[p] = *slot;
        }
        if ((self.egc.ope >> 8) & 3) == 1 {
            self.egc.pat = planes_be;
        }
        if (self.egc.ope & 0x0400) == 0 {
            self.egc.shift_push(planes_be, 16);
        }
        if (self.egc.fgbg & 0x1000) != 0 {
            let pat = self.egc.active_pattern();
            let mut eq = 0xFFFFu16;
            for p in 0..4 {
                if (self.egc.access & (1u16 << p)) == 0 {
                    eq &= !(planes_be[p] ^ pat[p]);
                }
            }
            eq.swap_bytes()
        } else {
            let read_plane = usize::from((self.egc.fgbg >> 8) & 3);
            planes_be[read_plane].swap_bytes()
        }
    }

    fn egc_write8(&mut self, off: usize, val: u8) {
        let val_be = u16::from(val) << 8;
        let cpu_src = (self.egc.ope & 0x0400) != 0;
        if cpu_src {
            self.egc.shift_push([val_be; 4], 8);
        }
        let (shifted, len_mask_be) = self.egc.shift_pop(8);
        let reg_mask_be = if (off & 1) == 0 {
            (self.egc.mask & 0x00FF) << 8
        } else {
            self.egc.mask & 0xFF00
        };
        let eff_mask = ((len_mask_be & reg_mask_be) >> 8) as u8;
        let pat = self.egc.active_pattern();
        let write_src = (self.egc.ope >> 11) & 3;
        let rop = (self.egc.ope & 0xFF) as u8;

        for p in 0..4usize {
            let idx = self.gvram_plane_offset(p, off);
            let dst_b = self.gvram[idx];
            if ((self.egc.ope >> 8) & 3) == 2 {
                self.egc.pat[p] = u16::from(dst_b) | (u16::from(dst_b) << 8);
            }
            if (self.egc.access & (1u16 << p)) != 0 {
                continue;
            }
            let src_w = shifted[p];
            let pat_w = pat[p];
            let dst_w = u16::from(dst_b) << 8;
            let out_w = match write_src {
                0 => pat_w,
                1 => EgcState::eval_rop16(rop, pat_w, src_w, dst_w),
                _ => src_w,
            };
            let out_b = (out_w >> 8) as u8;
            self.gvram[idx] = (dst_b & !eff_mask) | (out_b & eff_mask);
        }
    }

    fn egc_write16(&mut self, off: usize, val: u16) {
        let off1 = (off + 1) & (GVRAM_PLANE_BYTES - 1);
        let [lo, hi] = val.to_le_bytes();
        // Pixel stream MSB-first: lo byte = left 8 pixels (bits 15..8), hi byte = right 8 pixels (bits 7..0)
        let val_be = (u16::from(lo) << 8) | u16::from(hi);
        let cpu_src = (self.egc.ope & 0x0400) != 0;
        if cpu_src {
            self.egc.shift_push([val_be; 4], 16);
        }
        let (shifted, len_mask_be) = self.egc.shift_pop(16);
        let reg_mask_be = self.egc.mask.swap_bytes();
        let eff_mask_be = len_mask_be & reg_mask_be;
        let pat = self.egc.active_pattern();
        let write_src = (self.egc.ope >> 11) & 3;
        let rop = (self.egc.ope & 0xFF) as u8;

        for p in 0..4usize {
            let i0 = self.gvram_plane_offset(p, off);
            let i1 = self.gvram_plane_offset(p, off1);
            let dst_be = (u16::from(self.gvram[i0]) << 8) | u16::from(self.gvram[i1]);
            if ((self.egc.ope >> 8) & 3) == 2 {
                self.egc.pat[p] = dst_be;
            }
            if (self.egc.access & (1u16 << p)) != 0 {
                continue;
            }
            let src_w = shifted[p];
            let pat_w = pat[p];
            let out_be = match write_src {
                0 => pat_w,
                1 => EgcState::eval_rop16(rop, pat_w, src_w, dst_be),
                _ => src_w,
            };
            let merged = (dst_be & !eff_mask_be) | (out_be & eff_mask_be);
            self.gvram[i0] = (merged >> 8) as u8;
            self.gvram[i1] = (merged & 0xFF) as u8;
        }
    }

    // ---- PEGC MMIO (`$E0000..=$E01FF`), Banked (`$A8000/$B0000`), and Linear (`$F00000`) ----

    pub fn read_pegc_mmio8(&self, off: u32) -> u8 {
        match off {
            0x004 => (self.pegc_bank[0] & 0xFF) as u8,
            0x005 => (self.pegc_bank[0] >> 8) as u8,
            0x006 => (self.pegc_bank[1] & 0xFF) as u8,
            0x007 => (self.pegc_bank[1] >> 8) as u8,
            0x100 => u8::from(self.pegc_256_mode),
            0x101 => 0,
            0x102 => u8::from(self.pegc_linear_enable),
            0x103 => 0,
            _ => 0,
        }
    }

    pub fn write_pegc_mmio8(&mut self, off: u32, val: u8) {
        match off {
            0x004 => self.pegc_bank[0] = u16::from(val & 0x0F),
            0x005 => {}
            0x006 => self.pegc_bank[1] = u16::from(val & 0x0F),
            0x007 => {}
            0x100 => self.pegc_256_mode = (val & 0x01) != 0,
            0x102 => self.pegc_linear_enable = (val & 0x01) != 0,
            _ => {}
        }
    }

    #[inline]
    pub fn read_pegc_banked8(&self, bank_slot: usize, off: usize) -> u8 {
        let bank = usize::from(self.pegc_bank[bank_slot & 1] & 0x0F);
        let idx = (bank * 32_768 + (off & 0x7FFF)) & (PEGC_VRAM_BYTES - 1);
        self.pegc_vram[idx]
    }

    #[inline]
    pub fn write_pegc_banked8(&mut self, bank_slot: usize, off: usize, val: u8) {
        let bank = usize::from(self.pegc_bank[bank_slot & 1] & 0x0F);
        let idx = (bank * 32_768 + (off & 0x7FFF)) & (PEGC_VRAM_BYTES - 1);
        self.pegc_vram[idx] = val;
        self.pegc_touched = true;
    }

    #[inline]
    pub fn read_pegc_linear8(&self, off: usize) -> u8 {
        self.pegc_vram[off & (PEGC_VRAM_BYTES - 1)]
    }

    #[inline]
    pub fn write_pegc_linear8(&mut self, off: usize, val: u8) {
        self.pegc_vram[off & (PEGC_VRAM_BYTES - 1)] = val;
        self.pegc_touched = true;
    }

    // ---- Full Framebuffer Compositor (640×400 or 640×480 RGBA8888) ----

    /// Renders active Graphics (4-plane GDC or 256-color PEGC) + Text overlay into `self.framebuffer`.
    pub fn render_frame(&mut self) {
        let width = PC98_MAX_WIDTH as usize;
        let height = self.active_height() as usize;
        let fb_len = width * height * 4;
        let mut fb_vec = core::mem::take(&mut self.framebuffer);
        if fb_vec.len() < FRAMEBUFFER_MAX_BYTES {
            fb_vec.resize(FRAMEBUFFER_MAX_BYTES, 0);
        }
        let fb = &mut fb_vec[..fb_len];

        // 1. Graphics background layer (PEGC 256-color or Slave GDC 16-color/8-color 4-plane).
        if self.is_pegc_256_active() && self.show_pegc && self.slave_gdc.display_enabled {
            let vram = &self.pegc_vram;
            let pal = &self.palette_rgb;
            let mut dst = 0usize;
            for y in 0..height {
                let row_off = y * width;
                for x in 0..width {
                    let c = pal[usize::from(vram[row_off + x])];
                    fb[dst] = c[0];
                    fb[dst + 1] = c[1];
                    fb[dst + 2] = c[2];
                    fb[dst + 3] = 0xFF;
                    dst += 4;
                }
            }
        } else if self.show_graphics && self.slave_gdc.display_enabled {
            let page = usize::from(self.disp_page & 1);
            let p0_base = (page * 4) * GVRAM_PLANE_BYTES;
            let p1_base = (page * 4 + 1) * GVRAM_PLANE_BYTES;
            let p2_base = (page * 4 + 2) * GVRAM_PLANE_BYTES;
            let p3_base = (page * 4 + 3) * GVRAM_PLANE_BYTES;
            let use_16 = self.analog_16_mode;
            let pitch_bytes = (usize::from(self.slave_gdc.pitch) * 2).max(80);

            // Multi-partition Slave GDC `SCROLL` (`SAD1..4`, `SL1..4`) & 200-line mode detection.
            let mut part_lens = [0usize; 4];
            part_lens[0] = if self.slave_gdc.scroll_lines[0] == 0 {
                400
            } else {
                usize::from(self.slave_gdc.scroll_lines[0])
            };
            let mut total_part_lines = part_lens[0];
            for (slot, &sl) in part_lens
                .iter_mut()
                .zip(self.slave_gdc.scroll_lines.iter())
                .skip(1)
            {
                let len = usize::from(sl);
                *slot = len;
                if len == 0 {
                    break;
                }
                total_part_lines += len;
            }
            let mode_200 = !self.mode_31k
                && (self.slave_gdc.lines_per_row >= 2
                    || (self.slave_gdc.active_lines > 0 && self.slave_gdc.active_lines <= 200)
                    || (self.mode_ff1 & 0x10) != 0
                    || (total_part_lines > 0 && total_part_lines <= 200));
            let blank_odd_200 = mode_200 && (self.mode_ff1 & 0x10) != 0;

            let mut dst = 0usize;
            for y in 0..height {
                if y >= 400 || (blank_odd_200 && (y & 1) != 0) {
                    for _ in 0..width {
                        fb[dst] = 0;
                        fb[dst + 1] = 0;
                        fb[dst + 2] = 0;
                        fb[dst + 3] = 0xFF;
                        dst += 4;
                    }
                    continue;
                }
                let gy = if mode_200 { y >> 1 } else { y };
                let eff_gy = if total_part_lines > 0 {
                    gy % total_part_lines
                } else {
                    gy
                };
                let mut rem = eff_gy;
                let mut line_off = ((self.slave_gdc.scroll_start[0] as usize * 2)
                    + eff_gy * pitch_bytes)
                    & (GVRAM_PLANE_BYTES - 1);
                for (p, &plen) in part_lens.iter().enumerate() {
                    if plen == 0 {
                        break;
                    }
                    if rem < plen {
                        line_off = ((self.slave_gdc.scroll_start[p] as usize * 2)
                            + rem * pitch_bytes)
                            & (GVRAM_PLANE_BYTES - 1);
                        break;
                    }
                    rem -= plen;
                }
                for bx in 0..80usize {
                    let off = (line_off + bx) & (GVRAM_PLANE_BYTES - 1);
                    let b0 = self.gvram[p0_base + off];
                    let b1 = self.gvram[p1_base + off];
                    let b2 = self.gvram[p2_base + off];
                    let b3 = if use_16 { self.gvram[p3_base + off] } else { 0 };
                    for bit in (0..8u8).rev() {
                        let cidx = usize::from(
                            ((b0 >> bit) & 1)
                                | (((b1 >> bit) & 1) << 1)
                                | (((b2 >> bit) & 1) << 2)
                                | (((b3 >> bit) & 1) << 3),
                        );
                        let rgb = if use_16 {
                            self.palette_rgb[cidx]
                        } else {
                            DIGITAL_TEXT_RGB[cidx & 7]
                        };
                        fb[dst] = rgb[0];
                        fb[dst + 1] = rgb[1];
                        fb[dst + 2] = rgb[2];
                        fb[dst + 3] = 0xFF;
                        dst += 4;
                    }
                }
            }
        } else {
            // Black background when graphics display is off
            for px in fb.chunks_exact_mut(4) {
                px[0] = 0;
                px[1] = 0;
                px[2] = 0;
                px[3] = 0xFF;
            }
        }

        // 2. Master GDC Text overlay (80×25 or 80×20 with authentic PC-98 attributes & JIS Kanji).
        if self.show_text && self.master_gdc.display_enabled && (self.mode_ff1 & 0x80) != 0 {
            let line_h = usize::from(self.master_gdc.lines_per_row.clamp(8, 20));
            let text_rows = (400 / line_h).min(25);
            // Authentic Mode F/F1 (`$68`): bit 0 (`0x01`) = ATR-SEL (`0`=VL Vertical Line, `1`=2×4 GR Semi-Graphic),
            // bit 2 (`0x04`) = COLUMN (`0`=80-col, `1`=40-col).
            let gr_mode = (self.mode_ff1 & 0x01) != 0;
            let vl_mode = !gr_mode;
            let cols_40 = (self.mode_ff1 & 0x04) != 0;
            let blink_phase = (self.blink_counter & 0x10) != 0;
            let cursor_word = self.master_gdc.cursor_addr as usize;
            let scroll_base = (self.master_gdc.scroll_start[0] as usize) & 0x0FFF;

            for trow in 0..text_rows {
                let mut kanji_right_next = false;
                for tcol in 0..80usize {
                    if cols_40 && (tcol & 1) != 0 {
                        continue;
                    }
                    let cell = (scroll_base + trow * 80 + tcol) & 0x0FFF;
                    let ch_lo = self.tvram[cell * 2];
                    let ch_hi = self.tvram[cell * 2 + 1];
                    let attr = self.avram[cell * 2];

                    // Authentic PC-98 TVRAM Kanji word:
                    //   low byte  (`ch_lo`): `jis_hi - 0x20` (bit 7 = 1 explicitly selects right half)
                    //   high byte (`ch_hi`): `jis_lo` (`0x00` = ANK; some PC-98 titles set bit 7 on right half
                    //                        relying on hardware left->right pairing across consecutive cells)
                    let is_kanji = ch_hi != 0;
                    let kanji_right = if is_kanji {
                        let r = kanji_right_next || ((ch_lo | ch_hi) & 0x80) != 0;
                        kanji_right_next = !r;
                        r
                    } else {
                        kanji_right_next = false;
                        false
                    };
                    let code_hi = if is_kanji { ch_lo & 0x7F } else { 0 };
                    let code_lo = if is_kanji { ch_hi & 0x7F } else { ch_lo };

                    let visible = (attr & 0x01) != 0;
                    let blink = (attr & 0x02) != 0;
                    let reverse = (attr & 0x04) != 0;
                    let underline = (attr & 0x08) != 0;
                    let attr_bit4 = (attr & 0x10) != 0;
                    let vline = vl_mode && attr_bit4;
                    let semigraphic = gr_mode && attr_bit4;
                    let color_idx = usize::from((attr >> 5) & 0x07);
                    let fg = DIGITAL_TEXT_RGB[color_idx];
                    let is_cursor = self.master_gdc.cursor_enabled
                        && cell == cursor_word
                        && (!self.master_gdc.cursor_blink || !blink_phase);

                    if !visible && !reverse && !is_cursor && !underline && !vline {
                        continue;
                    }

                    for py in 0..line_h {
                        let sy = trow * line_h + py;
                        if sy >= height {
                            break;
                        }
                        let mut bits = if !visible || (blink && blink_phase) {
                            0u8
                        } else if semigraphic {
                            // 2×4 semi-graphic cell (`GR`, Mode F/F1 bit 0 == 0, AVRAM bit 4 == 1):
                            // bits 0..3 = left 4px quarters (top..bottom), bits 4..7 = right 4px quarters.
                            let q = ((py * 4) / line_h).min(3);
                            let left_on = (ch_lo & (1u8 << q)) != 0;
                            let right_on = (ch_lo & (1u8 << (q + 4))) != 0;
                            (if left_on { 0xF0 } else { 0 }) | (if right_on { 0x0F } else { 0 })
                        } else if py < 16 {
                            self.read_cg_glyph(code_hi, code_lo, py as u8, kanji_right)
                        } else {
                            0u8
                        };
                        if underline && py == line_h - 1 {
                            bits = 0xFF;
                        }
                        if vline {
                            bits |= 0x80;
                        }
                        if reverse {
                            bits = !bits;
                        }
                        if is_cursor
                            && py >= usize::from(self.master_gdc.cursor_start)
                            && py <= usize::from(self.master_gdc.cursor_end)
                        {
                            bits = !bits;
                        }

                        if bits == 0 {
                            continue;
                        }

                        let row_off = sy * width * 4;
                        if cols_40 {
                            for bit in 0..8usize {
                                if (bits & (0x80 >> bit)) != 0 {
                                    let sx = tcol * 8 + bit * 2;
                                    for dx in 0..2usize {
                                        if sx + dx < width {
                                            let p = row_off + (sx + dx) * 4;
                                            fb[p] = fg[0];
                                            fb[p + 1] = fg[1];
                                            fb[p + 2] = fg[2];
                                            fb[p + 3] = 0xFF;
                                        }
                                    }
                                }
                            }
                        } else {
                            for bit in 0..8usize {
                                if (bits & (0x80 >> bit)) != 0 {
                                    let sx = tcol * 8 + bit;
                                    let p = row_off + sx * 4;
                                    fb[p] = fg[0];
                                    fb[p + 1] = fg[1];
                                    fb[p + 2] = fg[2];
                                    fb[p + 3] = 0xFF;
                                }
                            }
                        }
                    }
                }
            }
        }

        // 3. Optional 24 kHz CRT scanline effect (24.8 kHz mode only).
        if self.scanlines_24k && !self.mode_31k {
            for y in (1..height).step_by(2) {
                let row_start = y * width * 4;
                let row = &mut fb[row_start..row_start + width * 4];
                for px in row.chunks_exact_mut(4) {
                    px[0] = (u16::from(px[0]) * 3 / 4) as u8;
                    px[1] = (u16::from(px[1]) * 3 / 4) as u8;
                    px[2] = (u16::from(px[2]) * 3 / 4) as u8;
                }
            }
        }
        self.framebuffer = fb_vec;
    }

    /// Captures deterministic SaveState metadata (VRAM slices stored separately in WMLT).
    pub fn save_state(&self) -> Pc98VideoState {
        Pc98VideoState {
            master_gdc: self.master_gdc.clone(),
            slave_gdc: self.slave_gdc.clone(),
            egc: self.egc.clone(),
            mode_ff1: self.mode_ff1,
            analog_16_mode: self.analog_16_mode,
            egc_ext_enable: self.egc_ext_enable,
            egc_enable: self.egc_enable,
            pegc_enable: self.pegc_enable,
            pegc_256_mode: self.pegc_256_mode,
            pegc_linear_enable: self.pegc_linear_enable,
            pegc_bank: self.pegc_bank,
            mode_31k: self.mode_31k,
            disp_page: self.disp_page,
            draw_page: self.draw_page,
            grcg_mode: self.grcg_mode,
            grcg_tile: self.grcg_tile,
            grcg_tile_idx: self.grcg_tile_idx,
            pal_idx: self.pal_idx,
            palette_rgb: self.palette_rgb.to_vec(),
            digital_pal: self.digital_pal,
            cg_code_hi: self.cg_code_hi,
            cg_code_lo: self.cg_code_lo,
            cg_line: self.cg_line,
            crtc_regs: self.crtc_regs,
            blink_counter: self.blink_counter,
            scanlines_24k: self.scanlines_24k,
            show_text: self.show_text,
            show_graphics: self.show_graphics,
            show_pegc: self.show_pegc,
            pegc_touched: self.pegc_touched,
        }
    }

    /// Restores deterministic SaveState metadata.
    pub fn load_state(&mut self, state: &Pc98VideoState) {
        self.master_gdc = state.master_gdc.clone();
        self.slave_gdc = state.slave_gdc.clone();
        self.egc = state.egc.clone();
        self.mode_ff1 = state.mode_ff1;
        self.analog_16_mode = state.analog_16_mode;
        self.egc_ext_enable = state.egc_ext_enable;
        self.egc_enable = state.egc_enable;
        self.pegc_enable = state.pegc_enable;
        self.pegc_256_mode = state.pegc_256_mode;
        self.pegc_linear_enable = state.pegc_linear_enable;
        self.pegc_bank = state.pegc_bank;
        self.mode_31k = state.mode_31k;
        self.disp_page = state.disp_page;
        self.draw_page = state.draw_page;
        self.grcg_mode = state.grcg_mode;
        self.grcg_tile = state.grcg_tile;
        self.grcg_tile_idx = state.grcg_tile_idx;
        self.pal_idx = state.pal_idx;
        for (dst, src) in self.palette_rgb.iter_mut().zip(state.palette_rgb.iter()) {
            *dst = *src;
        }
        self.digital_pal = state.digital_pal;
        self.cg_code_hi = state.cg_code_hi;
        self.cg_code_lo = state.cg_code_lo;
        self.cg_line = state.cg_line;
        self.crtc_regs = state.crtc_regs;
        self.blink_counter = state.blink_counter;
        self.scanlines_24k = state.scanlines_24k;
        self.show_text = state.show_text;
        self.show_graphics = state.show_graphics;
        self.show_pegc = state.show_pegc;
        self.pegc_touched = state.pegc_touched;
    }
}
