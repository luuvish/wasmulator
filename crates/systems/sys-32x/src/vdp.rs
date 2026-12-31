// SPDX-License-Identifier: MIT
//! Sega 32X SuperVDP (`Sega32xVdp`):
//! - Dual `128 KiB` double-buffered framebuffers (`DRAM 0` & `DRAM 1`) with Overwrite Image
//!   mirror (writes non-zero bytes only) and 4 KiB dirty-page bitmasks for Rewind.
//! - `256 × 16-bit` RGB555 (`TBGR1555`) Color RAM (`CRAM`) with per-entry Through/Priority bit.
//! - All 4 hardware bitmap modes:
//!   - `00` **Blank**: passes Mega Drive VDP video through unmodified.
//!   - `01` **Packed Pixel** (8bpp indexed CRAM + `SFT` 1-pixel horizontal shift).
//!   - `10` **Direct Color** (15bpp `TBGR1555` pixels + per-pixel Through bit).
//!   - `11` **Run-Length Encoding** (`[run_len_minus_1: u8, cram_index: u8]` scanline decoder).
//! - 256-entry Hardware Line Table (`dram[front_fb][0..0x200]`).
//! - Hardware Auto-Fill (`AFLR`, `AFSAR` 8-bit low-byte wrap, `AFDR`, `FEN` busy timer).
//! - VBlank-synchronized Framebuffer Swap (`FBCR.FS`) + `VBLK` / `HBLK` / `PEN` / `FEN`.
//! - Exact per-pixel `PRI` + Through-bit compositing with `MdVdp::render_scanline_with_backdrop`
//!   and optional horizontal composite/dither blend toggle.

use serde::{Deserialize, Serialize};
use wasmulator_md::MdVdp;

use crate::profile::{
    SEGA32X_DISPLAY_MAX_HEIGHT, SEGA32X_DISPLAY_MAX_WIDTH, SEGA32X_DRAM_BANK_BYTES,
};

/// Number of 16-bit RGB555 entries in 32X SuperVDP CRAM (`256 × 2 = 512` bytes).
pub const VDP32X_CRAM_ENTRIES: usize = 256;
/// Byte size of 32X SuperVDP CRAM (`512` bytes).
pub const VDP32X_CRAM_BYTES: usize = VDP32X_CRAM_ENTRIES * 2;
/// Byte mask for addressing inside one `128 KiB` DRAM framebuffer bank.
pub const VDP32X_DRAM_MASK: usize = SEGA32X_DRAM_BANK_BYTES - 1;

/// 32X SuperVDP display bitmap mode (`BMR` bits `1..=0`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum BitmapMode {
    /// `00`: 32X display disabled; Mega Drive video passes through unmodified.
    #[default]
    Blank = 0,
    /// `01`: 8-bit Packed Pixel indexing `256`-entry CRAM (supports `SFT` 1px shift).
    PackedPixel = 1,
    /// `10`: 15-bit Direct Color (`TBGR1555`) pixels with per-pixel Through bit.
    DirectColor = 2,
    /// `11`: Hardware scanline Run-Length Encoding (`(len+1)` pixels of CRAM color).
    RunLength = 3,
}

impl BitmapMode {
    #[inline]
    pub const fn from_bits(bits: u16) -> Self {
        match bits & 0x03 {
            1 => Self::PackedPixel,
            2 => Self::DirectColor,
            3 => Self::RunLength,
            _ => Self::Blank,
        }
    }

    #[inline]
    pub const fn as_u16(self) -> u16 {
        self as u16
    }

    #[inline]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Blank => "Blank",
            Self::PackedPixel => "Packed 8bpp",
            Self::DirectColor => "Direct 15bpp",
            Self::RunLength => "RLE",
        }
    }
}

/// Converts a 16-bit Sega 32X `TBGR1555` word (`T B4..0 G4..0 R4..0`) into RGBA8888.
#[inline]
pub const fn rgb555_to_rgba(word: u16) -> [u8; 4] {
    let r5 = (word & 0x1F) as u8;
    let g5 = ((word >> 5) & 0x1F) as u8;
    let b5 = ((word >> 10) & 0x1F) as u8;
    [
        (r5 << 3) | (r5 >> 2),
        (g5 << 3) | (g5 >> 2),
        (b5 << 3) | (b5 >> 2),
        255,
    ]
}

/// Guest-only deterministic SaveState snapshot of [`Sega32xVdp`] (DRAM banks are persisted in the
/// `"MAIN_RAM"` TLV section for zero-overhead Dirty-Page Rewind).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Sega32xVdpSaveState {
    pub cram: Vec<u16>,
    pub mode: BitmapMode,
    pub pri: bool,
    pub lines_240: bool,
    pub sft: bool,
    pub aflr: u8,
    pub afsar: u16,
    pub afdr: u16,
    pub front_fb: u8,
    pub pending_fs: u8,
    pub fen_busy_cycles: u32,
    pub in_vblank: bool,
    pub in_hblank: bool,
    pub is_pal: bool,
    pub composite_blend: bool,
    pub frame_width: u16,
    pub frame_height: u16,
}

/// Complete Sega 32X SuperVDP with dual `128 KiB` framebuffers, `256`-entry RGB555 CRAM,
/// Line Table, Auto-Fill, and per-pixel MD VDP priority compositor.
pub struct Sega32xVdp {
    /// Dual `128 KiB` framebuffers (`dram[front_fb]` displayed, `dram[front_fb ^ 1]` writable).
    pub dram: [Box<[u8; SEGA32X_DRAM_BANK_BYTES]>; 2],
    /// 32-bit dirty-page bitmask per `128 KiB` DRAM bank (`32` × `4 KiB` pages each).
    pub dram_dirty_pages: [u32; 2],
    /// `256 × 16-bit` RGB555 + Through-bit CRAM.
    pub cram: [u16; VDP32X_CRAM_ENTRIES],
    /// Pre-decoded RGBA8888 CRAM lookup table.
    pub cram_rgba: [[u8; 4]; VDP32X_CRAM_ENTRIES],
    /// Pre-decoded CRAM Through/Priority bit lookup table (`bit 15`).
    pub cram_through: [bool; VDP32X_CRAM_ENTRIES],

    /// Bitmap Mode (`BMR` bits `1..0`).
    pub mode: BitmapMode,
    /// Global Priority bit (`BMR` bit `7`: `0` = MD in front, `1` = 32X in front).
    pub pri: bool,
    /// 240-line PAL vertical mode (`BMR` bit `6`).
    pub lines_240: bool,
    /// Screen Shift 1-pixel horizontal left shift (`SSCR` bit `0`, Packed Pixel mode).
    pub sft: bool,

    /// Auto-Fill Length Register (`AFLR`, fills `aflr + 1` 16-bit words).
    pub aflr: u8,
    /// Auto-Fill Start Address Register (`AFSAR`, 16-bit word offset inside back DRAM).
    pub afsar: u16,
    /// Auto-Fill Data Register (`AFDR`, last fill value).
    pub afdr: u16,
    /// Remaining SH-2 cycles while `FBCR.FEN` reports Auto-Fill busy.
    pub fen_busy_cycles: u32,

    /// Currently displayed framebuffer index (`0` or `1`; write/back buffer is `front_fb ^ 1`).
    pub front_fb: u8,
    /// Latched framebuffer index committed on next VBlank (or immediately if in VBlank/Blank).
    pub pending_fs: u8,

    /// Live scanline status flags reflected in `FBCR` (`VBLK`/`HBLK`/`PEN`).
    pub in_vblank: bool,
    pub in_hblank: bool,
    /// Hardware video standard (`true` = PAL -> `BMR` bit 15 = 0; `false` = NTSC -> bit 15 = 1).
    pub is_pal: bool,
    /// Optional horizontal composite/dither blend pass over final composited scanlines.
    pub composite_blend: bool,

    /// Final composited `320 × 240` RGBA8888 presentation framebuffer (`MD VDP` + `32X SuperVDP`).
    pub framebuffer: Vec<u8>,
    pub frame_width: u16,
    pub frame_height: u16,

    /// Reusable per-scanline scratch buffers (zero heap allocation in hot scanline loop).
    md_line_rgba: Vec<u8>,
    md_line_is_backdrop: Vec<bool>,
}

impl Sega32xVdp {
    pub fn new(is_pal: bool, composite_blend: bool) -> Self {
        let fb_bytes =
            usize::from(SEGA32X_DISPLAY_MAX_WIDTH) * usize::from(SEGA32X_DISPLAY_MAX_HEIGHT) * 4;
        Self {
            dram: [
                Box::new([0u8; SEGA32X_DRAM_BANK_BYTES]),
                Box::new([0u8; SEGA32X_DRAM_BANK_BYTES]),
            ],
            dram_dirty_pages: [0; 2],
            cram: [0u16; VDP32X_CRAM_ENTRIES],
            cram_rgba: [[0, 0, 0, 255]; VDP32X_CRAM_ENTRIES],
            cram_through: [false; VDP32X_CRAM_ENTRIES],
            mode: BitmapMode::Blank,
            pri: false,
            lines_240: false,
            sft: false,
            aflr: 0,
            afsar: 0,
            afdr: 0,
            fen_busy_cycles: 0,
            front_fb: 0,
            pending_fs: 0,
            in_vblank: false,
            in_hblank: false,
            is_pal,
            composite_blend,
            framebuffer: vec![0u8; fb_bytes],
            frame_width: SEGA32X_DISPLAY_MAX_WIDTH,
            frame_height: 224,
            md_line_rgba: vec![0u8; usize::from(SEGA32X_DISPLAY_MAX_WIDTH) * 4],
            md_line_is_backdrop: vec![true; usize::from(SEGA32X_DISPLAY_MAX_WIDTH)],
        }
    }

    pub fn reset(&mut self, is_pal: bool) {
        self.dram[0].fill(0);
        self.dram[1].fill(0);
        self.dram_dirty_pages = [u32::MAX; 2];
        self.cram.fill(0);
        self.rebuild_cram_luts();
        self.mode = BitmapMode::Blank;
        self.pri = false;
        self.lines_240 = false;
        self.sft = false;
        self.aflr = 0;
        self.afsar = 0;
        self.afdr = 0;
        self.fen_busy_cycles = 0;
        self.front_fb = 0;
        self.pending_fs = 0;
        self.in_vblank = false;
        self.in_hblank = false;
        self.is_pal = is_pal;
        self.framebuffer.fill(0);
        self.frame_width = SEGA32X_DISPLAY_MAX_WIDTH;
        self.frame_height = 224;
    }

    /// Rebuilds the 256-entry RGBA8888 and Through-bit CRAM lookup tables.
    pub fn rebuild_cram_luts(&mut self) {
        for i in 0..VDP32X_CRAM_ENTRIES {
            let w = self.cram[i];
            self.cram_rgba[i] = rgb555_to_rgba(w);
            self.cram_through[i] = (w & 0x8000) != 0;
        }
    }

    /// Index of the currently displayed DRAM bank (`0` or `1`).
    #[inline]
    pub const fn front_bank(&self) -> usize {
        (self.front_fb & 1) as usize
    }

    /// Index of the currently writable (back) DRAM bank (`front_fb ^ 1`).
    #[inline]
    pub const fn back_bank(&self) -> usize {
        ((self.front_fb ^ 1) & 1) as usize
    }

    /// Active vertical display height (`240` on PAL when `240` bit set, else `224`).
    #[inline]
    pub const fn active_height(&self) -> u16 {
        if self.is_pal && self.lines_240 {
            240
        } else {
            224
        }
    }

    #[inline]
    pub fn mark_dram_dirty(&mut self, bank: usize, byte_offset: usize) {
        let page = (byte_offset & VDP32X_DRAM_MASK) >> 12;
        self.dram_dirty_pages[bank & 1] |= 1u32 << page;
    }

    /// Advances the Auto-Fill busy counter by `sh2_cycles`.
    #[inline]
    pub fn tick_auto_fill(&mut self, sh2_cycles: u32) {
        self.fen_busy_cycles = self.fen_busy_cycles.saturating_sub(sh2_cycles);
    }

    /// Transitions into VBlank and commits any pending `FBCR.FS` framebuffer flip.
    #[inline]
    pub fn enter_vblank(&mut self) {
        self.in_vblank = true;
        self.front_fb = self.pending_fs & 1;
    }

    /// Transitions out of VBlank at scanline 0.
    #[inline]
    pub fn leave_vblank(&mut self) {
        self.in_vblank = false;
    }

    // ---- SuperVDP Register Interface (`0xA15180..=0xA1518B` / `0x0000_4100..=0x0000_410B`) ----

    /// Reads a 16-bit Big-Endian SuperVDP register at byte offset `reg_off & 0x0E`.
    pub fn read_reg16(&self, reg_off: u32) -> u16 {
        match reg_off & 0x0E {
            0x00 => {
                // Bitmap Mode Register (`BMR`): bit 15 = 1 for NTSC, 0 for PAL!
                let mut v = self.mode.as_u16();
                if !self.is_pal {
                    v |= 0x8000;
                }
                if self.pri {
                    v |= 0x0080;
                }
                if self.lines_240 {
                    v |= 0x0040;
                }
                v
            }
            0x02 => u16::from(self.sft),
            0x04 => u16::from(self.aflr),
            0x06 => self.afsar,
            0x08 => self.afdr,
            0x0A => {
                // Frame Buffer Control Register (`FBCR`):
                // Bit 15: VBLK (1 during VBlank or Blank mode)
                // Bit 14: HBLK (1 during HBlank)
                // Bit 13: PEN  (1 when CRAM accessible: VBlank, HBlank, or Blank mode)
                // Bit 1:  FEN  (1 while Auto-Fill busy)
                // Bit 0:  FS   (currently displayed front framebuffer 0/1)
                let blank = self.mode == BitmapMode::Blank;
                let vblk = self.in_vblank || blank;
                let pen = vblk || self.in_hblank;
                let fen = self.fen_busy_cycles > 0;
                (u16::from(vblk) << 15)
                    | (u16::from(self.in_hblank) << 14)
                    | (u16::from(pen) << 13)
                    | (u16::from(fen) << 1)
                    | u16::from(self.front_fb & 1)
            }
            _ => 0x0000,
        }
    }

    /// Reads an 8-bit byte from a SuperVDP register (`reg_off & 0x0F`).
    #[inline]
    pub fn read_reg8(&self, reg_off: u32) -> u8 {
        let w = self.read_reg16(reg_off & !1);
        if (reg_off & 1) == 0 {
            (w >> 8) as u8
        } else {
            w as u8
        }
    }

    /// Writes a 16-bit Big-Endian value to a SuperVDP register (`reg_off & 0x0E`).
    pub fn write_reg16(&mut self, reg_off: u32, val: u16) {
        match reg_off & 0x0E {
            0x00 => {
                let prev_mode = self.mode;
                self.mode = BitmapMode::from_bits(val);
                self.pri = (val & 0x0080) != 0;
                self.lines_240 = (val & 0x0040) != 0;
                // Entering Blank mode commits any pending FS immediately.
                if self.mode == BitmapMode::Blank && prev_mode != BitmapMode::Blank {
                    self.front_fb = self.pending_fs & 1;
                }
            }
            0x02 => {
                self.sft = (val & 0x0001) != 0;
            }
            0x04 => {
                self.aflr = (val & 0x00FF) as u8;
            }
            0x06 => {
                self.afsar = val;
            }
            0x08 => {
                self.afdr = val;
                self.execute_auto_fill();
            }
            0x0A => {
                let fs = (val & 0x0001) as u8;
                self.pending_fs = fs;
                if self.in_vblank || self.mode == BitmapMode::Blank {
                    self.front_fb = fs;
                }
            }
            _ => {}
        }
    }

    /// Writes an 8-bit byte to a SuperVDP register (`reg_off & 0x0F`).
    pub fn write_reg8(&mut self, reg_off: u32, val: u8) {
        let aligned = reg_off & 0x0E;
        let cur = self.read_reg16(aligned);
        let next = if (reg_off & 1) == 0 {
            (u16::from(val) << 8) | (cur & 0x00FF)
        } else {
            (cur & 0xFF00) | u16::from(val)
        };
        self.write_reg16(aligned, next);
    }

    /// Executes 32X Hardware Auto-Fill: fills `(aflr + 1)` 16-bit words into the back DRAM bank
    /// starting at `afsar` (wrapping ONLY the low 8 bits of `afsar`, per MARS hardware spec!).
    fn execute_auto_fill(&mut self) {
        let bank = self.back_bank();
        let count = usize::from(self.aflr) + 1;
        let [hi, lo] = self.afdr.to_be_bytes();
        let hi_addr = self.afsar & 0xFF00;
        let mut lo_addr = (self.afsar & 0x00FF) as u8;

        for _ in 0..count {
            let word_addr = usize::from(hi_addr | u16::from(lo_addr));
            let byte_off = (word_addr << 1) & (SEGA32X_DRAM_BANK_BYTES - 2);
            self.dram[bank][byte_off] = hi;
            self.dram[bank][byte_off + 1] = lo;
            self.dram_dirty_pages[bank] |= 1u32 << (byte_off >> 12);
            lo_addr = lo_addr.wrapping_add(1);
        }

        self.afsar = hi_addr | u16::from(lo_addr);
        // Hardware Auto-Fill completes in `(7 + 3 * count)` SH-2 cycles.
        self.fen_busy_cycles = 7 + 3 * (count as u32);
    }

    // ---- CRAM (`256 × 16-bit`) Access ----

    #[inline]
    pub fn read_cram16(&self, byte_off: u32) -> u16 {
        let idx = ((byte_off as usize) >> 1) & (VDP32X_CRAM_ENTRIES - 1);
        self.cram[idx]
    }

    #[inline]
    pub fn read_cram8(&self, byte_off: u32) -> u8 {
        let w = self.read_cram16(byte_off);
        if (byte_off & 1) == 0 {
            (w >> 8) as u8
        } else {
            w as u8
        }
    }

    #[inline]
    pub fn write_cram16(&mut self, byte_off: u32, val: u16) {
        let idx = ((byte_off as usize) >> 1) & (VDP32X_CRAM_ENTRIES - 1);
        self.cram[idx] = val;
        self.cram_rgba[idx] = rgb555_to_rgba(val);
        self.cram_through[idx] = (val & 0x8000) != 0;
    }

    #[inline]
    pub fn write_cram8(&mut self, byte_off: u32, val: u8) {
        let idx = ((byte_off as usize) >> 1) & (VDP32X_CRAM_ENTRIES - 1);
        let cur = self.cram[idx];
        let next = if (byte_off & 1) == 0 {
            (u16::from(val) << 8) | (cur & 0x00FF)
        } else {
            (cur & 0xFF00) | u16::from(val)
        };
        self.write_cram16(byte_off, next);
    }

    // ---- DRAM Framebuffer & Overwrite Image Access (Back Buffer `front_fb ^ 1`) ----

    #[inline]
    pub fn read_dram8(&self, byte_off: u32) -> u8 {
        let bank = self.back_bank();
        self.dram[bank][(byte_off as usize) & VDP32X_DRAM_MASK]
    }

    #[inline]
    pub fn read_dram16(&self, byte_off: u32) -> u16 {
        let bank = self.back_bank();
        let off = (byte_off as usize) & (SEGA32X_DRAM_BANK_BYTES - 2);
        u16::from_be_bytes([self.dram[bank][off], self.dram[bank][off + 1]])
    }

    #[inline]
    pub fn read_dram32(&self, byte_off: u32) -> u32 {
        let bank = self.back_bank();
        let off = (byte_off as usize) & (SEGA32X_DRAM_BANK_BYTES - 4);
        u32::from_be_bytes([
            self.dram[bank][off],
            self.dram[bank][off + 1],
            self.dram[bank][off + 2],
            self.dram[bank][off + 3],
        ])
    }

    /// Normal DRAM 8-bit write: per Sega 32X SuperVDP hardware, 8-bit `0x00` byte writes to
    /// normal DRAM (`0x0400_0000..=0x0401_FFFF`) are ignored (only 16/32-bit writes store `0x00`).
    #[inline]
    pub fn write_dram8(&mut self, byte_off: u32, val: u8) {
        if val == 0 {
            return;
        }
        let bank = self.back_bank();
        let off = (byte_off as usize) & VDP32X_DRAM_MASK;
        self.dram[bank][off] = val;
        self.mark_dram_dirty(bank, off);
    }

    #[inline]
    pub fn write_dram16(&mut self, byte_off: u32, val: u16) {
        let bank = self.back_bank();
        let off = (byte_off as usize) & (SEGA32X_DRAM_BANK_BYTES - 2);
        let [hi, lo] = val.to_be_bytes();
        self.dram[bank][off] = hi;
        self.dram[bank][off + 1] = lo;
        self.mark_dram_dirty(bank, off);
    }

    #[inline]
    pub fn write_dram32(&mut self, byte_off: u32, val: u32) {
        let bank = self.back_bank();
        let off = (byte_off as usize) & (SEGA32X_DRAM_BANK_BYTES - 4);
        let b = val.to_be_bytes();
        self.dram[bank][off..off + 4].copy_from_slice(&b);
        self.mark_dram_dirty(bank, off);
    }

    /// Overwrite Image byte write: writes ONLY when `val != 0`.
    #[inline]
    pub fn write_overwrite8(&mut self, byte_off: u32, val: u8) {
        if val != 0 {
            self.write_dram8(byte_off, val);
        }
    }

    /// Overwrite Image 16-bit write: writes each non-zero byte independently.
    #[inline]
    pub fn write_overwrite16(&mut self, byte_off: u32, val: u16) {
        let bank = self.back_bank();
        let off = (byte_off as usize) & (SEGA32X_DRAM_BANK_BYTES - 2);
        let [hi, lo] = val.to_be_bytes();
        let mut wrote = false;
        if hi != 0 {
            self.dram[bank][off] = hi;
            wrote = true;
        }
        if lo != 0 {
            self.dram[bank][off + 1] = lo;
            wrote = true;
        }
        if wrote {
            self.mark_dram_dirty(bank, off);
        }
    }

    /// Overwrite Image 32-bit write: writes each non-zero byte independently.
    #[inline]
    pub fn write_overwrite32(&mut self, byte_off: u32, val: u32) {
        let bank = self.back_bank();
        let off = (byte_off as usize) & (SEGA32X_DRAM_BANK_BYTES - 4);
        let bytes = val.to_be_bytes();
        let mut wrote = false;
        for (i, &b) in bytes.iter().enumerate() {
            if b != 0 {
                self.dram[bank][off + i] = b;
                wrote = true;
            }
        }
        if wrote {
            self.mark_dram_dirty(bank, off);
        }
    }

    // ---- Scanline Compositing with Mega Drive VDP ----

    /// Evaluates Mega Drive VDP scanline `line` with backdrop `/YS` metadata and composites it
    /// per-pixel with the active 32X SuperVDP front framebuffer according to `mode`, `PRI`, and
    /// each 32X pixel's Through bit.
    ///
    /// - `PRI == 0` (MD in front): shows 32X iff `through || md_is_backdrop`, else MD.
    /// - `PRI == 1` (32X in front): shows 32X iff `!through`, else MD (even over MD backdrop).
    /// - `mode == Blank`: passes MD video through unmodified.
    pub fn render_composited_scanline(&mut self, md_vdp: &mut MdVdp, line: u16, present: bool) {
        // Keep MD VDP's internal composite_blend off so we apply composite_blend once at the end
        // across BOTH Mega Drive and 32X pixels uniformly.
        let prev_md_blend = md_vdp.options.composite_blend;
        md_vdp.options.composite_blend = false;

        let width = if present {
            md_vdp.render_scanline_with_backdrop(
                line,
                &mut self.md_line_rgba,
                &mut self.md_line_is_backdrop,
            )
        } else {
            md_vdp.render_scanline_with_backdrop(line, &mut [], &mut self.md_line_is_backdrop)
        };
        md_vdp.options.composite_blend = prev_md_blend;

        self.frame_width = (width as u16).clamp(256, SEGA32X_DISPLAY_MAX_WIDTH);
        self.frame_height = self
            .active_height()
            .max(md_vdp.active_height())
            .min(SEGA32X_DISPLAY_MAX_HEIGHT);

        if !present || line >= SEGA32X_DISPLAY_MAX_HEIGHT {
            return;
        }

        let front = self.front_bank();
        let stride = usize::from(SEGA32X_DISPLAY_MAX_WIDTH) * 4;
        let row_start = usize::from(line) * stride;
        let row_dst = &mut self.framebuffer[row_start..row_start + width * 4];
        let md_rgba = &self.md_line_rgba[..width * 4];
        let md_bg = &self.md_line_is_backdrop[..width];

        let pri = self.pri;
        let fb = &self.dram[front];

        match self.mode {
            BitmapMode::Blank => {
                row_dst.copy_from_slice(md_rgba);
            }
            BitmapMode::PackedPixel => {
                let lt_off = (usize::from(line) & 0xFF) * 2;
                let word_off = u16::from_be_bytes([fb[lt_off], fb[lt_off + 1]]) as usize;
                let base = (word_off * 2).wrapping_add(usize::from(self.sft));

                for x in 0..width {
                    let idx = usize::from(fb[base.wrapping_add(x) & VDP32X_DRAM_MASK]);
                    let through = self.cram_through[idx];
                    let show_32x = if pri { !through } else { through || md_bg[x] };
                    let dst_off = x * 4;
                    if show_32x {
                        row_dst[dst_off..dst_off + 4].copy_from_slice(&self.cram_rgba[idx]);
                    } else {
                        row_dst[dst_off..dst_off + 4]
                            .copy_from_slice(&md_rgba[dst_off..dst_off + 4]);
                    }
                }
            }
            BitmapMode::DirectColor => {
                let lt_off = (usize::from(line) & 0xFF) * 2;
                let word_off = u16::from_be_bytes([fb[lt_off], fb[lt_off + 1]]) as usize;

                for (x, &is_bg) in md_bg.iter().enumerate() {
                    let off = (word_off.wrapping_add(x) & 0xFFFF) * 2;
                    let word = u16::from_be_bytes([fb[off], fb[off + 1]]);
                    let through = (word & 0x8000) != 0;
                    let show_32x = if pri { !through } else { through || is_bg };
                    let dst_off = x * 4;
                    if show_32x {
                        let px = rgb555_to_rgba(word);
                        row_dst[dst_off..dst_off + 4].copy_from_slice(&px);
                    } else {
                        row_dst[dst_off..dst_off + 4]
                            .copy_from_slice(&md_rgba[dst_off..dst_off + 4]);
                    }
                }
            }
            BitmapMode::RunLength => {
                let lt_off = (usize::from(line) & 0xFF) * 2;
                let mut cur_word = u16::from_be_bytes([fb[lt_off], fb[lt_off + 1]]) as usize;
                let mut x = 0usize;

                while x < width {
                    let off = (cur_word & 0xFFFF) * 2;
                    let run_len = usize::from(fb[off]) + 1;
                    let color_idx = usize::from(fb[off + 1]);
                    cur_word = cur_word.wrapping_add(1);

                    let rgba = self.cram_rgba[color_idx];
                    let through = self.cram_through[color_idx];
                    let end = (x + run_len).min(width);

                    if pri {
                        if !through {
                            for px_x in x..end {
                                let dst_off = px_x * 4;
                                row_dst[dst_off..dst_off + 4].copy_from_slice(&rgba);
                            }
                        } else {
                            let b0 = x * 4;
                            let b1 = end * 4;
                            row_dst[b0..b1].copy_from_slice(&md_rgba[b0..b1]);
                        }
                    } else if through {
                        for px_x in x..end {
                            let dst_off = px_x * 4;
                            row_dst[dst_off..dst_off + 4].copy_from_slice(&rgba);
                        }
                    } else {
                        for (px_x, &is_bg) in md_bg.iter().enumerate().take(end).skip(x) {
                            let dst_off = px_x * 4;
                            if is_bg {
                                row_dst[dst_off..dst_off + 4].copy_from_slice(&rgba);
                            } else {
                                row_dst[dst_off..dst_off + 4]
                                    .copy_from_slice(&md_rgba[dst_off..dst_off + 4]);
                            }
                        }
                    }
                    x = end;
                }
            }
        }

        if self.composite_blend {
            let mut prev = [row_dst[0], row_dst[1], row_dst[2], 255];
            for x in 1..width {
                let off = x * 4;
                let cur = [row_dst[off], row_dst[off + 1], row_dst[off + 2], 255];
                row_dst[off] = ((u16::from(prev[0]) + u16::from(cur[0])) >> 1) as u8;
                row_dst[off + 1] = ((u16::from(prev[1]) + u16::from(cur[1])) >> 1) as u8;
                row_dst[off + 2] = ((u16::from(prev[2]) + u16::from(cur[2])) >> 1) as u8;
                row_dst[off + 3] = 255;
                prev = cur;
            }
        }
    }

    /// Returns 32X CRAM as 256 packed `0xAABBGGRR` (`[r, g, b, a]`) colors for debugger palette view.
    pub fn palette_rgba_u32(&self) -> Vec<u32> {
        self.cram_rgba
            .iter()
            .map(|&[r, g, b, a]| u32::from_le_bytes([r, g, b, a]))
            .collect()
    }

    pub fn save_state(&self) -> Sega32xVdpSaveState {
        Sega32xVdpSaveState {
            cram: self.cram.to_vec(),
            mode: self.mode,
            pri: self.pri,
            lines_240: self.lines_240,
            sft: self.sft,
            aflr: self.aflr,
            afsar: self.afsar,
            afdr: self.afdr,
            front_fb: self.front_fb,
            pending_fs: self.pending_fs,
            fen_busy_cycles: self.fen_busy_cycles,
            in_vblank: self.in_vblank,
            in_hblank: self.in_hblank,
            is_pal: self.is_pal,
            composite_blend: self.composite_blend,
            frame_width: self.frame_width,
            frame_height: self.frame_height,
        }
    }

    pub fn load_state(&mut self, st: &Sega32xVdpSaveState) {
        self.cram.fill(0);
        let nc = st.cram.len().min(VDP32X_CRAM_ENTRIES);
        self.cram[..nc].copy_from_slice(&st.cram[..nc]);
        self.rebuild_cram_luts();
        self.mode = st.mode;
        self.pri = st.pri;
        self.lines_240 = st.lines_240;
        self.sft = st.sft;
        self.aflr = st.aflr;
        self.afsar = st.afsar;
        self.afdr = st.afdr;
        self.front_fb = st.front_fb & 1;
        self.pending_fs = st.pending_fs & 1;
        self.fen_busy_cycles = st.fen_busy_cycles;
        self.in_vblank = st.in_vblank;
        self.in_hblank = st.in_hblank;
        self.is_pal = st.is_pal;
        self.composite_blend = st.composite_blend;
        self.frame_width = st.frame_width.clamp(256, SEGA32X_DISPLAY_MAX_WIDTH);
        self.frame_height = st.frame_height.clamp(224, SEGA32X_DISPLAY_MAX_HEIGHT);
        self.dram_dirty_pages = [0; 2];
    }
}
