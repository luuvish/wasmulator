// SPDX-License-Identifier: MIT
//! Clean-room PS1 MDEC (Macroblock Decoder at `0x1F80_1820..=0x1F80_1827`) implementing:
//! - Command 1: Decode Macroblock(s) (`4-bit`, `8-bit`, `24-bit`, `15-bit` output depths, signed/unsigned, bit15 STP mask)
//! - Command 2: Set Luminance (`Y`) and optional Chrominance (`UV`) Quantization Tables
//! - Command 3: Set 64-entry `i16` IDCT Scale Table
//! - Full RL-decode, zig-zag scan, dequantization, separable 2D 8×8 IDCT, YCbCr -> RGB15/RGB24
//! - Complete DMA0 (`MDECin`) and DMA1 (`MDECout`) streaming pipeline + guest-only SaveState.

use serde::{Deserialize, Serialize};
use std::collections::VecDeque;

/// Standard MPEG/JPEG 8×8 zig-zag scan order mapping RL index `0..64` -> row-major `[y*8 + x]`.
const ZIGZAG: [usize; 64] = [
    0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27, 20,
    13, 6, 7, 14, 21, 28, 35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51, 58, 59,
    52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63,
];

/// Active MDEC command state machine.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
enum MdecCommand {
    #[default]
    Idle,
    DecodeMacroblock,
    SetQuantTable {
        has_color: bool,
    },
    SetScaleTable,
}

/// Clean-room PS1 Macroblock Decoder (MDEC).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PsxMdec {
    command: MdecCommand,
    /// Remaining 32-bit parameter words expected for the active command.
    remaining_words: u32,
    /// True immediately after power-on or `MDEC_CTRL` bit 31 reset (until first command),
    /// so `MDECSTAT[15:0]` reads `0x0000` (`0x8004_0000`) per real PS1 silicon.
    after_reset: bool,
    /// Output depth (`0 = 4-bit`, `1 = 8-bit`, `2 = 24-bit`, `3 = 15-bit`).
    out_depth: u8,
    /// Signed output offset flag (`true` = signed `-128..127`, `false` = unsigned `0..255`).
    out_signed: bool,
    /// Bit 15 mask bit forced in 15-bit output mode.
    out_set_bit15: bool,
    /// Current decoded block indicator (`0=Y1, 1=Y2, 2=Y3, 3=Y4, 4=Cr, 5=Cb`).
    current_block: u8,
    /// DMA0 (`MDECin`) enable latch from Control register bit 30.
    dma0_enable: bool,
    /// DMA1 (`MDECout`) enable latch from Control register bit 29.
    dma1_enable: bool,
    /// 64-byte Luminance (`Y`) quantization table.
    qt_y: Vec<u8>,
    /// 64-byte Chrominance (`UV`) quantization table.
    qt_uv: Vec<u8>,
    /// 64-entry signed 16-bit IDCT scale table (Q2.13 fixed-point on PS1 hardware).
    scale_table: Vec<i16>,
    /// Collected input halfwords for the active macroblock decode command.
    in_halfwords: Vec<u16>,
    /// Collected parameter bytes for quant/scale table commands.
    param_buf: Vec<u32>,
    /// Decoded 32-bit output word FIFO drained by CPU reads (`0x1F80_1820`) or DMA1 (`MDECout`).
    out_fifo: VecDeque<u32>,
}

impl Default for PsxMdec {
    fn default() -> Self {
        Self::new()
    }
}

impl PsxMdec {
    pub fn new() -> Self {
        Self {
            command: MdecCommand::Idle,
            remaining_words: 0,
            after_reset: true,
            out_depth: 0,
            out_signed: false,
            out_set_bit15: false,
            current_block: 4,
            dma0_enable: false,
            dma1_enable: false,
            qt_y: vec![16u8; 64],
            qt_uv: vec![16u8; 64],
            scale_table: default_scale_table(),
            in_halfwords: Vec::new(),
            param_buf: Vec::new(),
            out_fifo: VecDeque::new(),
        }
    }

    pub fn reset(&mut self) {
        self.command = MdecCommand::Idle;
        self.remaining_words = 0;
        self.after_reset = true;
        self.out_depth = 0;
        self.out_signed = false;
        self.out_set_bit15 = false;
        self.current_block = 4;
        self.dma0_enable = false;
        self.dma1_enable = false;
        self.in_halfwords.clear();
        self.param_buf.clear();
        self.out_fifo.clear();
    }

    /// Returns `true` if DMA0 (`MDECin`) can currently accept words.
    #[inline]
    pub fn dma0_request(&self) -> bool {
        self.dma0_enable && self.command != MdecCommand::Idle && self.remaining_words > 0
    }

    /// Returns `true` if DMA1 (`MDECout`) currently has decoded output words ready.
    #[inline]
    pub fn dma1_request(&self) -> bool {
        self.dma1_enable && !self.out_fifo.is_empty()
    }

    /// Returns the number of decoded 32-bit words currently buffered in the Data-Out FIFO.
    #[inline]
    pub fn out_fifo_len(&self) -> usize {
        self.out_fifo.len()
    }

    /// Reads MDEC Status Register (`0x1F80_1824`).
    pub fn read_status(&self) -> u32 {
        let mut s = 0u32;
        if self.out_fifo.is_empty() {
            s |= 1 << 31; // Data-Out FIFO Empty
        }
        if self.command != MdecCommand::Idle || !self.out_fifo.is_empty() {
            s |= 1 << 29; // Command Busy
        }
        if self.dma0_request() {
            s |= 1 << 28; // Data-In Request (DMA0)
        }
        if self.dma1_request() {
            s |= 1 << 27; // Data-Out Request (DMA1)
        }
        s |= u32::from(self.out_depth & 3) << 25;
        if self.out_signed {
            s |= 1 << 24;
        }
        if self.out_set_bit15 {
            s |= 1 << 23;
        }
        s |= u32::from(self.current_block & 7) << 16;
        let rem_low = if self.after_reset {
            0
        } else {
            self.remaining_words.wrapping_sub(1) & 0xFFFF
        };
        s | rem_low
    }

    /// Writes MDEC Control / Reset Register (`0x1F80_1824`).
    pub fn write_control(&mut self, val: u32) {
        if (val & 0x8000_0000) != 0 {
            // Reset MDEC (preserves quant/scale tables per hardware spec).
            self.command = MdecCommand::Idle;
            self.remaining_words = 0;
            self.after_reset = true;
            self.out_depth = 0;
            self.out_signed = false;
            self.out_set_bit15 = false;
            self.current_block = 4;
            self.in_halfwords.clear();
            self.param_buf.clear();
            self.out_fifo.clear();
        }
        self.dma0_enable = (val & (1 << 30)) != 0;
        self.dma1_enable = (val & (1 << 29)) != 0;
    }

    /// Reads one 32-bit decoded word from MDEC Data-Out FIFO (`0x1F80_1820` / DMA1).
    #[inline]
    pub fn read_data(&mut self) -> u32 {
        self.out_fifo.pop_front().unwrap_or(0)
    }

    /// Writes one 32-bit command or parameter word to MDEC Command/Data (`0x1F80_1820` / DMA0).
    pub fn write_command(&mut self, word: u32) {
        if self.command == MdecCommand::Idle {
            self.after_reset = false;
            let cmd = (word >> 29) & 0x07;
            self.out_depth = ((word >> 27) & 0x03) as u8;
            self.out_signed = ((word >> 26) & 1) != 0;
            self.out_set_bit15 = ((word >> 25) & 1) != 0;
            match cmd {
                1 => {
                    let count = word & 0xFFFF;
                    self.in_halfwords.clear();
                    self.out_fifo.clear();
                    if count == 0 {
                        self.command = MdecCommand::Idle;
                        self.remaining_words = 0;
                    } else {
                        self.command = MdecCommand::DecodeMacroblock;
                        self.remaining_words = count;
                        self.in_halfwords.reserve((count as usize) * 2);
                    }
                }
                2 => {
                    let has_color = (word & 1) != 0;
                    self.command = MdecCommand::SetQuantTable { has_color };
                    self.remaining_words = if has_color { 32 } else { 16 };
                    self.param_buf.clear();
                }
                3 => {
                    self.command = MdecCommand::SetScaleTable;
                    self.remaining_words = 32;
                    self.param_buf.clear();
                }
                _ => {
                    // NOP / Invalid command
                    self.command = MdecCommand::Idle;
                    self.remaining_words = 0;
                }
            }
            return;
        }

        // Consume parameter word for active command.
        match self.command {
            MdecCommand::DecodeMacroblock => {
                self.in_halfwords.push((word & 0xFFFF) as u16);
                self.in_halfwords.push((word >> 16) as u16);
                self.remaining_words = self.remaining_words.saturating_sub(1);
                if self.remaining_words == 0 {
                    self.decode_all_macroblocks();
                    self.command = MdecCommand::Idle;
                }
            }
            MdecCommand::SetQuantTable { has_color } => {
                self.param_buf.push(word);
                self.remaining_words = self.remaining_words.saturating_sub(1);
                if self.remaining_words == 0 {
                    for (i, &w) in self.param_buf.iter().take(16).enumerate() {
                        let bytes = w.to_le_bytes();
                        self.qt_y[i * 4..i * 4 + 4].copy_from_slice(&bytes);
                    }
                    if has_color {
                        for (i, &w) in self.param_buf.iter().skip(16).take(16).enumerate() {
                            let bytes = w.to_le_bytes();
                            self.qt_uv[i * 4..i * 4 + 4].copy_from_slice(&bytes);
                        }
                    }
                    self.param_buf.clear();
                    self.command = MdecCommand::Idle;
                }
            }
            MdecCommand::SetScaleTable => {
                self.param_buf.push(word);
                self.remaining_words = self.remaining_words.saturating_sub(1);
                if self.remaining_words == 0 {
                    for (i, &w) in self.param_buf.iter().take(32).enumerate() {
                        self.scale_table[i * 2] = (w & 0xFFFF) as i16;
                        self.scale_table[i * 2 + 1] = (w >> 16) as i16;
                    }
                    self.param_buf.clear();
                    self.command = MdecCommand::Idle;
                }
            }
            MdecCommand::Idle => {}
        }
    }

    /// Decodes all macroblocks buffered in `in_halfwords` into `out_fifo`.
    fn decode_all_macroblocks(&mut self) {
        let mut cursor = 0usize;
        let len = self.in_halfwords.len();

        while cursor < len {
            // Skip padding 0xFE00 words between macroblocks.
            while cursor < len && self.in_halfwords[cursor] == 0xFE00 {
                cursor += 1;
            }
            if cursor >= len {
                break;
            }

            match self.out_depth {
                0 | 1 => {
                    // 4-bit or 8-bit Monochrome: 1 Y block (8×8 pixels)
                    let mut y_blk = [0i16; 64];
                    self.current_block = 0;
                    if !self.rl_decode_block(&mut cursor, &mut y_blk, true) {
                        break;
                    }
                    self.emit_mono_block(&y_blk);
                }
                _ => {
                    // 24-bit or 15-bit Color: Cr, Cb, Y1, Y2, Y3, Y4 -> 16×16 RGB macroblock
                    let mut cr = [0i16; 64];
                    let mut cb = [0i16; 64];
                    let mut y1 = [0i16; 64];
                    let mut y2 = [0i16; 64];
                    let mut y3 = [0i16; 64];
                    let mut y4 = [0i16; 64];

                    self.current_block = 4;
                    if !self.rl_decode_block(&mut cursor, &mut cr, false) {
                        break;
                    }
                    self.current_block = 5;
                    if !self.rl_decode_block(&mut cursor, &mut cb, false) {
                        break;
                    }
                    self.current_block = 0;
                    if !self.rl_decode_block(&mut cursor, &mut y1, true) {
                        break;
                    }
                    self.current_block = 1;
                    if !self.rl_decode_block(&mut cursor, &mut y2, true) {
                        break;
                    }
                    self.current_block = 2;
                    if !self.rl_decode_block(&mut cursor, &mut y3, true) {
                        break;
                    }
                    self.current_block = 3;
                    if !self.rl_decode_block(&mut cursor, &mut y4, true) {
                        break;
                    }
                    self.current_block = 4;
                    self.emit_color_macroblock(&cr, &cb, &y1, &y2, &y3, &y4);
                }
            }
        }
        self.in_halfwords.clear();
    }

    /// RL-decodes, dequantizes, and runs 2D 8×8 IDCT on one block from `in_halfwords`.
    fn rl_decode_block(&self, cursor: &mut usize, dst: &mut [i16; 64], is_luma: bool) -> bool {
        let mut coeffs = [0i32; 64];
        let qt = if is_luma { &self.qt_y } else { &self.qt_uv };

        // Skip leading 0xFE00 EOB padding
        while *cursor < self.in_halfwords.len() && self.in_halfwords[*cursor] == 0xFE00 {
            *cursor += 1;
        }
        if *cursor >= self.in_halfwords.len() {
            return false;
        }

        let first = self.in_halfwords[*cursor];
        *cursor += 1;
        let q_scale = i32::from((first >> 10) & 0x3F);
        let dc_raw = sign_extend_10(first & 0x03FF);
        let mut val = dc_raw * i32::from(qt[0]);

        let mut k = 0usize;
        if q_scale == 0 {
            val = dc_raw * 2;
            coeffs[0] = val.clamp(-0x400, 0x3FF);
            while k < 63 && *cursor < self.in_halfwords.len() {
                let n = self.in_halfwords[*cursor];
                *cursor += 1;
                if n == 0xFE00 {
                    break;
                }
                let run = ((n >> 10) & 0x3F) as usize;
                k += run + 1;
                if k < 64 {
                    let v = (sign_extend_10(n & 0x03FF) * 2).clamp(-0x400, 0x3FF);
                    coeffs[k] = v;
                }
            }
        } else {
            coeffs[ZIGZAG[0]] = val.clamp(-0x400, 0x3FF);
            while k < 63 && *cursor < self.in_halfwords.len() {
                let n = self.in_halfwords[*cursor];
                *cursor += 1;
                if n == 0xFE00 {
                    break;
                }
                let run = ((n >> 10) & 0x3F) as usize;
                k += run + 1;
                if k < 64 {
                    let ac = sign_extend_10(n & 0x03FF);
                    let deq = (ac * i32::from(qt[k]) * q_scale + 4) >> 3;
                    coeffs[ZIGZAG[k]] = deq.clamp(-0x400, 0x3FF);
                }
            }
        }

        self.idct_8x8(&coeffs, dst);
        true
    }

    /// Separable 2D 8×8 IDCT using `scale_table` (PS1 Q1.15 fixed-point, `0x5A82 = 23170`,
    /// yielding exact `1/2^32` total two-pass scale clamped to `[-128, 127]`).
    fn idct_8x8(&self, src: &[i32; 64], dst: &mut [i16; 64]) {
        let mut temp = [0i64; 64];
        // Pass 1: 1D IDCT along columns -> `temp[y * 8 + x]`
        for x in 0..8 {
            for y in 0..8 {
                let mut sum = 0i64;
                for u in 0..8 {
                    sum += i64::from(src[u * 8 + x]) * i64::from(self.scale_table[u * 8 + y]);
                }
                temp[y * 8 + x] = (sum + 0x4000) >> 15;
            }
        }
        // Pass 2: 1D IDCT along rows -> `dst[y * 8 + x]`
        for y in 0..8 {
            for x in 0..8 {
                let mut sum = 0i64;
                for u in 0..8 {
                    sum += temp[y * 8 + u] * i64::from(self.scale_table[u * 8 + x]);
                }
                let px = ((sum + 0x1_0000) >> 17).clamp(-128, 127);
                dst[y * 8 + x] = px as i16;
            }
        }
    }

    fn emit_mono_block(&mut self, y_blk: &[i16; 64]) {
        let offset = if self.out_signed { 0i32 } else { 128i32 };
        if self.out_depth == 1 {
            // 8-bit monochrome: 64 bytes -> 16 u32 words
            for chunk in y_blk.chunks_exact(4) {
                let b0 = (i32::from(chunk[0]) + offset).clamp(0, 255) as u8;
                let b1 = (i32::from(chunk[1]) + offset).clamp(0, 255) as u8;
                let b2 = (i32::from(chunk[2]) + offset).clamp(0, 255) as u8;
                let b3 = (i32::from(chunk[3]) + offset).clamp(0, 255) as u8;
                self.out_fifo
                    .push_back(u32::from_le_bytes([b0, b1, b2, b3]));
            }
        } else {
            // 4-bit monochrome: 32 bytes -> 8 u32 words (PS1 rounds to nearest 4-bit nibble: `(v + 8) >> 4`)
            for chunk in y_blk.chunks_exact(8) {
                let mut w = 0u32;
                for (i, &v) in chunk.iter().enumerate() {
                    let q = (((i32::from(v) + offset + 8).clamp(0, 255)) >> 4) as u32;
                    w |= (q & 0xF) << (i * 4);
                }
                self.out_fifo.push_back(w);
            }
        }
    }

    fn emit_color_macroblock(
        &mut self,
        cr: &[i16; 64],
        cb: &[i16; 64],
        y1: &[i16; 64],
        y2: &[i16; 64],
        y3: &[i16; 64],
        y4: &[i16; 64],
    ) {
        let mut rgb = [[0u8; 3]; 256];
        let y_blocks = [y1, y2, y3, y4];
        let offsets = [(0usize, 0usize), (8, 0), (0, 8), (8, 8)];
        let bias = if self.out_signed { 0i32 } else { 128i32 };

        for (blk_idx, &(ox, oy)) in offsets.iter().enumerate() {
            let yb = y_blocks[blk_idx];
            for ly in 0..8 {
                for lx in 0..8 {
                    let gx = ox + lx;
                    let gy = oy + ly;
                    let c_idx = (gy / 2) * 8 + (gx / 2);
                    let r_val = i32::from(cr[c_idx]);
                    let b_val = i32::from(cb[c_idx]);
                    let y_val = i32::from(yb[ly * 8 + lx]);

                    // PS1 hardware YCbCr -> RGB integer matrix
                    let r = y_val + ((1435 * r_val) >> 10) + bias;
                    let g = y_val - ((352 * b_val + 731 * r_val) >> 10) + bias;
                    let b = y_val + ((1814 * b_val) >> 10) + bias;

                    let (min_c, max_c) = if self.out_signed {
                        (-128, 127)
                    } else {
                        (0, 255)
                    };
                    let dst = &mut rgb[gy * 16 + gx];
                    dst[0] = r.clamp(min_c, max_c) as u8;
                    dst[1] = g.clamp(min_c, max_c) as u8;
                    dst[2] = b.clamp(min_c, max_c) as u8;
                }
            }
        }

        if self.out_depth == 3 {
            // 15-bit RGB555: 256 pixels = 128 u32 words
            let bit15 = if self.out_set_bit15 { 0x8000u16 } else { 0u16 };
            for pair in rgb.chunks_exact(2) {
                let p0 = pack_rgb555(pair[0]) | bit15;
                let p1 = pack_rgb555(pair[1]) | bit15;
                self.out_fifo
                    .push_back(u32::from(p0) | (u32::from(p1) << 16));
            }
        } else {
            // 24-bit RGB888: 768 bytes = 192 u32 words
            let mut flat = [0u8; 768];
            for (i, px) in rgb.iter().enumerate() {
                flat[i * 3] = px[0];
                flat[i * 3 + 1] = px[1];
                flat[i * 3 + 2] = px[2];
            }
            for chunk in flat.chunks_exact(4) {
                self.out_fifo
                    .push_back(u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
            }
        }
    }
}

#[inline]
const fn sign_extend_10(v: u16) -> i32 {
    let raw = (v & 0x03FF) as i32;
    if (raw & 0x0200) != 0 {
        raw - 0x0400
    } else {
        raw
    }
}

#[inline]
const fn pack_rgb555(px: [u8; 3]) -> u16 {
    let r = (px[0] >> 3) as u16;
    let g = (px[1] >> 3) as u16;
    let b = (px[2] >> 3) as u16;
    r | (g << 5) | (b << 10)
}

/// Standard PS1 cosine IDCT scale table (Q1.15 fixed-point, `0x5A82 = 23170`) for clean defaults.
fn default_scale_table() -> Vec<i16> {
    let mut table = vec![0i16; 64];
    let pi = core::f64::consts::PI;
    for u in 0..8 {
        let cu = if u == 0 { 1.0 / 2.0f64.sqrt() } else { 1.0 };
        for x in 0..8 {
            let val = cu * ((2.0 * (x as f64) + 1.0) * (u as f64) * pi / 16.0).cos();
            table[u * 8 + x] = (val * 32768.0).round().clamp(-32768.0, 32767.0) as i16;
        }
    }
    table
}
