// SPDX-License-Identifier: MIT
//! Clean-room SNES DSP-2 bitmap coprocessor HLE + optional BYO uPD77C25 LLE.
//!
//! Implements all documented byte-oriented DSP-2 commands:
//! - `0x01`: Convert 4bpp chunky bitmap (32 B) -> SNES 4bpp bitplanes (32 B)
//! - `0x03`: Set Transparent Color nibble (`0..=15`)
//! - `0x05`: Dynamic Transparency Overlay (keyed foreground over background)
//! - `0x06`: Horizontal Reverse Bitmap (byte-order & nibble swap)
//! - `0x09`: Unsigned 16×16 -> 32-bit Multiply
//! - `0x0D`: Horizontal 4bpp Bitmap Scaling
//! - `0x0F`: Sync / Test / Reset command

use crate::upd77c25::{FirmwareError, Upd77c25};
use alloc::boxed::Box;
use alloc::vec::Vec;
use serde::{Deserialize, Serialize};
use wasmulator_core_api::RegisterEntry;

/// Internal protocol state for DSP-2 byte-oriented HLE.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
enum Dsp2Phase {
    #[default]
    WaitingCommand,
    ReadingHeader,
    ReadingInputs,
    WritingOutputs,
}

/// Clean-room SNES DSP-2 coprocessor.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Dsp2 {
    phase: Dsp2Phase,
    command: u8,
    transparent_color: u8,
    header_bytes_needed: u8,
    header_buf: [u8; 2],
    header_len: u8,
    in_expected: usize,
    in_buf: Vec<u8>,
    out_buf: Vec<u8>,
    out_pos: usize,
    /// Optional Bring-Your-Own NEC uPD77C25 LLE core.
    lle: Option<Box<Upd77c25>>,
}

impl Default for Dsp2 {
    fn default() -> Self {
        Self::new()
    }
}

impl Dsp2 {
    /// Creates a new DSP-2 coprocessor in clean-room HLE mode.
    pub fn new() -> Self {
        Self {
            phase: Dsp2Phase::WaitingCommand,
            command: 0,
            transparent_color: 0,
            header_bytes_needed: 0,
            header_buf: [0; 2],
            header_len: 0,
            in_expected: 0,
            in_buf: Vec::new(),
            out_buf: Vec::new(),
            out_pos: 0,
            lle: None,
        }
    }

    /// Resets DSP-2 state (and attached LLE core if present).
    pub fn reset(&mut self) {
        self.phase = Dsp2Phase::WaitingCommand;
        self.command = 0;
        self.transparent_color = 0;
        self.header_bytes_needed = 0;
        self.header_buf = [0; 2];
        self.header_len = 0;
        self.in_expected = 0;
        self.in_buf.clear();
        self.out_buf.clear();
        self.out_pos = 0;
        if let Some(lle) = &mut self.lle {
            lle.reset();
        }
    }

    /// Attaches a user-supplied 8 KiB uPD77C25 firmware blob for LLE execution.
    pub fn attach_firmware(&mut self, rom: &[u8]) -> Result<(), FirmwareError> {
        let cpu = Upd77c25::from_firmware_bytes(rom)?;
        self.lle = Some(Box::new(cpu));
        Ok(())
    }

    /// Detaches any BYO firmware and reverts to clean-room HLE mode.
    pub fn detach_firmware(&mut self) {
        self.lle = None;
    }

    /// Returns `true` when BYO LLE mode is active.
    #[inline]
    pub const fn is_lle_active(&self) -> bool {
        self.lle.is_some()
    }

    /// Steps the attached LLE DSP (no-op in HLE mode).
    #[inline]
    pub fn step(&mut self, cycles: u32) {
        if let Some(lle) = &mut self.lle {
            lle.step(cycles);
        }
    }

    /// Reads the DSP-2 Status Register (`SR` high byte).
    pub fn read_sr(&self) -> u8 {
        if let Some(lle) = &self.lle {
            return lle.read_sr();
        }
        // RQM (bit 7) + DRC (bit 2, 8-bit mode).
        0x84
    }

    /// Reads a byte from the Host Data Register (`DR`).
    pub fn read_dr(&mut self) -> u8 {
        if let Some(lle) = &mut self.lle {
            return lle.read_dr();
        }
        if self.phase != Dsp2Phase::WritingOutputs || self.out_pos >= self.out_buf.len() {
            return 0x00;
        }
        let byte = self.out_buf[self.out_pos];
        self.out_pos += 1;
        if self.out_pos >= self.out_buf.len() {
            self.out_buf.clear();
            self.out_pos = 0;
            self.phase = Dsp2Phase::WaitingCommand;
        }
        byte
    }

    /// Writes a byte to the Host Data Register (`DR`).
    pub fn write_dr(&mut self, value: u8) {
        if let Some(lle) = &mut self.lle {
            lle.write_dr(value);
            return;
        }
        match self.phase {
            Dsp2Phase::WaitingCommand => self.begin_command(value),
            Dsp2Phase::ReadingHeader => {
                self.header_buf[self.header_len as usize] = value;
                self.header_len += 1;
                if self.header_len >= self.header_bytes_needed {
                    self.finalize_header();
                }
            }
            Dsp2Phase::ReadingInputs => {
                self.in_buf.push(value);
                if self.in_buf.len() >= self.in_expected {
                    self.execute_command();
                }
            }
            Dsp2Phase::WritingOutputs => {
                // Host interrupted output stream with a fresh command.
                self.begin_command(value);
            }
        }
    }

    fn begin_command(&mut self, cmd: u8) {
        self.command = cmd;
        self.header_len = 0;
        self.in_buf.clear();
        self.out_buf.clear();
        self.out_pos = 0;

        match cmd {
            // 0x01: Bitmap (32 bytes) -> SNES 4bpp bitplanes (32 bytes)
            0x01 => {
                self.in_expected = 32;
                self.phase = Dsp2Phase::ReadingInputs;
            }
            // 0x03: Set transparent color (1 byte)
            0x03 => {
                self.in_expected = 1;
                self.phase = Dsp2Phase::ReadingInputs;
            }
            // 0x05: Dynamic transparency overlay (1-byte len + 2*len bytes)
            0x05 => {
                self.header_bytes_needed = 1;
                self.phase = Dsp2Phase::ReadingHeader;
            }
            // 0x06: Reverse bitmap (1-byte len + len bytes)
            0x06 => {
                self.header_bytes_needed = 1;
                self.phase = Dsp2Phase::ReadingHeader;
            }
            // 0x09: Multiply 16x16 -> 32 (4 bytes in, 4 bytes out)
            0x09 => {
                self.in_expected = 4;
                self.phase = Dsp2Phase::ReadingInputs;
            }
            // 0x0D: Horizontal scale (in_len, out_len, in_len bytes -> out_len bytes)
            0x0D => {
                self.header_bytes_needed = 2;
                self.phase = Dsp2Phase::ReadingHeader;
            }
            // 0x0F: Sync / status test (0 bytes in, returns immediately to ready)
            0x0F => {
                self.phase = Dsp2Phase::WaitingCommand;
            }
            _ => {
                self.phase = Dsp2Phase::WaitingCommand;
            }
        }
    }

    fn finalize_header(&mut self) {
        match self.command {
            0x05 => {
                let len = self.header_buf[0] as usize;
                self.in_expected = len * 2;
            }
            0x06 => {
                let len = self.header_buf[0] as usize;
                self.in_expected = len;
            }
            0x0D => {
                let in_len = self.header_buf[0] as usize;
                self.in_expected = in_len;
            }
            _ => {
                self.in_expected = 0;
            }
        }
        if self.in_expected == 0 {
            self.execute_command();
        } else {
            self.phase = Dsp2Phase::ReadingInputs;
        }
    }

    fn execute_command(&mut self) {
        self.out_buf.clear();
        self.out_pos = 0;

        match self.command {
            0x01 => {
                // Convert 8x8 packed 4bpp tile (high nibble = left pixel) into SNES 4bpp planar tile.
                self.out_buf.resize(32, 0);
                for row in 0..8usize {
                    let mut p0 = 0u8;
                    let mut p1 = 0u8;
                    let mut p2 = 0u8;
                    let mut p3 = 0u8;
                    for col_pair in 0..4usize {
                        let byte = self.in_buf[row * 4 + col_pair];
                        let hi = (byte >> 4) & 0x0F;
                        let lo = byte & 0x0F;
                        let shift_l = 7 - (col_pair * 2);
                        let shift_r = shift_l - 1;
                        p0 |= ((hi & 1) << shift_l) | ((lo & 1) << shift_r);
                        p1 |= (((hi >> 1) & 1) << shift_l) | (((lo >> 1) & 1) << shift_r);
                        p2 |= (((hi >> 2) & 1) << shift_l) | (((lo >> 2) & 1) << shift_r);
                        p3 |= (((hi >> 3) & 1) << shift_l) | (((lo >> 3) & 1) << shift_r);
                    }
                    self.out_buf[row * 2] = p0;
                    self.out_buf[row * 2 + 1] = p1;
                    self.out_buf[16 + row * 2] = p2;
                    self.out_buf[16 + row * 2 + 1] = p3;
                }
            }
            0x03 => {
                self.transparent_color = self.in_buf[0] & 0x0F;
            }
            0x05 => {
                // Dynamic transparency overlay: fg (`in_buf[0..len]`) over bg (`in_buf[len..2*len]`).
                let len = self.header_buf[0] as usize;
                let key = self.transparent_color & 0x0F;
                self.out_buf.reserve(len);
                for i in 0..len {
                    let fg = self.in_buf[i];
                    let bg = self.in_buf[len + i];
                    let fg_hi = fg >> 4;
                    let fg_lo = fg & 0x0F;
                    let out_hi = if fg_hi == key { bg >> 4 } else { fg_hi };
                    let out_lo = if fg_lo == key { bg & 0x0F } else { fg_lo };
                    self.out_buf.push((out_hi << 4) | out_lo);
                }
            }
            0x06 => {
                // Horizontal mirror: reverse byte order and swap nibbles within each byte.
                let len = self.header_buf[0] as usize;
                self.out_buf.reserve(len);
                for i in (0..len).rev() {
                    let b = self.in_buf[i];
                    self.out_buf.push(((b & 0x0F) << 4) | (b >> 4));
                }
            }
            0x09 => {
                let a = u16::from_le_bytes([self.in_buf[0], self.in_buf[1]]) as u32;
                let b = u16::from_le_bytes([self.in_buf[2], self.in_buf[3]]) as u32;
                let prod = a.wrapping_mul(b);
                self.out_buf.extend_from_slice(&prod.to_le_bytes());
            }
            0x0D => {
                // Horizontal nearest-neighbor scaling of packed 4bpp scanline.
                let in_len = self.header_buf[0] as usize;
                let out_len = self.header_buf[1] as usize;
                self.out_buf.resize(out_len, 0);
                if in_len > 0 && out_len > 0 {
                    let in_pixels = in_len * 2;
                    let out_pixels = out_len * 2;
                    for op in 0..out_pixels {
                        let ip = (op * in_pixels) / out_pixels;
                        let src_byte = self.in_buf[ip >> 1];
                        let pixel = if (ip & 1) == 0 {
                            src_byte >> 4
                        } else {
                            src_byte & 0x0F
                        };
                        if (op & 1) == 0 {
                            self.out_buf[op >> 1] |= pixel << 4;
                        } else {
                            self.out_buf[op >> 1] |= pixel;
                        }
                    }
                }
            }
            _ => {}
        }

        self.in_buf.clear();
        self.phase = if self.out_buf.is_empty() {
            Dsp2Phase::WaitingCommand
        } else {
            Dsp2Phase::WritingOutputs
        };
    }

    /// Utility converting SNES 4bpp planar tile (32 B) back to packed 4bpp bitmap (32 B).
    pub fn bitplane_to_bitmap(planar: &[u8; 32]) -> [u8; 32] {
        let mut out = [0u8; 32];
        for row in 0..8usize {
            let p0 = planar[row * 2];
            let p1 = planar[row * 2 + 1];
            let p2 = planar[16 + row * 2];
            let p3 = planar[16 + row * 2 + 1];
            for col_pair in 0..4usize {
                let sl = 7 - (col_pair * 2);
                let sr = sl - 1;
                let hi = ((p0 >> sl) & 1)
                    | (((p1 >> sl) & 1) << 1)
                    | (((p2 >> sl) & 1) << 2)
                    | (((p3 >> sl) & 1) << 3);
                let lo = ((p0 >> sr) & 1)
                    | (((p1 >> sr) & 1) << 1)
                    | (((p2 >> sr) & 1) << 2)
                    | (((p3 >> sr) & 1) << 3);
                out[row * 4 + col_pair] = (hi << 4) | lo;
            }
        }
        out
    }

    /// Produces a structured register snapshot for debug inspection.
    pub fn debug_registers(&self) -> Vec<RegisterEntry> {
        if let Some(lle) = &self.lle {
            return lle.debug_registers();
        }
        alloc::vec![
            RegisterEntry::new("CMD", self.command as u32, 8),
            RegisterEntry::new("SR", self.read_sr() as u32, 8),
            RegisterEntry::new("TRANS", self.transparent_color as u32, 4),
            RegisterEntry::new("INLEN", self.in_buf.len() as u32, 16),
            RegisterEntry::new("OUTREM", (self.out_buf.len() - self.out_pos) as u32, 16),
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_dsp2_bitmap_to_bitplane_roundtrip() {
        let mut dsp = Dsp2::new();
        let mut chunky = [0u8; 32];
        for (i, b) in chunky.iter_mut().enumerate() {
            *b = (((i * 3) & 0x0F) as u8) << 4 | (((i * 5 + 1) & 0x0F) as u8);
        }

        dsp.write_dr(0x01);
        for &b in &chunky {
            dsp.write_dr(b);
        }
        let mut planar = [0u8; 32];
        for b in &mut planar {
            *b = dsp.read_dr();
        }
        assert_eq!(Dsp2::bitplane_to_bitmap(&planar), chunky);
    }

    #[test]
    fn test_dsp2_transparency_reverse_multiply_scale_and_op0f() {
        let mut dsp = Dsp2::new();

        // Set transparent color = 0x5
        dsp.write_dr(0x03);
        dsp.write_dr(0x05);

        // Dynamic transparency overlay (0x05): len=2, fg=[0x5A, 0xB5], bg=[0x12, 0x34]
        // Expected: [0x1A, 0xB4]
        dsp.write_dr(0x05);
        dsp.write_dr(2);
        dsp.write_dr(0x5A);
        dsp.write_dr(0xB5);
        dsp.write_dr(0x12);
        dsp.write_dr(0x34);
        assert_eq!(dsp.read_dr(), 0x1A);
        assert_eq!(dsp.read_dr(), 0xB4);

        // Reverse bitmap (0x06): [0x12, 0x34, 0x56] -> [0x65, 0x43, 0x21]
        dsp.write_dr(0x06);
        dsp.write_dr(3);
        dsp.write_dr(0x12);
        dsp.write_dr(0x34);
        dsp.write_dr(0x56);
        assert_eq!(
            [dsp.read_dr(), dsp.read_dr(), dsp.read_dr()],
            [0x65, 0x43, 0x21]
        );

        // Multiply (0x09): 0x1234 * 0x0100 = 0x0012_3400
        dsp.write_dr(0x09);
        for &b in &[0x34, 0x12, 0x00, 0x01] {
            dsp.write_dr(b);
        }
        let prod = u32::from_le_bytes([dsp.read_dr(), dsp.read_dr(), dsp.read_dr(), dsp.read_dr()]);
        assert_eq!(prod, 0x1234 * 0x0100);

        // Scale (0x0D): 2 bytes (4 pixels: A,B,C,D) -> 4 bytes (8 pixels: A,A,B,B,C,C,D,D)
        dsp.write_dr(0x0D);
        dsp.write_dr(2);
        dsp.write_dr(4);
        dsp.write_dr(0xAB);
        dsp.write_dr(0xCD);
        assert_eq!(
            [dsp.read_dr(), dsp.read_dr(), dsp.read_dr(), dsp.read_dr()],
            [0xAA, 0xBB, 0xCC, 0xDD]
        );

        // Op0F sync
        dsp.write_dr(0x0F);
        assert_eq!(dsp.read_sr(), 0x84);
    }

    #[test]
    fn test_dsp2_serde_roundtrip() {
        let mut dsp = Dsp2::new();
        dsp.write_dr(0x03);
        dsp.write_dr(0x0C);
        let bytes = postcard::to_allocvec(&dsp).unwrap();
        let restored: Dsp2 = postcard::from_bytes(&bytes).unwrap();
        assert_eq!(dsp, restored);
    }
}
