// SPDX-License-Identifier: MIT
//! Clean-room SNES OBC1 sprite OAM helper ASIC.
//!
//! Maps 8 KiB SRAM at `$6000..=$7FFF` with hardware OAM index & 2-bit high-OAM packing
//! registers overlaid at `$7FF0..=$7FF7`, supporting both hardware OAM base pages
//! (`$1C00` when `$7FF5` bit 0 == 0, `$1800` when `$7FF5` bit 0 == 1).

use crate::serde_arrays;
use alloc::vec;
use alloc::vec::Vec;
use serde::{Deserialize, Serialize};
use wasmulator_core_api::RegisterEntry;

/// OBC1 on-chip SRAM size (8 KiB mapped at `$6000..=$7FFF`).
pub const OBC1_SRAM_SIZE: usize = 8192;

/// Clean-room SNES OBC1 coprocessor.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Obc1 {
    /// 8 KiB SRAM (`$6000..=$7FFF`).
    #[serde(with = "serde_arrays")]
    sram: [u8; OBC1_SRAM_SIZE],
}

impl Default for Obc1 {
    fn default() -> Self {
        Self::new()
    }
}

impl Obc1 {
    /// Creates a new OBC1 chip with zeroed 8 KiB SRAM.
    pub fn new() -> Self {
        Self {
            sram: [0; OBC1_SRAM_SIZE],
        }
    }

    /// Resets OBC1 control registers (preserving battery-backed SRAM except control latches).
    pub fn reset(&mut self) {
        self.sram[0x1FF5] = 0;
        self.sram[0x1FF6] = 0;
        self.sram[0x1FF7] = 0;
    }

    /// Returns read-only access to the 8 KiB SRAM (`$6000..=$7FFF`).
    #[inline]
    pub const fn sram(&self) -> &[u8; OBC1_SRAM_SIZE] {
        &self.sram
    }

    /// Returns mutable access to the 8 KiB SRAM.
    #[inline]
    pub fn sram_mut(&mut self) -> &mut [u8; OBC1_SRAM_SIZE] {
        &mut self.sram
    }

    /// Computes active OAM table base offset inside SRAM (`0x1800` or `0x1C00`).
    #[inline]
    pub const fn oam_base(&self) -> usize {
        if (self.sram[0x1FF5] & 0x01) != 0 {
            0x1800
        } else {
            0x1C00
        }
    }

    /// Returns active OAM sprite index (`0..=127`).
    #[inline]
    pub const fn oam_index(&self) -> usize {
        (self.sram[0x1FF6] & 0x7F) as usize
    }

    /// Reads a byte from OBC1 address space (`$6000..=$7FFF`).
    pub fn read(&self, addr: u16) -> u8 {
        match addr {
            0x7FF0..=0x7FF3 => {
                let base = self.oam_base();
                let idx = self.oam_index();
                self.sram[base + idx * 4 + (addr - 0x7FF0) as usize]
            }
            0x7FF4 => {
                let base = self.oam_base();
                let idx = self.oam_index();
                let hi_byte = self.sram[base + 0x200 + (idx >> 2)];
                let shift = (idx & 3) * 2;
                (hi_byte >> shift) & 0x03
            }
            0x6000..=0x7FFF => self.sram[(addr - 0x6000) as usize],
            _ => 0x00,
        }
    }

    /// Writes a byte to OBC1 address space (`$6000..=$7FFF`).
    pub fn write(&mut self, addr: u16, value: u8) {
        match addr {
            0x7FF0..=0x7FF3 => {
                let base = self.oam_base();
                let idx = self.oam_index();
                let field = (addr - 0x7FF0) as usize;
                self.sram[base + idx * 4 + field] = value;
                self.sram[(addr - 0x6000) as usize] = value;
            }
            0x7FF4 => {
                let base = self.oam_base();
                let idx = self.oam_index();
                let hi_addr = base + 0x200 + (idx >> 2);
                let shift = (idx & 3) * 2;
                let mask = !(0x03u8 << shift);
                self.sram[hi_addr] = (self.sram[hi_addr] & mask) | ((value & 0x03) << shift);
                self.sram[0x1FF4] = value;
            }
            0x7FF5 => {
                self.sram[0x1FF5] = value;
            }
            0x7FF6 => {
                self.sram[0x1FF6] = value & 0x7F;
            }
            0x6000..=0x7FFF => {
                self.sram[(addr - 0x6000) as usize] = value;
            }
            _ => {}
        }
    }

    /// Produces a structured register snapshot for debug inspection.
    pub fn debug_registers(&self) -> Vec<RegisterEntry> {
        vec![
            RegisterEntry::new("BASE", self.oam_base() as u32, 16),
            RegisterEntry::new("IDX", self.oam_index() as u32, 7),
            RegisterEntry::new("OAM_X", self.read(0x7FF0) as u32, 8),
            RegisterEntry::new("OAM_Y", self.read(0x7FF1) as u32, 8),
            RegisterEntry::new("OAM_TILE", self.read(0x7FF2) as u32, 8),
            RegisterEntry::new("OAM_ATTR", self.read(0x7FF3) as u32, 8),
            RegisterEntry::new("OAM_HI", self.read(0x7FF4) as u32, 2),
            RegisterEntry::new("CTRL", self.sram[0x1FF5] as u32, 8),
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_obc1_oam_packing_both_base_pages() {
        let mut obc = Obc1::new();

        // Page 0: $7FF5 bit 0 == 0 -> base 0x1C00 ($7C00 low OAM, $7E00 high OAM)
        obc.write(0x7FF5, 0x00);
        assert_eq!(obc.oam_base(), 0x1C00);

        // Write 4 consecutive sprites (indices 4..=7 -> high OAM byte 1 at 0x1E01)
        let sprites = [
            (4u8, 0x10u8, 0x20u8, 0x30u8, 0x40u8, 0b01u8),
            (5, 0x11, 0x21, 0x31, 0x41, 0b10),
            (6, 0x12, 0x22, 0x32, 0x42, 0b11),
            (7, 0x13, 0x23, 0x33, 0x43, 0b00),
        ];
        for &(idx, x, y, tile, attr, hi) in &sprites {
            obc.write(0x7FF6, idx);
            obc.write(0x7FF0, x);
            obc.write(0x7FF1, y);
            obc.write(0x7FF2, tile);
            obc.write(0x7FF3, attr);
            obc.write(0x7FF4, hi);
        }

        // Verify low OAM in SRAM directly at 0x1C00 + 4*4 .. 0x1C00 + 8*4
        assert_eq!(&obc.sram()[0x1C10..0x1C14], &[0x10, 0x20, 0x30, 0x40]);
        assert_eq!(&obc.sram()[0x1C1C..0x1C20], &[0x13, 0x23, 0x33, 0x43]);
        // High OAM byte 1: (0b00 << 6) | (0b11 << 4) | (0b10 << 2) | 0b01 = 0x39
        assert_eq!(obc.sram()[0x1E01], 0x39);

        // Read back sprite 6 via $7FF0..$7FF4
        obc.write(0x7FF6, 6);
        assert_eq!(obc.read(0x7FF0), 0x12);
        assert_eq!(obc.read(0x7FF1), 0x22);
        assert_eq!(obc.read(0x7FF2), 0x32);
        assert_eq!(obc.read(0x7FF3), 0x42);
        assert_eq!(obc.read(0x7FF4), 0b11);

        // Switch to Page 1: $7FF5 bit 0 == 1 -> base 0x1800 ($7800 low OAM, $7A00 high OAM)
        obc.write(0x7FF5, 0x01);
        assert_eq!(obc.oam_base(), 0x1800);
        obc.write(0x7FF6, 127); // max sprite index
        obc.write(0x7FF0, 0xAA);
        obc.write(0x7FF1, 0xBB);
        obc.write(0x7FF2, 0xCC);
        obc.write(0x7FF3, 0xDD);
        obc.write(0x7FF4, 0b10);

        assert_eq!(
            &obc.sram()[0x1800 + 127 * 4..0x1800 + 128 * 4],
            &[0xAA, 0xBB, 0xCC, 0xDD]
        );
        assert_eq!(obc.sram()[0x1A00 + 31], 0b10 << 6);
        assert_eq!(obc.read(0x7FF4), 0b10);
    }

    #[test]
    fn test_obc1_serde_roundtrip() {
        let mut obc = Obc1::new();
        obc.write(0x7FF5, 1);
        obc.write(0x7FF6, 12);
        obc.write(0x7FF0, 0x77);
        obc.write(0x7FF4, 0x03);
        let bytes = postcard::to_allocvec(&obc).unwrap();
        let restored: Obc1 = postcard::from_bytes(&bytes).unwrap();
        assert_eq!(obc, restored);
    }
}
