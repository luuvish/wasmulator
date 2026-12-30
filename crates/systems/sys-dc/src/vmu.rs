// SPDX-License-Identifier: MIT
//! Clean-room Sega Dreamcast Visual Memory Unit (VMU):
//! - `128 KiB` (`256 × 512 B` blocks) persistent flash storage formatted with a standard
//!   clean-room 256-block Dreamcast VMU FAT filesystem on first boot (zero copyrighted icons).
//! - Live `48 × 32` monochrome LCD (`192` bytes = 6 bytes/row × 32 rows) updated dynamically
//!   via Maple `MAPLE_FUNC_LCD` `BLOCK_WRITE` and presented on **`display_id = 1`** via
//!   [`wasmulator_core_api::VideoSink`].

use serde::{Deserialize, Serialize};
use wasmulator_core_api::{InterlaceField, PixelFormat, VideoSink};

use crate::profile::{DC_VMU_BYTES, DC_VMU_LCD_HEIGHT, DC_VMU_LCD_WIDTH};

/// VMU flash block size in bytes (`512` B).
pub const VMU_BLOCK_SIZE: usize = 512;
/// Number of 512-byte blocks in a `128 KiB` Dreamcast VMU (`256`).
pub const VMU_BLOCK_COUNT: usize = DC_VMU_BYTES / VMU_BLOCK_SIZE;
/// VMU Root block index (`255`).
pub const VMU_ROOT_BLOCK: usize = 255;
/// VMU File Allocation Table (FAT) block index (`254`).
pub const VMU_FAT_BLOCK: usize = 254;
/// VMU Directory start block index (`253`, descending through `241` = 13 blocks).
pub const VMU_DIR_BLOCK: usize = 253;
/// Number of directory blocks (`13`).
pub const VMU_DIR_SIZE: usize = 13;
/// Number of user-allocatable data blocks (`200`).
pub const VMU_USER_BLOCKS: u16 = 200;

/// Exact VMU monochrome LCD bitmap size in bytes (`48 × 32 / 8 = 192` bytes).
pub const VMU_LCD_BYTES: usize = (DC_VMU_LCD_WIDTH as usize * DC_VMU_LCD_HEIGHT as usize) / 8;

/// High-contrast reflective LCD palette colors (classic green-tinted monochrome VMU LCD).
pub const VMU_LCD_BG_RGBA: [u8; 4] = [0xA8, 0xBE, 0x9C, 0xFF];
pub const VMU_LCD_FG_RGBA: [u8; 4] = [0x1A, 0x28, 0x1A, 0xFF];

/// Formats a `128 KiB` VMU flash buffer with a clean-room standard 256-block Dreamcast VMU FAT
/// filesystem (Root block 255, FAT block 254, 13-block Directory 253..=241, 200 free user blocks).
pub fn format_vmu_filesystem(flash: &mut [u8]) {
    if flash.len() < DC_VMU_BYTES {
        return;
    }
    flash[..DC_VMU_BYTES].fill(0);

    // Block 255: Root Block (0x1FE00..0x1FFFF)
    let root = &mut flash[VMU_ROOT_BLOCK * VMU_BLOCK_SIZE..(VMU_ROOT_BLOCK + 1) * VMU_BLOCK_SIZE];
    // Bytes 0x00..0x10: Format signature (16 bytes of 0x55)
    root[0x00..0x10].fill(0x55);
    // Byte 0x10: custom color flag (0 = default), 0x11..0x14: BGRA tint
    root[0x10] = 0x01;
    root[0x11] = 0x80; // B
    root[0x12] = 0xC0; // G
    root[0x13] = 0x60; // R
    root[0x14] = 0xFF; // A
    // Bytes 0x30..0x38: BCD timestamp (2000-01-01 00:00:00 Sat)
    root[0x30..0x38].copy_from_slice(&[0x20, 0x00, 0x01, 0x01, 0x00, 0x00, 0x00, 0x06]);
    // 0x44: Total blocks (255 = max block index)
    root[0x44..0x46].copy_from_slice(&255u16.to_le_bytes());
    // 0x46: FAT location (block 254)
    root[0x46..0x48].copy_from_slice(&(VMU_FAT_BLOCK as u16).to_le_bytes());
    // 0x48: FAT size (1 block)
    root[0x48..0x4A].copy_from_slice(&1u16.to_le_bytes());
    // 0x4A: Directory location (block 253)
    root[0x4A..0x4C].copy_from_slice(&(VMU_DIR_BLOCK as u16).to_le_bytes());
    // 0x4C: Directory size (13 blocks)
    root[0x4C..0x4E].copy_from_slice(&(VMU_DIR_SIZE as u16).to_le_bytes());
    // 0x4E: Icon shape (0)
    root[0x4E..0x50].copy_from_slice(&0u16.to_le_bytes());
    // 0x50: User blocks (200)
    root[0x50..0x52].copy_from_slice(&VMU_USER_BLOCKS.to_le_bytes());

    // Block 254: FAT Block (256 × u16 LE entries)
    let fat = &mut flash[VMU_FAT_BLOCK * VMU_BLOCK_SIZE..(VMU_FAT_BLOCK + 1) * VMU_BLOCK_SIZE];
    // Blocks 0..200: 0xFFFC = unallocated user block
    for b in 0..200usize {
        fat[b * 2..b * 2 + 2].copy_from_slice(&0xFFFCu16.to_le_bytes());
    }
    // Blocks 200..241: reserved / end-of-file marker 0xFFFA
    for b in 200..241usize {
        fat[b * 2..b * 2 + 2].copy_from_slice(&0xFFFAu16.to_le_bytes());
    }
    // Directory chain: 253 -> 252 -> ... -> 241 (0xFFFA terminates at 241)
    fat[241 * 2..241 * 2 + 2].copy_from_slice(&0xFFFAu16.to_le_bytes());
    for b in 242..=253usize {
        let next = (b - 1) as u16;
        fat[b * 2..b * 2 + 2].copy_from_slice(&next.to_le_bytes());
    }
    // Blocks 254 (FAT) & 255 (Root): 0xFFFA allocated single-block
    fat[254 * 2..254 * 2 + 2].copy_from_slice(&0xFFFAu16.to_le_bytes());
    fat[255 * 2..255 * 2 + 2].copy_from_slice(&0xFFFAu16.to_le_bytes());
}

/// Checks whether a `128 KiB` VMU flash buffer already carries the standard `0x55` root signature.
#[inline]
pub fn is_vmu_formatted(flash: &[u8]) -> bool {
    if flash.len() < DC_VMU_BYTES {
        return false;
    }
    let root_start = VMU_ROOT_BLOCK * VMU_BLOCK_SIZE;
    flash[root_start..root_start + 16]
        .iter()
        .all(|&b| b == 0x55)
}

/// Builds a clean-room procedural `48 × 32` monochrome boot icon bitmap for a freshly powered VMU.
pub fn build_default_vmu_lcd_bitmap() -> [u8; VMU_LCD_BYTES] {
    let mut lcd = [0u8; VMU_LCD_BYTES];
    let mut set_px = |x: usize, y: usize| {
        if x < DC_VMU_LCD_WIDTH as usize && y < DC_VMU_LCD_HEIGHT as usize {
            let idx = y * 6 + (x >> 3);
            lcd[idx] |= 0x80u8 >> (x & 7);
        }
    };

    // Crisp outer frame
    for x in 1..47 {
        set_px(x, 1);
        set_px(x, 30);
    }
    for y in 1..31 {
        set_px(1, y);
        set_px(46, y);
    }

    // Minimal clean-room "DC" + "VMU" 5×7 glyph emblem centered inside the 48×32 screen
    const GLYPH_D: [u8; 7] = [0x1E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x1E];
    const GLYPH_C: [u8; 7] = [0x0E, 0x11, 0x10, 0x10, 0x10, 0x11, 0x0E];
    const GLYPH_V: [u8; 7] = [0x11, 0x11, 0x11, 0x11, 0x11, 0x0A, 0x04];
    const GLYPH_M: [u8; 7] = [0x11, 0x1B, 0x15, 0x15, 0x11, 0x11, 0x11];
    const GLYPH_U: [u8; 7] = [0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E];

    let glyphs: [(&[u8; 7], usize, usize); 5] = [
        (&GLYPH_D, 17, 6),
        (&GLYPH_C, 25, 6),
        (&GLYPH_V, 13, 18),
        (&GLYPH_M, 21, 18),
        (&GLYPH_U, 29, 18),
    ];
    for (rows, ox, oy) in glyphs {
        for (ry, &bits) in rows.iter().enumerate() {
            for rx in 0..5 {
                if (bits & (0x10 >> rx)) != 0 {
                    set_px(ox + rx, oy + ry);
                }
            }
        }
    }
    lcd
}

/// Complete Dreamcast Visual Memory Unit state (`128 KiB` flash + `48 × 32` monochrome LCD).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct VmuUnit {
    /// `128 KiB` persistent flash filesystem (`256 × 512 B` blocks).
    pub flash: Vec<u8>,
    /// Live `48 × 32` monochrome LCD pixel buffer (`192` bytes, 6 bytes/row, MSB-first).
    pub lcd: Vec<u8>,
    /// Set whenever a flash block is written by the guest (triggers OPFS / BlockStorage flush).
    pub dirty: bool,
    /// Monotonic counter incremented every time guest software writes a new LCD frame.
    pub lcd_write_count: u64,
}

impl Default for VmuUnit {
    fn default() -> Self {
        Self::new()
    }
}

impl VmuUnit {
    /// Creates a newly formatted `128 KiB` VMU with a valid 256-block filesystem and boot LCD.
    pub fn new() -> Self {
        let mut flash = vec![0u8; DC_VMU_BYTES];
        format_vmu_filesystem(&mut flash);
        Self {
            flash,
            lcd: build_default_vmu_lcd_bitmap().to_vec(),
            dirty: false,
            lcd_write_count: 0,
        }
    }

    /// Resets volatile LCD to the clean-room boot bitmap while preserving formatted flash.
    pub fn reset_lcd(&mut self) {
        self.lcd = build_default_vmu_lcd_bitmap().to_vec();
        self.lcd_write_count = 0;
    }

    /// Ensures exact `128 KiB` flash and `192 B` LCD lengths after deserialization.
    pub fn post_load_restore(&mut self) {
        if self.flash.len() != DC_VMU_BYTES {
            self.flash.resize(DC_VMU_BYTES, 0);
            if !is_vmu_formatted(&self.flash) {
                format_vmu_filesystem(&mut self.flash);
            }
        }
        if self.lcd.len() != VMU_LCD_BYTES {
            self.lcd = build_default_vmu_lcd_bitmap().to_vec();
        }
    }

    /// Loads raw VMU flash bytes from persistent storage, formatting if empty/uninitialized.
    pub fn load_flash_bytes(&mut self, bytes: &[u8]) {
        self.flash.fill(0);
        let copy_len = bytes.len().min(DC_VMU_BYTES);
        self.flash[..copy_len].copy_from_slice(&bytes[..copy_len]);
        if copy_len == 0
            || (!is_vmu_formatted(&self.flash) && self.flash.iter().all(|&b| b == 0))
        {
            format_vmu_filesystem(&mut self.flash);
        }
        self.dirty = false;
    }

    /// Reads one `512`-byte flash block (`block_idx` in `0..256`).
    pub fn read_block(&self, block_idx: u16, out: &mut [u8; VMU_BLOCK_SIZE]) {
        let blk = usize::from(block_idx) & (VMU_BLOCK_COUNT - 1);
        let start = blk * VMU_BLOCK_SIZE;
        out.copy_from_slice(&self.flash[start..start + VMU_BLOCK_SIZE]);
    }

    /// Writes a 128-byte phase (`phase` in `0..4`) or full 512-byte block to VMU flash.
    pub fn write_block_phase(&mut self, block_idx: u16, phase: u8, data: &[u8]) {
        let blk = usize::from(block_idx) & (VMU_BLOCK_COUNT - 1);
        let base = blk * VMU_BLOCK_SIZE;
        let phase_off = usize::from(phase & 3) * 128;
        let start = base + phase_off;
        let max_len = (base + VMU_BLOCK_SIZE).saturating_sub(start);
        let len = data.len().min(max_len);
        if len > 0 {
            self.flash[start..start + len].copy_from_slice(&data[..len]);
            self.dirty = true;
        }
    }

    /// Updates the `48 × 32` monochrome LCD from a Maple `MAPLE_FUNC_LCD` `BLOCK_WRITE` payload
    /// (`192` bytes, 6 bytes per scanline, MSB-first left-to-right).
    pub fn write_lcd_bitmap(&mut self, bitmap: &[u8]) {
        let len = bitmap.len().min(VMU_LCD_BYTES);
        if self.lcd.len() != VMU_LCD_BYTES {
            self.lcd.resize(VMU_LCD_BYTES, 0);
        }
        self.lcd[..len].copy_from_slice(&bitmap[..len]);
        self.lcd_write_count = self.lcd_write_count.wrapping_add(1);
    }

    /// Returns whether LCD pixel `(x, y)` (`0..48`, `0..32`) is lit (dark foreground).
    #[inline]
    pub fn lcd_pixel(&self, x: u16, y: u16) -> bool {
        if x >= DC_VMU_LCD_WIDTH || y >= DC_VMU_LCD_HEIGHT {
            return false;
        }
        let idx = (y as usize) * 6 + ((x as usize) >> 3);
        let byte = self.lcd.get(idx).copied().unwrap_or(0);
        (byte & (0x80u8 >> (x & 7))) != 0
    }

    /// Renders this VMU's live `48 × 32` monochrome LCD into `display_id = 1` of `sink`.
    ///
    /// When `enabled == false`, returns immediately without touching or presenting `display_id = 1`
    /// (prevents streaming redundant blank `d1` packets when VMU LCD display is hidden).
    pub fn present_lcd(&self, sink: &mut dyn VideoSink, enabled: bool) {
        if !enabled {
            return;
        }
        if let Some(mut surface) = sink.surface_mut(
            1,
            DC_VMU_LCD_WIDTH,
            DC_VMU_LCD_HEIGHT,
            PixelFormat::Rgba8888,
        ) {
            for y in 0..DC_VMU_LCD_HEIGHT {
                if let Some(row) = surface.row_mut(y) {
                    let row_off = (y as usize) * 6;
                    for x in 0..DC_VMU_LCD_WIDTH as usize {
                        let b = self.lcd.get(row_off + (x >> 3)).copied().unwrap_or(0);
                        let on = (b & (0x80u8 >> (x & 7))) != 0;
                        let rgba = if on { VMU_LCD_FG_RGBA } else { VMU_LCD_BG_RGBA };
                        let px_off = x * 4;
                        row[px_off..px_off + 4].copy_from_slice(&rgba);
                    }
                }
            }
        }
        sink.present(
            1,
            DC_VMU_LCD_WIDTH,
            DC_VMU_LCD_HEIGHT,
            PixelFormat::Rgba8888,
            InterlaceField::Progressive,
        );
    }
}
