// SPDX-License-Identifier: MIT
//! Lazy-decoded 2bpp / 4bpp / 8bpp SNES VRAM tile cache and 5-bit BGR555 -> RGBA8888
//! master-brightness color lookup table.

/// Total 8×8 2bpp tiles addressable in 64 KiB VRAM (`65536 / 16 = 4096`).
pub const NUM_TILES_2BPP: usize = 4096;
/// Total 8×8 4bpp tiles addressable in 64 KiB VRAM (`65536 / 32 = 2048`).
pub const NUM_TILES_4BPP: usize = 2048;
/// Total 8×8 8bpp tiles addressable in 64 KiB VRAM (`65536 / 64 = 1024`).
pub const NUM_TILES_8BPP: usize = 1024;

/// Precomputed 5-bit channel (`0..=31`) × 4-bit master brightness (`0..=15`) -> 8-bit sRGB LUT.
pub static BRIGHTNESS_LUT: [[u8; 32]; 16] = build_brightness_lut();

const fn build_brightness_lut() -> [[u8; 32]; 16] {
    let mut table = [[0u8; 32]; 16];
    let mut b = 0usize;
    while b < 16 {
        let mut c = 0usize;
        while c < 32 {
            // 5-bit to 8-bit linear expansion (`0..31 -> 0..255`), scaled by `brightness / 15`.
            let c8 = (c << 3) | (c >> 2);
            table[b][c] = ((c8 * b) / 15) as u8;
            c += 1;
        }
        b += 1;
    }
    table
}

/// Converts a 15-bit SNES BGR555 value (`0bbbbbgggggrrrrr`) with master brightness `0..=15`
/// into an opaque RGBA8888 pixel `[R, G, B, 255]`.
#[inline(always)]
pub fn bgr555_to_rgba(bgr555: u16, brightness: u8) -> [u8; 4] {
    let lut = &BRIGHTNESS_LUT[usize::from(brightness & 0x0F)];
    let r = (bgr555 & 0x1F) as usize;
    let g = ((bgr555 >> 5) & 0x1F) as usize;
    let b = ((bgr555 >> 10) & 0x1F) as usize;
    [lut[r], lut[g], lut[b], 0xFF]
}

/// Converts raw 5-bit `(r, g, b)` channels (`0..=31`) with master brightness `0..=15` into RGBA8888.
#[inline(always)]
pub fn rgb5_to_rgba(r: u8, g: u8, b: u8, brightness: u8) -> [u8; 4] {
    let lut = &BRIGHTNESS_LUT[usize::from(brightness & 0x0F)];
    [
        lut[usize::from(r & 0x1F)],
        lut[usize::from(g & 0x1F)],
        lut[usize::from(b & 0x1F)],
        0xFF,
    ]
}

/// Decoded 2bpp / 4bpp / 8bpp tile cache with compact dirty-bit tracking.
///
/// Purely derived from 64 KiB VRAM: excluded from SaveState and lazily re-decoded on demand.
#[derive(Clone, Debug)]
pub struct TileCache {
    tiles_2bpp: Vec<u8>,
    tiles_4bpp: Vec<u8>,
    tiles_8bpp: Vec<u8>,
    dirty_2bpp: [u64; NUM_TILES_2BPP / 64],
    dirty_4bpp: [u64; NUM_TILES_4BPP / 64],
    dirty_8bpp: [u64; NUM_TILES_8BPP / 64],
}

impl Default for TileCache {
    fn default() -> Self {
        Self::new()
    }
}

impl TileCache {
    /// Allocates decoded tile buffers with all tiles marked dirty.
    pub fn new() -> Self {
        Self {
            tiles_2bpp: vec![0u8; NUM_TILES_2BPP * 64],
            tiles_4bpp: vec![0u8; NUM_TILES_4BPP * 64],
            tiles_8bpp: vec![0u8; NUM_TILES_8BPP * 64],
            dirty_2bpp: [!0u64; NUM_TILES_2BPP / 64],
            dirty_4bpp: [!0u64; NUM_TILES_4BPP / 64],
            dirty_8bpp: [!0u64; NUM_TILES_8BPP / 64],
        }
    }

    /// Marks every cached 2bpp, 4bpp, and 8bpp tile dirty (e.g., on reset or SaveState load).
    pub fn invalidate_all(&mut self) {
        self.dirty_2bpp.fill(!0u64);
        self.dirty_4bpp.fill(!0u64);
        self.dirty_8bpp.fill(!0u64);
    }

    /// Marks the 2bpp, 4bpp, and 8bpp tiles overlapping VRAM word address `word_addr` (`0..32768`) dirty.
    #[inline(always)]
    pub fn mark_dirty_word(&mut self, word_addr: u16) {
        let w = usize::from(word_addr & 0x7FFF);
        let idx2 = w >> 3;
        self.dirty_2bpp[idx2 >> 6] |= 1u64 << (idx2 & 63);
        let idx4 = w >> 4;
        self.dirty_4bpp[idx4 >> 6] |= 1u64 << (idx4 & 63);
        let idx8 = w >> 5;
        self.dirty_8bpp[idx8 >> 6] |= 1u64 << (idx8 & 63);
    }

    /// Returns whether 2bpp tile `tile_idx` is currently dirty.
    #[inline]
    pub fn is_dirty_2bpp(&self, tile_idx: usize) -> bool {
        let idx = tile_idx & (NUM_TILES_2BPP - 1);
        (self.dirty_2bpp[idx >> 6] & (1u64 << (idx & 63))) != 0
    }

    /// Returns whether 4bpp tile `tile_idx` is currently dirty.
    #[inline]
    pub fn is_dirty_4bpp(&self, tile_idx: usize) -> bool {
        let idx = tile_idx & (NUM_TILES_4BPP - 1);
        (self.dirty_4bpp[idx >> 6] & (1u64 << (idx & 63))) != 0
    }

    /// Returns whether 8bpp tile `tile_idx` is currently dirty.
    #[inline]
    pub fn is_dirty_8bpp(&self, tile_idx: usize) -> bool {
        let idx = tile_idx & (NUM_TILES_8BPP - 1);
        (self.dirty_8bpp[idx >> 6] & (1u64 << (idx & 63))) != 0
    }

    /// Returns the decoded 64-byte (`8×8` row-major) 2bpp tile slice, decoding on cache miss.
    #[inline]
    pub fn get_2bpp(&mut self, vram: &[u8], tile_idx: usize) -> &[u8] {
        let idx = tile_idx & (NUM_TILES_2BPP - 1);
        let word = idx >> 6;
        let bit = 1u64 << (idx & 63);
        let dst_off = idx * 64;

        if (self.dirty_2bpp[word] & bit) != 0 {
            self.dirty_2bpp[word] &= !bit;
            let base = idx * 16;
            let dst = &mut self.tiles_2bpp[dst_off..dst_off + 64];
            for row in 0..8 {
                let p0 = vram[base + row * 2];
                let p1 = vram[base + row * 2 + 1];
                let row_off = row * 8;
                for col in 0..8 {
                    let shift = 7 - col;
                    dst[row_off + col] = ((p0 >> shift) & 1) | (((p1 >> shift) & 1) << 1);
                }
            }
        }
        &self.tiles_2bpp[dst_off..dst_off + 64]
    }

    /// Returns the decoded 64-byte (`8×8` row-major) 4bpp tile slice, decoding on cache miss.
    #[inline]
    pub fn get_4bpp(&mut self, vram: &[u8], tile_idx: usize) -> &[u8] {
        let idx = tile_idx & (NUM_TILES_4BPP - 1);
        let word = idx >> 6;
        let bit = 1u64 << (idx & 63);
        let dst_off = idx * 64;

        if (self.dirty_4bpp[word] & bit) != 0 {
            self.dirty_4bpp[word] &= !bit;
            let base = idx * 32;
            let dst = &mut self.tiles_4bpp[dst_off..dst_off + 64];
            for row in 0..8 {
                let p0 = vram[base + row * 2];
                let p1 = vram[base + row * 2 + 1];
                let p2 = vram[base + 16 + row * 2];
                let p3 = vram[base + 16 + row * 2 + 1];
                let row_off = row * 8;
                for col in 0..8 {
                    let shift = 7 - col;
                    dst[row_off + col] = ((p0 >> shift) & 1)
                        | (((p1 >> shift) & 1) << 1)
                        | (((p2 >> shift) & 1) << 2)
                        | (((p3 >> shift) & 1) << 3);
                }
            }
        }
        &self.tiles_4bpp[dst_off..dst_off + 64]
    }

    /// Returns the decoded 64-byte (`8×8` row-major) 8bpp tile slice, decoding on cache miss.
    #[inline]
    pub fn get_8bpp(&mut self, vram: &[u8], tile_idx: usize) -> &[u8] {
        let idx = tile_idx & (NUM_TILES_8BPP - 1);
        let word = idx >> 6;
        let bit = 1u64 << (idx & 63);
        let dst_off = idx * 64;

        if (self.dirty_8bpp[word] & bit) != 0 {
            self.dirty_8bpp[word] &= !bit;
            let base = idx * 64;
            let dst = &mut self.tiles_8bpp[dst_off..dst_off + 64];
            for row in 0..8 {
                let p0 = vram[base + row * 2];
                let p1 = vram[base + row * 2 + 1];
                let p2 = vram[base + 16 + row * 2];
                let p3 = vram[base + 16 + row * 2 + 1];
                let p4 = vram[base + 32 + row * 2];
                let p5 = vram[base + 32 + row * 2 + 1];
                let p6 = vram[base + 48 + row * 2];
                let p7 = vram[base + 48 + row * 2 + 1];
                let row_off = row * 8;
                for col in 0..8 {
                    let shift = 7 - col;
                    dst[row_off + col] = ((p0 >> shift) & 1)
                        | (((p1 >> shift) & 1) << 1)
                        | (((p2 >> shift) & 1) << 2)
                        | (((p3 >> shift) & 1) << 3)
                        | (((p4 >> shift) & 1) << 4)
                        | (((p5 >> shift) & 1) << 5)
                        | (((p6 >> shift) & 1) << 6)
                        | (((p7 >> shift) & 1) << 7);
                }
            }
        }
        &self.tiles_8bpp[dst_off..dst_off + 64]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tile_cache_decodes_2bpp_4bpp_8bpp_and_tracks_dirty() {
        let mut vram = vec![0u8; 65_536];
        let mut cache = TileCache::new();

        // Tile 0 (2bpp, 16 bytes): row 0 -> p0=0b1010_0000, p1=0b1100_0000 -> pixels [3, 2, 1, 0...]
        vram[0] = 0b1010_0000;
        vram[1] = 0b1100_0000;
        assert!(cache.is_dirty_2bpp(0));
        let t2 = cache.get_2bpp(&vram, 0);
        assert_eq!(&t2[0..4], &[3, 2, 1, 0]);
        assert!(!cache.is_dirty_2bpp(0));

        // Modifying VRAM word 0 dirties tile 0 again.
        vram[0] = 0b0000_0001;
        vram[1] = 0b0000_0001;
        cache.mark_dirty_word(0);
        assert!(cache.is_dirty_2bpp(0));
        assert_eq!(cache.get_2bpp(&vram, 0)[7], 3);

        // Tile 1 (4bpp, byte offset 32): row 0 pixel 0 = 0b1011 = 11
        vram[32] = 0x80; // bit 0
        vram[33] = 0x80; // bit 1
        vram[48] = 0x00; // bit 2
        vram[49] = 0x80; // bit 3
        assert_eq!(cache.get_4bpp(&vram, 1)[0], 0b1011);

        // Tile 1 (8bpp, byte offset 64): row 0 pixel 0 = 0xA5 (0b1010_0101)
        vram[64] = 0x80; // bit 0 = 1
        vram[65] = 0x00; // bit 1 = 0
        vram[80] = 0x80; // bit 2 = 1
        vram[81] = 0x00; // bit 3 = 0
        vram[96] = 0x00; // bit 4 = 0
        vram[97] = 0x80; // bit 5 = 1
        vram[112] = 0x00; // bit 6 = 0
        vram[113] = 0x80; // bit 7 = 1
        assert_eq!(cache.get_8bpp(&vram, 1)[0], 0xA5);
    }

    #[test]
    fn bgr555_brightness_lut_endpoints() {
        assert_eq!(bgr555_to_rgba(0x7FFF, 15), [255, 255, 255, 255]);
        assert_eq!(bgr555_to_rgba(0x7FFF, 0), [0, 0, 0, 255]);
        assert_eq!(bgr555_to_rgba(0x001F, 15), [255, 0, 0, 255]); // Pure red
        assert_eq!(bgr555_to_rgba(0x03E0, 15), [0, 255, 0, 255]); // Pure green
        assert_eq!(bgr555_to_rgba(0x7C00, 15), [0, 0, 255, 255]); // Pure blue
                                                                  // Mid brightness (~half)
        let mid = bgr555_to_rgba(0x7FFF, 7);
        assert!(mid[0] > 110 && mid[0] < 130);
    }
}
