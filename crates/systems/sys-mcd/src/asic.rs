// SPDX-License-Identifier: MIT
//! Mega-CD Gate Array Graphics ASIC:
//! - **Affine Stamp Rotation / Scaling Blitter** operating directly on `256 KiB` `2M` Word RAM:
//!   - `16×16` (`STS=0`) or `32×32` (`STS=1`) 4bpp VDP column-major stamps
//!   - `256×256` (`SMS=0`) or `4096×4096` (`SMS=1`) Stamp Maps with `HFLIP`, `0°/90°/180°/270°`
//!     clockwise rotation, and wrap (`RPT=1`) or clip (`RPT=0`) bounds
//!   - Per-scanline **Trace Vector Table** (`X_start`, `Y_start`, `ΔX`, `ΔY` fixed-point)
//!   - Column-major VDP cell-ordered **Image Buffer** writes honoring Priority Mode (`PM1:PM0`)
//!   - Cycle-paced `GRON` busy status and **`INT1` (`GFX`)** completion interrupt
//! - **Hardware 1bpp → 4bpp Font Color Expansion** (`$FF804C..=$FF8056`)
//! - **`1M` Word RAM Linear-to-VDP-Tile Hardware Cell Swizzling** (`$220000..=$23FFFF` Main view)
//!   and **Dot Image Nibble Expansion** (`$080000..=$0BFFFF` Sub view).

use serde::{Deserialize, Serialize};
use wasmulator_runtime::DirtyPageBitset;

use crate::profile::{MCD_WORD_RAM_BANK_BYTES, MCD_WORD_RAM_BYTES};

/// Word RAM Priority Mode (`$FF8003` bits `4..3`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum PriorityMode {
    /// Normal unconditional nibble write.
    #[default]
    Off = 0,
    /// Underwrite: write source nibble only when destination nibble is `0`.
    Underwrite = 1,
    /// Overwrite: write source nibble only when source nibble is non-zero.
    Overwrite = 2,
    /// Reserved (behaves as Normal).
    Invalid = 3,
}

impl PriorityMode {
    #[inline]
    pub const fn from_bits(bits: u8) -> Self {
        match bits & 0x03 {
            0 => Self::Off,
            1 => Self::Underwrite,
            2 => Self::Overwrite,
            _ => Self::Invalid,
        }
    }
}

/// Writes one 4bpp pixel nibble into `word_ram[byte_off]` (upper nibble when `is_high_nibble`),
/// applying Sega Mega-CD [`PriorityMode`] (`Off` / `Underwrite` / `Overwrite`).
#[inline]
pub fn write_pixel_nibble(
    word_ram: &mut [u8],
    byte_off: usize,
    is_high_nibble: bool,
    src_nibble: u8,
    priority: PriorityMode,
) -> bool {
    let src = src_nibble & 0x0F;
    let cur = word_ram[byte_off];
    let dst = if is_high_nibble { cur >> 4 } else { cur & 0x0F };
    let write_it = match priority {
        PriorityMode::Off | PriorityMode::Invalid => true,
        PriorityMode::Underwrite => dst == 0,
        PriorityMode::Overwrite => src != 0,
    };
    if !write_it {
        return false;
    }
    let next = if is_high_nibble {
        (cur & 0x0F) | (src << 4)
    } else {
        (cur & 0xF0) | src
    };
    word_ram[byte_off] = next;
    true
}

/// Translates a Main-CPU `1M` Cell-Remap Image offset (`0x00000..=0x1FFFF`, corresponding to
/// `$220000..=$23FFFF`) into the linear byte offset inside Main's active `128 KiB` `1M` bank.
///
/// Exact Sega Mega-CD hardware bit permutation across the five power-of-two height zones:
/// - `0x00000..=0x0FFFF` (`64 KiB`): `64 × 32` cells (`256` rows × `256` bytes)
/// - `0x10000..=0x17FFF` (`32 KiB`): `64 × 16` cells (`128` rows × `256` bytes)
/// - `0x18000..=0x1BFFF` (`16 KiB`): `64 × 8` cells (`64` rows × `256` bytes)
/// - `0x1C000..=0x1DFFF` (`8 KiB`):  `64 × 4` cells (`32` rows × `256` bytes)
/// - `0x1E000..=0x1FFFF` (`8 KiB`):  `64 × 4` cells (`32` rows × `256` bytes)
///
/// Every byte in `$220000..=$23FFFF` maps bijectively into the `128 KiB` linear bank so VDP
/// 68k→VRAM DMA streams Sub-drawn linear bitmaps directly into VDP 8×8 tile cells!
#[inline]
pub const fn swizzle_1m_cell_to_linear(cell_offset: usize) -> usize {
    let a = cell_offset & (MCD_WORD_RAM_BANK_BYTES - 1);
    let byte_in_row = a & 0x03;
    let row = (a >> 2) & 0x07;
    if a < 0x10000 {
        let y_cell = (a >> 5) & 0x1F;
        let x_cell = (a >> 10) & 0x3F;
        let y = (y_cell << 3) | row;
        let x_byte = (x_cell << 2) | byte_in_row;
        (y << 8) | x_byte
    } else if a < 0x18000 {
        let local = a - 0x10000;
        let y_cell = (local >> 5) & 0x0F;
        let x_cell = (local >> 9) & 0x3F;
        let y = (y_cell << 3) | row;
        let x_byte = (x_cell << 2) | byte_in_row;
        0x10000 | (y << 8) | x_byte
    } else if a < 0x1C000 {
        let local = a - 0x18000;
        let y_cell = (local >> 5) & 0x07;
        let x_cell = (local >> 8) & 0x3F;
        let y = (y_cell << 3) | row;
        let x_byte = (x_cell << 2) | byte_in_row;
        0x18000 | (y << 8) | x_byte
    } else {
        let base = a & 0x1E000;
        let local = a & 0x1FFF;
        let y_cell = (local >> 5) & 0x03;
        let x_cell = (local >> 7) & 0x3F;
        let y = (y_cell << 3) | row;
        let x_byte = (x_cell << 2) | byte_in_row;
        base | (y << 8) | x_byte
    }
}

/// Mega-CD Gate Array Graphics ASIC (Font Color Expansion + Affine Stamp Blitter).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct McdAsic {
    // ---- Hardware 1bpp -> 4bpp Font Color Expansion (`$FF804C..=$FF8056`) ----
    /// `$FF804C`/`$FF804D`: high nibble = foreground color (`1` bit), low nibble = background (`0`).
    pub font_color: u8,
    /// `$FF804E`: 16-bit 1bpp source pixel row (bit 15 = leftmost pixel .. bit 0 = rightmost).
    pub font_bits: u16,

    // ---- Affine Stamp Rotation / Scaling Blitter (`$FF8058..=$FF8066`) ----
    /// `$FF8058` (`STAMP_SIZE` low 3 bits): bit 2 = `SMS` (`4096` vs `256`), bit 1 = `STS`
    /// (`32×32` vs `16×16`), bit 0 = `RPT` (`wrap` vs `clip`).
    pub stamp_size: u16,
    /// `$FF805A` (`STAMP_MAP_ADDR`): Stamp Map base address (`val << 2` bytes in `2M` Word RAM).
    pub stamp_map_addr: u16,
    /// `$FF805C` (`IMG_VCELL_SIZE`): `(val & 0x1F) + 1` vertical 8px cells per column (`1..=32`).
    pub img_vcell_size: u16,
    /// `$FF805E` (`IMG_START_ADDR`): Image Buffer base address (`val << 2` bytes in `2M` Word RAM).
    pub img_start_addr: u16,
    /// `$FF8060` (`IMG_OFFSET`): bits `5..3` = Y pixel offset (`0..=7`), bits `2..0` = X offset.
    pub img_offset: u16,
    /// `$FF8062` (`IMG_HDOTS`): horizontal output width in pixels (`0..=511`).
    pub img_hdots: u16,
    /// `$FF8064` (`IMG_VDOTS`): vertical output height in pixels (`0..=255`).
    pub img_vdots: u16,
    /// `$FF8066` (`TRACE_VECTOR_ADDR`): Trace Vector Table base address (`val << 2` bytes).
    pub trace_vector_addr: u16,

    /// `true` while an ASIC stamp blit is in flight (`$FF8058` bit 15 `GRON`).
    pub busy: bool,
    /// Remaining Sub-CPU (`12.5 MHz`) cycles until `GRON` clears and `INT1` (`GFX`) fires.
    pub remaining_cycles: u32,
    /// Telemetry counter of completed ASIC affine blits (for `DebugInspector` / tests).
    pub completed_blits: u64,
}

impl McdAsic {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn reset(&mut self) {
        *self = Self::default();
    }

    /// Evaluates one of the four 16-bit 4bpp Font Color Data readback registers (`idx = 0..=3`
    /// corresponding to `$FF8050`, `$FF8052`, `$FF8054`, `$FF8056`).
    #[inline]
    pub const fn read_font_data(&self, idx: usize) -> u16 {
        let fg = ((self.font_color >> 4) & 0x0F) as u16;
        let bg = (self.font_color & 0x0F) as u16;
        let shift_base = 12 - ((idx & 3) * 4);
        let nibble_bits = (self.font_bits >> shift_base) & 0x0F;
        let p0 = if (nibble_bits & 0x08) != 0 { fg } else { bg };
        let p1 = if (nibble_bits & 0x04) != 0 { fg } else { bg };
        let p2 = if (nibble_bits & 0x02) != 0 { fg } else { bg };
        let p3 = if (nibble_bits & 0x01) != 0 { fg } else { bg };
        (p0 << 12) | (p1 << 8) | (p2 << 4) | p3
    }

    /// Returns `$FF8058` (`STAMP_SIZE`) including live bit 15 (`GRON` busy status).
    #[inline]
    pub const fn read_stamp_size(&self) -> u16 {
        (self.stamp_size & 0x0007) | if self.busy { 0x8000 } else { 0x0000 }
    }

    /// Advances the cycle-paced ASIC completion timer by `sub_cycles` (`12.5 MHz`).
    /// Returns `true` on the exact transition when the operation finishes (asserting `INT1` `GFX`).
    #[inline]
    pub fn tick(&mut self, sub_cycles: u32) -> bool {
        if !self.busy {
            return false;
        }
        if sub_cycles >= self.remaining_cycles {
            self.remaining_cycles = 0;
            self.busy = false;
            self.completed_blits = self.completed_blits.wrapping_add(1);
            true
        } else {
            self.remaining_cycles -= sub_cycles;
            false
        }
    }

    /// Launches the Mega-CD Affine Stamp Rotation / Scaling operation upon writing `$FF8066`
    /// (`TRACE_VECTOR_ADDR`), executing the per-scanline Trace Vector Table across `256 KiB`
    /// `2M` Word RAM and scheduling cycle-paced `GRON` + `INT1` (`GFX`) completion.
    pub fn start_render(
        &mut self,
        trace_vec_reg: u16,
        word_ram: &mut [u8; MCD_WORD_RAM_BYTES],
        word_ram_dirty: &mut DirtyPageBitset,
        priority: PriorityMode,
        in_2m_mode: bool,
        sub_owns_word_ram: bool,
    ) {
        self.trace_vector_addr = trace_vec_reg;

        let hdots = usize::from(self.img_hdots & 0x01FF);
        let vdots = usize::from(self.img_vdots & 0x00FF);
        if hdots == 0 || vdots == 0 {
            self.busy = false;
            self.remaining_cycles = 0;
            return;
        }

        // Authentic cycle pacing (~5 Sub 68k cycles per output pixel, minimum 32 cycles).
        self.busy = true;
        self.remaining_cycles = ((hdots * vdots) as u32).saturating_mul(5).max(32);

        // Hardware ASIC requires 2M Mode with Sub-CPU owning Word RAM (`RET == 0`).
        if !in_2m_mode || !sub_owns_word_ram {
            return;
        }

        let sms_large = (self.stamp_size & 0x04) != 0; // 1 = 4096×4096, 0 = 256×256
        let sts_32 = (self.stamp_size & 0x02) != 0; // 1 = 32×32, 0 = 16×16
        let repeat = (self.stamp_size & 0x01) != 0; // 1 = wrap, 0 = clip

        let map_dots: usize = if sms_large { 4096 } else { 256 };
        let map_mask: usize = map_dots - 1;
        let stamp_shift: u32 = if sts_32 { 5 } else { 4 };
        let stamp_dim: usize = if sts_32 { 32 } else { 16 };
        let stamp_mask: usize = stamp_dim - 1;
        let tiles_per_col: usize = if sts_32 { 4 } else { 2 };
        let map_cols_shift: u32 = if sms_large {
            if sts_32 {
                7 // 128 stamps/row
            } else {
                8 // 256 stamps/row
            }
        } else if sts_32 {
            3 // 8 stamps/row
        } else {
            4 // 16 stamps/row
        };

        // Sega Mega-CD Stamp Map address alignment mask per map size.
        let map_addr_mask: usize = if sms_large {
            if sts_32 {
                0x38000 // 32 KiB aligned (128×128 × 2 B)
            } else {
                0x20000 // 128 KiB aligned (256×256 × 2 B)
            }
        } else if sts_32 {
            0x3FF80 // 128 B aligned (8×8 × 2 B)
        } else {
            0x3FE00 // 512 B aligned (16×16 × 2 B)
        };
        let stamp_map_base =
            ((usize::from(self.stamp_map_addr) << 2) & map_addr_mask) & (MCD_WORD_RAM_BYTES - 1);

        let vcell_size = usize::from(self.img_vcell_size & 0x1F) + 1;
        let img_base = (usize::from(self.img_start_addr) << 2) & (MCD_WORD_RAM_BYTES - 1);
        let x_off = usize::from(self.img_offset & 0x07);
        let y_off = usize::from((self.img_offset >> 3) & 0x07);
        let trace_base = (usize::from(self.trace_vector_addr) << 2) & (MCD_WORD_RAM_BYTES - 1);

        const WRAM_MASK: usize = MCD_WORD_RAM_BYTES - 1;

        for line in 0..vdots {
            let tv_off = (trace_base + line * 8) & WRAM_MASK;
            let x_start =
                u16::from_be_bytes([word_ram[tv_off], word_ram[(tv_off + 1) & WRAM_MASK]]);
            let y_start = u16::from_be_bytes([
                word_ram[(tv_off + 2) & WRAM_MASK],
                word_ram[(tv_off + 3) & WRAM_MASK],
            ]);
            let dx = i16::from_be_bytes([
                word_ram[(tv_off + 4) & WRAM_MASK],
                word_ram[(tv_off + 5) & WRAM_MASK],
            ]);
            let dy = i16::from_be_bytes([
                word_ram[(tv_off + 6) & WRAM_MASK],
                word_ram[(tv_off + 7) & WRAM_MASK],
            ]);

            // Promote 13.3 start coords to 13.11 unsigned 24-bit fixed-point; dx/dy are signed 5.11.
            let mut x_fp: u32 = u32::from(x_start) << 8;
            let mut y_fp: u32 = u32::from(y_start) << 8;
            let dx_step = dx as i32 as u32;
            let dy_step = dy as i32 as u32;

            let dst_y = y_off + line;
            let cell_y = dst_y >> 3;
            let tile_row_byte = (dst_y & 7) << 2;

            for dot in 0..hdots {
                let raw_x = (x_fp >> 11) as usize;
                let raw_y = (y_fp >> 11) as usize;

                let pixel = if !repeat && (raw_x >= map_dots || raw_y >= map_dots) {
                    0u8
                } else {
                    let mx = raw_x & map_mask;
                    let my = raw_y & map_mask;
                    let map_x = mx >> stamp_shift;
                    let map_y = my >> stamp_shift;
                    let entry_off =
                        (stamp_map_base + (((map_y << map_cols_shift) + map_x) << 1)) & WRAM_MASK;
                    let entry = u16::from_be_bytes([
                        word_ram[entry_off],
                        word_ram[(entry_off + 1) & WRAM_MASK],
                    ]);

                    let stamp_index = if sts_32 {
                        usize::from(entry & 0x07FC)
                    } else {
                        usize::from(entry & 0x07FF)
                    };

                    if stamp_index == 0 {
                        0u8
                    } else {
                        let mut lx = mx & stamp_mask;
                        let ly = my & stamp_mask;

                        // Apply HFLIP (bit 15), then clockwise rotation (bits 14..13).
                        if (entry & 0x8000) != 0 {
                            lx = stamp_mask - lx;
                        }
                        let (sx, sy) = match (entry >> 13) & 0x03 {
                            0 => (lx, ly),
                            1 => (ly, stamp_mask - lx),
                            2 => (stamp_mask - lx, stamp_mask - ly),
                            _ => (stamp_mask - ly, lx),
                        };

                        let stamp_base = (stamp_index << 7) & WRAM_MASK;
                        let st_tile_x = sx >> 3;
                        let st_tile_y = sy >> 3;
                        let st_tile_idx = st_tile_x * tiles_per_col + st_tile_y;
                        let st_byte_off =
                            (stamp_base + (st_tile_idx << 5) + ((sy & 7) << 2) + ((sx & 7) >> 1))
                                & WRAM_MASK;
                        let b = word_ram[st_byte_off];
                        if (sx & 1) == 0 {
                            b >> 4
                        } else {
                            b & 0x0F
                        }
                    }
                };

                let dst_x = x_off + dot;
                let cell_x = dst_x >> 3;
                let cell_idx = cell_x * vcell_size + cell_y;
                let dst_byte_off =
                    (img_base + (cell_idx << 5) + tile_row_byte + ((dst_x & 7) >> 1)) & WRAM_MASK;
                let is_hi = (dst_x & 1) == 0;
                if write_pixel_nibble(word_ram, dst_byte_off, is_hi, pixel, priority) {
                    word_ram_dirty.mark_addr_dirty(dst_byte_off as u32);
                }

                x_fp = x_fp.wrapping_add(dx_step) & 0x00FF_FFFF;
                y_fp = y_fp.wrapping_add(dy_step) & 0x00FF_FFFF;
            }
        }
    }
}
