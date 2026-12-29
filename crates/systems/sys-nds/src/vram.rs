// SPDX-License-Identifier: MIT
//! Complete 656 KiB NDS VRAM (`Banks A..I`), exact `VRAMCNT_A..I` routing page tables,
//! 2 KiB Palette RAM, 2 KiB OAM, and async `DISPCAPCNT` readback injection.

use serde::{Deserialize, Serialize};

/// Total NDS VRAM size across Banks A..I (`128K×4 + 64K + 16K×2 + 32K + 16K = 656 KiB`).
pub const VRAM_TOTAL_BYTES: usize = 656 * 1024;
/// Palette RAM size (`2 KiB`: Engine A BG/OBJ + Engine B BG/OBJ).
pub const PALETTE_RAM_BYTES: usize = 2 * 1024;
/// OAM size (`2 KiB`: 128 sprites Engine A + 128 sprites Engine B).
pub const OAM_BYTES: usize = 2 * 1024;
/// Number of VRAM banks (`A..I`).
pub const VRAM_BANK_COUNT: usize = 9;
/// Routing page granularity (`16 KiB` = `0x4000`, GCD of all bank sizes).
pub const VRAM_PAGE_SHIFT: usize = 14;
pub const VRAM_PAGE_SIZE: usize = 1 << VRAM_PAGE_SHIFT;
pub const VRAM_PAGE_MASK: usize = VRAM_PAGE_SIZE - 1;

/// Byte offsets of Banks A..I inside the flat 656 KiB VRAM storage array.
pub const BANK_OFFSETS: [usize; VRAM_BANK_COUNT] = [
    0x00000, // Bank A: 128 KiB
    0x20000, // Bank B: 128 KiB
    0x40000, // Bank C: 128 KiB
    0x60000, // Bank D: 128 KiB
    0x80000, // Bank E: 64 KiB
    0x90000, // Bank F: 16 KiB
    0x94000, // Bank G: 16 KiB
    0x98000, // Bank H: 32 KiB
    0xA0000, // Bank I: 16 KiB
];

/// Sizes of Banks A..I in bytes.
pub const BANK_SIZES: [usize; VRAM_BANK_COUNT] = [
    128 * 1024, // A
    128 * 1024, // B
    128 * 1024, // C
    128 * 1024, // D
    64 * 1024,  // E
    16 * 1024,  // F
    16 * 1024,  // G
    32 * 1024,  // H
    16 * 1024,  // I
];

/// Sizes of Banks A..I in 16 KiB pages.
const BANK_PAGES: [usize; VRAM_BANK_COUNT] = [8, 8, 8, 8, 4, 1, 1, 2, 1];

/// Named VRAM bank indices (`A = 0` .. `I = 8`).
pub mod bank {
    pub const A: usize = 0;
    pub const B: usize = 1;
    pub const C: usize = 2;
    pub const D: usize = 3;
    pub const E: usize = 4;
    pub const F: usize = 5;
    pub const G: usize = 6;
    pub const H: usize = 7;
    pub const I: usize = 8;
}

/// Logical memory regions to which NDS VRAM banks can be mapped.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum VramRegion {
    Unmapped,
    Lcdc,
    BgA,
    ObjA,
    BgB,
    ObjB,
    BgExtPalA,
    ObjExtPalA,
    BgExtPalB,
    ObjExtPalB,
    Tex3d,
    TexPal3d,
    Arm7Wram,
}

/// Serializable NDS VRAM, Palette RAM, and OAM snapshot.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct VramSnapshot {
    pub vram: Vec<u8>,
    pub palette_ram: Vec<u8>,
    pub oam: Vec<u8>,
    pub vramcnt: [u8; VRAM_BANK_COUNT],
}

/// Complete 656 KiB NDS VRAM router + 2 KiB Palette RAM + 2 KiB OAM.
///
/// Uses precomputed 16 KiB page-mask tables rebuilt strictly on `VRAMCNT_A..I` writes so all
/// hot-path 2D PPU, 3D texture, and CPU reads/writes are allocation-free O(1) array lookups.
#[derive(Clone, Debug)]
pub struct NdsVram {
    /// Flat 656 KiB storage holding Banks A..I contiguously.
    vram: Vec<u8>,
    /// 2 KiB Palette RAM (`0x0500_0000..0x0500_07FF`).
    palette_ram: Vec<u8>,
    /// 2 KiB OAM (`0x0700_0000..0x0700_07FF`).
    oam: Vec<u8>,
    /// Raw `VRAMCNT_A..I` control registers (`$0400_0240..$0400_0249`, skipping `WRAMCNT` at `47`).
    vramcnt: [u8; VRAM_BANK_COUNT],

    // Precomputed routing tables (bit `b` set => Bank `b` is mapped to this 16 KiB page).
    bank_start_page: [u8; VRAM_BANK_COUNT],
    bank_region: [VramRegion; VRAM_BANK_COUNT],
    lcdc_pages: [u16; 41],    // 656 KiB (`0x0680_0000..0x068A_3FFF`)
    bg_a_pages: [u16; 32],    // 512 KiB (`0x0600_0000..0x0607_FFFF`)
    obj_a_pages: [u16; 16],   // 256 KiB (`0x0640_0000..0x0643_FFFF`)
    bg_b_pages: [u16; 8],     // 128 KiB (`0x0620_0000..0x0621_FFFF`)
    obj_b_pages: [u16; 8],    // 128 KiB (`0x0660_0000..0x0661_FFFF`)
    bg_ext_a_pages: [u16; 2], // 32 KiB (slots 0..3, 8 KiB each)
    obj_ext_a_mask: u16,      // 8 KiB
    bg_ext_b_pages: [u16; 2], // 32 KiB (slots 0..3, 8 KiB each)
    obj_ext_b_mask: u16,      // 8 KiB
    tex_pages: [u16; 32],     // 512 KiB (4 × 128 KiB slots)
    tex_pal_pages: [u16; 6],  // 96 KiB (6 × 16 KiB slots)
    arm7_pages: [u16; 16],    // 256 KiB (`0x0600_0000..0x0603_FFFF`, 2 × 128 KiB slots)

    /// Monotonic write/remap epochs for zero-overhead 3D texture cache invalidation.
    global_epoch: u64,
    tex_epoch: u64,
    tex_pal_epoch: u64,
    bank_epochs: [u64; VRAM_BANK_COUNT],
}

impl Default for NdsVram {
    fn default() -> Self {
        Self::new()
    }
}

impl NdsVram {
    /// Allocates zeroed 656 KiB VRAM, 2 KiB Palette RAM, and 2 KiB OAM with all banks disabled.
    pub fn new() -> Self {
        Self {
            vram: vec![0u8; VRAM_TOTAL_BYTES],
            palette_ram: vec![0u8; PALETTE_RAM_BYTES],
            oam: vec![0u8; OAM_BYTES],
            vramcnt: [0u8; VRAM_BANK_COUNT],
            bank_start_page: [0u8; VRAM_BANK_COUNT],
            bank_region: [VramRegion::Unmapped; VRAM_BANK_COUNT],
            lcdc_pages: [0u16; 41],
            bg_a_pages: [0u16; 32],
            obj_a_pages: [0u16; 16],
            bg_b_pages: [0u16; 8],
            obj_b_pages: [0u16; 8],
            bg_ext_a_pages: [0u16; 2],
            obj_ext_a_mask: 0,
            bg_ext_b_pages: [0u16; 2],
            obj_ext_b_mask: 0,
            tex_pages: [0u16; 32],
            tex_pal_pages: [0u16; 6],
            arm7_pages: [0u16; 16],
            global_epoch: 1,
            tex_epoch: 1,
            tex_pal_epoch: 1,
            bank_epochs: [1u64; VRAM_BANK_COUNT],
        }
    }

    /// Resets all VRAM, Palette RAM, OAM, and `VRAMCNT` registers to power-on zero state.
    pub fn reset(&mut self) {
        self.vram.fill(0);
        self.palette_ram.fill(0);
        self.oam.fill(0);
        self.vramcnt.fill(0);
        self.rebuild_tables();
        self.bump_all_epochs();
    }

    /// Captures guest-only VRAM/Palette/OAM snapshot for `.wstate` SaveState.
    pub fn snapshot(&self) -> VramSnapshot {
        VramSnapshot {
            vram: self.vram.clone(),
            palette_ram: self.palette_ram.clone(),
            oam: self.oam.clone(),
            vramcnt: self.vramcnt,
        }
    }

    /// Restores guest-only VRAM/Palette/OAM snapshot and rebuilds page routing tables.
    pub fn restore(&mut self, snap: VramSnapshot) {
        self.vram = snap.vram;
        self.vram.resize(VRAM_TOTAL_BYTES, 0);
        self.palette_ram = snap.palette_ram;
        self.palette_ram.resize(PALETTE_RAM_BYTES, 0);
        self.oam = snap.oam;
        self.oam.resize(OAM_BYTES, 0);
        self.vramcnt = snap.vramcnt;
        self.rebuild_tables();
        self.bump_all_epochs();
    }

    #[inline]
    fn bump_all_epochs(&mut self) {
        self.global_epoch = self.global_epoch.wrapping_add(1);
        self.tex_epoch = self.tex_epoch.wrapping_add(1);
        self.tex_pal_epoch = self.tex_pal_epoch.wrapping_add(1);
        for ep in &mut self.bank_epochs {
            *ep = ep.wrapping_add(1);
        }
    }

    #[inline]
    pub const fn global_epoch(&self) -> u64 {
        self.global_epoch
    }

    #[inline]
    pub const fn tex_epoch(&self) -> u64 {
        self.tex_epoch
    }

    #[inline]
    pub const fn tex_pal_epoch(&self) -> u64 {
        self.tex_pal_epoch
    }

    #[inline]
    pub const fn bank_epoch(&self, bank_idx: usize) -> u64 {
        if bank_idx < VRAM_BANK_COUNT {
            self.bank_epochs[bank_idx]
        } else {
            0
        }
    }

    /// Reads `VRAMCNT_A..I` (`bank_idx` in `0..9`).
    #[inline]
    pub const fn read_vramcnt(&self, bank_idx: usize) -> u8 {
        if bank_idx < VRAM_BANK_COUNT {
            self.vramcnt[bank_idx]
        } else {
            0
        }
    }

    /// Writes `VRAMCNT_A..I` (`bank_idx` in `0..9`) and updates all fast routing tables.
    pub fn write_vramcnt(&mut self, bank_idx: usize, val: u8) {
        if bank_idx >= VRAM_BANK_COUNT {
            return;
        }
        // Valid mask per bank (bit 7 enable, bits 3..4 OFS where applicable, bits 0..2 MST).
        let masked = match bank_idx {
            bank::A | bank::B => val & 0x9B, // MST 0..3, OFS 0..3, Enable
            bank::C | bank::D => val & 0x9F, // MST 0..4, OFS 0..3, Enable
            bank::E => val & 0x87,           // MST 0..4, Enable
            bank::F | bank::G => val & 0x9F, // MST 0..5, OFS 0..3, Enable
            bank::H => val & 0x83,           // MST 0..2, Enable
            bank::I => val & 0x83,           // MST 0..3, Enable
            _ => 0,
        };
        if self.vramcnt[bank_idx] == masked {
            return;
        }
        self.vramcnt[bank_idx] = masked;
        self.rebuild_tables();
        self.global_epoch = self.global_epoch.wrapping_add(1);
        self.tex_epoch = self.tex_epoch.wrapping_add(1);
        self.tex_pal_epoch = self.tex_pal_epoch.wrapping_add(1);
        self.bank_epochs[bank_idx] = self.bank_epochs[bank_idx].wrapping_add(1);
    }

    /// Writes `VRAMCNT` by ARM9 I/O offset (`0x240..=0x249`, ignoring `0x247` `WRAMCNT`).
    pub fn write_vramcnt_io(&mut self, io_offset: u32, val: u8) {
        let bank_idx = match io_offset {
            0x240 => bank::A,
            0x241 => bank::B,
            0x242 => bank::C,
            0x243 => bank::D,
            0x244 => bank::E,
            0x245 => bank::F,
            0x246 => bank::G,
            0x248 => bank::H,
            0x249 => bank::I,
            _ => return,
        };
        self.write_vramcnt(bank_idx, val);
    }

    /// ARM7 `VRAMSTAT` (`$0400_0240`): bit 0 = Bank C mapped to ARM7, bit 1 = Bank D mapped to ARM7.
    #[inline]
    pub const fn read_vramstat(&self) -> u8 {
        let c = matches!(self.bank_region[bank::C], VramRegion::Arm7Wram) as u8;
        let d = matches!(self.bank_region[bank::D], VramRegion::Arm7Wram) as u8;
        c | (d << 1)
    }

    /// Returns `true` if Bank `bank_idx` (`0..9`) is currently mapped to LCDC mode (`MST == 0`, enabled).
    #[inline]
    pub const fn is_bank_lcdc(&self, bank_idx: usize) -> bool {
        bank_idx < VRAM_BANK_COUNT && matches!(self.bank_region[bank_idx], VramRegion::Lcdc)
    }

    /// Direct read-only view of raw Bank `bank_idx` (`0..9`) storage.
    #[inline]
    pub fn bank_slice(&self, bank_idx: usize) -> &[u8] {
        let start = BANK_OFFSETS[bank_idx];
        let len = BANK_SIZES[bank_idx];
        &self.vram[start..start + len]
    }

    /// Direct mutable view of raw Bank `bank_idx` (`0..9`) storage (bumps epochs).
    #[inline]
    pub fn bank_slice_mut(&mut self, bank_idx: usize) -> &mut [u8] {
        self.note_bank_write(bank_idx);
        let start = BANK_OFFSETS[bank_idx];
        let len = BANK_SIZES[bank_idx];
        &mut self.vram[start..start + len]
    }

    /// Injects an async 1-frame-delayed host GPU `DISPCAPCNT` readback (`RGB555` little-endian
    /// pixels with alpha bit 15) into Bank `0..=3` (`A..D`) without stalling `run_frame()`.
    pub fn inject_capture_readback(
        &mut self,
        bank_idx: usize,
        write_offset_bytes: usize,
        pixels_rgb555: &[u16],
    ) {
        if bank_idx > bank::D {
            return;
        }
        let bank_size = BANK_SIZES[bank_idx];
        let start = BANK_OFFSETS[bank_idx];
        let mut off = write_offset_bytes & (bank_size - 1) & !1;
        for &px in pixels_rgb555 {
            let le = px.to_le_bytes();
            self.vram[start + off] = le[0];
            self.vram[start + off + 1] = le[1];
            off = (off + 2) & (bank_size - 1);
        }
        self.note_bank_write(bank_idx);
    }

    #[inline]
    fn note_bank_write(&mut self, bank_idx: usize) {
        self.global_epoch = self.global_epoch.wrapping_add(1);
        self.bank_epochs[bank_idx] = self.bank_epochs[bank_idx].wrapping_add(1);
        match self.bank_region[bank_idx] {
            VramRegion::Tex3d => self.tex_epoch = self.tex_epoch.wrapping_add(1),
            VramRegion::TexPal3d => self.tex_pal_epoch = self.tex_pal_epoch.wrapping_add(1),
            _ => {}
        }
    }

    fn rebuild_tables(&mut self) {
        self.lcdc_pages.fill(0);
        self.bg_a_pages.fill(0);
        self.obj_a_pages.fill(0);
        self.bg_b_pages.fill(0);
        self.obj_b_pages.fill(0);
        self.bg_ext_a_pages.fill(0);
        self.obj_ext_a_mask = 0;
        self.bg_ext_b_pages.fill(0);
        self.obj_ext_b_mask = 0;
        self.tex_pages.fill(0);
        self.tex_pal_pages.fill(0);
        self.arm7_pages.fill(0);
        self.bank_start_page.fill(0);
        self.bank_region.fill(VramRegion::Unmapped);

        for (b, &pages) in BANK_PAGES.iter().enumerate() {
            let cnt = self.vramcnt[b];
            if (cnt & 0x80) == 0 {
                continue;
            }
            let mst = cnt & 0x07;
            let ofs = ((cnt >> 3) & 0x03) as usize;
            let bit = 1u16 << b;

            let (region, start_page): (VramRegion, usize) = match b {
                bank::A => match mst & 3 {
                    0 => (VramRegion::Lcdc, 0),
                    1 => (VramRegion::BgA, ofs * 8),
                    2 => (VramRegion::ObjA, (ofs & 1) * 8),
                    3 => (VramRegion::Tex3d, ofs * 8),
                    _ => (VramRegion::Unmapped, 0),
                },
                bank::B => match mst & 3 {
                    0 => (VramRegion::Lcdc, 8),
                    1 => (VramRegion::BgA, ofs * 8),
                    2 => (VramRegion::ObjA, (ofs & 1) * 8),
                    3 => (VramRegion::Tex3d, ofs * 8),
                    _ => (VramRegion::Unmapped, 0),
                },
                bank::C => match mst {
                    0 => (VramRegion::Lcdc, 16),
                    1 => (VramRegion::BgA, ofs * 8),
                    2 => (VramRegion::Arm7Wram, (ofs & 1) * 8),
                    3 => (VramRegion::Tex3d, ofs * 8),
                    4 => (VramRegion::BgB, 0),
                    _ => (VramRegion::Unmapped, 0),
                },
                bank::D => match mst {
                    0 => (VramRegion::Lcdc, 24),
                    1 => (VramRegion::BgA, ofs * 8),
                    2 => (VramRegion::Arm7Wram, (ofs & 1) * 8),
                    3 => (VramRegion::Tex3d, ofs * 8),
                    4 => (VramRegion::ObjB, 0),
                    _ => (VramRegion::Unmapped, 0),
                },
                bank::E => match mst {
                    0 => (VramRegion::Lcdc, 32),
                    1 => (VramRegion::BgA, 0),
                    2 => (VramRegion::ObjA, 0),
                    3 => (VramRegion::TexPal3d, 0),
                    4 => (VramRegion::BgExtPalA, 0),
                    _ => (VramRegion::Unmapped, 0),
                },
                bank::F => match mst {
                    0 => (VramRegion::Lcdc, 36),
                    1 => (VramRegion::BgA, (ofs & 1) + ((ofs & 2) << 1)),
                    2 => (VramRegion::ObjA, (ofs & 1) + ((ofs & 2) << 1)),
                    3 => (VramRegion::TexPal3d, (ofs & 1) + ((ofs & 2) << 1)),
                    4 => (VramRegion::BgExtPalA, ofs & 1),
                    5 => (VramRegion::ObjExtPalA, 0),
                    _ => (VramRegion::Unmapped, 0),
                },
                bank::G => match mst {
                    0 => (VramRegion::Lcdc, 37),
                    1 => (VramRegion::BgA, (ofs & 1) + ((ofs & 2) << 1)),
                    2 => (VramRegion::ObjA, (ofs & 1) + ((ofs & 2) << 1)),
                    3 => (VramRegion::TexPal3d, (ofs & 1) + ((ofs & 2) << 1)),
                    4 => (VramRegion::BgExtPalA, ofs & 1),
                    5 => (VramRegion::ObjExtPalA, 0),
                    _ => (VramRegion::Unmapped, 0),
                },
                bank::H => match mst & 3 {
                    0 => (VramRegion::Lcdc, 38),
                    1 => (VramRegion::BgB, 0),
                    2 => (VramRegion::BgExtPalB, 0),
                    _ => (VramRegion::Unmapped, 0),
                },
                bank::I => match mst & 3 {
                    0 => (VramRegion::Lcdc, 40),
                    1 => (VramRegion::BgB, 2),
                    2 => (VramRegion::ObjB, 0),
                    3 => (VramRegion::ObjExtPalB, 0),
                    _ => (VramRegion::Unmapped, 0),
                },
                _ => (VramRegion::Unmapped, 0),
            };

            self.bank_region[b] = region;
            self.bank_start_page[b] = start_page as u8;

            match region {
                VramRegion::Unmapped => {}
                VramRegion::Lcdc => mark_pages(&mut self.lcdc_pages, start_page, pages, bit),
                VramRegion::BgA => mark_pages(&mut self.bg_a_pages, start_page, pages, bit),
                VramRegion::ObjA => mark_pages(&mut self.obj_a_pages, start_page, pages, bit),
                VramRegion::BgB => mark_pages(&mut self.bg_b_pages, start_page, pages, bit),
                VramRegion::ObjB => mark_pages(&mut self.obj_b_pages, start_page, pages, bit),
                VramRegion::BgExtPalA => {
                    // Bank E is 64 KiB (4 pages) but Engine A BG ExtPal uses its first 32 KiB (2 pages).
                    let used = pages.min(self.bg_ext_a_pages.len());
                    mark_pages(&mut self.bg_ext_a_pages, start_page, used, bit);
                }
                VramRegion::ObjExtPalA => self.obj_ext_a_mask |= bit,
                VramRegion::BgExtPalB => {
                    let used = pages.min(self.bg_ext_b_pages.len());
                    mark_pages(&mut self.bg_ext_b_pages, start_page, used, bit);
                }
                VramRegion::ObjExtPalB => self.obj_ext_b_mask |= bit,
                VramRegion::Tex3d => mark_pages(&mut self.tex_pages, start_page, pages, bit),
                VramRegion::TexPal3d => mark_pages(&mut self.tex_pal_pages, start_page, pages, bit),
                VramRegion::Arm7Wram => mark_pages(&mut self.arm7_pages, start_page, pages, bit),
            }
        }
    }

    #[inline]
    fn read_u8_masked(&self, mask: u16, page: usize, in_page: usize) -> u8 {
        if mask == 0 {
            return 0;
        }
        if (mask & (mask - 1)) == 0 {
            let b = mask.trailing_zeros() as usize;
            let bank_off = ((page - self.bank_start_page[b] as usize) << VRAM_PAGE_SHIFT) | in_page;
            return self.vram[BANK_OFFSETS[b] + bank_off];
        }
        let mut out = 0u8;
        let mut m = mask;
        while m != 0 {
            let b = m.trailing_zeros() as usize;
            m &= m - 1;
            let bank_off = ((page - self.bank_start_page[b] as usize) << VRAM_PAGE_SHIFT) | in_page;
            out |= self.vram[BANK_OFFSETS[b] + bank_off];
        }
        out
    }

    #[inline]
    fn read_u16_masked(&self, mask: u16, page: usize, in_page: usize) -> u16 {
        let in_page = in_page & !1;
        if mask == 0 {
            return 0;
        }
        if (mask & (mask - 1)) == 0 {
            let b = mask.trailing_zeros() as usize;
            let idx = BANK_OFFSETS[b]
                + (((page - self.bank_start_page[b] as usize) << VRAM_PAGE_SHIFT) | in_page);
            return u16::from_le_bytes([self.vram[idx], self.vram[idx + 1]]);
        }
        let mut out = 0u16;
        let mut m = mask;
        while m != 0 {
            let b = m.trailing_zeros() as usize;
            m &= m - 1;
            let idx = BANK_OFFSETS[b]
                + (((page - self.bank_start_page[b] as usize) << VRAM_PAGE_SHIFT) | in_page);
            out |= u16::from_le_bytes([self.vram[idx], self.vram[idx + 1]]);
        }
        out
    }

    #[inline]
    fn read_u32_masked(&self, mask: u16, page: usize, in_page: usize) -> u32 {
        let in_page = in_page & !3;
        if mask == 0 {
            return 0;
        }
        if (mask & (mask - 1)) == 0 {
            let b = mask.trailing_zeros() as usize;
            let idx = BANK_OFFSETS[b]
                + (((page - self.bank_start_page[b] as usize) << VRAM_PAGE_SHIFT) | in_page);
            return u32::from_le_bytes([
                self.vram[idx],
                self.vram[idx + 1],
                self.vram[idx + 2],
                self.vram[idx + 3],
            ]);
        }
        let mut out = 0u32;
        let mut m = mask;
        while m != 0 {
            let b = m.trailing_zeros() as usize;
            m &= m - 1;
            let idx = BANK_OFFSETS[b]
                + (((page - self.bank_start_page[b] as usize) << VRAM_PAGE_SHIFT) | in_page);
            out |= u32::from_le_bytes([
                self.vram[idx],
                self.vram[idx + 1],
                self.vram[idx + 2],
                self.vram[idx + 3],
            ]);
        }
        out
    }

    #[inline]
    fn write_u8_masked(&mut self, mask: u16, page: usize, in_page: usize, val: u8) {
        let mut m = mask;
        while m != 0 {
            let b = m.trailing_zeros() as usize;
            m &= m - 1;
            let idx = BANK_OFFSETS[b]
                + (((page - self.bank_start_page[b] as usize) << VRAM_PAGE_SHIFT) | in_page);
            self.vram[idx] = val;
            self.note_bank_write(b);
        }
    }

    #[inline]
    fn write_u16_masked(&mut self, mask: u16, page: usize, in_page: usize, val: u16) {
        let in_page = in_page & !1;
        let le = val.to_le_bytes();
        let mut m = mask;
        while m != 0 {
            let b = m.trailing_zeros() as usize;
            m &= m - 1;
            let idx = BANK_OFFSETS[b]
                + (((page - self.bank_start_page[b] as usize) << VRAM_PAGE_SHIFT) | in_page);
            self.vram[idx] = le[0];
            self.vram[idx + 1] = le[1];
            self.note_bank_write(b);
        }
    }

    #[inline]
    fn write_u32_masked(&mut self, mask: u16, page: usize, in_page: usize, val: u32) {
        let in_page = in_page & !3;
        let le = val.to_le_bytes();
        let mut m = mask;
        while m != 0 {
            let b = m.trailing_zeros() as usize;
            m &= m - 1;
            let idx = BANK_OFFSETS[b]
                + (((page - self.bank_start_page[b] as usize) << VRAM_PAGE_SHIFT) | in_page);
            self.vram[idx..idx + 4].copy_from_slice(&le);
            self.note_bank_write(b);
        }
    }

    /// Resolves an ARM9 VRAM address (`0x0600_0000..0x06FF_FFFF`) into `(bank_mask, page, in_page)`.
    #[inline]
    fn decode_arm9_vram(&self, addr: u32) -> (u16, usize, usize) {
        let region = (addr >> 20) & 0x0F;
        match region {
            // Engine A BG (`0x0600_0000..0x061F_FFFF`, 512 KiB mirror)
            0x0 | 0x1 => {
                let off = (addr as usize) & 0x7_FFFF;
                let page = off >> VRAM_PAGE_SHIFT;
                (self.bg_a_pages[page], page, off & VRAM_PAGE_MASK)
            }
            // Engine B BG (`0x0620_0000..0x063F_FFFF`, 128 KiB mirror)
            0x2 | 0x3 => {
                let off = (addr as usize) & 0x1_FFFF;
                let page = off >> VRAM_PAGE_SHIFT;
                (self.bg_b_pages[page], page, off & VRAM_PAGE_MASK)
            }
            // Engine A OBJ (`0x0640_0000..0x065F_FFFF`, 256 KiB mirror)
            0x4 | 0x5 => {
                let off = (addr as usize) & 0x3_FFFF;
                let page = off >> VRAM_PAGE_SHIFT;
                (self.obj_a_pages[page], page, off & VRAM_PAGE_MASK)
            }
            // Engine B OBJ (`0x0660_0000..0x067F_FFFF`, 128 KiB mirror)
            0x6 | 0x7 => {
                let off = (addr as usize) & 0x1_FFFF;
                let page = off >> VRAM_PAGE_SHIFT;
                (self.obj_b_pages[page], page, off & VRAM_PAGE_MASK)
            }
            // LCDC (`0x0680_0000..0x068A_3FFF`, mirrored every 1 MiB)
            _ => {
                let off = (addr as usize) & 0xF_FFFF;
                let page = off >> VRAM_PAGE_SHIFT;
                if page < self.lcdc_pages.len() {
                    (self.lcdc_pages[page], page, off & VRAM_PAGE_MASK)
                } else {
                    (0, 0, 0)
                }
            }
        }
    }

    // ---- ARM9 VRAM Bus Accessors (`0x0600_0000..0x06FF_FFFF`) ----

    #[inline]
    pub fn arm9_read8(&self, addr: u32) -> u8 {
        let (mask, page, in_page) = self.decode_arm9_vram(addr);
        self.read_u8_masked(mask, page, in_page)
    }

    #[inline]
    pub fn arm9_read16(&self, addr: u32) -> u16 {
        let (mask, page, in_page) = self.decode_arm9_vram(addr);
        self.read_u16_masked(mask, page, in_page)
    }

    #[inline]
    pub fn arm9_read32(&self, addr: u32) -> u32 {
        let (mask, page, in_page) = self.decode_arm9_vram(addr);
        self.read_u32_masked(mask, page, in_page)
    }

    /// ARM9 8-bit VRAM writes are ignored by NDS hardware (kept as a no-op).
    #[inline]
    pub fn arm9_write8(&mut self, _addr: u32, _val: u8) {}

    #[inline]
    pub fn arm9_write16(&mut self, addr: u32, val: u16) {
        let (mask, page, in_page) = self.decode_arm9_vram(addr);
        self.write_u16_masked(mask, page, in_page, val);
    }

    #[inline]
    pub fn arm9_write32(&mut self, addr: u32, val: u32) {
        let (mask, page, in_page) = self.decode_arm9_vram(addr);
        self.write_u32_masked(mask, page, in_page, val);
    }

    // ---- ARM7 VRAM WRAM Bus Accessors (`0x0600_0000..0x0603_FFFF`, 256 KiB mirror) ----

    #[inline]
    pub fn arm7_read8(&self, addr: u32) -> u8 {
        let off = (addr as usize) & 0x3_FFFF;
        let page = off >> VRAM_PAGE_SHIFT;
        self.read_u8_masked(self.arm7_pages[page], page, off & VRAM_PAGE_MASK)
    }

    #[inline]
    pub fn arm7_read16(&self, addr: u32) -> u16 {
        let off = (addr as usize) & 0x3_FFFF;
        let page = off >> VRAM_PAGE_SHIFT;
        self.read_u16_masked(self.arm7_pages[page], page, off & VRAM_PAGE_MASK)
    }

    #[inline]
    pub fn arm7_read32(&self, addr: u32) -> u32 {
        let off = (addr as usize) & 0x3_FFFF;
        let page = off >> VRAM_PAGE_SHIFT;
        self.read_u32_masked(self.arm7_pages[page], page, off & VRAM_PAGE_MASK)
    }

    /// ARM7 VRAM WRAM supports 8-bit, 16-bit, and 32-bit writes.
    #[inline]
    pub fn arm7_write8(&mut self, addr: u32, val: u8) {
        let off = (addr as usize) & 0x3_FFFF;
        let page = off >> VRAM_PAGE_SHIFT;
        self.write_u8_masked(self.arm7_pages[page], page, off & VRAM_PAGE_MASK, val);
    }

    #[inline]
    pub fn arm7_write16(&mut self, addr: u32, val: u16) {
        let off = (addr as usize) & 0x3_FFFF;
        let page = off >> VRAM_PAGE_SHIFT;
        self.write_u16_masked(self.arm7_pages[page], page, off & VRAM_PAGE_MASK, val);
    }

    #[inline]
    pub fn arm7_write32(&mut self, addr: u32, val: u32) {
        let off = (addr as usize) & 0x3_FFFF;
        let page = off >> VRAM_PAGE_SHIFT;
        self.write_u32_masked(self.arm7_pages[page], page, off & VRAM_PAGE_MASK, val);
    }

    // ---- Fast 2D Engine A / B & Extended Palette Accessors ----

    #[inline]
    pub fn read_bg_u8(&self, engine_b: bool, offset: usize) -> u8 {
        if !engine_b {
            let off = offset & 0x7_FFFF;
            let page = off >> VRAM_PAGE_SHIFT;
            self.read_u8_masked(self.bg_a_pages[page], page, off & VRAM_PAGE_MASK)
        } else {
            let off = offset & 0x1_FFFF;
            let page = off >> VRAM_PAGE_SHIFT;
            self.read_u8_masked(self.bg_b_pages[page], page, off & VRAM_PAGE_MASK)
        }
    }

    #[inline]
    pub fn read_bg_u16(&self, engine_b: bool, offset: usize) -> u16 {
        if !engine_b {
            let off = offset & 0x7_FFFF;
            let page = off >> VRAM_PAGE_SHIFT;
            self.read_u16_masked(self.bg_a_pages[page], page, off & VRAM_PAGE_MASK)
        } else {
            let off = offset & 0x1_FFFF;
            let page = off >> VRAM_PAGE_SHIFT;
            self.read_u16_masked(self.bg_b_pages[page], page, off & VRAM_PAGE_MASK)
        }
    }

    #[inline]
    pub fn read_obj_u8(&self, engine_b: bool, offset: usize) -> u8 {
        if !engine_b {
            let off = offset & 0x3_FFFF;
            let page = off >> VRAM_PAGE_SHIFT;
            self.read_u8_masked(self.obj_a_pages[page], page, off & VRAM_PAGE_MASK)
        } else {
            let off = offset & 0x1_FFFF;
            let page = off >> VRAM_PAGE_SHIFT;
            self.read_u8_masked(self.obj_b_pages[page], page, off & VRAM_PAGE_MASK)
        }
    }

    #[inline]
    pub fn read_obj_u16(&self, engine_b: bool, offset: usize) -> u16 {
        if !engine_b {
            let off = offset & 0x3_FFFF;
            let page = off >> VRAM_PAGE_SHIFT;
            self.read_u16_masked(self.obj_a_pages[page], page, off & VRAM_PAGE_MASK)
        } else {
            let off = offset & 0x1_FFFF;
            let page = off >> VRAM_PAGE_SHIFT;
            self.read_u16_masked(self.obj_b_pages[page], page, off & VRAM_PAGE_MASK)
        }
    }

    /// Reads an RGB555 entry from BG Extended Palette (`slot` in `0..4`, `pal` in `0..16`, `idx` in `0..256`).
    #[inline]
    pub fn read_bg_ext_pal(&self, engine_b: bool, slot: usize, pal: usize, idx: usize) -> u16 {
        let off = ((slot & 3) * 0x2000) + ((pal & 15) * 512) + ((idx & 255) * 2);
        let page = off >> VRAM_PAGE_SHIFT;
        let mask = if !engine_b {
            self.bg_ext_a_pages[page]
        } else {
            self.bg_ext_b_pages[page]
        };
        self.read_u16_masked(mask, page, off & VRAM_PAGE_MASK)
    }

    /// Reads an RGB555 entry from OBJ Extended Palette (`pal` in `0..16`, `idx` in `0..256`).
    #[inline]
    pub fn read_obj_ext_pal(&self, engine_b: bool, pal: usize, idx: usize) -> u16 {
        let off = ((pal & 15) * 512) + ((idx & 255) * 2);
        let mask = if !engine_b {
            self.obj_ext_a_mask
        } else {
            self.obj_ext_b_mask
        };
        self.read_u16_masked(mask, 0, off)
    }

    // ---- Fast 3D Texture & Texture Palette Accessors ----

    #[inline]
    pub fn read_tex_u8(&self, offset: usize) -> u8 {
        let off = offset & 0x7_FFFF;
        let page = off >> VRAM_PAGE_SHIFT;
        self.read_u8_masked(self.tex_pages[page], page, off & VRAM_PAGE_MASK)
    }

    #[inline]
    pub fn read_tex_u16(&self, offset: usize) -> u16 {
        let off = offset & 0x7_FFFF;
        let page = off >> VRAM_PAGE_SHIFT;
        self.read_u16_masked(self.tex_pages[page], page, off & VRAM_PAGE_MASK)
    }

    #[inline]
    pub fn read_tex_u32(&self, offset: usize) -> u32 {
        let off = offset & 0x7_FFFF;
        let page = off >> VRAM_PAGE_SHIFT;
        self.read_u32_masked(self.tex_pages[page], page, off & VRAM_PAGE_MASK)
    }

    #[inline]
    pub fn read_tex_pal_u16(&self, offset: usize) -> u16 {
        let off = offset & 0x1_FFFF;
        let page = off >> VRAM_PAGE_SHIFT;
        if page < self.tex_pal_pages.len() {
            self.read_u16_masked(self.tex_pal_pages[page], page, off & VRAM_PAGE_MASK)
        } else {
            0
        }
    }

    // ---- Palette RAM (`0x0500_0000..0x0500_07FF`) & OAM (`0x0700_0000..0x0700_07FF`) ----

    #[inline]
    pub fn read_palette_u8(&self, offset: usize) -> u8 {
        self.palette_ram[offset & (PALETTE_RAM_BYTES - 1)]
    }

    #[inline]
    pub fn read_palette_u16(&self, offset: usize) -> u16 {
        let off = offset & (PALETTE_RAM_BYTES - 1) & !1;
        u16::from_le_bytes([self.palette_ram[off], self.palette_ram[off + 1]])
    }

    #[inline]
    pub fn read_palette_u32(&self, offset: usize) -> u32 {
        let off = offset & (PALETTE_RAM_BYTES - 1) & !3;
        u32::from_le_bytes([
            self.palette_ram[off],
            self.palette_ram[off + 1],
            self.palette_ram[off + 2],
            self.palette_ram[off + 3],
        ])
    }

    #[inline]
    pub fn write_palette_u16(&mut self, offset: usize, val: u16) {
        let off = offset & (PALETTE_RAM_BYTES - 1) & !1;
        let le = val.to_le_bytes();
        self.palette_ram[off] = le[0];
        self.palette_ram[off + 1] = le[1];
    }

    #[inline]
    pub fn write_palette_u32(&mut self, offset: usize, val: u32) {
        let off = offset & (PALETTE_RAM_BYTES - 1) & !3;
        self.palette_ram[off..off + 4].copy_from_slice(&val.to_le_bytes());
    }

    #[inline]
    pub fn read_oam_u8(&self, offset: usize) -> u8 {
        self.oam[offset & (OAM_BYTES - 1)]
    }

    #[inline]
    pub fn read_oam_u16(&self, offset: usize) -> u16 {
        let off = offset & (OAM_BYTES - 1) & !1;
        u16::from_le_bytes([self.oam[off], self.oam[off + 1]])
    }

    #[inline]
    pub fn read_oam_u32(&self, offset: usize) -> u32 {
        let off = offset & (OAM_BYTES - 1) & !3;
        u32::from_le_bytes([
            self.oam[off],
            self.oam[off + 1],
            self.oam[off + 2],
            self.oam[off + 3],
        ])
    }

    #[inline]
    pub fn write_oam_u16(&mut self, offset: usize, val: u16) {
        let off = offset & (OAM_BYTES - 1) & !1;
        let le = val.to_le_bytes();
        self.oam[off] = le[0];
        self.oam[off + 1] = le[1];
    }

    #[inline]
    pub fn write_oam_u32(&mut self, offset: usize, val: u32) {
        let off = offset & (OAM_BYTES - 1) & !3;
        self.oam[off..off + 4].copy_from_slice(&val.to_le_bytes());
    }

    // ---- Flat Raw Storage Accessors (for Fast SaveState & DebugInspector) ----

    #[inline]
    pub fn vram_bytes(&self) -> &[u8] {
        &self.vram
    }

    #[inline]
    pub fn vram_bytes_mut(&mut self) -> &mut [u8] {
        self.bump_all_epochs();
        &mut self.vram
    }

    #[inline]
    pub fn palette_bytes(&self) -> &[u8] {
        &self.palette_ram
    }

    #[inline]
    pub fn palette_bytes_mut(&mut self) -> &mut [u8] {
        &mut self.palette_ram
    }

    #[inline]
    pub fn oam_bytes(&self) -> &[u8] {
        &self.oam
    }

    #[inline]
    pub fn oam_bytes_mut(&mut self) -> &mut [u8] {
        &mut self.oam
    }

    #[inline]
    pub const fn vramcnt_raw(&self) -> &[u8; VRAM_BANK_COUNT] {
        &self.vramcnt
    }

    /// Restores raw VRAM/Palette/OAM/VRAMCNT byte slices in place (zero extra Vec allocations).
    pub fn restore_raw(
        &mut self,
        vramcnt: [u8; VRAM_BANK_COUNT],
        vram: &[u8],
        palette: &[u8],
        oam: &[u8],
    ) {
        self.vramcnt = vramcnt;
        self.vram.copy_from_slice(&vram[..VRAM_TOTAL_BYTES]);
        self.palette_ram
            .copy_from_slice(&palette[..PALETTE_RAM_BYTES]);
        self.oam.copy_from_slice(&oam[..OAM_BYTES]);
        self.rebuild_tables();
        self.bump_all_epochs();
    }
}

#[inline]
fn mark_pages(table: &mut [u16], start: usize, count: usize, bit: u16) {
    let end = (start + count).min(table.len());
    for entry in &mut table[start..end] {
        *entry |= bit;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vram_total_size_and_all_banks_routing() {
        let sum: usize = BANK_SIZES.iter().sum();
        assert_eq!(sum, VRAM_TOTAL_BYTES);
        assert_eq!(VRAM_TOTAL_BYTES, 671_744);

        let mut vram = NdsVram::new();

        // 1. Bank A -> LCDC, write RGB555 pixel, remap to Engine A BG slot 1 (0x0602_0000)
        vram.write_vramcnt(bank::A, 0x80); // LCDC
        assert!(vram.is_bank_lcdc(bank::A));
        vram.arm9_write16(0x0680_0004, 0x1234);
        assert_eq!(vram.arm9_read16(0x0680_0004), 0x1234);

        vram.write_vramcnt(bank::A, 0x80 | 0x01 | (1 << 3)); // Engine A BG, OFS=1
        assert!(!vram.is_bank_lcdc(bank::A));
        assert_eq!(vram.arm9_read16(0x0602_0004), 0x1234);
        assert_eq!(vram.read_bg_u16(false, 0x20004), 0x1234);

        // 2. Bank B -> 3D Texture Slot 2 (0x40000..0x5FFFF)
        vram.write_vramcnt(bank::B, 0x80); // LCDC
        vram.arm9_write32(0x0682_0010, 0xCAFE_BABE);
        vram.write_vramcnt(bank::B, 0x80 | 0x03 | (2 << 3)); // 3D Tex slot 2
        assert_eq!(vram.read_tex_u32(0x40010), 0xCAFE_BABE);

        // 3. Bank C -> ARM7 WRAM slot 0 (`0x0600_0000`) & VRAMSTAT
        vram.write_vramcnt(bank::C, 0x80 | 0x02); // ARM7 WRAM OFS=0
        assert_eq!(vram.read_vramstat(), 0x01);
        vram.arm7_write8(0x0600_0007, 0xA5);
        assert_eq!(vram.arm7_read8(0x0600_0007), 0xA5);

        // 4. Bank D -> Engine B OBJ (`0x0660_0000`) & ARM7 WRAM slot 1
        vram.write_vramcnt(bank::D, 0x80 | 0x04); // Engine B OBJ
        vram.arm9_write16(0x0660_0020, 0x5678);
        assert_eq!(vram.read_obj_u16(true, 0x20), 0x5678);
        vram.write_vramcnt(bank::D, 0x80 | 0x02 | (1 << 3)); // ARM7 WRAM OFS=1
        assert_eq!(vram.read_vramstat(), 0x03);
        assert_eq!(vram.arm7_read16(0x0602_0020), 0x5678);

        // 5. Bank E -> 3D Texture Palette Slots 0..3 & Engine A BG ExtPal
        vram.write_vramcnt(bank::E, 0x80); // LCDC
        vram.arm9_write16(0x0688_0002, 0x7FFF);
        vram.write_vramcnt(bank::E, 0x80 | 0x03); // 3D Tex Pal 0..3
        assert_eq!(vram.read_tex_pal_u16(0x0002), 0x7FFF);
        vram.write_vramcnt(bank::E, 0x80 | 0x04); // Engine A BG ExtPal
        assert_eq!(vram.read_bg_ext_pal(false, 0, 0, 1), 0x7FFF);

        // 6. Bank F -> 3D Tex Pal slot 5 (OFS=3) & Engine A OBJ ExtPal (MST=5)
        vram.write_vramcnt(bank::F, 0x80); // LCDC
        vram.arm9_write16(0x0689_0004, 0x03E0);
        vram.write_vramcnt(bank::F, 0x80 | 0x03 | (3 << 3)); // Tex Pal slot 5 (0x14000)
        assert_eq!(vram.read_tex_pal_u16(0x14004), 0x03E0);
        vram.write_vramcnt(bank::F, 0x80 | 0x05); // Engine A OBJ ExtPal
        assert_eq!(vram.read_obj_ext_pal(false, 0, 2), 0x03E0);

        // 7. Bank G -> Engine A BG offset +0x14000 (OFS=3)
        vram.write_vramcnt(bank::G, 0x80 | 0x01 | (3 << 3));
        vram.arm9_write16(0x0601_4008, 0x001F);
        assert_eq!(vram.read_bg_u16(false, 0x14008), 0x001F);

        // 8. Bank H -> Engine B BG (`0x0620_0000`) & Bank I -> Engine B BG (`0x0620_8000`) & OBJ ExtPal
        vram.write_vramcnt(bank::H, 0x80 | 0x01);
        vram.arm9_write16(0x0620_0006, 0x7C00);
        assert_eq!(vram.read_bg_u16(true, 0x0006), 0x7C00);
        vram.write_vramcnt(bank::I, 0x80 | 0x01);
        vram.arm9_write16(0x0620_800A, 0x4210);
        assert_eq!(vram.read_bg_u16(true, 0x800A), 0x4210);
        vram.write_vramcnt(bank::I, 0x80 | 0x03); // Engine B OBJ ExtPal
        assert_eq!(vram.read_obj_ext_pal(true, 0, 5), 0x4210);

        // 9. Async capture readback injection into Bank A
        vram.inject_capture_readback(bank::A, 0, &[0x801F, 0x83E0]);
        assert_eq!(vram.bank_slice(bank::A)[0..4], [0x1F, 0x80, 0xE0, 0x83]);

        // 10. Palette RAM & OAM + serde SaveState round-trip
        vram.write_palette_u16(0x0004, 0x7FFF);
        vram.write_oam_u32(0x0000, 0x1122_3344);
        assert_eq!(vram.read_palette_u16(0x0004), 0x7FFF);
        assert_eq!(vram.read_oam_u32(0x0000), 0x1122_3344);

        let snap = vram.snapshot();
        let bytes = postcard::to_allocvec(&snap).unwrap();
        let decoded: VramSnapshot = postcard::from_bytes(&bytes).unwrap();
        let mut restored = NdsVram::new();
        restored.restore(decoded);
        assert_eq!(restored.read_tex_u32(0x40010), 0xCAFE_BABE);
        assert_eq!(restored.read_bg_u16(true, 0x0006), 0x7C00);
        assert_eq!(restored.read_palette_u16(0x0004), 0x7FFF);
        assert_eq!(restored.read_oam_u32(0x0000), 0x1122_3344);
    }
}
