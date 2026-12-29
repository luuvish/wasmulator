// SPDX-License-Identifier: MIT
//! SNES S-PPU1 / S-PPU2 register file (`$2100..=$213F`), latches, VRAM address translation,
//! hardware 16×8 signed multiplier (`$211B/$211C` -> `$2134..=$2136`), and serializable snapshot.

use serde::{Deserialize, Serialize};

use crate::profile::SnesRegion;

/// Sprite size table `(small_w, small_h, large_w, large_h)` indexed by `OBSEL` bits `7..=5`.
pub const OBJ_SIZES: [(u8, u8, u8, u8); 8] = [
    (8, 8, 16, 16),   // 0
    (8, 8, 32, 32),   // 1
    (8, 8, 64, 64),   // 2
    (16, 16, 32, 32), // 3
    (16, 16, 64, 64), // 4
    (32, 32, 64, 64), // 5
    (16, 32, 32, 64), // 6 (undocumented rectangular mode)
    (16, 32, 32, 32), // 7 (undocumented rectangular mode)
];

/// Sign-extends a 13-bit two's-complement value (`-4096..=4095`) into `i16`.
#[inline]
pub const fn sign_extend_13(raw: u16) -> i16 {
    let v = (raw & 0x1FFF) as i16;
    if (v & 0x1000) != 0 {
        v | !0x1FFF
    } else {
        v
    }
}

/// Complete serializable SNES PPU register, latch, counter, and status state.
///
/// Corresponds directly to the `"PPU"` WMLT SaveState section (separate from `"VRAM"`,
/// `"CGRAM"`, and `"OAM"`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PpuRegs {
    pub region: SnesRegion,

    // $2100 INIDISP
    pub inidisp: u8,
    // $2101 OBSEL
    pub obsel: u8,
    // $2102/$2103 OAMADDL/H
    pub oam_reload_addr: u16,
    pub oam_priority_rotation: bool,
    pub oam_addr: u16,
    pub oam_latch: u8,

    // $2105 BGMODE & $2106 MOSAIC
    pub bgmode: u8,
    pub mosaic: u8,
    pub mosaic_start_y: u16,

    // $2107..=$210A BG1SC..BG4SC
    pub bg_sc: [u8; 4],
    // $210B BG12NBA, $210C BG34NBA
    pub bg_nba: [u8; 2],

    // $210D..=$2114 BG1..4 HOFS/VOFS + shared PPU1 scroll latches
    pub bg_hofs: [u16; 4],
    pub bg_vofs: [u16; 4],
    pub bg_ofs_latch: u8,
    pub bg_hofs_latch: u8,

    // $2115..=$2119 VRAM control, address & prefetch buffer
    pub vmain: u8,
    pub vram_addr: u16,
    pub vram_prefetch: u16,

    // $211A..=$2120 Mode 7 registers + shared latch + 16×8 signed multiplier result
    pub m7sel: u8,
    pub m7a: i16,
    pub m7b: i16,
    pub m7c: i16,
    pub m7d: i16,
    pub m7x: i16,
    pub m7y: i16,
    pub m7_hofs: i16,
    pub m7_vofs: i16,
    pub m7_latch: u8,
    pub mpy_result: i32,

    // $2121/$2122 CGRAM address & latch
    pub cgram_addr: u16,
    pub cgram_latch: u8,

    // $2123..=$212B Dual clip windows
    pub w12sel: u8,
    pub w34sel: u8,
    pub wobjsel: u8,
    pub wh0: u8,
    pub wh1: u8,
    pub wh2: u8,
    pub wh3: u8,
    pub wbglog: u8,
    pub wobjlog: u8,

    // $212C..=$212F Main/Sub layer & window masks
    pub tm: u8,
    pub ts: u8,
    pub tmw: u8,
    pub tsw: u8,

    // $2130..=$2133 Color math, fixed color & SETINI
    pub cgwsel: u8,
    pub cgadsub: u8,
    pub fixed_r: u8,
    pub fixed_g: u8,
    pub fixed_b: u8,
    pub setini: u8,

    // Beam counters, H/V latches ($2137/$213C/$213D), status flags ($213E/$213F), MDR open bus
    pub h_counter: u16,
    pub v_counter: u16,
    pub h_latch: u16,
    pub v_latch: u16,
    pub ophct_high: bool,
    pub opvct_high: bool,
    pub hv_latched: bool,
    pub obj_range_over: bool,
    pub obj_time_over: bool,
    pub interlace_odd_field: bool,
    pub ppu1_mdr: u8,
    pub ppu2_mdr: u8,

    // Frame telemetry
    pub frame_count: u64,
    pub frame_hires: bool,
}

impl Default for PpuRegs {
    fn default() -> Self {
        Self::new(SnesRegion::Ntsc)
    }
}

impl PpuRegs {
    /// Creates power-on SNES PPU register state (forced blank enabled via `INIDISP = 0x80`).
    pub fn new(region: SnesRegion) -> Self {
        Self {
            region,
            inidisp: 0x80,
            obsel: 0,
            oam_reload_addr: 0,
            oam_priority_rotation: false,
            oam_addr: 0,
            oam_latch: 0,
            bgmode: 0,
            mosaic: 0,
            mosaic_start_y: 1,
            bg_sc: [0; 4],
            bg_nba: [0; 2],
            bg_hofs: [0; 4],
            bg_vofs: [0; 4],
            bg_ofs_latch: 0,
            bg_hofs_latch: 0,
            vmain: 0,
            vram_addr: 0,
            vram_prefetch: 0,
            m7sel: 0,
            m7a: 0,
            m7b: 0,
            m7c: 0,
            m7d: 0,
            m7x: 0,
            m7y: 0,
            m7_hofs: 0,
            m7_vofs: 0,
            m7_latch: 0,
            mpy_result: 0,
            cgram_addr: 0,
            cgram_latch: 0,
            w12sel: 0,
            w34sel: 0,
            wobjsel: 0,
            wh0: 0,
            wh1: 0,
            wh2: 0,
            wh3: 0,
            wbglog: 0,
            wobjlog: 0,
            tm: 0,
            ts: 0,
            tmw: 0,
            tsw: 0,
            cgwsel: 0,
            cgadsub: 0,
            fixed_r: 0,
            fixed_g: 0,
            fixed_b: 0,
            setini: 0,
            h_counter: 0,
            v_counter: 0,
            h_latch: 0x01FF,
            v_latch: 0x01FF,
            ophct_high: false,
            opvct_high: false,
            hv_latched: false,
            obj_range_over: false,
            obj_time_over: false,
            interlace_odd_field: false,
            ppu1_mdr: 0,
            ppu2_mdr: 0,
            frame_count: 0,
            frame_hires: false,
        }
    }

    #[inline]
    pub const fn forced_blank(&self) -> bool {
        (self.inidisp & 0x80) != 0
    }

    #[inline]
    pub const fn brightness(&self) -> u8 {
        self.inidisp & 0x0F
    }

    #[inline]
    pub const fn bg_mode(&self) -> u8 {
        self.bgmode & 0x07
    }

    #[inline]
    pub const fn bg3_priority(&self) -> bool {
        (self.bgmode & 0x08) != 0
    }

    #[inline]
    pub const fn bg_tile_large(&self, bg: usize) -> bool {
        (self.bgmode & (1u8 << (4 + bg))) != 0
    }

    #[inline]
    pub const fn mosaic_size(&self) -> u16 {
        ((self.mosaic >> 4) as u16) + 1
    }

    #[inline]
    pub const fn mosaic_enabled(&self, bg: usize) -> bool {
        (self.mosaic & (1u8 << bg)) != 0
    }

    /// Tilemap base word address (`0..32768`) for `bg` (`0..4`).
    #[inline]
    pub const fn bg_map_base_word(&self, bg: usize) -> u16 {
        ((self.bg_sc[bg] & 0xFC) as u16) << 8
    }

    /// Tilemap size mode (`0`=32×32, `1`=64×32, `2`=32×64, `3`=64×64).
    #[inline]
    pub const fn bg_map_size(&self, bg: usize) -> u8 {
        self.bg_sc[bg] & 0x03
    }

    /// Character (tile) base word address (`0..32768`) for `bg` (`0..4`).
    #[inline]
    pub const fn bg_chr_base_word(&self, bg: usize) -> u16 {
        let nibble = match bg {
            0 => self.bg_nba[0] & 0x0F,
            1 => (self.bg_nba[0] >> 4) & 0x0F,
            2 => self.bg_nba[1] & 0x0F,
            _ => (self.bg_nba[1] >> 4) & 0x0F,
        };
        (nibble as u16) << 12
    }

    /// Sprite `(width, height)` for `size_large` (`false` = small, `true` = large).
    #[inline]
    pub const fn obj_dimensions(&self, size_large: bool) -> (u8, u8) {
        let (sw, sh, lw, lh) = OBJ_SIZES[((self.obsel >> 5) & 0x07) as usize];
        if size_large {
            (lw, lh)
        } else {
            (sw, sh)
        }
    }

    #[inline]
    pub const fn obj_name_base_word(&self) -> u16 {
        ((self.obsel & 0x07) as u16) << 13
    }

    #[inline]
    pub const fn obj_name_gap_word(&self) -> u16 {
        ((((self.obsel >> 3) & 0x03) as u16) + 1) << 12
    }

    #[inline]
    pub const fn vram_inc_on_high(&self) -> bool {
        (self.vmain & 0x80) != 0
    }

    #[inline]
    pub const fn vram_inc_step(&self) -> u16 {
        match self.vmain & 0x03 {
            0 => 1,
            1 => 32,
            _ => 128,
        }
    }

    /// Applies `$2115` `VMAIN` bits `3..=2` VRAM address rotation to `vram_addr`.
    #[inline]
    pub const fn remapped_vram_word_addr(&self) -> u16 {
        let a = self.vram_addr & 0x7FFF;
        match (self.vmain >> 2) & 0x03 {
            0 => a,
            // 8-bit: aaaaaaa_aBBBccccc -> aaaaaaa_acccccBBB
            1 => (a & 0x7F00) | ((a & 0x00E0) >> 5) | ((a & 0x001F) << 3),
            // 9-bit: aaaaaa_aBBBcccccc -> aaaaaa_accccccBBB
            2 => (a & 0x7E00) | ((a & 0x01C0) >> 6) | ((a & 0x003F) << 3),
            // 10-bit: aaaaa_aBBBccccccc -> aaaaa_acccccccBBB
            _ => (a & 0x7C00) | ((a & 0x0380) >> 7) | ((a & 0x007F) << 3),
        }
    }

    #[inline]
    pub const fn interlace(&self) -> bool {
        (self.setini & 0x01) != 0
    }

    #[inline]
    pub const fn obj_interlace(&self) -> bool {
        (self.setini & 0x02) != 0
    }

    #[inline]
    pub const fn overscan(&self) -> bool {
        (self.setini & 0x04) != 0
    }

    #[inline]
    pub const fn pseudo_hires(&self) -> bool {
        (self.setini & 0x08) != 0
    }

    #[inline]
    pub const fn extbg(&self) -> bool {
        (self.setini & 0x40) != 0
    }

    #[inline]
    pub const fn direct_color(&self) -> bool {
        (self.cgwsel & 0x01) != 0
    }

    #[inline]
    pub const fn add_subscreen(&self) -> bool {
        (self.cgwsel & 0x02) != 0
    }

    #[inline]
    pub const fn color_math_sub(&self) -> bool {
        (self.cgadsub & 0x80) != 0
    }

    #[inline]
    pub const fn color_math_half(&self) -> bool {
        (self.cgadsub & 0x40) != 0
    }

    #[inline]
    pub const fn visible_lines(&self) -> u16 {
        if self.overscan() {
            239
        } else {
            224
        }
    }

    /// Recomputes the 24-bit signed hardware product `M7A (16-bit) * M7B_high (8-bit)`.
    #[inline]
    pub fn update_mpy(&mut self) {
        let factor_b = (self.m7b >> 8) as i8;
        self.mpy_result = i32::from(self.m7a) * i32::from(factor_b);
    }

    /// Handles a `$210D..=$2114` BG scroll write with authentic dual-latch semantics.
    ///
    /// `$210D` (`BG1HOFS`) and `$210E` (`BG1VOFS`) simultaneously update Mode 7 scroll
    /// (`m7_hofs` / `m7_vofs`) via the separate `m7_latch`.
    pub fn write_bg_scroll(&mut self, reg: u8, val: u8) {
        let bg = usize::from((reg - 0x0D) >> 1);
        let is_vofs = ((reg - 0x0D) & 1) != 0;
        if is_vofs {
            self.bg_vofs[bg] = ((u16::from(val) << 8) | u16::from(self.bg_ofs_latch)) & 0x03FF;
            self.bg_ofs_latch = val;
            if bg == 0 {
                let raw = (u16::from(val) << 8) | u16::from(self.m7_latch);
                self.m7_vofs = sign_extend_13(raw);
                self.m7_latch = val;
            }
        } else {
            // Exact S-PPU1 quirk:
            // BGnHOFS = (val << 8) | (bg_ofs_latch & !7) | (bg_hofs_latch & 7)
            let combined = (u16::from(val) << 8)
                | u16::from(self.bg_ofs_latch & !0x07)
                | u16::from(self.bg_hofs_latch & 0x07);
            self.bg_hofs[bg] = combined & 0x03FF;
            self.bg_ofs_latch = val;
            self.bg_hofs_latch = val;
            if bg == 0 {
                let raw = (u16::from(val) << 8) | u16::from(self.m7_latch);
                self.m7_hofs = sign_extend_13(raw);
                self.m7_latch = val;
            }
        }
    }

    /// Latches the current H/V beam coordinates (`$2137` `SLHV` or `$4201` WRIO latch).
    #[inline]
    pub fn latch_hv(&mut self) {
        self.h_latch = self.h_counter & 0x01FF;
        self.v_latch = self.v_counter & 0x01FF;
        self.hv_latched = true;
    }
}
