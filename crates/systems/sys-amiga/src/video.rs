// SPDX-License-Identifier: MIT
//! Clean-room Denise (OCS/ECS) & Lisa (AGA) scanline video engine:
//! - Up to **6 bitplanes (OCS/ECS)** and **8 bitplanes (AGA)** with sub-pixel horizontal scroll (`BPLCON1`)
//! - **Dual Playfield** (`3+3` OCS / `4+4` AGA, `PF2PRI`, `PF2OF`), **Extra-Half-Brite (EHB, 64 colors)**,
//!   **HAM6 (`4,096` colors)**, and **HAM8 (`262,144` colors)**
//! - **8 Hardware Sprites (`SPR0..SPR7`)**: 16px (OCS/ECS), 16/32/64px (AGA `FMODE`), attached
//!   16-color sprite pairs, `BPLCON2` sprite-vs-playfield priority, and `CLXCON`/`CLXDAT` collisions
//! - **Palettes**: 12-bit 32-entry OCS/ECS (`COLOR00..COLOR31`) and **24-bit 256-entry AGA** (`BPLCON3`
//!   8 banks + `LOCT` high/low nibbles)
//! - Progressive & interlaced (`320×256`/`320×200` .. `640×512`) with **Weave** and **Bob** deinterlacing.

use serde::{Deserialize, Serialize};
use wasmulator_core_api::InterlaceField;

use crate::profile::{
    AmigaDeinterlaceMode, AmigaRegion, AMIGA_DISPLAY_MAX_HEIGHT, AMIGA_DISPLAY_MAX_WIDTH,
};

/// Visible scanline vertical start (`DIWSTRT` default `0x2C` = line 44).
pub const AMIGA_VISIBLE_VSTART: u16 = 44;
/// Standard horizontal display start in LoRes color-clock coordinates (`DIWSTRT` default `0x81` = 129).
pub const AMIGA_VISIBLE_HSTART: u16 = 0x81;

/// Single hardware sprite channel (`SPR0..SPR7`) state.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct AmigaSprite {
    pub pt: u32,
    pub pos: u16,
    pub ctl: u16,
    /// Up to 64-bit plane A & plane B pixel shift data (MSB = leftmost pixel).
    pub data_a: u64,
    pub data_b: u64,
    pub armed: bool,
    pub dma_active: bool,
}

impl AmigaSprite {
    #[inline]
    pub const fn vstart(&self) -> u16 {
        ((self.pos >> 8) & 0xFF) | ((self.ctl & 0x0004) << 6) | ((self.ctl & 0x0040) << 3)
    }

    #[inline]
    pub const fn vstop(&self) -> u16 {
        ((self.ctl >> 8) & 0xFF) | ((self.ctl & 0x0002) << 7) | ((self.ctl & 0x0020) << 4)
    }

    #[inline]
    pub const fn hstart_lores(&self) -> u16 {
        ((self.pos & 0x00FF) << 1) | (self.ctl & 0x0001)
    }

    #[inline]
    pub const fn attached(&self) -> bool {
        (self.ctl & 0x0080) != 0
    }
}

/// Deterministic serializable snapshot of Denise/Lisa registers & 256-entry 24-bit RGB palette.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct AmigaVideoSaveState {
    pub is_aga: bool,
    pub region: AmigaRegion,
    pub deinterlace: AmigaDeinterlaceMode,
    pub diwstrt: u16,
    pub diwstop: u16,
    pub diwhigh: u16,
    pub diwhigh_written: bool,
    pub ddfstrt: u16,
    pub ddfstop: u16,
    pub bplpt: [u32; 8],
    pub bplcon0: u16,
    pub bplcon1: u16,
    pub bplcon2: u16,
    pub bplcon3: u16,
    pub bplcon4: u16,
    pub fmode: u16,
    pub bpl1mod: i16,
    pub bpl2mod: i16,
    pub bpldat: [u16; 8],
    pub clxcon: u16,
    pub clxcon2: u16,
    pub clxdat: u16,
    pub sprites: [AmigaSprite; 8],
    pub palette_r: Vec<u8>,
    pub palette_g: Vec<u8>,
    pub palette_b: Vec<u8>,
    pub long_frame: bool,
    pub active_width: u16,
    pub active_height: u16,
    pub frame_was_hires: bool,
    pub frame_was_lace: bool,
}

/// Clean-room Denise (OCS/ECS) & Lisa (AGA) scanline renderer.
pub struct AmigaVideo {
    pub is_aga: bool,
    pub region: AmigaRegion,
    pub deinterlace: AmigaDeinterlaceMode,

    pub diwstrt: u16,
    pub diwstop: u16,
    pub diwhigh: u16,
    pub diwhigh_written: bool,
    pub ddfstrt: u16,
    pub ddfstop: u16,

    pub bplpt: [u32; 8],
    pub bplcon0: u16,
    pub bplcon1: u16,
    pub bplcon2: u16,
    pub bplcon3: u16,
    pub bplcon4: u16,
    pub fmode: u16,
    pub bpl1mod: i16,
    pub bpl2mod: i16,
    pub bpldat: [u16; 8],

    pub clxcon: u16,
    pub clxcon2: u16,
    pub clxdat: u16,

    pub sprites: [AmigaSprite; 8],

    /// Full 256-entry 24-bit RGB palette (`0..32` active on OCS/ECS; `0..256` on AGA).
    pub palette_r: [u8; 256],
    pub palette_g: [u8; 256],
    pub palette_b: [u8; 256],

    /// Interlace long/short frame parity (`VPOSR bit 15 LOF`).
    pub long_frame: bool,
    /// Active presented framebuffer resolution for the current frame.
    pub active_width: u16,
    pub active_height: u16,
    pub frame_was_hires: bool,
    pub frame_was_lace: bool,

    /// Reusable packed RGBA8888 output framebuffer (max `640 × 512 × 4 = 1,310,720` B).
    framebuffer: Vec<u8>,
    /// Per-scanline scratch bitplane buffer (`8` planes × `80` bytes = `640` bytes, zero alloc).
    line_planes: [[u8; 96]; 8],
}

impl AmigaVideo {
    pub fn new(is_aga: bool, region: AmigaRegion, deinterlace: AmigaDeinterlaceMode) -> Self {
        let mut s = Self {
            is_aga,
            region,
            deinterlace,
            diwstrt: 0x2C81,
            diwstop: if matches!(region, AmigaRegion::Pal) {
                0x2CC1
            } else {
                0xF4C1
            },
            diwhigh: 0,
            diwhigh_written: false,
            ddfstrt: 0x0038,
            ddfstop: 0x00D0,
            bplpt: [0; 8],
            bplcon0: 0x0200, // COLOR bit set
            bplcon1: 0,
            bplcon2: 0x0024, // Standard sprite priority above playfields
            bplcon3: 0x0C00, // AGA default: PF2OF = 3 (+8 offset), bank 0, LOCT 0
            bplcon4: 0x0011, // AGA default: ESPRM=1, OSPRM=1 (palette 16..31)
            fmode: 0,
            bpl1mod: 0,
            bpl2mod: 0,
            bpldat: [0; 8],
            clxcon: 0,
            clxcon2: 0,
            clxdat: 0,
            sprites: [AmigaSprite::default(); 8],
            palette_r: [0; 256],
            palette_g: [0; 256],
            palette_b: [0; 256],
            long_frame: true,
            active_width: 320,
            active_height: region.visible_lores_height(),
            frame_was_hires: false,
            frame_was_lace: false,
            framebuffer: vec![
                0u8;
                (AMIGA_DISPLAY_MAX_WIDTH as usize)
                    * (AMIGA_DISPLAY_MAX_HEIGHT as usize)
                    * 4
            ],
            line_planes: [[0; 96]; 8],
        };
        s.reset();
        s
    }

    pub fn reset(&mut self) {
        self.diwstrt = 0x2C81;
        self.diwstop = if matches!(self.region, AmigaRegion::Pal) {
            0x2CC1
        } else {
            0xF4C1
        };
        self.diwhigh = 0;
        self.diwhigh_written = false;
        self.ddfstrt = 0x0038;
        self.ddfstop = 0x00D0;
        self.bplpt = [0; 8];
        self.bplcon0 = 0x0200;
        self.bplcon1 = 0;
        self.bplcon2 = 0x0024;
        self.bplcon3 = 0x0C00;
        self.bplcon4 = 0x0011;
        self.fmode = 0;
        self.bpl1mod = 0;
        self.bpl2mod = 0;
        self.bpldat = [0; 8];
        self.clxcon = 0;
        self.clxcon2 = 0;
        self.clxdat = 0;
        self.sprites = [AmigaSprite::default(); 8];
        self.palette_r.fill(0);
        self.palette_g.fill(0);
        self.palette_b.fill(0);
        self.long_frame = true;
        self.active_width = 320;
        self.active_height = self.region.visible_lores_height();
        self.frame_was_hires = false;
        self.frame_was_lace = false;
        self.framebuffer.fill(0);
    }

    /// Number of active bitplanes decoded from `BPLCON0` (`0..=6` OCS/ECS, `0..=8` AGA).
    #[inline]
    pub const fn active_bitplanes(&self) -> usize {
        let low = ((self.bplcon0 >> 12) & 0x07) as usize;
        if self.is_aga && (self.bplcon0 & 0x0010) != 0 {
            // AGA BPU3 (bit 4) set: 8 bitplanes (when low == 0 -> 8)
            if low == 0 {
                8
            } else {
                low
            }
        } else if low > 6 {
            6
        } else {
            low
        }
    }

    #[inline]
    pub const fn is_hires(&self) -> bool {
        (self.bplcon0 & 0x8000) != 0 || (self.bplcon0 & 0x0040) != 0
    }

    #[inline]
    pub const fn is_lace(&self) -> bool {
        (self.bplcon0 & 0x0004) != 0
    }

    #[inline]
    pub const fn is_ham(&self) -> bool {
        (self.bplcon0 & 0x0800) != 0
    }

    #[inline]
    pub const fn is_dpf(&self) -> bool {
        (self.bplcon0 & 0x0400) != 0
    }

    /// AGA `BPLCON3` Dual Playfield 2 palette offset (`PF2OF` bits 12..10).
    #[inline]
    const fn aga_pf2_offset(&self) -> usize {
        match (self.bplcon3 >> 10) & 0x07 {
            0 => 0,
            1 => 2,
            2 => 4,
            3 => 8,
            4 => 16,
            5 => 32,
            6 => 64,
            _ => 128,
        }
    }

    /// AGA `FMODE` sprite pixel width (`16`, `32`, or `64` px).
    #[inline]
    const fn sprite_width_px(&self) -> usize {
        if !self.is_aga {
            return 16;
        }
        match (self.fmode >> 2) & 0x03 {
            0 => 16,
            1 | 2 => 32,
            _ => 64,
        }
    }

    /// Active display window `(vstart, vstop, hstart, hstop)` in Amiga beam coordinates.
    #[inline]
    fn display_window(&self) -> (u16, u16, u16, u16) {
        let mut vstart = (self.diwstrt >> 8) & 0xFF;
        let mut vstop = (self.diwstop >> 8) & 0xFF;
        let mut hstart = self.diwstrt & 0xFF;
        let mut hstop = (self.diwstop & 0xFF) | 0x0100;

        if self.diwhigh_written {
            vstart |= (self.diwhigh & 0x0007) << 8;
            vstop |= ((self.diwhigh >> 8) & 0x0007) << 8;
            hstart |= (self.diwhigh & 0x0020) << 3;
            hstop = (self.diwstop & 0xFF) | (((self.diwhigh >> 13) & 1) << 8);
        } else if (vstop & 0x80) == 0 {
            vstop |= 0x0100;
        }
        (vstart, vstop, hstart, hstop)
    }

    /// Writes a Denise/Lisa register (`reg` in `$08E..$1FC`).
    pub fn write_reg(&mut self, reg: u16, val: u16, chip_mask: u32) {
        match reg {
            0x08E => {
                self.diwstrt = val;
                self.diwhigh_written = false;
            }
            0x090 => {
                self.diwstop = val;
                self.diwhigh_written = false;
            }
            0x092 => self.ddfstrt = val & 0x00FE,
            0x094 => self.ddfstop = val & 0x00FE,
            0x098 => self.clxcon = val,
            0x0E0..=0x0FE => {
                let idx = usize::from((reg - 0x0E0) >> 2);
                if idx < 8 {
                    if (reg & 2) == 0 {
                        self.bplpt[idx] = ((self.bplpt[idx] & 0x0000_FFFF)
                            | ((u32::from(val) & 0x001F) << 16))
                            & chip_mask;
                    } else {
                        self.bplpt[idx] =
                            ((self.bplpt[idx] & 0x001F_0000) | u32::from(val & 0xFFFE)) & chip_mask;
                    }
                }
            }
            0x100 => {
                self.bplcon0 = val;
                if self.is_hires() {
                    self.frame_was_hires = true;
                }
                if self.is_lace() {
                    self.frame_was_lace = true;
                }
            }
            0x102 => self.bplcon1 = val,
            0x104 => self.bplcon2 = val,
            0x106 => {
                if self.is_aga {
                    self.bplcon3 = val;
                }
            }
            0x108 => self.bpl1mod = (val & 0xFFFE) as i16,
            0x10A => self.bpl2mod = (val & 0xFFFE) as i16,
            0x10C => {
                if self.is_aga {
                    self.bplcon4 = val;
                }
            }
            0x10E => {
                if self.is_aga {
                    self.clxcon2 = val;
                }
            }
            0x110..=0x11E => {
                let idx = usize::from((reg - 0x110) >> 1);
                if idx < 8 {
                    self.bpldat[idx] = val;
                }
            }
            0x120..=0x13E => {
                let idx = usize::from((reg - 0x120) >> 2);
                if idx < 8 {
                    if (reg & 2) == 0 {
                        self.sprites[idx].pt = ((self.sprites[idx].pt & 0x0000_FFFF)
                            | ((u32::from(val) & 0x001F) << 16))
                            & chip_mask;
                    } else {
                        self.sprites[idx].pt = ((self.sprites[idx].pt & 0x001F_0000)
                            | u32::from(val & 0xFFFE))
                            & chip_mask;
                    }
                }
            }
            0x140..=0x17E => {
                let idx = usize::from((reg - 0x140) >> 3);
                let sub = (reg - 0x140) & 7;
                if idx < 8 {
                    match sub {
                        0 => self.sprites[idx].pos = val,
                        2 => {
                            self.sprites[idx].ctl = val;
                            self.sprites[idx].armed = false;
                        }
                        4 => {
                            self.sprites[idx].data_a = u64::from(val) << 48;
                            self.sprites[idx].armed = true;
                        }
                        6 => {
                            self.sprites[idx].data_b = u64::from(val) << 48;
                        }
                        _ => {}
                    }
                }
            }
            0x180..=0x1BE => {
                let reg_idx = usize::from((reg - 0x180) >> 1);
                let r4 = ((val >> 8) & 0x0F) as u8;
                let g4 = ((val >> 4) & 0x0F) as u8;
                let b4 = (val & 0x0F) as u8;
                if self.is_aga {
                    let bank = usize::from((self.bplcon3 >> 13) & 0x07);
                    let pal_idx = (bank << 5) | reg_idx;
                    let loct = (self.bplcon3 & 0x0200) != 0;
                    if !loct {
                        // LOCT == 0: write high nibbles AND duplicate into low nibbles (OCS/ECS compat)
                        self.palette_r[pal_idx] = (r4 << 4) | r4;
                        self.palette_g[pal_idx] = (g4 << 4) | g4;
                        self.palette_b[pal_idx] = (b4 << 4) | b4;
                    } else {
                        // LOCT == 1: write low 4-bit nibbles for full 24-bit 16.7M RGB!
                        self.palette_r[pal_idx] = (self.palette_r[pal_idx] & 0xF0) | r4;
                        self.palette_g[pal_idx] = (self.palette_g[pal_idx] & 0xF0) | g4;
                        self.palette_b[pal_idx] = (self.palette_b[pal_idx] & 0xF0) | b4;
                    }
                } else {
                    self.palette_r[reg_idx] = (r4 << 4) | r4;
                    self.palette_g[reg_idx] = (g4 << 4) | g4;
                    self.palette_b[reg_idx] = (b4 << 4) | b4;
                }
            }
            0x1E4 => {
                self.diwhigh = val;
                self.diwhigh_written = true;
            }
            0x1FC if self.is_aga => {
                self.fmode = val;
            }
            _ => {}
        }
    }

    /// Reads and clears `CLXDAT` (`$00E`). Bit 15 is always 1 on Amiga hardware.
    #[inline]
    pub fn read_clxdat(&mut self) -> u16 {
        let v = self.clxdat | 0x8000;
        self.clxdat = 0;
        v
    }

    #[inline]
    fn read_chip_word(chip_ram: &[u8], addr: u32) -> u16 {
        let mask = chip_ram.len().saturating_sub(1);
        let a = ((addr as usize) & !1) & mask;
        if a + 1 < chip_ram.len() {
            u16::from_be_bytes([chip_ram[a], chip_ram[a + 1]])
        } else {
            0
        }
    }

    #[inline]
    fn read_chip_u64_msb(chip_ram: &[u8], addr: u32, width_px: usize) -> u64 {
        let w0 = u64::from(Self::read_chip_word(chip_ram, addr));
        match width_px {
            16 => w0 << 48,
            32 => {
                let w1 = u64::from(Self::read_chip_word(chip_ram, addr.wrapping_add(2)));
                (w0 << 48) | (w1 << 32)
            }
            _ => {
                let w1 = u64::from(Self::read_chip_word(chip_ram, addr.wrapping_add(2)));
                let w2 = u64::from(Self::read_chip_word(chip_ram, addr.wrapping_add(4)));
                let w3 = u64::from(Self::read_chip_word(chip_ram, addr.wrapping_add(6)));
                (w0 << 48) | (w1 << 32) | (w2 << 16) | w3
            }
        }
    }

    /// Called at start of each frame (line 0) to prepare output dimensions.
    pub fn begin_frame(&mut self) {
        let hires = self.is_hires();
        let lace = self.is_lace();
        self.frame_was_hires = hires;
        self.frame_was_lace = lace;
        let next_w = if hires { 640 } else { 320 };
        let vis_h = self.region.visible_lores_height();
        let next_h = if lace { vis_h * 2 } else { vis_h };
        if next_w != self.active_width || next_h != self.active_height {
            self.active_width = next_w;
            self.active_height = next_h;
            let bytes = (next_w as usize) * (next_h as usize) * 4;
            self.framebuffer[..bytes].fill(0);
        }
        for spr in &mut self.sprites {
            spr.dma_active = false;
            spr.armed = false;
        }
    }

    /// Advances Sprite DMA for scanline `vpos` (supporting 16/32/64px AGA sprites & vertical reuse).
    pub fn step_sprite_dma(&mut self, vpos: u16, dmacon: u16, chip_ram: &[u8]) {
        // Sprite DMA requires DMAEN (bit 9) and SPREN (bit 5).
        if (dmacon & 0x0220) != 0x0220 || chip_ram.is_empty() {
            return;
        }
        let chip_mask = (chip_ram.len().saturating_sub(1)) as u32 & !1;
        let width_px = self.sprite_width_px();
        let plane_bytes = (width_px / 8) as u32; // 2, 4, or 8 bytes per plane
        let pair_stride = plane_bytes * 2; // 4, 8, or 16 bytes per control/data pair

        for s in 0..8 {
            if vpos == 20 {
                // Initial control word fetch at scanline 20 (vertical blank end).
                let pt = self.sprites[s].pt & chip_mask;
                if pt != 0 {
                    let pos = Self::read_chip_word(chip_ram, pt);
                    let ctl = Self::read_chip_word(chip_ram, pt.wrapping_add(plane_bytes));
                    self.sprites[s].pos = pos;
                    self.sprites[s].ctl = ctl;
                    self.sprites[s].pt = pt.wrapping_add(pair_stride) & chip_mask;
                    self.sprites[s].dma_active = pos != 0 || ctl != 0;
                    self.sprites[s].armed = false;
                }
            } else if vpos > 20 && self.sprites[s].dma_active {
                let vs = self.sprites[s].vstart();
                let ve = self.sprites[s].vstop();
                if vpos == ve {
                    // Fetch next control pair for vertical sprite reuse!
                    let pt = self.sprites[s].pt & chip_mask;
                    let pos = Self::read_chip_word(chip_ram, pt);
                    let ctl = Self::read_chip_word(chip_ram, pt.wrapping_add(plane_bytes));
                    self.sprites[s].pos = pos;
                    self.sprites[s].ctl = ctl;
                    self.sprites[s].pt = pt.wrapping_add(pair_stride) & chip_mask;
                    self.sprites[s].dma_active = pos != 0 || ctl != 0;
                    self.sprites[s].armed = false;
                } else if vpos >= vs && vpos < ve {
                    let pt = self.sprites[s].pt & chip_mask;
                    self.sprites[s].data_a = Self::read_chip_u64_msb(chip_ram, pt, width_px);
                    self.sprites[s].data_b =
                        Self::read_chip_u64_msb(chip_ram, pt.wrapping_add(plane_bytes), width_px);
                    self.sprites[s].pt = pt.wrapping_add(pair_stride) & chip_mask;
                    self.sprites[s].armed = true;
                } else {
                    self.sprites[s].armed = false;
                }
            }
        }
    }

    /// Renders one scanline `vpos` (`0..312` PAL / `0..262` NTSC) using live Denise/Lisa registers
    /// (supporting mid-frame Copper mode/palette/bitplane splits!).
    pub fn render_scanline(
        &mut self,
        vpos: u16,
        dmacon: u16,
        chip_ram: &[u8],
        present_video: bool,
    ) {
        self.step_sprite_dma(vpos, dmacon, chip_ram);

        let vis_h = self.region.visible_lores_height();
        let (vstart, vstop, hstart, hstop) = self.display_window();
        let in_vwin = vpos >= vstart && vpos < vstop;
        let bpl_dma_on = (dmacon & 0x0300) == 0x0300; // DMAEN (bit 9) & BPLEN (bit 8)
        let bpu = self.active_bitplanes();
        let hires = self.is_hires();

        // Always advance bitplane pointers when bitplane DMA is active inside vertical display window,
        // even when `present_video == false`, so guest register state stays 100% deterministic!
        let mut bytes_fetched = 0usize;
        if bpl_dma_on && bpu > 0 && in_vwin && !chip_ram.is_empty() {
            let chip_mask = chip_ram.len().saturating_sub(1);
            // Compute exact bytes fetched per scanline from DDFSTRT/DDFSTOP + FMODE.
            let span = self.ddfstop.saturating_sub(self.ddfstrt);
            let words_raw = if hires {
                ((span as usize) / 4) + 2
            } else {
                ((span as usize) / 8) + 1
            };
            let fetch_align_words = if self.is_aga {
                match self.fmode & 0x03 {
                    1 | 2 => 2usize, // 32-bit fetch
                    3 => 4usize,     // 64-bit fetch
                    _ => 1usize,
                }
            } else {
                1usize
            };
            let words_aligned = words_raw.div_ceil(fetch_align_words) * fetch_align_words;
            bytes_fetched = (words_aligned * 2).min(96);

            for p in 0..bpu {
                let ptr = (self.bplpt[p] as usize) & !1;
                let dst = &mut self.line_planes[p][..bytes_fetched];
                for (i, slot) in dst.iter_mut().enumerate() {
                    *slot = chip_ram[(ptr + i) & chip_mask];
                }
                if bytes_fetched >= 2 {
                    self.bpldat[p] =
                        u16::from_be_bytes([dst[bytes_fetched - 2], dst[bytes_fetched - 1]]);
                }
                let modulo = if (p & 1) == 0 {
                    i32::from(self.bpl1mod)
                } else {
                    i32::from(self.bpl2mod)
                };
                self.bplpt[p] = self.bplpt[p]
                    .wrapping_add(bytes_fetched as u32)
                    .wrapping_add_signed(modulo)
                    & (chip_mask as u32);
            }
        }

        // Check whether this scanline maps to a visible output row (`0..vis_h`).
        if vpos < AMIGA_VISIBLE_VSTART || vpos >= AMIGA_VISIBLE_VSTART + vis_h {
            return;
        }
        let vis_y = (vpos - AMIGA_VISIBLE_VSTART) as usize;

        // If `present_video` is false, still check sprite/playfield collisions on active lines
        // only when needed, or skip pixel writes cleanly.
        if !present_video && self.clxcon == 0 {
            return;
        }

        // Detect mid-frame switch to HiRes or Lace and promote active framebuffer cleanly if needed.
        if hires && self.active_width < 640 {
            self.active_width = 640;
            self.frame_was_hires = true;
        }
        let lace = self.frame_was_lace || self.is_lace();
        if lace && self.active_height < vis_h * 2 {
            self.active_height = vis_h * 2;
            self.frame_was_lace = true;
        }

        let out_w = self.active_width as usize;
        let out_row = if self.active_height == vis_h * 2 {
            let field = usize::from(!self.long_frame);
            vis_y * 2 + field
        } else {
            vis_y
        };
        let row_base = out_row * out_w * 4;
        if row_base + out_w * 4 > self.framebuffer.len() {
            return;
        }

        let brdrblnk = self.is_aga && (self.bplcon3 & 0x0020) != 0;
        let border_rgba = if brdrblnk {
            [0u8, 0, 0, 0xFF]
        } else {
            [
                self.palette_r[0],
                self.palette_g[0],
                self.palette_b[0],
                0xFF,
            ]
        };

        let dpf = self.is_dpf();
        let ham = self.is_ham();
        let killehb = (self.bplcon2 & 0x0200) != 0;
        let pf2pri = (self.bplcon2 & 0x0040) != 0;
        let pf1p = (self.bplcon2 & 0x0007) as u8;
        let pf2p = ((self.bplcon2 >> 3) & 0x0007) as u8;
        let pf2_off = if self.is_aga {
            self.aga_pf2_offset()
        } else {
            8
        };
        let bplam = if self.is_aga {
            ((self.bplcon4 >> 8) & 0xFF) as usize
        } else {
            0
        };
        let esprm_base = if self.is_aga {
            usize::from((self.bplcon4 >> 4) & 0x0F) << 4
        } else {
            16
        };
        let osprm_base = if self.is_aga {
            usize::from(self.bplcon4 & 0x0F) << 4
        } else {
            16
        };

        // Sub-pixel horizontal scroll delays from BPLCON1 (in active pixels).
        let pf1_scroll = usize::from(self.bplcon1 & 0x000F)
            | if self.is_aga {
                usize::from((self.bplcon1 >> 6) & 0x0030)
            } else {
                0
            };
        let pf2_scroll = usize::from((self.bplcon1 >> 4) & 0x000F)
            | if self.is_aga {
                usize::from((self.bplcon1 >> 10) & 0x0030)
            } else {
                0
            };

        // Precompute which sprites are armed on this scanline.
        let spr_width = self.sprite_width_px();
        let mut any_spr = false;
        let mut spr_hstart = [0u16; 8];
        for (s, hslot) in spr_hstart.iter_mut().enumerate() {
            if self.sprites[s].armed {
                any_spr = true;
                *hslot = self.sprites[s].hstart_lores();
            }
        }

        // HAM hold color starts each scanline at COLOR00.
        let mut ham_r = self.palette_r[0];
        let mut ham_g = self.palette_g[0];
        let mut ham_b = self.palette_b[0];

        let line_px = if hires { 640usize } else { 320usize };
        let scale_x = out_w / line_px; // 1 (native) or 2 (LoRes inside 640px HiRes frame)
        let ddf_px_offset = if hires {
            (usize::from(self.ddfstrt) * 2).saturating_sub(0x3C * 2)
        } else {
            usize::from(self.ddfstrt).saturating_sub(0x38)
        };

        // Collision register setup
        let clx_en_bp = ((self.clxcon >> 6) & 0x3F) as u8;
        let clx_mv_bp = (self.clxcon & 0x3F) as u8;
        let clx_en_sp = ((self.clxcon >> 12) & 0x0F) as u8;

        for x in 0..line_px {
            let h_lores = AMIGA_VISIBLE_HSTART + (if hires { (x >> 1) as u16 } else { x as u16 });
            let in_hwin = h_lores >= hstart && h_lores < hstop;

            let rgba = if !(in_vwin && in_hwin) {
                border_rgba
            } else {
                // 1) Extract bitplane index bits for pixel `x`.
                let mut idx: usize = 0;
                let mut pf1: usize = 0;
                let mut pf2: usize = 0;
                if bpl_dma_on && bpu > 0 && bytes_fetched > 0 {
                    let max_bits = bytes_fetched * 8;
                    for p in 0..bpu {
                        let scroll = if (p & 1) == 0 { pf1_scroll } else { pf2_scroll };
                        let src_x = x.saturating_add(ddf_px_offset);
                        if src_x >= scroll {
                            let bit_pos = src_x - scroll;
                            if bit_pos < max_bits {
                                let byte = self.line_planes[p][bit_pos >> 3];
                                let bit = usize::from((byte >> (7 - (bit_pos & 7))) & 1);
                                if bit != 0 {
                                    idx |= 1usize << p;
                                    if (p & 1) == 0 {
                                        pf1 |= 1usize << (p >> 1);
                                    } else {
                                        pf2 |= 1usize << (p >> 1);
                                    }
                                }
                            }
                        }
                    }
                }

                // 2) Compute playfield RGB & transparency.
                let (mut r, mut g, mut b, pf1_non_zero, pf2_non_zero) =
                    if self.is_aga && ham && bpu >= 7 {
                        // AGA HAM8 (262,144 colors): planes 7..6 = control, planes 5..0 = 6-bit value/index
                        let ctrl = (idx >> 6) & 0x03;
                        let val6 = ((idx & 0x3F) << 2) as u8;
                        match ctrl {
                            0 => {
                                let ci = (idx & 0x3F) ^ bplam;
                                ham_r = self.palette_r[ci];
                                ham_g = self.palette_g[ci];
                                ham_b = self.palette_b[ci];
                            }
                            1 => ham_b = (ham_b & 0x03) | val6,
                            2 => ham_r = (ham_r & 0x03) | val6,
                            _ => ham_g = (ham_g & 0x03) | val6,
                        }
                        (ham_r, ham_g, ham_b, idx != 0, false)
                    } else if ham && (bpu == 5 || bpu == 6) {
                        // OCS/ECS/AGA HAM6 (4,096 colors): planes 5..4 = control, planes 3..0 = 4-bit value/index
                        let ctrl = (idx >> 4) & 0x03;
                        let val4 = ((idx & 0x0F) as u8) * 0x11;
                        match ctrl {
                            0 => {
                                let ci = idx & 0x0F;
                                ham_r = self.palette_r[ci];
                                ham_g = self.palette_g[ci];
                                ham_b = self.palette_b[ci];
                            }
                            1 => ham_b = val4,
                            2 => ham_r = val4,
                            _ => ham_g = val4,
                        }
                        (ham_r, ham_g, ham_b, idx != 0, false)
                    } else if dpf {
                        // Dual Playfield (3+3 OCS/ECS or 4+4 AGA)
                        let ci = if pf2pri {
                            if pf2 != 0 {
                                (pf2_off + pf2) & 0xFF
                            } else if pf1 != 0 {
                                pf1 & 0xFF
                            } else {
                                0
                            }
                        } else if pf1 != 0 {
                            pf1 & 0xFF
                        } else if pf2 != 0 {
                            (pf2_off + pf2) & 0xFF
                        } else {
                            0
                        };
                        (
                            self.palette_r[ci],
                            self.palette_g[ci],
                            self.palette_b[ci],
                            pf1 != 0,
                            pf2 != 0,
                        )
                    } else if bpu == 6 && !killehb {
                        // Extra-Half-Brite (EHB, 64 colors)
                        let base = idx & 0x1F;
                        let mut rr = self.palette_r[base];
                        let mut gg = self.palette_g[base];
                        let mut bb = self.palette_b[base];
                        if (idx & 0x20) != 0 {
                            rr >>= 1;
                            gg >>= 1;
                            bb >>= 1;
                        }
                        (rr, gg, bb, idx != 0, false)
                    } else {
                        // Normal indexed (up to 32 colors OCS/ECS, 256 colors AGA)
                        let ci = if self.is_aga {
                            (idx ^ bplam) & 0xFF
                        } else {
                            idx & 0x1F
                        };
                        (
                            self.palette_r[ci],
                            self.palette_g[ci],
                            self.palette_b[ci],
                            idx != 0,
                            false,
                        )
                    };

                // 3) Evaluate 8 Hardware Sprites (including attached 16-color pairs & CLXDAT).
                if any_spr {
                    let mut spr_hit_groups: u8 = 0; // bit 0..3 = sprite pairs (0/1, 2/3, 4/5, 6/7)
                    let mut top_spr_pair: Option<u8> = None;
                    let mut top_spr_pal: usize = 0;

                    for pair in 0..4usize {
                        let s0 = pair * 2;
                        let s1 = s0 + 1;
                        let mut c0: u8 = 0;
                        let mut c1: u8 = 0;

                        if self.sprites[s0].armed && h_lores >= spr_hstart[s0] {
                            let dx = usize::from(h_lores - spr_hstart[s0]);
                            if dx < spr_width {
                                let shift = 63 - dx;
                                c0 = (((self.sprites[s0].data_a >> shift) & 1) as u8)
                                    | ((((self.sprites[s0].data_b >> shift) & 1) as u8) << 1);
                            }
                        }
                        if self.sprites[s1].armed && h_lores >= spr_hstart[s1] {
                            let dx = usize::from(h_lores - spr_hstart[s1]);
                            if dx < spr_width {
                                let shift = 63 - dx;
                                c1 = (((self.sprites[s1].data_a >> shift) & 1) as u8)
                                    | ((((self.sprites[s1].data_b >> shift) & 1) as u8) << 1);
                            }
                        }

                        // Record collision presence for this sprite pair.
                        let s1_en = ((clx_en_sp >> pair) & 1) != 0;
                        if c0 != 0 || (s1_en && c1 != 0) || (self.sprites[s1].attached() && c1 != 0)
                        {
                            spr_hit_groups |= 1u8 << pair;
                        }

                        if top_spr_pair.is_none() {
                            if self.sprites[s1].attached() {
                                let comb = usize::from(c0 | (c1 << 2));
                                if comb != 0 {
                                    top_spr_pair = Some(pair as u8);
                                    top_spr_pal = (esprm_base + comb) & 0xFF;
                                }
                            } else if c0 != 0 {
                                top_spr_pair = Some(pair as u8);
                                top_spr_pal = (esprm_base + pair * 4 + usize::from(c0)) & 0xFF;
                            } else if c1 != 0 {
                                top_spr_pair = Some(pair as u8);
                                top_spr_pal = (osprm_base + pair * 4 + usize::from(c1)) & 0xFF;
                            }
                        }
                    }

                    // Update CLXDAT hardware collision bits.
                    if spr_hit_groups != 0 || dpf {
                        let bp_bits = (idx & 0x3F) as u8;
                        let odd_match = ((bp_bits ^ clx_mv_bp) & clx_en_bp & 0x15) == 0
                            && (clx_en_bp & 0x15) != 0;
                        let even_match = ((bp_bits ^ clx_mv_bp) & clx_en_bp & 0x2A) == 0
                            && (clx_en_bp & 0x2A) != 0;
                        let pf1_clx = if clx_en_bp != 0 {
                            odd_match
                        } else {
                            pf1_non_zero
                        };
                        let pf2_clx = if clx_en_bp != 0 {
                            even_match
                        } else {
                            pf2_non_zero
                        };

                        if pf1_clx && pf2_clx {
                            self.clxdat |= 1 << 0;
                        }
                        for p in 0..4u8 {
                            if (spr_hit_groups & (1 << p)) != 0 {
                                if pf1_clx {
                                    self.clxdat |= 1 << (1 + p);
                                }
                                if pf2_clx {
                                    self.clxdat |= 1 << (5 + p);
                                }
                            }
                        }
                        // Sprite-group to sprite-group collisions (bits 9..14)
                        if (spr_hit_groups & 0x03) == 0x03 {
                            self.clxdat |= 1 << 9;
                        }
                        if (spr_hit_groups & 0x05) == 0x05 {
                            self.clxdat |= 1 << 10;
                        }
                        if (spr_hit_groups & 0x09) == 0x09 {
                            self.clxdat |= 1 << 11;
                        }
                        if (spr_hit_groups & 0x06) == 0x06 {
                            self.clxdat |= 1 << 12;
                        }
                        if (spr_hit_groups & 0x0A) == 0x0A {
                            self.clxdat |= 1 << 13;
                        }
                        if (spr_hit_groups & 0x0C) == 0x0C {
                            self.clxdat |= 1 << 14;
                        }
                    }

                    // Sprite vs Playfield priority via BPLCON2 (PF1P, PF2P).
                    if let Some(pair) = top_spr_pair {
                        let blocked_by_pf1 = pf1_non_zero && pf1p <= pair;
                        let blocked_by_pf2 = if dpf {
                            pf2_non_zero && pf2p <= pair
                        } else {
                            pf1_non_zero && pf2p <= pair
                        };
                        let visible = if dpf {
                            !(blocked_by_pf1 || blocked_by_pf2)
                        } else {
                            !blocked_by_pf2
                        };
                        if visible {
                            r = self.palette_r[top_spr_pal];
                            g = self.palette_g[top_spr_pal];
                            b = self.palette_b[top_spr_pal];
                        }
                    }
                }

                [r, g, b, 0xFF]
            };

            if present_video {
                let px_off = row_base + x * scale_x * 4;
                if scale_x == 1 {
                    self.framebuffer[px_off..px_off + 4].copy_from_slice(&rgba);
                } else {
                    self.framebuffer[px_off..px_off + 4].copy_from_slice(&rgba);
                    self.framebuffer[px_off + 4..px_off + 8].copy_from_slice(&rgba);
                }
            }
        }
    }

    /// Completes the frame: applies Bob deinterlacing (when interlaced + Bob mode) and toggles
    /// `long_frame` parity for interlaced modes.
    pub fn end_frame(&mut self, present_video: bool) {
        let vis_h = self.region.visible_lores_height() as usize;
        if self.frame_was_lace && self.active_height == (vis_h * 2) as u16 {
            if present_video && self.deinterlace.is_bob() {
                let stride = (self.active_width as usize) * 4;
                let field = usize::from(!self.long_frame);
                let alt_field = 1 - field;
                // Vertically interpolate opposite field rows from adjacent active field rows.
                for y in 0..vis_h {
                    let src_a = (y * 2 + field) * stride;
                    let src_b = ((y + 1).min(vis_h - 1) * 2 + field) * stride;
                    let dst = (y * 2 + alt_field) * stride;
                    if dst + stride <= self.framebuffer.len()
                        && src_a + stride <= self.framebuffer.len()
                        && src_b + stride <= self.framebuffer.len()
                    {
                        for i in 0..stride {
                            let a = u16::from(self.framebuffer[src_a + i]);
                            let b = u16::from(self.framebuffer[src_b + i]);
                            self.framebuffer[dst + i] = ((a + b) >> 1) as u8;
                        }
                    }
                }
            }
            self.long_frame = !self.long_frame;
        } else {
            self.long_frame = true;
        }
    }

    /// Returns the active packed RGBA8888 framebuffer slice (`active_width × active_height × 4` bytes).
    #[inline]
    pub fn active_framebuffer_slice(&self) -> &[u8] {
        let bytes = (self.active_width as usize) * (self.active_height as usize) * 4;
        &self.framebuffer[..bytes.min(self.framebuffer.len())]
    }

    /// Returns the [`InterlaceField`] metadata for `VideoSink::present`.
    #[inline]
    pub const fn interlace_field(&self) -> InterlaceField {
        if !self.frame_was_lace {
            InterlaceField::Progressive
        } else if self.deinterlace.is_bob() {
            // Bob already produced a complete deinterlaced frame for display
            if self.long_frame {
                InterlaceField::Odd
            } else {
                InterlaceField::Even
            }
        } else if self.long_frame {
            InterlaceField::Odd
        } else {
            InterlaceField::Even
        }
    }

    pub fn save_state(&self) -> AmigaVideoSaveState {
        AmigaVideoSaveState {
            is_aga: self.is_aga,
            region: self.region,
            deinterlace: self.deinterlace,
            diwstrt: self.diwstrt,
            diwstop: self.diwstop,
            diwhigh: self.diwhigh,
            diwhigh_written: self.diwhigh_written,
            ddfstrt: self.ddfstrt,
            ddfstop: self.ddfstop,
            bplpt: self.bplpt,
            bplcon0: self.bplcon0,
            bplcon1: self.bplcon1,
            bplcon2: self.bplcon2,
            bplcon3: self.bplcon3,
            bplcon4: self.bplcon4,
            fmode: self.fmode,
            bpl1mod: self.bpl1mod,
            bpl2mod: self.bpl2mod,
            bpldat: self.bpldat,
            clxcon: self.clxcon,
            clxcon2: self.clxcon2,
            clxdat: self.clxdat,
            sprites: self.sprites,
            palette_r: self.palette_r.to_vec(),
            palette_g: self.palette_g.to_vec(),
            palette_b: self.palette_b.to_vec(),
            long_frame: self.long_frame,
            active_width: self.active_width,
            active_height: self.active_height,
            frame_was_hires: self.frame_was_hires,
            frame_was_lace: self.frame_was_lace,
        }
    }

    pub fn load_state(&mut self, s: &AmigaVideoSaveState) {
        self.is_aga = s.is_aga;
        self.region = s.region;
        self.deinterlace = s.deinterlace;
        self.diwstrt = s.diwstrt;
        self.diwstop = s.diwstop;
        self.diwhigh = s.diwhigh;
        self.diwhigh_written = s.diwhigh_written;
        self.ddfstrt = s.ddfstrt;
        self.ddfstop = s.ddfstop;
        self.bplpt = s.bplpt;
        self.bplcon0 = s.bplcon0;
        self.bplcon1 = s.bplcon1;
        self.bplcon2 = s.bplcon2;
        self.bplcon3 = s.bplcon3;
        self.bplcon4 = s.bplcon4;
        self.fmode = s.fmode;
        self.bpl1mod = s.bpl1mod;
        self.bpl2mod = s.bpl2mod;
        self.bpldat = s.bpldat;
        self.clxcon = s.clxcon;
        self.clxcon2 = s.clxcon2;
        self.clxdat = s.clxdat;
        self.sprites = s.sprites;
        let nr = s.palette_r.len().min(256);
        self.palette_r[..nr].copy_from_slice(&s.palette_r[..nr]);
        let ng = s.palette_g.len().min(256);
        self.palette_g[..ng].copy_from_slice(&s.palette_g[..ng]);
        let nb = s.palette_b.len().min(256);
        self.palette_b[..nb].copy_from_slice(&s.palette_b[..nb]);
        self.long_frame = s.long_frame;
        self.active_width = s.active_width.clamp(320, AMIGA_DISPLAY_MAX_WIDTH);
        self.active_height = s.active_height.clamp(200, AMIGA_DISPLAY_MAX_HEIGHT);
        self.frame_was_hires = s.frame_was_hires;
        self.frame_was_lace = s.frame_was_lace;
    }
}
