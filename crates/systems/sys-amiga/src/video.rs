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
    /// `true` at frame start until the sprite fetches its initial control pair (`>= vblank_end`).
    pub dma_waiting_init: bool,
}

impl AmigaSprite {
    /// Decodes vertical start (`VSTART`) gating ECS/AGA bit 9 (`SV9`, `SPRxCTL` bit 6) on `ecs_or_aga`.
    #[inline]
    pub const fn vstart_for(&self, ecs_or_aga: bool) -> u16 {
        let base = ((self.pos >> 8) & 0xFF) | ((self.ctl & 0x0004) << 6);
        if ecs_or_aga {
            base | ((self.ctl & 0x0040) << 3)
        } else {
            base
        }
    }

    /// Decodes vertical stop (`VSTOP`) gating ECS/AGA bit 9 (`EV9`, `SPRxCTL` bit 5) on `ecs_or_aga`.
    #[inline]
    pub const fn vstop_for(&self, ecs_or_aga: bool) -> u16 {
        let base = ((self.ctl >> 8) & 0xFF) | ((self.ctl & 0x0002) << 7);
        if ecs_or_aga {
            base | ((self.ctl & 0x0020) << 4)
        } else {
            base
        }
    }

    #[inline]
    pub const fn vstart(&self) -> u16 {
        self.vstart_for(true)
    }

    #[inline]
    pub const fn vstop(&self) -> u16 {
        self.vstop_for(true)
    }

    #[inline]
    pub const fn hstart_lores(&self) -> u16 {
        ((self.pos & 0x00FF) << 1) | (self.ctl & 0x0001)
    }

    /// Horizontal start in HiRes (70ns) pixels (`2 * hstart_lores` + AGA `SPRxCTL` bit 4 `SH1`).
    #[inline]
    pub const fn hstart_hires(&self, is_aga: bool) -> usize {
        let base = (self.hstart_lores() as usize) << 1;
        if is_aga && (self.ctl & 0x0010) != 0 {
            base + 1
        } else {
            base
        }
    }

    #[inline]
    pub const fn attached(&self) -> bool {
        (self.ctl & 0x0080) != 0
    }
}

/// Recorded mid-scanline custom register write replayed at exact `h_lores` during pixel rendering.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct ScanlineRegEvent {
    pub h_lores: u16,
    pub reg: u16,
    pub val: u16,
}

/// Deterministic serializable snapshot of Denise/Lisa registers & 256-entry 24-bit RGB palette.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct AmigaVideoSaveState {
    pub is_aga: bool,
    pub is_ecs: bool,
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
    pub beamcon0: u16,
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
    pub vposw_lof_written: bool,
    pub active_width: u16,
    pub active_height: u16,
    pub frame_was_hires: bool,
    pub frame_was_lace: bool,
    /// Saved opposite Weave interlace field rows (empty when progressive or Bob mode).
    pub weave_prev_field: Vec<u8>,
}

/// Clean-room Denise (OCS/ECS) & Lisa (AGA) scanline renderer.
pub struct AmigaVideo {
    pub is_aga: bool,
    /// `true` on ECS Fat Agnus / Super Denise (A500 with >512K Chip) or AGA Alice/Lisa.
    pub is_ecs: bool,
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
    /// ECS/AGA `BEAMCON0` (`$1DC`, bit 5 = `PAL`).
    pub beamcon0: u16,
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
    /// Set when guest explicitly writes `VPOSW` (`$02A`) during the current frame.
    pub vposw_lof_written: bool,
    /// Active presented framebuffer resolution for the current frame.
    pub active_width: u16,
    pub active_height: u16,
    pub frame_was_hires: bool,
    pub frame_was_lace: bool,

    /// When `true`, visual register writes during visible HPOS `64..224` are recorded into
    /// `midline_events` and replayed at exact `h_lores` for horizontal Copper splits.
    pub recording_midline: bool,
    midline_events: Vec<ScanlineRegEvent>,
    line_bytes_fetched: usize,

    /// Reusable packed RGBA8888 output framebuffer (max `640 × 512 × 4 = 1,310,720` B).
    framebuffer: Vec<u8>,
    /// Per-scanline scratch bitplane buffer (`8` planes × `192` bytes, covers LoRes/HiRes/SHRes).
    line_planes: [[u8; 192]; 8],
}

impl AmigaVideo {
    pub fn new(is_aga: bool, region: AmigaRegion, deinterlace: AmigaDeinterlaceMode) -> Self {
        let mut s = Self {
            is_aga,
            is_ecs: is_aga,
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
            beamcon0: if matches!(region, AmigaRegion::Pal) {
                0x0020
            } else {
                0x0000
            },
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
            long_frame: !matches!(region, AmigaRegion::Pal),
            vposw_lof_written: false,
            active_width: 320,
            active_height: region.visible_lores_height(),
            frame_was_hires: false,
            frame_was_lace: false,
            recording_midline: false,
            midline_events: Vec::with_capacity(64),
            line_bytes_fetched: 0,
            framebuffer: vec![
                0u8;
                (AMIGA_DISPLAY_MAX_WIDTH as usize)
                    * (AMIGA_DISPLAY_MAX_HEIGHT as usize)
                    * 4
            ],
            line_planes: [[0; 192]; 8],
        };
        s.reset();
        s
    }

    #[inline]
    pub const fn is_ecs_or_aga(&self) -> bool {
        self.is_aga || self.is_ecs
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
        self.beamcon0 = if matches!(self.region, AmigaRegion::Pal) {
            0x0020
        } else {
            0x0000
        };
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
        // PAL non-interlaced defaults to 312 lines (long_frame = false); NTSC to 263 (long_frame = true).
        self.long_frame = !matches!(self.region, AmigaRegion::Pal);
        self.vposw_lof_written = false;
        self.active_width = 320;
        self.active_height = self.region.visible_lores_height();
        self.frame_was_hires = false;
        self.frame_was_lace = false;
        self.recording_midline = false;
        self.midline_events.clear();
        self.line_bytes_fetched = 0;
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
        } else if self.is_aga {
            // AGA supports 7-bitplane mode (128-color & 7-plane HAM8) directly!
            low
        } else if low > 6 {
            6
        } else {
            low
        }
    }

    /// Super-HiRes (`BPLCON0` bit 6, 35ns pixels, ECS/AGA).
    #[inline]
    pub const fn is_shres(&self) -> bool {
        self.is_ecs_or_aga() && (self.bplcon0 & 0x0040) != 0
    }

    #[inline]
    pub const fn is_hires(&self) -> bool {
        (self.bplcon0 & 0x8000) != 0 || self.is_shres()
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

    /// Returns `true` if `reg` affects pixels mid-scanline (palette, playfield control, sprites,
    /// collision masks, display window) and should be queued at `h_lores` while `recording_midline`.
    #[inline]
    pub const fn is_midline_visual_reg(reg: u16) -> bool {
        matches!(
            reg,
            0x08E | 0x090 | 0x098 | 0x100..=0x106 | 0x10C | 0x10E | 0x140..=0x1BE | 0x1E4
        )
    }

    /// Records a mid-scanline visual register write for exact horizontal replay during
    /// [`Self::render_scanline_pixels`]. Returns `true` if deferred, `false` if caller should apply immediately.
    #[inline]
    pub fn maybe_record_midline_write(&mut self, h_lores: u16, reg: u16, val: u16) -> bool {
        if self.recording_midline && Self::is_midline_visual_reg(reg) {
            self.midline_events
                .push(ScanlineRegEvent { h_lores, reg, val });
            true
        } else {
            false
        }
    }

    /// Writes a Denise/Lisa register (`reg` in `$02A`, `$08E..$1FC`).
    pub fn write_reg(&mut self, reg: u16, val: u16, chip_mask: u32) {
        match reg {
            0x02A => {
                // VPOSW: bit 15 controls Long Frame (LOF) parity for interlaced & PAL/NTSC modes.
                self.long_frame = (val & 0x8000) != 0;
                self.vposw_lof_written = true;
            }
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
            0x1DC if self.is_ecs_or_aga() => {
                self.beamcon0 = val;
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
            spr.dma_waiting_init = true;
            spr.armed = false;
        }
        self.recording_midline = false;
        self.midline_events.clear();
        self.line_bytes_fetched = 0;
    }

    /// Advances Sprite DMA for scanline `vpos` (supporting 16/32/64px AGA sprites, late `SPREN`/
    /// `SPRxPT` activation after VBlank end, and vertical reuse).
    pub fn step_sprite_dma(&mut self, vpos: u16, dmacon: u16, chip_ram: &[u8]) {
        // Sprite DMA requires DMAEN (bit 9) and SPREN (bit 5).
        if (dmacon & 0x0220) != 0x0220 || chip_ram.is_empty() {
            return;
        }
        // Initial sprite DMA begins at VBlank end (line 25 PAL / line 20 NTSC) and arms on the
        // first scanline >= vblank_end where SPREN & DMAEN are enabled and SPRxPT != 0.
        let vblank_end = if matches!(self.region, AmigaRegion::Pal) {
            25u16
        } else {
            20u16
        };
        if vpos < vblank_end {
            return;
        }
        let chip_mask = (chip_ram.len().saturating_sub(1)) as u32 & !1;
        let width_px = self.sprite_width_px();
        let plane_bytes = (width_px / 8) as u32; // 2, 4, or 8 bytes per plane
        let pair_stride = plane_bytes * 2; // 4, 8, or 16 bytes per control/data pair
        let ecs_or_aga = self.is_ecs_or_aga();

        for s in 0..8 {
            if self.sprites[s].dma_waiting_init {
                let pt = self.sprites[s].pt & chip_mask;
                if pt != 0 {
                    let pos = Self::read_chip_word(chip_ram, pt);
                    let ctl = Self::read_chip_word(chip_ram, pt.wrapping_add(plane_bytes));
                    self.sprites[s].pos = pos;
                    self.sprites[s].ctl = ctl;
                    self.sprites[s].pt = pt.wrapping_add(pair_stride) & chip_mask;
                    self.sprites[s].dma_waiting_init = false;
                    self.sprites[s].dma_active = pos != 0 || ctl != 0;
                    self.sprites[s].armed = false;
                }
            } else if self.sprites[s].dma_active {
                let vs = self.sprites[s].vstart_for(ecs_or_aga);
                let ve = self.sprites[s].vstop_for(ecs_or_aga);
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
                } else if vpos >= vs && (ve <= vs || vpos < ve) {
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

    /// Expands prior rows (`0..rows_to_expand`) in-place from `320×4` to `640×4` stride when
    /// switching mid-frame from LoRes to HiRes so top rows are never corrupted.
    fn promote_width_320_to_640(&mut self, vis_y: usize, vis_h: u16) {
        if self.active_width >= 640 {
            return;
        }
        let rows = if self.active_height == vis_h * 2 {
            self.active_height as usize
        } else {
            vis_y
        };
        for row in (0..rows).rev() {
            let src_row = row * 320 * 4;
            let dst_row = row * 640 * 4;
            for x in (0..320usize).rev() {
                let s = src_row + x * 4;
                let px = [
                    self.framebuffer[s],
                    self.framebuffer[s + 1],
                    self.framebuffer[s + 2],
                    self.framebuffer[s + 3],
                ];
                let d0 = dst_row + (x * 2) * 4;
                let d1 = d0 + 4;
                self.framebuffer[d0..d0 + 4].copy_from_slice(&px);
                self.framebuffer[d1..d1 + 4].copy_from_slice(&px);
            }
        }
        self.active_width = 640;
        self.frame_was_hires = true;
    }

    /// Expands prior progressive rows into interlaced field rows if `LACE` activates mid-frame.
    fn promote_height_to_lace(&mut self, vis_y: usize, vis_h: u16) {
        let target_h = vis_h * 2;
        if self.active_height >= target_h {
            return;
        }
        let stride = (self.active_width as usize) * 4;
        let field = usize::from(!self.long_frame);
        let alt = 1 - field;
        for row in (0..vis_y).rev() {
            let src = row * stride;
            let dst_f = (row * 2 + field) * stride;
            let dst_a = (row * 2 + alt) * stride;
            if dst_f + stride <= self.framebuffer.len() && dst_a + stride <= self.framebuffer.len()
            {
                self.framebuffer.copy_within(src..src + stride, dst_f);
                self.framebuffer[dst_a..dst_a + stride].fill(0);
            }
        }
        self.active_height = target_h;
        self.frame_was_lace = true;
    }

    /// Executes scanline Sprite DMA and Bitplane DMA fetch at `H = $40` (start of visible line)
    /// and begins recording mid-scanline visual register splits (`COLORxx`/`BPLCONx`/`SPRx`).
    pub fn prepare_scanline(&mut self, vpos: u16, dmacon: u16, chip_ram: &[u8]) {
        self.step_sprite_dma(vpos, dmacon, chip_ram);

        let (vstart, vstop, _, _) = self.display_window();
        let in_vwin = vpos >= vstart && vpos < vstop;
        let bpl_dma_on = (dmacon & 0x0300) == 0x0300; // DMAEN (bit 9) & BPLEN (bit 8)
        let bpu = self.active_bitplanes();
        let shres = self.is_shres();
        let hires = (self.bplcon0 & 0x8000) != 0 && !shres;

        // Always advance bitplane pointers when bitplane DMA is active inside vertical display window,
        // even when `present_video == false`, so guest register state stays 100% deterministic!
        let mut bytes_fetched = 0usize;
        if bpl_dma_on && bpu > 0 && in_vwin && !chip_ram.is_empty() {
            let chip_mask = chip_ram.len().saturating_sub(1);
            // Exact OCS/ECS/AGA bitplane DMA fetch count & pointer/modulo alignment:
            // - fetch_mult: 1 (16-bit FMODE=0), 2 (32-bit FMODE=1|2), 4 (64-bit FMODE=3)
            // - fetch_cck: 8*mult (LoRes), 4*mult (HiRes), 2*mult (SHRes)
            // - stop_unit_cck: Agnus/Alice stops at block boundaries of max(fetch_cck, 8) CCK
            let fetch_mult: usize = if self.is_aga {
                match self.fmode & 0x03 {
                    1 | 2 => 2,
                    3 => 4,
                    _ => 1,
                }
            } else {
                1
            };
            let fetch_bytes = fetch_mult * 2; // 2, 4, or 8 bytes per DMA fetch
            let align_mask = !((fetch_bytes as u32) - 1); // !1, !3, or !7
            let mod_align_mask = !((fetch_bytes as i32) - 1);

            let (fetch_cck, res_mult): (usize, usize) = if shres {
                (2 * fetch_mult, 4)
            } else if hires {
                (4 * fetch_mult, 2)
            } else {
                (8 * fetch_mult, 1)
            };
            let stop_unit_cck = fetch_cck.max(8);
            let bytes_per_unit = (stop_unit_cck / fetch_cck) * fetch_bytes;
            let _ = res_mult;
            let span = usize::from(self.ddfstop.saturating_sub(self.ddfstrt));
            let units = span.div_ceil(stop_unit_cck) + 1;
            bytes_fetched = (units * bytes_per_unit).min(192);

            for p in 0..bpu {
                let aligned_pt = self.bplpt[p] & align_mask;
                let ptr = aligned_pt as usize;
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
                let aligned_mod = modulo & mod_align_mask;
                self.bplpt[p] = aligned_pt
                    .wrapping_add(bytes_fetched as u32)
                    .wrapping_add_signed(aligned_mod)
                    & (chip_mask as u32);
            }
        }

        self.line_bytes_fetched = bytes_fetched;
        self.midline_events.clear();
        let vis_h = self.region.visible_lores_height();
        self.recording_midline =
            vpos >= AMIGA_VISIBLE_VSTART && vpos < AMIGA_VISIBLE_VSTART + vis_h;
    }

    /// Renders pixels & evaluates `CLXDAT` for a prepared scanline `vpos`, replaying any
    /// mid-scanline Copper/CPU visual register writes recorded at exact `h_lores`.
    pub fn render_scanline_pixels(
        &mut self,
        vpos: u16,
        dmacon: u16,
        present_video: bool,
        chip_mask: u32,
    ) {
        self.recording_midline = false;

        let vis_h = self.region.visible_lores_height();
        if vpos < AMIGA_VISIBLE_VSTART || vpos >= AMIGA_VISIBLE_VSTART + vis_h {
            // Drain any stray recorded events so register state stays exact.
            if !self.midline_events.is_empty() {
                let events = core::mem::take(&mut self.midline_events);
                for ev in &events {
                    self.write_reg(ev.reg, ev.val, chip_mask);
                }
                self.midline_events = events;
                self.midline_events.clear();
            }
            return;
        }
        let vis_y = (vpos - AMIGA_VISIBLE_VSTART) as usize;
        let bytes_fetched = self.line_bytes_fetched;
        let bpl_dma_on = (dmacon & 0x0300) == 0x0300;
        let has_events = !self.midline_events.is_empty();

        // Pre-scan mid-line events for HIRES/LACE promotion if rendering pixels.
        let mut will_hires = self.is_hires();
        let mut will_lace = self.frame_was_lace || self.is_lace();
        if has_events {
            for ev in &self.midline_events {
                if ev.reg == 0x100 {
                    if (ev.val & 0x8000) != 0 || (self.is_ecs_or_aga() && (ev.val & 0x0040) != 0) {
                        will_hires = true;
                    }
                    if (ev.val & 0x0004) != 0 {
                        will_lace = true;
                    }
                }
            }
        }

        // Detect mid-frame switch to HiRes or Lace BEFORE the `!present_video` early return so
        // `active_width`, `active_height`, `frame_was_hires`, `frame_was_lace`, and `long_frame`
        // stay 100% deterministic across frameskip & Rewind replay!
        if will_hires && self.active_width < 640 {
            if present_video {
                self.promote_width_320_to_640(vis_y, vis_h);
            } else {
                self.active_width = 640;
                self.frame_was_hires = true;
            }
        }
        if will_lace && self.active_height < vis_h * 2 {
            if present_video {
                self.promote_height_to_lace(vis_y, vis_h);
            } else {
                self.active_height = vis_h * 2;
                self.frame_was_lace = true;
            }
        }

        // Fast-path skip when `!present_video` and no sprites / enabled collision bitplanes / mid-line events:
        // CLXDAT bit 0 matches vacuously (`ENBP==0`) whenever the active display window is non-empty!
        let en_bp_init: u8 = (((self.clxcon >> 6) & 0x3F) as u8)
            | if self.is_aga {
                (self.clxcon2 & 0xC0) as u8
            } else {
                0
            };
        let any_spr_init = self.sprites.iter().any(|s| s.armed);
        if !present_video && !has_events && !any_spr_init && en_bp_init == 0 {
            let (vstart, vstop, hstart, hstop) = self.display_window();
            if vpos >= vstart
                && vpos < vstop
                && hstart < hstop
                && hstop > AMIGA_VISIBLE_HSTART
                && hstart < AMIGA_VISIBLE_HSTART + 320
            {
                self.clxdat |= 1 << 0;
            }
            return;
        }

        let out_w = self.active_width as usize;
        let out_row = if self.active_height == vis_h * 2 {
            let field = usize::from(!self.long_frame);
            vis_y * 2 + field
        } else {
            vis_y
        };
        let row_base = out_row * out_w * 4;
        let can_write_fb = present_video && row_base + out_w * 4 <= self.framebuffer.len();

        // Extract `midline_events` once (zero alloc) and stably sort by `h_lores` in case Copper
        // and CPU both wrote visual registers within the same 32-CCK segment.
        let mut events = if has_events {
            core::mem::take(&mut self.midline_events)
        } else {
            Vec::new()
        };
        if events.len() > 1 {
            events.sort_by_key(|ev| ev.h_lores);
        }
        let mut ev_idx = 0usize;

        // Helper closure-free refresh of scanline video parameters (re-run only when a mid-line event fires!).
        let mut vstart;
        let mut vstop;
        let mut hstart;
        let mut hstop;
        let mut in_vwin;
        let mut bpu;
        let mut shres;
        let mut hires;
        let mut dpf;
        let mut ham;
        let mut killehb;
        let mut pf2pri;
        let mut pf1p;
        let mut pf2p;
        let mut pf2_off;
        let mut bplam;
        let mut esprm_base;
        let mut osprm_base;
        let mut border_rgba;
        let mut pf1_scroll;
        let mut pf2_scroll;
        let mut spr_width;
        let mut spr_res;
        let mut any_spr;
        let mut spr_hstart_hires = [0usize; 8];
        let mut clx_en_bp;
        let mut clx_mv_bp;
        let mut clx_en_sp;
        let mut first_px_bpl: i32;

        macro_rules! load_video_params {
            () => {
                let win = self.display_window();
                vstart = win.0;
                vstop = win.1;
                hstart = win.2;
                hstop = win.3;
                in_vwin = vpos >= vstart && vpos < vstop;
                bpu = self.active_bitplanes();
                shres = self.is_shres();
                hires = (self.bplcon0 & 0x8000) != 0 && !shres;
                dpf = self.is_dpf();
                ham = self.is_ham();
                killehb = (self.bplcon2 & 0x0200) != 0;
                pf2pri = (self.bplcon2 & 0x0040) != 0;
                pf1p = (self.bplcon2 & 0x0007) as u8;
                pf2p = ((self.bplcon2 >> 3) & 0x0007) as u8;
                pf2_off = if self.is_aga {
                    self.aga_pf2_offset()
                } else {
                    8
                };
                bplam = if self.is_aga {
                    ((self.bplcon4 >> 8) & 0xFF) as usize
                } else {
                    0
                };
                esprm_base = if self.is_aga {
                    usize::from((self.bplcon4 >> 4) & 0x0F) << 4
                } else {
                    16
                };
                osprm_base = if self.is_aga {
                    usize::from(self.bplcon4 & 0x0F) << 4
                } else {
                    16
                };
                let brdrblnk = self.is_aga && (self.bplcon3 & 0x0020) != 0;
                border_rgba = if brdrblnk {
                    [0u8, 0, 0, 0xFF]
                } else {
                    let bg = bplam & 0xFF;
                    [
                        self.palette_r[bg],
                        self.palette_g[bg],
                        self.palette_b[bg],
                        0xFF,
                    ]
                };

                // BPLCON1 scroll: LoRes units scaled to HiRes (<<1 + AGA bit 9/13) or SHRes (<<2 + bits 9..8/13..12).
                let pf1_lores = usize::from(self.bplcon1 & 0x000F)
                    | if self.is_aga {
                        usize::from((self.bplcon1 >> 6) & 0x0030)
                    } else {
                        0
                    };
                let pf2_lores = usize::from((self.bplcon1 >> 4) & 0x000F)
                    | if self.is_aga {
                        usize::from((self.bplcon1 >> 10) & 0x0030)
                    } else {
                        0
                    };
                if shres {
                    let f1 = if self.is_aga {
                        usize::from((self.bplcon1 >> 8) & 0x03)
                    } else {
                        0
                    };
                    let f2 = if self.is_aga {
                        usize::from((self.bplcon1 >> 12) & 0x03)
                    } else {
                        0
                    };
                    pf1_scroll = (pf1_lores << 2) | f1;
                    pf2_scroll = (pf2_lores << 2) | f2;
                    first_px_bpl = ((i32::from(self.ddfstrt) * 2 + 5) - i32::from(AMIGA_VISIBLE_HSTART)) * 4;
                } else if hires {
                    let f1 = if self.is_aga {
                        usize::from((self.bplcon1 >> 9) & 0x01)
                    } else {
                        0
                    };
                    let f2 = if self.is_aga {
                        usize::from((self.bplcon1 >> 13) & 0x01)
                    } else {
                        0
                    };
                    pf1_scroll = (pf1_lores << 1) | f1;
                    pf2_scroll = (pf2_lores << 1) | f2;
                    first_px_bpl = ((i32::from(self.ddfstrt) * 2 + 9) - i32::from(AMIGA_VISIBLE_HSTART)) * 2;
                } else {
                    pf1_scroll = pf1_lores;
                    pf2_scroll = pf2_lores;
                    first_px_bpl = (i32::from(self.ddfstrt) * 2 + 17) - i32::from(AMIGA_VISIBLE_HSTART);
                }

                spr_width = self.sprite_width_px();
                // AGA BPLCON3 bits 7..6 (SPRES): 0/1 = 140ns LoRes, 2 = 70ns HiRes, 3 = 35ns SHRes.
                spr_res = if self.is_aga {
                    match (self.bplcon3 >> 6) & 0x03 {
                        2 => 1u8,
                        3 => 2u8,
                        _ => 0u8,
                    }
                } else {
                    0u8
                };
                any_spr = false;
                for (s, hslot) in spr_hstart_hires.iter_mut().enumerate() {
                    if self.sprites[s].armed {
                        any_spr = true;
                        *hslot = self.sprites[s].hstart_hires(self.is_aga);
                    }
                }

                // Collision registers (OCS/ECS CLXCON planes 1..6 + AGA CLXCON2 planes 7..8).
                clx_en_bp = (((self.clxcon >> 6) & 0x3F) as u8)
                    | if self.is_aga {
                        (self.clxcon2 & 0xC0) as u8
                    } else {
                        0
                    };
                clx_mv_bp = ((self.clxcon & 0x3F) as u8)
                    | if self.is_aga {
                        ((self.clxcon2 & 0x03) << 6) as u8
                    } else {
                        0
                    };
                clx_en_sp = ((self.clxcon >> 12) & 0x0F) as u8;
            };
        }

        load_video_params!();

        // HAM hold color starts each scanline at border / COLOR00 (with AGA BPLAM XOR).
        let mut ham_r = self.palette_r[bplam & 0xFF];
        let mut ham_g = self.palette_g[bplam & 0xFF];
        let mut ham_b = self.palette_b[bplam & 0xFF];

        let line_px = if will_hires || hires || shres {
            640usize
        } else {
            320usize
        };
        let scale_x = (out_w / line_px).max(1); // 1 (native) or 2 (LoRes inside 640px HiRes frame)
        let spr_h_base = (usize::from(AMIGA_VISIBLE_HSTART) - 1) << 1; // Sprite H=$80 aligns with DIWSTRT H=$81!

        for x in 0..line_px {
            let h_lores = AMIGA_VISIBLE_HSTART
                + if line_px == 640 {
                    (x >> 1) as u16
                } else {
                    x as u16
                };

            // Replay any mid-scanline Copper/CPU register writes whose HPOS has been reached!
            if ev_idx < events.len() && events[ev_idx].h_lores <= h_lores {
                while ev_idx < events.len() && events[ev_idx].h_lores <= h_lores {
                    let ev = events[ev_idx];
                    self.write_reg(ev.reg, ev.val, chip_mask);
                    ev_idx += 1;
                }
                load_video_params!();
            }

            let in_hwin = h_lores >= hstart && h_lores < hstop;

            let rgba = if !(in_vwin && in_hwin) {
                border_rgba
            } else {
                // 1) Extract bitplane index bits for pixel `x` using signed DDFSTRT offset + BPLCON1.
                let mut idx: usize = 0;
                let mut pf1: usize = 0;
                let mut pf2: usize = 0;
                if bpl_dma_on && bpu > 0 && bytes_fetched > 0 {
                    let max_bits = bytes_fetched * 8;
                    let bpl_x: i32 = if shres {
                        (x as i32) * 2
                    } else if hires {
                        x as i32
                    } else if line_px == 640 {
                        (x >> 1) as i32
                    } else {
                        x as i32
                    };
                    if !dpf && pf1_scroll == pf2_scroll {
                        // Fast branchless path for single-playfield modes (including 8-plane & HAM8).
                        let bit_pos_i32 = bpl_x - first_px_bpl - (pf1_scroll as i32);
                        if bit_pos_i32 >= 0 {
                            let bit_pos = bit_pos_i32 as usize;
                            if bit_pos < max_bits {
                                let byte_idx = bit_pos >> 3;
                                let shift = 7 - (bit_pos & 7);
                                for p in 0..bpu {
                                    idx |=
                                        usize::from((self.line_planes[p][byte_idx] >> shift) & 1)
                                            << p;
                                }
                            }
                        }
                    } else {
                        let bit_even_i32 = bpl_x - first_px_bpl - (pf1_scroll as i32);
                        if bit_even_i32 >= 0 {
                            let bit_pos = bit_even_i32 as usize;
                            if bit_pos < max_bits {
                                let byte_idx = bit_pos >> 3;
                                let shift = 7 - (bit_pos & 7);
                                let mut p = 0usize;
                                while p < bpu {
                                    let bit =
                                        usize::from((self.line_planes[p][byte_idx] >> shift) & 1);
                                    idx |= bit << p;
                                    pf1 |= bit << (p >> 1);
                                    p += 2;
                                }
                            }
                        }
                        let bit_odd_i32 = bpl_x - first_px_bpl - (pf2_scroll as i32);
                        if bit_odd_i32 >= 0 {
                            let bit_pos = bit_odd_i32 as usize;
                            if bit_pos < max_bits {
                                let byte_idx = bit_pos >> 3;
                                let shift = 7 - (bit_pos & 7);
                                let mut p = 1usize;
                                while p < bpu {
                                    let bit =
                                        usize::from((self.line_planes[p][byte_idx] >> shift) & 1);
                                    idx |= bit << p;
                                    pf2 |= bit << (p >> 1);
                                    p += 2;
                                }
                            }
                        }
                    }
                }

                // 2) Evaluate 8 Hardware Sprites (aligned at H=$80, AGA SPRES, OSPRM for attached).
                let mut spr_hit_groups: u8 = 0; // bit 0..3 = sprite pairs (0/1, 2/3, 4/5, 6/7)
                let mut top_spr_pair: Option<u8> = None;
                let mut top_spr_pal: usize = 0;

                if any_spr {
                    let h_hires_spr = if line_px == 640 {
                        spr_h_base + x
                    } else {
                        spr_h_base + (x << 1)
                    };

                    for pair in 0..4usize {
                        let s0 = pair * 2;
                        let s1 = s0 + 1;
                        let mut c0: u8 = 0;
                        let mut c1: u8 = 0;

                        if self.sprites[s0].armed && h_hires_spr >= spr_hstart_hires[s0] {
                            let dx_h = h_hires_spr - spr_hstart_hires[s0];
                            let dx = match spr_res {
                                0 => dx_h >> 1,
                                1 => dx_h,
                                _ => dx_h << 1,
                            };
                            if dx < spr_width {
                                let shift = 63 - dx;
                                c0 = (((self.sprites[s0].data_a >> shift) & 1) as u8)
                                    | ((((self.sprites[s0].data_b >> shift) & 1) as u8) << 1);
                            }
                        }
                        if self.sprites[s1].armed && h_hires_spr >= spr_hstart_hires[s1] {
                            let dx_h = h_hires_spr - spr_hstart_hires[s1];
                            let dx = match spr_res {
                                0 => dx_h >> 1,
                                1 => dx_h,
                                _ => dx_h << 1,
                            };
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
                                    // AGA HRM: attached 16-color sprite pairs use OSPRM (BPLCON4 bits 3..0)!
                                    top_spr_pal = (osprm_base + comb) & 0xFF;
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
                }

                // 3) Evaluate CLXDAT hardware collision bits OUTSIDE `if any_spr`!
                //    Real Denise/Lisa: ENBP=0 planes match vacuously (`true`), CLXCON2 extends to planes 7..8.
                if clx_en_bp == 0 && !any_spr {
                    self.clxdat |= 1 << 0;
                } else {
                    let bp_bits = (idx & 0xFF) as u8;
                    let odd_match = ((bp_bits ^ clx_mv_bp) & clx_en_bp & 0x55) == 0;
                    let even_match = ((bp_bits ^ clx_mv_bp) & clx_en_bp & 0xAA) == 0;

                    if odd_match && even_match {
                        self.clxdat |= 1 << 0;
                    }
                    if spr_hit_groups != 0 {
                        for p in 0..4u8 {
                            if (spr_hit_groups & (1 << p)) != 0 {
                                if odd_match {
                                    self.clxdat |= 1 << (1 + p);
                                }
                                if even_match {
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
                }

                if !can_write_fb {
                    continue;
                }

                // 4) Compute playfield RGB & transparency (applying AGA BPLAM XOR across all modes!).
                let (mut r, mut g, mut b, pf1_non_zero, pf2_non_zero) =
                    if self.is_aga && ham && bpu >= 7 {
                        // AGA HAM8 (262,144 colors): planes 7..6 = control, planes 5..0 = 6-bit value/index
                        let ctrl = (idx >> 6) & 0x03;
                        let val6 = ((idx & 0x3F) << 2) as u8;
                        match ctrl {
                            0 => {
                                let ci = ((idx & 0x3F) ^ bplam) & 0xFF;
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
                                let ci = if self.is_aga {
                                    ((idx & 0x0F) ^ bplam) & 0xFF
                                } else {
                                    idx & 0x0F
                                };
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
                        let raw_ci = if pf2pri {
                            if pf2 != 0 {
                                pf2_off + pf2
                            } else if pf1 != 0 {
                                pf1
                            } else {
                                0
                            }
                        } else if pf1 != 0 {
                            pf1
                        } else if pf2 != 0 {
                            pf2_off + pf2
                        } else {
                            0
                        };
                        let ci = if self.is_aga {
                            (raw_ci ^ bplam) & 0xFF
                        } else {
                            raw_ci & 0x1F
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
                        let base = if self.is_aga {
                            ((idx & 0x1F) ^ bplam) & 0xFF
                        } else {
                            idx & 0x1F
                        };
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
                        // Normal indexed (up to 32 colors OCS/ECS, 128/256 colors AGA)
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

                // 5) Sprite vs Playfield priority via BPLCON2 (PF1P, PF2P).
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

                [r, g, b, 0xFF]
            };

            if can_write_fb {
                let px_off = row_base + x * scale_x * 4;
                if scale_x == 1 {
                    self.framebuffer[px_off..px_off + 4].copy_from_slice(&rgba);
                } else {
                    self.framebuffer[px_off..px_off + 4].copy_from_slice(&rgba);
                    self.framebuffer[px_off + 4..px_off + 8].copy_from_slice(&rgba);
                }
            }
        }

        // Apply any remaining mid-line events whose HPOS was past the right border,
        // then return the Vec buffer for zero-alloc reuse!
        if !events.is_empty() {
            while ev_idx < events.len() {
                let ev = events[ev_idx];
                self.write_reg(ev.reg, ev.val, chip_mask);
                ev_idx += 1;
            }
            self.midline_events = events;
            self.midline_events.clear();
        }
    }

    /// Convenience single-call scanline render (used by unit tests & single-step mode).
    pub fn render_scanline(
        &mut self,
        vpos: u16,
        dmacon: u16,
        chip_ram: &[u8],
        present_video: bool,
    ) {
        self.prepare_scanline(vpos, dmacon, chip_ram);
        let chip_mask = (chip_ram.len().saturating_sub(1)) as u32 & !1;
        self.render_scanline_pixels(vpos, dmacon, present_video, chip_mask);
    }

    /// Completes the frame: applies Bob deinterlacing (when interlaced + Bob mode) and toggles
    /// `long_frame` parity for interlaced modes (preserving explicit `VPOSW` writes & 312-line PAL).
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
            if !self.vposw_lof_written {
                self.long_frame = !self.long_frame;
            }
        }
        self.vposw_lof_written = false;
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
        // Persist the preserved Weave interlace opposite field so frame 1 after load is bit-exact
        // (zero bytes for progressive or Bob frames!).
        let weave_prev_field = if self.frame_was_lace && !self.deinterlace.is_bob() {
            let vis_h = self.region.visible_lores_height() as usize;
            let stride = (self.active_width as usize) * 4;
            let field_prev = usize::from(self.long_frame);
            let mut buf = Vec::with_capacity(vis_h * stride);
            for y in 0..vis_h {
                let src = (y * 2 + field_prev) * stride;
                if src + stride <= self.framebuffer.len() {
                    buf.extend_from_slice(&self.framebuffer[src..src + stride]);
                }
            }
            buf
        } else {
            Vec::new()
        };

        AmigaVideoSaveState {
            is_aga: self.is_aga,
            is_ecs: self.is_ecs,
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
            beamcon0: self.beamcon0,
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
            vposw_lof_written: self.vposw_lof_written,
            active_width: self.active_width,
            active_height: self.active_height,
            frame_was_hires: self.frame_was_hires,
            frame_was_lace: self.frame_was_lace,
            weave_prev_field,
        }
    }

    pub fn load_state(&mut self, s: &AmigaVideoSaveState) {
        self.is_aga = s.is_aga;
        self.is_ecs = s.is_ecs;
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
        self.beamcon0 = s.beamcon0;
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
        self.vposw_lof_written = s.vposw_lof_written;
        self.active_width = s.active_width.clamp(320, AMIGA_DISPLAY_MAX_WIDTH);
        self.active_height = s.active_height.clamp(200, AMIGA_DISPLAY_MAX_HEIGHT);
        self.frame_was_hires = s.frame_was_hires;
        self.frame_was_lace = s.frame_was_lace;
        self.recording_midline = false;
        self.midline_events.clear();

        if !s.weave_prev_field.is_empty() && self.frame_was_lace {
            let vis_h = self.region.visible_lores_height() as usize;
            let stride = (self.active_width as usize) * 4;
            let field_prev = usize::from(self.long_frame);
            for y in 0..vis_h {
                let src = y * stride;
                let dst = (y * 2 + field_prev) * stride;
                if src + stride <= s.weave_prev_field.len()
                    && dst + stride <= self.framebuffer.len()
                {
                    self.framebuffer[dst..dst + stride]
                        .copy_from_slice(&s.weave_prev_field[src..src + stride]);
                }
            }
        }
    }
}
