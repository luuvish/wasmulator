// SPDX-License-Identifier: MIT
//! Clean-room Nintendo Virtual Boy **VIP (Virtual Image Processor)** dual-eye `384×224`
//! 32-World Stereoscopic Renderer (`$0000_0000..$00FF_FFFF`):
//! - Authentic **column-major** 2bpp dual-eye double-buffered framebuffers (`L0`/`L1`, `R0`/`R1`,
//!   `384` cols × `64` B/col = `24 KiB` each) seamlessly compositing BOTH VIP World rendering AND
//!   direct V810 CPU / Bitstring (`MOVBSU`/`ORBSU`) wireframe & polygon writes.
//! - Character RAM (`2048` 8×8 2bpp tiles) accessible at both interleaved `$06000/$0E000/$16000/$1E000`
//!   and contiguous `$78000..$7FFFF` hardware mirrors.
//! - `128 KiB` VIP VRAM (`$20000..$3FFFF`): 14 BGMaps (`512×512`), H-Bias/Affine Parameter Tables,
//!   32 World Attributes (`$3D800..$3DBFF`), Dual-Eye Column Table (`$3DC00..$3DFFF`), and 1024 Objects
//!   (`$3E000..$3FFFF`).
//! - All 4 World Types (`Normal BG`, `H-Bias BG`, `Affine BG`, `OBJ` `SPT3..SPT0`) with authentic
//!   Left/Right parallax (`GP`/`MP`/`JP` scaled by `parallax_scale` `0..=200%`).
//! - Authentic `BRT1`/`BRT2`/`BRT3` + `BKCOL` + **Column-Table** intensity shading.
//! - All 5 Stereoscopic Presentation Modes (`anaglyph-red-cyan`, `2d-red`, `2d-grayscale`,
//!   `sbs-3d` `768×224`, `anaglyph-red-blue`) with `anaglyph_ghosting` (`0..=100`) and `eye_select`.
//! - Hardware VIP interrupts (`SCANERR`, `LFBEND`, `RFBEND`, `GAMESTART`, `FRAMESTART`, `SBHIT`,
//!   `XPEND`, `TIMEERR`) routed to V810 Level 4 (`$FFFF_FE40`).

use alloc::boxed::Box;
use alloc::vec;
use serde::{Deserialize, Serialize};
use wasmulator_core_api::{InterlaceField, PixelFormat, VideoSink};
use wasmulator_runtime::DirtyPageBitset;

use crate::profile::{
    VbConfig, VbEyeSelect, VbStereoMode, VB_DISPLAY_HEIGHT, VB_DISPLAY_WIDTH, VB_SBS_DISPLAY_WIDTH,
};

/// VIP DRAM (`$00000..$1FFFF`): `4 × 24 KiB` column-major framebuffers + `4 × 8 KiB` Character RAM.
pub const VIP_DRAM_BYTES: usize = 0x20000;

/// VIP VRAM (`$20000..$3FFFF`): 14 BGMaps, Param Tables, 32 Worlds, Column Table, and 1024 Objects.
pub const VIP_VRAM_BYTES: usize = 0x20000;

/// Total VIP RAM bytes tracked inside `MAIN_RAM` (`256 KiB` = `64` 4 KiB pages).
pub const VIP_TOTAL_RAM_BYTES: usize = VIP_DRAM_BYTES + VIP_VRAM_BYTES;

/// Bytes per single-eye column-major framebuffer (`384 cols × 64 bytes/col = 24 KiB`).
pub const VIP_FB_BYTES: usize = 384 * 64;

/// Number of 8-line drawing strip blocks (`28 × 8 = 224` scanlines).
pub const VIP_BLOCK_COUNT: u8 = 28;

/// Frame cycle when VIP drawing begins after `GAMESTART` (`12_000` cycles = `600 µs` ISR window).
pub const VIP_XP_START_CYCLE: u32 = 12_000;

/// Cycles per 8-line drawing block (`28 × 3_500 = 98_000` cycles -> `XPEND` at cycle `110_000`).
pub const VIP_XP_BLOCK_CYCLES: u32 = 3_500;

/// Frame cycle when Left eye display scan begins / ends (`LFBEND`).
pub const VIP_LFB_START_CYCLE: u32 = 20_000;
pub const VIP_LFB_END_CYCLE: u32 = 120_000;

/// Frame cycle when Right eye display scan begins / ends (`RFBEND`).
pub const VIP_RFB_START_CYCLE: u32 = 200_000;
pub const VIP_RFB_END_CYCLE: u32 = 300_000;

/// Offset of World Attributes (`32 × 32 B`) inside `vram` (`$3D800 - $20000`).
pub const VRAM_WORLDS_OFFSET: usize = 0x1D800;

/// Offset of Left & Right Column Tables inside `vram` (`$3DC00 - $20000`, `$3DE00 - $20000`).
pub const VRAM_COLTABLE_L_OFFSET: usize = 0x1DC00;
pub const VRAM_COLTABLE_R_OFFSET: usize = 0x1DE00;

/// Offset of Object Attribute Memory (`1024 × 8 B`) inside `vram` (`$3E000 - $20000`).
pub const VRAM_OAM_OFFSET: usize = 0x1E000;

/// VIP Interrupt flags (`INTPND` `$5F800`, `INTENB` `$5F802`, `INTCLR` `$5F804`).
pub mod vip_irq {
    pub const SCANERR: u16 = 1 << 0;
    pub const LFBEND: u16 = 1 << 1;
    pub const RFBEND: u16 = 1 << 2;
    pub const GAMESTART: u16 = 1 << 3;
    pub const FRAMESTART: u16 = 1 << 4;
    pub const SBHIT: u16 = 1 << 13;
    pub const XPEND: u16 = 1 << 14;
    pub const TIMEERR: u16 = 1 << 15;
    pub const VALID_MASK: u16 =
        SCANERR | LFBEND | RFBEND | GAMESTART | FRAMESTART | SBHIT | XPEND | TIMEERR;
}

/// VIP `DPCTRL` (`$5F822`) / `DPSTTS` (`$5F820`) bit definitions.
pub mod dp_bits {
    pub const DPRST: u16 = 1 << 0;
    pub const DISP: u16 = 1 << 1;
    pub const L0BSY: u16 = 1 << 2;
    pub const R0BSY: u16 = 1 << 3;
    pub const L1BSY: u16 = 1 << 4;
    pub const R1BSY: u16 = 1 << 5;
    pub const SCANRDY: u16 = 1 << 6;
    pub const FCLK: u16 = 1 << 7;
    pub const SYNCE: u16 = 1 << 8;
    pub const RE: u16 = 1 << 9;
    pub const LOCK: u16 = 1 << 10;
    pub const CTRL_LATCH_MASK: u16 = DISP | SYNCE | RE | LOCK;
}

/// VIP `XPCTRL` (`$5F842`) / `XPSTTS` (`$5F840`) bit definitions.
pub mod xp_bits {
    pub const XPRST: u16 = 1 << 0;
    pub const XPEN: u16 = 1 << 1;
    pub const XPBSY0: u16 = 1 << 2;
    pub const XPBSY1: u16 = 1 << 3;
    pub const OVERTIME: u16 = 1 << 4;
    pub const SBCMP_SHIFT: u16 = 8;
    pub const SBCMP_MASK: u16 = 0x1F << SBCMP_SHIFT;
    pub const SBOUT: u16 = 1 << 15;
}

/// Serializable VIP control & timing registers (excludes 256 KiB VIP RAM stored in `MAIN_RAM`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct VbVipSaveState {
    pub intpnd: u16,
    pub intenb: u16,
    pub dpctrl: u16,
    pub xpctrl: u16,
    pub brt1: u8,
    pub brt2: u8,
    pub brt3: u8,
    pub rest: u8,
    pub frmcyc: u8,
    pub spt: [u16; 4],
    pub gplt: [u16; 4],
    pub jplt: [u16; 4],
    pub bkcol: u8,
    pub disp_fb: u8,
    pub draw_fb: u8,
    pub fclk: bool,
    pub game_frame_counter: u8,
    pub xp_busy: bool,
    pub xp_overtime: bool,
    pub xp_sb: u8,
    pub lfb_busy: bool,
    pub rfb_busy: bool,
    pub lfb_done: bool,
    pub rfb_done: bool,
    pub frame_started: bool,
    pub coltable_l_written: bool,
    pub coltable_r_written: bool,
    pub cta_l: u8,
    pub cta_r: u8,
}

/// Nintendo Virtual Boy VIP (Virtual Image Processor).
#[derive(Clone, Debug)]
pub struct VbVip {
    /// `$00000..$1FFFF`: `L0` (`$00000`), `Char0` (`$06000`), `L1` (`$08000`), `Char1` (`$0E000`),
    /// `R0` (`$10000`), `Char2` (`$16000`), `R1` (`$18000`), `Char3` (`$1E000`).
    pub dram: Box<[u8; VIP_DRAM_BYTES]>,
    /// `$20000..$3FFFF`: 14 BGMaps, Param Tables, 32 Worlds (`$3D800`), Column Table (`$3DC00`),
    /// and 1024 Objects (`$3E000`).
    pub vram: Box<[u8; VIP_VRAM_BYTES]>,

    // --- Control Registers ---
    pub intpnd: u16,
    pub intenb: u16,
    pub dpctrl: u16,
    pub xpctrl: u16,
    pub brt1: u8,
    pub brt2: u8,
    pub brt3: u8,
    pub rest: u8,
    pub frmcyc: u8,
    pub spt: [u16; 4],
    pub gplt: [u16; 4],
    pub jplt: [u16; 4],
    pub bkcol: u8,

    // --- Double-Buffer & Sub-Frame Timing State ---
    /// Active display framebuffer index (`0` = `L0/R0`, `1` = `L1/R1`).
    pub disp_fb: u8,
    /// Active drawing framebuffer index (`0` = `L0/R0`, `1` = `L1/R1`).
    pub draw_fb: u8,
    /// Display frame clock toggle (`DPSTTS.FCLK`).
    pub fclk: bool,
    /// Down-counter for `FRMCYC` game frame divider (`0` -> fire `GAMESTART`).
    pub game_frame_counter: u8,
    /// True while VIP drawing engine is rendering blocks `0..28`.
    pub xp_busy: bool,
    /// Latched `TIMEERR` / `XPSTTS.OVERTIME` flag.
    pub xp_overtime: bool,
    /// Next 8-line block to render (`0..=28`).
    pub xp_sb: u8,
    /// True while scanning Left display framebuffer.
    pub lfb_busy: bool,
    /// True while scanning Right display framebuffer.
    pub rfb_busy: bool,
    /// True once `LFBEND` has fired in current frame.
    pub lfb_done: bool,
    /// True once `RFBEND` has fired in current frame.
    pub rfb_done: bool,
    /// True once `FRAMESTART` has been processed for current frame.
    pub frame_started: bool,
    /// Tracks whether guest software wrote to Left/Right Column Tables (`$3DC00`/`$3DE00`).
    pub coltable_l_written: bool,
    pub coltable_r_written: bool,
    /// Live Left-eye Column Table Address (`CTA` low byte, `0x5F..=0x00` during scan, `0xFF` idle).
    pub cta_l: u8,
    /// Live Right-eye Column Table Address (`CTA` high byte, `0x5F..=0x00` during scan, `0xFF` idle).
    pub cta_r: u8,
}

impl Default for VbVip {
    fn default() -> Self {
        Self::new()
    }
}

impl VbVip {
    /// Constructs power-on reset VIP state.
    pub fn new() -> Self {
        Self {
            dram: vec![0u8; VIP_DRAM_BYTES]
                .into_boxed_slice()
                .try_into()
                .unwrap_or_else(|_| unreachable!()),
            vram: vec![0u8; VIP_VRAM_BYTES]
                .into_boxed_slice()
                .try_into()
                .unwrap_or_else(|_| unreachable!()),
            intpnd: 0,
            intenb: 0,
            dpctrl: 0,
            xpctrl: 0,
            brt1: 0,
            brt2: 0,
            brt3: 0,
            rest: 0,
            frmcyc: 0,
            spt: [0; 4],
            gplt: [0; 4],
            jplt: [0; 4],
            bkcol: 0,
            disp_fb: 0,
            draw_fb: 1,
            fclk: false,
            game_frame_counter: 0,
            xp_busy: false,
            xp_overtime: false,
            xp_sb: 0,
            lfb_busy: false,
            rfb_busy: false,
            lfb_done: false,
            rfb_done: false,
            frame_started: false,
            coltable_l_written: false,
            coltable_r_written: false,
            cta_l: 0xFF,
            cta_r: 0xFF,
        }
    }

    /// Resets VIP memory and registers cleanly.
    pub fn reset(&mut self) {
        self.dram.fill(0);
        self.vram.fill(0);
        self.intpnd = 0;
        self.intenb = 0;
        self.dpctrl = 0;
        self.xpctrl = 0;
        self.brt1 = 0;
        self.brt2 = 0;
        self.brt3 = 0;
        self.rest = 0;
        self.frmcyc = 0;
        self.spt = [0; 4];
        self.gplt = [0; 4];
        self.jplt = [0; 4];
        self.bkcol = 0;
        self.disp_fb = 0;
        self.draw_fb = 1;
        self.fclk = false;
        self.game_frame_counter = 0;
        self.xp_busy = false;
        self.xp_overtime = false;
        self.xp_sb = 0;
        self.lfb_busy = false;
        self.rfb_busy = false;
        self.lfb_done = false;
        self.rfb_done = false;
        self.frame_started = false;
        self.coltable_l_written = false;
        self.coltable_r_written = false;
        self.cta_l = 0xFF;
        self.cta_r = 0xFF;
    }

    /// True if V810 Level 4 VIP IRQ is currently asserted (`(INTPND & INTENB) != 0`).
    #[inline]
    pub const fn irq_active(&self) -> bool {
        (self.intpnd & self.intenb) != 0
    }

    /// Byte offset inside `self.dram` for framebuffer `(eye: 0=Left/1=Right, fb: 0/1)`.
    #[inline(always)]
    pub const fn fb_base_offset(eye: u8, fb: u8) -> usize {
        (((eye & 1) as usize) << 16) | (((fb & 1) as usize) << 15)
    }

    /// Translates contiguous Character RAM mirror `$78000..$7FFFF` into `self.dram` offset.
    #[inline(always)]
    pub const fn char_mirror_to_dram_offset(off: usize) -> usize {
        let table = (off >> 13) & 3;
        let local = off & 0x1FFF;
        (table << 15) + 0x6000 + local
    }

    /// Reads 2bpp pixel `(x, y)` from column-major framebuffer `(eye, fb)`.
    #[inline]
    pub fn get_fb_pixel(&self, eye: u8, fb: u8, x: usize, y: usize) -> u8 {
        if x >= VB_DISPLAY_WIDTH as usize || y >= VB_DISPLAY_HEIGHT as usize {
            return 0;
        }
        let base = Self::fb_base_offset(eye, fb);
        let byte = self.dram[base + (x << 6) + (y >> 2)];
        (byte >> ((y & 3) * 2)) & 3
    }

    /// Writes 2bpp pixel `(x, y)` to column-major framebuffer `(eye, fb)`.
    #[inline]
    pub fn set_fb_pixel(&mut self, eye: u8, fb: u8, x: usize, y: usize, shade: u8) {
        if x >= VB_DISPLAY_WIDTH as usize || y >= VB_DISPLAY_HEIGHT as usize {
            return;
        }
        let base = Self::fb_base_offset(eye, fb);
        let idx = base + (x << 6) + (y >> 2);
        let shift = (y & 3) * 2;
        let mask = 3u8 << shift;
        self.dram[idx] = (self.dram[idx] & !mask) | ((shade & 3) << shift);
    }

    /// Reads a 2bpp pixel `(tx, ty)` from Character RAM tile `char_id` (`0..=2047`).
    #[inline(always)]
    pub fn read_char_pixel(&self, char_id: u16, tx: usize, ty: usize) -> u8 {
        let c = (char_id & 0x07FF) as usize;
        let table = c >> 9;
        let index = c & 0x01FF;
        let row_addr = (table << 15) + 0x6000 + (index << 4) + ((ty & 7) << 1);
        let row_u16 = u16::from_le_bytes([self.dram[row_addr], self.dram[row_addr + 1]]);
        ((row_u16 >> ((tx & 7) << 1)) & 3) as u8
    }

    // ---- VIP Memory & Register Bus Interface ----

    /// Computes live `DPSTTS` (`$5F820`).
    pub const fn read_dpstts(&self) -> u16 {
        let mut st = (self.dpctrl & dp_bits::CTRL_LATCH_MASK) | dp_bits::SCANRDY;
        if self.fclk {
            st |= dp_bits::FCLK;
        }
        if self.lfb_busy {
            st |= if self.disp_fb == 0 {
                dp_bits::L0BSY
            } else {
                dp_bits::L1BSY
            };
        }
        if self.rfb_busy {
            st |= if self.disp_fb == 0 {
                dp_bits::R0BSY
            } else {
                dp_bits::R1BSY
            };
        }
        st
    }

    /// Computes live `XPSTTS` (`$5F840`).
    pub const fn read_xpstts(&self) -> u16 {
        let mut st = self.xpctrl & xp_bits::XPEN;
        if self.xp_busy {
            st |= if self.draw_fb == 0 {
                xp_bits::XPBSY0
            } else {
                xp_bits::XPBSY1
            };
            st |= xp_bits::SBOUT;
            let sb = if self.xp_sb > 27 { 27 } else { self.xp_sb } as u16;
            st |= (sb & 0x1F) << xp_bits::SBCMP_SHIFT;
        } else {
            st |= 0x1F << xp_bits::SBCMP_SHIFT;
        }
        if self.xp_overtime {
            st |= xp_bits::OVERTIME;
        }
        st
    }

    /// Reads 16-bit VIP Control Register at `$5F800..$5F87E`.
    pub fn read_reg16(&self, reg_off: usize) -> u16 {
        match reg_off & 0x7E {
            0x00 => self.intpnd,
            0x02 => self.intenb,
            0x04 => 0, // INTCLR write-only
            0x20 => self.read_dpstts(),
            0x22 => 0, // DPCTRL write-only
            0x24 => u16::from(self.brt1),
            0x26 => u16::from(self.brt2),
            0x28 => u16::from(self.brt3),
            0x2A => u16::from(self.rest),
            0x2E => u16::from(self.frmcyc),
            0x30 => {
                // CTA: live Column Table Address (high byte = Right eye, low byte = Left eye)
                u16::from(self.cta_l) | (u16::from(self.cta_r) << 8)
            }
            0x40 => self.read_xpstts(),
            0x42 => 0, // XPCTRL write-only
            0x44 => 0x0002,
            0x48 => self.spt[0],
            0x4A => self.spt[1],
            0x4C => self.spt[2],
            0x4E => self.spt[3],
            0x60 => self.gplt[0],
            0x62 => self.gplt[1],
            0x64 => self.gplt[2],
            0x66 => self.gplt[3],
            0x68 => self.jplt[0],
            0x6A => self.jplt[1],
            0x6C => self.jplt[2],
            0x6E => self.jplt[3],
            0x70 => u16::from(self.bkcol & 3),
            _ => 0,
        }
    }

    /// Reads current 16-bit latched value for 8-bit RMW writes (`write8`), preserving the
    /// unwritten byte on write-only registers (`DPCTRL`, `XPCTRL`) while keeping `INTCLR` = `0`.
    #[inline]
    fn read_reg16_for_rmw(&self, reg_off: usize) -> u16 {
        match reg_off & 0x7E {
            0x22 => self.dpctrl,
            0x42 => self.xpctrl,
            _ => self.read_reg16(reg_off),
        }
    }

    /// Writes 16-bit VIP Control Register at `$5E000..$5FFFF` (mirrored `& 0x7E`).
    /// Returns `true` if IRQ or timing control changed (signaling CPU yield check).
    pub fn write_reg16(&mut self, reg_off: usize, val: u16) -> bool {
        let prev_irq = self.irq_active();
        match reg_off & 0x7E {
            0x02 => {
                self.intenb = val & vip_irq::VALID_MASK;
            }
            0x04 => {
                self.intpnd &= !(val & vip_irq::VALID_MASK);
            }
            0x22 => {
                // DPCTRL
                if (val & dp_bits::DPRST) != 0 {
                    self.lfb_busy = false;
                    self.rfb_busy = false;
                    self.cta_l = 0xFF;
                    self.cta_r = 0xFF;
                    self.intpnd &= !(vip_irq::SCANERR
                        | vip_irq::LFBEND
                        | vip_irq::RFBEND
                        | vip_irq::GAMESTART
                        | vip_irq::FRAMESTART
                        | vip_irq::TIMEERR);
                }
                self.dpctrl = val & dp_bits::CTRL_LATCH_MASK;
                return true;
            }
            0x24 => self.brt1 = (val & 0xFF) as u8,
            0x26 => self.brt2 = (val & 0xFF) as u8,
            0x28 => self.brt3 = (val & 0xFF) as u8,
            0x2A => self.rest = (val & 0xFF) as u8,
            0x2E => self.frmcyc = (val & 0x0F) as u8,
            0x42 => {
                // XPCTRL: hardware `XPRST` resets drawing engine & clears `XPEN`.
                if (val & xp_bits::XPRST) != 0 {
                    self.xp_busy = false;
                    self.xp_overtime = false;
                    self.xp_sb = 0;
                    self.intpnd &= !(vip_irq::SBHIT | vip_irq::XPEND | vip_irq::TIMEERR);
                    self.xpctrl = val & xp_bits::SBCMP_MASK;
                } else {
                    self.xpctrl = val & (xp_bits::XPEN | xp_bits::SBCMP_MASK);
                    if (self.xpctrl & xp_bits::XPEN) == 0 {
                        self.xp_busy = false;
                    }
                }
                return true;
            }
            0x48 => self.spt[0] = val & 0x03FF,
            0x4A => self.spt[1] = val & 0x03FF,
            0x4C => self.spt[2] = val & 0x03FF,
            0x4E => self.spt[3] = val & 0x03FF,
            0x60 => self.gplt[0] = val & 0x00FC,
            0x62 => self.gplt[1] = val & 0x00FC,
            0x64 => self.gplt[2] = val & 0x00FC,
            0x66 => self.gplt[3] = val & 0x00FC,
            0x68 => self.jplt[0] = val & 0x00FC,
            0x6A => self.jplt[1] = val & 0x00FC,
            0x6C => self.jplt[2] = val & 0x00FC,
            0x6E => self.jplt[3] = val & 0x00FC,
            0x70 => self.bkcol = (val & 3) as u8,
            _ => {}
        }
        prev_irq != self.irq_active()
    }

    /// Reads 1 byte from Region 0 (`addr & 0x0007_FFFF`).
    #[inline]
    pub fn read8(&self, addr: u32) -> u8 {
        let off = (addr & 0x0007_FFFF) as usize;
        if off < VIP_DRAM_BYTES {
            self.dram[off]
        } else if off < VIP_DRAM_BYTES + VIP_VRAM_BYTES {
            self.vram[off - VIP_DRAM_BYTES]
        } else if (0x5E000..0x60000).contains(&off) {
            let reg = self.read_reg16(off & 0x7E);
            if (off & 1) != 0 {
                (reg >> 8) as u8
            } else {
                (reg & 0xFF) as u8
            }
        } else if off >= 0x78000 {
            self.dram[Self::char_mirror_to_dram_offset(off)]
        } else {
            0
        }
    }

    /// Reads little-endian 16-bit halfword from Region 0 (`addr & 0x0007_FFFE`).
    #[inline]
    pub fn read16(&self, addr: u32) -> u16 {
        let off = (addr & 0x0007_FFFE) as usize;
        if off < VIP_DRAM_BYTES {
            u16::from_le_bytes([self.dram[off], self.dram[off + 1]])
        } else if off < VIP_DRAM_BYTES + VIP_VRAM_BYTES {
            let vo = off - VIP_DRAM_BYTES;
            u16::from_le_bytes([self.vram[vo], self.vram[vo + 1]])
        } else if (0x5E000..0x60000).contains(&off) {
            self.read_reg16(off & 0x7E)
        } else if off >= 0x78000 {
            let doff = Self::char_mirror_to_dram_offset(off);
            u16::from_le_bytes([self.dram[doff], self.dram[doff + 1]])
        } else {
            0
        }
    }

    /// Reads little-endian 32-bit word from Region 0 (`addr & 0x0007_FFFC`).
    #[inline]
    pub fn read32(&self, addr: u32) -> u32 {
        let aligned = addr & !3;
        let lo = u32::from(self.read16(aligned));
        let hi = u32::from(self.read16(aligned.wrapping_add(2)));
        lo | (hi << 16)
    }

    /// Writes 1 byte to Region 0 (`addr & 0x0007_FFFF`), marking dirty pages (`dram_page_base`,
    /// `vram_page_base`). Returns `true` if VIP register write altered IRQ/timing state.
    #[inline]
    pub fn write8(
        &mut self,
        addr: u32,
        val: u8,
        dirty_pages: &mut DirtyPageBitset,
        dram_page_base: usize,
        vram_page_base: usize,
    ) -> bool {
        let off = (addr & 0x0007_FFFF) as usize;
        if off < VIP_DRAM_BYTES {
            self.dram[off] = val;
            dirty_pages.mark_dirty(dram_page_base + (off >> 12));
            false
        } else if off < VIP_DRAM_BYTES + VIP_VRAM_BYTES {
            let vo = off - VIP_DRAM_BYTES;
            self.vram[vo] = val;
            dirty_pages.mark_dirty(vram_page_base + (vo >> 12));
            if (VRAM_COLTABLE_L_OFFSET..VRAM_COLTABLE_R_OFFSET).contains(&vo) {
                self.coltable_l_written = true;
            } else if (VRAM_COLTABLE_R_OFFSET..VRAM_OAM_OFFSET).contains(&vo) {
                self.coltable_r_written = true;
            }
            false
        } else if (0x5E000..0x60000).contains(&off) {
            let cur = self.read_reg16_for_rmw(off & 0x7E);
            let next = if (off & 1) != 0 {
                (cur & 0x00FF) | (u16::from(val) << 8)
            } else {
                (cur & 0xFF00) | u16::from(val)
            };
            self.write_reg16(off & 0x7E, next)
        } else if off >= 0x78000 {
            let doff = Self::char_mirror_to_dram_offset(off);
            self.dram[doff] = val;
            dirty_pages.mark_dirty(dram_page_base + (doff >> 12));
            false
        } else {
            false
        }
    }

    /// Writes little-endian 16-bit halfword to Region 0 (`addr & 0x0007_FFFE`).
    #[inline]
    pub fn write16(
        &mut self,
        addr: u32,
        val: u16,
        dirty_pages: &mut DirtyPageBitset,
        dram_page_base: usize,
        vram_page_base: usize,
    ) -> bool {
        let off = (addr & 0x0007_FFFE) as usize;
        if off < VIP_DRAM_BYTES {
            let bytes = val.to_le_bytes();
            self.dram[off] = bytes[0];
            self.dram[off + 1] = bytes[1];
            dirty_pages.mark_dirty(dram_page_base + (off >> 12));
            false
        } else if off < VIP_DRAM_BYTES + VIP_VRAM_BYTES {
            let vo = off - VIP_DRAM_BYTES;
            let bytes = val.to_le_bytes();
            self.vram[vo] = bytes[0];
            self.vram[vo + 1] = bytes[1];
            dirty_pages.mark_dirty(vram_page_base + (vo >> 12));
            if (VRAM_COLTABLE_L_OFFSET..VRAM_COLTABLE_R_OFFSET).contains(&vo) {
                self.coltable_l_written = true;
            } else if (VRAM_COLTABLE_R_OFFSET..VRAM_OAM_OFFSET).contains(&vo) {
                self.coltable_r_written = true;
            }
            false
        } else if (0x5E000..0x60000).contains(&off) {
            self.write_reg16(off & 0x7E, val)
        } else if off >= 0x78000 {
            let doff = Self::char_mirror_to_dram_offset(off);
            let bytes = val.to_le_bytes();
            self.dram[doff] = bytes[0];
            self.dram[doff + 1] = bytes[1];
            dirty_pages.mark_dirty(dram_page_base + (doff >> 12));
            false
        } else {
            false
        }
    }

    /// Writes little-endian 32-bit word to Region 0 (`addr & 0x0007_FFFC`).
    #[inline]
    pub fn write32(
        &mut self,
        addr: u32,
        val: u32,
        dirty_pages: &mut DirtyPageBitset,
        dram_page_base: usize,
        vram_page_base: usize,
    ) -> bool {
        let aligned = addr & !3;
        let y0 = self.write16(
            aligned,
            (val & 0xFFFF) as u16,
            dirty_pages,
            dram_page_base,
            vram_page_base,
        );
        let y1 = self.write16(
            aligned.wrapping_add(2),
            (val >> 16) as u16,
            dirty_pages,
            dram_page_base,
            vram_page_base,
        );
        y0 || y1
    }

    // ---- Sub-Frame Timing & VIP Event Processing ----

    /// Begins a new hardware frame (`frame_cycle == 0`).
    pub fn begin_frame(&mut self) {
        self.frame_started = true;
        self.lfb_busy = false;
        self.rfb_busy = false;
        self.lfb_done = false;
        self.rfb_done = false;
        if (self.dpctrl & dp_bits::LOCK) == 0 {
            self.cta_l = 0xFF;
            self.cta_r = 0xFF;
        }

        if (self.dpctrl & dp_bits::SYNCE) != 0 {
            self.fclk = !self.fclk;
            self.intpnd |= vip_irq::FRAMESTART;

            if self.game_frame_counter == 0 {
                self.game_frame_counter = self.frmcyc & 0x0F;
                self.intpnd |= vip_irq::GAMESTART;

                if self.xp_busy {
                    // Previous game frame drawing overran into the next GAMESTART.
                    self.xp_overtime = true;
                    self.intpnd |= vip_irq::TIMEERR;
                } else {
                    self.disp_fb ^= 1;
                    self.draw_fb = self.disp_fb ^ 1;
                    if (self.xpctrl & xp_bits::XPEN) != 0 {
                        self.xp_busy = true;
                        self.xp_sb = 0;
                    }
                }
            } else {
                self.game_frame_counter -= 1;
            }
        }
    }

    /// Processes all VIP display scanning & 8-line block drawing milestones up to `frame_cycle`.
    pub fn sync_to_frame_cycle(
        &mut self,
        frame_cycle: u32,
        parallax_scale: u16,
        dirty_pages: &mut DirtyPageBitset,
        dram_page_base: usize,
    ) {
        if !self.frame_started {
            self.begin_frame();
        }

        // 1. Display eye scanning (`LFBEND` / `RFBEND` when `SYNCE` enabled) & live `CTA`.
        if (self.dpctrl & dp_bits::SYNCE) != 0 {
            if !self.lfb_done {
                if frame_cycle >= VIP_LFB_END_CYCLE {
                    self.lfb_busy = false;
                    self.lfb_done = true;
                    self.intpnd |= vip_irq::LFBEND;
                } else if frame_cycle >= VIP_LFB_START_CYCLE {
                    self.lfb_busy = (self.dpctrl & dp_bits::DISP) != 0;
                }
            }
            if !self.rfb_done {
                if frame_cycle >= VIP_RFB_END_CYCLE {
                    self.rfb_busy = false;
                    self.rfb_done = true;
                    self.intpnd |= vip_irq::RFBEND;
                } else if frame_cycle >= VIP_RFB_START_CYCLE {
                    self.rfb_busy = (self.dpctrl & dp_bits::DISP) != 0;
                }
            }
        }

        if (self.dpctrl & dp_bits::LOCK) == 0 {
            self.cta_l = if self.lfb_busy {
                let elapsed = frame_cycle.saturating_sub(VIP_LFB_START_CYCLE);
                let span = VIP_LFB_END_CYCLE - VIP_LFB_START_CYCLE;
                let step = (elapsed.saturating_mul(96) / span).min(95) as u8;
                95 - step
            } else {
                0xFF
            };
            self.cta_r = if self.rfb_busy {
                let elapsed = frame_cycle.saturating_sub(VIP_RFB_START_CYCLE);
                let span = VIP_RFB_END_CYCLE - VIP_RFB_START_CYCLE;
                let step = (elapsed.saturating_mul(96) / span).min(95) as u8;
                95 - step
            } else {
                0xFF
            };
        }

        // 2. VIP 32-World drawing processor (`28` blocks × 8 lines), halted if `XPEN == 0`.
        if self.xp_busy && (self.xpctrl & xp_bits::XPEN) != 0 {
            let sbcmp = ((self.xpctrl & xp_bits::SBCMP_MASK) >> xp_bits::SBCMP_SHIFT) as u8;
            while self.xp_sb < VIP_BLOCK_COUNT {
                let finish_cyc =
                    VIP_XP_START_CYCLE + (u32::from(self.xp_sb) + 1) * VIP_XP_BLOCK_CYCLES;
                if frame_cycle < finish_cyc {
                    break;
                }
                let sb = self.xp_sb;
                self.render_block(sb, parallax_scale, dirty_pages, dram_page_base);
                if sb == sbcmp {
                    self.intpnd |= vip_irq::SBHIT;
                }
                self.xp_sb += 1;
                if self.xp_sb == VIP_BLOCK_COUNT {
                    self.xp_busy = false;
                    self.intpnd |= vip_irq::XPEND;
                }
            }
        }
    }

    /// Returns the next frame cycle milestone strictly greater than `frame_cycle`
    /// (used by the event-driven CPU scheduler to deliver VIP IRQs with exact timing).
    #[inline]
    pub fn next_event_frame_cycle(&self, frame_cycle: u32, frame_end: u32) -> u32 {
        let mut next = frame_end;
        if (self.dpctrl & dp_bits::SYNCE) != 0 {
            if !self.lfb_done {
                if frame_cycle < VIP_LFB_START_CYCLE && VIP_LFB_START_CYCLE < next {
                    next = VIP_LFB_START_CYCLE;
                } else if frame_cycle < VIP_LFB_END_CYCLE && VIP_LFB_END_CYCLE < next {
                    next = VIP_LFB_END_CYCLE;
                }
            }
            if !self.rfb_done {
                if frame_cycle < VIP_RFB_START_CYCLE && VIP_RFB_START_CYCLE < next {
                    next = VIP_RFB_START_CYCLE;
                } else if frame_cycle < VIP_RFB_END_CYCLE && VIP_RFB_END_CYCLE < next {
                    next = VIP_RFB_END_CYCLE;
                }
            }
        }
        if self.xp_busy && (self.xpctrl & xp_bits::XPEN) != 0 && self.xp_sb < VIP_BLOCK_COUNT {
            let block_cyc = VIP_XP_START_CYCLE + (u32::from(self.xp_sb) + 1) * VIP_XP_BLOCK_CYCLES;
            if block_cyc > frame_cycle && block_cyc < next {
                next = block_cyc;
            }
        }
        next
    }

    // ---- Authentic 32-World Dual-Eye Block Renderer ----

    #[inline(always)]
    fn vram_u16(&self, byte_off: usize) -> u16 {
        let o = byte_off & (VIP_VRAM_BYTES - 2);
        u16::from_le_bytes([self.vram[o], self.vram[o + 1]])
    }

    #[inline(always)]
    fn vram_i16(&self, byte_off: usize) -> i16 {
        self.vram_u16(byte_off) as i16
    }

    #[inline(always)]
    const fn sign_ext10(v: u16) -> i32 {
        (((v << 6) as i16) >> 6) as i32
    }

    #[inline(always)]
    const fn sign_ext12(v: u16) -> i32 {
        (((v << 4) as i16) >> 4) as i32
    }

    #[inline(always)]
    const fn sign_ext13(v: u16) -> i32 {
        (((v << 3) as i16) >> 3) as i32
    }

    #[inline(always)]
    const fn scale_parallax(raw: i32, parallax_scale: u16) -> i32 {
        if parallax_scale == 100 {
            raw
        } else {
            (raw * (parallax_scale as i32)) / 100
        }
    }

    /// Renders all 32 Worlds (`31` down to `0`) for 8-line horizontal strip `sb` (`0..=27`)
    /// into authentic column-major dual-eye framebuffers `L[draw_fb]` and `R[draw_fb]`.
    pub fn render_block(
        &mut self,
        sb: u8,
        parallax_scale: u16,
        dirty_pages: &mut DirtyPageBitset,
        dram_page_base: usize,
    ) {
        let y_start = i32::from(sb) * 8;
        let y_end = y_start + 8;
        let bk = self.bkcol & 3;

        // Hardware-faithful 384×8 per-eye internal VIP line-block buffers.
        let mut strip_l = [[bk; 384]; 8];
        let mut strip_r = [[bk; 384]; 8];

        let mut obj_group: usize = 3;

        // Render Worlds 31 down to 0 (back to front).
        for world_idx in (0..32usize).rev() {
            let wbase = VRAM_WORLDS_OFFSET + (world_idx << 5);
            let header = self.vram_u16(wbase);

            // Bit 6 = END terminates World traversal immediately.
            if (header & 0x0040) != 0 {
                break;
            }
            let lon = (header & 0x8000) != 0;
            let ron = (header & 0x4000) != 0;
            // Neither eye enabled -> DUMMY world, skip cleanly.
            if !lon && !ron {
                continue;
            }

            let bgm = (header >> 12) & 3;
            if bgm == 3 {
                // OBJ World (`SPT[obj_group]`): once non-DUMMY, eye enables come strictly from each OBJ's JLON/JRON.
                self.render_obj_world_block(
                    obj_group,
                    y_start,
                    y_end,
                    parallax_scale,
                    &mut strip_l,
                    &mut strip_r,
                );
                obj_group = obj_group.wrapping_sub(1) & 3;
                continue;
            }

            let gx = Self::sign_ext10(self.vram_u16(wbase + 0x02));
            let gp = Self::scale_parallax(
                Self::sign_ext10(self.vram_u16(wbase + 0x04)),
                parallax_scale,
            );
            let gy = i32::from(self.vram_i16(wbase + 0x06));
            let mx = Self::sign_ext13(self.vram_u16(wbase + 0x08));
            let mp = Self::scale_parallax(i32::from(self.vram_i16(wbase + 0x0A)), parallax_scale);
            let my = Self::sign_ext13(self.vram_u16(wbase + 0x0C));
            let raw_w = self.vram_u16(wbase + 0x0E);
            let raw_h = self.vram_u16(wbase + 0x10);
            let w_span = if bgm == 2 {
                i32::from(raw_w & 0x03FF) + 1
            } else {
                Self::sign_ext13(raw_w) + 1
            };
            let h_span = Self::sign_ext12(raw_h) + 1;
            if w_span <= 0 || h_span <= 0 {
                continue;
            }
            let param_base = usize::from(self.vram_u16(wbase + 0x12)) << 1;
            // Hardware `OVER` (`wbase + 0x14`) is a 16-bit halfword index into BGMap VRAM (`$20000 + over * 2`).
            let overplane_cell = self.vram_u16(usize::from(self.vram_u16(wbase + 0x14)) << 1);

            // Reject worlds that do not intersect this 8-line block.
            let wy0 = gy.max(y_start);
            let wy1 = (gy + h_span).min(y_end);
            if wy0 >= wy1 {
                continue;
            }

            let scx = usize::from((header >> 10) & 3);
            let scy = usize::from((header >> 8) & 3);
            let over = (header & 0x0080) != 0;
            let bg_map_base = usize::from(header & 0x000F);

            match bgm {
                0 => {
                    // Normal BG
                    if lon {
                        self.render_normal_bg_eye(
                            wy0,
                            wy1,
                            y_start,
                            gy,
                            gx - gp,
                            w_span,
                            mx - mp,
                            my,
                            bg_map_base,
                            scx,
                            scy,
                            over,
                            overplane_cell,
                            &mut strip_l,
                        );
                    }
                    if ron {
                        self.render_normal_bg_eye(
                            wy0,
                            wy1,
                            y_start,
                            gy,
                            gx + gp,
                            w_span,
                            mx + mp,
                            my,
                            bg_map_base,
                            scx,
                            scy,
                            over,
                            overplane_cell,
                            &mut strip_r,
                        );
                    }
                }
                1 => {
                    // H-Bias BG (per-scanline L/R X offsets from Param RAM + World MP parallax)
                    self.render_hbias_bg_block(
                        wy0,
                        wy1,
                        y_start,
                        gy,
                        gx,
                        gp,
                        w_span,
                        mx,
                        mp,
                        my,
                        param_base,
                        bg_map_base,
                        scx,
                        scy,
                        over,
                        overplane_cell,
                        lon,
                        ron,
                        parallax_scale,
                        &mut strip_l,
                        &mut strip_r,
                    );
                }
                2 => {
                    // Affine BG (per-scanline mx, mp, my, dx, dy fixed-point transform)
                    self.render_affine_bg_block(
                        wy0,
                        wy1,
                        y_start,
                        gy,
                        gx,
                        gp,
                        w_span,
                        param_base,
                        bg_map_base,
                        scx,
                        scy,
                        over,
                        overplane_cell,
                        lon,
                        ron,
                        parallax_scale,
                        &mut strip_l,
                        &mut strip_r,
                    );
                }
                _ => {}
            }
        }

        // Pack rendered 384×8 strips out into authentic column-major DRAM framebuffers!
        let fb = self.draw_fb & 1;
        let l_base = Self::fb_base_offset(0, fb);
        let r_base = Self::fb_base_offset(1, fb);
        let row_byte = usize::from(sb) * 2;

        for x in 0..384usize {
            let col_off = (x << 6) + row_byte;
            self.dram[l_base + col_off] = (strip_l[0][x] & 3)
                | ((strip_l[1][x] & 3) << 2)
                | ((strip_l[2][x] & 3) << 4)
                | ((strip_l[3][x] & 3) << 6);
            self.dram[l_base + col_off + 1] = (strip_l[4][x] & 3)
                | ((strip_l[5][x] & 3) << 2)
                | ((strip_l[6][x] & 3) << 4)
                | ((strip_l[7][x] & 3) << 6);

            self.dram[r_base + col_off] = (strip_r[0][x] & 3)
                | ((strip_r[1][x] & 3) << 2)
                | ((strip_r[2][x] & 3) << 4)
                | ((strip_r[3][x] & 3) << 6);
            self.dram[r_base + col_off + 1] = (strip_r[4][x] & 3)
                | ((strip_r[5][x] & 3) << 2)
                | ((strip_r[6][x] & 3) << 4)
                | ((strip_r[7][x] & 3) << 6);
        }

        // Mark all 6 × 4 KiB pages of both Left & Right draw framebuffers dirty for Rewind!
        let l_p0 = dram_page_base + (l_base >> 12);
        let r_p0 = dram_page_base + (r_base >> 12);
        for p in 0..6 {
            dirty_pages.mark_dirty(l_p0 + p);
            dirty_pages.mark_dirty(r_p0 + p);
        }
    }

    /// Samples a single pixel from a multi-BGMap canvas (`512<<scx × 512<<scy`), returning
    /// `Some(palette_shade)` for opaque pixels (`1..=3`) or `None` for transparent (`0`).
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn sample_bg_pixel(
        &self,
        src_x: i32,
        src_y: i32,
        bg_map_base: usize,
        scx: usize,
        scy: usize,
        over: bool,
        overplane_cell: u16,
    ) -> Option<u8> {
        let canvas_w = 512i32 << scx;
        let canvas_h = 512i32 << scy;

        let cell = if over && (src_x < 0 || src_x >= canvas_w || src_y < 0 || src_y >= canvas_h) {
            overplane_cell
        } else {
            let wx = (src_x & (canvas_w - 1)) as usize;
            let wy = (src_y & (canvas_h - 1)) as usize;
            let map_x = wx >> 9;
            let map_y = wy >> 9;
            let seg = (bg_map_base + (map_y << scx) + map_x) & 0x0F;
            let tile_x = (wx >> 3) & 63;
            let tile_y = (wy >> 3) & 63;
            let cell_off = (seg << 13) | (tile_y << 7) | (tile_x << 1);
            self.vram_u16(cell_off)
        };

        let mut tx = (src_x & 7) as usize;
        let mut ty = (src_y & 7) as usize;
        if (cell & 0x2000) != 0 {
            tx = 7 - tx;
        }
        if (cell & 0x1000) != 0 {
            ty = 7 - ty;
        }

        let px = self.read_char_pixel(cell & 0x07FF, tx, ty);
        if px == 0 {
            return None;
        }
        let plt = self.gplt[usize::from((cell >> 14) & 3)];
        Some(((plt >> (px * 2)) & 3) as u8)
    }

    #[allow(clippy::too_many_arguments)]
    fn render_normal_bg_eye(
        &self,
        wy0: i32,
        wy1: i32,
        y_start: i32,
        gy: i32,
        dest_x0: i32,
        w_span: i32,
        src_x0: i32,
        my: i32,
        bg_map_base: usize,
        scx: usize,
        scy: usize,
        over: bool,
        overplane_cell: u16,
        strip: &mut [[u8; 384]; 8],
    ) {
        let sx0 = dest_x0.max(0);
        let sx1 = (dest_x0 + w_span).min(384);
        if sx0 >= sx1 {
            return;
        }
        for screen_y in wy0..wy1 {
            let row = (screen_y - y_start) as usize;
            let src_y = my + (screen_y - gy);
            let out_row = &mut strip[row];
            for (src_x, px_out) in
                (src_x0 + (sx0 - dest_x0)..).zip(out_row[(sx0 as usize)..(sx1 as usize)].iter_mut())
            {
                if let Some(shade) =
                    self.sample_bg_pixel(src_x, src_y, bg_map_base, scx, scy, over, overplane_cell)
                {
                    *px_out = shade;
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn render_hbias_bg_block(
        &self,
        wy0: i32,
        wy1: i32,
        y_start: i32,
        gy: i32,
        gx: i32,
        gp: i32,
        w_span: i32,
        mx: i32,
        mp: i32,
        my: i32,
        param_base: usize,
        bg_map_base: usize,
        scx: usize,
        scy: usize,
        over: bool,
        overplane_cell: u16,
        lon: bool,
        ron: bool,
        parallax_scale: u16,
        strip_l: &mut [[u8; 384]; 8],
        strip_r: &mut [[u8; 384]; 8],
    ) {
        let l_dest_x0 = gx - gp;
        let l_sx0 = l_dest_x0.max(0);
        let l_sx1 = (l_dest_x0 + w_span).min(384);

        let r_dest_x0 = gx + gp;
        let r_sx0 = r_dest_x0.max(0);
        let r_sx1 = (r_dest_x0 + w_span).min(384);

        for screen_y in wy0..wy1 {
            let world_row = (screen_y - gy) as usize;
            let p_off = param_base.wrapping_add(world_row << 2);
            let hofst_l = i32::from(self.vram_i16(p_off));
            let hofst_r = i32::from(self.vram_i16(p_off | 2));

            let (eff_l, eff_r) = if parallax_scale == 100 {
                (hofst_l, hofst_r)
            } else {
                let sum = hofst_l + hofst_r;
                let diff = hofst_r - hofst_l;
                let scaled = (diff * i32::from(parallax_scale)) / 100;
                ((sum - scaled) >> 1, (sum + scaled) >> 1)
            };

            let row = (screen_y - y_start) as usize;
            let src_y = my + (screen_y - gy);

            if lon && l_sx0 < l_sx1 {
                for (src_x, px_out) in (mx - mp + eff_l + (l_sx0 - l_dest_x0)..)
                    .zip(strip_l[row][(l_sx0 as usize)..(l_sx1 as usize)].iter_mut())
                {
                    if let Some(shade) = self.sample_bg_pixel(
                        src_x,
                        src_y,
                        bg_map_base,
                        scx,
                        scy,
                        over,
                        overplane_cell,
                    ) {
                        *px_out = shade;
                    }
                }
            }
            if ron && r_sx0 < r_sx1 {
                for (src_x, px_out) in (mx + mp + eff_r + (r_sx0 - r_dest_x0)..)
                    .zip(strip_r[row][(r_sx0 as usize)..(r_sx1 as usize)].iter_mut())
                {
                    if let Some(shade) = self.sample_bg_pixel(
                        src_x,
                        src_y,
                        bg_map_base,
                        scx,
                        scy,
                        over,
                        overplane_cell,
                    ) {
                        *px_out = shade;
                    }
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn render_affine_bg_block(
        &self,
        wy0: i32,
        wy1: i32,
        y_start: i32,
        gy: i32,
        gx: i32,
        gp: i32,
        w_span: i32,
        param_base: usize,
        bg_map_base: usize,
        scx: usize,
        scy: usize,
        over: bool,
        overplane_cell: u16,
        lon: bool,
        ron: bool,
        parallax_scale: u16,
        strip_l: &mut [[u8; 384]; 8],
        strip_r: &mut [[u8; 384]; 8],
    ) {
        let l_dest_x0 = gx - gp;
        let l_sx0 = l_dest_x0.max(0);
        let l_sx1 = (l_dest_x0 + w_span).min(384);

        let r_dest_x0 = gx + gp;
        let r_sx0 = r_dest_x0.max(0);
        let r_sx1 = (r_dest_x0 + w_span).min(384);

        for screen_y in wy0..wy1 {
            let world_row = (screen_y - gy) as usize;
            let p_off = param_base.wrapping_add(world_row << 4);
            let amx = i32::from(self.vram_i16(p_off)) << 6;
            let amp = Self::scale_parallax(
                i32::from(self.vram_i16(p_off.wrapping_add(2))),
                parallax_scale,
            );
            let amy = i32::from(self.vram_i16(p_off.wrapping_add(4))) << 6;
            let adx = i32::from(self.vram_i16(p_off.wrapping_add(6)));
            let ady = i32::from(self.vram_i16(p_off.wrapping_add(8)));

            // Hardware asymmetric Affine MP: `mp < 0` shifts Left by `-mp` (Right unshifted),
            // `mp >= 0` leaves Left unshifted and shifts Right by `+mp`.
            let (mp_l, mp_r) = if amp < 0 { (-amp, 0) } else { (0, amp) };

            let row = (screen_y - y_start) as usize;

            if lon && l_sx0 < l_sx1 {
                let first_local = l_sx0 - l_dest_x0;
                let init_x = first_local.wrapping_add(mp_l);
                let mut u = amx.wrapping_add(init_x.wrapping_mul(adx));
                let mut v = amy.wrapping_add(init_x.wrapping_mul(ady));
                for px_out in &mut strip_l[row][(l_sx0 as usize)..(l_sx1 as usize)] {
                    if let Some(shade) = self.sample_bg_pixel(
                        u >> 9,
                        v >> 9,
                        bg_map_base,
                        scx,
                        scy,
                        over,
                        overplane_cell,
                    ) {
                        *px_out = shade;
                    }
                    u = u.wrapping_add(adx);
                    v = v.wrapping_add(ady);
                }
            }

            if ron && r_sx0 < r_sx1 {
                let first_local = r_sx0 - r_dest_x0;
                let init_x = first_local.wrapping_add(mp_r);
                let mut u = amx.wrapping_add(init_x.wrapping_mul(adx));
                let mut v = amy.wrapping_add(init_x.wrapping_mul(ady));
                for px_out in &mut strip_r[row][(r_sx0 as usize)..(r_sx1 as usize)] {
                    if let Some(shade) = self.sample_bg_pixel(
                        u >> 9,
                        v >> 9,
                        bg_map_base,
                        scx,
                        scy,
                        over,
                        overplane_cell,
                    ) {
                        *px_out = shade;
                    }
                    u = u.wrapping_add(adx);
                    v = v.wrapping_add(ady);
                }
            }
        }
    }

    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn render_single_obj(
        &self,
        idx: usize,
        y_start: i32,
        y_end: i32,
        parallax_scale: u16,
        strip_l: &mut [[u8; 384]; 8],
        strip_r: &mut [[u8; 384]; 8],
    ) {
        let obase = VRAM_OAM_OFFSET + (idx << 3);
        let raw_jy = i32::from(self.vram_u16(obase + 4) & 0x00FF);
        let jy = if raw_jy >= 248 { raw_jy - 256 } else { raw_jy };

        if jy + 8 > y_start && jy < y_end {
            let jp_word = self.vram_u16(obase + 2);
            let eff_lon = (jp_word & 0x8000) != 0;
            let eff_ron = (jp_word & 0x4000) != 0;
            if eff_lon || eff_ron {
                let jx = Self::sign_ext10(self.vram_u16(obase));
                let jp = Self::scale_parallax(Self::sign_ext10(jp_word), parallax_scale);
                let jca = self.vram_u16(obase + 6);
                let char_id = jca & 0x07FF;
                let plt = self.jplt[usize::from((jca >> 14) & 3)];
                let hflip = (jca & 0x2000) != 0;
                let vflip = (jca & 0x1000) != 0;

                let oy0 = jy.max(y_start);
                let oy1 = (jy + 8).min(y_end);

                if eff_lon {
                    self.draw_obj_eye(
                        jx - jp,
                        jy,
                        oy0,
                        oy1,
                        y_start,
                        char_id,
                        plt,
                        hflip,
                        vflip,
                        strip_l,
                    );
                }
                if eff_ron {
                    self.draw_obj_eye(
                        jx + jp,
                        jy,
                        oy0,
                        oy1,
                        y_start,
                        char_id,
                        plt,
                        hflip,
                        vflip,
                        strip_r,
                    );
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn render_obj_world_block(
        &self,
        obj_group: usize,
        y_start: i32,
        y_end: i32,
        parallax_scale: u16,
        strip_l: &mut [[u8; 384]; 8],
        strip_r: &mut [[u8; 384]; 8],
    ) {
        if obj_group == 0 {
            // Group 0 always iterates from `SPT0` down through `0` inclusive (`SPT0=0x3FF` -> 1024 objects).
            for idx in (0..=usize::from(self.spt[0] & 0x03FF)).rev() {
                self.render_single_obj(idx, y_start, y_end, parallax_scale, strip_l, strip_r);
            }
            return;
        }

        let mut idx = usize::from(self.spt[obj_group] & 0x03FF);
        let stop = usize::from(self.spt[obj_group - 1] & 0x03FF);
        for _ in 0..1024 {
            if idx == stop {
                break;
            }
            self.render_single_obj(idx, y_start, y_end, parallax_scale, strip_l, strip_r);
            idx = idx.wrapping_sub(1) & 0x03FF;
        }
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn draw_obj_eye(
        &self,
        ox: i32,
        oy: i32,
        oy0: i32,
        oy1: i32,
        y_start: i32,
        char_id: u16,
        plt: u16,
        hflip: bool,
        vflip: bool,
        strip: &mut [[u8; 384]; 8],
    ) {
        let sx0 = ox.max(0);
        let sx1 = (ox + 8).min(384);
        if sx0 >= sx1 {
            return;
        }
        for screen_y in oy0..oy1 {
            let row = (screen_y - y_start) as usize;
            let raw_ty = (screen_y - oy) as usize;
            let ty = if vflip { 7 - raw_ty } else { raw_ty };
            for screen_x in sx0..sx1 {
                let raw_tx = (screen_x - ox) as usize;
                let tx = if hflip { 7 - raw_tx } else { raw_tx };
                let px = self.read_char_pixel(char_id, tx, ty);
                if px != 0 {
                    strip[row][screen_x as usize] = ((plt >> (px * 2)) & 3) as u8;
                }
            }
        }
    }

    // ---- Brightness, Column-Table Shading & All 5 Stereoscopic Presentation Modes ----

    /// Computes base 8-bit LED luminance `[0, shade1, shade2, shade3]` from `BRT1`/`BRT2`/`BRT3`.
    #[inline]
    pub fn base_brightness_levels(&self) -> [u8; 4] {
        let b1 = u32::from(self.brt1);
        let b2 = u32::from(self.brt2);
        let b3 = b1 + b2 + u32::from(self.brt3);
        [
            0,
            (b1 * 2).min(255) as u8,
            (b2 * 2).min(255) as u8,
            (b3 * 2).min(255) as u8,
        ]
    }

    /// Effective flat-panel Column-Table gain (`255`).
    ///
    /// On real VIP hardware, Column Table low bytes encode mirror-velocity Column Length
    /// (in 200 ns units, ~`0xFE` at slow edges down to ~`0x4E` across the fast center) to
    /// produce uniform physical pixel width and brightness across the oscillating mirror sweep —
    /// they must NOT attenuate flat-panel luminance.
    #[inline]
    pub const fn column_table_gain(&self, _eye: u8, _x: usize) -> u8 {
        255
    }

    /// Composites a `(left, right)` luminance pair into RGBA8888 matching
    /// `apps/web/src/renderer/calibration.ts::compositeVbStereoPixel` bit-for-bit.
    #[inline(always)]
    pub const fn composite_stereo_pixel(
        l: u8,
        r: u8,
        mode: VbStereoMode,
        eye_select: VbEyeSelect,
        anaglyph_ghosting: u8,
    ) -> [u8; 4] {
        match mode {
            VbStereoMode::MonochromeRed => {
                let v = match eye_select {
                    VbEyeSelect::Left => l,
                    VbEyeSelect::Right => r,
                };
                [v, 0, 0, 255]
            }
            VbStereoMode::Grayscale => {
                let v = match eye_select {
                    VbEyeSelect::Left => l,
                    VbEyeSelect::Right => r,
                };
                [v, v, v, 255]
            }
            VbStereoMode::AnaglyphRedBlue => {
                let g = if anaglyph_ghosting > 100 {
                    100i32
                } else {
                    anaglyph_ghosting as i32
                };
                let bleed_l = (l as i32) - ((r as i32 * g + 200) / 400);
                let bleed_r = (r as i32) - ((l as i32 * g + 200) / 400);
                let out_l = if bleed_l < 0 { 0 } else { bleed_l as u8 };
                let out_r = if bleed_r < 0 { 0 } else { bleed_r as u8 };
                [out_l, 0, out_r, 255]
            }
            VbStereoMode::AnaglyphRedCyan | VbStereoMode::SideBySide3d => {
                let g = if anaglyph_ghosting > 100 {
                    100i32
                } else {
                    anaglyph_ghosting as i32
                };
                let bleed_l = (l as i32) - ((r as i32 * g + 200) / 400);
                let bleed_r = (r as i32) - ((l as i32 * g + 200) / 400);
                let out_l = if bleed_l < 0 { 0 } else { bleed_l as u8 };
                let out_r = if bleed_r < 0 { 0 } else { bleed_r as u8 };
                [out_l, out_r, out_r, 255]
            }
        }
    }

    /// Presents the active dual-eye display framebuffers (`L[disp_fb]`, `R[disp_fb]`) to `sink`
    /// in the active [`VbConfig`] stereoscopic presentation mode (`384×224` or `768×224` SBS 3D).
    pub fn present_to_sink(&self, sink: &mut dyn VideoSink, config: VbConfig) {
        let cfg = config.normalized();
        let (width, height) = cfg.stereo_mode.output_dimensions();

        if let Some(mut surface) = sink.surface_mut(0, width, height, PixelFormat::Rgba8888) {
            if (self.dpctrl & (dp_bits::DISP | dp_bits::SYNCE)) != (dp_bits::DISP | dp_bits::SYNCE)
            {
                surface.clear_rgba8888([0, 0, 0, 255]);
            } else {
                let brt = self.base_brightness_levels();
                let fb = self.disp_fb & 1;
                let l_base = Self::fb_base_offset(0, fb);
                let r_base = Self::fb_base_offset(1, fb);
                let stride = surface.stride_bytes as usize;
                let pixels = surface.pixels;

                if cfg.stereo_mode == VbStereoMode::SideBySide3d {
                    let eye_w = VB_DISPLAY_WIDTH as usize;
                    for y_group in 0..56usize {
                        let y0 = y_group * 4;
                        let r0 = y0 * stride;
                        let r1 = (y0 + 1) * stride;
                        let r2 = (y0 + 2) * stride;
                        let r3 = (y0 + 3) * stride;
                        for x in 0..eye_w {
                            let col_off = (x << 6) | y_group;
                            let bl = self.dram[l_base + col_off];
                            let br = self.dram[r_base + col_off];
                            let lx_off = x * 4;
                            let rx_off = (eye_w + x) * 4;

                            let l0 = brt[(bl & 3) as usize];
                            let l1 = brt[((bl >> 2) & 3) as usize];
                            let l2 = brt[((bl >> 4) & 3) as usize];
                            let l3 = brt[((bl >> 6) & 3) as usize];

                            let c0 = brt[(br & 3) as usize];
                            let c1 = brt[((br >> 2) & 3) as usize];
                            let c2 = brt[((br >> 4) & 3) as usize];
                            let c3 = brt[((br >> 6) & 3) as usize];

                            pixels[r0 + lx_off..r0 + lx_off + 4].copy_from_slice(&[l0, 0, 0, 255]);
                            pixels[r1 + lx_off..r1 + lx_off + 4].copy_from_slice(&[l1, 0, 0, 255]);
                            pixels[r2 + lx_off..r2 + lx_off + 4].copy_from_slice(&[l2, 0, 0, 255]);
                            pixels[r3 + lx_off..r3 + lx_off + 4].copy_from_slice(&[l3, 0, 0, 255]);

                            pixels[r0 + rx_off..r0 + rx_off + 4].copy_from_slice(&[c0, 0, 0, 255]);
                            pixels[r1 + rx_off..r1 + rx_off + 4].copy_from_slice(&[c1, 0, 0, 255]);
                            pixels[r2 + rx_off..r2 + rx_off + 4].copy_from_slice(&[c2, 0, 0, 255]);
                            pixels[r3 + rx_off..r3 + rx_off + 4].copy_from_slice(&[c3, 0, 0, 255]);
                        }
                    }
                    debug_assert_eq!(width, VB_SBS_DISPLAY_WIDTH);
                } else {
                    let eye_w = VB_DISPLAY_WIDTH as usize;
                    let mode = cfg.stereo_mode;
                    let eye_sel = cfg.eye_select;
                    let ghost = cfg.anaglyph_ghosting;

                    for y_group in 0..56usize {
                        let y0 = y_group * 4;
                        let r0 = y0 * stride;
                        let r1 = (y0 + 1) * stride;
                        let r2 = (y0 + 2) * stride;
                        let r3 = (y0 + 3) * stride;
                        for x in 0..eye_w {
                            let col_off = (x << 6) | y_group;
                            let bl = self.dram[l_base + col_off];
                            let br = self.dram[r_base + col_off];
                            let x_off = x * 4;

                            let p0 = Self::composite_stereo_pixel(
                                brt[(bl & 3) as usize],
                                brt[(br & 3) as usize],
                                mode,
                                eye_sel,
                                ghost,
                            );
                            let p1 = Self::composite_stereo_pixel(
                                brt[((bl >> 2) & 3) as usize],
                                brt[((br >> 2) & 3) as usize],
                                mode,
                                eye_sel,
                                ghost,
                            );
                            let p2 = Self::composite_stereo_pixel(
                                brt[((bl >> 4) & 3) as usize],
                                brt[((br >> 4) & 3) as usize],
                                mode,
                                eye_sel,
                                ghost,
                            );
                            let p3 = Self::composite_stereo_pixel(
                                brt[((bl >> 6) & 3) as usize],
                                brt[((br >> 6) & 3) as usize],
                                mode,
                                eye_sel,
                                ghost,
                            );

                            pixels[r0 + x_off..r0 + x_off + 4].copy_from_slice(&p0);
                            pixels[r1 + x_off..r1 + x_off + 4].copy_from_slice(&p1);
                            pixels[r2 + x_off..r2 + x_off + 4].copy_from_slice(&p2);
                            pixels[r3 + x_off..r3 + x_off + 4].copy_from_slice(&p3);
                        }
                    }
                    debug_assert_eq!(width, VB_DISPLAY_WIDTH);
                }
            }
        }

        sink.present(
            0,
            width,
            height,
            PixelFormat::Rgba8888,
            InterlaceField::Progressive,
        );
    }

    /// Captures deterministic VIP register & timing state for `WMLT` SaveStates.
    pub fn save_state(&self) -> VbVipSaveState {
        VbVipSaveState {
            intpnd: self.intpnd,
            intenb: self.intenb,
            dpctrl: self.dpctrl,
            xpctrl: self.xpctrl,
            brt1: self.brt1,
            brt2: self.brt2,
            brt3: self.brt3,
            rest: self.rest,
            frmcyc: self.frmcyc,
            spt: self.spt,
            gplt: self.gplt,
            jplt: self.jplt,
            bkcol: self.bkcol,
            disp_fb: self.disp_fb,
            draw_fb: self.draw_fb,
            fclk: self.fclk,
            game_frame_counter: self.game_frame_counter,
            xp_busy: self.xp_busy,
            xp_overtime: self.xp_overtime,
            xp_sb: self.xp_sb,
            lfb_busy: self.lfb_busy,
            rfb_busy: self.rfb_busy,
            lfb_done: self.lfb_done,
            rfb_done: self.rfb_done,
            frame_started: self.frame_started,
            coltable_l_written: self.coltable_l_written,
            coltable_r_written: self.coltable_r_written,
            cta_l: self.cta_l,
            cta_r: self.cta_r,
        }
    }

    /// Restores deterministic VIP register & timing state from `WMLT` SaveState.
    pub fn load_state(&mut self, st: &VbVipSaveState) {
        self.intpnd = st.intpnd;
        self.intenb = st.intenb;
        self.dpctrl = st.dpctrl;
        self.xpctrl = st.xpctrl;
        self.brt1 = st.brt1;
        self.brt2 = st.brt2;
        self.brt3 = st.brt3;
        self.rest = st.rest;
        self.frmcyc = st.frmcyc;
        self.spt = st.spt;
        self.gplt = st.gplt;
        self.jplt = st.jplt;
        self.bkcol = st.bkcol;
        self.disp_fb = st.disp_fb & 1;
        self.draw_fb = st.draw_fb & 1;
        self.fclk = st.fclk;
        self.game_frame_counter = st.game_frame_counter;
        self.xp_busy = st.xp_busy;
        self.xp_overtime = st.xp_overtime;
        self.xp_sb = st.xp_sb;
        self.lfb_busy = st.lfb_busy;
        self.rfb_busy = st.rfb_busy;
        self.lfb_done = st.lfb_done;
        self.rfb_done = st.rfb_done;
        self.frame_started = st.frame_started;
        self.coltable_l_written = st.coltable_l_written;
        self.coltable_r_written = st.coltable_r_written;
        self.cta_l = st.cta_l;
        self.cta_r = st.cta_r;
    }
}
