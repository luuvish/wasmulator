// SPDX-License-Identifier: MIT
//! Sega Saturn VDP2 (`512 KiB` VRAM, `4 KiB` CRAM RGB555/RGB888, Full Registers `0x000..=0x11E`,
//! Dynamic `TVMD` Resolution & Interlace/Deinterlace State, Rotation Parameter Tables `RA`/`RB`,
//! and Dual/Line Window Evaluation).

use alloc::vec;
use alloc::vec::Vec;

#[cfg(feature = "serde")]
use serde::{Deserialize, Serialize};
use wasmulator_core_api::InterlaceField;

use crate::util::{decode_saturn_rgb555, decode_saturn_rgb888, sign_extend_9, sign_extend_u32};

/// VDP2 VRAM size (`512 KiB = 0x8_0000` bytes, big-endian across banks A0/A1/B0/B1).
pub const VDP2_VRAM_BYTES: usize = 512 * 1024;
/// VDP2 VRAM byte address mask.
pub const VDP2_VRAM_MASK: u32 = (VDP2_VRAM_BYTES as u32) - 1;
/// VDP2 Color RAM size (`4 KiB = 0x1000` bytes, big-endian).
pub const VDP2_CRAM_BYTES: usize = 4096;
/// VDP2 Color RAM byte address mask.
pub const VDP2_CRAM_MASK: u32 = (VDP2_CRAM_BYTES as u32) - 1;
/// Number of 16-bit VDP2 registers covering `0x000..=0x11E` (`0x120 / 2 = 144`).
pub const VDP2_REG_COUNT: usize = 144;

/// VDP2 MMIO register byte offsets (`0x05F8_0000..=0x05F8_011E`).
pub mod vdp2_reg {
    pub const TVMD: u32 = 0x000;
    pub const EXTEN: u32 = 0x002;
    pub const TVSTAT: u32 = 0x004;
    pub const VRSIZE: u32 = 0x006;
    pub const HCNT: u32 = 0x008;
    pub const VCNT: u32 = 0x00A;
    pub const RAMCTL: u32 = 0x00E;
    pub const CYCA0L: u32 = 0x010;
    pub const CYCA0U: u32 = 0x012;
    pub const CYCA1L: u32 = 0x014;
    pub const CYCA1U: u32 = 0x016;
    pub const CYCB0L: u32 = 0x018;
    pub const CYCB0U: u32 = 0x01A;
    pub const CYCB1L: u32 = 0x01C;
    pub const CYCB1U: u32 = 0x01E;
    pub const BGON: u32 = 0x020;
    pub const MZCTL: u32 = 0x022;
    pub const SFSEL: u32 = 0x024;
    pub const SFCODE: u32 = 0x026;
    pub const CHCTLA: u32 = 0x028;
    pub const CHCTLB: u32 = 0x02A;
    pub const BMPNA: u32 = 0x02C;
    pub const BMPNB: u32 = 0x02E;
    pub const PNCN0: u32 = 0x030;
    pub const PNCN1: u32 = 0x032;
    pub const PNCN2: u32 = 0x034;
    pub const PNCN3: u32 = 0x036;
    pub const PNCR: u32 = 0x038;
    pub const PLSZ: u32 = 0x03A;
    pub const MPOFN: u32 = 0x03C;
    pub const MPOFR: u32 = 0x03E;
    pub const MPABN0: u32 = 0x040;
    pub const MPCDN0: u32 = 0x042;
    pub const MPABN1: u32 = 0x044;
    pub const MPCDN1: u32 = 0x046;
    pub const MPABN2: u32 = 0x048;
    pub const MPCDN2: u32 = 0x04A;
    pub const MPABN3: u32 = 0x04C;
    pub const MPCDN3: u32 = 0x04E;
    pub const MPABRA: u32 = 0x050;
    pub const MPCDRA: u32 = 0x052;
    pub const MPEFRA: u32 = 0x054;
    pub const MPGHRA: u32 = 0x056;
    pub const MPIJRA: u32 = 0x058;
    pub const MPKLRA: u32 = 0x05A;
    pub const MPMNRA: u32 = 0x05C;
    pub const MPOPRA: u32 = 0x05E;
    pub const MPABRB: u32 = 0x060;
    pub const MPCDRB: u32 = 0x062;
    pub const MPEFRB: u32 = 0x064;
    pub const MPGHRB: u32 = 0x066;
    pub const MPIJRB: u32 = 0x068;
    pub const MPKLRB: u32 = 0x06A;
    pub const MPMNRB: u32 = 0x06C;
    pub const MPOPRB: u32 = 0x06E;
    pub const SCXIN0: u32 = 0x070;
    pub const SCXDN0: u32 = 0x072;
    pub const SCYIN0: u32 = 0x074;
    pub const SCYDN0: u32 = 0x076;
    pub const ZMXIN0: u32 = 0x078;
    pub const ZMXDN0: u32 = 0x07A;
    pub const ZMYIN0: u32 = 0x07C;
    pub const ZMYDN0: u32 = 0x07E;
    pub const SCXIN1: u32 = 0x080;
    pub const SCXDN1: u32 = 0x082;
    pub const SCYIN1: u32 = 0x084;
    pub const SCYDN1: u32 = 0x086;
    pub const ZMXIN1: u32 = 0x088;
    pub const ZMXDN1: u32 = 0x08A;
    pub const ZMYIN1: u32 = 0x08C;
    pub const ZMYDN1: u32 = 0x08E;
    pub const SCXN2: u32 = 0x090;
    pub const SCYN2: u32 = 0x092;
    pub const SCXN3: u32 = 0x094;
    pub const SCYN3: u32 = 0x096;
    pub const ZMCTL: u32 = 0x098;
    pub const SCRCTL: u32 = 0x09A;
    pub const VCSTAU: u32 = 0x09C;
    pub const VCSTAL: u32 = 0x09E;
    pub const LSTA0U: u32 = 0x0A0;
    pub const LSTA0L: u32 = 0x0A2;
    pub const LSTA1U: u32 = 0x0A4;
    pub const LSTA1L: u32 = 0x0A6;
    pub const LCTAU: u32 = 0x0A8;
    pub const LCTAL: u32 = 0x0AA;
    pub const BKTAU: u32 = 0x0AC;
    pub const BKTAL: u32 = 0x0AE;
    pub const RPMD: u32 = 0x0B0;
    pub const RPRCTL: u32 = 0x0B2;
    pub const KTCTL: u32 = 0x0B4;
    pub const KTAOF: u32 = 0x0B6;
    pub const OVPNRA: u32 = 0x0B8;
    pub const OVPNRB: u32 = 0x0BA;
    pub const RPTAU: u32 = 0x0BC;
    pub const RPTAL: u32 = 0x0BE;
    pub const WPSX0: u32 = 0x0C0;
    pub const WPSY0: u32 = 0x0C2;
    pub const WPEX0: u32 = 0x0C4;
    pub const WPEY0: u32 = 0x0C6;
    pub const WPSX1: u32 = 0x0C8;
    pub const WPSY1: u32 = 0x0CA;
    pub const WPEX1: u32 = 0x0CC;
    pub const WPEY1: u32 = 0x0CE;
    pub const WCTLA: u32 = 0x0D0;
    pub const WCTLB: u32 = 0x0D2;
    pub const WCTLC: u32 = 0x0D4;
    pub const WCTLD: u32 = 0x0D6;
    pub const LWTA0U: u32 = 0x0D8;
    pub const LWTA0L: u32 = 0x0DA;
    pub const LWTA1U: u32 = 0x0DC;
    pub const LWTA1L: u32 = 0x0DE;
    pub const SPCTL: u32 = 0x0E0;
    pub const SDCTL: u32 = 0x0E2;
    pub const CRAOFA: u32 = 0x0E4;
    pub const CRAOFB: u32 = 0x0E6;
    pub const LNCLEN: u32 = 0x0E8;
    pub const SFPRMD: u32 = 0x0EA;
    pub const CCCTL: u32 = 0x0EC;
    pub const SFCCMD: u32 = 0x0EE;
    pub const PRISA: u32 = 0x0F0;
    pub const PRISB: u32 = 0x0F2;
    pub const PRISC: u32 = 0x0F4;
    pub const PRISD: u32 = 0x0F6;
    pub const PRINA: u32 = 0x0F8;
    pub const PRINB: u32 = 0x0FA;
    pub const PRIR: u32 = 0x0FC;
    pub const CCRSA: u32 = 0x100;
    pub const CCRSB: u32 = 0x102;
    pub const CCRSC: u32 = 0x104;
    pub const CCRSD: u32 = 0x106;
    pub const CCRNA: u32 = 0x108;
    pub const CCRNB: u32 = 0x10A;
    pub const CCRR: u32 = 0x10C;
    pub const CCRLB: u32 = 0x10E;
    pub const CLOFEN: u32 = 0x110;
    pub const CLOFSL: u32 = 0x112;
    pub const COAR: u32 = 0x114;
    pub const COAG: u32 = 0x116;
    pub const COAB: u32 = 0x118;
    pub const COBR: u32 = 0x11A;
    pub const COBG: u32 = 0x11C;
    pub const COBB: u32 = 0x11E;
}

/// Deinterlacing algorithm applied when VDP2 `TVMD.LSMD` outputs interlaced frames (`×448/480/512`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub enum DeinterlaceMode {
    /// Blend / line-double active field (zero combing artifacts on fast motion).
    #[default]
    Bob,
    /// Interleave even & odd fields across consecutive frames for full vertical sharpness.
    Weave,
}

/// Decoded VDP2 Color RAM mode (`RAMCTL` bits `13..=12`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum CramMode {
    /// 1024 × 16-bit RGB555 (mirrored across lower/upper `2 KiB`).
    Rgb555Mirrored1024,
    /// 2048 × 16-bit RGB555 (`4 KiB`).
    Rgb555Full2048,
    /// 1024 × 32-bit RGB888 (`4 KiB`).
    Rgb888Full1024,
}

/// Decoded 96-byte (`0x60`) VDP2 Rotation Parameter Table (`RA` or `RB`).
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct RotationParams {
    pub xst: f32,
    pub yst: f32,
    pub zst: f32,
    pub dxst: f32,
    pub dyst: f32,
    pub dx: f32,
    pub dy: f32,
    pub mat_a: f32,
    pub mat_b: f32,
    pub mat_c: f32,
    pub mat_d: f32,
    pub mat_e: f32,
    pub mat_f: f32,
    pub px: f32,
    pub py: f32,
    pub pz: f32,
    pub cx: f32,
    pub cy: f32,
    pub cz: f32,
    pub mx: f32,
    pub my: f32,
    pub kx: f32,
    pub ky: f32,
    /// Coefficient table start address in 16.16 fixed-point word/dword units.
    pub kast: f32,
    pub dkast: f32,
    pub dkax: f32,
}

impl RotationParams {
    /// Reads one 96-byte big-endian Rotation Parameter Table (`RA` at `base`, `RB` at `base + 0x80`)
    /// from VDP2 VRAM.
    pub fn read_from_vram(vram: &[u8], base_addr: u32) -> Self {
        let r32 = |off: u32| -> u32 {
            let a = (base_addr.wrapping_add(off) & VDP2_VRAM_MASK & !3) as usize;
            u32::from_be_bytes([vram[a], vram[a + 1], vram[a + 2], vram[a + 3]])
        };
        let r16 = |off: u32| -> u16 {
            let a = (base_addr.wrapping_add(off) & VDP2_VRAM_MASK & !1) as usize;
            u16::from_be_bytes([vram[a], vram[a + 1]])
        };
        let fp = |raw: u32, bits: u32| -> f32 { sign_extend_u32(raw, bits) as f32 / 65536.0 };
        let s14 = |raw: u16| -> f32 { (((raw << 2) as i16) >> 2) as f32 };

        let mat_a = fp(r32(0x1C), 20);
        let mat_b = fp(r32(0x20), 20);
        let mat_c = fp(r32(0x24), 20);
        let mat_d = fp(r32(0x28), 20);
        let mat_e = fp(r32(0x2C), 20);
        let mat_f = fp(r32(0x30), 20);

        Self {
            xst: fp(r32(0x00), 29),
            yst: fp(r32(0x04), 29),
            zst: fp(r32(0x08), 29),
            dxst: fp(r32(0x0C), 19),
            dyst: fp(r32(0x10), 19),
            dx: fp(r32(0x14), 19),
            dy: fp(r32(0x18), 19),
            mat_a,
            mat_b,
            mat_c,
            mat_d,
            mat_e,
            mat_f,
            px: s14(r16(0x34)),
            py: s14(r16(0x36)),
            pz: s14(r16(0x38)),
            cx: s14(r16(0x3C)),
            cy: s14(r16(0x3E)),
            cz: s14(r16(0x40)),
            mx: fp(r32(0x44), 30),
            my: fp(r32(0x48), 30),
            kx: fp(r32(0x4C), 24),
            ky: fp(r32(0x50), 24),
            kast: r32(0x54) as f32 / 65536.0,
            dkast: fp(r32(0x58), 26),
            dkax: fp(r32(0x5C), 26),
        }
    }
}

/// Complete Sega Saturn VDP2 state (`512 KiB` VRAM, `4 KiB` CRAM, 144 × 16-bit registers
/// `0x000..=0x11E`, scanline/field status, and weave deinterlace buffer).
#[derive(Clone, Debug)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct Vdp2 {
    /// `512 KiB` VDP2 VRAM (big-endian).
    pub vram: Vec<u8>,
    /// `4 KiB` VDP2 Color RAM (big-endian).
    pub cram: Vec<u8>,
    /// Full VDP2 register bank (`0x000..=0x11E`).
    pub regs: Vec<u16>,
    /// True for PAL timing (`50 Hz`, `TVSTAT` bit 0 = 1), false for NTSC (`59.94 Hz`).
    pub is_pal: bool,
    /// Current scanline counter (`VCNT`).
    pub vcnt: u16,
    /// Current horizontal dot counter (`HCNT`).
    pub hcnt: u16,
    /// True during VBlank (`TVSTAT` bit 3).
    pub in_vblank: bool,
    /// True during HBlank (`TVSTAT` bit 2).
    pub in_hblank: bool,
    /// Odd field flag (`TVSTAT` bit 1) toggled every frame in interlaced modes.
    pub odd_field: bool,
    /// Monotonic CRAM modification counter for `WGP1` sprite texture cache invalidation.
    pub cram_epoch: u64,
    /// Persistent weave deinterlace framebuffer (`width × height × 4` RGBA8888, transient).
    #[cfg_attr(feature = "serde", serde(skip))]
    pub weave_buf: Vec<u8>,
    #[cfg_attr(feature = "serde", serde(skip))]
    pub weave_dims: (u16, u16),
    /// Cached 2048-entry CRAM RGBA8888 lookup table (`u32::from_ne_bytes([r, g, b, 255])`),
    /// lazily rebuilt whenever `cram_epoch` changes (transient, excluded from SaveState).
    #[cfg_attr(feature = "serde", serde(skip))]
    pub(crate) cram_rgba_lut: Vec<u32>,
    #[cfg_attr(feature = "serde", serde(skip))]
    pub(crate) cram_lut_epoch: u64,
}

impl Default for Vdp2 {
    fn default() -> Self {
        Self::new()
    }
}

impl Vdp2 {
    pub fn new() -> Self {
        Self {
            vram: vec![0u8; VDP2_VRAM_BYTES],
            cram: vec![0u8; VDP2_CRAM_BYTES],
            regs: vec![0u16; VDP2_REG_COUNT],
            is_pal: false,
            vcnt: 0,
            hcnt: 0,
            in_vblank: false,
            in_hblank: false,
            odd_field: false,
            cram_epoch: 1,
            weave_buf: Vec::new(),
            weave_dims: (0, 0),
            cram_rgba_lut: Vec::new(),
            cram_lut_epoch: 0,
        }
    }

    pub fn reset(&mut self) {
        self.vram.fill(0);
        self.cram.fill(0);
        self.regs.fill(0);
        self.vcnt = 0;
        self.hcnt = 0;
        self.in_vblank = false;
        self.in_hblank = false;
        self.odd_field = false;
        self.cram_epoch = self.cram_epoch.wrapping_add(1).max(1);
        self.weave_buf.clear();
        self.weave_dims = (0, 0);
        self.cram_lut_epoch = 0;
    }

    /// Restores memory sizing invariants after SaveState deserialization.
    pub fn post_load_restore(&mut self) {
        if self.vram.len() != VDP2_VRAM_BYTES {
            self.vram.resize(VDP2_VRAM_BYTES, 0);
        }
        if self.cram.len() != VDP2_CRAM_BYTES {
            self.cram.resize(VDP2_CRAM_BYTES, 0);
        }
        if self.regs.len() != VDP2_REG_COUNT {
            self.regs.resize(VDP2_REG_COUNT, 0);
        }
        self.weave_buf.clear();
        self.weave_dims = (0, 0);
        self.cram_lut_epoch = 0;
    }

    // ---- Register Access (`0x000..=0x11E`) ----

    #[inline]
    pub fn reg(&self, offset: u32) -> u16 {
        let idx = ((offset & 0x1FE) >> 1) as usize;
        if idx < self.regs.len() {
            self.regs[idx]
        } else {
            0
        }
    }

    #[inline]
    pub fn set_reg(&mut self, offset: u32, val: u16) {
        let idx = ((offset & 0x1FE) >> 1) as usize;
        if idx < self.regs.len() {
            self.regs[idx] = val;
            if (offset & 0x1FE) == vdp2_reg::RAMCTL {
                self.cram_epoch = self.cram_epoch.wrapping_add(1).max(1);
            }
        }
    }

    /// Reads a 16-bit VDP2 MMIO register (synthesizing live `TVSTAT`/`HCNT`/`VCNT`).
    pub fn reg_read_u16(&self, offset: u32) -> u16 {
        match offset & 0x1FE {
            vdp2_reg::TVSTAT => {
                let mut st = self.reg(vdp2_reg::TVSTAT) & 0x0300;
                if self.in_vblank {
                    st |= 1 << 3;
                }
                if self.in_hblank {
                    st |= 1 << 2;
                }
                if self.odd_field {
                    st |= 1 << 1;
                }
                if self.is_pal {
                    st |= 1 << 0;
                }
                st
            }
            vdp2_reg::HCNT => self.hcnt & 0x03FF,
            vdp2_reg::VCNT => self.vcnt & 0x03FF,
            off => self.reg(off),
        }
    }

    /// Writes a 16-bit VDP2 MMIO register.
    #[inline]
    pub fn reg_write_u16(&mut self, offset: u32, val: u16) {
        self.set_reg(offset, val);
    }

    /// Reads a 32-bit big-endian pair of VDP2 registers.
    #[inline]
    pub fn reg_read_u32(&self, offset: u32) -> u32 {
        let hi = self.reg_read_u16(offset) as u32;
        let lo = self.reg_read_u16(offset.wrapping_add(2)) as u32;
        (hi << 16) | lo
    }

    /// Writes a 32-bit big-endian pair of VDP2 registers.
    #[inline]
    pub fn reg_write_u32(&mut self, offset: u32, val: u32) {
        self.reg_write_u16(offset, (val >> 16) as u16);
        self.reg_write_u16(offset.wrapping_add(2), val as u16);
    }

    // ---- Big-Endian VRAM Accessors (`0x05E0_0000..=0x05E7_FFFF`) ----

    #[inline]
    pub fn vram_read_u8(&self, addr: u32) -> u8 {
        self.vram[(addr & VDP2_VRAM_MASK) as usize]
    }

    #[inline]
    pub fn vram_read_u16(&self, addr: u32) -> u16 {
        let a = (addr & VDP2_VRAM_MASK & !1) as usize;
        u16::from_be_bytes([self.vram[a], self.vram[a + 1]])
    }

    #[inline]
    pub fn vram_read_u32(&self, addr: u32) -> u32 {
        let a = (addr & VDP2_VRAM_MASK & !3) as usize;
        u32::from_be_bytes([
            self.vram[a],
            self.vram[a + 1],
            self.vram[a + 2],
            self.vram[a + 3],
        ])
    }

    #[inline]
    pub fn vram_write_u8(&mut self, addr: u32, val: u8) {
        self.vram[(addr & VDP2_VRAM_MASK) as usize] = val;
    }

    #[inline]
    pub fn vram_write_u16(&mut self, addr: u32, val: u16) {
        let a = (addr & VDP2_VRAM_MASK & !1) as usize;
        let b = val.to_be_bytes();
        self.vram[a] = b[0];
        self.vram[a + 1] = b[1];
    }

    #[inline]
    pub fn vram_write_u32(&mut self, addr: u32, val: u32) {
        let a = (addr & VDP2_VRAM_MASK & !3) as usize;
        let b = val.to_be_bytes();
        self.vram[a..a + 4].copy_from_slice(&b);
    }

    // ---- Big-Endian CRAM Accessors (`0x05F0_0000..=0x05F0_0FFF`) ----

    #[inline]
    pub fn cram_mode(&self) -> CramMode {
        match (self.reg(vdp2_reg::RAMCTL) >> 12) & 3 {
            0 => CramMode::Rgb555Mirrored1024,
            1 => CramMode::Rgb555Full2048,
            _ => CramMode::Rgb888Full1024,
        }
    }

    #[inline]
    fn cram_addr(&self, addr: u32) -> usize {
        if self.cram_mode() == CramMode::Rgb555Mirrored1024 {
            (addr & 0x7FF) as usize
        } else {
            (addr & VDP2_CRAM_MASK) as usize
        }
    }

    #[inline]
    pub fn cram_read_u16(&self, addr: u32) -> u16 {
        let a = self.cram_addr(addr & !1);
        u16::from_be_bytes([self.cram[a], self.cram[a + 1]])
    }

    #[inline]
    pub fn cram_read_u32(&self, addr: u32) -> u32 {
        let a = self.cram_addr(addr & !3);
        u32::from_be_bytes([
            self.cram[a],
            self.cram[a + 1],
            self.cram[a + 2],
            self.cram[a + 3],
        ])
    }

    #[inline]
    pub fn cram_write_u16(&mut self, addr: u32, val: u16) {
        let b = val.to_be_bytes();
        if self.cram_mode() == CramMode::Rgb555Mirrored1024 {
            let a = (addr & 0x7FE) as usize;
            self.cram[a] = b[0];
            self.cram[a + 1] = b[1];
            self.cram[a + 0x800] = b[0];
            self.cram[a + 0x801] = b[1];
        } else {
            let a = (addr & VDP2_CRAM_MASK & !1) as usize;
            self.cram[a] = b[0];
            self.cram[a + 1] = b[1];
        }
        self.cram_epoch = self.cram_epoch.wrapping_add(1).max(1);
    }

    #[inline]
    pub fn cram_write_u32(&mut self, addr: u32, val: u32) {
        let b = val.to_be_bytes();
        if self.cram_mode() == CramMode::Rgb555Mirrored1024 {
            let a = (addr & 0x7FC) as usize;
            self.cram[a..a + 4].copy_from_slice(&b);
            self.cram[a + 0x800..a + 0x804].copy_from_slice(&b);
        } else {
            let a = (addr & VDP2_CRAM_MASK & !3) as usize;
            self.cram[a..a + 4].copy_from_slice(&b);
        }
        self.cram_epoch = self.cram_epoch.wrapping_add(1).max(1);
    }

    /// Ensures the cached 2048-entry CRAM RGBA8888 LUT (`u32::from_ne_bytes([r, g, b, 255])`)
    /// is synchronized with `cram` and `RAMCTL.CRMD`, rebuilding lazily only when `cram_epoch`
    /// changes. All three CRAM modes mirror/populate all 2048 entries so callers can index
    /// directly via `lut[idx & 0x7FF]` with zero mode branches or bounds checks.
    pub fn ensure_cram_rgba_lut(&mut self) -> &[u32; 2048] {
        if self.cram_lut_epoch != self.cram_epoch || self.cram_rgba_lut.len() != 2048 {
            if self.cram_rgba_lut.len() != 2048 {
                self.cram_rgba_lut.resize(2048, 0);
            }
            match self.cram_mode() {
                CramMode::Rgb555Mirrored1024 => {
                    for i in 0..1024usize {
                        let off = i * 2;
                        let word = u16::from_be_bytes([self.cram[off], self.cram[off + 1]]);
                        let px = u32::from_ne_bytes(decode_saturn_rgb555(word, 255));
                        self.cram_rgba_lut[i] = px;
                        self.cram_rgba_lut[i + 1024] = px;
                    }
                }
                CramMode::Rgb555Full2048 => {
                    for i in 0..2048usize {
                        let off = i * 2;
                        let word = u16::from_be_bytes([self.cram[off], self.cram[off + 1]]);
                        self.cram_rgba_lut[i] = u32::from_ne_bytes(decode_saturn_rgb555(word, 255));
                    }
                }
                CramMode::Rgb888Full1024 => {
                    for i in 0..1024usize {
                        let off = i * 4;
                        let word = u32::from_be_bytes([
                            self.cram[off],
                            self.cram[off + 1],
                            self.cram[off + 2],
                            self.cram[off + 3],
                        ]);
                        let px = u32::from_ne_bytes(decode_saturn_rgb888(word, 255));
                        self.cram_rgba_lut[i] = px;
                        self.cram_rgba_lut[i + 1024] = px;
                    }
                }
            }
            self.cram_lut_epoch = self.cram_epoch;
        }
        self.cram_rgba_lut
            .as_slice()
            .try_into()
            .expect("cram_rgba_lut always has 2048 entries")
    }

    /// Returns a reference to the cached 2048-entry CRAM RGBA8888 LUT if it is already up to date.
    #[inline]
    pub fn cram_rgba_lut_if_fresh(&self) -> Option<&[u32; 2048]> {
        if self.cram_lut_epoch == self.cram_epoch && self.cram_rgba_lut.len() == 2048 {
            self.cram_rgba_lut.as_slice().try_into().ok()
        } else {
            None
        }
    }

    /// Looks up color entry `index` in CRAM according to `RAMCTL.CRMD` (RGB555 or RGB888)
    /// and returns `[r, g, b, 255]`.
    #[inline]
    pub fn cram_color_rgba(&self, index: usize) -> [u8; 4] {
        if self.cram_lut_epoch == self.cram_epoch && self.cram_rgba_lut.len() == 2048 {
            return self.cram_rgba_lut[index & 0x7FF].to_ne_bytes();
        }
        match self.cram_mode() {
            CramMode::Rgb555Mirrored1024 => {
                let off = (index & 0x3FF) * 2;
                let word = u16::from_be_bytes([self.cram[off], self.cram[off + 1]]);
                decode_saturn_rgb555(word, 255)
            }
            CramMode::Rgb555Full2048 => {
                let off = (index & 0x7FF) * 2;
                let word = u16::from_be_bytes([self.cram[off], self.cram[off + 1]]);
                decode_saturn_rgb555(word, 255)
            }
            CramMode::Rgb888Full1024 => {
                let off = (index & 0x3FF) * 4;
                let word = u32::from_be_bytes([
                    self.cram[off],
                    self.cram[off + 1],
                    self.cram[off + 2],
                    self.cram[off + 3],
                ]);
                decode_saturn_rgb888(word, 255)
            }
        }
    }

    // ---- Dynamic Display Resolution & Interlacing from TVMD ----

    /// Returns `(width, height)` derived from `TVMD` (`320×224`, `352×224`, `320×240`, `352×240`,
    /// hi-res `640/704`, double-density interlaced `×448/480` NTSC or `×512` PAL).
    pub fn display_dimensions(&self) -> (u16, u16) {
        let tvmd = self.reg(vdp2_reg::TVMD);
        let width: u16 = match tvmd & 0x7 {
            0 | 4 => 320,
            1 | 5 => 352,
            2 | 6 => 640,
            _ => 704,
        };
        let base_h: u16 = match (tvmd >> 4) & 0x3 {
            0 => 224,
            1 => 240,
            _ => {
                if self.is_pal {
                    256
                } else {
                    240
                }
            }
        };
        let lsmd = (tvmd >> 6) & 0x3;
        let height = if lsmd == 3 { base_h * 2 } else { base_h };
        (width, height)
    }

    /// True if `TVMD.DISP` (bit 15) enables active screen output.
    #[inline]
    pub fn display_enabled(&self) -> bool {
        (self.reg(vdp2_reg::TVMD) & 0x8000) != 0
    }

    /// True if horizontal resolution is hi-res (`640` or `704` pixels).
    #[inline]
    pub fn is_hires(&self) -> bool {
        let h = self.reg(vdp2_reg::TVMD) & 0x3;
        h >= 2
    }

    /// True if `TVMD.LSMD` selects double-density interlace (`3`, `×448/480/512`).
    #[inline]
    pub fn is_double_interlace(&self) -> bool {
        ((self.reg(vdp2_reg::TVMD) >> 6) & 0x3) == 3
    }

    /// True if `TVMD.LSMD` selects single- or double-density interlace (`2` or `3`).
    #[inline]
    pub fn is_interlaced(&self) -> bool {
        ((self.reg(vdp2_reg::TVMD) >> 6) & 0x3) >= 2
    }

    /// Returns the active [`InterlaceField`] for presentation metadata.
    #[inline]
    pub fn interlace_field(&self) -> InterlaceField {
        if !self.is_interlaced() {
            InterlaceField::Progressive
        } else if self.odd_field {
            InterlaceField::Odd
        } else {
            InterlaceField::Even
        }
    }

    /// Advances scanline counter `vcnt` (returning `true` on entering VBlank).
    pub fn step_scanline(&mut self) -> bool {
        let (_, disp_h) = self.display_dimensions();
        let active_lines = if self.is_double_interlace() {
            disp_h / 2
        } else {
            disp_h
        };
        let total_lines: u16 = if self.is_pal { 313 } else { 263 };
        let prev_vblank = self.in_vblank;
        self.vcnt = (self.vcnt + 1) % total_lines;
        if self.vcnt == 0 {
            self.odd_field = !self.odd_field;
        }
        self.in_vblank = self.vcnt >= active_lines;
        !prev_vblank && self.in_vblank
    }

    // ---- Helper Decoders for Priority, Color Calc, Color Offset, Windows & Rotation ----

    /// Returns the 3-bit priority (`0..=7`) for NBG0..3 (`layer = 0..3`) or RBG0 (`layer = 4`).
    #[inline]
    pub fn bg_priority(&self, layer: usize) -> u8 {
        match layer {
            0 => (self.reg(vdp2_reg::PRINA) & 7) as u8,
            1 => ((self.reg(vdp2_reg::PRINA) >> 8) & 7) as u8,
            2 => (self.reg(vdp2_reg::PRINB) & 7) as u8,
            3 => ((self.reg(vdp2_reg::PRINB) >> 8) & 7) as u8,
            4 => (self.reg(vdp2_reg::PRIR) & 7) as u8,
            _ => 0,
        }
    }

    /// Returns the 3-bit sprite priority from `PRISA..PRISD` for register index `idx` (`0..=7`).
    #[inline]
    pub fn sprite_priority(&self, idx: usize) -> u8 {
        let reg_off = vdp2_reg::PRISA + ((idx >> 1) as u32) * 2;
        let val = self.reg(reg_off);
        if (idx & 1) == 0 {
            (val & 7) as u8
        } else {
            ((val >> 8) & 7) as u8
        }
    }

    /// Returns the 5-bit sprite color calculation ratio (`0..=31`) from `CCRSA..CCRSD`.
    #[inline]
    pub fn sprite_cc_ratio(&self, idx: usize) -> u8 {
        let reg_off = vdp2_reg::CCRSA + ((idx >> 1) as u32) * 2;
        let val = self.reg(reg_off);
        if (idx & 1) == 0 {
            (val & 0x1F) as u8
        } else {
            ((val >> 8) & 0x1F) as u8
        }
    }

    /// Returns the 5-bit BG color calculation ratio (`0..=31`) for NBG0..3 (`0..3`), RBG0 (`4`),
    /// Line Color (`5`), Back Screen (`6`).
    #[inline]
    pub fn bg_cc_ratio(&self, layer: usize) -> u8 {
        match layer {
            0 => (self.reg(vdp2_reg::CCRNA) & 0x1F) as u8,
            1 => ((self.reg(vdp2_reg::CCRNA) >> 8) & 0x1F) as u8,
            2 => (self.reg(vdp2_reg::CCRNB) & 0x1F) as u8,
            3 => ((self.reg(vdp2_reg::CCRNB) >> 8) & 0x1F) as u8,
            4 => (self.reg(vdp2_reg::CCRR) & 0x1F) as u8,
            5 => (self.reg(vdp2_reg::CCRLB) & 0x1F) as u8,
            6 => ((self.reg(vdp2_reg::CCRLB) >> 8) & 0x1F) as u8,
            _ => 0,
        }
    }

    /// Returns signed 9-bit Color Offset A (`[-256, +255]`) as `[r, g, b]`.
    #[inline]
    pub fn color_offset_a(&self) -> [i32; 3] {
        [
            sign_extend_9(self.reg(vdp2_reg::COAR)),
            sign_extend_9(self.reg(vdp2_reg::COAG)),
            sign_extend_9(self.reg(vdp2_reg::COAB)),
        ]
    }

    /// Returns signed 9-bit Color Offset B (`[-256, +255]`) as `[r, g, b]`.
    #[inline]
    pub fn color_offset_b(&self) -> [i32; 3] {
        [
            sign_extend_9(self.reg(vdp2_reg::COBR)),
            sign_extend_9(self.reg(vdp2_reg::COBG)),
            sign_extend_9(self.reg(vdp2_reg::COBB)),
        ]
    }

    /// Returns the active color offset `[r, g, b]` in `[-256, +255]` for `layer_bit`
    /// (`0=NBG0, 1=NBG1, 2=NBG2, 3=NBG3, 4=RBG0, 5=Back, 6=Sprite`), or `[0, 0, 0]` if disabled.
    #[inline]
    pub fn color_offset_for_layer(&self, layer_bit: u8) -> [i32; 3] {
        let mask = 1u16 << layer_bit;
        if (self.reg(vdp2_reg::CLOFEN) & mask) == 0 {
            return [0, 0, 0];
        }
        if (self.reg(vdp2_reg::CLOFSL) & mask) != 0 {
            self.color_offset_b()
        } else {
            self.color_offset_a()
        }
    }

    /// Reads the Back Screen color (`BKTAU`/`BKTAL`) for scanline `y` as `[r, g, b, 255]`.
    pub fn back_screen_color(&self, y: usize) -> [u8; 4] {
        let bktau = self.reg(vdp2_reg::BKTAU);
        let bktal = self.reg(vdp2_reg::BKTAL);
        let per_line = (bktau & 0x8000) != 0;
        let base = ((((bktau & 0x7) as u32) << 16) | (bktal as u32)) << 1;
        let addr = if per_line {
            base.wrapping_add((y as u32) * 2)
        } else {
            base
        };
        let word = self.vram_read_u16(addr);
        decode_saturn_rgb555(word, 255)
    }

    /// Reads the Line Color Screen RGB color (`LCTAU`/`LCTAL`) for scanline `y` from CRAM.
    pub fn line_color_screen_color(&self, y: usize) -> [u8; 4] {
        let lctau = self.reg(vdp2_reg::LCTAU);
        let lctal = self.reg(vdp2_reg::LCTAL);
        let per_line = (lctau & 0x8000) != 0;
        let base = ((((lctau & 0x7) as u32) << 16) | (lctal as u32)) << 1;
        let addr = if per_line {
            base.wrapping_add((y as u32) * 2)
        } else {
            base
        };
        let cram_idx = (self.vram_read_u16(addr) & 0x7FF) as usize;
        self.cram_color_rgba(cram_idx)
    }

    /// Reads horizontal window bounds `(sx, ex)` (inclusive screen pixels) for Window 0 (`win=0`)
    /// or Window 1 (`win=1`) on scanline `y`, honoring both rectangular registers (`WPSX`/`WPEX`)
    /// and per-scanline Line Window Tables (`LWTA0`/`LWTA1`).
    ///
    /// Returns `None` if scanline `y` falls outside `[WPSY..=WPEY]` or if `sx > ex`.
    pub fn window_span_for_line(&self, win: usize, y: usize) -> Option<(i32, i32)> {
        let (wpsx_r, wpsy_r, wpex_r, wpey_r, lw_u_r, lw_l_r) = if win == 0 {
            (
                vdp2_reg::WPSX0,
                vdp2_reg::WPSY0,
                vdp2_reg::WPEX0,
                vdp2_reg::WPEY0,
                vdp2_reg::LWTA0U,
                vdp2_reg::LWTA0L,
            )
        } else {
            (
                vdp2_reg::WPSX1,
                vdp2_reg::WPSY1,
                vdp2_reg::WPEX1,
                vdp2_reg::WPEY1,
                vdp2_reg::LWTA1U,
                vdp2_reg::LWTA1L,
            )
        };

        let y0 = (self.reg(wpsy_r) & 0x1FF) as usize;
        let y1 = (self.reg(wpey_r) & 0x1FF) as usize;
        let lwu = self.reg(lw_u_r);
        let line_win_en = (lwu & 0x8000) != 0;

        let (raw_sx, raw_ex) = if line_win_en {
            let lwl = self.reg(lw_l_r);
            let base = ((((lwu & 0x7) as u32) << 16) | (lwl as u32)) << 1;
            let off = base.wrapping_add((y as u32) * 4);
            let sx = self.vram_read_u16(off) & 0x3FF;
            let ex = self.vram_read_u16(off.wrapping_add(2)) & 0x3FF;
            (sx, ex)
        } else {
            if y < y0 || y > y1 {
                return None;
            }
            (self.reg(wpsx_r) & 0x3FF, self.reg(wpex_r) & 0x3FF)
        };

        // Saturn hardware stores WPSX/WPEX in hi-res dot units (2 dots per normal 320/352 pixel).
        let (sx, ex) = if self.is_hires() {
            (raw_sx as i32, raw_ex as i32)
        } else {
            ((raw_sx >> 1) as i32, (raw_ex >> 1) as i32)
        };

        if sx > ex {
            None
        } else {
            Some((sx, ex))
        }
    }

    /// Evaluates the 8-bit `WCTL` window control byte for a pixel `(x, y)` against Window 0,
    /// Window 1, and Sprite Window (`in_sw`). Returns `true` if the pixel is **visible / enabled**.
    pub fn eval_window_ctrl(
        wctl: u8,
        x: i32,
        w0_span: Option<(i32, i32)>,
        w1_span: Option<(i32, i32)>,
        in_sw: bool,
    ) -> bool {
        let w0_en = (wctl & 0x02) != 0;
        let w1_en = (wctl & 0x08) != 0;
        let sw_en = (wctl & 0x20) != 0;
        if !w0_en && !w1_en && !sw_en {
            return true;
        }
        let logic_and = (wctl & 0x80) != 0;

        let check = |inside: bool, area_inside: bool| -> bool {
            if area_inside {
                inside
            } else {
                !inside
            }
        };

        let mut any_match = false;
        let mut all_match = true;

        if w0_en {
            let inside = w0_span.is_some_and(|(sx, ex)| x >= sx && x <= ex);
            let pass = check(inside, (wctl & 0x01) != 0);
            any_match |= pass;
            all_match &= pass;
        }
        if w1_en {
            let inside = w1_span.is_some_and(|(sx, ex)| x >= sx && x <= ex);
            let pass = check(inside, (wctl & 0x04) != 0);
            any_match |= pass;
            all_match &= pass;
        }
        if sw_en {
            let pass = check(in_sw, (wctl & 0x10) != 0);
            any_match |= pass;
            all_match &= pass;
        }

        if logic_and {
            all_match
        } else {
            any_match
        }
    }

    /// Reads the Rotation Parameter Table `RA` (`param_b = false`) or `RB` (`param_b = true`).
    pub fn read_rotation_params(&self, param_b: bool) -> RotationParams {
        let rptau = self.reg(vdp2_reg::RPTAU) & 0x7;
        let rptal = self.reg(vdp2_reg::RPTAL);
        let base = (((rptau as u32) << 16) | (rptal as u32)) << 1;
        let addr = if param_b {
            base.wrapping_add(0x80)
        } else {
            base
        };
        RotationParams::read_from_vram(&self.vram, addr)
    }
}
