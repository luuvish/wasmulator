// SPDX-License-Identifier: MIT
//! Clean-room synthetic Sega Mega-CD / Sega CD multi-track disc & smoke program builder
//! (`smoke_rom.rs`) covering ALL 5 required clean-room cases in `tests/suites/mcd.toml`:
//! 1. `mcd-smoke-us-ntsc-asic-2m-6button-120f`
//! 2. `mcd-smoke-jp-ntsc-3button-120f`
//! 3. `mcd-smoke-eu-pal-50hz-120f`
//! 4. `mcd-smoke-1m-cell-remap-cdc-dma-180f`
//! 5. `mcd-smoke-bram-internal-cart-persistence-120f`
//!
//! 100% original clean-room Motorola 68000 (Main + Sub) & Z80 machine code, zero external files
//! or proprietary ROM bytes.

use wasmulator_cdrom_drive::{
    build_mode1_sector, CdError, CdImage, DiscToc, TrackDescriptor, TrackMode,
    CDDA_STEREO_SAMPLES_PER_SECTOR, RAW_SECTOR_SIZE, USER_DATA_SIZE,
};
use wasmulator_runtime::sha256;

use crate::bios_hle::sub_bios_entry;
use crate::profile::{McdConfig, McdDeinterlaceMode, McdPadMode, McdRegion};

/// Well-known guest memory addresses written by the synthetic Mega-CD smoke disc for tests.
pub mod smoke_addrs {
    /// Main 68k WRAM `u16` frame counter (`$FF2000`).
    pub const MAIN_FRAME_COUNTER: u32 = 0x00FF_2000;
    /// Main 68k WRAM `u16` HINT counter (`$FF2002`, via Gate Array `$A12006` vector override).
    pub const MAIN_HINT_COUNTER: u32 = 0x00FF_2002;
    /// Main 68k WRAM `u16` Sprite 0 raw X (`$FF2004`).
    pub const MAIN_SPRITE_X: u32 = 0x00FF_2004;
    /// Main 68k WRAM `u16` Sprite 0 raw Y (`$FF2006`).
    pub const MAIN_SPRITE_Y: u32 = 0x00FF_2006;
    /// Main 68k WRAM `u8` `$A10001` version register readback (`$FF2008`, bit 5 FCD == 0).
    pub const MAIN_VERSION_REG: u32 = 0x00FF_2008;
    /// Main 68k WRAM `u8` `$400001` BRAM Cart ID readback (`$FF2009`: `0x04` or `0xFF`).
    pub const MAIN_CART_ID: u32 = 0x00FF_2009;
    /// Main 68k WRAM `u8` BRAM Cart read/write verification signature (`$FF200A`: `0x5A`).
    pub const MAIN_CART_VERIFY: u32 = 0x00FF_200A;
    /// Main 68k WRAM `u8` Player 1 pad TH=1 readback (`$FF200B`).
    pub const MAIN_PAD1_HI: u32 = 0x00FF_200B;
    /// Main 68k WRAM `u16` mirrored Sub `COMSTAT0` heartbeat (`$FF200C`).
    pub const MAIN_COMSTAT0: u32 = 0x00FF_200C;
    /// Main 68k WRAM `u16` mirrored Sub `COMSTAT1` ASIC `INT1` GFX count (`$FF200E`).
    pub const MAIN_COMSTAT1: u32 = 0x00FF_200E;
    /// Main 68k WRAM `u16` mirrored Sub `COMSTAT2` Sub Timer `INT3` count (`$FF2010`).
    pub const MAIN_COMSTAT2: u32 = 0x00FF_2010;
    /// Main 68k WRAM `u16` mirrored Sub `COMSTAT3` subsystem self-test flags (`$FF2012`):
    /// bit 0 = Font Expansion OK, bit 1 = `_BURAM` Internal BRAM OK, bit 2 = CDC sector OK,
    /// bit 3 = 1M mode active.
    pub const MAIN_COMSTAT3: u32 = 0x00FF_2012;
    /// Main 68k WRAM `u16` mirrored Sub `COMSTAT4` live 12-bit Stopwatch sample (`$FF2014`).
    pub const MAIN_COMSTAT4: u32 = 0x00FF_2014;
    /// Main 68k WRAM `u16` mirrored Sub `COMSTAT5` `INT2` (`MDINT`) count (`$FF2016`).
    pub const MAIN_COMSTAT5: u32 = 0x00FF_2016;
    /// Main 68k WRAM `u16` mirrored Sub `COMSTAT6` Word RAM handoff/swap count (`$FF2018`).
    pub const MAIN_COMSTAT6: u32 = 0x00FF_2018;

    /// Sub 68k PRG-RAM `u16` `INT1` (`GFX`) counter (`$008000`).
    pub const SUB_INT1_GFX_COUNT: u32 = 0x0000_8000;
    /// Sub 68k PRG-RAM `u16` `INT2` (`MDINT`) counter (`$008002`).
    pub const SUB_INT2_MDINT_COUNT: u32 = 0x0000_8002;
    /// Sub 68k PRG-RAM `u16` `INT3` (`TIMER`) counter (`$008004`).
    pub const SUB_INT3_TIMER_COUNT: u32 = 0x0000_8004;
    /// Sub 68k PRG-RAM `u16` `INT4` (`CDD`) counter (`$008006`).
    pub const SUB_INT4_CDD_COUNT: u32 = 0x0000_8006;
    /// Sub 68k PRG-RAM `u16` `INT5` (`CDC`) counter (`$008008`).
    pub const SUB_INT5_CDC_COUNT: u32 = 0x0000_8008;
    /// Sub 68k PRG-RAM `u16` subsystem status bitmask (`$00800A`).
    pub const SUB_STATUS_FLAGS: u32 = 0x0000_800A;
    /// Sub 68k PRG-RAM `u16` loop heartbeat (`$00800C`).
    pub const SUB_HEARTBEAT: u32 = 0x0000_800C;
    /// Sub 68k PRG-RAM `u16` Word RAM handoff / bank-swap counter (`$00800E`).
    pub const SUB_WRAM_SWAPS: u32 = 0x0000_800E;

    /// Z80 RAM heartbeat counter (`$1000`).
    pub const Z80_HEARTBEAT: u16 = 0x1000;
}

/// Named clean-room synthetic Mega-CD smoke cases matching `tests/suites/mcd.toml` (#8) 1:1.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum McdSmokeCase {
    /// `mcd-smoke-us-ntsc-asic-2m-6button-120f`
    #[default]
    UsNtscAsic2m6Button,
    /// `mcd-smoke-jp-ntsc-3button-120f`
    JpNtsc3Button,
    /// `mcd-smoke-eu-pal-50hz-120f`
    EuPal50Hz,
    /// `mcd-smoke-1m-cell-remap-cdc-dma-180f`
    Mode1mCellRemapCdcDma,
    /// `mcd-smoke-bram-internal-cart-persistence-120f`
    BramInternalCartPersistence,
}

impl McdSmokeCase {
    /// All 5 required clean-room cases in `tests/suites/mcd.toml`.
    pub const ALL: [Self; 5] = [
        Self::UsNtscAsic2m6Button,
        Self::JpNtsc3Button,
        Self::EuPal50Hz,
        Self::Mode1mCellRemapCdcDma,
        Self::BramInternalCartPersistence,
    ];

    /// Parses a `tests/suites/mcd.toml` case name into [`McdSmokeCase`].
    pub fn from_suite_name(name: &str) -> Option<Self> {
        match name.trim() {
            "mcd-smoke-us-ntsc-asic-2m-6button-120f" => Some(Self::UsNtscAsic2m6Button),
            "mcd-smoke-jp-ntsc-3button-120f" => Some(Self::JpNtsc3Button),
            "mcd-smoke-eu-pal-50hz-120f" => Some(Self::EuPal50Hz),
            "mcd-smoke-1m-cell-remap-cdc-dma-180f" => Some(Self::Mode1mCellRemapCdcDma),
            "mcd-smoke-bram-internal-cart-persistence-120f" => {
                Some(Self::BramInternalCartPersistence)
            }
            _ => None,
        }
    }

    /// Canonical `tests/suites/mcd.toml` case identifier.
    pub const fn suite_name(self) -> &'static str {
        match self {
            Self::UsNtscAsic2m6Button => "mcd-smoke-us-ntsc-asic-2m-6button-120f",
            Self::JpNtsc3Button => "mcd-smoke-jp-ntsc-3button-120f",
            Self::EuPal50Hz => "mcd-smoke-eu-pal-50hz-120f",
            Self::Mode1mCellRemapCdcDma => "mcd-smoke-1m-cell-remap-cdc-dma-180f",
            Self::BramInternalCartPersistence => "mcd-smoke-bram-internal-cart-persistence-120f",
        }
    }

    /// Recommended frame count from `tests/suites/mcd.toml`.
    pub const fn frames(self) -> u32 {
        match self {
            Self::Mode1mCellRemapCdcDma => 180,
            _ => 120,
        }
    }

    /// Authoritative [`McdConfig`] matching `tests/suites/mcd.toml` for this case.
    pub const fn config(self) -> McdConfig {
        match self {
            Self::UsNtscAsic2m6Button => McdConfig {
                region: McdRegion::Us,
                pad_mode: McdPadMode::SixButton,
                video_options: crate::profile::McdVideoOptions::new(false, false),
                bram_cart_enabled: true,
            },
            Self::JpNtsc3Button => McdConfig {
                region: McdRegion::Jp,
                pad_mode: McdPadMode::ThreeButton,
                video_options: crate::profile::McdVideoOptions::new(false, false),
                bram_cart_enabled: false,
            },
            Self::EuPal50Hz => McdConfig {
                region: McdRegion::Eu,
                pad_mode: McdPadMode::SixButton,
                video_options: crate::profile::McdVideoOptions::new(false, false),
                bram_cart_enabled: true,
            },
            Self::Mode1mCellRemapCdcDma => McdConfig {
                region: McdRegion::Us,
                pad_mode: McdPadMode::SixButton,
                video_options: crate::profile::McdVideoOptions::new(
                    McdDeinterlaceMode::Bob.is_bob(),
                    true,
                ),
                bram_cart_enabled: true,
            },
            Self::BramInternalCartPersistence => McdConfig {
                region: McdRegion::Us,
                pad_mode: McdPadMode::SixButton,
                video_options: crate::profile::McdVideoOptions::new(false, false),
                bram_cart_enabled: true,
            },
        }
    }
}

/// Minimal clean-room big-endian Motorola 68000 machine code emitter.
struct M68kAsm {
    buf: Vec<u8>,
    origin: u32,
}

impl M68kAsm {
    fn new(origin: u32) -> Self {
        Self {
            buf: Vec::with_capacity(2048),
            origin,
        }
    }

    fn pc(&self) -> u32 {
        self.origin + self.buf.len() as u32
    }

    fn align_even(&mut self) {
        if (self.buf.len() & 1) != 0 {
            self.buf.push(0);
        }
    }

    #[inline(never)]
    fn w16(&mut self, v: u16) {
        self.buf.extend_from_slice(&v.to_be_bytes());
    }

    #[inline(never)]
    fn w32(&mut self, v: u32) {
        self.buf.extend_from_slice(&v.to_be_bytes());
    }

    #[inline(never)]
    fn move_b_imm_abs(&mut self, imm: u8, addr: u32) {
        self.w16(0x13FC);
        self.w16(u16::from(imm));
        self.w32(addr);
    }

    #[inline(never)]
    fn move_w_imm_abs(&mut self, imm: u16, addr: u32) {
        self.w16(0x33FC);
        self.w16(imm);
        self.w32(addr);
    }

    #[inline(never)]
    fn move_l_imm_abs(&mut self, imm: u32, addr: u32) {
        self.w16(0x23FC);
        self.w32(imm);
        self.w32(addr);
    }

    #[inline(never)]
    fn move_b_abs_to_abs(&mut self, src: u32, dst: u32) {
        self.w16(0x13F9);
        self.w32(src);
        self.w32(dst);
    }

    #[inline(never)]
    fn move_w_abs_to_abs(&mut self, src: u32, dst: u32) {
        self.w16(0x33F9);
        self.w32(src);
        self.w32(dst);
    }

    #[inline(never)]
    fn move_b_abs_to_dn(&mut self, src: u32, dn: u16) {
        self.w16(0x1039 | ((dn & 7) << 9));
        self.w32(src);
    }

    #[inline(never)]
    fn move_w_abs_to_dn(&mut self, src: u32, dn: u16) {
        self.w16(0x3039 | ((dn & 7) << 9));
        self.w32(src);
    }

    #[inline(never)]
    fn move_b_dn_to_abs(&mut self, dn: u16, dst: u32) {
        self.w16(0x13C0 | (dn & 7));
        self.w32(dst);
    }

    #[inline(never)]
    fn move_w_imm_dn(&mut self, dn: u16, imm: u16) {
        self.w16(0x303C | ((dn & 7) << 9));
        self.w16(imm);
    }

    #[inline(never)]
    fn movea_l_imm(&mut self, an: u16, imm: u32) {
        self.w16(0x207C | ((an & 7) << 9));
        self.w32(imm);
    }

    #[inline(never)]
    fn move_w_imm_an(&mut self, an: u16, imm: u16) {
        self.w16(0x30BC | ((an & 7) << 9));
        self.w16(imm);
    }

    #[inline(never)]
    fn move_l_imm_an(&mut self, an: u16, imm: u32) {
        self.w16(0x20BC | ((an & 7) << 9));
        self.w32(imm);
    }

    #[inline(never)]
    fn move_w_abs_to_an(&mut self, src: u32, an: u16) {
        self.w16(0x30B9 | ((an & 7) << 9));
        self.w32(src);
    }

    fn move_b_a0_post_to_a1_post(&mut self) {
        self.w16(0x12D8);
    }

    fn move_b_dn_to_an_post(&mut self, dn: u16, an: u16) {
        self.w16(0x10C0 | ((an & 7) << 9) | (dn & 7));
    }

    fn move_w_dn_to_an_post(&mut self, dn: u16, an: u16) {
        self.w16(0x30C0 | ((an & 7) << 9) | (dn & 7));
    }

    fn cmpi_b_dn(&mut self, imm: u8, dn: u16) {
        self.w16(0x0C00 | (dn & 7));
        self.w16(u16::from(imm));
    }

    fn cmpi_w_dn(&mut self, imm: u16, dn: u16) {
        self.w16(0x0C40 | (dn & 7));
        self.w16(imm);
    }

    fn ori_w_abs(&mut self, imm: u16, addr: u32) {
        self.w16(0x0079);
        self.w16(imm);
        self.w32(addr);
    }

    fn btst_imm_d0(&mut self, bit: u8) {
        self.w16(0x0800);
        self.w16(u16::from(bit));
    }

    fn btst_imm_abs(&mut self, bit: u8, addr: u32) {
        self.w16(0x0839);
        self.w16(u16::from(bit));
        self.w32(addr);
    }

    fn bne_s(&mut self, disp: i8) {
        self.w16(0x6600 | u16::from(disp as u8));
    }

    fn bcs_w_placeholder(&mut self) -> usize {
        self.w16(0x6500);
        let pos = self.buf.len();
        self.w16(0);
        pos
    }

    fn bra_w(&mut self, target_pc: u32) {
        self.w16(0x6000);
        let disp = target_pc.wrapping_sub(self.pc()) as i16;
        self.w16(disp as u16);
    }

    fn bne_w(&mut self, target_pc: u32) {
        self.w16(0x6600);
        let disp = target_pc.wrapping_sub(self.pc()) as i16;
        self.w16(disp as u16);
    }

    fn beq_w(&mut self, target_pc: u32) {
        self.w16(0x6700);
        let disp = target_pc.wrapping_sub(self.pc()) as i16;
        self.w16(disp as u16);
    }

    /// Emits a `BNE.W` placeholder and returns the byte offset of the 16-bit displacement to patch.
    fn bne_w_placeholder(&mut self) -> usize {
        self.w16(0x6600);
        let pos = self.buf.len();
        self.w16(0);
        pos
    }

    /// Emits a `BEQ.W` placeholder and returns the byte offset of the 16-bit displacement to patch.
    fn beq_w_placeholder(&mut self) -> usize {
        self.w16(0x6700);
        let pos = self.buf.len();
        self.w16(0);
        pos
    }

    /// Emits a `BRA.W` placeholder and returns the byte offset of the 16-bit displacement to patch.
    fn bra_w_placeholder(&mut self) -> usize {
        self.w16(0x6000);
        let pos = self.buf.len();
        self.w16(0);
        pos
    }

    fn patch_branch16(&mut self, disp_offset: usize, target_pc: u32) {
        let branch_base = self.origin + disp_offset as u32;
        let disp = target_pc.wrapping_sub(branch_base) as i16;
        self.buf[disp_offset..disp_offset + 2].copy_from_slice(&disp.to_be_bytes());
    }

    fn dbra(&mut self, dn: u16, target_pc: u32) {
        self.w16(0x51C8 | (dn & 7));
        let disp = target_pc.wrapping_sub(self.pc()) as i16;
        self.w16(disp as u16);
    }

    fn addq_w_abs(&mut self, imm: u16, addr: u32) {
        self.w16(0x5079 | ((imm & 7) << 9));
        self.w32(addr);
    }

    fn subq_w_abs(&mut self, imm: u16, addr: u32) {
        self.w16(0x5179 | ((imm & 7) << 9));
        self.w32(addr);
    }

    fn addq_w_dn(&mut self, imm: u16, dn: u16) {
        self.w16(0x5040 | ((imm & 7) << 9) | (dn & 7));
    }

    fn andi_w_dn(&mut self, imm: u16, dn: u16) {
        self.w16(0x0240 | (dn & 7));
        self.w16(imm);
    }

    fn eori_b_imm_abs(&mut self, imm: u8, addr: u32) {
        self.w16(0x0A39);
        self.w16(u16::from(imm));
        self.w32(addr);
    }

    fn jsr_abs(&mut self, addr: u32) {
        self.w16(0x4EB9);
        self.w32(addr);
    }

    fn move_sr_imm(&mut self, sr: u16) {
        self.w16(0x46FC);
        self.w16(sr);
    }

    fn stop(&mut self, sr: u16) {
        self.w16(0x4E72);
        self.w16(sr);
    }

    fn rte(&mut self) {
        self.w16(0x4E73);
    }

    fn movem_push_d0_d2_a0_a1(&mut self) {
        // Predecrement mask: D0=15, D1=14, D2=13, A0=7, A1=6 -> 0xE0C0
        self.w16(0x48E7);
        self.w16(0xE0C0);
    }

    fn movem_pop_d0_d2_a0_a1(&mut self) {
        // Postincrement mask: D0=0, D1=1, D2=2, A0=8, A1=9 -> 0x0307
        self.w16(0x4CDF);
        self.w16(0x0307);
    }

    fn pad_to(&mut self, target_pc: u32) {
        while self.pc() < target_pc {
            self.w16(0x4E71); // NOP
        }
    }
}

#[inline]
const fn vdp_vram_write_cmd(addr: u16) -> u32 {
    let lo = ((addr & 0x3FFF) as u32) | 0x4000;
    let hi = (addr >> 14) as u32;
    (lo << 16) | hi
}

#[inline]
const fn vdp_cram_write_cmd(idx: u16) -> u32 {
    let addr = (idx & 0x3F) << 1;
    let lo = ((addr & 0x3FFF) as u32) | 0xC000;
    lo << 16
}

/// Compact clean-room Z80 driver configuring YM2612 Ch1 FM + SN76489 PSG Ch0 tone + `$1000` heartbeat.
fn build_z80_sound_driver() -> Vec<u8> {
    let mut z = Vec::with_capacity(128);
    z.extend_from_slice(&[0xF3, 0x31, 0xFF, 0x1F]); // DI; LD SP, 0x1FFF
    z.extend_from_slice(&[0x21, 0x00, 0x40]); // LD HL, 0x4000 (YM2612 Port 0)

    let ym_writes: &[(u8, u8)] = &[
        (0x22, 0x00),
        (0x2B, 0x00),
        (0xB0, 0x07), // Algorithm 7 (4 carriers)
        (0xB4, 0xC0), // L+R stereo
        (0x30, 0x01), // MUL=1
        (0x40, 0x18), // TL=24
        (0x50, 0x1F), // AR=31
        (0x60, 0x00),
        (0x70, 0x00),
        (0x80, 0x0F),
        (0xA4, 0x22), // Octave 4
        (0xA0, 0x84), // ~440 Hz
        (0x28, 0xF0), // Key-On Ch1
    ];
    for &(reg, val) in ym_writes {
        z.extend_from_slice(&[0x36, reg, 0x2C, 0x36, val, 0x2D]);
    }
    // PSG Ch0 square wave (attenuation 4)
    for &b in &[0x8Cu8, 0x0Fu8, 0x94u8] {
        z.extend_from_slice(&[0x3E, b, 0x32, 0x11, 0x7F]);
    }
    // Heartbeat loop: LD HL, 0x1000; INC (HL); JR -3
    z.extend_from_slice(&[0x21, 0x00, 0x10, 0x34, 0x18, 0xFD]);
    z
}

/// Assembles the clean-room Main 68000 IP loaded at `$FF0000`.
fn build_main_ip(use_1m_mode: bool) -> Vec<u8> {
    const IP_ORIGIN: u32 = 0x00FF_0000;
    const HINT_PC: u32 = 0x00FF_0800;
    const VINT_PC: u32 = 0x00FF_0880;
    const Z80_DATA_PC: u32 = 0x00FF_0B00;

    let mut a = M68kAsm::new(IP_ORIGIN);

    // 1. Read `$A10001` Version register (FCD bit 5 == 0) & `$400001` BRAM Cart ID
    a.move_b_abs_to_abs(0x00A1_0001, smoke_addrs::MAIN_VERSION_REG);
    a.move_b_abs_to_dn(0x0040_0001, 0);
    a.move_b_dn_to_abs(0, smoke_addrs::MAIN_CART_ID);
    a.cmpi_b_dn(0x04, 0);
    let skip_cart = a.bne_w_placeholder();
    // Backup RAM Cartridge present: unlock `$7FFFFF`, write verification signature, lock again!
    a.move_b_imm_abs(0x01, 0x007F_FFFF);
    a.move_b_imm_abs(0x5A, 0x0060_0001);
    a.move_b_imm_abs(0xC3, 0x0060_0003);
    a.move_b_abs_to_abs(0x0060_0001, smoke_addrs::MAIN_CART_VERIFY);
    a.move_b_imm_abs(0x00, 0x007F_FFFF);
    let after_cart = a.pc();
    a.patch_branch16(skip_cart, after_cart);

    // 2. Initialize WRAM telemetry & Sprite 0 position
    a.move_w_imm_abs(0, smoke_addrs::MAIN_FRAME_COUNTER);
    a.move_w_imm_abs(0, smoke_addrs::MAIN_HINT_COUNTER);
    a.move_w_imm_abs(128 + 140, smoke_addrs::MAIN_SPRITE_X);
    a.move_w_imm_abs(128 + 96, smoke_addrs::MAIN_SPRITE_Y);

    // 3. Install Main VINT jump at `$FFFD06` and HINT low-word override at Gate Array `$A12006`!
    a.move_w_imm_abs(0x4EF9, 0x00FF_FD06); // JMP abs.L
    a.move_l_imm_abs(VINT_PC, 0x00FF_FD08);
    a.move_w_imm_abs((HINT_PC & 0xFFFF) as u16, 0x00A1_2006);

    // 4. Configure Mega Drive YM7101 VDP (`A0 = $C00004`, `A1 = $C00000`)
    a.movea_l_imm(0, 0x00C0_0004);
    a.movea_l_imm(1, 0x00C0_0000);
    let vdp_regs: &[u16] = &[
        0x8014, // R0: Mode 5 + HINT enabled
        0x8174, // R1: Display ON + VINT enabled + DMA enabled
        0x8230, // R2: Plane A @ $C000
        0x8300, // R3: Window off
        0x8407, // R4: Plane B @ $E000
        0x8554, // R5: SAT @ $A800
        0x8700, // R7: Backdrop CRAM[0]
        0x8A70, // R10: HINT every 112 scanlines
        0x8B00, // R11: Full-screen H/V scroll
        0x8C81, // R12: H40 (320px)
        0x8D2C, // R13: HScroll @ $B000
        0x8F02, // R15: Auto-inc = 2
        0x9001, // R16: 64x32 tile planes
    ];
    for &r in vdp_regs {
        a.move_w_imm_an(0, r);
    }

    // 5. Load CRAM palettes (16 colors in Pal 0 + Sprite colors in Pal 1)
    a.move_l_imm_an(0, vdp_cram_write_cmd(0));
    let pal0: &[u16] = &[
        0x0420, 0x0842, 0x0C62, 0x0E84, 0x0EA6, 0x0EC8, 0x00EE, 0x00AE, 0x006E, 0x024C, 0x062A,
        0x0A26, 0x0C44, 0x0E82, 0x0EEE, 0x04E4,
    ];
    for &c in pal0 {
        a.move_w_imm_an(1, c);
    }
    let pal1: &[u16] = &[
        0x0000, 0x002E, 0x006E, 0x00AE, 0x00EE, 0x04EE, 0x08EE, 0x0EEE,
    ];
    for &c in pal1 {
        a.move_w_imm_an(1, c);
    }

    // 6. Upload baseline VRAM tiles 1 (checkerboard BG) & 2 (16x16 sprite tile)
    a.move_l_imm_an(0, vdp_vram_write_cmd(0x0020)); // Tile 1
    for row in 0..8u32 {
        let w = if row < 4 { 0x1122_3344 } else { 0x4433_2211 };
        a.move_l_imm_an(1, w);
    }
    // Tile 2 (bright sprite)
    for row in 0..8u32 {
        let w = if row == 0 || row == 7 {
            0x7777_7777
        } else {
            0x7456_6547
        };
        a.move_l_imm_an(1, w);
    }

    // 7. Fill Plane B ($E000, 64x28 cells) with Tile 1
    a.move_l_imm_an(0, vdp_vram_write_cmd(0xE000));
    a.move_w_imm_dn(0, (64 * 28) - 1);
    let pb_loop = a.pc();
    a.move_w_imm_an(1, 0x0001);
    a.dbra(0, pb_loop);

    // 8. Place a 4x4 column-major ASIC/Word-RAM viewport on Plane A ($C000, rows 6..10, cols 14..18)
    //    referencing VRAM tiles 16..31 (filled every frame via Word RAM VDP DMA!).
    for ty in 0..4u16 {
        let row_addr = 0xC000 + (6 + ty) * 128 + 14 * 2;
        a.move_l_imm_an(0, vdp_vram_write_cmd(row_addr));
        for tx in 0..4u16 {
            let tile_id = 16 + tx * 4 + ty;
            a.move_w_imm_an(1, 0x8000 | tile_id); // High priority Plane A tile
        }
    }

    // 9. Upload clean-room Z80 sound driver (YM2612 + PSG + Z80 heartbeat)
    let z80_drv = build_z80_sound_driver();
    a.move_w_imm_abs(0x0100, 0x00A1_1100); // Z80 BUSREQ ON
    a.move_w_imm_abs(0x0100, 0x00A1_1200); // Z80 RESET OFF
    a.movea_l_imm(0, Z80_DATA_PC);
    a.movea_l_imm(1, 0x00A0_0000);
    a.move_w_imm_dn(0, (z80_drv.len() - 1) as u16);
    let zcopy = a.pc();
    a.move_b_a0_post_to_a1_post();
    a.dbra(0, zcopy);
    a.move_w_imm_abs(0x0000, 0x00A1_1200); // Z80 RESET pulse
    a.move_w_imm_abs(0x0000, 0x00A1_1100); // Z80 BUSREQ OFF
    a.move_w_imm_abs(0x0100, 0x00A1_1200); // Z80 RUN!

    // 10. Configure Player 1 I/O port ($A10009 = $40 TH output)
    a.move_b_imm_abs(0x40, 0x00A1_0009);
    a.move_b_imm_abs(0x40, 0x00A1_0003);

    // 11. Signal Sub 68k mode (`COMCMD0 = 0x0001` for 1M mode, `0x0000` for 2M ASIC mode),
    //     hand Word RAM to Sub (`DMNA = 1`), set `COMFLAGS` Main = `0x01`, fire `INT2`!
    a.move_w_imm_abs(if use_1m_mode { 0x0001 } else { 0x0000 }, 0x00A1_2010);
    a.move_b_imm_abs(0x01, 0x00A1_200E);
    a.move_b_imm_abs(0x02, 0x00A1_2003); // DMNA = 1 (pass 2M Word RAM to Sub)
    a.move_b_imm_abs(0x01, 0x00A1_2000); // IFL2 = 1 (raise Sub INT2 MDINT)

    // 12. Enable interrupts & sleep between VBlanks
    a.move_sr_imm(0x2000);
    let main_idle = a.pc();
    a.stop(0x2000);
    a.bra_w(main_idle);

    // ---- Mid-Frame HINT Handler at `$FF0800` (reached via `$A12006 -> $000072`!) ----
    a.pad_to(HINT_PC);
    a.movem_push_d0_d2_a0_a1();
    a.addq_w_abs(1, smoke_addrs::MAIN_HINT_COUNTER);
    a.movea_l_imm(0, 0x00C0_0004);
    a.movea_l_imm(1, 0x00C0_0000);
    a.move_l_imm_an(0, vdp_cram_write_cmd(1));
    a.move_w_imm_an(1, 0x0C40); // Deep Mega-CD water-split blue for lower half
    a.movem_pop_d0_d2_a0_a1();
    a.rte();

    // ---- VINT Handler at `$FF0880` ----
    a.pad_to(VINT_PC);
    a.movem_push_d0_d2_a0_a1();
    a.addq_w_abs(1, smoke_addrs::MAIN_FRAME_COUNTER);

    // Mirror Sub 68k Gate Array COMSTAT0..6 into WRAM telemetry
    a.move_w_abs_to_abs(0x00A1_2020, smoke_addrs::MAIN_COMSTAT0);
    a.move_w_abs_to_abs(0x00A1_2022, smoke_addrs::MAIN_COMSTAT1);
    a.move_w_abs_to_abs(0x00A1_2024, smoke_addrs::MAIN_COMSTAT2);
    a.move_w_abs_to_abs(0x00A1_2026, smoke_addrs::MAIN_COMSTAT3);
    a.move_w_abs_to_abs(0x00A1_2028, smoke_addrs::MAIN_COMSTAT4);
    a.move_w_abs_to_abs(0x00A1_202A, smoke_addrs::MAIN_COMSTAT5);
    a.move_w_abs_to_abs(0x00A1_202C, smoke_addrs::MAIN_COMSTAT6);

    // Publish frame counter to `COMCMD1` and trigger `INT2` (`MDINT`) on Sub 68k
    a.move_w_abs_to_abs(smoke_addrs::MAIN_FRAME_COUNTER, 0x00A1_2012);
    a.move_b_imm_abs(0x01, 0x00A1_2000);

    // Restore top-half CRAM[1] color (modulated by version register for region tint!)
    a.movea_l_imm(0, 0x00C0_0004);
    a.movea_l_imm(1, 0x00C0_0000);
    a.move_l_imm_an(0, vdp_cram_write_cmd(1));
    a.move_w_imm_an(1, 0x0842);

    // Poll Player 1 D-Pad (`$A10003` TH=1: bits 0=Up, 1=Down, 2=Left, 3=Right active low)
    a.move_b_imm_abs(0x40, 0x00A1_0003);
    a.move_b_abs_to_dn(0x00A1_0003, 0);
    a.move_b_dn_to_abs(0, smoke_addrs::MAIN_PAD1_HI);

    a.btst_imm_d0(0);
    a.bne_s(6);
    a.subq_w_abs(1, smoke_addrs::MAIN_SPRITE_Y);
    a.btst_imm_d0(1);
    a.bne_s(6);
    a.addq_w_abs(1, smoke_addrs::MAIN_SPRITE_Y);
    a.btst_imm_d0(2);
    a.bne_s(6);
    a.subq_w_abs(1, smoke_addrs::MAIN_SPRITE_X);
    a.btst_imm_d0(3);
    a.bne_s(6);
    a.addq_w_abs(1, smoke_addrs::MAIN_SPRITE_X);

    // Update Sprite 0 in SAT (`$A800`)
    a.move_l_imm_an(0, vdp_vram_write_cmd(0xA800));
    a.move_w_abs_to_an(smoke_addrs::MAIN_SPRITE_Y, 1);
    a.move_w_imm_an(1, 0x0500); // 2x2 cells, link=0
    a.move_w_imm_an(1, 0xA002); // High prio, Pal 1, Tile 2
    a.move_w_abs_to_an(smoke_addrs::MAIN_SPRITE_X, 1);

    // Animate Plane B H-Scroll (`$B002`)
    a.move_l_imm_an(0, vdp_vram_write_cmd(0xB002));
    a.move_w_abs_to_an(smoke_addrs::MAIN_FRAME_COUNTER, 1);

    // VDP DMA 16 tiles (`256` words = `512` bytes) from Mega-CD Word RAM into VRAM `$0200` (Tiles 16..31)!
    // Check `$A12003` bit 2 (`MODE` 1M vs 2M):
    a.btst_imm_abs(2, 0x00A1_2003);
    let is_1m_branch = a.bne_w_placeholder();

    // 2M Mode: only DMA when Main owns Word RAM (`$A12003` bit 0 == `1`), then hand back (`DMNA=1`).
    a.btst_imm_abs(0, 0x00A1_2003);
    let skip_dma_2m = a.beq_w_placeholder();
    // Source = `$200002` (authentic 1-word delay means word 0 read is `$200000`!) -> word addr `0x100001`
    a.move_w_imm_an(0, 0x9300); // R19: len lo = 0x00
    a.move_w_imm_an(0, 0x9401); // R20: len hi = 0x01 (256 words = 512 bytes)
    a.move_w_imm_an(0, 0x9501); // R21: src lo = 0x01
    a.move_w_imm_an(0, 0x9600); // R22: src mid = 0x00
    a.move_w_imm_an(0, 0x9710); // R23: src hi = 0x10 (`$200000`)
    a.move_w_imm_an(0, 0x4200); // VRAM write @ `$0200`
    a.move_w_imm_an(0, 0x0080); // Trigger 68k->VRAM DMA!
    a.move_b_imm_abs(0x02, 0x00A1_2003); // DMNA = 1: return Word RAM to Sub 68k!
    let done_dma_from_2m = a.bra_w_placeholder();

    // 1M Mode: DMA 256 words from Cell-Remap swizzled window `$220002` (`0x110001`) into VRAM `$0200`!
    let lbl_1m = a.pc();
    a.patch_branch16(is_1m_branch, lbl_1m);
    a.move_w_imm_an(0, 0x9300);
    a.move_w_imm_an(0, 0x9401);
    a.move_w_imm_an(0, 0x9501); // src `$220002` -> word `0x110001`
    a.move_w_imm_an(0, 0x9600);
    a.move_w_imm_an(0, 0x9711); // `0x11 << 17 = 0x220000` (1M Cell-Remap window!)
    a.move_w_imm_an(0, 0x4200);
    a.move_w_imm_an(0, 0x0080);

    let lbl_done_dma = a.pc();
    a.patch_branch16(skip_dma_2m, lbl_done_dma);
    a.patch_branch16(done_dma_from_2m, lbl_done_dma);

    a.movem_pop_d0_d2_a0_a1();
    a.rte();

    // Embed Z80 sound driver bytes at `$FF0B00`
    a.pad_to(Z80_DATA_PC);
    a.buf.extend_from_slice(&z80_drv);
    a.align_even();
    a.buf
}

/// Assembles the clean-room Sub 68000 SP loaded at PRG-RAM `$006000`.
fn build_sub_sp() -> Vec<u8> {
    const SP_ORIGIN: u32 = 0x0000_6000;
    const IRQ1_PC: u32 = 0x0000_6800;
    const IRQ2_PC: u32 = 0x0000_6820;
    const IRQ3_PC: u32 = 0x0000_6840;
    const IRQ4_PC: u32 = 0x0000_6860;
    const IRQ5_PC: u32 = 0x0000_6880;
    const DATA_BASE: u32 = 0x0000_6900;
    const BRAM_NAME_ADDR: u32 = DATA_BASE; // 14 bytes: 11B name + mode + blocks
    const BRAM_TX_BUF: u32 = DATA_BASE + 0x20; // 64 bytes payload
    const BRAM_RX_BUF: u32 = DATA_BASE + 0x60; // 64 bytes readback
    const ROMREAD_PARAMS: u32 = DATA_BASE + 0xA0; // 8 bytes: start_lba=8, count=1
    const TRACK2_PARAM: u32 = DATA_BASE + 0xA8; // 2 bytes: track=2
    const CDC_RX_BUF: u32 = DATA_BASE + 0x100; // 2048 bytes sector buffer

    let mut a = M68kAsm::new(SP_ORIGIN);

    // 1. Install Sub 68k Level 1–5 IRQ jump vectors into BIOS RAM table (`$5F80..$5F9D`)
    let irqs: &[(u32, u32)] = &[
        (sub_bios_entry::IRQ1_VEC, IRQ1_PC),
        (sub_bios_entry::IRQ2_VEC, IRQ2_PC),
        (sub_bios_entry::IRQ3_VEC, IRQ3_PC),
        (sub_bios_entry::IRQ4_VEC, IRQ4_PC),
        (sub_bios_entry::IRQ5_VEC, IRQ5_PC),
    ];
    for &(slot, handler) in irqs {
        a.move_w_imm_abs(0x4EF9, slot);
        a.move_l_imm_abs(handler, slot + 2);
    }

    // Clear Sub telemetry counters (`$008000..$00800F`)
    for off in (0..16u32).step_by(2) {
        a.move_w_imm_abs(0, 0x0000_8000 + off);
    }

    // 2. Enable Sub IRQs 1..5 (`$FF8032 = $003E`), start Timer (`$FF8030 = $0030`), reset Stopwatch,
    //    enable CDD `HOCK` (`$FF8036 = $0004`).
    a.move_w_imm_abs(0x003E, 0x00FF_8032);
    a.move_w_imm_abs(0x0030, 0x00FF_8030);
    a.move_w_imm_abs(0x0000, 0x00FF_800C);
    a.move_w_imm_abs(0x0004, 0x00FF_8036);
    a.move_sr_imm(0x2000);

    // 3. Hardware Font Color Expansion self-test (`$FF804C..$FF8056`):
    //    fg = 0xE, bg = 0x2, bits = 0xA55A -> FONT_DATA0 = 0xE2E2, FONT_DATA1 = 0x2E2E.
    a.move_w_imm_abs(0x00E2, 0x00FF_804C);
    a.move_w_imm_abs(0xA55A, 0x00FF_804E);
    a.move_w_abs_to_dn(0x00FF_8050, 0);
    a.cmpi_w_dn(0xE2E2, 0);
    let skip_font = a.bne_w_placeholder();
    a.move_w_abs_to_dn(0x00FF_8052, 0);
    a.cmpi_w_dn(0x2E2E, 0);
    let skip_font2 = a.bne_w_placeholder();
    a.ori_w_abs(0x0001, smoke_addrs::SUB_STATUS_FLAGS);
    let after_font = a.pc();
    a.patch_branch16(skip_font, after_font);
    a.patch_branch16(skip_font2, after_font);

    // 4. Internal 8 KiB BRAM `_BURAM` (`$5F16`) init + write + readback verification!
    a.move_w_imm_dn(0, 0x0000); // BRMINIT
    a.jsr_abs(sub_bios_entry::BURAM);
    a.move_w_imm_dn(0, 0x0004); // BRMWRITE
    a.movea_l_imm(0, BRAM_NAME_ADDR);
    a.movea_l_imm(1, BRAM_TX_BUF);
    a.jsr_abs(sub_bios_entry::BURAM);
    a.move_w_imm_dn(0, 0x0003); // BRMREAD
    a.movea_l_imm(0, BRAM_NAME_ADDR);
    a.movea_l_imm(1, BRAM_RX_BUF);
    a.jsr_abs(sub_bios_entry::BURAM);
    a.move_w_abs_to_dn(BRAM_RX_BUF, 0);
    a.cmpi_w_dn(0x5A3C, 0);
    let skip_bram = a.bne_w_placeholder();
    a.ori_w_abs(0x0002, smoke_addrs::SUB_STATUS_FLAGS);
    let after_bram = a.pc();
    a.patch_branch16(skip_bram, after_bram);

    // 5. Configure Ricoh RF5C164 8-channel PCM (`$FF0000..$FF3FFF`, odd bytes):
    //    Enable sound + select Wave Bank 0 (`CTRL = $80`), write 64-byte sign-magnitude square/sine
    //    waveform + `$FF` loop sentinel, configure Ch 0 (`ENV=$B0`, `PAN=$FF`, `FD=$0600`, `LS=$0000`,
    //    `ST=$00`), enable Ch 0 (`ON/OFF = $FE`)!
    a.move_b_imm_abs(0x80, 0x00FF_000F); // CTRL = 0x80 (Sound ON, Wave Bank 0)
    a.movea_l_imm(0, 0x00FF_2001); // Wave RAM bank 0 odd byte 0
    a.move_w_imm_dn(0, 31);
    let pcm_pos_loop = a.pc();
    a.move_b_imm_abs(0xD8, 0x00FF_2001); // Ensure non-zero start
    a.move_w_imm_dn(1, 0x00D8); // +88 sign-magnitude
    a.move_b_dn_to_an_post(1, 0);
    a.move_b_dn_to_an_post(1, 0); // Step by 2 (odd bytes)
    a.dbra(0, pcm_pos_loop);
    a.move_w_imm_dn(0, 31);
    let pcm_neg_loop = a.pc();
    a.move_w_imm_dn(1, 0x0058); // -88 sign-magnitude
    a.move_b_dn_to_an_post(1, 0);
    a.move_b_dn_to_an_post(1, 0);
    a.dbra(0, pcm_neg_loop);
    a.move_b_imm_abs(0xFF, 0x00FF_2081); // Loop sentinel `$FF` at byte 64

    a.move_b_imm_abs(0xC0, 0x00FF_000F); // CTRL = 0xC0 (Sound ON, select Ch 0)
    a.move_b_imm_abs(0xA0, 0x00FF_0001); // ENV = 0xA0
    a.move_b_imm_abs(0xFF, 0x00FF_0003); // PAN = L=15, R=15
    a.move_b_imm_abs(0x00, 0x00FF_0005); // FDL = 0x00
    a.move_b_imm_abs(0x05, 0x00FF_0007); // FDH = 0x05
    a.move_b_imm_abs(0x00, 0x00FF_0009); // LSL = 0x00
    a.move_b_imm_abs(0x00, 0x00FF_000B); // LSH = 0x00
    a.move_b_imm_abs(0x00, 0x00FF_000D); // ST  = 0x00
    a.move_b_imm_abs(0xFE, 0x00FF_0011); // ON/OFF = 0xFE (Ch 0 ON!)

    // 6. Issue `_CDBIOS` `ROMREADN` (LBA 8, 1 data sector) to exercise CDD + LC89510 CDC!
    a.move_w_imm_dn(0, 0x0020); // ROMREADN
    a.movea_l_imm(0, ROMREAD_PARAMS);
    a.jsr_abs(sub_bios_entry::CDBIOS);

    // Wait for Main 68k `COMFLAGS` (`$FF800E != 0`)
    let wait_main = a.pc();
    a.move_b_abs_to_dn(0x00FF_800E, 0);
    a.cmpi_b_dn(0x00, 0);
    a.beq_w(wait_main);

    // Acknowledge Main via Sub `COMFLAGS` = `0x01`
    a.move_b_imm_abs(0x01, 0x00FF_800F);

    // Check `COMCMD0` bit 0: `0` -> 2M Mode ASIC Stamp Loop, `1` -> 1M Mode Cell-Remap + CDC DMA Loop!
    a.btst_imm_abs(0, 0x00FF_8011);
    let enter_1m_loop = a.bne_w_placeholder();

    // =========================================================================
    // PATH A: 2M Word RAM ASIC Affine Stamp Rotation / Scaling Loop
    // =========================================================================
    let loop_2m = a.pc();
    a.addq_w_abs(1, smoke_addrs::SUB_HEARTBEAT);

    // Check if CDC decoded our Track 1 data sector yet -> transfer via CDCTRN & start CD-DA Track 2!
    a.btst_imm_abs(2, smoke_addrs::SUB_STATUS_FLAGS + 1);
    let cdc_already_done = a.bne_w_placeholder();
    a.move_w_imm_dn(0, 0x008A); // CDCSTAT
    a.jsr_abs(sub_bios_entry::CDBIOS);
    let cdc_not_ready_2m = a.bcs_w_placeholder();
    a.move_w_imm_dn(0, 0x008C); // CDCTRN -> CDC_RX_BUF
    a.movea_l_imm(0, CDC_RX_BUF);
    a.movea_l_imm(1, 0);
    a.jsr_abs(sub_bios_entry::CDBIOS);
    a.ori_w_abs(0x0004, smoke_addrs::SUB_STATUS_FLAGS);
    // Start Red Book CD-DA Track 2 repeat (`MSCPLAYR`)!
    a.move_w_imm_dn(0, 0x0013);
    a.movea_l_imm(0, TRACK2_PARAM);
    a.jsr_abs(sub_bios_entry::CDBIOS);
    let after_cdc_2m = a.pc();
    a.patch_branch16(cdc_already_done, after_cdc_2m);
    a.patch_branch16(cdc_not_ready_2m, after_cdc_2m);

    // Publish live telemetry to `COMSTAT0..6`
    a.move_w_abs_to_abs(smoke_addrs::SUB_HEARTBEAT, 0x00FF_8020);
    a.move_w_abs_to_abs(smoke_addrs::SUB_INT1_GFX_COUNT, 0x00FF_8022);
    a.move_w_abs_to_abs(smoke_addrs::SUB_INT3_TIMER_COUNT, 0x00FF_8024);
    a.move_w_abs_to_abs(smoke_addrs::SUB_STATUS_FLAGS, 0x00FF_8026);
    a.move_w_abs_to_abs(0x00FF_800C, 0x00FF_8028); // Live 12-bit Stopwatch!
    a.move_w_abs_to_abs(smoke_addrs::SUB_INT2_MDINT_COUNT, 0x00FF_802A);
    a.move_w_abs_to_abs(smoke_addrs::SUB_WRAM_SWAPS, 0x00FF_802C);

    // Wait until Sub owns 2M Word RAM (`$FF8003` bit 0 `RET == 0`), sleeping cleanly on STOP
    a.btst_imm_abs(0, 0x00FF_8003);
    let sub_owns_2m = a.beq_w_placeholder();
    a.stop(0x2000);
    a.bra_w(loop_2m);
    let lbl_sub_owns_2m = a.pc();
    a.patch_branch16(sub_owns_2m, lbl_sub_owns_2m);

    // Seed Stamp 1 (`16x16` = 128 bytes at Word RAM `$080080`..`$0800FF`) with colorful pattern
    a.movea_l_imm(0, 0x0008_0080);
    a.move_w_imm_dn(0, 63);
    a.move_w_abs_to_dn(smoke_addrs::SUB_WRAM_SWAPS, 1);
    let seed_stamp = a.pc();
    a.addq_w_dn(1, 1);
    a.move_w_dn_to_an_post(1, 0);
    a.dbra(0, seed_stamp);

    // Seed 16x16 Stamp Map at Word RAM `$081000` (each entry = Stamp 1 with alternating HFLIP/ROT)
    a.movea_l_imm(0, 0x0008_1000);
    a.move_w_imm_dn(0, 255);
    let seed_map = a.pc();
    a.move_w_imm_dn(1, 0x0001);
    a.move_w_dn_to_an_post(1, 0);
    a.dbra(0, seed_map);

    // Build 32-line Trace Vector Table at Word RAM `$082000`:
    //   X_start = (swaps & 0x3F) << 3, Y_start = line << 3, dX = 0x0800 (1.0), dY = 0x0200 (0.25 shear!)
    a.movea_l_imm(0, 0x0008_2000);
    a.move_w_abs_to_dn(smoke_addrs::SUB_WRAM_SWAPS, 1);
    a.andi_w_dn(0x007F, 1);
    a.move_w_imm_dn(2, 0);
    a.move_w_imm_dn(0, 31);
    let seed_tv = a.pc();
    a.move_w_dn_to_an_post(1, 0); // X_start
    a.move_w_dn_to_an_post(2, 0); // Y_start
    a.move_w_imm_dn(3, 0x0800);
    a.move_w_dn_to_an_post(3, 0); // dX = 1.0
    a.move_w_imm_dn(3, 0x0180);
    a.move_w_dn_to_an_post(3, 0); // dY = 0.1875
    a.addq_w_dn(8, 2); // Y_start += 1.0 pixel (8 in 13.3 fp)
    a.dbra(0, seed_tv);

    // Launch Mega-CD ASIC Affine Stamp Blitter into Image Buffer at Word RAM `$080000` (32x32 = 16 tiles!)
    a.move_w_imm_abs(0x0001, 0x00FF_8058); // 16x16 stamp, 256x256 map, Repeat=1
    a.move_w_imm_abs(0x0400, 0x00FF_805A); // Stamp Map @ `$1000` (`0x0400 << 2`)
    a.move_w_imm_abs(0x0003, 0x00FF_805C); // VCell = 4 (32px tall)
    a.move_w_imm_abs(0x0000, 0x00FF_805E); // Image Buffer @ `$0000`
    a.move_w_imm_abs(0x0000, 0x00FF_8060); // Offset = (0, 0)
    a.move_w_imm_abs(32, 0x00FF_8062); // HDots = 32
    a.move_w_imm_abs(32, 0x00FF_8064); // VDots = 32
    a.move_w_imm_abs(0x0800, 0x00FF_8066); // Trace Vector @ `$2000` -> START ASIC!

    // Wait for `GRON` (`$FF8058` bit 15) to clear (`INT1` GFX fires!)
    let wait_asic = a.pc();
    a.btst_imm_abs(7, 0x00FF_8058);
    a.bne_w(wait_asic);

    // Return 2M Word RAM to Main (`RET = 1`) and count handoff
    a.addq_w_abs(1, smoke_addrs::SUB_WRAM_SWAPS);
    a.move_b_imm_abs(0x01, 0x00FF_8003);
    a.bra_w(loop_2m);

    // =========================================================================
    // PATH B: 1M Mode Dual 128 KiB Bank Swap + Dot Image + CDC DMA + CD-DA Fader
    // =========================================================================
    let lbl_1m = a.pc();
    a.patch_branch16(enter_1m_loop, lbl_1m);
    a.ori_w_abs(0x0008, smoke_addrs::SUB_STATUS_FLAGS); // Bit 3 = 1M mode active
    a.move_b_imm_abs(0x04, 0x00FF_8003); // MODE = 1M, RET = 0, PM = Off

    let loop_1m = a.pc();
    a.addq_w_abs(1, smoke_addrs::SUB_HEARTBEAT);

    // When CDC data sector arrives, start CD-DA Track 2 & modulate fader `$FF8034`!
    a.btst_imm_abs(2, smoke_addrs::SUB_STATUS_FLAGS + 1);
    let cdc_done_1m = a.bne_w_placeholder();
    a.move_w_imm_dn(0, 0x008A); // CDCSTAT
    a.jsr_abs(sub_bios_entry::CDBIOS);
    let cdc_not_ready_1m = a.bcs_w_placeholder();
    a.move_w_imm_dn(0, 0x008C); // CDCTRN
    a.movea_l_imm(0, CDC_RX_BUF);
    a.movea_l_imm(1, 0);
    a.jsr_abs(sub_bios_entry::CDBIOS);
    a.ori_w_abs(0x0004, smoke_addrs::SUB_STATUS_FLAGS);
    a.move_w_imm_dn(0, 0x0013); // MSCPLAYR Track 2
    a.movea_l_imm(0, TRACK2_PARAM);
    a.jsr_abs(sub_bios_entry::CDBIOS);
    a.move_w_imm_abs(0x3000, 0x00FF_8034); // Modulate CDD fader volume (`0x0300 << 4` = 75%)
    let after_cdc_1m = a.pc();
    a.patch_branch16(cdc_done_1m, after_cdc_1m);
    a.patch_branch16(cdc_not_ready_1m, after_cdc_1m);

    // Draw 16x16 animated pattern into Sub's 1M Dot Image (`$080000` -> swizzled to Main `$220000`!)
    a.movea_l_imm(0, 0x0008_0000);
    a.move_w_abs_to_dn(smoke_addrs::SUB_WRAM_SWAPS, 1);
    a.move_w_imm_dn(0, 255);
    let dot_loop = a.pc();
    a.addq_w_dn(1, 1);
    a.move_b_dn_to_an_post(1, 0);
    a.dbra(0, dot_loop);

    // Swap 1M banks (`RET` toggle bit 0 while keeping `MODE = 1` bit 2!)
    a.eori_b_imm_abs(0x01, 0x00FF_8003);
    a.addq_w_abs(1, smoke_addrs::SUB_WRAM_SWAPS);

    // Publish live telemetry to `COMSTAT0..6`
    a.move_w_abs_to_abs(smoke_addrs::SUB_HEARTBEAT, 0x00FF_8020);
    a.move_w_abs_to_abs(smoke_addrs::SUB_INT1_GFX_COUNT, 0x00FF_8022);
    a.move_w_abs_to_abs(smoke_addrs::SUB_INT3_TIMER_COUNT, 0x00FF_8024);
    a.move_w_abs_to_abs(smoke_addrs::SUB_STATUS_FLAGS, 0x00FF_8026);
    a.move_w_abs_to_abs(0x00FF_800C, 0x00FF_8028);
    a.move_w_abs_to_abs(smoke_addrs::SUB_INT2_MDINT_COUNT, 0x00FF_802A);
    a.move_w_abs_to_abs(smoke_addrs::SUB_WRAM_SWAPS, 0x00FF_802C);

    a.stop(0x2000);
    a.bra_w(loop_1m);

    // ---- Sub 68k IRQ Handlers (`INT1..INT5`) ----
    a.pad_to(IRQ1_PC);
    a.addq_w_abs(1, smoke_addrs::SUB_INT1_GFX_COUNT);
    a.rte();

    a.pad_to(IRQ2_PC);
    a.addq_w_abs(1, smoke_addrs::SUB_INT2_MDINT_COUNT);
    a.rte();

    a.pad_to(IRQ3_PC);
    a.addq_w_abs(1, smoke_addrs::SUB_INT3_TIMER_COUNT);
    a.rte();

    a.pad_to(IRQ4_PC);
    a.addq_w_abs(1, smoke_addrs::SUB_INT4_CDD_COUNT);
    a.rte();

    a.pad_to(IRQ5_PC);
    a.addq_w_abs(1, smoke_addrs::SUB_INT5_CDC_COUNT);
    a.rte();

    // ---- Constant Parameter Data at `$006900` ----
    a.pad_to(DATA_BASE);
    // `BRAM_NAME_ADDR` (`$6900`): 11-byte name `"MCD_SMOKE  "`, mode `0`, blocks `1`
    a.buf.extend_from_slice(b"MCD_SMOKE  ");
    a.buf.push(0x00);
    a.w16(0x0001);

    // `BRAM_TX_BUF` (`$6920`): 64-byte payload starting with verification magic `0x5A3C`
    a.pad_to(BRAM_TX_BUF);
    a.w16(0x5A3C);
    a.w16(0xCAFE);
    for i in 0..30u16 {
        a.w16(0x1000 + i);
    }

    // `ROMREAD_PARAMS` (`$69A0`): start LBA = 8, count = 1
    a.pad_to(ROMREAD_PARAMS);
    a.w32(8);
    a.w32(1);

    // `TRACK2_PARAM` (`$69A8`): track = 2 (Red Book CD-DA)
    a.pad_to(TRACK2_PARAM);
    a.w16(2);

    a.align_even();
    a.buf
}

/// Clean-room in-memory multi-track synthetic Sega Mega-CD disc image (Track 1 Mode 1/2352 data
/// with IP/SP + test sectors; Track 2 Red Book CD-DA stereo harmonic waveform).
pub struct SyntheticMcdDisc {
    toc: DiscToc,
    data_sectors: Vec<[u8; USER_DATA_SIZE]>,
    fingerprint: [u8; 32],
}

const SYNTH_DATA_TRACK_SECTORS: u32 = 32;
const SYNTH_AUDIO_TRACK_SECTORS: u32 = 300; // 4 seconds of Red Book CD-DA @ 75 Hz

impl SyntheticMcdDisc {
    /// Builds a clean-room synthetic Mega-CD disc tailored for `case`.
    pub fn for_case(case: McdSmokeCase) -> Self {
        let use_1m = matches!(case, McdSmokeCase::Mode1mCellRemapCdcDma);
        let region_code: &[u8] = match case {
            McdSmokeCase::JpNtsc3Button => b"J               ",
            McdSmokeCase::EuPal50Hz => b"E               ",
            _ => b"U               ",
        };
        Self::build(region_code, use_1m)
    }

    /// Builds a synthetic Mega-CD disc with explicit region string (`16` bytes) and `1M`/`2M` hint.
    pub fn build(region_code: &[u8], use_1m_mode: bool) -> Self {
        let main_ip = build_main_ip(use_1m_mode);
        let sub_sp = build_sub_sp();

        let mut data_sectors = vec![[0u8; USER_DATA_SIZE]; SYNTH_DATA_TRACK_SECTORS as usize];

        // ---- Sector 0: Standard Sega Mega-CD Disc Boot Header (`SEGADISCSYSTEM  `) ----
        let sec0 = &mut data_sectors[0];
        sec0[0x00..0x10].copy_from_slice(b"SEGADISCSYSTEM  ");
        sec0[0x10..0x20].copy_from_slice(b"WASMULATOR_MCD  ");
        // IP at LBA 1 (`0x0800`), size = `main_ip.len()`
        sec0[0x30..0x34].copy_from_slice(&0x0000_0800u32.to_be_bytes());
        sec0[0x34..0x38].copy_from_slice(&(main_ip.len() as u32).to_be_bytes());
        sec0[0x38..0x3C].copy_from_slice(&0u32.to_be_bytes());
        // SP at LBA 4 (`0x2000`), size = `sub_sp.len()`
        sec0[0x40..0x44].copy_from_slice(&0x0000_2000u32.to_be_bytes());
        sec0[0x44..0x48].copy_from_slice(&(sub_sp.len() as u32).to_be_bytes());
        sec0[0x48..0x4C].copy_from_slice(&0u32.to_be_bytes());
        // Mega Drive header block (`0x100..=0x1FF`)
        sec0[0x100..0x110].copy_from_slice(b"SEGA MEGA DRIVE ");
        sec0[0x120..0x140].copy_from_slice(b"WASMULATOR MCD CLEAN-ROOM SMOKE ");
        let copy_reg = region_code.len().min(16);
        sec0[0x1F0..0x1F0 + copy_reg].copy_from_slice(&region_code[..copy_reg]);

        // ---- LBA 1..3: Main 68k IP ----
        write_into_sectors(&mut data_sectors, 1, &main_ip);
        // ---- LBA 4..6: Sub 68k SP ----
        write_into_sectors(&mut data_sectors, 4, &sub_sp);
        // ---- LBA 8..15: Deterministic CDC DMA test data sectors ----
        for (lba, sec) in data_sectors.iter_mut().enumerate().take(16).skip(8) {
            sec[0] = 0xDE;
            sec[1] = 0xAD;
            sec[2] = lba as u8;
            sec[3] = 0x5A;
            for (i, b) in sec.iter_mut().enumerate().skip(4) {
                *b = ((lba * 31 + i) & 0xFF) as u8;
            }
        }

        let toc = DiscToc {
            total_sectors: SYNTH_DATA_TRACK_SECTORS + SYNTH_AUDIO_TRACK_SECTORS,
            tracks: vec![
                TrackDescriptor {
                    number: 1,
                    session: 1,
                    mode: TrackMode::Mode1_2352,
                    start_lba: 0,
                    index1_lba: 0,
                    end_lba: SYNTH_DATA_TRACK_SECTORS,
                    virtual_pregap: 0,
                    file_pregap: 0,
                    backed_sectors: SYNTH_DATA_TRACK_SECTORS,
                    file_index: 0,
                    file_byte_offset: 0,
                    subchannel_size: 0,
                    sector_stride: RAW_SECTOR_SIZE,
                    swap_audio_bytes: false,
                    control: 0x04,
                },
                TrackDescriptor {
                    number: 2,
                    session: 1,
                    mode: TrackMode::Audio,
                    start_lba: SYNTH_DATA_TRACK_SECTORS,
                    index1_lba: SYNTH_DATA_TRACK_SECTORS,
                    end_lba: SYNTH_DATA_TRACK_SECTORS + SYNTH_AUDIO_TRACK_SECTORS,
                    virtual_pregap: 0,
                    file_pregap: 0,
                    backed_sectors: SYNTH_AUDIO_TRACK_SECTORS,
                    file_index: 0,
                    file_byte_offset: u64::from(SYNTH_DATA_TRACK_SECTORS)
                        * (RAW_SECTOR_SIZE as u64),
                    subchannel_size: 0,
                    sector_stride: RAW_SECTOR_SIZE,
                    swap_audio_bytes: false,
                    control: 0x00,
                },
            ],
        };

        let mut fp_input = Vec::with_capacity(USER_DATA_SIZE * 2);
        fp_input.extend_from_slice(&data_sectors[0]);
        fp_input.extend_from_slice(&data_sectors[1]);
        let fingerprint = sha256(&fp_input);

        Self {
            toc,
            data_sectors,
            fingerprint,
        }
    }

    /// Exports this synthetic disc as a single raw `2352`-byte/sector `.bin` byte buffer and a
    /// matching `.cue` sheet (handy for testing `.cue` / `.bin` loading & hot-swap!).
    pub fn to_cue_and_bin(&mut self, bin_filename: &str) -> (String, Vec<u8>) {
        let total = self.toc.total_sectors as usize;
        let mut bin = Vec::with_capacity(total * RAW_SECTOR_SIZE);
        let mut raw = [0u8; RAW_SECTOR_SIZE];
        for lba in 0..self.toc.total_sectors {
            let _ = self.read_sector_2352(lba, &mut raw);
            bin.extend_from_slice(&raw);
        }
        let cue = format!(
            "FILE \"{bin_filename}\" BINARY\n  TRACK 01 MODE1/2352\n    INDEX 01 00:00:00\n  TRACK 02 AUDIO\n    INDEX 01 00:00:32\n"
        );
        (cue, bin)
    }
}

fn write_into_sectors(sectors: &mut [[u8; USER_DATA_SIZE]], start_lba: usize, data: &[u8]) {
    let mut off = 0usize;
    let mut lba = start_lba;
    while off < data.len() && lba < sectors.len() {
        let chunk = (data.len() - off).min(USER_DATA_SIZE);
        sectors[lba][..chunk].copy_from_slice(&data[off..off + chunk]);
        off += chunk;
        lba += 1;
    }
}

impl CdImage for SyntheticMcdDisc {
    fn read_sector_2352(
        &mut self,
        lba: u32,
        out: &mut [u8; RAW_SECTOR_SIZE],
    ) -> Result<(), CdError> {
        if lba >= self.toc.total_sectors {
            return Err(CdError::OutOfBounds {
                lba,
                total_sectors: self.toc.total_sectors,
            });
        }
        if lba < SYNTH_DATA_TRACK_SECTORS {
            build_mode1_sector(lba, &self.data_sectors[lba as usize], out);
        } else {
            // Synthesize clean-room deterministic stereo Red Book CD-DA triangle/square harmonics
            // (Left ~441 Hz, Right ~551 Hz) with zero floating-point non-determinism!
            let audio_lba = lba - SYNTH_DATA_TRACK_SECTORS;
            let base_sample = u64::from(audio_lba) * (CDDA_STEREO_SAMPLES_PER_SECTOR as u64);
            for i in 0..CDDA_STEREO_SAMPLES_PER_SECTOR {
                let n = base_sample + (i as u64);
                let phase_l = (n % 100) as i32; // 44100 / 100 = 441 Hz
                let tri_l = if phase_l < 50 {
                    (phase_l - 25) * 400
                } else {
                    (75 - phase_l) * 400
                };
                let phase_r = (n % 80) as i32; // 44100 / 80 = 551.25 Hz
                let tri_r = if phase_r < 40 {
                    (phase_r - 20) * 450
                } else {
                    (60 - phase_r) * 450
                };
                let [l0, l1] = (tri_l as i16).to_le_bytes();
                let [r0, r1] = (tri_r as i16).to_le_bytes();
                out[i * 4] = l0;
                out[i * 4 + 1] = l1;
                out[i * 4 + 2] = r0;
                out[i * 4 + 3] = r1;
            }
        }
        Ok(())
    }

    fn toc(&self) -> &DiscToc {
        &self.toc
    }

    fn disc_fingerprint(&self) -> [u8; 32] {
        self.fingerprint
    }
}

/// Builds the default clean-room synthetic Mega-CD smoke disc (`UsNtscAsic2m6Button`).
pub fn build_synthetic_mcd_smoke_disc() -> Box<dyn CdImage> {
    Box::new(SyntheticMcdDisc::for_case(
        McdSmokeCase::UsNtscAsic2m6Button,
    ))
}

/// Builds a clean-room synthetic Mega-CD smoke disc for a specific [`McdSmokeCase`].
pub fn build_synthetic_mcd_smoke_disc_for_case(case: McdSmokeCase) -> Box<dyn CdImage> {
    Box::new(SyntheticMcdDisc::for_case(case))
}
