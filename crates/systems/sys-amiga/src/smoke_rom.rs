// SPDX-License-Identifier: MIT
//! Clean-room programmatic MC68000 / MC68020 bootable `.adf` & `.hdf` synthetic smoke builders
//! (`smoke_rom.rs`) covering ALL 5 required verification cases in `tests/suites/amiga.toml`:
//! 1. `amiga-smoke-a500-pal-copper-blitter-120f`
//! 2. `amiga-smoke-a500-ntsc-dpf-ehb-ham6-120f`
//! 3. `amiga-smoke-a1200-pal-aga-ham8-68020-120f`
//! 4. `amiga-smoke-paula-modulation-cia-180f`
//! 5. `amiga-smoke-adf-multidrive-cow-hdf-120f`
//!
//! 100% clean-room MIT, zero proprietary Kickstart or commercial disk bytes. Every case boots
//! through the standard AmigaDOS 1024-byte checksummed bootblock (`"DOS\0"`, 1s-complement
//! carry-wraparound checksum) via the clean-room HLE Kickstart stub and executes genuine
//! MC68000 / MC68020 machine code directly against Agnus/Alice, Denise/Lisa, Paula, Dual CIA
//! 8520, Paula Floppy MFM DMA, and A1200 Gayle IDE (`CowBlockStorage` `WCOV`).

use crate::hle_kickstart::compute_amiga_bootblock_checksum;
use crate::profile::{
    AmigaAudioFilterMode, AmigaConfig, AmigaDeinterlaceMode, AmigaModel, AmigaRegion,
    AMIGA_ADF_DD_BYTES,
};

/// Known Chip RAM telemetry addresses (`$0000_4000+`, Region 0) written by the synthetic smoke code.
pub mod smoke_addrs {
    /// `u32` VBlank frame counter incremented by the guest Level 3 ISR.
    pub const FRAME_COUNT: u32 = 0x0000_4000;
    /// `u32` magic signature confirming guest bootblock execution (`0xA500_0001..0xA120_0005`).
    pub const MAGIC: u32 = 0x0000_4004;
    /// `u32` CPU / ALU / 68020 verification checksum.
    pub const CPU_CHECKSUM: u32 = 0x0000_4008;
    /// `u32` Fast RAM probe result (`$200000` round-trip value, or `0` if 0M Fast).
    pub const FAST_RAM_PROBE: u32 = 0x0000_400C;
    /// `u32` CIAA Level 2 `PORTS` interrupt count.
    pub const CIAA_IRQ_COUNT: u32 = 0x0000_4010;
    /// `u32` CIAB Level 6 `EXTER` interrupt count.
    pub const CIAB_IRQ_COUNT: u32 = 0x0000_4014;
    /// `u32` `CLXDAT` hardware sprite/playfield collision latch snapshot.
    pub const CLX_LATCH: u32 = 0x0000_4018;
    /// `u32` CD32 7-button serial pad bitmask decoded by 68020 guest (`bits 0..6`, active-high).
    pub const CD32_BUTTONS: u32 = 0x0000_401C;
    /// `u32` live `JOY0DAT` (hi16) | `JOY1DAT` (lo16) snapshot.
    pub const JOY_STATE: u32 = 0x0000_4020;
    /// `u32` last rawkey byte read from `CIAA SDR`.
    pub const LAST_KBD_SDR: u32 = 0x0000_4024;
    /// `u32` Gayle IDE ID shift-read result (`0x0000_00D0` on A1200).
    pub const GAYLE_ID: u32 = 0x0000_4028;
    /// `u32` Gayle IDE read-back verification signature after CoW sector write (`0x434F_5721` = `"COW!"`).
    pub const IDE_VERIFY: u32 = 0x0000_402C;
    /// `u32` Paula MFM DMA floppy read verification count (`> 0` after `DSKBLK` completes).
    pub const FLOPPY_DMA_OK: u32 = 0x0000_4030;
}

/// The 5 required clean-room verification cases matching `tests/suites/amiga.toml` 1:1.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum AmigaSmokeScenario {
    /// `amiga-smoke-a500-pal-copper-blitter-120f`
    #[default]
    A500PalCopperBlitter,
    /// `amiga-smoke-a500-ntsc-dpf-ehb-ham6-120f`
    A500NtscDpfEhbHam6,
    /// `amiga-smoke-a1200-pal-aga-ham8-68020-120f`
    A1200PalAgaHam868020,
    /// `amiga-smoke-paula-modulation-cia-180f`
    PaulaModulationCia,
    /// `amiga-smoke-adf-multidrive-cow-hdf-120f`
    AdfMultidriveCowHdf,
}

impl AmigaSmokeScenario {
    /// Canonical `tests/suites/amiga.toml` case name.
    pub const fn case_name(self) -> &'static str {
        match self {
            Self::A500PalCopperBlitter => "amiga-smoke-a500-pal-copper-blitter-120f",
            Self::A500NtscDpfEhbHam6 => "amiga-smoke-a500-ntsc-dpf-ehb-ham6-120f",
            Self::A1200PalAgaHam868020 => "amiga-smoke-a1200-pal-aga-ham8-68020-120f",
            Self::PaulaModulationCia => "amiga-smoke-paula-modulation-cia-180f",
            Self::AdfMultidriveCowHdf => "amiga-smoke-adf-multidrive-cow-hdf-120f",
        }
    }

    /// Parses a `tests/suites/amiga.toml` case name into its matching scenario.
    pub fn from_case_name(name: &str) -> Option<Self> {
        let s = name.trim();
        if s.eq_ignore_ascii_case("amiga-smoke-a500-pal-copper-blitter-120f") {
            Some(Self::A500PalCopperBlitter)
        } else if s.eq_ignore_ascii_case("amiga-smoke-a500-ntsc-dpf-ehb-ham6-120f") {
            Some(Self::A500NtscDpfEhbHam6)
        } else if s.eq_ignore_ascii_case("amiga-smoke-a1200-pal-aga-ham8-68020-120f") {
            Some(Self::A1200PalAgaHam868020)
        } else if s.eq_ignore_ascii_case("amiga-smoke-paula-modulation-cia-180f") {
            Some(Self::PaulaModulationCia)
        } else if s.eq_ignore_ascii_case("amiga-smoke-adf-multidrive-cow-hdf-120f") {
            Some(Self::AdfMultidriveCowHdf)
        } else {
            None
        }
    }

    /// Exact hardware configuration required by `tests/suites/amiga.toml` for this case.
    pub const fn config(self) -> AmigaConfig {
        match self {
            Self::A500PalCopperBlitter => AmigaConfig {
                model: AmigaModel::Amiga500,
                region: AmigaRegion::Pal,
                chip_ram_kb: 512,
                slow_ram_kb: 512,
                fast_ram_mb: 0,
                deinterlace: AmigaDeinterlaceMode::Weave,
                audio_filter: AmigaAudioFilterMode::Auto,
                stereo_separation: 70,
                floppy_turbo: false,
                cd32_pad: false,
            },
            Self::A500NtscDpfEhbHam6 => AmigaConfig {
                model: AmigaModel::Amiga500,
                region: AmigaRegion::Ntsc,
                chip_ram_kb: 1024,
                slow_ram_kb: 0,
                fast_ram_mb: 2,
                deinterlace: AmigaDeinterlaceMode::Bob,
                audio_filter: AmigaAudioFilterMode::Off,
                stereo_separation: 100,
                floppy_turbo: false,
                cd32_pad: false,
            },
            Self::A1200PalAgaHam868020 => AmigaConfig {
                model: AmigaModel::Amiga1200,
                region: AmigaRegion::Pal,
                chip_ram_kb: 2048,
                slow_ram_kb: 0,
                fast_ram_mb: 4,
                deinterlace: AmigaDeinterlaceMode::Weave,
                audio_filter: AmigaAudioFilterMode::Auto,
                stereo_separation: 70,
                floppy_turbo: false,
                cd32_pad: true,
            },
            Self::PaulaModulationCia => AmigaConfig {
                model: AmigaModel::Amiga500,
                region: AmigaRegion::Pal,
                chip_ram_kb: 512,
                slow_ram_kb: 512,
                fast_ram_mb: 0,
                deinterlace: AmigaDeinterlaceMode::Weave,
                audio_filter: AmigaAudioFilterMode::On,
                stereo_separation: 50,
                floppy_turbo: false,
                cd32_pad: false,
            },
            Self::AdfMultidriveCowHdf => AmigaConfig {
                model: AmigaModel::Amiga1200,
                region: AmigaRegion::Pal,
                chip_ram_kb: 2048,
                slow_ram_kb: 0,
                fast_ram_mb: 8,
                deinterlace: AmigaDeinterlaceMode::Weave,
                audio_filter: AmigaAudioFilterMode::Auto,
                stereo_separation: 70,
                floppy_turbo: true,
                cd32_pad: false,
            },
        }
    }

    /// Selects a default clean-room scenario matching an arbitrary [`AmigaConfig`].
    pub const fn for_config(cfg: AmigaConfig) -> Self {
        let norm = cfg.normalized();
        match (norm.model, norm.region) {
            (AmigaModel::Amiga1200, _) => {
                if norm.floppy_turbo || norm.fast_ram_mb >= 8 {
                    Self::AdfMultidriveCowHdf
                } else {
                    Self::A1200PalAgaHam868020
                }
            }
            (AmigaModel::Amiga500, AmigaRegion::Ntsc) => Self::A500NtscDpfEhbHam6,
            (AmigaModel::Amiga500, AmigaRegion::Pal) => {
                if matches!(norm.audio_filter, AmigaAudioFilterMode::On) {
                    Self::PaulaModulationCia
                } else {
                    Self::A500PalCopperBlitter
                }
            }
        }
    }
}

/// Minimal clean-room big-endian M68k (MC68000 + MC68020) machine-code assembler.
struct M68kAsm {
    words: Vec<u16>,
}

impl M68kAsm {
    fn new() -> Self {
        Self {
            words: Vec::with_capacity(512),
        }
    }

    #[inline]
    fn byte_offset(&self) -> u32 {
        (self.words.len() * 2) as u32
    }

    #[inline]
    fn w(&mut self, word: u16) {
        self.words.push(word);
    }

    #[inline]
    fn l(&mut self, long: u32) {
        self.words.push((long >> 16) as u16);
        self.words.push((long & 0xFFFF) as u16);
    }

    /// `MOVE.W #imm16, (abs.L)`
    fn move_w_imm_abs(&mut self, imm: u16, addr: u32) {
        self.w(0x33FC);
        self.w(imm);
        self.l(addr);
    }

    /// `MOVE.L #imm32, (abs.L)`
    fn move_l_imm_abs(&mut self, imm: u32, addr: u32) {
        self.w(0x23FC);
        self.l(imm);
        self.l(addr);
    }

    /// `MOVE.B #imm8, (abs.L)`
    fn move_b_imm_abs(&mut self, imm: u8, addr: u32) {
        self.w(0x13FC);
        self.w(u16::from(imm));
        self.l(addr);
    }

    /// `MOVE.W #imm16, disp(An)` (An = 0..7)
    fn move_w_imm_disp(&mut self, imm: u16, disp: i16, an: u16) {
        self.w(0x317C | ((an & 7) << 9));
        self.w(imm);
        self.w(disp as u16);
    }

    /// `MOVE.L #imm32, (An)+`
    fn move_l_imm_postinc(&mut self, imm: u32, an: u16) {
        self.w(0x20FC | ((an & 7) << 9));
        self.l(imm);
    }

    /// `MOVEA.L #imm32, An`
    fn movea_l_imm(&mut self, imm: u32, an: u16) {
        self.w(0x207C | ((an & 7) << 9));
        self.l(imm);
    }

    /// `MOVE.L #imm32, Dn`
    fn move_l_imm_d(&mut self, imm: u32, dn: u16) {
        self.w(0x203C | ((dn & 7) << 9));
        self.l(imm);
    }

    /// `MOVE.W #imm16, Dn`
    fn move_w_imm_d(&mut self, imm: u16, dn: u16) {
        self.w(0x303C | ((dn & 7) << 9));
        self.w(imm);
    }

    /// `MOVE.L Dn, (abs.L)`
    fn move_l_d_abs(&mut self, dn: u16, addr: u32) {
        self.w(0x23C0 | (dn & 7));
        self.l(addr);
    }

    /// `MOVE.W Dn, (abs.L)`
    fn move_w_d_abs(&mut self, dn: u16, addr: u32) {
        self.w(0x33C0 | (dn & 7));
        self.l(addr);
    }

    /// `MOVE.L (abs.L), Dn`
    fn move_l_abs_d(&mut self, addr: u32, dn: u16) {
        self.w(0x2039 | ((dn & 7) << 9));
        self.l(addr);
    }

    /// `MOVE.W (abs.L), Dn`
    fn move_w_abs_d(&mut self, addr: u32, dn: u16) {
        self.w(0x3039 | ((dn & 7) << 9));
        self.l(addr);
    }

    /// `MOVE.B (abs.L), Dn`
    fn move_b_abs_d(&mut self, addr: u32, dn: u16) {
        self.w(0x1039 | ((dn & 7) << 9));
        self.l(addr);
    }

    /// `MOVE.W Dn, disp(An)`
    fn move_w_d_disp(&mut self, dn: u16, disp: i16, an: u16) {
        self.w(0x3140 | ((an & 7) << 9) | (dn & 7));
        self.w(disp as u16);
    }

    /// `ADDQ.L #imm (1..8), (abs.L)`
    fn addq_l_abs(&mut self, imm: u16, addr: u32) {
        let q = (imm & 7) << 9;
        self.w(0x50B9 | q);
        self.l(addr);
    }

    /// `DBRA Dn, target_byte_offset`
    fn dbra(&mut self, dn: u16, target_off: u32) {
        self.w(0x51C8 | (dn & 7));
        let disp = (target_off as i32) - (self.byte_offset() as i32);
        self.w(disp as i16 as u16);
    }

    /// `BRA.W target_byte_offset`
    fn bra_w(&mut self, target_off: u32) {
        self.w(0x6000);
        let disp = (target_off as i32) - (self.byte_offset() as i32);
        self.w(disp as i16 as u16);
    }

    /// `STOP #$2000` (enables all IRQ levels 1..6 and halts cleanly until next interrupt).
    fn stop_2000(&mut self) {
        self.w(0x4E72);
        self.w(0x2000);
    }

    /// `RTE`
    fn rte(&mut self) {
        self.w(0x4E73);
    }

    /// Emits `BTST #14, $002(A5); BNE.S -6` (waits until Blitter `BBUSY` clears; assumes `A5 = $DFF000`).
    fn wait_blitter_a5(&mut self) {
        // BTST #6, $002(A5)  (bit 14 of word $002 is bit 6 of even byte $002!)
        self.w(0x082D);
        self.w(0x0006);
        self.w(0x0002);
        // BNE.S -8
        self.w(0x66F8);
    }

    fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.words.len() * 2);
        for &w in &self.words {
            out.extend_from_slice(&w.to_be_bytes());
        }
        out
    }
}

/// Wraps assembled M68k machine code into a canonical 880 KiB DD `.adf` image with a valid
/// `"DOS\0"` bootblock header and verified 1s-complement carry-wraparound checksum.
fn wrap_code_into_bootable_adf(code: &[u8], extra_sector2: Option<&[u8]>) -> Vec<u8> {
    assert!(
        code.len() <= 1024 - 12,
        "bootblock code {} bytes exceeds 1012-byte Amiga bootblock limit",
        code.len()
    );
    let mut adf = vec![0u8; AMIGA_ADF_DD_BYTES];
    adf[0..4].copy_from_slice(b"DOS\0");
    // Root block pointer = 880
    adf[8..12].copy_from_slice(&880u32.to_be_bytes());
    adf[12..12 + code.len()].copy_from_slice(code);
    let chk = compute_amiga_bootblock_checksum(&adf[0..1024]);
    adf[4..8].copy_from_slice(&chk.to_be_bytes());

    if let Some(sec2) = extra_sector2 {
        let n = sec2.len().min(512);
        adf[1024..1024 + n].copy_from_slice(&sec2[..n]);
    }
    adf
}

/// Emits a common Level 3 VBlank ISR suffix updating `FRAME_COUNT`, `JOY_STATE`, `LAST_KBD_SDR`,
/// `CLX_LATCH`, and animating a Copper color word at `anim_cop_color_addr`.
fn emit_vblank_isr_at(
    a: &mut M68kAsm,
    base_pc: u32,
    anim_cop_color_addr: u32,
    extra_fn: impl FnOnce(&mut M68kAsm),
) -> u32 {
    let isr_addr = base_pc + a.byte_offset();
    // Save D0-D1/A0
    a.w(0x48E7); // MOVEM.L D0-D1/A0, -(SP)
    a.w(0xC080);

    a.addq_l_abs(1, smoke_addrs::FRAME_COUNT);

    // Snapshot JOY0DAT | JOY1DAT -> smoke_addrs::JOY_STATE
    a.move_w_abs_d(0x00DF_F00A, 0);
    a.w(0x4840); // SWAP D0
    a.move_w_abs_d(0x00DF_F00C, 0);
    a.move_l_d_abs(0, smoke_addrs::JOY_STATE);

    // Snapshot CIAA SDR -> smoke_addrs::LAST_KBD_SDR
    a.move_l_imm_d(0, 0);
    a.move_b_abs_d(0x00BF_EC01, 0);
    a.move_l_d_abs(0, smoke_addrs::LAST_KBD_SDR);

    // Latch CLXDAT (OR into CLX_LATCH so sticky collisions remain visible)
    a.move_l_imm_d(0, 0);
    a.move_w_abs_d(0x00DF_F00E, 0);
    a.w(0x0240); // ANDI.W #$7FFF, D0
    a.w(0x7FFF);
    a.w(0x81B9); // OR.L D0, abs.L
    a.l(smoke_addrs::CLX_LATCH);

    // Animate Copper color register at `anim_cop_color_addr` with live frame count + joy/kbd
    a.move_l_abs_d(smoke_addrs::FRAME_COUNT, 0);
    a.w(0x0240); // ANDI.W #$000F, D0
    a.w(0x000F);
    a.w(0x0040); // ORI.W #$0480, D0
    a.w(0x0480);
    a.move_w_d_abs(0, anim_cop_color_addr);

    extra_fn(a);

    // Clear VERTB (bit 5) in INTREQ
    a.move_w_imm_abs(0x0020, 0x00DF_F09C);

    // Restore D0-D1/A0 and RTE
    a.w(0x4CDF); // MOVEM.L (SP)+, D0-D1/A0
    a.w(0x0103);
    a.rte();
    isr_addr
}

/// Builds Case 1: `amiga-smoke-a500-pal-copper-blitter-120f`
/// Exercises Copper `WAIT`/`MOVE`/`SKIP`, 4-ch Blitter minterm copy, descending inclusive area fill,
/// hardware Bresenham line draw, 4-ch Paula stereo DMA audio, and live input telemetry.
fn build_case1_copper_blitter_adf() -> Vec<u8> {
    let base = crate::hle_kickstart::HLE_BOOTBLOCK_ADDR + 12;
    let mut a = M68kAsm::new();

    // A5 = $DFF000 (custom chips)
    a.movea_l_imm(0x00DF_F000, 5);
    a.move_w_imm_disp(0x7FFF, 0x096, 5); // Disable all DMA
    a.move_w_imm_disp(0x7FFF, 0x09A, 5); // Disable all IRQs
    a.move_w_imm_disp(0x7FFF, 0x09C, 5); // Clear pending IRQs
    a.move_l_imm_abs(0xA500_0001, smoke_addrs::MAGIC);

    // 1) Prepare 16-word source BOB pattern at $0000_8000 and 2 bitplanes at $0001_0000 & $0001_4000.
    a.movea_l_imm(0x0000_8000, 0);
    a.move_w_imm_d(15, 0);
    let bob_loop = a.byte_offset();
    a.move_l_imm_postinc(0xFF00_AA55, 0);
    a.dbra(0, bob_loop);

    // Enable Blitter DMA (`DMAEN | BLTEN`)
    a.move_w_imm_disp(0x8240, 0x096, 5);

    // 2) Blitter Test A: Area Copy (A -> D, LF = $F0) into Plane 0 at $0001_0140 (4 words x 16 rows)
    a.move_w_imm_disp(0x09F0, 0x040, 5); // BLTCON0: USEA|USED, LF=$F0
    a.move_w_imm_disp(0x0000, 0x042, 5); // BLTCON1: ascending
    a.move_w_imm_disp(0xFFFF, 0x044, 5); // BLTAFWM
    a.move_w_imm_disp(0xFFFF, 0x046, 5); // BLTALWM
    a.move_w_imm_disp(0x0000, 0x064, 5); // BLTAMOD = 0
    a.move_w_imm_disp(0x0020, 0x066, 5); // BLTDMOD = 40 - 8 = 32
    a.move_l_imm_abs(0x0000_8000, 0x00DF_F050); // BLTAPT
    a.move_l_imm_abs(0x0001_0140, 0x00DF_F054); // BLTDPT
    a.move_w_imm_disp((16 << 6) | 4, 0x058, 5); // BLTSIZE: 16 rows x 4 words
    a.wait_blitter_a5();

    // 3) Blitter Test B: Descending Inclusive Area Fill (`IFE` + `DESC`) on Plane 1 ($0001_4300)
    // Draw left/right vertical outline bits on 16 rows then fill inclusively!
    a.movea_l_imm(0x0001_4300, 0);
    a.move_w_imm_d(15, 0);
    let outline_loop = a.byte_offset();
    a.move_w_imm_disp(0x8001, 0, 0); // Bit 15 and Bit 0 set -> inclusive fill produces 0xFFFF!
    a.w(0xD1FC); // ADDA.L #40, A0
    a.l(40);
    a.dbra(0, outline_loop);

    a.move_w_imm_disp(0x09F0, 0x040, 5); // USEA | USED, LF=$F0
    a.move_w_imm_disp(0x000A, 0x042, 5); // DESC (bit 1) | IFE (bit 3)
    a.move_w_imm_disp(0x0026, 0x064, 5); // BLTAMOD = 38
    a.move_w_imm_disp(0x0026, 0x066, 5); // BLTDMOD = 38
    a.move_l_imm_abs(0x0001_4300 + 15 * 40, 0x00DF_F050);
    a.move_l_imm_abs(0x0001_4300 + 15 * 40, 0x00DF_F054);
    a.move_w_imm_disp((16 << 6) | 1, 0x058, 5); // 16 rows x 1 word
    a.wait_blitter_a5();

    // 4) Blitter Test C: Hardware Bresenham Line Draw (`LINE = 1`, dx=96, dy=48 -> octant SUD=1)
    a.move_w_imm_disp(0x0BCA, 0x040, 5); // ASH=0, USEA|USEC|USED, LF=$CA (OR)
    a.move_w_imm_disp(0xF011, 0x042, 5); // BSH=15, SUD=1 (X-major), LINE=1
    a.move_w_imm_disp(0x8000, 0x074, 5); // BLTADAT = $8000
    a.move_w_imm_disp(0xFFFF, 0x072, 5); // BLTBDAT = solid
    a.move_w_imm_disp(0xFFFF, 0x044, 5); // BLTAFWM
    a.move_w_imm_disp(0xFFFF, 0x046, 5); // BLTALWM
    a.move_w_imm_disp((-192i16) as u16, 0x064, 5); // BLTAMOD = 4*(48-96) = -192
    a.move_w_imm_disp(192u16, 0x062, 5); // BLTBMOD = 4*48 = 192
    a.move_w_imm_disp(40, 0x060, 5); // BLTCMOD = 40
    a.move_w_imm_disp(40, 0x066, 5); // BLTDMOD = 40
    a.move_l_imm_abs(0, 0x00DF_F050); // BLTAPT = 4*48 - 2*96 = 0
    a.move_l_imm_abs(0x0001_0640, 0x00DF_F048); // BLTCPT
    a.move_l_imm_abs(0x0001_0640, 0x00DF_F054); // BLTDPT
    a.move_w_imm_disp((96 << 6) | 2, 0x058, 5); // 96 pixels!
    a.wait_blitter_a5();

    // Verify filled word ($0001_4300 == $FFFF) into CPU_CHECKSUM
    a.move_l_imm_d(0, 0);
    a.move_w_abs_d(0x0001_4300, 0);
    a.move_l_d_abs(0, smoke_addrs::CPU_CHECKSUM);

    // 5) Build 32-byte Paula PCM waveform at $0000_9000 & start all 4 stereo channels (L-R-R-L).
    a.movea_l_imm(0x0000_9000, 0);
    a.move_l_imm_postinc(0x0030_5A70, 0);
    a.move_l_imm_postinc(0x7F70_5A30, 0);
    a.move_l_imm_postinc(0x00D0_A690, 0);
    a.move_l_imm_postinc(0x8190_A6D0, 0);
    for (ch, per) in [(0u16, 420u16), (1, 333), (2, 280), (3, 210)] {
        let off = 0x0A0 + ch * 0x10;
        a.move_l_imm_abs(0x0000_9000, 0x00DF_F000 + u32::from(off));
        a.move_w_imm_disp(8, (off + 4) as i16, 5); // 8 words = 16 bytes
        a.move_w_imm_disp(per, (off + 6) as i16, 5);
        a.move_w_imm_disp(40, (off + 8) as i16, 5);
    }

    // 6) Build Copper List at $0000_A000 with WAIT, MOVE, and SKIP!
    a.movea_l_imm(0x0000_A000, 0);
    a.move_l_imm_postinc(0x0100_2200, 0); // BPLCON0: 2 planes, COLOR
    a.move_l_imm_postinc(0x0102_0000, 0); // BPLCON1
    a.move_l_imm_postinc(0x0108_0000, 0); // BPL1MOD
    a.move_l_imm_postinc(0x010A_0000, 0); // BPL2MOD
    a.move_l_imm_postinc(0x008E_2C81, 0); // DIWSTRT
    a.move_l_imm_postinc(0x0090_2CC1, 0); // DIWSTOP PAL
    a.move_l_imm_postinc(0x0092_0038, 0); // DDFSTRT
    a.move_l_imm_postinc(0x0094_00D0, 0); // DDFSTOP
    a.move_l_imm_postinc(0x00E0_0001, 0); // BPL1PTH = $0001
    a.move_l_imm_postinc(0x00E2_0000, 0); // BPL1PTL = $0000
    a.move_l_imm_postinc(0x00E4_0001, 0); // BPL2PTH = $0001
    a.move_l_imm_postinc(0x00E6_4000, 0); // BPL2PTL = $4000
    a.move_l_imm_postinc(0x0180_0114, 0); // COLOR00 ($0000_A030 -> color word at $A032)
    a.move_l_imm_postinc(0x0182_0FF0, 0); // COLOR01
    a.move_l_imm_postinc(0x0184_00DF, 0); // COLOR02
    a.move_l_imm_postinc(0x0186_0F53, 0); // COLOR03
                                          // Mid-frame Copper WAIT + MOVE + SKIP + bitplane split!
    a.move_l_imm_postinc(0x6007_FFFE, 0); // WAIT V=$60
    a.move_l_imm_postinc(0x0180_0237, 0); // COLOR00 band 2
    a.move_l_imm_postinc(0x6001_FFFF, 0); // SKIP if V >= $60 (true -> skips next black MOVE!)
    a.move_l_imm_postinc(0x0180_0000, 0); // Skipped by Copper SKIP!
    a.move_l_imm_postinc(0xA007_FFFE, 0); // WAIT V=$A0
    a.move_l_imm_postinc(0x0180_0526, 0); // COLOR00 band 3 (animated at $A056)
    a.move_l_imm_postinc(0x00E0_0001, 0); // Bitplane split: swap BPL1 -> $0001_4000
    a.move_l_imm_postinc(0x00E2_4000, 0);
    a.move_l_imm_postinc(0xFFFF_FFFE, 0); // Copper END

    a.move_l_imm_abs(0x0000_A000, 0x00DF_F080); // COP1LC
    a.move_w_imm_disp(0x0000, 0x088, 5); // COPJMP1
    a.move_w_imm_disp(0x83CF, 0x096, 5); // DMAEN | BPLEN | COPEN | BLTEN | AUD0..3

    // Install VBlank ISR (placeholder patched after loop)
    let isr_patch_off = a.byte_offset() + 2;
    a.move_l_imm_abs(0, 0x0000_006C); // Vector 27 (Level 3 VERTB)
    a.move_w_imm_disp(0xC020, 0x09A, 5); // INTEN | VERTB

    let main_loop = a.byte_offset();
    a.stop_2000();
    a.bra_w(main_loop);

    let isr_addr = emit_vblank_isr_at(&mut a, base, 0x0000_A056, |_| {});
    a.words[(isr_patch_off / 2) as usize] = (isr_addr >> 16) as u16;
    a.words[(isr_patch_off / 2 + 1) as usize] = (isr_addr & 0xFFFF) as u16;

    wrap_code_into_bootable_adf(&a.to_bytes(), None)
}

/// Builds Case 2: `amiga-smoke-a500-ntsc-dpf-ehb-ham6-120f`
/// Exercises NTSC 59.94 Hz ECS, 2 MiB Fast RAM probe, Dual Playfield (3+3), EHB (64-color),
/// HAM6 (4,096-color), attached 16-color sprites (`SPR0+SPR1`), and `CLXDAT` collisions.
fn build_case2_dpf_ehb_ham6_adf() -> Vec<u8> {
    let base = crate::hle_kickstart::HLE_BOOTBLOCK_ADDR + 12;
    let mut a = M68kAsm::new();

    a.movea_l_imm(0x00DF_F000, 5);
    a.move_w_imm_disp(0x7FFF, 0x096, 5);
    a.move_w_imm_disp(0x7FFF, 0x09A, 5);
    a.move_w_imm_disp(0x7FFF, 0x09C, 5);
    a.move_l_imm_abs(0xA500_0002, smoke_addrs::MAGIC);

    // Probe 2 MiB Zorro II Fast RAM at $200000!
    a.move_l_imm_abs(0xEC52_0000, 0x0020_0000);
    a.move_l_abs_d(0x0020_0000, 0);
    a.move_l_d_abs(0, smoke_addrs::FAST_RAM_PROBE);

    // Fill 6 bitplanes at $0001_0000 + p*$2800 (40 B x 200 rows = 8000 B <= $2800) with distinct patterns
    // so DPF (top), EHB (mid), and HAM6 (bottom) produce rich, distinct RGB pixels.
    for (p, pat) in [
        (0u32, 0xAAAA_5555u32),
        (1, 0xCCCC_3333),
        (2, 0xF0F0_0F0F),
        (3, 0xFF00_00FF),
        (4, 0xFFFF_0000),
        (5, 0x0000_FFFF),
    ] {
        a.movea_l_imm(0x0001_0000 + p * 0x2800, 0);
        a.move_w_imm_d(1999, 0); // 2000 longs = 8000 bytes
        let l = a.byte_offset();
        a.move_l_imm_postinc(pat, 0);
        a.dbra(0, l);
    }

    // Build Attached 16-Color Hardware Sprite pair (`SPR0` at $0000_8800, `SPR1` with ATTACH at $0000_8900)
    a.movea_l_imm(0x0000_8800, 0);
    a.move_l_imm_postinc(0x5090_6000, 0); // VSTART=$50, HSTART=$90, VSTOP=$60
    a.move_w_imm_d(15, 0);
    let s0 = a.byte_offset();
    a.move_l_imm_postinc(0xFF00_0FF0, 0);
    a.dbra(0, s0);
    a.move_l_imm_postinc(0, 0);

    a.movea_l_imm(0x0000_8900, 0);
    a.move_l_imm_postinc(0x5090_6080, 0); // Same box + ATTACH (bit 7 of CTL = $80)!
    a.move_w_imm_d(15, 0);
    let s1 = a.byte_offset();
    a.move_l_imm_postinc(0x0F0F_F0F0, 0);
    a.dbra(0, s1);
    a.move_l_imm_postinc(0, 0);

    // Copper list at $0000_A000 switching modes mid-frame: DPF (3+3) -> EHB (64c) -> HAM6 (4096c)!
    a.movea_l_imm(0x0000_A000, 0);
    a.move_l_imm_postinc(0x008E_2C81, 0); // DIWSTRT
    a.move_l_imm_postinc(0x0090_F4C1, 0); // DIWSTOP NTSC (200 lines)
    a.move_l_imm_postinc(0x0092_0038, 0);
    a.move_l_imm_postinc(0x0094_00D0, 0);
    a.move_l_imm_postinc(0x0108_0000, 0);
    a.move_l_imm_postinc(0x010A_0000, 0);
    a.move_l_imm_postinc(0x0104_0024, 0); // BPLCON2: sprites above playfields
    a.move_l_imm_postinc(0x0098_0041, 0); // CLXCON: enable plane 1 collision match
                                          // Bitplane pointers BPL1..6
    for p in 0u32..6 {
        let addr = 0x0001_0000 + p * 0x2800;
        let reg_hi = (0x00E0 + p * 4) as u16;
        let reg_lo = (0x00E2 + p * 4) as u16;
        a.move_l_imm_postinc((u32::from(reg_hi) << 16) | (addr >> 16), 0);
        a.move_l_imm_postinc((u32::from(reg_lo) << 16) | (addr & 0xFFFF), 0);
    }
    // Sprite pointers SPR0..SPR1
    a.move_l_imm_postinc(0x0120_0000, 0);
    a.move_l_imm_postinc(0x0122_8800, 0);
    a.move_l_imm_postinc(0x0124_0000, 0);
    a.move_l_imm_postinc(0x0126_8900, 0);
    // Base palette colors
    a.move_l_imm_postinc(0x0180_0123, 0); // COLOR00
    a.move_l_imm_postinc(0x0182_0F44, 0); // COLOR01 (PF1)
    a.move_l_imm_postinc(0x0184_04F4, 0); // COLOR02
    a.move_l_imm_postinc(0x0186_044F, 0); // COLOR03
    a.move_l_imm_postinc(0x0190_0FA0, 0); // COLOR08 (PF2)
    a.move_l_imm_postinc(0x0192_0AF0, 0); // COLOR09
    a.move_l_imm_postinc(0x01A2_0FFF, 0); // COLOR17 (Sprite)
    a.move_l_imm_postinc(0x01AE_0F0F, 0); // COLOR23 (Attached Sprite)
                                          // Band 1: Dual Playfield 3+3 (`BPLCON0 = $6600`: 6 planes | DPF | COLOR) + sub-pixel BPLCON1
    let scroll_cop_addr = 0x0000_A000 + 26 * 4 + 2; // exact offset of BPLCON1 MOVE below
    a.move_l_imm_postinc(0x0102_0024, 0); // BPLCON1 ($A06A)
    a.move_l_imm_postinc(0x0100_6600, 0); // BPLCON0: DPF 3+3
                                          // Band 2 (V = $70): Extra-Half-Brite (`BPLCON0 = $6200`: 6 planes | COLOR, !DPF, !HAM)
    a.move_l_imm_postinc(0x7007_FFFE, 0);
    a.move_l_imm_postinc(0x0100_6200, 0);
    // Band 3 (V = $B0): HAM6 (`BPLCON0 = $6A00`: 6 planes | HAM | COLOR)
    a.move_l_imm_postinc(0xB007_FFFE, 0);
    a.move_l_imm_postinc(0x0100_6A00, 0);
    a.move_l_imm_postinc(0xFFFF_FFFE, 0);

    a.move_l_imm_abs(0x0000_A000, 0x00DF_F080);
    a.move_w_imm_disp(0x0000, 0x088, 5);
    a.move_w_imm_disp(0x83A0, 0x096, 5); // DMAEN | BPLEN | COPEN | SPREN

    let isr_patch_off = a.byte_offset() + 2;
    a.move_l_imm_abs(0, 0x0000_006C);
    a.move_w_imm_disp(0xC020, 0x09A, 5);

    let main_loop = a.byte_offset();
    a.stop_2000();
    a.bra_w(main_loop);

    let isr_addr = emit_vblank_isr_at(&mut a, base, scroll_cop_addr, |_| {});
    a.words[(isr_patch_off / 2) as usize] = (isr_addr >> 16) as u16;
    a.words[(isr_patch_off / 2 + 1) as usize] = (isr_addr & 0xFFFF) as u16;

    wrap_code_into_bootable_adf(&a.to_bytes(), None)
}

/// Builds Case 3: `amiga-smoke-a1200-pal-aga-ham8-68020-120f`
/// Exercises MC68020 32-bit ISA (`EXTB.L`, `MULU.L`, `BFINS`/`BFEXTU`, `MOVEC CACR`), 4 MiB Fast RAM,
/// AGA Lisa 24-bit 256-entry palette (`BPLCON3` banks + `LOCT`), `FMODE=3` 64-bit fetches,
/// 8-bitplane 256-color + HAM8 (262,144 colors), and CD32 7-button serial pad readout.
fn build_case3_aga_ham8_68020_adf() -> Vec<u8> {
    let base = crate::hle_kickstart::HLE_BOOTBLOCK_ADDR + 12;
    let mut a = M68kAsm::new();

    a.movea_l_imm(0x00DF_F000, 5);
    a.move_w_imm_disp(0x7FFF, 0x096, 5);
    a.move_w_imm_disp(0x7FFF, 0x09A, 5);
    a.move_w_imm_disp(0x7FFF, 0x09C, 5);
    a.move_l_imm_abs(0xA120_0003, smoke_addrs::MAGIC);

    // 1) Genuine MC68020 32-bit ISA verification:
    //    - Enable 256B I-cache via `MOVEC D0, CACR` (`$4E7B $0002`, EI=1)
    a.move_l_imm_d(0x0000_0009, 0); // EI | CI
    a.w(0x4E7B);
    a.w(0x0002); // MOVEC D0, CACR
                 //    - `EXTB.L D1` on 0xFE -> 0xFFFF_FFFE, `MULU.L #$0001_0001, D2`, `BFINS`/`BFEXTU`
    a.move_l_imm_d(0x0000_007F, 1);
    a.w(0x49C1); // EXTB.L D1 -> 0x0000_007F
    a.move_l_imm_d(0x0001_2345, 2);
    // MULU.L D1, D2 (`$4C01 $2000` -> D2 = D2 * D1 = 0x0090_7D5B)
    a.w(0x4C01);
    a.w(0x2000);
    // BFEXTU D2{8:12}, D3 (`$E9C2 $320C`)
    a.w(0xE9C2);
    a.w(0x320C);
    a.move_l_d_abs(3, smoke_addrs::CPU_CHECKSUM);

    // 2) Probe 4 MiB Fast RAM at $200000 and $500000
    a.move_l_imm_abs(0xA6A0_4020, 0x0020_0000);
    a.move_l_abs_d(0x0020_0000, 0);
    a.move_l_d_abs(0, smoke_addrs::FAST_RAM_PROBE);

    // 3) Populate 8 AGA bitplanes at $0003_0000 + p*$3000 (40 B x 256 rows = 10240 B <= $3000)
    for p in 0u32..8 {
        let pat = 0x1122_3344u32.rotate_left(p * 4) ^ (0xA55A_00FFu32.wrapping_mul(p + 1));
        a.movea_l_imm(0x0003_0000 + p * 0x3000, 0);
        a.move_w_imm_d(2559, 0); // 2560 longs = 10240 bytes
        let l = a.byte_offset();
        a.move_l_imm_postinc(pat, 0);
        a.dbra(0, l);
    }

    // 4) Program AGA Lisa 24-bit 256-entry palette across banks 0..7 (both LOCT=0 & LOCT=1!)
    //    Write bank 0..7 via loop: BPLCON3 = (bank << 13) | 0x0C00 (LOCT=0), then | 0x0E00 (LOCT=1)
    a.move_w_imm_d(7, 2); // bank = 7..0
    let bank_loop = a.byte_offset();
    a.w(0x3002); // MOVE.W D2, D0
    a.w(0xE948); // LSL.W #4, D0
    a.w(0xE948); // LSL.W #4, D0
    a.w(0xEB48); // LSL.W #5, D0 (total << 13)
    a.w(0x0040); // ORI.W #$0C00, D0 (LOCT=0)
    a.w(0x0C00);
    a.move_w_d_disp(0, 0x106, 5); // BPLCON3
    a.movea_l_imm(0x00DF_F180, 1);
    a.move_w_imm_d(31, 1);
    let col_loop = a.byte_offset();
    a.w(0x3001); // MOVE.W D1, D0
    a.w(0xE948); // LSL.W #4, D0
    a.w(0x8042); // OR.W D2, D0
    a.w(0x32C0); // MOVE.W D0, (A1)+
    a.dbra(1, col_loop);
    // Now set LOCT=1 for fine 24-bit lower nibbles on COLOR01
    a.w(0x3002);
    a.w(0xE948);
    a.w(0xE948);
    a.w(0xEB48);
    a.w(0x0040);
    a.w(0x0E00); // LOCT=1
    a.move_w_d_disp(0, 0x106, 5);
    a.move_w_imm_disp(0x05A3, 0x182, 5);
    a.dbra(2, bank_loop);
    a.move_w_imm_disp(0x0C00, 0x106, 5); // Restore bank 0, LOCT=0

    // 5) Build AGA Copper List at $0000_A000: FMODE=3 (64-bit), 8-bitplane 256c -> HAM8 split!
    a.movea_l_imm(0x0000_A000, 0);
    a.move_l_imm_postinc(0x01FC_0003, 0); // FMODE = 3 (64-bit bitplanes)
    a.move_l_imm_postinc(0x008E_2C81, 0);
    a.move_l_imm_postinc(0x0090_2CC1, 0);
    a.move_l_imm_postinc(0x0092_0038, 0);
    a.move_l_imm_postinc(0x0094_00D0, 0);
    a.move_l_imm_postinc(0x0108_0000, 0);
    a.move_l_imm_postinc(0x010A_0000, 0);
    for p in 0u32..8 {
        let addr = 0x0003_0000 + p * 0x3000;
        let reg_hi = (0x00E0 + p * 4) as u16;
        let reg_lo = (0x00E2 + p * 4) as u16;
        a.move_l_imm_postinc((u32::from(reg_hi) << 16) | (addr >> 16), 0);
        a.move_l_imm_postinc((u32::from(reg_lo) << 16) | (addr & 0xFFFF), 0);
    }
    // Top half: 8-bitplane 256-color (`BPLCON0 = $0210`: BPU3=1, BPU2..0=0, COLOR=1)
    let anim_color_addr = 0x0000_A000 + 23 * 4 + 2;
    a.move_l_imm_postinc(0x0180_0125, 0); // COLOR00
    a.move_l_imm_postinc(0x0100_0210, 0); // 8 bitplanes 256-color!
                                          // Bottom half (V = $AC): HAM8 (`BPLCON0 = $0A10`: BPU3=1 | HAM | COLOR)
    a.move_l_imm_postinc(0xAC07_FFFE, 0);
    a.move_l_imm_postinc(0x0100_0A10, 0); // AGA HAM8 (262,144 colors)!
    a.move_l_imm_postinc(0xFFFF_FFFE, 0);

    a.move_l_imm_abs(0x0000_A000, 0x00DF_F080);
    a.move_w_imm_disp(0x0000, 0x088, 5);
    a.move_w_imm_disp(0x8380, 0x096, 5); // DMAEN | BPLEN | COPEN

    let isr_patch_off = a.byte_offset() + 2;
    a.move_l_imm_abs(0, 0x0000_006C);
    a.move_w_imm_disp(0xC020, 0x09A, 5);

    let main_loop = a.byte_offset();
    a.stop_2000();
    a.bra_w(main_loop);

    // VBlank ISR also executes authentic CD32 7-button serial shift protocol on Port 1!
    let isr_addr = emit_vblank_isr_at(&mut a, base, anim_color_addr, |a| {
        // Enter CD32 shift mode: CIAA DDRA bit 7 = 1 (output), POTGO = $8000 (pin 9 low)
        a.move_b_imm_abs(0x83, 0x00BF_E201); // DDRA = $83
        a.move_w_imm_abs(0x8000, 0x00DF_F034); // POTGO = $8000
        a.move_l_imm_d(0, 0); // D0 accumulates active-high 7-button mask
        a.move_w_imm_d(6, 1); // 7 bits (Blue, Red, Yellow, Green, R, L, Play)
        let cd32_loop = a.byte_offset();
        a.move_b_imm_abs(0x00, 0x00BF_E001); // CLK low (OVL=0, LED=0)
                                             // Test POTGOR ($DFF016) bit 14: 0 = pressed -> set bit 0 of D0
        a.w(0xE388); // LSL.L #1, D0
        a.w(0x0839); // BTST #6, $00DF_F016 (bit 14 of word is bit 6 of high byte!)
        a.w(0x0006);
        a.l(0x00DF_F016);
        a.w(0x6602); // BNE.S +2 (if 1 = released, skip ADDQ)
        a.w(0x5280); // ADDQ.L #1, D0
        a.move_b_imm_abs(0x80, 0x00BF_E001); // CLK high -> rising edge shifts next bit!
        a.dbra(1, cd32_loop);
        a.move_b_imm_abs(0x03, 0x00BF_E201); // Restore CIAA DDRA = $03
        a.move_w_imm_abs(0xFF00, 0x00DF_F034); // Release POTGO
        a.move_l_d_abs(0, smoke_addrs::CD32_BUTTONS);
    });
    a.words[(isr_patch_off / 2) as usize] = (isr_addr >> 16) as u16;
    a.words[(isr_patch_off / 2 + 1) as usize] = (isr_addr & 0xFFFF) as u16;

    wrap_code_into_bootable_adf(&a.to_bytes(), None)
}

/// Builds Case 4: `amiga-smoke-paula-modulation-cia-180f`
/// Exercises sustained Paula 4-ch DMA PCM with `ADKCON` volume (`USE0V1`) & period (`USE2P3`)
/// modulation, A500 LED filter toggle, Dual CIA 8520 Timers A/B + TOD + Level 2 `PORTS` & Level 6 `EXTER` IRQs.
fn build_case4_paula_cia_adf() -> Vec<u8> {
    let base = crate::hle_kickstart::HLE_BOOTBLOCK_ADDR + 12;
    let mut a = M68kAsm::new();

    a.movea_l_imm(0x00DF_F000, 5);
    a.move_w_imm_disp(0x7FFF, 0x096, 5);
    a.move_w_imm_disp(0x7FFF, 0x09A, 5);
    a.move_w_imm_disp(0x7FFF, 0x09C, 5);
    a.move_l_imm_abs(0xA500_0004, smoke_addrs::MAGIC);

    // 1) Volume modulation table for Ch0 -> Ch1 at $0000_9000 (words 8..64)
    a.movea_l_imm(0x0000_9000, 0);
    a.move_l_imm_postinc(0x0010_0020, 0);
    a.move_l_imm_postinc(0x0030_0040, 0);
    a.move_l_imm_postinc(0x0038_0028, 0);
    a.move_l_imm_postinc(0x0018_0008, 0);

    // 2) Carrier waveform for Ch1 & Ch3 at $0000_9100 (signed 8-bit PCM)
    a.movea_l_imm(0x0000_9100, 0);
    a.move_l_imm_postinc(0x0040_707F, 0);
    a.move_l_imm_postinc(0x7040_00C0, 0);
    a.move_l_imm_postinc(0x9081_90C0, 0);
    a.move_l_imm_postinc(0x0030_607F, 0);

    // 3) Period modulation table for Ch2 -> Ch3 at $0000_9200 (periods 220..360)
    a.movea_l_imm(0x0000_9200, 0);
    a.move_l_imm_postinc(0x00DC_0100, 0);
    a.move_l_imm_postinc(0x0128_0150, 0);
    a.move_l_imm_postinc(0x0168_0140, 0);
    a.move_l_imm_postinc(0x0110_00E8, 0);

    // Configure all 4 Paula channels:
    // Ch0 modulates Ch1 volume (`USE0V1` = ADKCON bit 0)
    a.move_l_imm_abs(0x0000_9000, 0x00DF_F0A0);
    a.move_w_imm_disp(8, 0x0A4, 5);
    a.move_w_imm_disp(4000, 0x0A6, 5);
    a.move_w_imm_disp(64, 0x0A8, 5);
    // Ch1 carrier
    a.move_l_imm_abs(0x0000_9100, 0x00DF_F0B0);
    a.move_w_imm_disp(8, 0x0B4, 5);
    a.move_w_imm_disp(300, 0x0B6, 5);
    a.move_w_imm_disp(48, 0x0B8, 5);
    // Ch2 modulates Ch3 period (`USE2P3` = ADKCON bit 6)
    a.move_l_imm_abs(0x0000_9200, 0x00DF_F0C0);
    a.move_w_imm_disp(8, 0x0C4, 5);
    a.move_w_imm_disp(5000, 0x0C6, 5);
    a.move_w_imm_disp(64, 0x0C8, 5);
    // Ch3 carrier
    a.move_l_imm_abs(0x0000_9100, 0x00DF_F0D0);
    a.move_w_imm_disp(8, 0x0D4, 5);
    a.move_w_imm_disp(260, 0x0D6, 5);
    a.move_w_imm_disp(56, 0x0D8, 5);

    // Enable ADKCON USE0V1 (bit 0) + USE2P3 (bit 6) = $8041
    a.move_w_imm_disp(0x8041, 0x09E, 5);

    // 4) Configure CIAA Timer A continuous + SP keyboard IRQ -> Level 2 PORTS
    a.move_b_imm_abs(0x7F, 0x00BF_ED01); // Clear CIAA ICR mask
    a.move_b_imm_abs(0x89, 0x00BF_ED01); // Enable TA (bit 0) + SP (bit 3)
    a.move_b_imm_abs(0x40, 0x00BF_E401); // TALO = $1F40 (~8000 E-clocks -> ~90 Hz)
    a.move_b_imm_abs(0x1F, 0x00BF_E501); // TAHI
    a.move_b_imm_abs(0x11, 0x00BF_EE01); // CRA: LOAD | START

    // 5) Configure CIAB Timer A continuous + Timer B cascaded on TA -> Level 6 EXTER
    a.move_b_imm_abs(0x7F, 0x00BF_DD00);
    a.move_b_imm_abs(0x82, 0x00BF_DD00); // Enable TB (bit 1)
    a.move_b_imm_abs(0x00, 0x00BF_D400); // TALO = $0400
    a.move_b_imm_abs(0x04, 0x00BF_D500);
    a.move_b_imm_abs(0x08, 0x00BF_D600); // TBLO = 8 TA underflows
    a.move_b_imm_abs(0x00, 0x00BF_D700);
    a.move_b_imm_abs(0x11, 0x00BF_DE00); // CRA: LOAD | START
    a.move_b_imm_abs(0x51, 0x00BF_DF00); // CRB: INMODE=10 (TA underflow) | LOAD | START

    // Simple visual Copper gradient at $0000_A000
    a.movea_l_imm(0x0000_A000, 0);
    a.move_l_imm_postinc(0x0100_0200, 0);
    let anim_col = 0x0000_A000 + 4 + 2;
    a.move_l_imm_postinc(0x0180_0246, 0);
    a.move_l_imm_postinc(0x8007_FFFE, 0);
    a.move_l_imm_postinc(0x0180_0842, 0);
    a.move_l_imm_postinc(0xC007_FFFE, 0);
    a.move_l_imm_postinc(0x0180_0284, 0);
    a.move_l_imm_postinc(0xFFFF_FFFE, 0);

    a.move_l_imm_abs(0x0000_A000, 0x00DF_F080);
    a.move_w_imm_disp(0x0000, 0x088, 5);
    a.move_w_imm_disp(0x828F, 0x096, 5); // DMAEN | COPEN | AUD0..3

    // Patch vectors 26 (Level 2 PORTS), 27 (Level 3 VERTB), 30 (Level 6 EXTER)
    let p_l2 = a.byte_offset() + 2;
    a.move_l_imm_abs(0, 0x0000_0068);
    let p_l3 = a.byte_offset() + 2;
    a.move_l_imm_abs(0, 0x0000_006C);
    let p_l6 = a.byte_offset() + 2;
    a.move_l_imm_abs(0, 0x0000_0078);
    a.move_w_imm_disp(0xE028, 0x09A, 5); // INTEN | EXTER | VERTB | PORTS

    let main_loop = a.byte_offset();
    a.stop_2000();
    a.bra_w(main_loop);

    // Level 2 ISR (CIAA PORTS)
    let l2_addr = base + a.byte_offset();
    a.addq_l_abs(1, smoke_addrs::CIAA_IRQ_COUNT);
    a.move_b_abs_d(0x00BF_ED01, 7); // Read CIAA ICR to ack
    a.move_w_imm_abs(0x0008, 0x00DF_F09C); // Clear PORTS in INTREQ
    a.rte();

    // Level 6 ISR (CIAB EXTER)
    let l6_addr = base + a.byte_offset();
    a.addq_l_abs(1, smoke_addrs::CIAB_IRQ_COUNT);
    a.move_b_abs_d(0x00BF_DD00, 7); // Read CIAB ICR to ack
    a.move_w_imm_abs(0x2000, 0x00DF_F09C); // Clear EXTER in INTREQ
    a.rte();

    // Level 3 ISR (VERTB)
    let l3_addr = emit_vblank_isr_at(&mut a, base, anim_col, |a| {
        // Toggle CIAA PRA bit 1 (LED filter) every 32 frames
        a.move_l_abs_d(smoke_addrs::FRAME_COUNT, 0);
        a.w(0xE848); // LSR.W #4, D0
        a.w(0x0240); // ANDI.W #2, D0
        a.w(0x0002);
        a.w(0x13C0); // MOVE.B D0, $00BF_E001 (OVL stays 0, bit 1 toggles LED)
        a.l(0x00BF_E001);
    });

    a.words[(p_l2 / 2) as usize] = (l2_addr >> 16) as u16;
    a.words[(p_l2 / 2 + 1) as usize] = (l2_addr & 0xFFFF) as u16;
    a.words[(p_l3 / 2) as usize] = (l3_addr >> 16) as u16;
    a.words[(p_l3 / 2 + 1) as usize] = (l3_addr & 0xFFFF) as u16;
    a.words[(p_l6 / 2) as usize] = (l6_addr >> 16) as u16;
    a.words[(p_l6 / 2 + 1) as usize] = (l6_addr & 0xFFFF) as u16;

    wrap_code_into_bootable_adf(&a.to_bytes(), None)
}

/// Builds Case 5: `amiga-smoke-adf-multidrive-cow-hdf-120f`
/// Exercises Paula MFM DMA floppy read (`DSKSYNC = $4489`, double-write `DSKLEN`, turbo seek) on
/// `DF0:` AND A1200 Gayle IDE (`$DE1000` Gayle ID `0xD0`, `IDENTIFY`, `WRITE SECTORS` to LBA 1 via
/// `CowBlockStorage` `WCOV`, and `READ SECTORS` verification) on `HDF0:`.
fn build_case5_storage_cow_adf() -> Vec<u8> {
    let base = crate::hle_kickstart::HLE_BOOTBLOCK_ADDR + 12;
    let mut a = M68kAsm::new();

    a.movea_l_imm(0x00DF_F000, 5);
    a.move_w_imm_disp(0x7FFF, 0x096, 5);
    a.move_w_imm_disp(0x7FFF, 0x09A, 5);
    a.move_w_imm_disp(0x7FFF, 0x09C, 5);
    a.move_l_imm_abs(0xA120_0005, smoke_addrs::MAGIC);

    // 1) Probe 8 MiB Zorro II Fast RAM near top ($9F0000)
    a.move_l_imm_abs(0x0800_FA57, 0x009F_0000);
    a.move_l_abs_d(0x009F_0000, 0);
    a.move_l_d_abs(0, smoke_addrs::FAST_RAM_PROBE);

    // 2) Read A1200 Gayle ID ($DE1000): write resets bit counter, 8 reads shift out 0xD0 in bit 7!
    a.move_b_imm_abs(0x00, 0x00DE_1000);
    a.move_l_imm_d(0, 0);
    a.move_w_imm_d(7, 1);
    let gid_loop = a.byte_offset();
    a.w(0xE388); // LSL.L #1, D0
    a.move_b_abs_d(0x00DE_1000, 2);
    a.w(0x0802); // BTST #7, D2
    a.w(0x0007);
    a.w(0x6702); // BEQ.S +2
    a.w(0x5280); // ADDQ.L #1, D0
    a.dbra(1, gid_loop);
    a.move_l_d_abs(0, smoke_addrs::GAYLE_ID);

    // 3) Gayle IDE WRITE SECTORS (`0x30`) to LBA 1 (`0x434F`, `0x5721` = `"COW!"`) if HDF0 mounted!
    //    Check status at $DA001C != 0 before issuing IDE commands.
    a.move_b_abs_d(0x00DA_001C, 0);
    a.w(0x4A00); // TST.B D0
    let skip_ide_patch = a.byte_offset() + 2;
    a.w(0x6700); // BEQ.W skip_ide
    a.w(0x0000);

    // Issue LBA28 WRITE SECTORS (count=1, LBA=1)
    a.move_b_imm_abs(0x01, 0x00DA_0008); // sector_count = 1
    a.move_b_imm_abs(0x01, 0x00DA_000C); // lba_lo = 1
    a.move_b_imm_abs(0x00, 0x00DA_0010); // lba_mid = 0
    a.move_b_imm_abs(0x00, 0x00DA_0014); // lba_hi = 0
    a.move_b_imm_abs(0xE0, 0x00DA_0018); // drive 0, LBA mode
    a.move_b_imm_abs(0x30, 0x00DA_001C); // WRITE SECTORS
    a.move_w_imm_abs(0x434F, 0x00DA_0000); // "CO"
    a.move_w_imm_abs(0x5721, 0x00DA_0000); // "W!"
    a.move_w_imm_d(253, 1);
    let wr_loop = a.byte_offset();
    a.move_w_imm_abs(0xA120, 0x00DA_0000);
    a.dbra(1, wr_loop);

    // Read LBA 1 back via READ SECTORS (`0x20`) and store first 4 bytes into IDE_VERIFY!
    a.move_b_imm_abs(0x01, 0x00DA_0008);
    a.move_b_imm_abs(0x01, 0x00DA_000C);
    a.move_b_imm_abs(0x00, 0x00DA_0010);
    a.move_b_imm_abs(0x00, 0x00DA_0014);
    a.move_b_imm_abs(0xE0, 0x00DA_0018);
    a.move_b_imm_abs(0x20, 0x00DA_001C); // READ SECTORS
    a.move_w_abs_d(0x00DA_0000, 0);
    a.w(0x4840); // SWAP D0
    a.move_w_abs_d(0x00DA_0000, 0);
    a.move_l_d_abs(0, smoke_addrs::IDE_VERIFY);
    a.move_w_imm_d(253, 1);
    let rd_loop = a.byte_offset();
    a.move_w_abs_d(0x00DA_0000, 2);
    a.dbra(1, rd_loop);

    let skip_ide_target = a.byte_offset();
    a.words[(skip_ide_patch / 2) as usize] =
        ((skip_ide_target as i32) - (skip_ide_patch as i32)) as i16 as u16;

    // 4) Start Paula MFM DMA read of DF0: track 0 into Chip RAM $0003_0000!
    //    Select DF0: with motor ON via CIAB PRB ($BFD100): /MTR=0, /SEL0=0 (bit 3=0) -> $77
    a.move_b_imm_abs(0xFF, 0x00BF_D300); // CIAB DDRB = all outputs
    a.move_b_imm_abs(0x7F, 0x00BF_D100); // /MTR=0, all /SELx=1
    a.move_b_imm_abs(0x77, 0x00BF_D100); // Falling edge on /SEL0 latches motor ON!
    a.move_w_imm_disp(0x8400, 0x09E, 5); // ADKCON: WORDSYNC
    a.move_w_imm_disp(0x4489, 0x07E, 5); // DSKSYNC = $4489
    a.move_l_imm_abs(0x0003_0000, 0x00DF_F020); // DSKPT = $0003_0000
    a.move_w_imm_disp(0x8290, 0x096, 5); // DMAEN | COPEN | DSKEN
    a.move_w_imm_disp(0x8200, 0x024, 5); // DSKLEN write #1 (512 words)
    a.move_w_imm_disp(0x8200, 0x024, 5); // DSKLEN write #2 -> starts Paula MFM DMA!

    // Copper gradient at $0000_A000
    a.movea_l_imm(0x0000_A000, 0);
    a.move_l_imm_postinc(0x0100_0200, 0);
    let anim_col = 0x0000_A000 + 4 + 2;
    a.move_l_imm_postinc(0x0180_0153, 0);
    a.move_l_imm_postinc(0x9007_FFFE, 0);
    a.move_l_imm_postinc(0x0180_0375, 0);
    a.move_l_imm_postinc(0xFFFF_FFFE, 0);
    a.move_l_imm_abs(0x0000_A000, 0x00DF_F080);
    a.move_w_imm_disp(0x0000, 0x088, 5);

    let isr_patch = a.byte_offset() + 2;
    a.move_l_imm_abs(0, 0x0000_006C);
    a.move_w_imm_disp(0xC020, 0x09A, 5);

    let main_loop = a.byte_offset();
    a.stop_2000();
    a.bra_w(main_loop);

    // VBlank ISR checks INTREQR bit 1 (DSKBLK) and increments FLOPPY_DMA_OK!
    let isr_addr = emit_vblank_isr_at(&mut a, base, anim_col, |a| {
        a.move_w_abs_d(0x00DF_F01E, 0); // INTREQR
        a.w(0x0800); // BTST #1, D0 (DSKBLK)
        a.w(0x0001);
        a.w(0x670E); // BEQ.S +14
        a.addq_l_abs(1, smoke_addrs::FLOPPY_DMA_OK);
        a.move_w_imm_abs(0x0002, 0x00DF_F09C); // Ack DSKBLK
    });
    a.words[(isr_patch / 2) as usize] = (isr_addr >> 16) as u16;
    a.words[(isr_patch / 2 + 1) as usize] = (isr_addr & 0xFFFF) as u16;

    let mut sec2 = [0u8; 512];
    sec2[0..16].copy_from_slice(b"WASMULATOR-DF0!!");
    wrap_code_into_bootable_adf(&a.to_bytes(), Some(&sec2))
}

/// Builds a clean-room synthetic `.adf` bootable floppy for the given [`AmigaSmokeScenario`].
pub fn build_smoke_adf(scenario: AmigaSmokeScenario) -> Vec<u8> {
    match scenario {
        AmigaSmokeScenario::A500PalCopperBlitter => build_case1_copper_blitter_adf(),
        AmigaSmokeScenario::A500NtscDpfEhbHam6 => build_case2_dpf_ehb_ham6_adf(),
        AmigaSmokeScenario::A1200PalAgaHam868020 => build_case3_aga_ham8_68020_adf(),
        AmigaSmokeScenario::PaulaModulationCia => build_case4_paula_cia_adf(),
        AmigaSmokeScenario::AdfMultidriveCowHdf => build_case5_storage_cow_adf(),
    }
}

/// Builds a clean-room synthetic secondary `.adf` data disk (e.g. for `DF1:`–`DF3:` multi-drive testing).
pub fn build_data_adf(label: &str) -> Vec<u8> {
    let mut adf = vec![0u8; AMIGA_ADF_DD_BYTES];
    adf[0..4].copy_from_slice(b"DOS\0");
    let tag = label.as_bytes();
    let n = tag.len().min(32);
    adf[16..16 + n].copy_from_slice(&tag[..n]);
    let chk = compute_amiga_bootblock_checksum(&adf[0..1024]);
    adf[4..8].copy_from_slice(&chk.to_be_bytes());
    adf
}

/// Builds a clean-room synthetic Amiga RDB (`.hdf`) base image (`size_kb` KiB, default 256 KiB)
/// with authentic `"RDSK"` header at sector 0 so auto-detection and Gayle IDE tests work cleanly.
pub fn build_smoke_hdf(size_kb: usize) -> Vec<u8> {
    let bytes = (size_kb.max(64)) * 1024;
    let mut hdf = vec![0u8; bytes];
    // Minimal clean-room Rigid Disk Block (`RDSK`) identifier at byte 0
    hdf[0..4].copy_from_slice(b"RDSK");
    hdf[4..8].copy_from_slice(&64u32.to_be_bytes()); // Summed longs
    hdf[16..20].copy_from_slice(&512u32.to_be_bytes()); // Block bytes = 512
    hdf[1024..1040].copy_from_slice(b"AMIGA-HDF-BASE01");
    hdf
}
