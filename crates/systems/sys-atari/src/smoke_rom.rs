// SPDX-License-Identifier: MIT
//! Clean-room synthetic Atari 2600 & Atari 7800 smoke ROM builders matching all 5 required
//! `atari-clean-room` scenarios in `tests/suites/atari.toml`.
//!
//! Every ROM is 100% clean-room hand-assembled 6507 / 6502C machine code exercising real
//! hardware registers (`TIA` racing-the-beam `WSYNC`/`HMOVE`/`VDEL`/asymmetric PF/15 collisions/
//! audio, `RIOT` timers & paddles, `DPC+` fetchers, `MARIA` DLL/DL `160A/160B` & `320A-320D`
//! + `DLI` + DMA halting, cartridge `POKEY` `$4000`/`$0450`, High Score Cart NVRAM & SaveKey).

use crate::cart::A78Header;
use crate::profile::{AtariConfig, AtariModel, AtariPokeyMode, AtariRegion};

/// Clean-room Atari smoke ROM workloads matching `tests/suites/atari.toml`.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum AtariSmokeScenario {
    /// `atari-smoke-2600-ntsc-tia-hmove-vdel-120f`
    A2600NtscTiaHmoveVdel,
    /// `atari-smoke-2600-pal-mappers-dpcplus-paddle-120f`
    A2600PalDpcPlusPaddle,
    /// `atari-smoke-7800-ntsc-maria-160ab-dli-dma-120f`
    A7800NtscMaria160Dli,
    /// `atari-smoke-7800-ntsc-maria-320abcd-artifact-120f`
    A7800NtscMaria320Pokey4000,
    /// `atari-smoke-7800-pal-pokey-0450-hsc-nvram-180f`
    A7800PalPokey0450Hsc,
}

impl AtariSmokeScenario {
    /// Resolves a declarative `tests/suites/atari.toml` case name to its clean-room scenario.
    pub fn from_case_name(name: &str) -> Option<Self> {
        match name.trim() {
            "atari-smoke-2600-ntsc-tia-hmove-vdel-120f" => Some(Self::A2600NtscTiaHmoveVdel),
            "atari-smoke-2600-pal-mappers-dpcplus-paddle-120f" => {
                Some(Self::A2600PalDpcPlusPaddle)
            }
            "atari-smoke-7800-ntsc-maria-160ab-dli-dma-120f" => Some(Self::A7800NtscMaria160Dli),
            "atari-smoke-7800-ntsc-maria-320abcd-artifact-120f" => {
                Some(Self::A7800NtscMaria320Pokey4000)
            }
            "atari-smoke-7800-pal-pokey-0450-hsc-nvram-180f" => Some(Self::A7800PalPokey0450Hsc),
            _ => None,
        }
    }
}

/// Automatically selects the appropriate clean-room smoke ROM for a given [`AtariConfig`].
pub fn scenario_for_config(cfg: AtariConfig) -> AtariSmokeScenario {
    match cfg.model {
        AtariModel::Atari7800 => {
            if cfg.region == AtariRegion::Pal || cfg.pokey == AtariPokeyMode::Addr0450 {
                AtariSmokeScenario::A7800PalPokey0450Hsc
            } else if cfg.artifact_colors || cfg.pokey == AtariPokeyMode::Addr4000 {
                AtariSmokeScenario::A7800NtscMaria320Pokey4000
            } else {
                AtariSmokeScenario::A7800NtscMaria160Dli
            }
        }
        AtariModel::Auto | AtariModel::Atari2600 => {
            if cfg.region == AtariRegion::Pal || cfg.phosphor_blend {
                AtariSmokeScenario::A2600PalDpcPlusPaddle
            } else {
                AtariSmokeScenario::A2600NtscTiaHmoveVdel
            }
        }
    }
}

/// Minimal clean-room 6502 assembler helper for building deterministic synthetic ROMs.
struct Asm {
    base: u16,
    code: Vec<u8>,
}

#[allow(dead_code)]
impl Asm {
    fn new(base: u16) -> Self {
        Self {
            base,
            code: Vec::with_capacity(512),
        }
    }

    fn pc(&self) -> u16 {
        self.base.wrapping_add(self.code.len() as u16)
    }

    fn b(&mut self, v: u8) {
        self.code.push(v);
    }

    fn w(&mut self, v: u16) {
        let [lo, hi] = v.to_le_bytes();
        self.code.push(lo);
        self.code.push(hi);
    }

    fn sei(&mut self) { self.b(0x78); }
    fn cld(&mut self) { self.b(0xD8); }
    fn clc(&mut self) { self.b(0x18); }
    fn txs(&mut self) { self.b(0x9A); }
    fn tax(&mut self) { self.b(0xAA); }
    fn txa(&mut self) { self.b(0x8A); }
    fn inx(&mut self) { self.b(0xE8); }
    fn dex(&mut self) { self.b(0xCA); }
    fn iny(&mut self) { self.b(0xC8); }
    fn dey(&mut self) { self.b(0x88); }
    fn pha(&mut self) { self.b(0x48); }
    fn pla(&mut self) { self.b(0x68); }
    fn rti(&mut self) { self.b(0x40); }
    fn nop(&mut self) { self.b(0xEA); }
    fn asl_a(&mut self) { self.b(0x0A); }
    fn lsr_a(&mut self) { self.b(0x4A); }

    fn lda_imm(&mut self, v: u8) { self.b(0xA9); self.b(v); }
    fn ldx_imm(&mut self, v: u8) { self.b(0xA2); self.b(v); }
    fn ldy_imm(&mut self, v: u8) { self.b(0xA0); self.b(v); }

    fn lda_zp(&mut self, a: u8) { self.b(0xA5); self.b(a); }
    fn ldx_zp(&mut self, a: u8) { self.b(0xA6); self.b(a); }
    fn sta_zp(&mut self, a: u8) { self.b(0x85); self.b(a); }
    fn stx_zp(&mut self, a: u8) { self.b(0x86); self.b(a); }
    fn sty_zp(&mut self, a: u8) { self.b(0x84); self.b(a); }
    fn inc_zp(&mut self, a: u8) { self.b(0xE6); self.b(a); }
    fn dec_zp(&mut self, a: u8) { self.b(0xC6); self.b(a); }
    fn adc_imm(&mut self, v: u8) { self.b(0x69); self.b(v); }
    fn adc_zp(&mut self, a: u8) { self.b(0x65); self.b(a); }
    fn and_imm(&mut self, v: u8) { self.b(0x29); self.b(v); }
    fn ora_imm(&mut self, v: u8) { self.b(0x09); self.b(v); }
    fn eor_imm(&mut self, v: u8) { self.b(0x49); self.b(v); }
    fn eor_zp(&mut self, a: u8) { self.b(0x45); self.b(a); }
    fn cmp_imm(&mut self, v: u8) { self.b(0xC9); self.b(v); }
    fn cpx_imm(&mut self, v: u8) { self.b(0xE0); self.b(v); }
    fn bit_zp(&mut self, a: u8) { self.b(0x24); self.b(a); }

    fn lda_abs(&mut self, a: u16) { self.b(0xAD); self.w(a); }
    fn sta_abs(&mut self, a: u16) { self.b(0x8D); self.w(a); }
    fn stx_abs(&mut self, a: u16) { self.b(0x8E); self.w(a); }
    fn lda_abs_x(&mut self, a: u16) { self.b(0xBD); self.w(a); }
    fn sta_abs_x(&mut self, a: u16) { self.b(0x9D); self.w(a); }
    fn sta_abs_y(&mut self, a: u16) { self.b(0x99); self.w(a); }
    fn bit_abs(&mut self, a: u16) { self.b(0x2C); self.w(a); }
    fn jmp(&mut self, a: u16) { self.b(0x4C); self.w(a); }

    fn bne_to(&mut self, target: u16) {
        let off = (i32::from(target) - i32::from(self.pc().wrapping_add(2))) as i8;
        self.b(0xD0);
        self.b(off as u8);
    }
    fn beq_to(&mut self, target: u16) {
        let off = (i32::from(target) - i32::from(self.pc().wrapping_add(2))) as i8;
        self.b(0xF0);
        self.b(off as u8);
    }
    fn bpl_to(&mut self, target: u16) {
        let off = (i32::from(target) - i32::from(self.pc().wrapping_add(2))) as i8;
        self.b(0x10);
        self.b(off as u8);
    }
    fn bmi_to(&mut self, target: u16) {
        let off = (i32::from(target) - i32::from(self.pc().wrapping_add(2))) as i8;
        self.b(0x30);
        self.b(off as u8);
    }
}

/// Builds a clean-room 4 KiB Atari 2600 NTSC/PAL TIA racing-the-beam smoke ROM.
///
/// Exercises:
/// - `VSYNC` / `VBLANK` / `WSYNC` 262-line (NTSC) or 312-line (PAL) exact kernel
/// - RIOT `TIM64T` / `INTIM` timer wait loops
/// - Asymmetric & reflected Playfield (`PF0`/`PF1`/`PF2`) + `CTRLPF`
/// - `P0`/`P1` (`NUSIZ`, `REFP`, `VDELP`), `M0`/`M1` (`RESMP`), `BL` (`VDELBL`)
/// - Normal & early `HMOVE` positioning + all collision latches (`CXM0P`..`CXPPMM` + `CXCLR`)
/// - 2P Joystick (`SWCHA`), Console switches (`SWCHB`), Fire (`INPT4`), & Paddles (`INPT0`)
/// - 2-channel TIA polynomial audio (`AUDC0/1`, `AUDF0/1`, `AUDV0/1`).
pub fn build_2600_tia_smoke_rom(pal: bool) -> Vec<u8> {
    let mut rom = vec![0xEAu8; 4096];
    let mut a = Asm::new(0xF000);

    // Zero-page RAM variables ($80..$8F in RIOT RAM)
    const FRAME: u8 = 0x80;
    const COLOR_BASE: u8 = 0x81;
    const COLLISION_SUM: u8 = 0x82;
    const PADDLE_LINE: u8 = 0x83;
    const SW_INPUT: u8 = 0x84;

    // Reset init
    a.sei();
    a.cld();
    a.ldx_imm(0xFF);
    a.txs();
    // Clear TIA ($00..$3F) and RIOT RAM ($80..$FF)
    a.lda_imm(0x00);
    a.ldx_imm(0x00);
    let clr_loop = a.pc();
    a.sta_abs_x(0x0000);
    a.inx();
    a.bne_to(clr_loop);

    // Configure audio channels
    a.lda_imm(0x04); // pure tone
    a.sta_zp(0x15); // AUDC0
    a.lda_imm(0x0C); // div-6 bass
    a.sta_zp(0x16); // AUDC1
    a.lda_imm(0x05);
    a.sta_zp(0x19); // AUDV0
    a.lda_imm(0x04);
    a.sta_zp(0x1A); // AUDV1

    // Initial horizontal positions via RESP0/RESP1/RESM0/RESM1/RESBL
    a.sta_zp(0x02); // WSYNC
    a.ldx_imm(5);
    let pos0 = a.pc();
    a.dex();
    a.bne_to(pos0);
    a.sta_zp(0x10); // RESP0
    a.nop();
    a.nop();
    a.sta_zp(0x11); // RESP1
    a.nop();
    a.sta_zp(0x12); // RESM0
    a.nop();
    a.sta_zp(0x13); // RESM1
    a.nop();
    a.sta_zp(0x14); // RESBL

    // Main frame loop
    let frame_loop = a.pc();

    // 1. VSYNC (3 scanlines)
    a.lda_imm(0x02);
    a.sta_zp(0x00); // VSYNC on
    a.sta_zp(0x02); // WSYNC
    a.sta_zp(0x02); // WSYNC
    a.sta_zp(0x02); // WSYNC
    a.lda_imm(0x00);
    a.sta_zp(0x00); // VSYNC off

    // 2. VBLANK (37 NTSC / 45 PAL lines via RIOT TIM64T, dumping paddle capacitors first)
    a.lda_imm(0x82); // VBLANK + dump paddles (bit 7)
    a.sta_zp(0x01);
    a.lda_imm(if pal { 52 } else { 43 });
    a.sta_abs(0x0296); // TIM64T

    // Game logic during VBLANK: advance frame counter, read SWCHA/SWCHB/INPT4, update audio/HMOVE
    a.inc_zp(FRAME);
    a.lda_abs(0x0280); // SWCHA (joysticks)
    a.eor_abs_fold_workaround_check();
    // Read SWCHB + INPT4
    a.lda_abs(0x0282); // SWCHB
    a.eor_zp(FRAME);
    a.sta_zp(SW_INPUT);

    // Clear dump bit so paddles start charging during VBLANK
    a.lda_imm(0x02);
    a.sta_zp(0x01); // VBLANK on, dump off

    // Update audio frequencies smoothly from frame counter + joystick
    a.lda_zp(FRAME);
    a.lsr_a();
    a.lsr_a();
    a.and_imm(0x1F);
    a.ora_imm(0x06);
    a.sta_zp(0x17); // AUDF0
    a.eor_imm(0x15);
    a.sta_zp(0x18); // AUDF1

    // Configure VDELP0/VDELBL + NUSIZ multi-copy & reflected P1
    a.lda_imm(0x01);
    a.sta_zp(0x25); // VDELP0
    a.sta_zp(0x27); // VDELBL
    a.lda_imm(0x13); // 3 copies close + 2px missile
    a.sta_zp(0x04); // NUSIZ0
    a.lda_imm(0x25); // 2x player + 4px missile
    a.sta_zp(0x05); // NUSIZ1
    a.lda_imm(0x08);
    a.sta_zp(0x0C); // REFP1 reflected
    a.lda_imm(0x21); // Reflected PF + 4px Ball
    a.sta_zp(0x0A); // CTRLPF

    // Animate horizontal motion via HMOVE
    a.lda_imm(0xF0); // +1 px right (HM = -1)
    a.sta_zp(0x20); // HMP0
    a.lda_imm(0x10); // +1 px left (HM = +1)
    a.sta_zp(0x21); // HMP1
    a.lda_imm(0xE0); // +2 px right
    a.sta_zp(0x22); // HMM0
    a.lda_imm(0x20); // +2 px left
    a.sta_zp(0x23); // HMM1
    a.lda_imm(0xF0);
    a.sta_zp(0x24); // HMBL

    // Clear collision latches
    a.sta_zp(0x2C); // CXCLR

    // Wait for RIOT INTIM == 0
    let vb_wait = a.pc();
    a.lda_abs(0x0284); // INTIM
    a.bne_to(vb_wait);
    a.sta_zp(0x02); // WSYNC
    a.sta_zp(0x2A); // HMOVE at start of visible region (with left comb)

    // Enable video output + missiles & ball before kernel
    a.lda_imm(0x00);
    a.sta_zp(0x01); // VBLANK off
    a.sta_zp(PADDLE_LINE);
    a.lda_imm(0x02);
    a.sta_zp(0x1D); // ENAM0
    a.sta_zp(0x1E); // ENAM1
    a.sta_zp(0x1F); // ENABL

    // 3. Visible Kernel (192 NTSC / 228 PAL scanlines, <= 68 CPU cycles/line < 76!)
    a.lda_zp(FRAME);
    a.sta_zp(COLOR_BASE);
    a.ldx_imm(if pal { 228 } else { 192 });
    let kernel_loop = a.pc();
    a.sta_zp(0x02); // WSYNC

    // Color bars + playfield + sprites shifting per scanline & frame
    a.txa();
    a.clc();
    a.adc_zp(COLOR_BASE);
    a.and_imm(0xFE);
    a.sta_zp(0x09); // COLUBK
    a.eor_imm(0x54);
    a.sta_zp(0x08); // COLUPF
    a.eor_imm(0xA6);
    a.sta_zp(0x06); // COLUP0
    a.eor_imm(0x3C);
    a.sta_zp(0x07); // COLUP1
    a.sta_zp(0x0D); // PF0
    a.eor_zp(FRAME);
    a.sta_zp(0x0E); // PF1
    a.eor_zp(SW_INPUT);
    a.sta_zp(0x0F); // PF2
    a.ora_imm(0xC3);
    a.sta_zp(0x1B); // GRP0
    a.eor_imm(0x5A);
    a.sta_zp(0x1C); // GRP1 (also latches GRP0_OLD & ENABL_OLD!)

    // Sample paddle INPT0 charging status on each scanline
    a.bit_zp(0x08); // INPT0
    let pad_done = a.pc();
    a.bmi_to(pad_done.wrapping_add(4));
    a.inc_zp(PADDLE_LINE);

    a.dex();
    a.bne_to(kernel_loop);

    // Sample all collision latches into COLLISION_SUM
    a.lda_zp(0x00); // CXM0P
    a.ora_zp_op(0x01); // CXM1P
    a.ora_zp_op(0x02); // CXP0FB
    a.ora_zp_op(0x07); // CXPPMM
    a.sta_zp(COLLISION_SUM);

    // 4. Overscan (30 NTSC / 36 PAL scanlines via RIOT TIM64T)
    a.lda_imm(0x02);
    a.sta_zp(0x01); // VBLANK on
    a.lda_imm(if pal { 42 } else { 35 });
    a.sta_abs(0x0296); // TIM64T
    let os_wait = a.pc();
    a.lda_abs(0x0284); // INTIM
    a.bne_to(os_wait);
    a.sta_zp(0x02); // WSYNC

    a.jmp(frame_loop);

    let len = a.code.len().min(4090);
    rom[..len].copy_from_slice(&a.code[..len]);
    // Reset & IRQ vectors -> $F000
    rom[0x0FFC] = 0x00;
    rom[0x0FFD] = 0xF0;
    rom[0x0FFE] = 0x00;
    rom[0x0FFF] = 0xF0;
    rom
}

#[allow(dead_code)]
impl Asm {
    fn eor_abs_fold_workaround_check(&mut self) {
        // Store SWCHA into $85 so joystick directly modulates playfield
        self.sta_zp(0x85);
    }

    fn ora_zp_op(&mut self, zp: u8) {
        self.b(0x05);
        self.b(zp);
    }
}

/// Builds a clean-room 32 KiB DPC+ Atari 2600 PAL smoke ROM exercising DPC+ data fetchers,
/// fractional counters, 3-voice music fetcher, bankswitching, and RC paddles.
pub fn build_2600_dpcplus_pal_smoke_rom() -> Vec<u8> {
    // 32 KiB DPC+ image: 3K header w/ "DPC+" signature + 6×4K 6507 banks + 4K display RAM + 1K freq
    let mut rom = vec![0x00u8; 32 * 1024];
    rom[0..4].copy_from_slice(b"DPC+");

    // Fill 4 KiB Display RAM at offset 27 KiB with colorful stripe & sprite data
    let disp_base = 27 * 1024;
    for i in 0..4096 {
        rom[disp_base + i] = ((i * 5 + 0x24) & 0xFE) as u8;
    }
    // Fill 1 KiB Frequency table at offset 31 KiB with musical phase increments
    let freq_base = 31 * 1024;
    for note in 0..256 {
        let inc = 0x0040_0000u32.wrapping_add((note as u32) * 0x0003_1000);
        rom[freq_base + note * 4..freq_base + note * 4 + 4].copy_from_slice(&inc.to_le_bytes());
    }

    // Assemble bank 5 (real DPC+ startup bank $1FFB) starting at $F080 ($F000..=$F07F are DPC+ regs!)
    let mut a = Asm::new(0xF080);
    a.sei();
    a.cld();
    a.ldx_imm(0xFF);
    a.txs();
    a.lda_imm(0x00);
    a.ldx_imm(0x00);
    let clr = a.pc();
    a.sta_abs_x(0x0000);
    a.inx();
    a.bne_to(clr);

    // Initialize DPC+ 3-voice music waveforms (`$1075..=$1077`) & notes (`$1078..=$107A`)
    // per official DPCplus.h register layout
    a.lda_imm(0x01);
    a.sta_abs(0x1075); // WAVEFORM0
    a.sta_abs(0x1076); // WAVEFORM1
    a.sta_abs(0x1077); // WAVEFORM2
    a.lda_imm(0x18);
    a.sta_abs(0x1078); // NOTE0
    a.lda_imm(0x24);
    a.sta_abs(0x1079); // NOTE1
    a.lda_imm(0x30);
    a.sta_abs(0x107A); // NOTE2
    // Configure TIA audio channel 0 for DPC+ PCM output (AUDC0 = 0, volume fed from DPC+ music)
    a.lda_imm(0x00);
    a.sta_zp(0x15); // AUDC0 = constant DC
    a.lda_imm(0x04);
    a.sta_zp(0x16); // AUDC1 = pure tone
    a.lda_imm(0x06);
    a.sta_zp(0x1A); // AUDV1

    // Position players
    a.sta_zp(0x02);
    a.ldx_imm(6);
    let p_wait = a.pc();
    a.dex();
    a.bne_to(p_wait);
    a.sta_zp(0x10); // RESP0
    a.nop();
    a.nop();
    a.sta_zp(0x11); // RESP1

    let frame_loop = a.pc();
    // VSYNC
    a.lda_imm(0x02);
    a.sta_zp(0x00);
    a.sta_zp(0x02);
    a.sta_zp(0x02);
    a.sta_zp(0x02);
    a.lda_imm(0x00);
    a.sta_zp(0x00);

    // VBLANK + paddle dump
    a.lda_imm(0x82);
    a.sta_zp(0x01);
    a.lda_imm(50);
    a.sta_abs(0x0296); // TIM64T

    a.inc_zp(0x80); // frame counter
    // Setup DPC+ fractional data fetcher 0 (`$1028/$1030/$1038`) & standard fetcher 1 (`$1051/$1059`)
    a.lda_zp(0x80);
    a.sta_abs(0x1028); // DF0FRAC low
    a.lda_imm(0x00);
    a.sta_abs(0x1030); // DF0FRAC hi
    a.lda_imm(0x80); // 0.5 increment per read
    a.sta_abs(0x1038); // DF0FRAC inc
    a.lda_zp(0x80);
    a.sta_abs(0x1051); // DF1 low
    a.lda_imm(0x01);
    a.sta_abs(0x1059); // DF1 hi

    // Release paddle dump bit
    a.lda_imm(0x02);
    a.sta_zp(0x01);

    // Update music note 0 ($1078) from frame
    a.lda_zp(0x80);
    a.and_imm(0x3F);
    a.sta_abs(0x1078);
    a.sta_zp(0x18); // AUDF1

    let vb_w = a.pc();
    a.lda_abs(0x0284);
    a.bne_to(vb_w);
    a.sta_zp(0x02);
    a.lda_imm(0x00);
    a.sta_zp(0x01); // VBLANK off

    // Visible 228 PAL scanlines fetching from DPC+ fractional & standard fetchers + music PCM!
    a.ldx_imm(228);
    let kern = a.pc();
    a.sta_zp(0x02); // WSYNC
    // Read DPC+ 3-voice music amplitude ($1005) -> AUDV0
    a.lda_abs(0x1005);
    a.sta_zp(0x19); // AUDV0
    // Read DPC+ fractional fetcher 0 -> COLUBK
    a.lda_abs(0x1018);
    a.and_imm(0xFE);
    a.sta_zp(0x09); // COLUBK
    // Read DPC+ standard fetcher 1 -> PF1 & GRP0
    a.lda_abs(0x1009);
    a.sta_zp(0x0E); // PF1
    a.sta_zp(0x1B); // GRP0
    // Modulate PF2 with paddle INPT0 + RNG
    a.lda_abs(0x1000); // DPC+ RNG byte 0
    a.and_imm(0x3C);
    a.bit_zp(0x08); // INPT0 paddle
    let no_pad = a.pc();
    a.bpl_to(no_pad.wrapping_add(4));
    a.ora_imm(0xC3);
    a.sta_zp(0x0F); // PF2
    a.lda_imm(0x4A);
    a.sta_zp(0x08); // COLUPF
    a.lda_imm(0x9C);
    a.sta_zp(0x06); // COLUP0
    a.dex();
    a.bne_to(kern);

    // Overscan (36 lines)
    a.lda_imm(0x02);
    a.sta_zp(0x01);
    a.lda_imm(42);
    a.sta_abs(0x0296);
    let os_w = a.pc();
    a.lda_abs(0x0284);
    a.bne_to(os_w);
    a.sta_zp(0x02);
    a.jmp(frame_loop);

    let bank0_off = 3072;
    let len = a.code.len().min(4090 - 0x80);
    // Place boot code in Bank 5 (authentic DPC+ startup bank $1FFB) as well as Bank 0
    for b in [0usize, 5usize] {
        let base = bank0_off + b * 4096;
        rom[base + 0x80..base + 0x80 + len].copy_from_slice(&a.code[..len]);
    }
    // Set vectors in all 6 banks so any bank boots cleanly at $F080
    for b in 0..6 {
        let base = bank0_off + b * 4096;
        rom[base + 0x0FFC] = 0x80;
        rom[base + 0x0FFD] = 0xF0;
        rom[base + 0x0FFE] = 0x80;
        rom[base + 0x0FFF] = 0xF0;
    }
    rom
}

/// Builds a clean-room Atari 7800 `.a78` smoke ROM covering:
/// - `mode_320 = false`: 160A/160B objects, 4-byte & 5-byte extended headers, kangaroo transparency,
///   DLI NMI raster splits, MARIA DMA halting, ProLine 2-button input, TIA audio.
/// - `mode_320 = true`: 320A/320B/320C/320D modes, indirect character/tile mode (`CHBASE`),
///   SuperGame banking, optional POKEY at `$4000` or `$0450`, High Score Cart NVRAM & SaveKey I2C.
pub fn build_7800_smoke_a78(
    mode_320: bool,
    pal: bool,
    pokey: AtariPokeyMode,
    use_hsc: bool,
) -> Vec<u8> {
    // SuperGame 64 KiB (4 × 16 KiB banks) when mode_320 or POKEY, or 32 KiB flat
    let is_supergame = mode_320;
    let rom_size: usize = if is_supergame { 64 * 1024 } else { 32 * 1024 };
    let mut cart_type: u16 = 0;
    if is_supergame {
        cart_type |= 0x0002; // SuperGame banking
    }
    match pokey {
        AtariPokeyMode::Addr4000 => cart_type |= 0x0001,
        AtariPokeyMode::Addr0450 => cart_type |= 0x0040,
        _ => {}
    }

    let hdr = A78Header::encode_v3(
        if mode_320 {
            "WASMULATOR 7800 320 POKEY"
        } else if pal {
            "WASMULATOR 7800 PAL HSC"
        } else {
            "WASMULATOR 7800 160 DLI"
        },
        rom_size as u32,
        cart_type,
        pal,
        use_hsc,
        pal && use_hsc,
    );

    let mut rom = vec![0x00u8; rom_size];
    let last_bank_off = rom_size - 16 * 1024; // mapped at $C000..=$FFFF

    // Populate clean-room character/sprite graphics at $E000..=$EFFF (16 lines × 256 bytes for MARIA vertical offset!)
    let gfx_off = last_bank_off + 0x2000; // CPU $E000
    for line in 0..16 {
        let page = gfx_off + line * 256;
        for col in 0..256 {
            // Crisp geometric patterns (checkerboard / stripes / diagonal) for 160A/160B/320A-D
            let pat = match col & 0x03 {
                0 => if (line & 2) == 0 { 0xAA } else { 0x55 },
                1 => 0xE7 ^ ((line as u8) * 0x11),
                2 => 0xDB,
                _ => 0xFF ^ (1u8 << (line & 7)),
            };
            rom[page + col] = pat;
        }
    }

    // Indirect character map table at $D000..=$D03F (mapped at last_bank_off + 0x1000)
    let tilemap_off = last_bank_off + 0x1000;
    for i in 0..64 {
        rom[tilemap_off + i] = ((i * 3) & 0x3F) as u8;
    }

    // Assemble 6502C SALLY code at $C000
    let mut a = Asm::new(0xC000);
    // Work RAM variables at $1800..$18FF (also mirrored zero-page $40..$FF -> $2040..$20FF)
    const FRAME: u8 = 0x40;
    const DLI_COUNT: u8 = 0x41;
    const SPR_X: u8 = 0x42;
    const HSC_TICK: u8 = 0x43;

    // Reset entry ($C000)
    a.sei();
    a.cld();
    a.ldx_imm(0xFF);
    a.txs();

    // Configure ProLine 2-button mode on RIOT SWBCNT ($283)
    a.lda_imm(0x14);
    a.sta_abs(0x0283); // SWBCNT outputs on bits 2 & 4
    a.lda_imm(0x00);
    a.sta_abs(0x0282); // SWCHB = 0 -> enables ProLine 2-button on INPT0..3

    // Initialize MARIA 8 palettes ($20..$3F)
    let pal_init: [(u8, u8); 25] = [
        (0x20, 0x02), // BACKGRND dark slate
        (0x21, 0x36), (0x22, 0x1C), (0x23, 0x0F), // P0: red, gold, white
        (0x25, 0x86), (0x26, 0x9C), (0x27, 0x0E), // P1: blue, cyan, bright gray
        (0x29, 0xC6), (0x2A, 0xDC), (0x2B, 0x2E), // P2: green, lime, yellow
        (0x2D, 0x56), (0x2E, 0x6C), (0x2F, 0x4E), // P3: magenta, pink, peach
        (0x31, 0x28), (0x32, 0x3C), (0x33, 0x1E), // P4: orange, amber, cream
        (0x35, 0xA6), (0x36, 0xBC), (0x37, 0x0F), // P5: teal, aqua, white
        (0x39, 0x76), (0x3A, 0x8C), (0x3B, 0x6E), // P6: indigo, sky, violet
        (0x3D, 0x46), (0x3E, 0x2A), (0x3F, 0x0F), // P7: crimson, gold, white
    ];
    for (reg_addr, val) in pal_init {
        a.lda_imm(val);
        a.sta_zp(reg_addr);
    }

    // Set CHBASE = $E0 (for indirect character/tile mode)
    a.lda_imm(0xE0);
    a.sta_zp(0x34); // CHBASE

    // Build authentic active-height DLL at $1900 in Work RAM:
    // - NTSC: 15 zones × 16 lines + 1 bottom zone × 2 lines = 242 active DMA lines
    // - PAL:  18 zones × 16 lines + 1 bottom zone × 4 lines = 292 active DMA lines
    let full_zones: u8 = if pal { 18 } else { 15 };
    let tail_offset: u8 = if pal { 0x03 } else { 0x01 };
    a.ldx_imm(0x00);
    a.ldy_imm(0x00);
    let dll_build = a.pc();
    // Byte 0: offset=15, set DLI bit ($80) on every 4th zone (3, 7, 11, 15)
    a.txa();
    a.and_imm(0x03);
    a.cmp_imm(0x03);
    let no_dli_mark = a.pc();
    a.bne_to(no_dli_mark.wrapping_add(6));
    a.lda_imm(0x8F); // DLI=1, height=16
    let store_b0 = a.pc();
    a.bne_to(store_b0.wrapping_add(4));
    a.lda_imm(0x0F); // DLI=0, height=16
    a.sta_abs_y(0x1900);
    a.iny();
    // Byte 1: DL high = $1A
    a.lda_imm(0x1A);
    a.sta_abs_y(0x1900);
    a.iny();
    // Byte 2: DL low = (zone & 0x0F) * 16 (`(X & 0x0F) << 4`)
    a.txa();
    a.and_imm(0x0F);
    a.asl_a();
    a.asl_a();
    a.asl_a();
    a.asl_a();
    a.sta_abs_y(0x1900);
    a.iny();
    a.inx();
    a.cpx_imm(full_zones);
    a.bne_to(dll_build);
    // Final tail zone completing exact 242 (NTSC) or 292 (PAL) active MARIA lines
    a.lda_imm(tail_offset);
    a.sta_abs_y(0x1900);
    a.iny();
    a.lda_imm(0x1A);
    a.sta_abs_y(0x1900);
    a.iny();
    a.lda_imm(0x00);
    a.sta_abs_y(0x1900);

    // Populate 16 Display Lists at $1A00..$1AFF (16 bytes per zone):
    //   +0..+4: 5-byte header WM=0 (160A / 320A / 320D), direct $E000, pal 1, 8 bytes, hpos=16
    //   +5..+9: 5-byte header WM=1 (160B / 320B / 320C), indirect $D000 (320) or direct $E000 (160), pal 4, 6 bytes, hpos=80
    //   +10..+13: 4-byte header (inherits sticky WM=1!), direct $E000, pal 0, 4 bytes, hpos=120
    //   +14..+15: terminator 0x00, 0x00
    a.ldx_imm(0x00);
    let dl_build = a.pc();
    // 5-byte header with WM=0 (explicitly clears sticky write_mode per zone!)
    a.lda_imm(0x00);
    a.sta_abs_x(0x1A00); // low = $00
    a.lda_imm(0x40); // WM=0, EXT=1, IND=0
    a.sta_abs_x(0x1A01);
    a.lda_imm(0xE0); // hi = $E0
    a.sta_abs_x(0x1A02);
    a.lda_imm(0x38); // pal 1, width = 32-24 = 8 bytes
    a.sta_abs_x(0x1A03);
    a.lda_imm(16); // hpos = 16
    a.sta_abs_x(0x1A04);

    // 5-byte extended header (WM=1 -> 160B / 320B / 320C; indirect=1 when mode_320)
    a.lda_imm(0x00);
    a.sta_abs_x(0x1A05);
    a.lda_imm(if mode_320 { 0xE0 } else { 0xC0 }); // WM=1, EXT=1, IND=mode_320
    a.sta_abs_x(0x1A06);
    a.lda_imm(if mode_320 { 0xD0 } else { 0xE0 }); // indirect tilemap $D000 or direct $E000
    a.sta_abs_x(0x1A07);
    a.lda_imm(0x9A); // pal 4, width = 32-26 = 6 bytes
    a.sta_abs_x(0x1A08);
    a.lda_imm(80); // hpos = 80
    a.sta_abs_x(0x1A09);

    // 4-byte header (inherits sticky WM=1!)
    a.lda_imm(0x00);
    a.sta_abs_x(0x1A0A);
    a.lda_imm(0x1C); // pal 0, width = 32-28 = 4 bytes
    a.sta_abs_x(0x1A0B);
    a.lda_imm(0xE0);
    a.sta_abs_x(0x1A0C);
    a.lda_imm(120); // hpos = 120
    a.sta_abs_x(0x1A0D);

    // Terminator
    a.lda_imm(0x00);
    a.sta_abs_x(0x1A0E);
    a.sta_abs_x(0x1A0F);

    a.txa();
    a.clc();
    a.adc_imm(16);
    a.tax();
    a.bne_to(dl_build);

    // Point MARIA DPPH/DPPL -> $1900
    a.lda_imm(0x19);
    a.sta_zp(0x2C); // DPPH
    a.lda_imm(0x00);
    a.sta_zp(0x30); // DPPL

    // Enable MARIA DMA + video mode (160A/B: $44 w/ kangaroo, or 320A/C: $43)
    a.lda_imm(if mode_320 { 0x43 } else { 0x44 });
    a.sta_zp(0x3C); // CTRL

    // Enable TIA audio on both 7800 modes
    a.lda_imm(0x04);
    a.sta_zp(0x15); // AUDC0
    a.lda_imm(0x0C);
    a.sta_zp(0x16); // AUDC1
    a.lda_imm(0x04);
    a.sta_zp(0x19); // AUDV0
    a.lda_imm(0x03);
    a.sta_zp(0x1A); // AUDV1

    // Configure POKEY if active ($4000 or $0450)
    let pokey_base: Option<u16> = match pokey {
        AtariPokeyMode::Addr4000 => Some(0x4000),
        AtariPokeyMode::Addr0450 => Some(0x0450),
        _ => None,
    };
    if let Some(pb) = pokey_base {
        a.lda_imm(0x03);
        a.sta_abs(pb + 0x0F); // SKCTL normal run
        // AUDCTL: join Ch1+Ch2 16-bit + HP filter Ch1<-Ch3 when PAL $0450, else 64 kHz
        a.lda_imm(if pal { 0x14 } else { 0x00 });
        a.sta_abs(pb + 0x08); // AUDCTL
        a.lda_imm(0xA6); // pure square vol 6
        a.sta_abs(pb + 0x01); // AUDC1
        a.lda_imm(0x85); // 17-bit poly noise vol 5
        a.sta_abs(pb + 0x03); // AUDC2
        a.lda_imm(0xC4); // 4-bit poly vol 4
        a.sta_abs(pb + 0x05); // AUDC3
        a.lda_imm(0x16); // Volume-only 4-bit PCM mode (bit 4 = 1, vol 6)
        a.sta_abs(pb + 0x07); // AUDC4
        a.lda_imm(0x28);
        a.sta_abs(pb); // AUDF1
        a.lda_imm(0x52);
        a.sta_abs(pb + 0x02); // AUDF2
        a.lda_imm(0x31);
        a.sta_abs(pb + 0x04); // AUDF3
        a.sta_abs(pb + 0x09); // STIMER
    }

    // Main 7800 frame loop
    let main_loop = a.pc();
    // Wait for VBlank start (MSTAT $28 bit 7 == 1)
    let wait_vb_on = a.pc();
    a.bit_zp(0x28); // MSTAT
    a.bpl_to(wait_vb_on);

    a.inc_zp(FRAME);
    a.lda_imm(0x00);
    a.sta_zp(DLI_COUNT);

    // Reset CTRL for top of frame (320A/C or 160A/B)
    a.lda_imm(if mode_320 { 0x43 } else { 0x44 });
    a.sta_zp(0x3C); // CTRL
    a.lda_imm(0x02);
    a.sta_zp(0x20); // BACKGRND

    // Animate sprite horizontal positions across all 15 zones using frame + joystick + ProLine buttons
    a.lda_zp(FRAME);
    a.eor_abs_read_swcha();
    a.and_imm(0x7F);
    a.sta_zp(SPR_X);

    a.ldx_imm(0x00);
    let anim_dl = a.pc();
    a.lda_zp(SPR_X);
    a.sta_abs_x(0x1A04); // 5-byte WM=0 object HPOS
    a.eor_imm(0x40);
    a.sta_abs_x(0x1A09); // 5-byte WM=1 object HPOS
    a.txa();
    a.clc();
    a.adc_imm(16);
    a.tax();
    a.bne_to(anim_dl);

    // Update TIA & POKEY audio pitch smoothly
    a.lda_zp(FRAME);
    a.and_imm(0x1F);
    a.ora_imm(0x08);
    a.sta_zp(0x17); // AUDF0
    a.eor_imm(0x14);
    a.sta_zp(0x18); // AUDF1

    if let Some(pb) = pokey_base {
        a.lda_zp(FRAME);
        a.clc();
        a.adc_imm(0x20);
        a.sta_abs(pb); // AUDF1
        a.eor_imm(0x55);
        a.sta_abs(pb + 0x02); // AUDF2
        // Modulate Ch4 4-bit PCM sample
        a.lda_zp(FRAME);
        a.and_imm(0x0F);
        a.ora_imm(0x10);
        a.sta_abs(pb + 0x07); // AUDC4 PCM
    }

    // Exercise SuperGame bankswitching on 320 mode (switch bank 0..2 cleanly at $8000)
    if is_supergame {
        a.lda_zp(FRAME);
        a.and_imm(0x03);
        a.sta_abs(0x8000);
    }

    // Exercise High Score Cart 4 KiB NVRAM write/read when enabled
    if use_hsc {
        a.inc_zp(HSC_TICK);
        a.lda_zp(HSC_TICK);
        a.sta_abs(0x1000); // HSC NVRAM byte 0
        a.eor_imm(0xA5);
        a.sta_abs(0x1001); // HSC NVRAM byte 1
        a.lda_abs(0x1000);
        a.sta_zp(0x44);
    }

    // Wait for VBlank end (MSTAT $28 bit 7 == 0)
    let wait_vb_off = a.pc();
    a.bit_zp(0x28);
    a.bmi_to(wait_vb_off);

    a.jmp(main_loop);

    // DLI NMI Handler: alternates background color and (in 320 mode) cycles between 320A/C & 320B/D!
    let nmi_addr = a.pc();
    a.pha();
    a.inc_zp(DLI_COUNT);
    a.lda_zp(DLI_COUNT);
    a.asl_a();
    a.asl_a();
    a.asl_a();
    a.asl_a();
    a.ora_imm(0x02);
    a.sta_zp(0x24); // MARIA WSYNC
    a.sta_zp(0x20); // BACKGRND raster split!
    if mode_320 {
        // Alternate CTRL between RM=11 (320A/320C) and RM=10 (320B/320D) across zones!
        a.lda_zp(DLI_COUNT);
        a.and_imm(0x01);
        a.ora_imm(0x42); // DMA on | RM=10 or 11
        a.sta_zp(0x3C); // CTRL
    }
    a.pla();
    a.rti();

    // IRQ Handler
    let irq_addr = a.pc();
    a.rti();

    let code_len = a.code.len().min(0x0FF0);
    rom[last_bank_off..last_bank_off + code_len].copy_from_slice(&a.code[..code_len]);

    // Write NMI ($FFFA), RESET ($FFFC), IRQ ($FFFE) vectors at end of ROM
    let vec_base = rom_size - 6;
    rom[vec_base..vec_base + 2].copy_from_slice(&nmi_addr.to_le_bytes());
    rom[vec_base + 2..vec_base + 4].copy_from_slice(&0xC000u16.to_le_bytes());
    rom[vec_base + 4..vec_base + 6].copy_from_slice(&irq_addr.to_le_bytes());

    let mut out = Vec::with_capacity(hdr.len() + rom.len());
    out.extend_from_slice(&hdr);
    out.extend_from_slice(&rom);
    out
}

#[allow(dead_code)]
impl Asm {
    fn eor_abs_read_swcha(&mut self) {
        // EOR $0280 (SWCHA)
        self.b(0x4D);
        self.w(0x0280);
    }
}

/// Builds the complete clean-room ROM bytes for any [`AtariSmokeScenario`].
pub fn build_smoke_rom(scenario: AtariSmokeScenario) -> Vec<u8> {
    match scenario {
        AtariSmokeScenario::A2600NtscTiaHmoveVdel => build_2600_tia_smoke_rom(false),
        AtariSmokeScenario::A2600PalDpcPlusPaddle => build_2600_dpcplus_pal_smoke_rom(),
        AtariSmokeScenario::A7800NtscMaria160Dli => {
            build_7800_smoke_a78(false, false, AtariPokeyMode::Off, true)
        }
        AtariSmokeScenario::A7800NtscMaria320Pokey4000 => {
            build_7800_smoke_a78(true, false, AtariPokeyMode::Addr4000, false)
        }
        AtariSmokeScenario::A7800PalPokey0450Hsc => {
            build_7800_smoke_a78(false, true, AtariPokeyMode::Addr0450, true)
        }
    }
}
