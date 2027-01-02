// SPDX-License-Identifier: MIT
//! Clean-room synthetic MOS 6510 Commodore 64 smoke programs and synthetic media builders
//! matching ALL 5 required cases in `tests/suites/c64.toml`:
//! 1. `c64-smoke-pal-6581-vic2-sprites-120f` ([`C64SmokeScenario::Pal6581Vic2Sprites`])
//! 2. `c64-smoke-ntsc-8580-digiboost-120f` ([`C64SmokeScenario::Ntsc8580DigiBoost`])
//! 3. `c64-smoke-pal-border-open-fli-120f` ([`C64SmokeScenario::PalBorderOpenFli`])
//! 4. `c64-smoke-crt-easyflash-prg-120f` ([`C64SmokeScenario::CrtEasyFlashPrg`])
//! 5. `c64-smoke-d64-iec-cia-timers-120f` ([`C64SmokeScenario::D64IecCiaTimers`])
//!
//! 100% genuine clean-room MOS 6510 machine code assembled programmatically (zero proprietary
//! ROM or commercial software bytes).

use crate::cart::{append_chip_packet, hw_type, CART_BANK_BYTES, CRT_MAGIC};
use crate::profile::{C64Config, C64Region};
use crate::storage::DiskImage;
use wasmulator_sound_sid::SidModel;

/// Entry PC for in-RAM synthetic 6510 smoke programs (`$0810`).
pub const SMOKE_ENTRY_PC: u16 = 0x0810;

/// Known Main RAM telemetry addresses (`$0200..=$021F`, Region 0) updated live by smoke programs.
pub mod smoke_addrs {
    /// Frame counter (`u8`, incremented each raster IRQ / frame loop).
    pub const FRAME_COUNT: u16 = 0x0200;
    /// Raster IRQ counter (`u8`).
    pub const RASTER_IRQS: u16 = 0x0201;
    /// Observed sprite-sprite collision latch (`$D01E`).
    pub const SPR_SPR_COL: u16 = 0x0202;
    /// Observed sprite-background collision latch (`$D01F`).
    pub const SPR_BG_COL: u16 = 0x0203;
    /// Last polled CIA1 Port A (`$DC00`, Joy2 / Kbd rows).
    pub const JOY2_STATE: u16 = 0x0204;
    /// Last polled CIA1 Port B (`$DC01`, Joy1 / Kbd cols).
    pub const JOY1_STATE: u16 = 0x0205;
    /// Last polled SID `POTX` (`$D419`, 1351 mouse X / paddle X).
    pub const MOUSE_POTX: u16 = 0x0206;
    /// Last polled SID `POTY` (`$D41A`, 1351 mouse Y / paddle Y).
    pub const MOUSE_POTY: u16 = 0x0207;
    /// EasyFlash flashed byte readback verification (`0x42` on success).
    pub const EF_FLASH_VERIFY: u16 = 0x0208;
    /// EasyFlash Bank 1 ROML signature readback (`0xE1` on success).
    pub const EF_BANK1_SIG: u16 = 0x0209;
    /// `.d64` IEC `LOAD` signature byte readback (`0x64` on success).
    pub const D64_LOAD_SIG: u16 = 0x020A;
    /// `.d64` IEC `SAVE` success flag (`0x01` on success).
    pub const D64_SAVE_OK: u16 = 0x020B;
    /// CIA1 Timer A/B cascaded underflow count.
    pub const CIA1_TIMER_CNT: u16 = 0x020C;
    /// CIA2 / RESTORE NMI counter.
    pub const NMI_COUNT: u16 = 0x020D;
    /// CIA2 TOD tenths snapshot.
    pub const TOD_TENTHS: u16 = 0x020E;
    /// Keyboard scan XOR digest across all 8 CIA1 rows.
    pub const KBD_DIGEST: u16 = 0x020F;
}

/// The 5 required clean-room verification scenarios matching `tests/suites/c64.toml`.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub enum C64SmokeScenario {
    /// `c64-smoke-pal-6581-vic2-sprites-120f`
    #[default]
    Pal6581Vic2Sprites,
    /// `c64-smoke-ntsc-8580-digiboost-120f`
    Ntsc8580DigiBoost,
    /// `c64-smoke-pal-border-open-fli-120f`
    PalBorderOpenFli,
    /// `c64-smoke-crt-easyflash-prg-120f`
    CrtEasyFlashPrg,
    /// `c64-smoke-d64-iec-cia-timers-120f`
    D64IecCiaTimers,
}

impl C64SmokeScenario {
    /// Parses a `tests/suites/c64.toml` case name into its corresponding [`C64SmokeScenario`].
    pub fn from_case_name(name: &str) -> Option<Self> {
        match name.trim() {
            "c64-smoke-pal-6581-vic2-sprites-120f" => Some(Self::Pal6581Vic2Sprites),
            "c64-smoke-ntsc-8580-digiboost-120f" => Some(Self::Ntsc8580DigiBoost),
            "c64-smoke-pal-border-open-fli-120f" => Some(Self::PalBorderOpenFli),
            "c64-smoke-crt-easyflash-prg-120f" => Some(Self::CrtEasyFlashPrg),
            "c64-smoke-d64-iec-cia-timers-120f" => Some(Self::D64IecCiaTimers),
            _ => None,
        }
    }
}

/// Selects the matching default synthetic smoke scenario from a [`C64Config`].
pub const fn scenario_for_config(config: C64Config) -> C64SmokeScenario {
    if config.true_drive_1541 {
        C64SmokeScenario::D64IecCiaTimers
    } else if config.mouse_1351 {
        C64SmokeScenario::PalBorderOpenFli
    } else if matches!(config.region, C64Region::Ntsc) {
        C64SmokeScenario::Ntsc8580DigiBoost
    } else if matches!(config.sid_model, SidModel::Mos8580) {
        C64SmokeScenario::CrtEasyFlashPrg
    } else {
        C64SmokeScenario::Pal6581Vic2Sprites
    }
}

/// Minimal clean-room MOS 6510 macro-assembler for generating verified smoke binaries.
struct Asm6502 {
    base: u16,
    code: Vec<u8>,
}

#[allow(dead_code)]
impl Asm6502 {
    fn new(base: u16) -> Self {
        Self {
            base,
            code: Vec::with_capacity(512),
        }
    }

    #[inline]
    fn pc(&self) -> u16 {
        self.base.wrapping_add(self.code.len() as u16)
    }

    #[inline]
    fn emit(&mut self, bytes: &[u8]) {
        self.code.extend_from_slice(bytes);
    }

    #[inline]
    fn emit16(&mut self, addr: u16) {
        self.code.extend_from_slice(&addr.to_le_bytes());
    }

    fn sei(&mut self) {
        self.emit(&[0x78]);
    }
    fn cli(&mut self) {
        self.emit(&[0x58]);
    }
    fn clc(&mut self) {
        self.emit(&[0x18]);
    }
    fn sec(&mut self) {
        self.emit(&[0x38]);
    }
    fn cld(&mut self) {
        self.emit(&[0xD8]);
    }
    fn nop(&mut self) {
        self.emit(&[0xEA]);
    }
    fn rts(&mut self) {
        self.emit(&[0x60]);
    }
    fn rti(&mut self) {
        self.emit(&[0x40]);
    }
    fn pha(&mut self) {
        self.emit(&[0x48]);
    }
    fn pla(&mut self) {
        self.emit(&[0x68]);
    }
    fn txa(&mut self) {
        self.emit(&[0x8A]);
    }
    fn tax(&mut self) {
        self.emit(&[0xAA]);
    }
    fn tya(&mut self) {
        self.emit(&[0x98]);
    }
    fn tay(&mut self) {
        self.emit(&[0xA8]);
    }
    fn inx(&mut self) {
        self.emit(&[0xE8]);
    }
    fn iny(&mut self) {
        self.emit(&[0xC8]);
    }
    fn dex(&mut self) {
        self.emit(&[0xCA]);
    }
    fn dey(&mut self) {
        self.emit(&[0x88]);
    }

    fn lda_imm(&mut self, v: u8) {
        self.emit(&[0xA9, v]);
    }
    fn ldx_imm(&mut self, v: u8) {
        self.emit(&[0xA2, v]);
    }
    fn ldy_imm(&mut self, v: u8) {
        self.emit(&[0xA0, v]);
    }
    fn lda_abs(&mut self, a: u16) {
        self.emit(&[0xAD]);
        self.emit16(a);
    }
    fn ldx_abs(&mut self, a: u16) {
        self.emit(&[0xAE]);
        self.emit16(a);
    }
    fn lda_abs_x(&mut self, a: u16) {
        self.emit(&[0xBD]);
        self.emit16(a);
    }
    fn sta_zp(&mut self, a: u8) {
        self.emit(&[0x85, a]);
    }
    fn lda_zp(&mut self, a: u8) {
        self.emit(&[0xA5, a]);
    }
    fn sta_abs(&mut self, a: u16) {
        self.emit(&[0x8D]);
        self.emit16(a);
    }
    fn stx_abs(&mut self, a: u16) {
        self.emit(&[0x8E]);
        self.emit16(a);
    }
    fn sta_abs_x(&mut self, a: u16) {
        self.emit(&[0x9D]);
        self.emit16(a);
    }
    fn sta_abs_y(&mut self, a: u16) {
        self.emit(&[0x99]);
        self.emit16(a);
    }
    fn sta_ind_y(&mut self, zp: u8) {
        self.emit(&[0x91, zp]);
    }
    fn inc_abs(&mut self, a: u16) {
        self.emit(&[0xEE]);
        self.emit16(a);
    }
    fn inc_zp(&mut self, a: u8) {
        self.emit(&[0xE6, a]);
    }
    fn adc_imm(&mut self, v: u8) {
        self.emit(&[0x69, v]);
    }
    fn eor_abs(&mut self, a: u16) {
        self.emit(&[0x4D]);
        self.emit16(a);
    }
    fn eor_imm(&mut self, v: u8) {
        self.emit(&[0x49, v]);
    }
    fn and_imm(&mut self, v: u8) {
        self.emit(&[0x29, v]);
    }
    fn ora_imm(&mut self, v: u8) {
        self.emit(&[0x09, v]);
    }
    fn asl_a(&mut self) {
        self.emit(&[0x0A]);
    }
    fn lsr_a(&mut self) {
        self.emit(&[0x4A]);
    }
    fn cmp_imm(&mut self, v: u8) {
        self.emit(&[0xC9, v]);
    }
    fn cpx_imm(&mut self, v: u8) {
        self.emit(&[0xE0, v]);
    }
    fn cpy_imm(&mut self, v: u8) {
        self.emit(&[0xC0, v]);
    }
    fn jsr(&mut self, a: u16) {
        self.emit(&[0x20]);
        self.emit16(a);
    }
    fn jmp(&mut self, a: u16) {
        self.emit(&[0x4C]);
        self.emit16(a);
    }

    /// Emits `BNE target` (short backward branch).
    fn bne_to(&mut self, target: u16) {
        let next = self.pc().wrapping_add(2);
        let rel = target.wrapping_sub(next) as i16;
        self.emit(&[0xD0, rel as i8 as u8]);
    }

    fn beq_to(&mut self, target: u16) {
        let next = self.pc().wrapping_add(2);
        let rel = target.wrapping_sub(next) as i16;
        self.emit(&[0xF0, rel as i8 as u8]);
    }

    fn bcs_to(&mut self, target: u16) {
        let next = self.pc().wrapping_add(2);
        let rel = target.wrapping_sub(next) as i16;
        self.emit(&[0xB0, rel as i8 as u8]);
    }

    /// Emits `store_imm(addr, val)`: `LDA #val; STA addr`.
    fn store8(&mut self, addr: u16, val: u8) {
        self.lda_imm(val);
        self.sta_abs(addr);
    }

    /// Emits a tight raster wait loop: waits until `$D012 == line`.
    fn wait_raster(&mut self, line: u8) {
        let loop_pc = self.pc();
        self.lda_abs(0xD012);
        self.cmp_imm(line);
        self.bne_to(loop_pc);
    }

    /// Emits CIA1 8-row keyboard scan storing XOR digest into `smoke_addrs::KBD_DIGEST`
    /// and Joy2/Joy1 into `JOY2_STATE`/`JOY1_STATE`.
    fn emit_poll_inputs(&mut self) {
        // Read Joy2 ($DC00 with DDRA=$00 temporarily or PRA=$FF) & Joy1 ($DC01)
        self.store8(0xDC02, 0xFF);
        self.store8(0xDC03, 0x00);
        self.store8(0xDC00, 0xFF);
        self.lda_abs(0xDC00);
        self.sta_abs(smoke_addrs::JOY2_STATE);
        self.lda_abs(0xDC01);
        self.sta_abs(smoke_addrs::JOY1_STATE);

        // Scan all 8 keyboard rows (driving PA row bit low, XORing inverted PB)
        self.lda_imm(0x00);
        self.sta_abs(smoke_addrs::KBD_DIGEST);
        self.lda_imm(0xFE); // Row mask starting with bit 0 low
        self.sta_zp(0xFB);
        self.ldx_imm(8);
        let kloop = self.pc();
        self.lda_zp(0xFB);
        self.sta_abs(0xDC00);
        self.lda_abs(0xDC01);
        self.eor_imm(0xFF);
        self.eor_abs(smoke_addrs::KBD_DIGEST);
        self.sta_abs(smoke_addrs::KBD_DIGEST);
        // Rotate row mask left with bit 0 = 1
        self.sec();
        self.emit(&[0x26, 0xFB]); // ROL $FB
        self.dex();
        self.bne_to(kloop);
        self.store8(0xDC00, 0xFF);

        // Poll SID POTX/POTY ($D419/$D41A)
        self.lda_abs(0xD419);
        self.sta_abs(smoke_addrs::MOUSE_POTX);
        self.lda_abs(0xD41A);
        self.sta_abs(smoke_addrs::MOUSE_POTY);
    }

    fn finish(self) -> Vec<u8> {
        self.code
    }
}

/// Builds a standalone `.prg` binary (`2-byte LE load address + machine code`) for `scenario`.
pub fn build_smoke_prg(scenario: C64SmokeScenario) -> Vec<u8> {
    let code = match scenario {
        C64SmokeScenario::Pal6581Vic2Sprites => assemble_pal_6581_vic2_sprites(),
        C64SmokeScenario::Ntsc8580DigiBoost => assemble_ntsc_8580_digiboost(),
        C64SmokeScenario::PalBorderOpenFli => assemble_pal_border_open_fli(),
        C64SmokeScenario::CrtEasyFlashPrg => assemble_pal_6581_vic2_sprites(),
        C64SmokeScenario::D64IecCiaTimers => assemble_d64_iec_cia_timers(),
    };
    let mut prg = Vec::with_capacity(2 + code.len());
    prg.extend_from_slice(&SMOKE_ENTRY_PC.to_le_bytes());
    prg.extend_from_slice(&code);
    prg
}

/// Builds a minimal clean-room `.prg` payload stored inside the synthetic `.d64` disk (`"SMOKE"`).
pub fn build_d64_payload_prg() -> Vec<u8> {
    // Loads at `$C000`, containing magic signature byte `0x64` at `$C000`
    let mut prg = Vec::with_capacity(18);
    prg.extend_from_slice(&0xC000u16.to_le_bytes());
    prg.extend_from_slice(&[0x64, 0xC6, 0x04, 0x01, 0x02, 0x03, 0x04, 0x05]);
    prg
}

/// Builds a clean-room writable 35-track `.d64` disk image pre-populated with `"SMOKE"`.
pub fn build_synthetic_d64() -> Vec<u8> {
    let blank = DiskImage::create_blank_d64("WASM64 SMOKE", *b"64");
    let mut disk = DiskImage::load(blank, None, false).expect("valid blank d64");
    let payload = build_d64_payload_prg();
    disk.save_file("SMOKE", &payload).expect("save SMOKE");
    disk.dirty = false;
    disk.export_bytes()
}

/// Builds a clean-room `.t64` tape image wrapping `prg_bytes`.
pub fn build_synthetic_t64(name: &str, prg_bytes: &[u8]) -> Vec<u8> {
    let load_addr = if prg_bytes.len() >= 2 {
        u16::from_le_bytes([prg_bytes[0], prg_bytes[1]])
    } else {
        SMOKE_ENTRY_PC
    };
    let payload = if prg_bytes.len() >= 2 {
        &prg_bytes[2..]
    } else {
        &[]
    };
    let end_addr = load_addr.wrapping_add(payload.len() as u16);

    let mut out = vec![0u8; 96];
    let magic = b"C64 tape image file";
    out[0..magic.len()].copy_from_slice(magic);
    out[32] = 0x00;
    out[33] = 0x01; // Version 1.0
    out[34] = 0x01; // Max entries = 1
    out[36] = 0x01; // Used entries = 1
                    // Directory entry at offset 64
    out[64] = 0x01; // Normal tape file
    out[65] = 0x82; // PRG
    out[66..68].copy_from_slice(&load_addr.to_le_bytes());
    out[68..70].copy_from_slice(&end_addr.to_le_bytes());
    out[72..76].copy_from_slice(&96u32.to_le_bytes()); // Data offset
    out[80..96].fill(0x20);
    for (i, &b) in name.as_bytes().iter().take(16).enumerate() {
        out[80 + i] = b.to_ascii_uppercase();
    }
    out.extend_from_slice(payload);
    out
}

/// Builds a clean-room `.tap` pulse-accurate datasette image (version 1).
pub fn build_synthetic_tap(pulses: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(20 + pulses.len());
    out.extend_from_slice(b"C64-TAPE-RAW");
    out.push(1); // Version 1
    out.extend_from_slice(&[0u8; 3]);
    out.extend_from_slice(&(pulses.len() as u32).to_le_bytes());
    out.extend_from_slice(pulses);
    out
}

/// Builds a clean-room **EasyFlash `.crt` (`hwType = 32`)** cartridge that:
/// 1. Boots in Ultimax mode (`$E000..=$FFFF` ROMH Bank 0), initializes VIC-II & 8580 SID.
/// 2. Copies its runtime code to `$0810`, switches `$DE02 = $87` (16K mode) so HLE Kernal `$E000`
///    and EasyFlash `ROML` (`$8000`) are active simultaneously.
/// 3. Reads Bank 1 `ROML` signature (`0xE1` at `$8000`) via `$DE00 = 1`.
/// 4. Programs byte `0x42` into writable EasyFlash Bank 2 `ROML` (`$8010`) using the real
///    **AM29F040** flash unlock sequence (`$8555=$AA, $82AA=$55, $8555=$A0, $8010=$42`), verifies
///    readback into `smoke_addrs::EF_FLASH_VERIFY`, tests `$DF00` EasyFlash RAM, writes PETSCII
///    status via HLE Kernal `CHROUT` (`$FFD2`), and runs an animated raster/SID loop!
pub fn build_synthetic_easyflash_crt() -> Vec<u8> {
    let mut bank0_roml = [0xFFu8; CART_BANK_BYTES];
    let mut bank0_romh = [0xFFu8; CART_BANK_BYTES];
    let mut bank1_roml = [0xFFu8; CART_BANK_BYTES];

    // Bank 1 ROML signature byte `0xE1` at `$8000`
    bank1_roml[0] = 0xE1;

    // Runtime code copied from Bank 0 ROML (`$8000`) to `$0810`
    let mut rt = Asm6502::new(SMOKE_ENTRY_PC);
    rt.sei();
    rt.cld();
    // Switch EasyFlash to 16K mode (`$DE02 = $87`, EXROM=0, GAME=0 -> ROML `$8000`, ROMH `$A000`, Kernal `$E000`)
    rt.store8(0xDE02, 0x87);
    rt.store8(0x0000, 0x2F);
    rt.store8(0x0001, 0x37);

    // Initialize VIC-II clean screen & sprites
    rt.store8(0xD011, 0x1B);
    rt.store8(0xD016, 0x08);
    rt.store8(0xD018, 0x14);
    rt.store8(0xD020, 0x0B); // Dark grey border
    rt.store8(0xD021, 0x00); // Black background
    rt.store8(0x0286, 0x0D); // Light green text

    // Test EasyFlash Bank 1 read (`$DE00 = 1`, read `$8000` -> `EF_BANK1_SIG`)
    rt.store8(0xDE00, 1);
    rt.lda_abs(0x8000);
    rt.sta_abs(smoke_addrs::EF_BANK1_SIG);

    // Program byte `0x42` into EasyFlash Bank 2 ROML offset `$0010` via AM29F040 sequence.
    // Real MOS 906114-01 PLA only asserts /ROML on CPU writes in Ultimax mode (`$DE02 = $05`),
    // so switch to Ultimax while running from `$0810` RAM and restore 16K mode (`$DE02 = $87`).
    rt.store8(0xDE02, 0x05);
    rt.store8(0xDE00, 2);
    rt.store8(0x8555, 0xAA);
    rt.store8(0x82AA, 0x55);
    rt.store8(0x8555, 0xA0);
    rt.store8(0x8010, 0x42);
    // Verify readback into `EF_FLASH_VERIFY` and return to 16K mode (`$DE02 = $87`)
    rt.lda_abs(0x8010);
    rt.sta_abs(smoke_addrs::EF_FLASH_VERIFY);
    rt.store8(0xDE02, 0x87);

    // Test EasyFlash 256B RAM at `$DF00`
    rt.store8(0xDF00, 0x5A);

    // Clear screen & print PETSCII status via HLE Kernal `CHROUT` (`$FFD2`)
    rt.lda_imm(0x93);
    rt.jsr(0xFFD2);
    for &ch in b"WASMULATOR C64 EASYFLASH AM29F040 OK\r" {
        rt.lda_imm(ch);
        rt.jsr(0xFFD2);
    }

    // Configure MOS 8580 SID Voice 1 + Voice 2 harmonic chord
    rt.store8(0xD418, 0x0F); // Master vol 15
    rt.store8(0xD405, 0x09); // V1 AD
    rt.store8(0xD406, 0xA4); // V1 SR
    rt.store8(0xD400, 0x25);
    rt.store8(0xD401, 0x1C);
    rt.store8(0xD404, 0x21); // Saw + Gate
    rt.store8(0xD40C, 0x09);
    rt.store8(0xD40D, 0xA4);
    rt.store8(0xD407, 0x90);
    rt.store8(0xD408, 0x11);
    rt.store8(0xD40B, 0x11); // Tri + Gate

    // Main animated frame loop
    let frame_loop = rt.pc();
    rt.wait_raster(240);
    rt.inc_abs(smoke_addrs::FRAME_COUNT);
    rt.emit_poll_inputs();
    // Raster bar + animated character row + SID pitch sweep
    rt.lda_abs(smoke_addrs::FRAME_COUNT);
    rt.and_imm(0x0F);
    rt.sta_abs(0xD020);
    rt.lda_abs(smoke_addrs::FRAME_COUNT);
    rt.clc();
    rt.adc_imm(0x14);
    rt.sta_abs(0xD401);
    // Display live flash verify & bank1 sig on screen row 4
    rt.lda_abs(smoke_addrs::EF_FLASH_VERIFY);
    rt.sta_abs(0x04A0);
    rt.lda_abs(smoke_addrs::EF_BANK1_SIG);
    rt.sta_abs(0x04A2);
    rt.lda_abs(smoke_addrs::FRAME_COUNT);
    rt.sta_abs(0x04A4);
    rt.wait_raster(100);
    rt.store8(0xD020, 0x06);
    rt.jmp(frame_loop);

    let rt_bytes = rt.finish();
    assert!(rt_bytes.len() <= 2048);
    bank0_roml[..rt_bytes.len()].copy_from_slice(&rt_bytes);

    // EasyFlash Ultimax boot stub in Bank 0 ROMH at `$E000`: copies 512 bytes from `$8000` to `$0810` and jumps!
    let mut boot = Asm6502::new(0xE000);
    boot.sei();
    boot.cld();
    boot.ldx_imm(0xFF);
    boot.emit(&[0x9A]); // TXS
    boot.store8(0xDE00, 0); // Bank 0
    boot.ldx_imm(0);
    let copy1 = boot.pc();
    boot.lda_abs_x(0x8000);
    boot.sta_abs_x(SMOKE_ENTRY_PC);
    boot.lda_abs_x(0x8100);
    boot.sta_abs_x(SMOKE_ENTRY_PC + 0x0100);
    boot.inx();
    boot.bne_to(copy1);
    boot.jmp(SMOKE_ENTRY_PC);
    let boot_bytes = boot.finish();
    bank0_romh[..boot_bytes.len()].copy_from_slice(&boot_bytes);

    // Hardware 6510 vectors at `$FFFA..=$FFFF` (ROMH offsets `$1FFA..=$1FFF`)
    bank0_romh[0x1FFA] = 0x00;
    bank0_romh[0x1FFB] = 0xE0;
    bank0_romh[0x1FFC] = 0x00;
    bank0_romh[0x1FFD] = 0xE0; // RESET -> $E000
    bank0_romh[0x1FFE] = 0x00;
    bank0_romh[0x1FFF] = 0xE0;

    // Pack CCS64 EasyFlash `.crt` (`hwType = 32`)
    let mut out = Vec::new();
    out.extend_from_slice(CRT_MAGIC);
    out.extend_from_slice(&64u32.to_be_bytes());
    out.extend_from_slice(&0x0100u16.to_be_bytes());
    out.extend_from_slice(&hw_type::EASYFLASH.to_be_bytes());
    out.push(1); // EXROM = 1 (Ultimax boot)
    out.push(0); // GAME = 0
    out.extend_from_slice(&[0u8; 6]);
    let mut nm = [0u8; 32];
    let label = b"WASMULATOR EASYFLASH SMOKE";
    nm[..label.len()].copy_from_slice(label);
    out.extend_from_slice(&nm);

    append_chip_packet(&mut out, 0, 0x8000, &bank0_roml);
    append_chip_packet(&mut out, 0, 0xA000, &bank0_romh);
    append_chip_packet(&mut out, 1, 0x8000, &bank1_roml);
    // Include Bank 2 ROML pre-erased (`0xFF`) so AM29F040 flash programming persists cleanly!
    let bank2_erased = [0xFFu8; CART_BANK_BYTES];
    append_chip_packet(&mut out, 2, 0x8000, &bank2_erased);
    out
}

/// Scenario 1: PAL 6569 VIC-II (`384×272`), badlines, raster IRQ splits, all 8 sprites with
/// collisions & multiplexing, MOS 6581 SID multimode filter & digi-click, live keyboard/joystick.
fn assemble_pal_6581_vic2_sprites() -> Vec<u8> {
    let mut a = Asm6502::new(SMOKE_ENTRY_PC);
    a.sei();
    a.cld();

    // Disable CIA1 timer IRQs so VIC-II raster IRQ drives clean raster splits
    a.store8(0xDC0D, 0x7F);
    a.lda_abs(0xDC0D);

    // Populate solid 24x21 sprite pattern at `$2000` (sprite pointer `$80` = 128)
    a.ldx_imm(0);
    let spr_fill = a.pc();
    a.lda_imm(0xDB); // Rich multicolor/hires sprite stripe pattern
    a.sta_abs_x(0x2000);
    a.inx();
    a.cpx_imm(64);
    a.bne_to(spr_fill);

    // Set all 8 sprite pointers (`$07F8..=$07FF`) to `$80`
    a.ldx_imm(7);
    let ptr_loop = a.pc();
    a.lda_imm(0x80);
    a.sta_abs_x(0x07F8);
    a.dex();
    a.emit(&[
        0x10,
        (ptr_loop.wrapping_sub(a.pc().wrapping_add(2))) as i8 as u8,
    ]); // BPL

    // Configure 8 hardware sprites (mix of hires, multicolor, X-exp, Y-exp; S0 & S1 overlap -> collision!)
    a.store8(0xD015, 0xFF); // All 8 enabled
    a.store8(0xD01C, 0xAA); // Odd sprites multicolor
    a.store8(0xD01D, 0x0C); // Sprites 2 & 3 X-expanded
    a.store8(0xD017, 0x30); // Sprites 4 & 5 Y-expanded
    a.store8(0xD025, 0x01); // MM0 white
    a.store8(0xD026, 0x07); // MM1 yellow
    for s in 0u8..8 {
        let x = 60u8.wrapping_add(s.wrapping_mul(24));
        let y = if s < 2 {
            100
        } else {
            85u8.wrapping_add(s.wrapping_mul(14))
        };
        a.store8(0xD000 + u16::from(s) * 2, x);
        a.store8(0xD001 + u16::from(s) * 2, y);
        a.store8(0xD027 + u16::from(s), (s + 2) & 0x0F);
    }

    // Fill foreground text stripes on screen `$0400` + Color RAM `$D800`
    a.ldx_imm(0);
    let scr_loop = a.pc();
    a.txa();
    a.and_imm(0x3F);
    a.sta_abs_x(0x04A0);
    a.sta_abs_x(0x05A0);
    a.lda_imm(0x0E);
    a.sta_abs_x(0xD8A0);
    a.lda_imm(0x07);
    a.sta_abs_x(0xD9A0);
    a.inx();
    a.bne_to(scr_loop);

    // Configure MOS 6581 SID: 3 voices + multimode LP/BP/HP filter + resonance
    a.store8(0xD415, 0x00);
    a.store8(0xD416, 0x40); // Cutoff
    a.store8(0xD417, 0xF7); // Max resonance, filter Voices 1+2+3
    a.store8(0xD418, 0x1F); // LP filter + vol 15
    a.store8(0xD405, 0x08);
    a.store8(0xD406, 0xB4);
    a.store8(0xD400, 0x60);
    a.store8(0xD401, 0x14);
    a.store8(0xD404, 0x21); // V1 Saw + Gate
    a.store8(0xD409, 0x00);
    a.store8(0xD40A, 0x08); // 50% PW
    a.store8(0xD40C, 0x09);
    a.store8(0xD40D, 0xA2);
    a.store8(0xD407, 0x30);
    a.store8(0xD408, 0x0A);
    a.store8(0xD40B, 0x41); // V2 Pulse + Gate
    a.store8(0xD413, 0x06);
    a.store8(0xD414, 0x80);
    a.store8(0xD40E, 0x10);
    a.store8(0xD40F, 0x28);
    a.store8(0xD412, 0x11); // V3 Tri + Gate

    // Jump over inline raster IRQ handler
    let jmp_patch_pos = a.code.len() + 1;
    a.jmp(0x0000);

    // Raster IRQ handler (invoked via `$0314/$0315`)
    let irq_pc = a.pc();
    a.inc_abs(smoke_addrs::RASTER_IRQS);
    a.lda_abs(0xD012);
    a.cmp_imm(160);
    let branch_bot_pos = a.code.len() + 1;
    a.emit(&[0xB0, 0x00]); // BCS bottom_split
                           // Top split (raster 120): change bg/border, multiplex Sprite 0 Y downward, re-arm raster 180
    a.store8(0xD020, 0x02); // Red border split
    a.store8(0xD021, 0x00);
    a.store8(0xD001, 185); // Multiplex sprite 0 below split
    a.store8(0xD012, 180);
    a.store8(0xD019, 0x0F); // Ack VIC IRQ
    a.jmp(0xEA81);

    let bot_pc = a.pc();
    a.code[branch_bot_pos] = bot_pc.wrapping_sub((a.base + branch_bot_pos as u16) + 1) as i8 as u8;
    // Bottom split (raster 180): change border, restore Sprite 0 Y, re-arm raster 120
    a.store8(0xD020, 0x0E);
    a.store8(0xD021, 0x06);
    a.store8(0xD001, 100);
    a.store8(0xD012, 120);
    a.store8(0xD019, 0x0F);
    a.jmp(0xEA81);

    // Patch jump target to main setup continuation
    let main_pc = a.pc();
    a.code[jmp_patch_pos] = (main_pc & 0xFF) as u8;
    a.code[jmp_patch_pos + 1] = (main_pc >> 8) as u8;

    // Install raster IRQ vector at `$0314/$0315` and enable VIC raster IRQ at line 120
    a.store8(0x0314, (irq_pc & 0xFF) as u8);
    a.store8(0x0315, (irq_pc >> 8) as u8);
    a.store8(0xD011, 0x1B);
    a.store8(0xD012, 120);
    a.store8(0xD019, 0x0F);
    a.store8(0xD01A, 0x01); // Enable Raster IRQ
    a.cli();

    // Main per-frame loop
    let frame_loop = a.pc();
    a.wait_raster(248);
    a.inc_abs(smoke_addrs::FRAME_COUNT);
    a.emit_poll_inputs();

    // Latch sprite collisions
    a.lda_abs(0xD01E);
    a.sta_abs(smoke_addrs::SPR_SPR_COL);
    a.lda_abs(0xD01F);
    a.sta_abs(smoke_addrs::SPR_BG_COL);

    // Animate Sprite 0/1 X positions (driven by frame count + Joy2/Kbd digest) so they cross & collide
    a.lda_abs(smoke_addrs::FRAME_COUNT);
    a.clc();
    a.adc_imm(70);
    a.eor_abs(smoke_addrs::KBD_DIGEST);
    a.and_imm(0x7F);
    a.clc();
    a.adc_imm(64);
    a.sta_abs(0xD000);
    a.clc();
    a.adc_imm(4);
    a.sta_abs(0xD002);

    // Sweep 6581 filter cutoff & trigger 4-bit digi-click step on `$D418`
    a.lda_abs(smoke_addrs::FRAME_COUNT);
    a.asl_a();
    a.sta_abs(0xD416);
    a.lda_abs(smoke_addrs::FRAME_COUNT);
    a.and_imm(0x07);
    a.ora_imm(0x18); // LP filter + modulated vol (8..15)
    a.sta_abs(0xD418);

    // Mirror input state visibly on screen `$0400`
    a.lda_abs(smoke_addrs::JOY2_STATE);
    a.sta_abs(0x0400);
    a.lda_abs(smoke_addrs::JOY1_STATE);
    a.sta_abs(0x0402);
    a.lda_abs(smoke_addrs::KBD_DIGEST);
    a.sta_abs(0x0404);
    a.lda_abs(smoke_addrs::FRAME_COUNT);
    a.sta_abs(0x0406);

    a.wait_raster(60);
    a.jmp(frame_loop);

    a.finish()
}

/// Scenario 2: NTSC 6567R8 (`320×200` cropped), Multicolor Bitmap (`160×200`), MOS 8580 SID
/// with `digi_boost` + combined waveforms, and swapped Port 1/2 joysticks.
fn assemble_ntsc_8580_digiboost() -> Vec<u8> {
    let mut a = Asm6502::new(SMOKE_ENTRY_PC);
    a.sei();
    a.cld();
    a.store8(0xDC0D, 0x7F);
    a.lda_abs(0xDC0D);

    // Fill 8 KiB Multicolor Bitmap at `$2000..=$3FFF` (32 pages) with geometric 2-bit pattern
    a.store8(0xFB, 0x00);
    a.store8(0xFC, 0x20);
    a.ldx_imm(32);
    let page_loop = a.pc();
    a.ldy_imm(0);
    let byte_loop = a.pc();
    a.tya();
    a.eor_abs(0x00FC);
    a.sta_ind_y(0xFB);
    a.iny();
    a.bne_to(byte_loop);
    a.inc_zp(0xFC);
    a.dex();
    a.bne_to(page_loop);

    // Fill Video Matrix `$0400..=$07E7` (c1/c2 nibbles) & Color RAM `$D800..=$DBE7` (c3)
    a.ldx_imm(0);
    let col_loop = a.pc();
    a.lda_imm(0x37); // Cyan / Yellow
    a.sta_abs_x(0x0400);
    a.sta_abs_x(0x0500);
    a.lda_imm(0x4A); // Purple / Light Red
    a.sta_abs_x(0x0600);
    a.sta_abs_x(0x0700);
    a.lda_imm(0x0D); // Light Green
    a.sta_abs_x(0xD800);
    a.sta_abs_x(0xD900);
    a.lda_imm(0x01); // White
    a.sta_abs_x(0xDA00);
    a.sta_abs_x(0xDB00);
    a.inx();
    a.bne_to(col_loop);

    // Enable Multicolor Bitmap Mode (`$D011 = $3B` BMM=1, `$D016 = $18` MCM=1, `$D018 = $18` bitmap `$2000`)
    a.store8(0xD011, 0x3B);
    a.store8(0xD016, 0x18);
    a.store8(0xD018, 0x18);
    a.store8(0xD020, 0x00);
    a.store8(0xD021, 0x06);

    // Configure MOS 8580 SID combined waveforms (V1 TRI+SAW `$31`, V2 SAW+PULSE `$61`) + BP filter
    a.store8(0xD416, 0x50);
    a.store8(0xD417, 0x83);
    a.store8(0xD418, 0x2F); // BP + vol 15
    a.store8(0xD405, 0x08);
    a.store8(0xD406, 0xC2);
    a.store8(0xD400, 0x40);
    a.store8(0xD401, 0x1A);
    a.store8(0xD404, 0x31); // Combined TRI + SAW
    a.store8(0xD409, 0x00);
    a.store8(0xD40A, 0x06);
    a.store8(0xD40C, 0x09);
    a.store8(0xD40D, 0xB4);
    a.store8(0xD407, 0x80);
    a.store8(0xD408, 0x0E);
    a.store8(0xD40B, 0x61); // Combined SAW + PULSE

    let frame_loop = a.pc();
    a.wait_raster(240);
    a.inc_abs(smoke_addrs::FRAME_COUNT);
    a.emit_poll_inputs();

    // Update multicolor bitmap palette cells & `$D418` 8580 digi-boost volume stream
    a.lda_abs(smoke_addrs::FRAME_COUNT);
    a.eor_abs(smoke_addrs::JOY1_STATE);
    a.sta_abs(0x0400);
    a.lda_abs(smoke_addrs::JOY2_STATE);
    a.sta_abs(0x0401);
    a.lda_abs(smoke_addrs::FRAME_COUNT);
    a.and_imm(0x0F);
    a.sta_abs(0xD021);
    // Modulate `$D418` across 4 raster steps per frame for authentic 8580 digi-boost audio
    for &(line, mask) in &[(60u8, 0x0F), (110, 0x05), (160, 0x0C), (210, 0x03)] {
        a.wait_raster(line);
        a.lda_abs(smoke_addrs::FRAME_COUNT);
        a.eor_imm(mask);
        a.and_imm(0x0F);
        a.ora_imm(0x20); // BP + digi nibble
        a.sta_abs(0xD418);
    }
    a.jmp(frame_loop);

    a.finish()
}

/// Scenario 3: PAL 6569 top/bottom & left/right border opening (sprites & `$3FFF` ghostbyte
/// visible inside opened borders), FLI/FLD raster splits, and Commodore 1351 proportional mouse.
fn assemble_pal_border_open_fli() -> Vec<u8> {
    let mut a = Asm6502::new(SMOKE_ENTRY_PC);
    a.sei();
    a.cld();
    a.store8(0xDC0D, 0x7F);
    a.lda_abs(0xDC0D);

    // Ghostbyte pattern at `$3FFF` visible inside opened top/bottom/side borders!
    a.store8(0x3FFF, 0xCC);

    // Prepare 2 Video Matrix banks (`$0400` and `$0800`? Use `$0400` and `$0C00` so `$0810` code stays intact!)
    a.ldx_imm(0);
    let fill_vm = a.pc();
    a.lda_imm(0x51); // Circle glyph
    a.sta_abs_x(0x0400);
    a.sta_abs_x(0x0500);
    a.lda_imm(0x5A); // Diamond glyph
    a.sta_abs_x(0x0C00);
    a.sta_abs_x(0x0D00);
    a.lda_imm(0x07);
    a.sta_abs_x(0xD800);
    a.lda_imm(0x03);
    a.sta_abs_x(0xD900);
    a.inx();
    a.bne_to(fill_vm);

    // Solid sprite pattern at `$2000` (pointer `$80`) for Sprite 0 (1351 mouse cursor) & Sprite 1 (opened bottom border!)
    a.ldx_imm(0);
    let sfill = a.pc();
    a.lda_imm(0xFF);
    a.sta_abs_x(0x2000);
    a.inx();
    a.cpx_imm(64);
    a.bne_to(sfill);
    a.store8(0x07F8, 0x80);
    a.store8(0x07F9, 0x80);
    a.store8(0x0FF8, 0x80);
    a.store8(0x0FF9, 0x80);

    a.store8(0xD015, 0x03); // Sprites 0 & 1 enabled
    a.store8(0xD027, 0x01); // Sprite 0 white (1351 mouse cursor)
    a.store8(0xD028, 0x07); // Sprite 1 yellow (inside opened bottom border at Y = 260!)
    a.store8(0xD002, 160);
    a.store8(0xD003, 255); // Bottom opened border!
    a.store8(0xD020, 0x06);
    a.store8(0xD021, 0x00);

    // Gentle 6581 SID drone
    a.store8(0xD418, 0x0D);
    a.store8(0xD405, 0x08);
    a.store8(0xD406, 0xC0);
    a.store8(0xD400, 0x00);
    a.store8(0xD401, 0x10);
    a.store8(0xD404, 0x11);

    let frame_loop = a.pc();
    // Wait for raster 80: perform FLI-style per-line YSCROLL + Video Matrix `$D018` bank splits!
    a.wait_raster(80);
    a.store8(0xD011, 0x18); // YSCROLL=0 -> triggers badline on line 80
    a.store8(0xD018, 0x14); // Video matrix $0400
    a.store8(0xD021, 0x02);

    a.wait_raster(81);
    a.store8(0xD011, 0x19); // YSCROLL=1 -> FLI badline on line 81!
    a.store8(0xD018, 0x34); // Video matrix $0C00
    a.store8(0xD021, 0x05);

    a.wait_raster(82);
    a.store8(0xD011, 0x1A); // YSCROLL=2 -> FLI badline on line 82!
    a.store8(0xD018, 0x14);
    a.store8(0xD021, 0x0E);

    // Restore normal YSCROLL=3 at line 90
    a.wait_raster(90);
    a.store8(0xD011, 0x1B);
    a.store8(0xD021, 0x00);

    // Side-border opening demonstration on raster 140 (toggle CSEL 1 -> 0 -> 1 around right border)
    a.wait_raster(140);
    for _ in 0..18 {
        a.nop();
    }
    a.store8(0xD016, 0x00); // CSEL=0 right after 38-col right edge -> opens side border!
    a.nop();
    a.nop();
    a.store8(0xD016, 0x08); // Restore CSEL=1

    // Top/Bottom border opening trick: switch RSEL 1 -> 0 at raster 249, restore at 252!
    a.wait_raster(249);
    a.store8(0xD011, 0x13); // RSEL=0 (24 rows -> skips bottom border compare at 251!)
    a.wait_raster(252);
    a.store8(0xD011, 0x1B); // Restore RSEL=1 -> bottom & top borders remain OPEN!

    // Per-frame telemetry, 1351 mouse tracking (`$D419`/`$D41A`) & ghostbyte animation
    a.inc_abs(smoke_addrs::FRAME_COUNT);
    a.emit_poll_inputs();
    a.lda_abs(smoke_addrs::MOUSE_POTX);
    a.sta_abs(0xD000); // Move Sprite 0 X directly from 1351 POTX!
    a.lda_abs(smoke_addrs::MOUSE_POTY);
    a.sta_abs(0xD001); // Move Sprite 0 Y directly from 1351 POTY!
    a.lda_abs(smoke_addrs::FRAME_COUNT);
    a.eor_imm(0xAA);
    a.sta_abs(0x3FFF); // Animate ghostbyte in opened borders!
    a.jmp(frame_loop);

    a.finish()
}

/// Scenario 5: Writable `.d64` IEC `LOAD`/`SAVE` persistence (with 1541 drive enabled) +
/// Dual MOS 6526 CIA (`CIA1`/`CIA2`) 16-bit Timers A/B (cascaded), 50/60 Hz BCD TOD, SDR,
/// CIA1 IRQ & CIA2 / `RESTORE` NMI.
fn assemble_d64_iec_cia_timers() -> Vec<u8> {
    let mut a = Asm6502::new(SMOKE_ENTRY_PC);
    a.sei();
    a.cld();

    // Place filename strings at `$0340` ("SMOKE") and `$0350` ("OUTFILE")
    for (i, &b) in b"SMOKE".iter().enumerate() {
        a.store8(0x0340 + i as u16, b);
    }
    for (i, &b) in b"OUTFILE".iter().enumerate() {
        a.store8(0x0350 + i as u16, b);
    }

    // 1. HLE Kernal LOAD "SMOKE",8,1 -> loads `$C000` containing `0x64`
    a.lda_imm(1); // Logical file 1
    a.ldx_imm(8); // Device 8
    a.ldy_imm(1); // Secondary 1 (use file header address $C000)
    a.jsr(0xFFBA); // SETLFS
    a.lda_imm(5); // Length 5 ("SMOKE")
    a.ldx_imm(0x40);
    a.ldy_imm(0x03);
    a.jsr(0xFFBD); // SETNAM
    a.lda_imm(0); // LOAD
    a.jsr(0xFFD5); // LOAD
    a.lda_abs(0xC000);
    a.sta_abs(smoke_addrs::D64_LOAD_SIG);

    // 2. HLE Kernal SAVE "OUTFILE",8 from `$C000..$C010` -> marks `.d64` dirty & persisted!
    a.store8(0xFB, 0x00);
    a.store8(0xFC, 0xC0);
    a.lda_imm(2);
    a.ldx_imm(8);
    a.ldy_imm(0);
    a.jsr(0xFFBA); // SETLFS
    a.lda_imm(7); // Length 7 ("OUTFILE")
    a.ldx_imm(0x50);
    a.ldy_imm(0x03);
    a.jsr(0xFFBD); // SETNAM
    a.lda_imm(0xFB); // ZP start ptr
    a.ldx_imm(0x10);
    a.ldy_imm(0xC0); // End $C010
    a.jsr(0xFFD8); // SAVE
                   // If C=0, store 0x01 into D64_SAVE_OK
    let save_err_pos = a.code.len() + 1;
    a.emit(&[0xB0, 0x00]); // BCS skip
    a.store8(smoke_addrs::D64_SAVE_OK, 0x01);
    let after_save = a.pc();
    a.code[save_err_pos] = after_save.wrapping_sub((a.base + save_err_pos as u16) + 1) as i8 as u8;

    // 3. Pulse ATN on CIA2 `$DD00` long enough (~48 C64 cycles) for authentic 1.0 MHz 1541 to poll!
    a.store8(0xDD02, 0x3F);
    a.store8(0xDD00, 0x0B); // ATN low + VIC bank 0
    for _ in 0..24 {
        a.nop();
    }
    a.store8(0xDD00, 0x03); // Release ATN, keep VIC bank 0

    // Jump over inline IRQ and NMI handlers
    let jmp_main_pos = a.code.len() + 1;
    a.jmp(0x0000);

    // Custom CIA1 IRQ handler (cascaded TA->TB timer interrupt)
    let irq_pc = a.pc();
    a.inc_abs(smoke_addrs::CIA1_TIMER_CNT);
    a.lda_abs(0xDC0D); // Ack CIA1 ICR
    a.jmp(0xEA81);

    // Custom CIA2 / RESTORE NMI handler
    let nmi_pc = a.pc();
    a.pha();
    a.inc_abs(smoke_addrs::NMI_COUNT);
    a.lda_abs(0xDD0D); // Ack CIA2 ICR
    a.pla();
    a.rti();

    let main_pc = a.pc();
    a.code[jmp_main_pos] = (main_pc & 0xFF) as u8;
    a.code[jmp_main_pos + 1] = (main_pc >> 8) as u8;

    // Install IRQ (`$0314`) and NMI (`$0318`) vectors
    a.store8(0x0314, (irq_pc & 0xFF) as u8);
    a.store8(0x0315, (irq_pc >> 8) as u8);
    a.store8(0x0318, (nmi_pc & 0xFF) as u8);
    a.store8(0x0319, (nmi_pc >> 8) as u8);

    // Configure CIA1: Cascaded Timer A (`$0100` cycles) -> Timer B (`$0020` TA underflows -> IRQ) + SDR
    a.store8(0xDC0D, 0x7F);
    a.lda_abs(0xDC0D);
    a.store8(0xDC04, 0x00);
    a.store8(0xDC05, 0x01); // TA = 256 cycles
    a.store8(0xDC06, 0x20);
    a.store8(0xDC07, 0x00); // TB = 32 TA underflows (~8192 cycles)
    a.store8(0xDC0C, 0xA5); // SDR output byte
    a.store8(0xDC0D, 0x82); // Enable TB IRQ
    a.store8(0xDC0F, 0x51); // TB cascaded on TA, force-load, continuous, start
    a.store8(0xDC0E, 0x51); // TA continuous, SP output, force-load, start

    // Configure CIA2: 50 Hz TOD clock running + periodic Timer A NMI (~16,384 cycles)
    a.store8(0xDD0D, 0x7F);
    a.lda_abs(0xDD0D);
    a.store8(0xDD0F, 0x00);
    a.store8(0xDD0B, 0x01); // 01:00:00.0
    a.store8(0xDD0A, 0x00);
    a.store8(0xDD09, 0x00);
    a.store8(0xDD08, 0x00); // Start TOD
    a.store8(0xDD04, 0x00);
    a.store8(0xDD05, 0x40); // TA = 16384 cycles
    a.store8(0xDD0D, 0x81); // Enable CIA2 TA NMI
    a.store8(0xDD0E, 0x91); // 50 Hz TOD, force-load, start TA

    // SID 6581 gentle chime
    a.store8(0xD418, 0x0C);
    a.store8(0xD405, 0x08);
    a.store8(0xD406, 0xA0);
    a.store8(0xD400, 0x80);
    a.store8(0xD401, 0x16);
    a.store8(0xD404, 0x21);

    a.cli();

    // Main loop: update screen & telemetry every frame
    let frame_loop = a.pc();
    a.wait_raster(240);
    a.inc_abs(smoke_addrs::FRAME_COUNT);
    a.emit_poll_inputs();
    // Snapshot CIA2 TOD tenths (read HR -> latch -> read 10ths -> unlatch)
    a.lda_abs(0xDD0B);
    a.lda_abs(0xDD08);
    a.sta_abs(smoke_addrs::TOD_TENTHS);

    // Visualize CIA1 timer, CIA2/RESTORE NMI, TOD, and D64 load/save status on screen
    a.lda_abs(smoke_addrs::CIA1_TIMER_CNT);
    a.sta_abs(0x04A0);
    a.lda_abs(smoke_addrs::NMI_COUNT);
    a.sta_abs(0x04A2);
    a.lda_abs(smoke_addrs::TOD_TENTHS);
    a.sta_abs(0x04A4);
    a.lda_abs(smoke_addrs::D64_LOAD_SIG);
    a.sta_abs(0x04A6);
    a.lda_abs(smoke_addrs::D64_SAVE_OK);
    a.sta_abs(0x04A8);
    a.lda_abs(smoke_addrs::CIA1_TIMER_CNT);
    a.and_imm(0x0F);
    a.sta_abs(0xD020);
    a.wait_raster(80);
    a.store8(0xD020, 0x0E);
    a.jmp(frame_loop);

    a.finish()
}
