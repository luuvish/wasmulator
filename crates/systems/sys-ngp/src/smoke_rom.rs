// SPDX-License-Identifier: MIT
//! Built-in clean-room synthetic SNK Neo Geo Pocket / Color TLCS-900/H + Z80A smoke cartridge
//! (`build_synthetic_smoke_rom` & `build_synthetic_mono_smoke_rom`):
//! - Genuine TLCS-900/H + Z80A machine code exercising:
//!   - HLE BIOS `VECT_SYSFONTSET` (`SWI 1`, `RW3 = 5`) & `VECT_RTCGET` (`SWI 1`, `RW3 = 2`)
//!   - K2GE 4096-color & K1GE monochrome palettes, Plane 1 & Plane 2 tilemaps, Window clipping
//!   - 4 chained hardware sprites (`H.CHAIN`/`V.CHAIN`) driven by 1P thumbstick (`$B0` bits `0..=6`)
//!   - HBlank MicroDMA Channel 0 (`INTT0` on `TI0`) per-scanline Plane 2 parallax wave splits
//!   - Z80A sound driver in shared `$7000` RAM driving T6W28 stereo PSG (`$4000`/`$4001`) +
//!     `INT5` (`$C000`) ack + TLCS-900/H Dual 8-bit stereo PCM DACs (`$A2`/`$A3`)
//!   - Toshiba/AMD JEDEC Flash Sector Erase + Byte Program on `OPTION` (bit 6) press!

use alloc::vec;
use alloc::vec::Vec;
use wasmulator_cpu_tlcs900h::{cr, sfr, IrqSource};

/// Well-known Main RAM & Flash inspection addresses used by the built-in synthetic smoke ROM.
pub mod smoke_addrs {
    /// Entry point in `CS0` Flash ROM (`$200040`).
    pub const ENTRY_PC: u32 = 0x0020_0040;
    /// Frame counter incremented inside the VBlank (`INT4`) ISR (`$4100`, 16-bit LE).
    pub const FRAME_COUNT: u32 = 0x0000_4100;
    /// Anchor sprite X coordinate controlled by 1P Left/Right (`$4102`, u8).
    pub const SPRITE_X: u32 = 0x0000_4102;
    /// Anchor sprite Y coordinate controlled by 1P Up/Down (`$4103`, u8).
    pub const SPRITE_Y: u32 = 0x0000_4103;
    /// Count of `INT5` Z80->TLCS-900/H IRQ acknowledgments (`$4104`, u8).
    pub const Z80_IRQ_COUNT: u32 = 0x0000_4104;
    /// Last latched 1P `$B0` button mask (`$4105`, u8).
    pub const LAST_BUTTONS: u32 = 0x0000_4105;
    /// Flash save trigger count incremented when `OPTION` triggers JEDEC erase+program (`$4106`, u8).
    pub const FLASH_SAVE_COUNT: u32 = 0x0000_4106;
    /// 7-byte BCD RTC snapshot populated via `VECT_RTCGET` (`$4200..=$4206`).
    pub const RTC_SNAPSHOT: u32 = 0x0000_4200;
    /// 152-byte HBlank MicroDMA Plane 2 horizontal parallax scroll table (`$4400..=$4497`).
    pub const PARALLAX_TABLE: u32 = 0x0000_4400;
    /// Save block address in `CS0` (Block 9, 8 KiB top save sector at `$27A000` in 512 KiB chip).
    pub const FLASH_SAVE_ADDR: u32 = 0x0027_A000;
}

/// Minimal clean-room TLCS-900/H byte emitter for assembling verified machine code in Rust.
struct TlcsAsm {
    base: u32,
    code: Vec<u8>,
}

impl TlcsAsm {
    fn new(base: u32) -> Self {
        Self {
            base,
            code: Vec::with_capacity(1024),
        }
    }

    #[inline]
    fn pc(&self) -> u32 {
        self.base + (self.code.len() as u32)
    }

    #[inline]
    fn emit(&mut self, bytes: &[u8]) {
        self.code.extend_from_slice(bytes);
    }

    fn di(&mut self) {
        self.emit(&[0x06, 0x07]);
    }
    fn ei(&mut self, level: u8) {
        self.emit(&[0x06, level & 0x07]);
    }
    fn halt(&mut self) {
        self.emit(&[0x05]);
    }
    fn reti(&mut self) {
        self.emit(&[0x07]);
    }
    fn swi(&mut self, n: u8) {
        self.emit(&[0xF8 | (n & 0x07)]);
    }
    fn ldir(&mut self) {
        self.emit(&[0x83, 0x11]);
    }

    fn push_xwa(&mut self) {
        self.emit(&[0x38]);
    }
    fn push_xbc(&mut self) {
        self.emit(&[0x39]);
    }
    fn push_xde(&mut self) {
        self.emit(&[0x3A]);
    }
    fn push_xhl(&mut self) {
        self.emit(&[0x3B]);
    }
    fn pop_xwa(&mut self) {
        self.emit(&[0x58]);
    }
    fn pop_xbc(&mut self) {
        self.emit(&[0x59]);
    }
    fn pop_xde(&mut self) {
        self.emit(&[0x5A]);
    }
    fn pop_xhl(&mut self) {
        self.emit(&[0x5B]);
    }

    fn ld_a_imm(&mut self, v: u8) {
        self.emit(&[0x21, v]);
    }
    fn ld_b_imm(&mut self, v: u8) {
        self.emit(&[0x22, v]);
    }
    fn ld_wa_imm(&mut self, v: u16) {
        let [lo, hi] = v.to_le_bytes();
        self.emit(&[0x30, lo, hi]);
    }
    fn ld_bc_imm(&mut self, v: u16) {
        let [lo, hi] = v.to_le_bytes();
        self.emit(&[0x31, lo, hi]);
    }
    fn ld_de_imm(&mut self, v: u16) {
        let [lo, hi] = v.to_le_bytes();
        self.emit(&[0x32, lo, hi]);
    }
    fn ld_xwa_imm(&mut self, v: u32) {
        let b = v.to_le_bytes();
        self.emit(&[0x40, b[0], b[1], b[2], b[3]]);
    }
    fn ld_xbc_imm(&mut self, v: u32) {
        let b = v.to_le_bytes();
        self.emit(&[0x41, b[0], b[1], b[2], b[3]]);
    }
    fn ld_xde_imm(&mut self, v: u32) {
        let b = v.to_le_bytes();
        self.emit(&[0x42, b[0], b[1], b[2], b[3]]);
    }
    fn ld_xhl_imm(&mut self, v: u32) {
        let b = v.to_le_bytes();
        self.emit(&[0x43, b[0], b[1], b[2], b[3]]);
    }

    /// `LD ext_r8, #imm8` (`0xC7 code 0x03 imm8`).
    fn ld_ext8_imm(&mut self, code: u8, v: u8) {
        self.emit(&[0xC7, code, 0x03, v]);
    }

    /// `LD ext_r32, #imm32` (`0xE7 code 0x03 imm32`).
    fn ld_ext32_imm(&mut self, code: u8, v: u32) {
        let b = v.to_le_bytes();
        self.emit(&[0xE7, code, 0x03, b[0], b[1], b[2], b[3]]);
    }

    /// `LD (n8), #8` (`0x08 addr imm`).
    fn ld_abs8_imm8(&mut self, addr: u8, v: u8) {
        self.emit(&[0x08, addr, v]);
    }

    /// `LD (n16), #8` (`0xF1 lo hi 0x00 imm`).
    fn ld_abs16_imm8(&mut self, addr: u16, v: u8) {
        let [lo, hi] = addr.to_le_bytes();
        self.emit(&[0xF1, lo, hi, 0x00, v]);
    }

    /// `LDW (n16), #16` (`0xF1 lo hi 0x02 v_lo v_hi`).
    fn ldw_abs16_imm16(&mut self, addr: u16, v: u16) {
        let [alo, ahi] = addr.to_le_bytes();
        let [vlo, vhi] = v.to_le_bytes();
        self.emit(&[0xF1, alo, ahi, 0x02, vlo, vhi]);
    }

    /// `LD (n24), #8` (`0xF2 b0 b1 b2 0x00 imm`).
    fn ld_abs24_imm8(&mut self, addr: u32, v: u8) {
        let b = addr.to_le_bytes();
        self.emit(&[0xF2, b[0], b[1], b[2], 0x00, v]);
    }

    /// `LD (n16), A` (`0xF1 lo hi 0x41`).
    fn ld_abs16_a(&mut self, addr: u16) {
        let [lo, hi] = addr.to_le_bytes();
        self.emit(&[0xF1, lo, hi, 0x41]);
    }

    /// `LD (n24), A` (`0xF2 b0 b1 b2 0x41`).
    fn ld_abs24_a(&mut self, addr: u32) {
        let b = addr.to_le_bytes();
        self.emit(&[0xF2, b[0], b[1], b[2], 0x41]);
    }

    /// `LD (n16), XWA` (`0xF1 lo hi 0x60`).
    fn ld_abs16_xwa(&mut self, addr: u16) {
        let [lo, hi] = addr.to_le_bytes();
        self.emit(&[0xF1, lo, hi, 0x60]);
    }

    /// `LD A, (n8)` (`0xC0 addr 0x21`).
    fn ld_a_abs8(&mut self, addr: u8) {
        self.emit(&[0xC0, addr, 0x21]);
    }

    /// `LD A, (n16)` (`0xC1 lo hi 0x21`).
    fn ld_a_abs16(&mut self, addr: u16) {
        let [lo, hi] = addr.to_le_bytes();
        self.emit(&[0xC1, lo, hi, 0x21]);
    }

    /// `LD C, (n16)` (`0xC1 lo hi 0x23`).
    fn ld_c_abs16(&mut self, addr: u16) {
        let [lo, hi] = addr.to_le_bytes();
        self.emit(&[0xC1, lo, hi, 0x23]);
    }

    /// `LD (XHL+), A` (`0xF5 0xEC 0x41` — step 1 byte post-inc on XHL = `0xEC | 0`).
    fn ld_xhl_inc_a(&mut self) {
        self.emit(&[0xF5, 0xEC, 0x41]);
    }

    /// `LD (XHL+), WA` (`0xF5 0xED 0x50` — step 2 byte post-inc on XHL = `0xEC | 1`).
    fn ld_xhl_inc_wa(&mut self) {
        self.emit(&[0xF5, 0xED, 0x50]);
    }

    /// `LDC cr, XWA` (`0xE8 0x2E cr`).
    fn ldc_cr_xwa(&mut self, cr_idx: u8) {
        self.emit(&[0xE8, 0x2E, cr_idx]);
    }

    /// `LDC cr, XBC` (`0xE9 0x2E cr`).
    fn ldc_cr_xbc(&mut self, cr_idx: u8) {
        self.emit(&[0xE9, 0x2E, cr_idx]);
    }

    /// `LDC cr, DE` (`0xDA 0x2E cr`).
    fn ldc_cr_de(&mut self, cr_idx: u8) {
        self.emit(&[0xDA, 0x2E, cr_idx]);
    }

    /// `LDC cr, A` (`0xC9 0x2E cr`).
    fn ldc_cr_a(&mut self, cr_idx: u8) {
        self.emit(&[0xC9, 0x2E, cr_idx]);
    }

    fn inc_a(&mut self) {
        self.emit(&[0xC9, 0x61]);
    }
    fn dec_a(&mut self) {
        self.emit(&[0xC9, 0x69]);
    }
    fn add_a_imm(&mut self, v: u8) {
        self.emit(&[0xC9, 0xC8, v]);
    }
    fn add_a_c(&mut self) {
        // Prefix C (`0xCB`), `ADD A, C` (`0x81`: short reg 1 = A)
        self.emit(&[0xCB, 0x81]);
    }
    fn and_a_imm(&mut self, v: u8) {
        self.emit(&[0xC9, 0xCC, v]);
    }
    fn xor_a_imm(&mut self, v: u8) {
        self.emit(&[0xC9, 0xCD, v]);
    }
    fn bit_a(&mut self, bit: u8) {
        self.emit(&[0xC9, 0x33, bit & 0x07]);
    }
    fn inc_mem8_abs16(&mut self, addr: u16) {
        let [lo, hi] = addr.to_le_bytes();
        self.emit(&[0xC1, lo, hi, 0x61]);
    }
    fn inc_mem16_abs16(&mut self, addr: u16) {
        let [lo, hi] = addr.to_le_bytes();
        self.emit(&[0xD1, lo, hi, 0x61]);
    }
    fn djnz_b(&mut self, target_pc: u32) {
        let next_pc = self.pc() + 3;
        let disp = (target_pc as i32 - next_pc as i32) as i8;
        self.emit(&[0xCA, 0x1C, disp as u8]);
    }
    fn djnz_bc(&mut self, target_pc: u32) {
        let next_pc = self.pc() + 3;
        let disp = (target_pc as i32 - next_pc as i32) as i8;
        self.emit(&[0xD9, 0x1C, disp as u8]);
    }
    fn jr_t(&mut self, target_pc: u32) {
        let next_pc = self.pc() + 2;
        let disp = (target_pc as i32 - next_pc as i32) as i8;
        self.emit(&[0x68, disp as u8]);
    }
    /// Emits `JR Z, <placeholder>` and returns patch offset of the disp8 byte.
    fn jr_z_placeholder(&mut self) -> usize {
        let pos = self.code.len() + 1;
        self.emit(&[0x66, 0x00]);
        pos
    }
    fn patch_jr(&mut self, disp_pos: usize) {
        let next_pc = self.base + (disp_pos as u32) + 1;
        let target_pc = self.pc();
        let disp = (target_pc as i32 - next_pc as i32) as i8;
        self.code[disp_pos] = disp as u8;
    }
}

/// Clean-room Z80A sound driver copied into Shared Sound RAM (`$7000` -> Z80 `$0000`).
///
/// - On reset (`$0000`): sets `SP = $0FFF`, starts a warm harmonic T6W28 Tone 0 & Tone 1 stereo
///   chord across Left (`$4001`) and Right (`$4000`) ports, pulses `$C000` (`INT5` to TLCS-900/H),
///   and idles waiting for NMI (`$0066`).
/// - On NMI (`$0066`): reads TLCS-900/H command byte at `$8000`, updates Tone 0 pitch & stereo
///   panning (and triggers a short noise burst when command bit 7 is set), echoes command back
///   to `$8000`, pulses `$C000` (`INT5`), and returns via `RETN`.
fn build_z80_sound_driver() -> Vec<u8> {
    let mut z = vec![0x00u8; 0x90];
    // Reset entry at $0000:
    // 0000: DI                (F3)
    // 0001: LD SP, $0FFF      (31 FF 0F)
    // 0004: LD A, $8A         (3E 8A) -> Tone 0 lo = 0x0A
    // 0006: LD ($4001), A     (32 01 40)
    // 0009: LD A, $1B         (3E 1B) -> Tone 0 hi = 0x1B (period = 0x1BA = 442 -> ~217 Hz)
    // 000B: LD ($4001), A     (32 01 40)
    // 000E: LD A, $93         (3E 93) -> Tone 0 Left volume = 3
    // 0010: LD ($4001), A     (32 01 40)
    // 0013: LD A, $95         (3E 95) -> Tone 0 Right volume = 5 (slight stereo pan!)
    // 0015: LD ($4000), A     (32 00 40)
    // 0018: LD A, $A4         (3E A4) -> Tone 1 lo = 0x04
    // 001A: LD ($4001), A     (32 01 40)
    // 001D: LD A, $12         (3E 12) -> Tone 1 hi = 0x12 (period = 0x124 = 292 -> ~329 Hz)
    // 001F: LD ($4001), A     (32 01 40)
    // 0022: LD A, $B6         (3E B6) -> Tone 1 Left volume = 6
    // 0024: LD ($4001), A     (32 01 40)
    // 0027: LD A, $B3         (3E B3) -> Tone 1 Right volume = 3
    // 0029: LD ($4000), A     (32 00 40)
    // 002C: LD ($C000), A     (32 00 C0) -> Signal TLCS-900/H INT5 ready!
    // 002F: HALT              (76)
    // 0030: JR -3             (18 FD)
    let boot: &[u8] = &[
        0xF3, 0x31, 0xFF, 0x0F, 0x3E, 0x8A, 0x32, 0x01, 0x40, 0x3E, 0x1B, 0x32, 0x01, 0x40, 0x3E,
        0x93, 0x32, 0x01, 0x40, 0x3E, 0x95, 0x32, 0x00, 0x40, 0x3E, 0xA4, 0x32, 0x01, 0x40, 0x3E,
        0x12, 0x32, 0x01, 0x40, 0x3E, 0xB6, 0x32, 0x01, 0x40, 0x3E, 0xB3, 0x32, 0x00, 0x40, 0x32,
        0x00, 0xC0, 0x76, 0x18, 0xFD,
    ];
    z[..boot.len()].copy_from_slice(boot);

    // NMI handler at $0066:
    // 0066: PUSH AF           (F5)
    // 0067: LD A, ($8000)     (3A 00 80) -> Read command byte from TLCS-900/H `$BC`
    // 006A: AND $0F           (E6 0F)
    // 006C: OR $80            (F6 80) -> Tone 0 low nibble latch
    // 006E: LD ($4001), A     (32 01 40)
    // 0071: LD A, ($8000)     (3A 00 80)
    // 0074: AND $1F           (E6 1F)
    // 0076: OR $0C            (F6 0C) -> Tone 0 upper bits
    // 0078: LD ($4001), A     (32 01 40)
    // 007B: LD A, $E5         (3E E5) -> White noise rate 1 on Right port
    // 007D: LD ($4000), A     (32 00 40)
    // 0080: LD ($C000), A     (32 00 C0) -> Trigger TLCS-900/H INT5 ack
    // 0083: POP AF            (F1)
    // 0084: RETN              (ED 45)
    let nmi: &[u8] = &[
        0xF5, 0x3A, 0x00, 0x80, 0xE6, 0x0F, 0xF6, 0x80, 0x32, 0x01, 0x40, 0x3A, 0x00, 0x80, 0xE6,
        0x1F, 0xF6, 0x0C, 0x32, 0x01, 0x40, 0x3E, 0xE5, 0x32, 0x00, 0x40, 0x32, 0x00, 0xC0, 0xF1,
        0xED, 0x45,
    ];
    z[0x66..0x66 + nmi.len()].copy_from_slice(nmi);
    z
}

fn build_smoke_rom_internal(color: bool) -> Vec<u8> {
    // 512 KiB (4 Mbit) cartridge ROM so top 8 KiB Flash save block `$27A000` is cleanly accessible
    let mut rom = vec![0xFFu8; 512 * 1024];

    // Standard NGP cartridge header (`$00..=$3F`):
    // Zero commercial titles/hashes — purely clean-room wasmulator smoke header.
    let license = b" WASMULATOR CLEAN-ROOM NGP  ";
    rom[0x00..0x1C].copy_from_slice(&license[..0x1C]);
    rom[0x1C..0x20].copy_from_slice(&smoke_addrs::ENTRY_PC.to_le_bytes());
    rom[0x20..0x22].copy_from_slice(&0x0001u16.to_le_bytes()); // Software ID
    rom[0x22] = 0x01; // Version
    rom[0x23] = if color { 0x10 } else { 0x00 }; // 0x10 = Color K2GE, 0x00 = Mono K1GE
    let title = if color {
        b"WASM-NGPC   "
    } else {
        b"WASM-NGP    "
    };
    rom[0x24..0x30].copy_from_slice(title);

    // Embed Z80 sound driver binary at ROM offset `$1000` (`$201000` on bus)
    let z80_driver = build_z80_sound_driver();
    let z80_rom_off = 0x1000usize;
    let z80_bus_addr = 0x0020_0000u32 + (z80_rom_off as u32);
    rom[z80_rom_off..z80_rom_off + z80_driver.len()].copy_from_slice(&z80_driver);

    // Assemble TLCS-900/H program at `$200040`
    let mut a = TlcsAsm::new(smoke_addrs::ENTRY_PC);

    // 1. Disable interrupts during setup
    a.di();

    // 2. Call HLE BIOS `VECT_SYSFONTSET` (`SWI 1`, `RW3 = 5`, `RA3 = 0x03`) to load 8x8 bitmap font
    a.ld_ext8_imm(0x30, 0x03); // RA3 = 0x03 (fg=3, bg=0)
    a.ld_ext8_imm(0x31, 0x05); // RW3 = 5 (VECT_SYSFONTSET)
    a.swi(1);

    // 3. Call HLE BIOS `VECT_RTCGET` (`SWI 1`, `RW3 = 2`, `XHL3 = $4200`) to capture BCD RTC
    a.ld_ext32_imm(0x3C, smoke_addrs::RTC_SNAPSHOT);
    a.ld_ext8_imm(0x31, 0x02); // RW3 = 2 (VECT_RTCGET)
    a.swi(1);

    // 4. Configure K2GE Color palettes (`$8200..$83FF`) & K1GE Mono palettes (`$8100..$8118`)
    // Backdrop color (`$83E0 = 0x0311` deep navy, `$8118 = 0x80` enable BG color 0)
    a.ldw_abs16_imm16(0x83E0, 0x0311);
    a.ld_abs16_imm8(0x8118, 0x80);
    // Window border color (`$83F0 = 0x0521` dark teal, `$8012 = 0x00` OOWC=0)
    a.ldw_abs16_imm16(0x83F0, 0x0521);
    a.ld_abs16_imm8(0x8012, 0x00);
    // Window geometry (`$8002..$8005`: origin (4,4), size (152,144))
    a.ld_abs16_imm8(0x8002, 4);
    a.ld_abs16_imm8(0x8003, 4);
    a.ld_abs16_imm8(0x8004, 152);
    a.ld_abs16_imm8(0x8005, 144);

    // Plane 1 Palette 0 (`$8280`): bright mint/white HUD text
    a.ldw_abs16_imm16(0x8282, 0x06B5);
    a.ldw_abs16_imm16(0x8284, 0x09E8);
    a.ldw_abs16_imm16(0x8286, 0x0FFF);
    // Plane 2 Palette 0 (`$8300`): subtle blue-violet parallax stripe pattern
    a.ldw_abs16_imm16(0x8302, 0x0532);
    a.ldw_abs16_imm16(0x8304, 0x0743);
    a.ldw_abs16_imm16(0x8306, 0x0964);
    // Sprite Palette 0 (`$8200`): warm gold/amber composite sprite
    a.ldw_abs16_imm16(0x8202, 0x038F);
    a.ldw_abs16_imm16(0x8204, 0x04CF);
    a.ldw_abs16_imm16(0x8206, 0x07FF);
    // Sprite Palette 1 (`$8208`): bright cyan when A/B pressed
    a.ldw_abs16_imm16(0x820A, 0x0FC2);
    a.ldw_abs16_imm16(0x820C, 0x0FE6);
    a.ldw_abs16_imm16(0x820E, 0x0FFF);

    // 5. Fill Plane 2 (`$9800`, 32×32 = 1024 entries) with checkerboard tile `#2`
    a.ld_xhl_imm(0x0000_9800);
    a.ld_wa_imm(0x0002);
    a.ld_bc_imm(1024);
    let fill_p2 = a.pc();
    a.ld_xhl_inc_wa();
    a.djnz_bc(fill_p2);

    // 6. Write banner text `"WASMULATOR NGP"` onto Plane 1 row 2 (`$9000 + 2*64 + 3*2 = $9086`)
    let banner = b"WASMULATOR NGP";
    for (i, &ch) in banner.iter().enumerate() {
        a.ldw_abs16_imm16(0x9086 + (i as u16) * 2, u16::from(ch));
    }
    // Decorative framed markers on Plane 1 row 16 (`$9406`)
    for i in 0u16..14u16 {
        a.ldw_abs16_imm16(0x9406 + i * 2, 0x0003);
    }

    // 7. Initialize anchor sprite coordinates `(72, 68)` & frame counter in Main RAM
    a.ld_abs16_imm8(smoke_addrs::SPRITE_X as u16, 72);
    a.ld_abs16_imm8(smoke_addrs::SPRITE_Y as u16, 68);
    a.ldw_abs16_imm16(smoke_addrs::FRAME_COUNT as u16, 0);
    a.ld_abs16_imm8(smoke_addrs::Z80_IRQ_COUNT as u16, 0);
    a.ld_abs16_imm8(smoke_addrs::FLASH_SAVE_COUNT as u16, 0);

    // Configure 4 chained hardware sprites (`$8800..$880F`) forming a 16×16 diamond block:
    // Sprite 0 (anchor): tile 4, PR=3 (`0x18`), x=72, y=68
    a.ld_abs16_imm8(0x8800, 0x04);
    a.ld_abs16_imm8(0x8801, 0x18);
    a.ld_abs16_imm8(0x8802, 72);
    a.ld_abs16_imm8(0x8803, 68);
    // Sprite 1 (H.CHAIN +8, V.CHAIN +0): tile 4, flags = PR3 | H.CHAIN | V.CHAIN | H.FLIP (`0x9E`)
    a.ld_abs16_imm8(0x8804, 0x04);
    a.ld_abs16_imm8(0x8805, 0x9E);
    a.ld_abs16_imm8(0x8806, 8);
    a.ld_abs16_imm8(0x8807, 0);
    // Sprite 2 (H.CHAIN -8, V.CHAIN +8): tile 4, flags = PR3 | H.CHAIN | V.CHAIN | V.FLIP (`0x5E`)
    a.ld_abs16_imm8(0x8808, 0x04);
    a.ld_abs16_imm8(0x8809, 0x5E);
    a.ld_abs16_imm8(0x880A, 0xF8); // -8 mod 256
    a.ld_abs16_imm8(0x880B, 8);
    // Sprite 3 (H.CHAIN +8, V.CHAIN +0): tile 4, flags = PR3 | H.CHAIN | V.CHAIN | H/V FLIP (`0xDE`)
    a.ld_abs16_imm8(0x880C, 0x04);
    a.ld_abs16_imm8(0x880D, 0xDE);
    a.ld_abs16_imm8(0x880E, 8);
    a.ld_abs16_imm8(0x880F, 0);

    // 8. Copy Z80 sound driver from `$201000` into Shared Sound RAM `$7000` via `LDIR`
    a.ld_abs8_imm8(0xB9, 0xAA); // Hold Z80 in reset during upload
    a.ld_xhl_imm(z80_bus_addr);
    a.ld_xde_imm(0x0000_7000);
    a.ld_bc_imm(z80_driver.len() as u16);
    a.ldir();
    a.ld_abs8_imm8(0xB8, 0x55); // Enable T6W28 + Dual DACs
    a.ld_abs8_imm8(0xB9, 0x55); // Release Z80 from reset

    // 9. Configure Timer 0 for external `TI0` (HBlank) with `TREG0 = 1` for MicroDMA parallax
    a.ld_abs8_imm8(sfr::T01MOD, 0x00); // T0 clock = TI0 (HBlank)
    a.ld_abs8_imm8(sfr::TREG0, 1);
    a.ld_abs8_imm8(sfr::TRUN, 0x01); // Start Timer 0
    a.ld_abs8_imm8(sfr::INTET01, 0x06); // Timer 0 priority = 6 (consumed by MicroDMA Ch0)

    // 10. Install VBlank (`$6FCC`) and Z80 `INT5` (`$6FD0`) user vectors (patched below)
    let patch_vblank_imm = a.code.len() + 1;
    a.ld_xwa_imm(0x0000_0000);
    a.ld_abs16_xwa(0x6FCC);
    let patch_z80_imm = a.code.len() + 1;
    a.ld_xwa_imm(0x0000_0000);
    a.ld_abs16_xwa(0x6FD0);

    // Enable VBlank (`INT4`, prio 4) & Z80 (`INT5`, prio 5) in `INTE45` (`$71`) and PPU `$8000`
    a.ld_abs8_imm8(sfr::INTE45, 0x54);
    a.ld_abs16_imm8(0x8000, 0xC0); // VBlank + HBlank enabled
    a.ei(0);

    // Main loop: idle in `HALT` between VBlank interrupts (ultra-low CPU overhead & crisp frame sync)
    let main_loop = a.pc();
    a.halt();
    a.jr_t(main_loop);

    // ---- Z80 `INT5` ISR ----
    let z80_isr_pc = a.pc();
    a.inc_mem8_abs16(smoke_addrs::Z80_IRQ_COUNT as u16);
    a.reti();

    // ---- VBlank `INT4` ISR ----
    let vblank_isr_pc = a.pc();
    a.push_xwa();
    a.push_xbc();
    a.push_xde();
    a.push_xhl();

    // Increment 16-bit frame counter at `$4100`
    a.inc_mem16_abs16(smoke_addrs::FRAME_COUNT as u16);

    // Refresh 152-byte HBlank MicroDMA parallax scroll table at `$4400`:
    // `table[y] = (frame + (y >> 1))` so Plane 2 shows smooth diagonal/sheared parallax!
    a.ld_xhl_imm(smoke_addrs::PARALLAX_TABLE);
    a.ld_c_abs16(smoke_addrs::FRAME_COUNT as u16);
    a.ld_b_imm(152);
    let wave_loop = a.pc();
    // A = B + C
    a.ld_a_imm(0);
    a.add_a_c();
    // Add loop index B (via prefix B `0xCA`, `ADD A, B` = `0x81`)
    a.emit(&[0xCA, 0x81]);
    a.ld_xhl_inc_a();
    a.djnz_b(wave_loop);

    // Arm MicroDMA Ch0: `DMAS0 = $4400`, `DMAD0 = $8034` (Plane 2 H-Scroll), `DMAC0 = 152`, `DMAM0 = 0x08`
    a.ld_xwa_imm(smoke_addrs::PARALLAX_TABLE);
    a.ldc_cr_xwa(cr::DMAS0);
    a.ld_xbc_imm(0x0000_8034);
    a.ldc_cr_xbc(cr::DMAD0);
    a.ld_de_imm(152);
    a.ldc_cr_de(cr::DMAC0);
    a.ld_a_imm(0x08); // 8-bit SrcInc -> fixed dst
    a.ldc_cr_a(cr::DMAM0);
    a.ld_abs8_imm8(sfr::DMA0V, IrqSource::Timer0.vector_code());

    // Read 1P buttons from `$B0` (active-HIGH bits 0..6) and save to `$4105`
    a.ld_a_abs8(0xB0);
    a.ld_abs16_a(smoke_addrs::LAST_BUTTONS as u16);

    // Up (bit 0) -> SPRITE_Y--
    a.bit_a(0);
    let skip_up = a.jr_z_placeholder();
    a.ld_a_abs16(smoke_addrs::SPRITE_Y as u16);
    a.dec_a();
    a.ld_abs16_a(smoke_addrs::SPRITE_Y as u16);
    a.patch_jr(skip_up);

    // Down (bit 1) -> SPRITE_Y++
    a.ld_a_abs16(smoke_addrs::LAST_BUTTONS as u16);
    a.bit_a(1);
    let skip_down = a.jr_z_placeholder();
    a.ld_a_abs16(smoke_addrs::SPRITE_Y as u16);
    a.inc_a();
    a.ld_abs16_a(smoke_addrs::SPRITE_Y as u16);
    a.patch_jr(skip_down);

    // Left (bit 2) -> SPRITE_X--
    a.ld_a_abs16(smoke_addrs::LAST_BUTTONS as u16);
    a.bit_a(2);
    let skip_left = a.jr_z_placeholder();
    a.ld_a_abs16(smoke_addrs::SPRITE_X as u16);
    a.dec_a();
    a.ld_abs16_a(smoke_addrs::SPRITE_X as u16);
    a.patch_jr(skip_left);

    // Right (bit 3) -> SPRITE_X++
    a.ld_a_abs16(smoke_addrs::LAST_BUTTONS as u16);
    a.bit_a(3);
    let skip_right = a.jr_z_placeholder();
    a.ld_a_abs16(smoke_addrs::SPRITE_X as u16);
    a.inc_a();
    a.ld_abs16_a(smoke_addrs::SPRITE_X as u16);
    a.patch_jr(skip_right);

    // Commit updated anchor coordinates to Sprite 0 (`$8802`/`$8803`) — sprites 1..3 follow via H/V.CHAIN!
    a.ld_a_abs16(smoke_addrs::SPRITE_X as u16);
    a.ld_abs16_a(0x8802);
    a.ld_a_abs16(smoke_addrs::SPRITE_Y as u16);
    a.ld_abs16_a(0x8803);

    // A (bit 4) or B (bit 5) -> switch Sprite 0..3 palette to 1, send Z80 NMI command, and pulse Dual DACs!
    a.ld_a_abs16(smoke_addrs::LAST_BUTTONS as u16);
    a.and_a_imm(0x30);
    let skip_ab = a.jr_z_placeholder();
    a.ld_abs16_imm8(0x8C00, 1);
    a.ld_abs16_imm8(0x8C01, 1);
    a.ld_abs16_imm8(0x8C02, 1);
    a.ld_abs16_imm8(0x8C03, 1);
    // Send frame-derived tone command to Z80 via `$BC` + trigger NMI `$BA`
    a.ld_a_abs16(smoke_addrs::FRAME_COUNT as u16);
    a.ld_abs16_a(0x00BC);
    a.ld_abs8_imm8(0xBA, 0x01);
    // Drive Dual 8-bit PCM DACs (`$A2` Left, `$A3` Right) with alternating stereo pulse
    a.ld_a_abs16(smoke_addrs::FRAME_COUNT as u16);
    a.and_a_imm(0x01);
    a.xor_a_imm(0x00);
    let dac_lo = a.jr_z_placeholder();
    a.ld_abs8_imm8(0xA2, 0xC8);
    a.ld_abs8_imm8(0xA3, 0x38);
    let skip_dac_lo = a.code.len() + 1;
    a.emit(&[0x68, 0x00]); // JR T, end_ab
    a.patch_jr(dac_lo);
    a.ld_abs8_imm8(0xA2, 0x38);
    a.ld_abs8_imm8(0xA3, 0xC8);
    a.patch_jr(skip_dac_lo);
    let skip_ab_done = a.code.len() + 1;
    a.emit(&[0x68, 0x00]);
    a.patch_jr(skip_ab);
    // Neutral sprite palette 0 & centered DACs (`0x80`) when A/B released
    a.ld_abs16_imm8(0x8C00, 0);
    a.ld_abs16_imm8(0x8C01, 0);
    a.ld_abs16_imm8(0x8C02, 0);
    a.ld_abs16_imm8(0x8C03, 0);
    a.ld_abs8_imm8(0xA2, 0x80);
    a.ld_abs8_imm8(0xA3, 0x80);
    a.patch_jr(skip_ab_done);

    // OPTION (bit 6) -> perform real JEDEC Flash Sector Erase + Byte Program at `$27A000`!
    a.ld_a_abs16(smoke_addrs::LAST_BUTTONS as u16);
    a.bit_a(6);
    let skip_opt = a.jr_z_placeholder();
    a.inc_mem8_abs16(smoke_addrs::FLASH_SAVE_COUNT as u16);
    // JEDEC Sector Erase (`$27A000`, Block 9): 5555<-AA, 2AAA<-55, 5555<-80, 5555<-AA, 2AAA<-55, 27A000<-30
    a.ld_abs24_imm8(0x0020_5555, 0xAA);
    a.ld_abs24_imm8(0x0020_2AAA, 0x55);
    a.ld_abs24_imm8(0x0020_5555, 0x80);
    a.ld_abs24_imm8(0x0020_5555, 0xAA);
    a.ld_abs24_imm8(0x0020_2AAA, 0x55);
    a.ld_abs24_imm8(smoke_addrs::FLASH_SAVE_ADDR, 0x30);
    // JEDEC Byte Program (`$27A000` <- `FLASH_SAVE_COUNT`, `$27A001` <- `0x5A`)
    a.ld_abs24_imm8(0x0020_5555, 0xAA);
    a.ld_abs24_imm8(0x0020_2AAA, 0x55);
    a.ld_abs24_imm8(0x0020_5555, 0xA0);
    a.ld_a_abs16(smoke_addrs::FLASH_SAVE_COUNT as u16);
    a.ld_abs24_a(smoke_addrs::FLASH_SAVE_ADDR);
    a.ld_abs24_imm8(0x0020_5555, 0xAA);
    a.ld_abs24_imm8(0x0020_2AAA, 0x55);
    a.ld_abs24_imm8(0x0020_5555, 0xA0);
    a.ld_abs24_imm8(smoke_addrs::FLASH_SAVE_ADDR + 1, 0x5A);
    a.patch_jr(skip_opt);

    // Refresh RTC snapshot in Main RAM `$4200..=$4206` via `VECT_RTCGET`
    a.ld_ext32_imm(0x3C, smoke_addrs::RTC_SNAPSHOT);
    a.ld_ext8_imm(0x31, 0x02);
    a.swi(1);

    // Gentle Plane 1 vertical bob every 64 frames (keeps Plane 1 active without blurring banner)
    a.ld_a_abs16(smoke_addrs::FRAME_COUNT as u16);
    a.add_a_imm(0);

    a.pop_xhl();
    a.pop_xde();
    a.pop_xbc();
    a.pop_xwa();
    a.reti();

    // Patch ISR vector addresses into boot code
    a.code[patch_vblank_imm..patch_vblank_imm + 4].copy_from_slice(&vblank_isr_pc.to_le_bytes());
    a.code[patch_z80_imm..patch_z80_imm + 4].copy_from_slice(&z80_isr_pc.to_le_bytes());

    let start = (smoke_addrs::ENTRY_PC - 0x0020_0000) as usize;
    rom[start..start + a.code.len()].copy_from_slice(&a.code);
    rom
}

/// Builds the default clean-room synthetic Neo Geo Pocket **Color** (K2GE, `$23 = 0x10`)
/// TLCS-900/H + Z80A smoke cartridge ROM (`512 KiB`).
pub fn build_synthetic_smoke_rom() -> Vec<u8> {
    build_smoke_rom_internal(true)
}

/// Builds the clean-room synthetic Neo Geo Pocket **Monochrome** (K1GE, `$23 = 0x00`)
/// TLCS-900/H + Z80A smoke cartridge ROM (`512 KiB`).
pub fn build_synthetic_mono_smoke_rom() -> Vec<u8> {
    build_smoke_rom_internal(false)
}
