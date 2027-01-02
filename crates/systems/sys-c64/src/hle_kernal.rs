// SPDX-License-Identifier: MIT
//! 100% clean-room HLE Commodore 64 Kernal (`$E000..=$FFFF`, 8 KiB) and BASIC (`$A000..=$BFFF`,
//! 8 KiB) ROM builders and runtime trap handlers.
//!
//! Zero proprietary Commodore Kernal or Microsoft BASIC bytes are embedded anywhere.
//! - Provides exact canonical Kernal Jump Table entries (`$FF81..=$FFF3`), hardware interrupt
//!   vectors (`$FFFA` NMI, `$FFFC` RESET, `$FFFE` IRQ), standard RAM IRQ/NMI vectors
//!   (`$0314/$0315`, `$0318/$0319`, `$EA31`, `$EA81`, `$FE47`), and BASIC warm-start `$A474`.
//! - Supports `CHROUT` (`$FFD2`), `GETIN` (`$FFE4`), `CHRIN` (`$FFCF`), `SETLFS` (`$FFBA`),
//!   `SETNAM` (`$FFBD`), `LOAD` (`$FFD5` — `.d64` device 8 & `.t64` device 1), `SAVE` (`$FFD8` —
//!   writable `.d64` device 8), `OPEN`/`CLOSE`/`CHKIN`/`CHKOUT`/`CLRCHN`/`READST`, `RDTIM`/
//!   `SETTIM`/`UDTIM`, `STOP`, `PLOT`, `SCREEN`, `IOBASE`, `MEMTOP`/`MEMBOT`, and `SCNKEY`.
//! - Seamlessly disabled whenever local optional BYO `"c64-kernal"` / `"c64-basic"` ROMs are mounted!

use wasmulator_cpu_6502::{flags as cpu_flags, Cpu6502};

use crate::cia::reg as cia_reg;
use crate::petscii_font::ascii_to_screen_code;
use crate::vic2::reg as vic_reg;

/// Size of the C64 Kernal ROM (`8 KiB`, `$E000..=$FFFF`).
pub const KERNAL_ROM_BYTES: usize = 8192;
/// Size of the C64 BASIC ROM (`8 KiB`, `$A000..=$BFFF`).
pub const BASIC_ROM_BYTES: usize = 8192;

/// Clean-room HLE trap addresses inside the HLE Kernal `$F000..=$F0FF` page.
/// Each address holds a single `RTS` (`0x60`) instruction; the machine intercepts `cpu.pc`
/// immediately before stepping when HLE Kernal is mapped in PLA.
pub mod hle_trap {
    pub const RESET_BOOT: u16 = 0xF000;
    pub const SCINIT: u16 = 0xF002;
    pub const IOINIT: u16 = 0xF004;
    pub const RAMTAS: u16 = 0xF006;
    pub const RESTOR: u16 = 0xF008;
    pub const VECTOR: u16 = 0xF00A;
    pub const SETMSG: u16 = 0xF00C;
    pub const SECOND: u16 = 0xF00E;
    pub const TKSA: u16 = 0xF010;
    pub const MEMTOP: u16 = 0xF012;
    pub const MEMBOT: u16 = 0xF014;
    pub const SCNKEY: u16 = 0xF016;
    pub const SETTMO: u16 = 0xF018;
    pub const ACPTR: u16 = 0xF01A;
    pub const CIOUT: u16 = 0xF01C;
    pub const UNTLK: u16 = 0xF01E;
    pub const UNLSN: u16 = 0xF020;
    pub const LISTEN: u16 = 0xF022;
    pub const TALK: u16 = 0xF024;
    pub const READST: u16 = 0xF026;
    pub const SETLFS: u16 = 0xF028;
    pub const SETNAM: u16 = 0xF02A;
    pub const OPEN: u16 = 0xF02C;
    pub const CLOSE: u16 = 0xF02E;
    pub const CHKIN: u16 = 0xF030;
    pub const CHKOUT: u16 = 0xF032;
    pub const CLRCHN: u16 = 0xF034;
    pub const CHRIN: u16 = 0xF036;
    pub const CHROUT: u16 = 0xF038;
    pub const LOAD: u16 = 0xF03A;
    pub const SAVE: u16 = 0xF03C;
    pub const SETTIM: u16 = 0xF03E;
    pub const RDTIM: u16 = 0xF040;
    pub const STOP: u16 = 0xF042;
    pub const GETIN: u16 = 0xF044;
    pub const CLALL: u16 = 0xF046;
    pub const UDTIM: u16 = 0xF048;
    pub const SCREEN: u16 = 0xF04A;
    pub const PLOT: u16 = 0xF04C;
    pub const IOBASE: u16 = 0xF04E;
    pub const IRQ_DEFAULT: u16 = 0xF050;
    pub const NMI_DEFAULT: u16 = 0xF052;
    pub const READY_IDLE: u16 = 0xF060;
}

/// Builds the 8 KiB clean-room HLE BASIC ROM (`$A000..=$BFFF`).
pub fn build_hle_basic_rom() -> [u8; BASIC_ROM_BYTES] {
    let mut rom = [0x60u8; BASIC_ROM_BYTES]; // Default RTS
                                             // BASIC cold start vector at $A000 -> $E394 (JMP $F060 idle)
    rom[0x0000] = 0x74;
    rom[0x0001] = 0xA4;
    // BASIC warm start at $A474 -> JMP $F060 (HLE READY idle loop)
    let warm = 0x0474usize;
    rom[warm] = 0x4C;
    rom[warm + 1] = (hle_trap::READY_IDLE & 0xFF) as u8;
    rom[warm + 2] = (hle_trap::READY_IDLE >> 8) as u8;
    rom
}

/// Builds the 8 KiB clean-room HLE Kernal ROM (`$E000..=$FFFF`).
pub fn build_hle_kernal_rom() -> [u8; KERNAL_ROM_BYTES] {
    let mut rom = [0xEAu8; KERNAL_ROM_BYTES];

    let put_jmp = |rom: &mut [u8; KERNAL_ROM_BYTES], addr: u16, target: u16| {
        let off = usize::from(addr - 0xE000);
        rom[off] = 0x4C;
        rom[off + 1] = (target & 0xFF) as u8;
        rom[off + 2] = (target >> 8) as u8;
    };

    // Fill trap page `$F000..=$F05F` with `RTS` (`0x60`) so each HLE call returns cleanly after interception
    rom[0x1000..0x1060].fill(0x60);

    // `$F000` (RESET_BOOT) runs HLE boot setup, then falls through to `$F001: JMP $F060`
    rom[0x1000] = 0xEA; // NOP (intercepted as RESET_BOOT before execution; may redirect PC!)
    rom[0x1001] = 0x58; // CLI
    put_jmp(&mut rom, 0xF002 + 0x5E, hle_trap::READY_IDLE); // $F060 -> self loop

    // `$F060` READY_IDLE loop: `NOP; JMP $F060` (runs with IRQs enabled for interactive editor/timers)
    rom[0x1060] = 0xEA; // NOP
    rom[0x1061] = 0x4C; // JMP $F060
    rom[0x1062] = 0x60;
    rom[0x1063] = 0xF0;

    // Standard C64 Hardware IRQ dispatcher at `$FF48`:
    //   PHA; TXA; PHA; TYA; PHA; TSX; LDA $0104,X; AND #$10; BEQ irq_vec; JMP ($0316); irq_vec: JMP ($0314)
    let irq_stub: &[u8] = &[
        0x48, // PHA
        0x8A, // TXA
        0x48, // PHA
        0x98, // TYA
        0x48, // PHA
        0xBA, // TSX
        0xBD, 0x04, 0x01, // LDA $0104,X
        0x29, 0x10, // AND #$10 (BRK?)
        0xF0, 0x03, // BEQ +3
        0x6C, 0x16, 0x03, // JMP ($0316) CBINV
        0x6C, 0x14, 0x03, // JMP ($0314) CINV
    ];
    let irq_off = usize::from(0xFF48u16 - 0xE000);
    rom[irq_off..irq_off + irq_stub.len()].copy_from_slice(irq_stub);

    // Standard C64 default IRQ handler at `$EA31`: JSR $F050 (HLE jiffy/CIA1 ack); JMP $EA81
    let ea31 = usize::from(0xEA31u16 - 0xE000);
    rom[ea31] = 0x20; // JSR $F050
    rom[ea31 + 1] = (hle_trap::IRQ_DEFAULT & 0xFF) as u8;
    rom[ea31 + 2] = (hle_trap::IRQ_DEFAULT >> 8) as u8;
    rom[ea31 + 3] = 0x4C; // JMP $EA81
    rom[ea31 + 4] = 0x81;
    rom[ea31 + 5] = 0xEA;

    // Standard C64 IRQ epilogue at `$EA81`: PLA; TAY; PLA; TAX; PLA; RTI
    let ea81 = usize::from(0xEA81u16 - 0xE000);
    rom[ea81..ea81 + 6].copy_from_slice(&[0x68, 0xA8, 0x68, 0xAA, 0x68, 0x40]);

    // Standard C64 Hardware NMI dispatcher at `$FE43`: SEI; JMP ($0318)
    let fe43 = usize::from(0xFE43u16 - 0xE000);
    rom[fe43..fe43 + 4].copy_from_slice(&[0x78, 0x6C, 0x18, 0x03]);

    // Default NMI handler at `$FE47`: PHA; TXA; PHA; TYA; PHA; JSR $F052; JMP $EA81
    let fe47 = usize::from(0xFE47u16 - 0xE000);
    rom[fe47..fe47 + 11].copy_from_slice(&[
        0x48,
        0x8A,
        0x48,
        0x98,
        0x48,
        0x20,
        (hle_trap::NMI_DEFAULT & 0xFF) as u8,
        (hle_trap::NMI_DEFAULT >> 8) as u8,
        0x4C,
        0x81,
        0xEA,
    ]);

    // Default BRK handler (`CBINV` `$0316/$0317 = $FE66`): restore regs and RTI via `$EA81`
    // so `BRK` never slides through NOPs back into `$FF48` and overflows the stack.
    put_jmp(&mut rom, 0xFE66, 0xEA81);

    // Hardware RESET entry at `$FCE2`: SEI; CLD; LDX #$FF; TXS; JMP $F000
    let fce2 = usize::from(0xFCE2u16 - 0xE000);
    rom[fce2..fce2 + 8].copy_from_slice(&[
        0x78,
        0xD8,
        0xA2,
        0xFF,
        0x9A,
        0x4C,
        (hle_trap::RESET_BOOT & 0xFF) as u8,
        (hle_trap::RESET_BOOT >> 8) as u8,
    ]);

    // Canonical C64 Kernal Jump Table (`$FF81..=$FFF3`)
    let table: &[(u16, u16)] = &[
        (0xFF81, hle_trap::SCINIT),
        (0xFF84, hle_trap::IOINIT),
        (0xFF87, hle_trap::RAMTAS),
        (0xFF8A, hle_trap::RESTOR),
        (0xFF8D, hle_trap::VECTOR),
        (0xFF90, hle_trap::SETMSG),
        (0xFF93, hle_trap::SECOND),
        (0xFF96, hle_trap::TKSA),
        (0xFF99, hle_trap::MEMTOP),
        (0xFF9C, hle_trap::MEMBOT),
        (0xFF9F, hle_trap::SCNKEY),
        (0xFFA2, hle_trap::SETTMO),
        (0xFFA5, hle_trap::ACPTR),
        (0xFFA8, hle_trap::CIOUT),
        (0xFFAB, hle_trap::UNTLK),
        (0xFFAE, hle_trap::UNLSN),
        (0xFFB1, hle_trap::LISTEN),
        (0xFFB4, hle_trap::TALK),
        (0xFFB7, hle_trap::READST),
        (0xFFBA, hle_trap::SETLFS),
        (0xFFBD, hle_trap::SETNAM),
        (0xFFC0, hle_trap::OPEN),
        (0xFFC3, hle_trap::CLOSE),
        (0xFFC6, hle_trap::CHKIN),
        (0xFFC9, hle_trap::CHKOUT),
        (0xFFCC, hle_trap::CLRCHN),
        (0xFFCF, hle_trap::CHRIN),
        (0xFFD2, hle_trap::CHROUT),
        (0xFFD5, hle_trap::LOAD),
        (0xFFD8, hle_trap::SAVE),
        (0xFFDB, hle_trap::SETTIM),
        (0xFFDE, hle_trap::RDTIM),
        (0xFFE1, hle_trap::STOP),
        (0xFFE4, hle_trap::GETIN),
        (0xFFE7, hle_trap::CLALL),
        (0xFFEA, hle_trap::UDTIM),
        (0xFFED, hle_trap::SCREEN),
        (0xFFF0, hle_trap::PLOT),
        (0xFFF3, hle_trap::IOBASE),
    ];
    for &(entry, target) in table {
        put_jmp(&mut rom, entry, target);
    }

    // Hardware 6510 Vectors (`$FFFA` NMI, `$FFFC` RESET, `$FFFE` IRQ)
    rom[0x1FFA] = 0x43;
    rom[0x1FFB] = 0xFE; // NMI -> $FE43
    rom[0x1FFC] = 0xE2;
    rom[0x1FFD] = 0xFC; // RESET -> $FCE2
    rom[0x1FFE] = 0x48;
    rom[0x1FFF] = 0xFF; // IRQ -> $FF48

    rom
}

/// Writes an ASCII string onto the C64 default 40×25 text screen (`$0400`) & Color RAM (`$D800`).
pub fn write_screen_text(
    ram: &mut [u8; 65536],
    color_ram: &mut [u8; 1024],
    row: usize,
    col: usize,
    text: &str,
    color: u8,
) {
    if row >= 25 {
        return;
    }
    for (i, &b) in text.as_bytes().iter().enumerate() {
        let c = col + i;
        if c >= 40 {
            break;
        }
        let off = row * 40 + c;
        ram[0x0400 + off] = ascii_to_screen_code(b);
        color_ram[off] = color & 0x0F;
    }
}

/// Clears the 40×25 text screen (`$0400..=$07E7`) and initializes Color RAM (`$D800..=$DBE7`).
pub fn clear_screen(ram: &mut [u8; 65536], color_ram: &mut [u8; 1024], color: u8) {
    ram[0x0400..0x07E8].fill(0x20);
    color_ram[..1000].fill(color & 0x0F);
    ram[0xD3] = 0; // Cursor col
    ram[0xD6] = 0; // Cursor row
    ram[0x0286] = color & 0x0F; // Current text color
}

/// Standard C64 Kernal `CHROUT` (`$FFD2`) screen output implementation in zero-ROM HLE mode.
pub fn hle_chrout(ram: &mut [u8; 65536], color_ram: &mut [u8; 1024], ch: u8) {
    let mut col = usize::from(ram[0xD3]).min(39);
    let mut row = usize::from(ram[0xD6]).min(24);
    let color = ram[0x0286] & 0x0F;

    match ch {
        0x0D => {
            col = 0;
            row += 1;
        }
        0x11 => {
            // Cursor down
            row = (row + 1).min(24);
        }
        0x13 => {
            // Home
            col = 0;
            row = 0;
        }
        0x93 => {
            // Clear screen + home
            clear_screen(ram, color_ram, color);
            return;
        }
        0x1D => {
            // Cursor right
            col += 1;
            if col >= 40 {
                col = 0;
                row += 1;
            }
        }
        0x14 => {
            // DEL
            if col > 0 {
                col -= 1;
                ram[0x0400 + row * 40 + col] = 0x20;
            }
        }
        0x20..=0x7E => {
            let off = row * 40 + col;
            ram[0x0400 + off] = ascii_to_screen_code(ch);
            color_ram[off] = color;
            col += 1;
            if col >= 40 {
                col = 0;
                row += 1;
            }
        }
        _ => {}
    }

    if row >= 25 {
        // Scroll screen up 1 line
        ram.copy_within(0x0400 + 40..0x0400 + 1000, 0x0400);
        color_ram.copy_within(40..1000, 0);
        ram[0x0400 + 960..0x0400 + 1000].fill(0x20);
        color_ram[960..1000].fill(color);
        row = 24;
    }

    ram[0xD3] = col as u8;
    ram[0xD6] = row as u8;
}

/// Initializes C64 zero-page, Kernal RAM vectors, VIC-II, CIA1/CIA2, and default screen state
/// during HLE Kernal cold reset (`$F000`).
pub fn init_hle_kernal_state(
    ram: &mut [u8; 65536],
    color_ram: &mut [u8; 1024],
    vic: &mut crate::vic2::Vic2,
    cia1: &mut crate::cia::Cia6526,
    cia2: &mut crate::cia::Cia6526,
    region: crate::profile::C64Region,
) {
    // Standard Kernal RAM vectors (`$0314..=$0333`)
    ram[0x0314] = 0x31;
    ram[0x0315] = 0xEA; // CINV -> $EA31
    ram[0x0316] = 0x66;
    ram[0x0317] = 0xFE; // CBINV -> $FE66
    ram[0x0318] = 0x47;
    ram[0x0319] = 0xFE; // NMINV -> $FE47

    // BASIC RAM pointers (`$0801..=$9FFF`)
    ram[0x2B] = 0x01;
    ram[0x2C] = 0x08;
    ram[0x2D] = 0x03;
    ram[0x2E] = 0x08;
    ram[0x2F] = 0x03;
    ram[0x30] = 0x08;
    ram[0x31] = 0x03;
    ram[0x32] = 0x08;
    ram[0x37] = 0x00;
    ram[0x38] = 0xA0; // MEMSIZ = $A000
    ram[0x0281] = 0x00;
    ram[0x0282] = 0x08; // MEMSTR = $0800
    ram[0x0283] = 0x00;
    ram[0x0284] = 0xA0; // MEMSIZ = $A000
    ram[0x0288] = 0x04; // Screen page = $0400
    ram[0x0286] = 0x0E; // Light blue text
    ram[0x02A6] = match region {
        crate::profile::C64Region::Pal => 0x01,
        crate::profile::C64Region::Ntsc => 0x00,
    };

    // Configure VIC-II standard text display (light blue border, blue background)
    vic.write(vic_reg::CTRL1, 0x1B);
    vic.write(vic_reg::CTRL2, 0x08);
    vic.write(vic_reg::MEMPTR, 0x14);
    vic.write(vic_reg::EC, 0x0E);
    vic.write(vic_reg::B0C, 0x06);

    // Configure CIA1 keyboard ports & 60 Hz / 50 Hz jiffy timer IRQ
    cia1.write(cia_reg::DDRA, 0xFF);
    cia1.write(cia_reg::DDRB, 0x00);
    cia1.write(cia_reg::PRA, 0xFF);
    let jiffy_reload: u16 = match region {
        crate::profile::C64Region::Pal => 0x4025, // ~60 Hz on PAL 985,248 Hz
        crate::profile::C64Region::Ntsc => 0x4295, // ~60 Hz on NTSC 1,022,727 Hz
    };
    cia1.write(cia_reg::TA_LO, (jiffy_reload & 0xFF) as u8);
    cia1.write(cia_reg::TA_HI, (jiffy_reload >> 8) as u8);
    cia1.write(cia_reg::ICR, 0x81); // Enable Timer A IRQ
    cia1.write(cia_reg::CRA, 0x11); // Force load & start continuous

    // Configure CIA2 VIC bank 0 (`PA0..1 = 11`) & IEC bus idle
    cia2.write(cia_reg::DDRA, 0x3F);
    cia2.write(cia_reg::PRA, 0x03);

    clear_screen(ram, color_ram, 0x0E);
    write_screen_text(
        ram,
        color_ram,
        1,
        4,
        "**** WASMULATOR C64 HLE V1 ****",
        0x0E,
    );
    write_screen_text(
        ram,
        color_ram,
        3,
        1,
        "64K RAM SYSTEM  38911 BASIC BYTES FREE",
        0x0E,
    );
    write_screen_text(ram, color_ram, 5, 0, "READY.", 0x0E);
    ram[0xD3] = 0;
    ram[0xD6] = 6;
}

/// Increments the 24-bit C64 Kernal jiffy clock at `$A0..=$A2` (big-endian, wraps at `5,184,000`).
pub fn increment_jiffy_clock(ram: &mut [u8; 65536]) {
    let mut ticks =
        (u32::from(ram[0xA0]) << 16) | (u32::from(ram[0xA1]) << 8) | u32::from(ram[0xA2]);
    ticks = ticks.wrapping_add(1);
    if ticks >= 5_184_000 {
        ticks = 0;
    }
    ram[0xA0] = ((ticks >> 16) & 0xFF) as u8;
    ram[0xA1] = ((ticks >> 8) & 0xFF) as u8;
    ram[0xA2] = (ticks & 0xFF) as u8;
}

/// Helper setting or clearing Carry flag on `cpu`.
#[inline]
pub fn set_carry(cpu: &mut Cpu6502, carry: bool) {
    cpu.set_flag(cpu_flags::C, carry);
}
