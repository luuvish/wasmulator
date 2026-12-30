// SPDX-License-Identifier: MIT
//! Complete clean-room NEC PC-9801 / PC-9821 HLE BIOS (`$E8000..=$FFFFF`):
//! - BIOS Data Area (`0000:0400..05FF`) & IVT (`0000:0000..03FF`) initialization
//! - Out-of-the-box IPL boot from FDD0 (`DA/UA=0x90`), FDD1 (`0x91`), or HDD0 (`0x80`)
//!   loading sector 0 to `1FC0:0000` with boot `DA/UA` in `[0000:0584]`
//! - Crisp diskless HLE BIOS status screen with embedded `jis-font` JIS Kanji +
//!   interactive keyboard echo loop (`HLT`-paced)
//! - Clean-room HLE interrupt services (`INT 18h`, `INT 19h`, `INT 1Ah`, `INT 1Bh`,
//!   `INT 1Ch`, `INT 1Fh`) seamlessly bypassed when BYO `pc98-bios` (`96 KiB`) is mounted.

use wasmulator_cpu_x86::{eflags, reg, seg, SegmentReg, X86State};

use crate::bus::Pc98Bus;
use crate::profile::Pc98Profile;

/// PC-98 BIOS ROM size (`96 KiB` mapped at `$E8000..=$FFFFF`).
pub const HLE_BIOS_ROM_BYTES: usize = 96 * 1024;

/// Segment base of clean-room HLE BIOS ROM stubs (`0xF800:0000` = physical `0xF8000`).
pub const HLE_BIOS_SEG: u16 = 0xF800;

/// Offsets inside segment `0xF800` for default HLE stubs.
pub mod stub_off {
    /// Generic `IRET` stub (`0xF800:0000`).
    pub const IRET: u16 = 0x0000;
    /// Master PIC EOI (`OUT 0x00, 0x20`) + `IRET` (`0xF800:0010`).
    pub const MASTER_EOI: u16 = 0x0010;
    /// Slave + Master PIC EOI (`OUT 0x08, 0x20; OUT 0x00, 0x20`) + `IRET` (`0xF800:0020`).
    pub const SLAVE_EOI: u16 = 0x0020;
    /// Dedicated HLE BIOS ROM trap stub for `INT 18h` (`0xF800:0040`: `0xC4 0xC4; IRET`).
    pub const INT_18: u16 = 0x0040;
    /// Dedicated HLE BIOS ROM trap stub for `INT 19h` (`0xF800:0048`: `0xC4 0xC4; IRET`).
    pub const INT_19: u16 = 0x0048;
    /// Dedicated HLE BIOS ROM trap stub for `INT 1Ah` (`0xF800:0050`: `0xC4 0xC4; IRET`).
    pub const INT_1A: u16 = 0x0050;
    /// Dedicated HLE BIOS ROM trap stub for `INT 1Bh` (`0xF800:0058`: `0xC4 0xC4; IRET`).
    pub const INT_1B: u16 = 0x0058;
    /// Dedicated HLE BIOS ROM trap stub for `INT 1Ch` (`0xF800:0060`: `0xC4 0xC4; IRET`).
    pub const INT_1C: u16 = 0x0060;
    /// Dedicated HLE BIOS ROM trap stub for `INT 1Fh` (`0xF800:0068`: `0xC4 0xC4; IRET`).
    pub const INT_1F: u16 = 0x0068;
    /// Diskless HLE BIOS interactive keyboard echo loop (`0xF800:0100`).
    pub const DISKLESS_LOOP: u16 = 0x0100;
}

/// Builds the deterministic 96 KiB clean-room HLE BIOS ROM image (`$E8000..=$FFFFF`).
pub fn build_hle_bios_rom() -> Vec<u8> {
    let mut rom = vec![0x90u8; HLE_BIOS_ROM_BYTES];
    // Physical `0xF8000` is at offset `0x10000` inside `$E8000..=$FFFFF`.
    let base = 0x10000usize;

    // 0xF800:0000 -> IRET
    rom[base + usize::from(stub_off::IRET)] = 0xCF;

    // 0xF800:0010 -> PUSH AX; MOV AL, 0x20; OUT 0x00, AL; POP AX; IRET
    let master_eoi: [u8; 7] = [0x50, 0xB0, 0x20, 0xE6, 0x00, 0x58, 0xCF];
    rom[base + usize::from(stub_off::MASTER_EOI)
        ..base + usize::from(stub_off::MASTER_EOI) + master_eoi.len()]
        .copy_from_slice(&master_eoi);

    // 0xF800:0020 -> PUSH AX; MOV AL, 0x20; OUT 0x08, AL; OUT 0x00, AL; POP AX; IRET
    let slave_eoi: [u8; 9] = [0x50, 0xB0, 0x20, 0xE6, 0x08, 0xE6, 0x00, 0x58, 0xCF];
    rom[base + usize::from(stub_off::SLAVE_EOI)
        ..base + usize::from(stub_off::SLAVE_EOI) + slave_eoi.len()]
        .copy_from_slice(&slave_eoi);

    // Dedicated HLE BIOS ROM trap stubs (`0xC4 0xC4` hypercall trap + `0xCF` IRET)
    // so both direct `INT n` and OS/DOS IVT chaining (`JMP FAR`/`PUSHF; CALL FAR`)
    // invoke the exact HLE handler and return via `IRET` with updated stacked `FLAGS`.
    let hle_trap_stub: [u8; 3] = [0xC4, 0xC4, 0xCF];
    for off in [
        stub_off::INT_18,
        stub_off::INT_19,
        stub_off::INT_1A,
        stub_off::INT_1B,
        stub_off::INT_1C,
        stub_off::INT_1F,
    ] {
        let pos = base + usize::from(off);
        rom[pos..pos + hle_trap_stub.len()].copy_from_slice(&hle_trap_stub);
    }

    // 0xF800:0100 -> Clean-room diskless HLE interactive keyboard echo loop:
    //   DI = cursor cell offset in TVRAM (initialized to row 14 col 2 = 14*80+2 = 1122, byte off 2244 = 0x08C4)
    //   ES = 0xA000 (TVRAM), DS = 0xA200 (AVRAM)
    // loop:
    //   STI                    (FB)
    //   HLT                    (F4) -> sleep cleanly until VSync or Keyboard IRQ1!
    // poll_key:
    //   MOV AH, 0x05           (B4 05)
    //   INT 0x18               (CD 18) -> BH = 1 if key available, AL = ASCII
    //   TEST BH, BH            (84 FF)
    //   JZ loop                (74 F6) -> -10 back to STI
    //   CMP AL, 0x0D           (3C 0D) -> Enter?
    //   JZ handle_cr           (74 16)
    //   CMP AL, 0x08           (3C 08) -> Backspace?
    //   JZ handle_bs           (74 1E)
    //   CMP AL, 0x20           (3C 20) -> Printable?
    //   JB poll_key            (72 EC)
    //   XOR AH, AH             (30 E4)
    //   MOV ES:[DI], AX        (26 89 05)
    //   MOV BYTE PTR DS:[DI], 0xE1 (C6 05 E1)
    //   ADD DI, 2              (83 C7 02)
    //   CMP DI, 3998           (81 FF 9E 0F)
    //   JB update_cur          (72 1A)
    //   MOV DI, 2244           (BF C4 08)
    //   JMP update_cur         (EB 15)
    // handle_cr:
    //   ADD DI, 160            (81 C7 A0 00)
    //   CMP DI, 3840           (81 FF 00 0F)
    //   JB update_cur          (72 09)
    //   MOV DI, 2244           (BF C4 08)
    //   JMP update_cur         (EB 04)
    // handle_bs:
    //   CMP DI, 2244           (81 FF C4 08)
    //   JBE poll_key           (76 CE)
    //   SUB DI, 2              (83 EF 02)
    //   MOV WORD PTR ES:[DI], 0x0020 (26 C7 05 20 00)
    // update_cur:
    //   MOV DX, DI             (89 FA)
    //   MOV AH, 0x13           (B4 13)
    //   INT 0x18               (CD 18)
    //   JMP poll_key           (EB B4)
    let mut code = Vec::new();
    // Prologue: setup ES=0xA000, DS=0xA200, DI=2244 (row 14 col 2)
    code.extend_from_slice(&[0xB8, 0x00, 0xA0, 0x8E, 0xC0]); // MOV AX, 0xA000; MOV ES, AX
    code.extend_from_slice(&[0xB8, 0x00, 0xA2, 0x8E, 0xD8]); // MOV AX, 0xA200; MOV DS, AX
    code.extend_from_slice(&[0xBF, 0xC4, 0x08]); // MOV DI, 2244
    let loop_pos = code.len();
    code.push(0xFB); // STI
    code.push(0xF4); // HLT
    let poll_pos = code.len();
    code.extend_from_slice(&[0xB4, 0x05, 0xCD, 0x18]); // MOV AH, 0x05; INT 0x18
    code.extend_from_slice(&[0x84, 0xFF]); // TEST BH, BH
    let jz_loop_patch = code.len();
    code.extend_from_slice(&[0x74, 0x00]); // JZ loop_pos
    code.extend_from_slice(&[0x3C, 0x0D]); // CMP AL, 0x0D
    let jz_cr_patch = code.len();
    code.extend_from_slice(&[0x74, 0x00]); // JZ handle_cr
    code.extend_from_slice(&[0x3C, 0x08]); // CMP AL, 0x08
    let jz_bs_patch = code.len();
    code.extend_from_slice(&[0x74, 0x00]); // JZ handle_bs
    code.extend_from_slice(&[0x3C, 0x20]); // CMP AL, 0x20
    let jb_poll_patch = code.len();
    code.extend_from_slice(&[0x72, 0x00]); // JB poll_pos
                                           // Printable char -> write TVRAM/AVRAM
    code.extend_from_slice(&[0x30, 0xE4]); // XOR AH, AH
    code.extend_from_slice(&[0x26, 0x89, 0x05]); // MOV ES:[DI], AX
    code.extend_from_slice(&[0xC6, 0x05, 0xE1]); // MOV BYTE PTR DS:[DI], 0xE1
    code.extend_from_slice(&[0x83, 0xC7, 0x02]); // ADD DI, 2
    code.extend_from_slice(&[0x81, 0xFF, 0x9E, 0x0F]); // CMP DI, 3998
    let jb_upd1_patch = code.len();
    code.extend_from_slice(&[0x72, 0x00]); // JB update_cur
    code.extend_from_slice(&[0xBF, 0xC4, 0x08]); // MOV DI, 2244
    let jmp_upd1_patch = code.len();
    code.extend_from_slice(&[0xEB, 0x00]); // JMP update_cur

    let cr_pos = code.len();
    code.extend_from_slice(&[0x81, 0xC7, 0xA0, 0x00]); // ADD DI, 160
    code.extend_from_slice(&[0x81, 0xFF, 0x00, 0x0F]); // CMP DI, 3840
    let jb_upd2_patch = code.len();
    code.extend_from_slice(&[0x72, 0x00]); // JB update_cur
    code.extend_from_slice(&[0xBF, 0xC4, 0x08]); // MOV DI, 2244
    let jmp_upd2_patch = code.len();
    code.extend_from_slice(&[0xEB, 0x00]); // JMP update_cur

    let bs_pos = code.len();
    code.extend_from_slice(&[0x81, 0xFF, 0xC4, 0x08]); // CMP DI, 2244
    let jbe_poll_patch = code.len();
    code.extend_from_slice(&[0x76, 0x00]); // JBE poll_pos
    code.extend_from_slice(&[0x83, 0xEF, 0x02]); // SUB DI, 2
    code.extend_from_slice(&[0x26, 0xC7, 0x05, 0x20, 0x00]); // MOV WORD PTR ES:[DI], 0x0020

    let upd_pos = code.len();
    code.extend_from_slice(&[0x89, 0xFA]); // MOV DX, DI
    code.extend_from_slice(&[0xB4, 0x13, 0xCD, 0x18]); // MOV AH, 0x13; INT 0x18
    let jmp_poll_patch = code.len();
    code.extend_from_slice(&[0xEB, 0x00]); // JMP poll_pos

    let patch = |buf: &mut [u8], at: usize, target: usize| {
        let rel = (target as isize) - ((at + 2) as isize);
        buf[at + 1] = (rel as i8) as u8;
    };
    patch(&mut code, jz_loop_patch, loop_pos);
    patch(&mut code, jz_cr_patch, cr_pos);
    patch(&mut code, jz_bs_patch, bs_pos);
    patch(&mut code, jb_poll_patch, poll_pos);
    patch(&mut code, jb_upd1_patch, upd_pos);
    patch(&mut code, jmp_upd1_patch, upd_pos);
    patch(&mut code, jb_upd2_patch, upd_pos);
    patch(&mut code, jmp_upd2_patch, upd_pos);
    patch(&mut code, jbe_poll_patch, poll_pos);
    patch(&mut code, jmp_poll_patch, poll_pos);

    let loop_base = base + usize::from(stub_off::DISKLESS_LOOP);
    rom[loop_base..loop_base + code.len()].copy_from_slice(&code);

    // Reset vector at physical `0xFFFF0` (offset `0x17FF0` inside 96 KiB ROM):
    // JMP FAR 0xF800:0100
    let reset_off = HLE_BIOS_ROM_BYTES - 16;
    rom[reset_off] = 0xEA;
    rom[reset_off + 1..reset_off + 3].copy_from_slice(&stub_off::DISKLESS_LOOP.to_le_bytes());
    rom[reset_off + 3..reset_off + 5].copy_from_slice(&HLE_BIOS_SEG.to_le_bytes());

    rom
}

/// Writes an ASCII string into TVRAM (`$A0000`) & AVRAM (`$A2000`) at `(row, col)`.
fn draw_ascii(bus: &mut Pc98Bus, row: usize, col: usize, text: &str, attr: u8) {
    for (i, b) in text.bytes().enumerate() {
        let c = col + i;
        if c >= 80 || row >= 25 {
            break;
        }
        let cell = row * 80 + c;
        bus.video.tvram[cell * 2] = b;
        bus.video.tvram[cell * 2 + 1] = 0x00;
        bus.video.avram[cell * 2] = attr;
        bus.video.avram[cell * 2 + 1] = 0x00;
    }
}

/// Writes a sequence of 16-bit standard JIS X 0208 Kanji codes into TVRAM (2 cells per Kanji).
fn draw_jis_kanji(bus: &mut Pc98Bus, row: usize, col: usize, jis_codes: &[u16], attr: u8) {
    for (i, &jis) in jis_codes.iter().enumerate() {
        let c = col + i * 2;
        if c + 1 >= 80 || row >= 25 {
            break;
        }
        let jis_hi = ((jis >> 8) & 0x7F) as u8;
        let jis_lo = (jis & 0x7F) as u8;
        let code_hi = jis_hi.saturating_sub(0x20);
        // Left half: lo = code_hi, hi = jis_lo (bit 7 = 0)
        let left_cell = row * 80 + c;
        bus.video.tvram[left_cell * 2] = code_hi;
        bus.video.tvram[left_cell * 2 + 1] = jis_lo;
        bus.video.avram[left_cell * 2] = attr;
        // Right half: lo = code_hi, hi = jis_lo | 0x80 (word bit 15 = 1)
        let right_cell = left_cell + 1;
        bus.video.tvram[right_cell * 2] = code_hi;
        bus.video.tvram[right_cell * 2 + 1] = jis_lo | 0x80;
        bus.video.avram[right_cell * 2] = attr;
    }
}

/// Populates the crisp diskless PC-9801 / PC-9821 HLE BIOS status screen with embedded JIS Kanji.
pub fn render_diskless_status_screen(bus: &mut Pc98Bus) {
    bus.video.clear_text(0x20, 0xE1);
    bus.video.master_gdc.display_enabled = true;
    bus.video.master_gdc.cursor_enabled = true;
    bus.video.master_gdc.cursor_addr = (14 * 80 + 2) as u32;

    // Header bar (reversed cyan/white)
    for c in 0..80 {
        bus.video.tvram[c * 2] = b' ';
        bus.video.avram[c * 2] = 0xA5; // Cyan + Reverse + Visible
    }
    draw_ascii(
        bus,
        0,
        2,
        "NEC PC-9801 / PC-9821  Clean-Room HLE BIOS  [wasmulator]",
        0xE5,
    );

    let profile_str = match bus.config.profile {
        Pc98Profile::Pc9801Vm => "Profile : PC-9801VM  (NEC V30 @ 10 MHz, 640 KiB RAM)",
        Pc98Profile::Pc9801Vx => "Profile : PC-9801VX  (80286 @ 10 MHz, 640 KiB + 2 MiB Ext RAM)",
        Pc98Profile::Pc9821 => "Profile : PC-9821    (80386DX @ 33 MHz + 80387, 16 MiB RAM, PEGC)",
    };
    let sound_str = format!("Sound   : {:?}", bus.config.resolved_sound_board());
    draw_ascii(bus, 2, 2, profile_str, 0xE1);
    draw_ascii(bus, 3, 2, &sound_str, 0xA1); // Cyan
    draw_ascii(
        bus,
        4,
        2,
        "Font    : Embedded JIS X 0208 Level 1/2 (Shinonome Public Domain)",
        0x81, // Green
    );

    // Authentic JIS X 0208 Kanji verification line:
    // 「日本語表示・起動ディスク待機中」
    // 日(467C) 本(4B5C) 語(386C) 表(493D) 示(3C28) ・(2126) 起(352F) 動(4630)
    // デ(2547) ィ(2523) ス(2539) ク(252F) 待(4254) 機(3521) 中(4366)
    const KANJI_MSG: [u16; 15] = [
        0x467C, 0x4B5C, 0x386C, 0x493D, 0x3C28, 0x2126, 0x352F, 0x4630, 0x2547, 0x2523, 0x2539,
        0x252F, 0x4254, 0x3521, 0x4366,
    ];
    draw_jis_kanji(bus, 6, 2, &KANJI_MSG, 0xC1); // Yellow

    draw_ascii(
        bus,
        8,
        2,
        "Mount a bootable .FDI/.D88/.HDM/.NFD floppy or .HDI/.NHD/.THD hard disk",
        0xE1,
    );
    draw_ascii(
        bus,
        9,
        2,
        "in Storage Panel (or optional BYO pc98-bios/pc98-font ROMs), then Reset.",
        0xE1,
    );
    draw_ascii(
        bus,
        11,
        2,
        "HLE BIOS: INT 18h (CRT/KBD/CG), 19h (COM), 1Ah (PRN), 1Bh (DISK), 1Ch (RTC)",
        0xA1,
    );
    draw_ascii(
        bus,
        13,
        2,
        "Interactive Keyboard Echo Ready (type below):",
        0x81,
    );
    draw_ascii(bus, 14, 0, "> ", 0xC1);
}

/// Initializes IVT (`0000:0000..03FF`), BDA (`0000:0400..05FF`), and performs HLE IPL boot.
pub fn init_hle_bios_and_boot(cpu: &mut X86State, bus: &mut Pc98Bus) {
    // 1. Populate IVT (`0x00..=0xFF`) with dedicated HLE ROM trap vectors in `0xF800`.
    for vec in 0..256u16 {
        let off = match vec {
            0x08..=0x0F => stub_off::MASTER_EOI,
            0x10..=0x17 => stub_off::SLAVE_EOI,
            0x18 => stub_off::INT_18,
            0x19 => stub_off::INT_19,
            0x1A => stub_off::INT_1A,
            0x1B => stub_off::INT_1B,
            0x1C => stub_off::INT_1C,
            0x1F => stub_off::INT_1F,
            _ => stub_off::IRET,
        };
        let addr = u32::from(vec) * 4;
        bus.write_conv_ram16(addr, off);
        bus.write_conv_ram16(addr + 2, HLE_BIOS_SEG);
    }

    // 2. Initialize PC-98 BIOS Data Area (`0000:0400..05FF`).
    let ext_128k_units = (bus.config.profile.ext_ram_bytes() / (128 * 1024)).min(127) as u8;
    bus.write_conv_ram8(0x0401, ext_128k_units); // EXPMMSZ: ext RAM above 1 MiB in 128 KiB units
    bus.write_conv_ram8(0x0458, 0x80); // BIOS_FLAG5: extended BIOS flags
    bus.write_conv_ram8(
        0x0480,
        if bus.config.profile.has_pegc() {
            0x03
        } else {
            0x01
        },
    );
    bus.write_conv_ram8(0x0500, 0x00); // BIOS_FLAG0
                                       // BIOS_FLAG1 (`0000:0501`): bits 2..0 = 4 -> (4+1)*128 = 640 KiB conv RAM;
                                       // bit 3 = 0 -> Normal 640×400 CRT ($A0000 TVRAM, NOT High-Reso $E0000!);
                                       // bit 5 = 1 -> PC-9801VM/VX/9821 class (required by games checking `(al ^ 0x24) & 0x3F == 0`);
                                       // bit 7 = 0 -> 5/10 MHz clock family (2.4576 MHz PIT).
    bus.write_conv_ram8(0x0501, 0x24);
    bus.write_conv_ram8(0x053B, 25); // 25 text rows
    bus.write_conv_ram8(0x053C, 0x80); // CRT_STS_FLAG: bit 7 = 1 (24.8 kHz 640×400 CRT)
    bus.write_conv_ram8(
        0x054C,
        if bus.config.profile.has_egc() {
            0xC4 // PRXCRT: 16-color + EGC + 400-line
        } else {
            0x84 // PRXCRT: 16-color + 400-line
        },
    );

    // Equipment flags (`0000:055C`: bits 0..3 = 2HD 1MB FDD0..3, bits 4..7 = 2DD 640KB FDD0..3)
    let mut fdd_equip = 0u8;
    for drive in 0..2usize {
        if bus.storage.fdc.is_disk_mounted(drive) {
            if bus.storage.fdd_is_2dd(drive) {
                fdd_equip |= 0x10u8 << drive;
            } else {
                fdd_equip |= 0x01u8 << drive;
            }
        }
    }
    if bus.storage.fdc.is_disk_mounted(0) && bus.storage.fdd_is_2dd(0) {
        bus.storage.fdd_mode_be = 0x00;
    } else {
        bus.storage.fdd_mode_be = 0x01;
    }
    bus.write_conv_ram8(0x055C, fdd_equip);
    let hdd_equip = if bus.storage.hdd0.is_some() {
        0x01
    } else {
        0x00
    };
    bus.write_conv_ram8(0x055D, hdd_equip);

    // 3. Attempt PC-98 IPL boot in canonical priority order:
    //    FDD0 (0x90 2HD / 0x70 2DD) -> FDD1 (0x91 2HD / 0x71 2DD) -> HDD0 (0x80).
    let mut booted_daua: Option<u8> = None;
    let mut ipl_buf = vec![0u8; 1024];

    for drive in 0..2usize {
        if !bus.storage.fdc.is_disk_mounted(drive) {
            continue;
        }
        let is_2dd = bus.storage.fdd_is_2dd(drive);
        let daua = if is_2dd {
            0x70u8 | (drive as u8)
        } else {
            0x90u8 | (drive as u8)
        };
        let geom = bus.storage.fdd_effective_geometry(drive);
        let default_n = match geom.sector_size {
            128 => 0u8,
            256 => 1,
            512 => 2,
            _ => 3,
        };

        // Dynamically probe Track 0 C=0/H=0/R=1 across authentic PC-98 2HD/2DD MFM & FM formats:
        // N=3 (1024B 2HD), N=2 (512B 2DD/1.44M), N=1 (256B 2HD), N=0 FM (128B IBM-3740).
        let candidates: [(u8, bool); 6] = if is_2dd {
            [
                (default_n, true),
                (2, true),
                (1, true),
                (0, false),
                (3, true),
                (0, true),
            ]
        } else {
            [
                (default_n, true),
                (3, true),
                (2, true),
                (1, true),
                (0, false),
                (1, false),
            ]
        };

        let mut loaded_len = 0usize;
        for (i, &(n_code, mfm)) in candidates.iter().enumerate() {
            if candidates[..i].contains(&(n_code, mfm)) {
                continue;
            }
            let sec_size = (128usize << u32::from(n_code)).min(1024);
            ipl_buf.fill(0);
            if bus
                .storage
                .hle_fdd_read_with_mfm(drive, 0, 0, 1, n_code, mfm, &mut ipl_buf[..sec_size])
                .is_ok()
                && ipl_buf[..sec_size].iter().any(|&b| b != 0)
            {
                loaded_len = sec_size;
                // Load up to 1024 bytes total from consecutive Track 0 sectors (authentic PC-98 IPL size).
                let mut rec = 2u8;
                while loaded_len + sec_size <= 1024 {
                    if bus
                        .storage
                        .hle_fdd_read_with_mfm(
                            drive,
                            0,
                            0,
                            rec,
                            n_code,
                            mfm,
                            &mut ipl_buf[loaded_len..loaded_len + sec_size],
                        )
                        .is_err()
                    {
                        break;
                    }
                    loaded_len += sec_size;
                    rec = rec.saturating_add(1);
                }
                break;
            }
        }

        if loaded_len > 0 {
            for (i, &b) in ipl_buf[..loaded_len].iter().enumerate() {
                bus.write_conv_ram8(0x1FC00 + i as u32, b);
            }
            booted_daua = Some(daua);
            break;
        }
    }

    if booted_daua.is_none() && bus.storage.hdd0.is_some() {
        let sec_sz = usize::from(bus.storage.hdd0_geom.sector_size.max(256));
        let max_ipl = (bus.storage.hdd0_geom.data_bytes as usize).min(1024);
        let read_len = max_ipl.max(sec_sz.min(1024)).min(1024);
        ipl_buf.fill(0);
        if read_len > 0
            && bus
                .storage
                .hdd_read_lba(0, &mut ipl_buf[..read_len])
                .is_ok()
            && ipl_buf[..read_len].iter().any(|&b| b != 0)
        {
            for (i, &b) in ipl_buf[..read_len].iter().enumerate() {
                bus.write_conv_ram8(0x1FC00 + i as u32, b);
            }
            booted_daua = Some(0x80);
        }
    }

    if let Some(daua) = booted_daua {
        bus.write_conv_ram8(0x0584, daua);
        // Transfer control to IPL at `1FC0:0000` (authentic NEC PC-98 IPL entry contract).
        cpu.segs[seg::CS] = SegmentReg::new_real_code(0x1FC0);
        cpu.segs[seg::DS] = SegmentReg::new_real(0x0000);
        cpu.segs[seg::ES] = SegmentReg::new_real(0x0000);
        cpu.segs[seg::SS] = SegmentReg::new_real(0x0030);
        cpu.eip = 0x0000;
        cpu.set_reg16(reg::SP, 0x0100);
        cpu.set_reg16(reg::AX, u16::from(daua));
        cpu.eflags = cpu.normalize_eflags(eflags::RESERVED1 | eflags::IF);
        cpu.halted = false;
    } else {
        // Diskless mode -> display clean-room HLE status screen + start interactive keyboard echo loop!
        bus.write_conv_ram8(0x0584, 0x00);
        render_diskless_status_screen(bus);
        cpu.segs[seg::CS] = SegmentReg::new_real_code(HLE_BIOS_SEG);
        cpu.segs[seg::DS] = SegmentReg::new_real(0x0000);
        cpu.segs[seg::ES] = SegmentReg::new_real(0x0000);
        cpu.segs[seg::SS] = SegmentReg::new_real(0x0030);
        cpu.eip = u32::from(stub_off::DISKLESS_LOOP);
        cpu.set_reg16(reg::SP, 0x0100);
        cpu.eflags = cpu.normalize_eflags(eflags::RESERVED1 | eflags::IF);
        cpu.halted = false;
    }
}

/// Dispatches dedicated `0xF800` HLE BIOS ROM trap stubs (`INT 18h/19h/1Ah/1Bh/1Ch/1Fh`).
///
/// Triggered whenever the CPU arrives at a `0xF800:stub_off` sentinel (`0xC4 0xC4; IRET`),
/// whether via direct `INT n` OR via OS/DOS IVT chaining (`JMP FAR` / `PUSHF; CALL FAR`).
/// Updates the stacked interrupt frame `FLAGS` (`CF`) at `SS:(SP+4)` cleanly before `IRET`.
pub fn handle_bios_trap(bus: &mut Pc98Bus, cs: u16, ip: u32, cpu: &mut X86State) -> bool {
    if bus.byo_bios.is_some() || cs != HLE_BIOS_SEG {
        return false;
    }
    let off = (ip & 0xFFFF) as u16;
    let vector = match off {
        stub_off::INT_18 => 0x18u8,
        stub_off::INT_19 => 0x19u8,
        stub_off::INT_1A => 0x1Au8,
        stub_off::INT_1B => 0x1Bu8,
        stub_off::INT_1C => 0x1Cu8,
        stub_off::INT_1F => 0x1Fu8,
        _ => return false,
    };

    // Synchronize caller's stacked `CF` from `[SS:(SP+4)]` into `cpu.eflags` before running
    // the HLE handler, then reflect any updated `CF` back into `[SS:(SP+4)]` for `IRET`.
    let sp_flags = u32::from(cpu.reg16(reg::SP).wrapping_add(4));
    let stacked_flags = cpu.read_mem16(bus, seg::SS, sp_flags).ok();
    if let Some(sf) = stacked_flags {
        cpu.set_flag(eflags::CF, (sf & (eflags::CF as u16)) != 0);
    }

    match vector {
        0x18 => handle_int18(bus, cpu),
        0x19 => handle_int19(bus, cpu),
        0x1A => handle_int1a(cpu),
        0x1B => handle_int1b(bus, cpu),
        0x1C => handle_int1c(bus, cpu),
        0x1F => handle_int1f(bus, cpu),
        _ => unreachable!(),
    }

    if let Some(sf) = stacked_flags {
        let cf_bit = (cpu.eflags & eflags::CF) as u16;
        let updated = (sf & !(eflags::CF as u16)) | cf_bit;
        if updated != sf {
            let _ = cpu.write_mem16(bus, seg::SS, sp_flags, updated);
        }
    }
    true
}

/// Legacy direct `INT n` dispatch helper (retained for compatibility tests).
pub fn handle_bios_int(bus: &mut Pc98Bus, vector: u8, cpu: &mut X86State) -> bool {
    if bus.byo_bios.is_some() {
        return false;
    }
    let ivt_seg = bus.peek_conv_ram16(u32::from(vector) * 4 + 2);
    if ivt_seg < 0xE800 {
        return false;
    }
    match vector {
        0x18 => {
            handle_int18(bus, cpu);
            true
        }
        0x19 => {
            handle_int19(bus, cpu);
            true
        }
        0x1A => {
            handle_int1a(cpu);
            true
        }
        0x1B => {
            handle_int1b(bus, cpu);
            true
        }
        0x1C => {
            handle_int1c(bus, cpu);
            true
        }
        0x1F => {
            handle_int1f(bus, cpu);
            true
        }
        _ => false,
    }
}

/// `INT 18h`: PC-98 CRT / Keyboard / GDC / CG BIOS services.
fn handle_int18(bus: &mut Pc98Bus, cpu: &mut X86State) {
    let ah = (cpu.reg16(reg::AX) >> 8) as u8;
    let al = (cpu.reg16(reg::AX) & 0xFF) as u8;
    match ah {
        0x00 => {
            // Wait for keypress (matches real PC-98 BIOS `STI; HLT` loop so `IF=0` callers
            // still wake cleanly on Keyboard IRQ1 / VSync IRQ2, and `IRET` restores caller `IF`).
            if let Some((sc, ascii)) = bus.chipset.kbd.bios_key_fifo.pop_front() {
                cpu.set_reg16(reg::AX, (u16::from(sc) << 8) | u16::from(ascii));
                let sh = bus.chipset.kbd.shift_status();
                let bx = (cpu.reg16(reg::BX) & 0x00FF) | (u16::from(sh) << 8);
                cpu.set_reg16(reg::BX, bx);
            } else {
                cpu.eip = cpu.eip.wrapping_sub(2) & 0xFFFF;
                cpu.set_flag(eflags::IF, true);
                cpu.halted = true;
            }
        }
        0x01 => {
            // Peek key buffer (`BH = 1` if available with `AX = (sc, ascii)`, else `BH = 0`)
            if let Some(&(sc, ascii)) = bus.chipset.kbd.bios_key_fifo.front() {
                cpu.set_reg16(reg::AX, (u16::from(sc) << 8) | u16::from(ascii));
                cpu.set_reg16(reg::BX, (cpu.reg16(reg::BX) & 0x00FF) | 0x0100);
            } else {
                cpu.set_reg16(reg::BX, cpu.reg16(reg::BX) & 0x00FF);
            }
        }
        0x02 => {
            // Shift key status -> `AL`
            let sh = bus.chipset.kbd.shift_status();
            cpu.set_reg16(reg::AX, (cpu.reg16(reg::AX) & 0xFF00) | u16::from(sh));
        }
        0x03 => {
            // Initialize keyboard
            bus.chipset.kbd.bios_key_fifo.clear();
            bus.chipset.kbd.usart_fifo.clear();
        }
        0x04 => {
            // Sense key matrix row (`AL = 0..15` -> `AH = matrix[AL & 15]`)
            let row = usize::from(al & 0x0F);
            let bits = bus.chipset.kbd.matrix[row];
            cpu.set_reg16(reg::AX, (u16::from(bits) << 8) | u16::from(al));
        }
        0x05 => {
            // Non-blocking pop key (`BH = 1` if key popped into `AX`, else `BH = 0`)
            if let Some((sc, ascii)) = bus.chipset.kbd.bios_key_fifo.pop_front() {
                cpu.set_reg16(reg::AX, (u16::from(sc) << 8) | u16::from(ascii));
                cpu.set_reg16(reg::BX, (cpu.reg16(reg::BX) & 0x00FF) | 0x0100);
            } else {
                cpu.set_reg16(reg::BX, cpu.reg16(reg::BX) & 0x00FF);
            }
        }
        0x0A => {
            // Set CRT mode (`AL`: bit 0 = 20/25 lines, bit 1 = 40/80 cols, bit 2 = VL/GR, bit 3 = KAC)
            // Preserve `0000:053C` bit 7 (24.8 kHz 640×400 CRT flag).
            let prev_53c = bus.peek_conv_ram8(0x053C);
            bus.write_conv_ram8(0x053C, (prev_53c & 0x80) | (al & 0x7F));
            if (al & 0x01) != 0 {
                bus.video.master_gdc.lines_per_row = 20;
                bus.write_conv_ram8(0x053B, 20);
            } else {
                bus.video.master_gdc.lines_per_row = 16;
                bus.write_conv_ram8(0x053B, 25);
            }
            // Mode F/F1 bit 2 (`0x04`): `1` = 40 columns, `0` = 80 columns
            if (al & 0x02) != 0 {
                bus.video.mode_ff1 |= 0x04;
            } else {
                bus.video.mode_ff1 &= !0x04;
            }
            // Mode F/F1 bit 0 (`0x01`, ATR-SEL): `1` = 2×4 Semi-Graphic (`GR`), `0` = Vertical Line (`VL`)
            if (al & 0x04) != 0 {
                bus.video.mode_ff1 |= 0x01;
            } else {
                bus.video.mode_ff1 &= !0x01;
            }
            // Mode F/F1 bit 5 (`0x20`, KAC): `1` = dot access, `0` = code access
            if (al & 0x08) != 0 {
                bus.video.mode_ff1 |= 0x20;
            } else {
                bus.video.mode_ff1 &= !0x20;
            }
        }
        0x0B => {
            // Get CRT mode -> `AL`
            let mode = bus.peek_conv_ram8(0x053C);
            cpu.set_reg16(reg::AX, (cpu.reg16(reg::AX) & 0xFF00) | u16::from(mode));
        }
        0x0C => {
            // Start text CRT display
            bus.video.master_gdc.display_enabled = true;
            bus.video.mode_ff1 |= 0x80;
        }
        0x0D => {
            // Stop text CRT display
            bus.video.master_gdc.display_enabled = false;
        }
        0x0E => {
            // Set single text display area (`DX = byte offset`)
            let dx = cpu.reg16(reg::DX);
            bus.video.master_gdc.scroll_start[0] = u32::from(dx >> 1);
        }
        0x0F => {
            // Set multi text display area (accepted cleanly)
            let dx = cpu.reg16(reg::DX);
            bus.video.master_gdc.scroll_start[0] = u32::from(dx >> 1);
        }
        0x10 => {
            // Set cursor blink (`AL = 0` blink, `1` steady)
            bus.video.master_gdc.cursor_blink = (al & 1) == 0;
        }
        0x11 => {
            bus.video.master_gdc.cursor_enabled = true;
        }
        0x12 => {
            bus.video.master_gdc.cursor_enabled = false;
        }
        0x13 => {
            // Move text cursor (`DX` = byte offset in TVRAM -> word addr = DX / 2)
            let dx = cpu.reg16(reg::DX);
            bus.video.master_gdc.cursor_addr = u32::from(dx >> 1);
        }
        0x14 => {
            // Read CG font glyph (`DX` = JIS/ANK code, `BX:CX` = destination buffer)
            let dx = cpu.reg16(reg::DX);
            let seg_val = cpu.reg16(reg::BX);
            let off_val = cpu.reg16(reg::CX);
            let phys_base = (u32::from(seg_val) << 4).wrapping_add(u32::from(off_val));
            if dx <= 0x00FF {
                // 8×16 ANK: 2-byte header `(1, 2)` + 16 bytes
                bus.write_phys_dma(phys_base, 1);
                bus.write_phys_dma(phys_base + 1, 2);
                for row in 0..16u8 {
                    let b = bus.video.read_cg_glyph(0, dx as u8, row, false);
                    bus.write_phys_dma(phys_base + 2 + u32::from(row), b);
                }
            } else {
                // 16×16 JIS Kanji: 2-byte header `(2, 2)` + 32 bytes (left, right per row)
                let jis_hi = ((dx >> 8) & 0x7F) as u8;
                let jis_lo = (dx & 0x7F) as u8;
                let code_hi = jis_hi.saturating_sub(0x20);
                bus.write_phys_dma(phys_base, 2);
                bus.write_phys_dma(phys_base + 1, 2);
                for row in 0..16u8 {
                    let left = bus.video.read_cg_glyph(code_hi, jis_lo, row, false);
                    let right = bus.video.read_cg_glyph(code_hi, jis_lo, row, true);
                    let dst = phys_base + 2 + u32::from(row) * 2;
                    bus.write_phys_dma(dst, left);
                    bus.write_phys_dma(dst + 1, right);
                }
            }
            cpu.dirty_overflow = true;
        }
        0x16 => {
            // Clear TVRAM (`DL = char`, `DH = attr`)
            let dx = cpu.reg16(reg::DX);
            bus.video.clear_text((dx & 0xFF) as u8, (dx >> 8) as u8);
            bus.mark_tvram_dirty();
        }
        0x40 => {
            // Start graphics CRT display
            bus.video.slave_gdc.display_enabled = true;
        }
        0x41 => {
            // Stop graphics CRT display
            bus.video.slave_gdc.display_enabled = false;
        }
        0x42 => {
            // Set graphics display area (`CH`: bit 7 = 400-line/200-line, bit 6 = color/mono,
            // bit 5 = 200-line lower/upper half, bit 4 = display page).
            let ch = (cpu.reg16(reg::CX) >> 8) as u8;
            bus.video.disp_page = (ch >> 4) & 1;
            if (ch & 0x80) != 0 {
                bus.video.slave_gdc.lines_per_row = 1;
                bus.video.slave_gdc.active_lines = 400;
                bus.video.slave_gdc.scroll_start[0] = 0;
                bus.video.slave_gdc.scroll_lines = [400, 0, 0, 0];
            } else {
                bus.video.slave_gdc.lines_per_row = 2;
                bus.video.slave_gdc.active_lines = 200;
                bus.video.slave_gdc.scroll_start[0] = if (ch & 0x20) != 0 { 8000 } else { 0 };
                bus.video.slave_gdc.scroll_lines = [200, 0, 0, 0];
            }
            bus.video.slave_gdc.display_enabled = true;
        }
        _ => {}
    }
}

/// `INT 19h`: RS-232C Serial BIOS services.
fn handle_int19(bus: &mut Pc98Bus, cpu: &mut X86State) {
    let ah = (cpu.reg16(reg::AX) >> 8) as u8;
    let al = (cpu.reg16(reg::AX) & 0xFF) as u8;
    match ah {
        0x00 | 0x05 => {
            // Init / control -> OK (`AH = 0`)
            cpu.set_reg16(reg::AX, u16::from(al));
        }
        0x02 => {
            // Status -> ready (`CH = 0x85`, `CL = 0x00`, `AH = 0`)
            cpu.set_reg16(reg::CX, 0x8500);
            cpu.set_reg16(reg::AX, u16::from(al));
        }
        0x03 => {
            // Send char `CL`
            bus.chipset.serial_tx_last = (cpu.reg16(reg::CX) & 0xFF) as u8;
            cpu.set_reg16(reg::AX, u16::from(al));
        }
        0x04 => {
            // Receive char -> empty (`AH = 0x03` timeout/no data)
            cpu.set_reg16(reg::AX, 0x0300 | u16::from(al));
        }
        _ => {
            cpu.set_reg16(reg::AX, u16::from(al));
        }
    }
}

/// `INT 1Ah`: Printer BIOS services.
fn handle_int1a(cpu: &mut X86State) {
    let ah = (cpu.reg16(reg::AX) >> 8) as u8;
    let al = (cpu.reg16(reg::AX) & 0xFF) as u8;
    match ah {
        0x10..=0x12 => {
            // Ready (`AH = 0x01`)
            cpu.set_reg16(reg::AX, 0x0100 | u16::from(al));
        }
        _ => {
            cpu.set_reg16(reg::AX, 0x0100 | u16::from(al));
        }
    }
}

/// `INT 1Bh`: PC-98 FDD (`0x90/0x91`, `0x70/0x71`) & SASI/IDE HDD (`0x80/0x81`) Disk BIOS.
fn handle_int1b(bus: &mut Pc98Bus, cpu: &mut X86State) {
    let ax = cpu.reg16(reg::AX);
    let ah = (ax >> 8) as u8;
    let daua = (ax & 0xFF) as u8;
    let bx = cpu.reg16(reg::BX);
    let cx = cpu.reg16(reg::CX);
    let dx = cpu.reg16(reg::DX);
    let bp = cpu.reg16(reg::BP);
    let es_base = cpu.segs[seg::ES].base;

    let set_status = |cpu: &mut X86State, err: u8| {
        cpu.set_reg16(reg::AX, (u16::from(err) << 8) | u16::from(daua));
        cpu.set_flag(eflags::CF, err != 0);
    };

    let dev_class = daua & 0xF0;
    let unit = usize::from(daua & 0x0F);

    // ---- SASI / IDE Hard Disk (`DA/UA = 0x80..=0x83` CHS, `0x00..=0x03` 21-bit LBA) ----
    if dev_class == 0x80 || dev_class == 0x00 {
        if unit != 0 || bus.storage.hdd0.is_none() {
            set_status(cpu, 0x60); // Not ready
            return;
        }
        let geom = bus.storage.hdd0_geom;
        let is_lba = dev_class == 0x00;

        let resolve_hdd_lba = |cx: u16, dx: u16| -> Option<u64> {
            if is_lba {
                let lba = (u64::from(dx & 0x001F) << 16) | u64::from(cx);
                if lba < geom.total_sectors() {
                    Some(lba)
                } else {
                    None
                }
            } else {
                geom.chs_to_lba(cx, (dx >> 8) as u8, (dx & 0xFF) as u8)
            }
        };

        // `AH = 0x84`: Sense HDD Geometry -> `BX=sector_size, CX=cyls, DH=heads, DL=sectors`
        if ah == 0x84 {
            cpu.set_reg16(reg::BX, geom.sector_size);
            cpu.set_reg16(reg::CX, geom.cylinders);
            cpu.set_reg16(
                reg::DX,
                ((geom.heads & 0xFF) << 8) | (geom.sectors_per_track & 0xFF),
            );
            set_status(cpu, 0x00);
            return;
        }

        let cmd = ah & 0x0F;
        match cmd {
            0x01 => {
                // Verify Data
                if resolve_hdd_lba(cx, dx).is_some() {
                    set_status(cpu, 0x00);
                } else {
                    set_status(cpu, 0xC0);
                }
            }
            0x03 | 0x04 | 0x07 | 0x0E | 0x0F => {
                // Init / Sense / Recalibrate / Mode Set-Sense (`0x0E`/`0x8E`) / Seek -> Ready
                set_status(cpu, 0x00);
            }
            0x06 => {
                // Read Data (CHS `0x80` or 21-bit LBA `0x00`), `BX = bytes`, `ES:BP = buf`
                let Some(lba) = resolve_hdd_lba(cx, dx) else {
                    set_status(cpu, 0xC0);
                    return;
                };
                let byte_len = if bx == 0 { 65536usize } else { usize::from(bx) };
                let mut tmp = vec![0u8; byte_len];
                if bus.storage.hdd_read_lba(lba, &mut tmp).is_err() {
                    set_status(cpu, 0xC0);
                    return;
                }
                let dst_base = es_base.wrapping_add(u32::from(bp));
                for (i, &b) in tmp.iter().enumerate() {
                    bus.write_phys_dma(dst_base.wrapping_add(i as u32), b);
                }
                cpu.dirty_overflow = true;
                set_status(cpu, 0x00);
            }
            0x05 => {
                // Write Data (CHS `0x80` or 21-bit LBA `0x00`), `BX = bytes`, `ES:BP = buf`
                let Some(lba) = resolve_hdd_lba(cx, dx) else {
                    set_status(cpu, 0xC0);
                    return;
                };
                let byte_len = if bx == 0 { 65536usize } else { usize::from(bx) };
                let src_base = es_base.wrapping_add(u32::from(bp));
                let mut tmp = vec![0u8; byte_len];
                for (i, slot) in tmp.iter_mut().enumerate() {
                    *slot = bus.read_phys_dma(src_base.wrapping_add(i as u32));
                }
                if bus.storage.hdd_write_lba(lba, &tmp).is_err() {
                    set_status(cpu, 0xC0);
                    return;
                }
                set_status(cpu, 0x00);
            }
            0x0D => {
                // Format Track -> zero-fill track sectors via CoW overlay
                let track_lba = if is_lba {
                    resolve_hdd_lba(cx, dx)
                } else {
                    geom.chs_to_lba(cx, (dx >> 8) as u8, 0)
                };
                if let Some(lba) = track_lba {
                    let zeros = vec![
                        0u8;
                        usize::from(geom.sectors_per_track)
                            * usize::from(geom.sector_size)
                    ];
                    let _ = bus.storage.hdd_write_lba(lba, &zeros);
                }
                set_status(cpu, 0x00);
            }
            _ => {
                set_status(cpu, 0x00);
            }
        }
        return;
    }

    // ---- Floppy Disk (`DA/UA = 0x90/0x91` 1 MB 2HD, `0x70/0x71` 640 KB 2DD, `0x30/0x31` 1.44 MB) ----
    if matches!(dev_class, 0x90 | 0x70 | 0x30) {
        if unit >= 2 || !bus.storage.fdc.is_disk_mounted(unit) {
            set_status(cpu, 0x60); // Not ready
            return;
        }
        let geom = bus.storage.fdd_effective_geometry(unit);
        let cmd = ah & 0x0F;
        // Authentic PC-98 `INT 1Bh` FDD bit 6 (`MF`): `1` = MFM double-density, `0` = FM single-density.
        let mfm = (ah & 0x40) != 0;
        match cmd {
            0x03 => {
                // Initialize drive
                set_status(cpu, 0x00);
            }
            0x04 => {
                // Sense FDD status (`CF = 0`, `AH` bit 0 = `1` for double-sided 2HD/2DD media)
                let ah_sense = if geom.sides >= 2 { 0x01u8 } else { 0x00u8 };
                cpu.set_reg16(reg::AX, (u16::from(ah_sense) << 8) | u16::from(daua));
                cpu.set_flag(eflags::CF, false);
            }
            0x07 => {
                // Recalibrate -> seek to cylinder 0
                bus.storage.hle_fdd_seek(unit, 0);
                set_status(cpu, 0x00);
            }
            0x0F => {
                // Seek -> seek to cylinder `CL`
                let cyl = (cx & 0xFF) as u8;
                bus.storage.hle_fdd_seek(unit, cyl);
                set_status(cpu, 0x00);
            }
            0x06 | 0x0E => {
                // Read Data / Read Diagnostic
                let n_code = (cx >> 8) as u8;
                let cyl = (cx & 0xFF) as u8;
                let head = (dx >> 8) as u8;
                let rec = (dx & 0xFF) as u8;
                let byte_len = if bx == 0 {
                    usize::from(geom.sector_size)
                } else {
                    usize::from(bx)
                };
                let mut tmp = vec![0u8; byte_len];
                match bus
                    .storage
                    .hle_fdd_read_with_mfm(unit, cyl, head, rec, n_code, mfm, &mut tmp)
                {
                    Ok(_) => {
                        let dst_base = es_base.wrapping_add(u32::from(bp));
                        for (i, &b) in tmp.iter().enumerate() {
                            bus.write_phys_dma(dst_base.wrapping_add(i as u32), b);
                        }
                        cpu.dirty_overflow = true;
                        set_status(cpu, 0x00);
                    }
                    Err(code) => set_status(cpu, code),
                }
            }
            0x05 => {
                // Write Data
                let n_code = (cx >> 8) as u8;
                let cyl = (cx & 0xFF) as u8;
                let head = (dx >> 8) as u8;
                let rec = (dx & 0xFF) as u8;
                let byte_len = if bx == 0 {
                    usize::from(geom.sector_size)
                } else {
                    usize::from(bx)
                };
                let src_base = es_base.wrapping_add(u32::from(bp));
                let mut tmp = vec![0u8; byte_len];
                for (i, slot) in tmp.iter_mut().enumerate() {
                    *slot = bus.read_phys_dma(src_base.wrapping_add(i as u32));
                }
                match bus
                    .storage
                    .hle_fdd_write_with_mfm(unit, cyl, head, rec, n_code, mfm, &tmp)
                {
                    Ok(_) => set_status(cpu, 0x00),
                    Err(code) => set_status(cpu, code),
                }
            }
            0x0A => {
                // Read ID -> seek to `CL` first when SEEK bit (`AH` bit 4 = `0x10`) is set,
                // then return `CH=N, CL=C, DH=H, DL=R` matching actual track density (`mfm`).
                if (ah & 0x10) != 0 {
                    let cyl = (cx & 0xFF) as u8;
                    bus.storage.hle_fdd_seek(unit, cyl);
                }
                let head = (dx >> 8) as u8;
                match bus.storage.hle_fdd_read_id(unit, head, mfm) {
                    Ok((c, h, r, n)) => {
                        cpu.set_reg16(reg::CX, (u16::from(n) << 8) | u16::from(c));
                        cpu.set_reg16(reg::DX, (u16::from(h) << 8) | u16::from(r));
                        set_status(cpu, 0x00);
                    }
                    Err(code) => set_status(cpu, code),
                }
            }
            0x0D => {
                // Format Track -> zero-fill track sectors cleanly
                let n_code = (cx >> 8) as u8;
                let cyl = (cx & 0xFF) as u8;
                let head = (dx >> 8) as u8;
                let fill = (dx & 0xFF) as u8;
                let track_bytes =
                    vec![fill; usize::from(geom.sectors_per_track) * usize::from(geom.sector_size)];
                let _ = bus.storage.hle_fdd_write_with_mfm(
                    unit,
                    cyl,
                    head,
                    1,
                    n_code,
                    mfm,
                    &track_bytes,
                );
                set_status(cpu, 0x00);
            }
            _ => set_status(cpu, 0x00),
        }
        return;
    }

    set_status(cpu, 0x40); // Invalid equipment
}

/// `INT 1Ch`: Calendar RTC BIOS (`AH=00h` read 6-byte BCD into `ES:BX`, `AH=01h` set from `ES:BX`).
fn handle_int1c(bus: &mut Pc98Bus, cpu: &mut X86State) {
    let ah = (cpu.reg16(reg::AX) >> 8) as u8;
    let bx = cpu.reg16(reg::BX);
    let phys_base = cpu.segs[seg::ES].base.wrapping_add(u32::from(bx));
    match ah {
        0x00 => {
            let bytes = bus.chipset.rtc.to_int1c_bytes();
            for (i, &b) in bytes.iter().enumerate() {
                bus.write_phys_dma(phys_base.wrapping_add(i as u32), b);
            }
            cpu.dirty_overflow = true;
        }
        0x01 => {
            let mut bytes = [0u8; 6];
            for (i, slot) in bytes.iter_mut().enumerate() {
                *slot = bus.read_phys_dma(phys_base.wrapping_add(i as u32));
            }
            bus.chipset.rtc.set_from_int1c_bytes(bytes);
        }
        _ => {}
    }
}

/// `INT 1Fh`: Extended Memory Block Move (`AH=90h`, `CX` bytes, 48-byte GDT at `ES:SI`).
fn handle_int1f(bus: &mut Pc98Bus, cpu: &mut X86State) {
    let ah = (cpu.reg16(reg::AX) >> 8) as u8;
    if ah != 0x90 {
        return;
    }
    let gdt_base = cpu.segs[seg::ES]
        .base
        .wrapping_add(u32::from(cpu.reg16(reg::SI)));
    let read_desc_base = |bus: &Pc98Bus, off: u32| -> u32 {
        let a = gdt_base.wrapping_add(off);
        let b2 = u32::from(bus.read_phys_dma(a + 2));
        let b3 = u32::from(bus.read_phys_dma(a + 3));
        let b4 = u32::from(bus.read_phys_dma(a + 4));
        let b7 = u32::from(bus.read_phys_dma(a + 7));
        b2 | (b3 << 8) | (b4 << 16) | (b7 << 24)
    };
    let src_addr = read_desc_base(bus, 0x10);
    let dst_addr = read_desc_base(bus, 0x18);
    let count = usize::from(cpu.reg16(reg::CX));
    let mut tmp = vec![0u8; count];
    for (i, slot) in tmp.iter_mut().enumerate() {
        *slot = bus.read_phys_dma(src_addr.wrapping_add(i as u32));
    }
    for (i, &b) in tmp.iter().enumerate() {
        bus.write_phys_dma(dst_addr.wrapping_add(i as u32), b);
    }
    cpu.dirty_overflow = true;
    cpu.set_reg16(reg::AX, cpu.reg16(reg::AX) & 0x00FF);
    cpu.set_flag(eflags::CF, false);
}
