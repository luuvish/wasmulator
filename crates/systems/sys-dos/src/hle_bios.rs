// SPDX-License-Identifier: MIT
//! Complete clean-room IBM PC / AT HLE System BIOS (`$F0000..=$FFFFF`, 64 KiB) &
//! VGA/VBE Option ROM (`$C0000..=$C7FFF`, 32 KiB) — zero proprietary ROM bytes.
//!
//! Services implemented:
//! - Hardware IRQ default stubs (`INT 08h` PIT 18.2 Hz + `INT 1Ch`, `INT 09h` KBD -> BDA)
//! - `INT 10h` CGA/EGA/VGA Video BIOS + **SVGA VESA VBE 2.0 (`AX=4F00h..4F0Ah`)**
//! - `INT 11h` Equipment List, `INT 12h` Conventional Memory Size (`640 KiB`)
//! - `INT 13h` Floppy (`00h`/`01h`) & Hard Disk (`80h`) CHS + LBA Extensions (`41h..48h`)
//! - `INT 14h` Serial BIOS, `INT 15h` Extended Memory (`87h`/`88h`/`E801h`/`E820h`),
//!   Joystick (`84h`), Wait (`86h`), SysConfig (`C0h`), PS/2 Mouse (`C2h`)
//! - `INT 16h` Keyboard BIOS (`00h`/`01h`/`02h`/`05h`/`10h`/`11h`/`12h`)
//! - `INT 17h` Printer Stub, `INT 19h` Bootstrap Loader, `INT 1Ah` Tick Count & RTC BCD.
//!
//! Seamlessly bypassed when optional local BYO `"dos-bios"` / `"dos-vgabios"` ROMs are mounted.

use wasmulator_cpu_x86::{eflags, reg, seg, SegmentReg, X86Bus, X86State};

/// 8-bit x86 register indices matching `X86State::reg8` / `set_reg8`.
pub(crate) mod reg8 {
    pub const AL: u8 = 0;
    pub const CL: u8 = 1;
    pub const DL: u8 = 2;
    pub const BL: u8 = 3;
    pub const AH: u8 = 4;
    pub const CH: u8 = 5;
    pub const DH: u8 = 6;
    pub const BH: u8 = 7;
}

use crate::bus::DosBus;
use crate::chipset::{from_bcd, to_bcd};
use crate::cp437_font::{build_font_8x14, build_font_8x16, build_font_8x8};
use crate::video::{vbe_mode_geometry, vga_font_block_offset, VBE_LFB_PHYS_BASE};

/// Clean-room HLE System BIOS ROM size (`64 KiB` mapped at `$F0000..=$FFFFF`).
pub const HLE_BIOS_ROM_BYTES: usize = 64 * 1024;
/// Clean-room HLE VGA BIOS Option ROM size (`32 KiB` mapped at `$C0000..=$C7FFF`).
pub const HLE_VGABIOS_ROM_BYTES: usize = 32 * 1024;
/// Segment of clean-room HLE BIOS ROM (`0xF000:0000`).
pub const HLE_BIOS_SEG: u16 = 0xF000;
/// Segment of clean-room HLE VGA BIOS Option ROM (`0xC000:0000`).
pub const HLE_VGABIOS_SEG: u16 = 0xC000;

/// Dedicated trap offsets inside `0xF000` HLE BIOS ROM (`0xC4 0xC4` hypercall + `IRET` / `RETF`).
pub mod stub_off {
    pub const IRET: u16 = 0x0000;
    pub const MASTER_EOI: u16 = 0x0010;
    pub const SLAVE_EOI: u16 = 0x0020;
    pub const INT_08: u16 = 0x0040;
    pub const INT_09: u16 = 0x0048;
    pub const INT_10: u16 = 0x0050;
    pub const INT_11: u16 = 0x0058;
    pub const INT_12: u16 = 0x0060;
    pub const INT_13: u16 = 0x0068;
    pub const INT_14: u16 = 0x0070;
    pub const INT_15: u16 = 0x0078;
    pub const INT_16: u16 = 0x0080;
    pub const INT_17: u16 = 0x0088;
    pub const INT_19: u16 = 0x0090;
    pub const INT_1A: u16 = 0x0098;
    pub const INT_20: u16 = 0x00A0;
    pub const INT_21: u16 = 0x00A8;
    pub const INT_27: u16 = 0x00B0;
    pub const INT_2F: u16 = 0x00B8;
    pub const INT_33: u16 = 0x00C0;
    pub const INT_67: u16 = 0x00C8;
    pub const XMS_ENTRY: u16 = 0x0100;
    pub const DPMI_SWITCH: u16 = 0x0110;
    pub const VBE_BANK_FN: u16 = 0x0120;
    pub const VBE_PM_TABLE: u16 = 0x0140;
    pub const VBE_OEM_STR: u16 = 0x0180;
    pub const VBE_MODE_LIST: u16 = 0x01C0;
    pub const SYS_CONFIG_TBL: u16 = 0x0200;
    pub const HALT_IDLE_LOOP: u16 = 0x0240;
}

/// Offsets inside `0xC000` VGA BIOS ROM for embedded clean-room CP437 fonts.
pub mod vga_rom_off {
    pub const FONT_8X8: u16 = 0x1000;
    pub const FONT_8X14: u16 = 0x2000;
    pub const FONT_8X16: u16 = 0x3000;
}

/// Builds the 64 KiB clean-room HLE System BIOS ROM (`$F0000..=$FFFFF`).
pub fn build_hle_bios_rom() -> Vec<u8> {
    let mut rom = vec![0x90u8; HLE_BIOS_ROM_BYTES];

    // 0xF000:0000 -> IRET
    rom[usize::from(stub_off::IRET)] = 0xCF;

    // 0xF000:0010 -> PUSH AX; MOV AL, 0x20; OUT 0x20, AL; POP AX; IRET
    let master_eoi = [0x50, 0xB0, 0x20, 0xE6, 0x20, 0x58, 0xCF];
    rom[usize::from(stub_off::MASTER_EOI)..usize::from(stub_off::MASTER_EOI) + master_eoi.len()]
        .copy_from_slice(&master_eoi);

    // 0xF000:0020 -> PUSH AX; MOV AL, 0x20; OUT 0xA0, AL; OUT 0x20, AL; POP AX; IRET
    let slave_eoi = [0x50, 0xB0, 0x20, 0xE6, 0xA0, 0xE6, 0x20, 0x58, 0xCF];
    rom[usize::from(stub_off::SLAVE_EOI)..usize::from(stub_off::SLAVE_EOI) + slave_eoi.len()]
        .copy_from_slice(&slave_eoi);

    // Dedicated HLE interrupt trap stubs (`0xC4 0xC4` hypercall + `0xCF` IRET)
    let trap_iret = [0xC4, 0xC4, 0xCF];
    for off in [
        stub_off::INT_09,
        stub_off::INT_10,
        stub_off::INT_11,
        stub_off::INT_12,
        stub_off::INT_13,
        stub_off::INT_14,
        stub_off::INT_15,
        stub_off::INT_16,
        stub_off::INT_17,
        stub_off::INT_19,
        stub_off::INT_1A,
        stub_off::INT_20,
        stub_off::INT_21,
        stub_off::INT_27,
        stub_off::INT_2F,
        stub_off::INT_33,
        stub_off::INT_67,
    ] {
        let p = usize::from(off);
        rom[p..p + 3].copy_from_slice(&trap_iret);
    }
    // `INT 08h` chains user timer tick `INT 1Ch` after updating BDA ticks & sending Master EOI (`DOS-14`)!
    let int08_p = usize::from(stub_off::INT_08);
    rom[int08_p..int08_p + 5].copy_from_slice(&[0xC4, 0xC4, 0xCD, 0x1C, 0xCF]);

    // Far-call trap stubs (`0xC4 0xC4` hypercall + `0xCB` RETF) for XMS, DPMI switch, VBE bank fn
    // XMS entry begins with standard `EB 03 90 90 90` hookable header required by XMS 3.0 spec!
    let xms_p = usize::from(stub_off::XMS_ENTRY);
    rom[xms_p..xms_p + 8].copy_from_slice(&[0xEB, 0x03, 0x90, 0x90, 0x90, 0xC4, 0xC4, 0xCB]);

    let dpmi_p = usize::from(stub_off::DPMI_SWITCH);
    rom[dpmi_p..dpmi_p + 3].copy_from_slice(&[0xC4, 0xC4, 0xCB]);

    let vbe_bank_p = usize::from(stub_off::VBE_BANK_FN);
    rom[vbe_bank_p..vbe_bank_p + 3].copy_from_slice(&[0xC4, 0xC4, 0xCB]);

    // VBE 2.0 Protected-Mode Interface table (`INT 10h AX=4F0Ah`)
    let pm_p = usize::from(stub_off::VBE_PM_TABLE);
    rom[pm_p..pm_p + 8].copy_from_slice(&[
        0x08, 0x00, // offset to SetWindow
        0x0B, 0x00, // offset to SetDisplayStart
        0x0E, 0x00, // offset to SetPaletteData
        0x00, 0x00, // no I/O privilege table needed
    ]);
    // 3× PM hypercall stubs (`0xC4 0xC4; RET`)
    rom[pm_p + 8..pm_p + 11].copy_from_slice(&[0xC4, 0xC4, 0xC3]);
    rom[pm_p + 11..pm_p + 14].copy_from_slice(&[0xC4, 0xC4, 0xC3]);
    rom[pm_p + 14..pm_p + 17].copy_from_slice(&[0xC4, 0xC4, 0xC3]);

    // VBE OEM string
    let oem = b"wasmulator Clean-Room VESA VBE 2.0\0";
    let oem_p = usize::from(stub_off::VBE_OEM_STR);
    rom[oem_p..oem_p + oem.len()].copy_from_slice(oem);

    // VBE supported mode list (`u16 LE` terminated by `0xFFFF`)
    let modes: [u16; 11] = [
        0x100, 0x101, 0x103, 0x110, 0x111, 0x112, 0x113, 0x114, 0x115, 0x120, 0xFFFF,
    ];
    let mut mp = usize::from(stub_off::VBE_MODE_LIST);
    for m in modes {
        rom[mp..mp + 2].copy_from_slice(&m.to_le_bytes());
        mp += 2;
    }

    // INT 15h AH=C0h System Configuration Table (10 bytes: length 8 + AT model 0xFC)
    let cfg_p = usize::from(stub_off::SYS_CONFIG_TBL);
    rom[cfg_p..cfg_p + 10].copy_from_slice(&[
        0x08, 0x00, // table length = 8
        0xFC, // IBM PC/AT model byte
        0x01, // submodel
        0x00, // BIOS revision
        0x70, // Dual PIC + RTC + PS/2 mouse pointing device present
        0x00, 0x00, 0x00, 0x00,
    ]);

    // 0xF000:0240 -> Safe HLT idle loop (`STI; HLT; JMP -3`)
    let hlt_p = usize::from(stub_off::HALT_IDLE_LOOP);
    rom[hlt_p..hlt_p + 4].copy_from_slice(&[0xFB, 0xF4, 0xEB, 0xFC]);

    // Reset vector at 0xF000:FFF0 (`JMP FAR F000:0090` -> INT 19h bootstrap)
    rom[0xFFF0..0xFFF5].copy_from_slice(&[0xEA, 0x90, 0x00, 0x00, 0xF0]);
    // Standard AT model byte at 0xF000:FFFE
    rom[0xFFFE] = 0xFC;
    rom[0xFFFF] = 0x00;

    rom
}

/// Builds the 32 KiB clean-room HLE VGA BIOS Option ROM (`$C0000..=$C7FFF`) embedding
/// our clean-room CP437 8×8, 8×14, and 8×16 bitmap fonts.
pub fn build_hle_vgabios_rom() -> Vec<u8> {
    let mut rom = vec![0x00u8; HLE_VGABIOS_ROM_BYTES];
    // Standard PCI/ISA Option ROM signature (`55 AA`, size 64 × 512 = 32 KiB, `CB` RETF init)
    rom[0] = 0x55;
    rom[1] = 0xAA;
    rom[2] = 64;
    rom[3] = 0xCB;
    let banner = b"wasmulator Clean-Room VGA/VBE2 BIOS\0";
    rom[0x10..0x10 + banner.len()].copy_from_slice(banner);

    let f8 = build_font_8x8();
    let f14 = build_font_8x14();
    let f16 = build_font_8x16();
    rom[usize::from(vga_rom_off::FONT_8X8)..usize::from(vga_rom_off::FONT_8X8) + f8.len()]
        .copy_from_slice(&f8);
    rom[usize::from(vga_rom_off::FONT_8X14)..usize::from(vga_rom_off::FONT_8X14) + f14.len()]
        .copy_from_slice(&f14);
    rom[usize::from(vga_rom_off::FONT_8X16)..usize::from(vga_rom_off::FONT_8X16) + f16.len()]
        .copy_from_slice(&f16);
    rom
}

/// Writes an IVT entry (`offset`, `segment`) at vector `vec`.
#[inline]
pub fn write_ivt(bus: &mut DosBus, vec: u8, seg: u16, off: u16) {
    let addr = u32::from(vec) * 4;
    bus.write_conv_ram16(addr, off);
    bus.write_conv_ram16(addr + 2, seg);
}

/// Initializes IVT (`0000:0000..03FF`), BDA (`0040:0000..00FF`), and boots the highest-priority
/// target: EXEC slot 4 -> Bootable FDD_A -> Bootable HDD_C -> built-in clean-room smoke!
pub fn init_hle_bios_and_boot(cpu: &mut X86State, bus: &mut DosBus) {
    // 1. Initialize all 256 IVT vectors to generic IRET
    for v in 0..=255u8 {
        write_ivt(bus, v, HLE_BIOS_SEG, stub_off::IRET);
    }

    // Hardware IRQ vectors (Master 0x08..0x0F, Slave 0x70..0x77)
    for v in 0x08..=0x0Fu8 {
        write_ivt(bus, v, HLE_BIOS_SEG, stub_off::MASTER_EOI);
    }
    for v in 0x70..=0x77u8 {
        write_ivt(bus, v, HLE_BIOS_SEG, stub_off::SLAVE_EOI);
    }
    write_ivt(bus, 0x08, HLE_BIOS_SEG, stub_off::INT_08);
    write_ivt(bus, 0x09, HLE_BIOS_SEG, stub_off::INT_09);

    // BIOS & DOS HLE service vectors
    write_ivt(bus, 0x10, HLE_BIOS_SEG, stub_off::INT_10);
    write_ivt(bus, 0x11, HLE_BIOS_SEG, stub_off::INT_11);
    write_ivt(bus, 0x12, HLE_BIOS_SEG, stub_off::INT_12);
    write_ivt(bus, 0x13, HLE_BIOS_SEG, stub_off::INT_13);
    write_ivt(bus, 0x14, HLE_BIOS_SEG, stub_off::INT_14);
    write_ivt(bus, 0x15, HLE_BIOS_SEG, stub_off::INT_15);
    write_ivt(bus, 0x16, HLE_BIOS_SEG, stub_off::INT_16);
    write_ivt(bus, 0x17, HLE_BIOS_SEG, stub_off::INT_17);
    write_ivt(bus, 0x19, HLE_BIOS_SEG, stub_off::INT_19);
    write_ivt(bus, 0x1A, HLE_BIOS_SEG, stub_off::INT_1A);
    write_ivt(bus, 0x1F, HLE_VGABIOS_SEG, vga_rom_off::FONT_8X8 + 128 * 8);
    write_ivt(bus, 0x20, HLE_BIOS_SEG, stub_off::INT_20);
    write_ivt(bus, 0x21, HLE_BIOS_SEG, stub_off::INT_21);
    write_ivt(bus, 0x27, HLE_BIOS_SEG, stub_off::INT_27);
    write_ivt(bus, 0x2F, HLE_BIOS_SEG, stub_off::INT_2F);
    write_ivt(bus, 0x33, HLE_BIOS_SEG, stub_off::INT_33);
    write_ivt(bus, 0x43, HLE_VGABIOS_SEG, vga_rom_off::FONT_8X16);
    write_ivt(bus, 0x67, HLE_BIOS_SEG, stub_off::INT_67);

    // 2. Initialize BIOS Data Area (`0040:0000..00FF` = phys `0x0400..0x04FF`)
    bus.write_conv_ram16(0x0400, 0x03F8); // COM1 base
    bus.write_conv_ram16(0x0402, 0x02F8); // COM2 base
    bus.write_conv_ram16(0x0408, 0x0378); // LPT1 base
    let equip: u16 = 0x4221
        | if bus.config.profile.has_vbe_lfb() {
            0x0002
        } else {
            0
        };
    bus.write_conv_ram16(0x0410, equip);
    bus.write_conv_ram16(0x0413, 640); // 640 KiB Conventional RAM
    bus.write_conv_ram16(0x041A, 0x001E); // Keyboard buffer head
    bus.write_conv_ram16(0x041C, 0x001E); // Keyboard buffer tail
    bus.write_conv_ram16(0x0480, 0x001E); // Keyboard buffer start
    bus.write_conv_ram16(0x0482, 0x003E); // Keyboard buffer end
    bus.write_conv_ram8(0x0449, 0x03); // Video mode 03h (80x25)
    bus.write_conv_ram16(0x044A, 80); // Columns
    bus.write_conv_ram16(0x044C, 4000); // Page size
    bus.write_conv_ram16(0x0463, 0x03D4); // Color CRTC base port
    bus.write_conv_ram8(0x0475, u8::from(bus.storage.hdd.is_some())); // HDD count
    bus.write_conv_ram8(0x0484, 24); // Rows - 1
    bus.write_conv_ram16(0x0485, 16); // Char height

    // Initialize clean-room DOS kernel MCB & VFS state
    bus.dos.reset_for_boot(bus.config.ext_ram_bytes());
    cpu.mark_smc_all();

    // 3. Boot priority: Direct EXEC (slot 4) -> Bootable FDD_A -> Bootable HDD_C -> Idle/Smoke
    if let Some(bytes) = bus.storage.exec_bytes.clone() {
        let name = bus
            .storage
            .exec_name
            .clone()
            .unwrap_or_else(|| String::from("APP.COM"));
        bus.dos.vfs_insert(&name, bytes.clone());
        if crate::hle_dos::load_dos_executable(cpu, bus, &bytes, "") {
            return;
        }
    }

    // Boot sector from FDD A: (`0x00`) if 0x55AA signature present
    let mut boot_sec = [0u8; 512];
    if bus
        .storage
        .fdd_read_chs(0, 0, 0, 1, 1, &mut boot_sec)
        .is_ok()
        && boot_sec[510] == 0x55
        && boot_sec[511] == 0xAA
    {
        for (i, &b) in boot_sec.iter().enumerate() {
            bus.write_conv_ram8(0x7C00 + i as u32, b);
        }
        setup_boot_sector_cpu(cpu, 0x00);
        return;
    }

    // Boot sector (MBR) from HDD C: (`0x80`) if 0x55AA signature present
    if bus.storage.hdd_read_lba(0, 1, &mut boot_sec).is_ok()
        && boot_sec[510] == 0x55
        && boot_sec[511] == 0xAA
    {
        for (i, &b) in boot_sec.iter().enumerate() {
            bus.write_conv_ram8(0x7C00 + i as u32, b);
        }
        setup_boot_sector_cpu(cpu, 0x80);
        return;
    }

    // Otherwise stay ready on clean HLT idle loop (machine will load synthetic smoke when active)
    cpu.segs[seg::CS] = SegmentReg::new_real_code(HLE_BIOS_SEG);
    cpu.segs[seg::DS] = SegmentReg::new_real(0);
    cpu.segs[seg::ES] = SegmentReg::new_real(0);
    cpu.segs[seg::SS] = SegmentReg::new_real(0x0050);
    cpu.set_reg16(reg::SP, 0x0400);
    cpu.eip = u32::from(stub_off::HALT_IDLE_LOOP);
    cpu.set_flag(eflags::IF, true);
}

fn setup_boot_sector_cpu(cpu: &mut X86State, boot_drive: u8) {
    cpu.segs[seg::CS] = SegmentReg::new_real_code(0x0000);
    cpu.segs[seg::DS] = SegmentReg::new_real(0x0000);
    cpu.segs[seg::ES] = SegmentReg::new_real(0x0000);
    cpu.segs[seg::SS] = SegmentReg::new_real(0x0000);
    cpu.set_reg16(reg::SP, 0x7C00);
    cpu.set_reg16(reg::DX, u16::from(boot_drive));
    cpu.eip = 0x7C00;
    cpu.set_flag(eflags::IF, true);
}

/// Updates the Carry Flag inside the stacked `IRET` frame (`[SS:SP + 4]`) as well as live `EFLAGS`.
#[inline]
pub fn set_iret_cf(cpu: &mut X86State, bus: &mut DosBus, cf: bool) {
    cpu.set_flag(eflags::CF, cf);
    if !bus.dos.in_dpmi_rm_sim && (!cpu.is_pm() || cpu.is_v86()) {
        let sp = cpu.reg16(reg::SP);
        let flags_addr = cpu.segs[seg::SS]
            .base
            .wrapping_add(u32::from(sp.wrapping_add(4)));
        let mut fl = bus.read16(flags_addr);
        if cf {
            fl |= 0x0001;
        } else {
            fl &= !0x0001;
        }
        bus.write16(flags_addr, fl);
    }
}

/// Updates the Zero Flag inside the stacked `IRET` frame (`[SS:SP + 4]`) as well as live `EFLAGS`.
#[inline]
pub fn set_iret_zf(cpu: &mut X86State, bus: &mut DosBus, zf: bool) {
    cpu.set_flag(eflags::ZF, zf);
    if !bus.dos.in_dpmi_rm_sim && (!cpu.is_pm() || cpu.is_v86()) {
        let sp = cpu.reg16(reg::SP);
        let flags_addr = cpu.segs[seg::SS]
            .base
            .wrapping_add(u32::from(sp.wrapping_add(4)));
        let mut fl = bus.read16(flags_addr);
        if zf {
            fl |= 0x0040;
        } else {
            fl &= !0x0040;
        }
        bus.write16(flags_addr, fl);
    }
}

/// Returns `(buf_start, buf_end)` bounds for the BDA keyboard ring (`0040:001E..003E`).
#[inline]
fn bda_kbd_bounds(bus: &DosBus) -> (u16, u16) {
    let start = bus.peek_conv_ram16(0x0480);
    let end = bus.peek_conv_ram16(0x0482);
    if start >= 0x001E && end > start && end <= 0x0100 && ((end - start) & 1) == 0 {
        (start, end)
    } else {
        (0x001E, 0x003E)
    }
}

/// Pushes 1 BIOS key word `(scan << 8) | ascii` into BDA ring buffer `0040:001E..003D`.
pub fn bda_kbd_push(bus: &mut DosBus, word: u16) -> bool {
    let (start, end) = bda_kbd_bounds(bus);
    let mut head = bus.peek_conv_ram16(0x041A);
    let mut tail = bus.peek_conv_ram16(0x041C);
    if head < start || head >= end || ((head - start) & 1) != 0 {
        head = start;
        bus.write_conv_ram16(0x041A, head);
    }
    if tail < start || tail >= end || ((tail - start) & 1) != 0 {
        tail = start;
        bus.write_conv_ram16(0x041C, tail);
    }
    let next_tail = if tail + 2 >= end { start } else { tail + 2 };
    if next_tail == head {
        return false; // Ring full
    }
    bus.write_conv_ram16(0x0400 + u32::from(tail), word);
    bus.write_conv_ram16(0x041C, next_tail);
    true
}

/// Drains newly queued BIOS key words from `chipset.kbd.bios_key_fifo` into BDA `0040:001E..003D`
/// and syncs BDA shift flags (`0040:0017`).
pub fn sync_kbd_fifo_to_bda(bus: &mut DosBus) {
    bus.write_conv_ram16(0x0417, bus.chipset.kbd.shift_flags);
    while let Some(&word) = bus.chipset.kbd.bios_key_fifo.front() {
        if bda_kbd_push(bus, word) {
            let _ = bus.chipset.kbd.bios_key_fifo.pop_front();
        } else {
            break;
        }
    }
}

/// Peeks the next key word in the BDA keyboard ring `0040:001E..003D` without removing it.
pub fn bda_kbd_peek(bus: &mut DosBus) -> Option<u16> {
    sync_kbd_fifo_to_bda(bus);
    let (start, end) = bda_kbd_bounds(bus);
    let head = bus.peek_conv_ram16(0x041A);
    let tail = bus.peek_conv_ram16(0x041C);
    if head != tail && head >= start && head < end {
        Some(bus.peek_conv_ram16(0x0400 + u32::from(head)))
    } else {
        bus.chipset.kbd.bios_key_fifo.front().copied()
    }
}

/// Pops the next key word from the BDA keyboard ring `0040:001E..003D`.
pub fn bda_kbd_pop(bus: &mut DosBus) -> Option<u16> {
    sync_kbd_fifo_to_bda(bus);
    let (start, end) = bda_kbd_bounds(bus);
    let head = bus.peek_conv_ram16(0x041A);
    let tail = bus.peek_conv_ram16(0x041C);
    if head != tail && head >= start && head < end {
        let word = bus.peek_conv_ram16(0x0400 + u32::from(head));
        let next_head = if head + 2 >= end { start } else { head + 2 };
        bus.write_conv_ram16(0x041A, next_head);
        sync_kbd_fifo_to_bda(bus);
        return Some(word);
    }
    bus.chipset.kbd.bios_key_fifo.pop_front()
}

/// Clears both the BDA keyboard ring buffer and `bios_key_fifo`.
pub fn bda_kbd_clear(bus: &mut DosBus) {
    let head = bus.peek_conv_ram16(0x041A);
    bus.write_conv_ram16(0x041C, head);
    bus.chipset.kbd.bios_key_fifo.clear();
}

/// Main real-mode / V86 trap dispatcher invoked on `0xC4 0xC4` inside `0xF000:xxxx`.
pub fn handle_bios_trap(cs: u16, ip: u32, cpu: &mut X86State, bus: &mut DosBus) -> bool {
    if cs != HLE_BIOS_SEG || bus.byo_bios.is_some() {
        return false;
    }
    let off = (ip & 0xFFFF) as u16;
    match off {
        stub_off::INT_08 => handle_int_08(bus),
        stub_off::INT_09 => handle_int_09(bus),
        stub_off::INT_10 => handle_int_10(cpu, bus),
        stub_off::INT_11 => {
            let eq = bus.peek_conv_ram16(0x0410);
            cpu.set_reg16(reg::AX, eq);
        }
        stub_off::INT_12 => {
            let kb = bus.peek_conv_ram16(0x0413);
            cpu.set_reg16(reg::AX, kb);
        }
        stub_off::INT_13 => handle_int_13(cpu, bus),
        stub_off::INT_14 => handle_int_14(cpu, bus),
        stub_off::INT_15 => handle_int_15(cpu, bus),
        stub_off::INT_16 => handle_int_16(cpu, bus),
        stub_off::INT_17 => {
            // Printer status OK (not busy, selected, no error)
            cpu.set_reg8(reg8::AH, 0x90);
        }
        stub_off::INT_19 => init_hle_bios_and_boot(cpu, bus),
        stub_off::INT_1A => handle_int_1a(cpu, bus),
        stub_off::INT_20 => crate::hle_dos::handle_int_20(cpu, bus),
        stub_off::INT_21 => crate::hle_dos::handle_int_21(cpu, bus),
        stub_off::INT_27 => crate::hle_dos::handle_int_20(cpu, bus),
        stub_off::INT_2F => crate::hle_dos::handle_int_2f(cpu, bus),
        stub_off::INT_33 => crate::hle_dos::handle_int_33(cpu, bus),
        stub_off::INT_67 => crate::hle_dos::handle_int_67(cpu, bus),
        o if o == stub_off::XMS_ENTRY + 5 => crate::hle_dos::handle_xms_call(cpu, bus),
        stub_off::DPMI_SWITCH => {
            crate::hle_dos::handle_dpmi_enter_pm(cpu, bus);
            return true;
        }
        stub_off::VBE_BANK_FN => handle_vbe_window_call(cpu, bus),
        _ => return false,
    }
    // `cpu-x86` has already advanced `cpu.eip` past `0xC4 0xC4` onto the trailing `IRET` / `RETF`.
    true
}

/// `INT 08h` — PIT Ch0 18.2 Hz tick: increments BDA `0040:006C` tick counter + Master EOI.
fn handle_int_08(bus: &mut DosBus) {
    let lo = u32::from(bus.peek_conv_ram16(0x046C));
    let hi = u32::from(bus.peek_conv_ram16(0x046E));
    let mut ticks = (hi << 16) | lo;
    ticks = ticks.wrapping_add(1);
    if ticks >= 1_573_040 {
        ticks = 0;
        bus.write_conv_ram8(0x0470, 1); // Midnight rollover flag
    }
    bus.write_conv_ram16(0x046C, (ticks & 0xFFFF) as u16);
    bus.write_conv_ram16(0x046E, (ticks >> 16) as u16);
    bus.chipset.pic.write_master_cmd(0x20);
}

/// `INT 09h` — Keyboard IRQ 1: drains i8042 scan code, syncs BDA ring & shift flags, re-raises IRQ if more bytes queued, + Master EOI.
fn handle_int_09(bus: &mut DosBus) {
    let _sc = bus.chipset.kbd.read_data();
    if let Some(line) = bus.chipset.kbd.next_irq_after_read() {
        bus.chipset.pic.raise_irq(line);
    }
    sync_kbd_fifo_to_bda(bus);
    bus.chipset.pic.write_master_cmd(0x20);
}

// ============================================================================
// INT 10h — CGA / EGA / VGA Video BIOS & SVGA VESA VBE 2.0 (4F00h..4F0Ah)
// ============================================================================

pub fn handle_int_10(cpu: &mut X86State, bus: &mut DosBus) {
    let ah = cpu.reg8(reg8::AH);
    let al = cpu.reg8(reg8::AL);

    if ah == 0x4F {
        handle_vbe_int10(cpu, bus);
        return;
    }

    match ah {
        0x00 => {
            // Set Video Mode
            let clear = (al & 0x80) == 0;
            let mode = al & 0x7F;
            bus.video.set_bios_mode(mode, clear);
            bus.write_conv_ram8(0x0449, mode);
            let cols: u16 = if matches!(mode, 0x00 | 0x01 | 0x04 | 0x05 | 0x0D | 0x13) {
                40
            } else {
                80
            };
            bus.write_conv_ram16(0x044A, cols);
            bus.write_conv_ram16(0x0450, 0x0000); // Cursor (0,0) page 0
            bus.write_conv_ram8(0x0462, 0); // Active page 0
        }
        0x01 => {
            // Set Cursor Shape
            let ch = cpu.reg8(reg8::CH);
            let cl = cpu.reg8(reg8::CL);
            bus.video.crtc_regs[0x0A] = ch & 0x3F;
            bus.video.crtc_regs[0x0B] = cl & 0x1F;
            bus.write_conv_ram16(0x0460, u16::from_le_bytes([cl, ch]));
        }
        0x02 => {
            // Set Cursor Position (BH=page, DH=row, DL=col)
            let page = usize::from(cpu.reg8(reg8::BH) & 7);
            let row = cpu.reg8(reg8::DH);
            let col = cpu.reg8(reg8::DL);
            bus.write_conv_ram16(0x0450 + (page as u32) * 2, u16::from_le_bytes([col, row]));
            if page == 0 {
                let cols = bus.peek_conv_ram16(0x044A).max(40);
                let pos = u16::from(row) * cols + u16::from(col);
                bus.video.crtc_regs[0x0E] = (pos >> 8) as u8;
                bus.video.crtc_regs[0x0F] = (pos & 0xFF) as u8;
            }
        }
        0x03 => {
            // Get Cursor Position & Shape
            let page = usize::from(cpu.reg8(reg8::BH) & 7);
            let pos = bus.peek_conv_ram16(0x0450 + (page as u32) * 2);
            let shape = bus.peek_conv_ram16(0x0460);
            cpu.set_reg16(reg::DX, pos);
            cpu.set_reg16(reg::CX, shape);
        }
        0x05 => {
            // Select Active Display Page (update BDA 0040:0062, 0040:004E, and CRTC Start Address)
            let page = al & 7;
            bus.write_conv_ram8(0x0462, page);
            let page_bytes = bus.peek_conv_ram16(0x044C).max(4000);
            let page_stride = (page_bytes + 0x00FF) & !0x00FF; // align to 256-byte page boundary (0x1000 for 80x25)
            let page_off = u16::from(page).wrapping_mul(page_stride);
            bus.write_conv_ram16(0x044E, page_off);
            let word_start = page_off >> 1;
            bus.video.crtc_regs[0x0C] = (word_start >> 8) as u8;
            bus.video.crtc_regs[0x0D] = (word_start & 0xFF) as u8;
        }
        0x06 | 0x07 => {
            // Scroll Window Up (06h) / Down (07h) honoring dynamic BDA rows/cols (supports 80x43/80x50!)
            let lines = al;
            let attr = cpu.reg8(reg8::BH);
            let cols = usize::from(bus.peek_conv_ram16(0x044A).max(40));
            let max_col = cols.saturating_sub(1);
            let max_row = usize::from(bus.peek_conv_ram8(0x0484).max(24));
            let top = usize::from(cpu.reg8(reg8::CH)).min(max_row);
            let left = usize::from(cpu.reg8(reg8::CL)).min(max_col);
            let bot = usize::from(cpu.reg8(reg8::DH)).min(max_row);
            let right = usize::from(cpu.reg8(reg8::DL)).min(max_col);
            let page_word_base = usize::from(bus.peek_conv_ram16(0x044E) >> 1);
            if top <= bot && left <= right {
                let h = bot - top + 1;
                if lines == 0 || usize::from(lines) >= h {
                    for r in top..=bot {
                        for c in left..=right {
                            let idx = (page_word_base + r * cols + c) & 0x3FFF;
                            bus.video.write_vga_plane_byte(0, idx, b' ');
                            bus.video.write_vga_plane_byte(1, idx, attr);
                        }
                    }
                } else {
                    let n = usize::from(lines);
                    if ah == 0x06 {
                        for r in top..=bot - n {
                            for c in left..=right {
                                let src = (page_word_base + (r + n) * cols + c) & 0x3FFF;
                                let dst = (page_word_base + r * cols + c) & 0x3FFF;
                                let ch = bus.video.read_vga_plane_byte(0, src);
                                let at = bus.video.read_vga_plane_byte(1, src);
                                bus.video.write_vga_plane_byte(0, dst, ch);
                                bus.video.write_vga_plane_byte(1, dst, at);
                            }
                        }
                        for r in (bot + 1 - n)..=bot {
                            for c in left..=right {
                                let dst = (page_word_base + r * cols + c) & 0x3FFF;
                                bus.video.write_vga_plane_byte(0, dst, b' ');
                                bus.video.write_vga_plane_byte(1, dst, attr);
                            }
                        }
                    } else {
                        for r in (top + n..=bot).rev() {
                            for c in left..=right {
                                let src = (page_word_base + (r - n) * cols + c) & 0x3FFF;
                                let dst = (page_word_base + r * cols + c) & 0x3FFF;
                                let ch = bus.video.read_vga_plane_byte(0, src);
                                let at = bus.video.read_vga_plane_byte(1, src);
                                bus.video.write_vga_plane_byte(0, dst, ch);
                                bus.video.write_vga_plane_byte(1, dst, at);
                            }
                        }
                        for r in top..top + n {
                            for c in left..=right {
                                let dst = (page_word_base + r * cols + c) & 0x3FFF;
                                bus.video.write_vga_plane_byte(0, dst, b' ');
                                bus.video.write_vga_plane_byte(1, dst, attr);
                            }
                        }
                    }
                }
            }
        }
        0x08 => {
            // Read Char & Attr at Cursor
            let page = usize::from(cpu.reg8(reg8::BH) & 7);
            let pos = bus.peek_conv_ram16(0x0450 + (page as u32) * 2);
            let [col, row] = pos.to_le_bytes();
            let cols = usize::from(bus.peek_conv_ram16(0x044A).max(40));
            let cell = usize::from(row) * cols + usize::from(col);
            let ch = bus.video.read_vga_plane_byte(0, cell);
            let at = bus.video.read_vga_plane_byte(1, cell);
            cpu.set_reg8(reg8::AL, ch);
            cpu.set_reg8(reg8::AH, at);
        }
        0x09 | 0x0A => {
            // Write Char & Attr (09h) / Char Only (0Ah) CX times at cursor
            let page = usize::from(cpu.reg8(reg8::BH) & 7);
            let attr = cpu.reg8(reg8::BL);
            let count = usize::from(cpu.reg16(reg::CX));
            let pos = bus.peek_conv_ram16(0x0450 + (page as u32) * 2);
            let [col, row] = pos.to_le_bytes();
            let cols = usize::from(bus.peek_conv_ram16(0x044A).max(40));
            let start = usize::from(row) * cols + usize::from(col);
            for i in 0..count {
                let cell = (start + i) & 0x3FFF;
                bus.video.write_vga_plane_byte(0, cell, al);
                if ah == 0x09 {
                    bus.video.write_vga_plane_byte(1, cell, attr);
                }
            }
        }
        0x0B => {
            // Set CGA Background/Border (BH=0) or Palette (BH=1)
            let bh = cpu.reg8(reg8::BH);
            let bl = cpu.reg8(reg8::BL);
            if bh == 0 {
                bus.video.cga_color_sel = (bus.video.cga_color_sel & 0xE0) | (bl & 0x1F);
            } else {
                bus.video.cga_color_sel = (bus.video.cga_color_sel & !0x20) | ((bl & 1) << 5);
            }
        }
        0x0C => {
            // Write Graphics Pixel (AL=color, bit 7=XOR for non-256-color modes, CX=x, DX=y)
            let x = usize::from(cpu.reg16(reg::CX));
            let y = usize::from(cpu.reg16(reg::DX));
            let xor = (al & 0x80) != 0;
            match bus.video.bios_mode {
                0x13 if x < 320 && y < 200 => {
                    let idx = y * 320 + x;
                    bus.video.write_vram8(0x000A_0000 + idx as u32, al);
                }
                0x04 | 0x05 if x < 320 && y < 200 => {
                    let bank = if (y & 1) != 0 { 0x2000 } else { 0 };
                    let cpu_off = bank + (y >> 1) * 80 + (x >> 2);
                    let shift = 6 - ((x & 3) * 2);
                    let mask = 0x03u8 << shift;
                    let cur = bus.video.read_vga_plane_byte(cpu_off & 1, cpu_off >> 1);
                    let val = (al & 0x03) << shift;
                    let next = if xor { cur ^ val } else { (cur & !mask) | val };
                    bus.video
                        .write_vga_plane_byte(cpu_off & 1, cpu_off >> 1, next);
                }
                0x06 if x < 640 && y < 200 => {
                    let bank = if (y & 1) != 0 { 0x2000 } else { 0 };
                    let cpu_off = bank + (y >> 1) * 80 + (x >> 3);
                    let bit = 0x80u8 >> (x & 7);
                    let cur = bus.video.read_vga_plane_byte(cpu_off & 1, cpu_off >> 1);
                    let next = if xor {
                        if (al & 1) != 0 {
                            cur ^ bit
                        } else {
                            cur
                        }
                    } else if (al & 1) != 0 {
                        cur | bit
                    } else {
                        cur & !bit
                    };
                    bus.video
                        .write_vga_plane_byte(cpu_off & 1, cpu_off >> 1, next);
                }
                0x0D | 0x0E | 0x10 | 0x11 | 0x12 => {
                    let (w, h) = match bus.video.bios_mode {
                        0x0D => (320usize, 200usize),
                        0x0E => (640, 200),
                        0x10 => (640, 350),
                        _ => (640, 480),
                    };
                    if x < w && y < h {
                        let byte_off = y * (w / 8) + (x >> 3);
                        let bit = 0x80u8 >> (x & 7);
                        for p in 0..4usize {
                            let cur = bus.video.read_vga_plane_byte(p, byte_off);
                            let set = ((al >> p) & 1) != 0;
                            let next = if xor {
                                if set {
                                    cur ^ bit
                                } else {
                                    cur
                                }
                            } else if set {
                                cur | bit
                            } else {
                                cur & !bit
                            };
                            bus.video.write_vga_plane_byte(p, byte_off, next);
                        }
                    }
                }
                _ => {}
            }
        }
        0x0D => {
            // Read Graphics Pixel (CX=x, DX=y -> AL=color)
            let x = usize::from(cpu.reg16(reg::CX));
            let y = usize::from(cpu.reg16(reg::DX));
            let px = match bus.video.bios_mode {
                0x13 if x < 320 && y < 200 => {
                    let idx = y * 320 + x;
                    bus.video.peek_vram8(0x000A_0000 + idx as u32)
                }
                0x04 | 0x05 if x < 320 && y < 200 => {
                    let bank = if (y & 1) != 0 { 0x2000 } else { 0 };
                    let cpu_off = bank + (y >> 1) * 80 + (x >> 2);
                    let shift = 6 - ((x & 3) * 2);
                    (bus.video.read_vga_plane_byte(cpu_off & 1, cpu_off >> 1) >> shift) & 0x03
                }
                0x06 if x < 640 && y < 200 => {
                    let bank = if (y & 1) != 0 { 0x2000 } else { 0 };
                    let cpu_off = bank + (y >> 1) * 80 + (x >> 3);
                    let bit = 0x80u8 >> (x & 7);
                    u8::from((bus.video.read_vga_plane_byte(cpu_off & 1, cpu_off >> 1) & bit) != 0)
                }
                0x0D | 0x0E | 0x10 | 0x11 | 0x12 => {
                    let (w, h) = match bus.video.bios_mode {
                        0x0D => (320usize, 200usize),
                        0x0E => (640, 200),
                        0x10 => (640, 350),
                        _ => (640, 480),
                    };
                    if x < w && y < h {
                        let byte_off = y * (w / 8) + (x >> 3);
                        let bit = 0x80u8 >> (x & 7);
                        let mut c = 0u8;
                        for p in 0..4usize {
                            if (bus.video.read_vga_plane_byte(p, byte_off) & bit) != 0 {
                                c |= 1u8 << p;
                            }
                        }
                        c
                    } else {
                        0
                    }
                }
                _ => 0,
            };
            cpu.set_reg8(reg8::AL, px);
        }
        0x0E => {
            // Teletype Character Output
            bios_teletype_char(bus, al, cpu.reg8(reg8::BL));
        }
        0x0F => {
            // Get Current Video Mode
            let mode = bus.video.bios_mode;
            let cols = bus.peek_conv_ram16(0x044A).max(40) as u8;
            let page = bus.peek_conv_ram8(0x0462);
            cpu.set_reg8(reg8::AL, mode);
            cpu.set_reg8(reg8::AH, cols);
            cpu.set_reg8(reg8::BH, page);
        }
        0x10 => {
            // EGA/VGA Palette & 18-bit DAC Services
            match al {
                0x00 => {
                    let reg_idx = usize::from(cpu.reg8(reg8::BL) & 0x0F);
                    bus.video.attr_regs[reg_idx] = cpu.reg8(reg8::BH) & 0x3F;
                }
                0x01 => bus.video.attr_regs[0x11] = cpu.reg8(reg8::BH),
                0x02 => {
                    let base = cpu.segs[seg::ES]
                        .base
                        .wrapping_add(u32::from(cpu.reg16(reg::DX)));
                    for i in 0..16usize {
                        bus.video.attr_regs[i] = bus.read8(base + i as u32) & 0x3F;
                    }
                    bus.video.attr_regs[0x11] = bus.read8(base + 16);
                }
                0x03 => {
                    if (cpu.reg8(reg8::BL) & 1) != 0 {
                        bus.video.attr_regs[0x10] |= 0x08;
                    } else {
                        bus.video.attr_regs[0x10] &= !0x08;
                    }
                }
                0x10 => {
                    // Set single DAC register (BX=reg, DH=R, CH=G, CL=B)
                    let idx = cpu.reg16(reg::BX) as u8;
                    bus.video.set_dac_rgb6(
                        idx,
                        cpu.reg8(reg8::DH),
                        cpu.reg8(reg8::CH),
                        cpu.reg8(reg8::CL),
                    );
                }
                0x12 => {
                    // Set block of DAC registers (BX=first, CX=count, ES:DX=table)
                    let first = cpu.reg16(reg::BX) as usize;
                    let count = cpu.reg16(reg::CX) as usize;
                    let base = cpu.segs[seg::ES]
                        .base
                        .wrapping_add(u32::from(cpu.reg16(reg::DX)));
                    for i in 0..count.min(256) {
                        let idx = (first + i) & 0xFF;
                        let r = bus.read8(base + (i * 3) as u32);
                        let g = bus.read8(base + (i * 3 + 1) as u32);
                        let b = bus.read8(base + (i * 3 + 2) as u32);
                        bus.video.set_dac_rgb6(idx as u8, r, g, b);
                    }
                }
                0x15 => {
                    // Read single DAC register
                    let idx = usize::from(cpu.reg16(reg::BX) as u8);
                    let [r, g, b] = bus.video.dac_rgb6[idx];
                    cpu.set_reg8(reg8::DH, r);
                    cpu.set_reg8(reg8::CH, g);
                    cpu.set_reg8(reg8::CL, b);
                }
                0x17 => {
                    // Read block of DAC registers
                    let first = cpu.reg16(reg::BX) as usize;
                    let count = cpu.reg16(reg::CX) as usize;
                    let base = cpu.segs[seg::ES]
                        .base
                        .wrapping_add(u32::from(cpu.reg16(reg::DX)));
                    for i in 0..count.min(256) {
                        let idx = (first + i) & 0xFF;
                        let [r, g, b] = bus.video.dac_rgb6[idx];
                        bus.write8(base + (i * 3) as u32, r);
                        bus.write8(base + (i * 3 + 1) as u32, g);
                        bus.write8(base + (i * 3 + 2) as u32, b);
                    }
                }
                _ => {}
            }
        }
        0x11 => {
            // Character Generator & Soft-Font Loading
            match al {
                0x00 | 0x10 => {
                    // Load user soft-font from ES:BP (BH=bytes/char, BL=block, CX=count, DX=first)
                    let bytes_per_char = usize::from(cpu.reg8(reg8::BH)).clamp(1, 32);
                    let block = cpu.reg8(reg8::BL) & 7;
                    let block_base = vga_font_block_offset(block);
                    let count = usize::from(cpu.reg16(reg::CX)).min(256);
                    let first = usize::from(cpu.reg16(reg::DX)).min(255);
                    let src_base = cpu.segs[seg::ES]
                        .base
                        .wrapping_add(u32::from(cpu.reg16(reg::BP)));
                    for i in 0..count {
                        let ch = (first + i) & 0xFF;
                        let dst_off = block_base + ch * 32;
                        for row in 0..bytes_per_char {
                            let b = bus.read8(src_base + (i * bytes_per_char + row) as u32);
                            bus.video.write_vga_plane_byte(2, dst_off + row, b);
                        }
                    }
                    if al == 0x10 {
                        bus.video.crtc_regs[0x09] = (bus.video.crtc_regs[0x09] & !0x1F)
                            | ((bytes_per_char - 1) as u8 & 0x1F);
                        bus.write_conv_ram16(0x0485, bytes_per_char as u16);
                    }
                }
                0x01 | 0x11 => {
                    bus.video.load_cp437_font_to_plane2(14, cpu.reg8(reg8::BL));
                    if al == 0x11 {
                        bus.video.crtc_regs[0x09] = (bus.video.crtc_regs[0x09] & !0x1F) | 13;
                        bus.write_conv_ram16(0x0485, 14);
                    }
                }
                0x02 | 0x12 => {
                    bus.video.load_cp437_font_to_plane2(8, cpu.reg8(reg8::BL));
                    if al == 0x12 {
                        bus.video.crtc_regs[0x09] = (bus.video.crtc_regs[0x09] & !0x1F) | 7;
                        bus.write_conv_ram16(0x0485, 8);
                        bus.write_conv_ram8(0x0484, 49);
                    }
                }
                0x04 | 0x14 => {
                    bus.video.load_cp437_font_to_plane2(16, cpu.reg8(reg8::BL));
                    if al == 0x14 {
                        bus.video.crtc_regs[0x09] = (bus.video.crtc_regs[0x09] & !0x1F) | 15;
                        bus.write_conv_ram16(0x0485, 16);
                        bus.write_conv_ram8(0x0484, 24);
                    }
                }
                0x30 => {
                    // Get Font Information (BH=pointer id -> ES:BP, CX=char_height, DL=rows-1)
                    let (off, h) = match cpu.reg8(reg8::BH) {
                        0x02 => (vga_rom_off::FONT_8X14, 14u16),
                        0x03 => (vga_rom_off::FONT_8X8, 8u16),
                        0x04 => (vga_rom_off::FONT_8X8 + 128 * 8, 8u16),
                        _ => (vga_rom_off::FONT_8X16, 16u16),
                    };
                    cpu.segs[seg::ES] = SegmentReg::new_real(HLE_VGABIOS_SEG);
                    cpu.set_reg16(reg::BP, off);
                    cpu.set_reg16(reg::CX, h);
                    cpu.set_reg8(reg8::DL, bus.peek_conv_ram8(0x0484));
                }
                _ => {}
            }
        }
        0x12 => {
            // Video Subsystem Config (`BL=10h` -> 256 KiB VGA color)
            if cpu.reg8(reg8::BL) == 0x10 {
                cpu.set_reg8(reg8::BH, 0x00); // Color
                cpu.set_reg8(reg8::BL, 0x03); // 256 KiB
                cpu.set_reg8(reg8::CL, 0x09); // VGA switches
            }
        }
        0x13 => {
            // Write String (ES:BP, CX=len, DH=row, DL=col, BL=attr, AL=mode) honoring dynamic BDA rows/cols
            let mode = al;
            let len = usize::from(cpu.reg16(reg::CX));
            let attr = cpu.reg8(reg8::BL);
            let cols = usize::from(bus.peek_conv_ram16(0x044A).max(40));
            let max_col = cols.saturating_sub(1);
            let max_row = usize::from(bus.peek_conv_ram8(0x0484).max(24));
            let mut row = usize::from(cpu.reg8(reg8::DH)).min(max_row);
            let mut col = usize::from(cpu.reg8(reg8::DL)).min(max_col);
            let base = cpu.segs[seg::ES]
                .base
                .wrapping_add(u32::from(cpu.reg16(reg::BP)));
            let mut src = base;
            for _ in 0..len {
                let ch = bus.read8(src);
                src = src.wrapping_add(1);
                let ch_attr = if (mode & 0x02) != 0 {
                    let a = bus.read8(src);
                    src = src.wrapping_add(1);
                    a
                } else {
                    attr
                };
                if ch == b'\r' {
                    col = 0;
                } else if ch == b'\n' {
                    row = (row + 1).min(max_row);
                } else {
                    let cell = row * cols + col;
                    bus.video.write_vga_plane_byte(0, cell, ch);
                    bus.video.write_vga_plane_byte(1, cell, ch_attr);
                    col += 1;
                    if col >= cols {
                        col = 0;
                        row = (row + 1).min(max_row);
                    }
                }
            }
            if (mode & 0x01) != 0 {
                bus.write_conv_ram16(0x0450, u16::from_le_bytes([col as u8, row as u8]));
            }
        }
        0x1A => {
            // Get/Set Display Combination Code (08h = VGA w/ color analog display)
            if al == 0x00 {
                cpu.set_reg8(reg8::AL, 0x1A);
                cpu.set_reg8(reg8::BL, 0x08);
                cpu.set_reg8(reg8::BH, 0x00);
            } else {
                cpu.set_reg8(reg8::AL, 0x1A);
            }
        }
        _ => {}
    }
}

/// Writes 1 character via teletype (`INT 10h AH=0Eh` / DOS `INT 21h AH=02h/09h`).
pub fn bios_teletype_char(bus: &mut DosBus, ch: u8, attr: u8) {
    let cols = usize::from(bus.peek_conv_ram16(0x044A).max(40));
    let rows = usize::from(bus.peek_conv_ram8(0x0484).max(24)) + 1;
    let pos = bus.peek_conv_ram16(0x0450);
    let [col_b, row_b] = pos.to_le_bytes();
    let mut col = usize::from(col_b);
    let mut row = usize::from(row_b);

    match ch {
        0x07 => {} // BEL
        0x08 => col = col.saturating_sub(1),
        0x0A => row += 1,
        0x0D => col = 0,
        _ => {
            let cell = row * cols + col;
            bus.video.write_vga_plane_byte(0, cell, ch);
            if attr != 0 {
                bus.video.write_vga_plane_byte(1, cell, attr);
            }
            col += 1;
            if col >= cols {
                col = 0;
                row += 1;
            }
        }
    }
    if row >= rows {
        // Scroll screen up 1 row
        for r in 0..rows - 1 {
            for c in 0..cols {
                let src = (r + 1) * cols + c;
                let dst = r * cols + c;
                let b0 = bus.video.read_vga_plane_byte(0, src);
                let b1 = bus.video.read_vga_plane_byte(1, src);
                bus.video.write_vga_plane_byte(0, dst, b0);
                bus.video.write_vga_plane_byte(1, dst, b1);
            }
        }
        for c in 0..cols {
            let dst = (rows - 1) * cols + c;
            bus.video.write_vga_plane_byte(0, dst, b' ');
            bus.video.write_vga_plane_byte(1, dst, 0x07);
        }
        row = rows - 1;
    }
    bus.write_conv_ram16(0x0450, u16::from_le_bytes([col as u8, row as u8]));
    let cur = (row * cols + col) as u16;
    bus.video.crtc_regs[0x0E] = (cur >> 8) as u8;
    bus.video.crtc_regs[0x0F] = (cur & 0xFF) as u8;
}

/// Clean-room SVGA VESA VBE 2.0 (`INT 10h AX=4F00h..4F0Ah`).
fn handle_vbe_int10(cpu: &mut X86State, bus: &mut DosBus) {
    let al = cpu.reg8(reg8::AL);
    let es_di = if cpu.is_pm() && !cpu.is_v86() {
        cpu.segs[seg::ES].base.wrapping_add(cpu.reg32(reg::EDI))
    } else {
        cpu.segs[seg::ES]
            .base
            .wrapping_add(u32::from(cpu.reg16(reg::DI)))
    };

    match al {
        0x00 => {
            // Get VBE Controller Information: write 512 B ONLY when caller pre-filled "VBE2" (else 256 B!)
            let is_vbe2 = bus.read8(es_di) == b'V'
                && bus.read8(es_di.wrapping_add(1)) == b'B'
                && bus.read8(es_di.wrapping_add(2)) == b'E'
                && bus.read8(es_di.wrapping_add(3)) == b'2';
            let write_len = if is_vbe2 { 512 } else { 256 };
            let mut info = [0u8; 512];
            info[0..4].copy_from_slice(b"VESA");
            info[4..6].copy_from_slice(&0x0200u16.to_le_bytes()); // VBE 2.0
            info[6..8].copy_from_slice(&stub_off::VBE_OEM_STR.to_le_bytes());
            info[8..10].copy_from_slice(&HLE_BIOS_SEG.to_le_bytes());
            // Capabilities bit 0 = 0 (fixed 6-bit VGA DAC, aligned with AX=4F08h returning BH=6)
            info[10..14].copy_from_slice(&0x0000_0000u32.to_le_bytes());
            info[14..16].copy_from_slice(&stub_off::VBE_MODE_LIST.to_le_bytes());
            info[16..18].copy_from_slice(&HLE_BIOS_SEG.to_le_bytes());
            // Total VRAM in 64 KiB blocks (4 MiB = 64 blocks)
            info[18..20].copy_from_slice(&64u16.to_le_bytes());
            for (i, &b) in info.iter().take(write_len).enumerate() {
                bus.write8(es_di.wrapping_add(i as u32), b);
            }
            cpu.mark_smc_range(es_di, write_len as u32);
            cpu.set_reg16(reg::AX, 0x004F);
        }
        0x01 => {
            // Get VBE Mode Information (`256 B`)
            let mode = cpu.reg16(reg::CX) & 0x01FF;
            let Some((w, h, bpp)) = vbe_mode_geometry(mode) else {
                cpu.set_reg16(reg::AX, 0x014F);
                return;
            };
            let bytes_per_px = bpp.div_ceil(8).max(1);
            let pitch = w * bytes_per_px;
            let mut mi = [0u8; 256];
            // ModeAttributes: supported | tty | color | graphics | LFB available
            mi[0..2].copy_from_slice(&0x009Bu16.to_le_bytes());
            mi[2] = 0x07; // WinAAttributes: relocatable, readable, writable
            mi[4..6].copy_from_slice(&64u16.to_le_bytes()); // WinGranularity = 64 KiB
            mi[6..8].copy_from_slice(&64u16.to_le_bytes()); // WinSize = 64 KiB
            mi[8..10].copy_from_slice(&0xA000u16.to_le_bytes()); // WinASegment
            mi[12..14].copy_from_slice(&stub_off::VBE_BANK_FN.to_le_bytes());
            mi[14..16].copy_from_slice(&HLE_BIOS_SEG.to_le_bytes());
            mi[16..18].copy_from_slice(&pitch.to_le_bytes());
            mi[18..20].copy_from_slice(&w.to_le_bytes());
            mi[20..22].copy_from_slice(&h.to_le_bytes());
            mi[22] = 8; // XCharSize
            mi[23] = 16; // YCharSize
            mi[24] = 1; // NumberOfPlanes
            mi[25] = bpp as u8;
            mi[26] = 1; // NumberOfBanks
            mi[27] = if bpp == 8 { 4 } else { 6 }; // Packed Pixel (4) / Direct Color (6)
            mi[29] = 1; // NumberOfImagePages
            if bpp == 15 {
                // 15-bit 5:5:5 RGB (modes 0x110 / 0x113)
                mi[31] = 5;
                mi[32] = 10;
                mi[33] = 5;
                mi[34] = 5;
                mi[35] = 5;
                mi[36] = 0;
                mi[37] = 1;
                mi[38] = 15;
            } else if bpp == 16 {
                // 16-bit 5:6:5 RGB (modes 0x111 / 0x114)
                mi[31] = 5;
                mi[32] = 11;
                mi[33] = 6;
                mi[34] = 5;
                mi[35] = 5;
                mi[36] = 0;
            } else if bpp >= 24 {
                mi[31] = 8;
                mi[32] = 16;
                mi[33] = 8;
                mi[34] = 8;
                mi[35] = 8;
                mi[36] = 0;
            }
            // PhysBasePtr = 0xE000_0000 (SVGA VBE 2.0 Linear Framebuffer!)
            mi[40..44].copy_from_slice(&VBE_LFB_PHYS_BASE.to_le_bytes());
            for (i, &b) in mi.iter().enumerate() {
                bus.write8(es_di.wrapping_add(i as u32), b);
            }
            cpu.mark_smc_range(es_di, 256);
            cpu.set_reg16(reg::AX, 0x004F);
        }
        0x02 => {
            // Set VBE Mode (BX bit 14 = LFB, bit 15 = don't clear)
            let bx = cpu.reg16(reg::BX);
            let clear = (bx & 0x8000) == 0;
            let mode = bx & 0x01FF;
            if mode < 0x100 {
                bus.video.set_bios_mode(mode as u8, clear);
                cpu.set_reg16(reg::AX, 0x004F);
            } else if bus.video.set_vbe_mode(mode, clear) {
                cpu.set_reg16(reg::AX, 0x004F);
            } else {
                cpu.set_reg16(reg::AX, 0x014F);
            }
        }
        0x03 => {
            let cur = if bus.video.is_vbe_enabled() {
                bus.video.vbe_mode | 0x4000
            } else {
                u16::from(bus.video.bios_mode)
            };
            cpu.set_reg16(reg::BX, cur);
            cpu.set_reg16(reg::AX, 0x004F);
        }
        0x05 => {
            handle_vbe_window_call(cpu, bus);
        }
        0x06 => {
            // Set/Get Logical Scanline Length
            let bl = cpu.reg8(reg8::BL);
            let bpp = bus.video.vbe_regs[crate::video::vbe_reg::BPP]
                .div_ceil(8)
                .max(1);
            if bl == 0x00 {
                let w = cpu.reg16(reg::CX).clamp(320, 2048);
                bus.video.vbe_regs[crate::video::vbe_reg::VIRT_WIDTH] = w;
            } else if bl == 0x02 {
                let w = (cpu.reg16(reg::CX) / bpp).clamp(320, 2048);
                bus.video.vbe_regs[crate::video::vbe_reg::VIRT_WIDTH] = w;
            }
            let vw = bus.video.vbe_regs[crate::video::vbe_reg::VIRT_WIDTH].max(320);
            cpu.set_reg16(reg::BX, vw * bpp);
            cpu.set_reg16(reg::CX, vw);
            cpu.set_reg16(reg::DX, (4 * 1024 * 1024 / usize::from(vw * bpp)) as u16);
            cpu.set_reg16(reg::AX, 0x004F);
        }
        0x07 => {
            // Set/Get Display Start (CX = X offset, DX = Y offset)
            let bl = cpu.reg8(reg8::BL);
            if bl == 0x00 || bl == 0x80 {
                bus.video.vbe_regs[crate::video::vbe_reg::X_OFFSET] = cpu.reg16(reg::CX);
                bus.video.vbe_regs[crate::video::vbe_reg::Y_OFFSET] = cpu.reg16(reg::DX);
            } else {
                cpu.set_reg16(reg::CX, bus.video.vbe_regs[crate::video::vbe_reg::X_OFFSET]);
                cpu.set_reg16(reg::DX, bus.video.vbe_regs[crate::video::vbe_reg::Y_OFFSET]);
            }
            cpu.set_reg16(reg::AX, 0x004F);
        }
        0x08 => {
            cpu.set_reg8(reg8::BH, 6);
            cpu.set_reg16(reg::AX, 0x004F);
        }
        0x0A => {
            // Return VBE 2.0 Protected-Mode Interface
            cpu.segs[seg::ES] = SegmentReg::new_real(HLE_BIOS_SEG);
            cpu.set_reg16(reg::DI, stub_off::VBE_PM_TABLE);
            cpu.set_reg16(reg::CX, 20);
            cpu.set_reg16(reg::AX, 0x004F);
        }
        _ => cpu.set_reg16(reg::AX, 0x014F),
    }
}

fn handle_vbe_window_call(cpu: &mut X86State, bus: &mut DosBus) {
    if cpu.reg8(reg8::BH) == 0 {
        bus.video.vbe_regs[crate::video::vbe_reg::BANK] = cpu.reg16(reg::DX) & 0x3F;
    } else {
        cpu.set_reg16(reg::DX, bus.video.vbe_regs[crate::video::vbe_reg::BANK]);
    }
    cpu.set_reg16(reg::AX, 0x004F);
}

// ============================================================================
// INT 13h — Floppy & Hard Disk BIOS (CHS + IBM/MS LBA Extensions 41h..48h)
// ============================================================================

pub fn handle_int_13(cpu: &mut X86State, bus: &mut DosBus) {
    let ah = cpu.reg8(reg8::AH);
    let dl = cpu.reg8(reg8::DL);

    match ah {
        0x00 => {
            // Reset Disk System
            bus.storage.last_disk_status = 0;
            cpu.set_reg8(reg8::AH, 0);
            set_iret_cf(cpu, bus, false);
        }
        0x01 => {
            // Get Status of Last Operation
            cpu.set_reg8(reg8::AH, bus.storage.last_disk_status);
            set_iret_cf(cpu, bus, bus.storage.last_disk_status != 0);
        }
        0x02..=0x04 => {
            // Read (02h) / Write (03h) / Verify (04h) Sectors CHS
            let count = usize::from(cpu.reg8(reg8::AL));
            let ch = cpu.reg8(reg8::CH);
            let cl = cpu.reg8(reg8::CL);
            let dh = cpu.reg8(reg8::DH);
            let cyl = u16::from(ch) | (u16::from(cl & 0xC0) << 2);
            let sec = cl & 0x3F;
            let buf_addr = cpu.segs[seg::ES]
                .base
                .wrapping_add(u32::from(cpu.reg16(reg::BX)));

            if count == 0 {
                cpu.set_reg8(reg8::AH, 0);
                set_iret_cf(cpu, bus, false);
                return;
            }
            let total_bytes = count * 512;

            let res = if dl < 2 {
                let drv = usize::from(dl);
                if ah == 0x03 {
                    let mut tmp = vec![0u8; total_bytes];
                    for (i, b) in tmp.iter_mut().enumerate() {
                        *b = bus.read8(buf_addr.wrapping_add(i as u32));
                    }
                    bus.storage.fdd_write_chs(drv, cyl, dh, sec, count, &tmp)
                } else {
                    let mut tmp = vec![0u8; total_bytes];
                    let r = bus.storage.fdd_read_chs(drv, cyl, dh, sec, count, &mut tmp);
                    if r.is_ok() && ah == 0x02 {
                        for (i, &b) in tmp.iter().enumerate() {
                            bus.write8(buf_addr.wrapping_add(i as u32), b);
                        }
                        cpu.mark_smc_range(buf_addr, total_bytes as u32);
                    }
                    r
                }
            } else if dl == 0x80 {
                let Some(geom) = bus.storage.hdd_geom else {
                    cpu.set_reg8(reg8::AH, 0x80);
                    set_iret_cf(cpu, bus, true);
                    return;
                };
                let Some(lba) = geom.chs_to_lba(cyl, dh, sec) else {
                    cpu.set_reg8(reg8::AH, 0x04);
                    set_iret_cf(cpu, bus, true);
                    return;
                };
                if ah == 0x03 {
                    let mut tmp = vec![0u8; total_bytes];
                    for (i, b) in tmp.iter_mut().enumerate() {
                        *b = bus.read8(buf_addr.wrapping_add(i as u32));
                    }
                    bus.storage.hdd_write_lba(lba, count, &tmp)
                } else {
                    let mut tmp = vec![0u8; total_bytes];
                    let r = bus.storage.hdd_read_lba(lba, count, &mut tmp);
                    if r.is_ok() && ah == 0x02 {
                        for (i, &b) in tmp.iter().enumerate() {
                            bus.write8(buf_addr.wrapping_add(i as u32), b);
                        }
                        cpu.mark_smc_range(buf_addr, total_bytes as u32);
                    }
                    r
                }
            } else {
                Err(0x01)
            };

            match res {
                Ok(_) => {
                    cpu.set_reg8(reg8::AH, 0x00);
                    set_iret_cf(cpu, bus, false);
                }
                Err(code) => {
                    cpu.set_reg8(reg8::AH, code);
                    set_iret_cf(cpu, bus, true);
                }
            }
        }
        0x08 => {
            // Get Drive Parameters
            if dl < 2 && bus.storage.fdc.is_disk_mounted(usize::from(dl)) {
                let geom = bus.storage.fdd_geometry(usize::from(dl));
                let max_cyl = u16::from(geom.tracks.saturating_sub(1));
                let drive_type = if geom.tracks <= 40 && geom.sectors_per_track <= 9 {
                    0x01 // 360K 5.25"
                } else if geom.sectors_per_track == 15 {
                    0x02 // 1.2M 5.25"
                } else if geom.sectors_per_track <= 9 {
                    0x03 // 720K 3.5"
                } else if geom.sectors_per_track >= 36 {
                    0x05 // 2.88M 3.5"
                } else {
                    0x04 // 1.44M 3.5"
                };
                cpu.set_reg8(reg8::BL, drive_type);
                cpu.set_reg8(reg8::CH, (max_cyl & 0xFF) as u8);
                cpu.set_reg8(
                    reg8::CL,
                    (((max_cyl >> 2) as u8) & 0xC0) | (geom.sectors_per_track & 0x3F),
                );
                cpu.set_reg8(reg8::DH, geom.sides.saturating_sub(1));
                cpu.set_reg8(
                    reg8::DL,
                    u8::from(bus.storage.fdc.is_disk_mounted(0))
                        + u8::from(bus.storage.fdc.is_disk_mounted(1)),
                );
                cpu.set_reg8(reg8::AH, 0x00);
                set_iret_cf(cpu, bus, false);
            } else if dl == 0x80 {
                if let Some(geom) = bus.storage.hdd_geom {
                    let max_cyl = geom.cylinders.saturating_sub(1).min(1023);
                    cpu.set_reg8(reg8::CH, (max_cyl & 0xFF) as u8);
                    cpu.set_reg8(
                        reg8::CL,
                        ((max_cyl >> 2) as u8 & 0xC0) | ((geom.sectors_per_track as u8) & 0x3F),
                    );
                    cpu.set_reg8(reg8::DH, geom.heads.saturating_sub(1) as u8);
                    cpu.set_reg8(reg8::DL, 1);
                    cpu.set_reg8(reg8::AH, 0x00);
                    set_iret_cf(cpu, bus, false);
                } else {
                    cpu.set_reg8(reg8::AH, 0x07);
                    set_iret_cf(cpu, bus, true);
                }
            } else {
                cpu.set_reg8(reg8::AH, 0x07);
                set_iret_cf(cpu, bus, true);
            }
        }
        0x15 => {
            // Get Disk Type
            if dl < 2 && bus.storage.fdc.is_disk_mounted(usize::from(dl)) {
                cpu.set_reg8(reg8::AH, 0x02); // Change-line supported floppy
                set_iret_cf(cpu, bus, false);
            } else if dl == 0x80 {
                if let Some(geom) = bus.storage.hdd_geom {
                    let secs = geom.total_sectors().min(u64::from(u32::MAX)) as u32;
                    cpu.set_reg8(reg8::AH, 0x03); // Fixed disk
                    cpu.set_reg16(reg::CX, (secs >> 16) as u16);
                    cpu.set_reg16(reg::DX, (secs & 0xFFFF) as u16);
                    set_iret_cf(cpu, bus, false);
                } else {
                    cpu.set_reg8(reg8::AH, 0x00);
                    set_iret_cf(cpu, bus, false);
                }
            } else {
                cpu.set_reg8(reg8::AH, 0x00);
                set_iret_cf(cpu, bus, false);
            }
        }
        0x16 => {
            // Detect Disk Change
            let changed = dl < 2 && bus.storage.fdc.disk_changed(usize::from(dl));
            cpu.set_reg8(reg8::AH, if changed { 0x06 } else { 0x00 });
            set_iret_cf(cpu, bus, changed);
        }
        0x41 => {
            // IBM/MS INT 13h Extensions Check (`BX=0x55AA`)
            if dl == 0x80 && bus.storage.hdd.is_some() && cpu.reg16(reg::BX) == 0x55AA {
                cpu.set_reg16(reg::BX, 0xAA55);
                cpu.set_reg8(reg8::AH, 0x21); // EDD 1.1
                cpu.set_reg16(reg::CX, 0x0001); // Fixed disk access subset
                set_iret_cf(cpu, bus, false);
            } else {
                cpu.set_reg8(reg8::AH, 0x01);
                set_iret_cf(cpu, bus, true);
            }
        }
        0x42 | 0x43 => {
            // Extended Read (42h) / Write (43h) using Disk Address Packet at DS:SI
            if dl != 0x80 || bus.storage.hdd.is_none() {
                cpu.set_reg8(reg8::AH, 0x80);
                set_iret_cf(cpu, bus, true);
                return;
            }
            let dap = cpu.segs[seg::DS]
                .base
                .wrapping_add(u32::from(cpu.reg16(reg::SI)));
            let count = usize::from(bus.read16(dap + 2));
            let dst_off = u32::from(bus.read16(dap + 4));
            let dst_seg = u32::from(bus.read16(dap + 6));
            let lba_lo = u64::from(bus.read32(dap + 8));
            let lba_hi = u64::from(bus.read32(dap + 12));
            let lba = lba_lo | (lba_hi << 32);
            let buf_addr = (dst_seg << 4).wrapping_add(dst_off);
            let total_bytes = count * 512;

            let res = if ah == 0x42 {
                let mut tmp = vec![0u8; total_bytes];
                let r = bus.storage.hdd_read_lba(lba, count, &mut tmp);
                if r.is_ok() {
                    for (i, &b) in tmp.iter().enumerate() {
                        bus.write8(buf_addr.wrapping_add(i as u32), b);
                    }
                    cpu.mark_smc_range(buf_addr, total_bytes as u32);
                }
                r
            } else {
                let mut tmp = vec![0u8; total_bytes];
                for (i, b) in tmp.iter_mut().enumerate() {
                    *b = bus.read8(buf_addr.wrapping_add(i as u32));
                }
                bus.storage.hdd_write_lba(lba, count, &tmp)
            };
            match res {
                Ok(_) => {
                    cpu.set_reg8(reg8::AH, 0x00);
                    set_iret_cf(cpu, bus, false);
                }
                Err(code) => {
                    cpu.set_reg8(reg8::AH, code);
                    set_iret_cf(cpu, bus, true);
                }
            }
        }
        0x48 => {
            // Extended Get Drive Parameters (DS:SI buffer)
            if let Some(geom) = bus.storage.hdd_geom {
                let dst = cpu.segs[seg::DS]
                    .base
                    .wrapping_add(u32::from(cpu.reg16(reg::SI)));
                bus.write16(dst, 0x001A);
                bus.write16(dst + 2, 0x0002);
                bus.write32(dst + 4, u32::from(geom.cylinders));
                bus.write32(dst + 8, u32::from(geom.heads));
                bus.write32(dst + 12, u32::from(geom.sectors_per_track));
                let total = geom.total_sectors();
                bus.write32(dst + 16, total as u32);
                bus.write32(dst + 20, (total >> 32) as u32);
                bus.write16(dst + 24, 512);
                cpu.mark_smc_range(dst, 26);
                cpu.set_reg8(reg8::AH, 0x00);
                set_iret_cf(cpu, bus, false);
            } else {
                cpu.set_reg8(reg8::AH, 0x07);
                set_iret_cf(cpu, bus, true);
            }
        }
        _ => {
            cpu.set_reg8(reg8::AH, 0x01);
            set_iret_cf(cpu, bus, true);
        }
    }
}

// ============================================================================
// INT 14h (Serial), INT 15h (Extended Mem / Sys), INT 16h (KBD), INT 1Ah (RTC)
// ============================================================================

pub fn handle_int_14(cpu: &mut X86State, bus: &mut DosBus) {
    let ah = cpu.reg8(reg8::AH);
    let port = cpu.reg16(reg::DX);
    let uart = if port == 0 {
        &mut bus.chipset.com1
    } else {
        &mut bus.chipset.com2
    };
    match ah {
        0x00 | 0x03 => {
            cpu.set_reg8(reg8::AH, uart.lsr);
            cpu.set_reg8(reg8::AL, uart.msr);
        }
        0x01 => {
            cpu.set_reg8(reg8::AH, 0x60);
        }
        0x02 => {
            let b = uart.read_reg(0);
            cpu.set_reg8(reg8::AL, b);
            cpu.set_reg8(reg8::AH, 0x00);
        }
        _ => {}
    }
}

pub fn handle_int_15(cpu: &mut X86State, bus: &mut DosBus) {
    let ax = cpu.reg16(reg::AX);
    let ah = cpu.reg8(reg8::AH);

    match ax {
        0xE801 => {
            // Get Memory Size for >64M (AX/CX = 1M..16M in KiB, BX/DX = >16M in 64 KiB blocks)
            let ext_kb = bus.ext_ram.len() / 1024;
            let below_16m_kb = ext_kb.min(15 * 1024) as u16;
            let above_16m_64k = (ext_kb.saturating_sub(15 * 1024) / 64) as u16;
            cpu.set_reg16(reg::AX, below_16m_kb);
            cpu.set_reg16(reg::BX, above_16m_64k);
            cpu.set_reg16(reg::CX, below_16m_kb);
            cpu.set_reg16(reg::DX, above_16m_64k);
            set_iret_cf(cpu, bus, false);
            return;
        }
        0xE820 => {
            // Query System Address Map (`EDX = 'SMAP' = 0x534D4150`)
            if cpu.reg32(reg::EDX) != 0x534D_4150 {
                set_iret_cf(cpu, bus, true);
                return;
            }
            let idx = cpu.reg32(reg::EBX);
            let dst = cpu.segs[seg::ES]
                .base
                .wrapping_add(u32::from(cpu.reg16(reg::DI)));
            let (base, len, kind, next) = match idx {
                0 => (0u64, 640 * 1024u64, 1u32, 1u32),
                1 if !bus.ext_ram.is_empty() => {
                    (0x10_0000u64, bus.ext_ram.len() as u64, 1u32, 0u32)
                }
                _ => {
                    set_iret_cf(cpu, bus, true);
                    return;
                }
            };
            bus.write32(dst, base as u32);
            bus.write32(dst + 4, (base >> 32) as u32);
            bus.write32(dst + 8, len as u32);
            bus.write32(dst + 12, (len >> 32) as u32);
            bus.write32(dst + 16, kind);
            cpu.mark_smc_range(dst, 20);
            cpu.set_reg32(reg::EAX, 0x534D_4150);
            cpu.set_reg32(reg::EBX, next);
            cpu.set_reg32(reg::ECX, 20);
            set_iret_cf(cpu, bus, false);
            return;
        }
        _ => {}
    }

    match ah {
        0x24 => {
            // A20 Gate Control
            match cpu.reg8(reg8::AL) {
                0x00 => {
                    if bus.config.profile.has_a20_gate() {
                        bus.chipset.a20_enabled = false;
                    }
                    cpu.set_reg8(reg8::AH, 0);
                    set_iret_cf(cpu, bus, false);
                }
                0x01 => {
                    if bus.config.profile.has_a20_gate() {
                        bus.chipset.a20_enabled = true;
                    }
                    cpu.set_reg8(reg8::AH, 0);
                    set_iret_cf(cpu, bus, false);
                }
                0x02 => {
                    cpu.set_reg8(reg8::AL, u8::from(bus.chipset.a20_enabled));
                    cpu.set_reg8(reg8::AH, 0);
                    set_iret_cf(cpu, bus, false);
                }
                0x03 => {
                    cpu.set_reg16(reg::BX, 0x0003); // Keyboard + Port 92h supported
                    cpu.set_reg8(reg8::AH, 0);
                    set_iret_cf(cpu, bus, false);
                }
                _ => set_iret_cf(cpu, bus, true),
            }
        }
        0x84 => {
            // BIOS Joystick Support
            if cpu.reg16(reg::DX) == 0 {
                cpu.set_reg8(reg8::AL, bus.chipset.gameport.read() & 0xF0);
            } else {
                cpu.set_reg16(reg::AX, u16::from(bus.chipset.gameport.axes[0]));
                cpu.set_reg16(reg::BX, u16::from(bus.chipset.gameport.axes[1]));
                cpu.set_reg16(reg::CX, u16::from(bus.chipset.gameport.axes[2]));
                cpu.set_reg16(reg::DX, u16::from(bus.chipset.gameport.axes[3]));
            }
            set_iret_cf(cpu, bus, false);
        }
        0x86 => {
            // Wait (CX:DX microseconds) -> complete cleanly
            cpu.set_reg8(reg8::AH, 0);
            set_iret_cf(cpu, bus, false);
        }
        0x87 => {
            // Move Extended Memory Block (CX words via GDT at ES:SI)
            let words = usize::from(cpu.reg16(reg::CX));
            let gdt = cpu.segs[seg::ES]
                .base
                .wrapping_add(u32::from(cpu.reg16(reg::SI)));
            let src_addr = u32::from(bus.read16(gdt + 0x12))
                | (u32::from(bus.read8(gdt + 0x14)) << 16)
                | (u32::from(bus.read8(gdt + 0x17)) << 24);
            let dst_addr = u32::from(bus.read16(gdt + 0x1A))
                | (u32::from(bus.read8(gdt + 0x1C)) << 16)
                | (u32::from(bus.read8(gdt + 0x1F)) << 24);
            let mut tmp = vec![0u8; words * 2];
            for (i, b) in tmp.iter_mut().enumerate() {
                *b = bus.peek_phys_raw8(src_addr.wrapping_add(i as u32));
            }
            for (i, &b) in tmp.iter().enumerate() {
                bus.write_phys_raw8(dst_addr.wrapping_add(i as u32), b);
            }
            if !tmp.is_empty() {
                cpu.mark_smc_range(dst_addr, tmp.len() as u32);
            }
            cpu.set_reg8(reg8::AH, 0x00);
            set_iret_cf(cpu, bus, false);
        }
        0x88 => {
            // Get Extended Memory Size in KiB (clamped to 65535 KiB)
            let kb = (bus.ext_ram.len() / 1024).min(65_535) as u16;
            cpu.set_reg16(reg::AX, kb);
            set_iret_cf(cpu, bus, false);
        }
        0xC0 => {
            // Get System Configuration Table
            cpu.segs[seg::ES] = SegmentReg::new_real(HLE_BIOS_SEG);
            cpu.set_reg16(reg::BX, stub_off::SYS_CONFIG_TBL);
            cpu.set_reg8(reg8::AH, 0x00);
            set_iret_cf(cpu, bus, false);
        }
        0xC2 => {
            // PS/2 Pointing Device BIOS Interface
            cpu.set_reg8(reg8::AH, 0x00);
            set_iret_cf(cpu, bus, false);
        }
        _ => {
            cpu.set_reg8(reg8::AH, 0x86);
            set_iret_cf(cpu, bus, true);
        }
    }
}

pub fn handle_int_16(cpu: &mut X86State, bus: &mut DosBus) {
    let ah = cpu.reg8(reg8::AH);
    match ah {
        0x00 | 0x10 => {
            // Read Keystroke (blocking via HLT rewind when BDA keyboard ring is empty!)
            if let Some(word) = bda_kbd_pop(bus) {
                cpu.set_reg16(reg::AX, word);
            } else if !bus.dos.in_dpmi_rm_sim {
                // Rewind back onto the `0xC4 0xC4` trap stub, enable IF, and HLT until a key arrives
                cpu.eip = cpu.eip.wrapping_sub(2);
                cpu.set_flag(eflags::IF, true);
                cpu.halted = true;
            } else {
                cpu.set_reg16(reg::AX, 0);
            }
        }
        0x01 | 0x11 => {
            // Check Keystroke Ready (ZF=0 if key available in BDA ring, ZF=1 if empty)
            if let Some(word) = bda_kbd_peek(bus) {
                cpu.set_reg16(reg::AX, word);
                set_iret_zf(cpu, bus, false);
            } else {
                cpu.set_reg16(reg::AX, 0);
                set_iret_zf(cpu, bus, true);
            }
        }
        0x02 => {
            sync_kbd_fifo_to_bda(bus);
            cpu.set_reg8(reg8::AL, (bus.chipset.kbd.shift_flags & 0xFF) as u8);
        }
        0x12 => {
            sync_kbd_fifo_to_bda(bus);
            cpu.set_reg16(reg::AX, bus.chipset.kbd.shift_flags);
        }
        0x05 => {
            // Push Keystroke into BDA Keyboard Ring Buffer (`CX = scan<<8 | ascii`)
            sync_kbd_fifo_to_bda(bus);
            if bda_kbd_push(bus, cpu.reg16(reg::CX)) {
                cpu.set_reg8(reg8::AL, 0);
            } else {
                cpu.set_reg8(reg8::AL, 1);
            }
        }
        _ => {}
    }
}

pub fn handle_int_1a(cpu: &mut X86State, bus: &mut DosBus) {
    let ah = cpu.reg8(reg8::AH);
    match ah {
        0x00 => {
            // Get System Timer Tick Count (`CX:DX = BDA 0040:006C`, `AL = midnight flag`)
            let lo = bus.peek_conv_ram16(0x046C);
            let hi = bus.peek_conv_ram16(0x046E);
            let midnight = bus.peek_conv_ram8(0x0470);
            bus.write_conv_ram8(0x0470, 0);
            cpu.set_reg16(reg::CX, hi);
            cpu.set_reg16(reg::DX, lo);
            cpu.set_reg8(reg8::AL, midnight);
        }
        0x01 => {
            bus.write_conv_ram16(0x046E, cpu.reg16(reg::CX));
            bus.write_conv_ram16(0x046C, cpu.reg16(reg::DX));
            bus.write_conv_ram8(0x0470, 0);
        }
        0x02 => {
            // Get Real-Time Clock Time (BCD: CH=hr, CL=min, DH=sec, DL=DST)
            let rtc = &bus.chipset.cmos;
            cpu.set_reg8(reg8::CH, to_bcd(rtc.hour));
            cpu.set_reg8(reg8::CL, to_bcd(rtc.minute));
            cpu.set_reg8(reg8::DH, to_bcd(rtc.second));
            cpu.set_reg8(reg8::DL, 0);
            set_iret_cf(cpu, bus, false);
        }
        0x03 => {
            let rtc = &mut bus.chipset.cmos;
            rtc.hour = from_bcd(cpu.reg8(reg8::CH)).min(23);
            rtc.minute = from_bcd(cpu.reg8(reg8::CL)).min(59);
            rtc.second = from_bcd(cpu.reg8(reg8::DH)).min(59);
            set_iret_cf(cpu, bus, false);
        }
        0x04 => {
            // Get Real-Time Clock Date (BCD: CH=century, CL=year, DH=month, DL=day)
            let rtc = &bus.chipset.cmos;
            cpu.set_reg8(reg8::CH, to_bcd((rtc.year / 100) as u8));
            cpu.set_reg8(reg8::CL, to_bcd((rtc.year % 100) as u8));
            cpu.set_reg8(reg8::DH, to_bcd(rtc.month));
            cpu.set_reg8(reg8::DL, to_bcd(rtc.day));
            set_iret_cf(cpu, bus, false);
        }
        0x05 => {
            let rtc = &mut bus.chipset.cmos;
            let cen = u16::from(from_bcd(cpu.reg8(reg8::CH)).clamp(19, 21));
            let yr = u16::from(from_bcd(cpu.reg8(reg8::CL)).min(99));
            rtc.year = cen * 100 + yr;
            rtc.month = from_bcd(cpu.reg8(reg8::DH)).clamp(1, 12);
            rtc.day = from_bcd(cpu.reg8(reg8::DL)).clamp(1, 31);
            set_iret_cf(cpu, bus, false);
        }
        _ => set_iret_cf(cpu, bus, true),
    }
}
