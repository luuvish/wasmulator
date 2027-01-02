// SPDX-License-Identifier: MIT
//! Clean-room Fujitsu FM Towns HLE System BIOS / Towns OS IPL Boot Stub (`$FFFC_0000..=$FFFF_FFFF`):
//! - Builds a 256 KiB clean-room ROM image (zero proprietary bytes) with real-mode reset vector
//!   at `$FFFF0`, PIC EOI handlers, and `0xC4 0xC4` HLE trap stubs for real & protected mode.
//! - Out-of-the-box IPL boot order: CD-ROM (`"IPL4"` sector 0) -> FDD0/FDD1 (`"IPL4"` or `0x55AA`)
//!   -> SCSI HDD0 (`"IPL4"` or `0x55AA`) -> Built-in 32-bit 80386DX clean-room HLE Towns OS /
//!   synthetic smoke workload!
//! - Clean-room HLE BIOS interrupts (active in both real mode via `on_bios_int`/`on_bios_trap`
//!   and 32-bit protected mode via `on_pm_int`/`on_pm_trap`, seamlessly bypassed when optional
//!   BYO `fmtowns-sys` is mounted):
//!   - `INT 90h`: FM Towns Keyboard / 2P Towns Pad / Bus Mouse BIOS
//!   - `INT 91h`: FM Towns Video / CRTC / Embedded `jis-font` Kanji Render BIOS
//!   - `INT 93h`: FM Towns Storage BIOS (CD-ROM Mode 1 + CD-DA, FDD0/1, CoW SCSI HDD0)
//!   - `INT 96h`: FM Towns RTC (Ricoh RF5C01) / 8 KiB CMOS RAM / System Info BIOS
//!   - `INT 21h` / `INT 9Eh`: Minimal Towns OS / DOS-extender helper subset
//!   - `INT 10h` / `INT 13h` / `INT 16h` / `INT 1Ah`: Real-mode x86 compatibility subset

use wasmulator_cdrom_drive::USER_DATA_SIZE;
use wasmulator_cpu_x86::{cr0, eflags, reg, seg, DescriptorTableReg, SegmentReg, X86Bus, X86State};

use crate::bus::FmTownsBus;
use crate::smoke_rom::{
    build_synthetic_smoke_program, scenario_for_config, FmTownsSmokeScenario, SMOKE_CODE_BASE,
    SMOKE_GDT_BASE, SMOKE_IDT_BASE, SMOKE_STACK_TOP,
};
use crate::video::{PageDepth, VRAM_BYTES, VRAM_PAGE_BYTES};

/// FM Towns System BIOS ROM size (`256 KiB` mapped at `$FFFC_0000..=$FFFF_FFFF`).
pub const HLE_SYS_ROM_BYTES: usize = 256 * 1024;

/// Real-mode segment base of the top 32 KiB HLE BIOS ROM mirror (`0xF800:0000` = `0x000F_8000`).
pub const HLE_BIOS_SEG: u16 = 0xF800;

/// Offsets inside segment `0xF800` for real-mode HLE stubs.
pub mod stub_off {
    pub const IRET: u16 = 0x0000;
    pub const MASTER_EOI: u16 = 0x0010;
    pub const SLAVE_EOI: u16 = 0x0020;
    pub const INT_90: u16 = 0x0040;
    pub const INT_91: u16 = 0x0048;
    pub const INT_93: u16 = 0x0050;
    pub const INT_96: u16 = 0x0058;
    pub const INT_9E: u16 = 0x0060;
    pub const INT_21: u16 = 0x0068;
    pub const PM_MASTER_EOI: u32 = 0xFFFC_0100;
    pub const PM_SLAVE_EOI: u32 = 0xFFFC_0120;
    pub const PM_IRETD: u32 = 0xFFFC_0140;
    pub const PM_TRAP_90: u32 = 0xFFFC_0160;
    pub const PM_TRAP_91: u32 = 0xFFFC_0168;
    pub const PM_TRAP_93: u32 = 0xFFFC_0170;
    pub const PM_TRAP_96: u32 = 0xFFFC_0178;
}

/// Builds the deterministic 256 KiB clean-room HLE Towns System BIOS ROM (`$FFFC_0000..=$FFFF_FFFF`).
pub fn build_hle_bios_rom() -> Vec<u8> {
    let mut rom = vec![0x90u8; HLE_SYS_ROM_BYTES];

    // 32-bit protected-mode ISR stubs at `$FFFC_0100..` (offset `0x0100` in ROM)
    // PM_MASTER_EOI: PUSH EAX; MOV AL, 0x20; OUT 0x00, AL; POP EAX; IRETD
    let pm_master_eoi: [u8; 7] = [0x50, 0xB0, 0x20, 0xE6, 0x00, 0x58, 0xCF];
    rom[0x0100..0x0100 + pm_master_eoi.len()].copy_from_slice(&pm_master_eoi);

    // PM_SLAVE_EOI: PUSH EAX; MOV AL, 0x20; OUT 0x10, AL; OUT 0x00, AL; POP EAX; IRETD
    let pm_slave_eoi: [u8; 9] = [0x50, 0xB0, 0x20, 0xE6, 0x10, 0xE6, 0x00, 0x58, 0xCF];
    rom[0x0120..0x0120 + pm_slave_eoi.len()].copy_from_slice(&pm_slave_eoi);

    // PM_IRETD: IRETD
    rom[0x0140] = 0xCF;

    // PM HLE trap stubs (`0xC4 0xC4; IRETD`)
    for off in [0x0160usize, 0x0168, 0x0170, 0x0178] {
        rom[off..off + 3].copy_from_slice(&[0xC4, 0xC4, 0xCF]);
    }

    // Real-mode top 32 KiB mirror (`$FFFF_8000..=$FFFF_FFFF`, ROM offset `0x38000`)
    let base = HLE_SYS_ROM_BYTES - 0x8000;
    rom[base + usize::from(stub_off::IRET)] = 0xCF;

    let rm_master_eoi: [u8; 7] = [0x50, 0xB0, 0x20, 0xE6, 0x00, 0x58, 0xCF];
    rom[base + usize::from(stub_off::MASTER_EOI)
        ..base + usize::from(stub_off::MASTER_EOI) + rm_master_eoi.len()]
        .copy_from_slice(&rm_master_eoi);

    let rm_slave_eoi: [u8; 9] = [0x50, 0xB0, 0x20, 0xE6, 0x10, 0xE6, 0x00, 0x58, 0xCF];
    rom[base + usize::from(stub_off::SLAVE_EOI)
        ..base + usize::from(stub_off::SLAVE_EOI) + rm_slave_eoi.len()]
        .copy_from_slice(&rm_slave_eoi);

    for off in [
        stub_off::INT_90,
        stub_off::INT_91,
        stub_off::INT_93,
        stub_off::INT_96,
        stub_off::INT_9E,
        stub_off::INT_21,
    ] {
        let p = base + usize::from(off);
        rom[p..p + 3].copy_from_slice(&[0xC4, 0xC4, 0xCF]);
    }

    // Clean-room HLE BIOS signature marker at `$FFFC_0000`
    let banner = b"WASMULATOR-FMTOWNS-HLE-BIOS-V1\0";
    rom[0..banner.len()].copy_from_slice(banner);

    // Real-mode x86 reset vector at `$FFFF_FFF0` (offset `0x3FFF0`): `JMP FAR F800:0000` + HLT fallback
    let rst = HLE_SYS_ROM_BYTES - 16;
    rom[rst..rst + 6].copy_from_slice(&[0xEA, 0x00, 0x00, 0x00, 0xF8, 0xF4]);

    rom
}

/// Writes an 8-byte 386 protected-mode descriptor into guest RAM at `addr`.
fn write_gdt_entry(
    bus: &mut FmTownsBus,
    addr: u32,
    base: u32,
    limit_pages: u32,
    access: u8,
    gran: u8,
) {
    let lim_lo = (limit_pages & 0xFFFF) as u16;
    let base_lo = (base & 0xFFFF) as u16;
    let base_mid = ((base >> 16) & 0xFF) as u8;
    let gran_byte = (gran & 0xF0) | (((limit_pages >> 16) & 0x0F) as u8);
    let base_hi = ((base >> 24) & 0xFF) as u8;

    let mut desc = [0u8; 8];
    desc[0..2].copy_from_slice(&lim_lo.to_le_bytes());
    desc[2..4].copy_from_slice(&base_lo.to_le_bytes());
    desc[4] = base_mid;
    desc[5] = access;
    desc[6] = gran_byte;
    desc[7] = base_hi;
    bus.write_ram_slice(addr, &desc);
}

/// Writes an 8-byte 32-bit interrupt gate into guest RAM IDT at `addr`.
fn write_idt_gate32(bus: &mut FmTownsBus, addr: u32, selector: u16, offset: u32) {
    let off_lo = (offset & 0xFFFF) as u16;
    let off_hi = ((offset >> 16) & 0xFFFF) as u16;
    let mut gate = [0u8; 8];
    gate[0..2].copy_from_slice(&off_lo.to_le_bytes());
    gate[2..4].copy_from_slice(&selector.to_le_bytes());
    gate[4] = 0x00;
    gate[5] = 0x8E; // Present, DPL=0, 32-bit Interrupt Gate
    gate[6..8].copy_from_slice(&off_hi.to_le_bytes());
    bus.write_ram_slice(addr, &gate);
}

/// Initializes real-mode IVT (`0x0000..0x03FF`) for real-mode IPL boots.
fn init_real_mode_ivt(bus: &mut FmTownsBus) {
    for vec in 0..256u16 {
        let off = match vec {
            0x40..=0x47 => stub_off::MASTER_EOI,
            0x48..=0x4F => stub_off::SLAVE_EOI,
            0x90 => stub_off::INT_90,
            0x91 => stub_off::INT_91,
            0x93 => stub_off::INT_93,
            0x96 => stub_off::INT_96,
            0x9E => stub_off::INT_9E,
            0x21 => stub_off::INT_21,
            _ => stub_off::IRET,
        };
        let addr = u32::from(vec) * 4;
        bus.write_ram_u16(addr, off);
        bus.write_ram_u16(addr + 2, HLE_BIOS_SEG);
    }
}

/// Attempts IPL boot from mounted CD-ROM, FDD0/FDD1, or SCSI HDD0.
/// Returns `true` if external bootable media was loaded into guest RAM and CPU state set.
///
/// Authentic FM Towns `"IPL4"` boot contract (`FMT-17`):
/// - CD-ROM: loads 16 sectors (`32 KiB`) at `$000B_0000`, sets `AX = 0x0001`, `BX = 0x0000`, `DX = 0x00C0`
/// - FDD0/1: loads 4 sectors at `$000B_0000`, sets `AX = 0x0002`, `BX = unit`, `DX = unit`
/// - SCSI HDD0: loads 4 sectors at `$000B_0000`, sets `AX = 0x0008`, `BX = 0x0000`, `DX = 0x0080`
fn try_boot_mounted_media(cpu: &mut X86State, bus: &mut FmTownsBus) -> bool {
    // 1. CD-ROM Boot (Slot 0): Check sector 0 for FM Towns `"IPL4"` header
    if bus.storage.cdc.has_disc() {
        let mut sec0 = [0u8; USER_DATA_SIZE];
        if bus.storage.cdc.read_sector_2048(0, &mut sec0).is_ok() && &sec0[0..4] == b"IPL4" {
            bus.write_ram_slice(0x000B_0000, &sec0);
            // Authentic Towns IPL loads 16 CD-ROM sectors (32 KiB) at $000B_0000..$000B_7FFF
            for s in 1..16u32 {
                let mut sec = [0u8; USER_DATA_SIZE];
                if bus.storage.cdc.read_sector_2048(s, &mut sec).is_ok() {
                    bus.write_ram_slice(0x000B_0000 + s * (USER_DATA_SIZE as u32), &sec);
                } else {
                    break;
                }
            }
            init_real_mode_ivt(bus);
            setup_real_mode_entry(
                cpu,
                0xB000,
                0x0004,
                0x0001,
                0x0000,
                0x00C0,
                bus.config.profile.has_fpu(),
            );
            return true;
        }
    }

    // 2. Floppy Boot (FDD0 / FDD1): Check sector C=0, H=0, R=1 for `"IPL4"` or `0x55AA`
    for drv in 0..2usize {
        let mut sec = Vec::new();
        if bus
            .storage
            .hle_fdd_read_sector(drv, 0, 0, 1, &mut sec)
            .is_ok()
            && sec.len() >= 512
        {
            if &sec[0..4] == b"IPL4" {
                let sec_len = sec.len() as u32;
                bus.write_ram_slice(0x000B_0000, &sec);
                // Authentic Towns IPL loads 4 FDD sectors starting at C=0, H=0, R=1
                let geom = bus
                    .storage
                    .fdc
                    .disk_geometry(drv)
                    .unwrap_or(wasmulator_fdc_disk::GEOM_FMTOWNS_1230K);
                let spt = geom.sectors_per_track.max(1);
                let sides = geom.sides.max(1);
                let (mut c, mut h, mut r) = (0u8, 0u8, 2u8);
                for s in 1..4u32 {
                    if r > spt {
                        r = 1;
                        h += 1;
                        if h >= sides {
                            h = 0;
                            c = c.wrapping_add(1);
                        }
                    }
                    let mut next = Vec::new();
                    if bus
                        .storage
                        .hle_fdd_read_sector(drv, c, h, r, &mut next)
                        .is_ok()
                    {
                        bus.write_ram_slice(0x000B_0000 + s * sec_len, &next);
                    } else {
                        break;
                    }
                    r += 1;
                }
                init_real_mode_ivt(bus);
                setup_real_mode_entry(
                    cpu,
                    0xB000,
                    0x0004,
                    0x0002,
                    drv as u16,
                    drv as u16,
                    bus.config.profile.has_fpu(),
                );
                return true;
            }
            if sec[510] == 0x55 && sec[511] == 0xAA {
                bus.write_ram_slice(0x0000_7C00, &sec);
                init_real_mode_ivt(bus);
                setup_real_mode_entry(
                    cpu,
                    0x0000,
                    0x7C00,
                    0x0002,
                    drv as u16,
                    drv as u16,
                    bus.config.profile.has_fpu(),
                );
                return true;
            }
        }
    }

    // 3. SCSI HDD0 Boot (Slot 3): Check LBA 0 for `"IPL4"` or `0x55AA`
    if bus.storage.scsi.is_mounted() {
        let mut sec = Vec::new();
        if bus.storage.scsi.read_sectors(0, 1, &mut sec).is_ok() && sec.len() >= 256 {
            if &sec[0..4] == b"IPL4" {
                let mut boot_sectors = Vec::new();
                if bus
                    .storage
                    .scsi
                    .read_sectors(0, 4, &mut boot_sectors)
                    .is_ok()
                {
                    bus.write_ram_slice(0x000B_0000, &boot_sectors);
                } else {
                    bus.write_ram_slice(0x000B_0000, &sec);
                }
                init_real_mode_ivt(bus);
                setup_real_mode_entry(
                    cpu,
                    0xB000,
                    0x0004,
                    0x0008,
                    0x0000,
                    0x0080,
                    bus.config.profile.has_fpu(),
                );
                return true;
            }
            if sec.len() >= 512 && sec[510] == 0x55 && sec[511] == 0xAA {
                bus.write_ram_slice(0x0000_7C00, &sec);
                init_real_mode_ivt(bus);
                setup_real_mode_entry(
                    cpu,
                    0x0000,
                    0x7C00,
                    0x0008,
                    0x0000,
                    0x0080,
                    bus.config.profile.has_fpu(),
                );
                return true;
            }
        }
    }

    false
}

fn setup_real_mode_entry(
    cpu: &mut X86State,
    cs: u16,
    ip: u16,
    ax: u16,
    bx: u16,
    dx: u16,
    has_fpu: bool,
) {
    cpu.cr0 = if has_fpu { cr0::ET | cr0::MP } else { cr0::EM };
    cpu.segs[seg::CS] = SegmentReg::new_real_code(cs);
    cpu.segs[seg::DS] = SegmentReg::new_real(cs);
    cpu.segs[seg::ES] = SegmentReg::new_real(cs);
    cpu.segs[seg::SS] = SegmentReg::new_real(0x0000);
    cpu.segs[seg::FS] = SegmentReg::new_real(0x0000);
    cpu.segs[seg::GS] = SegmentReg::new_real(0x0000);
    cpu.eip = u32::from(ip);
    cpu.set_reg32(reg::EAX, u32::from(ax));
    cpu.set_reg32(reg::EBX, u32::from(bx));
    cpu.set_reg32(reg::ESP, 0x7000);
    cpu.set_reg32(reg::EDX, u32::from(dx));
    cpu.eflags = eflags::RESERVED1 | eflags::IF;
}

/// Initializes clean-room 32-bit Flat Protected Mode (`CR0.PE = 1`, 4 GiB flat GDT & 32-bit IDT)
/// and loads a clean-room synthetic 80386DX program into guest RAM at [`SMOKE_CODE_BASE`].
pub fn install_32bit_smoke_program(
    cpu: &mut X86State,
    bus: &mut FmTownsBus,
    scenario: FmTownsSmokeScenario,
) {
    // 1. Disable low-1MiB shadowing over RAM so 32-bit flat programs access RAM + `$8000_0000+` cleanly
    bus.chipset.sys_mem_ctrl_404 = 0x80;
    bus.chipset.rom_vram_ctrl_480 = 0x01;

    // 2. Build 4 GiB Flat 32-bit GDT at `SMOKE_GDT_BASE`:
    //    0x00: Null, 0x08: 32-bit Flat Code (0..4 GiB), 0x10: 32-bit Flat Data (0..4 GiB)
    write_gdt_entry(bus, SMOKE_GDT_BASE, 0, 0, 0x00, 0x00);
    write_gdt_entry(bus, SMOKE_GDT_BASE + 8, 0, 0x000F_FFFF, 0x9A, 0xCF);
    write_gdt_entry(bus, SMOKE_GDT_BASE + 16, 0, 0x000F_FFFF, 0x92, 0xCF);

    // 3. Build 256-entry 32-bit IDT at `SMOKE_IDT_BASE` pointing to `$FFFC_0100+` EOI/IRETD stubs
    for vec in 0..256u32 {
        let handler = match vec {
            0x40..=0x47 => stub_off::PM_MASTER_EOI,
            0x48..=0x4F => stub_off::PM_SLAVE_EOI,
            0x90 => stub_off::PM_TRAP_90,
            0x91 => stub_off::PM_TRAP_91,
            0x93 => stub_off::PM_TRAP_93,
            0x96 => stub_off::PM_TRAP_96,
            _ => stub_off::PM_IRETD,
        };
        write_idt_gate32(bus, SMOKE_IDT_BASE + vec * 8, 0x0008, handler);
    }

    // 4. Assemble and load genuine 32-bit 80386DX machine code for `scenario`
    let code = build_synthetic_smoke_program(scenario, bus.config);
    bus.write_ram_slice(SMOKE_CODE_BASE, &code);

    // 5. Enter 32-bit Flat Protected Mode cleanly (matching real Towns OS / DOS-Extender flat env)
    cpu.cr0 = cr0::PE
        | if bus.config.profile.has_fpu() {
            cr0::ET | cr0::MP
        } else {
            cr0::EM
        };
    cpu.gdtr = DescriptorTableReg {
        base: SMOKE_GDT_BASE,
        limit: 23,
    };
    cpu.idtr = DescriptorTableReg {
        base: SMOKE_IDT_BASE,
        limit: (256 * 8 - 1) as u16,
    };

    let code_seg = SegmentReg {
        selector: 0x0008,
        base: 0,
        limit: 0xFFFF_FFFF,
        access: 0x9A,
        gran: 0xC0, // G=1, D=1 (32-bit)
        valid: true,
    };
    let data_seg = SegmentReg {
        selector: 0x0010,
        base: 0,
        limit: 0xFFFF_FFFF,
        access: 0x92,
        gran: 0xC0, // G=1, B=1 (32-bit)
        valid: true,
    };
    cpu.segs[seg::CS] = code_seg;
    cpu.segs[seg::DS] = data_seg;
    cpu.segs[seg::ES] = data_seg;
    cpu.segs[seg::SS] = data_seg;
    cpu.segs[seg::FS] = data_seg;
    cpu.segs[seg::GS] = data_seg;
    cpu.cpl = 0;
    cpu.eip = SMOKE_CODE_BASE;
    cpu.set_reg32(reg::ESP, SMOKE_STACK_TOP);
    cpu.set_reg32(reg::EBP, SMOKE_STACK_TOP);
    cpu.eflags = eflags::RESERVED1 | eflags::IF;
}

/// Initializes clean-room HLE Towns BIOS on reset: boots mounted CD-ROM/FDD/SCSI media if
/// bootable, or starts the built-in 32-bit 80386DX clean-room HLE Towns OS smoke workload.
pub fn init_hle_bios_and_boot(
    cpu: &mut X86State,
    bus: &mut FmTownsBus,
    override_scenario: Option<FmTownsSmokeScenario>,
) {
    if override_scenario.is_none() && try_boot_mounted_media(cpu, bus) {
        return;
    }
    let scenario = override_scenario.unwrap_or_else(|| scenario_for_config(bus.config));
    install_32bit_smoke_program(cpu, bus, scenario);
}

// ============================================================================
// Clean-Room HLE Towns BIOS Interrupt & Trap Handlers (`on_bios_int` / `on_pm_int`)
// ============================================================================

/// Helper to compute a caller's linear pointer in either 32-bit flat PM (`reg32`) or real mode (`seg:off`).
#[inline]
fn caller_linear_ptr(cpu: &X86State, seg_idx: usize, off_reg: usize) -> u32 {
    if cpu.is_pm() && !cpu.is_v86() && cpu.cs_is_32() {
        cpu.segs[seg_idx].base.wrapping_add(cpu.reg32(off_reg))
    } else {
        cpu.segs[seg_idx]
            .base
            .wrapping_add(u32::from(cpu.reg16(off_reg)))
    }
}

/// Writes `data` to guest linear address `linear_base`, translating through 386 page tables
/// (`CR0.PG` / `CR3`) when paging is enabled (`FMT-17`) and marking SMC dirty pages (`FMT-02`).
fn write_guest_linear_bytes(
    cpu: &mut X86State,
    bus: &mut FmTownsBus,
    linear_base: u32,
    data: &[u8],
) -> bool {
    if data.is_empty() {
        return true;
    }
    if !cpu.is_paging() {
        bus.write_ram_slice(linear_base, data);
        cpu.mark_smc_range(linear_base, data.len() as u32);
        return true;
    }
    let mut done = 0usize;
    while done < data.len() {
        let cur_lin = linear_base.wrapping_add(done as u32);
        let Some(phys) = cpu.translate_linear_peek(bus, cur_lin) else {
            return false;
        };
        let page_rem = 4096usize - ((cur_lin & 0xFFF) as usize);
        let take = page_rem.min(data.len() - done);
        bus.write_ram_slice(phys, &data[done..done + take]);
        cpu.mark_smc_range(phys, take as u32);
        done += take;
    }
    true
}

/// Reads `out.len()` bytes from guest linear address `linear_base`, translating through 386 page
/// tables (`CR0.PG` / `CR3`) when paging is enabled (`FMT-17`).
fn read_guest_linear_bytes(
    cpu: &X86State,
    bus: &FmTownsBus,
    linear_base: u32,
    out: &mut [u8],
) -> bool {
    if out.is_empty() {
        return true;
    }
    if !cpu.is_paging() {
        for (i, slot) in out.iter_mut().enumerate() {
            *slot = bus.peek8(linear_base.wrapping_add(i as u32));
        }
        return true;
    }
    let mut done = 0usize;
    while done < out.len() {
        let cur_lin = linear_base.wrapping_add(done as u32);
        let Some(phys) = cpu.translate_linear_peek(bus, cur_lin) else {
            return false;
        };
        let page_rem = 4096usize - ((cur_lin & 0xFFF) as usize);
        let take = page_rem.min(out.len() - done);
        for j in 0..take {
            out[done + j] = bus.peek8(phys.wrapping_add(j as u32));
        }
        done += take;
    }
    true
}

/// Handles `INT vector` in real mode (`on_bios_int`) or 32-bit protected mode (`on_pm_int`).
pub fn handle_hle_int(vector: u8, cpu: &mut X86State, bus: &mut FmTownsBus) -> bool {
    match vector {
        0x90 => handle_int90_input(cpu, bus),
        0x91 => handle_int91_video_kanji(cpu, bus),
        0x93 => handle_int93_storage(cpu, bus),
        0x96 => handle_int96_rtc_cmos_sys(cpu, bus),
        0x9E | 0x21 => handle_int21_towns_os(cpu, bus),
        0x10 => handle_int10_compat(cpu, bus),
        0x13 => handle_int13_compat(cpu, bus),
        0x16 => handle_int16_compat(cpu, bus),
        0x1A => handle_int1a_compat(cpu, bus),
        _ => false,
    }
}

/// Handles `0xC4 0xC4` sentinel HLE ROM trap stubs in both real mode and protected mode.
pub fn handle_hle_trap(cs: u16, eip: u32, cpu: &mut X86State, bus: &mut FmTownsBus) -> bool {
    let vec = if cpu.is_pm() && !cpu.is_v86() {
        match eip {
            stub_off::PM_TRAP_90 => Some(0x90u8),
            stub_off::PM_TRAP_91 => Some(0x91),
            stub_off::PM_TRAP_93 => Some(0x93),
            stub_off::PM_TRAP_96 => Some(0x96),
            _ => None,
        }
    } else if cs == HLE_BIOS_SEG {
        match eip as u16 {
            stub_off::INT_90 => Some(0x90u8),
            stub_off::INT_91 => Some(0x91),
            stub_off::INT_93 => Some(0x93),
            stub_off::INT_96 => Some(0x96),
            stub_off::INT_9E => Some(0x9E),
            stub_off::INT_21 => Some(0x21),
            _ => None,
        }
    } else {
        None
    };

    let Some(v) = vec else {
        return false;
    };
    // Advance past `0xC4 0xC4` so execution lands cleanly on the trailing `IRET` / `IRETD`
    cpu.eip = cpu.eip.wrapping_add(2);
    handle_hle_int(v, cpu, bus)
}

/// `INT 90h`: FM Towns Keyboard, 2P 6-Button Towns Pad, and 2-Button Bus Mouse BIOS.
/// - `AH = 0x00`: Poll next keyboard packet (`AL = scan_code`, `AH = flags`, `ZF=1` if empty)
/// - `AH = 0x01`: Read live keyboard matrix summary (`AL = pressed count`, `AH = layout`)
/// - `AH = 0x02`: Read 2P 6-button Towns Pads (`EAX = pad0`, `EBX = pad1`)
/// - `AH = 0x03`: Read & consume Bus Mouse deltas (`AL = dx as u8`, `AH = dy as u8`, `BL = buttons`)
fn handle_int90_input(cpu: &mut X86State, bus: &mut FmTownsBus) -> bool {
    let func = cpu.reg8(4); // AH
    match func {
        0x00 => {
            if bus.chipset.kbd.fifo.len() >= 2 {
                let flags = bus.chipset.kbd.read_data();
                let sc = bus.chipset.kbd.read_data();
                cpu.set_reg16(reg::AX, (u16::from(flags) << 8) | u16::from(sc));
                cpu.eflags &= !eflags::ZF;
            } else {
                cpu.set_reg16(reg::AX, 0);
                cpu.eflags |= eflags::ZF;
            }
            true
        }
        0x01 => {
            let cnt = bus.chipset.kbd.pressed_key_count();
            let layout = bus.chipset.kbd.layout;
            cpu.set_reg16(reg::AX, (u16::from(layout) << 8) | u16::from(cnt));
            true
        }
        0x02 => {
            cpu.set_reg32(reg::EAX, bus.chipset.gameport.pads[0]);
            cpu.set_reg32(reg::EBX, bus.chipset.gameport.pads[1]);
            true
        }
        0x03 => {
            let (dx, dy, btns) = bus.chipset.gameport.consume_mouse_deltas();
            cpu.set_reg16(reg::AX, (u16::from(dy as u8) << 8) | u16::from(dx as u8));
            cpu.set_reg8(3, btns); // BL
            true
        }
        _ => {
            cpu.set_reg8(4, 0xFF);
            true
        }
    }
}

/// Plots 1 pixel onto CRTC Page 0 (handling `Color16`, `Color256`, and `Color32768` across both
/// 2-layer and 1-layer interleaved VRAM, `FMT-09`, `FMT-22`).
#[allow(clippy::too_many_arguments)]
fn plot_int91_pixel(
    bus: &mut FmTownsBus,
    single_512k: bool,
    p0_depth: PageDepth,
    stride: usize,
    vram_lim: usize,
    px: usize,
    py: usize,
    color: u8,
) {
    let write_byte = |b: &mut FmTownsBus, off: usize, val: u8| {
        if single_512k {
            b.video.write_vram_1layer(off, val);
        } else {
            b.video.vram[off] = val;
        }
    };
    let read_byte = |b: &FmTownsBus, off: usize| -> u8 {
        if single_512k {
            b.video.read_vram_1layer(off)
        } else {
            b.video.vram[off]
        }
    };

    match p0_depth {
        PageDepth::Color16 => {
            let off = py * stride + (px >> 1);
            if off < vram_lim {
                let prev = read_byte(bus, off);
                let nib = color & 0x0F;
                let next = if (px & 1) == 0 {
                    (prev & 0xF0) | nib
                } else {
                    (prev & 0x0F) | (nib << 4)
                };
                write_byte(bus, off, next);
            }
        }
        PageDepth::Color256 => {
            let off = py * stride + px;
            if off < vram_lim {
                write_byte(bus, off, color);
            }
        }
        PageDepth::Color32768 => {
            let off = py * stride + px * 2;
            if off + 1 < vram_lim {
                let rgb = bus.video.palette_rgb[usize::from(color)];
                let grb = crate::video::pack_grb555(rgb[0] >> 3, rgb[1] >> 3, rgb[2] >> 3, false);
                let [lo, hi] = grb.to_le_bytes();
                write_byte(bus, off, lo);
                write_byte(bus, off + 1, hi);
            }
        }
        PageDepth::Disabled => {}
    }
}

/// `INT 91h`: FM Towns Video, CRTC, and Embedded/BYO `FMT_FNT.ROM` Kanji Render BIOS.
/// - `AH = 0x00`: Blit 16×16 JIS X 0208 Kanji glyph (`BX = JIS code`, `CX = x`, `DX = y`, `AL = color` on Page 0)
/// - `AH = 0x01`: Blit 8×16 ANK ASCII/Kana glyph (`BL = char`, `CX = x`, `DX = y`, `AL = color` on Page 0)
/// - `AH = 0x02`: Query active CRTC dimensions (`AX = width`, `BX = height`)
fn handle_int91_video_kanji(cpu: &mut X86State, bus: &mut FmTownsBus) -> bool {
    let func = cpu.reg8(4); // AH
    let color = cpu.reg8(0); // AL
    let single_512k = bus.video.is_single_layer();
    let p0_depth = PageDepth::from_bits(bus.video.crtc_regs[28] >> 2);
    let unit = if single_512k { 8usize } else { 4usize };
    let lo_bytes = usize::from(bus.video.crtc_regs[20]) * unit;
    let width = usize::from(bus.video.active_width);
    let stride = if lo_bytes == 0 {
        match p0_depth {
            PageDepth::Color16 => (width / 2).max(1),
            PageDepth::Color256 | PageDepth::Disabled => width.max(1),
            PageDepth::Color32768 => (width * 2).max(2),
        }
    } else {
        lo_bytes
    };
    let vram_lim = if single_512k {
        VRAM_BYTES
    } else {
        VRAM_PAGE_BYTES
    };

    match func {
        0x00 => {
            let jis = cpu.reg16(reg::BX);
            let jis_hi = (jis >> 8) as u8;
            let jis_lo = (jis & 0xFF) as u8;
            let x0 = usize::from(cpu.reg16(reg::CX));
            let y0 = usize::from(cpu.reg16(reg::DX));
            for row in 0..16usize {
                let left = bus
                    .video
                    .read_kanji_port_byte(jis_hi, jis_lo, row as u8, false);
                let right = bus
                    .video
                    .read_kanji_port_byte(jis_hi, jis_lo, row as u8, true);
                let bits = (u16::from(left) << 8) | u16::from(right);
                for col in 0..16usize {
                    if (bits & (0x8000u16 >> col)) != 0 {
                        plot_int91_pixel(
                            bus,
                            single_512k,
                            p0_depth,
                            stride,
                            vram_lim,
                            x0 + col,
                            y0 + row,
                            color,
                        );
                    }
                }
            }
            bus.vram_touched = true;
            cpu.set_reg8(4, 0);
            true
        }
        0x01 => {
            let ch = cpu.reg8(3); // BL
            let x0 = usize::from(cpu.reg16(reg::CX));
            let y0 = usize::from(cpu.reg16(reg::DX));
            for row in 0..16usize {
                let bits = bus.video.read_ank16_row(ch, row as u8);
                for col in 0..8usize {
                    if (bits & (0x80u8 >> col)) != 0 {
                        plot_int91_pixel(
                            bus,
                            single_512k,
                            p0_depth,
                            stride,
                            vram_lim,
                            x0 + col,
                            y0 + row,
                            color,
                        );
                    }
                }
            }
            bus.vram_touched = true;
            cpu.set_reg8(4, 0);
            true
        }
        0x02 => {
            cpu.set_reg16(reg::AX, bus.video.active_width);
            cpu.set_reg16(reg::BX, bus.video.active_height);
            true
        }
        _ => {
            cpu.set_reg8(4, 0xFF);
            true
        }
    }
}

/// `INT 93h`: FM Towns Disk / CD-ROM / FDD / SCSI BIOS.
/// - `AH = 0x05`, `AL = dev`: Read sectors (`AL`: `0xC0`=CD-ROM, `0x20`/`0x21`=FDD0/1, `0xB0`=SCSI HDD0;
///   `ECX` = LBA, `DX` = sector count, `ES:EDI`/`ES:DI` = buffer)
/// - `AH = 0x06`, `AL = dev`: Write sectors (`0x20`/`0x21`=FDD0/1, `0xB0`=SCSI HDD0; `ECX`=LBA, `DX`=count, `ES:EDI` buffer)
/// - `AH = 0x50`: Play CD-DA (`ECX` = start LBA, `EDX` = end LBA)
/// - `AH = 0x51`: Stop CD-DA
fn handle_int93_storage(cpu: &mut X86State, bus: &mut FmTownsBus) -> bool {
    let func = cpu.reg8(4); // AH
    let dev = cpu.reg8(0); // AL
    match func {
        0x05 => {
            let lba = cpu.reg32(reg::ECX);
            let count = cpu.reg16(reg::DX).clamp(1, 32);
            let dst = caller_linear_ptr(cpu, seg::ES, reg::EDI);
            let mut ok = true;
            let mut offset = 0u32;

            match dev {
                0xC0 => {
                    let mut sec = [0u8; USER_DATA_SIZE];
                    for i in 0..u32::from(count) {
                        if bus.storage.cdc.read_sector_2048(lba + i, &mut sec).is_ok()
                            && write_guest_linear_bytes(cpu, bus, dst.wrapping_add(offset), &sec)
                        {
                            offset = offset.wrapping_add(USER_DATA_SIZE as u32);
                        } else {
                            ok = false;
                            break;
                        }
                    }
                }
                0x20 | 0x21 => {
                    let drv = usize::from(dev & 1);
                    let geom = bus
                        .storage
                        .fdc
                        .disk_geometry(drv)
                        .unwrap_or(wasmulator_fdc_disk::GEOM_FMTOWNS_1230K);
                    let spt = u32::from(geom.sectors_per_track.max(1));
                    let sides = u32::from(geom.sides.max(1));
                    let mut sec = Vec::new();
                    for i in 0..u32::from(count) {
                        let cur = lba + i;
                        let rec = ((cur % spt) + 1) as u8;
                        let head = ((cur / spt) % sides) as u8;
                        let cyl = (cur / (spt * sides)) as u8;
                        if bus
                            .storage
                            .hle_fdd_read_sector(drv, cyl, head, rec, &mut sec)
                            .is_ok()
                            && write_guest_linear_bytes(cpu, bus, dst.wrapping_add(offset), &sec)
                        {
                            offset = offset.wrapping_add(sec.len() as u32);
                        } else {
                            ok = false;
                            break;
                        }
                    }
                }
                0xB0 => {
                    let mut buf = Vec::new();
                    if bus
                        .storage
                        .scsi
                        .read_sectors(u64::from(lba), u32::from(count), &mut buf)
                        .is_ok()
                    {
                        ok = write_guest_linear_bytes(cpu, bus, dst, &buf);
                    } else {
                        ok = false;
                    }
                }
                _ => ok = false,
            }

            if ok {
                cpu.set_reg8(4, 0x00);
                cpu.eflags &= !eflags::CF;
            } else {
                cpu.set_reg8(4, 0x80);
                cpu.eflags |= eflags::CF;
            }
            true
        }
        0x06 => {
            let lba = cpu.reg32(reg::ECX);
            let count = cpu.reg16(reg::DX).clamp(1, 32);
            let src = caller_linear_ptr(cpu, seg::ES, reg::EDI);
            let mut ok = true;

            match dev {
                0x20 | 0x21 => {
                    let drv = usize::from(dev & 1);
                    let geom = bus
                        .storage
                        .fdc
                        .disk_geometry(drv)
                        .unwrap_or(wasmulator_fdc_disk::GEOM_FMTOWNS_1230K);
                    let sec_len = usize::from(geom.sector_size.max(128));
                    let spt = u32::from(geom.sectors_per_track.max(1));
                    let sides = u32::from(geom.sides.max(1));
                    let mut buf = vec![0u8; sec_len];
                    for i in 0..u32::from(count) {
                        let base = src.wrapping_add(i * (sec_len as u32));
                        if !read_guest_linear_bytes(cpu, bus, base, &mut buf) {
                            ok = false;
                            break;
                        }
                        let cur = lba + i;
                        let rec = ((cur % spt) + 1) as u8;
                        let head = ((cur / spt) % sides) as u8;
                        let cyl = (cur / (spt * sides)) as u8;
                        if bus
                            .storage
                            .hle_fdd_write_sector(drv, cyl, head, rec, &buf)
                            .is_err()
                        {
                            ok = false;
                            break;
                        }
                    }
                }
                0xB0 => {
                    let sec_len = usize::from(
                        bus.storage
                            .scsi
                            .hdd_geom
                            .map_or(512, |g| g.sector_size.max(256)),
                    );
                    let total = usize::from(count) * sec_len;
                    let mut buf = vec![0u8; total];
                    if !read_guest_linear_bytes(cpu, bus, src, &mut buf)
                        || bus
                            .storage
                            .scsi
                            .write_sectors(u64::from(lba), &buf)
                            .is_err()
                    {
                        ok = false;
                    }
                }
                _ => ok = false,
            }

            if ok {
                cpu.set_reg8(4, 0x00);
                cpu.eflags &= !eflags::CF;
            } else {
                cpu.set_reg8(4, 0x80);
                cpu.eflags |= eflags::CF;
            }
            true
        }
        0x50 => {
            if bus.storage.cdc.has_disc() {
                bus.storage.cdc.cdda_lba = cpu.reg32(reg::ECX);
                bus.storage.cdc.cdda_end_lba = cpu.reg32(reg::EDX).max(bus.storage.cdc.cdda_lba);
                bus.storage.cdc.cdda_playing = true;
                bus.storage.cdc.cdda_paused = false;
                bus.storage.cdc.cdda_sample_idx = 0;
                bus.storage.cdc.cdda_sector_valid = false;
                cpu.set_reg8(4, 0x00);
                cpu.eflags &= !eflags::CF;
            } else {
                cpu.set_reg8(4, 0x80);
                cpu.eflags |= eflags::CF;
            }
            true
        }
        0x51 => {
            bus.storage.cdc.cdda_playing = false;
            bus.storage.cdc.cdda_paused = false;
            cpu.set_reg8(4, 0x00);
            cpu.eflags &= !eflags::CF;
            true
        }
        _ => {
            cpu.set_reg8(4, 0x00);
            cpu.eflags &= !eflags::CF;
            true
        }
    }
}

/// `INT 96h`: FM Towns OKI MSM58321 RTC, 8 KiB CMOS RAM, and Hardware Info BIOS.
/// - `AH = 0x00`: Read RTC BCD date/time -> writes 7 bytes to `ES:EDI` (`[YY,MM,DD,DOW,HH,MI,SS]`)
/// - `AH = 0x01`: Read CMOS byte (`BX = offset`) -> `AL`
/// - `AH = 0x02`: Write CMOS byte (`BX = offset`, `AL = val`)
/// - `AH = 0x03`: Query System Config (`AX = machine_id`, `BX = ram_mb`, `CL = has_fpu`)
fn handle_int96_rtc_cmos_sys(cpu: &mut X86State, bus: &mut FmTownsBus) -> bool {
    let func = cpu.reg8(4); // AH
    match func {
        0x00 => {
            let bcd = bus.chipset.rtc.to_bcd_bytes();
            let dst = caller_linear_ptr(cpu, seg::ES, reg::EDI);
            if write_guest_linear_bytes(cpu, bus, dst, &bcd) {
                cpu.set_reg8(4, 0x00);
            } else {
                cpu.set_reg8(4, 0x80);
            }
            true
        }
        0x01 => {
            let off = usize::from(cpu.reg16(reg::BX));
            let val = bus.chipset.read_cmos(off);
            cpu.set_reg8(0, val); // AL
            cpu.set_reg8(4, 0x00);
            true
        }
        0x02 => {
            let off = usize::from(cpu.reg16(reg::BX));
            let val = cpu.reg8(0); // AL
            bus.chipset.write_cmos(off, val);
            cpu.set_reg8(4, 0x00);
            true
        }
        0x03 => {
            cpu.set_reg16(reg::AX, bus.config.profile.machine_id_word());
            cpu.set_reg16(reg::BX, u16::from(bus.config.ram_mb));
            cpu.set_reg8(1, u8::from(bus.config.profile.has_fpu())); // CL
            true
        }
        _ => {
            cpu.set_reg8(4, 0xFF);
            true
        }
    }
}

/// Minimal `INT 21h` / `INT 9Eh` Towns OS / DOS-extender helper subset.
fn handle_int21_towns_os(cpu: &mut X86State, bus: &mut FmTownsBus) -> bool {
    let func = cpu.reg8(4); // AH
    match func {
        0x2A => {
            // Get Date
            cpu.set_reg16(reg::CX, 1900 + u16::from(bus.chipset.rtc.year));
            cpu.set_reg16(
                reg::DX,
                (u16::from(bus.chipset.rtc.month) << 8) | u16::from(bus.chipset.rtc.day),
            );
            cpu.set_reg8(0, bus.chipset.rtc.dow);
            true
        }
        0x2C => {
            // Get Time
            cpu.set_reg16(
                reg::CX,
                (u16::from(bus.chipset.rtc.hour) << 8) | u16::from(bus.chipset.rtc.minute),
            );
            cpu.set_reg16(reg::DX, u16::from(bus.chipset.rtc.second) << 8);
            true
        }
        0x30 => {
            // Towns OS / DOS version 3.30
            cpu.set_reg16(reg::AX, 0x1E03);
            cpu.set_reg16(reg::BX, 0x0000);
            true
        }
        0x4C => {
            // Halt cleanly on program exit
            cpu.halted = true;
            true
        }
        _ => {
            cpu.eflags &= !eflags::CF;
            true
        }
    }
}

fn handle_int10_compat(cpu: &mut X86State, _bus: &mut FmTownsBus) -> bool {
    cpu.set_reg8(4, 0);
    true
}

fn handle_int13_compat(cpu: &mut X86State, bus: &mut FmTownsBus) -> bool {
    let func = cpu.reg8(4); // AH
    if func == 0x00 {
        cpu.set_reg8(4, 0);
        cpu.eflags &= !eflags::CF;
        return true;
    }
    if func == 0x02 {
        // Real-mode CHS FDD sector read (DL=drive, CH=cyl, DH=head, CL=sec, AL=count, ES:BX=buf)
        // Wraps seamlessly across sectors_per_track -> heads -> cylinders (`FMT-17`).
        let drv = usize::from(cpu.reg8(2) & 1); // DL
        let mut cur_cyl = cpu.reg8(5); // CH
        let mut cur_head = cpu.reg8(6); // DH
        let mut cur_sec = (cpu.reg8(1) & 0x3F).max(1); // CL
        let count = cpu.reg8(0).max(1); // AL
        let dst = caller_linear_ptr(cpu, seg::ES, reg::EBX);
        let geom = bus
            .storage
            .fdc
            .disk_geometry(drv)
            .unwrap_or(wasmulator_fdc_disk::GEOM_FMTOWNS_1230K);
        let spt = geom.sectors_per_track.max(1);
        let sides = geom.sides.max(1);

        let mut buf = Vec::new();
        let mut off = 0u32;
        for _ in 0..count {
            if bus
                .storage
                .hle_fdd_read_sector(drv, cur_cyl, cur_head, cur_sec, &mut buf)
                .is_ok()
                && write_guest_linear_bytes(cpu, bus, dst.wrapping_add(off), &buf)
            {
                off = off.wrapping_add(buf.len() as u32);
            } else {
                cpu.set_reg8(4, 0x04);
                cpu.eflags |= eflags::CF;
                return true;
            }
            cur_sec += 1;
            if cur_sec > spt {
                cur_sec = 1;
                cur_head += 1;
                if cur_head >= sides {
                    cur_head = 0;
                    cur_cyl = cur_cyl.wrapping_add(1);
                }
            }
        }
        cpu.set_reg8(4, 0x00);
        cpu.eflags &= !eflags::CF;
        return true;
    }
    cpu.set_reg8(4, 0x00);
    cpu.eflags &= !eflags::CF;
    true
}

fn handle_int16_compat(cpu: &mut X86State, bus: &mut FmTownsBus) -> bool {
    let func = cpu.reg8(4);
    if func == 0x01 {
        if bus.chipset.kbd.fifo.len() >= 2 {
            cpu.eflags &= !eflags::ZF;
        } else {
            cpu.eflags |= eflags::ZF;
        }
        return true;
    }
    if func == 0x00 {
        if bus.chipset.kbd.fifo.len() >= 2 {
            let fl = bus.chipset.kbd.read_data();
            let sc = bus.chipset.kbd.read_data();
            cpu.set_reg16(reg::AX, (u16::from(fl) << 8) | u16::from(sc));
        } else {
            cpu.set_reg16(reg::AX, 0);
        }
        return true;
    }
    true
}

fn handle_int1a_compat(cpu: &mut X86State, bus: &mut FmTownsBus) -> bool {
    let ticks = u32::from(bus.chipset.rtc.hour) * 65543
        + u32::from(bus.chipset.rtc.minute) * 1092
        + u32::from(bus.chipset.rtc.second) * 18;
    cpu.set_reg16(reg::CX, (ticks >> 16) as u16);
    cpu.set_reg16(reg::DX, (ticks & 0xFFFF) as u16);
    cpu.set_reg8(0, 0);
    true
}
