// SPDX-License-Identifier: MIT
//! Clean-Room HLE Kickstart Boot Stub (zero proprietary ROM bytes!):
//! - Generates a 512 KiB clean-room ROM image at `$F80000..$FFFFFF` containing genuine MC68000
//!   bootstrap & standby display code plus `LINE_A` (`$A0xx`) hypercall stubs for core AmigaOS
//!   vectors (`exec.library`, `dos.library`, `graphics.library`, `trackdisk.device`, `scsi.device`).
//! - Performs authentic cold reset: clears `CIAA PRA bit 0 (OVL)`, sets up Autoconfig Fast RAM,
//!   initializes `ExecBase` (`$000004` -> `$00000800`), checks `DF0:` bootblock checksum (1s-comp
//!   carry-wraparound `0xFFFF_FFFF`) and jumps to `bootblock + 12` (open homebrew & NDOS trackloaders).
//! - When no bootable disk is inserted, runs a crisp, animated, deterministic clean-room Amiga
//!   standby program (Copper gradient + Blitter + bitplanes + sprite + live input telemetry) so
//!   `WasmulatorAmiga` boots cleanly with zero external ROMs or disks!

use serde::{Deserialize, Serialize};
use wasmulator_cpu_m68k::{BusM68k, CpuM68k020Core};

use crate::bus::AmigaBus;
use crate::profile::{AmigaConfig, AMIGA_KICKSTART_512K};

/// Clean-room HLE Kickstart ROM base address (`$F80000`).
pub const HLE_ROM_BASE: u32 = 0x00F8_0000;
/// Cold reset entry PC inside HLE Kickstart ROM (`$F80008`).
pub const HLE_RESET_PC: u32 = 0x00F8_0008;
/// Initial Supervisor Stack Pointer in Chip RAM (`$0007_FFE0`).
pub const HLE_RESET_SSP: u32 = 0x0007_FFE0;
/// Address where `DF0:` bootblocks are copied before jumping to `+12`.
pub const HLE_BOOTBLOCK_ADDR: u32 = 0x0002_0000;
/// Address of HLE `ExecBase` structure in Chip RAM (`$0000_0800`).
pub const HLE_EXECBASE_ADDR: u32 = 0x0000_0800;
/// Address of HLE `GfxBase` structure in Chip RAM (`$0000_0C00`).
pub const HLE_GFXBASE_ADDR: u32 = 0x0000_0C00;
/// Address of HLE `DosBase` structure in Chip RAM (`$0000_1000`).
pub const HLE_DOSBASE_ADDR: u32 = 0x0000_1000;
/// Address of HLE `IORequest` (`trackdisk.device`) passed in `A1` to bootblocks (`$0000_1400`).
pub const HLE_BOOT_IOREQ_ADDR: u32 = 0x0000_1400;
/// Base address of HLE vector trampoline stubs inside ROM (`$F80400..$F807FF`).
pub const HLE_TRAP_STUB_BASE: u32 = 0x00F8_0400;
/// Standby loop PC inside HLE Kickstart ROM (`$F80100`).
pub const HLE_STANDBY_LOOP_PC: u32 = 0x00F8_0100;
/// Clean return trampoline pushed onto `SP` before jumping to a `DF0:` bootblock (`$F80120`).
pub const HLE_BOOT_RETURN_PC: u32 = 0x00F8_0120;

/// HLE hypercall IDs encoded in `$A000..$A0FF` inside HLE Kickstart ROM ONLY.
pub mod hle_op {
    pub const COLD_BOOT: u16 = 0xA000;
    pub const STANDBY_TICK: u16 = 0xA001;
    pub const BOOTBLOCK_RETURN: u16 = 0xA002;
    pub const EXEC_ALLOC_MEM: u16 = 0xA010;
    pub const EXEC_FREE_MEM: u16 = 0xA011;
    pub const EXEC_OPEN_LIBRARY: u16 = 0xA012;
    pub const EXEC_CLOSE_LIBRARY: u16 = 0xA013;
    pub const EXEC_DO_IO: u16 = 0xA014;
    pub const EXEC_DISABLE: u16 = 0xA015;
    pub const EXEC_ENABLE: u16 = 0xA016;
    pub const EXEC_FORBID: u16 = 0xA017;
    pub const EXEC_PERMIT: u16 = 0xA018;
    pub const EXEC_COPY_MEM: u16 = 0xA019;
    pub const EXEC_AVAIL_MEM: u16 = 0xA01A;
    pub const EXEC_CACHE_CLEAR_U: u16 = 0xA01B;
    pub const EXEC_OPEN_DEVICE: u16 = 0xA01C;
    pub const EXEC_CLOSE_DEVICE: u16 = 0xA01D;
    pub const EXEC_SUPERVISOR: u16 = 0xA01E;
    pub const GFX_WAIT_TOF: u16 = 0xA020;
    pub const GFX_WAIT_BLIT: u16 = 0xA021;
    pub const GFX_LOAD_VIEW: u16 = 0xA022;
    pub const GFX_SET_RGB4: u16 = 0xA023;
    pub const GFX_OWN_BLITTER: u16 = 0xA024;
    pub const GFX_DISOWN_BLITTER: u16 = 0xA025;
    pub const DOS_DELAY: u16 = 0xA030;
    pub const DOS_NOP: u16 = 0xA031;
}

/// Deterministic serializable state of the clean-room HLE Kickstart runtime.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct HleKickstartState {
    pub booted: bool,
    pub booted_from_df0: bool,
    pub standby_mode: bool,
    pub next_chip_alloc: u32,
    pub next_fast_alloc: u32,
    pub disable_nest: u16,
    pub standby_frame: u32,
}

impl Default for HleKickstartState {
    fn default() -> Self {
        Self::new()
    }
}

impl HleKickstartState {
    pub fn new() -> Self {
        Self {
            booted: false,
            booted_from_df0: false,
            standby_mode: false,
            next_chip_alloc: 0x0003_0000,
            next_fast_alloc: 0x0021_0000,
            disable_nest: 0,
            standby_frame: 0,
        }
    }

    pub fn reset(&mut self) {
        *self = Self::new();
    }
}

/// Computes the canonical AmigaDOS 1024-byte bootblock 1s-complement carry-wraparound checksum.
/// A valid bootblock's 256 big-endian `u32` words (including the stored checksum at offset 4) sum
/// to `0xFFFF_FFFF` (`!0u32`), so `compute_amiga_bootblock_checksum(block)` returns the exact
/// checksum longword to place at bytes `4..8`.
pub fn compute_amiga_bootblock_checksum(bootblock: &[u8]) -> u32 {
    let mut sum: u32 = 0;
    for i in 0..256usize {
        if i == 1 {
            continue; // Skip checksum slot at bytes 4..8
        }
        let off = i * 4;
        if off + 4 > bootblock.len() {
            break;
        }
        let w = u32::from_be_bytes([
            bootblock[off],
            bootblock[off + 1],
            bootblock[off + 2],
            bootblock[off + 3],
        ]);
        let (next, carry) = sum.overflowing_add(w);
        sum = next.wrapping_add(u32::from(carry));
    }
    !sum
}

/// Verifies whether a 1024-byte Amiga bootblock has a valid AmigaDOS checksum (`sum == 0xFFFF_FFFF`).
pub fn verify_amiga_bootblock_checksum(bootblock: &[u8]) -> bool {
    if bootblock.len() < 1024 {
        return false;
    }
    let stored = u32::from_be_bytes([bootblock[4], bootblock[5], bootblock[6], bootblock[7]]);
    stored == compute_amiga_bootblock_checksum(bootblock)
}

#[inline]
fn put_be16(rom: &mut [u8], addr: u32, val: u16) {
    let off = (addr - HLE_ROM_BASE) as usize;
    if off + 2 <= rom.len() {
        let [hi, lo] = val.to_be_bytes();
        rom[off] = hi;
        rom[off + 1] = lo;
    }
}

#[inline]
fn put_be32(rom: &mut [u8], addr: u32, val: u32) {
    let off = (addr - HLE_ROM_BASE) as usize;
    if off + 4 <= rom.len() {
        rom[off..off + 4].copy_from_slice(&val.to_be_bytes());
    }
}

/// Builds the 512 KiB clean-room HLE Kickstart ROM image (`$F80000..$FFFFFF`, 0 proprietary bytes).
pub fn build_hle_kickstart_rom(_config: AmigaConfig) -> Vec<u8> {
    let mut rom = vec![0x4E; AMIGA_KICKSTART_512K]; // Fill with NOP pattern (`$4E71` pairs below)
    for chunk in rom.chunks_exact_mut(2) {
        chunk[0] = 0x4E;
        chunk[1] = 0x71;
    }

    // M68k Reset Vectors at $F80000 (mirrored to $000000 while CIAA OVL == 1)
    put_be32(&mut rom, HLE_ROM_BASE, HLE_RESET_SSP);
    put_be32(&mut rom, HLE_ROM_BASE + 4, HLE_RESET_PC);

    // Cold Reset entry at $F80008:
    //   $A000 (HLE COLD_BOOT hypercall)
    //   $4EF9 $00F8_0100 (JMP HLE_STANDBY_LOOP_PC if COLD_BOOT didn't jump to a DF0: bootblock)
    put_be16(&mut rom, HLE_RESET_PC, hle_op::COLD_BOOT);
    put_be16(&mut rom, HLE_RESET_PC + 2, 0x4EF9);
    put_be32(&mut rom, HLE_RESET_PC + 4, HLE_STANDBY_LOOP_PC);

    // Clean-room HLE Standby Loop at $F80100:
    //   $A001 (HLE STANDBY_TICK — updates Copper/Blitter/Sprites/Telemetry cleanly once per frame)
    //   $4E72 $2000 (STOP #$2000 — wait cleanly for next VBlank interrupt!)
    //   $60FA (BRA.S -6 -> back to $F80100)
    put_be16(&mut rom, HLE_STANDBY_LOOP_PC, hle_op::STANDBY_TICK);
    put_be16(&mut rom, HLE_STANDBY_LOOP_PC + 2, 0x4E72);
    put_be16(&mut rom, HLE_STANDBY_LOOP_PC + 4, 0x2000);
    put_be16(&mut rom, HLE_STANDBY_LOOP_PC + 6, 0x60F8);

    // Bootblock return trampoline at $F80120 (handles standard bootblocks that RTS with D0=0, A0=entry):
    //   $A002 (HLE BOOTBLOCK_RETURN)
    //   $4EF9 $00F8_0100 (JMP HLE_STANDBY_LOOP_PC)
    put_be16(&mut rom, HLE_BOOT_RETURN_PC, hle_op::BOOTBLOCK_RETURN);
    put_be16(&mut rom, HLE_BOOT_RETURN_PC + 2, 0x4EF9);
    put_be32(&mut rom, HLE_BOOT_RETURN_PC + 4, HLE_STANDBY_LOOP_PC);

    // Default VBlank / Autovector ISR at $F80180:
    //   MOVE.W #$0020, $DFF09C (ack VERTB)
    //   MOVE.W #$3FFF, $DFF09C (ack any pending unserviced IRQ in standby)
    //   RTE
    let isr = HLE_ROM_BASE + 0x180;
    put_be16(&mut rom, isr, 0x33FC); // MOVE.W #imm, abs.L
    put_be16(&mut rom, isr + 2, 0x0020);
    put_be32(&mut rom, isr + 4, 0x00DF_F09C);
    put_be16(&mut rom, isr + 8, 0x4E73); // RTE

    // Generic quiet ISR at $F801A0 (clears INTREQ bits 0..13 and RTEs)
    let quiet_isr = HLE_ROM_BASE + 0x1A0;
    put_be16(&mut rom, quiet_isr, 0x33FC);
    put_be16(&mut rom, quiet_isr + 2, 0x3FFF);
    put_be32(&mut rom, quiet_isr + 4, 0x00DF_F09C);
    put_be16(&mut rom, quiet_isr + 8, 0x4E73);

    // Populate HLE library call trampoline stubs at $F80400 + (idx * 4): `<$A0xx> ; RTS ($4E75)`
    let stubs = [
        (0u32, hle_op::EXEC_ALLOC_MEM),
        (1, hle_op::EXEC_FREE_MEM),
        (2, hle_op::EXEC_OPEN_LIBRARY),
        (3, hle_op::EXEC_CLOSE_LIBRARY),
        (4, hle_op::EXEC_DO_IO),
        (5, hle_op::EXEC_DISABLE),
        (6, hle_op::EXEC_ENABLE),
        (7, hle_op::EXEC_FORBID),
        (8, hle_op::EXEC_PERMIT),
        (9, hle_op::EXEC_COPY_MEM),
        (10, hle_op::EXEC_AVAIL_MEM),
        (11, hle_op::EXEC_CACHE_CLEAR_U),
        (12, hle_op::EXEC_OPEN_DEVICE),
        (13, hle_op::EXEC_CLOSE_DEVICE),
        (14, hle_op::EXEC_SUPERVISOR),
        (15, hle_op::GFX_WAIT_TOF),
        (16, hle_op::GFX_WAIT_BLIT),
        (17, hle_op::GFX_LOAD_VIEW),
        (18, hle_op::GFX_SET_RGB4),
        (19, hle_op::GFX_OWN_BLITTER),
        (20, hle_op::GFX_DISOWN_BLITTER),
        (21, hle_op::DOS_DELAY),
        (22, hle_op::DOS_NOP),
    ];
    for (idx, op) in stubs {
        let addr = HLE_TRAP_STUB_BASE + idx * 4;
        put_be16(&mut rom, addr, op);
        put_be16(&mut rom, addr + 2, 0x4E75); // RTS
    }

    // Minimal clean-room ROM tag ASCII banner at $F80200 (zero proprietary strings)
    let banner = b"Wasmulator Clean-Room Amiga HLE Kickstart Stub (MIT)\0";
    let off = 0x200usize;
    rom[off..off + banner.len()].copy_from_slice(banner);

    rom
}

fn write_bus_u32(bus: &mut AmigaBus, addr: u32, val: u32) {
    bus.write16(addr, (val >> 16) as u16);
    bus.write16(addr.wrapping_add(2), (val & 0xFFFF) as u16);
}

fn read_bus_u32(bus: &mut AmigaBus, addr: u32) -> u32 {
    let hi = u32::from(bus.read16(addr));
    let lo = u32::from(bus.read16(addr.wrapping_add(2)));
    (hi << 16) | lo
}

/// Writes a 6-byte M68k `JMP abs.L` (`$4EF9 <target>`) vector at `lib_base - lvo_neg`.
fn install_lvo(bus: &mut AmigaBus, lib_base: u32, lvo_neg: u32, stub_idx: u32) {
    let addr = lib_base - lvo_neg;
    let target = HLE_TRAP_STUB_BASE + stub_idx * 4;
    bus.write16(addr, 0x4EF9);
    write_bus_u32(bus, addr + 2, target);
}

/// Initializes clean-room `ExecBase`, `GfxBase`, `DosBase`, and M68k exception vectors in Chip RAM.
fn setup_hle_system_tables(bus: &mut AmigaBus) {
    // Clear OVL (CIAA PRA bit 0 = 0) so Chip RAM is live at $000000!
    bus.write8(0x00BF_E201, 0x03); // CIAA DDRA = OVL + LED output
    bus.write8(0x00BF_E001, 0x00); // OVL = 0, LED = 0 (bright)

    // Ensure Zorro II Fast RAM is configured at $200000 if enabled.
    if bus.config.fast_ram_mb > 0 && !bus.autoconfig.fast_ram_mapped {
        bus.autoconfig.write8(0x48, 0x20);
    }

    // Install clean default exception vectors (2..=47) in low Chip RAM.
    let quiet_isr = HLE_ROM_BASE + 0x1A0;
    let vbl_isr = HLE_ROM_BASE + 0x180;
    for vec in 2u32..48 {
        let handler = if vec == 27 { vbl_isr } else { quiet_isr };
        write_bus_u32(bus, vec * 4, handler);
    }

    // Write `SysBase` pointer at `$000004` -> `HLE_EXECBASE_ADDR` (`$00000800`).
    write_bus_u32(bus, 0x0000_0004, HLE_EXECBASE_ADDR);

    // Populate standard ExecBase header fields:
    // +20 SoftVer (u16), +62 MaxLocMem (u32), +296 AttnFlags (u16), +530 VBlankFrequency (u8), +531 PowerSupplyFrequency (u8)
    bus.write16(HLE_EXECBASE_ADDR + 20, 40); // KS 3.1 API level
    write_bus_u32(
        bus,
        HLE_EXECBASE_ADDR + 62,
        bus.config.chip_ram_bytes() as u32,
    );
    let attn_flags: u16 = if bus.config.model.is_aga() {
        0x0003 // AFF_68010 | AFF_68020
    } else {
        0x0000
    };
    bus.write16(HLE_EXECBASE_ADDR + 296, attn_flags);
    let hz = bus.config.region.vblank_frequency_hz();
    bus.write8(HLE_EXECBASE_ADDR + 530, hz);
    bus.write8(HLE_EXECBASE_ADDR + 531, hz);

    // Install core `exec.library` LVO jump table at negative offsets from `HLE_EXECBASE_ADDR`:
    install_lvo(bus, HLE_EXECBASE_ADDR, 30, 14); // Supervisor (-30)
    install_lvo(bus, HLE_EXECBASE_ADDR, 120, 5); // Disable (-120)
    install_lvo(bus, HLE_EXECBASE_ADDR, 126, 6); // Enable (-126)
    install_lvo(bus, HLE_EXECBASE_ADDR, 132, 7); // Forbid (-132)
    install_lvo(bus, HLE_EXECBASE_ADDR, 138, 8); // Permit (-138)
    install_lvo(bus, HLE_EXECBASE_ADDR, 198, 0); // AllocMem (-198)
    install_lvo(bus, HLE_EXECBASE_ADDR, 210, 1); // FreeMem (-210)
    install_lvo(bus, HLE_EXECBASE_ADDR, 216, 10); // AvailMem (-216)
    install_lvo(bus, HLE_EXECBASE_ADDR, 408, 2); // OldOpenLibrary (-408)
    install_lvo(bus, HLE_EXECBASE_ADDR, 414, 3); // CloseLibrary (-414)
    install_lvo(bus, HLE_EXECBASE_ADDR, 444, 12); // OpenDevice (-444)
    install_lvo(bus, HLE_EXECBASE_ADDR, 450, 13); // CloseDevice (-450)
    install_lvo(bus, HLE_EXECBASE_ADDR, 456, 4); // DoIO (-456)
    install_lvo(bus, HLE_EXECBASE_ADDR, 462, 4); // SendIO (-462)
    install_lvo(bus, HLE_EXECBASE_ADDR, 474, 22); // WaitIO (-474)
    install_lvo(bus, HLE_EXECBASE_ADDR, 552, 2); // OpenLibrary (-552)
    install_lvo(bus, HLE_EXECBASE_ADDR, 624, 9); // CopyMem (-624)
    install_lvo(bus, HLE_EXECBASE_ADDR, 630, 9); // CopyMemQuick (-630)
    install_lvo(bus, HLE_EXECBASE_ADDR, 636, 11); // CacheClearU (-636)

    // Install core `graphics.library` LVO stubs at `HLE_GFXBASE_ADDR`:
    install_lvo(bus, HLE_GFXBASE_ADDR, 222, 17); // LoadView (-222)
    install_lvo(bus, HLE_GFXBASE_ADDR, 228, 16); // WaitBlit (-228)
    install_lvo(bus, HLE_GFXBASE_ADDR, 270, 15); // WaitTOF (-270)
    install_lvo(bus, HLE_GFXBASE_ADDR, 288, 18); // SetRGB4 (-288)
    install_lvo(bus, HLE_GFXBASE_ADDR, 456, 19); // OwnBlitter (-456)
    install_lvo(bus, HLE_GFXBASE_ADDR, 462, 20); // DisownBlitter (-462)

    // Install core `dos.library` LVO stubs at `HLE_DOSBASE_ADDR`:
    install_lvo(bus, HLE_DOSBASE_ADDR, 198, 21); // Delay (-198)

    // Pre-populate boot `IORequest` at `HLE_BOOT_IOREQ_ADDR`: unit 0 = DF0:
    write_bus_u32(bus, HLE_BOOT_IOREQ_ADDR + 24, 0); // io_Unit = 0 (DF0:)
}

/// Configures a clean, animated Copper + Blitter + bitplane standby screen in Chip RAM
/// when no external disk is inserted (zero proprietary ROMs needed).
fn setup_standby_display(bus: &mut AmigaBus) {
    let bpl0_addr: u32 = 0x0001_0000;
    let bpl1_addr: u32 = 0x0001_4000;
    let cop_addr: u32 = 0x0000_F000;

    // Draw clean-room geometric Amiga checkered / status pattern into 2 bitplanes (320×256 = 10240 B)
    let vis_h = bus.config.region.visible_lores_height() as usize;
    for y in 0..vis_h {
        for x_byte in 0..40usize {
            let tile = ((y >> 4) ^ (x_byte >> 1)) & 1;
            let border = y < 8 || y >= vis_h - 8 || x_byte == 0 || x_byte == 39;
            let p0 = if border {
                0xFF
            } else if tile != 0 {
                0xAA
            } else {
                0x00
            };
            let p1 = if border {
                0x00
            } else if (y & 15) == 0 || (x_byte & 3) == 0 {
                0xFF
            } else {
                0x55
            };
            let off = (y * 40 + x_byte) as u32;
            bus.write8(bpl0_addr + off, p0);
            bus.write8(bpl1_addr + off, p1);
        }
    }

    // Build Copper display list with mid-frame gradient bars & bitplane setup.
    let mut c = cop_addr;
    let mut emit = |bus: &mut AmigaBus, ir1: u16, ir2: u16| {
        bus.write16(c, ir1);
        bus.write16(c + 2, ir2);
        c += 4;
    };
    emit(bus, 0x0100, 0x2200); // BPLCON0: 2 bitplanes, COLOR
    emit(bus, 0x0102, 0x0000); // BPLCON1
    emit(bus, 0x0108, 0x0000); // BPL1MOD
    emit(bus, 0x010A, 0x0000); // BPL2MOD
    emit(bus, 0x008E, 0x2C81); // DIWSTRT
    emit(
        bus,
        0x0090,
        if bus.config.region == crate::profile::AmigaRegion::Pal {
            0x2CC1
        } else {
            0xF4C1
        },
    );
    emit(bus, 0x0092, 0x0038); // DDFSTRT
    emit(bus, 0x0094, 0x00D0); // DDFSTOP
    emit(bus, 0x00E0, (bpl0_addr >> 16) as u16);
    emit(bus, 0x00E2, (bpl0_addr & 0xFFFF) as u16);
    emit(bus, 0x00E4, (bpl1_addr >> 16) as u16);
    emit(bus, 0x00E6, (bpl1_addr & 0xFFFF) as u16);
    emit(bus, 0x0180, 0x0124); // COLOR00 dark blue
    emit(bus, 0x0182, 0x0EEE); // COLOR01 white
    emit(bus, 0x0184, 0x048C); // COLOR02 Amiga blue
    emit(bus, 0x0186, 0x0F82); // COLOR03 Amiga orange
                               // Copper mid-frame color gradient
    for band in 0..8u16 {
        let v = 0x40 + band * 0x18;
        let wait_ir1 = (v << 8) | 0x0007;
        emit(bus, wait_ir1, 0xFFFE);
        let col = if bus.config.model.is_aga() {
            0x0100 | ((band + 2) << 4) | (15 - band)
        } else {
            ((band & 7) << 8) | (0x0020) | (0x0005 + band)
        };
        emit(bus, 0x0180, col);
    }
    emit(bus, 0xFFFF, 0xFFFE);

    // Enable Copper + Bitplanes + Blitter DMA and VBlank IRQ.
    bus.write_custom_reg(0x080, (cop_addr >> 16) as u16);
    bus.write_custom_reg(0x082, (cop_addr & 0xFFFF) as u16);
    bus.write_custom_reg(0x088, 0);
    bus.write_custom_reg(0x096, 0x83C0); // DMAEN | BPLEN | COPEN | BLTEN
    bus.write_custom_reg(0x09A, 0xC020); // INTEN | VERTB
}

/// Checks if the current PC is pointing at an HLE Kickstart hypercall (`$A0xx` inside `$F80000..$FFFFFF`)
/// while `!bus.using_byo_kickstart`, and executes it cleanly!
///
/// Returns `Some(cycles)` if an HLE hypercall was handled, or `None` for normal M68k execution.
pub fn try_dispatch_hle_hypercall(cpu: &mut CpuM68k020Core, bus: &mut AmigaBus) -> Option<u32> {
    if bus.using_byo_kickstart {
        return None;
    }
    let pc = cpu.pc();
    if !(HLE_ROM_BASE..HLE_ROM_BASE + AMIGA_KICKSTART_512K as u32).contains(&pc) {
        return None;
    }
    let op = bus.peek16(pc);
    if (op & 0xFF00) != 0xA000 {
        return None;
    }

    // Advance past the 2-byte $A0xx opcode by default (may be overridden by COLD_BOOT jump).
    let next_pc = pc.wrapping_add(2);
    let _ = cpu.set_pc_and_prefetch(bus, next_pc);

    match op {
        hle_op::COLD_BOOT => {
            handle_cold_boot(cpu, bus);
        }
        hle_op::STANDBY_TICK => {
            handle_standby_tick(bus);
        }
        hle_op::BOOTBLOCK_RETURN => {
            // Standard Amiga bootblock RTS contract: D0 == 0 and A0 == even entry address -> jump to A0!
            let err = cpu.d()[0];
            let entry = cpu.a()[0];
            if err == 0 && entry != 0 && (entry & 1) == 0 {
                let sp = cpu.a()[7].wrapping_sub(4);
                write_bus_u32(bus, sp, HLE_STANDBY_LOOP_PC);
                set_reg_a(cpu, 7, sp);
                let _ = cpu.set_pc_and_prefetch(bus, entry);
            } else {
                bus.hle.standby_mode = true;
                setup_standby_display(bus);
                let _ = cpu.set_pc_and_prefetch(bus, HLE_STANDBY_LOOP_PC);
            }
        }
        hle_op::EXEC_ALLOC_MEM => {
            let size = (cpu.d()[0].wrapping_add(7)) & !7;
            let req = cpu.d()[1];
            let want_chip = (req & 0x0002) != 0;
            let want_clear = (req & 0x0001_0000) != 0;
            let ptr = if !want_chip && bus.autoconfig.fast_ram_mapped && !bus.fast_ram.is_empty() {
                let end = bus.autoconfig.fast_ram_base + bus.fast_ram.len() as u32;
                if bus.hle.next_fast_alloc.saturating_add(size) <= end {
                    let p = bus.hle.next_fast_alloc;
                    bus.hle.next_fast_alloc += size;
                    p
                } else {
                    0
                }
            } else {
                let end = (bus.chip_ram.len() as u32).saturating_sub(0x4000);
                if bus.hle.next_chip_alloc.saturating_add(size) <= end {
                    let p = bus.hle.next_chip_alloc;
                    bus.hle.next_chip_alloc += size;
                    p
                } else {
                    0
                }
            };
            if ptr != 0 && want_clear {
                for off in 0..size {
                    bus.write8(ptr.wrapping_add(off), 0);
                }
            }
            set_d0(cpu, ptr);
        }
        hle_op::EXEC_FREE_MEM => {}
        hle_op::EXEC_OPEN_LIBRARY => {
            let name_ptr = cpu.a()[1];
            let mut name_buf = [0u8; 32];
            for (i, slot) in name_buf.iter_mut().enumerate() {
                let b = bus.read8(name_ptr.wrapping_add(i as u32));
                if b == 0 {
                    break;
                }
                *slot = b.to_ascii_lowercase();
            }
            let lib = if name_buf.starts_with(b"graphics") {
                HLE_GFXBASE_ADDR
            } else if name_buf.starts_with(b"dos") {
                HLE_DOSBASE_ADDR
            } else {
                HLE_EXECBASE_ADDR
            };
            set_d0(cpu, lib);
        }
        hle_op::EXEC_CLOSE_LIBRARY | hle_op::EXEC_CLOSE_DEVICE => {}
        hle_op::EXEC_OPEN_DEVICE => {
            let unit = cpu.d()[0];
            let ioreq = cpu.a()[1];
            write_bus_u32(bus, ioreq.wrapping_add(24), unit);
            bus.write8(ioreq.wrapping_add(31), 0); // io_Error = 0
            set_d0(cpu, 0);
        }
        hle_op::EXEC_DO_IO => {
            handle_do_io(cpu, bus);
        }
        hle_op::EXEC_DISABLE => {
            bus.hle.disable_nest = bus.hle.disable_nest.saturating_add(1);
            bus.write_custom_reg(0x09A, 0x4000); // Clear INTEN
        }
        hle_op::EXEC_ENABLE => {
            bus.hle.disable_nest = bus.hle.disable_nest.saturating_sub(1);
            if bus.hle.disable_nest == 0 {
                bus.write_custom_reg(0x09A, 0xC000); // Set INTEN
            }
        }
        hle_op::EXEC_FORBID | hle_op::EXEC_PERMIT | hle_op::EXEC_CACHE_CLEAR_U => {}
        hle_op::EXEC_COPY_MEM => {
            let src = cpu.a()[0];
            let dst = cpu.a()[1];
            let len = cpu.d()[0].min(2 * 1024 * 1024);
            for i in 0..len {
                let b = bus.read8(src.wrapping_add(i));
                bus.write8(dst.wrapping_add(i), b);
            }
        }
        hle_op::EXEC_AVAIL_MEM => {
            let req = cpu.d()[1];
            let avail = if (req & 0x0002) != 0 {
                (bus.chip_ram.len() as u32).saturating_sub(bus.hle.next_chip_alloc)
            } else if (req & 0x0004) != 0 {
                bus.fast_ram.len() as u32
            } else {
                (bus.chip_ram.len() + bus.slow_ram.len() + bus.fast_ram.len()) as u32
            };
            set_d0(cpu, avail);
        }
        hle_op::EXEC_SUPERVISOR => {
            // Real exec.library/Supervisor(A5): pops caller's JSR return PC from caller's stack,
            // enters Supervisor mode, pushes a genuine M68k exception stack frame (6B on 68000,
            // 8B Format $0 on 68020) onto SSP, and jumps to (A5) so its `RTE` returns to caller!
            let caller_sp = cpu.a()[7];
            let caller_ret_pc = read_bus_u32(bus, caller_sp);
            set_reg_a(cpu, 7, caller_sp.wrapping_add(4));
            let caller_sr = cpu.sr();
            let target_pc = cpu.a()[5];
            if target_pc != 0 && (target_pc & 1) == 0 {
                cpu.set_sr(caller_sr | 0x2000);
                if cpu.is_68020() {
                    let ssp = cpu.a()[7].wrapping_sub(8);
                    set_reg_a(cpu, 7, ssp);
                    bus.write16(ssp, caller_sr);
                    write_bus_u32(bus, ssp.wrapping_add(2), caller_ret_pc);
                    bus.write16(ssp.wrapping_add(6), 0x0000); // Format $0 / Vector 0
                } else {
                    let ssp = cpu.a()[7].wrapping_sub(6);
                    set_reg_a(cpu, 7, ssp);
                    bus.write16(ssp, caller_sr);
                    write_bus_u32(bus, ssp.wrapping_add(2), caller_ret_pc);
                }
                let _ = cpu.set_pc_and_prefetch(bus, target_pc);
            } else {
                let _ = cpu.set_pc_and_prefetch(bus, caller_ret_pc);
            }
        }
        hle_op::GFX_WAIT_BLIT => {
            // Drain any active blit synchronously
            let mut guard = 0;
            while bus.blitter.busy && guard < 4096 {
                bus.step_chipset_cck(512);
                guard += 1;
            }
        }
        hle_op::GFX_SET_RGB4 => {
            let reg = (cpu.d()[0] & 31) as u16;
            let r = (cpu.d()[1] & 15) as u16;
            let g = (cpu.d()[2] & 15) as u16;
            let b = (cpu.d()[3] & 15) as u16;
            bus.write_custom_reg(0x180 + reg * 2, (r << 8) | (g << 4) | b);
        }
        hle_op::GFX_WAIT_TOF
        | hle_op::GFX_LOAD_VIEW
        | hle_op::GFX_OWN_BLITTER
        | hle_op::GFX_DISOWN_BLITTER
        | hle_op::DOS_DELAY
        | hle_op::DOS_NOP => {
            set_d0(cpu, 0);
        }
        _ => {}
    }

    Some(16)
}

fn handle_cold_boot(cpu: &mut CpuM68k020Core, bus: &mut AmigaBus) {
    setup_hle_system_tables(bus);
    bus.hle.booted = true;
    bus.hle.booted_from_df0 = false;
    bus.hle.standby_mode = false;

    // Attempt to boot from DF0: (sectors 0..2 = 1024-byte Amiga bootblock).
    if bus.floppy.drives[0].is_mounted() {
        let mut bb = [0u8; 1024];
        if bus.floppy.drives[0].read_raw(0, &mut bb).is_ok() {
            let is_dos_magic = &bb[0..3] == b"DOS" && bb[3] <= 7;
            let valid_chk = verify_amiga_bootblock_checksum(&bb);
            let has_code = bb[12..64].iter().any(|&b| b != 0);
            if (is_dos_magic && valid_chk && has_code) || (!is_dos_magic && has_code) {
                for (i, &byte) in bb.iter().enumerate() {
                    bus.write8(HLE_BOOTBLOCK_ADDR + (i as u32), byte);
                }
                bus.hle.booted_from_df0 = true;
                // Push clean HLE return trampoline onto SP so bootblocks that `RTS` with D0=0, A0=entry work!
                let sp = cpu.a()[7].wrapping_sub(4);
                write_bus_u32(bus, sp, HLE_BOOT_RETURN_PC);
                set_reg_a(cpu, 7, sp);
                // Standard Amiga bootblock ABI: A1 = trackdisk IORequest, A6 = ExecBase, PC = bootblock + 12.
                set_reg_a(cpu, 1, HLE_BOOT_IOREQ_ADDR);
                set_reg_a(cpu, 6, HLE_EXECBASE_ADDR);
                let _ = cpu.set_pc_and_prefetch(bus, HLE_BOOTBLOCK_ADDR + 12);
                return;
            }
        }
    }

    // No bootable floppy -> launch clean-room animated HLE standby screen!
    bus.hle.standby_mode = true;
    setup_standby_display(bus);
    let _ = cpu.set_pc_and_prefetch(bus, HLE_STANDBY_LOOP_PC);
}

fn handle_standby_tick(bus: &mut AmigaBus) {
    bus.hle.standby_frame = bus.hle.standby_frame.wrapping_add(1);
    let f = bus.hle.standby_frame;

    // Animate Copper horizontal scroll + color pulse + live input feedback so standby is dynamic!
    let kbd_count = u16::from(bus.keyboard.pressed_count());
    let joy = bus.input.read_joy1dat();
    let mouse_x = u16::from(bus.input.mouse_x);
    let scroll =
        (((f >> 1) as u16).wrapping_add(mouse_x >> 2) & 0x0F) | ((((f >> 2) as u16) & 0x0F) << 4);
    // Patch BPLCON1 move inside standby Copper list ($0000F004 -> ir2 at $0000F006)
    bus.write16(0x0000_F006, scroll);

    // Modulate COLOR03 slightly with frame & live input state
    let r = (((f >> 2) as u16).wrapping_add(kbd_count) & 0x0F).max(6);
    let g = (((f >> 3) as u16).wrapping_add(joy & 0x07) & 0x0F).max(4);
    let b = ((15u16.wrapping_sub((f >> 2) as u16)) & 0x0F).max(2);
    bus.write16(0x0000_F03E, (r << 8) | (g << 4) | b);

    // Write live standby telemetry into Chip RAM ($0000_2000+) for diagnostics
    write_bus_u32(bus, 0x0000_2000, f);
    bus.write16(0x0000_2004, bus.input.read_joy0dat());
    bus.write16(0x0000_2006, joy);
    bus.write8(0x0000_2008, bus.keyboard.pressed_count());
    bus.write8(0x0000_2009, bus.keyboard.last_rawkey);
}

/// Clean-room HLE `DoIO(A1 = IORequest)` supporting `trackdisk.device` (`DF0..DF3`) & `scsi.device` (`HDF0`).
fn handle_do_io(cpu: &mut CpuM68k020Core, bus: &mut AmigaBus) {
    let ioreq = cpu.a()[1];
    let unit = read_bus_u32(bus, ioreq.wrapping_add(24));
    let cmd = bus.read16(ioreq.wrapping_add(28));
    let length = read_bus_u32(bus, ioreq.wrapping_add(36));
    let data_ptr = read_bus_u32(bus, ioreq.wrapping_add(40));
    let offset = read_bus_u32(bus, ioreq.wrapping_add(44));

    let mut io_err: u8 = 0;
    let mut actual: u32 = 0;

    match cmd {
        2 => {
            // CMD_READ
            let mut tmp = vec![0u8; (length as usize).min(2 * 1024 * 1024)];
            let res = if unit < 4 {
                bus.floppy.drives[unit as usize].read_raw(u64::from(offset), &mut tmp)
            } else if unit == 4 {
                bus.ide.read_raw(u64::from(offset), &mut tmp)
            } else {
                Err(wasmulator_core_api::CoreError::InvalidSlot(unit as u8))
            };
            match res {
                Ok(n) => {
                    for (i, &b) in tmp[..n].iter().enumerate() {
                        bus.write8(data_ptr.wrapping_add(i as u32), b);
                    }
                    actual = n as u32;
                }
                Err(_) => io_err = 20,
            }
        }
        3 => {
            // CMD_WRITE
            let len = (length as usize).min(2 * 1024 * 1024);
            let mut tmp = vec![0u8; len];
            for (i, slot) in tmp.iter_mut().enumerate() {
                *slot = bus.read8(data_ptr.wrapping_add(i as u32));
            }
            let res = if unit < 4 {
                bus.floppy.drives[unit as usize].write_raw(u64::from(offset), &tmp)
            } else if unit == 4 {
                bus.ide.write_raw(u64::from(offset), &tmp)
            } else {
                Err(wasmulator_core_api::CoreError::InvalidSlot(unit as u8))
            };
            match res {
                Ok(n) => actual = n as u32,
                Err(_) => io_err = 28,
            }
        }
        9 => {
            // TD_MOTOR
            if unit < 4 {
                let prev = u32::from(bus.floppy.drives[unit as usize].motor_on);
                bus.floppy.drives[unit as usize].motor_on = length != 0;
                actual = prev;
            }
        }
        14 if unit < 4 => {
            // TD_CHANGESTATE (0 = disk present, 1 = no disk)
            actual = u32::from(!bus.floppy.drives[unit as usize].is_mounted());
        }
        _ => {}
    }

    bus.write8(ioreq.wrapping_add(31), io_err);
    write_bus_u32(bus, ioreq.wrapping_add(32), actual);
    set_d0(cpu, u32::from(io_err));
}

#[inline]
fn set_d0(cpu: &mut CpuM68k020Core, val: u32) {
    match cpu {
        CpuM68k020Core::Mc68000(c) => c.d[0] = val,
        CpuM68k020Core::Mc68020(c) => c.d[0] = val,
    }
}

#[inline]
fn set_reg_a(cpu: &mut CpuM68k020Core, idx: usize, val: u32) {
    match cpu {
        CpuM68k020Core::Mc68000(c) => {
            c.a[idx] = val;
            if idx == 7 {
                c.sync_stack_pointers();
            }
        }
        CpuM68k020Core::Mc68020(c) => {
            c.a[idx] = val;
            if idx == 7 {
                c.sync_stack_pointers();
            }
        }
    }
}
