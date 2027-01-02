// SPDX-License-Identifier: MIT
//! Clean-room Sega Mega-CD / Sega CD HLE CD Boot Stub & Optional BYO BIOS Manager:
//! - Zero proprietary BIOS/ROM bytes!
//! - Optional local BYO BIOS slots (`"mcd-bios-jp"`, `"mcd-bios-us"`, `"mcd-bios-eu"`,
//!   `128 KiB` each), auto-selected from the active hardware region (`NtscJ` / `NtscU` / `Pal`).
//! - Clean-Room HLE CD Boot Stub default:
//!   - Parses standard Mega-CD disc sector 0 (`"SEGADISCSYSTEM  "`, IP/SP disc offsets & sizes,
//!     region code at `0x1F0..=0x1FF`).
//!   - Loads Main 68k **IP (Initial Program)** into Main WRAM `$FF0000` and Sub 68k **SP (System
//!     Program)** into Sub PRG-RAM `$006000`.
//!   - Synthesizes a clean-room `128 KiB` Main Boot ROM (`$000000..=$01FFFF`) with RAM-forwarded
//!     `HINT`/`VINT` vectors and Sub 68k BIOS resident jump table (`$005F0A` `_WAITVSYNC`,
//!     `$005F10` `_SETJMPTBL`, `$005F16` `_BURAM`, `$005F22` `_CDBIOS`, `$005F28` `_CDBOOT`).

use wasmulator_cdrom_drive::{u8_to_bcd, CdImage, Msf, TrackMode, USER_DATA_SIZE};
use wasmulator_core_api::CoreError;
use wasmulator_cpu_m68k::CpuM68k;
use wasmulator_md::MdEffectiveRegion;

use crate::bram::{
    bram_delete_file, bram_find_file, bram_list_files, bram_read_file, bram_stats, bram_write_file,
    format_bram, is_bram_formatted, BRAM_BLOCK_SIZE, BRAM_FILENAME_LEN,
};
use crate::bus::McdExpansion;
use crate::cdd::cdd_status;
use crate::profile::{firmware_ids, MCD_BIOS_BYTES, MCD_PRG_RAM_BYTES};

/// Clean-room HLE Sub-CPU MMIO trap register (`$FF80FE`, active ONLY when running in HLE mode).
pub const MCD_HLE_TRAP_ADDR: u32 = 0x00FF_80FE;

/// Sub-CPU PRG-RAM address where the disc's SP (System Program) is loaded (`$006000`).
pub const MCD_SP_LOAD_ADDR: u32 = 0x0000_6000;

/// Main 68k WRAM address where the disc's IP (Initial Program) is loaded (`$FF0000`).
pub const MCD_IP_LOAD_ADDR: u32 = 0x00FF_0000;

/// Main 68k RAM `HINT` jump vector (`$FFFD00`, low word overrideable by `$A12006`).
pub const MCD_MAIN_RAM_HINT_VEC: u32 = 0x00FF_FD00;
/// Main 68k RAM `VINT` jump vector (`$FFFD06`).
pub const MCD_MAIN_RAM_VINT_VEC: u32 = 0x00FF_FD06;

/// Documented Mega-CD Sub-CPU BIOS Jump Table addresses.
pub mod sub_bios_entry {
    pub const WAITVSYNC: u32 = 0x0000_5F0A;
    pub const SETJMPTBL: u32 = 0x0000_5F10;
    pub const BURAM: u32 = 0x0000_5F16;
    pub const CDBIOS: u32 = 0x0000_5F22;
    pub const CDBOOT: u32 = 0x0000_5F28;
    pub const IRQ1_VEC: u32 = 0x0000_5F80;
    pub const IRQ2_VEC: u32 = 0x0000_5F86;
    pub const IRQ3_VEC: u32 = 0x0000_5F8C;
    pub const IRQ4_VEC: u32 = 0x0000_5F92;
    pub const IRQ5_VEC: u32 = 0x0000_5F98;
    pub const IRQ6_VEC: u32 = 0x0000_5F9E;
}

/// Internal HLE trap IDs written to `$FF80FE` by clean-room Sub BIOS jump-table stubs.
pub mod hle_trap {
    pub const WAITVSYNC: u16 = 0x0001;
    pub const SETJMPTBL: u16 = 0x0002;
    pub const BURAM: u16 = 0x0003;
    pub const CDBIOS: u16 = 0x0004;
    pub const CDBOOT: u16 = 0x0005;
}

/// Documented `_CDBIOS` function codes (`D0.W` when calling `JSR $5F22`).
pub mod cdbios_fn {
    pub const DRVINIT: u16 = 0x0002;
    pub const MSCSTOP: u16 = 0x0010;
    pub const MSCPLAY: u16 = 0x0011;
    pub const MSCPLAY1: u16 = 0x0012;
    pub const MSCPLAYR: u16 = 0x0013;
    pub const MSCPLAYT: u16 = 0x0014;
    pub const MSCSEEK: u16 = 0x0015;
    pub const MSCSEEKT: u16 = 0x0016;
    pub const ROMREAD: u16 = 0x0017;
    pub const ROMSEEK: u16 = 0x0018;
    pub const MSCSEEK1: u16 = 0x0019;
    pub const ROMREADN: u16 = 0x0020;
    pub const ROMREADE: u16 = 0x0021;
    pub const CDBCHK: u16 = 0x0080;
    pub const CDBSTAT: u16 = 0x0081;
    pub const CDBTOCWRITE: u16 = 0x0082;
    pub const CDBTOCREAD: u16 = 0x0083;
    pub const CDBPAUSE: u16 = 0x0084;
    pub const FDRSET: u16 = 0x0085;
    pub const FDRCHG: u16 = 0x0086;
    pub const CDCSTART: u16 = 0x0087;
    pub const CDCSTOP: u16 = 0x0089;
    pub const CDCSTAT: u16 = 0x008A;
    pub const CDCREAD: u16 = 0x008B;
    pub const CDCTRN: u16 = 0x008C;
    pub const CDCACK: u16 = 0x008D;
}

/// Documented `_BURAM` function codes (`D0.W` when calling `JSR $5F16`).
pub mod buram_fn {
    pub const BRMINIT: u16 = 0x0000;
    pub const BRMSTAT: u16 = 0x0001;
    pub const BRMSERCH: u16 = 0x0002;
    pub const BRMREAD: u16 = 0x0003;
    pub const BRMWRITE: u16 = 0x0004;
    pub const BRMDEL: u16 = 0x0005;
    pub const BRMFORMAT: u16 = 0x0006;
    pub const BRMDIR: u16 = 0x0007;
    pub const BRMVERIFY: u16 = 0x0008;
}

/// Parsed clean-room Mega-CD disc boot header from LBA `0` (`0x000..=0x1FF`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct McdDiscHeader {
    pub disc_type: String,
    pub volume_name: String,
    pub ip_disc_offset: u32,
    pub ip_size: u32,
    pub ip_entry_offset: u32,
    pub sp_disc_offset: u32,
    pub sp_size: u32,
    pub sp_entry_offset: u32,
    pub title: String,
    pub detected_region: Option<MdEffectiveRegion>,
}

impl McdDiscHeader {
    /// Parses a standard Sega Mega-CD disc header (`>= 512` bytes from LBA `0`).
    pub fn parse(sec0: &[u8]) -> Option<Self> {
        if sec0.len() < 0x200 {
            return None;
        }
        let disc_type = ascii_trim(&sec0[0x00..0x10]);
        if !(disc_type.starts_with("SEGADISCSYSTEM")
            || disc_type.starts_with("SEGABOOTDISC")
            || disc_type.starts_with("SEGADATADISC"))
        {
            return None;
        }
        let volume_name = ascii_trim(&sec0[0x10..0x20]);
        let ip_disc_offset = u32::from_be_bytes([sec0[0x30], sec0[0x31], sec0[0x32], sec0[0x33]]);
        let ip_size = u32::from_be_bytes([sec0[0x34], sec0[0x35], sec0[0x36], sec0[0x37]]);
        let ip_entry_offset = u32::from_be_bytes([sec0[0x38], sec0[0x39], sec0[0x3A], sec0[0x3B]]);
        let sp_disc_offset = u32::from_be_bytes([sec0[0x40], sec0[0x41], sec0[0x42], sec0[0x43]]);
        let sp_size = u32::from_be_bytes([sec0[0x44], sec0[0x45], sec0[0x46], sec0[0x47]]);
        let sp_entry_offset = u32::from_be_bytes([sec0[0x48], sec0[0x49], sec0[0x4A], sec0[0x4B]]);
        let title = ascii_trim(&sec0[0x120..0x150]);
        let region_str = ascii_trim(&sec0[0x1F0..0x200]);

        let detected_region = detect_mcd_region(&region_str);
        Some(Self {
            disc_type,
            volume_name,
            ip_disc_offset,
            ip_size,
            ip_entry_offset,
            sp_disc_offset,
            sp_size,
            sp_entry_offset,
            title,
            detected_region,
        })
    }
}

fn detect_mcd_region(region_str: &str) -> Option<MdEffectiveRegion> {
    let upper = region_str.to_ascii_uppercase();
    if upper.is_empty() {
        return None;
    }
    let has_u = upper.contains('U') || upper.contains('4');
    let has_j = upper.contains('J') || upper.contains('1');
    let has_e = upper.contains('E') || upper.contains('8');
    if has_u {
        Some(MdEffectiveRegion::NtscU)
    } else if has_j {
        Some(MdEffectiveRegion::NtscJ)
    } else if has_e {
        Some(MdEffectiveRegion::Pal)
    } else {
        None
    }
}

fn ascii_trim(bytes: &[u8]) -> String {
    let mut s = String::new();
    for &b in bytes {
        if b == 0 {
            break;
        }
        if (0x20..=0x7E).contains(&b) {
            s.push(b as char);
        }
    }
    s.trim().to_string()
}

/// Optional local BYO Mega-CD BIOS ROM collection (`mcd-bios-jp`, `mcd-bios-us`, `mcd-bios-eu`).
#[derive(Clone, Default)]
pub struct McdBiosSet {
    pub jp: Option<Vec<u8>>,
    pub us: Option<Vec<u8>>,
    pub eu: Option<Vec<u8>>,
}

impl McdBiosSet {
    pub fn new() -> Self {
        Self::default()
    }

    /// Mounts an optional BYO `128 KiB` BIOS ROM into `"mcd-bios-jp"`, `"mcd-bios-us"`, or
    /// `"mcd-bios-eu"`.
    pub fn mount(&mut self, slot_id: &str, data: Vec<u8>) -> Result<(), CoreError> {
        if data.is_empty() || data.len() > MCD_BIOS_BYTES {
            return Err(CoreError::InvalidMedia(format!(
                "Mega-CD BIOS '{slot_id}' must be 1..={} bytes (got {})",
                MCD_BIOS_BYTES,
                data.len()
            )));
        }
        let mut padded = vec![0u8; MCD_BIOS_BYTES];
        padded[..data.len()].copy_from_slice(&data);

        if slot_id.eq_ignore_ascii_case(firmware_ids::BIOS_JP) {
            self.jp = Some(padded);
        } else if slot_id.eq_ignore_ascii_case(firmware_ids::BIOS_US) {
            self.us = Some(padded);
        } else if slot_id.eq_ignore_ascii_case(firmware_ids::BIOS_EU) {
            self.eu = Some(padded);
        } else {
            return Err(CoreError::InvalidState(format!(
                "unknown Mega-CD firmware slot '{slot_id}' (expected '{}', '{}', or '{}')",
                firmware_ids::BIOS_JP,
                firmware_ids::BIOS_US,
                firmware_ids::BIOS_EU,
            )));
        }
        Ok(())
    }

    /// Clears a mounted BYO BIOS slot so that region reverts to Clean-Room HLE CD Boot Stub.
    pub fn clear(&mut self, slot_id: &str) -> Result<(), CoreError> {
        if slot_id.eq_ignore_ascii_case(firmware_ids::BIOS_JP) {
            self.jp = None;
        } else if slot_id.eq_ignore_ascii_case(firmware_ids::BIOS_US) {
            self.us = None;
        } else if slot_id.eq_ignore_ascii_case(firmware_ids::BIOS_EU) {
            self.eu = None;
        } else {
            return Err(CoreError::InvalidState(format!(
                "unknown Mega-CD firmware slot '{slot_id}'"
            )));
        }
        Ok(())
    }

    /// Auto-selects the matching BYO BIOS for `region` (exact region match first; returns `None`
    /// to activate the Clean-Room HLE CD Boot Stub when not mounted).
    pub fn select_for_region(&self, region: MdEffectiveRegion) -> Option<&[u8]> {
        match region {
            MdEffectiveRegion::NtscJ => self.jp.as_deref(),
            MdEffectiveRegion::NtscU => self.us.as_deref(),
            MdEffectiveRegion::Pal => self.eu.as_deref(),
        }
    }

    /// Returns `true` if any regional BYO BIOS is mounted.
    pub fn has_any(&self) -> bool {
        self.jp.is_some() || self.us.is_some() || self.eu.is_some()
    }
}

/// Builds the 100% clean-room `128 KiB` HLE Main 68000 Boot ROM mapped at `$000000..=$01FFFF`.
///
/// - Initial SSP `$00FF_FE00`, Initial PC `$0000_0200`.
/// - Level 4 `HINT` vector `$000070` defaults to `$00FF_FD00` (with `$000072..=$000073` live-patched
///   by Gate Array `$A12006` `hint_vector`).
/// - Level 6 `VINT` vector `$000078` points to `$00FF_FD06` (standard Mega-CD RAM VINT vector).
/// - At `$000200`: installs default `RTE` stubs at `$FFFD00` and `$FFFD06`, then jumps to
///   `ip_entry_pc` (typically `$00FF_0000` where HLE loaded the disc's IP).
pub fn build_hle_main_boot_rom(ip_entry_pc: u32) -> Box<[u8; MCD_BIOS_BYTES]> {
    let mut rom = Box::new([0u8; MCD_BIOS_BYTES]);

    let put_u16 = |buf: &mut [u8], off: usize, v: u16| {
        buf[off..off + 2].copy_from_slice(&v.to_be_bytes());
    };
    let put_u32 = |buf: &mut [u8], off: usize, v: u32| {
        buf[off..off + 4].copy_from_slice(&v.to_be_bytes());
    };

    // Exception vectors (`0x000..=0x0FF`)
    put_u32(rom.as_mut_slice(), 0x00, 0x00FF_FE00); // Initial SSP
    put_u32(rom.as_mut_slice(), 0x04, 0x0000_0200); // Initial PC
    for vec_idx in 2..64usize {
        put_u32(rom.as_mut_slice(), vec_idx * 4, 0x0000_01FC);
    }
    put_u32(rom.as_mut_slice(), 0x70, MCD_MAIN_RAM_HINT_VEC); // Level 4 HINT
    put_u32(rom.as_mut_slice(), 0x78, MCD_MAIN_RAM_VINT_VEC); // Level 6 VINT

    // Standard header area (`0x100..=0x1FF`) identifying clean-room HLE BIOS
    rom[0x100..0x110].copy_from_slice(b"SEGA MEGA DRIVE ");
    rom[0x120..0x140].copy_from_slice(b"WASMULATOR CLEAN-ROOM MCD HLE   ");

    // Default RTE stub at `$0001FC`
    put_u16(rom.as_mut_slice(), 0x01FC, 0x4E73); // RTE
    put_u16(rom.as_mut_slice(), 0x01FE, 0x4E71); // NOP

    // HLE Main Boot Routine at `$000200`:
    //   MOVE.W #$4E73, ($00FFFD00).L   ; Default HINT handler = RTE
    //   MOVE.W #$4E73, ($00FFFD06).L   ; Default VINT handler = RTE
    //   JMP (ip_entry_pc).L            ; Enter disc IP!
    let mut pc = 0x0200usize;
    let slice = rom.as_mut_slice();

    put_u16(slice, pc, 0x33FC); // MOVE.W #imm, abs.L
    pc += 2;
    put_u16(slice, pc, 0x4E73); // RTE
    pc += 2;
    put_u32(slice, pc, MCD_MAIN_RAM_HINT_VEC);
    pc += 4;

    put_u16(slice, pc, 0x33FC);
    pc += 2;
    put_u16(slice, pc, 0x4E73); // RTE
    pc += 2;
    put_u32(slice, pc, MCD_MAIN_RAM_VINT_VEC);
    pc += 4;

    if ip_entry_pc != 0 {
        put_u16(slice, pc, 0x4EF9); // JMP abs.L
        pc += 2;
        put_u32(slice, pc, ip_entry_pc);
    } else {
        // Safe idle loop when no disc IP is loaded yet
        put_u16(slice, pc, 0x4E72); // STOP #$2000
        pc += 2;
        put_u16(slice, pc, 0x2000);
        pc += 2;
        put_u16(slice, pc, 0x60FA); // BRA.S -6
    }

    rom
}

/// Installs the clean-room Sub-CPU BIOS resident area (`$000000..=$005FFF`) into `prg_ram`,
/// including exception vectors, documented jump table (`_WAITVSYNC`, `_SETJMPTBL`, `_BURAM`,
/// `_CDBIOS`, `_CDBOOT`), and Sub boot trampoline entering `sp_entry_pc`.
pub fn install_hle_sub_bios(prg_ram: &mut [u8; MCD_PRG_RAM_BYTES], sp_entry_pc: u32) {
    install_hle_sub_bios_module(prg_ram, 0, sp_entry_pc, 0);
}

/// Installs the clean-room Sub-CPU BIOS resident area (`$000000..=$005FFF`) with full Sega
/// Sub-CPU Module Header support: installs `SP_INT2` at `IRQ2_VEC` (`$005F86`), runs
/// `JSR SP_INIT`, and then enters `JMP SP_MAIN`.
pub fn install_hle_sub_bios_module(
    prg_ram: &mut [u8; MCD_PRG_RAM_BYTES],
    sp_init_pc: u32,
    sp_main_pc: u32,
    sp_int2_pc: u32,
) {
    // Clear BIOS resident space `$000000..=$005FFF` (never touches SP at `$006000+`).
    prg_ram[..0x6000].fill(0);

    let put_u16 = |buf: &mut [u8], off: usize, v: u16| {
        buf[off..off + 2].copy_from_slice(&v.to_be_bytes());
    };
    let put_u32 = |buf: &mut [u8], off: usize, v: u32| {
        buf[off..off + 4].copy_from_slice(&v.to_be_bytes());
    };

    // Sub 68k Exception Vector Table (`$000000..=$0000FF`)
    put_u32(prg_ram, 0x00, 0x0000_5DF0); // Initial SSP (below HLE stubs)
    put_u32(prg_ram, 0x04, 0x0000_5E00); // Initial PC (HLE Sub boot trampoline)
    for vec_idx in 2..64usize {
        put_u32(prg_ram, vec_idx * 4, 0x0000_5DFC); // Default RTE
    }
    put_u32(prg_ram, 0x64, sub_bios_entry::IRQ1_VEC); // Level 1 GFX
    put_u32(prg_ram, 0x68, sub_bios_entry::IRQ2_VEC); // Level 2 MDINT
    put_u32(prg_ram, 0x6C, sub_bios_entry::IRQ3_VEC); // Level 3 TIMER
    put_u32(prg_ram, 0x70, sub_bios_entry::IRQ4_VEC); // Level 4 CDD
    put_u32(prg_ram, 0x74, sub_bios_entry::IRQ5_VEC); // Level 5 CDC
    put_u32(prg_ram, 0x78, sub_bios_entry::IRQ6_VEC); // Level 6 SUBCODE

    // Default RTE at `$005DFC` and in all 6 IRQ RAM jump slots (`$005F80..=$005FA3`)
    put_u16(prg_ram, 0x5DFC, 0x4E73);
    for slot in [
        sub_bios_entry::IRQ1_VEC,
        sub_bios_entry::IRQ2_VEC,
        sub_bios_entry::IRQ3_VEC,
        sub_bios_entry::IRQ4_VEC,
        sub_bios_entry::IRQ5_VEC,
        sub_bios_entry::IRQ6_VEC,
    ] {
        put_u16(prg_ram, slot as usize, 0x4E73); // RTE
    }

    // Install module-declared `SP_INT2` handler into `IRQ2_VEC` (`$005F86`) if provided!
    if sp_int2_pc != 0 {
        let off = sub_bios_entry::IRQ2_VEC as usize;
        put_u16(prg_ram, off, 0x4EF9); // JMP abs.L
        put_u32(prg_ram, off + 2, sp_int2_pc);
    }

    // HLE Sub Boot Trampoline at `$005E00`:
    // Enables interrupts (`SR = $2000`), calls `JSR SP_INIT` (when present), then enters
    // `JMP SP_MAIN` (or idles safely when neither is present).
    let mut pc = 0x5E00usize;
    if sp_init_pc != 0 || sp_main_pc != 0 {
        put_u16(prg_ram, pc, 0x46FC); // MOVE #$2000, SR
        pc += 2;
        put_u16(prg_ram, pc, 0x2000);
        pc += 2;
        if sp_init_pc != 0 {
            put_u16(prg_ram, pc, 0x4EB9); // JSR abs.L (SP_INIT)
            pc += 2;
            put_u32(prg_ram, pc, sp_init_pc);
            pc += 4;
        }
        if sp_main_pc != 0 {
            put_u16(prg_ram, pc, 0x4EF9); // JMP abs.L (SP_MAIN)
            pc += 2;
            put_u32(prg_ram, pc, sp_main_pc);
        } else {
            put_u16(prg_ram, pc, 0x4E72); // STOP #$2000
            pc += 2;
            put_u16(prg_ram, pc, 0x2000);
            pc += 2;
            put_u16(prg_ram, pc, 0x60FA); // BRA.S -6
        }
    } else {
        put_u16(prg_ram, pc, 0x4E72); // STOP #$2000
        pc += 2;
        put_u16(prg_ram, pc, 0x2000);
        pc += 2;
        put_u16(prg_ram, pc, 0x60FA); // BRA.S -6
    }

    // Clean-room HLE trap stubs at `$005E40..=$005E8F` (`MOVE.W #trap_id, ($00FF80FE).L; RTS`)
    let stubs: &[(u32, usize, u16)] = &[
        (sub_bios_entry::WAITVSYNC, 0x5E40, hle_trap::WAITVSYNC),
        (sub_bios_entry::SETJMPTBL, 0x5E50, hle_trap::SETJMPTBL),
        (sub_bios_entry::BURAM, 0x5E60, hle_trap::BURAM),
        (sub_bios_entry::CDBIOS, 0x5E70, hle_trap::CDBIOS),
        (sub_bios_entry::CDBOOT, 0x5E80, hle_trap::CDBOOT),
    ];
    for &(entry_addr, stub_addr, trap_id) in stubs {
        // Jump-table entry: `JMP (stub_addr).W; NOP` (6 bytes exact!)
        put_u16(prg_ram, entry_addr as usize, 0x4EF8);
        put_u16(prg_ram, entry_addr as usize + 2, stub_addr as u16);
        put_u16(prg_ram, entry_addr as usize + 4, 0x4E71);

        // Stub body: `MOVE.W #trap_id, ($00FF80FE).L; RTS`
        put_u16(prg_ram, stub_addr, 0x33FC);
        put_u16(prg_ram, stub_addr + 2, trap_id);
        put_u32(prg_ram, stub_addr + 4, MCD_HLE_TRAP_ADDR);
        put_u16(prg_ram, stub_addr + 8, 0x4E75);
    }
}

/// Reads arbitrary contiguous user-data bytes starting at byte offset `disc_offset` from `disc`.
pub fn read_disc_bytes(disc: &mut dyn CdImage, disc_offset: u32, len: usize) -> Vec<u8> {
    if len == 0 {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(len);
    let mut cur_offset = disc_offset as usize;
    let mut remaining = len;
    let mut sec_buf = [0u8; USER_DATA_SIZE];

    while remaining > 0 {
        let lba = (cur_offset / USER_DATA_SIZE) as u32;
        let in_sec = cur_offset % USER_DATA_SIZE;
        let chunk = remaining.min(USER_DATA_SIZE - in_sec);
        if disc.read_sector_data(lba, &mut sec_buf).is_err() {
            out.resize(out.len() + chunk, 0);
        } else {
            out.extend_from_slice(&sec_buf[in_sec..in_sec + chunk]);
        }
        cur_offset += chunk;
        remaining -= chunk;
    }
    out
}

/// Result of clean-room HLE disc IP/SP loading.
#[derive(Clone, Debug, Default)]
pub struct HleBootLoadResult {
    pub header: Option<McdDiscHeader>,
    pub ip_entry_pc: u32,
    pub sp_entry_pc: u32,
    pub sp_init_pc: u32,
    pub sp_main_pc: u32,
    pub sp_int2_pc: u32,
}

/// Loads IP into `main_wram` (`$FF0000`) and SP into `prg_ram` (`$006000`) from the active disc
/// in `exp.cdd.tray`, returning the resolved Main & Sub entry PCs and parsed [`McdDiscHeader`].
pub fn load_disc_ip_sp_hle(exp: &mut McdExpansion, main_wram: &mut [u8]) -> HleBootLoadResult {
    let mut sec0 = [0u8; USER_DATA_SIZE];
    let ok = exp.cdd.tray.read_sector_data(0, &mut sec0).is_ok();
    if !ok {
        return HleBootLoadResult::default();
    }

    let Some(header) = McdDiscHeader::parse(&sec0) else {
        return HleBootLoadResult::default();
    };

    // 1. Load IP into Main 68k WRAM (`$FF0000`, keeping `$FFFD00..=$FFFFFF` intact for stack/vectors).
    let ip_max = main_wram.len().min(0xFD00);
    let ip_len = (header.ip_size as usize).min(ip_max);
    let ip_entry_pc = if ip_len > 0 {
        let ip_bytes = if let Ok(disc) = exp.cdd.tray.active_disc_mut() {
            read_disc_bytes(disc, header.ip_disc_offset, ip_len)
        } else {
            Vec::new()
        };
        let n = ip_bytes.len().min(ip_max);
        main_wram[..n].copy_from_slice(&ip_bytes[..n]);
        let off = header.ip_entry_offset.min(n.saturating_sub(2) as u32);
        MCD_IP_LOAD_ADDR.wrapping_add(off)
    } else {
        0
    };

    // 2. Load SP into Sub 68k PRG-RAM (`$006000`).
    let sp_max = MCD_PRG_RAM_BYTES - (MCD_SP_LOAD_ADDR as usize);
    let sp_len = (header.sp_size as usize).min(sp_max);
    let (sp_init_pc, sp_main_pc, sp_int2_pc) = if sp_len > 0 {
        let sp_bytes = if let Ok(disc) = exp.cdd.tray.active_disc_mut() {
            read_disc_bytes(disc, header.sp_disc_offset, sp_len)
        } else {
            Vec::new()
        };
        let n = sp_bytes.len().min(sp_max);
        let dst_start = MCD_SP_LOAD_ADDR as usize;
        exp.prg_ram[dst_start..dst_start + n].copy_from_slice(&sp_bytes[..n]);
        for page_off in (0..n).step_by(4096) {
            exp.prg_dirty.mark_addr_dirty((dst_start + page_off) as u32);
        }

        // Check if SP starts with a documented Sega Sub-CPU Module Header ("MAIN       " etc.)
        // or direct 68k executable instructions.
        resolve_sp_entry_points(&exp.prg_ram, &header, n)
    } else {
        (0, 0, 0)
    };
    let sp_entry_pc = if sp_init_pc != 0 {
        sp_init_pc
    } else {
        sp_main_pc
    };

    HleBootLoadResult {
        header: Some(header),
        ip_entry_pc,
        sp_entry_pc,
        sp_init_pc,
        sp_main_pc,
        sp_int2_pc,
    }
}

/// Resolves `(SP_INIT, SP_MAIN, SP_INT2)` for a loaded SP binary at `$006000`.
/// For standard Sega Sub-CPU Module Headers, jump-table entries at `$6000 + tbl_off` are 16-bit
/// offsets relative to `$6000 + tbl_off` (NOT `$6000`).
fn resolve_sp_entry_points(
    prg_ram: &[u8; MCD_PRG_RAM_BYTES],
    header: &McdDiscHeader,
    sp_len: usize,
) -> (u32, u32, u32) {
    if header.sp_entry_offset != 0 && (header.sp_entry_offset as usize) < sp_len {
        return (0, MCD_SP_LOAD_ADDR.wrapping_add(header.sp_entry_offset), 0);
    }
    let base = MCD_SP_LOAD_ADDR as usize;
    if sp_len >= 0x24 {
        // Check for printable 11-byte module name followed by 0x00 and valid jump-table offset.
        let name_ok = prg_ram[base..base + 11]
            .iter()
            .all(|&b| (0x20..=0x7E).contains(&b));
        let tbl_off = u32::from_be_bytes([
            prg_ram[base + 0x18],
            prg_ram[base + 0x19],
            prg_ram[base + 0x1A],
            prg_ram[base + 0x1B],
        ]) as usize;
        if name_ok
            && prg_ram[base + 11] == 0
            && (0x1C..0x100).contains(&tbl_off)
            && tbl_off + 6 <= sp_len
        {
            let tbl_addr = MCD_SP_LOAD_ADDR.wrapping_add(tbl_off as u32);
            let resolve_rel = |slot_byte_off: usize| -> u32 {
                let rel = u16::from_be_bytes([
                    prg_ram[base + tbl_off + slot_byte_off],
                    prg_ram[base + tbl_off + slot_byte_off + 1],
                ]) as usize;
                if rel != 0 && tbl_off.saturating_add(rel) < sp_len {
                    tbl_addr.wrapping_add(rel as u32)
                } else {
                    0
                }
            };
            let init_pc = resolve_rel(0);
            let main_pc = resolve_rel(2);
            let int2_pc = resolve_rel(4);
            if init_pc != 0 || main_pc != 0 {
                return (init_pc, main_pc, int2_pc);
            }
        }
    }
    (0, MCD_SP_LOAD_ADDR, 0)
}

// ============================================================================
// Clean-Room Sub-CPU HLE BIOS Service Dispatcher (`_CDBIOS`, `_BURAM`, ...)
// ============================================================================

#[inline]
fn set_carry(cpu: &mut CpuM68k, carry: bool) {
    if carry {
        cpu.sr |= 0x0001;
    } else {
        cpu.sr &= !0x0001;
    }
}

fn sub_read_u8(exp: &McdExpansion, addr: u32) -> u8 {
    let a = addr & 0x00FF_FFFF;
    match a {
        0x00_0000..=0x07_FFFF => exp.prg_ram[a as usize],
        0x08_0000..=0x0B_FFFF => {
            if !exp.gate.word_ram_1m {
                exp.word_ram[(a - 0x08_0000) as usize]
            } else {
                let bank_base = exp.gate.sub_1m_bank_offset();
                let nib = (a - 0x08_0000) as usize;
                let b = exp.word_ram[bank_base + (nib >> 1)];
                if (nib & 1) == 0 {
                    b >> 4
                } else {
                    b & 0x0F
                }
            }
        }
        0x0C_0000..=0x0D_FFFF => {
            let bank_base = exp.gate.sub_1m_bank_offset();
            exp.word_ram[bank_base + ((a - 0x0C_0000) as usize)]
        }
        _ => 0,
    }
}

fn sub_write_u8(exp: &mut McdExpansion, addr: u32, val: u8) {
    let a = addr & 0x00FF_FFFF;
    match a {
        0x00_0000..=0x07_FFFF => {
            exp.prg_ram[a as usize] = val;
            exp.prg_dirty.mark_addr_dirty(a);
        }
        0x08_0000..=0x0B_FFFF => {
            if !exp.gate.word_ram_1m {
                let off = (a - 0x08_0000) as usize;
                exp.word_ram[off] = val;
                exp.word_dirty.mark_addr_dirty(off as u32);
            } else {
                let bank_base = exp.gate.sub_1m_bank_offset();
                let nib = (a - 0x08_0000) as usize;
                let off = bank_base + (nib >> 1);
                if (nib & 1) == 0 {
                    exp.word_ram[off] = (exp.word_ram[off] & 0x0F) | ((val & 0x0F) << 4);
                } else {
                    exp.word_ram[off] = (exp.word_ram[off] & 0xF0) | (val & 0x0F);
                }
                exp.word_dirty.mark_addr_dirty(off as u32);
            }
        }
        0x0C_0000..=0x0D_FFFF => {
            let off = exp.gate.sub_1m_bank_offset() + ((a - 0x0C_0000) as usize);
            exp.word_ram[off] = val;
            exp.word_dirty.mark_addr_dirty(off as u32);
        }
        _ => {}
    }
}

fn sub_read_u16(exp: &McdExpansion, addr: u32) -> u16 {
    u16::from_be_bytes([
        sub_read_u8(exp, addr),
        sub_read_u8(exp, addr.wrapping_add(1)),
    ])
}

fn sub_read_u32(exp: &McdExpansion, addr: u32) -> u32 {
    u32::from_be_bytes([
        sub_read_u8(exp, addr),
        sub_read_u8(exp, addr.wrapping_add(1)),
        sub_read_u8(exp, addr.wrapping_add(2)),
        sub_read_u8(exp, addr.wrapping_add(3)),
    ])
}

/// Dispatches a clean-room Sub-CPU HLE BIOS trap triggered by `$FF80FE`.
pub fn dispatch_sub_hle_trap(trap_id: u16, cpu: &mut CpuM68k, exp: &mut McdExpansion) {
    match trap_id {
        hle_trap::WAITVSYNC => {
            set_carry(cpu, false);
        }
        hle_trap::SETJMPTBL => {
            set_carry(cpu, false);
        }
        hle_trap::BURAM => dispatch_buram(cpu, exp),
        hle_trap::CDBIOS => dispatch_cdbios(cpu, exp),
        hle_trap::CDBOOT => {
            // Documented `_CDBOOT` query stub: reports idle / ready cleanly.
            cpu.d[0] = 0;
            set_carry(cpu, false);
        }
        _ => {}
    }
}

fn dispatch_cdbios(cpu: &mut CpuM68k, exp: &mut McdExpansion) {
    let func = (cpu.d[0] & 0xFFFF) as u16;
    let a0 = cpu.a[0];
    let a1 = cpu.a[1];

    match func {
        cdbios_fn::DRVINIT => {
            exp.cdd.hock = true;
            set_carry(cpu, false);
        }
        cdbios_fn::MSCSTOP => {
            exp.cdd.hle_stop();
            set_carry(cpu, false);
        }
        cdbios_fn::MSCPLAY | cdbios_fn::MSCPLAY1 | cdbios_fn::MSCPLAYR => {
            let track = sub_read_u16(exp, a0).max(1) as u8;
            let repeat = func == cdbios_fn::MSCPLAYR;
            let ok = exp.cdd.hle_play_audio_track(track, repeat);
            set_carry(cpu, !ok);
        }
        cdbios_fn::MSCPLAYT => {
            let m = sub_read_u8(exp, a0);
            let s = sub_read_u8(exp, a0.wrapping_add(1));
            let f = sub_read_u8(exp, a0.wrapping_add(2));
            if let Ok(msf) = Msf::new(m, s, f) {
                let lba = msf.to_lba().unwrap_or(0);
                let ok = exp.cdd.hle_start_data_read(lba, None);
                set_carry(cpu, !ok);
            } else {
                set_carry(cpu, true);
            }
        }
        cdbios_fn::MSCSEEK | cdbios_fn::MSCSEEK1 => {
            let track = sub_read_u16(exp, a0).max(1) as u8;
            let lba = exp
                .cdd
                .tray
                .active_disc()
                .ok()
                .and_then(|d| d.toc().track(track))
                .map(|t| t.index1_lba);
            if let Some(target) = lba {
                let ok = exp.cdd.hle_seek_lba(target);
                set_carry(cpu, !ok);
            } else {
                set_carry(cpu, true);
            }
        }
        cdbios_fn::MSCSEEKT => {
            let m = sub_read_u8(exp, a0);
            let s = sub_read_u8(exp, a0.wrapping_add(1));
            let f = sub_read_u8(exp, a0.wrapping_add(2));
            if let Ok(msf) = Msf::new(m, s, f) {
                let ok = exp.cdd.hle_seek_lba(msf.to_lba().unwrap_or(0));
                set_carry(cpu, !ok);
            } else {
                set_carry(cpu, true);
            }
        }
        cdbios_fn::ROMREAD | cdbios_fn::ROMREADN | cdbios_fn::ROMREADE => {
            let start_lba = sub_read_u32(exp, a0);
            let count = if func == cdbios_fn::ROMREAD {
                None
            } else if func == cdbios_fn::ROMREADE {
                let end_lba = sub_read_u32(exp, a0.wrapping_add(4));
                Some(end_lba.saturating_sub(start_lba).max(1))
            } else {
                Some(sub_read_u32(exp, a0.wrapping_add(4)).max(1))
            };
            // Enable LC89510 decoding into ring buffer automatically per `_CDBIOS` `ROMREAD`!
            exp.cdc.ctrl0 |= crate::cdc::ctrl0::DECEN | crate::cdc::ctrl0::WRRQ;
            let ok = exp.cdd.hle_start_data_read(start_lba, count);
            set_carry(cpu, !ok);
        }
        cdbios_fn::ROMSEEK => {
            let lba = sub_read_u32(exp, a0);
            let ok = exp.cdd.hle_seek_lba(lba);
            set_carry(cpu, !ok);
        }
        cdbios_fn::CDBCHK => {
            set_carry(cpu, false);
        }
        cdbios_fn::CDBSTAT => {
            // Write compact documented 32-byte BIOS status record to `(A0)`.
            let status_word: u16 = match exp.cdd.status {
                cdd_status::PLAYING => 0x0001,
                cdd_status::PAUSED => 0x0004,
                cdd_status::NO_DISC => 0x0080,
                cdd_status::TRAY_OPEN => 0x0040,
                _ => 0x0000,
            };
            let [hi, lo] = status_word.to_be_bytes();
            sub_write_u8(exp, a0, hi);
            sub_write_u8(exp, a0.wrapping_add(1), lo);
            let msf = Msf::from_lba(exp.cdd.current_lba);
            sub_write_u8(
                exp,
                a0.wrapping_add(16),
                u8_to_bcd(msf.minute.min(99)).unwrap_or(0),
            );
            sub_write_u8(
                exp,
                a0.wrapping_add(17),
                u8_to_bcd(msf.second.min(59)).unwrap_or(0),
            );
            sub_write_u8(
                exp,
                a0.wrapping_add(18),
                u8_to_bcd(msf.frame.min(74)).unwrap_or(0),
            );
            set_carry(cpu, false);
        }
        cdbios_fn::CDBTOCWRITE | cdbios_fn::CDBPAUSE => {
            set_carry(cpu, false);
        }
        cdbios_fn::CDBTOCREAD => {
            let track_num = (cpu.d[1] & 0xFF) as u8;
            if let Ok(disc) = exp.cdd.tray.active_disc() {
                if let Some(tr) = disc.toc().track(track_num.max(1)) {
                    let msf = Msf::from_lba(tr.index1_lba);
                    let m = u8_to_bcd(msf.minute.min(99)).unwrap_or(0);
                    let s = u8_to_bcd(msf.second.min(59)).unwrap_or(0);
                    let f = u8_to_bcd(msf.frame.min(74)).unwrap_or(0);
                    let kind = if matches!(tr.mode, TrackMode::Audio) {
                        0u8
                    } else {
                        0xFFu8
                    };
                    cpu.d[0] = u32::from_be_bytes([m, s, f, track_num]);
                    cpu.d[1] = (cpu.d[1] & 0xFFFF_FF00) | u32::from(kind);
                    set_carry(cpu, false);
                    return;
                }
            }
            set_carry(cpu, true);
        }
        cdbios_fn::FDRSET => {
            // Sega BIOS Manual: `D1.W` bits 10..0 specify target volume `0x0000..=0x0400` directly.
            let vol = (cpu.d[1] & 0x07FF) as u16;
            exp.cdd.set_fader_immediate(vol);
            set_carry(cpu, false);
        }
        cdbios_fn::FDRCHG => {
            // Sega BIOS Manual: `D1[31:16]` = target volume (`0..=0x0400`), `D1[15:0]` = step.
            let target = ((cpu.d[1] >> 16) & 0x07FF) as u16;
            let step = (cpu.d[1] & 0xFFFF) as u16;
            exp.cdd.start_fade(target, step.max(1));
            set_carry(cpu, false);
        }
        cdbios_fn::CDCSTART => {
            exp.cdc.ctrl0 |= crate::cdc::ctrl0::DECEN | crate::cdc::ctrl0::WRRQ;
            set_carry(cpu, false);
        }
        cdbios_fn::CDCSTOP => {
            exp.cdc.ctrl0 &= !crate::cdc::ctrl0::DECEN;
            set_carry(cpu, false);
        }
        cdbios_fn::CDCSTAT => {
            let ready = (exp.cdc.ifstat & crate::cdc::ifstat::DECI_N) == 0;
            set_carry(cpu, !ready);
        }
        cdbios_fn::CDCREAD => {
            let ready = (exp.cdc.ifstat & crate::cdc::ifstat::DECI_N) == 0;
            if ready {
                // Sega BIOS Manual: `D0.L` returns BCD `00MMSSFF` (Minute, Second, Frame).
                let [m, s, f, _mode] = exp.cdc.head;
                cpu.d[0] = u32::from_be_bytes([0x00, m, s, f]);
                set_carry(cpu, false);
            } else {
                set_carry(cpu, true);
            }
        }
        cdbios_fn::CDCTRN => {
            // Transfer 2048 user data bytes from CDC ring `(PT + 4)` into `(A0)` and 4-byte
            // header into `(A1)`, advancing `A0 += 0x800` and `A1 += 4` per Sega BIOS Manual!
            let mut buf = [0u8; USER_DATA_SIZE];
            let data_off = usize::from(exp.cdc.pt).wrapping_add(4);
            exp.cdc.read_ring_slice(data_off, &mut buf);
            for (i, &b) in buf.iter().enumerate() {
                sub_write_u8(exp, a0.wrapping_add(i as u32), b);
            }
            cpu.a[0] = a0.wrapping_add(USER_DATA_SIZE as u32);
            if a1 != 0 {
                let head = exp.cdc.head;
                for (i, &b) in head.iter().enumerate() {
                    sub_write_u8(exp, a1.wrapping_add(i as u32), b);
                }
            }
            cpu.a[1] = a1.wrapping_add(4);
            exp.cdc.ifstat |= crate::cdc::ifstat::DECI_N;
            exp.sync_cdc_irq();
            set_carry(cpu, false);
        }
        cdbios_fn::CDCACK => {
            exp.cdc.ifstat |= crate::cdc::ifstat::DECI_N;
            exp.sync_cdc_irq();
            set_carry(cpu, false);
        }
        _ => {
            set_carry(cpu, false);
        }
    }
}

fn read_bram_name(exp: &McdExpansion, addr: u32) -> [u8; BRAM_FILENAME_LEN] {
    let mut name = [0u8; BRAM_FILENAME_LEN];
    for (i, slot) in name.iter_mut().enumerate() {
        *slot = sub_read_u8(exp, addr.wrapping_add(i as u32));
    }
    name
}

fn dispatch_buram(cpu: &mut CpuM68k, exp: &mut McdExpansion) {
    let func = (cpu.d[0] & 0xFFFF) as u16;
    let a0 = cpu.a[0];
    let a1 = cpu.a[1];

    match func {
        buram_fn::BRMINIT => {
            if !is_bram_formatted(exp.bram.internal.as_slice()) {
                format_bram(exp.bram.internal.as_mut_slice());
                exp.bram.internal_dirty = true;
            }
            let (free_blocks, _) = bram_stats(exp.bram.internal.as_slice());
            cpu.d[0] = u32::from(free_blocks);
            cpu.d[1] = 0; // Status 0 = formatted and ready
            set_carry(cpu, false);
        }
        buram_fn::BRMSTAT => {
            let (free_blocks, file_count) = bram_stats(exp.bram.internal.as_slice());
            cpu.d[0] = u32::from(free_blocks);
            cpu.d[1] = u32::from(file_count);
            set_carry(cpu, false);
        }
        buram_fn::BRMSERCH => {
            let name = read_bram_name(exp, a0);
            if let Some(entry) = bram_find_file(exp.bram.internal.as_slice(), &name) {
                cpu.d[0] = u32::from(entry.block_count);
                cpu.d[1] = u32::from(entry.mode);
                set_carry(cpu, false);
            } else {
                cpu.d[0] = 0;
                set_carry(cpu, true);
            }
        }
        buram_fn::BRMREAD => {
            let name = read_bram_name(exp, a0);
            if let Some((mode, data)) = bram_read_file(exp.bram.internal.as_slice(), &name) {
                for (i, &b) in data.iter().enumerate() {
                    sub_write_u8(exp, a1.wrapping_add(i as u32), b);
                }
                cpu.d[0] = (data.len() / BRAM_BLOCK_SIZE) as u32;
                cpu.d[1] = u32::from(mode);
                set_carry(cpu, false);
            } else {
                cpu.d[0] = 0;
                set_carry(cpu, true);
            }
        }
        buram_fn::BRMWRITE => {
            let name = read_bram_name(exp, a0);
            let mode = sub_read_u8(exp, a0.wrapping_add(11));
            let blocks = sub_read_u16(exp, a0.wrapping_add(12)).max(1) as usize;
            let byte_len = blocks.saturating_mul(BRAM_BLOCK_SIZE).min(8192);
            let mut data = vec![0u8; byte_len];
            for (i, slot) in data.iter_mut().enumerate() {
                *slot = sub_read_u8(exp, a1.wrapping_add(i as u32));
            }
            if let Some(written) =
                bram_write_file(exp.bram.internal.as_mut_slice(), &name, mode, &data)
            {
                exp.bram.internal_dirty = true;
                cpu.d[0] = u32::from(written);
                set_carry(cpu, false);
            } else {
                cpu.d[0] = 0xFFFF;
                set_carry(cpu, true);
            }
        }
        buram_fn::BRMDEL => {
            let name = read_bram_name(exp, a0);
            if bram_delete_file(exp.bram.internal.as_mut_slice(), &name) {
                exp.bram.internal_dirty = true;
                set_carry(cpu, false);
            } else {
                set_carry(cpu, true);
            }
        }
        buram_fn::BRMFORMAT => {
            format_bram(exp.bram.internal.as_mut_slice());
            exp.bram.internal_dirty = true;
            set_carry(cpu, false);
        }
        buram_fn::BRMDIR => {
            let files = bram_list_files(exp.bram.internal.as_slice());
            let mut cursor = a1;
            for entry in &files {
                for &b in &entry.name {
                    sub_write_u8(exp, cursor, b);
                    cursor = cursor.wrapping_add(1);
                }
                sub_write_u8(exp, cursor, entry.mode);
                cursor = cursor.wrapping_add(1);
            }
            cpu.d[0] = files.len() as u32;
            set_carry(cpu, false);
        }
        buram_fn::BRMVERIFY => {
            let name = read_bram_name(exp, a0);
            if let Some((_, stored)) = bram_read_file(exp.bram.internal.as_slice(), &name) {
                let mut matches = true;
                for (i, &expected) in stored.iter().enumerate() {
                    if sub_read_u8(exp, a1.wrapping_add(i as u32)) != expected {
                        matches = false;
                        break;
                    }
                }
                set_carry(cpu, !matches);
            } else {
                set_carry(cpu, true);
            }
        }
        _ => {
            set_carry(cpu, true);
        }
    }
}
