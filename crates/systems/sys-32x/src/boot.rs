// SPDX-License-Identifier: MIT
//! Sega 32X MARS Cartridge Header parser (`0x3C0..=0x3FF`), clean-room HLE MARS bootstrap,
//! and optional local BYO 32X Boot ROM management (`32x-g`, `32x-m`, `32x-s`).
//!
//! Zero proprietary Sega 32X boot ROM bytes or security keys are embedded anywhere in this crate.

use serde::{Deserialize, Serialize};
use wasmulator_core_api::CoreError;

use crate::profile::{
    firmware_ids, SEGA32X_BOOT_G_BYTES, SEGA32X_BOOT_M_BYTES, SEGA32X_BOOT_S_BYTES,
    SEGA32X_SDRAM_BYTES,
};

/// Default clean-room Master SH-2 stack pointer inside top of 256 KiB SDRAM.
pub const HLE_MASTER_INITIAL_SP: u32 = 0x0603_FF00;
/// Default clean-room Slave SH-2 stack pointer inside top of 256 KiB SDRAM.
pub const HLE_SLAVE_INITIAL_SP: u32 = 0x0603_F800;

/// Parsed Sega 32X MARS cartridge header (`0x0003C0..=0x0003EF`).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct MarsHeader {
    /// True if cartridge matches `"SEGA 32X"` at `$0100`, `"MARS"` at `$03C0`, or valid SH-2 entry.
    pub is_32x: bool,
    /// True if cartridge carries the standard `ICD_MARS` 68000 boot/security protocol (`$0003F0`
    /// entry + `$0088_0200` 68k vector jump table), distinguishing real `.32x` ROMs from synthetic
    /// direct-boot ROMs such as `smoke_rom.rs`.
    pub has_icd_mars: bool,
    /// Computed 16-bit Big-Endian cartridge checksum over `0x0200..end` (matches `ROM[0x18E]` and
    /// hardware `32x-m` `COMM8` handshake verification).
    pub rom_checksum: u16,
    /// 16-byte MARS module name (`0x3C0..0x3D0`).
    pub module_name: [u8; 16],
    /// 32-bit version field (`0x3D0..0x3D4`).
    pub version: u32,
    /// Cartridge ROM byte offset to copy into 32X SDRAM (`0x3D4..0x3D8`).
    pub sdram_src_offset: u32,
    /// Destination address in 32X SDRAM (`0x3D8..0x3DC`, masked into `0x0600_0000..=0x0603_FFFF`).
    pub sdram_dst_addr: u32,
    /// Byte count to copy from ROM into SDRAM (`0x3DC..0x3E0`).
    pub sdram_copy_size: u32,
    /// Master SH-2 initial Program Counter (`0x3E0..0x3E4`).
    pub master_entry_pc: u32,
    /// Slave SH-2 initial Program Counter (`0x3E4..0x3E8`).
    pub slave_entry_pc: u32,
    /// Master SH-2 initial Vector Base Register (`0x3E8..0x3EC`).
    pub master_vbr: u32,
    /// Slave SH-2 initial Vector Base Register (`0x3EC..0x3F0`).
    pub slave_vbr: u32,
}

#[inline]
fn read_be16(bytes: &[u8], off: usize) -> u16 {
    if off + 2 > bytes.len() {
        return 0;
    }
    u16::from_be_bytes([bytes[off], bytes[off + 1]])
}

#[inline]
fn read_be32(bytes: &[u8], off: usize) -> u32 {
    if off + 4 > bytes.len() {
        return 0;
    }
    u32::from_be_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
}

/// Computes the standard 16-bit Big-Endian Mega Drive / Sega 32X cartridge ROM checksum over
/// `0x0200..end` (clamped by `ROM[0x1A4] + 1` when valid, matching `ROM[0x18E]` and hardware
/// `32x-m` `COMM8` verification).
pub fn compute_rom_checksum(rom: &[u8]) -> u16 {
    if rom.len() < 0x202 {
        return 0;
    }
    let header_end = read_be32(rom, 0x1A4);
    let end = if header_end >= 0x201 {
        (header_end as usize).saturating_add(1).min(rom.len())
    } else {
        rom.len()
    };
    let mut sum = 0u16;
    let mut i = 0x200usize;
    while i + 1 < end {
        sum = sum.wrapping_add(u16::from_be_bytes([rom[i], rom[i + 1]]));
        i += 2;
    }
    sum
}

#[inline]
fn is_plausible_sh2_entry(pc: u32) -> bool {
    let phys = pc & 0x1FFF_FFFF;
    (pc & 1) == 0
        && ((0x0200_0000..0x0240_0000).contains(&phys)
            || (0x0600_0000..0x0604_0000).contains(&phys))
}

impl MarsHeader {
    /// Parses the Sega 32X MARS header from raw cartridge ROM bytes.
    pub fn parse(rom: &[u8]) -> Self {
        if rom.len() < 0x400 {
            return Self::default();
        }
        let mut module_name = [0u8; 16];
        module_name.copy_from_slice(&rom[0x3C0..0x3D0]);

        let version = read_be32(rom, 0x3D0);
        let sdram_src_offset = read_be32(rom, 0x3D4);
        let sdram_dst_addr = read_be32(rom, 0x3D8);
        let sdram_copy_size = read_be32(rom, 0x3DC);
        let master_entry_pc = read_be32(rom, 0x3E0);
        let slave_entry_pc = read_be32(rom, 0x3E4);
        let master_vbr = read_be32(rom, 0x3E8);
        let slave_vbr = read_be32(rom, 0x3EC);

        let has_sega_32x_sig = rom
            .get(0x100..0x110)
            .is_some_and(|hdr| hdr.windows(8).any(|w| w.eq_ignore_ascii_case(b"SEGA 32X")));
        let has_mars_sig = module_name
            .windows(4)
            .any(|w| w.eq_ignore_ascii_case(b"MARS"));
        let valid_entries = is_plausible_sh2_entry(master_entry_pc);

        let is_32x = has_sega_32x_sig || has_mars_sig || valid_entries;
        let reset_pc = read_be32(rom, 0x004);
        let has_jump_table_200 = matches!(read_be16(rom, 0x200), 0x4EF9 | 0x4EB9 | 0x6000);
        let has_icd_mars = is_32x
            && rom.len() >= 0x800
            && (reset_pc == 0x0000_03F0
                || (has_jump_table_200 && rom[0x3F0..0x440].windows(4).any(|w| w == b"MARS")));
        let rom_checksum = if is_32x { compute_rom_checksum(rom) } else { 0 };

        Self {
            is_32x,
            has_icd_mars,
            rom_checksum,
            module_name,
            version,
            sdram_src_offset,
            sdram_dst_addr,
            sdram_copy_size,
            master_entry_pc,
            slave_entry_pc,
            master_vbr,
            slave_vbr,
        }
    }

    /// Performs the clean-room HLE MARS initial ROM -> SDRAM copy (`0x3D4..0x3DF`).
    /// Returns `Some((dst_offset, copied_bytes))` if any bytes were copied into `sdram`.
    pub fn copy_initial_sdram(
        &self,
        rom: &[u8],
        sdram: &mut [u8; SEGA32X_SDRAM_BYTES],
    ) -> Option<(usize, usize)> {
        if !self.is_32x || self.sdram_copy_size == 0 {
            return None;
        }
        let src = (self.sdram_src_offset & 0x003F_FFFF) as usize;
        if src >= rom.len() {
            return None;
        }
        let dst = (self.sdram_dst_addr as usize) & (SEGA32X_SDRAM_BYTES - 1);
        let max_rom = rom.len() - src;
        let max_sdram = SEGA32X_SDRAM_BYTES - dst;
        let len = (self.sdram_copy_size as usize).min(max_rom).min(max_sdram);
        if len == 0 {
            return None;
        }
        sdram[dst..dst + len].copy_from_slice(&rom[src..src + len]);
        Some((dst, len))
    }
}

/// Generates a 100% original 64-byte clean-room HLE SH-2 boot ROM image (`0x0000_0000..0x0000_0040`)
/// so that both cold reset and 68k `RES` (`0 -> 1`) soft-reset cleanly set `VBR` and jump to
/// `entry_pc` (or sleep cleanly when `entry_pc == 0`).
pub fn build_hle_sh2_boot_rom(entry_pc: u32, initial_sp: u32, vbr: u32) -> Vec<u8> {
    let mut rom = vec![0u8; 64];
    let put32 = |buf: &mut [u8], off: usize, val: u32| {
        buf[off..off + 4].copy_from_slice(&val.to_be_bytes());
    };
    let put16 = |buf: &mut [u8], off: usize, val: u16| {
        buf[off..off + 2].copy_from_slice(&val.to_be_bytes());
    };

    // SH-2 Power-On & Manual Reset vectors
    put32(&mut rom, 0x00, 0x0000_0010); // Power-on PC
    put32(&mut rom, 0x04, initial_sp); // Power-on SP
    put32(&mut rom, 0x08, 0x0000_0010); // Manual reset PC
    put32(&mut rom, 0x0C, initial_sp); // Manual reset SP

    if is_plausible_sh2_entry(entry_pc) {
        // 0x10: MOV.L @(0x20), R0   ; pc=0x10 -> (0x10 & !3)+4 + disp*4 = 0x14 + 3*4 = 0x20 (vbr)
        put16(&mut rom, 0x10, 0xD003);
        // 0x12: LDC R0, VBR
        put16(&mut rom, 0x12, 0x402E);
        // 0x14: MOV.L @(0x24), R1   ; pc=0x14 -> 0x18 + 3*4 = 0x24 (entry_pc)
        put16(&mut rom, 0x14, 0xD103);
        // 0x16: JMP @R1
        put16(&mut rom, 0x16, 0x412B);
        // 0x18: NOP (delay slot)
        put16(&mut rom, 0x18, 0x0009);
        // Literal pool (4-byte aligned)
        put32(&mut rom, 0x20, vbr);
        put32(&mut rom, 0x24, entry_pc);
    } else {
        // Clean idle loop: SLEEP; BRA -4; NOP
        put16(&mut rom, 0x10, 0x001B); // SLEEP
        put16(&mut rom, 0x12, 0xAFFD); // BRA 0x10 (disp = (0x10 - 0x16)/2 = -3 = 0xFFD)
        put16(&mut rom, 0x14, 0x0009); // NOP
    }

    rom
}

/// Generates a 100% original 128-byte clean-room HLE Master SH-2 `ICD_MARS` boot ROM image
/// (`0x0000_0000..0x0000_0080`):
/// 1. Writes the non-zero 16-bit cartridge checksum (`rom_checksum`, or `0xFFFF` if 0) to `COMM8`
///    (`0x2000_4028`) so 68k `ICD_MARS` (`$8807C2`) verifies `ROM[0x18E]` cleanly.
/// 2. Spins until 68k finishes wiping VDP/DRAM/CRAM/PWM (`$880704..$8807D6`) and clears `COMM8`
///    (`$8807D2`) to `0`, preventing SH-2 game init from racing with 68k hardware init.
/// 3. Writes `'M_OK'` (`0x4D5F_4F4B`) to `COMM0..2` (`0x2000_4020`), sets `VBR = vbr` and
///    `SR = 0x0000_00F0`, and jumps to `entry_pc` (or sleeps cleanly when invalid).
pub fn build_hle_icd_mars_master_boot_rom(
    entry_pc: u32,
    initial_sp: u32,
    vbr: u32,
    rom_checksum: u16,
) -> Vec<u8> {
    let mut rom = vec![0u8; 128];
    let put32 = |buf: &mut [u8], off: usize, val: u32| {
        buf[off..off + 4].copy_from_slice(&val.to_be_bytes());
    };
    let put16 = |buf: &mut [u8], off: usize, val: u16| {
        buf[off..off + 2].copy_from_slice(&val.to_be_bytes());
    };

    // SH-2 Power-On & Manual Reset vectors
    put32(&mut rom, 0x00, 0x0000_0010);
    put32(&mut rom, 0x04, initial_sp);
    put32(&mut rom, 0x08, 0x0000_0010);
    put32(&mut rom, 0x0C, initial_sp);

    // 0x10: MOV.L @(0x40), R1  ; R1 = 0x2000_4020 (COMM0 base)
    put16(&mut rom, 0x10, 0xD10B);
    // 0x12: MOV.L @(0x44), R0  ; R0 = non-zero 16-bit ROM checksum
    put16(&mut rom, 0x12, 0xD00C);
    // 0x14: MOV.W R0, @(8, R1) ; COMM8 (0x2000_4028) = checksum
    put16(&mut rom, 0x14, 0x8114);
    // 0x16: MOV.W @(8, R1), R0 ; wait_comm8_clear: poll COMM8
    put16(&mut rom, 0x16, 0x8514);
    // 0x18: TST R0, R0         ; T = (COMM8 == 0)
    put16(&mut rom, 0x18, 0x2008);
    // 0x1A: BF 0x16            ; spin while COMM8 != 0 (68k clears at $8807D2)
    put16(&mut rom, 0x1A, 0x8BFC);
    // 0x1C: MOV.L @(0x48), R0  ; R0 = 'M_OK' (0x4D5F_4F4B)
    put16(&mut rom, 0x1C, 0xD00A);
    // 0x1E: MOV.L R0, @R1      ; COMM0..2 (0x2000_4020) = 'M_OK'
    put16(&mut rom, 0x1E, 0x2102);
    // 0x20: MOV.L @(0x4C), R0  ; R0 = master_vbr
    put16(&mut rom, 0x20, 0xD00A);
    // 0x22: LDC R0, VBR
    put16(&mut rom, 0x22, 0x402E);
    // 0x24: MOV.L @(0x50), R0  ; R0 = 0x0000_00F0 (IMASK=15)
    put16(&mut rom, 0x24, 0xD00A);
    // 0x26: LDC R0, SR
    put16(&mut rom, 0x26, 0x400E);

    if is_plausible_sh2_entry(entry_pc) {
        // 0x28: MOV.L @(0x54), R2  ; R2 = master_entry_pc
        put16(&mut rom, 0x28, 0xD20A);
        // 0x2A: JMP @R2
        put16(&mut rom, 0x2A, 0x422B);
        // 0x2C: NOP
        put16(&mut rom, 0x2C, 0x0009);
    } else {
        // 0x28: SLEEP; BRA 0x28; NOP
        put16(&mut rom, 0x28, 0x001B);
        put16(&mut rom, 0x2A, 0xAFFD);
        put16(&mut rom, 0x2C, 0x0009);
    }

    // 4-byte aligned literal pool
    let comm8_word = if rom_checksum != 0 {
        rom_checksum
    } else {
        0xFFFF
    };
    put32(&mut rom, 0x40, 0x2000_4020);
    put32(&mut rom, 0x44, u32::from(comm8_word));
    put32(&mut rom, 0x48, 0x4D5F_4F4B); // 'M_OK'
    put32(&mut rom, 0x4C, vbr);
    put32(&mut rom, 0x50, 0x0000_00F0);
    put32(&mut rom, 0x54, entry_pc);

    rom
}

/// Generates a 100% original 128-byte clean-room HLE Slave SH-2 `ICD_MARS` boot ROM image
/// (`0x0000_0000..0x0000_0080`):
/// 1. Waits for Master SH-2 to publish the non-zero checksum in `COMM8` (`0x2000_4028`).
/// 2. Waits for 68k `ICD_MARS` to finish wiping VDP/DRAM/CRAM/PWM (`$880704..$8807D6`) and clear
///    `COMM8` (`$8807D2`) to `0`.
/// 3. Writes `'S_OK'` (`0x535F_4F4B`) to `COMM4..6` (`0x2000_4024`), sets `VBR = vbr` and
///    `SR = 0x0000_00F0`, and jumps to `entry_pc` (or sleeps cleanly when invalid).
pub fn build_hle_icd_mars_slave_boot_rom(
    entry_pc: u32,
    initial_sp: u32,
    vbr: u32,
) -> Vec<u8> {
    let mut rom = vec![0u8; 128];
    let put32 = |buf: &mut [u8], off: usize, val: u32| {
        buf[off..off + 4].copy_from_slice(&val.to_be_bytes());
    };
    let put16 = |buf: &mut [u8], off: usize, val: u16| {
        buf[off..off + 2].copy_from_slice(&val.to_be_bytes());
    };

    // SH-2 Power-On & Manual Reset vectors
    put32(&mut rom, 0x00, 0x0000_0010);
    put32(&mut rom, 0x04, initial_sp);
    put32(&mut rom, 0x08, 0x0000_0010);
    put32(&mut rom, 0x0C, initial_sp);

    // 0x10: MOV.L @(0x40), R1  ; R1 = 0x2000_4020 (COMM0 base)
    put16(&mut rom, 0x10, 0xD10B);
    // Phase 1: wait until Master writes non-zero checksum to COMM8
    // 0x12: MOV.W @(8, R1), R0 ; poll COMM8
    put16(&mut rom, 0x12, 0x8514);
    // 0x14: TST R0, R0         ; T = (COMM8 == 0)
    put16(&mut rom, 0x14, 0x2008);
    // 0x16: BT 0x12            ; spin while COMM8 == 0
    put16(&mut rom, 0x16, 0x89FC);
    // Phase 2: wait until 68k clears COMM8 at $8807D2
    // 0x18: MOV.W @(8, R1), R0 ; poll COMM8
    put16(&mut rom, 0x18, 0x8514);
    // 0x1A: TST R0, R0         ; T = (COMM8 == 0)
    put16(&mut rom, 0x1A, 0x2008);
    // 0x1C: BF 0x18            ; spin while COMM8 != 0
    put16(&mut rom, 0x1C, 0x8BFC);
    // 0x1E: MOV.L @(0x44), R0  ; R0 = 'S_OK' (0x535F_4F4B)
    put16(&mut rom, 0x1E, 0xD009);
    // 0x20: MOV.L R0, @(4, R1) ; COMM4..6 (0x2000_4024) = 'S_OK'
    put16(&mut rom, 0x20, 0x1101);
    // 0x22: MOV.L @(0x48), R0  ; R0 = slave_vbr
    put16(&mut rom, 0x22, 0xD009);
    // 0x24: LDC R0, VBR
    put16(&mut rom, 0x24, 0x402E);
    // 0x26: MOV.L @(0x4C), R0  ; R0 = 0x0000_00F0 (IMASK=15)
    put16(&mut rom, 0x26, 0xD009);
    // 0x28: LDC R0, SR
    put16(&mut rom, 0x28, 0x400E);

    if is_plausible_sh2_entry(entry_pc) {
        // 0x2A: MOV.L @(0x50), R2  ; R2 = slave_entry_pc
        put16(&mut rom, 0x2A, 0xD209);
        // 0x2C: JMP @R2
        put16(&mut rom, 0x2C, 0x422B);
        // 0x2E: NOP
        put16(&mut rom, 0x2E, 0x0009);
    } else {
        // 0x2A: SLEEP; BRA 0x2A; NOP
        put16(&mut rom, 0x2A, 0x001B);
        put16(&mut rom, 0x2C, 0xAFFD);
        put16(&mut rom, 0x2E, 0x0009);
    }

    // 4-byte aligned literal pool
    put32(&mut rom, 0x40, 0x2000_4020);
    put32(&mut rom, 0x44, 0x535F_4F4B); // 'S_OK'
    put32(&mut rom, 0x48, vbr);
    put32(&mut rom, 0x4C, 0x0000_00F0);
    put32(&mut rom, 0x50, entry_pc);

    rom
}

/// Optional local BYO Boot ROMs (`32x-g`, `32x-m`, `32x-s`) + synthesized clean-room HLE SH-2
/// boot stubs.
#[derive(Clone, Debug, Default)]
pub struct BootRomSet {
    /// Optional BYO 256-byte 68000 Genesis adapter boot ROM (`32x-g`).
    pub byo_g: Option<Vec<u8>>,
    /// Optional BYO 2 KiB Master SH-2 boot ROM (`32x-m`).
    pub byo_m: Option<Vec<u8>>,
    /// Optional BYO 1 KiB Slave SH-2 boot ROM (`32x-s`).
    pub byo_s: Option<Vec<u8>>,
    /// Clean-room HLE Master SH-2 boot trampoline (`0x0000_0000..0x0000_0080`).
    pub hle_m: Vec<u8>,
    /// Clean-room HLE Slave SH-2 boot trampoline (`0x0000_0000..0x0000_0080`).
    pub hle_s: Vec<u8>,
}

impl BootRomSet {
    pub fn new() -> Self {
        Self {
            byo_g: None,
            byo_m: None,
            byo_s: None,
            hle_m: build_hle_sh2_boot_rom(0, HLE_MASTER_INITIAL_SP, 0),
            hle_s: build_hle_sh2_boot_rom(0, HLE_SLAVE_INITIAL_SP, 0),
        }
    }

    /// Rebuilds the clean-room HLE Master & Slave SH-2 boot stubs from a parsed [`MarsHeader`].
    pub fn rebuild_hle_from_header(&mut self, hdr: &MarsHeader) {
        if hdr.has_icd_mars {
            self.hle_m = build_hle_icd_mars_master_boot_rom(
                hdr.master_entry_pc,
                HLE_MASTER_INITIAL_SP,
                hdr.master_vbr,
                hdr.rom_checksum,
            );
            self.hle_s = build_hle_icd_mars_slave_boot_rom(
                hdr.slave_entry_pc,
                HLE_SLAVE_INITIAL_SP,
                hdr.slave_vbr,
            );
        } else {
            self.hle_m =
                build_hle_sh2_boot_rom(hdr.master_entry_pc, HLE_MASTER_INITIAL_SP, hdr.master_vbr);
            self.hle_s =
                build_hle_sh2_boot_rom(hdr.slave_entry_pc, HLE_SLAVE_INITIAL_SP, hdr.slave_vbr);
        }
    }

    /// Mounts and strictly validates an optional local BYO boot ROM slot (`32x-g`, `32x-m`, `32x-s`).
    pub fn mount(&mut self, slot_id: &str, bytes: Vec<u8>) -> Result<(), CoreError> {
        if slot_id.eq_ignore_ascii_case(firmware_ids::BOOT_G) {
            if bytes.len() != SEGA32X_BOOT_G_BYTES {
                return Err(CoreError::InvalidMedia(format!(
                    "Invalid 32X 68k Boot ROM ('32x-g') size: got {} B, expected {} B",
                    bytes.len(),
                    SEGA32X_BOOT_G_BYTES
                )));
            }
            self.byo_g = Some(bytes);
            Ok(())
        } else if slot_id.eq_ignore_ascii_case(firmware_ids::BOOT_M) {
            if bytes.len() != SEGA32X_BOOT_M_BYTES {
                return Err(CoreError::InvalidMedia(format!(
                    "Invalid 32X Master SH-2 Boot ROM ('32x-m') size: got {} B, expected {} B",
                    bytes.len(),
                    SEGA32X_BOOT_M_BYTES
                )));
            }
            self.byo_m = Some(bytes);
            Ok(())
        } else if slot_id.eq_ignore_ascii_case(firmware_ids::BOOT_S) {
            if bytes.len() != SEGA32X_BOOT_S_BYTES {
                return Err(CoreError::InvalidMedia(format!(
                    "Invalid 32X Slave SH-2 Boot ROM ('32x-s') size: got {} B, expected {} B",
                    bytes.len(),
                    SEGA32X_BOOT_S_BYTES
                )));
            }
            self.byo_s = Some(bytes);
            Ok(())
        } else {
            Err(CoreError::InvalidMedia(format!(
                "unknown Sega 32X firmware slot '{slot_id}' (expected '32x-g', '32x-m', or '32x-s')"
            )))
        }
    }

    /// Unmounts an optional BYO boot ROM slot, reverting cleanly to HLE boot.
    pub fn clear(&mut self, slot_id: &str) -> Result<(), CoreError> {
        if slot_id.eq_ignore_ascii_case(firmware_ids::BOOT_G) {
            self.byo_g = None;
            Ok(())
        } else if slot_id.eq_ignore_ascii_case(firmware_ids::BOOT_M) {
            self.byo_m = None;
            Ok(())
        } else if slot_id.eq_ignore_ascii_case(firmware_ids::BOOT_S) {
            self.byo_s = None;
            Ok(())
        } else {
            Err(CoreError::InvalidState(format!(
                "unknown Sega 32X firmware slot '{slot_id}'"
            )))
        }
    }

    #[inline]
    pub fn has_byo_g(&self) -> bool {
        self.byo_g.is_some()
    }

    #[inline]
    pub fn has_byo_m(&self) -> bool {
        self.byo_m.is_some()
    }

    #[inline]
    pub fn has_byo_s(&self) -> bool {
        self.byo_s.is_some()
    }

    #[inline]
    pub fn active_sh2_rom(&self, is_slave: bool) -> &[u8] {
        if is_slave {
            self.byo_s.as_deref().unwrap_or(&self.hle_s)
        } else {
            self.byo_m.as_deref().unwrap_or(&self.hle_m)
        }
    }

    #[inline]
    pub fn read_sh2_rom8(&self, is_slave: bool, off: u32) -> u8 {
        let rom = self.active_sh2_rom(is_slave);
        if rom.is_empty() {
            return 0;
        }
        rom[(off as usize) % rom.len()]
    }

    #[inline]
    pub fn read_sh2_rom16(&self, is_slave: bool, off: u32) -> u16 {
        let rom = self.active_sh2_rom(is_slave);
        if rom.len() < 2 {
            return 0;
        }
        let idx = ((off as usize) & !1) % rom.len();
        let next = (idx + 1) % rom.len();
        u16::from_be_bytes([rom[idx], rom[next]])
    }

    #[inline]
    pub fn read_sh2_rom32(&self, is_slave: bool, off: u32) -> u32 {
        let hi = u32::from(self.read_sh2_rom16(is_slave, off));
        let lo = u32::from(self.read_sh2_rom16(is_slave, off.wrapping_add(2)));
        (hi << 16) | lo
    }
}
