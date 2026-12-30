// SPDX-License-Identifier: MIT
//! Clean-room Sega Dreamcast HLE BIOS, Flash ROM synthesizer, Procedural Bitmap Font, and
//! documented Syscall Trap Handlers (`SYSINFO`, `FONT`, `FLASHROM`, `GDROM`, `MISC`/`MEMINFO`).
//!
//! **Zero proprietary BIOS bytes, font ROMs, or cryptographic keys.**
//! Optional local user-supplied BYO `dc-bios` (`2 MiB`) and `dc-flash` (`128 KiB`) override
//! this clean-room implementation seamlessly.

use serde::{Deserialize, Serialize};
use wasmulator_cpu_sh4::{sr_bit, CpuSh4};

use crate::bus::DcBus;
use crate::profile::{DcRegion, DC_BIOS_BYTES, DC_FLASH_BYTES, DC_MAIN_RAM_BYTES};

/// Base physical MMIO address for internal clean-room HLE BIOS syscall triggers (inside unused
/// Holly aperture `0x005F_6E00..=0x005F_6E3F`, recognized as MMIO by SH-4 Stage 1/2A/2B JITs).
pub const HLE_SYSCALL_MMIO_BASE: u32 = 0x005F_6E00;
pub const HLE_SYSCALL_MMIO_END: u32 = 0x005F_6E3F;

/// Clean-room HLE BIOS syscall vector IDs matching the trampoline table at `0x0000_1000 + id*16`.
pub mod syscall_id {
    pub const SYSINFO: u8 = 0;
    pub const FONT: u8 = 1;
    pub const FLASHROM: u8 = 2;
    pub const GDROM: u8 = 3;
    pub const MISC: u8 = 4;
    pub const SYSTEM: u8 = 5;
}

/// Physical offset in clean-room HLE BIOS ROM where the procedural 12×24 / 8×16 ASCII font starts.
pub const HLE_FONT_ROM_OFFSET: usize = 0x0010_0000;
/// SH-4 P2 uncached address returned by `FONT_ADDRESS` (`0xA010_0000`).
pub const HLE_FONT_VADDR: u32 = 0xA000_0000 | (HLE_FONT_ROM_OFFSET as u32);
/// Default Dreamcast boot executable address in P1 Main RAM (`0x8C01_0000`).
pub const DC_BOOT_ENTRY_PC: u32 = 0x8C01_0000;
/// Default Dreamcast initial Stack Pointer in P1 Main RAM (`0x8CFF_F000`).
pub const DC_BOOT_INITIAL_SP: u32 = 0x8CFF_F000;

/// Dreamcast Flash ROM 5-partition layout `(start_offset, size_bytes)`.
pub const FLASH_PARTITIONS: [(u32, u32); 5] = [
    (0x00000, 0x1A000), // Partition 0: Factory reserved (104 KiB)
    (0x1A000, 0x02000), // Partition 1: Factory CID / region / broadcast (8 KiB)
    (0x1C000, 0x04000), // Partition 2: User settings (16 KiB)
    (0x18000, 0x02000), // Partition 3: Extended settings (8 KiB)
    (0x10000, 0x08000), // Partition 4: Network / ISP settings (32 KiB)
];

/// Guest-only serializable state of the clean-room HLE BIOS syscall dispatcher.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct HleBiosState {
    pub font_locked: bool,
    pub last_gdrom_transferred: u32,
    pub last_gdrom_cmd: u32,
    pub syscalls_handled: u64,
}

impl HleBiosState {
    pub fn reset(&mut self) {
        self.font_locked = false;
        self.last_gdrom_transferred = 0;
        self.last_gdrom_cmd = 0;
        self.syscalls_handled = 0;
    }
}

/// Synthesizes a clean-room `2 MiB` HLE BIOS ROM image containing:
/// - Reset vector stub at `0x0000_0000` (clean infinite `SLEEP` / return loop if entered directly)
/// - 6 JIT-safe SH-4 syscall trampolines at `0x0000_1000 + id * 16`
/// - Procedural clean-room 12×24 / 8×16 ASCII bitmap font glyphs at `0x0010_0000`
pub fn build_clean_room_hle_bios_rom() -> Vec<u8> {
    let mut rom = vec![0u8; DC_BIOS_BYTES];

    // Put safe reset stub at 0x0000_0000: `SLEEP; BRA -2; NOP`
    let put16 = |buf: &mut [u8], off: usize, w: u16| {
        buf[off..off + 2].copy_from_slice(&w.to_le_bytes());
    };
    let put32 = |buf: &mut [u8], off: usize, w: u32| {
        buf[off..off + 4].copy_from_slice(&w.to_le_bytes());
    };
    put16(&mut rom, 0x0000, 0x001B); // SLEEP
    put16(&mut rom, 0x0002, 0xAFFD); // BRA -6 (back to 0x0000)
    put16(&mut rom, 0x0004, 0x0009); // NOP

    // Install 6 JIT-safe syscall trampolines at `0x0000_1000 + id * 16`:
    //   +0: MOV.L @(4, PC), R0   (0xD001) -> loads `0xA05F_6E00 + id * 4`
    //   +2: MOV.L R0, @R0        (0x2002) -> MMIO write triggers HLE yield (exits JIT block!)
    //   +4: RTS                  (0x000B) -> returns to caller PR with R0 = syscall result
    //   +6: NOP                  (0x0009)
    //   +8: .long 0xA05F_6E00 + id * 4
    for id in 0u32..6 {
        let base = 0x1000 + (id as usize) * 16;
        let mmio_addr = 0xA000_0000 | (HLE_SYSCALL_MMIO_BASE + id * 4);
        put16(&mut rom, base, 0xD001);
        put16(&mut rom, base + 2, 0x2002);
        put16(&mut rom, base + 4, 0x000B);
        put16(&mut rom, base + 6, 0x0009);
        put32(&mut rom, base + 8, mmio_addr);
    }

    // Populate clean-room procedural 12×24 (36 bytes/glyph) ASCII bitmap font at 0x0010_0000.
    // Generates deterministic readable stroke patterns for printable ASCII 0x20..=0x7E
    // without using any external or copyrighted font data.
    for code in 0x20u8..=0x7Eu8 {
        let glyph_idx = usize::from(code - 0x20);
        let glyph_off = HLE_FONT_ROM_OFFSET + glyph_idx * 36;
        let pattern = build_procedural_ascii_glyph_8x8(code);
        for (row, &bits) in pattern.iter().enumerate() {
            // Scale 8×8 glyph cleanly onto 12×24 cell (24 rows × 12 bits = 36 bytes = 1.5 B/row).
            for dup in 0..2 {
                let y = 4 + row * 2 + dup;
                let bit_pos = y * 12;
                for col in 0..8 {
                    if (bits & (0x80 >> col)) != 0 {
                        let bidx = bit_pos + 2 + col;
                        let byte_off = glyph_off + (bidx >> 3);
                        if byte_off < rom.len() {
                            rom[byte_off] |= 0x80u8 >> (bidx & 7);
                        }
                    }
                }
            }
        }
    }

    rom
}

/// Clean-room minimal 8×8 procedural glyph generator for all 95 printable ASCII characters
/// (`0x20..=0x7E`, zero external or copyrighted font data).
fn build_procedural_ascii_glyph_8x8(ch: u8) -> [u8; 8] {
    match ch {
        b' ' => [0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00],
        b'!' => [0x18, 0x18, 0x18, 0x18, 0x18, 0x00, 0x18, 0x00],
        b'"' => [0x66, 0x66, 0x24, 0x00, 0x00, 0x00, 0x00, 0x00],
        b'#' => [0x24, 0x7E, 0x24, 0x24, 0x7E, 0x24, 0x00, 0x00],
        b'$' => [0x18, 0x3E, 0x60, 0x3C, 0x06, 0x7C, 0x18, 0x00],
        b'%' => [0x62, 0x64, 0x08, 0x10, 0x26, 0x46, 0x00, 0x00],
        b'&' => [0x38, 0x6C, 0x38, 0x6E, 0x6C, 0x6C, 0x3A, 0x00],
        b'\'' => [0x18, 0x18, 0x30, 0x00, 0x00, 0x00, 0x00, 0x00],
        b'(' => [0x0C, 0x18, 0x30, 0x30, 0x30, 0x18, 0x0C, 0x00],
        b')' => [0x30, 0x18, 0x0C, 0x0C, 0x0C, 0x18, 0x30, 0x00],
        b'*' => [0x00, 0x66, 0x3C, 0xFF, 0x3C, 0x66, 0x00, 0x00],
        b'+' => [0x00, 0x18, 0x18, 0x7E, 0x18, 0x18, 0x00, 0x00],
        b',' => [0x00, 0x00, 0x00, 0x00, 0x18, 0x18, 0x30, 0x00],
        b'-' => [0x00, 0x00, 0x00, 0x7E, 0x00, 0x00, 0x00, 0x00],
        b'.' => [0x00, 0x00, 0x00, 0x00, 0x00, 0x18, 0x18, 0x00],
        b'/' => [0x02, 0x06, 0x0C, 0x18, 0x30, 0x60, 0x40, 0x00],
        b'0' => [0x3C, 0x66, 0x6E, 0x76, 0x66, 0x66, 0x3C, 0x00],
        b'1' => [0x18, 0x38, 0x18, 0x18, 0x18, 0x18, 0x7E, 0x00],
        b'2' => [0x3C, 0x66, 0x06, 0x1C, 0x30, 0x60, 0x7E, 0x00],
        b'3' => [0x3C, 0x66, 0x06, 0x1C, 0x06, 0x66, 0x3C, 0x00],
        b'4' => [0x0C, 0x1C, 0x3C, 0x6C, 0x7E, 0x0C, 0x0C, 0x00],
        b'5' => [0x7E, 0x60, 0x7C, 0x06, 0x06, 0x66, 0x3C, 0x00],
        b'6' => [0x3C, 0x60, 0x7C, 0x66, 0x66, 0x66, 0x3C, 0x00],
        b'7' => [0x7E, 0x06, 0x0C, 0x18, 0x30, 0x30, 0x30, 0x00],
        b'8' => [0x3C, 0x66, 0x66, 0x3C, 0x66, 0x66, 0x3C, 0x00],
        b'9' => [0x3C, 0x66, 0x66, 0x3E, 0x06, 0x0C, 0x38, 0x00],
        b':' => [0x00, 0x18, 0x18, 0x00, 0x18, 0x18, 0x00, 0x00],
        b';' => [0x00, 0x18, 0x18, 0x00, 0x18, 0x18, 0x30, 0x00],
        b'<' => [0x06, 0x0C, 0x18, 0x30, 0x18, 0x0C, 0x06, 0x00],
        b'=' => [0x00, 0x00, 0x7E, 0x00, 0x7E, 0x00, 0x00, 0x00],
        b'>' => [0x60, 0x30, 0x18, 0x0C, 0x18, 0x30, 0x60, 0x00],
        b'?' => [0x3C, 0x66, 0x06, 0x1C, 0x18, 0x00, 0x18, 0x00],
        b'@' => [0x3C, 0x66, 0x6E, 0x6A, 0x6E, 0x60, 0x3C, 0x00],
        b'A' => [0x18, 0x3C, 0x66, 0x66, 0x7E, 0x66, 0x66, 0x00],
        b'B' => [0x7C, 0x66, 0x66, 0x7C, 0x66, 0x66, 0x7C, 0x00],
        b'C' => [0x3C, 0x66, 0x60, 0x60, 0x60, 0x66, 0x3C, 0x00],
        b'D' => [0x78, 0x6C, 0x66, 0x66, 0x66, 0x6C, 0x78, 0x00],
        b'E' => [0x7E, 0x60, 0x60, 0x7C, 0x60, 0x60, 0x7E, 0x00],
        b'F' => [0x7E, 0x60, 0x60, 0x7C, 0x60, 0x60, 0x60, 0x00],
        b'G' => [0x3C, 0x66, 0x60, 0x6E, 0x66, 0x66, 0x3E, 0x00],
        b'H' => [0x66, 0x66, 0x66, 0x7E, 0x66, 0x66, 0x66, 0x00],
        b'I' => [0x3C, 0x18, 0x18, 0x18, 0x18, 0x18, 0x3C, 0x00],
        b'J' => [0x1E, 0x0C, 0x0C, 0x0C, 0x6C, 0x6C, 0x38, 0x00],
        b'K' => [0x66, 0x6C, 0x78, 0x70, 0x78, 0x6C, 0x66, 0x00],
        b'L' => [0x60, 0x60, 0x60, 0x60, 0x60, 0x60, 0x7E, 0x00],
        b'M' => [0x63, 0x77, 0x7F, 0x6B, 0x63, 0x63, 0x63, 0x00],
        b'N' => [0x66, 0x76, 0x7E, 0x7E, 0x6E, 0x66, 0x66, 0x00],
        b'O' => [0x3C, 0x66, 0x66, 0x66, 0x66, 0x66, 0x3C, 0x00],
        b'P' => [0x7C, 0x66, 0x66, 0x7C, 0x60, 0x60, 0x60, 0x00],
        b'Q' => [0x3C, 0x66, 0x66, 0x66, 0x6A, 0x6C, 0x36, 0x00],
        b'R' => [0x7C, 0x66, 0x66, 0x7C, 0x6C, 0x66, 0x66, 0x00],
        b'S' => [0x3C, 0x66, 0x60, 0x3C, 0x06, 0x66, 0x3C, 0x00],
        b'T' => [0x7E, 0x18, 0x18, 0x18, 0x18, 0x18, 0x18, 0x00],
        b'U' => [0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x3C, 0x00],
        b'V' => [0x66, 0x66, 0x66, 0x66, 0x66, 0x3C, 0x18, 0x00],
        b'W' => [0x63, 0x63, 0x63, 0x6B, 0x7F, 0x77, 0x63, 0x00],
        b'X' => [0x66, 0x66, 0x3C, 0x18, 0x3C, 0x66, 0x66, 0x00],
        b'Y' => [0x66, 0x66, 0x66, 0x3C, 0x18, 0x18, 0x18, 0x00],
        b'Z' => [0x7E, 0x06, 0x0C, 0x18, 0x30, 0x60, 0x7E, 0x00],
        b'[' => [0x3C, 0x30, 0x30, 0x30, 0x30, 0x30, 0x3C, 0x00],
        b'\\' => [0x40, 0x60, 0x30, 0x18, 0x0C, 0x06, 0x02, 0x00],
        b']' => [0x3C, 0x0C, 0x0C, 0x0C, 0x0C, 0x0C, 0x3C, 0x00],
        b'^' => [0x18, 0x3C, 0x66, 0x00, 0x00, 0x00, 0x00, 0x00],
        b'_' => [0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x7E, 0x00],
        b'`' => [0x30, 0x18, 0x0C, 0x00, 0x00, 0x00, 0x00, 0x00],
        b'a' => [0x00, 0x00, 0x3C, 0x06, 0x3E, 0x66, 0x3E, 0x00],
        b'b' => [0x60, 0x60, 0x7C, 0x66, 0x66, 0x66, 0x7C, 0x00],
        b'c' => [0x00, 0x00, 0x3C, 0x60, 0x60, 0x60, 0x3C, 0x00],
        b'd' => [0x06, 0x06, 0x3E, 0x66, 0x66, 0x66, 0x3E, 0x00],
        b'e' => [0x00, 0x00, 0x3C, 0x66, 0x7E, 0x60, 0x3C, 0x00],
        b'f' => [0x1C, 0x30, 0x7C, 0x30, 0x30, 0x30, 0x30, 0x00],
        b'g' => [0x00, 0x00, 0x3E, 0x66, 0x66, 0x3E, 0x06, 0x3C],
        b'h' => [0x60, 0x60, 0x7C, 0x66, 0x66, 0x66, 0x66, 0x00],
        b'i' => [0x18, 0x00, 0x38, 0x18, 0x18, 0x18, 0x3C, 0x00],
        b'j' => [0x0C, 0x00, 0x1C, 0x0C, 0x0C, 0x0C, 0x6C, 0x38],
        b'k' => [0x60, 0x60, 0x66, 0x6C, 0x78, 0x6C, 0x66, 0x00],
        b'l' => [0x38, 0x18, 0x18, 0x18, 0x18, 0x18, 0x3C, 0x00],
        b'm' => [0x00, 0x00, 0x66, 0x7F, 0x6B, 0x63, 0x63, 0x00],
        b'n' => [0x00, 0x00, 0x7C, 0x66, 0x66, 0x66, 0x66, 0x00],
        b'o' => [0x00, 0x00, 0x3C, 0x66, 0x66, 0x66, 0x3C, 0x00],
        b'p' => [0x00, 0x00, 0x7C, 0x66, 0x66, 0x7C, 0x60, 0x60],
        b'q' => [0x00, 0x00, 0x3E, 0x66, 0x66, 0x3E, 0x06, 0x06],
        b'r' => [0x00, 0x00, 0x5C, 0x66, 0x60, 0x60, 0x60, 0x00],
        b's' => [0x00, 0x00, 0x3E, 0x60, 0x3C, 0x06, 0x7C, 0x00],
        b't' => [0x18, 0x18, 0x7E, 0x18, 0x18, 0x18, 0x0E, 0x00],
        b'u' => [0x00, 0x00, 0x66, 0x66, 0x66, 0x66, 0x3E, 0x00],
        b'v' => [0x00, 0x00, 0x66, 0x66, 0x66, 0x3C, 0x18, 0x00],
        b'w' => [0x00, 0x00, 0x63, 0x63, 0x6B, 0x7F, 0x36, 0x00],
        b'x' => [0x00, 0x00, 0x66, 0x3C, 0x18, 0x3C, 0x66, 0x00],
        b'y' => [0x00, 0x00, 0x66, 0x66, 0x66, 0x3E, 0x06, 0x3C],
        b'z' => [0x00, 0x00, 0x7E, 0x0C, 0x18, 0x30, 0x7E, 0x00],
        b'{' => [0x0E, 0x18, 0x18, 0x70, 0x18, 0x18, 0x0E, 0x00],
        b'|' => [0x18, 0x18, 0x18, 0x00, 0x18, 0x18, 0x18, 0x00],
        b'}' => [0x70, 0x18, 0x18, 0x0E, 0x18, 0x18, 0x70, 0x00],
        b'~' => [0x00, 0x00, 0x32, 0x4C, 0x00, 0x00, 0x00, 0x00],
        _ => [0x7E, 0x42, 0x5A, 0x5A, 0x5A, 0x42, 0x7E, 0x00],
    }
}

/// Synthesizes a clean-room `128 KiB` Dreamcast System Flash ROM (`dc-flash`) with valid
/// region/broadcast/language factory metadata and user partition header.
pub fn build_clean_room_flash_rom(region: DcRegion, detected_pal: bool) -> Vec<u8> {
    let mut flash = vec![0xFFu8; DC_FLASH_BYTES];
    let reg_code = region.flash_region_code(detected_pal);
    let lang_code: u8 = if reg_code == 0 { 0 } else { 1 }; // 0=JP, 1=EN
    let bcast_code: u8 = if reg_code == 2 { 1 } else { 0 }; // 0=NTSC, 1=PAL

    // Partition 1 (`0x1A000`): Factory region / language / broadcast + clean-room console ID
    let p1 = 0x1A000usize;
    flash[p1..p1 + 0x10].fill(0);
    flash[p1] = b'0';
    flash[p1 + 1] = b'0';
    flash[p1 + 2] = b'0' + reg_code;
    flash[p1 + 3] = b'0' + lang_code;
    flash[p1 + 4] = b'0' + bcast_code;
    // Clean-room deterministic console ID (8 bytes at 0x1A056)
    flash[p1 + 0x56..p1 + 0x5E].copy_from_slice(b"WMLTDC16");

    // Partition 2 (`0x1C000`): Clean-room user settings block header
    let p2 = 0x1C000usize;
    let sig = b"KATANA_FLASH____";
    flash[p2..p2 + sig.len()].copy_from_slice(sig);
    flash[p2 + 0x10] = 0x00; // partition id
    flash[p2 + 0x11] = 0x00;
    flash[p2 + 0x40] = 0x05; // system settings block magic
    flash[p2 + 0x41] = 0x00;
    flash[p2 + 0x45] = lang_code;
    flash[p2 + 0x46] = bcast_code;
    flash[p2 + 0x47] = 0x00; // stereo audio

    flash
}

/// Initializes clean-room HLE BIOS RAM vectors (`0x8C00_00B0..=0x8C00_00E0`), clean-room
/// console ID (`0x8C00_0068`), default VBR exception handlers (`0x8C00_0100`/`0x400`/`0x600`),
/// and SH-4 registers for booting `entry_pc`.
pub fn install_hle_bios_boot_env(
    cpu: &mut CpuSh4,
    main_ram: &mut [u8],
    entry_pc: u32,
    region: DcRegion,
    detected_pal: bool,
) {
    let write32 = |ram: &mut [u8], off: usize, val: u32| {
        if off + 4 <= ram.len() {
            ram[off..off + 4].copy_from_slice(&val.to_le_bytes());
        }
    };
    let write16 = |ram: &mut [u8], off: usize, val: u16| {
        if off + 2 <= ram.len() {
            ram[off..off + 2].copy_from_slice(&val.to_le_bytes());
        }
    };

    // Clean-room console ID & region info at 0x8C00_0068..0x8C00_0078
    let reg_code = region.flash_region_code(detected_pal);
    if main_ram.len() >= 0x1000 {
        main_ram[0x68..0x70].copy_from_slice(b"WMLTDC16");
        main_ram[0x70] = reg_code;
        main_ram[0x71] = if reg_code == 0 { 0 } else { 1 };
        main_ram[0x72] = if reg_code == 2 { 1 } else { 0 };
        main_ram[0x73] = 0;
    }

    // Standard Dreamcast BIOS syscall vector pointers (`0x8C00_00B0..=0x8C00_00E0`)
    write32(main_ram, 0x00B0, 0x8000_1000); // SYSINFO
    write32(main_ram, 0x00B4, 0x8000_1010); // FONT
    write32(main_ram, 0x00B8, 0x8000_1020); // FLASHROM
    write32(main_ram, 0x00BC, 0x8000_1030); // GDROM
    write32(main_ram, 0x00C0, 0x8000_1040); // MISC
    write32(main_ram, 0x00E0, 0x8000_1050); // SYSTEM / MEMINFO

    // Default clean-room SH-4 VBR stubs at 0x8C00_0000 (+0x100, +0x400, +0x600): `RTE; NOP`
    // (Guest code / KOS / test workload can freely override VBR or these vectors.)
    for off in [0x0100usize, 0x0400, 0x0600] {
        write16(main_ram, off, 0x002B); // RTE
        write16(main_ram, off + 2, 0x0009); // NOP
    }

    // Configure SH-4 state matching Dreamcast post-BIOS handoff to `1ST_READ.BIN` / ELF:
    cpu.reset();
    cpu.set_pc(entry_pc);
    cpu.set_gpr(15, DC_BOOT_INITIAL_SP);
    cpu.set_vbr(0x8C00_0000);
    // Privileged mode (MD=1), interrupts unblocked (BL=0), bank 0 (RB=0), IMASK=0.
    cpu.set_sr(sr_bit::MD);
    // Enable standard SH-4 FPU defaults (DN=1 flush denormals, PR=0 single precision).
    cpu.fpu_mut().set_fpscr(0x0004_0001);
    // Real Dreamcast BIOS leaves SH-4 DMAC master-enabled in round-robin DDT mode (`0x8201`);
    // KOS `_dma_init` relies on `DMAOR.DME == 1` already being configured before boot!
    cpu.state_mut().periph.dmac.dmaor = 0x8201;
}

/// Dispatches a clean-room HLE BIOS syscall triggered via MMIO trampoline (`0x005F_6E00 + id * 4`).
pub fn handle_syscall(syscall_id: u8, cpu: &mut CpuSh4, bus: &mut DcBus) {
    bus.hle_bios.syscalls_handled = bus.hle_bios.syscalls_handled.wrapping_add(1);
    match syscall_id {
        syscall_id::SYSINFO => handle_sysinfo(cpu, bus),
        syscall_id::FONT => handle_font(cpu, bus),
        syscall_id::FLASHROM => handle_flashrom(cpu, bus),
        syscall_id::GDROM => handle_gdrom(cpu, bus),
        syscall_id::MISC => handle_misc(cpu),
        syscall_id::SYSTEM => handle_system(cpu),
        _ => cpu.set_gpr(0, 0xFFFF_FFFF),
    }
}

fn handle_sysinfo(cpu: &mut CpuSh4, bus: &mut DcBus) {
    let func = cpu.gpr(7);
    match func {
        0 => {
            // SYSINFO_INIT: copy region/ID from Flash Partition 1 into 0x8C00_0068
            let mut id = [0u8; 8];
            id.copy_from_slice(&bus.flash_rom[0x1A056..0x1A05E]);
            bus.write_main_ram_slice(0x0068, &id);
            cpu.set_gpr(0, 0);
        }
        2 => {
            // SYSINFO_ICON: write clean 704-byte placeholder icon to R5 buffer
            let dst = cpu.gpr(5);
            let icon = [0x5Au8; 704];
            write_guest_ram(bus, dst, &icon);
            cpu.set_gpr(0, 0);
        }
        3 => {
            // SYSINFO_ID: return pointer to 8-byte console ID at 0x8C00_0068
            cpu.set_gpr(0, 0x8C00_0068);
        }
        _ => cpu.set_gpr(0, 0),
    }
}

fn handle_font(cpu: &mut CpuSh4, bus: &mut DcBus) {
    let func = cpu.gpr(1);
    match func {
        0 => {
            // FONT_ADDRESS: return P2 address of clean-room procedural 12×24 font table
            cpu.set_gpr(0, HLE_FONT_VADDR);
        }
        1 => {
            // FONT_LOCK
            if bus.hle_bios.font_locked {
                cpu.set_gpr(0, 0xFFFF_FFFF);
            } else {
                bus.hle_bios.font_locked = true;
                cpu.set_gpr(0, 0);
            }
        }
        2 => {
            // FONT_UNLOCK
            bus.hle_bios.font_locked = false;
            cpu.set_gpr(0, 0);
        }
        _ => cpu.set_gpr(0, 0),
    }
}

fn handle_flashrom(cpu: &mut CpuSh4, bus: &mut DcBus) {
    let func = cpu.gpr(7);
    match func {
        0 => {
            // FLASHROM_INFO(partition=R4, out_buf=R5) -> writes [start: u32, size: u32]
            let part = cpu.gpr(4) as usize;
            let dst = cpu.gpr(5);
            if let Some(&(start, size)) = FLASH_PARTITIONS.get(part) {
                let mut out = [0u8; 8];
                out[0..4].copy_from_slice(&start.to_le_bytes());
                out[4..8].copy_from_slice(&size.to_le_bytes());
                write_guest_ram(bus, dst, &out);
                cpu.set_gpr(0, 0);
            } else {
                cpu.set_gpr(0, 0xFFFF_FFFF);
            }
        }
        1 => {
            // FLASHROM_READ(offset=R4, dst=R5, len=R6)
            let off = (cpu.gpr(4) as usize).min(DC_FLASH_BYTES);
            let dst = cpu.gpr(5);
            let len = (cpu.gpr(6) as usize).min(DC_FLASH_BYTES.saturating_sub(off));
            let slice = bus.flash_rom[off..off + len].to_vec();
            write_guest_ram(bus, dst, &slice);
            cpu.set_gpr(0, 0);
        }
        2 => {
            // FLASHROM_WRITE(offset=R4, src=R5, len=R6)
            let off = (cpu.gpr(4) as usize).min(DC_FLASH_BYTES);
            let src = cpu.gpr(5);
            let len = (cpu.gpr(6) as usize).min(DC_FLASH_BYTES.saturating_sub(off));
            let data = read_guest_ram(bus, src, len);
            bus.flash_rom[off..off + len].copy_from_slice(&data);
            cpu.set_gpr(0, 0);
        }
        3 => {
            // FLASHROM_DELETE(offset=R4)
            let off = cpu.gpr(4);
            if let Some(&(start, size)) = FLASH_PARTITIONS.iter().find(|&&(s, _)| s == off) {
                let s = start as usize;
                let e = (s + size as usize).min(DC_FLASH_BYTES);
                bus.flash_rom[s..e].fill(0xFF);
                cpu.set_gpr(0, 0);
            } else {
                cpu.set_gpr(0, 0xFFFF_FFFF);
            }
        }
        _ => cpu.set_gpr(0, 0xFFFF_FFFF),
    }
}

fn handle_gdrom(cpu: &mut CpuSh4, bus: &mut DcBus) {
    let selector = cpu.gpr(6);
    let func = cpu.gpr(7);
    // Dreamcast BIOS `0x8C00_00BC` dispatch convention:
    //   R6 == 0           -> GD-ROM (`GDC`) syscall
    //   R6 == 0xFFFF_FFFF -> MISC syscall (`-1`)
    if selector == 0xFFFF_FFFF {
        handle_misc(cpu);
        return;
    }
    if selector != 0 {
        cpu.set_gpr(0, 0xFFFF_FFFF);
        return;
    }

    match func {
        0 => {
            // GDROM_SEND_COMMAND(cmd=R4, params_ptr=R5)
            let gd_cmd = cpu.gpr(4);
            let param_ptr = cpu.gpr(5);
            bus.hle_bios.last_gdrom_cmd = gd_cmd;
            bus.hle_bios.last_gdrom_transferred = 0;

            match gd_cmd {
                16 | 17 | 28 => {
                    // PIOREAD (16) / DMAREAD (17) / READ (28):
                    // params = [start_fad, sector_count, dst_addr, 0]
                    if bus.gdrom.has_disc() {
                        let p = read_guest_u32_array::<4>(bus, param_ptr);
                        let start_fad = p[0];
                        let count = p[1].min(2048);
                        let dst_addr = p[2];
                        let raw_2352 = bus.gdrom.sector_size == 2352;
                        let data = bus.gdrom.read_sectors_fad(start_fad, count, raw_2352);
                        bus.hle_bios.last_gdrom_transferred = data.len() as u32;
                        write_guest_ram(bus, dst_addr, &data);
                    }
                }
                18 | 19 => {
                    // GETTOC (18) / GETTOC2 (19): params = [area (0=low, 1=high), dst_addr]
                    if bus.gdrom.has_disc() {
                        let p = read_guest_u32_array::<2>(bus, param_ptr);
                        let hd = p[0] != 0;
                        let dst_addr = p[1];
                        let toc = bus.gdrom.build_toc_bytes(hd);
                        bus.hle_bios.last_gdrom_transferred = toc.len() as u32;
                        write_guest_ram(bus, dst_addr, &toc);
                    }
                }
                20 | 21 => {
                    // PLAY (20) / PLAY2 (21): params = [start_fad, end_fad, repeat]
                    if bus.gdrom.has_disc() {
                        let p = read_guest_u32_array::<3>(bus, param_ptr);
                        bus.gdrom.start_cdda(p[0], p[1], (p[2] & 0xFF) as u8);
                    }
                }
                22 => {
                    // PAUSE
                    bus.gdrom.cdda_paused = true;
                }
                23 => {
                    // RELEASE (resume)
                    bus.gdrom.cdda_paused = false;
                }
                24 => {
                    // INIT
                    bus.gdrom.stop_cdda();
                }
                27 => {
                    // SEEK
                    if bus.gdrom.has_disc() {
                        let p = read_guest_u32_array::<1>(bus, param_ptr);
                        bus.gdrom.cdda_current_fad = p[0];
                    }
                }
                33 => {
                    // STOP
                    bus.gdrom.stop_cdda();
                }
                34 if bus.gdrom.has_disc() => {
                    // GETSCD: params = [format, size, dst_addr]
                    let p = read_guest_u32_array::<3>(bus, param_ptr);
                    let req_len = (p[1] as usize).clamp(4, 100);
                    let mut buf = vec![0u8; req_len];
                    if req_len >= 14 {
                        buf[1] = if bus.gdrom.cdda_playing && !bus.gdrom.cdda_paused {
                            0x11
                        } else if bus.gdrom.cdda_paused {
                            0x12
                        } else {
                            0x15
                        };
                        buf[3] = 14;
                        let fad = bus.gdrom.cdda_current_fad;
                        buf[4] = 0x01;
                        buf[5] = 1;
                        buf[6] = 1;
                        buf[8] = ((fad >> 16) & 0xFF) as u8;
                        buf[9] = ((fad >> 8) & 0xFF) as u8;
                        buf[10] = (fad & 0xFF) as u8;
                    }
                    bus.hle_bios.last_gdrom_transferred = buf.len() as u32;
                    write_guest_ram(bus, p[2], &buf);
                }
                35 if bus.gdrom.has_disc() => {
                    // GETSES: params = [session, dst_addr]
                    let p = read_guest_u32_array::<2>(bus, param_ptr);
                    let ses = bus.gdrom.build_session_bytes((p[0] & 0xFF) as u8);
                    bus.hle_bios.last_gdrom_transferred = ses.len() as u32;
                    write_guest_ram(bus, p[1], &ses);
                }
                _ => {}
            }
            // Return request handle `1` (non-zero indicates accepted).
            cpu.set_gpr(0, 1);
        }
        1 => {
            // GDROM_CHECK_COMMAND(req_id=R4, status_ptr=R5) -> 2 (COMPLETED) or -1 (FAILED)
            let status_ptr = cpu.gpr(5);
            let needs_disc = matches!(
                bus.hle_bios.last_gdrom_cmd,
                16 | 17 | 18 | 19 | 20 | 21 | 24 | 27 | 28 | 34 | 35
            );
            if needs_disc && !bus.gdrom.has_disc() {
                if status_ptr != 0 {
                    let mut st = [0u8; 16];
                    // GDC error code 2 = NO_DISC (`ERR_NO_DISC` in KOS)
                    st[0..4].copy_from_slice(&2u32.to_le_bytes());
                    write_guest_ram(bus, status_ptr, &st);
                }
                cpu.set_gpr(0, 0xFFFF_FFFF);
            } else {
                if status_ptr != 0 {
                    let mut st = [0u8; 16];
                    // status[0..1] = 0 (no error), status[2] = bytes transferred
                    st[8..12].copy_from_slice(&bus.hle_bios.last_gdrom_transferred.to_le_bytes());
                    write_guest_ram(bus, status_ptr, &st);
                }
                cpu.set_gpr(0, 2);
            }
        }
        2 | 3 | 5 | 6 => {
            // MAINLOOP (2), INIT (3), ABORT (5), RESET (6)
            cpu.set_gpr(0, 0);
        }
        4 => {
            // GDROM_CHECK_DRIVE(out_ptr=R4) -> writes [drive_status, disc_type]
            let out_ptr = cpu.gpr(4);
            let st: u32 = if !bus.gdrom.has_disc() {
                7 // NODISC
            } else if bus.gdrom.cdda_playing && !bus.gdrom.cdda_paused {
                3 // PLAY
            } else {
                1 // PAUSE / READY
            };
            let disc_type = u32::from(bus.gdrom.disc_format_nibble());
            let mut out = [0u8; 8];
            out[0..4].copy_from_slice(&st.to_le_bytes());
            out[4..8].copy_from_slice(&disc_type.to_le_bytes());
            write_guest_ram(bus, out_ptr, &out);
            cpu.set_gpr(0, 0);
        }
        7 => {
            // GDROM_SECTOR_MODE(params_ptr=R4): [rw, mode, format, sector_size]
            let ptr = cpu.gpr(4);
            let p = read_guest_u32_array::<4>(bus, ptr);
            if p[0] == 0 {
                // Set sector size
                if p[3] == 2048 || p[3] == 2352 {
                    bus.gdrom.sector_size = p[3] as u16;
                }
            } else {
                // Query sector size
                let mut out = [0u8; 16];
                out[12..16].copy_from_slice(&u32::from(bus.gdrom.sector_size).to_le_bytes());
                write_guest_ram(bus, ptr, &out);
            }
            cpu.set_gpr(0, 0);
        }
        _ => cpu.set_gpr(0, 0),
    }
}

fn handle_misc(cpu: &mut CpuSh4) {
    let func = cpu.gpr(7);
    match func {
        2 => {
            // MEMINFO: return top of 16 MiB Main RAM (`0x8D00_0000`)
            cpu.set_gpr(0, 0x8C00_0000 + DC_MAIN_RAM_BYTES as u32);
        }
        _ => cpu.set_gpr(0, 0),
    }
}

fn handle_system(cpu: &mut CpuSh4) {
    let func = cpu.gpr(7);
    match func {
        1 | 2 => {
            // MEMINFO: return top of 16 MiB Main RAM (`0x8D00_0000`)
            cpu.set_gpr(0, 0x8C00_0000 + DC_MAIN_RAM_BYTES as u32);
        }
        _ => cpu.set_gpr(0, 0),
    }
}

fn read_guest_ram(bus: &DcBus, guest_addr: u32, len: usize) -> Vec<u8> {
    let off = (guest_addr & 0x00FF_FFFF) as usize;
    let mut out = vec![0u8; len];
    let mask = bus.main_ram.len() - 1;
    for (i, dst) in out.iter_mut().enumerate() {
        *dst = bus.main_ram[(off.wrapping_add(i)) & mask];
    }
    out
}

fn read_guest_u32_array<const N: usize>(bus: &DcBus, guest_addr: u32) -> [u32; N] {
    let raw = read_guest_ram(bus, guest_addr, N * 4);
    let mut out = [0u32; N];
    for (i, dst) in out.iter_mut().enumerate() {
        let o = i * 4;
        *dst = u32::from_le_bytes([raw[o], raw[o + 1], raw[o + 2], raw[o + 3]]);
    }
    out
}

fn write_guest_ram(bus: &mut DcBus, guest_addr: u32, data: &[u8]) {
    if data.is_empty() {
        return;
    }
    let off = (guest_addr & 0x00FF_FFFF) as usize;
    bus.write_main_ram_slice(off, data);
}
