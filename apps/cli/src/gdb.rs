// SPDX-License-Identifier: MIT
//! Clean-room GDB Remote Serial Protocol (RSP) stub and interactive CLI debugger (`wasmulator debug`).

use std::collections::HashMap;
use std::io::{self, BufRead, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::time::Duration;

use wasmulator_core_api::{
    BreakpointKind, FrameContext, InputFrame, Machine, NullAudioSink, RegisterEntry, ResetKind,
    SystemId,
};
use wasmulator_runtime::CheatEngine;

use crate::cli::{
    collect_all_media_slots, parse_firmware_specs, resolve_bool_override,
    resolve_gb_color_correction, resolve_saturn_pad_mode, resolve_sega32x_pad_mode,
    resolve_system_id, DebugArgs,
};
use crate::error::CliError;
use crate::factory::{
    flush_amiga_persistent_media, flush_c64_persistent_media, flush_dos_persistent_media,
    flush_fmtowns_persistent_media, flush_pc98_persistent_media, flush_x68k_persistent_save,
    mount_launch_assets, parse_cheat_specs, MachineFactory, MachineLaunchConfig,
};
use crate::run::{allocate_framebuffer, allocate_gpu_command_buffer};
use crate::test_suite::read_cpu_memory;

/// Computes the 8-bit modulo-256 GDB RSP checksum over packet payload bytes.
pub fn rsp_checksum(payload: &[u8]) -> u8 {
    payload.iter().fold(0u8, |acc, &b| acc.wrapping_add(b))
}

/// Escapes reserved RSP bytes (`#`, `$`, `}`, `*`) using `}` + `(byte ^ 0x20)`.
pub fn rsp_escape(raw: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(raw.len());
    for &b in raw {
        if matches!(b, b'#' | b'$' | b'}' | b'*') {
            out.push(b'}');
            out.push(b ^ 0x20);
        } else {
            out.push(b);
        }
    }
    out
}

/// Unescapes an RSP payload containing `}` escape sequences.
pub fn rsp_unescape(escaped: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(escaped.len());
    let mut i = 0;
    while i < escaped.len() {
        if escaped[i] == b'}' && i + 1 < escaped.len() {
            out.push(escaped[i + 1] ^ 0x20);
            i += 2;
        } else {
            out.push(escaped[i]);
            i += 1;
        }
    }
    out
}

/// Frames a payload into a wire GDB RSP packet `$<payload>#<xx>`.
pub fn frame_rsp_packet(payload: &[u8]) -> Vec<u8> {
    let escaped = rsp_escape(payload);
    let csum = rsp_checksum(&escaped);
    let mut out = Vec::with_capacity(escaped.len() + 4);
    out.push(b'$');
    out.extend_from_slice(&escaped);
    out.push(b'#');
    out.extend_from_slice(format!("{csum:02x}").as_bytes());
    out
}

/// Parses a single framed RSP packet `$<data>#<xx>` and validates its checksum.
pub fn parse_rsp_packet(wire: &[u8]) -> Result<Vec<u8>, CliError> {
    let start = wire
        .iter()
        .position(|&b| b == b'$')
        .ok_or_else(|| CliError::Gdb(String::from("missing '$' packet start")))?;
    let hash = wire[start + 1..]
        .iter()
        .position(|&b| b == b'#')
        .map(|off| start + 1 + off)
        .ok_or_else(|| CliError::Gdb(String::from("missing '#' packet terminator")))?;
    if hash + 3 > wire.len() {
        return Err(CliError::Gdb(String::from("truncated RSP checksum")));
    }
    let body = &wire[start + 1..hash];
    let csum_str = std::str::from_utf8(&wire[hash + 1..hash + 3])
        .map_err(|_| CliError::Gdb(String::from("non-UTF8 RSP checksum")))?;
    let expected = u8::from_str_radix(csum_str, 16)
        .map_err(|_| CliError::Gdb(format!("invalid RSP checksum '{csum_str}'")))?;
    let actual = rsp_checksum(body);
    if actual != expected {
        return Err(CliError::Gdb(format!(
            "RSP checksum mismatch: expected 0x{expected:02x}, got 0x{actual:02x}"
        )));
    }
    Ok(rsp_unescape(body))
}

fn bytes_to_hex_lower(bytes: &[u8]) -> String {
    let mut s = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        s.push_str(&format!("{b:02x}"));
    }
    s
}

fn hex_to_bytes(hex: &str) -> Result<Vec<u8>, CliError> {
    let trimmed = hex.trim();
    if !trimmed.len().is_multiple_of(2) {
        return Err(CliError::Gdb(String::from("odd-length hex string")));
    }
    let mut out = Vec::with_capacity(trimmed.len() / 2);
    let raw = trimmed.as_bytes();
    for pair in raw.chunks_exact(2) {
        let s = std::str::from_utf8(pair)
            .map_err(|_| CliError::Gdb(String::from("invalid hex utf8")))?;
        let byte = u8::from_str_radix(s, 16)
            .map_err(|_| CliError::Gdb(format!("invalid hex byte '{s}'")))?;
        out.push(byte);
    }
    Ok(out)
}

fn read_cpu_memory_for_cpu(
    inspector: &dyn wasmulator_core_api::DebugInspector,
    cpu_id: u8,
    addr: u32,
    out: &mut [u8],
) -> usize {
    let regions = inspector.memory_regions();
    // Commodore 64 Dual-CPU (MOS 6510 = cpu 0, 1541 6502 = cpu 1) address routing.
    if regions.iter().any(|r| {
        r.name.eq_ignore_ascii_case("drive1541_bus") || r.name.eq_ignore_ascii_case("drive1541_ram")
    }) {
        if cpu_id == 1 {
            if let Some(r) = regions
                .iter()
                .find(|r| r.name.eq_ignore_ascii_case("drive1541_bus"))
            {
                return inspector.read_memory(r.id, addr & 0xFFFF, out);
            }
            if let Some(r) = regions
                .iter()
                .find(|r| r.name.eq_ignore_ascii_case("drive1541_ram"))
            {
                if addr < r.size {
                    return inspector.read_memory(r.id, addr, out);
                }
            }
            return 0;
        }
        if let Some(r) = regions
            .iter()
            .find(|r| r.name.eq_ignore_ascii_case("cpu_bus"))
        {
            return inspector.read_memory(r.id, addr & 0xFFFF, out);
        }
    }
    // Commodore Amiga full 24-bit bus routing (`BUS` region 5 alongside Chip/Fast/Slow RAM).
    if regions
        .iter()
        .any(|r| r.name.eq_ignore_ascii_case("chip_ram"))
    {
        if let Some(r) = regions.iter().find(|r| r.name.eq_ignore_ascii_case("bus")) {
            return inspector.read_memory(r.id, addr & 0x00FF_FFFF, out);
        }
    }
    // Sega Mega-CD Triple-CPU address routing (Main M68k = cpu 0, Sub M68k = cpu 1, Z80 = cpu 2).
    if regions
        .iter()
        .any(|r| r.name.eq_ignore_ascii_case("bus_main_68k"))
    {
        if cpu_id == 2 {
            if let Some(r) = regions
                .iter()
                .find(|r| r.name.eq_ignore_ascii_case("z80_ram"))
            {
                if addr < r.size {
                    return inspector.read_memory(r.id, addr, out);
                }
            }
        }
        let bus_name = if cpu_id == 1 {
            "bus_sub_68k"
        } else {
            "bus_main_68k"
        };
        if let Some(r) = regions
            .iter()
            .find(|r| r.name.eq_ignore_ascii_case(bus_name))
        {
            return inspector.read_memory(r.id, addr & 0x00FF_FFFF, out);
        }
    }
    // Sega Saturn Quad-CPU address routing (Master SH-2, Slave SH-2, SCU DSP, 68EC000 SCSP).
    if regions
        .iter()
        .any(|r| r.name.eq_ignore_ascii_case("wram_h") && r.base_addr == 0x0600_0000)
    {
        if cpu_id == 3 {
            if let Some(scsp) = regions
                .iter()
                .find(|r| r.name.eq_ignore_ascii_case("scsp_ram"))
            {
                if addr < scsp.size {
                    return inspector.read_memory(scsp.id, addr, out);
                }
            }
        }
        let phys = addr & 0x1FFF_FFFF;
        if (0x0600_0000..0x0610_0000).contains(&phys) {
            if let Some(r) = regions
                .iter()
                .find(|r| r.name.eq_ignore_ascii_case("wram_h"))
            {
                return inspector.read_memory(r.id, phys - 0x0600_0000, out);
            }
        }
        if (0x0020_0000..0x0030_0000).contains(&phys) {
            if let Some(r) = regions
                .iter()
                .find(|r| r.name.eq_ignore_ascii_case("wram_l"))
            {
                return inspector.read_memory(r.id, phys - 0x0020_0000, out);
            }
        }
        if (0x05C0_0000..0x05C8_0000).contains(&phys) {
            if let Some(r) = regions
                .iter()
                .find(|r| r.name.eq_ignore_ascii_case("vdp1_vram"))
            {
                return inspector.read_memory(r.id, phys - 0x05C0_0000, out);
            }
        }
        if (0x05E0_0000..0x05E8_0000).contains(&phys) {
            if let Some(r) = regions
                .iter()
                .find(|r| r.name.eq_ignore_ascii_case("vdp2_vram"))
            {
                return inspector.read_memory(r.id, phys - 0x05E0_0000, out);
            }
        }
        if (0x05F0_0000..0x05F0_1000).contains(&phys) {
            if let Some(r) = regions
                .iter()
                .find(|r| r.name.eq_ignore_ascii_case("vdp2_cram"))
            {
                return inspector.read_memory(r.id, phys - 0x05F0_0000, out);
            }
        }
        if (0x05A0_0000..0x05A8_0000).contains(&phys) {
            if let Some(r) = regions
                .iter()
                .find(|r| r.name.eq_ignore_ascii_case("scsp_ram"))
            {
                return inspector.read_memory(r.id, phys - 0x05A0_0000, out);
            }
        }
        if phys < 0x0008_0000 {
            if let Some(r) = regions
                .iter()
                .find(|r| r.name.eq_ignore_ascii_case("bios_rom"))
            {
                return inspector.read_memory(r.id, phys, out);
            }
        }
        if (0x0018_0000..0x0018_8000).contains(&phys) {
            if let Some(r) = regions
                .iter()
                .find(|r| r.name.eq_ignore_ascii_case("bup_int"))
            {
                return inspector.read_memory(r.id, phys - 0x0018_0000, out);
            }
        }
        if (0x0240_0000..0x0280_0000).contains(&phys) {
            if let Some(r) = regions
                .iter()
                .find(|r| r.name.eq_ignore_ascii_case("cart_ram"))
            {
                return inspector.read_memory(r.id, phys - 0x0240_0000, out);
            }
        }
    }
    // Sega 32X Quad-CPU SH-2 address routing (Master SH-2 = cpu 2, Slave SH-2 = cpu 3).
    if matches!(cpu_id, 2 | 3)
        && regions
            .iter()
            .any(|r| r.name.eq_ignore_ascii_case("bus_sh2"))
    {
        let phys = addr & 0x1FFF_FFFF;
        if (0x0600_0000..0x0604_0000).contains(&phys) {
            if let Some(r) = regions
                .iter()
                .find(|r| r.name.eq_ignore_ascii_case("sdram_32x"))
            {
                return inspector.read_memory(r.id, phys - 0x0600_0000, out);
            }
        }
        if (0x0400_0000..0x0402_0000).contains(&phys) {
            if let Some(r) = regions
                .iter()
                .find(|r| r.name.eq_ignore_ascii_case("dram_fb0"))
            {
                return inspector.read_memory(r.id, phys - 0x0400_0000, out);
            }
        }
        if (0x0402_0000..0x0404_0000).contains(&phys) {
            if let Some(r) = regions
                .iter()
                .find(|r| r.name.eq_ignore_ascii_case("dram_fb1"))
            {
                return inspector.read_memory(r.id, phys - 0x0402_0000, out);
            }
        }
        if let Some(r) = regions
            .iter()
            .find(|r| r.name.eq_ignore_ascii_case("bus_sh2"))
        {
            return inspector.read_memory(r.id, phys, out);
        }
    }
    if cpu_id == 1 {
        if regions
            .iter()
            .any(|r| r.name.eq_ignore_ascii_case("sp_dmem"))
        {
            let phys = addr & 0x1FFF_FFFF;
            if addr < 0x1000 || (0x0400_0000..0x0400_1000).contains(&phys) {
                if let Some(r) = regions
                    .iter()
                    .find(|r| r.name.eq_ignore_ascii_case("sp_dmem"))
                {
                    return inspector.read_memory(r.id, addr & 0x0FFF, out);
                }
            }
            if (0x1000..0x2000).contains(&addr) || (0x0400_1000..0x0400_2000).contains(&phys) {
                if let Some(r) = regions
                    .iter()
                    .find(|r| r.name.eq_ignore_ascii_case("sp_imem"))
                {
                    return inspector.read_memory(r.id, addr & 0x0FFF, out);
                }
            }
        }
        if let Some(r) = regions
            .iter()
            .find(|r| r.name.eq_ignore_ascii_case("aica_ram") && r.base_addr == 0x0080_0000)
        {
            if addr < r.size {
                return inspector.read_memory(r.id, addr, out);
            }
        }
        if let Some(r) = regions
            .iter()
            .find(|r| r.name.eq_ignore_ascii_case("z80_ram") && r.base_addr == 0x0000_7000)
        {
            if addr < r.size {
                return inspector.read_memory(r.id, addr, out);
            }
        }
        if let Some(r) = regions.iter().find(|r| {
            (r.name.eq_ignore_ascii_case("arm7_bus")
                || r.name.eq_ignore_ascii_case("sub_ram")
                || r.name.eq_ignore_ascii_case("z80_ram"))
                && addr >= r.base_addr
                && addr < r.base_addr.saturating_add(r.size)
        }) {
            return inspector.read_memory(r.id, addr - r.base_addr, out);
        }
    }
    read_cpu_memory(inspector, addr, out)
}

fn write_cpu_memory_for_cpu(
    inspector: &mut dyn wasmulator_core_api::DebugInspector,
    cpu_id: u8,
    addr: u32,
    data: &[u8],
) -> usize {
    let regions = inspector.memory_regions();
    // Commodore 64 Dual-CPU (MOS 6510 = cpu 0, 1541 6502 = cpu 1) write routing.
    if regions.iter().any(|r| {
        r.name.eq_ignore_ascii_case("drive1541_bus") || r.name.eq_ignore_ascii_case("drive1541_ram")
    }) {
        if cpu_id == 1 {
            if let Some(r) = regions
                .iter()
                .find(|r| r.name.eq_ignore_ascii_case("drive1541_bus"))
            {
                return inspector.write_memory(r.id, addr & 0xFFFF, data);
            }
            if let Some(r) = regions
                .iter()
                .find(|r| r.name.eq_ignore_ascii_case("drive1541_ram"))
            {
                if addr < r.size {
                    return inspector.write_memory(r.id, addr, data);
                }
            }
            return 0;
        }
        if let Some(r) = regions
            .iter()
            .find(|r| r.name.eq_ignore_ascii_case("cpu_bus"))
        {
            return inspector.write_memory(r.id, addr & 0xFFFF, data);
        }
        return 0;
    }
    // Commodore Amiga full 24-bit bus write routing.
    if regions
        .iter()
        .any(|r| r.name.eq_ignore_ascii_case("chip_ram"))
    {
        if let Some(r) = regions.iter().find(|r| r.name.eq_ignore_ascii_case("bus")) {
            return inspector.write_memory(r.id, addr & 0x00FF_FFFF, data);
        }
        return 0;
    }
    // Sega Mega-CD Triple-CPU write routing (Main M68k = cpu 0, Sub M68k = cpu 1, Z80 = cpu 2).
    if regions
        .iter()
        .any(|r| r.name.eq_ignore_ascii_case("bus_main_68k"))
    {
        if cpu_id == 2 {
            if let Some(r) = regions
                .iter()
                .find(|r| r.name.eq_ignore_ascii_case("z80_ram"))
            {
                if addr < r.size {
                    return inspector.write_memory(r.id, addr, data);
                }
            }
        }
        let bus_name = if cpu_id == 1 {
            "bus_sub_68k"
        } else {
            "bus_main_68k"
        };
        if let Some(r) = regions
            .iter()
            .find(|r| r.name.eq_ignore_ascii_case(bus_name))
        {
            return inspector.write_memory(r.id, addr & 0x00FF_FFFF, data);
        }
        return 0;
    }
    if let Some(r) = regions
        .iter()
        .find(|r| r.name.eq_ignore_ascii_case("psp_bus") || r.name.eq_ignore_ascii_case("bus_v810"))
    {
        return inspector.write_memory(r.id, addr, data);
    }
    if let Some(psx_bus) = regions
        .iter()
        .find(|r| r.name.eq_ignore_ascii_case("psx_bus"))
    {
        // Route 2 MiB Main RAM virtual addresses (`0x0000_0000..`, `0x8000_0000..`, `0xA000_0000..`)
        // through region 0 (`MAIN_RAM`) so GDB code patches invalidate R3000A's DecodedBlockCache.
        let phys = addr & 0x1FFF_FFFF;
        if phys < 0x0020_0000 {
            if let Some(ram) = regions
                .iter()
                .find(|r| r.name.eq_ignore_ascii_case("main_ram"))
            {
                return inspector.write_memory(ram.id, phys, data);
            }
        }
        return inspector.write_memory(psx_bus.id, addr, data);
    }
    if let Some(rdram) = regions
        .iter()
        .find(|r| r.name.eq_ignore_ascii_case("rdram") && r.base_addr == 0x8000_0000)
    {
        let phys = addr & 0x1FFF_FFFF;
        if cpu_id == 1 {
            if addr < 0x1000 || (0x0400_0000..0x0400_1000).contains(&phys) {
                if let Some(r) = regions
                    .iter()
                    .find(|r| r.name.eq_ignore_ascii_case("sp_dmem"))
                {
                    return inspector.write_memory(r.id, addr & 0x0FFF, data);
                }
            }
            if (0x1000..0x2000).contains(&addr) || (0x0400_1000..0x0400_2000).contains(&phys) {
                if let Some(r) = regions
                    .iter()
                    .find(|r| r.name.eq_ignore_ascii_case("sp_imem"))
                {
                    return inspector.write_memory(r.id, addr & 0x0FFF, data);
                }
            }
        }
        if phys < rdram.size {
            return inspector.write_memory(rdram.id, phys, data);
        }
        if (0x0400_0000..0x0400_1000).contains(&phys) {
            if let Some(r) = regions
                .iter()
                .find(|r| r.name.eq_ignore_ascii_case("sp_dmem"))
            {
                return inspector.write_memory(r.id, phys - 0x0400_0000, data);
            }
        }
        if (0x0400_1000..0x0400_2000).contains(&phys) {
            if let Some(r) = regions
                .iter()
                .find(|r| r.name.eq_ignore_ascii_case("sp_imem"))
            {
                return inspector.write_memory(r.id, phys - 0x0400_1000, data);
            }
        }
        if (0x1FC0_07C0..0x1FC0_0800).contains(&phys) {
            if let Some(r) = regions
                .iter()
                .find(|r| r.name.eq_ignore_ascii_case("pif_ram"))
            {
                return inspector.write_memory(r.id, phys - 0x1FC0_07C0, data);
            }
        }
        return 0;
    }
    if let Some(dc_ram) = regions
        .iter()
        .find(|r| r.name.eq_ignore_ascii_case("main_ram") && r.base_addr == 0x8C00_0000)
    {
        if cpu_id == 1 {
            if let Some(aica) = regions
                .iter()
                .find(|r| r.name.eq_ignore_ascii_case("aica_ram"))
            {
                if addr < aica.size {
                    return inspector.write_memory(aica.id, addr, data);
                }
            }
        }
        let phys = addr & 0x1FFF_FFFF;
        if (0x0C00_0000..0x0C00_0000 + dc_ram.size).contains(&phys) {
            return inspector.write_memory(dc_ram.id, phys - 0x0C00_0000, data);
        }
        if (0x0400_0000..0x0480_0000).contains(&phys) {
            if let Some(r) = regions
                .iter()
                .find(|r| r.name.eq_ignore_ascii_case("pvr2_vram"))
            {
                return inspector.write_memory(r.id, phys - 0x0400_0000, data);
            }
        }
        if (0x0080_0000..0x00A0_0000).contains(&phys) {
            if let Some(r) = regions
                .iter()
                .find(|r| r.name.eq_ignore_ascii_case("aica_ram"))
            {
                return inspector.write_memory(r.id, phys - 0x0080_0000, data);
            }
        }
        if (0x0020_0000..0x0022_0000).contains(&phys) {
            if let Some(r) = regions
                .iter()
                .find(|r| r.name.eq_ignore_ascii_case("flash_rom"))
            {
                return inspector.write_memory(r.id, phys - 0x0020_0000, data);
            }
        }
        return 0;
    }
    // Sega Saturn Quad-CPU write routing (Master/Slave SH-2, SCU DSP, 68EC000 SCSP).
    if let Some(wram_h) = regions
        .iter()
        .find(|r| r.name.eq_ignore_ascii_case("wram_h") && r.base_addr == 0x0600_0000)
    {
        if cpu_id == 3 {
            if let Some(scsp) = regions
                .iter()
                .find(|r| r.name.eq_ignore_ascii_case("scsp_ram"))
            {
                if addr < scsp.size {
                    return inspector.write_memory(scsp.id, addr, data);
                }
            }
        }
        let phys = addr & 0x1FFF_FFFF;
        if (0x0600_0000..0x0610_0000).contains(&phys) {
            return inspector.write_memory(wram_h.id, phys - 0x0600_0000, data);
        }
        if (0x0020_0000..0x0030_0000).contains(&phys) {
            if let Some(r) = regions
                .iter()
                .find(|r| r.name.eq_ignore_ascii_case("wram_l"))
            {
                return inspector.write_memory(r.id, phys - 0x0020_0000, data);
            }
        }
        if (0x05C0_0000..0x05C8_0000).contains(&phys) {
            if let Some(r) = regions
                .iter()
                .find(|r| r.name.eq_ignore_ascii_case("vdp1_vram"))
            {
                return inspector.write_memory(r.id, phys - 0x05C0_0000, data);
            }
        }
        if (0x05E0_0000..0x05E8_0000).contains(&phys) {
            if let Some(r) = regions
                .iter()
                .find(|r| r.name.eq_ignore_ascii_case("vdp2_vram"))
            {
                return inspector.write_memory(r.id, phys - 0x05E0_0000, data);
            }
        }
        if (0x05F0_0000..0x05F0_1000).contains(&phys) {
            if let Some(r) = regions
                .iter()
                .find(|r| r.name.eq_ignore_ascii_case("vdp2_cram"))
            {
                return inspector.write_memory(r.id, phys - 0x05F0_0000, data);
            }
        }
        if (0x05A0_0000..0x05A8_0000).contains(&phys) {
            if let Some(r) = regions
                .iter()
                .find(|r| r.name.eq_ignore_ascii_case("scsp_ram"))
            {
                return inspector.write_memory(r.id, phys - 0x05A0_0000, data);
            }
        }
        if (0x0018_0000..0x0018_8000).contains(&phys) {
            if let Some(r) = regions
                .iter()
                .find(|r| r.name.eq_ignore_ascii_case("bup_int"))
            {
                return inspector.write_memory(r.id, phys - 0x0018_0000, data);
            }
        }
        if (0x0240_0000..0x0280_0000).contains(&phys) {
            if let Some(r) = regions
                .iter()
                .find(|r| r.name.eq_ignore_ascii_case("cart_ram"))
            {
                return inspector.write_memory(r.id, phys - 0x0240_0000, data);
            }
        }
        return 0;
    }
    // Sega 32X Quad-CPU SH-2 write routing (Master SH-2 = cpu 2, Slave SH-2 = cpu 3).
    if matches!(cpu_id, 2 | 3)
        && regions
            .iter()
            .any(|r| r.name.eq_ignore_ascii_case("bus_sh2"))
    {
        let phys = addr & 0x1FFF_FFFF;
        if (0x0600_0000..0x0604_0000).contains(&phys) {
            if let Some(r) = regions
                .iter()
                .find(|r| r.name.eq_ignore_ascii_case("sdram_32x"))
            {
                return inspector.write_memory(r.id, phys - 0x0600_0000, data);
            }
        }
        if (0x0400_0000..0x0402_0000).contains(&phys) {
            if let Some(r) = regions
                .iter()
                .find(|r| r.name.eq_ignore_ascii_case("dram_fb0"))
            {
                return inspector.write_memory(r.id, phys - 0x0400_0000, data);
            }
        }
        if (0x0402_0000..0x0404_0000).contains(&phys) {
            if let Some(r) = regions
                .iter()
                .find(|r| r.name.eq_ignore_ascii_case("dram_fb1"))
            {
                return inspector.write_memory(r.id, phys - 0x0402_0000, data);
            }
        }
        if (0x0000_4200..0x0000_4400).contains(&phys) {
            if let Some(r) = regions
                .iter()
                .find(|r| r.name.eq_ignore_ascii_case("cram_32x"))
            {
                return inspector.write_memory(r.id, phys - 0x0000_4200, data);
            }
        }
        if let Some(r) = regions
            .iter()
            .find(|r| r.name.eq_ignore_ascii_case("bus_sh2"))
        {
            return inspector.write_memory(r.id, phys, data);
        }
        return 0;
    }
    if cpu_id == 1 {
        if let Some(r) = regions
            .iter()
            .find(|r| r.name.eq_ignore_ascii_case("aica_ram") && r.base_addr == 0x0080_0000)
        {
            if addr < r.size {
                return inspector.write_memory(r.id, addr, data);
            }
        }
        if let Some(r) = regions
            .iter()
            .find(|r| r.name.eq_ignore_ascii_case("z80_ram") && r.base_addr == 0x0000_7000)
        {
            if addr < r.size {
                return inspector.write_memory(r.id, addr, data);
            }
        }
        if let Some(r) = regions.iter().find(|r| {
            (r.name.eq_ignore_ascii_case("arm7_bus")
                || r.name.eq_ignore_ascii_case("sub_ram")
                || r.name.eq_ignore_ascii_case("z80_ram"))
                && addr >= r.base_addr
                && addr < r.base_addr.saturating_add(r.size)
        }) {
            return inspector.write_memory(r.id, addr - r.base_addr, data);
        }
    }
    if let Some(r) = regions.iter().find(|r| {
        let n = r.name.to_ascii_lowercase();
        (n == "cpu"
            || n == "cpu_bus"
            || n == "bus"
            || n == "bus24"
            || n == "bus_24bit"
            || n == "bus_main"
            || n == "bus_68k"
            || n == "phys_bus"
            || n == "arm9_bus"
            || n == "system"
            || n == "slots")
            && addr >= r.base_addr
            && addr < r.base_addr.saturating_add(r.size)
    }) {
        return inspector.write_memory(r.id, addr - r.base_addr, data);
    }
    if let Some(r) = regions
        .iter()
        .find(|r| r.writable && addr >= r.base_addr && addr < r.base_addr.saturating_add(r.size))
    {
        return inspector.write_memory(r.id, addr - r.base_addr, data);
    }
    0
}

/// Canonical GDB Remote Serial Protocol Z80 register mapping (`SystemId::Msx` & `SystemId::Pc88`):
/// twelve 16-bit core/shadow registers in standard GNU GDB Z80 order (`AF..HL'`),
/// followed by 8-bit control registers (`I, R, IM, IFF1, IFF2`) and 16-bit internal `WZ`.
pub const Z80_GDB_REGS: &[(&str, u8)] = &[
    ("AF", 16),
    ("BC", 16),
    ("DE", 16),
    ("HL", 16),
    ("SP", 16),
    ("PC", 16),
    ("IX", 16),
    ("IY", 16),
    ("AF'", 16),
    ("BC'", 16),
    ("DE'", 16),
    ("HL'", 16),
    ("I", 8),
    ("R", 8),
    ("IM", 8),
    ("IFF1", 8),
    ("IFF2", 8),
    ("WZ", 16),
];

/// Canonical GDB Remote Serial Protocol WDC 65C816 register mapping (`SystemId::Snes`):
/// six 16-bit core registers (`A, X, Y, S, D, PC`) followed by four 8-bit bank/status
/// registers (`PBR, DBR, P, E`) = 16 bytes (32 hex chars).
pub const W65816_GDB_REGS: &[(&str, u8)] = &[
    ("A", 16),
    ("X", 16),
    ("Y", 16),
    ("S", 16),
    ("D", 16),
    ("PC", 16),
    ("PBR", 8),
    ("DBR", 8),
    ("P", 8),
    ("E", 8),
];

/// Canonical GDB Remote Serial Protocol ARM32 register mapping (`SystemId::Nds` & `SystemId::Gba`,
/// ARM946E-S / ARM7TDMI): `R0..R12`, `SP` (`R13`), `LR` (`R14`), `PC` (`R15`), and `CPSR` =
/// 17 × 32-bit = 68 bytes (136 hex chars).
pub const ARM32_GDB_REGS: &[(&str, u8)] = &[
    ("R0", 32),
    ("R1", 32),
    ("R2", 32),
    ("R3", 32),
    ("R4", 32),
    ("R5", 32),
    ("R6", 32),
    ("R7", 32),
    ("R8", 32),
    ("R9", 32),
    ("R10", 32),
    ("R11", 32),
    ("R12", 32),
    ("SP", 32),
    ("LR", 32),
    ("PC", 32),
    ("CPSR", 32),
];

/// Canonical GDB Remote Serial Protocol Sharp SM83 register mapping (`SystemId::Gb`):
/// six 16-bit core registers in standard Z80/SM83 order (`AF, BC, DE, HL, SP, PC`) followed by
/// three 8-bit interrupt control registers (`IME, IE, IF`) = 15 bytes (30 hex chars).
pub const SM83_GDB_REGS: &[(&str, u8)] = &[
    ("AF", 16),
    ("BC", 16),
    ("DE", 16),
    ("HL", 16),
    ("SP", 16),
    ("PC", 16),
    ("IME", 8),
    ("IE", 8),
    ("IF", 8),
];

/// Canonical GDB Remote Serial Protocol MIPS32 Allegrex little-endian register mapping (`SystemId::Psp`):
/// 32 GPRs (`r0..r31`), `sr`, `lo`, `hi`, `bad`, `cause`, `pc`, 32 COP1 FPU regs (`f0..f31`),
/// `fcsr`, `fir` = 72 × 32-bit = 288 bytes (576 hex chars).
/// Tuple layout: `(gdb_name, inspector_name, bits)`.
pub const MIPS32_GDB_REGS: &[(&str, &str, u8)] = &[
    ("r0", "$zero", 32),
    ("r1", "$at", 32),
    ("r2", "$v0", 32),
    ("r3", "$v1", 32),
    ("r4", "$a0", 32),
    ("r5", "$a1", 32),
    ("r6", "$a2", 32),
    ("r7", "$a3", 32),
    ("r8", "$t0", 32),
    ("r9", "$t1", 32),
    ("r10", "$t2", 32),
    ("r11", "$t3", 32),
    ("r12", "$t4", 32),
    ("r13", "$t5", 32),
    ("r14", "$t6", 32),
    ("r15", "$t7", 32),
    ("r16", "$s0", 32),
    ("r17", "$s1", 32),
    ("r18", "$s2", 32),
    ("r19", "$s3", 32),
    ("r20", "$s4", 32),
    ("r21", "$s5", 32),
    ("r22", "$s6", 32),
    ("r23", "$s7", 32),
    ("r24", "$t8", 32),
    ("r25", "$t9", 32),
    ("r26", "$k0", 32),
    ("r27", "$k1", 32),
    ("r28", "$gp", 32),
    ("r29", "$sp", 32),
    ("r30", "$fp", 32),
    ("r31", "$ra", 32),
    ("sr", "CP0_STATUS", 32),
    ("lo", "LO", 32),
    ("hi", "HI", 32),
    ("bad", "CP0_BADVADDR", 32),
    ("cause", "CP0_CAUSE", 32),
    ("pc", "PC", 32),
    ("f0", "$f0", 32),
    ("f1", "$f1", 32),
    ("f2", "$f2", 32),
    ("f3", "$f3", 32),
    ("f4", "$f4", 32),
    ("f5", "$f5", 32),
    ("f6", "$f6", 32),
    ("f7", "$f7", 32),
    ("f8", "$f8", 32),
    ("f9", "$f9", 32),
    ("f10", "$f10", 32),
    ("f11", "$f11", 32),
    ("f12", "$f12", 32),
    ("f13", "$f13", 32),
    ("f14", "$f14", 32),
    ("f15", "$f15", 32),
    ("f16", "$f16", 32),
    ("f17", "$f17", 32),
    ("f18", "$f18", 32),
    ("f19", "$f19", 32),
    ("f20", "$f20", 32),
    ("f21", "$f21", 32),
    ("f22", "$f22", 32),
    ("f23", "$f23", 32),
    ("f24", "$f24", 32),
    ("f25", "$f25", 32),
    ("f26", "$f26", 32),
    ("f27", "$f27", 32),
    ("f28", "$f28", 32),
    ("f29", "$f29", 32),
    ("f30", "$f30", 32),
    ("f31", "$f31", 32),
    ("fcsr", "FCR31", 32),
    ("fir", "FCR0", 32),
];

/// Canonical GDB Remote Serial Protocol MIPS I R3000A little-endian register mapping (`SystemId::Psx`):
/// 32 GPRs (`r0..r31`), `sr`, `lo`, `hi`, `bad`, `cause`, `pc` = 38 × 32-bit = 152 bytes (304 hex chars).
/// Tuple layout: `(gdb_name, inspector_name, bits)`.
pub const MIPS_R3000A_GDB_REGS: &[(&str, &str, u8)] = &[
    ("r0", "$zero", 32),
    ("r1", "$at", 32),
    ("r2", "$v0", 32),
    ("r3", "$v1", 32),
    ("r4", "$a0", 32),
    ("r5", "$a1", 32),
    ("r6", "$a2", 32),
    ("r7", "$a3", 32),
    ("r8", "$t0", 32),
    ("r9", "$t1", 32),
    ("r10", "$t2", 32),
    ("r11", "$t3", 32),
    ("r12", "$t4", 32),
    ("r13", "$t5", 32),
    ("r14", "$t6", 32),
    ("r15", "$t7", 32),
    ("r16", "$s0", 32),
    ("r17", "$s1", 32),
    ("r18", "$s2", 32),
    ("r19", "$s3", 32),
    ("r20", "$s4", 32),
    ("r21", "$s5", 32),
    ("r22", "$s6", 32),
    ("r23", "$s7", 32),
    ("r24", "$t8", 32),
    ("r25", "$t9", 32),
    ("r26", "$k0", 32),
    ("r27", "$k1", 32),
    ("r28", "$gp", 32),
    ("r29", "$sp", 32),
    ("r30", "$fp", 32),
    ("r31", "$ra", 32),
    ("sr", "COP0_SR", 32),
    ("lo", "LO", 32),
    ("hi", "HI", 32),
    ("bad", "COP0_BADVADDR", 32),
    ("cause", "COP0_CAUSE", 32),
    ("pc", "PC", 32),
];

/// Canonical GDB Remote Serial Protocol HuC6280 little-endian register mapping (`SystemId::Pce`):
/// 16-bit `PC`, five 8-bit 65C02 core registers (`A, X, Y, SP, P`), eight 8-bit MMU bank registers
/// (`MPR0..MPR7`), and five 8-bit speed/timer/IRQ registers = 20 bytes (40 hex chars).
pub const HUC6280_GDB_REGS: &[(&str, u8)] = &[
    ("PC", 16),
    ("A", 8),
    ("X", 8),
    ("Y", 8),
    ("SP", 8),
    ("P", 8),
    ("MPR0", 8),
    ("MPR1", 8),
    ("MPR2", 8),
    ("MPR3", 8),
    ("MPR4", 8),
    ("MPR5", 8),
    ("MPR6", 8),
    ("MPR7", 8),
    ("SPD", 8),
    ("TMR_CNT", 8),
    ("TMR_RLD", 8),
    ("IRQ_DIS", 8),
    ("IRQ_REQ", 8),
];

/// Canonical GDB Remote Serial Protocol Motorola 68000 / 68030 32-bit big-endian register mapping
/// (`SystemId::Md` cpu 0 & `SystemId::X68k` cpu 0):
/// `d0..d7, a0..a7, sr, pc` = 18 × 32-bit = 72 bytes (144 hex chars).
/// Tuple layout: `(gdb_name, inspector_name, bits)`.
pub const M68K_GDB_REGS: &[(&str, &str, u8)] = &[
    ("d0", "D0", 32),
    ("d1", "D1", 32),
    ("d2", "D2", 32),
    ("d3", "D3", 32),
    ("d4", "D4", 32),
    ("d5", "D5", 32),
    ("d6", "D6", 32),
    ("d7", "D7", 32),
    ("a0", "A0", 32),
    ("a1", "A1", 32),
    ("a2", "A2", 32),
    ("a3", "A3", 32),
    ("a4", "A4", 32),
    ("a5", "A5", 32),
    ("a6", "A6", 32),
    ("a7", "A7", 32),
    ("sr", "SR", 32),
    ("pc", "PC", 32),
];

/// Canonical GDB Remote Serial Protocol x86/i386 16-register little-endian mapping (`SystemId::Pc98`):
/// `eax, ecx, edx, ebx, esp, ebp, esi, edi, eip, eflags, cs, ss, ds, es, fs, gs` =
/// 16 × 32-bit = 64 bytes (128 hex chars).
/// Tuple layout: `(gdb_name, inspector_name, bits)`.
pub const I386_GDB_REGS: &[(&str, &str, u8)] = &[
    ("eax", "EAX", 32),
    ("ecx", "ECX", 32),
    ("edx", "EDX", 32),
    ("ebx", "EBX", 32),
    ("esp", "ESP", 32),
    ("ebp", "EBP", 32),
    ("esi", "ESI", 32),
    ("edi", "EDI", 32),
    ("eip", "EIP", 32),
    ("eflags", "EFLAGS", 32),
    ("cs", "CS", 32),
    ("ss", "SS", 32),
    ("ds", "DS", 32),
    ("es", "ES", 32),
    ("fs", "FS", 32),
    ("gs", "GS", 32),
];

/// Canonical GDB Remote Serial Protocol MIPS64 NEC VR4300i (`mips:4300`) big-endian register
/// mapping (`SystemId::N64`, cpu 0):
/// 32 × 64-bit GPRs (`r0..r31`), 64-bit `sr`/`lo`/`hi`/`bad`/`cause`/`pc`, 32 × 64-bit COP1
/// FPRs (`f0..f31`), and 32-bit `fcsr`/`fir` = 72 registers / 568 bytes (1136 hex chars).
/// Tuple layout: `(gdb_name, inspector_name, bits)`.
pub const MIPS64_GDB_REGS: &[(&str, &str, u8)] = &[
    ("r0", "$zero", 64),
    ("r1", "$at", 64),
    ("r2", "$v0", 64),
    ("r3", "$v1", 64),
    ("r4", "$a0", 64),
    ("r5", "$a1", 64),
    ("r6", "$a2", 64),
    ("r7", "$a3", 64),
    ("r8", "$t0", 64),
    ("r9", "$t1", 64),
    ("r10", "$t2", 64),
    ("r11", "$t3", 64),
    ("r12", "$t4", 64),
    ("r13", "$t5", 64),
    ("r14", "$t6", 64),
    ("r15", "$t7", 64),
    ("r16", "$s0", 64),
    ("r17", "$s1", 64),
    ("r18", "$s2", 64),
    ("r19", "$s3", 64),
    ("r20", "$s4", 64),
    ("r21", "$s5", 64),
    ("r22", "$s6", 64),
    ("r23", "$s7", 64),
    ("r24", "$t8", 64),
    ("r25", "$t9", 64),
    ("r26", "$k0", 64),
    ("r27", "$k1", 64),
    ("r28", "$gp", 64),
    ("r29", "$sp", 64),
    ("r30", "$fp", 64),
    ("r31", "$ra", 64),
    ("sr", "COP0_STATUS", 64),
    ("lo", "LO", 64),
    ("hi", "HI", 64),
    ("bad", "COP0_BADVADDR", 64),
    ("cause", "COP0_CAUSE", 64),
    ("pc", "PC", 64),
    ("f0", "$f0", 64),
    ("f1", "$f1", 64),
    ("f2", "$f2", 64),
    ("f3", "$f3", 64),
    ("f4", "$f4", 64),
    ("f5", "$f5", 64),
    ("f6", "$f6", 64),
    ("f7", "$f7", 64),
    ("f8", "$f8", 64),
    ("f9", "$f9", 64),
    ("f10", "$f10", 64),
    ("f11", "$f11", 64),
    ("f12", "$f12", 64),
    ("f13", "$f13", 64),
    ("f14", "$f14", 64),
    ("f15", "$f15", 64),
    ("f16", "$f16", 64),
    ("f17", "$f17", 64),
    ("f18", "$f18", 64),
    ("f19", "$f19", 64),
    ("f20", "$f20", 64),
    ("f21", "$f21", 64),
    ("f22", "$f22", 64),
    ("f23", "$f23", 64),
    ("f24", "$f24", 64),
    ("f25", "$f25", 64),
    ("f26", "$f26", 64),
    ("f27", "$f27", 64),
    ("f28", "$f28", 64),
    ("f29", "$f29", 64),
    ("f30", "$f30", 64),
    ("f31", "$f31", 64),
    ("fcsr", "FCR31", 32),
    ("fir", "FCR0", 32),
];

/// Canonical GDB Remote Serial Protocol N64 RSP (`SystemId::N64`, cpu 1) 32-bit big-endian
/// scalar register mapping: `r0..r31`, `pc` (`SP_PC`), `status` (`SP_STATUS`) = 34 × 32-bit.
pub const N64_RSP_GDB_REGS: &[(&str, &str, u8)] = &[
    ("r0", "$zero", 32),
    ("r1", "$at", 32),
    ("r2", "$v0", 32),
    ("r3", "$v1", 32),
    ("r4", "$a0", 32),
    ("r5", "$a1", 32),
    ("r6", "$a2", 32),
    ("r7", "$a3", 32),
    ("r8", "$t0", 32),
    ("r9", "$t1", 32),
    ("r10", "$t2", 32),
    ("r11", "$t3", 32),
    ("r12", "$t4", 32),
    ("r13", "$t5", 32),
    ("r14", "$t6", 32),
    ("r15", "$t7", 32),
    ("r16", "$s0", 32),
    ("r17", "$s1", 32),
    ("r18", "$s2", 32),
    ("r19", "$s3", 32),
    ("r20", "$s4", 32),
    ("r21", "$s5", 32),
    ("r22", "$s6", 32),
    ("r23", "$s7", 32),
    ("r24", "$t8", 32),
    ("r25", "$t9", 32),
    ("r26", "$k0", 32),
    ("r27", "$k1", 32),
    ("r28", "$gp", 32),
    ("r29", "$sp", 32),
    ("r30", "$fp", 32),
    ("r31", "$ra", 32),
    ("pc", "SP_PC", 32),
    ("status", "SP_STATUS", 32),
];

/// Canonical GDB Remote Serial Protocol Hitachi SH-4 (`sh4`) little-endian register mapping
/// (`SystemId::Dc`, thread 1 / cpu 0):
/// `R0..R15`, `PC`, `PR`, `GBR`, `VBR`, `MACH`, `MACL`, `SR`, `FPUL`, `FPSCR`, `FR0..FR15`,
/// `XF0..XF15`, `R0_BANK..R7_BANK` = 65 × 32-bit = 260 bytes (520 hex chars).
/// Tuple layout: `(gdb_name, inspector_name, bits)`.
pub const SH4_GDB_REGS: &[(&str, &str, u8)] = &[
    ("r0", "R0", 32),
    ("r1", "R1", 32),
    ("r2", "R2", 32),
    ("r3", "R3", 32),
    ("r4", "R4", 32),
    ("r5", "R5", 32),
    ("r6", "R6", 32),
    ("r7", "R7", 32),
    ("r8", "R8", 32),
    ("r9", "R9", 32),
    ("r10", "R10", 32),
    ("r11", "R11", 32),
    ("r12", "R12", 32),
    ("r13", "R13", 32),
    ("r14", "R14", 32),
    ("r15", "R15", 32),
    ("pc", "PC", 32),
    ("pr", "PR", 32),
    ("gbr", "GBR", 32),
    ("vbr", "VBR", 32),
    ("mach", "MACH", 32),
    ("macl", "MACL", 32),
    ("sr", "SR", 32),
    ("fpul", "FPUL", 32),
    ("fpscr", "FPSCR", 32),
    ("fr0", "FR0", 32),
    ("fr1", "FR1", 32),
    ("fr2", "FR2", 32),
    ("fr3", "FR3", 32),
    ("fr4", "FR4", 32),
    ("fr5", "FR5", 32),
    ("fr6", "FR6", 32),
    ("fr7", "FR7", 32),
    ("fr8", "FR8", 32),
    ("fr9", "FR9", 32),
    ("fr10", "FR10", 32),
    ("fr11", "FR11", 32),
    ("fr12", "FR12", 32),
    ("fr13", "FR13", 32),
    ("fr14", "FR14", 32),
    ("fr15", "FR15", 32),
    ("xf0", "XF0", 32),
    ("xf1", "XF1", 32),
    ("xf2", "XF2", 32),
    ("xf3", "XF3", 32),
    ("xf4", "XF4", 32),
    ("xf5", "XF5", 32),
    ("xf6", "XF6", 32),
    ("xf7", "XF7", 32),
    ("xf8", "XF8", 32),
    ("xf9", "XF9", 32),
    ("xf10", "XF10", 32),
    ("xf11", "XF11", 32),
    ("xf12", "XF12", 32),
    ("xf13", "XF13", 32),
    ("xf14", "XF14", 32),
    ("xf15", "XF15", 32),
    ("r0_bank", "R0_BANK", 32),
    ("r1_bank", "R1_BANK", 32),
    ("r2_bank", "R2_BANK", 32),
    ("r3_bank", "R3_BANK", 32),
    ("r4_bank", "R4_BANK", 32),
    ("r5_bank", "R5_BANK", 32),
    ("r6_bank", "R6_BANK", 32),
    ("r7_bank", "R7_BANK", 32),
];

/// Canonical GDB Remote Serial Protocol Hitachi SH-2 (`sh2`) big-endian register mapping
/// (`SystemId::Saturn` cpu 0/1 & `SystemId::Sega32x` cpu 2/3):
/// `R0..R15`, `PC`, `PR`, `GBR`, `VBR`, `MACH`, `MACL`, `SR` = 23 × 32-bit = 92 bytes (184 hex chars).
/// Tuple layout: `(gdb_name, inspector_name, bits)`.
pub const SH2_GDB_REGS: &[(&str, &str, u8)] = &[
    ("r0", "R0", 32),
    ("r1", "R1", 32),
    ("r2", "R2", 32),
    ("r3", "R3", 32),
    ("r4", "R4", 32),
    ("r5", "R5", 32),
    ("r6", "R6", 32),
    ("r7", "R7", 32),
    ("r8", "R8", 32),
    ("r9", "R9", 32),
    ("r10", "R10", 32),
    ("r11", "R11", 32),
    ("r12", "R12", 32),
    ("r13", "R13", 32),
    ("r14", "R14", 32),
    ("r15", "R15", 32),
    ("pc", "PC", 32),
    ("pr", "PR", 32),
    ("gbr", "GBR", 32),
    ("vbr", "VBR", 32),
    ("mach", "MACH", 32),
    ("macl", "MACL", 32),
    ("sr", "SR", 32),
];

/// Canonical GDB Remote Serial Protocol Sega Saturn SCU DSP (`SystemId::Saturn`, thread 3 / cpu 2)
/// big-endian register mapping: 16 × 32-bit = 64 bytes (128 hex chars).
/// Tuple layout: `(gdb_name, inspector_name, bits)`.
pub const SCU_DSP_GDB_REGS: &[(&str, &str, u8)] = &[
    ("pc", "PC", 32),
    ("top", "TOP", 32),
    ("lop", "LOP", 32),
    ("ct0", "CT0", 32),
    ("ct1", "CT1", 32),
    ("ct2", "CT2", 32),
    ("ct3", "CT3", 32),
    ("rx", "RX", 32),
    ("ry", "RY", 32),
    ("ac_hi", "AC_HI", 32),
    ("ac_lo", "AC_LO", 32),
    ("p_hi", "P_HI", 32),
    ("p_lo", "P_LO", 32),
    ("ra0", "RA0", 32),
    ("wa0", "WA0", 32),
    ("ppaf", "PPAF", 32),
];

/// Canonical GDB Remote Serial Protocol Bandai WonderSwan NEC V30MZ (`SystemId::Ws`) 16-bit x86
/// little-endian register mapping: 14 × 16-bit = 28 bytes (56 hex chars).
/// Tuple layout: `(gdb_name, inspector_name, bits)`.
pub const WS_X86_GDB_REGS: &[(&str, &str, u8)] = &[
    ("ax", "AX", 16),
    ("cx", "CX", 16),
    ("dx", "DX", 16),
    ("bx", "BX", 16),
    ("sp", "SP", 16),
    ("bp", "BP", 16),
    ("si", "SI", 16),
    ("di", "DI", 16),
    ("ip", "IP", 16),
    ("flags", "FLAGS", 16),
    ("cs", "CS", 16),
    ("ss", "SS", 16),
    ("ds", "DS", 16),
    ("es", "ES", 16),
];

/// Canonical GDB Remote Serial Protocol SNK Neo Geo Pocket Toshiba TLCS-900/H (`SystemId::Ngp`,
/// thread 1 / cpu 0) little-endian register mapping: 9 × 32-bit + 1 × 16-bit = 38 bytes (76 hex chars).
/// Tuple layout: `(gdb_name, inspector_name, bits)`.
pub const TLCS900H_GDB_REGS: &[(&str, &str, u8)] = &[
    ("xwa", "XWA", 32),
    ("xbc", "XBC", 32),
    ("xde", "XDE", 32),
    ("xhl", "XHL", 32),
    ("xix", "XIX", 32),
    ("xiy", "XIY", 32),
    ("xiz", "XIZ", 32),
    ("xsp", "XSP", 32),
    ("pc", "PC", 32),
    ("sr", "SR", 16),
];

/// Canonical GDB Remote Serial Protocol Nintendo Virtual Boy NEC V810 (`SystemId::Vb`) 32-bit
/// little-endian register mapping: 43 × 32-bit = 172 bytes (344 hex chars).
/// Tuple layout: `(gdb_name, inspector_name, bits)`.
pub const V810_GDB_REGS: &[(&str, &str, u8)] = &[
    ("r0", "R0", 32),
    ("r1", "R1", 32),
    ("r2", "R2", 32),
    ("r3", "R3", 32),
    ("r4", "R4", 32),
    ("r5", "R5", 32),
    ("r6", "R6", 32),
    ("r7", "R7", 32),
    ("r8", "R8", 32),
    ("r9", "R9", 32),
    ("r10", "R10", 32),
    ("r11", "R11", 32),
    ("r12", "R12", 32),
    ("r13", "R13", 32),
    ("r14", "R14", 32),
    ("r15", "R15", 32),
    ("r16", "R16", 32),
    ("r17", "R17", 32),
    ("r18", "R18", 32),
    ("r19", "R19", 32),
    ("r20", "R20", 32),
    ("r21", "R21", 32),
    ("r22", "R22", 32),
    ("r23", "R23", 32),
    ("r24", "R24", 32),
    ("r25", "R25", 32),
    ("r26", "R26", 32),
    ("r27", "R27", 32),
    ("r28", "R28", 32),
    ("r29", "R29", 32),
    ("r30", "R30", 32),
    ("r31", "R31", 32),
    ("pc", "PC", 32),
    ("psw", "PSW", 32),
    ("eipc", "EIPC", 32),
    ("eipsw", "EIPSW", 32),
    ("fepc", "FEPC", 32),
    ("fepsw", "FEPSW", 32),
    ("ecr", "ECR", 32),
    ("pir", "PIR", 32),
    ("tkcw", "TKCW", 32),
    ("chcw", "CHCW", 32),
    ("adtre", "ADTRE", 32),
];

/// Canonical GDB Remote Serial Protocol Commodore 64 MOS 6510 / 1541 6502 (`SystemId::C64`)
/// little-endian register mapping: 5 × 8-bit + 1 × 16-bit = 7 bytes (14 hex chars).
pub const M6510_GDB_REGS: &[(&str, &str, u8)] = &[
    ("a", "A", 8),
    ("x", "X", 8),
    ("y", "Y", 8),
    ("sp", "SP", 8),
    ("p", "P", 8),
    ("pc", "PC", 16),
];

/// Returns `true` when the active GDB target CPU encodes register packets in big-endian byte order.
#[inline]
const fn gdb_is_big_endian(system: SystemId, selected_cpu: u8) -> bool {
    (matches!(
        system,
        SystemId::Md | SystemId::X68k | SystemId::NeoGeo | SystemId::Cps | SystemId::Amiga
    ) && selected_cpu == 0)
        || (matches!(system, SystemId::Mcd) && matches!(selected_cpu, 0 | 1))
        || matches!(system, SystemId::N64 | SystemId::Saturn)
        || (matches!(system, SystemId::Sega32x) && selected_cpu != 1)
}

/// Resolves the ordered `(gdb_name, inspector_name, bits, value)` GDB RSP register list for `system`.
fn gdb_register_entries(
    system: SystemId,
    selected_cpu: u8,
    regs: &[RegisterEntry],
) -> Vec<(String, String, u8, u64)> {
    match (system, selected_cpu) {
        (SystemId::N64, 0) => MIPS64_GDB_REGS
            .iter()
            .map(|&(gdb_name, insp_name, bits)| {
                let lo = regs
                    .iter()
                    .find(|r| r.name.eq_ignore_ascii_case(insp_name))
                    .map(|r| r.value)
                    .unwrap_or(0);
                let value = if bits == 64 {
                    let hi_name = format!("{insp_name}_HI");
                    if let Some(hi_reg) =
                        regs.iter().find(|r| r.name.eq_ignore_ascii_case(&hi_name))
                    {
                        (u64::from(hi_reg.value) << 32) | u64::from(lo)
                    } else if matches!(insp_name, "COP0_STATUS" | "COP0_CAUSE")
                        || insp_name.starts_with("$f")
                    {
                        u64::from(lo)
                    } else {
                        i64::from(lo as i32) as u64
                    }
                } else {
                    u64::from(lo)
                };
                (gdb_name.to_string(), insp_name.to_string(), bits, value)
            })
            .collect(),
        (SystemId::N64, 1) => N64_RSP_GDB_REGS
            .iter()
            .map(|&(gdb_name, insp_name, bits)| {
                let value = regs
                    .iter()
                    .find(|r| r.name.eq_ignore_ascii_case(insp_name))
                    .map(|r| u64::from(r.value))
                    .unwrap_or(0);
                (gdb_name.to_string(), insp_name.to_string(), bits, value)
            })
            .collect(),
        (
            SystemId::Md
            | SystemId::X68k
            | SystemId::Sega32x
            | SystemId::NeoGeo
            | SystemId::Cps
            | SystemId::Amiga,
            0,
        )
        | (SystemId::Mcd, 0 | 1)
        | (SystemId::Saturn, 3) => M68K_GDB_REGS
            .iter()
            .map(|&(gdb_name, insp_name, bits)| {
                let value = regs
                    .iter()
                    .find(|r| r.name.eq_ignore_ascii_case(insp_name))
                    .map(|r| u64::from(r.value))
                    .unwrap_or(0);
                (gdb_name.to_string(), insp_name.to_string(), bits, value)
            })
            .collect(),
        (SystemId::Saturn, 0 | 1) | (SystemId::Sega32x, 2 | 3) => SH2_GDB_REGS
            .iter()
            .map(|&(gdb_name, insp_name, bits)| {
                let value = regs
                    .iter()
                    .find(|r| r.name.eq_ignore_ascii_case(insp_name))
                    .map(|r| u64::from(r.value))
                    .unwrap_or(0);
                (gdb_name.to_string(), insp_name.to_string(), bits, value)
            })
            .collect(),
        (SystemId::Saturn, 2) => SCU_DSP_GDB_REGS
            .iter()
            .map(|&(gdb_name, insp_name, bits)| {
                let value = regs
                    .iter()
                    .find(|r| r.name.eq_ignore_ascii_case(insp_name))
                    .map(|r| u64::from(r.value))
                    .unwrap_or(0);
                (gdb_name.to_string(), insp_name.to_string(), bits, value)
            })
            .collect(),
        (SystemId::Msx | SystemId::Pc88 | SystemId::Sms | SystemId::Coleco, _)
        | (
            SystemId::Md | SystemId::Sega32x | SystemId::NeoGeo | SystemId::Cps | SystemId::Ngp,
            1,
        )
        | (SystemId::Mcd, 2) => Z80_GDB_REGS
            .iter()
            .map(|&(name, bits)| {
                let value = regs
                    .iter()
                    .find(|r| r.name.eq_ignore_ascii_case(name))
                    .map(|r| u64::from(r.value))
                    .unwrap_or(0);
                (name.to_string(), name.to_string(), bits, value)
            })
            .collect(),
        (SystemId::Snes, _) => W65816_GDB_REGS
            .iter()
            .map(|&(name, bits)| {
                let value = regs
                    .iter()
                    .find(|r| r.name.eq_ignore_ascii_case(name))
                    .map(|r| u64::from(r.value))
                    .unwrap_or(0);
                (name.to_string(), name.to_string(), bits, value)
            })
            .collect(),
        (SystemId::Nds | SystemId::Gba, _) | (SystemId::Dc, 1) => ARM32_GDB_REGS
            .iter()
            .map(|&(name, bits)| {
                let value = regs
                    .iter()
                    .find(|r| r.name.eq_ignore_ascii_case(name))
                    .map(|r| u64::from(r.value))
                    .unwrap_or(0);
                (name.to_string(), name.to_string(), bits, value)
            })
            .collect(),
        (SystemId::Dc, 0) => SH4_GDB_REGS
            .iter()
            .map(|&(gdb_name, insp_name, bits)| {
                let value = regs
                    .iter()
                    .find(|r| r.name.eq_ignore_ascii_case(insp_name))
                    .map(|r| u64::from(r.value))
                    .unwrap_or(0);
                (gdb_name.to_string(), insp_name.to_string(), bits, value)
            })
            .collect(),
        (SystemId::Psp, _) => MIPS32_GDB_REGS
            .iter()
            .map(|&(gdb_name, insp_name, bits)| {
                let value = regs
                    .iter()
                    .find(|r| r.name.eq_ignore_ascii_case(insp_name))
                    .map(|r| u64::from(r.value))
                    .unwrap_or(0);
                (gdb_name.to_string(), insp_name.to_string(), bits, value)
            })
            .collect(),
        (SystemId::Psx, _) => MIPS_R3000A_GDB_REGS
            .iter()
            .map(|&(gdb_name, insp_name, bits)| {
                let value = regs
                    .iter()
                    .find(|r| r.name.eq_ignore_ascii_case(insp_name))
                    .map(|r| u64::from(r.value))
                    .unwrap_or(0);
                (gdb_name.to_string(), insp_name.to_string(), bits, value)
            })
            .collect(),
        (SystemId::Gb, _) => SM83_GDB_REGS
            .iter()
            .map(|&(name, bits)| {
                let value = regs
                    .iter()
                    .find(|r| r.name.eq_ignore_ascii_case(name))
                    .map(|r| u64::from(r.value))
                    .unwrap_or(0);
                (name.to_string(), name.to_string(), bits, value)
            })
            .collect(),
        (SystemId::Pce, _) => HUC6280_GDB_REGS
            .iter()
            .map(|&(name, bits)| {
                let value = regs
                    .iter()
                    .find(|r| r.name.eq_ignore_ascii_case(name))
                    .map(|r| u64::from(r.value))
                    .unwrap_or(0);
                (name.to_string(), name.to_string(), bits, value)
            })
            .collect(),
        (SystemId::Pc98 | SystemId::Dos | SystemId::FmTowns, _) => I386_GDB_REGS
            .iter()
            .map(|&(gdb_name, insp_name, bits)| {
                let value = regs
                    .iter()
                    .find(|r| r.name.eq_ignore_ascii_case(insp_name))
                    .map(|r| u64::from(r.value))
                    .unwrap_or(0);
                (gdb_name.to_string(), insp_name.to_string(), bits, value)
            })
            .collect(),
        (SystemId::Ws, _) => WS_X86_GDB_REGS
            .iter()
            .map(|&(gdb_name, insp_name, bits)| {
                let value = regs
                    .iter()
                    .find(|r| r.name.eq_ignore_ascii_case(insp_name))
                    .map(|r| u64::from(r.value))
                    .unwrap_or(0);
                (gdb_name.to_string(), insp_name.to_string(), bits, value)
            })
            .collect(),
        (SystemId::Ngp, 0) => TLCS900H_GDB_REGS
            .iter()
            .map(|&(gdb_name, insp_name, bits)| {
                let value = regs
                    .iter()
                    .find(|r| r.name.eq_ignore_ascii_case(insp_name))
                    .map(|r| u64::from(r.value))
                    .unwrap_or(0);
                (gdb_name.to_string(), insp_name.to_string(), bits, value)
            })
            .collect(),
        (SystemId::Vb, _) => V810_GDB_REGS
            .iter()
            .map(|&(gdb_name, insp_name, bits)| {
                let value = regs
                    .iter()
                    .find(|r| r.name.eq_ignore_ascii_case(insp_name))
                    .map(|r| u64::from(r.value))
                    .unwrap_or(0);
                (gdb_name.to_string(), insp_name.to_string(), bits, value)
            })
            .collect(),
        (SystemId::C64 | SystemId::Atari | SystemId::Lynx, _) => M6510_GDB_REGS
            .iter()
            .map(|&(gdb_name, insp_name, bits)| {
                let value = regs
                    .iter()
                    .find(|r| r.name.eq_ignore_ascii_case(insp_name))
                    .map(|r| u64::from(r.value))
                    .unwrap_or(0);
                (gdb_name.to_string(), insp_name.to_string(), bits, value)
            })
            .collect(),
        _ => regs
            .iter()
            .map(|r| {
                (
                    r.name.to_string(),
                    r.name.to_string(),
                    r.bits,
                    u64::from(r.value),
                )
            })
            .collect(),
    }
}

/// Generates a clean-room GDB `target.xml` register description matching `gdb_register_entries`.
fn build_target_xml(
    system: SystemId,
    selected_cpu: u8,
    entries: &[(String, String, u8, u64)],
) -> String {
    let mut xml = String::from(
        "<?xml version=\"1.0\"?><!DOCTYPE target SYSTEM \"gdb-target.dtd\"><target version=\"1.0\">",
    );
    if system == SystemId::N64 && selected_cpu == 0 {
        xml.push_str("<architecture>mips:4300</architecture>");
        xml.push_str("<feature name=\"org.gnu.gdb.mips.cpu\">");
        for idx in (0..32).chain([33, 34, 37]) {
            if let Some((name, _, bits, _)) = entries.get(idx) {
                let type_attr = if idx == 37 {
                    " type=\"code_ptr\""
                } else if idx == 29 {
                    " type=\"data_ptr\""
                } else {
                    ""
                };
                xml.push_str(&format!(
                    "<reg name=\"{name}\" bitsize=\"{bits}\" regnum=\"{idx}\"{type_attr}/>"
                ));
            }
        }
        xml.push_str("</feature><feature name=\"org.gnu.gdb.mips.cp0\">");
        for idx in [32, 35, 36] {
            if let Some((name, _, bits, _)) = entries.get(idx) {
                xml.push_str(&format!(
                    "<reg name=\"{name}\" bitsize=\"{bits}\" regnum=\"{idx}\"/>"
                ));
            }
        }
        xml.push_str("</feature><feature name=\"org.gnu.gdb.mips.fpu\">");
        for idx in 38..entries.len() {
            if let Some((name, _, bits, _)) = entries.get(idx) {
                let type_attr = if idx < 70 {
                    " type=\"ieee_double\""
                } else {
                    ""
                };
                xml.push_str(&format!(
                    "<reg name=\"{name}\" bitsize=\"{bits}\" regnum=\"{idx}\"{type_attr}/>"
                ));
            }
        }
        xml.push_str("</feature></target>");
        return xml;
    }
    if system == SystemId::N64 && selected_cpu == 1 {
        xml.push_str("<architecture>mips</architecture>");
        xml.push_str("<feature name=\"org.gnu.gdb.mips.cpu\">");
        for (idx, (name, _, bits, _)) in entries.iter().enumerate() {
            let type_attr = if idx == 32 {
                " type=\"code_ptr\""
            } else if idx == 29 {
                " type=\"data_ptr\""
            } else {
                ""
            };
            xml.push_str(&format!(
                "<reg name=\"{name}\" bitsize=\"{bits}\" regnum=\"{idx}\"{type_attr}/>"
            ));
        }
        xml.push_str("</feature></target>");
        return xml;
    }
    if system == SystemId::Dc && selected_cpu == 0 {
        xml.push_str("<architecture>sh4</architecture>");
        xml.push_str("<feature name=\"org.gnu.gdb.sh.core\">");
        for idx in (0..23).chain(57..65) {
            if let Some((name, _, bits, _)) = entries.get(idx) {
                let type_attr = if idx == 16 {
                    " type=\"code_ptr\""
                } else if idx == 15 {
                    " type=\"data_ptr\""
                } else {
                    ""
                };
                xml.push_str(&format!(
                    "<reg name=\"{name}\" bitsize=\"{bits}\" regnum=\"{idx}\"{type_attr}/>"
                ));
            }
        }
        xml.push_str("</feature><feature name=\"org.gnu.gdb.sh.fpu\">");
        for idx in 23..57 {
            if let Some((name, _, bits, _)) = entries.get(idx) {
                let type_attr = if idx >= 25 {
                    " type=\"ieee_single\""
                } else {
                    ""
                };
                xml.push_str(&format!(
                    "<reg name=\"{name}\" bitsize=\"{bits}\" regnum=\"{idx}\"{type_attr}/>"
                ));
            }
        }
        xml.push_str("</feature></target>");
        return xml;
    }
    if matches!(system, SystemId::Psp | SystemId::Psx) {
        xml.push_str("<architecture>mips</architecture>");
        xml.push_str("<feature name=\"org.gnu.gdb.mips.cpu\">");
        for idx in (0..32).chain([33, 34, 37]) {
            if let Some((name, _, bits, _)) = entries.get(idx) {
                let type_attr = if idx == 37 {
                    " type=\"code_ptr\""
                } else if idx == 29 {
                    " type=\"data_ptr\""
                } else {
                    ""
                };
                xml.push_str(&format!(
                    "<reg name=\"{name}\" bitsize=\"{bits}\" regnum=\"{idx}\"{type_attr}/>"
                ));
            }
        }
        xml.push_str("</feature><feature name=\"org.gnu.gdb.mips.cp0\">");
        for idx in [32, 35, 36] {
            if let Some((name, _, bits, _)) = entries.get(idx) {
                xml.push_str(&format!(
                    "<reg name=\"{name}\" bitsize=\"{bits}\" regnum=\"{idx}\"/>"
                ));
            }
        }
        if system == SystemId::Psp {
            xml.push_str("</feature><feature name=\"org.gnu.gdb.mips.fpu\">");
            for idx in 38..entries.len() {
                if let Some((name, _, bits, _)) = entries.get(idx) {
                    let type_attr = if idx < 70 {
                        " type=\"ieee_single\""
                    } else {
                        ""
                    };
                    xml.push_str(&format!(
                        "<reg name=\"{name}\" bitsize=\"{bits}\" regnum=\"{idx}\"{type_attr}/>"
                    ));
                }
            }
        }
        xml.push_str("</feature></target>");
        return xml;
    }
    match (system, selected_cpu) {
        (
            SystemId::Md
            | SystemId::X68k
            | SystemId::Sega32x
            | SystemId::NeoGeo
            | SystemId::Cps
            | SystemId::Amiga,
            0,
        )
        | (SystemId::Mcd, 0 | 1)
        | (SystemId::Saturn, 3) => xml.push_str("<architecture>m68k</architecture>"),
        (SystemId::Saturn, 0 | 1) | (SystemId::Sega32x, 2 | 3) => {
            xml.push_str("<architecture>sh2</architecture>")
        }
        (SystemId::Saturn, 2) => xml.push_str("<architecture>scu-dsp</architecture>"),
        (SystemId::Msx | SystemId::Gb | SystemId::Pc88 | SystemId::Sms | SystemId::Coleco, _)
        | (
            SystemId::Md | SystemId::Sega32x | SystemId::NeoGeo | SystemId::Cps | SystemId::Ngp,
            1,
        )
        | (SystemId::Mcd, 2) => xml.push_str("<architecture>z80</architecture>"),
        (SystemId::Snes, _) => xml.push_str("<architecture>w65816</architecture>"),
        (SystemId::Nds | SystemId::Gba, _) | (SystemId::Dc, 1) => {
            xml.push_str("<architecture>arm</architecture>")
        }
        (SystemId::Pce, _) => xml.push_str("<architecture>huc6280</architecture>"),
        (SystemId::Pc98 | SystemId::Dos | SystemId::FmTowns, _) => {
            xml.push_str("<architecture>i386</architecture>")
        }
        (SystemId::Ws, _) => xml.push_str("<architecture>i8086</architecture>"),
        (SystemId::Ngp, 0) => xml.push_str("<architecture>tlcs900h</architecture>"),
        (SystemId::Vb, _) => xml.push_str("<architecture>v810</architecture>"),
        (SystemId::C64 | SystemId::Atari | SystemId::Lynx, _) => {
            xml.push_str("<architecture>m6502</architecture>")
        }
        _ => {}
    }
    let feature_name = if matches!(system, SystemId::Nds | SystemId::Gba)
        || (system == SystemId::Dc && selected_cpu == 1)
    {
        "org.gnu.gdb.arm.core"
    } else if (matches!(
        system,
        SystemId::Md
            | SystemId::X68k
            | SystemId::Sega32x
            | SystemId::NeoGeo
            | SystemId::Cps
            | SystemId::Amiga
    ) && selected_cpu == 0)
        || (system == SystemId::Mcd && matches!(selected_cpu, 0 | 1))
        || (system == SystemId::Saturn && selected_cpu == 3)
    {
        "org.gnu.gdb.m68k.core"
    } else if (system == SystemId::Saturn && matches!(selected_cpu, 0 | 1))
        || (system == SystemId::Sega32x && matches!(selected_cpu, 2 | 3))
    {
        "org.gnu.gdb.sh.core"
    } else if system == SystemId::Saturn && selected_cpu == 2 {
        "org.wasmulator.saturn.scudsp"
    } else if matches!(
        system,
        SystemId::Pc98 | SystemId::Ws | SystemId::Dos | SystemId::FmTowns
    ) {
        "org.gnu.gdb.i386.core"
    } else if system == SystemId::Ngp && selected_cpu == 0 {
        "org.wasmulator.ngp.tlcs900h"
    } else if system == SystemId::Vb {
        "org.wasmulator.vb.v810"
    } else {
        "org.wasmulator.cpu"
    };
    xml.push_str(&format!("<feature name=\"{feature_name}\">"));
    for (idx, (name, _, bits, _)) in entries.iter().enumerate() {
        let lower = name.to_ascii_lowercase().replace('\'', "_alt");
        let type_attr = if lower == "pc" || lower == "eip" || lower == "ip" {
            " type=\"code_ptr\""
        } else if lower == "sp"
            || lower == "esp"
            || lower == "xsp"
            || lower == "s"
            || lower == "a7"
            || (feature_name == "org.gnu.gdb.sh.core" && lower == "r15")
            || (feature_name == "org.wasmulator.vb.v810" && lower == "r3")
        {
            " type=\"data_ptr\""
        } else {
            ""
        };
        xml.push_str(&format!(
            "<reg name=\"{lower}\" bitsize=\"{bits}\" regnum=\"{idx}\"{type_attr}/>"
        ));
    }
    xml.push_str("</feature></target>");
    xml
}

/// Returns a human-readable GDB `qThreadExtraInfo` label for `(system, cpu_id)`.
const fn gdb_thread_extra_info_name(system: SystemId, cpu_id: u8) -> Option<&'static str> {
    match (system, cpu_id) {
        (SystemId::Saturn, 0) => Some("Master SH-2"),
        (SystemId::Saturn, 1) => Some("Slave SH-2"),
        (SystemId::Saturn, 2) => Some("SCU DSP"),
        (SystemId::Saturn, 3) => Some("M68k SCSP"),
        (SystemId::Sega32x, 0) => Some("M68000"),
        (SystemId::Sega32x, 1) => Some("Z80"),
        (SystemId::Sega32x, 2) => Some("Master SH-2"),
        (SystemId::Sega32x, 3) => Some("Slave SH-2"),
        (SystemId::Dc, 0) => Some("SH-4"),
        (SystemId::Dc, 1) => Some("ARM7DI AICA"),
        (SystemId::N64, 0) => Some("VR4300i"),
        (SystemId::N64, 1) => Some("RSP"),
        (SystemId::Nds, 0) => Some("ARM946E-S"),
        (SystemId::Nds, 1) => Some("ARM7TDMI"),
        (SystemId::Md, 0) => Some("M68000"),
        (SystemId::Md, 1) => Some("Z80"),
        (SystemId::NeoGeo, 0) => Some("M68000"),
        (SystemId::NeoGeo, 1) => Some("Z80"),
        (SystemId::Cps, 0) => Some("M68000"),
        (SystemId::Cps, 1) => Some("Z80"),
        (SystemId::Ngp, 0) => Some("TLCS-900/H"),
        (SystemId::Ngp, 1) => Some("Z80A"),
        (SystemId::Snes, 0) => Some("65C816"),
        (SystemId::Snes, 1) => Some("SPC700"),
        (SystemId::Pc88, 0) => Some("Main Z80"),
        (SystemId::Pc88, 1) => Some("Sub Z80"),
        (SystemId::Dos, 0) => Some("x86 CPU"),
        (SystemId::FmTowns, 0) => Some("80386DX"),
        (SystemId::Mcd, 0) => Some("Main M68000"),
        (SystemId::Mcd, 1) => Some("Sub M68000"),
        (SystemId::Mcd, 2) => Some("Z80"),
        (SystemId::C64, 0) => Some("MOS 6510"),
        (SystemId::C64, 1) => Some("1541 6502"),
        (SystemId::Amiga, 0) => Some("MC68000/MC68020"),
        (SystemId::Coleco, 0) => Some("Z80A"),
        (SystemId::Atari, 0) => Some("MOS 6507 / 6502C SALLY"),
        (SystemId::Lynx, 0) => Some("WDC 65SC02"),
        _ => None,
    }
}

/// Outcome of handling a single GDB RSP command packet.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RspAction {
    Reply(String),
    Continue,
    Detach(String),
    Kill,
}

/// Stateful clean-room GDB RSP session backed by any [`Machine`] implementing [`DebugInspector`].
pub struct GdbSession {
    /// Active target CPU index (`0` = primary CPU / ARM9, `1` = secondary CPU / ARM7).
    selected_cpu: u8,
    /// Maps `(cpu_id, BreakpointKind code, addr)` -> inspector breakpoint ID so `z0..z4` clears cleanly.
    breakpoints: HashMap<(u8, u8, u32), u32>,
}

impl Default for GdbSession {
    fn default() -> Self {
        Self::new()
    }
}

impl GdbSession {
    pub fn new() -> Self {
        Self {
            selected_cpu: 0,
            breakpoints: HashMap::new(),
        }
    }

    /// Returns the currently selected GDB thread's target CPU index (`0` = primary/ARM9, `1` = ARM7).
    pub const fn selected_cpu(&self) -> u8 {
        self.selected_cpu
    }

    /// Processes a single unframed RSP command payload and returns the reply / control action.
    pub fn handle_command(
        &mut self,
        machine: &mut dyn Machine,
        cmd: &str,
    ) -> Result<RspAction, CliError> {
        if cmd == "?" {
            return Ok(RspAction::Reply(String::from("S05")));
        }
        if cmd.starts_with("qSupported") {
            return Ok(RspAction::Reply(String::from(
                "PacketSize=4096;swbreak+;hwbreak+;qXfer:features:read+",
            )));
        }
        if let Some(rest) = cmd.strip_prefix("qXfer:features:read:target.xml:") {
            let system = machine.descriptor().id;
            let Some(insp) = machine.inspector() else {
                return Ok(RspAction::Reply(String::from("E01")));
            };
            let Some((off_s, len_s)) = rest.split_once(',') else {
                return Ok(RspAction::Reply(String::from("E02")));
            };
            let (Ok(offset), Ok(len)) = (
                usize::from_str_radix(off_s, 16),
                usize::from_str_radix(len_s, 16),
            ) else {
                return Ok(RspAction::Reply(String::from("E02")));
            };
            let entries = gdb_register_entries(
                system,
                self.selected_cpu,
                &insp.read_registers(self.selected_cpu),
            );
            let xml = build_target_xml(system, self.selected_cpu, &entries);
            let bytes = xml.as_bytes();
            if offset >= bytes.len() {
                return Ok(RspAction::Reply(String::from("l")));
            }
            let end = offset.saturating_add(len).min(bytes.len());
            let prefix = if end >= bytes.len() { 'l' } else { 'm' };
            let slice = String::from_utf8_lossy(&bytes[offset..end]);
            return Ok(RspAction::Reply(format!("{prefix}{slice}")));
        }
        if cmd == "qAttached" {
            return Ok(RspAction::Reply(String::from("1")));
        }
        if cmd == "qC" {
            return Ok(RspAction::Reply(format!("QC{:x}", self.selected_cpu + 1)));
        }
        if cmd == "qfThreadInfo" {
            let count = machine
                .inspector()
                .map(|i| i.cpu_count().max(1))
                .unwrap_or(1);
            let ids: Vec<String> = (1..=count).map(|id| format!("{id:x}")).collect();
            return Ok(RspAction::Reply(format!("m{}", ids.join(","))));
        }
        if cmd == "qsThreadInfo" {
            return Ok(RspAction::Reply(String::from("l")));
        }
        if let Some(tid_str) = cmd.strip_prefix("qThreadExtraInfo,") {
            let count = machine
                .inspector()
                .map(|i| i.cpu_count().max(1))
                .unwrap_or(1);
            let Ok(tid) = u8::from_str_radix(tid_str.trim(), 16) else {
                return Ok(RspAction::Reply(String::from("E01")));
            };
            if tid == 0 || tid > count {
                return Ok(RspAction::Reply(String::from("E01")));
            }
            let cpu_id = tid - 1;
            let system = machine.descriptor().id;
            if let Some(name) = gdb_thread_extra_info_name(system, cpu_id) {
                return Ok(RspAction::Reply(bytes_to_hex_lower(name.as_bytes())));
            }
            return Ok(RspAction::Reply(String::new()));
        }
        if let Some(tid_str) = cmd.strip_prefix('T') {
            let count = machine
                .inspector()
                .map(|i| i.cpu_count().max(1))
                .unwrap_or(1);
            if let Ok(tid) = u8::from_str_radix(tid_str.trim(), 16) {
                if tid >= 1 && tid <= count {
                    return Ok(RspAction::Reply(String::from("OK")));
                }
            }
            return Ok(RspAction::Reply(String::from("E01")));
        }
        if let Some(tid_str) = cmd.strip_prefix("Hg").or_else(|| cmd.strip_prefix("Hc")) {
            let trimmed = tid_str.trim();
            if trimmed == "-1" || trimmed == "0" {
                self.selected_cpu = 0;
                return Ok(RspAction::Reply(String::from("OK")));
            }
            let count = machine
                .inspector()
                .map(|i| i.cpu_count().max(1))
                .unwrap_or(1);
            if let Ok(tid) = u8::from_str_radix(trimmed, 16) {
                if tid >= 1 && tid <= count {
                    self.selected_cpu = tid - 1;
                    return Ok(RspAction::Reply(String::from("OK")));
                }
            }
            return Ok(RspAction::Reply(String::from("E01")));
        }
        if cmd == "D" {
            return Ok(RspAction::Detach(String::from("OK")));
        }
        if cmd == "k" {
            return Ok(RspAction::Kill);
        }

        // Read all registers (`g`)
        if cmd == "g" {
            let system = machine.descriptor().id;
            let Some(insp) = machine.inspector() else {
                return Ok(RspAction::Reply(String::from("E01")));
            };
            let is_be = gdb_is_big_endian(system, self.selected_cpu);
            let regs = gdb_register_entries(
                system,
                self.selected_cpu,
                &insp.read_registers(self.selected_cpu),
            );
            let mut hex = String::new();
            for (_gdb_name, _insp_name, bits, value) in regs {
                let nbytes = ((bits as usize).max(8)).div_ceil(8).min(8);
                if is_be {
                    let be = value.to_be_bytes();
                    hex.push_str(&bytes_to_hex_lower(&be[8 - nbytes..]));
                } else {
                    let le = value.to_le_bytes();
                    hex.push_str(&bytes_to_hex_lower(&le[..nbytes]));
                }
            }
            return Ok(RspAction::Reply(hex));
        }

        // Write all registers (`G<hex>`)
        if let Some(hex_data) = cmd.strip_prefix('G') {
            let system = machine.descriptor().id;
            let Some(insp) = machine.inspector() else {
                return Ok(RspAction::Reply(String::from("E01")));
            };
            let bytes = match hex_to_bytes(hex_data) {
                Ok(b) => b,
                Err(_) => return Ok(RspAction::Reply(String::from("E02"))),
            };
            let is_be = gdb_is_big_endian(system, self.selected_cpu);
            let regs = gdb_register_entries(
                system,
                self.selected_cpu,
                &insp.read_registers(self.selected_cpu),
            );
            let mut offset = 0usize;
            for (_gdb_name, insp_name, bits, _) in regs {
                let nbytes = ((bits as usize).max(8)).div_ceil(8).min(8);
                if offset + nbytes > bytes.len() {
                    break;
                }
                let val64 = if is_be {
                    let mut val_bytes = [0u8; 8];
                    val_bytes[8 - nbytes..].copy_from_slice(&bytes[offset..offset + nbytes]);
                    u64::from_be_bytes(val_bytes)
                } else {
                    let mut val_bytes = [0u8; 8];
                    val_bytes[..nbytes].copy_from_slice(&bytes[offset..offset + nbytes]);
                    u64::from_le_bytes(val_bytes)
                };
                insp.write_register(self.selected_cpu, &insp_name, val64 as u32);
                offset += nbytes;
            }
            return Ok(RspAction::Reply(String::from("OK")));
        }

        // Read single register (`p<n>`)
        if let Some(idx_hex) = cmd.strip_prefix('p') {
            let system = machine.descriptor().id;
            let Some(insp) = machine.inspector() else {
                return Ok(RspAction::Reply(String::from("E01")));
            };
            let Ok(idx) = usize::from_str_radix(idx_hex, 16) else {
                return Ok(RspAction::Reply(String::from("E02")));
            };
            let is_be = gdb_is_big_endian(system, self.selected_cpu);
            let regs = gdb_register_entries(
                system,
                self.selected_cpu,
                &insp.read_registers(self.selected_cpu),
            );
            if let Some((_, _, bits, value)) = regs.get(idx) {
                let nbytes = ((*bits as usize).max(8)).div_ceil(8).min(8);
                if is_be {
                    let be = value.to_be_bytes();
                    return Ok(RspAction::Reply(bytes_to_hex_lower(&be[8 - nbytes..])));
                }
                let le = value.to_le_bytes();
                return Ok(RspAction::Reply(bytes_to_hex_lower(&le[..nbytes])));
            }
            return Ok(RspAction::Reply(String::from("E03")));
        }

        // Write single register (`P<n>=<hex>`)
        if let Some(rest) = cmd.strip_prefix('P') {
            let system = machine.descriptor().id;
            let Some(insp) = machine.inspector() else {
                return Ok(RspAction::Reply(String::from("E01")));
            };
            let Some((idx_hex, val_hex)) = rest.split_once('=') else {
                return Ok(RspAction::Reply(String::from("E02")));
            };
            let Ok(idx) = usize::from_str_radix(idx_hex, 16) else {
                return Ok(RspAction::Reply(String::from("E02")));
            };
            let Ok(bytes) = hex_to_bytes(val_hex) else {
                return Ok(RspAction::Reply(String::from("E02")));
            };
            let is_be = gdb_is_big_endian(system, self.selected_cpu);
            let regs = gdb_register_entries(
                system,
                self.selected_cpu,
                &insp.read_registers(self.selected_cpu),
            );
            if let Some((_, insp_name, _, _)) = regs.get(idx) {
                let n = bytes.len().min(8);
                let val64 = if is_be {
                    let mut be = [0u8; 8];
                    be[8 - n..].copy_from_slice(&bytes[bytes.len() - n..]);
                    u64::from_be_bytes(be)
                } else {
                    let mut le = [0u8; 8];
                    le[..n].copy_from_slice(&bytes[..n]);
                    u64::from_le_bytes(le)
                };
                if insp.write_register(self.selected_cpu, insp_name, val64 as u32) {
                    return Ok(RspAction::Reply(String::from("OK")));
                }
            }
            return Ok(RspAction::Reply(String::from("E03")));
        }

        // Read memory (`m<addr>,<len>`)
        if let Some(rest) = cmd.strip_prefix('m') {
            let Some(insp) = machine.inspector() else {
                return Ok(RspAction::Reply(String::from("E01")));
            };
            let Some((addr_s, len_s)) = rest.split_once(',') else {
                return Ok(RspAction::Reply(String::from("E02")));
            };
            let Ok(addr64) = u64::from_str_radix(addr_s, 16) else {
                return Ok(RspAction::Reply(String::from("E02")));
            };
            let addr = addr64 as u32;
            let Ok(len) = usize::from_str_radix(len_s, 16) else {
                return Ok(RspAction::Reply(String::from("E02")));
            };
            let capped = len.min(2048);
            let mut buf = vec![0u8; capped];
            let read = read_cpu_memory_for_cpu(insp, self.selected_cpu, addr, &mut buf);
            return Ok(RspAction::Reply(bytes_to_hex_lower(&buf[..read])));
        }

        // Write memory (`M<addr>,<len>:<hex>`)
        if let Some(rest) = cmd.strip_prefix('M') {
            let Some(insp) = machine.inspector() else {
                return Ok(RspAction::Reply(String::from("E01")));
            };
            let Some((head, hex_data)) = rest.split_once(':') else {
                return Ok(RspAction::Reply(String::from("E02")));
            };
            let Some((addr_s, _len_s)) = head.split_once(',') else {
                return Ok(RspAction::Reply(String::from("E02")));
            };
            let Ok(addr64) = u64::from_str_radix(addr_s, 16) else {
                return Ok(RspAction::Reply(String::from("E02")));
            };
            let addr = addr64 as u32;
            let Ok(data) = hex_to_bytes(hex_data) else {
                return Ok(RspAction::Reply(String::from("E02")));
            };
            let written = write_cpu_memory_for_cpu(insp, self.selected_cpu, addr, &data);
            if written == data.len() {
                return Ok(RspAction::Reply(String::from("OK")));
            }
            return Ok(RspAction::Reply(String::from("E04")));
        }

        // Single step (`s` or `s<addr>`)
        if cmd == "s" || cmd.starts_with('s') {
            let desc = machine.descriptor();
            let system = desc.id;
            if cmd.len() > 1 {
                let raw_addr = &cmd[1..];
                if let Ok(addr64) = u64::from_str_radix(raw_addr, 16) {
                    let addr = addr64 as u32;
                    if let Some(insp) = machine.inspector() {
                        if matches!(system, SystemId::Pc98 | SystemId::Dos | SystemId::FmTowns) {
                            insp.write_register(self.selected_cpu, "EIP", addr);
                        } else if system == SystemId::Ws {
                            insp.write_register(self.selected_cpu, "IP", addr & 0xFFFF);
                        } else if matches!(
                            system,
                            SystemId::Nds
                                | SystemId::Gba
                                | SystemId::Psp
                                | SystemId::Psx
                                | SystemId::N64
                                | SystemId::Dc
                                | SystemId::Saturn
                                | SystemId::Vb
                        ) || (matches!(
                            system,
                            SystemId::Md
                                | SystemId::X68k
                                | SystemId::NeoGeo
                                | SystemId::Cps
                                | SystemId::Ngp
                                | SystemId::Amiga
                        ) && self.selected_cpu == 0)
                            || (system == SystemId::Mcd && matches!(self.selected_cpu, 0 | 1))
                            || (system == SystemId::Sega32x && self.selected_cpu != 1)
                        {
                            insp.write_register(self.selected_cpu, "PC", addr);
                        } else {
                            if system == SystemId::Snes && (raw_addr.len() > 4 || addr > 0xFFFF) {
                                insp.write_register(self.selected_cpu, "PBR", (addr >> 16) & 0xFF);
                            }
                            insp.write_register(self.selected_cpu, "PC", addr & 0xFFFF);
                        }
                    }
                }
            }
            let mut fb = allocate_framebuffer(desc);
            let mut gpu_cmds = allocate_gpu_command_buffer(desc);
            let mut audio = NullAudioSink::new();
            let input = InputFrame::neutral();
            let mut ctx = FrameContext::new(&input, &mut fb, &mut audio).with_present_video(false);
            if let Some(gpu) = gpu_cmds.as_mut() {
                ctx = ctx.with_gpu_commands(gpu);
            }
            machine.step_instruction(&mut ctx, None)?;
            return Ok(RspAction::Reply(String::from("S05")));
        }

        // Continue (`c` or `c<addr>`)
        if cmd == "c" || cmd.starts_with('c') {
            let system = machine.descriptor().id;
            if cmd.len() > 1 {
                let raw_addr = &cmd[1..];
                if let Ok(addr64) = u64::from_str_radix(raw_addr, 16) {
                    let addr = addr64 as u32;
                    if let Some(insp) = machine.inspector() {
                        if matches!(system, SystemId::Pc98 | SystemId::Dos | SystemId::FmTowns) {
                            insp.write_register(self.selected_cpu, "EIP", addr);
                        } else if system == SystemId::Ws {
                            insp.write_register(self.selected_cpu, "IP", addr & 0xFFFF);
                        } else if matches!(
                            system,
                            SystemId::Nds
                                | SystemId::Gba
                                | SystemId::Psp
                                | SystemId::Psx
                                | SystemId::N64
                                | SystemId::Dc
                                | SystemId::Saturn
                                | SystemId::Vb
                        ) || (matches!(
                            system,
                            SystemId::Md
                                | SystemId::X68k
                                | SystemId::NeoGeo
                                | SystemId::Cps
                                | SystemId::Ngp
                                | SystemId::Amiga
                        ) && self.selected_cpu == 0)
                            || (system == SystemId::Mcd && matches!(self.selected_cpu, 0 | 1))
                            || (system == SystemId::Sega32x && self.selected_cpu != 1)
                        {
                            insp.write_register(self.selected_cpu, "PC", addr);
                        } else {
                            if system == SystemId::Snes && (raw_addr.len() > 4 || addr > 0xFFFF) {
                                insp.write_register(self.selected_cpu, "PBR", (addr >> 16) & 0xFF);
                            }
                            insp.write_register(self.selected_cpu, "PC", addr & 0xFFFF);
                        }
                    }
                }
            }
            return Ok(RspAction::Continue);
        }

        // Insert breakpoint/watchpoint (`Z<type>,<addr>,<kind>`)
        if let Some(rest) = cmd.strip_prefix('Z') {
            let parts: Vec<&str> = rest.split(',').collect();
            if parts.len() >= 2 {
                if let (Ok(tp), Ok(addr64)) =
                    (parts[0].parse::<u8>(), u64::from_str_radix(parts[1], 16))
                {
                    let addr = addr64 as u32;
                    let kind = match tp {
                        0 | 1 => BreakpointKind::Execute,
                        2 => BreakpointKind::Write,
                        3 => BreakpointKind::Read,
                        4 => BreakpointKind::ReadWrite,
                        _ => return Ok(RspAction::Reply(String::new())),
                    };
                    if let Some(insp) = machine.inspector() {
                        let id = insp.set_breakpoint(self.selected_cpu, addr, kind);
                        self.breakpoints.insert((self.selected_cpu, tp, addr), id);
                        return Ok(RspAction::Reply(String::from("OK")));
                    }
                    return Ok(RspAction::Reply(String::from("E01")));
                }
            }
            return Ok(RspAction::Reply(String::from("E02")));
        }

        // Remove breakpoint/watchpoint (`z<type>,<addr>,<kind>`)
        if let Some(rest) = cmd.strip_prefix('z') {
            let parts: Vec<&str> = rest.split(',').collect();
            if parts.len() >= 2 {
                if let (Ok(tp), Ok(addr64)) =
                    (parts[0].parse::<u8>(), u64::from_str_radix(parts[1], 16))
                {
                    let addr = addr64 as u32;
                    if let Some(id) = self.breakpoints.remove(&(self.selected_cpu, tp, addr)) {
                        if let Some(insp) = machine.inspector() {
                            insp.clear_breakpoint(id);
                        }
                    }
                    return Ok(RspAction::Reply(String::from("OK")));
                }
            }
            return Ok(RspAction::Reply(String::from("E02")));
        }

        // Unsupported/unknown packet -> empty reply per GDB RSP specification.
        Ok(RspAction::Reply(String::new()))
    }
}

/// Reads one RSP packet from a byte reader (skipping `+`/`-` ACKs; returning `None` on EOF).
fn read_rsp_packet_from_io<R: Read, W: Write>(
    reader: &mut R,
    writer: &mut W,
) -> Result<Option<Vec<u8>>, CliError> {
    let mut byte = [0u8; 1];
    loop {
        match reader.read(&mut byte) {
            Ok(0) => return Ok(None),
            Ok(_) => {
                if byte[0] == b'$' {
                    break;
                }
                if byte[0] == 0x03 {
                    // Ctrl-C interrupt outside continue loop -> treat as halt query.
                    return Ok(Some(b"?".to_vec()));
                }
            }
            Err(e) => return Err(CliError::Io(e)),
        }
    }

    let mut wire = vec![b'$'];
    loop {
        let n = reader.read(&mut byte)?;
        if n == 0 {
            return Ok(None);
        }
        wire.push(byte[0]);
        if byte[0] == b'#' {
            let mut csum = [0u8; 2];
            reader.read_exact(&mut csum)?;
            wire.extend_from_slice(&csum);
            break;
        }
    }

    match parse_rsp_packet(&wire) {
        Ok(payload) => {
            writer.write_all(b"+")?;
            writer.flush()?;
            Ok(Some(payload))
        }
        Err(_) => {
            writer.write_all(b"-")?;
            writer.flush()?;
            Ok(Some(Vec::new()))
        }
    }
}

/// Runs a blocking GDB Remote Serial Protocol TCP server on `bind_addr`.
pub fn run_gdb_server(machine: &mut dyn Machine, bind_addr: &str) -> Result<(), CliError> {
    let listener = TcpListener::bind(bind_addr)?;
    println!("wasmulator GDB RSP listening on {bind_addr} (waiting for client...)");
    let (mut stream, peer) = listener.accept()?;
    println!("GDB client connected from {peer}");
    serve_gdb_stream(machine, &mut stream)?;
    println!("GDB session closed cleanly.");
    Ok(())
}

/// Serves a single connected GDB RSP TCP stream until detach, kill, or disconnect.
pub fn serve_gdb_stream(machine: &mut dyn Machine, stream: &mut TcpStream) -> Result<(), CliError> {
    let mut read_half = stream.try_clone()?;
    serve_gdb_io_with_poll(machine, &mut read_half, stream, |r| {
        let _ = r.set_read_timeout(Some(Duration::from_millis(1)));
        let mut peek = [0u8; 1];
        let interrupted = match r.read(&mut peek) {
            Ok(0) => true,
            Ok(_) if peek[0] == 0x03 => true,
            Ok(_) => false,
            Err(e)
                if matches!(
                    e.kind(),
                    io::ErrorKind::WouldBlock | io::ErrorKind::TimedOut
                ) =>
            {
                false
            }
            Err(_) => true,
        };
        let _ = r.set_read_timeout(None);
        interrupted
    })
}

/// Serves a GDB RSP session over arbitrary `Read` + `Write` streams (enables sandbox-safe testing).
pub fn serve_gdb_io<R: Read, W: Write>(
    machine: &mut dyn Machine,
    reader: &mut R,
    writer: &mut W,
) -> Result<(), CliError> {
    serve_gdb_io_with_poll(machine, reader, writer, |_| false)
}

fn serve_gdb_io_with_poll<R: Read, W: Write, F>(
    machine: &mut dyn Machine,
    reader: &mut R,
    writer: &mut W,
    mut poll_interrupt: F,
) -> Result<(), CliError>
where
    F: FnMut(&mut R) -> bool,
{
    let mut session = GdbSession::new();
    let desc = machine.descriptor();
    let mut fb = allocate_framebuffer(desc);
    let mut gpu_cmds = allocate_gpu_command_buffer(desc);
    let mut audio = NullAudioSink::new();
    let input = InputFrame::neutral();

    while let Some(payload) = read_rsp_packet_from_io(reader, writer)? {
        if payload.is_empty() {
            continue;
        }
        let cmd = String::from_utf8_lossy(&payload);
        match session.handle_command(machine, &cmd)? {
            RspAction::Reply(resp) => {
                writer.write_all(&frame_rsp_packet(resp.as_bytes()))?;
                writer.flush()?;
            }
            RspAction::Continue => {
                let stop_reply = loop {
                    let mut hit = false;
                    for _ in 0..256 {
                        let mut ctx = FrameContext::new(&input, &mut fb, &mut audio)
                            .with_present_video(false);
                        if let Some(gpu) = gpu_cmds.as_mut() {
                            ctx = ctx.with_gpu_commands(gpu);
                        }
                        let st = machine.step_instruction(&mut ctx, None)?;
                        if st.hit_breakpoint.is_some() {
                            hit = true;
                            break;
                        }
                    }
                    if hit {
                        break "S05";
                    }
                    if poll_interrupt(reader) {
                        break "S02";
                    }
                };
                writer.write_all(&frame_rsp_packet(stop_reply.as_bytes()))?;
                writer.flush()?;
            }
            RspAction::Detach(resp) => {
                writer.write_all(&frame_rsp_packet(resp.as_bytes()))?;
                writer.flush()?;
                break;
            }
            RspAction::Kill => {
                break;
            }
        }
    }

    Ok(())
}

/// Interactive CLI stepping debugger fallback when `--gdb` is omitted.
pub fn run_interactive_repl<R: BufRead, W: Write>(
    machine: &mut dyn Machine,
    mut reader: R,
    mut writer: W,
) -> Result<(), CliError> {
    let desc = machine.descriptor();
    let mut fb = allocate_framebuffer(desc);
    let mut gpu_cmds = allocate_gpu_command_buffer(desc);
    let mut audio = NullAudioSink::new();
    let input = InputFrame::neutral();
    let mut selected_cpu = 0u8;

    writeln!(
        writer,
        "wasmulator interactive debugger ({}). Type 'help' for commands.",
        desc.display_name
    )?;

    let mut line = String::new();
    loop {
        write!(writer, "(wdbg) ")?;
        writer.flush()?;
        line.clear();
        if reader.read_line(&mut line)? == 0 {
            break;
        }
        let tokens: Vec<&str> = line.split_whitespace().collect();
        let Some(&cmd) = tokens.first() else {
            continue;
        };

        let sys_id = machine.descriptor().id;
        let default_addr_w = |addr: u32| -> usize {
            if matches!(
                sys_id,
                SystemId::Nds
                    | SystemId::Gba
                    | SystemId::Psp
                    | SystemId::Psx
                    | SystemId::Pc98
                    | SystemId::N64
                    | SystemId::Dc
                    | SystemId::Saturn
                    | SystemId::Vb
                    | SystemId::Dos
                    | SystemId::FmTowns
            ) || (sys_id == SystemId::Sega32x && matches!(selected_cpu, 2 | 3))
                || addr > 0x00FF_FFFF
            {
                8
            } else if sys_id == SystemId::Snes
                || (matches!(
                    sys_id,
                    SystemId::Md
                        | SystemId::X68k
                        | SystemId::Sega32x
                        | SystemId::NeoGeo
                        | SystemId::Cps
                        | SystemId::Ngp
                        | SystemId::Amiga
                ) && selected_cpu == 0)
                || (sys_id == SystemId::Mcd && matches!(selected_cpu, 0 | 1))
                || addr > 0xFFFF
            {
                6
            } else {
                4
            }
        };

        match cmd {
            "h" | "help" => {
                writeln!(
                    writer,
                    "Commands:\n  s|step [N]           Step N instructions (default 1)\n  f|frame [N]          Run N video frames (default 1)\n  c|cont [max_steps]   Continue until breakpoint (default 100000)\n  cpu [id]             Select or print active CPU (0=Main Z80, 1=Sub Z80 on PC-88; 0=ARM9, 1=ARM7 on NDS)\n  r|regs [all]         Print active CPU registers (or all CPUs with 'all')\n  d|disasm [addr] [N]  Disassemble N instructions\n  x|mem <addr> [len]   Hex dump CPU memory\n  b|break <addr>       Add execute breakpoint (hex)\n  del <id>             Clear breakpoint by ID\n  bp                   List active breakpoints\n  video                Show VideoDebugSnapshot summary\n  reset                Soft reset machine\n  q|quit               Exit debugger"
                )?;
            }
            "cpu" => {
                let count = machine
                    .inspector()
                    .map(|i| i.cpu_count().max(1))
                    .unwrap_or(1);
                let cpu_desc = |cid: u8| -> &'static str {
                    match (sys_id, cid) {
                        (SystemId::Pc88, 0) => "Main Z80",
                        (SystemId::Pc88, 1) => "Sub Z80 (FDD)",
                        (SystemId::Md, 0) => "M68000",
                        (SystemId::Md, 1) => "Z80 (Sound)",
                        (SystemId::Sms, _) => "Z80",
                        (SystemId::X68k, _) => "M68k",
                        (SystemId::Nds, 0) => "ARM946E-S",
                        (SystemId::Nds, 1) => "ARM7TDMI",
                        (SystemId::Snes, 0) => "65C816",
                        (SystemId::Snes, 1) => "SPC700",
                        (SystemId::Pc98, _) => "x86 (V30/286/386)",
                        (SystemId::N64, 0) => "VR4300i (MIPS64)",
                        (SystemId::N64, 1) => "RSP (RCP)",
                        (SystemId::Dc, 0) => "SH-4 (200 MHz)",
                        (SystemId::Dc, 1) => "ARM7DI (AICA)",
                        (SystemId::Saturn, 0) => "Master SH-2 (28.63 MHz)",
                        (SystemId::Saturn, 1) => "Slave SH-2 (28.63 MHz)",
                        (SystemId::Saturn, 2) => "SCU DSP (14.3 MHz)",
                        (SystemId::Saturn, 3) => "68EC000 (SCSP)",
                        (SystemId::Sega32x, 0) => "M68000 (MD)",
                        (SystemId::Sega32x, 1) => "Z80 (Sound)",
                        (SystemId::Sega32x, 2) => "Master SH-2 (23 MHz)",
                        (SystemId::Sega32x, 3) => "Slave SH-2 (23 MHz)",
                        (SystemId::NeoGeo, 0) => "M68000 (12 MHz)",
                        (SystemId::NeoGeo, 1) => "Z80A (4 MHz)",
                        (SystemId::Cps, 0) => "M68000 (CPS)",
                        (SystemId::Cps, 1) => "Z80A (Sound)",
                        (SystemId::Ws, _) => "V30MZ (16-bit x86)",
                        (SystemId::Ngp, 0) => "TLCS-900/H",
                        (SystemId::Ngp, 1) => "Z80A (Sound)",
                        (SystemId::Vb, _) => "NEC V810 (32-bit)",
                        (SystemId::Dos, _) => "x86 (8086/286/386DX)",
                        (SystemId::FmTowns, _) => "80386DX (FM Towns)",
                        (SystemId::Mcd, 0) => "Main M68000 (7.67 MHz)",
                        (SystemId::Mcd, 1) => "Sub M68000 (12.5 MHz)",
                        (SystemId::Mcd, 2) => "Z80 (Sound)",
                        (SystemId::C64, 0) => "MOS 6510 (C64)",
                        (SystemId::C64, 1) => "MOS 6502 (1541 Drive)",
                        (SystemId::Amiga, _) => "MC68000/MC68020 (Amiga)",
                        (SystemId::Coleco, _) => "Z80A (ColecoVision)",
                        (SystemId::Atari, _) => "MOS 6507 / 6502C SALLY (Atari)",
                        (SystemId::Lynx, _) => "WDC 65SC02 (Atari Lynx)",
                        _ => "CPU",
                    }
                };
                if let Some(arg) = tokens.get(1) {
                    let parsed = if sys_id == SystemId::Mcd {
                        if arg.eq_ignore_ascii_case("main")
                            || arg.eq_ignore_ascii_case("m68k")
                            || arg.eq_ignore_ascii_case("main68k")
                        {
                            Ok(0u8)
                        } else if arg.eq_ignore_ascii_case("sub")
                            || arg.eq_ignore_ascii_case("sub68k")
                            || arg.eq_ignore_ascii_case("subm68k")
                        {
                            Ok(1u8)
                        } else if arg.eq_ignore_ascii_case("z80")
                            || arg.eq_ignore_ascii_case("sound")
                        {
                            Ok(2u8)
                        } else {
                            arg.parse::<u8>()
                        }
                    } else if sys_id == SystemId::Saturn {
                        if arg.eq_ignore_ascii_case("master")
                            || arg.eq_ignore_ascii_case("sh2m")
                            || arg.eq_ignore_ascii_case("msh2")
                        {
                            Ok(0u8)
                        } else if arg.eq_ignore_ascii_case("slave")
                            || arg.eq_ignore_ascii_case("sh2s")
                            || arg.eq_ignore_ascii_case("ssh2")
                        {
                            Ok(1u8)
                        } else if arg.eq_ignore_ascii_case("dsp")
                            || arg.eq_ignore_ascii_case("scu")
                            || arg.eq_ignore_ascii_case("scudsp")
                        {
                            Ok(2u8)
                        } else if arg.eq_ignore_ascii_case("m68k")
                            || arg.eq_ignore_ascii_case("68k")
                            || arg.eq_ignore_ascii_case("scsp")
                        {
                            Ok(3u8)
                        } else {
                            arg.parse::<u8>()
                        }
                    } else if sys_id == SystemId::Sega32x {
                        if arg.eq_ignore_ascii_case("m68k")
                            || arg.eq_ignore_ascii_case("68k")
                            || arg.eq_ignore_ascii_case("main")
                        {
                            Ok(0u8)
                        } else if arg.eq_ignore_ascii_case("z80") || arg.eq_ignore_ascii_case("sub")
                        {
                            Ok(1u8)
                        } else if arg.eq_ignore_ascii_case("master")
                            || arg.eq_ignore_ascii_case("sh2m")
                            || arg.eq_ignore_ascii_case("msh2")
                        {
                            Ok(2u8)
                        } else if arg.eq_ignore_ascii_case("slave")
                            || arg.eq_ignore_ascii_case("sh2s")
                            || arg.eq_ignore_ascii_case("ssh2")
                        {
                            Ok(3u8)
                        } else {
                            arg.parse::<u8>()
                        }
                    } else if matches!(
                        sys_id,
                        SystemId::Pc88
                            | SystemId::Md
                            | SystemId::N64
                            | SystemId::Dc
                            | SystemId::NeoGeo
                            | SystemId::Cps
                            | SystemId::Ngp
                    ) && (arg.eq_ignore_ascii_case("main")
                        || arg.eq_ignore_ascii_case("m68k")
                        || arg.eq_ignore_ascii_case("vr4300")
                        || arg.eq_ignore_ascii_case("vr4300i")
                        || arg.eq_ignore_ascii_case("sh4")
                        || arg.eq_ignore_ascii_case("sh-4")
                        || arg.eq_ignore_ascii_case("tlcs")
                        || arg.eq_ignore_ascii_case("tlcs900")
                        || arg.eq_ignore_ascii_case("tlcs900h"))
                    {
                        Ok(0u8)
                    } else if matches!(
                        sys_id,
                        SystemId::Pc88
                            | SystemId::Md
                            | SystemId::N64
                            | SystemId::Dc
                            | SystemId::NeoGeo
                            | SystemId::Cps
                            | SystemId::Ngp
                    ) && (arg.eq_ignore_ascii_case("sub")
                        || arg.eq_ignore_ascii_case("z80")
                        || arg.eq_ignore_ascii_case("z80a")
                        || arg.eq_ignore_ascii_case("sound")
                        || arg.eq_ignore_ascii_case("rsp")
                        || arg.eq_ignore_ascii_case("arm7")
                        || arg.eq_ignore_ascii_case("arm7di")
                        || arg.eq_ignore_ascii_case("aica"))
                    {
                        Ok(1u8)
                    } else {
                        arg.parse::<u8>()
                    };
                    if let Ok(cid) = parsed {
                        if cid < count {
                            selected_cpu = cid;
                            writeln!(
                                writer,
                                "Selected CPU #{selected_cpu} [{}] (of {count})",
                                cpu_desc(selected_cpu)
                            )?;
                        } else {
                            writeln!(writer, "Invalid CPU id {cid} (available: 0..{count})")?;
                        }
                    } else {
                        writeln!(writer, "Usage: cpu [0..{}]", count.saturating_sub(1))?;
                    }
                } else {
                    writeln!(
                        writer,
                        "Active CPU: #{selected_cpu} [{}] (of {count})",
                        cpu_desc(selected_cpu)
                    )?;
                }
            }
            "s" | "step" => {
                let n = tokens
                    .get(1)
                    .and_then(|t| t.parse::<u32>().ok())
                    .unwrap_or(1);
                let mut total_cyc = 0u64;
                let mut hit = None;
                for _ in 0..n {
                    let mut ctx =
                        FrameContext::new(&input, &mut fb, &mut audio).with_present_video(false);
                    if let Some(gpu) = gpu_cmds.as_mut() {
                        ctx = ctx.with_gpu_commands(gpu);
                    }
                    let st = machine.step_instruction(&mut ctx, None)?;
                    total_cyc += st.cycles_executed as u64;
                    if st.hit_breakpoint.is_some() {
                        hit = st.hit_breakpoint;
                        break;
                    }
                }
                writeln!(
                    writer,
                    "Stepped {n} instruction(s), cycles={total_cyc}, bp={hit:?}"
                )?;
            }
            "f" | "frame" => {
                let n = tokens
                    .get(1)
                    .and_then(|t| t.parse::<u32>().ok())
                    .unwrap_or(1);
                let mut last_frame = 0u64;
                for _ in 0..n {
                    fb.begin_frame();
                    if let Some(gpu) = gpu_cmds.as_mut() {
                        gpu.clear();
                    }
                    let mut ctx = FrameContext::new(&input, &mut fb, &mut audio);
                    if let Some(gpu) = gpu_cmds.as_mut() {
                        ctx = ctx.with_gpu_commands(gpu);
                    }
                    let st = machine.run_frame(&mut ctx)?;
                    last_frame = st.frame_number;
                }
                writeln!(writer, "Ran {n} frame(s); current frame={last_frame}")?;
            }
            "c" | "cont" => {
                let limit = tokens
                    .get(1)
                    .and_then(|t| t.parse::<u32>().ok())
                    .unwrap_or(100_000);
                let mut ran = 0u32;
                let mut hit = None;
                for _ in 0..limit {
                    let mut ctx =
                        FrameContext::new(&input, &mut fb, &mut audio).with_present_video(false);
                    if let Some(gpu) = gpu_cmds.as_mut() {
                        ctx = ctx.with_gpu_commands(gpu);
                    }
                    let st = machine.step_instruction(&mut ctx, None)?;
                    ran += 1;
                    if st.hit_breakpoint.is_some() {
                        hit = st.hit_breakpoint;
                        break;
                    }
                }
                writeln!(writer, "Continued {ran} instructions; hit_bp={hit:?}")?;
            }
            "r" | "regs" => {
                if let Some(insp) = machine.inspector() {
                    if tokens.get(1).is_some_and(|t| t.eq_ignore_ascii_case("all")) {
                        let count = insp.cpu_count().max(1);
                        for cid in 0..count {
                            let parts: Vec<String> = insp
                                .read_registers(cid)
                                .into_iter()
                                .map(|r| {
                                    let width = ((r.bits as usize).max(4)).div_ceil(4);
                                    format!("{}=0x{:0width$X}", r.name, r.value)
                                })
                                .collect();
                            writeln!(writer, "[CPU #{cid}] {}", parts.join("  "))?;
                        }
                    } else {
                        let parts: Vec<String> = insp
                            .read_registers(selected_cpu)
                            .into_iter()
                            .map(|r| {
                                let width = ((r.bits as usize).max(4)).div_ceil(4);
                                format!("{}=0x{:0width$X}", r.name, r.value)
                            })
                            .collect();
                        writeln!(writer, "{}", parts.join("  "))?;
                    }
                } else {
                    writeln!(writer, "DebugInspector unavailable")?;
                }
            }
            "d" | "disasm" => {
                let is_24bit = sys_id == SystemId::Snes;
                if let Some(insp) = machine.inspector() {
                    let regs = insp.read_registers(selected_cpu);
                    let pc_raw = regs
                        .iter()
                        .find(|r| {
                            r.name.eq_ignore_ascii_case("PC")
                                || r.name.eq_ignore_ascii_case("EIP")
                                || r.name.eq_ignore_ascii_case("IP")
                        })
                        .map(|r| r.value)
                        .unwrap_or(0);
                    let pbr = regs
                        .iter()
                        .find(|r| r.name.eq_ignore_ascii_case("PBR"))
                        .map(|r| r.value & 0xFF)
                        .unwrap_or(0);
                    let default_pc = if is_24bit {
                        (pbr << 16) | pc_raw
                    } else {
                        pc_raw
                    };
                    let addr = tokens
                        .get(1)
                        .and_then(|t| parse_hex_addr(t))
                        .unwrap_or(default_pc);
                    let count = tokens
                        .get(2)
                        .and_then(|t| t.parse::<usize>().ok())
                        .unwrap_or(8);
                    let addr_w = default_addr_w(addr);
                    for dl in insp.disassemble(selected_cpu, addr, count) {
                        let bytes: Vec<String> = dl.bytes[..dl.byte_len as usize]
                            .iter()
                            .map(|b| format!("{b:02X}"))
                            .collect();
                        writeln!(
                            writer,
                            "  ${:0addr_w$X}: {:<11} {}",
                            dl.addr,
                            bytes.join(" "),
                            dl.text
                        )?;
                    }
                }
            }
            "x" | "mem" => {
                if let (Some(insp), Some(addr)) = (
                    machine.inspector(),
                    tokens.get(1).and_then(|t| parse_hex_addr(t)),
                ) {
                    let len = tokens
                        .get(2)
                        .and_then(|t| t.parse::<usize>().ok())
                        .unwrap_or(64)
                        .min(512);
                    let mut buf = vec![0u8; len];
                    let n = read_cpu_memory_for_cpu(insp, selected_cpu, addr, &mut buf);
                    let addr_w = default_addr_w(addr);
                    for (row_idx, chunk) in buf[..n].chunks(16).enumerate() {
                        let row_addr = addr + (row_idx * 16) as u32;
                        let hex: Vec<String> = chunk.iter().map(|b| format!("{b:02X}")).collect();
                        let ascii: String = chunk
                            .iter()
                            .map(|&b| {
                                if (0x20..=0x7E).contains(&b) {
                                    b as char
                                } else {
                                    '.'
                                }
                            })
                            .collect();
                        writeln!(
                            writer,
                            "  ${row_addr:0addr_w$X}: {:<47} |{ascii}|",
                            hex.join(" ")
                        )?;
                    }
                } else {
                    writeln!(writer, "Usage: mem <hex_addr> [len]")?;
                }
            }
            "b" | "break" => {
                if let (Some(insp), Some(addr)) = (
                    machine.inspector(),
                    tokens.get(1).and_then(|t| parse_hex_addr(t)),
                ) {
                    let id = insp.set_breakpoint(selected_cpu, addr, BreakpointKind::Execute);
                    let addr_w = default_addr_w(addr);
                    writeln!(writer, "Breakpoint #{id} set at ${addr:0addr_w$X}")?;
                } else {
                    writeln!(writer, "Usage: break <hex_addr>")?;
                }
            }
            "del" => {
                if let (Some(insp), Some(id)) = (
                    machine.inspector(),
                    tokens.get(1).and_then(|t| t.parse::<u32>().ok()),
                ) {
                    insp.clear_breakpoint(id);
                    writeln!(writer, "Cleared breakpoint #{id}")?;
                }
            }
            "bp" => {
                if let Some(insp) = machine.inspector() {
                    let bps = insp.list_breakpoints();
                    if bps.is_empty() {
                        writeln!(writer, "(no breakpoints)")?;
                    } else {
                        for bp in bps {
                            let addr_w = default_addr_w(bp.addr);
                            writeln!(
                                writer,
                                "  #{} cpu={} ${:0addr_w$X} {:?} enabled={}",
                                bp.id, bp.cpu_id, bp.addr, bp.kind, bp.enabled
                            )?;
                        }
                    }
                }
            }
            "video" => {
                if let Some(insp) = machine.inspector() {
                    let v = insp.inspect_video_state();
                    writeln!(
                        writer,
                        "Video frame={} scanline={} dot={} palettes={} layers={} oam={}",
                        v.frame,
                        v.scanline,
                        v.dot,
                        v.palettes_rgba.len(),
                        v.layers.len(),
                        v.oam_summary.len()
                    )?;
                }
            }
            "reset" => {
                machine.reset(ResetKind::Soft);
                writeln!(writer, "Soft reset issued.")?;
            }
            "q" | "quit" | "exit" => break,
            other => writeln!(writer, "Unknown command '{other}' (type 'help')")?,
        }
    }
    Ok(())
}

fn parse_hex_addr(s: &str) -> Option<u32> {
    let t = s
        .trim()
        .trim_start_matches("0x")
        .trim_start_matches("0X")
        .trim_start_matches('$');
    u32::from_str_radix(t, 16).ok()
}

/// Top-level entry point for `wasmulator debug`.
pub fn execute_debug(args: &DebugArgs, factory: &dyn MachineFactory) -> Result<(), CliError> {
    let system = resolve_system_id(
        args.system.as_deref(),
        &args.media,
        &[
            args.cart_b.as_ref(),
            args.floppy_a.as_ref(),
            args.floppy_b.as_ref(),
            args.hdd.as_ref(),
            args.cassette.as_ref(),
        ],
    )?;
    let (media_path, mut extra_media_slots) = collect_all_media_slots(
        system,
        &args.media,
        args.save.as_ref(),
        args.cart_b.as_ref(),
        args.floppy_a.as_ref(),
        args.floppy_b.as_ref(),
        args.cassette.as_ref(),
    )?;
    crate::cli::append_optional_device_media_slots(
        system,
        media_path.as_deref(),
        &mut extra_media_slots,
        args.mc0.as_ref(),
        args.mc1.as_ref(),
        args.hdd.as_ref(),
    )?;
    let config = MachineLaunchConfig {
        system,
        media_path,
        extra_media_slots,
        bios_slots: parse_firmware_specs(&args.bios, &args.firmware),
        profile: if system == SystemId::Pc98 {
            args.pc98_profile.clone().or_else(|| args.profile.clone())
        } else {
            args.profile.clone()
        },
        region: args.region.clone(),
        mapper: args.mapper.clone(),
        msx_audio: args.msx_audio,
        moonsound: args.moonsound,
        snes_pseudo_hires: args.snes_pseudo_hires,
        snes_deinterlace: args.snes_deinterlace.clone(),
        snes_mouse_port: args.snes_mouse_port,
        nds_3d_scale: args.nds_3d_scale,
        nds_lcd_correction: args.nds_lcd_correction,
        psp_3d_scale: args.psp_3d_scale,
        psp_wasm_jit: args.psp_wasm_jit,
        native_jit: args.native_jit,
        psp_lcd_correction: args.psp_lcd_correction,
        gba_lcd_color_correction: args.gba_lcd_color_correction,
        gb_palette: args.gb_palette.clone(),
        gb_color_correction: resolve_gb_color_correction(
            args.gb_color_correction,
            args.no_gb_color_correction,
        ),
        psx_scale: args.psx_scale,
        psx_pgxp: resolve_bool_override(args.psx_pgxp, args.no_psx_pgxp),
        psx_dither: resolve_bool_override(args.psx_dither, args.no_psx_dither),
        psx_controller: args.psx_controller.clone(),
        pce_color_space: args.pce_color_space.clone(),
        pce_sprite_limit: resolve_bool_override(args.pce_sprite_limit, args.no_pce_sprite_limit),
        pce_pad_mode: args.pce_pad_mode.clone(),
        pce_turbo_i: args.pce_turbo_i,
        pce_turbo_ii: args.pce_turbo_ii,
        pc88_mode: args.pc88_mode.clone(),
        pc88_scanlines: args.pc88_scanlines,
        pc88_disk_index: args.pc88_disk_index,
        pc88_disk2_index: args.pc88_disk2_index,
        md_pad_mode: args.md_pad_mode.clone(),
        md_deinterlace: args.md_deinterlace.clone(),
        md_composite_blend: args.md_composite_blend,
        md_sprite_limit: resolve_bool_override(args.md_sprite_limit, args.no_md_sprite_limit),
        md_ym2612_ladder: resolve_bool_override(args.md_ym2612_ladder, args.no_md_ym2612_ladder),
        sms_fm_mode: args.sms_fm_mode.clone(),
        sms_sprite_limit: resolve_bool_override(args.sms_sprite_limit, args.no_sms_sprite_limit),
        sms_gg_lcd_cc: resolve_bool_override(args.sms_gg_lcd_cc, args.no_sms_gg_lcd_cc),
        x68k_ram_mb: args.x68k_ram_mb,
        x68k_text: resolve_bool_override(args.x68k_text, args.no_x68k_text),
        x68k_gvram: resolve_bool_override(args.x68k_gvram, args.no_x68k_gvram),
        x68k_sprites: resolve_bool_override(args.x68k_sprites, args.no_x68k_sprites),
        x68k_bg: resolve_bool_override(args.x68k_bg, args.no_x68k_bg),
        x68k_extended_sprites: args.x68k_extended_sprites,
        x68k_save_path: if system == SystemId::X68k {
            args.save.clone()
        } else {
            None
        },
        pc98_sound: args.pc98_sound.clone(),
        pc98_scanlines: args.pc98_scanlines,
        pc98_disk_index: args.pc98_disk_index,
        pc98_disk2_index: args.pc98_disk2_index,
        n64_scale: args.n64_scale,
        n64_rsp_mode: args.n64_rsp.clone(),
        n64_rdp_mode: args.n64_rdp.clone(),
        n64_expansion_pak: resolve_bool_override(args.n64_expansion_pak, args.no_n64_expansion_pak),
        n64_vi_aa_divot: resolve_bool_override(args.n64_vi_aa_divot, args.no_n64_vi_aa_divot),
        n64_vi_gamma: resolve_bool_override(args.n64_vi_gamma, args.no_n64_vi_gamma),
        n64_widescreen: args.n64_widescreen,
        n64_pak: args.n64_pak.clone(),
        n64_wasm_jit: args.n64_wasm_jit,
        dc_scale: args.dc_scale,
        dc_cable: args.dc_cable.clone(),
        dc_oit: resolve_bool_override(args.dc_oit, args.no_dc_oit),
        dc_modifier_volumes: resolve_bool_override(
            args.dc_modifier_volumes,
            args.no_dc_modifier_volumes,
        ),
        dc_widescreen: args.dc_widescreen,
        dc_show_vmu_lcd: resolve_bool_override(args.dc_vmu_lcd, args.no_dc_vmu_lcd),
        dc_maple: args.dc_maple.clone(),
        dc_wasm_jit: args.dc_wasm_jit,
        saturn_scale: args.saturn_scale,
        saturn_mesh_smooth: resolve_bool_override(
            args.saturn_mesh_smooth,
            args.no_saturn_mesh_smooth,
        ),
        saturn_deinterlace_bob: resolve_bool_override(
            args.saturn_deinterlace_bob,
            args.no_saturn_deinterlace_bob,
        ),
        saturn_cart_slot: args.saturn_cart.clone(),
        saturn_pad_mode: resolve_saturn_pad_mode(args.saturn_3d_pad, args.no_saturn_3d_pad),
        saturn_wasm_jit: args.saturn_wasm_jit,
        sega32x_pad_mode: resolve_sega32x_pad_mode(
            args.sega32x_six_button,
            args.no_sega32x_six_button,
        ),
        sega32x_composite_blend: resolve_bool_override(
            args.sega32x_composite,
            args.no_sega32x_composite,
        ),
        sega32x_wasm_jit: args.sega32x_wasm_jit,
        neogeo_mode: args.neogeo_mode.clone(),
        neogeo_crop_overscan: resolve_bool_override(
            args.neogeo_crop_overscan,
            args.no_neogeo_crop_overscan,
        ),
        neogeo_sprite_limit: resolve_bool_override(
            args.neogeo_sprite_limit,
            args.no_neogeo_sprite_limit,
        ),
        neogeo_bios_mode: args.neogeo_bios_mode.clone(),
        neogeo_dip_switches: args.neogeo_dip,
        cps_board: args.cps_board.clone(),
        cps_rotation: args.cps_rotation.clone(),
        cps_tate_rotate_controls: resolve_bool_override(
            args.cps_tate_rotate_controls,
            args.no_cps_tate_rotate_controls,
        ),
        cps_players: args.cps_players,
        cps_qsound_echo: resolve_bool_override(args.cps_qsound_echo, args.no_cps_qsound_echo),
        cps_dips: args.cps_dips.clone(),
        ws_orientation: args.ws_orientation.clone(),
        ws_auto_rotate_controls: resolve_bool_override(
            args.ws_auto_rotate_controls,
            args.no_ws_auto_rotate_controls,
        ),
        ws_lcd_color_correction: resolve_bool_override(
            args.ws_lcd_color_correction,
            args.no_ws_lcd_color_correction,
        ),
        ws_lcd_persistence: resolve_bool_override(
            args.ws_lcd_persistence,
            args.no_ws_lcd_persistence,
        ),
        ws_mono_palette: args.ws_mono_palette.clone(),
        ngp_language: args.ngp_language.clone(),
        ngp_lcd_color_correction: resolve_bool_override(
            args.ngp_lcd_color_correction,
            args.no_ngp_lcd_color_correction,
        ),
        ngp_mono_palette: args.ngp_mono_palette.clone(),
        ngp_bios_mode: args.ngp_bios_mode.clone(),
        vb_stereo_mode: args.vb_stereo_mode.clone(),
        vb_eye_select: args.vb_eye_select.clone(),
        vb_anaglyph_ghosting: args.vb_anaglyph_ghosting,
        vb_parallax_scale: args.vb_parallax_scale,
        dos_ram_mb: args.dos_ram_mb,
        dos_cga_composite: resolve_bool_override(args.dos_cga_composite, args.no_dos_cga_composite),
        dos_wasm_jit: args.dos_wasm_jit,
        dos_save_path: if system == SystemId::Dos {
            args.save.clone()
        } else {
            None
        },
        fmtowns_ram_mb: args.fmtowns_ram_mb,
        fmtowns_scanlines: args.fmtowns_scanlines.clone(),
        fmtowns_wasm_jit: args.fmtowns_wasm_jit,
        fmtowns_save_path: if system == SystemId::FmTowns {
            args.save.clone()
        } else {
            None
        },
        mcd_pad_mode: args.mcd_pad_mode.clone(),
        mcd_deinterlace: args.mcd_deinterlace.clone(),
        mcd_composite_blend: resolve_bool_override(
            args.mcd_composite_blend,
            args.no_mcd_composite_blend,
        ),
        mcd_bram_cart: resolve_bool_override(args.mcd_bram_cart, args.no_mcd_bram_cart),
        c64_sid_model: args.c64_sid_model.clone(),
        c64_digi_boost: resolve_bool_override(args.c64_digi_boost, args.no_c64_digi_boost),
        c64_show_borders: resolve_bool_override(args.c64_show_borders, args.no_c64_show_borders),
        c64_joy_swap: resolve_bool_override(args.c64_joy_swap, args.no_c64_joy_swap),
        c64_mouse_1351: resolve_bool_override(args.c64_mouse_1351, args.no_c64_mouse_1351),
        c64_true_drive_1541: resolve_bool_override(
            args.c64_true_drive_1541,
            args.no_c64_true_drive_1541,
        ),
        c64_save_path: if system == SystemId::C64 {
            args.save.clone()
        } else {
            None
        },
        amiga_chip_ram_kb: args.amiga_chip_ram_kb,
        amiga_slow_ram_kb: args.amiga_slow_ram_kb,
        amiga_fast_ram_mb: args.amiga_fast_ram_mb,
        amiga_deinterlace: args.amiga_deinterlace.clone(),
        amiga_audio_filter: args.amiga_audio_filter.clone(),
        amiga_stereo_sep: args.amiga_stereo_sep,
        amiga_floppy_turbo: resolve_bool_override(
            args.amiga_floppy_turbo,
            args.no_amiga_floppy_turbo,
        ),
        amiga_cd32_pad: resolve_bool_override(args.amiga_cd32_pad, args.no_amiga_cd32_pad),
        amiga_save_path: if system == SystemId::Amiga {
            args.save.clone()
        } else {
            None
        },
        coleco_sgm: resolve_bool_override(args.coleco_sgm, args.no_coleco_sgm),
        coleco_sprite_limit: resolve_bool_override(
            args.coleco_sprite_limit,
            args.no_coleco_sprite_limit,
        ),
        coleco_overscan_border: resolve_bool_override(
            args.coleco_overscan_border,
            args.no_coleco_overscan_border,
        ),
        coleco_bios_mode: args.coleco_bios_mode.clone(),
        coleco_controller: args.coleco_controller.clone(),
        atari_model: args.atari_model.clone(),
        atari_phosphor_blend: resolve_bool_override(
            args.atari_phosphor_blend,
            args.no_atari_phosphor_blend,
        ),
        atari_artifact_colors: resolve_bool_override(
            args.atari_artifact_colors,
            args.no_atari_artifact_colors,
        ),
        atari_controller: args.atari_controller.clone(),
        atari_pokey: args.atari_pokey.clone(),
        atari_hsc: resolve_bool_override(args.atari_hsc, args.no_atari_hsc),
        lynx_model: args.lynx_model.clone(),
        lynx_orientation: args.lynx_orientation.clone(),
        lynx_auto_rotate_controls: resolve_bool_override(
            args.lynx_auto_rotate_controls,
            args.no_lynx_auto_rotate_controls,
        ),
        lynx_lcd_color_correction: resolve_bool_override(
            args.lynx_lcd_color_correction,
            args.no_lynx_lcd_color_correction,
        ),
        lynx_lcd_grid: resolve_bool_override(args.lynx_lcd_grid, args.no_lynx_lcd_grid),
        lynx_bios_mode: args.lynx_bios_mode.clone(),
        smoke_case: None,
        writable_file_backing: true,
    };
    let mut machine = factory.create(&config)?;
    mount_launch_assets(&mut *machine, &config)?;
    let cheats: CheatEngine = parse_cheat_specs(system, &args.cheats)?;
    if cheats.table().has_active_cheats() {
        machine.sync_cheats(cheats.table());
        if system == SystemId::Psp {
            if let Some(insp) = machine.inspector() {
                cheats.apply_frame_to_inspector(insp);
            }
        }
    }

    let res = if let Some(addr) = &args.gdb {
        run_gdb_server(&mut *machine, addr)
    } else {
        let stdin = io::stdin();
        let stdout = io::stdout();
        run_interactive_repl(&mut *machine, stdin.lock(), stdout.lock())
    };
    flush_x68k_persistent_save(&mut *machine, &config)?;
    flush_pc98_persistent_media(&mut *machine, &config)?;
    flush_dos_persistent_media(&mut *machine, &config)?;
    flush_fmtowns_persistent_media(&mut *machine, &config)?;
    flush_c64_persistent_media(&mut *machine, &config)?;
    flush_amiga_persistent_media(&mut *machine, &config)?;
    machine.flush_persistent_storage()?;
    res
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mock::MockMachine;
    use std::io::Cursor;

    #[test]
    fn rsp_packet_framing_checksum_and_escaping() {
        let raw = b"OK$#}*data";
        let framed = frame_rsp_packet(raw);
        assert_eq!(framed[0], b'$');
        let parsed = parse_rsp_packet(&framed).unwrap();
        assert_eq!(parsed, raw);

        // Tampering with checksum must be rejected.
        let mut corrupt = framed.clone();
        let last = corrupt.len() - 1;
        corrupt[last] = if corrupt[last] == b'0' { b'1' } else { b'0' };
        assert!(parse_rsp_packet(&corrupt).is_err());
    }

    #[test]
    fn gdb_session_handles_regs_memory_step_breakpoints_and_detach() {
        let mut machine = MockMachine::new();
        let mut session = GdbSession::new();

        assert_eq!(
            session.handle_command(&mut machine, "?").unwrap(),
            RspAction::Reply(String::from("S05"))
        );

        // Read all regs (A, X, Y, SP, P = 1B each; PC = 2B LE => 7 bytes = 14 hex chars)
        let RspAction::Reply(regs_hex) = session.handle_command(&mut machine, "g").unwrap() else {
            panic!("expected reply");
        };
        assert_eq!(regs_hex.len(), 14);
        assert!(regs_hex.ends_with("00c0")); // PC = 0xC000 LE

        // Write memory at $0010 and read it back
        assert_eq!(
            session.handle_command(&mut machine, "M10,2:dead").unwrap(),
            RspAction::Reply(String::from("OK"))
        );
        assert_eq!(
            session.handle_command(&mut machine, "m10,2").unwrap(),
            RspAction::Reply(String::from("dead"))
        );

        // Set & clear software breakpoint
        assert_eq!(
            session.handle_command(&mut machine, "Z0,c001,1").unwrap(),
            RspAction::Reply(String::from("OK"))
        );
        assert_eq!(machine.breakpoints.len(), 1);

        // Single step advances PC from $C000 -> $C001
        assert_eq!(
            session.handle_command(&mut machine, "s").unwrap(),
            RspAction::Reply(String::from("S05"))
        );
        assert_eq!(machine.pc, 0xC001);

        assert_eq!(
            session.handle_command(&mut machine, "z0,c001,1").unwrap(),
            RspAction::Reply(String::from("OK"))
        );
        assert!(machine.breakpoints.is_empty());

        // Clean detach
        assert_eq!(
            session.handle_command(&mut machine, "D").unwrap(),
            RspAction::Detach(String::from("OK"))
        );
    }

    #[test]
    fn interactive_repl_steps_inspects_and_quits() {
        let mut machine = MockMachine::new();
        let script = "regs\ndisasm C000 3\nbreak C001\nstep 1\nmem 0000 16\nvideo\nquit\n";
        let mut out = Vec::new();
        run_interactive_repl(&mut machine, Cursor::new(script), &mut out).unwrap();
        let text = String::from_utf8(out).unwrap();
        assert!(text.contains("PC=0xC000"));
        assert!(text.contains("NOP"));
        assert!(text.contains("Breakpoint #1 set at $C001"));
        assert!(text.contains("bp=Some(1)"));
        assert!(text.contains("Video frame="));
    }

    #[test]
    fn gdb_wire_session_breakpoint_continue_and_detach() {
        let mut machine = MockMachine::new();
        let mut client_wire = Vec::new();
        for cmd in ["?", "qSupported", "Z0,c002,1", "c", "D"] {
            client_wire.extend_from_slice(&frame_rsp_packet(cmd.as_bytes()));
        }

        let mut reader = Cursor::new(client_wire);
        let mut server_wire = Vec::new();
        serve_gdb_io(&mut machine, &mut reader, &mut server_wire).unwrap();
        assert_eq!(machine.pc, 0xC002);

        // Parse all framed replies emitted by the stub.
        let mut replies = Vec::new();
        let mut idx = 0usize;
        while idx < server_wire.len() {
            if server_wire[idx] == b'$' {
                let end = server_wire[idx..]
                    .iter()
                    .position(|&b| b == b'#')
                    .map(|off| idx + off + 3)
                    .unwrap();
                let payload = parse_rsp_packet(&server_wire[idx..end]).unwrap();
                replies.push(String::from_utf8(payload).unwrap());
                idx = end;
            } else {
                idx += 1;
            }
        }

        assert_eq!(replies.len(), 5);
        assert_eq!(replies[0], "S05");
        assert!(replies[1].contains("swbreak+"));
        assert_eq!(replies[2], "OK");
        assert_eq!(replies[3], "S05");
        assert_eq!(replies[4], "OK");
    }

    #[cfg(feature = "sys-msx")]
    #[test]
    fn gdb_session_handles_z80_msx_registers_xml_slots_and_breakpoints() {
        use wasmulator_msx::profile::firmware_ids;
        use wasmulator_msx::MsxMachine;

        let mut bios = vec![0u8; 32 * 1024];
        // $0000: DI (F3), LD A, $C0 (3E C0), OUT ($A8), A (D3 A8), LD A, $42 (3E 42), JP $0007 (C3 07 00)
        bios[0..10].copy_from_slice(&[0xF3, 0x3E, 0xC0, 0xD3, 0xA8, 0x3E, 0x42, 0xC3, 0x07, 0x00]);
        let mut machine = MsxMachine::new();
        machine.mount_firmware(firmware_ids::MAIN, bios).unwrap();
        machine.reset(ResetKind::Hard);

        let mut session = GdbSession::new();
        // target.xml advertises Z80 architecture and 16/8-bit registers
        let RspAction::Reply(xml) = session
            .handle_command(&mut machine, "qXfer:features:read:target.xml:0,1000")
            .unwrap()
        else {
            panic!("expected target.xml reply");
        };
        assert!(xml.starts_with('l'));
        assert!(xml.contains("<architecture>z80</architecture>"));
        assert!(xml.contains("name=\"af\" bitsize=\"16\""));
        assert!(xml.contains("name=\"i\" bitsize=\"8\""));

        // `g` returns 12*2 + 5*1 + 2 = 31 bytes = 62 hex chars
        let RspAction::Reply(g_hex) = session.handle_command(&mut machine, "g").unwrap() else {
            panic!("expected g reply");
        };
        assert_eq!(g_hex.len(), 62);

        // `p5` reads PC (16-bit LE = 0000), `P6=3412` writes IX = 0x1234, `Pc=5a` writes I = 0x5A
        assert_eq!(
            session.handle_command(&mut machine, "p5").unwrap(),
            RspAction::Reply(String::from("0000"))
        );
        assert_eq!(
            session.handle_command(&mut machine, "P6=3412").unwrap(),
            RspAction::Reply(String::from("OK"))
        );
        assert_eq!(
            session.handle_command(&mut machine, "p6").unwrap(),
            RspAction::Reply(String::from("3412"))
        );
        assert_eq!(
            session.handle_command(&mut machine, "Pc=5a").unwrap(),
            RspAction::Reply(String::from("OK"))
        );
        assert_eq!(
            session.handle_command(&mut machine, "pc").unwrap(),
            RspAction::Reply(String::from("5a"))
        );

        // `m0,5` reads active SLOTS space at $0000 (BIOS opcodes!)
        assert_eq!(
            session.handle_command(&mut machine, "m0,5").unwrap(),
            RspAction::Reply(String::from("f33ec0d3a8"))
        );

        // Single-step 3 instructions to map Page 3 = RAM, then write/read $C010 via `M`/`m`
        for _ in 0..3 {
            assert_eq!(
                session.handle_command(&mut machine, "s").unwrap(),
                RspAction::Reply(String::from("S05"))
            );
        }
        assert_eq!(
            session
                .handle_command(&mut machine, "Mc010,2:beef")
                .unwrap(),
            RspAction::Reply(String::from("OK"))
        );
        assert_eq!(
            session.handle_command(&mut machine, "mc010,2").unwrap(),
            RspAction::Reply(String::from("beef"))
        );

        // Round-trip `G` preserves modified registers
        let RspAction::Reply(snapshot_g) = session.handle_command(&mut machine, "g").unwrap()
        else {
            panic!("expected g reply");
        };
        assert_eq!(
            session
                .handle_command(&mut machine, &format!("G{snapshot_g}"))
                .unwrap(),
            RspAction::Reply(String::from("OK"))
        );
        assert_eq!(machine.cpu().ix, 0x1234);
        assert_eq!(machine.cpu().i, 0x5A);
    }

    #[cfg(feature = "sys-snes")]
    #[test]
    fn gdb_session_handles_65816_snes_registers_xml_24bit_mem_and_breakpoints() {
        use crate::factory::build_snes_bench_smoke_rom;
        use wasmulator_snes::SnesMachine;

        let mut machine = SnesMachine::new();
        machine
            .load_rom_bytes(&build_snes_bench_smoke_rom())
            .unwrap();

        let mut session = GdbSession::new();
        // target.xml advertises w65816 architecture and all 10 65C816 registers
        let RspAction::Reply(xml) = session
            .handle_command(&mut machine, "qXfer:features:read:target.xml:0,1000")
            .unwrap()
        else {
            panic!("expected target.xml reply");
        };
        assert!(xml.starts_with('l'));
        assert!(xml.contains("<architecture>w65816</architecture>"));
        for reg in [
            "name=\"a\" bitsize=\"16\"",
            "name=\"x\" bitsize=\"16\"",
            "name=\"y\" bitsize=\"16\"",
            "name=\"s\" bitsize=\"16\"",
            "name=\"d\" bitsize=\"16\"",
            "name=\"pc\" bitsize=\"16\"",
            "name=\"pbr\" bitsize=\"8\"",
            "name=\"dbr\" bitsize=\"8\"",
            "name=\"p\" bitsize=\"8\"",
            "name=\"e\" bitsize=\"8\"",
        ] {
            assert!(xml.contains(reg), "target.xml missing {reg}");
        }

        // `g` returns 6*2 + 4*1 = 16 bytes = 32 hex chars
        let RspAction::Reply(g_hex) = session.handle_command(&mut machine, "g").unwrap() else {
            panic!("expected g reply");
        };
        assert_eq!(g_hex.len(), 32);

        // `p5` reads PC (0x8000 LE = 0080), `P6=80` writes PBR = 0x80, `P7=7e` writes DBR = 0x7E
        assert_eq!(
            session.handle_command(&mut machine, "p5").unwrap(),
            RspAction::Reply(String::from("0080"))
        );
        assert_eq!(
            session.handle_command(&mut machine, "P6=80").unwrap(),
            RspAction::Reply(String::from("OK"))
        );
        assert_eq!(
            session.handle_command(&mut machine, "p6").unwrap(),
            RspAction::Reply(String::from("80"))
        );
        assert_eq!(
            session.handle_command(&mut machine, "P7=7e").unwrap(),
            RspAction::Reply(String::from("OK"))
        );
        assert_eq!(machine.cpu().pbr(), 0x80);
        assert_eq!(machine.cpu().dbr(), 0x7E);

        // Restore PBR=00 and test 24-bit ROM reads ($008000 & $808000 = 78 18 FB E2 30)
        assert_eq!(
            session.handle_command(&mut machine, "P6=00").unwrap(),
            RspAction::Reply(String::from("OK"))
        );
        assert_eq!(
            session.handle_command(&mut machine, "m8000,5").unwrap(),
            RspAction::Reply(String::from("7818fbe230"))
        );
        assert_eq!(
            session.handle_command(&mut machine, "m808000,5").unwrap(),
            RspAction::Reply(String::from("7818fbe230"))
        );

        // 24-bit WRAM write at $7E0010 visible both at $7E0010 and low mirror $000010
        assert_eq!(
            session
                .handle_command(&mut machine, "M7e0010,2:cafe")
                .unwrap(),
            RspAction::Reply(String::from("OK"))
        );
        assert_eq!(
            session.handle_command(&mut machine, "m7e0010,2").unwrap(),
            RspAction::Reply(String::from("cafe"))
        );
        assert_eq!(
            session.handle_command(&mut machine, "m10,2").unwrap(),
            RspAction::Reply(String::from("cafe"))
        );

        // Single-step executes SEI ($78) at $00:8000 -> advances PC to $00:8001
        assert_eq!(
            session.handle_command(&mut machine, "s").unwrap(),
            RspAction::Reply(String::from("S05"))
        );
        assert_eq!(machine.cpu().pc24(), 0x00_8001);

        // 24-bit execute breakpoint at $00:8003 (SEP #$30) + continue stops cleanly
        assert_eq!(
            session.handle_command(&mut machine, "Z0,008003,1").unwrap(),
            RspAction::Reply(String::from("OK"))
        );
        let mut wire = Vec::new();
        for cmd in ["c", "p5", "z0,008003,1", "D"] {
            wire.extend_from_slice(&frame_rsp_packet(cmd.as_bytes()));
        }
        let mut reader = Cursor::new(wire);
        let mut out = Vec::new();
        serve_gdb_io(&mut machine, &mut reader, &mut out).unwrap();
        assert_eq!(machine.cpu().pc24(), 0x00_8003);
    }

    #[cfg(feature = "sys-nds")]
    #[test]
    fn gdb_session_handles_arm32_nds_dual_cpu_xml_32bit_mem_and_breakpoints() {
        use crate::factory::build_nds_bench_smoke_rom;
        use wasmulator_nds::NdsMachine;

        let mut machine = NdsMachine::new();
        machine.load_rom_bytes(build_nds_bench_smoke_rom()).unwrap();

        let mut session = GdbSession::new();

        // qfThreadInfo advertises both ARM9 (thread 1) and ARM7 (thread 2)
        assert_eq!(
            session
                .handle_command(&mut machine, "qfThreadInfo")
                .unwrap(),
            RspAction::Reply(String::from("m1,2"))
        );
        assert_eq!(
            session.handle_command(&mut machine, "qC").unwrap(),
            RspAction::Reply(String::from("QC1"))
        );

        // target.xml advertises ARM32 architecture and all 17 ARM core registers (`r0..r12, sp, lr, pc, cpsr`)
        let RspAction::Reply(xml) = session
            .handle_command(&mut machine, "qXfer:features:read:target.xml:0,1000")
            .unwrap()
        else {
            panic!("expected target.xml reply");
        };
        assert!(xml.starts_with('l'));
        assert!(xml.contains("<architecture>arm</architecture>"));
        for reg in [
            "name=\"r0\" bitsize=\"32\" regnum=\"0\"",
            "name=\"r12\" bitsize=\"32\" regnum=\"12\"",
            "name=\"sp\" bitsize=\"32\" regnum=\"13\"",
            "name=\"lr\" bitsize=\"32\" regnum=\"14\"",
            "name=\"pc\" bitsize=\"32\" regnum=\"15\"",
            "name=\"cpsr\" bitsize=\"32\" regnum=\"16\"",
        ] {
            assert!(xml.contains(reg), "target.xml missing {reg}");
        }

        // `g` returns 17 * 4 = 68 bytes = 136 hex chars
        let RspAction::Reply(g_hex) = session.handle_command(&mut machine, "g").unwrap() else {
            panic!("expected g reply");
        };
        assert_eq!(g_hex.len(), 136);

        // Read ARM9 PC (`pf` -> 0x0200_0000 LE = 00000002), write ARM9 R0 (`P0=...`)
        assert_eq!(
            session.handle_command(&mut machine, "pf").unwrap(),
            RspAction::Reply(String::from("00000002"))
        );
        assert_eq!(
            session.handle_command(&mut machine, "P0=78563412").unwrap(),
            RspAction::Reply(String::from("OK"))
        );
        assert_eq!(machine.arm9().reg(0), 0x1234_5678);

        // Switch thread to ARM7 (`Hg2`): read ARM7 PC (`pf` -> 0x0238_0000 LE = 00003802) & write R1
        assert_eq!(
            session.handle_command(&mut machine, "Hg2").unwrap(),
            RspAction::Reply(String::from("OK"))
        );
        assert_eq!(
            session.handle_command(&mut machine, "qC").unwrap(),
            RspAction::Reply(String::from("QC2"))
        );
        assert_eq!(
            session.handle_command(&mut machine, "pf").unwrap(),
            RspAction::Reply(String::from("00003802"))
        );
        assert_eq!(
            session.handle_command(&mut machine, "P1=efbeadde").unwrap(),
            RspAction::Reply(String::from("OK"))
        );
        assert_eq!(machine.arm7().reg(1), 0xDEAD_BEEF);

        // Switch back to ARM9 (`Hg1`) and test 32-bit MAIN_RAM / ARM9_BUS R/W
        assert_eq!(
            session.handle_command(&mut machine, "Hg1").unwrap(),
            RspAction::Reply(String::from("OK"))
        );
        assert_eq!(
            session
                .handle_command(&mut machine, "M02100100,4:cafebabe")
                .unwrap(),
            RspAction::Reply(String::from("OK"))
        );
        assert_eq!(
            session.handle_command(&mut machine, "m02100100,4").unwrap(),
            RspAction::Reply(String::from("cafebabe"))
        );

        // Single-step advances ARM9 PC from 0x0200_0000 -> 0x0200_0004
        assert_eq!(
            session.handle_command(&mut machine, "s").unwrap(),
            RspAction::Reply(String::from("S05"))
        );
        assert_eq!(machine.arm9().pc(), 0x0200_0004);

        // 32-bit execute breakpoint at 0x0200_000C + continue hits cleanly
        assert_eq!(
            session
                .handle_command(&mut machine, "Z0,0200000c,4")
                .unwrap(),
            RspAction::Reply(String::from("OK"))
        );
        let mut wire = Vec::new();
        for cmd in ["c", "pf", "z0,0200000c,4", "D"] {
            wire.extend_from_slice(&frame_rsp_packet(cmd.as_bytes()));
        }
        let mut reader = Cursor::new(wire);
        let mut out = Vec::new();
        serve_gdb_io(&mut machine, &mut reader, &mut out).unwrap();
        assert_eq!(machine.arm9().pc(), 0x0200_000C);
    }

    #[cfg(feature = "sys-gb")]
    #[test]
    fn gdb_session_handles_sm83_gb_registers_xml_mem_and_breakpoints() {
        use crate::factory::build_gb_bench_smoke_rom;
        use wasmulator_gb::GbMachine;

        let mut machine = GbMachine::new();
        machine.load_rom_bytes(&build_gb_bench_smoke_rom()).unwrap();

        let mut session = GdbSession::new();

        // target.xml advertises Z80/SM83 architecture and all 9 SM83 GDB registers
        let RspAction::Reply(xml) = session
            .handle_command(&mut machine, "qXfer:features:read:target.xml:0,1000")
            .unwrap()
        else {
            panic!("expected target.xml reply");
        };
        assert!(xml.starts_with('l'));
        assert!(xml.contains("<architecture>z80</architecture>"));
        for reg in [
            "name=\"af\" bitsize=\"16\"",
            "name=\"bc\" bitsize=\"16\"",
            "name=\"de\" bitsize=\"16\"",
            "name=\"hl\" bitsize=\"16\"",
            "name=\"sp\" bitsize=\"16\"",
            "name=\"pc\" bitsize=\"16\"",
            "name=\"ime\" bitsize=\"8\"",
            "name=\"ie\" bitsize=\"8\"",
            "name=\"if\" bitsize=\"8\"",
        ] {
            assert!(xml.contains(reg), "target.xml missing {reg}");
        }

        // `g` returns 6*2 + 3*1 = 15 bytes = 30 hex chars
        let RspAction::Reply(g_hex) = session.handle_command(&mut machine, "g").unwrap() else {
            panic!("expected g reply");
        };
        assert_eq!(g_hex.len(), 30);

        // `p5` reads PC (0x0100 LE = 0001), `P1=3412` writes BC = 0x1234
        assert_eq!(
            session.handle_command(&mut machine, "p5").unwrap(),
            RspAction::Reply(String::from("0001"))
        );
        assert_eq!(
            session.handle_command(&mut machine, "P1=3412").unwrap(),
            RspAction::Reply(String::from("OK"))
        );
        assert_eq!(machine.cpu().bc(), 0x1234);

        // `m100,4` reads ROM entry bytes (00 C3 50 01) and WRAM $C010 R/W works via CPU_BUS
        assert_eq!(
            session.handle_command(&mut machine, "m100,4").unwrap(),
            RspAction::Reply(String::from("00c35001"))
        );
        assert_eq!(
            session
                .handle_command(&mut machine, "Mc010,2:cafe")
                .unwrap(),
            RspAction::Reply(String::from("OK"))
        );
        assert_eq!(
            session.handle_command(&mut machine, "mc010,2").unwrap(),
            RspAction::Reply(String::from("cafe"))
        );

        // Single-step executes NOP at $0100 -> PC=$0101
        assert_eq!(
            session.handle_command(&mut machine, "s").unwrap(),
            RspAction::Reply(String::from("S05"))
        );
        assert_eq!(machine.cpu().pc, 0x0101);

        // Execute breakpoint at $0150 + continue stops cleanly after JP $0150
        assert_eq!(
            session.handle_command(&mut machine, "Z0,0150,1").unwrap(),
            RspAction::Reply(String::from("OK"))
        );
        let mut wire = Vec::new();
        for cmd in ["c", "p5", "z0,0150,1", "D"] {
            wire.extend_from_slice(&frame_rsp_packet(cmd.as_bytes()));
        }
        let mut reader = Cursor::new(wire);
        let mut out = Vec::new();
        serve_gdb_io(&mut machine, &mut reader, &mut out).unwrap();
        assert_eq!(machine.cpu().pc, 0x0150);
    }

    #[cfg(feature = "sys-psp")]
    #[test]
    fn gdb_session_handles_mips32_psp_registers_xml_32bit_mem_and_breakpoints() {
        use wasmulator_psp::PspMachine;

        let mut machine = PspMachine::new();
        let mut session = GdbSession::new();

        // qfThreadInfo advertises primary Allegrex CPU (thread 1)
        assert_eq!(
            session
                .handle_command(&mut machine, "qfThreadInfo")
                .unwrap(),
            RspAction::Reply(String::from("m1"))
        );
        assert_eq!(
            session.handle_command(&mut machine, "qC").unwrap(),
            RspAction::Reply(String::from("QC1"))
        );

        // target.xml advertises MIPS32 architecture with 32 GPRs, sr, lo, hi, bad, cause, pc, and FPU regs
        let RspAction::Reply(xml) = session
            .handle_command(&mut machine, "qXfer:features:read:target.xml:0,2000")
            .unwrap()
        else {
            panic!("expected target.xml reply");
        };
        assert!(xml.starts_with('l'));
        assert!(xml.contains("<architecture>mips</architecture>"));
        for reg in [
            "name=\"r0\" bitsize=\"32\" regnum=\"0\"",
            "name=\"r29\" bitsize=\"32\" regnum=\"29\" type=\"data_ptr\"",
            "name=\"r31\" bitsize=\"32\" regnum=\"31\"",
            "name=\"sr\" bitsize=\"32\" regnum=\"32\"",
            "name=\"lo\" bitsize=\"32\" regnum=\"33\"",
            "name=\"hi\" bitsize=\"32\" regnum=\"34\"",
            "name=\"bad\" bitsize=\"32\" regnum=\"35\"",
            "name=\"cause\" bitsize=\"32\" regnum=\"36\"",
            "name=\"pc\" bitsize=\"32\" regnum=\"37\" type=\"code_ptr\"",
            "name=\"f0\" bitsize=\"32\" regnum=\"38\" type=\"ieee_single\"",
            "name=\"f31\" bitsize=\"32\" regnum=\"69\" type=\"ieee_single\"",
            "name=\"fcsr\" bitsize=\"32\" regnum=\"70\"",
            "name=\"fir\" bitsize=\"32\" regnum=\"71\"",
        ] {
            assert!(xml.contains(reg), "target.xml missing {reg}");
        }

        // `g` returns 72 * 4 = 288 bytes = 576 hex chars
        let RspAction::Reply(g_hex) = session.handle_command(&mut machine, "g").unwrap() else {
            panic!("expected g reply");
        };
        assert_eq!(g_hex.len(), 576);

        // Read PC (`p25` -> reg 37 = 0x0890_0000 LE = 00009008), write $v0 (`P2=...`), write $f0 (`P26=...`)
        assert_eq!(
            session.handle_command(&mut machine, "p25").unwrap(),
            RspAction::Reply(String::from("00009008"))
        );
        assert_eq!(
            session.handle_command(&mut machine, "P2=78563412").unwrap(),
            RspAction::Reply(String::from("OK"))
        );
        assert_eq!(machine.cpu().gpr(2), 0x1234_5678);
        assert_eq!(
            session
                .handle_command(&mut machine, "P26=00005040")
                .unwrap(),
            RspAction::Reply(String::from("OK"))
        );
        assert_eq!(machine.cpu().fpu().read_bits(0), 3.25f32.to_bits());

        // 32-bit PSP_BUS memory write & read (both cached 0x08950000 and uncached 0x48950000 mirror)
        assert_eq!(
            session
                .handle_command(&mut machine, "M08950000,4:cafebabe")
                .unwrap(),
            RspAction::Reply(String::from("OK"))
        );
        assert_eq!(
            session.handle_command(&mut machine, "m08950000,4").unwrap(),
            RspAction::Reply(String::from("cafebabe"))
        );
        assert_eq!(
            session.handle_command(&mut machine, "m48950000,4").unwrap(),
            RspAction::Reply(String::from("cafebabe"))
        );

        // Single-step advances Allegrex PC from 0x0890_0000 -> 0x0890_0004
        assert_eq!(
            session.handle_command(&mut machine, "s").unwrap(),
            RspAction::Reply(String::from("S05"))
        );
        assert_eq!(machine.cpu().pc(), 0x0890_0004);

        // Software execute breakpoint at 0x0890_0010 + continue hits cleanly
        assert_eq!(
            session
                .handle_command(&mut machine, "Z0,08900010,4")
                .unwrap(),
            RspAction::Reply(String::from("OK"))
        );
        let mut wire = Vec::new();
        for cmd in ["c", "p25", "z0,08900010,4", "D"] {
            wire.extend_from_slice(&frame_rsp_packet(cmd.as_bytes()));
        }
        let mut reader = Cursor::new(wire);
        let mut out = Vec::new();
        serve_gdb_io(&mut machine, &mut reader, &mut out).unwrap();
        assert_eq!(machine.cpu().pc(), 0x0890_0010);
    }

    #[cfg(feature = "sys-psx")]
    #[test]
    fn gdb_session_handles_mips_r3000a_psx_registers_xml_mem_and_breakpoints() {
        use wasmulator_psx::PsxMachine;

        let mut machine = PsxMachine::new();
        let mut session = GdbSession::new();

        assert_eq!(
            session
                .handle_command(&mut machine, "qfThreadInfo")
                .unwrap(),
            RspAction::Reply(String::from("m1"))
        );
        assert_eq!(
            session.handle_command(&mut machine, "qC").unwrap(),
            RspAction::Reply(String::from("QC1"))
        );

        let RspAction::Reply(xml) = session
            .handle_command(&mut machine, "qXfer:features:read:target.xml:0,2000")
            .unwrap()
        else {
            panic!("expected target.xml reply");
        };
        assert!(xml.starts_with('l'));
        assert!(xml.contains("<architecture>mips</architecture>"));
        for reg in [
            "name=\"r0\" bitsize=\"32\" regnum=\"0\"",
            "name=\"r29\" bitsize=\"32\" regnum=\"29\" type=\"data_ptr\"",
            "name=\"r31\" bitsize=\"32\" regnum=\"31\"",
            "name=\"sr\" bitsize=\"32\" regnum=\"32\"",
            "name=\"lo\" bitsize=\"32\" regnum=\"33\"",
            "name=\"hi\" bitsize=\"32\" regnum=\"34\"",
            "name=\"bad\" bitsize=\"32\" regnum=\"35\"",
            "name=\"cause\" bitsize=\"32\" regnum=\"36\"",
            "name=\"pc\" bitsize=\"32\" regnum=\"37\" type=\"code_ptr\"",
        ] {
            assert!(xml.contains(reg), "PSX target.xml missing {reg}");
        }
        assert!(!xml.contains("org.gnu.gdb.mips.fpu"));

        // `g` returns 38 * 4 = 152 bytes = 304 hex chars
        let RspAction::Reply(g_hex) = session.handle_command(&mut machine, "g").unwrap() else {
            panic!("expected g reply");
        };
        assert_eq!(g_hex.len(), 304);

        // Initial smoke PS-X EXE entry PC = 0x8001_0000 LE = 00000180
        assert_eq!(
            session.handle_command(&mut machine, "p25").unwrap(),
            RspAction::Reply(String::from("00000180"))
        );
        assert_eq!(
            session.handle_command(&mut machine, "P2=78563412").unwrap(),
            RspAction::Reply(String::from("OK"))
        );
        assert_eq!(machine.cpu().gpr(2), 0x1234_5678);

        // 32-bit PSX_BUS memory write & read across KSEG0 (0x8002_0080) and KSEG1 (0xA002_0080)
        assert_eq!(
            session
                .handle_command(&mut machine, "M80020080,4:deadbeef")
                .unwrap(),
            RspAction::Reply(String::from("OK"))
        );
        assert_eq!(
            session.handle_command(&mut machine, "m80020080,4").unwrap(),
            RspAction::Reply(String::from("deadbeef"))
        );
        assert_eq!(
            session.handle_command(&mut machine, "ma0020080,4").unwrap(),
            RspAction::Reply(String::from("deadbeef"))
        );

        // Single-step advances R3000A PC from 0x8001_0000 -> 0x8001_0004
        assert_eq!(
            session.handle_command(&mut machine, "s").unwrap(),
            RspAction::Reply(String::from("S05"))
        );
        assert_eq!(machine.cpu().pc(), 0x8001_0004);

        // Software execute breakpoint at 0x8001_0010 + continue hits cleanly
        assert_eq!(
            session
                .handle_command(&mut machine, "Z0,80010010,4")
                .unwrap(),
            RspAction::Reply(String::from("OK"))
        );
        let mut wire = Vec::new();
        for cmd in ["c", "p25", "z0,80010010,4", "D"] {
            wire.extend_from_slice(&frame_rsp_packet(cmd.as_bytes()));
        }
        let mut reader = Cursor::new(wire);
        let mut out = Vec::new();
        serve_gdb_io(&mut machine, &mut reader, &mut out).unwrap();
        assert_eq!(machine.cpu().pc(), 0x8001_0010);
    }

    #[cfg(feature = "sys-pce")]
    #[test]
    fn gdb_session_handles_huc6280_pce_registers_xml_mem_and_breakpoints() {
        use wasmulator_pce::PceMachine;

        let mut machine = PceMachine::new();
        machine
            .load_hucard_bytes(&crate::factory::build_pce_bench_smoke_rom())
            .unwrap();
        let mut session = GdbSession::new();

        assert_eq!(
            session
                .handle_command(&mut machine, "qfThreadInfo")
                .unwrap(),
            RspAction::Reply(String::from("m1"))
        );

        let RspAction::Reply(xml) = session
            .handle_command(&mut machine, "qXfer:features:read:target.xml:0,2000")
            .unwrap()
        else {
            panic!("expected target.xml reply");
        };
        assert!(xml.starts_with('l'));
        assert!(xml.contains("<architecture>huc6280</architecture>"));
        for reg in [
            "name=\"pc\" bitsize=\"16\" regnum=\"0\" type=\"code_ptr\"",
            "name=\"a\" bitsize=\"8\" regnum=\"1\"",
            "name=\"sp\" bitsize=\"8\" regnum=\"4\" type=\"data_ptr\"",
            "name=\"mpr0\" bitsize=\"8\" regnum=\"6\"",
            "name=\"mpr7\" bitsize=\"8\" regnum=\"13\"",
        ] {
            assert!(xml.contains(reg), "PCE target.xml missing {reg}");
        }

        // `g` returns 2 + 18 = 20 bytes = 40 hex chars
        let RspAction::Reply(g_hex) = session.handle_command(&mut machine, "g").unwrap() else {
            panic!("expected g reply");
        };
        assert_eq!(g_hex.len(), 40);

        // Initial smoke HuCard entry PC = 0xE000 LE = 00e0
        assert_eq!(
            session.handle_command(&mut machine, "p0").unwrap(),
            RspAction::Reply(String::from("00e0"))
        );
        // Write A = 0x5A (reg #1) and MPR1 = 0xF8 (reg #7)
        assert_eq!(
            session.handle_command(&mut machine, "P1=5a").unwrap(),
            RspAction::Reply(String::from("OK"))
        );
        assert_eq!(machine.cpu().a, 0x5A);
        assert_eq!(
            session.handle_command(&mut machine, "P7=f8").unwrap(),
            RspAction::Reply(String::from("OK"))
        );
        assert_eq!(machine.cpu().mpr[1], 0xF8);

        // Logical CPU_BUS write & read to Work RAM at $2040
        assert_eq!(
            session
                .handle_command(&mut machine, "M2040,4:deadbeef")
                .unwrap(),
            RspAction::Reply(String::from("OK"))
        );
        assert_eq!(
            session.handle_command(&mut machine, "m2040,4").unwrap(),
            RspAction::Reply(String::from("deadbeef"))
        );

        // Single-step advances HuC6280 PC from $E000 (SEI = 1B) -> $E001 (CSH)
        assert_eq!(
            session.handle_command(&mut machine, "s").unwrap(),
            RspAction::Reply(String::from("S05"))
        );
        assert_eq!(machine.cpu().pc, 0xE001);

        // Execute breakpoint at $E006 (TAM #$01 -> next instr) + continue hits cleanly
        assert_eq!(
            session.handle_command(&mut machine, "Z0,e006,1").unwrap(),
            RspAction::Reply(String::from("OK"))
        );
        let mut wire = Vec::new();
        for cmd in ["c", "p0", "z0,e006,1", "D"] {
            wire.extend_from_slice(&frame_rsp_packet(cmd.as_bytes()));
        }
        let mut reader = Cursor::new(wire);
        let mut out = Vec::new();
        serve_gdb_io(&mut machine, &mut reader, &mut out).unwrap();
        assert_eq!(machine.cpu().pc, 0xE006);
    }

    #[cfg(feature = "sys-pc88")]
    #[test]
    fn gdb_session_handles_dual_z80_pc88_registers_xml_mem_and_breakpoints() {
        use wasmulator_core_api::MemoryBlockStorage;
        use wasmulator_pc88::{build_synthetic_smoke_d88, Pc88Machine};

        let mut machine = Pc88Machine::new();
        machine
            .mount_media(
                0,
                Box::new(MemoryBlockStorage::new_writable(build_synthetic_smoke_d88())),
            )
            .unwrap();
        machine.reset(ResetKind::Hard);

        let mut session = GdbSession::new();

        // Dual-Z80 threads: thread 1 = Main Z80, thread 2 = Sub Z80 (FDD)
        assert_eq!(
            session
                .handle_command(&mut machine, "qfThreadInfo")
                .unwrap(),
            RspAction::Reply(String::from("m1,2"))
        );
        assert_eq!(
            session.handle_command(&mut machine, "qC").unwrap(),
            RspAction::Reply(String::from("QC1"))
        );

        // target.xml advertises Z80 architecture and 16/8-bit registers
        let RspAction::Reply(xml) = session
            .handle_command(&mut machine, "qXfer:features:read:target.xml:0,1000")
            .unwrap()
        else {
            panic!("expected target.xml reply");
        };
        assert!(xml.starts_with('l'));
        assert!(xml.contains("<architecture>z80</architecture>"));
        assert!(xml.contains("name=\"af\" bitsize=\"16\""));
        assert!(xml.contains("name=\"i\" bitsize=\"8\""));

        // `g` returns 12*2 + 5*1 + 2 = 31 bytes = 62 hex chars
        let RspAction::Reply(g_hex) = session.handle_command(&mut machine, "g").unwrap() else {
            panic!("expected g reply");
        };
        assert_eq!(g_hex.len(), 62);

        // Main Z80 PC = $0000 LE; write IX = 0x1234 (`P6=3412`) and read back
        assert_eq!(
            session.handle_command(&mut machine, "p5").unwrap(),
            RspAction::Reply(String::from("0000"))
        );
        assert_eq!(
            session.handle_command(&mut machine, "P6=3412").unwrap(),
            RspAction::Reply(String::from("OK"))
        );
        assert_eq!(machine.main_cpu().ix, 0x1234);

        // Main bus read (`m0,4` reads HLE Main ROM reset vector: F3 C3 A0 00) & Main RAM R/W at $B080
        assert_eq!(
            session.handle_command(&mut machine, "m0,4").unwrap(),
            RspAction::Reply(String::from("f3c3a000"))
        );
        assert_eq!(
            session
                .handle_command(&mut machine, "Mb080,2:beef")
                .unwrap(),
            RspAction::Reply(String::from("OK"))
        );
        assert_eq!(
            session.handle_command(&mut machine, "mb080,2").unwrap(),
            RspAction::Reply(String::from("beef"))
        );

        // Switch thread to Sub Z80 (`Hg2`): write Sub IX (`P6=7856`) and Sub-RAM at `$4010`
        assert_eq!(
            session.handle_command(&mut machine, "Hg2").unwrap(),
            RspAction::Reply(String::from("OK"))
        );
        assert_eq!(
            session.handle_command(&mut machine, "qC").unwrap(),
            RspAction::Reply(String::from("QC2"))
        );
        assert_eq!(
            session.handle_command(&mut machine, "P6=7856").unwrap(),
            RspAction::Reply(String::from("OK"))
        );
        assert_eq!(machine.sub_cpu().ix, 0x5678);
        assert_eq!(
            session
                .handle_command(&mut machine, "M4010,2:cafe")
                .unwrap(),
            RspAction::Reply(String::from("OK"))
        );
        assert_eq!(
            session.handle_command(&mut machine, "m4010,2").unwrap(),
            RspAction::Reply(String::from("cafe"))
        );

        // Switch back to Main Z80 (`Hg1`), step, and hit breakpoint at `$C000` (IPL boot entry!)
        assert_eq!(
            session.handle_command(&mut machine, "Hg1").unwrap(),
            RspAction::Reply(String::from("OK"))
        );
        assert_eq!(
            session.handle_command(&mut machine, "s").unwrap(),
            RspAction::Reply(String::from("S05"))
        );
        assert_eq!(machine.main_cpu().pc, 0x0001);

        assert_eq!(
            session.handle_command(&mut machine, "Z0,c000,1").unwrap(),
            RspAction::Reply(String::from("OK"))
        );
        let mut wire = Vec::new();
        for cmd in ["c", "p5", "z0,c000,1", "D"] {
            wire.extend_from_slice(&frame_rsp_packet(cmd.as_bytes()));
        }
        let mut reader = Cursor::new(wire);
        let mut out = Vec::new();
        serve_gdb_io(&mut machine, &mut reader, &mut out).unwrap();
        assert_eq!(machine.main_cpu().pc, 0xC000);
    }

    #[cfg(feature = "sys-md")]
    #[test]
    fn gdb_session_handles_m68k_big_endian_md_registers_xml_mem_and_breakpoints() {
        use wasmulator_md::{build_synthetic_smoke_rom, MdMachine};

        let mut machine = MdMachine::new();
        machine
            .load_cartridge_bytes(&build_synthetic_smoke_rom())
            .unwrap();
        let mut session = GdbSession::new();

        // qfThreadInfo advertises both M68000 (thread 1) and Z80 Sound Sub-CPU (thread 2)
        assert_eq!(
            session
                .handle_command(&mut machine, "qfThreadInfo")
                .unwrap(),
            RspAction::Reply(String::from("m1,2"))
        );

        let RspAction::Reply(xml) = session
            .handle_command(&mut machine, "qXfer:features:read:target.xml:0,2000")
            .unwrap()
        else {
            panic!("expected target.xml reply");
        };
        assert!(xml.starts_with('l'));
        assert!(xml.contains("<architecture>m68k</architecture>"));
        assert!(xml.contains("org.gnu.gdb.m68k.core"));
        for reg in [
            "name=\"d0\" bitsize=\"32\" regnum=\"0\"",
            "name=\"d7\" bitsize=\"32\" regnum=\"7\"",
            "name=\"a0\" bitsize=\"32\" regnum=\"8\"",
            "name=\"a7\" bitsize=\"32\" regnum=\"15\" type=\"data_ptr\"",
            "name=\"sr\" bitsize=\"32\" regnum=\"16\"",
            "name=\"pc\" bitsize=\"32\" regnum=\"17\" type=\"code_ptr\"",
        ] {
            assert!(xml.contains(reg), "MD target.xml missing {reg}");
        }

        // `g` returns 18 * 4 = 72 bytes = 144 hex chars (32-bit big-endian!)
        let RspAction::Reply(g_hex) = session.handle_command(&mut machine, "g").unwrap() else {
            panic!("expected g reply");
        };
        assert_eq!(g_hex.len(), 144);
        // Entry PC = 0x0000_0200 big-endian -> "00000200"
        assert_eq!(
            session.handle_command(&mut machine, "p11").unwrap(),
            RspAction::Reply(String::from("00000200"))
        );
        // Initial SSP (A7, reg 15 = 0xf) = 0x00FF_FE00 big-endian -> "00fffe00"
        assert_eq!(
            session.handle_command(&mut machine, "pf").unwrap(),
            RspAction::Reply(String::from("00fffe00"))
        );

        // Big-endian write/read of D0 (`P0=12345678`) and SR (`P10=00002700`)
        assert_eq!(
            session.handle_command(&mut machine, "P0=12345678").unwrap(),
            RspAction::Reply(String::from("OK"))
        );
        assert_eq!(machine.m68k().d[0], 0x1234_5678);
        assert_eq!(
            session.handle_command(&mut machine, "p0").unwrap(),
            RspAction::Reply(String::from("12345678"))
        );

        // 24-bit BUS_68K read of ROM vector ($000000..$000007 = SSP + PC) and WRAM R/W at $FF0080
        assert_eq!(
            session.handle_command(&mut machine, "m0,8").unwrap(),
            RspAction::Reply(String::from("00fffe0000000200"))
        );
        assert_eq!(
            session
                .handle_command(&mut machine, "Mff0080,4:cafebabe")
                .unwrap(),
            RspAction::Reply(String::from("OK"))
        );
        assert_eq!(
            session.handle_command(&mut machine, "mff0080,4").unwrap(),
            RspAction::Reply(String::from("cafebabe"))
        );

        // Switch to Z80 Sound Sub-CPU (`Hg2`): advertises Z80 target.xml and Z80 RAM R/W
        assert_eq!(
            session.handle_command(&mut machine, "Hg2").unwrap(),
            RspAction::Reply(String::from("OK"))
        );
        let RspAction::Reply(z_xml) = session
            .handle_command(&mut machine, "qXfer:features:read:target.xml:0,2000")
            .unwrap()
        else {
            panic!("expected Z80 target.xml reply");
        };
        assert!(z_xml.contains("<architecture>z80</architecture>"));
        assert_eq!(
            session.handle_command(&mut machine, "M10,2:beef").unwrap(),
            RspAction::Reply(String::from("OK"))
        );
        assert_eq!(
            session.handle_command(&mut machine, "m10,2").unwrap(),
            RspAction::Reply(String::from("beef"))
        );

        // Switch back to M68000 (`Hg1`), step 1 instruction (10-byte MOVE.L -> PC = 0x00020A), hit BP
        assert_eq!(
            session.handle_command(&mut machine, "Hg1").unwrap(),
            RspAction::Reply(String::from("OK"))
        );
        assert_eq!(
            session.handle_command(&mut machine, "s").unwrap(),
            RspAction::Reply(String::from("S05"))
        );
        assert_eq!(machine.m68k().pc, 0x0000_020A);

        assert_eq!(
            session.handle_command(&mut machine, "Z0,000210,2").unwrap(),
            RspAction::Reply(String::from("OK"))
        );
        let mut wire = Vec::new();
        for cmd in ["c", "p11", "z0,000210,2", "D"] {
            wire.extend_from_slice(&frame_rsp_packet(cmd.as_bytes()));
        }
        let mut reader = Cursor::new(wire);
        let mut out = Vec::new();
        serve_gdb_io(&mut machine, &mut reader, &mut out).unwrap();
        assert_eq!(machine.m68k().pc, 0x0000_0210);
    }

    #[cfg(feature = "sys-sms")]
    #[test]
    fn gdb_session_handles_z80_sms_registers_xml_mem_and_breakpoints() {
        use wasmulator_sms::{build_synthetic_sms_smoke_rom, SmsMachine};

        let mut machine = SmsMachine::new();
        machine
            .load_rom_bytes(&build_synthetic_sms_smoke_rom())
            .unwrap();
        let mut session = GdbSession::new();

        assert_eq!(
            session
                .handle_command(&mut machine, "qfThreadInfo")
                .unwrap(),
            RspAction::Reply(String::from("m1"))
        );

        let RspAction::Reply(xml) = session
            .handle_command(&mut machine, "qXfer:features:read:target.xml:0,1000")
            .unwrap()
        else {
            panic!("expected target.xml reply");
        };
        assert!(xml.starts_with('l'));
        assert!(xml.contains("<architecture>z80</architecture>"));
        assert!(xml.contains("name=\"af\" bitsize=\"16\""));
        assert!(xml.contains("name=\"pc\" bitsize=\"16\""));

        // `g` returns 31 bytes = 62 hex chars (matching MSX/PC-88 Z80 RSP layout)
        let RspAction::Reply(g_hex) = session.handle_command(&mut machine, "g").unwrap() else {
            panic!("expected g reply");
        };
        assert_eq!(g_hex.len(), 62);

        // PC = $0000 LE; write IX = 0x1234 (`P6=3412`) and read back
        assert_eq!(
            session.handle_command(&mut machine, "p5").unwrap(),
            RspAction::Reply(String::from("0000"))
        );
        assert_eq!(
            session.handle_command(&mut machine, "P6=3412").unwrap(),
            RspAction::Reply(String::from("OK"))
        );
        assert_eq!(machine.cpu().ix, 0x1234);

        // CPU_BUS read of reset vector ($0000: DI = F3, IM 1 = ED 56) & WRAM R/W at $C040
        assert_eq!(
            session.handle_command(&mut machine, "m0,3").unwrap(),
            RspAction::Reply(String::from("f3ed56"))
        );
        assert_eq!(
            session
                .handle_command(&mut machine, "Mc040,2:beef")
                .unwrap(),
            RspAction::Reply(String::from("OK"))
        );
        assert_eq!(
            session.handle_command(&mut machine, "mc040,2").unwrap(),
            RspAction::Reply(String::from("beef"))
        );

        // Single-step DI ($0000 -> $0001) then continue to execute breakpoint at $0100
        assert_eq!(
            session.handle_command(&mut machine, "s").unwrap(),
            RspAction::Reply(String::from("S05"))
        );
        assert_eq!(machine.cpu().pc, 0x0001);

        assert_eq!(
            session.handle_command(&mut machine, "Z0,0100,1").unwrap(),
            RspAction::Reply(String::from("OK"))
        );
        let mut wire = Vec::new();
        for cmd in ["c", "p5", "z0,0100,1", "D"] {
            wire.extend_from_slice(&frame_rsp_packet(cmd.as_bytes()));
        }
        let mut reader = Cursor::new(wire);
        let mut out = Vec::new();
        serve_gdb_io(&mut machine, &mut reader, &mut out).unwrap();
        assert_eq!(machine.cpu().pc, 0x0100);
    }

    #[cfg(feature = "sys-pc98")]
    #[test]
    fn gdb_session_handles_i386_pc98_registers_xml_phys_mem_and_breakpoints() {
        use wasmulator_core_api::MemoryBlockStorage;
        use wasmulator_pc98::Pc98Machine;

        let mut machine = Pc98Machine::new();
        machine
            .mount_media(
                0,
                Box::new(MemoryBlockStorage::new_writable(
                    crate::factory::build_pc98_bench_smoke_fdi(),
                )),
            )
            .unwrap();
        machine.reset(ResetKind::Hard);

        let mut session = GdbSession::new();
        assert_eq!(
            session
                .handle_command(&mut machine, "qfThreadInfo")
                .unwrap(),
            RspAction::Reply(String::from("m1"))
        );

        let RspAction::Reply(xml) = session
            .handle_command(&mut machine, "qXfer:features:read:target.xml:0,2000")
            .unwrap()
        else {
            panic!("expected target.xml reply");
        };
        assert!(xml.starts_with('l'));
        assert!(xml.contains("<architecture>i386</architecture>"));
        assert!(xml.contains("org.gnu.gdb.i386.core"));
        for reg in [
            "name=\"eax\" bitsize=\"32\" regnum=\"0\"",
            "name=\"esp\" bitsize=\"32\" regnum=\"4\" type=\"data_ptr\"",
            "name=\"eip\" bitsize=\"32\" regnum=\"8\" type=\"code_ptr\"",
            "name=\"eflags\" bitsize=\"32\" regnum=\"9\"",
            "name=\"cs\" bitsize=\"32\" regnum=\"10\"",
            "name=\"ss\" bitsize=\"32\" regnum=\"11\"",
            "name=\"gs\" bitsize=\"32\" regnum=\"15\"",
        ] {
            assert!(xml.contains(reg), "PC-98 target.xml missing {reg}");
        }

        // `g` returns 16 * 4 = 64 bytes = 128 hex chars (32-bit LE i386 core regs)
        let RspAction::Reply(g_hex) = session.handle_command(&mut machine, "g").unwrap() else {
            panic!("expected g reply");
        };
        assert_eq!(g_hex.len(), 128);

        // IPL entry EIP = 0x0000_0000 (`p8`), CS = 0x1FC0 (`pa` = c01f0000)
        assert_eq!(
            session.handle_command(&mut machine, "p8").unwrap(),
            RspAction::Reply(String::from("00000000"))
        );
        assert_eq!(
            session.handle_command(&mut machine, "pa").unwrap(),
            RspAction::Reply(String::from("c01f0000"))
        );

        // Write EAX = 0x1234_5678 (`P0=78563412`) and verify round-trip + `G` packet
        assert_eq!(
            session.handle_command(&mut machine, "P0=78563412").unwrap(),
            RspAction::Reply(String::from("OK"))
        );
        assert_eq!(
            session.handle_command(&mut machine, "p0").unwrap(),
            RspAction::Reply(String::from("78563412"))
        );
        let RspAction::Reply(g_snap) = session.handle_command(&mut machine, "g").unwrap() else {
            panic!("expected g reply");
        };
        assert_eq!(
            session
                .handle_command(&mut machine, &format!("G{g_snap}"))
                .unwrap(),
            RspAction::Reply(String::from("OK"))
        );

        // PHYS_BUS read of IPL signature at 0x1FC00 (`eb 06 90 90 49 50 4c 31`) & Conv RAM R/W
        assert_eq!(
            session.handle_command(&mut machine, "m1fc00,8").unwrap(),
            RspAction::Reply(String::from("eb06909049504c31"))
        );
        assert_eq!(
            session
                .handle_command(&mut machine, "M2000,4:deadbeef")
                .unwrap(),
            RspAction::Reply(String::from("OK"))
        );
        assert_eq!(
            session.handle_command(&mut machine, "m2000,4").unwrap(),
            RspAction::Reply(String::from("deadbeef"))
        );

        // Single-step executes JMP SHORT +6 at 1FC0:0000 -> EIP = 0x0008
        assert_eq!(
            session.handle_command(&mut machine, "s").unwrap(),
            RspAction::Reply(String::from("S05"))
        );
        assert_eq!(machine.cpu().state().eip, 0x0008);

        // Software execute breakpoint at EIP=0x000A (MOV AX, 0x0A00) + continue stops cleanly
        assert_eq!(
            session.handle_command(&mut machine, "Z0,a,1").unwrap(),
            RspAction::Reply(String::from("OK"))
        );
        let mut wire = Vec::new();
        for cmd in ["c", "p8", "z0,a,1", "D"] {
            wire.extend_from_slice(&frame_rsp_packet(cmd.as_bytes()));
        }
        let mut reader = Cursor::new(wire);
        let mut out = Vec::new();
        serve_gdb_io(&mut machine, &mut reader, &mut out).unwrap();
        assert_eq!(machine.cpu().state().eip, 0x000A);
    }

    #[cfg(feature = "sys-n64")]
    #[test]
    fn gdb_session_handles_mips64_n64_registers_xml_memory_threads_and_breakpoints() {
        use wasmulator_n64::N64Machine;

        let mut machine = N64Machine::new();
        let initial_pc = machine.cpu().pc();
        let initial_pc32 = initial_pc as u32;

        let mut session = GdbSession::new();
        // 2 threads: 1 = VR4300i (MIPS64), 2 = RSP (RCP)
        assert_eq!(
            session
                .handle_command(&mut machine, "qfThreadInfo")
                .unwrap(),
            RspAction::Reply(String::from("m1,2"))
        );

        let RspAction::Reply(xml) = session
            .handle_command(&mut machine, "qXfer:features:read:target.xml:0,4000")
            .unwrap()
        else {
            panic!("expected target.xml reply");
        };
        assert!(xml.starts_with('l'));
        assert!(xml.contains("<architecture>mips:4300</architecture>"));
        assert!(xml.contains("org.gnu.gdb.mips.cpu"));
        assert!(xml.contains("org.gnu.gdb.mips.cp0"));
        assert!(xml.contains("org.gnu.gdb.mips.fpu"));
        for reg in [
            "name=\"r0\" bitsize=\"64\" regnum=\"0\"",
            "name=\"r29\" bitsize=\"64\" regnum=\"29\" type=\"data_ptr\"",
            "name=\"r31\" bitsize=\"64\" regnum=\"31\"",
            "name=\"sr\" bitsize=\"64\" regnum=\"32\"",
            "name=\"lo\" bitsize=\"64\" regnum=\"33\"",
            "name=\"hi\" bitsize=\"64\" regnum=\"34\"",
            "name=\"bad\" bitsize=\"64\" regnum=\"35\"",
            "name=\"cause\" bitsize=\"64\" regnum=\"36\"",
            "name=\"pc\" bitsize=\"64\" regnum=\"37\" type=\"code_ptr\"",
            "name=\"f0\" bitsize=\"64\" regnum=\"38\" type=\"ieee_double\"",
            "name=\"f31\" bitsize=\"64\" regnum=\"69\" type=\"ieee_double\"",
            "name=\"fcsr\" bitsize=\"32\" regnum=\"70\"",
            "name=\"fir\" bitsize=\"32\" regnum=\"71\"",
        ] {
            assert!(xml.contains(reg), "N64 MIPS64 target.xml missing {reg}");
        }

        // `g` returns 70 × 8B + 2 × 4B = 568 bytes = 1136 hex chars (big-endian MIPS64).
        let RspAction::Reply(g_hex) = session.handle_command(&mut machine, "g").unwrap() else {
            panic!("expected g reply");
        };
        assert_eq!(g_hex.len(), 1136);

        // Read PC (`p25` = regnum 37): big-endian 64-bit canonical KSEG0 sign-extended value.
        assert_eq!(
            session.handle_command(&mut machine, "p25").unwrap(),
            RspAction::Reply(format!("{initial_pc:016x}"))
        );

        // Read FIR (`p47` = regnum 71, 32-bit BE): VR4300i FCR0 = 0x0000_0B00.
        assert_eq!(
            session.handle_command(&mut machine, "p47").unwrap(),
            RspAction::Reply(String::from("00000b00"))
        );

        // Write $t0 (regnum 8) = 0x0000000012345678 via `P8=...` and verify BE 64-bit round-trip.
        assert_eq!(
            session
                .handle_command(&mut machine, "P8=0000000012345678")
                .unwrap(),
            RspAction::Reply(String::from("OK"))
        );
        assert_eq!(
            session.handle_command(&mut machine, "p8").unwrap(),
            RspAction::Reply(String::from("0000000012345678"))
        );
        let RspAction::Reply(g_snap) = session.handle_command(&mut machine, "g").unwrap() else {
            panic!("expected g reply");
        };
        assert_eq!(
            session
                .handle_command(&mut machine, &format!("G{g_snap}"))
                .unwrap(),
            RspAction::Reply(String::from("OK"))
        );

        // RDRAM read/write accepts both 64-bit sign-extended KSEG0 and 32-bit KSEG1 addresses.
        assert_eq!(
            session
                .handle_command(&mut machine, "Mffffffff80002000,4:cafebabe")
                .unwrap(),
            RspAction::Reply(String::from("OK"))
        );
        assert_eq!(
            session.handle_command(&mut machine, "ma0002000,4").unwrap(),
            RspAction::Reply(String::from("cafebabe"))
        );

        // Single-step advances VR4300i PC by 4 bytes.
        assert_eq!(
            session.handle_command(&mut machine, "s").unwrap(),
            RspAction::Reply(String::from("S05"))
        );
        assert_eq!(machine.cpu().pc() as u32, initial_pc32.wrapping_add(4));

        // Software execute breakpoint using 64-bit KSEG0 address + continue hits cleanly.
        let bp_pc = initial_pc.wrapping_add(12);
        let bp_cmd = format!("Z0,{bp_pc:016x},4");
        assert_eq!(
            session.handle_command(&mut machine, &bp_cmd).unwrap(),
            RspAction::Reply(String::from("OK"))
        );
        let mut wire = Vec::new();
        let clear_cmd = format!("z0,{bp_pc:016x},4");
        for cmd in ["c", "p25", clear_cmd.as_str(), "D"] {
            wire.extend_from_slice(&frame_rsp_packet(cmd.as_bytes()));
        }
        let mut reader = Cursor::new(wire);
        let mut out = Vec::new();
        serve_gdb_io(&mut machine, &mut reader, &mut out).unwrap();
        assert_eq!(machine.cpu().pc(), bp_pc);

        // Thread 2 switch inspects RSP (34 × 32-bit = 272 hex chars + SP_DMEM R/W).
        assert_eq!(
            session.handle_command(&mut machine, "Hg2").unwrap(),
            RspAction::Reply(String::from("OK"))
        );
        let RspAction::Reply(rsp_g) = session.handle_command(&mut machine, "g").unwrap() else {
            panic!("expected RSP g reply");
        };
        assert_eq!(rsp_g.len(), 34 * 8);
        assert_eq!(
            session
                .handle_command(&mut machine, "M00000010,4:11223344")
                .unwrap(),
            RspAction::Reply(String::from("OK"))
        );
        assert_eq!(
            session.handle_command(&mut machine, "m00000010,4").unwrap(),
            RspAction::Reply(String::from("11223344"))
        );
    }

    #[cfg(feature = "sys-dc")]
    #[test]
    fn gdb_session_dc_dual_cpu_sh4_and_arm7di_target_xml_regs_memory_step_and_bp() {
        let mut machine = wasmulator_dc::DcMachine::new();
        let initial_pc = machine.cpu().pc();
        let mut session = GdbSession::new();

        // Dual CPU threads: thread 1 = SH-4, thread 2 = ARM7DI AICA.
        assert_eq!(
            session
                .handle_command(&mut machine, "qfThreadInfo")
                .unwrap(),
            RspAction::Reply(String::from("m1,2"))
        );
        assert_eq!(
            session.handle_command(&mut machine, "T1").unwrap(),
            RspAction::Reply(String::from("OK"))
        );
        assert_eq!(
            session.handle_command(&mut machine, "T2").unwrap(),
            RspAction::Reply(String::from("OK"))
        );

        // Thread 1 target.xml exposes `<architecture>sh4</architecture>` + core & FPU/bank regs.
        let RspAction::Reply(xml) = session
            .handle_command(&mut machine, "qXfer:features:read:target.xml:0,4000")
            .unwrap()
        else {
            panic!("expected target.xml reply");
        };
        assert!(xml.starts_with('l'));
        assert!(xml.contains("<architecture>sh4</architecture>"));
        assert!(xml.contains("org.gnu.gdb.sh.core"));
        assert!(xml.contains("org.gnu.gdb.sh.fpu"));
        for reg_name in [
            "name=\"r0\"",
            "name=\"r15\"",
            "name=\"pc\"",
            "name=\"pr\"",
            "name=\"gbr\"",
            "name=\"vbr\"",
            "name=\"mach\"",
            "name=\"macl\"",
            "name=\"sr\"",
            "name=\"fpul\"",
            "name=\"fpscr\"",
            "name=\"fr0\"",
            "name=\"fr15\"",
            "name=\"xf0\"",
            "name=\"xf15\"",
            "name=\"r0_bank\"",
            "name=\"r7_bank\"",
        ] {
            assert!(xml.contains(reg_name), "SH-4 target.xml missing {reg_name}");
        }

        // `g` returns 65 × 4B = 260 bytes = 520 hex chars (little-endian SH-4).
        let RspAction::Reply(g_hex) = session.handle_command(&mut machine, "g").unwrap() else {
            panic!("expected SH-4 g reply");
        };
        assert_eq!(g_hex.len(), 65 * 8);

        // Read PC (`p10` = regnum 16): little-endian 32-bit hex.
        assert_eq!(
            session.handle_command(&mut machine, "p10").unwrap(),
            RspAction::Reply(bytes_to_hex_lower(&initial_pc.to_le_bytes()))
        );

        // Write R4 (regnum 4) = 0x12345678 (LE: 78563412) and verify round-trip.
        assert_eq!(
            session.handle_command(&mut machine, "P4=78563412").unwrap(),
            RspAction::Reply(String::from("OK"))
        );
        assert_eq!(
            session.handle_command(&mut machine, "p4").unwrap(),
            RspAction::Reply(String::from("78563412"))
        );

        // SH-4 Main RAM read/write across P1 (`0x8C...`) and uncached P2 (`0xAC...`) mirrors.
        assert_eq!(
            session
                .handle_command(&mut machine, "M8c020000,4:efbeadde")
                .unwrap(),
            RspAction::Reply(String::from("OK"))
        );
        assert_eq!(
            session.handle_command(&mut machine, "mac020000,4").unwrap(),
            RspAction::Reply(String::from("efbeadde"))
        );

        // Single-step advances SH-4 PC cleanly.
        assert_eq!(
            session.handle_command(&mut machine, "s").unwrap(),
            RspAction::Reply(String::from("S05"))
        );
        assert_ne!(machine.cpu().pc(), initial_pc);

        // Switch to Thread 2 (AICA ARM7DI): `<architecture>arm</architecture>`, 17 × 32-bit regs,
        // and AICA 2 MiB Wave RAM R/W at `0x0000_0000`.
        assert_eq!(
            session.handle_command(&mut machine, "Hg2").unwrap(),
            RspAction::Reply(String::from("OK"))
        );
        let RspAction::Reply(arm_xml) = session
            .handle_command(&mut machine, "qXfer:features:read:target.xml:0,4000")
            .unwrap()
        else {
            panic!("expected ARM7DI target.xml reply");
        };
        assert!(arm_xml.contains("<architecture>arm</architecture>"));
        assert!(arm_xml.contains("org.gnu.gdb.arm.core"));

        let RspAction::Reply(arm_g) = session.handle_command(&mut machine, "g").unwrap() else {
            panic!("expected ARM7DI g reply");
        };
        assert_eq!(arm_g.len(), 17 * 8);

        assert_eq!(
            session
                .handle_command(&mut machine, "M00000100,4:44332211")
                .unwrap(),
            RspAction::Reply(String::from("OK"))
        );
        assert_eq!(
            session.handle_command(&mut machine, "m00000100,4").unwrap(),
            RspAction::Reply(String::from("44332211"))
        );
        // Same AICA Wave RAM visible from SH-4 at 0x0080_0100 (`Hg1`).
        assert_eq!(
            session.handle_command(&mut machine, "Hg1").unwrap(),
            RspAction::Reply(String::from("OK"))
        );
        assert_eq!(
            session.handle_command(&mut machine, "m00800100,4").unwrap(),
            RspAction::Reply(String::from("44332211"))
        );
    }

    #[cfg(feature = "sys-saturn")]
    #[test]
    fn gdb_session_saturn_thread_extra_info_returns_hex_thread_names() {
        let mut machine = wasmulator_saturn::SaturnMachine::new();
        let mut session = GdbSession::new();
        assert_eq!(
            session
                .handle_command(&mut machine, "qfThreadInfo")
                .unwrap(),
            RspAction::Reply(String::from("m1,2,3,4"))
        );
        let expected = [
            ("1", "Master SH-2"),
            ("2", "Slave SH-2"),
            ("3", "SCU DSP"),
            ("4", "M68k SCSP"),
        ];
        for (tid, name) in expected {
            let RspAction::Reply(hex) = session
                .handle_command(&mut machine, &format!("qThreadExtraInfo,{tid}"))
                .unwrap()
            else {
                panic!("expected reply for tid {tid}");
            };
            let decoded = String::from_utf8(hex_to_bytes(&hex).unwrap()).unwrap();
            assert_eq!(decoded, name);
        }
        assert_eq!(
            session
                .handle_command(&mut machine, "qThreadExtraInfo,5")
                .unwrap(),
            RspAction::Reply(String::from("E01"))
        );
        assert_eq!(
            session
                .handle_command(&mut machine, "qThreadExtraInfo,0")
                .unwrap(),
            RspAction::Reply(String::from("E01"))
        );
    }

    #[cfg(feature = "sys-32x")]
    #[test]
    fn gdb_session_32x_thread_extra_info_returns_hex_thread_names() {
        let mut machine = wasmulator_32x::Sega32xMachine::new();
        let mut session = GdbSession::new();
        assert_eq!(
            session
                .handle_command(&mut machine, "qfThreadInfo")
                .unwrap(),
            RspAction::Reply(String::from("m1,2,3,4"))
        );
        let expected = [
            ("1", "M68000"),
            ("2", "Z80"),
            ("3", "Master SH-2"),
            ("4", "Slave SH-2"),
        ];
        for (tid, name) in expected {
            let RspAction::Reply(hex) = session
                .handle_command(&mut machine, &format!("qThreadExtraInfo,{tid}"))
                .unwrap()
            else {
                panic!("expected reply for tid {tid}");
            };
            let decoded = String::from_utf8(hex_to_bytes(&hex).unwrap()).unwrap();
            assert_eq!(decoded, name);
        }
        assert_eq!(
            session
                .handle_command(&mut machine, "qThreadExtraInfo,5")
                .unwrap(),
            RspAction::Reply(String::from("E01"))
        );
        assert_eq!(
            session
                .handle_command(&mut machine, "qThreadExtraInfo,0")
                .unwrap(),
            RspAction::Reply(String::from("E01"))
        );
    }

    #[cfg(feature = "sys-dos")]
    #[test]
    fn gdb_session_dos_i386_registers_memory_and_repl() {
        let factory = crate::factory::DefaultMachineFactory;
        let cfg = MachineLaunchConfig::new(SystemId::Dos, None);
        let mut machine = factory.create(&cfg).unwrap();
        let mut session = GdbSession::new();

        assert_eq!(
            session
                .handle_command(&mut *machine, "qfThreadInfo")
                .unwrap(),
            RspAction::Reply(String::from("m1"))
        );
        let RspAction::Reply(xml) = session
            .handle_command(&mut *machine, "qXfer:features:read:target.xml:0,4000")
            .unwrap()
        else {
            panic!("expected DOS target.xml reply");
        };
        assert!(xml.contains("<architecture>i386</architecture>"));
        assert!(xml.contains("org.gnu.gdb.i386.core"));

        // Write EAX (regnum 0) = 0x12345678 (LE: 78563412) and verify round-trip.
        assert_eq!(
            session
                .handle_command(&mut *machine, "P0=78563412")
                .unwrap(),
            RspAction::Reply(String::from("OK"))
        );
        assert_eq!(
            session.handle_command(&mut *machine, "p0").unwrap(),
            RspAction::Reply(String::from("78563412"))
        );

        // Read/write conventional RAM through GDB M/m packets.
        assert_eq!(
            session
                .handle_command(&mut *machine, "M00001000,4:deadbeef")
                .unwrap(),
            RspAction::Reply(String::from("OK"))
        );
        assert_eq!(
            session
                .handle_command(&mut *machine, "m00001000,4")
                .unwrap(),
            RspAction::Reply(String::from("deadbeef"))
        );

        let mut out = Vec::new();
        run_interactive_repl(&mut *machine, Cursor::new("cpu\nregs\ns 1\nq\n"), &mut out).unwrap();
        let text = String::from_utf8(out).unwrap();
        assert!(text.contains("x86 (8086/286/386DX)"));
        assert!(text.contains("EAX=0x12345678"));
    }

    #[cfg(feature = "sys-fmtowns")]
    #[test]
    fn gdb_session_fmtowns_i386_registers_memory_and_repl() {
        let factory = crate::factory::DefaultMachineFactory;
        let cfg = MachineLaunchConfig::new(SystemId::FmTowns, None);
        let mut machine = factory.create(&cfg).unwrap();
        let mut session = GdbSession::new();

        assert_eq!(
            session
                .handle_command(&mut *machine, "qfThreadInfo")
                .unwrap(),
            RspAction::Reply(String::from("m1"))
        );
        let RspAction::Reply(xml) = session
            .handle_command(&mut *machine, "qXfer:features:read:target.xml:0,4000")
            .unwrap()
        else {
            panic!("expected FM Towns target.xml reply");
        };
        assert!(xml.contains("<architecture>i386</architecture>"));
        assert!(xml.contains("org.gnu.gdb.i386.core"));

        assert_eq!(
            session
                .handle_command(&mut *machine, "P0=cafebabe")
                .unwrap(),
            RspAction::Reply(String::from("OK"))
        );
        assert_eq!(
            session.handle_command(&mut *machine, "p0").unwrap(),
            RspAction::Reply(String::from("cafebabe"))
        );

        // Read/write FM Towns Main RAM through GDB M/m packets.
        assert_eq!(
            session
                .handle_command(&mut *machine, "M00002000,4:11223344")
                .unwrap(),
            RspAction::Reply(String::from("OK"))
        );
        assert_eq!(
            session
                .handle_command(&mut *machine, "m00002000,4")
                .unwrap(),
            RspAction::Reply(String::from("11223344"))
        );

        let mut out = Vec::new();
        run_interactive_repl(&mut *machine, Cursor::new("cpu\nregs\ns 1\nq\n"), &mut out).unwrap();
        let text = String::from_utf8(out).unwrap();
        assert!(text.contains("80386DX (FM Towns)"));
        assert!(text.contains("EAX=0xBEBAFECA"));
    }

    #[cfg(feature = "sys-mcd")]
    #[test]
    fn gdb_session_mcd_triple_cpu_threads_memory_and_repl() {
        let mut machine = wasmulator_mcd::McdMachine::new();
        let mut session = GdbSession::new();

        assert_eq!(
            session
                .handle_command(&mut machine, "qfThreadInfo")
                .unwrap(),
            RspAction::Reply(String::from("m1,2,3"))
        );
        for (tid, name) in [("1", "Main M68000"), ("2", "Sub M68000"), ("3", "Z80")] {
            let RspAction::Reply(hex) = session
                .handle_command(&mut machine, &format!("qThreadExtraInfo,{tid}"))
                .unwrap()
            else {
                panic!("expected reply for tid {tid}");
            };
            let decoded = String::from_utf8(hex_to_bytes(&hex).unwrap()).unwrap();
            assert_eq!(decoded, name);
        }

        // Thread 1 (Main M68k, big-endian)
        assert_eq!(
            session.handle_command(&mut machine, "Hg1").unwrap(),
            RspAction::Reply(String::from("OK"))
        );
        let RspAction::Reply(xml0) = session
            .handle_command(&mut machine, "qXfer:features:read:target.xml:0,4000")
            .unwrap()
        else {
            panic!("expected Main 68k target.xml");
        };
        assert!(xml0.contains("<architecture>m68k</architecture>"));
        assert_eq!(
            session.handle_command(&mut machine, "P0=12345678").unwrap(),
            RspAction::Reply(String::from("OK"))
        );
        assert_eq!(
            session.handle_command(&mut machine, "p0").unwrap(),
            RspAction::Reply(String::from("12345678"))
        );
        // Main 68k WRAM at 0xFF0100
        assert_eq!(
            session
                .handle_command(&mut machine, "Mff0100,4:aabbccdd")
                .unwrap(),
            RspAction::Reply(String::from("OK"))
        );
        assert_eq!(
            session.handle_command(&mut machine, "mff0100,4").unwrap(),
            RspAction::Reply(String::from("aabbccdd"))
        );

        // Thread 2 (Sub M68k, big-endian, PRG-RAM at 0x001000)
        assert_eq!(
            session.handle_command(&mut machine, "Hg2").unwrap(),
            RspAction::Reply(String::from("OK"))
        );
        let RspAction::Reply(xml1) = session
            .handle_command(&mut machine, "qXfer:features:read:target.xml:0,4000")
            .unwrap()
        else {
            panic!("expected Sub 68k target.xml");
        };
        assert!(xml1.contains("<architecture>m68k</architecture>"));
        assert_eq!(
            session.handle_command(&mut machine, "P1=87654321").unwrap(),
            RspAction::Reply(String::from("OK"))
        );
        assert_eq!(
            session.handle_command(&mut machine, "p1").unwrap(),
            RspAction::Reply(String::from("87654321"))
        );
        assert_eq!(
            session
                .handle_command(&mut machine, "M001000,4:13579bdf")
                .unwrap(),
            RspAction::Reply(String::from("OK"))
        );
        assert_eq!(
            session.handle_command(&mut machine, "m001000,4").unwrap(),
            RspAction::Reply(String::from("13579bdf"))
        );

        // Thread 3 (Z80, little-endian, Z80 RAM at 0x0010)
        assert_eq!(
            session.handle_command(&mut machine, "Hg3").unwrap(),
            RspAction::Reply(String::from("OK"))
        );
        let RspAction::Reply(xml2) = session
            .handle_command(&mut machine, "qXfer:features:read:target.xml:0,4000")
            .unwrap()
        else {
            panic!("expected Z80 target.xml");
        };
        assert!(xml2.contains("<architecture>z80</architecture>"));
        assert_eq!(
            session
                .handle_command(&mut machine, "M0010,2:beef")
                .unwrap(),
            RspAction::Reply(String::from("OK"))
        );
        assert_eq!(
            session.handle_command(&mut machine, "m0010,2").unwrap(),
            RspAction::Reply(String::from("beef"))
        );

        let mut out = Vec::new();
        run_interactive_repl(
            &mut machine,
            Cursor::new("cpu main\ncpu sub\ncpu z80\nregs all\nq\n"),
            &mut out,
        )
        .unwrap();
        let text = String::from_utf8(out).unwrap();
        assert!(text.contains("Main M68000 (7.67 MHz)"));
        assert!(text.contains("Sub M68000 (12.5 MHz)"));
        assert!(text.contains("Z80 (Sound)"));
        assert!(text.contains("[CPU #0]"));
        assert!(text.contains("[CPU #1]"));
        assert!(text.contains("[CPU #2]"));
    }

    #[cfg(feature = "sys-c64")]
    #[test]
    fn gdb_session_c64_6510_and_1541_regs_memory_and_repl() {
        let cfg = wasmulator_c64::C64Config {
            true_drive_1541: true,
            ..Default::default()
        };
        let mut machine = wasmulator_c64::C64Machine::with_config(cfg);
        let mut session = GdbSession::new();

        assert_eq!(
            session
                .handle_command(&mut machine, "qfThreadInfo")
                .unwrap(),
            RspAction::Reply(String::from("m1,2"))
        );
        let RspAction::Reply(xml) = session
            .handle_command(&mut machine, "qXfer:features:read:target.xml:0,4000")
            .unwrap()
        else {
            panic!("expected C64 target.xml");
        };
        assert!(xml.contains("<architecture>m6502</architecture>"));
        // Write & read MOS 6510 A register (reg 0 = 8-bit) and C64 RAM at $0400
        assert_eq!(
            session.handle_command(&mut machine, "P0=5a").unwrap(),
            RspAction::Reply(String::from("OK"))
        );
        assert_eq!(
            session.handle_command(&mut machine, "p0").unwrap(),
            RspAction::Reply(String::from("5a"))
        );
        assert_eq!(
            session
                .handle_command(&mut machine, "M0400,4:deadbeef")
                .unwrap(),
            RspAction::Reply(String::from("OK"))
        );
        assert_eq!(
            session.handle_command(&mut machine, "m0400,4").unwrap(),
            RspAction::Reply(String::from("deadbeef"))
        );

        let mut out = Vec::new();
        run_interactive_repl(&mut machine, Cursor::new("cpu\nregs\ns 1\nq\n"), &mut out).unwrap();
        let text = String::from_utf8(out).unwrap();
        assert!(text.contains("MOS 6510 (C64)"));

        // WH-04: Switch to 1541 CPU #1 (thread 2) and verify full DRIVE1541_BUS routing
        // ($0000..$07FF RAM, $1800 VIA1, $1C00 VIA2, $C000..$FFFF 1541 ROM) + CPU #1 breakpoints.
        // Seed distinct bytes in main C64 RAM at $1802 / $1C02 so any fallback to CPU_BUS fails!
        assert_eq!(
            session.handle_command(&mut machine, "Hg1").unwrap(),
            RspAction::Reply(String::from("OK"))
        );
        assert_eq!(
            session.handle_command(&mut machine, "M1802,1:11").unwrap(),
            RspAction::Reply(String::from("OK"))
        );
        assert_eq!(
            session.handle_command(&mut machine, "M1c02,1:22").unwrap(),
            RspAction::Reply(String::from("OK"))
        );

        // Select 1541 CPU #1 (thread 2)
        assert_eq!(
            session.handle_command(&mut machine, "Hg2").unwrap(),
            RspAction::Reply(String::from("OK"))
        );

        // Write & read 1541 VIA1 DDRB ($1802) and VIA2 DDRB ($1C02)
        assert_eq!(
            session.handle_command(&mut machine, "M1802,1:5a").unwrap(),
            RspAction::Reply(String::from("OK"))
        );
        assert_eq!(
            session.handle_command(&mut machine, "m1802,1").unwrap(),
            RspAction::Reply(String::from("5a"))
        );
        assert_eq!(
            session.handle_command(&mut machine, "M1c02,1:a5").unwrap(),
            RspAction::Reply(String::from("OK"))
        );
        assert_eq!(
            session.handle_command(&mut machine, "m1c02,1").unwrap(),
            RspAction::Reply(String::from("a5"))
        );

        // Confirm main C64 RAM at $1802 / $1C02 was NOT modified by CPU #1 VIA writes
        assert_eq!(
            session.handle_command(&mut machine, "Hg1").unwrap(),
            RspAction::Reply(String::from("OK"))
        );
        assert_eq!(
            session.handle_command(&mut machine, "m1802,1").unwrap(),
            RspAction::Reply(String::from("11"))
        );
        assert_eq!(
            session.handle_command(&mut machine, "m1c02,1").unwrap(),
            RspAction::Reply(String::from("22"))
        );

        // Verify 1541 ROM ($FFFC..$FFFF reset/IRQ vectors) reads 1541 ROM, NOT C64 Kernal ROM
        assert_eq!(
            session.handle_command(&mut machine, "Hg2").unwrap(),
            RspAction::Reply(String::from("OK"))
        );
        let expected_1541_vecs = bytes_to_hex_lower(&[
            machine.bus().drive1541.peek_bus(0xFFFC),
            machine.bus().drive1541.peek_bus(0xFFFD),
            machine.bus().drive1541.peek_bus(0xFFFE),
            machine.bus().drive1541.peek_bus(0xFFFF),
        ]);
        assert_eq!(
            session.handle_command(&mut machine, "mfffc,4").unwrap(),
            RspAction::Reply(expected_1541_vecs)
        );

        // Place a tiny 1541 6502 loop in 1541 RAM ($0300: NOP; NOP; JMP $0300), set PC=$0300,
        // set execute breakpoint on CPU #1 at $0301, and verify `c` stops on S05 with 1541 PC=$0301!
        let mut wire_in = Vec::new();
        for pkt in [
            "Hg2",
            "M0300,5:eaea4c0003", // $0300: NOP; $0301: NOP; $0302: JMP $0300
            "P5=0003",            // CPU #1 PC = $0300 (16-bit LE)
            "Z0,0301,1",          // Breakpoint on CPU #1 at $0301
            "c",                  // Continue until CPU #1 hits $0301
            "p5",                 // Read CPU #1 PC back
            "D",                  // Detach
        ] {
            wire_in.extend_from_slice(&frame_rsp_packet(pkt.as_bytes()));
        }
        let mut wire_out = Vec::new();
        serve_gdb_io(&mut machine, &mut Cursor::new(wire_in), &mut wire_out).unwrap();
        let out_str = String::from_utf8_lossy(&wire_out);
        assert!(
            out_str.contains("$S05#"),
            "expected S05 breakpoint stop on C64 1541 CPU #1, got: {out_str}"
        );
        assert!(
            out_str.contains("$0103#"),
            "expected 1541 CPU #1 PC=$0301 (LE 0103) at breakpoint, got: {out_str}"
        );
    }

    #[cfg(feature = "sys-amiga")]
    #[test]
    fn gdb_session_amiga_m68k_68000_and_68020_regs_memory_and_repl() {
        let mut machine =
            wasmulator_amiga::AmigaMachine::for_model(wasmulator_amiga::AmigaModel::Amiga1200);
        let mut session = GdbSession::new();

        let RspAction::Reply(xml) = session
            .handle_command(&mut machine, "qXfer:features:read:target.xml:0,4000")
            .unwrap()
        else {
            panic!("expected Amiga m68k target.xml");
        };
        assert!(xml.contains("<architecture>m68k</architecture>"));
        // Step 1 instruction so HLE Kickstart COLD_BOOT clears CIAA OVL, unmasking Chip RAM at $000000.
        assert_eq!(
            session.handle_command(&mut machine, "s").unwrap(),
            RspAction::Reply(String::from("S05"))
        );
        // Big-endian M68k D0 register write & read
        assert_eq!(
            session.handle_command(&mut machine, "P0=cafebabe").unwrap(),
            RspAction::Reply(String::from("OK"))
        );
        assert_eq!(
            session.handle_command(&mut machine, "p0").unwrap(),
            RspAction::Reply(String::from("cafebabe"))
        );
        // Write & read Chip RAM via 24-bit Amiga bus at $001000
        assert_eq!(
            session
                .handle_command(&mut machine, "M001000,4:12345678")
                .unwrap(),
            RspAction::Reply(String::from("OK"))
        );
        assert_eq!(
            session.handle_command(&mut machine, "m001000,4").unwrap(),
            RspAction::Reply(String::from("12345678"))
        );

        let mut out = Vec::new();
        run_interactive_repl(&mut machine, Cursor::new("cpu\nregs\ns 1\nq\n"), &mut out).unwrap();
        let text = String::from_utf8(out).unwrap();
        assert!(text.contains("MC68000/MC68020 (Amiga)"));
        assert!(text.contains("D0=0xCAFEBABE"));

        // WH-04: Verify Amiga GDB `step` & `continue` advance scanlines (`beam_vpos`) and reach
        // VBlank (`VERTB` IRQ / frame completion) instead of hanging on line 0.
        let mut a500 =
            wasmulator_amiga::AmigaMachine::for_model(wasmulator_amiga::AmigaModel::Amiga500);
        let mut a500_session = GdbSession::new();
        // Step once to let HLE Kickstart COLD_BOOT clear CIAA OVL, exposing Chip RAM at $000000.
        assert_eq!(
            a500_session.handle_command(&mut a500, "s").unwrap(),
            RspAction::Reply(String::from("S05"))
        );

        // Program at $002000:
        //   $002000: 33FC 0020 00DF F09C   MOVE.W #$0020, $00DFF09C  ; clear VERTB in INTREQ
        //   $002008: 0839 0005 00DF F01F   BTST   #5, $00DFF01F      ; poll VERTB (bit 5 of INTREQR low byte)
        //   $002010: 67F6                  BEQ.S  $002008            ; spin until VBlank sets VERTB!
        //   $002012: 4E71                  NOP                       ; breakpoint target after VBlank!
        //   $002014: 60FE                  BRA.S  $002014
        let prog_hex = "33fc002000dff09c0839000500dff01f67f64e7160fe";
        let frame_before = a500.bus().frame_counter_rtc;
        let line_before = a500.bus().beam_vpos;

        // First verify repeated GDB `s` single-steps advance beam_vpos across scanlines.
        assert_eq!(
            a500_session
                .handle_command(&mut a500, &format!("M002000,16:{prog_hex}"))
                .unwrap(),
            RspAction::Reply(String::from("OK"))
        );
        assert_eq!(
            a500_session
                .handle_command(&mut a500, "P11=00002000")
                .unwrap(),
            RspAction::Reply(String::from("OK"))
        );
        // Step enough instructions to cross multiple 227-CCK scanlines (~1500 CPU cycles)
        for _ in 0..80 {
            assert_eq!(
                a500_session.handle_command(&mut a500, "s").unwrap(),
                RspAction::Reply(String::from("S05"))
            );
        }
        assert!(
            a500.bus().beam_vpos > line_before || a500.bus().frame_counter_rtc > frame_before,
            "Amiga GDB single-step must advance scanlines (before={line_before}, after={}, frame={})",
            a500.bus().beam_vpos,
            a500.bus().frame_counter_rtc
        );

        // Now set execute breakpoint at $002012 (post-VBlank NOP) and GDB `c` (continue):
        // must reach VBlank, set VERTB, exit spin loop, and hit breakpoint with S05!
        let mut wire_in = Vec::new();
        for pkt in ["Z0,002012,2", "c", "p11", "D"] {
            wire_in.extend_from_slice(&frame_rsp_packet(pkt.as_bytes()));
        }
        let mut wire_out = Vec::new();
        serve_gdb_io(&mut a500, &mut Cursor::new(wire_in), &mut wire_out).unwrap();
        let out_str = String::from_utf8_lossy(&wire_out);
        assert!(
            out_str.contains("$S05#"),
            "expected Amiga GDB continue to reach VBlank and hit post-VBlank breakpoint, got: {out_str}"
        );
        assert!(
            out_str.contains("$00002012#"),
            "expected Amiga PC=0x00002012 after VBlank breakpoint, got: {out_str}"
        );
        assert!(
            a500.bus().frame_counter_rtc > frame_before,
            "expected Amiga frame counter to advance across VBlank (before={frame_before}, after={})",
            a500.bus().frame_counter_rtc
        );
    }

    #[cfg(feature = "sys-coleco")]
    #[test]
    fn gdb_session_coleco_z80_regs_memory_and_repl() {
        let mut machine = wasmulator_coleco::ColecoMachine::new();
        let mut session = GdbSession::new();
        let RspAction::Reply(xml) = session
            .handle_command(&mut machine, "qXfer:features:read:target.xml:0,4000")
            .unwrap()
        else {
            panic!("expected ColecoVision Z80 target.xml");
        };
        assert!(xml.contains("<architecture>z80</architecture>"));
        // Write & read Z80 BC register (reg 1 = 16-bit LE) and Coleco WRAM at $7020
        assert_eq!(
            session.handle_command(&mut machine, "P1=3412").unwrap(),
            RspAction::Reply(String::from("OK"))
        );
        assert_eq!(
            session.handle_command(&mut machine, "p1").unwrap(),
            RspAction::Reply(String::from("3412"))
        );
        assert_eq!(
            session
                .handle_command(&mut machine, "M7020,4:cafebabe")
                .unwrap(),
            RspAction::Reply(String::from("OK"))
        );
        assert_eq!(
            session.handle_command(&mut machine, "m7020,4").unwrap(),
            RspAction::Reply(String::from("cafebabe"))
        );
        let mut out = Vec::new();
        run_interactive_repl(&mut machine, Cursor::new("cpu\nregs\ns 1\nq\n"), &mut out).unwrap();
        let text = String::from_utf8(out).unwrap();
        assert!(text.contains("Z80A (ColecoVision)"));
        assert!(text.contains("BC=0x1234"));
    }

    #[cfg(feature = "sys-coleco")]
    #[test]
    fn gdb_session_coleco_roundtrips_g_packet_and_shadow_iff_wz_regs() {
        let mut machine = wasmulator_coleco::ColecoMachine::new();
        let mut session = GdbSession::new();

        // P21HW-07: Exercise P8..P17 (hex indices 8..=11) covering AF', BC', DE', HL',
        // I, R, IM, IFF1, IFF2, and WZ on SystemId::Coleco.
        let reg_cases: &[(&str, &str)] = &[
            ("8", "2143"),  // AF' = 0x4321
            ("9", "6587"),  // BC' = 0x8765
            ("a", "a9cb"),  // DE' = 0xCBA9
            ("b", "ed0f"),  // HL' = 0x0FED
            ("c", "3a"),    // I = 0x3A
            ("d", "5c"),    // R = 0x5C
            ("e", "02"),    // IM = 2
            ("f", "01"),    // IFF1 = 1
            ("10", "01"),   // IFF2 = 1
            ("11", "efbe"), // WZ = 0xBEEF
        ];
        for &(idx_hex, val_hex) in reg_cases {
            assert_eq!(
                session
                    .handle_command(&mut machine, &format!("P{idx_hex}={val_hex}"))
                    .unwrap(),
                RspAction::Reply(String::from("OK")),
                "Coleco GDB P{idx_hex}={val_hex} must succeed"
            );
            assert_eq!(
                session
                    .handle_command(&mut machine, &format!("p{idx_hex}"))
                    .unwrap(),
                RspAction::Reply(val_hex.to_string()),
                "Coleco GDB p{idx_hex} must round-trip exact LE value"
            );
        }

        // Capture full 18-register `g` packet (31 bytes = 62 hex chars).
        let RspAction::Reply(saved_g) = session.handle_command(&mut machine, "g").unwrap() else {
            panic!("expected g packet reply");
        };
        let expected_hex_len: usize = Z80_GDB_REGS
            .iter()
            .map(|(_, bits)| (*bits as usize) / 4)
            .sum();
        assert_eq!(saved_g.len(), expected_hex_len);
        assert!(saved_g.ends_with("efbe"), "g packet tail must carry WZ=0xBEEF");

        // Clobber AF..WZ to distinct values, then restore entire state via `G<saved_g>`.
        for &(idx_hex, val_hex) in &[
            ("0", "0000"),
            ("8", "aaaa"),
            ("9", "bbbb"),
            ("a", "cccc"),
            ("b", "dddd"),
            ("f", "00"),
            ("10", "00"),
            ("11", "1122"),
        ] {
            assert_eq!(
                session
                    .handle_command(&mut machine, &format!("P{idx_hex}={val_hex}"))
                    .unwrap(),
                RspAction::Reply(String::from("OK"))
            );
        }
        assert_eq!(
            session
                .handle_command(&mut machine, &format!("G{saved_g}"))
                .unwrap(),
            RspAction::Reply(String::from("OK"))
        );
        assert_eq!(
            session.handle_command(&mut machine, "g").unwrap(),
            RspAction::Reply(saved_g),
            "Coleco GDB G packet must restore all 18 Z80 registers including shadows, IFF1/IFF2, and WZ"
        );
        for &(idx_hex, val_hex) in reg_cases {
            assert_eq!(
                session
                    .handle_command(&mut machine, &format!("p{idx_hex}"))
                    .unwrap(),
                RspAction::Reply(val_hex.to_string())
            );
        }
    }

    #[cfg(feature = "sys-atari")]
    #[test]
    fn gdb_session_atari_6507_and_sally_regs_memory_and_repl() {
        let cfg = wasmulator_atari::AtariConfig {
            model: wasmulator_atari::AtariModel::Atari7800,
            ..Default::default()
        };
        let mut machine = wasmulator_atari::AtariMachine::with_config(cfg);
        let mut session = GdbSession::new();
        let RspAction::Reply(xml) = session
            .handle_command(&mut machine, "qXfer:features:read:target.xml:0,4000")
            .unwrap()
        else {
            panic!("expected Atari m6502 target.xml");
        };
        assert!(xml.contains("<architecture>m6502</architecture>"));
        assert_eq!(
            session.handle_command(&mut machine, "P0=5a").unwrap(),
            RspAction::Reply(String::from("OK"))
        );
        assert_eq!(
            session.handle_command(&mut machine, "p0").unwrap(),
            RspAction::Reply(String::from("5a"))
        );
        // 7800 Work RAM at $1820
        assert_eq!(
            session
                .handle_command(&mut machine, "M1820,4:deadbeef")
                .unwrap(),
            RspAction::Reply(String::from("OK"))
        );
        assert_eq!(
            session.handle_command(&mut machine, "m1820,4").unwrap(),
            RspAction::Reply(String::from("deadbeef"))
        );
        let mut out = Vec::new();
        run_interactive_repl(&mut machine, Cursor::new("cpu\nregs\ns 1\nq\n"), &mut out).unwrap();
        let text = String::from_utf8(out).unwrap();
        assert!(text.contains("MOS 6507 / 6502C SALLY (Atari)"));
    }

    #[cfg(feature = "sys-lynx")]
    #[test]
    fn gdb_session_lynx_65sc02_regs_memory_and_repl() {
        let mut machine = wasmulator_lynx::LynxMachine::new();
        let mut session = GdbSession::new();
        let RspAction::Reply(xml) = session
            .handle_command(&mut machine, "qXfer:features:read:target.xml:0,4000")
            .unwrap()
        else {
            panic!("expected Atari Lynx m6502 target.xml");
        };
        assert!(xml.contains("<architecture>m6502</architecture>"));
        assert_eq!(
            session.handle_command(&mut machine, "P0=a5").unwrap(),
            RspAction::Reply(String::from("OK"))
        );
        assert_eq!(
            session.handle_command(&mut machine, "p0").unwrap(),
            RspAction::Reply(String::from("a5"))
        );
        // 64 KiB unified RAM at $0240
        assert_eq!(
            session
                .handle_command(&mut machine, "M0240,4:12345678")
                .unwrap(),
            RspAction::Reply(String::from("OK"))
        );
        assert_eq!(
            session.handle_command(&mut machine, "m0240,4").unwrap(),
            RspAction::Reply(String::from("12345678"))
        );
        let mut out = Vec::new();
        run_interactive_repl(&mut machine, Cursor::new("cpu\nregs\ns 1\nq\n"), &mut out).unwrap();
        let text = String::from_utf8(out).unwrap();
        assert!(text.contains("WDC 65SC02 (Atari Lynx)"));
    }
}
