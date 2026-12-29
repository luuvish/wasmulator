// SPDX-License-Identifier: MIT
//! Clean-room NDS HLE BIOS SWI implementations and virtual 256 KiB SPI Firmware generator.
//!
//! Strictly clean-room MIT from public mathematical and ABI specifications:
//! **zero proprietary Nintendo BIOS/firmware dumps or Blowfish keytables**.

use serde::{Deserialize, Serialize};

use crate::cartridge::crc16_nds;

/// Standard NDS SPI firmware flash size (`256 KiB`).
pub const VIRTUAL_FIRMWARE_BYTES: usize = 256 * 1024;
/// User settings slot 0 byte offset inside 256 KiB firmware (`0x3FE00`).
pub const FIRMWARE_USER_SETTINGS_0: usize = 0x3FE00;
/// User settings slot 1 mirror byte offset inside 256 KiB firmware (`0x3FF00`).
pub const FIRMWARE_USER_SETTINGS_1: usize = 0x3FF00;

/// Static-dispatch guest memory interface used by HLE BIOS SWIs (`CpuSet`, `LZ77`, `Huff`, `RL`, etc.).
pub trait HleMemory {
    fn read_u8(&self, addr: u32) -> u8;
    fn read_u16(&self, addr: u32) -> u16;
    fn read_u32(&self, addr: u32) -> u32;
    fn write_u8(&mut self, addr: u32, val: u8);
    fn write_u16(&mut self, addr: u32, val: u16);
    fn write_u32(&mut self, addr: u32, val: u32);
}

/// CPU core identity for minor ARM7 vs ARM9 SWI numbering differences.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum HleCpuKind {
    Arm9,
    Arm7,
}

/// Minimal CPU register view passed into clean-room HLE SWI execution.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct HleSwiRegs {
    pub r: [u32; 4],
}

/// Side-effect outcome requested by an executed HLE SWI.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum HleSwiOutcome {
    /// SWI completed normally with updated `r[0..4]`.
    Completed,
    /// `SWI 0x00 SoftReset` requested.
    SoftReset,
    /// `SWI 0x03 WaitByLoop` consumed `loop_cycles` CPU cycles.
    WaitCycles(u32),
    /// `SWI 0x06 Halt` / `SWI 0x07 Sleep` requested CPU halt until next IRQ.
    Halt,
    /// `SWI 0x04 IntrWait` / `SWI 0x05 VBlankIntrWait` waiting on BIOS IRQ flags `mask`.
    IntrWait { discard_old: bool, mask: u32 },
    /// Unrecognized SWI number (caller may log or fall back to hardware BIOS vector).
    Unhandled(u8),
}

/// Clean-room NDS HLE BIOS SWI dispatcher.
///
/// Supports both ARM9 and ARM7 standard BIOS functions purely from public mathematical/ABI specs:
/// `SoftReset`, `WaitByLoop`, `IntrWait`, `VBlankIntrWait`, `Halt`, `Div`, `CpuSet`, `CpuFastSet`,
/// `Sqrt`, `GetCRC16`, `IsDebugger`, `BitUnPack`, `LZ77UnCompWram`/`Vram`, `HuffUnComp`,
/// `RLUnCompWram`/`Vram`, `Diff8bitUnFilterWram`/`Vram`, `Diff16bitUnFilter`, `GetSineTable`,
/// `GetPitchTable`, and `GetVolumeTable`.
pub fn execute_hle_swi<M: HleMemory>(
    cpu: HleCpuKind,
    swi_num: u8,
    regs: &mut HleSwiRegs,
    mem: &mut M,
) -> HleSwiOutcome {
    match swi_num {
        // 0x00: SoftReset
        0x00 => HleSwiOutcome::SoftReset,

        // 0x03: WaitByLoop(r0 = count)
        0x03 => {
            let count = regs.r[0] as i32;
            let cycles = if count > 0 {
                (count as u32).saturating_mul(4)
            } else {
                4
            };
            regs.r[0] = 0;
            HleSwiOutcome::WaitCycles(cycles)
        }

        // 0x04: IntrWait(r0 = discard_old, r1 = irq_flags)
        0x04 => HleSwiOutcome::IntrWait {
            discard_old: regs.r[0] != 0,
            mask: regs.r[1],
        },

        // 0x05: VBlankIntrWait() -> IntrWait(1, 1 << 0)
        0x05 => HleSwiOutcome::IntrWait {
            discard_old: true,
            mask: 1 << 0,
        },

        // 0x06: Halt / 0x07: Sleep (ARM7)
        0x06 | 0x07 => HleSwiOutcome::Halt,

        // 0x08: SoundBias (ARM7) — clean no-op
        0x08 => HleSwiOutcome::Completed,

        // 0x09: Div(r0 = numerator, r1 = denominator) -> r0 = quot, r1 = rem, r3 = |quot|
        0x09 => {
            let num = regs.r[0] as i32;
            let den = regs.r[1] as i32;
            let (quot, rem) = if den == 0 {
                (if num < 0 { -1 } else { 1 }, num)
            } else if num == i32::MIN && den == -1 {
                (i32::MIN, 0)
            } else {
                (num / den, num % den)
            };
            regs.r[0] = quot as u32;
            regs.r[1] = rem as u32;
            regs.r[3] = quot.unsigned_abs();
            HleSwiOutcome::Completed
        }

        // 0x0B: CpuSet(r0 = src, r1 = dst, r2 = mode)
        0x0B => {
            swi_cpu_set(regs.r[0], regs.r[1], regs.r[2], mem);
            HleSwiOutcome::Completed
        }

        // 0x0C: CpuFastSet(r0 = src, r1 = dst, r2 = mode)
        0x0C => {
            swi_cpu_fast_set(regs.r[0], regs.r[1], regs.r[2], mem);
            HleSwiOutcome::Completed
        }

        // 0x0D: Sqrt(r0 = val) -> r0 = floor(sqrt(val))
        0x0D => {
            regs.r[0] = isqrt_u32(regs.r[0]);
            HleSwiOutcome::Completed
        }

        // 0x0E: GetCRC16(r0 = initial, r1 = src_addr, r2 = byte_len)
        0x0E => {
            let mut crc = (regs.r[0] & 0xFFFF) as u16;
            let src = regs.r[1];
            let len = regs.r[2];
            for i in 0..len {
                let b = mem.read_u8(src.wrapping_add(i));
                crc = crc16_nds(crc, &[b]);
            }
            regs.r[0] = crc as u32;
            HleSwiOutcome::Completed
        }

        // 0x0F: IsDebugger -> 0 (retail hardware)
        0x0F => {
            regs.r[0] = 0;
            HleSwiOutcome::Completed
        }

        // 0x10: BitUnPack(r0 = src, r1 = dst, r2 = unpack_info_ptr)
        0x10 => {
            swi_bit_unpack(regs.r[0], regs.r[1], regs.r[2], mem);
            HleSwiOutcome::Completed
        }

        // 0x11: LZ77UnCompWram (8-bit writes)
        0x11 => {
            swi_lz77_uncomp(regs.r[0], regs.r[1], false, mem);
            HleSwiOutcome::Completed
        }

        // 0x12: LZ77UnCompVram (16-bit writes)
        0x12 => {
            swi_lz77_uncomp(regs.r[0], regs.r[1], true, mem);
            HleSwiOutcome::Completed
        }

        // 0x13: HuffUnComp
        0x13 => {
            swi_huff_uncomp(regs.r[0], regs.r[1], mem);
            HleSwiOutcome::Completed
        }

        // 0x14: RLUnCompWram (8-bit writes)
        0x14 => {
            swi_rl_uncomp(regs.r[0], regs.r[1], false, mem);
            HleSwiOutcome::Completed
        }

        // 0x15: RLUnCompVram (16-bit writes)
        0x15 => {
            swi_rl_uncomp(regs.r[0], regs.r[1], true, mem);
            HleSwiOutcome::Completed
        }

        // 0x16: Diff8bitUnFilterWram (ARM9)
        0x16 if cpu == HleCpuKind::Arm9 => {
            swi_diff_unfilter(regs.r[0], regs.r[1], false, false, mem);
            HleSwiOutcome::Completed
        }

        // 0x17: Diff8bitUnFilterVram (ARM9)
        0x17 if cpu == HleCpuKind::Arm9 => {
            swi_diff_unfilter(regs.r[0], regs.r[1], false, true, mem);
            HleSwiOutcome::Completed
        }

        // 0x18: Diff16bitUnFilter (ARM9)
        0x18 if cpu == HleCpuKind::Arm9 => {
            swi_diff_unfilter(regs.r[0], regs.r[1], true, true, mem);
            HleSwiOutcome::Completed
        }

        // 0x1A: GetSineTable (ARM7) — clean-room Q15 quarter-wave sine lookup (`0..=0x3F`)
        0x1A if cpu == HleCpuKind::Arm7 => {
            regs.r[0] = get_sine_table(regs.r[0]);
            HleSwiOutcome::Completed
        }

        // 0x1B: GetPitchTable (ARM7) — clean-room exponential pitch table (`0..=0x2FF`)
        0x1B if cpu == HleCpuKind::Arm7 => {
            regs.r[0] = get_pitch_table(regs.r[0]);
            HleSwiOutcome::Completed
        }

        // 0x1C: GetVolumeTable (ARM7) — clean-room 4-tier VOL_DIV-compensated dB table (`0..=0x2D3`)
        0x1C if cpu == HleCpuKind::Arm7 => {
            regs.r[0] = get_volume_table(regs.r[0]);
            HleSwiOutcome::Completed
        }

        other => HleSwiOutcome::Unhandled(other),
    }
}

/// Exact integer square root (`floor(sqrt(x))`) for `SWI 0x0D Sqrt`.
#[inline]
pub const fn isqrt_u32(x: u32) -> u32 {
    let mut rem = x;
    let mut root = 0u32;
    let mut bit = 1u32 << 30;
    while bit > rem {
        bit >>= 2;
    }
    while bit != 0 {
        if rem >= root + bit {
            rem -= root + bit;
            root = (root >> 1) + bit;
        } else {
            root >>= 1;
        }
        bit >>= 2;
    }
    root
}

/// Clean-room ARM7 `SWI 0x1A GetSineTable(index)` returning Q15 quarter-wave sine
/// (`0x0000..=0x7FF5` for `index & 0x3F` covering `0..88.59375°`).
#[inline]
pub fn get_sine_table(index: u32) -> u32 {
    let i = index & 0x3F;
    let angle = f64::from(i) * (core::f64::consts::PI / 128.0);
    (32_767.0 * angle.sin()).round().clamp(0.0, 32_767.0) as u32
}

/// Clean-room ARM7 `SWI 0x1B GetPitchTable(index)` returning 16-bit fractional octave pitch
/// multiplier (`0x0000..=0xFF8A` for `0..=0x2FF`, 1/64-semitone steps across one octave).
#[inline]
pub fn get_pitch_table(index: u32) -> u32 {
    let i = (index & 0xFFFF).min(0x2FF);
    let val = (65_536.0 * (2.0_f64.powf(f64::from(i) / 768.0) - 1.0)).round();
    (val.clamp(0.0, 65_535.0)) as u32
}

/// Clean-room ARM7 `SWI 0x1C GetVolumeTable(index)` returning 7-bit `SOUNDxCNT` volume
/// (`0..=127`) pre-compensated for NitroSDK's 4-tier `VOL_DIV` (`/16`, `/4`, `/2`, `/1`) over
/// `-72.3 dB .. 0.0 dB` in `0.1 dB` steps (`index = 0..=0x2D3`).
#[inline]
pub fn get_volume_table(index: u32) -> u32 {
    let raw = index & 0xFFFF;
    if raw == 0 {
        return 0;
    }
    let i = raw.min(0x2D3);
    let db = f64::from(i) - 723.0;
    let mult = if db < -240.0 {
        16.0
    } else if db < -120.0 {
        4.0
    } else if db < -60.0 {
        2.0
    } else {
        1.0
    };
    (127.0 * mult * 10.0_f64.powf(db / 200.0))
        .round()
        .clamp(0.0, 127.0) as u32
}

fn swi_cpu_set<M: HleMemory>(src: u32, dst: u32, mode: u32, mem: &mut M) {
    let count = mode & 0x001F_FFFF;
    let fill = (mode & (1 << 24)) != 0;
    let word32 = (mode & (1 << 26)) != 0;
    if word32 {
        let mut s = src & !3;
        let mut d = dst & !3;
        let fill_val = if fill { mem.read_u32(s) } else { 0 };
        for _ in 0..count {
            let v = if fill { fill_val } else { mem.read_u32(s) };
            mem.write_u32(d, v);
            if !fill {
                s = s.wrapping_add(4);
            }
            d = d.wrapping_add(4);
        }
    } else {
        let mut s = src & !1;
        let mut d = dst & !1;
        let fill_val = if fill { mem.read_u16(s) } else { 0 };
        for _ in 0..count {
            let v = if fill { fill_val } else { mem.read_u16(s) };
            mem.write_u16(d, v);
            if !fill {
                s = s.wrapping_add(2);
            }
            d = d.wrapping_add(2);
        }
    }
}

fn swi_cpu_fast_set<M: HleMemory>(src: u32, dst: u32, mode: u32, mem: &mut M) {
    let raw_count = mode & 0x001F_FFFF;
    // Hardware rounds up to a multiple of 8 words (32 bytes).
    let count = (raw_count + 7) & !7;
    let fill = (mode & (1 << 24)) != 0;
    let mut s = src & !3;
    let mut d = dst & !3;
    let fill_val = if fill { mem.read_u32(s) } else { 0 };
    for _ in 0..count {
        let v = if fill { fill_val } else { mem.read_u32(s) };
        mem.write_u32(d, v);
        if !fill {
            s = s.wrapping_add(4);
        }
        d = d.wrapping_add(4);
    }
}

fn swi_bit_unpack<M: HleMemory>(src: u32, dst: u32, info_ptr: u32, mem: &mut M) {
    let src_len = mem.read_u16(info_ptr) as u32;
    let src_width = mem.read_u8(info_ptr.wrapping_add(2));
    let dst_width = mem.read_u8(info_ptr.wrapping_add(3));
    let offset_word = mem.read_u32(info_ptr.wrapping_add(4));
    let data_offset = offset_word & 0x7FFF_FFFF;
    let zero_flag = (offset_word & 0x8000_0000) != 0;

    if !matches!(src_width, 1 | 2 | 4 | 8) || !matches!(dst_width, 1 | 2 | 4 | 8 | 16 | 32) {
        return;
    }

    let src_mask = (1u32 << src_width) - 1;
    let dst_mask = if dst_width == 32 {
        u32::MAX
    } else {
        (1u32 << dst_width) - 1
    };

    let mut dst_addr = dst & !3;
    let mut out_word = 0u32;
    let mut out_bits = 0u32;

    for i in 0..src_len {
        let byte = mem.read_u8(src.wrapping_add(i)) as u32;
        let mut bit = 0u8;
        while bit < 8 {
            let unit = (byte >> bit) & src_mask;
            let val = if unit == 0 && !zero_flag {
                0
            } else {
                unit.wrapping_add(data_offset) & dst_mask
            };
            out_word |= val << out_bits;
            out_bits += dst_width as u32;
            if out_bits >= 32 {
                mem.write_u32(dst_addr, out_word);
                dst_addr = dst_addr.wrapping_add(4);
                out_word = 0;
                out_bits = 0;
            }
            bit += src_width;
        }
    }
    if out_bits > 0 {
        mem.write_u32(dst_addr, out_word);
    }
}

fn swi_lz77_uncomp<M: HleMemory>(src: u32, dst: u32, vram_16bit: bool, mem: &mut M) {
    let header = mem.read_u32(src);
    let mut remaining = (header >> 8) as usize;
    let mut s = src.wrapping_add(4);
    let mut d = dst;

    // 16-bit write accumulator for VRAM mode (avoids 8-bit VRAM writes).
    let mut half_buf = 0u16;
    let mut half_odd = false;

    // Ring window for back-references (max displacement = 4096 bytes) so VRAM mode can read
    // back even when target VRAM doesn't support 8-bit writes directly.
    let mut window = [0u8; 4096];
    let mut win_pos = 0usize;

    let mut emit = |byte: u8, window: &mut [u8; 4096], win_pos: &mut usize, mem: &mut M| {
        window[*win_pos & 4095] = byte;
        *win_pos += 1;
        if vram_16bit {
            if !half_odd {
                half_buf = byte as u16;
                half_odd = true;
            } else {
                half_buf |= (byte as u16) << 8;
                mem.write_u16(d, half_buf);
                d = d.wrapping_add(2);
                half_odd = false;
            }
        } else {
            mem.write_u8(d, byte);
            d = d.wrapping_add(1);
        }
    };

    while remaining > 0 {
        let flags = mem.read_u8(s);
        s = s.wrapping_add(1);
        for bit in (0..8).rev() {
            if remaining == 0 {
                break;
            }
            if ((flags >> bit) & 1) == 0 {
                let b = mem.read_u8(s);
                s = s.wrapping_add(1);
                emit(b, &mut window, &mut win_pos, mem);
                remaining -= 1;
            } else {
                let b0 = mem.read_u8(s) as usize;
                let b1 = mem.read_u8(s.wrapping_add(1)) as usize;
                s = s.wrapping_add(2);
                let len = (b0 >> 4) + 3;
                let disp = (((b0 & 0x0F) << 8) | b1) + 1;
                for _ in 0..len {
                    if remaining == 0 {
                        break;
                    }
                    let back_idx = win_pos.wrapping_sub(disp) & 4095;
                    let b = window[back_idx];
                    emit(b, &mut window, &mut win_pos, mem);
                    remaining -= 1;
                }
            }
        }
    }
    if vram_16bit && half_odd {
        mem.write_u16(d, half_buf);
    }
}

fn swi_huff_uncomp<M: HleMemory>(src: u32, dst: u32, mem: &mut M) {
    let header = mem.read_u32(src);
    let data_bits = header & 0x0F;
    if data_bits != 4 && data_bits != 8 {
        return;
    }
    let mut remaining = (header >> 8) as usize;
    let tree_size_raw = mem.read_u8(src.wrapping_add(4)) as u32;
    let tree_root_addr = src.wrapping_add(5);
    let mut stream_addr = src.wrapping_add(4 + (tree_size_raw + 1) * 2);
    let mut d = dst & !3;

    let mut out_word = 0u32;
    let mut out_bits = 0u32;
    let mut cur_node_addr = tree_root_addr;
    let mut cur_node = mem.read_u8(cur_node_addr);

    while remaining > 0 {
        let bits = mem.read_u32(stream_addr);
        stream_addr = stream_addr.wrapping_add(4);
        for bit_idx in (0..32).rev() {
            if remaining == 0 {
                break;
            }
            let dir = (bits >> bit_idx) & 1;
            let is_leaf = if dir == 0 {
                (cur_node & 0x80) != 0
            } else {
                (cur_node & 0x40) != 0
            };
            let next_offset = ((cur_node & 0x3F) as u32) * 2 + 2;
            cur_node_addr = (cur_node_addr & !1)
                .wrapping_add(next_offset)
                .wrapping_add(dir);
            cur_node = mem.read_u8(cur_node_addr);

            if is_leaf {
                let sym = if data_bits == 4 {
                    (cur_node & 0x0F) as u32
                } else {
                    cur_node as u32
                };
                out_word |= sym << out_bits;
                out_bits += data_bits;
                if out_bits >= 32 {
                    mem.write_u32(d, out_word);
                    d = d.wrapping_add(4);
                    out_word = 0;
                    out_bits = 0;
                    remaining = remaining.saturating_sub(4);
                }
                cur_node_addr = tree_root_addr;
                cur_node = mem.read_u8(cur_node_addr);
            }
        }
    }
    if out_bits > 0 {
        mem.write_u32(d, out_word);
    }
}

fn swi_rl_uncomp<M: HleMemory>(src: u32, dst: u32, vram_16bit: bool, mem: &mut M) {
    let header = mem.read_u32(src);
    let mut remaining = (header >> 8) as usize;
    let mut s = src.wrapping_add(4);
    let mut d = dst;

    let mut half_buf = 0u16;
    let mut half_odd = false;
    let mut emit = |byte: u8, mem: &mut M| {
        if vram_16bit {
            if !half_odd {
                half_buf = byte as u16;
                half_odd = true;
            } else {
                half_buf |= (byte as u16) << 8;
                mem.write_u16(d, half_buf);
                d = d.wrapping_add(2);
                half_odd = false;
            }
        } else {
            mem.write_u8(d, byte);
            d = d.wrapping_add(1);
        }
    };

    while remaining > 0 {
        let flag = mem.read_u8(s);
        s = s.wrapping_add(1);
        if (flag & 0x80) == 0 {
            let count = ((flag & 0x7F) as usize) + 1;
            for _ in 0..count {
                if remaining == 0 {
                    break;
                }
                let b = mem.read_u8(s);
                s = s.wrapping_add(1);
                emit(b, mem);
                remaining -= 1;
            }
        } else {
            let count = ((flag & 0x7F) as usize) + 3;
            let b = mem.read_u8(s);
            s = s.wrapping_add(1);
            for _ in 0..count {
                if remaining == 0 {
                    break;
                }
                emit(b, mem);
                remaining -= 1;
            }
        }
    }
    if vram_16bit && half_odd {
        mem.write_u16(d, half_buf);
    }
}

fn swi_diff_unfilter<M: HleMemory>(
    src: u32,
    dst: u32,
    is_16bit: bool,
    vram_16bit: bool,
    mem: &mut M,
) {
    let header = mem.read_u32(src);
    let total_bytes = (header >> 8) as usize;
    let mut s = src.wrapping_add(4);
    let mut d = dst;

    if is_16bit {
        let mut accum = 0u16;
        let count = total_bytes / 2;
        for _ in 0..count {
            accum = accum.wrapping_add(mem.read_u16(s));
            s = s.wrapping_add(2);
            mem.write_u16(d, accum);
            d = d.wrapping_add(2);
        }
    } else {
        let mut accum = 0u8;
        let mut half_buf = 0u16;
        let mut half_odd = false;
        for _ in 0..total_bytes {
            accum = accum.wrapping_add(mem.read_u8(s));
            s = s.wrapping_add(1);
            if vram_16bit {
                if !half_odd {
                    half_buf = accum as u16;
                    half_odd = true;
                } else {
                    half_buf |= (accum as u16) << 8;
                    mem.write_u16(d, half_buf);
                    d = d.wrapping_add(2);
                    half_odd = false;
                }
            } else {
                mem.write_u8(d, accum);
                d = d.wrapping_add(1);
            }
        }
        if vram_16bit && half_odd {
            mem.write_u16(d, half_buf);
        }
    }
}

/// Generates a clean-room 256 KiB virtual NDS SPI Firmware image containing:
/// - Neutral header metadata (zero Nintendo bytes)
/// - Valid Wi-Fi calibration block with locally-administered MAC & CRC-16
/// - Valid dual User Settings slots (`0x3FE00` & `0x3FF00`) with neutral `"Player"` profile,
///   exact 1:1 linear touchscreen calibration (`0..255 × 0..191`), and valid CRC-16 checksums.
pub fn generate_virtual_firmware() -> Vec<u8> {
    let mut fw = vec![0xFFu8; VIRTUAL_FIRMWARE_BYTES];

    // 1. Minimal neutral firmware header (`0x0000..0x002A`)
    fw[0x000..0x02A].fill(0x00);
    fw[0x008..0x00C].copy_from_slice(b"WMLT");
    fw[0x014] = 0x12; // 256 KiB SPI flash capacity code
    fw[0x01D] = 0xFF; // Standard NDS console type
                      // User settings offset divided by 8: `0x3FE00 / 8 = 0x7FC0`
    fw[0x020..0x022].copy_from_slice(&((FIRMWARE_USER_SETTINGS_0 / 8) as u16).to_le_bytes());

    // 2. Clean-room Wi-Fi calibration block (`0x002A..0x0164`)
    let wifi_len: usize = 0x0138;
    fw[0x002C..0x002C + wifi_len].fill(0x00);
    fw[0x002C..0x002E].copy_from_slice(&(wifi_len as u16).to_le_bytes());
    // IEEE locally-administered unicast MAC address (`02:57:4D:4C:54:01`)
    fw[0x0036..0x003C].copy_from_slice(&[0x02, 0x57, 0x4D, 0x4C, 0x54, 0x01]);
    // Enabled channels 1..13 (`0x3FFE`)
    fw[0x003C..0x003E].copy_from_slice(&0x3FFEu16.to_le_bytes());
    fw[0x0040] = 0x02; // RF type
    fw[0x0041] = 0x06; // RF bits per entry
    fw[0x0042] = 0x0C; // RF entries
                       // NDS firmware Wi-Fi calibration CRC-16 uses initial value `0x0000` over `0x002C..0x002C+len`
    let wifi_crc = crc16_nds(0x0000, &fw[0x002C..0x002C + wifi_len]);
    fw[0x002A..0x002C].copy_from_slice(&wifi_crc.to_le_bytes());

    // 3. Neutral User Settings slots (`0x3FE00` active counter=1, `0x3FF00` backup counter=0)
    write_user_settings_slot(
        &mut fw[FIRMWARE_USER_SETTINGS_0..FIRMWARE_USER_SETTINGS_0 + 0x100],
        1,
    );
    write_user_settings_slot(
        &mut fw[FIRMWARE_USER_SETTINGS_1..FIRMWARE_USER_SETTINGS_1 + 0x100],
        0,
    );

    fw
}

fn write_user_settings_slot(slot: &mut [u8], update_counter: u16) {
    slot.fill(0x00);
    // Version = 5
    slot[0x00..0x02].copy_from_slice(&5u16.to_le_bytes());
    // Neutral favorite color = 0, birthday = Jan 1
    slot[0x02] = 0;
    slot[0x03] = 1;
    slot[0x04] = 1;
    // Neutral nickname: "Player" in UTF-16LE
    let name = "Player";
    let mut name_len = 0u16;
    for (i, ch) in name.encode_utf16().enumerate() {
        let off = 0x06 + i * 2;
        slot[off..off + 2].copy_from_slice(&ch.to_le_bytes());
        name_len += 1;
    }
    slot[0x1A..0x1C].copy_from_slice(&name_len.to_le_bytes());
    // Empty message
    slot[0x50..0x52].copy_from_slice(&0u16.to_le_bytes());

    // Linear 1:1 Touchscreen Calibration:
    // Point 1: ADC (0x0000, 0x0000) -> Screen (0, 0)
    // Point 2: ADC (0x0FF0, 0x0BF0) -> Screen (255, 191)
    slot[0x58..0x5A].copy_from_slice(&0x0000u16.to_le_bytes()); // adc_x1
    slot[0x5A..0x5C].copy_from_slice(&0x0000u16.to_le_bytes()); // adc_y1
    slot[0x5C] = 0; // scr_x1
    slot[0x5D] = 0; // scr_y1
    slot[0x5E..0x60].copy_from_slice(&0x0FF0u16.to_le_bytes()); // adc_x2
    slot[0x60..0x62].copy_from_slice(&0x0BF0u16.to_le_bytes()); // adc_y2
    slot[0x62] = 255; // scr_x2
    slot[0x63] = 191; // scr_y2

    // Flags: English (1), backlight level 3
    slot[0x64..0x66].copy_from_slice(&0x0001u16.to_le_bytes());
    // Update counter (`0x70..0x72`)
    slot[0x70..0x72].copy_from_slice(&update_counter.to_le_bytes());
    // User Settings CRC-16 uses initial value `0xFFFF` over `0x00..0x70`
    let crc = crc16_nds(0xFFFF, &slot[0x00..0x70]);
    slot[0x72..0x74].copy_from_slice(&crc.to_le_bytes());
}

/// SPI state machine wrapping the 256 KiB NDS Firmware flash (virtual HLE or optional BYO).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct FirmwareSpi {
    data: Vec<u8>,
    status: u8,
    cmd: u8,
    addr: u32,
    addr_remaining: u8,
    in_cmd: bool,
    id_idx: u8,
}

impl Default for FirmwareSpi {
    fn default() -> Self {
        Self::new_virtual()
    }
}

impl FirmwareSpi {
    /// Creates a clean-room virtual 256 KiB firmware flash instance.
    pub fn new_virtual() -> Self {
        Self {
            data: generate_virtual_firmware(),
            status: 0,
            cmd: 0,
            addr: 0,
            addr_remaining: 0,
            in_cmd: false,
            id_idx: 0,
        }
    }

    /// Loads an optional user BYO 256 KiB firmware image.
    pub fn from_bytes(mut bytes: Vec<u8>) -> Self {
        bytes.resize(VIRTUAL_FIRMWARE_BYTES, 0xFF);
        Self {
            data: bytes,
            status: 0,
            cmd: 0,
            addr: 0,
            addr_remaining: 0,
            in_cmd: false,
            id_idx: 0,
        }
    }

    #[inline]
    pub fn data(&self) -> &[u8] {
        &self.data
    }

    #[inline]
    pub fn release_cs(&mut self) {
        self.in_cmd = false;
        self.cmd = 0;
        self.addr_remaining = 0;
        self.id_idx = 0;
    }

    /// Transfers one SPI byte (`SPIDATA` device 1 = Firmware Flash).
    pub fn transfer_byte(&mut self, tx: u8, hold_cs: bool) -> u8 {
        let rx = if !self.in_cmd {
            self.in_cmd = true;
            self.cmd = tx;
            self.addr = 0;
            self.id_idx = 0;
            match tx {
                0x06 => {
                    self.status |= 0x02;
                    0x00
                }
                0x04 => {
                    self.status &= !0x02;
                    0x00
                }
                0x03 | 0x0A => {
                    self.addr_remaining = 3;
                    0x00
                }
                _ => 0x00,
            }
        } else {
            match self.cmd {
                0x05 => self.status,
                0x9F => {
                    const ID: [u8; 3] = [0x20, 0x40, 0x12];
                    let b = ID.get(self.id_idx as usize).copied().unwrap_or(0);
                    self.id_idx = self.id_idx.saturating_add(1);
                    b
                }
                0x03 => {
                    if self.addr_remaining > 0 {
                        self.addr = (self.addr << 8) | (tx as u32);
                        self.addr_remaining -= 1;
                        0x00
                    } else {
                        let mask = self.data.len() - 1;
                        let b = self.data[(self.addr as usize) & mask];
                        self.addr = self.addr.wrapping_add(1);
                        b
                    }
                }
                0x0A => {
                    if self.addr_remaining > 0 {
                        self.addr = (self.addr << 8) | (tx as u32);
                        self.addr_remaining -= 1;
                    } else if (self.status & 0x02) != 0 {
                        let mask = self.data.len() - 1;
                        let idx = (self.addr as usize) & mask;
                        self.data[idx] = tx;
                        let page_base = self.addr & !0xFF;
                        self.addr = page_base | ((self.addr + 1) & 0xFF);
                    }
                    0x00
                }
                _ => 0x00,
            }
        };

        if !hold_cs {
            if self.cmd == 0x0A {
                self.status &= !0x02;
            }
            self.release_cs();
        }
        rx
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct TestMem(Vec<u8>);

    impl HleMemory for TestMem {
        fn read_u8(&self, addr: u32) -> u8 {
            self.0.get(addr as usize).copied().unwrap_or(0)
        }
        fn read_u16(&self, addr: u32) -> u16 {
            let a = (addr & !1) as usize;
            u16::from_le_bytes([
                self.0.get(a).copied().unwrap_or(0),
                self.0.get(a + 1).copied().unwrap_or(0),
            ])
        }
        fn read_u32(&self, addr: u32) -> u32 {
            let a = (addr & !3) as usize;
            u32::from_le_bytes([
                self.0.get(a).copied().unwrap_or(0),
                self.0.get(a + 1).copied().unwrap_or(0),
                self.0.get(a + 2).copied().unwrap_or(0),
                self.0.get(a + 3).copied().unwrap_or(0),
            ])
        }
        fn write_u8(&mut self, addr: u32, val: u8) {
            if let Some(slot) = self.0.get_mut(addr as usize) {
                *slot = val;
            }
        }
        fn write_u16(&mut self, addr: u32, val: u16) {
            let a = (addr & !1) as usize;
            let le = val.to_le_bytes();
            if a + 1 < self.0.len() {
                self.0[a] = le[0];
                self.0[a + 1] = le[1];
            }
        }
        fn write_u32(&mut self, addr: u32, val: u32) {
            let a = (addr & !3) as usize;
            let le = val.to_le_bytes();
            if a + 3 < self.0.len() {
                self.0[a..a + 4].copy_from_slice(&le);
            }
        }
    }

    #[test]
    fn hle_swi_math_mem_crc_unpack_and_decompression() {
        let mut mem = TestMem(vec![0u8; 4096]);
        let mut regs = HleSwiRegs::default();

        // Div(-100, 7) -> quot=-14, rem=-2, abs=14
        regs.r[0] = (-100i32) as u32;
        regs.r[1] = 7;
        assert_eq!(
            execute_hle_swi(HleCpuKind::Arm9, 0x09, &mut regs, &mut mem),
            HleSwiOutcome::Completed
        );
        assert_eq!(regs.r[0] as i32, -14);
        assert_eq!(regs.r[1] as i32, -2);
        assert_eq!(regs.r[3], 14);

        // Sqrt(1000000) -> 1000
        regs.r[0] = 1_000_000;
        execute_hle_swi(HleCpuKind::Arm9, 0x0D, &mut regs, &mut mem);
        assert_eq!(regs.r[0], 1000);

        // GetCRC16("123456789") -> Modbus CRC16 = 0x4B37
        mem.0[0x10..0x19].copy_from_slice(b"123456789");
        regs.r = [0xFFFF, 0x10, 9, 0];
        execute_hle_swi(HleCpuKind::Arm9, 0x0E, &mut regs, &mut mem);
        assert_eq!(regs.r[0], 0x4B37);

        // CpuFastSet fill 8 words with 0xDEAD_BEEF
        mem.write_u32(0x40, 0xDEAD_BEEF);
        regs.r = [0x40, 0x80, (1 << 24) | 8, 0];
        execute_hle_swi(HleCpuKind::Arm9, 0x0C, &mut regs, &mut mem);
        for i in 0..8u32 {
            assert_eq!(mem.read_u32(0x80 + i * 4), 0xDEAD_BEEF);
        }

        // BitUnPack: 1bpp -> 4bpp with offset=1, zero_flag=false
        // Input byte 0b1010_0101 -> bits [1,0,1,0,0,1,0,1] -> nibbles [2,0,2,0,0,2,0,2] = 0x2020_0202
        mem.0[0x100] = 0b1010_0101;
        mem.write_u16(0x110, 1); // src_len = 1
        mem.write_u8(0x112, 1); // src_width = 1
        mem.write_u8(0x113, 4); // dst_width = 4
        mem.write_u32(0x114, 1); // offset = 1, zero_flag = 0
        regs.r = [0x100, 0x120, 0x110, 0];
        execute_hle_swi(HleCpuKind::Arm9, 0x10, &mut regs, &mut mem);
        assert_eq!(mem.read_u32(0x120), 0x2020_0202);

        // LZ77UnCompWram & LZ77UnCompVram: "ABCABCABC" (9 bytes)
        // Literal 'A','B','C', then back-ref disp=3 (encoded disp-1=2), len=6 (encoded len-3=3)
        // Flag byte: 0b0001_0000 (bit7=0 'A', bit6=0 'B', bit5=0 'C', bit4=1 backref)
        let lz_src = 0x200u32;
        mem.write_u32(lz_src, 0x10 | (9u32 << 8));
        mem.0[0x204..0x20A].copy_from_slice(&[0x10, b'A', b'B', b'C', 0x30, 0x02]);
        regs.r = [lz_src, 0x240, 0, 0];
        execute_hle_swi(HleCpuKind::Arm9, 0x11, &mut regs, &mut mem);
        assert_eq!(&mem.0[0x240..0x249], b"ABCABCABC");

        regs.r = [lz_src, 0x260, 0, 0];
        execute_hle_swi(HleCpuKind::Arm9, 0x12, &mut regs, &mut mem);
        assert_eq!(&mem.0[0x260..0x269], b"ABCABCABC");

        // RLUnCompWram & RLUnCompVram: 2 literal bytes "HI" + 5 repeated '!' -> "HI!!!!!" (7 bytes)
        let rl_src = 0x300u32;
        mem.write_u32(rl_src, 0x30 | (7u32 << 8));
        mem.0[0x304..0x309].copy_from_slice(&[0x01, b'H', b'I', 0x82, b'!']);
        regs.r = [rl_src, 0x340, 0, 0];
        execute_hle_swi(HleCpuKind::Arm9, 0x14, &mut regs, &mut mem);
        assert_eq!(&mem.0[0x340..0x347], b"HI!!!!!");

        regs.r = [rl_src, 0x360, 0, 0];
        execute_hle_swi(HleCpuKind::Arm9, 0x15, &mut regs, &mut mem);
        assert_eq!(&mem.0[0x360..0x367], b"HI!!!!!");

        // GetSineTable (SWI 0x1A): NDS7 Q15 quarter-wave sine (`0..88.6 deg`)
        regs.r[0] = 0;
        assert_eq!(
            execute_hle_swi(HleCpuKind::Arm7, 0x1A, &mut regs, &mut mem),
            HleSwiOutcome::Completed
        );
        assert_eq!(regs.r[0], 0x0000);
        regs.r[0] = 0x20; // 45 deg
        execute_hle_swi(HleCpuKind::Arm7, 0x1A, &mut regs, &mut mem);
        assert_eq!(regs.r[0], 0x5A82);
        regs.r[0] = 0x3F; // 63/64 of pi/2
        execute_hle_swi(HleCpuKind::Arm7, 0x1A, &mut regs, &mut mem);
        assert_eq!(regs.r[0], 0x7FF5);

        // Control SWIs
        assert_eq!(
            execute_hle_swi(HleCpuKind::Arm9, 0x00, &mut regs, &mut mem),
            HleSwiOutcome::SoftReset
        );
        assert_eq!(
            execute_hle_swi(HleCpuKind::Arm9, 0x05, &mut regs, &mut mem),
            HleSwiOutcome::IntrWait {
                discard_old: true,
                mask: 1
            }
        );
        assert_eq!(
            execute_hle_swi(HleCpuKind::Arm7, 0x06, &mut regs, &mut mem),
            HleSwiOutcome::Halt
        );
    }

    #[test]
    fn virtual_firmware_has_valid_crcs_profile_and_spi_reads() {
        let fw = generate_virtual_firmware();
        assert_eq!(fw.len(), VIRTUAL_FIRMWARE_BYTES);

        // Verify Wi-Fi block CRC16 (init=0x0000)
        let wifi_stored = u16::from_le_bytes([fw[0x2A], fw[0x2B]]);
        let wifi_len = u16::from_le_bytes([fw[0x2C], fw[0x2D]]) as usize;
        assert_eq!(wifi_stored, crc16_nds(0x0000, &fw[0x2C..0x2C + wifi_len]));

        // Verify both User Settings slots CRC16 (init=0xFFFF) and "Player" nickname
        for base in [FIRMWARE_USER_SETTINGS_0, FIRMWARE_USER_SETTINGS_1] {
            let slot = &fw[base..base + 0x100];
            let stored = u16::from_le_bytes([slot[0x72], slot[0x73]]);
            let calc = crc16_nds(0xFFFF, &slot[0x00..0x70]);
            assert_eq!(stored, calc);
            assert_eq!(u16::from_le_bytes([slot[0x1A], slot[0x1B]]), 6); // "Player"
            assert_eq!(slot[0x62], 255);
            assert_eq!(slot[0x63], 191);
        }

        // SPI read via FirmwareSpi
        let mut spi = FirmwareSpi::new_virtual();
        spi.transfer_byte(0x03, true);
        spi.transfer_byte(0x00, true);
        spi.transfer_byte(0x00, true);
        spi.transfer_byte(0x08, true);
        let magic = [
            spi.transfer_byte(0, true),
            spi.transfer_byte(0, true),
            spi.transfer_byte(0, true),
            spi.transfer_byte(0, false),
        ];
        assert_eq!(&magic, b"WMLT");
    }

    #[test]
    fn arm7_sound_swis_0x1a_0x1b_0x1c_clean_room_formulas() {
        let mut mem = TestMem(vec![0u8; 64]);
        let mut regs = HleSwiRegs::default();

        // SWI 0x1A GetSineTable (Q15 quarter-wave, index masked to 0..=0x3F)
        for (idx, expected) in [
            (0x00u32, 0x0000u32),
            (0x01, 0x0324),
            (0x20, 0x5A82),
            (0x3F, 0x7FF5),
            (0x7F, 0x7FF5), // wraps via & 0x3F
        ] {
            regs.r[0] = idx;
            assert_eq!(
                execute_hle_swi(HleCpuKind::Arm7, 0x1A, &mut regs, &mut mem),
                HleSwiOutcome::Completed
            );
            assert_eq!(regs.r[0], expected, "SWI 0x1A idx=0x{idx:X}");
        }
        // Strictly monotonic across 0..=0x3F
        let mut prev_sin = 0u32;
        for i in 1..=0x3Fu32 {
            let v = get_sine_table(i);
            assert!(v > prev_sin && v <= 0x7FFF, "sine non-monotonic at i={i}");
            prev_sin = v;
        }

        // SWI 0x1B GetPitchTable (0..=0x2FF -> 0x0000..=0xFF8A)
        for (idx, expected) in [
            (0x000u32, 0x0000u32),
            (0x040, 0x0F39), // +1 semitone: 65536*(2^(1/12)-1)
            (0x180, 0x6A0A), // +6 semitones: 65536*(sqrt(2)-1)
            (0x2FF, 0xFF8A), // max table entry
            (0x500, 0xFF8A), // clamped above 0x2FF
        ] {
            regs.r[0] = idx;
            assert_eq!(
                execute_hle_swi(HleCpuKind::Arm7, 0x1B, &mut regs, &mut mem),
                HleSwiOutcome::Completed
            );
            assert_eq!(regs.r[0], expected, "SWI 0x1B idx=0x{idx:X}");
        }
        let mut prev_pitch = 0u32;
        for i in 1..=0x2FFu32 {
            let v = get_pitch_table(i);
            assert!(
                v > prev_pitch && v <= 0xFFFF,
                "pitch non-monotonic at i={i}"
            );
            prev_pitch = v;
        }

        // SWI 0x1C GetVolumeTable (0..=0x2D3 -> 4-tier VOL_DIV-compensated dB table)
        for (idx, expected) in [
            (0u32, 0u32),
            (482, 127), // -24.1 dB (VOL_DIV=/16 top)
            (483, 32),  // -24.0 dB (VOL_DIV=/4 bottom)
            (602, 126), // -12.1 dB (VOL_DIV=/4 top)
            (603, 64),  // -12.0 dB (VOL_DIV=/2 bottom)
            (662, 126), //  -6.1 dB (VOL_DIV=/2 top)
            (663, 64),  //  -6.0 dB (VOL_DIV=/1 bottom)
            (723, 127), //   0.0 dB (VOL_DIV=/1 top)
            (900, 127), // clamped above 0x2D3
        ] {
            regs.r[0] = idx;
            assert_eq!(
                execute_hle_swi(HleCpuKind::Arm7, 0x1C, &mut regs, &mut mem),
                HleSwiOutcome::Completed
            );
            assert_eq!(regs.r[0], expected, "SWI 0x1C idx={idx}");
        }
        // Monotonic non-decreasing within each VOL_DIV band
        for band in [1u32..=482, 483..=602, 603..=662, 663..=723] {
            let mut prev_vol = 0u32;
            for i in band {
                let v = get_volume_table(i);
                assert!(
                    v >= prev_vol && v <= 127,
                    "volume non-monotonic at i={i}: {v} < {prev_vol}"
                );
                prev_vol = v;
            }
        }

        // ARM9 does not expose ARM7 sound table SWIs 0x1A..=0x1C
        for swi in [0x1Au8, 0x1B, 0x1C] {
            assert_eq!(
                execute_hle_swi(HleCpuKind::Arm9, swi, &mut regs, &mut mem),
                HleSwiOutcome::Unhandled(swi)
            );
        }
    }
}
