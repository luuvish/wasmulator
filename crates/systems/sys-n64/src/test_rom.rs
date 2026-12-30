// SPDX-License-Identifier: MIT
//! Clean-room N64 `.z64`/`.v64`/`.n64` synthetic homebrew ROM builder and built-in cold-boot
//! demo ROM (zero proprietary code, zero copyrighted assets).
//!
//! Used both as the built-in cold-boot interactive showcase when no cartridge is mounted and as
//! the deterministic MIPS III + RSP/RDP/VI/AI/PI/SI/EEPROM/SRAM/FlashRAM/Rumble integration test
//! harness.

use crate::cart::RomEndian;
use crate::profile::N64SaveType;

/// Clean-room MIPS III instruction encoders (native N64 big-endian 32-bit words).
pub mod mips {
    pub const NOP: u32 = 0x0000_0000;

    #[inline]
    pub const fn lui(rt: u32, imm: u16) -> u32 {
        (0x0F << 26) | ((rt & 31) << 16) | (imm as u32)
    }

    #[inline]
    pub const fn ori(rt: u32, rs: u32, imm: u16) -> u32 {
        (0x0D << 26) | ((rs & 31) << 21) | ((rt & 31) << 16) | (imm as u32)
    }

    #[inline]
    pub const fn andi(rt: u32, rs: u32, imm: u16) -> u32 {
        (0x0C << 26) | ((rs & 31) << 21) | ((rt & 31) << 16) | (imm as u32)
    }

    #[inline]
    pub const fn addiu(rt: u32, rs: u32, imm: i16) -> u32 {
        (0x09 << 26) | ((rs & 31) << 21) | ((rt & 31) << 16) | ((imm as u16) as u32)
    }

    #[inline]
    pub const fn daddiu(rt: u32, rs: u32, imm: i16) -> u32 {
        (0x19 << 26) | ((rs & 31) << 21) | ((rt & 31) << 16) | ((imm as u16) as u32)
    }

    #[inline]
    pub const fn addu(rd: u32, rs: u32, rt: u32) -> u32 {
        ((rs & 31) << 21) | ((rt & 31) << 16) | ((rd & 31) << 11) | 0x21
    }

    #[inline]
    pub const fn daddu(rd: u32, rs: u32, rt: u32) -> u32 {
        ((rs & 31) << 21) | ((rt & 31) << 16) | ((rd & 31) << 11) | 0x2D
    }

    #[inline]
    pub const fn dsll32(rd: u32, rt: u32, sa: u32) -> u32 {
        ((rt & 31) << 16) | ((rd & 31) << 11) | ((sa & 31) << 6) | 0x3C
    }

    #[inline]
    pub const fn sll(rd: u32, rt: u32, sa: u32) -> u32 {
        ((rt & 31) << 16) | ((rd & 31) << 11) | ((sa & 31) << 6)
    }

    #[inline]
    pub const fn srl(rd: u32, rt: u32, sa: u32) -> u32 {
        ((rt & 31) << 16) | ((rd & 31) << 11) | ((sa & 31) << 6) | 0x02
    }

    #[inline]
    pub const fn lw(rt: u32, off: i16, base: u32) -> u32 {
        (0x23 << 26) | ((base & 31) << 21) | ((rt & 31) << 16) | ((off as u16) as u32)
    }

    #[inline]
    pub const fn sw(rt: u32, off: i16, base: u32) -> u32 {
        (0x2B << 26) | ((base & 31) << 21) | ((rt & 31) << 16) | ((off as u16) as u32)
    }

    #[inline]
    pub const fn ld(rt: u32, off: i16, base: u32) -> u32 {
        (0x37 << 26) | ((base & 31) << 21) | ((rt & 31) << 16) | ((off as u16) as u32)
    }

    #[inline]
    pub const fn sd(rt: u32, off: i16, base: u32) -> u32 {
        (0x3F << 26) | ((base & 31) << 21) | ((rt & 31) << 16) | ((off as u16) as u32)
    }

    #[inline]
    pub const fn lbu(rt: u32, off: i16, base: u32) -> u32 {
        (0x24 << 26) | ((base & 31) << 21) | ((rt & 31) << 16) | ((off as u16) as u32)
    }

    #[inline]
    pub const fn sb(rt: u32, off: i16, base: u32) -> u32 {
        (0x28 << 26) | ((base & 31) << 21) | ((rt & 31) << 16) | ((off as u16) as u32)
    }

    #[inline]
    pub const fn sh(rt: u32, off: i16, base: u32) -> u32 {
        (0x29 << 26) | ((base & 31) << 21) | ((rt & 31) << 16) | ((off as u16) as u32)
    }

    #[inline]
    pub const fn beq(rs: u32, rt: u32, rel_words: i16) -> u32 {
        (0x04 << 26) | ((rs & 31) << 21) | ((rt & 31) << 16) | ((rel_words as u16) as u32)
    }

    #[inline]
    pub const fn bne(rs: u32, rt: u32, rel_words: i16) -> u32 {
        (0x05 << 26) | ((rs & 31) << 21) | ((rt & 31) << 16) | ((rel_words as u16) as u32)
    }

    #[inline]
    pub const fn j(target_addr: u32) -> u32 {
        (0x02 << 26) | ((target_addr >> 2) & 0x03FF_FFFF)
    }

    #[inline]
    pub const fn jr(rs: u32) -> u32 {
        ((rs & 31) << 21) | 0x08
    }

    #[inline]
    pub const fn mtc0(rt: u32, rd: u32) -> u32 {
        (0x10 << 26) | (0x04 << 21) | ((rt & 31) << 16) | ((rd & 31) << 11)
    }

    #[inline]
    pub const fn mfc0(rt: u32, rd: u32) -> u32 {
        (0x10 << 26) | ((rt & 31) << 16) | ((rd & 31) << 11)
    }

    #[inline]
    pub const fn tlbwi() -> u32 {
        (0x10 << 26) | (1 << 25) | 0x02
    }

    #[inline]
    pub const fn eret() -> u32 {
        (0x10 << 26) | (1 << 25) | 0x18
    }

    #[inline]
    pub const fn mtc1(rt: u32, fs: u32) -> u32 {
        (0x11 << 26) | (0x04 << 21) | ((rt & 31) << 16) | ((fs & 31) << 11)
    }

    #[inline]
    pub const fn mfc1(rt: u32, fs: u32) -> u32 {
        (0x11 << 26) | ((rt & 31) << 16) | ((fs & 31) << 11)
    }

    #[inline]
    pub const fn add_s(fd: u32, fs: u32, ft: u32) -> u32 {
        (0x11 << 26)
            | (0x10 << 21)
            | ((ft & 31) << 16)
            | ((fs & 31) << 11)
            | ((fd & 31) << 6)
    }

    #[inline]
    pub const fn break_op() -> u32 {
        0x0000_000D
    }

    /// Emits `lui rt, hi; ori rt, rt, lo` loading an arbitrary 32-bit constant.
    pub fn li32(out: &mut Vec<u32>, rt: u32, val: u32) {
        out.push(lui(rt, (val >> 16) as u16));
        let lo = (val & 0xFFFF) as u16;
        if lo != 0 {
            out.push(ori(rt, rt, lo));
        }
    }
}

/// Builds a valid big-endian `.z64` N64 ROM image (`>= 8 KiB`) containing the 64-byte header,
/// clean-room IPL3 placeholder (`0x0040..0x1000`), and MIPS III program words at `0x1000`.
pub fn build_z64_rom(
    title: &str,
    country_code: u8,
    boot_pc: u32,
    save_type: Option<N64SaveType>,
    code_words: &[u32],
) -> Vec<u8> {
    let payload_bytes = code_words.len() * 4;
    let total_len = (0x1000 + payload_bytes).max(0x2000).next_multiple_of(4096);
    let mut rom = vec![0u8; total_len];

    // Standard .z64 PI DOM1 header magic (`80 37 12 40`)
    rom[0..4].copy_from_slice(&[0x80, 0x37, 0x12, 0x40]);
    // Clock rate (`0x0000_000F`)
    rom[4..8].copy_from_slice(&0x0000_000Fu32.to_be_bytes());
    // Entry boot_pc (KSEG0, e.g. `0x8000_0400`)
    rom[8..12].copy_from_slice(&boot_pc.to_be_bytes());
    // Release (`0x0000_1444`)
    rom[12..16].copy_from_slice(&0x0000_1444u32.to_be_bytes());

    // 20-byte ASCII title at 0x20..0x34 (space padded)
    let mut title_buf = [b' '; 20];
    let tb = title.as_bytes();
    let copy_n = tb.len().min(20);
    title_buf[..copy_n].copy_from_slice(&tb[..copy_n]);
    rom[0x20..0x34].copy_from_slice(&title_buf);

    // Game code + Advanced Homebrew Header save nibble if requested
    rom[0x3B] = b'N';
    if let Some(st) = save_type {
        rom[0x3C] = b'E';
        rom[0x3D] = b'D';
        rom[0x3E] = country_code;
        let nibble = match st {
            N64SaveType::None => 0u8,
            N64SaveType::Eeprom4k => 1,
            N64SaveType::Eeprom16k => 2,
            N64SaveType::Sram32k => 3,
            N64SaveType::FlashRam128k => 5,
        };
        rom[0x3F] = nibble << 4;
    } else {
        rom[0x3C] = b'W';
        rom[0x3D] = b'M';
        rom[0x3E] = country_code;
        rom[0x3F] = 0;
    }

    // Write MIPS III instruction words starting at ROM offset 0x1000
    for (i, &w) in code_words.iter().enumerate() {
        let off = 0x1000 + i * 4;
        rom[off..off + 4].copy_from_slice(&w.to_be_bytes());
    }

    rom
}

/// Converts a `.z64` big-endian ROM buffer into `.z64`, `.v64` (16-bit swapped), or `.n64`
/// (32-bit word-swapped) format for endianness normalization testing.
pub fn convert_z64_endian(z64: &[u8], target: RomEndian) -> Vec<u8> {
    let mut out = z64.to_vec();
    target.normalize_in_place(&mut out);
    out
}

/// Synthesizes the built-in clean-room N64 cold-boot smoke homebrew `.z64` ROM:
/// - Configures VI (`320×240` RGBA5551 framebuffer at RDRAM `0x0010_0000`, `VI_V_INTR = 0x200`)
/// - Configures AI (`~44.1 kHz` stereo square-wave PCM at RDRAM `0x0018_0000`)
/// - Each frame: issues deterministic RDP `SetColorImage` + `SetScissor` + `SetOtherModes(Fill)`
///   + `SetFillColor` + `FillRectangle` commands (drawing animated sky & moving rectangle) +
///     `SyncFull` via `DP_START`/`DP_END`, polls `VI_V_CURRENT` for VBlank, and increments a
///     64-bit frame counter at RDRAM `0x0000_2000`.
pub fn build_synthetic_smoke_z64() -> Vec<u8> {
    use mips::*;

    const BOOT_PC: u32 = 0x8000_0400;
    const FB_PHYS: u32 = 0x0010_0000;
    const RDP_LIST_PHYS: u32 = 0x0015_0000;
    const AUDIO_PHYS: u32 = 0x0018_0000;
    const COUNTER_KSEG0: u32 = 0x8000_2000;

    let mut c: Vec<u32> = Vec::new();

    // $s0 = KSEG1 VI base (`0xA440_0000`)
    c.push(lui(16, 0xA440));
    // VI_CTRL = RGBA5551 (0x0000_3202: AA off, gamma off, 16-bit)
    li32(&mut c, 8, 0x0000_0302);
    c.push(sw(8, 0x00, 16));
    // VI_ORIGIN = FB_PHYS
    li32(&mut c, 8, FB_PHYS);
    c.push(sw(8, 0x04, 16));
    // VI_WIDTH = 320
    c.push(addiu(8, 0, 320));
    c.push(sw(8, 0x08, 16));
    // VI_V_INTR = 0x200
    c.push(addiu(8, 0, 0x200));
    c.push(sw(8, 0x0C, 16));
    // VI_H_VIDEO = (108 << 16) | 748 (640 / 2 = 320 active pixels)
    li32(&mut c, 8, (108 << 16) | 748);
    c.push(sw(8, 0x24, 16));
    // VI_V_VIDEO = (37 << 16) | 517 (240 active lines)
    li32(&mut c, 8, (37 << 16) | 517);
    c.push(sw(8, 0x28, 16));
    // VI_X_SCALE = 0x200 (0.5 -> 320 px), VI_Y_SCALE = 0x400 (1.0 -> 240 px)
    c.push(addiu(8, 0, 0x0200));
    c.push(sw(8, 0x30, 16));
    c.push(addiu(8, 0, 0x0400));
    c.push(sw(8, 0x34, 16));

    // Fill a short 440 Hz stereo audio buffer (1024 stereo samples = 4096 bytes) at AUDIO_PHYS
    // $s1 = KSEG1 AUDIO_PHYS (`0xA018_0000`), $t0 = counter (1024), $t1 = toggle/amplitude
    li32(&mut c, 17, 0xA000_0000 | AUDIO_PHYS);
    c.push(addiu(8, 0, 0)); // i = 0
    c.push(addiu(9, 0, 1024)); // limit = 1024
    let audio_fill_loop = c.len();
    // Square wave period 100 samples: ((i & 32) != 0) ? +4096 : -4096
    c.push(andi(10, 8, 32));
    c.push(beq(10, 0, 2));
    c.push(addiu(11, 0, -4096)); // delay slot: negative sample
    c.push(addiu(11, 0, 4096)); // positive sample
    c.push(sh(11, 0, 17));
    c.push(sh(11, 2, 17));
    c.push(addiu(17, 17, 4));
    c.push(addiu(8, 8, 1));
    let back_audio = (audio_fill_loop as i32 - (c.len() as i32 + 1)) as i16;
    c.push(bne(8, 9, back_audio));
    c.push(NOP);

    // Configure AI (`0xA450_0000`): DACRATE=1103 (~44.1 kHz), BITRATE=15, CONTROL=1
    c.push(lui(18, 0xA450));
    c.push(addiu(8, 0, 1103));
    c.push(sw(8, 0x10, 18));
    c.push(addiu(8, 0, 15));
    c.push(sw(8, 0x14, 18));
    c.push(addiu(8, 0, 1));
    c.push(sw(8, 0x08, 18));

    // $s3 = KSEG1 RDP_LIST_PHYS (`0xA015_0000`), $s4 = KSEG1 DP (`0xA410_0000`),
    // $s5 = KSEG0 COUNTER (`0x8000_2000`), $s6 = frame counter
    li32(&mut c, 19, 0xA000_0000 | RDP_LIST_PHYS);
    c.push(lui(20, 0xA410));
    li32(&mut c, 21, COUNTER_KSEG0);
    c.push(addiu(22, 0, 0));

    // ---- Main per-frame loop ----
    let frame_loop = c.len();

    // Write 7 × 64-bit RDP commands (56 bytes) at RDP_LIST_PHYS:
    // 0: SetColorImage (RGBA16, width=320, addr=FB_PHYS)
    li32(&mut c, 8, 0xFF10_013F);
    c.push(sw(8, 0x00, 19));
    li32(&mut c, 8, FB_PHYS);
    c.push(sw(8, 0x04, 19));

    // 1: SetScissor (0, 0, 320, 240)
    li32(&mut c, 8, 0xED00_0000);
    c.push(sw(8, 0x08, 19));
    li32(&mut c, 8, ((320 << 2) << 12) | (240 << 2));
    c.push(sw(8, 0x0C, 19));

    // 2: SetOtherModes (CycleType = Fill -> bits 53..52 = 3 => hi = 0x0030_0000)
    li32(&mut c, 8, 0xEF30_0000);
    c.push(sw(8, 0x10, 19));
    c.push(sw(0, 0x14, 19));

    // 3: SetFillColor (deep navy blue RGBA5551 = 0x084F_084F)
    li32(&mut c, 8, 0xF700_0000);
    c.push(sw(8, 0x18, 19));
    li32(&mut c, 8, 0x084F_084F);
    c.push(sw(8, 0x1C, 19));

    // 4: FillRectangle full screen (0,0)-(319,239)
    li32(&mut c, 8, 0xF600_0000 | ((319 << 2) << 12) | (239 << 2));
    c.push(sw(8, 0x20, 19));
    c.push(sw(0, 0x24, 19));

    // 5: SetFillColor (warm gold RGBA5551 = 0xFFC1_FFC1)
    li32(&mut c, 8, 0xF700_0000);
    c.push(sw(8, 0x28, 19));
    li32(&mut c, 8, 0xFFC1_FFC1);
    c.push(sw(8, 0x2C, 19));

    // 6: FillRectangle animated box moving horizontally with `frame & 127`
    // xh = 32 + (frame & 127), xl = xh + 64, yh = 80, yl = 160
    c.push(andi(10, 22, 127));
    c.push(addiu(10, 10, 32)); // xh
    c.push(addiu(11, 10, 64)); // xl
    // word0 = 0xF600_0000 | ((xl << 2) << 12) | (160 << 2)
    c.push(sll(12, 11, 14));
    li32(&mut c, 13, 0xF600_0000 | (160 << 2));
    c.push(addu(12, 12, 13));
    c.push(sw(12, 0x30, 19));
    // word1 = ((xh << 2) << 12) | (80 << 2)
    c.push(sll(12, 10, 14));
    c.push(ori(12, 12, 80 << 2));
    c.push(sw(12, 0x34, 19));

    // 7: SyncFull (`0xE900_0000_0000_0000`)
    li32(&mut c, 8, 0xE900_0000);
    c.push(sw(8, 0x38, 19));
    c.push(sw(0, 0x3C, 19));

    // Trigger DP_START = RDP_LIST_PHYS, DP_END = RDP_LIST_PHYS + 64
    li32(&mut c, 8, RDP_LIST_PHYS);
    c.push(sw(8, 0x00, 20));
    li32(&mut c, 8, RDP_LIST_PHYS + 64);
    c.push(sw(8, 0x04, 20));

    // Queue AI DMA buffer if FIFO not full (`AI_STATUS` bit 31 == 0)
    c.push(lw(8, 0x0C, 18));
    c.push(srl(8, 8, 31));
    let skip_ai_branch = c.len();
    c.push(bne(8, 0, 0)); // patched below
    c.push(NOP);
    li32(&mut c, 9, AUDIO_PHYS);
    c.push(sw(9, 0x00, 18));
    c.push(addiu(9, 0, 4096));
    c.push(sw(9, 0x04, 18));
    let after_ai = c.len();
    c[skip_ai_branch] = bne(8, 0, (after_ai as i32 - (skip_ai_branch as i32 + 1)) as i16);

    // Increment 64-bit frame counter at 0x8000_2000
    c.push(daddiu(22, 22, 1));
    c.push(sd(22, 0, 21));

    // Wait for VI_V_CURRENT to enter VBlank (`>= 480`), then wait for line `< 480`
    let wait_vblank = c.len();
    c.push(lw(8, 0x10, 16));
    c.push(addiu(9, 0, 480));
    // sltu $t2, $t0, $t1 -> 1 while v_current < 480
    c.push((8 << 21) | (9 << 16) | (10 << 11) | 0x2B);
    let back_vb = (wait_vblank as i32 - (c.len() as i32 + 1)) as i16;
    c.push(bne(10, 0, back_vb));
    c.push(NOP);

    let wait_active = c.len();
    c.push(lw(8, 0x10, 16));
    c.push(addiu(9, 0, 480));
    c.push((8 << 21) | (9 << 16) | (10 << 11) | 0x2B);
    let back_act = (wait_active as i32 - (c.len() as i32 + 1)) as i16;
    c.push(beq(10, 0, back_act));
    c.push(NOP);

    // Jump back to frame_loop
    c.push(j(BOOT_PC + (frame_loop as u32) * 4));
    c.push(NOP);

    build_z64_rom(
        "WASMULATOR N64 DEMO",
        b'E',
        BOOT_PC,
        Some(N64SaveType::Eeprom16k),
        &c,
    )
}
