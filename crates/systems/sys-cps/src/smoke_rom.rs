// SPDX-License-Identifier: MIT
//! Built-in 100% clean-room synthetic Capcom CPS-1 / CPS-2 smoke & benchmark ROM builder.
//!
//! Assembles an original unencrypted `.cps` container (`build_synthetic_smoke_rom()`) with real
//! Motorola 68000 + Zilog Z80 machine code, authentic CPS 4bpp planar GFX tiles, and valid
//! OKI MSM6295 ADPCM + QSound 8-bit PCM sample ROM data exercising:
//! - Scroll 1 (`8×8`), Scroll 2 (`16×16` + per-scanline Rowscroll), Scroll 3 (`32×32`)
//! - `2×2` multi-tile Object block grouping + P1–P4 movement & button telemetry
//! - Dual CPS-1 Starfield planes + CPS-B Priority Masks (`priority_mask[0]`)
//! - CPS-2 dual programmable Scanline Raster IRQs (`IRQ0` mid-frame palette split on line 112)
//! - CPS-1 YM2151 OPM + OKI MSM6295 ADPCM AND CPS-1 QSound / CPS-2 HLE QSound DSP
//! - 93C46 Serial Microwire EEPROM `EWEN` + `WRITE` (`0xC0DE`) + `READ` verification.

use alloc::vec;
use alloc::vec::Vec;
use wasmulator_sound_okim6295::{encode_pair, PhraseEntry};

use crate::media::{build_cps_container, encode_cps_planar_span};
use crate::profile::CpsEffectiveBoard;

/// Well-known guest RAM addresses used by [`build_synthetic_smoke_rom`] for deterministic tests.
pub mod smoke_addrs {
    /// 68000 Work RAM 16-bit VBlank frame counter (`0xFF0000`).
    pub const WRAM_FRAME_COUNTER: u32 = 0x00FF_0000;
    /// 68000 Work RAM 16-bit CPS-2 Raster IRQ counter (`0xFF0002`).
    pub const WRAM_RASTER_COUNTER: u32 = 0x00FF_0002;
    /// 68000 Work RAM Player 1 sprite raw X coordinate (`0xFF0004`, starts at `64 + 144 = 208`).
    pub const WRAM_P1_X: u32 = 0x00FF_0004;
    /// 68000 Work RAM Player 1 sprite raw Y coordinate (`0xFF0006`, starts at `16 + 96 = 112`).
    pub const WRAM_P1_Y: u32 = 0x00FF_0006;
    /// 68000 Work RAM polled Player 1 byte (`$804001` odd, active-LOW).
    pub const WRAM_P1_RAW: u32 = 0x00FF_0008;
    /// 68000 Work RAM polled Player 2 byte (`$804000` even, active-LOW).
    pub const WRAM_P2_RAW: u32 = 0x00FF_0009;
    /// 68000 Work RAM polled P1/P2 Kick byte (`$800177`, active-LOW).
    pub const WRAM_KICK_12: u32 = 0x00FF_000A;
    /// 68000 Work RAM polled Player 3 byte (`$800179`, active-LOW).
    pub const WRAM_P3_RAW: u32 = 0x00FF_000B;
    /// 68000 Work RAM polled System byte (`$804021` odd, active-LOW).
    pub const WRAM_SYS_RAW: u32 = 0x00FF_000C;
    /// 68000 Work RAM polled Player 4 byte (`$80017B`, active-LOW).
    pub const WRAM_P4_RAW: u32 = 0x00FF_000D;
    /// 68000 Work RAM polled P3/P4 Kick+Coin byte (`$80017D`, active-LOW).
    pub const WRAM_KICK_34: u32 = 0x00FF_000E;
    /// 68000 Work RAM polled Region hardware code (`$804032`).
    pub const WRAM_REGION_CODE: u32 = 0x00FF_000F;
    /// 68000 Work RAM 16-bit 93C46 EEPROM word 0 readback (`0xFF0014`, expected `0xC0DE`).
    pub const WRAM_EEPROM_READBACK: u32 = 0x00FF_0014;
    /// 68000 Work RAM Player 2 sprite raw X (`0xFF0018`) & Y (`0xFF001A`).
    pub const WRAM_P2_X: u32 = 0x00FF_0018;
    pub const WRAM_P2_Y: u32 = 0x00FF_001A;
    /// 68000 Work RAM Player 3 sprite raw X (`0xFF001C`) & Y (`0xFF001E`).
    pub const WRAM_P3_X: u32 = 0x00FF_001C;
    pub const WRAM_P3_Y: u32 = 0x00FF_001E;
    /// 68000 Work RAM Player 4 sprite raw X (`0xFF0020`) & Y (`0xFF0022`).
    pub const WRAM_P4_X: u32 = 0x00FF_0020;
    pub const WRAM_P4_Y: u32 = 0x00FF_0022;
    /// Z80 RAM heartbeat byte on CPS-1 (`$D000`, offset `0` in `z80_ram`).
    pub const Z80_CPS1_HEARTBEAT: u16 = 0xD000;
    /// Z80 RAM heartbeat byte on CPS-1 QSound / CPS-2 (`$F000`, offset `0` in `z80_ram`).
    pub const Z80_QSOUND_HEARTBEAT: u16 = 0xF000;
    /// Expected 16-bit magic word written to & verified from 93C46 EEPROM word 0.
    pub const EEPROM_MAGIC_WORD: u16 = 0xC0DE;
}

/// Minimal clean-room big-endian Motorola 68000 code emitter for synthetic smoke ROMs.
struct M68kAsm {
    buf: Vec<u8>,
    origin: u32,
}

impl M68kAsm {
    fn new(origin: u32) -> Self {
        Self {
            buf: Vec::with_capacity(2048),
            origin,
        }
    }

    fn pc(&self) -> u32 {
        self.origin + self.buf.len() as u32
    }

    fn w16(&mut self, val: u16) {
        self.buf.extend_from_slice(&val.to_be_bytes());
    }

    fn w32(&mut self, val: u32) {
        self.buf.extend_from_slice(&val.to_be_bytes());
    }

    fn move_b_imm_abs(&mut self, imm: u8, addr: u32) {
        self.w16(0x13FC);
        self.w16(u16::from(imm));
        self.w32(addr);
    }

    fn move_w_imm_abs(&mut self, imm: u16, addr: u32) {
        self.w16(0x33FC);
        self.w16(imm);
        self.w32(addr);
    }

    fn movea_l_imm(&mut self, an: u16, imm: u32) {
        self.w16(0x207C | ((an & 7) << 9));
        self.w32(imm);
    }

    fn move_w_imm_an_post(&mut self, an: u16, imm: u16) {
        // MOVE.W #imm, (An)+
        self.w16(0x30FC | ((an & 7) << 9));
        self.w16(imm);
    }

    fn move_w_d0_an_post(&mut self, an: u16) {
        // MOVE.W D0, (An)+
        self.w16(0x30C0 | ((an & 7) << 9));
    }

    fn move_w_imm_dn(&mut self, dn: u16, imm: u16) {
        self.w16(0x303C | ((dn & 7) << 9));
        self.w16(imm);
    }

    fn move_w_abs_to_dn(&mut self, src_addr: u32, dn: u16) {
        self.w16(0x3039 | ((dn & 7) << 9));
        self.w32(src_addr);
    }

    fn move_w_dn_to_abs(&mut self, dn: u16, dst_addr: u32) {
        self.w16(0x33C0 | (dn & 7));
        self.w32(dst_addr);
    }

    fn move_b_abs_to_d0(&mut self, src_addr: u32) {
        self.w16(0x1039);
        self.w32(src_addr);
    }

    fn move_b_abs_to_abs(&mut self, src_addr: u32, dst_addr: u32) {
        self.w16(0x13F9);
        self.w32(src_addr);
        self.w32(dst_addr);
    }

    fn move_w_abs_to_abs(&mut self, src_addr: u32, dst_addr: u32) {
        self.w16(0x33F9);
        self.w32(src_addr);
        self.w32(dst_addr);
    }

    fn addq_w_abs(&mut self, imm: u16, addr: u32) {
        self.w16(0x5079 | ((imm & 7) << 9));
        self.w32(addr);
    }

    fn subq_w_abs(&mut self, imm: u16, addr: u32) {
        self.w16(0x5179 | ((imm & 7) << 9));
        self.w32(addr);
    }

    fn addq_w_dn(&mut self, imm: u16, dn: u16) {
        self.w16(0x5040 | ((imm & 7) << 9) | (dn & 7));
    }

    fn lsl_w_1_dn(&mut self, dn: u16) {
        // LSL.W #1, Dn -> 1110 001 1 01 001 rrr = 0xE348 | dn
        self.w16(0xE348 | (dn & 7));
    }

    fn btst_imm_d0(&mut self, bit: u8) {
        self.w16(0x0800);
        self.w16(u16::from(bit));
    }

    fn bne_s(&mut self, skip_bytes: i8) {
        self.w16(0x6600 | u16::from(skip_bytes as u8));
    }

    fn beq_s(&mut self, skip_bytes: i8) {
        self.w16(0x6700 | u16::from(skip_bytes as u8));
    }

    fn bra_s(&mut self, disp: i8) {
        self.w16(0x6000 | u16::from(disp as u8));
    }

    fn dbra(&mut self, dn: u16, target_pc: u32) {
        self.w16(0x51C8 | (dn & 7));
        let disp = target_pc.wrapping_sub(self.pc()) as i16;
        self.w16(disp as u16);
    }

    fn stop(&mut self, sr_imm: u16) {
        self.w16(0x4E72);
        self.w16(sr_imm);
    }

    fn rte(&mut self) {
        self.w16(0x4E73);
    }

    fn movem_push_d0_d1_a0(&mut self) {
        // MOVEM.L D0-D1/A0, -(A7) -> pre-decrement bit order: A7..A0 (bits 0..7), D7..D0 (bits 8..15)
        // D0 = bit 15, D1 = bit 14, A0 = bit 7 -> 0xC080
        self.w16(0x48E7);
        self.w16(0xC080);
    }

    fn movem_pop_d0_d1_a0(&mut self) {
        // MOVEM.L (A7)+, D0-D1/A0 -> post-increment bit order: D0..D7 (0..7), A0..A7 (8..15)
        // D0 = bit 0, D1 = bit 1, A0 = bit 8 -> 0x0103
        self.w16(0x4CDF);
        self.w16(0x0103);
    }

    /// Emits a 93C46 bit-bang write pulse on authentic CPS-2 EVEN `$804040`
    /// (`CS = 0x40`, `CLK = 0x20`, `DI = 0x10`).
    fn eeprom_clock_bit(&mut self, bit: bool) {
        let base = if bit { 0x50u8 } else { 0x40u8 };
        self.move_b_imm_abs(base, 0x0080_4040);
        self.move_b_imm_abs(base | 0x20, 0x0080_4040);
        self.move_b_imm_abs(base, 0x0080_4040);
    }

    /// Emits `bits` MSB-first bits of `val` over the 93C46 Microwire interface.
    fn eeprom_send_bits(&mut self, val: u32, count: u8) {
        for i in (0..count).rev() {
            self.eeprom_clock_bit(((val >> i) & 1) != 0);
        }
    }
}

/// Builds authentic CPS 4bpp planar GFX ROM (`16 KiB`) with tiles for Scroll 1/2/3 & `2×2` Objects.
fn build_smoke_gfx_rom() -> Vec<u8> {
    const GFX_SIZE: usize = 16 * 1024;
    let mut gfx = vec![0xFFu8; GFX_SIZE]; // Color 15 = transparent across unused tiles!

    let mut write_8px_span = |byte_off: usize, pixels: [u8; 8]| {
        let encoded = encode_cps_planar_span(pixels);
        gfx[byte_off..byte_off + 4].copy_from_slice(&encoded);
    };

    // 1. Scroll 1 (`8×8`, 64-byte stride): Tile 1 at `64..128` (HUD / priority-mask banner)
    // Color 2 is promoted via `priority_mask[0]` above sprites; color 15 is transparent.
    for row in 0..8usize {
        let pixels = if row == 0 || row == 7 {
            [2, 2, 2, 2, 2, 2, 2, 2]
        } else if row == 3 || row == 4 {
            [15, 1, 1, 2, 2, 1, 1, 15]
        } else {
            [15, 15, 3, 15, 15, 3, 15, 15]
        };
        write_8px_span(64 + row * 8, pixels);
    }

    // 2. Scroll 2 (`16×16`, 128-byte stride): Tile 2 at `256..384` (Rowscroll perspective floor)
    for row in 0..16usize {
        let c_a = if (row & 4) == 0 { 1 } else { 4 };
        let c_b = if (row & 4) == 0 { 4 } else { 1 };
        let left = [c_a, c_a, c_a, c_a, c_b, c_b, c_b, c_b];
        let right = [c_a, c_a, 15, 15, c_b, c_b, 15, 15];
        write_8px_span(256 + row * 8, left);
        write_8px_span(256 + row * 8 + 4, right);
    }

    // 3. Scroll 3 (`32×32`, 512-byte stride): Tile 1 at `512..1024` (Distant grid skyline)
    for row in 0..32usize {
        for half in 0..4usize {
            let mut px = [15u8; 8];
            if row >= 22 {
                let c = if ((row + half) & 1) == 0 { 1 } else { 2 };
                px = [c, c, c, c, c, c, c, c];
            } else if row == 21 {
                px = [3, 3, 3, 3, 3, 3, 3, 3];
            }
            write_8px_span(512 + row * 16 + half * 4, px);
        }
    }

    // 4. `2×2` Object Sprite Block (`16×16` tiles at codes `16, 17, 32, 33`, 128-byte stride)
    let obj_tiles: &[(usize, u8)] = &[(16, 1), (17, 2), (32, 3), (33, 4)];
    for &(code, fill) in obj_tiles {
        let base = code * 128;
        for row in 0..16usize {
            let mut left = [fill; 8];
            let mut right = [fill; 8];
            if row == 0 || row == 15 {
                left = [5; 8];
                right = [5; 8];
            } else {
                left[0] = 5;
                right[7] = 5;
            }
            write_8px_span(base + row * 8, left);
            write_8px_span(base + row * 8 + 4, right);
        }
    }

    gfx
}

/// Builds clean-room `8 KiB` audio sample ROM shared by OKI MSM6295 (CPS-1) and HLE QSound (CPS-1Q/CPS-2):
/// - `0x0000..0x03FF`: OKI MSM6295 128-entry phrase table (Phrase 1 -> `0x0400..=0x07FF`)
/// - `0x0400..0x07FF`: Valid 4-bit OKI ADPCM audio waveform
/// - `0x1000..0x1FFF`: Signed 8-bit PCM harmonic triangle wave for QSound 16-ch PCM.
fn build_smoke_sample_rom() -> Vec<u8> {
    const SAMPLE_ROM_SIZE: usize = 8 * 1024;
    let mut rom = vec![0u8; SAMPLE_ROM_SIZE];

    // Phrase 1 at offset 8 (`start = 0x0400`, `stop = 0x07FF`).
    let phrase1 = PhraseEntry::new(0x0400, 0x07FF);
    rom[8..16].copy_from_slice(&phrase1.to_bytes());

    // Encode a clean 4-bit OKI ADPCM triangle wave into `0x0400..=0x07FF`.
    let mut enc_signal = 0i32;
    let mut enc_step = 0u8;
    for i in 0..1024usize {
        let phase0 = ((i * 2) % 32) as i32;
        let phase1 = ((i * 2 + 1) % 32) as i32;
        let tri = |p: i32| -> i16 {
            let v = if p < 16 {
                p * 200 - 1500
            } else {
                (31 - p) * 200 - 1500
            };
            v as i16
        };
        rom[0x0400 + i] = encode_pair(tri(phase0), tri(phase1), &mut enc_signal, &mut enc_step);
    }

    // Populate signed 8-bit PCM harmonic wave at `0x1000..0x2000` for HLE QSound PCM channels.
    for i in 0..4096usize {
        let p = (i % 64) as i32;
        let v = if p < 16 {
            p * 6
        } else if p < 48 {
            96 - (p - 16) * 6
        } else {
            -96 + (p - 48) * 6
        };
        rom[0x1000 + i] = (v as i8) as u8;
    }

    rom
}

/// Builds a dual-mode clean-room Z80 sound driver that auto-detects CPS-1 vs QSound hardware
/// by probing `$D007` (`0x80` ready on QSound, `0x00` zeroed RAM on CPS-1).
fn build_smoke_z80_rom() -> Vec<u8> {
    let mut z = Vec::with_capacity(512);
    // $0000: DI; LD A, ($D007); BIT 7, A; JP NZ, qsound_entry
    z.extend_from_slice(&[0xF3, 0x3A, 0x07, 0xD0, 0xCB, 0x7F, 0xC2]);
    let qsound_jp_patch = z.len();
    z.extend_from_slice(&[0x00, 0x00]); // patched below

    // ---- CPS-1 Branch (YM2151 OPM + OKI MSM6295) ----
    // LD SP, $D7FF
    z.extend_from_slice(&[0x31, 0xFF, 0xD7]);
    // LD HL, $F000 (YM2151 addr/data)
    z.extend_from_slice(&[0x21, 0x00, 0xF0]);
    let opm_writes: &[(u8, u8)] = &[
        (0x20, 0xC7), // Ch0 RL=Both, FL=0, CON=7 (all carriers)
        (0x28, 0x4A), // Ch0 KC = A4 (440 Hz @ 3.579545 MHz)
        (0x30, 0x00), // Ch0 KF = 0
        (0x40, 0x01), // Ch0 M1 MUL=1
        (0x48, 0x02), // Ch0 M2 MUL=2
        (0x60, 0x10), // Ch0 M1 TL=16
        (0x68, 0x18), // Ch0 M2 TL=24
        (0x80, 0x1F), // Ch0 M1 AR=31
        (0x88, 0x1F), // Ch0 M2 AR=31
        (0xE0, 0x0F), // Ch0 M1 D1L=0, RR=15
        (0xE8, 0x0F), // Ch0 M2 D1L=0, RR=15
        (0x08, 0x78), // Ch0 Key-On all 4 operators
    ];
    for &(reg, val) in opm_writes {
        // LD (HL), reg; INC L; LD (HL), val; DEC L
        z.extend_from_slice(&[0x36, reg, 0x2C, 0x36, val, 0x2D]);
    }
    // Trigger OKI MSM6295 Phrase 1 on Ch0 (0 dB attenuation): $81 then $10 -> $F002
    z.extend_from_slice(&[0x3E, 0x81, 0x32, 0x02, 0xF0, 0x3E, 0x10, 0x32, 0x02, 0xF0]);

    // CPS-1 Loop: increment ($D000) heartbeat and latch ($F008) -> ($D001)
    let cps1_loop = z.len() as u16;
    z.extend_from_slice(&[
        0x21,
        0x00,
        0xD0, // LD HL, $D000
        0x34, // INC (HL)
        0x3A,
        0x08,
        0xF0, // LD A, ($F008)
        0x32,
        0x01,
        0xD0, // LD ($D001), A
        0xC3,
        (cps1_loop & 0xFF) as u8,
        (cps1_loop >> 8) as u8, // JP cps1_loop
    ]);

    // ---- CPS-1 QSound / CPS-2 Branch (Clean-Room HLE QSound DSP) ----
    let qsound_entry = z.len() as u16;
    z[qsound_jp_patch] = (qsound_entry & 0xFF) as u8;
    z[qsound_jp_patch + 1] = (qsound_entry >> 8) as u8;

    // LD SP, $FFFF
    z.extend_from_slice(&[0x31, 0xFF, 0xFF]);

    // Helper: write authentic QSound register (cmd, val16) via $D000/$D001/$D002
    let q_writes: &[(u8, u16)] = &[
        // PCM Ch 0: bank 0 (`0x78` = Ch0 bank!), start 0x1000, end 0x13FF, loop 0x0400, pitch 0x0600, pan left, vol 0x2000
        (0x78, 0x8000),
        (0x01, 0x1000),
        (0x05, 0x13FF),
        (0x04, 0x0400),
        (0x02, 0x0600),
        (0x80, 0x0114),
        (0xBA, 0x2800),
        (0x06, 0x2000),
        // PCM Ch 1: bank 0 (`0x00` = Ch1 bank!), start 0x1000, end 0x13FF, loop 0x0400, pitch 0x0900, pan right, vol 0x1800
        (0x00, 0x8000),
        (0x09, 0x1000),
        (0x0D, 0x13FF),
        (0x0C, 0x0400),
        (0x0A, 0x0900),
        (0x81, 0x012C),
        (0xBB, 0x2400),
        (0x0E, 0x1800),
        // ADPCM Ch 0 (stride-4 `0xCA..0xCD`): start 0x0400, end 0x07FF, bank 0, vol 0x1800, pan center, key-on
        (0xCA, 0x0400),
        (0xCB, 0x07FF),
        (0xCC, 0x8000),
        (0xCD, 0x1800),
        (0x90, 0x0120),
        (0xD6, 0x0001),
        // Echo DSP: feedback 0x2400, delay = `0x0554 + 384 = 0x06D4`
        (0x93, 0x2400),
        (0xD9, 0x06D4),
    ];
    // LD HL, $D000
    z.extend_from_slice(&[0x21, 0x00, 0xD0]);
    for &(cmd, val) in q_writes {
        let [hi, lo] = val.to_be_bytes();
        // LD (HL), hi; INC L; LD (HL), lo; INC L; LD (HL), cmd; DEC L; DEC L
        z.extend_from_slice(&[0x36, hi, 0x2C, 0x36, lo, 0x2C, 0x36, cmd, 0x2D, 0x2D]);
    }

    // QSound Loop: increment ($F000) heartbeat and echo shared RAM ($C000) -> ($C001)
    let qs_loop = z.len() as u16;
    z.extend_from_slice(&[
        0x21,
        0x00,
        0xF0, // LD HL, $F000
        0x34, // INC (HL)
        0x3A,
        0x00,
        0xC0, // LD A, ($C000)
        0x32,
        0x01,
        0xC0, // LD ($C001), A
        0xC3,
        (qs_loop & 0xFF) as u8,
        (qs_loop >> 8) as u8, // JP qs_loop
    ]);

    // Pad cleanly to 1 KiB
    z.resize(1024, 0x00);
    z
}

/// Builds the 68000 program ROM (`8 KiB`) for the clean-room synthetic smoke container.
fn build_smoke_m68k_rom() -> Vec<u8> {
    const ROM_SIZE: usize = 8 * 1024;
    const ENTRY_PC: u32 = 0x000200;
    const RASTER_PC: u32 = 0x000A00;
    const VBLANK_PC: u32 = 0x000A80;
    const RTE_STUB_PC: u32 = 0x0009FC;

    let mut rom = vec![0u8; ROM_SIZE];
    let write_u32 = |buf: &mut [u8], off: usize, val: u32| {
        buf[off..off + 4].copy_from_slice(&val.to_be_bytes());
    };

    // ---- 1. Motorola 68000 Exception Vectors (`$000000..$0000FF`) ----
    write_u32(&mut rom, 0x00, 0x00FF_FE00); // Initial SSP
    write_u32(&mut rom, 0x04, ENTRY_PC); // Initial PC
    for vec_idx in 2..64usize {
        write_u32(&mut rom, vec_idx * 4, RTE_STUB_PC);
    }
    write_u32(&mut rom, 26 * 4, VBLANK_PC); // Level 2 Autovector: VBlank
    write_u32(&mut rom, 28 * 4, RASTER_PC); // Level 4 Autovector: CPS-2 Raster IRQ
    rom[RTE_STUB_PC as usize..RTE_STUB_PC as usize + 2].copy_from_slice(&0x4E73u16.to_be_bytes());

    // ---- 2. Cold-Boot Routine (`ENTRY_PC = $000200`) ----
    let mut a = M68kAsm::new(ENTRY_PC);

    // Configure CPS-A base addresses:
    // Obj=$900000, Scroll1=$908000, Scroll2=$90C000, Scroll3=$910000, Rowscroll=$902000, Palette=$904000
    a.move_w_imm_abs(0x9000, 0x0080_0100); // obj_base
    a.move_w_imm_abs(0x9080, 0x0080_0102); // scroll1_base
    a.move_w_imm_abs(0x90C0, 0x0080_0104); // scroll2_base
    a.move_w_imm_abs(0x9100, 0x0080_0106); // scroll3_base
    a.move_w_imm_abs(0x9020, 0x0080_0108); // rowscroll_base
    a.move_w_imm_abs(0x0000, 0x0080_0120); // rowscroll_start = 0
    a.move_w_imm_abs(0x0001, 0x0080_0122); // video_control = Rowscroll ON

    // Configure CPS-B:
    // Canonical Capcom layer_ctrl back->front `[l0=3(S3), l1=2(S2), l2=0(Obj), l3=1(S1)]`:
    // `(3<<6) | (2<<8) | (0<<10) | (1<<12) | 0x3E = 0x12FE` (S1/2/3 + Star1/2 enabled)
    a.move_w_imm_abs(0x12FE, 0x0080_0166);
    // Priority mask 0: promote color index 2 (`bit 2 = 0x0004`) above Objects!
    a.move_w_imm_abs(0x0004, 0x0080_0168);
    a.move_w_imm_abs(0x003F, 0x0080_0170); // Enable all 6 palette pages

    // Configure authentic CPS-2 FRG registers (`$400004=PRI, $400008=XOFFS, $40000A=YOFFS, $40000E=BANK`)
    // and CPS-B scanline raster IRQs (`$80014E=IRQ0, $800150=IRQ1, $800152=CTRL`):
    a.move_w_imm_abs(0x1240, 0x0040_0004); // CPS2_OBJ_PRI (S3=1, S2=2, S1=4)
    a.move_w_imm_abs(0x0040, 0x0040_0008); // obj_x_offset = 64
    a.move_w_imm_abs(0x0010, 0x0040_000A); // obj_y_offset = 16
    a.move_w_imm_abs(0x0000, 0x0040_000E); // obj_bank = 0
    a.move_w_imm_abs(16 + 112, 0x0080_014E); // IRQ0 on hardware scanline 128 (visible line 112)!
    a.move_w_imm_abs(0x01FF, 0x0080_0150); // IRQ1 disabled
    a.move_w_imm_abs(0x0010, 0x0080_0152); // IRQ0 auto-reload enabled

    // Populate Palettes in GFX RAM (`$904000`, 6 pages × 1024 bytes):
    // Page 0 (Objects @ $904000): Pal 0 colors 0..5
    a.movea_l_imm(0, 0x0090_4000);
    for &c in &[0xF000u16, 0xFF33, 0xF3F3, 0xF39F, 0xFF3F, 0xFFF2] {
        a.move_w_imm_an_post(0, c);
    }
    // Page 1 (Scroll 1 @ $904400): Pal 0 colors 0..3
    a.movea_l_imm(0, 0x0090_4400);
    for &c in &[0xF000u16, 0xFEEE, 0xFFF0, 0xF2DF] {
        a.move_w_imm_an_post(0, c);
    }
    // Page 2 (Scroll 2 @ $904800): Pal 0 colors 0..4
    a.movea_l_imm(0, 0x0090_4800);
    for &c in &[0xF000u16, 0xF48E, 0xFF80, 0xF8E4, 0xF25A] {
        a.move_w_imm_an_post(0, c);
    }
    // Page 3 (Scroll 3 @ $904C00): Pal 0 colors 0..3
    a.movea_l_imm(0, 0x0090_4C00);
    for &c in &[0xF000u16, 0xF357, 0xF469, 0xF9BF] {
        a.move_w_imm_an_post(0, c);
    }
    // Page 4 & 5 (Starfields @ $905000, $905400): bright white/cyan/gold stars
    a.movea_l_imm(0, 0x0090_5000);
    a.move_w_imm_dn(0, 127);
    let star_pal_loop = a.pc();
    a.move_w_imm_an_post(0, 0xFDEF);
    a.move_w_imm_an_post(0, 0xFFE8);
    a.dbra(0, star_pal_loop);
    a.movea_l_imm(0, 0x0090_5400);
    a.move_w_imm_dn(0, 127);
    let star2_pal_loop = a.pc();
    a.move_w_imm_an_post(0, 0xF9DF);
    a.move_w_imm_an_post(0, 0xFADF);
    a.dbra(0, star2_pal_loop);

    // Backdrop color (`0xBFF` -> `$904000 + 0x17FE = $9057FE`): deep arcade sky blue
    a.move_w_imm_abs(0xF125, 0x0090_57FE);
    // Trigger authentic hardware palette DMA into CRAM via `$80010A`!
    a.move_w_imm_abs(0x9040, 0x0080_010A);

    // Populate Scroll 1 (`$908000`, tile row 3 -> map_y 24..31 -> visible y 8..15 with +16 Y viewport offset):
    a.movea_l_imm(0, 0x0090_8000);
    a.move_w_imm_dn(0, 63);
    let s1_col_loop = a.pc();
    // Skip rows 0..2 (`3 * 4 = 12` bytes), write Tile 1 at row 3, skip rows 4..63 (`60 * 4 = 240` bytes)
    a.w16(0xD0FC);
    a.w16(12);
    a.move_w_imm_an_post(0, 0x0001);
    a.move_w_imm_an_post(0, 0x0000);
    a.w16(0xD0FC);
    a.w16(240);
    a.dbra(0, s1_col_loop);

    // Populate Scroll 2 (`$90C000`, tile rows 10..=14 -> map_y 160..239 -> visible y 144..223):
    a.movea_l_imm(0, 0x0090_C000);
    a.move_w_imm_dn(0, 63);
    let s2_col_loop = a.pc();
    // Skip rows 0..9 (`10 * 4 = 40` bytes)
    a.w16(0xD0FC);
    a.w16(40);
    for _ in 0..5 {
        a.move_w_imm_an_post(0, 0x0002);
        a.move_w_imm_an_post(0, 0x0000);
    }
    // Skip remaining 49 cells (`49 * 4 = 196` bytes)
    a.w16(0xD0FC);
    a.w16(196);
    a.dbra(0, s2_col_loop);

    // Populate Scroll 3 (`$910000`, row 4 -> map_y 128..159 -> visible y 112..143 skyline): Tile 1
    a.movea_l_imm(0, 0x0091_0000);
    a.move_w_imm_dn(0, 63);
    let s3_col_loop = a.pc();
    a.w16(0xD0FC);
    a.w16(16); // skip rows 0..3
    a.move_w_imm_an_post(0, 0x0001);
    a.move_w_imm_an_post(0, 0x0000);
    a.w16(0xD0FC);
    a.w16(236); // skip rows 5..63
    a.dbra(0, s3_col_loop);

    // Exercise 93C46 Serial EEPROM via authentic CPS-2 EVEN `$804040` (`CS=0x40, CLK=0x20, DI=0x10`)
    // and EVEN `$804020` bit 0 (`DO`): EWEN -> WRITE addr 0 = 0xC0DE -> READ addr 0 -> WRAM
    // 1. EWEN (`1_0011_0000`, 9 bits)
    a.move_b_imm_abs(0x00, 0x0080_4040);
    a.eeprom_send_bits(0b1_0011_0000, 9);
    a.move_b_imm_abs(0x00, 0x0080_4040);
    // 2. WRITE addr 0 = 0xC0DE (`1_0100_0000` + 16-bit data = 25 bits)
    a.eeprom_send_bits(
        (0b1_0100_0000_u32 << 16) | u32::from(smoke_addrs::EEPROM_MAGIC_WORD),
        25,
    );
    a.move_b_imm_abs(0x00, 0x0080_4040);
    // 3. READ addr 0 (`1_1000_0000`, 9 bits) then clock out 16 bits from `$804020` bit 0 into D0
    a.eeprom_send_bits(0b1_1000_0000, 9);
    a.move_w_imm_dn(0, 0x0000); // D0 = accumulator
    a.move_w_imm_dn(1, 15); // D1 = 16-bit loop counter
    let eep_read_loop = a.pc();
    a.move_b_imm_abs(0x60, 0x0080_4040); // CS=0x40 | CLK=0x20 (shifts next bit onto DO)
    a.lsl_w_1_dn(0); // D0 <<= 1
                     // Test bit 0 of `$804020`: BTST #0, ($00804020).L -> `0x0839, 0x0000, 0x00804020`
    a.w16(0x0839);
    a.w16(0x0000);
    a.w32(0x0080_4020);
    a.beq_s(2); // skip 2-byte ADDQ.W #1, D0 if bit 0 == 0
    a.addq_w_dn(1, 0);
    a.move_b_imm_abs(0x40, 0x0080_4040); // CS=0x40, CLK=0
    a.dbra(1, eep_read_loop);
    a.move_b_imm_abs(0x00, 0x0080_4040); // CS=0 (end transaction)
    a.move_w_dn_to_abs(0, smoke_addrs::WRAM_EEPROM_READBACK);

    // Initialize WRAM state & player sprite coordinates
    a.move_w_imm_abs(0, smoke_addrs::WRAM_FRAME_COUNTER);
    a.move_w_imm_abs(0, smoke_addrs::WRAM_RASTER_COUNTER);
    a.move_w_imm_abs(64 + 144, smoke_addrs::WRAM_P1_X);
    a.move_w_imm_abs(16 + 96, smoke_addrs::WRAM_P1_Y);
    a.move_w_imm_abs(64 + 224, smoke_addrs::WRAM_P2_X);
    a.move_w_imm_abs(16 + 96, smoke_addrs::WRAM_P2_Y);
    a.move_w_imm_abs(64 + 96, smoke_addrs::WRAM_P3_X);
    a.move_w_imm_abs(16 + 136, smoke_addrs::WRAM_P3_Y);
    a.move_w_imm_abs(64 + 272, smoke_addrs::WRAM_P4_X);
    a.move_w_imm_abs(16 + 136, smoke_addrs::WRAM_P4_Y);

    // Send initial sound command `0x01` to CPS-1 latch (`$800180`), CPS-2 (`$618001`), & CPS-1.5 (`$F18001`)
    a.move_b_imm_abs(0x01, 0x0080_0180);
    a.move_b_imm_abs(0x01, 0x0061_8001);
    a.move_b_imm_abs(0x01, 0x00F1_8001);

    // Main idle loop waiting cleanly for Level 2 VBlank & Level 4 Raster IRQs
    let main_loop = a.pc();
    a.stop(0x2000);
    let back = main_loop.wrapping_sub(a.pc() + 2) as i8;
    a.bra_s(back);

    assert!(a.pc() < RTE_STUB_PC, "cold boot code exceeded RASTER_PC");
    rom[ENTRY_PC as usize..ENTRY_PC as usize + a.buf.len()].copy_from_slice(&a.buf);

    // ---- 3. CPS-2 Scanline Raster IRQ Handler (`RASTER_PC = $000A00`, Level 4) ----
    let mut r = M68kAsm::new(RASTER_PC);
    r.addq_w_abs(1, smoke_addrs::WRAM_RASTER_COUNTER);
    // Mid-frame backdrop split to warm arcade sunset orange (`0xF831`) + trigger palette DMA!
    r.move_w_imm_abs(0xF831, 0x0090_57FE);
    r.move_w_imm_abs(0x9040, 0x0080_010A);
    // Ack IRQ0 while keeping IRQ0 auto-reload enabled (`$800152`)
    r.move_w_imm_abs(0x0011, 0x0080_0152);
    r.rte();
    assert!(r.pc() < VBLANK_PC, "raster handler overlapped VBlank");
    rom[RASTER_PC as usize..RASTER_PC as usize + r.buf.len()].copy_from_slice(&r.buf);

    // ---- 4. VBlank IRQ Handler (`VBLANK_PC = $000A80`, Level 2) ----
    let mut v = M68kAsm::new(VBLANK_PC);
    v.movem_push_d0_d1_a0();

    // Restore top-of-frame sky backdrop color (`0xF125`) + trigger palette DMA!
    v.move_w_imm_abs(0xF125, 0x0090_57FE);
    v.move_w_imm_abs(0x9040, 0x0080_010A);

    // Increment frame counter
    v.addq_w_abs(1, smoke_addrs::WRAM_FRAME_COUNTER);

    // Animate Scroll 1/2/3 & Starfield 1/2 X registers from frame counter
    v.move_w_abs_to_dn(smoke_addrs::WRAM_FRAME_COUNTER, 0);
    v.move_w_dn_to_abs(0, 0x0080_010C); // scroll1_x
    v.move_w_dn_to_abs(0, 0x0080_0110); // scroll2_x
    v.move_w_dn_to_abs(0, 0x0080_0118); // star1_x
    v.addq_w_dn(1, 0);
    v.move_w_dn_to_abs(0, 0x0080_011C); // star2_x

    // Fill 240-line Scroll 2 Rowscroll table (`$902000`) covering hardware scanlines `0..239`
    v.movea_l_imm(0, 0x0090_2000);
    v.move_w_abs_to_dn(smoke_addrs::WRAM_FRAME_COUNTER, 0);
    v.move_w_imm_dn(1, 239);
    let rs_loop = v.pc();
    v.move_w_d0_an_post(0);
    v.addq_w_dn(1, 0);
    v.dbra(1, rs_loop);

    // Poll authentic big-endian P1 (`$804001`), P2 (`$804000`), System (`$804021`), & 4P/Kick inputs
    v.move_b_abs_to_abs(0x0080_4001, smoke_addrs::WRAM_P1_RAW);
    v.move_b_abs_to_abs(0x0080_4000, smoke_addrs::WRAM_P2_RAW);
    v.move_b_abs_to_abs(0x0080_0177, smoke_addrs::WRAM_KICK_12);
    v.move_b_abs_to_abs(0x0080_0179, smoke_addrs::WRAM_P3_RAW);
    v.move_b_abs_to_abs(0x0080_4021, smoke_addrs::WRAM_SYS_RAW);
    v.move_b_abs_to_abs(0x0080_017B, smoke_addrs::WRAM_P4_RAW);
    v.move_b_abs_to_abs(0x0080_017D, smoke_addrs::WRAM_KICK_34);
    v.move_b_abs_to_abs(0x0080_4032, smoke_addrs::WRAM_REGION_CODE);

    // Helper: update `(x_addr, y_addr)` by ±2 px from active-LOW stick byte at `raw_addr`
    let player_coords = [
        (
            smoke_addrs::WRAM_P1_RAW,
            smoke_addrs::WRAM_P1_X,
            smoke_addrs::WRAM_P1_Y,
        ),
        (
            smoke_addrs::WRAM_P2_RAW,
            smoke_addrs::WRAM_P2_X,
            smoke_addrs::WRAM_P2_Y,
        ),
        (
            smoke_addrs::WRAM_P3_RAW,
            smoke_addrs::WRAM_P3_X,
            smoke_addrs::WRAM_P3_Y,
        ),
        (
            smoke_addrs::WRAM_P4_RAW,
            smoke_addrs::WRAM_P4_X,
            smoke_addrs::WRAM_P4_Y,
        ),
    ];
    for &(raw_addr, x_addr, y_addr) in &player_coords {
        v.move_b_abs_to_d0(raw_addr);
        // Bit 0 = Right
        v.btst_imm_d0(0);
        v.bne_s(6);
        v.addq_w_abs(2, x_addr);
        // Bit 1 = Left
        v.btst_imm_d0(1);
        v.bne_s(6);
        v.subq_w_abs(2, x_addr);
        // Bit 2 = Down
        v.btst_imm_d0(2);
        v.bne_s(6);
        v.addq_w_abs(2, y_addr);
        // Bit 3 = Up
        v.btst_imm_d0(3);
        v.bne_s(6);
        v.subq_w_abs(2, y_addr);
    }

    // Write 4 sprites to BOTH CPS-1 Object Table (`$900000`) and CPS-2 Object RAM (`$708000`):
    // Authentic CPS-2 encodes 3-bit priority in Word 0 (`raw_x >> 13`) and terminator in Word 1 (`raw_y & 0x8000`)!
    for &obj_base in &[0x0090_0000u32, 0x0070_8000u32] {
        // Sprite 0 (P1 `2×2` grouped block, prio 3 = `0x6000` in raw_x bits 15..13)
        v.move_w_abs_to_dn(smoke_addrs::WRAM_P1_X, 0);
        v.w16(0x0040); // ORI.W #0x6000, D0
        v.w16(0x6000);
        v.move_w_dn_to_abs(0, obj_base);
        v.move_w_abs_to_abs(smoke_addrs::WRAM_P1_Y, obj_base + 2);
        v.move_w_imm_abs(16, obj_base + 4);
        v.move_w_imm_abs(0x1100, obj_base + 6); // w=2, h=2, pal=0

        // Sprite 1 (P2)
        v.move_w_abs_to_abs(smoke_addrs::WRAM_P2_X, obj_base + 8);
        v.move_w_abs_to_abs(smoke_addrs::WRAM_P2_Y, obj_base + 10);
        v.move_w_imm_abs(17, obj_base + 12);
        v.move_w_imm_abs(0x0000, obj_base + 14);

        // Sprite 2 (P3)
        v.move_w_abs_to_abs(smoke_addrs::WRAM_P3_X, obj_base + 16);
        v.move_w_abs_to_abs(smoke_addrs::WRAM_P3_Y, obj_base + 18);
        v.move_w_imm_abs(32, obj_base + 20);
        v.move_w_imm_abs(0x0000, obj_base + 22);

        // Sprite 3 (P4)
        v.move_w_abs_to_abs(smoke_addrs::WRAM_P4_X, obj_base + 24);
        v.move_w_abs_to_abs(smoke_addrs::WRAM_P4_Y, obj_base + 26);
        v.move_w_imm_abs(33, obj_base + 28);
        v.move_w_imm_abs(0x0000, obj_base + 30);

        // End-of-list sentinel (`raw_y = 0x8000` for CPS-2 + `attr = 0xFF00` for CPS-1)
        v.move_w_imm_abs(0x0000, obj_base + 32);
        v.move_w_imm_abs(0x8000, obj_base + 34);
        v.move_w_imm_abs(0x0000, obj_base + 36);
        v.move_w_imm_abs(0xFF00, obj_base + 38);
    }

    // Flip CPS-2 double-buffered Object RAM bank (`$40000E`) so PPU latches the bank just written!
    v.move_w_abs_to_dn(smoke_addrs::WRAM_FRAME_COUNTER, 0);
    v.move_w_dn_to_abs(0, 0x0040_000E);

    // Echo frame counter low byte to sound command latch & QSound shared RAM
    v.move_b_abs_to_abs(smoke_addrs::WRAM_FRAME_COUNTER + 1, 0x0080_0180);
    v.move_b_abs_to_abs(smoke_addrs::WRAM_FRAME_COUNTER + 1, 0x0061_8001);
    v.move_b_abs_to_abs(smoke_addrs::WRAM_FRAME_COUNTER + 1, 0x00F1_8001);

    v.movem_pop_d0_d1_a0();
    v.rte();

    assert!(
        (VBLANK_PC as usize) + v.buf.len() <= ROM_SIZE,
        "VBlank handler exceeded 8 KiB smoke ROM"
    );
    rom[VBLANK_PC as usize..VBLANK_PC as usize + v.buf.len()].copy_from_slice(&v.buf);

    rom
}

/// Builds a 100% clean-room synthetic CPS-1 / CPS-2 smoke & benchmark container (`.cps` format,
/// defaulting to [`CpsEffectiveBoard::Cps1`] while seamlessly supporting `Cps1Qsound` & `Cps2`).
pub fn build_synthetic_smoke_rom() -> Vec<u8> {
    build_synthetic_smoke_rom_for_board(CpsEffectiveBoard::Cps1)
}

/// Builds a 100% clean-room synthetic CPS container tagged for a specific [`CpsEffectiveBoard`].
pub fn build_synthetic_smoke_rom_for_board(board: CpsEffectiveBoard) -> Vec<u8> {
    let prog = build_smoke_m68k_rom();
    let gfx = build_smoke_gfx_rom();
    let z80 = build_smoke_z80_rom();
    let sample = build_smoke_sample_rom();
    build_cps_container(board, &prog, &gfx, &z80, &sample, 0x0021, false)
}
