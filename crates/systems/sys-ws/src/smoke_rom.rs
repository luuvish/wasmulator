// SPDX-License-Identifier: MIT
//! Built-in clean-room synthetic NEC V30MZ WonderSwan / WonderSwan Color / SwanCrystal smoke ROM
//! (`build_synthetic_smoke_rom()`).
//!
//! 100% genuine NEC V30MZ (80186/V30) machine code exercising:
//! - Hardware model detection (`$A0 bit 1`: Mono 16 KiB IRAM 2bpp planar vs Color 64 KiB IRAM
//!   4bpp packed-pixel + 16×16 RGB444 palettes at `$FE00..$FFFF`)
//! - Color **GDMA** (`$40..$48`) tile upload & **SDMA Hyper Voice Stereo PCM** (`$4A..$52`, `$6A/$6B`)
//! - Screen 1 & Screen 2 scrolling (`$10..$13`), mid-frame Line Compare (`$03 = 72`) raster split,
//!   Screen 2 Window (`$08..$0B`), Sprite Window (`$0C..$0F`), and 16 Hardware Sprites
//! - 4-Channel Wavetable Audio (Ch1 melody, Ch2 bass, Ch3 hardware sweep `$8C/$8D`, Ch4 15-bit
//!   LFSR noise `$8E`)
//! - HBlank Timer (`$A4`), VBlank (`$B4 bit 6`), and Line Compare (`$B4 bit 4`) prioritized IRQs
//! - Bandai 2001/2003 ROM/SRAM banking (`$C0..$C3`, `$D2`), Cart SRAM write, Internal EEPROM read
//!   (`$BA..$BE`), and Seiko S-3511A RTC read (`$CA/$CB`)
//! - Live Dual-D-Pad (`X1..X4`, `Y1..Y4`) + `A` + `B` + `START` input matrix scanning (`$B5`)

use alloc::vec;
use alloc::vec::Vec;

/// Known IRAM telemetry addresses updated by the built-in clean-room V30MZ smoke ROM.
pub mod smoke_addrs {
    /// `u16` VBlank frame counter incremented by the VBlank ISR (`vec 0x26`).
    pub const VBLANK_COUNT: usize = 0x0100;
    /// `u16` Line Compare (`y = 72`) raster-split counter incremented by ISR (`vec 0x24`).
    pub const LINE_CMP_COUNT: usize = 0x0102;
    /// `u16` HBlank Timer counter incremented by ISR (`vec 0x27`).
    pub const HBL_TIMER_COUNT: usize = 0x0104;
    /// `u8` detected hardware mode (`1` = Color/SwanCrystal, `0` = Mono).
    pub const DETECTED_COLOR: usize = 0x0106;
    /// `u8` last scanned keypad Y1..Y4 nibble (`$B5` with `$10`).
    pub const KEY_Y: usize = 0x0110;
    /// `u8` last scanned keypad X1..X4 nibble (`$B5` with `$20`).
    pub const KEY_X: usize = 0x0111;
    /// `u8` last scanned keypad START/A/B nibble (`$B5` with `$40`).
    pub const KEY_BTN: usize = 0x0112;
    /// `u8` player cursor X coordinate (`0..223`).
    pub const CURSOR_X: usize = 0x0114;
    /// `u8` player cursor Y coordinate (`0..143`).
    pub const CURSOR_Y: usize = 0x0115;
    /// 7 bytes read from Seiko S-3511A RTC (`$CA = 0x15`).
    pub const RTC_BYTES: usize = 0x0120;
    /// 2 bytes read from Internal EEPROM word `$30` (first two owner-name bytes).
    pub const IEEPROM_WORD: usize = 0x0128;
    /// 4 bytes copied from ROM Bank 0 verification signature (`$22000`).
    pub const BANK0_MAGIC: usize = 0x012C;
    /// Wave RAM base in IRAM (`WAVE_BASE = 0x10` -> `$0400..$043F`).
    pub const WAVE_RAM: usize = 0x0400;
    /// Sprite attribute table base in IRAM (`SPR_BASE = 0x04` -> `$0800..$09FF`).
    pub const SPR_TABLE: usize = 0x0800;
    /// Screen 1 `32×32` tilemap base (`MAP_BASE lo = 2` -> `$1000..$17FF`).
    pub const SCR1_MAP: usize = 0x1000;
    /// Screen 2 `32×32` tilemap base (`MAP_BASE hi = 3` -> `$1800..$1FFF`).
    pub const SCR2_MAP: usize = 0x1800;
}

/// Minimal clean-room NEC V30MZ (80186/V30) real-mode assembler with automatic relative jump fixups.
struct V30Asm {
    code: Vec<u8>,
}

impl V30Asm {
    fn new() -> Self {
        Self {
            code: Vec::with_capacity(2048),
        }
    }

    #[inline]
    fn pc(&self) -> u16 {
        self.code.len() as u16
    }

    #[inline]
    fn emit(&mut self, bytes: &[u8]) {
        self.code.extend_from_slice(bytes);
    }

    #[inline]
    fn emit16(&mut self, v: u16) {
        self.code.extend_from_slice(&v.to_le_bytes());
    }

    fn cli(&mut self) {
        self.emit(&[0xFA]);
    }
    fn sti(&mut self) {
        self.emit(&[0xFB]);
    }
    fn cld(&mut self) {
        self.emit(&[0xFC]);
    }
    fn hlt(&mut self) {
        self.emit(&[0xF4]);
    }
    fn iret(&mut self) {
        self.emit(&[0xCF]);
    }
    fn pusha(&mut self) {
        self.emit(&[0x60]);
    }
    fn popa(&mut self) {
        self.emit(&[0x61]);
    }
    fn push_ds(&mut self) {
        self.emit(&[0x1E]);
    }
    fn pop_ds(&mut self) {
        self.emit(&[0x1F]);
    }
    fn push_es(&mut self) {
        self.emit(&[0x06]);
    }
    fn pop_es(&mut self) {
        self.emit(&[0x07]);
    }

    fn mov_al_imm(&mut self, v: u8) {
        self.emit(&[0xB0, v]);
    }
    fn mov_bl_imm(&mut self, v: u8) {
        self.emit(&[0xB3, v]);
    }
    fn mov_ah_imm(&mut self, v: u8) {
        self.emit(&[0xB4, v]);
    }
    fn mov_ax_imm(&mut self, v: u16) {
        self.emit(&[0xB8]);
        self.emit16(v);
    }
    fn mov_cx_imm(&mut self, v: u16) {
        self.emit(&[0xB9]);
        self.emit16(v);
    }
    fn mov_sp_imm(&mut self, v: u16) {
        self.emit(&[0xBC]);
        self.emit16(v);
    }
    fn mov_si_imm(&mut self, v: u16) {
        self.emit(&[0xBE]);
        self.emit16(v);
    }
    fn mov_di_imm(&mut self, v: u16) {
        self.emit(&[0xBF]);
        self.emit16(v);
    }

    fn mov_es_ax(&mut self) {
        self.emit(&[0x8E, 0xC0]);
    }
    fn mov_ss_ax(&mut self) {
        self.emit(&[0x8E, 0xD0]);
    }
    fn mov_ds_ax(&mut self) {
        self.emit(&[0x8E, 0xD8]);
    }

    fn out_imm_al(&mut self, port: u8) {
        self.emit(&[0xE6, port]);
    }
    fn out_imm_ax(&mut self, port: u8) {
        self.emit(&[0xE7, port]);
    }
    fn in_al_imm(&mut self, port: u8) {
        self.emit(&[0xE4, port]);
    }
    fn in_ax_imm(&mut self, port: u8) {
        self.emit(&[0xE5, port]);
    }

    fn out8(&mut self, port: u8, val: u8) {
        self.mov_al_imm(val);
        self.out_imm_al(port);
    }
    fn out16(&mut self, port: u8, val: u16) {
        self.mov_ax_imm(val);
        self.out_imm_ax(port);
    }

    fn mov_mem_al(&mut self, addr: u16) {
        self.emit(&[0xA2]);
        self.emit16(addr);
    }
    fn mov_mem_ax(&mut self, addr: u16) {
        self.emit(&[0xA3]);
        self.emit16(addr);
    }
    fn mov_al_mem(&mut self, addr: u16) {
        self.emit(&[0xA0]);
        self.emit16(addr);
    }
    fn mov_ax_mem(&mut self, addr: u16) {
        self.emit(&[0xA1]);
        self.emit16(addr);
    }
    fn inc_mem16(&mut self, addr: u16) {
        self.emit(&[0xFF, 0x06]);
        self.emit16(addr);
    }
    fn inc_mem8(&mut self, addr: u16) {
        self.emit(&[0xFE, 0x06]);
        self.emit16(addr);
    }
    fn dec_mem8(&mut self, addr: u16) {
        self.emit(&[0xFE, 0x0E]);
        self.emit16(addr);
    }
    fn test_al_imm(&mut self, mask: u8) {
        self.emit(&[0xA8, mask]);
    }
    fn and_al_imm(&mut self, mask: u8) {
        self.emit(&[0x24, mask]);
    }
    fn add_al_imm(&mut self, v: u8) {
        self.emit(&[0x04, v]);
    }
    fn add_ax_imm(&mut self, v: u16) {
        self.emit(&[0x05]);
        self.emit16(v);
    }
    fn xor_ax_ax(&mut self) {
        self.emit(&[0x31, 0xC0]);
    }
    fn shl_al_imm(&mut self, n: u8) {
        self.emit(&[0xC0, 0xE0, n]);
    }
    fn shr_al_imm(&mut self, n: u8) {
        self.emit(&[0xC0, 0xE8, n]);
    }
    fn mov_al_bl(&mut self) {
        self.emit(&[0x88, 0xD8]);
    }
    fn mov_bl_al(&mut self) {
        self.emit(&[0x88, 0xC3]);
    }
    fn mov_dl_al(&mut self) {
        self.emit(&[0x88, 0xC2]);
    }
    fn mov_al_dl(&mut self) {
        self.emit(&[0x88, 0xD0]);
    }
    fn mov_bx_ax(&mut self) {
        self.emit(&[0x89, 0xC3]);
    }
    fn mov_ax_cx(&mut self) {
        self.emit(&[0x89, 0xC8]);
    }
    fn cmp_ax_bx(&mut self) {
        self.emit(&[0x39, 0xD8]);
    }
    fn rep_movsw(&mut self) {
        self.emit(&[0xF3, 0xA5]);
    }
    fn rep_stosw(&mut self) {
        self.emit(&[0xF3, 0xAB]);
    }
    fn stosb(&mut self) {
        self.emit(&[0xAA]);
    }
    fn stosw(&mut self) {
        self.emit(&[0xAB]);
    }
    fn mov_mem_di_al(&mut self) {
        self.emit(&[0x88, 0x05]);
    }
    fn mov_es_di_ax(&mut self) {
        self.emit(&[0x26, 0x89, 0x05]);
    }
    fn add_di_imm(&mut self, v: u16) {
        self.emit(&[0x81, 0xC7]);
        self.emit16(v);
    }
    fn inc_di(&mut self) {
        self.emit(&[0x47]);
    }

    fn jz_placeholder(&mut self) -> usize {
        self.emit(&[0x74, 0x00]);
        self.code.len() - 1
    }
    fn jmp16_placeholder(&mut self) -> usize {
        self.emit(&[0xE9, 0x00, 0x00]);
        self.code.len() - 2
    }
    fn patch_rel8(&mut self, slot: usize) {
        let next = slot + 1;
        let disp = (self.code.len() as isize) - (next as isize);
        debug_assert!((-128..=127).contains(&disp), "rel8 out of range: {disp}");
        self.code[slot] = disp as i8 as u8;
    }
    fn patch_rel16(&mut self, slot: usize) {
        let next = slot + 2;
        let disp = (self.code.len() as isize) - (next as isize);
        let bytes = (disp as i16).to_le_bytes();
        self.code[slot] = bytes[0];
        self.code[slot + 1] = bytes[1];
    }
    fn jmp16_to(&mut self, target: u16) {
        let next = self.code.len() + 3;
        let disp = ((target as isize) - (next as isize)) as i16;
        self.emit(&[0xE9]);
        self.emit16(disp as u16);
    }
    fn loop_to(&mut self, target: u16) {
        let next = self.code.len() + 2;
        let disp = ((target as isize) - (next as isize)) as i8;
        self.emit(&[0xE2, disp as u8]);
    }
    fn jz_to(&mut self, target: u16) {
        let next = self.code.len() + 2;
        let disp = ((target as isize) - (next as isize)) as i8;
        self.emit(&[0x74, disp as u8]);
    }
}

/// Generates a crisp 4bpp packed tile (`32` bytes: `8×8`, 2 pixels/byte).
fn make_4bpp_packed_tile(pattern: impl Fn(usize, usize) -> u8) -> [u8; 32] {
    let mut tile = [0u8; 32];
    for y in 0..8 {
        for x_pair in 0..4 {
            let hi = pattern(x_pair * 2, y) & 0x0F;
            let lo = pattern(x_pair * 2 + 1, y) & 0x0F;
            tile[y * 4 + x_pair] = (hi << 4) | lo;
        }
    }
    tile
}

/// Generates a crisp 2bpp planar tile (`16` bytes: `8` rows × `[plane0, plane1]`).
fn make_2bpp_planar_tile(pattern: impl Fn(usize, usize) -> u8) -> [u8; 16] {
    let mut tile = [0u8; 16];
    for y in 0..8 {
        let mut p0 = 0u8;
        let mut p1 = 0u8;
        for x in 0..8 {
            let c = pattern(x, y) & 0x03;
            let bit = 7 - x;
            if (c & 1) != 0 {
                p0 |= 1 << bit;
            }
            if (c & 2) != 0 {
                p1 |= 1 << bit;
            }
        }
        tile[y * 2] = p0;
        tile[y * 2 + 1] = p1;
    }
    tile
}

/// Builds the default 128 KiB clean-room WonderSwan / WonderSwan Color / SwanCrystal synthetic
/// V30MZ smoke ROM (`color_supported = true`, horizontal default, 32 KiB SRAM, Seiko S-3511A RTC).
pub fn build_synthetic_smoke_rom() -> Vec<u8> {
    build_synthetic_smoke_rom_with_options(true, false, 0x02, true)
}

/// Builds a parameterized 128 KiB clean-room synthetic V30MZ smoke ROM for unit and integration
/// testing across Mono/Color, Horizontal/Vertical TATE footer flags, SRAM/EEPROM save types, and RTC.
pub fn build_synthetic_smoke_rom_with_options(
    color_supported: bool,
    vertical_header: bool,
    save_type: u8,
    has_rtc: bool,
) -> Vec<u8> {
    const ROM_LEN: usize = 128 * 1024;
    let mut rom = vec![0x00u8; ROM_LEN];

    // =========================================================================
    // BANK 0 ($00000..$0FFFF — mapped at $20000 via ROM_BANK0 $C2 = 0)
    // =========================================================================

    // 1. $0000..$03FF: 1024-byte Stereo Signed 8-bit Hyper Voice PCM waveform (L/R chord)
    for i in 0..512usize {
        // Simple clean deterministic triangle wave L (16-sample period) & R (24-sample period)
        let phase_l = (i & 15) as i32;
        let tri_l = if phase_l < 8 {
            phase_l * 16 - 64
        } else {
            (15 - phase_l) * 16 - 64
        };
        let phase_r = (i % 24) as i32;
        let tri_r = if phase_r < 12 {
            phase_r * 10 - 60
        } else {
            (23 - phase_r) * 10 - 60
        };
        rom[i * 2] = (tri_l as i8) as u8;
        rom[i * 2 + 1] = (tri_r as i8) as u8;
    }

    // 2. $1000..$13FF: 4bpp packed tiles (copied via Color GDMA to IRAM $4000)
    let tiles_4bpp: [[u8; 32]; 8] = [
        // Tile 0: transparent
        make_4bpp_packed_tile(|_, _| 0),
        // Tile 1: sky/checker background
        make_4bpp_packed_tile(|x, y| {
            if ((x ^ y) & 4) == 0 {
                1 + ((x + y) as u8 & 3)
            } else {
                5 + ((y >> 1) as u8 & 3)
            }
        }),
        // Tile 2: gradient bar
        make_4bpp_packed_tile(|x, y| 1 + ((x + y) as u8 % 14)),
        // Tile 3: Screen 2 window lattice overlay (color 0 transparent in center)
        make_4bpp_packed_tile(|x, y| {
            if x == 0 || y == 0 || x == 7 || y == 7 {
                11
            } else if x == y || x + y == 7 {
                13
            } else {
                0
            }
        }),
        // Tile 4: Player cursor diamond sprite
        make_4bpp_packed_tile(|x, y| {
            let dx = x.abs_diff(3);
            let dy = y.abs_diff(3);
            if dx + dy <= 3 {
                14 - (dx + dy) as u8
            } else {
                0
            }
        }),
        // Tile 5: Orbital sprite star
        make_4bpp_packed_tile(|x, y| {
            if x == 3 || x == 4 || y == 3 || y == 4 {
                15
            } else if (x == 2 || x == 5) && (y == 2 || y == 5) {
                12
            } else {
                0
            }
        }),
        // Tile 6: Button HUD inactive box
        make_4bpp_packed_tile(|x, y| {
            if x == 0 || x == 7 || y == 0 || y == 7 {
                6
            } else {
                2
            }
        }),
        // Tile 7: Button HUD active bright box
        make_4bpp_packed_tile(|x, y| {
            if x == 0 || x == 7 || y == 0 || y == 7 {
                15
            } else {
                13
            }
        }),
    ];
    for (i, t) in tiles_4bpp.iter().enumerate() {
        let base = 0x1000 + i * 32;
        rom[base..base + 32].copy_from_slice(t);
    }

    // 3. $1800..$18FF: 2bpp planar tiles for Mono mode (copied to IRAM $2000)
    let tiles_2bpp: [[u8; 16]; 8] = [
        make_2bpp_planar_tile(|_, _| 0),
        make_2bpp_planar_tile(|x, y| if ((x ^ y) & 4) == 0 { 1 } else { 2 }),
        make_2bpp_planar_tile(|x, y| ((x + y) as u8 >> 1) & 3),
        make_2bpp_planar_tile(|x, y| {
            if x == 0 || y == 0 || x == 7 || y == 7 {
                3
            } else if x == y {
                2
            } else {
                0
            }
        }),
        make_2bpp_planar_tile(|x, y| {
            let dx = x.abs_diff(3);
            let dy = y.abs_diff(3);
            if dx + dy <= 3 {
                3
            } else {
                0
            }
        }),
        make_2bpp_planar_tile(|x, y| if x == 3 || y == 3 { 3 } else { 0 }),
        make_2bpp_planar_tile(|x, y| {
            if x == 0 || x == 7 || y == 0 || y == 7 {
                2
            } else {
                1
            }
        }),
        make_2bpp_planar_tile(|x, y| {
            if x == 0 || x == 7 || y == 0 || y == 7 {
                3
            } else {
                2
            }
        }),
    ];
    for (i, t) in tiles_2bpp.iter().enumerate() {
        let base = 0x1800 + i * 16;
        rom[base..base + 16].copy_from_slice(t);
    }

    // 4. $2000..$200F: Bandai 2001/2003 bank signature bytes
    rom[0x2000..0x2008].copy_from_slice(b"WS2001OK");
    rom[0x2008..0x2010].copy_from_slice(b"WS2003OK");

    // 5. $2200..$23FF: 16×16 RGB444 Color Palette table (512 bytes, GDMA'd to IRAM $FE00)
    for pal in 0..16usize {
        for col in 0..16usize {
            let rgb444: u16 = if col == 0 {
                // Distinct deep backdrop tint per palette
                ((pal as u16 & 3) << 8) | ((pal as u16 & 7) << 4) | 0x0003
            } else {
                let r = ((col + pal) & 0x0F) as u16;
                let g = ((col * 2 + pal * 3) & 0x0F) as u16;
                let b = ((15 - col + pal * 5) & 0x0F) as u16;
                (r << 8) | (g << 4) | b
            };
            let off = 0x2200 + (pal * 16 + col) * 2;
            rom[off..off + 2].copy_from_slice(&rgb444.to_le_bytes());
        }
    }

    // 6. $2400..$243F: 4×16-byte 4-bit Wavetable RAM data (square, triangle, pulse, sawtooth)
    for i in 0..16usize {
        // Ch1: square wave
        rom[0x2400 + i] = if i < 8 { 0xFF } else { 0x00 };
        // Ch2: triangle wave
        let s0 = if i < 8 {
            i as u8 * 2
        } else {
            (15 - i) as u8 * 2
        };
        let s1 = (s0 + 1).min(15);
        rom[0x2410 + i] = (s1 << 4) | (s0 & 0x0F);
        // Ch3: narrow pulse (25% duty)
        rom[0x2420 + i] = if i < 4 { 0xEE } else { 0x11 };
        // Ch4: sawtooth
        rom[0x2430 + i] = ((i as u8) << 4) | (i as u8);
    }

    // =========================================================================
    // BANK 1 ($10000..$1FFFF — mapped at $F000:0000)
    // =========================================================================
    let mut a = V30Asm::new();

    // Jump past ISR stubs to main `start`
    let jmp_start = a.jmp16_placeholder();

    // ---- ISR: VBlank (vec 0x26 -> IVT $0098) ----
    let isr_vblank = a.pc();
    a.pusha();
    a.push_ds();
    a.xor_ax_ax();
    a.mov_ds_ax();
    a.inc_mem16(smoke_addrs::VBLANK_COUNT as u16);
    a.out8(0xB6, 0x40); // Ack VBlank IRQ
    a.pop_ds();
    a.popa();
    a.iret();

    // ---- ISR: Line Compare y=72 (vec 0x24 -> IVT $0090) ----
    let isr_line = a.pc();
    a.pusha();
    a.push_ds();
    a.xor_ax_ax();
    a.mov_ds_ax();
    a.inc_mem16(smoke_addrs::LINE_CMP_COUNT as u16);
    // Mid-screen raster split: offset SCR1_X by +24 on lower half of LCD
    a.in_al_imm(0x10);
    a.add_al_imm(24);
    a.out_imm_al(0x10);
    a.out8(0xB6, 0x10); // Ack Line Compare IRQ
    a.pop_ds();
    a.popa();
    a.iret();

    // ---- ISR: HBlank Timer (vec 0x27 -> IVT $009C) ----
    let isr_hbl = a.pc();
    a.pusha();
    a.push_ds();
    a.xor_ax_ax();
    a.mov_ds_ax();
    a.inc_mem16(smoke_addrs::HBL_TIMER_COUNT as u16);
    a.out8(0xB6, 0x80); // Ack HBlank Timer IRQ
    a.pop_ds();
    a.popa();
    a.iret();

    // ---- Entry point (`start`) ----
    a.patch_rel16(jmp_start);
    a.cli();
    a.cld();
    a.xor_ax_ax();
    a.mov_ds_ax();
    a.mov_es_ax();
    a.mov_ss_ax();
    a.mov_sp_imm(0x0FF0);

    // Initialize cursor position `(108, 68)`
    a.mov_al_imm(108);
    a.mov_mem_al(smoke_addrs::CURSOR_X as u16);
    a.mov_al_imm(68);
    a.mov_mem_al(smoke_addrs::CURSOR_Y as u16);

    // Configure Bandai 2001/2003 cartridge banks:
    // ROM_BANK0 ($C2/$D2) = 0, ROM_BANK1 ($C3) = 1, SRAM_BANK ($C1) = 0.
    a.out8(0xC1, 0x00);
    a.out8(0xC2, 0x00);
    a.out8(0xC3, 0x01);

    // Copy 4-byte Bank 0 verification signature from `$2000:2000` -> IRAM `BANK0_MAGIC`
    a.push_ds();
    a.mov_ax_imm(0x2000);
    a.mov_ds_ax();
    a.mov_si_imm(0x2000);
    a.mov_di_imm(smoke_addrs::BANK0_MAGIC as u16);
    a.mov_cx_imm(2);
    a.rep_movsw();
    // Copy 64-byte Wavetable data from `$2000:2400` -> IRAM `$0400`
    a.mov_si_imm(0x2400);
    a.mov_di_imm(smoke_addrs::WAVE_RAM as u16);
    a.mov_cx_imm(32);
    a.rep_movsw();
    a.pop_ds();

    // Probe Internal EEPROM word $30 (owner name) -> IRAM `IEEPROM_WORD`
    // Real Microwire READ requires start bit + opcode `10`:
    // - Mono (6-bit addr): `0x0180 | 0x30 = 0x01B0`
    // - Color (10-bit addr): `0x1800 | 0x30 = 0x1830`
    a.in_al_imm(0xA0);
    a.test_al_imm(0x02);
    let jz_eep_mono = a.jz_placeholder();
    a.out16(0xBC, 0x1830);
    let jmp_eep_go = a.jmp16_placeholder();
    a.patch_rel8(jz_eep_mono);
    a.out16(0xBC, 0x01B0);
    a.patch_rel16(jmp_eep_go);
    a.out8(0xBE, 0x10);
    a.in_ax_imm(0xBA);
    a.mov_mem_ax(smoke_addrs::IEEPROM_WORD as u16);

    // Probe Seiko S-3511A RTC (`$CA = 0x15` read 7 datetime bytes -> IRAM `RTC_BYTES`)
    a.out8(0xCA, 0x15);
    a.mov_di_imm(smoke_addrs::RTC_BYTES as u16);
    a.mov_cx_imm(7);
    let rtc_loop = a.pc();
    a.in_al_imm(0xCB);
    a.stosb();
    a.loop_to(rtc_loop);

    // Write deterministic signature `0x5753` ("SW") to Cart SRAM `$1000:0000`
    a.push_es();
    a.mov_ax_imm(0x1000);
    a.mov_es_ax();
    a.mov_di_imm(0x0000);
    a.mov_ax_imm(0x5753);
    a.mov_es_di_ax();
    a.pop_es();

    // Detect Color vs Mono silicon (`$A0 bit 1`)
    a.in_al_imm(0xA0);
    a.test_al_imm(0x02);
    let jz_mono = a.jz_placeholder();

    // ---- COLOR / SWANCRYSTAL INITIALIZATION ----
    a.mov_al_imm(1);
    a.mov_mem_al(smoke_addrs::DETECTED_COLOR as u16);
    // Unlock Color + 4bpp Packed + 64 KiB IRAM (`$60 = 0xE0`)
    a.out8(0x60, 0xE0);
    // GDMA #1: Copy 4bpp packed tiles from `$21000` -> IRAM `$4000` (256 bytes)
    a.out16(0x40, 0x1000);
    a.out8(0x42, 0x02);
    a.out16(0x44, 0x4000);
    a.out16(0x46, 256);
    a.out8(0x48, 0x80);
    // GDMA #2: Copy 16×16 RGB444 palettes from `$22200` -> IRAM `$FE00` (512 bytes)
    a.out16(0x40, 0x2200);
    a.out8(0x42, 0x02);
    a.out16(0x44, 0xFE00);
    a.out16(0x46, 512);
    a.out8(0x48, 0x80);
    // Configure Color Hyper Voice Stereo SDMA (`$6A = 0x88` enabled signed 8-bit, `$6B = 0x00` stereo)
    a.out8(0x6A, 0x88);
    a.out8(0x6B, 0x00);
    a.out16(0x4A, 0x0000);
    a.out8(0x4C, 0x02);
    a.out16(0x4E, 1024);
    a.out8(0x50, 0x00);
    a.out8(0x52, 0x9A); // Enable + Hyper Voice + Auto-Repeat + 12 kHz
    let jmp_after_model = a.jmp16_placeholder();

    // ---- MONO INITIALIZATION ----
    a.patch_rel8(jz_mono);
    a.mov_al_imm(0);
    a.mov_mem_al(smoke_addrs::DETECTED_COLOR as u16);
    // Configure 8-shade LUT `$1C..$1F` & Mono palettes `$20..$3F`
    a.out8(0x1C, 0x20);
    a.out8(0x1D, 0x64);
    a.out8(0x1E, 0xA8);
    a.out8(0x1F, 0xFE);
    a.out8(0x20, 0x20); // Pal 0 (opaque)
    a.out8(0x21, 0x75);
    a.out8(0x28, 0x30); // Pal 4 (transparent color 0 for Screen 2)
    a.out8(0x29, 0x75);
    a.out8(0x38, 0x40); // Pal 12 (transparent sprite palette)
    a.out8(0x39, 0x76);
    // Copy 2bpp planar tiles from `$2000:1800` -> IRAM `$2000` (128 bytes = 64 words)
    a.push_ds();
    a.mov_ax_imm(0x2000);
    a.mov_ds_ax();
    a.mov_si_imm(0x1800);
    a.mov_di_imm(0x2000);
    a.mov_cx_imm(64);
    a.rep_movsw();
    a.pop_ds();

    a.patch_rel16(jmp_after_model);

    // ---- Populate Screen 1 Tilemap ($1000, 32×32 = 1024 entries) ----
    // Fill with alternating Tile 1 / Tile 2 using palette 0 (or 1)
    a.mov_di_imm(smoke_addrs::SCR1_MAP as u16);
    a.mov_cx_imm(1024);
    let scr1_loop = a.pc();
    a.mov_ax_cx();
    a.and_al_imm(0x01);
    a.add_al_imm(0x01); // tile 1 or 2, palette 0
    a.mov_ah_imm(0x00);
    a.stosw();
    a.loop_to(scr1_loop);

    // ---- Populate Screen 2 Tilemap ($1800, 32×32 = 1024 entries) ----
    // Fill with Tile 3 using palette 4 (`4 << 9 = 0x0800`, transparent color 0 in BOTH Mono & Color!)
    a.mov_di_imm(smoke_addrs::SCR2_MAP as u16);
    a.mov_ax_imm(0x0803);
    a.mov_cx_imm(1024);
    a.rep_stosw();

    // ---- Initialize 16 Hardware Sprites ($0800..$083F) ----
    // Sprite 0: Player cursor (tile 4, sprite pal 4 -> palette 12 `0x0800`, inside SprWin `0x1000`, above Screen 2 `0x2000`)
    a.mov_di_imm(smoke_addrs::SPR_TABLE as u16);
    a.mov_ax_imm(0x3804);
    a.stosw();
    a.mov_ax_imm((108 << 8) | 68); // X=108, Y=68
    a.stosw();

    // Sprites 1..=11: 11 live button indicators at bottom row (Y=132, X=16 + i*18)
    a.mov_bl_imm(16);
    a.mov_cx_imm(11);
    let hud_spr_loop = a.pc();
    a.mov_ax_imm(0x3806); // tile 6 (inactive box), sprite pal 4 (pal 12), inside SprWin, above Screen 2
    a.stosw();
    a.mov_al_imm(132); // Y = 132
    a.stosb();
    a.mov_al_bl(); // X
    a.stosb();
    a.mov_al_bl();
    a.add_al_imm(18);
    a.mov_bl_al();
    a.loop_to(hud_spr_loop);

    // Sprites 12..=15: 4 animated orbital star sprites (tile 5, sprite pal 5 -> pal 13, inside SprWin)
    a.mov_bl_imm(40);
    a.mov_cx_imm(4);
    let orb_spr_loop = a.pc();
    a.mov_ax_imm(0x3A05); // tile 5, sprite pal 5, inside SprWin, above Screen 2
    a.stosw();
    a.mov_al_bl(); // Y
    a.stosb();
    a.mov_al_bl(); // X
    a.add_al_imm(32);
    a.stosb();
    a.mov_al_bl();
    a.add_al_imm(24);
    a.mov_bl_al();
    a.loop_to(orb_spr_loop);

    // ---- Configure PPU Registers ----
    a.out8(0x01, 0x00); // BACK_COLOR
    a.out8(0x04, 0x04); // SPR_BASE = $0800
    a.out8(0x05, 0x00); // SPR_FIRST = 0
    a.out8(0x06, 16); // SPR_COUNT = 16
    a.out8(0x07, 0x32); // MAP_BASE: Scr1=$1000 (2), Scr2=$1800 (3)
                        // Screen 2 Window: inside box `(24, 20)..(199, 115)`
    a.out8(0x08, 24);
    a.out8(0x09, 20);
    a.out8(0x0A, 199);
    a.out8(0x0B, 115);
    // Sprite Window: inside box `(4, 4)..(219, 141)`
    a.out8(0x0C, 4);
    a.out8(0x0D, 4);
    a.out8(0x0E, 219);
    a.out8(0x0F, 141);
    a.out8(0x03, 72); // LINE_CMP = 72
    a.out8(0x00, 0x2F); // Enable Scr1 + Scr2 + Sprites + SprWin + Scr2Win (inside: bit 5=1, bit 4=0)
    a.out8(0x14, 0x01); // LCD On

    // ---- Configure 4-Ch Wavetable + Sweep + Noise Audio ----
    a.out8(0x8F, 0x10); // WAVE_BASE = $0400
    a.out16(0x80, 1800); // Ch1 freq
    a.out16(0x82, 1600); // Ch2 freq
    a.out16(0x84, 1500); // Ch3 freq (swept)
    a.out16(0x86, 1900); // Ch4 noise rate
    a.out8(0x88, 0xAA); // Ch1 L/R vol
    a.out8(0x89, 0x88); // Ch2 L/R vol
    a.out8(0x8A, 0x66); // Ch3 L/R vol
    a.out8(0x8B, 0x44); // Ch4 L/R vol
    a.out8(0x8C, 0x02); // Ch3 sweep +2
    a.out8(0x8D, 0x04); // Ch3 sweep time
    a.out8(0x8E, 0x18); // Ch4 LFSR noise enable + reset
    a.out8(0x90, 0xCF); // Enable Ch1..Ch4 + Ch3 Sweep + Ch4 Noise
    a.out8(0x91, 0x89); // Headphones + Speaker enable

    // ---- Install IVT Vectors (`INT_BASE = 0x20`) & Enable IRQs ----
    a.out8(0xB0, 0x20);
    // Vec 0x24 (Line Compare): `$0090 = isr_line, $0092 = 0xF000`
    a.mov_ax_imm(isr_line);
    a.mov_mem_ax(0x0090);
    a.mov_ax_imm(0xF000);
    a.mov_mem_ax(0x0092);
    // Vec 0x26 (VBlank): `$0098 = isr_vblank, $009A = 0xF000`
    a.mov_ax_imm(isr_vblank);
    a.mov_mem_ax(0x0098);
    a.mov_ax_imm(0xF000);
    a.mov_mem_ax(0x009A);
    // Vec 0x27 (HBlank Timer): `$009C = isr_hbl, $009E = 0xF000`
    a.mov_ax_imm(isr_hbl);
    a.mov_mem_ax(0x009C);
    a.mov_ax_imm(0xF000);
    a.mov_mem_ax(0x009E);

    // Enable HBlank Timer (repeat every 40 lines) & IRQs (HBL Timer + VBlank + Line Compare)
    a.out16(0xA4, 40);
    a.out8(0xA2, 0x03);
    a.out8(0xB6, 0xFF); // Clear stale IRQ status
    a.out8(0xB2, 0xD0); // Enable bits 7 (HBL), 6 (VBL), 4 (Line)
    a.sti();

    // =========================================================================
    // MAIN FRAME LOOP (driven deterministically by VBlank ISR + HLT)
    // =========================================================================
    let main_loop = a.pc();
    a.mov_ax_mem(smoke_addrs::VBLANK_COUNT as u16);
    a.mov_bx_ax();
    let wait_vbl = a.pc();
    a.hlt();
    a.mov_ax_mem(smoke_addrs::VBLANK_COUNT as u16);
    a.cmp_ax_bx();
    a.jz_to(wait_vbl);

    // 1. Update Screen 1 & Screen 2 scroll from frame counter (`AL` = low byte of VBLANK_COUNT)
    a.mov_dl_al();
    a.out_imm_al(0x10); // SCR1_X = frame
    a.shr_al_imm(1);
    a.out_imm_al(0x12); // SCR2_X = frame >> 1
    a.mov_al_dl();
    a.and_al_imm(0x3F);
    a.out_imm_al(0x13); // SCR2_Y

    // 2. Scan Keypad Matrix (`$B5`): Y1..Y4 (`$10`), X1..X4 (`$20`), START/A/B (`$40`)
    a.out8(0xB5, 0x10);
    a.in_al_imm(0xB5);
    a.and_al_imm(0x0F);
    a.mov_mem_al(smoke_addrs::KEY_Y as u16);

    a.out8(0xB5, 0x20);
    a.in_al_imm(0xB5);
    a.and_al_imm(0x0F);
    a.mov_mem_al(smoke_addrs::KEY_X as u16);

    a.out8(0xB5, 0x40);
    a.in_al_imm(0xB5);
    a.and_al_imm(0x0F);
    a.mov_mem_al(smoke_addrs::KEY_BTN as u16);

    // 3. Move player cursor `(CURSOR_X, CURSOR_Y)` from X1..X4 (`KEY_X`) & Y1..Y4 (`KEY_Y`)
    a.mov_al_mem(smoke_addrs::KEY_X as u16);
    a.test_al_imm(0x01); // X1 (Up)
    let j1 = a.jz_placeholder();
    a.dec_mem8(smoke_addrs::CURSOR_Y as u16);
    a.patch_rel8(j1);
    a.test_al_imm(0x02); // X2 (Right)
    let j2 = a.jz_placeholder();
    a.inc_mem8(smoke_addrs::CURSOR_X as u16);
    a.patch_rel8(j2);
    a.test_al_imm(0x04); // X3 (Down)
    let j3 = a.jz_placeholder();
    a.inc_mem8(smoke_addrs::CURSOR_Y as u16);
    a.patch_rel8(j3);
    a.test_al_imm(0x08); // X4 (Left)
    let j4 = a.jz_placeholder();
    a.dec_mem8(smoke_addrs::CURSOR_X as u16);
    a.patch_rel8(j4);

    a.mov_al_mem(smoke_addrs::KEY_Y as u16);
    a.test_al_imm(0x01); // Y1
    let j5 = a.jz_placeholder();
    a.dec_mem8(smoke_addrs::CURSOR_Y as u16);
    a.patch_rel8(j5);
    a.test_al_imm(0x02); // Y2
    let j6 = a.jz_placeholder();
    a.inc_mem8(smoke_addrs::CURSOR_X as u16);
    a.patch_rel8(j6);
    a.test_al_imm(0x04); // Y3
    let j7 = a.jz_placeholder();
    a.inc_mem8(smoke_addrs::CURSOR_Y as u16);
    a.patch_rel8(j7);
    a.test_al_imm(0x08); // Y4
    let j8 = a.jz_placeholder();
    a.dec_mem8(smoke_addrs::CURSOR_X as u16);
    a.patch_rel8(j8);

    // Update Sprite 0 `(Y, X)` at `$0802, $0803`
    a.mov_al_mem(smoke_addrs::CURSOR_Y as u16);
    a.mov_mem_al((smoke_addrs::SPR_TABLE + 2) as u16);
    a.mov_al_mem(smoke_addrs::CURSOR_X as u16);
    a.mov_mem_al((smoke_addrs::SPR_TABLE + 3) as u16);

    // 4. Update 11 live button indicator sprites (Sprites 1..=11 -> tile 7 if pressed, tile 6 if not)
    // Helper inline: for each of X1..X4 (sprites 1..4), Y1..Y4 (sprites 5..8), A/B/START (sprites 9..11)
    let emit_btn_indicator = |asm: &mut V30Asm, mem_addr: u16, mask: u8, spr_idx: u16| {
        asm.mov_al_mem(mem_addr);
        asm.test_al_imm(mask);
        let jz = asm.jz_placeholder();
        asm.mov_ax_imm(0x3807); // active tile 7, inside SprWin, above Screen 2
        let jmp_end = asm.jmp16_placeholder();
        asm.patch_rel8(jz);
        asm.mov_ax_imm(0x3806); // inactive tile 6, inside SprWin, above Screen 2
        asm.patch_rel16(jmp_end);
        asm.mov_mem_ax((smoke_addrs::SPR_TABLE as u16) + spr_idx * 4);
    };
    emit_btn_indicator(&mut a, smoke_addrs::KEY_X as u16, 0x01, 1); // X1
    emit_btn_indicator(&mut a, smoke_addrs::KEY_X as u16, 0x02, 2); // X2
    emit_btn_indicator(&mut a, smoke_addrs::KEY_X as u16, 0x04, 3); // X3
    emit_btn_indicator(&mut a, smoke_addrs::KEY_X as u16, 0x08, 4); // X4
    emit_btn_indicator(&mut a, smoke_addrs::KEY_Y as u16, 0x01, 5); // Y1
    emit_btn_indicator(&mut a, smoke_addrs::KEY_Y as u16, 0x02, 6); // Y2
    emit_btn_indicator(&mut a, smoke_addrs::KEY_Y as u16, 0x04, 7); // Y3
    emit_btn_indicator(&mut a, smoke_addrs::KEY_Y as u16, 0x08, 8); // Y4
    emit_btn_indicator(&mut a, smoke_addrs::KEY_BTN as u16, 0x04, 9); // A
    emit_btn_indicator(&mut a, smoke_addrs::KEY_BTN as u16, 0x08, 10); // B
    emit_btn_indicator(&mut a, smoke_addrs::KEY_BTN as u16, 0x02, 11); // START

    // 5. Animate orbital sprites 12..=15
    a.mov_di_imm((smoke_addrs::SPR_TABLE + 12 * 4) as u16);
    a.mov_cx_imm(4);
    let anim_orb = a.pc();
    a.mov_al_dl();
    a.shl_al_imm(1);
    a.add_al_imm(24);
    a.add_di_imm(2);
    a.mov_mem_di_al(); // Y
    a.inc_di();
    a.add_al_imm(40);
    a.mov_mem_di_al(); // X
    a.inc_di();
    a.mov_al_dl();
    a.add_al_imm(23);
    a.mov_dl_al();
    a.loop_to(anim_orb);

    // 6. Modulate Ch1 wavetable frequency smoothly from frame counter + KEY_BTN
    a.mov_ax_mem(smoke_addrs::VBLANK_COUNT as u16);
    a.and_al_imm(0x1F);
    a.shl_al_imm(2);
    a.mov_ah_imm(0x06);
    a.add_ax_imm(0x0080); // 1664..1792
    a.out_imm_ax(0x80);

    a.jmp16_to(main_loop);

    // Place Bank 1 code at `$10000` (segment `$F000:0000`)
    assert!(
        a.code.len() < 0xFF00,
        "smoke ROM code exceeded 64 KiB Bank 1"
    );
    rom[0x10000..0x10000 + a.code.len()].copy_from_slice(&a.code);

    // =========================================================================
    // 16-BYTE WONDERSWAN FOOTER (`$1FFF0..$1FFFF`)
    // =========================================================================
    let f = ROM_LEN - 16;
    // Reset vector at `$FFFF:0000`: `JMP FAR 0xF000:0x0000`
    rom[f..f + 5].copy_from_slice(&[0xEA, 0x00, 0x00, 0x00, 0xF0]);
    rom[f + 5] = 0x00; // Padding
    rom[f + 6] = 0x00; // Publisher ID (clean-room)
    rom[f + 7] = if color_supported { 0x01 } else { 0x00 }; // Color system flag
    rom[f + 8] = 0x01; // Game ID
    rom[f + 9] = 0x00; // Revision
    rom[f + 10] = 0x01; // ROM size code (128 KiB / 1 Mbit)
    rom[f + 11] = save_type; // Save type (`0x02` = 32 KiB SRAM, `0x20` = 2 KiB EEPROM, etc.)
    rom[f + 12] = if vertical_header { 0x01 } else { 0x00 }; // Flags: bit 0 = Vertical TATE
    rom[f + 13] = if has_rtc { 0x01 } else { 0x00 }; // RTC present flag

    // Compute exact 16-bit LE WonderSwan footer checksum (`sum(rom[0..len-2])`)
    let mut csum: u16 = 0;
    for &b in &rom[..ROM_LEN - 2] {
        csum = csum.wrapping_add(u16::from(b));
    }
    rom[ROM_LEN - 2..ROM_LEN].copy_from_slice(&csum.to_le_bytes());

    rom
}
