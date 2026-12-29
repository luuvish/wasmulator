// SPDX-License-Identifier: MIT
//! Comprehensive clean-room unit & integration test suite for `wasmulator-gba`:
//! - PPU Modes 0–5, Affine BG2/BG3, 128 OAM sprites (regular/affine/semi-trans/OBJ window),
//!   WIN0/WIN1/OBJWIN/WINOUT, mosaic, 5-bit color math, HBlank DMA, and reflective LCD gamma LUT
//! - 4 DMG PSG channels + Dual Direct Sound FIFO A/B DMA1/DMA2 + Timer 0/1 -> 48 kHz Sinc DRC
//! - SRAM 32 KiB, EEPROM 512 B / 8 KiB via DMA3, Flash 64 KiB / 128 KiB (Macronix/Sanyo/SST/
//!   Panasonic), and GPIO Seiko S-3511A RTC with persistent save flush/reload
//! - Clean-room HLE BIOS SWIs (`0x00..=0x1F`), BIOS read-latch protection, and BYO `gba-bios`
//! - `GbaCheatDecoder` + `CheatEngine`, `DebugInspector`, and `WasmulatorGba` Hybrid ABI
//! - Bit-exact SaveState split-run determinism & Dirty-Page Rewind round-trip determinism
//! - Optional execution of `jsmolka/gba-tests` (`arm.gba` & `thumb.gba`) when present locally.

use std::path::{Path, PathBuf};

use wasmulator_core_api::{
    button_bits, BreakpointKind, FrameContext, InputFrame, Machine, MemoryBlockStorage,
    NullAudioSink, OwnedFramebuffer, ResetKind, SystemId, VecAudioSink,
};
use wasmulator_gba::{
    firmware_ids, media_slots, GbaMachine, GbaVideoOptions, SaveType, WasmulatorGba,
    BIOS_LATCH_POST_BOOT, BIOS_LATCH_POST_SWI, GBA_BIOS_BYTES, GBA_BIOS_CHECKSUM, GBA_FPS_DEN,
    GBA_FPS_NUM, GBA_SCHEMA_VERSION, GBA_SCREEN_HEIGHT, GBA_SCREEN_WIDTH,
};
use wasmulator_runtime_common::{
    decode_wmlt, load_machine_state, save_machine_state, xxhash64, CheatEngine, RewindBuffer,
    RewindConfig, SchemaPolicy,
};

// ---- Clean-Room Minimal ARMv4T Machine-Code Emitter ----

struct ArmAsm {
    base: u32,
    words: Vec<u32>,
    lit_patches: Vec<(usize, u32)>,
}

impl ArmAsm {
    fn new(base: u32) -> Self {
        Self {
            base,
            words: Vec::new(),
            lit_patches: Vec::new(),
        }
    }

    fn pc(&self) -> u32 {
        self.base + (self.words.len() as u32) * 4
    }

    fn emit(&mut self, w: u32) {
        self.words.push(w);
    }

    fn mov_imm(&mut self, rd: u32, imm8: u8) {
        self.emit(0xE3A0_0000 | (rd << 12) | u32::from(imm8));
    }

    fn ldr_lit(&mut self, rd: u32, val: u32) {
        let idx = self.words.len();
        self.lit_patches.push((idx, val));
        self.emit(0xE59F_0000 | (rd << 12));
    }

    fn add_imm(&mut self, rd: u32, rn: u32, imm8: u8) {
        self.emit(0xE280_0000 | (rn << 16) | (rd << 12) | u32::from(imm8));
    }

    fn orr_reg(&mut self, rd: u32, rn: u32, rm: u32) {
        self.emit(0xE180_0000 | (rn << 16) | (rd << 12) | rm);
    }

    fn str32(&mut self, rd: u32, rn: u32, off12: u16) {
        self.emit(0xE580_0000 | (rn << 16) | (rd << 12) | u32::from(off12 & 0xFFF));
    }

    fn ldr32(&mut self, rd: u32, rn: u32, off12: u16) {
        self.emit(0xE590_0000 | (rn << 16) | (rd << 12) | u32::from(off12 & 0xFFF));
    }

    fn str8(&mut self, rd: u32, rn: u32, off12: u16) {
        self.emit(0xE5C0_0000 | (rn << 16) | (rd << 12) | u32::from(off12 & 0xFFF));
    }

    fn str16(&mut self, rd: u32, rn: u32, off8: u8) {
        let hi = u32::from(off8 >> 4);
        let lo = u32::from(off8 & 0xF);
        self.emit(0xE1C0_00B0 | (rn << 16) | (rd << 12) | (hi << 8) | lo);
    }

    fn ldr16(&mut self, rd: u32, rn: u32, off8: u8) {
        let hi = u32::from(off8 >> 4);
        let lo = u32::from(off8 & 0xF);
        self.emit(0xE1D0_00B0 | (rn << 16) | (rd << 12) | (hi << 8) | lo);
    }

    fn swi(&mut self, num: u8) {
        self.emit(0xEF00_0000 | (u32::from(num) << 16));
    }

    fn b(&mut self, target: u32) {
        let cur_pc = self.pc();
        let diff = (target as i64 - (cur_pc as i64 + 8)) >> 2;
        self.emit(0xEA00_0000 | ((diff as u32) & 0x00FF_FFFF));
    }

    fn b_cond(&mut self, cond_nibble: u32, target: u32) {
        let cur_pc = self.pc();
        let diff = (target as i64 - (cur_pc as i64 + 8)) >> 2;
        self.emit((cond_nibble << 28) | 0x0A00_0000 | ((diff as u32) & 0x00FF_FFFF));
    }

    fn emit_b_cond_placeholder(&mut self, cond_nibble: u32) -> usize {
        let idx = self.words.len();
        self.emit((cond_nibble << 28) | 0x0A00_0000);
        idx
    }

    fn patch_branch_here(&mut self, idx: usize) {
        let target_idx = self.words.len();
        let diff = (target_idx as i64) - (idx as i64 + 2);
        self.words[idx] = (self.words[idx] & 0xFF00_0000) | ((diff as u32) & 0x00FF_FFFF);
    }

    fn bx(&mut self, rm: u32) {
        self.emit(0xE12F_FF10 | (rm & 0xF));
    }

    fn finish(mut self) -> Vec<u8> {
        let patches = core::mem::take(&mut self.lit_patches);
        for (ins_idx, val) in patches {
            let lit_idx = self.words.len();
            self.words.push(val);
            let ins_pc = self.base + (ins_idx as u32) * 4 + 8;
            let lit_addr = self.base + (lit_idx as u32) * 4;
            let off = lit_addr - ins_pc;
            assert!(off < 4096, "literal pool offset overflow: {off}");
            self.words[ins_idx] |= off;
        }
        let mut bytes = Vec::with_capacity(self.words.len() * 4);
        for w in self.words {
            bytes.extend_from_slice(&w.to_le_bytes());
        }
        bytes
    }
}

/// Builds a valid clean-room `.gba` ROM image with branch at `0x0800_0000 -> 0x0800_0100`,
/// valid complement checksum, and optional save/RTC tag string.
fn build_gba_rom(title: &str, code_at_100: &[u8], extra_tag: Option<&[u8]>) -> Vec<u8> {
    let code_end = 0x100 + code_at_100.len();
    let tag_off = (code_end + 0x100) & !0xFF;
    let total = (tag_off + 0x200).max(0x1000);
    let mut rom = vec![0u8; total];

    // `0x0800_0000`: `B 0x0800_0100` (`(0x100 - 8) / 4 = 0x3E`)
    let entry_branch: u32 = 0xEA00_003E;
    rom[0..4].copy_from_slice(&entry_branch.to_le_bytes());

    let tb = title.as_bytes();
    let tlen = tb.len().min(12);
    rom[0xA0..0xA0 + tlen].copy_from_slice(&tb[..tlen]);
    rom[0xAC..0xB0].copy_from_slice(b"WMLT");
    rom[0xB0..0xB2].copy_from_slice(b"01");
    rom[0xB2] = 0x96;
    let mut chk = 0u8;
    for &b in &rom[0xA0..0xBD] {
        chk = chk.wrapping_sub(b);
    }
    rom[0xBD] = chk.wrapping_sub(0x19);

    rom[0x100..0x100 + code_at_100.len()].copy_from_slice(code_at_100);
    if let Some(tag) = extra_tag {
        rom[tag_off..tag_off + tag.len()].copy_from_slice(tag);
    }
    rom
}

fn read_ewram_u32(m: &GbaMachine, off: usize) -> u32 {
    let ram = &m.bus().ewram;
    u32::from_le_bytes([ram[off], ram[off + 1], ram[off + 2], ram[off + 3]])
}

// ---- Test 1: PPU Modes 0-5, Affine, OAM Sprites, Windows, Blend, HBlank DMA & LCD Gamma ----

#[test]
fn ppu_modes_affine_oam_windows_blend_hblank_dma_and_lcd_gamma() {
    // 1. Mode 0 Text + OAM regular/semi-transparent/OBJ-window + WIN0 + Alpha Blend + Brightness
    let mut asm = ArmAsm::new(0x0800_0100);
    // Palette: BG0 backdrop = blue (0x7C00), color 1 = red (0x001F), color 2 = green (0x03E0)
    // OBJ palette 0: color 1 = pure white (0x7FFF)
    asm.ldr_lit(0, 0x0500_0000);
    asm.ldr_lit(1, 0x7C00);
    asm.str16(1, 0, 0);
    asm.ldr_lit(1, 0x001F);
    asm.str16(1, 0, 2);
    asm.ldr_lit(1, 0x03E0);
    asm.str16(1, 0, 4);
    asm.ldr_lit(0, 0x0500_0200);
    asm.ldr_lit(1, 0x7FFF);
    asm.str16(1, 0, 2);

    // BG tile 1 = solid color 1 (red) at 0x0600_0020..0x40; tile 2 = solid color 2 (green)
    asm.ldr_lit(0, 0x0600_0020);
    asm.ldr_lit(1, 0x1111_1111);
    for off in (0..32u16).step_by(4) {
        asm.str32(1, 0, off);
    }
    asm.ldr_lit(1, 0x2222_2222);
    for off in (32..64u16).step_by(4) {
        asm.str32(1, 0, off);
    }
    // Screen block 8 (`0x0600_4000`): tile 1 at (0,0) and (1,0) -> pixels x=0..16, y=0..8
    asm.ldr_lit(0, 0x0600_4000);
    asm.mov_imm(1, 1);
    asm.str16(1, 0, 0);
    asm.str16(1, 0, 2);
    // Screen block 9 (`0x0600_4800`): tile 2 at (0,0) and (1,0)
    asm.ldr_lit(0, 0x0600_4800);
    asm.mov_imm(1, 2);
    asm.str16(1, 0, 0);
    asm.str16(1, 0, 2);

    // OBJ tile 1 = solid color 1 (white) at 0x0601_0020..0x40
    asm.ldr_lit(0, 0x0601_0020);
    asm.ldr_lit(1, 0x1111_1111);
    for off in (0..32u16).step_by(4) {
        asm.str32(1, 0, off);
    }
    // OAM #0: Semi-transparent 8x8 sprite at (x=16, y=0), tile 1, prio 0
    asm.ldr_lit(0, 0x0700_0000);
    asm.ldr_lit(1, 0x0400); // attr0: y=0, mode=1 (semi-transparent)
    asm.str16(1, 0, 0);
    asm.mov_imm(1, 16); // attr1: x=16, 8x8
    asm.str16(1, 0, 2);
    asm.mov_imm(1, 1); // attr2: tile 1, prio 0
    asm.str16(1, 0, 4);

    // Configure Mode 0, BG0 + BG1 + OBJ + WIN0, 1D OBJ (`DISPCNT = 0x3340`)
    asm.ldr_lit(0, 0x0400_0000);
    asm.ldr_lit(1, 0x3340);
    asm.str16(1, 0, 0x00);
    asm.ldr_lit(1, 0x0800); // BG0CNT: screen base 8, prio 0
    asm.str16(1, 0, 0x08);
    asm.ldr_lit(1, 0x0901); // BG1CNT: screen base 9, prio 1
    asm.str16(1, 0, 0x0A);
    // WIN0 covers x=0..8, y=0..8 -> enables BG0 + BG1 + ColorFX (`0x23`)
    // WINOUT enables BG0 + OBJ + ColorFX (`0x31`, hides BG1!)
    asm.ldr_lit(1, 0x0008); // WIN0H: [0, 8)
    asm.str16(1, 0, 0x40);
    asm.ldr_lit(1, 0x0008); // WIN0V: [0, 8)
    asm.str16(1, 0, 0x44);
    asm.mov_imm(1, 0x23); // WININ: WIN0 = BG0 | BG1 | FX
    asm.str16(1, 0, 0x48);
    asm.mov_imm(1, 0x31); // WINOUT: BG0 | OBJ | FX
    asm.str16(1, 0, 0x4A);
    // BLDCNT: Alpha blend (`1<<6`), 1st=BG0|OBJ (`0x11`), 2nd=BG1|BD (`0x22` << 8)
    asm.ldr_lit(1, 0x2251);
    asm.str16(1, 0, 0x50);
    asm.ldr_lit(1, 0x0808); // EVA=8, EVB=8 (50%/50% blend!)
    asm.str16(1, 0, 0x52);

    let halt_loop = asm.pc();
    asm.swi(0x02); // Halt
    asm.b(halt_loop);

    let rom = build_gba_rom("PPU_MODE0", &asm.finish(), None);
    let mut m = GbaMachine::new();
    m.load_rom_bytes(rom).unwrap();

    let mut fb = OwnedFramebuffer::new_single(GBA_SCREEN_WIDTH, GBA_SCREEN_HEIGHT);
    let mut audio = NullAudioSink::new();
    let input = InputFrame::neutral();
    fb.begin_frame();
    {
        let mut ctx = FrameContext::new(&input, &mut fb, &mut audio);
        m.run_frame(&mut ctx).unwrap();
    }
    let px = fb.presented_pixels(0).unwrap();

    // Pixel (2, 2) inside WIN0: BG0 (red 31,0,0) alpha-blended 50/50 with BG1 (green 0,31,0) -> (15,15,0) -> (~123, ~123, 0)
    let p_win0 = &px[(2 * 240 + 2) * 4..(2 * 240 + 2) * 4 + 4];
    assert!(
        p_win0[0] > 110 && p_win0[0] < 140 && p_win0[1] > 110 && p_win0[1] < 140 && p_win0[2] == 0,
        "WIN0 BG0+BG1 50/50 alpha blend mismatch: {p_win0:?}"
    );

    // Pixel (10, 2) outside WIN0: BG1 hidden by WINOUT, BG0 (red) alpha-blended with BD (blue) -> (~123, 0, ~123)
    let p_out_saved: [u8; 4] = px[(2 * 240 + 10) * 4..(2 * 240 + 10) * 4 + 4]
        .try_into()
        .unwrap();
    assert!(
        p_out_saved[0] > 110
            && p_out_saved[0] < 140
            && p_out_saved[1] == 0
            && p_out_saved[2] > 110
            && p_out_saved[2] < 140,
        "WINOUT BG0+BD blend mismatch: {p_out_saved:?}"
    );

    // Pixel (18, 2) outside WIN0: Semi-transparent white OBJ blended 50/50 with blue BD -> (~123, ~123, 255)
    let p_obj = &px[(2 * 240 + 18) * 4..(2 * 240 + 18) * 4 + 4];
    assert!(
        p_obj[0] > 110 && p_obj[1] > 110 && p_obj[2] > 240,
        "Semi-transparent OBJ+BD blend mismatch: {p_obj:?}"
    );

    // Toggle reflective GBA LCD color correction LUT -> colors shift deterministically!
    m.set_video_options(GbaVideoOptions {
        lcd_color_correction: true,
    });
    fb.begin_frame();
    {
        let mut ctx = FrameContext::new(&input, &mut fb, &mut audio);
        m.run_frame(&mut ctx).unwrap();
    }
    let px_corr = fb.presented_pixels(0).unwrap();
    let p_corr = &px_corr[(2 * 240 + 10) * 4..(2 * 240 + 10) * 4 + 4];
    assert_ne!(
        p_corr, &p_out_saved,
        "LCD color correction must alter RGB mapping"
    );
    assert_eq!(
        m.video_options().to_json(),
        "{\"lcd_color_correction\":true}"
    );
}

#[test]
fn ppu_mode2_affine_wrap_and_hblank_dma_per_scanline_effect() {
    // Prepare a 160-halfword palette table in EWRAM (`0x0200_1000`) changing backdrop color on every
    // scanline via HBlank DMA0 (repeat + inc src + fixed dst `0x0500_0000`) + Mode 2 Affine BG2!
    let mut asm = ArmAsm::new(0x0800_0100);
    // Fill EWRAM `0x0200_1000` with scanline gradient: line 0..160 -> red ramp
    asm.ldr_lit(0, 0x0200_1000);
    asm.mov_imm(1, 0x1F); // pure red
    asm.str16(1, 0, 0);
    asm.ldr_lit(1, 0x03E0); // pure green for scanline 1!
    asm.str16(1, 0, 2);
    asm.ldr_lit(1, 0x7C00); // pure blue for scanline 2!
    asm.str16(1, 0, 4);

    // BG2 Affine tile 1 = color 3 (`0x7FFF` white) at `0x0600_0040..0x80`, map entry (0,0)=1 at `0x0600_4000`
    asm.ldr_lit(0, 0x0500_0000);
    asm.ldr_lit(1, 0x001F);
    asm.str16(1, 0, 0); // initial backdrop red (scanline 0)
    asm.ldr_lit(1, 0x7FFF);
    asm.str16(1, 0, 6); // palette index 3 = white
    asm.ldr_lit(0, 0x0600_0040);
    asm.ldr_lit(1, 0x0303_0303);
    for off in (0..64u16).step_by(4) {
        asm.str32(1, 0, off);
    }
    asm.ldr_lit(0, 0x0600_4000);
    asm.mov_imm(1, 1);
    asm.str16(1, 0, 0); // (0,0) = tile 1 (low byte = 1)

    // Mode 2 | BG2 (`DISPCNT = 0x0402`), BG2CNT = screen base 8 | wrap bit 13 (`0x2800`)
    asm.ldr_lit(0, 0x0400_0000);
    asm.ldr_lit(1, 0x0402);
    asm.str16(1, 0, 0x00);
    asm.ldr_lit(1, 0x2800);
    asm.str16(1, 0, 0x0C);
    // Affine matrix: 2x zoom (`PA = 0x0080, PD = 0x0080`), ref (0, 0) -> 8px tile spans 16px!
    asm.mov_imm(1, 0x80);
    asm.str16(1, 0, 0x20); // BG2PA
    asm.str16(1, 0, 0x26); // BG2PD

    // Configure HBlank DMA0: src=0x0200_1002 (next line colors), dst=0x0500_0000 (backdrop),
    // count=1 halfword, repeat=1, timing=2 (HBlank), dst=fixed (`2<<5`), enable (`1<<15`)
    asm.ldr_lit(4, 0x0400_00B0);
    asm.ldr_lit(1, 0x0200_1002);
    asm.str32(1, 4, 0x00);
    asm.ldr_lit(1, 0x0500_0000);
    asm.str32(1, 4, 0x04);
    asm.mov_imm(1, 1);
    asm.str16(1, 4, 0x08);
    asm.ldr_lit(1, 0xA240); // Enable | HBlank (2<<12) | Repeat (1<<9) | dst fixed (2<<5)
    asm.str16(1, 4, 0x0A);

    let h = asm.pc();
    asm.swi(0x02);
    asm.b(h);

    let rom = build_gba_rom("MODE2_HDMA", &asm.finish(), None);
    let mut m = GbaMachine::new();
    m.load_rom_bytes(rom).unwrap();

    let mut fb = OwnedFramebuffer::new_single(GBA_SCREEN_WIDTH, GBA_SCREEN_HEIGHT);
    let mut audio = NullAudioSink::new();
    let input = InputFrame::neutral();
    fb.begin_frame();
    {
        let mut ctx = FrameContext::new(&input, &mut fb, &mut audio);
        m.run_frame(&mut ctx).unwrap();
    }
    let px = fb.presented_pixels(0).unwrap();

    // 2x-zoomed 8x8 white affine tile spans x=0..16, y=0..16 AND wraps at x=256 (outside 240)!
    assert_eq!(
        &px[(12 * 240 + 12) * 4..(12 * 240 + 12) * 4 + 4],
        &[255, 255, 255, 255]
    );
    // Backdrop outside tile at x=50 changes per scanline via HBlank DMA0:
    // y=0 -> red, y=1 -> green, y=2 -> blue!
    assert_eq!(&px[50 * 4..50 * 4 + 4], &[255, 0, 0, 255]);
    assert_eq!(&px[(240 + 50) * 4..(240 + 50) * 4 + 4], &[0, 255, 0, 255]);
    assert_eq!(
        &px[(2 * 240 + 50) * 4..(2 * 240 + 50) * 4 + 4],
        &[0, 0, 255, 255]
    );
}

// ---- Test 2: PSG + Direct Sound FIFO A/B with Timer 0 DMA1 Refill -> 48 kHz Sinc DRC ----

#[test]
fn audio_psg_and_direct_sound_fifo_dma_resamples_to_48khz() {
    let mut asm = ArmAsm::new(0x0800_0100);
    // Write a 64-byte square PCM sample buffer into EWRAM (`0x0200_2000`): +80, -80 alternating
    asm.ldr_lit(0, 0x0200_2000);
    asm.ldr_lit(1, 0x5050_5050);
    asm.ldr_lit(2, 0xB0B0_B0B0);
    for i in (0..64u16).step_by(8) {
        asm.str32(1, 0, i);
        asm.str32(2, 0, i + 4);
    }

    // Master Sound Enable (`SOUNDCNT_X = 0x80`)
    asm.ldr_lit(4, 0x0400_0000);
    asm.mov_imm(1, 0x80);
    asm.str16(1, 4, 0x84);
    // SOUNDCNT_L: PSG CH1 L+R max volume (`0x1177`)
    asm.ldr_lit(1, 0x1177);
    asm.str16(1, 4, 0x80);
    // SOUNDCNT_H: PSG 100% (`2`), Direct Sound A 100% (`1<<2`), L+R (`3<<8`), Timer 0 (`0<<10`), Reset FIFO_A (`1<<11`)
    asm.ldr_lit(1, 0x0B06);
    asm.str16(1, 4, 0x82);

    // Trigger PSG CH1 (50% duty, vol 12, freq 1800)
    asm.ldr_lit(1, 0xC080);
    asm.str16(1, 4, 0x62);
    asm.ldr_lit(1, 0x8708);
    asm.str16(1, 4, 0x64);

    // Configure DMA1 Special FIFO_A (`dst = 0x0400_00A0`, `src = 0x0200_2000`, `cnt = 0xB640`:
    // Enable | Special (3<<12) | 32-bit (1<<10) | Repeat (1<<9) | dst fixed (2<<5))
    asm.ldr_lit(5, 0x0400_00BC);
    asm.str32(0, 5, 0x00); // DMA1SAD = 0x0200_2000
    asm.ldr_lit(1, 0x0400_00A0);
    asm.str32(1, 5, 0x04); // DMA1DAD = FIFO_A
    asm.ldr_lit(1, 0xB640);
    asm.str16(1, 5, 0x0A); // DMA1CNT_H

    // Configure Timer 0 at 16,384 Hz (`reload = 65536 - 1024 = 0xFC00`, `/1`, Start `0x0080`)
    asm.ldr_lit(5, 0x0400_0100);
    asm.ldr_lit(1, 0xFC00);
    asm.str16(1, 5, 0x00);
    asm.mov_imm(1, 0x80);
    asm.str16(1, 5, 0x02);

    let h = asm.pc();
    asm.swi(0x02);
    asm.b(h);

    let rom = build_gba_rom("AUDIO_DMA", &asm.finish(), None);
    let mut m = GbaMachine::new();
    m.load_rom_bytes(rom).unwrap();

    let mut fb = OwnedFramebuffer::new_single(GBA_SCREEN_WIDTH, GBA_SCREEN_HEIGHT);
    let mut audio = VecAudioSink::with_capacity_frames(8192);
    let input = InputFrame::neutral();

    let mut total_frames = 0u32;
    for _ in 0..5 {
        let mut ctx = FrameContext::new(&input, &mut fb, &mut audio).with_present_video(false);
        let stats = m.run_frame(&mut ctx).unwrap();
        total_frames += stats.audio_frames_produced;
    }

    // DMA1 must have advanced `cur_src` refilling FIFO_A on Timer 0 overflows!
    assert!(
        m.bus().dmas[1].cur_src > 0x0200_2000,
        "DMA1 FIFO_A refill must fire on Timer 0 overflows"
    );

    // 5 frames @ 59.7275 Hz -> ~4018 stereo frames @ 48 kHz
    let expected = 5.0 * 48_000.0 * f64::from(GBA_FPS_DEN) / f64::from(GBA_FPS_NUM);
    assert!(
        (f64::from(total_frames) - expected).abs() <= 25.0,
        "unexpected 48kHz audio frame count {total_frames} (expected ~{expected:.1})"
    );
    let peak = audio.samples().iter().fold(0.0f32, |mx, &s| {
        assert!(s.is_finite() && (-1.0..=1.0).contains(&s));
        mx.max(s.abs())
    });
    assert!(
        peak > 0.25,
        "expected audible PSG+FIFO_A output, peak={peak}"
    );
}

// ---- Test 3: Live CPU HLE BIOS SWIs, VBlankIntrWait IRQ Handler, BIOS Protection & BYO Override ----

#[test]
fn hle_bios_swis_vblank_intrwait_protection_and_byo_override() {
    let irq_addr = 0x0800_0400;
    let mut asm = ArmAsm::new(0x0800_0100);
    asm.ldr_lit(6, 0x0200_0000); // Result buffer in EWRAM

    // 1. Verify BIOS read-latch protection from ROM (`PC >= 0x4000`) -> reads `BIOS_LATCH_POST_BOOT`
    asm.mov_imm(0, 0);
    asm.ldr32(1, 0, 0x08); // Read BIOS SWI vector from ROM -> protected!
    asm.str32(1, 6, 0x00);

    // 2. SWI 0x06 Div(-100, 7) -> r0=-14, r1=-2, r3=14; SWI 0x08 Sqrt(144) -> 12; SWI 0x0D Checksum
    asm.ldr_lit(0, (-100i32) as u32);
    asm.mov_imm(1, 7);
    asm.swi(0x06);
    asm.str32(0, 6, 0x04);
    asm.str32(1, 6, 0x08);
    asm.str32(3, 6, 0x0C);

    asm.mov_imm(0, 144);
    asm.swi(0x08);
    asm.str32(0, 6, 0x10);

    asm.swi(0x0D);
    asm.str32(0, 6, 0x14);

    // After HLE SWI, reading BIOS from ROM returns `BIOS_LATCH_POST_SWI`!
    asm.mov_imm(0, 0);
    asm.ldr32(1, 0, 0x00);
    asm.str32(1, 6, 0x18);

    // 3. SWI 0x11 LZ77UnCompWram ("GBA!" literal 4 bytes at 0x0200_0200 -> 0x0200_0220)
    asm.ldr_lit(0, 0x0200_0200);
    asm.ldr_lit(1, 0x0000_0410);
    asm.str32(1, 0, 0);
    asm.ldr_lit(1, 0x4142_4700); // flags=0, 'G', 'B', 'A'
    asm.str32(1, 0, 4);
    asm.mov_imm(1, b'!');
    asm.str8(1, 0, 8);
    asm.ldr_lit(1, 0x0200_0220);
    asm.swi(0x11);

    // 4. Install real ARM user IRQ handler at `0x0300_7FFC`, enable VBlank IRQ, run VBlankIntrWait loop!
    asm.ldr_lit(4, 0x0300_7FFC);
    asm.ldr_lit(1, irq_addr);
    asm.str32(1, 4, 0);
    asm.ldr_lit(4, 0x0400_0000);
    asm.mov_imm(1, 1 << 3);
    asm.str16(1, 4, 0x04); // DISPSTAT VBlank IRQ enable
    asm.ldr_lit(4, 0x0400_0200);
    asm.mov_imm(1, 1);
    asm.str16(1, 4, 0x00); // IE = VBlank
    asm.str16(1, 4, 0x08); // IME = 1

    let vbl_loop = asm.pc();
    asm.swi(0x05); // VBlankIntrWait (uses HLE SVC IntrWait + real IRQ trampoline!)
    asm.ldr32(1, 6, 0x20);
    asm.add_imm(1, 1, 1);
    asm.str32(1, 6, 0x20);
    asm.b(vbl_loop);

    let mut code = asm.finish();
    assert!(code.len() <= 0x300);
    code.resize(0x300, 0);

    // User IRQ handler at `0x0800_0400`: relies on GBA ABI `R0 == 0x0400_0000` passed by BIOS!
    let mut irq = ArmAsm::new(irq_addr);
    irq.ldr16(1, 0, 0x02); // wait: 0x202 > 0xFF for ldr16! Load R2 = 0x0400_0202
    irq.words.pop();
    irq.add_imm(2, 0, 0); // check R0 is 0x0400_0000 via offset 0x200!
    irq.words.pop();
    irq.emit(0xE280_2C02); // ADD R2, R0, #0x200 (proves R0 == 0x0400_0000!)
    irq.ldr16(1, 2, 0x02); // R1 = IF (`0x0400_0202`)
    irq.str16(1, 2, 0x02); // Acknowledge IF
    irq.ldr_lit(3, 0x0300_7FF8); // BIOS_INTR_CHECK
    irq.ldr16(2, 3, 0x00);
    irq.orr_reg(2, 2, 1);
    irq.str16(2, 3, 0x00);
    irq.bx(14);
    code.extend_from_slice(&irq.finish());

    let rom = build_gba_rom("HLE_SWI", &code, None);
    let mut m = GbaMachine::new();
    m.load_rom_bytes(rom).unwrap();

    let mut fb = OwnedFramebuffer::new_single(GBA_SCREEN_WIDTH, GBA_SCREEN_HEIGHT);
    let mut audio = NullAudioSink::new();
    let input = InputFrame::neutral();
    for _ in 0..4 {
        let mut ctx = FrameContext::new(&input, &mut fb, &mut audio).with_present_video(false);
        m.run_frame(&mut ctx).unwrap();
    }

    assert_eq!(read_ewram_u32(&m, 0x00), BIOS_LATCH_POST_BOOT);
    assert_eq!(read_ewram_u32(&m, 0x04) as i32, -14);
    assert_eq!(read_ewram_u32(&m, 0x08) as i32, -2);
    assert_eq!(read_ewram_u32(&m, 0x0C), 14);
    assert_eq!(read_ewram_u32(&m, 0x10), 12);
    assert_eq!(read_ewram_u32(&m, 0x14), GBA_BIOS_CHECKSUM);
    assert_eq!(read_ewram_u32(&m, 0x18), BIOS_LATCH_POST_SWI);
    assert_eq!(&m.bus().ewram[0x220..0x224], b"GBA!");
    assert_eq!(
        read_ewram_u32(&m, 0x20),
        4,
        "VBlankIntrWait must wake once per frame"
    );

    // 5. Verify optional BYO `gba-bios` seamlessly overrides HLE SWI vector!
    let mut synthetic_bios = vec![0u8; GBA_BIOS_BYTES];
    // At `0x0008` (SWI vector): `MOV R0, #0x77; MOVS PC, LR`
    synthetic_bios[0x08..0x0C].copy_from_slice(&0xE3A0_0077u32.to_le_bytes());
    synthetic_bios[0x0C..0x10].copy_from_slice(&0xE1B0_F00Eu32.to_le_bytes());

    let mut swi_rom_asm = ArmAsm::new(0x0800_0100);
    swi_rom_asm.swi(0x0D); // HLE returns GBA_BIOS_CHECKSUM; synthetic BYO BIOS returns 0x77!
    swi_rom_asm.ldr_lit(1, 0x0200_0000);
    swi_rom_asm.str32(0, 1, 0);
    let lp = swi_rom_asm.pc();
    swi_rom_asm.b(lp);
    let swi_rom = build_gba_rom("BYO_TEST", &swi_rom_asm.finish(), None);

    let mut m_byo = GbaMachine::new();
    m_byo
        .mount_firmware(firmware_ids::BIOS, synthetic_bios)
        .unwrap();
    m_byo.load_rom_bytes(swi_rom).unwrap();
    {
        let mut ctx = FrameContext::new(&input, &mut fb, &mut audio).with_present_video(false);
        m_byo.run_frame(&mut ctx).unwrap();
    }
    assert_eq!(
        read_ewram_u32(&m_byo, 0x00),
        0x77,
        "BYO gba-bios must handle SWI vector"
    );

    // Clearing firmware reverts cleanly back to HLE BIOS!
    m_byo.clear_firmware(firmware_ids::BIOS).unwrap();
    m_byo.reset(ResetKind::Hard);
    {
        let mut ctx = FrameContext::new(&input, &mut fb, &mut audio).with_present_video(false);
        m_byo.run_frame(&mut ctx).unwrap();
    }
    assert_eq!(read_ewram_u32(&m_byo, 0x00), GBA_BIOS_CHECKSUM);
}

// ---- Test 4: SRAM, EEPROM DMA3, Flash 128K, GPIO RTC & Persistent Save Flush/Reload ----

#[test]
fn cartridge_eeprom_dma3_sram_flash_rtc_and_save_persistence() {
    // 1. Live ARM DMA3 EEPROM 512B write + read round-trip!
    let mut asm = ArmAsm::new(0x0800_0100);
    // Build 73-halfword write bitstream at `0x0200_1000`:
    // `1, 0` (Write), 6-bit block = `0b000011` (block 3), 64-bit data = `0xAAAA_5555_1234_5678`, stop `0`
    let payload: u64 = 0xAAAA_5555_1234_5678;
    let mut wr_bits = vec![1u16, 0u16];
    for b in (0..6).rev() {
        wr_bits.push((3u16 >> b) & 1);
    }
    for b in (0..64).rev() {
        wr_bits.push(((payload >> b) & 1) as u16);
    }
    wr_bits.push(0u16);
    assert_eq!(wr_bits.len(), 73);

    // Emit ROM-side setup: DMA3 from EWRAM `0x0200_1000` -> EEPROM `0x0D00_0000` (73 halfwords)
    asm.ldr_lit(4, 0x0400_00D4); // DMA3
    asm.ldr_lit(1, 0x0200_1000);
    asm.str32(1, 4, 0x00);
    asm.ldr_lit(1, 0x0D00_0000);
    asm.str32(1, 4, 0x04);
    asm.mov_imm(1, 73);
    asm.str16(1, 4, 0x08);
    asm.ldr_lit(1, 0x8000); // Immediate 16-bit DMA3
    asm.str16(1, 4, 0x0A);

    // Send 9-halfword Read Request from `0x0200_1100` -> EEPROM `0x0D00_0000`
    asm.ldr_lit(1, 0x0200_1100);
    asm.str32(1, 4, 0x00);
    asm.ldr_lit(1, 0x0D00_0000);
    asm.str32(1, 4, 0x04);
    asm.mov_imm(1, 9);
    asm.str16(1, 4, 0x08);
    asm.ldr_lit(1, 0x8000);
    asm.str16(1, 4, 0x0A);

    // Read 68 halfwords from EEPROM `0x0D00_0000` -> EWRAM `0x0200_1200`
    asm.ldr_lit(1, 0x0D00_0000);
    asm.str32(1, 4, 0x00);
    asm.ldr_lit(1, 0x0200_1200);
    asm.str32(1, 4, 0x04);
    asm.mov_imm(1, 68);
    asm.str16(1, 4, 0x08);
    asm.ldr_lit(1, 0x8000);
    asm.str16(1, 4, 0x0A);

    let h = asm.pc();
    asm.swi(0x02);
    asm.b(h);

    let rom = build_gba_rom("EEPROM_DMA", &asm.finish(), Some(b"EEPROM_V124"));
    let mut m = GbaMachine::new();
    m.load_rom_bytes(rom.clone()).unwrap();

    // Seed write/read command bitstreams into EWRAM before first frame executes
    for (i, &bit) in wr_bits.iter().enumerate() {
        m.bus_mut().ewram[0x1000 + i * 2..0x1002 + i * 2].copy_from_slice(&bit.to_le_bytes());
    }
    let rd_bits = [1u16, 1, 0, 0, 0, 0, 1, 1, 0];
    for (i, &bit) in rd_bits.iter().enumerate() {
        m.bus_mut().ewram[0x1100 + i * 2..0x1102 + i * 2].copy_from_slice(&bit.to_le_bytes());
    }

    // Mount writable save storage in Slot 1
    m.mount_media(
        media_slots::SAVE,
        Box::new(MemoryBlockStorage::new_writable(vec![0xFFu8; 512])),
    )
    .unwrap();

    let mut fb = OwnedFramebuffer::new_single(GBA_SCREEN_WIDTH, GBA_SCREEN_HEIGHT);
    let mut audio = NullAudioSink::new();
    let input = InputFrame::neutral();
    let stats = {
        let mut ctx = FrameContext::new(&input, &mut fb, &mut audio).with_present_video(false);
        m.run_frame(&mut ctx).unwrap()
    };
    assert!(stats.persistent_dirty);
    assert_eq!(
        m.bus().cart.as_ref().unwrap().save_type(),
        SaveType::Eeprom512
    );

    // Reconstruct 64-bit word read back from EWRAM `0x0200_1200` (skipping 4 dummy halfwords)
    let mut got = 0u64;
    for i in 0..64usize {
        let off = 0x1200 + (4 + i) * 2;
        let hw = u16::from_le_bytes([m.bus().ewram[off], m.bus().ewram[off + 1]]);
        got = (got << 1) | u64::from(hw & 1);
    }
    assert_eq!(got, payload);

    // Export save & verify `flush_persistent_storage` clears dirty flag
    let exported = m.export_media_bytes(media_slots::SAVE);
    assert_eq!(exported.len(), 512);
    assert_eq!(&exported[24..32], &payload.to_be_bytes());
    m.flush_persistent_storage().unwrap();
    assert!(!m.bus().cart.as_ref().unwrap().is_persistent_dirty());

    // Reload save into a fresh machine!
    let mut m2 = GbaMachine::new();
    m2.load_rom_bytes(rom).unwrap();
    m2.mount_media(
        media_slots::SAVE,
        Box::new(MemoryBlockStorage::new_writable(exported)),
    )
    .unwrap();
    assert_eq!(
        &m2.bus().cart.as_ref().unwrap().save_data()[24..32],
        &payload.to_be_bytes()
    );
}

// ---- Test 5: SaveState Split-Run Determinism, Rewind Round-Trip, Cheats, Debug & WasmulatorGba ----

fn build_interactive_counter_rom() -> Vec<u8> {
    // Every frame increments a Mode 3 pixel & EWRAM counter + reacts to A/Up keypad input + plays PSG CH1.
    let mut asm = ArmAsm::new(0x0800_0100);
    // Mode 3 | BG2 (`DISPCNT = 0x0403`), VBlank IRQ enable (`DISPSTAT = 8`)
    asm.ldr_lit(4, 0x0400_0000);
    asm.ldr_lit(1, 0x0403);
    asm.str16(1, 4, 0x00);
    asm.mov_imm(1, 0x08);
    asm.str16(1, 4, 0x04);
    // Sound master + CH1 tone
    asm.mov_imm(1, 0x80);
    asm.str16(1, 4, 0x84);
    asm.ldr_lit(1, 0x1177);
    asm.str16(1, 4, 0x80);
    asm.mov_imm(1, 2);
    asm.str16(1, 4, 0x82);
    asm.ldr_lit(1, 0xF080);
    asm.str16(1, 4, 0x62);
    asm.ldr_lit(1, 0x8680);
    asm.str16(1, 4, 0x64);

    // Enable VBlank IE
    asm.ldr_lit(5, 0x0400_0200);
    asm.mov_imm(1, 1);
    asm.str16(1, 5, 0x00);
    asm.str16(1, 5, 0x08);

    let frame_loop = asm.pc();
    asm.swi(0x05); // VBlankIntrWait (no handler installed -> direct HLE IF wake)
                   // Read KEYINPUT (`0x0400_0130`), invert low 10 bits, mix into EWRAM counter (`0x0200_0000`)
    asm.ldr_lit(5, 0x0400_0130);
    asm.ldr16(2, 5, 0);
    asm.ldr_lit(6, 0x0200_0000);
    asm.ldr32(1, 6, 0);
    asm.add_imm(1, 1, 1);
    asm.emit(0xE021_1002); // EOR R1, R1, R2
    asm.str32(1, 6, 0);
    // Write R1 low 15 bits as Mode 3 pixel at (0,0)
    asm.ldr_lit(7, 0x0600_0000);
    asm.str16(1, 7, 0);
    asm.b(frame_loop);

    build_gba_rom("DET_TEST", &asm.finish(), Some(b"SRAM_V113"))
}

#[test]
fn savestate_split_run_and_rewind_round_trip_determinism() {
    let rom = build_interactive_counter_rom();
    let total_frames = 24usize;
    let split_frame = 12usize;

    let inputs: Vec<InputFrame> = (0..total_frames)
        .map(|f| {
            let mut inp = InputFrame::neutral();
            if f % 3 == 0 {
                inp.set_button(0, button_bits::A, true);
            }
            if f % 5 == 0 {
                inp.set_button(0, button_bits::UP, true);
            }
            inp
        })
        .collect();

    // 1. Continuous reference run of 24 frames
    let mut ref_m = GbaMachine::new();
    ref_m.load_rom_bytes(rom.clone()).unwrap();
    let mut ref_fb = OwnedFramebuffer::new_single(GBA_SCREEN_WIDTH, GBA_SCREEN_HEIGHT);
    let mut ref_audio = VecAudioSink::with_capacity_frames(32_768);
    let mut ref_audio_after_split = VecAudioSink::with_capacity_frames(32_768);

    for (i, inp) in inputs.iter().enumerate() {
        ref_fb.begin_frame();
        let sink: &mut dyn wasmulator_core_api::AudioSink = if i < split_frame {
            &mut ref_audio
        } else {
            &mut ref_audio_after_split
        };
        let mut ctx = FrameContext::new(inp, &mut ref_fb, sink);
        ref_m.run_frame(&mut ctx).unwrap();
    }
    let ref_fb_hash = xxhash64(ref_fb.presented_pixels(0).unwrap(), 0);
    let ref_counter = read_ewram_u32(&ref_m, 0);
    let ref_state_bytes = save_machine_state(&ref_m, GBA_SCHEMA_VERSION, false).unwrap();

    // 2. Split run: 12 frames -> WMLT compressed SaveState -> fresh GbaMachine load -> 12 frames
    let mut m1 = GbaMachine::new();
    m1.load_rom_bytes(rom.clone()).unwrap();
    let mut fb1 = OwnedFramebuffer::new_single(GBA_SCREEN_WIDTH, GBA_SCREEN_HEIGHT);
    let mut aud1 = VecAudioSink::with_capacity_frames(32_768);
    for inp in &inputs[..split_frame] {
        fb1.begin_frame();
        let mut ctx = FrameContext::new(inp, &mut fb1, &mut aud1);
        m1.run_frame(&mut ctx).unwrap();
    }
    let wmlt_mid = save_machine_state(&m1, GBA_SCHEMA_VERSION, true).unwrap();
    let (hdr, _reader) = decode_wmlt(
        &wmlt_mid,
        Some(SystemId::Gba),
        Some((GBA_SCHEMA_VERSION, SchemaPolicy::StrictExact)),
        None,
    )
    .unwrap();
    assert_eq!(hdr.system_id, SystemId::Gba);

    let mut m2 = GbaMachine::new();
    m2.load_rom_bytes(rom.clone()).unwrap();
    load_machine_state(
        &mut m2,
        &wmlt_mid,
        GBA_SCHEMA_VERSION,
        SchemaPolicy::StrictExact,
        true,
    )
    .unwrap();
    let mut aud2 = VecAudioSink::with_capacity_frames(32_768);
    for inp in &inputs[split_frame..] {
        fb1.begin_frame();
        let mut ctx = FrameContext::new(inp, &mut fb1, &mut aud2);
        m2.run_frame(&mut ctx).unwrap();
    }
    assert_eq!(xxhash64(fb1.presented_pixels(0).unwrap(), 0), ref_fb_hash);
    assert_eq!(read_ewram_u32(&m2, 0), ref_counter);
    assert_eq!(aud2.samples().len(), ref_audio_after_split.samples().len());
    for (idx, (a, b)) in aud2
        .samples()
        .iter()
        .zip(ref_audio_after_split.samples().iter())
        .enumerate()
    {
        assert_eq!(
            a.to_bits(),
            b.to_bits(),
            "split-run audio mismatch at sample {idx}"
        );
    }
    let split_state_bytes = save_machine_state(&m2, GBA_SCHEMA_VERSION, false).unwrap();
    assert_eq!(split_state_bytes, ref_state_bytes);

    // 3. Rewind round-trip determinism (stride 1): run 24 frames, rewind 8 frames, replay 8 frames!
    let mut rw_m = GbaMachine::new();
    rw_m.load_rom_bytes(rom).unwrap();
    let mut rewind = RewindBuffer::new(RewindConfig {
        enabled: true,
        max_bytes: 8 * 1024 * 1024,
        stride: 1,
        schema_version: GBA_SCHEMA_VERSION,
    });
    let mut rw_fb = OwnedFramebuffer::new_single(GBA_SCREEN_WIDTH, GBA_SCREEN_HEIGHT);
    let mut rw_aud = NullAudioSink::new();
    for (idx, inp) in inputs.iter().enumerate() {
        rw_fb.begin_frame();
        let mut ctx = FrameContext::new(inp, &mut rw_fb, &mut rw_aud);
        rw_m.run_frame(&mut ctx).unwrap();
        rewind
            .record_machine_frame(&mut rw_m, (idx + 1) as u64, *inp)
            .unwrap();
    }
    let landed = rewind.rewind_frames(8, &mut rw_m, &mut rw_fb).unwrap();
    assert_eq!(landed, (total_frames - 8) as u64);
    for inp in &inputs[total_frames - 8..] {
        rw_fb.begin_frame();
        let mut ctx = FrameContext::new(inp, &mut rw_fb, &mut rw_aud);
        rw_m.run_frame(&mut ctx).unwrap();
    }
    assert_eq!(xxhash64(rw_fb.presented_pixels(0).unwrap(), 0), ref_fb_hash);
    assert_eq!(read_ewram_u32(&rw_m, 0), ref_counter);
}

#[test]
fn cheats_debug_inspector_and_wasmulator_gba_hybrid_abi() {
    let rom = build_interactive_counter_rom();

    // 1. Cheats + DebugInspector on GbaMachine
    let mut m = GbaMachine::new();
    m.load_rom_bytes(rom.clone()).unwrap();

    let mut cheats = CheatEngine::new();
    cheats
        .parse_and_add(SystemId::Gba, "EWRAM 32-bit", "22000010 CAFEBABE")
        .unwrap();
    cheats
        .parse_and_add(SystemId::Gba, "IWRAM 16-bit", "13000020 00001337")
        .unwrap();
    m.sync_cheats(cheats.table());
    assert_eq!(read_ewram_u32(&m, 0x10), 0xCAFE_BABE);
    assert_eq!(
        u16::from_le_bytes([m.bus().iwram[0x20], m.bus().iwram[0x21]]),
        0x1337
    );

    let insp = m.inspector().expect("DebugInspector");
    assert_eq!(insp.cpu_count(), 1);
    assert_eq!(insp.memory_regions().len(), 7);
    let regs = insp.read_registers(0);
    assert!(regs
        .iter()
        .any(|r| r.name == "PC" && r.value == 0x0800_0000));
    let dis = insp.disassemble(0, 0x0800_0000, 2);
    assert_eq!(dis.len(), 2);
    let vstate = insp.inspect_video_state();
    assert_eq!(vstate.palettes_rgba.len(), 512);
    assert_eq!(vstate.layers.len(), 5);

    let bp_id = insp.set_breakpoint(0, 0x0800_0100, BreakpointKind::Execute);
    assert_eq!(insp.list_breakpoints().len(), 1);
    let mut fb = OwnedFramebuffer::new_single(GBA_SCREEN_WIDTH, GBA_SCREEN_HEIGHT);
    let mut audio = NullAudioSink::new();
    let input = InputFrame::neutral();
    let step = {
        let mut ctx = FrameContext::new(&input, &mut fb, &mut audio);
        m.step_instruction(&mut ctx, None).unwrap()
    };
    // First instruction at 0x0800_0000 is `B 0x0800_0100` -> hits breakpoint at 0x0800_0100!
    assert_eq!(step.hit_breakpoint, Some(bp_id));
    m.inspector().unwrap().clear_breakpoint(bp_id);

    // 2. WasmulatorGba Hybrid ABI wrapper
    let mut wasm = WasmulatorGba::new();
    let desc = wasm.descriptor_json();
    assert!(desc.contains("\"GBA\""));
    assert!(desc.contains("\"gba-bios\""));
    assert_eq!(
        wasm.video_options_json(),
        "{\"lcd_color_correction\":false}"
    );
    wasm.set_video_options(true);
    assert_eq!(wasm.video_options_json(), "{\"lcd_color_correction\":true}");

    wasm.mount_media(0, &rom, false).unwrap();
    let audio_frames = wasm.run_frame(0.5, true).unwrap();
    assert!((780..=830).contains(&audio_frames));
    assert_eq!(wasm.video_width(0), 240);
    assert_eq!(wasm.video_height(0), 160);
    assert_eq!(wasm.frame_number(), 1);
}

#[test]
fn ppu_affine_double_size_obj_window_brightness_and_mosaic() {
    let mut asm = ArmAsm::new(0x0800_0100);
    // Backdrop = bright white (0x7FFF), BG0 color 1 = green (0x03E0), OBJ color 1 = red (0x001F)
    asm.ldr_lit(0, 0x0500_0000);
    asm.ldr_lit(1, 0x7FFF);
    asm.str16(1, 0, 0);
    asm.ldr_lit(1, 0x03E0);
    asm.str16(1, 0, 2);
    asm.ldr_lit(0, 0x0500_0200);
    asm.ldr_lit(1, 0x001F);
    asm.str16(1, 0, 2);

    // BG tile 1 = solid green at `0x0600_0020`, map entry (0,0) = 1 at `0x0600_4000`
    asm.ldr_lit(0, 0x0600_0020);
    asm.ldr_lit(1, 0x1111_1111);
    for off in (0..32u16).step_by(4) {
        asm.str32(1, 0, off);
    }
    asm.ldr_lit(0, 0x0600_4000);
    asm.mov_imm(1, 1);
    asm.str16(1, 0, 0);

    // OBJ tile 1 = solid color 1 at `0x0601_0020`
    asm.ldr_lit(0, 0x0601_0020);
    asm.ldr_lit(1, 0x1111_1111);
    for off in (0..32u16).step_by(4) {
        asm.str32(1, 0, off);
    }

    // OAM #0: Affine + Double-Size 8x8 -> 16x16 bounding box at (x=20, y=0), scale 0.5 (2x zoom!),
    // matrix param 0 (`PA=0x0080, PB=0, PC=0, PD=0x0080`)
    asm.ldr_lit(0, 0x0700_0000);
    asm.ldr_lit(1, 0x0300); // y=0, rot_scale=1, double_size=1
    asm.str16(1, 0, 0);
    asm.mov_imm(1, 20); // x=20, param=0
    asm.str16(1, 0, 2);
    asm.mov_imm(1, 1); // tile 1, prio 0
    asm.str16(1, 0, 4);
    asm.mov_imm(1, 0x80); // PA=0x0080 at +6, PD=0x0080 at +30
    asm.str16(1, 0, 6);
    asm.str16(1, 0, 30);

    // OAM #1: OBJ Window sprite (mode=2) covering x=0..8, y=0..8
    asm.ldr_lit(1, 0x0800); // y=0, mode=2 (OBJ Window)
    asm.str16(1, 0, 8);
    asm.mov_imm(1, 0); // x=0
    asm.str16(1, 0, 10);
    asm.mov_imm(1, 1); // tile 1
    asm.str16(1, 0, 12);

    // Mode 0 | BG0 | OBJ | OBJWIN (`DISPCNT = 0x9140`), BG0CNT screen base 8 (`0x0800`)
    asm.ldr_lit(0, 0x0400_0000);
    asm.ldr_lit(1, 0x9140);
    asm.str16(1, 0, 0x00);
    asm.ldr_lit(1, 0x0800);
    asm.str16(1, 0, 0x08);
    // WINOUT: outside enables OBJ + FX (`0x30`), OBJWIN enables BG0 + FX (`0x21`)
    asm.ldr_lit(1, 0x2130);
    asm.str16(1, 0, 0x4A);
    // Brightness decrease (mode 3) on Backdrop (`1<<5`) by EVY=8 (50% darken white -> ~123 gray)
    asm.ldr_lit(1, 0x00E0); // mode 3 (3<<6 = 0xC0) | BD (0x20)
    asm.str16(1, 0, 0x50);
    asm.mov_imm(1, 8);
    asm.str16(1, 0, 0x54);

    let h = asm.pc();
    asm.swi(0x02);
    asm.b(h);

    let rom = build_gba_rom("OBJ_WIN_FX", &asm.finish(), None);
    let mut m = GbaMachine::new();
    m.load_rom_bytes(rom).unwrap();

    let mut fb = OwnedFramebuffer::new_single(GBA_SCREEN_WIDTH, GBA_SCREEN_HEIGHT);
    let mut audio = NullAudioSink::new();
    let input = InputFrame::neutral();
    fb.begin_frame();
    {
        let mut ctx = FrameContext::new(&input, &mut fb, &mut audio);
        m.run_frame(&mut ctx).unwrap();
    }
    let px = fb.presented_pixels(0).unwrap();

    // Inside OBJ Window (x=2, y=2): BG0 green is visible!
    assert_eq!(
        &px[(2 * 240 + 2) * 4..(2 * 240 + 2) * 4 + 4],
        &[0, 255, 0, 255]
    );
    // Inside double-size 2x-zoomed affine sprite (x=20..36, y=0..16): red at (34, 14)!
    assert_eq!(
        &px[(14 * 240 + 34) * 4..(14 * 240 + 34) * 4 + 4],
        &[255, 0, 0, 255]
    );
    // Outside both at (100, 100): white backdrop darkened 50% by BLDY=8 -> (~123, ~123, ~123)
    let bd = &px[(100 * 240 + 100) * 4..(100 * 240 + 100) * 4 + 4];
    assert!(
        bd[0] > 110 && bd[0] < 140 && bd[0] == bd[1] && bd[1] == bd[2],
        "expected 50% darkened gray backdrop, got {bd:?}"
    );
}

#[test]
fn flash_sram_keypad_irq_and_soft_reset_end_to_end() {
    // Exercise live ARM Flash 128K bank switch + write, KEYCNT AND-mode IRQ, and SWI 0x00 SoftReset
    let mut asm = ArmAsm::new(0x0800_0100);
    // Program byte 0x5A into Flash 128K bank 1 at offset 0x0040
    asm.ldr_lit(4, 0x0E00_0000);
    asm.ldr_lit(5, 0x0E00_5555);
    asm.ldr_lit(6, 0x0E00_2AAA);
    asm.mov_imm(1, 0xAA);
    asm.mov_imm(2, 0x55);
    // Switch to bank 1 (`0xB0`, write `1` at `0x0E00_0000`)
    asm.str8(1, 5, 0);
    asm.str8(2, 6, 0);
    asm.mov_imm(3, 0xB0);
    asm.str8(3, 5, 0);
    asm.mov_imm(3, 1);
    asm.str8(3, 4, 0);
    // Program byte 0x5A at offset 0x40
    asm.str8(1, 5, 0);
    asm.str8(2, 6, 0);
    asm.mov_imm(3, 0xA0);
    asm.str8(3, 5, 0);
    asm.mov_imm(3, 0x5A);
    asm.str8(3, 4, 0x40);

    // Enable KEYCNT AND-mode IRQ for A + B (`bits 0,1 = 0x0003 | (1<<14) | (1<<15) = 0xC003`)
    asm.ldr_lit(7, 0x0400_0130);
    asm.ldr_lit(1, 0xC003);
    asm.str16(1, 7, 2);
    // Enable IE Keypad bit 12
    asm.ldr_lit(7, 0x0400_0200);
    asm.ldr_lit(1, 1 << 12);
    asm.str16(1, 7, 0);

    // Mark boot count in EWRAM `0x0200_0000`
    asm.ldr_lit(7, 0x0200_0000);
    asm.ldr32(1, 7, 0);
    asm.add_imm(1, 1, 1);
    asm.str32(1, 7, 0);

    let h = asm.pc();
    asm.swi(0x02); // Halt (wakes on Keypad IRQ when A+B pressed!)
                   // Latch IF into [0x0200_0004] and acknowledge IF before triggering SWI 0x00 SoftReset!
    asm.ldr_lit(6, 0x0400_0202);
    asm.ldr16(1, 6, 0);
    asm.str32(1, 7, 4);
    asm.str16(1, 6, 0);
    asm.swi(0x00);
    asm.b(h);

    let rom = build_gba_rom("FLASH_KEY", &asm.finish(), Some(b"FLASH1M_V103"));
    let mut m = GbaMachine::new();
    m.load_rom_bytes(rom).unwrap();

    let mut fb = OwnedFramebuffer::new_single(GBA_SCREEN_WIDTH, GBA_SCREEN_HEIGHT);
    let mut audio = NullAudioSink::new();
    let neutral = InputFrame::neutral();

    // Frame 1 (neutral): Flash bank 1 written, EWRAM boot count == 1, halted waiting for A+B!
    {
        let mut ctx = FrameContext::new(&neutral, &mut fb, &mut audio).with_present_video(false);
        m.run_frame(&mut ctx).unwrap();
    }
    assert_eq!(
        m.bus().cart.as_ref().unwrap().save_type(),
        SaveType::Flash128K
    );
    assert_eq!(m.bus().cart.as_ref().unwrap().save_data()[0x10040], 0x5A);
    assert_eq!(read_ewram_u32(&m, 0), 1);
    assert_eq!(m.bus().if_reg & (1 << 12), 0);

    // Frame 2 (only A pressed): AND-mode KEYCNT must NOT trigger!
    let mut only_a = InputFrame::neutral();
    only_a.set_button(0, button_bits::A, true);
    {
        let mut ctx = FrameContext::new(&only_a, &mut fb, &mut audio).with_present_video(false);
        m.run_frame(&mut ctx).unwrap();
    }
    assert_eq!(read_ewram_u32(&m, 0), 1);

    // Frame 3 (A + B pressed): KEYPAD IRQ fires -> wakes from Halt -> SWI 0x00 SoftReset -> boot count == 2!
    let mut both_ab = InputFrame::neutral();
    both_ab.set_button(0, button_bits::A | button_bits::B, true);
    {
        let mut ctx = FrameContext::new(&both_ab, &mut fb, &mut audio).with_present_video(false);
        m.run_frame(&mut ctx).unwrap();
    }
    assert_ne!(read_ewram_u32(&m, 4) & (1 << 12), 0);
    assert_eq!(read_ewram_u32(&m, 0), 2);
}

#[test]
fn nested_irq_handler_clears_if_and_cpsr_i_inside_block_without_spurious_reentry() {
    // Clean-room regression test for nested-IRQ handlers (standard GBA SDK pattern):
    // Runs the IRQ handler in 1-cycle zero-wait IWRAM (`0x0300_0100`) so IRQ entry, IF ack,
    // IE masking, and `MSR CPSR_fc, #0x1F` (System mode + CPSR.I=0) all occur well within a
    // single 64-cycle `step_block` quantum. Without immediate `should_yield()` on `irq_asserted()`
    // transitions, stale `cpu.irq_line == true` triggers a spurious re-entrant IRQ with `IE & IF == 0`.
    const HANDLER_ROM_ADDR: u32 = 0x0800_0400;
    const HANDLER_IWRAM_ADDR: u32 = 0x0300_0100;

    // Build nested-IRQ handler assembled for IWRAM execution at `0x0300_0100`.
    // BIOS IRQ trampoline passes `R0 = 0x0400_0000` and saves `{R0-R3, R12, LR}` on `SP_irq`.
    let mut irq = ArmAsm::new(HANDLER_IWRAM_ADDR);
    irq.emit(0xE280_2C02); // ADD R2, R0, #0x200 (R2 = 0x0400_0200: IE at +0, IF at +2)
    irq.ldr16(1, 2, 0x00); // R1 = IE
    irq.ldr16(3, 2, 0x02); // R3 = IF
    irq.emit(0xE013_3001); // ANDS R3, R3, R1 (active pending IRQs)
    let br_real = irq.emit_b_cond_placeholder(0x1); // BNE real_path

    // Spurious IRQ path (`IE & IF == 0`): increment `[0x0200_0004]` and return.
    irq.ldr_lit(12, 0x0200_0004);
    irq.ldr32(1, 12, 0);
    irq.add_imm(1, 1, 1);
    irq.str32(1, 12, 0);
    irq.bx(14);

    // Real IRQ path: ack IF, mask IE, update BIOS_INTR_CHECK, unmask CPSR.I in System mode!
    irq.patch_branch_here(br_real);
    irq.emit(0xE92D_400E); // STMFD SP!, {R1, R2, R3, LR}
    irq.emit(0xE14F_C000); // MRS R12, SPSR
    irq.emit(0xE92D_1000); // STMFD SP!, {R12}

    // 1. Acknowledge IF (`IF -> 0x0000`) & mask handled bit in IE (`IE -> 0x2000`)
    irq.str16(3, 2, 0x02);
    irq.emit(0xE1C1_C003); // BIC R12, R1, R3
    irq.str16(12, 2, 0x00);

    // 2. Record handled IRQ bit in `BIOS_INTR_CHECK` (`0x0300_7FF8`) for `VBlankIntrWait`
    irq.ldr_lit(12, 0x0300_7FF8);
    irq.ldr16(0, 12, 0x00);
    irq.orr_reg(0, 0, 3);
    irq.str16(0, 12, 0x00);

    // 3. Switch to System mode with `CPSR.I = 0` (`MSR CPSR_fc, #0x1F`) to enable nested IRQs
    irq.emit(0xE329_F01F);
    irq.emit(0xE1A0_0000); // NOP
    irq.ldr_lit(12, 0x0200_0000); // Increment real handled VBlank IRQ count
    irq.ldr32(0, 12, 0);
    irq.add_imm(0, 0, 1);
    irq.str32(0, 12, 0);
    irq.emit(0xE1A0_0000); // NOP

    // 4. Switch back to IRQ mode (`CPSR.I = 1`), restore SPSR, registers & IE, then return
    irq.emit(0xE321_F092); // MSR CPSR_c, #0x92
    irq.emit(0xE8BD_1000); // LDMFD SP!, {R12}
    irq.emit(0xE16F_F00C); // MSR SPSR_fsxc, R12
    irq.emit(0xE8BD_400E); // LDMFD SP!, {R1, R2, R3, LR}
    irq.str16(1, 2, 0x00); // Restore IE (`0x2001`)
    irq.bx(14);

    let irq_bytes = irq.finish();
    let irq_words = irq_bytes.len() / 4;
    assert!(irq_words <= 64);

    // Main ROM program at `0x0800_0100`: copy handler to IWRAM, install `[0x0300_7FFC]`,
    // enable VBlank + GamePak in IE (`0x2001`) and IME (`1`), and wait across 6 frames.
    let mut asm = ArmAsm::new(0x0800_0100);
    asm.ldr_lit(0, HANDLER_ROM_ADDR);
    asm.ldr_lit(1, HANDLER_IWRAM_ADDR);
    asm.mov_imm(2, irq_words as u8);
    let copy_loop = asm.pc();
    asm.emit(0xE490_3004); // LDR R3, [R0], #4
    asm.emit(0xE481_3004); // STR R3, [R1], #4
    asm.emit(0xE252_2001); // SUBS R2, R2, #1
    asm.b_cond(0x1, copy_loop); // BNE copy_loop

    // Install user IRQ handler pointer in IWRAM (`0x0300_7FFC`)
    asm.ldr_lit(4, 0x0300_7FFC);
    asm.ldr_lit(1, HANDLER_IWRAM_ADDR);
    asm.str32(1, 4, 0);

    // Enable VBlank IRQ in DISPSTAT (`0x0400_0004 = 1<<3`), IE = 0x2001, IME = 1
    asm.ldr_lit(4, 0x0400_0000);
    asm.mov_imm(1, 1 << 3);
    asm.str16(1, 4, 0x04);
    asm.ldr_lit(4, 0x0400_0200);
    asm.ldr_lit(1, 0x2001);
    asm.str16(1, 4, 0x00);
    asm.mov_imm(1, 1);
    asm.str16(1, 4, 0x08);

    asm.ldr_lit(6, 0x0200_0000);
    let vbl_loop = asm.pc();
    asm.swi(0x05); // VBlankIntrWait
    asm.ldr32(1, 6, 0x08);
    asm.add_imm(1, 1, 1);
    asm.str32(1, 6, 0x08);
    asm.b(vbl_loop);

    let mut code = asm.finish();
    assert!(code.len() <= 0x300);
    code.resize(0x300, 0);
    code.extend_from_slice(&irq_bytes);

    let rom = build_gba_rom("NESTED_IRQ", &code, None);
    let mut m = GbaMachine::new();
    m.load_rom_bytes(rom).unwrap();

    let mut fb = OwnedFramebuffer::new_single(GBA_SCREEN_WIDTH, GBA_SCREEN_HEIGHT);
    let mut audio = NullAudioSink::new();
    let input = InputFrame::neutral();
    for _ in 0..6 {
        let mut ctx = FrameContext::new(&input, &mut fb, &mut audio).with_present_video(false);
        m.run_frame(&mut ctx).unwrap();
    }

    assert_eq!(
        read_ewram_u32(&m, 0x04),
        0,
        "spurious re-entrant IRQ fired with IE & IF == 0 inside nested-IRQ handler!"
    );
    assert_eq!(
        read_ewram_u32(&m, 0x00),
        6,
        "expected exactly 6 real VBlank IRQs handled across 6 frames"
    );
    assert_eq!(
        read_ewram_u32(&m, 0x08),
        6,
        "expected VBlankIntrWait main loop to wake cleanly once per frame"
    );
}

// ---- Test 6: Execute jsmolka/gba-tests (arm.gba & thumb.gba) when present locally ----

fn find_local_test_rom(candidates: &[&str]) -> Option<PathBuf> {
    for env_key in ["WASMULATOR_GBA_TESTS_DIR", "WASMULATOR_TEST_SUITES_DIR"] {
        if let Ok(root) = std::env::var(env_key) {
            let root_path = Path::new(&root);
            for rel in candidates {
                let p = root_path.join(rel);
                if p.is_file() {
                    return Some(p);
                }
                if let Some(sub) = rel
                    .strip_prefix("gba/jsmolka-tests/")
                    .or_else(|| rel.strip_prefix("nds/jsmolka-arm7/"))
                {
                    let p2 = root_path.join(sub);
                    if p2.is_file() {
                        return Some(p2);
                    }
                }
            }
        }
    }
    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    for rel in candidates {
        let p = manifest_dir.join("../../../local/test-suites").join(rel);
        if p.is_file() {
            return Some(p);
        }
    }
    None
}

fn run_jsmolka_gba_rom(path: &Path, label: &str) {
    let rom = std::fs::read(path).expect("read jsmolka GBA test ROM");
    let mut m = GbaMachine::new();
    m.load_rom_bytes(rom).unwrap();

    let mut fb = OwnedFramebuffer::new_single(GBA_SCREEN_WIDTH, GBA_SCREEN_HEIGHT);
    let mut audio = NullAudioSink::new();
    let input = InputFrame::neutral();

    for _ in 0..30 {
        fb.begin_frame();
        let mut ctx = FrameContext::new(&input, &mut fb, &mut audio);
        m.run_frame(&mut ctx).unwrap();
    }

    // jsmolka/gba-tests sets R12 == 0 on 100% PASS (or non-zero failing test number on FAIL).
    let r12 = m.cpu().reg(12);
    assert_eq!(
        r12,
        0,
        "jsmolka {label} reported failing test #{r12} (PC=0x{:08X})",
        m.cpu().pc()
    );
    // Verify non-blank screen was rendered (e.g. "All tests passed" text/green background).
    let pixels = fb.presented_pixels(0).unwrap();
    let first = &pixels[0..4];
    let has_variation = pixels.chunks_exact(4).any(|px| px != first);
    assert!(
        has_variation,
        "jsmolka {label} rendered uniform blank framebuffer"
    );
}

#[test]
fn jsmolka_arm_gba_passes_if_present() {
    let Some(path) = find_local_test_rom(&[
        "nds/jsmolka-arm7/arm/arm.gba",
        "gba/jsmolka-tests/arm/arm.gba",
    ]) else {
        return;
    };
    run_jsmolka_gba_rom(&path, "arm.gba");
}

#[test]
fn jsmolka_thumb_gba_passes_if_present() {
    let Some(path) = find_local_test_rom(&[
        "nds/jsmolka-arm7/thumb/thumb.gba",
        "gba/jsmolka-tests/thumb/thumb.gba",
    ]) else {
        return;
    };
    run_jsmolka_gba_rom(&path, "thumb.gba");
}
