// SPDX-License-Identifier: MIT
//! Comprehensive integration & hardware verification test suite for `wasmulator-sms`:
//! - Mode 4 (192 / 224 / 240 lines, scroll locks, left-column blanking, HINT/VINT, sprites)
//! - Legacy TMS9918A (Modes 0–3, sprites, SG-1000 1 KiB WRAM mirror)
//! - Game Gear (160×144 viewport crop, 12-bit CRAM latch, LCD color correction, `$06` stereo,
//!   `$00` Start button without NMI, Ext ports `$01..$05`)
//! - SMS Pause NMI, 2P joypads (`#105` button bits), Export vs Japan `$3F` TH nationalization
//! - SN76489 PSG + YM2413 FM Sound Unit (`$F0..$F2`, Auto/On/Off) + 48 kHz Sinc DRC audio
//! - All Cartridge Mappers (Sega + SRAM, Codemasters + Ernie Els RAM, Korean `$A000`, Korean MSX,
//!   Janggun bit-reverse, Nemesis, 4Pak All Action, SG-1000 extensions, GG 93C46 Serial EEPROM)
//! - Optional BYO BIOS (`sms-bios` / `gg-bios`) boot handoff via `$3E` & `clear_firmware`
//! - SMS Game Genie & Pro Action Replay cheats, `DebugInspector`, SaveState split-run, Rewind,
//!   `WasmulatorSms` `#105` ABI, and release throughput check (`≥ 25×` realtime).

use std::time::Instant;

use wasmulator_core_api::{
    button_bits, BreakpointKind, CpuTraceRecord, DebugInspector, DebugProbe, FrameContext,
    InputFrame, Machine, MemoryBlockStorage, NullAudioSink, OwnedFramebuffer, ResetKind, SystemId,
    VecAudioSink,
};
use wasmulator_cpu_z80::BusZ80;
use wasmulator_runtime_common::{
    load_machine_state, save_machine_state, CheatEngine, RewindBuffer, RewindConfig, SchemaPolicy,
};
use wasmulator_sms::{
    build_synthetic_gg_smoke_rom, build_synthetic_sms_smoke_rom, compute_sega_checksum,
    gg_cram12_to_corrected_rgba, gg_cram12_to_raw_rgba, inspect_cartridge_header, media_slots,
    sms_cram6_to_rgba, Cartridge, Eeprom93c46, MapperKind, Sg1000RamMode, SmsEffectiveProfile,
    SmsFmMode, SmsMachine, SmsProfile, Vdp, VdpMode, WasmulatorSms, EEPROM_93C46_BYTES,
    GG_DISPLAY_HEIGHT, GG_DISPLAY_WIDTH, SG1000_WRAM_BYTES, SMS_DISPLAY_HEIGHT,
    SMS_DISPLAY_MAX_HEIGHT, SMS_DISPLAY_MAX_WIDTH, SMS_DISPLAY_WIDTH, SMS_SCHEMA_VERSION,
    TMS9918A_PALETTE,
};

fn run_frames(
    m: &mut SmsMachine,
    frames: usize,
    input: &InputFrame,
) -> (OwnedFramebuffer, VecAudioSink) {
    let mut fb =
        OwnedFramebuffer::new_single(SMS_DISPLAY_MAX_WIDTH as u16, SMS_DISPLAY_MAX_HEIGHT as u16);
    let mut audio = VecAudioSink::with_capacity_frames(2048 * frames.max(1));
    for _ in 0..frames {
        fb.begin_frame();
        let mut ctx = FrameContext::new(input, &mut fb, &mut audio);
        m.run_frame(&mut ctx).expect("run_frame");
    }
    (fb, audio)
}

fn pixel_at(fb: &OwnedFramebuffer, x: usize, y: usize) -> [u8; 4] {
    let meta = fb.meta(0).expect("meta 0");
    let buf = fb.buffer(0).expect("buf 0");
    let stride = usize::from(meta.width) * 4;
    let off = y * stride + x * 4;
    [buf[off], buf[off + 1], buf[off + 2], buf[off + 3]]
}

fn write_vdp_reg(vdp: &mut Vdp, reg: u8, val: u8) {
    vdp.write_control(val);
    vdp.write_control(0x80 | (reg & 0x0F));
}

fn set_vdp_vram_write(vdp: &mut Vdp, addr: u16) {
    vdp.write_control((addr & 0xFF) as u8);
    vdp.write_control(0x40 | (((addr >> 8) & 0x3F) as u8));
}

fn set_vdp_cram_write(vdp: &mut Vdp, addr: u8) {
    vdp.write_control(addr);
    vdp.write_control(0xC0);
}

fn run_vdp_full_frame(vdp: &mut Vdp) {
    let total = vdp.profile.total_scanlines();
    for _ in 0..total {
        vdp.end_scanline();
    }
}

// ============================================================================
// 1. Mode 4 VDP: 192 / 224 / 240, Scroll Locks, Blanking, Priority, Sprites
// ============================================================================

#[test]
fn vdp_mode4_192_224_240_and_vcounters() {
    let mut vdp = Vdp::new(SmsEffectiveProfile::SmsNtsc);
    write_vdp_reg(&mut vdp, 0, 0x06); // M4=1, M2=1
    write_vdp_reg(&mut vdp, 1, 0xC0); // Display ON, M1=0, M3=0 -> 192
    assert_eq!(vdp.mode(), VdpMode::Mode4_192);
    assert_eq!(vdp.output_dimensions(), (256, 192));

    // Verify NTSC 192 V-counter jump: line 218 = 0xDA, line 219 = 0xD5, line 261 = 0xFF
    vdp.scanline = 218;
    assert_eq!(vdp.read_v_counter(), 0xDA);
    vdp.scanline = 219;
    assert_eq!(vdp.read_v_counter(), 0xD5);
    vdp.scanline = 261;
    assert_eq!(vdp.read_v_counter(), 0xFF);

    // SMS2 224-line mode (M4=1, M2=1, M1=1, M3=0)
    write_vdp_reg(&mut vdp, 1, 0xD0);
    assert_eq!(vdp.mode(), VdpMode::Mode4_224);
    assert_eq!(vdp.output_dimensions(), (256, 224));
    vdp.scanline = 234;
    assert_eq!(vdp.read_v_counter(), 0xEA);
    vdp.scanline = 235;
    assert_eq!(vdp.read_v_counter(), 0xE5);

    // Verify 224-line name table at ((R2 & 0x0C) << 10) | 0x0700 = $3700 (when R2 = $FF)
    write_vdp_reg(&mut vdp, 2, 0xFF);
    set_vdp_cram_write(&mut vdp, 1);
    vdp.write_data(0x03); // Pure Red
                          // Pattern tile 1 = solid color 1
    set_vdp_vram_write(&mut vdp, 32);
    for _ in 0..8 {
        vdp.write_data(0xFF);
        vdp.write_data(0x00);
        vdp.write_data(0x00);
        vdp.write_data(0x00);
    }
    // Row 27 (y=216..223) col 0 in 224-line name table ($3700 + 27*64)
    set_vdp_vram_write(&mut vdp, 0x3700 + 27 * 64);
    vdp.write_data(1);
    vdp.write_data(0);
    vdp.scanline = 0;
    run_vdp_full_frame(&mut vdp);
    let mut out = vec![0u8; 256 * 224 * 4];
    vdp.copy_output_frame(&mut out, 256 * 4);
    let off = 220 * 256 * 4;
    assert_eq!(&out[off..off + 4], &sms_cram6_to_rgba(0x03));

    // SMS2 PAL 240-line mode (M4=1, M2=1, M3=1, M1=0)
    let mut vdp_pal = Vdp::new(SmsEffectiveProfile::SmsPal);
    write_vdp_reg(&mut vdp_pal, 0, 0x06);
    write_vdp_reg(&mut vdp_pal, 1, 0xC8); // M3=1
    assert_eq!(vdp_pal.mode(), VdpMode::Mode4_240);
    assert_eq!(vdp_pal.output_dimensions(), (256, 240));
    vdp_pal.scanline = 266;
    assert_eq!(vdp_pal.read_v_counter(), 0x0A);
    vdp_pal.scanline = 267;
    assert_eq!(vdp_pal.read_v_counter(), 0xD2);
    vdp_pal.scanline = 312;
    assert_eq!(vdp_pal.read_v_counter(), 0xFF);
}

#[test]
fn vdp_mode4_scroll_locks_left_blanking_flip_and_priority() {
    let mut vdp = Vdp::new(SmsEffectiveProfile::SmsNtsc);
    // R0: top-2-row H-scroll lock (0x40) + right-8-col V-scroll lock (0x80) + left-col blank (0x20) + M4
    write_vdp_reg(&mut vdp, 0, 0xE6);
    write_vdp_reg(&mut vdp, 1, 0xC0); // Display ON
    write_vdp_reg(&mut vdp, 2, 0xFF); // Name table $3800
    write_vdp_reg(&mut vdp, 5, 0xFF); // SAT $3F00
    write_vdp_reg(&mut vdp, 6, 0xFB); // Sprite patterns $0000
    write_vdp_reg(&mut vdp, 7, 0x02); // Backdrop = palette 16+2
    write_vdp_reg(&mut vdp, 8, 16); // H-scroll = 16 px right
    write_vdp_reg(&mut vdp, 9, 16); // V-scroll = 16 px up

    // CRAM colors
    set_vdp_cram_write(&mut vdp, 0);
    vdp.write_data(0x00); // BG 0: black
    vdp.write_data(0x03); // BG 1: red
    vdp.write_data(0x0C); // BG 2: green
    vdp.write_data(0x30); // BG 3: blue
    set_vdp_cram_write(&mut vdp, 16);
    vdp.write_data(0x00); // SP 0
    vdp.write_data(0x3F); // SP 1: white (sprite pixel)
    vdp.write_data(0x0F); // SP 2: yellow (backdrop via R7=2)

    // Tile 1 = solid color 1 (red), Tile 2 = solid color 2 (green), Tile 3 = left-half color 3 (blue)
    set_vdp_vram_write(&mut vdp, 32);
    for _ in 0..8 {
        vdp.write_data(0xFF);
        vdp.write_data(0x00);
        vdp.write_data(0x00);
        vdp.write_data(0x00);
    }
    for _ in 0..8 {
        vdp.write_data(0x00);
        vdp.write_data(0xFF);
        vdp.write_data(0x00);
        vdp.write_data(0x00);
    }
    for _ in 0..8 {
        vdp.write_data(0xF0);
        vdp.write_data(0xF0);
        vdp.write_data(0x00);
        vdp.write_data(0x00);
    }

    // Row 0..2: place Tile 1 at (row=2, col=1) -> scrolled down to screen y=0..7 when V-scroll=16!
    // Wait: screen y=4 with V-scroll=16 reads map y=20 (tile_row=2).
    // With top-2-row H-scroll lock (R0 bit 6), y=4 uses h_scroll=0, so screen col 1 reads map col 1!
    set_vdp_vram_write(&mut vdp, 0x3800 + (2 * 32 + 1) * 2);
    vdp.write_data(1);
    vdp.write_data(0);

    // At y=24 (below top 2 rows): map y = 40 (tile_row=5). H-scroll=16 shifts map col 1 to screen col 3 (x=24..31)!
    set_vdp_vram_write(&mut vdp, 0x3800 + (5 * 32 + 1) * 2);
    vdp.write_data(2);
    vdp.write_data(0);

    // Right 8 columns V-scroll lock (screen col 26 -> x=208, with H-scroll=16 -> map col 24, map row = 3 when y=24!)
    // Put H-flipped + priority Tile 3 at (row=3, col=24): H-flip moves blue pixels to right half (x=212..215)!
    set_vdp_vram_write(&mut vdp, 0x3800 + (3 * 32 + 24) * 2);
    vdp.write_data(3);
    vdp.write_data(0x12); // bit 9 (H-flip) + bit 12 (BG priority in front of sprites)

    // Place a white sprite (tile 1, color 1) right behind (x=208..215, y=24..31)
    set_vdp_vram_write(&mut vdp, 0x3F00);
    vdp.write_data(23); // y_raw=23 -> starts at y=24
    vdp.write_data(0xD0);
    set_vdp_vram_write(&mut vdp, 0x3F80);
    vdp.write_data(208);
    vdp.write_data(1);

    run_vdp_full_frame(&mut vdp);
    let mut out = vec![0u8; 256 * 192 * 4];
    vdp.copy_output_frame(&mut out, 256 * 4);
    let px = |x: usize, y: usize| -> [u8; 4] {
        let off = (y * 256 + x) * 4;
        [out[off], out[off + 1], out[off + 2], out[off + 3]]
    };

    // Left column 0 (x=0..7) blanked to backdrop color (SP 2 = yellow 0x0F)
    assert_eq!(px(3, 4), sms_cram6_to_rgba(0x0F));
    // Top-2-row H-scroll lock: (x=10, y=4) is NOT H-scrolled -> shows Tile 1 (red) at screen col 1
    assert_eq!(px(10, 4), sms_cram6_to_rgba(0x03));
    // Below top 2 rows: H-scroll=16 moves Tile 2 (green) from map col 1 to screen col 3 (x=24..31)
    assert_eq!(px(26, 26), sms_cram6_to_rgba(0x0C));
    // Right-8-col V-scroll lock + H-flip + BG priority:
    // Left half of H-flipped tile 3 (x=209, y=26) is BG color 0 -> white sprite shines through!
    assert_eq!(px(209, 26), sms_cram6_to_rgba(0x3F));
    // Right half of H-flipped tile 3 (x=214, y=26) is BG color 3 with priority -> hides white sprite!
    assert_eq!(px(214, 26), sms_cram6_to_rgba(0x30));
}

#[test]
fn vdp_mode4_sprite_limit_overflow_and_collision() {
    let mut vdp = Vdp::new(SmsEffectiveProfile::SmsNtsc);
    write_vdp_reg(&mut vdp, 0, 0x06);
    write_vdp_reg(&mut vdp, 1, 0xC0); // Display ON, 8×8 sprites
    write_vdp_reg(&mut vdp, 5, 0xFF); // SAT $3F00
    write_vdp_reg(&mut vdp, 6, 0xFB);

    // Sprite palette 1 = red, 2 = green
    set_vdp_cram_write(&mut vdp, 17);
    vdp.write_data(0x03);
    vdp.write_data(0x0C);

    // Tile 1 = solid color 1, Tile 2 = solid color 2
    set_vdp_vram_write(&mut vdp, 32);
    for _ in 0..8 {
        vdp.write_data(0xFF);
        vdp.write_data(0x00);
        vdp.write_data(0x00);
        vdp.write_data(0x00);
    }
    for _ in 0..8 {
        vdp.write_data(0x00);
        vdp.write_data(0xFF);
        vdp.write_data(0x00);
        vdp.write_data(0x00);
    }

    // Place 9 sprites on scanline y=32 (y_raw=31):
    // Sprites 0..8 at x = 10, 20, ..., 80 (sprite 0 & 1 overlap at x=12..17 -> COL!)
    // Sprite 8 (9th sprite!) at x=120 with color 2 (green).
    set_vdp_vram_write(&mut vdp, 0x3F00);
    for _ in 0..9 {
        vdp.write_data(31);
    }
    vdp.write_data(0xD0);

    set_vdp_vram_write(&mut vdp, 0x3F80);
    let xs = [10u8, 12, 30, 40, 50, 60, 70, 80, 120];
    for (i, &x) in xs.iter().enumerate() {
        vdp.write_data(x);
        vdp.write_data(if i == 8 { 2 } else { 1 });
    }

    // With hardware 8-sprite limit ON: 9th sprite at x=120 is dropped, OVR & COL both set!
    vdp.sprite_limit = true;
    run_vdp_full_frame(&mut vdp);
    let st = vdp.read_status();
    assert_ne!(st & 0x80, 0, "expected VINT");
    assert_ne!(st & 0x40, 0, "expected OVR on 9th sprite");
    assert_ne!(st & 0x20, 0, "expected COL on overlapping sprites 0 & 1");
    assert_eq!(vdp.read_status(), 0, "reading status must clear all flags");

    let mut out = vec![0u8; 256 * 192 * 4];
    vdp.copy_output_frame(&mut out, 256 * 4);
    let off_9th = (34 * 256 + 122) * 4;
    assert_eq!(
        &out[off_9th..off_9th + 4],
        &sms_cram6_to_rgba(0x00),
        "9th sprite should be clipped when sprite_limit=true"
    );

    // With sprite_limit=false: 9th sprite IS drawn while OVR flag still reports >8 sprites!
    vdp.sprite_limit = false;
    run_vdp_full_frame(&mut vdp);
    assert_ne!(vdp.read_status() & 0x40, 0);
    vdp.copy_output_frame(&mut out, 256 * 4);
    assert_eq!(
        &out[off_9th..off_9th + 4],
        &sms_cram6_to_rgba(0x0C),
        "9th sprite should render green when sprite_limit=false"
    );
}

// ============================================================================
// 2. Legacy TMS9918A (SG-1000 Modes 0–3, Sprites, 1 KiB WRAM Mirror)
// ============================================================================

#[test]
fn sg1000_tms9918a_all_four_modes_sprites_and_1k_wram() {
    let mut vdp = Vdp::new(SmsEffectiveProfile::Sg1000);
    write_vdp_reg(&mut vdp, 2, 0x06); // Name table $1800
    write_vdp_reg(&mut vdp, 3, 0x80); // Color table $2000
    write_vdp_reg(&mut vdp, 4, 0x00); // Pattern table $0000
    write_vdp_reg(&mut vdp, 5, 0x36); // SAT $1B00
    write_vdp_reg(&mut vdp, 6, 0x07); // Sprite patterns $3800
    write_vdp_reg(&mut vdp, 7, 0xF4); // FG=15 (white), BG=4 (dark blue)

    // Mode 0: Text (M1=1)
    write_vdp_reg(&mut vdp, 0, 0x00);
    write_vdp_reg(&mut vdp, 1, 0xD0); // Display ON + M1
    assert_eq!(vdp.mode(), VdpMode::TmsMode0Text);
    // Pattern for char 'A' (0x41) = solid 6px bar
    set_vdp_vram_write(&mut vdp, 0x41 * 8);
    for _ in 0..8 {
        vdp.write_data(0xFC);
    }
    set_vdp_vram_write(&mut vdp, 0x1800);
    vdp.write_data(0x41);
    run_vdp_full_frame(&mut vdp);
    let mut out = vec![0u8; 256 * 192 * 4];
    vdp.copy_output_frame(&mut out, 256 * 4);
    assert_eq!(
        &out[0..4],
        &TMS9918A_PALETTE[4],
        "left 8px border = backdrop"
    );
    assert_eq!(
        &out[8 * 4..8 * 4 + 4],
        &TMS9918A_PALETTE[15],
        "text char pixel = fg white"
    );

    // Mode 1: Graphics I (M1=M2=M3=0) + 16×16 sprite
    write_vdp_reg(&mut vdp, 1, 0xC2); // Display ON + 16×16 sprites
    assert_eq!(vdp.mode(), VdpMode::TmsMode1Graphics1);
    set_vdp_vram_write(&mut vdp, 0x2000 + (0x41 >> 3));
    vdp.write_data(0x82); // FG=8 (red), BG=2 (green)
                          // Sprite 0 at (x=40, y=16), color 11 (light yellow), solid pattern 0..3 at $3800
    set_vdp_vram_write(&mut vdp, 0x3800);
    for _ in 0..32 {
        vdp.write_data(0xFF);
    }
    set_vdp_vram_write(&mut vdp, 0x1B00);
    vdp.write_data(15); // y=16
    vdp.write_data(40); // x=40
    vdp.write_data(0); // pattern 0
    vdp.write_data(11); // color 11
    vdp.write_data(0xD0); // terminator
    run_vdp_full_frame(&mut vdp);
    vdp.copy_output_frame(&mut out, 256 * 4);
    assert_eq!(&out[0..4], &TMS9918A_PALETTE[8], "Mode 1 tile FG red");
    let sp_off = (20 * 256 + 44) * 4;
    assert_eq!(
        &out[sp_off..sp_off + 4],
        &TMS9918A_PALETTE[11],
        "Mode 1 sprite yellow"
    );

    // Mode 2: Graphics II (M2=1)
    write_vdp_reg(&mut vdp, 0, 0x02);
    write_vdp_reg(&mut vdp, 1, 0xC0);
    write_vdp_reg(&mut vdp, 3, 0xFF); // Color table $2000, full mask
    write_vdp_reg(&mut vdp, 4, 0x03); // Pattern table $0000, full mask
    assert_eq!(vdp.mode(), VdpMode::TmsMode2Graphics2);
    set_vdp_vram_write(&mut vdp, 0x2000 + 0x41 * 8);
    for _ in 0..8 {
        vdp.write_data(0x76); // FG=7 (cyan), BG=6 (dark red)
    }
    run_vdp_full_frame(&mut vdp);
    vdp.copy_output_frame(&mut out, 256 * 4);
    assert_eq!(&out[0..4], &TMS9918A_PALETTE[7], "Mode 2 tile FG cyan");

    // Mode 3: Multicolor (M3=1)
    write_vdp_reg(&mut vdp, 0, 0x00);
    write_vdp_reg(&mut vdp, 1, 0xC8);
    write_vdp_reg(&mut vdp, 4, 0x00);
    assert_eq!(vdp.mode(), VdpMode::TmsMode3Multicolor);
    set_vdp_vram_write(&mut vdp, 0x41 * 8);
    vdp.write_data(0xDF); // Left 4px = 13 (magenta), right 4px = 15 (white)
    run_vdp_full_frame(&mut vdp);
    vdp.copy_output_frame(&mut out, 256 * 4);
    assert_eq!(
        &out[0..4],
        &TMS9918A_PALETTE[13],
        "Mode 3 left block magenta"
    );
    assert_eq!(
        &out[4 * 4..4 * 4 + 4],
        &TMS9918A_PALETTE[15],
        "Mode 3 right block white"
    );

    // SG-1000 1 KiB Work RAM mirroring across $C000..=$FFFF
    let mut m = SmsMachine::new();
    m.set_profile(SmsProfile::Sg1000);
    assert_eq!(m.effective_profile(), SmsEffectiveProfile::Sg1000);
    m.bus_mut().write_mem(0xC042, 0x5A);
    assert_eq!(m.bus().peek_mem(0xC442), 0x5A);
    assert_eq!(m.bus().peek_mem(0xD842), 0x5A);
    assert_eq!(m.bus().peek_mem(0xFC42), 0x5A);
    assert_eq!(SG1000_WRAM_BYTES, 1024);
}

// ============================================================================
// 3. Game Gear: 160×144 Crop, 12-Bit CRAM Latch, LCD CC, Stereo $06, Start $00
// ============================================================================

#[test]
fn game_gear_viewport_cram_latch_lcd_cc_stereo_and_start_without_nmi() {
    let gg_rom = build_synthetic_gg_smoke_rom();
    let hdr = inspect_cartridge_header(&gg_rom);
    assert!(hdr.has_tmr_sega);
    assert_eq!(hdr.detected_profile, SmsEffectiveProfile::GameGear);

    let mut m = SmsMachine::new();
    m.load_rom_bytes(&gg_rom).expect("load gg smoke rom");
    assert_eq!(m.effective_profile(), SmsEffectiveProfile::GameGear);

    // Run 4 frames with Start released (gg_lcd_cc = true by default)
    let neutral = InputFrame::neutral();
    let (fb_cc, audio_cc) = run_frames(&mut m, 4, &neutral);
    let meta = fb_cc.meta(0).expect("gg meta");
    assert_eq!(
        (meta.width, meta.height),
        (GG_DISPLAY_WIDTH as u16, GG_DISPLAY_HEIGHT as u16),
        "Game Gear must present exact 160×144 centered viewport"
    );

    // Check centered sprite at VDP (100, 80) -> GG viewport (100-48=52, 80-24=56)
    let sprite_px_cc = pixel_at(&fb_cc, 52, 57);
    assert_eq!(
        sprite_px_cc,
        gg_cram12_to_corrected_rgba(0x012F),
        "Game Gear LCD color correction must match calibration curve"
    );

    // Disable LCD color correction -> raw linear 12-bit CRAM colors!
    m.set_video_options(SmsFmMode::Auto, true, false);
    let (fb_raw, _) = run_frames(&mut m, 1, &neutral);
    let sprite_px_raw = pixel_at(&fb_raw, 52, 57);
    assert_eq!(sprite_px_raw, gg_cram12_to_raw_rgba(0x012F));
    assert_ne!(sprite_px_cc, sprite_px_raw);

    // Verify Game Gear 12-bit CRAM 2-byte latch: writing even byte alone must NOT update CRAM!
    {
        let vdp = &mut m.bus_mut().vdp;
        let before = vdp.cram[2];
        set_vdp_cram_write(vdp, 2);
        vdp.write_data(0xAB); // Even byte only -> latched
        assert_eq!(vdp.cram[2], before, "even byte write must only latch");
        vdp.write_data(0x0C); // Odd byte -> commits both bytes
        assert_eq!(vdp.cram[2], 0xAB);
        assert_eq!(vdp.cram[3], 0x0C);
    }

    // Verify Game Gear stereo panning ($06 = 0x12: Ch0 left, Ch1 right): L and R channels differ!
    let mut diff_energy = 0.0f32;
    let mut l_energy = 0.0f32;
    let mut r_energy = 0.0f32;
    for pair in audio_cc.samples().chunks_exact(2) {
        l_energy += pair[0].abs();
        r_energy += pair[1].abs();
        diff_energy += (pair[0] - pair[1]).abs();
    }
    assert!(l_energy > 1.0 && r_energy > 1.0, "expected stereo audio");
    assert!(
        diff_energy > 1.0,
        "GG stereo panning $06 must separate left & right channels"
    );

    // Verify GG Start button ($00 bit 7 active low) increments $C020 WITHOUT triggering NMI ($C021 == 0)!
    assert_eq!(m.bus().peek_mem(0xC020), 0);
    assert_eq!(m.bus().peek_mem(0xC021), 0);
    let mut start_in = InputFrame::neutral();
    start_in.set_button(0, button_bits::START, true);
    assert_eq!(
        m.bus_mut().read_io(0x00) & 0x80,
        0x80,
        "Start initially high"
    );
    let _ = run_frames(&mut m, 3, &start_in);
    assert_eq!(m.bus_mut().read_io(0x00) & 0x80, 0x00, "Start active low");
    assert!(
        m.bus().peek_mem(0xC020) >= 3,
        "GG Start must be readable via port $00 bit 7"
    );
    assert_eq!(
        m.bus().peek_mem(0xC021),
        0,
        "GG Start MUST NOT trigger Z80 NMI!"
    );

    // Verify GG Ext/Serial ports $01..$05 roundtrip cleanly
    m.bus_mut().write_io(0x01, 0x55);
    m.bus_mut().write_io(0x03, 0xAA);
    assert_eq!(m.bus_mut().read_io(0x01), 0x55);
    assert_eq!(m.bus_mut().read_io(0x03), 0xAA);
}

// ============================================================================
// 4. SMS Smoke ROM: VINT/HINT, Pause NMI, 2P Joypads, $3F Nationalization, FM
// ============================================================================

#[test]
fn sms_smoke_vint_hint_pause_nmi_joypads_nationalization_and_fm_audio() {
    let rom = build_synthetic_sms_smoke_rom();
    let mut m = SmsMachine::new();
    m.load_rom_bytes(&rom).expect("load sms smoke rom");
    assert_eq!(m.effective_profile(), SmsEffectiveProfile::SmsNtsc);

    let neutral = InputFrame::neutral();
    let (fb, audio) = run_frames(&mut m, 5, &neutral);
    let meta = fb.meta(0).expect("sms meta");
    assert_eq!(
        (meta.width, meta.height),
        (SMS_DISPLAY_WIDTH as u16, SMS_DISPLAY_HEIGHT as u16)
    );
    // VINT & HINT counters both advancing every frame!
    assert!(
        m.bus().peek_mem(0xC011) >= 4,
        "VINT counter should increment"
    );
    assert!(
        m.bus().peek_mem(0xC012) >= 4,
        "HINT counter should increment"
    );
    assert_eq!(m.bus().peek_mem(0xC013), 0, "Pause NMI must be 0 when idle");

    // Verify NTSC 48 kHz audio output (~801 stereo frames per video frame -> ~4005 for 5 frames)
    let stereo_frames = audio.samples().len() / 2;
    assert!(
        (3950..=4060).contains(&stereo_frames),
        "expected ~4005 stereo frames for 5 NTSC frames, got {stereo_frames}"
    );
    let peak = audio
        .samples()
        .iter()
        .fold(0.0f32, |acc, &s| acc.max(s.abs()));
    assert!(
        peak > 0.05,
        "expected audible PSG+FM audio output, peak={peak}"
    );

    // Verify SMS Pause NMI is strictly edge-triggered (rising press edge)
    let mut pause_in = InputFrame::neutral();
    pause_in.set_button(0, button_bits::START, true);
    let _ = run_frames(&mut m, 4, &pause_in);
    assert_eq!(
        m.bus().peek_mem(0xC013),
        1,
        "holding Pause across 4 frames must trigger NMI exactly once"
    );
    let _ = run_frames(&mut m, 1, &neutral);
    let _ = run_frames(&mut m, 1, &pause_in);
    assert_eq!(
        m.bus().peek_mem(0xC013),
        2,
        "releasing and re-pressing Pause must trigger second NMI"
    );

    // Verify 2P #105 button bits (P1: RIGHT + 1(A) + 2(B); P2: UP + DOWN + LEFT + RIGHT + 1 + 2)
    let sprite_x_before = m.bus().peek_mem(0xC017);
    let mut pad_in = InputFrame::neutral();
    pad_in.set_button(
        0,
        button_bits::RIGHT | button_bits::A | button_bits::B,
        true,
    );
    pad_in.set_button(
        1,
        button_bits::UP | button_bits::LEFT | button_bits::A | button_bits::B,
        true,
    );
    let _ = run_frames(&mut m, 3, &pad_in);
    assert!(
        m.bus().peek_mem(0xC017) > sprite_x_before,
        "pressing Right must move sprite 0 right"
    );
    let dc = m.bus().read_port_dc();
    let dd = m.bus().read_port_dd();
    assert_eq!(dc & 0x3F, 0x3F & !((1 << 3) | (1 << 4) | (1 << 5))); // P1 Right, 1, 2 low
    assert_eq!(dc & 0xC0, 0x80); // P2 Up low (bit 6 = 0), P2 Down high (bit 7 = 1)
    assert_eq!(dd & 0x0F, 0x0F & !((1 << 0) | (1 << 2) | (1 << 3))); // P2 Left, 1, 2 low

    // Verify Export vs Japan $3F nationalization & TH rising-edge (0->1) H-counter latching
    m.bus_mut().vdp.h_counter_latch = 0;
    m.bus_mut().vdp.line_cycle = 100;
    m.bus_mut().write_io(0x3F, 0x05); // Port A TH=out low (bit1=0,bit5=0), Port B TH=out low (bit3=0,bit7=0)
    assert_eq!(
        m.bus().read_port_dd() & 0xC0,
        0x00,
        "Export SMS must reflect $3F TH=0 into $DD bits 6..7"
    );
    assert_eq!(
        m.bus().vdp.read_h_counter(),
        0,
        "TH 1->0 falling edge must NOT latch VDP H-counter"
    );
    m.bus_mut().vdp.line_cycle = 120;
    m.bus_mut().write_io(0x3F, 0xA5); // Port A/B TH=out high (0->1 rising edge!)
    assert_eq!(
        m.bus().read_port_dd() & 0xC0,
        0xC0,
        "Export SMS must reflect $3F TH=1 into $DD bits 6..7"
    );
    assert!(
        m.bus().vdp.read_h_counter() > 0,
        "TH 0->1 rising edge must latch VDP H-counter"
    );

    // Switch to Japanese SMS FM profile: $DD bits 6..7 MUST stay 1 regardless of $3F!
    m.set_profile(SmsProfile::SmsJapanFm);
    assert_eq!(m.effective_profile(), SmsEffectiveProfile::SmsJapanFm);
    m.bus_mut().write_io(0x3F, 0x05);
    assert_eq!(
        m.bus().read_port_dd() & 0xC0,
        0xC0,
        "Japanese SMS must keep $DD TH bits high regardless of $3F"
    );

    // Verify YM2413 FM Sound Unit gating (Auto / On / Off) and $F2 audio control modes
    assert_eq!(m.bus_mut().read_io(0xF2), 0x00, "Japan FM present on reset");
    m.bus_mut().write_io(0xF2, 0x01); // FM only
    assert_eq!(m.bus_mut().read_io(0xF2), 0x01);
    m.set_video_options(SmsFmMode::Off, true, true);
    // Reset input to neutral so $DC mirror returns 0xFF when FM is absent
    let _ = m.bus_mut().apply_input_frame(&neutral);
    assert_eq!(
        m.bus_mut().read_io(0xF2),
        0xFF,
        "fm_mode=Off must hide FM Sound Unit ($F2 mirrors $DC -> $FF when idle)"
    );
    // When a button is pressed and FM is Off, $F2 mirrors $DC just like real Export SMS hardware!
    let _ = m.bus_mut().apply_input_frame(&pad_in);
    assert_eq!(
        m.bus_mut().read_io(0xF2),
        m.bus().read_port_dc(),
        "fm_mode=Off must fall through $F2 reads to $DC joypad mirror"
    );
    let _ = m.bus_mut().apply_input_frame(&neutral);
    m.set_profile(SmsProfile::SmsPal);
    m.set_video_options(SmsFmMode::On, true, true);
    assert_eq!(
        m.bus_mut().read_io(0xF2),
        0x00,
        "fm_mode=On enables FM on PAL"
    );
    let (_, pal_audio) = run_frames(&mut m, 2, &neutral);
    let pal_frames = pal_audio.samples().len() / 2;
    assert!(
        (1900..=1970).contains(&pal_frames),
        "expected ~1932 stereo frames for 2 PAL frames, got {pal_frames}"
    );
}

// ============================================================================
// 5. All Cartridge Mappers & 93C46 Serial EEPROM & Battery Persistence
// ============================================================================

fn build_bank_tagged_rom(num_8k_banks: usize) -> Vec<u8> {
    let mut rom = vec![0u8; num_8k_banks * 8192];
    for b in 0..num_8k_banks {
        let base = b * 8192;
        rom[base] = (b as u8).wrapping_add(0x10);
        rom[base + 0x0400] = (b as u8).wrapping_add(0x50);
    }
    rom
}

#[test]
fn all_cartridge_mappers_and_persistence() {
    // 1. Standard Sega Mapper: fixed first 1 KiB, 3×16 KiB slots, 32 KiB 2-bank SRAM, $C000 RAM
    {
        let mut rom = build_bank_tagged_rom(16); // 128 KiB = 8 × 16 KiB banks
        rom[0x0000] = 0xAA; // Fixed first 1 KiB marker
        let mut cart = Cartridge::from_bytes(&rom).unwrap();
        cart.set_mapper(MapperKind::Sega);
        cart.write_mapper_high(0xFFFD, 5, false); // Slot 0 -> 16K bank 5 (8K bank 10)
        cart.write_mapper_high(0xFFFE, 6, false); // Slot 1 -> 16K bank 6 (8K bank 12)
        cart.write_mapper_high(0xFFFF, 7, false); // Slot 2 -> 16K bank 7 (8K bank 14)
        assert_eq!(
            cart.read(0x0000),
            0xAA,
            "first 1 KiB stays fixed on Sega mapper"
        );
        assert_eq!(cart.read(0x0400), 10 + 0x50);
        assert_eq!(cart.read(0x4000), 12 + 0x10);
        assert_eq!(cart.read(0x8000), 14 + 0x10);

        // Battery SRAM bank 0 & bank 1 at $8000..$BFFF
        cart.write_mapper_high(0xFFFC, 0x08, false); // SRAM bank 0
        cart.write(0x8005, 0x42);
        cart.write_mapper_high(0xFFFC, 0x0C, false); // SRAM bank 1
        cart.write(0x8005, 0x99);
        assert_eq!(cart.read(0x8005), 0x99);
        cart.write_mapper_high(0xFFFC, 0x08, false);
        assert_eq!(cart.read(0x8005), 0x42);
        assert!(cart.is_persistent_dirty());

        // $FFFC bit 4 overrides $C000..$FFFF with SRAM
        cart.write_mapper_high(0xFFFC, 0x10, false);
        assert!(cart.overrides_system_ram());
        assert_eq!(cart.read_system_ram_override(0xC005), 0x42);
    }

    // 2. Codemasters Mapper: auto-detected via checksum header + switchable $0000 + Ernie Els 8K RAM
    {
        let mut rom = build_bank_tagged_rom(8); // 64 KiB = 4 × 16 KiB banks
        rom[0x7FE0] = 4; // 4 banks
        let mut sum = 0u16;
        for c in rom[..0x7FE0].chunks_exact(2) {
            sum = sum.wrapping_add(u16::from_le_bytes([c[0], c[1]]));
        }
        for c in rom[0x8000..].chunks_exact(2) {
            sum = sum.wrapping_add(u16::from_le_bytes([c[0], c[1]]));
        }
        let inv = 0u16.wrapping_sub(sum);
        rom[0x7FE6..0x7FE8].copy_from_slice(&sum.to_le_bytes());
        rom[0x7FE8..0x7FEA].copy_from_slice(&inv.to_le_bytes());

        let mut cart = Cartridge::from_bytes(&rom).unwrap();
        assert_eq!(cart.mapper, MapperKind::Codemasters);
        cart.write(0x0000, 3); // Slot 0 -> 16K bank 3 (including $0000..$03FF!)
        assert_eq!(cart.read(0x0000), 6 + 0x10);
        cart.write(0x4000, 0x82); // Slot 1 -> bank 2 + Ernie Els 8 KiB RAM enable (bit 7)
        assert_eq!(cart.read(0x4000), 4 + 0x10);
        cart.write(0xA010, 0x77);
        assert_eq!(cart.read(0xA010), 0x77);
        assert_eq!(cart.export_save_bytes().len(), 8192);
    }

    // 3. Korean $A000 Mapper
    {
        let rom = build_bank_tagged_rom(8);
        let mut cart = Cartridge::from_bytes(&rom).unwrap();
        cart.set_mapper(MapperKind::KoreanA000);
        cart.write(0xA000, 3);
        assert_eq!(cart.read(0x8000), 6 + 0x10);
    }

    // 4. Korean MSX 4×8 KiB Mapper ($0000->$8000, $0001->$A000, $0002->$4000, $0003->$6000)
    {
        let rom = build_bank_tagged_rom(16);
        let mut cart = Cartridge::from_bytes(&rom).unwrap();
        cart.set_mapper(MapperKind::KoreanMsx);
        cart.write(0x0002, 5);
        cart.write(0x0003, 6);
        cart.write(0x0000, 7);
        cart.write(0x0001, 8);
        assert_eq!(cart.read(0x4000), 5 + 0x10);
        assert_eq!(cart.read(0x6000), 6 + 0x10);
        assert_eq!(cart.read(0x8000), 7 + 0x10);
        assert_eq!(cart.read(0xA000), 8 + 0x10);
    }

    // 5. Korean Janggun Mapper (4×8 KiB + bit-6 bit-reversal + $FFFE/$FFFF 16 KiB compat)
    {
        let mut rom = build_bank_tagged_rom(16);
        rom[5 * 8192 + 0x10] = 0b0001_0011; // 0x13 -> reversed = 0b1100_1000 = 0xC8
        let mut cart = Cartridge::from_bytes(&rom).unwrap();
        cart.set_mapper(MapperKind::KoreanJanggun);
        cart.write(0x4000, 5); // Normal
        assert_eq!(cart.read(0x4010), 0x13);
        cart.write(0x4000, 0x40 | 5); // Bit-reversed!
        assert_eq!(cart.read(0x4010), 0xC8);
    }

    // 6. Korean Nemesis Mapper (last 8 KiB bank fixed at $0000..$1FFF)
    {
        let rom = build_bank_tagged_rom(16); // last 8K bank = 15
        let mut cart = Cartridge::from_bytes(&rom).unwrap();
        cart.set_mapper(MapperKind::Nemesis);
        assert_eq!(cart.read(0x0000), 15 + 0x10);
        cart.write(0x0000, 9);
        assert_eq!(cart.read(0x8000), 9 + 0x10);
    }

    // 7. 4Pak All Action ($3FFE / $7FFF / $BFFF with (reg0 & 0x30) + reg2)
    {
        let rom = build_bank_tagged_rom(64); // 512 KiB = 32 × 16 KiB banks
        let mut cart = Cartridge::from_bytes(&rom).unwrap();
        cart.set_mapper(MapperKind::FourPak);
        cart.write(0x3FFE, 0x12); // bank0 = 18; upper mask 0x10 = 16
        cart.write(0x7FFF, 0x05); // bank1 = 5
        cart.write(0xBFFF, 0x03); // bank2 = 16 + 3 = 19 (8K bank 38)
        assert_eq!(cart.read(0x0000), (18 * 2) as u8 + 0x10);
        assert_eq!(cart.read(0x4000), (5 * 2) as u8 + 0x10);
        assert_eq!(cart.read(0x8000), (19 * 2) as u8 + 0x10);
    }

    // 8. SG-1000 Dahjee RAM & Terebi Oekaki
    {
        let rom = vec![0x00u8; 32 * 1024];
        let mut cart = Cartridge::from_bytes(&rom).unwrap();
        assert_eq!(cart.mapper, MapperKind::Sg1000);
        cart.set_sg_ram_mode(Sg1000RamMode::Ram2000);
        cart.write(0x2123, 0xBE);
        assert_eq!(cart.read(0x2123), 0xBE);
        cart.set_sg_ram_mode(Sg1000RamMode::TerebiOekaki);
        cart.terebi_x = 0x55;
        cart.terebi_y = 0xAA;
        cart.terebi_pressed = true;
        assert_eq!(cart.read(0x8000), 0x00);
        cart.write(0x6000, 0x00);
        assert_eq!(cart.read(0xA000), 0x55);
        cart.write(0x6000, 0x01);
        assert_eq!(cart.read(0xA000), 0xAA);
    }

    // 9. Game Gear Serial 93C46 EEPROM via $FFFC bit 7 at $8000 + Slot 1 persistence
    {
        fn eep_clock_bit(cart: &mut Cartridge, bit: bool) {
            let di = u8::from(bit);
            cart.write(0x8000, 0x04 | di); // CS=1, CLK=0
            cart.write(0x8000, 0x06 | di); // CS=1, CLK=1 (rising edge)
            cart.write(0x8000, 0x04 | di); // CS=1, CLK=0
        }
        fn eep_send_bits(cart: &mut Cartridge, val: u32, count: usize) {
            for i in (0..count).rev() {
                eep_clock_bit(cart, ((val >> i) & 1) != 0);
            }
        }
        fn eep_cs_low(cart: &mut Cartridge) {
            cart.write(0x8000, 0x00);
        }

        let gg_rom = build_synthetic_gg_smoke_rom();
        let mut cart = Cartridge::from_bytes(&gg_rom).unwrap();
        // Enable 93C46 EEPROM via $FFFC bit 7!
        cart.write_mapper_high(0xFFFC, 0x80, true);

        // EWEN: start(1) + 00 + 110000 = 0b1_0011_0000 (9 bits)
        eep_send_bits(&mut cart, 0b1_0011_0000, 9);
        eep_cs_low(&mut cart);

        // WRITE word 0x1234 to addr 0x05: start(1) + 01 + 000101 + 0x1234 (25 bits)
        eep_send_bits(&mut cart, (0b1_0100_0101 << 16) | 0x1234, 25);
        eep_cs_low(&mut cart);
        assert_eq!(cart.eeprom.word(0x05), 0x1234);
        assert!(cart.is_persistent_dirty());

        // READ back addr 0x05: start(1) + 10 + 000101 (9 bits), then clock 16 bits out!
        eep_send_bits(&mut cart, 0b1_1000_0101, 9);
        assert_eq!(
            cart.read(0x8000) & 0x01,
            0,
            "dummy 0 bit after READ address"
        );
        let mut read_back = 0u16;
        for _ in 0..16 {
            eep_clock_bit(&mut cart, false);
            read_back = (read_back << 1) | u16::from(cart.read(0x8000) & 0x01);
        }
        eep_cs_low(&mut cart);
        assert_eq!(read_back, 0x1234);

        // Export 128 B EEPROM and import into a fresh Eeprom93c46
        let exported = cart.export_save_bytes();
        assert_eq!(exported.len(), EEPROM_93C46_BYTES);
        let mut eep2 = Eeprom93c46::new();
        eep2.import_bytes(&exported);
        assert_eq!(eep2.word(0x05), 0x1234);
    }

    // 10. End-to-end Slot 1 SAVE flush & reload across machines using SMS smoke ROM
    {
        let rom = build_synthetic_sms_smoke_rom();
        let mut m1 = SmsMachine::new();
        m1.mount_media(
            media_slots::SAVE,
            Box::new(MemoryBlockStorage::new_writable(vec![0u8; 32 * 1024])),
        )
        .unwrap();
        m1.load_rom_bytes(&rom).unwrap();
        let _ = run_frames(&mut m1, 2, &InputFrame::neutral());
        let saved = m1.export_media_bytes(media_slots::SAVE);
        assert_eq!(&saved[0..3], b"WMS");
        assert_eq!(saved[3], 1, "first boot increments SRAM boot counter to 1");
        m1.flush_persistent_storage().unwrap();

        // Reload saved SRAM into fresh machine -> boot counter increments to 2!
        let mut m2 = SmsMachine::new();
        m2.mount_media(
            media_slots::SAVE,
            Box::new(MemoryBlockStorage::new_writable(saved)),
        )
        .unwrap();
        m2.load_rom_bytes(&rom).unwrap();
        let _ = run_frames(&mut m2, 2, &InputFrame::neutral());
        let saved2 = m2.export_media_bytes(media_slots::SAVE);
        assert_eq!(saved2[3], 2, "persisted SRAM should increment counter to 2");
    }
}

// ============================================================================
// 6. Optional BYO BIOS ("sms-bios" & "gg-bios") Handoff & clear_firmware
// ============================================================================

#[test]
fn byo_sms_and_gg_bios_handoff_and_clear_firmware() {
    // Clean-room synthetic 8 KiB SMS BIOS:
    // Writes marker 0xA5 at $C100, copies trampoline to $C200 (`LD A,$AB; OUT ($3E),A; JP $0000`),
    // jumps to $C200 to disable BIOS & enable Cartridge!
    let mut sms_bios = vec![0x00u8; 8192];
    let code: &[u8] = &[
        0xF3, // DI
        0x3E, 0xA5, // LD A, $A5
        0x32, 0x00, 0xC1, // LD ($C100), A  (BIOS executed marker)
        // Copy 7-byte trampoline from $0020 to $C200
        0x21, 0x20, 0x00, // LD HL, $0020
        0x11, 0x00, 0xC2, // LD DE, $C200
        0x01, 0x07, 0x00, // LD BC, 7
        0xED, 0xB0, // LDIR
        0xC3, 0x00, 0xC2, // JP $C200
    ];
    sms_bios[..code.len()].copy_from_slice(code);
    let trampoline: &[u8] = &[
        0x3E, 0xAB, // LD A, $AB (BIOS off, Cart on, WRAM on, I/O on)
        0xD3, 0x3E, // OUT ($3E), A
        0xC3, 0x00, 0x00, // JP $0000 (Cartridge entry!)
    ];
    sms_bios[0x20..0x20 + trampoline.len()].copy_from_slice(trampoline);

    let rom = build_synthetic_sms_smoke_rom();
    let mut m = SmsMachine::new();
    m.mount_firmware("sms-bios", sms_bios).unwrap();
    m.load_rom_bytes(&rom).unwrap();
    assert_eq!(
        m.bus().mem_ctrl & 0x08,
        0x00,
        "BIOS must be enabled at reset"
    );
    let _ = run_frames(&mut m, 3, &InputFrame::neutral());
    assert_eq!(
        m.bus().peek_mem(0xC100),
        0xA5,
        "SMS BIOS ran before handoff"
    );
    assert_eq!(m.bus().mem_ctrl, 0xAB, "SMS BIOS paged itself out via $3E");
    assert!(
        m.bus().peek_mem(0xC011) >= 2,
        "cartridge booted cleanly after BIOS handoff"
    );

    // Clear BIOS -> reverts cleanly to direct cartridge boot (marker $C100 stays 0)
    m.clear_firmware("sms-bios").unwrap();
    m.reset(ResetKind::Hard);
    assert_eq!(m.bus().mem_ctrl, 0xAB);
    let _ = run_frames(&mut m, 2, &InputFrame::neutral());
    assert_eq!(m.bus().peek_mem(0xC100), 0x00);
    assert!(m.bus().peek_mem(0xC011) >= 1);

    // Synthetic 1 KiB Game Gear BIOS: verifies it can read cart "TMR SEGA" at $7FF0 while mapped!
    let mut gg_bios = vec![0x00u8; 1024];
    let gg_code: &[u8] = &[
        0xF3, // DI
        0x3A, 0xF0,
        0x7F, // LD A, ($7FF0) -> 'T' from cart header while 1K GG BIOS is at $0000..$03FF!
        0x32, 0x01, 0xC1, // LD ($C101), A
        0x21, 0x20, 0x00, // LD HL, $0020
        0x11, 0x00, 0xC2, // LD DE, $C200
        0x01, 0x07, 0x00, // LD BC, 7
        0xED, 0xB0, // LDIR
        0xC3, 0x00, 0xC2, // JP $C200
    ];
    gg_bios[..gg_code.len()].copy_from_slice(gg_code);
    gg_bios[0x20..0x20 + trampoline.len()].copy_from_slice(trampoline);

    let gg_rom = build_synthetic_gg_smoke_rom();
    m.mount_firmware("gg-bios", gg_bios).unwrap();
    m.load_rom_bytes(&gg_rom).unwrap();
    let _ = run_frames(&mut m, 3, &InputFrame::neutral());
    assert_eq!(
        m.bus().peek_mem(0xC101),
        b'T',
        "1 KiB GG BIOS must be able to read cartridge header at $7FF0"
    );
    assert!(m.bus().peek_mem(0xC011) >= 2);
    m.clear_firmware("gg-bios").unwrap();
    assert!(m.clear_firmware("unknown-bios").is_err());
    assert!(m.mount_firmware("sms-bios", vec![0u8; 512]).is_err());
}

// ============================================================================
// 7. Cheats (Game Genie + PAR), DebugInspector, SaveState Split-Run, Rewind
// ============================================================================

#[test]
fn sms_cheats_debug_inspector_savestate_split_run_and_rewind() {
    let rom = build_synthetic_sms_smoke_rom();

    // --- 7a. Game Genie (ROM overlay) + PAR (WRAM freeze) ---
    {
        let mut m = SmsMachine::new();
        m.load_rom_bytes(&rom).unwrap();
        let orig_byte = m.bus().peek_mem(0x0123);

        let mut cheats = CheatEngine::new();
        // 6-char Game Genie: patch $0123 -> 0x3E ("3E1-23F")
        cheats
            .parse_and_add(SystemId::Sms, "GGPatch", "3E1-23F")
            .unwrap();
        // PAR: freeze WRAM $C017 -> 0x55 ("00C017-55")
        cheats
            .parse_and_add(SystemId::Sms, "ParSpriteX", "00C017-55")
            .unwrap();

        m.sync_cheats(cheats.table());
        assert_eq!(
            m.bus().peek_mem(0x0123),
            0x3E,
            "Game Genie overlays ROM read"
        );
        assert_eq!(
            m.bus().cart.as_ref().unwrap().rom[0x0123],
            orig_byte,
            "immutable ROM bytes remain untouched"
        );
        assert_eq!(m.bus().peek_mem(0xC017), 0x55, "PAR writes WRAM region 0");
    }

    // --- 7b. DebugInspector (regs, disasm, memory, video snapshot, breakpoints, trace) ---
    {
        struct TraceCollector(Vec<CpuTraceRecord>);
        impl DebugProbe for TraceCollector {
            fn on_cpu_trace(&mut self, record: &CpuTraceRecord) {
                self.0.push(*record);
            }
        }

        let mut m = SmsMachine::new();
        m.load_rom_bytes(&rom).unwrap();
        assert_eq!(m.cpu_count(), 1);
        let regs = m.read_registers(0);
        assert!(regs.iter().any(|r| r.name == "PC" && r.value == 0));
        assert!(m.write_register(0, "BC", 0x1234));
        assert_eq!(m.cpu().bc(), 0x1234);

        let dis = m.disassemble(0, 0x0000, 3);
        assert_eq!(dis.len(), 3);
        assert!(dis[0].text.contains("DI"), "got {}", dis[0].text);

        // Memory region read/write + dirty page tracking
        let mut dirty_before = [0u64; 1];
        m.take_dirty_pages(&mut dirty_before);
        assert_ne!(dirty_before[0], 0, "reset marks pages dirty");
        m.take_dirty_pages(&mut dirty_before);
        assert_eq!(dirty_before[0], 0, "take_dirty_pages clears bits");

        assert_eq!(m.write_memory(0, 0x0050, &[0xDE, 0xAD]), 2);
        let mut rd = [0u8; 2];
        assert_eq!(m.read_memory(0, 0x0050, &mut rd), 2);
        assert_eq!(rd, [0xDE, 0xAD]);
        m.take_dirty_pages(&mut dirty_before);
        assert_ne!(dirty_before[0] & 1, 0, "WRAM write sets page 0 dirty");

        // Breakpoint & trace probe
        let bp_id = m.set_breakpoint(0, 0x0100, BreakpointKind::Execute);
        assert_eq!(m.list_breakpoints().len(), 1);
        let mut fb = OwnedFramebuffer::new_single(256, 240);
        let mut audio = NullAudioSink::new();
        let input = InputFrame::neutral();
        let mut ctx = FrameContext::new(&input, &mut fb, &mut audio);
        let mut probe = TraceCollector(Vec::new());
        let st1 = m.step_instruction(&mut ctx, Some(&mut probe)).unwrap();
        assert_eq!(st1.instructions_executed, 1);
        assert_eq!(probe.0.len(), 1);
        let st2 = m.step_cycles(1000, &mut ctx).unwrap();
        assert_eq!(st2.hit_breakpoint, Some(bp_id));
        assert_eq!(m.cpu().pc, 0x0100);
        m.clear_breakpoint(bp_id);

        let snap = m.inspect_video_state();
        assert_eq!(snap.tile_atlas_width, 128);
        assert_eq!(snap.tile_atlas_height, 256);
        assert_eq!(snap.palettes_rgba.len(), 32);
    }

    // --- 7c. Deterministic WMLT SaveState Split-Run (< 5 ms roundtrip) ---
    {
        let mut m_full = SmsMachine::new();
        m_full.load_rom_bytes(&rom).unwrap();
        let mut inp = InputFrame::neutral();
        inp.set_button(0, button_bits::RIGHT, true);
        let (fb_full, audio_full) = run_frames(&mut m_full, 12, &inp);

        let mut m_split = SmsMachine::new();
        m_split.load_rom_bytes(&rom).unwrap();
        let _ = run_frames(&mut m_split, 6, &inp);

        let t0 = Instant::now();
        let blob = save_machine_state(&m_split, SMS_SCHEMA_VERSION, true).unwrap();
        let mut m_restored = SmsMachine::new();
        m_restored.load_rom_bytes(&rom).unwrap();
        let hdr = load_machine_state(
            &mut m_restored,
            &blob,
            SMS_SCHEMA_VERSION,
            SchemaPolicy::StrictExact,
            true,
        )
        .unwrap();
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        assert_eq!(hdr.system_id, SystemId::Sms);
        assert_eq!(hdr.system_schema_version, SMS_SCHEMA_VERSION);
        assert!(
            elapsed_ms < 50.0,
            "SaveState roundtrip unexpectedly slow: {elapsed_ms:.2} ms"
        );

        let (fb_split, audio_split) = run_frames(&mut m_restored, 6, &inp);
        assert_eq!(
            fb_full.buffer(0),
            fb_split.buffer(0),
            "SaveState split-run video must be bit-identical"
        );
        // Compare last 6 frames of audio bit-for-bit
        let tail_len = audio_split.samples().len();
        let full_samples = audio_full.samples();
        assert_eq!(
            &full_samples[full_samples.len() - tail_len..],
            audio_split.samples(),
            "SaveState split-run 48 kHz audio must be bit-identical"
        );
        assert_eq!(m_full.cpu(), m_restored.cpu());
    }

    // --- 7d. Stride-1 Rewind Roundtrip ---
    {
        let mut m = SmsMachine::new();
        m.load_rom_bytes(&rom).unwrap();
        let mut rewind = RewindBuffer::new(RewindConfig {
            enabled: true,
            stride: 1,
            max_bytes: 8 * 1024 * 1024,
            schema_version: SMS_SCHEMA_VERSION,
        });
        let mut fb = OwnedFramebuffer::new_single(256, 240);
        let mut audio = NullAudioSink::new();
        let mut inp = InputFrame::neutral();
        inp.set_button(0, button_bits::RIGHT, true);

        let mut frame5_ram = Vec::new();
        let mut frame5_pc = 0u16;
        for f in 1..=12u64 {
            fb.begin_frame();
            let mut ctx = FrameContext::new(&inp, &mut fb, &mut audio);
            m.run_frame(&mut ctx).unwrap();
            rewind.record_machine_frame(&mut m, f, inp).unwrap();
            if f == 5 {
                frame5_ram = m.bus().wram.to_vec();
                frame5_pc = m.cpu().pc;
            }
        }
        let landed = rewind.rewind_frames(7, &mut m, &mut fb).unwrap();
        assert_eq!(landed, 5);
        assert_eq!(m.bus().wram.as_slice(), frame5_ram.as_slice());
        assert_eq!(m.cpu().pc, frame5_pc);
    }
}

// ============================================================================
// 8. Locked #105 WasmulatorSms ABI Contract
// ============================================================================

#[test]
fn wasmulator_sms_abi_contract() {
    let mut wasm = WasmulatorSms::new();
    let desc: serde_json::Value = serde_json::from_str(&wasm.descriptor_json()).unwrap();
    assert_eq!(desc["id"], "Sms");
    assert_eq!(desc["display_name"], "SMS / Game Gear");
    assert_eq!(desc["default_rewind_stride"], 1);
    assert_eq!(desc["input_ports"].as_array().unwrap().len(), 2);
    assert_eq!(desc["media_slots"].as_array().unwrap().len(), 2);
    assert_eq!(desc["firmware_slots"].as_array().unwrap().len(), 2);

    // Locked video_options_json keys
    assert_eq!(
        wasm.video_options_json(),
        r#"{"fm_mode":0,"sprite_limit":true,"gg_lcd_cc":true}"#
    );
    wasm.set_video_options(1, false, false);
    assert_eq!(
        wasm.video_options_json(),
        r#"{"fm_mode":1,"sprite_limit":false,"gg_lcd_cc":false}"#
    );
    wasm.set_video_options(2, true, true);
    assert_eq!(
        wasm.video_options_json(),
        r#"{"fm_mode":2,"sprite_limit":true,"gg_lcd_cc":true}"#
    );

    // Mount SMS smoke ROM, run frames, export_media(0 & 1), profile switch, cheats, firmware clear
    let sms_rom = build_synthetic_sms_smoke_rom();
    wasm.mount_media(0, &sms_rom, false).unwrap();
    let audio_frames = wasm.run_frame(0.5, true).unwrap();
    assert!(audio_frames >= 780);
    assert_eq!(wasm.video_width(0), 256);
    assert_eq!(wasm.video_height(0), 192);
    assert_eq!(wasm.export_media(0).len(), sms_rom.len());
    let save_bytes = wasm.export_media(1);
    assert_eq!(&save_bytes[0..3], b"WMS");

    // Profile switch to Game Gear (4) -> 160×144
    wasm.set_profile(4);
    wasm.run_frame(0.5, true).unwrap();
    assert_eq!(wasm.video_width(0), 160);
    assert_eq!(wasm.video_height(0), 144);

    // Cheats via bridge (Game Genie + PAR)
    let cid1 = wasm.add_cheat("GG", "3E1-23F").unwrap();
    let cid2 = wasm.add_cheat("PAR", "00C017-42").unwrap();
    assert!(cid1 > 0 && cid2 > cid1);

    // Firmware mount & clear_firmware
    wasm.mount_firmware("sms-bios", &vec![0u8; 8192]).unwrap();
    wasm.clear_firmware("sms-bios").unwrap();
    assert!(wasm.clear_firmware("bad-slot").is_err());

    // SaveState roundtrip
    let st = wasm.save_state(true).unwrap();
    wasm.load_state(&st, true).unwrap();

    // Recompute Sega header checksum verification
    let chk = compute_sega_checksum(&sms_rom, 0x7FF0);
    let stored = u16::from_le_bytes([sms_rom[0x7FFA], sms_rom[0x7FFB]]);
    assert_eq!(chk, stored);
}

#[test]
fn vdp_read_ahead_r9_latch_sprite_modes_and_tms_5th_sprite_index() {
    // 1. VDP Data Port read-ahead buffer & write updating read buffer
    let mut vdp = Vdp::new(SmsEffectiveProfile::SmsNtsc);
    set_vdp_vram_write(&mut vdp, 0x0100);
    vdp.write_data(0x11);
    vdp.write_data(0x22);
    vdp.write_data(0x33);
    assert_eq!(vdp.read_buffer, 0x33, "data write must update read_buffer");

    // Set VRAM read address $0100 (code = 0) -> prefetches $0100 into read_buffer!
    vdp.write_control(0x00);
    vdp.write_control(0x01);
    assert_eq!(vdp.read_data(), 0x11);
    assert_eq!(vdp.read_data(), 0x22);
    assert_eq!(vdp.read_data(), 0x33);

    // 2. R9 V-scroll is latched ONLY at line 0 (mid-frame writes do not affect current frame)
    write_vdp_reg(&mut vdp, 0, 0x06);
    write_vdp_reg(&mut vdp, 1, 0xC0);
    write_vdp_reg(&mut vdp, 2, 0xFF);
    write_vdp_reg(&mut vdp, 9, 0);
    vdp.scanline = 0;
    vdp.end_scanline();
    assert_eq!(vdp.v_scroll_latch, 0);
    write_vdp_reg(&mut vdp, 9, 24);
    assert_eq!(
        vdp.v_scroll_latch, 0,
        "mid-frame R9 write must not alter latch"
    );
    vdp.scanline = 0;
    vdp.end_scanline();
    assert_eq!(vdp.v_scroll_latch, 24, "R9 must latch on next frame line 0");

    // 3. Mode 4 8×16 + Zoom + EC 8px left shift + $D0 NOT terminating in 224-line mode
    let mut vdp2 = Vdp::new(SmsEffectiveProfile::SmsNtsc);
    write_vdp_reg(&mut vdp2, 0, 0x0E); // M4=1, M2=1, EC=1 (bit 3: shift sprites left 8 px)
    write_vdp_reg(&mut vdp2, 1, 0xD3); // 224-line (M1=1) + Display ON + 8×16 (bit 1) + Zoom (bit 0)
    write_vdp_reg(&mut vdp2, 5, 0xFF);
    write_vdp_reg(&mut vdp2, 6, 0xFB);
    set_vdp_cram_write(&mut vdp2, 17);
    vdp2.write_data(0x0C); // Sprite color 1 = green
                           // Tile 2 & Tile 3 (8×16 pair: bit 0 masked to 2 for top 8 rows, 3 for bottom 8 rows)
    set_vdp_vram_write(&mut vdp2, 2 * 32);
    for _ in 0..16 {
        vdp2.write_data(0xFF);
        vdp2.write_data(0x00);
        vdp2.write_data(0x00);
        vdp2.write_data(0x00);
    }
    // Sprite 0 at y_raw = 0xD0 (208 -> y=209), MUST NOT terminate sprite 1 in 224-line mode!
    // Sprite 1 at y_raw = 9 (y=10..41 with 8×16 zoomed = 32 px tall!), x=16 -> shifted left 8 -> x=8..23!
    set_vdp_vram_write(&mut vdp2, 0x3F00);
    vdp2.write_data(0xD0);
    vdp2.write_data(9);
    set_vdp_vram_write(&mut vdp2, 0x3F80);
    vdp2.write_data(100);
    vdp2.write_data(2);
    vdp2.write_data(16);
    vdp2.write_data(3); // Odd tile index 3 -> forced even (2/3) in 8×16 mode!
    run_vdp_full_frame(&mut vdp2);
    let mut out = vec![0u8; 256 * 224 * 4];
    vdp2.copy_output_frame(&mut out, 256 * 4);
    // Check bottom zoomed half of sprite 1 at (x=10, y=38) — shifted left 8 px from x=16!
    let off = (38 * 256 + 10) * 4;
    assert_eq!(&out[off..off + 4], &sms_cram6_to_rgba(0x0C));

    // 4. TMS9918A 5th sprite overflow index in status[4..0] + EC 32px left shift
    let mut tms = Vdp::new(SmsEffectiveProfile::Sg1000);
    write_vdp_reg(&mut tms, 0, 0x00);
    write_vdp_reg(&mut tms, 1, 0xC0); // Mode 1, 8×8 sprites
    write_vdp_reg(&mut tms, 5, 0x36); // SAT $1B00
    write_vdp_reg(&mut tms, 6, 0x07); // Pattern $3800
    set_vdp_vram_write(&mut tms, 0x3800);
    for _ in 0..8 {
        tms.write_data(0xFF);
    }
    set_vdp_vram_write(&mut tms, 0x1B00);
    for i in 0..5u8 {
        tms.write_data(19); // y=20
        tms.write_data(34 + i * 16);
        tms.write_data(0);
        // Sprite 0 uses EC bit (0x80) -> shifts left 32 px to x=2!
        tms.write_data(if i == 0 { 0x8F } else { 0x0F });
    }
    tms.write_data(0xD0);
    run_vdp_full_frame(&mut tms);
    let st = tms.read_status();
    assert_ne!(st & 0x40, 0, "5th TMS sprite must set OVR");
    assert_eq!(st & 0x1F, 4, "5th sprite index must be 4");
    let mut tms_out = vec![0u8; 256 * 192 * 4];
    tms.copy_output_frame(&mut tms_out, 256 * 4);
    let ec_off = (22 * 256 + 4) * 4;
    assert_eq!(
        &tms_out[ec_off..ec_off + 4],
        &TMS9918A_PALETTE[15],
        "TMS EC bit must shift sprite 0 left by 32 px"
    );
}

#[test]
fn fm_audio_control_isolation_gg9_compare_eeprom_ops_and_copier_header() {
    // 1. YM2413 FM Sound Unit $F2 isolation: PSG-only (0), FM-only (1), Mute (2), Both (3)
    let mut m = SmsMachine::new();
    m.set_profile(SmsProfile::SmsJapanFm);
    // Start PSG tone + YM2413 FM note directly via I/O ports
    m.bus_mut().write_io(0x7F, 0x8E);
    m.bus_mut().write_io(0x7F, 0x0F);
    m.bus_mut().write_io(0x7F, 0x91); // Loud PSG ch0
    m.bus_mut().write_io(0xF0, 0x30);
    m.bus_mut().write_io(0xF1, 0x30); // Piano, max vol
    m.bus_mut().write_io(0xF0, 0x10);
    m.bus_mut().write_io(0xF1, 0xAC);
    m.bus_mut().write_io(0xF0, 0x20);
    m.bus_mut().write_io(0xF1, 0x18); // Key-on

    let measure_energy = |mach: &mut SmsMachine, ctrl: u8| -> f32 {
        mach.bus_mut().write_io(0xF2, ctrl);
        // Advance two frames so the 31 Hz DC-blocker settles cleanly after switching channels.
        let mut sink = VecAudioSink::with_capacity_frames(4096);
        mach.bus_mut().audio.advance_cycles(59_736);
        let _ = mach.bus_mut().audio.flush_audio(&mut sink, 0.5);
        sink.clear();
        mach.bus_mut().audio.advance_cycles(59_736);
        let _ = mach.bus_mut().audio.flush_audio(&mut sink, 0.5);
        sink.samples().iter().map(|s| s.abs()).sum()
    };

    let e_fm = measure_energy(&mut m, 0x01);
    let e_mute = measure_energy(&mut m, 0x02);
    let e_psg = measure_energy(&mut m, 0x00);
    let e_both = measure_energy(&mut m, 0x03);
    assert!(
        e_fm > 5.0,
        "FM-only mode ($F2=1) must emit YM2413 audio, got {e_fm}"
    );
    assert!(
        e_psg > 5.0,
        "PSG-only mode ($F2=0) must emit SN76489 audio, got {e_psg}"
    );
    assert!(
        e_both > 5.0,
        "PSG+FM mode ($F2=3) must emit audio, got {e_both}"
    );
    assert!(
        e_mute < 0.05,
        "Mute mode ($F2=2) must silence both PSG & FM, got {e_mute}"
    );

    // 2. 9-char SMS Game Genie compare-and-replace ("FF4-564-AF8": $B456 -> $FF iff byte == $90)
    let mut rom = build_synthetic_sms_smoke_rom();
    // Bank 2 ($8000..$BFFF) offset $3456 = ROM offset $B456
    rom[0xB456] = 0x90;
    let mut m_gg = SmsMachine::new();
    m_gg.load_rom_bytes(&rom).unwrap();
    let mut engine = CheatEngine::new();
    engine
        .parse_and_add(SystemId::Sms, "GG9", "FF4-564-AF8")
        .unwrap();
    m_gg.sync_cheats(engine.table());
    assert_eq!(
        m_gg.bus().peek_mem(0xB456),
        0xFF,
        "compare match replaces byte"
    );

    // Change ROM byte away from $90 -> compare mismatch leaves byte unchanged!
    rom[0xB456] = 0x91;
    m_gg.load_rom_bytes(&rom).unwrap();
    m_gg.sync_cheats(engine.table());
    assert_eq!(
        m_gg.bus().peek_mem(0xB456),
        0x91,
        "compare mismatch must NOT replace byte"
    );

    // 3. 512-byte copier header stripping produces identical ROM & fingerprint
    let mut with_copier = vec![0x00u8; 512];
    with_copier.extend_from_slice(&rom);
    let c_plain = Cartridge::from_bytes(&rom).unwrap();
    let c_copier = Cartridge::from_bytes(&with_copier).unwrap();
    assert_eq!(c_plain.rom.len(), c_copier.rom.len());
    assert_eq!(c_plain.fingerprint, c_copier.fingerprint);

    // 4. 93C46 EEPROM ERASE / WRAL / ERAL / EWDS write protection
    fn clk_bits(eep: &mut Eeprom93c46, val: u32, count: usize) {
        for i in (0..count).rev() {
            let di = u8::from(((val >> i) & 1) != 0);
            eep.write_lines(0x04 | di);
            eep.write_lines(0x06 | di);
            eep.write_lines(0x04 | di);
        }
        eep.write_lines(0x00);
    }
    let mut eep = Eeprom93c46::new();
    // Write before EWEN must be ignored
    clk_bits(&mut eep, (0b1_0100_0001 << 16) | 0xCAFE, 25);
    assert_eq!(eep.word(1), 0xFFFF);
    // EWEN -> WRAL 0x5A5A -> ERASE addr 1 -> ERAL -> EWDS
    clk_bits(&mut eep, 0b1_0011_0000, 9); // EWEN
    clk_bits(&mut eep, (0b1_0001_0000 << 16) | 0x5A5A, 25); // WRAL
    assert_eq!(eep.word(0), 0x5A5A);
    assert_eq!(eep.word(63), 0x5A5A);
    clk_bits(&mut eep, 0b1_1100_0001, 9); // ERASE addr 1
    assert_eq!(eep.word(1), 0xFFFF);
    assert_eq!(eep.word(2), 0x5A5A);
    clk_bits(&mut eep, 0b1_0010_0000, 9); // ERAL
    assert_eq!(eep.word(2), 0xFFFF);
    clk_bits(&mut eep, 0b1_0000_0000, 9); // EWDS
    clk_bits(&mut eep, (0b1_0100_0010 << 16) | 0xBEEF, 25);
    assert_eq!(eep.word(2), 0xFFFF, "EWDS must block writes");
}

// ============================================================================
// 9. Performance Throughput Verification (Target: >= 25x realtime / >= 1500 FPS)
// ============================================================================

#[test]
fn sms_release_throughput_exceeds_25x_realtime() {
    let rom = build_synthetic_sms_smoke_rom();
    let mut m = SmsMachine::new();
    m.load_rom_bytes(&rom).unwrap();
    let mut fb = OwnedFramebuffer::new_single(256, 240);
    let mut audio = VecAudioSink::with_capacity_frames(2048);
    let input = InputFrame::neutral();

    // Warmup 10 frames
    for _ in 0..10 {
        fb.begin_frame();
        audio.clear();
        let mut ctx = FrameContext::new(&input, &mut fb, &mut audio);
        m.run_frame(&mut ctx).unwrap();
    }

    let frames = if cfg!(debug_assertions) { 30 } else { 300 };
    let t0 = Instant::now();
    for _ in 0..frames {
        fb.begin_frame();
        audio.clear();
        let mut ctx = FrameContext::new(&input, &mut fb, &mut audio);
        m.run_frame(&mut ctx).unwrap();
    }
    let secs = t0.elapsed().as_secs_f64();
    let fps = (frames as f64) / secs;
    let realtime_x = fps / 59.9227;
    eprintln!(
        "[sys-sms throughput] {frames} frames in {:.2} ms => {:.1} FPS ({:.1}x realtime)",
        secs * 1000.0,
        fps,
        realtime_x
    );

    if !cfg!(debug_assertions) {
        assert!(
            realtime_x >= 25.0,
            "release throughput {realtime_x:.1}x ({fps:.1} FPS) below 25x realtime target!"
        );
    }
}

// ============================================================================
// 10. Phase 11 Hardware Accuracy Regression Tests
// ============================================================================

#[test]
fn hardware_regressions_vdp_display_off_ovr_r9_wrap_9th_col_and_tms_quirks() {
    // 1. Mode 4 Display OFF (R1 bit 6 = 0): OVR still sets on >8 sprites, COL stays clear!
    let mut vdp = Vdp::new(SmsEffectiveProfile::SmsNtsc);
    write_vdp_reg(&mut vdp, 0, 0x06);
    write_vdp_reg(&mut vdp, 1, 0x80); // Display OFF (bit 6 = 0)
    write_vdp_reg(&mut vdp, 5, 0xFF); // SAT $3F00
    write_vdp_reg(&mut vdp, 6, 0xFB);
    set_vdp_vram_write(&mut vdp, 32);
    for _ in 0..8 {
        vdp.write_data(0xFF);
        vdp.write_data(0x00);
        vdp.write_data(0x00);
        vdp.write_data(0x00);
    }
    set_vdp_vram_write(&mut vdp, 0x3F00);
    for _ in 0..9 {
        vdp.write_data(19); // 9 overlapping sprites at y=20
    }
    vdp.write_data(0xD0);
    set_vdp_vram_write(&mut vdp, 0x3F80);
    for _ in 0..9 {
        vdp.write_data(50);
        vdp.write_data(1);
    }
    run_vdp_full_frame(&mut vdp);
    let st = vdp.read_status();
    assert_ne!(
        st & 0x40,
        0,
        "OVR must still trigger when display is blanked"
    );
    assert_eq!(st & 0x20, 0, "COL must NOT trigger when display is blanked");

    // 2. Mode 4 sprite_limit=false: 9th sprite draws visually but does NOT set COL!
    write_vdp_reg(&mut vdp, 1, 0xC0); // Display ON
    set_vdp_vram_write(&mut vdp, 0x3F80);
    for i in 0..8u8 {
        vdp.write_data(10 + i * 16); // Non-overlapping sprites 0..7
        vdp.write_data(1);
    }
    // 9th sprite overlaps sprite 0 at x=10!
    vdp.write_data(10);
    vdp.write_data(1);
    vdp.sprite_limit = false;
    run_vdp_full_frame(&mut vdp);
    let st2 = vdp.read_status();
    assert_ne!(st2 & 0x40, 0, "OVR must report >8 sprites");
    assert_eq!(
        st2 & 0x20,
        0,
        "9th sprite must NOT trigger hardware COL even when sprite_limit=false"
    );

    // 3. Mode 4 192-line R9 >= 224 (0xE0..0xFF): reads rows 28..31 before wrapping at 256 -> 0
    let mut vdp_r9 = Vdp::new(SmsEffectiveProfile::SmsNtsc);
    write_vdp_reg(&mut vdp_r9, 0, 0x06);
    write_vdp_reg(&mut vdp_r9, 1, 0xC0);
    write_vdp_reg(&mut vdp_r9, 2, 0xFF); // Name table $3800 -> row 28 = $3800 + 28*64 = $3F00
    write_vdp_reg(&mut vdp_r9, 5, 0x80); // Move SAT away from $3F00 so row 28 is free
    write_vdp_reg(&mut vdp_r9, 9, 224); // R9 = 224 (row 28!)
    set_vdp_cram_write(&mut vdp_r9, 1);
    vdp_r9.write_data(0x03); // Color 1 = red
    vdp_r9.write_data(0x30); // Color 2 = blue
    set_vdp_vram_write(&mut vdp_r9, 32);
    for _ in 0..8 {
        vdp_r9.write_data(0xFF);
        vdp_r9.write_data(0x00);
        vdp_r9.write_data(0x00);
        vdp_r9.write_data(0x00);
    }
    for _ in 0..8 {
        vdp_r9.write_data(0x00);
        vdp_r9.write_data(0xFF);
        vdp_r9.write_data(0x00);
        vdp_r9.write_data(0x00);
    }
    // Row 0 col 0 = Tile 1 (red), Row 28 col 0 ($3F00) = Tile 2 (blue)
    set_vdp_vram_write(&mut vdp_r9, 0x3800);
    vdp_r9.write_data(1);
    vdp_r9.write_data(0);
    set_vdp_vram_write(&mut vdp_r9, 0x3F00);
    vdp_r9.write_data(2);
    vdp_r9.write_data(0);
    run_vdp_full_frame(&mut vdp_r9);
    let mut out = vec![0u8; 256 * 192 * 4];
    vdp_r9.copy_output_frame(&mut out, 256 * 4);
    assert_eq!(
        &out[0..4],
        &sms_cram6_to_rgba(0x30),
        "R9=224 line y=0 must read row 28 (blue), not row 0"
    );
    let row0_y32 = (32 * 256) * 4;
    assert_eq!(
        &out[row0_y32..row0_y32 + 4],
        &sms_cram6_to_rgba(0x03),
        "R9=224 line y=32 must wrap 256->0 to row 0 (red)"
    );

    // 4. SG-1000 TMS9918A: R8..R15 mask to R0..R7, and status[4..0] tracks last processed sprite
    let mut tms = Vdp::new(SmsEffectiveProfile::Sg1000);
    write_vdp_reg(&mut tms, 0x0F, 0x4E); // 0x0F & 7 == 7 (R7 backdrop!)
    assert_eq!(
        tms.regs[7], 0x4E,
        "SG-1000 must mask VDP register index & 7"
    );
    write_vdp_reg(&mut tms, 0, 0x00);
    write_vdp_reg(&mut tms, 1, 0xC0);
    write_vdp_reg(&mut tms, 5, 0x36); // SAT $1B00
    set_vdp_vram_write(&mut tms, 0x1B00);
    for i in 0..3u8 {
        tms.write_data(10 + i * 20);
        tms.write_data(20);
        tms.write_data(0);
        tms.write_data(15);
    }
    tms.write_data(0xD0); // Terminator at index 3 -> last_idx = 3!
    run_vdp_full_frame(&mut tms);
    let tms_st = tms.read_status();
    assert_eq!(tms_st & 0x40, 0);
    assert_eq!(
        tms_st & 0x1F,
        3,
        "TMS9918A status[4..0] must record last processed sprite index when no overflow"
    );
}

#[test]
fn hardware_regressions_headerless_sg1000_vs_sms_gg_detection_and_gg_mem_ctrl() {
    // 1. Headerless SG-1000 ROM containing random [0xDB, 0x00] in tile data, TMS9918A R1=$E0,
    //    and SG-1000 mirrored WRAM variable access at $FFFE (`LD ($FFFE), A`)!
    let mut sg_rom = vec![0x00u8; 32 * 1024];
    // Standard SG-1000 VDP init: LD A, $E0; OUT ($BF), A; LD A, $81; OUT ($BF), A
    sg_rom[0..8].copy_from_slice(&[0x3E, 0xE0, 0xD3, 0xBF, 0x3E, 0x81, 0xD3, 0xBF]);
    // SG-1000 mirrored 1 KiB WRAM write at $FFFE (`32 FE FF`) must NOT trigger SMS detection!
    sg_rom[0x2C..0x2F].copy_from_slice(&[0x32, 0xFE, 0xFF]);
    // Random [0xDB, 0x00, 0x00] inside tilemap data must NOT false-positive as Game Gear!
    sg_rom[0x3753..0x3756].copy_from_slice(&[0xDB, 0x00, 0x00]);
    let sg_hdr = inspect_cartridge_header(&sg_rom);
    assert_eq!(sg_hdr.detected_profile, SmsEffectiveProfile::Sg1000);
    assert_eq!(sg_hdr.detected_mapper, MapperKind::Sg1000);

    // 2. Headerless SMS Mode 4 ROM with CRAM write (XOR A; OUT ($BF), A; LD A, $C0; OUT ($BF), A)
    let mut sms_rom = vec![0x00u8; 32 * 1024];
    sms_rom[0..7].copy_from_slice(&[0xAF, 0xD3, 0xBF, 0x3E, 0xC0, 0xD3, 0xBF]);
    let sms_hdr = inspect_cartridge_header(&sms_rom);
    assert_eq!(sms_hdr.detected_profile, SmsEffectiveProfile::SmsNtsc);
    assert_eq!(sms_hdr.detected_mapper, MapperKind::Sega);

    // 3. Headerless Game Gear ROM with stereo init (LD A, $FF; OUT ($06), A)
    let mut gg_rom = vec![0x00u8; 32 * 1024];
    gg_rom[0..4].copy_from_slice(&[0x3E, 0xFF, 0xD3, 0x06]);
    let gg_hdr = inspect_cartridge_header(&gg_rom);
    assert_eq!(gg_hdr.detected_profile, SmsEffectiveProfile::GameGear);

    // 4. Game Gear port $3E bit 4 must NEVER disable Work RAM at $C000..$FFFF
    let mut m = SmsMachine::new();
    m.set_profile(SmsProfile::GameGear);
    m.bus_mut().write_mem(0xC123, 0x5A);
    m.bus_mut().write_io(0x3E, 0xFF); // Set bit 4 (RAM disable on SMS)
    assert_eq!(
        m.bus().peek_mem(0xC123),
        0x5A,
        "Game Gear Work RAM must remain accessible regardless of $3E bit 4"
    );
}
