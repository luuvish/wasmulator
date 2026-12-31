// SPDX-License-Identifier: MIT
//! Comprehensive Tier 1 & Tier 3 verification suite for `wasmulator-ws` (`SystemId::Ws = 20`).

use alloc::boxed::Box;
use alloc::vec;
use alloc::vec::Vec;
use wasmulator_core_api::{
    AudioSink, BlockStorage, BreakpointKind, CoreError, CpuTraceRecord, DebugInspector, DebugProbe,
    FrameContext, InputFrame, Machine, MemoryBlockStorage, NullAudioSink, OwnedFramebuffer,
    StorageError, SystemId, CANONICAL_SAMPLE_RATE_HZ,
};
use wasmulator_cpu_x86::{seg, X86Bus};
use wasmulator_runtime::{
    load_machine_state, save_machine_state, xxhash64, CheatEngine, RewindBuffer, RewindConfig,
    SchemaPolicy,
};

use crate::bus::irq_bit;
use crate::cartridge::WsCartridge;
use crate::eeprom::{SeikoS3511aRtc, WsEepromController, WS_RTC_TAIL_BYTES};
use crate::machine::{WsMachine, WS_SCHEMA_VERSION};
use crate::ppu::WsPpu;
use crate::profile::{
    firmware_ids, media_slots, rgb444_to_corrected_rgba, rgb444_to_raw_rgba, rotate_ws_input_bits,
    ws_button_bits, WsConfig, WsEffectiveModel, WsModel, WsMonoPalette, WsOrientation,
    WS_BOOT_COLOR_BYTES, WS_BOOT_MONO_BYTES, WS_DISPLAY_HEIGHT, WS_DISPLAY_MAX_HEIGHT,
    WS_DISPLAY_MAX_WIDTH, WS_DISPLAY_WIDTH, WS_FPS_DEN, WS_FPS_NUM, WS_MASTER_CLOCK_HZ,
    WS_TATE_DISPLAY_HEIGHT, WS_TATE_DISPLAY_WIDTH,
};
use crate::smoke_rom::{build_synthetic_smoke_rom_with_options, smoke_addrs};

/// Test audio sink capturing all interleaved `f32` stereo samples at 48 kHz.
struct CaptureAudioSink {
    samples: Vec<f32>,
}

impl CaptureAudioSink {
    fn new() -> Self {
        Self {
            samples: Vec::new(),
        }
    }
    fn hash_samples(&self) -> u64 {
        let mut bytes = Vec::with_capacity(self.samples.len() * 4);
        for &s in &self.samples {
            bytes.extend_from_slice(&s.to_bits().to_le_bytes());
        }
        xxhash64(&bytes, 0)
    }
}

impl AudioSink for CaptureAudioSink {
    fn sample_rate_hz(&self) -> u32 {
        CANONICAL_SAMPLE_RATE_HZ
    }
    fn push_stereo_f32(&mut self, interleaved_lr: &[f32]) {
        self.samples.extend_from_slice(interleaved_lr);
    }
    fn buffer_fill_ratio(&self) -> f32 {
        0.5
    }
}

/// Growable in-memory [`BlockStorage`] matching Phase 17's `GrowableHostSaveStorage` contract.
struct GrowableMemoryStorage {
    data: Vec<u8>,
    flushed: bool,
}

impl GrowableMemoryStorage {
    fn new(initial: Vec<u8>) -> Self {
        Self {
            data: initial,
            flushed: false,
        }
    }
}

impl BlockStorage for GrowableMemoryStorage {
    fn len(&self) -> u64 {
        self.data.len() as u64
    }
    fn is_writable(&self) -> bool {
        true
    }
    fn read_at(&mut self, offset: u64, dst: &mut [u8]) -> Result<usize, StorageError> {
        let off = offset as usize;
        if off > self.data.len() {
            return Err(StorageError::OutOfBounds {
                offset,
                len: dst.len(),
                capacity: self.data.len() as u64,
            });
        }
        let n = dst.len().min(self.data.len() - off);
        dst[..n].copy_from_slice(&self.data[off..off + n]);
        Ok(n)
    }
    fn write_at(&mut self, offset: u64, src: &[u8]) -> Result<usize, StorageError> {
        let end = (offset as usize).saturating_add(src.len());
        if end > self.data.len() {
            self.data.resize(end, 0);
        }
        self.data[offset as usize..end].copy_from_slice(src);
        Ok(src.len())
    }
    fn flush(&mut self) -> Result<(), StorageError> {
        self.flushed = true;
        Ok(())
    }
}

fn hash_fb(fb: &OwnedFramebuffer) -> u64 {
    let pixels = fb.presented_pixels(0).expect("frame should be presented");
    xxhash64(pixels, 0)
}

#[test]
fn descriptor_and_profile_contracts() {
    let mut m = WsMachine::new();
    let d = m.descriptor();
    assert_eq!(d.id, SystemId::Ws);
    assert_eq!(d.id as u16, 20);
    assert_eq!(d.native_fps_num, WS_FPS_NUM);
    assert_eq!(d.native_fps_den, WS_FPS_DEN);
    assert!(!d.supports_gpu_3d);
    assert!(d.supports_save_state);
    assert_eq!(d.default_rewind_stride, 1);
    assert_eq!(d.displays.len(), 1);
    assert_eq!(d.displays[0].max_width, WS_DISPLAY_MAX_WIDTH);
    assert_eq!(d.displays[0].max_height, WS_DISPLAY_MAX_HEIGHT);
    assert_eq!(d.displays[0].aspect_num, 14);
    assert_eq!(d.displays[0].aspect_den, 9);
    assert_eq!(d.firmware_slots.len(), 1);
    assert_eq!(d.firmware_slots[0].id, firmware_ids::WS_BOOT);
    assert!(!d.firmware_slots[0].required);
    assert!(d.firmware_slots[0].hle_available);

    // Dynamic TATE vertical descriptor switches aspect to 9:14 while keeping 224×224 max surface.
    m.set_orientation(WsOrientation::Vertical, true);
    let dv = m.descriptor();
    assert_eq!(dv.displays[0].aspect_num, 9);
    assert_eq!(dv.displays[0].aspect_den, 14);
    assert_eq!(dv.displays[0].max_width, 224);
    assert_eq!(dv.displays[0].max_height, 224);

    // RGB444 raw vs reflective LCD color correction sanity.
    assert_eq!(rgb444_to_raw_rgba(0x0F80), [0xFF, 0x88, 0x00, 0xFF]);
    assert_eq!(rgb444_to_corrected_rgba(0x0000, false), [0, 0, 0, 255]);
    assert_eq!(
        rgb444_to_corrected_rgba(0x0FFF, false),
        [255, 255, 255, 255]
    );
    assert_ne!(
        rgb444_to_corrected_rgba(0x0F00, false),
        rgb444_to_raw_rgba(0x0F00)
    );
    assert_ne!(
        rgb444_to_corrected_rgba(0x0F00, true),
        rgb444_to_corrected_rgba(0x0F00, false)
    );
}

#[test]
fn rotate_ws_input_bits_matches_web_control_ts() {
    use ws_button_bits as b;
    // Disabled when horizontal or auto_rotate_controls == false
    assert_eq!(rotate_ws_input_bits(b::ALL_MASK, false, true), b::ALL_MASK);
    assert_eq!(rotate_ws_input_bits(b::ALL_MASK, true, false), b::ALL_MASK);

    // Exact 90° CCW dual-D-pad rotation mapping
    assert_eq!(rotate_ws_input_bits(b::X1, true, true), b::Y4);
    assert_eq!(rotate_ws_input_bits(b::X2, true, true), b::Y1);
    assert_eq!(rotate_ws_input_bits(b::X3, true, true), b::Y2);
    assert_eq!(rotate_ws_input_bits(b::X4, true, true), b::Y3);
    assert_eq!(rotate_ws_input_bits(b::Y1, true, true), b::X4);
    assert_eq!(rotate_ws_input_bits(b::Y2, true, true), b::X1);
    assert_eq!(rotate_ws_input_bits(b::Y3, true, true), b::X2);
    assert_eq!(rotate_ws_input_bits(b::Y4, true, true), b::X3);

    // Action buttons A/B/START + higher bits preserved verbatim
    let actions = b::A | b::B | b::START | (1 << 20);
    assert_eq!(rotate_ws_input_bits(actions, true, true), actions);
    assert_eq!(
        rotate_ws_input_bits(b::X1 | b::A | b::START, true, true),
        b::Y4 | b::A | b::START
    );
}

#[test]
fn smoke_rom_color_horizontal_exercises_all_hardware() {
    let mut m = WsMachine::new();
    assert_eq!(m.effective_model(), WsEffectiveModel::Color);
    assert!(!m.effective_vertical());

    let mut fb = OwnedFramebuffer::new_single(WS_DISPLAY_MAX_WIDTH, WS_DISPLAY_MAX_HEIGHT);
    let mut audio = CaptureAudioSink::new();
    let mut input = InputFrame::neutral();

    for f in 0..10u32 {
        input.pad_buttons[0] = if f >= 5 {
            ws_button_bits::X2 | ws_button_bits::A | ws_button_bits::START
        } else {
            0
        };
        let mut ctx = FrameContext::new(&input, &mut fb, &mut audio);
        let stats = m.run_frame(&mut ctx).unwrap();
        assert!(stats.video_updated);
        assert!(stats.audio_frames_produced > 500);
        assert_eq!(stats.frame_number, u64::from(f + 1));
    }

    let iram = &m.bus().iram;
    let vbl = u16::from_le_bytes([
        iram[smoke_addrs::VBLANK_COUNT],
        iram[smoke_addrs::VBLANK_COUNT + 1],
    ]);
    let line_cmp = u16::from_le_bytes([
        iram[smoke_addrs::LINE_CMP_COUNT],
        iram[smoke_addrs::LINE_CMP_COUNT + 1],
    ]);
    let hbl = u16::from_le_bytes([
        iram[smoke_addrs::HBL_TIMER_COUNT],
        iram[smoke_addrs::HBL_TIMER_COUNT + 1],
    ]);
    assert!(vbl >= 9, "VBlank ISR should fire every frame (got {vbl})");
    assert!(
        line_cmp >= 9,
        "Line Compare ISR should fire every frame (got {line_cmp})"
    );
    assert!(
        hbl >= 25,
        "HBlank Timer ISR should fire multiple times/frame (got {hbl})"
    );
    assert_eq!(iram[smoke_addrs::DETECTED_COLOR], 1);
    assert_eq!(
        &iram[smoke_addrs::BANK0_MAGIC..smoke_addrs::BANK0_MAGIC + 4],
        b"WS20"
    );
    // Internal EEPROM owner profile word `$30` = "WA" in WonderSwan charset (W=33, A=11)
    assert_eq!(iram[smoke_addrs::IEEPROM_WORD], 33);
    assert_eq!(iram[smoke_addrs::IEEPROM_WORD + 1], 11);
    // Seiko S-3511A RTC month/day read (`2000-01-01` -> BCD 0x00, 0x01, 0x01)
    assert_eq!(iram[smoke_addrs::RTC_BYTES + 1], 0x01);
    assert_eq!(iram[smoke_addrs::RTC_BYTES + 2], 0x01);
    // Cart SRAM signature `0x5753` written by V30MZ guest
    assert_eq!(m.bus().cart.sram[0], 0x53);
    assert_eq!(m.bus().cart.sram[1], 0x57);
    assert!(m.bus().cart.is_persistent_dirty());
    // Keypad inputs X2 (`0x02`) and A+START (`0x04 | 0x02 = 0x06`) scanned cleanly
    assert_eq!(iram[smoke_addrs::KEY_X], 0x02);
    assert_eq!(iram[smoke_addrs::KEY_BTN], 0x06);
    assert!(iram[smoke_addrs::CURSOR_X] > 108);

    // Non-blank 224×144 colorful RGBA8888 output
    let meta = fb.meta(0).unwrap();
    assert_eq!(
        (meta.width, meta.height),
        (WS_DISPLAY_WIDTH, WS_DISPLAY_HEIGHT)
    );
    let pixels = fb.presented_pixels(0).unwrap();
    let unique_colors = {
        let mut seen = Vec::new();
        for px in pixels.chunks_exact(4) {
            let c = [px[0], px[1], px[2]];
            if !seen.contains(&c) {
                seen.push(c);
                if seen.len() >= 12 {
                    break;
                }
            }
        }
        seen.len()
    };
    assert!(
        unique_colors >= 8,
        "expected rich Color frame (unique={unique_colors})"
    );

    // Non-zero stereo audio produced by 4-ch wavetable + Hyper Voice SDMA
    let peak = audio
        .samples
        .iter()
        .fold(0.0f32, |acc, &s| acc.max(s.abs()));
    assert!(peak > 0.05, "expected audible stereo audio (peak={peak})");
}

#[test]
fn smoke_rom_mono_8shade_and_lcd_persistence() {
    let mut m = WsMachine::with_config(WsConfig {
        model: WsModel::Mono,
        orientation: WsOrientation::Horizontal,
        auto_rotate_controls: true,
        lcd_color_correction: false,
        lcd_persistence: true,
        mono_palette: WsMonoPalette::Classic,
    });
    assert_eq!(m.effective_model(), WsEffectiveModel::Mono);

    let mut fb = OwnedFramebuffer::new_single(WS_DISPLAY_MAX_WIDTH, WS_DISPLAY_MAX_HEIGHT);
    let mut audio = NullAudioSink::new();
    let input = InputFrame::neutral();

    for _ in 0..6 {
        let mut ctx = FrameContext::new(&input, &mut fb, &mut audio);
        m.run_frame(&mut ctx).unwrap();
    }
    assert_eq!(m.bus().iram[smoke_addrs::DETECTED_COLOR], 0);
    // Mono 16 KiB IRAM boundary: `$4000..$FFFF` reads open-bus `$90`
    assert_eq!(m.bus().peek8(0x04000), 0x90);
    assert_eq!(m.bus().peek8(0x0FE00), 0x90);

    let hash_classic = hash_fb(&fb);
    m.set_mono_palette(WsMonoPalette::Grayscale);
    m.run_frame(&mut FrameContext::new(&input, &mut fb, &mut audio))
        .unwrap();
    let hash_gray = hash_fb(&fb);
    m.set_mono_palette(WsMonoPalette::Amber);
    m.run_frame(&mut FrameContext::new(&input, &mut fb, &mut audio))
        .unwrap();
    let hash_amber = hash_fb(&fb);
    assert_ne!(hash_classic, hash_gray);
    assert_ne!(hash_gray, hash_amber);
}

#[test]
fn dynamic_tate_vertical_rotation_display_and_inputs() {
    // 1. Auto-detect vertical from cartridge footer (`flags bit 0 == 1`)
    let vert_rom = build_synthetic_smoke_rom_with_options(true, true, 0x02, false);
    let mut m = WsMachine::new();
    m.load_rom_bytes(&vert_rom).unwrap();
    assert!(m.bus().cart.header.is_vertical);
    assert!(m.effective_vertical());

    let mut fb_h = OwnedFramebuffer::new_single(WS_DISPLAY_MAX_WIDTH, WS_DISPLAY_MAX_HEIGHT);
    let mut fb_v = OwnedFramebuffer::new_single(WS_DISPLAY_MAX_WIDTH, WS_DISPLAY_MAX_HEIGHT);
    let mut audio = NullAudioSink::new();

    // Press raw X1 (Up): under Vertical + auto_rotate_controls, guest sees Y4 (`0x08` on `$B5` row `$10`)!
    let mut input = InputFrame::neutral();
    input.pad_buttons[0] = ws_button_bits::X1 | ws_button_bits::B;
    for _ in 0..4 {
        m.run_frame(&mut FrameContext::new(&input, &mut fb_v, &mut audio))
            .unwrap();
    }
    let meta_v = fb_v.meta(0).unwrap();
    assert_eq!(
        (meta_v.width, meta_v.height),
        (WS_TATE_DISPLAY_WIDTH, WS_TATE_DISPLAY_HEIGHT)
    );
    assert_eq!(
        m.bus().iram[smoke_addrs::KEY_Y],
        0x08,
        "X1 must rotate to Y4"
    );
    assert_eq!(m.bus().iram[smoke_addrs::KEY_X], 0x00);
    assert_eq!(
        m.bus().iram[smoke_addrs::KEY_BTN],
        0x08,
        "B preserved as bit 3"
    );

    // Verify exact 90° CCW pixel transform `(x, y) -> (y, 223 - x)` directly on PPU framebuffer!
    m.bus().ppu.present_to_sink(&mut fb_h, false);
    m.bus().ppu.present_to_sink(&mut fb_v, true);
    let h_px = fb_h.presented_pixels(0).unwrap();
    let v_px = fb_v.presented_pixels(0).unwrap();
    for &(x, y) in &[(0usize, 0usize), (223, 0), (0, 143), (223, 143), (77, 53)] {
        let src = (y * 224 + x) * 4;
        let dst = ((223 - x) * 144 + y) * 4;
        assert_eq!(
            &v_px[dst..dst + 4],
            &h_px[src..src + 4],
            "90° CCW mismatch at ({x},{y})"
        );
    }

    // Dynamic mid-session switch back to Horizontal with zero reset
    m.set_orientation(WsOrientation::Horizontal, true);
    assert!(!m.effective_vertical());
    m.run_frame(&mut FrameContext::new(&input, &mut fb_h, &mut audio))
        .unwrap();
    assert_eq!(
        (fb_h.meta(0).unwrap().width, fb_h.meta(0).unwrap().height),
        (WS_DISPLAY_WIDTH, WS_DISPLAY_HEIGHT)
    );
    assert_eq!(
        m.bus().iram[smoke_addrs::KEY_X],
        0x01,
        "Horizontal restores X1 directly"
    );
}

#[test]
fn ppu_all_tile_modes_windows_and_sprite_priority() {
    let mut ppu = WsPpu::new();
    let mut iram = [0u8; 65536];
    let cfg = WsConfig {
        lcd_color_correction: false,
        lcd_persistence: false,
        ..WsConfig::default()
    };

    // Palettes in IRAM `$FE00`:
    // Pal 0 col 1 = Red (0x0F00), Pal 1 col 2 = Green (0x00F0), Pal 8 (spr pal 0) col 3 = Blue (0x000F)
    iram[0xFE00 + 2..0xFE00 + 4].copy_from_slice(&0x0F00u16.to_le_bytes());
    iram[0xFE00 + 32 + 4..0xFE00 + 32 + 6].copy_from_slice(&0x00F0u16.to_le_bytes());
    iram[0xFE00 + 8 * 32 + 6..0xFE00 + 8 * 32 + 8].copy_from_slice(&0x000Fu16.to_le_bytes());

    // 4bpp planar mode (`$60 = 0xC0`): Bank 0 = $4000, Bank 1 = $8000 (32 bytes/tile)
    // Tile 1 Bank 1 (color 1 = plane 0 all 1s) at $8000 + 32
    for row in 0..8 {
        iram[0x8000 + 32 + row * 4] = 0xFF;
    }
    // Tile 2 Bank 0 (color 2 = plane 1 all 1s) at $4000 + 64
    for row in 0..8 {
        iram[0x4000 + 64 + row * 4 + 1] = 0xFF;
    }
    // Tile 3 Bank 0 (color 3 = plane 0 & 1 all 1s) at $4000 + 96
    for row in 0..8 {
        iram[0x4000 + 96 + row * 4] = 0xFF;
        iram[0x4000 + 96 + row * 4 + 1] = 0xFF;
    }

    // Screen 1 map at $1000: Tile 1, Pal 0, Bank 1 (`0x2001`)
    for i in 0..32 {
        iram[0x1000 + i * 2..0x1000 + i * 2 + 2].copy_from_slice(&0x2001u16.to_le_bytes());
    }
    // Screen 2 map at $1800: Tile 2, Pal 1 (`0x0202`)
    for i in 0..32 {
        iram[0x1800 + i * 2..0x1800 + i * 2 + 2].copy_from_slice(&0x0202u16.to_le_bytes());
    }
    // Sprite 0 at (x=10, y=0): behind Screen 2 (`above=0`), Tile 3, sprite pal 0 (pal 8)
    iram[0x0800..0x0804].copy_from_slice(&[0x03, 0x00, 0x00, 10]);
    // Sprite 1 at (x=20, y=0): in front of Screen 2 (`above=1`, bit 13 = 0x20), Tile 3, sprite pal 0
    iram[0x0804..0x0808].copy_from_slice(&[0x03, 0x20, 0x00, 20]);

    ppu.map_base = 0x32; // Scr1=$1000, Scr2=$1800
    ppu.spr_base = 0x04; // $0800
    ppu.spr_count = 2;
    ppu.scr2_win_x1 = 8;
    ppu.scr2_win_y1 = 0;
    ppu.scr2_win_x2 = 31;
    ppu.scr2_win_y2 = 7;
    ppu.disp_ctrl = 0x17; // Scr1 + Scr2 + Sprites + Scr2Win inside

    ppu.render_scanline(0, &iram, 0xC0, WsEffectiveModel::Color, cfg);

    // x=2 (outside Scr2 window): sees Screen 1 Red (Bank 1 tile!)
    assert_eq!(
        &ppu.framebuffer[2 * 4..2 * 4 + 4],
        &[0xFF, 0x00, 0x00, 0xFF]
    );
    // x=12 (inside Scr2 window, Sprite 0 behind Scr2): sees Screen 2 Green!
    assert_eq!(
        &ppu.framebuffer[12 * 4..12 * 4 + 4],
        &[0x00, 0xFF, 0x00, 0xFF]
    );
    // x=22 (inside Scr2 window, Sprite 1 above Scr2): sees Sprite 1 Blue!
    assert_eq!(
        &ppu.framebuffer[22 * 4..22 * 4 + 4],
        &[0x00, 0x00, 0xFF, 0xFF]
    );

    // Flip Screen 2 Window to OUTSIDE mode (`disp_ctrl bit 5 = 1`): now x=12 reveals Sprite 0 Blue!
    ppu.disp_ctrl = 0x37;
    ppu.render_scanline(0, &iram, 0xC0, WsEffectiveModel::Color, cfg);
    assert_eq!(
        &ppu.framebuffer[2 * 4..2 * 4 + 4],
        &[0x00, 0xFF, 0x00, 0xFF]
    );
    assert_eq!(
        &ppu.framebuffer[12 * 4..12 * 4 + 4],
        &[0x00, 0x00, 0xFF, 0xFF]
    );
}

#[test]
fn apu_wavetable_voice_sweep_noise_and_hyper_voice_sdma() {
    let mut m = WsMachine::new();
    let bus = m.bus_mut();
    bus.io_write8(0x60, 0x80); // unlock 64 KiB IRAM

    // Write Ch1 wave at $0400, Ch3 sweep + Ch4 noise
    for i in 0..16 {
        bus.write_iram_raw(0x0400 + i, if i < 8 { 0xFF } else { 0x00 });
    }
    bus.io_write8(0x8F, 0x10);
    bus.io_write16(0x84, 1200);
    bus.io_write8(0x8A, 0xFF);
    bus.io_write8(0x8C, 0x05); // sweep +5
    bus.io_write8(0x8D, 0x00); // every 8192 cycles
    bus.io_write16(0x86, 1900);
    bus.io_write8(0x8B, 0xFF);
    bus.io_write8(0x8E, 0x18); // noise enable + reset LFSR
    assert_eq!(bus.apu.noise_lfsr, 0);
    bus.io_write8(0x90, 0xEC); // Ch3+Ch4+Ch2Voice+Ch3Sweep+Ch4Noise
    bus.io_write8(0x94, 0x0F); // Voice L+R full
    bus.io_write8(0x89, 0xF0); // Direct PCM voice sample

    // Hyper Voice Stereo 16-bit signed LE (`scale_mode = 3` -> `$6A = 0x8C`, stereo `$6B = 0x00`)
    bus.io_write8(0x6A, 0x8C);
    bus.io_write8(0x6B, 0x00);
    bus.io_write8(0x95, 0x00);
    bus.io_write8(0x95, 0x40); // Left = +0x4000
    bus.io_write8(0x95, 0x00);
    bus.io_write8(0x95, 0xC0); // Right = -0x4000
    assert_eq!(bus.apu.hyper_out_l, 0x4000);
    assert_eq!(bus.apu.hyper_out_r, -0x4000);

    // Tick 16,384 cycles -> Ch3 sweep fires twice (+10), Ch4 LFSR advances non-zero
    bus.tick_audio_and_rtc(16_384);
    assert_eq!(bus.apu.freq[2], 1210);
    assert_ne!(bus.apu.noise_lfsr, 0);

    let mut sink = CaptureAudioSink::new();
    let produced = bus.apu.flush_audio(&mut sink, 0.5);
    assert!(produced >= 250);
    assert!(sink.samples.iter().any(|&s| s.abs() > 0.05));
}

#[test]
fn bandai_2001_2003_mappers_and_banked_sram() {
    // 256 KiB ROM (4 × 64 KiB banks) + 128 KiB SRAM (save_type = 0x03 -> 2 × 64 KiB banks)
    let mut rom = vec![0u8; 256 * 1024];
    for bank in 0..4usize {
        rom[bank * 65536] = 0xA0 + bank as u8;
    }
    let f = rom.len() - 16;
    rom[f + 7] = 0x01; // Color
    rom[f + 11] = 0x03; // 128 KiB SRAM
    let mut cart = WsCartridge::from_bytes(&rom).unwrap();

    // Bandai 2001 `$C2/$C3` ROM banks
    cart.io_write8(0xC2, 1);
    cart.io_write8(0xC3, 2);
    assert_eq!(cart.read_rom_bank0(0), 0xA1);
    assert_eq!(cart.read_rom_bank1(0), 0xA2);

    // Bandai 2003 extended 16-bit ROM0 (`$D2/$D3`) & SRAM (`$D0/$D1`)
    cart.io_write8(0xD2, 3);
    cart.io_write8(0xD3, 0);
    assert_eq!(cart.read_rom_bank0(0), 0xA3);

    cart.io_write8(0xD0, 0);
    cart.io_write8(0xD1, 0);
    cart.write_sram(0x0010, 0x11);
    cart.io_write8(0xD0, 1);
    cart.write_sram(0x0010, 0x22);

    cart.io_write8(0xC1, 0);
    assert_eq!(cart.read_sram(0x0010), 0x11);
    cart.io_write8(0xC1, 1);
    assert_eq!(cart.read_sram(0x0010), 0x22);
}

#[test]
fn internal_and_external_eeprom_and_seiko_s3511a_rtc() {
    // 1. Internal 128 B Mono EEPROM (`6` addr bits) EWEN -> WRITE -> READ + write-protect lock
    let mut eep = WsEepromController::new(128, true);
    // EWEN: op=00, ext=11 -> `0x0130` (bit 8 start, bits 5..4 = 11)
    eep.write_cmd_lo(0x30);
    eep.write_cmd_hi(0x01);
    eep.write_ctrl(0x40);
    assert!(eep.write_enabled);

    // Write `0xCAFE` to word 0x05 (`WRITE = 0x0140 | 0x05`)
    eep.write_data_lo(0xFE);
    eep.write_data_hi(0xCA);
    eep.write_cmd_lo(0x45);
    eep.write_cmd_hi(0x01);
    eep.write_ctrl(0x40);

    // Read word 0x05 (`READ = 0x0180 | 0x05`)
    eep.write_data_lo(0);
    eep.write_data_hi(0);
    eep.write_cmd_lo(0x85);
    eep.write_cmd_hi(0x01);
    eep.write_ctrl(0x40);
    assert_eq!(
        u16::from_le_bytes([eep.read_data_lo(), eep.read_data_hi()]),
        0xCAFE
    );

    // Lock internal EEPROM owner profile (`$BE |= 0x80`): word $30 cannot be overwritten
    let orig_owner = eep.read_word(0x30);
    eep.write_ctrl(0x80);
    eep.write_data_lo(0x00);
    eep.write_data_hi(0x00);
    eep.write_cmd_lo(0x70); // WRITE word 0x30
    eep.write_cmd_hi(0x01);
    eep.write_ctrl(0x40);
    assert_eq!(eep.read_word(0x30), orig_owner);

    // 2. External 2 KiB EEPROM (`10` addr bits)
    let mut ext = WsEepromController::new(2048, false);
    ext.write_cmd_lo(0x00);
    ext.write_cmd_hi(0x13); // EWEN (`0x1300`)
    ext.write_ctrl(0x40);
    ext.write_data_lo(0x34);
    ext.write_data_hi(0x12);
    ext.write_cmd_lo(0xFF);
    ext.write_cmd_hi(0x17); // WRITE word 0x3FF (`0x1400 | 0x3FF`)
    ext.write_ctrl(0x40);
    assert_eq!(ext.read_word(0x3FF), 0x1234);

    // 3. Seiko S-3511A RTC deterministic ticking + alarm IRQ
    let mut rtc = SeikoS3511aRtc::new(true);
    // Write status = 24h + alarm IRQ enable (`0x42`)
    rtc.write_ctrl(0x12);
    rtc.write_data(0x42);
    // Set datetime: 2026-12-31 23:59:59 (BCD)
    rtc.write_ctrl(0x14);
    for &b in &[0x26, 0x12, 0x31, 0x04, 0x23, 0x59, 0x59] {
        rtc.write_data(b);
    }
    // Set alarm 00:00
    rtc.write_ctrl(0x16);
    rtc.write_data(0x00);
    rtc.write_data(0x00);

    // Advance exactly 1 second (`3_072_000` master cycles) -> rolls over to 2027-01-01 00:00:00 + alarm IRQ!
    assert!(rtc.tick_cycles(WS_MASTER_CLOCK_HZ));
    rtc.write_ctrl(0x15);
    let dt = [
        rtc.read_data(),
        rtc.read_data(),
        rtc.read_data(),
        rtc.read_data(),
        rtc.read_data(),
        rtc.read_data(),
        rtc.read_data(),
    ];
    assert_eq!(dt, [0x27, 0x01, 0x01, 0x05, 0x00, 0x00, 0x00]);
}

#[test]
fn growable_slot1_persistence_sram_eeprom_and_rtc() {
    // Smoke ROM has 32 KiB SRAM + Seiko S-3511A RTC (`32768 + 16 = 32784` bytes).
    let mut m = WsMachine::new();
    let growable = GrowableMemoryStorage::new(Vec::new());
    m.mount_media(media_slots::SRAM, Box::new(growable))
        .unwrap();

    // Mutate SRAM and RTC, then flush -> must auto-grow from 0 B to full 32,784 B!
    m.bus_mut().cart.write_sram(0x0042, 0xAB);
    m.bus_mut().cart.rtc.year = 26;
    m.bus_mut().cart.rtc.dirty = true;
    m.flush_persistent_storage().unwrap();
    let exported = m.save_persistent_data();
    assert_eq!(exported.len(), 32 * 1024 + WS_RTC_TAIL_BYTES);
    assert_eq!(exported[0x0042], 0xAB);

    // Reload into a fresh machine via Slot 1 mount -> SRAM and RTC restored bit-for-bit!
    let mut m2 = WsMachine::new();
    m2.mount_media(
        media_slots::SRAM,
        Box::new(MemoryBlockStorage::new_writable(exported)),
    )
    .unwrap();
    assert_eq!(m2.bus().cart.sram[0x0042], 0xAB);
    assert_eq!(m2.bus().cart.rtc.year, 26);

    // Undersized fixed-capacity BlockStorage falls back cleanly on OutOfBounds without error
    let mut m3 = WsMachine::new();
    m3.mount_media(
        media_slots::SRAM,
        Box::new(MemoryBlockStorage::new_writable(vec![0u8; 64])),
    )
    .unwrap();
    m3.bus_mut().cart.write_sram(0x0005, 0x77);
    m3.flush_persistent_storage().unwrap();
    assert!(!m3.bus().cart.is_persistent_dirty());

    // External EEPROM ROM persistence round-trip (`save_type = 0x20` -> 2 KiB EEPROM)
    let eep_rom = build_synthetic_smoke_rom_with_options(true, false, 0x20, false);
    let mut m4 = WsMachine::new();
    m4.load_rom_bytes(&eep_rom).unwrap();
    m4.bus_mut()
        .cart
        .eeprom
        .as_mut()
        .unwrap()
        .write_word(7, 0xBEEF);
    let saved_eep = m4.save_persistent_data();
    assert_eq!(saved_eep.len(), 2048);
    let mut m5 = WsMachine::new();
    m5.load_rom_bytes(&eep_rom).unwrap();
    m5.load_persistent_data(&saved_eep).unwrap();
    assert_eq!(m5.bus().cart.eeprom.as_ref().unwrap().read_word(7), 0xBEEF);
}

#[test]
fn byo_ws_boot_rom_mapping_lockout_and_clear_firmware() {
    let mut m = WsMachine::new();

    // Reject invalid boot ROM sizes
    assert!(m
        .mount_firmware(firmware_ids::WS_BOOT, vec![0u8; 1024])
        .is_err());
    assert!(m
        .mount_firmware("wrong-slot", vec![0u8; WS_BOOT_MONO_BYTES])
        .is_err());

    // Build a clean-room synthetic 8 KiB Color Boot ROM (`$FE000..$FFFFF`):
    // Just like real WonderSwan hardware, a boot ROM copies its lockout trampoline into IRAM
    // (`0000:0200`) before writing `$A0 |= 1` (since locking out unmaps `$FE000..$FFFFF` immediately!).
    // Trampoline at IRAM `0000:0200`: `OUT 0xA0, AL; JMP FAR 0xFFFF:0x0000`
    let mut boot = vec![0x90u8; WS_BOOT_COLOR_BYTES];
    let code: &[u8] = &[
        0x31, 0xC0, // xor ax, ax
        0x8E, 0xD8, // mov ds, ax
        0xB0, 0x42, // mov al, 0x42
        0xA2, 0x80, 0x01, // mov [0x0180], al (marker)
        // Write 7-byte lockout trampoline to IRAM `0000:0200..0206`:
        //   E6 A0 (out 0xA0, al) + EA 00 00 FF FF (jmp far FFFF:0000)
        0xC7, 0x06, 0x00, 0x02, 0xE6, 0xA0, // mov word [0x0200], 0xA0E6
        0xC7, 0x06, 0x02, 0x02, 0xEA, 0x00, // mov word [0x0202], 0x00EA
        0xC7, 0x06, 0x04, 0x02, 0x00, 0xFF, // mov word [0x0204], 0xFF00
        0xC6, 0x06, 0x06, 0x02, 0xFF, // mov byte [0x0206], 0xFF
        0xB0, 0x01, // mov al, 0x01 (lockout bit)
        0xEA, 0x00, 0x02, 0x00, 0x00, // jmp far 0x0000:0x0200 (execute trampoline in IRAM!)
    ];
    boot[0..code.len()].copy_from_slice(code);
    boot[0x1FF0..0x1FF5].copy_from_slice(&[0xEA, 0x00, 0x00, 0x00, 0xFE]);

    m.mount_firmware(firmware_ids::WS_BOOT, boot).unwrap();
    assert!(m.bus().boot_rom_active());

    let mut fb = OwnedFramebuffer::new_single(WS_DISPLAY_MAX_WIDTH, WS_DISPLAY_MAX_HEIGHT);
    let mut audio = NullAudioSink::new();
    let input = InputFrame::neutral();
    for _ in 0..3 {
        m.run_frame(&mut FrameContext::new(&input, &mut fb, &mut audio))
            .unwrap();
    }
    assert!(
        !m.bus().boot_rom_active(),
        "boot ROM must be locked out after `$A0 |= 1`"
    );
    assert_eq!(
        m.bus().iram[0x0180],
        0x42,
        "boot ROM marker must persist into cartridge"
    );
    assert_eq!(
        m.bus().iram[smoke_addrs::DETECTED_COLOR],
        1,
        "cartridge must have booted cleanly"
    );

    // Lockout bit `$A0 bit 0` cannot be cleared by guest software
    m.bus_mut().io_write8(0xA0, 0x00);
    assert!(!m.bus().boot_rom_active());

    // `clear_firmware` unmounts BYO boot ROM and reverts to Clean-Room Direct Boot
    m.clear_firmware(firmware_ids::WS_BOOT).unwrap();
    assert!(!m.bus().boot_rom_active());
    assert_eq!(m.bus().iram[0x0180], 0x00);
}

#[test]
fn savestate_wmlt_split_run_and_zero_rom_bytes() {
    for cfg in [
        WsConfig::default(),
        WsConfig {
            model: WsModel::Mono,
            lcd_persistence: true,
            ..WsConfig::default()
        },
    ] {
        let mut m_cont = WsMachine::with_config(cfg);
        let mut m_split = WsMachine::with_config(cfg);

        let mut fb_cont = OwnedFramebuffer::new_single(WS_DISPLAY_MAX_WIDTH, WS_DISPLAY_MAX_HEIGHT);
        let mut fb_split =
            OwnedFramebuffer::new_single(WS_DISPLAY_MAX_WIDTH, WS_DISPLAY_MAX_HEIGHT);
        let mut aud_cont = CaptureAudioSink::new();
        let mut aud_split = CaptureAudioSink::new();

        let make_input = |f: u32| {
            let mut inp = InputFrame::neutral();
            if (f / 5) % 2 == 1 {
                inp.pad_buttons[0] = ws_button_bits::X2 | ws_button_bits::Y1 | ws_button_bits::A;
            }
            inp
        };

        // Run continuous 40 frames
        for f in 0..40 {
            let inp = make_input(f);
            m_cont
                .run_frame(&mut FrameContext::new(&inp, &mut fb_cont, &mut aud_cont))
                .unwrap();
        }

        // Run split: 20 frames -> save WMLT -> load into fresh machine -> 20 frames
        for f in 0..20 {
            let inp = make_input(f);
            m_split
                .run_frame(&mut FrameContext::new(&inp, &mut fb_split, &mut aud_split))
                .unwrap();
        }
        let wmlt = save_machine_state(&m_split, WS_SCHEMA_VERSION, true).unwrap();
        // Zero ROM bytes! Compressed WMLT must be far smaller than the 128 KiB ROM.
        assert!(
            wmlt.len() < 48 * 1024,
            "WMLT SaveState unexpectedly large ({} B)",
            wmlt.len()
        );

        let mut m_restored = WsMachine::with_config(cfg);
        let header = load_machine_state(
            &mut m_restored,
            &wmlt,
            WS_SCHEMA_VERSION,
            SchemaPolicy::StrictExact,
            true,
        )
        .unwrap();
        assert_eq!(header.system_id, SystemId::Ws);
        assert_eq!(header.media_fingerprint, m_restored.media_fingerprint());

        for f in 20..40 {
            let inp = make_input(f);
            m_restored
                .run_frame(&mut FrameContext::new(&inp, &mut fb_split, &mut aud_split))
                .unwrap();
        }

        assert_eq!(
            hash_fb(&fb_cont),
            hash_fb(&fb_split),
            "SaveState split-run pixel mismatch for {:?}",
            cfg.model
        );
        assert_eq!(
            aud_cont.hash_samples(),
            aud_split.hash_samples(),
            "SaveState split-run audio mismatch for {:?}",
            cfg.model
        );
    }
}

#[test]
fn dirty_page_rewind_stride1_round_trip() {
    let mut m = WsMachine::new();
    let mut rewind = RewindBuffer::new(RewindConfig {
        max_bytes: 2 * 1024 * 1024,
        stride: 1,
        schema_version: WS_SCHEMA_VERSION,
        ..RewindConfig::default()
    });
    let mut fb = OwnedFramebuffer::new_single(WS_DISPLAY_MAX_WIDTH, WS_DISPLAY_MAX_HEIGHT);
    let mut audio = CaptureAudioSink::new();

    let inputs: Vec<InputFrame> = (0..30u32)
        .map(|f| {
            let mut inp = InputFrame::neutral();
            inp.pad_buttons[0] = match f % 4 {
                0 => ws_button_bits::X2,
                1 => ws_button_bits::Y3 | ws_button_bits::A,
                2 => ws_button_bits::X4 | ws_button_bits::B,
                _ => ws_button_bits::START,
            };
            inp
        })
        .collect();

    for (f, inp) in inputs.iter().enumerate() {
        m.run_frame(&mut FrameContext::new(inp, &mut fb, &mut audio))
            .unwrap();
        rewind
            .record_machine_frame(&mut m, (f + 1) as u64, *inp)
            .unwrap();
    }
    let target_fb_hash = hash_fb(&fb);
    let target_iram = m.bus().iram.clone();

    // Rewind 10 frames back to frame 20, then replay frames 20..30 with exact inputs
    let landed = rewind.rewind_frames(10, &mut m, &mut fb).unwrap();
    assert_eq!(landed, 20);
    for inp in &inputs[20..30] {
        m.run_frame(&mut FrameContext::new(inp, &mut fb, &mut audio))
            .unwrap();
    }
    assert_eq!(hash_fb(&fb), target_fb_hash);
    assert_eq!(m.bus().iram, target_iram);
}

#[test]
fn cheats_ram_sram_and_cow_rom_patches() {
    let mut m = WsMachine::new();
    let mut engine = CheatEngine::new();
    // Region 0 IRAM write, Region 1 Cart SRAM write, and CoW ROM compare-and-replace
    engine
        .parse_and_add(SystemId::Ws, "IRAM", "0150:AB")
        .unwrap();
    engine
        .parse_and_add(SystemId::Ws, "SRAM", "SRAM:0020:2:1234")
        .unwrap();
    // Patch Bank 0 `$2000` (`'W'` = `0x57`) -> `0x58` (`'X'`)
    engine
        .parse_and_add(SystemId::Ws, "ROM", "ROM:002000:58=57")
        .unwrap();

    m.sync_cheats(engine.table());
    assert_eq!(m.bus().iram[0x0150], 0xAB);
    assert_eq!(m.bus().cart.sram[0x0020], 0x34);
    assert_eq!(m.bus().cart.sram[0x0021], 0x12);
    // ROM bank 0 (`$C2 = 0`) byte `$2000` reads patched `0x58` without mutating raw_rom!
    m.bus_mut().cart.io_write8(0xC2, 0);
    assert_eq!(m.bus().cart.read_rom_bank0(0x2000), 0x58);
    assert_eq!(m.bus().cart.raw_rom[0x2000], 0x57);
}

#[test]
fn debug_inspector_registers_disasm_memory_and_breakpoints() {
    let mut m = WsMachine::new();
    assert_eq!(m.cpu_count(), 1);
    let regs = m.read_registers(0);
    assert!(regs.iter().any(|r| r.name == "AX"));
    assert!(regs.iter().any(|r| r.name == "CS" && r.value == 0xFFFF));

    assert!(m.write_register(0, "AX", 0xBEEF));
    assert_eq!(
        m.read_registers(0)
            .iter()
            .find(|r| r.name == "AX")
            .unwrap()
            .value,
        0xBEEF
    );

    // Disassemble reset vector at CS:IP = FFFF:0000 (`JMP FAR F000:0000`)
    let dis = m.disassemble(0, 0x0000, 1);
    assert_eq!(dis.len(), 1);
    assert_eq!(dis[0].bytes[0], 0xEA);

    // Memory regions: write/read IRAM (`region 0`) and inspect IO (`region 4`)
    assert_eq!(m.memory_regions().len(), 5);
    assert_eq!(m.write_memory(0, 0x0160, &[0xDE, 0xAD]), 2);
    let mut buf = [0u8; 2];
    assert_eq!(m.read_memory(0, 0x0160, &mut buf), 2);
    assert_eq!(buf, [0xDE, 0xAD]);

    // Step instruction with DebugProbe + Execute breakpoint at `F000:0000` (`0xF0000`)
    struct CountingProbe {
        traces: usize,
        mem_ops: usize,
    }
    impl DebugProbe for CountingProbe {
        fn on_cpu_trace(&mut self, _rec: &CpuTraceRecord) {
            self.traces += 1;
        }
        fn on_memory_access(&mut self, _cpu: u8, _addr: u32, _val: u32, _write: bool) {
            self.mem_ops += 1;
        }
    }

    let bp_id = m.set_breakpoint(0, 0xF0000, BreakpointKind::Execute);
    assert_eq!(m.list_breakpoints().len(), 1);

    let mut fb = OwnedFramebuffer::new_single(WS_DISPLAY_MAX_WIDTH, WS_DISPLAY_MAX_HEIGHT);
    let mut audio = NullAudioSink::new();
    let input = InputFrame::neutral();
    let mut probe = CountingProbe {
        traces: 0,
        mem_ops: 0,
    };
    let step = m
        .step_instruction(
            &mut FrameContext::new(&input, &mut fb, &mut audio),
            Some(&mut probe),
        )
        .unwrap();
    assert_eq!(probe.traces, 1);
    assert_eq!(step.hit_breakpoint, Some(bp_id));
    assert_eq!(m.cpu().state().segs[seg::CS].selector, 0xF000);
    m.clear_breakpoint(bp_id);
    assert!(m.list_breakpoints().is_empty());

    let snap = m.inspect_video_state();
    assert_eq!(snap.layers.len(), 3);
    assert!(snap.extra_registers.iter().any(|r| r.name == "BANK_LIN"));
}

#[test]
fn irq_priority_delivers_highest_bit_first() {
    let mut m = WsMachine::new();
    let bus = m.bus_mut();
    bus.io_write8(0xB0, 0x20); // base vector 0x20
    bus.io_write8(
        0xB2,
        irq_bit::VBLANK | irq_bit::HBL_TIMER | irq_bit::LINE_CMP,
    );
    bus.raise_irq(irq_bit::LINE_CMP | irq_bit::VBLANK | irq_bit::HBL_TIMER);

    // Highest priority bit 7 (HBL_TIMER) wins first -> vector `0x27`
    assert_eq!(bus.irq_ack(), Some(0x27));
    bus.io_write8(0xB6, irq_bit::HBL_TIMER);
    // Next bit 6 (VBLANK) -> vector `0x26`
    assert_eq!(bus.irq_ack(), Some(0x26));
    bus.io_write8(0xB6, irq_bit::VBLANK);
    // Next bit 4 (LINE_CMP) -> vector `0x24`
    assert_eq!(bus.irq_ack(), Some(0x24));
    bus.io_write8(0xB6, irq_bit::LINE_CMP);
    assert_eq!(bus.irq_ack(), None);
}

#[test]
fn swancrystal_and_invalid_rom_handling() {
    let mut m = WsMachine::new();
    assert!(matches!(
        m.load_rom_bytes(&[1, 2, 3]),
        Err(CoreError::InvalidMedia(_))
    ));
    assert!(m.set_model(WsModel::SwanCrystal));
    assert_eq!(m.effective_model(), WsEffectiveModel::SwanCrystal);

    let mut fb = OwnedFramebuffer::new_single(WS_DISPLAY_MAX_WIDTH, WS_DISPLAY_MAX_HEIGHT);
    let mut audio = NullAudioSink::new();
    let input = InputFrame::neutral();
    for _ in 0..4 {
        m.run_frame(&mut FrameContext::new(&input, &mut fb, &mut audio))
            .unwrap();
    }
    assert!(fb.presented_pixels(0).is_some());
    assert_eq!(m.export_media_bytes(media_slots::CART).len(), 128 * 1024);
}

#[cfg(feature = "wasm")]
#[test]
fn wasm_abi_bridge_end_to_end() {
    use crate::WasmulatorWs;

    let mut core = WasmulatorWs::new();
    assert!(core.descriptor_json().contains("Bandai WonderSwan"));
    assert_eq!(core.input_buffer_len(), 128);
    assert_eq!(core.video_buffer_len(0), 224 * 224 * 4);

    core.set_ws_config("color", "horizontal", true, true, false, "classic");
    assert!(core.video_options_json().contains("\"model\":\"color\""));
    core.set_ws_mono_palette("amber");
    assert!(core
        .video_options_json()
        .contains("\"mono_palette\":\"amber\""));
    core.set_ws_video_options(false, true);
    assert!(core
        .video_options_json()
        .contains("\"lcd_persistence\":true"));

    let af = core.run_frame(0.5, true).unwrap();
    assert!(af > 500);
    assert_eq!(core.video_width(0), WS_DISPLAY_WIDTH);
    assert_eq!(core.video_height(0), WS_DISPLAY_HEIGHT);

    // Dynamic TATE vertical rotation via WASM ABI
    core.set_ws_orientation("vertical", true);
    core.run_frame(0.5, true).unwrap();
    assert_eq!(core.video_width(0), WS_TATE_DISPLAY_WIDTH);
    assert_eq!(core.video_height(0), WS_TATE_DISPLAY_HEIGHT);

    // Model switch & firmware clear
    core.set_ws_model("mono");
    core.run_frame(0.5, true).unwrap();
    let boot4k = vec![0x90u8; WS_BOOT_MONO_BYTES];
    core.mount_firmware(firmware_ids::WS_BOOT, &boot4k).unwrap();
    core.clear_firmware(firmware_ids::WS_BOOT).unwrap();

    // SaveState + Rewind + Export Media via WASM ABI
    core.set_rewind_config(true, 4, 1);
    core.run_frame(0.5, true).unwrap();
    core.run_frame(0.5, true).unwrap();
    let st = core.save_state(true).unwrap();
    let landed = core.rewind_frames(1).unwrap();
    assert!(landed >= 1);
    core.load_state(&st, true).unwrap();
    assert_eq!(core.export_media(media_slots::CART).len(), 128 * 1024);
}

#[test]
fn gdma_decrement_and_sdma_ch2_voice_and_hold_repeat() {
    let mut m = WsMachine::new();
    let bus = m.bus_mut();
    bus.io_write8(0x60, 0x80); // unlock 64 KiB IRAM

    // Write 4 bytes at IRAM `$0200..$0203`: `[0x11, 0x22, 0x33, 0x44]`
    bus.write_iram_raw(0x0200, 0x11);
    bus.write_iram_raw(0x0201, 0x22);
    bus.write_iram_raw(0x0202, 0x33);
    bus.write_iram_raw(0x0203, 0x44);

    // GDMA decrement mode (`$48 = 0xC0`): copy 4 bytes backwards from `$00202` -> `$00302`
    bus.io_write16(0x40, 0x0202);
    bus.io_write8(0x42, 0x00);
    bus.io_write16(0x44, 0x0302);
    bus.io_write16(0x46, 4);
    bus.io_write8(0x48, 0xC0);
    assert_eq!(&bus.iram[0x0300..0x0304], &[0x11, 0x22, 0x33, 0x44]);
    assert!(bus.pending_gdma_cycles >= 7);

    // SDMA targeting Ch2 Direct Voice (`$52 bit 4 = 0`), 24 kHz (`rate=3` -> 128 cycles/byte), one-shot
    bus.io_write16(0x4A, 0x0200);
    bus.io_write8(0x4C, 0x00);
    bus.io_write16(0x4E, 2);
    bus.io_write8(0x50, 0x00);
    bus.io_write8(0x52, 0x83); // Enable + 24 kHz + Ch2 Voice + one-shot
    bus.tick_audio_and_rtc(64);
    assert_eq!(bus.apu.vol[1], 0x11);
    bus.tick_audio_and_rtc(128);
    assert_eq!(bus.apu.vol[1], 0x22);
    assert_eq!(bus.sdma_ctrl & 0x80, 0, "one-shot SDMA must stop at len==0");

    // SDMA Hold mode (`$52 bit 2 = 1`) outputs 0 without consuming length
    bus.io_write16(0x4A, 0x0200);
    bus.io_write16(0x4E, 2);
    bus.io_write8(0x52, 0x8F); // Enable + loop + hold + 24 kHz
    bus.tick_audio_and_rtc(128);
    assert_eq!(bus.apu.vol[1], 0x00);
    assert_eq!(bus.sdma_len, 2);
}

#[test]
fn serial_loopback_and_timers_oneshot_vs_repeat() {
    let mut m = WsMachine::new();
    let bus = m.bus_mut();

    // Serial loopback (`$B3 bit 7 = 1`)
    bus.io_write8(0xB3, 0x80);
    bus.io_write8(0xB1, 0x5A);
    assert_eq!(bus.io_read8(0xB3) & 0x05, 0x05);
    assert_ne!(bus.int_status & irq_bit::SERIAL_RX, 0);
    assert_eq!(bus.io_read8(0xB1), 0x5A);
    assert_eq!(bus.int_status & irq_bit::SERIAL_RX, 0);
    assert_eq!(m.serial_output(), &[0x5A]);

    // VBlank one-shot timer (`$A2 = 0x04`, freq = 2) fires once then stays 0
    let bus = m.bus_mut();
    bus.io_write16(0xA6, 2);
    bus.io_write8(0xA2, 0x04);
    bus.io_write8(0xB6, 0xFF);
    bus.tick_vblank_timer();
    assert_eq!(bus.int_status & irq_bit::VBL_TIMER, 0);
    bus.tick_vblank_timer();
    assert_ne!(bus.int_status & irq_bit::VBL_TIMER, 0);
    assert_eq!(bus.vbl_timer_cnt, 0);
    bus.io_write8(0xB6, irq_bit::VBL_TIMER);
    bus.tick_vblank_timer();
    assert_eq!(bus.int_status & irq_bit::VBL_TIMER, 0);

    // HBlank repeat timer (`$A2 = 0x03`, freq = 2) reloads automatically
    bus.io_write16(0xA4, 2);
    bus.io_write8(0xA2, 0x03);
    bus.tick_hblank_timer();
    bus.tick_hblank_timer();
    assert_ne!(bus.int_status & irq_bit::HBL_TIMER, 0);
    assert_eq!(bus.hbl_timer_cnt, 2);
}

#[test]
fn ppu_32_sprite_cap_and_sprite_window_clipping() {
    let mut ppu = WsPpu::new();
    let mut iram = [0u8; 65536];
    let cfg = WsConfig {
        lcd_color_correction: false,
        lcd_persistence: false,
        ..WsConfig::default()
    };

    // Pal 8 (spr pal 0) color 1 = Red (0x0F00), Pal 9 (spr pal 1) color 1 = Green (0x00F0)
    iram[0xFE00 + 8 * 32 + 2..0xFE00 + 8 * 32 + 4].copy_from_slice(&0x0F00u16.to_le_bytes());
    iram[0xFE00 + 9 * 32 + 2..0xFE00 + 9 * 32 + 4].copy_from_slice(&0x00F0u16.to_le_bytes());

    // 4bpp packed tile 1 at `$4000 + 32`: all pixels color 1 (`0x11`)
    iram[0x4020..0x4040].fill(0x11);

    // Place 33 sprites on scanline y=0: sprites 0..32 at x = i*4 (red), sprite 32 (33rd!) at x=200 (green)
    for i in 0..32usize {
        let base = 0x0800 + i * 4;
        // tile 1, spr pal 0, inside spr window (bit 12 = 0)
        iram[base..base + 4].copy_from_slice(&[0x01, 0x00, 0x00, (i * 4) as u8]);
    }
    let s32 = 0x0800 + 32 * 4;
    // tile 1, spr pal 1 (0x0200)
    iram[s32..s32 + 4].copy_from_slice(&[0x01, 0x02, 0x00, 200]);

    ppu.spr_base = 0x04;
    ppu.spr_count = 33;
    ppu.spr_win_x1 = 0;
    ppu.spr_win_y1 = 0;
    ppu.spr_win_x2 = 15;
    ppu.spr_win_y2 = 7;
    ppu.disp_ctrl = 0x0C; // Sprites + Sprite Window enabled

    ppu.render_scanline(0, &iram, 0xE0, WsEffectiveModel::Color, cfg);
    // Sprite 0 at x=0 (inside window 0..=15) -> Red!
    assert_eq!(&ppu.framebuffer[0..4], &[0xFF, 0x00, 0x00, 0xFF]);
    // Sprite 6 at x=24 (outside window 0..=15, clip_outside==false) -> clipped to backdrop Black!
    assert_eq!(
        &ppu.framebuffer[24 * 4..24 * 4 + 4],
        &[0x00, 0x00, 0x00, 0xFF]
    );
    // 33rd sprite at x=200 must be dropped by 32 sprites/scanline limit even with window off!
    ppu.disp_ctrl = 0x04;
    ppu.render_scanline(0, &iram, 0xE0, WsEffectiveModel::Color, cfg);
    assert_eq!(
        &ppu.framebuffer[200 * 4..200 * 4 + 4],
        &[0x00, 0x00, 0x00, 0xFF],
        "33rd sprite on scanline must be dropped"
    );
}

#[test]
fn smoke_movie_all_11_buttons_120f_determinism() {
    // Mirrors `tests/suites/ws.toml [determinism]` & `tests/movies/ws-smoke.wmov.jsonl` (120 frames).
    let movie_pad0 = |frame: usize| -> u32 {
        match frame / 10 {
            1 => 1024,  // START
            2 => 257,   // X1 + A
            3 => 514,   // X2 + B
            4 => 260,   // X3 + A
            5 => 520,   // X4 + B
            6 => 272,   // Y1 + A
            7 => 544,   // Y2 + B
            8 => 832,   // Y3 + A + B
            9 => 130,   // X2 + Y4
            10 => 1297, // X1 + Y1 + A + START
            _ => 0,
        }
    };

    let mut m1 = WsMachine::with_config(WsConfig {
        model: WsModel::Color,
        orientation: WsOrientation::Horizontal,
        auto_rotate_controls: true,
        lcd_color_correction: true,
        lcd_persistence: false,
        mono_palette: WsMonoPalette::Classic,
    });
    let mut m2 = WsMachine::with_config(m1.config());
    let mut fb1 = OwnedFramebuffer::new_single(WS_DISPLAY_MAX_WIDTH, WS_DISPLAY_MAX_HEIGHT);
    let mut fb2 = OwnedFramebuffer::new_single(WS_DISPLAY_MAX_WIDTH, WS_DISPLAY_MAX_HEIGHT);
    let mut a1 = CaptureAudioSink::new();
    let mut a2 = CaptureAudioSink::new();

    let mut split_state = Vec::new();
    for f in 0..120 {
        let mut inp = InputFrame::neutral();
        inp.pad_buttons[0] = movie_pad0(f);
        m1.run_frame(&mut FrameContext::new(&inp, &mut fb1, &mut a1))
            .unwrap();
        if f < 60 {
            m2.run_frame(&mut FrameContext::new(&inp, &mut fb2, &mut a2))
                .unwrap();
            if f == 59 {
                split_state = save_machine_state(&m2, WS_SCHEMA_VERSION, true).unwrap();
                load_machine_state(
                    &mut m2,
                    &split_state,
                    WS_SCHEMA_VERSION,
                    SchemaPolicy::StrictExact,
                    true,
                )
                .unwrap();
            }
        } else {
            m2.run_frame(&mut FrameContext::new(&inp, &mut fb2, &mut a2))
                .unwrap();
        }
    }
    assert!(!split_state.is_empty());
    assert_eq!(hash_fb(&fb1), hash_fb(&fb2));
    assert_eq!(a1.hash_samples(), a2.hash_samples());
}
