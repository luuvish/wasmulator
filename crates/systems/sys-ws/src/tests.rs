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
    assert_eq!(rotate_ws_input_bits(b::X1, true, true), b::Y2);
    assert_eq!(rotate_ws_input_bits(b::X2, true, true), b::Y3);
    assert_eq!(rotate_ws_input_bits(b::X3, true, true), b::Y4);
    assert_eq!(rotate_ws_input_bits(b::X4, true, true), b::Y1);
    assert_eq!(rotate_ws_input_bits(b::Y1, true, true), b::X2);
    assert_eq!(rotate_ws_input_bits(b::Y2, true, true), b::X3);
    assert_eq!(rotate_ws_input_bits(b::Y3, true, true), b::X4);
    assert_eq!(rotate_ws_input_bits(b::Y4, true, true), b::X1);

    // Action buttons A/B/START + higher bits preserved verbatim
    let actions = b::A | b::B | b::START | (1 << 20);
    assert_eq!(rotate_ws_input_bits(actions, true, true), actions);
    assert_eq!(
        rotate_ws_input_bits(b::X1 | b::A | b::START, true, true),
        b::Y2 | b::A | b::START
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

    // Press raw X1 (Up): under 90° CCW Vertical + auto_rotate_controls, guest sees Y2 (`0x02` on `$B5` row `$10`)!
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
        0x02,
        "X1 must rotate 90° CCW to Y2"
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
    ppu.disp_ctrl = 0x27; // Scr1 + Scr2 + Sprites + Scr2Win inside (bit 5=1, bit 4=0)
    ppu.latch_oam(&iram, 0xC0, WsEffectiveModel::Color);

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

    // Flip Screen 2 Window to OUTSIDE mode (`disp_ctrl bit 5=1, bit 4=1` -> `0x37`): now x=12 reveals Sprite 0 Blue!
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

    // Hyper Voice Stereo signed 8-bit full scale (`scale_mode = 3` -> `$6A = 0x8C`, stereo `$6B = 0x00`)
    // Real WSC sample input is `$68/$69`; `$95` is `SND_TEST`.
    bus.io_write8(0x6A, 0x8C);
    bus.io_write8(0x6B, 0x00);
    bus.io_write8(0x68, 0x40); // Left = +0x4000
    bus.io_write8(0x69, 0xC0); // Right = -0x4000
    assert_eq!(bus.apu.hyper_out_l, 0x4000);
    assert_eq!(bus.apu.hyper_out_r, -0x4000);
    bus.io_write8(0x95, 0x5A);
    assert_eq!(bus.io_read8(0x95), 0x5A);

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

    // Write `0xCAFE` to word 0x05 (`WRITE = 0x0140 | 0x05`, strobe `0x20`)
    eep.write_data_lo(0xFE);
    eep.write_data_hi(0xCA);
    eep.write_cmd_lo(0x45);
    eep.write_cmd_hi(0x01);
    eep.write_ctrl(0x20);

    // Read word 0x05 (`READ = 0x0180 | 0x05`, strobe `0x10`)
    eep.write_data_lo(0);
    eep.write_data_hi(0);
    eep.write_cmd_lo(0x85);
    eep.write_cmd_hi(0x01);
    eep.write_ctrl(0x10);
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
    eep.write_ctrl(0x20);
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
    ext.write_ctrl(0x20);
    assert_eq!(ext.read_word(0x3FF), 0x1234);

    // 3. Seiko S-3511A RTC deterministic ticking + alarm IRQ
    let mut rtc = SeikoS3511aRtc::new(true);
    // Write status = 24h (`0x40`) + INT1AE alarm IRQ enable (`0x20`) = `0x60`
    rtc.write_ctrl(0x12);
    rtc.write_data(0x60);
    // Set datetime: 2026-12-31 23:59:59 (BCD)
    rtc.write_ctrl(0x14);
    for &b in &[0x26, 0x12, 0x31, 0x04, 0x23, 0x59, 0x59] {
        rtc.write_data(b);
    }
    // Set INT1 Alarm (`0x18`) 00:00
    rtc.write_ctrl(0x18);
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

    // Serial loopback (`$B3 bit 7 = 1`): level-triggered SERIAL_TX & SERIAL_RX reflected live in `$B4`
    bus.io_write8(0xB3, 0x80);
    assert_ne!(bus.io_read8(0xB4) & irq_bit::SERIAL_TX, 0);
    bus.io_write8(0xB1, 0x5A);
    assert_eq!(bus.io_read8(0xB3) & 0x05, 0x05);
    assert_ne!(bus.io_read8(0xB4) & irq_bit::SERIAL_RX, 0);
    assert_eq!(bus.io_read8(0xB1), 0x5A);
    assert_eq!(bus.io_read8(0xB4) & irq_bit::SERIAL_RX, 0);
    assert_eq!(m.serial_output(), &[0x5A]);

    // VBlank one-shot timer (`$A2 = 0x04`, freq = 2) fires once then stays 0 (must be enabled in `$B2`)
    let bus = m.bus_mut();
    bus.io_write8(0xB2, irq_bit::VBL_TIMER | irq_bit::HBL_TIMER);
    bus.io_write16(0xA6, 2);
    bus.io_write8(0xA2, 0x04);
    bus.io_write8(0xB6, 0xFF);
    bus.tick_vblank_timer();
    assert_eq!(bus.io_read8(0xB4) & irq_bit::VBL_TIMER, 0);
    bus.tick_vblank_timer();
    assert_ne!(bus.io_read8(0xB4) & irq_bit::VBL_TIMER, 0);
    assert_eq!(bus.vbl_timer_cnt, 0);
    bus.io_write8(0xB6, irq_bit::VBL_TIMER);
    bus.tick_vblank_timer();
    assert_eq!(bus.io_read8(0xB4) & irq_bit::VBL_TIMER, 0);

    // HBlank repeat timer (`$A2 = 0x03`, freq = 2) reloads automatically
    bus.io_write16(0xA4, 2);
    bus.io_write8(0xA2, 0x03);
    bus.tick_hblank_timer();
    bus.tick_hblank_timer();
    assert_ne!(bus.io_read8(0xB4) & irq_bit::HBL_TIMER, 0);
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
        // tile 1, spr pal 0, draw INSIDE spr window (attr bit 12 = 1 -> high byte 0x10)
        iram[base..base + 4].copy_from_slice(&[0x01, 0x10, 0x00, (i * 4) as u8]);
    }
    let s32 = 0x0800 + 32 * 4;
    // tile 1, spr pal 1 (0x0200), draw INSIDE spr window (`0x1200`)
    iram[s32..s32 + 4].copy_from_slice(&[0x01, 0x12, 0x00, 200]);

    ppu.spr_base = 0x04;
    ppu.spr_count = 33;
    ppu.spr_win_x1 = 0;
    ppu.spr_win_y1 = 0;
    ppu.spr_win_x2 = 15;
    ppu.spr_win_y2 = 7;
    ppu.disp_ctrl = 0x0C; // Sprites + Sprite Window enabled
    ppu.latch_oam(&iram, 0xE0, WsEffectiveModel::Color);

    ppu.render_scanline(0, &iram, 0xE0, WsEffectiveModel::Color, cfg);
    // Sprite 0 at x=0 (inside window 0..=15, attr bit 12 == 1) -> Red!
    assert_eq!(&ppu.framebuffer[0..4], &[0xFF, 0x00, 0x00, 0xFF]);
    // Sprite 6 at x=24 (outside window 0..=15, draw_inside==true) -> clipped to backdrop Black!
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

// =============================================================================
// Phase 18 Real-Hardware QA Regression Tests (P0-1..P0-8, P1-1..P1-7, P2, P3, #634 P1-4)
// =============================================================================

#[test]
fn p0_1_disp_ctrl_screen2_window_bits_4_and_5() {
    let mut ppu = WsPpu::new();
    let mut iram = [0u8; 65536];
    let cfg = WsConfig {
        lcd_color_correction: false,
        lcd_persistence: false,
        ..WsConfig::default()
    };

    // Pal 0 col 1 = Red (Scr1), Pal 1 col 1 = Green (Scr2)
    iram[0xFE00 + 2..0xFE00 + 4].copy_from_slice(&0x0F00u16.to_le_bytes());
    iram[0xFE00 + 32 + 2..0xFE00 + 32 + 4].copy_from_slice(&0x00F0u16.to_le_bytes());
    iram[0x4020..0x4040].fill(0x11); // 4bpp packed tile 1 = color 1 everywhere

    for i in 0..32 {
        iram[0x1000 + i * 2..0x1000 + i * 2 + 2].copy_from_slice(&0x0001u16.to_le_bytes());
        iram[0x1800 + i * 2..0x1800 + i * 2 + 2].copy_from_slice(&0x0201u16.to_le_bytes());
    }
    ppu.map_base = 0x32;
    ppu.scr2_win_x1 = 16;
    ppu.scr2_win_y1 = 0;
    ppu.scr2_win_x2 = 31;
    ppu.scr2_win_y2 = 7;

    // Bit 4 alone (`0x13` -> bits 5..4 = `01`): Screen 2 Window MUST BE DISABLED -> Green everywhere!
    ppu.disp_ctrl = 0x13;
    ppu.render_scanline(0, &iram, 0xE0, WsEffectiveModel::Color, cfg);
    assert_eq!(
        &ppu.framebuffer[4 * 4..4 * 4 + 4],
        &[0x00, 0xFF, 0x00, 0xFF]
    );
    assert_eq!(
        &ppu.framebuffer[20 * 4..20 * 4 + 4],
        &[0x00, 0xFF, 0x00, 0xFF]
    );

    // Bit 5 alone (`0x23` -> bits 5..4 = `10`): Screen 2 Window INSIDE -> Red outside, Green inside!
    ppu.disp_ctrl = 0x23;
    ppu.render_scanline(0, &iram, 0xE0, WsEffectiveModel::Color, cfg);
    assert_eq!(
        &ppu.framebuffer[4 * 4..4 * 4 + 4],
        &[0xFF, 0x00, 0x00, 0xFF]
    );
    assert_eq!(
        &ppu.framebuffer[20 * 4..20 * 4 + 4],
        &[0x00, 0xFF, 0x00, 0xFF]
    );

    // Bits 5+4 (`0x33` -> bits 5..4 = `11`): Screen 2 Window OUTSIDE -> Green outside, Red inside!
    ppu.disp_ctrl = 0x33;
    ppu.render_scanline(0, &iram, 0xE0, WsEffectiveModel::Color, cfg);
    assert_eq!(
        &ppu.framebuffer[4 * 4..4 * 4 + 4],
        &[0x00, 0xFF, 0x00, 0xFF]
    );
    assert_eq!(
        &ppu.framebuffer[20 * 4..20 * 4 + 4],
        &[0xFF, 0x00, 0x00, 0xFF]
    );
}

#[test]
fn p0_2_sprite_window_attr_bit12_polarity() {
    let mut ppu = WsPpu::new();
    let mut iram = [0u8; 65536];
    let cfg = WsConfig {
        lcd_color_correction: false,
        lcd_persistence: false,
        ..WsConfig::default()
    };

    // Pal 8 (spr pal 0) col 1 = Red, Pal 9 (spr pal 1) col 1 = Blue
    iram[0xFE00 + 8 * 32 + 2..0xFE00 + 8 * 32 + 4].copy_from_slice(&0x0F00u16.to_le_bytes());
    iram[0xFE00 + 9 * 32 + 2..0xFE00 + 9 * 32 + 4].copy_from_slice(&0x000Fu16.to_le_bytes());
    iram[0x4020..0x4040].fill(0x11);

    // Sprite window covers x=16..=31
    ppu.spr_win_x1 = 16;
    ppu.spr_win_y1 = 0;
    ppu.spr_win_x2 = 31;
    ppu.spr_win_y2 = 7;
    ppu.spr_base = 0x04;
    ppu.spr_count = 4;
    ppu.disp_ctrl = 0x0C; // Sprites + Sprite Window

    // Sprite 0: attr bit 12 = 0 (draw OUTSIDE), at x=16 (inside window) -> MUST BE CLIPPED!
    iram[0x0800..0x0804].copy_from_slice(&[0x01, 0x00, 0x00, 16]);
    // Sprite 1: attr bit 12 = 0 (draw OUTSIDE), at x=40 (outside window) -> MUST BE VISIBLE (Red)!
    iram[0x0804..0x0808].copy_from_slice(&[0x01, 0x00, 0x00, 40]);
    // Sprite 2: attr bit 12 = 1 (draw INSIDE), pal 1 (Blue), at x=24 (inside window) -> MUST BE VISIBLE (Blue)!
    iram[0x0808..0x080C].copy_from_slice(&[0x01, 0x12, 0x00, 24]);
    // Sprite 3: attr bit 12 = 1 (draw INSIDE), pal 1 (Blue), at x=56 (outside window) -> MUST BE CLIPPED!
    iram[0x080C..0x0810].copy_from_slice(&[0x01, 0x12, 0x00, 56]);

    ppu.latch_oam(&iram, 0xE0, WsEffectiveModel::Color);
    ppu.render_scanline(0, &iram, 0xE0, WsEffectiveModel::Color, cfg);

    assert_eq!(
        &ppu.framebuffer[16 * 4..16 * 4 + 4],
        &[0x00, 0x00, 0x00, 0xFF],
        "bit 12 = 0 must be clipped inside Sprite Window"
    );
    assert_eq!(
        &ppu.framebuffer[40 * 4..40 * 4 + 4],
        &[0xFF, 0x00, 0x00, 0xFF],
        "bit 12 = 0 must draw outside Sprite Window"
    );
    assert_eq!(
        &ppu.framebuffer[24 * 4..24 * 4 + 4],
        &[0x00, 0x00, 0xFF, 0xFF],
        "bit 12 = 1 must draw inside Sprite Window"
    );
    assert_eq!(
        &ppu.framebuffer[56 * 4..56 * 4 + 4],
        &[0x00, 0x00, 0x00, 0xFF],
        "bit 12 = 1 must be clipped outside Sprite Window"
    );
}

#[test]
fn p0_3_oam_latched_at_scanline_142_survives_midframe_iram_wipe() {
    let mut m = WsMachine::with_config(WsConfig {
        lcd_color_correction: false,
        lcd_persistence: false,
        ..WsConfig::default()
    });
    // Build minimal halting ROM (infinite HLT loop at F000:0000)
    let mut rom = vec![0x90u8; 64 * 1024];
    rom[0..3].copy_from_slice(&[0xF4, 0xEB, 0xFD]); // hlt; jmp $-2
    let f = rom.len() - 16;
    rom[f..f + 5].copy_from_slice(&[0xEA, 0x00, 0x00, 0x00, 0xF0]);
    rom[f + 7] = 0x01; // Color
    m.load_rom_bytes(&rom).unwrap();

    // Configure Color 4bpp packed + 1 Red sprite at (x=10, y=10)
    let bus = m.bus_mut();
    bus.io_write8(0x60, 0xE0);
    bus.write_iram_raw(0xFE00 + 8 * 32 + 2, 0x00);
    bus.write_iram_raw(0xFE00 + 8 * 32 + 3, 0x0F); // Red 0x0F00
    for i in 0..32 {
        bus.write_iram_raw(0x4020 + i, 0x11);
    }
    bus.write_iram_raw(0x0800, 0x01); // tile 1
    bus.write_iram_raw(0x0801, 0x00);
    bus.write_iram_raw(0x0802, 10); // Y=10
    bus.write_iram_raw(0x0803, 10); // X=10
    bus.io_write8(0x04, 0x04); // SPR_BASE = $0800
    bus.io_write8(0x06, 1); // SPR_COUNT = 1
    bus.io_write8(0x00, 0x04); // Sprites enabled
    bus.io_write8(0x14, 0x01); // LCD on

    let mut fb = OwnedFramebuffer::new_single(WS_DISPLAY_MAX_WIDTH, WS_DISPLAY_MAX_HEIGHT);
    let mut audio = NullAudioSink::new();
    let input = InputFrame::neutral();

    // Frame 0 latches OAM at scanline 142
    m.run_frame(&mut FrameContext::new(&input, &mut fb, &mut audio))
        .unwrap();
    assert_eq!(m.bus().ppu.oam_latch_count, 1);

    // Wipe IRAM sprite table completely BEFORE Frame 1 renders line 10!
    for i in 0..4 {
        m.bus_mut().write_iram_raw(0x0800 + i, 0x00);
    }
    m.bus_mut().io_write8(0x06, 0);

    // Frame 1 MUST STILL render the latched sprite at (10, 10) before re-latching at line 142!
    m.run_frame(&mut FrameContext::new(&input, &mut fb, &mut audio))
        .unwrap();
    let px = fb.presented_pixels(0).unwrap();
    let off = (10 * 224 + 10) * 4;
    assert_eq!(
        &px[off..off + 4],
        &[0xFF, 0x00, 0x00, 0xFF],
        "latched OAM must render through active display even if IRAM sprite table is wiped"
    );

    // Frame 2 now sees the empty OAM latched at Frame 1's line 142
    m.run_frame(&mut FrameContext::new(&input, &mut fb, &mut audio))
        .unwrap();
    let px2 = fb.presented_pixels(0).unwrap();
    assert_eq!(&px2[off..off + 4], &[0x00, 0x00, 0x00, 0xFF]);
}

#[test]
fn p0_5_ch2_direct_pcm_voice_volume_bits_and_scale() {
    let measure = |voice_ctrl: u8| -> (f32, f32) {
        let mut apu = crate::apu::WsApu::new();
        let iram = [0u8; 65536];
        apu.io_write8(0x90, 0x22, true); // Ch2 enabled + Ch2 Voice mode
        apu.io_write8(0x91, 0x88, true); // Headphones enabled
        apu.io_write8(0x89, 0xFF, true); // PCM = +127 (0xFF - 128)
        apu.io_write8(0x94, voice_ctrl, true);
        for _ in 0..64 {
            apu.step_64_cycles(&iram, true, true);
        }
        let mut sink = CaptureAudioSink::new();
        apu.flush_audio(&mut sink, 0.5);
        // Sample near middle to avoid resampler startup transient
        let mid = (sink.samples.len() / 2) & !1;
        (sink.samples[mid], sink.samples[mid + 1])
    };

    // Bit 0 = Right FULL, Bit 1 = Right HALF; Bit 2 = Left FULL, Bit 3 = Left HALF
    let (l_rfull, r_full) = measure(0x01);
    let (l_rhalf, r_half) = measure(0x02);
    let (l_full, r_lfull) = measure(0x04);
    let (l_half, r_lhalf) = measure(0x08);
    let (_, r_both) = measure(0x03); // Full overrides Half!

    assert!(l_rfull.abs() < 1e-4 && r_full > 0.15);
    assert!(l_rhalf.abs() < 1e-4 && r_half > 0.07);
    assert!(
        r_full > r_half * 1.8 && r_full < r_half * 2.2,
        "Right FULL ({r_full}) must be 2x Right HALF ({r_half})"
    );
    assert!(r_lfull.abs() < 1e-4 && l_full > 0.15);
    assert!(r_lhalf.abs() < 1e-4 && l_half > 0.07);
    assert!(
        l_full > l_half * 1.8 && l_full < l_half * 2.2,
        "Left FULL ({l_full}) must be 2x Left HALF ({l_half})"
    );
    assert!(
        (r_both - r_full).abs() < 1e-3,
        "FULL bit must override HALF bit"
    );
}

#[test]
fn p0_6_hyper_voice_ports_64_6b_95_modes_and_headphone_gating() {
    let mut m = WsMachine::new();
    let bus = m.bus_mut();

    // 1. Direct R/W `$64..$67` signed 16-bit L/R outputs
    bus.io_write16(0x64, 0x1234);
    bus.io_write16(0x66, 0xCAFE);
    assert_eq!(bus.io_read16(0x64), 0x1234);
    assert_eq!(bus.io_read16(0x66), 0xCAFE);
    assert_eq!(bus.io_read8(0x68), 0x00);
    assert_eq!(bus.io_read8(0x69), 0x00);

    // 2. `$95` is `SND_TEST`, NOT Hyper Voice input
    bus.io_write8(0x6A, 0x88); // enable + signed 8-bit (mode 2)
    bus.io_write8(0x6B, 0x01); // reset toggle & clear L/R
    assert_eq!(bus.apu.hyper_out_l, 0);
    assert_eq!(bus.apu.hyper_out_r, 0);
    bus.io_write8(0x95, 0x7F);
    assert_eq!(bus.io_read8(0x95), 0x7F);
    assert_eq!(bus.apu.hyper_out_l, 0, "$95 must not push Hyper Voice");

    // 3. All 4 8-bit scaling modes via `$68/$69` and `$6B` bits 2..1 channel modes
    // Mode 0: unsigned centered + shift=1 (`$6A = 0x81`), `$6B = 0x06` (bits 2..1 = 3 -> both L+R)
    bus.io_write8(0x6A, 0x81);
    bus.io_write8(0x6B, 0x06);
    bus.io_write8(0x68, 0x00); // (-128 << 8) >> 1 = -16384
    assert_eq!(bus.apu.hyper_out_l, -16384);
    assert_eq!(bus.apu.hyper_out_r, -16384);

    // Mode 1: unsigned negated + shift=0 (`$6A = 0x84`), `$6B = 0x02` (Left mono only)
    bus.io_write8(0x6A, 0x84);
    bus.io_write8(0x6B, 0x02);
    bus.io_write8(0x68, 0x00); // -(-32768) clamped = +32767
    assert_eq!(bus.apu.hyper_out_l, 32767);
    assert_eq!(bus.apu.hyper_out_r, 0);

    // Mode 2: signed 8-bit + shift=2 (`$6A = 0x8A`), `$6B = 0x04` (Right mono only)
    bus.io_write8(0x6A, 0x8A);
    bus.io_write8(0x6B, 0x04);
    bus.io_write8(0x69, 0x40); // (0x4000) >> 2 = 0x1000
    assert_eq!(bus.apu.hyper_out_l, 0);
    assert_eq!(bus.apu.hyper_out_r, 0x1000);

    // Mode 3: signed 8-bit NO shift (`$6A = 0x8F` -> vol_shift=3 ignored!), `$6B = 0x00` (stereo)
    bus.io_write8(0x6A, 0x8F);
    bus.io_write8(0x6B, 0x01); // reset toggle + stereo mode 0
    bus.io_write8(0x68, 0x40); // Left = +0x4000 (not shifted!)
    bus.io_write8(0x69, 0xC0); // Right = -0x4000 (not shifted!)
    assert_eq!(bus.apu.hyper_out_l, 0x4000);
    assert_eq!(bus.apu.hyper_out_r, -0x4000);

    // 4. Works on WSC hardware even in mono-compat display mode (`$60 bit 7 == 0`),
    //    and is HEADPHONE-ONLY (`$91 bit 3 == 1` audible, `$91 bit 3 == 0` silent)!
    bus.io_write8(0x60, 0x00); // Mono-compat display mode on Color HW
    bus.io_write8(0x90, 0x00); // Mute all 4 wavetable channels
    bus.io_write8(0x91, 0x81); // Speaker ON, Headphones OFF
    bus.tick_audio_and_rtc(64 * 64);
    let mut sink_spk = CaptureAudioSink::new();
    bus.apu.flush_audio(&mut sink_spk, 0.5);
    let peak_spk = sink_spk.samples.iter().fold(0.0f32, |a, &s| a.max(s.abs()));
    assert!(
        peak_spk < 1e-4,
        "Hyper Voice must be silent when headphones disabled (peak={peak_spk})"
    );

    bus.io_write8(0x91, 0x88); // Headphones ON (still in `$60 = 0x00` mono-compat mode!)
    bus.tick_audio_and_rtc(64 * 64);
    let mut sink_hp = CaptureAudioSink::new();
    bus.apu.flush_audio(&mut sink_hp, 0.5);
    let peak_hp = sink_hp.samples.iter().fold(0.0f32, |a, &s| a.max(s.abs()));
    assert!(
        peak_hp > 0.15,
        "Hyper Voice must play on Color HW in mono-compat display mode with headphones (peak={peak_hp})"
    );
}

#[test]
fn p0_7_seiko_s3511a_rtc_commands_int1ae_power_and_24h_pm_bit() {
    let mut rtc = SeikoS3511aRtc::new(true);

    // 1. POWER bit 7 (`0x80`) set initially and cleared on first status read (`0x13`)
    rtc.write_ctrl(0x13);
    let st1 = rtc.read_data();
    assert_ne!(st1 & 0x80, 0, "POWER bit 7 must be set on cold start");
    rtc.write_ctrl(0x13);
    let st2 = rtc.read_data();
    assert_eq!(st2 & 0x80, 0, "POWER bit 7 must clear after status read");

    // 2. Write 7-byte Date/Time: 2026-06-15 15:30:45 (PM in 24h mode)
    rtc.write_ctrl(0x12);
    rtc.write_data(0x40); // 24h mode, INT1AE=0
    rtc.write_ctrl(0x14);
    for &b in &[0x26, 0x06, 0x15, 0x01, 0x15, 0x30, 0x45] {
        rtc.write_data(b);
    }

    // Read 3-byte Time-Only (`0x17`): 15:30:45 in 24h mode MUST set PM bit 7 (`0x80 | 0x15 = 0x95`)!
    rtc.write_ctrl(0x17);
    assert_eq!(
        [rtc.read_data(), rtc.read_data(), rtc.read_data()],
        [0x95, 0x30, 0x45]
    );

    // Write 3-byte Time-Only (`0x16`): 23:59:59 leaves date (2026-06-15) untouched!
    rtc.write_ctrl(0x16);
    rtc.write_data(0xA3); // 23 with PM bit
    rtc.write_data(0x59);
    rtc.write_data(0x59);
    assert_eq!((rtc.year, rtc.month, rtc.day), (26, 6, 15));
    assert_eq!((rtc.hour, rtc.minute, rtc.second), (23, 59, 59));

    // 3. Alarm (`0x18`/`0x19`): must NOT fire when only bit 1 (`0x02`) is written; MUST fire on INT1AE (`0x20`)!
    rtc.write_ctrl(0x18);
    rtc.write_data(0x00); // 00:00
    rtc.write_data(0x00);
    rtc.write_ctrl(0x19);
    assert_eq!([rtc.read_data(), rtc.read_data()], [0x00, 0x00]);

    rtc.write_ctrl(0x12);
    rtc.write_data(0x42); // old bogus bit 1 -> masked out, INT1AE=0!
    assert!(!rtc.tick_cycles(WS_MASTER_CLOCK_HZ));
    assert!(!rtc.alarm_irq_pending);

    // Now set time 13:59:59, alarm 14:00, enable INT1AE (`0x60`)
    rtc.write_ctrl(0x12);
    rtc.write_data(0x60);
    rtc.write_ctrl(0x16);
    rtc.write_data(0x13);
    rtc.write_data(0x59);
    rtc.write_data(0x59);
    rtc.write_ctrl(0x18);
    rtc.write_data(0x94); // 14:00
    rtc.write_data(0x00);
    assert!(rtc.tick_cycles(WS_MASTER_CLOCK_HZ));
    assert!(rtc.alarm_irq_pending);

    // INT1FE (`0x08`) makes `0x18`/`0x19` 1-byte `int_ctrl`
    rtc.write_ctrl(0x12);
    rtc.write_data(0x48); // 24h + INT1FE (also clears INT1AE -> clears alarm_irq_pending)
    assert!(!rtc.alarm_irq_pending);
    rtc.write_ctrl(0x18);
    rtc.write_data(0x07);
    rtc.write_ctrl(0x19);
    assert_eq!(rtc.read_data(), 0x07);
}

#[test]
fn p0_8_irq_controller_level_vs_edge_and_disabled_latching() {
    let mut m = WsMachine::new();
    let bus = m.bus_mut();
    bus.io_write8(0xB0, 0x20);
    bus.io_write8(0xB2, 0x00); // all IRQs disabled
    bus.io_write8(0xB6, 0xFF);

    // 1. Edge-triggered IRQ while disabled in `$B2` must NOT latch into `$B4`
    bus.raise_irq(irq_bit::VBLANK);
    assert_eq!(bus.io_read8(0xB4) & irq_bit::VBLANK, 0);

    // Enable VBLANK in `$B2`, raise it -> latches; then disable `$B2` -> latch persists until `$B6`!
    bus.io_write8(0xB2, irq_bit::VBLANK);
    bus.raise_irq(irq_bit::VBLANK);
    assert_ne!(bus.io_read8(0xB4) & irq_bit::VBLANK, 0);
    bus.io_write8(0xB2, 0x00);
    assert_ne!(bus.io_read8(0xB4) & irq_bit::VBLANK, 0);
    assert_eq!(bus.irq_ack(), None);
    bus.io_write8(0xB6, irq_bit::VBLANK);
    assert_eq!(bus.io_read8(0xB4) & irq_bit::VBLANK, 0);

    // 2. Level-triggered SERIAL_TX / SERIAL_RX / CART_RTC are NOT cleared by `$B6`
    bus.io_write8(0xB3, 0x80); // enable serial -> TX empty immediately asserts SERIAL_TX!
    assert_ne!(bus.io_read8(0xB4) & irq_bit::SERIAL_TX, 0);
    bus.io_write8(0xB1, 0xAB); // loopback sets RX ready -> asserts SERIAL_RX!
    assert_ne!(bus.io_read8(0xB4) & irq_bit::SERIAL_RX, 0);

    // `$B6 = 0xFF` MUST NOT clear level-triggered SERIAL_TX or SERIAL_RX!
    bus.io_write8(0xB6, 0xFF);
    assert_ne!(bus.io_read8(0xB4) & irq_bit::SERIAL_TX, 0);
    assert_ne!(bus.io_read8(0xB4) & irq_bit::SERIAL_RX, 0);

    // Disabling serial (`$B3 bit 7 = 0`) immediately de-asserts both
    bus.io_write8(0xB3, 0x00);
    assert_eq!(
        bus.io_read8(0xB4) & (irq_bit::SERIAL_TX | irq_bit::SERIAL_RX),
        0
    );

    // CART_RTC level line follows `rtc.alarm_irq_pending`, unaffected by `$B6`, de-asserted when cleared
    bus.cart.rtc.present = true;
    bus.cart.rtc.alarm_irq_pending = true;
    assert_ne!(bus.io_read8(0xB4) & irq_bit::CART_RTC, 0);
    bus.io_write8(0xB6, 0xFF);
    assert_ne!(bus.io_read8(0xB4) & irq_bit::CART_RTC, 0);
    bus.cart.rtc.alarm_irq_pending = false;
    assert_eq!(bus.io_read8(0xB4) & irq_bit::CART_RTC, 0);
}

#[test]
fn p1_1_ch4_lfsr_prng_and_p3_2_ch3_sweep_independent_gating() {
    let mut apu = crate::apu::WsApu::new();
    let iram = [0u8; 65536];

    // P1-1: Ch4 enabled (`$90 = 0x08`, bit 7 noise output mux = 0!) + `$8E = 0x18` (LFSR on + reset)
    apu.io_write8(0x86, (2000u16 & 0xFF) as u8, true); // period = 48 cycles
    apu.io_write8(0x87, (2000u16 >> 8) as u8, true);
    apu.io_write8(0x8E, 0x18, true);
    apu.io_write8(0x90, 0x08, true); // Ch4 wavetable output, NOT noise output!
    assert_eq!(apu.noise_lfsr, 0);
    assert_eq!(apu.sample_pos[3], 0);

    for _ in 0..40 {
        apu.step_64_cycles(&iram, true, true);
    }
    assert_ne!(
        apu.noise_lfsr, 0,
        "Ch4 LFSR PRNG must clock when $8E bit 4 == 1 even with $90 bit 7 == 0"
    );
    assert_ne!(
        apu.sample_pos[3], 0,
        "Ch4 wavetable sample_pos must keep advancing"
    );

    // P3-2: Ch3 sweep (`$90 = 0x40`, Ch3 audio output bit 2 = 0!) must still update `freq[2]`
    apu.io_write8(0x84, (500u16 & 0xFF) as u8, true);
    apu.io_write8(0x85, (500u16 >> 8) as u8, true);
    apu.io_write8(0x8C, 3, true); // +3
    apu.io_write8(0x8D, 0, true); // every 8192 cycles
    apu.io_write8(0x90, 0x40, true); // Sweep ON, Ch3 output OFF
    for _ in 0..128 {
        apu.step_64_cycles(&iram, true, true);
    }
    assert_eq!(
        apu.freq[2], 503,
        "Ch3 sweep must run independently of Ch3 output enable"
    );
}

#[test]
fn p1_2_eeprom_wral_validation_multibit_abort_and_odd_ports() {
    // 1. WRAL works under `0x20` (WRITE), NOT under `0x40` (SHORT)
    let mut eep = WsEepromController::new(128, false);
    // EWEN (`0x0130`) via `0x40`
    eep.write_cmd_lo(0x30);
    eep.write_cmd_hi(0x01);
    eep.write_ctrl(0x40);
    assert!(eep.write_enabled);

    // Attempt WRAL (`0x0110`) with `0x40` (SHORT) -> MUST NOT modify EEPROM
    eep.write_data_lo(0xAA);
    eep.write_data_hi(0x55);
    eep.write_cmd_lo(0x10);
    eep.write_cmd_hi(0x01);
    eep.write_ctrl(0x40);
    assert_eq!(eep.read_word(0), 0xFFFF);

    // Execute WRAL (`0x0110`) with `0x20` (WRITE) -> writes ALL 64 words!
    eep.write_ctrl(0x20);
    assert_eq!(eep.read_word(0), 0x55AA);
    assert_eq!(eep.read_word(63), 0x55AA);

    // 2. Missing start bit (`0x0080`) or wrong opcode (`0x0140`) under `0x10` READ returns `0xFFFF`
    eep.write_cmd_lo(0x80);
    eep.write_cmd_hi(0x00); // start bit missing!
    eep.write_ctrl(0x10);
    assert_eq!(eep.data_reg, 0xFFFF);

    eep.write_cmd_lo(0x40);
    eep.write_cmd_hi(0x01); // op=01 (WRITE), not 10 (READ)!
    eep.write_ctrl(0x10);
    assert_eq!(eep.data_reg, 0xFFFF);

    // Valid READ (`0x0180`) succeeds
    eep.write_cmd_lo(0x80);
    eep.write_cmd_hi(0x01);
    eep.write_ctrl(0x10);
    assert_eq!(eep.data_reg, 0x55AA);

    // 3. Simultaneous control bits (`0x30`, `0x50`, `0x60`) & External Abort (`0x80`) must no-op
    eep.write_data_lo(0x00);
    eep.write_data_hi(0x00);
    eep.write_cmd_lo(0x40); // WRITE word 0
    eep.write_cmd_hi(0x01);
    eep.write_ctrl(0x30); // READ + WRITE simultaneously -> abort!
    eep.write_ctrl(0x80); // External Abort -> no-op!
    assert_eq!(eep.read_word(0), 0x55AA);

    // 4. Odd high bytes `$BF` and `$C9` read `0x00`
    let eep_rom = build_synthetic_smoke_rom_with_options(true, false, 0x20, false);
    let mut m = WsMachine::new();
    m.load_rom_bytes(&eep_rom).unwrap();
    assert_eq!(m.bus_mut().io_read8(0xBF), 0x00);
    assert_eq!(m.bus_mut().io_read8(0xC9), 0x00);
    assert_eq!(m.bus_mut().io_read16(0xBE) >> 8, 0x00);
    assert_eq!(m.bus_mut().io_read16(0xC8) >> 8, 0x00);
}

#[test]
fn p1_4_rep_irq_preemption_and_p1_6_hbl_timer_line_cur_and_lfsr_polling() {
    // Build a custom 64 KiB Color ROM that:
    // 1. Installs HBlank Timer ISR (vector 0x27) recording `LINE_CUR` (`in al, 0x02`) into IRAM `$0200 + count`,
    //    incrementing count at `$0100`, and acking `$B6 = 0x80`.
    // 2. Configures HBlank Timer every 1 line (`$A4 = 1`, `$A2 = 0x03`, `$B2 = 0x80`, `STI`).
    // 3. Runs a long `REP STOSW` (`CX = 500` -> ~2000 cycles = ~8 scanlines!) filling IRAM `$0400..$07E7` with `0xA55A`.
    // 4. Enables Ch4 LFSR PRNG (`$86 = 2000`, `$8E = 0x18`, `$90 = 0x08`) and polls `$92` until non-zero (must
    //    succeed inside the same frame without hanging!).
    let mut rom = vec![0x90u8; 64 * 1024];

    // ISR at F000:0000:
    //   push ax; push bx; push ds
    //   xor ax, ax; mov ds, ax
    //   mov bx, [0x0100]
    //   cmp bx, 16; jae .skip
    //   in al, 0x02           ; LINE_CUR!
    //   mov [bx + 0x0200], al
    //   inc word [0x0100]
    // .skip:
    //   mov al, 0x80; out 0xB6, al
    //   pop ds; pop bx; pop ax; iret
    #[rustfmt::skip]
    let isr: &[u8] = &[
        0x50, 0x53, 0x1E,                   // push ax; push bx; push ds
        0x31, 0xC0, 0x8E, 0xD8,             // xor ax, ax; mov ds, ax
        0x8B, 0x1E, 0x00, 0x01,             // mov bx, [0x0100]
        0x83, 0xFB, 0x10,                   // cmp bx, 16
        0x73, 0x08,                         // jae +8 (.skip)
        0xE4, 0x02,                         // in al, 0x02 (LINE_CUR)
        0x88, 0x87, 0x00, 0x02,             // mov [bx + 0x0200], al
        0xFF, 0x06, 0x00, 0x01,             // inc word [0x0100]
        // .skip:
        0xB0, 0x80, 0xE6, 0xB6,             // mov al, 0x80; out 0xB6, al
        0x1F, 0x5B, 0x58, 0xCF,             // pop ds; pop bx; pop ax; iret
    ];
    rom[0x0000..isr.len()].copy_from_slice(isr);

    // Main entry at F000:0100:
    #[rustfmt::skip]
    let main: &[u8] = &[
        0xFA, 0xFC,                         // cli; cld
        0x31, 0xC0, 0x8E, 0xD8, 0x8E, 0xC0, 0x8E, 0xD0, // ds=es=ss=0
        0xBC, 0xF0, 0x0F,                   // mov sp, 0x0FF0
        // Set INT_BASE = 0x20 -> HBL_TIMER vector 0x27 at IVT 0x009C
        0xB0, 0x20, 0xE6, 0xB0,
        0xC7, 0x06, 0x9C, 0x00, 0x00, 0x00, // IVT[0x27].IP = 0x0000
        0xC7, 0x06, 0x9E, 0x00, 0x00, 0xF0, // IVT[0x27].CS = 0xF000
        // Enable HBL Timer every 1 scanline (`$A4 = 1`, `$A2 = 0x03`, `$B2 = 0x80`)
        0xB8, 0x01, 0x00, 0xE7, 0xA4,       // out 0xA4, ax (1)
        0xB0, 0x03, 0xE6, 0xA2,             // out 0xA2, 0x03
        0xB0, 0xFF, 0xE6, 0xB6,             // out 0xB6, 0xFF
        0xB0, 0x80, 0xE6, 0xB2,             // out 0xB2, 0x80
        0xFB,                               // sti
        // Long REP STOSW: 500 words = 2000 cycles (~8 scanlines -> MUST be preempted by HBL IRQs!)
        0xB8, 0x5A, 0xA5,                   // mov ax, 0xA55A
        0xBF, 0x00, 0x04,                   // mov di, 0x0400
        0xB9, 0xF4, 0x01,                   // mov cx, 500
        0xF3, 0xAB,                         // rep stosw
        // Record ISR count right after REP STOSW finishes into `$0102`
        0xA1, 0x00, 0x01, 0xA3, 0x02, 0x01, // mov ax, [0x0100]; mov [0x0102], ax
        // Disable HBL IRQ & poll Ch4 LFSR `$92` live within scanline
        0xB0, 0x00, 0xE6, 0xB2,
        0xB8, 0xE0, 0x07, 0xE7, 0x86,       // Ch4 freq = 2016 (period = 32 cycles)
        0xB0, 0x18, 0xE6, 0x8E,             // LFSR enable + reset
        0xB0, 0x08, 0xE6, 0x90,             // Ch4 on
        // Poll loop: wait for `$92 != 0`, store to `$0104`
        0xE4, 0x92,                         // in al, 0x92
        0x84, 0xC0,                         // test al, al
        0x74, 0xFA,                         // jz -6
        0xA2, 0x04, 0x01,                   // mov [0x0104], al
        // Done loop
        0xF4, 0xEB, 0xFD,                   // hlt; jmp $-2
    ];
    rom[0x0100..0x0100 + main.len()].copy_from_slice(main);

    let f = rom.len() - 16;
    rom[f..f + 5].copy_from_slice(&[0xEA, 0x00, 0x01, 0x00, 0xF0]); // reset -> F000:0100
    rom[f + 7] = 0x01; // Color

    let mut m = WsMachine::new();
    m.load_rom_bytes(&rom).unwrap();
    let mut fb = OwnedFramebuffer::new_single(WS_DISPLAY_MAX_WIDTH, WS_DISPLAY_MAX_HEIGHT);
    let mut audio = NullAudioSink::new();
    let input = InputFrame::neutral();
    m.run_frame(&mut FrameContext::new(&input, &mut fb, &mut audio))
        .unwrap();

    let iram = &m.bus().iram;
    // 1. All 500 words filled cleanly after resuming from IRQ preemption!
    for w in 0..500usize {
        let word = u16::from_le_bytes([iram[0x0400 + w * 2], iram[0x0400 + w * 2 + 1]]);
        assert_eq!(word, 0xA55A, "REP STOSW word {w} mismatch");
    }
    // 2. HBlank Timer ISR preempted REP STOSW multiple times during its ~8-scanline execution!
    let isrs_during_rep = u16::from_le_bytes([iram[0x0102], iram[0x0103]]);
    assert!(
        isrs_during_rep >= 6,
        "HBlank Timer ISR must preempt long REP STOSW mid-transfer (got {isrs_during_rep} ISRs)"
    );
    // 3. First HBlank Timer ISR fired at HBlank of line 0 (`LINE_CUR == 0`, NOT off-by-1!)
    assert_eq!(
        iram[0x0200], 0,
        "1-line HBlank Timer must fire during HBlank of line 0 with LINE_CUR == 0 (got {})",
        iram[0x0200]
    );
    assert_eq!(iram[0x0201], 1);
    assert_eq!(iram[0x0202], 2);
    // 4. Live LFSR polling inside `run_frame` observed non-zero `$92`!
    assert_ne!(
        iram[0x0104], 0,
        "CPU polling $92 inside run_frame must see live LFSR ticks"
    );
}

#[test]
fn p1_5_gdma_sram_abort_cycles_odd_ports_and_sdma_hold_sram_block() {
    let mut m = WsMachine::new();
    let bus = m.bus_mut();
    bus.io_write8(0x60, 0x80);

    // 1. Odd DMA ports `$43/$4D/$51` read `0x00`
    assert_eq!(bus.io_read8(0x43), 0x00);
    assert_eq!(bus.io_read8(0x4D), 0x00);
    assert_eq!(bus.io_read8(0x51), 0x00);

    // 2. GDMA from Cart SRAM (`$10000`) immediately aborts (0 bytes copied, 0 stall cycles)
    bus.cart.write_sram(0x0000, 0xDE);
    bus.cart.write_sram(0x0001, 0xAD);
    bus.write_iram_raw(0x0500, 0x11);
    bus.write_iram_raw(0x0501, 0x22);
    bus.pending_gdma_cycles = 0;
    bus.io_write16(0x40, 0x0000);
    bus.io_write8(0x42, 0x01); // Cart SRAM seg 1!
    bus.io_write16(0x44, 0x0500);
    bus.io_write16(0x46, 2);
    bus.io_write8(0x48, 0x80);
    assert_eq!(&bus.iram[0x0500..0x0502], &[0x11, 0x22]);
    assert_eq!(bus.pending_gdma_cycles, 0);

    // 3. GDMA stall cycles: `5 + len` on IRAM / 1-cycle ROM, `5 + 2 * len` on 3-cycle ROM
    bus.io_write16(0x40, 0x0200);
    bus.io_write8(0x42, 0x00); // IRAM
    bus.io_write16(0x44, 0x0600);
    bus.io_write16(0x46, 16); // 8 words = 16 bytes
    bus.io_write8(0x48, 0x80);
    assert_eq!(bus.pending_gdma_cycles, 5 + 16);

    // 3-cycle ROM (`$A0 bit 3 == 0`)
    bus.pending_gdma_cycles = 0;
    bus.io_write8(0xA0, bus.hw_flags & !0x08);
    bus.io_write16(0x40, 0x0000);
    bus.io_write8(0x42, 0x02); // ROM Bank 0
    bus.io_write16(0x44, 0x0600);
    bus.io_write16(0x46, 16);
    bus.io_write8(0x48, 0x80);
    assert_eq!(bus.pending_gdma_cycles, 5 + 32);

    // 1-cycle ROM (`$A0 bit 3 == 1`)
    bus.pending_gdma_cycles = 0;
    bus.io_write8(0xA0, bus.hw_flags | 0x08);
    bus.io_write16(0x40, 0x0000);
    bus.io_write8(0x42, 0x02);
    bus.io_write16(0x44, 0x0600);
    bus.io_write16(0x46, 16);
    bus.io_write8(0x48, 0x80);
    assert_eq!(bus.pending_gdma_cycles, 5 + 16);

    // 4. SDMA Hold to Hyper Voice in unsigned mode (`$6A = 0x80`) mutes to exact `0` (NOT `-32768`)
    bus.io_write8(0x6A, 0x80); // unsigned 8-bit
    bus.io_write8(0x6B, 0x06); // both channels
    bus.io_write16(0x64, 0x1234);
    bus.io_write16(0x66, 0x1234);
    bus.io_write16(0x4A, 0x0200);
    bus.io_write8(0x4C, 0x00);
    bus.io_write16(0x4E, 4);
    bus.io_write8(0x52, 0x97); // Enable + Hyper Voice + Hold + 24 kHz
    bus.tick_audio_and_rtc(128);
    assert_eq!(bus.apu.hyper_out_l, 0);
    assert_eq!(bus.apu.hyper_out_r, 0);

    // 5. SDMA from Cart SRAM (`$10000`) must NOT leak Cart SRAM bytes (`0xDE`)
    bus.apu.vol[1] = 0x77;
    bus.io_write16(0x4A, 0x0000);
    bus.io_write8(0x4C, 0x01); // Cart SRAM seg 1!
    bus.io_write16(0x4E, 2);
    bus.io_write8(0x52, 0x83); // Enable + Ch2 Voice + 24 kHz
    bus.tick_audio_and_rtc(64);
    assert_eq!(
        bus.apu.vol[1], 0x00,
        "SDMA must block Cart SRAM $1xxxx reads"
    );
}

#[test]
fn p1_7_bandai_2003_upper_bits_ce_self_flash_is_16bit_bus_and_smc() {
    // 512 KiB ROM (8 × 64 KiB banks) + 128 KiB SRAM + 16-bit 1-cycle ROM flags (`0x0C`)
    let mut rom = vec![0u8; 512 * 1024];
    for bank in 0..8usize {
        rom[bank * 65536] = 0xB0 + bank as u8;
    }
    let f = rom.len() - 16;
    rom[f + 7] = 0x01; // Color
    rom[f + 11] = 0x03; // 128 KiB SRAM
    rom[f + 12] = 0x0C; // bit 2 = 16-bit ROM bus, bit 3 = 1-cycle ROM

    let mut m = WsMachine::new();
    m.load_rom_bytes(&rom).unwrap();
    assert!(m.bus().cart.header.is_16bit_bus);
    assert!(m.bus().cart.header.is_1cycle_rom);
    assert_eq!(m.bus().cart.header.hw_bus_flags(), 0x0C);

    let bus = m.bus_mut();
    // Bandai 2003 preserves upper bits on `$C1`/`$C2`/`$C3` writes and masks `$C0`/`$CF`
    bus.io_write8(0xD3, 0x02); // rom_bank0 high = 2
    bus.io_write8(0xC2, 0x05); // low byte = 5 -> preserves 0x0205!
    assert_eq!(bus.cart.rom_bank0, 0x0205);

    bus.io_write8(0xD5, 0x01); // rom_bank1 high = 1
    bus.io_write8(0xC3, 0x07); // preserves 0x0107!
    assert_eq!(bus.cart.rom_bank1, 0x0107);

    bus.io_write8(0xCF, 0xFF); // 6-bit mask on Bandai 2003 -> 0x3F
    assert_eq!(bus.cart.rom_bank_linear, 0x3F);

    // `$CE` self-flash maps ROM bank `sram_bank` into `$10000..$1FFFF` and triggers SMC invalidation!
    bus.pending_smc_invalidate = false;
    bus.io_write8(0xD1, 0x00);
    bus.io_write8(0xC1, 0x03); // sram_bank = 3
    assert!(
        bus.pending_smc_invalidate,
        "sram_bank change must invalidate block cache"
    );

    bus.write8(0x10000, 0x42);
    assert_eq!(bus.peek8(0x10000), 0x42);

    bus.pending_smc_invalidate = false;
    bus.io_write8(0xCE, 0x01); // enable self-flash ROM read in `$10000..$1FFFF`
    assert!(
        bus.pending_smc_invalidate,
        "flash_ctrl ($CE) change must invalidate block cache"
    );
    assert_eq!(
        bus.peek8(0x10000),
        0xB3,
        "$CE bit 0 == 1 must read ROM bank `sram_bank` (3) at $10000"
    );
    // Writing while flash mode active must not corrupt SRAM
    bus.write8(0x10000, 0x99);
    bus.io_write8(0xCE, 0x00);
    assert_eq!(bus.peek8(0x10000), 0x42);
}

#[test]
fn p1_4_634_sync_cheats_invalidates_v30mz_decoded_block_cache() {
    // Minimal loop at F000:0000 (ROM offset 0x0000):
    //   mov al, 0x11   ; B0 11  (imm byte at ROM offset 0x0001!)
    //   mov [0x0150], al ; A2 50 01
    //   jmp 0x0000     ; EB F9
    let mut rom = vec![0x90u8; 64 * 1024];
    let code: &[u8] = &[
        0x31, 0xC0, 0x8E, 0xD8, // xor ax, ax; mov ds, ax (offset 0..4)
        0xB0, 0x11, // mov al, 0x11 (imm at offset 0x0005!)
        0xA2, 0x50, 0x01, // mov [0x0150], al
        0xEB, 0xF9, // jmp back to offset 0x0004
    ];
    rom[0..code.len()].copy_from_slice(code);
    let f = rom.len() - 16;
    rom[f..f + 5].copy_from_slice(&[0xEA, 0x00, 0x00, 0x00, 0xF0]);
    rom[f + 7] = 0x01;

    let mut m = WsMachine::new();
    m.load_rom_bytes(&rom).unwrap();
    let mut fb = OwnedFramebuffer::new_single(WS_DISPLAY_MAX_WIDTH, WS_DISPLAY_MAX_HEIGHT);
    let mut audio = NullAudioSink::new();
    let input = InputFrame::neutral();

    // Frame 1 executes the loop and populates V30MZ DecodedBlockCache with `mov al, 0x11`
    m.run_frame(&mut FrameContext::new(&input, &mut fb, &mut audio))
        .unwrap();
    assert_eq!(m.bus().iram[0x0150], 0x11);

    // Apply live ROM cheat patching offset 0x0005 (`0x11` -> `0x77`) WITHOUT resetting!
    let mut engine = CheatEngine::new();
    engine
        .parse_and_add(SystemId::Ws, "LIVE_ROM", "ROM:000005:77=11")
        .unwrap();
    m.sync_cheats(engine.table());

    // Frame 2 MUST execute the newly patched `0x77` immediately (cache invalidated!)
    m.run_frame(&mut FrameContext::new(&input, &mut fb, &mut audio))
        .unwrap();
    assert_eq!(
        m.bus().iram[0x0150],
        0x77,
        "sync_cheats must invalidate V30MZ DecodedBlockCache on live ROM cheats"
    );
}

#[test]
fn p2_and_p3_vtotal_multistep_keypad_irq_boot_mirror_lcd_off_nmi_mono_spr_base() {
    // P2-1: `lcd_vtotal = 255` runs 256 lines; `lcd_vtotal = 140` suppresses VBlank!
    let mut m = WsMachine::new();
    m.bus_mut().io_write8(0x16, 140); // 141 scanlines (< 144 -> VBlank never reached!)
    let mut fb = OwnedFramebuffer::new_single(WS_DISPLAY_MAX_WIDTH, WS_DISPLAY_MAX_HEIGHT);
    let mut audio = NullAudioSink::new();
    let input = InputFrame::neutral();
    let stats_short = m
        .run_frame(&mut FrameContext::new(&input, &mut fb, &mut audio))
        .unwrap();
    let vbl_short = u16::from_le_bytes([
        m.bus().iram[smoke_addrs::VBLANK_COUNT],
        m.bus().iram[smoke_addrs::VBLANK_COUNT + 1],
    ]);
    assert_eq!(vbl_short, 0, "lcd_vtotal = 140 must suppress VBlank");
    // 141 lines * 4 samples = 564 native audio samples
    assert!(stats_short.audio_frames_produced < 600);

    m.bus_mut().io_write8(0x16, 255); // 256 scanlines -> 1024 samples + VBlank fires!
    let stats_long = m
        .run_frame(&mut FrameContext::new(&input, &mut fb, &mut audio))
        .unwrap();
    let vbl_long = u16::from_le_bytes([
        m.bus().iram[smoke_addrs::VBLANK_COUNT],
        m.bus().iram[smoke_addrs::VBLANK_COUNT + 1],
    ]);
    assert_eq!(vbl_long, 1, "lcd_vtotal = 255 must deliver VBlank");
    assert!(stats_long.audio_frames_produced > 900);

    // P2-2: Multi-line step (e.g. large GDMA burning >= 700 cycles) renders EVERY intermediate scanline!
    {
        let mut rom = vec![0x90u8; 64 * 1024];
        // Configure Color Red backdrop (`$01 = 0x01`, Pal 0 col 1 = Red), then trigger 700-byte GDMA
        // (705 cycles > 2 scanlines!) on scanline 0!
        #[rustfmt::skip]
        let code: &[u8] = &[
            0xB0, 0x80, 0xE6, 0x60,             // out 0x60, 0x80 (64 KiB Color IRAM)
            0x31, 0xC0, 0x8E, 0xD8,             // ds = 0
            0xC7, 0x06, 0x02, 0xFE, 0x00, 0x0F, // Pal 0 col 1 = Red 0x0F00
            0xB0, 0x01, 0xE6, 0x01,             // BACK_COLOR = pal 0 col 1
            0xB0, 0x01, 0xE6, 0x14,             // LCD on
            0xB8, 0x00, 0x02, 0xE7, 0x40,       // GDMA src = $00200
            0xB0, 0x00, 0xE6, 0x42,
            0xB8, 0x00, 0x06, 0xE7, 0x44,       // GDMA dst = $00600
            0xB8, 0xBC, 0x02, 0xE7, 0x46,       // GDMA len = 700 bytes -> 705 stall cycles (> 2 lines!)
            0xB0, 0x80, 0xE6, 0x48,             // Trigger GDMA!
            0xF4, 0xEB, 0xFD,
        ];
        rom[0..code.len()].copy_from_slice(code);
        let f = rom.len() - 16;
        rom[f..f + 5].copy_from_slice(&[0xEA, 0x00, 0x00, 0x00, 0xF0]);
        rom[f + 7] = 0x01;
        let mut m_step = WsMachine::with_config(WsConfig {
            lcd_color_correction: false,
            lcd_persistence: false,
            ..WsConfig::default()
        });
        m_step.load_rom_bytes(&rom).unwrap();
        m_step
            .step_cycles(900, &mut FrameContext::new(&input, &mut fb, &mut audio))
            .unwrap();
        // Scanlines 0, 1, and 2 must ALL have been rendered Red (no skipped intermediate scanlines!)
        for y in 0..3usize {
            let off = y * 224 * 4;
            assert_eq!(
                &m_step.bus().ppu.framebuffer[off..off + 4],
                &[0xFF, 0x00, 0x00, 0xFF],
                "intermediate scanline {y} was skipped during multi-line step_cycles"
            );
        }
    }

    // P2-3: `KEY_PRESS` IRQ gated by `$B5` selected rows
    let bus = m.bus_mut();
    bus.io_write8(0xB2, irq_bit::KEY_PRESS);
    bus.io_write8(0xB6, 0xFF);
    bus.io_write8(0xB5, 0x10); // Select Y1..Y4 row ONLY
    let mut press_x1 = InputFrame::neutral();
    press_x1.pad_buttons[0] = ws_button_bits::X1;
    bus.latch_input(&press_x1, false, WsConfig::default());
    assert_eq!(
        bus.io_read8(0xB4) & irq_bit::KEY_PRESS,
        0,
        "X1 press while only Y-row selected must not raise KEY_PRESS IRQ"
    );
    bus.io_write8(0xB5, 0x20); // Select X1..X4 row
    let mut press_x2 = InputFrame::neutral();
    press_x2.pad_buttons[0] = ws_button_bits::X1 | ws_button_bits::X2;
    bus.latch_input(&press_x2, false, WsConfig::default());
    assert_ne!(
        bus.io_read8(0xB4) & irq_bit::KEY_PRESS,
        0,
        "X2 press while X-row selected must raise KEY_PRESS IRQ"
    );

    // P2-4: Direct Boot vs BYO ws-boot `$A0` bus flags, ieeprom write_protected, and segment 0xF mirroring
    let mut fast_rom = vec![0x90u8; 64 * 1024];
    let f = fast_rom.len() - 16;
    fast_rom[f..f + 5].copy_from_slice(&[0xEA, 0x00, 0x00, 0x00, 0xF0]);
    fast_rom[f + 7] = 0x01;
    fast_rom[f + 12] = 0x0C; // 16-bit + 1-cycle ROM
    m.load_rom_bytes(&fast_rom).unwrap();
    // Direct Boot: `$A0` bits 3..2 populated & ieeprom write_protected == true
    assert_eq!(m.bus().hw_flags & 0x0C, 0x0C);
    assert!(m.bus().ieeprom.write_protected);

    // BYO 4 KiB Boot ROM: `$A0` bits 3..2 = 0, ieeprom write_protected == false, mirrored across `$F0000..$FFFFF`
    let mut boot4k = vec![0x90u8; WS_BOOT_MONO_BYTES];
    boot4k[0x0123] = 0x5E;
    m.mount_firmware(firmware_ids::WS_BOOT, boot4k).unwrap();
    assert_eq!(m.bus().hw_flags & 0x0C, 0x00);
    assert!(!m.bus().ieeprom.write_protected);
    assert_eq!(m.bus().peek8(0xF0123), 0x5E);
    assert_eq!(m.bus().peek8(0xF8123), 0x5E);
    assert_eq!(m.bus().peek8(0xFF123), 0x5E);
    m.clear_firmware(firmware_ids::WS_BOOT).unwrap();

    // P3-1: LCD-Off clears persistence buffer (`prev_frame_valid = false`)
    let mut ppu = WsPpu::new();
    let iram = [0u8; 65536];
    let pers_cfg = WsConfig {
        lcd_persistence: true,
        lcd_color_correction: false,
        ..WsConfig::default()
    };
    ppu.lcd_ctrl = 0x01;
    ppu.back_color = 0x07; // Darkest shade on Mono
    for y in 0..144 {
        ppu.render_scanline(y, &iram, 0x00, WsEffectiveModel::Mono, pers_cfg);
    }
    ppu.lcd_ctrl = 0x00; // LCD OFF
    for y in 0..144 {
        ppu.render_scanline(y, &iram, 0x00, WsEffectiveModel::Mono, pers_cfg);
    }
    // Turn LCD back ON with lightest shade (0) -> must NOT ghost darkest shade!
    ppu.lcd_ctrl = 0x01;
    ppu.back_color = 0x00;
    ppu.render_scanline(0, &iram, 0x00, WsEffectiveModel::Mono, pers_cfg);
    assert_eq!(
        &ppu.framebuffer[0..4],
        &WsMonoPalette::Classic.shade16_rgba(0),
        "LCD-off must clear persistence history so no stale ghost appears"
    );

    // P3-3: Mono `$04` readback masks to 5 bits (`0x1F`), and `$B7 bit 4` gates `nmi_pending()`
    ppu.io_write8(0x04, 0x3F, false);
    assert_eq!(ppu.io_read8(0x04, false), 0x1F);
    ppu.io_write8(0x04, 0x3F, true);
    assert_eq!(ppu.io_read8(0x04, true), 0x3F);

    let bus = m.bus_mut();
    bus.io_write8(0xB7, 0x00);
    bus.trigger_low_battery_nmi();
    assert!(
        !bus.nmi_pending(),
        "NMI must stay gated when $B7 bit 4 == 0"
    );
    bus.io_write8(0xB7, 0x10);
    assert!(bus.nmi_pending(), "NMI must fire when $B7 bit 4 == 1");
    assert!(!bus.nmi_pending(), "NMI latch clears after acknowledgement");
}
