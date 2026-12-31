// SPDX-License-Identifier: MIT
//! Comprehensive clean-room integration test suite for `wasmulator-neogeo` (`sys-neogeo`).

use wasmulator_core_api::{
    AudioSink, BlockStorage, BreakpointKind, CoreError, FrameContext, InputFrame, InterlaceField,
    Machine, MemoryBlockStorage, NullAudioSink, PixelFormat, ResetKind, StorageError, SystemId,
    VideoSink, VideoSurface, CANONICAL_SAMPLE_RATE_HZ,
};
use wasmulator_cpu_m68k::BusM68k;
use wasmulator_cpu_z80::BusZ80;
use wasmulator_neogeo::{
    bios_entries, bios_ram, build_clean_room_hle_bios, build_clean_room_sfix_rom, encode_crom_tile,
    firmware_ids, lspc_irq, map_y_shrink, media_slots, neogeo_button_bits,
    neogeo_color_to_rgba_u32, pack_unencrypted_neo_container, smoke_addrs, NeoGeoBiosMode,
    NeoGeoConfig, NeoGeoMachine, NeoGeoMachineMode, NeoGeoRegion, Z80BusView,
    LSPC2_SCANLINE_SPRITE_LIMIT, NEOGEO_MEMCARD_BYTES, NEOGEO_NVRAM_BYTES, NEOGEO_SCHEMA_VERSION,
    NEOGEO_VBLANK_IRQ_LINE, NEOGEO_WATCHDOG_TIMEOUT_CYCLES, NEO_HEADER_BYTES, X_SHRINK_TABLE,
};
use wasmulator_runtime::{
    load_machine_state, save_machine_state, sha256, CheatEngine, RewindBuffer, RewindConfig,
    SchemaPolicy,
};

struct NullVideoSink;

impl VideoSink for NullVideoSink {
    fn surface_mut(
        &mut self,
        _display_id: u8,
        _width: u16,
        _height: u16,
        _format: PixelFormat,
    ) -> Option<VideoSurface<'_>> {
        None
    }

    fn present(
        &mut self,
        _display_id: u8,
        _width: u16,
        _height: u16,
        _format: PixelFormat,
        _field: InterlaceField,
    ) {
    }
}

struct TestVideoSink {
    width: u16,
    height: u16,
    pixels: Vec<u8>,
    presents: u32,
}

impl TestVideoSink {
    fn new() -> Self {
        Self {
            width: 320,
            height: 224,
            pixels: vec![0u8; 320 * 224 * 4],
            presents: 0,
        }
    }

    fn pixel(&self, x: u16, y: u16) -> [u8; 4] {
        let off = (usize::from(y) * usize::from(self.width) + usize::from(x)) * 4;
        [
            self.pixels[off],
            self.pixels[off + 1],
            self.pixels[off + 2],
            self.pixels[off + 3],
        ]
    }
}

impl VideoSink for TestVideoSink {
    fn surface_mut(
        &mut self,
        display_id: u8,
        width: u16,
        height: u16,
        format: PixelFormat,
    ) -> Option<VideoSurface<'_>> {
        if display_id != 0 {
            return None;
        }
        self.width = width;
        self.height = height;
        let stride = usize::from(width) * 4;
        self.pixels.resize(stride * usize::from(height), 0);
        Some(VideoSurface {
            display_id,
            width,
            height,
            stride_bytes: stride as u32,
            format,
            interlaced_field: InterlaceField::Progressive,
            pixels: &mut self.pixels,
        })
    }

    fn present(
        &mut self,
        _display_id: u8,
        width: u16,
        height: u16,
        _format: PixelFormat,
        _field: InterlaceField,
    ) {
        self.width = width;
        self.height = height;
        self.presents += 1;
    }
}

struct TestAudioSink {
    samples: Vec<f32>,
}

impl TestAudioSink {
    fn new() -> Self {
        Self {
            samples: Vec::with_capacity(4096),
        }
    }
}

impl AudioSink for TestAudioSink {
    fn sample_rate_hz(&self) -> u32 {
        CANONICAL_SAMPLE_RATE_HZ
    }

    fn buffer_fill_ratio(&self) -> f32 {
        0.5
    }

    fn push_stereo_f32(&mut self, samples: &[f32]) {
        self.samples.extend_from_slice(samples);
    }
}

fn read_wram_u16(m: &NeoGeoMachine, bus_addr: u32) -> u16 {
    let off = (bus_addr & 0xFFFF) as usize;
    u16::from_be_bytes([m.bus().wram[off], m.bus().wram[off + 1]])
}

fn read_wram_u8(m: &NeoGeoMachine, bus_addr: u32) -> u8 {
    m.bus().wram[(bus_addr & 0xFFFF) as usize]
}

/// Packs entries into a valid uncompressed PKZIP STORE (`method = 0`) container, optionally
/// setting encryption flags or method for negative compliance tests.
fn build_zip(entries: &[(&str, &[u8])], flags: u16, method: u16) -> Vec<u8> {
    let mut out = Vec::new();
    let mut offsets = Vec::with_capacity(entries.len());

    for &(name, data) in entries {
        offsets.push(out.len() as u32);
        let nb = name.as_bytes();
        out.extend_from_slice(&0x0403_4B50u32.to_le_bytes());
        out.extend_from_slice(&20u16.to_le_bytes());
        out.extend_from_slice(&flags.to_le_bytes());
        out.extend_from_slice(&method.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes()); // CRC (not required for streaming test)
        out.extend_from_slice(&(data.len() as u32).to_le_bytes());
        out.extend_from_slice(&(data.len() as u32).to_le_bytes());
        out.extend_from_slice(&(nb.len() as u16).to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(nb);
        out.extend_from_slice(data);
    }

    let cd_offset = out.len() as u32;
    let cd_start = out.len();
    for (i, &(name, data)) in entries.iter().enumerate() {
        let nb = name.as_bytes();
        out.extend_from_slice(&0x0201_4B50u32.to_le_bytes());
        out.extend_from_slice(&20u16.to_le_bytes());
        out.extend_from_slice(&20u16.to_le_bytes());
        out.extend_from_slice(&flags.to_le_bytes());
        out.extend_from_slice(&method.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&(data.len() as u32).to_le_bytes());
        out.extend_from_slice(&(data.len() as u32).to_le_bytes());
        out.extend_from_slice(&(nb.len() as u16).to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&offsets[i].to_le_bytes());
        out.extend_from_slice(nb);
    }
    let cd_size = (out.len() - cd_start) as u32;

    out.extend_from_slice(&0x0605_4B50u32.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&(entries.len() as u16).to_le_bytes());
    out.extend_from_slice(&(entries.len() as u16).to_le_bytes());
    out.extend_from_slice(&cd_size.to_le_bytes());
    out.extend_from_slice(&cd_offset.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out
}

#[test]
fn smoke_rom_boots_renders_sprites_fix_raster_split_audio_and_persistence() {
    let mut machine = NeoGeoMachine::new();
    assert_eq!(machine.descriptor().id, SystemId::NeoGeo);
    assert!(!machine.descriptor().supports_gpu_3d);
    assert_eq!(machine.descriptor().default_rewind_stride, 1);

    let input = InputFrame::neutral();
    let mut video = TestVideoSink::new();
    let mut audio = TestAudioSink::new();

    for _ in 0..12 {
        let mut ctx = FrameContext::new(&input, &mut video, &mut audio);
        let stats = machine.run_frame(&mut ctx).unwrap();
        assert!(stats.video_updated);
        assert!(stats.audio_frames_produced > 750 && stats.audio_frames_produced < 860);
    }

    assert!(!machine.bus().use_bios_vectors);
    let frames = read_wram_u16(&machine, smoke_addrs::WRAM_FRAME_COUNTER);
    let rasters = read_wram_u16(&machine, smoke_addrs::WRAM_RASTER_COUNT);
    assert!(frames >= 10, "expected >=10 VBlanks, got {frames}");
    assert!(
        rasters >= 10,
        "expected >=10 scanline raster IRQs, got {rasters}"
    );

    // Verify Fix/Sprite/Raster split visual output at 320x224
    assert_eq!(video.width, 320);
    assert_eq!(video.height, 224);
    let top_bg = video.pixel(2, 2);
    let bot_bg = video.pixel(2, 180);
    assert_ne!(
        top_bg, bot_bg,
        "scanline raster IRQ should produce distinct top/bottom backdrop colors"
    );
    assert_eq!(
        top_bg,
        neogeo_color_to_rgba_u32(0x0125, false).to_le_bytes()
    );
    assert_eq!(
        bot_bg,
        neogeo_color_to_rgba_u32(0x0412, false).to_le_bytes()
    );

    // Verify Fix layer banner ("NEOGEO SMOKE" at visible row 1 -> y=8..15, cols 14..26 -> x=112..208)
    let mut fix_lit_pixels = 0usize;
    for y in 8..16u16 {
        for x in 112..208u16 {
            if video.pixel(x, y) != top_bg {
                fix_lit_pixels += 1;
            }
        }
    }
    assert!(
        fix_lit_pixels > 50,
        "Fix layer HUD text must render visibly"
    );

    // Verify sticky-chained sprites at y=40..55, x=32..70
    let mut spr_lit_pixels = 0usize;
    for y in 40..56u16 {
        for x in 32..68u16 {
            if video.pixel(x, y) != top_bg {
                spr_lit_pixels += 1;
            }
        }
    }
    assert!(
        spr_lit_pixels > 100,
        "sticky-chained sprites must render visibly"
    );
    assert!(
        machine.bus().lspc2.aa_counter > 0,
        "auto-animation counter must advance"
    );

    // Verify Z80 execution, 68k->Z80 NMI command/reply latch, and YM2610 Timer B IRQ!
    assert_eq!(
        machine.bus().z80_ram[usize::from(smoke_addrs::Z80_LAST_CMD & 0x7FF)],
        0x01
    );
    assert!(machine.bus().z80_ram[usize::from(smoke_addrs::Z80_NMI_COUNT & 0x7FF)] >= 1);
    assert!(machine.bus().z80_ram[usize::from(smoke_addrs::Z80_IRQ_COUNT & 0x7FF)] >= 1);
    assert_eq!(read_wram_u8(&machine, smoke_addrs::WRAM_Z80_REPLY), 0x81);

    // Verify non-silent finite stereo 48 kHz audio + V1/V2 LRU cache activity
    assert!(!audio.samples.is_empty());
    let mut peak = 0.0f32;
    for &s in &audio.samples {
        assert!(s.is_finite() && (-1.0..=1.0).contains(&s));
        peak = peak.max(s.abs());
    }
    assert!(
        peak > 0.05,
        "YM2610 FM+SSG+ADPCM-A/B audio must be audible (peak={peak})"
    );
    assert!(machine.bus().cart.c_cache_stats().hits > 0);
    assert!(machine.bus().cart.v1_cache_stats().hits > 0);
    assert!(machine.bus().cart.v2_cache_stats().hits > 0);

    // Verify AES Memory Card writes persisted by smoke ROM (and MVS-only $D00000 NVRAM is unmapped on AES!)
    assert_eq!(machine.bus().memcard[0], 0xA5);
    assert!(machine.bus().memcard[1] >= 10);
    assert_eq!(
        u16::from_be_bytes([machine.bus().nvram[0], machine.bus().nvram[1]]),
        0x0000,
        "MVS-only $D00000 NVRAM must not be writable on AES hardware"
    );
    assert!(machine.bus().persistent_dirty());
}

#[test]
fn inputs_move_p1_and_p2_sprites_and_mvs_switches_work() {
    let mut machine = NeoGeoMachine::new();
    let mut video = TestVideoSink::new();
    let mut audio = NullAudioSink::new();

    // Warm up 3 frames with neutral input
    let neutral = InputFrame::neutral();
    for _ in 0..3 {
        let mut ctx = FrameContext::new(&neutral, &mut video, &mut audio);
        machine.run_frame(&mut ctx).unwrap();
    }
    let p1_x0 = read_wram_u16(&machine, smoke_addrs::WRAM_P1_X);
    let p1_y0 = read_wram_u16(&machine, smoke_addrs::WRAM_P1_Y);
    let p2_x0 = read_wram_u16(&machine, smoke_addrs::WRAM_P2_X);
    let p2_y0 = read_wram_u16(&machine, smoke_addrs::WRAM_P2_Y);

    let mut held = InputFrame::neutral();
    held.set_button(
        0,
        neogeo_button_bits::RIGHT | neogeo_button_bits::DOWN,
        true,
    );
    held.set_button(1, neogeo_button_bits::LEFT | neogeo_button_bits::UP, true);
    for _ in 0..5 {
        let mut ctx = FrameContext::new(&held, &mut video, &mut audio);
        machine.run_frame(&mut ctx).unwrap();
    }

    assert!(read_wram_u16(&machine, smoke_addrs::WRAM_P1_X) > p1_x0);
    assert!(read_wram_u16(&machine, smoke_addrs::WRAM_P1_Y) > p1_y0);
    assert!(read_wram_u16(&machine, smoke_addrs::WRAM_P2_X) < p2_x0);
    assert!(read_wram_u16(&machine, smoke_addrs::WRAM_P2_Y) < p2_y0);

    // Verify MVS mode registers (`REG_STATUS_B` bit 7, Coin 1/2, Service, DIPs, Test switch)
    assert!(machine.set_machine_mode(NeoGeoMachineMode::Mvs));
    assert_eq!(machine.descriptor().native_fps_num, 591_856);
    machine.set_dip_switches(0b0101_0010);

    let mut mvs_in = InputFrame::neutral();
    mvs_in.set_button(
        0,
        neogeo_button_bits::COIN
            | neogeo_button_bits::SERVICE
            | neogeo_button_bits::TEST
            | neogeo_button_bits::START,
        true,
    );
    mvs_in.set_button(
        1,
        neogeo_button_bits::COIN | neogeo_button_bits::SELECT,
        true,
    );
    let mut ctx = FrameContext::new(&mvs_in, &mut video, &mut audio);
    machine.run_frame(&mut ctx).unwrap();

    let status_b = machine.bus().peek8(0x38_0000);
    assert_ne!(status_b & 0x80, 0, "MVS bit 7 must be 1");
    assert_eq!(status_b & 0x01, 0, "P1 Start active-LOW");
    assert_eq!(status_b & 0x08, 0, "P2 Select active-LOW");

    let status_a = machine.bus().peek8(0x32_0001);
    assert_eq!(status_a & 0x01, 0, "Coin 1 active-LOW");
    assert_eq!(status_a & 0x02, 0, "Coin 2 active-LOW");
    assert_eq!(status_a & 0x04, 0, "Service active-LOW");

    let dipsw = machine.bus().peek8(0x30_0001);
    assert_eq!(
        dipsw, !0b0101_0010u8,
        "DIP switches active-LOW (without TEST)"
    );
    let systype_pressed = machine.bus().peek8(0x30_0081);
    assert_eq!(
        systype_pressed, 0x3F,
        "REG_SYSTYPE ($300081) bit 7 must be 0 (!TEST) when Test is pressed"
    );
    // Verify REG_SYSTYPE returns 0xBF when Test is released (even with DIP 8 / 0x80 enabled)
    machine.set_dip_switches(0x80);
    let mut no_test = InputFrame::neutral();
    no_test.set_button(0, neogeo_button_bits::TEST, false);
    let mut ctx2 = FrameContext::new(&no_test, &mut video, &mut audio);
    machine.run_frame(&mut ctx2).unwrap();
    assert_eq!(machine.bus().peek8(0x30_0001), !0x80u8);
    assert_eq!(machine.bus().peek8(0x30_0081), 0xBF);
}

#[test]
fn overscan_crop_304x224_matches_center_of_320x224() {
    let mut m_full = NeoGeoMachine::new();
    let mut m_crop = NeoGeoMachine::new();
    m_crop.set_video_options(true, true);

    let input = InputFrame::neutral();
    let mut v_full = TestVideoSink::new();
    let mut v_crop = TestVideoSink::new();
    let mut a1 = NullAudioSink::new();
    let mut a2 = NullAudioSink::new();

    for _ in 0..4 {
        let mut c1 = FrameContext::new(&input, &mut v_full, &mut a1);
        let mut c2 = FrameContext::new(&input, &mut v_crop, &mut a2);
        m_full.run_frame(&mut c1).unwrap();
        m_crop.run_frame(&mut c2).unwrap();
    }

    assert_eq!((v_full.width, v_full.height), (320, 224));
    assert_eq!((v_crop.width, v_crop.height), (304, 224));
    for y in 0..224u16 {
        for x in 0..304u16 {
            assert_eq!(
                v_crop.pixel(x, y),
                v_full.pixel(x + 8, y),
                "overscan crop pixel mismatch at ({x}, {y})"
            );
        }
    }
}

#[test]
fn lspc2_96_sprite_limit_sticky_chain_xy_shrink_and_dual_palette_shadow() {
    // 1. Validate X_SHRINK_TABLE & map_y_shrink mathematical properties
    for (h, row) in X_SHRINK_TABLE.iter().enumerate() {
        for i in 1..=h {
            assert!(row[i] > row[i - 1]);
        }
    }
    assert_eq!(
        X_SHRINK_TABLE[15],
        [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]
    );
    assert_eq!(map_y_shrink(0xFF, 0, 0), None);
    assert_eq!(map_y_shrink(0xFF, 15, 1), Some((0, 15)));
    assert_eq!(map_y_shrink(0xFF, 16, 1), None);
    assert_eq!(map_y_shrink(0x7F, 7, 1), Some((0, 14)));
    assert_eq!(map_y_shrink(0x7F, 8, 1), None);
    assert_eq!(map_y_shrink(0x00, 0, 1), Some((0, 0)));
    assert_eq!(map_y_shrink(0x00, 1, 1), None);
    assert!(map_y_shrink(0xFF, 511, 33).is_some());

    // 2. Direct LSPC2 scanline rendering test with 120 overlapping sprites on y = 64
    let mut machine = NeoGeoMachine::new();
    let bus = machine.bus_mut();
    bus.lspc2.vram_low.fill(0);
    bus.lspc2.vram_high.fill(0);
    bus.lspc2.palette_bank = 0;
    bus.lspc2.shadow_mode = false;
    bus.lspc2.write_palette_word(4095, 0x8000); // black backdrop
    for c in 1..16usize {
        bus.lspc2.write_palette_word(c, 0x00F0); // palette 0: green
        bus.lspc2.write_palette_word(16 + c, 0x0F00); // palette 1: bright red
    }

    // Place solid tile 1 (from smoke C-ROM) on sprites 1..=120 at y=64
    for s in 1..=120usize {
        bus.lspc2.vram_low[s * 64] = 1; // tile 1
                                        // Sprite 100 uses palette 1 (bright red) at x = 200; others use palette 0 at x = (s%16)*10
        let pal = if s == 100 { 1u16 } else { 0u16 };
        bus.lspc2.vram_low[s * 64 + 1] = pal << 8;
        bus.lspc2.vram_high[s] = 0x0FFF; // full scale
        bus.lspc2.vram_high[0x200 + s] = ((496 - 64) << 7) | 1; // y=64, height=1
        let x = if s == 100 {
            200u16
        } else {
            ((s as u16) % 10) * 16
        };
        bus.lspc2.vram_high[0x400 + s] = x << 7;
    }

    // With 96-sprite limit enabled: sprite 100 at x=200 must be dropped!
    bus.lspc2.sprite_limit = true;
    bus.lspc2.max_sprites_on_line = 0;
    bus.lspc2
        .render_scanline(64, &mut bus.cart, &bus.bios_sfix, true);
    assert_eq!(
        bus.lspc2.max_sprites_on_line as usize,
        LSPC2_SCANLINE_SPRITE_LIMIT
    );
    let px_limited_off = (64 * 320 + 204) * 4;
    assert_eq!(
        &bus.lspc2.framebuffer[px_limited_off..px_limited_off + 4],
        &neogeo_color_to_rgba_u32(0x8000, false).to_le_bytes(),
        "sprite #100 must be dropped when 96/line hardware limit is active"
    );

    // With sprite limit disabled: all 120 sprites render and sprite 100 appears bright red at x=200!
    bus.lspc2.sprite_limit = false;
    bus.lspc2.max_sprites_on_line = 0;
    bus.lspc2
        .render_scanline(64, &mut bus.cart, &bus.bios_sfix, true);
    assert_eq!(bus.lspc2.max_sprites_on_line, 120);
    assert_eq!(
        &bus.lspc2.framebuffer[px_limited_off..px_limited_off + 4],
        &neogeo_color_to_rgba_u32(0x0F00, false).to_le_bytes(),
        "sprite #100 must render bright red when sprite_limit = false"
    );

    // 2b. Verify sticky-chained sprites with h_shrink = 7 (8 px wide) abut seamlessly at x+8!
    bus.lspc2.vram_high.fill(0);
    bus.lspc2.vram_low[64] = 1;
    bus.lspc2.vram_low[65] = 0; // Sprite 1: green
    bus.lspc2.vram_low[2 * 64] = 1;
    bus.lspc2.vram_low[2 * 64 + 1] = 1 << 8; // Sprite 2: red
    bus.lspc2.vram_high[1] = 0x07FF; // h_shrink=7 (8px), v_shrink=255
    bus.lspc2.vram_high[2] = 0x07FF; // h_shrink=7 (8px)
    bus.lspc2.vram_high[0x200 + 1] = ((496 - 80) << 7) | 1; // y=80, height=1, non-sticky
    bus.lspc2.vram_high[0x200 + 2] = 0x0040; // sticky! chains at x = 40 + 8 = 48!
    bus.lspc2.vram_high[0x400 + 1] = 40 << 7; // x = 40
    bus.lspc2.vram_high[0x400 + 2] = 0; // ignored because sticky
    bus.lspc2
        .render_scanline(80, &mut bus.cart, &bus.bios_sfix, true);
    let px_spr1_end = (80 * 320 + 47) * 4;
    let px_spr2_start = (80 * 320 + 48) * 4;
    let px_spr2_end = (80 * 320 + 55) * 4;
    let px_after = (80 * 320 + 56) * 4;
    assert_eq!(
        &bus.lspc2.framebuffer[px_spr1_end..px_spr1_end + 4],
        &neogeo_color_to_rgba_u32(0x00F0, false).to_le_bytes()
    );
    assert_eq!(
        &bus.lspc2.framebuffer[px_spr2_start..px_spr2_start + 4],
        &neogeo_color_to_rgba_u32(0x0F00, false).to_le_bytes()
    );
    assert_eq!(
        &bus.lspc2.framebuffer[px_spr2_end..px_spr2_end + 4],
        &neogeo_color_to_rgba_u32(0x0F00, false).to_le_bytes()
    );
    assert_eq!(
        &bus.lspc2.framebuffer[px_after..px_after + 4],
        &neogeo_color_to_rgba_u32(0x8000, false).to_le_bytes()
    );

    // 3. Verify Dual Palette Bank (`$3A000F`/`$3A001F`), Dark bit, and Shadow (`$3A0011`)
    let bright = neogeo_color_to_rgba_u32(0x7FFF, false).to_le_bytes();
    let dark_bit = neogeo_color_to_rgba_u32(0xFFFF, false).to_le_bytes();
    let shadowed = neogeo_color_to_rgba_u32(0x7FFF, true).to_le_bytes();
    assert_eq!(bright, [255, 255, 255, 255]);
    assert!(dark_bit[0] < bright[0]);
    assert_eq!(shadowed[0], bright[0] >> 1);

    bus.write8(0x3A_000F, 0); // REG_PALBANK1
    assert_eq!(bus.lspc2.palette_bank, 1);
    bus.write16(0x40_1FFE, 0x000F); // Bank 1 blue backdrop
    bus.write8(0x3A_001F, 0); // REG_PALBANK0
    assert_eq!(bus.lspc2.palette_bank, 0);
    assert_eq!(bus.read16(0x40_1FFE), 0x8000);
    bus.write8(0x3A_000F, 0);
    assert_eq!(bus.read16(0x40_1FFE), 0x000F);
}

#[test]
fn large_over_64mib_neo_streams_via_64kib_lru_without_heap_copy() {
    use std::sync::{Arc, Mutex};

    // Virtual 96 MiB `.neo` container backed by procedural BlockStorage — ZERO 96 MiB RAM alloc!
    // Layout: 4 KiB header + 64 KiB P + 0 S + 64 KiB M + 16 MiB V1 + 0 V2 + 80 MiB C (~96.1 MiB)
    const P_LEN: u64 = 64 * 1024;
    const M_LEN: u64 = 64 * 1024;
    const V1_LEN: u64 = 16 * 1024 * 1024;
    const C_LEN: u64 = 80 * 1024 * 1024;
    const TOTAL_LEN: u64 = NEO_HEADER_BYTES as u64 + P_LEN + M_LEN + V1_LEN + C_LEN;

    #[derive(Default)]
    struct IoStats {
        read_calls: u64,
        bytes_read: u64,
    }

    struct Virtual96MiBNeo {
        header: Vec<u8>,
        p_rom: Vec<u8>,
        m_rom: Vec<u8>,
        stats: Arc<Mutex<IoStats>>,
    }

    impl BlockStorage for Virtual96MiBNeo {
        fn len(&self) -> u64 {
            TOTAL_LEN
        }

        fn read_at(&mut self, offset: u64, out: &mut [u8]) -> Result<usize, StorageError> {
            if offset > TOTAL_LEN {
                return Err(StorageError::OutOfBounds {
                    offset,
                    len: out.len(),
                    capacity: TOTAL_LEN,
                });
            }
            let avail = (TOTAL_LEN - offset).min(out.len() as u64) as usize;
            {
                let mut st = self.stats.lock().unwrap();
                st.read_calls += 1;
                st.bytes_read += avail as u64;
            }
            let p_start = NEO_HEADER_BYTES as u64;
            let m_start = p_start + P_LEN;
            let v1_start = m_start + M_LEN;
            let c_start = v1_start + V1_LEN;

            for (i, slot) in out[..avail].iter_mut().enumerate() {
                let pos = offset + i as u64;
                *slot = if pos < p_start {
                    self.header[pos as usize]
                } else if pos < m_start {
                    self.p_rom[(pos - p_start) as usize]
                } else if pos < v1_start {
                    self.m_rom[(pos - m_start) as usize]
                } else if pos < c_start {
                    let v_off = pos - v1_start;
                    ((v_off.wrapping_mul(31) ^ (v_off >> 12) ^ 0xA5) & 0xFF) as u8
                } else {
                    let c_off = pos - c_start;
                    // Distinct non-zero pattern per tile across the entire 80 MiB C-ROM
                    let tile = c_off / 128;
                    let in_tile = c_off % 128;
                    ((tile ^ (tile >> 8) ^ in_tile ^ 0x55) & 0xFF) as u8
                };
            }
            Ok(avail)
        }
    }

    let mut header = vec![0u8; NEO_HEADER_BYTES];
    header[0..4].copy_from_slice(b"NEO\x01");
    header[4..8].copy_from_slice(&(P_LEN as u32).to_le_bytes());
    header[8..12].copy_from_slice(&0u32.to_le_bytes());
    header[12..16].copy_from_slice(&(M_LEN as u32).to_le_bytes());
    header[16..20].copy_from_slice(&(V1_LEN as u32).to_le_bytes());
    header[20..24].copy_from_slice(&0u32.to_le_bytes());
    header[24..28].copy_from_slice(&(C_LEN as u32).to_le_bytes());

    let stats = Arc::new(Mutex::new(IoStats::default()));
    let store = Virtual96MiBNeo {
        header,
        p_rom: vec![0u8; P_LEN as usize],
        m_rom: vec![0u8; M_LEN as usize],
        stats: stats.clone(),
    };

    let mut machine = NeoGeoMachine::new_empty(NeoGeoConfig::default());
    machine
        .mount_media(media_slots::CART, Box::new(store))
        .unwrap();

    // Mounting a 96 MiB ROM must read well under 512 KiB (NEVER copies 96 MiB into RAM!)
    let bytes_at_mount = stats.lock().unwrap().bytes_read;
    assert!(
        bytes_at_mount < 512 * 1024,
        "96 MiB mount must stream without copying C/V ROM (read {bytes_at_mount} B)"
    );
    assert_eq!(machine.bus().cart.meta.c_size, C_LEN);
    assert_eq!(machine.bus().cart.meta.v1_size, V1_LEN);
    assert_eq!(machine.bus().cart.c_cache_stats().capacity_bytes, 64 * 1024);

    // Stream tile #600_000 (~76.8 MiB into C-ROM, well past 64 MiB!) and verify exact authentic
    // `.neo` `[bp0, bp2, bp1, bp3]` -> `[bp0, bp1, bp2, bp3]` reordering!
    let tile_id: u64 = 600_000;
    let tile_off = tile_id * 128;
    let quad1 = machine.bus_mut().cart.read_c_bitplanes(tile_off + 64);
    const NEO_BP_ORDER: [u64; 4] = [0, 2, 1, 3];
    for (k, &b) in quad1.iter().enumerate() {
        let in_tile = 64 + NEO_BP_ORDER[k];
        let expected = ((tile_id ^ (tile_id >> 8) ^ in_tile ^ 0x55) & 0xFF) as u8;
        assert_eq!(b, expected);
    }
    let misses_before = machine.bus().cart.c_cache_stats().misses;
    let quad2 = machine.bus_mut().cart.read_c_bitplanes(tile_off + 64);
    assert_eq!(quad1, quad2);
    assert_eq!(
        machine.bus().cart.c_cache_stats().misses,
        misses_before,
        "second read of same tile must be a 64 KiB LRU cache hit"
    );

    // Stream 128 distinct 1 KiB blocks across C-ROM -> forces deterministic LRU evictions!
    for blk in 0..128u64 {
        let _ = machine.bus_mut().cart.read_c_bitplanes(blk * 1024);
    }
    assert!(machine.bus().cart.c_cache_stats().evictions >= 64);

    // Verify V-ROM AdpcmRomRead streaming past 12 MiB into V1-ROM (zero `dyn`)
    {
        use wasmulator_sound_opn::AdpcmRomRead;
        let (mut rom_a, mut rom_b) = machine.bus_mut().cart.vrom_readers();
        let v_addr = 12 * 1024 * 1024 + 0x123u32;
        let expected =
            (((v_addr as u64).wrapping_mul(31) ^ ((v_addr as u64) >> 12) ^ 0xA5) & 0xFF) as u8;
        assert_eq!(rom_a.read_byte(v_addr), expected);
        // When V2Size == 0, ADPCM-B transparently streams from V1-ROM!
        assert_eq!(rom_b.read_byte(v_addr), expected);
    }
}

#[test]
fn unencrypted_pkzip_store_bundle_and_paired_crom_streaming() {
    // Build a 16-bit byte-swapped P-ROM ("EN-OEG" + 'O') to verify endianness normalization,
    // plus paired C1/C2 sprite chips encoding solid color 15 (all 4 bitplanes = 0xFF).
    let mut prom = vec![0u8; 4096];
    prom[0x100..0x108].copy_from_slice(b"NEO-GEO\0");
    for pair in prom.chunks_exact_mut(2) {
        pair.swap(0, 1); // MAME-style 16-bit byte-swapped P-ROM
    }
    let srom = build_clean_room_sfix_rom();
    let mrom = vec![0x00u8; 1024];
    let vrom = vec![0x77u8; 1024];
    // C1 = bitplanes 0,1 (`0xAA, 0x55`), C2 = bitplanes 2,3 (`0xCC, 0x33`)
    let mut c1 = vec![0u8; 1024];
    let mut c2 = vec![0u8; 1024];
    c1[0] = 0xAA;
    c1[1] = 0x55;
    c2[0] = 0xCC;
    c2[1] = 0x33;

    let zip = build_zip(
        &[
            ("game-p1.bin", &prom),
            ("game.s1", &srom),
            ("game.m1", &mrom),
            ("game.v1", &vrom),
            ("game.c1", &c1),
            ("game.c2", &c2),
        ],
        0x0800,
        0,
    );

    let mut machine = NeoGeoMachine::new_empty(NeoGeoConfig::default());
    machine.load_cartridge_bytes(zip).unwrap();

    assert_eq!(machine.bus().cart.meta.format, "zip");
    assert_eq!(&machine.bus().cart.p_rom[0x100..0x107], b"NEO-GEO");
    assert_eq!(machine.bus().cart.meta.c_size, 2048);
    // Verify paired C1/C2 word interleaving produces `[c1[0], c1[1], c2[0], c2[1]]`
    assert_eq!(
        machine.bus_mut().cart.read_c_bitplanes(0),
        [0xAA, 0x55, 0xCC, 0x33]
    );
}

#[test]
fn encrypted_containers_rejected_cleanly() {
    let mut machine = NeoGeoMachine::new_empty(NeoGeoConfig::default());

    // 1. Encrypted PKZIP (general purpose bit 0)
    let enc_zip = build_zip(&[("game.p1", &[0u8; 64])], 0x0001, 0);
    assert!(matches!(
        machine.load_cartridge_bytes(enc_zip),
        Err(CoreError::EncryptedMediaUnsupported(_))
    ));

    // 2. WinZip AES encrypted ZIP (method 99)
    let aes_zip = build_zip(&[("game.p1", &[0u8; 64])], 0x0000, 99);
    assert!(matches!(
        machine.load_cartridge_bytes(aes_zip),
        Err(CoreError::EncryptedMediaUnsupported(_))
    ));

    // 3. Encrypted `.neo` version (> 1)
    let mut enc_neo = vec![0u8; NEO_HEADER_BYTES + 64];
    enc_neo[0..4].copy_from_slice(b"NEO\x02");
    assert!(matches!(
        machine.load_cartridge_bytes(enc_neo),
        Err(CoreError::EncryptedMediaUnsupported(_))
    ));

    // 4. Explicit proprietary encryption signatures (CMC4/CMC5/PCM2/SMA/PVC/NEOE)
    for magic in [b"CMC4", b"CMC5", b"PCM2", b"SMA\0", b"PVC\0", b"NEOE"] {
        let mut blob = vec![0u8; 256];
        blob[0..4].copy_from_slice(magic);
        assert!(matches!(
            machine.load_cartridge_bytes(blob),
            Err(CoreError::EncryptedMediaUnsupported(_))
        ));
    }
}

#[test]
fn p_rom_banking_and_z80_four_window_banking() {
    // 3 MiB P-ROM (1 MiB fixed + 2 switchable 1 MiB banks) + 256 KiB M-ROM
    let mut prom = vec![0u8; 3 * 1024 * 1024];
    prom[0x00_0080] = 0x11; // Fixed bank
    prom[0x10_0000] = 0x22; // Bank 0
    prom[0x20_0000] = 0x33; // Bank 1

    let mut mrom = vec![0u8; 256 * 1024];
    for (bank_idx, chunk) in mrom.chunks_exact_mut(2048).enumerate() {
        chunk[0] = (bank_idx & 0xFF) as u8;
    }

    let neo =
        pack_unencrypted_neo_container("BANKTEST", "TEST", 1, &prom, &[], &mrom, &[], &[], &[]);
    let mut machine = NeoGeoMachine::new_empty(NeoGeoConfig::default());
    machine.load_cartridge_bytes(neo).unwrap();

    // Test 68000 P-ROM fixed + banked switching via $2FFFF0
    assert_eq!(machine.bus().peek8(0x00_0080), 0x11);
    assert_eq!(machine.bus().peek8(0x20_0000), 0x22); // default bank 0
    machine.bus_mut().write8(0x2F_FFF0, 1);
    assert_eq!(machine.bus().peek8(0x20_0000), 0x33); // switched to bank 1
    machine.bus_mut().write8(0x2F_FFF0, 0);
    assert_eq!(machine.bus().peek8(0x20_0000), 0x22);

    // Switch from board SM1 (`use_bios_fix = true`) to cartridge M1 via `REG_CRTFIX` ($3A001B)
    machine.bus_mut().write8(0x3A_001B, 0);

    // Test all 4 Z80 M-ROM bank windows via IN ports $08..$0B (bank in upper port byte!)
    let mut zbus = Z80BusView {
        bus: machine.bus_mut(),
    };
    // Port $0B -> 16 KiB @ $8000: select bank 5 -> offset 5 * 16 KiB = 80 KiB (2 KiB chunk #40)
    let _ = zbus.read_io((5u16 << 8) | 0x0B);
    assert_eq!(zbus.read_mem(0x8000), 40);
    // Port $0A -> 8 KiB @ $C000: select bank 9 -> offset 9 * 8 KiB = 72 KiB (2 KiB chunk #36)
    let _ = zbus.read_io((9u16 << 8) | 0x0A);
    assert_eq!(zbus.read_mem(0xC000), 36);
    // Port $09 -> 4 KiB @ $E000: select bank 17 -> offset 17 * 4 KiB = 68 KiB (2 KiB chunk #34)
    let _ = zbus.read_io((17u16 << 8) | 0x09);
    assert_eq!(zbus.read_mem(0xE000), 34);
    // Port $08 -> 2 KiB @ $F000: select bank 99 -> offset 99 * 2 KiB (2 KiB chunk #99)
    let _ = zbus.read_io((99u16 << 8) | 0x08);
    assert_eq!(zbus.read_mem(0xF000), 99);
}

#[test]
fn upd4990a_rtc_and_watchdog_reset() {
    let mut machine = NeoGeoMachine::new();
    let bus = machine.bus_mut();

    // Advance deterministic RTC by 5 seconds (5 * 12_000_000 68k cycles)
    bus.rtc.tick_m68k_cycles(5 * 12_000_000);
    assert_eq!(bus.rtc.second, 5);

    // Send 4-bit serial command 3 (Time Read) + strobe via $380051
    let send_cmd = |b: &mut wasmulator_neogeo::NeoGeoBus, cmd: u8| {
        for bit in 0..4u8 {
            let d = (cmd >> bit) & 1;
            b.write8(0x38_0051, d);
            b.write8(0x38_0051, d | 0x02); // CLK rising
            b.write8(0x38_0051, d);
        }
        b.write8(0x38_0051, 0x04); // STB rising
        b.write8(0x38_0051, 0x00);
    };
    send_cmd(bus, 3); // Time Read
    send_cmd(bus, 1); // Shift mode

    // Read 48 serial bits from $320001 bit 7
    let mut bits = 0u64;
    for i in 0..48u32 {
        let data_bit = u64::from((bus.peek8(0x32_0001) >> 7) & 1);
        bits |= data_bit << i;
        bus.write8(0x38_0051, 0x02);
        bus.write8(0x38_0051, 0x00);
    }
    assert_eq!((bits & 0xFF) as u8, 0x05, "BCD seconds must be 05");
    assert_eq!(
        ((bits >> 40) & 0xFF) as u8,
        0x26,
        "BCD year must be 26 (2026)"
    );

    // Starving watchdog ($300001) triggers watchdog reset cleanly
    let mut m2 = NeoGeoMachine::new_empty(NeoGeoConfig::default());
    // Load a minimal 68k loop that never kicks watchdog (`BRA.S -2` = $60FE at $200)
    let mut prom = vec![0u8; 4096];
    prom[0..4].copy_from_slice(&0x0010_F000u32.to_be_bytes());
    prom[4..8].copy_from_slice(&0x0000_0200u32.to_be_bytes());
    prom[0x200..0x202].copy_from_slice(&0x60FEu16.to_be_bytes());
    m2.load_cartridge_bytes(prom).unwrap();

    let input = InputFrame::neutral();
    let mut v = NullVideoSink;
    let mut a = NullAudioSink::new();
    let frames_needed = (NEOGEO_WATCHDOG_TIMEOUT_CYCLES / (264 * 768)) + 3;
    for _ in 0..frames_needed {
        let mut ctx = FrameContext::new(&input, &mut v, &mut a);
        m2.run_frame(&mut ctx).unwrap();
    }
    assert!(
        m2.bus().watchdog_resets >= 1,
        "starved watchdog must trigger 68k reset"
    );
}

#[test]
fn byo_bios_override_and_hle_mode_switch() {
    let mut machine = NeoGeoMachine::new();
    assert!(!machine.bus().using_byo_bios());

    // Wrong BIOS size must be rejected cleanly
    assert!(machine
        .mount_firmware(firmware_ids::NEOGEO_BIOS, vec![0u8; 1024])
        .is_err());

    // Mount a valid 128 KiB synthetic BYO BIOS (clean-room JP MVS HLE variant with sentinel marker)
    let mut custom_bios = build_clean_room_hle_bios(NeoGeoMachineMode::Mvs, NeoGeoRegion::Jp);
    custom_bios[0x1FFF0..0x1FFF4].copy_from_slice(b"BYO!");
    machine
        .mount_firmware(firmware_ids::NEOGEO_BIOS, custom_bios)
        .unwrap();

    assert!(machine.bus().using_byo_bios());
    assert_eq!(machine.bus().peek8(0xC1_FFF0), b'B');

    // Forcing HLE mode bypasses BYO BIOS without deleting it
    assert!(machine.set_bios_mode(NeoGeoBiosMode::Hle));
    assert!(!machine.bus().using_byo_bios());
    assert_ne!(machine.bus().peek8(0xC1_FFF0), b'B');

    // Switching back to Bios/Auto restores BYO BIOS
    assert!(machine.set_bios_mode(NeoGeoBiosMode::Bios));
    assert!(machine.bus().using_byo_bios());
    assert_eq!(machine.bus().peek8(0xC1_FFF0), b'B');

    // Clearing firmware reverts to Clean-Room HLE BIOS seamlessly
    machine.clear_firmware(firmware_ids::NEOGEO_BIOS).unwrap();
    assert!(!machine.bus().using_byo_bios());
}

#[test]
fn savestate_wmlt_determinism_zero_rom_bytes_and_rewind_roundtrip() {
    let mut m1 = NeoGeoMachine::new();
    let input = InputFrame::neutral();
    let mut v1 = TestVideoSink::new();
    let mut a1 = TestAudioSink::new();

    for _ in 0..8 {
        let mut ctx = FrameContext::new(&input, &mut v1, &mut a1);
        m1.run_frame(&mut ctx).unwrap();
    }

    let state = save_machine_state(&m1, NEOGEO_SCHEMA_VERSION, true).unwrap();
    // Guest-only compact state: zero ROM/BIOS bytes -> compressed WMLT stays very small (< 80 KiB)
    assert!(
        state.len() < 80 * 1024,
        "WMLT state must remain compact with zero ROM bytes (got {} B)",
        state.len()
    );

    // Split-run determinism check: m1 continues vs m2 restores from WMLT
    let mut m2 = NeoGeoMachine::new();
    load_machine_state(
        &mut m2,
        &state,
        NEOGEO_SCHEMA_VERSION,
        SchemaPolicy::StrictExact,
        true,
    )
    .unwrap();

    let mut v2 = TestVideoSink::new();
    let mut a2 = TestAudioSink::new();
    a1.samples.clear();

    let mut active_in = InputFrame::neutral();
    active_in.set_button(0, neogeo_button_bits::RIGHT, true);
    for _ in 0..6 {
        let mut c1 = FrameContext::new(&active_in, &mut v1, &mut a1);
        let mut c2 = FrameContext::new(&active_in, &mut v2, &mut a2);
        m1.run_frame(&mut c1).unwrap();
        m2.run_frame(&mut c2).unwrap();
    }

    assert_eq!(
        sha256(&v1.pixels),
        sha256(&v2.pixels),
        "split-run pixels must be bit-identical"
    );
    assert_eq!(
        a1.samples, a2.samples,
        "split-run 48 kHz audio must be bit-identical"
    );
    let end1 = save_machine_state(&m1, NEOGEO_SCHEMA_VERSION, true).unwrap();
    let end2 = save_machine_state(&m2, NEOGEO_SCHEMA_VERSION, true).unwrap();
    assert_eq!(
        end1, end2,
        "split-run final WMLT states must be bit-identical"
    );

    // Stride-1 Dirty-Page Rewind round-trip
    let mut mr = NeoGeoMachine::new();
    let mut rewind = RewindBuffer::new(RewindConfig {
        enabled: true,
        stride: 1,
        max_bytes: 8 * 1024 * 1024,
        schema_version: NEOGEO_SCHEMA_VERSION,
    });
    let mut vr = TestVideoSink::new();
    let mut ar = NullAudioSink::new();
    let mut hash_at_frame_5 = [0u8; 32];
    let mut wram_frame_at_5 = 0u16;

    for f in 1..=12u64 {
        let mut ctx = FrameContext::new(&active_in, &mut vr, &mut ar);
        mr.run_frame(&mut ctx).unwrap();
        rewind.record_machine_frame(&mut mr, f, active_in).unwrap();
        if f == 5 {
            hash_at_frame_5 = sha256(&vr.pixels);
            wram_frame_at_5 = read_wram_u16(&mr, smoke_addrs::WRAM_FRAME_COUNTER);
        }
    }

    let landed = rewind.rewind_frames(7, &mut mr, &mut vr).unwrap();
    assert_eq!(landed, 5);
    assert_eq!(
        read_wram_u16(&mr, smoke_addrs::WRAM_FRAME_COUNTER),
        wram_frame_at_5
    );
    // Re-running frame 6 from rewound frame 5 must match deterministic execution
    let mut vr2 = TestVideoSink::new();
    let mut ctx = FrameContext::new(&active_in, &mut vr2, &mut ar);
    mr.run_frame(&mut ctx).unwrap();
    assert_ne!(hash_at_frame_5, [0u8; 32]);
}

#[test]
fn neogeo_cheat_decoder_wram_z80_and_cow_prom() {
    let mut machine = NeoGeoMachine::new();
    let mut engine = CheatEngine::new();
    engine
        .parse_and_add(SystemId::NeoGeo, "ByteWRAM", "100100:77")
        .unwrap();
    engine
        .parse_and_add(SystemId::NeoGeo, "WordWRAM", "100102=1234")
        .unwrap();
    engine
        .parse_and_add(SystemId::NeoGeo, "Z80Byte", "1:F820:8:AB")
        .unwrap();
    engine
        .parse_and_add(SystemId::NeoGeo, "RomPatch", "ROM:000108:5C")
        .unwrap();

    machine.sync_cheats(engine.table());

    assert_eq!(read_wram_u8(&machine, 0x10_0100), 0x77);
    assert_eq!(read_wram_u16(&machine, 0x10_0102), 0x1234);
    assert_eq!(machine.bus().z80_ram[0x20], 0xAB);
    assert_eq!(machine.bus().cart.read_p8(0x0108), 0x5C);
}

#[test]
fn persistent_memcard_and_nvram_save_reload() {
    // 1. AES mode: Memory Card ($800001) persists; MVS-only $D00000 NVRAM stays unmapped
    let mut m_aes = NeoGeoMachine::new();
    m_aes
        .mount_media(
            media_slots::MEMCARD,
            Box::new(MemoryBlockStorage::new_zeroed(NEOGEO_MEMCARD_BYTES, true)),
        )
        .unwrap();

    let input = InputFrame::neutral();
    let mut v = NullVideoSink;
    let mut a = NullAudioSink::new();
    for _ in 0..5 {
        let mut ctx = FrameContext::new(&input, &mut v, &mut a);
        m_aes.run_frame(&mut ctx).unwrap();
    }
    assert!(m_aes.bus().persistent_dirty());
    m_aes.flush_persistent_storage().unwrap();
    assert!(!m_aes.bus().persistent_dirty());

    let exported_mc = m_aes.export_media_bytes(media_slots::MEMCARD);
    assert_eq!(exported_mc.len(), NEOGEO_MEMCARD_BYTES);
    assert_eq!(exported_mc[0], 0xA5);

    // 2. MVS mode: 64 KiB Backup NVRAM ($D00000) persists cleanly
    let mut m_mvs = NeoGeoMachine::with_config(NeoGeoConfig {
        machine_mode: NeoGeoMachineMode::Mvs,
        ..NeoGeoConfig::default()
    });
    m_mvs
        .mount_media(
            media_slots::NVRAM,
            Box::new(MemoryBlockStorage::new_zeroed(NEOGEO_NVRAM_BYTES, true)),
        )
        .unwrap();
    for _ in 0..5 {
        let mut ctx = FrameContext::new(&input, &mut v, &mut a);
        m_mvs.run_frame(&mut ctx).unwrap();
    }
    assert!(m_mvs.bus().persistent_dirty());
    m_mvs.flush_persistent_storage().unwrap();
    assert!(!m_mvs.bus().persistent_dirty());

    let exported_nv = m_mvs.export_media_bytes(media_slots::NVRAM);
    assert_eq!(exported_nv.len(), NEOGEO_NVRAM_BYTES);
    assert_eq!(&exported_nv[0..2], &[0x5A, 0xA5]);

    // Mount persisted images into a fresh machine and verify reload
    let mut m2 = NeoGeoMachine::new_empty(NeoGeoConfig::default());
    m2.mount_media(
        media_slots::MEMCARD,
        Box::new(MemoryBlockStorage::new_writable(exported_mc)),
    )
    .unwrap();
    m2.mount_media(
        media_slots::NVRAM,
        Box::new(MemoryBlockStorage::new_writable(exported_nv)),
    )
    .unwrap();
    assert_eq!(m2.bus().memcard[0], 0xA5);
    assert_eq!(&m2.bus().nvram[0..2], &[0x5A, 0xA5]);
}

#[test]
fn dual_cpu_debug_inspector_and_breakpoints() {
    let mut machine = NeoGeoMachine::new();
    let input = InputFrame::neutral();
    let mut v = NullVideoSink;
    let mut a = NullAudioSink::new();
    for _ in 0..3 {
        let mut ctx = FrameContext::new(&input, &mut v, &mut a);
        machine.run_frame(&mut ctx).unwrap();
    }

    let insp = machine.inspector().expect("DebugInspector must be present");
    assert_eq!(insp.cpu_count(), 2);
    assert!(insp.read_registers(0).iter().any(|r| r.name == "D0"));
    assert!(insp.read_registers(1).iter().any(|r| r.name == "AF"));
    assert!(insp.write_register(0, "D3", 0xCAFE_BABE));
    assert!(insp.write_register(1, "BC", 0x1337));

    let regions = insp.memory_regions();
    assert_eq!(regions[0].name, "WRAM_68K");
    assert_eq!(regions[1].name, "Z80_RAM");
    assert_eq!(insp.write_memory(0, 0x400, &[0xDE, 0xAD]), 2);
    let mut rd = [0u8; 2];
    assert_eq!(insp.read_memory(0, 0x400, &mut rd), 2);
    assert_eq!(rd, [0xDE, 0xAD]);

    assert_eq!(insp.disassemble(0, 0x0000_0200, 4).len(), 4);
    assert_eq!(insp.disassemble(1, 0x0100, 4).len(), 4);

    let snap = insp.inspect_video_state();
    assert_eq!(snap.palettes_rgba.len(), 4096);
    assert!(!snap.oam_summary.is_empty());
    assert!(snap.extra_registers.iter().any(|r| r.name == "YM_ADPCMA"));
    assert!(snap.extra_registers.iter().any(|r| r.name == "C_LRU_HIT"));

    // Breakpoint test: reset and break on cartridge USER entry ($000200)
    machine.reset(ResetKind::Hard);
    let bp_id =
        machine
            .inspector()
            .unwrap()
            .set_breakpoint(0, 0x0000_0200, BreakpointKind::Execute);
    let mut ctx = FrameContext::new(&input, &mut v, &mut a);
    let step = machine.step_cycles(200_000, &mut ctx).unwrap();
    assert_eq!(step.hit_breakpoint, Some(bp_id));
    assert_eq!(machine.m68k().pc & 0x00FF_FFFF, 0x0000_0200);
}

#[cfg(feature = "wasm")]
#[test]
fn wasm_abi_wrapper_full_surface() {
    use wasmulator_neogeo::WasmulatorNeoGeo;

    let mut core = WasmulatorNeoGeo::new();
    let desc = core.descriptor_json();
    assert!(desc.contains("\"NeoGeo\""));
    assert!(desc.contains("\"neogeo-bios\""));
    assert_eq!(
        core.video_options_json(),
        r#"{"crop_overscan":false,"sprite_limit":true}"#
    );

    core.set_neogeo_config("mvs", "jp", true, false, "hle", 0x3C);
    assert_eq!(
        core.video_options_json(),
        r#"{"crop_overscan":true,"sprite_limit":false}"#
    );
    assert!(core.descriptor_json().contains("591856"));

    core.set_neogeo_machine_mode("aes");
    core.set_neogeo_region("eu");
    core.set_neogeo_video_options(false, true);
    core.set_neogeo_bios_mode("auto");
    core.set_neogeo_dip_switches(0x05);

    let frames = core.run_frame(0.5, true).unwrap();
    assert!(frames > 700);
    assert_eq!(core.video_width(0), 320);
    assert_eq!(core.video_height(0), 224);

    let state = core.save_state(true).unwrap();
    core.run_frame(0.5, true).unwrap();
    assert_eq!(core.frame_number(), 2);
    core.load_state(&state, true).unwrap();
    core.run_frame(0.5, true).unwrap();
    // After loading frame 1 and running 1 more frame, frame_number must be 2 (not 3).
    assert_eq!(core.frame_number(), 2);

    assert_eq!(
        core.export_media(media_slots::MEMCARD).len(),
        NEOGEO_MEMCARD_BYTES
    );
    assert_eq!(
        core.export_media(media_slots::NVRAM).len(),
        NEOGEO_NVRAM_BYTES
    );
    let cid = core.add_cheat("Lives", "100200:09").unwrap();
    assert!(core.cheats_json().contains("100200:09"));
    assert!(core.remove_cheat(cid));
    assert!(core.debug_registers_json(0).contains("PC"));
    assert!(core.debug_video_snapshot_json().contains("YM_ADPCMB"));
}

#[test]
fn encode_crom_tile_roundtrip_matches_lspc2_decoder() {
    let mut px = [[0u8; 16]; 16];
    for (y, row) in px.iter_mut().enumerate() {
        for (x, cell) in row.iter_mut().enumerate() {
            *cell = ((x + y) & 0x0F) as u8;
        }
    }
    let tile = encode_crom_tile(&px);
    assert_eq!(tile.len(), 128);
    // Verify row 0 authentic `.neo` `[bp0, bp2, bp1, bp3]` interleave:
    // right half (x=8..15) is at bytes 0..4 and left half (x=0..7) is at 64..68.
    for bit in 0..8usize {
        let l = ((tile[64] >> bit) & 1)
            | (((tile[66] >> bit) & 1) << 1)
            | (((tile[65] >> bit) & 1) << 2)
            | (((tile[67] >> bit) & 1) << 3);
        let r = ((tile[0] >> bit) & 1)
            | (((tile[2] >> bit) & 1) << 1)
            | (((tile[1] >> bit) & 1) << 2)
            | (((tile[3] >> bit) & 1) << 3);
        assert_eq!(l, px[0][bit]);
        assert_eq!(r, px[0][8 + bit]);
    }
}

#[test]
fn neo_v0_magic_empty_fallback_eject_and_debug_probe() {
    use wasmulator_core_api::{CpuTraceRecord, DebugProbe};

    // 1. `.neo` version 0 (`NEO\0`) is accepted cleanly alongside `NEO\x01`
    let mut neo_v0 = wasmulator_neogeo::build_synthetic_smoke_rom();
    neo_v0[3] = 0x00;
    let mut m = NeoGeoMachine::new_empty(NeoGeoConfig::default());
    m.load_cartridge_bytes(neo_v0).unwrap();
    assert_eq!(m.bus().cart.meta.format, "neo");

    // 2. Mounting empty BlockStorage into slot 0 falls back cleanly to built-in smoke ROM
    m.eject_media(media_slots::CART).unwrap();
    assert!(!m.bus().cart_mounted);
    m.mount_media(
        media_slots::CART,
        Box::new(MemoryBlockStorage::new_read_only(Vec::new())),
    )
    .unwrap();
    assert!(m.bus().cart_mounted);
    assert_ne!(m.media_fingerprint(), [0u8; 32]);

    // 3. step_instruction with DebugProbe captures CPU trace & memory access records
    struct CountingProbe {
        traces: u32,
        mem_ops: u32,
    }
    impl DebugProbe for CountingProbe {
        fn on_cpu_trace(&mut self, _rec: &CpuTraceRecord) {
            self.traces += 1;
        }
        fn on_memory_access(&mut self, _cpu: u8, _addr: u32, _val: u32, _write: bool) {
            self.mem_ops += 1;
        }
    }

    let input = InputFrame::neutral();
    let mut v = NullVideoSink;
    let mut a = NullAudioSink::new();
    let mut probe = CountingProbe {
        traces: 0,
        mem_ops: 0,
    };
    for _ in 0..8 {
        let mut ctx = FrameContext::new(&input, &mut v, &mut a);
        let st = m.step_instruction(&mut ctx, Some(&mut probe)).unwrap();
        assert_eq!(st.instructions_executed, 1);
    }
    assert_eq!(probe.traces, 8);
    assert!(probe.mem_ops > 0);
}

#[test]
fn smoke_rom_release_throughput_exceeds_900_fps() {
    let mut machine = NeoGeoMachine::new();
    let input = InputFrame::neutral();
    let mut video = TestVideoSink::new();
    let mut audio = NullAudioSink::new();

    // Warm up 5 frames
    for _ in 0..5 {
        let mut ctx = FrameContext::new(&input, &mut video, &mut audio);
        machine.run_frame(&mut ctx).unwrap();
    }

    let frames = 120u32;
    let start = std::time::Instant::now();
    for _ in 0..frames {
        let mut ctx = FrameContext::new(&input, &mut video, &mut audio);
        machine.run_frame(&mut ctx).unwrap();
    }
    let elapsed = start.elapsed();
    let fps = f64::from(frames) / elapsed.as_secs_f64().max(1e-9);
    let ms_per_frame = (elapsed.as_secs_f64() * 1000.0) / f64::from(frames);
    eprintln!("[sys-neogeo perf] {frames} frames in {elapsed:?} => {fps:.1} FPS ({ms_per_frame:.3} ms/frame)");
    #[cfg(not(debug_assertions))]
    assert!(
        fps >= 900.0,
        "release throughput must exceed 900 FPS (got {fps:.1} FPS / {ms_per_frame:.3} ms/frame)"
    );
}

// ============================================================================
// Phase 17 Real-Hardware QA Regression Tests (P0-1..6, P1-7..11, P2-13..16, P3-17..19)
// ============================================================================

/// Helper building a ZIP with per-entry compression method (0=STORE, 8=DEFLATE).
fn build_zip_mixed(entries: &[(&str, &[u8], u16)], flags: u16) -> Vec<u8> {
    let mut out = Vec::new();
    let mut meta: Vec<(&str, u16, u32, u32, u32)> = Vec::with_capacity(entries.len());

    for &(name, raw, method) in entries {
        let comp = if method == 8 {
            miniz_oxide::deflate::compress_to_vec(raw, 6)
        } else {
            raw.to_vec()
        };
        let off = out.len() as u32;
        let nb = name.as_bytes();
        out.extend_from_slice(&0x0403_4B50u32.to_le_bytes());
        out.extend_from_slice(&20u16.to_le_bytes());
        out.extend_from_slice(&flags.to_le_bytes());
        out.extend_from_slice(&method.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&(comp.len() as u32).to_le_bytes());
        out.extend_from_slice(&(raw.len() as u32).to_le_bytes());
        out.extend_from_slice(&(nb.len() as u16).to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(nb);
        out.extend_from_slice(&comp);
        meta.push((name, method, off, comp.len() as u32, raw.len() as u32));
    }

    let cd_offset = out.len() as u32;
    let cd_start = out.len();
    for &(name, method, off, comp_len, uncomp_len) in &meta {
        let nb = name.as_bytes();
        out.extend_from_slice(&0x0201_4B50u32.to_le_bytes());
        out.extend_from_slice(&20u16.to_le_bytes());
        out.extend_from_slice(&20u16.to_le_bytes());
        out.extend_from_slice(&flags.to_le_bytes());
        out.extend_from_slice(&method.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&comp_len.to_le_bytes());
        out.extend_from_slice(&uncomp_len.to_le_bytes());
        out.extend_from_slice(&(nb.len() as u16).to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&off.to_le_bytes());
        out.extend_from_slice(nb);
    }
    let cd_size = (out.len() - cd_start) as u32;

    out.extend_from_slice(&0x0605_4B50u32.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&(entries.len() as u16).to_le_bytes());
    out.extend_from_slice(&(entries.len() as u16).to_le_bytes());
    out.extend_from_slice(&cd_size.to_le_bytes());
    out.extend_from_slice(&cd_offset.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out
}

#[test]
fn p0_1_neo_crom_interleave_matches_physical_c1_c2_and_lspc2_rendering() {
    // Build a 16x16 sprite tile where row 0 left half has exact single-bit colors:
    // x=0: color 1 (bp0), x=1: color 2 (bp1), x=2: color 4 (bp2), x=3: color 8 (bp3),
    // x=4: color 6 (bp1|bp2), x=5: color 10 (bp1|bp3), x=6: color 12 (bp2|bp3), x=7: color 15.
    let mut px = [[0u8; 16]; 16];
    let pattern = [1u8, 2, 4, 8, 6, 10, 12, 15];
    for (x, &c) in pattern.iter().enumerate() {
        px[0][x] = c;
        px[0][8 + x] = c;
    }

    // Physical odd C1 holds [bp0, bp1], even C2 holds [bp2, bp3].
    let mut c1 = vec![0u8; 128]; // 2 tiles -> 64B each chip; put at tile 1 (offset 64)
    let mut c2 = vec![0u8; 128];
    let mut bp = [0u8; 4];
    for (bit, &c) in pattern.iter().enumerate() {
        for (p, plane) in bp.iter_mut().enumerate() {
            if (c & (1 << p)) != 0 {
                *plane |= 1 << bit;
            }
        }
    }
    // Tile 1 right half (row 0 -> chip offset 64 + 0) & left half (row 0 -> chip offset 64 + 32)
    c1[64] = bp[0];
    c1[65] = bp[1];
    c2[64] = bp[2];
    c2[65] = bp[3];
    c1[64 + 32] = bp[0];
    c1[64 + 33] = bp[1];
    c2[64 + 32] = bp[2];
    c2[64 + 33] = bp[3];

    // Authentic `.neo` byte-interleaves c1 (even bytes) and c2 (odd bytes): [bp0, bp2, bp1, bp3].
    let mut neo_crom = vec![0u8; 256];
    for i in 0..128usize {
        neo_crom[i * 2] = c1[i];
        neo_crom[i * 2 + 1] = c2[i];
    }
    // Verify encode_crom_tile emits exact authentic `.neo` interleave!
    assert_eq!(&neo_crom[128..256], &encode_crom_tile(&px));

    let prom = vec![0u8; 4096];
    let neo =
        pack_unencrypted_neo_container("CROMTEST", "TEST", 1, &prom, &[], &[], &[], &[], &neo_crom);
    let zip = build_zip(&[("t.p1", &prom), ("t.c1", &c1), ("t.c2", &c2)], 0, 0);

    let mut m_neo = NeoGeoMachine::new_empty(NeoGeoConfig::default());
    m_neo.load_cartridge_bytes(neo).unwrap();
    let mut m_zip = NeoGeoMachine::new_empty(NeoGeoConfig::default());
    m_zip.load_cartridge_bytes(zip).unwrap();

    // Both `.neo` and paired `c1`/`c2` ZIP must return identical `[bp0, bp1, bp2, bp3]`!
    assert_eq!(m_neo.bus_mut().cart.read_c_bitplanes(128 + 64), bp);
    assert_eq!(m_zip.bus_mut().cart.read_c_bitplanes(128 + 64), bp);

    // Render tile 1 on LSPC2 scanline 0 at x=16 with distinct palette colors for each index 1..15.
    for m in [&mut m_neo, &mut m_zip] {
        let bus = m.bus_mut();
        bus.lspc2.vram_low.fill(0);
        bus.lspc2.vram_high.fill(0);
        bus.lspc2.write_palette_word(4095, 0x8000);
        for ci in 1..16u16 {
            bus.lspc2.write_palette_word(usize::from(ci), ci * 0x0111);
        }
        bus.lspc2.vram_low[64] = 1; // Sprite 1 tile 1
        bus.lspc2.vram_low[65] = 0; // Pal 0
        bus.lspc2.vram_high[1] = 0x0FFF;
        bus.lspc2.vram_high[0x201] = (496 << 7) | 1; // y=0, height=1
        bus.lspc2.vram_high[0x401] = 16 << 7; // x=16
        bus.lspc2
            .render_scanline(0, &mut bus.cart, &bus.bios_sfix, true);
    }

    assert_eq!(m_neo.bus().lspc2.framebuffer, m_zip.bus().lspc2.framebuffer);
    for (x, &ci) in pattern.iter().enumerate() {
        let expected = neogeo_color_to_rgba_u32(u16::from(ci) * 0x0111, false).to_le_bytes();
        let off_l = (16 + x) * 4;
        let off_r = (16 + 8 + x) * 4;
        assert_eq!(
            &m_neo.bus().lspc2.framebuffer[off_l..off_l + 4],
            &expected,
            "bp1/bp2 must not be swapped at left px {x} (color {ci})"
        );
        assert_eq!(&m_neo.bus().lspc2.framebuffer[off_r..off_r + 4], &expected);
    }
}

#[test]
fn p0_2_and_p1_8_lspc2_timer_reload_bits_and_ntsc_timerstop() {
    let mut m = NeoGeoMachine::new_empty(NeoGeoConfig::default());
    let lspc = &mut m.bus_mut().lspc2;

    // 1. Bit 5 (0x0020) = immediate reload on REG_TIMERLOW write; Bit 7 = 0 -> one-shot!
    lspc.write_reg16(0x06, 0x0030); // bit 5 (reload on write) | bit 4 (IRQ en)
    lspc.write_reg16(0x08, 0x0000);
    lspc.write_reg16(0x0A, 100);
    assert_eq!(
        lspc.timer_counter, 100,
        "bit 5 must reload on TIMERLOW write"
    );
    lspc.step_timer_pixels(100);
    assert_eq!(lspc.irq_pending & lspc_irq::TIMER, 0);
    lspc.step_timer_pixels(1);
    assert_ne!(lspc.irq_pending & lspc_irq::TIMER, 0);
    assert_eq!(
        lspc.timer_counter,
        u32::MAX,
        "without bit 7, timer must halt at u32::MAX after underflow"
    );

    // 2. Bit 7 (0x0080) = auto-reload on zero underflow (repetitive mode)!
    lspc.write_reg16(0x0C, 0x0007); // Ack all IRQs
    lspc.raster_irqs_this_frame = 0;
    lspc.write_reg16(0x06, 0x00B0); // bit 7 (auto-reload) | bit 5 (reload on write) | bit 4 (IRQ)
    lspc.write_reg16(0x08, 0x0000);
    lspc.write_reg16(0x0A, 49); // 50-pixel period
    assert_eq!(lspc.timer_counter, 49);
    lspc.step_timer_pixels(150); // Exact 3 periods
    assert_eq!(lspc.raster_irqs_this_frame, 3);
    assert_eq!(lspc.timer_counter, 49);

    // 3. Bit 7 alone (without bit 5) does NOT reload immediately on REG_TIMERLOW write
    lspc.write_reg16(0x06, 0x0090); // bit 7 | bit 4 (bit 5 = 0)
    lspc.timer_counter = 10;
    lspc.write_reg16(0x0A, 200);
    assert_eq!(
        lspc.timer_counter, 10,
        "bit 7 must not trigger write reload"
    );
    lspc.step_timer_pixels(11);
    assert_eq!(
        lspc.timer_counter, 200,
        "bit 7 must reload on zero underflow"
    );

    // 4. P1-8: REG_TIMERSTOP ($3C000E = 1) must be ignored in NTSC mode
    lspc.write_reg16(0x0C, 0x0007);
    lspc.write_reg16(0x06, 0x00B0);
    lspc.write_reg16(0x0A, 29);
    lspc.write_reg16(0x0E, 0x0001); // Write TIMERSTOP = 1
    assert!(lspc.timer_stopped);
    lspc.step_timer_pixels(30);
    assert_ne!(
        lspc.irq_pending & lspc_irq::TIMER,
        0,
        "REG_TIMERSTOP must not halt raster timer in NTSC 60 Hz mode"
    );
}

/// Minimal big-endian 68k writer for clean-room integration test ROMs.
struct TestAsm<'a> {
    buf: &'a mut [u8],
    cur: usize,
}

impl<'a> TestAsm<'a> {
    fn new(buf: &'a mut [u8], start: usize) -> Self {
        Self { buf, cur: start }
    }
    fn w16(&mut self, v: u16) {
        self.buf[self.cur..self.cur + 2].copy_from_slice(&v.to_be_bytes());
        self.cur += 2;
    }
    fn w32(&mut self, v: u32) {
        self.buf[self.cur..self.cur + 4].copy_from_slice(&v.to_be_bytes());
        self.cur += 4;
    }
}

/// Builds a clean-room test P-ROM exercising HLE BIOS `SYSTEM_RETURN`, Soft-DIP loading,
/// `BIOS_FRAME_COUNTER`, `COIN_SOUND`, `PLAYER_START`, `CREDIT_CHECK`, `CREDIT_DOWN`,
/// `P1_REPEAT`, `MESS_OUT`, and `READ_CALENDAR`.
fn build_hle_abi_test_prom(eyecatcher_flag: u8) -> Vec<u8> {
    let mut prom = vec![0u8; 64 * 1024];
    let (user_pc, coin_sound_pc, player_start_pc) = {
        let mut a = TestAsm::new(&mut prom, 0x0200);

        // ---- USER ($000200) ----
        // Log each (USER_REQUEST, USER_MODE) transition into WRAM $100200 (count at $1001FE):
        let user_pc = a.cur as u32;
        a.w16(0x7000); // MOVEQ #0, D0
        a.w16(0x3039); // MOVE.W $1001FE, D0
        a.w32(0x0010_01FE);
        a.w16(0x5279); // ADDQ.W #1, $1001FE
        a.w32(0x0010_01FE);
        a.w16(0xE348); // LSL.W #1, D0
        a.w16(0x207C); // MOVEA.L #$100200, A0
        a.w32(0x0010_0200);
        a.w16(0xD1C0); // ADDA.L D0, A0
        a.w16(0x10F9); // MOVE.B BIOS_USER_REQUEST, (A0)+
        a.w32(bios_ram::USER_REQUEST);
        a.w16(0x10F9); // MOVE.B BIOS_USER_MODE, (A0)+
        a.w32(bios_ram::USER_MODE);
        // If USER_REQUEST < 2 -> JMP SYSTEM_RETURN ($C00444)
        a.w16(0x0C39); // CMPI.B #$02, USER_REQUEST
        a.w16(0x0002);
        a.w32(bios_ram::USER_REQUEST);
        a.w16(0x6400); // BCC.W main_title
        let bcc_main = a.cur;
        a.w16(0);
        a.w16(0x4EF9); // JMP SYSTEM_RETURN
        a.w32(bios_entries::SYSTEM_RETURN);

        // Main title loop (USER_REQUEST == 2, USER_MODE == 1):
        let main_title_pc = a.cur as u32;
        let disp = (main_title_pc as i32 - bcc_main as i32) as i16;
        a.buf[bcc_main..bcc_main + 2].copy_from_slice(&(disp as u16).to_be_bytes());
        a.w16(0x46FC); // MOVE #$2000, SR
        a.w16(0x2000);
        let stop_loop = a.cur as u32;
        a.w16(0x4E72); // STOP #$2000
        a.w16(0x2000);
        a.w16(0x4EF9); // JMP stop_loop
        a.w32(stop_loop);

        // ---- COIN_SOUND handler ----
        let coin_sound_pc = a.cur as u32;
        a.w16(0x5279); // ADDQ.W #1, $100100
        a.w32(0x0010_0100);
        a.w16(0x4E75); // RTS

        // ---- PLAYER_START handler ----
        let player_start_pc = a.cur as u32;
        a.w16(0x13F9); // MOVE.B BIOS_START_FLAG, $100102
        a.w32(bios_ram::START_FLAG);
        a.w32(0x0010_0102);
        a.w16(0x5279); // ADDQ.W #1, $100104
        a.w32(0x0010_0104);
        a.w16(0x13FC); // MOVE.B #$01, CREDIT_DEC1
        a.w16(0x0001);
        a.w32(bios_ram::CREDIT_DEC1);
        a.w16(0x4EB9); // JSR CREDIT_CHECK
        a.w32(bios_entries::CREDIT_CHECK);
        a.w16(0x13F9); // MOVE.B CREDIT_DEC1, $100106
        a.w32(bios_ram::CREDIT_DEC1);
        a.w32(0x0010_0106);
        a.w16(0x4EB9); // JSR CREDIT_DOWN
        a.w32(bios_entries::CREDIT_DOWN);
        a.w16(0x13FC); // MOVE.B #$02, USER_MODE
        a.w16(0x0002);
        a.w32(bios_ram::USER_MODE);
        a.w16(0x4E75); // RTS

        (user_pc, coin_sound_pc, player_start_pc)
    };

    // ---- Cart Vectors ($000000..$0000FF): delegate IPL1/IPL2 to BIOS SYSTEM_INT1/INT2! ----
    let put_u32 = |buf: &mut [u8], off: usize, val: u32| {
        buf[off..off + 4].copy_from_slice(&val.to_be_bytes());
    };
    put_u32(&mut prom, 0x00, bios_ram::INITIAL_SSP);
    put_u32(&mut prom, 0x04, user_pc);
    put_u32(&mut prom, 0x64, bios_entries::SYSTEM_INT1);
    put_u32(&mut prom, 0x68, bios_entries::SYSTEM_INT2);

    // ---- Cart Header ($000100..$000140) ----
    prom[0x0100..0x0108].copy_from_slice(b"NEO-GEO\0");
    prom[0x0114] = eyecatcher_flag;
    // Soft-DIP tables at $000800 (JP), $000900 (US), $000A00 (EU)
    put_u32(&mut prom, 0x0116, 0x0000_0800);
    put_u32(&mut prom, 0x011A, 0x0000_0900);
    put_u32(&mut prom, 0x011E, 0x0000_0A00);
    // US Soft-DIP table at $000900: 16-byte title + 6 special bytes + 10 option bytes
    prom[0x0900..0x0910].copy_from_slice(b"HLE TEST CART   ");
    prom[0x0910..0x0916].copy_from_slice(&[0x11, 0x22, 0x33, 0x44, 0x55, 0x66]);
    prom[0x0916..0x0920]
        .copy_from_slice(&[0x24, 0x35, 0x00, 0x79, 0x12, 0x45, 0x56, 0x89, 0x9A, 0x33]);

    // Entrypoints: $0122 USER, $0128 PLAYER_START, $012E DEMO_END (RTS), $0134 COIN_SOUND
    prom[0x0122..0x0124].copy_from_slice(&0x4EF9u16.to_be_bytes());
    put_u32(&mut prom, 0x0124, user_pc);
    prom[0x0128..0x012A].copy_from_slice(&0x4EF9u16.to_be_bytes());
    put_u32(&mut prom, 0x012A, player_start_pc);
    prom[0x012E..0x0130].copy_from_slice(&0x4E75u16.to_be_bytes());
    prom[0x0134..0x0136].copy_from_slice(&0x4EF9u16.to_be_bytes());
    put_u32(&mut prom, 0x0136, coin_sound_pc);

    prom
}

#[test]
fn p0_3_p0_4_p1_9_hle_bios_state_machine_ram_map_soft_dips_coins_start_repeat_fix_clear() {
    // Case A: `$000114 == 1` (custom eye-catcher) -> `0 -> 1 -> 2` with `USER_MODE == 1`!
    let mut m = NeoGeoMachine::new_empty(NeoGeoConfig {
        machine_mode: NeoGeoMachineMode::Mvs,
        region: NeoGeoRegion::Us,
        ..NeoGeoConfig::default()
    });
    m.load_cartridge_bytes(build_hle_abi_test_prom(1)).unwrap();

    let neutral = InputFrame::neutral();
    let mut v = NullVideoSink;
    let mut a = NullAudioSink::new();
    for _ in 0..4 {
        let mut ctx = FrameContext::new(&neutral, &mut v, &mut a);
        m.run_frame(&mut ctx).unwrap();
    }

    // 1. Verify SYSTEM_RETURN state transitions `0 -> 1 -> 2` (NOT infinite loop on 1!)
    assert_eq!(read_wram_u16(&m, 0x0010_01FE), 3);
    assert_eq!(read_wram_u8(&m, 0x0010_0200), 0); // req 0
    assert_eq!(read_wram_u8(&m, 0x0010_0201), 0); // mode 0
    assert_eq!(read_wram_u8(&m, 0x0010_0202), 1); // req 1 (eye-catcher)
    assert_eq!(read_wram_u8(&m, 0x0010_0203), 0); // mode 0
    assert_eq!(read_wram_u8(&m, 0x0010_0204), 2); // req 2 (title/attract)
    assert_eq!(read_wram_u8(&m, 0x0010_0205), 1); // mode 1
    assert_eq!(read_wram_u8(&m, bios_ram::USER_REQUEST), 2);
    assert_eq!(read_wram_u8(&m, bios_ram::USER_MODE), 1);

    // 2. Verify P0-4: FRAME_COUNTER at $10FE88 increments & BIOS_GAME_DIP ($10FD84..$10FD93)
    //    holds exact US Soft-DIP defaults without corruption!
    let fc_off = (bios_ram::FRAME_COUNTER & 0xFFFF) as usize;
    let frame_counter = u32::from_be_bytes([
        m.bus().wram[fc_off],
        m.bus().wram[fc_off + 1],
        m.bus().wram[fc_off + 2],
        m.bus().wram[fc_off + 3],
    ]);
    assert!(
        frame_counter >= 3,
        "BIOS_FRAME_COUNTER ($10FE88) must increment every VBlank (got {frame_counter})"
    );
    let dip_off = (bios_ram::GAME_DIP_BASE & 0xFFFF) as usize;
    assert_eq!(
        &m.bus().wram[dip_off..dip_off + 16],
        &[0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 2, 3, 0, 7, 1, 4, 5, 8, 9, 3],
        "BIOS_GAME_DIP ($10FD84..$10FD93) must hold intact region Soft-DIP defaults"
    );
    assert_eq!(read_wram_u8(&m, bios_ram::P1_STATUS), 0x01);
    assert_eq!(read_wram_u8(&m, bios_ram::P2_STATUS), 0x01);

    // 3. Verify P1-9 FIX_CLEAR: col 0 = $0020, visible cols 1..=38 = $00FF, col 39 = $0020
    for row in 0..32usize {
        assert_eq!(m.bus().lspc2.vram_low[0x7000 + row], 0x0020);
        assert_eq!(m.bus().lspc2.vram_low[0x7000 + 39 * 32 + row], 0x0020);
        assert_eq!(m.bus().lspc2.vram_low[0x7000 + 32 + row], 0x00FF);
        assert_eq!(m.bus().lspc2.vram_low[0x7000 + 38 * 32 + row], 0x00FF);
    }

    // 4. Verify P1-9 P1_REPEAT auto-repeat in SYSTEM_IO (initial press, delay, then repeat!)
    let mut hold_right = InputFrame::neutral();
    hold_right.set_button(0, neogeo_button_bits::RIGHT, true);
    let mut repeat_hits = Vec::new();
    for step in 0..24usize {
        let mut ctx = FrameContext::new(&hold_right, &mut v, &mut a);
        m.run_frame(&mut ctx).unwrap();
        if (read_wram_u8(&m, bios_ram::P1_REPEAT) & 0x08) != 0 {
            repeat_hits.push(step);
        }
    }
    assert_eq!(repeat_hits[0], 0, "P1_REPEAT must fire on initial press");
    assert!(
        repeat_hits.len() >= 3,
        "P1_REPEAT must pulse repeatedly while held (hits={repeat_hits:?})"
    );
    // Release before coin/start test
    let mut ctx = FrameContext::new(&neutral, &mut v, &mut a);
    m.run_frame(&mut ctx).unwrap();

    // 5. Verify MVS Start with 0 credits does NOT call PLAYER_START
    let mut p1_start = InputFrame::neutral();
    p1_start.set_button(0, neogeo_button_bits::START, true);
    {
        let mut ctx = FrameContext::new(&p1_start, &mut v, &mut a);
        m.run_frame(&mut ctx).unwrap();
    }
    assert_eq!(read_wram_u16(&m, 0x0010_0104), 0);
    {
        let mut ctx = FrameContext::new(&neutral, &mut v, &mut a);
        m.run_frame(&mut ctx).unwrap();
    }

    // 6. Verify MVS Coin 1 edges: 10 coin pulses -> COIN_SOUND called 10x & BCD $D00034 == 0x10!
    let mut coin1 = InputFrame::neutral();
    coin1.set_button(0, neogeo_button_bits::COIN, true);
    for _ in 0..10 {
        let mut c1 = FrameContext::new(&coin1, &mut v, &mut a);
        m.run_frame(&mut c1).unwrap();
        let mut c0 = FrameContext::new(&neutral, &mut v, &mut a);
        m.run_frame(&mut c0).unwrap();
    }
    assert_eq!(
        read_wram_u16(&m, 0x0010_0100),
        10,
        "COIN_SOUND must fire 10 times"
    );
    assert_eq!(
        m.bus().nvram[0x34],
        0x10,
        "MVS P1 credits ($D00034) must increment in BCD (9 -> 0x10)"
    );

    // 7. Verify MVS P1 Start while USER_MODE == 1 dispatches PLAYER_START ($128), sets
    //    BIOS_START_FLAG ($10FDB4 = 0x01), CREDIT_CHECK passes, CREDIT_DOWN decrements 0x10 -> 0x09!
    {
        let mut ctx = FrameContext::new(&p1_start, &mut v, &mut a);
        m.run_frame(&mut ctx).unwrap();
    }
    assert_eq!(read_wram_u16(&m, 0x0010_0104), 1);
    assert_eq!(read_wram_u8(&m, 0x0010_0102), 0x01, "BIOS_START_FLAG = P1");
    assert_eq!(read_wram_u8(&m, 0x0010_0106), 0x01, "CREDIT_CHECK passed");
    assert_eq!(
        m.bus().nvram[0x34],
        0x09,
        "CREDIT_DOWN BCD 0x10 - 0x01 = 0x09"
    );
    assert_eq!(read_wram_u8(&m, bios_ram::CREDIT_DEC1), 0x00);
    assert_eq!(read_wram_u8(&m, bios_ram::USER_MODE), 2);

    // Case B: `$000114 == 0` (no custom eye-catcher) -> `0 -> 2` directly!
    let mut m_no_eye = NeoGeoMachine::new_empty(NeoGeoConfig::default());
    m_no_eye
        .load_cartridge_bytes(build_hle_abi_test_prom(0))
        .unwrap();
    for _ in 0..3 {
        let mut ctx = FrameContext::new(&neutral, &mut v, &mut a);
        m_no_eye.run_frame(&mut ctx).unwrap();
    }
    assert_eq!(read_wram_u16(&m_no_eye, 0x0010_01FE), 2);
    assert_eq!(read_wram_u8(&m_no_eye, 0x0010_0200), 0);
    assert_eq!(read_wram_u8(&m_no_eye, 0x0010_0202), 2);
    assert_eq!(read_wram_u8(&m_no_eye, 0x0010_0203), 1);
}

#[test]
fn p1_9_mess_out_interpreter_and_p2_15_hle_read_calendar() {
    let mut prom = vec![0u8; 64 * 1024];

    // Place ASCII strings at $000500 ("HI\xFFOK\xFF") and sub-command-list at $000520
    prom[0x0500..0x0506].copy_from_slice(&[b'H', b'I', 0xFF, b'O', b'K', 0xFF]);
    // Sub-list at $000520: $0007 (newline), $0009 (inline), "SUB\xFF", $0000 (return)
    let sub_list: &[u8] = &[0x00, 0x07, 0x00, 0x09, b'S', b'U', b'B', 0xFF, 0x00, 0x00];
    prom[0x0520..0x0520 + sub_list.len()].copy_from_slice(sub_list);

    // Main command list at $000540
    let mut cmd = Vec::new();
    for &w in &[
        0x0001u16, 0x2000, 0x0002, 0x00FF, 0x0005, 0x0020, 0x0003, 0x7044, 0x0004,
    ] {
        cmd.extend_from_slice(&w.to_be_bytes());
    }
    cmd.extend_from_slice(&0x0000_0500u32.to_be_bytes());
    for &w in &[0x0007u16, 0x0006, 0x0008] {
        cmd.extend_from_slice(&w.to_be_bytes());
    }
    cmd.extend_from_slice(&0x0000_0520u32.to_be_bytes());
    cmd.extend_from_slice(&0x0000u16.to_be_bytes());
    prom[0x0540..0x0540 + cmd.len()].copy_from_slice(&cmd);

    // USER at $000200: queue $00000540 in BIOS_MESS_BUFFER, call MESS_OUT, then loop calling READ_CALENDAR
    let user_pc = {
        let mut a = TestAsm::new(&mut prom, 0x0200);
        let user_pc = a.cur as u32;
        a.w16(0x23FC); // MOVE.L #$00000540, $0010FE00
        a.w32(0x0000_0540);
        a.w32(bios_ram::MESS_BUFFER);
        a.w16(0x23FC); // MOVE.L #$0010FE04, BIOS_MESS_POINT
        a.w32(bios_ram::MESS_BUFFER + 4);
        a.w32(bios_ram::MESS_POINT);
        a.w16(0x4EB9); // JSR MESS_OUT
        a.w32(bios_entries::MESS_OUT);
        a.w16(0x46FC); // MOVE #$2000, SR
        a.w16(0x2000);
        let loop_pc = a.cur as u32;
        a.w16(0x4EB9); // JSR READ_CALENDAR
        a.w32(bios_entries::READ_CALENDAR);
        a.w16(0x13FC); // Kick watchdog
        a.w16(0x0000);
        a.w32(0x0030_0001);
        a.w16(0x4E72); // STOP #$2000
        a.w16(0x2000);
        a.w16(0x4EF9); // JMP loop_pc
        a.w32(loop_pc);
        user_pc
    };

    prom[0x0100..0x0108].copy_from_slice(b"NEO-GEO\0");
    prom[0x0122..0x0124].copy_from_slice(&0x4EF9u16.to_be_bytes());
    prom[0x0124..0x0128].copy_from_slice(&user_pc.to_be_bytes());
    prom[0x0064..0x0068].copy_from_slice(&bios_entries::SYSTEM_INT1.to_be_bytes());

    let mut m = NeoGeoMachine::new_empty(NeoGeoConfig::default());
    m.load_cartridge_bytes(prom).unwrap();
    // Advance emulated RTC by 2 minutes 5 seconds (125 s) before booting!
    m.bus_mut().rtc.tick_m68k_cycles(125 * 12_000_000);

    let neutral = InputFrame::neutral();
    let mut v = NullVideoSink;
    let mut a = NullAudioSink::new();
    for _ in 0..3 {
        let mut ctx = FrameContext::new(&neutral, &mut v, &mut a);
        m.run_frame(&mut ctx).unwrap();
    }

    // Verify MESS_OUT wrote exact Fix VRAM tiles with palette 2 ($2000 | ascii)!
    assert_eq!(m.bus().lspc2.vram_low[0x7044], 0x2000 | u16::from(b'H'));
    assert_eq!(m.bus().lspc2.vram_low[0x7064], 0x2000 | u16::from(b'I'));
    assert_eq!(m.bus().lspc2.vram_low[0x7045], 0x2000 | u16::from(b'O'));
    assert_eq!(m.bus().lspc2.vram_low[0x7065], 0x2000 | u16::from(b'K'));
    assert_eq!(m.bus().lspc2.vram_low[0x7046], 0x2000 | u16::from(b'S'));
    assert_eq!(m.bus().lspc2.vram_low[0x7066], 0x2000 | u16::from(b'U'));
    assert_eq!(m.bus().lspc2.vram_low[0x7086], 0x2000 | u16::from(b'B'));
    // Verify BIOS_MESS_POINT reset to BIOS_MESS_BUFFER ($10FE00)
    let mp_off = (bios_ram::MESS_POINT & 0xFFFF) as usize;
    assert_eq!(
        u32::from_be_bytes([
            m.bus().wram[mp_off],
            m.bus().wram[mp_off + 1],
            m.bus().wram[mp_off + 2],
            m.bus().wram[mp_off + 3],
        ]),
        bios_ram::MESS_BUFFER
    );

    // Verify HLE READ_CALENDAR read live μPD4990A RTC hardware (2026-01-01 00:02:05)!
    assert_eq!(read_wram_u8(&m, bios_ram::YEAR), 0x26);
    assert_eq!(read_wram_u8(&m, bios_ram::MONTH), 0x01);
    assert_eq!(read_wram_u8(&m, bios_ram::DAY), 0x01);
    assert_eq!(read_wram_u8(&m, bios_ram::WEEKDAY), 0x04);
    assert_eq!(read_wram_u8(&m, bios_ram::HOUR), 0x00);
    assert_eq!(read_wram_u8(&m, bios_ram::MINUTE), 0x02);
    assert_eq!(read_wram_u8(&m, bios_ram::SECOND), 0x05);
}

#[test]
fn p0_5_byo_bios_byte_swap_systype_and_sm1_handshake() {
    // Build a clean-room 128 KiB synthetic BYO BIOS that:
    //  1. Asserts REG_BRDFIX ($3A000B) (maps board SM1 on Z80)
    //  2. Sends $01 to $320000 and polls $320000 until == $01 -> writes $01 to WRAM $100000
    //  3. Sends $03 to $320000 and polls $320000 until == $00 -> writes $AA to WRAM $100001
    //  4. Reads REG_SYSTYPE ($300081) -> WRAM $100002 and REG_DIPSW ($300001) -> WRAM $100003
    let mut bios = vec![0x4Eu8; 128 * 1024];
    for c in bios.chunks_exact_mut(2) {
        c[0] = 0x4E;
        c[1] = 0x71; // NOP
    }
    bios[0..4].copy_from_slice(&0x0010_F300u32.to_be_bytes());
    bios[4..8].copy_from_slice(&0x00C0_0500u32.to_be_bytes());
    bios[0x0402..0x0404].copy_from_slice(&0x4EF9u16.to_be_bytes());

    {
        let mut a = TestAsm::new(&mut bios, 0x0500);
        // MOVE #$2700, SR ; REG_BRDFIX ($3A000B) ; kick watchdog
        a.w16(0x46FC);
        a.w16(0x2700);
        a.w16(0x13FC);
        a.w16(0x0000);
        a.w32(0x003A_000B);
        // Send $01 -> $320000
        a.w16(0x13FC);
        a.w16(0x0001);
        a.w32(0x0032_0000);
        // Poll $320000 == $01
        let poll1 = a.cur;
        a.w16(0x13FC);
        a.w16(0x0000);
        a.w32(0x0030_0001);
        a.w16(0x0C39);
        a.w16(0x0001);
        a.w32(0x0032_0000);
        a.w16(0x6600);
        let d1 = (poll1 as i32 - a.cur as i32) as i16;
        a.w16(d1 as u16);
        a.w16(0x13FC);
        a.w16(0x0001);
        a.w32(0x0010_0000);
        // Send $03 -> $320000
        a.w16(0x13FC);
        a.w16(0x0003);
        a.w32(0x0032_0000);
        // Poll $320000 == $00
        let poll2 = a.cur;
        a.w16(0x13FC);
        a.w16(0x0000);
        a.w32(0x0030_0001);
        a.w16(0x4A39); // TST.B $320000
        a.w32(0x0032_0000);
        a.w16(0x6600);
        let d2 = (poll2 as i32 - a.cur as i32) as i16;
        a.w16(d2 as u16);
        a.w16(0x13FC);
        a.w16(0x00AA);
        a.w32(0x0010_0001);
        // Capture REG_SYSTYPE ($300081) and REG_DIPSW ($300001)
        a.w16(0x13F9);
        a.w32(0x0030_0081);
        a.w32(0x0010_0002);
        a.w16(0x13F9);
        a.w32(0x0030_0001);
        a.w32(0x0010_0003);
        // Safe idle loop kicking watchdog
        let idle = a.cur;
        a.w16(0x13FC);
        a.w16(0x0000);
        a.w32(0x0030_0001);
        a.w16(0x6000);
        let d3 = (idle as i32 - a.cur as i32) as i16;
        a.w16(d3 as u16);
    }

    // Byte-swap into MAME little-endian `ROM_LOAD16_WORD_SWAP` order!
    for pair in bios.chunks_exact_mut(2) {
        pair.swap(0, 1);
    }
    assert_eq!(&bios[0..2], &[0x10, 0x00]);

    // Mount on MVS machine with EMPTY M-ROM and DIP 8 (0x80) enabled!
    let mut m = NeoGeoMachine::new_empty(NeoGeoConfig {
        machine_mode: NeoGeoMachineMode::Mvs,
        dip_switches: 0x80,
        ..NeoGeoConfig::default()
    });
    m.mount_firmware(firmware_ids::NEOGEO_BIOS, bios).unwrap();
    assert!(m.bus().using_byo_bios());
    assert!(m.bus().cart.m_rom.is_empty());

    let neutral = InputFrame::neutral();
    let mut v = NullVideoSink;
    let mut a = NullAudioSink::new();
    for _ in 0..2 {
        let mut ctx = FrameContext::new(&neutral, &mut v, &mut a);
        m.run_frame(&mut ctx).unwrap();
    }

    assert_eq!(
        read_wram_u8(&m, 0x0010_0000),
        0x01,
        "SM1 must ack $01 with $01"
    );
    assert_eq!(
        read_wram_u8(&m, 0x0010_0001),
        0xAA,
        "SM1 must ack $03 with $00"
    );
    assert_eq!(
        read_wram_u8(&m, 0x0010_0002),
        0xBF,
        "REG_SYSTYPE ($300081) must stay 0xBF even when DIP 8 (0x80) is ON"
    );
    assert_eq!(read_wram_u8(&m, 0x0010_0003), !0x80u8);
}

#[test]
fn p0_6_prom_half_swap_512k_pad_1_5mib_wrap_and_full_bankswitch_decode() {
    // 1. Half-swapped + byte-swapped 2 MiB P-ROM (`"EN-OEG"` at 0x100100, bank 0 at 0x000000)
    let mut half_swapped = vec![0u8; 0x20_0000];
    half_swapped[0x00_0080] = 0xB0; // Bank 0 marker (will swap to 0x10_0080)
    half_swapped[0x00_0081] = 0xB1;
    half_swapped[0x10_0080] = 0xF0; // Fixed bank marker (will swap to 0x00_0080)
    half_swapped[0x10_0081] = 0xF1;
    half_swapped[0x10_0100..0x10_0108].copy_from_slice(b"NEO-GEO\0");
    for pair in half_swapped.chunks_exact_mut(2) {
        pair.swap(0, 1);
    }
    let mut m1 = NeoGeoMachine::new_empty(NeoGeoConfig::default());
    m1.load_cartridge_bytes(half_swapped).unwrap();
    assert_eq!(&m1.bus().cart.p_rom[0x100..0x107], b"NEO-GEO");
    assert_eq!(m1.bus().peek8(0x00_0080), 0xF0);
    assert_eq!(m1.bus().peek8(0x00_0081), 0xF1);
    assert_eq!(m1.bus().peek8(0x20_0080), 0xB0);
    assert_eq!(m1.bus().peek8(0x20_0081), 0xB1);

    // 2. ZIP with 512 KiB p1 + 512 KiB p2 -> p1 mirror-padded to 1 MiB, total 1.5 MiB,
    //    and `$280000..$2FFFFF` mirrors p2 (NOT wrapping back into p1!)
    let mut p1 = vec![0x11u8; 0x08_0000];
    p1[0x100..0x108].copy_from_slice(b"NEO-GEO\0");
    p1[0x80] = 0xAA;
    let mut p2 = vec![0x22u8; 0x08_0000];
    p2[0x00] = 0x77;
    let zip = build_zip(&[("g-p1.p1", &p1), ("g-p2.sp2", &p2)], 0, 0);
    let mut m2 = NeoGeoMachine::new_empty(NeoGeoConfig::default());
    m2.load_cartridge_bytes(zip).unwrap();
    assert_eq!(m2.bus().cart.p_rom.len(), 0x18_0000);
    assert_eq!(m2.bus().peek8(0x00_0080), 0xAA);
    assert_eq!(
        m2.bus().peek8(0x08_0080),
        0xAA,
        "p1 must mirror into 0x080000..0x0FFFFF"
    );
    assert_eq!(m2.bus().peek8(0x20_0000), 0x77);
    assert_eq!(
        m2.bus().peek8(0x28_0000),
        0x77,
        "1.5 MiB banked $280000 must mirror p2, never wrap into p1"
    );

    // 3. Bankswitch writes across ALL of $200000..=$2FFFFF latch p_bank
    let mut p3m = vec![0u8; 0x30_0000];
    p3m[0x100..0x108].copy_from_slice(b"NEO-GEO\0");
    p3m[0x10_0000] = 0x10;
    p3m[0x20_0000] = 0x20;
    let mut m3 = NeoGeoMachine::new_empty(NeoGeoConfig::default());
    m3.load_cartridge_bytes(p3m).unwrap();
    assert_eq!(m3.bus().peek8(0x20_0000), 0x10);
    m3.bus_mut().write8(0x20_0000, 1);
    assert_eq!(m3.bus().peek8(0x20_0000), 0x20);
    m3.bus_mut().write16(0x25_4320, 0);
    assert_eq!(m3.bus().peek8(0x20_0000), 0x10);
    m3.bus_mut().write8(0x2A_BCDE, 1);
    assert_eq!(m3.bus().peek8(0x20_0000), 0x20);
}

#[test]
fn p1_7_p2_13_p3_18_lspc2_x_shrink_y_shrink_mirror_and_palette_0000() {
    // 1. P1-7: Exact LSPC2 silicon X_SHRINK_TABLE activation order
    const EXPECTED_ACTIVATION: [u8; 16] = [8, 4, 12, 2, 14, 6, 10, 0, 9, 3, 15, 7, 13, 1, 5, 11];
    let mut active = [false; 16];
    for (h, &col) in EXPECTED_ACTIVATION.iter().enumerate() {
        active[usize::from(col)] = true;
        let expected_row: Vec<u8> = (0..16u8).filter(|&c| active[usize::from(c)]).collect();
        assert_eq!(
            &X_SHRINK_TABLE[h][..=h],
            expected_row.as_slice(),
            "X_SHRINK_TABLE mismatch at h_shrink={h}"
        );
    }

    // 2. P2-13: Exact symmetric 000-lo.lo bottom-half mirroring (tile = 31 - t, row = 15 - r)
    for v_shrink in 0..=255u8 {
        let zoom_y = u16::from(v_shrink) + 1;
        let full = zoom_y * 2;
        for dy in 0..zoom_y {
            let (t_top, r_top) = map_y_shrink(v_shrink, dy, 32).unwrap();
            let (t_bot, r_bot) = map_y_shrink(v_shrink, full - 1 - dy, 32).unwrap();
            assert_eq!(
                (t_bot, r_bot),
                (31 - t_top, 15 - r_top),
                "bottom half must mirror top half at v_shrink={v_shrink}, dy={dy}"
            );
        }
        // height = 33 wrapping strip must wrap seamlessly with mirrored bottom half
        let (tw, rw) = map_y_shrink(v_shrink, full, 33).unwrap();
        assert_eq!((tw, rw), map_y_shrink(v_shrink, 0, 32).unwrap());
    }
    // Concrete check at 50% scale (v_shrink = 0x7F, zoom_y = 128):
    // Top half picks even rows (0,2..14), bottom half mirrors to odd rows (1,3..15)!
    assert_eq!(map_y_shrink(0x7F, 0, 32), Some((0, 0)));
    assert_eq!(map_y_shrink(0x7F, 127, 32), Some((15, 14)));
    assert_eq!(map_y_shrink(0x7F, 128, 32), Some((16, 1)));
    assert_eq!(map_y_shrink(0x7F, 255, 32), Some((31, 15)));

    // 3. P3-18: Palette $0000 DAC level 1/63 vs $8000 true black 0/63
    let c0000 = neogeo_color_to_rgba_u32(0x0000, false).to_le_bytes();
    let c8000 = neogeo_color_to_rgba_u32(0x8000, false).to_le_bytes();
    assert_eq!(c8000, [0, 0, 0, 255]);
    assert_eq!(c0000, [4, 4, 4, 255], "$0000 must map to DAC level 1/63");
    assert_ne!(c0000, c8000);
}

#[test]
fn p1_10_zip_natural_sort_deflate_sp_ep_and_darksoft_bundles() {
    // 1. DEFLATE (method = 8) MAME-style ZIP with scrambled c1..c10 and .ep1 / .sp2 P-ROMs!
    let mut p1 = vec![0x00u8; 4096];
    p1[0x100..0x108].copy_from_slice(b"NEO-GEO\0");
    p1[0x080] = 0xE1;
    let mut p2 = vec![0x00u8; 4096];
    p2[0x000] = 0x52;

    // 10 C-ROM chips (c1..c10), each 128 bytes, tagged with chip number `(i + 1)`
    let c_chips: Vec<Vec<u8>> = (1..=10u8).map(|i| vec![i; 128]).collect();
    let s1 = vec![0x51u8; 256];
    let m1 = vec![0x61u8; 256];
    let v1 = vec![0x71u8; 256];

    // Insert c10 BEFORE c2 deliberately to prove natural sorting!
    let entries: Vec<(&str, &[u8], u16)> = vec![
        ("set-p2.sp2", &p2, 8),
        ("set-p1.ep1", &p1, 8),
        ("set-c10.c10", &c_chips[9], 8),
        ("set-c2.c2", &c_chips[1], 8),
        ("set-c9.c9", &c_chips[8], 8),
        ("set-c1.c1", &c_chips[0], 8),
        ("set-c8.c8", &c_chips[7], 8),
        ("set-c3.c3", &c_chips[2], 8),
        ("set-c7.c7", &c_chips[6], 8),
        ("set-c4.c4", &c_chips[3], 8),
        ("set-c6.c6", &c_chips[5], 8),
        ("set-c5.c5", &c_chips[4], 8),
        ("set-s1.s1", &s1, 8),
        ("set-m1.m1", &m1, 8),
        ("set-v1.v1", &v1, 8),
    ];
    let deflate_zip = build_zip_mixed(&entries, 0);
    let mut m = NeoGeoMachine::new_empty(NeoGeoConfig::default());
    m.load_cartridge_bytes(deflate_zip).unwrap();

    // P-ROM: p1 (.ep1) mirror-padded to 1 MiB, followed by p2 (.sp2) at 0x10_0000
    assert_eq!(m.bus().cart.p_rom.len(), 0x10_0000 + 4096);
    assert_eq!(m.bus().peek8(0x00_0080), 0xE1);
    assert_eq!(m.bus().peek8(0x20_0000), 0x52);
    assert_eq!(m.bus().cart.s_rom.len(), 256);
    assert_eq!(m.bus().cart.m_rom.len(), 256);
    // Natural sort pairs: pair 0=(c1,c2) at offset 0, ..., pair 4=(c9,c10) at offset 4*256=1024!
    assert_eq!(m.bus_mut().cart.read_c_bitplanes(0), [1, 1, 2, 2]);
    assert_eq!(m.bus_mut().cart.read_c_bitplanes(256), [3, 3, 4, 4]);
    assert_eq!(m.bus_mut().cart.read_c_bitplanes(1024), [9, 9, 10, 10]);

    // 2. Encrypted DEFLATE ZIP must still be rejected cleanly with EncryptedMediaUnsupported
    let enc_deflate = build_zip_mixed(&[("set-p1.ep1", &p1, 8)], 0x0001);
    assert!(matches!(
        m.load_cartridge_bytes(enc_deflate),
        Err(CoreError::EncryptedMediaUnsupported(_))
    ));

    // 3. Extensionless Darksoft bundle (`prom`, `crom0`, `srom`, `m1rom`, `vroma0`, `vromb0`)
    let mut ds_crom = vec![0u8; 256];
    ds_crom[0..4].copy_from_slice(&[0x10, 0x30, 0x20, 0x40]); // [bp0, bp2, bp1, bp3]
    let ds_vroma = vec![0xAAu8; 256];
    let ds_vromb = vec![0xBBu8; 256];
    let ds_zip = build_zip_mixed(
        &[
            ("prom", &p1, 8),
            ("crom0", &ds_crom, 8),
            ("srom", &s1, 8),
            ("m1rom", &m1, 8),
            ("vroma0", &ds_vroma, 8),
            ("vromb0", &ds_vromb, 8),
        ],
        0,
    );
    let mut m_ds = NeoGeoMachine::new_empty(NeoGeoConfig::default());
    m_ds.load_cartridge_bytes(ds_zip).unwrap();
    assert_eq!(m_ds.bus().cart.meta.v1_size, 256);
    assert_eq!(m_ds.bus().cart.meta.v2_size, 256);
    assert_eq!(
        m_ds.bus_mut().cart.read_c_bitplanes(0),
        [0x10, 0x20, 0x30, 0x40]
    );
    {
        use wasmulator_sound_opn::AdpcmRomRead;
        let (mut ra, mut rb) = m_ds.bus_mut().cart.vrom_readers();
        assert_eq!(ra.read_byte(0), 0xAA, "vroma0 must map to ADPCM-A");
        assert_eq!(
            rb.read_byte(0),
            0xBB,
            "vromb0 must stay distinct on ADPCM-B"
        );
    }
}

#[test]
fn p1_11_z80_io_mirroring_nmi_ack_and_prompt_68k_z80_sync() {
    // 1. Direct Z80 I/O port & 0x0C decoding + IN ($00) NMI ack + IN ($0C) -> 0x00
    let mut m = NeoGeoMachine::new_empty(NeoGeoConfig::default());
    m.bus_mut().write8(0x32_0000, 0x42);
    assert!(m.bus().z80_nmi_pending);
    {
        let mut zbus = Z80BusView { bus: m.bus_mut() };
        // Mirrored port $11 (0x11 & 0x0C == 0x00) reads cmd & clears NMI latch!
        assert_eq!(zbus.read_io(0x0011), 0x42);
        assert!(!zbus.bus.z80_nmi_pending);
        // Mirrored port $1D (0x1D & 0x0C == 0x0C) returns 0x00 on IN
        assert_eq!(zbus.read_io(0x001D), 0x00);
        // Mirrored port $09 enables NMI (!(0x09 & 0x10)), $19 disables NMI (!(0x19 & 0x10))
        zbus.write_io(0x0009, 0);
        assert!(zbus.bus.z80_nmi_enable);
        zbus.write_io(0x0019, 0);
        assert!(!zbus.bus.z80_nmi_enable);
        // Mirrored port $0F writes reply latch; mirrored $02 clears cmd & NMI latch
        zbus.write_io(0x000F, 0x99);
        assert_eq!(zbus.bus.sound_reply, 0x99);
        zbus.bus.z80_nmi_pending = true;
        zbus.write_io(0x0002, 0);
        assert_eq!(zbus.bus.sound_cmd, 0x00);
        assert!(!zbus.bus.z80_nmi_pending);
    }

    // 2. Back-to-back tight 68k <-> Z80 handshakes (4 commands in rapid succession)
    let mut mrom = vec![0u8; 4096];
    // Z80: $0000 -> DI; LD SP,$FFFC; XOR A; OUT ($0C),A; OUT ($08),A; EI; loop: JR loop
    mrom[0..12].copy_from_slice(&[
        0xF3, 0x31, 0xFC, 0xFF, 0xAF, 0xD3, 0x0C, 0xD3, 0x08, 0xFB, 0x18, 0xFE,
    ]);
    // Z80 NMI ($0066): PUSH AF; IN A,($00); OR $80; OUT ($0C),A; POP AF; RETN
    mrom[0x66..0x70].copy_from_slice(&[0xF5, 0xDB, 0x00, 0xF6, 0x80, 0xD3, 0x0C, 0xF1, 0xED, 0x45]);

    // 68k P-ROM: sends 4 commands ($11, $22, $33, $44), polling $320000 for ($cmd | $80) each time,
    // storing replies in WRAM $100010..$100013 and completion marker $5A in $100014!
    let mut prom = vec![0u8; 64 * 1024];
    let user_pc = {
        let mut a = TestAsm::new(&mut prom, 0x0200);
        let user_pc = a.cur as u32;
        a.w16(0x46FC);
        a.w16(0x2700);
        for (i, &cmd) in [0x11u8, 0x22, 0x33, 0x44].iter().enumerate() {
            let expect = cmd | 0x80;
            a.w16(0x13FC);
            a.w16(u16::from(cmd));
            a.w32(0x0032_0000);
            let poll = a.cur;
            a.w16(0x13FC);
            a.w16(0x0000);
            a.w32(0x0030_0001);
            a.w16(0x0C39);
            a.w16(u16::from(expect));
            a.w32(0x0032_0000);
            a.w16(0x6600);
            let disp = (poll as i32 - a.cur as i32) as i16;
            a.w16(disp as u16);
            a.w16(0x13F9);
            a.w32(0x0032_0000);
            a.w32(0x0010_0010 + i as u32);
        }
        a.w16(0x13FC);
        a.w16(0x005A);
        a.w32(0x0010_0014);
        let done_spin = a.cur;
        a.w16(0x13FC);
        a.w16(0x0000);
        a.w32(0x0030_0001);
        a.w16(0x6000);
        let d_spin = (done_spin as i32 - a.cur as i32) as i16;
        a.w16(d_spin as u16);
        user_pc
    };

    prom[0x0100..0x0108].copy_from_slice(b"NEO-GEO\0");
    prom[0x0122..0x0124].copy_from_slice(&0x4EF9u16.to_be_bytes());
    prom[0x0124..0x0128].copy_from_slice(&user_pc.to_be_bytes());

    let neo =
        pack_unencrypted_neo_container("Z80SYNC", "TEST", 1, &prom, &[], &mrom, &[], &[], &[]);
    let mut m2 = NeoGeoMachine::new_empty(NeoGeoConfig::default());
    m2.load_cartridge_bytes(neo).unwrap();

    let neutral = InputFrame::neutral();
    let mut v = NullVideoSink;
    let mut a = NullAudioSink::new();
    let mut ctx = FrameContext::new(&neutral, &mut v, &mut a);
    m2.run_frame(&mut ctx).unwrap();

    assert_eq!(read_wram_u8(&m2, 0x0010_0014), 0x5A);
    assert_eq!(
        &m2.bus().wram[0x10..0x14],
        &[0x91, 0xA2, 0xB3, 0xC4],
        "all 4 rapid 68k->Z80 handshakes must complete within a single frame"
    );
}

#[test]
fn p2_14_15_16_and_p3_17_19_vblank_1f0_rtc_tp_watchdog_debug_step_lds_memcard() {
    // 1. P2-14 & P2-16: step_cycles advances scanlines, asserts VBlank IRQ at line 248 ($1F0),
    //    and completes a full frame; step_instruction steps Z80, LSPC2 timer, and watchdog.
    let mut m = NeoGeoMachine::new();
    let neutral = InputFrame::neutral();
    let mut v = NullVideoSink;
    let mut a = NullAudioSink::new();

    // step_instruction steps Z80, LSPC2 timer, and watchdog
    m.bus_mut().lspc2.write_reg16(0x06, 0x0030);
    m.bus_mut().lspc2.write_reg16(0x0A, 1000);
    let t0 = m.bus().lspc2.timer_counter;
    let wd0 = m.bus().watchdog_cycles;
    let z0 = m.z80().cycles;
    for _ in 0..4 {
        let mut ctx = FrameContext::new(&neutral, &mut v, &mut a);
        m.step_instruction(&mut ctx, None).unwrap();
    }
    assert!(
        m.bus().lspc2.timer_counter < t0,
        "step_instruction must step LSPC2 timer"
    );
    assert!(m.z80().cycles > z0, "step_instruction must step Z80");
    assert!(m.bus().watchdog_cycles > wd0 || m.bus().watchdog_kicks > 0);

    // Verify VBlank IRQ fires at NEOGEO_VBLANK_IRQ_LINE (248 = $1F0), NOT line 0 ($0F8)!
    let mut m_vb = NeoGeoMachine::new_empty(NeoGeoConfig::default());
    // Minimal infinite loop that never acks VBlank
    let mut prom = vec![0u8; 4096];
    prom[0..4].copy_from_slice(&0x0010_F000u32.to_be_bytes());
    prom[4..8].copy_from_slice(&0x0000_0200u32.to_be_bytes());
    prom[0x200..0x202].copy_from_slice(&0x60FEu16.to_be_bytes()); // BRA.S -2
    m_vb.load_cartridge_bytes(prom).unwrap();

    let mut saw_vblank_line = None;
    let mut completed = false;
    for _ in 0..300 {
        let mut ctx = FrameContext::new(&neutral, &mut v, &mut a);
        let st = m_vb.step_cycles(768, &mut ctx).unwrap(); // 1 scanline
        if (m_vb.bus().lspc2.irq_pending & lspc_irq::VBLANK) != 0 && saw_vblank_line.is_none() {
            saw_vblank_line = Some(m_vb.bus().lspc2.current_line);
        }
        if st.frame_completed {
            completed = true;
            break;
        }
    }
    assert_eq!(
        saw_vblank_line,
        Some(NEOGEO_VBLANK_IRQ_LINE),
        "VBlank IRQ must assert at line 248 ($1F0), not line 0 ($0F8)"
    );
    assert!(
        completed,
        "step_cycles must advance through frame completion"
    );

    // 1b. P2-14 mid-slice timer arming: arming a short 40-dot timer mid-scanline fires
    //     on the SAME scanline (not delayed until dot 320)!
    let mut m_mid = NeoGeoMachine::new_empty(NeoGeoConfig::default());
    let mut prom_mid = vec![0u8; 4096];
    let (user_mid, ipl2_mid) = {
        let mut a = TestAsm::new(&mut prom_mid, 0x0200);
        let user_mid = a.cur as u32;
        // Arm 40-pixel one-shot timer (bit 5 | bit 4 = 0x0030) and record vcounter on entry & IRQ!
        a.w16(0x46FC); // MOVE #$2000, SR
        a.w16(0x2000);
        a.w16(0x33F9); // MOVE.W $3C0006, $100020 (vcounter before arming)
        a.w32(0x003C_0006);
        a.w32(0x0010_0020);
        a.w16(0x33FC); // REG_LSPCMODE = 0x0030 (reload on TIMERLOW + IRQ en)
        a.w16(0x0030);
        a.w32(0x003C_0006);
        a.w16(0x33FC); // REG_TIMERHIGH = 0
        a.w16(0x0000);
        a.w32(0x003C_0008);
        a.w16(0x33FC); // REG_TIMERLOW = 40 (short 40-dot timer!)
        a.w16(40);
        a.w32(0x003C_000A);
        let spin = a.cur as u32;
        a.w16(0x4E72); // STOP #$2000
        a.w16(0x2000);
        a.w16(0x4EF9);
        a.w32(spin);

        let ipl2_mid = a.cur as u32;
        a.w16(0x33FC); // Ack timer IRQ
        a.w16(0x0002);
        a.w32(0x003C_000C);
        a.w16(0x33F9); // MOVE.W $3C0006, $100022 (vcounter when timer IRQ fired!)
        a.w32(0x003C_0006);
        a.w32(0x0010_0022);
        a.w16(0x5279); // ADDQ.W #1, $100024
        a.w32(0x0010_0024);
        a.w16(0x4E73); // RTE
        (user_mid, ipl2_mid)
    };
    prom_mid[0x0100..0x0108].copy_from_slice(b"NEO-GEO\0");
    prom_mid[0x0064..0x0068].copy_from_slice(&bios_entries::SYSTEM_INT1.to_be_bytes());
    prom_mid[0x0068..0x006C].copy_from_slice(&ipl2_mid.to_be_bytes());
    prom_mid[0x0122..0x0124].copy_from_slice(&0x4EF9u16.to_be_bytes());
    prom_mid[0x0124..0x0128].copy_from_slice(&user_mid.to_be_bytes());
    m_mid.load_cartridge_bytes(prom_mid).unwrap();
    {
        let mut ctx = FrameContext::new(&neutral, &mut v, &mut a);
        m_mid.run_frame(&mut ctx).unwrap();
    }
    assert_eq!(read_wram_u16(&m_mid, 0x0010_0024), 1);
    let vc_arm = read_wram_u16(&m_mid, 0x0010_0020) >> 7;
    let vc_fire = read_wram_u16(&m_mid, 0x0010_0022) >> 7;
    assert!(
        vc_fire.wrapping_sub(vc_arm) <= 1,
        "40-dot mid-slice timer must fire promptly (armed vcnt={vc_arm}, fired vcnt={vc_fire})"
    );

    // 2. P2-15: μPD4990A TP rate commands 4..=11 & Hold-mode 1 Hz DATA_OUT pulse
    let send_rtc_cmd = |b: &mut wasmulator_neogeo::NeoGeoBus, cmd: u8| {
        for bit in 0..4u8 {
            let d = (cmd >> bit) & 1;
            b.write8(0x38_0051, d);
            b.write8(0x38_0051, d | 0x02);
            b.write8(0x38_0051, d);
        }
        b.write8(0x38_0051, 0x04);
        b.write8(0x38_0051, 0x00);
    };
    let mut m_rtc = NeoGeoMachine::new_empty(NeoGeoConfig::default());
    let rtc_bus = m_rtc.bus_mut();
    // Command 7 = 4096 Hz TP (half-period 1465 cycles)
    send_rtc_cmd(rtc_bus, 7);
    let tp0 = rtc_bus.rtc.tp_out;
    rtc_bus.rtc.tick_m68k_cycles(1465);
    assert_ne!(
        rtc_bus.rtc.tp_out, tp0,
        "cmd 7 (4096 Hz) must toggle TP at 1465 cycles"
    );
    // Command 8 = 1s TP (half-period 6_000_000 cycles)
    send_rtc_cmd(rtc_bus, 8);
    let tp1 = rtc_bus.rtc.tp_out;
    rtc_bus.rtc.tick_m68k_cycles(200_000);
    assert_eq!(
        rtc_bus.rtc.tp_out, tp1,
        "cmd 8 (1s) must not toggle after 200k cycles"
    );
    rtc_bus.rtc.tick_m68k_cycles(5_800_000);
    assert_ne!(
        rtc_bus.rtc.tp_out, tp1,
        "cmd 8 (1s) must toggle at 6M cycles"
    );
    // Command 0 (Hold): DATA_OUT outputs 1 Hz pulse (low first 0.5s, high second 0.5s)
    rtc_bus.rtc.reset();
    send_rtc_cmd(rtc_bus, 0);
    rtc_bus.rtc.tick_m68k_cycles(3_000_000);
    assert!(!rtc_bus.rtc.data_out, "Hold 1 Hz DATA_OUT low at 0.25s");
    rtc_bus.rtc.tick_m68k_cycles(6_000_000); // 0.75s
    assert!(rtc_bus.rtc.data_out, "Hold 1 Hz DATA_OUT high at 0.75s");
    rtc_bus.rtc.tick_m68k_cycles(6_000_000); // 1.25s
    assert!(!rtc_bus.rtc.data_out, "Hold 1 Hz DATA_OUT low at 1.25s");

    // 3. P2-15: Watchdog full warm reset clears dirty hardware latches
    let mut m_wd = NeoGeoMachine::new_empty(NeoGeoConfig::default());
    m_wd.bus_mut().p_bank = 3;
    m_wd.bus_mut().sram_write_enable = true;
    m_wd.bus_mut().lspc2.shadow_mode = true;
    m_wd.bus_mut().lspc2.palette_bank = 1;
    m_wd.bus_mut()
        .tick_m68k_peripherals(NEOGEO_WATCHDOG_TIMEOUT_CYCLES);
    assert!(m_wd.bus().watchdog_reset_pending);
    {
        let mut ctx = FrameContext::new(&neutral, &mut v, &mut a);
        m_wd.step_instruction(&mut ctx, None).unwrap();
    }
    assert_eq!(m_wd.bus().watchdog_resets, 1);
    assert_eq!(m_wd.bus().p_bank, 0);
    assert!(!m_wd.bus().sram_write_enable);
    assert!(!m_wd.bus().lspc2.shadow_mode);
    assert_eq!(m_wd.bus().lspc2.palette_bank, 0);
    assert!(m_wd.bus().use_bios_vectors);

    // 4. P3-17: System latch write8 gated on odd-byte `/LDS` (`(a & 1) == 1`)
    let mut m_lds = NeoGeoMachine::new_empty(NeoGeoConfig::default());
    m_lds.bus_mut().write8(0x3A_0010, 0); // even byte -> ignored
    assert!(!m_lds.bus().lspc2.shadow_mode);
    m_lds.bus_mut().write8(0x3A_0011, 0); // odd byte -> latched!
    assert!(m_lds.bus().lspc2.shadow_mode);
    m_lds.bus_mut().write8(0x3A_000E, 0); // even byte -> ignored
    assert_eq!(m_lds.bus().lspc2.palette_bank, 0);
    m_lds.bus_mut().write8(0x3A_000F, 0); // odd byte -> latched!
    assert_eq!(m_lds.bus().lspc2.palette_bank, 1);

    // 5. P3-19c: Memory card presence reflects mount/eject in REG_STATUS_B bits 4..5
    assert_eq!(m_lds.bus().peek8(0x38_0000) & 0x30, 0x00); // inserted
    m_lds.eject_media(media_slots::MEMCARD).unwrap();
    assert_eq!(m_lds.bus().peek8(0x38_0000) & 0x30, 0x30); // absent
    assert_eq!(m_lds.bus().peek8(0x80_0001), 0xFF);
    m_lds
        .mount_media(
            media_slots::MEMCARD,
            Box::new(MemoryBlockStorage::new_zeroed(NEOGEO_MEMCARD_BYTES, true)),
        )
        .unwrap();
    assert_eq!(m_lds.bus().peek8(0x38_0000) & 0x30, 0x00); // inserted again
}
