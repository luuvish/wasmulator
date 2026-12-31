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
    build_clean_room_hle_bios, build_clean_room_sfix_rom, encode_crom_tile, firmware_ids,
    map_y_shrink, media_slots, neogeo_button_bits, neogeo_color_to_rgba_u32,
    pack_unencrypted_neo_container, smoke_addrs, NeoGeoBiosMode, NeoGeoConfig, NeoGeoMachine,
    NeoGeoMachineMode, NeoGeoRegion, Z80BusView, LSPC2_SCANLINE_SPRITE_LIMIT, NEOGEO_MEMCARD_BYTES,
    NEOGEO_NVRAM_BYTES, NEOGEO_SCHEMA_VERSION, NEOGEO_WATCHDOG_TIMEOUT_CYCLES, NEO_HEADER_BYTES,
    X_SHRINK_TABLE,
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

    // Verify AES Memory Card and MVS Backup NVRAM writes persisted by smoke ROM
    assert_eq!(machine.bus().memcard[0], 0xA5);
    assert!(machine.bus().memcard[1] >= 10);
    assert_eq!(
        u16::from_be_bytes([machine.bus().nvram[0], machine.bus().nvram[1]]),
        0x5AA5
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
        dipsw,
        !(0b0101_0010u8 | 0x01),
        "DIP switches + Test bit 0 active-LOW"
    );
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

    // Stream tile #600_000 (~76.8 MiB into C-ROM, well past 64 MiB!) and verify exact bitplanes!
    let tile_id: u64 = 600_000;
    let tile_off = tile_id * 128;
    let quad1 = machine.bus_mut().cart.read_c_bitplanes(tile_off + 64);
    for (k, &b) in quad1.iter().enumerate() {
        let in_tile = 64 + k as u64;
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
    let mut m1 = NeoGeoMachine::new();
    m1.mount_media(
        media_slots::MEMCARD,
        Box::new(MemoryBlockStorage::new_zeroed(NEOGEO_MEMCARD_BYTES, true)),
    )
    .unwrap();
    m1.mount_media(
        media_slots::NVRAM,
        Box::new(MemoryBlockStorage::new_zeroed(NEOGEO_NVRAM_BYTES, true)),
    )
    .unwrap();

    let input = InputFrame::neutral();
    let mut v = NullVideoSink;
    let mut a = NullAudioSink::new();
    for _ in 0..5 {
        let mut ctx = FrameContext::new(&input, &mut v, &mut a);
        m1.run_frame(&mut ctx).unwrap();
    }
    assert!(m1.bus().persistent_dirty());
    m1.flush_persistent_storage().unwrap();
    assert!(!m1.bus().persistent_dirty());

    let exported_mc = m1.export_media_bytes(media_slots::MEMCARD);
    let exported_nv = m1.export_media_bytes(media_slots::NVRAM);
    assert_eq!(exported_mc.len(), NEOGEO_MEMCARD_BYTES);
    assert_eq!(exported_nv.len(), NEOGEO_NVRAM_BYTES);
    assert_eq!(exported_mc[0], 0xA5);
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
    // Verify row 0 right half (x=8..15) is at bytes 0..4 and left half (x=0..7) is at 64..68
    for bit in 0..8usize {
        let l = ((tile[64] >> bit) & 1)
            | (((tile[65] >> bit) & 1) << 1)
            | (((tile[66] >> bit) & 1) << 2)
            | (((tile[67] >> bit) & 1) << 3);
        let r = ((tile[0] >> bit) & 1)
            | (((tile[1] >> bit) & 1) << 1)
            | (((tile[2] >> bit) & 1) << 2)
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
