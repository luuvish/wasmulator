// SPDX-License-Identifier: MIT
//! Comprehensive unit & integration test suite for `wasmulator-ngp` (`SystemId::Ngp = 21`).

use alloc::boxed::Box;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use wasmulator_core_api::{
    BlockStorage, BreakpointKind, CheatCodeDecoder, CheatEntry, CheatTable, CpuTraceRecord,
    DebugInspector, DebugProbe, FrameContext, InputFrame, Machine, MemoryBlockStorage,
    OwnedFramebuffer, StorageError, SystemId, VecAudioSink,
};
use wasmulator_cpu_tlcs900h::{ClockGear, IrqSource, Tlcs900hBus};
use wasmulator_runtime::{
    load_machine_state, save_machine_state, NgpCheatDecoder, RewindBuffer, RewindConfig,
    SchemaPolicy,
};

use crate::flash::{
    FlashFsmState, NgpCartridge, FLASH_DEV_16MBIT, FLASH_DEV_4MBIT, FLASH_MFR_TOSHIBA, NGF1_MAGIC,
};
use crate::hle_bios::{bios_ram, sys_vec, HLE_SYS_VECTOR_TABLE_ADDR};
use crate::machine::{NgpMachine, NGP_SCHEMA_VERSION};
use crate::ppu::{rgb444_to_corrected_rgba, rgb444_to_raw_rgba, NgpPpu};
use crate::profile::{
    firmware_ids, media_slots, ngp_button_bits, NgpBiosMode, NgpConfig, NgpEffectiveModel,
    NgpLanguage, NgpModel, NgpMonoPalette, NGP_BIOS_BYTES, NGP_CLOCKS_PER_FRAME, NGP_DESCRIPTOR,
    NGP_DISPLAY_HEIGHT, NGP_DISPLAY_WIDTH,
};
use crate::smoke_rom::{build_synthetic_mono_smoke_rom, smoke_addrs};

fn run_frames(
    m: &mut NgpMachine,
    count: usize,
    input: &InputFrame,
) -> (Vec<u8>, Vec<f32>, wasmulator_core_api::FrameStats) {
    let mut fb = OwnedFramebuffer::new_single(NGP_DISPLAY_WIDTH, NGP_DISPLAY_HEIGHT);
    let mut audio = VecAudioSink::with_capacity_frames(2048 * count.max(1));
    let mut last_stats = wasmulator_core_api::FrameStats::default();
    for _ in 0..count {
        fb.begin_frame();
        let mut ctx = FrameContext::new(input, &mut fb, &mut audio);
        ctx.drc_fill_ratio = 0.5;
        last_stats = m.run_frame(&mut ctx).unwrap();
    }
    let pixels = fb.presented_pixels(0).unwrap().to_vec();
    (pixels, audio.samples().to_vec(), last_stats)
}

/// Auto-growing in-memory `BlockStorage` simulating CLI `--save` / OPFS growable files.
struct GrowableStorage {
    data: Vec<u8>,
    flushed: u32,
}

impl GrowableStorage {
    fn new() -> Self {
        Self {
            data: Vec::new(),
            flushed: 0,
        }
    }
}

impl BlockStorage for GrowableStorage {
    fn len(&self) -> u64 {
        self.data.len() as u64
    }

    fn is_writable(&self) -> bool {
        true
    }

    fn read_at(&mut self, offset: u64, out: &mut [u8]) -> Result<usize, StorageError> {
        let start = offset as usize;
        if start >= self.data.len() {
            return Ok(0);
        }
        let n = out.len().min(self.data.len() - start);
        out[..n].copy_from_slice(&self.data[start..start + n]);
        Ok(n)
    }

    fn write_at(&mut self, offset: u64, data: &[u8]) -> Result<usize, StorageError> {
        let end = (offset as usize) + data.len();
        if end > self.data.len() {
            self.data.resize(end, 0);
        }
        self.data[offset as usize..end].copy_from_slice(data);
        Ok(data.len())
    }

    fn flush(&mut self) -> Result<(), StorageError> {
        self.flushed += 1;
        Ok(())
    }
}

#[test]
fn descriptor_timing_and_config_parsing() {
    assert_eq!(NGP_DESCRIPTOR.id, SystemId::Ngp);
    assert_eq!(NGP_DESCRIPTOR.id as u16, 21);
    assert!(!NGP_DESCRIPTOR.supports_gpu_3d);
    assert!(NGP_DESCRIPTOR.supports_save_state);
    assert_eq!(NGP_DESCRIPTOR.default_rewind_stride, 1);
    assert_eq!(NGP_DESCRIPTOR.displays[0].max_width, 160);
    assert_eq!(NGP_DESCRIPTOR.displays[0].max_height, 152);
    assert_eq!(NGP_DESCRIPTOR.native_fps_num, 6_144_000);
    assert_eq!(NGP_DESCRIPTOR.native_fps_den, 102_485);
    assert!((NGP_DESCRIPTOR.native_fps() - 59.9502).abs() < 0.001);
    assert_eq!(NGP_DESCRIPTOR.firmware_slots[0].id, firmware_ids::NGP_BIOS);
    assert!(!NGP_DESCRIPTOR.firmware_slots[0].required);
    assert!(NGP_DESCRIPTOR.firmware_slots[0].hle_available);
    assert_eq!(NGP_DESCRIPTOR.firmware_slots[0].expected_size, Some(65536));

    assert_eq!(NgpModel::parse_str("mono"), NgpModel::Mono);
    assert_eq!(NgpModel::parse_str("COLOR"), NgpModel::Color);
    assert_eq!(NgpModel::parse_str("auto"), NgpModel::Auto);
    assert_eq!(NgpLanguage::parse_str("jp"), NgpLanguage::Jp);
    assert_eq!(NgpLanguage::parse_str("en"), NgpLanguage::En);
    assert_eq!(
        NgpMonoPalette::parse_str("k1ge-green"),
        NgpMonoPalette::K1geGreen
    );
    assert_eq!(
        NgpMonoPalette::parse_str("k1ge-amber"),
        NgpMonoPalette::K1geAmber
    );
    assert_eq!(
        NgpMonoPalette::parse_str("k1ge-red"),
        NgpMonoPalette::K1geRed
    );
    assert_eq!(
        NgpMonoPalette::parse_str("grayscale"),
        NgpMonoPalette::Grayscale
    );
    assert_eq!(NgpBiosMode::parse_str("hle"), NgpBiosMode::Hle);
    assert_eq!(NgpBiosMode::parse_str("bios"), NgpBiosMode::Bios);
    assert_eq!(NgpBiosMode::parse_str("auto"), NgpBiosMode::Auto);
}

#[test]
fn synthetic_smoke_rom_end_to_end_ppu_dma_z80_audio_controls_and_flash() {
    let mut m = NgpMachine::new();
    assert_eq!(m.effective_model(), NgpEffectiveModel::Color);
    assert!(m.hle_active());
    assert_eq!(m.bus().peek8(bios_ram::OS_VERSION), 0x10);
    assert_eq!(m.bus().peek8(bios_ram::LANGUAGE), 0x01);

    let neutral = InputFrame::neutral();
    let (fb_idle, audio_idle, stats) = run_frames(&mut m, 6, &neutral);
    assert_eq!(stats.cycles_executed, u64::from(NGP_CLOCKS_PER_FRAME));
    assert_eq!(stats.frame_number, 6);
    assert!(!stats.persistent_dirty);
    assert!(stats.audio_frames_produced >= 790 && stats.audio_frames_produced <= 810);

    // 1. VBlank ISR incremented frame counter at `$4100`
    let vblank_frames = u16::from_le_bytes([
        m.bus().peek8(smoke_addrs::FRAME_COUNT),
        m.bus().peek8(smoke_addrs::FRAME_COUNT + 1),
    ]);
    assert_eq!(vblank_frames, 6);

    // 2. Z80 sound driver booted, programmed T6W28, and raised `INT5` back to TLCS-900/H
    assert!(m.bus().z80_enabled);
    assert!(m.bus().peek8(smoke_addrs::Z80_IRQ_COUNT) >= 1);
    assert_eq!(m.bus().audio.t6w28.tone_period(0), 0x1BA);
    assert_eq!(m.bus().audio.t6w28.tone_period(1), 0x124);
    assert!(
        audio_idle.iter().any(|&s| s.abs() > 0.01),
        "T6W28 Z80 audio should produce non-silent stereo PCM"
    );

    // 3. VECT_RTCGET populated valid BCD RTC at `$4200..=$4206`
    assert_eq!(m.bus().peek8(smoke_addrs::RTC_SNAPSHOT + 1), 0x01); // Month 01
    assert_eq!(m.bus().peek8(smoke_addrs::RTC_SNAPSHOT + 2), 0x01); // Day 01

    // 4. HBlank MicroDMA Ch0 completed all 152 scanline scroll transfers (`INTTC0` latched!)
    //    and VBlank ISR freshly re-armed `DMAC0 = 152` for the next frame.
    assert!(
        m.cpu().periph.intc.is_pending(IrqSource::Dma0End),
        "HBlank MicroDMA Ch0 must complete 152 transfers and latch INTTC0"
    );
    assert_eq!(m.cpu().periph.micro_dma[0].dmac, 152);
    assert_eq!(
        m.bus().ppu.s2_x,
        m.bus()
            .peek8(smoke_addrs::PARALLAX_TABLE + 151)
            .wrapping_sub(1)
    );
    // Also verify mid-frame MicroDMA decrements `DMAC0` live across active scanlines!
    let mut mid_fb = OwnedFramebuffer::new_single(NGP_DISPLAY_WIDTH, NGP_DISPLAY_HEIGHT);
    let mut mid_audio = VecAudioSink::with_capacity_frames(2048);
    {
        let mut ctx = FrameContext::new(&neutral, &mut mid_fb, &mut mid_audio);
        let _ = m.step_cycles(515 * 20, &mut ctx).unwrap();
    }
    assert!(
        m.cpu().periph.micro_dma[0].dmac < 140,
        "Expected mid-frame HBlank MicroDMA to decrement DMAC0 (got {})",
        m.cpu().periph.micro_dma[0].dmac
    );
    // Finish the partial frame cleanly before subsequent frame-aligned assertions
    {
        let mut ctx = FrameContext::new(&neutral, &mut mid_fb, &mut mid_audio);
        ctx.drc_fill_ratio = 0.5;
        let _ = m.run_frame(&mut ctx).unwrap();
    }

    // 5. Rendered framebuffer has multiple distinct colors (window border, Plane 1 text, Plane 2 parallax, sprites)
    let mut distinct = Vec::new();
    for px in fb_idle.chunks_exact(4) {
        let p = [px[0], px[1], px[2], px[3]];
        if !distinct.contains(&p) {
            distinct.push(p);
        }
    }
    assert!(
        distinct.len() >= 4,
        "Expected >= 4 distinct rendered colors, got {}",
        distinct.len()
    );
    // Corner pixel `(0, 0)` is outside window `(4,4,152,144)` -> OOW border color
    let border_px = &fb_idle[0..4];
    let interior_px = &fb_idle[(20 * 160 + 40) * 4..(20 * 160 + 40) * 4 + 4];
    assert_ne!(border_px, interior_px);

    // 6. Drive 1P controls: Right + Down + A -> moves chained sprite, triggers Z80 NMI & Dual DACs
    let mut inp_move = InputFrame::neutral();
    inp_move.set_button(
        0,
        ngp_button_bits::RIGHT | ngp_button_bits::DOWN | ngp_button_bits::A,
        true,
    );
    let z80_irqs_before = m.bus().peek8(smoke_addrs::Z80_IRQ_COUNT);
    let (fb_moved, _, _) = run_frames(&mut m, 4, &inp_move);
    assert_eq!(m.bus().peek8(smoke_addrs::SPRITE_X), 76); // 72 + 4
    assert_eq!(m.bus().peek8(smoke_addrs::SPRITE_Y), 72); // 68 + 4
    assert!(m.bus().peek8(smoke_addrs::Z80_IRQ_COUNT) > z80_irqs_before);
    assert_ne!(m.bus().audio.dac_left, 0x80);
    assert_ne!(m.bus().audio.dac_right, 0x80);
    assert_ne!(fb_idle, fb_moved);

    // 7. Press OPTION (bit 6) -> executes real TLCS-900/H JEDEC Flash Sector Erase + Byte Program!
    let mut inp_opt = InputFrame::neutral();
    inp_opt.set_button(0, ngp_button_bits::OPTION, true);
    let (_, _, opt_stats) = run_frames(&mut m, 1, &inp_opt);
    assert!(opt_stats.persistent_dirty);
    assert_eq!(m.bus().peek8(smoke_addrs::FLASH_SAVE_COUNT), 1);
    assert_eq!(m.bus().peek8(smoke_addrs::FLASH_SAVE_ADDR), 1);
    assert_eq!(m.bus().peek8(smoke_addrs::FLASH_SAVE_ADDR + 1), 0x5A);
    assert_eq!(m.bus().cart.modified_block_count(), 1);
}

#[test]
fn ppu_planes_priority_chained_sprites_window_mono_palettes_and_color_correction() {
    let mut ppu = NgpPpu::new(NgpEffectiveModel::Color, false, NgpMonoPalette::Grayscale);

    // Tile 1 = solid color 1, Tile 2 = solid color 2, Tile 3 = solid color 3
    for row in 0..8usize {
        let [lo1, hi1] = 0x5555u16.to_le_bytes();
        let [lo2, hi2] = 0xAAAAu16.to_le_bytes();
        let [lo3, hi3] = 0xFFFFu16.to_le_bytes();
        ppu.char_ram[16 + row * 2] = lo1;
        ppu.char_ram[16 + row * 2 + 1] = hi1;
        ppu.char_ram[32 + row * 2] = lo2;
        ppu.char_ram[32 + row * 2 + 1] = hi2;
        ppu.char_ram[48 + row * 2] = lo3;
        ppu.char_ram[48 + row * 2 + 1] = hi3;
    }

    // Plane 1 pal 0 color 1 = Red (0x000F)
    ppu.write8(0x0282, 0x0F);
    ppu.write8(0x0283, 0x00);
    // Plane 2 pal 0 color 2 = Green (0x00F0)
    ppu.write8(0x0304, 0xF0);
    ppu.write8(0x0305, 0x00);
    // Sprite pal 0 color 3 = Blue (0x0F00)
    ppu.write8(0x0206, 0x00);
    ppu.write8(0x0207, 0x0F);

    ppu.plane1[0] = 1;
    ppu.plane2[0] = 2;

    // Sprite 0 at (0, 0), PR = 2 (between front and back plane), tile 3
    ppu.sprite_ram[0] = 3;
    ppu.sprite_ram[1] = 2 << 3;
    ppu.sprite_ram[2] = 0;
    ppu.sprite_ram[3] = 0;
    // Sprite 1 chained (+8 X, +0 Y) via H.CHAIN + V.CHAIN, PR = 3 (top), tile 3 -> at (8, 0)
    ppu.sprite_ram[4] = 3;
    ppu.sprite_ram[5] = (3 << 3) | 0x06;
    ppu.sprite_ram[6] = 8;
    ppu.sprite_ram[7] = 0;

    // Plane 1 in front (`$8030 = 0x00`) -> (0,0) is Red (Plane 1 beats PR=2 sprite!)
    ppu.write8(0x0030, 0x00);
    ppu.render_scanline(0);
    assert_eq!(&ppu.framebuffer[0..4], &[0xFF, 0x00, 0x00, 0xFF]);
    // Chained Sprite 1 at (8,0) with PR=3 beats planes -> Blue!
    assert_eq!(
        &ppu.framebuffer[8 * 4..8 * 4 + 4],
        &[0x00, 0x00, 0xFF, 0xFF]
    );

    // Flip Plane Priority (`$8030 = 0x80`: Plane 2 in front) -> (0,0) becomes Green!
    ppu.write8(0x0030, 0x80);
    ppu.render_scanline(0);
    assert_eq!(&ppu.framebuffer[0..4], &[0x00, 0xFF, 0x00, 0xFF]);

    // Remove front plane tile -> PR=2 sprite at (0,0) now beats back plane -> Blue!
    ppu.plane2[0] = 0;
    ppu.render_scanline(0);
    assert_eq!(&ppu.framebuffer[0..4], &[0x00, 0x00, 0xFF, 0xFF]);

    // Reflective LCD color correction changes mid-tones cleanly vs raw RGB444
    let raw = rgb444_to_raw_rgba(0x028E);
    let corrected = rgb444_to_corrected_rgba(0x028E);
    assert_ne!(raw, corrected);
    assert_eq!(rgb444_to_corrected_rgba(0x0FFF), [255, 255, 255, 255]);
    assert_eq!(rgb444_to_corrected_rgba(0x0000), [0, 0, 0, 255]);

    // Auto-detect Mono cartridge (`$23 = 0x00`) and verify all 4 K1GE mono palettes differ
    let mut mono_m = NgpMachine::new_empty(NgpConfig::default());
    mono_m
        .load_cartridge_bytes(build_synthetic_mono_smoke_rom())
        .unwrap();
    assert_eq!(mono_m.effective_model(), NgpEffectiveModel::Mono);
    assert_eq!(mono_m.bus().peek8(bios_ram::OS_VERSION), 0x00);

    let neutral = InputFrame::neutral();
    let mut palette_frames = Vec::new();
    for pal in [
        NgpMonoPalette::Grayscale,
        NgpMonoPalette::K1geGreen,
        NgpMonoPalette::K1geAmber,
        NgpMonoPalette::K1geRed,
    ] {
        mono_m.set_video_options(true, pal);
        let (fb, _, _) = run_frames(&mut mono_m, 1, &neutral);
        palette_frames.push(fb);
    }
    for i in 0..palette_frames.len() {
        for j in (i + 1)..palette_frames.len() {
            assert_ne!(palette_frames[i], palette_frames[j]);
        }
    }
}

#[test]
fn flash_jedec_state_machine_cs0_cs1_and_sparse_persistence() {
    // 3 MiB ROM spans BOTH CS0 (2 MiB) and CS1 (1 MiB -> 16 Mbit CS0, 8 Mbit CS1)
    let rom = vec![0xAAu8; 3 * 1024 * 1024];
    let mut cart = NgpCartridge::from_bytes(rom.clone()).unwrap();
    assert!(cart.cs0.is_present());
    assert!(cart.cs1.is_present());
    assert_eq!(cart.cs0.device_id, FLASH_DEV_16MBIT);
    assert_eq!(cart.cs0.block_count(), 35);
    assert_eq!(cart.cs1.block_count(), 19);

    // 1. JEDEC Auto-Select ID (`5555<-AA`, `2AAA<-55`, `5555<-90`) + Reset (`F0`)
    cart.write_cs0(0x5555, 0xAA);
    cart.write_cs0(0x2AAA, 0x55);
    cart.write_cs0(0x5555, 0x90);
    assert_eq!(cart.cs0.state, FlashFsmState::AutoSelect);
    assert_eq!(cart.read_cs0(0x0000), FLASH_MFR_TOSHIBA);
    assert_eq!(cart.read_cs0(0x0001), FLASH_DEV_16MBIT);
    assert_eq!(cart.read_cs0(0x0002), 0x00);
    cart.write_cs0(0x0000, 0xF0);
    assert_eq!(cart.cs0.state, FlashFsmState::ReadArray);
    assert_eq!(cart.read_cs0(0x0000), 0xAA);

    // 2. Sector Erase on top 8 KiB block of CS0 (`$1FA000`, block 33) + Byte Program
    cart.write_cs0(0x5555, 0xAA);
    cart.write_cs0(0x2AAA, 0x55);
    cart.write_cs0(0x5555, 0x80);
    cart.write_cs0(0x5555, 0xAA);
    cart.write_cs0(0x2AAA, 0x55);
    cart.write_cs0(0x1FA000, 0x30);
    assert_eq!(cart.read_cs0(0x1FA000), 0xFF);
    assert_eq!(cart.read_cs0(0x1FA001), 0xFF);

    // Program `0xC3` then NOR-program `0x5F` -> `0xC3 & 0x5F = 0x43`
    cart.write_cs0(0x5555, 0xAA);
    cart.write_cs0(0x2AAA, 0x55);
    cart.write_cs0(0x5555, 0xA0);
    cart.write_cs0(0x1FA000, 0xC3);
    assert_eq!(cart.read_cs0(0x1FA000), 0xC3);
    cart.write_cs0(0x5555, 0xAA);
    cart.write_cs0(0x2AAA, 0x55);
    cart.write_cs0(0x5555, 0xA0);
    cart.write_cs0(0x1FA000, 0x5F);
    assert_eq!(cart.read_cs0(0x1FA000), 0x43);

    // 3. Protect block 33 (`AA`, `55`, `9A`, addr) -> subsequent erase ignored!
    cart.write_cs0(0x5555, 0xAA);
    cart.write_cs0(0x2AAA, 0x55);
    cart.write_cs0(0x5555, 0x9A);
    cart.write_cs0(0x1FA000, 0x00);
    assert!(cart.cs0.is_block_protected(33));
    cart.write_cs0(0x5555, 0xAA);
    cart.write_cs0(0x2AAA, 0x55);
    cart.write_cs0(0x5555, 0x80);
    cart.write_cs0(0x5555, 0xAA);
    cart.write_cs0(0x2AAA, 0x55);
    cart.write_cs0(0x1FA000, 0x30);
    assert_eq!(cart.read_cs0(0x1FA000), 0x43);

    // 4. Program a byte in CS1 top 8 KiB block (`$0FA000`) using AMD `$0555`/`$02AA` aliases
    cart.write_cs1(0x0555, 0xAA);
    cart.write_cs1(0x02AA, 0x55);
    cart.write_cs1(0x0555, 0x80);
    cart.write_cs1(0x0555, 0xAA);
    cart.write_cs1(0x02AA, 0x55);
    cart.write_cs1(0x0FA000, 0x30);
    cart.write_cs1(0x0555, 0xAA);
    cart.write_cs1(0x02AA, 0x55);
    cart.write_cs1(0x0555, 0xA0);
    cart.write_cs1(0x0FA000, 0x77);
    assert_eq!(cart.read_cs1(0x0FA000), 0x77);

    // 5. Sparse NGF1 export must be tiny (~16 KiB for 2×8 KiB blocks, NEVER 3 MiB!)
    let sparse = cart.export_sparse_flash();
    assert_eq!(&sparse[0..4], &NGF1_MAGIC);
    assert!(
        sparse.len() < 20_000,
        "Sparse Flash save must not duplicate full ROM (got {} B)",
        sparse.len()
    );

    // 6. Auto-growing flush_storage & round-trip reload into fresh cartridge
    let mut store = GrowableStorage::new();
    cart.flush_storage(&mut store).unwrap();
    assert_eq!(store.flushed, 1);
    assert!(!cart.is_dirty());
    assert_eq!(store.data, sparse);

    let mut cart2 = NgpCartridge::from_bytes(rom).unwrap();
    cart2.import_sparse_flash(&store.data).unwrap();
    assert_eq!(cart2.read_cs0(0x1FA000), 0x43);
    assert!(cart2.cs0.is_block_protected(33));
    assert_eq!(cart2.read_cs1(0x0FA000), 0x77);
    assert_eq!(cart2.read_cs0(0x000000), 0xAA);

    // 7. Legacy `.ngf` (`0x0053`) import compatibility
    let mut legacy = Vec::new();
    legacy.extend_from_slice(&0x0053u16.to_le_bytes());
    legacy.extend_from_slice(&1u16.to_le_bytes());
    legacy.extend_from_slice(&20u32.to_le_bytes());
    legacy.extend_from_slice(&0x0027_A000u32.to_le_bytes());
    legacy.extend_from_slice(&4u32.to_le_bytes());
    legacy.extend_from_slice(&[0xDE, 0xAD, 0xBE, 0xEF]);
    let mut cart3 = NgpCartridge::from_bytes(vec![0xFF; 512 * 1024]).unwrap();
    assert_eq!(cart3.cs0.device_id, FLASH_DEV_4MBIT);
    cart3.import_sparse_flash(&legacy).unwrap();
    assert_eq!(cart3.read_cs0(0x07A000), 0xDE);
    assert_eq!(cart3.read_cs0(0x07A003), 0xEF);
}

#[test]
fn hle_bios_vectors_direct_and_swi_plus_byo_bios_override() {
    let mut m = NgpMachine::new();

    // 1. `$FFFE00` vector table entries point to direct-call HLE stubs
    let vec_tbl_entry4 = u32::from_le_bytes([
        m.bus().peek8(HLE_SYS_VECTOR_TABLE_ADDR + 16),
        m.bus().peek8(HLE_SYS_VECTOR_TABLE_ADDR + 17),
        m.bus().peek8(HLE_SYS_VECTOR_TABLE_ADDR + 18),
        m.bus().peek8(HLE_SYS_VECTOR_TABLE_ADDR + 19),
    ]);
    assert!(vec_tbl_entry4 >= 0x00FF_0200);

    // VECT_CLOCKGEARSET -> /4
    m.cpu_mut().regs.write8(0x35, 0, 2);
    m.dispatch_hle_vector(sys_vec::CLOCKGEARSET);
    assert_eq!(m.cpu().clock_gear(), ClockGear::Div4);

    // VECT_INTLVSET -> Timer2 prio 5
    m.cpu_mut().regs.write8(0x35, 0, 5);
    m.cpu_mut().regs.write8(0x34, 0, 5);
    m.dispatch_hle_vector(sys_vec::INTLVSET);
    assert_eq!(m.cpu().periph.intc.priority(IrqSource::Timer2), 5);

    // VECT_COM* loopback push + pop
    m.cpu_mut().regs.write8(0x35, 0, 0x5C);
    m.dispatch_hle_vector(sys_vec::COMCREATEDATA);
    m.dispatch_hle_vector(sys_vec::COMRECIVESTATUS);
    assert_eq!(m.cpu().regs.read8(0x30, 0), 0x00);
    m.dispatch_hle_vector(sys_vec::COMGETDATA);
    assert_eq!(m.cpu().regs.read8(0x30, 0), 0x00);
    assert_eq!(m.cpu().regs.read8(0x35, 0), 0x5C);

    // VECT_FLASHERS + VECT_FLASHWRITE (1 × 256-byte page from `$4300` -> CS0 `$07A000`)
    for i in 0..256u32 {
        m.bus_mut().write8(0x4300 + i, (i as u8) ^ 0xA5);
    }
    m.cpu_mut().regs.write8(0x30, 0, 0);
    m.cpu_mut().regs.write8(0x35, 0, 9);
    m.dispatch_hle_vector(sys_vec::FLASHERS);
    assert_eq!(m.cpu().regs.read8(0x30, 0), 0x00);

    m.cpu_mut().regs.write8(0x30, 0, 0);
    m.cpu_mut().regs.write16(0x34, 0, 1);
    m.cpu_mut().regs.write32(0x3C, 0, 0x0000_4300);
    m.cpu_mut().regs.write32(0x38, 0, 0x0007_A000);
    m.dispatch_hle_vector(sys_vec::FLASHWRITE);
    assert_eq!(m.cpu().regs.read8(0x30, 0), 0x00);
    assert_eq!(m.bus().peek8(0x0027_A000), 0xA5);
    assert_eq!(m.bus().peek8(0x0027_A0FF), 0xFF ^ 0xA5);

    // 2. Mount clean-room synthetic 64 KiB BYO `ngp-bios` that writes marker `0x7E` to `$4000`
    let mut custom_bios = vec![0x00u8; NGP_BIOS_BYTES];
    custom_bios[0xFF00..0xFF04].copy_from_slice(&0x00FF_0040u32.to_le_bytes());
    custom_bios[0x0040..0x0048].copy_from_slice(&[0xF1, 0x00, 0x40, 0x00, 0x7E, 0x05, 0x68, 0xFD]);
    m.mount_firmware(firmware_ids::NGP_BIOS, custom_bios)
        .unwrap();
    assert!(!m.hle_active());
    let neutral = InputFrame::neutral();
    let _ = run_frames(&mut m, 1, &neutral);
    assert_eq!(m.bus().peek8(0x4000), 0x7E);

    // Force `NgpBiosMode::Hle` overrides mounted BYO cleanly
    assert!(m.set_bios_mode(NgpBiosMode::Hle));
    assert!(m.hle_active());
    let _ = run_frames(&mut m, 1, &neutral);
    assert_eq!(m.bus().peek8(smoke_addrs::FRAME_COUNT), 1);

    // Switch back to Auto, then `clear_firmware` reverts cleanly to HLE
    assert!(m.set_bios_mode(NgpBiosMode::Auto));
    assert!(!m.hle_active());
    m.clear_firmware(firmware_ids::NGP_BIOS).unwrap();
    assert!(m.hle_active());
}

#[test]
fn savestate_split_run_determinism_dirty_page_rewind_and_cheats() {
    let neutral = InputFrame::neutral();
    let mut right_a = InputFrame::neutral();
    right_a.set_button(0, ngp_button_bits::RIGHT | ngp_button_bits::A, true);

    // Reference unbroken 10-frame run
    let mut m_ref = NgpMachine::new();
    let _ = run_frames(&mut m_ref, 5, &neutral);
    let (fb_ref, audio_ref, _) = run_frames(&mut m_ref, 5, &right_a);

    // Split run: save WMLT at frame 5, load into fresh machine, continue 5 frames -> bit-exact!
    let mut m_split = NgpMachine::new();
    let _ = run_frames(&mut m_split, 5, &neutral);
    let wmlt = save_machine_state(&m_split, NGP_SCHEMA_VERSION, true).unwrap();
    assert!(
        wmlt.len() < 48 * 1024,
        "Guest-only WMLT unexpectedly large: {} bytes",
        wmlt.len()
    );

    let mut m_loaded = NgpMachine::new();
    load_machine_state(
        &mut m_loaded,
        &wmlt,
        NGP_SCHEMA_VERSION,
        SchemaPolicy::StrictExact,
        true,
    )
    .unwrap();
    let (fb_loaded, audio_loaded, _) = run_frames(&mut m_loaded, 5, &right_a);

    assert_eq!(fb_ref, fb_loaded);
    assert_eq!(audio_ref, audio_loaded);
    assert_eq!(m_ref.cpu().snapshot(), m_loaded.cpu().snapshot());
    assert_eq!(m_ref.z80().to_bytes(), m_loaded.z80().to_bytes());

    // Stride-1 Dirty-Page Rewind round-trip
    let mut m_rw = NgpMachine::new();
    let mut rewind = RewindBuffer::new(RewindConfig {
        enabled: true,
        stride: 1,
        max_bytes: 4 * 1024 * 1024,
        schema_version: NGP_SCHEMA_VERSION,
    });
    let mut fb = OwnedFramebuffer::new_single(NGP_DISPLAY_WIDTH, NGP_DISPLAY_HEIGHT);
    let mut audio = VecAudioSink::with_capacity_frames(2048);
    for step in 0..8 {
        let inp = if step >= 4 { &right_a } else { &neutral };
        let mut ctx = FrameContext::new(inp, &mut fb, &mut audio);
        ctx.drc_fill_ratio = 0.5;
        let stats = m_rw.run_frame(&mut ctx).unwrap();
        rewind
            .record_machine_frame(&mut m_rw, stats.frame_number, *inp)
            .unwrap();
    }
    assert_eq!(m_rw.bus().peek8(smoke_addrs::SPRITE_X), 76);
    let landed = rewind.rewind_frames(4, &mut m_rw, &mut fb).unwrap();
    assert_eq!(landed, 4);
    assert_eq!(m_rw.bus().peek8(smoke_addrs::SPRITE_X), 72);

    // NgpCheatDecoder integration: Main RAM + Z80 RAM + ROM Patch
    let mut cheats = CheatTable::new();
    cheats.add(CheatEntry {
        id: 0,
        name: String::from("Pin Sprite X"),
        raw_code: String::from("004102:55"),
        enabled: true,
        kind: NgpCheatDecoder.decode("004102:55").unwrap(),
    });
    cheats.add(CheatEntry {
        id: 0,
        name: String::from("Z80 Scratch"),
        raw_code: String::from("Z80:0F00:3C"),
        enabled: true,
        kind: NgpCheatDecoder.decode("Z80:0F00:3C").unwrap(),
    });
    cheats.add(CheatEntry {
        id: 0,
        name: String::from("ROM Byte"),
        raw_code: String::from("ROM:000022:77"),
        enabled: true,
        kind: NgpCheatDecoder.decode("ROM:000022:77").unwrap(),
    });
    m_rw.sync_cheats(&cheats);
    assert_eq!(m_rw.bus().peek8(smoke_addrs::SPRITE_X), 0x55);
    assert_eq!(m_rw.bus().peek8(0x0000_7F00), 0x3C);
    assert_eq!(m_rw.bus().peek8(0x0020_0022), 0x77);
}

struct TraceCollector {
    traces: Vec<CpuTraceRecord>,
    mem_ops: usize,
}

impl DebugProbe for TraceCollector {
    fn on_cpu_trace(&mut self, record: &CpuTraceRecord) {
        self.traces.push(*record);
    }

    fn on_memory_access(&mut self, _cpu_id: u8, _addr: u32, _value: u32, _is_write: bool) {
        self.mem_ops += 1;
    }
}

#[test]
fn dual_cpu_debug_inspector_breakpoints_and_trace_probe() {
    let mut m = NgpMachine::new();
    let neutral = InputFrame::neutral();
    let _ = run_frames(&mut m, 2, &neutral);

    assert_eq!(m.cpu_count(), 2);
    assert!(m.read_registers(0).iter().any(|r| r.name == "PC"));
    assert!(m.read_registers(0).iter().any(|r| r.name == "XWA3"));
    assert!(m.read_registers(1).iter().any(|r| r.name == "AF"));
    assert!(m.read_registers(1).iter().any(|r| r.name == "EN"));
    assert!(m.write_register(0, "XWA", 0x1234_5678));
    assert_eq!(m.cpu().xwa(), 0x1234_5678);
    assert!(m.write_register(1, "BC", 0xABCD));
    assert_eq!(m.z80().bc(), 0xABCD);

    let d0 = m.disassemble(0, smoke_addrs::ENTRY_PC, 4);
    assert_eq!(d0.len(), 4);
    assert!(!d0[0].text.is_empty());
    let d1 = m.disassemble(1, 0x0000, 4);
    assert_eq!(d1.len(), 4);
    assert!(d1[0].text.contains("DI"));

    assert_eq!(m.memory_regions().len(), 8);
    assert_eq!(m.memory_regions()[0].name, "MAIN_RAM");
    assert_eq!(m.memory_regions()[1].name, "Z80_RAM");
    assert_eq!(m.write_memory(0, 0x0200, &[0x11, 0x22]), 2);
    let mut buf = [0u8; 2];
    assert_eq!(m.read_memory(0, 0x0200, &mut buf), 2);
    assert_eq!(buf, [0x11, 0x22]);

    let snap = m.inspect_video_state();
    assert_eq!(snap.tile_atlas_width, 128);
    assert_eq!(snap.tile_atlas_height, 256);
    assert_eq!(snap.tile_atlas_rgba.len(), 128 * 256 * 4);
    assert_eq!(snap.oam_summary.len(), 4);
    assert!(snap.extra_registers.iter().any(|r| r.name == "T6W_T0"));
    assert!(snap.extra_registers.iter().any(|r| r.name == "DAC_LR"));
    assert!(snap
        .extra_registers
        .iter()
        .any(|r| r.name == "FLASH_MOD_BLK"));

    // Trace probe & breakpoint hit during single-stepping
    let bp_pc = m.cpu().pc();
    let bp_id = m.set_breakpoint(0, bp_pc, BreakpointKind::Execute);
    assert_eq!(m.list_breakpoints().len(), 1);
    let mut fb = OwnedFramebuffer::new_single(NGP_DISPLAY_WIDTH, NGP_DISPLAY_HEIGHT);
    let mut audio = VecAudioSink::with_capacity_frames(2048);
    let mut probe = TraceCollector {
        traces: Vec::new(),
        mem_ops: 0,
    };
    let mut ctx = FrameContext::new(&neutral, &mut fb, &mut audio);
    let st = m.step_instruction(&mut ctx, Some(&mut probe)).unwrap();
    assert_eq!(st.instructions_executed, 1);
    assert_eq!(probe.traces.len(), 1);
    m.clear_breakpoint(bp_id);
    assert!(m.list_breakpoints().is_empty());

    // Verify Slot 1 mount & eject paths cleanly
    m.mount_media(
        media_slots::FLASH,
        Box::new(MemoryBlockStorage::new_writable(Vec::new())),
    )
    .unwrap();
    m.eject_media(media_slots::FLASH).unwrap();
}

#[cfg(feature = "wasm")]
#[test]
fn wasm_abi_wrapper_exposes_all_web_methods() {
    use crate::WasmulatorNgp;

    let mut core = WasmulatorNgp::new();
    assert!(core
        .descriptor_json()
        .contains("\"SNK Neo Geo Pocket / Color\""));

    core.set_ngp_config("color", "jp", false, "k1ge-green", "hle");
    assert_eq!(core.bridge().machine().config().model, NgpModel::Color);
    assert_eq!(core.bridge().machine().config().language, NgpLanguage::Jp);
    assert!(!core.bridge().machine().config().lcd_color_correction);
    assert_eq!(
        core.bridge().machine().config().mono_palette,
        NgpMonoPalette::K1geGreen
    );
    assert_eq!(core.bridge().machine().config().bios_mode, NgpBiosMode::Hle);

    core.set_ngp_model("auto");
    core.set_ngp_language("en");
    core.set_ngp_video_options(true, "k1ge-amber");
    core.set_ngp_bios_mode("auto");

    let audio_frames = core.run_frame(0.5, true).unwrap();
    assert!(audio_frames >= 790);
    assert_eq!(core.frame_number(), 1);
    assert_eq!(core.video_width(0), 160);
    assert_eq!(core.video_height(0), 152);

    // Press OPTION via linear input buffer -> triggers Flash save -> export_media returns NGF1
    let mut inp = InputFrame::neutral();
    inp.set_button(0, ngp_button_bits::OPTION, true);
    core.bridge_mut()
        .input_buffer_mut()
        .copy_from_slice(&inp.to_bytes());
    core.run_frame(0.5, true).unwrap();
    assert!(core.persistent_dirty());
    let exported = core.export_media(media_slots::FLASH);
    assert_eq!(&exported[0..4], &NGF1_MAGIC);

    // SaveState + Rewind round-trip via WASM bridge
    let saved = core.save_state(true).unwrap();
    core.run_frame(0.5, true).unwrap();
    assert_eq!(core.bridge().machine().frame_number, 3);
    core.load_state(&saved, true).unwrap();
    assert_eq!(core.bridge().machine().frame_number, 2);
    core.run_frame(0.5, true).unwrap();
    core.run_frame(0.5, true).unwrap();
    assert_eq!(core.frame_number(), 4);
    let landed = core.rewind_frames(1).unwrap();
    assert_eq!(landed, 3);

    // Firmware mount + clear_firmware
    let bios = vec![0x00u8; NGP_BIOS_BYTES];
    core.mount_firmware(firmware_ids::NGP_BIOS, &bios).unwrap();
    assert!(!core.bridge().machine().hle_active());
    core.clear_firmware(firmware_ids::NGP_BIOS).unwrap();
    assert!(core.bridge().machine().hle_active());
}

#[test]
fn rtc_deterministic_rollover_leap_year_and_alarm_irq() {
    use crate::rtc::NgpRtc;

    let mut rtc = NgpRtc::new();
    // 2000-02-28 23:59:59 -> leap year rolls to 2000-02-29 00:00:00!
    rtc.set_datetime(0, 2, 28, 23, 59, 59);
    rtc.set_alarm_bcd(0x29, 0x00, 0x00);
    assert!(rtc.tick(crate::profile::NGP_MASTER_CLOCK_HZ));
    assert_eq!(rtc.month, 2);
    assert_eq!(rtc.day, 29);
    assert_eq!(rtc.hour, 0);
    assert_eq!(rtc.minute, 0);
    assert_eq!(rtc.second, 0);

    // 2001-02-28 23:59:59 -> non-leap year rolls directly to 2001-03-01 00:00:00!
    rtc.set_datetime(1, 2, 28, 23, 59, 59);
    assert!(!rtc.tick(crate::profile::NGP_MASTER_CLOCK_HZ));
    assert_eq!(rtc.month, 3);
    assert_eq!(rtc.day, 1);

    // Direct register `$91..=$97` BCD read matches `to_bios_bcd_bytes()`
    let bcd = rtc.to_bios_bcd_bytes();
    for (i, &expected) in bcd.iter().enumerate() {
        assert_eq!(rtc.read_reg(0x91 + (i as u8)), expected);
    }
}

#[test]
fn direct_call_through_fffe00_vector_table_and_audio_stereo_dac_separation() {
    let mut m = NgpMachine::new_empty(NgpConfig::default());
    // Tiny TLCS-900/H program at `$200040`:
    //   LD RB3, #3            (C7 35 03 03)  -> clock gear /8
    //   CALL ($FF0208)        (1D 08 02 FF)  -> direct call to VECT_CLOCKGEARSET stub (`$FFFE04` target!)
    //   LD ($4010), #$99      (F1 10 40 00 99) -> proves `RET` returned cleanly!
    //   HALT; JR T, -3        (05 68 FD)
    let mut rom = vec![0xFFu8; 64 * 1024];
    rom[0x1C..0x20].copy_from_slice(&0x0020_0040u32.to_le_bytes());
    rom[0x23] = 0x10;
    let prog: &[u8] = &[
        0xC7, 0x35, 0x03, 0x03, // LD RB3, #3
        0x1D, 0x08, 0x02, 0xFF, // CALL $FF0208 (`VECT_CLOCKGEARSET` stub)
        0xF1, 0x10, 0x40, 0x00, 0x99, // LD ($4010), #$99
        0x05, 0x68, 0xFD, // HALT; JR T, -3
    ];
    rom[0x40..0x40 + prog.len()].copy_from_slice(prog);
    m.load_cartridge_bytes(rom).unwrap();

    let neutral = InputFrame::neutral();
    let _ = run_frames(&mut m, 1, &neutral);
    assert_eq!(m.cpu().clock_gear(), ClockGear::Div8);
    assert_eq!(m.bus().peek8(0x4010), 0x99);

    // Stereo Dual 8-bit PCM DACs (`$A2` Left, `$A3` Right) + `$B8` mute check
    m.bus_mut().write8(0xA2, 0xFF); // Left high (+1.0)
    m.bus_mut().write8(0xA3, 0x80); // Right centered (0.0)
    let (_, stereo_l, _) = run_frames(&mut m, 1, &neutral);
    let max_l = stereo_l
        .iter()
        .step_by(2)
        .fold(0.0f32, |a, &b| a.max(b.abs()));
    let max_r = stereo_l
        .iter()
        .skip(1)
        .step_by(2)
        .fold(0.0f32, |a, &b| a.max(b.abs()));
    assert!(max_l > 0.25, "Expected strong left DAC signal, got {max_l}");
    assert!(
        max_r < 0.01,
        "Expected silent right DAC channel, got {max_r}"
    );

    // Mute via `$B8 = 0xAA` -> audio decays to exact silence
    m.bus_mut().write8(0xB8, 0xAA);
    let _ = run_frames(&mut m, 1, &neutral);
    let (_, muted, _) = run_frames(&mut m, 1, &neutral);
    assert!(muted.iter().all(|&s| s.abs() < 1e-5));
}

#[test]
fn ppu_window_oow_border_neg_invert_global_sprite_offset_and_gemodeset() {
    let mut ppu = NgpPpu::new(NgpEffectiveModel::Color, false, NgpMonoPalette::Grayscale);
    // OOW color 1 (`$83F2` = 0x00F0 green), BG color 0 (`$83E0` = 0x000F red, enabled `$8118 = 0x80`)
    ppu.write8(0x03F2, 0xF0);
    ppu.write8(0x03F3, 0x00);
    ppu.write8(0x03E0, 0x0F);
    ppu.write8(0x03E1, 0x00);
    ppu.write8(0x0118, 0x80);
    // Window `[10..50) x [10..50)`, OOW index = 1 (`$8012 = 0x01`)
    ppu.write8(0x0002, 10);
    ppu.write8(0x0003, 10);
    ppu.write8(0x0004, 40);
    ppu.write8(0x0005, 40);
    ppu.write8(0x0012, 0x01);

    ppu.render_scanline(5); // outside Y window -> OOW green
    assert_eq!(
        &ppu.framebuffer[5 * 160 * 4..5 * 160 * 4 + 4],
        &[0x00, 0xFF, 0x00, 0xFF]
    );

    ppu.render_scanline(20);
    assert_eq!(
        &ppu.framebuffer[(20 * 160 + 5) * 4..(20 * 160 + 5) * 4 + 4],
        &[0x00, 0xFF, 0x00, 0xFF]
    );
    assert_eq!(
        &ppu.framebuffer[(20 * 160 + 20) * 4..(20 * 160 + 20) * 4 + 4],
        &[0xFF, 0x00, 0x00, 0xFF]
    );

    // Enable NEG display invert (`$8012 = 0x81`) -> red inside becomes cyan `[0x00, 0xFF, 0xFF, 0xFF]`
    ppu.write8(0x0012, 0x81);
    ppu.render_scanline(20);
    assert_eq!(
        &ppu.framebuffer[(20 * 160 + 20) * 4..(20 * 160 + 20) * 4 + 4],
        &[0x00, 0xFF, 0xFF, 0xFF]
    );

    // Global sprite offset (`$8020 = 16`, `$8021 = 16`) shifts sprite (4,4) to (20,20)
    ppu.write8(0x0012, 0x01);
    for row in 0..8 {
        ppu.char_ram[16 + row * 2] = 0xFF;
        ppu.char_ram[16 + row * 2 + 1] = 0xFF;
    }
    ppu.write8(0x0206, 0x00);
    ppu.write8(0x0207, 0x0F); // Sprite pal 0 color 3 = Blue
    ppu.write8(0x0020, 16);
    ppu.write8(0x0021, 16);
    ppu.sprite_ram[0] = 1;
    ppu.sprite_ram[1] = 3 << 3;
    ppu.sprite_ram[2] = 4;
    ppu.sprite_ram[3] = 4;
    ppu.render_scanline(20);
    assert_eq!(
        &ppu.framebuffer[(20 * 160 + 20) * 4..(20 * 160 + 20) * 4 + 4],
        &[0x00, 0x00, 0xFF, 0xFF]
    );
}

#[test]
fn halted_z80_and_muted_audio_fast_paths_are_bit_exact() {
    use crate::audio::NgpAudio;
    use crate::bus::Z80BusView;

    // 1. Halted Z80A state after running frames matches stepping CpuZ80 directly (including R & cycles).
    let mut m = NgpMachine::new();
    let neutral = InputFrame::neutral();
    let _ = run_frames(&mut m, 2, &neutral);
    assert!(m.bus().z80_enabled);
    assert!(m.z80().is_halted());

    // Snapshot halted Z80 before 1 frame, then compare fast-forwarded frame vs direct Z80 run_cycles
    // over the exact same scanline slices (152 * (356 + 159) + 47 * 515).
    let mut z80_ref = wasmulator_cpu_z80::CpuZ80::from_bytes(&m.z80().to_bytes());
    let mut z80_accum = m.z80_clock_accum;
    let mut scratch_bus = crate::bus::NgpBus::new(m.config());
    scratch_bus.z80_ram = m.bus().z80_ram;
    for line in 0..crate::profile::NGP_LINES_PER_FRAME {
        if line < crate::profile::NGP_ACTIVE_LINES {
            for slice in [
                crate::profile::NGP_ACTIVE_CLOCKS_PER_LINE,
                crate::profile::NGP_HBLANK_CLOCKS_PER_LINE,
            ] {
                let total = z80_accum + slice;
                let zc = total >> 1;
                z80_accum = total & 1;
                if zc > 0 {
                    let mut zbus = Z80BusView {
                        bus: &mut scratch_bus,
                    };
                    let _ = z80_ref.run_cycles(&mut zbus, zc);
                }
            }
        } else {
            let total = z80_accum + crate::profile::NGP_CLOCKS_PER_LINE;
            let zc = total >> 1;
            z80_accum = total & 1;
            if zc > 0 {
                let mut zbus = Z80BusView {
                    bus: &mut scratch_bus,
                };
                let _ = z80_ref.run_cycles(&mut zbus, zc);
            }
        }
    }

    let _ = run_frames(&mut m, 1, &neutral);
    assert_eq!(
        m.z80().to_bytes(),
        z80_ref.to_bytes(),
        "Halted Z80A fast-forward must be 44/44 bytes bit-exact with CpuZ80::run_cycles"
    );

    // 2. Muted NgpAudio::tick batch T6w28::step_cycles produces bit-exact T6w28Snapshot vs unmuted ticks.
    let mut a_muted = NgpAudio::new();
    let mut a_unmuted = NgpAudio::new();
    for a in [&mut a_muted, &mut a_unmuted] {
        a.write_t6w28_left(0x8A);
        a.write_t6w28_left(0x1B);
        a.write_t6w28_left(0x92);
        a.write_t6w28_right(0x94);
        a.write_t6w28_right(0xE5);
    }
    a_muted.sound_chip_enabled = false;
    a_unmuted.sound_chip_enabled = true;
    for slice in [356u32, 159, 515, 64, 128, 33, 97] {
        a_muted.tick(slice);
        a_unmuted.tick(slice);
    }
    assert_eq!(
        a_muted.t6w28.save_snapshot(),
        a_unmuted.t6w28.save_snapshot()
    );
}
