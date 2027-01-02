// SPDX-License-Identifier: MIT
//! Comprehensive integration & determinism test suite for `wasmulator-fmtowns`
//! (`SystemId::FmTowns = 24`):
//! - All 5 required clean-room smoke cases from `tests/suites/fmtowns.toml`
//! - Dual-layer CRTC (Page 0/1 scroll, 1x..=16x integer zoom, 16/256/32768-color,
//!   priority/transparency, HSYNC/VSYNC IRQ, 15/31 kHz scanlines) & 1024-Sprite engine
//! - Audio mix: Ricoh RF5C68 8-ch PCM + YM2612 OPN2 FM + Red Book CD-DA + PIT Beeper -> 48 kHz DRC
//! - Storage: Towns CDC CD-ROM (`.iso`/`.cue`+`.bin`/hot-swap/DMA Ch3), uPD765A FDD0/FDD1,
//!   CoW `WCOV` v1 SCSI HDD (`.hdi`), Ricoh RF5C01 RTC, and 8 KiB CMOS RAM
//! - SaveState (`WMLT`) split-run determinism & Dirty-Page Rewind round-trip determinism
//! - Stage 1 IR vs Stage 2A `jit-wasm` vs Stage 2B Cranelift `native-jit` bit-exact parity
//! - `FmTownsCheatDecoder` Region 0 Main RAM cheats, `DebugInspector`, and `WasmulatorFmTowns` ABI.

use std::collections::HashSet;

use wasmulator_core_api::{
    button_bits, pointer_flags, BreakpointKind, DebugInspector, FrameContext, InputFrame, Machine,
    MemoryBlockStorage, NullAudioSink, OwnedFramebuffer, ResetKind, SystemId, VecAudioSink,
};
use wasmulator_cpu_x86::X86Bus;
use wasmulator_fmtowns::{
    build_synthetic_cdrom_iso, build_synthetic_cue_and_bin, build_synthetic_floppy_bin,
    build_synthetic_scsi_hdi, firmware_ids, firmware_sizes, media_slots, pack_grb555, smoke_addrs,
    FmTownsConfig, FmTownsMachine, FmTownsProfile, FmTownsScanlineMode, FmTownsSmokeScenario,
    FMTOWNS_CMOS_BYTES, FMTOWNS_MAX_HEIGHT, FMTOWNS_MAX_WIDTH, FMTOWNS_SCHEMA_VERSION,
};
use wasmulator_runtime::{
    load_machine_state, save_machine_state, xxhash64, CheatEngine, RewindBuffer, RewindConfig,
    SchemaPolicy,
};

fn run_frames_capture(
    machine: &mut FmTownsMachine,
    frames: usize,
    mut input_for_frame: impl FnMut(usize) -> InputFrame,
) -> (Vec<u8>, u16, u16, Vec<f32>) {
    let mut video = OwnedFramebuffer::new_single(FMTOWNS_MAX_WIDTH, FMTOWNS_MAX_HEIGHT);
    let mut audio = VecAudioSink::with_capacity_frames(48_000 * 4);

    for f in 0..frames {
        let inp = input_for_frame(f);
        video.begin_frame();
        let mut ctx = FrameContext {
            input: &inp,
            video: &mut video,
            audio: &mut audio,
            gpu_commands: None,
            drc_fill_ratio: 0.5,
            present_video: true,
        };
        machine.run_frame(&mut ctx).expect("run_frame succeeded");
    }

    let w = machine.bus().video.active_width;
    let h = machine.bus().video.active_height;
    let byte_len = (w as usize) * (h as usize) * 4;
    let pixels = video.presented_pixels(0).expect("display 0 presented")[..byte_len].to_vec();
    (pixels, w, h, audio.samples().to_vec())
}

/// Deterministic input script matching `tests/movies/fmtowns-smoke.wmov.jsonl`.
fn smoke_movie_input(frame: usize) -> InputFrame {
    let mut inp = InputFrame::neutral();
    match frame {
        10..=17 => {
            inp.keyboard_matrix[0..6].copy_from_slice(&[1, 2, 4, 8, 16, 32]);
            inp.keyboard_layout = 0;
        }
        18..=25 => {
            inp.keyboard_matrix[6..12].copy_from_slice(&[64, 128, 1, 2, 4, 8]);
            inp.keyboard_layout = 0;
        }
        26..=33 => {
            inp.keyboard_matrix[12..16].copy_from_slice(&[16, 32, 64, 128]);
            inp.keyboard_layout = 1;
        }
        40..=49 => {
            inp.pad_buttons[0] = 0x0559;
            inp.pad_buttons[1] = 0x0080_0AA6;
        }
        50..=59 => {
            inp.pad_buttons[0] = 0x0080_0AA6;
            inp.pad_buttons[1] = 0x0559;
        }
        66..=75 => {
            inp.pointer_x = 16;
            inp.pointer_y = -10;
            inp.pointer_buttons = 1;
            inp.pointer_flags = pointer_flags::ACTIVE | pointer_flags::RELATIVE;
        }
        76..=85 => {
            inp.pointer_x = -12;
            inp.pointer_y = 14;
            inp.pointer_buttons = 2;
            inp.pointer_flags = pointer_flags::ACTIVE | pointer_flags::RELATIVE;
        }
        86..=93 => {
            inp.pointer_x = 6;
            inp.pointer_y = 6;
            inp.pointer_buttons = 3;
            inp.pointer_flags = pointer_flags::ACTIVE | pointer_flags::RELATIVE;
        }
        94..=105 => {
            inp.pad_buttons[0] = 0x0811;
            inp.pad_buttons[1] = 0x0422;
            inp.pointer_x = -4;
            inp.pointer_y = -4;
            inp.pointer_buttons = 1;
            inp.pointer_flags = pointer_flags::ACTIVE | pointer_flags::RELATIVE;
            inp.keyboard_matrix[2] = 2;
            inp.keyboard_matrix[6] = 32;
            inp.keyboard_matrix[10] = 2;
            inp.keyboard_matrix[12] = 4;
            inp.keyboard_layout = 1;
        }
        _ => {}
    }
    inp
}

fn count_distinct_rgb(rgba: &[u8]) -> usize {
    let mut set = HashSet::new();
    for px in rgba.chunks_exact(4) {
        set.insert((px[0], px[1], px[2]));
    }
    set.len()
}

fn audio_rms_and_peak(samples: &[f32]) -> (f32, f32) {
    assert!(!samples.is_empty(), "audio samples should not be empty");
    let mut sum_sq = 0.0f64;
    let mut peak = 0.0f32;
    for &s in samples {
        assert!(s.is_finite(), "audio sample must be finite (got {s})");
        let a = s.abs();
        if a > peak {
            peak = a;
        }
        sum_sq += f64::from(s) * f64::from(s);
    }
    let rms = (sum_sq / (samples.len() as f64)).sqrt() as f32;
    (rms, peak)
}

#[test]
fn descriptor_profiles_and_byo_firmware_contracts() {
    let mut m = FmTownsMachine::new();
    assert_eq!(m.descriptor().id, SystemId::FmTowns);
    assert_eq!(m.descriptor().id as u8, 24);
    assert!(!m.use_wasm_jit(), "use_wasm_jit must default to false");
    assert_eq!(m.config().profile, FmTownsProfile::FmTowns33);
    assert_eq!(m.config().ram_mb, 16);
    assert_eq!(m.recommended_rewind_stride(), 8);

    // Locked media slots: 0=CDROM, 1=FDD0, 2=FDD1, 3=HDD0, 4=CMOS
    let slots = m.descriptor().media_slots;
    assert_eq!(slots.len(), 5);
    assert_eq!(slots[0].slot_id, media_slots::CDROM);
    assert_eq!(slots[1].slot_id, media_slots::FDD0);
    assert_eq!(slots[2].slot_id, media_slots::FDD1);
    assert_eq!(slots[3].slot_id, media_slots::HDD0);
    assert_eq!(slots[4].slot_id, media_slots::CMOS);

    // Profile constructors & RAM clamping
    let m16 = FmTownsMachine::fmtowns16();
    assert_eq!(m16.config().profile, FmTownsProfile::FmTowns16);
    assert_eq!(m16.config().ram_mb, 4);
    assert_eq!(FmTownsProfile::FmTowns16.clamp_ram_mb(32), 6);
    assert_eq!(FmTownsProfile::FmTowns20.clamp_ram_mb(32), 10);
    assert_eq!(FmTownsProfile::FmTowns33.clamp_ram_mb(1), 2);
    assert_eq!(FmTownsProfile::FmTowns33.clamp_ram_mb(32), 32);

    let m20 = FmTownsMachine::fmtowns20();
    assert_eq!(m20.config().profile, FmTownsProfile::FmTowns20);
    assert_eq!(m20.config().ram_mb, 8);

    let m33 = FmTownsMachine::fmtowns33();
    assert_eq!(m33.config().profile, FmTownsProfile::FmTowns33);
    assert_eq!(m33.config().ram_mb, 16);

    // Optional BYO firmware validation & clear fallback
    assert!(m.mount_firmware(firmware_ids::SYS, vec![0; 1024]).is_err());
    m.mount_firmware(firmware_ids::SYS, vec![0x90; firmware_sizes::SYS_BYTES])
        .unwrap();
    m.mount_firmware(firmware_ids::DOS, vec![0xAA; firmware_sizes::DOS_BYTES])
        .unwrap();
    m.mount_firmware(firmware_ids::F20, vec![0xBB; firmware_sizes::F20_BYTES])
        .unwrap();
    m.mount_firmware(firmware_ids::FNT, vec![0xCC; firmware_sizes::FNT_BYTES])
        .unwrap();
    assert_eq!(m.bus().peek8(0xC200_0000), 0xAA);
    assert_eq!(m.bus().peek8(0xC218_0000), 0xBB);
    assert_eq!(m.bus().peek8(0xC210_0000), 0xCC);
    assert_eq!(m.bus().peek8(0xFFFC_0000), 0x90);

    m.clear_firmware(firmware_ids::SYS).unwrap();
    m.clear_firmware(firmware_ids::DOS).unwrap();
    m.clear_firmware(firmware_ids::F20).unwrap();
    m.clear_firmware(firmware_ids::FNT).unwrap();
    assert_eq!(m.bus().peek8(0xFFFC_0000), b'W'); // Clean-room HLE BIOS restored!
}

#[test]
fn all_five_required_fmtowns_toml_smoke_cases() {
    // 1. fmtowns-smoke-33-crtc-sprites-rf5c68-120f
    {
        let mut m = FmTownsMachine::with_config(FmTownsConfig {
            profile: FmTownsProfile::FmTowns33,
            ram_mb: 16,
            scanline_mode: FmTownsScanlineMode::Off,
            use_wasm_jit: false,
        });
        let (px, w, h, audio) = run_frames_capture(&mut m, 120, smoke_movie_input);
        assert_eq!((w, h), (320, 240));
        assert!(count_distinct_rgb(&px) >= 16);
        let (rms, peak) = audio_rms_and_peak(&audio);
        assert!(rms > 0.005, "expected audible YM2612+RF5C68 mix, rms={rms}");
        assert!(peak <= 1.0, "audio peak exceeded 1.0: {peak}");
        assert!(m.bus().read_ram_u32(smoke_addrs::FRAME_COUNT) >= 100);
        assert_eq!(m.bus().read_ram_u32(smoke_addrs::FPU_RESULT), 1993);
        assert_eq!(m.bus().read_ram_u32(smoke_addrs::MACHINE_ID), 0x0801);
        assert_eq!(m.bus().read_ram_u32(smoke_addrs::CMOS_MAGIC), 0x4F54_4D46);
        assert_ne!(m.bus().read_ram_u32(smoke_addrs::KANJI_CHECKSUM), 0);
        assert!(m.bus().video.sprites_rendered_last >= 8);
    }

    // 2. fmtowns-smoke-16-dual-layer-15khz-120f
    {
        let mut m = FmTownsMachine::with_config(FmTownsConfig {
            profile: FmTownsProfile::FmTowns16,
            ram_mb: 4,
            scanline_mode: FmTownsScanlineMode::Khz15,
            use_wasm_jit: false,
        });
        let (px_15k, w, h, audio) = run_frames_capture(&mut m, 120, smoke_movie_input);
        assert_eq!((w, h), (320, 240));
        assert!(count_distinct_rgb(&px_15k) >= 12);
        let (_, peak) = audio_rms_and_peak(&audio);
        assert!(peak <= 1.0);
        assert_eq!(m.bus().read_ram_u32(smoke_addrs::MACHINE_ID), 0x0101);
        assert_eq!(m.bus().read_ram_u32(smoke_addrs::FPU_RESULT), 0);

        // Verify scanline mode visibly changes odd scanlines without resetting hardware
        m.set_scanline_mode(FmTownsScanlineMode::Off);
        let px_off = &m.bus().video.framebuffer[..(w as usize * h as usize * 4)];
        assert_ne!(xxhash64(&px_15k, 0), xxhash64(px_off, 0));
    }

    // 3. fmtowns-smoke-20-hicolor-640x480-jis-120f
    {
        let mut m = FmTownsMachine::with_config(FmTownsConfig {
            profile: FmTownsProfile::FmTowns20,
            ram_mb: 8,
            scanline_mode: FmTownsScanlineMode::Khz31,
            use_wasm_jit: false,
        });
        let (px, w, h, audio) = run_frames_capture(&mut m, 120, smoke_movie_input);
        assert_eq!((w, h), (640, 480));
        assert!(count_distinct_rgb(&px) >= 16);
        let (_, peak) = audio_rms_and_peak(&audio);
        assert!(peak <= 1.0);
        assert_eq!(m.bus().read_ram_u32(smoke_addrs::MACHINE_ID), 0x0501);
        assert_ne!(m.bus().read_ram_u32(smoke_addrs::KANJI_CHECKSUM), 0);
    }

    // 4. fmtowns-smoke-33-rf5c68-ym2612-cdda-180f
    {
        let mut m = FmTownsMachine::with_config(FmTownsConfig {
            profile: FmTownsProfile::FmTowns33,
            ram_mb: 32,
            scanline_mode: FmTownsScanlineMode::Off,
            use_wasm_jit: false,
        });
        let (px, w, h, audio) = run_frames_capture(&mut m, 180, smoke_movie_input);
        assert_eq!((w, h), (320, 240));
        assert!(count_distinct_rgb(&px) >= 16);
        let (rms, peak) = audio_rms_and_peak(&audio);
        assert!(rms > 0.005);
        assert!(peak <= 1.0);
        assert!(m.bus().read_ram_u32(smoke_addrs::FRAME_COUNT) >= 150);
    }

    // 5. fmtowns-smoke-cow-scsi-fdd-cmos-120f
    {
        let mut m = FmTownsMachine::with_smoke_scenario(
            FmTownsConfig::default(),
            FmTownsSmokeScenario::StorageCowScsiFddCmos,
        );
        let (px, w, h, audio) = run_frames_capture(&mut m, 120, smoke_movie_input);
        assert_eq!((w, h), (320, 240));
        assert!(count_distinct_rgb(&px) >= 16);
        let (_, peak) = audio_rms_and_peak(&audio);
        assert!(peak <= 1.0);
        assert_eq!(m.bus().read_ram_u32(smoke_addrs::CMOS_MAGIC), 0x4F54_4D46);
    }
}

#[test]
fn crtc_dual_layer_zoom_priority_and_1024_sprites() {
    let mut m = FmTownsMachine::new();
    let bus = m.bus_mut();

    // Configure 320x240 dual-layer: Page 0 = 16-color (4bpp) zoomed 4x/4x, Page 1 = 32768-color sprites
    bus.video.write_io(0x0440, 27);
    bus.video.write_crtc_data16(0x0033); // HZ0 = 4x (3+1), VZ0 = 4x (3+1), Page 1 = 1x/1x
    bus.video.write_io(0x0440, 28);
    bus.video.write_crtc_data16(0x8036); // START=1, CL1=3 (32768-color), CL0=1 (16-color), SCSEL=2 (2-layer)
    bus.video.write_io(0x0440, 29);
    bus.video.write_crtc_data16(0x0005); // CLKSEL=1, CLKDIV=1 -> 320x240
    bus.video.write_io(0x0440, 20);
    bus.video.write_crtc_data16(40); // LO0 = 160 bytes/line (40 * 4, 4bpp)

    // Set palette index 1 = pure red, index 2 = pure green
    bus.video.write_io(0xFD90, 1);
    bus.video.write_io(0xFD92, 0x00);
    bus.video.write_io(0xFD94, 0xFF);
    bus.video.write_io(0xFD96, 0x00);
    bus.video.write_io(0xFD90, 2);
    bus.video.write_io(0xFD92, 0x00);
    bus.video.write_io(0xFD94, 0x00);
    bus.video.write_io(0xFD96, 0xFF);

    // Pixel (0,0) = color 1, pixel (1,0) = color 2 in Page 0 VRAM (`0x21`)
    bus.video.vram[0] = 0x21;

    // Populate ALL 1,024 hardware sprites (start_idx = 0 -> draws 1024 sprites!)
    // Direct GRB555 pattern 16 (strip 2, col 0 -> offset 8192): solid pure blue
    let blue_grb = pack_grb555(0, 0, 31, false);
    for row in 0..16usize {
        for x in 0..16usize {
            let off = 2 * 4096 + row * 256 + x * 2;
            bus.video.sprite_ram[off..off + 2].copy_from_slice(&blue_grb.to_le_bytes());
        }
    }
    for i in 0..1024usize {
        let off = i * 8;
        let sx = ((i % 16) * 16) as u16;
        let sy = (((i / 16) % 15) * 16) as u16;
        bus.video.sprite_ram[off..off + 2].copy_from_slice(&sx.to_le_bytes());
        bus.video.sprite_ram[off + 2..off + 4].copy_from_slice(&sy.to_le_bytes());
        bus.video.sprite_ram[off + 4..off + 6].copy_from_slice(&16u16.to_le_bytes()); // pat 16
        bus.video.sprite_ram[off + 6..off + 8].copy_from_slice(&0u16.to_le_bytes());
        // direct RGB555
    }
    bus.video.write_io(0x0450, 0);
    bus.video.write_io(0x0452, 0x00); // start_idx lo = 0
    bus.video.write_io(0x0450, 1);
    bus.video.write_io(0x0452, 0x80); // SPEN = 1, start_idx hi = 0 -> all 1024 sprites!
    bus.video.write_io(0x0450, 6);
    bus.video.write_io(0x0452, 0x01); // Trigger transfer
    assert_eq!(bus.video.sprites_rendered_last, 1024);
    assert!(bus.video.sprite_busy_cycles > 50_000);

    // Priority: Page 1 (sprites) in front (`VOUT0 bit 4 PRTY = 1`) -> (0,0) is blue
    bus.video.write_io(0x0448, 0);
    bus.video.write_io(0x044A, 0x1F);
    bus.video.render_frame();
    assert_eq!(&bus.video.framebuffer[0..4], &[0x00, 0x00, 0xFF, 0xFF]);

    // Flip layer priority: Page 0 in front (`VOUT0 bit 4 PRTY = 0`) -> 4x zoom makes (0..4, 0) red and (4..8, 0) green!
    bus.video.write_io(0x0448, 0);
    bus.video.write_io(0x044A, 0x0F);
    bus.video.render_frame();
    assert_eq!(&bus.video.framebuffer[0..4], &[0xFF, 0x00, 0x00, 0xFF]);
    assert_eq!(
        &bus.video.framebuffer[3 * 4..4 * 4],
        &[0xFF, 0x00, 0x00, 0xFF]
    );
    assert_eq!(
        &bus.video.framebuffer[4 * 4..5 * 4],
        &[0x00, 0xFF, 0x00, 0xFF]
    );
}

#[test]
fn storage_cdc_cdda_fdd_cow_scsi_and_cmos_roundtrip() {
    let mut m = FmTownsMachine::new();

    // 1. Multi-track .cue + .bin CD-ROM + Red Book CD-DA + uPD71071 DMA Ch3
    let (cue, track_name, bin) = build_synthetic_cue_and_bin();
    m.mount_cue_track(track_name, bin);
    m.load_cue_manifest(&cue).unwrap();

    // Issue Towns CDC Mode 1 read LBA 0 via I/O ports `$04C0..$04C6` + DMA Ch3 into `0x0005_0000`
    {
        let bus = m.bus_mut();
        // Program DMAC Ch3: 2048 bytes (count = 2047) -> 0x0005_0000, I/O->Mem byte mode (`0x04`)
        bus.io_write8(0x00A1, 0x03); // Select Ch3
        bus.io_write8(0x00A2, 0xFF); // count lo = 0x07FF (2048 bytes)
        bus.io_write8(0x00A3, 0x07); // count hi
        bus.io_write8(0x00A4, 0x00);
        bus.io_write8(0x00A5, 0x00);
        bus.io_write8(0x00A6, 0x05);
        bus.io_write8(0x00A7, 0x00);
        bus.io_write8(0x00AA, 0x04); // I/O -> Mem byte mode
        bus.io_write8(0x00AF, 0x07); // Unmask Ch3 (bit 3 = 0)

        // CDC Read Mode 1 from 00:02:00 (LBA 0) to 00:02:00 (enable DMA + arm $04C6 bit 4)
        bus.io_write8(0x04C0, 0x03); // Enable IRQ + DMA
        for &p in &[0x00u8, 0x02, 0x00, 0x00, 0x02, 0x00, 0x00, 0x00] {
            bus.io_write8(0x04C4, p);
        }
        bus.io_write8(0x04C2, 0x02); // Read Mode 1
        bus.io_write8(0x04C6, 0x10); // Arm CDC DMA transfer
        assert_eq!(bus.read_ram_u32(0x0005_0000), u32::from_le_bytes(*b"IPL4"));

        // Start Red Book CD-DA playback on Track 2 (LBA 20..29 -> MSF 00:02:20 .. 00:02:29)
        for &p in &[0x00u8, 0x02, 0x20, 0x00, 0x02, 0x29, 0x00, 0x00] {
            bus.io_write8(0x04C4, p);
        }
        bus.io_write8(0x04C2, 0x04); // Play CD-DA
        assert!(bus.storage.cdc.cdda_playing);
        let sample = bus.storage.cdc.next_cdda_sample();
        assert_eq!(sample, (12_000, -12_000));
    }

    // Hot-swap ISO disc on slot 0
    let iso = build_synthetic_cdrom_iso();
    m.swap_disc(Box::new(MemoryBlockStorage::new_read_only(iso)))
        .unwrap();
    assert!(m.bus().storage.cdc.has_disc());

    // 2. Writable FDD0 (.bin 1.23 MiB via Upd765::mount_pc_disk)
    let fdd_img = build_synthetic_floppy_bin();
    m.mount_media(
        media_slots::FDD0,
        Box::new(MemoryBlockStorage::new_writable(fdd_img)),
    )
    .unwrap();
    let payload = [0x5Au8; 1024];
    m.bus_mut()
        .storage
        .hle_fdd_write_sector(0, 1, 0, 1, &payload)
        .unwrap();
    assert!(m.media_slot_dirty(media_slots::FDD0));
    let mut readback = Vec::new();
    m.bus_mut()
        .storage
        .hle_fdd_read_sector(0, 1, 0, 1, &mut readback)
        .unwrap();
    assert_eq!(readback, payload);
    let exported_fdd = m.export_media_bytes(media_slots::FDD0);
    assert_eq!(exported_fdd.len(), 77 * 2 * 8 * 1024);

    // 3. CoW SCSI HDD (.hdi) + SCSI CDB commands + WCOV v1 overlay import/export
    let hdi = build_synthetic_scsi_hdi();
    m.mount_media(
        media_slots::HDD0,
        Box::new(MemoryBlockStorage::new_read_only(hdi.clone())),
    )
    .unwrap();
    assert!(!m.media_slot_dirty(media_slots::HDD0));
    let stats_clean = m.cow_stats_json();
    assert!(stats_clean.contains("\"mounted\":true"));
    assert!(stats_clean.contains("\"dirtyBlocks\":0"));

    // Write LBA 2 via SCSI WRITE(10) on authentic FM Towns SCSI ports `$0C30`/`$0C32`
    {
        let bus = m.bus_mut();
        bus.io_write8(0x0C30, 0x81); // Host ID 7 (0x80) | Target 0 (0x01)
        bus.io_write8(0x0C32, 0x04); // Assert SEL (bit 2)
        bus.io_write8(0x0C32, 0x00); // Release SEL -> Command phase
        let cdb_w10 = [0x2Au8, 0, 0, 0, 0, 2, 0, 0, 1, 0]; // WRITE(10) LBA=2 count=1
        for b in cdb_w10 {
            bus.io_write8(0x0C30, b);
        }
        for i in 0..512usize {
            bus.io_write8(0x0C30, (i & 0xFF) as u8);
        }
        assert_eq!(bus.io_read8(0x0C30), 0x00); // Status GOOD
        assert_eq!(bus.io_read8(0x0C30), 0x00); // MessageIn
    }
    assert!(m.media_slot_dirty(media_slots::HDD0));
    let overlay = m.export_cow_overlay(media_slots::HDD0);
    assert_eq!(&overlay[0..4], b"WCOV");
    let stats_dirty = m.cow_stats();
    assert_eq!(stats_dirty.dirty_blocks, 1);
    assert!(stats_dirty.total_overlay_bytes > 4096);

    // Mount fresh immutable base HDD and restore sparse WCOV overlay
    let mut m2 = FmTownsMachine::new();
    m2.mount_media(
        media_slots::HDD0,
        Box::new(MemoryBlockStorage::new_read_only(hdi)),
    )
    .unwrap();
    m2.import_cow_overlay(media_slots::HDD0, &overlay).unwrap();
    let mut sec2 = Vec::new();
    m2.bus_mut()
        .storage
        .scsi
        .read_sectors(2, 1, &mut sec2)
        .unwrap();
    assert_eq!(sec2.len(), 512);
    assert_eq!(sec2[0], 0x00);
    assert_eq!(sec2[255], 0xFF);

    // Empty overlay slice resets cleanly to base
    m2.import_cow_overlay(media_slots::HDD0, &[]).unwrap();
    assert_eq!(m2.cow_stats().dirty_blocks, 0);

    // 4. 8 KiB Battery-Backed CMOS RAM (Slot 4)
    let mut cmos = vec![0u8; FMTOWNS_CMOS_BYTES];
    cmos[0..8].copy_from_slice(b"TESTCMOS");
    cmos[4096] = 0xAB;
    m.mount_media(
        media_slots::CMOS,
        Box::new(MemoryBlockStorage::new_writable(cmos)),
    )
    .unwrap();
    assert!(!m.media_slot_dirty(media_slots::CMOS));
    assert_eq!(m.bus().peek8(0xC214_1000), 0xAB);
    m.bus_mut().write8(0xC214_1001, 0xCD);
    assert!(m.media_slot_dirty(media_slots::CMOS));
    let exported_cmos = m.export_media_bytes(media_slots::CMOS);
    assert_eq!(exported_cmos.len(), FMTOWNS_CMOS_BYTES);
    assert_eq!(exported_cmos[4097], 0xCD);
}

#[test]
fn savestate_split_run_and_rewind_roundtrip_determinism() {
    // 1. Reference 120-frame continuous run
    let mut ref_m = FmTownsMachine::new();
    let (ref_px, _, _, ref_audio) = run_frames_capture(&mut ref_m, 120, smoke_movie_input);
    let ref_px_hash = xxhash64(&ref_px, 0);
    let ref_checksum = ref_m.bus().read_ram_u32(smoke_addrs::JIT_CHECKSUM);

    // 2. Split-run: 60 frames -> WMLT SaveState -> load into fresh machine -> 60 more frames
    let mut split_m = FmTownsMachine::new();
    let _ = run_frames_capture(&mut split_m, 60, smoke_movie_input);
    let state_bytes = save_machine_state(&split_m, FMTOWNS_SCHEMA_VERSION, true)
        .expect("save_machine_state succeeded");
    assert_eq!(&state_bytes[0..4], b"WMLT");

    let mut restored_m = FmTownsMachine::new();
    load_machine_state(
        &mut restored_m,
        &state_bytes,
        FMTOWNS_SCHEMA_VERSION,
        SchemaPolicy::StrictExact,
        false,
    )
    .expect("load_machine_state succeeded");
    let (split_px, _, _, split_tail_audio) =
        run_frames_capture(&mut restored_m, 60, |f| smoke_movie_input(60 + f));

    assert_eq!(
        xxhash64(&split_px, 0),
        ref_px_hash,
        "SaveState split-run pixels must be 100% bit-exact"
    );
    assert_eq!(
        restored_m.bus().read_ram_u32(smoke_addrs::JIT_CHECKSUM),
        ref_checksum,
        "SaveState split-run CPU/RAM checksum must be 100% bit-exact"
    );
    // Verify tail 60 frames of audio match ref_audio tail bit-for-bit
    let tail_len = split_tail_audio.len();
    assert_eq!(
        &ref_audio[ref_audio.len() - tail_len..],
        split_tail_audio.as_slice(),
        "SaveState split-run 48 kHz audio must be 100% bit-exact"
    );

    // 3. Adaptive Dirty-Page XOR+LZ4 Rewind round-trip: run(120) -> rewind(30) -> replay(30)
    let mut rw_m = FmTownsMachine::new();
    let mut rewind = RewindBuffer::new(RewindConfig {
        enabled: true,
        max_bytes: 32 * 1024 * 1024,
        stride: 4,
        schema_version: FMTOWNS_SCHEMA_VERSION,
    });
    let mut video = OwnedFramebuffer::new_single(FMTOWNS_MAX_WIDTH, FMTOWNS_MAX_HEIGHT);
    let mut audio = NullAudioSink::new();

    for f in 0..120usize {
        let inp = smoke_movie_input(f);
        video.begin_frame();
        let mut ctx = FrameContext {
            input: &inp,
            video: &mut video,
            audio: &mut audio,
            gpu_commands: None,
            drc_fill_ratio: 0.5,
            present_video: true,
        };
        let stats = rw_m.run_frame(&mut ctx).unwrap();
        rewind
            .record_machine_frame(&mut rw_m, stats.frame_number, inp)
            .unwrap();
    }

    let landed = rewind
        .rewind_frames(30, &mut rw_m, &mut video)
        .expect("rewind 30 frames succeeded");
    assert_eq!(landed, 90);

    // Replay frames 90..120 with identical inputs
    for f in 90..120usize {
        let inp = smoke_movie_input(f);
        video.begin_frame();
        let mut ctx = FrameContext {
            input: &inp,
            video: &mut video,
            audio: &mut audio,
            gpu_commands: None,
            drc_fill_ratio: 0.5,
            present_video: true,
        };
        rw_m.run_frame(&mut ctx).unwrap();
    }
    let w = rw_m.bus().video.active_width as usize;
    let h = rw_m.bus().video.active_height as usize;
    let rw_px_hash = xxhash64(&video.presented_pixels(0).unwrap()[..w * h * 4], 0);
    assert_eq!(
        rw_px_hash, ref_px_hash,
        "Rewind round-trip pixels must be 100% bit-exact"
    );
    assert_eq!(
        rw_m.bus().read_ram_u32(smoke_addrs::JIT_CHECKSUM),
        ref_checksum,
        "Rewind round-trip RAM checksum must be 100% bit-exact"
    );
}

#[test]
fn stage1_vs_jit_backends_bit_exact_parity() {
    // Reference Stage 1 IR run (120 frames)
    let mut s1 = FmTownsMachine::new();
    let (s1_px, _, _, s1_audio) = run_frames_capture(&mut s1, 120, smoke_movie_input);
    let s1_px_hash = xxhash64(&s1_px, 0);
    let s1_checksum = s1.bus().read_ram_u32(smoke_addrs::JIT_CHECKSUM);
    let s1_frames = s1.bus().read_ram_u32(smoke_addrs::FRAME_COUNT);
    let s1_cycles = s1.cpu_state().cycles;
    assert_ne!(s1_px_hash, 0);
    assert_ne!(s1_checksum, 0x1234_5678);
    assert!(s1_frames >= 100);
    assert!(s1_cycles > 0);
    assert!(!s1_audio.is_empty());

    #[cfg(feature = "native-jit")]
    {
        let mut nj = FmTownsMachine::new_with_native_jit();
        assert!(nj.native_jit_enabled());
        let (nj_px, _, _, nj_audio) = run_frames_capture(&mut nj, 120, smoke_movie_input);
        assert_eq!(
            xxhash64(&nj_px, 0),
            s1_px_hash,
            "Stage 2B Cranelift native-jit pixels must match Stage 1 bit-exactly"
        );
        assert_eq!(
            nj_audio, s1_audio,
            "Stage 2B Cranelift native-jit audio must match Stage 1 bit-exactly"
        );
        assert_eq!(
            nj.bus().read_ram_u32(smoke_addrs::JIT_CHECKSUM),
            s1_checksum
        );
        assert_eq!(nj.bus().read_ram_u32(smoke_addrs::FRAME_COUNT), s1_frames);
        assert_eq!(nj.cpu_state().cycles, s1_cycles);
        if nj.native_jit().is_native_active() {
            assert!(
                nj.native_jit().compilations() > 0 && nj.native_jit().jit_hits() > 0,
                "expected Cranelift native-jit to compile and execute hot 386 blocks"
            );
        }
    }

    #[cfg(feature = "jit-wasm")]
    {
        let mut wj = FmTownsMachine::new();
        wj.set_use_wasm_jit(true);
        let (wj_px, _, _, wj_audio) = run_frames_capture(&mut wj, 120, smoke_movie_input);
        assert_eq!(
            xxhash64(&wj_px, 0),
            s1_px_hash,
            "Stage 2A jit-wasm pixels must match Stage 1 bit-exactly"
        );
        assert_eq!(
            wj_audio, s1_audio,
            "Stage 2A jit-wasm audio must match Stage 1 bit-exactly"
        );
        assert_eq!(
            wj.bus().read_ram_u32(smoke_addrs::JIT_CHECKSUM),
            s1_checksum
        );
        assert_eq!(wj.bus().read_ram_u32(smoke_addrs::FRAME_COUNT), s1_frames);
        assert_eq!(wj.cpu_state().cycles, s1_cycles);
        let stats_json = wj.jit_stats_json();
        assert!(stats_json.contains("\"enabled\":true"));
        assert!(!stats_json.contains("\"blocksCompiled\":0,"));
        assert!(!stats_json.contains("\"blocksExecuted\":0,"));
    }
}

#[test]
fn cheats_and_debug_inspector_work_end_to_end() {
    let mut m = FmTownsMachine::new();

    // 1. FmTownsCheatDecoder Region 0 Main RAM cheats
    let mut cheats = CheatEngine::new();
    cheats
        .parse_and_add(SystemId::FmTowns, "Set Byte", "020080:7F")
        .unwrap();
    cheats
        .parse_and_add(SystemId::FmTowns, "Set Word", "RAM:020084:16:BEEF")
        .unwrap();
    cheats
        .parse_and_add(SystemId::FmTowns, "Compare Guarded", "020088:99=AA")
        .unwrap();

    m.bus_mut().write_ram_byte(0x02_0088, 0x55);
    m.sync_cheats(cheats.table());
    assert_eq!(m.bus().read_ram_byte(0x02_0080), 0x7F);
    assert_eq!(m.bus().read_ram_u16(0x02_0084), 0xBEEF);
    assert_eq!(m.bus().read_ram_byte(0x02_0088), 0x55); // Compare guard prevented overwrite

    m.bus_mut().write_ram_byte(0x02_0088, 0xAA);
    m.sync_cheats(cheats.table());
    assert_eq!(m.bus().read_ram_byte(0x02_0088), 0x99); // Compare guard matched!

    // 2. DebugInspector: registers, disassembly, 8 memory regions, video snapshot, breakpoints
    assert_eq!(m.cpu_count(), 1);
    let regs = m.read_registers(0);
    assert!(regs.iter().any(|r| r.name == "EAX"));
    assert!(regs.iter().any(|r| r.name == "CR0"));
    assert!(regs.iter().any(|r| r.name == "FPU_CW"));
    assert!(regs.iter().any(|r| r.name == "CRTC_CR0"));
    assert!(regs.iter().any(|r| r.name == "RF5C68_ON"));

    let eip = m.cpu_state().eip;
    let dis = m.disassemble(0, eip, 6);
    assert_eq!(dis.len(), 6);
    assert!(!dis[0].text.is_empty());

    assert_eq!(m.memory_regions().len(), 8);
    assert_eq!(m.memory_regions()[0].name, "MAIN_RAM");
    let mut buf = [0u8; 4];
    assert_eq!(m.read_memory(0, 0x02_0084, &mut buf), 4);
    assert_eq!(u16::from_le_bytes([buf[0], buf[1]]), 0xBEEF);

    let bp_id = m.set_breakpoint(0, eip, BreakpointKind::Execute);
    assert_eq!(m.list_breakpoints().len(), 1);
    m.clear_breakpoint(bp_id);
    assert!(m.list_breakpoints().is_empty());

    let vsnap = m.inspect_video_state();
    assert_eq!(vsnap.layers.len(), 3);
    assert_eq!(vsnap.palettes_rgba.len(), 256);

    // 3. Verify 6-button Towns Pad encoding covers all bits in 0x0080_0FFF (`FMT-15`)
    let p_norm = wasmulator_fmtowns::FmTownsGameport::encode_pad_byte(
        button_bits::LEFT | button_bits::A | button_bits::SELECT,
        false,
    );
    assert_eq!(p_norm & 0x03, 0); // SELECT -> UP+DOWN active-low (`!0x03`)
    assert_eq!(p_norm & 0x04, 0); // LEFT low
    assert_eq!(p_norm & 0x10, 0); // A low
    let p_run = wasmulator_fmtowns::FmTownsGameport::encode_pad_byte(button_bits::START, false);
    assert_eq!(p_run & 0x0C, 0); // START/RUN -> LEFT+RIGHT active-low (`!0x0C`)
    let p_ext = wasmulator_fmtowns::FmTownsGameport::encode_pad_byte(
        button_bits::Z | button_bits::Y | button_bits::X | button_bits::R,
        true,
    );
    assert_eq!(p_ext & 0x0F, 0); // Z/Y/X/C all active-low in COM=1 phase!

    m.reset(ResetKind::Soft);
}

#[cfg(feature = "wasm")]
#[test]
fn wasm_abi_locked_methods_match_web_contract() {
    use wasmulator_fmtowns::WasmulatorFmTowns;

    let mut w = WasmulatorFmTowns::new();
    assert!(w.descriptor_json().contains("\"FM Towns"));

    // Defaults: use_wasm_jit = false
    let jit0 = w.fmtowns_jit_stats_json();
    assert!(jit0.contains("\"enabled\":false"));
    assert!(jit0.contains("\"blocksCompiled\":"));
    assert!(jit0.contains("\"blocksExecuted\":"));
    assert!(jit0.contains("\"smcInvalidations\":"));
    assert!(jit0.contains("\"bailouts\":"));

    // Config & video options
    w.set_fmtowns_config("fmtowns20", 16, "31khz", false);
    assert_eq!(
        w.bridge().machine().config().profile,
        FmTownsProfile::FmTowns20
    );
    assert_eq!(w.bridge().machine().config().ram_mb, 10); // Clamped to fmtowns20 max 10 MiB!
    assert_eq!(
        w.bridge().machine().config().scanline_mode,
        FmTownsScanlineMode::Khz31
    );

    w.set_fmtowns_profile("fmtowns16", 12);
    assert_eq!(w.bridge().machine().config().ram_mb, 6); // Clamped to fmtowns16 max 6 MiB!
    w.set_fmtowns_video_options("15khz");
    assert_eq!(
        w.bridge().machine().config().scanline_mode,
        FmTownsScanlineMode::Khz15
    );

    // CoW stats JSON schema
    let cow0 = w.fmtowns_cow_stats_json();
    assert!(cow0.contains("\"mounted\":false"));
    assert!(cow0.contains("\"dirtyBlocks\":0"));
    assert!(cow0.contains("\"totalOverlayBytes\":0"));
    assert!(cow0.contains("\"baseSizeBytes\":0"));

    // Mount HDD, write via SCSI, verify dirty + export_cow_overlay
    let hdi = build_synthetic_scsi_hdi();
    w.mount_media(media_slots::HDD0, &hdi, false).unwrap();
    assert!(!w.fmtowns_media_slot_dirty(media_slots::HDD0));
    w.bridge_mut()
        .machine_mut()
        .bus_mut()
        .storage
        .scsi
        .write_sectors(1, &[0x42u8; 512])
        .unwrap();
    assert!(w.fmtowns_media_slot_dirty(media_slots::HDD0));
    let ov = w.export_cow_overlay(media_slots::HDD0);
    assert_eq!(&ov[0..4], b"WCOV");
    assert_eq!(w.export_media(media_slots::HDD0), ov);

    // Stage multi-track .cue & swap disc
    let (cue, name, bin) = build_synthetic_cue_and_bin();
    w.mount_cue_track(&name, &bin);
    w.load_cue_manifest(&cue).unwrap();
    let iso = build_synthetic_cdrom_iso();
    w.swap_disc(&iso, false).unwrap();

    // Run 4 frames through Hybrid WASM bridge
    for _ in 0..4 {
        let audio_frames = w.run_frame(0.5, true).unwrap();
        assert!(audio_frames > 0);
    }
    assert_eq!(w.frame_number(), 4);
}
