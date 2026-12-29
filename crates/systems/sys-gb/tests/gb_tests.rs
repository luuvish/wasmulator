// SPDX-License-Identifier: MIT
//! Comprehensive unit, platform-contract, and real open-source test ROM verification suite
//! for `wasmulator-gb` (Blargg, `dmg-acid2`, `cgb-acid2`, Mooneye, SameSuite).

use std::path::{Path, PathBuf};

use wasmulator_core_api::{
    BreakpointKind, DebugInspector, FrameContext, InputFrame, Machine, MemoryBlockStorage,
    NullAudioSink, OwnedFramebuffer, PixelFormat, ResetKind, SaveStateWriter, SystemId,
    VecAudioSink, VideoSink, VideoSurface,
};
use wasmulator_gb::{
    firmware_ids, media_slots, GbConfig, GbDmgPalettePreset, GbEffectiveMode, GbHardwareProfile,
    GbMachine, Mbc3Rtc, WasmulatorGb, GBC_BOOT_ROM_BYTES, GB_BOOT_ROM_BYTES, GB_DISPLAY_HEIGHT,
    GB_DISPLAY_WIDTH, GB_SCHEMA_VERSION, MBC3_RTC_BYTES,
};
use wasmulator_runtime_common::{
    decode_wmlt, encode_wmlt, xxhash64, CheatEngine, RewindBuffer, RewindConfig, SchemaPolicy,
    WmltOptions,
};

// ============================================================================
// Minimal Reusable Test Video Sink & Pure-Rust PNG Decoder (zero extra crates)
// ============================================================================

struct RgbaVideoSink {
    pixels: Vec<u8>,
    width: u16,
    height: u16,
    presented: bool,
}

impl RgbaVideoSink {
    fn new() -> Self {
        Self {
            pixels: vec![0u8; GB_DISPLAY_WIDTH * GB_DISPLAY_HEIGHT * 4],
            width: GB_DISPLAY_WIDTH as u16,
            height: GB_DISPLAY_HEIGHT as u16,
            presented: false,
        }
    }
}

impl VideoSink for RgbaVideoSink {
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
        let stride = usize::from(width) * 4;
        let needed = stride * usize::from(height);
        if self.pixels.len() < needed {
            self.pixels.resize(needed, 0);
        }
        self.width = width;
        self.height = height;
        Some(VideoSurface {
            display_id,
            width,
            height,
            stride_bytes: stride as u32,
            format,
            pixels: &mut self.pixels[..needed],
            interlaced_field: wasmulator_core_api::InterlaceField::Progressive,
        })
    }

    fn present(
        &mut self,
        display_id: u8,
        width: u16,
        height: u16,
        _format: PixelFormat,
        _field: wasmulator_core_api::InterlaceField,
    ) {
        if display_id == 0 {
            self.width = width;
            self.height = height;
            self.presented = true;
        }
    }
}

fn null_fb() -> OwnedFramebuffer {
    OwnedFramebuffer::new_single(GB_DISPLAY_WIDTH as u16, GB_DISPLAY_HEIGHT as u16)
}

/// Decodes a standard PNG (color types 0/2/3/6, bit depths 1/2/4/8) into tightly packed RGBA8888.
fn decode_png_rgba(path: &Path) -> (u32, u32, Vec<u8>) {
    let data = std::fs::read(path).expect("read PNG");
    assert_eq!(&data[..8], b"\x89PNG\r\n\x1a\n", "invalid PNG signature");
    let mut pos = 8usize;
    let mut width = 0u32;
    let mut height = 0u32;
    let mut bit_depth = 0u8;
    let mut color_type = 0u8;
    let mut palette: Vec<[u8; 3]> = Vec::new();
    let mut idat = Vec::new();

    while pos + 8 <= data.len() {
        let len = u32::from_be_bytes(data[pos..pos + 4].try_into().unwrap()) as usize;
        let kind = &data[pos + 4..pos + 8];
        let chunk = &data[pos + 8..pos + 8 + len];
        pos += 12 + len;
        match kind {
            b"IHDR" => {
                width = u32::from_be_bytes(chunk[0..4].try_into().unwrap());
                height = u32::from_be_bytes(chunk[4..8].try_into().unwrap());
                bit_depth = chunk[8];
                color_type = chunk[9];
            }
            b"PLTE" => {
                for rgb in chunk.chunks_exact(3) {
                    palette.push([rgb[0], rgb[1], rgb[2]]);
                }
            }
            b"IDAT" => idat.extend_from_slice(chunk),
            b"IEND" => break,
            _ => {}
        }
    }

    let raw = miniz_oxide::inflate::decompress_to_vec_zlib(&idat).expect("inflate PNG IDAT");
    let channels: usize = match color_type {
        0 | 3 => 1,
        2 => 3,
        6 => 4,
        other => panic!("unsupported PNG color type {other}"),
    };
    let bits_per_pixel = usize::from(bit_depth) * channels;
    let filter_bpp = bits_per_pixel.div_ceil(8).max(1);
    let stride = (width as usize * bits_per_pixel).div_ceil(8);

    let mut prev = vec![0u8; stride];
    let mut unpacked = Vec::with_capacity((width * height * 4) as usize);
    let mut idx = 0usize;

    for _ in 0..height {
        let flt = raw[idx];
        idx += 1;
        let mut row = raw[idx..idx + stride].to_vec();
        idx += stride;
        match flt {
            0 => {}
            1 => {
                for i in filter_bpp..stride {
                    row[i] = row[i].wrapping_add(row[i - filter_bpp]);
                }
            }
            2 => {
                for i in 0..stride {
                    row[i] = row[i].wrapping_add(prev[i]);
                }
            }
            3 => {
                for i in 0..stride {
                    let a = if i >= filter_bpp {
                        u16::from(row[i - filter_bpp])
                    } else {
                        0
                    };
                    let b = u16::from(prev[i]);
                    row[i] = row[i].wrapping_add(((a + b) >> 1) as u8);
                }
            }
            4 => {
                for i in 0..stride {
                    let a = if i >= filter_bpp {
                        i32::from(row[i - filter_bpp])
                    } else {
                        0
                    };
                    let b = i32::from(prev[i]);
                    let c = if i >= filter_bpp {
                        i32::from(prev[i - filter_bpp])
                    } else {
                        0
                    };
                    let p = a + b - c;
                    let pa = (p - a).abs();
                    let pb = (p - b).abs();
                    let pc = (p - c).abs();
                    let pr = if pa <= pb && pa <= pc {
                        a
                    } else if pb <= pc {
                        b
                    } else {
                        c
                    };
                    row[i] = row[i].wrapping_add(pr as u8);
                }
            }
            other => panic!("unsupported PNG filter {other}"),
        }
        prev.copy_from_slice(&row);

        for x in 0..width as usize {
            match (color_type, bit_depth) {
                (0, 2) => {
                    let byte = row[x >> 2];
                    let shift = 6 - ((x & 3) * 2);
                    let v = (byte >> shift) & 0x03;
                    let gray = v * 0x55;
                    unpacked.extend_from_slice(&[gray, gray, gray, 0xFF]);
                }
                (0, 8) => {
                    let g = row[x];
                    unpacked.extend_from_slice(&[g, g, g, 0xFF]);
                }
                (3, 4) => {
                    let byte = row[x >> 1];
                    let p_idx = if (x & 1) == 0 {
                        (byte >> 4) & 0x0F
                    } else {
                        byte & 0x0F
                    };
                    let rgb = palette[usize::from(p_idx)];
                    unpacked.extend_from_slice(&[rgb[0], rgb[1], rgb[2], 0xFF]);
                }
                (3, 8) => {
                    let rgb = palette[usize::from(row[x])];
                    unpacked.extend_from_slice(&[rgb[0], rgb[1], rgb[2], 0xFF]);
                }
                (2, 8) => {
                    let o = x * 3;
                    unpacked.extend_from_slice(&[row[o], row[o + 1], row[o + 2], 0xFF]);
                }
                (6, 8) => {
                    let o = x * 4;
                    unpacked.extend_from_slice(&row[o..o + 4]);
                }
                other => panic!("unsupported PNG format {other:?}"),
            }
        }
    }

    (width, height, unpacked)
}

/// Locates the local GB test suites directory via `WASMULATOR_GB_SUITES_DIR` or workspace-relative
/// `local/test-suites/gb` (zero absolute user paths embedded).
fn find_gb_suites_dir() -> Option<PathBuf> {
    if let Ok(env_dir) = std::env::var("WASMULATOR_GB_SUITES_DIR") {
        let p = PathBuf::from(env_dir);
        if p.is_dir() {
            return Some(p);
        }
    }
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    for ancestor in manifest_dir.ancestors().take(5) {
        let cand = ancestor.join("local").join("test-suites").join("gb");
        if cand.is_dir() {
            return Some(cand);
        }
    }
    None
}

/// Constructs a minimal valid 32 KiB GB ROM image with header metadata and executable code at `$0100`.
fn make_synthetic_rom(
    cart_type: u8,
    rom_size_code: u8,
    ram_size_code: u8,
    cgb_flag: u8,
    code: &[u8],
) -> Vec<u8> {
    let rom_bytes = 32_768usize << rom_size_code;
    let mut rom = vec![0x00u8; rom_bytes];
    // Copy entry code starting at $0100 (overwriting header if small, or place JP $0150 at $0100).
    rom[0x0100] = 0x00; // NOP
    rom[0x0101] = 0xC3; // JP $0150
    rom[0x0102] = 0x50;
    rom[0x0103] = 0x01;
    rom[0x0143] = cgb_flag;
    rom[0x0147] = cart_type;
    rom[0x0148] = rom_size_code;
    rom[0x0149] = ram_size_code;
    // Compute valid header checksum ($0134..=$014C).
    let mut chk = 0u8;
    for &b in &rom[0x0134..=0x014C] {
        chk = chk.wrapping_sub(b).wrapping_sub(1);
    }
    rom[0x014D] = chk;
    let end = (0x0150 + code.len()).min(rom.len());
    rom[0x0150..end].copy_from_slice(&code[..end - 0x0150]);
    rom
}

// ============================================================================
// 1. Platform & Hardware Core Unit / Integration Tests (Always Run)
// ============================================================================

#[test]
fn savestate_split_run_is_bit_exact_and_fast() {
    // Program that exercises CPU, WRAM, Timer, PPU scroll, and APU pulse output deterministically.
    #[rustfmt::skip]
    let code: &[u8] = &[
        0x3E, 0x80, 0xE0, 0x26, // LD A, $80; LDH ($FF26 NR52), A (APU on)
        0x3E, 0x77, 0xE0, 0x24, // NR50 = $77
        0x3E, 0xFF, 0xE0, 0x25, // NR51 = $FF
        0x3E, 0x80, 0xE0, 0x11, // NR11 = 50% duty
        0x3E, 0xF1, 0xE0, 0x12, // NR12 = vol 15, decay
        0x3E, 0x00, 0xE0, 0x13, // NR13 = 0
        0x3E, 0x86, 0xE0, 0x14, // NR14 = trigger CH1
        0x21, 0x00, 0xC0,       // LD HL, $C000
        // loop ($016B):
        0x34,                   // INC (HL)
        0x7E,                   // LD A, (HL)
        0xE0, 0x43,             // LDH (SCX), A
        0xE0, 0x42,             // LDH (SCY), A
        0x18, 0xF9,             // JR loop
    ];
    let rom = make_synthetic_rom(0x00, 0x00, 0x00, 0x00, code);

    let mut continuous = GbMachine::new();
    continuous.load_rom_bytes(&rom).unwrap();
    let mut split = GbMachine::new();
    split.load_rom_bytes(&rom).unwrap();

    let input = InputFrame::neutral();
    let mut fb_cont = RgbaVideoSink::new();
    let mut aud_cont = VecAudioSink::with_capacity_frames(4096);
    let mut fb_split = RgbaVideoSink::new();
    let mut aud_split = VecAudioSink::with_capacity_frames(4096);

    for _ in 0..20 {
        aud_cont.clear();
        let mut ctx = FrameContext::new(&input, &mut fb_cont, &mut aud_cont);
        continuous.run_frame(&mut ctx).unwrap();
    }

    for _ in 0..10 {
        aud_split.clear();
        let mut ctx = FrameContext::new(&input, &mut fb_split, &mut aud_split);
        split.run_frame(&mut ctx).unwrap();
    }

    let t0 = std::time::Instant::now();
    let mut writer = SaveStateWriter::new(SystemId::Gb, GB_SCHEMA_VERSION);
    split.save_state(&mut writer).unwrap();
    let wmlt = encode_wmlt(
        &writer,
        WmltOptions {
            compress: true,
            media_fingerprint: split.media_fingerprint(),
        },
    )
    .unwrap();
    let save_ms = t0.elapsed().as_secs_f64() * 1000.0;
    assert!(
        save_ms < 50.0,
        "savestate unexpectedly slow: {save_ms:.2} ms"
    );

    let mut resumed = GbMachine::new();
    resumed.load_rom_bytes(&rom).unwrap();
    let (_hdr, mut reader) = decode_wmlt(
        &wmlt,
        Some(SystemId::Gb),
        Some((GB_SCHEMA_VERSION, SchemaPolicy::StrictExact)),
        Some(resumed.media_fingerprint()),
    )
    .unwrap();
    resumed.load_state(&mut reader).unwrap();

    for _ in 0..10 {
        aud_split.clear();
        let mut ctx = FrameContext::new(&input, &mut fb_split, &mut aud_split);
        resumed.run_frame(&mut ctx).unwrap();
    }

    // Bit-exact video, audio, and final SaveState bytes!
    assert_eq!(fb_cont.pixels, fb_split.pixels, "video pixels diverged");
    assert_eq!(
        aud_cont.samples().len(),
        aud_split.samples().len(),
        "audio length diverged"
    );
    for (i, (a, b)) in aud_cont
        .samples()
        .iter()
        .zip(aud_split.samples().iter())
        .enumerate()
    {
        assert_eq!(a.to_bits(), b.to_bits(), "audio sample {i} diverged");
    }

    let mut w_a = SaveStateWriter::new(SystemId::Gb, GB_SCHEMA_VERSION);
    continuous.save_state(&mut w_a).unwrap();
    let mut w_b = SaveStateWriter::new(SystemId::Gb, GB_SCHEMA_VERSION);
    resumed.save_state(&mut w_b).unwrap();
    assert_eq!(
        w_a.into_payload(),
        w_b.into_payload(),
        "final state diverged"
    );
}

#[test]
fn rewind_round_trip_with_dirty_pages_is_bit_exact() {
    #[rustfmt::skip]
    let code: &[u8] = &[
        0x21, 0x00, 0xC0, // LD HL, $C000
        0x34,             // INC (HL)
        0x18, 0xFD,       // JR -3
    ];
    let rom = make_synthetic_rom(0x00, 0x00, 0x00, 0x00, code);
    let mut machine = GbMachine::new();
    machine.load_rom_bytes(&rom).unwrap();

    let mut rewind = RewindBuffer::new(RewindConfig {
        max_bytes: 8 * 1024 * 1024,
        stride: 1,
        enabled: true,
        schema_version: GB_SCHEMA_VERSION,
    });
    let input = InputFrame::neutral();
    let mut fb = RgbaVideoSink::new();
    let mut aud = NullAudioSink::new();

    for f in 1..=15u64 {
        let mut ctx = FrameContext::new(&input, &mut fb, &mut aud);
        machine.run_frame(&mut ctx).unwrap();
        rewind.record_machine_frame(&mut machine, f, input).unwrap();
    }

    let hash_at_15 = xxhash64(&fb.pixels, 0);
    let mut w15 = SaveStateWriter::new(SystemId::Gb, GB_SCHEMA_VERSION);
    machine.save_state(&mut w15).unwrap();
    let state_at_15 = w15.into_payload();

    // Rewind 5 frames back to frame 10 and replay 5 frames forward -> bit-exact match!
    let mut landed = 15u64;
    for _ in 0..5 {
        landed = rewind.rewind_one_frame(&mut machine, &mut fb).unwrap();
    }
    assert_eq!(landed, 10);
    for _ in 0..5 {
        let mut ctx = FrameContext::new(&input, &mut fb, &mut aud);
        machine.run_frame(&mut ctx).unwrap();
    }
    assert_eq!(xxhash64(&fb.pixels, 0), hash_at_15);
    let mut w_replay = SaveStateWriter::new(SystemId::Gb, GB_SCHEMA_VERSION);
    machine.save_state(&mut w_replay).unwrap();
    assert_eq!(w_replay.into_payload(), state_at_15);
}

#[test]
fn mbc3_rtc_persistence_48_bytes_and_mbc5_rumble_work() {
    // 1. MBC3 + TIMER + RAM + BATTERY ($10), 32 KiB RAM ($03)
    #[rustfmt::skip]
    let mbc3_code: &[u8] = &[
        0x3E, 0x0A, 0xEA, 0x00, 0x00, // Enable RAM/RTC
        0x3E, 0x00, 0xEA, 0x00, 0x40, // Select SRAM bank 0
        0x3E, 0x5A, 0xEA, 0x00, 0xA0, // Write $5A to SRAM[$0000]
        0x3E, 0x08, 0xEA, 0x00, 0x40, // Select RTC Seconds ($08)
        0x3E, 0x25, 0xEA, 0x00, 0xA0, // Set RTC Seconds = 37 (0x25)
        0x3E, 0x00, 0xEA, 0x00, 0x60, // Latch step 0
        0x3E, 0x01, 0xEA, 0x00, 0x60, // Latch step 1
        0x18, 0xFE,                   // JR self
    ];
    let rom = make_synthetic_rom(0x10, 0x00, 0x03, 0x00, mbc3_code);
    let mut m = GbMachine::new();
    m.load_rom_bytes(&rom).unwrap();

    let input = InputFrame::neutral();
    let mut fb = null_fb();
    let mut aud = NullAudioSink::new();
    for _ in 0..65 {
        let mut ctx = FrameContext::new(&input, &mut fb, &mut aud).with_present_video(false);
        m.run_frame(&mut ctx).unwrap();
    }

    let exported = m.export_media_bytes(media_slots::SAVE_RAM);
    assert_eq!(exported.len(), 32_768 + MBC3_RTC_BYTES);
    assert_eq!(exported[0], 0x5A);
    let rtc = Mbc3Rtc::from_bytes_48(&exported[32_768..]).unwrap();
    // Ran > 1 second (~65 frames = ~1.088s) after setting seconds = 37 -> live seconds == 38!
    assert_eq!(rtc.seconds, 38);
    assert_eq!(rtc.latched_seconds, 37);

    // Mount exported save blob into a fresh machine via Slot 1 and confirm restoration.
    let mut m2 = GbMachine::new();
    m2.load_rom_bytes(&rom).unwrap();
    m2.mount_media(
        media_slots::SAVE_RAM,
        Box::new(MemoryBlockStorage::new_writable(exported.clone())),
    )
    .unwrap();
    let exported2 = m2.export_media_bytes(media_slots::SAVE_RAM);
    assert_eq!(exported2, exported);

    // 2. MBC5 + RUMBLE + RAM + BATTERY ($1E)
    #[rustfmt::skip]
    let rumble_code: &[u8] = &[
        0x3E, 0x08, 0xEA, 0x00, 0x40, // Write $08 to $4000 -> Rumble motor ON!
        0x18, 0xFE,
    ];
    let rumble_rom = make_synthetic_rom(0x1E, 0x00, 0x02, 0x00, rumble_code);
    let mut rm = GbMachine::new();
    rm.load_rom_bytes(&rumble_rom).unwrap();
    let mut ctx = FrameContext::new(&input, &mut fb, &mut aud).with_present_video(false);
    let stats = rm.run_frame(&mut ctx).unwrap();
    assert!(
        stats.rumble[0][0] >= 200 && stats.rumble[0][1] >= 200,
        "expected MBC5 rumble intensity, got {:?}",
        stats.rumble[0]
    );
}

#[test]
fn byo_boot_rom_handoff_and_clear_firmware() {
    // Cartridge code at $0150 writes $42 to $C000 and spins.
    let cart_code: &[u8] = &[0x3E, 0x42, 0xEA, 0x00, 0xC0, 0x18, 0xFE];
    let rom = make_synthetic_rom(0x00, 0x00, 0x00, 0x00, cart_code);

    // Clean-room synthetic 256-byte DMG boot ROM:
    // Writes $99 to $C001, then writes $01 to $FF50 at $00FE so next PC is $0100 in cartridge ROM!
    let mut boot = vec![0x00u8; GB_BOOT_ROM_BYTES];
    boot[0x00] = 0x3E; // LD A, $99
    boot[0x01] = 0x99;
    boot[0x02] = 0xEA; // LD ($C001), A
    boot[0x03] = 0x01;
    boot[0x04] = 0xC0;
    boot[0x05] = 0x3E; // LD A, $01
    boot[0x06] = 0x01;
    boot[0x07] = 0xC3; // JP $00FE
    boot[0x08] = 0xFE;
    boot[0x09] = 0x00;
    boot[0xFE] = 0xE0; // LDH ($FF50), A  (unmaps boot ROM, PC wraps/advances to $0100!)
    boot[0xFF] = 0x50;

    let mut m = GbMachine::new();
    // Wrong size rejected cleanly.
    assert!(m
        .mount_firmware(firmware_ids::GB_BOOT, vec![0u8; 100])
        .is_err());
    assert!(m
        .mount_firmware(firmware_ids::GBC_BOOT, vec![0u8; 256])
        .is_err());

    m.mount_firmware(firmware_ids::GB_BOOT, boot).unwrap();
    m.load_rom_bytes(&rom).unwrap();
    assert_eq!(m.cpu().pc, 0x0000);
    assert!(m.bus().boot_rom_enabled);

    let input = InputFrame::neutral();
    let mut fb = null_fb();
    let mut aud = NullAudioSink::new();
    let mut ctx = FrameContext::new(&input, &mut fb, &mut aud).with_present_video(false);
    m.run_frame(&mut ctx).unwrap();

    assert!(
        !m.bus().boot_rom_enabled,
        "boot ROM must unmap on $FF50 write"
    );
    assert_eq!(m.bus().wram[1], 0x99, "boot ROM code must have executed");
    assert_eq!(
        m.bus().wram[0],
        0x42,
        "cartridge handoff at $0100 must have executed"
    );

    // Clearing firmware reverts cleanly to Instant Fast-Boot at $0100.
    m.clear_firmware(firmware_ids::GB_BOOT).unwrap();
    m.reset(ResetKind::Hard);
    assert_eq!(m.cpu().pc, 0x0100);
    assert!(!m.bus().boot_rom_enabled);

    // Also validate 2304-byte CGB boot ROM slot acceptance & clear.
    let cgb_boot = vec![0x00u8; GBC_BOOT_ROM_BYTES];
    m.mount_firmware(firmware_ids::GBC_BOOT, cgb_boot).unwrap();
    m.clear_firmware(firmware_ids::GBC_BOOT).unwrap();
}

#[test]
fn game_genie_and_gameshark_cheats_execute_end_to_end() {
    // CGB ROM: loads constant from $0155 into $C000, then loops.
    #[rustfmt::skip]
    let code: &[u8] = &[
        0xFA, 0x5A, 0x01, // LD A, ($015A) -> reads $11 (or Game Genie patched $77!)
        0xEA, 0x00, 0xC0, // LD ($C000), A
        0x18, 0xF8,       // JR -8
        0x00, 0x00,
        0x11,             // $015A: original ROM constant = $11
    ];
    let rom = make_synthetic_rom(0x13, 0x00, 0x03, 0x80, code); // MBC3 + 32 KiB SRAM + CGB

    let mut m = GbMachine::new();
    m.load_rom_bytes(&rom).unwrap();
    assert_eq!(m.effective_mode(), GbEffectiveMode::Cgb);

    let mut cheats = CheatEngine::new();
    // 1. Game Genie 6-char patching $015A -> $77:
    //    n[0..2] = 77, addr = $015A -> raw = $015A ^ $F000 = $F15A -> n2=1,n3=5,n4=A,n5=F => "771-5AF"
    cheats
        .parse_and_add(SystemId::Gb, "GG ROM Patch", "771-5AF")
        .unwrap();
    // 2. GameShark standard WRAM write: $C010 = $63 ("016310C0")
    cheats
        .parse_and_add(SystemId::Gb, "GS WRAM", "016310C0")
        .unwrap();
    // 3. GameShark CGB WRAM Bank 2 write: bank 2 $D120 = $AB ("92AB20D1")
    cheats
        .parse_and_add(SystemId::Gb, "GS CGB WRAM2", "92AB20D1")
        .unwrap();
    // 4. GameShark SRAM Bank 1 write: bank 1 $A005 = $99 ("819905A0")
    cheats
        .parse_and_add(SystemId::Gb, "GS SRAM1", "819905A0")
        .unwrap();

    m.sync_cheats(cheats.table());
    let input = InputFrame::neutral();
    let mut fb = null_fb();
    let mut aud = NullAudioSink::new();
    let mut ctx = FrameContext::new(&input, &mut fb, &mut aud).with_present_video(false);
    m.run_frame(&mut ctx).unwrap();

    assert_eq!(
        m.bus().wram[0x0000],
        0x77,
        "Game Genie CoW ROM patch applied"
    );
    assert_eq!(m.bus().wram[0x0010], 0x63, "GameShark WRAM0 write applied");
    assert_eq!(
        m.bus().wram[2 * 4096 + 0x0120],
        0xAB,
        "GameShark CGB WRAM bank 2 applied"
    );
    assert_eq!(
        m.bus().cart.as_ref().unwrap().ram[8192 + 5],
        0x99,
        "GameShark SRAM bank 1 applied"
    );
    // Underlying ROM remains pristine (CoW page isolation).
    assert_eq!(m.bus().cart.as_ref().unwrap().rom[0x015A], 0x11);
}

#[test]
fn wasm_bridge_and_debug_inspector_contracts() {
    let mut w = WasmulatorGb::new();
    let desc = w.descriptor_json();
    assert!(desc.contains("\"GB / GBC\""));
    assert!(desc.contains("\"gb-boot\""));
    assert!(desc.contains("\"gbc-boot\""));
    assert_eq!(
        w.video_buffer_len(0),
        (GB_DISPLAY_WIDTH * GB_DISPLAY_HEIGHT * 4) as u32
    );

    w.set_gb_profile("cgb");
    assert_eq!(
        w.bridge().machine().config().profile,
        GbHardwareProfile::Cgb
    );
    w.set_gb_dmg_palette(&[255, 255, 255, 170, 170, 170, 85, 85, 85, 0, 0, 0]);
    assert_eq!(
        w.bridge().machine().config().dmg_palette[1],
        [170, 170, 170]
    );
    w.set_gb_color_correction(false);
    assert!(!w.bridge().machine().config().color_correction);
    w.clear_firmware("gb-boot").unwrap();

    let rom = make_synthetic_rom(0x03, 0x00, 0x02, 0x00, &[0x00, 0x18, 0xFD]);
    w.mount_media(0, &rom, false).unwrap();
    let exported = w.export_media(media_slots::SAVE_RAM);
    assert_eq!(exported.len(), 8192);

    // Exercise DebugInspector via GbMachine directly.
    let m = w.bridge_mut().machine_mut();
    let bp = m.set_breakpoint(0, 0x0150, BreakpointKind::Execute);
    assert_eq!(m.list_breakpoints().len(), 1);
    let regs = m.read_registers(0);
    assert!(regs.iter().any(|r| r.name == "PC"));
    let dis = m.disassemble(0, 0x0100, 2);
    assert_eq!(dis.len(), 2);
    let snap = m.inspect_video_state();
    assert_eq!(snap.oam_summary.len(), 40);
    m.clear_breakpoint(bp);
    assert!(m.list_breakpoints().is_empty());
}

#[test]
fn wasm_set_gb_profile_clears_rewind_on_mode_change() {
    let mut w = WasmulatorGb::new();
    let dmg_rom = make_synthetic_rom(0x00, 0x00, 0x00, 0x00, &[0x00, 0x18, 0xFD]);
    w.mount_media(0, &dmg_rom, false).unwrap();
    assert_eq!(w.bridge().machine().effective_mode(), GbEffectiveMode::Dmg);

    // Run 5 frames in DMG mode so native rewind history is populated.
    for _ in 0..5 {
        w.run_frame(0.5, false).unwrap();
    }
    assert_eq!(w.frame_number(), 5);
    let rewind_bytes_before = w.rewind_memory_bytes();
    assert!(rewind_bytes_before > 0);

    // Auto -> DMG on a monochrome ROM keeps effective_mode == Dmg (no hard reset, rewind preserved).
    w.set_gb_profile("dmg");
    assert_eq!(w.bridge().machine().effective_mode(), GbEffectiveMode::Dmg);
    assert_eq!(w.frame_number(), 5);
    assert_eq!(w.rewind_memory_bytes(), rewind_bytes_before);

    // DMG -> CGB switches effective_mode to CgbDmgCompat (hard reset MUST clear native rewind).
    w.set_gb_profile("cgb");
    assert_eq!(
        w.bridge().machine().effective_mode(),
        GbEffectiveMode::CgbDmgCompat
    );
    assert_eq!(w.frame_number(), 0);
    assert_eq!(w.rewind_memory_bytes(), 0);
    assert!(w.rewind_frames(1).is_err());

    // Run 3 CGB-compat frames and verify rewinding cannot cross back into stale DMG snapshots.
    for _ in 0..3 {
        w.run_frame(0.5, false).unwrap();
    }
    assert_eq!(w.frame_number(), 3);
    assert_eq!(w.rewind_frames(2).unwrap(), 1);
    assert_eq!(
        w.bridge().machine().effective_mode(),
        GbEffectiveMode::CgbDmgCompat
    );
    assert!(w.rewind_frames(5).is_err());
}

#[test]
fn mbc30_huc1_mmm01_and_sgb_hook_contracts() {
    // 1. MBC30 (64 KiB SRAM across 8 × 8 KiB banks, cart type $13, RAM size $05)
    let mut mbc30_rom = vec![0u8; 64 * 1024];
    mbc30_rom[0x0147] = 0x13;
    mbc30_rom[0x0148] = 0x01; // 64 KiB ROM
    mbc30_rom[0x0149] = 0x05; // 64 KiB RAM (MBC30!)
    let mut cart30 = wasmulator_gb::Cartridge::from_bytes(&mbc30_rom).unwrap();
    assert_eq!(cart30.ram.len(), 65_536);
    cart30.write_rom_control(0x0000, 0x0A); // Enable RAM
    cart30.write_rom_control(0x4000, 0x05); // Select RAM bank 5 (requires 3-bit MBC30 banking!)
    cart30.write_ram(0xA000, 0xD5);
    cart30.write_rom_control(0x4000, 0x01); // Bank 1 must remain independent from bank 5
    cart30.write_ram(0xA000, 0x11);
    cart30.write_rom_control(0x4000, 0x05);
    assert_eq!(cart30.read_ram(0xA000), 0xD5);
    cart30.write_rom_control(0x4000, 0x01);
    assert_eq!(cart30.read_ram(0xA000), 0x11);

    // 2. HuC1 ($FF: RAM/IR mode switch + ROM/RAM banking)
    let mut huc1_rom = vec![0u8; 64 * 1024];
    huc1_rom[0x0147] = 0xFF;
    huc1_rom[0x0148] = 0x01; // 4 ROM banks
    huc1_rom[0x0149] = 0x03; // 32 KiB RAM (4 banks)
    huc1_rom[2 * 16_384] = 0xAA;
    huc1_rom[3 * 16_384] = 0xBB;
    let mut huc1 = wasmulator_gb::Cartridge::from_bytes(&huc1_rom).unwrap();
    assert_eq!(huc1.header.mbc_kind, wasmulator_gb::MbcKind::HuC1);
    huc1.write_rom_control(0x2000, 0x02);
    assert_eq!(huc1.read_rom(0x4000), 0xAA);
    huc1.write_rom_control(0x2000, 0x03);
    assert_eq!(huc1.read_rom(0x4000), 0xBB);
    // RAM mode (0x00) vs IR mode (0x0E)
    huc1.write_rom_control(0x0000, 0x00);
    huc1.write_rom_control(0x4000, 0x02);
    huc1.write_ram(0xA000, 0x5C);
    assert_eq!(huc1.read_ram(0xA000), 0x5C);
    huc1.write_rom_control(0x0000, 0x0E); // IR mode
    assert_eq!(huc1.read_ram(0xA000), 0xC0);

    // 3. MMM01 ($0D: unmapped boots from final 32 KiB, locks in mapped ROM base)
    let mut mmm_rom = vec![0u8; 128 * 1024]; // 8 banks (0..=7)
                                             // Put header in final 32 KiB (banks 6..7) as real MMM01 multicarts do.
    let menu_base = 6 * 16_384;
    mmm_rom[menu_base + 0x0147] = 0x0D;
    mmm_rom[menu_base + 0x0148] = 0x02;
    mmm_rom[menu_base + 0x0149] = 0x03;
    mmm_rom[menu_base + 0x014D] = mmm_rom[menu_base + 0x0134..=menu_base + 0x014C]
        .iter()
        .fold(0u8, |acc, &b| acc.wrapping_sub(b).wrapping_sub(1));
    mmm_rom[menu_base] = 0x99;
    mmm_rom[2 * 16_384] = 0x22;
    mmm_rom[3 * 16_384] = 0x33;
    let mut mmm = wasmulator_gb::Cartridge::from_bytes(&mmm_rom).unwrap();
    assert_eq!(mmm.header.mbc_kind, wasmulator_gb::MbcKind::Mmm01);
    // Before mapping lock-in, $0000 reads from final 32 KiB menu bank.
    assert_eq!(mmm.read_rom(0x0000), 0x99);
    // Select base bank 2 and lock mapping via $0000 bit 6.
    mmm.write_rom_control(0x2000, 0x02);
    mmm.write_rom_control(0x0000, 0x40);
    assert_eq!(mmm.read_rom(0x0000), 0x22);
    assert_eq!(mmm.read_rom(0x4000), 0x33);

    // 4. Platform v2 SGB bridge hook seam captures 128-bit JOYP command packets cleanly.
    let mut sgb = wasmulator_gb::SgbBridgeHook {
        enabled: true,
        ..Default::default()
    };
    sgb.on_joyp_write(0x30, 0x00); // Reset pulse (P14=0, P15=0)
    sgb.on_joyp_write(0x00, 0x30); // Release to idle high
                                   // Transmit 128 bits: first byte 0xA5 (LSB-first: 1,0,1,0,0,1,0,1), remaining 15 bytes 0x00
    for byte_idx in 0..16u8 {
        let byte = if byte_idx == 0 { 0xA5u8 } else { 0x00u8 };
        for bit in 0..8u8 {
            let v = if ((byte >> bit) & 1) != 0 { 0x10 } else { 0x20 }; // P15=0 => 1, P14=0 => 0
            sgb.on_joyp_write(0x30, v);
            sgb.on_joyp_write(v, 0x30);
        }
    }
    sgb.on_joyp_write(0x30, 0x20); // Stop bit (0)
    sgb.on_joyp_write(0x20, 0x30);
    let pkts = sgb.take_pending_packets();
    assert_eq!(pkts.len(), 1, "expected 1 captured 16-byte SGB packet");
    assert_eq!(pkts[0][0], 0xA5);
    assert_eq!(&pkts[0][1..], &[0u8; 15]);
}

#[test]
fn battery_growable_flush_standalone_rtc_import_and_rtc_tick_dirty() {
    use std::sync::{Arc, Mutex};
    use wasmulator_core_api::{BlockStorage, StorageError};

    /// Clean-room growable writable `BlockStorage` mirroring CLI's `GrowableFileBlockStorage`
    /// (starts at 0 bytes and expands on `write_at`).
    struct GrowableMemStorage {
        buf: Arc<Mutex<Vec<u8>>>,
        flushes: Arc<Mutex<u32>>,
    }

    impl BlockStorage for GrowableMemStorage {
        fn len(&self) -> u64 {
            self.buf.lock().unwrap().len() as u64
        }

        fn is_writable(&self) -> bool {
            true
        }

        fn read_at(&mut self, offset: u64, out: &mut [u8]) -> Result<usize, StorageError> {
            let b = self.buf.lock().unwrap();
            let off = offset as usize;
            if off >= b.len() {
                return Ok(0);
            }
            let n = out.len().min(b.len() - off);
            out[..n].copy_from_slice(&b[off..off + n]);
            Ok(n)
        }

        fn write_at(&mut self, offset: u64, data: &[u8]) -> Result<usize, StorageError> {
            let mut b = self.buf.lock().unwrap();
            let off = offset as usize;
            let end = off + data.len();
            if b.len() < end {
                b.resize(end, 0);
            }
            b[off..end].copy_from_slice(data);
            Ok(data.len())
        }

        fn flush(&mut self) -> Result<(), StorageError> {
            *self.flushes.lock().unwrap() += 1;
            Ok(())
        }
    }

    // MBC3 + Timer + RAM + Battery ($10, 32 KiB SRAM).
    // Program writes $C3 to SRAM $A000 and then spins indefinitely without touching SRAM again.
    #[rustfmt::skip]
    let code: &[u8] = &[
        0x3E, 0x0A, 0xEA, 0x00, 0x00, // RAMG = $0A (enable SRAM/RTC)
        0x3E, 0x00, 0xEA, 0x00, 0x40, // Select SRAM bank 0
        0x3E, 0xC3, 0xEA, 0x00, 0xA0, // ($A000) = $C3
        0x18, 0xFE,                   // JR self (idle spin; only RTC continues ticking)
    ];
    let rom = make_synthetic_rom(0x10, 0x00, 0x03, 0x00, code);

    // 1. Brand-new 0-byte growable storage expands to full 32 KiB + 48 B on flush!
    let shared_buf = Arc::new(Mutex::new(Vec::<u8>::new()));
    let flushes = Arc::new(Mutex::new(0u32));
    let mut m = GbMachine::new();
    m.load_rom_bytes(&rom).unwrap();
    m.mount_media(
        media_slots::SAVE_RAM,
        Box::new(GrowableMemStorage {
            buf: Arc::clone(&shared_buf),
            flushes: Arc::clone(&flushes),
        }),
    )
    .unwrap();

    let input = InputFrame::neutral();
    let mut fb = null_fb();
    let mut aud = NullAudioSink::new();
    let mut ctx = FrameContext::new(&input, &mut fb, &mut aud).with_present_video(false);
    let st0 = m.run_frame(&mut ctx).unwrap();
    assert!(
        st0.persistent_dirty,
        "SRAM write must mark persistent_dirty"
    );
    m.flush_persistent_storage().unwrap();
    assert_eq!(shared_buf.lock().unwrap().len(), 32_768 + MBC3_RTC_BYTES);
    assert_eq!(shared_buf.lock().unwrap()[0], 0xC3);
    assert_eq!(*flushes.lock().unwrap(), 1);

    // 2. Standalone 48-byte `.rtc` import onto MBC3 `0x10` updates RTC while preserving SRAM
    //    AND preserving the mounted growable `.sav` battery slot!
    let custom_rtc = Mbc3Rtc {
        seconds: 42,
        minutes: 15,
        hours: 7,
        latched_seconds: 11,
        timestamp_unix_sec: 1_700_000_000,
        ..Mbc3Rtc::default()
    };
    let rtc_blob = custom_rtc.to_bytes_48().to_vec();
    m.mount_media(
        media_slots::SAVE_RAM,
        Box::new(MemoryBlockStorage::new_read_only(rtc_blob)),
    )
    .unwrap();

    let after_import = m.export_media_bytes(media_slots::SAVE_RAM);
    assert_eq!(after_import.len(), 32_768 + MBC3_RTC_BYTES);
    assert_eq!(
        after_import[0], 0xC3,
        "standalone 48-byte .rtc import must NOT overwrite SRAM[0..48]"
    );
    let imported_rtc = Mbc3Rtc::from_bytes_48(&after_import[32_768..]).unwrap();
    assert_eq!(imported_rtc.seconds, 42);
    assert_eq!(imported_rtc.minutes, 15);
    assert_eq!(imported_rtc.hours, 7);
    assert_eq!(imported_rtc.latched_seconds, 11);
    assert_eq!(imported_rtc.timestamp_unix_sec, 1_700_000_000);

    // Flushing still writes into the original growable `.sav` slot (not clobbered by `.rtc`).
    m.flush_persistent_storage().unwrap();
    assert_eq!(*flushes.lock().unwrap(), 2);
    assert_eq!(shared_buf.lock().unwrap()[0], 0xC3);
    let flushed_rtc = Mbc3Rtc::from_bytes_48(&shared_buf.lock().unwrap()[32_768..]).unwrap();
    assert_eq!(flushed_rtc.seconds, 42);

    // 3. Pure RTC ticking (with zero SRAM writes) marks `persistent_dirty` once >= 1 second elapses!
    let mut saw_rtc_dirty = false;
    for _ in 0..65 {
        let mut ctx = FrameContext::new(&input, &mut fb, &mut aud).with_present_video(false);
        let st = m.run_frame(&mut ctx).unwrap();
        if st.persistent_dirty {
            saw_rtc_dirty = true;
            break;
        }
    }
    assert!(
        saw_rtc_dirty,
        "MBC3 RTC advancing >= 1 second must mark FrameStats::persistent_dirty"
    );
    m.flush_persistent_storage().unwrap();
    assert_eq!(*flushes.lock().unwrap(), 3);
    let ticked_rtc = Mbc3Rtc::from_bytes_48(&shared_buf.lock().unwrap()[32_768..]).unwrap();
    assert_eq!(ticked_rtc.seconds, 43);
    assert_eq!(ticked_rtc.timestamp_unix_sec, 1_700_000_001);

    // 4. Fixed-capacity smaller storage still falls back safely without returning OutOfBounds error.
    let fixed_small = MemoryBlockStorage::new_writable(vec![0u8; 32_768]);
    let mut m_fixed = GbMachine::new();
    m_fixed.load_rom_bytes(&rom).unwrap();
    m_fixed
        .mount_media(media_slots::SAVE_RAM, Box::new(fixed_small))
        .unwrap();
    let mut ctx = FrameContext::new(&input, &mut fb, &mut aud).with_present_video(false);
    m_fixed.run_frame(&mut ctx).unwrap();
    m_fixed.flush_persistent_storage().unwrap();
}

// ============================================================================
// 2. Real Open-Source Test ROM Verification Harnesses
// ============================================================================

/// Runs a Blargg VRAM-console + serial ROM (`cpu_instrs`, `instr_timing`, `mem_timing`, `halt_bug`,
/// `interrupt_time`) and returns `(passed, diagnostic_output)`.
fn run_blargg_serial_or_vram(
    rom_path: &Path,
    profile: GbHardwareProfile,
    max_frames: u32,
) -> (bool, String) {
    let bytes = std::fs::read(rom_path).expect("read Blargg ROM");
    let mut m = GbMachine::with_config(GbConfig {
        profile,
        ..GbConfig::default()
    });
    m.load_rom_bytes(&bytes).expect("load Blargg ROM");

    let input = InputFrame::neutral();
    let mut fb = null_fb();
    let mut aud = NullAudioSink::new();

    for frame in 1..=max_frames {
        let mut ctx = FrameContext::new(&input, &mut fb, &mut aud).with_present_video(false);
        m.run_frame(&mut ctx).unwrap();

        if frame % 15 == 0 || frame == max_frames {
            let ser = String::from_utf8_lossy(m.serial_output()).into_owned();
            if ser.contains("Passed") {
                return (
                    true,
                    format!("frame {frame} serial: {}", ser.trim().replace('\n', " | ")),
                );
            }
            if ser.contains("Failed") {
                return (
                    false,
                    format!("frame {frame} serial: {}", ser.trim().replace('\n', " | ")),
                );
            }
            // Also check VRAM tilemap $9800..$9BFF for ASCII text (for ROMs that write VRAM without serial).
            let mut vram_txt = String::new();
            for &b in &m.bus().ppu.vram[0x1800..0x1C00] {
                if (0x20..=0x7E).contains(&b) {
                    vram_txt.push(b as char);
                } else {
                    vram_txt.push(' ');
                }
            }
            if vram_txt.contains("Passed") {
                let collapsed: String = vram_txt.split_whitespace().collect::<Vec<_>>().join(" ");
                return (true, format!("frame {frame} vram: {collapsed}"));
            }
            if vram_txt.contains("Failed") {
                let collapsed: String = vram_txt.split_whitespace().collect::<Vec<_>>().join(" ");
                return (false, format!("frame {frame} vram: {collapsed}"));
            }
        }
    }

    let ser = String::from_utf8_lossy(m.serial_output())
        .trim()
        .replace('\n', " | ");
    let mut vram_txt = String::new();
    for &b in &m.bus().ppu.vram[0x1800..0x1C00] {
        if (0x20..=0x7E).contains(&b) {
            vram_txt.push(b as char);
        } else {
            vram_txt.push(' ');
        }
    }
    let collapsed: String = vram_txt.split_whitespace().collect::<Vec<_>>().join(" ");
    (
        false,
        format!("TIMEOUT after {max_frames}f | serial=\"{ser}\" | vram=\"{collapsed}\""),
    )
}

/// Runs a Blargg `$A000` memory-protocol ROM (`mem_timing-2`, `dmg_sound`, `cgb_sound`).
fn run_blargg_a000(rom_path: &Path, profile: GbHardwareProfile, max_frames: u32) -> (bool, String) {
    let bytes = std::fs::read(rom_path).expect("read Blargg $A000 ROM");
    let mut m = GbMachine::with_config(GbConfig {
        profile,
        ..GbConfig::default()
    });
    m.load_rom_bytes(&bytes).expect("load Blargg $A000 ROM");

    let input = InputFrame::neutral();
    let mut fb = null_fb();
    let mut aud = NullAudioSink::new();
    let mut sig_seen = false;
    let mut reset_countdown: Option<u32> = None;
    let mut awaiting_clear = false;

    for frame in 1..=max_frames {
        let mut ctx = FrameContext::new(&input, &mut fb, &mut aud).with_present_video(false);
        m.run_frame(&mut ctx).unwrap();

        if let Some(rem) = reset_countdown.as_mut() {
            if *rem <= 1 {
                reset_countdown = None;
                awaiting_clear = true;
                m.reset(ResetKind::Soft);
            } else {
                *rem -= 1;
            }
            continue;
        }

        let mut hdr = [0u8; 4];
        m.read_memory(2, 0xA000, &mut hdr);
        if hdr[1..4] == [0xDE, 0xB0, 0x61] {
            sig_seen = true;
        }
        if !sig_seen {
            continue;
        }
        let status = hdr[0];
        if awaiting_clear {
            if status == 0x81 {
                continue;
            }
            awaiting_clear = false;
        }
        if status == 0x80 {
            continue;
        }
        if status == 0x81 {
            reset_countdown = Some(6);
            continue;
        }
        let mut text_buf = [0u8; 4096];
        m.read_memory(2, 0xA004, &mut text_buf);
        let nul = text_buf
            .iter()
            .position(|&b| b == 0)
            .unwrap_or(text_buf.len());
        let text = String::from_utf8_lossy(&text_buf[..nul])
            .trim()
            .replace('\n', " | ");
        let ok = status == 0x00 && text.contains("Passed");
        return (
            ok,
            format!("frame {frame} status=0x{status:02X} text=\"{text}\""),
        );
    }

    let mut hdr = [0u8; 4];
    m.read_memory(2, 0xA000, &mut hdr);
    let mut text_buf = [0u8; 512];
    m.read_memory(2, 0xA004, &mut text_buf);
    let nul = text_buf
        .iter()
        .position(|&b| b == 0)
        .unwrap_or(text_buf.len());
    let text = String::from_utf8_lossy(&text_buf[..nul])
        .trim()
        .replace('\n', " | ");
    (
        false,
        format!(
            "TIMEOUT after {max_frames}f (sig_seen={sig_seen} status=0x{:02X} PC=${:04X} text=\"{text}\")",
            hdr[0],
            m.cpu().pc
        ),
    )
}

/// Runs a Mooneye or SameSuite test ROM until `LD B, B` (`0x40`) software breakpoint.
/// Passing signature: `B=3, C=5, D=8, E=13, H=21, L=34` (Fibonacci sequence).
fn run_mooneye_or_samesuite(
    rom_path: &Path,
    profile: GbHardwareProfile,
    max_frames: u32,
) -> (bool, String) {
    let bytes = std::fs::read(rom_path).expect("read Mooneye/SameSuite ROM");
    let mut m = GbMachine::with_config(GbConfig {
        profile,
        ..GbConfig::default()
    });
    m.load_rom_bytes(&bytes)
        .expect("load Mooneye/SameSuite ROM");

    let input = InputFrame::neutral();
    let mut fb = null_fb();
    let mut aud = NullAudioSink::new();

    for frame in 1..=max_frames {
        m.bus_mut().saw_ld_b_b = false;
        let mut ctx = FrameContext::new(&input, &mut fb, &mut aud).with_present_video(false);
        m.run_frame(&mut ctx).unwrap();

        if m.bus().saw_ld_b_b {
            let c = m.cpu();
            let fib_ok = c.b == 3 && c.c == 5 && c.d == 8 && c.e == 13 && c.h == 21 && c.l == 34;
            let ser_ok = m.serial_output().ends_with(&[3, 5, 8, 13, 21, 34]);
            let ok = fib_ok || ser_ok;
            let mut vram_txt = String::new();
            for &b in &m.bus().ppu.vram[0x1800..0x1C00] {
                if (0x20..=0x7E).contains(&b) {
                    vram_txt.push(b as char);
                } else {
                    vram_txt.push(' ');
                }
            }
            let vram_clean: String = vram_txt.split_whitespace().collect::<Vec<_>>().join(" ");
            return (
                ok,
                format!(
                    "frame {frame} regs=[B={},C={},D={},E={},H={},L={}] ser={:?} vram=\"{vram_clean}\"",
                    c.b,
                    c.c,
                    c.d,
                    c.e,
                    c.h,
                    c.l,
                    m.serial_output()
                ),
            );
        }
    }

    let c = m.cpu();
    (
        false,
        format!(
            "TIMEOUT after {max_frames}f PC=${:04X} regs=[{},{},{},{},{},{}] ser={:?}",
            c.pc,
            c.b,
            c.c,
            c.d,
            c.e,
            c.h,
            c.l,
            m.serial_output()
        ),
    )
}

#[test]
fn blargg_cpu_and_timing_suites() {
    let Some(root) = find_gb_suites_dir() else {
        eprintln!("skipping Blargg CPU suites: local GB test suites dir not found");
        return;
    };

    let serial_cases: &[(&str, GbHardwareProfile, u32)] = &[
        (
            "blargg/cpu_instrs/01-special.gb",
            GbHardwareProfile::Dmg,
            360,
        ),
        (
            "blargg/cpu_instrs/02-interrupts.gb",
            GbHardwareProfile::Dmg,
            360,
        ),
        (
            "blargg/cpu_instrs/03-op_sp_hl.gb",
            GbHardwareProfile::Dmg,
            360,
        ),
        (
            "blargg/cpu_instrs/04-op_r_imm.gb",
            GbHardwareProfile::Dmg,
            360,
        ),
        ("blargg/cpu_instrs/05-op_rp.gb", GbHardwareProfile::Dmg, 360),
        (
            "blargg/cpu_instrs/06-ld_r_r.gb",
            GbHardwareProfile::Dmg,
            360,
        ),
        (
            "blargg/cpu_instrs/07-jr_jp_call_ret_rst.gb",
            GbHardwareProfile::Dmg,
            360,
        ),
        (
            "blargg/cpu_instrs/08-misc_instrs.gb",
            GbHardwareProfile::Dmg,
            360,
        ),
        (
            "blargg/cpu_instrs/09-op_r_r.gb",
            GbHardwareProfile::Dmg,
            600,
        ),
        (
            "blargg/cpu_instrs/10-bit_ops.gb",
            GbHardwareProfile::Dmg,
            900,
        ),
        (
            "blargg/cpu_instrs/11-op_a_hl.gb",
            GbHardwareProfile::Dmg,
            1500,
        ),
        (
            "blargg/cpu_instrs/cpu_instrs.gb",
            GbHardwareProfile::Dmg,
            3600,
        ),
        (
            "blargg/instr_timing/instr_timing.gb",
            GbHardwareProfile::Dmg,
            300,
        ),
        (
            "blargg/mem_timing/01-read_timing.gb",
            GbHardwareProfile::Dmg,
            240,
        ),
        (
            "blargg/mem_timing/02-write_timing.gb",
            GbHardwareProfile::Dmg,
            240,
        ),
        (
            "blargg/mem_timing/03-modify_timing.gb",
            GbHardwareProfile::Dmg,
            240,
        ),
        (
            "blargg/mem_timing/mem_timing.gb",
            GbHardwareProfile::Dmg,
            480,
        ),
        ("blargg/halt_bug/halt_bug.gb", GbHardwareProfile::Dmg, 300),
        (
            "blargg/interrupt_time/interrupt_time.gb",
            GbHardwareProfile::Cgb,
            300,
        ),
    ];

    let mut failures = Vec::new();
    for &(rel, prof, frames) in serial_cases {
        let (ok, msg) = run_blargg_serial_or_vram(&root.join(rel), prof, frames);
        if !ok {
            failures.push(format!("FAIL {rel}: {msg}"));
        }
    }

    let a000_cases: &[(&str, GbHardwareProfile, u32)] = &[
        (
            "blargg/mem_timing-2/01-read_timing.gb",
            GbHardwareProfile::Dmg,
            240,
        ),
        (
            "blargg/mem_timing-2/02-write_timing.gb",
            GbHardwareProfile::Dmg,
            240,
        ),
        (
            "blargg/mem_timing-2/03-modify_timing.gb",
            GbHardwareProfile::Dmg,
            240,
        ),
        (
            "blargg/mem_timing-2/mem_timing.gb",
            GbHardwareProfile::Dmg,
            480,
        ),
    ];
    for &(rel, prof, frames) in a000_cases {
        let (ok, msg) = run_blargg_a000(&root.join(rel), prof, frames);
        if !ok {
            failures.push(format!("FAIL {rel}: {msg}"));
        }
    }

    assert!(
        failures.is_empty(),
        "Blargg CPU/timing failures ({}):\n{}",
        failures.len(),
        failures.join("\n")
    );
}

#[test]
fn blargg_dmg_and_cgb_sound_suites() {
    let Some(root) = find_gb_suites_dir() else {
        eprintln!("skipping Blargg sound suites: local GB test suites dir not found");
        return;
    };

    let cases: &[(&str, GbHardwareProfile, u32)] = &[
        (
            "blargg/dmg_sound/01-registers.gb",
            GbHardwareProfile::Dmg,
            300,
        ),
        (
            "blargg/dmg_sound/02-len_ctr.gb",
            GbHardwareProfile::Dmg,
            900,
        ),
        (
            "blargg/dmg_sound/03-trigger.gb",
            GbHardwareProfile::Dmg,
            2400,
        ),
        ("blargg/dmg_sound/04-sweep.gb", GbHardwareProfile::Dmg, 360),
        (
            "blargg/dmg_sound/05-sweep_details.gb",
            GbHardwareProfile::Dmg,
            360,
        ),
        (
            "blargg/dmg_sound/06-overflow_on_trigger.gb",
            GbHardwareProfile::Dmg,
            360,
        ),
        (
            "blargg/dmg_sound/07-len_sweep_period_sync.gb",
            GbHardwareProfile::Dmg,
            360,
        ),
        (
            "blargg/dmg_sound/08-len_ctr_during_power.gb",
            GbHardwareProfile::Dmg,
            360,
        ),
        (
            "blargg/dmg_sound/09-wave_read_while_on.gb",
            GbHardwareProfile::Dmg,
            360,
        ),
        (
            "blargg/dmg_sound/10-wave_trigger_while_on.gb",
            GbHardwareProfile::Dmg,
            360,
        ),
        (
            "blargg/dmg_sound/11-regs_after_power.gb",
            GbHardwareProfile::Dmg,
            360,
        ),
        (
            "blargg/dmg_sound/12-wave_write_while_on.gb",
            GbHardwareProfile::Dmg,
            360,
        ),
        (
            "blargg/dmg_sound/dmg_sound.gb",
            GbHardwareProfile::Dmg,
            3200,
        ),
        (
            "blargg/cgb_sound/01-registers.gb",
            GbHardwareProfile::Cgb,
            300,
        ),
        (
            "blargg/cgb_sound/02-len_ctr.gb",
            GbHardwareProfile::Cgb,
            900,
        ),
        (
            "blargg/cgb_sound/03-trigger.gb",
            GbHardwareProfile::Cgb,
            2400,
        ),
        ("blargg/cgb_sound/04-sweep.gb", GbHardwareProfile::Cgb, 360),
        (
            "blargg/cgb_sound/05-sweep_details.gb",
            GbHardwareProfile::Cgb,
            360,
        ),
        (
            "blargg/cgb_sound/06-overflow_on_trigger.gb",
            GbHardwareProfile::Cgb,
            360,
        ),
        (
            "blargg/cgb_sound/07-len_sweep_period_sync.gb",
            GbHardwareProfile::Cgb,
            360,
        ),
        (
            "blargg/cgb_sound/08-len_ctr_during_power.gb",
            GbHardwareProfile::Cgb,
            360,
        ),
        (
            "blargg/cgb_sound/09-wave_read_while_on.gb",
            GbHardwareProfile::Cgb,
            360,
        ),
        (
            "blargg/cgb_sound/10-wave_trigger_while_on.gb",
            GbHardwareProfile::Cgb,
            360,
        ),
        (
            "blargg/cgb_sound/11-regs_after_power.gb",
            GbHardwareProfile::Cgb,
            360,
        ),
        ("blargg/cgb_sound/12-wave.gb", GbHardwareProfile::Cgb, 360),
        (
            "blargg/cgb_sound/cgb_sound.gb",
            GbHardwareProfile::Cgb,
            3200,
        ),
    ];

    let mut failures = Vec::new();
    for &(rel, prof, frames) in cases {
        let (ok, msg) = run_blargg_a000(&root.join(rel), prof, frames);
        if !ok {
            failures.push(format!("FAIL {rel}: {msg}"));
        }
    }

    assert!(
        failures.is_empty(),
        "Blargg sound failures ({}):\n{}",
        failures.len(),
        failures.join("\n")
    );
}

#[test]
fn dmg_acid2_and_cgb_acid2_pixel_exact_match() {
    let Some(root) = find_gb_suites_dir() else {
        eprintln!("skipping acid2 suites: local GB test suites dir not found");
        return;
    };

    let cases: &[(&str, &str, GbHardwareProfile, bool)] = &[
        (
            "acid2/dmg-acid2.gb",
            "acid2/dmg-acid2-reference-dmg.png",
            GbHardwareProfile::Dmg,
            true,
        ),
        (
            "acid2/dmg-acid2.gb",
            "acid2/dmg-acid2-reference-cgb.png",
            GbHardwareProfile::Cgb,
            false,
        ),
        (
            "acid2/cgb-acid2.gbc",
            "acid2/cgb-acid2-reference.png",
            GbHardwareProfile::Cgb,
            false,
        ),
    ];

    for &(rom_rel, ref_rel, profile, use_grayscale) in cases {
        let rom_bytes = std::fs::read(root.join(rom_rel)).expect("read acid2 ROM");
        let (rw, rh, ref_rgba) = decode_png_rgba(&root.join(ref_rel));
        assert_eq!(
            (rw as usize, rh as usize),
            (GB_DISPLAY_WIDTH, GB_DISPLAY_HEIGHT)
        );

        let mut cfg = GbConfig {
            profile,
            color_correction: false,
            ..GbConfig::default()
        };
        if use_grayscale {
            cfg.set_dmg_palette_preset(GbDmgPalettePreset::Grayscale);
        }
        let mut m = GbMachine::with_config(cfg);
        m.load_rom_bytes(&rom_bytes).unwrap();

        let input = InputFrame::neutral();
        let mut fb = RgbaVideoSink::new();
        let mut aud = NullAudioSink::new();
        for _ in 0..60 {
            let mut ctx = FrameContext::new(&input, &mut fb, &mut aud);
            m.run_frame(&mut ctx).unwrap();
        }

        let mut mismatch_count = 0usize;
        let mut first_mismatch = None;
        for px in 0..(GB_DISPLAY_WIDTH * GB_DISPLAY_HEIGHT) {
            let a = &fb.pixels[px * 4..px * 4 + 4];
            let b = &ref_rgba[px * 4..px * 4 + 4];
            if a != b {
                mismatch_count += 1;
                if first_mismatch.is_none() {
                    first_mismatch = Some((
                        px % GB_DISPLAY_WIDTH,
                        px / GB_DISPLAY_WIDTH,
                        a.to_vec(),
                        b.to_vec(),
                    ));
                }
            }
        }
        assert_eq!(
            mismatch_count, 0,
            "{rom_rel} ({ref_rel}) had {mismatch_count} mismatched pixels; first at {first_mismatch:?}"
        );
    }
}

#[test]
fn mooneye_acceptance_and_mbc_suites() {
    let Some(root) = find_gb_suites_dir() else {
        eprintln!("skipping Mooneye suites: local GB test suites dir not found");
        return;
    };

    // DMG-ABC acceptance + MBC1/MBC2/MBC5 suites + CGB misc suites
    let cases: &[(&str, GbHardwareProfile, u32)] = &[
        // CPU / instruction / interrupt timing
        (
            "mooneye/acceptance/add_sp_e_timing.gb",
            GbHardwareProfile::Dmg,
            180,
        ),
        (
            "mooneye/acceptance/bits/mem_oam.gb",
            GbHardwareProfile::Dmg,
            180,
        ),
        (
            "mooneye/acceptance/bits/reg_f.gb",
            GbHardwareProfile::Dmg,
            180,
        ),
        (
            "mooneye/acceptance/bits/unused_hwio-GS.gb",
            GbHardwareProfile::Dmg,
            180,
        ),
        (
            "mooneye/acceptance/boot_div-dmgABCmgb.gb",
            GbHardwareProfile::Dmg,
            180,
        ),
        (
            "mooneye/acceptance/boot_hwio-dmgABCmgb.gb",
            GbHardwareProfile::Dmg,
            180,
        ),
        (
            "mooneye/acceptance/boot_regs-dmgABC.gb",
            GbHardwareProfile::Dmg,
            180,
        ),
        (
            "mooneye/acceptance/call_cc_timing.gb",
            GbHardwareProfile::Dmg,
            180,
        ),
        (
            "mooneye/acceptance/call_cc_timing2.gb",
            GbHardwareProfile::Dmg,
            180,
        ),
        (
            "mooneye/acceptance/call_timing.gb",
            GbHardwareProfile::Dmg,
            180,
        ),
        (
            "mooneye/acceptance/call_timing2.gb",
            GbHardwareProfile::Dmg,
            180,
        ),
        (
            "mooneye/acceptance/di_timing-GS.gb",
            GbHardwareProfile::Dmg,
            180,
        ),
        (
            "mooneye/acceptance/div_timing.gb",
            GbHardwareProfile::Dmg,
            180,
        ),
        (
            "mooneye/acceptance/ei_sequence.gb",
            GbHardwareProfile::Dmg,
            180,
        ),
        (
            "mooneye/acceptance/ei_timing.gb",
            GbHardwareProfile::Dmg,
            180,
        ),
        (
            "mooneye/acceptance/halt_ime0_ei.gb",
            GbHardwareProfile::Dmg,
            180,
        ),
        (
            "mooneye/acceptance/halt_ime0_nointr_timing.gb",
            GbHardwareProfile::Dmg,
            180,
        ),
        (
            "mooneye/acceptance/halt_ime1_timing.gb",
            GbHardwareProfile::Dmg,
            180,
        ),
        (
            "mooneye/acceptance/halt_ime1_timing2-GS.gb",
            GbHardwareProfile::Dmg,
            180,
        ),
        (
            "mooneye/acceptance/if_ie_registers.gb",
            GbHardwareProfile::Dmg,
            180,
        ),
        (
            "mooneye/acceptance/instr/daa.gb",
            GbHardwareProfile::Dmg,
            180,
        ),
        (
            "mooneye/acceptance/interrupts/ie_push.gb",
            GbHardwareProfile::Dmg,
            180,
        ),
        (
            "mooneye/acceptance/intr_timing.gb",
            GbHardwareProfile::Dmg,
            180,
        ),
        (
            "mooneye/acceptance/jp_cc_timing.gb",
            GbHardwareProfile::Dmg,
            180,
        ),
        (
            "mooneye/acceptance/jp_timing.gb",
            GbHardwareProfile::Dmg,
            180,
        ),
        (
            "mooneye/acceptance/ld_hl_sp_e_timing.gb",
            GbHardwareProfile::Dmg,
            180,
        ),
        (
            "mooneye/acceptance/oam_dma/basic.gb",
            GbHardwareProfile::Dmg,
            180,
        ),
        (
            "mooneye/acceptance/oam_dma/reg_read.gb",
            GbHardwareProfile::Dmg,
            180,
        ),
        (
            "mooneye/acceptance/oam_dma/sources-GS.gb",
            GbHardwareProfile::Dmg,
            180,
        ),
        (
            "mooneye/acceptance/oam_dma_restart.gb",
            GbHardwareProfile::Dmg,
            180,
        ),
        (
            "mooneye/acceptance/oam_dma_start.gb",
            GbHardwareProfile::Dmg,
            180,
        ),
        (
            "mooneye/acceptance/oam_dma_timing.gb",
            GbHardwareProfile::Dmg,
            180,
        ),
        (
            "mooneye/acceptance/pop_timing.gb",
            GbHardwareProfile::Dmg,
            180,
        ),
        (
            "mooneye/acceptance/push_timing.gb",
            GbHardwareProfile::Dmg,
            180,
        ),
        (
            "mooneye/acceptance/rapid_di_ei.gb",
            GbHardwareProfile::Dmg,
            180,
        ),
        (
            "mooneye/acceptance/ret_cc_timing.gb",
            GbHardwareProfile::Dmg,
            180,
        ),
        (
            "mooneye/acceptance/ret_timing.gb",
            GbHardwareProfile::Dmg,
            180,
        ),
        (
            "mooneye/acceptance/reti_intr_timing.gb",
            GbHardwareProfile::Dmg,
            180,
        ),
        (
            "mooneye/acceptance/reti_timing.gb",
            GbHardwareProfile::Dmg,
            180,
        ),
        (
            "mooneye/acceptance/rst_timing.gb",
            GbHardwareProfile::Dmg,
            180,
        ),
        (
            "mooneye/acceptance/serial/boot_sclk_align-dmgABCmgb.gb",
            GbHardwareProfile::Dmg,
            180,
        ),
        // Timer suite
        (
            "mooneye/acceptance/timer/div_write.gb",
            GbHardwareProfile::Dmg,
            180,
        ),
        (
            "mooneye/acceptance/timer/rapid_toggle.gb",
            GbHardwareProfile::Dmg,
            180,
        ),
        (
            "mooneye/acceptance/timer/tim00.gb",
            GbHardwareProfile::Dmg,
            180,
        ),
        (
            "mooneye/acceptance/timer/tim00_div_trigger.gb",
            GbHardwareProfile::Dmg,
            180,
        ),
        (
            "mooneye/acceptance/timer/tim01.gb",
            GbHardwareProfile::Dmg,
            180,
        ),
        (
            "mooneye/acceptance/timer/tim01_div_trigger.gb",
            GbHardwareProfile::Dmg,
            180,
        ),
        (
            "mooneye/acceptance/timer/tim10.gb",
            GbHardwareProfile::Dmg,
            180,
        ),
        (
            "mooneye/acceptance/timer/tim10_div_trigger.gb",
            GbHardwareProfile::Dmg,
            180,
        ),
        (
            "mooneye/acceptance/timer/tim11.gb",
            GbHardwareProfile::Dmg,
            180,
        ),
        (
            "mooneye/acceptance/timer/tim11_div_trigger.gb",
            GbHardwareProfile::Dmg,
            180,
        ),
        (
            "mooneye/acceptance/timer/tima_reload.gb",
            GbHardwareProfile::Dmg,
            180,
        ),
        (
            "mooneye/acceptance/timer/tima_write_reloading.gb",
            GbHardwareProfile::Dmg,
            180,
        ),
        (
            "mooneye/acceptance/timer/tma_write_reloading.gb",
            GbHardwareProfile::Dmg,
            180,
        ),
        // PPU suite
        (
            "mooneye/acceptance/ppu/hblank_ly_scx_timing-GS.gb",
            GbHardwareProfile::Dmg,
            240,
        ),
        (
            "mooneye/acceptance/ppu/intr_1_2_timing-GS.gb",
            GbHardwareProfile::Dmg,
            240,
        ),
        (
            "mooneye/acceptance/ppu/intr_2_0_timing.gb",
            GbHardwareProfile::Dmg,
            240,
        ),
        (
            "mooneye/acceptance/ppu/intr_2_mode0_timing.gb",
            GbHardwareProfile::Dmg,
            240,
        ),
        (
            "mooneye/acceptance/ppu/intr_2_mode0_timing_sprites.gb",
            GbHardwareProfile::Dmg,
            240,
        ),
        (
            "mooneye/acceptance/ppu/intr_2_mode3_timing.gb",
            GbHardwareProfile::Dmg,
            240,
        ),
        (
            "mooneye/acceptance/ppu/intr_2_oam_ok_timing.gb",
            GbHardwareProfile::Dmg,
            240,
        ),
        (
            "mooneye/acceptance/ppu/lcdon_timing-GS.gb",
            GbHardwareProfile::Dmg,
            240,
        ),
        (
            "mooneye/acceptance/ppu/lcdon_write_timing-GS.gb",
            GbHardwareProfile::Dmg,
            240,
        ),
        (
            "mooneye/acceptance/ppu/stat_irq_blocking.gb",
            GbHardwareProfile::Dmg,
            240,
        ),
        (
            "mooneye/acceptance/ppu/stat_lyc_onoff.gb",
            GbHardwareProfile::Dmg,
            240,
        ),
        (
            "mooneye/acceptance/ppu/vblank_stat_intr-GS.gb",
            GbHardwareProfile::Dmg,
            240,
        ),
        // MBC1 suite
        (
            "mooneye/emulator-only/mbc1/bits_bank1.gb",
            GbHardwareProfile::Dmg,
            180,
        ),
        (
            "mooneye/emulator-only/mbc1/bits_bank2.gb",
            GbHardwareProfile::Dmg,
            180,
        ),
        (
            "mooneye/emulator-only/mbc1/bits_mode.gb",
            GbHardwareProfile::Dmg,
            180,
        ),
        (
            "mooneye/emulator-only/mbc1/bits_ramg.gb",
            GbHardwareProfile::Dmg,
            900,
        ),
        (
            "mooneye/emulator-only/mbc1/multicart_rom_8Mb.gb",
            GbHardwareProfile::Dmg,
            180,
        ),
        (
            "mooneye/emulator-only/mbc1/ram_256kb.gb",
            GbHardwareProfile::Dmg,
            180,
        ),
        (
            "mooneye/emulator-only/mbc1/ram_64kb.gb",
            GbHardwareProfile::Dmg,
            180,
        ),
        (
            "mooneye/emulator-only/mbc1/rom_16Mb.gb",
            GbHardwareProfile::Dmg,
            180,
        ),
        (
            "mooneye/emulator-only/mbc1/rom_1Mb.gb",
            GbHardwareProfile::Dmg,
            180,
        ),
        (
            "mooneye/emulator-only/mbc1/rom_2Mb.gb",
            GbHardwareProfile::Dmg,
            180,
        ),
        (
            "mooneye/emulator-only/mbc1/rom_4Mb.gb",
            GbHardwareProfile::Dmg,
            180,
        ),
        (
            "mooneye/emulator-only/mbc1/rom_512kb.gb",
            GbHardwareProfile::Dmg,
            180,
        ),
        (
            "mooneye/emulator-only/mbc1/rom_8Mb.gb",
            GbHardwareProfile::Dmg,
            180,
        ),
        // MBC2 suite
        (
            "mooneye/emulator-only/mbc2/bits_ramg.gb",
            GbHardwareProfile::Dmg,
            900,
        ),
        (
            "mooneye/emulator-only/mbc2/bits_romb.gb",
            GbHardwareProfile::Dmg,
            900,
        ),
        (
            "mooneye/emulator-only/mbc2/bits_unused.gb",
            GbHardwareProfile::Dmg,
            180,
        ),
        (
            "mooneye/emulator-only/mbc2/ram.gb",
            GbHardwareProfile::Dmg,
            180,
        ),
        (
            "mooneye/emulator-only/mbc2/rom_1Mb.gb",
            GbHardwareProfile::Dmg,
            180,
        ),
        (
            "mooneye/emulator-only/mbc2/rom_2Mb.gb",
            GbHardwareProfile::Dmg,
            180,
        ),
        (
            "mooneye/emulator-only/mbc2/rom_512kb.gb",
            GbHardwareProfile::Dmg,
            180,
        ),
        // MBC5 suite
        (
            "mooneye/emulator-only/mbc5/rom_16Mb.gb",
            GbHardwareProfile::Dmg,
            180,
        ),
        (
            "mooneye/emulator-only/mbc5/rom_1Mb.gb",
            GbHardwareProfile::Dmg,
            180,
        ),
        (
            "mooneye/emulator-only/mbc5/rom_2Mb.gb",
            GbHardwareProfile::Dmg,
            180,
        ),
        (
            "mooneye/emulator-only/mbc5/rom_32Mb.gb",
            GbHardwareProfile::Dmg,
            180,
        ),
        (
            "mooneye/emulator-only/mbc5/rom_4Mb.gb",
            GbHardwareProfile::Dmg,
            180,
        ),
        (
            "mooneye/emulator-only/mbc5/rom_512kb.gb",
            GbHardwareProfile::Dmg,
            180,
        ),
        (
            "mooneye/emulator-only/mbc5/rom_64Mb.gb",
            GbHardwareProfile::Dmg,
            180,
        ),
        (
            "mooneye/emulator-only/mbc5/rom_8Mb.gb",
            GbHardwareProfile::Dmg,
            180,
        ),
        // CGB misc suite
        (
            "mooneye/misc/bits/unused_hwio-C.gb",
            GbHardwareProfile::Cgb,
            180,
        ),
        ("mooneye/misc/boot_regs-cgb.gb", GbHardwareProfile::Cgb, 180),
        ("mooneye/misc/boot_hwio-C.gb", GbHardwareProfile::Cgb, 180),
        (
            "mooneye/misc/ppu/vblank_stat_intr-C.gb",
            GbHardwareProfile::Cgb,
            240,
        ),
    ];

    let mut passed = 0usize;
    let mut failures = Vec::new();
    for &(rel, prof, frames) in cases {
        let p = root.join(rel);
        if !p.exists() {
            continue;
        }
        let (ok, msg) = run_mooneye_or_samesuite(&p, prof, frames);
        if ok {
            passed += 1;
        } else {
            failures.push(format!("FAIL {rel}: {msg}"));
        }
    }

    eprintln!(
        "Mooneye summary: {passed}/{} passed",
        passed + failures.len()
    );
    assert!(
        failures.is_empty(),
        "Mooneye failures ({}/{} passed):\n{}",
        passed,
        passed + failures.len(),
        failures.join("\n")
    );
}

#[test]
fn samesuite_core_tests() {
    let Some(root) = find_gb_suites_dir() else {
        eprintln!("skipping SameSuite: local GB test suites dir not found");
        return;
    };

    let cases: &[(&str, GbHardwareProfile, u32)] = &[
        (
            "samesuite/interrupt/ei_delay_halt.gb",
            GbHardwareProfile::Cgb,
            180,
        ),
        (
            "samesuite/ppu/blocking_bgpi_increase.gb",
            GbHardwareProfile::Cgb,
            180,
        ),
        ("samesuite/dma/gbc_dma_cont.gb", GbHardwareProfile::Cgb, 180),
        (
            "samesuite/dma/gdma_addr_mask.gb",
            GbHardwareProfile::Cgb,
            180,
        ),
        ("samesuite/dma/hdma_lcd_off.gb", GbHardwareProfile::Cgb, 180),
        ("samesuite/dma/hdma_mode0.gb", GbHardwareProfile::Cgb, 180),
        (
            "samesuite/apu/div_write_trigger.gb",
            GbHardwareProfile::Cgb,
            180,
        ),
        (
            "samesuite/apu/div_write_trigger_10.gb",
            GbHardwareProfile::Cgb,
            180,
        ),
        (
            "samesuite/apu/div_write_trigger_volume.gb",
            GbHardwareProfile::Cgb,
            180,
        ),
        (
            "samesuite/apu/div_write_trigger_volume_10.gb",
            GbHardwareProfile::Cgb,
            180,
        ),
        (
            "samesuite/apu/div_trigger_volume_10.gb",
            GbHardwareProfile::Cgb,
            180,
        ),
        (
            "samesuite/apu/channel_1/channel_1_align.gb",
            GbHardwareProfile::Cgb,
            180,
        ),
        (
            "samesuite/apu/channel_1/channel_1_duty.gb",
            GbHardwareProfile::Cgb,
            180,
        ),
        (
            "samesuite/apu/channel_1/channel_1_sweep.gb",
            GbHardwareProfile::Cgb,
            180,
        ),
        (
            "samesuite/apu/channel_1/channel_1_volume.gb",
            GbHardwareProfile::Cgb,
            180,
        ),
        (
            "samesuite/apu/channel_2/channel_2_align.gb",
            GbHardwareProfile::Cgb,
            180,
        ),
        (
            "samesuite/apu/channel_2/channel_2_duty.gb",
            GbHardwareProfile::Cgb,
            180,
        ),
        (
            "samesuite/apu/channel_3/channel_3_wave_ram_dac_on_rw.gb",
            GbHardwareProfile::Cgb,
            180,
        ),
        (
            "samesuite/apu/channel_3/channel_3_wave_ram_locked_write.gb",
            GbHardwareProfile::Cgb,
            180,
        ),
        (
            "samesuite/apu/channel_4/channel_4_lfsr.gb",
            GbHardwareProfile::Cgb,
            180,
        ),
        (
            "samesuite/apu/channel_4/channel_4_lfsr_7_15.gb",
            GbHardwareProfile::Cgb,
            180,
        ),
    ];

    let mut passed = 0usize;
    let mut failures = Vec::new();
    for &(rel, prof, frames) in cases {
        let p = root.join(rel);
        if !p.exists() {
            continue;
        }
        let (ok, msg) = run_mooneye_or_samesuite(&p, prof, frames);
        if ok {
            passed += 1;
        } else {
            failures.push(format!("FAIL {rel}: {msg}"));
        }
    }

    eprintln!(
        "SameSuite summary: {passed}/{} passed",
        passed + failures.len()
    );
    assert!(
        failures.is_empty(),
        "SameSuite failures ({}/{} passed):\n{}",
        passed,
        passed + failures.len(),
        failures.join("\n")
    );
}
