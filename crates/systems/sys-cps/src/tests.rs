// SPDX-License-Identifier: MIT
//! Comprehensive unit & integration test suite for `wasmulator-cps` (`crates/systems/sys-cps`).

use alloc::boxed::Box;
use alloc::vec;
use alloc::vec::Vec;
use wasmulator_core_api::{
    BreakpointKind, CoreError, CpuTraceRecord, DebugProbe, FrameContext, InputFrame, Machine,
    MemoryBlockStorage, NullAudioSink, OwnedFramebuffer, ResetKind, SliceAudioSink, SystemId,
};
use wasmulator_runtime::{
    decode_wmlt, load_machine_state, save_machine_state, CheatEngine, RewindBuffer, RewindConfig,
    SchemaPolicy,
};
use wasmulator_sound_okim6295::{encode_pair, OkiPin7, OKIM6295_CPS1_CLOCK_HZ};

use crate::audio::CpsAudio;
use crate::eeprom::{CpsEeprom93C46, CPS_BOARD_NVRAM_BYTES, CPS_EEPROM_BYTES};
use crate::input::rotate_cps_dpad_bits;
use crate::machine::{CpsMachine, CPS_SCHEMA_VERSION};
use crate::media::{
    build_cps_container, classify_cps_bundle_entry, decode_cps_gfx_planar_in_place,
    encode_cps_planar_span, CpsBundlePartKind, CpsMediaSourceKind, CpsRomSet, CPS_FLAG_ENCRYPTED,
    MAGIC_CPS1, MAGIC_CPS2, MAGIC_CPSQ,
};
use crate::ppu::cps_color_to_rgba_u32;
use crate::profile::{
    cps_button_bits, media_slots, CpsBoardProfile, CpsConfig, CpsEffectiveBoard, CpsRegion,
    CpsRotation, CPS_DISPLAY_HEIGHT, CPS_DISPLAY_MAX_HEIGHT, CPS_DISPLAY_MAX_WIDTH,
    CPS_DISPLAY_WIDTH, CPS_TATE_DISPLAY_HEIGHT, CPS_TATE_DISPLAY_WIDTH,
};
use crate::qsound::{QSoundDsp, QSOUND_STATUS_READY};
use crate::smoke_rom::{build_synthetic_smoke_rom_for_board, smoke_addrs};

/// Minimal clean-room uncompressed PKZIP STORE (`method = 0`) packer for tests matching
/// `apps/web/src/worker/neogeo-control.ts::packUncompressedRomBundleZip`.
fn pack_store_zip(entries: &[(&str, &[u8], u16, u16)]) -> Vec<u8> {
    let mut out = Vec::new();
    let mut offsets = Vec::new();
    for &(name, data, gp_flags, method) in entries {
        offsets.push(out.len() as u32);
        let nb = name.as_bytes();
        out.extend_from_slice(&0x0403_4B50u32.to_le_bytes());
        out.extend_from_slice(&20u16.to_le_bytes());
        out.extend_from_slice(&gp_flags.to_le_bytes());
        out.extend_from_slice(&method.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes()); // CRC (unused by store reader)
        out.extend_from_slice(&(data.len() as u32).to_le_bytes());
        out.extend_from_slice(&(data.len() as u32).to_le_bytes());
        out.extend_from_slice(&(nb.len() as u16).to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(nb);
        out.extend_from_slice(data);
    }
    let cd_offset = out.len() as u32;
    let mut cd_size = 0u32;
    for (i, &(name, data, gp_flags, method)) in entries.iter().enumerate() {
        let nb = name.as_bytes();
        out.extend_from_slice(&0x0201_4B50u32.to_le_bytes());
        out.extend_from_slice(&20u16.to_le_bytes());
        out.extend_from_slice(&20u16.to_le_bytes());
        out.extend_from_slice(&gp_flags.to_le_bytes());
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
        cd_size += 46 + nb.len() as u32;
    }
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

fn read_wram_u16(m: &CpsMachine, addr: u32) -> u16 {
    let off = (addr & 0xFFFF) as usize;
    u16::from_be_bytes([m.bus().wram[off], m.bus().wram[off + 1]])
}

fn read_wram_u8(m: &CpsMachine, addr: u32) -> u8 {
    m.bus().wram[(addr & 0xFFFF) as usize]
}

#[test]
fn descriptor_and_config_contracts_match_web_abi() {
    let mut m = CpsMachine::new();
    let desc = m.descriptor();
    assert_eq!(desc.id, SystemId::Cps);
    assert_eq!(desc.native_fps_num, 596_374);
    assert_eq!(desc.native_fps_den, 10_000);
    assert!(!desc.supports_gpu_3d);
    assert!(desc.supports_save_state);
    assert_eq!(desc.default_rewind_stride, 1);
    assert_eq!(desc.displays[0].max_width, CPS_DISPLAY_MAX_WIDTH);
    assert_eq!(desc.displays[0].max_height, CPS_DISPLAY_MAX_HEIGHT);
    assert_eq!(desc.displays[0].aspect_num, 4);
    assert_eq!(desc.displays[0].aspect_den, 3);
    assert_eq!(desc.input_ports.len(), 4);
    assert_eq!(desc.media_slots.len(), 2);
    assert_eq!(desc.media_slots[0].slot_id, media_slots::ROMSET);
    assert_eq!(desc.media_slots[1].slot_id, media_slots::EEPROM);
    assert!(desc.firmware_slots.is_empty());

    // TATE rotation switches aspect ratio to 3:4 while preserving 384x384 max bounds.
    m.set_rotation(CpsRotation::TateCw, true);
    let tate_desc = m.descriptor();
    assert_eq!(tate_desc.displays[0].max_width, 384);
    assert_eq!(tate_desc.displays[0].max_height, 384);
    assert_eq!(tate_desc.displays[0].aspect_num, 3);
    assert_eq!(tate_desc.displays[0].aspect_den, 4);
    assert!(m.video_options_json().contains("\"rotation\":\"tate-cw\""));
    assert!(m
        .video_options_json()
        .contains("\"tate_rotate_controls\":true"));
    assert!(m.video_options_json().contains("\"qsound_echo\":true"));
}

#[test]
fn strict_clean_room_rejects_encrypted_media_and_keys() {
    // 1. Explicitly encrypted container magic tags
    for magic in [b"CPSX", b"CPSK", b"CPSE", b"XORS", b"KABK", b"QDSP"] {
        let mut raw = vec![0u8; 64];
        raw[0..4].copy_from_slice(magic);
        assert!(
            matches!(
                CpsRomSet::from_bytes(&raw),
                Err(CoreError::EncryptedMediaUnsupported(_))
            ),
            "magic {:?} must fail with EncryptedMediaUnsupported",
            magic
        );
    }

    // 2. `.cps` container with encrypted flag bit set
    let mut enc_container = build_cps_container(
        CpsEffectiveBoard::Cps2,
        &[0u8; 32],
        &[],
        &[],
        &[],
        0x21,
        false,
    );
    let flags = CPS_FLAG_ENCRYPTED.to_le_bytes();
    enc_container[6] = flags[0];
    enc_container[7] = flags[1];
    assert!(matches!(
        CpsRomSet::from_bytes(&enc_container),
        Err(CoreError::EncryptedMediaUnsupported(_))
    ));

    // 3. PKZIP entry with encryption bit set
    let enc_zip = pack_store_zip(&[("prog.p1", &[0u8; 32], 0x0001, 0)]);
    assert!(matches!(
        CpsRomSet::from_bytes(&enc_zip),
        Err(CoreError::EncryptedMediaUnsupported(_))
    ));

    // 4. PKZIP bundle containing forbidden `.key`, `.xor`, or proprietary `dl-1425` / `qsound.bin`
    for forbidden in [
        "game.key",
        "cps2.xor",
        "dl-1425.bin",
        "qsound.bin",
        "kabuki.bin",
    ] {
        assert_eq!(
            classify_cps_bundle_entry(forbidden),
            CpsBundlePartKind::EncryptedForbidden
        );
        let zip = pack_store_zip(&[("game.p1", &[0u8; 32], 0, 0), (forbidden, &[0u8; 16], 0, 0)]);
        assert!(
            matches!(
                CpsRomSet::from_bytes(&zip),
                Err(CoreError::EncryptedMediaUnsupported(_))
            ),
            "forbidden file {forbidden} must fail with EncryptedMediaUnsupported"
        );
    }

    // 5. Compressed DEFLATE ZIP rejected cleanly with UnsupportedFormat
    let deflate_zip = pack_store_zip(&[("game.p1", &[0u8; 32], 0, 8)]);
    assert!(matches!(
        CpsRomSet::from_bytes(&deflate_zip),
        Err(CoreError::UnsupportedFormat(_))
    ));
}

#[test]
fn unencrypted_containers_tagged_v2_zip_store_and_raw_roms_load_cleanly() {
    // 1. Planar GFX round-trip verification
    let span_px = [0, 1, 2, 3, 4, 8, 14, 15];
    let mut gfx_bytes = encode_cps_planar_span(span_px).to_vec();
    decode_cps_gfx_planar_in_place(&mut gfx_bytes);
    assert_eq!(gfx_bytes, vec![0x01, 0x23, 0x48, 0xEF]);

    // 2. Clean-room v1 containers for CPS1 / CPSQ / CPS2
    for (board, magic) in [
        (CpsEffectiveBoard::Cps1, MAGIC_CPS1),
        (CpsEffectiveBoard::Cps1Qsound, MAGIC_CPSQ),
        (CpsEffectiveBoard::Cps2, MAGIC_CPS2),
    ] {
        let raw = build_cps_container(
            board,
            &[0x11; 64],
            &[0x22; 64],
            &[0x33; 32],
            &[0x44; 16],
            0x21,
            false,
        );
        assert_eq!(&raw[0..4], &magic);
        let parsed = CpsRomSet::from_bytes(&raw).unwrap();
        assert_eq!(parsed.meta.detected_board, board);
        assert_eq!(parsed.meta.source_kind, CpsMediaSourceKind::CpsContainer);
        assert_eq!(parsed.prog_rom.len(), 64);
        assert_eq!(parsed.gfx_rom.len(), 64);
        assert_eq!(parsed.z80_rom.len(), 32);
        assert_eq!(parsed.sample_rom.len(), 16);
    }

    // 3. Clean-room v2 tagged container
    let mut v2 = Vec::new();
    v2.extend_from_slice(&MAGIC_CPS2);
    v2.extend_from_slice(&2u16.to_le_bytes()); // version 2
    v2.extend_from_slice(&0u16.to_le_bytes()); // flags
    v2.extend_from_slice(&[0u8; 8]); // reserved header tail
    v2.extend_from_slice(b"PROG");
    v2.extend_from_slice(&16u32.to_le_bytes());
    v2.extend_from_slice(&[0xAAu8; 16]);
    v2.extend_from_slice(b"QSND");
    v2.extend_from_slice(&8u32.to_le_bytes());
    v2.extend_from_slice(&[0xBBu8; 8]);
    let parsed_v2 = CpsRomSet::from_bytes(&v2).unwrap();
    assert_eq!(parsed_v2.meta.detected_board, CpsEffectiveBoard::Cps2);
    assert_eq!(parsed_v2.prog_rom, vec![0xAAu8; 16]);
    assert_eq!(parsed_v2.sample_rom, vec![0xBBu8; 8]);

    // 4. Uncompressed PKZIP STORE bundle with P/G/Z/Q parts
    let zip = pack_store_zip(&[
        ("demo-p01.bin", &[0x10; 32], 0, 0),
        ("demo-g01.bin", &[0x20; 64], 0, 0),
        ("demo-z01.bin", &[0x30; 16], 0, 0),
        ("demo-q01.bin", &[0x40; 32], 0, 0),
    ]);
    let parsed_zip = CpsRomSet::from_bytes(&zip).unwrap();
    assert_eq!(
        parsed_zip.meta.source_kind,
        CpsMediaSourceKind::ZipStoreBundle
    );
    assert_eq!(
        parsed_zip.meta.detected_board,
        CpsEffectiveBoard::Cps1Qsound
    );
    assert_eq!(parsed_zip.prog_rom.len(), 32);
    assert_eq!(parsed_zip.gfx_rom.len(), 64);
    assert_eq!(parsed_zip.z80_rom.len(), 16);
    assert_eq!(parsed_zip.sample_rom.len(), 32);

    // 5. Raw unencrypted 68k ROM
    let raw_68k = vec![0x00, 0xFF, 0xFE, 0x00, 0x00, 0x00, 0x00, 0x08, 0x4E, 0x71];
    let parsed_raw = CpsRomSet::from_bytes(&raw_68k).unwrap();
    assert_eq!(parsed_raw.meta.source_kind, CpsMediaSourceKind::RawM68kRom);
    assert_eq!(parsed_raw.prog_rom, raw_68k);

    // 6. Empty slice -> synthetic smoke ROM
    let smoke = CpsRomSet::from_bytes(&[]).unwrap();
    assert!(smoke.meta.is_synthetic_smoke);
}

#[test]
fn tate_dpad_rotation_matches_web_cps_control_spec() {
    use cps_button_bits as b;

    // Normal or disabled preserves bits verbatim
    let all = b::UP | b::LP | b::HK | b::START | b::COIN | b::SERVICE | b::TEST;
    assert_eq!(rotate_cps_dpad_bits(all, CpsRotation::Normal, true), all);
    assert_eq!(rotate_cps_dpad_bits(all, CpsRotation::TateCw, false), all);
    assert_eq!(rotate_cps_dpad_bits(all, CpsRotation::TateCcw, false), all);

    // TATE CW (90°): UP->LEFT, RIGHT->UP, DOWN->RIGHT, LEFT->DOWN; action bits unchanged
    let action = b::LP | b::MP | b::HP | b::LK | b::MK | b::HK | b::START | b::COIN;
    assert_eq!(
        rotate_cps_dpad_bits(b::UP | action, CpsRotation::TateCw, true),
        b::LEFT | action
    );
    assert_eq!(
        rotate_cps_dpad_bits(b::RIGHT | action, CpsRotation::TateCw, true),
        b::UP | action
    );
    assert_eq!(
        rotate_cps_dpad_bits(b::DOWN | action, CpsRotation::TateCw, true),
        b::RIGHT | action
    );
    assert_eq!(
        rotate_cps_dpad_bits(b::LEFT | action, CpsRotation::TateCw, true),
        b::DOWN | action
    );

    // TATE CCW (270°): UP->RIGHT, RIGHT->DOWN, DOWN->LEFT, LEFT->UP; action bits unchanged
    assert_eq!(
        rotate_cps_dpad_bits(b::UP | action, CpsRotation::TateCcw, true),
        b::RIGHT | action
    );
    assert_eq!(
        rotate_cps_dpad_bits(b::RIGHT | action, CpsRotation::TateCcw, true),
        b::DOWN | action
    );
    assert_eq!(
        rotate_cps_dpad_bits(b::DOWN | action, CpsRotation::TateCcw, true),
        b::LEFT | action
    );
    assert_eq!(
        rotate_cps_dpad_bits(b::LEFT | action, CpsRotation::TateCcw, true),
        b::UP | action
    );
}

#[test]
fn eeprom_93c46_full_microwire_protocol_and_nvram_persistence() {
    let mut eep = CpsEeprom93C46::new();
    let send_bits = |eep: &mut CpsEeprom93C46, val: u32, count: u8| {
        for i in (0..count).rev() {
            let bit = ((val >> i) & 1) != 0;
            eep.write_pins(true, false, bit);
            eep.write_pins(true, true, bit);
            eep.write_pins(true, false, bit);
        }
    };
    let read_word = |eep: &mut CpsEeprom93C46, addr: u8| -> u16 {
        eep.write_pins(false, false, false);
        send_bits(eep, 0b1_1000_0000 | u32::from(addr & 0x3F), 9);
        assert!(!eep.read_do(), "dummy 0 bit expected after READ address");
        let mut word = 0u16;
        for _ in 0..16 {
            eep.write_pins(true, true, false);
            word = (word << 1) | u16::from(eep.read_do());
            eep.write_pins(true, false, false);
        }
        eep.write_pins(false, false, false);
        word
    };

    // Factory blank word is 0xFFFF; WRITE while write_enabled=false is ignored.
    assert_eq!(read_word(&mut eep, 3), 0xFFFF);
    send_bits(&mut eep, (0b1_0100_0011_u32 << 16) | 0x1234, 25);
    eep.write_pins(false, false, false);
    assert_eq!(read_word(&mut eep, 3), 0xFFFF);

    // EWEN -> WRITE word 3 = 0xBEEF -> READ back
    send_bits(&mut eep, 0b1_0011_0000, 9);
    eep.write_pins(false, false, false);
    assert!(eep.write_enabled);
    send_bits(&mut eep, (0b1_0100_0011_u32 << 16) | 0xBEEF, 25);
    eep.write_pins(false, false, false);
    assert_eq!(read_word(&mut eep, 3), 0xBEEF);

    // ERASE word 3 -> 0xFFFF
    send_bits(&mut eep, 0b1_1100_0011, 9);
    eep.write_pins(false, false, false);
    assert_eq!(read_word(&mut eep, 3), 0xFFFF);

    // WRAL 0x5AA5 -> all words become 0x5AA5; ERAL -> all 0xFFFF
    send_bits(&mut eep, (0b1_0001_0000_u32 << 16) | 0x5AA5, 25);
    eep.write_pins(false, false, false);
    assert_eq!(read_word(&mut eep, 0), 0x5AA5);
    assert_eq!(read_word(&mut eep, 63), 0x5AA5);
    send_bits(&mut eep, 0b1_0010_0000, 9);
    eep.write_pins(false, false, false);
    assert_eq!(read_word(&mut eep, 0), 0xFFFF);

    // EWDS disables writes again
    send_bits(&mut eep, 0b1_0000_0000, 9);
    eep.write_pins(false, false, false);
    assert!(!eep.write_enabled);

    // Persistent export size: 128 bytes for pure EEPROM, 8320 bytes when Board NVRAM is used.
    eep.write_word(0, 0xCAFE);
    let eep_only = eep.export_persistent_bytes();
    assert_eq!(eep_only.len(), CPS_EEPROM_BYTES);

    eep.write_nvram(42, 0x77);
    let with_nvram = eep.export_persistent_bytes();
    assert_eq!(with_nvram.len(), CPS_EEPROM_BYTES + CPS_BOARD_NVRAM_BYTES);

    let mut eep2 = CpsEeprom93C46::new();
    eep2.load_persistent_bytes(&with_nvram);
    assert_eq!(eep2.read_word(0), 0xCAFE);
    assert_eq!(eep2.read_nvram(42), 0x77);
}

#[test]
fn hle_qsound_pcm_adpcm_spatial_pan_and_echo_toggle() {
    let mut rom = vec![0u8; 8192];
    // Signed 8-bit PCM ramp at 0x0100..0x01FF
    for i in 0..256usize {
        rom[0x0100 + i] = (((i % 32) as i32 * 7 - 105) as i8) as u8;
    }
    // Valid OKI/QSound ADPCM phrase at 0x0400..0x04FF
    let mut enc_signal = 0i32;
    let mut enc_step = 0u8;
    for i in 0..256usize {
        let s = (((i * 2) % 16) as i32 * 220 - 1500) as i16;
        rom[0x0400 + i] = encode_pair(s, s, &mut enc_signal, &mut enc_step);
    }

    let mut dsp = QSoundDsp::new(true);
    assert_eq!(dsp.read_status(), QSOUND_STATUS_READY);

    let write_q = |dsp: &mut QSoundDsp, cmd: u8, val: u16| {
        let [hi, lo] = val.to_be_bytes();
        dsp.write_data_hi(hi);
        dsp.write_data_lo(lo);
        dsp.write_command(cmd);
    };

    // Configure PCM Ch 0 panned HARD LEFT (`0x0110`), looping 0x0100..0x01FF
    write_q(&mut dsp, 0x00, 0x8000);
    write_q(&mut dsp, 0x01, 0x0100);
    write_q(&mut dsp, 0x05, 0x01FF);
    write_q(&mut dsp, 0x04, 0x0100);
    write_q(&mut dsp, 0x02, 0x1000); // 1.0x pitch
    write_q(&mut dsp, 0x80, 0x0110); // Far left
    write_q(&mut dsp, 0xBA, 0x3000); // Echo send
    write_q(&mut dsp, 0x06, 0x3000); // Volume

    let mut energy_l = 0.0f32;
    let mut energy_r = 0.0f32;
    for _ in 0..256 {
        let (l, r) = dsp.step_sample(&rom);
        assert!(l.is_finite() && r.is_finite());
        assert!((-1.0..=1.0).contains(&l) && (-1.0..=1.0).contains(&r));
        energy_l += l * l;
        energy_r += r * r;
    }
    assert!(energy_l > 0.01, "expected audible QSound PCM left energy");
    assert!(
        energy_l > energy_r * 4.0,
        "hard-left spatial pan should strongly favor left ({energy_l} vs {energy_r})"
    );

    // Silence dry PCM input and verify echo tail persists when echo_enabled=true, vanishes when false.
    write_q(&mut dsp, 0x06, 0x0000);
    write_q(&mut dsp, 0xD9, 0x0040); // Short 64-sample echo delay
                                     // Prime echo with another burst then mute
    write_q(&mut dsp, 0x06, 0x3000);
    for _ in 0..128 {
        let _ = dsp.step_sample(&rom);
    }
    write_q(&mut dsp, 0x06, 0x0000);
    let mut echo_tail = 0.0f32;
    for _ in 0..128 {
        let (l, r) = dsp.step_sample(&rom);
        echo_tail += l.abs() + r.abs();
    }
    assert!(
        echo_tail > 0.01,
        "echo delay line should produce audible tail"
    );

    dsp.set_echo_enabled(false);
    let mut dry_after_disable = 0.0f32;
    for _ in 0..64 {
        let (l, r) = dsp.step_sample(&rom);
        dry_after_disable += l.abs() + r.abs();
    }
    assert!(
        dry_after_disable < 0.001,
        "disabling qsound_echo must silence echo tail cleanly"
    );

    // Verify 3-channel ADPCM playback on Ch 0
    write_q(&mut dsp, 0xD0, 0x8000);
    write_q(&mut dsp, 0xCA, 0x0400);
    write_q(&mut dsp, 0xCD, 0x04FF);
    write_q(&mut dsp, 0xD3, 0x3000);
    write_q(&mut dsp, 0x90, 0x0120); // Center
    write_q(&mut dsp, 0xD6, 0x0001); // Key-on
    assert_ne!(dsp.active_channel_mask() & (1 << 16), 0);
    let mut adpcm_energy = 0.0f32;
    for _ in 0..128 {
        let (l, r) = dsp.step_sample(&rom);
        adpcm_energy += l.abs() + r.abs();
    }
    assert!(
        adpcm_energy > 0.01,
        "QSound ADPCM channel 0 must produce audio"
    );
}

#[test]
fn cps1_audio_uses_datasheet_oki_pin7_high_and_ym2151() {
    let audio = CpsAudio::new(CpsEffectiveBoard::Cps1, true);
    assert_eq!(audio.oki.clock_hz(), OKIM6295_CPS1_CLOCK_HZ);
    assert_eq!(audio.oki.pin7(), OkiPin7::High);
    assert_eq!(audio.oki.clocks_per_sample(), 132);
    assert!((audio.oki.sample_rate_hz() - 7575.7575).abs() < 0.01);
}

#[test]
fn smoke_rom_exercises_all_three_boards_ppu_audio_eeprom_and_4p_inputs() {
    for board in [
        CpsEffectiveBoard::Cps1,
        CpsEffectiveBoard::Cps1Qsound,
        CpsEffectiveBoard::Cps2,
    ] {
        let mut machine = CpsMachine::with_config(CpsConfig {
            board: match board {
                CpsEffectiveBoard::Cps1 => CpsBoardProfile::Cps1,
                CpsEffectiveBoard::Cps1Qsound => CpsBoardProfile::Cps1Qsound,
                CpsEffectiveBoard::Cps2 => CpsBoardProfile::Cps2,
            },
            players: 4,
            region: CpsRegion::Jp,
            ..CpsConfig::default()
        });
        let rom = build_synthetic_smoke_rom_for_board(board);
        machine.load_rom_bytes(&rom).unwrap();
        assert_eq!(machine.effective_board(), board);

        let mut fb = OwnedFramebuffer::new_single(CPS_DISPLAY_MAX_WIDTH, CPS_DISPLAY_MAX_HEIGHT);
        let mut audio_buf = vec![0.0f32; 8192];
        let mut input = InputFrame::neutral();
        // Press P1 Right + LP + LK, P2 Down, P3 Left, P4 Up + Start
        input.set_button(
            0,
            cps_button_bits::RIGHT | cps_button_bits::LP | cps_button_bits::LK,
            true,
        );
        input.set_button(1, cps_button_bits::DOWN, true);
        input.set_button(2, cps_button_bits::LEFT, true);
        input.set_button(3, cps_button_bits::UP | cps_button_bits::START, true);

        let mut total_audio_energy = 0.0f32;
        for _ in 0..6 {
            fb.begin_frame();
            let mut audio_sink = SliceAudioSink::new(&mut audio_buf, 48_000, 0.5);
            let mut ctx = FrameContext::new(&input, &mut fb, &mut audio_sink);
            let stats = machine.run_frame(&mut ctx).unwrap();
            assert!(stats.cycles_executed > 0);
            assert!(stats.audio_frames_produced > 600);
            let written = audio_sink.written_samples();
            for &s in &audio_buf[..written] {
                assert!(s.is_finite());
                total_audio_energy += s.abs();
            }
        }

        // Verify VBlank ran on every frame
        assert_eq!(read_wram_u16(&machine, smoke_addrs::WRAM_FRAME_COUNTER), 6);

        // Verify CPS-2 Raster IRQ fired mid-frame ONLY on Cps2!
        let raster_cnt = read_wram_u16(&machine, smoke_addrs::WRAM_RASTER_COUNTER);
        if board == CpsEffectiveBoard::Cps2 {
            assert!(
                raster_cnt >= 5,
                "CPS-2 scanline raster IRQ0 must fire each frame (got {raster_cnt})"
            );
        } else {
            assert_eq!(raster_cnt, 0);
        }

        // Verify 93C46 Serial EEPROM cold-boot EWEN -> WRITE -> READ round-trip!
        assert_eq!(
            read_wram_u16(&machine, smoke_addrs::WRAM_EEPROM_READBACK),
            smoke_addrs::EEPROM_MAGIC_WORD
        );
        assert_eq!(
            machine.bus().eeprom.read_word(0),
            smoke_addrs::EEPROM_MAGIC_WORD
        );

        // Verify P1..P4 sprite movement & kick harness / region polling!
        assert_eq!(
            read_wram_u16(&machine, smoke_addrs::WRAM_P1_X),
            64 + 144 + 12
        );
        assert_eq!(
            read_wram_u16(&machine, smoke_addrs::WRAM_P2_Y),
            16 + 96 + 12
        );
        assert_eq!(
            read_wram_u16(&machine, smoke_addrs::WRAM_P3_X),
            64 + 96 - 12
        );
        assert_eq!(
            read_wram_u16(&machine, smoke_addrs::WRAM_P4_Y),
            16 + 136 - 12
        );
        assert_eq!(read_wram_u8(&machine, smoke_addrs::WRAM_KICK_12) & 0x01, 0); // P1 LK active-LOW
        assert_eq!(
            read_wram_u8(&machine, smoke_addrs::WRAM_REGION_CODE),
            CpsRegion::Jp.hardware_code()
        );

        // Verify Z80 sound CPU ran and generated real audible stereo output!
        assert!(
            machine.z80().cycles > 10_000,
            "Z80 sound CPU must execute on {board:?}"
        );
        assert!(
            total_audio_energy > 1.0,
            "expected audible audio output on {board:?} (energy={total_audio_energy})"
        );

        // Verify non-trivial multicolored framebuffer output (384×224)
        let meta = fb.meta(0).unwrap();
        assert_eq!(meta.width, CPS_DISPLAY_WIDTH);
        assert_eq!(meta.height, CPS_DISPLAY_HEIGHT);
        let pixels = fb.buffer(0).unwrap();
        let mut distinct = Vec::new();
        for px in pixels[..(384 * 224 * 4)].chunks_exact(4) {
            let v = u32::from_le_bytes([px[0], px[1], px[2], px[3]]);
            if !distinct.contains(&v) {
                distinct.push(v);
                if distinct.len() >= 10 {
                    break;
                }
            }
        }
        assert!(
            distinct.len() >= 6,
            "expected rich multi-layer PPU output on {board:?}, got {} distinct colors",
            distinct.len()
        );
    }
}

#[test]
fn tate_vertical_rotation_90_and_270_pixels_and_controls() {
    let mut normal = CpsMachine::new();
    let mut cw = CpsMachine::with_config(CpsConfig {
        rotation: CpsRotation::TateCw,
        tate_rotate_controls: true,
        ..CpsConfig::default()
    });
    let mut ccw = CpsMachine::with_config(CpsConfig {
        rotation: CpsRotation::TateCcw,
        tate_rotate_controls: true,
        ..CpsConfig::default()
    });

    let mut fb_norm = OwnedFramebuffer::new_single(384, 384);
    let mut fb_cw = OwnedFramebuffer::new_single(384, 384);
    let mut fb_ccw = OwnedFramebuffer::new_single(384, 384);
    let mut null_audio = NullAudioSink::new();
    let neutral = InputFrame::neutral();

    for _ in 0..3 {
        fb_norm.begin_frame();
        normal
            .run_frame(&mut FrameContext::new(
                &neutral,
                &mut fb_norm,
                &mut null_audio,
            ))
            .unwrap();
        fb_cw.begin_frame();
        cw.run_frame(&mut FrameContext::new(
            &neutral,
            &mut fb_cw,
            &mut null_audio,
        ))
        .unwrap();
        fb_ccw.begin_frame();
        ccw.run_frame(&mut FrameContext::new(
            &neutral,
            &mut fb_ccw,
            &mut null_audio,
        ))
        .unwrap();
    }

    assert_eq!(fb_norm.meta(0).unwrap().width, CPS_DISPLAY_WIDTH);
    assert_eq!(fb_norm.meta(0).unwrap().height, CPS_DISPLAY_HEIGHT);
    assert_eq!(fb_cw.meta(0).unwrap().width, CPS_TATE_DISPLAY_WIDTH);
    assert_eq!(fb_cw.meta(0).unwrap().height, CPS_TATE_DISPLAY_HEIGHT);
    assert_eq!(fb_ccw.meta(0).unwrap().width, CPS_TATE_DISPLAY_WIDTH);
    assert_eq!(fb_ccw.meta(0).unwrap().height, CPS_TATE_DISPLAY_HEIGHT);

    // Check exact pixel coordinate mapping between landscape 384x224 and TATE CW/CCW 224x384!
    let px_at = |fb: &OwnedFramebuffer, w: usize, x: usize, y: usize| -> [u8; 4] {
        let buf = fb.buffer(0).unwrap();
        let off = (y * w + x) * 4;
        [buf[off], buf[off + 1], buf[off + 2], buf[off + 3]]
    };

    for &(sx, sy) in &[
        (0usize, 0usize),
        (383, 0),
        (0, 223),
        (383, 223),
        (150, 100),
        (200, 12),
    ] {
        let expected = px_at(&fb_norm, 384, sx, sy);
        // CW 90°: (sx, sy) -> (dx = 223 - sy, dy = sx)
        assert_eq!(px_at(&fb_cw, 224, 223 - sy, sx), expected);
        // CCW 270°: (sx, sy) -> (dx = sy, dy = 383 - sx)
        assert_eq!(px_at(&fb_ccw, 224, sy, 383 - sx), expected);
    }

    // Verify automatic TATE D-pad rotation inside run_frame:
    // On TateCw, pressing screen UP maps to hardware LEFT -> decrements P1 X!
    let p1_x_before = read_wram_u16(&cw, smoke_addrs::WRAM_P1_X);
    let mut up_input = InputFrame::neutral();
    up_input.set_button(0, cps_button_bits::UP, true);
    fb_cw.begin_frame();
    cw.run_frame(&mut FrameContext::new(
        &up_input,
        &mut fb_cw,
        &mut null_audio,
    ))
    .unwrap();
    assert_eq!(read_wram_u16(&cw, smoke_addrs::WRAM_P1_X), p1_x_before - 2);

    // On TateCcw, pressing screen UP maps to hardware RIGHT -> increments P1 X!
    let p1_x_before_ccw = read_wram_u16(&ccw, smoke_addrs::WRAM_P1_X);
    fb_ccw.begin_frame();
    ccw.run_frame(&mut FrameContext::new(
        &up_input,
        &mut fb_ccw,
        &mut null_audio,
    ))
    .unwrap();
    assert_eq!(
        read_wram_u16(&ccw, smoke_addrs::WRAM_P1_X),
        p1_x_before_ccw + 2
    );
}

#[test]
fn cps_priority_mask_promotes_masked_scroll_pixels_above_sprites() {
    let mut machine = CpsMachine::new();
    let mut fb = OwnedFramebuffer::new_single(384, 384);
    let mut audio = NullAudioSink::new();
    let neutral = InputFrame::neutral();

    // Run 2 frames so cold boot sets up palette, tiles, and VBlank snapshots objects.
    for _ in 0..2 {
        fb.begin_frame();
        machine
            .run_frame(&mut FrameContext::new(&neutral, &mut fb, &mut audio))
            .unwrap();
    }

    // Place Sprite 0 (`2x2`, solid fill) directly overlapping Scroll 1 row 1 (y = 8..15)
    // and set layer order so Scroll 1 is BEHIND Objects (`[3, 2, 1, 0]` -> `0x393E`),
    // while `priority_mask[0] = 0x0004` promotes Scroll 1 color 2 ABOVE Objects!
    machine.bus_mut().ppu.layer_ctrl = 0x393E; // Scroll 3, Scroll 2, Scroll 1, Objects
    machine.bus_mut().ppu.priority_mask[0] = 0x0004; // Color 2 promoted above Objects
    machine.bus_mut().ppu.cpsa[6] = 0; // Scroll 1 X = 0
    machine.bus_mut().ppu.cpsa[7] = 0; // Scroll 1 Y = 0
                                       // Put Sprite 0 at screen (0, 8) -> raw (64, 24) directly on top of Scroll 1 row 1!
    let snap = &mut machine.bus_mut().ppu.cps1_obj_snapshot;
    snap[0..2].copy_from_slice(&64u16.to_be_bytes());
    snap[2..4].copy_from_slice(&24u16.to_be_bytes());
    snap[4..6].copy_from_slice(&16u16.to_be_bytes());
    snap[6..8].copy_from_slice(&0x0000u16.to_be_bytes());
    snap[8..16].copy_from_slice(&[0, 0, 0, 0, 0, 0, 0xFF, 0x00]);

    // Render scanline 8 (top border of Scroll 1 tile 1, which is all color 2 = 0xFFF0 yellow!)
    let gfx = machine.bus().rom.gfx_rom.clone();
    machine.bus_mut().ppu.render_scanline(8, &gfx, true);
    let expected_s1_color2 = cps_color_to_rgba_u32(0xFFF0);
    assert_eq!(
        machine.bus().ppu.framebuffer[8 * 384 + 2],
        expected_s1_color2,
        "priority_mask[0] bit 2 must promote Scroll 1 color 2 above Object sprite"
    );

    // Clear priority_mask[0] -> now Object sprite (border color 5 = 0xFFF2) wins at (2, 8)!
    machine.bus_mut().ppu.priority_mask[0] = 0x0000;
    machine.bus_mut().ppu.render_scanline(8, &gfx, true);
    let expected_obj_border = cps_color_to_rgba_u32(0xFFF2);
    assert_eq!(
        machine.bus().ppu.framebuffer[8 * 384 + 2],
        expected_obj_border,
        "without priority mask, Object sprite must draw above Scroll 1"
    );
}

#[test]
fn savestate_split_run_determinism_and_dirty_page_rewind_roundtrip() {
    let mut m_continuous = CpsMachine::new();
    let mut m_split = CpsMachine::new();

    let mut fb_cont = OwnedFramebuffer::new_single(384, 384);
    let mut fb_split = OwnedFramebuffer::new_single(384, 384);
    let mut audio_cont = vec![0.0f32; 8192];
    let mut audio_split = vec![0.0f32; 8192];

    let mut inp = InputFrame::neutral();
    inp.set_button(0, cps_button_bits::RIGHT, true);

    // Advance 5 frames on both
    for _ in 0..5 {
        fb_cont.begin_frame();
        let mut a1 = SliceAudioSink::new(&mut audio_cont, 48_000, 0.5);
        m_continuous
            .run_frame(&mut FrameContext::new(&inp, &mut fb_cont, &mut a1))
            .unwrap();

        fb_split.begin_frame();
        let mut a2 = SliceAudioSink::new(&mut audio_split, 48_000, 0.5);
        m_split
            .run_frame(&mut FrameContext::new(&inp, &mut fb_split, &mut a2))
            .unwrap();
    }

    // Save compact guest-only WMLT state (verify zero ROM bytes bloated into it!)
    let wmlt = save_machine_state(&m_split, CPS_SCHEMA_VERSION, true).unwrap();
    assert!(
        wmlt.len() < 48 * 1024,
        "compressed guest-only WMLT state should be compact (< 48 KiB, got {} B)",
        wmlt.len()
    );
    let (hdr, _reader) = decode_wmlt(
        &wmlt,
        Some(SystemId::Cps),
        Some((CPS_SCHEMA_VERSION, SchemaPolicy::StrictExact)),
        Some(m_split.media_fingerprint()),
    )
    .unwrap();
    assert_eq!(hdr.system_id, SystemId::Cps);
    assert_eq!(hdr.system_schema_version, CPS_SCHEMA_VERSION);

    // Load into a fresh instance and run 5 more frames -> pixels & audio must match BIT-EXACT!
    let mut m_loaded = CpsMachine::new();
    load_machine_state(
        &mut m_loaded,
        &wmlt,
        CPS_SCHEMA_VERSION,
        SchemaPolicy::StrictExact,
        true,
    )
    .unwrap();

    inp.set_button(0, cps_button_bits::DOWN | cps_button_bits::HP, true);
    for _ in 0..5 {
        fb_cont.begin_frame();
        let mut a1 = SliceAudioSink::new(&mut audio_cont, 48_000, 0.5);
        m_continuous
            .run_frame(&mut FrameContext::new(&inp, &mut fb_cont, &mut a1))
            .unwrap();
        let n1 = a1.written_samples();

        fb_split.begin_frame();
        let mut a2 = SliceAudioSink::new(&mut audio_split, 48_000, 0.5);
        m_loaded
            .run_frame(&mut FrameContext::new(&inp, &mut fb_split, &mut a2))
            .unwrap();
        let n2 = a2.written_samples();

        assert_eq!(n1, n2);
        assert_eq!(&audio_cont[..n1], &audio_split[..n2]);
        assert_eq!(fb_cont.buffer(0).unwrap(), fb_split.buffer(0).unwrap());
    }

    // Dirty-Page RewindBuffer round-trip (stride = 1)
    let mut rewind_machine = CpsMachine::new();
    let mut rewind = RewindBuffer::new(RewindConfig {
        enabled: true,
        stride: 1,
        max_bytes: 8 * 1024 * 1024,
        schema_version: CPS_SCHEMA_VERSION,
    });
    let mut r_fb = OwnedFramebuffer::new_single(384, 384);
    let mut r_audio = NullAudioSink::new();
    for frame in 1..=10u64 {
        let mut f_inp = InputFrame::neutral();
        if frame >= 4 {
            f_inp.set_button(0, cps_button_bits::RIGHT, true);
        }
        r_fb.begin_frame();
        rewind_machine
            .run_frame(&mut FrameContext::new(&f_inp, &mut r_fb, &mut r_audio))
            .unwrap();
        rewind
            .record_machine_frame(&mut rewind_machine, frame, f_inp)
            .unwrap();
    }
    assert_eq!(
        read_wram_u16(&rewind_machine, smoke_addrs::WRAM_FRAME_COUNTER),
        10
    );
    let landed = rewind
        .rewind_frames(4, &mut rewind_machine, &mut r_fb)
        .unwrap();
    assert_eq!(landed, 6);
    assert_eq!(
        read_wram_u16(&rewind_machine, smoke_addrs::WRAM_FRAME_COUNTER),
        6
    );
}

#[test]
fn cheats_debug_inspector_breakpoints_and_persistent_storage() {
    let mut m = CpsMachine::new();
    let mut fb = OwnedFramebuffer::new_single(384, 384);
    let mut audio = NullAudioSink::new();
    let neutral = InputFrame::neutral();

    // 1. CpsCheatDecoder + sync_cheats (68k WRAM big-endian U16 + Z80 RAM U8 + CoW ROM patch)
    let mut cheats = CheatEngine::new();
    cheats
        .parse_and_add(SystemId::Cps, "Lives", "FF0040:16:1234")
        .unwrap();
    cheats
        .parse_and_add(SystemId::Cps, "Z80Flag", "1:0010:8:7A")
        .unwrap();
    cheats
        .parse_and_add(SystemId::Cps, "RomPatch", "ROM:000010:AB")
        .unwrap();
    m.sync_cheats(cheats.table());

    assert_eq!(read_wram_u16(&m, 0x00FF_0040), 0x1234);
    assert_eq!(m.bus().z80_ram[0x10], 0x7A);
    assert_eq!(m.bus().rom.cow_page_count(), 1);
    assert_eq!(m.bus().rom.read_prog_u8(0x10), 0xAB);

    // 2. DebugInspector dual-CPU registers, disasm, 8 memory regions, video snapshot, breakpoints
    {
        let insp = m.inspector().expect("CpsMachine exposes DebugInspector");
        assert_eq!(insp.cpu_count(), 2);
        assert!(insp.read_registers(0).len() >= 20);
        assert!(insp.read_registers(1).len() >= 15);
        assert!(insp.write_register(0, "D0", 0xCAFE_BABE));
        assert!(insp.write_register(1, "BC", 0x1337));
        assert_eq!(insp.disassemble(0, 0x0200, 4).len(), 4);
        assert_eq!(insp.disassemble(1, 0x0000, 4).len(), 4);
        assert_eq!(insp.memory_regions().len(), 8);

        let mut buf = [0u8; 2];
        assert_eq!(insp.read_memory(0, 0x0040, &mut buf), 2);
        assert_eq!(buf, [0x12, 0x34]);
        assert_eq!(insp.write_memory(1, 0x0011, &[0x55]), 1);
        assert_eq!(insp.read_memory(1, 0x0011, &mut buf[..1]), 1);
        assert_eq!(buf[0], 0x55);

        let vsnap = insp.inspect_video_state();
        assert_eq!(vsnap.layers.len(), 5);
        assert!(vsnap.extra_registers.len() >= 20);
        assert_eq!(vsnap.tile_atlas_width, 128);
        assert_eq!(vsnap.tile_atlas_height, 128);

        let bp_id = insp.set_breakpoint(0, 0x000200, BreakpointKind::Execute);
        assert_eq!(insp.list_breakpoints().len(), 1);
        insp.clear_breakpoint(bp_id);
        assert!(insp.list_breakpoints().is_empty());
    }

    // 3. step_instruction with DebugProbe captures trace & memory accesses
    struct TestProbe {
        traces: Vec<CpuTraceRecord>,
        mem_events: usize,
    }
    impl DebugProbe for TestProbe {
        fn on_cpu_trace(&mut self, record: &CpuTraceRecord) {
            self.traces.push(*record);
        }
        fn on_memory_access(&mut self, _: u8, _: u32, _: u32, _: bool) {
            self.mem_events += 1;
        }
    }
    m.reset(ResetKind::Hard);
    let mut probe = TestProbe {
        traces: Vec::new(),
        mem_events: 0,
    };
    let st = m
        .step_instruction(
            &mut FrameContext::new(&neutral, &mut fb, &mut audio),
            Some(&mut probe),
        )
        .unwrap();
    assert_eq!(st.instructions_executed, 1);
    assert_eq!(probe.traces.len(), 1);
    assert!(probe.mem_events > 0);

    // 4. Persistent EEPROM mount_media(slot 1) + flush_persistent_storage + save/load_persistent_data
    let mut initial_eep = vec![0xFFu8; CPS_EEPROM_BYTES];
    initial_eep[4] = 0xDE;
    initial_eep[5] = 0xAD;
    m.mount_media(
        media_slots::EEPROM,
        Box::new(MemoryBlockStorage::new_writable(initial_eep)),
    )
    .unwrap();
    assert_eq!(m.bus().eeprom.read_word(2), 0xDEAD);

    // Run 1 frame (cold boot writes word 0 = 0xC0DE, marking EEPROM dirty), then flush!
    let stats = m
        .run_frame(&mut FrameContext::new(&neutral, &mut fb, &mut audio))
        .unwrap();
    assert!(stats.persistent_dirty);
    let saved = m.save_persistent_data();
    assert_eq!(saved.len(), CPS_EEPROM_BYTES);
    assert_eq!(&saved[0..2], &smoke_addrs::EEPROM_MAGIC_WORD.to_be_bytes());
    assert_eq!(&saved[4..6], &[0xDE, 0xAD]);
    m.flush_persistent_storage().unwrap();
    assert!(!m.bus().eeprom.dirty);

    let mut m2 = CpsMachine::new();
    m2.load_persistent_data(&saved).unwrap();
    assert_eq!(m2.bus().eeprom.read_word(2), 0xDEAD);
}

#[cfg(feature = "wasm")]
#[test]
fn wasm_abi_bridge_exposes_all_web_loader_methods() {
    use crate::smoke_rom::build_synthetic_smoke_rom;
    use crate::WasmulatorCps;

    let mut core = WasmulatorCps::new();
    assert!(core.descriptor_json().contains("Capcom CPS-1 / CPS-2"));
    assert_eq!(core.input_buffer_len(), 128);
    assert_eq!(core.video_buffer_len(0), 384 * 384 * 4);

    core.set_cps_config("cps2", "tate-cw", true, 4, "jp", false, 0xFE, 0xFD, 0xFC);
    let opts = core.video_options_json();
    assert!(opts.contains("\"rotation\":\"tate-cw\""));
    assert!(opts.contains("\"tate_rotate_controls\":true"));
    assert!(opts.contains("\"qsound_echo\":false"));

    core.set_cps_board("cps1");
    core.set_cps_rotation("normal", true);
    core.set_cps_players(2);
    core.set_cps_region("us");
    core.set_cps_qsound_echo(true);
    core.set_cps_dips(0xFF, 0xFF, 0xFF);

    let smoke = build_synthetic_smoke_rom();
    core.mount_media(media_slots::ROMSET, &smoke, false)
        .unwrap();
    let audio_frames = core.run_frame(0.5, true).unwrap();
    assert!(audio_frames > 600);
    assert_eq!(core.video_width(0), 384);
    assert_eq!(core.video_height(0), 224);

    // TATE rotation changes reported video_width/video_height to 224x384 immediately on next frame.
    core.set_cps_rotation("tate-ccw", true);
    let _ = core.run_frame(0.5, true).unwrap();
    assert_eq!(core.video_width(0), 224);
    assert_eq!(core.video_height(0), 384);

    // Export persistent EEPROM via slot 1
    let eep = core.export_media(media_slots::EEPROM);
    assert_eq!(eep.len(), CPS_EEPROM_BYTES);
    assert_eq!(&eep[0..2], &smoke_addrs::EEPROM_MAGIC_WORD.to_be_bytes());

    // SaveState round-trip through WasmulatorCps
    let state = core.save_state(true).unwrap();
    core.load_state(&state, true).unwrap();
}

#[test]
fn ppu_scroll2_rowscroll_object_grouping_flip_starfield_and_cps2_raster_split() {
    use wasmulator_cpu_m68k::BusM68k;

    // 1. Verify CPS-2 mid-frame raster IRQ0 splits top vs bottom backdrop colors!
    let mut cps2 = CpsMachine::with_config(CpsConfig {
        board: CpsBoardProfile::Cps2,
        ..CpsConfig::default()
    });
    let rom2 = build_synthetic_smoke_rom_for_board(CpsEffectiveBoard::Cps2);
    cps2.load_rom_bytes(&rom2).unwrap();
    let mut fb = OwnedFramebuffer::new_single(384, 384);
    let mut audio = NullAudioSink::new();
    let neutral = InputFrame::neutral();
    for _ in 0..3 {
        fb.begin_frame();
        cps2.run_frame(&mut FrameContext::new(&neutral, &mut fb, &mut audio))
            .unwrap();
    }
    // Disable scroll/obj/starfield layers temporarily to inspect pure raster-split backdrop lines:
    // On line 40 (< 112), backdrop is sky `0xF125`; on line 180 (>= 112), IRQ0 switched it to `0xF831`!
    cps2.bus_mut().ppu.layer_mask.scroll1 = false;
    cps2.bus_mut().ppu.layer_mask.scroll2 = false;
    cps2.bus_mut().ppu.layer_mask.scroll3 = false;
    cps2.bus_mut().ppu.layer_mask.objects = false;
    cps2.bus_mut().ppu.layer_mask.starfield = false;
    fb.begin_frame();
    cps2.run_frame(&mut FrameContext::new(&neutral, &mut fb, &mut audio))
        .unwrap();
    assert_eq!(
        cps2.bus().ppu.framebuffer[40 * 384 + 10],
        cps_color_to_rgba_u32(0xF125),
        "top half above CPS-2 IRQ0 line 112 must use top sky color"
    );
    assert_eq!(
        cps2.bus().ppu.framebuffer[180 * 384 + 10],
        cps_color_to_rgba_u32(0xF831),
        "bottom half at/below CPS-2 IRQ0 line 112 must reflect raster IRQ color split"
    );

    // 2. Verify CPS-2 Banked Object RAM ($708000) isolation across FRG $400000 bank 0 vs bank 1
    cps2.bus_mut().write16(0x0040_0000, 0);
    cps2.bus_mut().write16(0x0070_8000, 0x1111);
    cps2.bus_mut().write16(0x0040_0000, 1);
    cps2.bus_mut().write16(0x0070_8000, 0x2222);
    assert_eq!(cps2.bus_mut().read16(0x0070_8000), 0x2222);
    cps2.bus_mut().write16(0x0040_0000, 0);
    assert_eq!(cps2.bus_mut().read16(0x0070_8000), 0x1111);

    // 3. Verify CPS-B 16x16 hardware unsigned multiplier (`$800140/$800142` -> `$800144/$800146`)
    cps2.bus_mut().write16(0x0080_0140, 1000);
    cps2.bus_mut().write16(0x0080_0142, 2000);
    let lo = cps2.bus_mut().read16(0x0080_0144);
    let hi = cps2.bus_mut().read16(0x0080_0146);
    assert_eq!((u32::from(hi) << 16) | u32::from(lo), 2_000_000);

    // 4. Verify CPS-1 2x2 grouped Object rendering & H/V flip swaps quadrant colors cleanly!
    let mut cps1 = CpsMachine::new();
    for _ in 0..2 {
        fb.begin_frame();
        cps1.run_frame(&mut FrameContext::new(&neutral, &mut fb, &mut audio))
            .unwrap();
    }
    let gfx = cps1.bus().rom.gfx_rom.clone();
    cps1.bus_mut().ppu.layer_mask.scroll1 = false;
    cps1.bus_mut().ppu.layer_mask.scroll2 = false;
    cps1.bus_mut().ppu.layer_mask.scroll3 = false;
    cps1.bus_mut().ppu.layer_mask.starfield = false;
    cps1.bus_mut().ppu.layer_mask.objects = true;
    // Place 2x2 sprite block (codes 16=col1, 17=col2, 32=col3, 33=col4) at screen (16, 16) -> raw (80, 32)
    let set_obj = |m: &mut CpsMachine, attr: u16| {
        let s = &mut m.bus_mut().ppu.cps1_obj_snapshot;
        s[0..2].copy_from_slice(&80u16.to_be_bytes());
        s[2..4].copy_from_slice(&32u16.to_be_bytes());
        s[4..6].copy_from_slice(&16u16.to_be_bytes());
        s[6..8].copy_from_slice(&attr.to_be_bytes());
        s[8..16].copy_from_slice(&[0, 0, 0, 0, 0, 0, 0xFF, 0x00]);
    };
    set_obj(&mut cps1, 0x1100); // 2x2 normal
    cps1.bus_mut().ppu.render_scanline(20, &gfx, true);
    cps1.bus_mut().ppu.render_scanline(36, &gfx, true);
    let c1 = cps_color_to_rgba_u32(0xFF33);
    let c2 = cps_color_to_rgba_u32(0xF3F3);
    let c3 = cps_color_to_rgba_u32(0xF39F);
    let c4 = cps_color_to_rgba_u32(0xFF3F);
    assert_eq!(cps1.bus().ppu.framebuffer[20 * 384 + 20], c1); // top-left = tile 16
    assert_eq!(cps1.bus().ppu.framebuffer[20 * 384 + 36], c2); // top-right = tile 17
    assert_eq!(cps1.bus().ppu.framebuffer[36 * 384 + 20], c3); // bottom-left = tile 32
    assert_eq!(cps1.bus().ppu.framebuffer[36 * 384 + 36], c4); // bottom-right = tile 33

    // H-flip + V-flip (`0x1160`): reverses both X and Y quadrants!
    set_obj(&mut cps1, 0x1160);
    cps1.bus_mut().ppu.render_scanline(20, &gfx, true);
    cps1.bus_mut().ppu.render_scanline(36, &gfx, true);
    assert_eq!(cps1.bus().ppu.framebuffer[20 * 384 + 20], c4);
    assert_eq!(cps1.bus().ppu.framebuffer[20 * 384 + 36], c3);
    assert_eq!(cps1.bus().ppu.framebuffer[36 * 384 + 20], c2);
    assert_eq!(cps1.bus().ppu.framebuffer[36 * 384 + 36], c1);

    // 5. Verify Scroll 2 per-scanline Rowscroll produces distinct horizontal shifts per line!
    cps1.bus_mut().ppu.layer_mask.objects = false;
    cps1.bus_mut().ppu.layer_mask.scroll2 = true;
    cps1.bus_mut().ppu.cpsa[8] = 0; // scroll2_x = 0
    cps1.bus_mut().ppu.cpsa[9] = 0; // scroll2_y = 0
    cps1.bus_mut().ppu.cpsa[16] = 0; // rowscroll_start = 0
    cps1.bus_mut().ppu.cpsa[17] = 1; // Rowscroll ON
                                     // Write delta 0 for line 144 (row 9 of Scroll 2) and delta +4 for line 145
    cps1.bus_mut().write16(0x0090_2000 + 144 * 2, 0);
    cps1.bus_mut().write16(0x0090_2000 + 145 * 2, 4);
    cps1.bus_mut().ppu.render_scanline(144, &gfx, true);
    cps1.bus_mut().ppu.render_scanline(145, &gfx, true);
    let line144: Vec<u32> = cps1.bus().ppu.framebuffer[144 * 384..144 * 384 + 32].to_vec();
    let line145: Vec<u32> = cps1.bus().ppu.framebuffer[145 * 384..145 * 384 + 32].to_vec();
    assert_ne!(
        line144, line145,
        "Rowscroll delta +4 must shift scanline 145 horizontally"
    );
    assert_eq!(&line144[4..20], &line145[0..16]);

    // 6. Verify 12-bit RGB444 + 4-bit brightness attenuation LUT
    assert_eq!(
        cps_color_to_rgba_u32(0x0FFF),
        u32::from_le_bytes([0, 0, 0, 255])
    );
    assert_eq!(
        cps_color_to_rgba_u32(0xFFFF),
        u32::from_le_bytes([255, 255, 255, 255])
    );
    let dim = cps_color_to_rgba_u32(0x4F00).to_le_bytes()[0];
    let mid = cps_color_to_rgba_u32(0x8F00).to_le_bytes()[0];
    let full = cps_color_to_rgba_u32(0xFF00).to_le_bytes()[0];
    assert!(dim > 0 && dim < mid && mid < full && full == 255);
}

#[test]
fn dips_2p_4p_gating_nvram_16bit_and_z80_banking_work_cleanly() {
    use wasmulator_cpu_m68k::BusM68k;

    let mut m = CpsMachine::with_config(CpsConfig {
        players: 2,
        dip_a: 0xA5,
        dip_b: 0x5A,
        dip_c: 0xC3,
        ..CpsConfig::default()
    });
    assert_eq!(m.bus_mut().read8(0x0080_001A), 0xA5);
    assert_eq!(m.bus_mut().read8(0x0080_001C), 0x5A);
    assert_eq!(m.bus_mut().read8(0x0080_001E), 0xC3);

    // 2P mode masks P3/P4 inputs to idle (0xFF); 4P mode exposes P3/P4 buttons!
    let mut inp = InputFrame::neutral();
    inp.set_button(2, cps_button_bits::RIGHT | cps_button_bits::LP, true);
    inp.set_button(3, cps_button_bits::UP | cps_button_bits::COIN, true);
    let cfg2 = m.config();
    m.bus_mut().input.latch_input(&inp, cfg2);
    assert_eq!(m.bus_mut().read8(0x0080_0178), 0xFF);
    assert_eq!(m.bus_mut().read8(0x0080_017A), 0xFF);

    m.set_players(4);
    let cfg4 = m.config();
    m.bus_mut().input.latch_input(&inp, cfg4);
    assert_eq!(m.bus_mut().read8(0x0080_0178) & 0x11, 0x00); // P3 Right + LP active-LOW
    assert_eq!(m.bus_mut().read8(0x0080_017A) & 0x08, 0x00); // P4 Up active-LOW
    assert_eq!(m.bus_mut().read8(0x0080_017C) & 0x80, 0x00); // P4 Coin active-LOW

    // 16-bit Board NVRAM read/write at $660000..$661FFE
    m.bus_mut().write16(0x0066_0010, 0xABCD);
    assert_eq!(m.bus_mut().read16(0x0066_0010), 0xABCD);
    assert!(m.bus().eeprom.nvram_used);
    assert_eq!(
        m.save_persistent_data().len(),
        CPS_EEPROM_BYTES + CPS_BOARD_NVRAM_BYTES
    );

    // Z80 ROM banking (`$8000..$BFFF` 16 KiB banked window via `$F004`)
    let mut z80_rom = vec![0u8; 64 * 1024];
    z80_rom[0x4000] = 0x11; // Bank 1 byte 0
    z80_rom[0x8000] = 0x22; // Bank 2 byte 0
    m.bus_mut().rom.z80_rom = z80_rom;
    m.bus_mut().z80_write_mem(0xF004, 1);
    assert_eq!(m.bus_mut().z80_read_mem(0x8000), 0x11);
    m.bus_mut().z80_write_mem(0xF004, 2);
    assert_eq!(m.bus_mut().z80_read_mem(0x8000), 0x22);
}
