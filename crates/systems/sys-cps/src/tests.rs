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
    encode_cps_planar_span, interleave_gfx_64_word, interleave_m68k_even_odd,
    normalize_cps_m68k_endianness, unshuffle_cps2_gfx, CpsBundlePartKind, CpsMediaSourceKind,
    CpsRomSet, CPS_FLAG_ENCRYPTED, CPS_FLAG_NO_BYTESWAP, MAGIC_CPS1, MAGIC_CPS2, MAGIC_CPSQ,
};
use crate::ppu::{cps_color_to_rgba_u32, CPS_PALETTE_ENTRIES};
use crate::profile::{
    cps_button_bits, media_slots, CpsBoardProfile, CpsConfig, CpsEffectiveBoard, CpsRegion,
    CpsRotation, CPS_DISPLAY_HEIGHT, CPS_DISPLAY_MAX_HEIGHT, CPS_DISPLAY_MAX_WIDTH,
    CPS_DISPLAY_WIDTH, CPS_TATE_DISPLAY_HEIGHT, CPS_TATE_DISPLAY_WIDTH,
};
use crate::qsound::{QSoundDsp, QSOUND_ECHO_DELAY_BASE_OFFSET, QSOUND_STATUS_READY};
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

    // 5. Unsupported ZIP compression method (e.g. method 14 LZMA) rejected cleanly with UnsupportedFormat;
    //    encrypted DEFLATE (gp_flags bit 0) rejected with EncryptedMediaUnsupported.
    let lzma_zip = pack_store_zip(&[("game.p1", &[0u8; 32], 0, 14)]);
    assert!(matches!(
        CpsRomSet::from_bytes(&lzma_zip),
        Err(CoreError::UnsupportedFormat(_))
    ));
    let enc_deflate_zip = pack_store_zip(&[("game.p1", &[0u8; 32], 0x0001, 8)]);
    assert!(matches!(
        CpsRomSet::from_bytes(&enc_deflate_zip),
        Err(CoreError::EncryptedMediaUnsupported(_))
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
    // Authentic QSound maps Ch 0 bank to `0x78` (`(15 << 3) + 0`)!
    write_q(&mut dsp, 0x78, 0x8000);
    write_q(&mut dsp, 0x01, 0x0100);
    write_q(&mut dsp, 0x05, 0x01FF);
    write_q(&mut dsp, 0x04, 0x0100);
    write_q(&mut dsp, 0x02, 0x1000); // 1.0x pitch
    write_q(&mut dsp, 0x80, 0x0110); // Far left
    write_q(&mut dsp, 0xBA, 0x3000); // Echo send
    write_q(&mut dsp, 0x93, 0x2400); // Echo feedback (0 by default on reset!)
    write_q(&mut dsp, 0xD9, QSOUND_ECHO_DELAY_BASE_OFFSET + 64); // 64-sample echo delay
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

    // Verify 3-channel ADPCM playback on Ch 0 (authentic stride-4: CA=start, CB=end, CC=bank, CD=vol)
    write_q(&mut dsp, 0xCA, 0x0400);
    write_q(&mut dsp, 0xCB, 0x04FF);
    write_q(&mut dsp, 0xCC, 0x8000);
    write_q(&mut dsp, 0xCD, 0x3000);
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

    // Place Sprite 0 (`1x1`, solid fill) directly overlapping Scroll 1 tile row 3 (visible y = 8..15)
    // and set authentic back-to-front layer order `[3, 2, 1, 0]` (`(3<<6)|(2<<8)|(1<<10)|(0<<12)|0x3E = 0x06FE`)
    // so Scroll 1 is BEHIND Objects while `priority_mask[0] = 0x0004` promotes Scroll 1 color 2 ABOVE Objects!
    machine.bus_mut().ppu.layer_ctrl = 0x06FE; // Back->Front: Scroll 3, Scroll 2, Scroll 1, Objects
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

    // 2. Verify CPS-2 Banked Object RAM ($708000 vs $70A000) isolation across authentic FRG $40000E bank 0 vs bank 1
    cps2.bus_mut().write16(0x0040_000E, 0);
    cps2.bus_mut().write16(0x0070_8000, 0x1111);
    cps2.bus_mut().write16(0x0070_A000, 0x3333);
    cps2.bus_mut().write16(0x0040_000E, 1);
    assert_eq!(cps2.bus_mut().read16(0x0070_8000), 0x3333);
    assert_eq!(cps2.bus_mut().read16(0x0070_A000), 0x1111);
    cps2.bus_mut().write16(0x0070_8000, 0x2222);
    assert_eq!(cps2.bus_mut().read16(0x0070_8000), 0x2222);
    cps2.bus_mut().write16(0x0040_000E, 0);
    assert_eq!(cps2.bus_mut().read16(0x0070_8000), 0x1111);
    assert_eq!(cps2.bus_mut().read16(0x0070_A000), 0x2222);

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

    // 5. Verify Scroll 2 per-scanline Rowscroll (+16 hardware Y index) produces distinct horizontal shifts per line!
    cps1.bus_mut().ppu.layer_mask.objects = false;
    cps1.bus_mut().ppu.layer_mask.scroll2 = true;
    cps1.bus_mut().ppu.cpsa[8] = 0; // scroll2_x = 0
    cps1.bus_mut().ppu.cpsa[9] = 0; // scroll2_y = 0
    cps1.bus_mut().ppu.cpsa[16] = 0; // rowscroll_start = 0
    cps1.bus_mut().ppu.cpsa[17] = 1; // Rowscroll ON
                                     // Visible scanlines 144/145 index hardware rowscroll entries `144+16=160` and `145+16=161`!
    cps1.bus_mut().write16(0x0090_2000 + (144 + 16) * 2, 0);
    cps1.bus_mut().write16(0x0090_2000 + (145 + 16) * 2, 4);
    cps1.bus_mut().ppu.render_scanline(144, &gfx, true);
    cps1.bus_mut().ppu.render_scanline(145, &gfx, true);
    let line144: Vec<u32> = cps1.bus().ppu.framebuffer[144 * 384..144 * 384 + 32].to_vec();
    let line145: Vec<u32> = cps1.bus().ppu.framebuffer[145 * 384..145 * 384 + 32].to_vec();
    assert_ne!(
        line144, line145,
        "Rowscroll delta +4 must shift scanline 145 horizontally"
    );
    assert_eq!(&line144[4..20], &line145[0..16]);

    // 6. Verify authentic CPS-1/2 12-bit RGB444 + 4-bit brightness DAC curve (`bright = 0x0F + (b << 1)`)
    assert_eq!(
        cps_color_to_rgba_u32(0x0000),
        u32::from_le_bytes([0, 0, 0, 255])
    );
    assert_eq!(
        cps_color_to_rgba_u32(0x0FFF),
        u32::from_le_bytes([85, 85, 85, 255])
    );
    assert_eq!(
        cps_color_to_rgba_u32(0xFFFF),
        u32::from_le_bytes([255, 255, 255, 255])
    );
    let dim0 = cps_color_to_rgba_u32(0x0F00).to_le_bytes()[0];
    let dim4 = cps_color_to_rgba_u32(0x4F00).to_le_bytes()[0];
    let mid = cps_color_to_rgba_u32(0x8F00).to_le_bytes()[0];
    let full = cps_color_to_rgba_u32(0xFF00).to_le_bytes()[0];
    assert!(dim0 == 85 && dim0 < dim4 && dim4 < mid && mid < full && full == 255);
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

    // Z80 ROM banking (`$8000..$BFFF` 16 KiB banked window via `$F004`):
    // Authentic CPS-1 / QSound / CPS-2 hardware maps Bank 0 at ROM offset `0x8000`!
    let mut z80_rom = vec![0u8; 96 * 1024];
    z80_rom[0x0000] = 0xAA; // Fixed window byte 0
    z80_rom[0x8000] = 0x00; // Bank 0 byte 0
    z80_rom[0xC000] = 0x11; // Bank 1 byte 0
    z80_rom[0x10000] = 0x22; // Bank 2 byte 0
    m.bus_mut().rom.z80_rom = z80_rom;
    assert_eq!(m.bus_mut().z80_read_mem(0x0000), 0xAA);
    m.bus_mut().z80_write_mem(0xF004, 0);
    assert_eq!(m.bus_mut().z80_read_mem(0x8000), 0x00);
    m.bus_mut().z80_write_mem(0xF004, 1);
    assert_eq!(m.bus_mut().z80_read_mem(0x8000), 0x11);
    m.bus_mut().z80_write_mem(0xF004, 2);
    assert_eq!(m.bus_mut().z80_read_mem(0x8000), 0x22);
}

// =============================================================================
// Phase 17 Real-Hardware Regression Tests (Every P0, P1, P2, P3, & #574 Fix)
// =============================================================================

/// Packs a ZIP with optional Data Descriptor Bit 3 (LFH `comp_size = 0`, real size in CD)
/// and optional raw DEFLATE (`method = 8`) via `miniz_oxide::deflate::compress_to_vec`.
fn pack_real_zip(entries: &[(&str, &[u8], u16, bool, bool)]) -> Vec<u8> {
    // tuple: (name, uncompressed_data, extra_gp_flags, use_deflate, use_data_descriptor_bit3)
    let mut out = Vec::new();
    let mut meta = Vec::new();
    for &(name, raw, extra_flags, use_deflate, bit3) in entries {
        let lfh_off = out.len() as u32;
        let nb = name.as_bytes();
        let (method, payload): (u16, Vec<u8>) = if use_deflate {
            (8, miniz_oxide::deflate::compress_to_vec(raw, 6))
        } else {
            (0, raw.to_vec())
        };
        let gp_flags = extra_flags | if bit3 { 0x0008 } else { 0 };
        let lfh_comp = if bit3 { 0u32 } else { payload.len() as u32 };
        let lfh_uncomp = if bit3 { 0u32 } else { raw.len() as u32 };

        out.extend_from_slice(&0x0403_4B50u32.to_le_bytes());
        out.extend_from_slice(&20u16.to_le_bytes());
        out.extend_from_slice(&gp_flags.to_le_bytes());
        out.extend_from_slice(&method.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&lfh_comp.to_le_bytes());
        out.extend_from_slice(&lfh_uncomp.to_le_bytes());
        out.extend_from_slice(&(nb.len() as u16).to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(nb);
        out.extend_from_slice(&payload);
        if bit3 {
            // Standard PKZIP Data Descriptor (`PK\x07\x08` + crc + comp_size + uncomp_size)
            out.extend_from_slice(&0x0807_4B50u32.to_le_bytes());
            out.extend_from_slice(&0u32.to_le_bytes());
            out.extend_from_slice(&(payload.len() as u32).to_le_bytes());
            out.extend_from_slice(&(raw.len() as u32).to_le_bytes());
        }
        meta.push((
            name,
            gp_flags,
            method,
            payload.len() as u32,
            raw.len() as u32,
            lfh_off,
        ));
    }
    let cd_offset = out.len() as u32;
    let mut cd_size = 0u32;
    for &(name, gp_flags, method, comp_sz, uncomp_sz, lfh_off) in &meta {
        let nb = name.as_bytes();
        out.extend_from_slice(&0x0201_4B50u32.to_le_bytes());
        out.extend_from_slice(&20u16.to_le_bytes());
        out.extend_from_slice(&20u16.to_le_bytes());
        out.extend_from_slice(&gp_flags.to_le_bytes());
        out.extend_from_slice(&method.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&comp_sz.to_le_bytes());
        out.extend_from_slice(&uncomp_sz.to_le_bytes());
        out.extend_from_slice(&(nb.len() as u16).to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&lfh_off.to_le_bytes());
        out.extend_from_slice(nb);
        cd_size += 46 + nb.len() as u32;
    }
    out.extend_from_slice(&0x0605_4B50u32.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&(meta.len() as u16).to_le_bytes());
    out.extend_from_slice(&(meta.len() as u16).to_le_bytes());
    out.extend_from_slice(&cd_size.to_le_bytes());
    out.extend_from_slice(&cd_offset.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out
}

/// Helper building packed 4bpp GFX ROM where tile `code` is solid `color` (for 8x8/16x16/32x32 tests).
fn make_solid_gfx_rom(bytes: usize, tile_stride: usize, entries: &[(usize, u8)]) -> Vec<u8> {
    let mut gfx = vec![0xFFu8; bytes]; // color 15 = transparent
    for &(code, color) in entries {
        let packed = (color << 4) | (color & 0x0F);
        let base = code * tile_stride;
        gfx[base..base + tile_stride].fill(packed);
    }
    gfx
}

#[test]
fn ppu_p0_1_p0_2_layer_ctrl_order_and_64x16_viewport_alignment() {
    use crate::ppu::CpsPpu;
    let mut ppu = CpsPpu::new(CpsEffectiveBoard::Cps1);

    // Base registers: Obj=$900000, S1=$908000, S2=$90C000, S3=$910000, Pal=$904000
    ppu.write_cpsa_u16(0x00, 0x9000);
    ppu.write_cpsa_u16(0x02, 0x9080);
    ppu.write_cpsa_u16(0x04, 0x90C0);
    ppu.write_cpsa_u16(0x06, 0x9100);

    // Distinct colors on Page 0 (Obj=red), Page 1 (S1=green), Page 2 (S2=blue), Page 3 (S3=yellow)
    let c_obj = 0xFF00u16;
    let c_s1 = 0xF0F0u16;
    let c_s2 = 0xF00Fu16;
    let c_s3 = 0xFFF0u16;
    ppu.write_gfx_u16(0x4000 + 2, c_obj); // Page 0 color 1
    ppu.write_gfx_u16(0x4400 + 2, c_s1); // Page 1 color 1
    ppu.write_gfx_u16(0x4800 + 2, c_s2); // Page 2 color 1
    ppu.write_gfx_u16(0x4C00 + 2, c_s3); // Page 3 color 1
    ppu.write_cpsb_u16(0x30, 0x003F);
    ppu.write_cpsa_u16(0x0A, 0x9040); // Palette DMA into CRAM

    // Solid color 1 tiles at code 1 for 8x8 (64B), 16x16 (128B), 32x32 (512B)
    let mut gfx = vec![0xFFu8; 4096];
    gfx[64..128].fill(0x11); // S1 tile 1
    gfx[128..256].fill(0x11); // S2/Obj tile 1
    gfx[512..1024].fill(0x11); // S3 tile 1

    // Place tiles ONLY at the exact hardware viewport origin (+64 X, +16 Y):
    // S1 (8x8): tx = 64/8 = 8, ty = 16/8 = 2
    ppu.write_gfx_u16(0x8000 + (((8 << 6) | 2) << 2), 1);
    // S2 (16x16): tx = 64/16 = 4, ty = 16/16 = 1
    ppu.write_gfx_u16(0xC000 + (((4 << 6) | 1) << 2), 1);
    // S3 (32x32): tx = 64/32 = 2, ty = 16/32 = 0 (y=16..31 inside row 0!)
    ppu.write_gfx_u16(0x10000 + ((2 << 6) << 2), 1);

    // Place Sprite 0 at hardware origin (64, 16) -> visible screen (0, 0)
    ppu.cps1_obj_snapshot[0..2].copy_from_slice(&64u16.to_be_bytes());
    ppu.cps1_obj_snapshot[2..4].copy_from_slice(&16u16.to_be_bytes());
    ppu.cps1_obj_snapshot[4..6].copy_from_slice(&1u16.to_be_bytes());
    ppu.cps1_obj_snapshot[6..8].copy_from_slice(&0x0000u16.to_be_bytes());
    ppu.cps1_obj_snapshot[8..16].copy_from_slice(&[0, 0, 0, 0, 0, 0, 0xFF, 0x00]);

    // Canonical Capcom `0x12CE` = back->front [S3(3), S2(2), Obj(0), S1(1)] -> S1 MUST be frontmost!
    ppu.write_cpsb_u16(0x26, 0x12CE);
    ppu.render_scanline(0, &gfx, true);
    assert_eq!(ppu.framebuffer[0], cps_color_to_rgba_u32(c_s1));

    // Disable S1 (`0x12CC`) -> Obj MUST win over S2 & S3!
    ppu.write_cpsb_u16(0x26, 0x12CC);
    ppu.render_scanline(0, &gfx, true);
    assert_eq!(ppu.framebuffer[0], cps_color_to_rgba_u32(c_obj));

    // Disable S1 & Obj -> S2 MUST win over S3!
    ppu.layer_mask.objects = false;
    ppu.render_scanline(0, &gfx, true);
    assert_eq!(ppu.framebuffer[0], cps_color_to_rgba_u32(c_s2));

    // Put S3 FRONTMOST: l0=1(S1), l1=0(Obj), l2=2(S2), l3=3(S3) -> (1<<6)|(0<<8)|(2<<10)|(3<<12)|0x0E = 0x384E
    ppu.layer_mask.objects = true;
    ppu.write_cpsb_u16(0x26, 0x384E);
    ppu.render_scanline(0, &gfx, true);
    assert_eq!(ppu.framebuffer[0], cps_color_to_rgba_u32(c_s3));

    // Verify (sx=0, y=0) does NOT sample tile (0,0) (scroll map at (0,0) is empty/transparent)
    ppu.write_gfx_u16(0x8000, 1); // S1 tile (0,0)
    ppu.write_gfx_u16(0x8000 + (((8 << 6) | 2) << 2), 0); // clear tile (8,2)
    ppu.layer_mask.objects = false;
    ppu.layer_mask.scroll2 = false;
    ppu.layer_mask.scroll3 = false;
    ppu.write_cpsb_u16(0x26, 0x12CE);
    ppu.render_scanline(0, &gfx, true);
    assert_eq!(
        ppu.framebuffer[0],
        cps_color_to_rgba_u32(0x0000),
        "Scroll 1 tile (0,0) must be outside visible +64/+16 viewport when scroll=0"
    );
}

#[test]
fn ppu_p0_3_cps2_frg_raster_irqs_obj_bits_terminator_and_bank_buffering() {
    use crate::ppu::CpsPpu;
    let mut ppu = CpsPpu::new(CpsEffectiveBoard::Cps2);

    // 1. Authentic FRG offsets: $400004=CPS2_OBJ_PRI, $400008=XOFFS, $40000A=YOFFS, $40000E=obj_bank
    ppu.write_frg_u16(0x04, 0x1350);
    ppu.write_frg_u16(0x08, 0x0040);
    ppu.write_frg_u16(0x0A, 0x0100); // 10-bit Y bias = 256!
    ppu.write_frg_u16(0x0E, 0x0001);
    assert_eq!(ppu.read_frg_u16(0x04), 0x1350);
    assert_eq!(ppu.cps2_layer_pri, 0x1350);
    assert_eq!(ppu.read_frg_u16(0x08), 0x0040);
    assert_eq!(ppu.read_frg_u16(0x0A), 0x0100);
    assert_eq!(ppu.read_frg_u16(0x0E), 0x0001);
    assert_eq!(ppu.obj_bank, 1);

    // 2. CPS-2 Scanline Raster IRQs in CPS-B $80014E/$800150/$800152 vs hardware scanlines 16..240
    ppu.write_cpsb_u16(0x0E, 50); // IRQ0 at hardware line 50 (visible y=34)
    ppu.write_cpsb_u16(0x10, 240); // IRQ1 at hardware VBlank line 240
    ppu.write_cpsb_u16(0x12, 0x0010); // IRQ0 auto-reload ON, IRQ1 one-shot!
    ppu.begin_scanline(49);
    assert_eq!(ppu.irq_level(), 0);
    ppu.begin_scanline(50);
    assert_eq!(ppu.irq_level(), 4, "IRQ0 must raise 68k IPL4 on hw_line 50");
    assert_eq!(ppu.irq_status & 1, 1);
    ppu.ack_irq(4);
    assert_eq!(ppu.irq_level(), 0);

    // Hardware line 240 raises BOTH VBlank (IPL2) and IRQ1 (IPL4 -> higher priority wins first!)
    ppu.begin_scanline(240);
    assert_eq!(ppu.irq_level(), 4);
    ppu.ack_irq(4);
    assert_eq!(
        ppu.irq_level(),
        2,
        "VBlank IPL2 must remain pending after IPL4 ack"
    );
    ppu.ack_irq(2);
    assert_eq!(ppu.irq_level(), 0);

    // Next frame: IRQ0 (auto-reload bit 4=1) fires again; IRQ1 (bit 5=0 one-shot) does NOT!
    ppu.begin_scanline(50);
    assert_eq!(ppu.irq_level(), 4);
    ppu.ack_irq(4);
    ppu.begin_scanline(240);
    assert_eq!(
        ppu.irq_level(),
        2,
        "one-shot IRQ1 must not re-fire without reload"
    );
    ppu.ack_irq(2);

    // Disable scroll layers while testing pure CPS-2 Object priority/code_hi/10-bit Y/terminator/banking.
    ppu.layer_mask.scroll1 = false;
    ppu.layer_mask.scroll2 = false;
    ppu.layer_mask.scroll3 = false;

    // 3. CPS-2 Object bits: pri in raw_x>>13, code_hi = (raw_y & 0x6000)<<3, 10-bit Y,
    //    attr=0x8000 (1x9 sprite) NOT terminated, raw_y bit 15 terminates, & opposite-bank buffering!
    // Build GFX ROM with > 0x10000 tiles? Use wrap-free small proof with tile_count = 0x10002 (8 MiB? No, keep tiny!).
    // With tile_count = 0x10003? Too big for debug test; test code_hi modulo distinct from code_lo!
    // With 3 tiles (`3 * 128 = 384 B`): `0x10000 % 3 == 1`, whereas `0x00000 % 3 == 0`!
    // So `code_lo = 0` + `code_hi = 1 << 16` (`raw_y |= 0x2000`) selects tile 1 (color 2), NOT tile 0 (color 1)!
    let gfx = make_solid_gfx_rom(3 * 128, 128, &[(0, 1), (1, 2), (2, 3)]);
    ppu.write_gfx_u16(0x4000 + 2, 0xFF00); // color 1 = red
    ppu.write_gfx_u16(0x4000 + 4, 0xF0F0); // color 2 = green
    ppu.write_gfx_u16(0x4000 + 6, 0xF00F); // color 3 = blue
    ppu.write_cpsb_u16(0x30, 0x0001);
    ppu.write_cpsa_u16(0x0A, 0x9040);

    // Write sprites into CPU bank (`$708000`, physical bank 1 since obj_bank=1):
    // Sprite 0: x = 64 | (pri=4 << 13 = 0x8000), y = 266 (10-bit! y - 256 = +10) | (code_hi=1 << 13 = 0x2000),
    //           code_lo = 0 -> full code = 0x10000 -> tile 1 (green), attr = 0x8000 (valid 1x9 sprite!)
    let write_obj = |ppu: &mut CpsPpu, idx: usize, rx: u16, ry: u16, code: u16, attr: u16| {
        let off = idx * 8;
        let bytes = [
            rx.to_be_bytes(),
            ry.to_be_bytes(),
            code.to_be_bytes(),
            attr.to_be_bytes(),
        ];
        for (w, b) in bytes.iter().enumerate() {
            ppu.write_cps2_obj_u8(off + w * 2, b[0]);
            ppu.write_cps2_obj_u8(off + w * 2 + 1, b[1]);
        }
    };
    write_obj(&mut ppu, 0, 64 | (4 << 13), 266 | 0x2000, 0, 0x8000);
    // Sprite 1: x = 64 | (pri=2 << 13 = 0x4000), y = 266 (same screen pos!), code = 2 (blue), attr = 0
    // Because Sprite 0 has pri=4 > Sprite 1 pri=2, Sprite 0 MUST draw ON TOP of Sprite 1!
    write_obj(&mut ppu, 1, 64 | (2 << 13), 266, 2, 0x0000);
    // Terminator via Word 1 bit 15 (`raw_y = 0x8000`)!
    write_obj(&mut ppu, 2, 0, 0x8000, 0, 0x0000);
    // Sprite 3 after terminator (must NEVER draw!)
    write_obj(&mut ppu, 3, 64 | (7 << 13), 266, 0, 0x0000);

    // Before flipping obj_bank, opposite bank (bank 0) is empty -> rendering yields black!
    ppu.begin_scanline(16);
    ppu.render_scanline(10, &gfx, true);
    assert_eq!(
        ppu.framebuffer[10 * 384],
        cps_color_to_rgba_u32(0x0000),
        "unflipped CPU bank must not tear into PPU output"
    );

    // Flip obj_bank (1 -> 0) and start active frame (`hw_line = 16`) -> PPU snapshots bank 1!
    ppu.write_frg_u16(0x0E, 0);
    ppu.begin_scanline(16);
    ppu.render_scanline(10, &gfx, true);
    assert_eq!(
        ppu.framebuffer[10 * 384],
        cps_color_to_rgba_u32(0xF0F0),
        "CPS-2 pri in raw_x>>13, code_hi in raw_y&0x6000, 10-bit Y, attr=0x8000 1x9 sprite, and raw_y&0x8000 terminator must all work"
    );
    // Also check bottom tile of 1x9 sprite (y = 10 + 8*16 = 138) is drawn (proving attr=0x8000 did NOT terminate!)
    ppu.render_scanline(138, &gfx, true);
    assert_ne!(ppu.framebuffer[138 * 384], cps_color_to_rgba_u32(0x0000));
}

#[test]
fn ppu_p0_4_palette_contiguous_dma_zero_ctrl_and_cram_savestate() {
    use crate::ppu::CpsPpu;
    let mut ppu = CpsPpu::new(CpsEffectiveBoard::Cps1);

    // Step 1: Populate all 6 pages with initial marker colors into CRAM.
    for page in 0..6usize {
        ppu.write_gfx_u16(0x4000 + page * 1024, 0xF111 + page as u16);
    }
    ppu.write_cpsb_u16(0x30, 0x003F);
    ppu.write_cpsa_u16(0x0A, 0x9040);
    assert_eq!(ppu.cram[0], 0xF111);
    assert_eq!(ppu.cram[512], 0xF112); // Page 1 entry 0
    assert_eq!(ppu.cram[1024], 0xF113); // Page 2 entry 0

    // Step 2: Set `palette_ctrl = 0x0005` (pages 0 & 2 ONLY; page 1 skipped!).
    // Write 2 contiguous 512-word pages at $906000:
    //   source page 0 (`$906000`) = 0xFAAA -> goes to CRAM Page 0!
    //   source page 1 (`$906400`) = 0xFBBB -> goes CONTIGUOUSLY to CRAM Page 2 (NOT $906800)!
    ppu.write_gfx_u16(0x6000, 0xFAAA);
    ppu.write_gfx_u16(0x6400, 0xFBBB);
    ppu.write_gfx_u16(0x6800, 0xFCCC);
    ppu.write_cpsb_u16(0x30, 0x0005);
    ppu.write_cpsa_u16(0x0A, 0x9060);
    assert_eq!(ppu.cram[0], 0xFAAA, "enabled Page 0 copies source block 0");
    assert_eq!(
        ppu.cram[512], 0xF112,
        "disabled Page 1 preserves previous CRAM"
    );
    assert_eq!(
        ppu.cram[1024], 0xFBBB,
        "enabled Page 2 must copy contiguous source block 1 ($906400), NOT $906800"
    );

    // Step 3: Set `palette_ctrl = 0x0000` and overwrite GFX RAM -> CRAM must remain untouched!
    ppu.write_gfx_u16(0x6000, 0xF999);
    ppu.write_cpsb_u16(0x30, 0x0000);
    ppu.write_cpsa_u16(0x0A, 0x9060);
    ppu.begin_scanline(240); // VBlank DMA with palette_ctrl == 0
    assert_eq!(
        ppu.cram[0], 0xFAAA,
        "palette_ctrl == 0 must not overwrite CRAM"
    );

    // Step 4: SaveState / LoadState round-trip preserves CRAM verbatim even with zeroed GFX RAM!
    let snap = ppu.save_state();
    assert_eq!(snap.cram.len(), CPS_PALETTE_ENTRIES);
    let mut ppu2 = CpsPpu::new(CpsEffectiveBoard::Cps1);
    ppu2.load_state(&snap);
    assert_eq!(ppu2.cram[0], 0xFAAA);
    assert_eq!(ppu2.cram[512], 0xF112);
    assert_eq!(ppu2.cram[1024], 0xFBBB);
    assert_eq!(
        ppu2.palette_rgba_snapshot()[0],
        cps_color_to_rgba_u32(0xFAAA)
    );
}

#[test]
fn bus_p0_5_p0_7_p2_4_big_endian_inputs_split_eeprom_f18000_z80_reset_and_mirror() {
    use wasmulator_cpu_m68k::BusM68k;

    let mut m = CpsMachine::with_config(CpsConfig {
        board: CpsBoardProfile::Cps2,
        players: 2,
        ..CpsConfig::default()
    });
    let mut inp = InputFrame::neutral();
    inp.set_button(
        0,
        cps_button_bits::RIGHT | cps_button_bits::LK | cps_button_bits::COIN,
        true,
    );
    inp.set_button(
        1,
        cps_button_bits::UP | cps_button_bits::HK | cps_button_bits::START,
        true,
    );
    let cfg = m.config();
    m.bus_mut().input.latch_input(&inp, cfg);

    // 1. P1 in ODD/LOW byte ($800001/$804001), P2 in EVEN/HIGH byte ($800000/$804000)!
    assert_eq!(
        m.bus_mut().read8(0x0080_0001) & 0x01,
        0,
        "P1 Right on odd $800001"
    );
    assert_eq!(
        m.bus_mut().read8(0x0080_0000) & 0x08,
        0,
        "P2 Up on even $800000"
    );
    assert_eq!(
        m.bus_mut().read8(0x0080_4001) & 0x01,
        0,
        "P1 Right on odd $804001"
    );
    assert_eq!(
        m.bus_mut().read8(0x0080_4000) & 0x08,
        0,
        "P2 Up on even $804000"
    );
    let in0 = m.bus_mut().read16(0x0080_4000);
    assert_eq!(in0 & 0x0001, 0, "IN0 low byte bit 0 = P1 Right");
    assert_eq!(in0 & 0x0800, 0, "IN0 high byte bit 11 = P2 Up");

    // 2. CPS-2 IN1 ($804010): P1 kicks in odd $804011 bits 0..2, P2 kicks in even $804010 bits 0..2 (word 8..10)
    assert_eq!(
        m.bus_mut().read8(0x0080_4011) & 0x01,
        0,
        "P1 LK on $804011 bit 0"
    );
    assert_eq!(
        m.bus_mut().read8(0x0080_4010) & 0x04,
        0,
        "P2 HK on $804010 bit 2"
    );
    // CPS-2 IN2 ($804020): System on odd $804021, EEPROM DO + idle volume bits on even $804020
    assert_eq!(
        m.bus_mut().read8(0x0080_4021) & 0x21,
        0,
        "Coin1 + Start2 on $804021"
    );
    assert_eq!(
        m.bus_mut().read8(0x0080_4020) & 0x18,
        0x18,
        "Volume Up/Down bits idle HIGH on $804020"
    );
    assert_eq!(
        m.bus_mut().read16(0x0080_4030),
        0xE021,
        "$804030 returns CPS-2 QSound volume/config"
    );

    // 3. Odd $804041 coin counter writes MUST NOT clobber active CPS-2 EEPROM transaction on even $804040!
    let send_cps2_bits = |m: &mut CpsMachine, val: u32, count: u8| {
        for i in (0..count).rev() {
            let bit = ((val >> i) & 1) != 0;
            let base = if bit { 0x50u8 } else { 0x40u8 }; // CS=0x40, DI=0x10
            m.bus_mut().write8(0x0080_4040, base);
            // Interleave an odd coin-counter write right in the middle of the bit!
            m.bus_mut().write8(0x0080_4041, 0x01);
            m.bus_mut().write8(0x0080_4040, base | 0x20); // CLK=0x20
            m.bus_mut().write8(0x0080_4041, 0x00);
            m.bus_mut().write8(0x0080_4040, base);
        }
    };
    m.bus_mut().write8(0x0080_4040, 0x00);
    send_cps2_bits(&mut m, 0b1_0011_0000, 9); // EWEN
    m.bus_mut().write8(0x0080_4040, 0x00);
    send_cps2_bits(&mut m, (0b1_0100_0101_u32 << 16) | 0x1337, 25); // WRITE word 5 = 0x1337
    m.bus_mut().write8(0x0080_4040, 0x00);
    assert_eq!(m.bus().eeprom.read_word(5), 0x1337);
    assert!(m.bus().input.coin_counter[0] > 0);

    // 4. CPS-1.5 QSound EEPROM ($F1C006/$F1C007: DI=0x01, CLK=0x40, CS=0x80) works via both write8 & write16!
    let send_qsound_bits_w16 = |m: &mut CpsMachine, val: u32, count: u8| {
        for i in (0..count).rev() {
            let bit = ((val >> i) & 1) != 0;
            let base = if bit { 0x0081u16 } else { 0x0080u16 };
            m.bus_mut().write16(0x00F1_C006, base);
            m.bus_mut().write16(0x00F1_C006, base | 0x0040);
            m.bus_mut().write16(0x00F1_C006, base);
        }
    };
    m.bus_mut().write16(0x00F1_C006, 0x0000);
    send_qsound_bits_w16(&mut m, (0b1_0100_0110_u32 << 16) | 0xCAFE, 25); // WRITE word 6 = 0xCAFE
    m.bus_mut().write16(0x00F1_C006, 0x0000);
    assert_eq!(m.bus().eeprom.read_word(6), 0xCAFE);

    // 5. CPS-1.5 QSound Shared RAM ($F18000..$F19FFF) & CPS-2 ($618000..$619FFF) even-byte isolation!
    m.bus_mut().write8(0x00F1_8001, 0x5A);
    m.bus_mut().write8(0x00F1_8000, 0xEE); // even write MUST be ignored!
    assert_eq!(m.bus_mut().read8(0x00F1_8000), 0xFF);
    assert_eq!(m.bus_mut().read8(0x00F1_8001), 0x5A);
    assert_eq!(m.bus_mut().read8(0x0061_8000), 0xFF);
    assert_eq!(m.bus_mut().read8(0x0061_8001), 0x5A);
    m.bus_mut().write8(0x0061_8000, 0x11); // even write MUST be ignored!
    assert_eq!(m.bus_mut().read8(0x0061_8001), 0x5A);

    // 6. 68k -> Z80 reset control writes ($619FFE, $F19FFE, $804040 bit 7, $F1C006 bit 1)
    assert!(!m.bus().z80_reset_held);
    m.bus_mut().write8(0x0061_9FFE, 0x01);
    assert!(m.bus().z80_reset_held && m.bus().z80_reset_strobe);
    m.bus_mut().z80_reset_strobe = false;
    m.bus_mut().write8(0x0061_9FFE, 0x00);
    assert!(!m.bus().z80_reset_held && m.bus().z80_reset_strobe);
    m.bus_mut().z80_reset_strobe = false;
    m.bus_mut().write8(0x00F1_9FFE, 0x80);
    assert!(m.bus().z80_reset_held && m.bus().z80_reset_strobe);
    m.bus_mut().write8(0x0080_4040, 0x00); // clears Z80 reset
    assert!(!m.bus().z80_reset_held);
    m.bus_mut().write8(0x0080_4040, 0x80); // asserts Z80 reset via bit 7
    assert!(m.bus().z80_reset_held);
    m.bus_mut().write8(0x00F1_C006, 0x00); // releases via bit 1 == 0
    assert!(!m.bus().z80_reset_held);
    m.bus_mut().write8(0x00F1_C006, 0x02); // asserts via bit 1 == 1
    assert!(m.bus().z80_reset_held);

    // 7. CPS-1 Z80 RAM mirror ($D800..$DFFF mirrors $D000..$D7FF)
    let mut m1 = CpsMachine::new();
    m1.bus_mut().z80_write_mem(0xD123, 0x77);
    assert_eq!(m1.bus_mut().z80_read_mem(0xD923), 0x77);
    m1.bus_mut().z80_write_mem(0xDF00, 0x88);
    assert_eq!(m1.bus_mut().z80_read_mem(0xD700), 0x88);
}

#[test]
fn qsound_p0_8_9_10_p1_6_p3_2_hardware_protocol_and_independent_itd() {
    let mut dsp = QSoundDsp::new(true);
    let write_q = |dsp: &mut QSoundDsp, cmd: u8, val: u16| {
        let [hi, lo] = val.to_be_bytes();
        dsp.write_data_hi(hi);
        dsp.write_data_lo(lo);
        dsp.write_command(cmd);
    };

    // P1-6: Reset defaults must have zero echo feedback & zero per-channel echo send!
    assert_eq!(dsp.echo_feedback, 0);
    assert_eq!(dsp.echo_delay, 0);
    for ch in &dsp.pcm {
        assert_eq!(ch.echo_send, 0);
    }

    // P1-6: 0xD9 subtracts DELAY_BASE_OFFSET = 0x0554
    write_q(&mut dsp, 0xD9, QSOUND_ECHO_DELAY_BASE_OFFSET + 123);
    assert_eq!(dsp.echo_delay, 123);
    write_q(&mut dsp, 0xD9, QSOUND_ECHO_DELAY_BASE_OFFSET);
    assert_eq!(dsp.echo_delay, 0);

    // P0-8: PCM bank register `(ch << 3) + 0` targets `pcm[(ch + 1) & 15].bank`!
    write_q(&mut dsp, 0x78, 0x8003); // ch 15 reg 0 -> pcm[0].bank = 3
    write_q(&mut dsp, 0x00, 0x8005); // ch 0 reg 0 -> pcm[1].bank = 5
    assert_eq!(dsp.pcm[0].bank, 3);
    assert_eq!(dsp.pcm[1].bank, 5);

    // P0-9: Reg 3 (`phase`) updates fractional Q12 without muting active voice on 0x0000; signed i16 vol inverts phase!
    let mut rom = vec![0u8; 4 * 65536];
    for i in 0..256usize {
        rom[3 * 65536 + 0x0100 + i] = 80u8; // positive constant in bank 3
    }
    write_q(&mut dsp, 0x01, 0x0100);
    write_q(&mut dsp, 0x05, 0x01FF);
    write_q(&mut dsp, 0x04, 0x0100);
    write_q(&mut dsp, 0x02, 0x1000);
    write_q(&mut dsp, 0x06, 0x2000); // positive +0x2000
    assert!(dsp.pcm[0].active);
    write_q(&mut dsp, 0x03, 0x0000); // phase = 0 MUST NOT mute active!
    assert!(dsp.pcm[0].active);
    write_q(&mut dsp, 0x03, 0x8000); // phase = 0x8000 -> frac = 0x800
    assert_eq!(dsp.pcm[0].pos_q12 & 0x0FFF, 0x0800);
    let (pos_l, _) = dsp.step_sample(&rom);
    assert!(pos_l > 0.1);

    // Negative signed i16 volume (`-0x2000` = `0xE000`) MUST invert phase!
    write_q(&mut dsp, 0x06, (-0x2000i16) as u16);
    assert_eq!(dsp.pcm[0].volume, -0x2000);
    assert!(dsp.pcm[0].active);
    let (neg_l, _) = dsp.step_sample(&rom);
    assert!(
        neg_l < -0.1,
        "negative signed QSound volume must invert phase ({neg_l})"
    );

    // P0-10: ADPCM `0xCA..=0xD5` stride-4 per channel
    for ch in 0..3u8 {
        let base = 0xCA + (ch << 2);
        write_q(&mut dsp, base, 0x1000 + u16::from(ch));
        write_q(&mut dsp, base + 1, 0x2000 + u16::from(ch));
        write_q(&mut dsp, base + 2, 0x8000 | (u16::from(ch) + 1));
        write_q(&mut dsp, base + 3, 0x1200 + u16::from(ch));
    }
    for ch in 0..3usize {
        assert_eq!(dsp.adpcm[ch].start_addr, 0x1000 + ch as u16);
        assert_eq!(dsp.adpcm[ch].end_addr, 0x2000 + ch as u16);
        assert_eq!(dsp.adpcm[ch].bank, ch as u16 + 1);
        assert_eq!(dsp.adpcm[ch].volume, 0x1200 + ch as u16);
    }

    // P3-2: Independent per-channel ITD (hard-panned Ch1 does NOT delay near-center Ch0 to 16 samples!)
    let mut dsp2 = QSoundDsp::new(false);
    let mut impulse_rom = vec![0u8; 65536];
    impulse_rom[0x0100] = 100u8; // Single impulse at 0x0100 for Ch0 (pan=14 -> right ITD = 2)
    impulse_rom[0x0200] = 100u8; // Single impulse at 0x0200 for Ch1 (pan=0  -> right ITD = 16)
    write_q(&mut dsp2, 0x78, 0x8000);
    write_q(&mut dsp2, 0x01, 0x0100);
    write_q(&mut dsp2, 0x05, 0x0101);
    write_q(&mut dsp2, 0x02, 0x1000);
    write_q(&mut dsp2, 0x80, 14); // near-center left: dr = 2
    write_q(&mut dsp2, 0x06, 0x3000);
    write_q(&mut dsp2, 0x00, 0x8000);
    write_q(&mut dsp2, 0x09, 0x0200);
    write_q(&mut dsp2, 0x0D, 0x0201);
    write_q(&mut dsp2, 0x0A, 0x1000);
    write_q(&mut dsp2, 0x81, 0); // hard left: dr = 16
    write_q(&mut dsp2, 0x0E, 0x3000);
    let mut right_trace = Vec::new();
    for _ in 0..20 {
        right_trace.push(dsp2.step_sample(&impulse_rom).1);
    }
    assert!(
        right_trace[2] > 0.05,
        "near-center Ch0 impulse must arrive on right ear at exact ITD=2 (got {:?})",
        &right_trace[0..6]
    );
    assert!(
        right_trace[16] > 0.005,
        "hard-left Ch1 impulse must arrive independently at exact ITD=16"
    );
}

#[test]
fn media_p0_11_p2_3_cd_deflate_zip_byteswap_interleave_unshuffle_and_classifier() {
    // 1. P2-3 Filename classifier ordering & MAME PCB sockets
    assert_eq!(
        classify_cps_bundle_entry("snd_oki.bin"),
        CpsBundlePartKind::SampleOkiQsound
    );
    assert_eq!(
        classify_cps_bundle_entry("cps2_qsound_prog.bin"),
        CpsBundlePartKind::Prog68k
    );
    assert_eq!(
        classify_cps_bundle_entry("qsound_z80.bin"),
        CpsBundlePartKind::Z80Sound
    );
    assert_eq!(
        classify_cps_bundle_entry("set.01"),
        CpsBundlePartKind::Z80Sound
    );
    assert_eq!(
        classify_cps_bundle_entry("set.03a"),
        CpsBundlePartKind::Prog68k
    );
    assert_eq!(
        classify_cps_bundle_entry("set.11m"),
        CpsBundlePartKind::SampleOkiQsound
    );
    assert_eq!(
        classify_cps_bundle_entry("set.13m"),
        CpsBundlePartKind::GfxTile
    );

    // 2. Central-Directory ZIP with Data Descriptor Bit 3 (LFH comp_size=0) AND DEFLATE (method=8)
    //    PLUS subdirectory `"sub/q1.bin"` triggering `hint_qsound`!
    //    PLUS 16-bit byte-swapped 68000 reset vector auto-normalization!
    let mut swapped_68k = vec![0u8; 64];
    // Big-endian SSP=0x00FF_FE00, PC=0x0000_0020 -> byte-swapped: FF 00 00 FE 00 00 20 00
    swapped_68k[0..8].copy_from_slice(&[0xFF, 0x00, 0x00, 0xFE, 0x00, 0x00, 0x20, 0x00]);
    let zip = pack_real_zip(&[
        ("sub/game-p01.bin", &swapped_68k, 0, true, true), // DEFLATE + Data Descriptor Bit 3!
        ("sub/q1.bin", &[0x55; 32], 0, false, true), // STORE + Data Descriptor Bit 3 + subdir q1!
        ("sub/z1.bin", &[0xC9; 16], 0, true, false), // DEFLATE Z80 ROM
    ]);
    let rom = CpsRomSet::from_bytes(&zip).unwrap();
    assert_eq!(rom.meta.detected_board, CpsEffectiveBoard::Cps1Qsound);
    assert_eq!(
        &rom.prog_rom[0..8],
        &[0x00, 0xFF, 0xFE, 0x00, 0x00, 0x00, 0x00, 0x20]
    );
    assert_eq!(rom.sample_rom, vec![0x55; 32]);
    assert_eq!(rom.z80_rom, vec![0xC9; 16]);

    // 3. Opt-out flag `CPS_FLAG_NO_BYTESWAP` leaves container P-ROM verbatim
    let mut c_no_swap = build_cps_container(
        CpsEffectiveBoard::Cps1,
        &swapped_68k,
        &[],
        &[],
        &[],
        0x21,
        false,
    );
    let fl = CPS_FLAG_NO_BYTESWAP.to_le_bytes();
    c_no_swap[6] = fl[0];
    c_no_swap[7] = fl[1];
    let parsed_noswap = CpsRomSet::from_bytes(&c_no_swap).unwrap();
    assert_eq!(&parsed_noswap.prog_rom[0..8], &swapped_68k[0..8]);

    // 4. Direct helper unit checks: even/odd 68k interleave, 4-way 64-bit GFX interleave, CPS-2 unshuffle
    assert_eq!(
        interleave_m68k_even_odd(&[0x11, 0x33], &[0x22, 0x44]),
        vec![0x11, 0x22, 0x33, 0x44]
    );
    assert_eq!(
        interleave_gfx_64_word([&[0, 1], &[2, 3], &[4, 5], &[6, 7]]),
        vec![0, 1, 2, 3, 4, 5, 6, 7]
    );
    let mut buf = Vec::new();
    for w in 0u64..8 {
        buf.extend_from_slice(&w.to_be_bytes());
    }
    unshuffle_cps2_gfx(&mut buf);
    let out_words: Vec<u64> = buf
        .chunks_exact(8)
        .map(|c| u64::from_be_bytes(c.try_into().unwrap()))
        .collect();
    assert_eq!(out_words, vec![0, 2, 4, 6, 1, 3, 5, 7]);

    // 5. Paired even/odd 68k ROMs + 4-chip CPS-2 PCB GFX ZIP bundle (`13m, 15m, 17m, 19m`)
    let mut even_p = vec![0u8; 32];
    let mut odd_p = vec![0u8; 32];
    even_p[0..4].copy_from_slice(&[0x00, 0xFE, 0x00, 0x00]);
    odd_p[0..4].copy_from_slice(&[0xFF, 0x00, 0x00, 0x10]);
    let cps2_zip = pack_real_zip(&[
        ("game_even.bin", &even_p, 0, true, false),
        ("game_odd.bin", &odd_p, 0, true, false),
        ("game.11m", &[0x77; 16], 0, true, false),
        ("game.13m", &[0xAA; 16], 0, true, false),
        ("game.15m", &[0xBB; 16], 0, true, false),
        ("game.17m", &[0xCC; 16], 0, true, false),
        ("game.19m", &[0xDD; 16], 0, true, false),
    ]);
    let cps2_rom = CpsRomSet::from_bytes(&cps2_zip).unwrap();
    assert_eq!(cps2_rom.meta.detected_board, CpsEffectiveBoard::Cps2);
    assert_eq!(
        &cps2_rom.prog_rom[0..8],
        &[0x00, 0xFF, 0xFE, 0x00, 0x00, 0x00, 0x00, 0x10]
    );
    assert_eq!(cps2_rom.gfx_rom.len(), 64);
    assert!(!normalize_cps_m68k_endianness(
        &mut cps2_rom.prog_rom.clone()
    ));
}

#[test]
fn machine_p1_1_p2_2_z80_dynamic_opm_irq_exact_250hz_qsound_and_cycle_debt() {
    let mut fb = OwnedFramebuffer::new_single(384, 384);
    let mut audio = NullAudioSink::new();
    let neutral = InputFrame::neutral();

    // 1. CPS-1 YM2151 Timer A IRQ dynamic clearing (must NOT double-fire inside the same scanline!)
    // Z80 program:
    //   $0000: DI; IM 1; LD SP, $D7FF; XOR A; LD ($D000), A;
    //          arm YM2151 Timer A = 0x3FF (fast period = 1024*64/3.58MHz? No: reg 0x10=0xFF, 0x11=0x03 -> period=1 sample!),
    //          reg 0x14 = 0x15 (Load A + IRQ Enable A + Reset Flag A); EI; HALT; JR -3
    //   $0038 (IM1 ISR):
    //          LD HL, $D000; INC (HL);
    //          LD A, $14; LD ($F000), A; LD A, $15; LD ($F001), A; // Reset IRQ flag A (clears OPM IRQ!)
    //          EI; RETI
    let mut z80_cps1 = vec![0u8; 256];
    let main_ops: &[u8] = &[
        0xF3, 0xED, 0x56, 0x31, 0xFF, 0xD7, 0xAF, 0x32, 0x00,
        0xD0, // DI; IM 1; LD SP,$D7FF; ($D000)=0
        0x3E, 0x10, 0x32, 0x00, 0xF0, 0x3E, 0xF0, 0x32, 0x01,
        0xF0, // OPM reg 0x10 = 0xF0 (CLKA1 -> ~64 samples)
        0x3E, 0x11, 0x32, 0x00, 0xF0, 0x3E, 0x00, 0x32, 0x01, 0xF0, // OPM reg 0x11 = 0x00
        0x3E, 0x14, 0x32, 0x00, 0xF0, 0x3E, 0x15, 0x32, 0x01,
        0xF0, // OPM reg 0x14 = Load A | IRQ En A | Reset A
        0xFB, 0x76, 0x18, 0xFD, // EI; HALT; JR -3
    ];
    z80_cps1[..main_ops.len()].copy_from_slice(main_ops);
    let isr_ops: &[u8] = &[
        0x21, 0x00, 0xD0, 0x34, // LD HL, $D000; INC (HL)
        0x3E, 0x14, 0x32, 0x00, 0xF0, // OPM reg 0x14
        0x3E, 0x15, 0x32, 0x01,
        0xF0, // Reset Timer A flag (drops opm_irq_active IMMEDIATELY!)
        0xFB, 0xED, 0x4D, // EI; RETI
    ];
    z80_cps1[0x38..0x38 + isr_ops.len()].copy_from_slice(isr_ops);

    let mut m1 = CpsMachine::new();
    m1.bus_mut().rom.z80_rom = z80_cps1;
    m1.reset(ResetKind::Hard);
    for _ in 0..2 {
        fb.begin_frame();
        m1.run_frame(&mut FrameContext::new(&neutral, &mut fb, &mut audio))
            .unwrap();
    }
    let opm_irqs = m1.bus().z80_ram[0];
    // Over 2 frames (~1876 OPM samples), Timer A period = 64 samples -> ~29 overflows (definitely NOT hundreds of double-fires!).
    assert!(
        (15..=45).contains(&opm_irqs),
        "YM2151 ISR must fire once per timer overflow without same-scanline double-firing (got {opm_irqs})"
    );

    // 2. CPS-2 exact 250 Hz QSound Z80 IRQ (`32_000` Z80 cycles) + Z80 cycle debt accuracy!
    // Z80 program at $0000: DI; IM 1; LD SP, $FFFF; XOR A; LD ($F000), A; EI; HALT; JR -3
    // ISR at $0038: LD HL, $F000; INC (HL); EI; RETI
    let mut z80_qs = vec![0u8; 256];
    let qs_main: &[u8] = &[
        0xF3, 0xED, 0x56, 0x31, 0xFF, 0xFF, 0xAF, 0x32, 0x00, 0xF0, 0xFB, 0x76, 0x18, 0xFD,
    ];
    z80_qs[..qs_main.len()].copy_from_slice(qs_main);
    z80_qs[0x38..0x38 + 7].copy_from_slice(&[0x21, 0x00, 0xF0, 0x34, 0xFB, 0xED, 0x4D]);

    let mut m2 = CpsMachine::with_config(CpsConfig {
        board: CpsBoardProfile::Cps2,
        ..CpsConfig::default()
    });
    m2.bus_mut().rom.z80_rom = z80_qs;
    m2.reset(ResetKind::Hard);
    for _ in 0..10 {
        fb.begin_frame();
        m2.run_frame(&mut FrameContext::new(&neutral, &mut fb, &mut audio))
            .unwrap();
    }
    // 10 frames on CPS-2: 10 * 262 * 512 = 1_341_440 Z80 cycles exact; 1_341_440 / 32_000 = 41.92 -> 41 or 42 IRQs!
    let qs_irqs = m2.bus().z80_ram[0];
    assert!(
        (41..=42).contains(&qs_irqs),
        "exact 250 Hz (32,000-cycle) edge-acknowledged QSound IRQ must fire 41..42 times in 10 frames (got {qs_irqs})"
    );
    // P2-2: Z80 cycle debt keeps exact cycle total within 1 instruction (< 20 cycles) of 1_341_440!
    let expected_z80 = 10u64 * 262 * 512;
    let diff = m2.z80().cycles.abs_diff(expected_z80);
    assert!(
        diff <= 24,
        "Z80 cycle debt must eliminate overshoot drift (got {}, expected {}, diff={diff})",
        m2.z80().cycles,
        expected_z80
    );
}

#[test]
fn ppu_p1_2_3_4_5_p2_1_6_sprites_alignment_wrap_himask_cpsb_and_flip() {
    use crate::ppu::CpsPpu;
    let mut ppu = CpsPpu::new(CpsEffectiveBoard::Cps1);

    // Palettes: Obj color 1=red, color 2=green; S1/S2/S3 distinct colors
    ppu.write_gfx_u16(0x4000 + 2, 0xFF00); // Obj 1 = red
    ppu.write_gfx_u16(0x4000 + 4, 0xF0F0); // Obj 2 = green
    ppu.write_gfx_u16(0x4400 + 2, 0xF00F); // S1 1 = blue
    ppu.write_gfx_u16(0x4800 + 2, 0xFFF0); // S2 1 = yellow
    ppu.write_gfx_u16(0x4C00 + 4, 0xF0FF); // S3 2 = cyan
    ppu.write_cpsb_u16(0x30, 0x003F);
    // P1-3: Dirty low bits in Palette base (0x9043 -> aligned down to 0x4000 = 0x400 boundary!)
    ppu.write_cpsa_u16(0x0A, 0x9043);
    assert_eq!(
        ppu.cram[1], 0xFF00,
        "Palette base must mask to 0x400 alignment"
    );

    let gfx = make_solid_gfx_rom(4096, 128, &[(1, 1), (2, 2), (3, 1), (4, 1), (5, 1), (6, 1)]);

    // P1-2: CPS-1 sprite overlap order `0..count` (Sprite 1 draws ON TOP of Sprite 0!)
    ppu.cps1_obj_snapshot[0..8].copy_from_slice(&[0, 64, 0, 16, 0, 1, 0, 0]); // Sprite 0: red
    ppu.cps1_obj_snapshot[8..16].copy_from_slice(&[0, 64, 0, 16, 0, 2, 0, 0]); // Sprite 1: green
    ppu.cps1_obj_snapshot[16..24].copy_from_slice(&[0, 0, 0, 0, 0, 0, 0xFF, 0]);
    ppu.layer_mask.scroll1 = false;
    ppu.layer_mask.scroll2 = false;
    ppu.layer_mask.scroll3 = false;
    ppu.render_scanline(0, &gfx, true);
    assert_eq!(
        ppu.framebuffer[0],
        cps_color_to_rgba_u32(0xF0F0),
        "higher sprite index (1) must draw on top of lower index (0)"
    );

    // P1-4: CPS-1 9-bit sprite X wrap (`raw_x = 0x1F8` -> hw_x = -8 -> x0 = -72; 6-tile=96px wide -> visible x = 0..23!)
    ppu.cps1_obj_snapshot[0..2].copy_from_slice(&0x01F8u16.to_be_bytes());
    ppu.cps1_obj_snapshot[2..4].copy_from_slice(&16u16.to_be_bytes());
    ppu.cps1_obj_snapshot[4..6].copy_from_slice(&1u16.to_be_bytes());
    ppu.cps1_obj_snapshot[6..8].copy_from_slice(&0x0500u16.to_be_bytes()); // w=6 tiles (96 px), h=1
    ppu.cps1_obj_snapshot[8..16].copy_from_slice(&[0, 0, 0, 0, 0, 0, 0xFF, 0]);
    ppu.render_scanline(0, &gfx, true);
    assert_eq!(
        ppu.framebuffer[0],
        cps_color_to_rgba_u32(0xFF00),
        "9-bit wrapped CPS-1 sprite at raw_x=0x1F8 must enter from LEFT edge (x=0)"
    );
    assert_eq!(
        ppu.framebuffer[383],
        cps_color_to_rgba_u32(0x0000),
        "wrapped sprite must NOT spawn at right edge"
    );

    // P1-5: `hi_mask_line` occlusion clear: Scroll 3 (promoted color 2) behind Scroll 2 (opaque non-promoted color 1)
    //       MUST NOT leak over Scroll 2 or Objects!
    let mut gfx_hi = vec![0xFFu8; 4096];
    gfx_hi[128..256].fill(0x11); // S2/Obj tile 1 = color 1
    gfx_hi[512..1024].fill(0x22); // S3 tile 1 = color 2
    ppu.write_cpsa_u16(0x04, 0x90C7); // P1-3: dirty low bits -> aligned to 0xC000 (0x4000 boundary!)
    ppu.write_cpsa_u16(0x06, 0x910F); // P1-3: dirty low bits -> aligned to 0x10000 (0x4000 boundary!)
    ppu.write_gfx_u16(0xC000 + (((4 << 6) | 1) << 2), 1); // S2 tile 1 at (64, 16)
    ppu.write_gfx_u16(0x10000 + ((2 << 6) << 2), 1); // S3 tile 1 at (64, 16)
    ppu.write_cpsb_u16(0x26, 0x12CE); // S3 -> S2 -> Obj -> S1
    ppu.write_cpsb_u16(0x28, 0x0004); // promote color 2 ONLY
    ppu.layer_mask.scroll2 = true;
    ppu.layer_mask.scroll3 = true;
    ppu.layer_mask.objects = true;
    // Sprite 0 at (64, 16) using color 1 (red)
    ppu.cps1_obj_snapshot[0..8].copy_from_slice(&[0, 64, 0, 16, 0, 1, 0, 0]);
    ppu.cps1_obj_snapshot[8..16].copy_from_slice(&[0, 0, 0, 0, 0, 0, 0xFF, 0]);
    ppu.render_scanline(0, &gfx_hi, true);
    assert_eq!(
        ppu.framebuffer[0],
        cps_color_to_rgba_u32(0xFF00),
        "opaque non-promoted Scroll 2 must clear Scroll 3's promoted hi_mask_line so Objects win"
    );

    // P2-6: `$800122` bit 15 `flip_screen` mirrors pixel (0, 0) -> (383, 223)!
    ppu.write_cpsa_u16(0x22, 0x8000);
    ppu.render_scanline(0, &gfx_hi, true);
    assert_eq!(
        ppu.framebuffer[223 * 384 + 383],
        cps_color_to_rgba_u32(0xFF00),
        "$800122 bit 15 flip_screen must mirror (0,0) to (383,223)"
    );

    // P2-1: CPS-B-21 ID offset at $800172 (0x32) + CPS-B-05 alternate offset table!
    ppu.cpsb_id = 0x0402;
    assert_eq!(
        ppu.read_cpsb_u16(0x32),
        0x0402,
        "CPS-B-21 ID lives at $800172 (0x32)"
    );
    ppu.cpsb_id = 0x0005; // CPS_B_05: layer_ctrl at 0x28, palette_ctrl at 0x32, id at 0x20
    ppu.write_cpsb_u16(0x28, 0x12CE);
    assert_eq!(ppu.layer_ctrl, 0x12CE);
    assert_eq!(ppu.read_cpsb_u16(0x20), 0x0005);

    // P1-5 (CPS-2): Tie-breaker between Scroll 1 & Scroll 2 at identical priority follows `layer_ctrl`!
    let mut ppu2 = CpsPpu::new(CpsEffectiveBoard::Cps2);
    ppu2.write_cpsa_u16(0x02, 0x9080);
    ppu2.write_cpsa_u16(0x04, 0x90C0);
    ppu2.write_gfx_u16(0x4400 + 2, 0xF00F); // S1 = blue
    ppu2.write_gfx_u16(0x4800 + 2, 0xFFF0); // S2 = yellow
    ppu2.write_cpsb_u16(0x30, 0x003F);
    ppu2.write_cpsa_u16(0x0A, 0x9040);
    let mut gfx2 = vec![0xFFu8; 4096];
    gfx2[64..128].fill(0x11); // S1 tile 1
    gfx2[128..256].fill(0x11); // S2 tile 1
    ppu2.write_gfx_u16(0x8000 + (((8 << 6) | 2) << 2), 1);
    ppu2.write_gfx_u16(0xC000 + (((4 << 6) | 1) << 2), 1);
    ppu2.write_frg_u16(0x04, 0x0220); // S1 & S2 BOTH priority 2!
                                      // Order S1 behind S2 -> S2 wins! (l0=3, l1=1, l2=2, l3=0 => (3<<6)|(1<<8)|(2<<10)|(0<<12)|0x0E = 0x09CE)
    ppu2.write_cpsb_u16(0x26, 0x09CE);
    ppu2.render_scanline(0, &gfx2, true);
    assert_eq!(ppu2.framebuffer[0], cps_color_to_rgba_u32(0xFFF0));
    // Order S2 behind S1 -> S1 wins! (0x12CE)
    ppu2.write_cpsb_u16(0x26, 0x12CE);
    ppu2.render_scanline(0, &gfx2, true);
    assert_eq!(ppu2.framebuffer[0], cps_color_to_rgba_u32(0xF00F));
}

#[test]
fn eeprom_p0_1_p2_5_growable_flush_wait_cs_low_step_cycles_oki_wrap_and_debug_base() {
    use wasmulator_core_api::{BlockStorage, StorageError};

    // Mock growable BlockStorage (modeling GrowableHostSaveStorage starting at 128 B or 0 B!)
    struct GrowableMemStorage {
        data: Vec<u8>,
    }
    impl BlockStorage for GrowableMemStorage {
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
    }

    // #574 P0-1: 128 B growable storage auto-grows to full 8320 B when Board NVRAM is written!
    let mut eep = CpsEeprom93C46::new();
    eep.mount_storage(Box::new(GrowableMemStorage {
        data: vec![0xFF; CPS_EEPROM_BYTES],
    }))
    .unwrap();
    eep.write_word(0, 0xC0DE);
    eep.write_nvram(8191, 0xAB);
    eep.flush_storage().unwrap();
    let storage = eep.storage.as_mut().unwrap();
    assert_eq!(
        storage.len() as usize,
        CPS_EEPROM_BYTES + CPS_BOARD_NVRAM_BYTES,
        "growable storage must auto-grow from 128 B to full 8320 B (EEPROM + 8 KiB Board NVRAM)"
    );
    let persisted = storage.read_all().unwrap();
    assert_eq!(&persisted[0..2], &[0xC0, 0xDE]);
    assert_eq!(persisted[CPS_EEPROM_BYTES + 8191], 0xAB);

    // #574 P0-1 + P2-5: Empty (0 B) growable storage also flushes full payload!
    let mut eep_empty = CpsEeprom93C46::new();
    eep_empty
        .mount_storage(Box::new(GrowableMemStorage { data: Vec::new() }))
        .unwrap();
    eep_empty.write_word(1, 0xBEEF);
    eep_empty.flush_storage().unwrap();
    assert_eq!(
        eep_empty.storage.as_ref().unwrap().len() as usize,
        CPS_EEPROM_BYTES
    );

    // Fixed-size 128 B MemoryBlockStorage falls back gracefully on OutOfBounds without error!
    let mut eep_fixed = CpsEeprom93C46::new();
    eep_fixed
        .mount_storage(Box::new(MemoryBlockStorage::new_writable(vec![
            0xFF;
            CPS_EEPROM_BYTES
        ])))
        .unwrap();
    eep_fixed.write_word(0, 0x1234);
    eep_fixed.write_nvram(10, 0x99);
    eep_fixed.flush_storage().unwrap();
    let fixed_bytes = eep_fixed.storage.as_mut().unwrap().read_all().unwrap();
    assert_eq!(fixed_bytes.len(), CPS_EEPROM_BYTES);
    assert_eq!(&fixed_bytes[0..2], &[0x12, 0x34]);

    // P2-5: 93C46 WaitCsLow ignores stray clocks while CS remains HIGH after EWEN!
    let mut eep_cs = CpsEeprom93C46::new();
    let clock_bits = |e: &mut CpsEeprom93C46, val: u32, count: u8| {
        for i in (0..count).rev() {
            let bit = ((val >> i) & 1) != 0;
            e.write_pins(true, false, bit);
            e.write_pins(true, true, bit);
            e.write_pins(true, false, bit);
        }
    };
    clock_bits(&mut eep_cs, 0b1_0011_0000, 9); // EWEN (CS stays HIGH!)
    assert!(eep_cs.write_enabled);
    // Clock an EWDS opcode (`1_0000_0000`) WITHOUT dropping CS low first -> MUST be ignored!
    clock_bits(&mut eep_cs, 0b1_0000_0000, 9);
    assert!(
        eep_cs.write_enabled,
        "stray clocks while CS stays HIGH after EWEN must be ignored in WaitCsLow"
    );
    eep_cs.write_pins(false, false, false); // Drop CS low
    clock_bits(&mut eep_cs, 0b1_0000_0000, 9); // Now EWDS is accepted!
    assert!(!eep_cs.write_enabled);

    // P2-6: `step_cycles` advances PPU scanlines, fires VBlank IRQ, and completes a frame!
    let mut m_step = CpsMachine::new();
    let mut fb = OwnedFramebuffer::new_single(384, 384);
    let mut audio = NullAudioSink::new();
    let neutral = InputFrame::neutral();
    let st = m_step
        .step_cycles(
            640 * 265,
            &mut FrameContext::new(&neutral, &mut fb, &mut audio),
        )
        .unwrap();
    assert!(
        st.frame_completed,
        "step_cycles across >262 lines must complete a frame"
    );
    assert_eq!(
        read_wram_u16(&m_step, smoke_addrs::WRAM_FRAME_COUNTER),
        1,
        "step_cycles must trigger VBlank IRQ at hardware scanline 240"
    );

    // P3-1: CPS-1 OKI6295 ROM modulo-mirroring plays audible audio even when `$F006` bank > ROM size!
    let mut m_oki = CpsMachine::new();
    m_oki.bus_mut().z80_write_mem(0xF006, 5); // bank 5 = 1.25 MiB offset on 8 KiB smoke sample ROM!
    m_oki.bus_mut().z80_write_mem(0xF002, 0x81); // Phrase 1
    m_oki.bus_mut().z80_write_mem(0xF002, 0x10); // Channel 0, 0 dB
    assert_ne!(
        m_oki.bus().audio.oki.read_status() & 0x01,
        0,
        "modulo-mirrored OKI ROM must decode phrase table even with non-zero $F006 bank"
    );

    // P3-2: DebugInspector `Z80_RAM` base_addr matches hardware ($D000 CPS-1, $F000 QSound/CPS-2)!
    let r_cps1 = m_oki.inspector().unwrap().memory_regions();
    assert_eq!(r_cps1[1].name, "Z80_RAM");
    assert_eq!(r_cps1[1].base_addr, 0x0000_D000);
    let mut m_qs = CpsMachine::with_config(CpsConfig {
        board: CpsBoardProfile::Cps1Qsound,
        ..CpsConfig::default()
    });
    let r_qs = m_qs.inspector().unwrap().memory_regions();
    assert_eq!(r_qs[1].base_addr, 0x0000_F000);
    assert_eq!(r_qs[4].base_addr, 0x00F1_8000);
    let mut m_cps2 = CpsMachine::with_config(CpsConfig {
        board: CpsBoardProfile::Cps2,
        ..CpsConfig::default()
    });
    let r_cps2 = m_cps2.inspector().unwrap().memory_regions();
    assert_eq!(r_cps2[1].base_addr, 0x0000_F000);
    assert_eq!(r_cps2[4].base_addr, 0x0061_8000);
}
