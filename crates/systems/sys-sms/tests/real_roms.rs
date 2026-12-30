// SPDX-License-Identifier: MIT
//! Real open-source (MIT / Unlicense) Sega Master System, Game Gear, and SG-1000
//! hardware test ROM & compatibility verification suite.
//!
//! All external ROMs live exclusively in git-ignored `local/test-suites/sms/...`
//! (fetched via `tools/test-fetch/fetch-suites.py`). Each test skips gracefully
//! when the corresponding ROM has not been cached locally, so offline `cargo test`
//! always remains green while full local hardware QA runs automatically whenever
//! `local/test-suites/sms/` is populated.

use std::fs;
use std::path::{Path, PathBuf};

use wasmulator_core_api::{
    button_bits, FrameContext, InputFrame, Machine, NullAudioSink, OwnedFramebuffer, SystemId,
    VecAudioSink,
};
use wasmulator_cpu_z80::BusZ80;
use wasmulator_runtime_common::{
    load_machine_state, save_machine_state, RewindBuffer, RewindConfig, SchemaPolicy,
};
use wasmulator_sms::{
    firmware_ids, sms_cram6_to_rgba, SmsEffectiveProfile, SmsFmMode, SmsMachine, SmsProfile,
    GG_DISPLAY_HEIGHT, GG_DISPLAY_WIDTH, SMS_DISPLAY_HEIGHT, SMS_DISPLAY_MAX_HEIGHT,
    SMS_DISPLAY_MAX_WIDTH, SMS_DISPLAY_WIDTH, SMS_SCHEMA_VERSION,
};

fn suite_asset_path(rel: &str) -> Option<PathBuf> {
    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    let repo_root = manifest_dir.parent()?.parent()?.parent()?;
    let full = repo_root.join("local/test-suites/sms").join(rel);
    if full.is_file() {
        Some(full)
    } else {
        None
    }
}

fn load_cached_rom(rel: &str) -> Option<Vec<u8>> {
    let path = suite_asset_path(rel)?;
    fs::read(path).ok()
}

fn run_with_schedule(
    m: &mut SmsMachine,
    total_frames: usize,
    presses: &[(usize, usize, u32)],
) -> (OwnedFramebuffer, VecAudioSink) {
    let mut fb =
        OwnedFramebuffer::new_single(SMS_DISPLAY_MAX_WIDTH as u16, SMS_DISPLAY_MAX_HEIGHT as u16);
    let mut audio = VecAudioSink::with_capacity_frames(2048 * total_frames.clamp(1, 120));
    for f in 0..total_frames {
        let mut inp = InputFrame::neutral();
        for &(start, dur, mask) in presses {
            if f >= start && f < start + dur {
                inp.pad_buttons[0] |= mask;
            }
        }
        fb.begin_frame();
        if total_frames > 600 {
            audio.clear();
        }
        let mut ctx = FrameContext::new(&inp, &mut fb, &mut audio);
        m.run_frame(&mut ctx).expect("run_frame");
    }
    (fb, audio)
}

fn extract_mode4_vram_ascii(m: &SmsMachine) -> String {
    // SMSlib / devkitSMS standard name table at $3800 with 96-glyph ASCII fonts
    // (SMSmemtest loads white font at tile 0..95, green OK! font at +96, red FAIL font at +192).
    let vram = &m.bus().vdp.vram;
    let name_base = usize::from(m.bus().vdp.regs[2] & 0x0E) << 10;
    let mut out = String::with_capacity(32 * 24);
    for row in 0..24usize {
        for col in 0..32usize {
            let off = (name_base + (row * 32 + col) * 2) & 0x3FFF;
            let tile = u16::from_le_bytes([vram[off], vram[off + 1]]) & 0x01FF;
            let glyph = if tile < 96 {
                tile
            } else if tile < 192 {
                tile - 96
            } else if tile < 288 {
                tile - 192
            } else {
                0xFFFF
            };
            let ch = glyph.wrapping_add(0x20);
            if glyph < 96 && (0x20..=0x7E).contains(&ch) {
                out.push((ch as u8) as char);
            } else {
                out.push(' ');
            }
        }
        out.push('\n');
    }
    out
}

fn count_exact_rgba_pixels(fb: &OwnedFramebuffer, target: [u8; 4]) -> usize {
    let Some(buf) = fb.buffer(0) else {
        return 0;
    };
    buf.chunks_exact(4).filter(|&px| px == target).count()
}

fn audio_rms_and_clips(samples: &[f32]) -> (f32, usize) {
    if samples.is_empty() {
        return (0.0, 0);
    }
    let sum_sq: f64 = samples.iter().map(|&s| f64::from(s) * f64::from(s)).sum();
    let rms = (sum_sq / samples.len() as f64).sqrt() as f32;
    let clips = samples.iter().filter(|&&s| s.abs() >= 0.999).count();
    (rms, clips)
}

fn count_non_black_pixels(fb: &OwnedFramebuffer) -> usize {
    let Some(buf) = fb.buffer(0) else {
        return 0;
    };
    buf.chunks_exact(4)
        .filter(|px| px[0] != 0 || px[1] != 0 || px[2] != 0)
        .count()
}

fn verify_savestate_and_rewind(rom: &[u8], profile: SmsProfile, total: usize, split: usize) {
    let mut m_full = SmsMachine::new();
    m_full.set_profile(profile);
    m_full.load_rom_bytes(rom).expect("load rom full");
    let (fb_full, audio_full) = run_with_schedule(&mut m_full, total, &[]);

    let mut m_split = SmsMachine::new();
    m_split.set_profile(profile);
    m_split.load_rom_bytes(rom).expect("load rom split");
    let _ = run_with_schedule(&mut m_split, split, &[]);
    let blob = save_machine_state(&m_split, SMS_SCHEMA_VERSION, true).expect("save_state");

    let mut m_restored = SmsMachine::new();
    m_restored.set_profile(profile);
    m_restored.load_rom_bytes(rom).expect("load rom restored");
    let hdr = load_machine_state(
        &mut m_restored,
        &blob,
        SMS_SCHEMA_VERSION,
        SchemaPolicy::StrictExact,
        true,
    )
    .expect("load_state");
    assert_eq!(hdr.system_id, SystemId::Sms);
    let (fb_split, audio_split) = run_with_schedule(&mut m_restored, total - split, &[]);
    assert_eq!(
        fb_full.buffer(0),
        fb_split.buffer(0),
        "real-ROM SaveState split-run video must be bit-identical"
    );
    let tail = audio_split.samples().len();
    let full = audio_full.samples();
    assert_eq!(
        &full[full.len() - tail..],
        audio_split.samples(),
        "real-ROM SaveState split-run 48 kHz audio must be bit-identical"
    );

    // Stride-1 Rewind round-trip check over 30 frames.
    let mut m_rw = SmsMachine::new();
    m_rw.set_profile(profile);
    m_rw.load_rom_bytes(rom).expect("load rom rewind");
    let mut rewind = RewindBuffer::new(RewindConfig {
        enabled: true,
        stride: 1,
        max_bytes: 8 * 1024 * 1024,
        schema_version: SMS_SCHEMA_VERSION,
    });
    let mut fb = OwnedFramebuffer::new_single(256, 240);
    let mut audio = NullAudioSink::new();
    let inp = InputFrame::neutral();
    let mut f10_wram = Vec::new();
    let mut f10_pc = 0u16;
    for f in 1..=30u64 {
        fb.begin_frame();
        let mut ctx = FrameContext::new(&inp, &mut fb, &mut audio);
        m_rw.run_frame(&mut ctx).expect("run_frame");
        rewind.record_machine_frame(&mut m_rw, f, inp).unwrap();
        if f == 10 {
            f10_wram = m_rw.bus().wram.to_vec();
            f10_pc = m_rw.cpu().pc;
        }
    }
    let landed = rewind.rewind_frames(20, &mut m_rw, &mut fb).unwrap();
    assert_eq!(landed, 10);
    assert_eq!(m_rw.bus().wram.as_slice(), f10_wram.as_slice());
    assert_eq!(m_rw.cpu().pc, f10_pc);
}

#[test]
fn real_rom_smsmemtest_passes_wram_vram_and_cart_sram() {
    let Some(rom) = load_cached_rom("smsmemtest/SMSmemtest.sms") else {
        eprintln!("[skip] local/test-suites/sms/smsmemtest/SMSmemtest.sms not cached");
        return;
    };

    // Stage 1: System WRAM tests (7 sub-tests)
    let mut m = SmsMachine::new();
    m.set_profile(SmsProfile::SmsNtsc);
    m.load_rom_bytes(&rom).unwrap();
    let (fb_ram, _) = run_with_schedule(&mut m, 600, &[(30, 10, button_bits::A)]);
    assert!(count_non_black_pixels(&fb_ram) > 500);
    let green = sms_cram6_to_rgba(0x0C);
    let red = sms_cram6_to_rgba(0x03);
    assert!(
        count_exact_rgba_pixels(&fb_ram, green) > 200,
        "expected bright green OK! glyphs on WRAM stage"
    );
    assert_eq!(
        count_exact_rgba_pixels(&fb_ram, red),
        0,
        "expected zero red FAIL pixels on WRAM stage"
    );
    let ram_text = extract_mode4_vram_ascii(&m);
    assert!(
        ram_text.contains("RAM tests completed"),
        "expected RAM tests completion, got:\n{ram_text}"
    );
    assert_eq!(
        ram_text.matches("OK!").count(),
        7,
        "expected 7/7 WRAM OK! results, got:\n{ram_text}"
    );
    assert!(!ram_text.contains("FAIL"), "unexpected WRAM failure");

    // Stage 2: Video RAM (16 KiB VRAM) tests
    let (fb_vram, _) = run_with_schedule(&mut m, 800, &[(20, 10, button_bits::A)]);
    assert!(count_non_black_pixels(&fb_vram) > 300);
    assert!(count_exact_rgba_pixels(&fb_vram, green) > 30);
    assert_eq!(count_exact_rgba_pixels(&fb_vram, red), 0);
    let vram_text = extract_mode4_vram_ascii(&m);
    assert!(
        vram_text.contains("VIDEO RAM tests completed") && vram_text.contains("OK!"),
        "expected VRAM OK!, got:\n{vram_text}"
    );
    assert!(!vram_text.contains("FAIL"), "unexpected VRAM failure");

    // Stage 3: Cartridge SRAM (Bank 0 + Bank 1 = 32 KiB) tests
    let (fb_sram, _) = run_with_schedule(&mut m, 800, &[(20, 10, button_bits::A)]);
    assert!(count_non_black_pixels(&fb_sram) > 500);
    assert!(count_exact_rgba_pixels(&fb_sram, green) > 300);
    assert_eq!(count_exact_rgba_pixels(&fb_sram, red), 0);
    let sram_text = extract_mode4_vram_ascii(&m);
    assert!(
        sram_text.contains("Cart SRAM tests completed"),
        "expected Cart SRAM completion, got:\n{sram_text}"
    );
    assert_eq!(
        sram_text.matches("OK!").count(),
        10,
        "expected 10/10 Cart SRAM Bank 0+1 OK! results, got:\n{sram_text}"
    );
    assert!(!sram_text.contains("FAIL"), "unexpected Cart SRAM failure");

    verify_savestate_and_rewind(&rom, SmsProfile::SmsNtsc, 90, 45);
}

#[test]
fn real_rom_orion_mit_sms_bios_boot_chime_and_3e_handoff() {
    let Some(bios) = load_cached_rom("orion-bios/orion-sms-bios.sms") else {
        eprintln!("[skip] local/test-suites/sms/orion-bios/orion-sms-bios.sms not cached");
        return;
    };
    let Some(testcart) = load_cached_rom("orion-bios/testcart.sms") else {
        eprintln!("[skip] local/test-suites/sms/orion-bios/testcart.sms not cached");
        return;
    };

    let mut m = SmsMachine::new();
    m.set_profile(SmsProfile::SmsNtsc);
    m.mount_firmware(firmware_ids::SMS_BIOS, bios).unwrap();
    m.load_rom_bytes(&testcart).unwrap();
    assert_eq!(m.bus().mem_ctrl & 0x08, 0, "BIOS must be mapped at boot");

    // Frame 180: BIOS constellation splash + PSG boot chimes active
    let (fb_bios, audio_bios) = run_with_schedule(&mut m, 180, &[]);
    assert!(count_non_black_pixels(&fb_bios) > 100);
    let (rms, clips) = audio_rms_and_clips(audio_bios.samples());
    assert!(rms > 0.01, "expected Orion BIOS PSG chimes, rms={rms}");
    assert_eq!(clips, 0, "Orion BIOS audio must not clip");

    // Advance 300 more frames (480 total): BIOS hands off via OUT ($3E), $A8 -> testcart.sms
    let (fb_cart, _) = run_with_schedule(&mut m, 300, &[]);
    assert_eq!(
        m.bus().mem_ctrl,
        0xA8,
        "Orion BIOS must write $A8 to $3E on handoff"
    );
    assert_eq!(
        m.bus().peek_mem(0xC200),
        0xAA,
        "testcart.sms must record $AA execution marker at $C200"
    );
    assert_eq!(
        m.bus().peek_mem(0xC201),
        0xA8,
        "testcart.sms must see $C000 == $A8 handed over by Orion BIOS"
    );
    // Corner pixel (0, 0) uses CRAM 0 = green ($0C) set by testcart.sms
    let buf = fb_cart.buffer(0).unwrap();
    assert_eq!(&buf[0..4], &sms_cram6_to_rgba(0x0C));
}

#[test]
fn real_rom_planetsheep_sg1000_auto_detection_gameplay_and_psg() {
    let Some(rom) = load_cached_rom("planetsheep/planetsheep-1.0.0.sg") else {
        eprintln!("[skip] local/test-suites/sms/planetsheep/planetsheep-1.0.0.sg not cached");
        return;
    };

    // Must auto-detect as SG-1000 (256x192 TMS9918A), NEVER falsely as Game Gear (160x144)!
    let mut m = SmsMachine::new();
    m.set_profile(SmsProfile::Auto);
    m.load_rom_bytes(&rom).unwrap();
    assert_eq!(
        m.effective_profile(),
        SmsEffectiveProfile::Sg1000,
        "planetsheep-1.0.0.sg must auto-detect as Sg1000"
    );

    let (fb_title, _) = run_with_schedule(&mut m, 120, &[]);
    let meta = fb_title.meta(0).unwrap();
    assert_eq!(
        (meta.width, meta.height),
        (SMS_DISPLAY_WIDTH as u16, SMS_DISPLAY_HEIGHT as u16)
    );
    assert!(count_non_black_pixels(&fb_title) > 10_000);

    // Press Button 1 to enter puzzle gameplay -> PSG BGM plays cleanly
    let (fb_play, audio_play) = run_with_schedule(&mut m, 180, &[(10, 10, button_bits::A)]);
    assert_ne!(
        fb_title.buffer(0),
        fb_play.buffer(0),
        "Button 1 must advance Planet Sheep from title to puzzle gameplay"
    );
    let (rms, clips) = audio_rms_and_clips(audio_play.samples());
    assert!(rms > 0.02, "expected Planet Sheep TI PSG audio, rms={rms}");
    assert_eq!(clips, 0);

    verify_savestate_and_rewind(&rom, SmsProfile::Sg1000, 90, 45);
}

#[test]
fn real_rom_smsggdj_sms_and_game_gear_note_entry_pause_start_and_audio() {
    if let Some(sms_rom) = load_cached_rom("smsggdj/smsggdj_v0_48.sms") {
        let mut m = SmsMachine::new();
        m.set_profile(SmsProfile::SmsJapanFm);
        m.set_video_options(SmsFmMode::On, true, true);
        m.load_rom_bytes(&sms_rom).unwrap();
        let (fb, audio) = run_with_schedule(
            &mut m,
            380,
            &[
                (190, 6, button_bits::A),
                (210, 8, button_bits::B | button_bits::RIGHT),
                (230, 6, button_bits::A),
                (250, 8, button_bits::B | button_bits::RIGHT),
                (270, 6, button_bits::A),
                (300, 6, button_bits::START), // SMS Pause NMI -> PLAY!
            ],
        );
        let meta = fb.meta(0).unwrap();
        assert_eq!(
            (meta.width, meta.height),
            (SMS_DISPLAY_WIDTH as u16, SMS_DISPLAY_HEIGHT as u16)
        );
        assert!(count_non_black_pixels(&fb) > 1000);
        let (rms, clips) = audio_rms_and_clips(audio.samples());
        assert!(rms > 0.01, "expected SMSGGDJ SMS note audio, rms={rms}");
        assert_eq!(clips, 0);

        verify_savestate_and_rewind(&sms_rom, SmsProfile::SmsPal, 90, 45);
    }

    if let Some(gg_rom) = load_cached_rom("smsggdj/smsggdj_v0_48.gg") {
        let mut m = SmsMachine::new();
        m.set_profile(SmsProfile::Auto);
        m.load_rom_bytes(&gg_rom).unwrap();
        assert_eq!(m.effective_profile(), SmsEffectiveProfile::GameGear);
        let (fb, audio) = run_with_schedule(
            &mut m,
            380,
            &[
                (190, 6, button_bits::A),
                (210, 8, button_bits::B | button_bits::RIGHT),
                (230, 6, button_bits::A),
                (250, 8, button_bits::B | button_bits::RIGHT),
                (270, 6, button_bits::A),
                (300, 6, button_bits::START), // Game Gear Start port $00 -> PLAY!
            ],
        );
        let meta = fb.meta(0).unwrap();
        assert_eq!(
            (meta.width, meta.height),
            (GG_DISPLAY_WIDTH as u16, GG_DISPLAY_HEIGHT as u16)
        );
        assert!(count_non_black_pixels(&fb) > 800);
        let (rms, clips) = audio_rms_and_clips(audio.samples());
        assert!(rms > 0.01, "expected SMSGGDJ GG note audio, rms={rms}");
        assert_eq!(clips, 0);

        verify_savestate_and_rewind(&gg_rom, SmsProfile::GameGear, 90, 45);
    }
}

#[test]
fn real_rom_waternet_cinderwell_4mb_smsrogue_and_sudoku() {
    if let Some(wn_sms) = load_cached_rom("waternet-sms/waternet.sms") {
        let mut m = SmsMachine::new();
        m.load_rom_bytes(&wn_sms).unwrap();
        assert_eq!(m.effective_profile(), SmsEffectiveProfile::SmsNtsc);
        let (fb, audio) = run_with_schedule(&mut m, 180, &[]);
        assert!(count_non_black_pixels(&fb) > 20_000);
        let (rms, clips) = audio_rms_and_clips(audio.samples());
        assert!(rms > 0.03, "expected Waternet SMS music, rms={rms}");
        assert_eq!(clips, 0);
    }

    if let Some(wn_gg) = load_cached_rom("waternet-gg/waternet.gg") {
        let mut m = SmsMachine::new();
        m.load_rom_bytes(&wn_gg).unwrap();
        assert_eq!(m.effective_profile(), SmsEffectiveProfile::GameGear);
        let (fb_cc, audio) = run_with_schedule(&mut m, 180, &[]);
        let meta = fb_cc.meta(0).unwrap();
        assert_eq!(
            (meta.width, meta.height),
            (GG_DISPLAY_WIDTH as u16, GG_DISPLAY_HEIGHT as u16)
        );
        let (rms, clips) = audio_rms_and_clips(audio.samples());
        assert!(rms > 0.03, "expected Waternet GG music, rms={rms}");
        assert_eq!(clips, 0);

        // Verify Game Gear LCD color correction visibly alters rendered 12-bit CRAM palette
        m.set_video_options(SmsFmMode::Off, true, false);
        let (fb_raw, _) = run_with_schedule(&mut m, 1, &[]);
        assert_ne!(fb_cc.buffer(0), fb_raw.buffer(0));
    }

    if let Some(cw_rom) = load_cached_rom("cinder-well/cinderwell v1.0.0.sms") {
        assert_eq!(
            cw_rom.len(),
            4 * 1024 * 1024,
            "expected 4 MiB Sega mapper ROM"
        );
        let mut m = SmsMachine::new();
        m.load_rom_bytes(&cw_rom).unwrap();
        let (fb, audio) = run_with_schedule(&mut m, 240, &[(150, 10, button_bits::A)]);
        assert!(count_non_black_pixels(&fb) > 10_000);
        let (rms, clips) = audio_rms_and_clips(audio.samples());
        assert!(rms > 0.02, "expected Cinder Well audio, rms={rms}");
        assert_eq!(clips, 0);
        verify_savestate_and_rewind(&cw_rom, SmsProfile::SmsNtsc, 90, 45);
    }

    if let Some(rogue) = load_cached_rom("sms-rogue/sms-rogue-0.8.0.sms") {
        let mut m = SmsMachine::new();
        m.load_rom_bytes(&rogue).unwrap();
        assert_eq!(m.effective_profile(), SmsEffectiveProfile::SmsNtsc);
        let (fb, _) = run_with_schedule(&mut m, 180, &[(60, 10, button_bits::A)]);
        assert!(count_non_black_pixels(&fb) > 1000);
    }

    if let Some(sudoku) = load_cached_rom("sudoku-sms/sudoku.sms") {
        let mut m = SmsMachine::new();
        m.set_profile(SmsProfile::Auto);
        m.load_rom_bytes(&sudoku).unwrap();
        assert_eq!(
            m.effective_profile(),
            SmsEffectiveProfile::SmsNtsc,
            "headerless sudoku.sms must auto-detect as SmsNtsc"
        );
        let (fb, _) = run_with_schedule(&mut m, 180, &[(60, 10, button_bits::A)]);
        assert!(count_non_black_pixels(&fb) > 5000);
    }
}
