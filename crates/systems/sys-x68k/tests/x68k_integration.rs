// SPDX-License-Identifier: MIT
//! Comprehensive clean-room integration verification suite for `wasmulator-x68k`.
//!
//! Exercises:
//! - All 3 hardware profiles (`X68000Ace` 10 MHz, `X68000Xvi` 16 MHz, `X68030` 25 MHz + PMMU + FPU)
//! - All 6 generated open test images (when present in git-ignored `local/test-suites/x68k/open/`)
//! - Upstream MIT `buffis/x68k-testipl` BYO IPL POST ROM (when present in `local/test-suites/x68k/testipl/`)
//! - CoW HDD (`CowBlockStorage`) >64 MiB sparse streaming & `WCOV` v1 export/import/reset round-trip
//! - `WMLT` SaveState split-run bit-exactness, adaptive Dirty-Page Rewind (stride 4..6), `WMOV` v2
//! - 24-bit / 32-bit Raw RAM & CoW IPL ROM cheats, `DebugInspector`, and `WasmulatorX68k` ABI.

use std::path::{Path, PathBuf};

use wasmulator_core_api::{
    button_bits, pointer_flags, BreakpointKind, DebugInspector, FrameContext, InputFrame,
    InterlaceField, Machine, MemoryBlockStorage, NullAudioSink, OwnedFramebuffer, ResetKind,
    SystemId, VecAudioSink,
};
use wasmulator_cpu_m68k::BusM68k;
use wasmulator_runtime_common::{
    load_machine_state, save_machine_state, xxhash64, CheatEngine, RewindBuffer, RewindConfig,
    SchemaPolicy, WmovMovie, WmovPlayer, DEFAULT_REWIND_MAX_BYTES, WCOV_HEADER_LEN, WCOV_MAGIC,
};
use wasmulator_wasm_bridge::{HostBlockCallbacks, WasmMachineBridge};
use wasmulator_x68k::{
    firmware_ids, media_slots, WasmulatorX68k, X68kMachine, X68kProfile, X68kVideoOptions,
    X68030_HIGH_RAM_BASE, X68K_SCHEMA_VERSION,
};

/// Locates git-ignored `local/test-suites/x68k` cleanly across main checkouts, git worktrees,
/// and `WASMULATOR_TEST_SUITES_DIR` without hardcoding any user-specific path.
fn find_x68k_test_suites_dir() -> Option<PathBuf> {
    if let Some(dir) = std::env::var_os("WASMULATOR_TEST_SUITES_DIR") {
        let p = PathBuf::from(dir);
        if p.join("open").is_dir() || p.join("testipl").is_dir() {
            return Some(p);
        }
        if p.join("x68k").is_dir() {
            return Some(p.join("x68k"));
        }
    }

    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    let repo_root = manifest_dir.parent()?.parent()?.parent()?;
    let direct = repo_root.join("local/test-suites/x68k");
    if direct.is_dir() {
        return Some(direct);
    }

    // In a git worktree, `<repo_root>/.git` contains `gitdir: <main>/.git/worktrees/<id>`.
    let dot_git = repo_root.join(".git");
    if dot_git.is_file() {
        if let Ok(content) = std::fs::read_to_string(&dot_git) {
            if let Some(gitdir_str) = content.trim().strip_prefix("gitdir:") {
                let raw = PathBuf::from(gitdir_str.trim());
                let gitdir = if raw.is_absolute() {
                    raw
                } else {
                    repo_root.join(raw)
                };
                for ancestor in gitdir.ancestors() {
                    if ancestor.file_name().and_then(|n| n.to_str()) == Some(".git") {
                        if let Some(main_root) = ancestor.parent() {
                            let candidate = main_root.join("local/test-suites/x68k");
                            if candidate.is_dir() {
                                return Some(candidate);
                            }
                        }
                    }
                }
            }
        }
    }
    None
}

fn read_be_u32(ram: &[u8], addr: usize) -> u32 {
    u32::from_be_bytes([ram[addr], ram[addr + 1], ram[addr + 2], ram[addr + 3]])
}

fn count_non_black_pixels(rgba: &[u8]) -> usize {
    rgba.chunks_exact(4)
        .filter(|px| px[0] > 8 || px[1] > 8 || px[2] > 8)
        .count()
}

fn run_frames(
    m: &mut X68kMachine,
    frames: usize,
    input: &InputFrame,
    fb: &mut OwnedFramebuffer,
    audio: &mut VecAudioSink,
) {
    for _ in 0..frames {
        let mut ctx = FrameContext::new(input, fb, audio);
        m.run_frame(&mut ctx).expect("run_frame");
    }
}

#[test]
fn hle_standby_renders_jis_kanji_with_zero_roms_or_media() {
    let mut m = X68kMachine::for_profile(X68kProfile::X68000Xvi);
    assert_eq!(m.descriptor().id, SystemId::X68k);
    assert_eq!(m.descriptor().display_name, "X68000 XVI");
    assert!(!m.bus().using_byo_ipl);
    assert!(!m.bus().cgrom.has_byo());

    let mut fb = OwnedFramebuffer::new_single(1024, 512);
    let mut audio = VecAudioSink::with_capacity_frames(4096);
    run_frames(&mut m, 5, &InputFrame::neutral(), &mut fb, &mut audio);

    let meta = fb.meta(0).expect("surface meta");
    assert_eq!((meta.width, meta.height), (512, 512));
    let non_black = count_non_black_pixels(fb.buffer(0).expect("fb"));
    assert!(
        non_black > 500,
        "HLE IPL standby screen with JIS Kanji must render visible glyphs (got {non_black} lit px)"
    );
}

#[test]
fn open_image1_video_crtc_cynthia_vicon_ace_and_xvi() {
    let Some(dir) = find_x68k_test_suites_dir() else {
        eprintln!("skipping open_image1: local/test-suites/x68k not present");
        return;
    };
    let path = dir.join("open/x68k-video-crtc-cynthia-vicon.xdf");
    if !path.is_file() {
        eprintln!("skipping open_image1: {} not found", path.display());
        return;
    }
    let bytes = std::fs::read(&path).expect("read image1");

    for profile in [X68kProfile::X68000Ace, X68kProfile::X68000Xvi] {
        let mut m = X68kMachine::for_profile(profile);
        m.mount_media(
            media_slots::FDD0,
            Box::new(MemoryBlockStorage::new_writable(bytes.clone())),
        )
        .expect("mount image1");

        let mut fb = OwnedFramebuffer::new_single(1024, 512);
        let mut audio = VecAudioSink::with_capacity_frames(4096);
        run_frames(&mut m, 60, &InputFrame::neutral(), &mut fb, &mut audio);

        let pass_mask = read_be_u32(&m.bus().main_ram, 0x10000);
        let r09_count = read_be_u32(&m.bus().main_ram, 0x10010);
        assert_eq!(
            pass_mask, 0x0000_0007,
            "{profile:?} image1 GVRAM 16c/256c/65536c+R09 mask mismatch: 0x{pass_mask:08X}"
        );
        assert!(
            r09_count >= 25,
            "{profile:?} CRTC R09 raster IRQ counter must tick once per frame after setup (got {r09_count})"
        );

        let hash_all = xxhash64(fb.buffer(0).unwrap(), 0);
        assert!(count_non_black_pixels(fb.buffer(0).unwrap()) > 100_000);

        // Verify live video layer toggles alter rendered output immediately without reset
        m.set_video_options(X68kVideoOptions {
            text_enabled: false,
            gvram_enabled: false,
            sprites_enabled: true,
            bg_enabled: false,
            extended_sprite_limit: true,
        });
        run_frames(&mut m, 1, &InputFrame::neutral(), &mut fb, &mut audio);
        let hash_sprites_only = xxhash64(fb.buffer(0).unwrap(), 0);
        assert_ne!(
            hash_all, hash_sprites_only,
            "layer toggles must change composited frame immediately"
        );
        assert!(
            count_non_black_pixels(fb.buffer(0).unwrap()) > 1_000,
            "Cynthia 128 sprites must render independently when other layers are disabled"
        );
    }
}

#[test]
fn open_image2_x68030_isa_pmmu_and_fpu_all_9_checks_pass() {
    let Some(dir) = find_x68k_test_suites_dir() else {
        eprintln!("skipping open_image2: local/test-suites/x68k not present");
        return;
    };
    let path = dir.join("open/x68030-isa-pmmu-fpu.xdf");
    if !path.is_file() {
        eprintln!("skipping open_image2: {} not found", path.display());
        return;
    }
    let bytes = std::fs::read(&path).expect("read image2");

    let mut m = X68kMachine::for_profile(X68kProfile::X68030);
    m.mount_media(
        media_slots::FDD0,
        Box::new(MemoryBlockStorage::new_writable(bytes)),
    )
    .expect("mount image2");

    let mut fb = OwnedFramebuffer::new_single(1024, 512);
    let mut audio = VecAudioSink::with_capacity_frames(4096);
    run_frames(&mut m, 10, &InputFrame::neutral(), &mut fb, &mut audio);

    let sig = read_be_u32(&m.bus().main_ram, 0x10000);
    let pass_mask = read_be_u32(&m.bus().main_ram, 0x10004);
    assert_eq!(
        sig,
        0x6803_0001,
        "X68030 test signature mismatch: 0x{sig:08X} (PC=0x{:08X})",
        m.cpu().pc()
    );
    assert_eq!(
        pass_mask, 0x0000_01FF,
        "X68030 9-check pass mask mismatch (expected 0x1FF, got 0x{pass_mask:08X})"
    );
    assert!(
        m.bus().mmu_invalidations >= 3,
        "MC68030 PMMU PMOVE/PFLUSHA must invalidate Fastmem (got {})",
        m.bus().mmu_invalidations
    );
    assert!(count_non_black_pixels(fb.buffer(0).unwrap()) > 50_000);
}

#[test]
fn open_image3_audio_opm_mfp_dmac_adpcm_all_profiles() {
    let Some(dir) = find_x68k_test_suites_dir() else {
        eprintln!("skipping open_image3: local/test-suites/x68k not present");
        return;
    };
    let path = dir.join("open/x68k-audio-opm-mfp-dmac-adpcm.xdf");
    if !path.is_file() {
        eprintln!("skipping open_image3: {} not found", path.display());
        return;
    }
    let bytes = std::fs::read(&path).expect("read image3");

    for profile in [
        X68kProfile::X68000Ace,
        X68kProfile::X68000Xvi,
        X68kProfile::X68030,
    ] {
        let mut m = X68kMachine::for_profile(profile);
        m.mount_media(
            media_slots::FDD0,
            Box::new(MemoryBlockStorage::new_writable(bytes.clone())),
        )
        .expect("mount image3");

        let mut fb = OwnedFramebuffer::new_single(1024, 512);
        let mut audio = VecAudioSink::with_capacity_frames(65_536);
        run_frames(&mut m, 25, &InputFrame::neutral(), &mut fb, &mut audio);

        let opm_irqs = read_be_u32(&m.bus().main_ram, 0x10020);
        let timerc_irqs = read_be_u32(&m.bus().main_ram, 0x10024);
        let dmac_retriggers = read_be_u32(&m.bus().main_ram, 0x10028);
        assert!(
            opm_irqs >= 10,
            "{profile:?} YM2151 OPM Timer IRQ counter too low: {opm_irqs}"
        );
        assert!(
            timerc_irqs >= 10,
            "{profile:?} MC68901 MFP Timer C IRQ counter too low: {timerc_irqs}"
        );
        assert!(
            dmac_retriggers >= 1,
            "{profile:?} HD63450 DMAC Ch3 ADPCM must complete & retrigger (got {dmac_retriggers})"
        );

        let samples = audio.samples();
        assert!(
            samples.len() > 20_000,
            "{profile:?} expected 48 kHz audio frames, got {} samples",
            samples.len()
        );
        let peak = samples.iter().fold(0.0f32, |acc, &s| acc.max(s.abs()));
        assert!(
            peak > 0.05 && peak <= 1.0,
            "{profile:?} audio peak out of audible normalized range: {peak}"
        );
        assert!(count_non_black_pixels(fb.buffer(0).unwrap()) > 30_000);
    }
}

#[test]
fn open_images4_and_5_hle_iocs_kanji_and_writable_xdf_dim_fdd() {
    let Some(dir) = find_x68k_test_suites_dir() else {
        eprintln!("skipping open_images4_5: local/test-suites/x68k not present");
        return;
    };
    for (filename, profile) in [
        ("open/x68k-hle-iocs-kanji-fdd.xdf", X68kProfile::X68000Ace),
        ("open/x68k-hle-iocs-kanji-fdd.dim", X68kProfile::X68000Xvi),
    ] {
        let path = dir.join(filename);
        if !path.is_file() {
            eprintln!("skipping {filename}: not found");
            return;
        }
        let bytes = std::fs::read(&path).expect("read fdd image");
        let mut m = X68kMachine::for_profile(profile);
        m.mount_media(
            media_slots::FDD0,
            Box::new(MemoryBlockStorage::new_writable(bytes.clone())),
        )
        .expect("mount fdd");

        let mut fb = OwnedFramebuffer::new_single(1024, 512);
        let mut audio = VecAudioSink::with_capacity_frames(4096);
        let mut inp = InputFrame::neutral();
        inp.set_button(0, button_bits::A | button_bits::RIGHT, true);
        inp.pointer_flags = pointer_flags::ACTIVE | pointer_flags::RELATIVE;
        inp.pointer_x = 12;
        inp.pointer_y = -7;
        inp.pointer_buttons = 1;
        run_frames(&mut m, 10, &inp, &mut fb, &mut audio);

        let sig = read_be_u32(&m.bus().main_ram, 0x10000);
        let pass_mask = read_be_u32(&m.bus().main_ram, 0x10004);
        assert_eq!(sig, 0x494F_4353, "{filename} IOCS signature mismatch");
        assert_eq!(
            pass_mask, 0x0000_003F,
            "{filename} all 6 IOCS checks (CRTMOD/PAL/PRINT/FNTGET/JOY+MS/FDD RW) must pass: 0x{pass_mask:08X}"
        );
        // Verify joypad & mouse queries captured host input
        let joy0 = read_be_u32(&m.bus().main_ram, 0x10030);
        assert_eq!(joy0 & 0x28, 0x00, "P1 A+RIGHT active-low bits must be 0");
        assert!(
            m.bus().fdc.is_dirty(),
            "{filename} FDD write must mark dirty"
        );
        let exported = m.export_media_bytes(media_slots::FDD0);
        assert_eq!(exported.len(), bytes.len());
        assert_ne!(
            exported, bytes,
            "exported FDD image must contain written sectors"
        );
        assert!(count_non_black_pixels(fb.buffer(0).unwrap()) > 50_000);
    }
}

#[test]
fn open_image6_hle_iocs_cow_hdd_and_wcov_overlay_roundtrip() {
    let Some(dir) = find_x68k_test_suites_dir() else {
        eprintln!("skipping open_image6: local/test-suites/x68k not present");
        return;
    };
    let path = dir.join("open/x68k-hle-iocs-cow-hdd.hdf");
    if !path.is_file() {
        eprintln!("skipping open_image6: {} not found", path.display());
        return;
    }
    let bytes = std::fs::read(&path).expect("read hdf image");

    for profile in [X68kProfile::X68000Xvi, X68kProfile::X68030] {
        let mut m = X68kMachine::for_profile(profile);
        // Mount immutable read-only base image so ALL writes prove CowBlockStorage works on read-only bases!
        m.mount_media(
            media_slots::HDD0,
            Box::new(MemoryBlockStorage::new_read_only(bytes.clone())),
        )
        .expect("mount hdf");

        let mut fb = OwnedFramebuffer::new_single(1024, 512);
        let mut audio = VecAudioSink::with_capacity_frames(4096);
        run_frames(&mut m, 10, &InputFrame::neutral(), &mut fb, &mut audio);

        let sig = read_be_u32(&m.bus().main_ram, 0x10000);
        let pass_mask = read_be_u32(&m.bus().main_ram, 0x10004);
        assert_eq!(sig, 0x494F_4353, "{profile:?} HDD IOCS signature mismatch");
        assert_eq!(
            pass_mask, 0x0000_003F,
            "{profile:?} HDD all 6 IOCS checks must pass: 0x{pass_mask:08X}"
        );

        let stats_json = m.cow_stats_json();
        assert!(stats_json.contains("\"mounted\":true"));
        assert!(
            stats_json.contains("\"dirty_block_count\":2"),
            "{stats_json}"
        );
        assert!(stats_json.contains("\"dirty\":true"), "{stats_json}");

        // Export WCOV v1 sparse overlay -> reset -> verify base untouched -> re-import -> verify written!
        let wcov = m.export_cow_overlay();
        assert!(wcov.len() >= WCOV_HEADER_LEN);
        assert_eq!(&wcov[0..4], &WCOV_MAGIC);

        m.reset_cow_overlay();
        let mut check_a = [0u8; 4];
        m.bus_mut()
            .hdd
            .read_bytes_at(0x2000, &mut check_a)
            .expect("read base block A");
        assert_eq!(
            &check_a, b"COWH",
            "reset overlay must restore clean base image"
        );

        m.import_cow_overlay(&wcov).expect("import WCOV overlay");
        m.bus_mut()
            .hdd
            .read_bytes_at(0x2000, &mut check_a)
            .expect("read restored block A");
        let mut check_b = [0u8; 4];
        m.bus_mut()
            .hdd
            .read_bytes_at(0x3000, &mut check_b)
            .expect("read restored block B");
        assert_eq!(&check_a, b"COWW");
        assert_eq!(&check_b, b"HDOK");
    }
}

#[test]
fn byo_buffis_testipl_boots_and_renders_cleanly() {
    let Some(dir) = find_x68k_test_suites_dir() else {
        eprintln!("skipping testipl: local/test-suites/x68k not present");
        return;
    };
    let path = dir.join("testipl/testipl.dat");
    if !path.is_file() {
        eprintln!("skipping testipl: {} not found", path.display());
        return;
    }
    let rom = std::fs::read(&path).expect("read testipl.dat");
    assert_eq!(rom.len(), 128 * 1024);

    let mut m = X68kMachine::for_profile(X68kProfile::X68000Xvi);
    // 2 MiB completes full word-by-word Main RAM memory scan quickly while exercising all 18 tests.
    m.set_ram_mb(2);
    m.mount_firmware(firmware_ids::IPL, rom)
        .expect("mount BYO x68k-ipl");
    assert!(m.bus().using_byo_ipl);

    let mut fb = OwnedFramebuffer::new_single(1024, 512);
    let mut audio = VecAudioSink::with_capacity_frames(4096);
    run_frames(&mut m, 600, &InputFrame::neutral(), &mut fb, &mut audio);

    let meta = fb.meta(0).expect("meta");
    let lit = count_non_black_pixels(fb.buffer(0).unwrap());
    let tvram = &m.bus().video.tvram;
    // buffis/x68k-testipl stores failed test count at TVRAM scratch $E7FF04 (u16 BE)
    // and detected Main RAM byte size at $E7FF14 (u32 BE).
    let fail_count = u16::from_be_bytes([tvram[0x7FF04], tvram[0x7FF05]]);
    let detected_ram = u32::from_be_bytes([
        tvram[0x7FF14],
        tvram[0x7FF15],
        tvram[0x7FF16],
        tvram[0x7FF17],
    ]);
    eprintln!(
        "[testipl] frame=600 PC=0x{:08X} SR=0x{:04X} res={}x{} lit_px={} detected_ram=0x{:08X} fail_count={}",
        m.cpu().pc(),
        m.cpu().sr(),
        meta.width,
        meta.height,
        lit,
        detected_ram,
        fail_count,
    );
    assert_eq!((meta.width, meta.height), (768, 512));
    assert!(
        lit > 10_000,
        "buffis/x68k-testipl must render visible POST output on TVRAM (got {lit} lit px)"
    );
    assert_eq!(
        detected_ram, 0x0020_0000,
        "buffis/x68k-testipl must detect exact 2 MiB Main RAM"
    );
    // 17/18 hardware checks pass OK (MFP, CRTC, RTC, RTC osc, DMAC, OPM, PPI, FDC, SCSI MB89352,
    // ROM checksum, TVRAM, GVRAM, Sprite RAM, SRAM signature, Main RAM size, Main RAM, Main RAM vs SRAM);
    // the sole expected failure is the proprietary Sharp CGROM checksum when using embedded HLE jis-font.
    assert_eq!(
        fail_count, 1,
        "expected only 1 failure (proprietary Sharp CGROM checksum), got {fail_count}"
    );

    // Clear BYO firmware and confirm seamless return to clean-room HLE IPL
    m.clear_firmware(firmware_ids::IPL)
        .expect("clear BYO x68k-ipl");
    assert!(!m.bus().using_byo_ipl);
}

#[test]
fn savestate_split_run_rewind_cheats_debug_and_wasm_abi() {
    // 1) SaveState split-run bit-exactness + Rewind round-trip
    let Some(dir) = find_x68k_test_suites_dir() else {
        return;
    };
    let path = dir.join("open/x68k-video-crtc-cynthia-vicon.xdf");
    if !path.is_file() {
        return;
    }
    let bytes = std::fs::read(&path).expect("read image1");

    let mut m_full = X68kMachine::for_profile(X68kProfile::X68000Ace);
    m_full
        .mount_media(
            media_slots::FDD0,
            Box::new(MemoryBlockStorage::new_read_only(bytes.clone())),
        )
        .unwrap();
    let mut fb_full = OwnedFramebuffer::new_single(1024, 512);
    let mut audio_full = VecAudioSink::with_capacity_frames(65_536);
    run_frames(
        &mut m_full,
        20,
        &InputFrame::neutral(),
        &mut fb_full,
        &mut audio_full,
    );
    let full_fb_hash = xxhash64(fb_full.buffer(0).unwrap(), 0);
    let full_state_hash = xxhash64(
        &save_machine_state(&m_full, X68K_SCHEMA_VERSION, false).unwrap(),
        0,
    );

    let mut m_split = X68kMachine::for_profile(X68kProfile::X68000Ace);
    m_split
        .mount_media(
            media_slots::FDD0,
            Box::new(MemoryBlockStorage::new_read_only(bytes.clone())),
        )
        .unwrap();
    let mut fb_split = OwnedFramebuffer::new_single(1024, 512);
    let mut audio_split = VecAudioSink::with_capacity_frames(65_536);
    run_frames(
        &mut m_split,
        10,
        &InputFrame::neutral(),
        &mut fb_split,
        &mut audio_split,
    );
    let t0 = std::time::Instant::now();
    let mid_blob = save_machine_state(&m_split, X68K_SCHEMA_VERSION, true).unwrap();
    let save_ms = t0.elapsed().as_secs_f64() * 1000.0;
    assert_eq!(u16::from_le_bytes([mid_blob[8], mid_blob[9]]), 13);

    let mut m_restored = X68kMachine::for_profile(X68kProfile::X68000Ace);
    m_restored
        .mount_media(
            media_slots::FDD0,
            Box::new(MemoryBlockStorage::new_read_only(bytes.clone())),
        )
        .unwrap();
    load_machine_state(
        &mut m_restored,
        &mid_blob,
        X68K_SCHEMA_VERSION,
        SchemaPolicy::StrictExact,
        true,
    )
    .unwrap();
    let mut fb_restored = OwnedFramebuffer::new_single(1024, 512);
    let mut audio_restored = VecAudioSink::with_capacity_frames(65_536);
    run_frames(
        &mut m_restored,
        10,
        &InputFrame::neutral(),
        &mut fb_restored,
        &mut audio_restored,
    );
    let split_fb_hash = xxhash64(fb_restored.buffer(0).unwrap(), 0);
    let split_state_hash = xxhash64(
        &save_machine_state(&m_restored, X68K_SCHEMA_VERSION, false).unwrap(),
        0,
    );
    assert_eq!(
        full_fb_hash, split_fb_hash,
        "SaveState split-run video must be bit-exact"
    );
    assert_eq!(
        full_state_hash, split_state_hash,
        "SaveState split-run state must be bit-exact"
    );
    eprintln!(
        "[x68k savestate] compressed={} B save_ms={save_ms:.2}",
        mid_blob.len()
    );

    // 2) Adaptive Dirty-Page Rewind (stride 4) round-trip
    let mut rewind = RewindBuffer::new(RewindConfig {
        enabled: true,
        stride: 4,
        max_bytes: DEFAULT_REWIND_MAX_BYTES,
        schema_version: X68K_SCHEMA_VERSION,
    });
    let mut m_rw = X68kMachine::for_profile(X68kProfile::X68000Ace);
    m_rw.mount_media(
        media_slots::FDD0,
        Box::new(MemoryBlockStorage::new_read_only(bytes)),
    )
    .unwrap();
    let mut fb_rw = OwnedFramebuffer::new_single(1024, 512);
    let mut null_audio = NullAudioSink::new();
    let mut hashes = Vec::new();
    for f in 1..=12u64 {
        let inp = InputFrame::neutral();
        let mut ctx = FrameContext::new(&inp, &mut fb_rw, &mut null_audio);
        m_rw.run_frame(&mut ctx).unwrap();
        rewind.record_machine_frame(&mut m_rw, f, inp).unwrap();
        hashes.push(xxhash64(fb_rw.buffer(0).unwrap(), 0));
    }
    assert!(rewind.memory_usage_bytes() <= DEFAULT_REWIND_MAX_BYTES);
    let landed = rewind.rewind_frames(5, &mut m_rw, &mut fb_rw).unwrap();
    assert_eq!(landed, 7);
    assert_eq!(xxhash64(fb_rw.buffer(0).unwrap(), 0), hashes[6]);

    // 3) 24-bit Main RAM, 32-bit High RAM, and CoW IPL ROM Cheats + DebugInspector
    let mut m_030 = X68kMachine::for_profile(X68kProfile::X68030);
    let mut cheats = CheatEngine::new();
    cheats
        .parse_and_add(SystemId::X68k, "Main24", "001234:16:ABCD")
        .unwrap();
    cheats
        .parse_and_add(SystemId::X68k, "High32", "01:02001000:32:DEADBEEF")
        .unwrap();
    cheats
        .parse_and_add(SystemId::X68k, "IplCow", "ROM:00FF0010:4E=4E")
        .unwrap();
    m_030.sync_cheats(cheats.table());
    let mut fb_030 = OwnedFramebuffer::new_single(1024, 512);
    let mut audio_030 = VecAudioSink::with_capacity_frames(4096);
    run_frames(
        &mut m_030,
        1,
        &InputFrame::neutral(),
        &mut fb_030,
        &mut audio_030,
    );
    assert_eq!(
        u16::from_be_bytes([m_030.bus().main_ram[0x1234], m_030.bus().main_ram[0x1235]]),
        0xABCD
    );
    assert_eq!(
        u32::from_be_bytes(m_030.bus().high_ram[0x1000..0x1004].try_into().unwrap()),
        0xDEAD_BEEF
    );

    // DebugInspector checks on X68030 (PMMU + FPU regs, disasm, memory, breakpoints)
    assert_eq!(m_030.cpu_count(), 1);
    let regs = m_030.read_registers(0);
    assert!(regs.iter().any(|r| r.name == "VBR"));
    assert!(regs.iter().any(|r| r.name == "TC"));
    assert!(regs.iter().any(|r| r.name == "FPCR"));
    assert_eq!(m_030.memory_regions().len(), 10);
    let dis = m_030.disassemble(0, 0x00FF_0210, 2);
    assert_eq!(dis.len(), 2);
    let mut high_peek = [0u8; 4];
    assert_eq!(m_030.read_memory(1, 0x1000, &mut high_peek), 4);
    assert_eq!(u32::from_be_bytes(high_peek), 0xDEAD_BEEF);
    let bp = m_030.set_breakpoint(0, 0x00FF_0210, BreakpointKind::Execute);
    assert_eq!(m_030.list_breakpoints().len(), 1);
    m_030.clear_breakpoint(bp);
    assert!(m_030.list_breakpoints().is_empty());
    let vsnap = m_030.inspect_video_state();
    assert_eq!(vsnap.layers.len(), 5);
    assert_eq!(vsnap.palettes_rgba.len(), 512);

    // 4) WasmulatorX68k ABI + >64 MiB sparse CoW host HDD streaming
    let mut wasm = WasmulatorX68k::new();
    wasm.run_frame(0.5, true).unwrap();
    assert!(wasm.rewind_memory_bytes() > 0);
    wasm.set_x68k_profile("x68030");
    assert_eq!(
        wasm.rewind_memory_bytes(),
        0,
        "set_x68k_profile must clear native rewind"
    );
    wasm.run_frame(0.5, true).unwrap();
    assert!(wasm.rewind_memory_bytes() > 0);
    wasm.set_x68k_ram_mb(8);
    assert_eq!(
        wasm.rewind_memory_bytes(),
        0,
        "set_x68k_ram_mb must clear native rewind"
    );
    wasm.set_x68k_video_options(true, true, false, true, true);
    assert_eq!(wasm.bridge().machine().ram_mb(), 8);
    assert_eq!(wasm.bridge().machine().profile(), X68kProfile::X68030);

    // Verify 128 MiB >64 MiB sparse CoW Host HDD mounts without allocating 128 MiB RAM!
    struct Synthetic128MiBHdd;
    impl HostBlockCallbacks for Synthetic128MiBHdd {
        fn read_at(
            &mut self,
            _handle: u32,
            offset: u64,
            out: &mut [u8],
        ) -> Result<usize, wasmulator_core_api::StorageError> {
            for (i, dst) in out.iter_mut().enumerate() {
                *dst = ((offset + i as u64) & 0xFF) as u8;
            }
            Ok(out.len())
        }
        fn write_at(
            &mut self,
            _handle: u32,
            _offset: u64,
            _data: &[u8],
        ) -> Result<usize, wasmulator_core_api::StorageError> {
            Err(wasmulator_core_api::StorageError::ReadOnly)
        }
        fn flush(&mut self, _handle: u32) -> Result<(), wasmulator_core_api::StorageError> {
            Ok(())
        }
    }

    let mut bridge = WasmMachineBridge::new(X68kMachine::new(), X68K_SCHEMA_VERSION);
    bridge
        .mount_host_media(
            media_slots::HDD0,
            7,
            128 * 1024 * 1024,
            false,
            Synthetic128MiBHdd,
        )
        .expect("mount 128 MiB >64 MiB HDD");
    bridge
        .machine_mut()
        .bus_mut()
        .hdd
        .write_bytes_at(100 * 1024 * 1024 + 512, b"SPARSE-COW-128M")
        .expect("CoW write into 128 MiB read-only host base");
    let mut verify = [0u8; 15];
    bridge
        .machine_mut()
        .bus_mut()
        .hdd
        .read_bytes_at(100 * 1024 * 1024 + 512, &mut verify)
        .expect("CoW readback");
    assert_eq!(&verify, b"SPARSE-COW-128M");
    let stats = bridge.machine().cow_stats_json();
    assert!(stats.contains("\"base_byte_length\":134217728"), "{stats}");
    assert!(stats.contains("\"dirty_block_count\":1"), "{stats}");
    assert_eq!(X68030_HIGH_RAM_BASE, 0x0200_0000);
    let _ = InterlaceField::Progressive;
}

#[test]
fn crtc_dynamic_resolutions_interlace_and_tvram_fast_ops() {
    let mut m = X68kMachine::for_profile(X68kProfile::X68000Xvi);
    let mut fb = OwnedFramebuffer::new_single(1024, 512);
    let mut audio = NullAudioSink::new();
    // Run 1 frame so HLE IPL completes initial boot setup before reprogramming CRTC
    let neutral = InputFrame::neutral();
    {
        let mut ctx = FrameContext::new(&neutral, &mut fb, &mut audio);
        m.run_frame(&mut ctx).unwrap();
    }

    // Verify dynamic active resolutions: 256x256, 512x512, 768x512, 1024x512, and interlaced
    let modes = [
        // (r20, h_chars, v_lines, expected_w, expected_h, interlaced)
        (0x0000u16, 32u16, 256u16, 256u16, 256u16, false), // 256x256 15 kHz progressive
        (0x0015u16, 64u16, 512u16, 512u16, 512u16, false), // 512x512 31 kHz progressive
        (0x0016u16, 96u16, 512u16, 768u16, 512u16, false), // 768x512 31 kHz progressive
        (0x0417u16, 128u16, 512u16, 1024u16, 512u16, false), // 1024x512 progressive
        (0x0019u16, 64u16, 512u16, 512u16, 512u16, true),  // 512x512 interlaced (v_mode = 2)
    ];
    for (r20, h_chars, v_lines, expected_w, expected_h, interlaced) in modes {
        m.bus_mut().write16(0x00E8_0028, r20);
        m.bus_mut().write16(0x00E8_0004, 16);
        m.bus_mut().write16(0x00E8_0006, 16 + h_chars);
        m.bus_mut().write16(0x00E8_000C, 32);
        m.bus_mut().write16(0x00E8_000E, 32 + v_lines);
        let mut ctx = FrameContext::new(&neutral, &mut fb, &mut audio);
        m.run_frame(&mut ctx).unwrap();
        let meta = fb.meta(0).unwrap();
        assert_eq!((meta.width, meta.height), (expected_w, expected_h));
        if interlaced {
            let f1 = meta.field;
            let mut ctx2 = FrameContext::new(&neutral, &mut fb, &mut audio);
            m.run_frame(&mut ctx2).unwrap();
            let f2 = fb.meta(0).unwrap().field;
            assert!(
                matches!(
                    (f1, f2),
                    (InterlaceField::Even, InterlaceField::Odd)
                        | (InterlaceField::Odd, InterlaceField::Even)
                ),
                "interlaced mode must alternate Even/Odd fields (got {f1:?}, {f2:?})"
            );
        } else {
            assert_eq!(meta.field, InterlaceField::Progressive);
        }
    }

    // TVRAM parallel plane write (CRTC R21) + bit mask (CRTC R23)
    // Enable simultaneous write to planes 0 and 2 (bit 9 + bits 4,6 = 0x0250) + R23 bitmask (bit 8 = 0x0100)
    m.bus_mut().write16(0x00E8_002A, 0x0350); // R21: bit 9 = parallel write, bit 8 = bitmask, bits 4..7 = plane mask
    m.bus_mut().write16(0x00E8_002E, 0x000F); // R23: protect bits 0..3
    m.bus_mut().video.tvram.fill(0);
    m.bus_mut().write16(0x00E0_0000, 0xABCD);
    assert_eq!(
        u16::from_be_bytes([m.bus().video.tvram[0], m.bus().video.tvram[1]]),
        0xABC0,
        "plane 0 parallel write must apply R23 mask"
    );
    assert_eq!(
        u16::from_be_bytes([
            m.bus().video.tvram[128 * 1024],
            m.bus().video.tvram[128 * 1024 + 1]
        ]),
        0x0000,
        "plane 1 not in R21 mask must remain untouched"
    );
    assert_eq!(
        u16::from_be_bytes([
            m.bus().video.tvram[2 * 128 * 1024],
            m.bus().video.tvram[2 * 128 * 1024 + 1]
        ]),
        0xABC0,
        "plane 2 in R21 mask must receive simultaneous write"
    );

    // CRTC R22 + $E80481 4-line text raster copy (copy raster block 0 -> block 4)
    m.bus_mut().write16(0x00E8_002A, 0x0001); // Plane 0 enabled for copy
    m.bus_mut().write16(0x00E8_002C, 0x0004); // R22: src=0, dst=4 (lines 16..19)
    m.bus_mut().write8(0x00E8_0481, 0x08); // Trigger raster copy
    let dst_off = 16 * 128;
    assert_eq!(
        u16::from_be_bytes([
            m.bus().video.tvram[dst_off],
            m.bus().video.tvram[dst_off + 1]
        ]),
        0xABC0,
        "CRTC R22+$E80481 4-line raster copy must duplicate text lines"
    );
}

#[test]
fn dmac_array_and_linked_array_chaining_with_vectored_irq() {
    let mut m = X68kMachine::for_profile(X68kProfile::X68000Xvi);
    m.bus_mut().disable_rom_overlay();

    // Populate two source buffers in Main RAM
    m.bus_mut().main_ram[0x20000..0x20004].copy_from_slice(b"ABCD");
    m.bus_mut().main_ram[0x20100..0x20104].copy_from_slice(b"EFGH");

    // 1) Array Chaining (OCR CHAIN = 10 -> 0x08) on Channel 2 (base $E84080)
    // Array table at $21000: two 6-byte entries [MAR: u32, MTC: u16]
    let tbl = 0x21000usize;
    m.bus_mut().main_ram[tbl..tbl + 4].copy_from_slice(&0x0002_0000u32.to_be_bytes());
    m.bus_mut().main_ram[tbl + 4..tbl + 6].copy_from_slice(&4u16.to_be_bytes());
    m.bus_mut().main_ram[tbl + 6..tbl + 10].copy_from_slice(&0x0002_0100u32.to_be_bytes());
    m.bus_mut().main_ram[tbl + 10..tbl + 12].copy_from_slice(&4u16.to_be_bytes());

    let ch2 = 0x00E8_4080u32;
    m.bus_mut().write8(ch2, 0xFF); // Clear CSR
    m.bus_mut().write8(ch2 + 0x04, 0x08); // DCR: DPS=1 (16-bit memory port)
    m.bus_mut().write8(ch2 + 0x05, 0x08); // OCR: byte, array chain (CHAIN=10), M->D
    m.bus_mut().write8(ch2 + 0x06, 0x05); // SCR: MAR++, DAR++
    m.bus_mut().write8(ch2 + 0x25, 0x6A); // NIV = $6A
    m.bus_mut().write16(ch2 + 0x1A, 2); // BTC = 2 blocks
    m.bus_mut().write16(ch2 + 0x14, 0x0002); // DAR hi
    m.bus_mut().write16(ch2 + 0x16, 0x2000); // DAR lo ($22000)
    m.bus_mut().write16(ch2 + 0x1C, 0x0002); // BAR hi
    m.bus_mut().write16(ch2 + 0x1E, 0x1000); // BAR lo ($21000)
    m.bus_mut().write8(ch2 + 0x07, 0x88); // CCR: STR + INT

    assert_eq!(&m.bus().main_ram[0x22000..0x22008], b"ABCDEFGH");
    assert_eq!(
        m.bus().irq_level(),
        3,
        "DMAC completion must assert Level-3 IRQ"
    );
    assert_eq!(
        m.bus_mut().ack_irq(3),
        Some(0x6A),
        "DMAC must return programmed NIV vector"
    );

    // 2) Linked-Array Chaining (OCR CHAIN = 11 -> 0x0C) on Channel 2
    // Node 1 at $21200 -> Node 2 at $21220 -> NULL
    let n1 = 0x21200usize;
    m.bus_mut().main_ram[n1..n1 + 4].copy_from_slice(&0x0002_0100u32.to_be_bytes());
    m.bus_mut().main_ram[n1 + 4..n1 + 6].copy_from_slice(&4u16.to_be_bytes());
    m.bus_mut().main_ram[n1 + 6..n1 + 10].copy_from_slice(&0x0002_1220u32.to_be_bytes());

    let n2 = 0x21220usize;
    m.bus_mut().main_ram[n2..n2 + 4].copy_from_slice(&0x0002_0000u32.to_be_bytes());
    m.bus_mut().main_ram[n2 + 4..n2 + 6].copy_from_slice(&4u16.to_be_bytes());
    m.bus_mut().main_ram[n2 + 6..n2 + 10].copy_from_slice(&0u32.to_be_bytes());

    m.bus_mut().write8(ch2, 0xFF);
    m.bus_mut().write8(ch2 + 0x05, 0x0C); // OCR: linked-array chain (CHAIN=11)
    m.bus_mut().write16(ch2 + 0x14, 0x0002);
    m.bus_mut().write16(ch2 + 0x16, 0x3000); // DAR = $23000
    m.bus_mut().write16(ch2 + 0x1C, 0x0002);
    m.bus_mut().write16(ch2 + 0x1E, 0x1200); // BAR = $21200
    m.bus_mut().write8(ch2 + 0x07, 0x88); // CCR: STR + INT

    assert_eq!(&m.bus().main_ram[0x23000..0x23008], b"EFGHABCD");
    assert_eq!(m.bus_mut().ack_irq(3), Some(0x6A));
}

#[test]
fn scc_bus_mouse_3byte_protocol_and_mfp_keyboard_matrix_scancodes() {
    let mut m = X68kMachine::for_profile(X68kProfile::X68000Xvi);

    // Feed mouse delta & buttons + keyboard make/break via InputFrame
    let mut inp = InputFrame::neutral();
    inp.pointer_flags = pointer_flags::ACTIVE | pointer_flags::RELATIVE;
    inp.pointer_x = -15;
    inp.pointer_y = 22;
    inp.pointer_buttons = 0x03; // Left + Right
                                // X68000 scan code $1E ('A') -> matrix row (0x1E >> 3) = 3, col (0x1E & 7) = 6
    inp.set_matrix_key(0x1E >> 3, 0x1E & 7, true);
    m.bus_mut().scc.update_from_input_frame(&inp);
    m.bus_mut().mfp.update_keyboard_matrix(&inp.keyboard_matrix);

    // Verify MFP USART received make scan code $1E
    assert_eq!(m.bus_mut().mfp.read_reg(0x17), 0x1E);
    // Release $1E -> break scan code $9E (0x80 | 0x1E)
    let neutral = InputFrame::neutral();
    m.bus_mut()
        .mfp
        .update_keyboard_matrix(&neutral.keyboard_matrix);
    assert_eq!(m.bus_mut().mfp.read_reg(0x17), 0x9E);

    // Poll Z8530 SCC Ch B ($E98001 Ctrl, $E98003 Data) via RTS high->low edge (WR5 bit 1)
    m.bus_mut().write8(0x00E9_8001, 5);
    m.bus_mut().write8(0x00E9_8001, 0x02); // RTS = 1
    m.bus_mut().write8(0x00E9_8001, 5);
    m.bus_mut().write8(0x00E9_8001, 0x00); // RTS = 0 -> triggers 3-byte packet

    let rr0 = m.bus_mut().read8(0x00E9_8001);
    assert_ne!(rr0 & 0x01, 0, "SCC Ch B RR0 RX Available must be set");
    let status = m.bus_mut().read8(0x00E9_8003);
    let dx = m.bus_mut().read8(0x00E9_8003) as i8;
    let dy = m.bus_mut().read8(0x00E9_8003) as i8;
    assert_eq!(status & 0x03, 0x03, "Left+Right mouse buttons must match");
    assert_ne!(status & 0x10, 0, "negative dx sign bit must be set");
    assert_eq!(dx, -15);
    assert_eq!(dy, 22);
}

#[test]
fn wmov_v2_movie_record_and_bit_exact_replay() {
    let mut movie = WmovMovie::new(SystemId::X68k, [0x68u8; 32]);
    let mut m1 = X68kMachine::for_profile(X68kProfile::X68000Ace);
    let mut fb1 = OwnedFramebuffer::new_single(1024, 512);
    let mut audio1 = VecAudioSink::with_capacity_frames(8192);

    for f in 0..8u32 {
        let mut inp = InputFrame::neutral();
        if f % 2 == 0 {
            inp.set_button(0, button_bits::A | button_bits::UP, true);
        }
        movie.push_frame(inp);
        let mut ctx = FrameContext::new(&inp, &mut fb1, &mut audio1);
        m1.run_frame(&mut ctx).unwrap();
    }
    let blob = movie.encode().expect("encode WMOV v2");

    let decoded = WmovMovie::decode(&blob).expect("decode WMOV v2");
    assert_eq!(decoded.header.system_id, SystemId::X68k);
    assert_eq!(decoded.total_frames(), 8);
    let mut player = WmovPlayer::new(decoded);

    let mut m2 = X68kMachine::for_profile(X68kProfile::X68000Ace);
    let mut fb2 = OwnedFramebuffer::new_single(1024, 512);
    let mut audio2 = VecAudioSink::with_capacity_frames(8192);
    while let Some(inp) = player.next_frame() {
        let mut ctx = FrameContext::new(&inp, &mut fb2, &mut audio2);
        m2.run_frame(&mut ctx).unwrap();
    }

    assert_eq!(
        xxhash64(fb1.buffer(0).unwrap(), 0),
        xxhash64(fb2.buffer(0).unwrap(), 0),
        "WMOV v2 replay framebuffer must be bit-exact"
    );
    assert_eq!(
        audio1.samples().len(),
        audio2.samples().len(),
        "WMOV v2 replay audio length must match"
    );
}

#[test]
fn dual_fdd_hot_swap_and_invalid_byo_firmware_rejection() {
    let mut m = X68kMachine::for_profile(X68kProfile::X68000Xvi);
    let disk0 = vec![0x11u8; 1_261_568];
    let disk1 = vec![0x22u8; 1_261_568];

    m.mount_media(
        media_slots::FDD0,
        Box::new(MemoryBlockStorage::new_writable(disk0.clone())),
    )
    .expect("mount FDD0");
    m.mount_media(
        media_slots::FDD1,
        Box::new(MemoryBlockStorage::new_writable(disk1.clone())),
    )
    .expect("mount FDD1");
    assert_eq!(m.export_media_bytes(media_slots::FDD0)[0], 0x11);
    assert_eq!(m.export_media_bytes(media_slots::FDD1)[0], 0x22);

    // Live hot-swap FDD1 without resetting machine
    let disk1b = vec![0x33u8; 1_261_568];
    m.mount_media(
        media_slots::FDD1,
        Box::new(MemoryBlockStorage::new_writable(disk1b)),
    )
    .expect("hot-swap FDD1");
    assert_eq!(m.export_media_bytes(media_slots::FDD1)[0], 0x33);

    // Invalid BYO firmware sizes & unknown IDs must be rejected cleanly
    assert!(m
        .mount_firmware(firmware_ids::IPL, vec![0u8; 64 * 1024])
        .is_err());
    assert!(m
        .mount_firmware(firmware_ids::CGROM, vec![0u8; 1024])
        .is_err());
    assert!(m
        .mount_firmware(firmware_ids::SCSI, vec![0u8; 4096])
        .is_err());
    assert!(m.mount_firmware("x68k-unknown", vec![0u8; 128]).is_err());
}

#[test]
fn x68030_12mib_savestate_latency_and_stride6_rewind_cap() {
    let mut m = X68kMachine::for_profile(X68kProfile::X68030);
    m.set_ram_mb(12);
    assert_eq!(m.bus().main_ram.len(), 12 * 1024 * 1024);

    let mut fb = OwnedFramebuffer::new_single(1024, 512);
    let mut audio = NullAudioSink::new();
    let mut rewind = RewindBuffer::new(RewindConfig {
        enabled: true,
        stride: 6,
        max_bytes: DEFAULT_REWIND_MAX_BYTES,
        schema_version: X68K_SCHEMA_VERSION,
    });

    for f in 1..=18u64 {
        let inp = InputFrame::neutral();
        let mut ctx = FrameContext::new(&inp, &mut fb, &mut audio);
        m.run_frame(&mut ctx).unwrap();
        rewind.record_machine_frame(&mut m, f, inp).unwrap();
    }

    assert!(
        rewind.memory_usage_bytes() <= DEFAULT_REWIND_MAX_BYTES,
        "12 MiB X68030 stride-6 rewind must stay under 64 MiB cap (got {} B)",
        rewind.memory_usage_bytes()
    );
    let landed = rewind.rewind_frames(6, &mut m, &mut fb).unwrap();
    assert_eq!(landed, 12);

    // Measure compressed WMLT SaveState latency on 12 MiB X68030
    let t0 = std::time::Instant::now();
    let blob = save_machine_state(&m, X68K_SCHEMA_VERSION, true).unwrap();
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    eprintln!(
        "[x68030 12MiB savestate] compressed={} B save_ms={elapsed_ms:.2}",
        blob.len()
    );
    // Strict <= 30 ms budget in release mode (checked unconditionally here; debug is slower)
    #[cfg(not(debug_assertions))]
    assert!(
        elapsed_ms <= 30.0,
        "12 MiB X68030 compressed SaveState must complete in <= 30 ms (took {elapsed_ms:.2} ms)"
    );
}

#[test]
fn regressions_hdd_sram_unit_count_pmmu_cow_rom_cheat_and_live_msp() {
    // 1) HDD0 SRAM unit count ($ED003A) stays 1 after mount_media(HDD0) and across Hard reset
    let mut m_hdd = X68kMachine::for_profile(X68kProfile::X68000Xvi);
    assert_eq!(m_hdd.bus().sram[0x3A], 0);
    m_hdd
        .mount_media(
            media_slots::HDD0,
            Box::new(MemoryBlockStorage::new_read_only(vec![0u8; 64 * 1024])),
        )
        .expect("mount HDD0");
    assert_eq!(
        m_hdd.bus().sram[0x3A],
        1,
        "$ED003A must remain 1 after mount_media(HDD0) triggers Hard reset"
    );
    m_hdd.reset(ResetKind::Hard);
    assert_eq!(
        m_hdd.bus().sram[0x3A],
        1,
        "$ED003A must remain 1 across subsequent Hard resets while HDD0 is mounted"
    );
    m_hdd.eject_media(media_slots::HDD0).expect("eject HDD0");
    assert_eq!(m_hdd.bus().sram[0x3A], 0);
    m_hdd.reset(ResetKind::Hard);
    assert_eq!(m_hdd.bus().sram[0x3A], 0);

    // 2) CoW IPL ROM cheat survives MC68030 PFLUSHA invalidation & invalidation counts strictly once
    let mut m_030 = X68kMachine::for_profile(X68kProfile::X68030);
    let target_addr = 0x00FE_0010u32;
    let orig_byte = m_030.bus().ipl_rom[0x10];
    let patched_byte = orig_byte ^ 0xA5;

    let mut cheats = CheatEngine::new();
    cheats
        .parse_and_add(
            SystemId::X68k,
            "IplPmmuTest",
            &format!("ROM:{target_addr:08X}:{patched_byte:02X}={orig_byte:02X}"),
        )
        .unwrap();
    m_030.sync_cheats(cheats.table());
    assert_eq!(m_030.bus().peek_bus8(target_addr), patched_byte);
    assert_eq!(m_030.bus().ipl_rom[0x10], orig_byte);

    // Place PFLUSHA (0xF000 0x2400) in Main RAM at $0001_0000 and step one instruction
    m_030.bus_mut().disable_rom_overlay();
    m_030.bus_mut().main_ram[0x10000..0x10004].copy_from_slice(&[0xF0, 0x00, 0x24, 0x00]);
    assert!(m_030.write_register(0, "SR", 0x2700)); // Supervisor mode
    assert!(m_030.write_register(0, "PC", 0x0001_0000));
    let before_inval = m_030.bus().mmu_invalidations;

    let mut fb = OwnedFramebuffer::new_single(1024, 512);
    let mut audio = NullAudioSink::new();
    let neutral = InputFrame::neutral();
    let mut ctx = FrameContext::new(&neutral, &mut fb, &mut audio);
    m_030
        .step_instruction(&mut ctx, None)
        .expect("step PFLUSHA");

    assert_eq!(
        m_030.bus().mmu_invalidations,
        before_inval + 1,
        "PFLUSHA must increment mmu_invalidations strictly once (no double-count)"
    );
    assert_eq!(
        m_030.bus().peek_bus8(target_addr),
        patched_byte,
        "CoW IPL ROM cheat must survive MC68030 PMMU Fastmem invalidation"
    );
    assert_eq!(
        m_030.bus().ipl_rom[0x10],
        orig_byte,
        "backing IPL ROM must remain immutable under CoW cheat"
    );

    // 3) DebugInspector::read_registers returns live MSP when SR.S == 1 && SR.M == 1 (Master state)
    assert!(m_030.write_register(0, "SR", 0x3700)); // S=1 (bit 13), M=1 (bit 12)
    assert!(m_030.write_register(0, "A7", 0x0008_4320));
    let regs = m_030.read_registers(0);
    let msp_val = regs
        .iter()
        .find(|r| r.name == "MSP")
        .expect("MSP register present")
        .value;
    assert_eq!(
        msp_val, 0x0008_4320,
        "DebugInspector MSP must reflect live A7 in Master state (SR.S=1 && SR.M=1)"
    );
}
