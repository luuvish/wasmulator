// SPDX-License-Identifier: MIT
//! End-to-end integration tests wiring `wasmulator-cli` against the real `wasmulator-psp` core:
//! - `.iso`/`.cso`/`.pbp`/`.elf`/`.prx` auto-detection without `--system` + no-media synthetic boot
//! - Headless `run` (`480×272` PNG frame dump, 48 kHz stereo WAV audio, `WGP1` `SHADER_PSP_GU`
//!   GPU stream dump, MIPS32 JSONL CPU trace, `--psp-3d-scale`, `--psp-wasm-jit`, `ms0:/` Slot 1
//!   persistence, and optional BYO `--firmware psp-font=...`)
//! - `compare` (`trace`, `frame` exact + 3D perceptual PSNR + heatmap, `audio`, `gpu`)
//! - `movie` (`WMOV` v2 & legacy v1 decode/export/import/replay with 2-axis analog stick axes)
//! - `cheats` (CWCheat static + multi-line `0x6` pointer + `0x4` multi-write + Raw + `@file`)
//! - `bench` (synthetic smoke ELF & explicit media; `>= 3.0x` realtime / `>= 180 FPS` in release)
//! - `test-suite` (declarative manifest with synthetic & file cases + 3D Dual Determinism split-run
//!   & stride-6 Dirty-Page Rewind)
//! - `gdb` MIPS32 Allegrex little-endian RSP wire session (`target.xml`, 72 regs, 32-bit memory,
//!   breakpoints, continue/step) and interactive REPL
//! - `tui` `480×272` 16:9 rendering (Kitty/Sixel/Half-Block), Allegrex GPR/FPU/VFPU inspector,
//!   HLE thread/module & GE stats, neutral buttons (`N/S/E/W/L/R/Start/Select/Home/Hold`), and
//!   2-axis analog stick controls
//! - Clean rejection of encrypted `~PSP` media (`CoreError::EncryptedMediaUnsupported`)
//! - 1.6 GiB (> 1.5 GiB) sparse UMD `.iso` streaming via `FileBlockStorage` without OOM.

#![cfg(feature = "sys-psp")]

use std::fs::{self, OpenOptions};
use std::io::{Cursor, Seek, SeekFrom, Write};
use std::path::PathBuf;
use std::time::Instant;

use crossterm::event::{KeyCode, KeyEvent, KeyModifiers};
use ratatui::backend::TestBackend;
use ratatui::Terminal;
use wasmulator_cli::bench::execute_bench;
use wasmulator_cli::cli::{
    BenchArgs, CompareArgs, CompareMode, MovieAction, RunArgs, TestSuiteArgs,
};
use wasmulator_cli::compare::{
    compare_audio, compare_frames, compare_gpu_commands, compare_traces, execute_compare,
    parse_trace_text, AudioCompareConfig, FrameCompareConfig, TraceCompareConfig,
};
use wasmulator_cli::factory::{
    mount_launch_assets, parse_cheat_specs, DefaultMachineFactory, MachineFactory,
    MachineLaunchConfig,
};
use wasmulator_cli::gdb::{frame_rsp_packet, parse_rsp_packet, run_interactive_repl, serve_gdb_io};
use wasmulator_cli::media_io::{read_rgba_png, read_wav};
use wasmulator_cli::movie_cmd::convert_movie;
use wasmulator_cli::run::{execute_run, run_machine};
use wasmulator_cli::test_suite::execute_test_suite;
use wasmulator_cli::tui::graphics::{encode_kitty_rgba, encode_sixel_rgba, GraphicsProtocol};
use wasmulator_cli::tui::state::TuiApp;
use wasmulator_cli::tui::ui::draw_tui;
use wasmulator_core_api::{button_bits, CoreError, InputFrame, SystemId, INPUT_FRAME_V1_BYTES};
use wasmulator_psp::{
    build_synthetic_smoke_elf, psp_ctrl, PspMachine, CSO_MAGIC, ENCRYPTED_PSP_MAGIC, PBP_MAGIC,
    PSP_SCREEN_HEIGHT, PSP_SCREEN_WIDTH, SFO_MAGIC,
};
use wasmulator_runtime_common::{
    CheatEngine, WmovMovie, WMOV_FORMAT_VERSION_V1, WMOV_HEADER_LEN, WMOV_MAGIC,
};

fn temp_test_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("wasmulator-psp-e2e-{tag}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

// ============================================================================
// Synthetic Clean-Room Media Builders (PARAM.SFO, EBOOT.PBP, ISO9660, CSO)
// ============================================================================

fn build_param_sfo(title: &str, disc_id: &str) -> Vec<u8> {
    let entries: [(&str, &str); 4] = [
        ("CATEGORY", "UG"),
        ("DISC_ID", disc_id),
        ("DISC_VERSION", "1.00"),
        ("TITLE", title),
    ];
    let mut keys = Vec::new();
    let mut data = Vec::new();
    let mut index = Vec::new();

    for (k, v) in entries {
        let k_off = keys.len() as u16;
        keys.extend_from_slice(k.as_bytes());
        keys.push(0);

        let d_off = data.len() as u32;
        let v_bytes = v.as_bytes();
        let data_len = (v_bytes.len() + 1) as u32;
        let data_max = (data_len + 3) & !3;
        data.extend_from_slice(v_bytes);
        data.resize(d_off as usize + data_max as usize, 0);

        index.push((k_off, 0x0204u16, data_len, data_max, d_off));
    }
    while !keys.len().is_multiple_of(4) {
        keys.push(0);
    }

    let key_table_off = 20 + entries.len() * 16;
    let data_table_off = key_table_off + keys.len();
    let mut out = Vec::new();
    out.extend_from_slice(&SFO_MAGIC);
    out.extend_from_slice(&0x0000_0101u32.to_le_bytes());
    out.extend_from_slice(&(key_table_off as u32).to_le_bytes());
    out.extend_from_slice(&(data_table_off as u32).to_le_bytes());
    out.extend_from_slice(&(entries.len() as u32).to_le_bytes());
    for (k_off, fmt, len, max_len, d_off) in index {
        out.extend_from_slice(&k_off.to_le_bytes());
        out.extend_from_slice(&fmt.to_le_bytes());
        out.extend_from_slice(&len.to_le_bytes());
        out.extend_from_slice(&max_len.to_le_bytes());
        out.extend_from_slice(&d_off.to_le_bytes());
    }
    out.extend_from_slice(&keys);
    out.extend_from_slice(&data);
    out
}

fn build_pbp(sfo: &[u8], data_psp: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(&PBP_MAGIC);
    out.extend_from_slice(&0x0001_0000u32.to_le_bytes());
    let off0 = 40u32;
    let off1 = off0 + sfo.len() as u32;
    let off7 = off1 + data_psp.len() as u32;
    for o in [off0, off1, off1, off1, off1, off1, off1, off7] {
        out.extend_from_slice(&o.to_le_bytes());
    }
    out.extend_from_slice(sfo);
    out.extend_from_slice(data_psp);
    out
}

fn push_iso_dir_record(dir: &mut Vec<u8>, lba: u32, size: u32, is_dir: bool, name: &[u8]) {
    let base_len = 33 + name.len();
    let rec_len = if !base_len.is_multiple_of(2) {
        base_len + 1
    } else {
        base_len
    };
    let mut rec = vec![0u8; rec_len];
    rec[0] = rec_len as u8;
    rec[2..6].copy_from_slice(&lba.to_le_bytes());
    rec[6..10].copy_from_slice(&lba.to_be_bytes());
    rec[10..14].copy_from_slice(&size.to_le_bytes());
    rec[14..18].copy_from_slice(&size.to_be_bytes());
    rec[25] = if is_dir { 0x02 } else { 0x00 };
    rec[28..30].copy_from_slice(&1u16.to_le_bytes());
    rec[30..32].copy_from_slice(&1u16.to_be_bytes());
    rec[32] = name.len() as u8;
    rec[33..33 + name.len()].copy_from_slice(name);
    dir.extend_from_slice(&rec);
}

fn build_iso_pvd(vol_sectors: u32, root_lba: u32, root_size: u32, vol_id: &str) -> [u8; 2048] {
    let mut pvd = [0u8; 2048];
    pvd[0] = 1;
    pvd[1..6].copy_from_slice(b"CD001");
    pvd[6] = 1;
    let vid = vol_id.as_bytes();
    let n = vid.len().min(32);
    pvd[40..40 + n].copy_from_slice(&vid[..n]);
    pvd[80..84].copy_from_slice(&vol_sectors.to_le_bytes());
    pvd[84..88].copy_from_slice(&vol_sectors.to_be_bytes());
    pvd[128..130].copy_from_slice(&2048u16.to_le_bytes());
    pvd[130..132].copy_from_slice(&2048u16.to_be_bytes());
    pvd[156] = 34;
    pvd[156 + 2..156 + 6].copy_from_slice(&root_lba.to_le_bytes());
    pvd[156 + 6..156 + 10].copy_from_slice(&root_lba.to_be_bytes());
    pvd[156 + 10..156 + 14].copy_from_slice(&root_size.to_le_bytes());
    pvd[156 + 14..156 + 18].copy_from_slice(&root_size.to_be_bytes());
    pvd[156 + 25] = 0x02;
    pvd[156 + 32] = 1;
    pvd[156 + 33] = 0;
    pvd
}

fn build_synthetic_umd_iso(
    sfo: &[u8],
    boot_bin: Option<&[u8]>,
    eboot_bin: Option<&[u8]>,
    hello_txt: &[u8],
) -> Vec<u8> {
    let sfo_lba = 21u32;
    let sfo_secs = (sfo.len() as u32).div_ceil(2048).max(1);
    let mut next_lba = sfo_lba + sfo_secs;

    let boot_lba = next_lba;
    if let Some(b) = boot_bin {
        next_lba += (b.len() as u32).div_ceil(2048).max(1);
    }
    let eboot_lba = next_lba;
    if let Some(e) = eboot_bin {
        next_lba += (e.len() as u32).div_ceil(2048).max(1);
    }
    let hello_lba = next_lba;
    next_lba += (hello_txt.len() as u32).div_ceil(2048).max(1);
    let total_sectors = next_lba + 2;

    let mut root_dir = Vec::new();
    push_iso_dir_record(&mut root_dir, 17, 2048, true, &[0]);
    push_iso_dir_record(&mut root_dir, 17, 2048, true, &[1]);
    push_iso_dir_record(&mut root_dir, 18, 2048, true, b"PSP_GAME");

    let mut psp_game_dir = Vec::new();
    push_iso_dir_record(&mut psp_game_dir, 18, 2048, true, &[0]);
    push_iso_dir_record(&mut psp_game_dir, 17, 2048, true, &[1]);
    push_iso_dir_record(
        &mut psp_game_dir,
        sfo_lba,
        sfo.len() as u32,
        false,
        b"PARAM.SFO;1",
    );
    push_iso_dir_record(&mut psp_game_dir, 19, 2048, true, b"SYSDIR");
    push_iso_dir_record(&mut psp_game_dir, 20, 2048, true, b"USRDIR");

    let mut sysdir = Vec::new();
    push_iso_dir_record(&mut sysdir, 19, 2048, true, &[0]);
    push_iso_dir_record(&mut sysdir, 18, 2048, true, &[1]);
    if let Some(b) = boot_bin {
        push_iso_dir_record(&mut sysdir, boot_lba, b.len() as u32, false, b"BOOT.BIN;1");
    }
    if let Some(e) = eboot_bin {
        push_iso_dir_record(
            &mut sysdir,
            eboot_lba,
            e.len() as u32,
            false,
            b"EBOOT.BIN;1",
        );
    }

    let mut usrdir = Vec::new();
    push_iso_dir_record(&mut usrdir, 20, 2048, true, &[0]);
    push_iso_dir_record(&mut usrdir, 18, 2048, true, &[1]);
    push_iso_dir_record(
        &mut usrdir,
        hello_lba,
        hello_txt.len() as u32,
        false,
        b"HELLO.TXT;1",
    );

    let mut iso = vec![0u8; total_sectors as usize * 2048];
    let pvd = build_iso_pvd(total_sectors, 17, 2048, "WMLT_CLI_E2E");
    iso[16 * 2048..17 * 2048].copy_from_slice(&pvd);
    iso[17 * 2048..17 * 2048 + root_dir.len()].copy_from_slice(&root_dir);
    iso[18 * 2048..18 * 2048 + psp_game_dir.len()].copy_from_slice(&psp_game_dir);
    iso[19 * 2048..19 * 2048 + sysdir.len()].copy_from_slice(&sysdir);
    iso[20 * 2048..20 * 2048 + usrdir.len()].copy_from_slice(&usrdir);
    iso[sfo_lba as usize * 2048..sfo_lba as usize * 2048 + sfo.len()].copy_from_slice(sfo);
    if let Some(b) = boot_bin {
        iso[boot_lba as usize * 2048..boot_lba as usize * 2048 + b.len()].copy_from_slice(b);
    }
    if let Some(e) = eboot_bin {
        iso[eboot_lba as usize * 2048..eboot_lba as usize * 2048 + e.len()].copy_from_slice(e);
    }
    iso[hello_lba as usize * 2048..hello_lba as usize * 2048 + hello_txt.len()]
        .copy_from_slice(hello_txt);
    iso
}

fn compress_iso_to_cso(iso: &[u8]) -> Vec<u8> {
    let block_size = 2048usize;
    let num_blocks = iso.len().div_ceil(block_size);
    let mut blocks = Vec::with_capacity(num_blocks);
    for b in 0..num_blocks {
        let start = b * block_size;
        let mut raw = [0u8; 2048];
        let avail = iso.len().saturating_sub(start).min(block_size);
        raw[..avail].copy_from_slice(&iso[start..start + avail]);
        let comp = miniz_oxide::deflate::compress_to_vec(&raw, 6);
        if comp.len() < block_size {
            blocks.push((false, comp));
        } else {
            blocks.push((true, raw.to_vec()));
        }
    }

    let mut out = Vec::new();
    out.extend_from_slice(&CSO_MAGIC);
    out.extend_from_slice(&24u32.to_le_bytes());
    out.extend_from_slice(&(iso.len() as u64).to_le_bytes());
    out.extend_from_slice(&(block_size as u32).to_le_bytes());
    out.push(1);
    out.push(0);
    out.extend_from_slice(&[0, 0]);

    let mut offset = (24 + (num_blocks + 1) * 4) as u32;
    for (uncomp, payload) in &blocks {
        let entry = offset | if *uncomp { 0x8000_0000 } else { 0 };
        out.extend_from_slice(&entry.to_le_bytes());
        offset += payload.len() as u32;
    }
    out.extend_from_slice(&offset.to_le_bytes());
    for (_, payload) in &blocks {
        out.extend_from_slice(payload);
    }
    out
}

/// Builds a legacy `WMOV` v1 (64-byte frame) binary container for backward-compat testing.
fn build_legacy_wmov_v1(system: SystemId, runs: &[(u32, u32, [i16; 4])]) -> Vec<u8> {
    let total_frames: u64 = runs.iter().map(|&(c, _, _)| u64::from(c)).sum();
    let mut out = vec![0u8; WMOV_HEADER_LEN];
    out[0..4].copy_from_slice(&WMOV_MAGIC);
    out[4..6].copy_from_slice(&WMOV_FORMAT_VERSION_V1.to_le_bytes());
    out[8..10].copy_from_slice(&(system as u16).to_le_bytes());
    out[108..116].copy_from_slice(&total_frames.to_le_bytes());

    let mut prev = [0u8; INPUT_FRAME_V1_BYTES];
    for &(count, buttons, axes) in runs {
        let mut curr = [0u8; INPUT_FRAME_V1_BYTES];
        curr[0..4].copy_from_slice(&buttons.to_le_bytes());
        for (i, a) in axes.iter().enumerate() {
            curr[8 + i * 2..10 + i * 2].copy_from_slice(&a.to_le_bytes());
        }
        let mut mask = 0u64;
        for i in 0..INPUT_FRAME_V1_BYTES {
            if curr[i] != prev[i] {
                mask |= 1u64 << i;
            }
        }
        out.extend_from_slice(&count.to_le_bytes());
        out.extend_from_slice(&mask.to_le_bytes());
        let mut m = mask;
        while m != 0 {
            let idx = m.trailing_zeros() as usize;
            out.push(curr[idx]);
            m &= m - 1;
        }
        prev = curr;
    }
    out
}

// ============================================================================
// 1. Run (PNG + WAV + WGP1 + Trace + Auto-Detect + ms0:/ + BYO Font + Stage 2 JIT)
// ============================================================================

#[test]
fn psp_e2e_run_dumps_png_wav_wgp1_trace_and_persists_ms0() {
    let tmp = temp_test_dir("run-all");
    let smoke_elf = build_synthetic_smoke_elf();
    let sfo = build_param_sfo("CLI PSP E2E", "WMLT05001");
    let pbp_bytes = build_pbp(&sfo, &smoke_elf);
    let iso_bytes = build_synthetic_umd_iso(&sfo, Some(&smoke_elf), None, b"HELLO-CLI-UMD");
    let cso_bytes = compress_iso_to_cso(&iso_bytes);

    let elf_path = tmp.join("smoke.elf");
    let pbp_path = tmp.join("EBOOT.PBP");
    let iso_path = tmp.join("disc.iso");
    let cso_path = tmp.join("disc.cso");
    let font_path = tmp.join("open_font.pgf");
    let ms0_path = tmp.join("stick.ms0");
    fs::write(&elf_path, &smoke_elf).unwrap();
    fs::write(&pbp_path, &pbp_bytes).unwrap();
    fs::write(&iso_path, &iso_bytes).unwrap();
    fs::write(&cso_path, &cso_bytes).unwrap();
    fs::write(&font_path, b"OPEN-PGF-FONT-DATA").unwrap();

    let factory = DefaultMachineFactory;
    let png_a = tmp.join("psp_a.png");
    let png_b = tmp.join("psp_b.png");
    let wav_a = tmp.join("psp_a.wav");
    let wav_b = tmp.join("psp_b.wav");
    let gpu_a = tmp.join("psp_a.wgp1");
    let gpu_b = tmp.join("psp_b.wgp1");
    let trace_a = tmp.join("trace_a.jsonl");
    let trace_b = tmp.join("trace_b.jsonl");

    // 1. No-media `--system psp` boots built-in clean-room synthetic smoke ELF cleanly
    let rep_nomedia = execute_run(
        &RunArgs {
            system: Some(String::from("psp")),
            frames: Some(5),
            psp_3d_scale: Some(2),
            save: Some(ms0_path.clone()),
            firmware: vec![format!("psp-font={}", font_path.display())],
            dump_frame: Some(png_a.clone()),
            dump_audio: Some(wav_a.clone()),
            dump_gpu: Some(gpu_a.clone()),
            ..Default::default()
        },
        &factory,
    )
    .unwrap();
    assert_eq!(rep_nomedia.system, SystemId::Psp);
    assert_eq!(rep_nomedia.frames_executed, 5);
    assert!(rep_nomedia.final_frame_hash.is_some());
    assert!(rep_nomedia.final_gpu_hash.is_some());
    assert!(rep_nomedia.gpu_command_bytes > 12);
    assert!(rep_nomedia.audio_frames_captured >= 5 * 790);

    // Writable Memory Stick `ms0:/` container was auto-flushed (`WMS0` magic) with `smoke.bin`!
    let ms0_disk = fs::read(&ms0_path).unwrap();
    assert!(ms0_disk.starts_with(b"WMS0"));

    // Reload `ms0.ms0` via `1=<path>` into a fresh PspMachine and verify `smoke.bin` persisted!
    let mut reload_cfg = MachineLaunchConfig::new(SystemId::Psp, None);
    reload_cfg.extra_media_slots = vec![(1, ms0_path.clone())];
    reload_cfg.bios_slots = vec![(String::from("psp-font"), font_path.clone())];
    let mut m_reload = factory.create(&reload_cfg).unwrap();
    mount_launch_assets(&mut *m_reload, &reload_cfg).unwrap();
    let psp_reload = m_reload.as_any().downcast_ref::<PspMachine>().unwrap();
    assert!(psp_reload.bus().font_firmware.is_some());
    assert_eq!(
        psp_reload.bus().hle.io.read_ms0_file("smoke.bin"),
        Some(&b"WMLT-PSP-SMOKE\0\0"[..])
    );

    // 2. Auto-detect `.elf`, `.pbp`, `.iso`, `.cso` with `--system` OMITTED -> bit-exact parity!
    for (idx, path) in [&elf_path, &pbp_path, &iso_path, &cso_path]
        .iter()
        .enumerate()
    {
        let rep = execute_run(
            &RunArgs {
                system: None,
                media: vec![path.display().to_string()],
                psp_3d_scale: Some(2),
                psp_wasm_jit: idx == 3, // Exercise Stage 2 WASM-JIT on CSO too!
                frames: Some(5),
                dump_frame: if idx == 0 { Some(png_b.clone()) } else { None },
                dump_audio: if idx == 0 { Some(wav_b.clone()) } else { None },
                dump_gpu: if idx == 0 { Some(gpu_b.clone()) } else { None },
                ..Default::default()
            },
            &factory,
        )
        .unwrap();
        assert_eq!(rep.system, SystemId::Psp);
        assert_eq!(rep.final_frame_hash, rep_nomedia.final_frame_hash);
        if idx == 0 {
            assert_eq!(rep.final_gpu_hash, rep_nomedia.final_gpu_hash);
        }
    }

    // Verify 480×272 PNG has rich shaded pixels and 48 kHz WAV is audible
    let img_a = read_rgba_png(&png_a).unwrap();
    let img_b = read_rgba_png(&png_b).unwrap();
    assert_eq!(
        (img_a.width, img_a.height),
        (u32::from(PSP_SCREEN_WIDTH), u32::from(PSP_SCREEN_HEIGHT))
    );
    let distinct_rgb: std::collections::HashSet<[u8; 3]> = img_a
        .pixels
        .chunks_exact(4)
        .step_by(19)
        .map(|p| [p[0], p[1], p[2]])
        .collect();
    assert!(
        distinct_rgb.len() > 8,
        "expected shaded 3D pixels in 480x272 PNG, got {}",
        distinct_rgb.len()
    );

    let wav_a_data = read_wav(&wav_a).unwrap();
    let wav_b_data = read_wav(&wav_b).unwrap();
    assert_eq!(wav_a_data.sample_rate_hz, 48_000);
    assert_eq!(wav_a_data.channels, 2);
    let peak = wav_a_data
        .samples
        .iter()
        .fold(0.0f32, |acc, &s| acc.max(s.abs()));
    assert!(peak > 0.01 && peak <= 1.0, "unexpected WAV peak: {peak}");

    // 3. `compare`: exact frame + 3D perceptual PSNR + heatmap + audio + WGP1 GPU + trace
    let exact_frame = compare_frames(&img_a, &img_b, &FrameCompareConfig::default()).unwrap();
    assert!(exact_frame.passed && exact_frame.exact_match);

    let mut tweaked = img_b.clone();
    tweaked.pixels[0] = tweaked.pixels[0].saturating_add(2);
    let heatmap_path = tmp.join("diff_heatmap.png");
    let psnr_cfg = FrameCompareConfig {
        perceptual: true,
        min_psnr_db: 40.0,
        max_channel_delta: 4,
        max_diff_pct: 1.0,
        diff_heatmap_out: Some(heatmap_path.clone()),
        ..FrameCompareConfig::default()
    };
    let psnr_cmp = compare_frames(&img_a, &tweaked, &psnr_cfg).unwrap();
    assert!(psnr_cmp.passed, "{}", psnr_cmp.summary);
    assert!(heatmap_path.is_file());

    let aud_cmp = compare_audio(&wav_a_data, &wav_b_data, &AudioCompareConfig::default()).unwrap();
    assert!(aud_cmp.passed, "{}", aud_cmp.summary);

    let gpu_cmp =
        compare_gpu_commands(&fs::read(&gpu_a).unwrap(), &fs::read(&gpu_b).unwrap()).unwrap();
    assert!(gpu_cmp.passed && gpu_cmp.exact_match);
    assert!(gpu_cmp.actual_commands >= 4);
    let gpu_cli = execute_compare(&CompareArgs {
        mode: CompareMode::Gpu,
        actual: gpu_a.clone(),
        oracle: gpu_b.clone(),
        tolerance: None,
        diff_out: None,
        json: false,
    })
    .unwrap();
    assert!(gpu_cli.contains("GPU PASS"));

    // 4. Canonical MIPS32 JSONL trace dump & oracle trace comparison
    let tr_a = execute_run(
        &RunArgs {
            system: Some(String::from("psp")),
            frames: Some(2),
            dump_trace: Some(trace_a.clone()),
            ..Default::default()
        },
        &factory,
    )
    .unwrap();
    let tr_b = execute_run(
        &RunArgs {
            system: Some(String::from("psp")),
            frames: Some(2),
            dump_trace: Some(trace_b.clone()),
            ..Default::default()
        },
        &factory,
    )
    .unwrap();
    assert!(tr_a.trace_records_written > 40);
    assert_eq!(tr_a.trace_records_written, tr_b.trace_records_written);
    let text_a = fs::read_to_string(&trace_a).unwrap();
    assert!(text_a.contains("\"pc\":\"0x08900000\""));
    assert!(text_a.contains("\"r0\":\"0x"));
    let parsed_a = parse_trace_text(&text_a).unwrap();
    let parsed_b = parse_trace_text(&fs::read_to_string(&trace_b).unwrap()).unwrap();
    let tr_cmp = compare_traces(&parsed_a, &parsed_b, &TraceCompareConfig::default());
    assert!(tr_cmp.passed, "{}", tr_cmp.summary);

    let _ = fs::remove_dir_all(&tmp);
}

// ============================================================================
// 2. Movie Round-Trip (WMOV v2 + Legacy v1) & Replay With Analog Stick Axes
// ============================================================================

#[test]
fn psp_e2e_movie_v2_and_v1_roundtrip_and_analog_stick_replay() {
    let tmp = temp_test_dir("movie");
    let wmov_in = tmp.join("psp_analog.wmov");
    let jsonl_path = tmp.join("psp_analog.wmov.jsonl");
    let wmov_rt = tmp.join("psp_analog_rt.wmov");
    let wmov_v1 = tmp.join("psp_legacy_v1.wmov");
    let png_neutral = tmp.join("neutral.png");
    let png_analog = tmp.join("analog.png");

    let mut movie = WmovMovie::new(SystemId::Psp, [0x42u8; 32]);
    let mut steer = InputFrame::neutral();
    steer.pad_buttons[0] = button_bits::UP | button_bits::A | button_bits::L;
    steer.pad_axes[0] = [24_000, -16_000, 0, 0, 0, 0];
    movie.push_run(6, steer);
    fs::write(&wmov_in, movie.encode().unwrap()).unwrap();

    // `.wmov` -> `.wmov.jsonl` -> `.wmov` bit-exact round-trip preserving analog stick axes
    let exp = convert_movie(MovieAction::Export, &wmov_in, &jsonl_path).unwrap();
    assert_eq!(exp.system, "psp");
    assert_eq!(exp.total_frames, 6);
    let jsonl_text = fs::read_to_string(&jsonl_path).unwrap();
    assert!(jsonl_text.contains("24000"));
    assert!(jsonl_text.contains("-16000"));
    let imp = convert_movie(MovieAction::Import, &jsonl_path, &wmov_rt).unwrap();
    assert_eq!(imp.total_frames, 6);
    assert_eq!(fs::read(&wmov_in).unwrap(), fs::read(&wmov_rt).unwrap());

    // Verify movie replay shifts rendered triangle vs neutral run AND populates guest sceCtrl RAM
    let factory = DefaultMachineFactory;
    let rep_neutral = execute_run(
        &RunArgs {
            system: Some(String::from("psp")),
            frames: Some(6),
            dump_frame: Some(png_neutral.clone()),
            ..Default::default()
        },
        &factory,
    )
    .unwrap();
    let rep_analog = execute_run(
        &RunArgs {
            system: Some(String::from("psp")),
            movie: Some(wmov_rt.clone()),
            dump_frame: Some(png_analog.clone()),
            ..Default::default()
        },
        &factory,
    )
    .unwrap();
    assert_eq!(rep_analog.frames_executed, 6);
    assert_ne!(
        rep_neutral.final_frame_hash, rep_analog.final_frame_hash,
        "analog stick movie must visibly displace the rendered 3D triangle"
    );

    // Inspect guest Main RAM telemetry directly after replaying the analog movie
    let launch = MachineLaunchConfig::new(SystemId::Psp, None);
    let mut m = factory.create(&launch).unwrap();
    mount_launch_assets(&mut *m, &launch).unwrap();
    run_machine(
        &mut *m,
        &RunArgs {
            system: Some(String::from("psp")),
            movie: Some(wmov_rt),
            ..Default::default()
        },
        &CheatEngine::new(),
    )
    .unwrap();
    let psp = m.as_any().downcast_ref::<PspMachine>().unwrap();
    let telem = 0x0890_2D00;
    let guest_buttons = psp.bus().mem.read32(telem + 24);
    assert_ne!(guest_buttons & psp_ctrl::UP, 0);
    assert_ne!(guest_buttons & psp_ctrl::CIRCLE, 0);
    assert_ne!(guest_buttons & psp_ctrl::LTRIGGER, 0);
    let analog_packed = psp.bus().mem.read32(telem + 28);
    let lx = (analog_packed & 0xFF) as u8;
    let ly = ((analog_packed >> 8) & 0xFF) as u8;
    assert!(lx > 200, "expected positive analog lx > 200, got {lx}");
    assert!(ly < 80, "expected negative analog ly < 80, got {ly}");

    // Legacy WMOV v1 (64-byte frames) decodes & replays identically on PSP!
    let v1_bytes = build_legacy_wmov_v1(
        SystemId::Psp,
        &[(
            6,
            button_bits::UP | button_bits::A | button_bits::L,
            [24_000, -16_000, 0, 0],
        )],
    );
    fs::write(&wmov_v1, &v1_bytes).unwrap();
    let rep_v1 = execute_run(
        &RunArgs {
            system: Some(String::from("psp")),
            movie: Some(wmov_v1),
            ..Default::default()
        },
        &factory,
    )
    .unwrap();
    assert_eq!(rep_v1.final_frame_hash, rep_analog.final_frame_hash);

    let _ = fs::remove_dir_all(&tmp);
}

// ============================================================================
// 3. CWCheat Static, Pointer (`0x6`), Multi-Write (`0x4`), and Raw CLI Flags
// ============================================================================

#[test]
fn psp_e2e_cwcheat_cli_flag_and_file() {
    let tmp = temp_test_dir("cwcheat");
    let cheat_file = tmp.join("cwcheats.txt");
    fs::write(
        &cheat_file,
        "_S WMLT-00001\n\
         _G wasmulator PSP Smoke\n\
         _C0 Static 32-bit Coins\n\
         _L 0x20150000 0x0000270F\n\
         _C0 Multi-Write Serial 32-bit\n\
         _L 0x40150020 0x00020001\n\
         _L 0x11223344 0x00000001\n\
         _C0 Dynamic Pointer Write\n\
         _L 0x60150010 0x0000BEEF\n\
         _L 0x00010001 0x00000010\n\
         # Raw 16-bit write\n\
         08950030:16:CAFE\n",
    )
    .unwrap();

    let factory = DefaultMachineFactory;
    let launch = MachineLaunchConfig::new(SystemId::Psp, None);
    let mut m = factory.create(&launch).unwrap();
    mount_launch_assets(&mut *m, &launch).unwrap();

    // Seed pointer base at `0x0895_0010` -> `0x0895_0100` so `0x6` pointer cheat writes `+0x10`.
    m.as_any_mut()
        .downcast_mut::<PspMachine>()
        .unwrap()
        .bus_mut()
        .mem
        .write32(0x0895_0010, 0x0895_0100);

    let cheats = parse_cheat_specs(
        SystemId::Psp,
        &[
            format!("@{}", cheat_file.display()),
            String::from("_L 0x00150040 0x0000005A"),
        ],
    )
    .unwrap();

    run_machine(
        &mut *m,
        &RunArgs {
            system: Some(String::from("psp")),
            frames: Some(2),
            ..Default::default()
        },
        &cheats,
    )
    .unwrap();

    let psp = m.as_any().downcast_ref::<PspMachine>().unwrap();
    assert_eq!(psp.bus().mem.read32(0x0895_0000), 9999);
    assert_eq!(psp.bus().mem.read32(0x0895_0020), 0x1122_3344);
    assert_eq!(psp.bus().mem.read32(0x0895_0024), 0x1122_3345);
    assert_eq!(psp.bus().mem.read16(0x0895_0110), 0xBEEF);
    assert_eq!(psp.bus().mem.read16(0x0895_0030), 0xCAFE);
    assert_eq!(psp.bus().mem.peek8(0x0895_0040), 0x5A);

    let _ = fs::remove_dir_all(&tmp);
}

// ============================================================================
// 4. Bench (Synthetic Smoke ELF & Explicit Media; >= 3.0x / >= 180 FPS in release)
// ============================================================================

#[test]
fn psp_e2e_bench_json_and_release_throughput() {
    let tmp = temp_test_dir("bench");
    let elf_path = tmp.join("smoke_bench.elf");
    let json_synth = tmp.join("bench_synth.json");
    let json_elf = tmp.join("bench_elf.json");
    fs::write(&elf_path, build_synthetic_smoke_elf()).unwrap();

    let factory = DefaultMachineFactory;
    let synth = execute_bench(
        &BenchArgs {
            system: Some(String::from("psp")),
            frames: 60,
            warmup: 10,
            json_out: Some(json_synth.clone()),
            ..Default::default()
        },
        &factory,
    )
    .unwrap();
    assert_eq!(synth.system, "psp");
    assert_eq!(synth.media, "psp-synthetic-smoke.elf");
    assert_eq!(synth.frames, 60);
    assert!(synth.fps > 0.0);
    assert!(synth.realtime_multiplier > 0.0);
    assert_ne!(synth.final_frame_hash, "0000000000000000");

    #[cfg(not(debug_assertions))]
    {
        assert!(
            synth.fps >= 180.0 && synth.realtime_multiplier >= 3.0,
            "release PSP bench {:.1} FPS ({:.2}x) fell below >= 3.0x / >= 180 FPS target",
            synth.fps,
            synth.realtime_multiplier
        );
    }

    let parsed: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(&json_synth).unwrap()).unwrap();
    assert_eq!(parsed.get("system").and_then(|v| v.as_str()), Some("psp"));
    assert!(parsed.get("fps").and_then(|v| v.as_f64()).is_some());
    assert!(parsed
        .get("realtime_multiplier")
        .and_then(|v| v.as_f64())
        .is_some());
    assert!(parsed
        .get("p95_frame_ms")
        .and_then(|v| v.as_f64())
        .is_some());

    // Explicit `.elf` bench with `--system` OMITTED matches synthetic frame hash
    let explicit = execute_bench(
        &BenchArgs {
            system: None,
            media: vec![elf_path.display().to_string()],
            frames: 60,
            warmup: 10,
            json_out: Some(json_elf.clone()),
            ..Default::default()
        },
        &factory,
    )
    .unwrap();
    assert_eq!(explicit.system, "psp");
    assert_eq!(explicit.final_frame_hash, synth.final_frame_hash);
    assert!(json_elf.is_file());

    let _ = fs::remove_dir_all(&tmp);
}

// ============================================================================
// 5. Test Suite Manifest (Synthetic + ROM Path + 3D Dual Determinism & Stride-6 Rewind)
// ============================================================================

#[test]
fn psp_e2e_test_suite_synthetic_and_determinism() {
    let tmp = temp_test_dir("suite");
    let elf_path = tmp.join("smoke.elf");
    fs::write(&elf_path, build_synthetic_smoke_elf()).unwrap();

    let movie_path = tmp.join("psp_smoke.wmov.jsonl");
    let mut mov = WmovMovie::new(SystemId::Psp, [0u8; 32]);
    mov.push_run(10, InputFrame::neutral());
    let mut act = InputFrame::neutral();
    act.pad_buttons[0] = button_bits::RIGHT | button_bits::B;
    act.pad_axes[0] = [14_000, -10_000, 0, 0, 0, 0];
    mov.push_run(26, act);
    let jsonl = wasmulator_runtime_common::export_jsonl(&mov).unwrap();
    fs::write(&movie_path, jsonl).unwrap();

    let manifest_path = tmp.join("psp_local.toml");
    let report_json = tmp.join("suite_report.json");
    fs::write(
        &manifest_path,
        format!(
            "schema_version = 1\n\
             system = \"psp\"\n\
             asset_root = \"{}\"\n\n\
             [determinism]\n\
             smoke_rom = \"\"\n\
             smoke_movie = \"{}\"\n\
             psp_3d_scale = 2\n\
             total_frames = 36\n\
             save_state_split_frame = 18\n\
             rewind_frames = 12\n\n\
             [[cases]]\n\
             name = \"psp-synthetic-boot\"\n\
             suite = \"psp-synth\"\n\
             category = \"boot\"\n\
             frames = 6\n\
             required = true\n\
             [cases.pass]\n\
             kind = \"framebuffer_hash\"\n\
             hash_algo = \"xxhash64\"\n\
             expected_hash = \"\"\n\n\
             [[cases]]\n\
             name = \"psp-elf-2x-jit\"\n\
             suite = \"psp-synth\"\n\
             category = \"ge3d\"\n\
             rom = \"smoke.elf\"\n\
             psp_3d_scale = 2\n\
             psp_wasm_jit = true\n\
             frames = 6\n\
             required = true\n\
             [cases.pass]\n\
             kind = \"framebuffer_hash\"\n\
             hash_algo = \"xxhash64\"\n\
             expected_hash = \"\"\n",
            tmp.display(),
            movie_path.display()
        ),
    )
    .unwrap();

    let factory = DefaultMachineFactory;
    let report = execute_test_suite(
        &TestSuiteArgs {
            manifest: manifest_path,
            filter: None,
            skip_determinism: false,
            json_out: Some(report_json.clone()),
        },
        &factory,
    )
    .unwrap();
    assert_eq!(report.total_cases, 4);
    assert!(
        report.all_required_passed(),
        "PSP test-suite failed: {:?}",
        report.outcomes
    );
    assert!(report.outcomes[0].detail.contains("gpu="));
    assert!(report.outcomes[1].detail.contains("stride=6"));
    assert!(report.outcomes[1].detail.contains("gpu="));
    assert!(report.outcomes[2].detail.contains("gpu_xxhash64="));
    assert!(report_json.is_file());

    let _ = fs::remove_dir_all(&tmp);
}

// ============================================================================
// 6. GDB MIPS32 Allegrex RSP Handshake / Registers / Breakpoints / Step & REPL
// ============================================================================

#[test]
fn psp_e2e_gdb_mips32_wire_session_and_repl() {
    let factory = DefaultMachineFactory;
    let launch = MachineLaunchConfig::new(SystemId::Psp, None);
    let mut m = factory.create(&launch).unwrap();
    mount_launch_assets(&mut *m, &launch).unwrap();

    let mut wire = Vec::new();
    for cmd in [
        "?",
        "qSupported",
        "qfThreadInfo",
        "qXfer:features:read:target.xml:0,2000",
        "g",
        "p25",
        "P2=78563412",
        "p2",
        "P26=00005040",
        "p26",
        "M08950080,4:deadbeef",
        "m08950080,4",
        "Z0,08900010,4",
        "c",
        "p25",
        "z0,08900010,4",
        "s",
        "p25",
        "D",
    ] {
        wire.extend_from_slice(&frame_rsp_packet(cmd.as_bytes()));
    }

    let mut reader = Cursor::new(wire);
    let mut out = Vec::new();
    serve_gdb_io(&mut *m, &mut reader, &mut out).unwrap();

    let mut replies = Vec::new();
    let mut idx = 0usize;
    while idx < out.len() {
        if out[idx] == b'$' {
            let end = out[idx..]
                .iter()
                .position(|&b| b == b'#')
                .map(|off| idx + off + 3)
                .unwrap();
            replies.push(String::from_utf8(parse_rsp_packet(&out[idx..end]).unwrap()).unwrap());
            idx = end;
        } else {
            idx += 1;
        }
    }

    assert_eq!(replies.len(), 19);
    assert_eq!(replies[0], "S05");
    assert!(replies[1].contains("swbreak+"));
    assert_eq!(replies[2], "m1");
    assert!(replies[3].contains("<architecture>mips</architecture>"));
    assert!(replies[3].contains("name=\"sr\""));
    assert!(replies[3].contains("name=\"lo\""));
    assert!(replies[3].contains("name=\"hi\""));
    assert!(replies[3].contains("name=\"bad\""));
    assert!(replies[3].contains("name=\"cause\""));
    assert!(replies[3].contains("name=\"pc\""));
    assert!(replies[3].contains("name=\"f0\""));
    assert_eq!(replies[4].len(), 576); // 72 * 4 bytes = 288 bytes = 576 hex chars
    assert_eq!(replies[5], "00009008"); // Initial PC = 0x0890_0000 LE
    assert_eq!(replies[6], "OK");
    assert_eq!(replies[7], "78563412"); // $v0 written & read back
    assert_eq!(replies[8], "OK");
    assert_eq!(replies[9], "00005040"); // $f0 written & read back
    assert_eq!(replies[10], "OK");
    assert_eq!(replies[11], "deadbeef"); // Main RAM R/W
    assert_eq!(replies[12], "OK");
    assert_eq!(replies[13], "S05"); // Hit software breakpoint at 0x0890_0010
    assert_eq!(replies[14], "10009008"); // PC = 0x0890_0010 LE
    assert_eq!(replies[15], "OK");
    assert_eq!(replies[16], "S05"); // Single-step
    assert_eq!(replies[17], "14009008"); // PC = 0x0890_0014 LE
    assert_eq!(replies[18], "OK");

    // Interactive REPL smoke: regs (MIPS32/FPU/VFPU), disasm, mem, break, step, video
    let script = "regs\ndisasm 08900000 3\nmem 08950080 4\nbreak 08900018\nstep 1\nvideo\nquit\n";
    let mut repl_out = Vec::new();
    run_interactive_repl(&mut *m, Cursor::new(script), &mut repl_out).unwrap();
    let repl_text = String::from_utf8(repl_out).unwrap();
    assert!(repl_text.contains("$v0="));
    assert!(repl_text.contains("FCR31="));
    assert!(repl_text.contains("S000="));
    assert!(repl_text.contains("$08900000:"));
    assert!(repl_text.contains("DE AD BE EF"));
    assert!(repl_text.contains("Breakpoint #"));
    assert!(repl_text.contains("Video frame="));
}

// ============================================================================
// 7. TUI: 480×272 16:9 Kitty/Sixel/HalfBlock, Allegrex GPR/FPU/VFPU, HLE/GE, Inputs
// ============================================================================

#[test]
fn psp_e2e_tui_480x272_allegrex_hle_ge_and_neutral_analog_controls() {
    let factory = DefaultMachineFactory;
    let launch = MachineLaunchConfig::new(SystemId::Psp, None);
    let mut m = factory.create(&launch).unwrap();
    mount_launch_assets(&mut *m, &launch).unwrap();

    let mut app = TuiApp::new(
        m,
        String::from("psp-synthetic-smoke.elf"),
        GraphicsProtocol::HalfBlock,
        false,
        CheatEngine::new(),
    )
    .unwrap();
    for _ in 0..4 {
        app.step_frame().unwrap();
    }

    let render_screen = |app: &mut TuiApp| -> String {
        let mut terminal = Terminal::new(TestBackend::new(150, 46)).unwrap();
        let mut vp = None;
        terminal
            .draw(|f| {
                let ui_meta = draw_tui(f, app);
                vp = ui_meta.viewport_inner;
            })
            .unwrap();
        assert!(vp.is_some());
        app.last_viewport_rect = vp;
        let buf = terminal.backend().buffer();
        let mut screen = String::new();
        for y in 0..46 {
            for x in 0..150 {
                screen.push_str(buf.cell((x, y)).unwrap().symbol());
            }
            screen.push('\n');
        }
        screen
    };

    // 1. 480×272 16:9 viewport compositing across Kitty / Sixel / HalfBlock
    let img = app.composite_viewport_rgba().unwrap().unwrap();
    assert_eq!((img.width, img.height), (480, 272));
    let kitty = encode_kitty_rgba(&img.pixels, img.width, img.height, 80, 24, true);
    assert!(kitty.contains("s=480,v=272"));
    let sixel = encode_sixel_rgba(&img.pixels, img.width, img.height);
    assert!(sixel.contains("\"1;1;480;272"));

    let screen_gpr = render_screen(&mut app);
    assert!(screen_gpr.contains("480x272 16:9"));
    assert!(screen_gpr.contains("CPU: Allegrex MIPS32 [GPR]"));
    assert!(screen_gpr.contains("GE3D: Batches:"));
    assert!(screen_gpr.contains("HLE Threads"));
    assert!(screen_gpr.contains("Module:"));
    assert!(screen_gpr.contains("[z=E x=S a=N d=W w=L e=R h=Home H=Hold]"));
    assert!(screen_gpr.contains('▀'));

    // 2. Cycle Allegrex register bank via F3: GPR -> FPU -> VFPU -> GPR
    app.handle_key(KeyEvent::from(KeyCode::F(3))).unwrap();
    assert_eq!(app.psp_reg_bank_label(), "FPU");
    let screen_fpu = render_screen(&mut app);
    assert!(screen_fpu.contains("CPU: Allegrex MIPS32 [FPU]"));
    assert!(screen_fpu.contains("$f0:"));

    app.handle_key(KeyEvent::from(KeyCode::F(3))).unwrap();
    assert_eq!(app.psp_reg_bank_label(), "VFPU");
    let screen_vfpu = render_screen(&mut app);
    assert!(screen_vfpu.contains("CPU: Allegrex MIPS32 [VFPU]"));
    assert!(screen_vfpu.contains("S000:"));

    app.handle_key(KeyEvent::from(KeyCode::F(3))).unwrap();
    assert_eq!(app.psp_reg_bank_label(), "GPR");

    // 3. Cycle all 5 PSP memory regions via `v`
    for expected in ["MAIN_RAM", "USER_RAM", "EDRAM", "SCRATCHPAD", "PSP_BUS"] {
        assert_eq!(
            app.inspector_cache.regions[app.selected_region_idx].name,
            expected
        );
        app.handle_key(KeyEvent::from(KeyCode::Char('v'))).unwrap();
    }

    // 4. All neutral PSP buttons (D-Pad + N/S/E/W + L/R + Start/Select/Home + Hold)
    let pad_keys = [
        (KeyCode::Up, button_bits::UP),
        (KeyCode::Down, button_bits::DOWN),
        (KeyCode::Left, button_bits::LEFT),
        (KeyCode::Right, button_bits::RIGHT),
        (KeyCode::Char('a'), button_bits::Y), // Neutral N
        (KeyCode::Char('x'), button_bits::B), // Neutral S
        (KeyCode::Char('z'), button_bits::A), // Neutral E
        (KeyCode::Char('d'), button_bits::X), // Neutral W
        (KeyCode::Char('w'), button_bits::L),
        (KeyCode::Char('e'), button_bits::R),
        (KeyCode::Enter, button_bits::START),
        (KeyCode::Char('s'), button_bits::SELECT),
        (KeyCode::Char('h'), button_bits::HOME),
    ];
    for (code, expected_bit) in pad_keys {
        app.handle_key(KeyEvent::from(code)).unwrap();
        app.step_frame().unwrap();
        assert_ne!(
            app.current_input.pad_buttons[0] & expected_bit,
            0,
            "PSP pad bit 0x{expected_bit:X} must activate for {code:?}"
        );
    }

    // Hold switch (`H`) latches button_bits::HOLD
    app.handle_key(KeyEvent::from(KeyCode::Char('H'))).unwrap();
    app.step_frame().unwrap();
    assert_ne!(app.current_input.pad_buttons[0] & button_bits::HOLD, 0);
    app.handle_key(KeyEvent::from(KeyCode::Char('H'))).unwrap();
    app.step_frame().unwrap();
    assert_eq!(app.current_input.pad_buttons[0] & button_bits::HOLD, 0);

    // 5. Analog stick pulse (`l` right, `i` up), persistent nudge (`Shift+Right`), and center (`o`)
    app.handle_key(KeyEvent::from(KeyCode::Char('l'))).unwrap();
    app.step_frame().unwrap();
    assert!(app.current_input.pad_axes[0][0] > 20_000);
    let guest_lx = {
        let psp = app.machine.as_any().downcast_ref::<PspMachine>().unwrap();
        (psp.bus().mem.read32(0x0890_2D00 + 28) & 0xFF) as u8
    };
    assert!(
        guest_lx > 200,
        "guest sceCtrl must receive TUI analog X > 200, got {guest_lx}"
    );

    app.handle_key(KeyEvent::new(KeyCode::Up, KeyModifiers::SHIFT))
        .unwrap();
    assert_eq!(app.psp_analog_y, -8_192);
    app.handle_key(KeyEvent::from(KeyCode::Char('o'))).unwrap();
    assert_eq!(app.psp_analog_xy(), (0, 0));

    // 6. SaveState (`F5`/`F9`) & stride-6 Rewind (`r`) in TUI
    app.handle_key(KeyEvent::from(KeyCode::F(5))).unwrap();
    assert!(app.save_slots[0].is_some());
    app.step_frame().unwrap();
    let f_before = app.total_frames;
    app.handle_key(KeyEvent::from(KeyCode::Char('r'))).unwrap();
    assert_eq!(app.total_frames, f_before - 1);
    app.handle_key(KeyEvent::from(KeyCode::F(9))).unwrap();
    assert!(app.status_message.contains("Loaded state"));
}

// ============================================================================
// 8. Clean Rejection of Encrypted `~PSP` Media (Raw, PBP, UMD ISO)
// ============================================================================

#[test]
fn psp_e2e_rejects_encrypted_tilde_psp_media_cleanly() {
    let tmp = temp_test_dir("enc-reject");
    let mut raw_enc = vec![0u8; 256];
    raw_enc[0..4].copy_from_slice(&ENCRYPTED_PSP_MAGIC);

    let sfo = build_param_sfo("Encrypted PSP Media", "ULUS99999");
    let pbp_enc = build_pbp(&sfo, &raw_enc);
    let iso_enc = build_synthetic_umd_iso(&sfo, None, Some(&raw_enc), b"hi");

    let prx_path = tmp.join("encrypted.prx");
    let pbp_path = tmp.join("encrypted.pbp");
    let iso_path = tmp.join("encrypted.iso");
    fs::write(&prx_path, &raw_enc).unwrap();
    fs::write(&pbp_path, &pbp_enc).unwrap();
    fs::write(&iso_path, &iso_enc).unwrap();

    let factory = DefaultMachineFactory;
    for path in [&prx_path, &pbp_path, &iso_path] {
        let err = execute_run(
            &RunArgs {
                system: None,
                media: vec![path.display().to_string()],
                frames: Some(2),
                ..Default::default()
            },
            &factory,
        )
        .unwrap_err();
        assert!(
            matches!(
                err,
                wasmulator_cli::error::CliError::Core(CoreError::EncryptedMediaUnsupported(_))
            ),
            "expected EncryptedMediaUnsupported for {}, got {err:?}",
            path.display()
        );
    }

    let _ = fs::remove_dir_all(&tmp);
}

// ============================================================================
// 9. 1.6 GiB (> 1.5 GiB) Sparse UMD `.iso` Streaming via FileBlockStorage (Zero OOM)
// ============================================================================

#[test]
fn psp_e2e_large_1_6_gib_sparse_iso_streaming_without_oom() {
    let tmp = temp_test_dir("stream-1-6-gib");
    let big_iso_path = tmp.join("sparse_1_6_gib.iso");

    let sfo = build_param_sfo("Sparse 1.6 GiB UMD", "WMLT99160");
    let smoke = build_synthetic_smoke_elf();
    let far_lba: u32 = 780_000; // 780,000 * 2048 = 1,597,440,000 bytes (~1.49 GiB > 1.5 GB)
    let far_payload = b"CLI-STREAMED-BEYOND-1.5GB-SPARSE-ISO!";
    let total_sectors: u64 = 820_000; // 820,000 * 2048 = 1,679,360,000 bytes (~1.56 GiB)
    let total_bytes: u64 = total_sectors * 2048;

    let pvd = build_iso_pvd(total_sectors as u32, 17, 2048, "WMLT_SPARSE_CLI");
    let mut root_dir = Vec::new();
    push_iso_dir_record(&mut root_dir, 17, 2048, true, &[0]);
    push_iso_dir_record(&mut root_dir, 17, 2048, true, &[1]);
    push_iso_dir_record(&mut root_dir, 18, 2048, true, b"PSP_GAME");

    let mut psp_game = Vec::new();
    push_iso_dir_record(&mut psp_game, 18, 2048, true, &[0]);
    push_iso_dir_record(&mut psp_game, 17, 2048, true, &[1]);
    push_iso_dir_record(&mut psp_game, 24, sfo.len() as u32, false, b"PARAM.SFO;1");
    push_iso_dir_record(&mut psp_game, 19, 2048, true, b"SYSDIR");
    push_iso_dir_record(&mut psp_game, 20, 2048, true, b"USRDIR");

    let mut sysdir = Vec::new();
    push_iso_dir_record(&mut sysdir, 19, 2048, true, &[0]);
    push_iso_dir_record(&mut sysdir, 18, 2048, true, &[1]);
    push_iso_dir_record(&mut sysdir, 32, smoke.len() as u32, false, b"BOOT.BIN;1");

    let mut usrdir = Vec::new();
    push_iso_dir_record(&mut usrdir, 20, 2048, true, &[0]);
    push_iso_dir_record(&mut usrdir, 18, 2048, true, &[1]);
    push_iso_dir_record(
        &mut usrdir,
        far_lba,
        far_payload.len() as u32,
        false,
        b"FAR_DATA.BIN;1",
    );

    // Create 1.6 GiB sparse ISO on disk without allocating 1.6 GiB in RAM!
    {
        let mut f = OpenOptions::new()
            .create(true)
            .truncate(true)
            .read(true)
            .write(true)
            .open(&big_iso_path)
            .unwrap();
        f.set_len(total_bytes).unwrap();
        let write_lba = |file: &mut fs::File, lba: u64, data: &[u8]| {
            file.seek(SeekFrom::Start(lba * 2048)).unwrap();
            file.write_all(data).unwrap();
        };
        write_lba(&mut f, 16, &pvd);
        write_lba(&mut f, 17, &root_dir);
        write_lba(&mut f, 18, &psp_game);
        write_lba(&mut f, 19, &sysdir);
        write_lba(&mut f, 20, &usrdir);
        write_lba(&mut f, 24, &sfo);
        write_lba(&mut f, 32, &smoke);
        write_lba(&mut f, u64::from(far_lba), far_payload);
        f.flush().unwrap();
    }
    assert_eq!(fs::metadata(&big_iso_path).unwrap().len(), total_bytes);
    assert!(total_bytes > 1_600_000_000);

    let factory = DefaultMachineFactory;
    let launch = MachineLaunchConfig::new(SystemId::Psp, Some(big_iso_path));
    let t0 = Instant::now();
    let mut m = factory.create(&launch).unwrap();
    mount_launch_assets(&mut *m, &launch).unwrap();
    let mount_ms = t0.elapsed().as_millis();
    assert!(
        mount_ms < 500,
        "1.6 GiB sparse ISO must stream-mount instantaneously, took {mount_ms} ms"
    );

    // Verify metadata + > 1.5 GB u64 offset read through HLE IoFileMgr!
    {
        let psp = m.as_any_mut().downcast_mut::<PspMachine>().unwrap();
        assert_eq!(psp.title_sfo().unwrap().disc_id, "WMLT99160");
        assert_eq!(psp.bus().umd.as_ref().unwrap().byte_len(), total_bytes);
        let fd = {
            let bus = psp.bus_mut();
            bus.hle
                .io
                .io_open("umd0:/PSP_GAME/USRDIR/FAR_DATA.BIN", 1, bus.umd.as_mut())
        };
        assert!(fd >= 3);
        let n = {
            let bus = psp.bus_mut();
            bus.hle
                .io
                .io_read(fd, 0x08A0_1000, 64, &mut bus.mem, bus.umd.as_mut())
        };
        assert_eq!(n as usize, far_payload.len());
        assert_eq!(
            psp.bus().mem.read_cstr(0x08A0_1000, 64),
            "CLI-STREAMED-BEYOND-1.5GB-SPARSE-ISO!"
        );
        assert_eq!(psp.bus_mut().hle.io.io_close(fd), 0);
    }

    let rep = run_machine(
        &mut *m,
        &RunArgs {
            system: Some(String::from("psp")),
            frames: Some(3),
            dump_gpu: Some(tmp.join("sparse.wgp1")),
            ..Default::default()
        },
        &CheatEngine::new(),
    )
    .unwrap();
    assert_eq!(rep.frames_executed, 3);
    assert!(rep.final_frame_hash.is_some());
    assert!(rep.gpu_command_bytes > 12);

    let _ = fs::remove_dir_all(&tmp);
}
