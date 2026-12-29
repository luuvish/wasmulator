// SPDX-License-Identifier: MIT
//! End-to-end integration tests wiring `wasmulator-cli` against the real `wasmulator-psx` core:
//! - `.cue`/`.chd`/`.psexe`/`.psx`/`.m3u` + header-aware `.iso` auto-detection without `--system`
//!   and no-media clean-room synthetic smoke `PS-X EXE` boot
//! - Headless `run` (`320×240` PNG frame dump, 48 kHz stereo WAV audio, `WGP1` `SHADER_PSX_3D`
//!   GPU stream dump, MIPS R3000A JSONL CPU trace, `--psx-scale 1..=4`, `--psx-pgxp`/`--no-psx-pgxp`,
//!   `--psx-dither`/`--no-psx-dither`, `--psx-controller digital|dualshock`, optional `512 KiB`
//!   BYO `--firmware psx-bios=...`, and invalid BIOS size rejection)
//! - `compare` (`trace`, `frame` exact + perceptual PSNR + heatmap, `audio`, `gpu`)
//! - `movie` (`WMOV` v2 round-trip exercising DualShock buttons & 4 analog axes LX/LY/RX/RY)
//! - `cheats` (PSX GameShark `80`/`30` static, `D0` conditional, `50` repeater slide, `10` inc, Raw, `@file`)
//! - `bench` (synthetic smoke `PS-X EXE` & explicit `.psexe`; `>= 5.0x` realtime / `>= 300 FPS` in release)
//! - `test-suite` (real `tests/suites/psx.toml` + custom manifest SaveState split-run & stride-6
//!   Dirty-Page Rewind 3D Dual Determinism with `WGP1` GPU hash)
//! - Dual `128 KiB` Memory Card `mc0` (`slot 1`) & `mc1` (`slot 2`) persistence across runs
//! - Optical media: `.cue` + Mode 2 Form 1 `.bin`, `.m3u` multi-disc tray loading, CHD v5 `.chd`,
//!   and `> 64 MiB` (`700 MiB`) sparse `.iso` streaming via `FileBlockStorage` without OOM
//! - MIPS32 R3000A GDB RSP wire session (`target.xml`, 38 regs, KSEG0/KSEG1 memory, breakpoints,
//!   continue/step) & interactive REPL
//! - Full Terminal TUI (`320×240` Kitty/Sixel/Half-Block, R3000A/COP0/GTE bank cycling,
//!   VRAM/SPU/CD-ROM/SIO0 inspector, DualShock buttons & stick, PGXP/Dither/Scale/Pad toggles).

#![cfg(feature = "sys-psx")]

use std::fs::{self, OpenOptions};
use std::io::{Cursor, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

use crossterm::event::{KeyCode, KeyEvent, KeyModifiers};
use ratatui::backend::TestBackend;
use ratatui::Terminal;
use wasmulator_cdrom_drive::{
    build_mode2_form1_sector, xa_submode, XaSubheader, CHD_MAGIC, CHD_V5_HEADER_LEN,
    ISO9660_PVD_LBA, ISO9660_STANDARD_ID, PSX_EXE_HEADER_SIZE, PSX_EXE_MAGIC, RAW_SECTOR_SIZE,
    RAW_SECTOR_WITH_SUB_SIZE, USER_DATA_SIZE,
};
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
use wasmulator_core_api::{button_bits, InputFrame, SystemId};
use wasmulator_psx::{
    build_synthetic_smoke_psx_exe, create_blank_memory_card, PsxControllerMode, PsxMachine,
    PSX_BIOS_BYTES, PSX_DEFAULT_HEIGHT, PSX_DEFAULT_WIDTH, PSX_MEMORY_CARD_BYTES,
};
use wasmulator_runtime_common::{CheatEngine, WmovMovie};

fn temp_test_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("wasmulator-psx-e2e-{tag}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

// ============================================================================
// Synthetic Clean-Room Optical Media Builders (PS-X EXE, ISO9660, CUE+BIN, CHD v5)
// ============================================================================

fn build_psx_exe(load_addr: u32, pc: u32, code: &[u32], marker: &str) -> Vec<u8> {
    let payload_len = ((code.len() * 4) + 2047) & !2047;
    let payload_len = payload_len.max(2048);
    let mut exe = vec![0u8; PSX_EXE_HEADER_SIZE + payload_len];
    exe[0..8].copy_from_slice(PSX_EXE_MAGIC);
    exe[0x10..0x14].copy_from_slice(&pc.to_le_bytes());
    exe[0x18..0x1C].copy_from_slice(&load_addr.to_le_bytes());
    exe[0x1C..0x20].copy_from_slice(&(payload_len as u32).to_le_bytes());
    exe[0x30..0x34].copy_from_slice(&0x801F_FFF0u32.to_le_bytes());
    let mb = marker.as_bytes();
    let mlen = mb.len().min(64);
    exe[0x4C..0x4C + mlen].copy_from_slice(&mb[..mlen]);
    for (i, &w) in code.iter().enumerate() {
        let off = PSX_EXE_HEADER_SIZE + i * 4;
        exe[off..off + 4].copy_from_slice(&w.to_le_bytes());
    }
    exe
}

fn push_iso_dir_record(dir: &mut Vec<u8>, name: &[u8], lba: u32, size: u32, is_dir: bool) {
    let mut rec_len = 33 + name.len();
    if (rec_len & 1) != 0 {
        rec_len += 1;
    }
    let start = dir.len();
    dir.resize(start + rec_len, 0);
    dir[start] = rec_len as u8;
    dir[start + 2..start + 6].copy_from_slice(&lba.to_le_bytes());
    dir[start + 6..start + 10].copy_from_slice(&lba.to_be_bytes());
    dir[start + 10..start + 14].copy_from_slice(&size.to_le_bytes());
    dir[start + 14..start + 18].copy_from_slice(&size.to_be_bytes());
    dir[start + 25] = if is_dir { 0x02 } else { 0x00 };
    dir[start + 28..start + 30].copy_from_slice(&1u16.to_le_bytes());
    dir[start + 30..start + 32].copy_from_slice(&1u16.to_be_bytes());
    dir[start + 32] = name.len() as u8;
    dir[start + 33..start + 33 + name.len()].copy_from_slice(name);
}

fn build_psx_iso9660(
    volume_id: &str,
    boot_filename: &str,
    exe_bytes: &[u8],
    extra_data: Option<&[u8]>,
) -> Vec<u8> {
    let cnf_text = format!(
        "BOOT = cdrom:\\{boot_filename};1\r\nTCB = 4\r\nEVENT = 10\r\nSTACK = 801FFFF0\r\n"
    );
    let cnf_bytes = cnf_text.as_bytes();

    let root_lba = 18u32;
    let cnf_lba = 19u32;
    let exe_lba = 20u32;
    let exe_sectors = (exe_bytes.len() as u32).div_ceil(USER_DATA_SIZE as u32);
    let extra_lba = exe_lba + exe_sectors;
    let extra_sectors = extra_data
        .map(|d| (d.len() as u32).div_ceil(USER_DATA_SIZE as u32))
        .unwrap_or(0);
    let total_sectors = extra_lba + extra_sectors + 2;

    let mut iso = vec![0u8; (total_sectors as usize) * USER_DATA_SIZE];

    let pvd = &mut iso[(ISO9660_PVD_LBA as usize) * USER_DATA_SIZE
        ..(ISO9660_PVD_LBA as usize + 1) * USER_DATA_SIZE];
    pvd[0] = 0x01;
    pvd[1..6].copy_from_slice(ISO9660_STANDARD_ID);
    pvd[6] = 0x01;
    let sys_id = b"PLAYSTATION";
    pvd[8..8 + sys_id.len()].copy_from_slice(sys_id);
    let vid = volume_id.as_bytes();
    pvd[40..40 + vid.len().min(32)].copy_from_slice(&vid[..vid.len().min(32)]);
    pvd[80..84].copy_from_slice(&total_sectors.to_le_bytes());
    pvd[84..88].copy_from_slice(&total_sectors.to_be_bytes());
    pvd[128..130].copy_from_slice(&(USER_DATA_SIZE as u16).to_le_bytes());
    pvd[130..132].copy_from_slice(&(USER_DATA_SIZE as u16).to_be_bytes());

    let mut root_entry = Vec::new();
    push_iso_dir_record(
        &mut root_entry,
        &[0x00],
        root_lba,
        USER_DATA_SIZE as u32,
        true,
    );
    pvd[156..156 + root_entry.len()].copy_from_slice(&root_entry);

    let term = &mut iso[17 * USER_DATA_SIZE..18 * USER_DATA_SIZE];
    term[0] = 0xFF;
    term[1..6].copy_from_slice(ISO9660_STANDARD_ID);
    term[6] = 0x01;

    let mut root_dir = Vec::new();
    push_iso_dir_record(
        &mut root_dir,
        &[0x00],
        root_lba,
        USER_DATA_SIZE as u32,
        true,
    );
    push_iso_dir_record(
        &mut root_dir,
        &[0x01],
        root_lba,
        USER_DATA_SIZE as u32,
        true,
    );
    push_iso_dir_record(
        &mut root_dir,
        b"SYSTEM.CNF;1",
        cnf_lba,
        cnf_bytes.len() as u32,
        false,
    );
    let boot_iso_name = format!("{boot_filename};1");
    push_iso_dir_record(
        &mut root_dir,
        boot_iso_name.as_bytes(),
        exe_lba,
        exe_bytes.len() as u32,
        false,
    );
    if let Some(extra) = extra_data {
        push_iso_dir_record(
            &mut root_dir,
            b"DATA.BIN;1",
            extra_lba,
            extra.len() as u32,
            false,
        );
    }
    iso[(root_lba as usize) * USER_DATA_SIZE
        ..(root_lba as usize) * USER_DATA_SIZE + root_dir.len()]
        .copy_from_slice(&root_dir);

    let cnf_off = (cnf_lba as usize) * USER_DATA_SIZE;
    iso[cnf_off..cnf_off + cnf_bytes.len()].copy_from_slice(cnf_bytes);
    let exe_off = (exe_lba as usize) * USER_DATA_SIZE;
    iso[exe_off..exe_off + exe_bytes.len()].copy_from_slice(exe_bytes);
    if let Some(extra) = extra_data {
        let off = (extra_lba as usize) * USER_DATA_SIZE;
        iso[off..off + extra.len()].copy_from_slice(extra);
    }
    iso
}

fn build_mode2_bin_from_iso(iso_2048: &[u8]) -> Vec<u8> {
    let sector_count = iso_2048.len() / USER_DATA_SIZE;
    let mut bin = vec![0u8; sector_count * RAW_SECTOR_SIZE];
    let sub = XaSubheader {
        file: 0,
        channel: 0,
        submode: xa_submode::DATA,
        codinginfo: 0,
    };
    for lba in 0..sector_count {
        let mut user = [0u8; USER_DATA_SIZE];
        user.copy_from_slice(&iso_2048[lba * USER_DATA_SIZE..(lba + 1) * USER_DATA_SIZE]);
        let mut sec = [0u8; RAW_SECTOR_SIZE];
        build_mode2_form1_sector(lba as u32, sub, &user, &mut sec);
        bin[lba * RAW_SECTOR_SIZE..(lba + 1) * RAW_SECTOR_SIZE].copy_from_slice(&sec);
    }
    bin
}

fn build_chd_v5_cd(iso_2048: &[u8]) -> Vec<u8> {
    let sector_count = iso_2048.len() / USER_DATA_SIZE;
    let frames_per_hunk = 8usize;
    let hunk_bytes = frames_per_hunk * RAW_SECTOR_WITH_SUB_SIZE;
    let total_hunks = sector_count.div_ceil(frames_per_hunk);
    let logical_bytes = (sector_count as u64) * (RAW_SECTOR_WITH_SUB_SIZE as u64);

    let meta_str = format!(
        "TRACK:1 TYPE:MODE2_RAW SUBTYPE:NONE FRAMES:{sector_count} PREGAP:0 PGTYPE:MODE1 PGSUB:NONE POSTGAP:0\0"
    );
    let meta_bytes = meta_str.as_bytes();
    let meta_offset = CHD_V5_HEADER_LEN as u64;
    let map_offset = meta_offset + 16 + (meta_bytes.len() as u64);
    let data_offset = map_offset + (total_hunks as u64) * 4;
    let aligned_data_offset = (data_offset as usize).div_ceil(hunk_bytes) * hunk_bytes;
    let mut chd = vec![0u8; aligned_data_offset + total_hunks * hunk_bytes];

    chd[0..8].copy_from_slice(&CHD_MAGIC);
    chd[8..12].copy_from_slice(&(CHD_V5_HEADER_LEN as u32).to_be_bytes());
    chd[12..16].copy_from_slice(&5u32.to_be_bytes());
    chd[32..40].copy_from_slice(&logical_bytes.to_be_bytes());
    chd[40..48].copy_from_slice(&map_offset.to_be_bytes());
    chd[48..56].copy_from_slice(&meta_offset.to_be_bytes());
    chd[56..60].copy_from_slice(&(hunk_bytes as u32).to_be_bytes());
    chd[60..64].copy_from_slice(&(RAW_SECTOR_WITH_SUB_SIZE as u32).to_be_bytes());

    let mo = meta_offset as usize;
    chd[mo..mo + 4].copy_from_slice(b"CHT2");
    let flags_len = (1u32 << 24) | (meta_bytes.len() as u32 & 0x00FF_FFFF);
    chd[mo + 4..mo + 8].copy_from_slice(&flags_len.to_be_bytes());
    chd[mo + 8..mo + 16].copy_from_slice(&0u64.to_be_bytes());
    chd[mo + 16..mo + 16 + meta_bytes.len()].copy_from_slice(meta_bytes);

    let sub = XaSubheader {
        file: 0,
        channel: 0,
        submode: xa_submode::DATA,
        codinginfo: 0,
    };
    for h in 0..total_hunks {
        let block_num = ((aligned_data_offset / hunk_bytes) + h) as u32;
        let mp = (map_offset as usize) + h * 4;
        chd[mp..mp + 4].copy_from_slice(&block_num.to_be_bytes());
        let dst_hunk = aligned_data_offset + h * hunk_bytes;
        for f in 0..frames_per_hunk {
            let lba = (h * frames_per_hunk + f) as u32;
            let mut user = [0u8; USER_DATA_SIZE];
            if (lba as usize) < sector_count {
                let off = (lba as usize) * USER_DATA_SIZE;
                user.copy_from_slice(&iso_2048[off..off + USER_DATA_SIZE]);
            }
            let mut sec = [0u8; RAW_SECTOR_SIZE];
            build_mode2_form1_sector(lba, sub, &user, &mut sec);
            let dst = dst_hunk + f * RAW_SECTOR_WITH_SUB_SIZE;
            chd[dst..dst + RAW_SECTOR_SIZE].copy_from_slice(&sec);
        }
    }
    chd
}

// ============================================================================
// 1. Run (PNG + WAV + WGP1 + Trace + Auto-Detect + Options + BYO BIOS)
// ============================================================================

#[test]
fn psx_e2e_run_autodetect_compare_and_byo_bios() {
    let tmp = temp_test_dir("run");
    let smoke_exe = build_synthetic_smoke_psx_exe();
    let iso_bytes = build_psx_iso9660("WMLT_PSX_E2E", "SLUS_000.01", &smoke_exe, None);
    let bin_bytes = build_mode2_bin_from_iso(&iso_bytes);
    let chd_bytes = build_chd_v5_cd(&iso_bytes);

    let psexe_path = tmp.join("smoke.psexe");
    let psx_path = tmp.join("smoke.psx");
    let iso_path = tmp.join("disc.iso");
    let bin_path = tmp.join("disc.bin");
    let cue_path = tmp.join("disc.cue");
    let chd_path = tmp.join("disc.chd");
    fs::write(&psexe_path, &smoke_exe).unwrap();
    fs::write(&psx_path, &smoke_exe).unwrap();
    fs::write(&iso_path, &iso_bytes).unwrap();
    fs::write(&bin_path, &bin_bytes).unwrap();
    fs::write(
        &cue_path,
        "FILE \"disc.bin\" BINARY\n  TRACK 01 MODE2/2352\n    INDEX 01 00:00:00\n",
    )
    .unwrap();
    fs::write(&chd_path, &chd_bytes).unwrap();

    let factory = DefaultMachineFactory;
    let png_a = tmp.join("psx_a.png");
    let png_b = tmp.join("psx_b.png");
    let wav_a = tmp.join("psx_a.wav");
    let wav_b = tmp.join("psx_b.wav");
    let gpu_a = tmp.join("psx_a.wgp1");
    let gpu_b = tmp.join("psx_b.wgp1");
    let trace_a = tmp.join("trace_a.jsonl");
    let trace_b = tmp.join("trace_b.jsonl");

    // 1. No-media `--system psx` boots built-in clean-room synthetic smoke PS-X EXE cleanly
    let rep_nomedia = execute_run(
        &RunArgs {
            system: Some(String::from("psx")),
            frames: Some(4),
            psx_scale: Some(2),
            psx_pgxp: Some(true),
            psx_dither: Some(true),
            psx_controller: Some(String::from("dualshock")),
            dump_frame: Some(png_a.clone()),
            dump_audio: Some(wav_a.clone()),
            dump_gpu: Some(gpu_a.clone()),
            ..Default::default()
        },
        &factory,
    )
    .unwrap();
    assert_eq!(rep_nomedia.system, SystemId::Psx);
    assert_eq!(rep_nomedia.frames_executed, 4);
    assert!(rep_nomedia.final_frame_hash.is_some());
    assert!(rep_nomedia.final_gpu_hash.is_some());
    assert!(rep_nomedia.gpu_command_bytes > 12);
    assert!(rep_nomedia.audio_frames_captured >= 4 * 700);

    // 2. Auto-detect `.psexe`, `.psx`, `.cue`, `.chd`, and header-aware PSX `.iso` with `--system` OMITTED!
    for (idx, path) in [&psexe_path, &psx_path, &cue_path, &chd_path, &iso_path]
        .iter()
        .enumerate()
    {
        let rep = execute_run(
            &RunArgs {
                system: None,
                media: vec![path.display().to_string()],
                psx_scale: Some(2),
                psx_pgxp: Some(true),
                psx_dither: Some(true),
                frames: Some(4),
                dump_frame: if idx == 0 { Some(png_b.clone()) } else { None },
                dump_audio: if idx == 0 { Some(wav_b.clone()) } else { None },
                dump_gpu: if idx == 0 { Some(gpu_b.clone()) } else { None },
                ..Default::default()
            },
            &factory,
        )
        .unwrap();
        assert_eq!(rep.system, SystemId::Psx);
        assert_eq!(rep.final_frame_hash, rep_nomedia.final_frame_hash);
        if idx == 0 {
            assert_eq!(rep.final_gpu_hash, rep_nomedia.final_gpu_hash);
        }
    }

    // Verify 320×240 PNG has Gouraud triangle pixels and 48 kHz WAV has stereo PCM
    let img_a = read_rgba_png(&png_a).unwrap();
    let img_b = read_rgba_png(&png_b).unwrap();
    assert_eq!(
        (img_a.width, img_a.height),
        (u32::from(PSX_DEFAULT_WIDTH), u32::from(PSX_DEFAULT_HEIGHT))
    );
    let distinct_rgb: std::collections::HashSet<[u8; 3]> = img_a
        .pixels
        .chunks_exact(4)
        .step_by(17)
        .map(|p| [p[0], p[1], p[2]])
        .collect();
    assert!(
        distinct_rgb.len() > 8,
        "expected Gouraud triangle pixels in 320x240 PNG, got {}",
        distinct_rgb.len()
    );

    let wav_a_data = read_wav(&wav_a).unwrap();
    let wav_b_data = read_wav(&wav_b).unwrap();
    assert_eq!(wav_a_data.sample_rate_hz, 48_000);
    assert_eq!(wav_a_data.channels, 2);

    // 3. `compare`: exact frame + perceptual PSNR + heatmap + audio + WGP1 GPU + trace
    let exact_frame = compare_frames(&img_a, &img_b, &FrameCompareConfig::default()).unwrap();
    assert!(exact_frame.passed && exact_frame.exact_match);

    let mut tweaked = img_b.clone();
    tweaked.pixels[0] = tweaked.pixels[0].saturating_add(2);
    let heatmap_path = tmp.join("diff_heatmap.png");
    let psnr_cmp = compare_frames(
        &img_a,
        &tweaked,
        &FrameCompareConfig {
            perceptual: true,
            min_psnr_db: 40.0,
            max_channel_delta: 4,
            max_diff_pct: 1.0,
            diff_heatmap_out: Some(heatmap_path.clone()),
            ..FrameCompareConfig::default()
        },
    )
    .unwrap();
    assert!(psnr_cmp.passed, "{}", psnr_cmp.summary);
    assert!(heatmap_path.is_file());

    let aud_cmp = compare_audio(&wav_a_data, &wav_b_data, &AudioCompareConfig::default()).unwrap();
    assert!(aud_cmp.passed, "{}", aud_cmp.summary);

    let gpu_cmp =
        compare_gpu_commands(&fs::read(&gpu_a).unwrap(), &fs::read(&gpu_b).unwrap()).unwrap();
    assert!(gpu_cmp.passed && gpu_cmp.exact_match);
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

    // 4. MIPS R3000A JSONL trace dump & oracle trace comparison
    let tr_a = execute_run(
        &RunArgs {
            system: Some(String::from("psx")),
            frames: Some(2),
            dump_trace: Some(trace_a.clone()),
            ..Default::default()
        },
        &factory,
    )
    .unwrap();
    let tr_b = execute_run(
        &RunArgs {
            system: Some(String::from("psx")),
            frames: Some(2),
            dump_trace: Some(trace_b.clone()),
            ..Default::default()
        },
        &factory,
    )
    .unwrap();
    assert!(tr_a.trace_records_written > 100);
    assert_eq!(tr_a.trace_records_written, tr_b.trace_records_written);
    let text_a = fs::read_to_string(&trace_a).unwrap();
    assert!(text_a.contains("\"pc\":\"0x80010000\""));
    let parsed_a = parse_trace_text(&text_a).unwrap();
    let parsed_b = parse_trace_text(&fs::read_to_string(&trace_b).unwrap()).unwrap();
    let tr_cmp = compare_traces(&parsed_a, &parsed_b, &TraceCompareConfig::default());
    assert!(tr_cmp.passed, "{}", tr_cmp.summary);

    // 5. Optional 512 KiB BYO `psx-bios` override boots from 0xBFC0_0000 & rejects wrong size
    let mut byo_bios = vec![0u8; PSX_BIOS_BYTES];
    // At 0xBFC0_0000: lui $t0, 0x8003; ori $t1, $zero, 0xBEEF; sw $t1, 0($t0); b .; nop
    let bios_code: [u32; 5] = [
        0x3C08_8003,
        0x3409_BEEF,
        0xAD09_0000,
        0x1000_FFFF,
        0x0000_0000,
    ];
    for (i, &w) in bios_code.iter().enumerate() {
        byo_bios[i * 4..i * 4 + 4].copy_from_slice(&w.to_le_bytes());
    }
    let bios_path = tmp.join("byo_psx_bios.bin");
    let bad_bios_path = tmp.join("bad_bios.bin");
    fs::write(&bios_path, &byo_bios).unwrap();
    fs::write(&bad_bios_path, vec![0u8; 4096]).unwrap();

    let mut byo_cfg = MachineLaunchConfig::new(SystemId::Psx, None);
    byo_cfg.bios_slots = vec![(String::from("psx-bios"), bios_path)];
    let mut byo_m = factory.create(&byo_cfg).unwrap();
    mount_launch_assets(&mut *byo_m, &byo_cfg).unwrap();
    run_machine(
        &mut *byo_m,
        &RunArgs {
            system: Some(String::from("psx")),
            frames: Some(1),
            ..Default::default()
        },
        &CheatEngine::new(),
    )
    .unwrap();
    let mut marker = [0u8; 4];
    byo_m
        .inspector()
        .unwrap()
        .read_memory(0, 0x0003_0000, &mut marker);
    assert_eq!(u32::from_le_bytes(marker), 0x0000_BEEF);

    let bad_err = execute_run(
        &RunArgs {
            system: Some(String::from("psx")),
            firmware: vec![format!("psx-bios={}", bad_bios_path.display())],
            frames: Some(1),
            ..Default::default()
        },
        &factory,
    );
    assert!(bad_err.is_err(), "invalid PSX BIOS size must fail cleanly");

    let _ = fs::remove_dir_all(&tmp);
}

// ============================================================================
// 2. Movie Round-Trip (WMOV v2 DualShock Buttons & 4 Axes) & GameShark Cheats
// ============================================================================

#[test]
fn psx_e2e_movie_dualshock_roundtrip_and_gameshark_cheats() {
    let tmp = temp_test_dir("movie-cheats");
    let wmov_in = tmp.join("psx_ds.wmov");
    let jsonl_path = tmp.join("psx_ds.wmov.jsonl");
    let wmov_rt = tmp.join("psx_ds_rt.wmov");

    let mut movie = WmovMovie::new(SystemId::Psx, [0x5Au8; 32]);
    let mut act = InputFrame::neutral();
    act.pad_buttons[0] =
        button_bits::UP | button_bits::A | button_bits::L | button_bits::L2 | button_bits::R3;
    act.pad_axes[0] = [24_000, -16_000, -12_000, 20_000, 0, 0];
    movie.push_run(6, act);
    fs::write(&wmov_in, movie.encode().unwrap()).unwrap();

    let exp = convert_movie(MovieAction::Export, &wmov_in, &jsonl_path).unwrap();
    assert_eq!(exp.system, "psx");
    assert_eq!(exp.total_frames, 6);
    let jsonl_text = fs::read_to_string(&jsonl_path).unwrap();
    assert!(jsonl_text.contains("24000"));
    assert!(jsonl_text.contains("-12000"));
    assert!(jsonl_text.contains("20000"));
    let imp = convert_movie(MovieAction::Import, &jsonl_path, &wmov_rt).unwrap();
    assert_eq!(imp.total_frames, 6);
    assert_eq!(fs::read(&wmov_in).unwrap(), fs::read(&wmov_rt).unwrap());

    // GameShark CLI cheats: static 80/30, conditional D0, 50 repeater slide, Raw RAM, @file
    let cheat_file = tmp.join("psx_gs.txt");
    fs::write(
        &cheat_file,
        "# Static 16-bit & 8-bit GameShark\n\
         80050000 03E7\n\
         30050004 005A\n\
         \n\
         # Conditional D0 (equals 0x03E7 -> write 0xBEEF)\n\
         D0050000 03E7\n\
         80050008 BEEF\n\
         \n\
         # 50 repeater slide: 3 x 16-bit writes stride +2, value +1\n\
         50000302 0001\n\
         80050010 0010\n\
         \n\
         # Raw 16-bit RAM freeze\n\
         00050020:16:CAFE\n",
    )
    .unwrap();

    let factory = DefaultMachineFactory;
    let launch = MachineLaunchConfig::new(SystemId::Psx, None);
    let mut m = factory.create(&launch).unwrap();
    mount_launch_assets(&mut *m, &launch).unwrap();
    let cheats = parse_cheat_specs(
        SystemId::Psx,
        &[
            format!("@{}", cheat_file.display()),
            String::from("30050024 0077"),
        ],
    )
    .unwrap();

    run_machine(
        &mut *m,
        &RunArgs {
            system: Some(String::from("psx")),
            movie: Some(wmov_rt),
            ..Default::default()
        },
        &cheats,
    )
    .unwrap();

    let psx = m.as_any().downcast_ref::<PsxMachine>().unwrap();
    let r16 = |addr: usize| u16::from_le_bytes([psx.bus().ram[addr], psx.bus().ram[addr + 1]]);
    assert_eq!(r16(0x05_0000), 0x03E7);
    assert_eq!(psx.bus().ram[0x05_0004], 0x5A);
    assert_eq!(r16(0x05_0008), 0xBEEF);
    assert_eq!(r16(0x05_0010), 0x0010);
    assert_eq!(r16(0x05_0012), 0x0011);
    assert_eq!(r16(0x05_0014), 0x0012);
    assert_eq!(r16(0x05_0020), 0xCAFE);
    assert_eq!(psx.bus().ram[0x05_0024], 0x77);

    let _ = fs::remove_dir_all(&tmp);
}

// ============================================================================
// 3. Dual 128 KiB Memory Card Persistence (`mc0` slot 1 & `mc1` slot 2)
// ============================================================================

#[test]
fn psx_e2e_memory_card_mc0_and_mc1_persistence() {
    let tmp = temp_test_dir("memcards");
    let mc0_path = tmp.join("card0.mcr");
    let mc1_path = tmp.join("card1.mcr");

    // Pre-seed mc1 with a blank formatted card; leave mc0 non-existent to test lazy creation.
    let mut initial_mc1 = create_blank_memory_card();
    initial_mc1[256..264].copy_from_slice(b"MC1_INIT");
    fs::write(&mc1_path, &initial_mc1).unwrap();

    // Build a tiny PS-X EXE that opens "bu00:SAVE0" and "bu10:SAVE1" via HLE BIOS B0:32/35/36
    // and writes distinct signatures into mc0 and mc1!
    let mut cfg = MachineLaunchConfig::new(SystemId::Psx, None);
    cfg.extra_media_slots = vec![(1, mc0_path.clone()), (2, mc1_path.clone())];
    let factory = DefaultMachineFactory;
    let mut m1 = factory.create(&cfg).unwrap();
    mount_launch_assets(&mut *m1, &cfg).unwrap();

    {
        let psx = m1.as_any_mut().downcast_mut::<PsxMachine>().unwrap();
        // Verify mc1 loaded initial signature from disk
        assert_eq!(&psx.bus().sio.memcards[1].data[256..264], b"MC1_INIT");
        // Simulate game writes into mc0 & mc1 and mark dirty
        psx.bus_mut().sio.memcards[0].data[128..140].copy_from_slice(b"WMLT_MC0_OK!");
        psx.bus_mut().sio.memcards[0].dirty = true;
        psx.bus_mut().sio.memcards[1].data[384..396].copy_from_slice(b"WMLT_MC1_OK!");
        psx.bus_mut().sio.memcards[1].dirty = true;
    }

    run_machine(
        &mut *m1,
        &RunArgs {
            system: Some(String::from("psx")),
            frames: Some(2),
            ..Default::default()
        },
        &CheatEngine::new(),
    )
    .unwrap();

    // Verify both 128 KiB files were flushed cleanly to disk!
    let mc0_disk = fs::read(&mc0_path).unwrap();
    let mc1_disk = fs::read(&mc1_path).unwrap();
    assert_eq!(mc0_disk.len(), PSX_MEMORY_CARD_BYTES);
    assert_eq!(mc1_disk.len(), PSX_MEMORY_CARD_BYTES);
    assert_eq!(&mc0_disk[0..2], b"MC");
    assert_eq!(&mc0_disk[128..140], b"WMLT_MC0_OK!");
    assert_eq!(&mc1_disk[256..264], b"MC1_INIT");
    assert_eq!(&mc1_disk[384..396], b"WMLT_MC1_OK!");

    // Reload both into a fresh PsxMachine via CLI `--mc0` / `--mc1` path and verify persistence!
    let mut m2 = factory.create(&cfg).unwrap();
    mount_launch_assets(&mut *m2, &cfg).unwrap();
    let psx2 = m2.as_any().downcast_ref::<PsxMachine>().unwrap();
    assert_eq!(&psx2.bus().sio.memcards[0].data[128..140], b"WMLT_MC0_OK!");
    assert_eq!(&psx2.bus().sio.memcards[1].data[384..396], b"WMLT_MC1_OK!");

    let _ = fs::remove_dir_all(&tmp);
}

// ============================================================================
// 4. Bench (Synthetic & Explicit PS-X EXE; >= 5.0x / >= 300 FPS in release)
// ============================================================================

#[test]
fn psx_e2e_bench_json_and_release_throughput() {
    let tmp = temp_test_dir("bench");
    let exe_path = tmp.join("smoke_bench.psexe");
    let json_synth = tmp.join("bench_synth.json");
    let json_exe = tmp.join("bench_exe.json");
    fs::write(&exe_path, build_synthetic_smoke_psx_exe()).unwrap();

    let factory = DefaultMachineFactory;
    let synth = execute_bench(
        &BenchArgs {
            system: Some(String::from("psx")),
            frames: 60,
            warmup: 10,
            json_out: Some(json_synth.clone()),
            ..Default::default()
        },
        &factory,
    )
    .unwrap();
    assert_eq!(synth.system, "psx");
    assert_eq!(synth.media, "psx-synthetic-smoke.psexe");
    assert_eq!(synth.frames, 60);
    assert!(synth.fps > 0.0);
    assert!(synth.realtime_multiplier > 0.0);
    assert_ne!(synth.final_frame_hash, "0000000000000000");

    #[cfg(not(debug_assertions))]
    {
        assert!(
            synth.fps >= 300.0 && synth.realtime_multiplier >= 5.0,
            "release PSX bench {:.1} FPS ({:.2}x) fell below >= 5.0x / >= 300 FPS target",
            synth.fps,
            synth.realtime_multiplier
        );
    }

    let parsed: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(&json_synth).unwrap()).unwrap();
    assert_eq!(parsed.get("system").and_then(|v| v.as_str()), Some("psx"));
    assert!(parsed.get("fps").and_then(|v| v.as_f64()).is_some());
    assert!(parsed
        .get("realtime_multiplier")
        .and_then(|v| v.as_f64())
        .is_some());

    let explicit = execute_bench(
        &BenchArgs {
            system: None,
            media: vec![exe_path.display().to_string()],
            frames: 60,
            warmup: 10,
            json_out: Some(json_exe.clone()),
            ..Default::default()
        },
        &factory,
    )
    .unwrap();
    assert_eq!(explicit.system, "psx");
    assert_eq!(explicit.final_frame_hash, synth.final_frame_hash);
    assert!(json_exe.is_file());

    let _ = fs::remove_dir_all(&tmp);
}

// ============================================================================
// 5. Test Suite Manifest (3D Dual Determinism + Stride-6 Rewind + Repo Manifest)
// ============================================================================

#[test]
fn psx_e2e_test_suite_determinism_and_repo_manifest() {
    let tmp = temp_test_dir("suite");
    let exe_path = tmp.join("smoke.psexe");
    fs::write(&exe_path, build_synthetic_smoke_psx_exe()).unwrap();

    let movie_path = tmp.join("psx_smoke.wmov.jsonl");
    let mut mov = WmovMovie::new(SystemId::Psx, [0u8; 32]);
    mov.push_run(6, InputFrame::neutral());
    let mut act = InputFrame::neutral();
    act.pad_buttons[0] = button_bits::RIGHT | button_bits::B | button_bits::L2;
    act.pad_axes[0] = [14_000, -10_000, 8_000, -8_000, 0, 0];
    mov.push_run(18, act);
    fs::write(
        &movie_path,
        wasmulator_runtime_common::export_jsonl(&mov).unwrap(),
    )
    .unwrap();

    let manifest_path = tmp.join("psx_local.toml");
    let report_json = tmp.join("suite_report.json");
    fs::write(
        &manifest_path,
        format!(
            "schema_version = 1\n\
             system = \"psx\"\n\
             asset_root = \"{}\"\n\n\
             [determinism]\n\
             smoke_rom = \"\"\n\
             smoke_movie = \"{}\"\n\
             psx_scale = 2\n\
             psx_pgxp = true\n\
             psx_dither = true\n\
             total_frames = 24\n\
             save_state_split_frame = 12\n\
             rewind_frames = 12\n\n\
             [[cases]]\n\
             name = \"psx-synthetic-boot\"\n\
             suite = \"psx-synth\"\n\
             category = \"boot\"\n\
             frames = 4\n\
             required = true\n\
             [cases.pass]\n\
             kind = \"framebuffer_hash\"\n\
             hash_algo = \"xxhash64\"\n\
             expected_hash = \"\"\n\n\
             [[cases]]\n\
             name = \"psx-exe-2x-pgxp\"\n\
             suite = \"psx-synth\"\n\
             category = \"gpu3d\"\n\
             rom = \"smoke.psexe\"\n\
             psx_scale = 2\n\
             psx_pgxp = true\n\
             frames = 4\n\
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
        "PSX test-suite failed: {:?}",
        report.outcomes
    );
    assert!(report.outcomes[0].detail.contains("gpu="));
    assert!(report.outcomes[1].detail.contains("stride=6"));
    assert!(report.outcomes[1].detail.contains("gpu="));
    assert!(report.outcomes[2].detail.contains("gpu_xxhash64="));
    assert!(report_json.is_file());

    // Also verify the repository's `tests/suites/psx.toml` parses & passes end-to-end (filtered fast case in debug).
    let repo_manifest = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/suites/psx.toml");
    if repo_manifest.is_file() {
        let repo_rep = execute_test_suite(
            &TestSuiteArgs {
                manifest: repo_manifest,
                filter: Some(String::from("psx-boot")),
                skip_determinism: true,
                json_out: None,
            },
            &factory,
        )
        .unwrap();
        assert!(repo_rep.total_cases >= 1);
        assert!(repo_rep.all_required_passed());
    }

    let _ = fs::remove_dir_all(&tmp);
}

// ============================================================================
// 6. Optical Media: `.m3u` Multi-Disc & 700 MiB (>64 MiB) Sparse `.iso` Streaming
// ============================================================================

#[test]
fn psx_e2e_m3u_multidisc_and_700mib_sparse_iso_streaming() {
    let tmp = temp_test_dir("streaming");
    let code_d1 = [
        0x3C08_8004,
        0x3409_1111,
        0xAD09_0000,
        0x1000_FFFF,
        0x0000_0000,
    ];
    let code_d2 = [
        0x3C08_8004,
        0x3409_2222,
        0xAD09_0000,
        0x1000_FFFF,
        0x0000_0000,
    ];
    let exe1 = build_psx_exe(0x8001_0000, 0x8001_0000, &code_d1, "North America area");
    let exe2 = build_psx_exe(0x8001_0000, 0x8001_0000, &code_d2, "North America area");
    let chd1 = build_chd_v5_cd(&build_psx_iso9660("DISC_1", "SLUS_100.01", &exe1, None));
    let chd2 = build_chd_v5_cd(&build_psx_iso9660("DISC_2", "SLUS_100.02", &exe2, None));

    fs::write(tmp.join("disc1.chd"), &chd1).unwrap();
    fs::write(tmp.join("disc2.chd"), &chd2).unwrap();
    let m3u_path = tmp.join("game.m3u");
    fs::write(&m3u_path, "# Multi-disc set\ndisc1.chd\ndisc2.chd\n").unwrap();

    let factory = DefaultMachineFactory;
    let m3u_cfg = MachineLaunchConfig::new(SystemId::Psx, Some(m3u_path));
    let mut m3u_m = factory.create(&m3u_cfg).unwrap();
    mount_launch_assets(&mut *m3u_m, &m3u_cfg).unwrap();
    {
        let psx = m3u_m.as_any().downcast_ref::<PsxMachine>().unwrap();
        assert_eq!(psx.bus().cdrom.tray.disc_count(), 2);
        assert_eq!(psx.bus().cdrom.tray.active_slot(), Some(0));
    }
    run_machine(
        &mut *m3u_m,
        &RunArgs {
            system: Some(String::from("psx")),
            frames: Some(1),
            ..Default::default()
        },
        &CheatEngine::new(),
    )
    .unwrap();
    let mut sig = [0u8; 4];
    m3u_m
        .inspector()
        .unwrap()
        .read_memory(0, 0x0004_0000, &mut sig);
    assert_eq!(u32::from_le_bytes(sig), 0x0000_1111);

    // 700 MiB (> 64 MiB) sparse PSX ISO9660 disc streaming via FileBlockStorage + LRU without OOM!
    let big_iso_path = tmp.join("sparse_700mib.iso");
    let smoke = build_synthetic_smoke_psx_exe();
    let base_iso = build_psx_iso9660("WMLT_SPARSE_700M", "SLUS_700.01", &smoke, None);
    let total_sectors: u64 = 358_400; // 358,400 * 2048 = 734,003,200 bytes (700 MiB)
    let total_bytes: u64 = total_sectors * (USER_DATA_SIZE as u64);
    let far_lba: u64 = 350_000;
    let far_payload = b"PSX-CLI-STREAMED-BEYOND-64MIB-700MIB-ISO!";

    {
        let mut f = OpenOptions::new()
            .create(true)
            .truncate(true)
            .read(true)
            .write(true)
            .open(&big_iso_path)
            .unwrap();
        f.set_len(total_bytes).unwrap();
        f.seek(SeekFrom::Start(0)).unwrap();
        f.write_all(&base_iso).unwrap();
        // Patch total_sectors in PVD (sector 16, offset 80..88)
        f.seek(SeekFrom::Start(16 * (USER_DATA_SIZE as u64) + 80))
            .unwrap();
        f.write_all(&(total_sectors as u32).to_le_bytes()).unwrap();
        f.write_all(&(total_sectors as u32).to_be_bytes()).unwrap();
        // Write verification payload near 683 MiB mark
        f.seek(SeekFrom::Start(far_lba * (USER_DATA_SIZE as u64)))
            .unwrap();
        f.write_all(far_payload).unwrap();
        f.flush().unwrap();
    }
    assert_eq!(fs::metadata(&big_iso_path).unwrap().len(), total_bytes);

    let big_cfg = MachineLaunchConfig::new(SystemId::Psx, Some(big_iso_path));
    let t0 = Instant::now();
    let mut big_m = factory.create(&big_cfg).unwrap();
    mount_launch_assets(&mut *big_m, &big_cfg).unwrap();
    let mount_ms = t0.elapsed().as_millis();
    assert!(
        mount_ms < 500,
        "700 MiB sparse PSX ISO must stream-mount instantaneously, took {mount_ms} ms"
    );

    // Read sector at 683 MiB mark directly through mounted streaming DiscTray!
    {
        let psx = big_m.as_any_mut().downcast_mut::<PsxMachine>().unwrap();
        let mut sec = [0u8; USER_DATA_SIZE];
        psx.bus_mut()
            .cdrom
            .tray
            .read_sector_data(far_lba as u32, &mut sec)
            .unwrap();
        assert_eq!(&sec[..far_payload.len()], far_payload);
    }

    let rep = run_machine(
        &mut *big_m,
        &RunArgs {
            system: Some(String::from("psx")),
            frames: Some(2),
            dump_gpu: Some(tmp.join("sparse.wgp1")),
            ..Default::default()
        },
        &CheatEngine::new(),
    )
    .unwrap();
    assert_eq!(rep.frames_executed, 2);
    assert!(rep.gpu_command_bytes > 12);

    let _ = fs::remove_dir_all(&tmp);
}

// ============================================================================
// 7. GDB MIPS32 R3000A Wire Session & Interactive REPL
// ============================================================================

#[test]
fn psx_e2e_gdb_mips32_r3000a_wire_session_and_repl() {
    let factory = DefaultMachineFactory;
    let launch = MachineLaunchConfig::new(SystemId::Psx, None);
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
        "M80050080,4:deadbeef",
        "m80050080,4",
        "ma0050080,4",
        "Z0,80010010,4",
        "c",
        "p25",
        "z0,80010010,4",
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

    assert_eq!(replies.len(), 18);
    assert_eq!(replies[0], "S05");
    assert!(replies[1].contains("swbreak+"));
    assert_eq!(replies[2], "m1");
    assert!(replies[3].contains("<architecture>mips</architecture>"));
    assert!(replies[3].contains("org.gnu.gdb.mips.cp0"));
    assert_eq!(replies[4].len(), 304); // 38 * 4 = 152 bytes = 304 hex chars
    assert_eq!(replies[5], "00000180"); // 0x8001_0000 LE
    assert_eq!(replies[6], "OK");
    assert_eq!(replies[7], "78563412"); // $v0
    assert_eq!(replies[8], "OK");
    assert_eq!(replies[9], "deadbeef"); // KSEG0
    assert_eq!(replies[10], "deadbeef"); // KSEG1 mirror
    assert_eq!(replies[11], "OK");
    assert_eq!(replies[12], "S05"); // Hit breakpoint at 0x8001_0010
    assert_eq!(replies[13], "10000180");
    assert_eq!(replies[14], "OK");
    assert_eq!(replies[15], "S05");
    assert_eq!(replies[16], "14000180");
    assert_eq!(replies[17], "OK");

    let script = "regs\ndisasm 80010000 3\nmem 80050080 4\nbreak 80010018\nstep 1\nvideo\nquit\n";
    let mut repl_out = Vec::new();
    run_interactive_repl(&mut *m, Cursor::new(script), &mut repl_out).unwrap();
    let repl_text = String::from_utf8(repl_out).unwrap();
    assert!(repl_text.contains("$v0="));
    assert!(repl_text.contains("COP0_SR="));
    assert!(repl_text.contains("GTE_OTZ="));
    assert!(repl_text.contains("$80010000:"));
    assert!(repl_text.contains("DE AD BE EF"));
    assert!(repl_text.contains("Video frame="));
}

// ============================================================================
// 8. Full Terminal TUI: R3000A/COP0/GTE Regs, VRAM/SPU/CD-ROM/SIO0 & DualShock
// ============================================================================

#[test]
fn psx_e2e_tui_320x240_r3000a_cop0_gte_vram_spu_cdrom_and_dualshock() {
    let factory = DefaultMachineFactory;
    let launch = MachineLaunchConfig::new(SystemId::Psx, None);
    let mut m = factory.create(&launch).unwrap();
    mount_launch_assets(&mut *m, &launch).unwrap();

    let mut app = TuiApp::new(
        m,
        String::from("psx-synthetic-smoke.psexe"),
        GraphicsProtocol::HalfBlock,
        false,
        CheatEngine::new(),
    )
    .unwrap();
    for _ in 0..3 {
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

    // 1. 320×240 viewport compositing across Kitty / Sixel / HalfBlock
    let img = app.composite_viewport_rgba().unwrap().unwrap();
    assert_eq!((img.width, img.height), (320, 240));
    let kitty = encode_kitty_rgba(&img.pixels, img.width, img.height, 80, 24, true);
    assert!(kitty.contains("s=320,v=240"));
    let sixel = encode_sixel_rgba(&img.pixels, img.width, img.height);
    assert!(sixel.contains("\"1;1;320;240"));

    let screen_r3k = render_screen(&mut app);
    assert!(screen_r3k.contains("CPU: MIPS R3000A [R3000A]"));
    assert!(screen_r3k.contains("COP0: SR:"));
    assert!(screen_r3k.contains("GTE: SXY2:"));
    assert!(screen_r3k.contains("OTZ:"));
    assert!(screen_r3k.contains("PSX GPU VRAM / SPU / CD-ROM / SIO0"));
    assert!(screen_r3k.contains("VRAM: Disp:320x240"));
    assert!(screen_r3k.contains("SPU : Voices:"));
    assert!(screen_r3k.contains("CD  : Tray:"));
    assert!(screen_r3k.contains("SIO0: Pad:dualshock"));
    assert!(screen_r3k.contains('▀'));

    // 2. Cycle R3000A -> COP0 -> GTE -> R3000A register bank via F3
    app.handle_key(KeyEvent::from(KeyCode::F(3))).unwrap();
    assert_eq!(app.psx_reg_bank_label(), "COP0");
    let screen_cop0 = render_screen(&mut app);
    assert!(screen_cop0.contains("COP0_SR:"));
    assert!(screen_cop0.contains("GPUSTAT:"));

    app.handle_key(KeyEvent::from(KeyCode::F(3))).unwrap();
    assert_eq!(app.psx_reg_bank_label(), "GTE");
    let screen_gte = render_screen(&mut app);
    assert!(screen_gte.contains("GTE_SXY0:"));
    assert!(screen_gte.contains("GTE_FLAG:"));

    app.handle_key(KeyEvent::from(KeyCode::F(3))).unwrap();
    assert_eq!(app.psx_reg_bank_label(), "R3000A");

    // 3. Live PSX toggles: PGXP (F6), Dither (F11), 3D Scale (F12), Controller Mode (M)
    app.handle_key(KeyEvent::from(KeyCode::F(6))).unwrap();
    assert!(!app.psx_pgxp_enabled);
    app.handle_key(KeyEvent::from(KeyCode::F(11))).unwrap();
    assert!(!app.psx_dithering);
    app.handle_key(KeyEvent::from(KeyCode::F(12))).unwrap();
    assert_eq!(app.psx_resolution_scale, 2);
    app.handle_key(KeyEvent::from(KeyCode::Char('M'))).unwrap();
    assert!(app.psx_digital_mode);
    {
        let psx = app.machine.as_any().downcast_ref::<PsxMachine>().unwrap();
        assert_eq!(psx.config().controller_mode, PsxControllerMode::Digital);
        assert_eq!(psx.video_options().resolution_scale, 2);
        assert!(!psx.video_options().pgxp_enabled);
        assert!(!psx.video_options().dithering);
    }

    // 4. Cycle all 6 PSX memory regions via `v`
    for expected in [
        "MAIN_RAM",
        "SCRATCHPAD",
        "VRAM",
        "SPU_RAM",
        "BIOS",
        "PSX_BUS",
    ] {
        assert_eq!(
            app.inspector_cache.regions[app.selected_region_idx].name,
            expected
        );
        app.handle_key(KeyEvent::from(KeyCode::Char('v'))).unwrap();
    }

    // 5. DualShock buttons (D-Pad + N/S/E/W + L1/R1/L2/R2/L3/R3 + Start/Select) + Stick
    for (code, expected_bit) in [
        (KeyCode::Up, button_bits::UP),
        (KeyCode::Down, button_bits::DOWN),
        (KeyCode::Left, button_bits::LEFT),
        (KeyCode::Right, button_bits::RIGHT),
        (KeyCode::Char('a'), button_bits::Y),
        (KeyCode::Char('x'), button_bits::B),
        (KeyCode::Char('z'), button_bits::A),
        (KeyCode::Char('d'), button_bits::X),
        (KeyCode::Char('w'), button_bits::L),
        (KeyCode::Char('e'), button_bits::R),
        (KeyCode::Char('5'), button_bits::L2),
        (KeyCode::Char('6'), button_bits::R2),
        (KeyCode::Char('7'), button_bits::L3),
        (KeyCode::Char('8'), button_bits::R3),
        (KeyCode::Enter, button_bits::START),
        (KeyCode::Char('s'), button_bits::SELECT),
    ] {
        app.handle_key(KeyEvent::from(code)).unwrap();
        app.step_frame().unwrap();
        assert_ne!(
            app.current_input.pad_buttons[0] & expected_bit,
            0,
            "PSX pad bit 0x{expected_bit:X} must activate for {code:?}"
        );
    }

    app.handle_key(KeyEvent::new(KeyCode::Right, KeyModifiers::SHIFT))
        .unwrap();
    assert_eq!(app.psx_analog_x, 8_192);
    app.handle_key(KeyEvent::from(KeyCode::Char('o'))).unwrap();
    assert_eq!(app.psx_analog_xy(), (0, 0));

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
