// SPDX-License-Identifier: MIT
//! End-to-end integration tests wiring `wasmulator-cli` against the real `wasmulator-x68k` core:
//! - `.xdf`/`.dim`/`.hdf`/`.hds` auto-detection without `--system`
//! - Headless `run` (PNG, 48 kHz stereo WAV, M68k JSONL CPU trace, `--profile x68000-ace|x68000-xvi|x68030`,
//!   `--x68k-ram-mb 2..12`, live video layer visibility flags & extended sprite limit)
//! - `compare` (bit-exact 2D PNG, 48 kHz WAV, and M68k CPU trace comparison)
//! - `bench` JSON output (HLE standby fallback + open `.xdf` image)
//! - `test-suite` (`tests/suites/x68k.toml` + SaveState split-run & adaptive Rewind stride 4/5/6)
//! - `movie` (`tests/movies/x68k-smoke.wmov.jsonl` `WMOV` v2 binary/JSONL round-trip & replay)
//! - Raw 24-bit/32-bit RAM & CoW IPL ROM cheats
//! - Dual `.xdf`/`.dim` FDD (`--media` + `--disk2`), writable `.xdf` persistence, and CoW `.hdf`
//!   HDD `WCOV` overlay persistence across independent CLI runs via `--hdd` + `--save`
//! - X68030 32-bit ISA / PMMU / MC68881 FPU + optional BYO IPL (`--firmware x68k-ipl=...` and
//!   `buffis/x68k-testipl` when present in git-ignored `local/test-suites/x68k/testipl/`)
//! - Motorola 68k big-endian GDB RSP wire session & interactive CLI debugger REPL
//! - Full Terminal TUI (`TuiApp` + `TestBackend`: M68k/PMMU/FPU banks, Text/GVRAM/BG/Sprite toggles,
//!   YM2151/ADPCM/DMAC monitor, FDD0/FDD1 hot-swap & CoW telemetry, Intl/JIS keyboard capture,
//!   Kitty/Sixel/Half-Block encoders).

#![cfg(feature = "sys-x68k")]

use std::fs;
use std::io::Cursor;
use std::path::{Path, PathBuf};

use crossterm::event::{KeyCode, KeyEvent, KeyModifiers};
use ratatui::backend::TestBackend;
use ratatui::Terminal;
use wasmulator_cli::bench::execute_bench;
use wasmulator_cli::cli::{
    BenchArgs, CompareArgs, CompareMode, MovieAction, RunArgs, TestSuiteArgs,
};
use wasmulator_cli::compare::{
    compare_audio, compare_frames, compare_traces, execute_compare, parse_trace_text,
    AudioCompareConfig, FrameCompareConfig, TraceCompareConfig,
};
use wasmulator_cli::factory::{
    flush_x68k_persistent_save, mount_launch_assets, parse_cheat_specs, DefaultMachineFactory,
    MachineFactory, MachineLaunchConfig,
};
use wasmulator_cli::gdb::{frame_rsp_packet, parse_rsp_packet, run_interactive_repl, serve_gdb_io};
use wasmulator_cli::media_io::{read_rgba_png, read_wav};
use wasmulator_cli::movie_cmd::convert_movie;
use wasmulator_cli::run::{execute_run, load_movie_file, run_machine};
use wasmulator_cli::test_suite::{
    execute_test_suite, parse_suite_manifest, run_determinism_checks,
};
use wasmulator_cli::tui::graphics::{encode_kitty_rgba, encode_sixel_rgba, GraphicsProtocol};
use wasmulator_cli::tui::state::TuiApp;
use wasmulator_cli::tui::ui::draw_tui;
use wasmulator_core_api::{InputFrame, KeyboardLayout, Machine, MemoryBlockStorage, SystemId};
use wasmulator_runtime_common::{CheatEngine, WCOV_HEADER_LEN, WCOV_MAGIC};
use wasmulator_x68k::{X68kConfig, X68kMachine, X68kProfile, X68K_IPL_ROM_BYTES};

/// Standard Sharp X68000 5.25" 2HD `.xdf` floppy size (77 cyls × 2 heads × 8 × 1024 B).
const XDF_IMAGE_SIZE: usize = 77 * 2 * 8 * 1024;

/// Wraps a raw 1.2 MiB 2HD `.xdf` payload inside a canonical 256-byte `DIFC HEADER` `.dim` image.
fn wrap_xdf_as_dim(xdf: &[u8]) -> Vec<u8> {
    assert_eq!(xdf.len(), XDF_IMAGE_SIZE);
    let mut header = [0u8; 256];
    header[0] = 0x00; // Media type 0x00 = 2HD
    for b in &mut header[1..=154] {
        *b = 1; // All 154 tracks present
    }
    header[0xAB..0xAB + 11].copy_from_slice(b"DIFC HEADER");
    let mut out = Vec::with_capacity(256 + xdf.len());
    out.extend_from_slice(&header);
    out.extend_from_slice(xdf);
    out
}

fn temp_test_dir(tag: &str) -> PathBuf {
    let dir =
        std::env::temp_dir().join(format!("wasmulator-x68k-e2e-{tag}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .canonicalize()
        .unwrap()
}

/// Locates git-ignored `local/test-suites/x68k` cleanly across main checkouts and git worktrees
/// without hardcoding any user-specific path.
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
    let root = repo_root();
    let direct = root.join("local/test-suites/x68k");
    if direct.is_dir() {
        return Some(direct);
    }
    let dot_git = root.join(".git");
    if dot_git.is_file() {
        if let Ok(content) = fs::read_to_string(&dot_git) {
            if let Some(gitdir_str) = content.trim().strip_prefix("gitdir:") {
                let raw = PathBuf::from(gitdir_str.trim());
                let gitdir = if raw.is_absolute() {
                    raw
                } else {
                    root.join(raw)
                };
                for ancestor in gitdir.ancestors() {
                    if ancestor.file_name().and_then(|n| n.to_str()) == Some(".git") {
                        if let Some(main_root) = ancestor.parent() {
                            let cand = main_root.join("local/test-suites/x68k");
                            if cand.is_dir() {
                                return Some(cand);
                            }
                        }
                    }
                }
            }
        }
    }
    None
}

/// Appends a big-endian 16-bit M68k instruction word to `code`.
fn emit_w(code: &mut Vec<u8>, w: u16) {
    code.extend_from_slice(&w.to_be_bytes());
}

/// Appends a big-endian 32-bit M68k immediate/address longword to `code`.
fn emit_l(code: &mut Vec<u8>, l: u32) {
    code.extend_from_slice(&l.to_be_bytes());
}

/// Builds a self-contained bootable 1.2 MiB `.xdf` floppy image whose boot sector (loaded by
/// clean-room HLE IPL to `$002000`) renders colored bars into GVRAM, programs YM2151 OPM to emit
/// audible stereo FM audio, writes a marker at Main RAM `$010000`, and optionally writes a 1 KiB
/// sector back to FDD0 via HLE IOCS `_B_WRITE` (`D0=$47`).
fn build_synthetic_boot_xdf(write_fdd_sector: bool) -> Vec<u8> {
    let mut code = Vec::new();

    // 1. Set Vicon R0/R2 + GVRAM palette colors 1..4 so 512x512 output is visually non-blank.
    // MOVE.W #$0000, ($E82400).L   ; Vicon R0 = 512x512 16-color
    emit_w(&mut code, 0x33FC);
    emit_w(&mut code, 0x0000);
    emit_l(&mut code, 0x00E8_2400);
    // MOVE.W #$007F, ($E82600).L   ; Vicon R2 = enable Text + GVRAM + Sprite/BG
    emit_w(&mut code, 0x33FC);
    emit_w(&mut code, 0x007F);
    emit_l(&mut code, 0x00E8_2600);
    // GPAL[1] = bright green ($F801), GPAL[2] = bright red ($07C1), GPAL[3] = bright cyan ($F83F)
    for (idx, color) in [(1u32, 0xF801u16), (2, 0x07C1), (3, 0xF83F)] {
        emit_w(&mut code, 0x33FC);
        emit_w(&mut code, color);
        emit_l(&mut code, 0x00E8_2000 + idx * 2);
    }

    // Fill 4096 pixels of GVRAM ($C00000..) with palette index 1..3 stripes
    // LEA $C00000, A0 ; MOVE.W #4095, D7
    emit_w(&mut code, 0x41F9);
    emit_l(&mut code, 0x00C0_0000);
    emit_w(&mut code, 0x3E3C);
    emit_w(&mut code, 4095);
    let fill_loop = code.len();
    // MOVE.W #$0003, (A0)+ ; DBRA D7, fill_loop
    emit_w(&mut code, 0x30FC);
    emit_w(&mut code, 0x0003);
    let disp = (fill_loop as isize - (code.len() as isize + 2)) as i16;
    emit_w(&mut code, 0x51CF);
    emit_w(&mut code, disp as u16);

    // 2. Program YM2151 OPM ch0 (RL=both, alg=7, M1/C1 TL=0, AR=31, KC=$4A, Key-On) for audible audio.
    let opm_writes: &[(u8, u8)] = &[
        (0x20, 0xC7), // ch0 L+R, alg 7
        (0x28, 0x4A), // KC
        (0x40, 0x01), // M1 MUL=1
        (0x58, 0x01), // C2 MUL=1
        (0x60, 0x08), // M1 TL=8
        (0x78, 0x08), // C2 TL=8
        (0x80, 0x1F), // M1 AR=31
        (0x98, 0x1F), // C2 AR=31
        (0xE0, 0x0F), // M1 SL/RR
        (0xF8, 0x0F), // C2 SL/RR
        (0x08, 0x78), // Key-On ch0 all 4 ops
    ];
    for &(reg, val) in opm_writes {
        // MOVE.B #reg, ($E90001).L ; MOVE.B #val, ($E90003).L
        emit_w(&mut code, 0x13FC);
        emit_w(&mut code, u16::from(reg));
        emit_l(&mut code, 0x00E9_0001);
        emit_w(&mut code, 0x13FC);
        emit_w(&mut code, u16::from(val));
        emit_l(&mut code, 0x00E9_0003);
    }

    // 3. Write marker $5836384B ("X68K") at Main RAM $010000
    emit_w(&mut code, 0x23FC);
    emit_l(&mut code, 0x5836_384B);
    emit_l(&mut code, 0x0001_0000);

    // 4. Optional writable FDD0 sector write via IOCS _B_WRITE (D0=$45, D1=$9000 FDD0, D2=$03000002, D3=1024, A1=$010000)
    if write_fdd_sector {
        emit_w(&mut code, 0x7045); // MOVEQ #$45, D0 (_B_WRITE)
        emit_w(&mut code, 0x223C);
        emit_l(&mut code, 0x0000_9000); // D1 = FDD0 ($9000)
        emit_w(&mut code, 0x243C);
        emit_l(&mut code, 0x0300_0002); // D2 = N=3 (1024B), C=0, H=0, R=2 (sector 2)
        emit_w(&mut code, 0x263C);
        emit_l(&mut code, 1024); // D3 = 1024 bytes
        emit_w(&mut code, 0x43F9);
        emit_l(&mut code, 0x0001_0000); // A1 = $010000 ("X68K"...)
        emit_w(&mut code, 0x4E4F); // TRAP #15
    }

    // 5. Increment frame counter at $010004 in an infinite loop (`ADDQ.L #1, ($010004).L; BRA -8`)
    let idle = code.len();
    emit_w(&mut code, 0x52B9);
    emit_l(&mut code, 0x0001_0004);
    let back = (idle as isize - (code.len() as isize + 2)) as i8;
    emit_w(&mut code, 0x6000 | (u16::from(back as u8)));

    assert!(code.len() <= 1024);
    let mut disk = vec![0u8; XDF_IMAGE_SIZE];
    disk[..code.len()].copy_from_slice(&code);
    disk
}

/// Builds a self-contained bootable 2 MiB `.hdf` SASI/SCSI HDD image whose boot sector checks
/// offset `0x2000` (LBA 32) via HLE IOCS `_B_READ` (`D0=$46`, `D1=$8000`) into `$010200`, then
/// writes `"WCOV"` (`$57434F56`) at `$010100` -> LBA 32 (`0x2000`) via `_B_WRITE` (`D0=$47`) so a
/// second run with `--save <overlay.wcov>` observes `"WCOV"` on initial read while the base `.hdf`
/// file on disk remains untouched!
fn build_synthetic_cow_hdd() -> Vec<u8> {
    let mut code = Vec::new();
    // 1. Read 256 bytes from HDD0 ($8000) LBA 32 (offset 0x2000) into $010200
    emit_w(&mut code, 0x7046); // MOVEQ #$46, D0 (_B_READ)
    emit_w(&mut code, 0x223C);
    emit_l(&mut code, 0x0000_8000); // D1 = HDD0 ($8000)
    emit_w(&mut code, 0x243C);
    emit_l(&mut code, 32); // D2 = LBA 32 (32 * 256 = 0x2000)
    emit_w(&mut code, 0x263C);
    emit_l(&mut code, 256); // D3 = 256 bytes
    emit_w(&mut code, 0x43F9);
    emit_l(&mut code, 0x0001_0200); // A1 = $010200 (previous content read)
    emit_w(&mut code, 0x4E4F); // TRAP #15

    // 2. Write "WCOV" marker to $010100 and flush to HDD0 LBA 32 via IOCS _B_WRITE ($45)
    emit_w(&mut code, 0x23FC);
    emit_l(&mut code, 0x5743_4F56); // "WCOV"
    emit_l(&mut code, 0x0001_0100);
    emit_w(&mut code, 0x7045); // MOVEQ #$45, D0 (_B_WRITE)
    emit_w(&mut code, 0x223C);
    emit_l(&mut code, 0x0000_8000); // D1 = HDD0
    emit_w(&mut code, 0x243C);
    emit_l(&mut code, 32); // D2 = LBA 32
    emit_w(&mut code, 0x263C);
    emit_l(&mut code, 256); // D3 = 256 bytes
    emit_w(&mut code, 0x43F9);
    emit_l(&mut code, 0x0001_0100); // A1 = $010100
    emit_w(&mut code, 0x4E4F); // TRAP #15

    // 3. Copy the first longword read from LBA 32 ($010200) into GVRAM color word so PNG reflects it
    // MOVE.L ($010200).L, ($010000).L
    emit_w(&mut code, 0x23F9);
    emit_l(&mut code, 0x0001_0200);
    emit_l(&mut code, 0x0001_0000);
    // Idle loop
    emit_w(&mut code, 0x60FE); // BRA.S *

    let mut hdd = vec![0u8; 2 * 1024 * 1024];
    hdd[..code.len()].copy_from_slice(&code);
    hdd[0x2000..0x2004].copy_from_slice(b"BASE");
    hdd
}

/// Builds a minimal clean-room 128 KiB BYO IPL ROM (`$FE0000..$FFFFFF`) that writes `$42594F31`
/// ("BYO1") to Main RAM `$004000`, paints visible pixels to GVRAM, and loops cleanly.
fn build_synthetic_byo_ipl_rom() -> Vec<u8> {
    let mut rom = vec![0xFFu8; X68K_IPL_ROM_BYTES];
    // Reset vectors at $FF0000 (IPL ROM offset 0x10000): SSP=$0001_0000, PC=$00FF_0100
    rom[0x10000..0x10004].copy_from_slice(&0x0001_0000u32.to_be_bytes());
    rom[0x10004..0x10008].copy_from_slice(&0x00FF_0100u32.to_be_bytes());

    let mut code = Vec::new();
    // Clear ROM overlay via Area Set ($E86001 = 0)
    emit_w(&mut code, 0x13FC);
    emit_w(&mut code, 0x0000);
    emit_l(&mut code, 0x00E8_6001);
    // Write "BYO1" ($42594F31) to Main RAM $004000
    emit_w(&mut code, 0x23FC);
    emit_l(&mut code, 0x4259_4F31);
    emit_l(&mut code, 0x0000_4000);
    // Set Vicon R2=$007F and GPAL[1]=$F83F, paint GVRAM
    emit_w(&mut code, 0x33FC);
    emit_w(&mut code, 0x007F);
    emit_l(&mut code, 0x00E8_2600);
    emit_w(&mut code, 0x33FC);
    emit_w(&mut code, 0xF83F);
    emit_l(&mut code, 0x00E8_2002);
    emit_w(&mut code, 0x33FC);
    emit_w(&mut code, 0x0001);
    emit_l(&mut code, 0x00C0_0000);
    // Idle loop
    emit_w(&mut code, 0x60FE);

    rom[0x10100..0x10100 + code.len()].copy_from_slice(&code);
    rom
}

// ============================================================================
// 1. Run (.xdf/.dim Auto-Detect, PNG, WAV, M68k Trace, Compare & Layer Toggles)
// ============================================================================

#[test]
fn x68k_e2e_run_auto_detect_png_wav_trace_compare_and_layer_toggles() {
    let dir = temp_test_dir("run-compare");
    let xdf_bytes = build_synthetic_boot_xdf(false);
    let xdf_path = dir.join("smoke.xdf");
    fs::write(&xdf_path, &xdf_bytes).unwrap();

    // Also build an identical `.dim` floppy containing the same boot sector to verify `.dim` auto-detect.
    let dim_path = dir.join("smoke.dim");
    fs::write(&dim_path, wrap_xdf_as_dim(&xdf_bytes)).unwrap();

    let factory = DefaultMachineFactory;
    let png_a = dir.join("a.png");
    let png_b = dir.join("b.png");
    let png_nogvram = dir.join("nogvram.png");
    let wav_a = dir.join("a.wav");
    let wav_b = dir.join("b.wav");
    let trace_a = dir.join("trace_a.jsonl");
    let trace_b = dir.join("trace_b.jsonl");

    // Run 1: `.xdf` auto-detected without `--system`
    let rep_a = execute_run(
        &RunArgs {
            system: None,
            media: vec![xdf_path.display().to_string()],
            profile: Some(String::from("x68000-xvi")),
            x68k_ram_mb: Some(4),
            frames: Some(6),
            dump_frame: Some(png_a.clone()),
            dump_audio: Some(wav_a.clone()),
            ..Default::default()
        },
        &factory,
    )
    .unwrap();
    assert_eq!(rep_a.system, SystemId::X68k);
    assert_eq!(rep_a.frames_executed, 6);
    assert!(rep_a.final_frame_hash.is_some());
    assert!(rep_a.audio_frames_captured >= 6 * 750);

    // Run 2: `.dim` auto-detected without `--system` must produce bit-exact identical pixels & audio!
    let rep_b = execute_run(
        &RunArgs {
            system: None,
            media: vec![dim_path.display().to_string()],
            profile: Some(String::from("x68000-xvi")),
            x68k_ram_mb: Some(4),
            frames: Some(6),
            dump_frame: Some(png_b.clone()),
            dump_audio: Some(wav_b.clone()),
            ..Default::default()
        },
        &factory,
    )
    .unwrap();
    assert_eq!(rep_b.system, SystemId::X68k);
    assert_eq!(rep_a.final_frame_hash, rep_b.final_frame_hash);

    let img_a = read_rgba_png(&png_a).unwrap();
    let img_b = read_rgba_png(&png_b).unwrap();
    assert_eq!((img_a.width, img_a.height), (512, 512));
    assert_eq!(img_a.pixels, img_b.pixels);
    let non_black = img_a
        .pixels
        .chunks_exact(4)
        .filter(|px| px[0] > 8 || px[1] > 8 || px[2] > 8)
        .count();
    assert!(
        non_black > 2000,
        "X68k PNG must contain rendered GVRAM bars"
    );

    let fc = compare_frames(&img_a, &img_b, &FrameCompareConfig::default()).unwrap();
    assert!(fc.passed);
    assert_eq!(fc.diff_pixel_count, 0);

    let wav1 = read_wav(&wav_a).unwrap();
    let wav2 = read_wav(&wav_b).unwrap();
    assert_eq!(wav1.sample_rate_hz, 48_000);
    assert_eq!(wav1.channels, 2);
    let peak = wav1.samples.iter().fold(0.0f32, |acc, &s| acc.max(s.abs()));
    assert!(peak > 0.02, "YM2151 OPM stereo WAV dump must be audible");
    assert_eq!(wav1.samples, wav2.samples);

    let ac = compare_audio(&wav1, &wav2, &AudioCompareConfig::default()).unwrap();
    assert!(ac.passed);

    // CLI `compare` subcommand directly on PNG & WAV
    let cmp_frame = execute_compare(&CompareArgs {
        mode: CompareMode::Frame,
        actual: png_a.clone(),
        oracle: png_b.clone(),
        tolerance: None,
        diff_out: None,
        json: true,
    })
    .unwrap();
    assert!(cmp_frame.contains("\"passed\": true"));

    let cmp_audio = execute_compare(&CompareArgs {
        mode: CompareMode::Audio,
        actual: wav_a.clone(),
        oracle: wav_b.clone(),
        tolerance: None,
        diff_out: None,
        json: true,
    })
    .unwrap();
    assert!(cmp_audio.contains("\"passed\": true"));

    // Disabling GVRAM via `--no-x68k-gvram` alters the rendered PNG cleanly
    let _ = execute_run(
        &RunArgs {
            system: None,
            media: vec![xdf_path.display().to_string()],
            no_x68k_gvram: true,
            x68k_extended_sprites: true,
            frames: Some(6),
            dump_frame: Some(png_nogvram.clone()),
            ..Default::default()
        },
        &factory,
    )
    .unwrap();
    let img_nogvram = read_rgba_png(&png_nogvram).unwrap();
    assert_ne!(img_nogvram.pixels, img_a.pixels);

    // M68k JSONL CPU trace dump & deterministic trace comparison
    let tr_a = execute_run(
        &RunArgs {
            system: None,
            media: vec![xdf_path.display().to_string()],
            frames: Some(2),
            dump_trace: Some(trace_a.clone()),
            ..Default::default()
        },
        &factory,
    )
    .unwrap();
    let tr_b = execute_run(
        &RunArgs {
            system: None,
            media: vec![xdf_path.display().to_string()],
            frames: Some(2),
            dump_trace: Some(trace_b.clone()),
            ..Default::default()
        },
        &factory,
    )
    .unwrap();
    assert!(tr_a.trace_records_written > 100);
    assert_eq!(tr_a.trace_records_written, tr_b.trace_records_written);
    let txt_a = fs::read_to_string(&trace_a).unwrap();
    assert!(txt_a.contains("\"d0\":\"0x"));
    assert!(txt_a.contains("\"a7\":\"0x"));
    let parsed_a = parse_trace_text(&txt_a).unwrap();
    let parsed_b = parse_trace_text(&fs::read_to_string(&trace_b).unwrap()).unwrap();
    let tc = compare_traces(&parsed_a, &parsed_b, &TraceCompareConfig::default());
    assert!(tc.passed, "{}", tc.summary);

    let _ = fs::remove_dir_all(&dir);
}

// ============================================================================
// 2. Bench JSON, SaveState Split-Run, Rewind (Stride 4/5/6) & Movie WMOV v2
// ============================================================================

#[test]
fn x68k_e2e_bench_savestate_rewind_strides_and_wmov_v2_movie() {
    let dir = temp_test_dir("bench-det-movie");
    let bench_json = dir.join("bench.json");
    let xdf_path = dir.join("smoke.xdf");
    fs::write(&xdf_path, build_synthetic_boot_xdf(false)).unwrap();
    let factory = DefaultMachineFactory;

    // 1. Bench HLE standby (zero media) + bench with `.xdf`
    let standby = execute_bench(
        &BenchArgs {
            system: Some(String::from("x68k")),
            profile: Some(String::from("x68000-ace")),
            frames: 15,
            warmup: 3,
            json_out: Some(bench_json.clone()),
            ..Default::default()
        },
        &factory,
    )
    .unwrap();
    assert_eq!(standby.system, "x68k");
    assert_eq!(standby.media, "x68k-hle-standby");
    assert!(standby.fps > 0.0);
    assert_ne!(standby.final_frame_hash, "0000000000000000");

    let parsed: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(&bench_json).unwrap()).unwrap();
    assert_eq!(parsed.get("system").and_then(|v| v.as_str()), Some("x68k"));
    assert!(parsed
        .get("realtime_multiplier")
        .and_then(|v| v.as_f64())
        .is_some());

    // 2. SaveState split-run + adaptive Rewind round-trip across Ace (stride 4) & X68030 12 MiB (stride 6)
    for (profile, ram_mb, expected_stride) in [("x68000-ace", 2u8, 4u8), ("x68030", 12u8, 6u8)] {
        let mut launch = MachineLaunchConfig::new(SystemId::X68k, Some(xdf_path.clone()));
        launch.profile = Some(String::from(profile));
        launch.x68k_ram_mb = Some(ram_mb);
        launch.writable_file_backing = false;

        let inputs = vec![InputFrame::neutral(); 24];
        let outcomes = run_determinism_checks(&factory, &launch, &inputs, 24, 12, 8).unwrap();
        assert_eq!(outcomes.len(), 2);
        for o in &outcomes {
            assert!(
                o.passed,
                "{profile} ({ram_mb} MiB) failed {}: {}",
                o.name, o.detail
            );
        }
        assert!(
            outcomes[1]
                .detail
                .contains(&format!("stride={expected_stride}")),
            "expected adaptive stride={expected_stride} for {profile}/{ram_mb}MiB, got {}",
            outcomes[1].detail
        );
    }

    // 3. `tests/movies/x68k-smoke.wmov.jsonl` WMOV v2 JSONL <-> binary `.wmov` round-trip & replay
    let smoke_jsonl = repo_root().join("tests/movies/x68k-smoke.wmov.jsonl");
    let bin_path = dir.join("x68k-smoke.wmov");
    let rt_jsonl = dir.join("x68k-smoke-rt.wmov.jsonl");

    let imp = convert_movie(MovieAction::Import, &smoke_jsonl, &bin_path).unwrap();
    assert_eq!(imp.system, "x68k");
    assert_eq!(imp.total_frames, 120);

    let exp = convert_movie(MovieAction::Export, &bin_path, &rt_jsonl).unwrap();
    assert_eq!(exp.system, "x68k");
    assert_eq!(exp.total_frames, 120);

    let m_orig = load_movie_file(&smoke_jsonl).unwrap();
    let m_rt = load_movie_file(&rt_jsonl).unwrap();
    assert_eq!(m_orig.total_frames(), 120);
    for f in 0..120u64 {
        assert_eq!(m_orig.frame_at(f), m_rt.frame_at(f));
    }

    let rep1 = execute_run(
        &RunArgs {
            system: Some(String::from("x68k")),
            media: vec![xdf_path.display().to_string()],
            movie: Some(bin_path.clone()),
            frames: Some(30),
            ..Default::default()
        },
        &factory,
    )
    .unwrap();
    let rep2 = execute_run(
        &RunArgs {
            system: Some(String::from("x68k")),
            media: vec![xdf_path.display().to_string()],
            movie: Some(bin_path),
            frames: Some(30),
            ..Default::default()
        },
        &factory,
    )
    .unwrap();
    assert_eq!(rep1.final_frame_hash, rep2.final_frame_hash);

    let _ = fs::remove_dir_all(&dir);
}

// ============================================================================
// 3. Dual FDD (.xdf/.dim), Writable FDD Persistence, CoW HDD `WCOV` & Cheats
// ============================================================================

#[test]
fn x68k_e2e_dual_fdd_writable_persistence_cow_hdd_wcov_and_cheats() {
    let dir = temp_test_dir("storage-cheats");
    let factory = DefaultMachineFactory;

    // 1. Dual FDD (`--media` FDD0 + `--disk2` FDD1) & writable `.xdf` dirty flush to disk
    let fdd0_path = dir.join("fdd0.xdf");
    let fdd1_path = dir.join("fdd1.dim");
    let orig_fdd0 = build_synthetic_boot_xdf(true);
    fs::write(&fdd0_path, &orig_fdd0).unwrap();
    fs::write(&fdd1_path, wrap_xdf_as_dim(&vec![0u8; XDF_IMAGE_SIZE])).unwrap();

    let _ = execute_run(
        &RunArgs {
            system: None,
            media: vec![fdd0_path.display().to_string()],
            floppy_b: Some(fdd1_path.clone()),
            frames: Some(4),
            ..Default::default()
        },
        &factory,
    )
    .unwrap();
    let after_fdd0 = fs::read(&fdd0_path).unwrap();
    assert_eq!(after_fdd0.len(), XDF_IMAGE_SIZE);
    // Sector 2 (byte offset 1024) must have been written with "X68K" and flushed back to disk!
    assert_eq!(&after_fdd0[1024..1028], b"X68K");

    // 2. CoW `.hdf` HDD `WCOV` overlay persistence across two independent CLI runs via `--hdd` + `--save`
    let hdd_path = dir.join("drive0.hdf");
    let wcov_path = dir.join("drive0.wcov");
    let base_hdd = build_synthetic_cow_hdd();
    fs::write(&hdd_path, &base_hdd).unwrap();

    // Run A: writes "WCOV" to LBA 32 (offset 0x2000) -> flushes sparse `drive0.wcov`, leaves base untouched!
    let _ = execute_run(
        &RunArgs {
            system: None,
            hdd: Some(hdd_path.clone()),
            save: Some(wcov_path.clone()),
            frames: Some(4),
            ..Default::default()
        },
        &factory,
    )
    .unwrap();

    // Verify immutable base `.hdf` is 100% untouched byte-for-byte!
    assert_eq!(fs::read(&hdd_path).unwrap(), base_hdd);
    let wcov_bytes = fs::read(&wcov_path).unwrap();
    assert!(wcov_bytes.len() > WCOV_HEADER_LEN);
    assert_eq!(&wcov_bytes[..4], &WCOV_MAGIC);

    // Run B: mount the SAME base `.hdf` + persisted `--save drive0.wcov` -> initial read MUST see "WCOV"!
    let mut cfg_b = MachineLaunchConfig::new(SystemId::X68k, None);
    cfg_b.extra_media_slots.push((2, hdd_path.clone()));
    cfg_b.x68k_save_path = Some(wcov_path.clone());
    let mut m_b = factory.create(&cfg_b).unwrap();
    mount_launch_assets(&mut *m_b, &cfg_b).unwrap();
    let _ = run_machine(
        &mut *m_b,
        &RunArgs {
            system: Some(String::from("x68k")),
            frames: Some(4),
            ..Default::default()
        },
        &CheatEngine::new(),
    )
    .unwrap();
    flush_x68k_persistent_save(&mut *m_b, &cfg_b).unwrap();
    let x68k_b = m_b.as_any().downcast_ref::<X68kMachine>().unwrap();
    assert_eq!(
        &x68k_b.bus().main_ram[0x10000..0x10004],
        b"WCOV",
        "second run must read persisted WCOV CoW overlay block"
    );

    // 3. Raw 24-bit Main RAM + 32-bit X68030 High RAM + CoW IPL ROM cheats
    let mut cfg_c = MachineLaunchConfig::new(SystemId::X68k, Some(fdd0_path.clone()));
    cfg_c.profile = Some(String::from("x68030"));
    cfg_c.writable_file_backing = false;
    let mut m_c = factory.create(&cfg_c).unwrap();
    mount_launch_assets(&mut *m_c, &cfg_c).unwrap();
    let cheats = parse_cheat_specs(
        SystemId::X68k,
        &[String::from(
            "010010:8:7A,010012:16:BEEF,1:02000010:32:CAFEBABE",
        )],
    )
    .unwrap();
    let _ = run_machine(
        &mut *m_c,
        &RunArgs {
            system: Some(String::from("x68k")),
            frames: Some(2),
            ..Default::default()
        },
        &cheats,
    )
    .unwrap();
    let x68k_c = m_c.as_any().downcast_ref::<X68kMachine>().unwrap();
    assert_eq!(x68k_c.bus().main_ram[0x10010], 0x7A);
    assert_eq!(&x68k_c.bus().main_ram[0x10012..0x10014], &[0xBE, 0xEF]);
    assert_eq!(
        &x68k_c.bus().high_ram[0x0010..0x0014],
        &[0xCA, 0xFE, 0xBA, 0xBE]
    );

    let _ = fs::remove_dir_all(&dir);
}

// ============================================================================
// 4. BYO IPL Firmware, X68030 ISA/PMMU/FPU & Full `tests/suites/x68k.toml`
// ============================================================================

#[test]
fn x68k_e2e_byo_ipl_x68030_and_manifest_suite() {
    let dir = temp_test_dir("byo-x68030-suite");
    let factory = DefaultMachineFactory;

    // 1. Self-contained synthetic 128 KiB BYO `x68k-ipl` via `--firmware`
    let ipl_path = dir.join("custom_ipl.rom");
    fs::write(&ipl_path, build_synthetic_byo_ipl_rom()).unwrap();
    let mut cfg = MachineLaunchConfig::new(SystemId::X68k, None);
    cfg.bios_slots.push((String::from("x68k-ipl"), ipl_path));
    let mut m = factory.create(&cfg).unwrap();
    mount_launch_assets(&mut *m, &cfg).unwrap();
    let _ = run_machine(
        &mut *m,
        &RunArgs {
            system: Some(String::from("x68k")),
            frames: Some(3),
            ..Default::default()
        },
        &CheatEngine::new(),
    )
    .unwrap();
    let x68k = m.as_any().downcast_ref::<X68kMachine>().unwrap();
    assert!(x68k.bus().using_byo_ipl);
    assert_eq!(&x68k.bus().main_ram[0x4000..0x4004], b"BYO1");

    // 2. Parse `tests/suites/x68k.toml` (always verified) and execute when assets are present
    let manifest_path = repo_root().join("tests/suites/x68k.toml");
    let manifest = parse_suite_manifest(&manifest_path).unwrap();
    assert_eq!(manifest.system, "x68k");
    assert!(manifest.cases.len() >= 11);

    if let Some(suites_dir) = find_x68k_test_suites_dir() {
        let x68030_xdf = suites_dir.join("open/x68030-isa-pmmu-fpu.xdf");
        if x68030_xdf.is_file() {
            let mut cfg030 = MachineLaunchConfig::new(SystemId::X68k, Some(x68030_xdf));
            cfg030.profile = Some(String::from("x68030"));
            cfg030.writable_file_backing = false;
            let mut m030 = factory.create(&cfg030).unwrap();
            mount_launch_assets(&mut *m030, &cfg030).unwrap();
            let _ = run_machine(
                &mut *m030,
                &RunArgs {
                    system: Some(String::from("x68k")),
                    frames: Some(15),
                    ..Default::default()
                },
                &CheatEngine::new(),
            )
            .unwrap();
            let x030 = m030.as_any().downcast_ref::<X68kMachine>().unwrap();
            let sig = u32::from_be_bytes([
                x030.bus().main_ram[0x10000],
                x030.bus().main_ram[0x10001],
                x030.bus().main_ram[0x10002],
                x030.bus().main_ram[0x10003],
            ]);
            let mask = u32::from_be_bytes([
                x030.bus().main_ram[0x10004],
                x030.bus().main_ram[0x10005],
                x030.bus().main_ram[0x10006],
                x030.bus().main_ram[0x10007],
            ]);
            assert_eq!(sig, 0x6803_0001);
            assert_eq!(mask, 0x0000_01FF);
        }

        // Verify BYO `buffis/x68k-testipl` boot via CLI when present on disk
        let testipl_path = suites_dir.join("testipl/testipl.dat");
        if testipl_path.is_file() {
            let png_ipl = dir.join("testipl.png");
            let rep = execute_run(
                &RunArgs {
                    system: Some(String::from("x68k")),
                    profile: Some(String::from("x68000-xvi")),
                    x68k_ram_mb: Some(2),
                    firmware: vec![format!("x68k-ipl={}", testipl_path.display())],
                    frames: Some(120),
                    dump_frame: Some(png_ipl.clone()),
                    ..Default::default()
                },
                &factory,
            )
            .unwrap();
            assert_eq!(rep.system, SystemId::X68k);
            let img = read_rgba_png(&png_ipl).unwrap();
            assert_eq!((img.width, img.height), (768, 512));
        }

        // Run a targeted `test-suite` slice against `tests/suites/x68k.toml` when open assets live in repo
        let local_open = repo_root().join("local/test-suites/x68k/open");
        if local_open.is_dir() {
            let report = execute_test_suite(
                &TestSuiteArgs {
                    manifest: manifest_path,
                    filter: Some(String::from("x68030-isa-pmmu-fpu")),
                    skip_determinism: true,
                    json_out: None,
                },
                &factory,
            )
            .unwrap();
            assert!(
                report.all_required_passed(),
                "x68030 test-suite case failed: {:?}",
                report.outcomes
            );
        }
    }

    let _ = fs::remove_dir_all(&dir);
}

// ============================================================================
// 5. M68k Big-Endian GDB RSP Wire Session & Interactive Debugger REPL
// ============================================================================

#[test]
fn x68k_e2e_gdb_rsp_m68k_big_endian_and_repl() {
    let mut machine = X68kMachine::for_profile(X68kProfile::X68030);
    machine
        .mount_media(
            0,
            Box::new(MemoryBlockStorage::new_writable(build_synthetic_boot_xdf(
                false,
            ))),
        )
        .unwrap();

    // Send RSP sequence: ?, target.xml, g (18*32-bit BE = 144 hex), P0=12345678, p0, M10020,4:deadbeef, m10020,4, s, Z0/z0, D
    let cmds = [
        "?",
        "qXfer:features:read:target.xml:0,1000",
        "g",
        "P0=12345678",
        "p0",
        "M10020,4:deadbeef",
        "m10020,4",
        "s",
        "Z0,2000,2",
        "z0,2000,2",
        "D",
    ];
    let mut wire_in = Vec::new();
    for c in cmds {
        wire_in.extend_from_slice(&frame_rsp_packet(c.as_bytes()));
    }
    let mut reader = Cursor::new(wire_in);
    let mut wire_out = Vec::new();
    serve_gdb_io(&mut machine, &mut reader, &mut wire_out).unwrap();

    // Split framed replies (`$...#xx`)
    let mut replies = Vec::new();
    let mut pos = 0usize;
    while pos < wire_out.len() {
        if wire_out[pos] == b'$' {
            let hash = wire_out[pos + 1..].iter().position(|&b| b == b'#').unwrap() + pos + 1;
            let pkt = parse_rsp_packet(&wire_out[pos..hash + 3]).unwrap();
            replies.push(String::from_utf8(pkt).unwrap());
            pos = hash + 3;
        } else {
            pos += 1;
        }
    }
    assert_eq!(replies.len(), cmds.len());
    assert_eq!(replies[0], "S05");
    assert!(replies[1].contains("<architecture>m68k</architecture>"));
    assert!(replies[1].contains("org.gnu.gdb.m68k.core"));
    assert_eq!(replies[2].len(), 18 * 8); // 18 x 32-bit big-endian M68k regs
    assert_eq!(replies[3], "OK");
    assert_eq!(replies[4], "12345678"); // big-endian D0 round-trip
    assert_eq!(replies[5], "OK");
    assert_eq!(replies[6], "deadbeef");
    assert_eq!(replies[7], "S05");
    assert_eq!(replies[8], "OK");
    assert_eq!(replies[9], "OK");
    assert_eq!(replies[10], "OK");

    // Interactive CLI debugger REPL smoke
    let script = b"regs\ndisasm 2000 3\nmem 10020 16\nbreak 2000\nbp\nstep 2\nvideo\nquit\n";
    let mut out = Vec::new();
    run_interactive_repl(&mut machine, Cursor::new(&script[..]), &mut out).unwrap();
    let transcript = String::from_utf8(out).unwrap();
    assert!(transcript.contains("D0=0x12345678"));
    assert!(transcript.contains("DE AD BE EF"));
    assert!(transcript.contains("Breakpoint #"));
    assert!(transcript.contains("Video frame="));
}

// ============================================================================
// 6. Full Terminal TUI (4 Panels, PMMU/FPU Bank, Layer Toggles, FDD Swap, GFX)
// ============================================================================

#[test]
fn x68k_e2e_tui_4_panels_hotkeys_fdd_swap_and_graphics() {
    let dir = temp_test_dir("tui");
    let xdf0 = dir.join("disk0.xdf");
    let xdf1 = dir.join("disk1.xdf");
    let xdf_bytes = build_synthetic_boot_xdf(false);
    fs::write(&xdf0, &xdf_bytes).unwrap();
    fs::write(&xdf1, &xdf_bytes).unwrap();

    let mut x68k = X68kMachine::with_config(X68kConfig::for_profile(X68kProfile::X68030));
    x68k.mount_media(0, Box::new(MemoryBlockStorage::new_writable(xdf_bytes)))
        .unwrap();
    let mut app = TuiApp::new(
        Box::new(x68k),
        String::from("disk0.xdf"),
        GraphicsProtocol::HalfBlock,
        false,
        CheatEngine::new(),
    )
    .unwrap();
    app.step_frame().unwrap();

    let render = |a: &TuiApp| -> String {
        let mut terminal = Terminal::new(TestBackend::new(150, 44)).unwrap();
        terminal
            .draw(|f| {
                let _ = draw_tui(f, a);
            })
            .unwrap();
        let buf = terminal.backend().buffer();
        let mut s = String::new();
        for y in 0..44 {
            for x in 0..150 {
                s.push_str(buf.cell((x, y)).unwrap().symbol());
            }
            s.push('\n');
        }
        s
    };

    let s0 = render(&app);
    assert!(s0.contains("X68030"));
    assert!(s0.contains("MC68030+FPU"));
    assert!(s0.contains("68k SR:"));
    assert!(s0.contains("PMMU: TC:"));
    assert!(s0.contains("FPU: FPCR:"));
    assert!(s0.contains("X68k CRTC / Vicon / Cynthia / OPM / CoW"));
    assert!(s0.contains("Mask: 5:TXT[ON] 6:GVR[ON] 7:BG[ON] 8:SPR[ON] 9:128S[OFF]"));
    assert!(s0.contains("AUD : OPM:"));
    assert!(s0.contains("STO : FDD0:"));
    assert!(s0.contains("[Space]X68k-Space"));

    // Cycle X68030 Panel 2 register bank: M68k -> PMMU -> FPU -> M68k (`F3`)
    app.handle_key(KeyEvent::new(KeyCode::F(3), KeyModifiers::NONE))
        .unwrap();
    assert_eq!(app.x68k_reg_bank_label(), "PMMU");
    let s_pmmu = render(&app);
    assert!(s_pmmu.contains("CRP_HI:") && s_pmmu.contains("MMUSR:"));

    app.handle_key(KeyEvent::new(KeyCode::F(3), KeyModifiers::NONE))
        .unwrap();
    assert_eq!(app.x68k_reg_bank_label(), "FPU");
    let s_fpu = render(&app);
    assert!(s_fpu.contains("FPCR:") && s_fpu.contains("FP0_SE:"));

    app.handle_key(KeyEvent::new(KeyCode::F(3), KeyModifiers::NONE))
        .unwrap();
    assert_eq!(app.x68k_reg_bank_label(), "M68k");

    // Live layer toggles (5=Text, 6=GVRAM, 7=BG, 8=Sprites, 9=Extended 128 Sprites)
    app.handle_key(KeyEvent::new(KeyCode::Char('6'), KeyModifiers::NONE))
        .unwrap();
    assert!(!app.x68k_gvram_enabled);
    app.handle_key(KeyEvent::new(KeyCode::Char('9'), KeyModifiers::NONE))
        .unwrap();
    assert!(app.x68k_extended_sprites);

    // Keyboard capture (`F6`) + JIS layout toggle (`F11`) + key injection
    app.handle_key(KeyEvent::new(KeyCode::F(6), KeyModifiers::NONE))
        .unwrap();
    assert!(app.keyboard_capture);
    app.handle_key(KeyEvent::new(KeyCode::F(11), KeyModifiers::NONE))
        .unwrap();
    assert_eq!(app.keyboard_layout, KeyboardLayout::Jis);
    app.handle_key(KeyEvent::new(KeyCode::Char('a'), KeyModifiers::NONE))
        .unwrap();
    app.step_frame().unwrap();
    assert_ne!(app.current_input.keyboard_matrix, [0u8; 16]);
    app.handle_key(KeyEvent::new(KeyCode::F(6), KeyModifiers::NONE))
        .unwrap();
    assert!(!app.keyboard_capture);

    // Hot-swap FDD1 without reset (`swap_or_eject_floppy` slot 1)
    let frame_before = app.total_frames;
    app.swap_or_eject_floppy(1, &xdf1.display().to_string());
    assert!(app.status_message.contains("Swapped FDD1"));
    assert_eq!(app.total_frames, frame_before);

    // Verify Kitty & Sixel graphics encoders produce valid escape sequences on live 512x512 X68k frame
    let img = app.composite_viewport_rgba().unwrap().unwrap();
    let kitty = encode_kitty_rgba(&img.pixels, img.width, img.height, 40, 20, true);
    assert!(kitty.starts_with("\x1b_G"));
    let sixel = encode_sixel_rgba(&img.pixels, img.width, img.height);
    assert!(sixel.starts_with("\x1bP") && sixel.contains('q'));

    let _ = fs::remove_dir_all(&dir);
    let _ = Path::new(".");
}
