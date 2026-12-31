// SPDX-License-Identifier: MIT
//! End-to-end integration tests wiring `wasmulator-cli` against the real `wasmulator-saturn` core:
//! - `.cue` multi-track Mode1/2352 + Red Book Audio, `.iso`, and big-endian SH-2 `.elf`
//!   auto-detection without `--system`, plus built-in clean-room HLE BIOS + synthetic smoke boot
//! - Headless `run` (320×224 PNG, 48 kHz stereo WAV, SH-2 JSONL CPU trace, `WGP1`
//!   `ShaderPipelineId::SaturnVdp1` GPU stream dump, `--saturn-scale`, `--saturn-mesh-smooth` /
//!   `--no-saturn-mesh-smooth`, `--saturn-deinterlace-bob` / `--no-saturn-deinterlace-bob`,
//!   `--saturn-cart`, `--saturn-3d-pad` / `--no-saturn-3d-pad`, `--firmware saturn-bios=...`,
//!   `--native-jit` parity, and Slot 1 32 KiB `.bup` Internal Backup RAM persistence)
//! - `test-suite` (`tests/suites/saturn.toml`: all 4 required clean-room cases + `[determinism]`
//!   SaveState split-run & Dirty-Page Rewind round-trip via `tests/movies/saturn-smoke.wmov.jsonl`
//!   = 6/6 required PASS offline)
//! - `bench` (synthetic smoke & Cranelift native-jit parity + JSON output)
//! - `movie` (`tests/movies/saturn-smoke.wmov.jsonl` `WMOV` v2 & legacy v1 conversion/replay)
//! - `compare` (`trace`, `frame` exact + 3D perceptual PSNR + heatmap PNG, `audio`, `gpu`)
//! - `cheats` (Saturn Action Replay `16`/`36`/`D0` conditional + Big-Endian Raw RAM + `@file`)
//! - `debug --gdb` Quad-CPU RSP wire session (Thread 1 Master SH-2 `<architecture>sh2</architecture>`,
//!   Thread 2 Slave SH-2 `<architecture>sh2</architecture>`, Thread 3 SCU DSP
//!   `<architecture>scu-dsp</architecture>`, Thread 4 68EC000 SCSP `<architecture>m68k</architecture>`,
//!   WRAM-H cached/cache-through + SCSP RAM memory R/W, breakpoints, step, detach) + REPL
//! - `tui` 4-panel rendering (Kitty/Sixel/Half-Block), Quad-CPU `F3` cycling, VDP1/VDP2/SCSP/
//!   CD-Block/SCU inspector panel, `F6`/`F11`/`F12`/`M` live toggles, 3D Control Pad analog stick,
//!   SaveState & Rewind.

#![cfg(feature = "sys-saturn")]

use std::fs;
use std::io::Cursor;
use std::path::PathBuf;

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
use wasmulator_cli::run::{execute_run, load_movie_file, run_machine};
use wasmulator_cli::test_suite::execute_test_suite;
use wasmulator_cli::tui::graphics::{encode_kitty_rgba, encode_sixel_rgba, GraphicsProtocol};
use wasmulator_cli::tui::state::TuiApp;
use wasmulator_cli::tui::ui::draw_tui;
use wasmulator_core_api::{
    button_bits, GpuCommandIter, GpuCommandOpcode, InputFrame, ShaderPipelineId, SystemId,
    INPUT_FRAME_V1_BYTES,
};
use wasmulator_runtime::{
    CheatEngine, WmovMovie, WMOV_FORMAT_VERSION_V1, WMOV_HEADER_LEN, WMOV_MAGIC,
};
use wasmulator_saturn::{
    build_clean_room_hle_bios_rom, build_sh2_elf, build_synthetic_saturn_cue_and_tracks,
    build_synthetic_saturn_iso, build_synthetic_smoke_bin, SaturnMachine, SaturnPadMode,
    SATURN_BIOS_BYTES, SATURN_BOOT_ENTRY_PC, SATURN_BUP_INT_BYTES, SATURN_DISPLAY_HEIGHT,
    SATURN_DISPLAY_WIDTH,
};

fn temp_test_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "wasmulator-saturn-e2e-{tag}-{}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn repo_root() -> PathBuf {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    manifest_dir
        .parent()
        .and_then(|p| p.parent())
        .expect("apps/cli sits two levels below repo root")
        .to_path_buf()
}

fn render_tui_screen(app: &TuiApp) -> String {
    let mut terminal = Terminal::new(TestBackend::new(160, 44)).unwrap();
    terminal
        .draw(|f| {
            let _ = draw_tui(f, app);
        })
        .unwrap();
    let buf = terminal.backend().buffer();
    let mut out = String::new();
    for y in 0..44 {
        for x in 0..160 {
            out.push_str(buf.cell((x, y)).unwrap().symbol());
        }
        out.push('\n');
    }
    out
}

#[test]
fn saturn_autodetects_cue_iso_elf_and_smoke_dumps_png_wav_trace_gpu_bup_and_flags() {
    let dir = temp_test_dir("run-media");
    let factory = DefaultMachineFactory;
    let smoke_bin = build_synthetic_smoke_bin();

    // 1. Build a 2-track synthetic `.cue` (Mode1/2352 data + Red Book Audio track).
    let (cue_text, track1, track2) =
        build_synthetic_saturn_cue_and_tracks("CLEAN-ROOM SATURN", "JTUE", &smoke_bin, 8);
    let cue_path = dir.join("smoke.cue");
    fs::write(dir.join("track01.bin"), &track1).unwrap();
    fs::write(dir.join("track02.bin"), &track2).unwrap();
    fs::write(&cue_path, &cue_text).unwrap();

    // 2. Build a synthetic `.iso` (2048 B/sector) and Big-Endian SH-2 `.elf`.
    let iso_bytes = build_synthetic_saturn_iso("CLEAN-ROOM SATURN", "JTUE", &smoke_bin);
    let iso_path = dir.join("smoke.iso");
    fs::write(&iso_path, &iso_bytes).unwrap();

    let elf_bytes = build_sh2_elf(SATURN_BOOT_ENTRY_PC, SATURN_BOOT_ENTRY_PC, &smoke_bin);
    let elf_path = dir.join("smoke.elf");
    fs::write(&elf_path, &elf_bytes).unwrap();

    // 3. Synthetic clean-room 512 KiB BIOS file to exercise `--firmware saturn-bios=...`.
    let bios_bytes = build_clean_room_hle_bios_rom();
    assert_eq!(bios_bytes.len(), SATURN_BIOS_BYTES);
    let bios_path = dir.join("saturn-hle.bin");
    fs::write(&bios_path, &bios_bytes).unwrap();

    let png_path = dir.join("saturn-frame.png");
    let wav_path = dir.join("saturn-audio.wav");
    let trace_path = dir.join("saturn-trace.jsonl");
    let gpu_path = dir.join("saturn-gpu.wgp1");
    let bup_path = dir.join("internal.bup");

    // Run `.cue` without `--system`, dumping PNG, 48 kHz WAV, SH-2 trace, WGP1 stream, and `.bup`.
    let rep_cue = execute_run(
        &RunArgs {
            system: None,
            media: vec![cue_path.to_string_lossy().into_owned()],
            save: Some(bup_path.clone()),
            firmware: vec![format!("saturn-bios={}", bios_path.display())],
            frames: Some(10),
            dump_frame: Some(png_path.clone()),
            dump_audio: Some(wav_path.clone()),
            dump_trace: Some(trace_path.clone()),
            dump_gpu: Some(gpu_path.clone()),
            saturn_scale: Some(2),
            saturn_mesh_smooth: Some(true),
            saturn_deinterlace_bob: Some(true),
            saturn_cart: Some(String::from("ram-4m")),
            saturn_3d_pad: Some(true),
            ..Default::default()
        },
        &factory,
    )
    .unwrap();
    assert_eq!(rep_cue.system, SystemId::Saturn);
    assert_eq!(rep_cue.frames_executed, 10);
    assert!(rep_cue.total_cycles > 0);
    assert!(rep_cue.trace_records_written > 0);
    assert!(rep_cue.gpu_command_bytes > 0);
    assert_ne!(rep_cue.final_frame_hash.expect("Saturn frame hash"), 0);

    let img = read_rgba_png(&png_path).unwrap();
    assert_eq!(
        (img.width, img.height),
        (
            u32::from(SATURN_DISPLAY_WIDTH),
            u32::from(SATURN_DISPLAY_HEIGHT)
        )
    );
    let wav = read_wav(&wav_path).unwrap();
    assert_eq!(wav.sample_rate_hz, 48_000);
    assert_eq!(wav.channels, 2);
    assert!(!wav.samples.is_empty());

    let trace_text = fs::read_to_string(&trace_path).unwrap();
    let parsed_trace = parse_trace_text(&trace_text).unwrap();
    assert!(!parsed_trace.is_empty());
    let first_line = trace_text.lines().next().unwrap();
    assert!(first_line.contains("\"r0\":"));
    assert!(first_line.contains("\"r15\":"));

    let gpu_bytes = fs::read(&gpu_path).unwrap();
    let cmds: Vec<_> = GpuCommandIter::new(&gpu_bytes).collect();
    let saturn_pipe_le = (ShaderPipelineId::SaturnVdp1 as u16).to_le_bytes();
    assert!(
        cmds.iter().any(|c| {
            c.opcode == GpuCommandOpcode::BindPipeline
                && c.payload.len() >= 2
                && c.payload[0..2] == saturn_pipe_le
        }),
        "Saturn WGP1 stream must bind ShaderPipelineId::SaturnVdp1 (6)"
    );

    // 4. Verify 32 KiB Internal Backup RAM persistence (`--save` -> Slot 1) across independent runs.
    let mut bup_cfg = MachineLaunchConfig::new(SystemId::Saturn, None);
    bup_cfg.extra_media_slots.push((1, bup_path.clone()));
    let mut m_bup1 = factory.create(&bup_cfg).unwrap();
    mount_launch_assets(&mut *m_bup1, &bup_cfg).unwrap();
    {
        let sat = m_bup1.as_any_mut().downcast_mut::<SaturnMachine>().unwrap();
        sat.bus_mut()
            .backup_cart
            .bup_write_file(0, b"E2ESAVE", b"SATURN", 1, 12345, b"PERSISTED-BUP")
            .unwrap();
    }
    m_bup1.flush_persistent_storage().unwrap();
    assert!(bup_path.is_file(), "Saturn .bup save must persist to disk");
    let bup_bytes = fs::read(&bup_path).unwrap();
    assert_eq!(bup_bytes.len(), SATURN_BUP_INT_BYTES);

    let mut m_bup2 = factory.create(&bup_cfg).unwrap();
    mount_launch_assets(&mut *m_bup2, &bup_cfg).unwrap();
    let sat2 = m_bup2.as_any().downcast_ref::<SaturnMachine>().unwrap();
    assert_eq!(
        sat2.bus()
            .backup_cart
            .bup_read_file(0, b"E2ESAVE")
            .as_deref(),
        Some(b"PERSISTED-BUP".as_slice())
    );

    // 5. Auto-detect `.iso` and Big-Endian SH-2 `.elf` without `--system`.
    let rep_iso = execute_run(
        &RunArgs {
            system: None,
            media: vec![iso_path.to_string_lossy().into_owned()],
            frames: Some(8),
            ..Default::default()
        },
        &factory,
    )
    .unwrap();
    assert_eq!(rep_iso.system, SystemId::Saturn);
    assert!(rep_iso.final_frame_hash.is_some());

    let rep_elf = execute_run(
        &RunArgs {
            system: None,
            media: vec![elf_path.to_string_lossy().into_owned()],
            frames: Some(8),
            ..Default::default()
        },
        &factory,
    )
    .unwrap();
    let rep_smoke = execute_run(
        &RunArgs {
            system: Some(String::from("saturn")),
            frames: Some(8),
            ..Default::default()
        },
        &factory,
    )
    .unwrap();
    assert_eq!(rep_elf.system, SystemId::Saturn);
    assert_eq!(rep_elf.final_frame_hash, rep_smoke.final_frame_hash);

    // 6. Exercise PAL region + `--no-saturn-*` overrides + Cranelift `--native-jit` parity.
    let rep_pal = execute_run(
        &RunArgs {
            system: Some(String::from("saturn")),
            region: Some(String::from("pal")),
            frames: Some(8),
            no_saturn_mesh_smooth: true,
            no_saturn_deinterlace_bob: true,
            no_saturn_3d_pad: true,
            saturn_cart: Some(String::from("ram-1m")),
            ..Default::default()
        },
        &factory,
    )
    .unwrap();
    assert_eq!(rep_pal.system, SystemId::Saturn);
    assert!(rep_pal.final_frame_hash.is_some());

    #[cfg(feature = "native-jit")]
    {
        let rep_jit = execute_run(
            &RunArgs {
                system: Some(String::from("saturn")),
                frames: Some(8),
                native_jit: true,
                ..Default::default()
            },
            &factory,
        )
        .unwrap();
        assert_eq!(rep_jit.final_frame_hash, rep_smoke.final_frame_hash);
    }

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn saturn_test_suite_manifest_passes_all_6_required_and_determinism_offline() {
    let dir = temp_test_dir("test-suite");
    let manifest_path = repo_root().join("tests/suites/saturn.toml");
    let json_out = dir.join("saturn-suite-report.json");
    let factory = DefaultMachineFactory;

    let report = execute_test_suite(
        &TestSuiteArgs {
            manifest: manifest_path,
            filter: None,
            skip_determinism: false,
            json_out: Some(json_out.clone()),
        },
        &factory,
    )
    .unwrap();

    assert_eq!(report.system, "saturn");
    assert!(
        report.all_required_passed(),
        "expected all 6 required Saturn suite cases + determinism to pass: {:#?}",
        report.outcomes
    );
    assert_eq!(report.passed_required, 6);
    assert_eq!(report.failed_required, 0);

    for expected in [
        "determinism-savestate-split-run",
        "determinism-rewind-round-trip",
        "saturn-boot-hle-ntsc-60hz-120f",
        "saturn-timing-pal-50hz-120f",
        "saturn-vdp1-vdp2-quads-rbg0-180f",
        "saturn-scsp-cdblock-bup-ramcart-120f",
    ] {
        let outcome = report
            .outcomes
            .iter()
            .find(|o| o.name == expected)
            .unwrap_or_else(|| panic!("missing outcome '{expected}'"));
        assert!(
            outcome.passed,
            "case '{expected}' failed: {}",
            outcome.detail
        );
    }
    assert!(json_out.is_file());

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn saturn_bench_runs_synthetic_smoke_and_native_jit_with_json_output() {
    let dir = temp_test_dir("bench");
    let factory = DefaultMachineFactory;
    let json_path = dir.join("saturn-bench.json");

    let rep = execute_bench(
        &BenchArgs {
            system: Some(String::from("saturn")),
            frames: 15,
            warmup: 3,
            json_out: Some(json_path.clone()),
            ..Default::default()
        },
        &factory,
    )
    .unwrap();
    assert_eq!(rep.system, "saturn");
    assert_eq!(rep.media, "saturn-synthetic-smoke.bin");
    assert_eq!(rep.frames, 15);
    assert!(rep.fps > 0.0);
    assert!(rep.realtime_multiplier > 0.0);
    assert_ne!(rep.final_frame_hash, "0000000000000000");
    assert!(json_path.is_file());

    #[cfg(feature = "native-jit")]
    {
        let rep_ir = execute_bench(
            &BenchArgs {
                system: Some(String::from("saturn")),
                frames: 15,
                warmup: 3,
                saturn_wasm_jit: true,
                ..Default::default()
            },
            &factory,
        )
        .unwrap();
        assert_eq!(rep_ir.system, "saturn");
        assert_eq!(rep_ir.final_frame_hash, rep.final_frame_hash);
    }

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn saturn_movie_conversion_v1_v2_and_replay_determinism() {
    let dir = temp_test_dir("movie");
    let factory = DefaultMachineFactory;

    let smoke_jsonl = repo_root().join("tests/movies/saturn-smoke.wmov.jsonl");
    let bin_path = dir.join("saturn-smoke.wmov");
    let roundtrip_jsonl = dir.join("saturn-smoke-rt.wmov.jsonl");

    convert_movie(MovieAction::Import, &smoke_jsonl, &bin_path).unwrap();
    convert_movie(MovieAction::Export, &bin_path, &roundtrip_jsonl).unwrap();

    let mov_orig = load_movie_file(&smoke_jsonl).unwrap();
    let mov_bin = load_movie_file(&bin_path).unwrap();
    let mov_rt = load_movie_file(&roundtrip_jsonl).unwrap();
    assert_eq!(mov_orig.header.system_id, SystemId::Saturn);
    assert_eq!(mov_bin.header.system_id, SystemId::Saturn);
    assert_eq!(mov_orig.total_frames(), 120);
    assert_eq!(mov_bin.total_frames(), 120);
    assert_eq!(mov_rt.total_frames(), 120);
    for f in 0..120 {
        assert_eq!(mov_orig.frame_at(f), mov_bin.frame_at(f));
        assert_eq!(mov_orig.frame_at(f), mov_rt.frame_at(f));
    }

    // Legacy WMOV v1 with SystemId::Saturn (17) upgrades cleanly.
    let mut v1_bytes = vec![0u8; WMOV_HEADER_LEN];
    v1_bytes[0..4].copy_from_slice(&WMOV_MAGIC);
    v1_bytes[4..6].copy_from_slice(&WMOV_FORMAT_VERSION_V1.to_le_bytes());
    v1_bytes[8..10].copy_from_slice(&(SystemId::Saturn as u16).to_le_bytes());
    v1_bytes[108..116].copy_from_slice(&2u64.to_le_bytes());
    let mut f0 = InputFrame::neutral();
    f0.pad_buttons[0] = button_bits::A | button_bits::B | button_bits::C_RIGHT | button_bits::START;
    let f0_bytes = f0.to_bytes();
    let prev = [0u8; INPUT_FRAME_V1_BYTES];
    let mut mask = 0u64;
    for i in 0..INPUT_FRAME_V1_BYTES {
        if f0_bytes[i] != prev[i] {
            mask |= 1u64 << i;
        }
    }
    v1_bytes.extend_from_slice(&2u32.to_le_bytes());
    v1_bytes.extend_from_slice(&mask.to_le_bytes());
    let mut m = mask;
    while m != 0 {
        let idx = m.trailing_zeros() as usize;
        v1_bytes.push(f0_bytes[idx]);
        m &= m - 1;
    }
    let v1_mov = WmovMovie::decode(&v1_bytes).unwrap();
    assert_eq!(v1_mov.header.system_id, SystemId::Saturn);
    assert_eq!(v1_mov.total_frames(), 2);
    assert_eq!(
        v1_mov.frame_at(0).unwrap().pad_buttons[0],
        f0.pad_buttons[0]
    );

    let run1 = execute_run(
        &RunArgs {
            system: Some(String::from("saturn")),
            movie: Some(bin_path.clone()),
            frames: Some(24),
            ..Default::default()
        },
        &factory,
    )
    .unwrap();
    let run2 = execute_run(
        &RunArgs {
            system: Some(String::from("saturn")),
            movie: Some(bin_path),
            frames: Some(24),
            ..Default::default()
        },
        &factory,
    )
    .unwrap();
    assert_eq!(run1.final_frame_hash, run2.final_frame_hash);

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn saturn_compare_trace_frame_audio_and_gpu_modes() {
    let dir = temp_test_dir("compare");
    let factory = DefaultMachineFactory;

    let png_a = dir.join("a.png");
    let png_b = dir.join("b.png");
    let wav_a = dir.join("a.wav");
    let wav_b = dir.join("b.wav");
    let trace_a = dir.join("a.jsonl");
    let trace_b = dir.join("b.jsonl");
    let gpu_a = dir.join("a.wgp1");
    let gpu_b = dir.join("b.wgp1");
    let heatmap_path = dir.join("diff.png");

    for (png, wav, tr, gpu) in [
        (&png_a, &wav_a, &trace_a, &gpu_a),
        (&png_b, &wav_b, &trace_b, &gpu_b),
    ] {
        execute_run(
            &RunArgs {
                system: Some(String::from("saturn")),
                frames: Some(8),
                dump_frame: Some(png.clone()),
                dump_audio: Some(wav.clone()),
                dump_trace: Some(tr.clone()),
                dump_gpu: Some(gpu.clone()),
                ..Default::default()
            },
            &factory,
        )
        .unwrap();
    }

    let ta = parse_trace_text(&fs::read_to_string(&trace_a).unwrap()).unwrap();
    let tb = parse_trace_text(&fs::read_to_string(&trace_b).unwrap()).unwrap();
    let trep = compare_traces(&ta, &tb, &TraceCompareConfig::default());
    assert!(trep.passed, "Saturn trace compare failed: {}", trep.summary);

    let fa = read_rgba_png(&png_a).unwrap();
    let fb = read_rgba_png(&png_b).unwrap();
    let frep = compare_frames(&fa, &fb, &FrameCompareConfig::default()).unwrap();
    assert!(
        frep.passed && frep.exact_match,
        "Saturn frame compare failed: {}",
        frep.summary
    );

    let mut tweaked = fb.clone();
    tweaked.pixels[0] = tweaked.pixels[0].saturating_add(2);
    let psnr_cfg = FrameCompareConfig {
        perceptual: true,
        min_psnr_db: 35.0,
        max_channel_delta: 4,
        max_diff_pct: 1.0,
        diff_heatmap_out: Some(heatmap_path.clone()),
        ..FrameCompareConfig::default()
    };
    let psnr_rep = compare_frames(&fa, &tweaked, &psnr_cfg).unwrap();
    assert!(
        psnr_rep.passed,
        "Saturn 3D PSNR compare failed: {}",
        psnr_rep.summary
    );
    assert!(heatmap_path.is_file());

    let aa = read_wav(&wav_a).unwrap();
    let ab = read_wav(&wav_b).unwrap();
    let arep = compare_audio(&aa, &ab, &AudioCompareConfig::default()).unwrap();
    assert!(arep.passed, "Saturn audio compare failed: {}", arep.summary);

    let ga = fs::read(&gpu_a).unwrap();
    let gb = fs::read(&gpu_b).unwrap();
    let grep = compare_gpu_commands(&ga, &gb).unwrap();
    assert!(
        grep.passed && grep.exact_match,
        "Saturn GPU compare failed: {}",
        grep.summary
    );
    assert!(grep.actual_commands > 0);

    let cli_cmp = execute_compare(&CompareArgs {
        mode: CompareMode::Gpu,
        actual: gpu_a,
        oracle: gpu_b,
        tolerance: None,
        diff_out: None,
        json: true,
    })
    .unwrap();
    let cli_json: serde_json::Value = serde_json::from_str(&cli_cmp).unwrap();
    assert_eq!(cli_json.get("passed").and_then(|v| v.as_bool()), Some(true));

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn saturn_action_replay_and_raw_cheats_mutate_wram_cleanly() {
    let dir = temp_test_dir("cheats");
    let cheat_file = dir.join("saturn.cht");
    fs::write(
        &cheat_file,
        "# Clean-room Saturn Action Replay + Big-Endian Raw RAM cheats\n\
         16020100 03E7\n\
         \n\
         36020102 005A\n\
         \n\
         D0020100 03E7\n\
         10200100 1234\n\
         \n\
         00200104:4:CAFEBABE\n",
    )
    .unwrap();

    let factory = DefaultMachineFactory;
    let cfg = MachineLaunchConfig::new(SystemId::Saturn, None);
    let mut machine = factory.create(&cfg).unwrap();
    mount_launch_assets(&mut *machine, &cfg).unwrap();

    let cheats = parse_cheat_specs(
        SystemId::Saturn,
        &[format!("@{}", cheat_file.to_string_lossy())],
    )
    .unwrap();
    assert_eq!(cheats.table().entries().len(), 4);

    let _ = run_machine(
        &mut *machine,
        &RunArgs {
            system: Some(String::from("saturn")),
            frames: Some(2),
            ..Default::default()
        },
        &cheats,
    )
    .unwrap();

    let insp = machine.inspector().expect("Saturn DebugInspector");
    let mut hi = [0u8; 4];
    assert_eq!(insp.read_memory(0, 0x0002_0100, &mut hi), 4);
    assert_eq!(&hi[0..3], &[0x03, 0xE7, 0x5A]);

    let mut lo = [0u8; 8];
    assert_eq!(insp.read_memory(1, 0x0000_0100, &mut lo), 8);
    assert_eq!(&lo[0..2], &[0x12, 0x34]);
    assert_eq!(&lo[4..8], &[0xCA, 0xFE, 0xBA, 0xBE]);

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn saturn_quad_cpu_gdb_rsp_wire_session_and_repl() {
    let factory = DefaultMachineFactory;
    let cfg = MachineLaunchConfig::new(SystemId::Saturn, None);
    let mut machine = factory.create(&cfg).unwrap();
    mount_launch_assets(&mut *machine, &cfg).unwrap();

    let mut client_wire = Vec::new();
    for cmd in [
        "?",
        "qSupported",
        "qfThreadInfo",
        // Thread 1: Master SH-2
        "Hg1",
        "qXfer:features:read:target.xml:0,4000",
        "g",
        "P0=12345678",
        "p0",
        "M06012000,4:deadbeef",
        "m26012000,4",
        // Thread 2: Slave SH-2
        "Hg2",
        "qC",
        "qXfer:features:read:target.xml:0,4000",
        "g",
        // Thread 3: SCU DSP
        "Hg3",
        "qC",
        "qXfer:features:read:target.xml:0,4000",
        "g",
        // Thread 4: 68EC000 (SCSP)
        "Hg4",
        "qC",
        "qXfer:features:read:target.xml:0,4000",
        "g",
        "M00004000,4:aabbccdd",
        "m00004000,4",
        // Switch back to Master SH-2, set BP, step, clear BP, detach
        "Hg1",
        "Z0,06004004,2",
        "s",
        "z0,06004004,2",
        "D",
    ] {
        client_wire.extend_from_slice(&frame_rsp_packet(cmd.as_bytes()));
    }

    let mut reader = Cursor::new(client_wire);
    let mut server_wire = Vec::new();
    serve_gdb_io(&mut *machine, &mut reader, &mut server_wire).unwrap();

    let mut replies = Vec::new();
    let mut idx = 0usize;
    while idx < server_wire.len() {
        if server_wire[idx] == b'$' {
            let end = server_wire[idx..]
                .iter()
                .position(|&b| b == b'#')
                .map(|off| idx + off + 3)
                .unwrap();
            let payload = parse_rsp_packet(&server_wire[idx..end]).unwrap();
            replies.push(String::from_utf8(payload).unwrap());
            idx = end;
        } else {
            idx += 1;
        }
    }

    assert_eq!(replies[0], "S05");
    assert_eq!(replies[2], "m1,2,3,4");
    assert_eq!(replies[3], "OK");
    assert!(replies[4].contains("<architecture>sh2</architecture>"));
    assert!(replies[4].contains("org.gnu.gdb.sh.core"));
    assert_eq!(replies[5].len(), 23 * 8); // 23 × 32-bit BE SH-2 registers
    assert_eq!(replies[6], "OK");
    assert_eq!(replies[7], "12345678");
    assert_eq!(replies[8], "OK");
    assert_eq!(replies[9], "deadbeef"); // Cache-through 0x26012000 mirrors WRAM-H 0x06012000

    assert_eq!(replies[10], "OK");
    assert_eq!(replies[11], "QC2");
    assert!(replies[12].contains("<architecture>sh2</architecture>"));
    assert_eq!(replies[13].len(), 23 * 8);

    assert_eq!(replies[14], "OK");
    assert_eq!(replies[15], "QC3");
    assert!(replies[16].contains("<architecture>scu-dsp</architecture>"));
    assert!(replies[16].contains("org.wasmulator.saturn.scudsp"));
    assert_eq!(replies[17].len(), 16 * 8); // 16 × 32-bit BE SCU DSP registers

    assert_eq!(replies[18], "OK");
    assert_eq!(replies[19], "QC4");
    assert!(replies[20].contains("<architecture>m68k</architecture>"));
    assert!(replies[20].contains("org.gnu.gdb.m68k.core"));
    assert_eq!(replies[21].len(), 18 * 8); // 18 × 32-bit BE 68EC000 registers
    assert_eq!(replies[22], "OK");
    assert_eq!(replies[23], "aabbccdd");

    assert_eq!(replies[24], "OK");
    assert_eq!(replies[25], "OK");
    assert_eq!(replies[26], "S05");
    assert_eq!(replies[27], "OK");
    assert_eq!(replies[28], "OK");

    // Interactive REPL cycling all 4 Saturn CPUs.
    let script =
        "cpu\nregs\ncpu slave\nregs\ncpu dsp\nregs\ncpu m68k\nregs\ncpu master\nstep 1\nvideo\nquit\n";
    let mut repl_out = Vec::new();
    run_interactive_repl(&mut *machine, Cursor::new(script), &mut repl_out).unwrap();
    let text = String::from_utf8(repl_out).unwrap();
    assert!(text.contains("Master SH-2"));
    assert!(text.contains("Slave SH-2"));
    assert!(text.contains("SCU DSP"));
    assert!(text.contains("68EC000 (SCSP)"));
    assert!(text.contains("Video frame="));
}

#[test]
fn saturn_tui_4_panel_quad_cpu_vdp1_vdp2_hotkeys_and_savestate_rewind() {
    let factory = DefaultMachineFactory;
    let cfg = MachineLaunchConfig::new(SystemId::Saturn, None);
    let mut machine = factory.create(&cfg).unwrap();
    mount_launch_assets(&mut *machine, &cfg).unwrap();

    let mut app = TuiApp::new(
        machine,
        String::from("saturn-synthetic-smoke.bin"),
        GraphicsProtocol::HalfBlock,
        false,
        CheatEngine::new(),
    )
    .unwrap();
    for _ in 0..4 {
        app.step_frame().unwrap();
    }

    let screen = render_tui_screen(&app);
    assert!(screen.contains("[1] Display Viewport"));
    assert!(screen.contains("Master SH-2"));
    assert!(screen.contains("[3] Memory Hex"));
    assert!(screen.contains("Saturn VDP1 / VDP2 / SCSP / CD-Block / SCU"));
    assert!(screen.contains("VDP1:"));
    assert!(screen.contains("VDP2:"));

    // Verify Kitty & Sixel pixel encoders succeed against live Saturn framebuffer.
    let rgba = app.composite_viewport_rgba().unwrap().unwrap();
    assert_eq!(
        (rgba.width, rgba.height),
        (
            u32::from(SATURN_DISPLAY_WIDTH),
            u32::from(SATURN_DISPLAY_HEIGHT)
        )
    );
    let kitty = encode_kitty_rgba(&rgba.pixels, rgba.width, rgba.height, 40, 14, true);
    assert!(kitty.starts_with("\x1b_G"));
    let sixel = encode_sixel_rgba(&rgba.pixels, rgba.width, rgba.height);
    assert!(sixel.starts_with("\x1bP0;1;0q") && sixel.ends_with("\x1b\\"));

    // Cycle Quad-CPU via F3: Master SH-2 -> Slave SH-2 -> SCU DSP -> 68EC000 -> Master SH-2
    assert_eq!(app.selected_cpu_id, 0);
    app.handle_key(KeyEvent::new(KeyCode::F(3), KeyModifiers::NONE))
        .unwrap();
    assert_eq!(app.selected_cpu_id, 1);
    assert_eq!(app.inspector_cache.cpu_label, "Slave SH-2");
    app.handle_key(KeyEvent::new(KeyCode::F(3), KeyModifiers::NONE))
        .unwrap();
    assert_eq!(app.selected_cpu_id, 2);
    assert_eq!(app.inspector_cache.cpu_label, "SCU DSP");
    app.handle_key(KeyEvent::new(KeyCode::F(3), KeyModifiers::NONE))
        .unwrap();
    assert_eq!(app.selected_cpu_id, 3);
    assert_eq!(app.inspector_cache.cpu_label, "68EC000 (SCSP)");
    app.handle_key(KeyEvent::new(KeyCode::F(3), KeyModifiers::NONE))
        .unwrap();
    assert_eq!(app.selected_cpu_id, 0);

    // Live hardware hotkeys: F6 (Mesh Smooth), F11 (Deinterlace), F12 (Scale), M (3D Pad).
    let init_mesh = app.saturn_mesh_smooth;
    app.handle_key(KeyEvent::new(KeyCode::F(6), KeyModifiers::NONE))
        .unwrap();
    assert_eq!(app.saturn_mesh_smooth, !init_mesh);

    let init_bob = app.saturn_deinterlace_bob;
    app.handle_key(KeyEvent::new(KeyCode::F(11), KeyModifiers::NONE))
        .unwrap();
    assert_eq!(app.saturn_deinterlace_bob, !init_bob);

    assert_eq!(app.saturn_scale, 1);
    app.handle_key(KeyEvent::new(KeyCode::F(12), KeyModifiers::NONE))
        .unwrap();
    assert_eq!(app.saturn_scale, 2);

    let init_3d = app.saturn_3d_pad;
    app.handle_key(KeyEvent::new(KeyCode::Char('M'), KeyModifiers::SHIFT))
        .unwrap();
    assert_eq!(app.saturn_3d_pad, !init_3d);
    let sat = app
        .machine
        .as_any()
        .downcast_ref::<SaturnMachine>()
        .unwrap();
    assert_eq!(
        sat.config().pad_mode == SaturnPadMode::Pad3D,
        app.saturn_3d_pad
    );

    // 3D Control Pad analog stick pulse + center + SaveState + Rewind.
    app.handle_key(KeyEvent::new(KeyCode::Char('l'), KeyModifiers::NONE))
        .unwrap();
    assert!(app.saturn_analog_xy().0 > 0);
    app.handle_key(KeyEvent::new(KeyCode::Char('o'), KeyModifiers::NONE))
        .unwrap();
    assert_eq!(app.saturn_analog_xy(), (0, 0));

    app.handle_key(KeyEvent::new(KeyCode::F(5), KeyModifiers::NONE))
        .unwrap();
    assert!(app.save_slots[app.active_slot].is_some());
    let f_saved = app.total_frames;
    app.step_frame().unwrap();
    app.step_frame().unwrap();
    assert_eq!(app.total_frames, f_saved + 2);
    app.handle_key(KeyEvent::new(KeyCode::Char('r'), KeyModifiers::NONE))
        .unwrap();
    assert_eq!(app.total_frames, f_saved + 1);
    app.handle_key(KeyEvent::new(KeyCode::F(9), KeyModifiers::NONE))
        .unwrap();
}
