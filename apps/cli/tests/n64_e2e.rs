// SPDX-License-Identifier: MIT
//! End-to-end integration tests wiring `wasmulator-cli` against the real `wasmulator-n64` core:
//! - `.z64`/`.v64`/`.n64` extension auto-detection without `--system`, endianness parity, and
//!   no-media built-in clean-room smoke ROM boot
//! - Headless `run` (`320×240` RGBA PNG frame dump, 48 kHz stereo WAV audio, `WGP1`
//!   `SHADER_N64_RDP` GPU stream dump, MIPS64 JSONL CPU trace, NTSC/PAL, 4/8 MiB Expansion Pak,
//!   RSP LLE/HLE, RDP WebGPU-LLE/HLE, `--n64-scale`, `--native-jit`, and Slot 1 Save / Slot 2
//!   Controller Pak persistence)
//! - `bench` (synthetic smoke `.z64` & explicit media + JSON output)
//! - `test-suite` (`tests/suites/n64.toml`: all 3 required cases + `[determinism]` SaveState
//!   split-run & Dirty-Page Rewind round-trip via `tests/movies/n64-smoke.wmov.jsonl`)
//! - `movie` (`WMOV` v2 & legacy v1 conversion/round-trip + 4P analog/C-button replay)
//! - `compare` (`trace`, `frame` exact + 3D perceptual PSNR + heatmap PNG, `audio`, `gpu`)
//! - `cheats` (N64 GameShark `80`/`81`/`D0`/`50` + Big-Endian Raw RAM + `@file`)
//! - `debug --gdb` MIPS64 (`mips:4300`) big-endian RSP wire session (`target.xml`, 72 regs,
//!   64-bit KSEG0/KSEG1 memory, breakpoints, step/continue, RSP thread 2) + interactive REPL
//! - `tui` `320×240` 4-panel rendering (Kitty/Sixel/Half-Block), VR4300i/COP0-TLB/FPU-HW/RSP
//!   inspector, 4P/analog/rumble/pak controls, live RSP/RDP/scale toggles, SaveState & Rewind.

#![cfg(feature = "sys-n64")]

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
use wasmulator_n64::{
    build_synthetic_smoke_z64, convert_z64_endian, N64Machine, N64PakKind, N64RdpMode, RomEndian,
    RspMode, N64_DISPLAY_BASE_HEIGHT, N64_DISPLAY_BASE_WIDTH,
};
use wasmulator_runtime::{
    CheatEngine, WmovMovie, WMOV_FORMAT_VERSION_V1, WMOV_HEADER_LEN, WMOV_MAGIC,
};

fn temp_test_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("wasmulator-n64-e2e-{tag}-{}", std::process::id()));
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
    let mut terminal = Terminal::new(TestBackend::new(150, 42)).unwrap();
    terminal
        .draw(|f| {
            let _ = draw_tui(f, app);
        })
        .unwrap();
    let buf = terminal.backend().buffer();
    let mut out = String::new();
    for y in 0..42 {
        for x in 0..150 {
            out.push_str(buf.cell((x, y)).unwrap().symbol());
        }
        out.push('\n');
    }
    out
}

#[test]
fn n64_autodetects_z64_v64_n64_endians_with_identical_hashes_and_dumps_all_artifacts() {
    let dir = temp_test_dir("run-endians");
    let factory = DefaultMachineFactory;
    let z64 = build_synthetic_smoke_z64();
    let v64 = convert_z64_endian(&z64, RomEndian::V64);
    let n64 = convert_z64_endian(&z64, RomEndian::N64);

    let z64_path = dir.join("smoke.z64");
    let v64_path = dir.join("smoke.v64");
    let n64_path = dir.join("smoke.n64");
    fs::write(&z64_path, &z64).unwrap();
    fs::write(&v64_path, &v64).unwrap();
    fs::write(&n64_path, &n64).unwrap();

    let png_path = dir.join("n64-frame.png");
    let wav_path = dir.join("n64-audio.wav");
    let trace_path = dir.join("n64-trace.jsonl");
    let gpu_path = dir.join("n64-gpu.wgp1");
    let save_path = dir.join("smoke.eep");
    let mempak_path = dir.join("p1.mpk");

    // 1. Run `.z64` with auto-detected system (no `--system` flag), dumping frame/audio/trace/gpu.
    let rep_z64 = execute_run(
        &RunArgs {
            system: None,
            media: vec![
                z64_path.to_string_lossy().into_owned(),
                mempak_path.to_string_lossy().into_owned(),
            ],
            save: Some(save_path.clone()),
            frames: Some(12),
            dump_frame: Some(png_path.clone()),
            dump_audio: Some(wav_path.clone()),
            dump_trace: Some(trace_path.clone()),
            dump_gpu: Some(gpu_path.clone()),
            region: Some(String::from("ntsc")),
            n64_scale: Some(2),
            ..Default::default()
        },
        &factory,
    )
    .unwrap();
    assert_eq!(rep_z64.system, SystemId::N64);
    assert_eq!(rep_z64.frames_executed, 12);
    assert!(rep_z64.total_cycles > 0);
    assert!(rep_z64.trace_records_written > 0);
    assert!(rep_z64.gpu_command_bytes > 0);
    let hash_z64 = rep_z64.final_frame_hash.expect("N64 frame hash");
    assert_ne!(hash_z64, 0);

    // Verify dumped PNG (`320×240`), WAV (48 kHz stereo), trace JSONL, and WGP1 `N64Rdp` stream.
    let img = read_rgba_png(&png_path).unwrap();
    assert_eq!(
        (img.width, img.height),
        (
            u32::from(N64_DISPLAY_BASE_WIDTH),
            u32::from(N64_DISPLAY_BASE_HEIGHT)
        )
    );
    let wav = read_wav(&wav_path).unwrap();
    assert_eq!(wav.sample_rate_hz, 48_000);
    assert_eq!(wav.channels, 2);
    assert!(!wav.samples.is_empty());

    let trace_text = fs::read_to_string(&trace_path).unwrap();
    let parsed_trace = parse_trace_text(&trace_text).unwrap();
    assert!(!parsed_trace.is_empty());
    assert!(parsed_trace[0].pc >= 0x8000_0000);

    let gpu_bytes = fs::read(&gpu_path).unwrap();
    let cmds: Vec<_> = GpuCommandIter::new(&gpu_bytes).collect();
    let n64_pipe_le = (ShaderPipelineId::N64Rdp as u16).to_le_bytes();
    assert!(
        cmds.iter().any(|c| {
            c.opcode == GpuCommandOpcode::BindPipeline
                && c.payload.len() >= 2
                && c.payload[0..2] == n64_pipe_le
        }),
        "N64 WGP1 stream must bind ShaderPipelineId::N64Rdp (4)"
    );

    // 2. Run `.v64` and `.n64` without `--system` and verify identical final frame hash.
    let rep_v64 = execute_run(
        &RunArgs {
            system: None,
            media: vec![v64_path.to_string_lossy().into_owned()],
            frames: Some(12),
            region: Some(String::from("ntsc")),
            ..Default::default()
        },
        &factory,
    )
    .unwrap();
    let rep_n64 = execute_run(
        &RunArgs {
            system: None,
            media: vec![n64_path.to_string_lossy().into_owned()],
            frames: Some(12),
            region: Some(String::from("ntsc")),
            ..Default::default()
        },
        &factory,
    )
    .unwrap();
    // Compare `.v64` and `.n64` against non-traced `.z64` run (matching execution mode).
    let rep_z64_plain = execute_run(
        &RunArgs {
            system: None,
            media: vec![z64_path.to_string_lossy().into_owned()],
            frames: Some(12),
            region: Some(String::from("ntsc")),
            ..Default::default()
        },
        &factory,
    )
    .unwrap();
    assert_eq!(rep_v64.system, SystemId::N64);
    assert_eq!(rep_n64.system, SystemId::N64);
    assert_eq!(rep_z64_plain.final_frame_hash, rep_v64.final_frame_hash);
    assert_eq!(rep_z64_plain.final_frame_hash, rep_n64.final_frame_hash);

    // 3. Built-in no-media smoke boot + PAL + 4 MiB + HLE RSP/RDP + Cranelift native JIT.
    let rep_pal = execute_run(
        &RunArgs {
            system: Some(String::from("n64")),
            frames: Some(10),
            region: Some(String::from("pal")),
            no_n64_expansion_pak: true,
            n64_rsp: Some(String::from("hle")),
            n64_rdp: Some(String::from("hle")),
            n64_pak: vec![String::from("1=rumble"), String::from("2=none")],
            ..Default::default()
        },
        &factory,
    )
    .unwrap();
    assert_eq!(rep_pal.system, SystemId::N64);
    assert!(rep_pal.final_frame_hash.is_some());

    #[cfg(feature = "native-jit")]
    {
        let rep_jit = execute_run(
            &RunArgs {
                system: Some(String::from("n64")),
                frames: Some(12),
                region: Some(String::from("ntsc")),
                native_jit: true,
                ..Default::default()
            },
            &factory,
        )
        .unwrap();
        assert_eq!(rep_jit.final_frame_hash, rep_z64_plain.final_frame_hash);
    }

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn n64_test_suite_manifest_passes_all_required_and_determinism_offline() {
    let dir = temp_test_dir("test-suite");
    let manifest_path = repo_root().join("tests/suites/n64.toml");
    let json_out = dir.join("n64-suite-report.json");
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

    assert_eq!(report.system, "n64");
    assert!(
        report.all_required_passed(),
        "expected all required N64 suite cases + determinism to pass: {:#?}",
        report.outcomes
    );
    // 2 determinism checks + 3 required clean-room cases = 5 required passes.
    assert_eq!(report.passed_required, 5);
    assert_eq!(report.failed_required, 0);

    for expected in [
        "determinism-savestate-split-run",
        "determinism-rewind-round-trip",
        "n64-boot-hle-ntsc-120f",
        "n64-timing-pal-50hz-120f",
        "n64-rdp-lle-hle-determinism-180f",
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
fn n64_bench_runs_synthetic_smoke_and_native_jit_with_json_output() {
    let dir = temp_test_dir("bench");
    let factory = DefaultMachineFactory;
    let json_path = dir.join("n64-bench.json");

    let rep = execute_bench(
        &BenchArgs {
            system: Some(String::from("n64")),
            frames: 20,
            warmup: 4,
            json_out: Some(json_path.clone()),
            ..Default::default()
        },
        &factory,
    )
    .unwrap();
    assert_eq!(rep.system, "n64");
    assert_eq!(rep.media, "n64-synthetic-smoke.z64");
    assert_eq!(rep.frames, 20);
    assert!(rep.fps > 0.0);
    assert!(rep.realtime_multiplier > 0.0);
    assert_ne!(rep.final_frame_hash, "0000000000000000");
    assert!(json_path.is_file());

    #[cfg(feature = "native-jit")]
    {
        let rep_jit = execute_bench(
            &BenchArgs {
                system: Some(String::from("n64")),
                frames: 20,
                warmup: 4,
                native_jit: true,
                ..Default::default()
            },
            &factory,
        )
        .unwrap();
        assert_eq!(rep_jit.system, "n64");
        assert_eq!(rep_jit.final_frame_hash, rep.final_frame_hash);
    }

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn n64_movie_conversion_v1_v2_and_replay_determinism() {
    let dir = temp_test_dir("movie");
    let factory = DefaultMachineFactory;

    // 1. Convert repo `tests/movies/n64-smoke.wmov.jsonl` -> binary `.wmov` -> `.wmov.jsonl`.
    let smoke_jsonl = repo_root().join("tests/movies/n64-smoke.wmov.jsonl");
    let bin_path = dir.join("n64-smoke.wmov");
    let roundtrip_jsonl = dir.join("n64-smoke-rt.wmov.jsonl");

    convert_movie(MovieAction::Import, &smoke_jsonl, &bin_path).unwrap();
    convert_movie(MovieAction::Export, &bin_path, &roundtrip_jsonl).unwrap();

    let mov_orig = load_movie_file(&smoke_jsonl).unwrap();
    let mov_bin = load_movie_file(&bin_path).unwrap();
    let mov_rt = load_movie_file(&roundtrip_jsonl).unwrap();
    assert_eq!(mov_orig.header.system_id, SystemId::N64);
    assert_eq!(mov_bin.header.system_id, SystemId::N64);
    assert_eq!(mov_orig.total_frames(), 120);
    assert_eq!(mov_bin.total_frames(), 120);
    assert_eq!(mov_rt.total_frames(), 120);
    for f in 0..120 {
        assert_eq!(mov_orig.frame_at(f), mov_bin.frame_at(f));
        assert_eq!(mov_orig.frame_at(f), mov_rt.frame_at(f));
    }

    // 2. Legacy WMOV v1 (64B delta-RLE InputFrame) with SystemId::N64 (15) upgrades cleanly.
    let mut v1_bytes = vec![0u8; WMOV_HEADER_LEN];
    v1_bytes[0..4].copy_from_slice(&WMOV_MAGIC);
    v1_bytes[4..6].copy_from_slice(&WMOV_FORMAT_VERSION_V1.to_le_bytes());
    v1_bytes[8..10].copy_from_slice(&(SystemId::N64 as u16).to_le_bytes());
    v1_bytes[108..116].copy_from_slice(&2u64.to_le_bytes());
    let mut f0 = InputFrame::neutral();
    f0.pad_buttons[0] = button_bits::A | button_bits::Z | button_bits::C_UP;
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
    assert_eq!(v1_mov.header.system_id, SystemId::N64);
    assert_eq!(v1_mov.total_frames(), 2);
    assert_eq!(
        v1_mov.frame_at(0).unwrap().pad_buttons[0],
        f0.pad_buttons[0]
    );

    // 3. Replay `.wmov` twice and verify bit-exact framebuffer hash.
    let run1 = execute_run(
        &RunArgs {
            system: Some(String::from("n64")),
            movie: Some(bin_path.clone()),
            frames: Some(30),
            ..Default::default()
        },
        &factory,
    )
    .unwrap();
    let run2 = execute_run(
        &RunArgs {
            system: Some(String::from("n64")),
            movie: Some(bin_path),
            frames: Some(30),
            ..Default::default()
        },
        &factory,
    )
    .unwrap();
    assert_eq!(run1.final_frame_hash, run2.final_frame_hash);

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn n64_compare_trace_frame_audio_and_gpu_modes() {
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
                system: Some(String::from("n64")),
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

    // Trace exact comparison
    let ta = parse_trace_text(&fs::read_to_string(&trace_a).unwrap()).unwrap();
    let tb = parse_trace_text(&fs::read_to_string(&trace_b).unwrap()).unwrap();
    let trep = compare_traces(&ta, &tb, &TraceCompareConfig::default());
    assert!(trep.passed, "N64 trace compare failed: {}", trep.summary);

    // Frame exact & 3D perceptual PSNR + heatmap PNG comparison
    let fa = read_rgba_png(&png_a).unwrap();
    let fb = read_rgba_png(&png_b).unwrap();
    let frep = compare_frames(&fa, &fb, &FrameCompareConfig::default()).unwrap();
    assert!(
        frep.passed && frep.exact_match,
        "N64 frame compare failed: {}",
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
        "N64 3D PSNR compare failed: {}",
        psnr_rep.summary
    );
    assert!(heatmap_path.is_file());

    // Audio spectral/RMS comparison
    let aa = read_wav(&wav_a).unwrap();
    let ab = read_wav(&wav_b).unwrap();
    let arep = compare_audio(&aa, &ab, &AudioCompareConfig::default()).unwrap();
    assert!(arep.passed, "N64 audio compare failed: {}", arep.summary);

    // GPU WGP1 `SHADER_N64_RDP` stream comparison (via direct API + CLI `execute_compare`)
    let ga = fs::read(&gpu_a).unwrap();
    let gb = fs::read(&gpu_b).unwrap();
    let grep = compare_gpu_commands(&ga, &gb).unwrap();
    assert!(
        grep.passed && grep.exact_match,
        "N64 GPU compare failed: {}",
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
fn n64_gameshark_and_raw_be_cheats_mutate_rdram_cleanly() {
    let dir = temp_test_dir("cheats");
    let cheat_file = dir.join("n64.cht");
    fs::write(
        &cheat_file,
        "# Clean-room N64 GameShark + Big-Endian Raw RAM cheats\n\
         80001800 005A\n\
         81001802 1234\n\
         \n\
         D0001800 005A\n\
         80001804 00EE\n\
         \n\
         001808:4:CAFEBABE\n",
    )
    .unwrap();

    let factory = DefaultMachineFactory;
    let cfg = MachineLaunchConfig::new(SystemId::N64, None);
    let mut machine = factory.create(&cfg).unwrap();
    mount_launch_assets(&mut *machine, &cfg).unwrap();

    let cheats = parse_cheat_specs(
        SystemId::N64,
        &[format!("@{}", cheat_file.to_string_lossy())],
    )
    .unwrap();
    // Block 1 (80 + 81 multi-line), Block 2 (D0 + 80 conditional), Block 3 (Raw 32-bit BE).
    assert_eq!(cheats.table().entries().len(), 3);

    let _ = run_machine(
        &mut *machine,
        &RunArgs {
            system: Some(String::from("n64")),
            frames: Some(2),
            ..Default::default()
        },
        &cheats,
    )
    .unwrap();

    let insp = machine.inspector().expect("N64 DebugInspector");
    let mut buf = [0u8; 12];
    assert_eq!(insp.read_memory(0, 0x1800, &mut buf), 12);
    assert_eq!(buf[0], 0x5A);
    assert_eq!(&buf[2..4], &[0x12, 0x34]); // Big-Endian 16-bit GameShark 81
    assert_eq!(buf[4], 0xEE); // Conditional D0 fired because [0x1800] == 0x5A
    assert_eq!(&buf[8..12], &[0xCA, 0xFE, 0xBA, 0xBE]); // Big-Endian 32-bit Raw RAM

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn n64_gdb_mips64_rsp_wire_session_and_interactive_repl() {
    let mut machine = N64Machine::new();
    let start_pc = machine.cpu().pc();
    let bp_pc = start_pc.wrapping_add(8);

    // 1. Full framed RSP wire exchange over in-memory stream (`serve_gdb_io`).
    let mut wire = Vec::new();
    let bp_set = format!("Z0,{bp_pc:016x},4");
    let bp_clr = format!("z0,{bp_pc:016x},4");
    for cmd in [
        "qSupported:multiprocess+",
        "qfThreadInfo",
        "qXfer:features:read:target.xml:0,4000",
        "g",
        "p25",
        "P8=00000000abcdef01",
        "p8",
        "Mffffffff80003000,4:deadbeef",
        "m80003000,4",
        bp_set.as_str(),
        "c",
        "p25",
        bp_clr.as_str(),
        "Hg2",
        "g",
        "D",
    ] {
        wire.extend_from_slice(&frame_rsp_packet(cmd.as_bytes()));
    }

    let mut reader = Cursor::new(wire);
    let mut out = Vec::new();
    serve_gdb_io(&mut machine, &mut reader, &mut out).unwrap();

    // Parse all `$...#xx` replies emitted by `serve_gdb_io`.
    let mut replies = Vec::new();
    let mut pos = 0usize;
    while pos < out.len() {
        if out[pos] == b'$' {
            let hash = out[pos..].iter().position(|&b| b == b'#').unwrap() + pos;
            let payload = parse_rsp_packet(&out[pos..hash + 3]).unwrap();
            replies.push(String::from_utf8_lossy(&payload).into_owned());
            pos = hash + 3;
        } else {
            pos += 1;
        }
    }
    assert!(replies[0].contains("qXfer:features:read+"));
    assert_eq!(replies[1], "m1,2");
    assert!(replies[2].contains("<architecture>mips:4300</architecture>"));
    assert_eq!(replies[3].len(), 1136); // 70 × 8B + 2 × 4B big-endian MIPS64
    assert_eq!(replies[4], format!("{start_pc:016x}"));
    assert_eq!(replies[5], "OK");
    // VR4300i `write_register` sign-extends 32-bit values (`sext32(0xabcdef01) -> 0xffffffffabcdef01`).
    assert_eq!(replies[6], "ffffffffabcdef01");
    assert_eq!(replies[7], "OK");
    assert_eq!(replies[8], "deadbeef");
    assert_eq!(replies[9], "OK");
    assert_eq!(replies[10], "S05");
    assert_eq!(replies[11], format!("{bp_pc:016x}"));
    assert_eq!(replies[12], "OK");
    assert_eq!(replies[13], "OK");
    assert_eq!(replies[14].len(), 34 * 8); // RSP 34 × 32-bit
    assert_eq!(replies[15], "OK");

    // 2. Interactive REPL exercises CPU switch (`vr4300` / `rsp`), regs, disasm, step, video.
    let repl_in = b"cpu\nregs\ndisasm\nstep 2\ncpu rsp\nregs\nvideo\nquit\n";
    let mut repl_out = Vec::new();
    run_interactive_repl(&mut machine, Cursor::new(&repl_in[..]), &mut repl_out).unwrap();
    let repl_text = String::from_utf8_lossy(&repl_out);
    assert!(repl_text.contains("VR4300i (MIPS64)"));
    assert!(repl_text.contains("RSP (RCP)"));
    assert!(repl_text.contains("Video frame="));
    assert!(repl_text.contains("layers=2"));
}

#[test]
fn n64_tui_renders_all_4_panels_graphics_protocols_hotkeys_savestate_and_rewind() {
    let n64 = N64Machine::new();
    let mut app = TuiApp::new(
        Box::new(n64),
        String::from("n64-synthetic-smoke.z64"),
        GraphicsProtocol::HalfBlock,
        false,
        CheatEngine::new(),
    )
    .unwrap();

    // Step frames and verify 4-panel rendering + Kitty/Sixel encoders.
    for _ in 0..4 {
        app.step_frame().unwrap();
    }
    let screen = render_tui_screen(&app);
    assert!(screen.contains("Nintendo 64"));
    assert!(screen.contains("CPU: VR4300i MIPS64 [GPR]"));
    assert!(screen.contains("VR4300i: SR:$"));
    assert!(screen.contains("320x240 4:3"));
    assert!(screen.contains("N64 VR4300i / COP0-TLB / RSP / RDP / VI / 4P-IO"));
    assert!(screen.contains("RCP :"));
    assert!(screen.contains("VI  :"));
    assert!(screen.contains("IO  :"));
    assert!(screen.contains("RDRAM"));

    let rgba = app
        .composite_viewport_rgba()
        .unwrap()
        .expect("N64 viewport");
    assert_eq!((rgba.width, rgba.height), (320, 240));
    let kitty = encode_kitty_rgba(&rgba.pixels, rgba.width, rgba.height, 40, 15, true);
    assert!(kitty.starts_with("\x1b_G"));
    let sixel = encode_sixel_rgba(&rgba.pixels, rgba.width, rgba.height);
    assert!(sixel.starts_with("\x1bP0;1;0q"));

    // Test N64 hotkeys: F3 cycle (GPR -> COP0/TLB -> FPU/HW -> RSP), F6 RSP LLE/HLE,
    // F11 RDP WebGPU-LLE/HLE, F12 scale, M pak cycle, analog stick pulse/nudge/center,
    // SaveState slot (F5/F9), and Rewind (`r`).
    app.handle_key(KeyEvent::new(KeyCode::F(3), KeyModifiers::NONE))
        .unwrap();
    assert_eq!(app.n64_reg_bank_label(), "COP0/TLB");
    assert!(render_tui_screen(&app).contains("COP0_STATUS"));

    app.handle_key(KeyEvent::new(KeyCode::F(3), KeyModifiers::NONE))
        .unwrap();
    assert_eq!(app.n64_reg_bank_label(), "FPU/HW");

    app.handle_key(KeyEvent::new(KeyCode::F(3), KeyModifiers::NONE))
        .unwrap();
    assert_eq!(app.n64_reg_bank_label(), "RSP");
    assert_eq!(app.selected_cpu_id, 1);

    app.handle_key(KeyEvent::new(KeyCode::F(6), KeyModifiers::NONE))
        .unwrap();
    assert!(app.n64_rsp_hle);
    assert_eq!(
        app.machine
            .as_any()
            .downcast_ref::<N64Machine>()
            .unwrap()
            .config()
            .rsp_mode,
        RspMode::Hle
    );

    app.handle_key(KeyEvent::new(KeyCode::F(11), KeyModifiers::NONE))
        .unwrap();
    assert!(app.n64_rdp_hle);
    assert_eq!(
        app.machine
            .as_any()
            .downcast_ref::<N64Machine>()
            .unwrap()
            .video_options()
            .rdp_mode,
        N64RdpMode::Hle
    );

    app.handle_key(KeyEvent::new(KeyCode::F(12), KeyModifiers::NONE))
        .unwrap();
    assert_eq!(app.n64_scale, 2);

    app.handle_key(KeyEvent::new(KeyCode::Char('M'), KeyModifiers::SHIFT))
        .unwrap();
    assert_eq!(
        app.machine
            .as_any()
            .downcast_ref::<N64Machine>()
            .unwrap()
            .config()
            .controller_paks[0],
        N64PakKind::Rumble
    );

    // Analog stick & C-button / Z input handling
    app.handle_key(KeyEvent::new(KeyCode::Right, KeyModifiers::SHIFT))
        .unwrap();
    assert_eq!(app.n64_analog_xy(), (8_192, 0));
    app.handle_key(KeyEvent::new(KeyCode::Char('5'), KeyModifiers::NONE))
        .unwrap();
    app.handle_key(KeyEvent::new(KeyCode::Char('a'), KeyModifiers::NONE))
        .unwrap();
    app.step_frame().unwrap();
    assert_eq!(app.current_input.pad_axes[0][0], 8_192);
    assert_ne!(
        app.current_input.pad_buttons[0] & (button_bits::C_UP | button_bits::Z),
        0
    );
    app.handle_key(KeyEvent::new(KeyCode::Char('o'), KeyModifiers::NONE))
        .unwrap();
    assert_eq!(app.n64_analog_xy(), (0, 0));

    // SaveState slot 0 + advance + reload + Rewind step
    app.save_active_slot();
    let saved_frame = app.total_frames;
    app.step_frame().unwrap();
    app.step_frame().unwrap();
    assert_eq!(app.total_frames, saved_frame + 2);
    app.load_active_slot();
    app.step_frame().unwrap();
    app.rewind_step(1);
    assert!(app.status_message.contains("Rewound"));
}
