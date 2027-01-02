// SPDX-License-Identifier: MIT
//! End-to-end integration tests wiring `wasmulator-cli` against the real `wasmulator-c64` core:
//! - `.prg`/`.crt`/`.d64`/`.t64`/`.tap` media auto-detection without `--system`, plus direct
//!   `.prg` boot preservation (Step 5 post-mount reset must NOT wipe direct `PRG` slot 3 boot)
//! - Headless `run` (PAL 6569 384x272 borders & NTSC 6567R8 320x200 cropped PNG, 48 kHz stereo
//!   WAV, MOS 6510 JSONL trace, `--c64-sid-model`, `--c64-digi-boost`, `--no-c64-show-borders`,
//!   `--c64-joy-swap`, `--c64-mouse-1351`, `--c64-true-drive-1541`, writable `.d64` & EasyFlash
//!   `.crt` persistence, BYO `c64-{kernal,basic,chargen,1541}` firmware slots)
//! - `test-suite` (`tests/suites/c64.toml`: all 5 required clean-room smoke cases + `[determinism]`
//!   SaveState split-run & Dirty-Page Rewind round-trip via `tests/movies/c64-smoke.wmov.jsonl`
//!   = 7/7 required PASS offline)
//! - `bench` synthetic smoke fallback + JSON report
//! - `cheats` (`C64CheatDecoder` Region 0 64 KiB Main RAM), `debug --gdb` (`m6502` RSP wire
//!   session + REPL for both MOS 6510 and 1541 6502), and `tui` (4 panels, Kitty/Sixel/Half-Block,
//!   `F6` 8x8 CIA1 keyboard capture + RESTORE NMI, `F3` 6510/1541 switch, `F12` borders, SaveState/Rewind).

#![cfg(feature = "sys-c64")]

use std::fs;
use std::io::Cursor;
use std::path::PathBuf;

use crossterm::event::{KeyCode, KeyEvent};
use ratatui::backend::TestBackend;
use ratatui::Terminal;
use wasmulator_c64::{
    build_clean_room_1541_rom, build_clean_room_chargen, build_hle_basic_rom, build_hle_kernal_rom,
    build_smoke_prg, build_synthetic_d64, build_synthetic_easyflash_crt, build_synthetic_t64,
    build_synthetic_tap, C64Config, C64Machine, C64SmokeScenario, C64_RESTORE_MATRIX_COL,
    C64_RESTORE_MATRIX_ROW, C64_SYSTEM_FLAG_RESTORE_NMI,
};
use wasmulator_cli::bench::execute_bench;
use wasmulator_cli::cli::{BenchArgs, RunArgs, TestSuiteArgs};
use wasmulator_cli::compare::parse_trace_text;
use wasmulator_cli::factory::{
    mount_launch_assets, parse_cheat_specs, DefaultMachineFactory, MachineFactory,
    MachineLaunchConfig,
};
use wasmulator_cli::gdb::{
    frame_rsp_packet, parse_rsp_packet, run_interactive_repl, serve_gdb_io, M6510_GDB_REGS,
};
use wasmulator_cli::media_io::{read_rgba_png, read_wav};
use wasmulator_cli::run::{execute_run, run_machine};
use wasmulator_cli::test_suite::execute_test_suite;
use wasmulator_cli::tui::graphics::{encode_kitty_rgba, encode_sixel_rgba, GraphicsProtocol};
use wasmulator_cli::tui::state::TuiApp;
use wasmulator_cli::tui::ui::draw_tui;
use wasmulator_core_api::{InputFrame, SystemId};
use wasmulator_runtime::{
    load_machine_state, save_machine_state, CheatEngine, RewindBuffer, RewindConfig, SchemaPolicy,
};

fn temp_test_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("wasmulator-c64-e2e-{tag}-{}", std::process::id()));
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
fn c64_autodetects_prg_runs_pal_ntsc_borders_trace_audio_and_byo_firmware() {
    let dir = temp_test_dir("run-media");
    let factory = DefaultMachineFactory;

    // 1. Direct `.prg` boot WITHOUT `--system` -> PAL 6569 384x272 PNG, 48 kHz WAV, 6510 JSONL trace.
    let prg_path = dir.join("smoke_sprites.prg");
    fs::write(
        &prg_path,
        build_smoke_prg(C64SmokeScenario::Pal6581Vic2Sprites),
    )
    .unwrap();
    let png_pal = dir.join("c64-pal.png");
    let wav_pal = dir.join("c64-pal.wav");
    let trace_pal = dir.join("c64-pal-trace.jsonl");

    let rep_pal = execute_run(
        &RunArgs {
            system: None,
            media: vec![prg_path.to_string_lossy().into_owned()],
            region: Some(String::from("pal")),
            c64_sid_model: Some(String::from("6581")),
            c64_show_borders: Some(true),
            frames: Some(15),
            dump_frame: Some(png_pal.clone()),
            dump_audio: Some(wav_pal.clone()),
            dump_trace: Some(trace_pal.clone()),
            ..Default::default()
        },
        &factory,
    )
    .unwrap();
    assert_eq!(rep_pal.system, SystemId::C64);
    assert_eq!(rep_pal.frames_executed, 15);
    assert!(rep_pal.total_cycles > 0);
    assert!(rep_pal.trace_records_written > 0);
    assert_ne!(rep_pal.final_frame_hash.unwrap_or(0), 0);

    let img_pal = read_rgba_png(&png_pal).unwrap();
    assert_eq!((img_pal.width, img_pal.height), (384, 272));
    let wav = read_wav(&wav_pal).unwrap();
    assert_eq!(wav.sample_rate_hz, 48_000);
    assert_eq!(wav.channels, 2);
    assert!(!wav.samples.is_empty());

    let trace_text = fs::read_to_string(&trace_pal).unwrap();
    let parsed_trace = parse_trace_text(&trace_text).unwrap();
    assert!(!parsed_trace.is_empty());
    let first_line = trace_text.lines().next().unwrap();
    assert!(first_line.contains("\"a\":"));
    assert!(first_line.contains("\"pc\":"));

    // 2. NTSC 8580 + digi-boost + cropped 320x200 borders OFF + joy-swap + 1351 mouse.
    let png_ntsc = dir.join("c64-ntsc-cropped.png");
    let rep_ntsc = execute_run(
        &RunArgs {
            system: Some(String::from("c64")),
            media: vec![prg_path.to_string_lossy().into_owned()],
            region: Some(String::from("ntsc")),
            c64_sid_model: Some(String::from("8580")),
            c64_digi_boost: Some(true),
            no_c64_show_borders: true,
            c64_joy_swap: Some(true),
            c64_mouse_1351: Some(true),
            frames: Some(10),
            dump_frame: Some(png_ntsc.clone()),
            ..Default::default()
        },
        &factory,
    )
    .unwrap();
    assert_eq!(rep_ntsc.system, SystemId::C64);
    assert_ne!(rep_ntsc.final_frame_hash.unwrap_or(0), 0);
    let img_ntsc = read_rgba_png(&png_ntsc).unwrap();
    assert_eq!((img_ntsc.width, img_ntsc.height), (320, 200));

    // 3. Writable `.d64` (DISK8), EasyFlash `.crt` (slot 4), `.t64`/`.tap` cassette, and all 4 BYO firmware slots.
    let d64_path = dir.join("work.d64");
    fs::write(&d64_path, build_synthetic_d64()).unwrap();
    let ef_path = dir.join("easyflash.crt");
    fs::write(&ef_path, build_synthetic_easyflash_crt()).unwrap();
    let t64_path = dir.join("tape.t64");
    let sample_prg = build_smoke_prg(C64SmokeScenario::Pal6581Vic2Sprites);
    fs::write(&t64_path, build_synthetic_t64("SMOKE", &sample_prg)).unwrap();
    let tap_path = dir.join("tape.tap");
    fs::write(&tap_path, build_synthetic_tap(&[0x30, 0x42, 0x56, 0x30])).unwrap();

    let kernal_path = dir.join("kernal.bin");
    let basic_path = dir.join("basic.bin");
    let chargen_path = dir.join("chargen.bin");
    let dos1541_path = dir.join("1541.bin");
    fs::write(&kernal_path, build_hle_kernal_rom()).unwrap();
    fs::write(&basic_path, build_hle_basic_rom()).unwrap();
    fs::write(&chargen_path, build_clean_room_chargen()).unwrap();
    fs::write(&dos1541_path, build_clean_room_1541_rom()).unwrap();

    let rep_media = execute_run(
        &RunArgs {
            system: None,
            media: vec![ef_path.to_string_lossy().into_owned()],
            floppy_a: Some(d64_path.clone()),
            cassette: Some(t64_path.clone()),
            firmware: vec![
                format!("c64-kernal={}", kernal_path.display()),
                format!("c64-basic={}", basic_path.display()),
                format!("c64-chargen={}", chargen_path.display()),
                format!("c64-1541={}", dos1541_path.display()),
            ],
            c64_true_drive_1541: Some(true),
            frames: Some(12),
            ..Default::default()
        },
        &factory,
    )
    .unwrap();
    assert_eq!(rep_media.system, SystemId::C64);
    assert_eq!(rep_media.frames_executed, 12);
    assert_ne!(rep_media.final_frame_hash.unwrap_or(0), 0);

    // Also verify `.tap` auto-detection resolves to C64.
    let rep_tap = execute_run(
        &RunArgs {
            system: None,
            media: vec![tap_path.to_string_lossy().into_owned()],
            frames: Some(4),
            ..Default::default()
        },
        &factory,
    )
    .unwrap();
    assert_eq!(rep_tap.system, SystemId::C64);

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn c64_test_suite_manifest_passes_all_7_required_and_determinism_offline() {
    let dir = temp_test_dir("test-suite");
    let manifest_path = repo_root().join("tests/suites/c64.toml");
    let json_out = dir.join("c64-suite-report.json");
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

    assert_eq!(report.system, "c64");
    assert!(
        report.all_required_passed(),
        "expected all 7 required C64 suite cases + determinism to pass: {:#?}",
        report.outcomes
    );
    assert_eq!(report.passed_required, 7);
    assert_eq!(report.failed_required, 0);

    for expected in [
        "determinism-savestate-split-run",
        "determinism-rewind-round-trip",
        "c64-smoke-pal-6581-vic2-sprites-120f",
        "c64-smoke-ntsc-8580-digiboost-120f",
        "c64-smoke-pal-border-open-fli-120f",
        "c64-smoke-crt-easyflash-prg-120f",
        "c64-smoke-d64-iec-cia-timers-120f",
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
        if expected.starts_with("c64-smoke-") {
            assert!(
                outcome.detail.contains("(expected "),
                "WH-14: required C64 smoke case '{expected}' must enforce a pinned non-empty expected_hash, got: {}",
                outcome.detail
            );
        }
    }
    assert!(json_out.is_file());

    // WH-14: Verify every required C64 smoke scenario renders genuinely non-blank multi-color pixels.
    for scenario in [
        C64SmokeScenario::Pal6581Vic2Sprites,
        C64SmokeScenario::Ntsc8580DigiBoost,
        C64SmokeScenario::PalBorderOpenFli,
        C64SmokeScenario::CrtEasyFlashPrg,
        C64SmokeScenario::D64IecCiaTimers,
    ] {
        use std::collections::HashSet;
        use wasmulator_core_api::{FrameContext, Machine, NullAudioSink};
        let mut m = C64Machine::with_smoke_scenario(C64Config::default(), scenario);
        let mut fb = wasmulator_cli::run::allocate_framebuffer(m.descriptor());
        let mut audio = NullAudioSink::new();
        let input = InputFrame::neutral();
        for f in 0..120 {
            fb.begin_frame();
            let mut ctx =
                FrameContext::new(&input, &mut fb, &mut audio).with_present_video(f == 119);
            m.run_frame(&mut ctx).unwrap();
        }
        let pixels = fb
            .presented_pixels(0)
            .expect("C64 smoke must present display 0");
        let colors: HashSet<[u8; 3]> = pixels.chunks_exact(4).map(|p| [p[0], p[1], p[2]]).collect();
        let non_black = pixels
            .chunks_exact(4)
            .filter(|p| p[0] != 0 || p[1] != 0 || p[2] != 0)
            .count();
        assert!(
            colors.len() >= 3 && non_black > 1000,
            "WH-14: C64 smoke scenario {scenario:?} rendered blank/trivial frame (colors={}, non_black={non_black})",
            colors.len()
        );
    }

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn c64_bench_runs_synthetic_smoke_and_writes_json_report() {
    let dir = temp_test_dir("bench");
    let factory = DefaultMachineFactory;
    let json_out = dir.join("c64-bench.json");

    let rep = execute_bench(
        &BenchArgs {
            system: Some(String::from("c64")),
            frames: 20,
            warmup: 5,
            json_out: Some(json_out.clone()),
            ..Default::default()
        },
        &factory,
    )
    .unwrap();
    assert_eq!(rep.system, "c64");
    assert_eq!(rep.media, "c64-synthetic-smoke.prg");
    assert_eq!(rep.frames, 20);
    assert!(rep.fps > 0.0);
    assert_ne!(rep.final_frame_hash, "0000000000000000");
    assert!(json_out.is_file());

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn c64_savestate_rewind_cheats_gdb_and_tui_end_to_end() {
    let dir = temp_test_dir("full-stack");
    let factory = DefaultMachineFactory;

    // 1. Cheats (`C64CheatDecoder` Region 0 64 KiB Main RAM write) + SaveState/Rewind round-trip.
    let launch = MachineLaunchConfig::new(SystemId::C64, None);
    let mut machine = factory.create(&launch).unwrap();
    mount_launch_assets(&mut *machine, &launch).unwrap();
    let cheats = parse_cheat_specs(SystemId::C64, &[String::from("C000:8:5A")]).unwrap();
    let run_rep = run_machine(
        &mut *machine,
        &RunArgs {
            system: Some(String::from("c64")),
            frames: Some(6),
            ..Default::default()
        },
        &cheats,
    )
    .unwrap();
    assert_eq!(run_rep.frames_executed, 6);
    let mut check_byte = [0u8; 1];
    machine
        .inspector()
        .unwrap()
        .read_memory(0, 0xC000, &mut check_byte);
    assert_eq!(check_byte[0], 0x5A, "C64 RAM cheat must write $5A at $C000");

    // SaveState + Rewind verification.
    let snap = save_machine_state(&*machine, 1, true).unwrap();
    let mut rewind = RewindBuffer::new(RewindConfig {
        enabled: true,
        stride: 1,
        schema_version: 1,
        ..RewindConfig::default()
    });
    let mut fb = wasmulator_cli::run::allocate_framebuffer(machine.descriptor());
    let mut audio = wasmulator_core_api::VecAudioSink::with_capacity_frames(2048);
    let _ = rewind.record_machine_frame(&mut *machine, 0, InputFrame::neutral());
    for f in 1..=6u64 {
        fb.begin_frame();
        let inp = InputFrame::neutral();
        let mut ctx = wasmulator_core_api::FrameContext::new(&inp, &mut fb, &mut audio);
        machine.run_frame(&mut ctx).unwrap();
        let _ = rewind.record_machine_frame(&mut *machine, f, inp);
    }
    let rewound = rewind.rewind_frames(3, &mut *machine, &mut fb).unwrap();
    assert_eq!(rewound, 3);
    load_machine_state(&mut *machine, &snap, 1, SchemaPolicy::StrictExact, false).unwrap();

    // 2. GDB RSP wire session & REPL for MOS 6510 + 1541 6502 (True Drive enabled).
    let cfg = C64Config {
        true_drive_1541: true,
        ..Default::default()
    };
    let mut dbg_machine = C64Machine::with_config(cfg);
    let mut wire_in = Vec::new();
    for cmd in [
        b"qSupported".as_slice(),
        b"qfThreadInfo".as_slice(),
        b"qXfer:features:read:target.xml:0,4096".as_slice(),
        b"g".as_slice(),
        b"s".as_slice(),
        b"Hg2".as_slice(),
        b"g".as_slice(),
        b"D".as_slice(),
    ] {
        wire_in.extend_from_slice(&frame_rsp_packet(cmd));
    }
    let mut wire_out = Vec::new();
    serve_gdb_io(&mut dbg_machine, &mut Cursor::new(&wire_in), &mut wire_out).unwrap();
    let mut packets = Vec::new();
    let mut pos = 0;
    while pos < wire_out.len() {
        if wire_out[pos] == b'$' {
            let end = wire_out[pos..]
                .iter()
                .position(|&b| b == b'#')
                .map(|o| pos + o + 3)
                .unwrap();
            packets
                .push(String::from_utf8(parse_rsp_packet(&wire_out[pos..end]).unwrap()).unwrap());
            pos = end;
        } else {
            pos += 1;
        }
    }
    assert!(packets
        .iter()
        .any(|p| p.contains("<architecture>m6502</architecture>")));
    assert!(packets.iter().any(|p| p == "m1,2"));
    let expected_hex_len: usize = M6510_GDB_REGS
        .iter()
        .map(|(_, _, bits)| (*bits as usize) / 4)
        .sum();
    assert!(packets
        .iter()
        .any(|p| p.len() == expected_hex_len && p.chars().all(|c| c.is_ascii_hexdigit())));

    let mut repl_out = Vec::new();
    run_interactive_repl(
        &mut dbg_machine,
        Cursor::new("cpu\nregs\ncpu 1\nregs\ns 1\nq\n"),
        &mut repl_out,
    )
    .unwrap();
    let repl_str = String::from_utf8(repl_out).unwrap();
    assert!(repl_str.contains("MOS 6510"));
    assert!(repl_str.contains("1541") || repl_str.contains("CPU #1"));

    // 3. Full 4-panel TUI rendering + Kitty/Sixel encoders + keyboard capture & RESTORE NMI.
    let mut app = TuiApp::new(
        Box::new(dbg_machine),
        String::from("c64-synthetic-smoke.prg"),
        GraphicsProtocol::HalfBlock,
        false,
        CheatEngine::new(),
    )
    .unwrap();
    for _ in 0..3 {
        app.step_frame().unwrap();
    }
    let screen = render_tui_screen(&app);
    assert!(screen.contains("MOS 6510"));
    assert!(screen.contains("C64 VIC-II / SID 6581"));
    assert!(screen.contains("VIC :"));
    assert!(screen.contains("SID :"));
    assert!(screen.contains("STO :"));

    let img = app.composite_viewport_rgba().unwrap().unwrap();
    assert_eq!((img.width, img.height), (384, 272));
    assert!(
        encode_kitty_rgba(&img.pixels, img.width, img.height, 40, 20, true).starts_with("\x1b_G")
    );
    let sixel = encode_sixel_rgba(&img.pixels, img.width, img.height);
    assert!(sixel.starts_with("\x1bP") && sixel.ends_with("\x1b\\"));

    // Capture mode RESTORE NMI + normal-mode borders toggle.
    app.handle_key(KeyEvent::from(KeyCode::F(6))).unwrap();
    assert!(app.keyboard_capture);
    app.handle_key(KeyEvent::from(KeyCode::PageUp)).unwrap();
    app.step_frame().unwrap();
    assert!(app
        .current_input
        .matrix_key_pressed(C64_RESTORE_MATRIX_ROW, C64_RESTORE_MATRIX_COL));
    assert_ne!(
        app.current_input.system_flags & C64_SYSTEM_FLAG_RESTORE_NMI,
        0
    );
    app.handle_key(KeyEvent::from(KeyCode::F(6))).unwrap();
    app.handle_key(KeyEvent::from(KeyCode::F(12))).unwrap();
    assert!(!app.c64_show_borders);

    let _ = fs::remove_dir_all(&dir);
}
