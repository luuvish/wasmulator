// SPDX-License-Identifier: MIT
//! End-to-end integration tests wiring `wasmulator-cli` against the real `wasmulator-lynx` core:
//! - `.lnx`/`.o` media auto-detection without `--system`
//! - Headless `run` (Normal `160x102` & Left-90/Right-90 TATE `102x160` PNG, 48 kHz stereo WAV,
//!   WDC 65SC02 JSONL trace, `--lynx-model`, `--lynx-orientation`, `--no-lynx-auto-rotate-controls`,
//!   `--no-lynx-lcd-color-correction`, `--lynx-lcd-grid`, `--lynx-bios-mode`, persistent `--save`
//!   `93Cxx` EEPROM & optional BYO `lynx-boot` 512 B)
//! - `test-suite` (`tests/suites/lynx.toml`: all 5 required clean-room smoke cases + `[determinism]`
//!   SaveState split-run & Dirty-Page Rewind round-trip via `tests/movies/lynx-smoke.wmov.jsonl`
//!   = 7/7 required PASS offline)
//! - `bench` synthetic smoke fallback + JSON report
//! - `cheats` (`LynxCheatDecoder` Region 0 64 KiB RAM), `debug --gdb` (`m6502` RSP wire session
//!   and REPL), and `tui` (4 panels, Kitty/Sixel/Half-Block, `F6` live TATE rotation without reset,
//!   `F11` LCD grid, `F12` LCD calibration, 9-bit controls).

#![cfg(feature = "sys-lynx")]

use std::fs;
use std::io::Cursor;
use std::path::PathBuf;

use crossterm::event::{KeyCode, KeyEvent};
use ratatui::backend::TestBackend;
use ratatui::Terminal;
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
use wasmulator_lynx::{
    build_clean_room_hle_boot_rom, build_smoke_bll_o, build_smoke_lnx, LynxMachine,
    LynxSmokeScenario,
};
use wasmulator_runtime::{
    load_machine_state, save_machine_state, CheatEngine, RewindBuffer, RewindConfig, SchemaPolicy,
};

fn temp_test_dir(tag: &str) -> PathBuf {
    let dir =
        std::env::temp_dir().join(format!("wasmulator-lynx-e2e-{tag}-{}", std::process::id()));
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
fn lynx_autodetects_lnx_and_o_runs_normal_tate_trace_audio_eeprom_and_byo_boot() {
    let dir = temp_test_dir("run-media");
    let factory = DefaultMachineFactory;

    // 1. `.lnx` auto-detection WITHOUT `--system` -> Normal 160x102 PNG, 48 kHz WAV, 65SC02 trace.
    let lnx_path = dir.join("suzy_scb.lnx");
    fs::write(&lnx_path, build_smoke_lnx(LynxSmokeScenario::SuzyScbMath)).unwrap();
    let png_norm = dir.join("lynx-normal.png");
    let wav_norm = dir.join("lynx-normal.wav");
    let trace_norm = dir.join("lynx-normal-trace.jsonl");

    let rep_norm = execute_run(
        &RunArgs {
            system: None,
            media: vec![lnx_path.to_string_lossy().into_owned()],
            lynx_model: Some(String::from("lynx2")),
            lynx_orientation: Some(String::from("normal")),
            lynx_bios_mode: Some(String::from("hle")),
            frames: Some(15),
            dump_frame: Some(png_norm.clone()),
            dump_audio: Some(wav_norm.clone()),
            dump_trace: Some(trace_norm.clone()),
            ..Default::default()
        },
        &factory,
    )
    .unwrap();
    assert_eq!(rep_norm.system, SystemId::Lynx);
    assert_eq!(rep_norm.frames_executed, 15);
    assert!(rep_norm.total_cycles > 0);
    assert!(rep_norm.trace_records_written > 0);
    assert_ne!(rep_norm.final_frame_hash.unwrap_or(0), 0);

    let img_norm = read_rgba_png(&png_norm).unwrap();
    assert_eq!((img_norm.width, img_norm.height), (160, 102));
    let wav = read_wav(&wav_norm).unwrap();
    assert_eq!(wav.sample_rate_hz, 48_000);
    assert_eq!(wav.channels, 2);
    assert!(!wav.samples.is_empty());

    let trace_text = fs::read_to_string(&trace_norm).unwrap();
    let parsed_trace = parse_trace_text(&trace_text).unwrap();
    assert!(!parsed_trace.is_empty());
    let first_line = trace_text.lines().next().unwrap();
    assert!(first_line.contains("\"a\":"));
    assert!(first_line.contains("\"pc\":"));

    // 2. `.o` BLL auto-detection WITHOUT `--system` + Left-90 TATE `102x160` + Lynx I + LCD grid + EEPROM + BYO boot.
    let bll_o_path = dir.join("homebrew.o");
    fs::write(&bll_o_path, build_smoke_bll_o()).unwrap();
    let eep_path = dir.join("save.eep");
    let boot_path = dir.join("lynxboot_clean.bin");
    fs::write(&boot_path, build_clean_room_hle_boot_rom()).unwrap();
    let png_tate = dir.join("lynx-tate.png");

    let rep_tate = execute_run(
        &RunArgs {
            system: None,
            media: vec![bll_o_path.to_string_lossy().into_owned()],
            save: Some(eep_path.clone()),
            firmware: vec![format!("lynx-boot={}", boot_path.display())],
            lynx_model: Some(String::from("lynx1")),
            lynx_orientation: Some(String::from("left-90")),
            no_lynx_auto_rotate_controls: true,
            no_lynx_lcd_color_correction: true,
            lynx_lcd_grid: Some(true),
            lynx_bios_mode: Some(String::from("hle")),
            frames: Some(15),
            dump_frame: Some(png_tate.clone()),
            ..Default::default()
        },
        &factory,
    )
    .unwrap();
    assert_eq!(rep_tate.system, SystemId::Lynx);
    assert_eq!(rep_tate.frames_executed, 15);
    assert_ne!(rep_tate.final_frame_hash.unwrap_or(0), 0);

    let img_tate = read_rgba_png(&png_tate).unwrap();
    assert_eq!((img_tate.width, img_tate.height), (102, 160));

    // 3. P21HW-03: Save-before-cart `--media` ordering (`--media save.eep --media cart.lnx`)
    //    flushes cleanly without truncation when pre-existing `.eep` is shorter than cart EEPROM.
    let eep_order_cart = dir.join("eeprom_order.lnx");
    fs::write(
        &eep_order_cart,
        build_smoke_lnx(LynxSmokeScenario::LnxOEeprom93Cxx),
    )
    .unwrap();
    let pre_short_eep = dir.join("order_save.eep");
    fs::write(&pre_short_eep, vec![0xFFu8; 32]).unwrap();
    let rep_order = execute_run(
        &RunArgs {
            system: Some(String::from("lynx")),
            media: vec![
                pre_short_eep.to_string_lossy().into_owned(),
                eep_order_cart.to_string_lossy().into_owned(),
            ],
            lynx_bios_mode: Some(String::from("hle")),
            frames: Some(20),
            ..Default::default()
        },
        &factory,
    )
    .unwrap();
    assert_eq!(rep_order.system, SystemId::Lynx);
    let persisted = fs::read(&pre_short_eep).unwrap();
    assert!(
        persisted.len() >= 128,
        "Lynx EEPROM save must grow beyond 32 B pre-existing stub without truncation (got {} B)",
        persisted.len()
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn lynx_test_suite_manifest_passes_all_7_required_and_determinism_offline() {
    let dir = temp_test_dir("test-suite");
    let manifest_path = repo_root().join("tests/suites/lynx.toml");
    let json_out = dir.join("lynx-suite-report.json");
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

    assert_eq!(report.system, "lynx");
    assert!(
        report.all_required_passed(),
        "expected all 7 required Atari Lynx suite cases + determinism to pass: {:#?}",
        report.outcomes
    );
    assert_eq!(report.passed_required, 7);
    assert_eq!(report.failed_required, 0);

    for expected in [
        "determinism-savestate-split-run",
        "determinism-rewind-round-trip",
        "lynx-smoke-lynx2-suzy-scb-math-120f",
        "lynx-smoke-lynx2-mikey-timers-hblank-stereo-120f",
        "lynx-smoke-tate-left90-remap-120f",
        "lynx-smoke-tate-right90-lynx1-mono-120f",
        "lynx-smoke-lnx-o-eeprom-93cxx-180f",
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
fn lynx_bench_runs_synthetic_smoke_and_writes_json_report() {
    let dir = temp_test_dir("bench");
    let factory = DefaultMachineFactory;
    let json_out = dir.join("lynx-bench.json");

    let rep = execute_bench(
        &BenchArgs {
            system: Some(String::from("lynx")),
            frames: 20,
            warmup: 5,
            json_out: Some(json_out.clone()),
            ..Default::default()
        },
        &factory,
    )
    .unwrap();
    assert_eq!(rep.system, "lynx");
    assert_eq!(rep.media, "lynx-synthetic-smoke.lnx");
    assert_eq!(rep.frames, 20);
    assert!(rep.fps > 0.0);
    assert_ne!(rep.final_frame_hash, "0000000000000000");
    assert!(json_out.is_file());

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn lynx_savestate_rewind_cheats_gdb_and_tui_end_to_end() {
    let dir = temp_test_dir("full-stack");
    let factory = DefaultMachineFactory;

    // 1. Cheats (`LynxCheatDecoder` Region 0 64 KiB unified RAM) + SaveState/Rewind round-trip.
    let launch = MachineLaunchConfig::new(SystemId::Lynx, None);
    let mut machine = factory.create(&launch).unwrap();
    mount_launch_assets(&mut *machine, &launch).unwrap();
    let cheats = parse_cheat_specs(SystemId::Lynx, &[String::from("0250:77")]).unwrap();
    let run_rep = run_machine(
        &mut *machine,
        &RunArgs {
            system: Some(String::from("lynx")),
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
        .read_memory(0, 0x0250, &mut check_byte);
    assert_eq!(
        check_byte[0], 0x77,
        "Atari Lynx RAM cheat must write $77 at $0250"
    );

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

    // 2. GDB RSP wire session & REPL for WDC 65SC02.
    let mut dbg_machine = LynxMachine::new();
    let mut wire_in = Vec::new();
    for cmd in [
        b"qSupported".as_slice(),
        b"qfThreadInfo".as_slice(),
        b"qXfer:features:read:target.xml:0,4096".as_slice(),
        b"g".as_slice(),
        b"s".as_slice(),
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
        Cursor::new("cpu\nregs\ns 1\nq\n"),
        &mut repl_out,
    )
    .unwrap();
    let repl_str = String::from_utf8(repl_out).unwrap();
    assert!(repl_str.contains("WDC 65SC02 (Atari Lynx)"));

    // 3. Full 4-panel TUI rendering + Kitty/Sixel encoders + live TATE rotation (`160x102` -> `102x160`).
    let mut app = TuiApp::new(
        Box::new(dbg_machine),
        String::from("lynx-synthetic-smoke.lnx"),
        GraphicsProtocol::HalfBlock,
        false,
        CheatEngine::new(),
    )
    .unwrap();
    for _ in 0..3 {
        app.step_frame().unwrap();
    }
    let screen = render_tui_screen(&app);
    assert!(screen.contains("WDC 65SC02 (Lynx)"));
    assert!(screen.contains("Atari Lynx Suzy SCB / Mikey LCD / Stereo"));
    assert!(screen.contains("SUZY:"));
    assert!(screen.contains("LCD :"));
    assert!(screen.contains("AUD :"));

    let img = app.composite_viewport_rgba().unwrap().unwrap();
    assert_eq!((img.width, img.height), (160, 102));
    assert!(
        encode_kitty_rgba(&img.pixels, img.width, img.height, 40, 20, true).starts_with("\x1b_G")
    );
    let sixel = encode_sixel_rgba(&img.pixels, img.width, img.height);
    assert!(sixel.starts_with("\x1bP") && sixel.ends_with("\x1b\\"));

    app.handle_key(KeyEvent::from(KeyCode::F(6))).unwrap();
    assert!(app.lynx_is_vertical);
    app.step_frame().unwrap();
    let img_tate = app.composite_viewport_rgba().unwrap().unwrap();
    assert_eq!((img_tate.width, img_tate.height), (102, 160));

    let _ = fs::remove_dir_all(&dir);
}
