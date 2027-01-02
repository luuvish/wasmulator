// SPDX-License-Identifier: MIT
//! End-to-end integration tests wiring `wasmulator-cli` against the real `wasmulator-atari` core:
//! - `.a26`/`.a78`/`.hsc` media auto-detection without `--system`
//! - Headless `run` across both Atari 2600 (6507 + TIA `160x228` NTSC / `160x256` PAL + phosphor)
//!   and Atari 7800 (6502C SALLY + MARIA `160x240`/`320x240` + artifact colors + cartridge POKEY
//!   `$4000`/`$0450` + High Score Cart 4 KiB NVRAM + SaveKey 32 KiB EEPROM + optional BYO `a7800-bios`)
//! - `test-suite` (`tests/suites/atari.toml`: all 5 required clean-room smoke cases + `[determinism]`
//!   SaveState split-run & Dirty-Page Rewind round-trip via `tests/movies/atari-smoke.wmov.jsonl`
//!   = 7/7 required PASS offline)
//! - `bench` synthetic smoke fallback (both `atari2600` & `atari7800`) + JSON report
//! - `cheats` (`AtariCheatDecoder` RIOT/7800 RAM), `debug --gdb` (`m6502` RSP wire session + REPL),
//!   and `tui` (4 panels, Kitty/Sixel/Half-Block, `F6`/`F11`/`F12`/`B` hotkeys).

#![cfg(feature = "sys-atari")]

use std::fs;
use std::io::Cursor;
use std::path::PathBuf;

use crossterm::event::{KeyCode, KeyEvent};
use ratatui::backend::TestBackend;
use ratatui::Terminal;
use wasmulator_atari::{
    build_smoke_rom, firmware_sizes, system_flags as atari_system_flags, AtariConfig, AtariMachine,
    AtariModel, AtariSmokeScenario,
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
    let dir =
        std::env::temp_dir().join(format!("wasmulator-atari-e2e-{tag}-{}", std::process::id()));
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
fn atari_autodetects_a26_and_a78_runs_2600_7800_pokey_hsc_savekey_trace_audio_and_byo_bios() {
    let dir = temp_test_dir("run-media");
    let factory = DefaultMachineFactory;

    // 1. `.a26` auto-detection WITHOUT `--system` -> Atari 2600 NTSC PNG, 48 kHz WAV, 6507 trace.
    let a26_path = dir.join("tia_beam.a26");
    fs::write(
        &a26_path,
        build_smoke_rom(AtariSmokeScenario::A2600NtscTiaHmoveVdel),
    )
    .unwrap();
    let png_2600 = dir.join("atari-2600.png");
    let wav_2600 = dir.join("atari-2600.wav");
    let trace_2600 = dir.join("atari-2600-trace.jsonl");

    let rep_2600 = execute_run(
        &RunArgs {
            system: None,
            media: vec![a26_path.to_string_lossy().into_owned()],
            region: Some(String::from("ntsc")),
            atari_phosphor_blend: Some(true),
            atari_controller: Some(String::from("joystick")),
            frames: Some(15),
            dump_frame: Some(png_2600.clone()),
            dump_audio: Some(wav_2600.clone()),
            dump_trace: Some(trace_2600.clone()),
            ..Default::default()
        },
        &factory,
    )
    .unwrap();
    assert_eq!(rep_2600.system, SystemId::Atari);
    assert_eq!(rep_2600.frames_executed, 15);
    assert!(rep_2600.total_cycles > 0);
    assert!(rep_2600.trace_records_written > 0);
    assert_ne!(rep_2600.final_frame_hash.unwrap_or(0), 0);

    let img_2600 = read_rgba_png(&png_2600).unwrap();
    assert_eq!(img_2600.width, 160);
    assert!(img_2600.height >= 192 && img_2600.height <= 228);
    let wav = read_wav(&wav_2600).unwrap();
    assert_eq!(wav.sample_rate_hz, 48_000);
    assert_eq!(wav.channels, 2);
    assert!(!wav.samples.is_empty());

    let trace_text = fs::read_to_string(&trace_2600).unwrap();
    let parsed_trace = parse_trace_text(&trace_text).unwrap();
    assert!(!parsed_trace.is_empty());
    let first_line = trace_text.lines().next().unwrap();
    assert!(first_line.contains("\"a\":"));
    assert!(first_line.contains("\"pc\":"));

    // 2. `.a78` auto-detection WITHOUT `--system` -> Atari 7800 320x240 artifact + POKEY + HSC + SaveKey + BYO BIOS.
    let a78_path = dir.join("maria_320.a78");
    fs::write(
        &a78_path,
        build_smoke_rom(AtariSmokeScenario::A7800NtscMaria320Pokey4000),
    )
    .unwrap();
    let hsc_path = dir.join("scores.hsc");
    let savekey_path = dir.join("savekey.eep");
    let bios_path = dir.join("a7800_ntsc.bin");
    fs::write(&bios_path, vec![0xEAu8; firmware_sizes::A7800_NTSC_BIOS]).unwrap();
    let png_7800 = dir.join("atari-7800.png");

    let rep_7800 = execute_run(
        &RunArgs {
            system: None,
            media: vec![
                a78_path.to_string_lossy().into_owned(),
                hsc_path.to_string_lossy().into_owned(),
            ],
            save: Some(savekey_path.clone()),
            firmware: vec![format!("a7800-bios={}", bios_path.display())],
            atari_model: Some(String::from("atari7800")),
            region: Some(String::from("ntsc")),
            atari_artifact_colors: Some(true),
            atari_controller: Some(String::from("proline")),
            atari_pokey: Some(String::from("4000")),
            atari_hsc: Some(true),
            frames: Some(15),
            dump_frame: Some(png_7800.clone()),
            ..Default::default()
        },
        &factory,
    )
    .unwrap();
    assert_eq!(rep_7800.system, SystemId::Atari);
    assert_eq!(rep_7800.frames_executed, 15);
    assert_ne!(rep_7800.final_frame_hash.unwrap_or(0), 0);

    let img_7800 = read_rgba_png(&png_7800).unwrap();
    assert!(img_7800.width == 160 || img_7800.width == 320);
    assert_eq!(img_7800.height, 240);

    // 3. P21HW-01 / P21HW-08: Save-before-cart `--media` ordering mounting HSC NVRAM (Slot 1)
    //    and SaveKey EEPROM (Slot 2) before the `.a78` cart persists HSC NVRAM cleanly on shutdown.
    let hsc_smoke = dir.join("pal_hsc.a78");
    fs::write(
        &hsc_smoke,
        build_smoke_rom(AtariSmokeScenario::A7800PalPokey0450Hsc),
    )
    .unwrap();
    let order_hsc = dir.join("order_scores.hsc");
    let order_sk = dir.join("order_savekey.eep");
    let rep_order = execute_run(
        &RunArgs {
            system: Some(String::from("atari")),
            media: vec![
                order_hsc.to_string_lossy().into_owned(),
                order_sk.to_string_lossy().into_owned(),
                hsc_smoke.to_string_lossy().into_owned(),
            ],
            atari_model: Some(String::from("auto")),
            region: Some(String::from("pal")),
            atari_hsc: Some(true),
            frames: Some(20),
            ..Default::default()
        },
        &factory,
    )
    .unwrap();
    assert_eq!(rep_order.system, SystemId::Atari);
    let hsc_bytes = fs::read(&order_hsc).unwrap();
    assert_eq!(
        hsc_bytes.len(),
        4096,
        "Atari 7800 HSC NVRAM must flush exact 4 KiB on shutdown"
    );
    assert_ne!(
        hsc_bytes[0], 0xFF,
        "Atari 7800 PAL HSC smoke ROM must persist non-blank score byte at $1000"
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn atari_test_suite_manifest_passes_all_7_required_and_determinism_offline() {
    let dir = temp_test_dir("test-suite");
    let manifest_path = repo_root().join("tests/suites/atari.toml");
    let json_out = dir.join("atari-suite-report.json");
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

    assert_eq!(report.system, "atari");
    assert!(
        report.all_required_passed(),
        "expected all 7 required Atari suite cases + determinism to pass: {:#?}",
        report.outcomes
    );
    assert_eq!(report.passed_required, 7);
    assert_eq!(report.failed_required, 0);

    for expected in [
        "determinism-savestate-split-run",
        "determinism-rewind-round-trip",
        "atari-smoke-2600-ntsc-tia-hmove-vdel-120f",
        "atari-smoke-2600-pal-mappers-dpcplus-paddle-120f",
        "atari-smoke-7800-ntsc-maria-160ab-dli-dma-120f",
        "atari-smoke-7800-ntsc-maria-320abcd-artifact-120f",
        "atari-smoke-7800-pal-pokey-0450-hsc-nvram-180f",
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
fn atari_bench_runs_2600_and_7800_synthetic_smoke_and_writes_json_report() {
    let dir = temp_test_dir("bench");
    let factory = DefaultMachineFactory;
    let json_2600 = dir.join("atari2600-bench.json");
    let json_7800 = dir.join("atari7800-bench.json");

    let rep2600 = execute_bench(
        &BenchArgs {
            system: Some(String::from("atari")),
            profile: Some(String::from("atari2600")),
            frames: 20,
            warmup: 5,
            json_out: Some(json_2600.clone()),
            ..Default::default()
        },
        &factory,
    )
    .unwrap();
    assert_eq!(rep2600.system, "atari");
    assert_eq!(rep2600.media, "atari2600-synthetic-smoke.a26");
    assert!(rep2600.fps > 0.0);
    assert_ne!(rep2600.final_frame_hash, "0000000000000000");
    assert!(json_2600.is_file());

    let rep7800 = execute_bench(
        &BenchArgs {
            system: Some(String::from("atari")),
            profile: Some(String::from("atari7800")),
            frames: 20,
            warmup: 5,
            json_out: Some(json_7800.clone()),
            ..Default::default()
        },
        &factory,
    )
    .unwrap();
    assert_eq!(rep7800.system, "atari");
    assert_eq!(rep7800.media, "atari7800-synthetic-smoke.a78");
    assert!(rep7800.fps > 0.0);
    assert_ne!(rep7800.final_frame_hash, "0000000000000000");
    assert!(json_7800.is_file());

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn atari_savestate_rewind_cheats_gdb_and_tui_end_to_end() {
    let dir = temp_test_dir("full-stack");
    let factory = DefaultMachineFactory;

    // 1. Cheats (`AtariCheatDecoder` 7800 Work RAM Region 0) + SaveState/Rewind round-trip.
    let mut launch = MachineLaunchConfig::new(SystemId::Atari, None);
    launch.atari_model = Some(String::from("atari7800"));
    let mut machine = factory.create(&launch).unwrap();
    mount_launch_assets(&mut *machine, &launch).unwrap();
    let cheats = parse_cheat_specs(SystemId::Atari, &[String::from("1820:A5")]).unwrap();
    let run_rep = run_machine(
        &mut *machine,
        &RunArgs {
            system: Some(String::from("atari")),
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
        .read_memory(0, 0x1820, &mut check_byte);
    assert_eq!(
        check_byte[0], 0xA5,
        "Atari 7800 Work RAM cheat must write $A5 at $1820"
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

    // 2. GDB RSP wire session & REPL for both 6507 (2600) and 6502C SALLY (7800).
    for model in [AtariModel::Atari2600, AtariModel::Atari7800] {
        let mut dbg_machine = AtariMachine::with_config(AtariConfig {
            model,
            ..Default::default()
        });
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
                packets.push(
                    String::from_utf8(parse_rsp_packet(&wire_out[pos..end]).unwrap()).unwrap(),
                );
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
        assert!(repl_str.contains("MOS 6507 / 6502C SALLY"));
    }

    // 3. Full 4-panel TUI rendering + Kitty/Sixel encoders + live hotkeys & TV switch.
    let mut app = TuiApp::new(
        Box::new(AtariMachine::with_config(AtariConfig {
            model: AtariModel::Atari7800,
            ..Default::default()
        })),
        String::from("atari7800-synthetic-smoke.a78"),
        GraphicsProtocol::HalfBlock,
        false,
        CheatEngine::new(),
    )
    .unwrap();
    for _ in 0..3 {
        app.step_frame().unwrap();
    }
    let screen = render_tui_screen(&app);
    assert!(screen.contains("6502C SALLY (7800)"));
    assert!(screen.contains("Atari 7800 MARIA / RIOT / POKEY"));
    assert!(screen.contains("VID :"));
    assert!(screen.contains("AUD :"));
    assert!(screen.contains("I/O :"));

    let img = app.composite_viewport_rgba().unwrap().unwrap();
    assert!(img.width == 160 || img.width == 320);
    assert_eq!(img.height, 240);
    assert!(
        encode_kitty_rgba(&img.pixels, img.width, img.height, 40, 20, true).starts_with("\x1b_G")
    );
    let sixel = encode_sixel_rgba(&img.pixels, img.width, img.height);
    assert!(sixel.starts_with("\x1bP") && sixel.ends_with("\x1b\\"));

    app.handle_key(KeyEvent::from(KeyCode::F(11))).unwrap();
    assert!(app.atari_phosphor_blend);
    app.handle_key(KeyEvent::from(KeyCode::F(12))).unwrap();
    assert!(app.atari_artifact_colors);
    app.handle_key(KeyEvent::from(KeyCode::Char('B'))).unwrap();
    app.step_frame().unwrap();
    assert_ne!(
        app.current_input.system_flags & atari_system_flags::BW_MODE,
        0
    );

    let _ = fs::remove_dir_all(&dir);
}
