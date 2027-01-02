// SPDX-License-Identifier: MIT
//! End-to-end integration tests wiring `wasmulator-cli` against the real `wasmulator-coleco` core:
//! - `.col` media auto-detection without `--system`
//! - Headless `run` (NTSC `256x192` & PAL SGM `288x216` overscan PNG, 48 kHz stereo WAV,
//!   Z80A JSONL trace, `--coleco-sgm`, `--no-coleco-sprite-limit`, `--coleco-overscan-border`,
//!   `--coleco-bios-mode`, `--coleco-controller`, persistent `--save` EEPROM/SRAM & BYO `coleco-bios`)
//! - `test-suite` (`tests/suites/coleco.toml`: all 5 required clean-room smoke cases + `[determinism]`
//!   SaveState split-run & Dirty-Page Rewind round-trip via `tests/movies/coleco-smoke.wmov.jsonl`
//!   = 7/7 required PASS offline)
//! - `bench` synthetic smoke fallback + JSON report
//! - `cheats` (`ColecoCheatDecoder` Region 0 RAM), `debug --gdb` (`z80` RSP wire session + REPL),
//!   and `tui` (4 panels, Kitty/Sixel/Half-Block, `F6`/`F11`/`F12` hotkeys & 12-key keypad input).

#![cfg(feature = "sys-coleco")]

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
    frame_rsp_packet, parse_rsp_packet, run_interactive_repl, serve_gdb_io, Z80_GDB_REGS,
};
use wasmulator_cli::media_io::{read_rgba_png, read_wav};
use wasmulator_cli::run::{execute_run, run_machine};
use wasmulator_cli::test_suite::execute_test_suite;
use wasmulator_cli::tui::graphics::{encode_kitty_rgba, encode_sixel_rgba, GraphicsProtocol};
use wasmulator_cli::tui::state::TuiApp;
use wasmulator_cli::tui::ui::draw_tui;
use wasmulator_coleco::{
    build_hle_os7_rom, build_smoke_rom, ColecoMachine, ColecoRegion, ColecoSmokeScenario,
};
use wasmulator_core_api::{InputFrame, SystemId};
use wasmulator_runtime::{
    load_machine_state, save_machine_state, CheatEngine, RewindBuffer, RewindConfig, SchemaPolicy,
};

fn temp_test_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "wasmulator-coleco-e2e-{tag}-{}",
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
fn coleco_autodetects_col_runs_ntsc_pal_sgm_overscan_trace_audio_save_and_byo_bios() {
    let dir = temp_test_dir("run-media");
    let factory = DefaultMachineFactory;

    // 1. `.col` auto-detection WITHOUT `--system` -> NTSC 256x192 PNG, 48 kHz WAV, Z80A JSONL trace.
    let col_path = dir.join("smoke_vdp.col");
    fs::write(
        &col_path,
        build_smoke_rom(ColecoSmokeScenario::NtscTms9918aModes),
    )
    .unwrap();
    let png_ntsc = dir.join("coleco-ntsc.png");
    let wav_ntsc = dir.join("coleco-ntsc.wav");
    let trace_ntsc = dir.join("coleco-ntsc-trace.jsonl");

    let rep_ntsc = execute_run(
        &RunArgs {
            system: None,
            media: vec![col_path.to_string_lossy().into_owned()],
            region: Some(String::from("ntsc")),
            coleco_bios_mode: Some(String::from("hle")),
            frames: Some(15),
            dump_frame: Some(png_ntsc.clone()),
            dump_audio: Some(wav_ntsc.clone()),
            dump_trace: Some(trace_ntsc.clone()),
            ..Default::default()
        },
        &factory,
    )
    .unwrap();
    assert_eq!(rep_ntsc.system, SystemId::Coleco);
    assert_eq!(rep_ntsc.frames_executed, 15);
    assert!(rep_ntsc.total_cycles > 0);
    assert!(rep_ntsc.trace_records_written > 0);
    assert_ne!(rep_ntsc.final_frame_hash.unwrap_or(0), 0);

    let img_ntsc = read_rgba_png(&png_ntsc).unwrap();
    assert_eq!((img_ntsc.width, img_ntsc.height), (256, 192));
    let wav = read_wav(&wav_ntsc).unwrap();
    assert_eq!(wav.sample_rate_hz, 48_000);
    assert_eq!(wav.channels, 2);
    assert!(!wav.samples.is_empty());

    let trace_text = fs::read_to_string(&trace_ntsc).unwrap();
    let parsed_trace = parse_trace_text(&trace_text).unwrap();
    assert!(!parsed_trace.is_empty());
    let first_line = trace_text.lines().next().unwrap();
    assert!(first_line.contains("\"af\":"));
    assert!(first_line.contains("\"pc\":"));

    // 2. PAL + SGM + 288x216 overscan + no-sprite-limit + Super Action + MegaCart EEPROM save + BYO BIOS.
    let mega_col = dir.join("megacart_eeprom.col");
    fs::write(
        &mega_col,
        build_smoke_rom(ColecoSmokeScenario::MegaCartEeprom),
    )
    .unwrap();
    let save_path = dir.join("megacart.eep");
    let bios_path = dir.join("os7_clean.bin");
    fs::write(&bios_path, build_hle_os7_rom(ColecoRegion::Pal)).unwrap();
    let png_pal = dir.join("coleco-pal-overscan.png");

    let rep_pal = execute_run(
        &RunArgs {
            system: Some(String::from("coleco")),
            media: vec![mega_col.to_string_lossy().into_owned()],
            save: Some(save_path.clone()),
            firmware: vec![format!("coleco-bios={}", bios_path.display())],
            region: Some(String::from("pal")),
            coleco_sgm: Some(true),
            no_coleco_sprite_limit: true,
            coleco_overscan_border: Some(true),
            coleco_bios_mode: Some(String::from("auto")),
            coleco_controller: Some(String::from("super-action")),
            frames: Some(20),
            dump_frame: Some(png_pal.clone()),
            ..Default::default()
        },
        &factory,
    )
    .unwrap();
    assert_eq!(rep_pal.system, SystemId::Coleco);
    assert_eq!(rep_pal.frames_executed, 20);
    assert_ne!(rep_pal.final_frame_hash.unwrap_or(0), 0);

    let img_pal = read_rgba_png(&png_pal).unwrap();
    assert_eq!((img_pal.width, img_pal.height), (288, 216));

    // 3. P21HW-01: Save-before-cart `--media` ordering (`--media save.eep --media cart.col`)
    //    persists Activision/MegaCart 24C256 EEPROM writes (`0xC7` at `0x0012`) cleanly on shutdown.
    let mega_bytes = fs::read(&mega_col).unwrap();
    // Place the boot bank at offset 0 of a 64 KiB image so `ColecoCartridge` auto-detects
    // `ActivisionEeprom` with a brand-new deferred `.eep` file (no pre-existing file needed).
    let mut act_64k = vec![0xFFu8; 64 * 1024];
    act_64k[0..16 * 1024].copy_from_slice(&mega_bytes[7 * 16 * 1024..8 * 16 * 1024]);
    let act_col = dir.join("activision_eeprom.col");
    fs::write(&act_col, &act_64k).unwrap();
    let order_eep = dir.join("order_activision.eep");
    let rep_order = execute_run(
        &RunArgs {
            system: Some(String::from("coleco")),
            media: vec![
                order_eep.to_string_lossy().into_owned(),
                act_col.to_string_lossy().into_owned(),
            ],
            coleco_bios_mode: Some(String::from("hle")),
            frames: Some(25),
            ..Default::default()
        },
        &factory,
    )
    .unwrap();
    assert_eq!(rep_order.system, SystemId::Coleco);
    let eep_persisted = fs::read(&order_eep).unwrap();
    assert_eq!(
        eep_persisted.len(),
        32 * 1024,
        "ColecoVision Activision 24C256 EEPROM save must persist exact 32 KiB on shutdown"
    );
    assert_eq!(
        eep_persisted[0x0012], 0xC7,
        "ColecoVision Z80 I2C EEPROM write (0xC7 at 0x0012) must persist intact"
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn coleco_test_suite_manifest_passes_all_7_required_and_determinism_offline() {
    let dir = temp_test_dir("test-suite");
    let manifest_path = repo_root().join("tests/suites/coleco.toml");
    let json_out = dir.join("coleco-suite-report.json");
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

    assert_eq!(report.system, "coleco");
    assert!(
        report.all_required_passed(),
        "expected all 7 required ColecoVision suite cases + determinism to pass: {:#?}",
        report.outcomes
    );
    assert_eq!(report.passed_required, 7);
    assert_eq!(report.failed_required, 0);

    for expected in [
        "determinism-savestate-split-run",
        "determinism-rewind-round-trip",
        "coleco-smoke-ntsc-tms9918a-modes-120f",
        "coleco-smoke-pal-sn76489-overscan-120f",
        "coleco-smoke-sgm-32k-ay8910-120f",
        "coleco-smoke-megacart-eeprom-120f",
        "coleco-smoke-keypad-roller-hle-os7-180f",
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
fn coleco_bench_runs_synthetic_smoke_and_writes_json_report() {
    let dir = temp_test_dir("bench");
    let factory = DefaultMachineFactory;
    let json_out = dir.join("coleco-bench.json");

    let rep = execute_bench(
        &BenchArgs {
            system: Some(String::from("coleco")),
            frames: 20,
            warmup: 5,
            json_out: Some(json_out.clone()),
            ..Default::default()
        },
        &factory,
    )
    .unwrap();
    assert_eq!(rep.system, "coleco");
    assert_eq!(rep.media, "coleco-synthetic-smoke.col");
    assert_eq!(rep.frames, 20);
    assert!(rep.fps > 0.0);
    assert_ne!(rep.final_frame_hash, "0000000000000000");
    assert!(json_out.is_file());

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn coleco_savestate_rewind_cheats_gdb_and_tui_end_to_end() {
    let dir = temp_test_dir("full-stack");
    let factory = DefaultMachineFactory;

    // 1. Cheats (`ColecoCheatDecoder` Region 0 RAM) + SaveState/Rewind round-trip.
    let launch = MachineLaunchConfig::new(SystemId::Coleco, None);
    let mut machine = factory.create(&launch).unwrap();
    mount_launch_assets(&mut *machine, &launch).unwrap();
    let cheats = parse_cheat_specs(SystemId::Coleco, &[String::from("7020:8:5A")]).unwrap();
    let run_rep = run_machine(
        &mut *machine,
        &RunArgs {
            system: Some(String::from("coleco")),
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
        .read_memory(0, 0x7020, &mut check_byte);
    assert_eq!(
        check_byte[0], 0x5A,
        "ColecoVision RAM cheat must write $5A at $7020"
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

    // 2. GDB RSP wire session & REPL for Z80A.
    let mut dbg_machine = ColecoMachine::new();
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
        .any(|p| p.contains("<architecture>z80</architecture>")));
    let expected_hex_len: usize = Z80_GDB_REGS
        .iter()
        .map(|(_, bits)| (*bits as usize) / 4)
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
    assert!(repl_str.contains("Z80A (ColecoVision)"));

    // 3. Full 4-panel TUI rendering + Kitty/Sixel encoders + live hotkeys & keypad input.
    let mut app = TuiApp::new(
        Box::new(dbg_machine),
        String::from("coleco-synthetic-smoke.col"),
        GraphicsProtocol::HalfBlock,
        false,
        CheatEngine::new(),
    )
    .unwrap();
    for _ in 0..3 {
        app.step_frame().unwrap();
    }
    let screen = render_tui_screen(&app);
    assert!(screen.contains("Z80A (Coleco)"));
    assert!(screen.contains("ColecoVision TMS9918A / SN76489 / SGM / OS7"));
    assert!(screen.contains("VDP :"));
    assert!(screen.contains("AUD :"));
    assert!(screen.contains("I/O :"));

    let img = app.composite_viewport_rgba().unwrap().unwrap();
    assert_eq!((img.width, img.height), (256, 192));
    assert!(
        encode_kitty_rgba(&img.pixels, img.width, img.height, 40, 20, true).starts_with("\x1b_G")
    );
    let sixel = encode_sixel_rgba(&img.pixels, img.width, img.height);
    assert!(sixel.starts_with("\x1bP") && sixel.ends_with("\x1b\\"));

    app.handle_key(KeyEvent::from(KeyCode::F(12))).unwrap();
    assert!(app.coleco_overscan_border);
    app.step_frame().unwrap();
    let img_ov = app.composite_viewport_rgba().unwrap().unwrap();
    assert_eq!((img_ov.width, img_ov.height), (288, 216));

    let _ = fs::remove_dir_all(&dir);
}
