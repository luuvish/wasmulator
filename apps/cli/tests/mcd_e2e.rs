// SPDX-License-Identifier: MIT
//! End-to-end integration tests wiring `wasmulator-cli` against the real `wasmulator-mcd` core:
//! - Header-aware `.cue` auto-detection without `--system`, `.m3u` multi-disc playlists, plus
//!   built-in clean-room HLE CD boot stub (`_CDBIOS`/`_CDBOOT`/`_BURAM`)
//! - Headless `run` (US NTSC / JP NTSC / EU PAL 50 Hz PNG, 48 kHz RF5C164+CD-DA+YM2612+PSG WAV,
//!   M68k JSONL trace, `--mcd-pad-mode`, `--mcd-deinterlace`, `--mcd-composite-blend`,
//!   `--mcd-bram-cart`, Internal 8 KiB `.brm` & Cart 128 KiB `.crm` BRAM persistence + reload,
//!   and BYO 128 KiB `mcd-bios-us` mount)
//! - `test-suite` (`tests/suites/mcd.toml`: all 5 required clean-room cases + `[determinism]`
//!   SaveState split-run & Dirty-Page Rewind round-trip via `tests/movies/mcd-smoke.wmov.jsonl`
//!   = 7/7 required PASS offline)
//! - `bench`, `movie` (WMOV v2), `compare`, `cheats` (`McdActionReplayDecoder` Main WRAM,
//!   PRG-RAM, Word RAM), Triple-CPU `debug --gdb` (`Hg1` Main 68k, `Hg2` Sub 68k, `Hg3` Z80 +
//!   REPL), and `tui` (4 panels, Kitty/Sixel/Half-Block, `F3` 3-CPU switch, `F6` 3B/6B pad,
//!   `F11` Bob/Weave, `F12` Composite Blend, SaveState & Rewind).

#![cfg(feature = "sys-mcd")]

use std::fs;
use std::io::Cursor;
use std::path::PathBuf;

use crossterm::event::{KeyCode, KeyEvent};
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
    mount_launch_assets, parse_cheat_specs, DefaultMachineFactory, MachineFactory,
    MachineLaunchConfig,
};
use wasmulator_cli::gdb::{
    frame_rsp_packet, parse_rsp_packet, run_interactive_repl, serve_gdb_io, M68K_GDB_REGS,
    Z80_GDB_REGS,
};
use wasmulator_cli::media_io::{read_rgba_png, read_wav};
use wasmulator_cli::movie_cmd::convert_movie;
use wasmulator_cli::run::{execute_run, load_movie_file, run_machine};
use wasmulator_cli::test_suite::execute_test_suite;
use wasmulator_cli::tui::graphics::{encode_kitty_rgba, encode_sixel_rgba, GraphicsProtocol};
use wasmulator_cli::tui::state::TuiApp;
use wasmulator_cli::tui::ui::draw_tui;
use wasmulator_core_api::SystemId;
use wasmulator_mcd::{
    build_hle_main_boot_rom, is_bram_formatted, McdMachine, McdPadMode, McdSmokeCase,
    SyntheticMcdDisc, MCD_BRAM_CART_BYTES, MCD_BRAM_INTERNAL_BYTES, MCD_IP_LOAD_ADDR,
};
use wasmulator_runtime::{CheatEngine, WmovMovie};

fn temp_test_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("wasmulator-mcd-e2e-{tag}-{}", std::process::id()));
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
fn mcd_autodetects_cue_runs_regions_bram_persistence_m3u_and_byo_bios() {
    let dir = temp_test_dir("run-media");
    let factory = DefaultMachineFactory;

    // 1. Write synthetic Mega-CD `.cue` + `.bin` and run WITHOUT `--system` (auto-detect!).
    let mut disc = SyntheticMcdDisc::for_case(McdSmokeCase::BramInternalCartPersistence);
    let (cue_text, bin_bytes) = disc.to_cue_and_bin("mcd_smoke.bin");
    let bin_path = dir.join("mcd_smoke.bin");
    let cue_path = dir.join("mcd_smoke.cue");
    fs::write(&bin_path, &bin_bytes).unwrap();
    fs::write(&cue_path, &cue_text).unwrap();

    let png_path = dir.join("mcd-us.png");
    let wav_path = dir.join("mcd-us.wav");
    let trace_path = dir.join("mcd-us.jsonl");
    let bram_int_path = dir.join("mcd_internal.brm");
    let bram_cart_path = dir.join("mcd_cart.crm");

    let rep = execute_run(
        &RunArgs {
            system: None,
            media: vec![
                cue_path.to_string_lossy().into_owned(),
                format!("2={}", bram_cart_path.display()),
            ],
            save: Some(bram_int_path.clone()),
            region: Some(String::from("us")),
            mcd_pad_mode: Some(String::from("6-button")),
            mcd_deinterlace: Some(String::from("weave")),
            mcd_bram_cart: Some(true),
            frames: Some(24),
            dump_frame: Some(png_path.clone()),
            dump_audio: Some(wav_path.clone()),
            dump_trace: Some(trace_path.clone()),
            ..Default::default()
        },
        &factory,
    )
    .unwrap();
    assert_eq!(rep.system, SystemId::Mcd);
    assert_eq!(rep.frames_executed, 24);
    assert!(rep.total_cycles > 0);
    assert!(rep.trace_records_written > 0);
    assert_ne!(rep.final_frame_hash.unwrap_or(0), 0);

    let img = read_rgba_png(&png_path).unwrap();
    assert_eq!((img.width, img.height), (320, 224));
    let wav = read_wav(&wav_path).unwrap();
    assert_eq!(wav.sample_rate_hz, 48_000);
    assert_eq!(wav.channels, 2);
    assert!(!wav.samples.is_empty());

    let trace_text = fs::read_to_string(&trace_path).unwrap();
    let parsed_trace = parse_trace_text(&trace_text).unwrap();
    assert!(!parsed_trace.is_empty());
    let first_line = trace_text.lines().next().unwrap();
    assert!(first_line.contains("\"d0\":"));

    // 2. Verify BOTH Internal 8 KiB BRAM (slot 1) and Cart 128 KiB BRAM (slot 2) flushed!
    assert!(bram_int_path.is_file(), "Internal 8 KiB BRAM must flush");
    let int_bytes = fs::read(&bram_int_path).unwrap();
    assert_eq!(int_bytes.len(), MCD_BRAM_INTERNAL_BYTES);
    assert!(
        is_bram_formatted(&int_bytes),
        "Internal BRAM must contain valid formatted Mega-CD filesystem"
    );

    assert!(bram_cart_path.is_file(), "Cart 128 KiB BRAM must flush");
    let cart_bytes = fs::read(&bram_cart_path).unwrap();
    assert_eq!(cart_bytes.len(), MCD_BRAM_CART_BYTES);
    assert!(
        is_bram_formatted(&cart_bytes),
        "Cart BRAM must contain valid formatted Mega-CD filesystem"
    );

    // Reload both BRAM files into a fresh machine and verify persistence.
    let mut reload_cfg = MachineLaunchConfig::new(SystemId::Mcd, Some(cue_path.clone()));
    reload_cfg.extra_media_slots = vec![(1, bram_int_path), (2, bram_cart_path)];
    let mut reloaded = factory.create(&reload_cfg).unwrap();
    mount_launch_assets(&mut *reloaded, &reload_cfg).unwrap();
    let mcd = reloaded.as_any().downcast_ref::<McdMachine>().unwrap();
    assert!(is_bram_formatted(mcd.expansion().bram.internal.as_slice()));
    assert!(is_bram_formatted(mcd.expansion().bram.cart.as_slice()));

    // 3. Verify EU PAL (50 Hz), JP 3-button, `.m3u` playlist, and BYO `mcd-bios-us`.
    let m3u_path = dir.join("mcd_playlist.m3u");
    fs::write(&m3u_path, "mcd_smoke.cue\n").unwrap();
    let bios_path = dir.join("mcd_us_bios.bin");
    fs::write(
        &bios_path,
        build_hle_main_boot_rom(MCD_IP_LOAD_ADDR).as_slice(),
    )
    .unwrap();

    let rep_eu = execute_run(
        &RunArgs {
            system: Some(String::from("mcd")),
            media: vec![m3u_path.to_string_lossy().into_owned()],
            firmware: vec![format!("mcd-bios-us={}", bios_path.display())],
            region: Some(String::from("eu")),
            mcd_pad_mode: Some(String::from("3-button")),
            mcd_deinterlace: Some(String::from("bob")),
            mcd_composite_blend: Some(true),
            no_mcd_bram_cart: true,
            frames: Some(10),
            ..Default::default()
        },
        &factory,
    )
    .unwrap();
    assert_eq!(rep_eu.system, SystemId::Mcd);
    assert_eq!(rep_eu.frames_executed, 10);
    assert_ne!(rep_eu.final_frame_hash.unwrap_or(0), 0);

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn mcd_test_suite_manifest_passes_all_7_required_and_determinism_offline() {
    let dir = temp_test_dir("test-suite");
    let manifest_path = repo_root().join("tests/suites/mcd.toml");
    let json_out = dir.join("mcd-suite-report.json");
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

    assert_eq!(report.system, "mcd");
    assert!(
        report.all_required_passed(),
        "expected all 7 required Mega-CD suite cases + determinism to pass: {:#?}",
        report.outcomes
    );
    assert_eq!(report.passed_required, 7);
    assert_eq!(report.failed_required, 0);

    for expected in [
        "determinism-savestate-split-run",
        "determinism-rewind-round-trip",
        "mcd-smoke-us-ntsc-asic-2m-6button-120f",
        "mcd-smoke-jp-ntsc-3button-120f",
        "mcd-smoke-eu-pal-50hz-120f",
        "mcd-smoke-1m-cell-remap-cdc-dma-180f",
        "mcd-smoke-bram-internal-cart-persistence-120f",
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
fn mcd_bench_runs_synthetic_smoke_with_json_output() {
    let dir = temp_test_dir("bench");
    let factory = DefaultMachineFactory;
    let json_path = dir.join("mcd-bench.json");

    let rep = execute_bench(
        &BenchArgs {
            system: Some(String::from("mcd")),
            frames: 15,
            warmup: 3,
            json_out: Some(json_path.clone()),
            ..Default::default()
        },
        &factory,
    )
    .unwrap();
    assert_eq!(rep.system, "mcd");
    assert_eq!(rep.media, "mcd-synthetic-smoke.cue");
    assert_eq!(rep.frames, 15);
    assert!(rep.fps > 0.0);
    assert!(rep.realtime_multiplier > 0.0);
    assert_ne!(rep.final_frame_hash, "0000000000000000");
    assert!(json_path.is_file());

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn mcd_cheats_movie_compare_triple_cpu_gdb_and_tui_end_to_end() {
    let dir = temp_test_dir("full-stack");
    let factory = DefaultMachineFactory;

    // 1. Cheats (`McdActionReplayDecoder`: Main WRAM FFxxxx, PRG-RAM 02xxxx, Word RAM 20xxxx).
    let launch = MachineLaunchConfig::new(SystemId::Mcd, None);
    let mut machine = factory.create(&launch).unwrap();
    mount_launch_assets(&mut *machine, &launch).unwrap();
    let cheats = parse_cheat_specs(
        SystemId::Mcd,
        &[String::from("FF0200:0042"), String::from("200100:0077")],
    )
    .unwrap();
    run_machine(
        &mut *machine,
        &RunArgs {
            system: Some(String::from("mcd")),
            frames: Some(4),
            ..Default::default()
        },
        &cheats,
    )
    .unwrap();
    let insp = machine.inspector().expect("MCD inspector");
    let mut wram_probe = [0u8; 2];
    insp.read_memory(0, 0x0200, &mut wram_probe);
    assert_eq!(u16::from_be_bytes(wram_probe), 0x0042);
    let mut word_probe = [0u8; 2];
    insp.read_memory(2, 0x0100, &mut word_probe);
    assert_eq!(u16::from_be_bytes(word_probe), 0x0077);

    // 2. Movie conversion & oracle `compare`.
    let smoke_jsonl = repo_root().join("tests/movies/mcd-smoke.wmov.jsonl");
    let wmov_bin = dir.join("mcd-smoke.wmov");
    let wmov_rt = dir.join("mcd-smoke-rt.wmov.jsonl");
    convert_movie(MovieAction::Import, &smoke_jsonl, &wmov_bin).unwrap();
    convert_movie(MovieAction::Export, &wmov_bin, &wmov_rt).unwrap();
    let loaded_mov: WmovMovie = load_movie_file(&wmov_rt).unwrap();
    assert_eq!(loaded_mov.header.system_id, SystemId::Mcd);
    assert!(loaded_mov.total_frames() >= 60);

    let png_a = dir.join("a.png");
    let png_b = dir.join("b.png");
    let wav_a = dir.join("a.wav");
    let wav_b = dir.join("b.wav");
    let tr_a = dir.join("a.jsonl");
    let tr_b = dir.join("b.jsonl");
    for (p, w, t) in [(&png_a, &wav_a, &tr_a), (&png_b, &wav_b, &tr_b)] {
        execute_run(
            &RunArgs {
                system: Some(String::from("mcd")),
                frames: Some(4),
                dump_frame: Some(p.clone()),
                dump_audio: Some(w.clone()),
                dump_trace: Some(t.clone()),
                ..Default::default()
            },
            &factory,
        )
        .unwrap();
    }
    let fa = read_rgba_png(&png_a).unwrap();
    let fb = read_rgba_png(&png_b).unwrap();
    assert!(
        compare_frames(&fa, &fb, &FrameCompareConfig::default())
            .unwrap()
            .passed
    );
    let aa = read_wav(&wav_a).unwrap();
    let ab = read_wav(&wav_b).unwrap();
    assert!(
        compare_audio(&aa, &ab, &AudioCompareConfig::default())
            .unwrap()
            .passed
    );
    let ta = parse_trace_text(&fs::read_to_string(&tr_a).unwrap()).unwrap();
    let tb = parse_trace_text(&fs::read_to_string(&tr_b).unwrap()).unwrap();
    assert!(compare_traces(&ta, &tb, &TraceCompareConfig::default()).passed);
    let cmp_json = execute_compare(&CompareArgs {
        mode: CompareMode::Frame,
        actual: png_a,
        oracle: png_b,
        tolerance: None,
        diff_out: None,
        json: true,
    })
    .unwrap();
    let parsed_cmp: serde_json::Value = serde_json::from_str(&cmp_json).unwrap();
    assert_eq!(
        parsed_cmp.get("passed").and_then(|v| v.as_bool()),
        Some(true)
    );

    // 3. Triple-CPU GDB RSP wire session (`Hg1` Main 68k, `Hg2` Sub 68k, `Hg3` Z80) + REPL.
    let mut gdb_machine = factory.create(&launch).unwrap();
    mount_launch_assets(&mut *gdb_machine, &launch).unwrap();
    let mut wire_in = Vec::new();
    for pkt in [
        b"qfThreadInfo".as_slice(),
        b"Hg1".as_slice(),
        b"qXfer:features:read:target.xml:0,4000".as_slice(),
        b"g".as_slice(),
        b"Hg2".as_slice(),
        b"qXfer:features:read:target.xml:0,4000".as_slice(),
        b"g".as_slice(),
        b"M001200,4:11223344".as_slice(),
        b"m001200,4".as_slice(),
        b"Hg3".as_slice(),
        b"qXfer:features:read:target.xml:0,4000".as_slice(),
        b"g".as_slice(),
        b"M0020,2:cafe".as_slice(),
        b"m0020,2".as_slice(),
        b"D".as_slice(),
    ] {
        wire_in.extend_from_slice(&frame_rsp_packet(pkt));
    }
    let mut wire_out = Vec::new();
    serve_gdb_io(&mut *gdb_machine, &mut Cursor::new(&wire_in), &mut wire_out).unwrap();
    let mut replies = Vec::new();
    let mut pos = 0;
    while pos < wire_out.len() {
        if wire_out[pos] == b'$' {
            let end = wire_out[pos..]
                .iter()
                .position(|&b| b == b'#')
                .map(|o| pos + o + 3)
                .unwrap();
            replies
                .push(String::from_utf8(parse_rsp_packet(&wire_out[pos..end]).unwrap()).unwrap());
            pos = end;
        } else {
            pos += 1;
        }
    }
    assert_eq!(replies[0], "m1,2,3");
    assert!(replies[2].contains("<architecture>m68k</architecture>"));
    assert_eq!(replies[3].len(), M68K_GDB_REGS.len() * 8);
    assert!(replies[5].contains("<architecture>m68k</architecture>"));
    assert_eq!(replies[6].len(), M68K_GDB_REGS.len() * 8);
    assert_eq!(replies[8], "11223344");
    assert!(replies[10].contains("<architecture>z80</architecture>"));
    let expected_z80_hex: usize = Z80_GDB_REGS
        .iter()
        .map(|&(_, bits)| ((bits as usize).max(8)).div_ceil(8) * 2)
        .sum();
    assert_eq!(replies[11].len(), expected_z80_hex);
    assert_eq!(replies[13], "cafe");
    assert_eq!(replies[14], "OK");

    let mut repl_out = Vec::new();
    run_interactive_repl(
        &mut *gdb_machine,
        Cursor::new("cpu main\ncpu sub\ncpu z80\nregs all\nvideo\nq\n"),
        &mut repl_out,
    )
    .unwrap();
    let repl_str = String::from_utf8(repl_out).unwrap();
    assert!(repl_str.contains("Main M68000"));
    assert!(repl_str.contains("Sub M68000"));
    assert!(repl_str.contains("Z80 (Sound)"));

    // 4. TUI: 4 panels, Triple-CPU cycle (`F3`), 3B/6B (`F6`), Bob/Weave (`F11`), Comp (`F12`), Kitty/Sixel.
    let tui_machine = factory.create(&launch).unwrap();
    let mut app = TuiApp::new(
        tui_machine,
        String::from("mcd-synthetic-smoke.cue"),
        GraphicsProtocol::HalfBlock,
        false,
        CheatEngine::new(),
    )
    .unwrap();
    app.step_frame().unwrap();
    app.step_frame().unwrap();
    let screen = render_tui_screen(&app);
    assert!(screen.contains("Mega-CD GateArray"));
    assert!(screen.contains("BRAM:"));

    // Cycle 3 CPUs: 0 (Main 68k) -> 1 (Sub 68k) -> 2 (Z80) -> 0
    assert_eq!(app.selected_cpu_id, 0);
    app.handle_key(KeyEvent::from(KeyCode::F(3))).unwrap();
    assert_eq!(app.selected_cpu_id, 1);
    app.handle_key(KeyEvent::from(KeyCode::F(3))).unwrap();
    assert_eq!(app.selected_cpu_id, 2);
    app.handle_key(KeyEvent::from(KeyCode::F(3))).unwrap();
    assert_eq!(app.selected_cpu_id, 0);

    // Toggle 3B/6B pad (`F6`), Bob/Weave (`F11`), Composite Blend (`F12`)
    assert!(app.mcd_six_button);
    app.handle_key(KeyEvent::from(KeyCode::F(6))).unwrap();
    assert!(!app.mcd_six_button);
    assert_eq!(
        app.machine
            .as_any()
            .downcast_ref::<McdMachine>()
            .unwrap()
            .config()
            .pad_mode,
        McdPadMode::ThreeButton
    );
    app.handle_key(KeyEvent::from(KeyCode::F(11))).unwrap();
    assert!(app.mcd_deinterlace_bob);
    app.handle_key(KeyEvent::from(KeyCode::F(12))).unwrap();
    assert!(app.mcd_composite_blend);

    // SaveState slot 0 & LoadState.
    app.handle_key(KeyEvent::from(KeyCode::F(5))).unwrap();
    app.step_frame().unwrap();
    app.handle_key(KeyEvent::from(KeyCode::F(9))).unwrap();

    let img = app.composite_viewport_rgba().unwrap().unwrap();
    assert!(!encode_kitty_rgba(&img.pixels, img.width, img.height, 40, 20, true).is_empty());
    assert!(!encode_sixel_rgba(&img.pixels, img.width, img.height).is_empty());

    let _ = fs::remove_dir_all(&dir);
}
