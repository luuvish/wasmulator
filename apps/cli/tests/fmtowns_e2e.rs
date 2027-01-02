// SPDX-License-Identifier: MIT
//! End-to-end integration tests wiring `wasmulator-cli` against the real `wasmulator-fmtowns` core:
//! - `.hd0`/`.cmos`, FM Towns `.cue`/`.iso`, and Towns-hinted `.fdi`/`.hdi`/`.d88` media
//!   auto-detection without `--system`, plus built-in clean-room HLE Towns BIOS & embedded `jis-font`
//! - Headless `run` (Dual-layer CRTC + 1024-Sprite PNG, 48 kHz YM2612+RF5C68+CD-DA WAV,
//!   80386DX JSONL trace, `--profile fmtowns16|fmtowns20|fmtowns33`, `--fmtowns-ram-mb`,
//!   `--fmtowns-scanlines off|15khz|31khz`, CoW SCSI HDD + FDD + 8 KiB CMOS persistence + BYO `fmtowns-sys`)
//! - `test-suite` (`tests/suites/fmtowns.toml`: all 5 required clean-room cases + `[determinism]`
//!   SaveState split-run & Dirty-Page Rewind round-trip via `tests/movies/fmtowns-smoke.wmov.jsonl`
//!   = 7/7 required PASS offline)
//! - `bench` (Stage 1 IR & Stage 2B Cranelift native JIT), `movie` (WMOV v2), `compare`,
//!   `cheats` (`FmTownsCheatDecoder` Main RAM), `debug --gdb` (`<architecture>i386</architecture>`
//!   RSP wire session + REPL), and `tui` (4 panels, Kitty/Sixel/Half-Block, `F6` Towns keyboard
//!   capture, `F11` Intl/JIS layout, `F12` scanline cycle, SaveState & Rewind).

#![cfg(feature = "sys-fmtowns")]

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
    compare_audio, compare_frames, compare_traces, execute_compare, parse_trace_text,
    AudioCompareConfig, FrameCompareConfig, TraceCompareConfig,
};
use wasmulator_cli::factory::{
    downcast_fmtowns, mount_launch_assets, parse_cheat_specs, DefaultMachineFactory,
    MachineFactory, MachineLaunchConfig,
};
use wasmulator_cli::gdb::{
    frame_rsp_packet, parse_rsp_packet, run_interactive_repl, serve_gdb_io, I386_GDB_REGS,
};
use wasmulator_cli::media_io::{read_rgba_png, read_wav};
use wasmulator_cli::movie_cmd::convert_movie;
use wasmulator_cli::run::{execute_run, load_movie_file, run_machine};
use wasmulator_cli::test_suite::execute_test_suite;
use wasmulator_cli::tui::graphics::{encode_kitty_rgba, encode_sixel_rgba, GraphicsProtocol};
use wasmulator_cli::tui::state::TuiApp;
use wasmulator_cli::tui::ui::draw_tui;
use wasmulator_core_api::{KeyboardLayout, SystemId};
use wasmulator_fmtowns::{
    build_hle_bios_rom, build_synthetic_cue_and_bin, build_synthetic_floppy_bin,
    build_synthetic_scsi_hdi, FmTownsScanlineMode, FMTOWNS_CMOS_BYTES,
};
use wasmulator_runtime::{CheatEngine, WmovMovie};

fn temp_test_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "wasmulator-fmtowns-e2e-{tag}-{}",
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
fn fmtowns_autodetects_cue_and_hd0_runs_profiles_scanlines_cow_cmos_and_byo_sys() {
    let dir = temp_test_dir("run-media");
    let factory = DefaultMachineFactory;

    // 1. Write synthetic FM Towns `.cue` + `.bin` and verify header-based `.cue` auto-detection.
    let (cue_text, bin_name, bin_bytes) = build_synthetic_cue_and_bin();
    let bin_path = dir.join(&bin_name);
    let cue_path = dir.join("towns_disc.cue");
    fs::write(&bin_path, &bin_bytes).unwrap();
    fs::write(&cue_path, &cue_text).unwrap();

    let png_path = dir.join("fmtowns.png");
    let wav_path = dir.join("fmtowns.wav");
    let trace_path = dir.join("fmtowns.jsonl");

    let rep = execute_run(
        &RunArgs {
            system: None,
            media: vec![cue_path.to_string_lossy().into_owned()],
            profile: Some(String::from("fmtowns33")),
            fmtowns_ram_mb: Some(16),
            fmtowns_scanlines: Some(String::from("off")),
            frames: Some(12),
            dump_frame: Some(png_path.clone()),
            dump_audio: Some(wav_path.clone()),
            dump_trace: Some(trace_path.clone()),
            ..Default::default()
        },
        &factory,
    )
    .unwrap();
    assert_eq!(rep.system, SystemId::FmTowns);
    assert_eq!(rep.frames_executed, 12);
    assert!(rep.total_cycles > 0);
    assert!(rep.trace_records_written > 0);
    assert_ne!(rep.final_frame_hash.unwrap_or(0), 0);

    let img = read_rgba_png(&png_path).unwrap();
    assert!(img.width >= 320 && img.height >= 240);
    let wav = read_wav(&wav_path).unwrap();
    assert_eq!(wav.sample_rate_hz, 48_000);
    assert_eq!(wav.channels, 2);
    assert!(!wav.samples.is_empty());

    let trace_text = fs::read_to_string(&trace_path).unwrap();
    let parsed_trace = parse_trace_text(&trace_text).unwrap();
    assert!(!parsed_trace.is_empty());
    let first_line = trace_text.lines().next().unwrap();
    assert!(first_line.contains("\"eax\":"));

    // 2. Scanline modes (`off` vs `15khz` vs `31khz`) and hardware profiles (`fmtowns16`, `fmtowns20`).
    let rep_15k = execute_run(
        &RunArgs {
            system: Some(String::from("fmtowns")),
            profile: Some(String::from("fmtowns16")),
            fmtowns_ram_mb: Some(4),
            fmtowns_scanlines: Some(String::from("15khz")),
            frames: Some(8),
            ..Default::default()
        },
        &factory,
    )
    .unwrap();
    let rep_31k = execute_run(
        &RunArgs {
            system: Some(String::from("fmtowns")),
            profile: Some(String::from("fmtowns20")),
            fmtowns_ram_mb: Some(8),
            fmtowns_scanlines: Some(String::from("31khz")),
            frames: Some(8),
            ..Default::default()
        },
        &factory,
    )
    .unwrap();
    assert_ne!(rep_15k.final_frame_hash.unwrap_or(0), 0);
    assert_ne!(rep_31k.final_frame_hash.unwrap_or(0), 0);
    assert_ne!(rep_15k.final_frame_hash, rep_31k.final_frame_hash);

    // 3. SCSI CoW HDD (`.hd0`), FDD0, 8 KiB CMOS RAM persistence, and BYO `fmtowns-sys` firmware.
    let hdd_path = dir.join("towns.hd0");
    let orig_hdd = build_synthetic_scsi_hdi();
    fs::write(&hdd_path, &orig_hdd).unwrap();
    let fdd_path = dir.join("fmtowns_boot.fdi");
    fs::write(&fdd_path, build_synthetic_floppy_bin()).unwrap();
    let cmos_path = dir.join("towns.cmos");
    let mut seed_cmos = vec![0u8; FMTOWNS_CMOS_BYTES];
    seed_cmos[0..8].copy_from_slice(b"FMTOWNS\0");
    seed_cmos[0x40] = 0xA5;
    fs::write(&cmos_path, &seed_cmos).unwrap();

    let sys_rom_path = dir.join("fmt_sys.rom");
    fs::write(&sys_rom_path, build_hle_bios_rom()).unwrap();

    let rep_sto = execute_run(
        &RunArgs {
            system: None,
            media: vec![hdd_path.to_string_lossy().into_owned()],
            floppy_a: Some(fdd_path),
            save: Some(cmos_path.clone()),
            firmware: vec![format!("fmtowns-sys={}", sys_rom_path.display())],
            profile: Some(String::from("fmtowns33")),
            fmtowns_ram_mb: Some(16),
            frames: Some(12),
            ..Default::default()
        },
        &factory,
    )
    .unwrap();
    assert_eq!(rep_sto.system, SystemId::FmTowns);
    assert_eq!(rep_sto.frames_executed, 12);
    assert_eq!(
        fs::read(&hdd_path).unwrap(),
        orig_hdd,
        "Base FM Towns SCSI HDD must stay untouched behind CoW overlay"
    );

    // Reload CMOS into fresh machine and confirm seeded byte persisted.
    let mut reload_cfg = MachineLaunchConfig::new(SystemId::FmTowns, None);
    reload_cfg.fmtowns_save_path = Some(cmos_path);
    let mut reloaded = factory.create(&reload_cfg).unwrap();
    mount_launch_assets(&mut *reloaded, &reload_cfg).unwrap();
    let mut cmos_probe = [0u8; 1];
    reloaded
        .inspector()
        .expect("FM Towns inspector")
        .read_memory(4, 0x40, &mut cmos_probe);
    assert_eq!(cmos_probe[0], 0xA5);

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn fmtowns_test_suite_manifest_passes_all_7_required_and_determinism_offline() {
    let dir = temp_test_dir("test-suite");
    let manifest_path = repo_root().join("tests/suites/fmtowns.toml");
    let json_out = dir.join("fmtowns-suite-report.json");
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

    assert_eq!(report.system, "fmtowns");
    assert!(
        report.all_required_passed(),
        "expected all 7 required FM Towns suite cases + determinism to pass: {:#?}",
        report.outcomes
    );
    assert_eq!(report.passed_required, 7);
    assert_eq!(report.failed_required, 0);

    for expected in [
        "determinism-savestate-split-run",
        "determinism-rewind-round-trip",
        "fmtowns-smoke-33-crtc-sprites-rf5c68-120f",
        "fmtowns-smoke-16-dual-layer-15khz-120f",
        "fmtowns-smoke-20-hicolor-640x480-jis-120f",
        "fmtowns-smoke-33-rf5c68-ym2612-cdda-180f",
        "fmtowns-smoke-cow-scsi-fdd-cmos-120f",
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
fn fmtowns_bench_runs_synthetic_smoke_ir_and_native_jit_with_json_output() {
    let dir = temp_test_dir("bench");
    let factory = DefaultMachineFactory;
    let json_ir = dir.join("fmtowns-bench-ir.json");
    let json_jit = dir.join("fmtowns-bench-jit.json");

    let rep_ir = execute_bench(
        &BenchArgs {
            system: Some(String::from("fmtowns")),
            no_native_jit: true,
            frames: 15,
            warmup: 3,
            json_out: Some(json_ir.clone()),
            ..Default::default()
        },
        &factory,
    )
    .unwrap();
    assert_eq!(rep_ir.system, "fmtowns");
    assert_eq!(rep_ir.media, "fmtowns-synthetic-smoke.iso");
    assert_eq!(rep_ir.frames, 15);
    assert!(rep_ir.fps > 0.0);
    assert_ne!(rep_ir.final_frame_hash, "0000000000000000");
    assert!(json_ir.is_file());

    let rep_jit = execute_bench(
        &BenchArgs {
            system: Some(String::from("fmtowns")),
            frames: 15,
            warmup: 3,
            json_out: Some(json_jit.clone()),
            ..Default::default()
        },
        &factory,
    )
    .unwrap();
    assert_eq!(rep_jit.system, "fmtowns");
    assert_eq!(rep_jit.frames, 15);
    assert!(rep_jit.fps > 0.0);
    assert_eq!(
        rep_ir.final_frame_hash, rep_jit.final_frame_hash,
        "FM Towns Stage 1 IR and Stage 2B Cranelift JIT must produce bit-exact framebuffer hashes"
    );
    assert!(json_jit.is_file());

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn fmtowns_cheats_movie_compare_gdb_and_tui_end_to_end() {
    let dir = temp_test_dir("full-stack");
    let factory = DefaultMachineFactory;

    // 1. Cheats (`FmTownsCheatDecoder` Raw RAM write into Region 0 MAIN_RAM).
    let launch = MachineLaunchConfig::new(SystemId::FmTowns, None);
    let mut machine = factory.create(&launch).unwrap();
    mount_launch_assets(&mut *machine, &launch).unwrap();
    let cheats = parse_cheat_specs(SystemId::FmTowns, &[String::from("03000:8:C3")]).unwrap();
    run_machine(
        &mut *machine,
        &RunArgs {
            system: Some(String::from("fmtowns")),
            frames: Some(4),
            ..Default::default()
        },
        &cheats,
    )
    .unwrap();
    let mut probe = [0u8; 1];
    machine
        .inspector()
        .expect("FM Towns inspector")
        .read_memory(0, 0x03000, &mut probe);
    assert_eq!(probe[0], 0xC3, "FM Towns raw cheat must patch Main RAM");

    // 2. Movie conversion & oracle `compare`.
    let smoke_jsonl = repo_root().join("tests/movies/fmtowns-smoke.wmov.jsonl");
    let wmov_bin = dir.join("fmtowns-smoke.wmov");
    let wmov_rt = dir.join("fmtowns-smoke-rt.wmov.jsonl");
    convert_movie(MovieAction::Import, &smoke_jsonl, &wmov_bin).unwrap();
    convert_movie(MovieAction::Export, &wmov_bin, &wmov_rt).unwrap();
    let loaded_mov: WmovMovie = load_movie_file(&wmov_rt).unwrap();
    assert_eq!(loaded_mov.header.system_id, SystemId::FmTowns);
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
                system: Some(String::from("fmtowns")),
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

    // 3. GDB RSP wire session (`<architecture>i386</architecture>`) & interactive REPL.
    let mut gdb_machine = factory.create(&launch).unwrap();
    mount_launch_assets(&mut *gdb_machine, &launch).unwrap();
    let mut wire_in = Vec::new();
    for pkt in [
        b"qSupported".as_slice(),
        b"qXfer:features:read:target.xml:0,4000".as_slice(),
        b"g".as_slice(),
        b"P0=efbeadde".as_slice(),
        b"p0".as_slice(),
        b"M00004000,4:01020304".as_slice(),
        b"m00004000,4".as_slice(),
        b"s".as_slice(),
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
    assert!(replies[1].contains("<architecture>i386</architecture>"));
    assert_eq!(replies[2].len(), I386_GDB_REGS.len() * 8);
    assert_eq!(replies[4], "efbeadde");
    assert_eq!(replies[6], "01020304");
    assert_eq!(replies[7], "S05");
    assert_eq!(replies[8], "OK");

    let mut repl_out = Vec::new();
    run_interactive_repl(
        &mut *gdb_machine,
        Cursor::new("cpu\nregs\ndisasm\nvideo\nq\n"),
        &mut repl_out,
    )
    .unwrap();
    assert!(String::from_utf8(repl_out)
        .unwrap()
        .contains("80386DX (FM Towns)"));

    // 4. TUI: 4 panels, Towns keyboard capture (`F6`), Intl/JIS (`F11`), scanlines (`F12`), Kitty/Sixel.
    let tui_machine = factory.create(&launch).unwrap();
    let mut app = TuiApp::new(
        tui_machine,
        String::from("fmtowns-synthetic-smoke.iso"),
        GraphicsProtocol::HalfBlock,
        false,
        CheatEngine::new(),
    )
    .unwrap();
    assert!(app.has_keyboard);
    app.step_frame().unwrap();
    app.step_frame().unwrap();
    let screen = render_tui_screen(&app);
    assert!(screen.contains("FM Towns CRTC"));
    assert!(screen.contains("SCSI CoW:"));

    // F11 toggles Intl/JIS layout
    assert_eq!(app.keyboard_layout, KeyboardLayout::Intl);
    app.handle_key(KeyEvent::from(KeyCode::F(11))).unwrap();
    assert_eq!(app.keyboard_layout, KeyboardLayout::Jis);

    // F12 cycles scanline mode (off -> 15khz -> 31khz)
    assert_eq!(app.fmtowns_scanlines_label, "off");
    app.handle_key(KeyEvent::from(KeyCode::F(12))).unwrap();
    assert_eq!(app.fmtowns_scanlines_label, "15khz");
    assert_eq!(
        downcast_fmtowns(&*app.machine)
            .unwrap()
            .config()
            .scanline_mode,
        FmTownsScanlineMode::Khz15
    );
    app.handle_key(KeyEvent::from(KeyCode::F(12))).unwrap();
    assert_eq!(app.fmtowns_scanlines_label, "31khz");

    // F6 enters Towns keyboard capture; 'A' sets scancode 0x1E + SHIFT 0x53.
    app.handle_key(KeyEvent::from(KeyCode::F(6))).unwrap();
    assert!(app.keyboard_capture);
    app.handle_key(KeyEvent::new(KeyCode::Char('A'), KeyModifiers::SHIFT))
        .unwrap();
    app.step_frame().unwrap();
    assert!(app.current_input.matrix_key_pressed(0x1E >> 3, 0x1E & 7));
    assert!(app.current_input.matrix_key_pressed(0x53 >> 3, 0x53 & 7));
    app.handle_key(KeyEvent::from(KeyCode::F(6))).unwrap();
    assert!(!app.keyboard_capture);

    // SaveState slot 0 & LoadState.
    app.handle_key(KeyEvent::from(KeyCode::F(5))).unwrap();
    app.step_frame().unwrap();
    app.handle_key(KeyEvent::from(KeyCode::F(9))).unwrap();

    let img = app.composite_viewport_rgba().unwrap().unwrap();
    assert!(!encode_kitty_rgba(&img.pixels, img.width, img.height, 40, 20, true).is_empty());
    assert!(!encode_sixel_rgba(&img.pixels, img.width, img.height).is_empty());

    let _ = fs::remove_dir_all(&dir);
}
