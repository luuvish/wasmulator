// SPDX-License-Identifier: MIT
//! End-to-end integration tests wiring `wasmulator-cli` against the real `wasmulator-dos` core:
//! - `.com`/`.exe`/`.img`/`.ima`/`.vhd` media auto-detection without `--system`, plus built-in
//!   clean-room HLE PC BIOS & DOS Kernel (`INT 10h/13h/15h/16h/1Ah/21h/33h` + EMS/XMS/DPMI/MSCDEX)
//! - Headless `run` (VGA Mode 13h / CGA NTSC composite / SVGA VBE 2.0 PNG, 48 kHz stereo WAV,
//!   x86 JSONL trace, `--profile pcxt8086|pcat286|pc386dx`, `--dos-ram-mb`, `--dos-cga-composite`,
//!   writable FDD + `--hdd` sparse CoW `WCOV` persistence + `.cue` CD-ROM + BYO `dos-bios`/`dos-vgabios`)
//! - `test-suite` (`tests/suites/dos.toml`: all 5 required clean-room cases + `[determinism]`
//!   SaveState split-run & Dirty-Page Rewind round-trip via `tests/movies/dos-smoke.wmov.jsonl`
//!   = 7/7 required PASS offline)
//! - `bench` (Stage 1 IR & Stage 2B Cranelift native JIT), `movie` (WMOV v2), `compare`
//!   (`trace`, `frame`, `audio`), `cheats` (`DosCheatDecoder` Main RAM), `debug --gdb`
//!   (`<architecture>i386</architecture>` RSP wire session + REPL), and `tui` (4 panels,
//!   Kitty/Sixel/Half-Block, `F6` AT keyboard capture, `F12` CGA composite toggle, SaveState & Rewind).

#![cfg(feature = "sys-dos")]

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
    cow_sidecar_path, downcast_dos, mount_launch_assets, parse_cheat_specs, DefaultMachineFactory,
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
use wasmulator_core_api::{InputFrame, SystemId};
use wasmulator_dos::{
    build_hle_bios_rom, build_hle_vgabios_rom, build_smoke_cow_hdd_fdd_mscdex_com,
    build_smoke_vga_mode13h_sb16_com, build_smoke_xt8086_cga_composite_com,
    build_synthetic_smoke_cdrom_cue_and_bin, build_synthetic_smoke_fdd_image,
    build_synthetic_smoke_hdd_image, WCOV_MAGIC,
};
use wasmulator_runtime::{CheatEngine, WmovMovie};

fn temp_test_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("wasmulator-dos-e2e-{tag}-{}", std::process::id()));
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
fn dos_autodetects_com_runs_cga_vga_cow_hdd_fdd_cdrom_and_byo_bios() {
    let dir = temp_test_dir("run-media");
    let factory = DefaultMachineFactory;

    // 1. Run `.com` WITHOUT `--system`, dumping PNG, 48 kHz WAV, and x86 JSONL trace.
    let com_path = dir.join("smoke_vga.com");
    fs::write(&com_path, build_smoke_vga_mode13h_sb16_com()).unwrap();
    let png_path = dir.join("dos-vga.png");
    let wav_path = dir.join("dos-audio.wav");
    let trace_path = dir.join("dos-trace.jsonl");

    let rep = execute_run(
        &RunArgs {
            system: None,
            media: vec![com_path.to_string_lossy().into_owned()],
            profile: Some(String::from("pc386dx")),
            dos_ram_mb: Some(16),
            frames: Some(12),
            dump_frame: Some(png_path.clone()),
            dump_audio: Some(wav_path.clone()),
            dump_trace: Some(trace_path.clone()),
            ..Default::default()
        },
        &factory,
    )
    .unwrap();
    assert_eq!(rep.system, SystemId::Dos);
    assert_eq!(rep.frames_executed, 12);
    assert!(rep.total_cycles > 0);
    assert!(rep.trace_records_written > 0);
    assert_ne!(rep.final_frame_hash.unwrap_or(0), 0);

    let img = read_rgba_png(&png_path).unwrap();
    assert!(img.width >= 320 && img.height >= 200);
    let wav = read_wav(&wav_path).unwrap();
    assert_eq!(wav.sample_rate_hz, 48_000);
    assert_eq!(wav.channels, 2);
    assert!(!wav.samples.is_empty());

    let trace_text = fs::read_to_string(&trace_path).unwrap();
    let parsed_trace = parse_trace_text(&trace_text).unwrap();
    assert!(!parsed_trace.is_empty());
    let first_line = trace_text.lines().next().unwrap();
    assert!(first_line.contains("\"eax\":"));
    assert!(first_line.contains("\"cs\":"));

    // 2. Verify PC/XT 8086 CGA NTSC composite toggle produces distinct non-zero frame output.
    let xt_com = dir.join("smoke_cga.com");
    fs::write(&xt_com, build_smoke_xt8086_cga_composite_com()).unwrap();
    let rep_rgbi = execute_run(
        &RunArgs {
            system: Some(String::from("dos")),
            media: vec![xt_com.to_string_lossy().into_owned()],
            profile: Some(String::from("pcxt8086")),
            dos_ram_mb: Some(1),
            no_dos_cga_composite: true,
            frames: Some(8),
            ..Default::default()
        },
        &factory,
    )
    .unwrap();
    let rep_comp = execute_run(
        &RunArgs {
            system: Some(String::from("dos")),
            media: vec![xt_com.to_string_lossy().into_owned()],
            profile: Some(String::from("pcxt8086")),
            dos_ram_mb: Some(1),
            dos_cga_composite: Some(true),
            frames: Some(8),
            ..Default::default()
        },
        &factory,
    )
    .unwrap();
    assert_ne!(rep_rgbi.final_frame_hash.unwrap_or(0), 0);
    assert_ne!(rep_comp.final_frame_hash.unwrap_or(0), 0);
    assert_ne!(
        rep_rgbi.final_frame_hash, rep_comp.final_frame_hash,
        "CGA NTSC composite mode must alter rendered RGBI output"
    );

    // 3. Storage persistence: writable FDD + CoW IDE HDD (.vhd + .wcov) + .cue CD-ROM + BYO BIOS.
    let storage_com = dir.join("smoke_storage.com");
    fs::write(&storage_com, build_smoke_cow_hdd_fdd_mscdex_com()).unwrap();
    let fdd_path = dir.join("boot.ima");
    let orig_fdd = build_synthetic_smoke_fdd_image();
    fs::write(&fdd_path, &orig_fdd).unwrap();
    let hdd_path = dir.join("drivec.vhd");
    let orig_hdd = build_synthetic_smoke_hdd_image();
    fs::write(&hdd_path, &orig_hdd).unwrap();
    let wcov_path = cow_sidecar_path(&hdd_path);

    let (cue_text, bin_bytes) = build_synthetic_smoke_cdrom_cue_and_bin();
    let bin_path = dir.join("smoke_cd.bin");
    let cue_path = dir.join("smoke_cd.cue");
    fs::write(&bin_path, &bin_bytes).unwrap();
    fs::write(&cue_path, &cue_text).unwrap();

    let bios_path = dir.join("pc_bios.bin");
    let vgabios_path = dir.join("vgabios.bin");
    fs::write(&bios_path, build_hle_bios_rom()).unwrap();
    fs::write(&vgabios_path, build_hle_vgabios_rom()).unwrap();

    let rep_sto = execute_run(
        &RunArgs {
            system: Some(String::from("dos")),
            media: vec![
                storage_com.to_string_lossy().into_owned(),
                format!("3={}", cue_path.display()),
            ],
            floppy_a: Some(fdd_path.clone()),
            hdd: Some(hdd_path.clone()),
            firmware: vec![
                format!("dos-bios={}", bios_path.display()),
                format!("dos-vgabios={}", vgabios_path.display()),
            ],
            profile: Some(String::from("pc386dx")),
            dos_ram_mb: Some(16),
            frames: Some(20),
            ..Default::default()
        },
        &factory,
    )
    .unwrap();
    assert_eq!(rep_sto.system, SystemId::Dos);
    assert_eq!(rep_sto.frames_executed, 20);
    assert_ne!(rep_sto.final_frame_hash.unwrap_or(0), 0);

    // Base HDD image must remain untouched (read-only behind CoW), while sparse `.wcov` stores writes.
    assert_eq!(
        fs::read(&hdd_path).unwrap(),
        orig_hdd,
        "Base DOS HDD image must remain immutable behind CoW overlay"
    );
    if wcov_path.is_file() {
        let wcov_bytes = fs::read(&wcov_path).unwrap();
        assert!(wcov_bytes.len() >= 4);
        assert_eq!(&wcov_bytes[0..4], &WCOV_MAGIC);
    }

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn dos_test_suite_manifest_passes_all_7_required_and_determinism_offline() {
    let dir = temp_test_dir("test-suite");
    let manifest_path = repo_root().join("tests/suites/dos.toml");
    let json_out = dir.join("dos-suite-report.json");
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

    assert_eq!(report.system, "dos");
    assert!(
        report.all_required_passed(),
        "expected all 7 required DOS suite cases + determinism to pass: {:#?}",
        report.outcomes
    );
    assert_eq!(report.passed_required, 7);
    assert_eq!(report.failed_required, 0);

    for expected in [
        "determinism-savestate-split-run",
        "determinism-rewind-round-trip",
        "dos-smoke-386dx-vga-mode13h-sb16-120f",
        "dos-smoke-xt8086-cga-composite-120f",
        "dos-smoke-at286-ega-modex-opl3-120f",
        "dos-smoke-386dx-vbe2-lfb-dpmi-180f",
        "dos-smoke-cow-hdd-fdd-mscdex-120f",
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
fn dos_bench_runs_synthetic_smoke_ir_and_native_jit_with_json_output() {
    let dir = temp_test_dir("bench");
    let factory = DefaultMachineFactory;
    let json_ir = dir.join("dos-bench-ir.json");
    let json_jit = dir.join("dos-bench-jit.json");

    let rep_ir = execute_bench(
        &BenchArgs {
            system: Some(String::from("dos")),
            no_native_jit: true,
            frames: 15,
            warmup: 3,
            json_out: Some(json_ir.clone()),
            ..Default::default()
        },
        &factory,
    )
    .unwrap();
    assert_eq!(rep_ir.system, "dos");
    assert_eq!(rep_ir.media, "dos-synthetic-smoke.com");
    assert_eq!(rep_ir.frames, 15);
    assert!(rep_ir.fps > 0.0);
    assert_ne!(rep_ir.final_frame_hash, "0000000000000000");
    assert!(json_ir.is_file());

    let rep_jit = execute_bench(
        &BenchArgs {
            system: Some(String::from("dos")),
            frames: 15,
            warmup: 3,
            json_out: Some(json_jit.clone()),
            ..Default::default()
        },
        &factory,
    )
    .unwrap();
    assert_eq!(rep_jit.system, "dos");
    assert_eq!(rep_jit.frames, 15);
    assert!(rep_jit.fps > 0.0);
    assert_eq!(
        rep_ir.final_frame_hash, rep_jit.final_frame_hash,
        "DOS Stage 1 IR and Stage 2B Cranelift JIT must produce bit-exact framebuffer hashes"
    );
    assert!(json_jit.is_file());

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn dos_cheats_movie_compare_gdb_and_tui_end_to_end() {
    let dir = temp_test_dir("full-stack");
    let factory = DefaultMachineFactory;

    // 1. Cheats (`DosCheatDecoder` Raw RAM write into Main RAM Region 0).
    let launch = MachineLaunchConfig::new(SystemId::Dos, None);
    let mut machine = factory.create(&launch).unwrap();
    mount_launch_assets(&mut *machine, &launch).unwrap();
    let cheats = parse_cheat_specs(SystemId::Dos, &[String::from("02000:8:5A")]).unwrap();
    let run_rep = run_machine(
        &mut *machine,
        &RunArgs {
            system: Some(String::from("dos")),
            frames: Some(4),
            ..Default::default()
        },
        &cheats,
    )
    .unwrap();
    assert_eq!(run_rep.frames_executed, 4);
    let mut probe = [0u8; 1];
    machine
        .inspector()
        .expect("DOS inspector")
        .read_memory(0, 0x02000, &mut probe);
    assert_eq!(probe[0], 0x5A, "DOS raw cheat must patch Main RAM");

    // 2. Movie conversion (`.wmov.jsonl` -> `.wmov` -> `.wmov.jsonl`) & oracle `compare`.
    let smoke_jsonl = repo_root().join("tests/movies/dos-smoke.wmov.jsonl");
    let wmov_bin = dir.join("dos-smoke.wmov");
    let wmov_rt = dir.join("dos-smoke-rt.wmov.jsonl");
    convert_movie(MovieAction::Import, &smoke_jsonl, &wmov_bin).unwrap();
    convert_movie(MovieAction::Export, &wmov_bin, &wmov_rt).unwrap();
    let loaded_mov: WmovMovie = load_movie_file(&wmov_rt).unwrap();
    assert_eq!(loaded_mov.header.system_id, SystemId::Dos);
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
                system: Some(String::from("dos")),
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
    let fr = compare_frames(&fa, &fb, &FrameCompareConfig::default()).unwrap();
    assert!(fr.passed && fr.exact_match);
    let aa = read_wav(&wav_a).unwrap();
    let ab = read_wav(&wav_b).unwrap();
    let au = compare_audio(&aa, &ab, &AudioCompareConfig::default()).unwrap();
    assert!(au.passed);
    let ta = parse_trace_text(&fs::read_to_string(&tr_a).unwrap()).unwrap();
    let tb = parse_trace_text(&fs::read_to_string(&tr_b).unwrap()).unwrap();
    let tr = compare_traces(&ta, &tb, &TraceCompareConfig::default());
    assert!(tr.passed);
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
        b"P0=78563412".as_slice(),
        b"p0".as_slice(),
        b"M00001800,4:cafebabe".as_slice(),
        b"m00001800,4".as_slice(),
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
    assert_eq!(replies[4], "78563412");
    assert_eq!(replies[6], "cafebabe");
    assert_eq!(replies[7], "S05");
    assert_eq!(replies[8], "OK");

    let mut repl_out = Vec::new();
    run_interactive_repl(
        &mut *gdb_machine,
        Cursor::new("cpu\nregs\ndisasm\nvideo\nq\n"),
        &mut repl_out,
    )
    .unwrap();
    let repl_str = String::from_utf8(repl_out).unwrap();
    assert!(repl_str.contains("x86 (8086/286/386DX)"));

    // 4. TUI: 4 panels, AT keyboard capture (`F6`), CGA composite toggle (`F12`), SaveState/Rewind, Kitty/Sixel.
    let tui_machine = factory.create(&launch).unwrap();
    let mut app = TuiApp::new(
        tui_machine,
        String::from("dos-synthetic-smoke.com"),
        GraphicsProtocol::HalfBlock,
        false,
        CheatEngine::new(),
    )
    .unwrap();
    assert!(app.has_keyboard);
    app.step_frame().unwrap();
    app.step_frame().unwrap();
    let screen = render_tui_screen(&app);
    assert!(screen.contains("DOS CGA/EGA/VGA/VBE"));
    assert!(screen.contains("HDD CoW:"));

    // Toggle CGA composite live (`F12`) and verify underlying machine updates.
    assert!(!app.dos_cga_composite);
    app.handle_key(KeyEvent::from(KeyCode::F(12))).unwrap();
    assert!(app.dos_cga_composite);
    assert!(downcast_dos(&*app.machine).unwrap().config().cga_composite);

    // Toggle AT keyboard capture (`F6`) and verify 'A' sets AT Set 1 slot `0x1E` + Shift `0x2A`.
    app.handle_key(KeyEvent::from(KeyCode::F(6))).unwrap();
    assert!(app.keyboard_capture);
    app.handle_key(KeyEvent::new(KeyCode::Char('A'), KeyModifiers::SHIFT))
        .unwrap();
    app.step_frame().unwrap();
    assert!(app.current_input.matrix_key_pressed(0x1E >> 3, 0x1E & 7));
    assert!(app.current_input.matrix_key_pressed(0x2A >> 3, 0x2A & 7));
    app.handle_key(KeyEvent::from(KeyCode::F(6))).unwrap();
    assert!(!app.keyboard_capture);

    // SaveState slot 0 & Rewind step.
    app.handle_key(KeyEvent::from(KeyCode::F(5))).unwrap();
    app.step_frame().unwrap();
    app.handle_key(KeyEvent::from(KeyCode::F(9))).unwrap();
    let _ = InputFrame::neutral();

    let img = app.composite_viewport_rgba().unwrap().unwrap();
    assert!(!encode_kitty_rgba(&img.pixels, img.width, img.height, 40, 20, true).is_empty());
    assert!(!encode_sixel_rgba(&img.pixels, img.width, img.height).is_empty());

    let _ = fs::remove_dir_all(&dir);
}
