// SPDX-License-Identifier: MIT
//! End-to-end integration tests wiring `wasmulator-cli` against the real `wasmulator-amiga` core:
//! - `.adf` auto-detection & `.hdf` header disambiguation (`RDSK`/`DOS\0..7`/`SFS\0`/`PFS` ->
//!   `Amiga`, while `X68SCSI1` & headerless `.hdf` -> `X68k` for 100% X68000 non-regression!)
//! - Headless `run` (A500 PAL OCS MC68000 & A1200 NTSC AGA MC68020 PNG, 48 kHz stereo Paula WAV,
//!   M68k JSONL trace, `--amiga-chip-ram-kb`, `--amiga-slow-ram-kb`, `--amiga-fast-ram-mb`,
//!   `--amiga-deinterlace`, `--amiga-audio-filter`, `--amiga-stereo-sep`, `--amiga-floppy-turbo`,
//!   `--amiga-cd32-pad`, writable `DF0..DF3` `.adf` + `HDF0` CoW `WCOV` persistence + corrupt
//!   `.wcov` graceful recovery + BYO `amiga-kickstart` slot)
//! - `test-suite` (`tests/suites/amiga.toml`: all 5 required clean-room smoke cases + `[determinism]`
//!   SaveState split-run & Dirty-Page Rewind round-trip via `tests/movies/amiga-smoke.wmov.jsonl`
//!   = 7/7 required PASS offline)
//! - `bench` synthetic smoke fallback + JSON report
//! - `cheats` (`AmigaCheatDecoder` Chip/Slow/Fast RAM), `debug --gdb` (`m68k` big-endian RSP wire
//!   session + REPL for both MC68000 & MC68020), and `tui` (4 panels, Kitty/Sixel/Half-Block,
//!   `F6` CIAA rawkey keyboard capture, `F12` Bob/Weave, `T` Turbo, `M` CD32, SaveState/Rewind).

#![cfg(feature = "sys-amiga")]

use std::fs;
use std::io::Cursor;
use std::path::PathBuf;

use crossterm::event::{KeyCode, KeyEvent};
use ratatui::backend::TestBackend;
use ratatui::Terminal;
use wasmulator_amiga::cow::WCOV_MAGIC;
use wasmulator_amiga::hle_kickstart::build_hle_kickstart_rom;
use wasmulator_amiga::{
    build_data_adf, build_smoke_adf, build_smoke_hdf, AmigaConfig, AmigaMachine, AmigaModel,
    AmigaSmokeScenario,
};
use wasmulator_cli::bench::execute_bench;
use wasmulator_cli::cli::{infer_system_from_path, BenchArgs, RunArgs, TestSuiteArgs};
use wasmulator_cli::compare::parse_trace_text;
use wasmulator_cli::factory::{
    cow_sidecar_path, mount_launch_assets, parse_cheat_specs, DefaultMachineFactory,
    MachineFactory, MachineLaunchConfig,
};
use wasmulator_cli::gdb::{
    frame_rsp_packet, parse_rsp_packet, run_interactive_repl, serve_gdb_io, M68K_GDB_REGS,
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
        std::env::temp_dir().join(format!("wasmulator-amiga-e2e-{tag}-{}", std::process::id()));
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
fn amiga_autodetects_adf_disambiguates_hdf_runs_a500_a1200_cow_wcov_and_byo_kickstart() {
    let dir = temp_test_dir("run-media");
    let factory = DefaultMachineFactory;

    // 1. `.hdf` auto-detection disambiguation: RDSK/DOS -> Amiga, X68SCSI1 & headerless -> X68k!
    let amiga_hdf = dir.join("workbench_rdsk.hdf");
    let orig_hdf = build_smoke_hdf(128);
    fs::write(&amiga_hdf, &orig_hdf).unwrap();
    assert_eq!(
        infer_system_from_path(&amiga_hdf),
        Some(SystemId::Amiga),
        "Amiga RDSK/OFS .hdf must auto-detect as SystemId::Amiga"
    );

    let x68k_hdf = dir.join("human68k.hdf");
    let mut x68k_img = vec![0u8; 4096];
    x68k_img[0..8].copy_from_slice(b"X68SCSI1");
    fs::write(&x68k_hdf, &x68k_img).unwrap();
    assert_eq!(
        infer_system_from_path(&x68k_hdf),
        Some(SystemId::X68k),
        "X68SCSI1 .hdf must keep auto-detecting as SystemId::X68k"
    );

    let headerless_hdf = dir.join("raw_scsi.hdf");
    fs::write(&headerless_hdf, vec![0u8; 4096]).unwrap();
    assert_eq!(
        infer_system_from_path(&headerless_hdf),
        Some(SystemId::X68k),
        "Headerless .hdf must preserve X68k non-regression"
    );

    // 2. `.adf` auto-detection WITHOUT `--system` -> A500 PAL PNG, 48 kHz WAV, M68k JSONL trace.
    let adf_path = dir.join("copper_smoke.adf");
    fs::write(
        &adf_path,
        build_smoke_adf(AmigaSmokeScenario::A500PalCopperBlitter),
    )
    .unwrap();
    let png_a500 = dir.join("amiga-a500.png");
    let wav_a500 = dir.join("amiga-a500.wav");
    let trace_a500 = dir.join("amiga-a500-trace.jsonl");

    let rep_a500 = execute_run(
        &RunArgs {
            system: None,
            media: vec![adf_path.to_string_lossy().into_owned()],
            profile: Some(String::from("a500")),
            region: Some(String::from("pal")),
            amiga_chip_ram_kb: Some(512),
            amiga_slow_ram_kb: Some(512),
            amiga_fast_ram_mb: Some(0),
            frames: Some(12),
            dump_frame: Some(png_a500.clone()),
            dump_audio: Some(wav_a500.clone()),
            dump_trace: Some(trace_a500.clone()),
            ..Default::default()
        },
        &factory,
    )
    .unwrap();
    assert_eq!(rep_a500.system, SystemId::Amiga);
    assert_eq!(rep_a500.frames_executed, 12);
    assert!(rep_a500.total_cycles > 0);
    assert!(rep_a500.trace_records_written > 0);
    assert_ne!(rep_a500.final_frame_hash.unwrap_or(0), 0);

    let img_a500 = read_rgba_png(&png_a500).unwrap();
    assert!(img_a500.width >= 320 && img_a500.height >= 200);
    let wav = read_wav(&wav_a500).unwrap();
    assert_eq!(wav.sample_rate_hz, 48_000);
    assert_eq!(wav.channels, 2);
    assert!(!wav.samples.is_empty());

    let trace_text = fs::read_to_string(&trace_a500).unwrap();
    let parsed_trace = parse_trace_text(&trace_text).unwrap();
    assert!(!parsed_trace.is_empty());
    let first_line = trace_text.lines().next().unwrap();
    assert!(first_line.contains("\"d0\":"));
    assert!(first_line.contains("\"pc\":"));

    // 3. A1200 NTSC AGA MC68020 + writable DF0/DF1 `.adf` + CoW `.hdf` + corrupt `.wcov` recovery + BYO Kickstart.
    let df0_storage = dir.join("df0_cow.adf");
    fs::write(
        &df0_storage,
        build_smoke_adf(AmigaSmokeScenario::AdfMultidriveCowHdf),
    )
    .unwrap();
    let df1_data = dir.join("df1_data.adf");
    fs::write(&df1_data, build_data_adf("DF1_DATA")).unwrap();

    // Pre-seed corrupt `.wcov` sidecar so CLI must warn & recover gracefully rather than abort!
    let wcov_path = cow_sidecar_path(&amiga_hdf);
    fs::write(&wcov_path, b"BAD_WCOV_CORRUPT_HEADER").unwrap();

    let kick_path = dir.join("kickstart_hle.rom");
    fs::write(
        &kick_path,
        build_hle_kickstart_rom(AmigaConfig::for_model(AmigaModel::Amiga1200)),
    )
    .unwrap();

    let rep_a1200 = execute_run(
        &RunArgs {
            system: Some(String::from("amiga")),
            media: vec![
                df0_storage.to_string_lossy().into_owned(),
                df1_data.to_string_lossy().into_owned(),
            ],
            hdd: Some(amiga_hdf.clone()),
            firmware: vec![format!("amiga-kickstart={}", kick_path.display())],
            profile: Some(String::from("a1200")),
            region: Some(String::from("ntsc")),
            amiga_chip_ram_kb: Some(2048),
            amiga_slow_ram_kb: Some(0),
            amiga_fast_ram_mb: Some(4),
            amiga_deinterlace: Some(String::from("bob")),
            amiga_audio_filter: Some(String::from("off")),
            amiga_stereo_sep: Some(90),
            amiga_floppy_turbo: Some(true),
            amiga_cd32_pad: Some(true),
            frames: Some(20),
            ..Default::default()
        },
        &factory,
    )
    .unwrap();
    assert_eq!(rep_a1200.system, SystemId::Amiga);
    assert_eq!(rep_a1200.frames_executed, 20);
    assert_ne!(rep_a1200.final_frame_hash.unwrap_or(0), 0);

    // Base `.hdf` MUST stay byte-identical behind CoW overlay; `.wcov` (if written) has valid WCOV magic.
    assert_eq!(
        fs::read(&amiga_hdf).unwrap(),
        orig_hdf,
        "Base Amiga .hdf image must remain immutable behind CoW overlay"
    );
    let wcov_after = fs::read(&wcov_path).unwrap();
    if wcov_after.len() >= 4 && &wcov_after[0..4] != b"BAD_" {
        assert_eq!(&wcov_after[0..4], &WCOV_MAGIC);
    }

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn amiga_test_suite_manifest_passes_all_7_required_and_determinism_offline() {
    let dir = temp_test_dir("test-suite");
    let manifest_path = repo_root().join("tests/suites/amiga.toml");
    let json_out = dir.join("amiga-suite-report.json");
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

    assert_eq!(report.system, "amiga");
    assert!(
        report.all_required_passed(),
        "expected all 7 required Amiga suite cases + determinism to pass: {:#?}",
        report.outcomes
    );
    assert_eq!(report.passed_required, 7);
    assert_eq!(report.failed_required, 0);

    for expected in [
        "determinism-savestate-split-run",
        "determinism-rewind-round-trip",
        "amiga-smoke-a500-pal-copper-blitter-120f",
        "amiga-smoke-a500-ntsc-dpf-ehb-ham6-120f",
        "amiga-smoke-a1200-pal-aga-ham8-68020-120f",
        "amiga-smoke-paula-modulation-cia-180f",
        "amiga-smoke-adf-multidrive-cow-hdf-120f",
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
        if expected.starts_with("amiga-smoke-") {
            assert!(
                outcome.detail.contains("(expected "),
                "WH-14: required Amiga smoke case '{expected}' must enforce a pinned non-empty expected_hash, got: {}",
                outcome.detail
            );
        }
    }
    assert!(json_out.is_file());

    // WH-14: Verify every required Amiga smoke scenario renders genuinely non-blank multi-color pixels.
    for (scenario, cfg, frames) in [
        (
            AmigaSmokeScenario::A500PalCopperBlitter,
            AmigaConfig::for_model(AmigaModel::Amiga500),
            120usize,
        ),
        (
            AmigaSmokeScenario::A500NtscDpfEhbHam6,
            AmigaConfig {
                region: wasmulator_amiga::AmigaRegion::Ntsc,
                chip_ram_kb: 1024,
                slow_ram_kb: 0,
                fast_ram_mb: 2,
                deinterlace: wasmulator_amiga::AmigaDeinterlaceMode::Bob,
                ..AmigaConfig::for_model(AmigaModel::Amiga500)
            },
            120usize,
        ),
        (
            AmigaSmokeScenario::A1200PalAgaHam868020,
            AmigaConfig::for_model(AmigaModel::Amiga1200),
            120usize,
        ),
        (
            AmigaSmokeScenario::PaulaModulationCia,
            AmigaConfig::for_model(AmigaModel::Amiga500),
            180usize,
        ),
        (
            AmigaSmokeScenario::AdfMultidriveCowHdf,
            AmigaConfig::for_model(AmigaModel::Amiga1200),
            120usize,
        ),
    ] {
        use std::collections::HashSet;
        use wasmulator_core_api::{FrameContext, Machine, NullAudioSink};
        let mut m = AmigaMachine::with_config(cfg);
        m.load_smoke_scenario(scenario).unwrap();
        let _ = m.set_config(cfg);
        let mut fb = wasmulator_cli::run::allocate_framebuffer(m.descriptor());
        let mut audio = NullAudioSink::new();
        let input = InputFrame::neutral();
        for f in 0..frames {
            fb.begin_frame();
            let mut ctx =
                FrameContext::new(&input, &mut fb, &mut audio).with_present_video(f + 1 == frames);
            m.run_frame(&mut ctx).unwrap();
        }
        let pixels = fb
            .presented_pixels(0)
            .expect("Amiga smoke must present display 0");
        let colors: HashSet<[u8; 3]> = pixels.chunks_exact(4).map(|p| [p[0], p[1], p[2]]).collect();
        let non_black = pixels
            .chunks_exact(4)
            .filter(|p| p[0] != 0 || p[1] != 0 || p[2] != 0)
            .count();
        assert!(
            colors.len() >= 2 && non_black > 1000,
            "WH-14: Amiga smoke scenario {scenario:?} rendered blank/trivial frame (colors={}, non_black={non_black})",
            colors.len()
        );
    }

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn amiga_bench_runs_synthetic_smoke_and_writes_json_report() {
    let dir = temp_test_dir("bench");
    let factory = DefaultMachineFactory;
    let json_out = dir.join("amiga-bench.json");

    let rep = execute_bench(
        &BenchArgs {
            system: Some(String::from("amiga")),
            frames: 15,
            warmup: 4,
            json_out: Some(json_out.clone()),
            ..Default::default()
        },
        &factory,
    )
    .unwrap();
    assert_eq!(rep.system, "amiga");
    assert_eq!(rep.media, "amiga-synthetic-smoke.adf");
    assert_eq!(rep.frames, 15);
    assert!(rep.fps > 0.0);
    assert_ne!(rep.final_frame_hash, "0000000000000000");
    assert!(json_out.is_file());

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn amiga_savestate_rewind_cheats_gdb_and_tui_end_to_end() {
    let dir = temp_test_dir("full-stack");
    let factory = DefaultMachineFactory;

    // 1. Cheats (`AmigaCheatDecoder` Chip RAM Region 0 write) + SaveState/Rewind round-trip.
    let launch = MachineLaunchConfig::new(SystemId::Amiga, None);
    let mut machine = factory.create(&launch).unwrap();
    mount_launch_assets(&mut *machine, &launch).unwrap();
    let cheats = parse_cheat_specs(SystemId::Amiga, &[String::from("004000:8:A5")]).unwrap();
    let run_rep = run_machine(
        &mut *machine,
        &RunArgs {
            system: Some(String::from("amiga")),
            frames: Some(4),
            ..Default::default()
        },
        &cheats,
    )
    .unwrap();
    assert_eq!(run_rep.frames_executed, 4);
    let mut check_byte = [0u8; 1];
    machine
        .inspector()
        .unwrap()
        .read_memory(0, 0x4000, &mut check_byte);
    assert_eq!(
        check_byte[0], 0xA5,
        "Amiga Chip RAM cheat must write $A5 at $004000"
    );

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
    for f in 1..=5u64 {
        fb.begin_frame();
        let inp = InputFrame::neutral();
        let mut ctx = wasmulator_core_api::FrameContext::new(&inp, &mut fb, &mut audio);
        machine.run_frame(&mut ctx).unwrap();
        let _ = rewind.record_machine_frame(&mut *machine, f, inp);
    }
    let rewound = rewind.rewind_frames(2, &mut *machine, &mut fb).unwrap();
    assert_eq!(rewound, 3);
    load_machine_state(&mut *machine, &snap, 1, SchemaPolicy::StrictExact, false).unwrap();

    // 2. GDB RSP wire session & REPL for both A500 MC68000 and A1200 MC68020.
    for model in [AmigaModel::Amiga500, AmigaModel::Amiga1200] {
        let mut dbg_machine = AmigaMachine::for_model(model);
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
            .any(|p| p.contains("<architecture>m68k</architecture>")));
        let expected_hex_len: usize = M68K_GDB_REGS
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
        assert!(repl_str.contains("MC68000/MC68020"));
    }

    // 3. Full 4-panel TUI rendering + Kitty/Sixel encoders + CIAA rawkey capture & live toggles.
    let mut app = TuiApp::new(
        Box::new(AmigaMachine::for_model(AmigaModel::Amiga1200)),
        String::from("amiga-synthetic-smoke.adf"),
        GraphicsProtocol::HalfBlock,
        false,
        CheatEngine::new(),
    )
    .unwrap();
    for _ in 0..3 {
        app.step_frame().unwrap();
    }
    let screen = render_tui_screen(&app);
    assert!(screen.contains("MC68020 (AGA)"));
    assert!(screen.contains("A1200 Copper / Blitter / Denise-Lisa / Paula / CoW"));
    assert!(screen.contains("VID :"));
    assert!(screen.contains("AUD :"));
    assert!(screen.contains("STO :"));

    let img = app.composite_viewport_rgba().unwrap().unwrap();
    assert!(img.width >= 320 && img.height >= 200);
    assert!(
        encode_kitty_rgba(&img.pixels, img.width, img.height, 40, 20, true).starts_with("\x1b_G")
    );
    let sixel = encode_sixel_rgba(&img.pixels, img.width, img.height);
    assert!(sixel.starts_with("\x1bP") && sixel.ends_with("\x1b\\"));

    // Capture mode HELP (`0x5F`) & DEL (`0x46`) + normal-mode Bob/Turbo/CD32 toggles.
    app.handle_key(KeyEvent::from(KeyCode::F(6))).unwrap();
    assert!(app.keyboard_capture);
    app.handle_key(KeyEvent::from(KeyCode::Insert)).unwrap();
    app.handle_key(KeyEvent::from(KeyCode::Delete)).unwrap();
    app.step_frame().unwrap();
    assert!(app.current_input.matrix_key_pressed(0x5F >> 3, 0x5F & 7));
    assert!(app.current_input.matrix_key_pressed(0x46 >> 3, 0x46 & 7));
    app.handle_key(KeyEvent::from(KeyCode::F(6))).unwrap();
    app.handle_key(KeyEvent::from(KeyCode::F(12))).unwrap();
    assert!(app.amiga_deinterlace_bob);
    app.handle_key(KeyEvent::from(KeyCode::Char('T'))).unwrap();
    assert!(app.amiga_floppy_turbo);
    app.handle_key(KeyEvent::from(KeyCode::Char('M'))).unwrap();
    assert!(app.amiga_cd32_pad);

    let _ = fs::remove_dir_all(&dir);
}
