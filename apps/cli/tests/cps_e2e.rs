// SPDX-License-Identifier: MIT
//! End-to-end integration tests wiring `wasmulator-cli` against the real `wasmulator-cps` core:
//! - `.cps`/`.cps1`/`.cps2` ROM auto-detection without `--system`, plus built-in clean-room
//!   synthetic Dual-CPU (M68000 + Z80A) / CPS-A/B/2 PPU / YM2151+OKI6295 / HLE QSound smoke boot
//! - Headless `run` (`384×224` Normal & `224×384` `--cps-rotation tate-cw`/`tate-ccw` PNG,
//!   48 kHz stereo WAV, M68k JSONL CPU trace, `--cps-board cps1|cps1-qsound|cps2`,
//!   `--cps-players 2|4`, `--cps-qsound-echo` / `--no-cps-qsound-echo`, `--cps-dips`,
//!   `--region us|jp|eu`, and Slot 1 93C46 Serial EEPROM `.eep` persistence verifying `0xC0DE`)
//! - `test-suite` (`tests/suites/cps.toml`: all 5 required clean-room cases + `[determinism]`
//!   SaveState split-run & Dirty-Page Rewind round-trip via `tests/movies/cps-smoke.wmov.jsonl`
//!   = 7/7 required PASS offline)
//! - `bench` (synthetic smoke + JSON output)
//! - `movie` (`tests/movies/cps-smoke.wmov.jsonl` `WMOV` v2 & legacy v1 conversion/replay)
//! - `compare` (`trace`, bit-exact 2D `frame`, `audio`)
//! - `cheats` (`CpsCheatDecoder` raw 68k WRAM + Z80 RAM cheats)
//! - `debug --gdb` Dual-CPU RSP wire session (Thread 1 M68000 `<architecture>m68k</architecture>`,
//!   Thread 2 Z80A `<architecture>z80</architecture>`, `WRAM_68K`/`Z80_RAM` R/W, breakpoints,
//!   step, detach) + interactive REPL
//! - `tui` 4-panel rendering (Kitty/Sixel/Half-Block), Dual-CPU `F3` cycling, CPS PPU/Audio
//!   telemetry, `F6` live `384×224` -> `224×384` TATE rotation cycle, `F11` QSound echo toggle,
//!   6-button arcade controls, SaveState & Rewind.

#![cfg(feature = "sys-cps")]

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
    mount_launch_assets, open_sized_save_storage, parse_cheat_specs, DefaultMachineFactory,
    MachineFactory, MachineLaunchConfig,
};
use wasmulator_cli::gdb::{frame_rsp_packet, parse_rsp_packet, run_interactive_repl, serve_gdb_io};
use wasmulator_cli::media_io::{read_rgba_png, read_wav};
use wasmulator_cli::movie_cmd::convert_movie;
use wasmulator_cli::run::{execute_run, load_movie_file, run_machine};
use wasmulator_cli::test_suite::execute_test_suite;
use wasmulator_cli::tui::graphics::{encode_kitty_rgba, encode_sixel_rgba, GraphicsProtocol};
use wasmulator_cli::tui::state::TuiApp;
use wasmulator_cli::tui::ui::draw_tui;
use wasmulator_core_api::{InputFrame, SystemId, INPUT_FRAME_V1_BYTES};
use wasmulator_cps::{
    build_synthetic_smoke_rom, build_synthetic_smoke_rom_for_board, cps_button_bits, smoke_addrs,
    CpsEffectiveBoard, CpsMachine, CpsRotation, CPS_BOARD_NVRAM_BYTES, CPS_DISPLAY_HEIGHT,
    CPS_DISPLAY_WIDTH, CPS_EEPROM_BYTES, CPS_TATE_DISPLAY_HEIGHT, CPS_TATE_DISPLAY_WIDTH,
};
use wasmulator_runtime::{
    CheatEngine, WmovMovie, WMOV_FORMAT_VERSION_V1, WMOV_HEADER_LEN, WMOV_MAGIC,
};

fn temp_test_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("wasmulator-cps-e2e-{tag}-{}", std::process::id()));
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
fn cps_autodetects_cps_runs_landscape_and_tate_224x384_all_boards_eeprom_and_flags() {
    let dir = temp_test_dir("run-media");
    let factory = DefaultMachineFactory;
    let rom_cps2 = build_synthetic_smoke_rom_for_board(CpsEffectiveBoard::Cps2);
    let rom_path = dir.join("smoke.cps2");
    fs::write(&rom_path, &rom_cps2).unwrap();

    let png_land = dir.join("cps-384x224.png");
    let wav_path = dir.join("cps-audio.wav");
    let trace_path = dir.join("cps-trace.jsonl");
    let eeprom_path = dir.join("board.eep");

    // 1. Run `.cps2` WITHOUT `--system`, dumping 384×224 PNG, 48 kHz WAV, M68k trace, and `.eep`.
    let rep = execute_run(
        &RunArgs {
            system: None,
            media: vec![rom_path.to_string_lossy().into_owned()],
            save: Some(eeprom_path.clone()),
            cps_board: Some(String::from("cps2")),
            cps_players: Some(2),
            cps_qsound_echo: Some(true),
            cps_dips: Some(String::from("0xAA,0xBB,0xCC")),
            frames: Some(12),
            dump_frame: Some(png_land.clone()),
            dump_audio: Some(wav_path.clone()),
            dump_trace: Some(trace_path.clone()),
            ..Default::default()
        },
        &factory,
    )
    .unwrap();
    assert_eq!(rep.system, SystemId::Cps);
    assert_eq!(rep.frames_executed, 12);
    assert!(rep.total_cycles > 0);
    assert!(rep.trace_records_written > 0);
    let hash_land = rep.final_frame_hash.expect("CPS landscape frame hash");
    assert_ne!(hash_land, 0);

    let img_land = read_rgba_png(&png_land).unwrap();
    assert_eq!(
        (img_land.width, img_land.height),
        (u32::from(CPS_DISPLAY_WIDTH), u32::from(CPS_DISPLAY_HEIGHT))
    );
    let wav = read_wav(&wav_path).unwrap();
    assert_eq!(wav.sample_rate_hz, 48_000);
    assert_eq!(wav.channels, 2);
    assert!(!wav.samples.is_empty());

    let trace_text = fs::read_to_string(&trace_path).unwrap();
    let parsed_trace = parse_trace_text(&trace_text).unwrap();
    assert!(!parsed_trace.is_empty());
    let first_line = trace_text.lines().next().unwrap();
    assert!(first_line.contains("\"d0\":"));
    assert!(first_line.contains("\"a7\":"));

    // 2. Verify persistent 93C46 EEPROM flushed `0xC0DE` word 0 to disk.
    assert!(eeprom_path.is_file(), "CPS 93C46 .eep file must flush");
    let eep_bytes = fs::read(&eeprom_path).unwrap();
    assert!(eep_bytes.len() >= CPS_EEPROM_BYTES);
    assert_eq!(
        &eep_bytes[0..2],
        &[0xC0, 0xDE],
        "CPS smoke 93C46 EEPROM magic word 0xC0DE must persist"
    );
    assert_eq!(smoke_addrs::WRAM_EEPROM_READBACK, 0x00FF_0014);

    // 3. Verify CPS-1 QSound 4P + TATE CW & CCW vertical `224×384` PNG output.
    let rom_cps1 = build_synthetic_smoke_rom();
    let rom_cps1_path = dir.join("smoke.cps");
    fs::write(&rom_cps1_path, &rom_cps1).unwrap();

    let png_cw = dir.join("cps-tate-cw.png");
    let rep_cw = execute_run(
        &RunArgs {
            system: None,
            media: vec![rom_cps1_path.to_string_lossy().into_owned()],
            cps_board: Some(String::from("cps1-qsound")),
            cps_rotation: Some(String::from("tate-cw")),
            cps_tate_rotate_controls: Some(true),
            cps_players: Some(4),
            no_cps_qsound_echo: true,
            region: Some(String::from("jp")),
            frames: Some(12),
            dump_frame: Some(png_cw.clone()),
            ..Default::default()
        },
        &factory,
    )
    .unwrap();
    assert_eq!(rep_cw.system, SystemId::Cps);
    let img_cw = read_rgba_png(&png_cw).unwrap();
    assert_eq!(
        (img_cw.width, img_cw.height),
        (
            u32::from(CPS_TATE_DISPLAY_WIDTH),
            u32::from(CPS_TATE_DISPLAY_HEIGHT)
        )
    );

    let png_ccw = dir.join("cps-tate-ccw.png");
    let rep_ccw = execute_run(
        &RunArgs {
            system: Some(String::from("cps")),
            cps_board: Some(String::from("cps1")),
            cps_rotation: Some(String::from("tate-ccw")),
            no_cps_tate_rotate_controls: true,
            region: Some(String::from("eu")),
            frames: Some(10),
            dump_frame: Some(png_ccw.clone()),
            ..Default::default()
        },
        &factory,
    )
    .unwrap();
    assert_eq!(rep_ccw.system, SystemId::Cps);
    let img_ccw = read_rgba_png(&png_ccw).unwrap();
    assert_eq!(
        (img_ccw.width, img_ccw.height),
        (
            u32::from(CPS_TATE_DISPLAY_WIDTH),
            u32::from(CPS_TATE_DISPLAY_HEIGHT)
        )
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn cps_test_suite_manifest_passes_all_7_required_and_determinism_offline() {
    let dir = temp_test_dir("test-suite");
    let manifest_path = repo_root().join("tests/suites/cps.toml");
    let json_out = dir.join("cps-suite-report.json");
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

    assert_eq!(report.system, "cps");
    assert!(
        report.all_required_passed(),
        "expected all 7 required CPS suite cases + determinism to pass: {:#?}",
        report.outcomes
    );
    assert_eq!(report.passed_required, 7);
    assert_eq!(report.failed_required, 0);

    for expected in [
        "determinism-savestate-split-run",
        "determinism-rewind-round-trip",
        "cps-smoke-cps1-2p-normal-120f",
        "cps-smoke-cps1-qsound-4p-120f",
        "cps-smoke-cps2-raster-objects-180f",
        "cps-smoke-tate-cw-90-120f",
        "cps-smoke-tate-ccw-270-120f",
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
fn cps_bench_runs_synthetic_smoke_with_json_output() {
    let dir = temp_test_dir("bench");
    let factory = DefaultMachineFactory;
    let json_path = dir.join("cps-bench.json");

    let rep = execute_bench(
        &BenchArgs {
            system: Some(String::from("cps")),
            frames: 15,
            warmup: 3,
            json_out: Some(json_path.clone()),
            ..Default::default()
        },
        &factory,
    )
    .unwrap();
    assert_eq!(rep.system, "cps");
    assert_eq!(rep.media, "cps-synthetic-smoke.cps");
    assert_eq!(rep.frames, 15);
    assert!(rep.fps > 0.0);
    assert!(rep.realtime_multiplier > 0.0);
    assert_ne!(rep.final_frame_hash, "0000000000000000");
    assert!(json_path.is_file());

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn cps_movie_conversion_v1_v2_and_replay_determinism() {
    let dir = temp_test_dir("movie");
    let factory = DefaultMachineFactory;

    let smoke_jsonl = repo_root().join("tests/movies/cps-smoke.wmov.jsonl");
    let bin_path = dir.join("cps-smoke.wmov");
    let roundtrip_jsonl = dir.join("cps-smoke-rt.wmov.jsonl");

    convert_movie(MovieAction::Import, &smoke_jsonl, &bin_path).unwrap();
    convert_movie(MovieAction::Export, &bin_path, &roundtrip_jsonl).unwrap();

    let mov_orig = load_movie_file(&smoke_jsonl).unwrap();
    let mov_bin = load_movie_file(&bin_path).unwrap();
    let mov_rt = load_movie_file(&roundtrip_jsonl).unwrap();
    assert_eq!(mov_orig.header.system_id, SystemId::Cps);
    assert_eq!(mov_bin.header.system_id, SystemId::Cps);
    assert_eq!(mov_orig.total_frames(), 120);
    assert_eq!(mov_bin.total_frames(), 120);
    assert_eq!(mov_rt.total_frames(), 120);
    for f in 0..120 {
        assert_eq!(mov_orig.frame_at(f), mov_bin.frame_at(f));
        assert_eq!(mov_orig.frame_at(f), mov_rt.frame_at(f));
    }

    // Legacy WMOV v1 with SystemId::Cps (19) upgrades cleanly.
    let mut v1_bytes = vec![0u8; WMOV_HEADER_LEN];
    v1_bytes[0..4].copy_from_slice(&WMOV_MAGIC);
    v1_bytes[4..6].copy_from_slice(&WMOV_FORMAT_VERSION_V1.to_le_bytes());
    v1_bytes[8..10].copy_from_slice(&(SystemId::Cps as u16).to_le_bytes());
    v1_bytes[108..116].copy_from_slice(&2u64.to_le_bytes());
    let mut f0 = InputFrame::neutral();
    f0.pad_buttons[0] = cps_button_bits::LP | cps_button_bits::HK | cps_button_bits::START;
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
    assert_eq!(v1_mov.header.system_id, SystemId::Cps);
    assert_eq!(v1_mov.total_frames(), 2);
    assert_eq!(
        v1_mov.frame_at(0).unwrap().pad_buttons[0],
        f0.pad_buttons[0]
    );

    let run1 = execute_run(
        &RunArgs {
            system: Some(String::from("cps")),
            movie: Some(bin_path.clone()),
            frames: Some(30),
            ..Default::default()
        },
        &factory,
    )
    .unwrap();
    let run2 = execute_run(
        &RunArgs {
            system: Some(String::from("cps")),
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
fn cps_compare_trace_frame_and_audio_modes() {
    let dir = temp_test_dir("compare");
    let factory = DefaultMachineFactory;

    let png_a = dir.join("a.png");
    let png_b = dir.join("b.png");
    let wav_a = dir.join("a.wav");
    let wav_b = dir.join("b.wav");
    let trace_a = dir.join("a.jsonl");
    let trace_b = dir.join("b.jsonl");

    for (png, wav, tr) in [(&png_a, &wav_a, &trace_a), (&png_b, &wav_b, &trace_b)] {
        execute_run(
            &RunArgs {
                system: Some(String::from("cps")),
                frames: Some(8),
                dump_frame: Some(png.clone()),
                dump_audio: Some(wav.clone()),
                dump_trace: Some(tr.clone()),
                ..Default::default()
            },
            &factory,
        )
        .unwrap();
    }

    let ta = parse_trace_text(&fs::read_to_string(&trace_a).unwrap()).unwrap();
    let tb = parse_trace_text(&fs::read_to_string(&trace_b).unwrap()).unwrap();
    let trep = compare_traces(&ta, &tb, &TraceCompareConfig::default());
    assert!(trep.passed, "CPS trace compare failed: {}", trep.summary);

    let fa = read_rgba_png(&png_a).unwrap();
    let fb = read_rgba_png(&png_b).unwrap();
    let frep = compare_frames(&fa, &fb, &FrameCompareConfig::default()).unwrap();
    assert!(
        frep.passed && frep.exact_match,
        "CPS frame compare failed: {}",
        frep.summary
    );

    let aa = read_wav(&wav_a).unwrap();
    let ab = read_wav(&wav_b).unwrap();
    let arep = compare_audio(&aa, &ab, &AudioCompareConfig::default()).unwrap();
    assert!(arep.passed, "CPS audio compare failed: {}", arep.summary);

    let cli_cmp = execute_compare(&CompareArgs {
        mode: CompareMode::Frame,
        actual: png_a,
        oracle: png_b,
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
fn cps_cheats_mutate_m68k_wram_and_z80_ram() {
    let dir = temp_test_dir("cheats");
    let cheat_file = dir.join("cps.cht");
    fs::write(
        &cheat_file,
        "# Clean-room CPS 68k WRAM + Z80 RAM cheats\n\
         FF0100:99\n\
         FF0102:16:CAFE\n\
         FF0104:DEADBEEF\n\
         1:0020:8:55\n",
    )
    .unwrap();

    let factory = DefaultMachineFactory;
    let cfg = MachineLaunchConfig::new(SystemId::Cps, None);
    let mut machine = factory.create(&cfg).unwrap();
    mount_launch_assets(&mut *machine, &cfg).unwrap();

    let cheats = parse_cheat_specs(
        SystemId::Cps,
        &[format!("@{}", cheat_file.to_string_lossy())],
    )
    .unwrap();
    assert_eq!(cheats.table().entries().len(), 4);

    let _ = run_machine(
        &mut *machine,
        &RunArgs {
            system: Some(String::from("cps")),
            frames: Some(2),
            ..Default::default()
        },
        &cheats,
    )
    .unwrap();

    let insp = machine.inspector().expect("CPS DebugInspector");
    let mut wram = [0u8; 8];
    assert_eq!(insp.read_memory(0, 0x0100, &mut wram), 8);
    assert_eq!(wram[0], 0x99);
    assert_eq!(&wram[2..4], &[0xCA, 0xFE]);
    assert_eq!(&wram[4..8], &[0xDE, 0xAD, 0xBE, 0xEF]);

    let mut z80_byte = [0u8; 1];
    assert_eq!(insp.read_memory(1, 0x0020, &mut z80_byte), 1);
    assert_eq!(z80_byte[0], 0x55);

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn cps_dual_cpu_gdb_rsp_wire_session_and_repl() {
    let factory = DefaultMachineFactory;
    let cfg = MachineLaunchConfig::new(SystemId::Cps, None);
    let mut machine = factory.create(&cfg).unwrap();
    mount_launch_assets(&mut *machine, &cfg).unwrap();

    let z80_ram_base = machine
        .inspector()
        .expect("CPS DebugInspector")
        .memory_regions()
        .iter()
        .find(|r| r.name.eq_ignore_ascii_case("z80_ram"))
        .map_or(0x0000, |r| r.base_addr);
    let z80_write_cmd = format!("M{:04x},2:abcd", z80_ram_base + 0x10);
    let z80_read_cmd = format!("m{:04x},2", z80_ram_base + 0x10);

    let mut client_wire = Vec::new();
    for cmd in [
        "?",
        "qSupported",
        "qfThreadInfo",
        // Thread 1: M68000
        "Hg1",
        "qXfer:features:read:target.xml:0,4000",
        "g",
        "P0=deadbeef",
        "p0",
        "Mff0200,4:11223344",
        "mff0200,4",
        // Thread 2: Z80A Sound CPU
        "Hg2",
        "qC",
        "qXfer:features:read:target.xml:0,4000",
        z80_write_cmd.as_str(),
        z80_read_cmd.as_str(),
        // Switch back to M68000, set BP, step, clear BP, detach
        "Hg1",
        "Z0,000400,2",
        "s",
        "z0,000400,2",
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
    assert_eq!(replies[2], "m1,2");
    assert_eq!(replies[3], "OK");
    assert!(replies[4].contains("<architecture>m68k</architecture>"));
    assert!(replies[4].contains("org.gnu.gdb.m68k.core"));
    assert_eq!(replies[5].len(), 18 * 8);
    assert_eq!(replies[6], "OK");
    assert_eq!(replies[7], "deadbeef");
    assert_eq!(replies[8], "OK");
    assert_eq!(replies[9], "11223344");

    assert_eq!(replies[10], "OK");
    assert_eq!(replies[11], "QC2");
    assert!(replies[12].contains("<architecture>z80</architecture>"));
    assert_eq!(replies[13], "OK");
    assert_eq!(replies[14], "abcd");

    assert_eq!(replies[15], "OK");
    assert_eq!(replies[16], "OK");
    assert_eq!(replies[17], "S05");
    assert_eq!(replies[18], "OK");
    assert_eq!(replies[19], "OK");

    // Interactive REPL cycling M68000 and Z80A.
    let script = "cpu\nregs\ncpu z80\nregs\ncpu m68k\nstep 1\nvideo\nquit\n";
    let mut repl_out = Vec::new();
    run_interactive_repl(&mut *machine, Cursor::new(script), &mut repl_out).unwrap();
    let text = String::from_utf8(repl_out).unwrap();
    assert!(text.contains("M68000"));
    assert!(text.contains("Z80A"));
    assert!(text.contains("Video frame="));
}

#[test]
fn cps_tui_4_panel_dual_cpu_tate_224x384_hotkeys_and_savestate_rewind() {
    let factory = DefaultMachineFactory;
    let mut cfg = MachineLaunchConfig::new(SystemId::Cps, None);
    cfg.cps_board = Some(String::from("cps2"));
    let mut machine = factory.create(&cfg).unwrap();
    mount_launch_assets(&mut *machine, &cfg).unwrap();

    let mut app = TuiApp::new(
        machine,
        String::from("cps-synthetic-smoke.cps"),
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
    assert!(screen.contains("M68000"));
    assert!(screen.contains("[3] Memory Hex"));
    assert!(screen.contains("CPS-2 PPU / Scroll1-3 / Obj / Audio / EEPROM"));
    assert!(screen.contains("VID :"));
    assert!(screen.contains("SND :"));

    // Verify Kitty & Sixel pixel encoders succeed against live 384×224 CPS framebuffer.
    let rgba = app.composite_viewport_rgba().unwrap().unwrap();
    assert_eq!(
        (rgba.width, rgba.height),
        (u32::from(CPS_DISPLAY_WIDTH), u32::from(CPS_DISPLAY_HEIGHT))
    );
    let kitty = encode_kitty_rgba(&rgba.pixels, rgba.width, rgba.height, 40, 14, true);
    assert!(kitty.starts_with("\x1b_G"));
    let sixel = encode_sixel_rgba(&rgba.pixels, rgba.width, rgba.height);
    assert!(sixel.starts_with("\x1bP0;1;0q") && sixel.ends_with("\x1b\\"));

    // Cycle Dual-CPU via F3: M68000 -> Z80 (Sound) -> M68000.
    assert_eq!(app.selected_cpu_id, 0);
    app.handle_key(KeyEvent::new(KeyCode::F(3), KeyModifiers::NONE))
        .unwrap();
    assert_eq!(app.selected_cpu_id, 1);
    assert_eq!(app.inspector_cache.cpu_label, "Z80 (Sound)");
    app.handle_key(KeyEvent::new(KeyCode::F(3), KeyModifiers::NONE))
        .unwrap();
    assert_eq!(app.selected_cpu_id, 0);

    // Live hotkey F6 cycles TATE rotation (`384×224` -> `224×384` TATE CW -> `224×384` TATE CCW -> Normal).
    assert!(!app.cps_is_tate);
    app.handle_key(KeyEvent::new(KeyCode::F(6), KeyModifiers::NONE))
        .unwrap();
    assert!(app.cps_is_tate);
    app.step_frame().unwrap();
    let tate_rgba = app.composite_viewport_rgba().unwrap().unwrap();
    assert_eq!(
        (tate_rgba.width, tate_rgba.height),
        (
            u32::from(CPS_TATE_DISPLAY_WIDTH),
            u32::from(CPS_TATE_DISPLAY_HEIGHT)
        )
    );
    {
        let cps = app.machine.as_any().downcast_ref::<CpsMachine>().unwrap();
        assert_eq!(cps.config().rotation, CpsRotation::TateCw);
    }

    // Live hotkey F11 toggles HLE QSound echo.
    let init_echo = app.cps_qsound_echo;
    app.handle_key(KeyEvent::new(KeyCode::F(11), KeyModifiers::NONE))
        .unwrap();
    assert_eq!(app.cps_qsound_echo, !init_echo);

    // 6-button arcade inputs (`z`=LP, `e`=HP, `d`=HK, `w`=Coin) + SaveState + Rewind.
    app.handle_key(KeyEvent::new(KeyCode::Char('z'), KeyModifiers::NONE))
        .unwrap();
    app.handle_key(KeyEvent::new(KeyCode::Char('e'), KeyModifiers::NONE))
        .unwrap();
    app.handle_key(KeyEvent::new(KeyCode::Char('d'), KeyModifiers::NONE))
        .unwrap();
    app.handle_key(KeyEvent::new(KeyCode::Char('w'), KeyModifiers::NONE))
        .unwrap();
    app.step_frame().unwrap();
    assert_ne!(
        app.current_input.pad_buttons[0]
            & (cps_button_bits::LP
                | cps_button_bits::HP
                | cps_button_bits::HK
                | cps_button_bits::COIN),
        0
    );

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

#[test]
fn cps_eeprom_128b_and_board_nvram_8320b_save_reload_persistence() {
    const CPS_FULL_SAVE_BYTES: usize = CPS_EEPROM_BYTES + CPS_BOARD_NVRAM_BYTES;
    let dir = temp_test_dir("eeprom-nvram-8320");
    let factory = DefaultMachineFactory;
    let rom_path = dir.join("smoke.cps2");
    fs::write(
        &rom_path,
        build_synthetic_smoke_rom_for_board(CpsEffectiveBoard::Cps2),
    )
    .unwrap();

    // 1. Verify CLI `open_sized_save_storage` (backed by `GrowableHostSaveStorage`, default_len=128)
    //    auto-grows cleanly from deferred 128 B to full 8320 B (128 B EEPROM + 8 KiB Board NVRAM).
    let save_path = dir.join("board_full.eep");
    let mut initial_payload = vec![0xFFu8; CPS_FULL_SAVE_BYTES];
    // Custom 93C46 EEPROM sentinel at word 10 (bytes 20..22).
    initial_payload[20..22].copy_from_slice(&[0xBA, 0xBE]);
    // Distinct 8 KiB Board NVRAM sentinels across start, mid, and tail of NVRAM.
    initial_payload[CPS_EEPROM_BYTES..CPS_EEPROM_BYTES + 8].copy_from_slice(b"CPSNV_00");
    initial_payload[CPS_EEPROM_BYTES + 4096..CPS_EEPROM_BYTES + 4104].copy_from_slice(b"CPSNV_4K");
    initial_payload[CPS_FULL_SAVE_BYTES - 8..CPS_FULL_SAVE_BYTES].copy_from_slice(b"CPSNV_8K");

    {
        let mut storage =
            open_sized_save_storage(&save_path, true, CPS_EEPROM_BYTES as u64, 0xFF).unwrap();
        assert_eq!(storage.len(), CPS_EEPROM_BYTES as u64);
        assert!(!save_path.exists());
        assert_eq!(
            storage.write_at(0, &initial_payload).unwrap(),
            CPS_FULL_SAVE_BYTES
        );
        assert_eq!(storage.len(), CPS_FULL_SAVE_BYTES as u64);
        storage.flush().unwrap();
    }
    assert_eq!(fs::read(&save_path).unwrap().len(), CPS_FULL_SAVE_BYTES);

    // 2. Run live CPS-2 smoke ROM with `--save board_full.eep`: loads 8320 B, writes 0xC0DE to
    //    93C46 EEPROM word 0, flushes back to disk without truncating the 8 KiB Board NVRAM!
    execute_run(
        &RunArgs {
            system: None,
            media: vec![rom_path.to_string_lossy().into_owned()],
            save: Some(save_path.clone()),
            cps_board: Some(String::from("cps2")),
            frames: Some(10),
            ..Default::default()
        },
        &factory,
    )
    .unwrap();

    let persisted = fs::read(&save_path).unwrap();
    assert_eq!(
        persisted.len(),
        CPS_FULL_SAVE_BYTES,
        "CPS save flush must preserve full 8320 B (128 B EEPROM + 8 KiB Board NVRAM)"
    );
    assert_eq!(&persisted[0..2], &[0xC0, 0xDE]);
    assert_eq!(&persisted[20..22], &[0xBA, 0xBE]);
    assert_eq!(
        &persisted[CPS_EEPROM_BYTES..CPS_EEPROM_BYTES + 8],
        b"CPSNV_00"
    );
    assert_eq!(
        &persisted[CPS_EEPROM_BYTES + 4096..CPS_EEPROM_BYTES + 4104],
        b"CPSNV_4K"
    );
    assert_eq!(
        &persisted[CPS_FULL_SAVE_BYTES - 8..CPS_FULL_SAVE_BYTES],
        b"CPSNV_8K"
    );

    // 3. Reload into a fresh CpsMachine via `mount_launch_assets` and verify in-memory EEPROM + Board NVRAM.
    let mut cfg = MachineLaunchConfig::new(SystemId::Cps, Some(rom_path));
    cfg.cps_board = Some(String::from("cps2"));
    cfg.extra_media_slots = vec![(1, save_path)];
    let mut reloaded = factory.create(&cfg).unwrap();
    mount_launch_assets(&mut *reloaded, &cfg).unwrap();
    let cps = reloaded.as_any().downcast_ref::<CpsMachine>().unwrap();
    assert_eq!(cps.bus().eeprom.read_word(0), 0xC0DE);
    assert_eq!(cps.bus().eeprom.read_word(10), 0xBABE);
    assert!(cps.bus().eeprom.nvram_used);
    assert_eq!(&cps.bus().eeprom.nvram[0..8], b"CPSNV_00");
    assert_eq!(&cps.bus().eeprom.nvram[4096..4104], b"CPSNV_4K");
    assert_eq!(
        &cps.bus().eeprom.nvram[CPS_BOARD_NVRAM_BYTES - 8..CPS_BOARD_NVRAM_BYTES],
        b"CPSNV_8K"
    );

    let _ = fs::remove_dir_all(&dir);
}
