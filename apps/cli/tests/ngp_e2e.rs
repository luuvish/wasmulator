// SPDX-License-Identifier: MIT
//! End-to-end integration tests wiring `wasmulator-cli` against the real `wasmulator-ngp` core:
//! - `.ngp`/`.ngc`/`.npc` ROM auto-detection without `--system`, plus built-in clean-room HLE BIOS
//!   and synthetic Dual-CPU (TLCS-900/H + Z80A) / K1GE-K2GE / T6W28 + Dual DAC smoke boot
//! - Headless `run` (`160×152` PNG, 48 kHz stereo WAV, TLCS-900/H JSONL trace, `--profile auto|mono|color`,
//!   `--ngp-language en|jp`, `--ngp-lcd-color-correction`, `--ngp-mono-palette`, `--ngp-bios-mode`,
//!   Slot 1 sparse `NGF1` Flash `.ngf` diff persistence + reload, and BYO 64 KiB `ngp-bios` mount)
//! - `test-suite` (`tests/suites/ngp.toml`: all 4 required clean-room cases + `[determinism]`
//!   SaveState split-run & Dirty-Page Rewind round-trip via `tests/movies/ngp-smoke.wmov.jsonl`
//!   = 6/6 required PASS offline)
//! - `bench`, `movie` (WMOV v2 & legacy v1), `compare` (`trace`, `frame`, `audio`),
//!   `cheats` (`NgpCheatDecoder` Main RAM + Z80 RAM), `debug --gdb` Dual-CPU RSP wire session
//!   (Thread 1 TLCS-900/H `<architecture>tlcs900h</architecture>`, Thread 2 Z80A `<architecture>z80</architecture>`)
//!   and REPL, plus `tui` (4 panels, Kitty/Sixel/Half-Block, `F3` Dual-CPU switch, `F6` LCD-CC toggle,
//!   `F11` K1GE mono palette cycle, SaveState & Rewind).

#![cfg(feature = "sys-ngp")]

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
    mount_launch_assets, parse_cheat_specs, DefaultMachineFactory, MachineFactory,
    MachineLaunchConfig,
};
use wasmulator_cli::gdb::{
    frame_rsp_packet, parse_rsp_packet, run_interactive_repl, serve_gdb_io, TLCS900H_GDB_REGS,
};
use wasmulator_cli::media_io::{read_rgba_png, read_wav};
use wasmulator_cli::movie_cmd::convert_movie;
use wasmulator_cli::run::{execute_run, load_movie_file, run_machine};
use wasmulator_cli::test_suite::execute_test_suite;
use wasmulator_cli::tui::graphics::{encode_kitty_rgba, encode_sixel_rgba, GraphicsProtocol};
use wasmulator_cli::tui::state::TuiApp;
use wasmulator_cli::tui::ui::draw_tui;
use wasmulator_core_api::{InputFrame, SystemId, INPUT_FRAME_V1_BYTES};
use wasmulator_ngp::{
    build_clean_room_hle_bios, build_synthetic_mono_smoke_rom, build_synthetic_smoke_rom,
    ngp_button_bits, smoke_addrs, NgpMachine, NgpMonoPalette, NGP_BIOS_BYTES, NGP_DISPLAY_HEIGHT,
    NGP_DISPLAY_WIDTH,
};
use wasmulator_runtime::{
    CheatEngine, WmovMovie, WMOV_FORMAT_VERSION_V1, WMOV_HEADER_LEN, WMOV_MAGIC,
};

fn temp_test_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("wasmulator-ngp-e2e-{tag}-{}", std::process::id()));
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
fn ngp_autodetects_ngc_runs_flash_diff_persistence_and_byo_bios() {
    let dir = temp_test_dir("run-media");
    let factory = DefaultMachineFactory;
    let rom_ngc = build_synthetic_smoke_rom();
    let rom_path = dir.join("smoke.ngc");
    fs::write(&rom_path, &rom_ngc).unwrap();

    let png_path = dir.join("ngp-160x152.png");
    let wav_path = dir.join("ngp-audio.wav");
    let trace_path = dir.join("ngp-trace.jsonl");
    let ngf_path = dir.join("smoke.ngf");
    let smoke_movie = repo_root().join("tests/movies/ngp-smoke.wmov.jsonl");

    // 1. Run `.ngc` WITHOUT `--system`, replaying `ngp-smoke.wmov.jsonl` (which presses OPTION on
    //    frame 10 to trigger JEDEC Flash erase+program at `$27A000`), dumping PNG/WAV/trace/`.ngf`.
    let rep = execute_run(
        &RunArgs {
            system: None,
            media: vec![rom_path.to_string_lossy().into_owned()],
            save: Some(ngf_path.clone()),
            movie: Some(smoke_movie),
            profile: Some(String::from("color")),
            ngp_language: Some(String::from("en")),
            ngp_lcd_color_correction: Some(true),
            ngp_mono_palette: Some(String::from("grayscale")),
            ngp_bios_mode: Some(String::from("hle")),
            frames: Some(20),
            dump_frame: Some(png_path.clone()),
            dump_audio: Some(wav_path.clone()),
            dump_trace: Some(trace_path.clone()),
            ..Default::default()
        },
        &factory,
    )
    .unwrap();
    assert_eq!(rep.system, SystemId::Ngp);
    assert_eq!(rep.frames_executed, 20);
    assert!(rep.total_cycles > 0);
    assert!(rep.trace_records_written > 0);
    assert_ne!(rep.final_frame_hash.unwrap_or(0), 0);

    let img = read_rgba_png(&png_path).unwrap();
    assert_eq!(
        (img.width, img.height),
        (u32::from(NGP_DISPLAY_WIDTH), u32::from(NGP_DISPLAY_HEIGHT))
    );
    let wav = read_wav(&wav_path).unwrap();
    assert_eq!(wav.sample_rate_hz, 48_000);
    assert_eq!(wav.channels, 2);
    assert!(!wav.samples.is_empty());

    let trace_text = fs::read_to_string(&trace_path).unwrap();
    let parsed_trace = parse_trace_text(&trace_text).unwrap();
    assert!(!parsed_trace.is_empty());
    let first_line = trace_text.lines().next().unwrap();
    assert!(first_line.contains("\"xwa\":"));
    assert!(first_line.contains("\"xsp\":"));

    // 2. Verify sparse `NGF1` Flash diff persisted to Slot 1 `.ngf` and reloads cleanly.
    assert!(ngf_path.is_file(), "NGP sparse Flash .ngf file must flush");
    let ngf_bytes = fs::read(&ngf_path).unwrap();
    assert!(ngf_bytes.len() > 8, "NGF1 diff payload must be non-empty");
    assert_eq!(
        &ngf_bytes[0..4],
        b"NGF1",
        "NGP Flash diff must start with NGF1"
    );

    let mut reload_cfg = MachineLaunchConfig::new(SystemId::Ngp, Some(rom_path.clone()));
    reload_cfg.extra_media_slots = vec![(1, ngf_path.clone())];
    let mut reloaded = factory.create(&reload_cfg).unwrap();
    mount_launch_assets(&mut *reloaded, &reload_cfg).unwrap();
    let insp = reloaded.inspector().expect("NGP DebugInspector");
    let mut flash_probe = [0u8; 2];
    assert_eq!(
        insp.read_memory(2, smoke_addrs::FLASH_SAVE_ADDR, &mut flash_probe),
        2
    );
    assert!(flash_probe[0] >= 1, "FLASH_SAVE_COUNT must persist in NGF1");
    assert_eq!(
        flash_probe[1], 0x5A,
        "Flash magic byte 0x5A must persist in NGF1"
    );

    // 3. Verify Mono `.ngp` auto-detection + K1GE green palette + JP language.
    let mono_path = dir.join("smoke_mono.ngp");
    fs::write(&mono_path, build_synthetic_mono_smoke_rom()).unwrap();
    let rep_mono = execute_run(
        &RunArgs {
            system: None,
            media: vec![mono_path.to_string_lossy().into_owned()],
            profile: Some(String::from("mono")),
            ngp_language: Some(String::from("jp")),
            no_ngp_lcd_color_correction: true,
            ngp_mono_palette: Some(String::from("k1ge-green")),
            frames: Some(10),
            ..Default::default()
        },
        &factory,
    )
    .unwrap();
    assert_eq!(rep_mono.system, SystemId::Ngp);
    assert_eq!(rep_mono.frames_executed, 10);

    // 4. Verify BYO 64 KiB `ngp-bios` mount with `--ngp-bios-mode bios`.
    let bios_bytes = build_clean_room_hle_bios();
    assert_eq!(bios_bytes.len(), NGP_BIOS_BYTES);
    let bios_path = dir.join("ngp_bios.rom");
    fs::write(&bios_path, &bios_bytes).unwrap();
    let rep_bios = execute_run(
        &RunArgs {
            system: Some(String::from("ngp")),
            media: vec![rom_path.to_string_lossy().into_owned()],
            firmware: vec![format!("ngp-bios={}", bios_path.display())],
            ngp_bios_mode: Some(String::from("bios")),
            frames: Some(10),
            ..Default::default()
        },
        &factory,
    )
    .unwrap();
    assert_eq!(rep_bios.system, SystemId::Ngp);
    assert_eq!(rep_bios.frames_executed, 10);
    assert_ne!(rep_bios.final_frame_hash.unwrap_or(0), 0);

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn ngp_test_suite_manifest_passes_all_6_required_and_determinism_offline() {
    let dir = temp_test_dir("test-suite");
    let manifest_path = repo_root().join("tests/suites/ngp.toml");
    let json_out = dir.join("ngp-suite-report.json");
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

    assert_eq!(report.system, "ngp");
    assert!(
        report.all_required_passed(),
        "expected all 6 required NGP suite cases + determinism to pass: {:#?}",
        report.outcomes
    );
    assert_eq!(report.passed_required, 6);
    assert_eq!(report.failed_required, 0);

    for expected in [
        "determinism-savestate-split-run",
        "determinism-rewind-round-trip",
        "ngp-smoke-color-k2ge-hle-en-120f",
        "ngp-smoke-mono-k1ge-jp-120f",
        "ngp-smoke-flash-rtc-persistence-120f",
        "ngp-smoke-k2ge-microdma-t6w28-180f",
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
fn ngp_bench_runs_synthetic_smoke_with_json_output() {
    let dir = temp_test_dir("bench");
    let factory = DefaultMachineFactory;
    let json_path = dir.join("ngp-bench.json");

    let rep = execute_bench(
        &BenchArgs {
            system: Some(String::from("ngp")),
            frames: 15,
            warmup: 3,
            json_out: Some(json_path.clone()),
            ..Default::default()
        },
        &factory,
    )
    .unwrap();
    assert_eq!(rep.system, "ngp");
    assert_eq!(rep.media, "ngp-synthetic-smoke.ngc");
    assert_eq!(rep.frames, 15);
    assert!(rep.fps > 0.0);
    assert!(rep.realtime_multiplier > 0.0);
    assert_ne!(rep.final_frame_hash, "0000000000000000");
    assert!(json_path.is_file());

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn ngp_movie_conversion_v1_v2_and_replay_determinism() {
    let dir = temp_test_dir("movie");
    let factory = DefaultMachineFactory;

    let smoke_jsonl = repo_root().join("tests/movies/ngp-smoke.wmov.jsonl");
    let bin_path = dir.join("ngp-smoke.wmov");
    let roundtrip_jsonl = dir.join("ngp-smoke-rt.wmov.jsonl");

    convert_movie(MovieAction::Import, &smoke_jsonl, &bin_path).unwrap();
    convert_movie(MovieAction::Export, &bin_path, &roundtrip_jsonl).unwrap();

    let mov_orig = load_movie_file(&smoke_jsonl).unwrap();
    let mov_bin = load_movie_file(&bin_path).unwrap();
    let mov_rt = load_movie_file(&roundtrip_jsonl).unwrap();
    assert_eq!(mov_orig.header.system_id, SystemId::Ngp);
    assert_eq!(mov_bin.header.system_id, SystemId::Ngp);
    assert_eq!(mov_orig.total_frames(), 120);
    assert_eq!(mov_bin.total_frames(), 120);
    assert_eq!(mov_rt.total_frames(), 120);
    for f in 0..120 {
        assert_eq!(mov_orig.frame_at(f), mov_bin.frame_at(f));
        assert_eq!(mov_orig.frame_at(f), mov_rt.frame_at(f));
    }

    // Legacy WMOV v1 with SystemId::Ngp (21) upgrades cleanly.
    let mut v1_bytes = vec![0u8; WMOV_HEADER_LEN];
    v1_bytes[0..4].copy_from_slice(&WMOV_MAGIC);
    v1_bytes[4..6].copy_from_slice(&WMOV_FORMAT_VERSION_V1.to_le_bytes());
    v1_bytes[8..10].copy_from_slice(&(SystemId::Ngp as u16).to_le_bytes());
    v1_bytes[108..116].copy_from_slice(&2u64.to_le_bytes());
    let mut f0 = InputFrame::neutral();
    f0.pad_buttons[0] = ngp_button_bits::UP | ngp_button_bits::A | ngp_button_bits::OPTION;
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
    assert_eq!(v1_mov.header.system_id, SystemId::Ngp);
    assert_eq!(v1_mov.total_frames(), 2);
    assert_eq!(
        v1_mov.frame_at(0).unwrap().pad_buttons[0],
        f0.pad_buttons[0]
    );

    let run1 = execute_run(
        &RunArgs {
            system: Some(String::from("ngp")),
            movie: Some(bin_path.clone()),
            frames: Some(30),
            ..Default::default()
        },
        &factory,
    )
    .unwrap();
    let run2 = execute_run(
        &RunArgs {
            system: Some(String::from("ngp")),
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
fn ngp_compare_trace_frame_and_audio_modes() {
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
                system: Some(String::from("ngp")),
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
    assert!(trep.passed, "NGP trace compare failed: {}", trep.summary);

    let fa = read_rgba_png(&png_a).unwrap();
    let fb = read_rgba_png(&png_b).unwrap();
    let frep = compare_frames(&fa, &fb, &FrameCompareConfig::default()).unwrap();
    assert!(
        frep.passed && frep.exact_match,
        "NGP frame compare failed: {}",
        frep.summary
    );

    let aa = read_wav(&wav_a).unwrap();
    let ab = read_wav(&wav_b).unwrap();
    let arep = compare_audio(&aa, &ab, &AudioCompareConfig::default()).unwrap();
    assert!(arep.passed, "NGP audio compare failed: {}", arep.summary);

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
fn ngp_cheats_mutate_main_ram_and_z80_ram() {
    let dir = temp_test_dir("cheats");
    let cheat_file = dir.join("ngp.cht");
    fs::write(
        &cheat_file,
        "# Clean-room NGP TLCS-900/H Main RAM + Z80 RAM cheats\n\
         004300:64\n\
         004302=CAFE\n\
         Z80:0020:5A\n",
    )
    .unwrap();

    let factory = DefaultMachineFactory;
    let cfg = MachineLaunchConfig::new(SystemId::Ngp, None);
    let mut machine = factory.create(&cfg).unwrap();
    mount_launch_assets(&mut *machine, &cfg).unwrap();

    let cheats = parse_cheat_specs(
        SystemId::Ngp,
        &[format!("@{}", cheat_file.to_string_lossy())],
    )
    .unwrap();
    assert_eq!(cheats.table().entries().len(), 3);

    let _ = run_machine(
        &mut *machine,
        &RunArgs {
            system: Some(String::from("ngp")),
            frames: Some(2),
            ..Default::default()
        },
        &cheats,
    )
    .unwrap();

    let insp = machine.inspector().expect("NGP DebugInspector");
    let mut ram = [0u8; 4];
    assert_eq!(insp.read_memory(0, 0x0300, &mut ram), 4);
    assert_eq!(ram[0], 0x64);
    assert_eq!(&ram[2..4], &[0xFE, 0xCA]);

    let mut z80_byte = [0u8; 1];
    assert_eq!(insp.read_memory(1, 0x0020, &mut z80_byte), 1);
    assert_eq!(z80_byte[0], 0x5A);

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn ngp_dual_cpu_gdb_rsp_wire_session_and_repl() {
    let factory = DefaultMachineFactory;
    let cfg = MachineLaunchConfig::new(SystemId::Ngp, None);
    let mut machine = factory.create(&cfg).unwrap();
    mount_launch_assets(&mut *machine, &cfg).unwrap();

    let mut client_wire = Vec::new();
    for cmd in [
        "?",
        "qSupported",
        "qfThreadInfo",
        // Thread 1: TLCS-900/H
        "Hg1",
        "qXfer:features:read:target.xml:0,4000",
        "g",
        "P0=efbeadde", // XWA = 0xDEADBEEF (LE)
        "p0",
        "M004400,4:11223344",
        "m004400,4",
        // Thread 2: Z80A Sound CPU
        "Hg2",
        "qC",
        "qXfer:features:read:target.xml:0,4000",
        "M0010,2:abcd",
        "m0010,2",
        // Switch back to TLCS-900/H, set BP, step, clear BP, detach
        "Hg1",
        "Z0,200040,1",
        "s",
        "z0,200040,1",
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

    let tlcs_g_hex_len: usize = TLCS900H_GDB_REGS
        .iter()
        .map(|&(_, _, bits)| (usize::from(bits) / 8) * 2)
        .sum();
    assert_eq!(replies[0], "S05");
    assert_eq!(replies[2], "m1,2");
    assert_eq!(replies[3], "OK");
    assert!(replies[4].contains("<architecture>tlcs900h</architecture>"));
    assert_eq!(replies[5].len(), tlcs_g_hex_len);
    assert_eq!(replies[6], "OK");
    assert_eq!(replies[7], "efbeadde");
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

    let script = "cpu\nregs\ncpu z80\nregs\ncpu tlcs900h\nstep 1\nvideo\nquit\n";
    let mut repl_out = Vec::new();
    run_interactive_repl(&mut *machine, Cursor::new(script), &mut repl_out).unwrap();
    let text = String::from_utf8(repl_out).unwrap();
    assert!(text.contains("TLCS-900/H"));
    assert!(text.contains("Z80A"));
    assert!(text.contains("Video frame="));
}

#[test]
fn ngp_tui_4_panel_dual_cpu_hotkeys_controls_and_savestate_rewind() {
    let factory = DefaultMachineFactory;
    let cfg = MachineLaunchConfig::new(SystemId::Ngp, None);
    let mut machine = factory.create(&cfg).unwrap();
    mount_launch_assets(&mut *machine, &cfg).unwrap();

    let mut app = TuiApp::new(
        machine,
        String::from("ngp-synthetic-smoke.ngc"),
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
    assert!(screen.contains("TLCS-900/H"));
    assert!(screen.contains("[3] Memory Hex"));
    assert!(screen.contains("K1GE/K2GE / Plane1-2 / Spr / T6W28+DAC"));
    assert!(screen.contains("VID :"));
    assert!(screen.contains("SND :"));

    // Verify Kitty & Sixel pixel encoders against live 160×152 NGPC framebuffer.
    let rgba = app.composite_viewport_rgba().unwrap().unwrap();
    assert_eq!(
        (rgba.width, rgba.height),
        (u32::from(NGP_DISPLAY_WIDTH), u32::from(NGP_DISPLAY_HEIGHT))
    );
    let kitty = encode_kitty_rgba(&rgba.pixels, rgba.width, rgba.height, 40, 14, true);
    assert!(kitty.starts_with("\x1b_G"));
    let sixel = encode_sixel_rgba(&rgba.pixels, rgba.width, rgba.height);
    assert!(sixel.starts_with("\x1bP0;1;0q") && sixel.ends_with("\x1b\\"));

    // Cycle Dual-CPU via F3: TLCS-900/H -> Z80A (Sound) -> TLCS-900/H.
    assert_eq!(app.selected_cpu_id, 0);
    app.handle_key(KeyEvent::new(KeyCode::F(3), KeyModifiers::NONE))
        .unwrap();
    assert_eq!(app.selected_cpu_id, 1);
    assert_eq!(app.inspector_cache.cpu_label, "Z80A (Sound)");
    app.handle_key(KeyEvent::new(KeyCode::F(3), KeyModifiers::NONE))
        .unwrap();
    assert_eq!(app.selected_cpu_id, 0);

    // Live hotkey F6 toggles LCD color correction; F11 cycles K1GE mono palette.
    let prev_cc = app.ngp_lcd_cc;
    app.handle_key(KeyEvent::new(KeyCode::F(6), KeyModifiers::NONE))
        .unwrap();
    assert_eq!(app.ngp_lcd_cc, !prev_cc);

    app.handle_key(KeyEvent::new(KeyCode::F(11), KeyModifiers::NONE))
        .unwrap();
    {
        let ngp = app.machine.as_any().downcast_ref::<NgpMachine>().unwrap();
        assert_eq!(ngp.config().mono_palette, NgpMonoPalette::K1geGreen);
    }

    // Handheld inputs (`Up`=0, `z`=A bit 4, `x`=B bit 5, `Enter`=Option bit 6).
    app.handle_key(KeyEvent::new(KeyCode::Up, KeyModifiers::NONE))
        .unwrap();
    app.handle_key(KeyEvent::new(KeyCode::Char('z'), KeyModifiers::NONE))
        .unwrap();
    app.handle_key(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE))
        .unwrap();
    app.step_frame().unwrap();
    assert_ne!(
        app.current_input.pad_buttons[0]
            & (ngp_button_bits::UP | ngp_button_bits::A | ngp_button_bits::OPTION),
        0
    );

    // SaveState + Rewind round-trip.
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
