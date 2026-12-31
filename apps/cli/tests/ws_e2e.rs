// SPDX-License-Identifier: MIT
//! End-to-end integration tests wiring `wasmulator-cli` against the real `wasmulator-ws` core:
//! - `.ws`/`.wsc` ROM auto-detection without `--system`, plus built-in clean-room synthetic
//!   NEC V30MZ / Scanline PPU / 4-ch Wavetable + Hyper Voice / Bandai 2001-2003 smoke boot
//! - Headless `run` (`224×144` Horizontal & `144×224` `--ws-orientation vertical` TATE PNG,
//!   48 kHz stereo WAV, V30MZ 16-bit x86 JSONL trace, `--profile auto|mono|color|swancrystal`,
//!   `--ws-auto-rotate-controls`, `--ws-lcd-color-correction`, `--ws-lcd-persistence`,
//!   `--ws-mono-palette classic|grayscale|amber`, Slot 1 SRAM `.sav` persistence verifying `0x5753`,
//!   and BYO 8 KiB `ws-boot` mount)
//! - `test-suite` (`tests/suites/ws.toml`: all 5 required clean-room cases + `[determinism]`
//!   SaveState split-run & Dirty-Page Rewind round-trip via `tests/movies/ws-smoke.wmov.jsonl`
//!   = 7/7 required PASS offline)
//! - `bench`, `movie` (WMOV v2 & legacy v1), `compare` (`trace`, `frame`, `audio`),
//!   `cheats` (`WsCheatDecoder` IRAM + Cart SRAM), `debug --gdb` (`<architecture>i8086</architecture>`
//!   RSP wire session + REPL), and `tui` (4 panels, Kitty/Sixel/Half-Block, `F6` live `224×144` <->
//!   `144×224` TATE toggle, `F11` mono palette cycle, `F12` LCD-CC toggle, dual-D-pad X1-4/Y1-4
//!   controls, SaveState & Rewind).

#![cfg(feature = "sys-ws")]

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
    frame_rsp_packet, parse_rsp_packet, run_interactive_repl, serve_gdb_io, WS_X86_GDB_REGS,
};
use wasmulator_cli::media_io::{read_rgba_png, read_wav};
use wasmulator_cli::movie_cmd::convert_movie;
use wasmulator_cli::run::{execute_run, load_movie_file, run_machine};
use wasmulator_cli::test_suite::execute_test_suite;
use wasmulator_cli::tui::graphics::{encode_kitty_rgba, encode_sixel_rgba, GraphicsProtocol};
use wasmulator_cli::tui::state::TuiApp;
use wasmulator_cli::tui::ui::draw_tui;
use wasmulator_core_api::{InputFrame, SystemId, INPUT_FRAME_V1_BYTES};
use wasmulator_runtime::{
    CheatEngine, WmovMovie, WMOV_FORMAT_VERSION_V1, WMOV_HEADER_LEN, WMOV_MAGIC,
};
use wasmulator_ws::{
    build_synthetic_smoke_rom, build_synthetic_smoke_rom_with_options, ws_button_bits, WsMachine,
    WsMonoPalette, WsOrientation, WS_BOOT_COLOR_BYTES, WS_DISPLAY_HEIGHT, WS_DISPLAY_WIDTH,
    WS_TATE_DISPLAY_HEIGHT, WS_TATE_DISPLAY_WIDTH,
};

fn temp_test_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("wasmulator-ws-e2e-{tag}-{}", std::process::id()));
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

/// Builds a minimal clean-room 8 KiB Color Boot ROM that unlocks `$A0` bit 0 (unmaps Boot ROM)
/// and far-jumps straight to the cartridge reset vector (`FFFF:0000`).
fn build_synthetic_ws_color_boot_rom() -> Vec<u8> {
    let mut rom = vec![0x90u8; WS_BOOT_COLOR_BYTES];
    // At offset 0x1FF0 (F000:FFF0 = reset vector):
    //   B0 03        mov al, 0x03  (bit 0 = boot lock/unmap, bit 1 = color)
    //   E6 A0        out 0xA0, al
    //   EA 00 00 FF FF  jmp far 0xFFFF:0x0000
    let entry = WS_BOOT_COLOR_BYTES - 16;
    rom[entry..entry + 9].copy_from_slice(&[0xB0, 0x03, 0xE6, 0xA0, 0xEA, 0x00, 0x00, 0xFF, 0xFF]);
    rom
}

#[test]
fn ws_autodetects_wsc_runs_horizontal_and_tate_144x224_sram_and_byo_boot() {
    let dir = temp_test_dir("run-media");
    let factory = DefaultMachineFactory;
    let rom_wsc = build_synthetic_smoke_rom();
    let rom_path = dir.join("smoke.wsc");
    fs::write(&rom_path, &rom_wsc).unwrap();

    let png_horiz = dir.join("ws-224x144.png");
    let wav_path = dir.join("ws-audio.wav");
    let trace_path = dir.join("ws-trace.jsonl");
    let save_path = dir.join("smoke.sav");

    // 1. Run `.wsc` WITHOUT `--system`, dumping 224×144 PNG, 48 kHz WAV, V30MZ trace, and `.sav`.
    let rep = execute_run(
        &RunArgs {
            system: None,
            media: vec![rom_path.to_string_lossy().into_owned()],
            save: Some(save_path.clone()),
            profile: Some(String::from("swancrystal")),
            ws_orientation: Some(String::from("horizontal")),
            ws_auto_rotate_controls: Some(true),
            ws_lcd_color_correction: Some(true),
            ws_lcd_persistence: Some(false),
            ws_mono_palette: Some(String::from("amber")),
            frames: Some(12),
            dump_frame: Some(png_horiz.clone()),
            dump_audio: Some(wav_path.clone()),
            dump_trace: Some(trace_path.clone()),
            ..Default::default()
        },
        &factory,
    )
    .unwrap();
    assert_eq!(rep.system, SystemId::Ws);
    assert_eq!(rep.frames_executed, 12);
    assert!(rep.total_cycles > 0);
    assert!(rep.trace_records_written > 0);
    assert_ne!(rep.final_frame_hash.unwrap_or(0), 0);

    let img_horiz = read_rgba_png(&png_horiz).unwrap();
    assert_eq!(
        (img_horiz.width, img_horiz.height),
        (u32::from(WS_DISPLAY_WIDTH), u32::from(WS_DISPLAY_HEIGHT))
    );
    let wav = read_wav(&wav_path).unwrap();
    assert_eq!(wav.sample_rate_hz, 48_000);
    assert_eq!(wav.channels, 2);
    assert!(!wav.samples.is_empty());

    let trace_text = fs::read_to_string(&trace_path).unwrap();
    let parsed_trace = parse_trace_text(&trace_text).unwrap();
    assert!(!parsed_trace.is_empty());
    let first_line = trace_text.lines().next().unwrap();
    assert!(first_line.contains("\"ax\":"));
    assert!(first_line.contains("\"cs\":"));

    // 2. Verify Cart SRAM persisted `0x5753` ("SW" / "WS" signature) to Slot 1 `.sav`.
    assert!(save_path.is_file(), "WS Cart SRAM .sav file must flush");
    let sram_bytes = fs::read(&save_path).unwrap();
    assert!(sram_bytes.len() >= 2);
    assert_eq!(
        &sram_bytes[0..2],
        &0x5753u16.to_le_bytes(),
        "WS smoke Cart SRAM signature 0x5753 must persist"
    );

    // Reload `.sav` into a fresh machine and verify SRAM bytes are restored.
    let mut reload_cfg = MachineLaunchConfig::new(SystemId::Ws, Some(rom_path.clone()));
    reload_cfg.extra_media_slots = vec![(1, save_path.clone())];
    let mut reloaded = factory.create(&reload_cfg).unwrap();
    mount_launch_assets(&mut *reloaded, &reload_cfg).unwrap();
    let ws = reloaded.as_any().downcast_ref::<WsMachine>().unwrap();
    assert_eq!(&ws.bus().cart.sram[0..2], &0x5753u16.to_le_bytes());

    // 3. Verify Mono `.ws` auto-detection + Vertical TATE `144×224` PNG output.
    let rom_mono = build_synthetic_smoke_rom_with_options(false, true, 0x02, false);
    let mono_path = dir.join("smoke_tate.ws");
    fs::write(&mono_path, &rom_mono).unwrap();
    let png_tate = dir.join("ws-tate-144x224.png");
    let rep_tate = execute_run(
        &RunArgs {
            system: None,
            media: vec![mono_path.to_string_lossy().into_owned()],
            profile: Some(String::from("mono")),
            ws_orientation: Some(String::from("vertical")),
            ws_lcd_persistence: Some(true),
            ws_mono_palette: Some(String::from("classic")),
            frames: Some(12),
            dump_frame: Some(png_tate.clone()),
            ..Default::default()
        },
        &factory,
    )
    .unwrap();
    assert_eq!(rep_tate.system, SystemId::Ws);
    let img_tate = read_rgba_png(&png_tate).unwrap();
    assert_eq!(
        (img_tate.width, img_tate.height),
        (
            u32::from(WS_TATE_DISPLAY_WIDTH),
            u32::from(WS_TATE_DISPLAY_HEIGHT)
        )
    );

    // 4. Verify BYO 8 KiB `ws-boot` firmware mount & clean execution into cartridge.
    let boot_path = dir.join("ws_boot_color.rom");
    fs::write(&boot_path, build_synthetic_ws_color_boot_rom()).unwrap();
    let rep_boot = execute_run(
        &RunArgs {
            system: Some(String::from("ws")),
            media: vec![rom_path.to_string_lossy().into_owned()],
            firmware: vec![format!("ws-boot={}", boot_path.display())],
            profile: Some(String::from("color")),
            frames: Some(8),
            ..Default::default()
        },
        &factory,
    )
    .unwrap();
    assert_eq!(rep_boot.system, SystemId::Ws);
    assert_eq!(rep_boot.frames_executed, 8);

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn ws_test_suite_manifest_passes_all_7_required_and_determinism_offline() {
    let dir = temp_test_dir("test-suite");
    let manifest_path = repo_root().join("tests/suites/ws.toml");
    let json_out = dir.join("ws-suite-report.json");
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

    assert_eq!(report.system, "ws");
    assert!(
        report.all_required_passed(),
        "expected all 7 required WS suite cases + determinism to pass: {:#?}",
        report.outcomes
    );
    assert_eq!(report.passed_required, 7);
    assert_eq!(report.failed_required, 0);

    for expected in [
        "determinism-savestate-split-run",
        "determinism-rewind-round-trip",
        "ws-smoke-color-horiz-120f",
        "ws-smoke-mono-8shade-window-120f",
        "ws-smoke-color-tate-vert-120f",
        "ws-smoke-swancrystal-lcd-cc-120f",
        "ws-smoke-color-raw-bandai2003-180f",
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
fn ws_bench_runs_synthetic_smoke_with_json_output() {
    let dir = temp_test_dir("bench");
    let factory = DefaultMachineFactory;
    let json_path = dir.join("ws-bench.json");

    let rep = execute_bench(
        &BenchArgs {
            system: Some(String::from("ws")),
            frames: 15,
            warmup: 3,
            json_out: Some(json_path.clone()),
            ..Default::default()
        },
        &factory,
    )
    .unwrap();
    assert_eq!(rep.system, "ws");
    assert_eq!(rep.media, "ws-synthetic-smoke.wsc");
    assert_eq!(rep.frames, 15);
    assert!(rep.fps > 0.0);
    assert!(rep.realtime_multiplier > 0.0);
    assert_ne!(rep.final_frame_hash, "0000000000000000");
    assert!(json_path.is_file());

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn ws_movie_conversion_v1_v2_and_replay_determinism() {
    let dir = temp_test_dir("movie");
    let factory = DefaultMachineFactory;

    let smoke_jsonl = repo_root().join("tests/movies/ws-smoke.wmov.jsonl");
    let bin_path = dir.join("ws-smoke.wmov");
    let roundtrip_jsonl = dir.join("ws-smoke-rt.wmov.jsonl");

    convert_movie(MovieAction::Import, &smoke_jsonl, &bin_path).unwrap();
    convert_movie(MovieAction::Export, &bin_path, &roundtrip_jsonl).unwrap();

    let mov_orig = load_movie_file(&smoke_jsonl).unwrap();
    let mov_bin = load_movie_file(&bin_path).unwrap();
    let mov_rt = load_movie_file(&roundtrip_jsonl).unwrap();
    assert_eq!(mov_orig.header.system_id, SystemId::Ws);
    assert_eq!(mov_bin.header.system_id, SystemId::Ws);
    assert_eq!(mov_orig.total_frames(), 120);
    assert_eq!(mov_bin.total_frames(), 120);
    assert_eq!(mov_rt.total_frames(), 120);
    for f in 0..120 {
        assert_eq!(mov_orig.frame_at(f), mov_bin.frame_at(f));
        assert_eq!(mov_orig.frame_at(f), mov_rt.frame_at(f));
    }

    // Legacy WMOV v1 with SystemId::Ws (20) upgrades cleanly.
    let mut v1_bytes = vec![0u8; WMOV_HEADER_LEN];
    v1_bytes[0..4].copy_from_slice(&WMOV_MAGIC);
    v1_bytes[4..6].copy_from_slice(&WMOV_FORMAT_VERSION_V1.to_le_bytes());
    v1_bytes[8..10].copy_from_slice(&(SystemId::Ws as u16).to_le_bytes());
    v1_bytes[108..116].copy_from_slice(&2u64.to_le_bytes());
    let mut f0 = InputFrame::neutral();
    f0.pad_buttons[0] = ws_button_bits::X1 | ws_button_bits::A | ws_button_bits::START;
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
    assert_eq!(v1_mov.header.system_id, SystemId::Ws);
    assert_eq!(v1_mov.total_frames(), 2);
    assert_eq!(
        v1_mov.frame_at(0).unwrap().pad_buttons[0],
        f0.pad_buttons[0]
    );

    let run1 = execute_run(
        &RunArgs {
            system: Some(String::from("ws")),
            movie: Some(bin_path.clone()),
            frames: Some(30),
            ..Default::default()
        },
        &factory,
    )
    .unwrap();
    let run2 = execute_run(
        &RunArgs {
            system: Some(String::from("ws")),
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
fn ws_compare_trace_frame_and_audio_modes() {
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
                system: Some(String::from("ws")),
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
    assert!(trep.passed, "WS trace compare failed: {}", trep.summary);

    let fa = read_rgba_png(&png_a).unwrap();
    let fb = read_rgba_png(&png_b).unwrap();
    let frep = compare_frames(&fa, &fb, &FrameCompareConfig::default()).unwrap();
    assert!(
        frep.passed && frep.exact_match,
        "WS frame compare failed: {}",
        frep.summary
    );

    let aa = read_wav(&wav_a).unwrap();
    let ab = read_wav(&wav_b).unwrap();
    let arep = compare_audio(&aa, &ab, &AudioCompareConfig::default()).unwrap();
    assert!(arep.passed, "WS audio compare failed: {}", arep.summary);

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
fn ws_cheats_mutate_iram_and_cart_sram() {
    let dir = temp_test_dir("cheats");
    let cheat_file = dir.join("ws.cht");
    fs::write(
        &cheat_file,
        "# Clean-room WonderSwan IRAM + Cart SRAM cheats\n\
         0200:99\n\
         0202=CAFE\n\
         SRAM:0020:5A\n",
    )
    .unwrap();

    let factory = DefaultMachineFactory;
    let cfg = MachineLaunchConfig::new(SystemId::Ws, None);
    let mut machine = factory.create(&cfg).unwrap();
    mount_launch_assets(&mut *machine, &cfg).unwrap();

    let cheats = parse_cheat_specs(
        SystemId::Ws,
        &[format!("@{}", cheat_file.to_string_lossy())],
    )
    .unwrap();
    assert_eq!(cheats.table().entries().len(), 3);

    let _ = run_machine(
        &mut *machine,
        &RunArgs {
            system: Some(String::from("ws")),
            frames: Some(2),
            ..Default::default()
        },
        &cheats,
    )
    .unwrap();

    let insp = machine.inspector().expect("WS DebugInspector");
    let mut iram = [0u8; 4];
    assert_eq!(insp.read_memory(0, 0x0200, &mut iram), 4);
    assert_eq!(iram[0], 0x99);
    assert_eq!(&iram[2..4], &[0xFE, 0xCA]);

    let mut sram = [0u8; 1];
    assert_eq!(insp.read_memory(1, 0x0020, &mut sram), 1);
    assert_eq!(sram[0], 0x5A);

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn ws_gdb_rsp_wire_session_and_repl() {
    let factory = DefaultMachineFactory;
    let cfg = MachineLaunchConfig::new(SystemId::Ws, None);
    let mut machine = factory.create(&cfg).unwrap();
    mount_launch_assets(&mut *machine, &cfg).unwrap();

    let mut client_wire = Vec::new();
    for cmd in [
        "?",
        "qSupported",
        "qfThreadInfo",
        "Hg1",
        "qXfer:features:read:target.xml:0,4000",
        "g",
        "P0=3412", // AX = 0x1234 (16-bit LE)
        "p0",
        "M0300,4:aabbccdd",
        "m0300,4",
        "Z0,000100,1",
        "s",
        "z0,000100,1",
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
    assert_eq!(replies[2], "m1");
    assert_eq!(replies[3], "OK");
    assert!(replies[4].contains("<architecture>i8086</architecture>"));
    assert_eq!(replies[5].len(), WS_X86_GDB_REGS.len() * 4);
    assert_eq!(replies[6], "OK");
    assert_eq!(replies[7], "3412");
    assert_eq!(replies[8], "OK");
    assert_eq!(replies[9], "aabbccdd");
    assert_eq!(replies[10], "OK");
    assert_eq!(replies[11], "S05");
    assert_eq!(replies[12], "OK");
    assert_eq!(replies[13], "OK");

    let script = "cpu\nregs\ndisasm\nstep 1\nvideo\nquit\n";
    let mut repl_out = Vec::new();
    run_interactive_repl(&mut *machine, Cursor::new(script), &mut repl_out).unwrap();
    let text = String::from_utf8(repl_out).unwrap();
    assert!(text.contains("V30MZ"));
    assert!(text.contains("AX="));
    assert!(text.contains("Video frame="));
}

#[test]
fn ws_tui_4_panel_tate_144x224_hotkeys_controls_and_savestate_rewind() {
    let factory = DefaultMachineFactory;
    let cfg = MachineLaunchConfig::new(SystemId::Ws, None);
    let mut machine = factory.create(&cfg).unwrap();
    mount_launch_assets(&mut *machine, &cfg).unwrap();

    let mut app = TuiApp::new(
        machine,
        String::from("ws-synthetic-smoke.wsc"),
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
    assert!(screen.contains("V30MZ"));
    assert!(screen.contains("[3] Memory Hex"));
    assert!(screen.contains("WS PPU / Scr1-2 / Spr / 4Ch+HyperVoice / TATE"));
    assert!(screen.contains("VID :"));
    assert!(screen.contains("SND :"));

    // Verify Kitty & Sixel encoders on live 224×144 horizontal framebuffer.
    let rgba = app.composite_viewport_rgba().unwrap().unwrap();
    assert_eq!(
        (rgba.width, rgba.height),
        (u32::from(WS_DISPLAY_WIDTH), u32::from(WS_DISPLAY_HEIGHT))
    );
    let kitty = encode_kitty_rgba(&rgba.pixels, rgba.width, rgba.height, 40, 14, true);
    assert!(kitty.starts_with("\x1b_G"));
    let sixel = encode_sixel_rgba(&rgba.pixels, rgba.width, rgba.height);
    assert!(sixel.starts_with("\x1bP0;1;0q") && sixel.ends_with("\x1b\\"));

    // Live hotkey F6 cycles orientation Auto -> Vertical (TATE 144×224).
    assert!(!app.ws_is_vertical);
    app.handle_key(KeyEvent::new(KeyCode::F(6), KeyModifiers::NONE))
        .unwrap();
    assert!(app.ws_is_vertical);
    app.step_frame().unwrap();
    let tate_rgba = app.composite_viewport_rgba().unwrap().unwrap();
    assert_eq!(
        (tate_rgba.width, tate_rgba.height),
        (
            u32::from(WS_TATE_DISPLAY_WIDTH),
            u32::from(WS_TATE_DISPLAY_HEIGHT)
        )
    );
    {
        let ws = app.machine.as_any().downcast_ref::<WsMachine>().unwrap();
        assert_eq!(ws.config().orientation, WsOrientation::Vertical);
    }

    // Live hotkey F11 cycles Mono palette (classic -> grayscale -> amber).
    app.handle_key(KeyEvent::new(KeyCode::F(11), KeyModifiers::NONE))
        .unwrap();
    {
        let ws = app.machine.as_any().downcast_ref::<WsMachine>().unwrap();
        assert_eq!(ws.config().mono_palette, WsMonoPalette::Grayscale);
    }

    // Live hotkey F12 toggles LCD color correction.
    let prev_cc = app.ws_lcd_cc;
    app.handle_key(KeyEvent::new(KeyCode::F(12), KeyModifiers::NONE))
        .unwrap();
    assert_eq!(app.ws_lcd_cc, !prev_cc);

    // Handheld dual-D-pad inputs (`Right`=X2 bit 1, `w`=Y1 bit 4, `z`=A bit 8, `Enter`=Start bit 10).
    app.handle_key(KeyEvent::new(KeyCode::Right, KeyModifiers::NONE))
        .unwrap();
    app.handle_key(KeyEvent::new(KeyCode::Char('w'), KeyModifiers::NONE))
        .unwrap();
    app.handle_key(KeyEvent::new(KeyCode::Char('z'), KeyModifiers::NONE))
        .unwrap();
    app.handle_key(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE))
        .unwrap();
    app.step_frame().unwrap();
    assert_ne!(
        app.current_input.pad_buttons[0]
            & (ws_button_bits::X2 | ws_button_bits::Y1 | ws_button_bits::A | ws_button_bits::START),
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
