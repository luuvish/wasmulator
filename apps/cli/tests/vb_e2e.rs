// SPDX-License-Identifier: MIT
//! End-to-end integration tests wiring `wasmulator-cli` against the real `wasmulator-vb` core:
//! - `.vb`/`.vboy` ROM auto-detection without `--system`, plus built-in clean-room synthetic
//!   NEC V810 / VIP 32-World Dual-Eye Stereo / VSU 6-Ch Wavetable smoke boot
//! - Headless `run` (`384×224` Anaglyph/2D & `768×224` `--vb-stereo-mode sbs-3d` PNG,
//!   48 kHz stereo WAV, V810 32-bit JSONL trace, `--vb-eye-select left|right`,
//!   `--vb-anaglyph-ghosting 0..=100`, `--vb-parallax-scale 0..=200`, and Slot 1 Battery SRAM `.sav`
//!   persistence verifying `"VBSM"` magic + frame counter reload)
//! - `test-suite` (`tests/suites/vb.toml`: all 5 required clean-room cases + `[determinism]`
//!   SaveState split-run & Dirty-Page Rewind round-trip via `tests/movies/vb-smoke.wmov.jsonl`
//!   = 7/7 required PASS offline)
//! - `bench`, `movie` (WMOV v2 & legacy v1), `compare` (`trace`, `frame`, `audio`),
//!   `cheats` (`VbCheatDecoder` WRAM + Battery SRAM), `debug --gdb` (`<architecture>v810</architecture>`
//!   RSP wire session + REPL), and `tui` (4 panels, Kitty/Sixel/Half-Block, `F6` live stereo mode
//!   cycle to `768×224` SBS 3D, `F11` eye toggle, `F12` parallax cycle, Dual-D-Pad controls,
//!   SaveState & Rewind).

#![cfg(feature = "sys-vb")]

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
    frame_rsp_packet, parse_rsp_packet, run_interactive_repl, serve_gdb_io, V810_GDB_REGS,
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
use wasmulator_vb::{
    build_synthetic_smoke_rom, vb_button_bits, VbEyeSelect, VbMachine, VbStereoMode,
    VB_DISPLAY_HEIGHT, VB_DISPLAY_WIDTH, VB_SBS_DISPLAY_HEIGHT, VB_SBS_DISPLAY_WIDTH,
};

fn temp_test_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("wasmulator-vb-e2e-{tag}-{}", std::process::id()));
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
fn vb_autodetects_vb_runs_anaglyph_384x224_and_sbs_768x224_and_sram_persistence() {
    let dir = temp_test_dir("run-media");
    let factory = DefaultMachineFactory;
    let rom_vb = build_synthetic_smoke_rom();
    let rom_path = dir.join("smoke.vb");
    fs::write(&rom_path, &rom_vb).unwrap();

    let png_ana = dir.join("vb-384x224.png");
    let wav_path = dir.join("vb-audio.wav");
    let trace_path = dir.join("vb-trace.jsonl");
    let save_path = dir.join("smoke.sav");

    // 1. Run `.vb` WITHOUT `--system`, dumping 384×224 Anaglyph PNG, 48 kHz WAV, V810 trace, and `.sav`.
    let rep = execute_run(
        &RunArgs {
            system: None,
            media: vec![rom_path.to_string_lossy().into_owned()],
            save: Some(save_path.clone()),
            vb_stereo_mode: Some(String::from("anaglyph-red-cyan")),
            vb_eye_select: Some(String::from("left")),
            vb_anaglyph_ghosting: Some(15),
            vb_parallax_scale: Some(125),
            frames: Some(12),
            dump_frame: Some(png_ana.clone()),
            dump_audio: Some(wav_path.clone()),
            dump_trace: Some(trace_path.clone()),
            ..Default::default()
        },
        &factory,
    )
    .unwrap();
    assert_eq!(rep.system, SystemId::Vb);
    assert_eq!(rep.frames_executed, 12);
    assert!(rep.total_cycles > 0);
    assert!(rep.trace_records_written > 0);
    assert_ne!(rep.final_frame_hash.unwrap_or(0), 0);

    let img_ana = read_rgba_png(&png_ana).unwrap();
    assert_eq!(
        (img_ana.width, img_ana.height),
        (u32::from(VB_DISPLAY_WIDTH), u32::from(VB_DISPLAY_HEIGHT))
    );
    let wav = read_wav(&wav_path).unwrap();
    assert_eq!(wav.sample_rate_hz, 48_000);
    assert_eq!(wav.channels, 2);
    assert!(!wav.samples.is_empty());

    let trace_text = fs::read_to_string(&trace_path).unwrap();
    let parsed_trace = parse_trace_text(&trace_text).unwrap();
    assert!(!parsed_trace.is_empty());
    let first_line = trace_text.lines().next().unwrap();
    assert!(first_line.contains("\"r0\":"));
    assert!(first_line.contains("\"r15\":"));

    // 2. Verify Battery SRAM persisted `"VBSM"` (0x5642_534D LE) + frame counter to Slot 1 `.sav`.
    assert!(save_path.is_file(), "VB Battery SRAM .sav file must flush");
    let sram_bytes = fs::read(&save_path).unwrap();
    assert!(sram_bytes.len() >= 8);
    assert_eq!(
        &sram_bytes[0..4],
        &0x5642_534Du32.to_le_bytes(),
        "VB smoke Battery SRAM magic 0x5642534D must persist"
    );
    let persisted_frames = u32::from_le_bytes(sram_bytes[4..8].try_into().unwrap());
    assert!(persisted_frames > 0, "VB SRAM frame counter must advance");

    // Reload `.sav` into a fresh VbMachine and verify SRAM contents restored.
    let mut reload_cfg = MachineLaunchConfig::new(SystemId::Vb, Some(rom_path.clone()));
    reload_cfg.extra_media_slots = vec![(1, save_path.clone())];
    let mut reloaded = factory.create(&reload_cfg).unwrap();
    mount_launch_assets(&mut *reloaded, &reload_cfg).unwrap();
    let insp = reloaded.inspector().expect("VB DebugInspector");
    let mut sram_probe = [0u8; 8];
    assert_eq!(insp.read_memory(1, 0, &mut sram_probe), 8);
    assert_eq!(&sram_probe[0..4], &0x5642_534Du32.to_le_bytes());
    assert_eq!(
        u32::from_le_bytes(sram_probe[4..8].try_into().unwrap()),
        persisted_frames
    );

    // 3. Verify `.vboy` auto-detection + Side-by-Side 3D `768×224` dual-eye PNG output.
    let vboy_path = dir.join("smoke_sbs.vboy");
    fs::write(&vboy_path, &rom_vb).unwrap();
    let png_sbs = dir.join("vb-sbs-768x224.png");
    let rep_sbs = execute_run(
        &RunArgs {
            system: None,
            media: vec![vboy_path.to_string_lossy().into_owned()],
            vb_stereo_mode: Some(String::from("sbs-3d")),
            vb_eye_select: Some(String::from("right")),
            vb_parallax_scale: Some(150),
            frames: Some(10),
            dump_frame: Some(png_sbs.clone()),
            ..Default::default()
        },
        &factory,
    )
    .unwrap();
    assert_eq!(rep_sbs.system, SystemId::Vb);
    let img_sbs = read_rgba_png(&png_sbs).unwrap();
    assert_eq!(
        (img_sbs.width, img_sbs.height),
        (
            u32::from(VB_SBS_DISPLAY_WIDTH),
            u32::from(VB_SBS_DISPLAY_HEIGHT)
        )
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn vb_test_suite_manifest_passes_all_7_required_and_determinism_offline() {
    let dir = temp_test_dir("test-suite");
    let manifest_path = repo_root().join("tests/suites/vb.toml");
    let json_out = dir.join("vb-suite-report.json");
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

    assert_eq!(report.system, "vb");
    assert!(
        report.all_required_passed(),
        "expected all 7 required VB suite cases + determinism to pass: {:#?}",
        report.outcomes
    );
    assert_eq!(report.passed_required, 7);
    assert_eq!(report.failed_required, 0);

    for expected in [
        "determinism-savestate-split-run",
        "determinism-rewind-round-trip",
        "vb-smoke-anaglyph-red-cyan-3d-120f",
        "vb-smoke-2d-mono-red-120f",
        "vb-smoke-2d-grayscale-right-eye-120f",
        "vb-smoke-sbs-3d-dual-eye-120f",
        "vb-smoke-anaglyph-red-blue-sustained-180f",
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
fn vb_bench_runs_synthetic_smoke_with_json_output() {
    let dir = temp_test_dir("bench");
    let factory = DefaultMachineFactory;
    let json_path = dir.join("vb-bench.json");

    let rep = execute_bench(
        &BenchArgs {
            system: Some(String::from("vb")),
            frames: 15,
            warmup: 3,
            json_out: Some(json_path.clone()),
            ..Default::default()
        },
        &factory,
    )
    .unwrap();
    assert_eq!(rep.system, "vb");
    assert_eq!(rep.media, "vb-synthetic-smoke.vb");
    assert_eq!(rep.frames, 15);
    assert!(rep.fps > 0.0);
    assert!(rep.realtime_multiplier > 0.0);
    assert_ne!(rep.final_frame_hash, "0000000000000000");
    assert!(json_path.is_file());

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn vb_movie_conversion_v1_v2_and_replay_determinism() {
    let dir = temp_test_dir("movie");
    let factory = DefaultMachineFactory;

    let smoke_jsonl = repo_root().join("tests/movies/vb-smoke.wmov.jsonl");
    let bin_path = dir.join("vb-smoke.wmov");
    let roundtrip_jsonl = dir.join("vb-smoke-rt.wmov.jsonl");

    convert_movie(MovieAction::Import, &smoke_jsonl, &bin_path).unwrap();
    convert_movie(MovieAction::Export, &bin_path, &roundtrip_jsonl).unwrap();

    let mov_orig = load_movie_file(&smoke_jsonl).unwrap();
    let mov_bin = load_movie_file(&bin_path).unwrap();
    let mov_rt = load_movie_file(&roundtrip_jsonl).unwrap();
    assert_eq!(mov_orig.header.system_id, SystemId::Vb);
    assert_eq!(mov_bin.header.system_id, SystemId::Vb);
    assert_eq!(mov_orig.total_frames(), 120);
    assert_eq!(mov_bin.total_frames(), 120);
    assert_eq!(mov_rt.total_frames(), 120);
    for f in 0..120 {
        assert_eq!(mov_orig.frame_at(f), mov_bin.frame_at(f));
        assert_eq!(mov_orig.frame_at(f), mov_rt.frame_at(f));
    }

    // Legacy WMOV v1 with SystemId::Vb (22) upgrades cleanly.
    let mut v1_bytes = vec![0u8; WMOV_HEADER_LEN];
    v1_bytes[0..4].copy_from_slice(&WMOV_MAGIC);
    v1_bytes[4..6].copy_from_slice(&WMOV_FORMAT_VERSION_V1.to_le_bytes());
    v1_bytes[8..10].copy_from_slice(&(SystemId::Vb as u16).to_le_bytes());
    v1_bytes[108..116].copy_from_slice(&2u64.to_le_bytes());
    let mut f0 = InputFrame::neutral();
    f0.pad_buttons[0] = vb_button_bits::L_UP | vb_button_bits::R_RIGHT | vb_button_bits::START;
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
    assert_eq!(v1_mov.header.system_id, SystemId::Vb);
    assert_eq!(v1_mov.total_frames(), 2);
    assert_eq!(
        v1_mov.frame_at(0).unwrap().pad_buttons[0],
        f0.pad_buttons[0]
    );

    let run1 = execute_run(
        &RunArgs {
            system: Some(String::from("vb")),
            movie: Some(bin_path.clone()),
            frames: Some(30),
            ..Default::default()
        },
        &factory,
    )
    .unwrap();
    let run2 = execute_run(
        &RunArgs {
            system: Some(String::from("vb")),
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
fn vb_compare_trace_frame_and_audio_modes() {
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
                system: Some(String::from("vb")),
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
    assert!(trep.passed, "VB trace compare failed: {}", trep.summary);

    let fa = read_rgba_png(&png_a).unwrap();
    let fb = read_rgba_png(&png_b).unwrap();
    let frep = compare_frames(&fa, &fb, &FrameCompareConfig::default()).unwrap();
    assert!(
        frep.passed && frep.exact_match,
        "VB frame compare failed: {}",
        frep.summary
    );

    let aa = read_wav(&wav_a).unwrap();
    let ab = read_wav(&wav_b).unwrap();
    let arep = compare_audio(&aa, &ab, &AudioCompareConfig::default()).unwrap();
    assert!(arep.passed, "VB audio compare failed: {}", arep.summary);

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
fn vb_cheats_mutate_wram_and_battery_sram() {
    let dir = temp_test_dir("cheats");
    let cheat_file = dir.join("vb.cht");
    fs::write(
        &cheat_file,
        "# Clean-room Virtual Boy WRAM + Battery SRAM cheats\n\
         05000200:09\n\
         05000202=CAFE\n\
         SRAM:0040:77\n",
    )
    .unwrap();

    let factory = DefaultMachineFactory;
    let cfg = MachineLaunchConfig::new(SystemId::Vb, None);
    let mut machine = factory.create(&cfg).unwrap();
    mount_launch_assets(&mut *machine, &cfg).unwrap();

    let cheats = parse_cheat_specs(
        SystemId::Vb,
        &[format!("@{}", cheat_file.to_string_lossy())],
    )
    .unwrap();
    assert_eq!(cheats.table().entries().len(), 3);

    let _ = run_machine(
        &mut *machine,
        &RunArgs {
            system: Some(String::from("vb")),
            frames: Some(2),
            ..Default::default()
        },
        &cheats,
    )
    .unwrap();

    let insp = machine.inspector().expect("VB DebugInspector");
    let mut wram = [0u8; 4];
    assert_eq!(insp.read_memory(0, 0x0200, &mut wram), 4);
    assert_eq!(wram[0], 0x09);
    assert_eq!(&wram[2..4], &[0xFE, 0xCA]);

    let mut sram = [0u8; 1];
    assert_eq!(insp.read_memory(1, 0x0040, &mut sram), 1);
    assert_eq!(sram[0], 0x77);

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn vb_gdb_rsp_wire_session_and_repl() {
    let factory = DefaultMachineFactory;
    let cfg = MachineLaunchConfig::new(SystemId::Vb, None);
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
        "P1=efbeadde", // R1 = 0xDEADBEEF (32-bit LE; R0 is hardwired to 0)
        "p1",
        "M05000300,4:11223344",
        "m05000300,4",
        "Z0,07000000,2",
        "s",
        "z0,07000000,2",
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
    assert!(replies[4].contains("<architecture>v810</architecture>"));
    assert_eq!(replies[5].len(), V810_GDB_REGS.len() * 8);
    assert_eq!(replies[6], "OK");
    assert_eq!(replies[7], "efbeadde");
    assert_eq!(replies[8], "OK");
    assert_eq!(replies[9], "11223344");
    assert_eq!(replies[10], "OK");
    assert_eq!(replies[11], "S05");
    assert_eq!(replies[12], "OK");
    assert_eq!(replies[13], "OK");

    let script = "cpu\nregs\ndisasm\nstep 1\nvideo\nquit\n";
    let mut repl_out = Vec::new();
    run_interactive_repl(&mut *machine, Cursor::new(script), &mut repl_out).unwrap();
    let text = String::from_utf8(repl_out).unwrap();
    assert!(text.contains("NEC V810"));
    assert!(text.contains("PC="));
    assert!(text.contains("Video frame="));
}

#[test]
fn vb_tui_4_panel_stereo_sbs_768x224_hotkeys_dual_dpad_and_savestate_rewind() {
    let factory = DefaultMachineFactory;
    let cfg = MachineLaunchConfig::new(SystemId::Vb, None);
    let mut machine = factory.create(&cfg).unwrap();
    mount_launch_assets(&mut *machine, &cfg).unwrap();

    let mut app = TuiApp::new(
        machine,
        String::from("vb-synthetic-smoke.vb"),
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
    assert!(screen.contains("NEC V810"));
    assert!(screen.contains("[3] Memory Hex"));
    assert!(screen.contains("VB VIP 32-Worlds / Stereo / VSU 6-Ch"));
    assert!(screen.contains("VIP :"));
    assert!(screen.contains("VSU :"));

    // Verify Kitty & Sixel pixel encoders against live 384×224 Anaglyph framebuffer.
    let rgba = app.composite_viewport_rgba().unwrap().unwrap();
    assert_eq!(
        (rgba.width, rgba.height),
        (u32::from(VB_DISPLAY_WIDTH), u32::from(VB_DISPLAY_HEIGHT))
    );
    let kitty = encode_kitty_rgba(&rgba.pixels, rgba.width, rgba.height, 40, 14, true);
    assert!(kitty.starts_with("\x1b_G"));
    let sixel = encode_sixel_rgba(&rgba.pixels, rgba.width, rgba.height);
    assert!(sixel.starts_with("\x1bP0;1;0q") && sixel.ends_with("\x1b\\"));

    // Live hotkey F6 cycles AnaglyphRedCyan -> MonochromeRed -> Grayscale -> SideBySide3d (768×224!).
    for _ in 0..3 {
        app.handle_key(KeyEvent::new(KeyCode::F(6), KeyModifiers::NONE))
            .unwrap();
    }
    assert!(app.vb_is_sbs);
    app.step_frame().unwrap();
    let sbs_rgba = app.composite_viewport_rgba().unwrap().unwrap();
    assert_eq!(
        (sbs_rgba.width, sbs_rgba.height),
        (
            u32::from(VB_SBS_DISPLAY_WIDTH),
            u32::from(VB_SBS_DISPLAY_HEIGHT)
        )
    );
    {
        let vb = app.machine.as_any().downcast_ref::<VbMachine>().unwrap();
        assert_eq!(vb.config().stereo_mode, VbStereoMode::SideBySide3d);
    }

    // Live hotkey F11 toggles Left <-> Right eye; F12 cycles parallax scale (100 -> 125).
    app.handle_key(KeyEvent::new(KeyCode::F(11), KeyModifiers::NONE))
        .unwrap();
    app.handle_key(KeyEvent::new(KeyCode::F(12), KeyModifiers::NONE))
        .unwrap();
    {
        let vb = app.machine.as_any().downcast_ref::<VbMachine>().unwrap();
        assert_eq!(vb.config().eye_select, VbEyeSelect::Right);
        assert_eq!(vb.config().parallax_scale, 125);
    }

    // Dual-D-Pad inputs (`Up`=L_UP bit 0, `l`=R_RIGHT bit 7, `z`=A bit 8, `e`=R bit 11, `Enter`=Start bit 12).
    app.handle_key(KeyEvent::new(KeyCode::Up, KeyModifiers::NONE))
        .unwrap();
    app.handle_key(KeyEvent::new(KeyCode::Char('l'), KeyModifiers::NONE))
        .unwrap();
    app.handle_key(KeyEvent::new(KeyCode::Char('z'), KeyModifiers::NONE))
        .unwrap();
    app.handle_key(KeyEvent::new(KeyCode::Char('e'), KeyModifiers::NONE))
        .unwrap();
    app.handle_key(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE))
        .unwrap();
    app.step_frame().unwrap();
    assert_ne!(
        app.current_input.pad_buttons[0]
            & (vb_button_bits::L_UP
                | vb_button_bits::R_RIGHT
                | vb_button_bits::A
                | vb_button_bits::R
                | vb_button_bits::START),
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
