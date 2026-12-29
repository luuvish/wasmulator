// SPDX-License-Identifier: MIT
//! End-to-end integration tests wiring `wasmulator-cli` against the real `wasmulator-md` core:
//! - `.md`/`.gen`/`.smd` auto-detection without `--system` (including real `.smd` deinterleave)
//! - Headless `run` (320x224 PNG, 48 kHz stereo WAV, M68k JSONL trace, region/pad/video options)
//! - `compare` (bit-exact 2D PNG, 48 kHz WAV, and M68k trace comparison)
//! - `bench` JSON output (synthetic smoke ROM fallback when `--media` omitted + explicit `.md`)
//! - `test-suite` (`tests/suites/md.toml` execution including SaveState split-run & Rewind)
//! - `movie` (`tests/movies/md-smoke.wmov.jsonl` `WMOV` v2 binary/JSONL round-trip & replay)
//! - MD Game Genie + MD Pro Action Replay (ROM & 68k big-endian RAM) + Raw RAM cheats
//! - Growable Battery SRAM persistence across independent CLI runs via `--save` (Slot 1)
//! - Motorola 68000 big-endian GDB RSP wire session (`target.xml`, 32-bit BE regs, `BUS_68K` mem,
//!   dual-CPU Z80 sub-CPU switching, step & breakpoints) + interactive REPL
//! - Full Terminal TUI (`TuiApp` + `TestBackend`: 68k + Z80 regs, VDP/CRAM/YM2612/PSG panel,
//!   Kitty/Sixel/Half-Block encoders, `F3`/`F6`/`F11`/`F12` toggles, neutral 6-button controls).

#![cfg(feature = "sys-md")]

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
use wasmulator_cli::gdb::{frame_rsp_packet, parse_rsp_packet, run_interactive_repl, serve_gdb_io};
use wasmulator_cli::media_io::{read_rgba_png, read_wav};
use wasmulator_cli::movie_cmd::convert_movie;
use wasmulator_cli::run::{execute_run, load_movie_file, run_machine};
use wasmulator_cli::test_suite::{execute_test_suite, parse_suite_manifest};
use wasmulator_cli::tui::graphics::{encode_kitty_rgba, encode_sixel_rgba, GraphicsProtocol};
use wasmulator_cli::tui::state::TuiApp;
use wasmulator_cli::tui::ui::draw_tui;
use wasmulator_core_api::{button_bits, SystemId};
use wasmulator_md::{build_synthetic_smoke_rom, smoke_addrs, MdMachine};
use wasmulator_runtime_common::{CheatEngine, WmovMovie};

fn temp_test_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("wasmulator-md-e2e-{tag}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .canonicalize()
        .unwrap()
}

/// Encodes a flat Mega Drive ROM into authentic 512B-headered + 16 KiB-interleaved `.smd` format.
fn encode_smd_rom(flat: &[u8]) -> Vec<u8> {
    assert_eq!(flat.len() % 16_384, 0);
    let blocks = flat.len() / 16_384;
    let mut out = vec![0u8; 512 + flat.len()];
    out[0] = blocks as u8;
    out[1] = 0x03;
    out[8] = 0xAA;
    out[9] = 0xBB;
    out[10] = 0x06;
    for b in 0..blocks {
        let src = &flat[b * 16_384..(b + 1) * 16_384];
        let dst = &mut out[512 + b * 16_384..512 + (b + 1) * 16_384];
        for i in 0..8192 {
            dst[i] = src[i * 2 + 1]; // odd bytes in first half
            dst[8192 + i] = src[i * 2]; // even bytes in second half
        }
    }
    out
}

// ============================================================================
// 1. Run (.md/.gen/.smd Auto-Detect, PNG, WAV, M68k Trace, Compare & Options)
// ============================================================================

#[test]
fn md_e2e_run_auto_detect_smd_png_wav_trace_and_compare_bit_exact() {
    let dir = temp_test_dir("run-compare");
    let flat = build_synthetic_smoke_rom();
    let md_path = dir.join("smoke.md");
    let smd_path = dir.join("smoke.smd");
    let gen_path = dir.join("smoke.gen");
    fs::write(&md_path, &flat).unwrap();
    fs::write(&smd_path, encode_smd_rom(&flat)).unwrap();
    fs::write(&gen_path, &flat).unwrap();

    let factory = DefaultMachineFactory;
    let png_md = dir.join("md.png");
    let png_smd = dir.join("smd.png");
    let wav_md = dir.join("md.wav");
    let wav_smd = dir.join("smd.wav");
    let trace_a = dir.join("trace_a.jsonl");
    let trace_b = dir.join("trace_b.jsonl");

    // Run 1: `.md` auto-detect (omit `--system`)
    let args_md = RunArgs {
        system: None,
        media: vec![md_path.display().to_string()],
        frames: Some(8),
        dump_frame: Some(png_md.clone()),
        dump_audio: Some(wav_md.clone()),
        ..Default::default()
    };
    let rep_md = execute_run(&args_md, &factory).unwrap();
    assert_eq!(rep_md.system, SystemId::Md);
    assert_eq!(rep_md.frames_executed, 8);
    assert!(rep_md.final_frame_hash.is_some());
    assert!(rep_md.audio_frames_captured >= 8 * 780);

    // Run 2: `.smd` auto-detect + deinterleave must match `.md` 100% bit-exact in video & audio!
    let args_smd = RunArgs {
        system: None,
        media: vec![smd_path.display().to_string()],
        frames: Some(8),
        dump_frame: Some(png_smd.clone()),
        dump_audio: Some(wav_smd.clone()),
        ..Default::default()
    };
    let rep_smd = execute_run(&args_smd, &factory).unwrap();
    assert_eq!(rep_smd.system, SystemId::Md);
    assert_eq!(rep_md.final_frame_hash, rep_smd.final_frame_hash);

    // `.gen` extension auto-detects cleanly as well
    let rep_gen = execute_run(
        &RunArgs {
            system: None,
            media: vec![gen_path.display().to_string()],
            frames: Some(4),
            ..Default::default()
        },
        &factory,
    )
    .unwrap();
    assert_eq!(rep_gen.system, SystemId::Md);

    let img_a = read_rgba_png(&png_md).unwrap();
    let img_b = read_rgba_png(&png_smd).unwrap();
    assert_eq!((img_a.width, img_a.height), (320, 224));
    assert_eq!(img_a.pixels, img_b.pixels);

    let fc = compare_frames(&img_a, &img_b, &FrameCompareConfig::default()).unwrap();
    assert!(fc.passed);
    assert_eq!(fc.diff_pixel_count, 0);

    let wav1 = read_wav(&wav_md).unwrap();
    let wav2 = read_wav(&wav_smd).unwrap();
    assert_eq!(wav1.sample_rate_hz, 48_000);
    assert_eq!(wav1.channels, 2);
    assert_eq!(wav1.samples, wav2.samples);

    let ac = compare_audio(&wav1, &wav2, &AudioCompareConfig::default()).unwrap();
    assert!(ac.passed);

    // Execute CLI `compare` subcommand directly on PNG and WAV
    let cmp_frame_json = execute_compare(&CompareArgs {
        mode: CompareMode::Frame,
        actual: png_md.clone(),
        oracle: png_smd.clone(),
        tolerance: None,
        diff_out: None,
        json: true,
    })
    .unwrap();
    assert!(cmp_frame_json.contains("\"passed\": true"));

    let cmp_audio_json = execute_compare(&CompareArgs {
        mode: CompareMode::Audio,
        actual: wav_md.clone(),
        oracle: wav_smd.clone(),
        tolerance: None,
        diff_out: None,
        json: true,
    })
    .unwrap();
    assert!(cmp_audio_json.contains("\"passed\": true"));

    // Composite blend changes framebuffer output cleanly
    let png_comp = dir.join("comp.png");
    let _ = execute_run(
        &RunArgs {
            system: None,
            media: vec![md_path.display().to_string()],
            region: Some(String::from("ntsc-j")),
            md_pad_mode: Some(String::from("3-button")),
            md_deinterlace: Some(String::from("bob")),
            md_composite_blend: true,
            no_md_sprite_limit: true,
            no_md_ym2612_ladder: true,
            frames: Some(8),
            dump_frame: Some(png_comp.clone()),
            ..Default::default()
        },
        &factory,
    )
    .unwrap();
    let img_comp = read_rgba_png(&png_comp).unwrap();
    assert_eq!((img_comp.width, img_comp.height), (320, 224));
    assert_ne!(img_comp.pixels, img_a.pixels);

    // M68k JSONL CPU trace dump & deterministic trace comparison
    let trace_args_a = RunArgs {
        system: None,
        media: vec![md_path.display().to_string()],
        frames: Some(2),
        dump_trace: Some(trace_a.clone()),
        dump_frame: Some(dir.join("trace_frame.png")),
        ..Default::default()
    };
    let tr_a = execute_run(&trace_args_a, &factory).unwrap();
    assert!(tr_a.trace_records_written > 100);
    let _ = execute_run(
        &RunArgs {
            dump_trace: Some(trace_b.clone()),
            dump_frame: None,
            ..trace_args_a
        },
        &factory,
    )
    .unwrap();
    let txt = fs::read_to_string(&trace_a).unwrap();
    let first_line = txt.lines().next().unwrap();
    assert!(first_line.contains("\"pc\":\"0x000200\""));
    assert!(first_line.contains("\"d0\":"));
    assert!(first_line.contains("\"a7\":"));

    let recs_a = parse_trace_text(&txt).unwrap();
    let recs_b = parse_trace_text(&fs::read_to_string(&trace_b).unwrap()).unwrap();
    let tc = compare_traces(&recs_a, &recs_b, &TraceCompareConfig::default());
    assert!(tc.passed);

    let _ = fs::remove_dir_all(&dir);
}

// ============================================================================
// 2. Bench JSON & Declarative Test-Suite (`tests/suites/md.toml`)
// ============================================================================

#[test]
fn md_e2e_bench_json_and_test_suite_determinism() {
    let dir = temp_test_dir("bench-suite");
    let bench_json = dir.join("md_bench.json");
    let factory = DefaultMachineFactory;

    // Bench with omitted `--media` (synthetic smoke ROM fallback)
    let report = execute_bench(
        &BenchArgs {
            system: Some(String::from("md")),
            frames: 20,
            warmup: 4,
            json_out: Some(bench_json.clone()),
            ..Default::default()
        },
        &factory,
    )
    .unwrap();
    assert_eq!(report.system, "md");
    assert_eq!(report.media, "md-synthetic-smoke.md");
    assert_eq!(report.frames, 20);
    assert!(report.fps > 0.0);
    assert!(report.realtime_multiplier > 0.0);
    assert_ne!(report.final_frame_hash, "0000000000000000");

    let parsed: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(&bench_json).unwrap()).unwrap();
    assert_eq!(parsed.get("system").and_then(|v| v.as_str()), Some("md"));
    assert!(parsed.get("fps").and_then(|v| v.as_f64()).is_some());

    // Execute real `tests/suites/md.toml` manifest (SaveState split-run + Rewind + region/mode cases)
    let manifest_path = repo_root().join("tests/suites/md.toml");
    let manifest = parse_suite_manifest(&manifest_path).unwrap();
    assert_eq!(manifest.system, "md");

    let suite_json = dir.join("md_suite.json");
    let suite_report = execute_test_suite(
        &TestSuiteArgs {
            manifest: manifest_path,
            filter: None,
            skip_determinism: false,
            json_out: Some(suite_json.clone()),
        },
        &factory,
    )
    .unwrap();
    assert!(
        suite_report.all_required_passed(),
        "md.toml suite failures: {:?}",
        suite_report
            .outcomes
            .iter()
            .filter(|o| !o.passed)
            .collect::<Vec<_>>()
    );
    assert!(suite_report.passed_required >= 6);
    assert!(suite_json.is_file());

    let _ = fs::remove_dir_all(&dir);
}

// ============================================================================
// 3. Movie (`WMOV` v2 Round-Trip & Deterministic Replay)
// ============================================================================

#[test]
fn md_e2e_movie_wmov_v2_roundtrip_and_replay() {
    let dir = temp_test_dir("movie");
    let smoke_jsonl = repo_root().join("tests/movies/md-smoke.wmov.jsonl");
    let bin_path = dir.join("md-smoke.wmov");
    let roundtrip_jsonl = dir.join("md-smoke-rt.wmov.jsonl");

    // Convert `.wmov.jsonl` -> binary `.wmov` -> `.wmov.jsonl`
    let imp = convert_movie(MovieAction::Import, &smoke_jsonl, &bin_path).unwrap();
    assert_eq!(imp.system, "md");
    assert_eq!(imp.total_frames, 120);

    let exp = convert_movie(MovieAction::Export, &bin_path, &roundtrip_jsonl).unwrap();
    assert_eq!(exp.system, "md");
    assert_eq!(exp.total_frames, 120);

    let m_orig = load_movie_file(&smoke_jsonl).unwrap();
    let m_rt = load_movie_file(&roundtrip_jsonl).unwrap();
    assert_eq!(m_orig.total_frames(), m_rt.total_frames());
    for f in 0..120u64 {
        assert_eq!(m_orig.frame_at(f), m_rt.frame_at(f));
    }

    // Replay binary `.wmov` twice and verify bit-exact hash + input actually moved Sprite 0
    let factory = DefaultMachineFactory;
    let rep_mov1 = execute_run(
        &RunArgs {
            system: Some(String::from("md")),
            movie: Some(bin_path.clone()),
            frames: Some(40),
            ..Default::default()
        },
        &factory,
    )
    .unwrap();
    let rep_mov2 = execute_run(
        &RunArgs {
            system: Some(String::from("md")),
            movie: Some(bin_path),
            frames: Some(40),
            ..Default::default()
        },
        &factory,
    )
    .unwrap();
    assert_eq!(rep_mov1.final_frame_hash, rep_mov2.final_frame_hash);

    // Neutral run without movie must diverge because `md-smoke.wmov.jsonl` moves Sprite 0 right!
    let rep_neutral = execute_run(
        &RunArgs {
            system: Some(String::from("md")),
            frames: Some(40),
            ..Default::default()
        },
        &factory,
    )
    .unwrap();
    assert_ne!(rep_mov1.final_frame_hash, rep_neutral.final_frame_hash);

    // Verify record-movie creates a valid WMOV v2 container
    let rec_path = dir.join("recorded.wmov");
    let _ = execute_run(
        &RunArgs {
            system: Some(String::from("md")),
            frames: Some(12),
            record_movie: Some(rec_path.clone()),
            ..Default::default()
        },
        &factory,
    )
    .unwrap();
    let rec_mov = WmovMovie::decode(&fs::read(&rec_path).unwrap()).unwrap();
    assert_eq!(rec_mov.header.system_id, SystemId::Md);
    assert_eq!(rec_mov.total_frames(), 12);

    let _ = fs::remove_dir_all(&dir);
}

// ============================================================================
// 4. Cheats (MD Game Genie + PAR ROM/RAM + Raw RAM + `@file`)
// ============================================================================

#[test]
fn md_e2e_game_genie_par_and_raw_cheats_apply_live() {
    let dir = temp_test_dir("cheats");
    let cheat_file = dir.join("md_cheats.txt");
    // REBT-A6XJ = MD Game Genie ROM patch ($000394 -> $4E71 NOP)
    // 000400:6006 = MD PAR ROM 16-bit patch ($000400 -> $6006)
    // FF0040:1234 = MD PAR RAM 16-bit big-endian freeze ($FF0040..41 = 0x12, 0x34)
    // FF0044:AB   = MD PAR RAM 8-bit freeze ($FF0044 = 0xAB)
    // 0048:8:5C   = Raw RAM 8-bit freeze (WRAM offset 0x0048 = 0x5C)
    fs::write(
        &cheat_file,
        "# Clean-room MD cheats\n\
         REBT-A6XJ\n\
         000400:6006\n\
         FF0040:1234\n\
         FF0044:AB\n\
         0048:8:5C\n",
    )
    .unwrap();

    let factory = DefaultMachineFactory;
    let cfg = MachineLaunchConfig::new(SystemId::Md, None);
    let mut machine = factory.create(&cfg).unwrap();
    mount_launch_assets(&mut *machine, &cfg).unwrap();

    let cheats = parse_cheat_specs(SystemId::Md, &[format!("@{}", cheat_file.display())]).unwrap();
    // 2 GG ROM bytes + 2 PAR ROM bytes + 2 PAR RAM writes + 1 Raw write = 7 entries
    assert_eq!(cheats.table().entries().len(), 7);
    assert_eq!(cheats.table().active_rom_cheats().count(), 4);
    assert_eq!(cheats.table().active_ram_cheats().count(), 3);

    let args = RunArgs {
        system: Some(String::from("md")),
        frames: Some(4),
        ..Default::default()
    };
    let _ = run_machine(&mut *machine, &args, &cheats).unwrap();

    let md = machine.as_any().downcast_ref::<MdMachine>().unwrap();
    // Big-endian 68k WRAM values written by PAR & Raw cheats
    assert_eq!(md.bus().wram[0x0040], 0x12);
    assert_eq!(md.bus().wram[0x0041], 0x34);
    assert_eq!(md.bus().wram[0x0044], 0xAB);
    assert_eq!(md.bus().wram[0x0048], 0x5C);

    // CoW ROM patches applied cleanly without mutating base cartridge storage
    let insp = machine.inspector().unwrap();
    let mut rom_patch_a = [0u8; 2];
    assert_eq!(insp.read_memory(1, 0x000400, &mut rom_patch_a), 2);
    assert_eq!(rom_patch_a, [0x60, 0x06]);

    let _ = fs::remove_dir_all(&dir);
}

// ============================================================================
// 5. Battery SRAM Persistence Across Independent CLI Runs (`--save`, Slot 1)
// ============================================================================

#[test]
fn md_e2e_sram_persistence_across_runs() {
    let dir = temp_test_dir("sram");
    let rom_path = dir.join("smoke.md");
    let save_path = dir.join("smoke.srm");
    fs::write(&rom_path, build_synthetic_smoke_rom()).unwrap();

    let factory = DefaultMachineFactory;
    // Run 1: synthetic smoke ROM enables SRAM ($A130F1) and writes magic 0x5A + frame counter
    let _ = execute_run(
        &RunArgs {
            system: None,
            media: vec![rom_path.display().to_string()],
            save: Some(save_path.clone()),
            frames: Some(10),
            ..Default::default()
        },
        &factory,
    )
    .unwrap();
    assert!(save_path.is_file(), "SRAM file must flush to disk on exit");
    let saved_bytes = fs::read(&save_path).unwrap();
    assert!(!saved_bytes.is_empty());
    assert_eq!(saved_bytes[0], 0x5A, "SRAM magic byte must persist");

    // Run 2: reload the same `--save` file into a fresh MdMachine and verify persisted bytes load
    let mut cfg = MachineLaunchConfig::new(SystemId::Md, Some(rom_path));
    cfg.extra_media_slots.push((1, save_path));
    let mut m2 = factory.create(&cfg).unwrap();
    mount_launch_assets(&mut *m2, &cfg).unwrap();
    let insp = m2.inspector().unwrap();
    let mut sram_head = [0u8; 2];
    assert_eq!(insp.read_memory(6, 0, &mut sram_head), 2);
    assert_eq!(sram_head[0], 0x5A);
    assert!(sram_head[1] > 0);
    assert_eq!(smoke_addrs::SRAM_MAGIC_ADDR, 0x0020_0001);

    let _ = fs::remove_dir_all(&dir);
}

// ============================================================================
// 6. Motorola 68000 Big-Endian GDB RSP Wire Session & Interactive REPL
// ============================================================================

#[test]
fn md_e2e_m68k_gdb_rsp_wire_session_and_repl() {
    let factory = DefaultMachineFactory;
    let cfg = MachineLaunchConfig::new(SystemId::Md, None);
    let mut machine = factory.create(&cfg).unwrap();
    mount_launch_assets(&mut *machine, &cfg).unwrap();

    // Wire session: query target.xml, read big-endian PC (p11), write/read D0 (P0/p0),
    // write/read BUS_68K WRAM, switch to Z80 (Hg2) & back (Hg1), set BP at 0x000210, continue, detach
    let mut client_wire = Vec::new();
    for cmd in [
        "?",
        "qSupported",
        "qfThreadInfo",
        "qXfer:features:read:target.xml:0,2000",
        "p11",
        "P0=deadbeef",
        "p0",
        "Mff0090,4:11223344",
        "mff0090,4",
        "Hg2",
        "qC",
        "Hg1",
        "Z0,000210,2",
        "c",
        "p11",
        "z0,000210,2",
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
    assert!(replies[3].contains("<architecture>m68k</architecture>"));
    assert_eq!(replies[4], "00000200");
    assert_eq!(replies[5], "OK");
    assert_eq!(replies[6], "deadbeef");
    assert_eq!(replies[7], "OK");
    assert_eq!(replies[8], "11223344");
    assert_eq!(replies[9], "OK");
    assert_eq!(replies[10], "QC2");
    assert_eq!(replies[11], "OK");
    assert_eq!(replies[12], "OK");
    assert_eq!(replies[13], "S05");
    assert_eq!(replies[14], "00000210");
    assert_eq!(replies[15], "OK");
    assert_eq!(replies[16], "OK");

    // Interactive REPL covering 68k & Z80 dual-CPU inspection
    let script = "cpu\nregs\ndisasm 000200 3\ncpu z80\nregs\ncpu m68k\nstep 1\nvideo\nquit\n";
    let mut repl_out = Vec::new();
    run_interactive_repl(&mut *machine, Cursor::new(script), &mut repl_out).unwrap();
    let text = String::from_utf8(repl_out).unwrap();
    assert!(text.contains("M68000"));
    assert!(text.contains("Z80 (Sound)"));
    assert!(text.contains("D0=0xDEADBEEF"));
    assert!(text.contains("Video frame="));
}

// ============================================================================
// 7. Full Terminal TUI (4 Panels, 68k/Z80, VDP/YM2612/PSG, Neutral 6-Button)
// ============================================================================

#[test]
fn md_e2e_tui_panels_graphics_toggles_and_6button_controls() {
    let factory = DefaultMachineFactory;
    let cfg = MachineLaunchConfig::new(SystemId::Md, None);
    let mut machine = factory.create(&cfg).unwrap();
    mount_launch_assets(&mut *machine, &cfg).unwrap();

    let mut app = TuiApp::new(
        machine,
        String::from("md-synthetic-smoke.md"),
        GraphicsProtocol::HalfBlock,
        false,
        CheatEngine::new(),
    )
    .unwrap();
    app.step_frame().unwrap();
    app.step_frame().unwrap();

    // Neutral 6-button controls: z=A, x=B, e=C(R), d=X, a=Y, w=Z, s=Mode, Enter=Start
    for (code, expected_bit) in [
        (KeyCode::Char('z'), button_bits::A),
        (KeyCode::Char('x'), button_bits::B),
        (KeyCode::Char('e'), button_bits::R),
        (KeyCode::Char('d'), button_bits::X),
        (KeyCode::Char('a'), button_bits::Y),
        (KeyCode::Char('w'), button_bits::Z),
        (KeyCode::Char('s'), button_bits::MODE),
        (KeyCode::Enter, button_bits::START),
    ] {
        app.handle_key(KeyEvent::new(code, KeyModifiers::NONE))
            .unwrap();
        app.step_frame().unwrap();
        assert_ne!(
            app.current_input.pad_buttons[0] & expected_bit,
            0,
            "key {code:?} must set expected MD button bit 0x{expected_bit:08X}"
        );
    }

    // Live toggles: F6 (3B/6B), F11 (sprite limit), F12 (composite blend), F3 (68k <-> Z80)
    assert!(app.md_six_button);
    app.handle_key(KeyEvent::new(KeyCode::F(6), KeyModifiers::NONE))
        .unwrap();
    assert!(!app.md_six_button);
    app.handle_key(KeyEvent::new(KeyCode::F(11), KeyModifiers::NONE))
        .unwrap();
    assert!(!app.md_sprite_limit);
    app.handle_key(KeyEvent::new(KeyCode::F(12), KeyModifiers::NONE))
        .unwrap();
    assert!(app.md_composite_blend);

    // Render all 4 panels into TestBackend
    let backend = TestBackend::new(140, 44);
    let mut terminal = Terminal::new(backend).unwrap();
    terminal
        .draw(|f| {
            let meta = draw_tui(f, &app);
            assert!(meta.viewport_inner.is_some());
        })
        .unwrap();
    let screen: String = terminal
        .backend()
        .buffer()
        .content
        .iter()
        .map(|c| c.symbol())
        .collect();
    assert!(screen.contains("Mega Drive"));
    assert!(screen.contains("M68000"));
    assert!(screen.contains("68k SR:"));
    assert!(screen.contains("Z80:"));
    assert!(screen.contains("YM2612:"));
    assert!(screen.contains("PSG:"));
    assert!(screen.contains("CRAM"));

    // Cycle to Z80 Sound Sub-CPU via F3
    app.handle_key(KeyEvent::new(KeyCode::F(3), KeyModifiers::NONE))
        .unwrap();
    assert_eq!(app.selected_cpu_id, 1);
    assert_eq!(app.inspector_cache.cpu_label, "Z80 (Sound)");

    // Kitty & Sixel protocol encoders work on Mega Drive RGBA framebuffer
    let img = app.composite_viewport_rgba().unwrap().unwrap();
    assert_eq!((img.width, img.height), (320, 224));
    let kitty = encode_kitty_rgba(&img.pixels, img.width, img.height, 40, 20, true);
    assert!(kitty.starts_with("\x1b_G"));
    let sixel = encode_sixel_rgba(&img.pixels, 32, 24);
    assert!(sixel.starts_with("\x1bP") && sixel.ends_with("\x1b\\"));
}
