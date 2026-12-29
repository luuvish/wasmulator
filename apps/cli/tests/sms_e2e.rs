// SPDX-License-Identifier: MIT
//! End-to-end integration tests wiring `wasmulator-cli` against the real `wasmulator-sms` core:
//! - `.sms`/`.gg`/`.sg` auto-detection without `--system`
//! - Headless `run` (256x192 SMS / 160x144 GG PNG, 48 kHz stereo WAV, Z80 JSONL trace,
//!   profiles `sms-ntsc`/`sms-pal`/`sms-japan-fm`/`game-gear`/`sg1000`, FM & GG LCD CC options)
//! - `compare` (bit-exact 2D PNG, 48 kHz WAV, and Z80 trace comparison)
//! - `bench` JSON output (synthetic smoke ROM fallback when `--media` omitted for SMS & GG)
//! - `test-suite` (`tests/suites/sms.toml` execution including SaveState split-run & Rewind)
//! - `movie` (`tests/movies/sms-smoke.wmov.jsonl` `WMOV` v2 binary/JSONL round-trip & replay)
//! - SMS Game Genie (6/9-char) + SMS PAR (`00Cxxx-VV`) + Raw RAM cheats
//! - Optional BYO firmware loading (`--firmware sms-bios=...` & `--firmware gg-bios=...`)
//! - Growable Battery SRAM persistence across independent CLI runs via `--save` (Slot 1)
//! - Z80 GDB RSP wire session (`target.xml`, Z80 regs, `CPU_BUS` mem, step & breakpoints) + REPL
//! - Full Terminal TUI (`TuiApp` + `TestBackend`: Z80 regs + flags, Mode 4/TMS9918A/PSG/YM2413
//!   panel, Kitty/Sixel/Half-Block encoders, `F6`/`F11`/`F12` toggles, neutral 1/2/Pause-Start).

#![cfg(feature = "sys-sms")]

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
use wasmulator_runtime_common::{CheatEngine, WmovMovie};
use wasmulator_sms::{
    build_synthetic_gg_smoke_rom, build_synthetic_sms_smoke_rom, SmsMachine, SmsProfile,
};

fn temp_test_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("wasmulator-sms-e2e-{tag}-{}", std::process::id()));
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

/// Builds a clean-room 8 KiB synthetic SMS / Game Gear BYO BIOS ROM that writes `marker` to
/// WRAM `$C100`, copies a 7-byte `$3E` handoff trampoline to `$C200`, disables BIOS (`$AB`),
/// and jumps to cartridge `$0000`.
fn build_synthetic_byo_bios(marker: u8) -> Vec<u8> {
    let mut bios = vec![0x00u8; 8192];
    let code: &[u8] = &[
        0xF3, // DI
        0x3E, marker, // LD A, marker
        0x32, 0x00, 0xC1, // LD ($C100), A
        0x21, 0x20, 0x00, // LD HL, $0020
        0x11, 0x00, 0xC2, // LD DE, $C200
        0x01, 0x07, 0x00, // LD BC, 7
        0xED, 0xB0, // LDIR
        0xC3, 0x00, 0xC2, // JP $C200
    ];
    bios[..code.len()].copy_from_slice(code);
    let trampoline: &[u8] = &[
        0x3E, 0xAB, // LD A, $AB (BIOS off, Cart on, WRAM on, I/O on)
        0xD3, 0x3E, // OUT ($3E), A
        0xC3, 0x00, 0x00, // JP $0000 (Cartridge entry)
    ];
    bios[0x20..0x20 + trampoline.len()].copy_from_slice(trampoline);
    bios
}

// ============================================================================
// 1. Run (.sms/.gg/.sg Auto-Detect, PNG, WAV, Z80 Trace, Compare & Options)
// ============================================================================

#[test]
fn sms_e2e_run_auto_detect_png_wav_trace_and_compare_bit_exact() {
    let dir = temp_test_dir("run-compare");
    let sms_path = dir.join("smoke.sms");
    let gg_path = dir.join("smoke.gg");
    let sg_path = dir.join("smoke.sg");
    fs::write(&sms_path, build_synthetic_sms_smoke_rom()).unwrap();
    fs::write(&gg_path, build_synthetic_gg_smoke_rom()).unwrap();
    fs::write(&sg_path, build_synthetic_sms_smoke_rom()).unwrap();

    let factory = DefaultMachineFactory;
    let png_a = dir.join("sms_a.png");
    let png_b = dir.join("sms_b.png");
    let wav_a = dir.join("sms_a.wav");
    let wav_b = dir.join("sms_b.wav");
    let trace_a = dir.join("trace_a.jsonl");
    let trace_b = dir.join("trace_b.jsonl");

    // Run 1 & 2: `.sms` auto-detect (omit `--system`) must be 100% bit-exact in PNG & WAV
    let args_a = RunArgs {
        system: None,
        media: vec![sms_path.display().to_string()],
        frames: Some(8),
        dump_frame: Some(png_a.clone()),
        dump_audio: Some(wav_a.clone()),
        ..Default::default()
    };
    let rep_a = execute_run(&args_a, &factory).unwrap();
    assert_eq!(rep_a.system, SystemId::Sms);
    assert_eq!(rep_a.frames_executed, 8);
    assert!(rep_a.final_frame_hash.is_some());
    assert!(rep_a.audio_frames_captured >= 8 * 780);

    let rep_b = execute_run(
        &RunArgs {
            dump_frame: Some(png_b.clone()),
            dump_audio: Some(wav_b.clone()),
            ..args_a.clone()
        },
        &factory,
    )
    .unwrap();
    assert_eq!(rep_a.final_frame_hash, rep_b.final_frame_hash);

    let img_a = read_rgba_png(&png_a).unwrap();
    let img_b = read_rgba_png(&png_b).unwrap();
    assert_eq!((img_a.width, img_a.height), (256, 192));
    assert_eq!(img_a.pixels, img_b.pixels);

    let fc = compare_frames(&img_a, &img_b, &FrameCompareConfig::default()).unwrap();
    assert!(fc.passed);
    assert_eq!(fc.diff_pixel_count, 0);

    let wav1 = read_wav(&wav_a).unwrap();
    let wav2 = read_wav(&wav_b).unwrap();
    assert_eq!(wav1.sample_rate_hz, 48_000);
    assert_eq!(wav1.channels, 2);
    assert_eq!(wav1.samples, wav2.samples);

    let ac = compare_audio(&wav1, &wav2, &AudioCompareConfig::default()).unwrap();
    assert!(ac.passed);

    // Execute CLI `compare` subcommand directly on PNG and WAV
    let cmp_frame = execute_compare(&CompareArgs {
        mode: CompareMode::Frame,
        actual: png_a.clone(),
        oracle: png_b.clone(),
        tolerance: None,
        diff_out: None,
        json: true,
    })
    .unwrap();
    assert!(cmp_frame.contains("\"passed\": true"));

    let cmp_audio = execute_compare(&CompareArgs {
        mode: CompareMode::Audio,
        actual: wav_a.clone(),
        oracle: wav_b.clone(),
        tolerance: None,
        diff_out: None,
        json: true,
    })
    .unwrap();
    assert!(cmp_audio.contains("\"passed\": true"));

    // `.gg` auto-detect renders 160x144 Game Gear viewport, and GG LCD CC ON vs RAW differs cleanly
    let png_gg_cc = dir.join("gg_cc.png");
    let png_gg_raw = dir.join("gg_raw.png");
    let rep_gg = execute_run(
        &RunArgs {
            system: None,
            media: vec![gg_path.display().to_string()],
            frames: Some(6),
            dump_frame: Some(png_gg_cc.clone()),
            ..Default::default()
        },
        &factory,
    )
    .unwrap();
    assert_eq!(rep_gg.system, SystemId::Sms);
    let _ = execute_run(
        &RunArgs {
            system: None,
            media: vec![gg_path.display().to_string()],
            no_sms_gg_lcd_cc: true,
            frames: Some(6),
            dump_frame: Some(png_gg_raw.clone()),
            ..Default::default()
        },
        &factory,
    )
    .unwrap();
    let img_gg_cc = read_rgba_png(&png_gg_cc).unwrap();
    let img_gg_raw = read_rgba_png(&png_gg_raw).unwrap();
    assert_eq!((img_gg_cc.width, img_gg_cc.height), (160, 144));
    assert_eq!((img_gg_raw.width, img_gg_raw.height), (160, 144));
    assert_ne!(img_gg_cc.pixels, img_gg_raw.pixels);

    // `.sg` extension auto-detects as `SystemId::Sms`
    let rep_sg = execute_run(
        &RunArgs {
            system: None,
            media: vec![sg_path.display().to_string()],
            profile: Some(String::from("sg1000")),
            frames: Some(4),
            ..Default::default()
        },
        &factory,
    )
    .unwrap();
    assert_eq!(rep_sg.system, SystemId::Sms);

    // Z80 JSONL trace dump & deterministic trace compare
    let trace_args = RunArgs {
        system: None,
        media: vec![sms_path.display().to_string()],
        frames: Some(2),
        dump_trace: Some(trace_a.clone()),
        dump_frame: Some(dir.join("trace_frame.png")),
        ..Default::default()
    };
    let tr = execute_run(&trace_args, &factory).unwrap();
    assert!(tr.trace_records_written > 100);
    let _ = execute_run(
        &RunArgs {
            dump_trace: Some(trace_b.clone()),
            dump_frame: None,
            ..trace_args
        },
        &factory,
    )
    .unwrap();
    let txt = fs::read_to_string(&trace_a).unwrap();
    let first_line = txt.lines().next().unwrap();
    assert!(first_line.contains("\"pc\":\"0x0000\""));
    assert!(first_line.contains("\"af\":"));
    assert!(first_line.contains("\"sp\":"));

    let recs_a = parse_trace_text(&txt).unwrap();
    let recs_b = parse_trace_text(&fs::read_to_string(&trace_b).unwrap()).unwrap();
    let tc = compare_traces(&recs_a, &recs_b, &TraceCompareConfig::default());
    assert!(tc.passed);

    let _ = fs::remove_dir_all(&dir);
}

// ============================================================================
// 2. Bench JSON & Declarative Test-Suite (`tests/suites/sms.toml`)
// ============================================================================

#[test]
fn sms_e2e_bench_json_and_test_suite_determinism() {
    let dir = temp_test_dir("bench-suite");
    let bench_json = dir.join("sms_bench.json");
    let factory = DefaultMachineFactory;

    // SMS bench with omitted `--media` (synthetic SMS smoke ROM fallback)
    let report = execute_bench(
        &BenchArgs {
            system: Some(String::from("sms")),
            frames: 20,
            warmup: 4,
            json_out: Some(bench_json.clone()),
            ..Default::default()
        },
        &factory,
    )
    .unwrap();
    assert_eq!(report.system, "sms");
    assert_eq!(report.media, "sms-synthetic-smoke.sms");
    assert_eq!(report.frames, 20);
    assert!(report.fps > 0.0);
    assert!(report.realtime_multiplier > 0.0);
    assert_ne!(report.final_frame_hash, "0000000000000000");

    let parsed: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(&bench_json).unwrap()).unwrap();
    assert_eq!(parsed.get("system").and_then(|v| v.as_str()), Some("sms"));

    // Game Gear profile bench fallback uses GG synthetic smoke ROM
    let gg_report = execute_bench(
        &BenchArgs {
            system: Some(String::from("sms")),
            profile: Some(String::from("game-gear")),
            frames: 15,
            warmup: 2,
            ..Default::default()
        },
        &factory,
    )
    .unwrap();
    assert_eq!(gg_report.media, "gg-synthetic-smoke.gg");
    assert_ne!(gg_report.final_frame_hash, "0000000000000000");

    // Execute real `tests/suites/sms.toml` manifest (SaveState split-run + Rewind + all profiles)
    let manifest_path = repo_root().join("tests/suites/sms.toml");
    let manifest = parse_suite_manifest(&manifest_path).unwrap();
    assert_eq!(manifest.system, "sms");

    let suite_json = dir.join("sms_suite.json");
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
        "sms.toml suite failures: {:?}",
        suite_report
            .outcomes
            .iter()
            .filter(|o| !o.passed)
            .collect::<Vec<_>>()
    );
    assert!(suite_report.passed_required >= 8);
    assert!(suite_json.is_file());

    let _ = fs::remove_dir_all(&dir);
}

// ============================================================================
// 3. Movie (`WMOV` v2 Round-Trip & Deterministic Replay)
// ============================================================================

#[test]
fn sms_e2e_movie_wmov_v2_roundtrip_and_replay() {
    let dir = temp_test_dir("movie");
    let smoke_jsonl = repo_root().join("tests/movies/sms-smoke.wmov.jsonl");
    let bin_path = dir.join("sms-smoke.wmov");
    let roundtrip_jsonl = dir.join("sms-smoke-rt.wmov.jsonl");

    let imp = convert_movie(MovieAction::Import, &smoke_jsonl, &bin_path).unwrap();
    assert_eq!(imp.system, "sms");
    assert_eq!(imp.total_frames, 120);

    let exp = convert_movie(MovieAction::Export, &bin_path, &roundtrip_jsonl).unwrap();
    assert_eq!(exp.system, "sms");
    assert_eq!(exp.total_frames, 120);

    let m_orig = load_movie_file(&smoke_jsonl).unwrap();
    let m_rt = load_movie_file(&roundtrip_jsonl).unwrap();
    assert_eq!(m_orig.total_frames(), m_rt.total_frames());
    for f in 0..120u64 {
        assert_eq!(m_orig.frame_at(f), m_rt.frame_at(f));
    }

    let factory = DefaultMachineFactory;
    let rep1 = execute_run(
        &RunArgs {
            system: Some(String::from("sms")),
            movie: Some(bin_path.clone()),
            frames: Some(60),
            ..Default::default()
        },
        &factory,
    )
    .unwrap();
    let rep2 = execute_run(
        &RunArgs {
            system: Some(String::from("sms")),
            movie: Some(bin_path),
            frames: Some(60),
            ..Default::default()
        },
        &factory,
    )
    .unwrap();
    assert_eq!(rep1.final_frame_hash, rep2.final_frame_hash);

    // Neutral run without movie differs because `sms-smoke.wmov.jsonl` moves Sprite 0 + pulses Pause NMI
    let rep_neutral = execute_run(
        &RunArgs {
            system: Some(String::from("sms")),
            frames: Some(60),
            ..Default::default()
        },
        &factory,
    )
    .unwrap();
    assert_ne!(rep1.final_frame_hash, rep_neutral.final_frame_hash);

    // Verify record-movie writes valid WMOV v2 container
    let rec_path = dir.join("recorded.wmov");
    let _ = execute_run(
        &RunArgs {
            system: Some(String::from("sms")),
            frames: Some(12),
            record_movie: Some(rec_path.clone()),
            ..Default::default()
        },
        &factory,
    )
    .unwrap();
    let rec_mov = WmovMovie::decode(&fs::read(&rec_path).unwrap()).unwrap();
    assert_eq!(rec_mov.header.system_id, SystemId::Sms);
    assert_eq!(rec_mov.total_frames(), 12);

    let _ = fs::remove_dir_all(&dir);
}

// ============================================================================
// 4. Cheats (SMS Game Genie 6/9-char + SMS PAR + Raw RAM)
// ============================================================================

#[test]
fn sms_e2e_game_genie_par_and_raw_cheats_apply_live() {
    let dir = temp_test_dir("cheats");
    let cheat_file = dir.join("sms_cheats.txt");
    // 3E1-23F     = SMS Game Genie 6-char ROM patch
    // FF4-564-AF8 = SMS Game Genie 9-char ROM compare-replace patch
    // 00C123-09   = SMS Pro Action Replay WRAM freeze ($C123 = 0x09)
    // 0200:8:42   = Raw RAM WRAM freeze (offset 0x0200 -> $C200 = 0x42)
    fs::write(
        &cheat_file,
        "# Clean-room SMS cheats\n\
         3E1-23F\n\
         FF4-564-AF8\n\
         00C123-09\n\
         0200:8:42\n",
    )
    .unwrap();

    let factory = DefaultMachineFactory;
    let cfg = MachineLaunchConfig::new(SystemId::Sms, None);
    let mut machine = factory.create(&cfg).unwrap();
    mount_launch_assets(&mut *machine, &cfg).unwrap();

    let cheats = parse_cheat_specs(SystemId::Sms, &[format!("@{}", cheat_file.display())]).unwrap();
    assert_eq!(cheats.table().entries().len(), 4);

    let args = RunArgs {
        system: Some(String::from("sms")),
        frames: Some(4),
        ..Default::default()
    };
    let _ = run_machine(&mut *machine, &args, &cheats).unwrap();

    let sms = machine.as_any().downcast_ref::<SmsMachine>().unwrap();
    assert_eq!(sms.bus().wram[0x0123], 0x09);
    assert_eq!(sms.bus().wram[0x0200], 0x42);

    let _ = fs::remove_dir_all(&dir);
}

// ============================================================================
// 5. Optional BYO Firmware (`sms-bios` & `gg-bios`) + Battery SRAM Persistence
// ============================================================================

#[test]
fn sms_e2e_byo_firmware_and_sram_persistence() {
    let dir = temp_test_dir("bios-sram");
    let sms_rom = dir.join("smoke.sms");
    let gg_rom = dir.join("smoke.gg");
    let sms_bios = dir.join("byo_sms_bios.bin");
    let gg_bios = dir.join("byo_gg_bios.bin");
    let save_path = dir.join("smoke.sav");

    fs::write(&sms_rom, build_synthetic_sms_smoke_rom()).unwrap();
    fs::write(&gg_rom, build_synthetic_gg_smoke_rom()).unwrap();
    fs::write(&sms_bios, build_synthetic_byo_bios(0xA5)).unwrap();
    fs::write(&gg_bios, build_synthetic_byo_bios(0x5A)).unwrap();

    let factory = DefaultMachineFactory;

    // 1. BYO `sms-bios` executes at $0000, writes marker 0xA5 to $C100, hands off via $3E to cart
    let mut sms_cfg = MachineLaunchConfig::new(SystemId::Sms, Some(sms_rom.clone()));
    sms_cfg
        .bios_slots
        .push((String::from("sms-bios"), sms_bios));
    let mut sms_m = factory.create(&sms_cfg).unwrap();
    mount_launch_assets(&mut *sms_m, &sms_cfg).unwrap();
    let _ = run_machine(
        &mut *sms_m,
        &RunArgs {
            system: Some(String::from("sms")),
            frames: Some(4),
            ..Default::default()
        },
        &CheatEngine::new(),
    )
    .unwrap();
    let sms = sms_m.as_any().downcast_ref::<SmsMachine>().unwrap();
    assert_eq!(sms.bus().wram[0x0100], 0xA5, "SMS BYO BIOS must execute");
    assert!(
        sms.bus().wram[0x0011] > 0,
        "Cartridge VINT must run after BIOS handoff"
    );

    // 2. BYO `gg-bios` executes at $0000, writes marker 0x5A to $C100, hands off to GG cart
    let mut gg_cfg = MachineLaunchConfig::new(SystemId::Sms, Some(gg_rom));
    gg_cfg.profile = Some(String::from("game-gear"));
    gg_cfg.bios_slots.push((String::from("gg-bios"), gg_bios));
    let mut gg_m = factory.create(&gg_cfg).unwrap();
    mount_launch_assets(&mut *gg_m, &gg_cfg).unwrap();
    let _ = run_machine(
        &mut *gg_m,
        &RunArgs {
            system: Some(String::from("sms")),
            frames: Some(4),
            ..Default::default()
        },
        &CheatEngine::new(),
    )
    .unwrap();
    let gg = gg_m.as_any().downcast_ref::<SmsMachine>().unwrap();
    assert_eq!(gg.profile(), SmsProfile::GameGear);
    assert_eq!(gg.bus().wram[0x0100], 0x5A, "GG BYO BIOS must execute");
    assert!(
        gg.bus().wram[0x0011] > 0,
        "GG cartridge VINT must run after BIOS handoff"
    );

    // 3. Battery SRAM persistence across two independent CLI runs via `--save` (Slot 1)
    let _ = execute_run(
        &RunArgs {
            system: None,
            media: vec![sms_rom.display().to_string()],
            save: Some(save_path.clone()),
            frames: Some(8),
            ..Default::default()
        },
        &factory,
    )
    .unwrap();
    assert!(
        save_path.is_file(),
        "SMS SRAM file must flush to disk on exit"
    );
    let saved = fs::read(&save_path).unwrap();
    assert!(saved.len() >= 4);
    assert_eq!(
        &saved[0..3],
        b"WMS",
        "SMS smoke ROM SRAM signature must persist"
    );
    let boot_count_1 = saved[3];
    assert!(boot_count_1 >= 1);

    // Run 2 reloads persisted SRAM and increments boot counter!
    let _ = execute_run(
        &RunArgs {
            system: None,
            media: vec![sms_rom.display().to_string()],
            save: Some(save_path.clone()),
            frames: Some(8),
            ..Default::default()
        },
        &factory,
    )
    .unwrap();
    let saved2 = fs::read(&save_path).unwrap();
    assert_eq!(&saved2[0..3], b"WMS");
    assert_eq!(saved2[3], boot_count_1.wrapping_add(1));

    let _ = fs::remove_dir_all(&dir);
}

// ============================================================================
// 6. Z80 GDB RSP Wire Session & Interactive REPL
// ============================================================================

#[test]
fn sms_e2e_z80_gdb_rsp_wire_session_and_repl() {
    let factory = DefaultMachineFactory;
    let cfg = MachineLaunchConfig::new(SystemId::Sms, None);
    let mut machine = factory.create(&cfg).unwrap();
    mount_launch_assets(&mut *machine, &cfg).unwrap();

    let mut client_wire = Vec::new();
    for cmd in [
        "?",
        "qSupported",
        "qfThreadInfo",
        "qXfer:features:read:target.xml:0,2000",
        "p5",
        "P6=3412",
        "p6",
        "Mc080,2:beef",
        "mc080,2",
        "Z0,0100,1",
        "c",
        "p5",
        "z0,0100,1",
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
    assert!(replies[3].contains("<architecture>z80</architecture>"));
    assert_eq!(replies[4], "0000");
    assert_eq!(replies[5], "OK");
    assert_eq!(replies[6], "3412");
    assert_eq!(replies[7], "OK");
    assert_eq!(replies[8], "beef");
    assert_eq!(replies[9], "OK");
    assert_eq!(replies[10], "S05");
    assert_eq!(replies[11], "0001"); // 0x0100 little-endian!
    assert_eq!(replies[12], "OK");
    assert_eq!(replies[13], "OK");

    // Interactive REPL
    let script = "cpu\nregs\ndisasm 0100 3\nstep 1\nmem c080 16\nvideo\nquit\n";
    let mut repl_out = Vec::new();
    run_interactive_repl(&mut *machine, Cursor::new(script), &mut repl_out).unwrap();
    let text = String::from_utf8(repl_out).unwrap();
    assert!(text.contains("Z80"));
    assert!(text.contains("IX=0x1234"));
    assert!(text.contains("Video frame="));
}

// ============================================================================
// 7. Full Terminal TUI (4 Panels, Z80, Mode 4/TMS9918A/PSG/YM2413, 1/2/Pause)
// ============================================================================

#[test]
fn sms_e2e_tui_panels_graphics_toggles_and_controls() {
    let factory = DefaultMachineFactory;
    let cfg = MachineLaunchConfig::new(SystemId::Sms, None);
    let mut machine = factory.create(&cfg).unwrap();
    mount_launch_assets(&mut *machine, &cfg).unwrap();

    let mut app = TuiApp::new(
        machine,
        String::from("sms-synthetic-smoke.sms"),
        GraphicsProtocol::HalfBlock,
        false,
        CheatEngine::new(),
    )
    .unwrap();
    app.step_frame().unwrap();
    app.step_frame().unwrap();

    // Neutral SMS/GG controls: z=Button 1 (A), x=Button 2 (B), Enter=Pause/Start (START)
    for (code, expected_bit) in [
        (KeyCode::Char('z'), button_bits::A),
        (KeyCode::Char('x'), button_bits::B),
        (KeyCode::Enter, button_bits::START),
    ] {
        app.handle_key(KeyEvent::new(code, KeyModifiers::NONE))
            .unwrap();
        app.step_frame().unwrap();
        assert_ne!(
            app.current_input.pad_buttons[0] & expected_bit,
            0,
            "key {code:?} must set expected SMS/GG button bit 0x{expected_bit:08X}"
        );
    }

    // Live toggles: F6 (FM Auto -> On -> Off), F11 (sprite limit), F12 (GG LCD CC)
    assert_eq!(app.sms_fm_mode_label, "Auto");
    app.handle_key(KeyEvent::new(KeyCode::F(6), KeyModifiers::NONE))
        .unwrap();
    assert_eq!(app.sms_fm_mode_label, "On");
    app.handle_key(KeyEvent::new(KeyCode::F(11), KeyModifiers::NONE))
        .unwrap();
    assert!(!app.sms_sprite_limit);
    app.handle_key(KeyEvent::new(KeyCode::F(12), KeyModifiers::NONE))
        .unwrap();
    assert!(!app.sms_gg_lcd_cc);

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
    assert!(screen.contains("SMS / Game Gear"));
    assert!(screen.contains("Z80 Flags:"));
    assert!(screen.contains("Mode4"));
    assert!(screen.contains("SN76489 PSG"));
    assert!(screen.contains("YM2413 FM"));
    assert!(screen.contains("CRAM"));

    // Kitty & Sixel protocol encoders work on SMS RGBA framebuffer
    let img = app.composite_viewport_rgba().unwrap().unwrap();
    assert_eq!((img.width, img.height), (256, 192));
    let kitty = encode_kitty_rgba(&img.pixels, img.width, img.height, 40, 20, true);
    assert!(kitty.starts_with("\x1b_G"));
    let sixel = encode_sixel_rgba(&img.pixels, 32, 24);
    assert!(sixel.starts_with("\x1bP") && sixel.ends_with("\x1b\\"));
}
