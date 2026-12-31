// SPDX-License-Identifier: MIT
//! End-to-end integration tests wiring `wasmulator-cli` against the real `wasmulator-neogeo` core:
//! - `.neo` cartridge auto-detection without `--system`, plus built-in clean-room HLE BIOS &
//!   synthetic Dual-CPU (M68000 + Z80A) / LSPC2 / YM2610 OPNB smoke boot
//! - Headless `run` (`320×224` & `--neogeo-crop-overscan` `304×224` PNG, 48 kHz stereo WAV,
//!   M68k JSONL CPU trace, `--neogeo-mode aes|mvs`, `--region us|jp|eu`, `--neogeo-sprite-limit` /
//!   `--no-neogeo-sprite-limit`, `--neogeo-bios-mode auto|hle|bios`, `--neogeo-dip`, BYO
//!   `--firmware neogeo-bios=...`, and Slot 1 AES Memory Card `.mem` + Slot 2 MVS NVRAM `.nv`)
//! - `test-suite` (`tests/suites/neogeo.toml`: all 4 required clean-room cases + `[determinism]`
//!   SaveState split-run & Dirty-Page Rewind round-trip via `tests/movies/neogeo-smoke.wmov.jsonl`
//!   = 6/6 required PASS offline)
//! - `bench` (synthetic smoke + JSON output)
//! - `movie` (`tests/movies/neogeo-smoke.wmov.jsonl` `WMOV` v2 & legacy v1 conversion/replay)
//! - `compare` (`trace`, bit-exact 2D `frame`, `audio`)
//! - `cheats` (`NeoGeoCheatDecoder` raw 68k WRAM + Z80 RAM cheats)
//! - `debug --gdb` Dual-CPU RSP wire session (Thread 1 M68000 `<architecture>m68k</architecture>`,
//!   Thread 2 Z80A `<architecture>z80</architecture>`, `WRAM_68K`/`Z80_RAM` R/W, breakpoints,
//!   step, detach) + interactive REPL
//! - `tui` 4-panel rendering (Kitty/Sixel/Half-Block), Dual-CPU `F3` cycling, LSPC2 & YM2610
//!   telemetry, `F6` live `320×224` <-> `304×224` overscan crop toggle, `F11` 96-sprite limit
//!   toggle, arcade buttons, SaveState & Rewind.

#![cfg(feature = "sys-neogeo")]

use std::fs;
use std::io::Cursor;
use std::path::PathBuf;

use crossterm::event::{KeyCode, KeyEvent, KeyModifiers};
use ratatui::backend::TestBackend;
use ratatui::Terminal;
use wasmulator_cli::bench::execute_bench;
use wasmulator_cli::cli::{
    collect_all_media_slots, BenchArgs, CompareArgs, CompareMode, MovieAction, RunArgs,
    TestSuiteArgs,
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
use wasmulator_cli::test_suite::execute_test_suite;
use wasmulator_cli::tui::graphics::{encode_kitty_rgba, encode_sixel_rgba, GraphicsProtocol};
use wasmulator_cli::tui::state::TuiApp;
use wasmulator_cli::tui::ui::draw_tui;
use wasmulator_core_api::{InputFrame, SystemId, INPUT_FRAME_V1_BYTES};
use wasmulator_neogeo::{
    build_clean_room_hle_bios, build_synthetic_smoke_rom, neogeo_button_bits, smoke_addrs,
    NeoGeoMachine, NeoGeoMachineMode, NeoGeoRegion, NEOGEO_BIOS_BYTES,
    NEOGEO_DISPLAY_CROPPED_WIDTH, NEOGEO_DISPLAY_HEIGHT, NEOGEO_DISPLAY_WIDTH,
    NEOGEO_MEMCARD_BYTES, NEOGEO_NVRAM_BYTES,
};
use wasmulator_runtime::{
    CheatEngine, WmovMovie, WMOV_FORMAT_VERSION_V1, WMOV_HEADER_LEN, WMOV_MAGIC,
};

fn temp_test_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "wasmulator-neogeo-e2e-{tag}-{}",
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
fn neogeo_autodetects_neo_runs_320_and_304_crop_byo_bios_memcard_nvram_and_flags() {
    let dir = temp_test_dir("run-media");
    let factory = DefaultMachineFactory;
    let rom = build_synthetic_smoke_rom();
    let rom_path = dir.join("smoke.neo");
    fs::write(&rom_path, &rom).unwrap();

    // Clean-room 128 KiB synthetic BIOS mounted through BYO `neogeo-bios` slot.
    let byo_bios = build_clean_room_hle_bios(NeoGeoMachineMode::Aes, NeoGeoRegion::Us);
    assert_eq!(byo_bios.len(), NEOGEO_BIOS_BYTES);
    let bios_path = dir.join("neogeo_bios.bin");
    fs::write(&bios_path, &byo_bios).unwrap();

    let png_full = dir.join("neogeo-320.png");
    let wav_path = dir.join("neogeo-audio.wav");
    let trace_path = dir.join("neogeo-trace.jsonl");
    let memcard_path = dir.join("card.mem");
    let nvram_path = dir.join("backup.nv");

    // 1. Run `.neo` WITHOUT `--system`, dumping 320×224 PNG, 48 kHz stereo WAV, M68k trace,
    //    BYO `neogeo-bios`, and AES Memory Card (slot 1) + MVS NVRAM (slot 2) persistence.
    let rep = execute_run(
        &RunArgs {
            system: None,
            media: vec![
                rom_path.to_string_lossy().into_owned(),
                memcard_path.to_string_lossy().into_owned(),
                nvram_path.to_string_lossy().into_owned(),
            ],
            firmware: vec![format!("neogeo-bios={}", bios_path.display())],
            neogeo_mode: Some(String::from("mvs")),
            neogeo_bios_mode: Some(String::from("auto")),
            neogeo_dip: Some(0x15),
            frames: Some(12),
            dump_frame: Some(png_full.clone()),
            dump_audio: Some(wav_path.clone()),
            dump_trace: Some(trace_path.clone()),
            ..Default::default()
        },
        &factory,
    )
    .unwrap();
    assert_eq!(rep.system, SystemId::NeoGeo);
    assert_eq!(rep.frames_executed, 12);
    assert!(rep.total_cycles > 0);
    assert!(rep.trace_records_written > 0);
    let hash_full = rep.final_frame_hash.expect("Neo Geo frame hash");
    assert_ne!(hash_full, 0);

    let img_full = read_rgba_png(&png_full).unwrap();
    assert_eq!(
        (img_full.width, img_full.height),
        (
            u32::from(NEOGEO_DISPLAY_WIDTH),
            u32::from(NEOGEO_DISPLAY_HEIGHT)
        )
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

    // 2. Verify persistent AES Memory Card (`0xA5`) and MVS Backup NVRAM (`0x5AA5`) flush to disk.
    assert!(memcard_path.is_file(), "Neo Geo .mem card must flush");
    let memcard_bytes = fs::read(&memcard_path).unwrap();
    assert_eq!(memcard_bytes.len(), NEOGEO_MEMCARD_BYTES);
    assert_eq!(memcard_bytes[0], 0xA5);
    assert_eq!(smoke_addrs::MEMCARD_MAGIC_ADDR, 0x0080_0001);

    assert!(nvram_path.is_file(), "Neo Geo .nv NVRAM must flush");
    let nvram_bytes = fs::read(&nvram_path).unwrap();
    assert_eq!(nvram_bytes.len(), NEOGEO_NVRAM_BYTES);
    assert_eq!(&nvram_bytes[0..2], &[0x5A, 0xA5]);
    assert_eq!(smoke_addrs::NVRAM_MAGIC_ADDR, 0x00D0_0000);

    // 3. Verify `--neogeo-crop-overscan` produces exact `304×224` PNG + `--no-neogeo-sprite-limit`.
    let png_crop = dir.join("neogeo-304.png");
    let rep_crop = execute_run(
        &RunArgs {
            system: Some(String::from("neogeo")),
            neogeo_mode: Some(String::from("aes")),
            region: Some(String::from("eu")),
            neogeo_crop_overscan: Some(true),
            no_neogeo_sprite_limit: true,
            neogeo_bios_mode: Some(String::from("hle")),
            frames: Some(12),
            dump_frame: Some(png_crop.clone()),
            ..Default::default()
        },
        &factory,
    )
    .unwrap();
    assert_eq!(rep_crop.system, SystemId::NeoGeo);
    let img_crop = read_rgba_png(&png_crop).unwrap();
    assert_eq!(
        (img_crop.width, img_crop.height),
        (
            u32::from(NEOGEO_DISPLAY_CROPPED_WIDTH),
            u32::from(NEOGEO_DISPLAY_HEIGHT)
        )
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn neogeo_test_suite_manifest_passes_all_6_required_and_determinism_offline() {
    let dir = temp_test_dir("test-suite");
    let manifest_path = repo_root().join("tests/suites/neogeo.toml");
    let json_out = dir.join("neogeo-suite-report.json");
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

    assert_eq!(report.system, "neogeo");
    assert!(
        report.all_required_passed(),
        "expected all 6 required Neo Geo suite cases + determinism to pass: {:#?}",
        report.outcomes
    );
    assert_eq!(report.passed_required, 6);
    assert_eq!(report.failed_required, 0);

    for expected in [
        "determinism-savestate-split-run",
        "determinism-rewind-round-trip",
        "neogeo-boot-hle-aes-us-120f",
        "neogeo-mvs-jp-crop-nvram-dips-120f",
        "neogeo-aes-eu-unlimited-sprites-120f",
        "neogeo-lspc2-shrink-ym2610-adpcm-180f",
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
fn neogeo_bench_runs_synthetic_smoke_with_json_output() {
    let dir = temp_test_dir("bench");
    let factory = DefaultMachineFactory;
    let json_path = dir.join("neogeo-bench.json");

    let rep = execute_bench(
        &BenchArgs {
            system: Some(String::from("neogeo")),
            frames: 15,
            warmup: 3,
            json_out: Some(json_path.clone()),
            ..Default::default()
        },
        &factory,
    )
    .unwrap();
    assert_eq!(rep.system, "neogeo");
    assert_eq!(rep.media, "neogeo-synthetic-smoke.neo");
    assert_eq!(rep.frames, 15);
    assert!(rep.fps > 0.0);
    assert!(rep.realtime_multiplier > 0.0);
    assert_ne!(rep.final_frame_hash, "0000000000000000");
    assert!(json_path.is_file());

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn neogeo_movie_conversion_v1_v2_and_replay_determinism() {
    let dir = temp_test_dir("movie");
    let factory = DefaultMachineFactory;

    let smoke_jsonl = repo_root().join("tests/movies/neogeo-smoke.wmov.jsonl");
    let bin_path = dir.join("neogeo-smoke.wmov");
    let roundtrip_jsonl = dir.join("neogeo-smoke-rt.wmov.jsonl");

    convert_movie(MovieAction::Import, &smoke_jsonl, &bin_path).unwrap();
    convert_movie(MovieAction::Export, &bin_path, &roundtrip_jsonl).unwrap();

    let mov_orig = load_movie_file(&smoke_jsonl).unwrap();
    let mov_bin = load_movie_file(&bin_path).unwrap();
    let mov_rt = load_movie_file(&roundtrip_jsonl).unwrap();
    assert_eq!(mov_orig.header.system_id, SystemId::NeoGeo);
    assert_eq!(mov_bin.header.system_id, SystemId::NeoGeo);
    assert_eq!(mov_orig.total_frames(), 120);
    assert_eq!(mov_bin.total_frames(), 120);
    assert_eq!(mov_rt.total_frames(), 120);
    for f in 0..120 {
        assert_eq!(mov_orig.frame_at(f), mov_bin.frame_at(f));
        assert_eq!(mov_orig.frame_at(f), mov_rt.frame_at(f));
    }

    // Legacy WMOV v1 with SystemId::NeoGeo (18) upgrades cleanly.
    let mut v1_bytes = vec![0u8; WMOV_HEADER_LEN];
    v1_bytes[0..4].copy_from_slice(&WMOV_MAGIC);
    v1_bytes[4..6].copy_from_slice(&WMOV_FORMAT_VERSION_V1.to_le_bytes());
    v1_bytes[8..10].copy_from_slice(&(SystemId::NeoGeo as u16).to_le_bytes());
    v1_bytes[108..116].copy_from_slice(&2u64.to_le_bytes());
    let mut f0 = InputFrame::neutral();
    f0.pad_buttons[0] = neogeo_button_bits::A | neogeo_button_bits::C | neogeo_button_bits::START;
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
    assert_eq!(v1_mov.header.system_id, SystemId::NeoGeo);
    assert_eq!(v1_mov.total_frames(), 2);
    assert_eq!(
        v1_mov.frame_at(0).unwrap().pad_buttons[0],
        f0.pad_buttons[0]
    );

    let run1 = execute_run(
        &RunArgs {
            system: Some(String::from("neogeo")),
            movie: Some(bin_path.clone()),
            frames: Some(30),
            ..Default::default()
        },
        &factory,
    )
    .unwrap();
    let run2 = execute_run(
        &RunArgs {
            system: Some(String::from("neogeo")),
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
fn neogeo_compare_trace_frame_and_audio_modes() {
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
                system: Some(String::from("neogeo")),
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
    assert!(
        trep.passed,
        "Neo Geo trace compare failed: {}",
        trep.summary
    );

    let fa = read_rgba_png(&png_a).unwrap();
    let fb = read_rgba_png(&png_b).unwrap();
    let frep = compare_frames(&fa, &fb, &FrameCompareConfig::default()).unwrap();
    assert!(
        frep.passed && frep.exact_match,
        "Neo Geo frame compare failed: {}",
        frep.summary
    );

    let aa = read_wav(&wav_a).unwrap();
    let ab = read_wav(&wav_b).unwrap();
    let arep = compare_audio(&aa, &ab, &AudioCompareConfig::default()).unwrap();
    assert!(
        arep.passed,
        "Neo Geo audio compare failed: {}",
        arep.summary
    );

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
fn neogeo_cheats_mutate_m68k_wram_and_z80_ram() {
    let dir = temp_test_dir("cheats");
    let cheat_file = dir.join("neogeo.cht");
    fs::write(
        &cheat_file,
        "# Clean-room Neo Geo 68k WRAM + Z80 RAM cheats\n\
         100100:99\n\
         100102:16:03E7\n\
         100104:DEADBEEF\n\
         1:F820:8:55\n",
    )
    .unwrap();

    let factory = DefaultMachineFactory;
    let cfg = MachineLaunchConfig::new(SystemId::NeoGeo, None);
    let mut machine = factory.create(&cfg).unwrap();
    mount_launch_assets(&mut *machine, &cfg).unwrap();

    let cheats = parse_cheat_specs(
        SystemId::NeoGeo,
        &[format!("@{}", cheat_file.to_string_lossy())],
    )
    .unwrap();
    assert_eq!(cheats.table().entries().len(), 4);

    let _ = run_machine(
        &mut *machine,
        &RunArgs {
            system: Some(String::from("neogeo")),
            frames: Some(2),
            ..Default::default()
        },
        &cheats,
    )
    .unwrap();

    let insp = machine.inspector().expect("Neo Geo DebugInspector");
    let mut wram = [0u8; 8];
    assert_eq!(insp.read_memory(0, 0x0100, &mut wram), 8);
    assert_eq!(wram[0], 0x99);
    assert_eq!(&wram[2..4], &[0x03, 0xE7]);
    assert_eq!(&wram[4..8], &[0xDE, 0xAD, 0xBE, 0xEF]);

    let mut z80_byte = [0u8; 1];
    assert_eq!(insp.read_memory(1, 0x0020, &mut z80_byte), 1);
    assert_eq!(z80_byte[0], 0x55);

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn neogeo_dual_cpu_gdb_rsp_wire_session_and_repl() {
    let factory = DefaultMachineFactory;
    let cfg = MachineLaunchConfig::new(SystemId::NeoGeo, None);
    let mut machine = factory.create(&cfg).unwrap();
    mount_launch_assets(&mut *machine, &cfg).unwrap();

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
        "M100200,4:11223344",
        "m100200,4",
        // Thread 2: Z80A Sound CPU
        "Hg2",
        "qC",
        "qXfer:features:read:target.xml:0,4000",
        "Mf810,2:abcd",
        "mf810,2",
        // Switch back to M68000, set BP, step, clear BP, detach
        "Hg1",
        "Z0,000122,2",
        "s",
        "z0,000122,2",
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
fn neogeo_tui_4_panel_dual_cpu_lspc2_crop_304_hotkeys_and_savestate_rewind() {
    let factory = DefaultMachineFactory;
    let cfg = MachineLaunchConfig::new(SystemId::NeoGeo, None);
    let mut machine = factory.create(&cfg).unwrap();
    mount_launch_assets(&mut *machine, &cfg).unwrap();

    let mut app = TuiApp::new(
        machine,
        String::from("neogeo-synthetic-smoke.neo"),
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
    assert!(screen.contains("Neo Geo LSPC2 / Fix / Palette / YM2610"));
    assert!(screen.contains("VID :"));
    assert!(screen.contains("SND :"));

    // Verify Kitty & Sixel pixel encoders succeed against live 320×224 Neo Geo framebuffer.
    let rgba = app.composite_viewport_rgba().unwrap().unwrap();
    assert_eq!(
        (rgba.width, rgba.height),
        (
            u32::from(NEOGEO_DISPLAY_WIDTH),
            u32::from(NEOGEO_DISPLAY_HEIGHT)
        )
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

    // Live hotkey F6 toggles horizontal overscan crop (`320×224` -> `304×224`).
    assert!(!app.neogeo_crop_overscan);
    app.handle_key(KeyEvent::new(KeyCode::F(6), KeyModifiers::NONE))
        .unwrap();
    assert!(app.neogeo_crop_overscan);
    app.step_frame().unwrap();
    let cropped = app.composite_viewport_rgba().unwrap().unwrap();
    assert_eq!(
        (cropped.width, cropped.height),
        (
            u32::from(NEOGEO_DISPLAY_CROPPED_WIDTH),
            u32::from(NEOGEO_DISPLAY_HEIGHT)
        )
    );

    // Live hotkey F11 toggles LSPC2 96-sprite/line hardware limit.
    let init_spr = app.neogeo_sprite_limit;
    app.handle_key(KeyEvent::new(KeyCode::F(11), KeyModifiers::NONE))
        .unwrap();
    assert_eq!(app.neogeo_sprite_limit, !init_spr);
    let ng = app
        .machine
        .as_any()
        .downcast_ref::<NeoGeoMachine>()
        .unwrap();
    assert_eq!(ng.config().sprite_limit, app.neogeo_sprite_limit);

    // Arcade input keys (`z`=A, `a`=C, `w`=Coin) + SaveState + Rewind.
    app.handle_key(KeyEvent::new(KeyCode::Char('z'), KeyModifiers::NONE))
        .unwrap();
    app.handle_key(KeyEvent::new(KeyCode::Char('a'), KeyModifiers::NONE))
        .unwrap();
    app.handle_key(KeyEvent::new(KeyCode::Char('w'), KeyModifiers::NONE))
        .unwrap();
    app.step_frame().unwrap();
    assert_ne!(
        app.current_input.pad_buttons[0]
            & (neogeo_button_bits::A | neogeo_button_bits::C | neogeo_button_bits::COIN),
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
fn neogeo_mvs_nvram_sav_routing_and_reload_persistence() {
    let dir = temp_test_dir("nvram-sav-persist");
    let factory = DefaultMachineFactory;
    let rom_path = dir.join("smoke.neo");
    fs::write(&rom_path, build_synthetic_smoke_rom()).unwrap();

    let memcard_path = dir.join("neogeo-memcard.mem");
    let web_nvram_path = dir.join("neogeo-mvs-nvram.sav");

    // 1. Verify CLI media & --save slot routing matches Web OPFS (`neogeo-mvs-nvram.sav` -> Slot 2 NVRAM).
    let (_, extra_media) = collect_all_media_slots(
        SystemId::NeoGeo,
        &[
            rom_path.to_string_lossy().into_owned(),
            memcard_path.to_string_lossy().into_owned(),
            web_nvram_path.to_string_lossy().into_owned(),
        ],
        None,
        None,
        None,
        None,
        None,
    )
    .unwrap();
    assert_eq!(extra_media.len(), 2);
    assert_eq!(extra_media[0], (1, memcard_path.clone()));
    assert_eq!(extra_media[1], (2, web_nvram_path.clone()));

    let (_, extra_save_nvram) = collect_all_media_slots(
        SystemId::NeoGeo,
        &[rom_path.to_string_lossy().into_owned()],
        Some(&web_nvram_path),
        None,
        None,
        None,
        None,
    )
    .unwrap();
    assert_eq!(extra_save_nvram, vec![(2, web_nvram_path.clone())]);

    let generic_sav = dir.join("game.sav");
    let (_, extra_save_memcard) = collect_all_media_slots(
        SystemId::NeoGeo,
        &[rom_path.to_string_lossy().into_owned()],
        Some(&generic_sav),
        None,
        None,
        None,
        None,
    )
    .unwrap();
    assert_eq!(extra_save_memcard, vec![(1, generic_sav)]);

    // 2. Run MVS smoke with Web-exported `neogeo-mvs-nvram.sav` and `neogeo-memcard.mem` (deferred creation).
    execute_run(
        &RunArgs {
            system: None,
            media: vec![
                rom_path.to_string_lossy().into_owned(),
                memcard_path.to_string_lossy().into_owned(),
                web_nvram_path.to_string_lossy().into_owned(),
            ],
            neogeo_mode: Some(String::from("mvs")),
            frames: Some(10),
            ..Default::default()
        },
        &factory,
    )
    .unwrap();

    let mut nvram_bytes = fs::read(&web_nvram_path).unwrap();
    assert_eq!(
        nvram_bytes.len(),
        NEOGEO_NVRAM_BYTES,
        "neogeo-mvs-nvram.sav must route to Slot 2 and flush full 64 KiB MVS NVRAM"
    );
    assert_eq!(&nvram_bytes[0..2], &[0x5A, 0xA5]);

    let mut memcard_bytes = fs::read(&memcard_path).unwrap();
    assert_eq!(memcard_bytes.len(), NEOGEO_MEMCARD_BYTES);
    assert_eq!(memcard_bytes[0], 0xA5);

    // 3. Seed custom sentinel data in high NVRAM & Memory Card offsets, re-run, and verify survival across save/reload.
    let nvram_sentinel = *b"MVS64K!!";
    let memcard_sentinel = *b"AES2K!!";
    nvram_bytes[0xFF00..0xFF08].copy_from_slice(&nvram_sentinel);
    fs::write(&web_nvram_path, &nvram_bytes).unwrap();
    memcard_bytes[0x0700..0x0707].copy_from_slice(&memcard_sentinel);
    fs::write(&memcard_path, &memcard_bytes).unwrap();

    execute_run(
        &RunArgs {
            system: None,
            media: vec![
                rom_path.to_string_lossy().into_owned(),
                memcard_path.to_string_lossy().into_owned(),
                web_nvram_path.to_string_lossy().into_owned(),
            ],
            neogeo_mode: Some(String::from("mvs")),
            frames: Some(6),
            ..Default::default()
        },
        &factory,
    )
    .unwrap();

    let reloaded_nvram = fs::read(&web_nvram_path).unwrap();
    assert_eq!(reloaded_nvram.len(), NEOGEO_NVRAM_BYTES);
    assert_eq!(&reloaded_nvram[0..2], &[0x5A, 0xA5]);
    assert_eq!(&reloaded_nvram[0xFF00..0xFF08], &nvram_sentinel);

    let reloaded_memcard = fs::read(&memcard_path).unwrap();
    assert_eq!(reloaded_memcard.len(), NEOGEO_MEMCARD_BYTES);
    assert_eq!(reloaded_memcard[0], 0xA5);
    assert_eq!(&reloaded_memcard[0x0700..0x0707], &memcard_sentinel);

    let _ = fs::remove_dir_all(&dir);
}
