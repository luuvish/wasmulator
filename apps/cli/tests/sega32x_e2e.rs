// SPDX-License-Identifier: MIT
//! End-to-end integration tests wiring `wasmulator-cli` against the real `wasmulator-32x` core:
//! - `.32x` cartridge auto-detection without `--system`, plus built-in clean-room HLE MARS
//!   bootstrap & synthetic Quad-CPU / SuperVDP / PWM smoke boot
//! - Headless `run` (320×224 PNG, 48 kHz stereo WAV, M68k JSONL CPU trace, `--32x-six-button` /
//!   `--no-32x-six-button`, `--32x-composite` / `--no-32x-composite`, `--region ntsc-u/ntsc-j/pal`,
//!   `--firmware 32x-g/32x-m/32x-s`, `--native-jit` parity, and Slot 1 `.srm` SRAM persistence)
//! - `test-suite` (`tests/suites/32x.toml`: all 4 required clean-room cases + `[determinism]`
//!   SaveState split-run & Dirty-Page Rewind round-trip via `tests/movies/32x-smoke.wmov.jsonl`
//!   = 6/6 required PASS offline)
//! - `bench` (synthetic smoke & Cranelift native-jit parity + JSON output)
//! - `movie` (`tests/movies/32x-smoke.wmov.jsonl` `WMOV` v2 & legacy v1 conversion/replay)
//! - `compare` (`trace`, bit-exact 2D `frame`, `audio`)
//! - `cheats` (32X Action Replay `10FF`/`D0FF`/`16`/`36` + Raw RAM targeting 68k WRAM & SH-2 SDRAM)
//! - `debug --gdb` Quad-CPU RSP wire session (Thread 1 M68000 `<architecture>m68k</architecture>`,
//!   Thread 2 Z80 `<architecture>z80</architecture>`, Thread 3 Master SH-2
//!   `<architecture>sh2</architecture>`, Thread 4 Slave SH-2 `<architecture>sh2</architecture>`,
//!   `BUS_68K`/`Z80_RAM`/`SDRAM_32X` memory R/W, breakpoints, step, detach) + REPL
//! - `tui` 4-panel rendering (Kitty/Sixel/Half-Block), Quad-CPU `F3` cycling, MARS `COMM0..7` +
//!   DREQ FIFO + 32X SuperVDP + MD VDP + PWM/YM2612/PSG inspector panel, `F6`/`F12` live toggles,
//!   6-button pad controls, SaveState & Rewind.

#![cfg(feature = "sys-32x")]

use std::fs;
use std::io::Cursor;
use std::path::PathBuf;

use crossterm::event::{KeyCode, KeyEvent, KeyModifiers};
use ratatui::backend::TestBackend;
use ratatui::Terminal;
use wasmulator_32x::{
    build_hle_sh2_boot_rom, build_synthetic_32x_smoke_rom, smoke_addrs, MarsHeader, Sega32xMachine,
    HLE_MASTER_INITIAL_SP, HLE_SLAVE_INITIAL_SP, SEGA32X_BOOT_M_BYTES, SEGA32X_BOOT_S_BYTES,
    SEGA32X_DISPLAY_HEIGHT, SEGA32X_DISPLAY_WIDTH,
};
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
use wasmulator_cli::test_suite::execute_test_suite;
use wasmulator_cli::tui::graphics::{encode_kitty_rgba, encode_sixel_rgba, GraphicsProtocol};
use wasmulator_cli::tui::state::TuiApp;
use wasmulator_cli::tui::ui::draw_tui;
use wasmulator_core_api::{button_bits, InputFrame, SystemId, INPUT_FRAME_V1_BYTES};
use wasmulator_runtime::{
    CheatEngine, WmovMovie, WMOV_FORMAT_VERSION_V1, WMOV_HEADER_LEN, WMOV_MAGIC,
};

fn temp_test_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("wasmulator-32x-e2e-{tag}-{}", std::process::id()));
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
fn sega32x_autodetects_32x_and_smoke_dumps_png_wav_trace_firmware_sram_and_flags() {
    let dir = temp_test_dir("run-media");
    let factory = DefaultMachineFactory;
    let rom = build_synthetic_32x_smoke_rom();
    let rom_path = dir.join("smoke.32x");
    fs::write(&rom_path, &rom).unwrap();

    // Clean-room HLE SH-2 boot ROM images (2 KiB `32x-m`, 1 KiB `32x-s`) matching parsed MARS header.
    let mars_hdr = MarsHeader::parse(&rom);
    let mut boot_m = build_hle_sh2_boot_rom(
        mars_hdr.master_entry_pc,
        HLE_MASTER_INITIAL_SP,
        mars_hdr.master_vbr,
    );
    boot_m.resize(SEGA32X_BOOT_M_BYTES, 0);
    let mut boot_s = build_hle_sh2_boot_rom(
        mars_hdr.slave_entry_pc,
        HLE_SLAVE_INITIAL_SP,
        mars_hdr.slave_vbr,
    );
    boot_s.resize(SEGA32X_BOOT_S_BYTES, 0);
    assert_eq!(boot_m.len(), SEGA32X_BOOT_M_BYTES);
    assert_eq!(boot_s.len(), SEGA32X_BOOT_S_BYTES);
    let boot_m_path = dir.join("32x_m.bin");
    let boot_s_path = dir.join("32x_s.bin");
    fs::write(&boot_m_path, &boot_m).unwrap();
    fs::write(&boot_s_path, &boot_s).unwrap();

    let png_path = dir.join("32x-frame.png");
    let wav_path = dir.join("32x-audio.wav");
    let trace_path = dir.join("32x-trace.jsonl");
    let save_path = dir.join("smoke.srm");

    // 1. Run `.32x` WITHOUT `--system`, dumping 320×224 PNG, 48 kHz WAV, M68k trace, and `.srm`.
    let rep = execute_run(
        &RunArgs {
            system: None,
            media: vec![rom_path.to_string_lossy().into_owned()],
            save: Some(save_path.clone()),
            firmware: vec![
                format!("32x-m={}", boot_m_path.display()),
                format!("32x-s={}", boot_s_path.display()),
            ],
            frames: Some(10),
            dump_frame: Some(png_path.clone()),
            dump_audio: Some(wav_path.clone()),
            dump_trace: Some(trace_path.clone()),
            sega32x_six_button: Some(true),
            no_sega32x_composite: true,
            ..Default::default()
        },
        &factory,
    )
    .unwrap();
    assert_eq!(rep.system, SystemId::Sega32x);
    assert_eq!(rep.frames_executed, 10);
    assert!(rep.total_cycles > 0);
    assert!(rep.trace_records_written > 0);
    let hash_base = rep.final_frame_hash.expect("32X frame hash");
    assert_ne!(hash_base, 0);

    let img = read_rgba_png(&png_path).unwrap();
    assert_eq!(
        (img.width, img.height),
        (
            u32::from(SEGA32X_DISPLAY_WIDTH),
            u32::from(SEGA32X_DISPLAY_HEIGHT)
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

    // 2. Verify Battery SRAM persistence across independent runs (`smoke_addrs::SRAM_MAGIC_ADDR`).
    assert!(save_path.is_file(), "32X SRAM file must flush to disk");
    let saved = fs::read(&save_path).unwrap();
    assert!(!saved.is_empty());
    assert_eq!(
        saved[0], 0x32,
        "32X smoke SRAM magic byte 0x32 must persist"
    );
    assert_eq!(smoke_addrs::SRAM_MAGIC_ADDR, 0x0020_0001);

    // 3. Verify composite blend, 3-button pad, NTSC-J & PAL regions, and `--native-jit` parity.
    let rep_smoke = execute_run(
        &RunArgs {
            system: Some(String::from("32x")),
            frames: Some(10),
            ..Default::default()
        },
        &factory,
    )
    .unwrap();
    assert_eq!(rep_smoke.system, SystemId::Sega32x);

    let png_comp = dir.join("32x-comp.png");
    let rep_comp = execute_run(
        &RunArgs {
            system: Some(String::from("32x")),
            region: Some(String::from("ntsc-j")),
            no_sega32x_six_button: true,
            sega32x_composite: Some(true),
            frames: Some(10),
            dump_frame: Some(png_comp.clone()),
            ..Default::default()
        },
        &factory,
    )
    .unwrap();
    assert_eq!(rep_comp.system, SystemId::Sega32x);
    let img_comp = read_rgba_png(&png_comp).unwrap();
    assert_eq!(
        (img_comp.width, img_comp.height),
        (
            u32::from(SEGA32X_DISPLAY_WIDTH),
            u32::from(SEGA32X_DISPLAY_HEIGHT)
        )
    );

    let rep_pal = execute_run(
        &RunArgs {
            system: Some(String::from("32x")),
            region: Some(String::from("pal")),
            frames: Some(8),
            ..Default::default()
        },
        &factory,
    )
    .unwrap();
    assert_eq!(rep_pal.system, SystemId::Sega32x);
    assert!(rep_pal.final_frame_hash.is_some());

    #[cfg(feature = "native-jit")]
    {
        let rep_jit = execute_run(
            &RunArgs {
                system: Some(String::from("32x")),
                frames: Some(10),
                native_jit: true,
                ..Default::default()
            },
            &factory,
        )
        .unwrap();
        assert_eq!(rep_jit.final_frame_hash, rep_smoke.final_frame_hash);
    }

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn sega32x_test_suite_manifest_passes_all_6_required_and_determinism_offline() {
    let dir = temp_test_dir("test-suite");
    let manifest_path = repo_root().join("tests/suites/32x.toml");
    let json_out = dir.join("32x-suite-report.json");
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

    assert_eq!(report.system, "32x");
    assert!(
        report.all_required_passed(),
        "expected all 6 required 32X suite cases + determinism to pass: {:#?}",
        report.outcomes
    );
    assert_eq!(report.passed_required, 6);
    assert_eq!(report.failed_required, 0);

    for expected in [
        "determinism-savestate-split-run",
        "determinism-rewind-round-trip",
        "32x-boot-hle-ntsc-u-6button-120f",
        "32x-region-ntsc-j-3button-120f",
        "32x-timing-pal-50hz-120f",
        "32x-vdp-rle-pri-through-dreq-180f",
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
fn sega32x_bench_runs_synthetic_smoke_and_native_jit_with_json_output() {
    let dir = temp_test_dir("bench");
    let factory = DefaultMachineFactory;
    let json_path = dir.join("32x-bench.json");

    let rep = execute_bench(
        &BenchArgs {
            system: Some(String::from("32x")),
            frames: 15,
            warmup: 3,
            json_out: Some(json_path.clone()),
            ..Default::default()
        },
        &factory,
    )
    .unwrap();
    assert_eq!(rep.system, "32x");
    assert_eq!(rep.media, "32x-synthetic-smoke.32x");
    assert_eq!(rep.frames, 15);
    assert!(rep.fps > 0.0);
    assert!(rep.realtime_multiplier > 0.0);
    assert_ne!(rep.final_frame_hash, "0000000000000000");
    assert!(json_path.is_file());

    #[cfg(feature = "native-jit")]
    {
        let rep_ir = execute_bench(
            &BenchArgs {
                system: Some(String::from("32x")),
                frames: 15,
                warmup: 3,
                sega32x_wasm_jit: true,
                ..Default::default()
            },
            &factory,
        )
        .unwrap();
        assert_eq!(rep_ir.system, "32x");
        assert_eq!(rep_ir.final_frame_hash, rep.final_frame_hash);
    }

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn sega32x_movie_conversion_v1_v2_and_replay_determinism() {
    let dir = temp_test_dir("movie");
    let factory = DefaultMachineFactory;

    let smoke_jsonl = repo_root().join("tests/movies/32x-smoke.wmov.jsonl");
    let bin_path = dir.join("32x-smoke.wmov");
    let roundtrip_jsonl = dir.join("32x-smoke-rt.wmov.jsonl");

    convert_movie(MovieAction::Import, &smoke_jsonl, &bin_path).unwrap();
    convert_movie(MovieAction::Export, &bin_path, &roundtrip_jsonl).unwrap();

    let mov_orig = load_movie_file(&smoke_jsonl).unwrap();
    let mov_bin = load_movie_file(&bin_path).unwrap();
    let mov_rt = load_movie_file(&roundtrip_jsonl).unwrap();
    assert_eq!(mov_orig.header.system_id, SystemId::Sega32x);
    assert_eq!(mov_bin.header.system_id, SystemId::Sega32x);
    assert_eq!(mov_orig.total_frames(), 120);
    assert_eq!(mov_bin.total_frames(), 120);
    assert_eq!(mov_rt.total_frames(), 120);
    for f in 0..120 {
        assert_eq!(mov_orig.frame_at(f), mov_bin.frame_at(f));
        assert_eq!(mov_orig.frame_at(f), mov_rt.frame_at(f));
    }

    // Legacy WMOV v1 with SystemId::Sega32x (30) upgrades cleanly.
    let mut v1_bytes = vec![0u8; WMOV_HEADER_LEN];
    v1_bytes[0..4].copy_from_slice(&WMOV_MAGIC);
    v1_bytes[4..6].copy_from_slice(&WMOV_FORMAT_VERSION_V1.to_le_bytes());
    v1_bytes[8..10].copy_from_slice(&(SystemId::Sega32x as u16).to_le_bytes());
    v1_bytes[108..116].copy_from_slice(&2u64.to_le_bytes());
    let mut f0 = InputFrame::neutral();
    f0.pad_buttons[0] = button_bits::A | button_bits::B | button_bits::R | button_bits::START;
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
    assert_eq!(v1_mov.header.system_id, SystemId::Sega32x);
    assert_eq!(v1_mov.total_frames(), 2);
    assert_eq!(
        v1_mov.frame_at(0).unwrap().pad_buttons[0],
        f0.pad_buttons[0]
    );

    let run1 = execute_run(
        &RunArgs {
            system: Some(String::from("32x")),
            movie: Some(bin_path.clone()),
            frames: Some(30),
            ..Default::default()
        },
        &factory,
    )
    .unwrap();
    let run2 = execute_run(
        &RunArgs {
            system: Some(String::from("32x")),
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
fn sega32x_compare_trace_frame_and_audio_modes() {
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
                system: Some(String::from("32x")),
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
    assert!(trep.passed, "32X trace compare failed: {}", trep.summary);

    let fa = read_rgba_png(&png_a).unwrap();
    let fb = read_rgba_png(&png_b).unwrap();
    let frep = compare_frames(&fa, &fb, &FrameCompareConfig::default()).unwrap();
    assert!(
        frep.passed && frep.exact_match,
        "32X frame compare failed: {}",
        frep.summary
    );

    let aa = read_wav(&wav_a).unwrap();
    let ab = read_wav(&wav_b).unwrap();
    let arep = compare_audio(&aa, &ab, &AudioCompareConfig::default()).unwrap();
    assert!(arep.passed, "32X audio compare failed: {}", arep.summary);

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
fn sega32x_action_replay_and_raw_cheats_mutate_wram_and_sdram() {
    let dir = temp_test_dir("cheats");
    let cheat_file = dir.join("32x.cht");
    fs::write(
        &cheat_file,
        "# Clean-room Sega 32X Action Replay + Raw RAM cheats\n\
         10FF0060 1234\n\
         \n\
         D0FF0060 1234\n\
         16003020 CAFE\n\
         \n\
         36003022 0099\n\
         06003024:DEADBEEF\n",
    )
    .unwrap();

    let factory = DefaultMachineFactory;
    let cfg = MachineLaunchConfig::new(SystemId::Sega32x, None);
    let mut machine = factory.create(&cfg).unwrap();
    mount_launch_assets(&mut *machine, &cfg).unwrap();

    let cheats = parse_cheat_specs(
        SystemId::Sega32x,
        &[format!("@{}", cheat_file.to_string_lossy())],
    )
    .unwrap();
    assert_eq!(cheats.table().entries().len(), 4);

    let _ = run_machine(
        &mut *machine,
        &RunArgs {
            system: Some(String::from("32x")),
            frames: Some(2),
            ..Default::default()
        },
        &cheats,
    )
    .unwrap();

    let insp = machine.inspector().expect("32X DebugInspector");
    let mut wram = [0u8; 2];
    assert_eq!(insp.read_memory(0, 0x0060, &mut wram), 2);
    assert_eq!(wram, [0x12, 0x34]);

    let mut sdram = [0u8; 8];
    assert_eq!(insp.read_memory(1, 0x3020, &mut sdram), 8);
    assert_eq!(&sdram[0..3], &[0xCA, 0xFE, 0x99]);
    assert_eq!(&sdram[4..8], &[0xDE, 0xAD, 0xBE, 0xEF]);

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn sega32x_quad_cpu_gdb_rsp_wire_session_and_repl() {
    let factory = DefaultMachineFactory;
    let cfg = MachineLaunchConfig::new(SystemId::Sega32x, None);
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
        "Mff0090,4:11223344",
        "mff0090,4",
        // Thread 2: Z80 (Sound)
        "Hg2",
        "qC",
        "qXfer:features:read:target.xml:0,4000",
        "M0010,2:abcd",
        "m0010,2",
        // Thread 3: Master SH-2
        "Hg3",
        "qC",
        "qXfer:features:read:target.xml:0,4000",
        "g",
        "M06003000,4:cafebabe",
        "m26003000,4",
        // Thread 4: Slave SH-2
        "Hg4",
        "qC",
        "qXfer:features:read:target.xml:0,4000",
        "g",
        // Switch back to M68000, set BP, step, clear BP, detach
        "Hg1",
        "Z0,000210,2",
        "s",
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
    assert_eq!(replies[2], "m1,2,3,4");
    assert_eq!(replies[3], "OK");
    assert!(replies[4].contains("<architecture>m68k</architecture>"));
    assert!(replies[4].contains("org.gnu.gdb.m68k.core"));
    assert_eq!(replies[5].len(), 18 * 8); // 18 × 32-bit BE M68000 registers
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
    assert_eq!(replies[16], "QC3");
    assert!(replies[17].contains("<architecture>sh2</architecture>"));
    assert!(replies[17].contains("org.gnu.gdb.sh.core"));
    assert_eq!(replies[18].len(), 23 * 8); // 23 × 32-bit BE SH-2 registers
    assert_eq!(replies[19], "OK");
    assert_eq!(replies[20], "cafebabe"); // Cache-through 0x26003000 mirrors SDRAM 0x06003000

    assert_eq!(replies[21], "OK");
    assert_eq!(replies[22], "QC4");
    assert!(replies[23].contains("<architecture>sh2</architecture>"));
    assert_eq!(replies[24].len(), 23 * 8);

    assert_eq!(replies[25], "OK");
    assert_eq!(replies[26], "OK");
    assert_eq!(replies[27], "S05");
    assert_eq!(replies[28], "OK");
    assert_eq!(replies[29], "OK");

    // Interactive REPL cycling all 4 Sega 32X CPUs.
    let script =
        "cpu\nregs\ncpu z80\nregs\ncpu master\nregs\ncpu slave\nregs\ncpu m68k\nstep 1\nvideo\nquit\n";
    let mut repl_out = Vec::new();
    run_interactive_repl(&mut *machine, Cursor::new(script), &mut repl_out).unwrap();
    let text = String::from_utf8(repl_out).unwrap();
    assert!(text.contains("M68000"));
    assert!(text.contains("Z80 (Sound)"));
    assert!(text.contains("Master SH-2"));
    assert!(text.contains("Slave SH-2"));
    assert!(text.contains("Video frame="));
}

#[test]
fn sega32x_tui_4_panel_quad_cpu_mars_comm_supervdp_hotkeys_and_savestate_rewind() {
    let factory = DefaultMachineFactory;
    let cfg = MachineLaunchConfig::new(SystemId::Sega32x, None);
    let mut machine = factory.create(&cfg).unwrap();
    mount_launch_assets(&mut *machine, &cfg).unwrap();

    let mut app = TuiApp::new(
        machine,
        String::from("32x-synthetic-smoke.32x"),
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
    assert!(screen.contains("32X MARS COMM / SuperVDP / MD VDP / PWM+YM2612"));
    assert!(screen.contains("MARS:"));
    assert!(screen.contains("VDP :"));
    assert!(screen.contains("SND :"));

    // Verify Kitty & Sixel pixel encoders succeed against live 32X framebuffer.
    let rgba = app.composite_viewport_rgba().unwrap().unwrap();
    assert_eq!(
        (rgba.width, rgba.height),
        (
            u32::from(SEGA32X_DISPLAY_WIDTH),
            u32::from(SEGA32X_DISPLAY_HEIGHT)
        )
    );
    let kitty = encode_kitty_rgba(&rgba.pixels, rgba.width, rgba.height, 40, 14, true);
    assert!(kitty.starts_with("\x1b_G"));
    let sixel = encode_sixel_rgba(&rgba.pixels, rgba.width, rgba.height);
    assert!(sixel.starts_with("\x1bP0;1;0q") && sixel.ends_with("\x1b\\"));

    // Cycle Quad-CPU via F3: M68000 -> Z80 -> Master SH-2 -> Slave SH-2 -> M68000
    assert_eq!(app.selected_cpu_id, 0);
    app.handle_key(KeyEvent::new(KeyCode::F(3), KeyModifiers::NONE))
        .unwrap();
    assert_eq!(app.selected_cpu_id, 1);
    assert_eq!(app.inspector_cache.cpu_label, "Z80 (Sound)");
    app.handle_key(KeyEvent::new(KeyCode::F(3), KeyModifiers::NONE))
        .unwrap();
    assert_eq!(app.selected_cpu_id, 2);
    assert_eq!(app.inspector_cache.cpu_label, "Master SH-2");
    app.handle_key(KeyEvent::new(KeyCode::F(3), KeyModifiers::NONE))
        .unwrap();
    assert_eq!(app.selected_cpu_id, 3);
    assert_eq!(app.inspector_cache.cpu_label, "Slave SH-2");
    app.handle_key(KeyEvent::new(KeyCode::F(3), KeyModifiers::NONE))
        .unwrap();
    assert_eq!(app.selected_cpu_id, 0);

    // Live hotkeys: F6 (3B/6B Pad Mode), F12 (Composite Blend).
    let init_6b = app.sega32x_six_button;
    app.handle_key(KeyEvent::new(KeyCode::F(6), KeyModifiers::NONE))
        .unwrap();
    assert_eq!(app.sega32x_six_button, !init_6b);
    let m32x = app
        .machine
        .as_any()
        .downcast_ref::<Sega32xMachine>()
        .unwrap();
    assert_eq!(
        m32x.config().pad_mode.is_six_button(),
        app.sega32x_six_button
    );

    let init_comp = app.sega32x_composite_blend;
    app.handle_key(KeyEvent::new(KeyCode::F(12), KeyModifiers::NONE))
        .unwrap();
    assert_eq!(app.sega32x_composite_blend, !init_comp);

    // 6-button input keys (`z`=A, `e`=C/R, `w`=Z, `s`=Mode) + SaveState + Rewind.
    app.handle_key(KeyEvent::new(KeyCode::Char('e'), KeyModifiers::NONE))
        .unwrap();
    app.handle_key(KeyEvent::new(KeyCode::Char('s'), KeyModifiers::NONE))
        .unwrap();
    app.step_frame().unwrap();
    assert_ne!(
        app.current_input.pad_buttons[0] & (button_bits::R | button_bits::MODE),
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
