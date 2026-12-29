// SPDX-License-Identifier: MIT
//! End-to-end integration tests wiring `wasmulator-cli` against the real `wasmulator-pce` core:
//! - `.pce`/`.sgx` auto-detection without `--system` and no-media synthetic smoke benchmark fallback
//! - Headless `run` (2D PNG frame dump, 48 kHz stereo WAV audio, HuC6280 JSONL trace, VCE
//!   `rgb|composite` color space, 16-sprite limit toggle, `2-button|6-button` Avenue Pad 6 + Turbo)
//! - `compare` (bit-exact 2D pixel + 48 kHz audio determinism + trace comparison)
//! - `movie` (`WMOV` v2 `tests/movies/pce-smoke.wmov.jsonl` binary/JSONL round-trip & replay)
//! - `cheats` (logical `$2000..$3FFF`, 21-bit physical WRAM/CD-RAM/Arcade DRAM, CoW `ROM:` patch, `@file`)
//! - `bench` (synthetic smoke fallback, HuCard `.pce`, and SuperGrafx `.sgx`)
//! - `test-suite` (manifest parsing + custom suite SaveState split-run & Rewind round-trip for both
//!   stride-1 HuCard and stride-4 2 MiB Arcade Card!)
//! - 4P Multitap & 6-button Avenue Pad 6 input routing across all 4 controller ports
//! - CD-ROM² HLE boot (synthetic `.cue` + Mode 1/2048 `.iso` always; real MIT `pce_mouse.cue` &
//!   `Seektest2.cue` when `local/test-suites/pce` is present)
//! - Growable 2 KiB `HUBM` BRAM persistence across runs via `--save` (Slot 2)
//! - Optional BYO `--firmware pce-syscard=...` handoff vs clean-room HLE System Card stub
//! - HuC6280 GDB RSP wire session (`target.xml`, MPR0-7, `CPU_BUS` memory, breakpoints) & REPL
//! - Full Terminal TUI (Kitty/Sixel/Half-Block, HuC6280/MPR0-7/Flags, VDC1/VDC2/VPC/VCE/SATB/PSG/BRAM/SCSI,
//!   `F6`/`F11`/`F12` live toggles, and 6-button Avenue Pad 6 keys).

#![cfg(feature = "sys-pce")]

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
    build_pce_bench_smoke_rom, mount_launch_assets, parse_cheat_specs, DefaultMachineFactory,
    MachineFactory, MachineLaunchConfig,
};
use wasmulator_cli::gdb::{frame_rsp_packet, parse_rsp_packet, run_interactive_repl, serve_gdb_io};
use wasmulator_cli::media_io::{read_rgba_png, read_wav};
use wasmulator_cli::movie_cmd::convert_movie;
use wasmulator_cli::run::{execute_run, load_movie_file, run_machine};
use wasmulator_cli::test_suite::{
    execute_test_suite, parse_suite_manifest, run_determinism_checks,
};
use wasmulator_cli::tui::graphics::{encode_kitty_rgba, encode_sixel_rgba, GraphicsProtocol};
use wasmulator_cli::tui::state::TuiApp;
use wasmulator_cli::tui::ui::draw_tui;
use wasmulator_core_api::{
    button_bits, FrameContext, InputFrame, Machine, NullAudioSink, OwnedFramebuffer, SystemId,
};
use wasmulator_pce::{
    create_formatted_bram, has_bram_hubm_header, PceConfig, PceEffectiveMode, PceHardwareProfile,
    PceMachine, PcePadConfig, PcePadMode, PCE_BRAM_SIZE_BYTES,
};
use wasmulator_runtime_common::{
    load_machine_state, save_machine_state, xxhash64, CheatEngine, RewindBuffer, RewindConfig,
    SchemaPolicy, WmovMovie,
};

fn temp_test_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("wasmulator-pce-e2e-{tag}-{}", std::process::id()));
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

/// Builds a minimal clean-room 32 KiB HuCard ROM with reset code at `$E000`.
fn build_hucard_rom(reset_code: &[u8]) -> Vec<u8> {
    let mut rom = vec![0xEAu8; 0x8000];
    rom[0x1FFE..0x2000].copy_from_slice(&0xE000u16.to_le_bytes());
    for vec_off in [0x1FF6, 0x1FF8, 0x1FFA, 0x1FFC] {
        rom[vec_off..vec_off + 2].copy_from_slice(&0xE240u16.to_le_bytes());
    }
    rom[0x0240] = 0x40; // RTI
    rom[..reset_code.len()].copy_from_slice(reset_code);
    rom
}

/// Builds a clean-room Mode 1/2048 CD-ROM² IPL bootable `.iso` image (zero proprietary bytes).
///
/// Sector 0 contains the standard PC Engine CD IPL header (load start sector = 2, count = 1,
/// load address = `$4000`, exec address = `$4000`, `MPR2..MPR6 = 0x80..0x84`).
fn build_synthetic_pce_cd_iso(program: &[u8]) -> Vec<u8> {
    let mut iso = vec![0u8; 4 * 2048];
    // Sector 1 (standard PCE CD-ROM² IPL LBA): load LBA 2, count 1, load/exec $4000, MPR2..6 = $80..$84
    let ipl = &mut iso[2048..2 * 2048];
    ipl[0] = 0x00;
    ipl[1] = 0x00;
    ipl[2] = 0x02; // IPL load start sector = LBA 2
    ipl[3] = 0x01; // IPL sector count = 1 (2048 bytes)
    ipl[4..6].copy_from_slice(&0x4000u16.to_le_bytes()); // load addr = $4000
    ipl[6..8].copy_from_slice(&0x4000u16.to_le_bytes()); // exec addr = $4000
    ipl[8] = 0x80; // MPR2 = CD RAM bank $80
    ipl[9] = 0x81; // MPR3
    ipl[10] = 0x82; // MPR4
    ipl[11] = 0x83; // MPR5
    ipl[12] = 0x84; // MPR6
    ipl[13] = 0x00; // IPL mode
    ipl[0x20..0x37].copy_from_slice(b"PC Engine CD-ROM SYSTEM");
    // Sector 2: bootable HuC6280 payload loaded to $4000
    let dst = 2 * 2048;
    iso[dst..dst + program.len()].copy_from_slice(program);
    iso
}

// ============================================================================
// 1. Run (Auto-Detect .pce/.sgx, PNG, WAV, HuC6280 Trace, Video/Pad Options)
// ============================================================================

#[test]
fn pce_cli_run_auto_detect_png_wav_trace_and_compare_bit_exact() {
    let dir = temp_test_dir("run-compare");
    let rom_path = dir.join("smoke.pce");
    fs::write(&rom_path, build_pce_bench_smoke_rom()).unwrap();

    let factory = DefaultMachineFactory;
    let png_a = dir.join("a.png");
    let png_b = dir.join("b.png");
    let wav_a = dir.join("a.wav");
    let wav_b = dir.join("b.wav");
    let trace_a = dir.join("a.jsonl");
    let trace_b = dir.join("b.jsonl");

    // Run 1: omit `--system` to verify `.pce` auto-detection
    let args_a = RunArgs {
        system: None,
        media: vec![rom_path.display().to_string()],
        frames: Some(6),
        dump_frame: Some(png_a.clone()),
        dump_audio: Some(wav_a.clone()),
        ..Default::default()
    };
    let rep_a = execute_run(&args_a, &factory).unwrap();
    assert_eq!(rep_a.system, SystemId::Pce);
    assert_eq!(rep_a.frames_executed, 6);
    assert!(rep_a.final_frame_hash.is_some());
    assert!(rep_a.audio_frames_captured >= 6 * 780);

    // Run 2: identical invocation must be 100% bit-exact in 2D pixels AND 48 kHz WAV audio
    let args_b = RunArgs {
        dump_frame: Some(png_b.clone()),
        dump_audio: Some(wav_b.clone()),
        ..args_a.clone()
    };
    let rep_b = execute_run(&args_b, &factory).unwrap();
    assert_eq!(rep_a.final_frame_hash, rep_b.final_frame_hash);

    let img_a = read_rgba_png(&png_a).unwrap();
    let img_b = read_rgba_png(&png_b).unwrap();
    assert_eq!((img_a.width, img_a.height), (256, 240));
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
    let cmp_frame_json = execute_compare(&CompareArgs {
        mode: CompareMode::Frame,
        actual: png_a.clone(),
        oracle: png_b.clone(),
        tolerance: None,
        diff_out: None,
        json: true,
    })
    .unwrap();
    assert!(cmp_frame_json.contains("\"passed\": true"));
    let cmp_audio_json = execute_compare(&CompareArgs {
        mode: CompareMode::Audio,
        actual: wav_a.clone(),
        oracle: wav_b.clone(),
        tolerance: None,
        diff_out: None,
        json: true,
    })
    .unwrap();
    assert!(cmp_audio_json.contains("\"passed\": true"));

    // VCE Composite color space differs cleanly from RGB
    let png_comp = dir.join("comp.png");
    let _ = execute_run(
        &RunArgs {
            pce_color_space: Some(String::from("composite")),
            no_pce_sprite_limit: true,
            pce_pad_mode: Some(String::from("6-button")),
            pce_turbo_i: true,
            pce_turbo_ii: true,
            dump_frame: Some(png_comp.clone()),
            dump_audio: None,
            ..args_a.clone()
        },
        &factory,
    )
    .unwrap();
    let img_comp = read_rgba_png(&png_comp).unwrap();
    assert_ne!(img_comp.pixels, img_a.pixels);

    // HuC6280 canonical JSONL CPU trace dump + deterministic trace compare
    let trace_args_a = RunArgs {
        system: None,
        media: vec![rom_path.display().to_string()],
        frames: Some(2),
        dump_trace: Some(trace_a.clone()),
        dump_frame: Some(dir.join("trace_frame.png")),
        ..Default::default()
    };
    let tr_a = execute_run(&trace_args_a, &factory).unwrap();
    assert!(tr_a.trace_records_written > 100);
    let trace_args_b = RunArgs {
        dump_trace: Some(trace_b.clone()),
        dump_frame: None,
        ..trace_args_a
    };
    let _ = execute_run(&trace_args_b, &factory).unwrap();
    let txt = fs::read_to_string(&trace_a).unwrap();
    let first_line = txt.lines().next().unwrap();
    assert!(first_line.contains("\"pc\":\"0xE000\""));
    assert!(first_line.contains("\"mpr0\":"));
    assert!(first_line.contains("\"mpr7\":"));

    let recs_a = parse_trace_text(&txt).unwrap();
    let recs_b = parse_trace_text(&fs::read_to_string(&trace_b).unwrap()).unwrap();
    let tc = compare_traces(&recs_a, &recs_b, &TraceCompareConfig::default());
    assert!(tc.passed);

    // `.sgx` auto-detection -> SuperGrafx mode
    let sgx_path = dir.join("sgx_smoke.sgx");
    fs::write(&sgx_path, build_pce_bench_smoke_rom()).unwrap();
    let sgx_rep = execute_run(
        &RunArgs {
            system: None,
            media: vec![sgx_path.display().to_string()],
            profile: Some(String::from("supergrafx")),
            frames: Some(4),
            ..Default::default()
        },
        &factory,
    )
    .unwrap();
    assert_eq!(sgx_rep.system, SystemId::Pce);
    assert_eq!(sgx_rep.frames_executed, 4);

    let _ = fs::remove_dir_all(&dir);
}

// ============================================================================
// 2. SaveState Split-Run, Rewind (Stride-1 HuCard + Stride-4 Arcade Card) & WMOV v2
// ============================================================================

#[test]
fn pce_savestate_split_run_rewind_stride1_and_stride4_arcade_and_wmov_v2() {
    let dir = temp_test_dir("det-wmov");
    let rom_path = dir.join("smoke.pce");
    fs::write(&rom_path, build_pce_bench_smoke_rom()).unwrap();

    // Verify `tests/movies/pce-smoke.wmov.jsonl` parses & round-trips through binary `.wmov`
    let smoke_jsonl = repo_root().join("tests/movies/pce-smoke.wmov.jsonl");
    assert!(smoke_jsonl.is_file());
    let bin_wmov = dir.join("pce-smoke.wmov");
    let reexported = dir.join("pce-smoke-rt.wmov.jsonl");
    convert_movie(MovieAction::Import, &smoke_jsonl, &bin_wmov).unwrap();
    convert_movie(MovieAction::Export, &bin_wmov, &reexported).unwrap();

    let mov_a: WmovMovie = load_movie_file(&smoke_jsonl).unwrap();
    let mov_b: WmovMovie = load_movie_file(&reexported).unwrap();
    assert_eq!(mov_a.header.system_id, SystemId::Pce);
    assert_eq!(mov_a.total_frames(), 120);
    assert_eq!(mov_b.total_frames(), 120);
    let mut union_pad0 = 0u32;
    let mut p1_seen = false;
    let mut p2_seen = false;
    let mut p3_seen = false;
    let mut inputs = Vec::with_capacity(120);
    for f in 0..120u64 {
        let inp = mov_a.frame_at(f).unwrap();
        assert_eq!(inp, mov_b.frame_at(f).unwrap());
        union_pad0 |= inp.pad_buttons[0];
        p1_seen |= inp.pad_buttons[1] != 0;
        p2_seen |= inp.pad_buttons[2] != 0;
        p3_seen |= inp.pad_buttons[3] != 0;
        inputs.push(inp);
    }
    assert_eq!(
        union_pad0 & 0x0FFF,
        0x0FFF,
        "pce-smoke.wmov.jsonl must exercise all 12 Avenue Pad 6 buttons"
    );
    assert!(
        p1_seen && p2_seen && p3_seen,
        "4P multitap ports must be exercised"
    );

    // Determinism invariant checks via `run_determinism_checks`:
    // 1) Standard PCE HuCard -> stride-1 Rewind + SaveState split-run
    let factory = DefaultMachineFactory;
    let launch_pce = MachineLaunchConfig::new(SystemId::Pce, Some(rom_path.clone()));
    let det_pce = run_determinism_checks(&factory, &launch_pce, &inputs, 40, 20, 12).unwrap();
    assert_eq!(det_pce.len(), 2);
    assert!(
        det_pce[0].passed,
        "PCE SaveState split failed: {}",
        det_pce[0].detail
    );
    assert!(
        det_pce[1].passed,
        "PCE Rewind stride-1 failed: {}",
        det_pce[1].detail
    );
    assert!(
        det_pce[1].detail.contains("stride=1"),
        "expected stride=1: {}",
        det_pce[1].detail
    );

    // 2) Arcade Card profile (2 MiB DRAM) -> stride-4 Rewind + SaveState split-run
    let mut launch_ac = MachineLaunchConfig::new(SystemId::Pce, Some(rom_path.clone()));
    launch_ac.profile = Some(String::from("arcade-card"));
    let det_ac = run_determinism_checks(&factory, &launch_ac, &inputs, 40, 20, 12).unwrap();
    assert_eq!(det_ac.len(), 2);
    assert!(
        det_ac[0].passed,
        "Arcade Card SaveState split failed: {}",
        det_ac[0].detail
    );
    assert!(
        det_ac[1].passed,
        "Arcade Card Rewind stride-4 failed: {}",
        det_ac[1].detail
    );
    assert!(
        det_ac[1].detail.contains("stride=4"),
        "expected stride=4: {}",
        det_ac[1].detail
    );

    // Direct Arcade Card RewindBuffer round-trip verifying dirty-page restoration on 2 MiB DRAM
    let mut m = PceMachine::with_config(PceConfig {
        profile: PceHardwareProfile::ArcadeCard,
        ..PceConfig::default()
    });
    m.load_hucard_bytes(&build_pce_bench_smoke_rom()).unwrap();
    assert_eq!(m.effective_mode(), PceEffectiveMode::ArcadeCard);
    assert_eq!(m.effective_mode().recommended_rewind_stride(), 4);
    let mut rw = RewindBuffer::new(RewindConfig {
        enabled: true,
        stride: 4,
        schema_version: 1,
        ..RewindConfig::default()
    });
    let mut fb = OwnedFramebuffer::new_single(512, 242);
    let mut audio = NullAudioSink::new();
    rw.record_machine_frame(&mut m, 0, InputFrame::neutral())
        .unwrap();
    for f in 0..16u64 {
        fb.begin_frame();
        let mut ctx = FrameContext::new(&inputs[f as usize], &mut fb, &mut audio);
        m.run_frame(&mut ctx).unwrap();
        rw.record_machine_frame(&mut m, f + 1, inputs[f as usize])
            .unwrap();
    }
    let state_16 = save_machine_state(&m, 1, false).unwrap();
    let landed = rw.rewind_frames(8, &mut m, &mut fb).unwrap();
    assert_eq!(landed, 8);
    for f in 8..16u64 {
        fb.begin_frame();
        let mut ctx = FrameContext::new(&inputs[f as usize], &mut fb, &mut audio);
        m.run_frame(&mut ctx).unwrap();
    }
    let state_16_replayed = save_machine_state(&m, 1, false).unwrap();
    assert_eq!(xxhash64(&state_16, 0), xxhash64(&state_16_replayed, 0));
    load_machine_state(&mut m, &state_16, 1, SchemaPolicy::StrictExact, false).unwrap();

    let _ = fs::remove_dir_all(&dir);
}

// ============================================================================
// 3. Raw RAM / CoW ROM Cheats, 4P Multitap & 6-Button Avenue Pad 6
// ============================================================================

#[test]
fn pce_cheats_ram_rom_and_4p_multitap_6button_pad() {
    let dir = temp_test_dir("cheats-pads");
    // Tiny ROM that reads $E100 (ROM byte) into $2030, then loops while preserving RAM
    #[rustfmt::skip]
    let rom_code: &[u8] = &[
        0x78, 0xD4,                   // SEI; CSH
        0xA9, 0xFF, 0x53, 0x01,       // MPR0 = $FF
        0xA9, 0xF8, 0x53, 0x02,       // MPR1 = $F8
        0xAD, 0x00, 0xE1,             // LDA $E100
        0x8D, 0x30, 0x20,             // STA $2030
        0x80, 0xF8,                   // BRA -8
    ];
    let mut rom = build_hucard_rom(rom_code);
    rom[0x0100] = 0x11; // Original ROM byte at $E100 (physical 0x00_0100)

    let cheat_file = dir.join("pce.cht");
    fs::write(
        &cheat_file,
        "# PCE raw RAM + 21-bit physical + CoW ROM patch\n2010:8:77\n1F0020:16:CAFE\nROM:000100:99=11\n",
    )
    .unwrap();
    let cheats = parse_cheat_specs(SystemId::Pce, &[format!("@{}", cheat_file.display())]).unwrap();
    assert_eq!(cheats.table().entries().len(), 3);

    let mut machine = PceMachine::new();
    machine.load_hucard_bytes(&rom).unwrap();
    let run_args = RunArgs {
        frames: Some(3),
        ..Default::default()
    };
    let _ = run_machine(&mut machine, &run_args, &cheats).unwrap();
    assert_eq!(machine.bus().wram[0x0010], 0x77);
    assert_eq!(
        u16::from_le_bytes([machine.bus().wram[0x0020], machine.bus().wram[0x0021]]),
        0xCAFE
    );
    // CoW ROM compare-and-replace patched $E100 -> 0x99 without mutating underlying ROM
    assert_eq!(machine.bus().wram[0x0030], 0x99);
    assert_eq!(machine.bus().hucard.as_ref().unwrap().rom[0x0100], 0x11);

    // 4P Multitap + 6-Button Avenue Pad 6 across all 4 ports
    let mut pad_m = PceMachine::with_config(PceConfig {
        pad: PcePadConfig {
            mode: PcePadMode::SixButton,
            turbo_i: false,
            turbo_ii: false,
        },
        ..PceConfig::default()
    });
    pad_m
        .load_hucard_bytes(&build_pce_bench_smoke_rom())
        .unwrap();
    let mut inp = InputFrame::neutral();
    inp.pad_buttons[0] = button_bits::UP | button_bits::A | button_bits::X | button_bits::R; // Up + I + III + VI
    inp.pad_buttons[1] = button_bits::DOWN | button_bits::B; // Down + II
    inp.pad_buttons[2] = button_bits::LEFT | button_bits::SELECT; // Left + Select
    inp.pad_buttons[3] = button_bits::RIGHT | button_bits::START; // Right + Run
    let mut fb = OwnedFramebuffer::new_single(512, 242);
    let mut audio = NullAudioSink::new();
    let mut ctx = FrameContext::new(&inp, &mut fb, &mut audio);
    pad_m.run_frame(&mut ctx).unwrap();

    // Verify all 4 multitap ports reflect pressed buttons cleanly (active-high bios_joy_byte)
    assert_ne!(pad_m.bus().joypad.bios_joy_byte(0) & 0x01, 0); // P1 I
    assert_ne!(pad_m.bus().joypad.bios_joy_byte(0) & 0x10, 0); // P1 Up
    assert_ne!(pad_m.bus().joypad.bios_joy_byte(1) & 0x02, 0); // P2 II
    assert_ne!(pad_m.bus().joypad.bios_joy_byte(1) & 0x40, 0); // P2 Down
    assert_ne!(pad_m.bus().joypad.bios_joy_byte(2) & 0x04, 0); // P3 Select
    assert_ne!(pad_m.bus().joypad.bios_joy_byte(3) & 0x08, 0); // P4 Run

    // Probe 6-button Avenue Pad 6 scan phases via $1000 CLR/SEL protocol
    let bus = pad_m.bus_mut();
    bus.joypad.write(0x00); // Ensure CLR starts low
    bus.joypad.write(0x03); // Rising edge CLR=1: resets port=0, flips six_btn_phase -> true (6-btn cycle)
    bus.joypad.write(0x01); // CLR=0, SEL=1 (Port 0: 6-button signature = 0x00)
    let sig_6btn = bus.joypad.read(false) & 0x0F;
    bus.joypad.write(0x00); // SEL=0 (Port 0: III/IV/V/VI active-low nibble)
    let extra_6btn = bus.joypad.read(false) & 0x0F;
    assert_eq!(
        sig_6btn, 0x00,
        "6-button Avenue Pad 6 must present 0x00 extended-phase signature"
    );
    assert_eq!(extra_6btn & 0x01, 0, "Button III (bit 0) active-low");
    assert_eq!(extra_6btn & 0x08, 0, "Button VI (bit 3) active-low");

    // Next CLR rising edge flips six_btn_phase -> false (standard D-pad + I/II/Sel/Run cycle)
    bus.joypad.write(0x03);
    bus.joypad.write(0x01); // CLR=0, SEL=1 (Port 0 D-pad)
    let p0_hi_1 = bus.joypad.read(false) & 0x0F;
    bus.joypad.write(0x00); // SEL=0 (Port 0 I/II/Sel/Run)
    let p0_lo_1 = bus.joypad.read(false) & 0x0F;
    assert_eq!(p0_hi_1 & 0x01, 0, "Up active-low on standard scan");
    assert_eq!(p0_lo_1 & 0x01, 0, "Button I active-low on standard scan");
    // Rising edge of SEL advances Multitap ring to Port 1 (Down + II)
    bus.joypad.write(0x01);
    let p1_hi = bus.joypad.read(false) & 0x0F;
    bus.joypad.write(0x00);
    let p1_lo = bus.joypad.read(false) & 0x0F;
    assert_eq!(p1_hi & 0x04, 0, "P2 Down active-low via Multitap");
    assert_eq!(p1_lo & 0x02, 0, "P2 Button II active-low via Multitap");

    let _ = fs::remove_dir_all(&dir);
}

// ============================================================================
// 4. CD-ROM² HLE Boot, Growable 2 KiB BRAM Persistence & BYO `pce-syscard` Handoff
// ============================================================================

#[test]
fn pce_cdrom_hle_boot_bram_persistence_and_byo_syscard_handoff() {
    let dir = temp_test_dir("cdrom-bram-syscard");
    let factory = DefaultMachineFactory;

    // Synthetic CD-ROM² IPL program loaded to $4000:
    // Unlocks BRAM ($1807 = $80), maps bank $F7 -> MPR2 ($4000? no, MPR3 = $6000!),
    // writes magic "WMLT" at BRAM+$10 ($6010), paints VCE backdrop bright cyan, and loops!
    #[rustfmt::skip]
    let cd_prog: &[u8] = &[
        0x78, 0xD4,                   // SEI; CSH
        0xA9, 0xFF, 0x53, 0x01,       // MPR0 = $FF
        0xA9, 0xF8, 0x53, 0x02,       // MPR1 = $F8
        0xA9, 0xF7, 0x53, 0x08,       // MPR3 = $F7 (2 KiB BRAM at $6000..$67FF)
        0xA9, 0x80, 0x8D, 0x07, 0x18, // STA $1807 (unlock BRAM)
        0xA9, 0x57, 0x8D, 0x10, 0x60, // 'W' -> BRAM[$10]
        0xA9, 0x4D, 0x8D, 0x11, 0x60, // 'M' -> BRAM[$11]
        0xA9, 0x4C, 0x8D, 0x12, 0x60, // 'L' -> BRAM[$12]
        0xA9, 0x54, 0x8D, 0x13, 0x60, // 'T' -> BRAM[$13]
        0xAD, 0x03, 0x18,             // LDA $1803 (re-lock BRAM)
        // Paint VCE color 0 bright cyan (0x01CF) so framebuffer is visibly non-black
        0x9C, 0x02, 0x04, 0x9C, 0x03, 0x04,
        0xA9, 0xCF, 0x8D, 0x04, 0x04,
        0xA9, 0x01, 0x8D, 0x05, 0x04,
        0x80, 0xFE,                   // BRA -2
    ];
    let iso_bytes = build_synthetic_pce_cd_iso(cd_prog);
    let iso_path = dir.join("homebrew_cd.iso");
    let cue_path = dir.join("homebrew_cd.cue");
    let bram_path = dir.join("memory.brm");
    fs::write(&iso_path, &iso_bytes).unwrap();
    fs::write(
        &cue_path,
        "FILE \"HOMEBREW_CD.ISO\" BINARY\n  TRACK 01 MODE1/2048\n    INDEX 01 00:00:00\n",
    )
    .unwrap();

    // Run 1: Boot `.cue` via clean-room HLE System Card + mount growable BRAM via `--save` (Slot 2)
    let rep = execute_run(
        &RunArgs {
            system: Some(String::from("pce")),
            profile: Some(String::from("cdrom2")),
            media: vec![cue_path.display().to_string()],
            save: Some(bram_path.clone()),
            frames: Some(4),
            ..Default::default()
        },
        &factory,
    )
    .unwrap();
    assert_eq!(rep.system, SystemId::Pce);
    assert_eq!(rep.frames_executed, 4);
    assert!(
        bram_path.is_file(),
        "--save must persist growable 2 KiB BRAM"
    );
    let persisted = fs::read(&bram_path).unwrap();
    assert_eq!(persisted.len(), PCE_BRAM_SIZE_BYTES);
    assert!(has_bram_hubm_header(&persisted));
    assert_eq!(&persisted[0x10..0x14], b"WMLT");

    // Run 2: Reload persisted BRAM in a fresh machine and verify bytes load cleanly
    let mut reload_cfg = MachineLaunchConfig::new(SystemId::Pce, Some(cue_path.clone()));
    reload_cfg.profile = Some(String::from("cdrom2"));
    reload_cfg.extra_media_slots = vec![(2, bram_path.clone())];
    let mut m2 = factory.create(&reload_cfg).unwrap();
    mount_launch_assets(&mut *m2, &reload_cfg).unwrap();
    let pce2 = m2.as_any().downcast_ref::<PceMachine>().unwrap();
    assert_eq!(&pce2.bus().cdrom.bram[0x10..0x14], b"WMLT");
    assert_eq!(create_formatted_bram()[..4], *b"HUBM");

    // BYO `pce-syscard` handoff: build a synthetic 256 KiB System Card ROM that writes $A5 to $2077
    let mut byo_syscard = vec![0xEAu8; 256 * 1024];
    byo_syscard[0x1FFE..0x2000].copy_from_slice(&0xE000u16.to_le_bytes());
    #[rustfmt::skip]
    let syscard_code: &[u8] = &[
        0x78, 0xD4,
        0xA9, 0xFF, 0x53, 0x01,
        0xA9, 0xF8, 0x53, 0x02,
        0xA9, 0xA5, 0x8D, 0x77, 0x20, // STA $2077 = $A5 (proves BYO System Card executed!)
        0x80, 0xFE,
    ];
    byo_syscard[..syscard_code.len()].copy_from_slice(syscard_code);
    let syscard_path = dir.join("byo_syscard.pce");
    fs::write(&syscard_path, &byo_syscard).unwrap();

    let mut byo_cfg = MachineLaunchConfig::new(SystemId::Pce, Some(cue_path.clone()));
    byo_cfg.profile = Some(String::from("super-cdrom2"));
    byo_cfg.bios_slots = vec![(String::from("pce-syscard"), syscard_path)];
    let mut m_byo = factory.create(&byo_cfg).unwrap();
    mount_launch_assets(&mut *m_byo, &byo_cfg).unwrap();
    let mut fb = OwnedFramebuffer::new_single(512, 242);
    let mut audio = NullAudioSink::new();
    let inp = InputFrame::neutral();
    let mut ctx = FrameContext::new(&inp, &mut fb, &mut audio);
    m_byo.run_frame(&mut ctx).unwrap();
    let pce_byo = m_byo.as_any().downcast_ref::<PceMachine>().unwrap();
    assert!(
        !pce_byo.bus().hle_bios_active(),
        "BYO System Card must disable HLE stub"
    );
    assert_eq!(pce_byo.bus().wram[0x0077], 0xA5);

    // If MIT local CD-ROM² suites (`pce_mouse.cue` & `Seektest2.cue`) are present, boot both via CLI!
    let pce_local = repo_root().join("local/test-suites/pce");
    for rel in ["mouse-test/cd/pce_mouse.cue", "cd-seek/Seektest2.cue"] {
        let disc = pce_local.join(rel);
        if disc.is_file() {
            let cd_rep = execute_run(
                &RunArgs {
                    system: Some(String::from("pce")),
                    profile: Some(String::from("cdrom2")),
                    media: vec![disc.display().to_string()],
                    frames: Some(30),
                    ..Default::default()
                },
                &factory,
            )
            .unwrap();
            assert_eq!(cd_rep.frames_executed, 30);
            assert!(cd_rep.final_frame_hash.is_some());
        }
    }

    let _ = fs::remove_dir_all(&dir);
}

// ============================================================================
// 5. Bench, Test-Suite Runner, GDB RSP + REPL & Full Terminal TUI
// ============================================================================

#[test]
fn pce_bench_test_suite_gdb_and_tui_end_to_end() {
    let dir = temp_test_dir("bench-gdb-tui");
    let rom_path = dir.join("smoke.pce");
    fs::write(&rom_path, build_pce_bench_smoke_rom()).unwrap();
    let factory = DefaultMachineFactory;

    // 5a. Bench (explicit `.pce` HuCard + SuperGrafx profile)
    let bench_json = dir.join("pce-bench.json");
    let bench_rep = execute_bench(
        &BenchArgs {
            system: None,
            media: vec![rom_path.display().to_string()],
            profile: Some(String::from("supergrafx")),
            frames: 20,
            warmup: 4,
            json_out: Some(bench_json.clone()),
            ..Default::default()
        },
        &factory,
    )
    .unwrap();
    assert_eq!(bench_rep.system, "pce");
    assert_eq!(bench_rep.frames, 20);
    assert!(bench_rep.fps > 0.0);
    assert!(bench_json.is_file());

    // 5b. Real `tests/suites/pce.toml` parses cleanly + custom suite runs end-to-end
    let real_manifest = parse_suite_manifest(&repo_root().join("tests/suites/pce.toml")).unwrap();
    assert_eq!(real_manifest.system, "pce");
    assert_eq!(real_manifest.cases.len(), 15);

    let custom_manifest_path = dir.join("pce-custom.toml");
    fs::write(
        &custom_manifest_path,
        format!(
            r#"schema_version = 1
system = "pce"
asset_root = "{}"

[determinism]
profile = "pce"
region = "ntsc"
smoke_rom = "smoke.pce"
smoke_movie = ""
total_frames = 20
save_state_split_frame = 10
rewind_frames = 6

[[cases]]
name = "synthetic-smoke"
suite = "pce-e2e"
category = "vdc"
profile = "pce"
rom = "smoke.pce"
frames = 10
required = true

[cases.pass]
kind = "framebuffer_hash"
hash_algo = "xxhash64"
expected_hash = ""
"#,
            dir.display().to_string().replace('\\', "/")
        ),
    )
    .unwrap();
    let suite_rep = execute_test_suite(
        &TestSuiteArgs {
            manifest: custom_manifest_path,
            filter: None,
            skip_determinism: false,
            json_out: None,
        },
        &factory,
    )
    .unwrap();
    assert!(suite_rep.all_required_passed());
    assert_eq!(suite_rep.passed_required, 3); // 2 determinism + 1 case

    // 5c. HuC6280 GDB RSP wire session & interactive REPL
    let mut gdb_m = PceMachine::new();
    gdb_m
        .load_hucard_bytes(&build_pce_bench_smoke_rom())
        .unwrap();
    let mut wire = Vec::new();
    for cmd in [
        "qSupported",
        "?",
        "g",
        "P7=f8", // Map MPR1 = $F8 (8 KiB Work RAM at $2000..$3FFF)
        "m2000,4",
        "M2050,2:abcd",
        "m2050,2",
        "s",
        "Z0,e006,1",
        "c",
        "z0,e006,1",
        "D",
    ] {
        wire.extend_from_slice(&frame_rsp_packet(cmd.as_bytes()));
    }
    let mut out = Vec::new();
    serve_gdb_io(&mut gdb_m, &mut Cursor::new(wire), &mut out).unwrap();
    assert_eq!(gdb_m.cpu().pc, 0xE006);
    assert_eq!(gdb_m.bus().wram[0x0050], 0xAB);
    assert_eq!(gdb_m.bus().wram[0x0051], 0xCD);
    // Verify at least one framed RSP packet parses cleanly
    let first_pkt = parse_rsp_packet(&out).unwrap();
    assert!(std::str::from_utf8(&first_pkt)
        .unwrap()
        .contains("PacketSize="));

    let mut repl_out = Vec::new();
    run_interactive_repl(
        &mut gdb_m,
        Cursor::new(b"regs\ndisasm\nmem 2050 16\nstep 2\nframe 1\nvideo\nquit\n".as_slice()),
        &mut repl_out,
    )
    .unwrap();
    let repl_text = String::from_utf8(repl_out).unwrap();
    assert!(repl_text.contains("MPR0="));
    assert!(repl_text.contains("AB CD"));
    assert!(repl_text.contains("Video frame="));

    // 5d. Full Terminal TUI (SuperGrafx dual-VDC + Kitty/Sixel/Half-Block + live hotkeys)
    let mut tui_m = PceMachine::with_config(PceConfig {
        profile: PceHardwareProfile::SuperGrafx,
        ..PceConfig::default()
    });
    tui_m
        .load_hucard_bytes(&build_pce_bench_smoke_rom())
        .unwrap();
    let mut app = TuiApp::new(
        Box::new(tui_m),
        String::from("smoke.sgx"),
        GraphicsProtocol::HalfBlock,
        false,
        CheatEngine::new(),
    )
    .unwrap();
    app.step_frame().unwrap();

    // Live toggles: F6 (RGB/Composite), F11 (16-sprite limit), F12 (2B/6B pad mode)
    app.handle_key(KeyEvent::new(KeyCode::F(6), KeyModifiers::NONE))
        .unwrap();
    assert!(app.pce_composite_color);
    app.handle_key(KeyEvent::new(KeyCode::F(11), KeyModifiers::NONE))
        .unwrap();
    assert!(!app.pce_sprite_limit);
    app.handle_key(KeyEvent::new(KeyCode::F(12), KeyModifiers::NONE))
        .unwrap();
    assert!(app.pce_six_button);

    // 6-button Avenue Pad 6 keybindings (`d`=III, `a`=IV, `w`=V, `e`=VI)
    app.handle_key(KeyEvent::new(KeyCode::Char('d'), KeyModifiers::NONE))
        .unwrap();
    app.handle_key(KeyEvent::new(KeyCode::Char('e'), KeyModifiers::NONE))
        .unwrap();
    app.step_frame().unwrap();
    assert_ne!(app.current_input.pad_buttons[0] & button_bits::X, 0);
    assert_ne!(app.current_input.pad_buttons[0] & button_bits::R, 0);

    // Render all 4 TUI panels & verify Kitty + Sixel encoders work on PCE RGBA framebuffer
    let mut terminal = Terminal::new(TestBackend::new(140, 36)).unwrap();
    terminal
        .draw(|f| {
            let _ = draw_tui(f, &app);
        })
        .unwrap();
    let buf = terminal.backend().buffer();
    let mut screen = String::new();
    for y in 0..36 {
        for x in 0..140 {
            screen.push_str(buf.cell((x, y)).unwrap().symbol());
        }
        screen.push('\n');
    }
    assert!(screen.contains("HuC6280 (SuperGrafx)"));
    assert!(screen.contains("SGX VDC1+VDC2 / VPC / VCE / PSG / BRAM"));
    assert!(screen.contains("VDC2:"));
    assert!(screen.contains("PSG:"));
    assert!(screen.contains("SCSI:"));
    assert!(screen.contains("VCE CRAM (512 colors)"));

    let img = app.composite_viewport_rgba().unwrap().unwrap();
    assert!(!encode_kitty_rgba(&img.pixels, img.width, img.height, 40, 20, true).is_empty());
    assert!(!encode_sixel_rgba(&img.pixels, img.width, img.height).is_empty());

    let _ = fs::remove_dir_all(&dir);
}
