// SPDX-License-Identifier: MIT
//! End-to-end integration tests wiring `wasmulator-cli` against the real `wasmulator-dc` core:
//! - `.gdi` multi-track GD-ROM disc & SH-4 `.elf` auto-detection without `--system`, plus no-media
//!   built-in clean-room SH-4/PVR2/AICA/Maple/VMU smoke boot
//! - Headless `run` (dual-display `640×512` PNG = `640×480` PVR2 + `48×32` VMU LCD `display_id=1`,
//!   48 kHz stereo WAV audio, `WGP1` `ShaderPipelineId::DcPvr2` GPU stream dump, SH-4 JSONL CPU
//!   trace, VGA/NTSC/PAL cables, `--dc-scale`, `--no-dc-oit`, `--no-dc-modifier-volumes`,
//!   `--dc-widescreen`, repeatable 4P `--dc-maple`, `--native-jit` parity, and Slot 1 VMU `.vmu`
//!   128 KiB save persistence)
//! - `bench` (synthetic smoke & Cranelift native-jit parity + JSON output)
//! - `test-suite` (`tests/suites/dc.toml`: all 4 required clean-room cases + `[determinism]`
//!   SaveState split-run & Dirty-Page Rewind round-trip via `tests/movies/dc-smoke.wmov.jsonl` =
//!   6/6 required PASS offline)
//! - `movie` (`WMOV` v2 & legacy v1 conversion/round-trip + 4P analog stick & analog L/R triggers)
//! - `compare` (`trace`, `frame` exact + 3D perceptual PSNR + heatmap PNG, `audio`, `gpu`)
//! - `cheats` (Dreamcast CodeBreaker `00`/`01`/`02`/`0E` conditional + Little-Endian Raw RAM + `@file`)
//! - `debug --gdb` Dual-CPU SH-4 (`<architecture>sh4</architecture>`, 65 × 32-bit LE regs, P1/P2
//!   Main RAM, breakpoints, continue) + ARM7DI AICA (`<architecture>arm</architecture>`, 17 × 32-bit
//!   regs, AICA Wave RAM) RSP wire session + interactive REPL
//! - `tui` `640×480` 4-panel rendering (Kitty/Sixel/Half-Block), live `48×32` VMU LCD preview
//!   (`display_id = 1`), SH-4 GPR/FPU-SIMD/MMU-TLB/ARM7DI register bank cycling, OIT/MV/Scale/VMU/
//!   Maple live hotkeys, analog stick + analog L/R triggers, SaveState & Rewind.

#![cfg(feature = "sys-dc")]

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
    compare_audio, compare_frames, compare_gpu_commands, compare_traces, execute_compare,
    parse_trace_text, AudioCompareConfig, FrameCompareConfig, TraceCompareConfig,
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
use wasmulator_core_api::{
    button_bits, GpuCommandIter, GpuCommandOpcode, InputFrame, ShaderPipelineId, SystemId,
    INPUT_FRAME_V1_BYTES,
};
use wasmulator_dc::{
    build_sh4_elf, build_synthetic_gdrom_track_2352, build_synthetic_smoke_bin, DcMachine,
    DcMapleSlotKind, DC_BOOT_ENTRY_PC, DC_DISPLAY_HEIGHT, DC_DISPLAY_WIDTH, DC_VMU_LCD_HEIGHT,
    DC_VMU_LCD_WIDTH, GDROM_HD_SESSION_LBA,
};
use wasmulator_runtime::{
    CheatEngine, WmovMovie, WMOV_FORMAT_VERSION_V1, WMOV_HEADER_LEN, WMOV_MAGIC,
};

fn temp_test_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("wasmulator-dc-e2e-{tag}-{}", std::process::id()));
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
fn dc_autodetects_gdi_elf_and_smoke_dumps_dual_display_audio_trace_gpu_vmu_and_4p_maple() {
    let dir = temp_test_dir("run-media");
    let factory = DefaultMachineFactory;
    let smoke_bin = build_synthetic_smoke_bin();

    // 1. Build a valid 3-track synthetic `.gdi` disc image (`track01.bin`, `track02.raw`, `track03.bin`).
    let track01 = vec![0u8; 16 * 2352];
    let track02 = vec![0u8; 4 * 2352];
    let track03 = build_synthetic_gdrom_track_2352(
        &smoke_bin,
        GDROM_HD_SESSION_LBA,
        "CLEAN-ROOM DC SMOKE",
        "JUE     ",
    );
    let gdi_path = dir.join("smoke.gdi");
    fs::write(dir.join("track01.bin"), &track01).unwrap();
    fs::write(dir.join("track02.raw"), &track02).unwrap();
    fs::write(dir.join("track03.bin"), &track03).unwrap();
    fs::write(
        &gdi_path,
        format!(
            "3\n\
             1 0 4 2352 track01.bin 0\n\
             2 450 0 2352 track02.raw 0\n\
             3 {GDROM_HD_SESSION_LBA} 4 2352 track03.bin 0\n"
        ),
    )
    .unwrap();

    // 2. Build a valid SH-4 ELF (`EM_SH`) wrapping the clean-room smoke binary.
    let elf_bytes = build_sh4_elf(DC_BOOT_ENTRY_PC, &smoke_bin);
    let elf_path = dir.join("smoke.elf");
    fs::write(&elf_path, &elf_bytes).unwrap();

    let png_path = dir.join("dc-frame.png");
    let wav_path = dir.join("dc-audio.wav");
    let trace_path = dir.join("dc-trace.jsonl");
    let gpu_path = dir.join("dc-gpu.wgp1");
    let vmu_path = dir.join("p1.vmu");

    // Run `.gdi` without `--system`, dumping dual-display PNG, 48 kHz WAV, SH-4 trace, WGP1 stream, and VMU save.
    let rep_gdi = execute_run(
        &RunArgs {
            system: None,
            media: vec![gdi_path.to_string_lossy().into_owned()],
            save: Some(vmu_path.clone()),
            frames: Some(12),
            dump_frame: Some(png_path.clone()),
            dump_audio: Some(wav_path.clone()),
            dump_trace: Some(trace_path.clone()),
            dump_gpu: Some(gpu_path.clone()),
            dc_scale: Some(2),
            dc_cable: Some(String::from("vga")),
            dc_maple: vec![
                String::from("1=vmu+rumble"),
                String::from("2=vmu"),
                String::from("3=rumble"),
                String::from("4=none"),
            ],
            ..Default::default()
        },
        &factory,
    )
    .unwrap();
    assert_eq!(rep_gdi.system, SystemId::Dc);
    assert_eq!(rep_gdi.frames_executed, 12);
    assert!(rep_gdi.total_cycles > 0);
    assert!(rep_gdi.trace_records_written > 0);
    assert!(rep_gdi.gpu_command_bytes > 0);
    let hash_gdi = rep_gdi.final_frame_hash.expect("DC frame hash");
    assert_ne!(hash_gdi, 0);

    // Dual-display stacked PNG = Display 0 (`640×480`) + Display 1 VMU LCD (`48×32`) -> `640×512`.
    let img = read_rgba_png(&png_path).unwrap();
    assert_eq!(
        (img.width, img.height),
        (
            u32::from(DC_DISPLAY_WIDTH),
            u32::from(DC_DISPLAY_HEIGHT) + u32::from(DC_VMU_LCD_HEIGHT)
        )
    );
    let wav = read_wav(&wav_path).unwrap();
    assert_eq!(wav.sample_rate_hz, 48_000);
    assert_eq!(wav.channels, 2);
    assert!(!wav.samples.is_empty());

    let trace_text = fs::read_to_string(&trace_path).unwrap();
    let parsed_trace = parse_trace_text(&trace_text).unwrap();
    assert!(!parsed_trace.is_empty());
    assert!(parsed_trace[0].pc >= 0x8C00_0000);

    let gpu_bytes = fs::read(&gpu_path).unwrap();
    let cmds: Vec<_> = GpuCommandIter::new(&gpu_bytes).collect();
    let dc_pipe_le = (ShaderPipelineId::DcPvr2 as u16).to_le_bytes();
    assert!(
        cmds.iter().any(|c| {
            c.opcode == GpuCommandOpcode::BindPipeline
                && c.payload.len() >= 2
                && c.payload[0..2] == dc_pipe_le
        }),
        "DC WGP1 stream must bind ShaderPipelineId::DcPvr2 (5)"
    );

    // 3. Auto-detect SH-4 `.elf` without `--system` and verify hash parity against built-in smoke.
    let rep_elf = execute_run(
        &RunArgs {
            system: None,
            media: vec![elf_path.to_string_lossy().into_owned()],
            frames: Some(12),
            dc_cable: Some(String::from("vga")),
            ..Default::default()
        },
        &factory,
    )
    .unwrap();
    let rep_smoke = execute_run(
        &RunArgs {
            system: Some(String::from("dc")),
            frames: Some(12),
            dc_cable: Some(String::from("vga")),
            ..Default::default()
        },
        &factory,
    )
    .unwrap();
    assert_eq!(rep_elf.system, SystemId::Dc);
    assert_eq!(rep_elf.final_frame_hash, rep_smoke.final_frame_hash);

    // 4. Exercise PAL / NTSC cables, OIT/MV/VMU-LCD disables, 16:9 widescreen, and shorthand `--dc-maple`.
    let rep_pal = execute_run(
        &RunArgs {
            system: Some(String::from("dc")),
            frames: Some(10),
            dc_cable: Some(String::from("pal")),
            no_dc_oit: true,
            no_dc_modifier_volumes: true,
            no_dc_vmu_lcd: true,
            dc_widescreen: true,
            dc_maple: vec![String::from("vmu"), String::from("2=rumble")],
            ..Default::default()
        },
        &factory,
    )
    .unwrap();
    assert_eq!(rep_pal.system, SystemId::Dc);
    assert!(rep_pal.final_frame_hash.is_some());

    let rep_ntsc = execute_run(
        &RunArgs {
            system: Some(String::from("dc")),
            frames: Some(10),
            dc_cable: Some(String::from("ntsc")),
            dc_oit: Some(true),
            dc_modifier_volumes: Some(true),
            ..Default::default()
        },
        &factory,
    )
    .unwrap();
    assert_eq!(rep_ntsc.system, SystemId::Dc);
    assert!(rep_ntsc.final_frame_hash.is_some());

    // 5. Cranelift `--native-jit` produces bit-exact identical framebuffer hash to Stage 1 IR.
    #[cfg(feature = "native-jit")]
    {
        let rep_jit = execute_run(
            &RunArgs {
                system: Some(String::from("dc")),
                frames: Some(12),
                dc_cable: Some(String::from("vga")),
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
fn dc_test_suite_manifest_passes_all_6_required_and_determinism_offline() {
    let dir = temp_test_dir("test-suite");
    let manifest_path = repo_root().join("tests/suites/dc.toml");
    let json_out = dir.join("dc-suite-report.json");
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

    assert_eq!(report.system, "dc");
    assert!(
        report.all_required_passed(),
        "expected all 6 required DC suite cases + determinism to pass: {:#?}",
        report.outcomes
    );
    // 2 determinism checks + 4 required clean-room cases = 6 required passes.
    assert_eq!(report.passed_required, 6);
    assert_eq!(report.failed_required, 0);

    for expected in [
        "determinism-savestate-split-run",
        "determinism-rewind-round-trip",
        "dc-boot-hle-vga-60hz-120f",
        "dc-timing-pal-50hz-120f",
        "dc-pvr2-oit-modifier-determinism-180f",
        "dc-aica-vmu-display1-maple-120f",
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
fn dc_bench_runs_synthetic_smoke_and_native_jit_with_json_output() {
    let dir = temp_test_dir("bench");
    let factory = DefaultMachineFactory;
    let json_path = dir.join("dc-bench.json");

    let rep = execute_bench(
        &BenchArgs {
            system: Some(String::from("dc")),
            frames: 20,
            warmup: 4,
            json_out: Some(json_path.clone()),
            ..Default::default()
        },
        &factory,
    )
    .unwrap();
    assert_eq!(rep.system, "dc");
    assert_eq!(rep.media, "dc-synthetic-smoke.bin");
    assert_eq!(rep.frames, 20);
    assert!(rep.fps > 0.0);
    assert!(rep.realtime_multiplier > 0.0);
    assert_ne!(rep.final_frame_hash, "0000000000000000");
    assert!(json_path.is_file());

    #[cfg(feature = "native-jit")]
    {
        let rep_ir = execute_bench(
            &BenchArgs {
                system: Some(String::from("dc")),
                frames: 20,
                warmup: 4,
                dc_wasm_jit: true,
                ..Default::default()
            },
            &factory,
        )
        .unwrap();
        assert_eq!(rep_ir.system, "dc");
        assert_eq!(rep_ir.final_frame_hash, rep.final_frame_hash);
    }

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn dc_movie_conversion_v1_v2_and_replay_determinism() {
    let dir = temp_test_dir("movie");
    let factory = DefaultMachineFactory;

    // 1. Convert repo `tests/movies/dc-smoke.wmov.jsonl` -> binary `.wmov` -> `.wmov.jsonl`.
    let smoke_jsonl = repo_root().join("tests/movies/dc-smoke.wmov.jsonl");
    let bin_path = dir.join("dc-smoke.wmov");
    let roundtrip_jsonl = dir.join("dc-smoke-rt.wmov.jsonl");

    convert_movie(MovieAction::Import, &smoke_jsonl, &bin_path).unwrap();
    convert_movie(MovieAction::Export, &bin_path, &roundtrip_jsonl).unwrap();

    let mov_orig = load_movie_file(&smoke_jsonl).unwrap();
    let mov_bin = load_movie_file(&bin_path).unwrap();
    let mov_rt = load_movie_file(&roundtrip_jsonl).unwrap();
    assert_eq!(mov_orig.header.system_id, SystemId::Dc);
    assert_eq!(mov_bin.header.system_id, SystemId::Dc);
    assert_eq!(mov_orig.total_frames(), 120);
    assert_eq!(mov_bin.total_frames(), 120);
    assert_eq!(mov_rt.total_frames(), 120);
    for f in 0..120 {
        assert_eq!(mov_orig.frame_at(f), mov_bin.frame_at(f));
        assert_eq!(mov_orig.frame_at(f), mov_rt.frame_at(f));
    }

    // 2. Legacy WMOV v1 (64B delta-RLE InputFrame) with SystemId::Dc (16) upgrades cleanly.
    let mut v1_bytes = vec![0u8; WMOV_HEADER_LEN];
    v1_bytes[0..4].copy_from_slice(&WMOV_MAGIC);
    v1_bytes[4..6].copy_from_slice(&WMOV_FORMAT_VERSION_V1.to_le_bytes());
    v1_bytes[8..10].copy_from_slice(&(SystemId::Dc as u16).to_le_bytes());
    v1_bytes[108..116].copy_from_slice(&2u64.to_le_bytes());
    let mut f0 = InputFrame::neutral();
    f0.pad_buttons[0] = button_bits::A | button_bits::X | button_bits::Y | button_bits::START;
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
    assert_eq!(v1_mov.header.system_id, SystemId::Dc);
    assert_eq!(v1_mov.total_frames(), 2);
    assert_eq!(
        v1_mov.frame_at(0).unwrap().pad_buttons[0],
        f0.pad_buttons[0]
    );

    // 3. Replay `.wmov` twice and verify bit-exact framebuffer hash.
    let run1 = execute_run(
        &RunArgs {
            system: Some(String::from("dc")),
            movie: Some(bin_path.clone()),
            frames: Some(30),
            ..Default::default()
        },
        &factory,
    )
    .unwrap();
    let run2 = execute_run(
        &RunArgs {
            system: Some(String::from("dc")),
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
fn dc_compare_trace_frame_audio_and_gpu_modes() {
    let dir = temp_test_dir("compare");
    let factory = DefaultMachineFactory;

    let png_a = dir.join("a.png");
    let png_b = dir.join("b.png");
    let wav_a = dir.join("a.wav");
    let wav_b = dir.join("b.wav");
    let trace_a = dir.join("a.jsonl");
    let trace_b = dir.join("b.jsonl");
    let gpu_a = dir.join("a.wgp1");
    let gpu_b = dir.join("b.wgp1");
    let heatmap_path = dir.join("diff.png");

    for (png, wav, tr, gpu) in [
        (&png_a, &wav_a, &trace_a, &gpu_a),
        (&png_b, &wav_b, &trace_b, &gpu_b),
    ] {
        execute_run(
            &RunArgs {
                system: Some(String::from("dc")),
                frames: Some(8),
                dump_frame: Some(png.clone()),
                dump_audio: Some(wav.clone()),
                dump_trace: Some(tr.clone()),
                dump_gpu: Some(gpu.clone()),
                ..Default::default()
            },
            &factory,
        )
        .unwrap();
    }

    // Trace exact comparison
    let ta = parse_trace_text(&fs::read_to_string(&trace_a).unwrap()).unwrap();
    let tb = parse_trace_text(&fs::read_to_string(&trace_b).unwrap()).unwrap();
    let trep = compare_traces(&ta, &tb, &TraceCompareConfig::default());
    assert!(trep.passed, "DC trace compare failed: {}", trep.summary);

    // Frame exact & 3D perceptual PSNR + heatmap PNG comparison
    let fa = read_rgba_png(&png_a).unwrap();
    let fb = read_rgba_png(&png_b).unwrap();
    let frep = compare_frames(&fa, &fb, &FrameCompareConfig::default()).unwrap();
    assert!(
        frep.passed && frep.exact_match,
        "DC frame compare failed: {}",
        frep.summary
    );

    let mut tweaked = fb.clone();
    tweaked.pixels[0] = tweaked.pixels[0].saturating_add(2);
    let psnr_cfg = FrameCompareConfig {
        perceptual: true,
        min_psnr_db: 35.0,
        max_channel_delta: 4,
        max_diff_pct: 1.0,
        diff_heatmap_out: Some(heatmap_path.clone()),
        ..FrameCompareConfig::default()
    };
    let psnr_rep = compare_frames(&fa, &tweaked, &psnr_cfg).unwrap();
    assert!(
        psnr_rep.passed,
        "DC 3D PSNR compare failed: {}",
        psnr_rep.summary
    );
    assert!(heatmap_path.is_file());

    // Audio spectral/RMS comparison
    let aa = read_wav(&wav_a).unwrap();
    let ab = read_wav(&wav_b).unwrap();
    let arep = compare_audio(&aa, &ab, &AudioCompareConfig::default()).unwrap();
    assert!(arep.passed, "DC audio compare failed: {}", arep.summary);

    // GPU WGP1 `ShaderPipelineId::DcPvr2` stream comparison (direct API + CLI `execute_compare`)
    let ga = fs::read(&gpu_a).unwrap();
    let gb = fs::read(&gpu_b).unwrap();
    let grep = compare_gpu_commands(&ga, &gb).unwrap();
    assert!(
        grep.passed && grep.exact_match,
        "DC GPU compare failed: {}",
        grep.summary
    );
    assert!(grep.actual_commands > 0);

    let cli_cmp = execute_compare(&CompareArgs {
        mode: CompareMode::Gpu,
        actual: gpu_a,
        oracle: gpu_b,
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
fn dc_codebreaker_and_raw_le_cheats_mutate_main_ram_cleanly() {
    let dir = temp_test_dir("cheats");
    let cheat_file = dir.join("dc.cht");
    fs::write(
        &cheat_file,
        "# Clean-room Dreamcast CodeBreaker + Little-Endian Raw RAM cheats\n\
         00020100 0000005A\n\
         01020102 00001234\n\
         \n\
         0D020100 0000005A\n\
         00020104 000000EE\n\
         \n\
         020108:4:CAFEBABE\n",
    )
    .unwrap();

    let factory = DefaultMachineFactory;
    let cfg = MachineLaunchConfig::new(SystemId::Dc, None);
    let mut machine = factory.create(&cfg).unwrap();
    mount_launch_assets(&mut *machine, &cfg).unwrap();

    let cheats = parse_cheat_specs(
        SystemId::Dc,
        &[format!("@{}", cheat_file.to_string_lossy())],
    )
    .unwrap();
    // Block 1 (00 + 01 simple writes -> 2 entries), Block 2 (0D + 00 conditional -> 1 entry),
    // Block 3 (Raw 32-bit LE -> 1 entry) = 4 entries total.
    assert_eq!(cheats.table().entries().len(), 4);

    let _ = run_machine(
        &mut *machine,
        &RunArgs {
            system: Some(String::from("dc")),
            frames: Some(2),
            ..Default::default()
        },
        &cheats,
    )
    .unwrap();

    let insp = machine.inspector().expect("DC DebugInspector");
    let mut buf = [0u8; 12];
    assert_eq!(insp.read_memory(0, 0x0002_0100, &mut buf), 12);
    assert_eq!(buf[0], 0x5A);
    assert_eq!(&buf[2..4], &[0x34, 0x12]); // Little-Endian 16-bit CodeBreaker 01
    assert_eq!(buf[4], 0xEE); // Conditional 0E fired because [0x020100] == 0x5A
    assert_eq!(&buf[8..12], &[0xBE, 0xBA, 0xFE, 0xCA]); // Little-Endian 32-bit Raw RAM

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn dc_gdb_dual_cpu_sh4_and_arm7di_rsp_wire_session_and_interactive_repl() {
    let mut machine = DcMachine::new();
    let start_pc = machine.cpu().pc();
    let bp_pc = start_pc.wrapping_add(4);

    // 1. Full framed RSP wire exchange over in-memory stream (`serve_gdb_io`).
    let mut wire = Vec::new();
    let bp_set = format!("Z0,{bp_pc:08x},2");
    let bp_clr = format!("z0,{bp_pc:08x},2");
    for cmd in [
        "qSupported:multiprocess+",
        "qfThreadInfo",
        "qXfer:features:read:target.xml:0,4000",
        "g",
        "p10",
        "P4=78563412",
        "p4",
        "M8c020000,4:efbeadde",
        "mac020000,4",
        bp_set.as_str(),
        "c",
        "p10",
        bp_clr.as_str(),
        "Hg2",
        "qXfer:features:read:target.xml:0,4000",
        "g",
        "M00000100,4:44332211",
        "m00000100,4",
        "D",
    ] {
        wire.extend_from_slice(&frame_rsp_packet(cmd.as_bytes()));
    }

    let mut reader = Cursor::new(wire);
    let mut out = Vec::new();
    serve_gdb_io(&mut machine, &mut reader, &mut out).unwrap();

    // Parse all `$...#xx` replies emitted by `serve_gdb_io`.
    let mut replies = Vec::new();
    let mut pos = 0usize;
    while pos < out.len() {
        if out[pos] == b'$' {
            let hash = out[pos..].iter().position(|&b| b == b'#').unwrap() + pos;
            let payload = parse_rsp_packet(&out[pos..hash + 3]).unwrap();
            replies.push(String::from_utf8_lossy(&payload).into_owned());
            pos = hash + 3;
        } else {
            pos += 1;
        }
    }
    let pc_le = |v: u32| {
        let b = v.to_le_bytes();
        format!("{:02x}{:02x}{:02x}{:02x}", b[0], b[1], b[2], b[3])
    };
    assert!(replies[0].contains("qXfer:features:read+"));
    assert_eq!(replies[1], "m1,2");
    assert!(replies[2].contains("<architecture>sh4</architecture>"));
    assert!(replies[2].contains("org.gnu.gdb.sh.core"));
    assert!(replies[2].contains("org.gnu.gdb.sh.fpu"));
    assert_eq!(replies[3].len(), 65 * 8); // 65 × 32-bit little-endian SH-4
    assert_eq!(replies[4], pc_le(start_pc));
    assert_eq!(replies[5], "OK");
    assert_eq!(replies[6], "78563412");
    assert_eq!(replies[7], "OK");
    assert_eq!(replies[8], "efbeadde");
    assert_eq!(replies[9], "OK");
    assert_eq!(replies[10], "S05");
    assert_eq!(replies[11], pc_le(bp_pc));
    assert_eq!(replies[12], "OK");
    assert_eq!(replies[13], "OK");
    assert!(replies[14].contains("<architecture>arm</architecture>"));
    assert_eq!(replies[15].len(), 17 * 8); // ARM7DI AICA 17 × 32-bit LE
    assert_eq!(replies[16], "OK");
    assert_eq!(replies[17], "44332211");
    assert_eq!(replies[18], "OK");

    // 2. Interactive REPL exercises dual-CPU switch (`sh4` / `arm7`), regs, disasm, step, video.
    let repl_in = b"cpu\nregs\ndisasm\nstep 2\ncpu arm7\nregs\nvideo\nquit\n";
    let mut repl_out = Vec::new();
    run_interactive_repl(&mut machine, Cursor::new(&repl_in[..]), &mut repl_out).unwrap();
    let repl_text = String::from_utf8_lossy(&repl_out);
    assert!(repl_text.contains("SH-4"));
    assert!(repl_text.contains("ARM7DI"));
    assert!(repl_text.contains("Video frame="));
    assert!(repl_text.contains("layers=4"));
}

#[test]
fn dc_tui_renders_all_4_panels_live_vmu_lcd_hotkeys_savestate_and_rewind() {
    let dc = DcMachine::new();
    let mut app = TuiApp::new(
        Box::new(dc),
        String::from("dc-synthetic-smoke.bin"),
        GraphicsProtocol::HalfBlock,
        false,
        CheatEngine::new(),
    )
    .unwrap();

    // Step frames and verify 4-panel rendering + live 48×32 VMU LCD preview + Kitty/Sixel encoders.
    for _ in 0..4 {
        app.step_frame().unwrap();
    }
    let screen = render_tui_screen(&app);
    assert!(screen.contains("Sega Dreamcast"));
    assert!(screen.contains("CPU: SH-4 (200 MHz) [GPR]"));
    assert!(screen.contains("SH-4: SR:$"));
    assert!(screen.contains("ARM7DI AICA:"));
    assert!(screen.contains("640x480 4:3"));
    assert!(screen.contains("DC PVR2 TA / OIT / AICA / GD-ROM / VMU LCD 48x32"));
    assert!(screen.contains("PVR2:"));
    assert!(screen.contains("SND :"));
    assert!(screen.contains("IO  :"));
    assert!(screen.contains("VMU 48x32 [d1]"));

    let rgba = app.composite_viewport_rgba().unwrap().expect("DC viewport");
    assert_eq!(
        (rgba.width, rgba.height),
        (u32::from(DC_DISPLAY_WIDTH), u32::from(DC_DISPLAY_HEIGHT))
    );
    let vmu_lcd = app
        .vmu_lcd_rgba()
        .unwrap()
        .expect("DC VMU LCD display_id=1");
    assert_eq!(
        (vmu_lcd.width, vmu_lcd.height),
        (u32::from(DC_VMU_LCD_WIDTH), u32::from(DC_VMU_LCD_HEIGHT))
    );

    let kitty = encode_kitty_rgba(&rgba.pixels, rgba.width, rgba.height, 40, 15, true);
    assert!(kitty.starts_with("\x1b_G"));
    let sixel = encode_sixel_rgba(&rgba.pixels, rgba.width, rgba.height);
    assert!(sixel.starts_with("\x1bP0;1;0q"));

    // Test Dreamcast hotkeys: F3 cycle (GPR -> FPU/SIMD -> MMU/TLB -> ARM7DI), F6 OIT,
    // F11 Modifier Volumes, F12 scale, V VMU LCD toggle, M Maple P1 cycle,
    // analog stick + analog L/R triggers, SaveState slot (F5/F9), and Rewind (`r`).
    app.handle_key(KeyEvent::new(KeyCode::F(3), KeyModifiers::NONE))
        .unwrap();
    assert_eq!(app.dc_reg_bank_label(), "FPU/SIMD");
    assert!(render_tui_screen(&app).contains("[FPU/SIMD]"));

    app.handle_key(KeyEvent::new(KeyCode::F(3), KeyModifiers::NONE))
        .unwrap();
    assert_eq!(app.dc_reg_bank_label(), "MMU/TLB");
    assert!(render_tui_screen(&app).contains("[MMU/TLB]"));

    app.handle_key(KeyEvent::new(KeyCode::F(3), KeyModifiers::NONE))
        .unwrap();
    assert_eq!(app.dc_reg_bank_label(), "ARM7DI");
    assert_eq!(app.selected_cpu_id, 1);

    app.handle_key(KeyEvent::new(KeyCode::F(6), KeyModifiers::NONE))
        .unwrap();
    assert!(!app.dc_oit_enabled);
    assert!(
        !app.machine
            .as_any()
            .downcast_ref::<DcMachine>()
            .unwrap()
            .video_options()
            .oit_enabled
    );

    app.handle_key(KeyEvent::new(KeyCode::F(11), KeyModifiers::NONE))
        .unwrap();
    assert!(!app.dc_modifier_volumes);
    assert!(
        !app.machine
            .as_any()
            .downcast_ref::<DcMachine>()
            .unwrap()
            .video_options()
            .modifier_volumes
    );

    app.handle_key(KeyEvent::new(KeyCode::F(12), KeyModifiers::NONE))
        .unwrap();
    assert_eq!(app.dc_scale, 2);

    app.handle_key(KeyEvent::new(KeyCode::Char('V'), KeyModifiers::SHIFT))
        .unwrap();
    assert!(!app.dc_show_vmu_lcd);
    app.handle_key(KeyEvent::new(KeyCode::Char('V'), KeyModifiers::SHIFT))
        .unwrap();
    assert!(app.dc_show_vmu_lcd);

    app.handle_key(KeyEvent::new(KeyCode::Char('M'), KeyModifiers::SHIFT))
        .unwrap();
    assert_eq!(
        app.machine
            .as_any()
            .downcast_ref::<DcMachine>()
            .unwrap()
            .config()
            .maple_ports[0],
        DcMapleSlotKind::VmuOnly
    );

    // Analog stick & analog L/R triggers (`w`/`e`) + face buttons (`z`/`d`/`a`)
    app.handle_key(KeyEvent::new(KeyCode::Right, KeyModifiers::SHIFT))
        .unwrap();
    assert_eq!(app.dc_analog_xy(), (8_192, 0));
    app.handle_key(KeyEvent::new(KeyCode::Char('w'), KeyModifiers::NONE))
        .unwrap();
    app.handle_key(KeyEvent::new(KeyCode::Char('e'), KeyModifiers::NONE))
        .unwrap();
    app.handle_key(KeyEvent::new(KeyCode::Char('d'), KeyModifiers::NONE))
        .unwrap();
    app.step_frame().unwrap();
    assert_eq!(app.current_input.pad_axes[0][0], 8_192);
    assert_eq!(app.current_input.pad_axes[0][4], i16::MAX);
    assert_eq!(app.current_input.pad_axes[0][5], i16::MAX);
    assert_ne!(app.current_input.pad_buttons[0] & button_bits::X, 0);
    app.handle_key(KeyEvent::new(KeyCode::Char('o'), KeyModifiers::NONE))
        .unwrap();
    assert_eq!(app.dc_analog_xy(), (0, 0));

    // SaveState slot 0 + advance + reload + Rewind step
    app.save_active_slot();
    let saved_frame = app.total_frames;
    app.step_frame().unwrap();
    app.step_frame().unwrap();
    assert_eq!(app.total_frames, saved_frame + 2);
    app.load_active_slot();
    app.step_frame().unwrap();
    app.rewind_step(1);
    assert!(app.status_message.contains("Rewound"));
}
