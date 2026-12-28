// SPDX-License-Identifier: MIT
//! End-to-end integration tests wiring `wasmulator-cli` against the real `wasmulator-nes` core.

use std::fs;
use std::io::Cursor;
use std::path::{Path, PathBuf};

use ratatui::backend::TestBackend;
use ratatui::Terminal;
use wasmulator_cli::bench::bench_machine;
use wasmulator_cli::cli::{MovieAction, RunArgs, TestSuiteArgs};
use wasmulator_cli::compare::{
    compare_audio, compare_frames, compare_traces, parse_trace_text, AudioCompareConfig,
    FrameCompareConfig, TraceCompareConfig,
};
use wasmulator_cli::factory::{
    mount_launch_assets, DefaultMachineFactory, MachineFactory, MachineLaunchConfig,
};
use wasmulator_cli::gdb::{frame_rsp_packet, parse_rsp_packet, serve_gdb_io};
use wasmulator_cli::media_io::{read_rgba_png, read_wav};
use wasmulator_cli::movie_cmd::convert_movie;
use wasmulator_cli::run::run_machine;
use wasmulator_cli::test_suite::execute_test_suite;
use wasmulator_cli::tui::graphics::GraphicsProtocol;
use wasmulator_cli::tui::state::TuiApp;
use wasmulator_cli::tui::ui::draw_tui;
use wasmulator_core_api::SystemId;
use wasmulator_runtime_common::CheatEngine;

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .canonicalize()
        .unwrap()
}

fn nestest_rom_if_present() -> Option<PathBuf> {
    let p = repo_root().join("local/test-suites/nes/nestest/nestest.nes");
    p.is_file().then_some(p)
}

#[test]
fn nes_e2e_run_compare_movie_gdb_and_tui() {
    let Some(rom_path) = nestest_rom_if_present() else {
        return;
    };

    let tmp = std::env::temp_dir().join(format!("wasmulator-nes-e2e-{}", std::process::id()));
    fs::create_dir_all(&tmp).unwrap();

    let factory = DefaultMachineFactory;
    let launch = MachineLaunchConfig {
        system: SystemId::Nes,
        media_path: Some(rom_path.clone()),
        extra_media_slots: vec![],
        bios_slots: vec![],
        profile: None,
        region: Some(String::from("ntsc")),
        mapper: None,
        msx_audio: false,
        moonsound: false,
        writable_file_backing: true,
    };

    // 1. Two independent deterministic runs -> frame/audio/trace/movie dumps + oracle compare
    let png_a = tmp.join("frame_a.png");
    let png_b = tmp.join("frame_b.png");
    let wav_a = tmp.join("audio_a.wav");
    let wav_b = tmp.join("audio_b.wav");
    let wmov_path = tmp.join("smoke.wmov");
    let jsonl_path = tmp.join("smoke.wmov.jsonl");
    let wmov_roundtrip = tmp.join("smoke_rt.wmov");

    let run_once = |png: &Path, wav: &Path, rec: Option<PathBuf>| {
        let mut m = factory.create(&launch).unwrap();
        mount_launch_assets(&mut *m, &launch).unwrap();
        let args = RunArgs {
            system: String::from("nes"),
            media: Some(rom_path.clone()),
            cart_b: None,
            floppy_a: None,
            floppy_b: None,
            cassette: None,
            bios: vec![],
            profile: None,
            mapper: None,
            msx_audio: false,
            moonsound: false,
            frames: Some(15),
            movie: None,
            record_movie: rec,
            dump_frame: Some(png.to_path_buf()),
            dump_audio: Some(wav.to_path_buf()),
            dump_trace: None,
            cheats: vec![],
            region: Some(String::from("ntsc")),
        };
        run_machine(&mut *m, &args, &CheatEngine::new()).unwrap()
    };

    let rep_a = run_once(&png_a, &wav_a, Some(wmov_path.clone()));
    let rep_b = run_once(&png_b, &wav_b, None);
    assert_eq!(rep_a.final_frame_hash, rep_b.final_frame_hash);

    // 2D exact frame comparison passes
    let img_a = read_rgba_png(&png_a).unwrap();
    let img_b = read_rgba_png(&png_b).unwrap();
    let frame_cmp = compare_frames(&img_a, &img_b, &FrameCompareConfig::default()).unwrap();
    assert!(frame_cmp.passed, "{}", frame_cmp.summary);
    assert!(frame_cmp.exact_match);

    // Audio comparison passes
    let audio_a = read_wav(&wav_a).unwrap();
    let audio_b = read_wav(&wav_b).unwrap();
    let audio_cmp = compare_audio(&audio_a, &audio_b, &AudioCompareConfig::default()).unwrap();
    assert!(audio_cmp.passed, "{}", audio_cmp.summary);

    // Movie bidirectional export/import round-trip matches byte-for-byte
    convert_movie(MovieAction::Export, &wmov_path, &jsonl_path).unwrap();
    convert_movie(MovieAction::Import, &jsonl_path, &wmov_roundtrip).unwrap();
    assert_eq!(
        fs::read(&wmov_path).unwrap(),
        fs::read(&wmov_roundtrip).unwrap()
    );

    // 2. Canonical trace dump + self-comparison
    let trace_path = tmp.join("trace.jsonl");
    {
        let mut m = factory.create(&launch).unwrap();
        mount_launch_assets(&mut *m, &launch).unwrap();
        let args = RunArgs {
            system: String::from("nes"),
            media: Some(rom_path.clone()),
            cart_b: None,
            floppy_a: None,
            floppy_b: None,
            cassette: None,
            bios: vec![],
            profile: None,
            mapper: None,
            msx_audio: false,
            moonsound: false,
            frames: Some(1),
            movie: None,
            record_movie: None,
            dump_frame: None,
            dump_audio: None,
            dump_trace: Some(trace_path.clone()),
            cheats: vec![],
            region: Some(String::from("ntsc")),
        };
        let tr = run_machine(&mut *m, &args, &CheatEngine::new()).unwrap();
        assert!(tr.trace_records_written > 100);
    }
    let trace_entries = parse_trace_text(&fs::read_to_string(&trace_path).unwrap()).unwrap();
    let trace_cmp = compare_traces(
        &trace_entries,
        &trace_entries,
        &TraceCompareConfig::default(),
    );
    assert!(trace_cmp.passed);

    // 3. Real NES GDB RSP wire session (read regs, single step, read memory, detach)
    {
        let mut m = factory.create(&launch).unwrap();
        mount_launch_assets(&mut *m, &launch).unwrap();
        let mut wire = Vec::new();
        for cmd in ["?", "qSupported", "g", "mfffc,2", "s", "D"] {
            wire.extend_from_slice(&frame_rsp_packet(cmd.as_bytes()));
        }
        let mut reader = Cursor::new(wire);
        let mut out = Vec::new();
        serve_gdb_io(&mut *m, &mut reader, &mut out).unwrap();
        let mut replies = Vec::new();
        let mut idx = 0;
        while idx < out.len() {
            if out[idx] == b'$' {
                let end = out[idx..]
                    .iter()
                    .position(|&b| b == b'#')
                    .map(|off| idx + off + 3)
                    .unwrap();
                replies.push(String::from_utf8(parse_rsp_packet(&out[idx..end]).unwrap()).unwrap());
                idx = end;
            } else {
                idx += 1;
            }
        }
        assert_eq!(replies.len(), 6);
        assert_eq!(replies[0], "S05");
        assert_eq!(replies[4], "S05");
        assert_eq!(replies[5], "OK");
    }

    // 4. Full TUI rendering real NesMachine into TestBackend
    {
        let mut m = factory.create(&launch).unwrap();
        mount_launch_assets(&mut *m, &launch).unwrap();
        let mut app = TuiApp::new(
            m,
            String::from("nestest.nes"),
            GraphicsProtocol::HalfBlock,
            false,
            CheatEngine::new(),
        )
        .unwrap();
        app.step_frame().unwrap();
        let mut terminal = Terminal::new(TestBackend::new(120, 40)).unwrap();
        terminal
            .draw(|f| {
                let meta = draw_tui(f, &app);
                assert!(meta.viewport_inner.is_some());
            })
            .unwrap();
    }

    // 5. Real NES benchmark smoke test
    {
        let mut m = factory.create(&launch).unwrap();
        mount_launch_assets(&mut *m, &launch).unwrap();
        let bench = bench_machine(&mut *m, "nestest.nes", 30, 5).unwrap();
        assert_eq!(bench.system, "nes");
        assert_eq!(bench.frames, 30);
        assert!(bench.fps > 0.0);
    }

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn nes_e2e_nestest_and_determinism_suite() {
    if nestest_rom_if_present().is_none() {
        return;
    }
    let manifest = repo_root().join("tests/suites/nes.toml");
    let factory = DefaultMachineFactory;

    // Verify nestest-cpu-trace (all 8,991 golden instructions + result bytes $0002/$0003)
    let nestest_report = execute_test_suite(
        &TestSuiteArgs {
            manifest: manifest.clone(),
            filter: Some(String::from("nestest-cpu-trace")),
            skip_determinism: true,
            json_out: None,
        },
        &factory,
    )
    .unwrap();
    assert_eq!(nestest_report.total_cases, 1);
    assert!(
        nestest_report.all_required_passed(),
        "nestest failed: {:?}",
        nestest_report.outcomes
    );

    // Verify SaveState split-run + Rewind round-trip determinism on real NesMachine
    let det_report = execute_test_suite(
        &TestSuiteArgs {
            manifest,
            filter: Some(String::from("determinism")),
            skip_determinism: false,
            json_out: None,
        },
        &factory,
    )
    .unwrap();
    assert_eq!(det_report.total_cases, 2);
    assert!(
        det_report.all_required_passed(),
        "determinism failed: {:?}",
        det_report.outcomes
    );
}
