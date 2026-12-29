// SPDX-License-Identifier: MIT
//! End-to-end integration tests wiring `wasmulator-cli` against the real `wasmulator-pc98` core:
//! - Diskless HLE BIOS JIS Kanji welcome screen across `pc9801vm`, `pc9801vx`, and `pc9821`
//! - All 6 clean-room PC-98 open-test images (`tools/pc98-open-tests/generate_pc98_tests.py`):
//!   1. `pc98-ipl-gdc-kanji.fdi` (Master GDC 80x25, ANK & JIS L1/L2 Kanji CG verification)
//!   2. `pc98-grcg-egc-16col.fdi` (4-plane 16-col GVRAM, GRCG/EGC, `pc98-smoke.wmov.jsonl`, SaveState/Rewind)
//!   3. `pc98-pegc-386-pm-fpu.fdi` (640x480 256-col PEGC, 386 Protected Mode + Paging + x87 FPU)
//!   4. `pc98-opn-86-cs4231.fdi` (26K OPN, 86 OPNA+PCM FIFO, CS4231 WSS 48 kHz WAV + IRQ0/2/12)
//!   5. `pc98-fdd-hdd-cow.fdi` (writable `.fdi` dirty flush + co-mounted `--hdd` CoW `.wcov` + RTC)
//!   6. `pc98-hdd-boot.hdi` (standalone `.hdi` boot + persistent `.hdi.wcov` CoW generation counter)
//! - Declarative `test-suite` runner mounting `.fdi` + `hdd` and standalone `.hdi`
//! - Raw RAM cheats, multi-disk `.d88` (`--pc98-disk-index`/`--pc98-disk2-index`), 4 BYO firmware slots
//! - x86/i386 GDB RSP + REPL, CPU trace JSONL, `bench`, and 640x400 / 640x480 Terminal TUI.

#![cfg(feature = "sys-pc98")]

use std::fs;
use std::io::Cursor;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::OnceLock;

use crossterm::event::{KeyCode, KeyEvent, KeyModifiers};
use ratatui::backend::TestBackend;
use ratatui::Terminal;
use wasmulator_cli::bench::execute_bench;
use wasmulator_cli::cli::{BenchArgs, MovieAction, RunArgs, TestSuiteArgs};
use wasmulator_cli::compare::{
    compare_audio, compare_frames, compare_traces, parse_trace_text, AudioCompareConfig,
    FrameCompareConfig, TraceCompareConfig,
};
use wasmulator_cli::factory::{
    build_pc98_bench_smoke_fdi, mount_launch_assets, pc98_cow_sidecar_path, DefaultMachineFactory,
    MachineFactory, MachineLaunchConfig,
};
use wasmulator_cli::gdb::{frame_rsp_packet, parse_rsp_packet, run_interactive_repl, serve_gdb_io};
use wasmulator_cli::media_io::{read_rgba_png, read_wav};
use wasmulator_cli::movie_cmd::convert_movie;
use wasmulator_cli::run::{execute_run, run_machine};
use wasmulator_cli::test_suite::{execute_test_suite, run_determinism_checks};
use wasmulator_cli::tui::graphics::{encode_kitty_rgba, encode_sixel_rgba, GraphicsProtocol};
use wasmulator_cli::tui::state::TuiApp;
use wasmulator_cli::tui::ui::draw_tui;
use wasmulator_core_api::{InputFrame, KeyboardLayout, SystemId};
use wasmulator_pc98::{firmware_sizes, Pc98Machine, Pc98Profile, ResolvedSoundBoard, WCOV_MAGIC};
use wasmulator_runtime_common::{CheatEngine, WmovMovie};

const TELEMETRY_LINEAR: u32 = 0x0F000;
const OPEN_TEST_FILES: &[&str] = &[
    "pc98-ipl-gdc-kanji.fdi",
    "pc98-grcg-egc-16col.fdi",
    "pc98-pegc-386-pm-fpu.fdi",
    "pc98-opn-86-cs4231.fdi",
    "pc98-fdd-hdd-cow.fdi",
    "pc98-hdd-boot.hdi",
];

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .canonicalize()
        .expect("workspace root must resolve")
}

fn temp_test_dir(tag: &str) -> PathBuf {
    let dir =
        std::env::temp_dir().join(format!("wasmulator-pc98-e2e-{tag}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

/// Returns the directory containing all 6 generated open-test images.
/// Prefers pre-generated `local/test-suites/pc98/open-tests/`, or generates into a
/// process-local temp directory via `tools/pc98-open-tests/generate_pc98_tests.py`
/// so fresh checkouts pass without mutating the repository tree.
fn ensure_open_test_dir() -> &'static Path {
    static OPEN_TEST_DIR: OnceLock<PathBuf> = OnceLock::new();
    OPEN_TEST_DIR
        .get_or_init(|| {
            let local_dir = repo_root().join("local/test-suites/pc98/open-tests");
            if OPEN_TEST_FILES
                .iter()
                .all(|name| local_dir.join(name).is_file())
            {
                return local_dir;
            }
            let gen_dir = std::env::temp_dir()
                .join(format!("wasmulator-pc98-open-tests-{}", std::process::id()));
            fs::create_dir_all(&gen_dir).unwrap();
            let script = repo_root().join("tools/pc98-open-tests/generate_pc98_tests.py");
            let status = Command::new("python3")
                .arg(&script)
                .arg("--output-dir")
                .arg(&gen_dir)
                .status()
                .expect("failed to invoke generate_pc98_tests.py");
            assert!(
                status.success(),
                "generate_pc98_tests.py failed with status {status}"
            );
            gen_dir
        })
        .as_path()
}

fn read_tvram_ascii(machine: &mut dyn wasmulator_core_api::Machine) -> String {
    let insp = machine.inspector().expect("PC-98 inspector");
    let mut raw = vec![0u8; 80 * 25 * 2];
    insp.read_memory(1, 0, &mut raw);
    let mut out = String::with_capacity(80 * 25 + 25);
    for row in 0..25 {
        for col in 0..80 {
            let off = (row * 80 + col) * 2;
            let code = u16::from_le_bytes([raw[off], raw[off + 1]]);
            if (0x20..=0x7E).contains(&code) {
                out.push(code as u8 as char);
            } else {
                out.push(' ');
            }
        }
        out.push('\n');
    }
    out
}

fn read_conv_ram(machine: &mut dyn wasmulator_core_api::Machine, addr: u32, len: usize) -> Vec<u8> {
    let insp = machine.inspector().expect("PC-98 inspector");
    let mut buf = vec![0u8; len];
    insp.read_memory(0, addr, &mut buf);
    buf
}

/// Builds a minimal valid single-disk `.d88` header + single sector with an explicit 16-byte label.
fn build_minimal_d88_disk(title: &str) -> Vec<u8> {
    const HEADER_LEN: usize = 0x2B0;
    const SECTOR_HDR: usize = 16;
    const SECTOR_BODY: usize = 1024;
    let total_size = (HEADER_LEN + SECTOR_HDR + SECTOR_BODY) as u32;
    let mut img = vec![0u8; total_size as usize];
    let name_bytes = title.as_bytes();
    let copy_len = name_bytes.len().min(16);
    img[..copy_len].copy_from_slice(&name_bytes[..copy_len]);
    img[0x1B] = 0x20; // 2HD
    img[0x1C..0x20].copy_from_slice(&total_size.to_le_bytes());
    img[0x20..0x24].copy_from_slice(&(HEADER_LEN as u32).to_le_bytes());
    // Track 0 Sector 1 (C=0, H=0, R=1, N=3 -> 1024B)
    let s = HEADER_LEN;
    img[s] = 0; // C
    img[s + 1] = 0; // H
    img[s + 2] = 1; // R
    img[s + 3] = 3; // N
    img[s + 4..s + 6].copy_from_slice(&1u16.to_le_bytes()); // num sectors
    img[s + 0x0E..s + 0x10].copy_from_slice(&(SECTOR_BODY as u16).to_le_bytes());
    img
}

/// Counts pixels within `rect` `(x0..x1, y0..y1)` matching `(r, g, b)` within tolerance `tol`.
fn count_matching_pixels(
    pixels: &[u8],
    width: u32,
    x_range: std::ops::Range<u32>,
    y_range: std::ops::Range<u32>,
    target: (u8, u8, u8),
    tol: u8,
) -> usize {
    let mut hits = 0usize;
    for y in y_range {
        for x in x_range.clone() {
            let idx = ((y * width + x) * 4) as usize;
            let dr = pixels[idx].abs_diff(target.0);
            let dg = pixels[idx + 1].abs_diff(target.1);
            let db = pixels[idx + 2].abs_diff(target.2);
            if dr <= tol && dg <= tol && db <= tol {
                hits += 1;
            }
        }
    }
    hits
}

#[test]
fn pc98_e2e_diskless_profiles_scanlines_cheats_multidisk_and_byo_firmware() {
    let tmp = temp_test_dir("diskless-profiles-byo");
    let factory = DefaultMachineFactory;

    // 1. Clean diskless HLE BIOS Kanji welcome screen across all 3 hardware profiles
    for (slug, expected_profile, expected_sound) in [
        (
            "pc9801vm",
            Pc98Profile::Pc9801Vm,
            ResolvedSoundBoard::Board26k,
        ),
        (
            "pc9801vx",
            Pc98Profile::Pc9801Vx,
            ResolvedSoundBoard::Board86,
        ),
        (
            "pc9821",
            Pc98Profile::Pc9821,
            ResolvedSoundBoard::Board86Cs4231,
        ),
    ] {
        let png_a = tmp.join(format!("diskless_{slug}_a.png"));
        let png_b = tmp.join(format!("diskless_{slug}_b.png"));
        let args_a = RunArgs {
            system: Some(String::from("pc98")),
            pc98_profile: Some(slug.to_string()),
            frames: Some(12),
            dump_frame: Some(png_a.clone()),
            ..Default::default()
        };
        let args_b = RunArgs {
            dump_frame: Some(png_b.clone()),
            ..args_a.clone()
        };
        let rep_a = execute_run(&args_a, &factory).unwrap();
        let rep_b = execute_run(&args_b, &factory).unwrap();
        assert_eq!(rep_a.system, SystemId::Pc98);
        assert_eq!(rep_a.frames_executed, 12);
        assert_eq!(
            rep_a.final_frame_hash, rep_b.final_frame_hash,
            "diskless PC-98 ({slug}) must be deterministic"
        );
        assert!(rep_a.final_frame_hash.is_some());

        let img = read_rgba_png(&png_a).unwrap();
        assert_eq!((img.width, img.height), (640, 400));
        let first_px = &img.pixels[0..4];
        assert!(
            img.pixels.chunks_exact(4).any(|px| px != first_px),
            "diskless HLE BIOS Kanji screen ({slug}) must be non-blank"
        );

        // Verify diskless launch keeps FDD0/FDD1 unmounted and boots the HLE BIOS welcome text
        let mut launch = MachineLaunchConfig::new(SystemId::Pc98, None);
        launch.profile = Some(slug.to_string());
        let mut m = factory.create(&launch).unwrap();
        mount_launch_assets(&mut *m, &launch).unwrap();
        {
            let pc98 = m.as_any().downcast_ref::<Pc98Machine>().unwrap();
            assert_eq!(pc98.config().profile, expected_profile);
            assert_eq!(pc98.config().resolved_sound_board(), expected_sound);
            assert_eq!(pc98.disk_count(0), 0);
            assert_eq!(pc98.disk_count(1), 0);
        }
        run_machine(
            &mut *m,
            &RunArgs {
                system: Some(String::from("pc98")),
                frames: Some(6),
                ..Default::default()
            },
            &CheatEngine::new(),
        )
        .unwrap();
        let tvram = read_tvram_ascii(&mut *m);
        assert!(
            tvram.contains("PC-98") || tvram.contains("WASMULATOR") || tvram.contains("BIOS"),
            "diskless HLE BIOS TVRAM ({slug}) missing welcome text:\n{tvram}"
        );
    }

    // 2. `--pc98-scanlines` must alter rendered 640x400 scanline output
    {
        let plain = execute_run(
            &RunArgs {
                system: Some(String::from("pc98")),
                pc98_profile: Some(String::from("pc9801vm")),
                pc98_scanlines: false,
                frames: Some(4),
                ..Default::default()
            },
            &factory,
        )
        .unwrap();
        let scan = execute_run(
            &RunArgs {
                system: Some(String::from("pc98")),
                pc98_profile: Some(String::from("pc9801vm")),
                pc98_scanlines: true,
                frames: Some(4),
                ..Default::default()
            },
            &factory,
        )
        .unwrap();
        assert_ne!(
            plain.final_frame_hash, scan.final_frame_hash,
            "--pc98-scanlines must produce distinct 640x400 CRT scanline output"
        );
    }

    // 3. Raw RAM cheats (`0F500:8:77`, `0F502:16:CAFE`) applied every frame into CONV_RAM
    {
        let launch = MachineLaunchConfig::new(SystemId::Pc98, None);
        let mut machine = factory.create(&launch).unwrap();
        mount_launch_assets(&mut *machine, &launch).unwrap();
        let mut cheats = CheatEngine::new();
        cheats
            .parse_and_add(SystemId::Pc98, "ByteCheat", "0F500:8:77")
            .unwrap();
        cheats
            .parse_and_add(SystemId::Pc98, "WordCheat", "0F502:16:CAFE")
            .unwrap();
        run_machine(
            &mut *machine,
            &RunArgs {
                system: Some(String::from("pc98")),
                frames: Some(3),
                ..Default::default()
            },
            &cheats,
        )
        .unwrap();
        let ram = read_conv_ram(&mut *machine, 0x0F500, 4);
        assert_eq!(ram, [0x77, 0x00, 0xFE, 0xCA]);
    }

    // 4. Multi-disk `.d88` sub-disk selection (`--pc98-disk-index` & `--pc98-disk2-index`)
    {
        let mut multi_a = build_minimal_d88_disk("DISK A0");
        multi_a.extend_from_slice(&build_minimal_d88_disk("DISK A1"));
        let mut multi_b = build_minimal_d88_disk("DISK B0");
        multi_b.extend_from_slice(&build_minimal_d88_disk("DISK B1"));
        multi_b.extend_from_slice(&build_minimal_d88_disk("DISK B2"));
        let path_a = tmp.join("multi_a.d88");
        let path_b = tmp.join("multi_b.d88");
        fs::write(&path_a, &multi_a).unwrap();
        fs::write(&path_b, &multi_b).unwrap();

        let mut cfg = MachineLaunchConfig::new(SystemId::Pc98, Some(path_a));
        cfg.extra_media_slots = vec![(1, path_b)];
        cfg.pc98_disk_index = Some(1);
        cfg.pc98_disk2_index = Some(2);
        let mut m = factory.create(&cfg).unwrap();
        mount_launch_assets(&mut *m, &cfg).unwrap();
        let pc98 = m.as_any().downcast_ref::<Pc98Machine>().unwrap();
        assert_eq!(pc98.disk_count(0), 2);
        assert_eq!(pc98.current_disk(0), 1);
        assert_eq!(pc98.disk_names_json(0), "[\"DISK A0\",\"DISK A1\"]");
        assert_eq!(pc98.disk_count(1), 3);
        assert_eq!(pc98.current_disk(1), 2);
        assert_eq!(
            pc98.disk_names_json(1),
            "[\"DISK B0\",\"DISK B1\",\"DISK B2\"]"
        );
    }

    // 5. All 4 optional BYO firmware slots (`pc98-bios`, `pc98-font`, `pc98-sound`, `pc98-itf`)
    //    Clean-room 16-bit x86 reset vector at `FFFF:0000` (offset `0x17FF0` in 96 KiB BIOS)
    //    writes sentinel `0x5C` to `0000:0500` and halts.
    {
        let mut byo_bios = vec![0x90u8; firmware_sizes::BIOS_BYTES];
        // Stub at E800:0000 (offset 0x0000):
        //   CLI; XOR AX, AX; MOV DS, AX; MOV BYTE PTR [0x0500], 0x5C; HLT; JMP -3
        let stub: &[u8] = &[
            0xFA, // CLI
            0x31, 0xC0, // XOR AX, AX
            0x8E, 0xD8, // MOV DS, AX
            0xC6, 0x06, 0x00, 0x05, 0x5C, // MOV BYTE [0x0500], 0x5C
            0xF4, // HLT
            0xEB, 0xFD, // JMP $-3
        ];
        byo_bios[0..stub.len()].copy_from_slice(stub);
        // Reset vector at FFFF:0000 -> offset 0x17FF0: JMP FAR E800:0000 (`EA 00 00 00 E8`)
        byo_bios[0x17FF0..0x17FF5].copy_from_slice(&[0xEA, 0x00, 0x00, 0x00, 0xE8]);

        let byo_font = vec![0xAAu8; firmware_sizes::FONT_BYTES_STD];
        let byo_sound = vec![0x55u8; firmware_sizes::SOUND_BYTES];
        let mut byo_itf = vec![0x90u8; firmware_sizes::ITF_BYTES];
        byo_itf[0x7FF0..0x7FF5].copy_from_slice(&[0xEA, 0x00, 0x00, 0x00, 0xE8]);

        let p_bios = tmp.join("bios.rom");
        let p_font = tmp.join("font.rom");
        let p_sound = tmp.join("sound.rom");
        let p_itf = tmp.join("itf.rom");
        fs::write(&p_bios, &byo_bios).unwrap();
        fs::write(&p_font, &byo_font).unwrap();
        fs::write(&p_sound, &byo_sound).unwrap();
        fs::write(&p_itf, &byo_itf).unwrap();

        let mut cfg = MachineLaunchConfig::new(SystemId::Pc98, None);
        cfg.profile = Some(String::from("pc9801vm"));
        cfg.bios_slots = vec![
            (String::from("pc98-bios"), p_bios),
            (String::from("pc98-font"), p_font),
            (String::from("pc98-sound"), p_sound),
            (String::from("pc98-itf"), p_itf),
        ];
        let mut m = factory.create(&cfg).unwrap();
        mount_launch_assets(&mut *m, &cfg).unwrap();
        {
            let pc98 = m.as_any().downcast_ref::<Pc98Machine>().unwrap();
            assert!(pc98.bus().byo_bios.is_some());
            assert!(pc98.bus().video.byo_font.is_some());
            assert!(pc98.bus().byo_sound_rom.is_some());
            assert!(pc98.bus().byo_itf_rom.is_some());
        }
        run_machine(
            &mut *m,
            &RunArgs {
                system: Some(String::from("pc98")),
                frames: Some(2),
                ..Default::default()
            },
            &CheatEngine::new(),
        )
        .unwrap();
        assert_eq!(
            read_conv_ram(&mut *m, 0x0500, 1)[0],
            0x5C,
            "BYO pc98-bios reset vector must execute and write sentinel 0x5C"
        );
    }

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn pc98_e2e_open_test_1_ipl_gdc_kanji_across_profiles() {
    let tmp = temp_test_dir("open1-gdc-kanji");
    let disk1 = ensure_open_test_dir().join("pc98-ipl-gdc-kanji.fdi");
    let factory = DefaultMachineFactory;

    // Auto-detect `.fdi` -> SystemId::Pc98 (without `--system`)
    let png_auto = tmp.join("disk1_auto.png");
    let rep_auto = execute_run(
        &RunArgs {
            system: None,
            media: vec![disk1.display().to_string()],
            frames: Some(30),
            dump_frame: Some(png_auto.clone()),
            ..Default::default()
        },
        &factory,
    )
    .unwrap();
    assert_eq!(rep_auto.system, SystemId::Pc98);
    assert_eq!(rep_auto.frames_executed, 30);

    for slug in ["pc9801vm", "pc9801vx", "pc9821"] {
        let mut launch = MachineLaunchConfig::new(SystemId::Pc98, Some(disk1.clone()));
        launch.profile = Some(slug.to_string());
        launch.writable_file_backing = false;
        let mut m = factory.create(&launch).unwrap();
        mount_launch_assets(&mut *m, &launch).unwrap();

        let png_path = tmp.join(format!("disk1_{slug}.png"));
        let rep = run_machine(
            &mut *m,
            &RunArgs {
                system: Some(String::from("pc98")),
                frames: Some(30),
                dump_frame: Some(png_path.clone()),
                ..Default::default()
            },
            &CheatEngine::new(),
        )
        .unwrap();
        assert!(rep.final_frame_hash.is_some());

        let tele = read_conv_ram(&mut *m, TELEMETRY_LINEAR, 0x10);
        assert_eq!(tele[0x00], 0x91, "Disk 1 ({slug}) ready signature");
        assert_ne!(tele[0x08], 0, "Disk 1 ({slug}) ANK CG checksum non-zero");
        assert_ne!(tele[0x09], 0, "Disk 1 ({slug}) JIS L1 CG checksum non-zero");
        assert_ne!(tele[0x0A], 0, "Disk 1 ({slug}) JIS L2 CG checksum non-zero");
        let vsync = u16::from_le_bytes([tele[0x0E], tele[0x0F]]);
        assert!(
            vsync > 0,
            "Disk 1 ({slug}) VSync heartbeat must increment (got {vsync})"
        );

        let tvram = read_tvram_ascii(&mut *m);
        assert!(
            tvram.contains("CG PORT VERIFICATION: PASS"),
            "Disk 1 ({slug}) TVRAM missing PASS banner:\n{tvram}"
        );

        let img = read_rgba_png(&png_path).unwrap();
        assert_eq!((img.width, img.height), (640, 400));
        // Emerald PASS bar: GRB444 (14, 2, 5) -> RGB (34, 238, 85) around y=280..291
        let emerald = count_matching_pixels(&img.pixels, 640, 0..640, 276..296, (34, 238, 85), 4);
        assert!(
            emerald > 500,
            "Disk 1 ({slug}) expected emerald PASS bar pixels, got {emerald}"
        );
    }

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn pc98_e2e_open_test_2_grcg_egc_movie_savestate_and_rewind() {
    let tmp = temp_test_dir("open2-grcg-movie-det");
    let disk2 = ensure_open_test_dir().join("pc98-grcg-egc-16col.fdi");
    let movie_jsonl = repo_root().join("tests/movies/pc98-smoke.wmov.jsonl");
    let factory = DefaultMachineFactory;

    // 1. Verify GRCG TCR self-check + emerald PASS badge across all 3 profiles
    for slug in ["pc9801vm", "pc9801vx", "pc9821"] {
        let mut launch = MachineLaunchConfig::new(SystemId::Pc98, Some(disk2.clone()));
        launch.profile = Some(slug.to_string());
        launch.writable_file_backing = false;
        let mut m = factory.create(&launch).unwrap();
        mount_launch_assets(&mut *m, &launch).unwrap();

        let png_path = tmp.join(format!("disk2_{slug}.png"));
        run_machine(
            &mut *m,
            &RunArgs {
                system: Some(String::from("pc98")),
                frames: Some(20),
                dump_frame: Some(png_path.clone()),
                ..Default::default()
            },
            &CheatEngine::new(),
        )
        .unwrap();

        let tele = read_conv_ram(&mut *m, TELEMETRY_LINEAR, 0x20);
        assert_eq!(tele[0x00], 0x92, "Disk 2 ({slug}) ready signature");
        assert_eq!(tele[0x01], 0xFF, "Disk 2 ({slug}) GRCG TCR match byte");
        assert_eq!(tele[0x02], 0x00, "Disk 2 ({slug}) GRCG TCR mismatch byte");
        let vsync = u16::from_le_bytes([tele[0x0E], tele[0x0F]]);
        assert!(vsync > 0, "Disk 2 ({slug}) VSync heartbeat > 0");

        let img = read_rgba_png(&png_path).unwrap();
        assert_eq!((img.width, img.height), (640, 400));
        // Emerald PASS badge: GRB444 (15, 4, 7) -> RGB (68, 255, 119) at y=264..279
        let emerald = count_matching_pixels(&img.pixels, 640, 0..640, 260..284, (68, 255, 119), 4);
        assert!(
            emerald > 500,
            "Disk 2 ({slug}) expected emerald PASS badge pixels, got {emerald}"
        );
    }

    // 2. WMOV v2 import/export round-trip on `tests/movies/pc98-smoke.wmov.jsonl`
    let wmov_bin = tmp.join("pc98-smoke.wmov");
    let jsonl_rt = tmp.join("pc98-smoke-rt.wmov.jsonl");
    let imp = convert_movie(MovieAction::Import, &movie_jsonl, &wmov_bin).unwrap();
    assert_eq!(imp.system, "pc98");
    assert_eq!(imp.total_frames, 120);
    let exp = convert_movie(MovieAction::Export, &wmov_bin, &jsonl_rt).unwrap();
    assert_eq!(exp.total_frames, 120);
    let movie = WmovMovie::decode(&fs::read(&wmov_bin).unwrap()).unwrap();
    assert_eq!(movie.total_frames(), 120);

    // 3. Deterministic 120-frame playback of `pc98-smoke.wmov.jsonl` + frame oracle match
    let png_a = tmp.join("smoke_a.png");
    let png_b = tmp.join("smoke_b.png");
    let rep_a = execute_run(
        &RunArgs {
            system: Some(String::from("pc98")),
            media: vec![disk2.display().to_string()],
            pc98_profile: Some(String::from("pc9821")),
            movie: Some(movie_jsonl.clone()),
            frames: Some(120),
            dump_frame: Some(png_a.clone()),
            ..Default::default()
        },
        &factory,
    )
    .unwrap();
    let rep_b = execute_run(
        &RunArgs {
            system: Some(String::from("pc98")),
            media: vec![disk2.display().to_string()],
            pc98_profile: Some(String::from("pc9821")),
            movie: Some(wmov_bin.clone()),
            frames: Some(120),
            dump_frame: Some(png_b.clone()),
            ..Default::default()
        },
        &factory,
    )
    .unwrap();
    assert_eq!(rep_a.frames_executed, 120);
    assert_eq!(
        rep_a.final_frame_hash, rep_b.final_frame_hash,
        "pc98-smoke.wmov.jsonl and binary .wmov playback must be bit-identical"
    );
    let cmp = compare_frames(
        &read_rgba_png(&png_a).unwrap(),
        &read_rgba_png(&png_b).unwrap(),
        &FrameCompareConfig::default(),
    )
    .unwrap();
    assert!(cmp.passed && cmp.exact_match, "{}", cmp.summary);

    // 4. Verify live 16x8 keyboard, Bus Mouse, and 2P OPN joypad telemetry during frame 88..100
    {
        let mut launch = MachineLaunchConfig::new(SystemId::Pc98, Some(disk2.clone()));
        launch.profile = Some(String::from("pc9821"));
        launch.writable_file_backing = false;
        let mut m = factory.create(&launch).unwrap();
        mount_launch_assets(&mut *m, &launch).unwrap();
        run_machine(
            &mut *m,
            &RunArgs {
                system: Some(String::from("pc98")),
                movie: Some(wmov_bin.clone()),
                frames: Some(95),
                ..Default::default()
            },
            &CheatEngine::new(),
        )
        .unwrap();
        let tele = read_conv_ram(&mut *m, TELEMETRY_LINEAR, 0x110);
        assert_eq!(tele[0x00], 0x92);
        // Frame 88..100 holds pad0=17, pad1=34, mouse btn=1, and matrix keys rows 2/6/10/12
        assert_ne!(tele[0x14], 0, "P1 OPN joypad telemetry must register input");
        assert_ne!(tele[0x15], 0, "P2 OPN joypad telemetry must register input");
        assert_ne!(
            tele[0x12], 0,
            "Bus Mouse button telemetry must register left click"
        );
        let kb_nonzero = tele[0x100..0x110].iter().any(|&b| b != 0);
        assert!(
            kb_nonzero,
            "16x8 keyboard matrix telemetry must register active keys"
        );
    }

    // 5. SaveState split-run (120f split at 60) + Rewind round-trip (30f) bit-exactness
    let mut inputs = Vec::with_capacity(120);
    for i in 0..120u64 {
        inputs.push(movie.frame_at(i).unwrap_or_else(InputFrame::neutral));
    }
    for slug in ["pc9801vx", "pc9821"] {
        let mut det_launch = MachineLaunchConfig::new(SystemId::Pc98, Some(disk2.clone()));
        det_launch.profile = Some(slug.to_string());
        det_launch.writable_file_backing = false;
        let outcomes = run_determinism_checks(&factory, &det_launch, &inputs, 120, 60, 30).unwrap();
        assert_eq!(outcomes.len(), 2);
        for o in &outcomes {
            assert!(
                o.passed,
                "PC-98 ({slug}) determinism '{}' failed: {}",
                o.name, o.detail
            );
        }
    }

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn pc98_e2e_open_test_3_pegc_386_pm_fpu_and_bench() {
    let tmp = temp_test_dir("open3-pegc-bench");
    let disk3 = ensure_open_test_dir().join("pc98-pegc-386-pm-fpu.fdi");
    let factory = DefaultMachineFactory;

    // 1. Run Disk 3 on pc9821 and verify 640x480 256-color PEGC + 386 PM + Paging + x87 FPU
    let mut launch = MachineLaunchConfig::new(SystemId::Pc98, Some(disk3.clone()));
    launch.profile = Some(String::from("pc9821"));
    launch.writable_file_backing = false;
    let mut m = factory.create(&launch).unwrap();
    mount_launch_assets(&mut *m, &launch).unwrap();

    let png_a = tmp.join("disk3_a.png");
    let rep_a = run_machine(
        &mut *m,
        &RunArgs {
            system: Some(String::from("pc98")),
            frames: Some(30),
            dump_frame: Some(png_a.clone()),
            ..Default::default()
        },
        &CheatEngine::new(),
    )
    .unwrap();
    assert_eq!(rep_a.frames_executed, 30);

    let tele = read_conv_ram(&mut *m, TELEMETRY_LINEAR, 0x18);
    let ready = u32::from_le_bytes(tele[0x00..0x04].try_into().unwrap());
    let pegc_ok = u32::from_le_bytes(tele[0x04..0x08].try_into().unwrap());
    let paging_ok = u32::from_le_bytes(tele[0x08..0x0C].try_into().unwrap());
    let fpu_ok = u32::from_le_bytes(tele[0x0C..0x10].try_into().unwrap());
    let idt_vsync = u32::from_le_bytes(tele[0x10..0x14].try_into().unwrap());
    assert_eq!(ready, 0x93, "Disk 3 PM32 ready signature");
    assert_eq!(pegc_ok, 1, "Disk 3 PEGC Banked == Linear self-check PASS");
    assert_eq!(paging_ok, 1, "Disk 3 386 4 KiB Paging remapping PASS");
    assert_eq!(fpu_ok, 1, "Disk 3 x87 FPU FSQRT & FSINCOS PASS");
    assert!(
        idt_vsync > 0,
        "Disk 3 32-bit IDT VSync handler must fire (got {idt_vsync})"
    );

    // Second clean run via `execute_run` must match frame hash bit-identically
    let png_b = tmp.join("disk3_b.png");
    let rep_b = execute_run(
        &RunArgs {
            system: Some(String::from("pc98")),
            media: vec![disk3.display().to_string()],
            pc98_profile: Some(String::from("pc9821")),
            frames: Some(30),
            dump_frame: Some(png_b.clone()),
            ..Default::default()
        },
        &factory,
    )
    .unwrap();
    assert_eq!(rep_a.final_frame_hash, rep_b.final_frame_hash);

    let img_a = read_rgba_png(&png_a).unwrap();
    let img_b = read_rgba_png(&png_b).unwrap();
    assert_eq!(
        (img_a.width, img_a.height),
        (640, 480),
        "Disk 3 must present 640x480 31.4 kHz PEGC framebuffer"
    );
    let cmp = compare_frames(&img_a, &img_b, &FrameCompareConfig::default()).unwrap();
    assert!(cmp.passed && cmp.exact_match, "{}", cmp.summary);

    // All 4 emerald PASS tiles at y=380..431, RGB (24, 240, 96)
    for (idx, x_start) in [44u32, 184, 324, 464].into_iter().enumerate() {
        let hits = count_matching_pixels(
            &img_a.pixels,
            640,
            x_start..(x_start + 112),
            380..432,
            (24, 240, 96),
            2,
        );
        assert!(
            hits > 3_000,
            "Disk 3 PASS tile #{idx} (x={x_start}) expected emerald pixels, got {hits}"
        );
    }

    // 2. Benchmark harness on Disk 3 + synthetic smoke fallback (JSON output schema)
    let bench_json = tmp.join("bench_pc98.json");
    let bench = execute_bench(
        &BenchArgs {
            system: Some(String::from("pc98")),
            media: vec![disk3.display().to_string()],
            pc98_profile: Some(String::from("pc9821")),
            frames: 30,
            warmup: 5,
            json_out: Some(bench_json.clone()),
            ..Default::default()
        },
        &factory,
    )
    .unwrap();
    assert_eq!(bench.system, "pc98");
    assert_eq!(bench.frames, 30);
    assert!(bench.fps > 0.0);
    assert!(bench.realtime_multiplier > 0.0);
    assert_ne!(bench.final_frame_hash, "0000000000000000");

    let json: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(&bench_json).unwrap()).unwrap();
    assert_eq!(json.get("system").and_then(|v| v.as_str()), Some("pc98"));
    assert!(json.get("fps").and_then(|v| v.as_f64()).is_some());
    assert!(json
        .get("realtime_multiplier")
        .and_then(|v| v.as_f64())
        .is_some());
    assert!(json.get("p95_frame_ms").and_then(|v| v.as_f64()).is_some());
    assert!(json.get("p99_frame_ms").and_then(|v| v.as_f64()).is_some());

    let synth_bench = execute_bench(
        &BenchArgs {
            system: Some(String::from("pc98")),
            frames: 15,
            warmup: 2,
            ..Default::default()
        },
        &factory,
    )
    .unwrap();
    assert_eq!(synth_bench.media, "pc98-synthetic-smoke.fdi");
    assert!(synth_bench.fps > 0.0);

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn pc98_e2e_open_test_4_opn_86_cs4231_audio_and_irqs() {
    let tmp = temp_test_dir("open4-audio-irqs");
    let disk4 = ensure_open_test_dir().join("pc98-opn-86-cs4231.fdi");
    let factory = DefaultMachineFactory;

    for (slug, sound, exp_opna, exp_pcm86, exp_cs4231) in [
        ("pc9801vm", "26k", 0u8, 0u8, 0u8),
        ("pc9801vx", "86", 1u8, 1u8, 0u8),
        ("pc9821", "86-cs4231", 1u8, 1u8, 1u8),
    ] {
        let wav_a = tmp.join(format!("disk4_{slug}_a.wav"));
        let wav_b = tmp.join(format!("disk4_{slug}_b.wav"));
        let png_a = tmp.join(format!("disk4_{slug}.png"));

        let mut launch = MachineLaunchConfig::new(SystemId::Pc98, Some(disk4.clone()));
        launch.profile = Some(slug.to_string());
        launch.pc98_sound = Some(sound.to_string());
        launch.writable_file_backing = false;
        let mut m = factory.create(&launch).unwrap();
        mount_launch_assets(&mut *m, &launch).unwrap();

        let rep_a = run_machine(
            &mut *m,
            &RunArgs {
                system: Some(String::from("pc98")),
                frames: Some(45),
                dump_frame: Some(png_a.clone()),
                dump_audio: Some(wav_a.clone()),
                ..Default::default()
            },
            &CheatEngine::new(),
        )
        .unwrap();
        assert!(rep_a.audio_frames_captured >= 45 * 700);

        let tele = read_conv_ram(&mut *m, TELEMETRY_LINEAR, 0x18);
        assert_eq!(tele[0x00], 0x94, "Disk 4 ({slug}/{sound}) ready signature");
        assert_eq!(tele[0x02], exp_opna, "Disk 4 ({slug}/{sound}) opna_present");
        assert_eq!(
            tele[0x03], exp_pcm86,
            "Disk 4 ({slug}/{sound}) pcm86_present"
        );
        assert_eq!(
            tele[0x04], exp_cs4231,
            "Disk 4 ({slug}/{sound}) cs4231_present"
        );
        let irq0 = u16::from_le_bytes([tele[0x10], tele[0x11]]);
        let irq2 = u16::from_le_bytes([tele[0x12], tele[0x13]]);
        let irq12 = u16::from_le_bytes([tele[0x14], tele[0x15]]);
        assert!(
            irq0 > 0,
            "Disk 4 ({slug}/{sound}) IRQ0 PIT > 0 (got {irq0})"
        );
        assert!(
            irq2 > 0,
            "Disk 4 ({slug}/{sound}) IRQ2 VSync > 0 (got {irq2})"
        );
        assert!(
            irq12 > 0,
            "Disk 4 ({slug}/{sound}) IRQ12 Sound > 0 (got {irq12})"
        );

        // Verify 48 kHz stereo audio: RMS > 0, peak <= 1.0, zero NaN/Inf
        let aud_a = read_wav(&wav_a).unwrap();
        assert_eq!(aud_a.sample_rate_hz, 48_000);
        assert_eq!(aud_a.channels, 2);
        assert!(!aud_a.samples.is_empty());
        let mut sum_sq = 0.0f64;
        let mut peak = 0.0f32;
        for &s in &aud_a.samples {
            assert!(
                s.is_finite(),
                "Disk 4 ({slug}/{sound}) audio sample must be finite (no NaN/Inf)"
            );
            peak = peak.max(s.abs());
            sum_sq += f64::from(s) * f64::from(s);
        }
        let rms = (sum_sq / aud_a.samples.len() as f64).sqrt();
        assert!(
            rms > 0.005,
            "Disk 4 ({slug}/{sound}) audio RMS must be > 0 (got {rms})"
        );
        assert!(
            peak <= 1.0,
            "Disk 4 ({slug}/{sound}) audio peak must be <= 1.0 (got {peak})"
        );

        // Second run must produce deterministic audio passing `compare_audio`
        execute_run(
            &RunArgs {
                system: Some(String::from("pc98")),
                media: vec![disk4.display().to_string()],
                pc98_profile: Some(slug.to_string()),
                pc98_sound: Some(sound.to_string()),
                frames: Some(45),
                dump_audio: Some(wav_b.clone()),
                ..Default::default()
            },
            &factory,
        )
        .unwrap();
        let aud_b = read_wav(&wav_b).unwrap();
        let aud_cmp = compare_audio(&aud_a, &aud_b, &AudioCompareConfig::default()).unwrap();
        assert!(
            aud_cmp.passed,
            "Disk 4 ({slug}/{sound}) audio determinism failed: {}",
            aud_cmp.summary
        );

        let img = read_rgba_png(&png_a).unwrap();
        assert_eq!((img.width, img.height), (640, 400));
    }

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn pc98_e2e_open_tests_5_and_6_writable_fdi_cow_hdd_and_test_suite() {
    let tmp = temp_test_dir("open5-6-persist-suite");
    let open_dir = ensure_open_test_dir();
    let disk5_src = open_dir.join("pc98-fdd-hdd-cow.fdi");
    let disk6_src = open_dir.join("pc98-hdd-boot.hdi");
    let factory = DefaultMachineFactory;

    // 1. Disk 5 standalone on a temp copy: verifies writable `.fdi` persistence + RTC
    let disk5_standalone = tmp.join("disk5_standalone.fdi");
    fs::copy(&disk5_src, &disk5_standalone).unwrap();
    let orig_fdi_bytes = fs::read(&disk5_standalone).unwrap();
    assert_eq!(orig_fdi_bytes.len(), 1_265_664);

    // 1a. Verify telemetry on read-only launch
    {
        let mut launch = MachineLaunchConfig::new(SystemId::Pc98, Some(disk5_standalone.clone()));
        launch.profile = Some(String::from("pc9821"));
        launch.writable_file_backing = false;
        let mut m = factory.create(&launch).unwrap();
        mount_launch_assets(&mut *m, &launch).unwrap();
        run_machine(
            &mut *m,
            &RunArgs {
                system: Some(String::from("pc98")),
                frames: Some(25),
                ..Default::default()
            },
            &CheatEngine::new(),
        )
        .unwrap();
        let tele = read_conv_ram(&mut *m, TELEMETRY_LINEAR, 0x10);
        assert_eq!(tele[0x00], 0x95, "Disk 5 standalone ready signature");
        assert_eq!(tele[0x01], 1, "Disk 5 standalone FDD write/readback PASS");
        assert_eq!(tele[0x02], 2, "Disk 5 standalone HDD absent/SKIP == 2");
        assert_eq!(tele[0x03], 1, "Disk 5 standalone INT 1Ch BCD RTC PASS");
    }

    // 1b. Execute via real CLI `execute_run` so `flush_pc98_persistent_media` writes dirty `.fdi`!
    execute_run(
        &RunArgs {
            system: Some(String::from("pc98")),
            media: vec![disk5_standalone.display().to_string()],
            pc98_profile: Some(String::from("pc9821")),
            frames: Some(25),
            ..Default::default()
        },
        &factory,
    )
    .unwrap();

    let persisted_fdi = fs::read(&disk5_standalone).unwrap();
    assert_eq!(persisted_fdi.len(), 1_265_664);
    assert_ne!(
        persisted_fdi, orig_fdi_bytes,
        "writable .fdi must flush dirty FDD0 sectors back to disk"
    );
    // Anex86 header (4096 B) + C=1, H=0, R=1 (track 2 = 16 sectors * 1024 B) = offset 20480
    const C1_H0_R1_OFFSET: usize = 4096 + 16 * 1024;
    assert_eq!(
        &persisted_fdi[C1_H0_R1_OFFSET..C1_H0_R1_OFFSET + 16],
        b"PC98-FDD-WRIT-OK",
        "persisted .fdi sector C=1/H=0/R=1 must contain PC98-FDD-WRIT-OK"
    );

    // 2. Disk 5 co-mounted with temp copy of Disk 6 via `--hdd`: verifies FDD0 + HDD0 CoW `.wcov`!
    let disk5_co = tmp.join("disk5_co.fdi");
    let disk6_co = tmp.join("disk6_co.hdi");
    fs::copy(&disk5_src, &disk5_co).unwrap();
    fs::copy(&disk6_src, &disk6_co).unwrap();
    let orig_hdi_bytes = fs::read(&disk6_co).unwrap();
    let co_wcov = pc98_cow_sidecar_path(&disk6_co);
    assert!(!co_wcov.exists());

    // 2a. Verify co-mounted telemetry
    {
        let mut launch = MachineLaunchConfig::new(SystemId::Pc98, Some(disk5_co.clone()));
        launch.profile = Some(String::from("pc9821"));
        launch.extra_media_slots = vec![(2, disk6_co.clone())];
        launch.writable_file_backing = false;
        let mut m = factory.create(&launch).unwrap();
        mount_launch_assets(&mut *m, &launch).unwrap();
        run_machine(
            &mut *m,
            &RunArgs {
                system: Some(String::from("pc98")),
                frames: Some(25),
                ..Default::default()
            },
            &CheatEngine::new(),
        )
        .unwrap();
        let tele = read_conv_ram(&mut *m, TELEMETRY_LINEAR, 0x10);
        assert_eq!(tele[0x00], 0x95, "Disk 5 co-mounted ready signature");
        assert_eq!(tele[0x01], 1, "Disk 5 co-mounted FDD0 PASS");
        assert_eq!(tele[0x02], 1, "Disk 5 co-mounted HDD0 CoW PASS");
        assert_eq!(tele[0x03], 1, "Disk 5 co-mounted RTC PASS");
    }

    // 2b. Execute via real CLI `execute_run` with `--hdd` and verify `.hdi` untouched + `.hdi.wcov` written!
    execute_run(
        &RunArgs {
            system: Some(String::from("pc98")),
            media: vec![disk5_co.display().to_string()],
            hdd: Some(disk6_co.clone()),
            pc98_profile: Some(String::from("pc9821")),
            frames: Some(25),
            ..Default::default()
        },
        &factory,
    )
    .unwrap();
    assert_eq!(
        fs::read(&disk6_co).unwrap(),
        orig_hdi_bytes,
        "CoW HDD base .hdi file must NEVER be mutated"
    );
    let co_wcov_bytes = fs::read(&co_wcov).expect("adjacent .hdi.wcov sidecar must be created");
    assert!(
        co_wcov_bytes.starts_with(&WCOV_MAGIC),
        ".wcov sidecar must begin with WCOV magic"
    );

    // 3. Disk 6 standalone `.hdi` boot (Run 1: gen=1 writes `.wcov`, Run 2: reloads `.wcov` -> gen=2!)
    let disk6_boot = tmp.join("disk6_boot.hdi");
    fs::copy(&disk6_src, &disk6_boot).unwrap();
    let boot_wcov = pc98_cow_sidecar_path(&disk6_boot);

    // Run 1 via CLI `execute_run` WITHOUT `--system` (auto-detects `.hdi` -> SystemId::Pc98!)
    let png_gen1 = tmp.join("disk6_gen1.png");
    let rep_gen1 = execute_run(
        &RunArgs {
            system: None,
            media: vec![disk6_boot.display().to_string()],
            pc98_profile: Some(String::from("pc9821")),
            frames: Some(25),
            dump_frame: Some(png_gen1.clone()),
            ..Default::default()
        },
        &factory,
    )
    .unwrap();
    assert_eq!(rep_gen1.system, SystemId::Pc98);
    assert_eq!(
        fs::read(&disk6_boot).unwrap(),
        orig_hdi_bytes,
        "Run 1 must leave base .hdi untouched"
    );
    let gen1_wcov = fs::read(&boot_wcov).expect("Run 1 must flush .hdi.wcov sidecar");
    assert!(gen1_wcov.starts_with(&WCOV_MAGIC));

    // Run 2 loads `.hdi.wcov` automatically and increments CoW generation counter from $01 -> $02!
    let mut launch2 = MachineLaunchConfig::new(SystemId::Pc98, Some(disk6_boot.clone()));
    launch2.profile = Some(String::from("pc9821"));
    let mut m2 = factory.create(&launch2).unwrap();
    mount_launch_assets(&mut *m2, &launch2).unwrap();
    let png_gen2 = tmp.join("disk6_gen2.png");
    let rep_gen2 = run_machine(
        &mut *m2,
        &RunArgs {
            system: Some(String::from("pc98")),
            frames: Some(25),
            dump_frame: Some(png_gen2.clone()),
            ..Default::default()
        },
        &CheatEngine::new(),
    )
    .unwrap();
    let tele2 = read_conv_ram(&mut *m2, TELEMETRY_LINEAR, 0x10);
    assert_eq!(tele2[0x00], 0x96, "Disk 6 Run 2 ready signature");
    assert_eq!(tele2[0x01], 1, "Disk 6 Run 2 CoW LBA 64 PASS");
    assert_eq!(
        tele2[0x02], 2,
        "Disk 6 Run 2 CoW generation must advance to 2 after .wcov reload"
    );
    assert_eq!(tele2[0x03], 1, "Disk 6 Run 2 RTC PASS");
    let sec_size = u16::from_le_bytes([tele2[0x06], tele2[0x07]]);
    assert_eq!(sec_size, 512);
    let tvram2 = read_tvram_ascii(&mut *m2);
    assert!(
        tvram2.contains("COW OVERLAY GEN: $02"),
        "Disk 6 Run 2 TVRAM must show $02:\n{tvram2}"
    );
    assert_ne!(
        rep_gen1.final_frame_hash, rep_gen2.final_frame_hash,
        "Gen $01 and Gen $02 screens must differ"
    );

    // 4. Declarative `test-suite` runner mounting `.fdi` + `hdd` AND standalone `.hdi`
    let suite_dir = tmp.join("suite_assets");
    fs::create_dir_all(&suite_dir).unwrap();
    fs::copy(&disk5_src, suite_dir.join("pc98-fdd-hdd-cow.fdi")).unwrap();
    fs::copy(&disk6_src, suite_dir.join("pc98-hdd-boot.hdi")).unwrap();

    let manifest_path = tmp.join("pc98_mini_suite.toml");
    let manifest = format!(
        r#"
schema_version = 1
system = "pc98"
asset_root = "{}"

[[cases]]
name = "disk5_co_mounted_hdd"
suite = "pc98-open-tests"
category = "storage"
pc98_profile = "pc9821"
rom = "pc98-fdd-hdd-cow.fdi"
hdd = "pc98-hdd-boot.hdi"
frames = 25
required = true
[cases.pass]
kind = "framebuffer_hash"
hash_algo = "xxhash64"
nametable_contains = "PASS"

[[cases]]
name = "disk6_standalone_hdd"
suite = "pc98-open-tests"
category = "storage"
pc98_profile = "pc9821"
rom = "pc98-hdd-boot.hdi"
frames = 25
required = true
[cases.pass]
kind = "framebuffer_hash"
hash_algo = "xxhash64"
nametable_contains = "COW OVERLAY GEN: $01"
"#,
        suite_dir.display()
    );
    fs::write(&manifest_path, manifest).unwrap();
    let suite_report = execute_test_suite(
        &TestSuiteArgs {
            manifest: manifest_path,
            filter: None,
            skip_determinism: false,
            json_out: None,
        },
        &factory,
    )
    .unwrap();
    assert!(
        suite_report.all_required_passed(),
        "PC-98 declarative test-suite failed: {:#?}",
        suite_report.outcomes
    );
    assert_eq!(suite_report.passed_required, 2);
    // Test-suite execution must not mutate fixtures or create sidecars
    assert_eq!(
        fs::read(suite_dir.join("pc98-fdd-hdd-cow.fdi")).unwrap(),
        orig_fdi_bytes
    );
    assert!(!pc98_cow_sidecar_path(&suite_dir.join("pc98-hdd-boot.hdi")).exists());

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn pc98_e2e_x86_gdb_rsp_repl_trace_and_tui() {
    let tmp = temp_test_dir("gdb-trace-tui");
    let open_dir = ensure_open_test_dir();
    let disk2 = open_dir.join("pc98-grcg-egc-16col.fdi");
    let disk3 = open_dir.join("pc98-pegc-386-pm-fpu.fdi");
    let factory = DefaultMachineFactory;

    // 1. x86/i386 GDB RSP wire session over `serve_gdb_io` + REPL
    {
        let mut launch = MachineLaunchConfig::new(SystemId::Pc98, Some(disk2.clone()));
        launch.profile = Some(String::from("pc9821"));
        launch.writable_file_backing = false;
        let mut m = factory.create(&launch).unwrap();
        mount_launch_assets(&mut *m, &launch).unwrap();

        let eip0 = m
            .inspector()
            .unwrap()
            .read_registers(0)
            .into_iter()
            .find(|r| r.name == "EIP")
            .unwrap()
            .value;

        let mut wire = Vec::new();
        for cmd in [
            "?",
            "qSupported",
            "qfThreadInfo",
            "qC",
            "qXfer:features:read:target.xml:0,1000",
            "g",
            "p8",
            "P0=78563412",
            "p0",
            "M0000f500,4:deadbeef",
            "m0000f500,4",
            "s",
            &format!("Z0,{eip0:08x},1"),
            &format!("z0,{eip0:08x},1"),
            "D",
        ] {
            wire.extend_from_slice(&frame_rsp_packet(cmd.as_bytes()));
        }
        let mut reader = Cursor::new(wire);
        let mut out = Vec::new();
        serve_gdb_io(&mut *m, &mut reader, &mut out).unwrap();

        let mut replies = Vec::new();
        let mut idx = 0usize;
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
        assert_eq!(replies.len(), 15);
        assert_eq!(replies[0], "S05");
        assert!(replies[1].contains("swbreak+"));
        assert_eq!(replies[2], "m1");
        assert_eq!(replies[3], "QC1");
        assert!(replies[4].contains("<architecture>i386</architecture>"));
        assert!(replies[4].contains("org.gnu.gdb.i386.core"));
        assert_eq!(replies[5].len(), 128); // 16 x 32-bit LE i386 registers
        assert_eq!(replies[6], format!("{:08x}", eip0.swap_bytes()));
        assert_eq!(replies[7], "OK");
        assert_eq!(replies[8], "78563412");
        assert_eq!(replies[9], "OK");
        assert_eq!(replies[10], "deadbeef");
        assert_eq!(replies[11], "S05");
        assert_eq!(replies[12], "OK");
        assert_eq!(replies[13], "OK");
        assert_eq!(replies[14], "OK");

        // Interactive REPL commands (`regs`, `disasm`, `step 2`, `video`, `quit`)
        let script = "regs\ndisasm\nstep 2\nvideo\nquit\n";
        let mut repl_out = Vec::new();
        run_interactive_repl(&mut *m, Cursor::new(script), &mut repl_out).unwrap();
        let repl_text = String::from_utf8(repl_out).unwrap();
        assert!(repl_text.contains("EAX"));
        assert!(repl_text.contains("EIP"));
        assert!(repl_text.contains("Video frame="));
    }

    // 2. Deterministic x86 CPU trace JSONL dump & trace oracle comparison
    {
        let trace_a = tmp.join("pc98_trace_a.jsonl");
        let trace_b = tmp.join("pc98_trace_b.jsonl");
        let rep_a = execute_run(
            &RunArgs {
                system: Some(String::from("pc98")),
                media: vec![disk2.display().to_string()],
                pc98_profile: Some(String::from("pc9801vm")),
                frames: Some(2),
                dump_trace: Some(trace_a.clone()),
                ..Default::default()
            },
            &factory,
        )
        .unwrap();
        let rep_b = execute_run(
            &RunArgs {
                system: Some(String::from("pc98")),
                media: vec![disk2.display().to_string()],
                pc98_profile: Some(String::from("pc9801vm")),
                frames: Some(2),
                dump_trace: Some(trace_b.clone()),
                ..Default::default()
            },
            &factory,
        )
        .unwrap();
        assert!(rep_a.trace_records_written > 100);
        assert_eq!(rep_a.trace_records_written, rep_b.trace_records_written);
        let text_a = fs::read_to_string(&trace_a).unwrap();
        assert!(text_a.contains("\"eax\":\"0x"));
        assert!(text_a.contains("\"cs\":\"0x"));
        let parsed_a = parse_trace_text(&text_a).unwrap();
        let parsed_b = parse_trace_text(&fs::read_to_string(&trace_b).unwrap()).unwrap();
        let cmp = compare_traces(&parsed_a, &parsed_b, &TraceCompareConfig::default());
        assert!(cmp.passed, "{}", cmp.summary);
    }

    // 3. Terminal TUI: 640x400 (Disk 2) + 640x480 PEGC (Disk 3), 4 panels, encoders & controls
    {
        let mut launch = MachineLaunchConfig::new(SystemId::Pc98, Some(disk2.clone()));
        launch.profile = Some(String::from("pc9821"));
        launch.writable_file_backing = false;
        let m = factory.create(&launch).unwrap();
        let mut m = m;
        mount_launch_assets(&mut *m, &launch).unwrap();

        let mut app = TuiApp::new(
            m,
            String::from("pc98-grcg-egc-16col.fdi"),
            GraphicsProtocol::HalfBlock,
            false,
            CheatEngine::new(),
        )
        .unwrap();
        for _ in 0..6 {
            app.step_frame().unwrap();
        }
        let meta = app.framebuffer.meta(0).unwrap();
        assert_eq!((meta.width, meta.height), (640, 400));
        let raw = app.framebuffer.presented_pixels(0).unwrap();
        assert!(encode_kitty_rgba(raw, 640, 400, 60, 20, true).starts_with("\x1b_Ga=T,f=32,"));
        assert!(encode_sixel_rgba(raw, 640, 400).starts_with("\x1bP0;1;0q"));

        let mut terminal = Terminal::new(TestBackend::new(160, 46)).unwrap();
        terminal
            .draw(|f| {
                let ui_meta = draw_tui(f, &app);
                assert!(ui_meta.viewport_inner.is_some());
            })
            .unwrap();
        let buf = terminal.backend().buffer();
        let mut screen = String::new();
        for y in 0..46 {
            for x in 0..160 {
                screen.push_str(buf.cell((x, y)).unwrap().symbol());
            }
            screen.push('\n');
        }
        for token in [
            "640x400 4:3",
            "x86 [REAL]:",
            "EAX:",
            "PC-98 GDC / GRCG / EGC / PEGC / OPNA / CoW",
            "VID :",
            "SND :",
            "STO :",
            "[F6]KB-Cap",
            "[F12]Scan",
        ] {
            assert!(screen.contains(token), "PC-98 TUI missing '{token}'");
        }
        assert!(screen.contains('▀'));

        // Controls: region cycle (`v`), F12 scanlines, F5/r/F9 SaveState/Rewind, F6/F11 KB capture, F8 swap
        app.handle_key(KeyEvent::from(KeyCode::Char('v'))).unwrap();
        assert_eq!(
            app.inspector_cache.regions[app.selected_region_idx].name,
            "TVRAM"
        );
        app.handle_key(KeyEvent::from(KeyCode::F(12))).unwrap();
        assert!(app.status_message.contains("PC-98 24 kHz Scanlines ON"));
        app.handle_key(KeyEvent::from(KeyCode::F(5))).unwrap();
        assert!(app.save_slots[0].is_some());
        app.step_frame().unwrap();
        let before_r = app.total_frames;
        app.handle_key(KeyEvent::from(KeyCode::Char('r'))).unwrap();
        assert_eq!(app.total_frames, before_r - 1);
        app.handle_key(KeyEvent::from(KeyCode::F(9))).unwrap();
        assert!(app.status_message.contains("Loaded state"));

        app.handle_key(KeyEvent::from(KeyCode::F(11))).unwrap();
        assert_eq!(app.keyboard_layout, KeyboardLayout::Jis);
        app.handle_key(KeyEvent::from(KeyCode::F(6))).unwrap();
        assert!(app.keyboard_capture);
        app.handle_key(KeyEvent::from(KeyCode::Char('a'))).unwrap();
        app.step_frame().unwrap();
        assert!(app.current_input.matrix_key_pressed(3, 5)); // 'A' scancode 0x1D = row 3 col 5
        app.handle_key(KeyEvent::from(KeyCode::F(6))).unwrap();
        assert!(!app.keyboard_capture);

        let swap_fdi = tmp.join("swap_fdd0.fdi");
        fs::write(&swap_fdi, build_pc98_bench_smoke_fdi()).unwrap();
        app.handle_key(KeyEvent::new(KeyCode::F(8), KeyModifiers::NONE))
            .unwrap();
        for ch in swap_fdi.to_str().unwrap().chars() {
            app.handle_key(KeyEvent::from(KeyCode::Char(ch))).unwrap();
        }
        app.handle_key(KeyEvent::from(KeyCode::Enter)).unwrap();
        assert!(app.status_message.contains("Swapped FDD0"));

        // Verify 640x480 PEGC mode display + Protected Mode + Paging header in TUI on Disk 3
        let mut launch3 = MachineLaunchConfig::new(SystemId::Pc98, Some(disk3.clone()));
        launch3.profile = Some(String::from("pc9821"));
        launch3.writable_file_backing = false;
        let mut m3 = factory.create(&launch3).unwrap();
        mount_launch_assets(&mut *m3, &launch3).unwrap();
        let mut app3 = TuiApp::new(
            m3,
            String::from("pc98-pegc-386-pm-fpu.fdi"),
            GraphicsProtocol::HalfBlock,
            false,
            CheatEngine::new(),
        )
        .unwrap();
        for _ in 0..10 {
            app3.step_frame().unwrap();
        }
        let meta3 = app3.framebuffer.meta(0).unwrap();
        assert_eq!((meta3.width, meta3.height), (640, 480));
        terminal
            .draw(|f| {
                let ui_meta = draw_tui(f, &app3);
                assert!(ui_meta.viewport_inner.is_some());
            })
            .unwrap();
        let buf3 = terminal.backend().buffer();
        let mut screen3 = String::new();
        for y in 0..46 {
            for x in 0..160 {
                screen3.push_str(buf3.cell((x, y)).unwrap().symbol());
            }
            screen3.push('\n');
        }
        assert!(
            screen3.contains("640x480 4:3"),
            "PEGC TUI must show 640x480 4:3 viewport label"
        );
        assert!(
            screen3.contains("x86 [PM+PG]:"),
            "Disk 3 TUI must show x86 [PM+PG] Protected Mode + Paging state"
        );
    }

    let _ = fs::remove_dir_all(&tmp);
}
