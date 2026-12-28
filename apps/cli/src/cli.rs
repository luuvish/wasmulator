// SPDX-License-Identifier: MIT
//! Command-line interface definitions for `wasmulator`.

use std::path::PathBuf;

use clap::{Args, Parser, Subcommand, ValueEnum};
use wasmulator_core_api::SystemId;

use crate::error::CliError;

/// Native CLI, headless verification harness, oracle comparator, GDB stub, and Full Terminal TUI.
#[derive(Parser, Debug)]
#[command(
    name = "wasmulator",
    version,
    about = "Clean-room multi-system emulator CLI, verifier, oracle comparator, and Full Terminal TUI"
)]
pub struct Cli {
    #[command(subcommand)]
    pub command: Command,
}

#[derive(Subcommand, Debug)]
pub enum Command {
    /// Run a system headlessly for N frames with optional movie, trace, frame, and audio dumps.
    Run(RunArgs),

    /// Execute a declarative open-source test-suite manifest (`tests/suites/<sys>.toml`).
    TestSuite(TestSuiteArgs),

    /// Benchmark native headless emulation throughput and emit structured JSON metrics.
    Bench(BenchArgs),

    /// Compare black-box oracle artifacts (CPU trace JSONL, PNG frame, or WAV audio).
    Compare(CompareArgs),

    /// Convert deterministic `.wmov` binary movies to/from human-editable `.wmov.jsonl`.
    Movie(MovieArgs),

    /// Launch interactive CLI debugger or clean-room GDB Remote Serial Protocol stub.
    Debug(DebugArgs),

    /// Launch Full Terminal TUI with auto-detected Kitty/Sixel/Half-Block graphics & 4 panels.
    Tui(TuiArgs),
}

#[derive(Args, Debug, Clone)]
pub struct RunArgs {
    /// Target system identifier (`nes`, `msx`, `snes`, `nds`, `psp`).
    #[arg(long)]
    pub system: String,

    /// Path to primary ROM / disc / cartridge image (optional for BIOS-only or floppy/tape MSX boots).
    /// On MSX, `.dsk` routes to Floppy A (slot 2), `.cas` routes to Cassette (slot 4),
    /// and `.rom`/`.mx1`/`.mx2` route to Cartridge A (slot 0).
    #[arg(long)]
    pub media: Option<PathBuf>,

    /// Optional Cartridge Slot B image (MSX slot 1).
    #[arg(long)]
    pub cart_b: Option<PathBuf>,

    /// Optional Floppy Drive A `.dsk` image (MSX slot 2, mounted writable when permitted).
    #[arg(long)]
    pub floppy_a: Option<PathBuf>,

    /// Optional Floppy Drive B `.dsk` image (MSX slot 3, mounted writable when permitted).
    #[arg(long)]
    pub floppy_b: Option<PathBuf>,

    /// Optional Cassette Deck `.cas` image (MSX slot 4).
    #[arg(long)]
    pub cassette: Option<PathBuf>,

    /// Optional path to user-supplied BIOS / firmware image (repeatable, `path` or `slot=path`).
    #[arg(long)]
    pub bios: Vec<String>,

    /// Optional hardware machine profile (MSX: `msx1`, `msx2`, `msx2plus`, `korean-msx2`, `korean-msx2plus`).
    #[arg(long)]
    pub profile: Option<String>,

    /// Optional MSX Cartridge Slot A MegaROM mapper override (e.g. `plain`, `konami`, `konamiscc`, `ascii8`, `ascii16`, `linear`, `gamemaster2`).
    #[arg(long)]
    pub mapper: Option<String>,

    /// Enable MSX-AUDIO (Yamaha Y8950 FM + ADPCM) expansion sound hardware (MSX only).
    #[arg(long, default_value_t = false)]
    pub msx_audio: bool,

    /// Enable MoonSound (Yamaha YMF278B OPL4 FM + 512 KiB PCM SRAM) expansion sound hardware (MSX only).
    #[arg(long, default_value_t = false)]
    pub moonsound: bool,

    /// Number of video frames to execute (defaults to movie length when `--movie` is set, else 60).
    #[arg(long)]
    pub frames: Option<u64>,

    /// Optional input movie (`.wmov` binary or `.wmov.jsonl`) to replay.
    #[arg(long)]
    pub movie: Option<PathBuf>,

    /// Optional output path to record executed inputs as `.wmov` (or `.wmov.jsonl`).
    #[arg(long)]
    pub record_movie: Option<PathBuf>,

    /// Optional output PNG path for the final rendered framebuffer.
    #[arg(long)]
    pub dump_frame: Option<PathBuf>,

    /// Optional output WAV path for captured 48 kHz stereo PCM audio.
    #[arg(long)]
    pub dump_audio: Option<PathBuf>,

    /// Optional output JSONL path for instruction-level CPU trace records.
    #[arg(long)]
    pub dump_trace: Option<PathBuf>,

    /// Optional cheat specification(s) (Game Genie, PAR, Raw `addr:size:val`, comma-separated or `@file`).
    #[arg(long)]
    pub cheats: Vec<String>,

    /// Optional region hint (`ntsc` or `pal`).
    #[arg(long)]
    pub region: Option<String>,
}

#[derive(Args, Debug, Clone)]
pub struct TestSuiteArgs {
    /// Path to declarative suite manifest TOML (e.g. `tests/suites/nes.toml`).
    #[arg(long)]
    pub manifest: PathBuf,

    /// Optional substring filter matched against case name, suite, or category.
    #[arg(long)]
    pub filter: Option<String>,

    /// Skip `[determinism]` SaveState & Rewind checks even when present in manifest.
    #[arg(long, default_value_t = false)]
    pub skip_determinism: bool,

    /// Optional JSON output path for machine-readable test-suite results.
    #[arg(long)]
    pub json_out: Option<PathBuf>,
}

#[derive(Args, Debug, Clone)]
pub struct BenchArgs {
    /// Target system identifier (`nes`, `msx`, `snes`, `nds`, `psp`).
    #[arg(long)]
    pub system: String,

    /// Path to benchmark ROM / media image (optional for BIOS-only or floppy/tape MSX boots).
    #[arg(long)]
    pub media: Option<PathBuf>,

    /// Optional Cartridge Slot B image (MSX slot 1).
    #[arg(long)]
    pub cart_b: Option<PathBuf>,

    /// Optional Floppy Drive A `.dsk` image (MSX slot 2).
    #[arg(long)]
    pub floppy_a: Option<PathBuf>,

    /// Optional Floppy Drive B `.dsk` image (MSX slot 3).
    #[arg(long)]
    pub floppy_b: Option<PathBuf>,

    /// Optional Cassette Deck `.cas` image (MSX slot 4).
    #[arg(long)]
    pub cassette: Option<PathBuf>,

    /// Optional path to user-supplied BIOS / firmware image (repeatable, `path` or `slot=path`).
    #[arg(long)]
    pub bios: Vec<String>,

    /// Optional hardware machine profile (MSX: `msx1`, `msx2`, `msx2plus`, `korean-msx2`, `korean-msx2plus`).
    #[arg(long)]
    pub profile: Option<String>,

    /// Optional MSX Cartridge Slot A MegaROM mapper override (e.g. `plain`, `konami`, `konamiscc`, `ascii8`, `ascii16`, `linear`, `gamemaster2`).
    #[arg(long)]
    pub mapper: Option<String>,

    /// Enable MSX-AUDIO (Yamaha Y8950 FM + ADPCM) expansion sound hardware (MSX only).
    #[arg(long, default_value_t = false)]
    pub msx_audio: bool,

    /// Enable MoonSound (Yamaha YMF278B OPL4 FM + 512 KiB PCM SRAM) expansion sound hardware (MSX only).
    #[arg(long, default_value_t = false)]
    pub moonsound: bool,

    /// Optional region hint (`ntsc` or `pal`).
    #[arg(long)]
    pub region: Option<String>,

    /// Number of measured video frames.
    #[arg(long, default_value_t = 1200)]
    pub frames: u64,

    /// Number of unmeasured warm-up frames before timing begins.
    #[arg(long, default_value_t = 120)]
    pub warmup: u64,

    /// Optional output path for structured benchmark JSON metrics.
    #[arg(long)]
    pub json_out: Option<PathBuf>,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, ValueEnum)]
pub enum CompareMode {
    Trace,
    Frame,
    Audio,
}

#[derive(Args, Debug, Clone)]
pub struct CompareArgs {
    /// Comparison mode (`trace`, `frame`, `audio`).
    #[arg(long, value_enum)]
    pub mode: CompareMode,

    /// Path to wasmulator output artifact.
    #[arg(long)]
    pub actual: PathBuf,

    /// Path to black-box reference oracle artifact.
    #[arg(long)]
    pub oracle: PathBuf,

    /// Optional tolerance configuration (`key=val,...` or JSON object).
    #[arg(long)]
    pub tolerance: Option<String>,

    /// Optional output path for visual diff heatmap PNG (frame mode).
    #[arg(long)]
    pub diff_out: Option<PathBuf>,

    /// Emit machine-readable JSON summary to stdout.
    #[arg(long, default_value_t = false)]
    pub json: bool,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, ValueEnum)]
pub enum MovieAction {
    /// Export binary `.wmov` to human-editable `.wmov.jsonl`.
    Export,
    /// Import human-editable `.wmov.jsonl` to compact binary `.wmov`.
    Import,
}

#[derive(Args, Debug, Clone)]
pub struct MovieArgs {
    /// Conversion direction (`export` or `import`).
    #[arg(value_enum)]
    pub action: MovieAction,

    /// Input movie path.
    pub input: PathBuf,

    /// Output movie path.
    pub output: PathBuf,
}

#[derive(Args, Debug, Clone)]
pub struct DebugArgs {
    /// Target system identifier (`nes`, `msx`, `snes`, `nds`, `psp`).
    #[arg(long)]
    pub system: String,

    /// Path to ROM / media image (optional for BIOS-only or floppy/tape MSX boots).
    #[arg(long)]
    pub media: Option<PathBuf>,

    /// Optional Cartridge Slot B image (MSX slot 1).
    #[arg(long)]
    pub cart_b: Option<PathBuf>,

    /// Optional Floppy Drive A `.dsk` image (MSX slot 2, mounted writable when permitted).
    #[arg(long)]
    pub floppy_a: Option<PathBuf>,

    /// Optional Floppy Drive B `.dsk` image (MSX slot 3, mounted writable when permitted).
    #[arg(long)]
    pub floppy_b: Option<PathBuf>,

    /// Optional Cassette Deck `.cas` image (MSX slot 4).
    #[arg(long)]
    pub cassette: Option<PathBuf>,

    /// Optional path to user-supplied BIOS / firmware image (repeatable, `path` or `slot=path`).
    #[arg(long)]
    pub bios: Vec<String>,

    /// Optional hardware machine profile (MSX: `msx1`, `msx2`, `msx2plus`, `korean-msx2`, `korean-msx2plus`).
    #[arg(long)]
    pub profile: Option<String>,

    /// Optional MSX Cartridge Slot A MegaROM mapper override (e.g. `plain`, `konami`, `konamiscc`, `ascii8`, `ascii16`, `linear`, `gamemaster2`).
    #[arg(long)]
    pub mapper: Option<String>,

    /// Enable MSX-AUDIO (Yamaha Y8950 FM + ADPCM) expansion sound hardware (MSX only).
    #[arg(long, default_value_t = false)]
    pub msx_audio: bool,

    /// Enable MoonSound (Yamaha YMF278B OPL4 FM + 512 KiB PCM SRAM) expansion sound hardware (MSX only).
    #[arg(long, default_value_t = false)]
    pub moonsound: bool,

    /// Optional region hint (`ntsc` or `pal`).
    #[arg(long)]
    pub region: Option<String>,

    /// Optional GDB Remote Serial Protocol listen address (`host:port`, e.g. `127.0.0.1:2345`).
    #[arg(long)]
    pub gdb: Option<String>,

    /// Optional cheat specification(s).
    #[arg(long)]
    pub cheats: Vec<String>,
}

#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, ValueEnum)]
pub enum GraphicsModeArg {
    #[default]
    Auto,
    Kitty,
    Sixel,
    Halfblock,
}

#[derive(Args, Debug, Clone)]
pub struct TuiArgs {
    /// Target system identifier (`nes`, `msx`, `snes`, `nds`, `psp`).
    #[arg(long)]
    pub system: String,

    /// Path to ROM / media image (optional for BIOS-only or floppy/tape MSX boots).
    #[arg(long)]
    pub media: Option<PathBuf>,

    /// Optional Cartridge Slot B image (MSX slot 1).
    #[arg(long)]
    pub cart_b: Option<PathBuf>,

    /// Optional Floppy Drive A `.dsk` image (MSX slot 2, mounted writable when permitted).
    #[arg(long)]
    pub floppy_a: Option<PathBuf>,

    /// Optional Floppy Drive B `.dsk` image (MSX slot 3, mounted writable when permitted).
    #[arg(long)]
    pub floppy_b: Option<PathBuf>,

    /// Optional Cassette Deck `.cas` image (MSX slot 4).
    #[arg(long)]
    pub cassette: Option<PathBuf>,

    /// Optional path to user-supplied BIOS / firmware image (repeatable, `path` or `slot=path`).
    #[arg(long)]
    pub bios: Vec<String>,

    /// Optional hardware machine profile (MSX: `msx1`, `msx2`, `msx2plus`, `korean-msx2`, `korean-msx2plus`).
    #[arg(long)]
    pub profile: Option<String>,

    /// Optional MSX Cartridge Slot A MegaROM mapper override (e.g. `plain`, `konami`, `konamiscc`, `ascii8`, `ascii16`, `linear`, `gamemaster2`).
    #[arg(long)]
    pub mapper: Option<String>,

    /// Enable MSX-AUDIO (Yamaha Y8950 FM + ADPCM) expansion sound hardware (MSX only).
    #[arg(long, default_value_t = false)]
    pub msx_audio: bool,

    /// Enable MoonSound (Yamaha YMF278B OPL4 FM + 512 KiB PCM SRAM) expansion sound hardware (MSX only).
    #[arg(long, default_value_t = false)]
    pub moonsound: bool,

    /// Optional region hint (`ntsc` or `pal`).
    #[arg(long)]
    pub region: Option<String>,

    /// Terminal graphics protocol (`auto`, `kitty`, `sixel`, `halfblock`).
    #[arg(long, value_enum, default_value_t = GraphicsModeArg::Auto)]
    pub graphics: GraphicsModeArg,

    /// Enable live native audio output (requires building with `--features tui-audio`).
    #[arg(long, conflicts_with = "mute")]
    pub audio: bool,

    /// Start muted (silent headless audio sink).
    #[arg(long, conflicts_with = "audio")]
    pub mute: bool,

    /// Optional cheat specification(s).
    #[arg(long)]
    pub cheats: Vec<String>,
}

/// Parses a `--system` CLI flag into [`SystemId`].
pub fn parse_system_id(raw: &str) -> Result<SystemId, CliError> {
    SystemId::from_slug(raw).ok_or_else(|| {
        CliError::UnsupportedSystem(format!(
            "unknown system '{raw}' (expected one of: nes, msx, snes, nds, psp)"
        ))
    })
}

/// Parses `--bios` entries (`path` or `slot=path`) into `(slot_id, PathBuf)`.
pub fn parse_bios_specs(specs: &[String]) -> Vec<(String, PathBuf)> {
    specs
        .iter()
        .enumerate()
        .map(|(idx, raw)| {
            if let Some((slot, path)) = raw.split_once('=') {
                (slot.trim().to_string(), PathBuf::from(path.trim()))
            } else {
                let slot = if idx == 0 {
                    String::from("bios")
                } else {
                    format!("bios{idx}")
                };
                (slot, PathBuf::from(raw.trim()))
            }
        })
        .collect()
}

/// Collects optional MSX / multi-slot CLI media flags into `(slot_id, PathBuf)` pairs.
pub fn collect_extra_media_slots(
    cart_b: Option<&PathBuf>,
    floppy_a: Option<&PathBuf>,
    floppy_b: Option<&PathBuf>,
    cassette: Option<&PathBuf>,
) -> Vec<(u8, PathBuf)> {
    let mut slots = Vec::new();
    if let Some(p) = cart_b {
        slots.push((1, p.clone()));
    }
    if let Some(p) = floppy_a {
        slots.push((2, p.clone()));
    }
    if let Some(p) = floppy_b {
        slots.push((3, p.clone()));
    }
    if let Some(p) = cassette {
        slots.push((4, p.clone()));
    }
    slots
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_all_subcommands_cleanly() {
        let cli = Cli::try_parse_from([
            "wasmulator",
            "run",
            "--system",
            "nes",
            "--media",
            "game.nes",
            "--frames",
            "120",
            "--dump-frame",
            "out.png",
            "--dump-audio",
            "out.wav",
            "--dump-trace",
            "out.jsonl",
            "--cheats",
            "075A:8:09",
        ])
        .unwrap();
        assert!(matches!(cli.command, Command::Run(_)));

        let cli = Cli::try_parse_from([
            "wasmulator",
            "run",
            "--system",
            "msx",
            "--profile",
            "korean-msx2plus",
            "--region",
            "pal",
            "--bios",
            "cbios_main=main.rom",
            "--bios",
            "cbios_logo=logo.rom",
            "--cart-b",
            "scc.rom",
            "--floppy-a",
            "disk_a.dsk",
            "--floppy-b",
            "disk_b.dsk",
            "--cassette",
            "tape.cas",
            "--mapper",
            "ascii8",
            "--msx-audio",
            "--moonsound",
            "--frames",
            "60",
        ])
        .unwrap();
        let Command::Run(msx_run) = cli.command else {
            panic!("expected Run");
        };
        assert_eq!(msx_run.profile.as_deref(), Some("korean-msx2plus"));
        assert_eq!(msx_run.region.as_deref(), Some("pal"));
        assert_eq!(msx_run.mapper.as_deref(), Some("ascii8"));
        assert!(msx_run.msx_audio);
        assert!(msx_run.moonsound);
        assert!(msx_run.media.is_none());
        assert_eq!(msx_run.cart_b, Some(PathBuf::from("scc.rom")));
        assert_eq!(msx_run.floppy_a, Some(PathBuf::from("disk_a.dsk")));
        assert_eq!(msx_run.floppy_b, Some(PathBuf::from("disk_b.dsk")));
        assert_eq!(msx_run.cassette, Some(PathBuf::from("tape.cas")));

        let cli = Cli::try_parse_from([
            "wasmulator",
            "bench",
            "--system",
            "msx",
            "--profile",
            "msx2plus",
            "--region",
            "ntsc",
            "--bios",
            "cbios_main=cbios.rom",
            "--media",
            "msxdiag.rom",
            "--mapper",
            "konamiscc",
            "--msx-audio",
            "--moonsound",
            "--frames",
            "600",
            "--warmup",
            "60",
            "--json-out",
            "bench.json",
        ])
        .unwrap();
        let Command::Bench(msx_bench) = cli.command else {
            panic!("expected Bench");
        };
        assert_eq!(msx_bench.mapper.as_deref(), Some("konamiscc"));
        assert!(msx_bench.msx_audio);
        assert!(msx_bench.moonsound);

        let cli = Cli::try_parse_from([
            "wasmulator",
            "test-suite",
            "--manifest",
            "tests/suites/nes.toml",
            "--filter",
            "nestest",
        ])
        .unwrap();
        assert!(matches!(cli.command, Command::TestSuite(_)));

        let cli = Cli::try_parse_from([
            "wasmulator",
            "compare",
            "--mode",
            "frame",
            "--actual",
            "a.png",
            "--oracle",
            "b.png",
            "--tolerance",
            "min_psnr_db=40",
        ])
        .unwrap();
        assert!(matches!(cli.command, Command::Compare(_)));

        let cli =
            Cli::try_parse_from(["wasmulator", "movie", "export", "in.wmov", "out.jsonl"]).unwrap();
        assert!(matches!(cli.command, Command::Movie(_)));

        let cli = Cli::try_parse_from([
            "wasmulator",
            "debug",
            "--system",
            "msx",
            "--profile",
            "msx2",
            "--region",
            "ntsc",
            "--media",
            "game.rom",
            "--mapper",
            "linear",
            "--msx-audio",
            "--moonsound",
            "--gdb",
            "127.0.0.1:2345",
        ])
        .unwrap();
        let Command::Debug(msx_dbg) = cli.command else {
            panic!("expected Debug");
        };
        assert_eq!(msx_dbg.mapper.as_deref(), Some("linear"));
        assert!(msx_dbg.msx_audio);
        assert!(msx_dbg.moonsound);

        let cli = Cli::try_parse_from([
            "wasmulator",
            "tui",
            "--system",
            "msx",
            "--profile",
            "msx2plus",
            "--region",
            "ntsc",
            "--media",
            "game.rom",
            "--mapper",
            "gamemaster2",
            "--msx-audio",
            "--moonsound",
            "--graphics",
            "halfblock",
            "--mute",
        ])
        .unwrap();
        let Command::Tui(msx_tui) = cli.command else {
            panic!("expected Tui");
        };
        assert_eq!(msx_tui.mapper.as_deref(), Some("gamemaster2"));
        assert!(msx_tui.msx_audio);
        assert!(msx_tui.moonsound);
    }
}
