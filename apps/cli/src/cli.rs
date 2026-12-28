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

    /// Path to primary ROM / disc / cartridge image.
    #[arg(long)]
    pub media: PathBuf,

    /// Optional path to user-supplied BIOS / firmware image (repeatable, `path` or `slot=path`).
    #[arg(long)]
    pub bios: Vec<String>,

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

    /// Path to benchmark ROM / media image.
    #[arg(long)]
    pub media: PathBuf,

    /// Optional path to user-supplied BIOS / firmware image.
    #[arg(long)]
    pub bios: Vec<String>,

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

    /// Path to ROM / media image.
    #[arg(long)]
    pub media: PathBuf,

    /// Optional path to user-supplied BIOS / firmware image.
    #[arg(long)]
    pub bios: Vec<String>,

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

    /// Path to ROM / media image.
    #[arg(long)]
    pub media: PathBuf,

    /// Optional path to user-supplied BIOS / firmware image.
    #[arg(long)]
    pub bios: Vec<String>,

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
            "bench",
            "--system",
            "nes",
            "--media",
            "nestest.nes",
            "--frames",
            "1200",
            "--warmup",
            "120",
            "--json-out",
            "bench.json",
        ])
        .unwrap();
        assert!(matches!(cli.command, Command::Bench(_)));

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
            "nes",
            "--media",
            "game.nes",
            "--gdb",
            "127.0.0.1:2345",
        ])
        .unwrap();
        assert!(matches!(cli.command, Command::Debug(_)));

        let cli = Cli::try_parse_from([
            "wasmulator",
            "tui",
            "--system",
            "nes",
            "--media",
            "game.nes",
            "--graphics",
            "halfblock",
            "--mute",
        ])
        .unwrap();
        assert!(matches!(cli.command, Command::Tui(_)));
    }
}
