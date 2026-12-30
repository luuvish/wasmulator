// SPDX-License-Identifier: MIT
//! Library entry point for `wasmulator-cli`, exposing headless batch execution,
//! verification test-suite runner, benchmark harness, black-box oracle comparator,
//! `.wmov` converter, GDB Remote Serial Protocol stub, and Full Terminal TUI.

pub mod bench;
pub mod bridge_cmd;
pub mod cli;
pub mod compare;
pub mod error;
pub mod factory;
pub mod gdb;
pub mod media_io;
pub mod mock;
pub mod movie_cmd;
pub mod run;
pub mod test_suite;
pub mod tui;

use crate::cli::{Cli, Command};
use crate::error::CliError;
use crate::factory::MachineFactory;

/// Executes a parsed [`Cli`] command using the provided [`MachineFactory`].
pub fn dispatch(cli: Cli, factory: &dyn MachineFactory) -> Result<(), CliError> {
    match cli.command {
        Command::Run(args) => {
            let report = run::execute_run(&args, factory)?;
            let hash_str = report
                .final_frame_hash
                .map(|h| format!("{h:016x}"))
                .unwrap_or_else(|| String::from("none"));
            let gpu_suffix = report
                .final_gpu_hash
                .map(|h| {
                    format!(
                        " gpu_xxhash64={h:016x} gpu_bytes={}",
                        report.gpu_command_bytes
                    )
                })
                .unwrap_or_default();
            println!(
                "RUN [{}]: frames={} cycles={} instrs={} frame_xxhash64={}{gpu_suffix} audio_frames={} trace_lines={}",
                report.system,
                report.frames_executed,
                report.total_cycles,
                report.total_instructions,
                hash_str,
                report.audio_frames_captured,
                report.trace_records_written
            );
            Ok(())
        }
        Command::TestSuite(args) => {
            let report = test_suite::execute_test_suite(&args, factory)?;
            for o in &report.outcomes {
                let status = match (o.required, o.passed) {
                    (true, true) => "PASS",
                    (true, false) => "FAIL",
                    (false, true) => "PASS (opt)",
                    (false, false) => "FAIL (opt)",
                };
                println!(
                    "[{status:<10}] {:<36} ({:6.1} ms) {}",
                    o.name, o.duration_ms, o.detail
                );
            }
            println!(
                "SUITE [{}]: required {}/{} passed, optional {}/{} passed",
                report.system,
                report.passed_required,
                report.passed_required + report.failed_required,
                report.passed_optional,
                report.passed_optional + report.failed_optional
            );
            if report.all_required_passed() {
                Ok(())
            } else {
                Err(CliError::TestSuiteFailed(format!(
                    "{} required test case(s) failed",
                    report.failed_required
                )))
            }
        }
        Command::Bench(args) => {
            let report = bench::execute_bench(&args, factory)?;
            println!(
                "BENCH [{}]: {:.2} FPS ({:.2}x realtime) | avg={:.4} ms p95={:.4} ms p99={:.4} ms | frames={} hash={}",
                report.system,
                report.fps,
                report.realtime_multiplier,
                report.avg_frame_ms,
                report.p95_frame_ms,
                report.p99_frame_ms,
                report.frames,
                report.final_frame_hash
            );
            Ok(())
        }
        Command::Compare(args) => {
            let summary = compare::execute_compare(&args)?;
            println!("{summary}");
            Ok(())
        }
        Command::Movie(args) => {
            let summary = movie_cmd::execute_movie(&args)?;
            println!(
                "MOVIE [{:?}]: system={} frames={} runs={} init_state={} bytes={}",
                summary.action,
                summary.system,
                summary.total_frames,
                summary.rle_runs,
                summary.has_initial_state,
                summary.output_bytes
            );
            Ok(())
        }
        Command::Debug(args) => gdb::execute_debug(&args, factory),
        Command::Tui(args) => tui::execute_tui(&args, factory),
        Command::Bridge(args) => bridge_cmd::execute_bridge(&args),
    }
}
