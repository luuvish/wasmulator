// SPDX-License-Identifier: MIT
//! Native `wasmulator` CLI and Full Terminal TUI entry point.

use std::process::ExitCode;

use clap::Parser;
use wasmulator_cli::cli::Cli;
use wasmulator_cli::factory::DefaultMachineFactory;

fn main() -> ExitCode {
    let cli = Cli::parse();
    let factory = DefaultMachineFactory;
    match wasmulator_cli::dispatch(cli, &factory) {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("error: {err}");
            ExitCode::FAILURE
        }
    }
}
