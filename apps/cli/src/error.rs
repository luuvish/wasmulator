// SPDX-License-Identifier: MIT
//! Unified error types for `wasmulator-cli`.

use std::fmt;

use wasmulator_core_api::{CheatDecodeError, CoreError, SaveStateError, StorageError};
use wasmulator_runtime::{MovieError, RewindError};

/// Unified error type returned by CLI subcommands and library helpers.
#[derive(Debug)]
pub enum CliError {
    Io(std::io::Error),
    Core(CoreError),
    Storage(StorageError),
    SaveState(SaveStateError),
    Movie(MovieError),
    Rewind(RewindError),
    Cheat(CheatDecodeError),
    Json(serde_json::Error),
    Toml(toml::de::Error),
    InvalidArgument(String),
    UnsupportedSystem(String),
    MediaCodec(String),
    ComparisonFailed(String),
    TestSuiteFailed(String),
    Gdb(String),
    Tui(String),
    Server(String),
}

impl fmt::Display for CliError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(err) => write!(f, "I/O error: {err}"),
            Self::Core(err) => write!(f, "core error: {err}"),
            Self::Storage(err) => write!(f, "storage error: {err}"),
            Self::SaveState(err) => write!(f, "savestate error: {err}"),
            Self::Movie(err) => write!(f, "movie error: {err}"),
            Self::Rewind(err) => write!(f, "rewind error: {err}"),
            Self::Cheat(err) => write!(f, "cheat decode error: {err}"),
            Self::Json(err) => write!(f, "JSON error: {err}"),
            Self::Toml(err) => write!(f, "TOML parse error: {err}"),
            Self::InvalidArgument(msg) => write!(f, "invalid argument: {msg}"),
            Self::UnsupportedSystem(msg) => write!(f, "unsupported system: {msg}"),
            Self::MediaCodec(msg) => write!(f, "media codec error: {msg}"),
            Self::ComparisonFailed(msg) => write!(f, "comparison failed: {msg}"),
            Self::TestSuiteFailed(msg) => write!(f, "test suite failed: {msg}"),
            Self::Gdb(msg) => write!(f, "GDB RSP error: {msg}"),
            Self::Tui(msg) => write!(f, "TUI error: {msg}"),
            Self::Server(msg) => write!(f, "server error: {msg}"),
        }
    }
}

impl std::error::Error for CliError {}

impl From<std::io::Error> for CliError {
    fn from(err: std::io::Error) -> Self {
        Self::Io(err)
    }
}

impl From<CoreError> for CliError {
    fn from(err: CoreError) -> Self {
        Self::Core(err)
    }
}

impl From<StorageError> for CliError {
    fn from(err: StorageError) -> Self {
        Self::Storage(err)
    }
}

impl From<SaveStateError> for CliError {
    fn from(err: SaveStateError) -> Self {
        Self::SaveState(err)
    }
}

impl From<MovieError> for CliError {
    fn from(err: MovieError) -> Self {
        Self::Movie(err)
    }
}

impl From<RewindError> for CliError {
    fn from(err: RewindError) -> Self {
        Self::Rewind(err)
    }
}

impl From<CheatDecodeError> for CliError {
    fn from(err: CheatDecodeError) -> Self {
        Self::Cheat(err)
    }
}

impl From<serde_json::Error> for CliError {
    fn from(err: serde_json::Error) -> Self {
        Self::Json(err)
    }
}

impl From<toml::de::Error> for CliError {
    fn from(err: toml::de::Error) -> Self {
        Self::Toml(err)
    }
}

impl From<wasmulator_native_engine::NativeEngineError> for CliError {
    fn from(err: wasmulator_native_engine::NativeEngineError) -> Self {
        match err {
            wasmulator_native_engine::NativeEngineError::Io(e) => Self::Io(e),
            wasmulator_native_engine::NativeEngineError::Core(e) => Self::Core(e),
            wasmulator_native_engine::NativeEngineError::Storage(e) => Self::Storage(e),
            wasmulator_native_engine::NativeEngineError::UnsupportedSystem(m) => {
                Self::UnsupportedSystem(m)
            }
            other => Self::InvalidArgument(other.to_string()),
        }
    }
}

#[cfg(feature = "server")]
impl From<wasmulator_local_server::ServerError> for CliError {
    fn from(err: wasmulator_local_server::ServerError) -> Self {
        Self::Server(err.to_string())
    }
}
