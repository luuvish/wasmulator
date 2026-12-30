// SPDX-License-Identifier: MIT
//! Error types for `wasmulator-native-engine`.

use std::fmt;

use wasmulator_core_api::{CoreError, StorageError};

/// Unified error returned by the shared native execution engine and OS storage layer.
#[derive(Debug)]
pub enum NativeEngineError {
    /// Underlying OS filesystem I/O error.
    Io(std::io::Error),
    /// Emulated system core error.
    Core(CoreError),
    /// Block storage error.
    Storage(StorageError),
    /// Requested system is not compiled into this build or unsupported.
    UnsupportedSystem(String),
    /// Media mounting or disc-sheet parsing failure.
    Media(String),
    /// Invalid engine configuration parameter.
    Config(String),
}

impl fmt::Display for NativeEngineError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(err) => write!(f, "native engine I/O error: {err}"),
            Self::Core(err) => write!(f, "core error: {err}"),
            Self::Storage(err) => write!(f, "storage error: {err}"),
            Self::UnsupportedSystem(msg) => write!(f, "unsupported system: {msg}"),
            Self::Media(msg) => write!(f, "media error: {msg}"),
            Self::Config(msg) => write!(f, "engine config error: {msg}"),
        }
    }
}

impl std::error::Error for NativeEngineError {}

impl From<std::io::Error> for NativeEngineError {
    fn from(err: std::io::Error) -> Self {
        Self::Io(err)
    }
}

impl From<CoreError> for NativeEngineError {
    fn from(err: CoreError) -> Self {
        Self::Core(err)
    }
}

impl From<StorageError> for NativeEngineError {
    fn from(err: StorageError) -> Self {
        Self::Storage(err)
    }
}
