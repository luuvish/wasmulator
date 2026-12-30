// SPDX-License-Identifier: MIT
//! Unified error types for `wasmulator-bridge-core`.

use std::fmt;

use wasmulator_core_api::{CoreError, StorageError};
use wasmulator_runtime_common::RewindError;

/// Unified error returned by Local Native Bridge subsystems.
#[derive(Debug)]
pub enum BridgeError {
    /// Invalid configuration parameter.
    Config(String),
    /// Wire framing or codec validation failure.
    Protocol(String),
    /// Authentication, Host/Origin validation, or directory jail violation.
    Security(String),
    /// Underlying I/O error (sockets, filesystem).
    Io(std::io::Error),
    /// Emulated machine or core-api error.
    Core(CoreError),
    /// Block storage error.
    Storage(StorageError),
    /// Rewind subsystem error.
    Rewind(RewindError),
    /// Host GPU / `wgpu` rendering error.
    Renderer(String),
    /// Video encoder error.
    VideoEncode(String),
    /// Session or control command execution error.
    Session(String),
}

impl fmt::Display for BridgeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Config(msg) => write!(f, "bridge config error: {msg}"),
            Self::Protocol(msg) => write!(f, "bridge protocol error: {msg}"),
            Self::Security(msg) => write!(f, "bridge security error: {msg}"),
            Self::Io(err) => write!(f, "bridge I/O error: {err}"),
            Self::Core(err) => write!(f, "core error: {err}"),
            Self::Storage(err) => write!(f, "storage error: {err}"),
            Self::Rewind(err) => write!(f, "rewind error: {err}"),
            Self::Renderer(msg) => write!(f, "renderer error: {msg}"),
            Self::VideoEncode(msg) => write!(f, "video encode error: {msg}"),
            Self::Session(msg) => write!(f, "session error: {msg}"),
        }
    }
}

impl std::error::Error for BridgeError {}

impl From<std::io::Error> for BridgeError {
    fn from(err: std::io::Error) -> Self {
        Self::Io(err)
    }
}

impl From<CoreError> for BridgeError {
    fn from(err: CoreError) -> Self {
        Self::Core(err)
    }
}

impl From<StorageError> for BridgeError {
    fn from(err: StorageError) -> Self {
        Self::Storage(err)
    }
}

impl From<RewindError> for BridgeError {
    fn from(err: RewindError) -> Self {
        Self::Rewind(err)
    }
}

impl From<serde_json::Error> for BridgeError {
    fn from(err: serde_json::Error) -> Self {
        Self::Protocol(format!("JSON codec error: {err}"))
    }
}
