// SPDX-License-Identifier: MIT
//! Unified error types for `wasmulator-local-server`.

use std::fmt;

use wasmulator_core_api::{CoreError, StorageError};
use wasmulator_native_engine::NativeEngineError;
use wasmulator_renderer_wgpu::RendererError;
use wasmulator_runtime::RewindError;

/// Unified error returned by Local Native Server subsystems.
#[derive(Debug)]
pub enum ServerError {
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
    /// Native execution engine error.
    Engine(NativeEngineError),
    /// Rewind subsystem error.
    Rewind(RewindError),
    /// Host GPU / `wgpu` rendering error.
    Renderer(String),
    /// Video encoder error.
    VideoEncode(String),
    /// Session or control command execution error.
    Session(String),
}

impl fmt::Display for ServerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Config(msg) => write!(f, "server config error: {msg}"),
            Self::Protocol(msg) => write!(f, "server protocol error: {msg}"),
            Self::Security(msg) => write!(f, "server security error: {msg}"),
            Self::Io(err) => write!(f, "server I/O error: {err}"),
            Self::Core(err) => write!(f, "core error: {err}"),
            Self::Storage(err) => write!(f, "storage error: {err}"),
            Self::Engine(err) => write!(f, "engine error: {err}"),
            Self::Rewind(err) => write!(f, "rewind error: {err}"),
            Self::Renderer(msg) => write!(f, "renderer error: {msg}"),
            Self::VideoEncode(msg) => write!(f, "video encode error: {msg}"),
            Self::Session(msg) => write!(f, "session error: {msg}"),
        }
    }
}

impl std::error::Error for ServerError {}

impl From<std::io::Error> for ServerError {
    fn from(err: std::io::Error) -> Self {
        Self::Io(err)
    }
}

impl From<CoreError> for ServerError {
    fn from(err: CoreError) -> Self {
        Self::Core(err)
    }
}

impl From<StorageError> for ServerError {
    fn from(err: StorageError) -> Self {
        Self::Storage(err)
    }
}

impl From<NativeEngineError> for ServerError {
    fn from(err: NativeEngineError) -> Self {
        Self::Engine(err)
    }
}

impl From<RendererError> for ServerError {
    fn from(err: RendererError) -> Self {
        Self::Renderer(err.to_string())
    }
}

impl From<RewindError> for ServerError {
    fn from(err: RewindError) -> Self {
        Self::Rewind(err)
    }
}

impl From<serde_json::Error> for ServerError {
    fn from(err: serde_json::Error) -> Self {
        Self::Protocol(format!("JSON codec error: {err}"))
    }
}
