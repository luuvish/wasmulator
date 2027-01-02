// SPDX-License-Identifier: MIT
//! Node.js `napi-rs` native addon bindings wrapping [`wasmulator_local_server`].
//!
//! # Safety Invariants
//!
//! `napi-rs` procedural macros generate `extern "C"` Node-API registration and
//! marshaling shims that interact with Node's `napi_env` / `napi_value` FFI ABI.
//! All business logic, server threading, and media jailing live inside safe Rust
//! in [`wasmulator_local_server`]; this crate maintains only thin FFI wrappers and
//! never performs raw guest-memory pointer arithmetic.

use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::Mutex;

use napi::bindgen_prelude::{Error as NapiError, Status};
use napi_derive::napi;
use wasmulator_local_server::{
    available_system_slugs, HostKind, LocalServerConfig, LocalServerHandle, ServerError,
    LOCAL_SERVER_PROTOCOL_VERSION,
};

/// Returns the `LocalServerProtocol` version exposed by this native addon.
#[must_use]
pub const fn local_server_protocol_version() -> u8 {
    LOCAL_SERVER_PROTOCOL_VERSION
}

/// Configuration options accepted by [`NativeServerHandle::start`] and [`start_server`].
#[napi(object)]
#[derive(Clone, Debug, Default)]
pub struct ServerOptions {
    /// Listening TCP port (`0` selects an OS-assigned ephemeral loopback port; default `17890`).
    pub port: Option<u16>,
    /// Bind `0.0.0.0` instead of strict `127.0.0.1` loopback (explicit opt-in; default `false`).
    pub allow_lan: Option<bool>,
    /// Optional jailed local ROM library directory (`--roms-dir`).
    pub roms_dir: Option<String>,
    /// Optional jailed local persistent saves directory (`--saves-dir`).
    pub saves_dir: Option<String>,
    /// Optional jailed local BYO firmware directory (`--firmware-dir`).
    pub firmware_dir: Option<String>,
    /// Optional jailed static `apps/web` bundle directory (`--serve-web`).
    pub serve_web_dir: Option<String>,
    /// Extra allowed browser `Origin` entries (`--allow-origin`).
    pub allow_origins: Option<Vec<String>>,
    /// Rewind ring buffer cap in MiB (`64..=512`; default `256`).
    pub rewind_cap_mb: Option<u32>,
    /// Prefer native Cranelift JIT when supported by the host CPU architecture.
    pub prefer_cranelift: Option<bool>,
}

fn non_empty_path(raw: Option<String>) -> Option<PathBuf> {
    raw.and_then(|s| {
        let trimmed = s.trim();
        if trimmed.is_empty() {
            None
        } else {
            Some(PathBuf::from(trimmed))
        }
    })
}

fn build_server_config(options: Option<ServerOptions>) -> LocalServerConfig {
    let mut cfg = LocalServerConfig {
        host_kind: HostKind::NapiNode,
        ..LocalServerConfig::default()
    };

    if let Some(opts) = options {
        if let Some(port) = opts.port {
            cfg.port = port;
        }
        if let Some(allow_lan) = opts.allow_lan {
            cfg.allow_lan = allow_lan;
        }
        cfg.roms_dir = non_empty_path(opts.roms_dir);
        cfg.saves_dir = non_empty_path(opts.saves_dir);
        cfg.firmware_dir = non_empty_path(opts.firmware_dir);
        cfg.serve_web_dir = non_empty_path(opts.serve_web_dir);
        if let Some(origins) = opts.allow_origins {
            cfg.allow_origins = origins
                .into_iter()
                .map(|o| o.trim().to_string())
                .filter(|o| !o.is_empty())
                .collect();
        }
        if let Some(rewind_cap_mb) = opts.rewind_cap_mb {
            cfg.rewind_cap_mb = rewind_cap_mb;
        }
        if let Some(prefer_cranelift) = opts.prefer_cranelift {
            cfg.prefer_cranelift = prefer_cranelift;
        }
    }

    // Always advertise `napi-node` for this native addon host.
    cfg.host_kind = HostKind::NapiNode;
    cfg
}

fn map_server_err(err: ServerError) -> NapiError {
    let status = match &err {
        ServerError::Config(_) | ServerError::Security(_) => Status::InvalidArg,
        _ => Status::GenericFailure,
    };
    NapiError::new(status, err.to_string())
}

fn format_pairing_url_with_base(base_url: &str, port: u16, token: &str) -> String {
    let fragment = format!("#server=127.0.0.1:{port}&token={token}");
    let clean = base_url.trim().split('#').next().unwrap_or("").trim();
    if clean.ends_with('/') {
        format!("{clean}{fragment}")
    } else if let Some((_, rest)) = clean.split_once("://") {
        if rest.contains('/') {
            format!("{clean}{fragment}")
        } else {
            format!("{clean}/{fragment}")
        }
    } else {
        format!("{clean}{fragment}")
    }
}

/// Live lifecycle handle for a Local Native Server hosted in Node.js via `napi-rs`.
#[napi]
pub struct NativeServerHandle {
    bound_addr: SocketAddr,
    inner: Mutex<LocalServerHandle>,
}

#[napi]
impl NativeServerHandle {
    /// Starts the Local Native Server WebSocket + optional `--serve-web` HTTP server.
    #[napi(factory)]
    pub fn start(options: Option<ServerOptions>) -> napi::Result<Self> {
        let cfg = build_server_config(options);
        let handle = LocalServerHandle::start(cfg).map_err(map_server_err)?;
        let bound_addr = handle.addr();
        Ok(Self {
            bound_addr,
            inner: Mutex::new(handle),
        })
    }

    /// Returns the bound `ip:port` socket address string (e.g. `127.0.0.1:17890`).
    #[napi]
    pub fn addr(&self) -> String {
        self.bound_addr.to_string()
    }

    /// Returns the bound TCP port number.
    #[napi]
    pub fn port(&self) -> u16 {
        self.bound_addr.port()
    }

    /// Returns the loopback WebSocket endpoint URL (`ws://127.0.0.1:<port>/ws`).
    #[napi]
    pub fn ws_url(&self) -> String {
        self.lock_inner().ws_url()
    }

    /// Returns the local HTTP SPA URL if `serveWebDir` is configured, or `null` otherwise.
    #[napi]
    pub fn web_url(&self) -> Option<String> {
        self.lock_inner().web_url()
    }

    /// Returns the currently active one-time 128-bit pairing token (or empty string if paired).
    #[napi]
    pub fn pairing_token(&self) -> String {
        self.lock_inner().pairing_token()
    }

    /// Returns a one-click pairing URL containing `#server=127.0.0.1:<port>&token=<tok>`.
    ///
    /// When `baseUrl` is supplied and non-empty, appends the fragment onto `baseUrl`; otherwise
    /// uses the server's default pairing URL (local `http://localhost:<port>/#...` when
    /// `serveWebDir` is active, or bare `#server=...`).
    #[napi]
    pub fn pairing_url(&self, base_url: Option<String>) -> String {
        let guard = self.lock_inner();
        if let Some(base) = base_url {
            let trimmed = base.trim();
            if !trimmed.is_empty() {
                return format_pairing_url_with_base(
                    trimmed,
                    self.bound_addr.port(),
                    &guard.pairing_token(),
                );
            }
        }
        guard.pairing_url()
    }

    /// Returns a JSON-serialized `LocalServerStatus` snapshot.
    #[napi]
    pub fn status_json(&self) -> String {
        let status = self.lock_inner().status();
        serde_json::to_string(&status).unwrap_or_else(|_| String::from("{}"))
    }

    /// Returns `true` while the server accept loop is running.
    #[napi]
    pub fn is_running(&self) -> bool {
        self.lock_inner().status().running
    }

    /// Invalidates all existing tokens and generates a fresh 128-bit one-time pairing token.
    #[napi]
    pub fn reset_pairing_token(&self) -> napi::Result<String> {
        let guard = self
            .inner
            .lock()
            .map_err(|_| NapiError::from_reason("local server mutex poisoned"))?;
        guard.reset_pairing_token().map_err(map_server_err)
    }

    /// Gracefully stops the listener and all active sessions (idempotent).
    #[napi]
    pub fn stop(&self) -> napi::Result<()> {
        let mut guard = self
            .inner
            .lock()
            .map_err(|_| NapiError::from_reason("local server mutex poisoned"))?;
        guard.stop();
        Ok(())
    }

    fn lock_inner(&self) -> std::sync::MutexGuard<'_, LocalServerHandle> {
        self.inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }
}

/// Returns the `LocalServerProtocol` wire version (`1`).
#[napi]
pub fn protocol_version() -> u8 {
    LOCAL_SERVER_PROTOCOL_VERSION
}

/// Returns the canonical list of system slugs compiled into this native server.
#[napi]
pub fn available_systems() -> Vec<String> {
    available_system_slugs()
}

/// Convenience factory that starts a [`NativeServerHandle`] with optional [`ServerOptions`].
#[napi]
pub fn start_server(options: Option<ServerOptions>) -> napi::Result<NativeServerHandle> {
    NativeServerHandle::start(options)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use wasmulator_local_server::{
        generate_token_128, LocalServerStatus, DEFAULT_REWIND_CAP_MB, DEFAULT_SERVER_PORT,
    };

    #[test]
    fn top_level_metadata_matches_local_server() {
        assert_eq!(protocol_version(), 1);
        assert_eq!(local_server_protocol_version(), 1);

        let systems = available_systems();
        assert_eq!(systems.len(), 31);
        assert!(systems.iter().any(|s| s == "nes"));
        assert!(systems.iter().any(|s| s == "nds"));
        assert!(systems.iter().any(|s| s == "psp"));
        assert!(systems.iter().any(|s| s == "n64"));
        assert!(systems.iter().any(|s| s == "dc"));
        assert!(systems.iter().any(|s| s == "saturn"));
        assert!(systems.iter().any(|s| s == "32x"));
        assert!(systems.iter().any(|s| s == "neogeo"));
        assert!(systems.iter().any(|s| s == "cps"));
        assert!(systems.iter().any(|s| s == "ws"));
        assert!(systems.iter().any(|s| s == "ngp"));
        assert!(systems.iter().any(|s| s == "vb"));
        assert!(systems.iter().any(|s| s == "dos"));
        assert!(systems.iter().any(|s| s == "fmtowns"));
        assert!(systems.iter().any(|s| s == "mcd"));
        assert!(systems.iter().any(|s| s == "c64"));
        assert!(systems.iter().any(|s| s == "amiga"));
        assert!(systems.iter().any(|s| s == "coleco"));
        assert!(systems.iter().any(|s| s == "atari"));
        assert!(systems.iter().any(|s| s == "lynx"));
    }

    #[test]
    fn build_server_config_applies_defaults_and_overrides() {
        let default_cfg = build_server_config(None);
        assert_eq!(default_cfg.port, DEFAULT_SERVER_PORT);
        assert!(!default_cfg.allow_lan);
        assert_eq!(default_cfg.host_kind, HostKind::NapiNode);
        assert_eq!(default_cfg.rewind_cap_mb, DEFAULT_REWIND_CAP_MB);
        assert!(default_cfg.roms_dir.is_none());
        assert!(default_cfg.serve_web_dir.is_none());

        let custom_cfg = build_server_config(Some(ServerOptions {
            port: Some(0),
            allow_lan: Some(true),
            roms_dir: Some(String::from("  ")),
            saves_dir: Some(String::from("saves")),
            firmware_dir: None,
            serve_web_dir: Some(String::from("web")),
            allow_origins: Some(vec![
                String::from("https://play.wasmulator.test"),
                String::from("  "),
            ]),
            rewind_cap_mb: Some(128),
            prefer_cranelift: Some(false),
        }));
        assert_eq!(custom_cfg.port, 0);
        assert!(custom_cfg.allow_lan);
        assert_eq!(custom_cfg.host_kind, HostKind::NapiNode);
        assert!(custom_cfg.roms_dir.is_none());
        assert_eq!(custom_cfg.saves_dir, Some(PathBuf::from("saves")));
        assert_eq!(custom_cfg.serve_web_dir, Some(PathBuf::from("web")));
        assert_eq!(
            custom_cfg.allow_origins,
            vec![String::from("https://play.wasmulator.test")]
        );
        assert_eq!(custom_cfg.rewind_cap_mb, 128);
        assert!(!custom_cfg.prefer_cranelift);
    }

    #[test]
    fn native_server_handle_lifecycle_status_pairing_and_idempotent_stop() {
        let tmp = std::env::temp_dir().join(format!(
            "wasmulator_napi_unit_{}_{}",
            std::process::id(),
            generate_token_128().unwrap()
        ));
        let web_dir = tmp.join("web");
        fs::create_dir_all(&web_dir).unwrap();
        fs::write(web_dir.join("index.html"), b"<!doctype html><p>ok</p>").unwrap();

        let handle = start_server(Some(ServerOptions {
            port: Some(0),
            allow_lan: Some(false),
            serve_web_dir: Some(web_dir.to_string_lossy().into_owned()),
            rewind_cap_mb: Some(192),
            prefer_cranelift: Some(true),
            ..Default::default()
        }))
        .expect("start_server should bind ephemeral loopback port");

        assert!(handle.is_running());
        let port = handle.port();
        assert!(port > 0);
        assert_eq!(handle.addr(), format!("127.0.0.1:{port}"));
        assert_eq!(handle.ws_url(), format!("ws://127.0.0.1:{port}/ws"));
        assert_eq!(
            handle.web_url().as_deref(),
            Some(format!("http://localhost:{port}").as_str())
        );

        let token = handle.pairing_token();
        assert_eq!(token.len(), 22);
        assert_eq!(
            handle.pairing_url(None),
            format!("http://localhost:{port}/#server=127.0.0.1:{port}&token={token}")
        );
        assert_eq!(
            handle.pairing_url(Some(String::from("https://wasmulator.github.io"))),
            format!("https://wasmulator.github.io/#server=127.0.0.1:{port}&token={token}")
        );
        assert_eq!(
            handle.pairing_url(Some(String::from("https://wasmulator.github.io/app/"))),
            format!("https://wasmulator.github.io/app/#server=127.0.0.1:{port}&token={token}")
        );

        let status: LocalServerStatus =
            serde_json::from_str(&handle.status_json()).expect("valid status JSON");
        assert!(status.running);
        assert_eq!(status.port, port);
        assert_eq!(status.host_kind, HostKind::NapiNode);
        assert!(status.serve_web);
        assert!(!status.allow_lan);

        let new_token = handle.reset_pairing_token().expect("reset token");
        assert_ne!(new_token, token);
        assert_eq!(handle.pairing_token(), new_token);

        handle.stop().expect("first stop succeeds");
        assert!(!handle.is_running());
        let stopped_status: LocalServerStatus =
            serde_json::from_str(&handle.status_json()).expect("valid stopped status JSON");
        assert!(!stopped_status.running);

        // Second stop is idempotent.
        handle.stop().expect("second stop is idempotent");

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn start_server_rejects_missing_jailed_directory() {
        let missing = std::env::temp_dir().join(format!(
            "wasmulator_napi_missing_{}_{}",
            std::process::id(),
            generate_token_128().unwrap()
        ));
        let err = start_server(Some(ServerOptions {
            port: Some(0),
            roms_dir: Some(missing.to_string_lossy().into_owned()),
            ..Default::default()
        }))
        .err()
        .expect("missing roms_dir must return an error");
        assert!(
            err.reason.contains("jailed") || err.reason.contains("canonicalize"),
            "unexpected error reason: {}",
            err.reason
        );
    }
}
