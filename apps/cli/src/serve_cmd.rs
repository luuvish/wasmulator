// SPDX-License-Identifier: MIT
//! Host #1: Pure-Rust single-binary Local Native Server (`wasmulator serve`).
//!
//! Wraps [`wasmulator_local_server::LocalServerHandle`] directly inside the native
//! `wasmulator` binary with zero Node.js dependency and zero FFI overhead, enforcing:
//! - Strict `127.0.0.1:<port>` loopback binding by default (prominent warning on `--allow-lan`)
//! - 128-bit single-use pairing token & copyable pairing URL (`#server=127.0.0.1:<port>&token=<tok>`)
//! - Optional `--serve-web [DIR]` static SPA hosting with COOP/COEP headers for Safari
//! - Optional `--print-ready-json` single-line machine-readable readiness output
//! - Graceful Ctrl-C (`SIGINT`) / `SIGTERM` shutdown calling `handle.stop()`.

#[cfg(not(feature = "server"))]
use crate::cli::ServeArgs;
#[cfg(not(feature = "server"))]
use crate::error::CliError;

#[cfg(feature = "server")]
mod enabled {
    use std::io::{self, Write};
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::Arc;
    use std::thread;
    use std::time::Duration;

    use serde::{Deserialize, Serialize};
    use wasmulator_local_server::{
        HostKind, LocalServerConfig, LocalServerHandle, DEFAULT_REWIND_CAP_MB, DEFAULT_SERVER_PORT,
        LOCAL_SERVER_PROTOCOL_VERSION, MAX_REWIND_CAP_MB, MIN_REWIND_CAP_MB,
    };

    use crate::cli::{
        ServeArgs, DEFAULT_SERVER_PORT as CLI_DEFAULT_PORT,
        DEFAULT_SERVER_REWIND_MB as CLI_DEFAULT_REWIND, MAX_SERVER_REWIND_MB as CLI_MAX_REWIND,
        MIN_SERVER_REWIND_MB as CLI_MIN_REWIND,
    };
    use crate::error::CliError;

    const _: () = {
        assert!(CLI_DEFAULT_PORT == DEFAULT_SERVER_PORT);
        assert!(CLI_DEFAULT_REWIND == DEFAULT_REWIND_CAP_MB);
        assert!(CLI_MIN_REWIND == MIN_REWIND_CAP_MB);
        assert!(CLI_MAX_REWIND == MAX_REWIND_CAP_MB);
    };

    /// Single-line machine-readable readiness event emitted to stdout when `--print-ready-json`
    /// is passed to `wasmulator serve`.
    #[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
    pub struct ServerReadyEvent {
        pub event: String,
        pub addr: String,
        pub port: u16,
        pub token: String,
        #[serde(rename = "wsUrl")]
        pub ws_url: String,
        #[serde(rename = "pairingUrl")]
        pub pairing_url: String,
        #[serde(rename = "hostKind")]
        pub host_kind: String,
        #[serde(rename = "gpuBackend")]
        pub gpu_backend: String,
        #[serde(rename = "jitBackend")]
        pub jit_backend: String,
        #[serde(rename = "webUrl", skip_serializing_if = "Option::is_none")]
        pub web_url: Option<String>,
        #[serde(rename = "rewindCapMb")]
        pub rewind_cap_mb: u32,
        #[serde(rename = "allowLan")]
        pub allow_lan: bool,
        #[serde(rename = "serveWeb")]
        pub serve_web: bool,
        #[serde(rename = "protocolVersion")]
        pub protocol_version: u8,
    }

    impl ServerReadyEvent {
        /// Builds the canonical readiness payload from a live [`LocalServerHandle`].
        pub fn from_handle(handle: &LocalServerHandle, rewind_cap_mb: u32) -> Self {
            let status = handle.status();
            Self {
                event: String::from("ready"),
                addr: status.addr,
                port: status.port,
                token: handle.pairing_token(),
                ws_url: handle.ws_url(),
                pairing_url: handle.pairing_url(),
                host_kind: status.host_kind.as_str().to_string(),
                gpu_backend: status.gpu_backend.as_str().to_string(),
                jit_backend: status.jit_backend.as_str().to_string(),
                web_url: handle.web_url(),
                rewind_cap_mb,
                allow_lan: status.allow_lan,
                serve_web: status.serve_web,
                protocol_version: LOCAL_SERVER_PROTOCOL_VERSION,
            }
        }
    }

    /// Converts parsed CLI [`ServeArgs`] into a [`LocalServerConfig`].
    #[must_use]
    pub fn build_server_config(args: &ServeArgs) -> LocalServerConfig {
        let default_cfg = LocalServerConfig::default();
        let rewind_cap_mb = args.rewind_mb.clamp(MIN_REWIND_CAP_MB, MAX_REWIND_CAP_MB);
        LocalServerConfig {
            port: args.port,
            allow_lan: args.allow_lan,
            host_kind: HostKind::RustCli,
            roms_dir: args.roms_dir.clone(),
            saves_dir: args.saves_dir.clone(),
            firmware_dir: args.firmware_dir.clone(),
            serve_web_dir: args.serve_web.clone(),
            allow_origins: args.allow_origin.clone(),
            rewind_cap_mb,
            prefer_cranelift: !args.no_native_jit && default_cfg.prefer_cranelift,
        }
    }

    /// Formats the prominent terminal security warning printed when `--allow-lan` is enabled.
    #[must_use]
    pub fn format_lan_warning(addr: &str) -> String {
        format!(
            "========================================================================\n\
             WARNING: --allow-lan ENABLED (listening on {addr})\n\
             The Local Native Server is exposed on ALL network interfaces (LAN/Wi-Fi).\n\
             WebSocket traffic (ws://) is UNENCRYPTED; use only on trusted networks!\n\
             ========================================================================"
        )
    }

    /// Formats the human-readable startup banner for `wasmulator serve`.
    #[must_use]
    pub fn format_startup_banner(args: &ServeArgs, ready: &ServerReadyEvent) -> String {
        let mut lines = Vec::with_capacity(14);
        lines.push(format!(
            "wasmulator Local Native Server (LocalServerProtocol v{}, host={})",
            ready.protocol_version, ready.host_kind
        ));
        let bind_scope = if ready.allow_lan {
            "ALL INTERFACES (LAN)"
        } else {
            "loopback only"
        };
        lines.push(format!("  Bind address : {} ({bind_scope})", ready.addr));
        lines.push(format!("  WebSocket    : {}", ready.ws_url));
        if let Some(ref web_url) = ready.web_url {
            let dir_note = args
                .serve_web
                .as_ref()
                .map(|p| format!(" (serving {})", p.display()))
                .unwrap_or_default();
            lines.push(format!("  Web UI       : {web_url}/{dir_note}"));
        }
        lines.push(format!("  GPU backend  : {}", ready.gpu_backend));
        lines.push(format!("  JIT backend  : {}", ready.jit_backend));
        lines.push(format!("  Rewind cap   : {} MiB", ready.rewind_cap_mb));
        if let Some(ref dir) = args.roms_dir {
            lines.push(format!("  ROMs dir     : {}", dir.display()));
        }
        if let Some(ref dir) = args.saves_dir {
            lines.push(format!("  Saves dir    : {}", dir.display()));
        }
        if let Some(ref dir) = args.firmware_dir {
            lines.push(format!("  Firmware dir : {}", dir.display()));
        }
        if !args.allow_origin.is_empty() {
            lines.push(format!("  Extra origins: {}", args.allow_origin.join(", ")));
        }
        lines.push(format!("  Pairing token: {}", ready.token));
        lines.push(format!("  Pairing URL  : {}", ready.pairing_url));
        lines.push(String::from("Press Ctrl-C to stop."));
        lines.join("\n")
    }

    /// Executes `wasmulator serve` and blocks until Ctrl-C (`SIGINT`) or `SIGTERM`.
    pub fn execute_serve(args: &ServeArgs) -> Result<(), CliError> {
        let shutdown = Arc::new(AtomicBool::new(false));
        #[cfg(unix)]
        {
            signal_hook::flag::register(signal_hook::consts::SIGINT, Arc::clone(&shutdown))?;
            signal_hook::flag::register(signal_hook::consts::SIGTERM, Arc::clone(&shutdown))?;
        }
        execute_serve_with_shutdown(args, shutdown)
    }

    /// Starts the local server and runs until `shutdown` becomes `true`, then stops cleanly.
    pub fn execute_serve_with_shutdown(
        args: &ServeArgs,
        shutdown: Arc<AtomicBool>,
    ) -> Result<(), CliError> {
        let config = build_server_config(args);
        let rewind_cap_mb = config.rewind_cap_mb;
        let mut handle = LocalServerHandle::start(config)?;
        let ready = ServerReadyEvent::from_handle(&handle, rewind_cap_mb);

        let mut stdout = io::stdout().lock();
        let mut stderr = io::stderr().lock();

        if args.allow_lan {
            writeln!(stderr, "{}", format_lan_warning(&ready.addr))?;
            stderr.flush()?;
        }

        let banner = format_startup_banner(args, &ready);
        if args.print_ready_json {
            let ready_line = serde_json::to_string(&ready)?;
            writeln!(stdout, "{ready_line}")?;
            stdout.flush()?;
            writeln!(stderr, "{banner}")?;
            stderr.flush()?;
        } else {
            writeln!(stdout, "{banner}")?;
            stdout.flush()?;
        }
        drop(stdout);
        drop(stderr);

        while !shutdown.load(Ordering::Acquire) {
            thread::sleep(Duration::from_millis(25));
        }

        handle.stop();
        let mut stderr = io::stderr().lock();
        let _ = writeln!(stderr, "wasmulator serve stopped cleanly.");
        let _ = stderr.flush();
        Ok(())
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use std::path::PathBuf;

        #[test]
        fn build_server_config_maps_all_cli_flags() {
            let args = ServeArgs {
                port: 0,
                roms_dir: Some(PathBuf::from("/tmp/roms")),
                saves_dir: Some(PathBuf::from("/tmp/saves")),
                firmware_dir: Some(PathBuf::from("/tmp/fw")),
                serve_web: Some(PathBuf::from("apps/web/dist")),
                allow_origin: vec![String::from("https://play.example")],
                allow_lan: true,
                rewind_mb: 384,
                no_native_jit: true,
                print_ready_json: true,
            };
            let cfg = build_server_config(&args);
            assert_eq!(cfg.port, 0);
            assert!(cfg.allow_lan);
            assert_eq!(cfg.host_kind, HostKind::RustCli);
            assert_eq!(cfg.roms_dir, Some(PathBuf::from("/tmp/roms")));
            assert_eq!(cfg.saves_dir, Some(PathBuf::from("/tmp/saves")));
            assert_eq!(cfg.firmware_dir, Some(PathBuf::from("/tmp/fw")));
            assert_eq!(cfg.serve_web_dir, Some(PathBuf::from("apps/web/dist")));
            assert_eq!(
                cfg.allow_origins,
                vec![String::from("https://play.example")]
            );
            assert_eq!(cfg.rewind_cap_mb, 384);
            assert!(!cfg.prefer_cranelift);
        }

        #[test]
        fn ready_event_and_banner_contain_expected_fields() {
            let args = ServeArgs {
                port: 0,
                allow_lan: false,
                rewind_mb: 256,
                ..Default::default()
            };
            let mut handle = LocalServerHandle::start(build_server_config(&args)).unwrap();
            let ready = ServerReadyEvent::from_handle(&handle, 256);

            let json: serde_json::Value =
                serde_json::from_str(&serde_json::to_string(&ready).unwrap()).unwrap();
            assert_eq!(json["event"], "ready");
            assert_eq!(json["hostKind"], "rust-cli");
            assert!(json["port"].as_u64().unwrap() > 0);
            assert_eq!(
                json["addr"].as_str().unwrap(),
                format!("127.0.0.1:{}", ready.port)
            );
            assert_eq!(
                json["wsUrl"].as_str().unwrap(),
                format!("ws://127.0.0.1:{}/ws", ready.port)
            );
            assert!(json["token"].as_str().unwrap().len() >= 22);
            assert!(json["pairingUrl"]
                .as_str()
                .unwrap()
                .starts_with(&format!("#server=127.0.0.1:{}&token=", ready.port)));
            assert!(json["gpuBackend"].as_str().is_some());
            assert!(json["jitBackend"].as_str().is_some());

            let banner = format_startup_banner(&args, &ready);
            assert!(banner.contains(&ready.addr));
            assert!(banner.contains(&ready.gpu_backend));
            assert!(banner.contains(&ready.jit_backend));
            assert!(banner.contains(&ready.token));
            assert!(banner.contains(&ready.pairing_url));

            let warn = format_lan_warning("0.0.0.0:17890");
            assert!(warn.contains("WARNING: --allow-lan ENABLED"));
            assert!(warn.contains("0.0.0.0:17890"));

            handle.stop();
        }

        #[test]
        fn execute_serve_with_shutdown_starts_and_stops_cleanly() {
            let shutdown = Arc::new(AtomicBool::new(false));
            let stopper = Arc::clone(&shutdown);
            let t = thread::spawn(move || {
                thread::sleep(Duration::from_millis(80));
                stopper.store(true, Ordering::Release);
            });
            let args = ServeArgs {
                port: 0,
                print_ready_json: true,
                ..Default::default()
            };
            execute_serve_with_shutdown(&args, shutdown).unwrap();
            t.join().unwrap();
        }
    }
}

#[cfg(feature = "server")]
pub use enabled::{
    build_server_config, execute_serve, execute_serve_with_shutdown, format_lan_warning,
    format_startup_banner, ServerReadyEvent,
};

/// Executes `wasmulator serve` when compiled without the `server` feature.
#[cfg(not(feature = "server"))]
pub fn execute_serve(_args: &ServeArgs) -> Result<(), CliError> {
    Err(CliError::Server(String::from(
        "Local Native Server is not enabled in this CLI build (recompile with `--features server`)",
    )))
}
