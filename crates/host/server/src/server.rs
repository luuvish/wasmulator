// SPDX-License-Identifier: MIT
//! Clean-room RFC 6455 WebSocket + `--serve-web` static HTTP server on pure `std::net`.
//!
//! Shared identically by both official Local Native Server hosts:
//! - `apps/cli` (`wasmulator serve [--serve-web]`)
//! - `crates/host/server-napi` (`@wasmulator/server`)
//!
//! Enforces strict defense-in-depth by default:
//! - Binds strictly to `127.0.0.1:<port>` (ephemeral `port = 0` supported; `0.0.0.0` requires
//!   explicit `allow_lan = true`).
//! - Validates `Host` header against DNS rebinding (`403 Forbidden`).
//! - Validates `Origin` allowlist on WebSocket upgrade against CSWSH (`403 Forbidden`).
//! - Serves static SPA assets from a canonicalized [`JailedDir`] with `COOP`/`COEP` headers.
//! - Uses split TCP reader + shared writer threads with [`BlockReadBroker`] so browser
//!   drag-and-drop `BlockReadReq` / `BlockReadResp` calls never deadlock emulation.

use std::collections::HashMap;
use std::fs;
use std::io::{Read, Write};
use std::net::{IpAddr, Ipv4Addr, SocketAddr, TcpListener, TcpStream};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering};
use std::sync::{mpsc, Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::Duration;

use base64::engine::general_purpose::STANDARD as BASE64_STD;
use base64::Engine;
use serde::{Deserialize, Serialize};
use sha1::{Digest, Sha1};

use crate::error::ServerError;
use crate::media::{BlockReadBroker, ServerMediaManager};
use crate::protocol::{AuthOkPayload, ErrorPayload, HostKind, ServerMessage};
use crate::security::{
    validate_host_header, validate_origin_header, AuthGrant, JailedDir, PairingAuth,
};
use crate::session::{ServerSession, ServerSessionConfig};
use crate::video_encoder::ClientVideoCapabilities;
use crate::{DEFAULT_SERVER_PORT, LOCAL_SERVER_PROTOCOL_VERSION};
use wasmulator_native_engine::{
    available_system_slugs, native_jit_supported, resolve_jit_backend, JitBackendKind,
    DEFAULT_REWIND_CAP_MB, MAX_REWIND_CAP_MB, MIN_REWIND_CAP_MB,
};
use wasmulator_renderer_wgpu::{GpuBackendKind, HostWgpuRenderer};

const WS_MAGIC_GUID: &str = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11";
const MAX_HTTP_HEADER_BYTES: usize = 16 * 1024;
/// Supports up to 96 MiB messages (handles base64-encoded <= 64 MiB inline drag uploads).
const MAX_WS_MESSAGE_BYTES: usize = 96 * 1024 * 1024;

/// Configuration for launching a [`LocalServerHandle`].
#[derive(Clone, Debug)]
pub struct LocalServerConfig {
    /// Listening TCP port (`0` selects an OS-assigned ephemeral loopback port).
    pub port: u16,
    /// When `false` (default), binds strictly to `127.0.0.1`. `true` binds to `0.0.0.0`.
    pub allow_lan: bool,
    /// Host binary kind advertised in `AuthOk.hostKind` (`rust-cli` or `napi-node`).
    pub host_kind: HostKind,
    /// Optional jailed local ROM library directory (`--roms-dir`).
    pub roms_dir: Option<PathBuf>,
    /// Optional jailed local persistent saves directory (`--saves-dir`).
    pub saves_dir: Option<PathBuf>,
    /// Optional jailed local BYO firmware directory (`--firmware-dir`).
    pub firmware_dir: Option<PathBuf>,
    /// Optional jailed static `apps/web` bundle directory (`--serve-web`).
    pub serve_web_dir: Option<PathBuf>,
    /// Extra allowed browser `Origin` entries (`--allow-origin`).
    pub allow_origins: Vec<String>,
    /// Rewind ring cap in MiB (`64..=512`, default `256`).
    pub rewind_cap_mb: u32,
    /// Prefer Cranelift native JIT when supported by host CPU architecture.
    pub prefer_cranelift: bool,
}

impl Default for LocalServerConfig {
    fn default() -> Self {
        Self {
            port: DEFAULT_SERVER_PORT,
            allow_lan: false,
            host_kind: HostKind::RustCli,
            roms_dir: None,
            saves_dir: None,
            firmware_dir: None,
            serve_web_dir: None,
            allow_origins: Vec::new(),
            rewind_cap_mb: DEFAULT_REWIND_CAP_MB,
            prefer_cranelift: native_jit_supported(),
        }
    }
}

/// Live status snapshot returned by [`LocalServerHandle::status`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct LocalServerStatus {
    pub running: bool,
    pub addr: String,
    pub port: u16,
    pub allow_lan: bool,
    pub serve_web: bool,
    pub active_connections: usize,
    pub frames_emitted: u32,
    pub host_kind: HostKind,
    pub gpu_backend: GpuBackendKind,
    pub jit_backend: JitBackendKind,
}

struct SharedServerState {
    bound_addr: SocketAddr,
    allow_lan: bool,
    host_kind: HostKind,
    allow_origins: Vec<String>,
    rewind_cap_mb: u32,
    prefer_cranelift: bool,
    media_manager: ServerMediaManager,
    serve_web_jail: Option<JailedDir>,
    auth: Mutex<PairingAuth>,
    shutdown: AtomicBool,
    active_connections: AtomicUsize,
    frames_emitted: AtomicU32,
    gpu_backend: GpuBackendKind,
    jit_backend: JitBackendKind,
}

/// Lifecycle handle for a running Local Native Server.
///
/// Identical API for both `apps/cli` (`wasmulator serve`) and `crates/host/server-napi`.
pub struct LocalServerHandle {
    state: Arc<SharedServerState>,
    accept_thread: Option<JoinHandle<()>>,
}

impl LocalServerHandle {
    /// Starts the WebSocket + optional `--serve-web` HTTP server on a background thread.
    pub fn start(config: LocalServerConfig) -> Result<Self, ServerError> {
        let media_manager = ServerMediaManager::from_paths(
            config.roms_dir.as_deref(),
            config.saves_dir.as_deref(),
            config.firmware_dir.as_deref(),
        )?;
        let serve_web_jail = config
            .serve_web_dir
            .as_deref()
            .map(JailedDir::new)
            .transpose()?;

        // Probe host GPU backend once at startup for `/health` & `status()`.
        let probe_renderer = HostWgpuRenderer::new();
        let gpu_backend = probe_renderer.backend_kind();
        drop(probe_renderer);

        let jit_backend = resolve_jit_backend(config.prefer_cranelift);

        let bind_ip = if config.allow_lan {
            IpAddr::V4(Ipv4Addr::UNSPECIFIED)
        } else {
            IpAddr::V4(Ipv4Addr::LOCALHOST)
        };
        let listener = TcpListener::bind(SocketAddr::new(bind_ip, config.port))?;
        let bound_addr = listener.local_addr()?;
        listener.set_nonblocking(true)?;

        let state = Arc::new(SharedServerState {
            bound_addr,
            allow_lan: config.allow_lan,
            host_kind: config.host_kind,
            allow_origins: config.allow_origins,
            rewind_cap_mb: config
                .rewind_cap_mb
                .clamp(MIN_REWIND_CAP_MB, MAX_REWIND_CAP_MB),
            prefer_cranelift: config.prefer_cranelift,
            media_manager,
            serve_web_jail,
            auth: Mutex::new(PairingAuth::new()?),
            shutdown: AtomicBool::new(false),
            active_connections: AtomicUsize::new(0),
            frames_emitted: AtomicU32::new(0),
            gpu_backend,
            jit_backend,
        });

        let thread_state = Arc::clone(&state);
        let accept_thread = thread::Builder::new()
            .name(String::from("wasmulator-server-accept"))
            .spawn(move || accept_loop(listener, thread_state))?;

        Ok(Self {
            state,
            accept_thread: Some(accept_thread),
        })
    }

    /// Returns the actual bound `SocketAddr` (useful when started with `port: 0`).
    #[inline]
    pub fn addr(&self) -> SocketAddr {
        self.state.bound_addr
    }

    /// Returns the currently active one-time pairing token (or empty string if currently paired).
    pub fn pairing_token(&self) -> String {
        self.state
            .auth
            .lock()
            .ok()
            .and_then(|a| a.pairing_token().map(str::to_string))
            .unwrap_or_default()
    }

    /// Returns the loopback WebSocket endpoint URL (`ws://127.0.0.1:<port>/ws`).
    pub fn ws_url(&self) -> String {
        format!("ws://127.0.0.1:{}/ws", self.state.bound_addr.port())
    }

    /// Returns the local HTTP URL if `--serve-web` is enabled.
    pub fn web_url(&self) -> Option<String> {
        self.state
            .serve_web_jail
            .as_ref()
            .map(|_| format!("http://localhost:{}", self.state.bound_addr.port()))
    }

    /// Returns the one-click pairing URL (with URL fragment `#server=127.0.0.1:<port>&token=<tok>`).
    pub fn pairing_url(&self) -> String {
        let port = self.state.bound_addr.port();
        let token = self.pairing_token();
        if self.state.serve_web_jail.is_some() {
            format!("http://localhost:{port}/#server=127.0.0.1:{port}&token={token}")
        } else {
            format!("#server=127.0.0.1:{port}&token={token}")
        }
    }

    /// Invalidates all existing tokens and generates a fresh 128-bit one-time pairing token.
    pub fn reset_pairing_token(&self) -> Result<String, ServerError> {
        let mut auth = self
            .state
            .auth
            .lock()
            .map_err(|_| ServerError::Security(String::from("auth mutex poisoned")))?;
        auth.reset()
    }

    /// Returns a live status snapshot of the local server.
    pub fn status(&self) -> LocalServerStatus {
        LocalServerStatus {
            running: !self.state.shutdown.load(Ordering::Acquire),
            addr: self.state.bound_addr.to_string(),
            port: self.state.bound_addr.port(),
            allow_lan: self.state.allow_lan,
            serve_web: self.state.serve_web_jail.is_some(),
            active_connections: self.state.active_connections.load(Ordering::Relaxed),
            frames_emitted: self.state.frames_emitted.load(Ordering::Relaxed),
            host_kind: self.state.host_kind,
            gpu_backend: self.state.gpu_backend,
            jit_backend: self.state.jit_backend,
        }
    }

    /// Gracefully stops the listener and all active sessions (idempotent).
    pub fn stop(&mut self) {
        self.state.shutdown.store(true, Ordering::Release);
        // Nudge listener if blocked; harmless if already non-blocking.
        let _ = TcpStream::connect_timeout(
            &SocketAddr::new(
                IpAddr::V4(Ipv4Addr::LOCALHOST),
                self.state.bound_addr.port(),
            ),
            Duration::from_millis(50),
        );
        if let Some(handle) = self.accept_thread.take() {
            let _ = handle.join();
        }
    }
}

impl Drop for LocalServerHandle {
    fn drop(&mut self) {
        self.stop();
    }
}

fn accept_loop(listener: TcpListener, state: Arc<SharedServerState>) {
    let mut workers: Vec<JoinHandle<()>> = Vec::new();
    while !state.shutdown.load(Ordering::Acquire) {
        match listener.accept() {
            Ok((stream, _peer)) => {
                if state.shutdown.load(Ordering::Acquire) {
                    break;
                }
                let conn_state = Arc::clone(&state);
                if let Ok(h) = thread::Builder::new()
                    .name(String::from("wasmulator-server-conn"))
                    .spawn(move || handle_connection(stream, conn_state))
                {
                    workers.push(h);
                }
            }
            Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                thread::sleep(Duration::from_millis(10));
            }
            Err(_) => {
                if state.shutdown.load(Ordering::Acquire) {
                    break;
                }
                thread::sleep(Duration::from_millis(10));
            }
        }
        // Reap finished connection threads cleanly.
        workers.retain(|h| !h.is_finished());
    }
    for h in workers {
        let _ = h.join();
    }
}

struct HttpRequest {
    method: String,
    target: String,
    headers: HashMap<String, String>,
}

fn read_http_request(stream: &mut TcpStream) -> Result<HttpRequest, ServerError> {
    stream.set_read_timeout(Some(Duration::from_secs(5)))?;
    let mut buf = Vec::with_capacity(1024);
    let mut chunk = [0u8; 1024];
    let header_end = loop {
        if buf.len() >= MAX_HTTP_HEADER_BYTES {
            return Err(ServerError::Protocol(String::from(
                "HTTP request header exceeds 16 KiB limit",
            )));
        }
        let n = stream.read(&mut chunk)?;
        if n == 0 {
            return Err(ServerError::Protocol(String::from(
                "EOF while reading HTTP request",
            )));
        }
        buf.extend_from_slice(&chunk[..n]);
        if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
            break pos;
        }
    };

    let head = std::str::from_utf8(&buf[..header_end])
        .map_err(|_| ServerError::Protocol(String::from("non-UTF-8 HTTP request header")))?;
    let mut lines = head.split("\r\n");
    let req_line = lines
        .next()
        .ok_or_else(|| ServerError::Protocol(String::from("empty HTTP request")))?;
    let mut parts = req_line.split_whitespace();
    let method = parts
        .next()
        .ok_or_else(|| ServerError::Protocol(String::from("missing HTTP method")))?
        .to_string();
    let target = parts
        .next()
        .ok_or_else(|| ServerError::Protocol(String::from("missing HTTP target")))?
        .to_string();

    let mut headers = HashMap::new();
    for line in lines {
        if let Some((k, v)) = line.split_once(':') {
            headers.insert(k.trim().to_ascii_lowercase(), v.trim().to_string());
        }
    }
    Ok(HttpRequest {
        method,
        target,
        headers,
    })
}

fn write_http_response(
    stream: &mut TcpStream,
    status: &str,
    content_type: &str,
    extra_headers: &[(&str, &str)],
    body: &[u8],
) {
    let mut resp = format!(
        "HTTP/1.1 {status}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nConnection: close\r\n",
        body.len()
    );
    for (k, v) in extra_headers {
        resp.push_str(&format!("{k}: {v}\r\n"));
    }
    resp.push_str("\r\n");
    let _ = stream.write_all(resp.as_bytes());
    let _ = stream.write_all(body);
    let _ = stream.flush();
}

fn handle_connection(mut stream: TcpStream, state: Arc<SharedServerState>) {
    let _ = stream.set_nonblocking(false);
    let _ = stream.set_nodelay(true);

    let req = match read_http_request(&mut stream) {
        Ok(r) => r,
        Err(_) => return,
    };

    // 1. Strict Host header check (DNS rebinding defense) on EVERY request.
    let host_hdr = req.headers.get("host").map(String::as_str);
    if !validate_host_header(host_hdr, state.bound_addr.port(), state.allow_lan) {
        write_http_response(
            &mut stream,
            "403 Forbidden",
            "text/plain; charset=utf-8",
            &[],
            b"403 Forbidden: invalid Host header\n",
        );
        return;
    }

    let path_only = req.target.split('?').next().unwrap_or("/");

    // 2. WebSocket upgrade check (`/` or `/ws`).
    let is_ws_upgrade = req
        .headers
        .get("upgrade")
        .is_some_and(|v| v.eq_ignore_ascii_case("websocket"))
        && req
            .headers
            .get("connection")
            .is_some_and(|v| v.to_ascii_lowercase().contains("upgrade"));

    if is_ws_upgrade && (path_only == "/" || path_only == "/ws") {
        // Strict Origin allowlist (CSWSH defense).
        let origin_hdr = req.headers.get("origin").map(String::as_str);
        if !validate_origin_header(origin_hdr, state.bound_addr.port(), &state.allow_origins) {
            write_http_response(
                &mut stream,
                "403 Forbidden",
                "text/plain; charset=utf-8",
                &[],
                b"403 Forbidden: Origin not allowlisted\n",
            );
            return;
        }
        let ws_version_ok = req
            .headers
            .get("sec-websocket-version")
            .is_some_and(|v| v.trim() == "13");
        let Some(ws_key) = req.headers.get("sec-websocket-key").map(|s| s.trim()) else {
            write_http_response(
                &mut stream,
                "400 Bad Request",
                "text/plain; charset=utf-8",
                &[],
                b"400 Bad Request: missing Sec-WebSocket-Key\n",
            );
            return;
        };
        if !ws_version_ok || ws_key.is_empty() {
            write_http_response(
                &mut stream,
                "400 Bad Request",
                "text/plain; charset=utf-8",
                &[],
                b"400 Bad Request: invalid WebSocket handshake\n",
            );
            return;
        }

        let accept = compute_ws_accept_key(ws_key);
        let handshake = format!(
            "HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Accept: {accept}\r\n\r\n"
        );
        if stream.write_all(handshake.as_bytes()).is_err() || stream.flush().is_err() {
            return;
        }

        state.active_connections.fetch_add(1, Ordering::Relaxed);
        run_websocket_session(stream, Arc::clone(&state));
        state.active_connections.fetch_sub(1, Ordering::Relaxed);
        return;
    }

    // 3. Health check endpoint (`GET /health`).
    if (req.method == "GET" || req.method == "HEAD") && path_only == "/health" {
        let payload = serde_json::json!({
            "protocol": format!("LocalServerProtocol/{LOCAL_SERVER_PROTOCOL_VERSION}"),
            "status": "ready",
            "ok": true,
            "protocolVersion": LOCAL_SERVER_PROTOCOL_VERSION,
            "hostKind": state.host_kind.as_str(),
            "gpuBackend": state.gpu_backend.as_str(),
            "jitBackend": state.jit_backend.as_str(),
            "activeConnections": state.active_connections.load(Ordering::Relaxed),
            "serveWeb": state.serve_web_jail.is_some(),
        })
        .to_string();
        let body = if req.method == "HEAD" {
            &[][..]
        } else {
            payload.as_bytes()
        };
        write_http_response(
            &mut stream,
            "200 OK",
            "application/json; charset=utf-8",
            &[("Cache-Control", "no-store")],
            body,
        );
        return;
    }

    // 4. Static SPA serving (`--serve-web`) with mandatory COOP/COEP headers.
    if req.method == "GET" || req.method == "HEAD" {
        if let Some(ref jail) = state.serve_web_jail {
            serve_static_asset(&mut stream, &req.method, path_only, jail);
            return;
        }
    }

    write_http_response(
        &mut stream,
        "404 Not Found",
        "text/plain; charset=utf-8",
        &[],
        b"404 Not Found\n",
    );
}

fn serve_static_asset(stream: &mut TcpStream, method: &str, raw_path: &str, jail: &JailedDir) {
    let decoded = match percent_decode_path(raw_path) {
        Some(p) => p,
        None => {
            write_http_response(
                stream,
                "400 Bad Request",
                "text/plain; charset=utf-8",
                &[],
                b"400 Bad Request: invalid URL encoding\n",
            );
            return;
        }
    };
    let rel = if decoded == "/" || decoded.is_empty() {
        "index.html"
    } else {
        decoded.trim_start_matches('/')
    };

    let resolved = match jail.resolve_existing(rel) {
        Ok(p) if p.is_file() => p,
        Ok(_) => {
            write_http_response(
                stream,
                "404 Not Found",
                "text/plain; charset=utf-8",
                &[],
                b"404 Not Found\n",
            );
            return;
        }
        Err(ServerError::Security(_)) => {
            write_http_response(
                stream,
                "403 Forbidden",
                "text/plain; charset=utf-8",
                &[],
                b"403 Forbidden: path rejected by jail\n",
            );
            return;
        }
        Err(_) => {
            write_http_response(
                stream,
                "404 Not Found",
                "text/plain; charset=utf-8",
                &[],
                b"404 Not Found\n",
            );
            return;
        }
    };

    let Ok(bytes) = fs::read(&resolved) else {
        write_http_response(
            stream,
            "500 Internal Server Error",
            "text/plain; charset=utf-8",
            &[],
            b"500 Internal Server Error\n",
        );
        return;
    };

    let mime = mime_type_for_path(&resolved);
    let headers = [
        ("Cross-Origin-Opener-Policy", "same-origin"),
        ("Cross-Origin-Embedder-Policy", "require-corp"),
        ("X-Content-Type-Options", "nosniff"),
        ("Cache-Control", "no-cache"),
    ];
    let body = if method == "HEAD" {
        &[][..]
    } else {
        &bytes[..]
    };
    write_http_response(stream, "200 OK", mime, &headers, body);
}

fn percent_decode_path(input: &str) -> Option<String> {
    let bytes = input.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' {
            if i + 2 >= bytes.len() {
                return None;
            }
            let hi = hex_val(bytes[i + 1])?;
            let lo = hex_val(bytes[i + 2])?;
            out.push((hi << 4) | lo);
            i += 3;
        } else {
            out.push(bytes[i]);
            i += 1;
        }
    }
    String::from_utf8(out).ok()
}

fn hex_val(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

fn mime_type_for_path(path: &std::path::Path) -> &'static str {
    match path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_ascii_lowercase()
        .as_str()
    {
        "html" | "htm" => "text/html; charset=utf-8",
        "js" | "mjs" => "application/javascript; charset=utf-8",
        "css" => "text/css; charset=utf-8",
        "wasm" => "application/wasm",
        "svg" => "image/svg+xml",
        "json" => "application/json; charset=utf-8",
        "png" => "image/png",
        "ico" => "image/x-icon",
        "txt" | "wgsl" => "text/plain; charset=utf-8",
        _ => "application/octet-stream",
    }
}

/// Computes RFC 6455 `Sec-WebSocket-Accept = base64(SHA1(key + GUID))`.
pub fn compute_ws_accept_key(client_key: &str) -> String {
    let mut hasher = Sha1::new();
    hasher.update(client_key.as_bytes());
    hasher.update(WS_MAGIC_GUID.as_bytes());
    let digest = hasher.finalize();
    BASE64_STD.encode(digest)
}

/// RFC 6455 decoded frame representation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum WsFrame {
    Binary(Vec<u8>),
    Text(String),
    Ping(Vec<u8>),
    Pong(Vec<u8>),
    Close(u16),
}

/// Writes an unmasked server→client RFC 6455 frame (supports 7-bit, 16-bit, and 64-bit lengths).
pub fn ws_write_server_frame(
    writer: &mut impl Write,
    opcode: u8,
    payload: &[u8],
) -> Result<(), std::io::Error> {
    let mut header = Vec::with_capacity(10);
    header.push(0x80 | (opcode & 0x0F)); // FIN=1
    let len = payload.len();
    if len < 126 {
        header.push(len as u8);
    } else if len <= u16::MAX as usize {
        header.push(126);
        header.extend_from_slice(&(len as u16).to_be_bytes());
    } else {
        header.push(127);
        header.extend_from_slice(&(len as u64).to_be_bytes());
    }
    writer.write_all(&header)?;
    writer.write_all(payload)?;
    writer.flush()
}

/// Writes a masked client→server RFC 6455 frame (used by loopback test clients).
pub fn ws_write_client_frame(
    writer: &mut impl Write,
    opcode: u8,
    mask_key: [u8; 4],
    payload: &[u8],
) -> Result<(), std::io::Error> {
    let mut header = Vec::with_capacity(14);
    header.push(0x80 | (opcode & 0x0F)); // FIN=1
    let len = payload.len();
    if len < 126 {
        header.push(0x80 | (len as u8));
    } else if len <= u16::MAX as usize {
        header.push(0x80 | 126);
        header.extend_from_slice(&(len as u16).to_be_bytes());
    } else {
        header.push(0x80 | 127);
        header.extend_from_slice(&(len as u64).to_be_bytes());
    }
    header.extend_from_slice(&mask_key);
    let mut masked = payload.to_vec();
    for (i, b) in masked.iter_mut().enumerate() {
        *b ^= mask_key[i & 3];
    }
    writer.write_all(&header)?;
    writer.write_all(&masked)?;
    writer.flush()
}

/// Reads one complete RFC 6455 message (reassembling fragmented frames).
///
/// When `require_masked == true` (server receiving from client), unmasked frames are rejected.
pub fn ws_read_frame(
    reader: &mut impl Read,
    require_masked: bool,
) -> Result<Option<WsFrame>, std::io::Error> {
    let mut assembled = Vec::new();
    let mut assembled_opcode: Option<u8> = None;

    loop {
        let mut h2 = [0u8; 2];
        match reader.read_exact(&mut h2) {
            Ok(()) => {}
            Err(e)
                if e.kind() == std::io::ErrorKind::WouldBlock
                    || e.kind() == std::io::ErrorKind::TimedOut =>
            {
                if assembled_opcode.is_none() {
                    return Ok(None);
                }
                continue;
            }
            Err(e) => return Err(e),
        }

        let fin = (h2[0] & 0x80) != 0;
        let opcode = h2[0] & 0x0F;
        let masked = (h2[1] & 0x80) != 0;
        let len7 = h2[1] & 0x7F;

        if require_masked && !masked {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "RFC 6455 client frame must be masked",
            ));
        }

        let payload_len: usize = match len7 {
            0..=125 => len7 as usize,
            126 => {
                let mut b2 = [0u8; 2];
                reader.read_exact(&mut b2)?;
                u16::from_be_bytes(b2) as usize
            }
            127 => {
                let mut b8 = [0u8; 8];
                reader.read_exact(&mut b8)?;
                let len64 = u64::from_be_bytes(b8);
                usize::try_from(len64).map_err(|_| {
                    std::io::Error::new(std::io::ErrorKind::InvalidData, "frame len overflow")
                })?
            }
            _ => unreachable!(),
        };

        if assembled.len().saturating_add(payload_len) > MAX_WS_MESSAGE_BYTES {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "WebSocket message exceeds maximum allowed size",
            ));
        }

        let mut mask_key = [0u8; 4];
        if masked {
            reader.read_exact(&mut mask_key)?;
        }

        let mut payload = vec![0u8; payload_len];
        if payload_len > 0 {
            reader.read_exact(&mut payload)?;
            if masked {
                for (i, b) in payload.iter_mut().enumerate() {
                    *b ^= mask_key[i & 3];
                }
            }
        }

        // Control frames (0x8..0xA) can be interleaved and are always unfragmented.
        match opcode {
            0x8 => {
                let code = if payload.len() >= 2 {
                    u16::from_be_bytes([payload[0], payload[1]])
                } else {
                    1000
                };
                return Ok(Some(WsFrame::Close(code)));
            }
            0x9 => return Ok(Some(WsFrame::Ping(payload))),
            0xA => return Ok(Some(WsFrame::Pong(payload))),
            0x0 => {
                if assembled_opcode.is_none() {
                    return Err(std::io::Error::new(
                        std::io::ErrorKind::InvalidData,
                        "unexpected continuation frame",
                    ));
                }
                assembled.extend_from_slice(&payload);
                if fin {
                    let op = assembled_opcode.unwrap();
                    return finish_data_frame(op, assembled);
                }
            }
            0x1 | 0x2 => {
                if fin {
                    return finish_data_frame(opcode, payload);
                }
                assembled_opcode = Some(opcode);
                assembled.extend_from_slice(&payload);
            }
            _ => {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    format!("unsupported WebSocket opcode 0x{opcode:X}"),
                ));
            }
        }
    }
}

fn finish_data_frame(opcode: u8, data: Vec<u8>) -> Result<Option<WsFrame>, std::io::Error> {
    if opcode == 0x2 {
        Ok(Some(WsFrame::Binary(data)))
    } else {
        let s = String::from_utf8(data)
            .map_err(|_| std::io::Error::new(std::io::ErrorKind::InvalidData, "invalid UTF-8"))?;
        Ok(Some(WsFrame::Text(s)))
    }
}

fn send_server_msg(writer: &Arc<Mutex<TcpStream>>, msg: &ServerMessage) -> Result<(), String> {
    let bytes = msg.encode().map_err(|e| e.to_string())?;
    let mut guard = writer
        .lock()
        .map_err(|_| String::from("ws writer mutex poisoned"))?;
    ws_write_server_frame(&mut *guard, 0x2, &bytes).map_err(|e| e.to_string())
}

fn run_websocket_session(stream: TcpStream, state: Arc<SharedServerState>) {
    let Ok(mut read_stream) = stream.try_clone() else {
        return;
    };
    let _ = read_stream.set_read_timeout(Some(Duration::from_millis(50)));
    let writer = Arc::new(Mutex::new(stream));

    // Attach deadlock-free BlockReadBroker on shared WS writer.
    let broker_writer = Arc::clone(&writer);
    let broker = Arc::new(BlockReadBroker::new(move |req| {
        send_server_msg(&broker_writer, &ServerMessage::BlockReadReq(req))
    }));

    let (msg_tx, msg_rx) = mpsc::channel::<ServerMessage>();
    let reader_state = Arc::clone(&state);
    let reader_writer = Arc::clone(&writer);
    let reader_broker = Arc::clone(&broker);
    let conn_closed = Arc::new(AtomicBool::new(false));
    let reader_closed = Arc::clone(&conn_closed);

    // Dedicated WS reader thread: routes BlockReadResp immediately to BlockReadBroker!
    let reader_handle = thread::Builder::new()
        .name(String::from("wasmulator-server-ws-rx"))
        .spawn(move || {
            while !reader_state.shutdown.load(Ordering::Acquire)
                && !reader_closed.load(Ordering::Acquire)
            {
                match ws_read_frame(&mut read_stream, true) {
                    Ok(None) => continue,
                    Ok(Some(WsFrame::Ping(payload))) => {
                        if let Ok(mut w) = reader_writer.lock() {
                            let _ = ws_write_server_frame(&mut *w, 0xA, &payload);
                        }
                    }
                    Ok(Some(WsFrame::Pong(_))) => {}
                    Ok(Some(WsFrame::Close(code))) => {
                        if let Ok(mut w) = reader_writer.lock() {
                            let _ = ws_write_server_frame(&mut *w, 0x8, &code.to_be_bytes());
                        }
                        break;
                    }
                    Ok(Some(WsFrame::Binary(bytes))) => match ServerMessage::decode(&bytes) {
                        Ok(ServerMessage::BlockReadResp(resp)) => {
                            reader_broker.resolve(resp);
                        }
                        Ok(msg) => {
                            if msg_tx.send(msg).is_err() {
                                break;
                            }
                        }
                        Err(err) => {
                            let _ = send_server_msg(
                                &reader_writer,
                                &ServerMessage::Error(ErrorPayload {
                                    code: String::from("PROTOCOL_ERROR"),
                                    message: err.to_string(),
                                }),
                            );
                        }
                    },
                    Ok(Some(WsFrame::Text(_))) => {
                        let _ = send_server_msg(
                            &reader_writer,
                            &ServerMessage::Error(ErrorPayload {
                                code: String::from("BINARY_REQUIRED"),
                                message: String::from(
                                    "LocalServerProtocol v1 requires binary frames",
                                ),
                            }),
                        );
                    }
                    Err(_) => break,
                }
            }
            reader_closed.store(true, Ordering::Release);
            reader_broker.cancel_all();
        });

    let mut session = ServerSession::new(ServerSessionConfig {
        rewind_cap_mb: state.rewind_cap_mb,
        prefer_cranelift: state.prefer_cranelift,
        media_manager: state.media_manager.clone(),
    });
    session
        .set_remote_transport(Arc::clone(&broker) as Arc<dyn crate::media::RemoteBlockTransport>);

    let mut authenticated = false;
    let mut paired_this_conn = false;

    while !state.shutdown.load(Ordering::Acquire) && !conn_closed.load(Ordering::Acquire) {
        let msg = match msg_rx.recv_timeout(Duration::from_millis(50)) {
            Ok(m) => m,
            Err(mpsc::RecvTimeoutError::Timeout) => continue,
            Err(mpsc::RecvTimeoutError::Disconnected) => break,
        };

        if !authenticated {
            match msg {
                ServerMessage::Hello(hello) => {
                    if hello.protocol_version != LOCAL_SERVER_PROTOCOL_VERSION {
                        let _ = send_server_msg(
                            &writer,
                            &ServerMessage::Error(ErrorPayload {
                                code: String::from("VERSION_MISMATCH"),
                                message: format!(
                                    "unsupported protocolVersion {} (expected {LOCAL_SERVER_PROTOCOL_VERSION})",
                                    hello.protocol_version
                                ),
                            }),
                        );
                        break;
                    }
                    let auth_res = state
                        .auth
                        .lock()
                        .map_err(|_| ServerError::Security(String::from("auth mutex poisoned")))
                        .and_then(|mut a| a.authenticate(&hello.token));
                    match auth_res {
                        Ok(grant) => {
                            let session_token = match grant {
                                AuthGrant::Paired { session_token } => {
                                    paired_this_conn = true;
                                    session_token
                                }
                                AuthGrant::Resumed { session_token } => session_token,
                            };
                            authenticated = true;
                            session.set_client_video_capabilities(ClientVideoCapabilities {
                                supports_web_codecs_h264: hello.supports_web_codecs_h264,
                                supports_web_codecs_av1: hello.supports_web_codecs_av1,
                            });
                            let auth_ok = AuthOkPayload {
                                protocol_version: LOCAL_SERVER_PROTOCOL_VERSION,
                                session_token,
                                host_kind: state.host_kind,
                                gpu_backend: session.gpu_backend(),
                                jit_backend: session.jit_backend(),
                                available_systems: available_system_slugs(),
                                rewind_cap_mb: session.rewind_cap_mb(),
                                has_local_library: session.has_local_library(),
                            };
                            if send_server_msg(&writer, &ServerMessage::AuthOk(auth_ok)).is_err() {
                                break;
                            }
                        }
                        Err(err) => {
                            let _ = send_server_msg(
                                &writer,
                                &ServerMessage::Error(ErrorPayload {
                                    code: String::from("AUTH_FAILED"),
                                    message: err.to_string(),
                                }),
                            );
                            if let Ok(mut w) = writer.lock() {
                                let _ = ws_write_server_frame(&mut *w, 0x8, &4001u16.to_be_bytes());
                            }
                            break;
                        }
                    }
                }
                _ => {
                    let _ = send_server_msg(
                        &writer,
                        &ServerMessage::Error(ErrorPayload {
                            code: String::from("UNAUTHENTICATED"),
                            message: String::from("first message must be Hello (0x01)"),
                        }),
                    );
                    break;
                }
            }
            continue;
        }

        match msg {
            ServerMessage::ControlReq(req) => {
                let (resp, extra) = session.handle_control_req(&req);
                if send_server_msg(&writer, &ServerMessage::ControlResp(resp)).is_err() {
                    break;
                }
                for out_msg in extra {
                    if send_server_msg(&writer, &out_msg).is_err() {
                        break;
                    }
                }
            }
            ServerMessage::InputPacket(inp) => match session.step_input_packet(inp) {
                Ok(out_msgs) => {
                    state.frames_emitted.fetch_add(1, Ordering::Relaxed);
                    for out_msg in out_msgs {
                        if send_server_msg(&writer, &out_msg).is_err() {
                            break;
                        }
                    }
                }
                Err(err) => {
                    let _ = send_server_msg(
                        &writer,
                        &ServerMessage::Error(ErrorPayload {
                            code: String::from("EXEC_ERROR"),
                            message: err.to_string(),
                        }),
                    );
                }
            },
            ServerMessage::AudioWatermark(wm) => {
                session.handle_audio_watermark(wm);
            }
            _ => {}
        }
    }

    session.flush_persistent();
    conn_closed.store(true, Ordering::Release);
    broker.cancel_all();
    if let Ok(w) = writer.lock() {
        let _ = w.shutdown(std::net::Shutdown::Both);
    }
    if let Ok(h) = reader_handle {
        let _ = h.join();
    }

    // Rotate a fresh one-time pairing token upon disconnect so a new tab can pair safely.
    if paired_this_conn {
        if let Ok(mut auth) = state.auth.lock() {
            let _ = auth.rotate_pairing_on_disconnect();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::protocol::{
        BlockReadResp, BlockReadStatus, ControlOp, ControlReqPayload, HelloPayload, InputPacket,
    };
    use crate::security::generate_token_128;
    use wasmulator_core_api::InputFrame;
    use wasmulator_native_engine::build_synthetic_nes_rom;

    fn raw_http_exchange(addr: SocketAddr, req: &str) -> String {
        let mut s = TcpStream::connect(addr).unwrap();
        s.set_read_timeout(Some(Duration::from_secs(3))).unwrap();
        s.write_all(req.as_bytes()).unwrap();
        s.flush().unwrap();
        let mut resp = String::new();
        let _ = s.read_to_string(&mut resp);
        resp
    }

    fn connect_ws_client(addr: SocketAddr, origin: &str) -> TcpStream {
        let mut s = TcpStream::connect(addr).unwrap();
        s.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
        let key = "dGhlIHNhbXBsZSBub25jZQ==";
        let req = format!(
            "GET /ws HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nOrigin: {origin}\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Key: {key}\r\nSec-WebSocket-Version: 13\r\n\r\n",
            addr.port()
        );
        s.write_all(req.as_bytes()).unwrap();
        s.flush().unwrap();
        let mut hdr_buf = Vec::new();
        let mut byte = [0u8; 1];
        loop {
            s.read_exact(&mut byte).unwrap();
            hdr_buf.push(byte[0]);
            if hdr_buf.ends_with(b"\r\n\r\n") {
                break;
            }
        }
        let hdr = String::from_utf8(hdr_buf).unwrap();
        assert!(hdr.starts_with("HTTP/1.1 101"), "expected 101, got: {hdr}");
        let expected_accept = compute_ws_accept_key(key);
        assert!(
            hdr.contains(&format!("Sec-WebSocket-Accept: {expected_accept}")),
            "missing/bad accept key in {hdr}"
        );
        s
    }

    fn ws_send_msg(stream: &mut TcpStream, msg: &ServerMessage) {
        let encoded = msg.encode().unwrap();
        ws_write_client_frame(stream, 0x2, [0x12, 0x34, 0x56, 0x78], &encoded).unwrap();
    }

    fn ws_recv_msg(stream: &mut TcpStream) -> ServerMessage {
        loop {
            match ws_read_frame(stream, false).unwrap() {
                Some(WsFrame::Binary(bytes)) => return ServerMessage::decode(&bytes).unwrap(),
                Some(WsFrame::Ping(p)) => {
                    ws_write_client_frame(stream, 0xA, [1, 2, 3, 4], &p).unwrap();
                }
                None => continue,
                other => panic!("unexpected ws frame: {other:?}"),
            }
        }
    }

    #[test]
    fn security_gates_loopback_host_origin_and_serve_web_coop_coep() {
        let tmp = std::env::temp_dir().join(format!(
            "wasmulator_srv_sec_{}_{}",
            std::process::id(),
            generate_token_128().unwrap()
        ));
        let web_dir = tmp.join("web");
        fs::create_dir_all(&web_dir).unwrap();
        fs::write(web_dir.join("index.html"), b"<!doctype html><h1>ok</h1>").unwrap();
        fs::write(tmp.join("secret.txt"), b"top-secret").unwrap();

        let mut handle = LocalServerHandle::start(LocalServerConfig {
            port: 0,
            serve_web_dir: Some(web_dir),
            ..Default::default()
        })
        .unwrap();

        let addr = handle.addr();
        assert_eq!(addr.ip(), IpAddr::V4(Ipv4Addr::LOCALHOST));

        // 1. Bad Host header -> 403 Forbidden (DNS rebinding blocked)
        let bad_host = raw_http_exchange(
            addr,
            &format!(
                "GET /health HTTP/1.1\r\nHost: evil.example:{}\r\n\r\n",
                addr.port()
            ),
        );
        assert!(bad_host.starts_with("HTTP/1.1 403"), "got: {bad_host}");

        // 2. Missing Origin on WebSocket upgrade -> 403 Forbidden
        let no_origin = raw_http_exchange(
            addr,
            &format!(
                "GET /ws HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Key: abc\r\nSec-WebSocket-Version: 13\r\n\r\n",
                addr.port()
            ),
        );
        assert!(no_origin.starts_with("HTTP/1.1 403"), "got: {no_origin}");

        // 3. Disallowed Origin on WebSocket upgrade -> 403 Forbidden
        let bad_origin = raw_http_exchange(
            addr,
            &format!(
                "GET /ws HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nOrigin: https://evil.example\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Key: abc\r\nSec-WebSocket-Version: 13\r\n\r\n",
                addr.port()
            ),
        );
        assert!(bad_origin.starts_with("HTTP/1.1 403"), "got: {bad_origin}");

        // 4. --serve-web serves index.html with mandatory COOP + COEP headers
        let spa = raw_http_exchange(
            addr,
            &format!("GET / HTTP/1.1\r\nHost: localhost:{}\r\n\r\n", addr.port()),
        );
        assert!(spa.starts_with("HTTP/1.1 200 OK"), "got: {spa}");
        assert!(spa.contains("Cross-Origin-Opener-Policy: same-origin"));
        assert!(spa.contains("Cross-Origin-Embedder-Policy: require-corp"));
        assert!(spa.contains("<h1>ok</h1>"));

        // 5. Path traversal on --serve-web -> 403 Forbidden
        let trav = raw_http_exchange(
            addr,
            &format!(
                "GET /../secret.txt HTTP/1.1\r\nHost: localhost:{}\r\n\r\n",
                addr.port()
            ),
        );
        assert!(trav.starts_with("HTTP/1.1 403"), "got: {trav}");

        // 6. Health check succeeds with valid loopback Host
        let health = raw_http_exchange(
            addr,
            &format!(
                "GET /health HTTP/1.1\r\nHost: 127.0.0.1:{}\r\n\r\n",
                addr.port()
            ),
        );
        assert!(health.starts_with("HTTP/1.1 200 OK"));
        assert!(health.contains("\"protocol\":\"LocalServerProtocol/1\""));
        assert!(health.contains("\"status\":\"ready\""));
        assert!(health.contains("\"protocolVersion\":1"));

        handle.stop();
        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn live_e2e_websocket_pairing_library_nes_frames_savestate_rewind_and_remote_chunks() {
        let tmp = std::env::temp_dir().join(format!(
            "wasmulator_srv_e2e_{}_{}",
            std::process::id(),
            generate_token_128().unwrap()
        ));
        let roms_dir = tmp.join("roms");
        let saves_dir = tmp.join("saves");
        fs::create_dir_all(&roms_dir).unwrap();
        fs::create_dir_all(&saves_dir).unwrap();

        let nes_rom = build_synthetic_nes_rom();
        fs::write(roms_dir.join("synthetic_test.nes"), &nes_rom).unwrap();

        let mut handle = LocalServerHandle::start(LocalServerConfig {
            port: 0,
            roms_dir: Some(roms_dir),
            saves_dir: Some(saves_dir),
            host_kind: HostKind::RustCli,
            rewind_cap_mb: 256,
            ..Default::default()
        })
        .unwrap();

        let addr = handle.addr();
        let pairing_token = handle.pairing_token();
        let origin = format!("http://127.0.0.1:{}", addr.port());

        // 1. Connect over real TCP RFC 6455 WebSocket and authenticate with one-time pairing token.
        let mut ws = connect_ws_client(addr, &origin);
        ws_send_msg(
            &mut ws,
            &ServerMessage::Hello(HelloPayload {
                protocol_version: 1,
                token: pairing_token.clone(),
                client_name: String::from("e2e-test"),
                supports_web_codecs_h264: true,
                supports_web_codecs_av1: false,
            }),
        );
        let auth_ok = match ws_recv_msg(&mut ws) {
            ServerMessage::AuthOk(ok) => ok,
            other => panic!("expected AuthOk, got {other:?}"),
        };
        assert_eq!(auth_ok.protocol_version, 1);
        assert_eq!(auth_ok.host_kind, HostKind::RustCli);
        assert_eq!(auth_ok.rewind_cap_mb, 256);
        assert!(auth_ok.has_local_library);
        assert!(auth_ok.available_systems.iter().any(|s| s == "nes"));
        assert!(auth_ok.available_systems.iter().any(|s| s == "psp"));

        // 2. Verify consumed one-time pairing token CANNOT be reused by another connection!
        {
            let mut ws_dup = connect_ws_client(addr, &origin);
            ws_send_msg(
                &mut ws_dup,
                &ServerMessage::Hello(HelloPayload {
                    protocol_version: 1,
                    token: pairing_token.clone(),
                    client_name: String::from("replayer"),
                    ..Default::default()
                }),
            );
            match ws_recv_msg(&mut ws_dup) {
                ServerMessage::Error(e) => assert_eq!(e.code, "AUTH_FAILED"),
                other => panic!("expected AUTH_FAILED on pairing reuse, got {other:?}"),
            }
        }

        // 3. List jailed library and verify our synthetic NES ROM appears.
        ws_send_msg(
            &mut ws,
            &ServerMessage::ControlReq(ControlReqPayload::new(
                1,
                ControlOp::ListLibrary,
                serde_json::json!({}),
            )),
        );
        let lib_resp = match ws_recv_msg(&mut ws) {
            ServerMessage::ControlResp(r) => r,
            other => panic!("expected ControlResp, got {other:?}"),
        };
        assert!(lib_resp.ok);
        let items = lib_resp.result.unwrap()["items"]
            .as_array()
            .unwrap()
            .clone();
        assert_eq!(items.len(), 1);
        assert_eq!(items[0]["path"], "synthetic_test.nes");
        assert_eq!(items[0]["inferredSystem"], "nes");

        // 4. Load jailed NES ROM via 0-copy HostFileBlockStorage.
        ws_send_msg(
            &mut ws,
            &ServerMessage::ControlReq(ControlReqPayload::new(
                2,
                ControlOp::LoadSystem,
                serde_json::json!({ "system": "nes", "path": "synthetic_test.nes" }),
            )),
        );
        let load_resp = match ws_recv_msg(&mut ws) {
            ServerMessage::ControlResp(r) => r,
            other => panic!("expected ControlResp, got {other:?}"),
        };
        assert!(load_resp.ok, "load failed: {:?}", load_resp.error);

        // 5. Step 4 frames via InputPacket and assert VideoPacket + AudioPacket + FrameMeta arrive!
        for seq in 1..=4u32 {
            ws_send_msg(
                &mut ws,
                &ServerMessage::InputPacket(InputPacket {
                    input_seq: seq,
                    client_ts_us: seq as u64 * 16_667,
                    frame: InputFrame::neutral(),
                }),
            );
            let m1 = ws_recv_msg(&mut ws);
            let m2 = ws_recv_msg(&mut ws);
            let m3 = ws_recv_msg(&mut ws);
            match m1 {
                ServerMessage::VideoPacket(v) => {
                    assert_eq!(v.header.frame_seq, seq);
                    assert_eq!(v.header.width, 256);
                    assert_eq!(v.header.height, 240);
                }
                other => panic!("expected VideoPacket, got {other:?}"),
            }
            match m2 {
                ServerMessage::AudioPacket(a) => {
                    assert_eq!(a.frame_seq, seq);
                    assert_eq!(a.sample_rate, 48_000);
                    assert_eq!(a.channels, 2);
                }
                other => panic!("expected AudioPacket, got {other:?}"),
            }
            match m3 {
                ServerMessage::FrameMeta(fm) => {
                    assert_eq!(fm.frame_seq, seq);
                    assert!(fm.cycles_executed > 0);
                }
                other => panic!("expected FrameMeta, got {other:?}"),
            }
        }

        // 6. SaveState -> LoadState -> RewindOp over live WebSocket!
        ws_send_msg(
            &mut ws,
            &ServerMessage::ControlReq(ControlReqPayload::new(
                3,
                ControlOp::SaveState,
                serde_json::json!({ "path": "slot1.wstate" }),
            )),
        );
        let save_resp = match ws_recv_msg(&mut ws) {
            ServerMessage::ControlResp(r) => r,
            other => panic!("expected ControlResp, got {other:?}"),
        };
        assert!(save_resp.ok);
        let wmlt_b64 = save_resp.result.unwrap()["wmltBase64"]
            .as_str()
            .unwrap()
            .to_string();

        ws_send_msg(
            &mut ws,
            &ServerMessage::ControlReq(ControlReqPayload::new(
                4,
                ControlOp::LoadState,
                serde_json::json!({ "wmltBase64": wmlt_b64 }),
            )),
        );
        let load_st_resp = match ws_recv_msg(&mut ws) {
            ServerMessage::ControlResp(r) => r,
            other => panic!("expected ControlResp, got {other:?}"),
        };
        assert!(load_st_resp.ok);

        ws_send_msg(
            &mut ws,
            &ServerMessage::ControlReq(ControlReqPayload::new(
                5,
                ControlOp::RewindOp,
                serde_json::json!({ "action": "step", "frames": 1 }),
            )),
        );
        let rw_resp = match ws_recv_msg(&mut ws) {
            ServerMessage::ControlResp(r) => r,
            other => panic!("expected ControlResp, got {other:?}"),
        };
        assert!(rw_resp.ok);
        // Rewind emits restored VideoPacket right after ControlResp.
        assert!(matches!(
            ws_recv_msg(&mut ws),
            ServerMessage::VideoPacket(_)
        ));

        // 7. Live WebSocket RemoteChunkBlockStorage (mount_drag_media mode="remote-chunks")!
        //    Mount our synthetic NES ROM as a remote-chunk media source; server will send
        //    BlockReadReq(0x40) on the wire while executing mount_media, and our client answers
        //    with BlockReadResp(0x41) before receiving ControlResp(0x05)!
        ws_send_msg(
            &mut ws,
            &ServerMessage::ControlReq(ControlReqPayload::new(
                6,
                ControlOp::MountDragMedia,
                serde_json::json!({
                    "system": "nes",
                    "slotId": 0,
                    "mode": "remote-chunks",
                    "sizeBytes": nes_rom.len(),
                    "fileName": "dragged.nes"
                }),
            )),
        );
        let mut block_reqs_served = 0u32;
        loop {
            match ws_recv_msg(&mut ws) {
                ServerMessage::BlockReadReq(req) => {
                    block_reqs_served += 1;
                    let start = req.offset as usize;
                    let end = (start + req.length as usize).min(nes_rom.len());
                    let data = if start < nes_rom.len() {
                        nes_rom[start..end].to_vec()
                    } else {
                        Vec::new()
                    };
                    ws_send_msg(
                        &mut ws,
                        &ServerMessage::BlockReadResp(BlockReadResp {
                            req_id: req.req_id,
                            status: BlockReadStatus::Ok,
                            data,
                        }),
                    );
                }
                ServerMessage::ControlResp(r) => {
                    assert_eq!(r.req_id, 6);
                    assert!(r.ok, "remote-chunks mount failed: {:?}", r.error);
                    break;
                }
                other => panic!("unexpected msg during remote-chunks mount: {other:?}"),
            }
        }
        assert!(block_reqs_served >= 1, "expected at least 1 BlockReadReq");

        // 7b. Verify RFC 6455 Ping -> Pong handling on live connection.
        ws_write_client_frame(&mut ws, 0x9, [0xAA, 0xBB, 0xCC, 0xDD], b"hi-server").unwrap();
        assert_eq!(
            ws_read_frame(&mut ws, false).unwrap(),
            Some(WsFrame::Pong(b"hi-server".to_vec()))
        );

        // 7c. Verify NDS dual-screen + PSP smoke boot over live WebSocket!
        #[cfg(feature = "sys-nds")]
        {
            ws_send_msg(
                &mut ws,
                &ServerMessage::ControlReq(ControlReqPayload::new(
                    7,
                    ControlOp::LoadSystem,
                    serde_json::json!({ "system": "nds", "syntheticSmoke": true }),
                )),
            );
            match ws_recv_msg(&mut ws) {
                ServerMessage::ControlResp(r) => {
                    assert!(r.ok, "NDS live load failed: {:?}", r.error)
                }
                other => panic!("expected ControlResp, got {other:?}"),
            }
            ws_send_msg(
                &mut ws,
                &ServerMessage::InputPacket(InputPacket {
                    input_seq: 10,
                    client_ts_us: 166_667,
                    frame: InputFrame::neutral(),
                }),
            );
            let mut saw_d0 = false;
            let mut saw_d1 = false;
            loop {
                match ws_recv_msg(&mut ws) {
                    ServerMessage::VideoPacket(v) if v.header.display_id == 0 => saw_d0 = true,
                    ServerMessage::VideoPacket(v) if v.header.display_id == 1 => saw_d1 = true,
                    ServerMessage::FrameMeta(_) => break,
                    _ => {}
                }
            }
            assert!(
                saw_d0 && saw_d1,
                "expected both NDS displays 0 and 1 over WS"
            );
        }

        // 8. Close cleanly and stop server.
        let _ = ws_write_client_frame(&mut ws, 0x8, [0, 0, 0, 0], &1000u16.to_be_bytes());
        drop(ws);

        // Verify ephemeral session token works on a fresh connection too!
        {
            let mut ws_resume = connect_ws_client(addr, &origin);
            ws_send_msg(
                &mut ws_resume,
                &ServerMessage::Hello(HelloPayload {
                    protocol_version: 1,
                    token: auth_ok.session_token.clone(),
                    client_name: String::from("resumed-client"),
                    ..Default::default()
                }),
            );
            match ws_recv_msg(&mut ws_resume) {
                ServerMessage::AuthOk(ok2) => assert_eq!(ok2.session_token, auth_ok.session_token),
                other => panic!("expected AuthOk on session_token resume, got {other:?}"),
            }
        }

        handle.stop();
        assert!(!handle.status().running);
        let _ = fs::remove_dir_all(&tmp);
    }
}
