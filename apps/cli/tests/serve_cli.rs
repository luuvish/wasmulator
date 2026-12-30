// SPDX-License-Identifier: MIT
//! End-to-end integration tests for `wasmulator serve` (Host #1 pure-Rust binary)
//! and native CLI `--native-jit` execution.
//!
//! Spawns the real compiled `wasmulator` executable and validates:
//! - `--print-ready-json` schema on stdout (ephemeral `--port 0`)
//! - `GET /health` & `GET /` COOP/COEP headers (`--serve-web <dir>`)
//! - Directory jail traversal rejection (`403 Forbidden`)
//! - Strict `Host` & `Origin` defense-in-depth (`403 Forbidden`) + `--allow-origin`
//! - Real RFC 6455 WebSocket `Hello` / `AuthOk` (`hostKind == "rust-cli"`)
//! - One-time pairing token consumption (reuse rejected with `AUTH_FAILED`)
//! - `list_library`, `load_system` (NES jailed ROM + PSP synthetic smoke)
//! - Per-frame `InputPacket` -> `VideoPacket` + `AudioPacket` + `FrameMeta`
//! - Live Cranelift JIT mode (`JitMode::Cranelift`) vs `--no-native-jit` (`JitMode::Ir`)
//! - Prominent `--allow-lan` security warning on stderr
//! - Clean OS signal (`SIGINT` / `SIGTERM`) shutdown releasing the listening port.

#![cfg(feature = "server")]

use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use wasmulator_local_server::{
    build_synthetic_nes_rom, compute_ws_accept_key, ws_read_frame, ws_write_client_frame,
    ControlOp, ControlReqPayload, HelloPayload, HostKind, InputPacket, JitBackendKind, JitMode,
    LocalServerConfig, ServerMessage, WsFrame,
};
use wasmulator_core_api::InputFrame;

static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

fn unique_temp_dir(tag: &str) -> PathBuf {
    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "wasmulator_serve_cli_{tag}_{}_{seq}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

/// RAII wrapper ensuring spawned `wasmulator serve` child processes are never leaked on failure.
struct ChildGuard {
    child: Option<Child>,
}

impl ChildGuard {
    fn new(child: Child) -> Self {
        Self { child: Some(child) }
    }

    fn id(&self) -> u32 {
        self.child.as_ref().expect("child already taken").id()
    }

    fn take_stdout(&mut self) -> std::process::ChildStdout {
        self.child
            .as_mut()
            .expect("child already taken")
            .stdout
            .take()
            .expect("child stdout was not piped")
    }

    fn take_stderr(&mut self) -> std::process::ChildStderr {
        self.child
            .as_mut()
            .expect("child already taken")
            .stderr
            .take()
            .expect("child stderr was not piped")
    }

    fn wait_after_signal(mut self, unix_signal: &str) -> std::process::ExitStatus {
        let mut child = self.child.take().expect("child already taken");
        #[cfg(unix)]
        {
            let pid = child.id().to_string();
            let kill_status = Command::new("/bin/kill")
                .args([unix_signal, &pid])
                .status()
                .expect("failed to invoke /bin/kill");
            assert!(
                kill_status.success(),
                "/bin/kill {unix_signal} {pid} failed with {kill_status}"
            );
        }
        #[cfg(not(unix))]
        {
            let _ = unix_signal;
            let _ = child.kill();
        }
        child.wait().expect("failed waiting for child exit")
    }
}

impl Drop for ChildGuard {
    fn drop(&mut self) {
        if let Some(mut child) = self.child.take() {
            let _ = child.kill();
            let _ = child.wait();
        }
    }
}

fn raw_http_exchange(addr: SocketAddr, req: &str) -> String {
    let mut s = TcpStream::connect(addr).expect("failed to connect to server HTTP port");
    s.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
    s.write_all(req.as_bytes()).unwrap();
    s.flush().unwrap();
    let mut resp = String::new();
    let _ = s.read_to_string(&mut resp);
    resp
}

fn connect_ws_client(addr: SocketAddr, origin: &str) -> TcpStream {
    let mut s = TcpStream::connect(addr).expect("failed to connect to server WS port");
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
    assert!(
        hdr.starts_with("HTTP/1.1 101"),
        "expected 101 Switching Protocols, got:\n{hdr}"
    );
    let expected_accept = compute_ws_accept_key(key);
    assert!(
        hdr.contains(&format!("Sec-WebSocket-Accept: {expected_accept}")),
        "missing or invalid Sec-WebSocket-Accept header:\n{hdr}"
    );
    s
}

fn ws_send_msg(stream: &mut TcpStream, msg: &ServerMessage) {
    let encoded = msg.encode().unwrap();
    ws_write_client_frame(stream, 0x2, [0x42, 0x19, 0x87, 0xA5], &encoded).unwrap();
}

fn ws_recv_msg(stream: &mut TcpStream) -> ServerMessage {
    loop {
        match ws_read_frame(stream, false).unwrap() {
            Some(WsFrame::Binary(bytes)) => return ServerMessage::decode(&bytes).unwrap(),
            Some(WsFrame::Ping(p)) => {
                ws_write_client_frame(stream, 0xA, [1, 2, 3, 4], &p).unwrap();
            }
            None => continue,
            other => panic!("unexpected WS frame: {other:?}"),
        }
    }
}

#[test]
fn serve_cli_end_to_end_http_security_ws_nes_psp_and_clean_shutdown() {
    let tmp = unique_temp_dir("e2e");
    let roms_dir = tmp.join("roms");
    let saves_dir = tmp.join("saves");
    let fw_dir = tmp.join("firmware");
    let web_dir = tmp.join("web");
    fs::create_dir_all(&roms_dir).unwrap();
    fs::create_dir_all(&saves_dir).unwrap();
    fs::create_dir_all(&fw_dir).unwrap();
    fs::create_dir_all(&web_dir).unwrap();

    fs::write(roms_dir.join("cli_smoke.nes"), build_synthetic_nes_rom()).unwrap();
    fs::write(
        web_dir.join("index.html"),
        b"<!doctype html><title>wasmulator-serve-cli-test</title>",
    )
    .unwrap();
    fs::write(tmp.join("outside_secret.txt"), b"must-not-escape-jail").unwrap();

    let custom_origin = "https://custom.wasmulator.test";
    let child = Command::new(env!("CARGO_BIN_EXE_wasmulator"))
        .args([
            "serve",
            "--port",
            "0",
            "--print-ready-json",
            "--roms-dir",
            roms_dir.to_str().unwrap(),
            "--saves-dir",
            saves_dir.to_str().unwrap(),
            "--firmware-dir",
            fw_dir.to_str().unwrap(),
            "--serve-web",
            web_dir.to_str().unwrap(),
            "--rewind-mb",
            "128",
            "--allow-origin",
            custom_origin,
        ])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("failed to spawn wasmulator serve");

    let mut guard = ChildGuard::new(child);
    let _pid = guard.id();
    let stdout = guard.take_stdout();
    let mut stderr = guard.take_stderr();

    // 1. Parse single-line readiness JSON from stdout.
    let mut stdout_reader = BufReader::new(stdout);
    let mut ready_line = String::new();
    let n = stdout_reader
        .read_line(&mut ready_line)
        .expect("failed to read ready JSON line");
    assert!(n > 0, "wasmulator serve exited before emitting ready JSON");

    let ready: serde_json::Value =
        serde_json::from_str(ready_line.trim()).expect("invalid ready JSON");
    assert_eq!(ready["event"], "ready");
    assert_eq!(ready["hostKind"], "rust-cli");
    assert_eq!(ready["protocolVersion"], 1);
    assert_eq!(ready["rewindCapMb"], 128);
    assert_eq!(ready["allowLan"], false);
    assert_eq!(ready["serveWeb"], true);

    let port = ready["port"].as_u64().expect("port must be u16") as u16;
    assert!(port > 0, "ephemeral port must be non-zero");
    let token = ready["token"].as_str().expect("token string").to_string();
    assert_eq!(token.len(), 22, "expected 128-bit base64url token");
    assert_eq!(ready["addr"], format!("127.0.0.1:{port}"));
    assert_eq!(ready["wsUrl"], format!("ws://127.0.0.1:{port}/ws"));
    assert_eq!(
        ready["pairingUrl"],
        format!("http://localhost:{port}/#server=127.0.0.1:{port}&token={token}")
    );
    assert_eq!(ready["webUrl"], format!("http://localhost:{port}"));

    let native_jit_expected = LocalServerConfig::default().prefer_cranelift;
    let expected_jit_str = if native_jit_expected {
        "cranelift"
    } else {
        "ir-interpreter"
    };
    assert_eq!(ready["jitBackend"], expected_jit_str);
    assert!(!ready["gpuBackend"].as_str().unwrap_or("").is_empty());

    let addr: SocketAddr = ready["addr"].as_str().unwrap().parse().unwrap();

    // 2. HTTP /health, --serve-web COOP/COEP headers, traversal 403, bad Host/Origin 403.
    let health = raw_http_exchange(
        addr,
        &format!("GET /health HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\n\r\n"),
    );
    assert!(health.starts_with("HTTP/1.1 200 OK"), "health: {health}");
    assert!(health.contains("\"protocol\":\"LocalServerProtocol/1\""));
    assert!(health.contains("\"status\":\"ready\""));
    assert!(health.contains("\"ok\":true"));
    assert!(health.contains("\"hostKind\":\"rust-cli\""));
    assert!(health.contains("\"serveWeb\":true"));

    let spa = raw_http_exchange(
        addr,
        &format!("GET / HTTP/1.1\r\nHost: localhost:{port}\r\n\r\n"),
    );
    assert!(spa.starts_with("HTTP/1.1 200 OK"), "spa: {spa}");
    assert!(spa.contains("Cross-Origin-Opener-Policy: same-origin"));
    assert!(spa.contains("Cross-Origin-Embedder-Policy: require-corp"));
    assert!(spa.contains("wasmulator-serve-cli-test"));

    let traversal = raw_http_exchange(
        addr,
        &format!("GET /../outside_secret.txt HTTP/1.1\r\nHost: localhost:{port}\r\n\r\n"),
    );
    assert!(
        traversal.starts_with("HTTP/1.1 403"),
        "expected 403 on traversal, got: {traversal}"
    );

    let bad_host = raw_http_exchange(
        addr,
        &format!("GET /health HTTP/1.1\r\nHost: evil.example:{port}\r\n\r\n"),
    );
    assert!(
        bad_host.starts_with("HTTP/1.1 403"),
        "expected 403 on bad Host, got: {bad_host}"
    );

    let missing_origin = raw_http_exchange(
        addr,
        &format!(
            "GET /ws HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Key: abc\r\nSec-WebSocket-Version: 13\r\n\r\n"
        ),
    );
    assert!(
        missing_origin.starts_with("HTTP/1.1 403"),
        "expected 403 on missing Origin, got: {missing_origin}"
    );

    let bad_origin = raw_http_exchange(
        addr,
        &format!(
            "GET /ws HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nOrigin: https://evil.example\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Key: abc\r\nSec-WebSocket-Version: 13\r\n\r\n"
        ),
    );
    assert!(
        bad_origin.starts_with("HTTP/1.1 403"),
        "expected 403 on disallowed Origin, got: {bad_origin}"
    );

    // 3. Real RFC 6455 WebSocket handshake with custom `--allow-origin` + `Hello` / `AuthOk`.
    let mut ws = connect_ws_client(addr, custom_origin);
    ws_send_msg(
        &mut ws,
        &ServerMessage::Hello(HelloPayload {
            protocol_version: 1,
            token: token.clone(),
            client_name: String::from("serve-cli-e2e"),
            supports_web_codecs_h264: false,
            supports_web_codecs_av1: false,
        }),
    );
    let auth_ok = match ws_recv_msg(&mut ws) {
        ServerMessage::AuthOk(ok) => ok,
        other => panic!("expected AuthOk, got {other:?}"),
    };
    assert_eq!(auth_ok.protocol_version, 1);
    assert_eq!(auth_ok.host_kind, HostKind::RustCli);
    assert_eq!(auth_ok.rewind_cap_mb, 128);
    assert!(auth_ok.has_local_library);
    assert!(auth_ok.available_systems.iter().any(|s| s == "nes"));
    assert!(auth_ok.available_systems.iter().any(|s| s == "psp"));
    assert_eq!(
        auth_ok.jit_backend,
        if native_jit_expected {
            JitBackendKind::Cranelift
        } else {
            JitBackendKind::IrInterpreter
        }
    );

    // 4. Verify consumed one-time pairing token CANNOT be reused.
    {
        let mut ws_replay = connect_ws_client(addr, custom_origin);
        ws_send_msg(
            &mut ws_replay,
            &ServerMessage::Hello(HelloPayload {
                protocol_version: 1,
                token: token.clone(),
                client_name: String::from("replay-attacker"),
                ..Default::default()
            }),
        );
        match ws_recv_msg(&mut ws_replay) {
            ServerMessage::Error(err) => assert_eq!(err.code, "AUTH_FAILED"),
            other => panic!("expected AUTH_FAILED on pairing token reuse, got {other:?}"),
        }
    }

    // 5. `list_library` finds our jailed NES ROM.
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
        other => panic!("expected ControlResp for list_library, got {other:?}"),
    };
    assert!(lib_resp.ok, "list_library failed: {:?}", lib_resp.error);
    let items = lib_resp.result.unwrap()["items"]
        .as_array()
        .unwrap()
        .clone();
    assert_eq!(items.len(), 1);
    assert_eq!(items[0]["path"], "cli_smoke.nes");
    assert_eq!(items[0]["inferredSystem"], "nes");

    // 6. `load_system` NES from jailed `--roms-dir`, step 3 frames, receive Video + Audio + FrameMeta.
    ws_send_msg(
        &mut ws,
        &ServerMessage::ControlReq(ControlReqPayload::new(
            2,
            ControlOp::LoadSystem,
            serde_json::json!({ "system": "nes", "path": "cli_smoke.nes" }),
        )),
    );
    match ws_recv_msg(&mut ws) {
        ServerMessage::ControlResp(r) => assert!(r.ok, "NES load failed: {:?}", r.error),
        other => panic!("expected ControlResp for NES load, got {other:?}"),
    }

    for seq in 1..=3u32 {
        ws_send_msg(
            &mut ws,
            &ServerMessage::InputPacket(InputPacket {
                input_seq: seq,
                client_ts_us: seq as u64 * 16_667,
                frame: InputFrame::neutral(),
            }),
        );
        match ws_recv_msg(&mut ws) {
            ServerMessage::VideoPacket(v) => {
                assert_eq!(v.header.frame_seq, seq);
                assert_eq!(v.header.display_id, 0);
                assert_eq!(v.header.width, 256);
                assert_eq!(v.header.height, 240);
            }
            other => panic!("expected NES VideoPacket, got {other:?}"),
        }
        match ws_recv_msg(&mut ws) {
            ServerMessage::AudioPacket(a) => {
                assert_eq!(a.frame_seq, seq);
                assert_eq!(a.sample_rate, 48_000);
                assert_eq!(a.channels, 2);
            }
            other => panic!("expected NES AudioPacket, got {other:?}"),
        }
        match ws_recv_msg(&mut ws) {
            ServerMessage::FrameMeta(fm) => {
                assert_eq!(fm.frame_seq, seq);
                assert!(fm.cycles_executed > 0);
                assert_eq!(fm.rewind_cap_kib, 128 * 1024);
            }
            other => panic!("expected NES FrameMeta, got {other:?}"),
        }
    }

    // 7. `load_system` PSP (synthetic smoke ELF), step 3 frames, verify live Cranelift JIT mode!
    ws_send_msg(
        &mut ws,
        &ServerMessage::ControlReq(ControlReqPayload::new(
            3,
            ControlOp::LoadSystem,
            serde_json::json!({ "system": "psp", "syntheticSmoke": true }),
        )),
    );
    match ws_recv_msg(&mut ws) {
        ServerMessage::ControlResp(r) => assert!(r.ok, "PSP load failed: {:?}", r.error),
        other => panic!("expected ControlResp for PSP load, got {other:?}"),
    }

    for seq in 1..=3u32 {
        ws_send_msg(
            &mut ws,
            &ServerMessage::InputPacket(InputPacket {
                input_seq: seq,
                client_ts_us: seq as u64 * 16_667,
                frame: InputFrame::neutral(),
            }),
        );
        match ws_recv_msg(&mut ws) {
            ServerMessage::VideoPacket(v) => {
                assert_eq!(v.header.frame_seq, seq);
                assert_eq!(v.header.display_id, 0);
                assert_eq!(v.header.width, 480);
                assert_eq!(v.header.height, 272);
            }
            other => panic!("expected PSP VideoPacket, got {other:?}"),
        }
        match ws_recv_msg(&mut ws) {
            ServerMessage::AudioPacket(a) => {
                assert_eq!(a.frame_seq, seq);
                assert_eq!(a.sample_rate, 48_000);
                assert_eq!(a.channels, 2);
            }
            other => panic!("expected PSP AudioPacket, got {other:?}"),
        }
        match ws_recv_msg(&mut ws) {
            ServerMessage::FrameMeta(fm) => {
                assert_eq!(fm.frame_seq, seq);
                assert!(fm.cycles_executed > 0);
                assert_eq!(
                    fm.jit_mode,
                    if native_jit_expected {
                        JitMode::Cranelift
                    } else {
                        JitMode::Ir
                    }
                );
            }
            other => panic!("expected PSP FrameMeta, got {other:?}"),
        }
    }

    // 8. Close WebSocket cleanly and trigger graceful Ctrl-C (SIGINT) shutdown.
    let _ = ws_write_client_frame(&mut ws, 0x8, [0, 0, 0, 0], &1000u16.to_be_bytes());
    drop(ws);

    let exit_status = guard.wait_after_signal("-INT");
    #[cfg(unix)]
    assert!(
        exit_status.success(),
        "expected clean exit code 0 on SIGINT, got {exit_status}"
    );

    let mut stderr_text = String::new();
    let _ = stderr.read_to_string(&mut stderr_text);
    assert!(
        stderr_text.contains("wasmulator Local Native Server"),
        "expected startup banner on stderr, got:\n{stderr_text}"
    );
    assert!(
        stderr_text.contains(&token),
        "expected pairing token in startup banner"
    );
    #[cfg(unix)]
    assert!(
        stderr_text.contains("wasmulator serve stopped cleanly."),
        "expected clean shutdown log on stderr, got:\n{stderr_text}"
    );

    // Port must no longer accept connections after shutdown.
    assert!(
        TcpStream::connect_timeout(&addr, Duration::from_millis(200)).is_err(),
        "server port remained open after clean shutdown"
    );

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn serve_cli_no_native_jit_and_allow_lan_warning_with_sigterm_shutdown() {
    let child = Command::new(env!("CARGO_BIN_EXE_wasmulator"))
        .args([
            "serve",
            "--port",
            "0",
            "--print-ready-json",
            "--no-native-jit",
            "--allow-lan",
        ])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("failed to spawn wasmulator serve");

    let mut guard = ChildGuard::new(child);
    let stdout = guard.take_stdout();
    let mut stderr = guard.take_stderr();

    let mut stdout_reader = BufReader::new(stdout);
    let mut ready_line = String::new();
    stdout_reader.read_line(&mut ready_line).unwrap();

    let ready: serde_json::Value =
        serde_json::from_str(ready_line.trim()).expect("invalid ready JSON");
    assert_eq!(ready["event"], "ready");
    assert_eq!(ready["hostKind"], "rust-cli");
    assert_eq!(ready["jitBackend"], "ir-interpreter");
    assert_eq!(ready["allowLan"], true);
    assert_eq!(ready["serveWeb"], false);

    let port = ready["port"].as_u64().unwrap() as u16;
    let token = ready["token"].as_str().unwrap().to_string();
    assert_eq!(
        ready["pairingUrl"],
        format!("#server=127.0.0.1:{port}&token={token}")
    );
    assert!(ready.get("webUrl").is_none());

    let loopback_addr: SocketAddr = format!("127.0.0.1:{port}").parse().unwrap();
    let origin = format!("http://127.0.0.1:{port}");
    let mut ws = connect_ws_client(loopback_addr, &origin);
    ws_send_msg(
        &mut ws,
        &ServerMessage::Hello(HelloPayload {
            protocol_version: 1,
            token,
            client_name: String::from("no-jit-test"),
            ..Default::default()
        }),
    );
    let auth_ok = match ws_recv_msg(&mut ws) {
        ServerMessage::AuthOk(ok) => ok,
        other => panic!("expected AuthOk, got {other:?}"),
    };
    assert_eq!(auth_ok.jit_backend, JitBackendKind::IrInterpreter);

    ws_send_msg(
        &mut ws,
        &ServerMessage::ControlReq(ControlReqPayload::new(
            1,
            ControlOp::LoadSystem,
            serde_json::json!({ "system": "psp", "syntheticSmoke": true }),
        )),
    );
    match ws_recv_msg(&mut ws) {
        ServerMessage::ControlResp(r) => assert!(r.ok, "PSP load failed: {:?}", r.error),
        other => panic!("expected ControlResp, got {other:?}"),
    }

    ws_send_msg(
        &mut ws,
        &ServerMessage::InputPacket(InputPacket {
            input_seq: 1,
            client_ts_us: 16_667,
            frame: InputFrame::neutral(),
        }),
    );
    let fm = loop {
        match ws_recv_msg(&mut ws) {
            ServerMessage::FrameMeta(fm) => break fm,
            ServerMessage::VideoPacket(_) | ServerMessage::AudioPacket(_) => {}
            other => panic!("unexpected msg: {other:?}"),
        }
    };
    assert_eq!(fm.jit_mode, JitMode::Ir);
    drop(ws);

    let status = guard.wait_after_signal("-TERM");
    #[cfg(unix)]
    assert!(
        status.success(),
        "expected clean exit code 0 on SIGTERM, got {status}"
    );

    let mut stderr_text = String::new();
    let _ = stderr.read_to_string(&mut stderr_text);
    assert!(
        stderr_text.contains("WARNING: --allow-lan ENABLED"),
        "expected prominent --allow-lan security warning on stderr, got:\n{stderr_text}"
    );
}

#[cfg(all(feature = "sys-psp", feature = "native-jit"))]
#[test]
fn cli_psp_run_and_bench_support_native_jit_with_bit_exact_frame_hash() {
    let stage1 = Command::new(env!("CARGO_BIN_EXE_wasmulator"))
        .args(["run", "--system", "psp", "--frames", "32"])
        .output()
        .expect("failed to execute wasmulator run stage1");
    assert!(
        stage1.status.success(),
        "stage1 run failed: {}",
        String::from_utf8_lossy(&stage1.stderr)
    );
    let s1_out = String::from_utf8(stage1.stdout).unwrap();

    let stage2b = Command::new(env!("CARGO_BIN_EXE_wasmulator"))
        .args(["run", "--system", "psp", "--native-jit", "--frames", "32"])
        .output()
        .expect("failed to execute wasmulator run --native-jit");
    assert!(
        stage2b.status.success(),
        "stage2b run failed: {}",
        String::from_utf8_lossy(&stage2b.stderr)
    );
    let s2_out = String::from_utf8(stage2b.stdout).unwrap();

    let extract_hash = |s: &str| -> String {
        s.split_whitespace()
            .find(|tok| tok.starts_with("frame_xxhash64="))
            .expect("missing frame_xxhash64 in RUN output")
            .to_string()
    };
    assert_eq!(
        extract_hash(&s1_out),
        extract_hash(&s2_out),
        "Stage 1 vs Stage 2B Cranelift frame hash mismatch:\nS1: {s1_out}\nS2B: {s2_out}"
    );

    let bench = Command::new(env!("CARGO_BIN_EXE_wasmulator"))
        .args([
            "bench",
            "--system",
            "psp",
            "--native-jit",
            "--frames",
            "20",
            "--warmup",
            "5",
        ])
        .output()
        .expect("failed to execute wasmulator bench --native-jit");
    assert!(
        bench.status.success(),
        "bench --native-jit failed: {}",
        String::from_utf8_lossy(&bench.stderr)
    );
    let bench_out = String::from_utf8(bench.stdout).unwrap();
    assert!(
        bench_out.contains("BENCH [psp]:"),
        "unexpected bench output: {bench_out}"
    );
}
