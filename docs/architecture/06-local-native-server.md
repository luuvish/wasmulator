# Local Native Server, Host `wgpu` & Cranelift JIT Specification

> **Status: Implemented (`[Phase 5.5]` Complete — 4-Tier Clean Architecture)** — All 26 currently implemented systems (`sys-nes` .. `sys-fmtowns` + `sys-32x` + `sys-mcd`; v1 5/5 + Wave 1 11/11 + Wave 2 10/15 Complete) run natively over the cleanly separated Tier-3 host stack (`crates/host/{engine,renderer-wgpu,server,server-napi}`) via both `wasmulator serve` (Pure Rust CLI) and `@wasmulator/server` (Node.js `napi-rs`), with live Stage 2B Cranelift JIT (`crates/core/jit-native`) wired into `cpu-mips-allegrex` / `sys-psp`, `cpu-mips-vr4300i` / `sys-n64`, `cpu-sh4` / `sys-dc`, `cpu-sh2` / `sys-saturn` & `sys-32x`, and `cpu-x86` / `sys-dos` & `sys-fmtowns`, host `wgpu` 3D pipelines active through `SHADER_SATURN_VDP1` (`ShaderPipelineId = 6`, distorted quads, Gouraud, mesh, Virtual RTT), dual-display `display_id = 1` (NDS bottom screen & `48×32` VMU LCD), and `apps/web` `LocalServerCore` + `<wmul-server-panel>` + 3-channel release & Homebrew packaging active.

Implemented in **Phase 5.5** (completing the v1 + native server platform foundation ahead of Phases 20–25), the optional **Local Native Server** keeps `apps/web` as wasmulator's single zero-install browser frontend while unlocking 64-bit native execution (`>4 GiB` address space and multi-GiB optical media), native OS multi-threading, **Cranelift** ARM64/x86-64 machine-code JIT (`crates/core/jit-native`), and standalone unified native **`wgpu`** (`crates/host/renderer-wgpu`, Metal / Vulkan / DX12) GPU rendering across all **35 target systems**.

Pure in-browser `wasm32 + simd128` execution remains a permanent first-class zero-install mode: inside `apps/web`, a single `CoreInstance` interface transparently abstracts both **`WasmHybridCore`** (in-browser Web Worker `.wasm`) and **`LocalServerCore`** (localhost WebSocket speaking `LocalServerProtocol v1`).

---

## 1. Architecture Overview & Dual First-Class Server Hosts

Both official server hosts wrap the **exact same shared Tier-3 Rust host stack (`crates/host/engine`, `crates/host/renderer-wgpu`, `crates/host/server`)** and expose the **100% identical wire protocol (`LocalServerProtocol v1`)**, so `apps/web` connects identically regardless of which host binary the user launches:

```text
+-------------------------------------------------------------------------------+
| Tier 4 Frontend: apps/web (Vite + Pure Vanilla TypeScript)                    |
|  - Served from GitHub/Cloudflare Pages (HTTPS) OR --serve-web (localhost HTTP)|
|  - Unified CoreInstance abstraction (`apps/web/src/server/`):                 |
|      [Mode 1: Pure WASM]    WasmHybridCore  -> Web Worker (sys-*.wasm)        |
|      [Mode 2: Local Server] LocalServerCore -> ws://127.0.0.1:<port>          |
|  - Canvas Presenter (Raw/LZ4 dirty-tile OR WebCodecs H.264/AV1 VideoDecoder)  |
|  - AudioWorklet (48 kHz PCM ring buffer) + 4P Gamepad/Rumble + Secondary LCD  |
+---------------------------------------+---------------------------------------+
                                        |  LocalServerProtocol v1 (ws://127.0.0.1)
                                        |  One-Time Pairing Token + Origin Gate
+---------------------------------------v---------------------------------------+
| Tier 4 Dual First-Class Local Server Hosts (100% Identical Wire Protocol)     |
|  1. Pure Rust Single Binary : apps/cli (`wasmulator serve [--serve-web]`)     |
|     (zero Node.js dependency, zero FFI overhead; Cargo feature `server`)      |
|  2. Node.js napi-rs Package : apps/server (npm `@wasmulator/server`, bin      |
|     `wasmulator-server`, `startServer()`, prebuilt `.node` via `npx`)         |
+---------------------------------------+---------------------------------------+
                                        |  static Rust / thin `host/server-napi`
+---------------------------------------v---------------------------------------+
| Tier 3: Cleanly Separated Native Host Stack (`crates/host/*`, 4 Crates)       |
|  - crates/host/server (`wasmulator-local-server`, `#![forbid(unsafe_code)]`): |
|    127.0.0.1 RFC 6455 WS & `--serve-web` HTTP, Auth/Origin/Jail Security,     |
|    `LocalServerProtocol v1`, Adaptive Raw/LZ4 & WebCodecs Video Transport,    |
|    48 kHz PCM Streamer, composing `host/engine` + `host/renderer-wgpu`        |
|  - crates/host/engine (`wasmulator-native-engine`, zero wgpu/net deps):       |
|    Shared 26–35 native system factory (shared by `apps/cli` & `host/server`), |
|    Cranelift wiring (`crates/core/jit-native`), 0-copy `std::fs::File` &      |
|    save storage, 256–512 MiB Dirty-Page Rewind                                |
|  - crates/host/renderer-wgpu (`wasmulator-renderer-wgpu`, only `core/api`):   |
|    Standalone pure `wgpu` Metal/Vulkan/DX12 2D/3D (`WGP1`) renderer +         |
|    deterministic software fallback (zero `systems/*` or network deps)         |
|  - crates/host/server-napi (`wasmulator-server-napi`):                        |
|    Thin `napi-rs` `.node` FFI binding over `crates/host/server`               |
+-------------------------------------------------------------------------------+
```

### Component Responsibilities (`[Phase 5.5]` Implemented)

| Crate / App | Status | Role |
| --- | :---: | --- |
| **`crates/host/engine`** (`wasmulator-native-engine`) | `[Phase 5.5]` | Shared native 26–35 system factory (`#![forbid(unsafe_code)]`, zero `wgpu`/network deps): Cranelift wiring (`sys-psp`, `sys-n64`, `sys-dc`, `sys-saturn`, `sys-32x`, `sys-dos`, `sys-fmtowns`), 0-copy `HostFileBlockStorage` (`std::fs::File`) & `GrowableHostSaveStorage`, 64 MiB LRU cache, and 256–512 MiB Rewind capacity constants — consumed directly by both `apps/cli` and `crates/host/server`. |
| **`crates/host/renderer-wgpu`** (`wasmulator-renderer-wgpu`) | `[Phase 5.5]` | Standalone pure-Rust `wgpu` Metal/Vulkan/DX12 2D/3D (`WGP1`: `SHADER_NDS_3D`, `SHADER_PSP_GU`, `SHADER_PSX_3D`, `SHADER_N64_RDP` HLE + `"RDP1"` Compute LLE, `SHADER_DC_PVR2` OIT + 2-volume Modifier Volumes, and `SHADER_SATURN_VDP1` Virtual RTT) renderer (`#![forbid(unsafe_code)]`) with deterministic software fallback, 4 built-in 2D WGSL shaders + `.wshader.json` fallback; depends **only** on `crates/core/api` (zero `systems/*` or networking deps). |
| **`crates/host/server`** (`wasmulator-local-server`) | `[Phase 5.5]` | Pure local server (`#![forbid(unsafe_code)]`) composing `host/engine` + `host/renderer-wgpu`: RFC 6455 WebSocket & `--serve-web` HTTP server, `GET /health` (`{"protocol":"LocalServerProtocol/1","status":"ready"}`), one-time pairing token & Host/Origin/directory-jail validation, adaptive Tier A Raw/LZ4 & Tier B hardware encoder, 48 kHz PCM streamer, 128B `InputFrame` receiver, Dual Media Source, and `LocalServerProtocol v1` codec. |
| **`crates/host/server-napi`** (`wasmulator-server-napi`) | `[Phase 5.5]` | Thin `napi-rs` 3.x `.node` FFI binding over `crates/host/server` exporting `startServer()`, `protocolVersion()`, `availableSystems()`, and `NativeServerHandle` (pinned to `HostKind::NapiNode`). |
| **`crates/core/jit-native`** (`wasmulator-jit-native`) | `[Phase 5.5]` | Tier-0 native 64-bit Stage 2B JIT backend behind `BlockExecutor` powered by pure-Rust **Cranelift** (`Apache-2.0 WITH LLVM-exception`) targeting `x86_64` and `aarch64`, wired live into `cpu-mips-allegrex` / `sys-psp`, `cpu-mips-vr4300i` / `sys-n64`, `cpu-sh4` / `sys-dc`, `cpu-sh2` / `sys-saturn` & `sys-32x`, and `cpu-x86` / `sys-dos` & `sys-fmtowns`. |
| **`apps/cli`** (`wasmulator serve`) | `[Phase 5.5]` | **Host #1 (Pure Rust Single Binary)**: Consumes `host/engine` + `host/server` (Cargo feature `server`) to expose `wasmulator serve` with zero Node.js runtime dependency and zero FFI overhead; includes `--serve-web [DIR]` to serve `apps/web` locally on `http://localhost:<port>` with COOP/COEP headers. |
| **`apps/server`** (`@wasmulator/server`) | `[Phase 5.5]` | **Host #2 (Node.js `napi-rs` Server)**: Zero-runtime-dependency npm package wrapping `crates/host/server-napi` with CLI bin `wasmulator-server` (`npx @wasmulator/server [--serve-web]`), JS/TS API (`startServer()`), and 5 prebuilt platform `.node` packages (`@wasmulator/server-{darwin-arm64,darwin-x64,linux-x64-gnu,linux-arm64-gnu,win32-x64-msvc}`). |
| **`apps/web`** (`LocalServerCore`) | `[Phase 5.5]` | Implements unified `CoreInstance` (`WasmHybridCore` & `LocalServerCore` in `apps/web/src/server/`) and `<wmul-server-panel>` over `LocalServerProtocol v1`, rendering adaptive Raw/LZ4 dirty tiles or `WebCodecs` H.264/AV1 frames onto the existing canvas, feeding 48 kHz PCM into `AudioWorklet`, and forwarding 128B `InputFrame` / drag-and-drop chunks. |

---

## 2. Hybrid Browser Connection & Security Model

Running a native process accessible to a web browser requires strict defense-in-depth against cross-site WebSocket hijacking (CSWSH), DNS rebinding, mixed-content breakage, and unauthorized filesystem access:

1. **Strict Loopback Binding (`127.0.0.1` Default)**:
   - Both `wasmulator serve` and `@wasmulator/server` bind strictly to `127.0.0.1:<port>` (default port `17890` or ephemeral `--port 0`).
   - Binding to `0.0.0.0` or LAN interfaces is **forbidden by default** and requires an explicit opt-in flag (`--allow-lan`) accompanied by a prominent terminal warning.
   - `GET /health` responds on loopback with `{"protocol":"LocalServerProtocol/1","status":"ready"}`.
2. **One-Time Pairing Token + Strict Origin Allowlist**:
   - On launch, the server generates a cryptographically random one-time pairing token (minimum 128 bits of entropy, base64url-encoded) and prints a copyable pairing code / one-click URL.
   - During the HTTP → WebSocket upgrade, `crates/host/server` enforces:
     - **Host Header Check**: Rejects any request whose `Host` header is not `127.0.0.1:<port>` or `localhost:<port>` (defeating DNS rebinding).
     - **Strict `Origin` Allowlist**: Accepts only official static SPA origins (GitHub Pages / Cloudflare Pages deployment URLs), `http://localhost:<port>`, `http://127.0.0.1:<port>`, and explicit user `--allow-origin <origin>` entries. Missing or mismatched `Origin` headers are rejected with `403 Forbidden`.
     - **One-Time Token Handshake**: The initial `Hello` frame must present the active pairing token (verified in constant time). Once paired, the one-time token is immediately invalidated and replaced by an ephemeral per-session token (a fresh pairing token is generated upon disconnect or user reset). If passed via URL fragment (`#server=127.0.0.1:<port>&token=<tok>`), `apps/web` (`parseServerFragment`) strips the fragment immediately via `history.replaceState` so tokens never linger in browser history or logs.
3. **Hybrid Connection & `--serve-web` (Safari Compatibility)**:
   - **Direct HTTPS → Loopback (`ws://127.0.0.1:<port>`)**: Modern Chromium and Firefox permit a static HTTPS SPA (`apps/web`) to open `ws://127.0.0.1:<port>` directly because `127.0.0.1` is a potentially trustworthy loopback context.
   - **Local Static Serving (`--serve-web`)**: Safari and browsers/environments with strict HTTPS → `ws://` mixed-content blocking cannot open plaintext loopback WebSockets from an HTTPS page. Passing `--serve-web` to either `wasmulator serve --serve-web` or `npx @wasmulator/server --serve-web` serves the bundled static `apps/web` assets directly over `http://localhost:<port>` (sending `Cross-Origin-Opener-Policy: same-origin` and `Cross-Origin-Embedder-Policy: require-corp` headers), making the SPA and WebSocket strictly same-origin with zero self-signed certificate prompts.
4. **Jailed Local Directory Access**:
   - Local ROM, save, state, and firmware paths are restricted exclusively to explicitly configured root directories (`--roms-dir`, `--saves-dir`, `--firmware-dir`).
   - All client-requested paths are canonicalized against the configured root; any `..` traversal, absolute path injection, or symlink escaping outside the jail is rejected cleanly.

---

## 3. `LocalServerProtocol v1` Wire Specification (`crates/host/server`)

`LocalServerProtocol v1` multiplexes low-latency binary frames (hot per-frame I/O) and compact control messages over a single authenticated local WebSocket connection (binary framing header: `u8 msg_type | u8 flags | u16 channel | u32 payload_len`):

| Channel / Message Group | Direction | Payload & Contract |
| --- | :---: | --- |
| **Session Control** (`Hello`, `AuthOk`, `ListLibrary`, `LoadSystem`, `Reset`, `SetConfig`, `SaveState`, `LoadState`, `SyncCheats`, `RewindOp`, `DebugRpc`) | Bidirectional | Compact JSON / TLV frames mirroring `crates/core/api` (`SystemDescriptor`, `.wstate` `WMLT` bytes, `CheatTable`, `DebugInspector` snapshots, local ROM/firmware directory listings). |
| **Input Frame** (`InputPacket`) | Browser → Server | Canonical **128-byte `InputFrame`** ([`01-core-api.md`](01-core-api.md)) + `u32 input_seq` + `u64 client_ts_us`. Zero serialization overhead; 4P digital + 6 analog axes + keyboard matrix + pointer/touch + mic. |
| **Telemetry & Haptics** (`FrameMeta`) | Server → Browser | Per-frame `[(u8, u8); 4]` 4P **Rumble** intensities (for Web Gamepad `vibrationActuator`), emulation `core_ms`, `gpu_ms`, `encode_ms`, active JIT mode (`IR` / `Cranelift`), active video tier (`RawLZ4` / `H264` / `AV1`), and Rewind buffer usage. |
| **Video Frame** (`VideoPacket`) | Server → Browser | Multi-display (`display_id = 0` primary; `display_id = 1` NDS/3DS bottom screen or Dreamcast VMU `48×32` LCD) header (`frame_seq`, `display_id`, `width`, `height`, `codec`, `tile_count`) + Adaptive Local Video payload (Section 4). |
| **Audio PCM** (`AudioPacket`) | Server → Browser | Uncompressed **48,000 Hz stereo PCM** (`f32` or lossless `i16`) emitted by `crates/core/runtime`'s 16-tap+ SIMD windowed-Sinc DRC resampler; browser sends periodic `AudioWatermark` fill-level reports to maintain smooth loopback DRC pacing. |
| **Browser Drag-and-Drop Chunks** (`BlockReadReq` / `BlockReadResp`) | Bidirectional | Synchronous-to-core 64 KiB random-access block requests serviced by `apps/web` (`FileReaderSync` / `Blob.slice`) into `host/server`'s LRU cache when the user drops a large local file directly into the browser tab instead of picking from `--roms-dir`. |

---

## 4. Standalone Unified Host `wgpu` Render Pipeline & Adaptive Local Frame Transport

### A. Unified All-Systems Native `wgpu` Rendering (`crates/host/renderer-wgpu`)
Whenever `apps/web` is connected to the Local Native Server, **ALL systems (all 35 engines — 2D and 3D)** render natively on the host GPU via standalone pure-Rust **`crates/host/renderer-wgpu`** (Metal on macOS, Vulkan on Linux/Windows, DirectX 12 on Windows):

- **Single WGSL Shader Codebase**: `crates/host/renderer-wgpu` executes the exact same WGSL presentation shaders (`Nearest Integer`, `Sharp-Bilinear`, `Lightweight CRT`, `LCD Dot Grid`, and single-pass `.wshader.json` custom shaders) and per-system 3D shader pipelines (**active `ShaderPipelineId` `0..=6`**: `Present2D`, `SHADER_NDS_3D`, `SHADER_PSP_GU`, `SHADER_PSX_3D`, `SHADER_N64_RDP` [HLE + `"RDP1"` Compute LLE], `SHADER_DC_PVR2` [OIT + 2-volume Modifier Volumes], `SHADER_SATURN_VDP1` [distorted quads, Gouraud, mesh, Virtual RTT]; **reserved `7..=10`**: `SHADER_3DS_PICA200`, `SHADER_GC_GX`, `SHADER_PS2_GS`, `SHADER_VITA_GXM`).
- **Zero Coupling**: Because `wasmulator-renderer-wgpu` depends **only** on `wasmulator-core-api` (zero `systems/*`, `host/engine`, or network dependencies), the same renderer crate is directly reusable by `crates/host/server`, future CLI GPU oracles, and future native desktop UIs.
- **Eliminating Browser WebGPU Variance & Unlocking Wave 3 GPU Features**: Native `wgpu` bypasses browser WebGPU sandbox limits and unlocks hardware capabilities critical for Wave 3 Next-Gen 3D targets:
  - **`framebuffer fetch` / programmable blending & dual-source blending** (required for PlayStation 2 GS eDRAM alpha/CLUT reinterpretation, 3DS PICA200 TEV, and GameCube GX TEV).
  - **Native compute shaders & storage textures** (N64 parallel LLE RDP, PS2 GS page/block swizzle & format reinterpretation, dynamic texture decoding).
  - **64-bit VRAM headroom & persistent shader pipeline disk caches** (eliminating pipeline compilation stutter when transpiling 3DS PICA200 and PS Vita GXM binary shaders to WGSL/SPIR-V).
  - **Official `1×–4×` internal 3D scaling** with GPU→GPU virtual render targets and async readback caches kept strictly on the host GPU.

### B. Adaptive Local Video Transport
After `crates/host/renderer-wgpu` finishes rendering a frame, `crates/host/server` selects the optimal local loopback transport automatically based on output resolution (with a user-accessible manual override in `<wmul-server-panel>` / `<wmul-toolbar>`):

| Transport Tier | Automatic Selection Trigger | Encoding / Browser Decode Path | Latency & Visual Fidelity |
| --- | --- | --- | --- |
| **Tier A: Lossless Raw / LZ4 Dirty-Tile** | **`1×` / low-res (`≤ 640×480`)** — or manual **"Lossless Raw"** toggle at any resolution | Compares 32×32 tiles against prior frame; transmits changed tiles raw or `lz4_flex`-compressed (`MIT`). Browser blits tiles directly onto Canvas (`ImageData` / WebGPU texture upload). | **`< 0.5 ms`** loopback round-trip; **100% pixel-exact** (zero chroma subsampling, zero compression artifacts for 8/16/32-bit pixel art & `1×` 3D). |
| **Tier B: Low-Latency Hardware H.264 / AV1 → `WebCodecs`** | **`2×–4×` / high-res (`> 640×480` / HD)** | Host hardware encoder (macOS VideoToolbox, Linux NVENC/VA-API/AMF, Windows Media Foundation) in **strict intra / zero-B-frame** low-latency profile → browser **`WebCodecs` `VideoDecoder`** zero-copy GPU `VideoFrame` draw. | **`~2–4 ms`** encode + loopback + GPU decode; effortless `1080p–4K` `2×–4×` 60fps throughput without saturating WebSocket bandwidth. |

- **Automatic Graceful Fallback**: If the host lacks a supported hardware H.264/AV1 encoder or the browser lacks `WebCodecs` decoding for the negotiated codec, `crates/host/server` transparently falls back to **Tier A LZ4 dirty-tile** without interrupting playback.
- **Audio Transport**: Audio is **always** streamed as uncompressed **48 kHz stereo PCM** alongside either video tier (never lossy AAC/Opus re-encoded), ensuring zero audio codec latency or quality loss.

---

## 5. Dual Media Source & Native Persistence

The Local Native Server supports **both** native local media libraries and existing browser drag-and-drop seamlessly:

1. **Configured Local ROM, Firmware & Save Directories (0-Copy `std::fs::File`)**:
   - Launching with `--roms-dir <dir>` / `--saves-dir <dir>` / `--firmware-dir <dir>` lets `apps/web` browse the jailed library and open media directly with **0-copy `HostFileBlockStorage` (`std::fs::File`)** + 64 KiB Rust LRU caching in `crates/host/engine`.
   - Delivers instant seek and zero memory duplication on **4.7 GiB PlayStation 2 DVDs** (`.iso`/`.chd`/`.cso`), **1–4 GiB Nintendo 3DS / GameCube / PS Vita** images, and CoW HDD overlays (`X68k`, `PC-98`, `DOS`, `FM Towns`, `Amiga`), with direct native persistence for battery SRAM, Memory Cards, SDMC / `ux0:`, and `.wstate` SaveStates.
2. **Seamless Browser Drag-and-Drop Compatibility**:
   - Dragging a file into `apps/web` continues working identically:
     - When **disconnected** from the local server, `apps/web` runs the file locally in pure `wasm32` (`Vec<u8>` / `FileReaderSync` + OPFS).
     - When **connected** to the local server, files `≤ 64 MiB` upload to server memory in milliseconds while files `> 64 MiB` stream on demand in 64 KiB LRU blocks over `LocalServerProtocol v1` (`BlockReadReq`/`BlockReadResp`) — zero multi-gigabyte pre-upload required.
3. **High-RAM Rewind Policy (Local Native Server vs `wasm32`)**:
   - In pure `wasm32`, Rewind defaults to a **64 MiB** ring cap and is opt-in (default **Off** on high-RAM Wave 3 targets such as PS Vita's `512 MiB` RAM) to prevent browser tab OOM inside the 4 GiB `wasm32` memory ceiling.
   - On the 64-bit Local Native Server (`crates/host/engine`), Dirty-Page XOR+`lz4` Rewind supports a configurable **256–512 MiB** ring buffer comfortably without touching browser tab memory.

---

## 6. Two-Backend CPU JIT Architecture (`BlockExecutor` & Cranelift)

High-clock CPU crates (`cpu-mips-allegrex`, `cpu-x86` [386+], `cpu-mips-vr4300i`, `cpu-sh4`, `cpu-sh2`, `cpu-arm` [ARMv6K / ARMv7-A], `cpu-ppc`, `cpu-mips-ee`) emit a single shared, ISA-agnostic clean-room intermediate representation (IR) behind **`BlockExecutor`**, selecting between two pluggable Stage 2 JIT backends at compile/runtime:

| Execution Tier | Target Architecture | Crate | License (`deny.toml`) | Role |
| --- | --- | --- | --- | --- |
| **Stage 1: IR Superblock Interpreter + SIMD** | All (`wasm32`, `x86_64`, `aarch64`) | `crates/core/runtime` (`wasmulator-runtime`) | `MIT` | Canonical deterministic reference; always available; primary path for low/mid-clock systems and headless CI verification. |
| **Stage 2A: Dynamic WASM-JIT** | Browser (`wasm32-unknown-unknown + simd128`) | **`crates/core/jit-wasm`** (`wasmulator-jit-wasm`) | `MIT` | Compiles hot IR blocks into dynamic `WebAssembly.Module` instances sharing linear `WebAssembly.Memory` directly inside the Worker. |
| **Stage 2B: Native Cranelift JIT** | Local Native Server & CLI (`x86_64`, `aarch64`) | **`crates/core/jit-native`** (`wasmulator-jit-native`) | **`Apache-2.0 WITH LLVM-exception`** | Compiles the exact same hot IR blocks via pure-Rust **Cranelift** (`cranelift-codegen` + `cranelift-jit`) directly to native `x86_64` / `aarch64` machine code with zero C++/LLVM toolchain dependency. |

### Safety, Licensing & Determinism Invariants
- **Clean-Room & `cargo-deny` Compliance**: Cranelift is 100% pure Rust and licensed under **`Apache-2.0 WITH LLVM-exception`**, which is already explicitly allowlisted in [`deny.toml`](../../deny.toml). No external C++ LLVM installation or copyleft libraries are introduced.
- **Unified Fastmem Dirty-Page Invalidation**: Guest writes to executable RAM set Fastmem 4 KiB Dirty-Page bits identically under Stage 1 IR, Stage 2A WASM-JIT, and Stage 2B Cranelift JIT, guaranteeing immediate block invalidation on self-modifying code and dynamic overlay/PRX loading.
- **Guest-Only SaveStates**: Compiled Cranelift code caches are never serialized into `WMLT` SaveStates and rebuild transparently on `load_state()`.
- **Bit-Exact Stage 1 ↔ Stage 2B Verification**: Every CPU crate enabling `wasmulator-jit-native` must pass automated Tier 1/2 parity tests verifying **bit-identical** guest CPU registers, RAM, 48 kHz audio, SaveStates, and `GpuCommandBuffer` streams between Stage 1 IR and Stage 2B Cranelift JIT on both `x86_64` and `aarch64`.

---

## 7. Invocation, Packaging & Distribution Channels

### CLI & Node.js Invocation Examples

Both `wasmulator serve` and `npx @wasmulator/server` (`bin/wasmulator-server.mjs`) share identical CLI flags (`--port <u16>`, `--roms-dir <dir>`, `--saves-dir <dir>`, `--firmware-dir <dir>`, `--serve-web [dir]`, `--allow-origin <origin>`, `--allow-lan`, `--rewind-mb <64..=512>`, `--no-native-jit`, `--print-ready-json`), plus environment overrides `WASMULATOR_SERVER_NATIVE_PATH` (explicit `.node` addon path) and `WASMULATOR_RUST_CLI_BIN` (for Dual-Host conformance tests):

```bash
# Option 1: Pure Rust single-binary local server (zero Node.js dependency)
wasmulator serve \
  --roms-dir ~/roms \
  --saves-dir ~/saves \
  --firmware-dir ~/firmware \
  --port 17890

# Option 1 (Safari / strict mixed-content browsers): serve apps/web locally on http://localhost:17890
wasmulator serve --serve-web --roms-dir ~/roms --saves-dir ~/saves

# Option 2: Node.js napi-rs server via npx (zero Rust toolchain required)
npx @wasmulator/server --roms-dir ~/roms --saves-dir ~/saves
npx @wasmulator/server --serve-web --roms-dir ~/roms --saves-dir ~/saves
```

### Three Official Distribution Channels (`.github/workflows/release.yml`)

| Channel | Artifact | Delivery & Targets | Packaging Files & Notes |
| --- | --- | --- | --- |
| **1. Static Web SPA (`apps/web`)** | Static HTML/JS/CSS + `wasmulator-*.wasm` modules (26 active, scaling to 35) + Web CycloneDX SBOM | **GitHub Pages / Cloudflare Pages** (`wasmulator-web-v<ver>.tar.gz`) | Ships [`apps/web/public/_headers`](../../apps/web/public/_headers) (`COOP: same-origin`, `COEP: require-corp`) for `SharedArrayBuffer` primary mode + automatic `Transferable` fallback. Runs standalone in pure `wasm32` or pairs with either local server host. |
| **2. Pure Rust CLI & Local Server (`wasmulator`)** | Single native executable (`apps/cli` incl. `wasmulator serve`) + `SHA256SUMS.txt` + Rust CycloneDX SBOM | **GitHub Releases** prebuilt archives (`aarch64-apple-darwin`, `x86_64-apple-darwin`, `x86_64-unknown-linux-gnu`, `aarch64-unknown-linux-gnu`, `x86_64-pc-windows-msvc`) + **Homebrew** + **`cargo install`** | Zero Node.js dependency, zero FFI overhead; pairs with [`packaging/homebrew/wasmulator.rb`](../../packaging/homebrew/wasmulator.rb) (rendered per tagged release with exact SHA-256 digests). |
| **3. Node.js `napi-rs` Server (`@wasmulator/server`)** | npm package + 5 prebuilt platform `.node` native addon packages (`wasmulator-server.<target>.node`) + Node Server CycloneDX SBOM | **npm registry** (`npx @wasmulator/server`) with `@wasmulator/server-{darwin-arm64,darwin-x64,linux-x64-gnu,linux-arm64-gnu,win32-x64-msvc}` | Manifests & docs in [`apps/server/README.md`](../../apps/server/README.md) and `apps/server/npm/<target>/` (zero `.node` binaries committed to Git); live Dual-Host conformance runs on native targets before tagged npm publish (gated on `NPM_TOKEN`). |

All three release channels pass `cargo-deny`, npm license allowlists (`apps/web` & `apps/server`), `./tools/compliance/check-repo.sh --all`, and attach CycloneDX SBOMs (`wasmulator-rust-sbom.cdx.json`, `wasmulator-web-sbom.cdx.json`, `wasmulator-server-sbom.cdx.json`) on release with **zero proprietary BIOS, ROMs, or cryptographic keys**.

---

## 8. Phase 5.5 Strict Exit Gate Criteria *(Implemented & Verified)*

All six Phase 5.5 Exit Gate criteria are enforced continuously in `.github/workflows/ci.yml` (`phase55-local-server`), `.github/workflows/compliance.yml`, and `.github/workflows/release.yml` before advancing into remaining Post-v1 Phases 20–25 (and gating Wave 3 Next-Gen 3D targets):

1. **Dual-Host Protocol Parity**: Automated `LocalServerProtocol v1` conformance tests (`WASMULATOR_RUST_CLI_BIN="$(pwd)/target/release/wasmulator" npm --prefix apps/server test` and `cargo test -p wasmulator-cli --test serve_cli --release`) pass identically against both `wasmulator serve` (pure Rust) and `@wasmulator/server` (`napi-rs`, `cargo test -p wasmulator-server-napi --release`).
2. **Security & Browser Compatibility**: Tests verify strict `127.0.0.1` loopback default, `Host` & `Origin` allowlist enforcement, one-time pairing token consumption, directory jail traversal rejection, direct HTTPS→loopback pairing (Chromium/Firefox), and `--serve-web` local SPA operation with COOP/COEP headers (Safari).
3. **Unified Host `wgpu` & Adaptive Transport**: All implemented systems render via standalone native host `wgpu` (`cargo test -p wasmulator-renderer-wgpu --release`, Metal/Vulkan/DX12, with deterministic software fallback on headless runners); Tier A Lossless Raw/LZ4 dirty-tile achieves `< 0.5 ms` pixel-exact loopback at `≤ 640×480`; Tier B hardware H.264/AV1 → `WebCodecs` runs smoothly at `2×–4×` HD with working manual Lossless Raw toggle and 48 kHz stereo PCM audio (`cargo test -p wasmulator-local-server --release`).
4. **Dual Media Source**: Both 0-copy local `std::fs::File` directories (`cargo test -p wasmulator-native-engine --release`) and browser drag-and-drop chunk streaming (`>64 MiB` ISO/CSO) pass automated tests without OOM.
5. **Cranelift Native JIT Parity**: `crates/core/jit-native` passes 100% bit-exact guest state, audio, and `GpuCommandBuffer` parity against Stage 1 IR on `x86_64` and `aarch64` (`cargo test -p wasmulator-jit-native --release`, `cargo test -p wasmulator-cpu-mips-allegrex --features native-jit --release`, `cargo test -p wasmulator-psp --features native-jit --release`, `cargo test -p wasmulator-cpu-mips-vr4300i --features native-jit --release`, `cargo test -p wasmulator-n64 --features native-jit --release`, `cargo test -p wasmulator-cpu-sh4 --features native-jit --release`, `cargo test -p wasmulator-dc --features native-jit --release`, `cargo test -p wasmulator-cpu-sh2 --features native-jit --release`, `cargo test -p wasmulator-saturn --features native-jit --release`, `cargo test -p wasmulator-32x --features native-jit --release`, `cargo test -p wasmulator-cpu-x86 --features native-jit --release`, `cargo test -p wasmulator-dos --features native-jit --release`, `cargo test -p wasmulator-fmtowns --features native-jit --release`) and beats Stage 1 native throughput substantially.
6. **Compliance & Packaging**: `cargo-deny` (verifying `Apache-2.0 WITH LLVM-exception` for Cranelift), npm allowlists (`apps/web` & `apps/server`), `./tools/compliance/check-repo.sh --all`, static `_headers`, Homebrew formula syntax, and multi-platform release packaging checks pass with 0 violations.
