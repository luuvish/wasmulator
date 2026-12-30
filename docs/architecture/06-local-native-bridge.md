# Local Native Bridge, Host `wgpu` & Cranelift JIT Specification

> **Status: Implemented (`[Phase 5.5]` Complete)** — All 14 currently implemented systems (`sys-nes` .. `sys-pc98`) run natively over `crates/bridge-core` via both `wasmulator bridge` (Pure Rust CLI) and `@wasmulator/bridge` (Node.js `napi-rs`), with live Stage 2B Cranelift JIT wired into `cpu-mips-allegrex` / `sys-psp` and `apps/web` `LocalBridgeCore` + 3-channel release & Homebrew packaging active.

Implemented in **Phase 5.5** (completing the v1 + bridge platform foundation ahead of Phases 14–25), the optional **Local Native Bridge** keeps `apps/web` as wasmulator's single zero-install browser frontend while unlocking 64-bit native execution (`>4 GiB` address space and multi-GiB optical media), native OS multi-threading, **Cranelift** ARM64/x86-64 machine-code JIT (`crates/runtime-native-jit`), and unified native **`wgpu`** (Metal / Vulkan / DX12) GPU rendering across all **35 target systems**.

Pure in-browser `wasm32 + simd128` execution remains a permanent first-class zero-install mode: inside `apps/web`, a single `CoreInstance` interface transparently abstracts both **`WasmHybridCore`** (in-browser Web Worker `.wasm`) and **`LocalBridgeCore`** (localhost WebSocket speaking `BridgeProtocol v1`).

---

## 1. Architecture Overview & Dual First-Class Bridge Hosts

Both official bridge hosts wrap the **exact same shared Rust core crate (`crates/bridge-core`)** and expose the **100% identical wire protocol (`BridgeProtocol v1`)**, so `apps/web` connects identically regardless of which host binary the user launches:

```text
+-------------------------------------------------------------------------------+
| Browser Frontend: apps/web (Vite + Pure Vanilla TypeScript)                   |
|  - Served from GitHub/Cloudflare Pages (HTTPS) OR bridge --serve-web (HTTP)   |
|  - Unified CoreInstance abstraction:                                          |
|      [Mode 1: Pure WASM]   WasmHybridCore  -> Web Worker (sys-*.wasm)         |
|      [Mode 2: Native]      LocalBridgeCore -> ws://127.0.0.1:<port>           |
|  - Canvas Presenter (Raw/LZ4 dirty-tile OR WebCodecs H.264/AV1 VideoDecoder)  |
|  - AudioWorklet (48 kHz PCM ring buffer) + 4P Gamepad/Rumble + Secondary LCD  |
+---------------------------------------+---------------------------------------+
                                        |  BridgeProtocol v1 (ws://127.0.0.1)
                                        |  One-Time Pairing Token + Origin Gate
+---------------------------------------v---------------------------------------+
| Dual First-Class Local Bridge Hosts (100% Identical Wire Protocol)            |
|  1. Pure Rust Single Binary : apps/cli (`wasmulator bridge [--serve-web]`)    |
|     (zero Node.js dependency, zero FFI overhead)                              |
|  2. Node.js napi-rs Package : crates/napi-bridge + apps/bridge-node           |
|     (npm `@wasmulator/bridge`, prebuilt `.node` binaries, `npx` zero-Rust)    |
+---------------------------------------+---------------------------------------+
                                        |  direct static Rust call
+---------------------------------------v---------------------------------------+
| Shared Native Core: crates/bridge-core                                        |
|  - Session Manager, Auth/Origin Gate, Jailed Dual Media Source                |
|  - All-Systems Machine Execution (all 35 sys-* crates compiled natively)      |
|  - 2-Backend BlockExecutor -> crates/runtime-native-jit (Cranelift 64-bit)    |
|  - Unified Host wgpu Renderer (Metal / Vulkan / DX12, ShaderPipelineId 0..=10)|
|  - Adaptive Frame Encoder (<=640x480 Raw/LZ4 dirty-tile; >640x480 H.264/AV1)  |
|  - 48 kHz Stereo PCM Audio Stream (16-tap+ SIMD Sinc DRC) + 128B InputFrame   |
+-------------------------------------------------------------------------------+
```

### Component Responsibilities (`[Phase 5.5]` Implemented)

| Crate / App | Status | Role |
| --- | :---: | --- |
| **`crates/bridge-core`** | `[Phase 5.5]` | Shared native bridge engine (`#![forbid(unsafe_code)]`): RFC 6455 WebSocket & `--serve-web` HTTP server, one-time pairing token & Host/Origin validation, session lifecycle, unified host `wgpu` renderer (with deterministic software fallback), adaptive Tier A Raw/LZ4 & Tier B hardware encoder, 48 kHz PCM streamer, 128B `InputFrame` receiver, jailed Dual Media Source, and `BridgeProtocol v1` codec. |
| **`crates/runtime-native-jit`** | `[Phase 5.5]` | Native 64-bit Stage 2B JIT backend behind `BlockExecutor` powered by pure-Rust **Cranelift** (`Apache-2.0 WITH LLVM-exception`) targeting `x86_64` and `aarch64`, wired live into `cpu-mips-allegrex` / `sys-psp`. |
| **`apps/cli` (`wasmulator bridge`)** | `[Phase 5.5]` | **Host #1 (Pure Rust Single Binary)**: Exposes `wasmulator bridge` directly from the native Rust CLI binary with zero Node.js runtime dependency and zero FFI boundary overhead; includes `--serve-web [DIR]` to serve `apps/web` locally on `http://localhost:<port>` with COOP/COEP headers. |
| **`crates/napi-bridge` + `apps/bridge-node`** | `[Phase 5.5]` | **Host #2 (Node.js `napi-rs` Bridge)**: Thin `napi-rs` 3.x binding around `crates/bridge-core` packaged on npm as **`@wasmulator/bridge`** (zero runtime npm dependencies) with 5 prebuilt platform `.node` binaries so `npx @wasmulator/bridge` launches immediately with zero Rust compiler required; includes `--serve-web [DIR]`. |
| **`apps/web` (`LocalBridgeCore`)** | `[Phase 5.5]` | Implements unified `CoreInstance` (`WasmHybridCore` & `LocalBridgeCore`) over `BridgeProtocol v1`, rendering adaptive Raw/LZ4 dirty tiles or `WebCodecs` H.264/AV1 frames onto the existing canvas, feeding 48 kHz PCM into `AudioWorklet`, and forwarding 128B `InputFrame` / drag-and-drop chunks. |

---

## 2. Hybrid Browser Connection & Security Model

Running a native process accessible to a web browser requires strict defense-in-depth against cross-site WebSocket hijacking (CSWSH), DNS rebinding, mixed-content breakage, and unauthorized filesystem access:

1. **Strict Loopback Binding (`127.0.0.1` Default)**:
   - Both `wasmulator bridge` and `@wasmulator/bridge` bind strictly to `127.0.0.1:<port>` (default port `17890` or ephemeral `--port 0`).
   - Binding to `0.0.0.0` or LAN interfaces is **forbidden by default** and requires an explicit opt-in flag (`--allow-lan`) accompanied by a prominent terminal warning.
2. **One-Time Pairing Token + Strict Origin Allowlist**:
   - On launch, the bridge generates a cryptographically random one-time pairing token (minimum 128 bits of entropy, base64url-encoded) and prints a copyable pairing code / one-click URL.
   - During the HTTP → WebSocket upgrade, `bridge-core` enforces:
     - **Host Header Check**: Rejects any request whose `Host` header is not `127.0.0.1:<port>` or `localhost:<port>` (defeating DNS rebinding).
     - **Strict `Origin` Allowlist**: Accepts only official static SPA origins (GitHub Pages / Cloudflare Pages deployment URLs), `http://localhost:<port>`, `http://127.0.0.1:<port>`, and explicit user `--allow-origin <origin>` entries. Missing or mismatched `Origin` headers are rejected with `403 Forbidden`.
     - **One-Time Token Handshake**: The initial `Hello` frame must present the active pairing token (verified in constant time). Once paired, the one-time token is immediately invalidated and replaced by an ephemeral per-session token (a fresh pairing token is generated upon disconnect or user reset). If passed via URL fragment (`#bridge=127.0.0.1:<port>&token=<tok>`), `apps/web` strips the fragment immediately via `history.replaceState` so tokens never linger in browser history or logs.
3. **Hybrid Connection & `--serve-web` (Safari Compatibility)**:
   - **Direct HTTPS → Loopback (`ws://127.0.0.1:<port>`)**: Modern Chromium and Firefox permit a static HTTPS SPA (`apps/web`) to open `ws://127.0.0.1:<port>` directly because `127.0.0.1` is a potentially trustworthy loopback context.
   - **Local Static Serving (`--serve-web`)**: Safari and browsers/environments with strict HTTPS → `ws://` mixed-content blocking cannot open plaintext loopback WebSockets from an HTTPS page. Passing `--serve-web` to either `wasmulator bridge --serve-web` or `npx @wasmulator/bridge --serve-web` serves the bundled static `apps/web` assets directly over `http://localhost:<port>` (sending `Cross-Origin-Opener-Policy: same-origin` and `Cross-Origin-Embedder-Policy: require-corp` headers), making the SPA and WebSocket strictly same-origin with zero self-signed certificate prompts.
4. **Jailed Local Directory Access**:
   - Local ROM, save, state, and firmware paths are restricted exclusively to explicitly configured root directories (`--roms-dir`, `--saves-dir`, `--firmware-dir`).
   - All client-requested paths are canonicalized against the configured root; any `..` traversal, absolute path injection, or symlink escaping outside the jail is rejected cleanly.

---

## 3. `BridgeProtocol v1` Wire Specification (`crates/bridge-core`)

`BridgeProtocol v1` multiplexes low-latency binary frames (hot per-frame I/O) and compact control messages over a single authenticated local WebSocket connection (binary framing header: `u8 msg_type | u8 flags | u16 channel | u32 payload_len`):

| Channel / Message Group | Direction | Payload & Contract |
| --- | :---: | --- |
| **Session Control** (`Hello`, `AuthOk`, `ListLibrary`, `LoadSystem`, `Reset`, `SetConfig`, `SaveState`, `LoadState`, `SyncCheats`, `RewindOp`, `DebugRpc`) | Bidirectional | Compact JSON / TLV frames mirroring `core-api` (`SystemDescriptor`, `.wstate` `WMLT` bytes, `CheatTable`, `DebugInspector` snapshots, local ROM/firmware directory listings). |
| **Input Frame** (`InputPacket`) | Browser → Bridge | Canonical **128-byte `InputFrame`** ([`01-core-api.md`](01-core-api.md)) + `u32 input_seq` + `u64 client_ts_us`. Zero serialization overhead; 4P digital + 6 analog axes + keyboard matrix + pointer/touch + mic. |
| **Telemetry & Haptics** (`FrameMeta`) | Bridge → Browser | Per-frame `[(u8, u8); 4]` 4P **Rumble** intensities (for Web Gamepad `vibrationActuator`), emulation `core_ms`, `gpu_ms`, `encode_ms`, active JIT mode (`IR` / `Cranelift`), active video tier (`RawLZ4` / `H264` / `AV1`), and Rewind buffer usage. |
| **Video Frame** (`VideoPacket`) | Bridge → Browser | Multi-display (`display_id = 0` primary; `display_id = 1` NDS/3DS bottom screen or Dreamcast VMU `48×32` LCD) header (`frame_seq`, `display_id`, `width`, `height`, `codec`, `tile_count`) + Adaptive Local Video payload (Section 4). |
| **Audio PCM** (`AudioPacket`) | Bridge → Browser | Uncompressed **48,000 Hz stereo PCM** (`f32` or lossless `i16`) emitted by `runtime-common`'s 16-tap+ SIMD windowed-Sinc DRC resampler; browser sends periodic `AudioWatermark` fill-level reports to maintain smooth loopback DRC pacing. |
| **Browser Drag-and-Drop Chunks** (`BlockReadReq` / `BlockReadResp`) | Bidirectional | Synchronous-to-core 64 KiB random-access block requests serviced by `apps/web` (`FileReaderSync` / `Blob.slice`) into `bridge-core`'s LRU cache when the user drops a large local file directly into the browser tab instead of picking from `--roms-dir`. |

---

## 4. Unified Host `wgpu` Render Pipeline & Adaptive Local Frame Transport

### A. Unified All-Systems Native `wgpu` Rendering
Whenever `apps/web` is connected to the Local Native Bridge, **ALL systems (all 35 engines — 2D and 3D)** render natively on the host GPU via pure-Rust **`wgpu`** (Metal on macOS, Vulkan on Linux/Windows, DirectX 12 on Windows):

- **Single WGSL Shader Codebase**: `crates/bridge-core` executes the exact same WGSL presentation shaders (`Nearest Integer`, `Sharp-Bilinear`, `Lightweight CRT`, `LCD Dot Grid`, and single-pass `.wshader.json` custom shaders) and per-system 3D shader pipelines (`ShaderPipelineId` `0..=10`: `Present2D`, `SHADER_NDS_3D`, `SHADER_PSP_GU`, `SHADER_PSX_3D`, `SHADER_N64_RDP`, `SHADER_DC_PVR2`, `SHADER_SATURN_VDP1`, `SHADER_3DS_PICA200`, `SHADER_GC_GX`, `SHADER_PS2_GS`, `SHADER_VITA_GXM`).
- **Eliminating Browser WebGPU Variance & Unlocking Wave 3 GPU Features**: Native `wgpu` bypasses browser WebGPU sandbox limits and unlocks hardware capabilities critical for Wave 3 Next-Gen 3D targets:
  - **`framebuffer fetch` / programmable blending & dual-source blending** (required for PlayStation 2 GS eDRAM alpha/CLUT reinterpretation, 3DS PICA200 TEV, and GameCube GX TEV).
  - **Native compute shaders & storage textures** (N64 parallel LLE RDP, PS2 GS page/block swizzle & format reinterpretation, dynamic texture decoding).
  - **64-bit VRAM headroom & persistent shader pipeline disk caches** (eliminating pipeline compilation stutter when transpiling 3DS PICA200 and PS Vita GXM binary shaders to WGSL/SPIR-V).
  - **Official `1×–4×` internal 3D scaling** with GPU→GPU virtual render targets and async readback caches kept strictly on the host GPU.

### B. Adaptive Local Video Transport
After host `wgpu` finishes rendering a frame, `bridge-core` selects the optimal local loopback transport automatically based on output resolution (with a user-accessible manual override in `<wmul-toolbar>`):

| Transport Tier | Automatic Selection Trigger | Encoding / Browser Decode Path | Latency & Visual Fidelity |
| --- | --- | --- | --- |
| **Tier A: Lossless Raw / LZ4 Dirty-Tile** | **`1×` / low-res (`≤ 640×480`)** — or manual **"Lossless Raw"** toggle at any resolution | Compares 32×32 tiles against prior frame; transmits changed tiles raw or `lz4_flex`-compressed (`MIT`). Browser blits tiles directly onto Canvas (`ImageData` / WebGPU texture upload). | **`< 0.5 ms`** loopback round-trip; **100% pixel-exact** (zero chroma subsampling, zero compression artifacts for 8/16/32-bit pixel art & `1×` 3D). |
| **Tier B: Low-Latency Hardware H.264 / AV1 → `WebCodecs`** | **`2×–4×` / high-res (`> 640×480` / HD)** | Host hardware encoder (macOS VideoToolbox, Linux NVENC/VA-API/AMF, Windows Media Foundation) in **strict intra / zero-B-frame** low-latency profile → browser **`WebCodecs` `VideoDecoder`** zero-copy GPU `VideoFrame` draw. | **`~2–4 ms`** encode + loopback + GPU decode; effortless `1080p–4K` `2×–4×` 60fps throughput without saturating WebSocket bandwidth. |

- **Automatic Graceful Fallback**: If the host lacks a supported hardware H.264/AV1 encoder or the browser lacks `WebCodecs` decoding for the negotiated codec, `bridge-core` transparently falls back to **Tier A LZ4 dirty-tile** without interrupting playback.
- **Audio Transport**: Audio is **always** streamed as uncompressed **48 kHz stereo PCM** alongside either video tier (never lossy AAC/Opus re-encoded), ensuring zero audio codec latency or quality loss.

---

## 5. Dual Media Source & Native Persistence

The Local Native Bridge supports **both** native local media libraries and existing browser drag-and-drop seamlessly:

1. **Configured Local ROM, Firmware & Save Directories (0-Copy `std::fs::File`)**:
   - Launching with `--roms-dir <dir>` / `--saves-dir <dir>` / `--firmware-dir <dir>` lets `apps/web` browse the jailed library and open media directly with **0-copy `std::fs::File` I/O** + 64 KiB Rust LRU caching.
   - Delivers instant seek and zero memory duplication on **4.7 GiB PlayStation 2 DVDs** (`.iso`/`.chd`/`.cso`), **1–4 GiB Nintendo 3DS / GameCube / PS Vita** images, and CoW HDD overlays (`X68k`, `PC-98`, `DOS`, `FM Towns`, `Amiga`), with direct native persistence for battery SRAM, Memory Cards, SDMC / `ux0:`, and `.wstate` SaveStates.
2. **Seamless Browser Drag-and-Drop Compatibility**:
   - Dragging a file into `apps/web` continues working identically:
     - When **disconnected** from the bridge, `apps/web` runs the file locally in pure `wasm32` (`Vec<u8>` / `FileReaderSync` + OPFS).
     - When **connected** to the bridge, files `≤ 64 MiB` upload to bridge memory in milliseconds while files `> 64 MiB` stream on demand in 64 KiB LRU blocks over `BridgeProtocol v1` (`BlockReadReq`/`BlockReadResp`) — zero multi-gigabyte pre-upload required.
3. **High-RAM Rewind Policy (Native Bridge vs `wasm32`)**:
   - In pure `wasm32`, Rewind defaults to a **64 MiB** ring cap and is opt-in (default **Off** on high-RAM Wave 3 targets such as PS Vita's `512 MiB` RAM) to prevent browser tab OOM inside the 4 GiB `wasm32` memory ceiling.
   - On the 64-bit Local Native Bridge, Dirty-Page XOR+`lz4` Rewind supports a configurable **256–512 MiB** ring buffer comfortably without touching browser tab memory.

---

## 6. Two-Backend CPU JIT Architecture (`BlockExecutor` & Cranelift)

High-clock CPU crates (`cpu-mips-allegrex`, `cpu-x86` [386+], `cpu-mips-vr4300i`, `cpu-sh4`, `cpu-sh2`, `cpu-arm` [ARMv6K / ARMv7-A], `cpu-ppc`, `cpu-mips-ee`) emit a single shared, ISA-agnostic clean-room intermediate representation (IR) behind **`BlockExecutor`**, selecting between two pluggable Stage 2 JIT backends at compile/runtime:

| Execution Tier | Target Architecture | Crate | License (`deny.toml`) | Role |
| --- | --- | --- | --- | --- |
| **Stage 1: IR Superblock Interpreter + SIMD** | All (`wasm32`, `x86_64`, `aarch64`) | `crates/runtime-common` | `MIT` | Canonical deterministic reference; always available; primary path for low/mid-clock systems and headless CI verification. |
| **Stage 2A: Dynamic WASM-JIT** | Browser (`wasm32-unknown-unknown + simd128`) | **`crates/runtime-jit`** | `MIT` | Compiles hot IR blocks into dynamic `WebAssembly.Module` instances sharing linear `WebAssembly.Memory` directly inside the Worker. |
| **Stage 2B: Native Cranelift JIT** | Native Bridge (`x86_64`, `aarch64`) | **`crates/runtime-native-jit`** | **`Apache-2.0 WITH LLVM-exception`** | Compiles the exact same hot IR blocks via pure-Rust **Cranelift** (`cranelift-codegen` + `cranelift-jit`) directly to native `x86_64` / `aarch64` machine code with zero C++/LLVM toolchain dependency. |

### Safety, Licensing & Determinism Invariants
- **Clean-Room & `cargo-deny` Compliance**: Cranelift is 100% pure Rust and licensed under **`Apache-2.0 WITH LLVM-exception`**, which is already explicitly allowlisted in [`deny.toml`](../../deny.toml). No external C++ LLVM installation or copyleft libraries are introduced.
- **Unified Fastmem Dirty-Page Invalidation**: Guest writes to executable RAM set Fastmem 4 KiB Dirty-Page bits identically under Stage 1 IR, Stage 2A WASM-JIT, and Stage 2B Cranelift JIT, guaranteeing immediate block invalidation on self-modifying code and dynamic overlay/PRX loading.
- **Guest-Only SaveStates**: Compiled Cranelift code caches are never serialized into `WMLT` SaveStates and rebuild transparently on `load_state()`.
- **Bit-Exact Stage 1 ↔ Stage 2B Verification**: Every CPU crate enabling `runtime-native-jit` must pass automated Tier 1/2 parity tests verifying **bit-identical** guest CPU registers, RAM, 48 kHz audio, SaveStates, and `GpuCommandBuffer` streams between Stage 1 IR and Stage 2B Cranelift JIT on both `x86_64` and `aarch64`.

---

## 7. Invocation, Packaging & Distribution Channels

### CLI & Node.js Invocation Examples

Both `wasmulator bridge` and `npx @wasmulator/bridge` share identical CLI flags (`--port <u16>`, `--roms-dir <dir>`, `--saves-dir <dir>`, `--firmware-dir <dir>`, `--serve-web [dir]`, `--allow-origin <origin>`, `--allow-lan`, `--rewind-mb <64..=512>`, `--no-native-jit`, `--print-ready-json`):

```bash
# Option 1: Pure Rust single-binary bridge (zero Node.js dependency)
wasmulator bridge \
  --roms-dir ~/roms \
  --saves-dir ~/saves \
  --firmware-dir ~/firmware \
  --port 17890

# Option 1 (Safari / strict mixed-content browsers): serve apps/web locally on http://localhost:17890
wasmulator bridge --serve-web --roms-dir ~/roms --saves-dir ~/saves

# Option 2: Node.js napi-rs bridge via npx (zero Rust toolchain required)
npx @wasmulator/bridge --roms-dir ~/roms --saves-dir ~/saves
npx @wasmulator/bridge --serve-web --roms-dir ~/roms --saves-dir ~/saves
```

### Three Official Distribution Channels (`.github/workflows/release.yml`)

| Channel | Artifact | Delivery & Targets | Packaging Files & Notes |
| --- | --- | --- | --- |
| **1. Static Web SPA (`apps/web`)** | Static HTML/JS/CSS + `wasmulator-*.wasm` modules (14 active, scaling to 35) + Web CycloneDX SBOM | **GitHub Pages / Cloudflare Pages** (`wasmulator-web-v<ver>.tar.gz`) | Ships [`apps/web/public/_headers`](../../apps/web/public/_headers) (`COOP: same-origin`, `COEP: require-corp`) for `SharedArrayBuffer` primary mode + automatic `Transferable` fallback. Runs standalone in pure `wasm32` or pairs with either local bridge. |
| **2. Pure Rust CLI & Bridge (`wasmulator`)** | Single native executable (`apps/cli` incl. `wasmulator bridge`) + `SHA256SUMS.txt` + Rust CycloneDX SBOM | **GitHub Releases** prebuilt archives (`aarch64-apple-darwin`, `x86_64-apple-darwin`, `x86_64-unknown-linux-gnu`, `aarch64-unknown-linux-gnu`, `x86_64-pc-windows-msvc`) + **Homebrew** + **`cargo install`** | Zero Node.js dependency, zero FFI overhead; pairs with [`packaging/homebrew/wasmulator.rb`](../../packaging/homebrew/wasmulator.rb) (rendered per tagged release with exact SHA-256 digests). |
| **3. Node.js `napi-rs` Bridge (`@wasmulator/bridge`)** | npm package + 5 prebuilt platform `.node` native addon packages + Node Bridge CycloneDX SBOM | **npm registry** (`npx @wasmulator/bridge`) with `@wasmulator/bridge-{darwin-arm64,darwin-x64,linux-x64-gnu,linux-arm64-gnu,win32-x64-msvc}` | Manifests in `apps/bridge-node/` & `apps/bridge-node/npm/<target>/` (zero `.node` binaries committed to Git); live Dual-Host conformance runs on native targets before tagged npm publish (gated on `NPM_TOKEN`). |

All three release channels pass `cargo-deny`, npm license allowlists (`apps/web` & `apps/bridge-node`), `./tools/compliance/check-repo.sh --all`, and attach CycloneDX SBOMs on release with **zero proprietary BIOS, ROMs, or cryptographic keys**.

---

## 8. Phase 5.5 Strict Exit Gate Criteria *(Implemented & Verified)*

All six Phase 5.5 Exit Gate criteria are enforced continuously in `.github/workflows/ci.yml` (`phase55-native-bridge`), `.github/workflows/compliance.yml`, and `.github/workflows/release.yml` before advancing into Post-v1 Phases 14–25 (and gating Wave 3 Next-Gen 3D targets):

1. **Dual-Host Protocol Parity**: Automated `BridgeProtocol v1` conformance tests (`WASMULATOR_RUST_CLI_BIN="$(pwd)/target/release/wasmulator" npm --prefix apps/bridge-node test` and `cargo test -p wasmulator-cli --test bridge_cli --release`) pass identically against both `wasmulator bridge` (pure Rust) and `@wasmulator/bridge` (`napi-rs`).
2. **Security & Browser Compatibility**: Tests verify strict `127.0.0.1` loopback default, `Host` & `Origin` allowlist enforcement, one-time pairing token consumption, directory jail traversal rejection, direct HTTPS→loopback pairing (Chromium/Firefox), and `--serve-web` local SPA operation with COOP/COEP headers (Safari).
3. **Unified Host `wgpu` & Adaptive Transport**: All implemented systems render via native host `wgpu` (Metal/Vulkan/DX12, with deterministic software fallback on headless runners); Tier A Lossless Raw/LZ4 dirty-tile achieves `< 0.5 ms` pixel-exact loopback at `≤ 640×480`; Tier B hardware H.264/AV1 → `WebCodecs` runs smoothly at `2×–4×` HD with working manual Lossless Raw toggle and 48 kHz stereo PCM audio (`cargo test -p wasmulator-bridge-core --release`).
4. **Dual Media Source**: Both 0-copy local `std::fs::File` directories and browser drag-and-drop chunk streaming (`>64 MiB` ISO/CSO) pass automated tests without OOM.
5. **Cranelift Native JIT Parity**: `crates/runtime-native-jit` passes 100% bit-exact guest state, audio, and `GpuCommandBuffer` parity against Stage 1 IR on `x86_64` and `aarch64` (`cargo test -p wasmulator-runtime-native-jit --release`, `cargo test -p wasmulator-cpu-mips-allegrex --features native-jit --release`, `cargo test -p wasmulator-psp --features native-jit --release`) and beats Stage 1 native throughput substantially.
6. **Compliance & Packaging**: `cargo-deny` (verifying `Apache-2.0 WITH LLVM-exception` for Cranelift), npm allowlists (`apps/web` & `apps/bridge-node`), `./tools/compliance/check-repo.sh --all`, static `_headers`, Homebrew formula syntax, and multi-platform release packaging checks pass with 0 violations.
