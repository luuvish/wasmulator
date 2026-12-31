# Web Runtime & Frontend Architecture (`apps/web`)

`apps/web` is built with **Vite + pure Vanilla TypeScript** (zero UI framework dependencies) targeting **modern evergreen desktop & tablet browsers** (Chromium, Firefox, Safari) with WebAssembly `simd128` enabled.

---

## 1. Per-System Single-Target WASM Modules (`wasm32 + simd128`)

Each system compiles to a **single** optimized `wasm32-unknown-unknown` binary with `+simd128` enabled (`wasm-opt -O3 --enable-simd --strip-debug`) — **20 implemented** across Phases 1–17 (`nes`..`cps` + `32x`; v1 5/5 + Wave 1 11/11 + Wave 2 4/15) plus **15 planned** across Phases 18–25 (Wave 2 remaining, Wave 3) = **35 `.wasm` modules total** (no dual scalar/SIMD build matrix):

- **Implemented — v1 (Phases 1–5, 5 modules)**: `wasmulator-nes.wasm`, `wasmulator-msx.wasm`, `wasmulator-snes.wasm`, `wasmulator-nds.wasm`, `wasmulator-psp.wasm`
- **Implemented — Post-v1 Wave 1 (Phases 6–15, 11 modules — Complete)**: `wasmulator-gba.wasm`, `wasmulator-gb.wasm`, `wasmulator-psx.wasm`, `wasmulator-pce.wasm`, `wasmulator-pc88.wasm`, `wasmulator-md.wasm`, `wasmulator-sms.wasm`, `wasmulator-x68k.wasm`, `wasmulator-pc98.wasm`, `wasmulator-n64.wasm`, `wasmulator-dc.wasm`
- **Implemented — Post-v1 Wave 2 (Phases 16–17, 4 modules)**: `wasmulator-saturn.wasm`, `wasmulator-32x.wasm`, `wasmulator-neogeo.wasm`, `wasmulator-cps.wasm`
- **Planned — Post-v1 Wave 2 remaining (Phases 18–21, 11 modules incl. promoted `mcd`)**: `wasmulator-ws.wasm`, `wasmulator-ngp.wasm`, `wasmulator-vb.wasm`, `wasmulator-dos.wasm`, `wasmulator-fmtowns.wasm`, `wasmulator-mcd.wasm`, `wasmulator-c64.wasm`, `wasmulator-amiga.wasm`, `wasmulator-coleco.wasm`, `wasmulator-atari.wasm`, `wasmulator-lynx.wasm`
- **Planned — Post-v1 Wave 3 Next-Gen 3D (Phases 22–25, 4 modules)**: `wasmulator-3ds.wasm`, `wasmulator-gc.wasm`, `wasmulator-ps2.wasm`, `wasmulator-vita.wasm` *(all 4 build for `wasm32 + simd128` for best-effort deterministic browser play, and achieve strict 60fps `≤ 14.0 ms` when paired with the Optional Local Native Server in Section 7)*

### Dynamic Loading Lifecycle (`CoreInstance`)
1. Main UI loads the minimal Vanilla TS shell (~25–45 KiB gzipped).
2. User picks a system or drops a local media file (auto-detected by extension & header), or launches a file directly from a Local Native Server directory.
3. Shell instantiates a `CoreInstance`:
   - **Default (`WasmHybridCore`)**: spawns/reuses a Dedicated **Emulator Web Worker** and dynamically instantiates `wasmulator-<system>.wasm` via `WebAssembly.instantiateStreaming`, querying `SystemDescriptor` over the **Hybrid ABI** and initializing fixed linear-memory hot buffers.
   - **Server-Paired (`LocalServerCore`, Phase 5.5+)**: opens a `LocalServerProtocol v1` session over `ws://127.0.0.1:<port>` to `wasmulator serve` or `@wasmulator/server` (`crates/host/server`) and receives the exact same `SystemDescriptor`.
4. Main Thread configures Canvas viewport(s), `AudioWorklet`, dynamic input bindings (plus responsive neutral SVG virtual controls), firmware slots, and storage handles identically in both modes.

---

## 2. Threading & Transport: Dual Mode (SAB Primary + Transferable Fallback)

The runtime detects `globalThis.crossOriginIsolated && typeof SharedArrayBuffer !== "undefined"` at startup:

| Channel | Mode A: `SharedArrayBuffer` (COOP/COEP — Primary) | Mode B: `Transferable` Fallback (No COOP/COEP) |
| --- | --- | --- |
| **Input (Main → Worker)** | Lock-free atomic `InputFrame` slot in SAB | Packed `ArrayBuffer` via `postMessage` |
| **Video (Worker → Render)** | Direct `OffscreenCanvas` rendering inside Worker (preferred) or double-buffered SAB view | Direct `OffscreenCanvas` inside Worker (zero copy!) or `Transferable` `ArrayBuffer` swap |
| **Audio (Worker → Worklet)** | Lock-free SPSC `Float32Array` ring buffer in SAB + `Atomics` indices | Batched `Float32Array` chunks over dedicated Worker↔AudioWorklet `MessagePort` |
| **DRC Watermark** | Worker reads `Atomics.load(fillLevel)` every frame | `AudioWorklet` reports fill level every 4 quanta (~10.7 ms) |

---

## 3. Host Renderer: WebGPU Primary + WebGL2 Fallback

All GPU API calls live in one shared TypeScript renderer (`apps/web/src/renderer/`), keeping WASM binaries tiny and portable:

```text
apps/web/src/renderer/
├── types.ts                 # Shared RenderBackend, GpuCommandBuffer decoder, TextureCache
├── webgpu-backend.ts        # Primary backend (WGSL shaders, OffscreenCanvas WebGPU)
├── webgl2-backend.ts        # Fallback backend (GLSL ES 3.00 shaders, WebGL2)
├── post-shaders.ts          # 4 built-in MIT shaders + .wshader.json custom loader
└── shaders/
    ├── present_2d.*         # Integer / Sharp-Bilinear / CRT / LCD post-processing
    ├── nds_3d.*             # SHADER_NDS_3D (toon/highlight, W-buffer, edge/fog, alpha) [Phase 4]
    ├── psp_gu.*             # SHADER_PSP_GU (bone skinning, lighting, stencil, color key) [Phase 5]
    ├── psx_3d.*             # SHADER_PSX_3D (Gouraud/textured quads, dithering, semi-transparency, VRAM texture window) [Phase 8]
    ├── n64_rdp.*            # SHADER_N64_RDP (2-cycle combiner, TMEM/fog/alpha coverage, WebGPU + WebGL2 HLE fallback) [Phase 14]
    ├── n64_rdp_lle.compute.wgsl  # WebGPU Compute parallel LLE RDP ("RDP1" RDRAM rasterizer, 1x–4x supersampling) [Phase 14]
    ├── dc_pvr2.*            # SHADER_DC_PVR2 (PowerVR2 per-pixel OIT, 2-volume modifier shadows, fog table, WebGPU + WebGL2 approx. fallback) [Phase 15]
    └── saturn_vdp1.*        # SHADER_SATURN_VDP1 (VDP1 distorted quads, Gouraud, mesh dither/smooth alpha, clipping windows, Virtual RTT, WebGPU + WebGL2 parity) [Phase 16]
```

### A. 2D Presentation, Display Calibration & Post-Processing Shaders
- **Per-System Calibration (v1)**:
  - **NES**: Mathematical NTSC YIQ palette (default) + user `.pal` load, `8:7` NTSC PAR vs `1:1` square pixel toggle, 8px overscan crop toggle.
  - **MSX**: Dynamic 256px / 512px horizontal resolution & interlaced Screen 6/7/8/10–12 presentation.
  - **SNES**: `8:7` PAR toggle, Pseudo-HiRes horizontal blending, Bob/Weave deinterlacing.
  - **NDS**: LCD gamma/color correction toggle, dual-screen layout switcher (Stacked, Side-by-Side, Hybrid) + physical hinge gap (px) toggle.
- **4 Built-In Lightweight MIT Post Shaders (v1)**:
  1. `Nearest Integer` (pixel-perfect crisp scaling)
  2. `Sharp-Bilinear` (fractional clean scaling without blur)
  3. `Lightweight CRT` (subtle scanlines + optional mild curvature)
  4. `LCD Dot Grid` (handheld sub-pixel grid for NDS/PSP)
- **Single-Pass Custom Post-Shader Preset Loader (`.wshader.json`, v1)**:
  - Schema: `{ "name": "...", "version": 1, "wgsl": "...", "glsl300": "...", "params": [p0, p1, p2, p3] }`.
  - Fixed standard uniforms exposed to custom shaders: `u_resolution (vec2)`, `u_source_size (vec2)`, `u_frame (u32)`, `u_params (vec4)`.
  - Validation & safety: Shader compilation errors, missing backend source, or GPU device validation errors are caught cleanly and **automatically fall back to `Nearest Integer`** with a non-blocking toast message. (Multipass / external-LUT shader graphs are deferred to v2.)

### B. Hardware 3D Architecture (NDS, PSP, PS1, N64, Dreamcast, Saturn & Wave 3)
- **Unified Binary `GpuCommandBuffer` (`WGP1`) + Per-System Shader Pipelines**:
  - One shared binary command decoder and one shared **64-bit content-hash Texture Cache** serve all 3D systems.
  - Each pass binds its system-specific shader pipeline (`SHADER_NDS_3D`, `SHADER_PSP_GU`, `SHADER_PSX_3D`, `SHADER_N64_RDP`, `SHADER_DC_PVR2`, `SHADER_SATURN_VDP1`, plus Wave 3 `SHADER_3DS_PICA200`, `SHADER_GC_GX`, `SHADER_PS2_GS`, `SHADER_VITA_GXM`) so hardware-specific math executes natively without uber-shader branching overhead.
- **Tiered WebGPU / WebGL2 / Host `wgpu` Parity Policy**:
  - **Full WebGPU + WebGL2 Parity (NDS, PSP, PS1, Sega Saturn)**: Both browser backends implement full feature parity and must pass automated PSNR cross-backend verification at `1×` and `2×/4×`.
  - **WebGPU First-Class + Approximate WebGL2 Fallback (N64, Dreamcast)**:
    - **N64**: WebGPU runs **Compute Shader parallel LLE RDP** (pixel-exact RDRAM effects + `1×–4×` scaling) alongside HLE `SHADER_N64_RDP`; WebGL2 falls back cleanly to HLE `SHADER_N64_RDP` vertex/fragment rendering.
    - **Dreamcast**: WebGPU runs full per-pixel **Order-Independent Transparency (OIT)** translucent sorting & modifier volumes in `SHADER_DC_PVR2`; WebGL2 falls back cleanly to approximate depth-peel / alpha-sort rendering.
  - **Host `wgpu` First-Class + Best-Effort Browser WebGPU (Wave 3: 3DS, GameCube, PS2, PS Vita)**:
    - When paired with the Local Native Server (Section 7), all rendering runs natively on **host `wgpu`** (`crates/host/renderer-wgpu`, Metal / Vulkan / DX12), unlocking compute shaders, framebuffer feedback, dual-source blending, and persistent pipeline caches required by PS2 GS and PS Vita GXM.
    - In pure in-browser `wasm32` mode, Wave 3 targets use browser WebGPU best-effort (with approximate fallback where browser limits apply).
- **Official `1×–4×` Internal 3D Resolution Scaling**:
  - Users can select `1×`, `2×`, `3×`, or `4×` 3D render target resolution on all 3D systems.
  - 2D UI/HUD layers upscale cleanly with integer scaling and composite with high-resolution 3D output on the GPU.
- **GPU→GPU Virtual Render-Target Tracking & Async Readback Cache**:
  - NDS `DISPCAPCNT` captures, PSP EDRAM render-targets (`FBP`/`ZBP`), PS1 VRAM, N64 RDRAM buffers, Dreamcast PVR2 VRAM, Saturn VDP1, GameCube EFB/XFB, PS2 GS 4 MiB eDRAM, and 3DS/Vita render targets are tracked as **virtual GPU textures** at matching internal scale — keeping render-to-texture effects 100% on the GPU with **zero CPU readback stalls**.
  - For the rare case where guest CPU code directly reads captured 3D pixels from VRAM/EDRAM, the host maintains an **async 1-frame-delayed readback cache** (via `mapAsync` in WebGPU / PBO in WebGL2 / async staging buffer in host `wgpu`, downsampling to `1×` if needed) or lightweight fallback without blocking synchronous `run_frame()`.

---

## 4. Frame Pacing, AudioWorklet DRC & Special Modes

- **Frame Pacing Loop**:
  - Driven by `requestAnimationFrame` using a fractional accumulator against exact rational `native_fps_num / native_fps_den` — running smoothly at native speed on 60 Hz, 120 Hz, 144 Hz, and VRR monitors.
  - **Spiral-of-death cap**: `max_frames_per_tick = 2` (never stalls the tab trying to catch up after tab-switch or background throttling).
  - **Optional Auto-Frameskip**: Disabled by default on 8/16-bit; user-toggleable (especially helpful on lower-end laptops for heavy NDS/PSP scenes).
- **Fast-Forward & Rewind**:
  - **Fast-Forward**: `2×`, `4×`, or uncapped modes with audio cleanly muted/ramped to zero.
  - **Rewind**: `1×` or `2×` smooth reverse playback stepping back through the Dirty-Page XOR+`lz4` ring buffer with audio muted (64 MiB cap in `wasm32`, configurable 256–512 MiB on Local Native Server; default Off in `wasm32` for high-RAM Wave 3 targets like PS Vita — see [`03-storage-and-savestate.md`](03-storage-and-savestate.md)).
- **Audio Pipeline (`AudioWorklet` + 16-Tap+ SIMD Sinc DRC)**:
  - Host `AudioContext` targets `48000` Hz stereo (`44100` Hz auto-adapted via actual `sampleRate`).
  - Ring buffer capacity `4096–8192` stereo frames (~85–171 ms; currently `8192` frames in `apps/web`), target watermark `1024–2048` stereo frames (~21–43 ms; currently `2048` frames in the hardened NDS/3D audio pipeline).
  - Dynamic Rate Control adjusts the 16-tap+ polyphase windowed-Sinc ratio smoothly within `±0.5%` to eliminate buffer underruns/overruns.
  - Automatically resumes `AudioContext` on first user gesture and suspends cleanly on pause/tab-hide.

---

## 5. PSP WebCodecs Media & `sceUtility` UI Integration

- **Async `WebCodecs` H.264 Prefetch (`sceMpeg`)**:
  - When `sys-psp` submits compressed H.264 access units, the Worker feeds a non-blocking `VideoDecoder` prefetch ring buffer (1–2 frame lead time). Synchronous `run_frame()` consumes the latest ready decoded frame (holding the previous frame on initial latency) without ever awaiting inside Rust/WASM.
  - Browsers lacking `VideoDecoder` H.264 support (and headless CLI) gracefully fall back to a silent/skip stub so gameplay progresses uninterrupted.
- **`sceUtility` System Dialogs**:
  - Clean, accessible Vanilla TS modal dialogs render SaveData confirmation, message prompts, and On-Screen Keyboard (OSK) requests triggered by `sys-psp-hle`.

---

## 6. Pure Vanilla TypeScript UI & Accessibility

- **Zero Framework Dependencies**: Native DOM, CSS custom properties, and lightweight Web Components (`<wmul-toolbar>`, `<wmul-input-mapper>`, `<wmul-storage-panel>`, `<wmul-cheat-panel>`, `<wmul-hud>`, and `<wmul-server-panel>` in `apps/web/src/ui/components/wmul-server-panel.ts` for Local Native Server pairing, adaptive transport override, and jailed library browsing).
- **Local Native Server Client & Static Isolation Headers**:
  - `apps/web/src/server/` implements the zero-dependency TypeScript local server client layer: `protocol.ts` (`LocalServerProtocol v1` binary wire codec), `lz4-tile-decoder.ts` (clean-room LZ4 raw block / 32×32 dirty-tile reconstructor + adaptive `WebCodecs` video presenter), `core-instance.ts` (unified `CoreInstance` interface shared by `WasmHybridCore` and `LocalServerCore`), and `local-server-core.ts` (loopback WebSocket transport, `#server=` URL-fragment token stripping via `parseServerFragment`, 4P rumble/HUD telemetry, and Dual Media chunk streaming).
  - `apps/web/public/_headers` configures `Cross-Origin-Opener-Policy: same-origin` and `Cross-Origin-Embedder-Policy: require-corp` for static hosts (Cloudflare Pages / Netlify), activating Mode A `SharedArrayBuffer` automatically with zero-config Mode B `Transferable` fallback where custom headers are unavailable.
- **Local 4P + Rumble + Secondary LCD + Responsive Virtual Touch Controls**:
  - Supports up to **4 local Web Gamepads** (Phase 4.5+ 128B `InputFrame` with 6 axes/player including analog triggers) plus `vibrationActuator` **Rumble** feedback and split keyboard layouts.
  - Supports secondary display rendering (`display_id = 1`) for NDS & 3DS dual screens and **Dreamcast VMU `48×32` LCD** panel.
  - Auto-generated responsive touch controller overlays rendered with **original neutral MIT SVGs** (zero vendor logos or trademarked button glyphs).
- **Live Telemetry HUD**: Worker/Server frame time (ms), GPU time (ms), audio buffer fill %, active runtime & transport mode (`Pure WASM [SAB/Transferable]` vs `Local Server [Raw/LZ4 or WebCodecs]`), active GPU backend (`WebGPU` / `WebGL2` / `Host wgpu`), active CPU backend (`IR+SIMD` / `WASM-JIT` / `Cranelift`), and Rewind buffer usage (MiB).

---

## 7. Optional Local Native Server Transport (Implemented — Phase 5.5)

`apps/web` runs 100% standalone in the browser with zero installation, and optionally pairs with a **Local Native Server** (`LocalServerCore` implementing `CoreInstance`) to run all 35 systems natively on 64-bit host hardware with **Cranelift JIT** (`crates/core/jit-native`) and standalone unified **host `wgpu`** rendering (`crates/host/renderer-wgpu`). See [`06-local-native-server.md`](06-local-native-server.md) for the complete protocol, security, and implementation specification.

### A. Dual First-Class Server Hosts & Connection Security
- **Identical `LocalServerProtocol v1` Wire Contract**: `apps/web` connects transparently to either:
  1. **Pure Rust Single-Binary Server**: `wasmulator serve` (`apps/cli`, zero Node.js dependency, zero FFI overhead).
  2. **Node.js `napi-rs` Server**: `npx @wasmulator/server` (`crates/host/server-napi` + `apps/server`, zero Rust toolchain required).
  Both embed the exact same shared Tier-3 stack (**`crates/host/server`** composing **`crates/host/engine`** + **`crates/host/renderer-wgpu`**).
- **Strict Loopback + Pairing Token + Origin Allowlist**:
  - Binds strictly to **`127.0.0.1`** loopback by default (never `0.0.0.0` without explicit opt-in).
  - Hosted HTTPS `apps/web` connects over `ws://127.0.0.1:<port>` authenticated with a **one-time pairing token** and a **strict HTTP `Origin` allowlist** (preventing unauthorized cross-site WebSocket hijacking from other tabs).
- **`--serve-web` Mode (Safari & Mixed-Content Compatibility)**:
  - Running `wasmulator serve --serve-web` (or `npx @wasmulator/server --serve-web`) serves the static `apps/web` bundle locally on `http://localhost:<port>` alongside the WebSocket endpoint, guaranteeing smooth pairing on Safari and browsers enforcing strict HTTPS→loopback mixed-content policies with zero custom TLS certificates.

### B. Unified Host `wgpu` Canvas Presentation & Adaptive Video/Audio
- Whenever connected to the local server, **every system renders natively via host `wgpu`** (`crates/host/renderer-wgpu`, Metal / Vulkan / DX12), eliminating browser WebGPU driver inconsistencies and enabling full Wave 3 GPU capabilities.
- **Adaptive Local Video Transport**:
  - **`1×` / low-res (`≤ 640×480`)**: Streams **Lossless Raw / LZ4 dirty-tile** frames (`< 0.5 ms` loopback, pixel-exact) directly to the browser canvas (preserving built-in/custom `.wshader.json` post-shaders client-side if desired).
  - **`2×–4×` / high-res (`> 640×480` / HD)**: Streams **low-latency intra / zero-B-frame hardware H.264 / AV1** decoded on the client via browser **`WebCodecs` `VideoDecoder`** directly onto the canvas (with a manual lossless raw toggle for pixel-purists).
- **Audio**: Streams uncompressed **48 kHz stereo `f32` PCM** directly into `apps/web`'s existing `AudioWorklet` ring buffer with DRC.

### C. Dual Media Source
- **0-Copy Host File Access (`std::fs::File`)**: Users can browse and launch ROMs/ISOs from configured local directories on the server machine with zero copying (instant seeks on 4.7 GiB PS2 DVDs and 1–4 GiB 3DS/GC/Vita dumps) and native save persistence.
- **Browser Drag-and-Drop Fallback**: Dropping a local file into the browser UI continues working seamlessly — streaming chunks on demand to the connected local server or running locally in pure in-browser WASM.

### D. Packaging & Distribution Channels
| Channel | Artifact | Distribution |
| --- | --- | --- |
| **Static Web SPA (`apps/web`)** | Zero-install Vanilla TS + `.wasm` bundle | **GitHub Pages / Cloudflare Pages** (COOP/COEP headers for SAB primary + automatic Transferable fallback) |
| **Rust CLI & Local Server (`wasmulator`)** | Native single binary (CLI + TUI + `wasmulator serve`) | **GitHub Releases** prebuilt archives (`darwin-arm64`, `darwin-x64`, `linux-x64`, `linux-arm64`, `win32-x64`), **Homebrew**, and **`cargo install`** |
| **Node.js `napi-rs` Server (`@wasmulator/server`)** | npm package + prebuilt platform `.node` binaries | **npm registry** (`npx @wasmulator/server` with zero Rust compiler required) |
