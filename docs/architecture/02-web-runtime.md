# Web Runtime & Frontend Architecture (`apps/web`)

`apps/web` is built with **Vite + pure Vanilla TypeScript** (zero UI framework dependencies) targeting **modern evergreen desktop & tablet browsers** (Chromium, Firefox, Safari) with WebAssembly `simd128` enabled.

---

## 1. Per-System Single-Target WASM Modules (`wasm32 + simd128`)

Each system compiles to a **single** optimized `wasm32-unknown-unknown` binary with `+simd128` enabled (`wasm-opt -O3 --enable-simd --strip-debug`) — 5 v1 modules (Phases 1–5) plus 11 independent Post-v1 modules (Phases 6–15) = **16 `.wasm` modules total** (no dual scalar/SIMD build matrix):

- **v1 (Phases 1–5)**: `wasmulator-nes.wasm`, `wasmulator-msx.wasm`, `wasmulator-snes.wasm`, `wasmulator-nds.wasm`, `wasmulator-psp.wasm`
- **Post-v1 Expansion (Phases 6–15)**: `wasmulator-gba.wasm`, `wasmulator-gb.wasm`, `wasmulator-psx.wasm`, `wasmulator-pce.wasm`, `wasmulator-pc88.wasm`, `wasmulator-md.wasm`, `wasmulator-sms.wasm`, `wasmulator-x68k.wasm`, `wasmulator-pc98.wasm`, `wasmulator-n64.wasm`, `wasmulator-dc.wasm`

### Dynamic Loading Lifecycle
1. Main UI loads the minimal Vanilla TS shell (~25–45 KiB gzipped).
2. User picks a system or drops a local media file (auto-detected by extension & header).
3. Shell spawns/reuses a Dedicated **Emulator Web Worker** and dynamically instantiates `wasmulator-<system>.wasm` via `WebAssembly.instantiateStreaming`.
4. Worker queries `SystemDescriptor` over the **Hybrid ABI** (`wasm-bindgen` control plane) and initializes fixed linear-memory hot buffers.
5. Main Thread configures Canvas viewport(s), `AudioWorklet`, dynamic input bindings (plus responsive neutral SVG virtual controls), firmware slots, and storage handles.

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
    ├── nds_3d.*             # SHADER_NDS_3D (toon/highlight, W-buffer, edge/fog, alpha)
    └── psp_gu.*             # SHADER_PSP_GU (bone skinning, lighting, stencil, color key)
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

### B. Hardware 3D Architecture (NDS, PSP, PS1, N64, Dreamcast)
- **Unified Binary `GpuCommandBuffer` (`WGP1`) + Per-System Shader Pipelines**:
  - One shared binary command decoder and one shared **64-bit content-hash Texture Cache** serve all 3D systems.
  - Each pass binds its system-specific shader pipeline (`SHADER_NDS_3D`, `SHADER_PSP_GU`, `SHADER_PSX_3D`, `SHADER_N64_RDP`, `SHADER_DC_PVR2`) so hardware-specific math executes natively without uber-shader branching overhead.
- **Tiered WebGPU / WebGL2 Parity Policy**:
  - **Full WebGPU + WebGL2 Parity (NDS, PSP, PS1)**: Both backends implement full feature parity and must pass automated PSNR cross-backend verification at `1×` and `2×/4×`.
  - **WebGPU First-Class + Approximate WebGL2 Fallback (N64, Dreamcast)**:
    - **N64**: WebGPU runs **Compute Shader parallel LLE RDP** (pixel-exact RDRAM effects + `1×–4×` scaling) alongside HLE `SHADER_N64_RDP`; WebGL2 falls back cleanly to HLE `SHADER_N64_RDP` vertex/fragment rendering.
    - **Dreamcast**: WebGPU runs full per-pixel **Order-Independent Transparency (OIT)** translucent sorting & modifier volumes in `SHADER_DC_PVR2`; WebGL2 falls back cleanly to approximate depth-peel / alpha-sort rendering.
- **Official `1×–4×` Internal 3D Resolution Scaling**:
  - Users can select `1×`, `2×`, `3×`, or `4×` 3D render target resolution on all 3D systems.
  - 2D UI/HUD layers upscale cleanly with integer scaling and composite with high-resolution 3D output on the GPU.
- **GPU→GPU Virtual Render-Target Tracking & Async Readback Cache**:
  - NDS `DISPCAPCNT` captures, PSP EDRAM render-targets (`FBP`/`ZBP`), PS1 VRAM, N64 RDRAM buffers, and Dreamcast PVR2 VRAM are tracked as **virtual GPU textures** at matching internal scale — keeping render-to-texture effects 100% on the GPU with **zero CPU readback stalls**.
  - For the rare case where guest CPU code directly reads captured 3D pixels from VRAM/EDRAM, the host maintains an **async 1-frame-delayed readback cache** (via `mapAsync` in WebGPU / PBO in WebGL2, downsampling to `1×` if needed) or lightweight fallback without blocking synchronous `run_frame()`.

---

## 4. Frame Pacing, AudioWorklet DRC & Special Modes

- **Frame Pacing Loop**:
  - Driven by `requestAnimationFrame` using a fractional accumulator against exact rational `native_fps_num / native_fps_den` — running smoothly at native speed on 60 Hz, 120 Hz, 144 Hz, and VRR monitors.
  - **Spiral-of-death cap**: `max_frames_per_tick = 2` (never stalls the tab trying to catch up after tab-switch or background throttling).
  - **Optional Auto-Frameskip**: Disabled by default on 8/16-bit; user-toggleable (especially helpful on lower-end laptops for heavy NDS/PSP scenes).
- **Fast-Forward & Rewind**:
  - **Fast-Forward**: `2×`, `4×`, or uncapped modes with audio cleanly muted/ramped to zero.
  - **Rewind**: `1×` or `2×` smooth reverse playback stepping back through the Dirty-Page XOR+`lz4` ring buffer with audio muted.
- **Audio Pipeline (`AudioWorklet` + 16-Tap+ SIMD Sinc DRC)**:
  - Host `AudioContext` targets `48000` Hz stereo (`44100` Hz auto-adapted via actual `sampleRate`).
  - Ring buffer capacity `4096` stereo frames (~85 ms), target watermark `1024` stereo frames (~21 ms in Mode A, ~32 ms in Mode B).
  - Dynamic Rate Control adjusts the 16-tap+ polyphase windowed-Sinc ratio smoothly within `±0.5%` to eliminate buffer underruns/overruns.
  - Automatically resumes `AudioContext` on first user gesture and suspends cleanly on pause/tab-hide.

---

## 5. PSP WebCodecs Media & `sceUtility` UI Bridge

- **Async `WebCodecs` H.264 Prefetch (`sceMpeg`)**:
  - When `sys-psp` submits compressed H.264 access units, the Worker feeds a non-blocking `VideoDecoder` prefetch ring buffer (1–2 frame lead time). Synchronous `run_frame()` consumes the latest ready decoded frame (holding the previous frame on initial latency) without ever awaiting inside Rust/WASM.
  - Browsers lacking `VideoDecoder` H.264 support (and headless CLI) gracefully fall back to a silent/skip stub so gameplay progresses uninterrupted.
- **`sceUtility` System Dialogs**:
  - Clean, accessible Vanilla TS modal dialogs render SaveData confirmation, message prompts, and On-Screen Keyboard (OSK) requests triggered by `sys-psp-hle`.

---

## 6. Pure Vanilla TypeScript UI & Accessibility

- **Zero Framework Dependencies**: Native DOM, CSS custom properties, and lightweight Web Components (`<wmul-toolbar>`, `<wmul-input-mapper>`, `<wmul-storage-panel>`, `<wmul-cheat-panel>`, `<wmul-hud>`).
- **Local 4P + Rumble + Secondary LCD + Responsive Virtual Touch Controls**:
  - Supports up to **4 local Web Gamepads** (Phase 4.5+ 128B `InputFrame` with 6 axes/player including analog triggers) plus `vibrationActuator` **Rumble** feedback and split keyboard layouts.
  - Supports secondary display rendering (`display_id = 1`) for NDS dual screens and **Dreamcast VMU `48×32` LCD** panel.
  - Auto-generated responsive touch controller overlays rendered with **original neutral MIT SVGs** (zero vendor logos or trademarked button glyphs).
- **Live Telemetry HUD**: Worker frame time (ms), GPU time (ms), audio buffer fill %, active transport mode (SAB vs Transferable), active GPU backend (WebGPU vs WebGL2), and Rewind buffer usage (MiB).
