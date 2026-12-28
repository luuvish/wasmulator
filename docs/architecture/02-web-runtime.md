# Web Runtime & Frontend Architecture (`apps/web`)

`apps/web` is built with **Vite + pure Vanilla TypeScript** (no React/Vue/Svelte framework) to keep bundle sizes tiny, startup instant, runtime overhead minimal, and the npm license surface trivially auditable.

---

## 1. Per-System Dynamic WASM Loading

Each system is compiled as an independent `wasm32-unknown-unknown` binary with `wasm-opt -O3 --enable-simd` (with scalar fallback detection if needed):

- `wasmulator-nes.wasm`
- `wasmulator-msx.wasm`
- `wasmulator-snes.wasm`
- `wasmulator-nds.wasm`
- `wasmulator-psp.wasm`

### Loading Lifecycle
1. Main UI loads only the tiny Vanilla TS shell (~20–40 KiB gzipped).
2. User selects a system (or drops a media file whose extension/header auto-detects the system).
3. Shell spawns (or reuses) a dedicated **Emulator Web Worker** and dynamically fetches `wasmulator-<system>.wasm` using `WebAssembly.instantiateStreaming`.
4. Worker queries `SystemDescriptor` JSON/binary metadata from the loaded WASM module and sends it to the Main Thread.
5. Main Thread configures the Canvas viewport(s), AudioWorklet, input bindings, firmware prompts (if required), and storage handles.

---

## 2. Threading & Memory Sharing: Dual Mode (SAB + Transferable)

The runtime detects `globalThis.crossOriginIsolated && typeof SharedArrayBuffer !== "undefined"` at startup and selects the optimal transport automatically:

| Transport Channel | Mode A: `SharedArrayBuffer` (COOP/COEP present — Primary) | Mode B: `Transferable` Fallback (Static hosts without COOP/COEP) |
| --- | --- | --- |
| **Input (Main → Worker)** | Lock-free atomic slot in `SharedArrayBuffer` (zero message overhead) | `postMessage` packed `ArrayBuffer` once per frame (or on input event) |
| **Video (Worker → Render)** | Direct rendering via `OffscreenCanvas` inside Worker **or** double-buffered SAB pixel/command ring | `OffscreenCanvas` inside Worker (preferred, zero copy!) or `Transferable` `ArrayBuffer` swap |
| **Audio (Worker → AudioWorklet)** | Lock-free SPSC `Float32Array` ring buffer in `SharedArrayBuffer` + `Atomics` read/write indices | Batched `Float32Array` chunks posted over `MessagePort` directly from Worker → `AudioWorkletNode` |
| **Audio DRC Feedback** | Worker reads `Atomics.load(fillLevel)` directly each frame | `AudioWorklet` reports buffer fill watermark every 4 audio quanta (~10.7 ms) |

> **Deployment Recommendation**: Production deployments should serve `Cross-Origin-Opener-Policy: same-origin` and `Cross-Origin-Embedder-Policy: require-corp` to activate Mode A (lowest audio latency, zero-copy messaging). Mode B guarantees `wasmulator` still works seamlessly on static hosts like standard GitHub Pages.

---

## 3. Host Rendering Architecture: WebGPU Primary + WebGL2 Fallback

To keep WASM cores lightweight and avoid bundling heavy Rust GPU stacks into every `.wasm` file, **all GPU API calls live in a single shared TypeScript host renderer** (`apps/web/src/renderer/`):

```text
apps/web/src/renderer/
├── types.ts             # Shared RenderBackend interface & GpuCommandBuffer decoder
├── webgpu-backend.ts    # Primary backend (WGSL shaders, OffscreenCanvas WebGPU context)
├── webgl2-backend.ts    # Fallback backend (GLSL ES 3.00 shaders, WebGL2 context)
└── shaders/             # Minimal 2D presentation + NDS/PSP 3D shaders (MIT SPDX)
```

### Two Rendering Paths

1. **2D Presentation Path (NES, MSX, SNES, NDS 2D layers, PSP 2D blits)**:
   - Uploads RGBA8888 pixel buffer to GPU texture (`queue.writeTexture` in WebGPU / `texSubImage2D` in WebGL2).
   - Applies crisp integer scaling, aspect-ratio correction, optional subtle CRT/LCD post-filter shaders, and multi-screen layout composition (for NDS top/bottom screens).
2. **3D Hardware-Accelerated Path (NDS GX, PSP GU)**:
   - The Rust core records frame geometry/state into a flat binary **`GpuCommandBuffer`** inside WASM linear memory.
   - Commands use a compact, fixed-header binary protocol:
     - `CMD_BEGIN_PASS` (target framebuffer, clear color/depth, viewport, scissor)
     - `CMD_UPLOAD_TEXTURE` (texture hash key, format, dimensions, mip/clut data — host caches textures by 64-bit content hash to avoid re-uploading unchanged textures!)
     - `CMD_SET_PIPELINE_STATE` (depth test/write, alpha blend, cull face, alpha test, fog/lighting flags)
     - `CMD_SET_UNIFORMS` (projection/view/model/texture matrices, material/light colors)
     - `CMD_DRAW_INDEXED` / `CMD_DRAW_ARRAYS` (vertex buffer slice, primitive topology: triangles/strips/lines/sprites)
     - `CMD_COMPOSITE_2D` (alpha-blend 2D tile/HUD layer over or under 3D output)
   - Both `webgpu-backend.ts` and `webgl2-backend.ts` decode the **exact same `GpuCommandBuffer`**, ensuring clean separation and deterministic cross-backend validation.

---

## 4. Audio Pipeline (`AudioWorklet` + Dynamic Rate Control)

- **Sample Rate**: Host `AudioContext` requested at `48000` Hz (if the OS forces `44100` Hz, the actual `audioContext.sampleRate` is passed to the Worker so `DrcResampler` adapts automatically).
- **Ring Buffer**: Capacity `4096` stereo frames (~85 ms max), target watermark `1024` stereo frames (~21 ms latency in Mode A; ~32 ms in Mode B).
- **Dynamic Rate Control (DRC)**:
  - Each frame, `DrcResampler` computes `ratio = nominal_ratio * (1.0 + k * (target_fill - current_fill) / capacity)` clamped to `±0.5%`.
  - Eliminates audio buffer underruns/overruns caused by mismatches between native console frame rates (e.g., 59.7275 Hz GBA/NDS, 60.0988 Hz NES/SNES) and host 60 Hz / 120 Hz displays.

---

## 5. Vanilla TypeScript UI Principles

- **Zero Framework Dependencies**: Standard DOM APIs, CSS custom properties, and lightweight Web Components (`<wmul-toolbar>`, `<wmul-input-mapper>`, `<wmul-storage-panel>`).
- **Auto-Generated Controls**: Driven entirely by `SystemDescriptor` metadata (port list, key matrix, touch layout, media slots, firmware slots).
- **Frame Pacing Loop**:
  - Driven by `requestAnimationFrame` with fractional frame accumulator (supporting 60 Hz, 120 Hz, 144 Hz, and VRR monitors without running at 2× speed on 120 Hz displays).
  - Supports Pause, Step Frame, Fast-Forward (uncapped frames with audio muted/decimated), Save/Load State slots, and live HUD metrics (Worker frame ms, GPU frame ms, Audio buffer %, FPS).
- **Neutral Brand & IP Hygiene**: All icons and virtual controller overlays are original minimal MIT SVGs; zero manufacturer logos or trademarked button glyphs.
