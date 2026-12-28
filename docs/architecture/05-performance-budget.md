# Performance Budget & Optimization Strategy

**wasmulator** prioritizes **performance first, then accuracy**: any feature or accuracy refinement that breaks smooth 60fps desktop Web playback is treated as a performance bug and must be optimized before merging.

---

## 1. Mandatory Frame-Time Budgets (Desktop Web, Single Worker)

Target baseline hardware: mid-range modern desktop/laptop (e.g., Apple M-series or Intel Core i5 / AMD Ryzen 5) running evergreen Chromium, Firefox, or Safari at 60fps (`16.67 ms` period) with `wasm32 + simd128`.

| System | Worker Frame Budget (Target) | Hard Ceiling (60fps) | CLI Native Headless Target | Max Gzipped `.wasm` Budget |
| --- | ---: | ---: | ---: | ---: |
| **NES** | **≤ 4.0 ms** | 8.0 ms | ≥ 20× realtime (≥ 1200 FPS) | ≤ 300 KiB |
| **MSX (1/2/2+)** | **≤ 4.0 ms** | 8.0 ms | ≥ 15× realtime (≥ 900 FPS) | ≤ 400 KiB |
| **SNES** | **≤ 4.0 ms** *(≤ 6.0 ms SuperFX/SA-1)* | 8.0 ms | ≥ 10× realtime (≥ 600 FPS) | ≤ 450 KiB |
| **NDS** | **≤ 10.0 ms** | 14.0 ms | ≥ 5× realtime (≥ 300 FPS) | ≤ 1.2 MiB |
| **PSP** | **≤ 14.0 ms** | 16.0 ms | ≥ 3× realtime (≥ 180 FPS) | ≤ 1.5 MiB |

### Subsystem Overhead Budgets
- **16-Tap+ Windowed-Sinc SIMD DRC Audio Resampler**: **< 0.05 ms/frame** (4-wide `f32x4` SIMD dot product over ~800 stereo frames/frame = ~3,200 SIMD ops/frame).
- **Rewind Snapshot (Dirty-Page XOR + `lz4`)**: **< 0.15 ms/frame** on 8/16-bit (1-frame stride); **< 0.8 ms/keyframe** amortized (`< 0.15 ms/frame` average) on NDS/PSP (4–10 frame stride over Dirty-Page bitset only).
- **SaveState (`WMLT` + `lz4`)**: **≤ 50 ms** on 32–64 MiB PSP states, **≤ 2 ms** on 8/16-bit states.
- **Universal Cheat Engine**: **0.00 ms** in CPU/bus hot loops (RAM cheats run once per frame; ROM compare-and-replace cheats use Copy-on-Write patched Fastmem pages).

### CI Benchmark Regression Gate
- Every PR touching `crates/chips/*`, `crates/systems/*`, or `crates/runtime-common` runs `wasmulator bench` on canonical open-source workloads.
- **Warning threshold**: > 5% frame-time regression vs `main`.
- **Hard Failure / Block threshold**: **> 10% frame-time regression** (must be optimized or justified with an ADR).

---

## 2. Core Engineering Techniques for High WASM Performance

### A. Event-Driven Scheduler (No Cycle-by-Cycle Master Tick)
- Fixed-capacity stack-allocated `EventScheduler` (zero heap allocation).
- CPUs execute tightly until `scheduler.next_event_cycle()` (next scanline, HBlank/VBlank, audio sample/DMA, timer IRQ, or coprocessor sync point).

### B. Static Dispatch, Fastmem & Dirty-Page Write-Watch
- Zero `Box<dyn ...>`, zero `Vec` reallocations, and zero `HashMap` lookups inside hot execution loops.
- 4 KiB **Fastmem Page Tables** resolve common RAM/ROM reads in one table lookup; MMIO pages branch to register handlers.
- Write paths to guest RAM set a single bit in a compact `dirty_pages: [u64; N]` bitset (1 branchless bitwise OR), powering **both** self-modifying code / IR block invalidation **and** O(dirty) Rewind XOR-delta snapshots simultaneously!

### C. Scanline & Catch-Up Rendering + `wasm32 simd128`
- 2D PPUs/VDPs (NES, MSX TMS9918A/V9938/V9958, SNES Modes 0–7, NDS 2D) render whole scanlines with tile/palette dirty caching and mid-scanline catch-up sync only on register mutations.
- Single release target **`wasm32-unknown-unknown + simd128`** allows unconditional use of `core::arch::wasm32` SIMD for 16-tap+ Sinc audio resampling, pixel blending/YJK-to-RGBA conversion, MSX FM/OPL4 mixing, and PSP VFPU 4×4 matrix math.

### D. Hardware 3D Offloading & Virtual RTTs (NDS / PSP)
- CPU cores emit compact binary `GpuCommandBuffer` batches and deduplicate textures via 64-bit hashes; all rasterization, depth/W-buffering, `1×–4×` upscaling, and shader execution run on the host GPU (WebGPU primary / WebGL2 fallback) using dedicated `SHADER_NDS_3D` / `SHADER_PSP_GU` pipelines.
- NDS `DISPCAPCNT` and PSP EDRAM RTTs stay GPU-resident as virtual render targets (zero synchronous GPU→CPU stalls).

### E. Two-Stage High-Clock CPU Execution Strategy (NDS & PSP)
WASM enforces W^X (no raw native machine-code JIT), so `cpu-mips-allegrex` (and `cpu-arm`) isolate execution behind a `BlockExecutor` trait:

1. **Stage 1 — Decoded IR Superblock Interpreter + `wasm32 simd128`**:
   - Decodes hot basic blocks once into compact pre-decoded micro-op arrays, eliminates bitfield decoding inside inner loops, fuses idle/halt spin-loops, and accelerates PSP VFPU via `simd128`.
2. **Stage 2 — Dynamic WASM-JIT (Escalation Path for PSP / Heavy NDS)**:
   - Engaged automatically if Stage 1 exceeds the **14.0 ms** PSP frame budget on target 3D workloads.
   - A pure-Rust WASM bytecode emitter compiles hot MIPS basic blocks into small dynamic `.wasm` modules instantiated via `WebAssembly.Module` inside the Worker, sharing linear `WebAssembly.Memory` directly — requiring zero changes to HLE, bus, or GU subsystems.

---

## 3. Build & Profile Flags

- **Single WASM Target**: `RUSTFLAGS="-C target-feature=+simd128"` on `wasm32-unknown-unknown` (`opt-level = 3`, `lto = "fat"`, `codegen-units = 1`, `panic = "abort"`), post-processed with `wasm-opt -O3 --enable-simd --strip-debug`.
- Release `sys-*` crates avoid `core::fmt` formatting bloat inside hot paths to keep instruction caches warm and `.wasm` binaries within budget.
