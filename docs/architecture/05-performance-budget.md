# Performance Budget & Optimization Strategy

**wasmulator** prioritizes **performance first, then accuracy**: a feature or accuracy improvement that breaks smooth 60fps playback in desktop Web browsers is treated as a performance bug and must be optimized before merging.

---

## 1. Mandatory Frame-Time Budgets (Desktop Web, Single Worker)

Target baseline hardware: mid-range modern desktop/laptop (e.g., Apple M-series or Intel Core i5 / AMD Ryzen 5) running Chromium, Firefox, or Safari at 60fps (`16.67 ms` total frame period).

| System | Worker Frame Budget (Target) | Hard Ceiling (60fps) | CLI Native Headless Target | Notes |
| --- | ---: | ---: | ---: | --- |
| **NES** | **≤ 4.0 ms** | 8.0 ms | ≥ 20× realtime (≥ 1200 FPS) | 2D scanline PPU, 20+ mappers |
| **MSX (1/2/2+)** | **≤ 4.0 ms** | 8.0 ms | ≥ 15× realtime (≥ 900 FPS) | V9958 YJK/YAE + OPLL/SCC |
| **SNES** | **≤ 4.0 ms** | 8.0 ms | ≥ 10× realtime (≥ 600 FPS) | SuperFX/SA-1 worst-case ceiling ≤ 6.0 ms Web |
| **NDS** | **≤ 10.0 ms** | 14.0 ms | ≥ 5× realtime (≥ 300 FPS) | Dual ARM + HW 3D cmd emitter |
| **PSP** | **≤ 14.0 ms** | 16.0 ms | ≥ 3× realtime (≥ 180 FPS) | Stage 2 WASM-JIT engaged if Stage 1 > 14 ms |

### CI Benchmark Regression Gate
- Every PR touching `crates/chips/*`, `crates/systems/*`, or `crates/runtime-common` runs `wasmulator bench` on canonical open-source benchmark ROMs/workloads.
- **Warning threshold**: > 5% frame-time regression vs `main` baseline.
- **Failure / Block threshold**: **> 10% frame-time regression** (requires explicit optimization or justified ADR sign-off).
- WASM release builds are profiled with both size tracking (per-core gzipped `.wasm` size budget: 8/16-bit ≤ 300 KiB, NDS/PSP ≤ 1.5 MiB) and real browser Worker frame-time benchmarks.

---

## 2. Core Engineering Techniques for High WASM Performance

### A. Event-Driven Scheduler (No Cycle-by-Cycle Master Tick)
- Instead of ticking every peripheral every cycle, each system uses a fixed-capacity binary heap / sorted array `EventScheduler` (stack-allocated, zero heap allocation).
- The CPU runs tightly until `scheduler.next_event_cycle()` (next scanline, HBlank/VBlank, audio sample, timer IRQ, or DMA trigger), amortizing dispatch overhead over hundreds or thousands of cycles.

### B. Static Dispatch & Zero Allocation in Hot Loops
- Zero `Box<dyn ...>`, zero `Vec::push` reallocations, and zero `HashMap` lookups inside CPU/PPU/APU execution loops.
- Memory buses use concrete generic bounds (`B: Bus`) and **Fastmem Page Tables**:
  - Divide address space into fixed pages (e.g., 4 KiB pages → array of `Option<*mut u8>` / slice indices).
  - Common RAM/ROM reads resolve in 1 array lookup + 1 bounds-checked load; MMIO pages fall back to the slow register handler.

### C. Scanline & Catch-Up Rendering
- 2D PPUs/VDPs render whole scanlines (8-bit/16-bit) with tile/palette dirty tracking and catch-up sync only when mid-scanline registers change (raster effects, SNES HDMA, MSX line interrupts).
- Pixel output writes directly into linear RGBA8888 slices using tight loops amenable to LLVM auto-vectorization and `wasm32 simd128`.

### D. Hardware 3D Offloading (NDS / PSP)
- Never software-rasterize 3D scenes in WASM by default.
- CPU cores only transform/decode display lists into batched `GpuCommandBuffer` vertices/uniforms and deduplicate textures via fast 64-bit hashes; actual rasterization, depth buffering, blending, and shading execute on the host GPU via WebGPU/WebGL2.

### E. Two-Stage High-Clock CPU Execution Strategy (NDS & PSP)
WASM enforces W^X (no raw native machine-code JIT in the browser), so high-clock CPUs (ARM9 @ 67 MHz, PSP Allegrex @ 333 MHz) use a pluggable execution backend:

1. **Stage 1 — Decoded IR Superblock Interpreter + WASM SIMD (`simd128`)**:
   - Decode hot basic blocks once into compact, pre-decoded micro-op arrays (eliminating bitfield decoding inside inner loops).
   - Fuse common idioms (idle spin-loops, `memcpy`/`memset` HLE traps, constant PC branches) and accelerate PSP VFPU 4×4 matrix/vector operations with `core::arch::wasm32` SIMD intrinsics.
   - Invalidate cached blocks on self-modifying code / instruction-cache flush (`icache` invalidate or write-watch page flags).
2. **Stage 2 — Dynamic WASM-JIT (Escalation Path for PSP / Heavy NDS)**:
   - When profiling shows Stage 1 cannot meet the ≤ 14 ms PSP budget on representative 3D workloads, hot basic blocks are compiled by a pure-Rust WASM bytecode emitter into small dynamic `.wasm` modules instantiated via `WebAssembly.Module` inside the Worker, sharing the emulator's linear `WebAssembly.Memory`!
   - Designing `cpu-mips-allegrex` (and `cpu-arm`) with an explicit `BlockExecutor` trait guarantees Stage 2 plugs in cleanly without modifying memory maps, HLE syscalls, or GPU code.

---

## 3. Build & Profile Flags

- Rust release profile for WASM: `opt-level = 3`, `lto = "fat"`, `codegen-units = 1`, `panic = "abort"`, followed by `wasm-opt -O3 --enable-simd --strip-debug`.
- Avoid `core::fmt` formatting machinery inside `sys-*` release builds to keep `.wasm` binaries small and instruction caches warm.
