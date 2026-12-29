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

### Post-v1 Expansion Budgets (Phase 6 – Phase 21)

| Phase | System | Worker Frame Budget (Target) | Hard Ceiling (60fps) | CLI Native Headless Target | Max Gzipped `.wasm` Budget |
| :---: | --- | ---: | ---: | ---: | ---: |
| 6 | **GBA** | **≤ 3.0 ms** | 6.0 ms | ≥ 15× realtime (≥ 900 FPS) | ≤ 400 KiB |
| 7 | **GB / GBC** | **≤ 2.0 ms** | 5.0 ms | ≥ 30× realtime (≥ 1800 FPS) | ≤ 300 KiB |
| 8 | **PS1 / PSX** | **≤ 10.0 ms** | 14.0 ms | ≥ 5× realtime (≥ 300 FPS) | ≤ 1.2 MiB |
| 9 | **PC Engine / CD-ROM²** | **≤ 4.0 ms** | 8.0 ms | ≥ 15× realtime (≥ 900 FPS) | ≤ 450 KiB |
| 10 | **NEC PC-8801** *(incl. embedded JIS font)* | **≤ 4.0 ms** | 8.0 ms | ≥ 15× realtime (≥ 900 FPS) | ≤ 700 KiB |
| 11 | **Sega Mega Drive** | **≤ 4.0 ms** | 8.0 ms | ≥ 15× realtime (≥ 900 FPS) | ≤ 450 KiB |
| 11 | **Master System / Game Gear / SG-1000** (`sys-sms`) | **≤ 2.0 ms** | 5.0 ms | ≥ 25× realtime (≥ 1500 FPS) | ≤ 300 KiB |
| 12 | **Sharp X68000 / X68030** *(MMU/FPU + JIS font)* | **≤ 10.0 ms** | 14.0 ms | ≥ 8× realtime (≥ 480 FPS) | ≤ 1.2 MiB |
| 13 | **NEC PC-9801 / PC-9821** *(386/PEGC + JIS font)* | **≤ 14.0 ms** | 16.0 ms | ≥ 5× realtime (≥ 300 FPS) | ≤ 1.7 MiB |
| 14 | **Nintendo 64** *(LLE Compute + HLE)* | **≤ 14.0 ms** | 16.0 ms | ≥ 3× realtime (≥ 180 FPS) | ≤ 1.5 MiB |
| 15 | **Sega Dreamcast** *(SH-4 + PVR2 OIT)* | **≤ 14.0 ms** | 16.0 ms | ≥ 3× realtime (≥ 180 FPS) | ≤ 1.8 MiB |
| 16 | **Sega Saturn** *(Dual SH-2 + VDP1/VDP2)* | **≤ 14.0 ms** | 16.0 ms | ≥ 3× realtime (≥ 180 FPS) | ≤ 1.6 MiB |
| 17 | **Neo Geo (AES/MVS)** | **≤ 4.0 ms** | 8.0 ms | ≥ 15× realtime (≥ 900 FPS) | ≤ 500 KiB |
| 17 | **Capcom CPS-1 / CPS-2** | **≤ 4.0 ms** | 8.0 ms | ≥ 15× realtime (≥ 900 FPS) | ≤ 500 KiB |
| 18 | **WonderSwan / Color** | **≤ 2.0 ms** | 5.0 ms | ≥ 25× realtime (≥ 1880 FPS @ 75.5 Hz) | ≤ 350 KiB |
| 18 | **Neo Geo Pocket / Color** | **≤ 3.0 ms** | 6.0 ms | ≥ 20× realtime (≥ 1200 FPS) | ≤ 400 KiB |
| 18 | **Nintendo Virtual Boy** | **≤ 3.0 ms** | 6.0 ms | ≥ 15× realtime (≥ 750 FPS @ 50.3 Hz) | ≤ 400 KiB |
| 19 | **IBM PC / MS-DOS** *(386DX + VBE 2.0 + SB16)* | **≤ 12.0 ms** | 16.0 ms | ≥ 5× realtime (≥ 300 FPS) | ≤ 1.4 MiB |
| 19 | **Fujitsu FM Towns** *(386DX + JIS font)* | **≤ 14.0 ms** | 16.0 ms | ≥ 5× realtime (≥ 300 FPS) | ≤ 1.7 MiB |
| 20 | **Commodore 64** *(VIC-II + SID)* | **≤ 3.0 ms** | 6.0 ms | ≥ 20× realtime (≥ 1200 FPS) | ≤ 400 KiB |
| 20 | **Commodore Amiga (500/1200)** *(OCS/ECS/AGA)* | **≤ 6.0 ms** *(≤ 10.0 ms AGA)* | 10.0 ms *(14.0 ms AGA)* | ≥ 10× realtime (≥ 600 FPS) | ≤ 750 KiB |
| 21 | **ColecoVision** | **≤ 2.0 ms** | 5.0 ms | ≥ 30× realtime (≥ 1800 FPS) | ≤ 300 KiB |
| 21 | **Atari 2600 / 7800** | **≤ 3.0 ms** | 6.0 ms | ≥ 20× realtime (≥ 1200 FPS) | ≤ 350 KiB |
| 21 | **Atari Lynx** | **≤ 3.0 ms** | 6.0 ms | ≥ 20× realtime (≥ 1200 FPS) | ≤ 350 KiB |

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

### D. Hardware 3D Offloading, Compute LLE & Virtual RTTs (NDS / PSP / PS1 / N64 / Dreamcast / Saturn)
- CPU cores emit compact binary `GpuCommandBuffer` batches and deduplicate textures via 64-bit hashes; all rasterization, depth/W-buffering, `1×–4×` upscaling, and shader execution run on the host GPU using dedicated per-system shader pipelines (`SHADER_NDS_3D`, `SHADER_PSP_GU`, `SHADER_PSX_3D`, `SHADER_N64_RDP`, `SHADER_DC_PVR2`, `SHADER_SATURN_VDP1`).
- **WebGPU / WebGL2 Tiering**: NDS, PSP, PS1, and **Sega Saturn (`SHADER_SATURN_VDP1`, quad/distorted-sprite + Gouraud/mesh pipeline)** maintain full WebGPU + WebGL2 parity; N64 runs **WebGPU Compute parallel LLE RDP** alongside HLE (with WebGL2 falling back to HLE), and Dreamcast runs full WebGPU per-pixel OIT (with approximate WebGL2 translucency fallback).
- NDS `DISPCAPCNT`, PSP EDRAM, PS1 VRAM, N64 RDRAM, Dreamcast PVR2 VRAM, and **Saturn VDP1** framebuffers stay GPU-resident as virtual render targets (zero synchronous GPU→CPU stalls).

### E. Two-Stage High-Clock CPU Execution Strategy (`BlockExecutor` + Shared `crates/runtime-jit`)
WASM enforces W^X (no raw native machine-code JIT), so high-clock CPU crates (`cpu-arm`, `cpu-mips-allegrex`, `cpu-x86` [PC-98 / DOS / FM Towns 386DX], `cpu-mips-vr4300i`, `cpu-sh4`, `cpu-sh2` [Saturn Dual SH-2]) isolate execution behind a `BlockExecutor` trait:

1. **Stage 1 — Decoded IR Superblock Interpreter + `wasm32 simd128` (Measured First; CLI Always Stage 1)**:
   - Decodes hot basic blocks once into compact pre-decoded micro-op arrays, eliminates bitfield decoding inside inner loops, fuses idle/halt spin-loops, and accelerates vector/matrix math (PSP VFPU, PS1 GTE, N64 RSP, Dreamcast SH-4 FPU, Saturn SCU DSP / VDP2 compositing) via `simd128`.
   - Native CLI builds always run Stage 1 IR+SIMD (avoiding native-JIT dependency bloat and guaranteeing deterministic cross-platform builds).
2. **Stage 2 — Shared ISA-Agnostic Dynamic WASM-JIT (`crates/runtime-jit`)**:
   - Introduced on demand if Phase 5 PSP Stage 1 profiling exceeds the **14.0 ms** Web Worker budget on target 3D workloads, and then reused uniformly by PC-98 386 (Phase 13), N64 VR4300i (Phase 14), Dreamcast SH-4 (Phase 15), **Sega Saturn Dual SH-2 (Phase 16)**, and **IBM PC/MS-DOS & Fujitsu FM Towns 386DX (Phase 19)**.
   - A pure-Rust ISA-agnostic IR → WASM bytecode emitter compiles hot basic blocks into small dynamic `.wasm` modules instantiated via `WebAssembly.Module` inside the Worker, sharing linear `WebAssembly.Memory` directly — requiring zero changes to HLE, bus, or GPU subsystems.

---

## 3. Build & Profile Flags

- **Single WASM Target**: `RUSTFLAGS="-C target-feature=+simd128"` on `wasm32-unknown-unknown` (`opt-level = 3`, `lto = "fat"`, `codegen-units = 1`, `panic = "abort"`), post-processed with `wasm-opt -O3 --enable-simd --strip-debug`.
- Release `sys-*` crates avoid `core::fmt` formatting bloat inside hot paths to keep instruction caches warm and `.wasm` binaries within budget.
