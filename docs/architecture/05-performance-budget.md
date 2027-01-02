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

### Post-v1 Wave 1 & Wave 2 Budgets (Phase 6 – Phase 21; Phases 6–19 [Wave 1 11/11 + Wave 2 10/15] Implemented, Phases 20–21 [Wave 2 Remaining] Planned)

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
| 16 | **Sega 32X** *(`sys-32x`, Dual SH-2 + MD core)* | **≤ 6.0 ms** | 10.0 ms | ≥ 10× realtime (≥ 600 FPS) | ≤ 600 KiB |
| 17 | **Neo Geo (AES/MVS)** | **≤ 4.0 ms** | 8.0 ms | ≥ 15× realtime (≥ 900 FPS) | ≤ 500 KiB |
| 17 | **Capcom CPS-1 / CPS-2** | **≤ 4.0 ms** | 8.0 ms | ≥ 15× realtime (≥ 900 FPS) | ≤ 500 KiB |
| 18 | **WonderSwan / Color** | **≤ 2.0 ms** | 5.0 ms | ≥ 25× realtime (≥ 1880 FPS @ 75.5 Hz) | ≤ 350 KiB |
| 18 | **Neo Geo Pocket / Color** | **≤ 3.0 ms** | 6.0 ms | ≥ 20× realtime (≥ 1200 FPS) | ≤ 400 KiB |
| 18 | **Nintendo Virtual Boy** | **≤ 3.0 ms** | 6.0 ms | ≥ 15× realtime (≥ 750 FPS @ 50.3 Hz) | ≤ 400 KiB |
| 19 | **IBM PC / MS-DOS** *(386DX + VBE 2.0 + SB16)* | **≤ 12.0 ms** | 16.0 ms | ≥ 5× realtime (≥ 300 FPS) | ≤ 1.4 MiB |
| 19 | **Fujitsu FM Towns** *(386DX + JIS font)* | **≤ 14.0 ms** | 16.0 ms | ≥ 5× realtime (≥ 300 FPS) | ≤ 1.7 MiB |
| 19 | **Sega Mega-CD / Sega CD** *(`sys-mcd`, Dual 68k + RF5C68 + CD-ROM)* | **≤ 6.0 ms** | 10.0 ms | ≥ 10× realtime (≥ 600 FPS) | ≤ 650 KiB |
| 20 | **Commodore 64** *(VIC-II + SID)* | **≤ 3.0 ms** | 6.0 ms | ≥ 20× realtime (≥ 1200 FPS) | ≤ 400 KiB |
| 20 | **Commodore Amiga (500/1200)** *(OCS/ECS/AGA)* | **≤ 6.0 ms** *(≤ 10.0 ms AGA)* | 10.0 ms *(14.0 ms AGA)* | ≥ 10× realtime (≥ 600 FPS) | ≤ 750 KiB |
| 21 | **ColecoVision** | **≤ 2.0 ms** | 5.0 ms | ≥ 30× realtime (≥ 1800 FPS) | ≤ 300 KiB |
| 21 | **Atari 2600 / 7800** | **≤ 3.0 ms** | 6.0 ms | ≥ 20× realtime (≥ 1200 FPS) | ≤ 350 KiB |
| 21 | **Atari Lynx** | **≤ 3.0 ms** | 6.0 ms | ≥ 20× realtime (≥ 1200 FPS) | ≤ 350 KiB |

### Wave 3 Next-Gen 3D Dual Exit Gate Budgets (Phase 22 – Phase 25)

All 4 Wave 3 systems compile for **both** 64-bit native execution (Local Native Server + Cranelift `crates/core/jit-native` + standalone host `wgpu` `crates/host/renderer-wgpu`; see [`06-local-native-server.md`](06-local-native-server.md)) and `wasm32 + simd128`. Under the **Dual Exit Gate**, strict 60fps real-time budgets are enforced on the **64-bit Local Native Server (`≤ 14.0 ms`)**, while in-browser `wasm32` targets **best-effort performance + deterministic boot & core verification**:

| Phase | System | Local Native Server Budget (Strict 60fps Gate) | Native Server Hard Ceiling | `wasm32` Browser Policy | Max Gzipped `.wasm` Budget |
| :---: | --- | ---: | ---: | --- | ---: |
| 22 | **Nintendo 3DS** *(Old + New 3DS, `sys-3ds`, `SHADER_3DS_PICA200`)* | **≤ 14.0 ms** *(60fps)* | 16.0 ms | Best-effort + deterministic boot (Rewind opt-in) | ≤ 2.2 MiB |
| 23 | **Nintendo GameCube** *(Standalone, `sys-gc`, `SHADER_GC_GX`)* | **≤ 14.0 ms** *(60fps)* | 16.0 ms | Best-effort + deterministic boot (Rewind opt-in) | ≤ 2.0 MiB |
| 24 | **PlayStation 2** *(`sys-ps2`, `SHADER_PS2_GS`)* | **≤ 14.0 ms** *(60fps)* | 16.0 ms | Best-effort + deterministic boot (Rewind opt-in) | ≤ 2.4 MiB |
| 25 | **PlayStation Vita** *(`sys-vita`, `SHADER_VITA_GXM`)* | **≤ 14.0 ms** *(60fps)* | 16.0 ms | Best-effort + deterministic boot (**Rewind default Off** to prevent tab OOM) | ≤ 2.6 MiB |

### Subsystem Overhead Budgets
- **16-Tap+ Windowed-Sinc SIMD DRC Audio Resampler**: **< 0.05 ms/frame** (4-wide `f32x4` SIMD dot product over ~800 stereo frames/frame = ~3,200 SIMD ops/frame).
- **Rewind Snapshot (Dirty-Page XOR + `lz4`)**: **< 0.15 ms/frame** on 8/16-bit (1-frame stride); **< 0.8 ms/keyframe** amortized (`< 0.15 ms/frame` average) on NDS/PSP (4–10 frame stride over Dirty-Page bitset only); configurable **256–512 MiB** ring cap on 64-bit Local Native Server (`crates/host/engine`) for Wave 3 (default Off in `wasm32` for high-RAM targets like PS Vita).
- **Local Native Server Loopback Video Transport (Implemented — Phase 5.5)**: **< 0.5 ms/frame** for `1×` / `≤ 640×480` Lossless Raw / LZ4 dirty-tile frames (verified ~0.17 ms avg at 640×480 on Apple M4 / Metal, well under the `< 0.5 ms` budget); zero-B-frame hardware H.264/AV1 → browser `WebCodecs` for `2×–4×` / HD frames.
- **SaveState (`WMLT` + `lz4`)**: **≤ 50 ms** on 32–64 MiB PSP states, **≤ 2 ms** on 8/16-bit states.
- **Universal Cheat Engine**: **0.00 ms** in CPU/bus hot loops (RAM cheats run once per frame; ROM compare-and-replace cheats use Copy-on-Write patched Fastmem pages).

### CI Benchmark Regression Gate
- Every PR touching `crates/core/*`, `crates/chips/*`, `crates/systems/*`, or `crates/host/*` runs `wasmulator bench` on canonical open-source workloads.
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
- 2D PPUs/VDPs (NES, MSX TMS9918A/V9938/V9958, SNES Modes 0–7, NDS 2D, and Post-v1 2D engines) render whole scanlines with tile/palette dirty caching and mid-scanline catch-up sync only on register mutations.
- Single release target **`wasm32-unknown-unknown + simd128`** allows unconditional use of `core::arch::wasm32` SIMD for 16-tap+ Sinc audio resampling, pixel blending/YJK-to-RGBA conversion, MSX FM/OPL4 mixing, and PSP VFPU 4×4 matrix math.

### D. Hardware 3D Offloading, Compute LLE, Virtual RTTs & Unified Host `wgpu`
- CPU cores emit compact binary `GpuCommandBuffer` batches and deduplicate textures via 64-bit hashes; all rasterization, depth/W-buffering, `1×–4×` upscaling, and shader execution run on the host GPU using dedicated per-system shader pipelines (`SHADER_NDS_3D`, `SHADER_PSP_GU`, `SHADER_PSX_3D`, `SHADER_N64_RDP`, `SHADER_DC_PVR2`, `SHADER_SATURN_VDP1`, plus Wave 3 `SHADER_3DS_PICA200`, `SHADER_GC_GX`, `SHADER_PS2_GS`, `SHADER_VITA_GXM`).
- **WebGPU / WebGL2 / Host `wgpu` Tiering**:
  - **NDS, PSP, PS1, and Sega Saturn (`SHADER_SATURN_VDP1`)**: Full WebGPU + WebGL2 parity in the browser.
  - **N64 & Dreamcast**: WebGPU first-class (N64 Compute parallel LLE RDP + HLE; Dreamcast per-pixel OIT) with approximate WebGL2 fallback.
  - **Wave 3 (3DS, GameCube, PS2, PS Vita) & Local Server Mode**: On the Local Native Server (`crates/host/renderer-wgpu` + `crates/host/server`), **all systems** render via standalone unified **host `wgpu`** (Metal / Vulkan / DX12), unlocking compute shaders, framebuffer feedback, dual-source blending, and persistent shader pipeline caches required for PS2 GS & PS Vita GXM while maintaining best-effort browser WebGPU execution.
- NDS `DISPCAPCNT`, PSP EDRAM, PS1 VRAM, N64 RDRAM, Dreamcast PVR2 VRAM, Saturn VDP1, GameCube EFB/XFB, PS2 GS eDRAM, and 3DS/Vita framebuffers stay GPU-resident as virtual render targets (zero synchronous GPU→CPU stalls).

### E. Two-Stage / 2-Backend High-Clock CPU Execution Strategy (`BlockExecutor`)
High-clock CPU crates — `cpu-arm` (v4T/v5TE/v6K 3DS ARM11/v7-A Vita Cortex-A9), `cpu-mips-allegrex` (PSP), `cpu-x86` (PC-98 / DOS / FM Towns 386DX), `cpu-mips-vr4300i` (N64), `cpu-sh4` (Dreamcast), `cpu-sh2` (Saturn & 32X Dual SH-2), **`cpu-ppc`** (GameCube PowerPC 750CXe Gekko + Paired Singles), and **`cpu-mips-ee`** (PS2 MIPS64 R5900 + MMI + VU0/VU1) — isolate execution behind a single **`BlockExecutor`** trait that lowers guest instructions into a shared ISA-agnostic IR consumed by **two Stage 2 JIT backends**:

1. **Stage 1 — Shared Decoded IR Superblock Interpreter + SIMD (Measured First; CLI Verification Default)**:
   - Decodes hot basic blocks once into compact pre-decoded micro-op arrays, eliminates bitfield decoding inside inner loops, fuses idle/halt spin-loops, and accelerates vector/matrix math (PSP VFPU, PS1 GTE, N64 RSP, Dreamcast SH-4 FPU, Saturn SCU DSP, GameCube Paired Singles, PS2 MMI/VU, Vita NEON) via `simd128` / host SIMD.
   - Headless CLI verification and oracle comparisons (`wasmulator test-suite`, `compare`) can always run Stage 1 deterministically as a reference baseline.
2. **Web Stage 2 — Dynamic WASM-JIT (`crates/core/jit-wasm`, Implemented — Phases 5, 13, 14, 15, 16 & 19)**:
   - Browser WebAssembly enforces W^X (no raw native machine-code emission). Implemented in `crates/core/jit-wasm` (`wasmulator-jit-wasm`, used by Phase 5 PSP Allegrex, Phase 13 PC-98 386DX, Phase 14 N64 VR4300i, Phase 15 Dreamcast SH-4, Phase 16 Saturn & 32X Dual SH-2, and Phase 19 IBM PC/MS-DOS & FM Towns 386DX, and reused by best-effort `wasm32` Wave 3 execution [Phases 22–25]).
   - Pure-Rust ISA-agnostic IR → WASM bytecode emitter compiling hot basic blocks into small dynamic `.wasm` modules instantiated via `WebAssembly.Module` inside the Worker, sharing linear `WebAssembly.Memory` directly with zero changes to HLE, bus, or GPU subsystems.
3. **Native Server Stage 2 — Cranelift Native JIT (`crates/core/jit-native`, Implemented — Phases 5.5, 14, 15, 16 & 19)**:
   - Powered by **Cranelift `0.138`** (pure-Rust, **`Apache-2.0 WITH LLVM-exception`**, allowlisted in `deny.toml`, zero C++/LLVM dependency), targeting **`aarch64` (ARM64)** and **`x86_64`** natively inside the Local Native Server (`wasmulator serve` and `@wasmulator/server`; see [`06-local-native-server.md`](06-local-native-server.md)) and opt-in native CLI execution (`crates/host/engine`).
   - Consumes the **exact same `BlockExecutor` IR** as `crates/core/jit-wasm` — lowering all **77 shared IR ops** to native ARM64/x86-64 machine code with **100% bit-exact Stage 1 parity** wired live into **PSP Allegrex (`cpu-mips-allegrex` / `sys-psp`, `11.8×`–`15.8×` verified speedup)**, **N64 VR4300i (`cpu-mips-vr4300i` / `sys-n64`)**, **Dreamcast SH-4 (`cpu-sh4` / `sys-dc`)**, **Saturn & 32X Dual SH-2 (`cpu-sh2` / `sys-saturn` & `sys-32x`)**, and **IBM PC/MS-DOS & FM Towns 386DX (`cpu-x86` / `sys-dos` & `sys-fmtowns`)** — delivering near-native throughput with zero guest-core duplication for Wave 1/2 high-clock targets and guaranteeing the strict **`≤ 14.0 ms` (60fps)** Wave 3 Next-Gen 3D budget across 3DS, GameCube, PS2, and PS Vita.

---

## 3. Build & Profile Flags

- **Single WASM Target**: `RUSTFLAGS="-C target-feature=+simd128"` on `wasm32-unknown-unknown` (`opt-level = 3`, `lto = "fat"`, `codegen-units = 1`, `panic = "abort"`), post-processed with `wasm-opt -O3 --enable-simd --strip-debug`.
- Release `sys-*` crates avoid `core::fmt` formatting bloat inside hot paths to keep instruction caches warm and `.wasm` binaries within budget.
