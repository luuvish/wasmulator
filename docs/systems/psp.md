# System Specification: PSP (`crates/systems/sys-psp`)

- **Target Phase**: Phase 5 (Strict Single Phase Gate — High-Clock 3D, Clean-Room HLE OS Kernel, Optical Disc Streaming)
- **WASM Artifact**: `wasmulator-psp.wasm` (`wasm32-unknown-unknown + simd128`)
- **Web Frame Budget**: **≤ 14.0 ms** (hard ceiling 16.0 ms; CLI native ≥ 3× realtime)
- **Determinism Class**: 3D Dual Determinism (guest CPU/RAM/Audio/SaveState/`GpuCommandBuffer` bit-exact across CLI & WASM; 3D rendered pixels verified via PSNR / perceptual tolerance)
- **Native Frame Rate**: `59.94 Hz` (`60000 / 1001`)
- **Display**: Single widescreen display `480 × 272` (`16:9`), official **`1×–4×` internal GU 3D resolution scaling**
- **BIOS / Firmware / Keys**: **Clean-Room HLE OS Kernel (`sce*`)** — **zero proprietary firmware, PRX, fonts, or Kirk AES/ECDSA decryption keys in Git**

---

## 1. Two-Stage CPU Execution Strategy (`crates/chips/cpu-mips-allegrex`)

The PSP Allegrex CPU (MIPS32 R2 subset + Allegrex custom ops + FPU + **128-register VFPU** @ up to 333 MHz) isolates execution behind a `BlockExecutor` trait supporting two planned stages:

1. **Stage 1 — Decoded IR Superblock Interpreter + `wasm32 simd128`**:
   - Pre-decodes MIPS32/FPU/VFPU basic blocks once into compact IR micro-ops (resolving branch delay slots ahead of time).
   - Accelerates VFPU vector/matrix instructions (`vmmul`, `vtfm4`, `vdot`, `vcrs`, etc.) via `core::arch::wasm32` `f32x4` SIMD intrinsics.
   - 4 KiB Fastmem page table over 32/64 MiB Main RAM + 2 MiB EDRAM VRAM + 16 KiB Scratchpad, with Dirty-Page write-watch bits driving both icache invalidation and Rewind XOR deltas.
   - HLE traps for thread-yield / idle / `sceKernelDelayThread` loops.
2. **Stage 2 — Shared ISA-Agnostic Dynamic WASM-JIT (`crates/core/jit-wasm`)**:
   - Engaged when Stage 1 profiling exceeds the **14.0 ms** desktop Web Worker budget on target 3D workloads (and subsequently reused by PC-98 386, N64 VR4300i, and Dreamcast SH-4; native CLI always stays on Stage 1 IR+SIMD).
   - Pure-Rust ISA-agnostic IR → WASM bytecode emitter compiles hot basic blocks into dynamic `.wasm` modules instantiated via `WebAssembly.Module` inside the Worker, sharing linear `WebAssembly.Memory` directly — zero changes to HLE, bus, or GU code.

---

## 2. Clean-Room HLE OS Kernel (`sys-psp-hle`) & Zero Crypto Keys

Implemented strictly from public ABI/NID specifications and black-box homebrew testing:

- **Executable Loader & Zero-Key Compliance**:
  - Supports **unencrypted static ELF, relocatable PRX, `EBOOT.PBP`, and unencrypted/user-decrypted UMD ISO/CSO** images.
  - **Zero proprietary Kirk keys (neither in Git nor BYO)**: encrypted commercial `EBOOT.BIN`/`PRX` images are detected cleanly and report a neutral informational notice without attempting proprietary decryption (requires user pre-decrypted or homebrew images).
- **Core v1 HLE Modules**:
  - **Threading & Sync**: `ThreadManForUser` (preemptive/cooperative threads, priorities, semaphores, event flags, mutexes, lightweight mutexes, alarms, callbacks, delays).
  - **Memory**: `SysMemUserForUser` (user/kernel partitions, heap block allocation).
  - **I/O & Filesystem**: `IoFileMgrForUser`, `sceUmdUser` (`umd0:/`, `disc0:/`, `ms0:/`, `flash0:/` virtual open-font fallback).
  - **Display & Graphics**: `sceDisplay` (VBlank wait, framebuffer flip, 565/5551/4444/8888 formats), `sceGe_user` (display list enqueue/sync/stall, EDRAM address).
  - **Input**: `sceCtrl` (digital buttons + 8-bit analog stick sampling buffer).
  - **Audio**: `sceAudio` (channel reserve/output), `sceSasCore` (32-voice VAG/ADPCM/PCM software synth with ADSR & reverb) → **16-tap+ SIMD windowed-Sinc 48 kHz DRC resampler**.
  - **System, Utility & Fonts**: `sceRtc`, `scePower`, **`sceUtility`** (SaveData, MsgDialog, OSK bridged to clean Vanilla TS Web modals and deterministic CLI auto-confirm scripts), `sceFont` (permissive open-source fallback fonts + optional local BYO fonts).
  - **Local Loopback Network Stub (v1)**: `sceNet*`, `sceWlan*`, and `sceNetAdhoc*` implement clean-room local loopback dummy stubs so titles executing network/ad-hoc initialization checks proceed cleanly without hanging. *(Real networked multiplayer is v2.)*

---

## 3. GU 3D Engine → `SHADER_PSP_GU` (`1×–4×`) & Virtual EDRAM RTT

- Parses GE display lists into deterministic `GpuCommandBuffer` batches targeting dedicated **`SHADER_PSP_GU`** pipelines on WebGPU (primary) and WebGL2 (fallback):
  - Hardware transform & lighting (world/view/proj/8-bone skinning, up to 4 lights, morphing, CPU/compute spline & bezier tessellation).
  - 2D "Through" vertices, sprites, scissor/viewport, depth/alpha/stencil tests, logic ops, color keying, fog, CLUT/palette & swizzled VRAM texture decoding with 64-bit content-hash caching.
  - Official **`1×–4×` internal 3D resolution scaling**.
- **GPU→GPU Virtual EDRAM RTT & Async Readback**:
  - Tracks `FBP`/`ZBP` render targets inside the 2 MiB EDRAM as **virtual GPU textures** at matching scale (zero CPU readback stalls for post-effects and render-to-texture).
  - Rare direct CPU reads from EDRAM framebuffers are served by the shared **async 1-frame-delayed readback cache** (or lightweight fallback) without blocking `run_frame()`.

---

## 4. UMD ISO/CSO Streaming, `ms0:/` OPFS & Async WebCodecs Media

- **UMD Images (`.iso` / `.cso`)**:
  - Accessed via synchronous chunked `BlockStorage`: default **`FileReaderSync`** instant 0-copy drop-in play (or user-pinned OPFS `SyncAccessHandle`) + **64 KiB Rust LRU Cache** + transparent `CsoBlockStorage` zlib decompression.
  - On-demand ISO9660 reader parses `PSP_GAME/PARAM.SFO` and `SYSDIR/BOOT.BIN`/`EBOOT.BIN`.
- **Virtual Memory Stick (`ms0:/`)**:
  - Backed by OPFS directory tree (Web, 2s debounced auto-flush + `BroadcastChannel` multi-tab lock guard) or local sandbox directory (CLI).
- **Async WebCodecs H.264 Prefetch (`sceMpeg`) & MIT/BSD Audio**:
  - **Video (`sceMpeg`)**: Submitted H.264 access units feed a non-blocking Worker **`WebCodecs VideoDecoder` prefetch ring buffer** (1–2 frame lead time); synchronous `run_frame()` consumes ready frames (holding the previous frame on initial latency) and never awaits inside WASM. Headless CLI and browsers without H.264 WebCodecs use a clean silent/skip stub so gameplay proceeds uninterrupted.
  - **Audio (`sceAtrac3plus`, `sceMp3`)**: MIT/BSD-licensed pure-Rust audio decoders only (passing `deny.toml`; zero GPL FFmpeg dependency).

---

## 5. Inputs, Adaptive Rewind, Cheats & TUI

- **Inputs**: `Gamepad` (`D-Pad`, neutral labeled face buttons `N/S/E/W`, `L`, `R`, `Start`, `Select`, `Home`, `Hold`) + 2-axis `Analog` stick (configurable deadzone & circularity clamping) + responsive neutral SVG virtual touch overlay.
- **Adaptive Dirty-Page Rewind (v1)**: 4–10 frame keyframe stride using Allegrex Fastmem Dirty-Page bitset + XOR delta + `lz4` + headless micro-replay within 64 MiB default ring buffer cap.
- **Cheats & Movie (v1)**: Raw RAM & CWCheat memory codes applied once per frame (zero hot-loop cost); full `.wmov` support including analog stick axes.
- **TUI / `DebugInspector`**: Allegrex MIPS32/FPU/VFPU register & disassembly views, HLE thread/module/memory partition inspector, GE display list stats, breakpoints & GDB-stub.

---

## 6. Strict Phase 5 Verification & Exit Criteria

1. **Tier 1 (CPU/VFPU)**: 100% pass on MIPS32, Allegrex extensions, and VFPU unit test suites (bit-identical across Stage 1 IR and Stage 2 WASM-JIT if engaged).
2. **Tier 2 (Manifest-Fetched Open Homebrew & Syscall Suites)**: Open PSP homebrew & `sce*` kernel/GU/audio/loopback-net test suites pass in CLI CI.
3. **Tier 3 (Dual Determinism & Black-Box Oracle)**: `GpuCommandBuffer` + audio + SaveState bit-exact across CLI & WASM; WebGPU vs WebGL2 PSNR parity verified at `1×` and `2×/4×`; `wasmulator compare` passes local oracle checks.
4. **Performance**: 1.5+ GiB UMD ISO/CSO boots instantaneously via `FileReaderSync` without OOM; Web Worker **≤ 14.0 ms** (engaging shared `core/jit-wasm` if required), CLI **≥ 3× realtime**, SaveState ≤ 50 ms, Dirty-Page Rewind + `.wmov` + Cheats + TUI + compliance gates green.
5. **Functional-Category Local QA Checklist** *(local developer verification; zero commercial titles/hashes committed)*:
   - **High-Throughput 3D GU Action/Racing**: Sustained 60fps within ≤ 14.0 ms at `1×` and `2×/4×` with bone skinning, lighting, and analog stick input.
   - **EDRAM Render-to-Texture & Post-Processing**: Virtual RTT `FBP`/`ZBP` chaining without synchronous readback stalls across WebGPU and WebGL2.
   - **Large UMD ISO/CSO Streaming & `ms0:/` SaveData**: Instant 0-copy `FileReaderSync` startup, `sceUtility` SaveData modal persistence to OPFS, and multi-tab lock handling.
   - **Multi-Thread HLE + Audio/Video**: `ThreadMan` scheduling, `sceSas` / pure-Rust MIT/Apache-2.0 audio decoding, and non-blocking `WebCodecs` H.264 / fallback progression.
6. **Platform Milestone**: Passing Phase 5 opens **per-system independent `WMLT` v1.0 SaveState schema freezing**.
