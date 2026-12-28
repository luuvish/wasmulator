# System Specification: PSP (`crates/systems/sys-psp`)

- **Target Phase**: Phase 5 (High-Clock 3D, Clean-Room HLE OS Kernel, Optical Disc Streaming)
- **WASM Artifact**: `wasmulator-psp.wasm`
- **Web Frame Budget**: **≤ 14.0 ms** (hard ceiling 16.0 ms; CLI native ≥ 3× realtime)
- **Native Frame Rate**: `59.94 Hz` (`60000 / 1001`)
- **Display**: Single widescreen display, `480 × 272`, aspect `16:9` (with optional 1× / 2× / 3× GPU 3D internal resolution scaling)
- **BIOS / Firmware**: **Clean-Room HLE OS Kernel (`sce*`)** — zero proprietary firmware/PRX files required

---

## 1. Two-Stage CPU Execution Strategy (`crates/chips/cpu-mips-allegrex`)

The PSP main CPU (**Allegrex**: MIPS32 R2 subset + Allegrex custom instructions + FPU + **128-register VFPU vector processor** @ up to 333 MHz) is the single largest performance challenge in WebAssembly. `cpu-mips-allegrex` therefore isolates execution behind a `BlockExecutor` trait supporting two planned stages:

1. **Stage 1 — Decoded IR Superblock Interpreter + WASM SIMD (`simd128`)**:
   - Decodes MIPS32/FPU/VFPU basic blocks once into compact pre-decoded IR ops (resolving branch delay slots and register indices ahead of time).
   - Accelerates VFPU vector/matrix operations (`vmmul`, `vtfm4`, `vdot`, `vcrs`, etc.) using `core::arch::wasm32` 128-bit SIMD lanes.
   - Fastmem 4 KiB page table over 32 MiB (or 64 MiB) Main RAM + 2 MiB VRAM + 16 KiB Scratchpad; invalidates decoded blocks on `sceKernelIcacheInvalidate*` or code-page writes.
   - HLE traps for standard tight hot loops (e.g., idle threads, `sceKernelDelayThread`, DMA memory clears).
2. **Stage 2 — Dynamic WASM-JIT (Performance Escalation Backend)**:
   - Engaged when Stage 1 profiling exceeds the **14.0 ms** Web Worker frame budget on target 3D workloads.
   - Pure-Rust WASM bytecode emitter compiles hot MIPS basic blocks (identified by execution counters) into small dynamic `.wasm` modules instantiated via `WebAssembly.Module` inside the Worker, sharing the emulator's linear `WebAssembly.Memory` directly.
   - Requires zero changes to HLE kernel, memory map, or GU renderer thanks to the `BlockExecutor` abstraction.

---

## 2. Clean-Room HLE OS Kernel (`sys-psp-hle`)

Unlike 8/16-bit consoles, PSP software interacts with hardware almost exclusively through documented OS system calls identified by 32-bit NIDs. `sys-psp-hle` implements a clean-room HLE kernel strictly from public ABI/behavioral specifications and homebrew test validation:

- **Executable Loader**: Static ELF, relocatable PRX (unencrypted homebrew / decrypted user images), and `EBOOT.PBP` container parser; NID syscall import resolver.
- **Core HLE Modules (v1 Priority)**:
  - **Threading & Sync**: `ThreadManForUser` (cooperative/preemptive threads, priorities, semaphores, event flags, mutexes, lightweight mutexes, alarms, callbacks, delays).
  - **Memory**: `SysMemUserForUser` (user/kernel memory partitions, block allocation).
  - **I/O & Filesystem**: `IoFileMgrForUser`, `sceUmdUser` (async/sync file ops across `umd0:/`, `disc0:/`, `ms0:/`, `flash0:/` virtual font fallback).
  - **Display & Graphics**: `sceDisplay` (VBlank wait, framebuffer flip, pixel formats 565/5551/4444/8888), `sceGe_user` (display list enqueue/sync/stall, EDRAM address).
  - **Input**: `sceCtrl` (digital buttons + 8-bit analog stick sampling buffer).
  - **Audio**: `sceAudio` (channel reserve/output blocking), `sceSasCore` (32-voice VAG/PCM software synthesizer with ADSR & reverb).
  - **System & Utility**: `sceRtc`, `scePower`, `sceUtility` (clean-room headless/minimal Web UI dialogs for SaveData load/save and message prompts), `sceFont` (backed by permissive open-source fallback fonts, or optional user BYO fonts).

---

## 3. GU 3D Graphics Engine → WebGPU / WebGL2

- Parses PSP GE display lists (`sceGeListEnQueue`) into batched commands on the shared **`GpuCommandBuffer`**:
  - Hardware transform & lighting (world/view/proj/bone-skinning matrices, up to 4 lights, morphing, bezier/spline patches tessellated on CPU or compute).
  - 2D "Through" mode vertices, sprites, scissor/viewport, depth/alpha/stencil tests, logic ops, color keying, fog, CLUT/palette & swizzled VRAM texture decoding with 64-bit hash texture caching.
  - Render-to-texture / framebuffer effects (`FBP`/`ZBP` tracking in 2 MiB EDRAM) mapped cleanly onto WebGPU/WebGL2 render targets.

---

## 4. Large Media, Virtual Memory Stick & Media Codecs

- **UMD Images (`.iso` / `.cso`)**:
  - Accessed strictly via synchronous chunked `BlockStorage` (`FileReaderSync` instant drop-in or OPFS `SyncAccessHandle` + 64 KiB Rust LRU cache; `CsoBlockStorage` transparent zlib decompression).
  - ISO9660 reader parses `PSP_GAME/PARAM.SFO` and `SYSDIR/BOOT.BIN`/`EBOOT.BIN` on demand with minimal RAM footprint.
- **Virtual Memory Stick (`ms0:/`)**:
  - Persisted in a dedicated OPFS directory tree (Web) or local sandbox directory (CLI), supporting save data (`ms0:/PSP/SAVEDATA/...`) and homebrew apps.
- **Audio / Video Decoding (`sceMpeg`, `sceAtrac3plus`, `sceMp3`)**:
  - **H.264 / AVC Video (`sceMpeg`)**: Offloaded to the browser's **WebCodecs (`VideoDecoder`)** API when available (zero GPL FFmpeg dependency!), with graceful silent/skip fallback in headless CLI.
  - **Audio Streams**: Pure-Rust MIT/BSD-licensed decoders (and clean-room VAG/ADPCM in `sceSasCore`), strictly passing `deny.toml` license enforcement.

---

## 5. Input Descriptors

- `Gamepad` (`D-Pad`, neutral labeled face buttons `N/S/E/W` mapped to PSP top/bottom/left/right face buttons, `L`, `R`, `Start`, `Select`, `Home`, `Hold`) + 1× 2-axis `Analog` stick (with configurable deadzone & circularity clamping).

---

## 6. Verification & Exit Criteria

1. **Tier 1 (CPU/VFPU)**: Clean-room MIPS32, Allegrex extensions, and VFPU vector/matrix unit test suites pass 100% (identical results on Stage 1 IR interpreter and Stage 2 WASM-JIT if enabled).
2. **Tier 2 (Open Homebrew & Syscall Suites)**: Open-source PSP homebrew and `sce*` kernel/GU/audio test suites pass in headless CLI CI.
3. **Tier 3 (Black-Box Oracle)**: `wasmulator compare` frame (PSNR/visual diff) and audio checks pass against external reference outputs on local test workloads; WebGPU and WebGL2 parity confirmed.
4. **Performance**: UMD ISO/CSO boots cleanly via chunked streaming without tab OOM; Web Worker frame time **≤ 14.0 ms** on target 3D workloads.
