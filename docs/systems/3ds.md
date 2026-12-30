# System Specification: Nintendo 3DS (Old 3DS & New 3DS) (`crates/systems/sys-3ds`)

- **Target Phase**: Phase 22 (Post-v1 Wave 3 Next-Gen 3D — Strict Dual Exit Gate; Extends `cpu-arm` to ARMv6K ARM11 MPCore + VFPv2, `SHADER_3DS_PICA200`, Clean-Room Horizon OS HLE, & [Local Native Server](../architecture/06-local-native-server.md) First-Class Target)
- **Reserved `SystemId`**: `32` (`"3ds"`)
- **WASM Artifact**: `wasmulator-3ds.wasm` (`wasm32-unknown-unknown + simd128`, gzipped budget **≤ 2.2 MiB**)
- **Frame Budget (Wave 3 Dual Exit Gate)**: **Local Native Server (Strict Gate): ≤ 14.0 ms** (60fps via `crates/core/jit-native` Cranelift + host `wgpu` Metal/Vulkan/DX12 — see [`../architecture/06-local-native-server.md`](../architecture/06-local-native-server.md)); **In-Browser `wasm32`: Best-Effort + Deterministic Boot** (Stage 2 `core/jit-wasm` + WebGPU; Rewind opt-in)
- **Determinism Class**: 3D Dual Determinism (guest CPU/FCRAM/Audio/SaveState/`GpuCommandBuffer` bit-exact across Local Native Server CLI & `wasm32` in deterministic quantum scheduling mode; **Host `wgpu` First-Class** on Local Native Server + **WebGPU Primary / Approximate WebGL2 Fallback** in browser)
- **Native Frame Rate**: `59.8312 Hz` (`~60 Hz` dual-LCD refresh)
- **Display & Stereoscopic 3D**: **Dual Screen** — Display 0 (Top, `400 × 240`, `5:3`, optional stereoscopic 3D modes: **2D / Red-Cyan Anaglyph 3D / Side-by-Side 3D**) and Display 1 (Bottom, `320 × 240`, `4:3`, `touch_capable: true`); **`1×–4×` internal PICA200 3D resolution scaling**; Stacked / Side-by-Side / Hybrid Web layouts
- **BIOS / Firmware / Keys (Strict Zero-Keys Clean-Room Policy)**: **Clean-Room Horizon OS HLE** — accepts strictly **decrypted `.3ds` / `.cci` / `.cxi` / `.3dsx`** media (**zero AES-CTR, `boot9`, or hardware keyslots in Git or BYO!**); optional local BYO shared system fonts/archives only

---

## 1. Extended `crates/chips/cpu-arm` (ARMv6K ARM11 MPCore + VFPv2), Two-Backend JIT & TeakLite II DSP

- **Extended Tier 1 CPU Crate (`crates/chips/cpu-arm`, Phases 4 & 6)**: `#![no_std]`, `#![forbid(unsafe_code)]`, zero `dyn` in hot loops.
  - **Old 3DS & New 3DS Hardware Profiles**:
    - **Old 3DS**: **ARM11 MPCore (ARMv6K) @ `268.11 MHz`** (2-core MPCore, `128 MiB` FCRAM).
    - **New 3DS**: **ARM11 MPCore (ARMv6K) @ `804.33 MHz`** (4-core MPCore, `256 MiB` FCRAM + `2 MiB` L2 cache + extra controls).
  - Full ARMv6K ISA (ARM + Thumb, `LDREX`/`STREX` exclusives, `REV`/`UXT*`/`SXT*`, packed media SIMD `UADD8`/`SADD16`, CP15 MMU & `TPIDRURO` thread-local storage), IEEE-754 **VFPv2** scalar/short-vector FPU (accelerated with `simd128` / host SIMD), and 4 KiB Fastmem page tables + Dirty-Page write-watch bits.
- **2-Backend CPU Execution Behind `BlockExecutor`** (see [`../architecture/06-local-native-server.md`](../architecture/06-local-native-server.md)):
  - **Stage 1**: Decoded IR Superblock interpreter + SIMD (used in deterministic verification and headless CLI suites).
  - **Stage 2 (Local Native Server — Strict 60fps Path)**: Phase 5.5 **`crates/core/jit-native`** powered by **Cranelift** (`Apache-2.0 WITH LLVM-exception`) compiles hot ARM11 + VFPv2 blocks to native ARM64 / x86-64 code to sustain `268–804 MHz` execution within **≤ 14.0 ms**.
  - **Stage 2 (In-Browser `wasm32` — Best-Effort Path)**: Shared ISA-agnostic **`crates/core/jit-wasm`** dynamic WASM-JIT inside the Web Worker.
- **TeakLite II Audio DSP**:
  - **Clean-Room HLE DSP Default**: Implements the 24-voice 3DS `DSP::DSP` audio pipeline (PCM8/PCM16/Nintendo 4-bit GC-ADPCM, biquad/IIR filtering, stereo/surround mixing, auxiliary reverb/delay effects, DSP pipe IPC) cleanly in pure Rust → **16-tap+ SIMD windowed-Sinc 48 kHz DRC resampler**.
  - **Optional Clean-Room LLE DSP Core**: Clean-room TeakLite II DSP interpreter for homebrew/titles executing custom DSP microcode (**zero proprietary DSP firmware committed**).

---

## 2. PICA200 GPU → `SHADER_3DS_PICA200` (`1×–4×`) & Dynamic Shader Transpilation

- **PICA200 Command Processor (`ShaderPipelineId = 7`, `SHADER_3DS_PICA200`)**:
  - Processes DMP PICA200 GPU command lists submitted via `gsp::Gpu` (`GX` commands: `TriggerCmdList`, `RequestDma`, `SetMemoryFill`, `SetDisplayTransfer`, `SetTextureCopy`, `FlushCacheRegions`).
  - **Programmable Vertex & Geometry Shader Microcode Transpiler**: Dynamically translates PICA200 `SHBIN`/`DVLB` shader microcode (floating-point vector ops, flow control, relative addressing, geometry shader primitive emission) into **SPIR-V / WGSL** with a **persistent disk / OPFS pipeline cache** to eliminate runtime compilation stutter.
  - **Fixed-Function Fragment Pipeline**: Full **6-stage TEV (Texture Environment) combiner**, **LUT-based lighting** (up to 8 lights, D0/D1/Fresnel/specular/bump LUTs), **Shadow Maps**, fog, alpha/stencil/depth tests, tiled ETC1/ETC1A4/RGBA/LA/A4/HILO8 texture decoding with 64-bit content hashing, and **`6 MiB` VRAM + FCRAM GPU→GPU Virtual RTT** (plus async 1-frame readback cache for rare CPU surface reads).
- **Host `wgpu` First-Class + Browser WebGPU / WebGL2**:
  - **Local Native Server (`crates/host/renderer-wgpu` + `crates/host/server`)**: Renders natively at **`1×–4×` internal scaling** on host `wgpu` (Metal/Vulkan/DX12), streaming frames to `apps/web` over adaptive Raw/LZ4 (`1×`) or low-latency hardware H.264/AV1 → `WebCodecs` (`2×–4×`).
  - **In-Browser `wasm32`**: Runs `SHADER_3DS_PICA200` on WebGPU (primary) with an approximate WebGL2 fallback, supporting dual-screen output (`400×240` top + `320×240` bottom `display_id = 1`) and optional stereoscopic 3D presentation (**2D / Red-Cyan Anaglyph 3D / Side-by-Side 3D**).

---

## 3. Clean-Room Horizon OS HLE, Strict Zero-Keys Policy & Virtual SDMC

- **Clean-Room Horizon OS HLE (`sys-3ds-hle`)**:
  - Implemented strictly from public ABI/IPC specifications and black-box open homebrew testing: ARM11 kernel (`svc*` threads, priorities, mutexes, semaphores, events, timers, shared memory, IPC sessions) plus core services: **`apt`**, **`gsp`**, **`hid`**, **`fs`**, **`dsp`**, **`cfg`**, **`am`**, **`ndm`**, **`ptm`**, **`y2r`**, and **`soc`** (**clean-room local loopback stub** so network initialization checks proceed cleanly without hanging).
  - Media/audio decoding uses 100% MIT/Apache-2.0 pure-Rust audio decoders and non-blocking host / `WebCodecs` video decoding (with clean skip fallback in headless CLI).
- **Strict Zero-Keys Clean-Room Media Policy**:
  - Supports strictly **decrypted `.3ds` / `.cci` / `.cxi`** (NCCH/NCSD with `NoCrypto`) and open homebrew **`.3dsx`** executables.
  - **Zero AES-CTR keys, `boot9`, or hardware keyslots (neither in Git nor BYO!)**: Encrypted images are detected cleanly and report a neutral informational notice without attempting proprietary decryption.
  - Optional local BYO shared system font / system archive slots (`3ds-shared-font`) override open permissive fallback fonts when mounted.
- **Dual Media Source & Virtual SDMC Persistence** (see [`../architecture/06-local-native-server.md`](../architecture/06-local-native-server.md)):
  - **Local Native Server**: Opens multi-GiB decrypted `.3ds`/`.cci` images with **0-copy `std::fs::File`** I/O (`crates/host/engine`) and persists virtual **SDMC** (`sdmc:/`), SaveData, and ExtData directly to the configured native save directory.
  - **In-Browser `wasm32`**: Streams large images via synchronous `BlockStorage` (`FileReaderSync` 0-copy drop-in or optional OPFS Pin + 64 KiB LRU); virtual SDMC and SaveData/ExtData persist to OPFS (2s debounced flush + `BroadcastChannel` multi-tab lock guard).

---

## 4. Old & New 3DS Inputs, Rewind Policy, Cheats & TUI

- **Inputs (128B `InputFrame` — Full Old 3DS & New 3DS Controls)**:
  - Maps `D-Pad`, `A/B/X/Y`, `L/R`, `Start/Select/Home`, **Circle Pad (`LX/LY`)**, **New 3DS C-Stick (`RX/RY`)**, and **New 3DS `ZL`/`ZR` (`LT/RT`)** directly onto the canonical 128B `InputFrame`!
  - **Bottom Touchscreen (`display_id = 1`, `320 × 240`, `touch_capable: true`)** absolute pointer input + **Microphone** (Web Audio mic + push-to-noise fallback) + responsive neutral MIT SVG virtual touch overlay.
- **Rewind, Movie & Cheats**:
  - Adaptive Dirty-Page XOR+`lz4` Rewind over `128 MiB` (Old 3DS) / `256 MiB` (New 3DS) FCRAM: configurable **256–512 MiB** ring cap on 64-bit Local Native Server; **opt-in** in `wasm32` to protect browser tab memory budgets.
  - `WMOV` v2 movies (full Circle Pad, C-Stick, `ZL`/`ZR`, touch, and mic deltas), zero-overhead Raw RAM & CTRPF/Gateway memory cheats.
- **TUI / `DebugInspector`**: Multi-core ARM11 MPCore/VFPv2 register & disassembly views, Horizon OS HLE thread/IPC/service call inspector, PICA200 shader/TEV/LUT/VRAM stats, dual-screen preview, breakpoints & ARM GDB-stub.

---

## 5. Strict Phase 22 Verification & Dual Exit Criteria (`sys-3ds`)

1. **Tier 1 (CPU / FPU / PICA200 / DSP)**: Extended `cpu-arm` ARMv6K + VFPv2 unit suites 100% pass (bit-identical across Stage 1 IR, Stage 2 `core/jit-wasm`, and Stage 2 Cranelift `core/jit-native`); PICA200 `SHBIN` → SPIR-V/WGSL transpiler, 6-stage TEV, LUT lighting, ETC1 decoder, and HLE DSP unit suites pass.
2. **Tier 2 (Manifest-Fetched Open Test Suites)**: Open `libctru` / 3DS homebrew suites testing ARM11 threading/IPC, `gsp`/PICA200 shaders/TEV/shadow maps, dual-screen touch/`hid` (incl. New 3DS C-Stick & `ZL`/`ZR`), `dsp` audio, `fs`/SDMC, `y2r`, and `soc` loopback pass in CLI CI.
3. **Tier 3 (Dual Determinism & Parity)**: Guest ARM11/FCRAM/audio/SaveState/`GpuCommandBuffer` (`SHADER_3DS_PICA200`) bit-exact across Local Native Server CLI & `wasm32` (in deterministic scheduling mode); host `wgpu` vs browser WebGPU PSNR parity verified at `1×` and `2×/4×`; `wasmulator compare` passes local oracle checks.
4. **Performance (Wave 3 Dual Exit Gate)**:
   - **Local Native Server (Strict Gate)**: **≤ 14.0 ms** (60fps via Cranelift `core/jit-native` + host `wgpu`, instant 0-copy `std::fs::File` boot on multi-GiB decrypted `.3ds`/`.cci`, zero stutter after pipeline cache warm-up).
   - **In-Browser `wasm32` Gate**: Deterministic boot and clean execution without tab OOM, gzipped `wasmulator-3ds.wasm` **≤ 2.2 MiB**, compliance/SBOM green (**zero AES-CTR / `boot9` / keyslots**).
5. **Functional-Category Local QA Checklist** *(local developer verification; zero commercial titles/hashes committed)*:
   - **60fps 3D Action / Platformer on Local Native Server (`1×–4×`)**: Sustained ≤ 14.0 ms frame times exercising PICA200 vertex/geometry shaders, 6-stage TEV combiners, LUT lighting, shadow maps, and Circle Pad controls.
   - **New 3DS High-Clock Profile (`804 MHz`, `256 MiB`, C-Stick + `ZL`/`ZR`)**: Verified New 3DS mode with responsive dual-analog (`LX/LY` + `RX/RY`) and `ZL`/`ZR` trigger bindings on 128B `InputFrame`.
   - **Dual-Screen Touch, Stereoscopic 3D & Virtual SDMC Saves**: Accurate `320×240` bottom touchscreen input (`display_id = 1`), 2D / Anaglyph 3D / Side-by-Side 3D presentation switching, and persistent SaveData/ExtData across restarts.
   - **Dual Execution Parity (Local Native Server + `wasm32` Browser)**: Same decrypted `.3dsx`/`.cci` test workload boots deterministically in pure-WASM browser mode and accelerates seamlessly to 60fps when connected to `wasmulator serve` or `@wasmulator/server`.
