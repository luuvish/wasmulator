# System Specification: Nintendo GameCube (`crates/systems/sys-gc`)

- **Target Phase**: Phase 23 (Post-v1 Wave 3 Next-Gen 3D — Strict Dual Exit Gate; **Standalone GameCube** — Nintendo Wii Explicitly Out of Scope; New Tier 1 `crates/chips/cpu-ppc`, Flipper `SHADER_GC_GX`, & [Local Native Server](../architecture/06-local-native-server.md) First-Class Target)
- **Reserved `SystemId`**: `33` (`"gc"`)
- **WASM Artifact**: `wasmulator-gc.wasm` (`wasm32-unknown-unknown + simd128`, gzipped budget **≤ 2.0 MiB**)
- **Frame Budget (Wave 3 Dual Exit Gate)**: **Local Native Server (Strict Gate): ≤ 14.0 ms** (60fps via `crates/core/jit-native` Cranelift + host `wgpu` Metal/Vulkan/DX12 — see [`../architecture/06-local-native-server.md`](../architecture/06-local-native-server.md)); **In-Browser `wasm32`: Best-Effort + Deterministic Boot** (Stage 2 `core/jit-wasm` + WebGPU; Rewind opt-in)
- **Determinism Class**: 3D Dual Determinism (guest CPU/MEM1/ARAM/Audio/SaveState/`GpuCommandBuffer` bit-exact across Local Native Server CLI & `wasm32`; **Host `wgpu` First-Class** on Local Native Server + **WebGPU Primary / Approximate WebGL2 Fallback** in browser)
- **Native Frame Rate**: NTSC `59.94 Hz` (480p progressive / 480i interlaced) / PAL `50.00 Hz` / `60.00 Hz` PAL60
- **Display & Calibration**: `640 × 480` progressive (`480p`) or interlaced (`480i`, Bob/Weave deinterlacing), `4:3` DAR (optional 16:9 anamorphic toggle), **`1×–4×` internal Flipper GX 3D resolution scaling**
- **BIOS / Firmware**: **Clean-Room HLE IPL Default** + optional local **BYO GameCube IPL (`gc-ipl`, 2 MiB)** (**zero proprietary IPL bytes or keys in Git**)

---

## 1. New Tier 1 PowerPC CPU (`crates/chips/cpu-ppc`), Two-Backend JIT & Flipper SoC

> **Scope Boundary**: Phase 23 implements **Nintendo GameCube standalone**. Nintendo Wii (Broadway/Hollywood/IOS/MotionPlus) is explicitly **out of scope** (see [`../PLAN.md`](../PLAN.md)).

- **New Tier 1 CPU Crate (`crates/chips/cpu-ppc`)**: `#![no_std]`, `#![forbid(unsafe_code)]`, zero `dyn` in hot loops.
  - **IBM PowerPC 750CXe "Gekko" @ `486.0 MHz`**: Complete big-endian 32-bit PowerPC ISA, **Gekko Paired Singles SIMD FPU** (`ps_add`, `ps_madd`, `ps_merge*`, quantized `psq_l`/`psq_st` with `GQR0`–`GQR7` scale & format conversion — accelerated via `wasm32 simd128` and host SIMD), 8× IBAT/DBAT + page-table **MMU** integrated with 4 KiB Fastmem + Dirty-Page write-watch bits, **Locked L1 Data Cache** (`16 KiB` scratchpad mode), **Write-Gather Pipe** (`WGP` burst writes to GP FIFO), `32 KiB` I-cache / `32 KiB` D-cache coherency, and `40.5 MHz` TimeBase / Decrementer timers.
- **2-Backend CPU Execution Behind `BlockExecutor`** (see [`../architecture/06-local-native-server.md`](../architecture/06-local-native-server.md)):
  - **Stage 1**: Decoded IR Superblock interpreter + SIMD (deterministic verification & headless CLI suites).
  - **Stage 2 (Local Native Server — Strict 60fps Path)**: Phase 5.5 **`crates/core/jit-native`** powered by **Cranelift** (`Apache-2.0 WITH LLVM-exception`) compiles hot Gekko + Paired Singles blocks into native ARM64 / x86-64 code to sustain `486 MHz` execution within **≤ 14.0 ms**.
  - **Stage 2 (In-Browser `wasm32` — Best-Effort Path)**: Shared ISA-agnostic **`crates/core/jit-wasm`** dynamic WASM-JIT inside the Web Worker.
- **Flipper Memory & Bus Interfaces**: `24 MiB` Main RAM (`MEM1`), `16 MiB` Auxiliary RAM (`ARAM`), Processor Interface (`PI`), Memory Interface (`MI`), External Interface (`EXI`: Memory Cards, RTC/SRAM, IPL), Serial Interface (`SI`: 4P Joybus), and DVD Interface (`DI`).

---

## 2. Flipper GX GPU → `SHADER_GC_GX` (`1×–4×`) & Virtual EFB/XFB RTT

- **Flipper GX Command Processor (`ShaderPipelineId = 8`, `SHADER_GC_GX`)**:
  - Decodes Write-Gather Pipe / DMA `GP FIFO` command streams (`CP` vertex loader, `XF` transform & lighting up to 8 hardware lights + 10 texgen matrices + dual-texcoord normalization, `BP` blitting processor state).
  - **16-Stage TEV (Texture Environment) Combiner**: Compiles specialized SPIR-V / WGSL pipelines on demand (backed by a persistent disk / OPFS pipeline cache + optional uber-shader fallback to prevent first-frame hitching) supporting all 16 TEV stages, indirect texture bumping (`INDTEX`), **Z-Textures** (`Z_ADD`/`Z_REPLACE`), dual-source alpha blending, alpha compare, fog, and **Hardware Bounding Box** queries.
  - **EFB / XFB Virtual RTT & Async Readback**: Tracks `2 MiB` Embedded Framebuffer (`EFB` color/depth) and `EFB → Texture` / `EFB → XFB` transfers as GPU-resident virtual textures at matching **`1×–4×` internal resolution scaling**, serving rare CPU `EFB Peek` reads via an async 1-frame-delayed readback cache without stalling `run_frame()`.
- **Host `wgpu` First-Class + Browser WebGPU / WebGL2**:
  - **Local Native Server (`crates/host/renderer-wgpu` + `crates/host/server`)**: Renders natively on host `wgpu` (Metal/Vulkan/DX12, unlocking dual-source blending, precise Z-texture math, and Bounding Box storage buffers) with adaptive Raw/LZ4 (`1×`) or low-latency hardware H.264/AV1 → `WebCodecs` (`2×–4×`) frame transport.
  - **In-Browser `wasm32`**: Runs `SHADER_GC_GX` on WebGPU (primary) with an approximate WebGL2 fallback.

---

## 3. GameCube DSP Audio, Disc Streaming, Memory Cards & Clean-Room IPL

- **GameCube DSP (`81 MHz` 16-Bit DSP + `16 MiB` ARAM)**:
  - **Clean-Room HLE DSP Default**: Clean-room HLE handlers for the standard **AX** (64-voice PCM / Nintendo 4-bit GC-ADPCM + reverb/chorus/aux effects), **Zelda** (JAudio), and **Card** audio/utility microcodes streaming directly from `16 MiB` ARAM → **16-tap+ SIMD windowed-Sinc 48 kHz DRC resampler**.
  - **Optional Clean-Room LLE DSP Core**: Clean-room 16-bit DSP interpreter supporting custom audio microcodes (zero proprietary DSP ROM bytes committed in Git).
- **Disc Media Streaming & Dual Media Source** (see [`../architecture/06-local-native-server.md`](../architecture/06-local-native-server.md)):
  - Streams **`.iso`**, **`.gcm`**, **`.rvz`** (100% MIT/Apache-2.0 pure-Rust compressed chunk decoding), **`.ciso`**, and standalone homebrew **`.dol`** executables, supporting multi-disc hot-swap (`mount_media`) and DTK streaming ADPCM audio.
  - **Local Native Server**: **0-copy `std::fs::File`** I/O (`crates/host/engine`) provides instant seek on 1.46 GiB discs and direct native Memory Card persistence.
  - **In-Browser `wasm32`**: Synchronous `BlockStorage` (`FileReaderSync` 0-copy drop-in or optional OPFS Pin + 64 KiB Rust LRU Cache).
- **Dual Memory Cards & Clean-Room HLE IPL**:
  - Two virtual EXI Memory Card slots (`Slot A`, `Slot B`) supporting both raw **`.raw`** images (`59`–`2043` blocks) and transparent **GCI folder** persistence in OPFS (Web, 2s debounced flush + `BroadcastChannel` multi-tab lock guard) or native save directory (Local Native Server / CLI).
  - **Clean-Room HLE IPL Default**: Loads `Apploader`/`boot.dol` cleanly, populates `MEM1` OS low-memory globals and neutral RTC/SRAM settings, and supplies permissive open fallback IPL fonts. Optional local **BYO GameCube IPL (`gc-ipl`)** seamlessly overrides HLE when mounted.

---

## 4. 4P GameCube Controllers, Rewind Policy, Cheats & TUI

- **Inputs (128B `InputFrame` — Full 4P Native + Dual Analog + Analog Triggers + Rumble)**:
  - Up to **4 local GameCube Controllers** over Joybus (`SI`): `D-Pad`, `A/B/X/Y`, `Z`, `Start`, **Main Stick (`LX/LY`, octagonal-gate calibration)**, **C-Stick (`RX/RY`)**, **Analog `L` & `R` Triggers (`LT/RT` + full-press digital click thresholds)**, and **4P Rumble** haptic feedback via `FrameStats` → Web Gamepad `vibrationActuator`, plus responsive neutral MIT SVG virtual touch overlay.
- **Rewind, Movie & Cheats**:
  - Adaptive Dirty-Page XOR+`lz4` Rewind (stride 6–10 over `24 MiB` MEM1 + `16 MiB` ARAM; configurable **256–512 MiB** cap on 64-bit Local Native Server; **opt-in** with 64 MiB cap in `wasm32`), `WMOV` v2 movies (full 4P dual-analog + analog L/R triggers), zero-overhead Raw RAM & Action Replay / Gecko cheats.
- **TUI / `DebugInspector`**: PowerPC Gekko GPR/FPR/Paired-Singles/BAT/TLB register & disassembly views, GX GP-FIFO/XF/BP/16-stage TEV & EFB/XFB inspector, DSP/ARAM/AX voice monitor, DI/EXI telemetry, breakpoints & PowerPC GDB-stub.

---

## 5. Strict Phase 23 Verification & Dual Exit Criteria (`sys-gc`)

1. **Tier 1 (CPU / Paired Singles / GX / DSP)**: New Tier 1 **`crates/chips/cpu-ppc`** PowerPC 750CXe ISA, Paired Singles SIMD, `GQR` quantized load/store, BAT/MMU, locked L1 cache, and Write-Gather Pipe unit suites 100% pass (bit-identical across Stage 1 IR, Stage 2 `core/jit-wasm`, and Stage 2 Cranelift `core/jit-native`); GX TEV, `.rvz`/`.iso` streaming, and HLE DSP/ADPCM unit suites pass.
2. **Tier 2 (Manifest-Fetched Open Test Suites)**: Open `libogc` / GameCube homebrew suites verifying Gekko CPU/Paired Singles, GX 16-stage TEV, Z-textures, EFB/XFB Virtual RTT, Bounding Box, HLE DSP/ARAM, EXI Memory Cards, 4P Joybus controllers, and HLE IPL pass in CLI CI.
3. **Tier 3 (Dual Determinism & Parity)**: Guest MEM1/ARAM/audio/SaveState/`GpuCommandBuffer` (`SHADER_GC_GX`) bit-exact across Local Native Server CLI & `wasm32`; host `wgpu` vs browser WebGPU PSNR parity verified at `1×` and `2×/4×`; `wasmulator compare` passes local oracle checks.
4. **Performance (Wave 3 Dual Exit Gate)**:
   - **Local Native Server (Strict Gate)**: **≤ 14.0 ms** (60fps via Cranelift `core/jit-native` + host `wgpu`, instant 0-copy `std::fs::File` boot on 1.46 GiB `.iso`/`.rvz`).
   - **In-Browser `wasm32` Gate**: Deterministic boot and clean execution without tab OOM, gzipped `wasmulator-gc.wasm` **≤ 2.0 MiB**, compliance/SBOM green.
5. **Functional-Category Local QA Checklist** *(local developer verification; zero commercial titles/hashes committed)*:
   - **60fps 3D Action / Platformer with 16-Stage TEV & `4×` Scaling**: Sustained ≤ 14.0 ms on Local Native Server with complex TEV combiners, indirect textures, Z-textures, and zero shader-compile stutter.
   - **EFB→Texture Post-Processing, Depth Peeks & Bounding Box**: GPU→GPU Virtual EFB/XFB RTT effects (heat distortion, reflections, lens flare, bounding-box UI culling) without synchronous GPU readback stalls.
   - **4P Local Multiplayer + Dual Analog + Analog L/R Triggers + Rumble**: 4-player 128B `InputFrame` routing verifying Main Stick, C-Stick, progressive L/R triggers with digital click, and Rumble haptics.
   - **`.rvz`/`.iso` Streaming, Dual Memory Cards (`.raw`/GCI) & HLE vs BYO IPL**: Instant disc boot, Slot A/B save persistence across restarts, and clean parity between HLE IPL and optional local BYO `gc-ipl`.
