# System Specification: Sega Saturn (`crates/systems/sys-saturn`)

- **Target Phase**: Phase 16 (Post-v1 Expansion Wave 2 — Strict Single Phase Gate; Dual SH-2 `cpu-sh2`, Reused `cpu-m68k` & `cdrom-drive`, VDP1/VDP2 & `SHADER_SATURN_VDP1`)
- **Reserved `SystemId`**: `17` (`"saturn"`)
- **WASM Artifact**: `wasmulator-saturn.wasm` (`wasm32-unknown-unknown + simd128`, gzipped budget **≤ 1.6 MiB**)
- **Web Frame Budget**: **≤ 14.0 ms** (hard ceiling 16.0 ms; CLI native ≥ 3× realtime / ≥ 180 FPS)
- **Determinism Class**: 3D Dual Determinism (guest CPU/RAM/Audio/SaveState/`GpuCommandBuffer` bit-exact across CLI & WASM; **WebGPU Primary** [VDP1 distorted quads, Gouraud shading, mesh transparency & Virtual RTT] & **WebGL2 Fallback**)
- **Native Frame Rate**: NTSC `59.94 Hz` / PAL `50.00 Hz` (auto-detected from disc region header or user profile)
- **Display**: Dynamic `320×224` / `352×224` up to `704×480` interlaced (`×512` PAL, `4:3` DAR, Bob/Weave deinterlacing), **`1×–4×` internal VDP1 3D/quad resolution scaling**
- **BIOS / Firmware**: **Clean-Room HLE BIOS default** + optional local **BYO BIOS (`saturn-bios`, 512 KiB)** (**zero proprietary BIOS bytes or keys in Git**)

---

## 1. Dual Hitachi SH-2 (`crates/chips/cpu-sh2`), SCU DSP, SMPC & Reused `cpu-m68k` SCSP

- **New Tier 1 CPU Crate (`crates/chips/cpu-sh2`)**: `#![no_std]`, `#![forbid(unsafe_code)]`, zero `dyn` in hot loops *(directly reusable for optional Mega Drive 32X support on the Platform v2 Track)*.
  - **Dual Hitachi SH-2 (SH7604) @ `28.63636 MHz`** (`26.8741 MHz` in 320px dot-clock mode): Complete 16-bit fixed-width SH-2 ISA with branch delay slots, `MAC.W`/`MAC.L` multiply-accumulate, hardware 32-bit divider (`DIVU`), `4 KiB` unified instruction/data cache (including 2 KiB cache-as-RAM scratchpad mode), 2-channel DMAC, Free-Running Timer (FRT), WDT, INTC, and deterministic Master↔Slave SH-2 bus arbitration & cache-through memory coherency.
  - **Two-Stage Execution (`BlockExecutor` + Shared `crates/core/jit-wasm`)**: Stage 1 Decoded IR Superblock interpreter + `wasm32 simd128` (always used in CLI and differential testing) with optional escalation to shared ISA-agnostic **`crates/core/jit-wasm`** dynamic WASM-JIT in the Web Worker to sustain dual-SH-2 workloads comfortably within **≤ 14.0 ms**.
- **SCU (System Control Unit) & SMPC**:
  - **SCU DSP**: Clean-room `14.3 MHz` 32-bit Harvard VLIW geometry/math coprocessor (`256 × 32-bit` Program RAM, 4 × 64-word Data RAM banks, ALU/multiplier parallel issue, DMA D0 transfers) plus 3-level SCU indirect/direct DMA (A-Bus/B-Bus/Work RAM) and prioritized interrupt controller.
  - **SMPC**: Master/Slave reset & clock-speed switching, RTC calendar clock, region code reporting, and `INTBACK` peripheral polling state machine.
- **Reused Sound CPU (`crates/chips/cpu-m68k`, Phase 11) & SCSP**:
  - **Motorola 68EC000 @ `11.3 MHz`** (`11.2896 MHz`) reuses `crates/chips/cpu-m68k` controlling `512 KiB` Sound RAM and the **SCSP (Yamaha YMF292-F)**: **32-channel FM/PCM synthesizer** (8/16-bit PCM, inter-slot FM phase modulation, ADSR envelope generators, LFOs, 128-step DSP effects/reverb, MIDI/timers) → **16-tap+ SIMD windowed-Sinc 48 kHz DRC resampler**.

---

## 2. VDP1 (`SHADER_SATURN_VDP1`, `1×–4×`) & VDP2 Multi-Layer Rotation Compositor

- **VDP1 Quad / Sprite Rasterizer (`ShaderPipelineId = 6`, `SHADER_SATURN_VDP1`)**:
  - Parses VDP1 command tables in `512 KiB` VRAM: normal/scaled/**distorted quad sprites**, non-textured polygons, polylines, lines, system/user clipping windows, **Gouraud shading** tables, half-luminance, half-transparent, **mesh transparency** (authentic checkerboard dither or optional smooth alpha blend toggle), and double-buffered `256 KiB × 2` framebuffers.
  - **WebGPU Primary + WebGL2 Fallback**: Streams deterministic `WGP1` batches via `SHADER_SATURN_VDP1` with **`1×–4×` internal resolution scaling**, accurate distorted-quad UV interpolation, and **VDP1 Framebuffer Virtual RTT** (GPU→GPU handoff into VDP2 compositing with async 1-frame readback cache for rare CPU VDP1 framebuffer reads). WebGL2 fallback maintains playable parity where WebGPU is unavailable.
- **VDP2 Background, Rotation & Priority Engine**:
  - `512 KiB` VRAM + `4 KiB` CRAM (RGB555 / RGB888) driving **4 Normal Scroll Backgrounds (`NBG0`–`NBG3`)** (cell/bitmap modes, line scroll, vertical cell scroll, reduction/zoom, mosaic) and **2 Rotation Backgrounds (`RBG0`/`RBG1`)** (dual parameter tables `RA`/`RB`, coefficient tables for 3D planes/horizon floors, rotation parameter windows).
  - **Compositing & Effects**: Back Screen & Line Color Screen, dual rectangular/line **Windowing (`W0`/`W1`) + Sprite Window**, **Color Calculation** (ratio/additive transparency, color offset, shadow sprites), and **8-level per-pixel Priority Mixer** unifying VDP1 Virtual RTT output with VDP2 planes.

---

## 3. CD-ROM Block (`cdrom-drive` Reuse), Expansion Carts, Inputs & Clean-Room HLE BIOS

- **CD-ROM Block (Reuses Phase 8 `crates/chips/cdrom-drive`)**:
  - Streams **`.cue/.bin`** and **`.chd`** (100% MIT/Apache-2.0 pure-Rust compressed hunks) instantaneously via synchronous `BlockStorage` (`FileReaderSync` 0-copy drop-in or optional OPFS Pin + 64 KiB LRU), with clean-room HLE CD Block command/filter/partition/prefetch state machine, multi-disc hot-swap (`.m3u` / `mount_media`), and Red Book **CD-DA** routed through SCSP.
- **Backup RAM & Cartridge RAM/Backup Expansion**:
  - Internal `32 KiB` Backup RAM plus selectable Cartridge Slot expansions: **1 MiB Extended RAM Cart**, **4 MiB Extended RAM Cart**, **Backup Memory Cart (`512 KiB` / `4 MiB`)**, and ROM Cart (auto-detected from disc ID or user profile); all backup memory persists automatically to OPFS (2s debounced flush + `BroadcastChannel` multi-tab lock guard).
- **Inputs (128B `InputFrame`, 2P Standard + 3D Control Pad)**:
  - **2P 6-Button Saturn Control Pad** (`D-Pad`, `A/B/C/X/Y/Z`, `L`, `R`, `Start`) and **Saturn 3D Control Pad** (analog thumbstick `LX/LY` + **analog `L` & `R` triggers** mapped directly to 128B `InputFrame` 6-axis slots!) + responsive neutral MIT SVG touch overlay.
- **Clean-Room HLE BIOS**:
  - Implements clean-room IP.BIN boot loader, CD-ROM disc bootstrap, `SYS_*` / Backup Memory / SMPC / Clock HLE vectors cleanly from public ABI specifications, with optional local **BYO BIOS (`saturn-bios`)** seamlessly overriding HLE when mounted.

---

## 4. Rewind, Cheats & TUI

- **Rewind, Movie & Cheats**: Adaptive Dirty-Page XOR+`lz4` Rewind (stride 6–10 over `2 MiB` Work RAM High/Low + `1–4 MiB` Extended RAM + VDP1/VDP2/SCSP RAM, 64 MiB cap), `WMOV` v2 (full 2P 6-button + 3D Control Pad analog stick/triggers), zero-overhead Raw RAM & Action Replay cheats.
- **TUI / `DebugInspector`**: Dual SH-2 (`Master`/`Slave`) + SCU DSP + 68EC000 register/cache/disassembly views, VDP1 command-list & VDP2 `NBG0`–`NBG3`/`RBG0`–`RBG1`/window/priority inspector, SCSP 32-ch FM/PCM monitor, CD Block telemetry, breakpoints & SH-2/M68k GDB-stub.

---

## 5. Strict Phase 16 Verification & Exit Criteria

1. **Tier 1 (CPUs / DSP / Optical)**: `cpu-sh2` ISA, delay-slot, `MAC`, `DIVU`, cache/scratchpad, DMAC, and Master↔Slave bus coherency unit suites 100% pass (bit-identical across Stage 1 IR & Stage 2 `core/jit-wasm`); SCU DSP, `cpu-m68k` + SCSP, and `cdrom-drive` `.chd` tests pass.
2. **Tier 2 (Manifest-Fetched Open Test Suites)**: Open Saturn homebrew (`libyaul` / Jo Engine open suites) testing Dual SH-2 sync, SCU DSP, VDP1 (quads, Gouraud, mesh), VDP2 (`NBG0`–`3`, `RBG0`/`RBG1`, line scroll, windows, color calc), SCSP FM/PCM, and CD Block pass in CLI CI.
3. **Tier 3 (Dual Determinism & Parity)**: Guest RAM, audio, SaveState, and `GpuCommandBuffer` (`SHADER_SATURN_VDP1`) bit-exact across CLI & WASM; WebGPU primary & WebGL2 fallback outputs verified; `wasmulator compare` passes local oracle checks.
4. **Performance**: 700 MiB `.chd`/`.cue` boots instantaneously via `FileReaderSync` without OOM; Web Worker **≤ 14.0 ms** (with optional `core/jit-wasm`), CLI **≥ 3× realtime**, gzipped `wasmulator-saturn.wasm` **≤ 1.6 MiB**, SaveState ≤ 50 ms, compliance/SBOM green.
5. **Functional-Category Local QA Checklist** *(local developer verification; zero commercial titles/hashes committed)*:
   - **Dual SH-2 + VDP1 Distorted Quads & `4×` Scaling**: High-frame-rate 3D racing/action scene exercising Master+Slave SH-2 parallelism, SCU DSP transforms, Gouraud/mesh quads, and VDP1 Virtual RTT within ≤ 14.0 ms.
   - **VDP2 `RBG0`/`RBG1` Rotation, Line Scroll & Color Calculation**: Complex multi-layer scene combining `NBG0`–`NBG3` parallax, rotated 3D planes, window clipping, and translucent priority compositing.
   - **1 MiB / 4 MiB RAM Cart 2D Action & SCSP + CD-DA Audio**: Extended RAM cartridge animation streaming, 2P 6-button responsiveness, and 32-ch SCSP FM/PCM + CD-DA audio with zero underruns.
   - **3D Control Pad Analog + Backup RAM OPFS & HLE/BYO Parity**: Responsive analog stick and analog L/R triggers via 128B `InputFrame`, internal/cartridge Backup RAM save/reload across browser restarts, and HLE vs BYO BIOS parity.
