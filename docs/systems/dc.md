# System Specification: Sega Dreamcast (`crates/systems/sys-dc`)

- **Target Phase**: Phase 15 (Post-v1 Expansion Finale — Strict Single Phase Gate; High-Clock SH-4 `core/jit-wasm`, Reused `cpu-arm` AICA & `.chd`, WebGPU PowerVR2 OIT, & VMU `display_id = 1`)
- **Reserved `SystemId`**: `16` (`"dc"`)
- **WASM Artifact**: `wasmulator-dc.wasm` (`wasm32-unknown-unknown + simd128`, gzipped budget **≤ 1.8 MiB**)
- **Web Frame Budget**: **≤ 14.0 ms** (hard ceiling 16.0 ms; CLI native ≥ 3× realtime / ≥ 180 FPS)
- **Determinism Class**: 3D Dual Determinism (guest CPU/RAM/Audio/SaveState/`GpuCommandBuffer` bit-exact across CLI & WASM; **WebGPU First-Class** [per-pixel OIT & modifier volumes] & **Approximate WebGL2 Fallback**)
- **Native Frame Rate**: NTSC `59.94 Hz` / VGA `60.00 Hz` / PAL `50.00 Hz`
- **Display**: `640 × 480` VGA progressive (default) or interlaced (`4:3` DAR; optional widescreen off by default), **`1×–4×` internal PowerVR2 3D resolution scaling**, plus **Secondary Display (`display_id = 1`) for `48 × 32` VMU LCD**
- **BIOS / Firmware**: **Clean-Room HLE BIOS default** + optional local **BYO BIOS / Flash (`dc-bios` 2 MiB, `dc-flash` 128 KiB)** (**zero proprietary BIOS bytes or keys in Git or BYO**)

---

## 1. High-Clock CPU (`crates/chips/cpu-sh4`) + `core/jit-wasm` & Reused `cpu-arm`

- **New Tier 1 CPU Crate (`crates/chips/cpu-sh4`)**: `#![no_std]`, `#![forbid(unsafe_code)]`, zero `dyn` in hot loops.
  - **Hitachi SH-4 @ `200 MHz`**: Full 16-bit fixed-width SH-4 ISA with delay slots, banked `R0_BANK`–`R7_BANK`, dual-bank `32×32-bit` FPU with **`wasm32 simd128`-accelerated `FTRV` (4×4 matrix × vec4) & `FIPR` (dot product)**, Store Queues (`SQ0`/`SQ1` 32B burst writes critical for TA geometry submission!), 4-entry ITLB / 64-entry UTLB integrated with Fastmem page tables, `8 KiB` OC/Operand Cache RAM mode, 4-ch DMAC, 3 TMU timers, and INTC.
  - **Two-Stage Execution (`BlockExecutor` + Shared `crates/core/jit-wasm`)**: Stage 1 Decoded IR+SIMD (always used in CLI and differential tests) escalating seamlessly to shared ISA-agnostic **`crates/core/jit-wasm`** dynamic WASM-JIT in the Web Worker to sustain `200 MHz` execution within **≤ 14.0 ms**.
- **Reused Sound CPU (`crates/chips/cpu-arm`, Phase 4)**:
  - **AICA ARM7DI @ `2.8224 MHz`** reuses `crates/chips/cpu-arm` (ARMv4/ARMv4T core) controlling the AICA `2 MiB` Wave RAM and **64-channel Yamaha AICA PCM/ADPCM/DSP sound engine** (EG/LFO/filter/128-step DSP effects) → **16-tap+ SIMD windowed-Sinc 48 kHz DRC resampler**.

---

## 2. PowerVR2 CLX2 Tile-Based 3D → `SHADER_DC_PVR2` (`1×–4×` + WebGPU OIT)

- **Tile Accelerator (TA) & Holly Core**:
  - Parses Store-Queue / DMA TA polygon lists (Opaque, Opaque Modifier Volume, Translucent, Translucent Modifier Volume, Punch-Through), twiddled/VQ-compressed/stride/YUV422/paletted textures deduplicated via 64-bit content hashes, fog tables, bump maps, and `8 MiB` VRAM render-to-texture tracking.
- **`SHADER_DC_PVR2` (`ShaderPipelineId = 5`)**:
  - **WebGPU First-Class**: Full `1×–4×` internal scaling, **per-pixel Order-Independent Transparency (OIT)** translucent fragment sorting (via WebGPU storage buffers / linked lists, matching PowerVR2 hardware deferred translucency), **2-volume Shadow/Modifier Volumes**, palette textures, and **VRAM GPU→GPU Virtual RTT** (plus async 1-frame readback cache for rare CPU VRAM reads).
  - **Approximate WebGL2 Fallback**: Cleanly falls back to depth-sorted / multi-pass alpha approximation when WebGPU is unavailable so titles remain playable in WebGL2-only browsers.

---

## 3. GD-ROM Streaming (`cdrom-drive` Reuse), Maple Bus & Clean-Room HLE BIOS

- **GD-ROM Optical Drive (Reuses Phase 8 `crates/chips/cdrom-drive`)**:
  - Streams **`.gdi`** and **`.chd`** (100% MIT/Apache-2.0 pure-Rust compressed hunks) instantaneously over synchronous `BlockStorage` (`FileReaderSync` 0-copy drop-in or optional OPFS Pin + 64 KiB LRU), supporting G1-ATA GD-ROM commands, DMA, and Red Book CD-DA audio tracks.
- **Maple Bus (128B `InputFrame` — Full 4P + Analog Triggers + Rumble + VMU)**:
  - **4 Controllers**: `D-Pad`, `A/B/X/Y/Start`, Analog Stick (`LX/LY`), **Analog `L` & `R` Triggers** (`LT/RT` mapped directly to 128B `InputFrame` 6-axis slots!), **Jump Pack Rumble** via `FrameStats` → Web Gamepad `vibrationActuator`.
  - **VMU (Visual Memory Unit)**: `128 KiB` flash filesystem persisted automatically to OPFS (2s debounced flush + `BroadcastChannel` multi-tab lock guard) **and live `48 × 32` monochrome LCD rendered via `display_id = 1`** in both Web UI and CLI TUI.
- **Clean-Room HLE BIOS & Local Loopback Modem/BBA Stub**:
  - Clean-room HLE Syscall/Boot loader executes `IP.BIN` / `1ST_READ.BIN` (and unencrypted homebrew ELF/BIN), provides documented `SYSINFO`/`GDROM`/`FLASHROM`/`FONT` syscall traps, and includes a clean-room local loopback modem/BBA initialization stub (real networked play sits on the separate Platform v2 Track).
  - Optional local BYO BIOS/Flash (`dc-bios`, `dc-flash`) seamlessly override HLE when mounted.

---

## 4. Rewind, Cheats & TUI

- **Rewind, Movie & Cheats**: Adaptive Dirty-Page XOR+`lz4` Rewind (stride 6–10 over `16 MiB` Main RAM + `8 MiB` VRAM + `2 MiB` AICA RAM, 64 MiB cap), `WMOV` v2 (full 4P analog stick + analog L/R triggers), Raw RAM & CodeBreaker/Action Replay cheats.
- **TUI / `DebugInspector`**: Dual CPU (`cpu-sh4` + `cpu-arm` AICA) register/FPU/TLB/disassembly views, TA/PVR2 polygon & texture stats, `display_id = 1` VMU LCD preview, GD-ROM status, breakpoints & SH-4/ARM GDB-stub.

---

## 5. Strict Phase 15 Verification & Exit Criteria

1. **Tier 1 (CPUs / DSP / Optical)**: `cpu-sh4` ISA, Store Queue, UTLB/MMU, and `simd128` FPU (`FTRV`/`FIPR`) unit suites 100% pass (bit-identical across Stage 1 IR & Stage 2 `core/jit-wasm`); `cpu-arm` AICA & `.chd` GD-ROM streaming tests pass.
2. **Tier 2 (Manifest-Fetched Open Test Suites)**: Open KallistiOS / Dreamcast homebrew CPU/FPU, TA/PVR2 (opaque, translucent OIT, punch-through, VQ textures, modifier volumes), AICA DSP, Maple/VMU, and GD-ROM suites pass in CLI CI.
3. **Tier 3 (Dual Determinism & Parity)**: Guest RAM/audio/SaveState/`GpuCommandBuffer` bit-exact across CLI & WASM; WebGPU OIT first-class output & WebGL2 approximate fallback verified; `wasmulator compare` passes local oracle checks.
4. **Performance**: 1 GiB `.chd`/`.gdi` boots instantaneously via `FileReaderSync` without OOM; Web Worker **≤ 14.0 ms** (with `core/jit-wasm`), CLI **≥ 3× realtime**, gzipped `wasmulator-dc.wasm` **≤ 1.8 MiB**, SaveState ≤ 50 ms, compliance/SBOM green.
5. **Functional-Category Local QA Checklist** *(local developer verification; zero commercial titles/hashes committed)*:
   - **60fps 3D Arcade/Action with Analog Triggers & `4×` Scaling**: Sustained ≤ 14.0 ms frame times, VQ/twiddled textures, and responsive analog L/R triggers.
   - **Order-Independent Transparency & Modifier Volumes**: Scene with overlapping translucent particles/shadows verifying WebGPU per-pixel OIT and clean WebGL2 approximate fallback.
   - **AICA 64-Ch ADPCM/DSP + GD-ROM `.chd` Streaming**: Synchronized streaming audio/CD-DA with zero underruns and instant `FileReaderSync` boot.
   - **4P Local + Jump Pack Rumble + VMU Persistence & LCD**: 4-player 128B `InputFrame` routing, haptic feedback, VMU OPFS save/reload, and live `48×32` LCD on `display_id = 1`.
