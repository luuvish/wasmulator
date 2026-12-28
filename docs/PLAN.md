# wasmulator Master Development Plan

This document is the authoritative roadmap for **wasmulator**. Every phase follows the mandatory **Spec → Implement → Verify → Web Integration** cycle and must satisfy its explicit exit gate before the next phase begins.

## 1. Locked-In Architectural & Policy Decisions

| Dimension | Decision |
| --- | --- |
| **Project Name & License** | `wasmulator` — **MIT License**, strict **Clean-Room**, mandatory `SPDX-License-Identifier: MIT` headers |
| **Compliance Level** | Maximum strictness: local `pre-commit` + `check-repo.sh`, `cargo-deny` & npm allowlist, CI gate, PR clean-room attestation, CycloneDX SBOM on release |
| **Target Platforms** | **Web (Rust → WASM)** + **CLI (Native Rust)** only |
| **Priority Order** | **Performance first**, then **Accuracy** (backed by strict Web frame-time budgets & CI benchmark regression checks) |
| **Web Stack** | Vite + pure **Vanilla TypeScript** (zero UI framework), **WebGPU primary + WebGL2 fallback** host renderer, **SharedArrayBuffer (COOP/COEP) + Transferable fallback** dual mode, **per-system dynamic WASM modules** |
| **Core Execution Model** | Hybrid 2-tier: `run_frame()` for normal execution + `step_cycles()` / `step_instruction()` for CLI verification & debugging |
| **Storage & SaveState** | Dual-mode sync `BlockStorage` (`≤64 MiB` RAM + Worker `FileReaderSync`/OPFS `SyncAccessHandle` + LRU cache); Versioned/schema-headered deterministic binary (`postcard`/TLV) + optional `lz4` |
| **Input Model** | Device-descriptor-driven dynamic input API (auto-generated Web UI bindings & touch/controller overlays) |
| **Verification & Oracle** | 3-tier pyramid (CPU single-step + open test ROMs + `wasmulator compare` black-box oracle diff) |
| **Target Systems (v1)** | **NES** (20+ mappers) → **MSX** (1/2/2+ full lineup) → **SNES** (+ SuperFX/SA-1/DSP-1/Cx4) → **NDS** (HLE/BYO-BIOS + HW 3D) → **PSP** (2-stage CPU/WASM-JIT + HLE `sce*` + GU 3D + UMD OPFS) |

---

## 2. Phase-by-Phase Roadmap & Exit Gates

### Phase 0: Governance, Compliance & Specifications *(Current Phase)*

- **Scope**: Zero application/emulator code. Establish clean repository, automated contamination guards, CI compliance workflow, master plan, platform architecture specs, and all 5 system specs.
- **Deliverables**:
  - `LICENSE`, `README.md`, `CONTRIBUTING.md`, `.gitignore`, `.gitattributes`, `deny.toml`
  - `.githooks/pre-commit`, `tools/compliance/check-repo.sh`, `tools/compliance/install-hooks.sh`
  - `.github/PULL_REQUEST_TEMPLATE.md`, `.github/workflows/compliance.yml`
  - `docs/compliance/*`, `docs/PLAN.md`, `docs/architecture/00..05*.md`, `docs/systems/*.md`
- **Exit Gate**:
  1. `./tools/compliance/check-repo.sh --all` passes with 0 violations.
  2. Git hooks installed and verified on initial commit.
  3. All architecture and system specifications reviewed and approved by the maintainer.

---

### Phase 1: Core Platform Pipeline + NES Engine (Pilot System #1)

- **Goal**: Prove the entire end-to-end Rust → WASM → Web + CLI pipeline using NES as the baseline 2D console.
- **Work Breakdown**:
  1. **Workspace & CI Bootstrap**: Initialize Cargo workspace (`crates/core-api`, `crates/runtime-common`, `crates/chips/cpu-6502`, `crates/systems/sys-nes`, `apps/cli`) and `apps/web` (Vite + Vanilla TS); activate `cargo-deny`, npm license checker, SBOM generation, and Rust/WASM build CI.
  2. **Common Runtime (`runtime-common`)**: Event Scheduler, 48 kHz Dynamic Rate Control (DRC) resampler, Gamepad descriptor & mapper, Cartridge/Battery RAM `BlockStorage`, SaveState (`WMLT` header + `postcard` + `lz4`), 2D RGBA frame output.
  3. **Web Runtime (`apps/web`)**: Web Worker host, dual-mode SAB/Transferable transport, WebGPU + WebGL2 2D textured quad renderer, `AudioWorklet` ring buffer, dynamic `wasmulator-nes.wasm` loader, minimal Vanilla TS control bar & auto-generated key remapper.
  4. **CLI Harness (`apps/cli`)**: `run` (headless), `test-suite` (golden frame/memory checks), `bench` (FPS & frame-time JSON report), `compare` (black-box trace/frame/WAV oracle comparison).
  5. **NES Core (`cpu-6502` + `sys-nes`)**: Ricoh 2A03 (6502 + APU), scanline/catch-up PPU, iNES / NES 2.0 loader, **20+ major mappers** (see [`docs/systems/nes.md`](systems/nes.md)).
- **Exit Gate**:
  1. `cpu-6502` passes 100% of official opcodes (and required stable illegal opcodes) on `SingleStepTests`.
  2. Open-source NES test ROMs (`nestest`, Blargg CPU/PPU/APU core suites) pass in headless CLI CI.
  3. Web Worker frame time **≤ 4.0 ms** (60fps stable with zero audio underruns in both SAB and Transferable modes).
  4. SaveState round-trip determinism verified (`hash(run(N)) == hash(load(save(N/2)) + run(N/2))`).
  5. All compliance checks (`check-repo.sh`, `cargo-deny`, npm license, SBOM) pass.

---

### Phase 2: Retro Computer Resources + MSX Engine (MSX1 / MSX2 / MSX2+)

- **Goal**: Validate all non-console common resources (keyboard matrix, mouse, floppy disk, firmware/BIOS slots, chip sharing) across the complete MSX1/2/2+ family.
- **Work Breakdown**:
  1. **Common Resource Extensions**: `KeyboardMatrix` + `Mouse` descriptors & Web UI capture, `FloppyDisk` (`DSK` sector R/W + multi-disk swap), `FirmwareSlot` (OPFS local BYO-BIOS + optional C-BIOS runtime fetch/load).
  2. **Shared Chips**: `cpu-z80`, `sound-psg` (AY-3-8910), `sound-opll` (YM2413 / MSX-MUSIC), `fdc-upd765` (WD2793/TC8566 floppy controllers).
  3. **MSX Core (`sys-msx`)**: Slot/subslot primary & expanded memory mapper, VDP pipeline supporting **TMS9918A (MSX1) → V9938 (MSX2) → V9958 (MSX2+ with YJK/YAE & horizontal scroll)**, SCC / SCC+ sound, MegaROM mappers (Konami, Konami SCC, ASCII8/16, R-Type, etc.), Kanji ROM slot, PPI/RTC.
- **Exit Gate**:
  1. `cpu-z80` passes `SingleStepTests` Z80 vector suite.
  2. C-BIOS boots open-source MSX1/MSX2/MSX2+ homebrew cartridges cleanly; BYO-BIOS boots floppy disk images with sector read/write persistence in OPFS.
  3. Keyboard matrix, mouse, and multi-disk swap work in `apps/web`.
  4. Web Worker frame time **≤ 4.0 ms** across MSX1/MSX2/MSX2+ screen modes.

---

### Phase 3: 16-Bit High-Performance 2D & Coprocessors + SNES Engine

- **Goal**: Scale 2D scanline rendering, dual-processor audio, and pluggable cartridge coprocessors while holding the ≤ 4.0 ms frame budget.
- **Work Breakdown**:
  1. **Shared Chips**: `cpu-65816` (designed for dual instantiation: main CPU @ 3.58 MHz and SA-1 coprocessor @ 10.74 MHz), `cpu-spc700` + `sound-sdsp`.
  2. **SNES Core (`sys-snes`)**: Fastmem LoROM/HiROM/ExHiROM bus, DMA/HDMA, scanline/tile-cached PPU (Modes 0–7, color math, windows, hi-res/interlace), `SnesCoprocessor` plugin trait.
  3. **v1 Enhancement Chips**: **DSP-1** (uPD77C25 HLE/LLE), **SuperFX / GSU** (RISC coprocessor), **SA-1** (reusing `cpu-65816` + character conversion + BW-RAM), **Cx4** (vector/3D math coprocessor).
  4. **Peripherals**: SNES Gamepad (2P) + SNES Mouse (reusing common `Mouse` descriptor).
- **Exit Gate**:
  1. `cpu-65816` and `cpu-spc700` pass single-step instruction suites.
  2. Open-source SNES hardware test ROMs (CPU, PPU Modes 0–7, HDMA, SPC700/DSP, coprocessor math tests) pass in CLI CI.
  3. Web Worker frame time **≤ 4.0 ms** on standard titles and **≤ 6.0 ms** worst-case on SuperFX/SA-1 titles (stretch target ≤ 4.0 ms).

---

### Phase 4: Dual-Screen, Touch, Hardware 3D & OPFS Streaming + NDS Engine

- **Goal**: Introduce hardware-accelerated 3D GPU command streams, dual-screen presentation, touch/mic input, and large-ROM OPFS chunk streaming.
- **Work Breakdown**:
  1. **Platform Upgrades**:
     - Multi-viewport display composition (`apps/web`: stacked/side-by-side/hybrid NDS layouts)
     - Touch pointer (mapped to bottom screen coordinates) + Microphone input (Web Audio MediaStream + push-to-noise fallback)
     - **3D GPU Command Stream (`GpuCommandBuffer`)** translated by JS/TS WebGPU (primary) and WebGL2 (fallback) renderer
     - **OPFS / `FileReaderSync` Chunked `BlockStorage`** + Rust LRU page cache for >64 MiB cartridges
  2. **Shared Chips**: `cpu-arm` supporting both **ARM946E-S** (ARMv5TE + TCM/Cache fastmem) and **ARM7TDMI** (ARMv4T), with decoded IR block cache.
  3. **NDS Core (`sys-nds`)**: Dual-CPU event synchronization, IPC FIFO, 2× 2D engines, GX 3D Geometry Engine + command emitter to host GPU, 16-channel PCM/ADPCM/PSG sound, cartridge + SPI Flash/EEPROM/FRAM save detection, **Clean-room HLE BIOS default + optional BYO-BIOS**.
- **Exit Gate**:
  1. `cpu-arm` passes ARMv4T/ARMv5TE instruction test suites.
  2. Open-source NDS homebrew and hardware test suites pass using Clean-Room HLE BIOS (and optional BYO-BIOS locally).
  3. Hardware 3D renders consistently across both WebGPU and WebGL2 backends.
  4. Web Worker frame time **≤ 10.0 ms** (60fps headroom).

---

### Phase 5: High-Clock 3D, HLE OS Kernel & Optical Disc Streaming + PSP Engine

- **Goal**: Achieve playable 60fps PSP emulation in desktop Web browsers via clean-room HLE OS, WebGPU/WebGL2 GU acceleration, UMD streaming, and 2-stage CPU acceleration.
- **Work Breakdown**:
  1. **Platform Upgrades**:
     - Analog stick input (`Gamepad` axis normalization + deadzone config)
     - **UMD ISO / CSO** (ISO9660 + zlib CSO block decompression) over chunked sync `BlockStorage`
     - **Virtual Memory Stick (`ms0:/`)** backed by OPFS directory tree (Web) and local directory (CLI)
     - Media decode bridge: Browser **WebCodecs** (H.264 video) + MIT/BSD-licensed Rust audio decoders (ATRAC3/ATRAC3+ / MP3 / AAC as needed)
  2. **CPU Engine (`cpu-mips-allegrex`)**:
     - **Stage 1**: MIPS32 + Allegrex custom instructions + VFPU (accelerated with `wasm32 simd128`), running on an IR Superblock cache interpreter.
     - **Stage 2 (Performance Escalation)**: Hot-block **WASM-JIT** backend compiling frequent MIPS basic blocks into dynamic `.wasm` modules via `WebAssembly.Module` when Stage 1 exceeds the 14 ms budget.
  3. **PSP Core (`sys-psp`)**:
     - Clean-room HLE Kernel (`sceKernelThread`, `sceKernelMemory`, `sceIo`, `sceDisplay`, `sceGe`, `sceCtrl`, `sceAudio`, `sceSas`, `sceUtility`, `sceRtc`, `scePower`, ELF/PRX loader)
     - GU display-list parser emitting `GpuCommandBuffer` batches to the shared WebGPU/WebGL2 renderer
- **Exit Gate**:
  1. `cpu-mips-allegrex` passes MIPS32 & VFPU unit test suites.
  2. Open-source PSP homebrew and clean-room syscall test suites pass in CLI CI.
  3. UMD ISO/CSO loads instantaneously via Worker sync streaming without exceeding browser memory caps.
  4. Web Worker frame time **≤ 14.0 ms** on target 3D workloads (engaging Stage 2 WASM-JIT if required to meet budget).

---

## 3. Top Technical Risks & Mitigations

| Risk | Impact | Mitigation |
| --- | --- | --- |
| **PSP/NDS CPU throughput in WASM** | Frame times > 16.6 ms (dropped frames) | Measure early with CLI/Web benchmarks; decouple CPU execution engine behind a backend interface so Stage 1 IR block cache can escalate to Stage 2 dynamic WASM-JIT without changing core bus/HLE code. |
| **WebGPU vs WebGL2 3D parity** | Rendering differences across browsers | Define a minimal, deterministic `GpuCommandBuffer` IR (`docs/architecture/02-web-runtime.md`) with visual golden tests across both backends. |
| **Audio crackling from refresh-rate mismatch** | Poor playability despite 60fps | Implement Dynamic Rate Control (DRC) + ring buffer watermarks in Phase 1 before adding additional systems. |
| **Accidental IP/license contamination** | Legal risk to MIT status | Enforce `check-repo.sh` pre-commit hook, `deny.toml`, npm license allowlist, SPDX headers, and PR clean-room attestation from Phase 0 onward. |
| **Browser memory exhaustion on 1.8 GB PSP ISOs** | Tab OOM crash | Never load >64 MiB media into WASM linear memory; enforce chunked `BlockStorage` + LRU cache via `FileReaderSync` / OPFS `SyncAccessHandle`. |
