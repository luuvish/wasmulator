# System Specification: Nintendo Virtual Boy (`crates/systems/sys-vb`)

- **Target Phase**: Phase 18 (Post-v1 Expansion Wave 2 — Strict Single Phase Gate; 16/32-Bit Cult Handheld Wave Alongside [`sys-ws`](ws.md) & [`sys-ngp`](ngp.md))
- **Reserved `SystemId`**: `22` (`"vb"`)
- **WASM Artifact**: `wasmulator-vb.wasm` (`wasm32-unknown-unknown + simd128`, gzipped budget **≤ 400 KiB**)
- **Web Frame Budget**: **≤ 3.0 ms** (hard ceiling 6.0 ms; CLI native ≥ 15× realtime / ≥ 750 FPS)
- **Determinism Class**: 2D Bit-Exact Determinism (dual-eye Left/Right VIP buffers, composited output pixels, 48 kHz audio, and SaveState bytes bit-identical across CLI & WASM)
- **Native Frame Rate**: `20000000 / 397840 ≈ 50.2715 Hz` (hardware oscillating LED mirror refresh)
- **Display & Stereoscopic 3D Modes**: Dual-eye `384 × 224` (`12:7`, `1:1` PAR; `768 × 224` in Side-by-Side 3D), 4-level LED brightness + column-table timing, with configurable **2D Monochrome Red / Grayscale**, **Red/Cyan Anaglyph 3D**, and **Side-by-Side 3D** presentation modes
- **BIOS / Firmware**: Direct cartridge boot (**no BIOS required**; zero proprietary ROM bytes in Git)

---

## 1. New 32-Bit RISC CPU (`crates/chips/cpu-v810` — NEC V810 @ `20.0 MHz`)

- **New Tier 1 CPU Crate (`crates/chips/cpu-v810`)**: `#![no_std]`, `#![forbid(unsafe_code)]`, zero `dyn` in hot loops.
  - **NEC V810 (NVC) 32-Bit RISC @ `20.0 MHz`**: 32 × 32-bit GPRs (`r0` hardwired zero), 16-bit & 32-bit instruction encodings, 32-bit linear address space, hardware multiply/divide, full **Bitstring Instructions** (`MOVBSU`, `ORBSU`, `ANDBSU`, `XORBSU`, `NOTBSU`, `ORNBSU`, `ANDNBSU`, `XORNBSU`, `SCH0BSU`, `SCH0BSD`, `SCH1BSU`, `SCH1BSD` — essential for software 3D/polygon drawing into VIP framebuffers), **IEEE-754 Single-Precision FPU** (`ADDF.S`, `SUBF.S`, `MULF.S`, `DIVF.S`, `CMPF.S`, `CVT.WS`, `CVT.SW`, `TRNC.SW`), Nintendo extended opcodes (`MPYHW`, `REV`, `XB`, `XH`), `1 KiB` instruction cache, and exact exception/PSW/interrupt priority semantics.
  - Stage 1 Decoded IR superblock cache (`BlockExecutor`) easily exceeds the `≤ 3.0 ms` Web budget without requiring WASM-JIT.
- **Memory & SoC**: `64 KiB` Work RAM (4 KiB Fastmem + Dirty-Page write-watch bits), `256 KiB` VIP RAM (`4 × 16 KiB` dual-eye double-buffered framebuffers + `128 KiB` Character/BGMap/World/Object/Param RAM), programmable 16-bit hardware Timer (`20 µs` / `100 µs` ticks), serial Gamepad controller, and Link port stub.

---

## 2. VIP (Virtual Image Processor) Dual-Eye `384 × 224` Stereoscopic Renderer

- **32-World Dual-Eye Compositor (`simd128` accelerated)**:
  - Renders Left-Eye and Right-Eye `384 × 224` 2bpp double-buffered framebuffers (`L0`/`L1`, `R0`/`R1`) with exact hardware **Parallax (`MP` / `JP`)** horizontal offsets per world and per sprite for true stereoscopic depth.
  - **All 4 World Types**:
    - **Normal BG**: Multi-BGMap scrolling layers (`512×512` tilemaps).
    - **H-Bias BG**: Per-scanline horizontal parallax/skew offsets from Parameter RAM.
    - **Affine BG**: Per-scanline arbitrary rotation, scaling, and shearing via Parameter Table (3D floors, zooming sprites, perspective walls).
    - **OBJ**: 4 sprite groups addressing up to `1024` `8×8` sprites with per-sprite parallax, H/V flip, and clipping.
  - **Direct CPU Framebuffer Drawing & Brightness Timing**: Seamlessly supports titles writing wireframes/filled polygons directly into VIP framebuffers via V810 FPU + Bitstring ops, plus programmable `BRT1`/`BRT2`/`BRT3` brightness levels, VIP **Column-Table** intensity modulation, and exact `GAMESTART`/`FRAMESTART`/`XPEND`/`SBHIT` VIP interrupts.
- **Configurable Stereoscopic Presentation Modes**:
  1. **2D Monochrome Red** (authentic LED tint) or **2D Grayscale / High-Contrast** (single-eye comfort view).
  2. **Red / Cyan Anaglyph 3D** (passive 3D glasses on standard displays, with customizable L/R eye tint presets & anti-ghosting balance).
  3. **Side-by-Side (SBS) 3D** (`768 × 224` full dual-eye frame for VR headsets / 3D displays).

---

## 3. VSU 6-Channel Stereo Audio, `.vb` Loader & Battery SRAM Persistence

- **VSU (Virtual Sound Unit)**:
  - **5 Wavetable Channels** (`32 × 6-bit` programmable waveforms across 5 shared Wave RAM slots, independent L/R 4-bit stereo panning, envelope generator with auto-reload/repeat): **Channel 5** adds hardware **Frequency Sweep & 32-byte Modulation Table**.
  - **Channel 6**: Selectable **8-tap LFSR Noise** generator with stereo envelope.
  - Mixed natively into `crates/core/runtime`'s **16-tap+ SIMD windowed-Sinc 48 kHz DRC resampler** (cleanly adapting `50.27 Hz` native pacing to host `48 kHz`).
- **Cartridge Media & OPFS Persistence**:
  - `.vb` cartridge loader (up to `16 MiB` ROM via `BlockStorage`) with battery-backed **SRAM** (`8 KiB` – `64 KiB` at `$06000000`) persisted automatically to OPFS (2s debounced flush + `BroadcastChannel` multi-tab lock guard).

---

## 4. Dual D-Pad Inputs, Rewind, Cheats & TUI

- **Inputs (128B `InputFrame`)**: Maps the Virtual Boy controller's **Dual D-Pads (`L-Pad` + `R-Pad`)**, **`A`**, **`B`**, **`L`**, **`R`**, **`Start`**, and **`Select`** cleanly onto 128B `InputFrame` digital buttons (plus optional modern gamepad Right Analog Stick → `R-Pad` binding) and responsive neutral MIT SVG touch overlay.
- **Rewind, Movie & Cheats**: 1-frame stride Dirty-Page XOR+`lz4` Rewind (`< 0.15 ms/frame`), `WMOV` v2 movies, zero-overhead Raw RAM cheats.
- **TUI / `DebugInspector`**: V810 GPR/PSW/FPU register & disassembly views, VIP 32-World/BGMap/OBJ/Param & Left/Right eye framebuffer inspector, VSU 6-ch wavetable/sweep/noise monitor, breakpoints.

---

## 5. Strict Phase 18 Verification & Exit Criteria (`sys-vb`)

1. **Tier 1 (CPU / VIP / VSU)**: **`cpu-v810`** RISC ISA, Bitstring, IEEE-754 FPU, Nintendo extended ops, and cache/IRQ unit suites 100% pass; VIP world/affine/column-table and VSU 6-ch unit tests pass.
2. **Tier 2 (Manifest-Fetched Open Test Suites)**: Open Virtual Boy homebrew (`libgccvb` / open test suites) verifying V810 CPU/FPU/bitstring ops, VIP Normal/H-Bias/Affine/OBJ worlds, direct framebuffer drawing, dual-eye parallax, VSU sweep/modulation/noise, and SRAM pass in CLI CI.
3. **Tier 3 (Determinism & Oracle)**: Bit-exact dual-eye VIP buffers, composited output (2D Red/Grayscale, Red/Cyan Anaglyph 3D, Side-by-Side 3D), audio, SaveState split-run, Rewind round-trip, and CLI↔WASM parity verified; `wasmulator compare` passes local oracle checks.
4. **Performance**: Web Worker **≤ 3.0 ms**, CLI **≥ 15× realtime**, gzipped `wasmulator-vb.wasm` **≤ 400 KiB**, SaveState ≤ 5 ms, compliance/SBOM green.
5. **Functional-Category Local QA Checklist** *(local developer verification; zero commercial titles/hashes committed)*:
   - **Multi-Layer Stereoscopic Platformer (Affine + H-Bias + OBJ Worlds)**: Distinct foreground/background depth planes verified across 2D Red/Grayscale, Red/Cyan Anaglyph 3D, and Side-by-Side 3D presentation modes.
   - **Software 3D Wireframe/Polygon Action (V810 FPU & Bitstring Ops)**: Heavy direct-framebuffer drawing with Dual D-Pad (`L-Pad` + `R-Pad`) control at full `50.27 Hz` within ≤ 3.0 ms.
   - **VSU Sweep/Modulation Audio & Column-Table Shading**: Multi-channel stereo soundtrack with clean Channel 5 sweep/modulation and smooth `BRT1`–`BRT3` brightness transitions.
   - **Battery SRAM OPFS Persistence & Rewind**: Verified save/reload across browser restarts and smooth 1-frame Dirty-Page Rewind.
