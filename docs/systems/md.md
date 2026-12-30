# System Specification: Sega Mega Drive / Genesis (`crates/systems/sys-md`)

- **Target Phase**: Phase 11 (Post-v1 Expansion — Strict Single Phase Gate; Battle-Tests `cpu-m68k` & Ships Alongside Independent [`sys-sms`](sms.md))
- **Reserved `SystemId`**: `11` (`"md"`)
- **WASM Artifact**: `wasmulator-md.wasm` (`wasm32-unknown-unknown + simd128`, gzipped budget **≤ 450 KiB**)
- **Web Frame Budget**: **≤ 4.0 ms** (hard ceiling 8.0 ms; CLI native ≥ 15× realtime / ≥ 900 FPS)
- **Determinism Class**: 2D Bit-Exact Determinism (pixels, 48 kHz audio, and SaveState bytes bit-identical across CLI & WASM)
- **Native Frame Rate**: NTSC `53693175 / (3420 * 262) ≈ 59.9227 Hz` / PAL `53203424 / (3420 * 313) ≈ 49.7015 Hz`
- **Display & Calibration**: `320 × 224` (H40) / `256 × 224` (H32) progressive or `×448` interlaced Mode 2 (`4:3` DAR, Bob/Weave deinterlacing, optional composite/dither blend toggle)
- **BIOS / Firmware**: Direct cartridge boot (no BIOS required; TMSS register stub handled cleanly)

---

## 1. New Shared Silicon (`crates/chips/cpu-m68k` & `crates/chips/sound-sn76489`)

1. **`crates/chips/cpu-m68k` (Motorola 68000 Core)** *(reused and extended to MC68030+FPU in Phase 12 X68000/X68030)*:
   - `#![no_std]`, `#![forbid(unsafe_code)]`, zero `dyn` in hot loops.
   - Full Motorola 68000 ISA @ `7.67045 MHz` (NTSC) / `7.60049 MHz` (PAL), exact 2-word instruction prefetch queue, address/bus error stack frames, supervisor/user modes, `TAS` bus-lock quirk on Mega Drive, and exact 7-level interrupt/auto-vector timing.
2. **`crates/chips/sound-sn76489` (TI SN76489 / Sega DCSG PSG)** *(reused by Phase 11 independent `sys-sms`)*:
   - `#![no_std]`, `#![forbid(unsafe_code)]`, 3 square wave tone channels + 1 white/periodic LFSR noise channel (with exact Sega 16-bit tapped feedback polynomial).
3. **Reused Silicon**:
   - **`crates/chips/cpu-z80`** (Phase 2) @ `3.579545 MHz` sound Sub-CPU with `8 KiB` Z80 RAM, 68k bus-request/reset handoff, and banked 32 KiB 68k-space access window.
   - **`crates/chips/sound-opn`** (Phase 10) in **YM2612 (OPN2)** mode: 6 FM channels (Ch3 special 4-frequency mode, Ch6 8-bit PCM DAC, CSM, hardware ladder-effect option).

---

## 2. Scanline / Mid-Line Catch-Up VDP & DMA

- **Yamaha YM7101 VDP**:
  - Two scrollable tile planes (`Plane A`, `Plane B`) + `Window` plane, H-scroll (full/cell/line) & V-scroll (full/2-cell), 80 sprites (20/scanline & 320px/scanline limits with optional no-limit toggle), 64-entry 9-bit CRAM (with 3-bit DAC nonlinearity curve), and **Shadow / Highlight** priority blending.
  - **Mid-Line Catch-Up & HV Counter**: Exact H-Interrupt (`HINT`) counter, mid-line CRAM writes (CRAM dots), and H40/H32 interlace Mode 2 (`320 × 448`).
  - **VDP DMA & 4-Entry FIFO**: 68k-to-VRAM/CRAM/VSRAM, VRAM Fill, and VRAM Copy DMA with accurate slot-bandwidth pacing and 68k bus freeze during 68k-to-VDP DMA.

---

## 3. Audio, Mappers & Cartridge Persistence

- **Audio**: `sound-opn` (YM2612 FM + DAC) + `sound-sn76489` (PSG) mixed into `crates/core/runtime`'s **16-tap+ SIMD windowed-Sinc 48 kHz DRC resampler**.
- **Cartridge Mappers & Special Hardware**:
  - Standard ROM up to 4 MiB, **SSF2** bank switching (up to 32 MiB), battery SRAM/FRAM, serial **EEPROM** (24C01/02/08/16/65 + Acclaim/EA/Codemasters variants), and **Sega Virtua Processor (SVP)** SSP1601 DSP clean-room core.
  - Battery saves persisted automatically to OPFS (2s debounced flush + `BroadcastChannel` multi-tab lock guard).
  - *(Note: Mega-CD and 32X add-on profiles remain on the separate Platform v2 Track.)*

---

## 4. Inputs, Rewind, Cheats & TUI

- **Inputs (128B `InputFrame`)**: Up to **4P** via Team Player / EA 4-Way Play multitap, 3-button and **6-button (`A/B/C/X/Y/Z/Mode/Start`)** pads + responsive neutral MIT SVG virtual touch controls.
- **Rewind, Movie & Cheats**: 1-frame stride Dirty-Page XOR+`lz4` Rewind (`< 0.15 ms/frame`), `WMOV` v2 movies, zero-overhead Raw RAM, Mega Drive **Game Genie** (CoW ROM patch), and Pro Action Replay cheats.
- **TUI / `DebugInspector`**: Dual CPU (`cpu-m68k` + `cpu-z80`) register/disassembly views, VDP plane/sprite/CRAM/DMA inspector, YM2612/PSG channel telemetry, breakpoints & M68k GDB-stub.

---

## 5. Strict Phase 11 Verification & Exit Criteria (`sys-md`)

1. **Tier 1 (CPUs & Audio)**: `SingleStepTests/m68000` 100% pass; `cpu-z80`, `sound-opn` (YM2612), and `sound-sn76489` unit suites pass.
2. **Tier 2 (Manifest-Fetched Open Test Suites)**: Open Mega Drive 68k/Z80/VDP/DMA/FIFO/HINT/Shadow-Highlight/YM2612/PSG/SVP test ROMs pass in CLI CI.
3. **Tier 3 (Determinism & Oracle)**: Bit-exact 2D pixel, audio, SaveState split-run, Rewind round-trip, and CLI↔WASM parity verified; `wasmulator compare` passes local oracle checks.
4. **Performance**: Web Worker **≤ 4.0 ms**, CLI **≥ 15× realtime**, gzipped `wasmulator-md.wasm` **≤ 450 KiB**, SaveState ≤ 10 ms, compliance/SBOM green.
5. **Functional-Category Local QA Checklist** *(local developer verification; zero commercial titles/hashes committed)*:
   - **High-Speed Line-Scroll & Water Palette Split**: Rapid 60fps horizontal scrolling with mid-frame `HINT` underwater CRAM/priority transitions.
   - **Shadow/Highlight & Heavy DMA Action**: Sprite-dense 2D action title exercising VDP DMA bandwidth, Shadow/Highlight, and Z80 PCM+FM mixing.
   - **6-Button Fighting & 4P Multitap**: Verified 6-button polling handshake and 4-player local input via 128B `InputFrame`.
   - **SVP / Large Bank-Switched Cartridge**: Verified SSF2 banking or SVP 3D raster coprocessor execution within ≤ 4.0 ms Web budget.
