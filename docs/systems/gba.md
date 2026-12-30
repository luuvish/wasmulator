# System Specification: GBA (`crates/systems/sys-gba`)

- **Target Phase**: Phase 6 (Post-v1 Expansion — Strict Single Phase Gate; Immediate `cpu-arm` Reuse)
- **Reserved `SystemId`**: `6` (`"gba"`)
- **WASM Artifact**: `wasmulator-gba.wasm` (`wasm32-unknown-unknown + simd128`, gzipped budget **≤ 400 KiB**)
- **Web Frame Budget**: **≤ 3.0 ms** (hard ceiling 6.0 ms; CLI native ≥ 15× realtime / ≥ 900 FPS)
- **Determinism Class**: 2D Bit-Exact Determinism (pixels, 48 kHz audio, and SaveState bytes bit-identical across CLI & WASM)
- **Native Frame Rate**: `16777216 / 280896 ≈ 59.7275 Hz`
- **Display & Calibration**: Single display `240 × 160` (`3:2`, `1:1` PAR); LCD color/gamma correction toggle and optional LCD dot-grid post shader
- **BIOS / Firmware**: **Clean-Room HLE BIOS default** + optional local **BYO BIOS (`gba-bios`, 16 KiB)** (**zero proprietary BIOS bytes in Git**)

---

## 1. CPU & Memory Architecture (Reuses `crates/chips/cpu-arm`)

- **Shared `cpu-arm` Core**: Reuses the 100%-verified **ARM7TDMI (ARMv4T)** implementation from Phase 4 at `16.777216 MHz` (ARM + Thumb instruction sets, exact open-bus & waitstate timing via `WAITCNT` sequential/non-sequential tables and Game Pak prefetch buffer).
- **Memory & Bus**:
  - `16 KiB` BIOS (HLE trap vector / optional BYO BIOS with exact protected read-latch behavior), `256 KiB` EWRAM (16-bit bus), `32 KiB` IWRAM (32-bit zero-wait), `96 KiB` VRAM, `1 KiB` Palette RAM, `1 KiB` OAM, up to `32 MiB` ROM (`≤ 64 MiB` in-memory `BlockStorage`).
  - 4 KiB Fastmem page table with branchless Dirty-Page write-watch bits for O(dirty) Rewind and `DecodedBlockCache` invalidation.
- **DMA & Timers**:
  - 4 DMA channels (`DMA0`–`DMA3`) with immediate, VBlank, HBlank, and Direct Sound FIFO special triggers plus video-capture DMA3.
  - 4 cascading 16-bit timers (`TM0`–`TM3`) with prescalers and Direct Sound FIFO overflow clocking.

---

## 2. Scanline 2D PPU (`240 × 160`)

- **Shared NDS 2D Lineage**: Scanline/catch-up renderer supporting all 6 background modes:
  - **Modes 0–2**: Text (4bpp/8bpp) & Affine (rotation/scaling) tile backgrounds with mosaic, priority sorting, and wrapping.
  - **Modes 3–5**: Direct 15-bit bitmap, 8-bit paletted double-buffered bitmap, and 160×128 15-bit double-buffered bitmap.
- **Sprites (OBJ) & Effects**:
  - 128 OAM entries (regular & affine with double-size flag, 1D/2D VRAM mapping, semi-transparent & OBJ window modes).
  - Dual rectangular windows (`WIN0`/`WIN1`), OBJ window, alpha blending, brightness increase/decrease, and mid-scanline HBlank DMA (`HDMA`-style) register catch-up.
- **Calibration**: Authentic GBA reflective LCD color-correction curve toggle (linear-light gamma matrix) alongside raw RGB555 output.

---

## 3. Audio, Save Auto-Detection & Clean-Room HLE BIOS

- **Audio**:
  - 4 DMG legacy PSG channels (2 pulse with sweep, 1 wave with 32/64-sample dual banks, 1 LFSR noise) + **Dual 8-bit Signed Direct Sound FIFOs (`DMA Sound A/B`)** fed by Timers 0/1.
  - Mixed natively into `crates/core/runtime`'s **16-tap+ SIMD windowed-Sinc 48 kHz DRC resampler**.
- **Cartridge Save & RTC Persistence**:
  - Auto-detection of **SRAM (32 KiB)**, **EEPROM (512 B / 8 KiB)**, **Flash 64 KiB / 128 KiB** (Macronix/Sanyo/SST/Panasonic command sets), and **GPIO Seiko S-3511A RTC**; persisted automatically to OPFS (2s debounced flush + `BroadcastChannel` multi-tab lock guard).
  - Clean architecture seam preserved for the separate **Platform v2 Track** NDS Slot-2 GBA cartridge linkage.
- **Clean-Room HLE BIOS**:
  - Implements documented SWI entry points (`SoftReset`, `RegisterRamReset`, `Halt`, `IntrWait`, `VBlankIntrWait`, `Div`/`DivArm`, `Sqrt`, `ArcTan`/`ArcTan2`, `CpuSet`, `CpuFastSet`, `BgAffineSet`, `ObjAffineSet`, `BitUnPack`, `LZ77UnComp*`, `HuffUnComp`, `RLUnComp`, `Diff*UnFilter`, `MidiKey2Freq`, `SoundDriver*` HLE) purely from public ABI/math specs.

---

## 4. Inputs, Rewind, Cheats & TUI

- **Inputs**: `1P` Gamepad via 128B `InputFrame` (`D-Pad`, `A`, `B`, `L`, `R`, `Start`, `Select`) + responsive neutral MIT SVG virtual touch overlay. (Optional tilt/solar sensor hooks reserved cleanly.)
- **Rewind, Movie & Cheats**: 1-frame stride Dirty-Page XOR+`lz4` Rewind (`< 0.15 ms/frame`), `WMOV` v2 deterministic movies, zero-overhead Raw RAM & GameShark/Action Replay (v1/v3) cheats.
- **TUI / `DebugInspector`**: ARM7TDMI ARM/Thumb register & disassembly view, VRAM tile/map/OAM/palette viewer, DMA/Timer telemetry, breakpoints & ARM32 GDB-stub.

---

## 5. Strict Phase 6 Verification & Exit Criteria

1. **Tier 1 (CPU)**: `cpu-arm` ARMv4T `SingleStepTests` regression stays 100% green; GBA waitstate/prefetch/DMA/timer unit tests pass.
2. **Tier 2 (Manifest-Fetched Open Test Suites)**: `jsmolka/gba-tests` (ARM/Thumb/Memory/BIOS/Save) plus open GBA PPU, affine/window/blend, Direct Sound FIFO, and RTC test ROMs pass in CLI CI.
3. **Tier 3 (Determinism & Oracle)**: Bit-exact 2D pixel, audio, SaveState split-run, Rewind round-trip, and CLI↔WASM parity verified; `wasmulator compare` passes local oracle checks.
4. **Performance**: Web Worker **≤ 3.0 ms**, CLI **≥ 15× realtime**, gzipped `wasmulator-gba.wasm` **≤ 400 KiB**, SaveState ≤ 5 ms, compliance/SBOM green.
5. **Functional-Category Local QA Checklist** *(local developer verification; zero commercial titles/hashes committed)*:
   - **Mode 0–2 Affine & HBlank DMA Effects**: Fast-scrolling action/racing title with affine road/backgrounds, alpha blending, and mid-frame window effects.
   - **Direct Sound FIFO + PSG Multi-Track Audio**: Heavy multi-voice software-mixed soundtrack with zero pops, drift, or underruns.
   - **Flash-128K + RTC Persistence**: Save/reload cycle with active real-time clock progression persisted across OPFS reloads.
   - **Clean-Room HLE BIOS vs BYO BIOS Parity**: Complex SWI decompression/affine math title booting cleanly under both HLE BIOS and optional local BYO BIOS.
