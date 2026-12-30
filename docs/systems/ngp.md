# System Specification: SNK Neo Geo Pocket / Color (`crates/systems/sys-ngp`)

- **Target Phase**: Phase 18 (Post-v1 Expansion Wave 2 — Strict Single Phase Gate; 16/32-Bit Cult Handheld Wave Alongside [`sys-ws`](ws.md) & [`sys-vb`](vb.md))
- **Reserved `SystemId`**: `21` (`"ngp"`)
- **WASM Artifact**: `wasmulator-ngp.wasm` (`wasm32-unknown-unknown + simd128`, gzipped budget **≤ 400 KiB**)
- **Web Frame Budget**: **≤ 3.0 ms** (hard ceiling 6.0 ms; CLI native ≥ 20× realtime / ≥ 1200 FPS)
- **Determinism Class**: 2D Bit-Exact Determinism (pixels, 48 kHz audio, and SaveState bytes bit-identical across CLI & WASM)
- **Native Frame Rate**: `6144000 / (515 * 199) ≈ 59.9502 Hz`
- **Display & Calibration**: Single display `160 × 152` (`20:19`, `1:1` PAR); Mono 8-shade palettes (K1GE) & Color 12-bit RGB (`4096` colors, K2GE) with reflective **LCD color-correction toggle** and optional LCD dot-grid post shader
- **BIOS / Firmware**: **Clean-Room HLE BIOS default** (documented System Vector Table, flash write/erase, RTC & clean-room bitmap font) + optional local **BYO BIOS (`ngp-bios`, 64 KiB)** (**zero proprietary BIOS bytes in Git**)

---

## 1. New CPU (`crates/chips/cpu-tlcs900h`) + Reused `cpu-z80` & `sound-sn76489` (T6W28)

- **New Tier 1 CPU Crate (`crates/chips/cpu-tlcs900h`)**: `#![no_std]`, `#![forbid(unsafe_code)]`, zero `dyn` in hot loops.
  - **Toshiba TLCS-900H (TMP95C061) @ `6.144 MHz`** (with programmable clock gear `/1`, `/2`, `/4`, `/8`, `/16`): Complete 16/32-bit register architecture (`XWA0`–`XWA3`, `XBC`, `XDE`, `XHL`, 4 selectable register banks via `RFP`, `XIX`/`XIY`/`XIZ`/`XSP`), 24-bit linear bus (`16 MiB`), full prefix/indirect addressing modes, `MUL`/`DIV`/`MULA`/`MINC`/`MDEC`, **4-channel MicroDMA** (memory/I/O transfers triggered by timers, HBlank, or VBlank), 4 × 8-bit & 2 × 16-bit timers, watchdog, and prioritized interrupt controller.
  - `12 KiB` Main RAM + `4 KiB` Shared Sound RAM backed by 4 KiB Fastmem page tables with Dirty-Page write-watch bits.
- **Reused Sound CPU (`crates/chips/cpu-z80`, Phase 2)**: Zilog Z80A @ `3.072 MHz` executing out of `4 KiB` shared RAM (`$7000`–`$7FFF` on TLCS-900H bus) with TLCS-900H↔Z80 command latch, IRQ, and NMI synchronization.
- **Reused Audio (`crates/chips/sound-sn76489`, Phase 11 — T6W28 Stereo Variant) + Dual 8-Bit DACs**:
  - Extends `sound-sn76489` with the Toshiba **T6W28 dual-PSG stereo variant** (3 tone channels on Left port, noise channel on Right port, independent L/R channel attenuation) plus **dual 8-bit stereo PCM DACs** (`$A2`/`$A3`, CPU or MicroDMA driven).
  - Mixed natively into `crates/core/runtime`'s **16-tap+ SIMD windowed-Sinc 48 kHz DRC resampler**.

---

## 2. K1GE (Monochrome) & K2GE (Color) Scanline PPU (`160 × 152`)

- **Scanline / Mid-Line Catch-Up Renderer**:
  - **2 Scrollable Tile Planes (`Plane 1` & `Plane 2`)**: `32×32` (`256×256` virtual) tilemaps with independent X/Y scroll, per-tile H/V flip, palette selection, and dynamic Plane 1 ↔ Plane 2 priority toggle.
  - **64 Hardware Sprites** (`8×8` tiles, hardware relative coordinate chaining for composite characters, 2-bit plane priority, H/V flip, per-sprite palette).
  - **Windowing & Raster Splits**: Rectangular inside/outside clipping window (`WBA`/`WSI`) with outside-window border color, raster line counter, and HBlank MicroDMA support for smooth mid-frame parallax and palette splits.
  - **K1GE & K2GE Color Pipelines**: Monochrome 8-shade K1GE mode (plus NGPC compatibility palettes for `.ngp` titles) and full K2GE 12-bit RGB444 (`4096` colors across 16 Sprite + 16 Plane 1 + 16 Plane 2 4-color palettes + BG color) with optional reflective **LCD color-correction** toggle.

---

## 3. Toshiba/AMD Flash Cartridge Saves, `.ngp`/`.ngc` Loader & Clean-Room HLE BIOS

- **Flash Cartridge Persistence (`.ngp` / `.ngc`)**:
  - Supports cartridge ROMs up to `4 MiB` across `CS0` (`2 MiB`) and `CS1` (`2 MiB`) over synchronous `BlockStorage`.
  - Clean-room state machines for **Toshiba (`TC58FVB*`) and AMD (`AM29F*`) Flash save commands** (Auto-Select ID, Byte Program, Sector/Block Erase, Protect Status). Modified flash blocks persist cleanly as sparse diffs in OPFS (2s debounced flush + `BroadcastChannel` multi-tab lock guard) without duplicating the full ROM.
- **Clean-Room HLE BIOS Default + Optional BYO BIOS (`ngp-bios`)**:
  - Implements documented SNK System Vector Table entry points (`VECT_SHUTDOWN`, `VECT_CLOCKGEARSET`, `VECT_RTCGET`, `VECT_INTLVSET`, `VECT_SYSFONTSET` with an original permissive 8×8 bitmap font, `VECT_FLASHWRITE`, `VECT_FLASHERS`, `VECT_FLASHALLERS`, `VECT_ALARMSET`, and local loopback `VECT_COM*` serial stubs) plus RTC and language/sub-battery registers cleanly from public specs.
  - Optional local **BYO BIOS (`ngp-bios`)** seamlessly overrides HLE when mounted.

---

## 4. Inputs, Rewind, Cheats & TUI

- **Inputs (128B `InputFrame`)**: `1P` Handheld Controls (8-way thumbstick `D-Pad`, `A`, `B`, `Option`) with clean loopback seam for future Platform v2 link-cable multiplayer + responsive neutral MIT SVG virtual touch overlay.
- **Rewind, Movie & Cheats**: 1-frame stride Dirty-Page XOR+`lz4` Rewind (`< 0.15 ms/frame`), `WMOV` v2 movies, zero-overhead Raw RAM cheats.
- **TUI / `DebugInspector`**: Dual CPU (`cpu-tlcs900h` + `cpu-z80`) register/bank/disassembly views, K1GE/K2GE Plane 1/2/Sprite/Window/Palette viewer, T6W28 + Dual DAC audio telemetry, Flash command/sector monitor, breakpoints.

---

## 5. Strict Phase 18 Verification & Exit Criteria (`sys-ngp`)

1. **Tier 1 (CPUs & Audio/Flash)**: **`cpu-tlcs900h`** ISA, register-bank, MicroDMA, timer, and interrupt unit suites 100% pass; `cpu-z80`, `sound-sn76489` (T6W28 stereo mode), and Toshiba/AMD Flash command unit tests pass.
2. **Tier 2 (Manifest-Fetched Open Test Suites)**: Open Neo Geo Pocket / Color homebrew test ROMs verifying TLCS-900H ops, K1GE/K2GE planes/sprites/window/HBlank MicroDMA, T6W28 + Dual DAC audio, Flash save/erase, and HLE BIOS vectors pass in CLI CI.
3. **Tier 3 (Determinism & Oracle)**: Bit-exact 2D pixel, audio, SaveState split-run, Rewind round-trip, and CLI↔WASM parity verified; `wasmulator compare` passes local oracle checks.
4. **Performance**: Web Worker **≤ 3.0 ms**, CLI **≥ 20× realtime**, gzipped `wasmulator-ngp.wasm` **≤ 400 KiB**, SaveState ≤ 5 ms, compliance/SBOM green.
5. **Functional-Category Local QA Checklist** *(local developer verification; zero commercial titles/hashes committed)*:
   - **2D Fighting Action (Chained Sprites & HBlank Parallax)**: Responsive 60fps controls, 64 chained sprites, HBlank MicroDMA parallax strips, and synchronized Z80 T6W28 + Dual DAC audio.
   - **Color RPG / Strategy with Flash Save & RTC**: Verified Toshiba/AMD Flash sector erase & byte writes persisting cleanly via sparse OPFS diff across browser restarts plus live RTC queries.
   - **Monochrome `.ngp` & Color `.ngc` Compatibility**: Verified K1GE monochrome palettes alongside K2GE 4096-color LCD color correction.
   - **Clean-Room HLE BIOS vs Optional BYO BIOS**: Verified system font (`VECT_SYSFONTSET`), language config, and Flash syscalls cleanly under both modes.
