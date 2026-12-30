# System Specification: Bandai WonderSwan / WonderSwan Color (`crates/systems/sys-ws`)

- **Target Phase**: Phase 18 (Post-v1 Expansion Wave 2 — Strict Single Phase Gate; 16/32-Bit Cult Handheld Wave Alongside [`sys-ngp`](ngp.md) & [`sys-vb`](vb.md))
- **Reserved `SystemId`**: `20` (`"ws"`)
- **WASM Artifact**: `wasmulator-ws.wasm` (`wasm32-unknown-unknown + simd128`, gzipped budget **≤ 350 KiB**)
- **Web Frame Budget**: **≤ 2.0 ms** (hard ceiling 5.0 ms; CLI native ≥ 25× realtime / ≥ 1885 FPS)
- **Determinism Class**: 2D Bit-Exact Determinism (pixels, 48 kHz audio, and SaveState bytes bit-identical across CLI & WASM)
- **Native Frame Rate**: `3072000 / (256 * 159) ≈ 75.4717 Hz` (programmable LCD scanline/refresh timing)
- **Display & Dynamic TATE Rotation**: `224 × 144` landscape (`14:9`, `1:1` PAR) with **dynamic Horizontal ↔ Vertical `90°` TATE screen rotation (`144 × 224`)**; Mono 8-shade grayscale palettes & WSC `4096`-color 12-bit RGB (optional reflective LCD color-correction & dot-grid post shader)
- **BIOS / Firmware**: **Clean-Room Direct Boot default** (exact post-boot V30MZ/PPU/internal-EEPROM state) + optional local **BYO Boot ROM (`ws-boot`, Mono 4 KiB / Color 8 KiB)** (**zero proprietary ROM bytes in Git**)

---

## 1. Reused x86 CPU Core (`crates/chips/cpu-x86` — NEC V30MZ @ `3.072 MHz`)

- **Shared `cpu-x86` Core (Phase 13)**: Reuses the `#![no_std]`, `#![forbid(unsafe_code)]` **NEC V30 / V30MZ** 16-bit core @ `3.072 MHz` (full 80186/V30 ISA including `PUSHA`/`POPA`, `BOUND`, `ENTER`/`LEAVE`, immediate shifts/multiplies, `INS`/`OUTS`, V30MZ tight cycle timing, and 20-bit segmented linear addressing).
- **SoC Memory, DMA & Timers**:
  - `16 KiB` Internal RAM (WonderSwan Mono) / `64 KiB` Internal RAM (WonderSwan Color / SwanCrystal) with 4 KiB Fastmem page table and Dirty-Page write-watch bits.
  - Internal serial EEPROM (`128 B` Mono / `2 KiB` Color — owner profile & boot flags), **General DMA (GDMA)** and **Sound DMA (SDMA)** on Color/SwanCrystal, programmable HBlank & VBlank countdown timers, 8-source prioritized IRQ controller, and serial port loopback stub.

---

## 2. Scanline PPU (`224 × 144` @ `75.47 Hz`) & Dynamic Horizontal ↔ Vertical TATE Rotation

- **Scanline / Mid-Line Catch-Up Renderer**:
  - **2 Scrollable Background Layers (`Screen 1` & `Screen 2`)**: `32×32` tilemaps (`256×256` virtual space) with independent X/Y scroll, per-tile H/V flip, palette selection, and 1024-tile bank selection (Color).
  - **128 Hardware Sprites** (`8×8` tiles, up to `32` sprites/scanline, per-sprite priority & clipping window).
  - **Windowing**: Independent rectangular inside/outside clipping windows for `Screen 2` and `Sprites`.
  - **Mono & Color Tile Modes**:
    - **WonderSwan Mono**: 2bpp planar tiles mapped through 16 4-color palettes → 8-shade LUT → 16-shade grayscale LCD (with optional LCD frame-persistence toggle for flicker-dithered Mono titles).
    - **WonderSwan Color / SwanCrystal**: **2bpp planar**, **4bpp planar**, and **4bpp packed-pixel** tile modes using 16 × 16-color palettes from 12-bit RGB444 (`4096` colors), with optional reflective TFT LCD color-correction curve toggle.
- **Dynamic Horizontal ↔ Vertical `90°` TATE Screen & Input Rotation**:
  - Auto-detects cartridge header orientation (`Horizontal` vs `Vertical`) and provides an instant **dynamic Horizontal ↔ Vertical `90°` toggle** (supporting hybrid titles that rotate orientation mid-gameplay!) that rotates both the `224 × 144` ↔ `144 × 224` display surface and the dual-D-pad (`X1–X4` / `Y1–Y4`) button mappings simultaneously.

---

## 3. 4-Ch Wavetable + Hyper Voice DMA Audio, Mappers & OPFS Persistence

- **Audio Subsystem**:
  - **4 Wavetable Channels** (`32 × 4-bit` samples per channel in Wave RAM, independent L/R 4-bit volume, 11-bit period): Channel 2 supports **direct PCM Voice mode**, Channel 3 supports **hardware frequency sweep**, and Channel 4 supports a **15-bit LFSR noise generator**.
  - **Hyper Voice Stereo DMA (WSC / SwanCrystal)**: Stereo 8/16-bit signed/unsigned PCM **Sound DMA (SDMA)** channel with hardware volume/shift control.
  - All audio channels mix natively into `crates/core/runtime`'s **16-tap+ SIMD windowed-Sinc 48 kHz DRC resampler** (smoothly adapting the native `75.47 Hz` rate to host `48 kHz` audio).
- **Cartridge Mappers & Persistence (`.ws` / `.wsc`)**:
  - **Bandai 2001** and **Bandai 2003** mappers supporting ROM bank switching (up to `64 MiB`), SRAM banking, external serial **EEPROM** (`93LCx6`, up to `2 KiB`), and **Seiko S-3511A RTC**.
  - Battery SRAM, internal/external EEPROM, and RTC state persist automatically to OPFS (2s debounced flush + `BroadcastChannel` multi-tab lock guard).
- **Clean-Room Direct Boot + Optional BYO Boot ROM (`ws-boot`)**: Boots `.ws`/`.wsc` cartridges cleanly with exact initial state, or boots optional local BYO Mono/Color boot ROM when mounted.

---

## 4. Dual-D-Pad (`X1–X4` / `Y1–Y4`) Inputs, Rewind, Cheats & TUI

- **Inputs (128B `InputFrame`)**: Maps WonderSwan's **dual 4-way D-Pads (`X1–X4` & `Y1–Y4`)**, **`A`**, **`B`**, and **`Start`** cleanly onto 128B `InputFrame` digital buttons with **automatic Horizontal ↔ Vertical `90°` TATE input rotation** + responsive neutral MIT SVG touch overlay that adapts dynamically to orientation.
- **Rewind, Movie & Cheats**: 1-frame stride Dirty-Page XOR+`lz4` Rewind (`< 0.10 ms/frame`), `WMOV` v2 movies, zero-overhead Raw RAM cheats.
- **TUI / `DebugInspector`**: NEC V30MZ register/segment/disassembly view, Screen 1/2/Sprite/Window/Wave-RAM inspector, Bandai 2001/2003 bank/RTC monitor, breakpoints & x86 GDB-stub.

---

## 5. Strict Phase 18 Verification & Exit Criteria (`sys-ws`)

1. **Tier 1 (CPU / DMA / Audio)**: `cpu-x86` V30/V30MZ unit suite 100% green; GDMA/SDMA, wavetable/noise/Hyper Voice audio, and Bandai 2001/2003/RTC tests pass.
2. **Tier 2 (Manifest-Fetched Open Test Suites)**: Open WonderSwan / WonderSwan Color homebrew (`Wonderful Toolchain` open test ROMs) verifying V30MZ ops, 2bpp/4bpp planar & packed modes, windows, 75.47 Hz timers, Hyper Voice DMA, and SRAM/EEPROM/RTC pass in CLI CI.
3. **Tier 3 (Determinism & Oracle)**: Bit-exact 2D pixel, audio, SaveState split-run, Rewind round-trip, and CLI↔WASM parity verified; `wasmulator compare` passes local oracle checks.
4. **Performance**: Web Worker **≤ 2.0 ms**, CLI **≥ 25× realtime**, gzipped `wasmulator-ws.wasm` **≤ 350 KiB**, SaveState ≤ 2 ms, compliance/SBOM green.
5. **Functional-Category Local QA Checklist** *(local developer verification; zero commercial titles/hashes committed)*:
   - **WonderSwan Color 4bpp Packed/Planar RPG**: Rich 4096-color scenes, Hyper Voice stereo DMA audio, and SRAM/EEPROM/RTC OPFS persistence across reloads.
   - **Dynamic Horizontal ↔ Vertical TATE Title**: Verified `90°` screen rotation and simultaneous `X1–X4`/`Y1–Y4` dual-D-pad input remapping both at boot and mid-session.
   - **Mono 8-Shade Action Title with Windowing & Raster Splits**: Smooth `75.47 Hz` pacing, LCD persistence/palette options, and accurate Screen 2/Sprite window clipping.
   - **Clean-Room Direct Boot vs Optional BYO Boot ROM**: Seamless boot and internal EEPROM owner-profile handoff under both modes.
