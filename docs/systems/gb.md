# System Specification: GB / GBC (`crates/systems/sys-gb`)

- **Target Phase**: Phase 7 (Post-v1 Expansion — Strict Single Phase Gate; Complete 8/32-Bit Portable Lineage)
- **Reserved `SystemId`**: `7` (`"gb"`)
- **WASM Artifact**: `wasmulator-gb.wasm` (`wasm32-unknown-unknown + simd128`, gzipped budget **≤ 300 KiB**)
- **Web Frame Budget**: **≤ 2.0 ms** (hard ceiling 5.0 ms; CLI native ≥ 30× realtime / ≥ 1800 FPS)
- **Determinism Class**: 2D Bit-Exact Determinism (pixels, 48 kHz audio, and SaveState bytes bit-identical across CLI & WASM)
- **Native Frame Rate**: `4194304 / 70224 ≈ 59.7275 Hz`
- **Display & Calibration**: Single display `160 × 144` (`10:9`, `1:1` PAR); selectable DMG 4-shade palettes (Classic Olive / Pocket Gray / Custom), CGB LCD color-correction toggle, optional LCD dot-grid post shader
- **BIOS / Firmware**: **Clean-Room Instant Fast-Boot default** (exact post-boot register/HRAM/VRAM state per DMG/CGB hardware model) + optional local **BYO Boot ROM slots (`gb-boot` 256 B, `gbc-boot` 2304 B)** (**zero proprietary ROM bytes in Git**)

---

## 1. Clean-Room CPU Core (`crates/chips/cpu-sm83`)

- **Dedicated Tier 1 Chip Crate (`crates/chips/cpu-sm83`)**: `#![no_std]`, `#![forbid(unsafe_code)]`, zero `dyn` in hot loops.
- **Exact M-Cycle Timing (4 T-cycles/M-cycle)**:
  - Models every memory read/write/internal M-cycle at `4.194304 MHz` (DMG) and `8.388608 MHz` (CGB double-speed via `KEY1`/`STOP`).
  - Handles `HALT` bug, `EI` 1-instruction delay, `DAA` edge cases, `STOP` speed switch, and interrupt dispatch latency (5 M-cycles).
- **Hardware Profiles**: `Dmg` (original monochrome), `Cgb` (Color, with DMG compatibility palette auto-selection), and `Auto` (header byte `$0143` CGB flag detection).

---

## 2. Scanline / Mid-Line Catch-Up PPU (`160 × 144`)

- **Accurate Mode Timing**: OAM Scan (Mode 2), Pixel Transfer (Mode 3, variable length for SCX/window/OBJ penalties), HBlank (Mode 0), and VBlank (Mode 1), with exact `STAT` IRQ blocking behavior.
- **DMG & CGB Features**:
  - BG, Window (with internal window line counter), 40 OAM sprites (10/scanline limit, DMG X-priority vs CGB OAM-index priority).
  - CGB VRAM Bank 0/1, BG tile attributes (flip/palette/VRAM bank/BG-to-OAM priority), 8 BG + 8 OBJ RGB555 color palettes, HDMA (General-Purpose & HBlank DMA), and CGB LCD color-correction matrix toggle.
  - Clean architectural hook preserved for the separate **Platform v2 Track** SNES Super Game Boy (SGB) border/palette/command bridge.

---

## 3. Audio, Cartridge MBCs & Persistence

- **4-Channel APU**:
  - CH1 (Pulse + frequency sweep), CH2 (Pulse), CH3 (4-bit Wave RAM with DMG re-trigger/read quirks), CH4 (LFSR 7/15-bit Noise), Frame Sequencer @ 512 Hz, VIN/panning mixer, and high-pass DC-blocking filter → **16-tap+ SIMD windowed-Sinc 48 kHz DRC resampler**.
- **Cartridge Memory Bank Controllers (MBCs)**:
  - `ROM Only`, `MBC1` (including multicart `MBC1M`), `MBC2` (built-in 512×4-bit RAM), `MBC3` (+ latched RTC `MBC30` 64 KiB RAM), `MBC5` (with Rumble motor output wired to `FrameStats` haptic metadata!), `HuC1`, and `MMM01`.
  - Battery RAM and MBC3 RTC state persisted automatically to OPFS (2s debounced flush + `BroadcastChannel` multi-tab lock guard).

---

## 4. Inputs, Rewind, Cheats & TUI

- **Inputs**: `1P` Gamepad via 128B `InputFrame` (`D-Pad`, `A`, `B`, `Start`, `Select`) + `MBC5` Rumble haptic feedback + responsive neutral MIT SVG virtual touch overlay.
- **Rewind, Movie & Cheats**: 1-frame stride Dirty-Page XOR+`lz4` Rewind (`< 0.10 ms/frame`), `WMOV` v2 movies, zero-overhead Raw RAM, Game Genie (CoW ROM patch), and GameShark RAM cheats.
- **TUI / `DebugInspector`**: SM83 register/disassembly panel, tiledata/tilemap/OAM/palette inspector, MBC bank status, breakpoints & debugger stepping.

---

## 5. Strict Phase 7 Verification & Exit Criteria

1. **Tier 1 (CPU)**: `SingleStepTests/sm83` 100% pass (all opcodes + CB-prefixed instructions + exact per-M-cycle bus traces).
2. **Tier 2 (Manifest-Fetched Open Test Suites)**: Open Blargg (`cpu_instrs`, `instr_timing`, `mem_timing`, `halt_bug`, `dmg_sound`), Mooneye acceptance tests, SameSuite, and `dmg-acid2` / `cgb-acid2` PPU test ROMs pass in CLI CI.
3. **Tier 3 (Determinism & Oracle)**: Bit-exact 2D pixel, audio, SaveState split-run, Rewind round-trip, and CLI↔WASM parity verified; `wasmulator compare` passes local oracle checks.
4. **Performance**: Web Worker **≤ 2.0 ms**, CLI **≥ 30× realtime**, gzipped `wasmulator-gb.wasm` **≤ 300 KiB**, SaveState ≤ 2 ms, compliance/SBOM green.
5. **Functional-Category Local QA Checklist** *(local developer verification; zero commercial titles/hashes committed)*:
   - **Raster Mid-Line Effects & STAT IRQ**: Action/RPG title using mid-scanline `SCX`/`BGP` splits and window HUDs without flicker.
   - **CGB Double-Speed + HDMA + Color Calibration**: CGB-exclusive title exercising HBlank DMA animations and authentic LCD color correction.
   - **MBC3 RTC & MBC5 Rumble**: Persistent battery save + real-time clock progression and haptic rumble response.
   - **Optional BYO Boot ROM**: Clean boot animation and handoff when optional local DMG/CGB boot ROM is mounted.
