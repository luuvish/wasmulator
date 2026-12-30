# System Specification: ColecoVision (`crates/systems/sys-coleco`)

- **Target Phase**: Phase 21 (Post-v1 Expansion Wave 2 — Strict Single Phase Gate; 100% Reused Classic 8-Bit Silicon Alongside [`sys-atari`](atari.md) & [`sys-lynx`](lynx.md))
- **Reserved `SystemId`**: `27` (`"coleco"`)
- **WASM Artifact**: `wasmulator-coleco.wasm` (`wasm32-unknown-unknown + simd128`, gzipped budget **≤ 300 KiB**)
- **Web Frame Budget**: **≤ 2.0 ms** (hard ceiling 5.0 ms; CLI native ≥ 30× realtime / ≥ 1800 FPS)
- **Determinism Class**: 2D Bit-Exact Determinism (pixels, 48 kHz audio, and SaveState bytes bit-identical across CLI & WASM)
- **Native Frame Rate**: NTSC `59.9227 Hz` / PAL `49.7015 Hz` (selectable per machine profile)
- **Display & Calibration**: Single display `256 × 192` (`4:3` DAR with optional NTSC overscan border), authentic TMS9918A 15-color + transparent composite palette
- **BIOS / Firmware**: **Clean-Room HLE BIOS default** (OS7 `$1F61`–`$1FFF` vector table + permissive 8×8 bitmap font) + optional local **BYO BIOS (`coleco-bios`, 8 KiB)** (**zero proprietary BIOS bytes in Git**)

> **Note on Sega SG-1000**: The hardware-sibling **Sega SG-1000** (same Z80 + TMS9918A + SN76489 silicon with Sega port mapping) is already supported natively via the `Sg1000` profile inside Phase 11's [`sys-sms`](sms.md).

---

## 1. 100% Reused Tier 1 Silicon (+ Optional Super Game Module)

`sys-coleco` requires **zero new Tier 1 CPU or audio chip crates**, demonstrating maximum crate reuse across Phases 2 and 11:

- **CPU (`crates/chips/cpu-z80`, Phase 2)**: Zilog Z80A @ `3.579545 MHz` (NTSC) / `3.546893 MHz` (PAL), `1 KiB` Base Work RAM (`$6000`–`$7FFF` mirrored), VDP VBlank wired directly to Z80 **NMI**, and standard I/O port decoding (`$80`–`$FF`).
- **Base PSG Audio (`crates/chips/sound-sn76489`, Phase 11)**: TI SN76489AN (`$E0`–`$FF`) 3 square tone channels + 1 periodic/white LFSR noise channel (authentic TI 15-bit tapped feedback polynomial).
- **Optional Super Game Module (SGM) Expansion Profile**:
  - Reuses Phase 2 **`crates/chips/sound-psg`** (**AY-3-8910** 3-channel tone/noise/envelope PSG on I/O ports `$50`/`$51`/`$52`) paired with **`32 KiB` expanded RAM** (switchable `$0000`–`$1FFF` RAM overlay + `$2000`–`$7FFF` linear RAM via ports `$53`/`$7F`), enabling SGM-enhanced homebrew and expanded arcade conversions out of the box.
- **Audio Output**: SN76489 + optional SGM AY-3-8910 mix natively into `crates/core/runtime`'s **16-tap+ SIMD windowed-Sinc 48 kHz DRC resampler**.

---

## 2. TMS9918A VDP (`256 × 192` — Shared Phase 2 / Phase 11 Lineage)

- **Scanline / Mid-Line Catch-Up TMS9918A VDP** (`16 KiB` VRAM, sharing exact visual lineage with Phase 2 [`sys-msx`](msx.md) MSX1 and Phase 11 [`sys-sms`](sms.md) `Sg1000`):
  - **All 4 Hardware Video Modes**: **Graphics I** (`256×192`, 32 color groups), **Graphics II** (`256×192`, per-row pattern & color banks), **Multicolor** (`64×48` 4×4 blocks), and **Text Mode** (`40×24`).
  - **32 Hardware Sprites**: `8×8` or `16×16` (1× or 2× magnified), exact 4-sprites-per-scanline hardware fifth-sprite flag & sprite collision latch (with optional no-sprite-limit toggle), and accurate VBlank NMI timing.

---

## 3. Cartridge Mappers (MegaCart & EEPROM), Clean-Room HLE OS7 BIOS & Persistence

- **Cartridge Media & Mappers (`.col`)**:
  - Standard `8 KiB` – `32 KiB` ROMs (`$8000`–`$FFFF`).
  - **MegaCart Bankswitching** (up to `512 KiB` / `1 MiB` via `$FFC0`–`$FFFF` 16 KiB upper-bank select with fixed lower 16 KiB bank) and bank-switched **serial EEPROM (`24C08` / `24C256`)** & SRAM PCBs.
  - **Persistence**: Cartridge EEPROM and SRAM saves persist automatically to OPFS (2s debounced flush + `BroadcastChannel` multi-tab lock guard).
- **Clean-Room HLE OS7 BIOS Default + Optional BYO BIOS (`coleco-bios`)**:
  - Clean-room HLE implementation of the documented ColecoVision OS7 BIOS vector table (`$1F61`–`$1FFF`: VDP init/fill/VRAM transfers, permissive original 8×8 uppercase/symbol font upload, sound table player, joystick/keypad poller, timer/RNG helpers, and `$AA55`/`$55AA` cartridge header boot handoff) allowing classic and homebrew `.col` cartridges to boot out of the box with zero proprietary BIOS bytes.
  - Optional local **BYO BIOS (`coleco-bios`)** seamlessly overrides HLE when mounted.

---

## 4. Inputs (2P Joystick + 12-Key Keypad), Rewind, Cheats & TUI

- **Inputs (128B `InputFrame`)**:
  - `2P` ColecoVision Controllers: **8-way Joystick**, **Left & Right Fire buttons**, and full **12-key Numeric Keypad (`0`–`9`, `*`, `#`)** mapped directly onto each player's 32-bit `pad_buttons` bitmask in the 128B `InputFrame` (plus optional Super Action 4-button & Roller/Spinner relative pointer binding) with responsive neutral MIT SVG touch controls + toggleable compact keypad drawer.
- **Rewind, Movie & Cheats**: 1-frame stride Dirty-Page XOR+`lz4` Rewind (`< 0.10 ms/frame`), `WMOV` v2 movies (full 2P joystick + 12-key keypad recording), zero-overhead Raw RAM cheats.
- **TUI / `DebugInspector`**: Z80 register/disassembly panel, TMS9918A VRAM/pattern/color/SAT inspector, SN76489 + SGM AY-3-8910 audio telemetry, MegaCart bank & EEPROM monitor, breakpoints.

---

## 5. Strict Phase 21 Verification & Exit Criteria (`sys-coleco`)

1. **Tier 1 (Shared Silicon)**: `cpu-z80`, `sound-sn76489`, and `sound-psg` (SGM AY-3-8910) regressions 100% green; MegaCart/EEPROM and HLE OS7 unit suites pass.
2. **Tier 2 (Manifest-Fetched Open Test Suites)**: Open ColecoVision homebrew & hardware test ROMs (TMS9918A Graphics I/II/Multicolor/Text, sprite collision/5th-sprite flag, SN76489, SGM 32 KiB RAM + AY-3-8910, MegaCart banking, 12-key keypad decoding, HLE OS7 vectors) pass in CLI CI.
3. **Tier 3 (Determinism & Oracle)**: Bit-exact 2D pixel, audio, SaveState split-run, Rewind round-trip, and CLI↔WASM parity verified; `wasmulator compare` passes local oracle checks.
4. **Performance**: Web Worker **≤ 2.0 ms**, CLI **≥ 30× realtime**, gzipped `wasmulator-coleco.wasm` **≤ 300 KiB**, SaveState ≤ 2 ms, compliance/SBOM green.
5. **Functional-Category Local QA Checklist** *(local developer verification; zero commercial titles/hashes committed)*:
   - **Classic Arcade Action (Graphics II + 32 Sprites + NMI Timing)**: Smooth 60fps gameplay exercising TMS9918A Graphics II patterns, sprite collision latches, and SN76489 sound effects.
   - **12-Key Numeric Keypad Selection & 2P Controls**: Verified game-mode/skill selection via `0`–`9`/`*`/`#` keypad inputs across both P1 and P2 via 128B `InputFrame`.
   - **Super Game Module (32 KiB RAM + AY-3-8910) & MegaCart Banking**: Verified expanded SGM homebrew driving dual SN76489 + AY-3-8910 audio, MegaCart bankswitching, and EEPROM OPFS persistence.
   - **Clean-Room HLE OS7 BIOS vs Optional BYO BIOS**: Verified standard cartridge boot, OS7 sound/VDP routines, and font rendering cleanly under both modes.
