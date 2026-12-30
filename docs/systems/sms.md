# System Specification: Sega Master System / Game Gear (`crates/systems/sys-sms`)

- **Target Phase**: Phase 11 (Post-v1 Expansion — Strict Single Phase Gate; Shipped as an **Independent `.wasm` Module** Alongside [`sys-md`](md.md))
- **Reserved `SystemId`**: `12` (`"sms"`)
- **WASM Artifact**: `wasmulator-sms.wasm` (`wasm32-unknown-unknown + simd128`, gzipped budget **≤ 300 KiB**)
- **Web Frame Budget**: **≤ 2.0 ms** (hard ceiling 5.0 ms; CLI native ≥ 25× realtime / ≥ 1500 FPS)
- **Determinism Class**: 2D Bit-Exact Determinism (pixels, 48 kHz audio, and SaveState bytes bit-identical across CLI & WASM)
- **Native Frame Rate**: NTSC `59.9227 Hz` (SMS/GG) / PAL `49.7015 Hz` (SMS PAL)
- **Display & Calibration**:
  - **Master System**: `256 × 192` (`256 × 224` / `256 × 240` Mode 4 extended heights on SMS2), `4:3` DAR
  - **Game Gear**: `160 × 144` centered viewport with 12-bit RGB (`4096` colors), optional LCD dot-grid & Game Gear LCD color/persistence calibration
- **BIOS / Firmware**: Direct cartridge boot (no BIOS required) + optional local **BYO BIOS (`sms-bios`, `gg-bios`)** (**zero proprietary BIOS bytes in Git**)

---

## 1. 100% Reused Tier 1 Silicon

`sys-sms` validates maximum Tier 1 crate leverage with zero new CPU or sound crates required beyond Phase 11's shared `sound-sn76489`:

- **CPU**: Reuses **`crates/chips/cpu-z80`** (Phase 2) @ `3.579545 MHz` (NTSC) / `3.546893 MHz` (PAL), `8 KiB` Work RAM.
- **PSG Audio**: Reuses **`crates/chips/sound-sn76489`** (Phase 11, stereo GG panning registers `$06` supported).
- **FM Audio (Japanese SMS / Mark III FM Sound Unit)**: Reuses **`crates/chips/sound-opll`** (Phase 1/2 YM2413) on I/O ports `$F0`/`$F1`/`$F2` (configurable Auto / Force On / Off profile).
- **Audio Output**: Mixed natively into `crates/core/runtime`'s **16-tap+ SIMD windowed-Sinc 48 kHz DRC resampler**.

---

## 2. Sega VDP (Mode 4 + Legacy TMS9918A Compatibility)

- **Scanline / Mid-Line Catch-Up VDP**:
  - **Mode 4** (SMS/GG primary): 4bpp tiles, H/V scroll with top-2-row/right-8-column scroll lock, per-tile H/V flip & priority, 64 sprites (8/scanline with optional no-limit toggle), line-interrupt (`HINT`) counter, left-column blanking mask.
  - **Legacy TMS9918A Modes (SG-1000 / Mark III)**: Shares exact TMS9918A visual lineage with Phase 2 `sys-msx`.
  - **Color Palettes**: 6-bit RGB (`64` colors, 32-byte CRAM) on SMS; 12-bit RGB (`4096` colors, 64-byte latched CRAM) on Game Gear.

---

## 3. Cartridge Mappers, Profiles & Persistence

- **Profiles**: `SmsNtsc`, `SmsPal`, `SmsJapanFm`, `GameGear`, `Sg1000` (auto-detected from `.sms`/`.gg`/`.sg` extension and TMR SEGA header).
- **Mappers**: Standard **Sega** (`$FFFC`–`$FFFF` + battery SRAM up to 32 KiB), **Codemasters** (`$0000`/`$4000`/`$8000` + Ernie Els Golf RAM), **Korean** (`$A000`, MSX-style 8 KiB, Janggun, Nemesis), **4Pak All Action**, and **93C46 EEPROM** (Game Gear).
- **Persistence**: Battery SRAM/EEPROM persisted automatically to OPFS (2s debounced flush + `BroadcastChannel` multi-tab lock guard).

---

## 4. Inputs, Rewind, Cheats & TUI

- **Inputs (128B `InputFrame`)**: `2P` Gamepad on SMS (`D-Pad`, `1`, `2`, `Pause` NMI button), `1P` on Game Gear (`D-Pad`, `1`, `2`, `Start`) + responsive neutral MIT SVG virtual touch overlay.
- **Rewind, Movie & Cheats**: 1-frame stride Dirty-Page XOR+`lz4` Rewind (`< 0.10 ms/frame`), `WMOV` v2 movies, zero-overhead Raw RAM, Game Genie (CoW ROM patch), and Pro Action Replay cheats.
- **TUI / `DebugInspector`**: Z80 register/disassembly view, Mode 4 VRAM/tilemap/SAT/CRAM inspector, PSG/YM2413 audio monitor, breakpoints.

---

## 5. Strict Phase 11 Verification & Exit Criteria (`sys-sms`)

1. **Tier 1 (Shared Silicon)**: `cpu-z80`, `sound-sn76489`, and `sound-opll` regressions 100% green.
2. **Tier 2 (Manifest-Fetched Open Test Suites)**: Open SMS/GG VDP Mode 4, `HINT`, sprite collision/overflow, YM2413 FM, Game Gear 12-bit CRAM, and mapper test ROMs pass in CLI CI.
3. **Tier 3 (Determinism & Oracle)**: Bit-exact 2D pixel, audio, SaveState split-run, Rewind round-trip, and CLI↔WASM parity verified; `wasmulator compare` passes local oracle checks.
4. **Performance**: Web Worker **≤ 2.0 ms**, CLI **≥ 25× realtime**, gzipped `wasmulator-sms.wasm` **≤ 300 KiB**, SaveState ≤ 2 ms, compliance/SBOM green.
5. **Functional-Category Local QA Checklist** *(local developer verification; zero commercial titles/hashes committed)*:
   - **SMS Mode 4 + YM2413 FM Sound Unit**: RPG/action title driving dual PSG + YM2413 FM audio and battery SRAM OPFS persistence.
   - **SMS Line-Interrupt & Extended 224-Line Mode**: Smooth parallax scrolling with zero top-row/left-column scroll artifacts.
   - **Game Gear 12-Bit Color & Stereo PSG**: Proper `160×144` crop, stereo panning, and LCD calibration toggle.
   - **Codemasters / Korean Mapper Title**: Auto-detected non-Sega mapper booting cleanly without manual flags.
