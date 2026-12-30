# System Specification: Capcom CPS-1 / CPS-2 (`crates/systems/sys-cps`)

- **Target Phase**: Phase 17 (Post-v1 Expansion Wave 2 — Strict Single Phase Gate; High-Density 16-Bit Arcade Silicon Reuse Alongside [`sys-neogeo`](neogeo.md))
- **Reserved `SystemId`**: `19` (`"cps"`)
- **WASM Artifact**: `wasmulator-cps.wasm` (`wasm32-unknown-unknown + simd128`, gzipped budget **≤ 500 KiB**)
- **Web Frame Budget**: **≤ 4.0 ms** (hard ceiling 8.0 ms; CLI native ≥ 15× realtime / ≥ 900 FPS)
- **Determinism Class**: 2D Bit-Exact Determinism (pixels, 48 kHz audio, and SaveState bytes bit-identical across CLI & WASM)
- **Native Frame Rate**: `59.6374 Hz` (CPS-1 / CPS-2 arcade raster timing)
- **Display & Rotation**: `384 × 224` native (`4:3` DAR landscape) with **optional `90°` / `270°` TATE vertical screen rotation (`224 × 384`, `3:4` DAR)** for vertical arcade shooters
- **BIOS / Firmware**: Direct arcade ROM execution (no BIOS required); **strictly unencrypted / decrypted ROM sets only — ZERO Kabuki / CPS-2 XOR encryption keys or proprietary QSound DSP ROMs in Git or BYO**

---

## 1. Reused Silicon (`cpu-m68k`, `cpu-z80`, `sound-opm`), New `sound-okim6295` & HLE QSound

- **Main CPU (`crates/chips/cpu-m68k`, Phase 11)**: Motorola 68000 @ `10.0 MHz` (CPS-1) / `12.0 MHz` (CPS-1 Dash/QSound) / `16.0 MHz` (CPS-2), `64 KiB` Work RAM, `192 KiB` GFX RAM (`$900000`), and CPS-2 banked Object RAM.
- **Sound CPU (`crates/chips/cpu-z80`, Phase 2)**: Zilog Z80A @ `3.579545 MHz` (CPS-1) / `8.0 MHz` (CPS-1 QSound & CPS-2), banked sound ROM windows, and 68k↔Z80 command latch / shared QSound RAM.
- **CPS-1 Audio (`sound-opm` + New `crates/chips/sound-okim6295`)**:
  - Reuses Phase 12 **`crates/chips/sound-opm`** (Yamaha YM2151 OPM 8-channel 4-operator FM).
  - **New Tier 1 Audio Crate (`crates/chips/sound-okim6295`)**: `#![no_std]`, `#![forbid(unsafe_code)]`, clean-room **OKI MSM6295** 4-channel 4-bit ADPCM voice synthesizer with 128-phrase table decoder, selectable clock divider (`Pin 7` rate select), per-channel attenuation, and sample ROM banking.
- **CPS-1 QSound / CPS-2 Audio — Clean-Room HLE QSound DSP**:
  - 100% clean-room high-level implementation of the QSound register/shared-RAM protocol: **16-channel 8-bit PCM** (interpolated pitch/loop/volume) + **3-channel ADPCM** + stereo spatial panning/phase-delay & echo/reverb DSP — requiring **zero proprietary QSound DSP ROMs**.
- **Audio Output**: Active sound chips mix natively into `crates/core/runtime`'s **16-tap+ SIMD windowed-Sinc 48 kHz DRC resampler**.

---

## 2. CPS-A / CPS-B (CPS-1) & CPS-2 PPU (`384 × 224` + Optional 90°/270° TATE)

- **3 Scroll Layers + Object Sprites + Starfield (Scanline / Catch-Up Renderer)**:
  - **Scroll 1** (`8×8` tiles, `512×512` virtual map), **Scroll 2** (`16×16` tiles, `1024×1024` map with **per-scanline Rowscroll** table for perspective floors/parallax), and **Scroll 3** (`32×32` tiles, `2048×2048` map).
  - **Object (Sprite) Layer**: Up to `256` (CPS-1) / `1024` (CPS-2) 16×16 hardware sprites with multi-tile X/Y grouping, H/V flip, CPS-2 per-sprite 8-level priority, and frame-buffered Object RAM.
  - **Starfield & Priority Masks**: Dual CPS-1 pseudo-random starfield planes, exact CPS-B layer-order & 4-bit **priority mask** evaluation, CPS-2 per-layer priority & palette control (`6` palette pages × `32` 16-color palettes, 12-bit RGB + 4-bit brightness attenuation), and CPS-2 dual programmable scanline raster IRQs.
- **Optional `90°` / `270°` TATE Vertical Screen Rotation**:
  - Supports per-game/user display rotation (`Normal 0°`, `TATE CW 90°`, `TATE CCW 270°`) outputting crisp `224 × 384` (`3:4` DAR) frames with optional automatic D-Pad directional axis rotation in both Web UI and CLI.

---

## 3. Strict Clean-Room Media Policy, Hardware Profiles & Persistence

- **Strictly Unencrypted / Decrypted ROM Sets Only**:
  - Loads unencrypted / pre-decrypted CPS-1 and CPS-2 arcade ROM sets (plain 68k program ROMs, GFX tile ROMs, Z80 sound ROMs, OKI/QSound sample ROMs) over synchronous `BlockStorage` (`FileReaderSync` or in-memory buffer).
  - **Zero Proprietary Encryption Keys**: Strictly **zero Kabuki Z80 decryption keys**, **zero CPS-2 XOR / Phoenix encryption keys**, and **zero proprietary QSound DSP ROMs** anywhere in Git or BYO.
- **Hardware Profiles & Persistence**:
  - Selectable `Cps1` (10 MHz + YM2151/OKI6295), `Cps1Qsound` (12 MHz + HLE QSound), and `Cps2` (16 MHz + HLE QSound + extended Object/Raster hardware) profiles with clean-room CPS-B hardware register mapping tables.
  - **93C46 Serial EEPROM / Board NVRAM** (settings, high scores, DIP switches) persisted automatically to OPFS (2s debounced flush + `BroadcastChannel` multi-tab lock guard).

---

## 4. Inputs, Rewind, Cheats & TUI

- **Inputs (128B `InputFrame`, 2P / 4P Arcade Controls)**:
  - **2P 6-Button Fighting Layout** (`8-way Stick`, `LP/MP/HP/LK/MK/HK`, `Start`, `Coin`) and **4P Arcade Beat-'em-Up Layout** mapped directly onto the 4-player 128B `InputFrame` ports, plus **Coin 1–4**, **Start 1–4**, **Service**, and **Test** switches and responsive neutral MIT SVG touch overlay.
- **Rewind, Movie & Cheats**: 1-frame stride Dirty-Page XOR+`lz4` Rewind (`< 0.15 ms/frame`), `WMOV` v2 movies (full 2P/4P 6-button recording), zero-overhead Raw RAM cheats.
- **TUI / `DebugInspector`**: Dual CPU (`cpu-m68k` + `cpu-z80`) register/disassembly views, Scroll 1/2/3/Object/Starfield/Priority/Palette layer toggles, YM2151/OKI6295/HLE-QSound channel monitor, EEPROM/DIP inspector, breakpoints & M68k GDB-stub.

---

## 5. Strict Phase 17 Verification & Exit Criteria (`sys-cps`)

1. **Tier 1 (CPUs & Audio)**: `cpu-m68k`, `cpu-z80`, `sound-opm` (YM2151), new **`sound-okim6295`**, and clean-room HLE QSound DSP unit suites 100% pass.
2. **Tier 2 (Manifest-Fetched Open Test Suites)**: Open CPS-1 / CPS-2 homebrew & hardware test suites (Scroll 1–3, Rowscroll, Object grouping, starfield, priority masks, CPS-2 raster IRQs, TATE `90°`/`270°` rotation, YM2151+OKI6295, HLE QSound, 93C46 EEPROM) pass in CLI CI.
3. **Tier 3 (Determinism & Oracle)**: Bit-exact 2D pixel, audio, SaveState split-run, Rewind round-trip, and CLI↔WASM parity verified; `wasmulator compare` passes local oracle checks.
4. **Performance**: Web Worker **≤ 4.0 ms**, CLI **≥ 15× realtime**, gzipped `wasmulator-cps.wasm` **≤ 500 KiB**, SaveState ≤ 10 ms, compliance/SBOM green (strictly zero encryption keys verified).
5. **Functional-Category Local QA Checklist** *(local developer verification; zero commercial titles/hashes committed)*:
   - **CPS-1 2P 6-Button Fighting & Rowscroll Perspective**: Responsive 6-button inputs, Scroll 2 per-scanline rowscroll floor effect, and synchronized YM2151 + OKI6295 voice mixing at 59.6 Hz.
   - **CPS-1 / CPS-2 4P Co-Op Action & Priority Masking**: Verified 4-player 128B `InputFrame` routing, dense sprite grouping, priority mask layering, and HLE QSound 16-ch PCM spatial audio with zero proprietary DSP ROMs.
   - **TATE Vertical Shooter (`90°` / `270°` Rotation)**: Crisp `224 × 384` vertical viewport with rotated controls, dense projectile sprites, and zero frame drops.
   - **93C46 EEPROM / NVRAM Persistence & Service Menu**: Verified Service/Test menu entry, DIP/config adjustments, and high-score OPFS persistence across browser restarts.
