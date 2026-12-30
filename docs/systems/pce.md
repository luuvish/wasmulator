# System Specification: PC Engine / TurboGrafx-16, SuperGrafx & CD-ROM² (`crates/systems/sys-pce`)

- **Target Phase**: Phase 9 (Post-v1 Expansion — Strict Single Phase Gate; First Reuse of Phase 8 `cdrom-drive`)
- **Reserved `SystemId`**: `9` (`"pce"`)
- **WASM Artifact**: `wasmulator-pce.wasm` (`wasm32-unknown-unknown + simd128`, gzipped budget **≤ 450 KiB**)
- **Web Frame Budget**: **≤ 4.0 ms** (hard ceiling 8.0 ms; CLI native ≥ 15× realtime / ≥ 900 FPS)
- **Determinism Class**: 2D Bit-Exact Determinism (pixels, 48 kHz audio, and SaveState bytes bit-identical across CLI & WASM)
- **Native Frame Rate**: `21477272 / 358770 ≈ 59.8636 Hz` (262/263 scanlines)
- **Display & Calibration**: Dynamic `256` / `341` / `512` px horizontal modes × `224–242` px (`4:3` DAR with optional `1:1` PAR toggle and overscan crop)
- **BIOS / Firmware**: Direct HuCard boot (no BIOS required); **CD-ROM² / Super CD-ROM² / Arcade Card** via optional local **BYO System Card (`pce-syscard`)** + clean-room HLE CD boot stub for open homebrew (**zero proprietary ROM bytes in Git**)

---

## 1. CPU Core (`crates/chips/cpu-huc6280`)

- **Dedicated Tier 1 Chip Crate (`crates/chips/cpu-huc6280`)**: `#![no_std]`, `#![forbid(unsafe_code)]`, zero `dyn` in hot loops.
- **65C02 Superset @ `7.15909 MHz` / `1.78977 MHz` (`CSH`/`CSL`)**:
  - Full WDC 65C02 opcode set plus HuC6280 extensions: 8×8-bit MMU bank registers (`MPR0`–`MPR7` via `TAM`/`TMA`), hardware block transfers (`TII`, `TDD`, `TIN`, `TIA`, `TAI`), direct VDC I/O instructions (`ST0`/`ST1`/`ST2`), bit test/set/reset (`BBR`/`BBS`/`RMB`/`SMB`), `TST`, `SET` (T-flag ALU mode), internal 7-bit countdown timer, and IRQ1/IRQ2/TIQ controller.
  - 8 KiB Fastmem MMU page table (8 banks mapped cleanly per MPR write) with Dirty-Page write-watch bits.

---

## 2. Video Subsystem (HuC6270 VDC, HuC6260 VCE & SuperGrafx VPC)

- **HuC6270 VDC**: Scanline/catch-up renderer with background tilemap (`32×32` to `128×64`), 64 sprites (16×16 up to 32×64, 16-sprite/scanline limit with optional no-limit toggle), VRAM-to-VRAM / VRAM-to-SATB DMA, raster line compare (`RCR`) IRQ, and mid-frame scroll splits.
- **HuC6260 VCE**: 9-bit RGB (`512` colors) across 16 BG + 16 OBJ 16-color palettes, composite/RGB color space option, and `5.37` / `7.16` / `10.74 MHz` dot-clock width switching.
- **SuperGrafx Mode**: Dual HuC6270 VDCs (`VDC1` + `VDC2`) composited by the **HuC6202 VPC** priority/window controller plus expanded `32 KiB` RAM.

---

## 3. Audio, HuCard Mappers & CD-ROM² (`cdrom-drive` Reuse)

- **6-Channel Wavetable PSG (HuC6280 Internal)**:
  - 6 stereo 5-bit 32-sample wavetable channels with DDA direct-PCM mode, LFO frequency modulation (CH1→CH0), and noise generator (CH4/CH5).
- **CD-ROM² / Super CD-ROM² / Arcade Card (Reuses Phase 8 `crates/chips/cdrom-drive`)**:
  - Mounts `.cue/.bin` and `.chd` disc images via synchronous `BlockStorage` (`FileReaderSync` / OPFS Pin + 64 KiB LRU).
  - SCSI command controller, **OKI MSM5205 ADPCM** (`64 KiB` ADPCM RAM), Red Book **CD-DA** stereo playback, `64 KiB` / `256 KiB` CD RAM, **Arcade Card (`2 MiB` DRAM + 4 auto-increment ports)**, and `2 KiB` **BRAM** backup RAM persisted to OPFS.
  - All audio (PSG + ADPCM + CD-DA) feeds `crates/core/runtime`'s **16-tap+ SIMD windowed-Sinc 48 kHz DRC resampler**.
- **HuCard Mappers**: Standard up to 1 MiB, Street Fighter II 2.5 MiB bank-switched mapper, Populous on-card RAM, and Ten no Koe Bank BRAM.

---

## 4. Inputs, Rewind, Cheats & TUI

- **Inputs (128B `InputFrame`)**: Up to **4P** via Multitap (2-button / 6-button Avenue Pad 6 mode with Turbo toggles) + responsive neutral MIT SVG virtual touch overlay.
- **Rewind, Movie & Cheats**: 1-frame stride (HuCard) / adaptive 4-frame stride (Arcade Card 2 MiB) Dirty-Page XOR+`lz4` Rewind, `WMOV` v2 movies, zero-overhead Raw RAM cheats.
- **TUI / `DebugInspector`**: HuC6280 register/MMU/disassembly view, single/dual VDC tile/SATB/palette viewer, PSG wavetable scopes, SCSI/CD-ROM status, breakpoints.

---

## 5. Strict Phase 9 Verification & Exit Criteria

1. **Tier 1 (CPU)**: HuC6280 instruction, `T`-flag, MMU (`TAM`/`TMA`), block transfer, and timer unit test suites 100% pass.
2. **Tier 2 (Manifest-Fetched Open Test Suites)**: Open PC Engine CPU, VDC/RCR/DMA, SuperGrafx dual-VDC/VPC, PSG wavetable, and CD-ROM² homebrew suites pass in CLI CI.
3. **Tier 3 (Determinism & Oracle)**: Bit-exact 2D pixel, audio, SaveState split-run, Rewind round-trip, and CLI↔WASM parity verified; `wasmulator compare` passes local oracle checks.
4. **Performance**: Web Worker **≤ 4.0 ms**, CLI **≥ 15× realtime**, gzipped `wasmulator-pce.wasm` **≤ 450 KiB**, SaveState ≤ 15 ms, compliance/SBOM green.
5. **Functional-Category Local QA Checklist** *(local developer verification; zero commercial titles/hashes committed)*:
   - **High-Speed Shoot-'em-Up with RCR Splits**: Multiple mid-frame parallax bands, high sprite density, and crisp 6-channel PSG audio.
   - **SuperGrafx Dual-VDC Showcase**: Simultaneous `VDC1` + `VDC2` window priority compositing without artifacts.
   - **Super CD-ROM² / Arcade Card Streaming**: `.chd`/`.cue` instant `FileReaderSync` boot, synchronized Red Book CD-DA + MSM5205 ADPCM audio, and OPFS BRAM persistence.
   - **6-Button Pad & Multitap**: Verified 6-button mode switching and 4P local input routing via 128B `InputFrame`.
