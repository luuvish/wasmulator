# System Specification: SNK Neo Geo (AES / MVS) (`crates/systems/sys-neogeo`)

- **Target Phase**: Phase 17 (Post-v1 Expansion Wave 2 — Strict Single Phase Gate; High-Density 16-Bit Arcade Silicon Reuse Alongside [`sys-cps`](cps.md))
- **Reserved `SystemId`**: `18` (`"neogeo"`)
- **WASM Artifact**: `wasmulator-neogeo.wasm` (`wasm32-unknown-unknown + simd128`, gzipped budget **≤ 500 KiB**)
- **Web Frame Budget**: **≤ 4.0 ms** (hard ceiling 8.0 ms; CLI native ≥ 15× realtime / ≥ 900 FPS)
- **Determinism Class**: 2D Bit-Exact Determinism (pixels, 48 kHz audio, and SaveState bytes bit-identical across CLI & WASM)
- **Native Frame Rate**: MVS `59.1856 Hz` / AES `59.5995 Hz` (selected automatically per machine profile)
- **Display & Calibration**: `320 × 224` native (`304 × 224` standard overscan-cropped active area toggle), `4:3` DAR
- **BIOS / Firmware**: **Clean-Room HLE BIOS stub default** + optional local **BYO BIOS (`neogeo-bios`, 128 KiB)** (**zero proprietary BIOS bytes in Git; zero proprietary decryption keys in Git or BYO**)

---

## 1. Reused CPUs (`cpu-m68k`, `cpu-z80`) & Extended `sound-opn` (YM2610)

`sys-neogeo` leverages proven Tier 1 CPU cores and extends Phase 10's unified Yamaha FM crate cleanly to OPNB:

- **Main CPU (`crates/chips/cpu-m68k`, Phase 11)**: Motorola 68000 @ `12.0 MHz`, `64 KiB` Work RAM, `2 KiB` Memory Card / `64 KiB` MVS Backup SRAM banking, hardware watchdog timer, and P-ROM bank switching (`$2FFFF0` for cartridges exceeding `1 MiB` program ROM).
- **Sound CPU (`crates/chips/cpu-z80`, Phase 2)**: Zilog Z80A @ `4.0 MHz`, `2 KiB` Sound RAM, 4 programmable M-ROM bank windows (`2 KiB`, `4 KiB`, `8 KiB`, `16 KiB`), and 68k↔Z80 NMI command latch (`$320000`).
- **Extended `crates/chips/sound-opn` (Phase 10) — Yamaha YM2610 (OPNB)**:
  - `#![no_std]`, `#![forbid(unsafe_code)]`, extending `sound-opn` cleanly with **4-channel 4-operator FM** (stereo panning & Ch2 extended 4-frequency mode), **3-channel SSG** (shared `sound-psg` lineage), **6-channel fixed-rate `18.5 kHz` ADPCM-A** (`V-ROM` sample playback with per-channel stereo panning & attenuation), and **1-channel variable-rate Delta-T ADPCM-B** (`1.8`–`55.5 kHz` streaming from `V-ROM`).
  - Mixed natively into `crates/core/runtime`'s **16-tap+ SIMD windowed-Sinc 48 kHz DRC resampler**.

---

## 2. LSPC2 Sprite-Based Video Engine (`320 × 224` / `304 × 224`)

- **100% Sprite-Driven Architecture (Scanline / Mid-Line Catch-Up Renderer)**:
  - **380 Hardware Sprites / Frame (`96 sprites / scanline` hardware limit)** structured as vertical tile strips (`16 px` wide × up to `512 px` tall, with hardware sticky-bit horizontal chaining for wide scrolling backgrounds and giant bosses).
  - **Hardware X/Y Shrink Tables**: Exact Neo Geo horizontal (`1`–`16 px`) and vertical (`1`–`256 px`) sprite shrink-table scaling with accurate per-tile clipping.
  - **Fix Layer**: Top-priority `40 × 32` (`8×8`) overlay layer (fixed/cartridge `S-ROM` and bankswitched Fix tiles) for scoreboards, life bars, and text.
  - **Auto-Animation, Palette & Raster IRQs**: Hardware 4-frame / 8-frame sprite tile auto-animation counter, dual-bank `2 × 4096` 16-bit Palette RAM (`RGB555` + dark bit + shadow bit = `256` 16-color palettes), and programmable **Scanline Raster IRQ** counter (`IRQ1` relative/reload/VBlank triggers) for mid-frame parallax and road splits.

---

## 3. AES/MVS Profiles, Large ROM Streaming, Clean-Room Media & Persistence

- **Machine Profiles**:
  - **AES (Home Console)**: Standard home console DIP/region configuration and `2 KiB` virtual **Memory Card** slot.
  - **MVS (Arcade System)**: Coin/Start/Test/Service switches, hardware DIP switches, `μPD4990A` calendar RTC, and `64 KiB` battery-backed **MVS NVRAM**.
- **Strictly Unencrypted ROM Sets & `.neo` Streaming (Zero Proprietary Keys)**:
  - Supports unencrypted **P/C/S/M/V** ROM sets and unencrypted **`.neo`** single-file containers.
  - **Zero proprietary decryption keys**: Strictly zero CMC42/CMC50/PCM2/PVC/SMA or any other proprietary encryption keys or tables in Git or BYO.
  - **Large ROM Streaming (`> 64 MiB`)**: High-capacity sets (up to ~100 MiB C-ROM/V-ROM) stream instantaneously through synchronous **`BlockStorage` (`FileReaderSync` 0-copy drop-in or optional OPFS Pin + 64 KiB Rust LRU Cache)** without exhausting browser RAM.
- **Persistence & Clean-Room HLE BIOS**:
  - AES **Memory Card** and MVS **Backup NVRAM** persist automatically to OPFS (2s debounced flush + `BroadcastChannel` multi-tab lock guard).
  - **Clean-Room HLE BIOS stub** provides documented vector/boot/eyecatch/card/soft-DIP handling for unencrypted cartridges and open homebrew out of the box, while optional local **BYO BIOS (`neogeo-bios`)** seamlessly overrides HLE when mounted.

---

## 4. Inputs, Rewind, Cheats & TUI

- **Inputs (128B `InputFrame`)**: `2P` Arcade Controls (`8-way Stick`, `A`, `B`, `C`, `D`, `Start`, `Select` / `Coin 1–2`, MVS `Test` & `Service` switches) + responsive neutral MIT SVG virtual touch overlay.
- **Rewind, Movie & Cheats**: 1-frame stride Dirty-Page XOR+`lz4` Rewind (`< 0.15 ms/frame` over `64 KiB` 68k RAM + VRAM/Palette/Z80 RAM), `WMOV` v2 movies, zero-overhead Raw RAM & memory cheats.
- **TUI / `DebugInspector`**: Dual CPU (`cpu-m68k` + `cpu-z80`) register/disassembly views, LSPC2 sprite-chain/shrink/Fix-layer/palette inspector, YM2610 FM/SSG/ADPCM-A/ADPCM-B channel telemetry, breakpoints & M68k GDB-stub.

---

## 5. Strict Phase 17 Verification & Exit Criteria (`sys-neogeo`)

1. **Tier 1 (CPUs & YM2610)**: `cpu-m68k`, `cpu-z80`, and extended `sound-opn` (**YM2610** 4-ch FM + 3-ch SSG + 6-ch ADPCM-A + 1-ch ADPCM-B) unit suites 100% pass.
2. **Tier 2 (Manifest-Fetched Open Test Suites)**: Open Neo Geo homebrew/diagnostic test ROMs (LSPC2 96-sprite/scanline limit, shrink tables, auto-animation, Fix layer, scanline raster IRQs, YM2610 FM/SSG/ADPCM, P-ROM/Z80 bankswitching, Memory Card/NVRAM) pass in CLI CI.
3. **Tier 3 (Determinism & Oracle)**: Bit-exact 2D pixel, audio, SaveState split-run, Rewind round-trip, and CLI↔WASM parity verified; `wasmulator compare` passes local oracle checks.
4. **Performance**: Large `> 64 MiB` unencrypted `.neo` / P/C/S/M/V sets stream instantaneously via `FileReaderSync` + 64 KiB LRU without OOM; Web Worker **≤ 4.0 ms**, CLI **≥ 15× realtime**, gzipped `wasmulator-neogeo.wasm` **≤ 500 KiB**, SaveState ≤ 10 ms, compliance/SBOM green.
5. **Functional-Category Local QA Checklist** *(local developer verification; zero commercial titles/hashes committed)*:
   - **High-Density Action / Run-and-Gun (96 Sprites/Line)**: Sustained 59.2 Hz frame pacing with sticky-chained sprites, Fix-layer HUD, and dense YM2610 ADPCM-A/B sound effects.
   - **Hardware Sprite Zoom & Raster-Split Fighting/Racing**: Smooth X/Y shrink-table camera zooming and mid-frame scanline IRQ parallax with zero tearing.
   - **Large Bank-Switched `> 64 MiB` Unencrypted Set**: Instant `FileReaderSync` LRU streaming across large P/C/V banks within ≤ 4.0 ms Web budget.
   - **AES Memory Card & MVS NVRAM Persistence + HLE/BYO Parity**: Verified AES Memory Card and MVS NVRAM/soft-DIP save/reload across browser restarts.
