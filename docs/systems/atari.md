# System Specification: Atari 2600 (VCS) & Atari 7800 (ProSystem) (`crates/systems/sys-atari`)

- **Target Phase**: Phase 21 (Post-v1 Wave 2 Expansion — Strict Single Phase Gate; Unified Clean-Room Atari Home Console Engine Alongside [`sys-lynx`](lynx.md) & [`sys-coleco`](coleco.md))
- **Reserved `SystemId`**: `28` (`"atari"`)
- **WASM Artifact**: `wasmulator-atari.wasm` (`wasm32-unknown-unknown + simd128`, gzipped budget **≤ 350 KiB**)
- **Web Frame Budget**: **≤ 3.0 ms** (hard ceiling 6.0 ms; CLI native ≥ 20× realtime / ≥ 1200 FPS)
- **Determinism Class**: 2D Bit-Exact Determinism (pixels, 48 kHz audio, and SaveState bytes bit-identical across CLI & WASM)
- **Native Frame Rate**: NTSC `59.94 Hz` (`262` scanlines; dynamic `VSYNC` height on 2600) / PAL `50.00 Hz` (`312` scanlines)
- **Display & Calibration**:
  - **Atari 2600 (VCS)**: `160 × 192` active (`160 × 228` NTSC / `160 × 256` PAL dynamic overscan), `128`-color NTSC / `104`-color PAL TIA palette, `4:3` DAR, optional phosphor-persistence blend toggle
  - **Atari 7800 (ProSystem)**: `160 × 240` (`160A`/`160B`) & `320 × 240` (`320A`/`320B`/`320C`/`320D`), `256`-color NTSC/PAL MARIA palette, `4:3` DAR, optional NTSC artifact-color blend toggle
- **BIOS / Firmware**: **Zero BIOS required** (direct clean-room cartridge boot for both 2600 and 7800) + optional local **BYO BIOS slot (`a7800-bios`)** (**zero proprietary ROM bytes in Git**)

---

## 1. Unified Reused 6502 Silicon (`crates/chips/cpu-6502`) & Console Profiles

- **100% Reused Tier 1 CPU (`crates/chips/cpu-6502`, Phase 1)**: `#![no_std]`, `#![forbid(unsafe_code)]`, zero `dyn` in hot loops.
- **Hardware Profiles** (auto-detected from `.a26` / `.bin` / `.a78` headers):
  - **`Atari2600`**: **MOS 6507** @ `1.193182 MHz` (NTSC) / `1.182298 MHz` (PAL) with 13-bit address bus (`8 KiB` space, no IRQ/NMI), exact `RDY` halt on TIA `WSYNC` writes, stable illegal opcodes, paired with **MOS 6532 RIOT** (`128 B` RAM, 1×/8×/64×/1024× interval timers with underflow behavior, and console switch I/O `SWCHA`/`SWCHB`).
  - **`Atari7800`**: **Atari 6502C ("SALLY")** @ `1.789773 MHz` (NTSC) / `1.773447 MHz` (PAL) with hardware **`HALT` bus-stealing** during MARIA DMA bursts, automatic slowdown to `1.19 MHz` on TIA/RIOT cycles, `4 KiB` work RAM (`$1800`–`$27FF`), and full 2600 hardware compatibility lock (`INPTCTRL` `$01`).

---

## 2. Color-Clock TIA (2600) & MARIA Display-List Renderer (7800)

- **Atari 2600 — Color-Clock-Accurate TIA ("Racing the Beam")**:
  - Clocked at exact `3.579545 MHz` (`3` color clocks per CPU cycle, `228` clocks/scanline: `68` HBlank + `160` visible pixels) so mid-scanline register writes render at the exact pixel position.
  - Implements 20-bit asymmetric/reflected **Playfield (`PF0/PF1/PF2`)**, **2 Players (`P0/P1`)** with multi-copy/size (`NUSIZ`) & vertical delay (`VDELP`), **2 Missiles (`M0/M1`)** (`RESMP`), **1 Ball** (`VDELBL`), horizontal motion (**`HMOVE`** incl. early-`HMOVE` comb/blanking quirks & starfield timing), dynamic `VSYNC`/`VBLANK` frame framing, and all **15 hardware collision latches** (`CXM0P`–`CXBLPF`).
- **Atari 7800 — MARIA Display-List Object Renderer (`simd128` accelerated)**:
  - Evaluates per-zone **Display List Lists (DLL)** and **Display Lists (DL)** (`4`-byte & `5`-byte extended headers, indirect character/tile mode, vertical offset, kangaroo transparency mode, and `DLI` raster interrupts).
  - Supports all MARIA video modes (**`160A`**, **`160B`**, **`320A`**, **`320B`**, **`320C`**, **`320D`**) across `8` palettes drawn from the 256-color NTSC/PAL palette with realistic per-scanline DMA cycle budgets halting SALLY.

---

## 3. Audio (TIA + Cartridge POKEY), Bankswitching Mappers & OPFS Persistence

- **Audio**:
  - **TIA 2-Channel Polynomial Audio** (both 2600 & 7800): 4/5/9-bit LFSR polynomial counters (`AUDC0/1`), 5-bit frequency dividers (`AUDF0/1`), and 4-bit volume DACs (`AUDV0/1`).
  - **Optional Cartridge POKEY (7800)**: Clean-room 4-channel **Atari POKEY** (mapped at `$4000` or `$0450` per `.a78` header) supporting 8/16-bit paired dividers, 4/5/9/17-bit poly-noise, high-pass filters, and 4-bit volume-only PCM.
  - Mixed natively into `crates/core/runtime`'s **16-tap+ SIMD windowed-Sinc 48 kHz DRC resampler**.
- **Atari 2600 Bankswitching Mappers**:
  - Clean heuristic & metadata auto-detection across **`2K/4K`**, **`F8`** (8K + Superchip RAM), **`F6`** (16K + SC), **`F4`** (32K + SC), **`FE`**, **`E0`**, **`E7`**, **`3F`**, **`FA`** (256B RAM), **`UA`**, and **`DPC` / `DPC+`** (data fetchers, fractional counters, 3-voice music fetcher).
- **Atari 7800 `.a78` Mappers & Persistence**:
  - Full **`.a78` v1–v4 header** support: SuperGame bankswitching (up to `512 KiB`), `16 KiB` SuperGame RAM (`$4000`), Bankset/EXRAM, cartridge **POKEY (`$4000`/`$0450`)**, **SaveKey / AtariVox** (`I²C` EEPROM), and **High Score Cart (`4 KiB` battery NVRAM)** persisted automatically to OPFS (2s debounced flush + `BroadcastChannel` multi-tab lock guard).

---

## 4. Inputs, Rewind, Cheats & TUI

- **Inputs (128B `InputFrame`)**: **`2P` Atari 1-button Joystick** (2600), **`2P` 7800 2-button ProLine Joystick** (independent Left/Right fire buttons), **`2P` Analog Paddles** (RC capacitor timing mapped cleanly from `InputFrame` analog axis/pointer), 2600 console switches (Reset, Select, Color/B&W, Left/Right Difficulty), and 7800 Pause button + responsive neutral MIT SVG touch controls.
- **Rewind, Movie & Cheats**: 1-frame stride Dirty-Page XOR+`lz4` Rewind (`< 0.10 ms/frame`), `WMOV` v2 movies, zero-overhead Raw RAM cheats.
- **TUI / `DebugInspector`**: 6507/6502C register & disassembly views, TIA color-clock beam/collision/RIOT timer inspector, MARIA DLL/DL list & palette inspector, TIA/POKEY audio monitor, breakpoints & 6502 GDB-stub.

---

## 5. Strict Phase 21 Verification & Exit Criteria (`sys-atari`)

1. **Tier 1 (CPU / Audio)**: `cpu-6502` (`SingleStepTests/6502` + `RDY` / SALLY `HALT` cycles), RIOT 6532, TIA 2-ch polynomial audio, and 7800 POKEY unit suites 100% pass.
2. **Tier 2 (Manifest-Fetched Open Test Suites)**: Open Atari 2600 color-clock TIA (`HMOVE`, `VDEL`, asymmetric playfield, collision latches, bankswitching/`DPC`) and Atari 7800 MARIA (`160A/B`, `320A–D`, `DLI`, DMA timing, POKEY, High Score Cart) test ROM suites pass in CLI CI.
3. **Tier 3 (Determinism & Oracle)**: Bit-exact 2D pixel, audio, SaveState split-run, Rewind round-trip, and CLI↔WASM parity verified; `wasmulator compare` passes local oracle checks.
4. **Performance**: Web Worker **≤ 3.0 ms**, CLI **≥ 20× realtime**, gzipped `wasmulator-atari.wasm` **≤ 350 KiB**, SaveState ≤ 2 ms, compliance/SBOM green.
5. **Functional-Category Local QA Checklist** *(local developer verification; zero commercial titles/hashes committed)*:
   - **2600 Mid-Scanline "Racing the Beam" & Asymmetric Playfield**: Color-clock-exact `HMOVE` sprite positioning, multi-copy objects, and hardware pixel collisions with zero line jitter.
   - **2600 Bankswitched / `DPC` & Analog Paddle Title**: Verified `F8`/`F6`/`DPC` bankswitching and smooth paddle tracking via pointer/analog axis.
   - **7800 Sprite-Heavy MARIA Action & `320`-Mode Showcase**: High object density across `160A/B` and `320A/B/C` modes with accurate `DLI` raster splits and SALLY DMA halting.
   - **7800 Cartridge POKEY Audio & High Score Cart Persistence**: Simultaneous POKEY + TIA sound output and persistent High Score Cart NVRAM surviving browser reloads.
