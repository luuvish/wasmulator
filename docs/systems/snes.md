# System Specification: SNES (`crates/systems/sys-snes`)

- **Target Phase**: Phase 3 (16-Bit Console + Pluggable Coprocessors)
- **WASM Artifact**: `wasmulator-snes.wasm`
- **Web Frame Budget**: **≤ 4.0 ms** standard titles (**≤ 6.0 ms** worst-case SuperFX / SA-1 ceiling; CLI native ≥ 10× realtime)
- **Native Frame Rate**: NTSC `60.0988 Hz` (PAL `50.0070 Hz` supported)
- **Display**: Single screen, `256 × 224` / `256 × 239` (up to `512 × 448` in hi-res/pseudo-hires/interlace), aspect `4:3`
- **BIOS / Firmware**: None required for base console (optional DSP-1 microcode BYO slot if LLE mode is selected; clean-room HLE math supported by default)

---

## 1. Shared Silicon & Core Subsystems

- **`crates/chips/cpu-65816`**: Clean-room WDC 65C816 (emulation + native 8/16-bit accumulator/index modes, direct page, 24-bit bank addressing). **Shared by both the SNES Main CPU (@ 3.58 MHz) and the SA-1 Coprocessor (@ 10.74 MHz)** via static generic `Bus`.
- **`crates/chips/cpu-spc700` + `sound-sdsp`**: Sony SPC700 audio CPU + 64 KiB ARAM + 8-channel S-DSP (BRR sample decoding, Gaussian interpolation, pitch modulation, noise, ADSR/GAIN envelopes, 8-tap FIR echo buffer) → 48 kHz `DrcResampler`.
  - Synchronization: Catch-up sync on `$2140`–`$2143` APU I/O port reads/writes and end-of-frame (avoiding expensive per-cycle lockstep).
- **`sys-snes` Internal Modules**:
  - `bus`: 24-bit address space mapped via Fastmem page table (4 KiB pages covering WRAM 128 KiB, LoROM, HiROM, ExHiROM, SRAM, MMIO), FastROM/SlowROM cycle timing, 8-channel General DMA & HBlank HDMA.
  - `ppu`: Performance-first **scanline + tile-cache PPU** supporting:
    - BG Modes 0–7 (including Mode 7 affine matrix transformation + EXTBG), offset-per-tile (Modes 2/4/6), mosaic, hi-res (512 px) & interlace.
    - 128 OAM sprites (two selectable size pairs, 32 sprites/line & 34 tile slivers/line limits).
    - Main/Sub screen blending (Color Math: add/sub/half, fixed color), dual clip windows (logic ops), master brightness fade.
    - Mid-scanline catch-up triggers on critical register mutations.

---

## 2. Pluggable Coprocessor Architecture (`SnesCoprocessor`) — v1 Scope

Cartridge enhancement chips plug cleanly into `sys-snes` via an internal static-dispatch `enum Coprocessor`:

| Chip (v1) | Architecture | Clean-Room Strategy & Performance Notes |
| --- | --- | --- |
| **DSP-1 / 1B** | NEC uPD77C25 math DSP | Clean-room HLE math operations (projection, matrix/attitude, trigonometry, range/radius) by default — zero proprietary firmware needed & ultra-fast; optional BYO-firmware LLE slot. |
| **SuperFX / GSU (1 & 2)** | Custom 16-bit RISC @ 10.7/21.4 MHz | Clean-room GSU interpreter with decoded instruction cache, plot pixel cache (`PLOT` / `RPIX`), ROM/RAM buffer concurrency, and frame/scanline catch-up sync. |
| **SA-1** | 65C816 @ 10.74 MHz + I-RAM + BW-RAM | **Directly reuses `crates/chips/cpu-65816`**, plus SA-1 memory mapper, hardware multiply/divide/cumulative sum, bitmap-to-bitplane character conversion DMA, and CPU↔SA-1 IRQ/semaphore sync. |
| **Cx4** | Hitachi HG51B169 vector DSP | Clean-room HLE vector/3D/wireframe/sprite-transform command execution (with optional LLE instruction engine if needed for edge cases). |

*(v2 expansion candidates: S-DD1, SPC7110, OBC1, ST010/011, Super Game Boy.)*

---

## 3. Input Descriptors

- Port 0 & Port 1: `Gamepad` (`D-Pad`, `A`, `B`, `X`, `Y`, `L`, `R`, `Select`, `Start`).
- Port 0/1 optional: `Mouse` (SNES Mouse relative movement + sensitivity cycling + L/R buttons).

---

## 4. SaveState Sections (`SystemId::Snes`)

- `CPU_65816`, `PPU`, `VRAM`, `CGRAM`, `OAM`, `WRAM`, `DMA_HDMA`, `SPC700`, `SDSP`, `ARAM`, `COPROCESSOR`, `CART_SRAM`, `SCHEDULER`.

---

## 5. Verification & Exit Criteria

1. **Tier 1 (CPUs)**: 100% pass on 65C816 and SPC700 `SingleStepTests` suites.
2. **Tier 2 (Open Test ROMs)**:
   - Open-source CPU/DMA/HDMA, PPU Modes 0–7, color math, windowing, SPC700/S-DSP echo tests.
   - Open-source math & vector test suites for DSP-1, SuperFX, SA-1, and Cx4.
3. **Tier 3 (Black-Box Oracle)**: `wasmulator compare` frame/audio/trace parity against external reference outputs on local verification runs.
4. **Performance**: Web Worker ≤ 4.0 ms (base SNES), ≤ 6.0 ms (SuperFX/SA-1); CLI ≥ 10× realtime; SaveState determinism 100%.
