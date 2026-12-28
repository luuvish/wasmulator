# System Specification: SNES (`crates/systems/sys-snes`)

- **Target Phase**: Phase 3 (Strict Single Phase Gate — 16-Bit PPU + All 9 v1 Enhancement Chips)
- **WASM Artifact**: `wasmulator-snes.wasm` (`wasm32-unknown-unknown + simd128`)
- **Web Frame Budget**: **≤ 4.0 ms** standard titles (**≤ 6.0 ms** worst-case SuperFX / SA-1 ceiling; CLI native ≥ 10× realtime)
- **Determinism Class**: 2D Bit-Exact (pixels, audio, SaveState identical across CLI & WASM)
- **Native Frame Rate**: NTSC `60.0988 Hz` (PAL `50.0070 Hz` supported)
- **Display & Calibration**: `256 × 224` / `256 × 239` (up to `512 × 448` hi-res/interlace), NTSC `8:7` PAR (vs `1:1` toggle), **Pseudo-HiRes horizontal blending**, **Bob/Weave deinterlacing**
- **BIOS / Firmware**: None required for base console; clean-room HLE math default for `DSP-1~4` / `Cx4` + optional local BYO uPD77C25 firmware slot for LLE

---

## 1. Shared Silicon & Core Subsystems

- **`crates/chips/cpu-65816`**: Clean-room WDC 65C816 with **exact instruction-level cycle counts** (emulation & native 8/16-bit modes, direct page, 24-bit bank addressing). **Directly shared by both the SNES Main CPU (@ 3.58 MHz) and the SA-1 Coprocessor (@ 10.74 MHz)** via static generic `Bus`.
- **`crates/chips/cpu-spc700` + `sound-sdsp`**: Sony SPC700 audio CPU + 64 KiB ARAM + 8-channel S-DSP (BRR decoding, Gaussian interpolation, pitch modulation, noise, ADSR/GAIN envelopes, 8-tap FIR echo) → **16-tap+ SIMD windowed-Sinc 48 kHz DRC resampler**.
  - Synchronized via catch-up on `$2140`–`$2143` APU I/O reads/writes and end-of-frame.
- **`sys-snes` Internal Modules**:
  - `bus`: 24-bit Fastmem 4 KiB page table (128 KiB WRAM, LoROM, HiROM, ExHiROM, SRAM, MMIO, Copy-on-Write ROM cheat pages, Dirty-Page bitset for Rewind), FastROM/SlowROM cycle accounting, 8-ch General DMA & HBlank HDMA.
  - `ppu`: Performance-first **scanline + tile-cache PPU** supporting:
    - BG Modes 0–7 (Mode 7 affine matrix + EXTBG), offset-per-tile (Modes 2/4/6), mosaic, hi-res (512px) & interlace.
    - 128 OAM sprites (32 sprites/line & 34 tile slivers/line limits).
    - Main/Sub screen Color Math (add/sub/half, fixed color), dual clip windows, master brightness, Pseudo-HiRes blending.
    - Mid-scanline catch-up sync on critical register mutations.

---

## 2. Pluggable Coprocessor Architecture (`SnesCoprocessor`) — All 9 v1 Chips

Cartridge enhancement chips plug cleanly into `sys-snes` via an internal static-dispatch `enum Coprocessor`:

| # | Chip (v1) | Architecture | Clean-Room Strategy & Performance Notes |
| ---: | --- | --- | --- |
| 1 | **DSP-1 / 1B** | NEC uPD77C25 math DSP | Clean-room HLE math (3D projection, attitude/matrix, trig, range/radius) by default — zero proprietary ROM required; optional local BYO uPD77C25 firmware LLE slot. |
| 2 | **DSP-2** | NEC uPD77C25 bitmap DSP | Clean-room HLE bitmap scaling, dynamic transparency/masking, and bit-conversion commands (+ optional BYO LLE slot). |
| 3 | **DSP-3** | NEC uPD77C25 game-logic DSP | Clean-room HLE pathfinding/decompression/bit-stream operations (+ optional BYO LLE slot). |
| 4 | **DSP-4** | NEC uPD77C25 projection DSP | Clean-room HLE track/horizon projection math (+ optional BYO LLE slot). |
| 5 | **SuperFX / GSU (1 & 2)** | Custom 16-bit RISC @ 10.7/21.4 MHz | Clean-room GSU interpreter with decoded instruction cache, pixel plot cache (`PLOT`/`RPIX`), ROM/RAM buffer concurrency, and scanline/frame catch-up sync. |
| 6 | **SA-1** | 65C816 @ 10.74 MHz + I-RAM + BW-RAM | **Directly reuses `crates/chips/cpu-65816`**, plus SA-1 memory mapper, hardware multiply/divide/cumulative sum, bitmap-to-bitplane character conversion DMA, and IRQ/semaphore sync. |
| 7 | **Cx4** | Hitachi HG51B169 vector DSP | Clean-room HLE vector/wireframe/sprite transform & matrix operations (with optional clean-room instruction runner for edge cases). |
| 8 | **S-DD1** | Decompression ASIC | Clean-room Golomb-Rice/arithmetic-style bitplane decompression engine + MMC bank mapper (zero proprietary lookup dumps). |
| 9 | **OBC1** | Sprite OAM helper ASIC | Clean-room memory-mapped OAM index/bit-packing hardware register block. |

*(Explicit v2 deferrals: `SPC7110`, `ST010/011`, Super Game Boy.)*

---

## 3. Inputs, Cheats, Rewind & TUI

- **Inputs**: Local 2P `Gamepad` (`D-Pad`, `A`, `B`, `X`, `Y`, `L`, `R`, `Select`, `Start`) + **SNES Mouse** (relative X/Y, sensitivity cycling, L/R buttons via common `Mouse` descriptor).
- **Cheats (v1)**: Raw RAM freeze, Pro Action Replay, and SNES Game Genie (Copy-on-Write patched Fastmem ROM pages — zero hot-loop overhead).
- **Rewind & Movie (v1)**: 1-frame stride XOR+`lz4` Rewind; full `.wmov` record/replay.
- **TUI / `DebugInspector`**: 65816 & SPC700 register/disassembly views, VRAM tile/CGRAM palette/OAM/BG layer toggles, coprocessor register view, breakpoints & optional GDB-stub.

---

## 4. SaveState Sections (`SystemId::Snes`)

- `CPU_65816`, `PPU`, `VRAM`, `CGRAM`, `OAM`, `WRAM`, `DMA_HDMA`, `SPC700`, `SDSP`, `ARAM`, `COPROCESSOR`, `CART_SRAM`, `SCHEDULER`.

---

## 5. Strict Phase 3 Verification & Exit Criteria

1. **Tier 1 (CPUs)**: 100% pass on 65C816 and SPC700 `SingleStepTests` suites.
2. **Tier 2 (Manifest-Fetched Open Test ROMs)**:
   - Open CPU/DMA/HDMA, PPU Modes 0–7, Pseudo-HiRes, color math, windowing, and SPC700/S-DSP echo tests pass in CLI CI.
   - Open math/vector/decompression/OAM verification tests pass for **all 9 v1 coprocessors** (`DSP-1~4`, SuperFX 1/2, SA-1, Cx4, S-DD1, OBC1).
3. **Tier 3 (Black-Box Oracle)**: `wasmulator compare` exact 2D pixel/trace/audio parity against external reference outputs.
4. **Performance**: Web Worker **≤ 4.0 ms** base (**≤ 6.0 ms** SuperFX/SA-1 ceiling), CLI **≥ 10× realtime**, SaveState/Rewind/Movie/Cheats/TUI/compliance gates green.
