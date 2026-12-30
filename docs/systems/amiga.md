# System Specification: Commodore Amiga (500 / 1200 — OCS / ECS / AGA) (`crates/systems/sys-amiga`)

- **Target Phase**: Phase 20 (Post-v1 Wave 2 Expansion — Strict Single Phase Gate; Reuses Phase 11/12 `cpu-m68k` & Phase 12 `CowBlockStorage`; Ships Alongside [`sys-c64`](c64.md))
- **Reserved `SystemId`**: `26` (`"amiga"`)
- **WASM Artifact**: `wasmulator-amiga.wasm` (`wasm32-unknown-unknown + simd128`, gzipped budget **≤ 750 KiB**)
- **Web Frame Budget**: **≤ 6.0 ms** *(**≤ 10.0 ms** A1200 AGA)* (hard ceiling 14.0 ms; CLI native ≥ 10× realtime / ≥ 600 FPS)
- **Determinism Class**: 2D Bit-Exact Determinism (pixels, 48 kHz audio, and SaveState bytes bit-identical across CLI & WASM)
- **Native Frame Rate**: PAL `50.00 Hz` (`312`/`313` lines) / NTSC `59.94 Hz` (`262`/`263` lines)
- **Display & Calibration**: `320 × 256` (PAL LoRes) / `320 × 200` (NTSC LoRes) up to `640 × 512` (HiRes Interlaced) and AGA SuperHiRes, `4:3` DAR, Bob/Weave deinterlacing, configurable overscan window
- **BIOS / Firmware**: **Clean-Room HLE Kickstart Boot Stub** (boots open homebrew & NDOS trackloader floppies cleanly with zero proprietary ROMs) + optional local **BYO Kickstart ROM slot (`amiga-kickstart`)** (**zero proprietary ROM bytes in Git**)

---

## 1. Reused M68k Silicon (`crates/chips/cpu-m68k`) & Dual CIA 8520 Chipset

- **100% Reused Tier 1 CPU (`crates/chips/cpu-m68k`, Phase 11/12)**: `#![no_std]`, `#![forbid(unsafe_code)]`, zero `dyn` in hot loops.
- **Hardware Profiles**:
  - **`Amiga500` (OCS / ECS)**: **MC68000** @ `7.09379 MHz` (PAL) / `7.15909 MHz` (NTSC), `512 KiB`–`2 MiB` Chip RAM + optional Slow (`$C00000`) & Fast RAM (up to `8 MiB`), with accurate Chip-bus DMA slot arbitration against Agnus.
  - **`Amiga1200` (AGA)**: **MC68020** @ `14.18758 MHz` (PAL) / `14.31818 MHz` (NTSC) leveraging Phase 12's full 32-bit `cpu-m68k` ISA (`BF*` bitfields, 32-bit multiply/divide, memory-indirect addressing, `VBR`, 256B instruction cache), `2 MiB` 32-bit Chip RAM + up to `8 MiB` Fast RAM.
- **Dual MOS 8520 CIA (`CIAA` `$BFE001` & `CIAB` `$BFD000`)**:
  - Cycle-accurate 16-bit Timers A & B, 24-bit VSync/HSync `TOD` counters, keyboard serial handshake (`CIAA` SDR), ROM overlay (`OVL`) switching, floppy motor/select/step/side control (`CIAB`), and custom-chip IRQ/DMA masking (`INTENA`/`INTREQ`/`DMACON`).

---

## 2. Custom Chipset Video: Agnus / Alice (Copper & Blitter) + Denise / Lisa (OCS / ECS / AGA)

- **Agnus / Alice Coprocessors**:
  - **Copper Display-List Coprocessor**: Exact raster-position `WAIT`, `MOVE`, and `SKIP` execution driving mid-frame palette gradients, bitplane pointer splits, sprite reuse, and Blitter-finished (`BFD`) waits.
  - **4-Channel Blitter**: Channels A/B/C/D supporting all 256 Boolean **minterms**, barrel shifters, first/last-word masks, descending inclusive/exclusive area fill, **hardware Bresenham line draw**, `BLTPRI` (Blitter-nasty) DMA priority, and accurate cycle pacing.
- **Denise (OCS/ECS) & Lisa (AGA) Scanline Video Engine (`simd128` accelerated)**:
  - Up to **6 bitplanes (OCS/ECS)** and **8 bitplanes (AGA)** with smooth sub-pixel scrolling, **Dual Playfield** (`3+3` OCS / `4+4` AGA), **Extra-Half-Brite (EHB, 64 colors)**, **HAM6 (`4,096` colors)**, **HAM8 (`262,144` colors)**, and **8 hardware sprites** (16px OCS/ECS; 16/32/64px AGA; attached 16-color sprites; hardware collision latches).
  - **Palettes**: 12-bit RGB (`32` entries, `4,096` colors) on OCS/ECS; **24-bit RGB (`256` entries, `16.7M` colors)** with 32/64-bit `FMODE` bitplane fetches on AGA.
  - Progressive & interlaced (`320×256` .. `640×512`) presentation with Bob/Weave deinterlacing.

---

## 3. Paula Audio / Floppy DMA, Writable `.adf` / CoW `.hdf` Storage & Clean-Room HLE Kickstart

- **Paula 4-Channel DMA Stereo Audio**:
  - 4 independent 8-bit signed PCM DMA channels (`L-R-R-L` stereo pairing with configurable headphone stereo-separation blend), 6-bit PWM volume (`0..=64`), 16-bit period timers, **hardware volume and period modulation** (`ADKCON`), and authentic switchable **A500 RC / power-LED low-pass filter** → **16-tap+ SIMD windowed-Sinc 48 kHz DRC resampler**.
- **Floppy & CoW OPFS HDD Storage**:
  - **Up to 4 Floppy Drives (`DF0:`–`DF3:`)**: Paula MFM DMA controller (`DSKSYNC`/`DSKLEN`/`DSKBYTR`) mounting writable **`.adf`** (880 KiB DD / 1.76 MiB HD) images with debounced OPFS persistence, hot-swap, and optional turbo-seek speed toggle.
  - **IDE / SCSI HDD (`.hdf`, `>64 MiB`)**: A1200 Gayle IDE & Autoconfig HDD backed by Phase 12 **`wasmulator-runtime::CowBlockStorage`** immutable base (`FileReaderSync` or pinned OPFS) + sparse Copy-on-Write OPFS block overlay (2s debounced flush + `BroadcastChannel` multi-tab lock guard).
- **Clean-Room HLE Kickstart Boot Stub + Optional BYO Kickstart ROM**:
  - Clean-room HLE Kickstart stub handles cold reset, Autoconfig RAM setup, `DF0:` bootblock execution (open homebrew & NDOS trackloader floppies), and core `exec`/`dos`/`graphics` stub vectors so compatible disk software boots with zero proprietary ROMs.
  - Optional local BYO Kickstart ROM slot (`amiga-kickstart`) seamlessly enables full Kickstart 1.3 / 3.x OS & Workbench compatibility when mounted.

---

## 4. Inputs, Rewind, Cheats & TUI

- **Inputs (128B `InputFrame`)**: Full Amiga keyboard matrix (`CIAA` serial scan codes incl. Help, Del, Left/Right Amiga, NumPad), **Amiga 2-button quadrature Bus Mouse** (Port 0 `JOY0DAT`), **`2P` Atari/Amiga digital joysticks** and **CD32 7-button pad** (Port 1 serial button shift) + responsive neutral MIT SVG touch controls.
- **Rewind, Movie & Cheats**: Adaptive Dirty-Page XOR+`lz4` Rewind (stride 1–4 on A500; stride 4–6 on A1200 AGA, 64 MiB cap), `WMOV` v2 movies, zero-overhead Raw RAM cheats.
- **TUI / `DebugInspector`**: MC68000/MC68020 register & disassembly views, Copper-list disassembler (`COP1LC`/`COP2LC`), Blitter channel/minterm & bitplane/sprite/palette inspector, Paula 4-ch DMA scope, `DF0:`–`DF3:` & `.hdf` CoW dirty-block telemetry, M68k GDB-stub.

---

## 5. Strict Phase 20 Verification & Exit Criteria (`sys-amiga`)

1. **Tier 1 (CPU / Chipset / Storage)**: `cpu-m68k` (MC68000 + MC68020 32-bit ISA) and `CowBlockStorage` regressions green; Copper, Blitter (minterms, fill, line draw), Paula DMA/modulation, and CIA 8520 unit suites 100% pass.
2. **Tier 2 (Manifest-Fetched Open Test Suites)**: Open Amiga OCS/ECS/AGA Copper timing, Blitter, Dual Playfield, EHB/HAM6/HAM8, sprite attachment/collision, Paula audio, CIA 8520, and `.adf`/`.hdf` test suites pass in CLI CI.
3. **Tier 3 (Determinism & Oracle)**: Bit-exact 2D pixel, audio, SaveState split-run, Rewind round-trip, and CLI↔WASM parity verified; `wasmulator compare` passes local oracle checks.
4. **Performance**: Web Worker **≤ 6.0 ms** (A500 OCS/ECS) / **≤ 10.0 ms** (A1200 AGA), CLI **≥ 10× realtime**, gzipped `wasmulator-amiga.wasm` **≤ 750 KiB**, SaveState ≤ 25 ms, compliance/SBOM green.
5. **Functional-Category Local QA Checklist** *(local developer verification; zero commercial titles/hashes committed)*:
   - **A500 OCS/ECS Copper & Blitter Action Platformer**: Dual Playfield parallax, mid-frame Copper color splits, dense Blitter BOBs, and 4-channel Paula stereo MOD/SFX playback within ≤ 6.0 ms.
   - **A1200 AGA 256-Color / HAM8 & 68020 Showcase**: Smooth 8-bitplane/HAM8 rendering and 14 MHz MC68020 execution within the ≤ 10.0 ms AGA budget.
   - **4-Drive `.adf` Hot-Swap & Writable CoW `.hdf` HDD**: Multi-disk swaps across `DF0:`–`DF3:` and persistent `.hdf` HDD writes stored cleanly in the OPFS CoW overlay across browser restarts.
   - **Clean-Room HLE Boot Stub & BYO Kickstart Parity**: Open homebrew/NDOS trackloader booting cleanly via HLE with zero BYO ROMs, plus seamless full OS/Workbench boot when local BYO `amiga-kickstart` is mounted.
