# System Specification: Atari Lynx (I / II) (`crates/systems/sys-lynx`)

- **Target Phase**: Phase 21 (Post-v1 Wave 2 Expansion — Strict Single Phase Gate; Completes Atari Handheld Lineage Alongside [`sys-atari`](atari.md) & [`sys-coleco`](coleco.md))
- **Reserved `SystemId`**: `29` (`"lynx"`)
- **WASM Artifact**: `wasmulator-lynx.wasm` (`wasm32-unknown-unknown + simd128`, gzipped budget **≤ 350 KiB**)
- **Web Frame Budget**: **≤ 3.0 ms** (hard ceiling 6.0 ms; CLI native ≥ 20× realtime / ≥ 1200 FPS)
- **Determinism Class**: 2D Bit-Exact Determinism (pixels, 48 kHz audio, and SaveState bytes bit-identical across CLI & WASM)
- **Native Frame Rate**: Programmable Mikey Timer 2 LCD refresh (typically `50 Hz`, `60 Hz`, or `75 Hz` per cartridge timing)
- **Display & Calibration**: `160 × 102` 12-bit RGB LCD (`4,096` colors, `16` active per scanline), **dynamic Normal / Left-90° / Right-90° TATE orientation** (auto-detected from `.lnx` header + instant hotkey with automatic D-Pad remapping), optional Lynx LCD dot-grid & color calibration shader
- **BIOS / Firmware**: **Clean-Room HLE Boot default** (loads `.lnx` / `.o` boot directories directly into `64 KiB` RAM with exact post-boot Mikey/Suzy state — zero proprietary ROMs or decryption keys) + optional local **BYO Boot ROM slot (`lynx-boot`, 512 B)** (**zero proprietary ROM bytes or keys in Git**)

---

## 1. Reused 65C02 Silicon (Mikey 65SC02) & System Timing

- **100% Reused Tier 1 CPU (`crates/chips/cpu-6502`, Phase 1/9 65C02 profile)**: `#![no_std]`, `#![forbid(unsafe_code)]`, zero `dyn` in hot loops.
  - **WDC 65SC02 (Mikey)** @ `4.00 MHz` (`16 MHz` master clock / 4) with full 65C02 instruction extensions (`BRA`, `PHX/PHY/PLX/PLY`, `STZ`, `TRB/TSB`, `(zp)` indirect addressing, `BBR/BBS/RMB/SMB`, `WAI`/`STP`), `64 KiB` unified RAM, and `MAPCTL` (`$FFF9`) register mapping Suzy (`$FC00`), Mikey (`$FD00`), Boot ROM (`$FE00`), and vectors (`$FFFA`).
- **Mikey 8× 8-Bit Cascadable Timers (`TIM0`–`TIM7`)**:
  - Drive HBlank (`TIM0`), VBlank (`TIM2`), ComLynx UART baud clock (`TIM4`), audio channels, and linked countdown interrupts with exact reload/borrow timing.
- **Bus Arbitration**: Accurate 65SC02 bus-halt timing while the Suzy sprite engine (`SPRGO`) executes RAM DMA bursts.

---

## 2. Suzy Hardware Sprite / Math Engine & Mikey 12-Bit TATE LCD

- **Suzy Hardware Sprite Engine (SCB Linked-List Blitter, `simd128` accelerated)**:
  - Traverses **Sprite Control Blocks (SCBs)** directly in `64 KiB` RAM with arbitrary **hardware scaling, stretching, and horizontal/vertical tilting** via 8.8 fixed-point accumulators.
  - Supports all 8 sprite types (`Background`, `Background No-Coll`, `Boundary Shadow`, `Boundary`, `Normal`, `Non-Collideable`, `XOR`, `Shadow`), literal & RLE-packed sprite bitstreams, 1/2/4 bpp pen-index remapping, H/V flipping, window clipping, and a dedicated **4-bit hardware Collision Buffer** with per-sprite depository writeback.
- **Suzy Hardware Math Unit**:
  - 16×16 → 32-bit signed/unsigned **hardware multiply** (with optional 32-bit accumulation) and 32÷16 → 32-bit **hardware divide** with exact sign/overflow status flags (`SPRSYS`).
- **Mikey `160 × 102` 12-Bit LCD & Dynamic TATE Orientation**:
  - 4bpp packed framebuffer DMA (`DISPADR`), `16`-color active palette from `4,096` colors (RGB444), mid-frame palette updates via `TIM0` HBlank interrupts (>16 colors/frame), and **dynamic Normal / Left-90° / Right-90° TATE rotation** exposed via `DisplayDescriptor` alongside optional Lynx LCD dot-grid & color calibration.

---

## 3. Mikey 4-Channel Stereo Audio, `.lnx`/`.o` Loader & EEPROM Persistence

- **Mikey 4-Channel LFSR / PCM Audio (Lynx I Mono & Lynx II Stereo)**:
  - 4 independent audio channels driven by 12-bit programmable **LFSR shift registers** (flexible tap masks for tonal waves, percussion, and noise), 8-bit cascadable countdown timers, 8-bit signed direct **PCM DAC/integrate mode**, and **Lynx II stereo panning/attenuation (`MPAN`/`MSTEREO`)**.
  - Mixed natively into `crates/core/runtime`'s **16-tap+ SIMD windowed-Sinc 48 kHz DRC resampler**.
- **Cartridge Loader & Persistence**:
  - **`.lnx`** (64-byte header: bank0/bank1 page sizes, rotation flag, EEPROM type, `AUDIN` bankswitching) and **`.o` / `.lyx`** (homebrew executables).
  - **Cartridge Serial EEPROM**: `93C46` / `93C56` / `93C66` / `93C76` / `93C86` (8-bit & 16-bit modes) persisted automatically to OPFS (2s debounced flush + `BroadcastChannel` multi-tab lock guard).
  - **ComLynx UART Stub**: Local loopback/idle stub (networked multi-instance ComLynx deferred to the separate Platform v2 Track).
- **Clean-Room HLE Boot Default + Optional BYO Boot ROM**:
  - Clean-room HLE boot loads initial `.lnx`/`.o` cartridge boot directories directly into RAM with zero proprietary ROMs or cryptographic keys.
  - Optional local BYO Boot ROM slot (`lynx-boot`, 512 B) cleanly overrides HLE when mounted.

---

## 4. Inputs, Rewind, Cheats & TUI

- **Inputs (128B `InputFrame`)**: `1P` Lynx controls (`D-Pad` with automatic **Left-90° / Right-90° TATE axis remapping**, `A`, `B`, `Option 1`, `Option 2`, `Pause`, plus hardware screen-flip combo) + responsive neutral MIT SVG touch overlay adapting automatically to landscape and TATE orientations.
- **Rewind, Movie & Cheats**: 1-frame stride Dirty-Page XOR+`lz4` Rewind (`< 0.10 ms/frame` over `64 KiB` RAM), `WMOV` v2 movies, zero-overhead Raw RAM cheats.
- **TUI / `DebugInspector`**: 65SC02 register/disassembly & `MAPCTL` inspector, Suzy SCB linked-list / scaling / collision-buffer viewer, Mikey timer / palette / TATE orientation inspector, 4-channel LFSR/PCM stereo scope, breakpoints & 6502 GDB-stub.

---

## 5. Strict Phase 21 Verification & Exit Criteria (`sys-lynx`)

1. **Tier 1 (CPU / Math / Audio)**: `cpu-6502` (65SC02 opcodes & cycle timing), Suzy 16×16 hardware multiply/divide math unit, Mikey timers, and 4-channel LFSR/PCM stereo audio unit suites 100% pass.
2. **Tier 2 (Manifest-Fetched Open Test Suites)**: Open Atari Lynx 65SC02, Suzy SCB scaling/tilting/stretching/collision, Mikey HBlank palette splits, Lynx II stereo panning, and `.lnx`/`.o`/EEPROM homebrew test suites pass in CLI CI.
3. **Tier 3 (Determinism & Oracle)**: Bit-exact 2D pixel, audio, SaveState split-run, Rewind round-trip, and CLI↔WASM parity verified; `wasmulator compare` passes local oracle checks.
4. **Performance**: Web Worker **≤ 3.0 ms**, CLI **≥ 20× realtime**, gzipped `wasmulator-lynx.wasm` **≤ 350 KiB**, SaveState ≤ 2 ms, compliance/SBOM green.
5. **Functional-Category Local QA Checklist** *(local developer verification; zero commercial titles/hashes committed)*:
   - **Pseudo-3D Scaled Action / Racing Showcase**: Smooth 60fps Suzy hardware sprite scaling, tilting, and stretching with multiply/divide acceleration and accurate hardware collisions.
   - **Vertical TATE Orientation Cartridge**: Automatic Left-90° / Right-90° screen rotation from `.lnx` header with remapped D-Pad axes and responsive vertical touch controls.
   - **HBlank Palette Splits & Lynx II Stereo PCM**: >16 simultaneous colors via `TIM0` HBlank updates paired with Lynx II stereo panning and 8-bit PCM voice playback.
   - **Clean-Room HLE Boot & Cartridge EEPROM Persistence**: Instant `.lnx` / `.o` boot with zero BYO ROMs mounted and `93Cxx` EEPROM saves surviving browser reloads.
