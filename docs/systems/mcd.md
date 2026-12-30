# System Specification: Sega Mega-CD / Sega CD (`crates/systems/sys-mcd`)

- **Target Phase**: Phase 19 (Post-v1 Expansion Wave 2 — Strict Single Phase Gate; Promoted Independent `.wasm` Module Reusing [`sys-md`](md.md) Core Library, Phase 8 `cdrom-drive`, & Phase 19 `sound-rf5c68` Alongside [`sys-fmtowns`](fmtowns.md))
- **Reserved `SystemId`**: `31` (`"mcd"`)
- **WASM Artifact**: `wasmulator-mcd.wasm` (`wasm32-unknown-unknown + simd128`, gzipped budget **≤ 650 KiB**; kept independent so base `wasmulator-md.wasm` stays lean at **≤ 450 KiB**)
- **Web Frame Budget**: **≤ 6.0 ms** (hard ceiling 10.0 ms; CLI native ≥ 10× realtime / ≥ 600 FPS)
- **Determinism Class**: 2D Bit-Exact Determinism (pixels, 48 kHz audio, and SaveState bytes bit-identical across CLI & WASM)
- **Native Frame Rate**: NTSC `53693175 / (3420 * 262) ≈ 59.9227 Hz` / PAL `53203424 / (3420 * 313) ≈ 49.7015 Hz` (auto-detected from disc region header or user profile)
- **Display & Calibration**: `320 × 224` (H40) / `256 × 224` (H32) progressive or `×448` interlaced Mode 2 (`4:3` DAR, Bob/Weave deinterlacing, optional composite/dither blend toggle)
- **BIOS / Firmware**: **Clean-Room HLE CD Boot Stub default** + optional local **BYO Mega-CD BIOS (`mcd-bios-jp`, `mcd-bios-us`, `mcd-bios-eu`, 128 KiB each)** (**zero proprietary BIOS bytes or keys in Git**)

---

## 1. Reused `sys-md` Core Library & Second M68k Sub-CPU (`crates/chips/cpu-m68k`)

`sys-mcd` compiles as a standalone `.wasm` module reusing the Phase 11 [`sys-md`](md.md) engine as a Rust library alongside a second `cpu-m68k` instance — keeping base `wasmulator-md.wasm` (**≤ 450 KiB**) completely lean with zero optical or PCM overhead:

- **Reused Mega Drive Base (`sys-md` Core Library, Phase 11)**:
  - Main **`crates/chips/cpu-m68k`** (Motorola 68000 @ `7.67045 MHz` NTSC / `7.60049 MHz` PAL), **`crates/chips/cpu-z80`** (@ `3.579545 MHz`), Yamaha YM7101 MD VDP, **`crates/chips/sound-opn`** (YM2612 OPN2), and **`crates/chips/sound-sn76489`** (DCSG PSG).
- **Second `cpu-m68k` Sub-CPU @ `12.5 MHz`**:
  - Reuses Phase 11 **`crates/chips/cpu-m68k`** (`#![no_std]`, `#![forbid(unsafe_code)]`) running at `12.5 MHz` over `512 KiB` Program RAM (**PRG-RAM**, bank-switched in `128 KiB` windows into Main 68k space when Sub-CPU bus is requested), `256 KiB` shared **Word RAM**, 12-bit Stopwatch, programmable Sub-CPU Timer (`INT3`), and full Level 1–6 Sub-CPU interrupt controller (`GFX`, `MDINT`, `TIMER`, `CDD`, `CDC`, `SUBCODE`).
- **Gate Array IPC & Word RAM Arbitration**:
  - Deterministic Main↔Sub 68k communication flags (`COMFLAGS`), `16`-byte command/status mailboxes (`COMCMD0`–`COMCMD7`, `COMSTAT0`–`COMSTAT7`), Sub-CPU reset/bus-request control, `128 KiB` BIOS ROM window, and cycle-paced **Word RAM** ownership switching between **`2M` Mode** (single `256 KiB` ping-pong bank) and **`1M` Mode** (dual `128 KiB` banks swapped atomically between Main and Sub 68k).

---

## 2. Mega-CD ASIC Graphics Rotation / Scaling Stamp Engine

- **Custom Gate Array Affine Stamp Blitter (`simd128` accelerated)**:
  - Operates directly on `256 KiB` Word RAM in **`2M` Mode**, reading stamp definitions (`16×16` or `32×32` pixel tiles) arranged across `256×256` or `4096×4096` **Stamp Maps** (with H/V flip, 90°/180°/270° rotation, and wrap/clip boundary modes) and writing rotated/scaled output directly into a Mega Drive VDP cell-ordered **Image Buffer**.
  - **Per-Scanline Trace Vector Table**: Consumes `(X_start, Y_start, ΔX, ΔY)` fixed-point affine trace vectors per destination scanline to produce perspective 3D floors, curved roads, zooming/rotating bosses, and full-screen affine planes, asserting `INT1` (`GFX` completion IRQ) with accurate cycle pacing.
- **Font Color Expansion & `1M` Cell Swizzling**:
  - Hardware 1bpp-to-4bpp Font/Color Data generator (`$FF804C`–`$FF8056`) and **`1M` Word RAM** linear-bitmap-to-VDP-tile hardware address swizzling for high-bandwidth FMV and animated sprite streaming into MD VDP VRAM.

---

## 3. Optical CD-ROM (`cdrom-drive`), `sound-rf5c68` PCM, Persistence & Clean-Room Boot

- **Optical CD-ROM Drive (Reuses Phase 8 `crates/chips/cdrom-drive`)**:
  - Streams **`.cue/.bin`** and **`.chd`** (100% MIT/Apache-2.0 pure-Rust compressed hunks) instantaneously over synchronous `BlockStorage` (`FileReaderSync` 0-copy drop-in or optional OPFS Pin + 64 KiB LRU), supporting multi-disc hot-swap (`.m3u` / `mount_media`).
  - **CDD & CDC (Sanyo LC89510) Controllers**: Clean-room CDD serial drive state machine (`1×` `75 Hz` sector cadence, TOC, subcode, seek/play/pause), CDC `16 KiB` sector ring buffer, header/ECC status, and DMA transfers targeting PRG-RAM, Word RAM, PCM Wave RAM, or Main 68k host port.
- **Reused 8-Channel PCM Audio (`crates/chips/sound-rf5c68`, Phase 19 FM Towns) + CD-DA**:
  - Reuses Phase 19 **`crates/chips/sound-rf5c68`** in Mega-CD **Ricoh RF5C164** mode: 8-channel 8-bit sign-magnitude PCM synthesizer with `64 KiB` banked Wave RAM (`4 KiB` windows), per-channel 16-bit frequency step, loop address, `$FF` loop-stop sentinel, and independent L/R stereo panning.
  - Mixed natively with Red Book **CD-DA** stereo playback (including hardware CDD volume/fader attenuation), Mega Drive `sound-opn` (YM2612), and `sound-sn76489` (PSG) into `crates/core/runtime`'s **16-tap+ SIMD windowed-Sinc 48 kHz DRC resampler**.
- **Backup RAM Persistence & Clean-Room HLE CD Boot Stub**:
  - Internal **`8 KiB` Backup RAM (BRAM)** plus selectable **`128 KiB` Backup RAM Cartridge** formatted and persisted automatically to OPFS (2s debounced flush + `BroadcastChannel` multi-tab lock guard).
  - **Clean-Room HLE CD Boot Stub**: Implements clean-room IP/SP disc bootstrap, PRG-RAM/Word RAM setup, and documented `_CDBIOS` / `_CDBOOT` / BRAM entry stubs so open homebrew and compatible disc images boot cleanly with zero proprietary ROMs.
  - Optional local **BYO Mega-CD BIOS** (`mcd-bios-jp`, `mcd-bios-us`, `mcd-bios-eu`, auto-selected by disc region or user profile) seamlessly overrides HLE for maximum retail software compatibility.

---

## 4. Inputs, Rewind, Cheats & TUI

- **Inputs (128B `InputFrame`)**: Reuses `sys-md` **2P / 4P** 3-button and **6-button (`A/B/C/X/Y/Z/Mode/Start`)** pads + responsive neutral MIT SVG virtual touch controls.
- **Rewind, Movie & Cheats**: Adaptive Dirty-Page XOR+`lz4` Rewind (stride 1–4 over `512 KiB` PRG-RAM + `256 KiB` Word RAM + `64 KiB` PCM RAM + `64 KiB` Main RAM + MD VRAM/Z80 RAM, 64 MiB cap), `WMOV` v2 movies, zero-overhead Raw RAM & Action Replay cheats.
- **TUI / `DebugInspector`**: Triple-CPU (Main `cpu-m68k`, Sub `cpu-m68k`, `cpu-z80`) register/disassembly views, Gate Array COMM / Word RAM (`1M`/`2M`) & ASIC Stamp Map/Trace Vector inspector, CDD/CDC sector & DMA telemetry, RF5C68 8-ch PCM + CD-DA + YM2612 + PSG monitor, breakpoints & M68k GDB-stub.

---

## 5. Strict Phase 19 Verification & Exit Criteria (`sys-mcd`)

1. **Tier 1 (CPUs / ASIC / Audio / Optical)**: Dual `cpu-m68k`, `cpu-z80`, Phase 19 **`sound-rf5c68`**, `sound-opn`, `sound-sn76489`, Phase 8 **`cdrom-drive`** (`.cue/.bin/.chd`), Word RAM `1M`/`2M`, CDC/CDD DMA, and ASIC affine stamp blitter unit suites 100% pass.
2. **Tier 2 (Manifest-Fetched Open Test Suites)**: Open Mega-CD homebrew test suites exercising Main↔Sub 68k COMM sync, Word RAM `1M`/`2M` banking, ASIC stamp rotation/scaling trace vectors, RF5C68 8-ch PCM, CDC sector DMA, Red Book CD-DA playback, and BRAM pass in CLI CI.
3. **Tier 3 (Determinism & Oracle)**: Bit-exact 2D pixel, 48 kHz audio, SaveState split-run, Rewind round-trip, and CLI↔WASM parity verified; `wasmulator compare` passes local oracle checks.
4. **Performance**: 700 MiB `.chd`/`.cue` boots instantaneously via `FileReaderSync` without OOM; Web Worker **≤ 6.0 ms**, CLI **≥ 10× realtime**, gzipped `wasmulator-mcd.wasm` **≤ 650 KiB** (while base `wasmulator-md.wasm` stays **≤ 450 KiB**), SaveState ≤ 20 ms, compliance/SBOM green.
5. **Functional-Category Local QA Checklist** *(local developer verification; zero commercial titles/hashes committed)*:
   - **ASIC Affine Rotation / Scaling Action or Racing**: Per-scanline Trace Vector floor/sprite scaling in `2M` Word RAM mode composited with 60fps Mega Drive VDP layers within ≤ 6.0 ms.
   - **Continuous FMV / `1M` Cell-Remap Streaming**: Sustained CDC sector DMA into `1M` Word RAM with synchronized RF5C68 PCM and CD-DA playback (zero audio underruns or frame drops).
   - **Red Book CD-DA + 8-Channel RF5C68 PCM Soundtrack**: Clean CDD track seeking, hardware fade-out/in, and simultaneous YM2612 + PSG + RF5C68 + CD-DA audio mixing.
   - **Internal `8 KiB` BRAM + `128 KiB` RAM Cart Persistence & HLE/BYO Parity**: Verified BRAM save/reload across browser restarts and clean parity between HLE CD boot stub and local BYO BIOS (`mcd-bios-jp`, `mcd-bios-us`, `mcd-bios-eu`).
