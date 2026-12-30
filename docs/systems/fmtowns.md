# System Specification: Fujitsu FM Towns (`crates/systems/sys-fmtowns`)

- **Target Phase**: Phase 19 (Post-v1 Wave 2 Expansion — Strict Single Phase Gate; Completes the Japanese Big-4 Retro PCs [PC-8801, X68000, PC-9801, FM Towns] & Introduces Shared `crates/chips/sound-rf5c68`; Ships Alongside [`sys-dos`](dos.md))
- **Reserved `SystemId`**: `24` (`"fmtowns"`)
- **WASM Artifact**: `wasmulator-fmtowns.wasm` (`wasm32-unknown-unknown + simd128`, gzipped budget **≤ 1.7 MiB**, including embedded compressed JIS Kanji font)
- **Web Frame Budget**: **≤ 14.0 ms** (hard ceiling 16.0 ms; CLI native ≥ 5× realtime / ≥ 300 FPS; **Stage 2 `crates/core/jit-wasm` allowed**)
- **Determinism Class**: 2D Bit-Exact Determinism (pixels, 48 kHz audio, and SaveState bytes bit-identical across CLI & WASM, and identical across Stage 1 IR & Stage 2 `core/jit-wasm`)
- **Native Frame Rate**: Programmable Towns CRTC (`59.94 Hz` / `60.0 Hz` standard 15/24/31 kHz raster modes, configurable vertical timing)
- **Display & Calibration**: Dual-layer Towns CRTC up to `640 × 480` (`256×240`, `320×240`, `512×240`, `640×400`, `640×480` across 16 / 256 / 32,768 colors), `4:3` DAR, optional 15/31 kHz scanline shader
- **BIOS / Firmware**: **Full Clean-Room HLE Towns BIOS / Towns OS Boot Stub + Embedded Permissive JIS Kanji Font (`crates/chips/jis-font`)** enabling out-of-the-box boot of open homebrew and compatible Towns software + optional local **BYO ROM slots (`fmtowns-sys`, `fmtowns-dos`, `fmtowns-f20`, `fmtowns-fnt`)** (**zero proprietary ROM bytes in Git**)

---

## 1. Reused 80386DX CPU (`crates/chips/cpu-x86`) & FM Towns Chipset

- **100% Reused Tier 1 CPU (`crates/chips/cpu-x86`, Phase 13)**: `#![no_std]`, `#![forbid(unsafe_code)]`, zero `dyn` in hot loops.
- **Hardware Profiles**:
  - **`FmTowns16`**: 80386DX @ `16 MHz` (Model 2 / 20F class), `2–6 MiB` RAM.
  - **`FmTowns20`**: 80386DX @ `20 MHz` (II CX / HG class), `4–10 MiB` RAM.
  - **`FmTowns33`**: **80386DX @ `33 MHz` + 80387 x87 FPU**, up to `16–32 MiB` Extended RAM.
  - Full 32-bit flat/segmented protected mode (32-bit DOS-extender & Towns OS workloads), hardware paging (`CR0`–`CR3` / TLB integrated with Fastmem Dirty-Page tables), `V86` mode, and FM Towns 32-bit physical memory windows (`$80000000`+ VRAM / Sprite RAM / ROM mappings).
- **Two-Stage Execution (`BlockExecutor` + Shared `crates/core/jit-wasm`)**:
  - Stage 1 Decoded IR Superblock interpreter (always used in CLI).
  - Escalates seamlessly to shared ISA-agnostic **`crates/core/jit-wasm`** dynamic WASM-JIT for heavy 32-bit 386DX workloads to stay within the **≤ 14.0 ms** Web Worker budget.
- **FM Towns Chipset**: Dual i8259A PIC (`16` IRQs covering VSYNC, Timer, CDC CD-ROM, SCSI, FM/PCM), i8253 PIT, **μPD71071 4-channel 16-bit DMAC** (FDD, SCSI, CD-ROM, audio), Ricoh RF5C01 RTC, battery-backed CMOS RAM (OPFS persisted), and Towns system I/O control ports.

---

## 2. Dual-Layer FM Towns CRTC & 1024-Sprite Hardware Engine

- **Dual-Layer Programmable CRTC (`512 KiB` VRAM, `simd128` compositing)**:
  - Two independent display layers (**Page 0** & **Page 1**) featuring independent X/Y hardware scroll, independent horizontal/vertical **integer page zoom (`1×`–`16×`)**, selectable per-page bit depths (`16-color` 4bpp with 24-bit analog palette, `256-color` 8bpp, or `32,768-color` 15-bit direct RGB555), and configurable layer priority & transparency keying.
  - Supports high-resolution single-page **`640 × 480` 256-color** and dual-layer `256×240` / `320×240` / `512×240` / `640×400` modes with raster line-compare (`HSYNC`/`VSYNC`) interrupts.
- **1024-Sprite Hardware Sprite Engine (`128 KiB` Sprite RAM)**:
  - Up to **`1,024` hardware 16×16 sprites** (16-color indexed or 32,768-color direct RGB555) rendered into the Page 1 sprite buffer with automatic double-buffering, H/V flip, offset/half-scale controls, and accurate sprite-transfer busy timing.

---

## 3. New Audio (`crates/chips/sound-rf5c68`), Reused `sound-opn`, Storage & Clean-Room HLE Towns BIOS

- **New Tier 1 Audio Crate (`crates/chips/sound-rf5c68`)** *(directly reusable for optional Mega-CD audio on the Platform v2 Track)*:
  - `#![no_std]`, `#![forbid(unsafe_code)]`, zero `dyn` in hot loops.
  - Clean-room **Ricoh RF5C68** 8-channel 8-bit sign-magnitude PCM synthesizer with `64 KiB` banked Wave RAM (4 KiB windows), per-channel 16-bit frequency step, loop address & `$FF` loop-stop sentinel handling, and independent L/R stereo envelope panning.
- **Reused FM & Optical Audio**:
  - Reuses Phase 10 **`crates/chips/sound-opn`** in **YM2612 (OPN2)** 6-channel FM + Timer IRQ mode alongside Red Book **CD-DA** stereo playback from `cdrom-drive`, mixed with RF5C68 PCM and PIT beeper into `crates/core/runtime`'s **16-tap+ SIMD windowed-Sinc 48 kHz DRC resampler**.
- **Optical, Floppy & CoW OPFS SCSI HDD Storage**:
  - **CD-ROM Boot**: Reuses Phase 8 **`crates/chips/cdrom-drive`** (`.cue/.bin` & `.chd` via `FileReaderSync` 0-copy instant boot or pinned OPFS + 64 KiB LRU, Towns CDC command controller, Mode 1 data + Red Book CD-DA).
  - **Dual 3.5" FDD**: Reuses Phase 10 **`fdc-disk` μPD765A** supporting writable **`.bin` / `.d88` / `.fdi`** images with debounced OPFS persistence and hot-swap.
  - **SCSI HDD (`.hdi` / `.hd0`, `>64 MiB`)**: Phase 12 **`wasmulator-runtime::CowBlockStorage`** immutable base + sparse Copy-on-Write OPFS block overlay (2s debounced flush + `BroadcastChannel` multi-tab lock guard).
- **Full Clean-Room HLE Towns BIOS / Towns OS Boot Stub + Embedded `jis-font`**:
  - Clean-room HLE Towns BIOS / Towns OS IPL boot stub (`$FFFC0000`+) paired with embedded Phase 10 **`crates/chips/jis-font`** mapped into Towns Kanji ROM windows so open homebrew and compatible CD-ROM/FDD software boot out of the box with zero proprietary ROMs.
  - Optional local BYO ROM slots (`fmtowns-sys`, `fmtowns-dos`, `fmtowns-f20`, `fmtowns-fnt`) seamlessly override HLE when mounted.

---

## 4. Inputs, Rewind, Cheats & TUI

- **Inputs (128B `InputFrame`)**: Full FM Towns JIS/Intl keyboard matrix (128-key matrix via Towns keyboard serial controller), **`2P` Towns Pad** (standard 2-button & **6-button** Towns Pad with Run/Select), FM Towns 2-button Bus Mouse + responsive neutral MIT SVG touch controls.
- **Rewind, Movie & Cheats**: Adaptive Dirty-Page XOR+`lz4` Rewind (stride 4–8 over 2–32 MiB RAM, 64 MiB cap), `WMOV` v2 movies, zero-overhead Raw RAM cheats.
- **TUI / `DebugInspector`**: 80386DX/x87 register, descriptor/page-table & disassembly views, dual-layer CRTC Page 0/Page 1/1024-Sprite toggles & zoom/palette inspector, YM2612 + RF5C68 8-ch PCM + CD-DA audio monitor, CDC/FDD/SCSI CoW dirty-block telemetry, x86 GDB-stub.

---

## 5. Strict Phase 19 Verification & Exit Criteria (`sys-fmtowns`)

1. **Tier 1 (CPU / Audio / Storage)**: `cpu-x86` (80386DX + x87, bit-identical across Stage 1 IR & Stage 2 `core/jit-wasm`), **`crates/chips/sound-rf5c68`** (8-ch PCM/loop/panning/64 KiB wave RAM), `sound-opn` (YM2612), `cdrom-drive`, `fdc-disk` μPD765A, `jis-font`, and `CowBlockStorage` unit/regression suites 100% pass.
2. **Tier 2 (Manifest-Fetched Open Test Suites)**: Open FM Towns 386 flat-mode, dual-layer CRTC/zoom/priority, 1024-sprite engine, YM2612 + RF5C68 audio, CDC CD-ROM boot, FDD/SCSI, and HLE Towns BIOS test suites pass in CLI CI.
3. **Tier 3 (Determinism & Oracle)**: Bit-exact 2D pixel, audio, SaveState split-run, Rewind round-trip, and CLI↔WASM parity verified; `wasmulator compare` passes local oracle checks.
4. **Performance**: Web Worker **≤ 14.0 ms** (engaging `core/jit-wasm` for heavy 386 workloads), CLI **≥ 5× realtime**, gzipped `wasmulator-fmtowns.wasm` **≤ 1.7 MiB** (incl. embedded `jis-font`), SaveState ≤ 50 ms, compliance/SBOM green.
5. **Functional-Category Local QA Checklist** *(local developer verification; zero commercial titles/hashes committed)*:
   - **Arcade-Class 2D Action / Fighting CD-ROM**: Dual-layer CRTC with independent page zoom, dense `1024`-sprite RAM throughput, and synchronized YM2612 FM + 8-ch RF5C68 PCM + CD-DA playback at full 60fps.
   - **High-Color (`32,768`-Color / `640×480` 256-Color) Adventure / RPG**: Crisp RGB555/256-color artwork, embedded `jis-font` Kanji rendering, and persistent FDD/CMOS saves in OPFS.
   - **CoW OPFS SCSI HDD (`.hdi`/`.hd0`) & Multi-Disc CD-ROM**: Instant `FileReaderSync` `.chd`/`.cue` boot and writable SCSI HDD overlay persisting across browser reloads.
   - **Clean-Room HLE Towns BIOS & BYO ROM Parity**: Out-of-the-box boot via HLE BIOS + embedded `jis-font` with zero BYO ROMs, plus clean full-OS override when local BYO ROM slots (`fmtowns-sys`, `fmtowns-dos`, `fmtowns-f20`, `fmtowns-fnt`) are mounted.
