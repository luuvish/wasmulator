# System Specification: IBM PC / MS-DOS (`crates/systems/sys-dos`)

- **Target Phase**: Phase 19 (Post-v1 Wave 2 Expansion — Strict Single Phase Gate; Reuses Phase 13 `cpu-x86`, Phase 10 `fdc-disk`, Phase 12 `CowBlockStorage`, Phase 8 `cdrom-drive`, & Phase 2 `sound-opl4`; Ships Alongside [`sys-fmtowns`](fmtowns.md))
- **Reserved `SystemId`**: `23` (`"dos"`)
- **WASM Artifact**: `wasmulator-dos.wasm` (`wasm32-unknown-unknown + simd128`, gzipped budget **≤ 1.4 MiB**)
- **Web Frame Budget**: **≤ 12.0 ms** (hard ceiling 16.0 ms; CLI native ≥ 5× realtime / ≥ 300 FPS; **Stage 2 `crates/core/jit-wasm` allowed**)
- **Determinism Class**: 2D Bit-Exact Determinism (pixels, 48 kHz audio, and SaveState bytes bit-identical across CLI & WASM, and identical across Stage 1 IR & Stage 2 `core/jit-wasm`)
- **Native Frame Rate**: Programmable CRTC (`70.086 Hz` VGA 400-line text & Mode 13h / `59.94 Hz` CGA, EGA & VGA 480-line / `56–75 Hz` VESA SVGA modes)
- **Display & Calibration**: CGA (`320×200` / `640×200`, optional NTSC composite color toggle), EGA (`320×200` / `640×350`), VGA (`320×200` Mode 13h, `320×240` Mode X, `640×480` 16-color, `80×25` text), and **SVGA VESA VBE 2.0** (up to `640×480` / `800×600` 256-color linear framebuffer), `4:3` DAR
- **BIOS / Firmware**: **Full Clean-Room HLE PC BIOS & DOS Kernel (`INT 10h/13h/15h/16h/21h` + EMS/XMS/DPMI/MSCDEX) + Embedded Permissive CP437 Bitmap Font** enabling standalone `.exe`/`.com` & disk/CD DOS software to run out of the box with zero proprietary ROMs + optional local **BYO BIOS (`dos-bios`, `dos-vgabios`)** & bootable DOS floppy/HDD images (**zero proprietary ROM bytes in Git**)

---

## 1. Reused x86 CPU (`crates/chips/cpu-x86`) & IBM PC/AT Chipset

- **100% Reused Tier 1 CPU (`crates/chips/cpu-x86`, Phase 13)**: `#![no_std]`, `#![forbid(unsafe_code)]`, zero `dyn` in hot loops.
- **Hardware Profiles**:
  - **`PcXt8086`**: 8086/8088 @ `4.77`–`10 MHz`, `640 KiB` Conventional RAM (real-mode CGA/EGA software).
  - **`PcAt286`**: 80286 @ `8`–`16 MHz`, `1–4 MiB` RAM (16-bit protected mode, A20 gate, XMS/EMS).
  - **`Pc386Dx`**: **80386DX @ `20`–`40 MHz` + 80387 x87 FPU**, `4–64 MiB` Extended RAM (full 32-bit protected mode, 4 KiB hardware paging / TLB integrated with Fastmem Dirty-Page tables, `V86` mode, DPMI DOS-extender workloads).
- **Two-Stage Execution (`BlockExecutor` + Shared `crates/core/jit-wasm`)**:
  - Stage 1 Decoded IR Superblock interpreter (always used in CLI and for 8086/286 workloads).
  - Escalates seamlessly to shared ISA-agnostic **`crates/core/jit-wasm`** dynamic WASM-JIT for heavy 386 protected-mode / SVGA software to stay within the **≤ 12.0 ms** Web Worker budget.
- **IBM PC/AT Chipset**: Dual i8259A PIC (`IRQ 0–15`), i8253/i8254 PIT (system timer `IRQ 0`, refresh counter, PC Speaker channel 2), dual i8237A DMA (4 × 8-bit + 4 × 16-bit channels with 24-bit page registers for Sound Blaster & FDC), MC146818 CMOS/RTC, i8042 PS/2 controller + i8255 PPI, NS16550A UART (COM1/COM2 serial mouse), and AT IDE/ATAPI controller.

---

## 2. CGA / EGA / VGA & SVGA VESA VBE 2.0 Video Subsystem

- **CGA & EGA Compatibility**:
  - Motorola 6845 CRTC (`320×200` 4-color, `640×200` 2-color, tweaked `160×100` text, optional mathematical NTSC composite artifact-color decoder) and EGA 16-of-64 planar graphics (`320×200`, `640×350`).
- **Register-Accurate VGA (`simd128` accelerated)**:
  - Full Sequencer, CRTC, Graphics Controller (write modes 0–3, latches, bit mask, ALU/barrel shifter), Attribute Controller, and 18-bit DAC (`256` of `262,144` colors).
  - **Mode 13h** (`320×200` 256-color linear), **unchained planar Mode X** (`320×240`, page flipping, split-screen line compare, smooth horizontal pel panning), `640×480` 16-color planar, and **`80×25` text mode** using an embedded permissive **Public-Domain / CC0 / MIT CP437** bitmap font (8×8 / 8×14 / 8×16, plus full support for guest-loaded VGA soft-fonts).
- **SVGA VESA VBE 2.0**:
  - Clean-room VBE 2.0 banked & **Linear Framebuffer (LFB)** extended modes up to **`640×480` and `800×600` 256-color** (`2–4 MiB` VRAM, protected-mode banking & display-start interface).

---

## 3. Audio (`sound-opl4` + Sound Blaster 16), Storage & Clean-Room HLE BIOS / DOS Kernel

- **Audio**:
  - Reuses Phase 2 **`crates/chips/sound-opl4`** FM engine for **AdLib (YM3812 OPL2)** and **Sound Blaster Pro / SB16 (YMF262 OPL3)** stereo FM synthesis.
  - **Sound Blaster 16 DSP**: Clean-room 8-bit & 16-bit mono/stereo DMA PCM (single-cycle & auto-init DMA on 8/16-bit i8237A channels, ADPCM decode, CT1745 stereo mixer) + **i8253 PIT PC Speaker** + optional **MPU-401** UART-mode MIDI stub.
  - Mixed natively with CD-DA audio into `crates/core/runtime`'s **16-tap+ SIMD windowed-Sinc 48 kHz DRC resampler**.
- **Storage (Reuses Phase 10 `fdc-disk`, Phase 12 `CowBlockStorage`, & Phase 8 `cdrom-drive`)**:
  - **Dual 3.5"/5.25" FDD**: Phase 10 **`fdc-disk` μPD765A** supporting writable **`.img` / `.ima`** floppy images with debounced OPFS persistence and hot-swap.
  - **IDE HDD (`.img` / `.vhd`, `>64 MiB`)**: Instant 0-copy `FileReaderSync` or pinned OPFS base image wrapped in Phase 12 **`wasmulator-runtime::CowBlockStorage`** Copy-on-Write OPFS block overlay (2s debounced flush + `BroadcastChannel` multi-tab lock guard).
  - **CD-ROM**: Reuses Phase 8 **`crates/chips/cdrom-drive`** (`.cue/.bin` & `.chd` + Red Book **CD-DA** stereo playback).
  - **Direct Executable / Directory Mount**: Mounts standalone `.exe` / `.com` programs directly onto an emulated `C:\` FAT VFS with zero disk-image preparation.
- **Full Clean-Room HLE BIOS & DOS Kernel + Optional BYO BIOS**:
  - Clean-room HLE PC BIOS (`INT 10h` VGA/VBE, `INT 13h` disk I/O, `INT 15h` extended memory, `INT 16h` keyboard, `INT 1Ah` RTC) and **HLE DOS Kernel** (`INT 21h` file/memory/process services, `INT 33h` mouse, **EMS 4.0**, **XMS 3.0**, **DPMI 0.9**, and **MSCDEX**) enable standalone `.exe`/`.com` & disk/CD DOS software to run out of the box with zero proprietary ROMs.
  - Optional local BYO BIOS slots (`dos-bios`, `dos-vgabios`) and user-supplied bootable DOS disk/HDD images cleanly bypass HLE when full real-mode OS boot is preferred.

---

## 4. Inputs, Rewind, Cheats & TUI

- **Inputs (128B `InputFrame`)**: Full Intl/US PC keyboard matrix (128-key matrix mapping XT/AT scan codes incl. function keys, arrows, Tenkey, Ctrl/Alt/Shift), **PS/2 (i8042)** and **Serial (COM1)** Mouse (+ HLE `INT 33h` hook), **`2P` Analog/Digital Gameport (`$201`)** joystick (mapped from `InputFrame` analog axes `LX`/`LY` + buttons) + responsive neutral MIT SVG touch controls.
- **Rewind, Movie & Cheats**: Adaptive Dirty-Page XOR+`lz4` Rewind (stride 4–8 over 1–64 MiB RAM, 64 MiB cap), `WMOV` v2 movies, zero-overhead Raw RAM cheats.
- **TUI / `DebugInspector`**: 8086/286/386/x87 register, GDT/LDT/IDT/page-table & disassembly views, CGA/EGA/VGA/VBE register & palette inspector, OPL2/OPL3/SB16/PC-Speaker monitor, HLE `INT 21h`/DPMI trace view, FDD/HDD CoW dirty-block telemetry, x86 GDB-stub.

---

## 5. Strict Phase 19 Verification & Exit Criteria (`sys-dos`)

1. **Tier 1 (CPU / Audio / Storage)**: `cpu-x86` (`SingleStepTests/8088`, `8086`, `80286`, `80386` protected mode/paging/V86 + x87 FPU, bit-identical across Stage 1 IR & Stage 2 `core/jit-wasm`), `sound-opl4` (OPL2/OPL3), SB16 DMA DSP, μPD765A FDD, `CowBlockStorage`, and `cdrom-drive` unit/regression suites 100% pass.
2. **Tier 2 (Manifest-Fetched Open Test Suites)**: Open CGA/EGA/VGA (Mode 13h, Mode X split-screen/pel-pan, CP437 text), SVGA VBE 2.0 LFB, OPL2/OPL3/SB16 audio, PIT/PIC/DMA, and clean-room HLE BIOS/DOS (`INT 10h/13h/15h/16h/21h`, EMS/XMS/DPMI/MSCDEX) test suites pass in CLI CI.
3. **Tier 3 (Determinism & Oracle)**: Bit-exact 2D pixel, audio, SaveState split-run, Rewind round-trip, and CLI↔WASM parity verified; `wasmulator compare` passes local oracle checks.
4. **Performance**: Web Worker **≤ 12.0 ms** (engaging `core/jit-wasm` for heavy 386/SVGA workloads), CLI **≥ 5× realtime**, gzipped `wasmulator-dos.wasm` **≤ 1.4 MiB**, SaveState ≤ 50 ms, compliance/SBOM green.
5. **Functional-Category Local QA Checklist** *(local developer verification; zero commercial titles/hashes committed)*:
   - **Real-Mode Mode X / VGA Action with AdLib & SB16**: Smooth 70 Hz unchained Mode X scrolling, split-screen status bar, OPL2/OPL3 FM music, and 8/16-bit DMA PCM sound effects.
   - **32-Bit Protected-Mode DOS-Extender / DPMI & SVGA Workload**: 386DX + x87 FPU software running via DPMI/XMS in Mode 13h or VBE 2.0 `640×480` 256-color LFB within ≤ 12.0 ms.
   - **CD-ROM MSCDEX & Writable CoW OPFS HDD (`.img`/`.vhd`)**: Instant `FileReaderSync` `.chd`/`.cue` disc boot with synchronized CD-DA playback and persistent HDD writes surviving browser reloads.
   - **Out-of-the-Box Standalone `.exe`/`.com` HLE Boot & Peripherals**: Direct execution via clean-room HLE BIOS/DOS kernel with embedded CP437 font, PS/2/Serial mouse, and 2P Gameport joystick with zero BYO ROMs mounted.
