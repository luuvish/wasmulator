# Wasmulator

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Rust 1.97+](https://img.shields.io/badge/Rust-1.97%2B-orange.svg?logo=rust&logoColor=white)](Cargo.toml)
[![WASM simd128](https://img.shields.io/badge/WASM-simd128-654FF0.svg?logo=webassembly&logoColor=white)](apps/web/package.json)
[![Systems: 31 Ready / 35 Planned](https://img.shields.io/badge/Systems-31%20Ready%20%2F%2035%20Planned-brightgreen.svg)](#supported-systems)
[![Clean-Room](https://img.shields.io/badge/Policy-Clean--Room-0f766e.svg)](docs/compliance/clean-room.md)

**Clean-room, MIT-licensed, performance-first multi-system emulation platform in Rust.** Run 31 classic consoles, handhelds, and computers in the browser via `wasm32 + simd128`, natively in your terminal, or at 64-bit native speed via the optional Local Native Server.

[Features](#features) · [Supported Systems](#supported-systems) · [Quick Start](#quick-start) · [Architecture](#architecture) · [Verification](#verification) · [Documentation](#documentation) · [한국어](#한국어-요약)

---

## Features

- **Per-System WebAssembly & Zero-Dep Web UI**: Independent `wasm32 + simd128` modules loaded dynamically by `apps/web` (Vite + Vanilla TS, `"dependencies": {}`) via unified `CoreInstance` (`WasmHybridCore` & `LocalServerCore`).
- **Hardware 3D (`1×–4×`) & Unified Host `wgpu`**: WebGPU-first (WebGL2 fallback) 3D pipelines (`NDS`, `PSP`, `PS1`, `N64`, `Dreamcast`, `Saturn`) and `.wshader.json` post shaders in-browser, mirrored natively by standalone `crates/host/renderer-wgpu` (Metal / Vulkan / DX12) with software fallback.
- **2-Backend JIT & Dual Local Native Server**: Stage 1 IR+SIMD to Stage 2A WASM-JIT (`crates/core/jit-wasm`) and Stage 2B **Cranelift** ARM64/x86-64 JIT (`crates/core/jit-native`), served over `LocalServerProtocol v1` by identical `wasmulator serve` and `npx @wasmulator/server` hosts.
- **Unified Platform Toolkit**: 48 kHz 16-tap+ SIMD Sinc audio DRC, Dirty-Page XOR+LZ4 Rewind, `.wstate` SaveStates, deterministic `.wmov` v2 movies, zero-overhead cheats, sparse CoW `WCOV` HDD overlays, `.chd`/`.cso` streaming, and 128B 4P input (Rumble, touch, mouse, Korean 2-bulsik KB).
- **Native CLI, Full Terminal TUI & GDB Stub**: Single Rust binary (`apps/cli`) with headless runner, benchmarks, oracle diff (`compare`), `ratatui` Terminal TUI (Kitty / Sixel / TrueColor half-block + 4 debug panels + optional `cpal` audio), and GDB RSP stub (`debug --gdb`).
- **Strict Clean-Room & Zero-Key MIT Policy**: Built strictly from public specs and open test suites with zero proprietary ROMs, BIOS dumps, or crypto keys—gated by pre-commit/CI checks, `deny.toml`, npm allowlists, and CycloneDX SBOMs.

---

## Supported Systems

**31 of 35** system engines are implemented and verified across `wasm32 + simd128`, native CLI/TUI, and the Local Native Server:

| System | Slug | Key Hardware & Features | Firmware / BIOS | Spec |
| --- | :---: | --- | --- | :---: |
| **NES** | `nes` | 6502 (2A03), scanline PPU, 5-ch APU, 20+ mappers (MMC5, VRC6/7, N163, 5B) | None required | [`nes.md`](docs/systems/nes.md) |
| **MSX / MSX2 / MSX2+** | `msx` | Z80A, TMS9918A/V9938/V9958, PSG/SCC+/OPLL/Y8950/OPL4, `.dsk`/`.cas`, 2-bulsik KB | C-BIOS + opt. BYO | [`msx.md`](docs/systems/msx.md) |
| **SNES** | `snes` | 65C816, Modes 0–7 & Pseudo-HiRes PPU, SPC700/S-DSP, 9 chips (SuperFX, SA-1, DSP-1–4, Cx4, S-DD1, OBC1) | HLE DSP + opt. BYO | [`snes.md`](docs/systems/snes.md) |
| **Nintendo DS** | `nds` | ARM946E-S + ARM7TDMI, dual 2D + `1×–4×` 3D & `DISPCAPCNT` RTT, touch/mic, loopback Wi-Fi | HLE + opt. BYO | [`nds.md`](docs/systems/nds.md) |
| **PlayStation Portable** | `psp` | Allegrex MIPS32/VFPU (`jit-wasm` & Cranelift), `1×–4×` GU 3D, UMD `.iso`/`.cso`, `ms0:/` OPFS, WebCodecs | HLE `sce*` *(no Kirk keys)* | [`psp.md`](docs/systems/psp.md) |
| **Game Boy Advance** | `gba` | ARM7TDMI @ 16.78 MHz, PPU Modes 0–5 + LCD gamma, 4-ch PSG + Direct Sound, SRAM/EEPROM/Flash/RTC | HLE + opt. `gba-bios` | [`gba.md`](docs/systems/gba.md) |
| **Game Boy / Color** | `gb` | Sharp SM83, scanline/mid-line PPU (`160×144`), 4-ch APU, MBC1–5/HuC1/MMM01 + RTC/Rumble | Fast-boot + opt. BYO | [`gb.md`](docs/systems/gb.md) |
| **PlayStation (PS1)** | `psx` | R3000A + GTE + PGXP, `1×–4×` 3D + dithering + RTT, 24-ch SPU + Reverb, `.cue`/`.chd`/`.m3u`, 4P DualShock | HLE + opt. `psx-bios` | [`psx.md`](docs/systems/psx.md) |
| **PC Engine / SGX / CD²** | `pce` | HuC6280, HuC6270 (dual VDC SGX) + VCE, 6-ch PSG + ADPCM/CD-DA, Arcade Card, 4P/6-button | HLE + opt. `pce-syscard` | [`pce.md`](docs/systems/pce.md) |
| **NEC PC-8801 (SR/MA)** | `pc88` | Dual Z80 (4/8 MHz + FDD), YM2203 OPN / YM2608 OPNA, μPD765A `.d88`/`.dsk`, `640×400` ALU, KB/Mouse | HLE + `jis-font` + opt. BYO | [`pc88.md`](docs/systems/pc88.md) |
| **Mega Drive / Genesis** | `md` | MC68000 + Z80, YM7101 VDP (Shadow/Highlight, DMA), YM2612 + SN76489, SSF2 + SVP, 4P 3/6-btn | None required | [`md.md`](docs/systems/md.md) |
| **SMS / GG / SG-1000** | `sms` | Z80, Mode 4 + TMS9918A VDP, GG 12-bit LCD, SN76489 stereo + YM2413 FM, multi-mapper + EEPROM | Direct boot + opt. BYO | [`sms.md`](docs/systems/sms.md) |
| **Sharp X68000 / X68030** | `x68k` | MC68000 (10/16 MHz) & MC68030 (25 MHz + PMMU + FPU), CRTC/Cynthia/Vicon, YM2151 OPM, `.xdf` + `WCOV` HDD | HLE + `jis-font` + opt. BYO | [`x68k.md`](docs/systems/x68k.md) |
| **NEC PC-9801 / PC-9821** | `pc98` | Clean-room x86 (V30/286/386DX + x87 + `jit-wasm`), dual μPD7220 GDC + PEGC, OPN/OPNA/CS4231, `WCOV` HDD + CD | HLE + `jis-font` + opt. BYO | [`pc98.md`](docs/systems/pc98.md) |
| **Nintendo 64** | `n64` | NEC VR4300i 64-bit MIPS III (`jit-wasm` & Cranelift), LLE/HLE RSP + WebGPU Compute LLE/HLE RDP (`1×–4×`), 4P Analog/Rumble | HLE PIF *(no CIC/PIF ROMs)* | [`n64.md`](docs/systems/n64.md) |
| **Sega Dreamcast** | `dc` | Hitachi SH-4 @ 200 MHz (`jit-wasm` & Cranelift), PowerVR2 `1×–4×` OIT + Modifier Volumes, AICA 64-ch + ARM7DI, `.gdi`/`.chd`, 4P Triggers/Rumble + VMU (`display_id = 1`) | HLE + opt. `dc-bios`/`dc-flash` | [`dc.md`](docs/systems/dc.md) |
| **Sega Saturn** | `saturn` | Dual Hitachi SH-2 @ 28.63 MHz (`jit-wasm` & Cranelift) + SCU DSP, VDP1 `1×–4×` `SHADER_SATURN_VDP1` + VDP2, 68EC000 + SCSP 32-ch, `.cue`/`.chd`/`.iso`, RAM/Backup Carts + 3D Pad | HLE + opt. `saturn-bios` | [`saturn.md`](docs/systems/saturn.md) |
| **Sega 32X** | `32x` | Reused `sys-md` (68000 + Z80 + MD VDP + YM2612/PSG) + Dual SH-2 @ 23.01 MHz (`jit-wasm` & Cranelift), SuperVDP Packed/Direct/RLE + PRI/Through mixing, dual PWM, 2P/4P 3/6-btn | HLE + opt. `32x-g`/`m`/`s` | [`32x.md`](docs/systems/32x.md) |
| **SNK Neo Geo (AES/MVS)** | `neogeo` | MC68000 @ 12 MHz + Z80A, LSPC2 (380 sprites, X/Y shrink, Fix, raster IRQ), YM2610 OPNB (FM+SSG+ADPCM-A/B), `>64 MiB` LRU streaming, AES MemCard / MVS NVRAM + RTC | HLE + opt. `neogeo-bios` *(unencrypted only)* | [`neogeo.md`](docs/systems/neogeo.md) |
| **Capcom CPS-1 / CPS-2** | `cps` | MC68000 @ 10/12/16 MHz + Z80A, CPS-A/B/2 PPU (Scroll 1–3, Rowscroll, Starfield, `90°/270°` TATE), YM2151 + OKI MSM6295 + HLE QSound, 2P/4P 6-btn, 93C46 EEPROM | None *(unencrypted only; zero XOR keys)* | [`cps.md`](docs/systems/cps.md) |
| **WonderSwan / Color** | `ws` | NEC V30MZ @ 3.072 MHz (`cpu-x86`), 224×144 @ 75.47 Hz PPU (4096-color, dynamic 90° TATE), 4-ch wavetable + Hyper Voice DMA, Bandai 2001/2003 + EEPROM/RTC, dual D-pad | Direct boot + opt. `ws-boot` | [`ws.md`](docs/systems/ws.md) |
| **Neo Geo Pocket / Color** | `ngp` | Toshiba TLCS-900/H @ 6.144 MHz + Z80A, K1GE/K2GE PPU (160×152, 4096 colors, 64 chained sprites), T6W28 stereo PSG + Dual DAC, Toshiba/AMD Flash saves + RTC | HLE + opt. `ngp-bios` | [`ngp.md`](docs/systems/ngp.md) |
| **Nintendo Virtual Boy** | `vb` | NEC V810 32-bit RISC @ 20 MHz (Bitstring + FPU), VIP 32-world dual-eye (384×224 @ 50.27 Hz; 2D Red/Gray, Anaglyph 3D, SBS 3D), VSU 6-ch stereo, dual D-pad, SRAM | None required | [`vb.md`](docs/systems/vb.md) |
| **IBM PC / MS-DOS** | `dos` | Clean-room x86 (8086/286/386DX + x87, `jit-wasm` & Cranelift), CGA/EGA/VGA (Mode 13h/X) + SVGA VBE 2.0 + CP437, OPL2/OPL3 + SB16 + PIT, `WCOV` HDD + FDD + MSCDEX CD | HLE BIOS/DOS + opt. `dos-bios`/`dos-vgabios` | [`dos.md`](docs/systems/dos.md) |
| **Fujitsu FM Towns** | `fmtowns` | 80386DX @ 16/20/33 MHz + x87 (`jit-wasm` & Cranelift), dual-layer CRTC (`640×480`, 16/256/32768 colors) + 1024 sprites, YM2612 + RF5C68 8-ch PCM + CD-DA, `WCOV` SCSI HDD + FDD/CD | HLE + `jis-font` + opt. `fmtowns-sys`/`dos`/`f20`/`fnt` | [`fmtowns.md`](docs/systems/fmtowns.md) |
| **Sega Mega-CD / Sega CD** | `mcd` | Reused `sys-md` (68000 + Z80 + MD VDP + YM2612/PSG) + Sub 68000 @ 12.5 MHz, ASIC stamp/rotation + Word RAM 1M/2M, RF5C68 8-ch PCM + CD-DA, `.cue`/`.chd`, Internal + Cart BRAM | HLE + opt. `mcd-bios-jp`/`us`/`eu` | [`mcd.md`](docs/systems/mcd.md) |
| **Commodore 64** | `c64` | MOS 6510 @ 0.985/1.023 MHz (`cpu-6502`), VIC-II 6569/6567R8 (`320×200` / `160×200`, 8 sprites, border open, FLI), MOS 6581/8580 SID (`sound-sid`), dual CIA 6526, `.d64`/`.g64`/`.t64`/`.tap`/`.prg`/EasyFlash `.crt`, 2P + 1351 mouse | HLE Kernal/BASIC + PETSCII + opt. `c64-kernal`/`basic`/`chargen`/`1541` | [`c64.md`](docs/systems/c64.md) |
| **Commodore Amiga 500/1200** | `amiga` | MC68000 (A500 OCS/ECS) & MC68020 (A1200 AGA) (`cpu-m68k`), Agnus/Alice Copper + 4-ch Blitter, Denise/Lisa (6/8 bitplanes, DPF, EHB, HAM6/HAM8), Paula 4-ch DMA + LED filter, dual CIA 8520, 4× `.adf` + `WCOV` `.hdf` HDD, Bus Mouse + CD32 pad | HLE Kickstart stub + opt. `amiga-kickstart` | [`amiga.md`](docs/systems/amiga.md) |
| **ColecoVision** | `coleco` | Z80A @ 3.58 MHz (`cpu-z80`), TMS9918A VDP (`256×192`, all 4 modes, 32 sprites), SN76489 + opt. SGM (`sound-psg` AY-3-8910 + 32 KiB RAM), MegaCart + 24C08/256 EEPROM, 2P 12-key keypad + Roller | HLE OS7 BIOS + opt. `coleco-bios` | [`coleco.md`](docs/systems/coleco.md) |
| **Atari 2600 / 7800** | `atari` | MOS 6507 & 6502C SALLY (`cpu-6502`), color-clock TIA (`HMOVE`/`VDEL`/15 collisions) + RIOT 6532 + 13 mappers (`DPC+`), MARIA (`160A–320D`, `DLI`) + cart POKEY, 2P Joystick/ProLine/Paddles, HSC + SaveKey | None required + opt. `a7800-bios` | [`atari.md`](docs/systems/atari.md) |
| **Atari Lynx** | `lynx` | WDC 65SC02 Mikey @ 4 MHz (`cpu-6502`), Suzy SCB sprite blitter (8.8 scale/tilt/collision) + 16×16 math, Mikey `160×102` 12-bit LCD (dynamic ±90° TATE), 4-ch LFSR/PCM Lynx II stereo, `.lnx`/`.o` + 93Cxx EEPROM | HLE Boot + opt. `lynx-boot` | [`lynx.md`](docs/systems/lynx.md) |

### Planned Roadmap (4 Remaining Systems — Wave 1 & Wave 2 Complete!)

| Track | Count | Planned Systems | Highlights & Target Runtime |
| --- | :---: | --- | --- |
| **Wave 3 Next-Gen 3D** *(Next Up: Phase 22 Nintendo 3DS Old+New; Dual `wasm32` + Local Server)* | 4 | [3DS Old+New (`3ds`)](docs/systems/3ds.md), [GameCube (`gc`)](docs/systems/gc.md), [PS2 (`ps2`)](docs/systems/ps2.md), [PS Vita (`vita`)](docs/systems/vita.md) | Dual `wasm32` + 64-bit Local Native Server (`wgpu` + Cranelift JIT, 60 fps gate); decrypted dumps only (zero 3DS AES/boot9 or Vita F00D keys) |

**Explicit Non-Goals**: PlayStation 3, Nintendo Switch, and Nintendo Wii are explicitly out of scope. See [`docs/PLAN.md`](docs/PLAN.md) and [`docs/systems/README.md`](docs/systems/README.md).

---

## Quick Start

**Prerequisites**:
- **Rust** `1.97+` with `rustup target add wasm32-unknown-unknown`
- **`wasm-bindgen-cli`** (`cargo install wasm-bindgen-cli --version 0.2.113`, matching `wasm-bindgen = "=0.2.113"` in `Cargo.toml`)
- **Node.js** `18+` (`apps/web` dev server and `@wasmulator/server`)
- **Python 3** (`3.11+`, stdlib-only, for open test-suite scripts)

### 1. Browser (Pure WebAssembly)

```bash
# Install dev tooling (Vite + TypeScript; zero runtime dependencies)
npm --prefix apps/web install

# Build any implemented engine (nes, msx, snes, nds, psp, gba, gb, psx, pce, pc88, md, sms, x68k, pc98, n64, dc, saturn, 32x, neogeo, cps, ws, ngp, vb, dos, fmtowns, mcd, c64, amiga, coleco, atari, lynx)
npm --prefix apps/web run build:wasm:nes
npm --prefix apps/web run build:wasm:psp

# Launch the Vite + Vanilla TypeScript web app
npm --prefix apps/web run dev
```

### 2. Browser + Local Native Server (`LocalServerProtocol v1`)

Pair `apps/web` with either identical host for 64-bit native speed, Cranelift JIT, standalone `wgpu` rendering, adaptive Tier A lossless Raw/LZ4 (`≤ 640×480`, `< 0.5 ms`) & Tier B `WebCodecs` H.264/AV1 (`> 640×480`), 48 kHz PCM audio, and 0-copy local file + drag-and-drop streaming:

```bash
# Build apps/web/dist first so --serve-web has the static web bundle ready
npm --prefix apps/web install && npm --prefix apps/web run build

# Pure Rust single-binary host (zero Node.js dependency)
cargo run --release -p wasmulator-cli -- serve --serve-web apps/web/dist --roms-dir ~/roms --saves-dir ~/saves

# Node.js napi-rs host from source (no prebuilt .node binaries in Git)
cargo build --release -p wasmulator-server-napi && node apps/server/bin/wasmulator-server.mjs --serve-web apps/web/dist --roms-dir ~/roms --saves-dir ~/saves
```

- **Zero-Rust npm CLI** *(once published to npm)*: `npx @wasmulator/server --serve-web --roms-dir ~/roms --saves-dir ~/saves`
- **Security & COOP/COEP**: `--serve-web` sends COOP/COEP headers for Safari, Chromium, and Firefox; both hosts enforce strict `127.0.0.1` loopback, a 128-bit single-use pairing token, `Host`/`Origin` allowlists, and jailed `--roms-dir`/`--saves-dir`/`--firmware-dir` paths. See [`apps/server/README.md`](apps/server/README.md) for the JS/TS `startServer()` API.

### 3. Native CLI, Full Terminal TUI & GDB Debugger

```bash
# Headless run with PNG frame & 48 kHz WAV export
cargo run --release -p wasmulator-cli -- run --system nes --media homebrew.nes --frames 180 --dump-frame out.png --dump-audio out.wav

# Full Terminal TUI (Kitty / Sixel / 24-bit TrueColor half-block; add --features tui-audio for live audio)
cargo run --release -p wasmulator-cli -- tui --system psp --media demo.pbp

# Native headless benchmark (JSON) & clean-room GDB Remote Serial Protocol stub
cargo run --release -p wasmulator-cli -- bench --system gba --media test.gba --frames 1200 --warmup 120
cargo run --release -p wasmulator-cli -- debug --system psx --media demo.psexe --gdb 127.0.0.1:2345
```

- Mount optional user-supplied local firmware via `--firmware <slot>=<path>` (e.g. `gba-bios`, `psx-bios`, `pce-syscard`, `x68k-ipl`, `pc98-bios`, `dc-bios`, `saturn-bios`, `32x-g`/`32x-m`/`32x-s`, `neogeo-bios`, `ws-boot`, `ngp-bios`, `dos-bios`, `fmtowns-sys`, `mcd-bios-jp`/`us`/`eu`, `c64-kernal`, `amiga-kickstart`, `coleco-bios`, `a7800-bios`, `lynx-boot`).
- Compile a single-system CLI rapidly with `--no-default-features --features sys-nes`.

---

## Architecture

**79 Rust workspace crates** across **4 acyclic tiers** + **3 apps** with clean `wasm <-> native` symmetry:

```text
+----------------------------------------------------------------------------+
| Tier 4: Applications (apps/web, apps/cli, apps/server)                     |
+----------------------------+-------------------------+---------------------+
| apps/web (Vite + TS)       | apps/cli (wasmulator)   | apps/server (Node)  |
| WasmHybrid OR LocalServer  | run, tui, bench, movie, | @wasmulator/server  |
| WebGPU/WebGL2, Audio, OPFS | compare, test-suite,    | npx CLI &           |
| (zero runtime deps)        | debug --gdb, serve      | startServer()       |
+---------+------------+-----+--------------+----------+----------+----------+
          |            |                    |                     |
          |     [ws://127.0.0.1]    in-process (Rust)        napi-rs FFI
          |  LocalServerProtocol v1   host/engine &       host/server-napi
          |     (-> host/server)       host/server                |
          |            |                    |                     |
          |            +-----------+        |                     |
          |                        |        |                     |
          |                   +----v--------v---------------------v----------+
          |                   | Tier 3: Native Host Stack (crates/host/, 4)  |
[Browser: wasm32 + simd128]   |  - server         WS/HTTP, auth, video/audio |
 core/wasm-abi + jit-wasm     |  - engine         31-sys factory & 0-copy IO |
          |                   |  - renderer-wgpu  standalone Metal/Vk/DX12   |
          |                   |  - server-napi    thin napi-rs FFI bindings  |
          |                   +----------------------+-----------------------+
          |                                          | 64-bit native
          |                                          | + core/jit-native
+---------v------------------------------------------v-----------------------+
| Tier 2: System Engines (crates/systems/ -- 31 implemented / 35 planned)    |
|  sys-nes, sys-msx, sys-snes, sys-nds, sys-psp, sys-gba, sys-gb, sys-psx,   |
|  sys-pce, sys-pc88, sys-md, sys-32x, sys-mcd, sys-sms, sys-x68k, sys-pc98, |
|  sys-n64, sys-dc, sys-saturn, sys-neogeo, sys-cps, sys-ws, sys-ngp,        |
|  sys-vb, sys-dos, sys-fmtowns, sys-c64, sys-amiga, sys-coleco, sys-atari,  |
|  sys-lynx                                                                  |
+-------------------------------------+--------------------------------------+
                                      | static Rust deps (zero dyn in loops)
+-------------------------------------v--------------------------------------+
| Tier 1: Reusable Silicon & Media (crates/chips/ -- 38 crates)              |
|  - 16 CPUs : 6502, z80, 65816, spc700, arm, mips-allegrex, sm83,           |
|              mips-r3000a, huc6280, m68k, x86, mips-vr4300i, sh4, sh2,      |
|              tlcs900h, v810                                                |
|  - 14 Sound: psg, opll, y8950, opl4, opn, opm, psp, psx-spu, sn76489,      |
|              aica, scsp, okim6295, rf5c68, sid                             |
|  -  8 Media: cdrom-drive, fdc-disk, jis-font, snes-coproc, psp-ge,         |
|              n64-rcp, dc-pvr2, saturn-vdp                                  |
+-------------------------------------+--------------------------------------+
                                      | pure platform contracts & runtime
+-------------------------------------v--------------------------------------+
| Tier 0: Core Platform (crates/core/ -- 5 crates)                           |
|  api, runtime, wasm-abi, jit-wasm (WASM-JIT), jit-native (Cranelift JIT)   |
+----------------------------------------------------------------------------+
```

Dependencies flow strictly downward (`Tier 4 -> Tier 3 -> Tier 2 -> Tier 1 -> Tier 0`): `crates/host/renderer-wgpu` depends only on `crates/core/api`, `crates/host/engine` carries zero `wgpu` or network dependencies, and hot loops monomorphize statically with zero heap allocation. See [`docs/architecture/00-overview.md`](docs/architecture/00-overview.md) and [`docs/architecture/06-local-native-server.md`](docs/architecture/06-local-native-server.md).

---

## Verification

Three-tier clean-room testing and compliance pipeline ([`docs/architecture/04-verification-and-oracle.md`](docs/architecture/04-verification-and-oracle.md)):

1. **Tier 1 — Silicon & JIT Parity**: Isolated CPU/chip tests against SHA-256-pinned open vectors (`SingleStepTests`, `z80test`, etc.) and bit-exact Stage 1 IR ↔ Stage 2A `jit-wasm` / Stage 2B Cranelift parity.
2. **Tier 2 — Declarative Suites & Dual-Host Conformance**: 31 per-system manifests (`tests/suites/*.toml`) checking SaveState, Rewind, and `wasm32` ↔ native determinism, plus side-by-side `LocalServerProtocol v1` conformance across `wasmulator serve` and `@wasmulator/server`.
3. **Tier 3 — Black-Box Oracle Diff & Compliance**: Local `wasmulator compare` diffs (pixel bit-exact for 2D; `GpuCommandBuffer` + PSNR for 3D) and automated repo hygiene checks.

```bash
# Fetch & SHA-256 verify open test suites into git-ignored local/test-suites/
python3 tools/test-fetch/fetch-suites.py --system nes

# Run Rust workspace tests
cargo test --workspace

# Build release CLI & Node napi-rs host, then run declarative suites & dual-host conformance
cargo build --release -p wasmulator-cli -p wasmulator-server-napi
cargo run --release -p wasmulator-cli -- test-suite --manifest tests/suites/nes.toml
WASMULATOR_RUST_CLI_BIN="$(pwd)/target/release/wasmulator" npm --prefix apps/server test
npm --prefix apps/web run typecheck && npm --prefix apps/web test

# Run full repository compliance gate (SPDX headers, extensions, size limits, paths)
./tools/compliance/check-repo.sh --all
```

---

## Documentation

| Document | Summary |
| --- | --- |
| [`docs/PLAN.md`](docs/PLAN.md) | Master 35-system roadmap & Strict Single Phase Gate |
| [`docs/architecture/00-overview.md`](docs/architecture/00-overview.md) | 4-Tier clean architecture, workspace layout & chip reuse |
| [`docs/architecture/01-core-api.md`](docs/architecture/01-core-api.md) | `Machine` traits, 128B 4P `InputFrame` & `WGP1` 3D ABI |
| [`docs/architecture/02-web-runtime.md`](docs/architecture/02-web-runtime.md) | Web Worker runtime, WebGPU/WebGL2 shaders & AudioWorklet |
| [`docs/architecture/03-storage-and-savestate.md`](docs/architecture/03-storage-and-savestate.md) | OPFS streaming, sparse `WCOV` CoW HDD, `.wstate` & Rewind |
| [`docs/architecture/04-verification-and-oracle.md`](docs/architecture/04-verification-and-oracle.md) | 3-tier verification pyramid, CLI/TUI & black-box oracle diff |
| [`docs/architecture/05-performance-budget.md`](docs/architecture/05-performance-budget.md) | Per-system frame-time, WASM size & JIT budgets |
| [`docs/architecture/06-local-native-server.md`](docs/architecture/06-local-native-server.md) | Local Native Server (`LocalServerProtocol v1`), `wgpu` & Cranelift |
| [`docs/systems/README.md`](docs/systems/README.md) | All 35 target system hardware specifications (`docs/systems/*.md`) |
| [`apps/server/README.md`](apps/server/README.md) | `@wasmulator/server` CLI flags, security model & JS/TS API |
| `docs/compliance/*` | [Clean-Room](docs/compliance/clean-room.md) · [License & SBOM](docs/compliance/license-and-sbom.md) · [Trademark & Assets](docs/compliance/trademark-and-assets.md) |
| [`CONTRIBUTING.md`](CONTRIBUTING.md) | Spec-first workflow, Git hooks & PR checklist |

---

## Clean-Room & Copyright Policy

- **Zero ROMs, BIOS, or Crypto Keys**: Zero commercial ROMs, disc images, proprietary BIOS/firmware, fonts, or cryptographic keys—including **PSP Kirk**, **NDS Blowfish**, **CPS-2/Kabuki XOR**, **Neo Geo**, **3DS AES/boot9**, and **PS Vita F00D** keys (never in Git or BYO). All systems boot via clean-room HLE/fast-boot defaults with optional local-only BYO firmware.
- **MIT Supply Chain**: Mandatory `SPDX-License-Identifier: MIT` headers, [`deny.toml`](deny.toml) Rust license/advisory gates, permissive npm allowlists (`"dependencies": {}` in `apps/web` & `apps/server`), and release CycloneDX SBOMs.
- **Automated Guardrails**: Install local hooks via `./tools/compliance/install-hooks.sh`; CI and pre-commit run `./tools/compliance/check-repo.sh --all` to block forbidden extensions, oversized files, dump tags, and local paths.

---

## 한국어 요약

- **개요**: **wasmulator**는 **MIT 라이선스**와 **엄격한 클린룸 원칙** 아래 Rust로 개발하는 성능 우선 멀티 시스템 에뮬레이션 플랫폼입니다.
- **4-Tier 아키텍처**: **79개 Rust 크레이트**(`crates/core` 5, `crates/chips` 38, `crates/systems` 31, `crates/host` 4, `apps/cli` 1)와 **3개 앱**(`apps/web`, `apps/cli`, `apps/server`)으로 구성되어 브라우저 `wasm32 + simd128`과 64비트 네이티브 실행이 대칭 동작합니다.
- **지원 기종 (31종 구현 / 35종 계획 — Wave 1·Wave 2 완료!)**: `NES`, `MSX1/2/2+`, `SNES`, `NDS`, `PSP`, `GBA`, `GB/GBC`, `PS1`, `PC Engine/SGX/CD²`, `PC-8801`, `Mega Drive`, `SMS/GG/SG-1000`, `Sharp X68000/X68030`, `PC-9801/PC-9821`, `Nintendo 64`, `Sega Dreamcast`, `Sega Saturn`, `Sega 32X`, `SNK Neo Geo (AES/MVS)`, `Capcom CPS-1/CPS-2`, `WonderSwan/Color`, `Neo Geo Pocket/Color`, `Nintendo Virtual Boy`, `IBM PC/MS-DOS`, `Fujitsu FM Towns`, `Sega Mega-CD/Sega CD`, `Commodore 64`, `Commodore Amiga 500/1200`, `ColecoVision`, `Atari 2600/7800`, `Atari Lynx` 31종(v1 5/5 + Wave 1 11/11 + Wave 2 15/15 완료)이 완료되었으며, 다음 예정은 Wave 3 Phase 22 `Nintendo 3DS (Old+New)`를 포함한 차세대 3D 잔여 4종(`3DS`, `GameCube`, `PS2`, `PS Vita`)입니다. *(PlayStation 3, Nintendo Switch, Nintendo Wii는 명시적 비목표)*
- **핵심 기능 & 로컬 서버**: WebGPU/WebGL2 `1×–4×` 3D, 2-백엔드 JIT(`jit-wasm` + Cranelift `jit-native`), 독립 `wgpu` 및 이중 로컬 서버(`wasmulator serve` & `npx @wasmulator/server`), 48 kHz Sinc DRC, 실시간 Rewind, `.wstate`/`.wmov`, CoW `WCOV` HDD, 한국어 2벌식 키보드, 풀 터미널 TUI 및 GDB 스텁을 지원합니다.
- **저작권·보안 원칙**: 상용 ROM/BIOS 및 암호화 키(Kirk, Blowfish, CPS-2/Kabuki XOR, Neo Geo, 3DS AES/boot9, Vita F00D 등)를 일절 포함하지 않으며, 로컬 서버는 `127.0.0.1` 루프백·일회용 128비트 토큰·`Host`/`Origin` 허용 목록·격리 디렉터리로 보호됩니다.

---

## Legal Disclaimer

**wasmulator** is an independent, clean-room software project and is not affiliated with, endorsed by, or sponsored by any hardware manufacturer or game publisher. All implemented and planned system names referenced in this repository are used solely for descriptive compatibility identification and remain the trademarks of their respective owners. This repository contains **no commercial game ROMs, disc images, proprietary BIOS/firmware files, cryptographic keys, or copyrighted third-party assets**.

## License

Licensed under the [MIT License](LICENSE).
