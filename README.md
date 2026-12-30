# wasmulator

**wasmulator** is a clean-room, MIT-licensed, performance-first multi-system emulation platform written in Rust for **Web (WebAssembly)**, **CLI / Full TUI**, and an optional **Local Native Server** (`wasmulator serve` & `npx @wasmulator/server`).

> **Status — 14 / 35 Systems + Local Native Server Implemented (Phases 0–13 + Phases 4.5 & 5.5 Complete — 4-Tier Clean Architecture)**: **49 Rust workspace crates** across 4 acyclic tiers — **Tier 0 (`crates/core/*`, 5 crates)**: `api` (`wasmulator-core-api`), `runtime` (`wasmulator-runtime`), `wasm-abi` (`wasmulator-wasm-abi`), `jit-wasm` (`wasmulator-jit-wasm`), `jit-native` (`wasmulator-jit-native`); **Tier 1 (`crates/chips/*`, 25 crates)**; **Tier 2 (`crates/systems/sys-*`, 14 independent `wasm32 + simd128` system engines)**; **Tier 3 (`crates/host/*`, 4 crates)**: `engine` (`wasmulator-native-engine`), `renderer-wgpu` (`wasmulator-renderer-wgpu`), `server` (`wasmulator-local-server`), `server-napi` (`wasmulator-server-napi`); plus **Tier 4 (`apps/*`, 3 apps)**: `apps/cli` (14 `sys-*` Cargo features + `all-systems` + `server`), `apps/server` (`@wasmulator/server`), `apps/web` (14 `build:wasm:*` scripts + unified `CoreInstance` [`WasmHybridCore` & `LocalServerCore`] + static COOP/COEP `_headers`), 3-channel release & Homebrew packaging, and 14 declarative test suites (`tests/suites/*.toml`).
> - **Completed (Phases 0–13 + Phases 4.5 & 5.5)**: Phase 1 (Core Platform, Web/CLI/TUI & NES 20+ Mappers) · Phase 2 (MSX1 / MSX2 / MSX2+ Max v1, Shared Silicon, Korean 2-bulsik & Open Verification) · Phase 3 (SNES 65C816, Scanline PPU Modes 0–7 & Pseudo-HiRes, SPC700/S-DSP & All 9 v1 Coprocessors) · Phase 4 & 4.5 (NDS Dual-CPU ARM946E-S + ARM7TDMI, Dual-Screen 2D, `1×–4×` Hardware 3D `SHADER_NDS_3D` & `DISPCAPCNT` Virtual RTT, 128B 4P `InputFrame`/`WMOV` v2, Declarative CI Matrix) · Phase 5 (PSP Allegrex MIPS32/FPU/VFPU IR+`simd128` & Stage 2A `crates/core/jit-wasm` WASM-JIT, Clean-Room HLE `sce*` Kernel + Loopback Net Stub, `1×–4×` Hardware GU 3D `SHADER_PSP_GU` & Virtual EDRAM RTT, UMD ISO/CSO `FileReaderSync` + `ms0:/` OPFS, Async WebCodecs H.264 Prefetch, `sceUtility` Modal, CWCheat, Zero Kirk Keys) · **Phase 5.5 (Local Native Server, Host `wgpu` & Cranelift JIT)**: pure-Rust Stage 2B Cranelift ARM64/x86-64 JIT (`crates/core/jit-native`, wired into Allegrex/PSP with bit-exact Stage 1 parity), cleanly separated Tier-3 host stack (`crates/host/engine` shared native 14-system factory + 0-copy OS storage, standalone `crates/host/renderer-wgpu` unified Metal/Vulkan/DX12 renderer, `crates/host/server` `LocalServerProtocol v1` RFC 6455 WebSocket & `--serve-web` HTTP server with strict `127.0.0.1` loopback / Host / Origin / one-time pairing token / jailed-dir security, adaptive Tier A Raw/LZ4 dirty-tile & Tier B `WebCodecs` H.264/AV1 transport, 48 kHz PCM audio, Dual Media Source, and `crates/host/server-napi` `napi-rs` bindings), dual identical hosts (`wasmulator serve` pure Rust CLI & `npx @wasmulator/server` Node `napi-rs`), `apps/web` `LocalServerCore` + `<wmul-server-panel>` pairing UI, and 3-channel release & Homebrew packaging · Phase 6 (GBA ARM7TDMI @ 16.78 MHz Reusing `cpu-arm`, Scanline PPU Modes 0–5 `240×160` + LCD Gamma, 4-ch PSG + Dual Direct Sound FIFO, SRAM/EEPROM/Flash/RTC Auto-Detect, Clean-Room HLE BIOS Default + Optional BYO `gba-bios`) · Phase 7 (GB / GBC Sharp SM83 `cpu-sm83`, Scanline/Mid-Line Catch-Up `160×144` DMG/CGB PPU, 4-ch APU + 48 kHz Sinc DRC, MBC1/MBC1M/MBC2/MBC3/MBC30+RTC/MBC5+Rumble/HuC1/MMM01, Game Genie/GameShark Cheats, Clean-Room Instant Fast-Boot Default + Optional BYO `gb-boot`/`gbc-boot`) · Phase 8 (PS1 / PSX MIPS I R3000A + COP2 GTE + PGXP `cpu-mips-r3000a`, Shared `cdrom-drive` `.cue/.bin/.iso/.chd/.m3u` Streaming + Multi-Disc Hot-Swap + XA-ADPCM/CD-DA, 24-ch SPU + Reverb `sound-psx-spu`, `1×–4×` `SHADER_PSX_3D` + PGXP + Bayer Dithering + Virtual VRAM RTT, MDEC, 4P Multitap DualShock + Rumble + Dual `128 KiB` Memory Cards, Clean-Room HLE BIOS Default + Optional `512 KiB` BYO `psx-bios`) · Phase 9 (PC Engine / TurboGrafx-16 / SuperGrafx & CD-ROM² / Super CD-ROM² / Arcade Card HuC6280 `cpu-huc6280` 21-bit MMU + 6-ch Stereo Wavetable PSG/DDA/LFO, HuC6270 VDC + SuperGrafx Dual-VDC/HuC6202 VPC + HuC6260 VCE `256/341/512` px RGB/Composite, Shared `cdrom-drive` `.cue/.bin/.iso/.chd` SCSI + OKI MSM5205 ADPCM + Red Book CD-DA + `2 KiB` `HUBM` BRAM + `2 MiB` Arcade Card DRAM, 4P Multitap + 6-Button Avenue Pad 6, Clean-Room HLE System Card CD Boot Default + Optional BYO `pce-syscard`) · Phase 10 (NEC PC-8801mkII SR / PC-8801MA Dual-Z80 Main 4/8 MHz + Sub 4 MHz FDD, Shared `sound-opn` YM2203 OPN / YM2608 OPNA, Shared `fdc-disk` μPD765A `.d88`/`.d77`/`.dsk` Drives 1–2 + `.t88`/`.cmt` Cassette, Shared Embedded Public-Domain `jis-font` 16×16 JIS Kanji, μPD3301 CRTC + `640×200`/`640×400` Planar GVRAM + Hardware ALU + 512-Color Analog Palette, `12×8` JIS/Intl Keyboard + OPN Joypad + Bus Mouse, Clean-Room HLE N88-BASIC/Disk IPL BIOS Default + Optional BYO `pc88-n88`/`pc88-disk`/`pc88-kanji`) · Phase 11 (Sega Mega Drive / Genesis `sys-md` Dual-CPU Motorola 68000 `cpu-m68k` + Z80 `cpu-z80`, Scanline YM7101 VDP + DMA + Shadow/Highlight + Interlace 2 + Composite Blend, Shared `sound-opn` YM2612 + `sound-sn76489` PSG, `.md`/`.gen`/`.smd` + SSF2 + SRAM/EEPROM + Clean-Room SVP DSP, 4P 3/6-Button Team Player / 4-Way Play, MD Game Genie/PAR; AND Independent Sega Master System / Game Gear / SG-1000 `sys-sms` Z80 + Scanline Mode 4 / TMS9918A VDP + GG `160×144` 12-bit CRAM/LCD-CC + `sound-sn76489` Stereo PSG + Shared `sound-opll` YM2413 FM Sound Unit + Sega/Codemasters/Korean/4Pak/SG-1000 Mappers + SRAM/93C46 EEPROM + SMS Game Genie/PAR + Optional BYO `sms-bios`/`gg-bios`) · Phase 12 (Sharp X68000 Ace / XVI & X68030 `sys-x68k`, `SystemId = 13`: MC68000 10/16 MHz + MC68030 25 MHz / On-Chip PMMU / MC68881–68882 FPU `cpu-m68k`, Multi-Layer CRTC `256×256`–`1024×512` + `R09` Raster IRQ + 4-Plane TVRAM + 16/256/65536c GVRAM + Cynthia 128 Sprites & BG0/BG1 + Vicon 512-Color GRB555I Translucency, Shared `sound-opm` YM2151 OPM + OKI MSM6258 ADPCM via HD63450 DMAC Ch3, MC68901 MFP + RP5C15 RTC + Z8530 SCC Mouse + 16 KiB SRAM, Dual `.xdf`/`.dim` FDD `fdc-disk` + SASI/SCSI CoW HDD `CowBlockStorage` `WCOV` v1, Clean-Room HLE IPL/IOCS + Embedded `jis-font` CGROM Default + Optional BYO `x68k-ipl`/`x68k-cgrom`/`x68k-scsi`) · Phase 13 (NEC PC-9801 / PC-9821 `sys-pc98`, `SystemId = 14`: Clean-Room x86 `cpu-x86` NEC V30 / 80286 / Win95-Class 80386DX + 80387 x87 FPU + Stage 2 `crates/core/jit-wasm` WASM-JIT, Dual μPD7220 GDC + GRCG/EGC 16-Color + PC-9821 256-Color PEGC `640×400`/`640×480`, Shared `sound-opn` PC-9801-26K/86 OPN/OPNA + 32 KiB 16-bit PCM FIFO + CS4231 WSS, Shared `fdc-disk` μPD765A `.fdi`/`.d88`/`.hdm`/`.nfd` FDD + Sparse `WCOV` CoW OPFS `.hdi`/`.nhd`/`.thd` HDD + Shared `cdrom-drive` IDE CD-ROM, `16×8` JIS/Intl Keyboard + Bus Mouse + 2P OPN Joypad, Clean-Room HLE BIOS `INT 18h/19h/1Ah/1Bh/1Ch/1Fh` + Embedded Public-Domain `jis-font` Default + Optional BYO `pc98-bios`/`pc98-font`/`pc98-sound`/`pc98-itf`).
> - **Next Planned — Phases 14–25 (21 Remaining Systems)**: **Next up: Wave 1 Remaining Phase 14 (Nintendo 64 `n64`) & Phase 15 (Sega Dreamcast `dc`)**, followed by Wave 2 (15 systems across Phases 16–21: `saturn`, `32x`, `neogeo`, `cps`, `ws`, `ngp`, `vb`, `dos`, `fmtowns`, `mcd`, `c64`, `amiga`, `coleco`, `atari`, `lynx`), and Wave 3 Next-Gen 3D (4 dual `wasm32` + Local Native Server systems across Phases 22–25: `3ds`, `gc`, `ps2`, `vita`; PlayStation 3, Nintendo Switch, and Nintendo Wii are explicit non-goals).

## Core Principles

1. **Modular Common Resources**: Shared platform contracts for Display (2D + hardware 3D GPU command streams + dual-screen + built-in & custom `.wshader.json` post shaders), Audio (48 kHz high-order 16-tap+ SIMD windowed-Sinc DRC), Input (device-descriptor driven 128B 4P gamepad + rumble, analog, keyboard matrix, mouse, touch, mic, responsive neutral virtual controls), Storage (sync in-memory, `FileReaderSync`/OPFS chunk streaming & sparse `WCOV` CoW HDD overlays), Firmware slots, SaveStates (`.wstate`), Real-Time Rewind, Deterministic Movies (`.wmov`), Universal Cheat Engine, and `DebugInspector` / TUI.
2. **Independent System Engines**: Each target system compiles to a single modern `wasm32 + simd128` module loaded dynamically — **14 implemented** (`wasmulator-nes.wasm`, `wasmulator-msx.wasm`, `wasmulator-snes.wasm`, `wasmulator-nds.wasm`, `wasmulator-psp.wasm`, `wasmulator-gba.wasm`, `wasmulator-gb.wasm`, `wasmulator-psx.wasm`, `wasmulator-pce.wasm`, `wasmulator-pc88.wasm`, `wasmulator-md.wasm`, `wasmulator-sms.wasm`, `wasmulator-x68k.wasm`, `wasmulator-pc98.wasm`) plus **21 planned across Phases 14–25** (**35 systems total**, all supported on both `wasm32` and the implemented Phase 5.5 Local Native Server).
3. **Performance First, Then Accuracy**: Event-driven scheduling, static dispatch in hot loops, Fastmem page tables, WebGPU-first (with WebGL2 fallback) per-system 3D shaders (`1×–4×` scaling), `wasm32 simd128` everywhere, and tiered 2-backend CPU acceleration (Stage 1 IR block cache → Stage 2A `crates/core/jit-wasm` dynamic WASM-JIT for high-clock browser targets, plus Stage 2B pure-Rust Cranelift `crates/core/jit-native` 64-bit JIT and unified host `wgpu` rendering via `crates/host/renderer-wgpu` and the optional Local Native Server).
4. **Spec-First & Black-Box Verified**: Dual determinism (pixel bit-exact for 2D; state/audio/`GpuCommandBuffer` bit-exact + PSNR for 3D), single-step CPU test vectors, manifest-fetched open test ROMs (`tests/fetch-suites.toml`), black-box oracle diff (`wasmulator compare`), and a full Terminal TUI (`wasmulator tui`) with optional GDB-stub.
5. **Strict Copyright & Trademark Hygiene**: MIT license, mandatory `SPDX-License-Identifier: MIT` headers, strict clean-room rules, **zero proprietary BIOS/ROMs or cryptographic keys in Git or BYO** (including Kirk, Blowfish, CPS-2/Kabuki XOR, Neo Geo, 3DS AES/boot9, and Vita F00D keys), automated pre-commit/CI guards, `cargo-deny`/npm license allowlists, and CycloneDX release SBOMs.

## Implemented Systems & Platform Milestones (Phases 0–13 + Phases 4.5 & 5.5 — 14 / 35 Engines)

Every phase must pass 100% of its full scope and performance budget under the Strict Single Phase Gate before advancing to the next phase.

| Phase | System / Deliverable | Implemented Scope Highlights | Frame / Latency Budget |
| --- | --- | --- | ---: |
| Phase 0 | **Governance & Specs** | Compliance automation, architecture & finalized specifications | — |
| Phase 1 | **NES** (`sys-nes`, `SystemId = 1`) | Full Web/CLI/TUI pipeline, 6502, scanline PPU, APU, **20+ major mappers (incl. MMC5/VRC6/VRC7/N163)**, Rewind, `.wmov`, Cheats | ≤ 4.0 ms |
| Phase 2 | **MSX (1 / 2 / 2+)** (`sys-msx`, `SystemId = 2`) | Z80, TMS9918A/V9938/V9958, PSG/SCC/SCC+/OPLL + **MSX-AUDIO (Y8950) & MoonSound (OPL4)**, `.dsk` FDD, **`.cas` cassette**, JIS/Intl/**Korean 2-bulsik + Hangul ROM BYO slot**, C-BIOS/BYO-BIOS | ≤ 4.0 ms |
| Phase 3 | **SNES** (`sys-snes`, `SystemId = 3`) | 65C816, scanline PPU (Modes 0–7, Pseudo-HiRes), SPC700/S-DSP, **9 expansion chips (`DSP-1~4`, SuperFX 1/2, SA-1, Cx4, S-DD1, OBC1)**, Mouse | ≤ 4.0 ms *(≤ 6.0 ms SuperFX/SA-1)* |
| Phase 4 | **NDS** (`sys-nds`, `SystemId = 4`) | ARM946E-S + ARM7TDMI, dual 2D + **WebGPU/WebGL2 3D (`1×–4×`)**, GPU→GPU `DISPCAPCNT` RTT, HLE/BYO-BIOS, local loopback Wi-Fi stub, touch/mic, OPFS chunk streaming | ≤ 10.0 ms |
| Phase 4.5 | **Platform Scaling & ABI** | **128B 4P `InputFrame` & `WMOV` v2**, 4P Rumble & secondary display (`display_id = 1`) contracts, declarative CI matrix + path filters, `apps/cli` per-system `sys-*` Cargo features | — |
| Phase 5 | **PSP** (`sys-psp`, `SystemId = 5`) | Allegrex MIPS32+VFPU (IR block cache → Stage 2A `jit-wasm` WASM-JIT & Stage 2B `jit-native` Cranelift JIT), clean-room HLE kernel (`sce*`) + loopback Ad-Hoc stub, **GU 3D (`1×–4×`)**, UMD ISO/CSO & `ms0:/` OPFS, async WebCodecs H.264 prefetch + MIT/BSD audio | ≤ 14.0 ms |
| Phase 5.5 | **Local Native Server, Host `wgpu` & Cranelift JIT** (`host/{engine,renderer-wgpu,server,server-napi}`, `core/jit-native`, `wasmulator serve`, `@wasmulator/server`, `LocalServerCore`) | Dual identical `LocalServerProtocol v1` hosts (pure Rust `wasmulator serve` + Node `napi-rs` `@wasmulator/server`), strict `127.0.0.1` loopback + Host/Origin/one-time-token/jailed-dir security + `--serve-web` (COOP/COEP), standalone unified host **`wgpu`** (`crates/host/renderer-wgpu`, Metal/Vulkan/DX12), adaptive Tier A Lossless Raw/LZ4 (`≤ 640×480`) & Tier B `WebCodecs` H.264/AV1 (`> 640×480`) + 48 kHz PCM, Dual Media Source (`std::fs::File` + drag-and-drop chunks), pure-Rust **Cranelift** 64-bit JIT, 3-channel release & Homebrew packaging | `< 0.5 ms` Raw/LZ4 loopback; 64-bit native |
| Phase 6 *(Wave 1)* | **GBA** (`sys-gba`, `SystemId = 6`) | ARM7TDMI @ 16.78 MHz (reuses `cpu-arm`), scanline PPU Modes 0–5 (`240×160`, affine/windows/blend + LCD gamma), 4-ch PSG + dual Direct Sound FIFO, SRAM/EEPROM/Flash/RTC auto-detect, **clean-room HLE BIOS default + optional BYO `gba-bios`** | ≤ 3.0 ms |
| Phase 7 *(Wave 1)* | **GB / GBC** (`sys-gb`, `SystemId = 7`) | Sharp SM83 (`cpu-sm83`, exact M-cycle timing + CGB double-speed), scanline/mid-line catch-up PPU (`160×144`, DMG palettes + CGB LCD color-correction + HDMA), 4-ch APU, MBC1/MBC1M/MBC2/MBC3/MBC30+RTC/MBC5+Rumble/HuC1/MMM01, **clean-room instant fast-boot default + optional BYO `gb-boot`/`gbc-boot`** | ≤ 2.0 ms |
| Phase 8 *(Wave 1)* | **PS1 / PSX** (`sys-psx`, `SystemId = 8`) | MIPS I R3000A + COP2 GTE + PGXP (`cpu-mips-r3000a`), shared `cdrom-drive` (`.cue`/`.bin`/`.iso`/`.chd` v4–v5 + `.m3u` multi-disc hot-swap + XA-ADPCM/CD-DA), 24-ch SPU + Reverb (`sound-psx-spu`), **`1×–4×` `SHADER_PSX_3D` + PGXP + Bayer dithering + Virtual VRAM RTT**, MDEC, 4P Multitap DualShock + Rumble + dual `128 KiB` Memory Cards, **clean-room HLE BIOS default + optional `512 KiB` BYO `psx-bios`** | ≤ 10.0 ms |
| Phase 9 *(Wave 1)* | **PC Engine / SuperGrafx / CD-ROM²** (`sys-pce`, `SystemId = 9`) | HuC6280 (`cpu-huc6280`, 21-bit MMU + 6-ch stereo wavetable PSG/DDA/LFO), HuC6270 VDC + **SuperGrafx dual-VDC / HuC6202 VPC** + HuC6260 VCE (`256`/`341`/`512` px RGB/Composite), shared `cdrom-drive` (`.cue`/`.bin`/`.iso`/`.chd` SCSI + OKI MSM5205 ADPCM + Red Book CD-DA + `2 KiB` `HUBM` BRAM + `2 MiB` Arcade Card DRAM), 4P Multitap + 6-button Avenue Pad 6, **clean-room HLE System Card CD boot default + optional BYO `pce-syscard`** | ≤ 4.0 ms |
| Phase 10 *(Wave 1)* | **NEC PC-8801** (`sys-pc88`, `SystemId = 10`) | Dual Z80 (`cpu-z80`, Main 4/8 MHz + Sub 4 MHz FDD w/ `i8255` PPI), shared `sound-opn` (**YM2203 OPN / YM2608 OPNA** + 6-ch Rhythm + 256 KiB ADPCM-B), shared `fdc-disk` (**μPD765A** `.d88`/`.d77`/`.dsk` Drives 1–2) + `.t88`/`.cmt` cassette, shared embedded Public-Domain **`jis-font`** (16×16 JIS Kanji), μPD3301 CRTC + `640×200`/`640×400` planar GVRAM + Hardware ALU + 512-color analog palette, `12×8` JIS/Intl keyboard + OPN joypad + bus mouse, **clean-room HLE N88-BASIC/Disk IPL BIOS default + optional BYO `pc88-n88`/`pc88-disk`/`pc88-kanji`** | ≤ 4.0 ms |
| Phase 11 *(Wave 1)* | **Mega Drive / Genesis** (`sys-md`, `SystemId = 11`) | Dual-CPU Motorola 68000 (`cpu-m68k` @ 7.67 MHz) + Z80 (`cpu-z80` @ 3.58 MHz), scanline YM7101 VDP (`H32`/`H40`, Planes A/B/Window, 80 sprites, Shadow & Highlight, Interlace 2 Weave/Bob, Composite Blend, 3 DMA modes, `HINT`/`VINT`), shared `sound-opn` **YM2612** (9-bit DAC ladder toggle) + **`sound-sn76489`** PSG, `.md`/`.gen`/`.smd` + SSF2 32 MiB + SRAM/I2C EEPROM + clean-room **SVP** (SSP1601 DSP), 4P 3/6-button Team Player / 4-Way Play, MD Game Genie & PAR | ≤ 4.0 ms |
| Phase 11 *(Wave 1)* | **SMS / Game Gear / SG-1000** (`sys-sms`, `SystemId = 12`, independent) | Independent `wasmulator-sms.wasm`: Z80 (`cpu-z80` @ 3.58 MHz), scanline **Mode 4** (`256×192`/`224`/`240`, GG `160×144` 12-bit CRAM + backlit TFT LCD color correction) + legacy **TMS9918A** Modes 0–3, **`sound-sn76489`** PSG (w/ GG `$06` stereo) + shared `sound-opll` **YM2413 FM Sound Unit** (`$F0–$F2`), Sega/Codemasters/Korean/4Pak/SG-1000 mappers + SRAM / 93C46 EEPROM, SMS Game Genie & PAR, **direct boot default + optional BYO `sms-bios`/`gg-bios`** | ≤ 2.0 ms |
| Phase 12 *(Wave 1)* | **Sharp X68000 / X68030** (`sys-x68k`, `SystemId = 13`) | Multi-profile **MC68000** (10/16 MHz, Ace/XVI) + **MC68030** (25 MHz + on-chip PMMU + **MC68881/68882 FPU** + 4 MiB 32-bit High RAM, `cpu-m68k`), CRTC (`256×256`–`1024×512`, `R09` raster IRQ) + 4-plane TVRAM + 16/256/65536c GVRAM + **Cynthia** 128 sprites & BG0/BG1 + **Vicon** 512-color GRB555I translucency, **`sound-opm`** YM2151 OPM + OKI MSM6258 ADPCM (HD63450 DMAC Ch3), MC68901 MFP, dual `.xdf`/`.dim` FDD (`fdc-disk`) + SASI/SCSI CoW HDD (`CowBlockStorage` `WCOV` v1), JIS/Intl keyboard + 2P joypad + SCC mouse, **clean-room HLE IPL/IOCS + embedded `jis-font` CGROM default + optional BYO `x68k-ipl`/`x68k-cgrom`/`x68k-scsi`** | ≤ 10.0 ms |
| Phase 13 *(Wave 1)* | **NEC PC-9801 / PC-9821** (`sys-pc98`, `SystemId = 14`) | Clean-room x86 (`cpu-x86`: NEC V30 / 80286 / **Win95-class 80386DX 32-bit PM + 4 KiB Paging + V86 + 80387 x87 FPU** + Stage 2 `jit-wasm` dynamic WASM-JIT), dual μPD7220 GDC + GRCG/EGC 16-color + **PC-9821 256-color PEGC** (`640×400` @ 56.42 Hz / `640×480` @ 60 Hz), shared `sound-opn` (**PC-9801-26K** YM2203 / **PC-9801-86** YM2608 + 32 KiB 16-bit PCM FIFO) + **CS4231** WSS + PIT beeper, shared `fdc-disk` μPD765A (`.fdi`/`.d88`/`.hdm`/`.nfd`) + **sparse `WCOV` CoW OPFS HDD** (`.hdi`/`.nhd`/`.thd`) + shared `cdrom-drive` IDE CD-ROM, `16×8` JIS/Intl keyboard + bus mouse + 2P OPN joypad, **clean-room HLE BIOS + embedded `jis-font` default + optional BYO `pc98-bios`/`pc98-font`/`pc98-sound`/`pc98-itf`** | ≤ 14.0 ms |

### Remaining Roadmap (Phases 14–25 — 21 Planned Systems; Next Up: Wave 1 Phase 14 N64 & Phase 15 Dreamcast)

| Phase / Track | Planned Systems | Planned Scope Highlights | Target Budget |
| --- | --- | --- | ---: |
| **Phases 14–15** *(Next Up — Wave 1 Remaining, 2)* | **Nintendo 64** (`n64`, `15`), **Sega Dreamcast** (`dc`, `16`) | N64 (`cpu-mips-vr4300i`, WebGPU Compute LLE RSP/RDP + HLE `SHADER_N64_RDP` `4`, 4P Analog/Rumble); Dreamcast (`cpu-sh4` + AICA `cpu-arm`, PowerVR2 OIT `SHADER_DC_PVR2` `5`, `.gdi`/`.chd`, VMU `display_id = 1`) | ≤ 14.0 ms Web *(each)* |
| **Phase 16** *(Wave 2 — 2)* | **Sega Saturn** (`saturn`, `17`), **Sega 32X** (`32x`, `30`) | Shared dual `cpu-sh2` + `cpu-m68k` SCSP; Saturn `SHADER_SATURN_VDP1` (`6`, `1×–4×`) + VDP2 + `cdrom-drive`; independent `sys-32x` reusing `sys-md` + dual `cpu-sh2` | ≤ 14.0 ms (`saturn`) / ≤ 6.0 ms (`32x`) |
| **Phase 17** *(Wave 2 — 2)* | **Neo Geo AES/MVS** (`neogeo`, `18`), **Capcom CPS-1 / CPS-2** (`cps`, `19`) | Reuses `cpu-m68k` + `cpu-z80` + `sound-opn` (YM2610) / `sound-opm` + `sound-okim6295` + HLE QSound; unencrypted/user-decrypted sets only (zero CPS-2/Kabuki XOR or Neo Geo keys) | ≤ 4.0 ms *(each)* |
| **Phase 18** *(Wave 2 — 3)* | **WonderSwan / Color** (`ws`, `20`), **Neo Geo Pocket / Color** (`ngp`, `21`), **Nintendo Virtual Boy** (`vb`, `22`) | Reuses `cpu-x86` V30MZ (`ws` TATE), introduces `cpu-tlcs900h` (`ngp`) & `cpu-v810` (`vb` 2D Mono/Anaglyph/Side-by-Side 3D) | ≤ 2.0 ms (`ws`) / ≤ 3.0 ms (`ngp`, `vb`) |
| **Phase 19** *(Wave 2 — 3)* | **IBM PC / MS-DOS** (`dos`, `23`), **Fujitsu FM Towns** (`fmtowns`, `24`), **Sega Mega-CD / Sega CD** (`mcd`, `31`) | Reuses `cpu-x86` 386DX + `jit-wasm` + `cdrom-drive` + `fdc-disk` + CoW OPFS HDD + `jis-font`; introduces shared `sound-rf5c68` (`fmtowns` & independent `sys-mcd` reusing `sys-md`) | ≤ 12.0 ms (`dos`) / ≤ 14.0 ms (`fmtowns`) / ≤ 6.0 ms (`mcd`) |
| **Phase 20** *(Wave 2 — 2)* | **Commodore 64** (`c64`, `25`), **Commodore Amiga 500/1200** (`amiga`, `26`) | Reuses `cpu-6502` (6510) + new `sound-sid` (`c64`, HLE Kernal/BASIC); reuses `cpu-m68k` (68000 OCS/ECS + 68020 AGA) + CoW OPFS HDD (`amiga`, HLE Kickstart stub) | ≤ 3.0 ms (`c64`) / ≤ 6.0–10.0 ms (`amiga`) |
| **Phase 21** *(Wave 2 — 3)* | **ColecoVision** (`coleco`, `27`), **Atari 2600 / 7800** (`atari`, `28`), **Atari Lynx** (`lynx`, `29`) | 100% reused Tier 1 CPUs (`cpu-z80`, `cpu-6502`); TMS9918A/SGM (`coleco`), TIA/MARIA (`atari`), Suzy/Mikey TATE (`lynx`); SG-1000 already ships in Phase 11 `sys-sms` | ≤ 2.0 ms (`coleco`) / ≤ 3.0 ms (`atari`, `lynx`) |
| **Phases 22–25** *(Wave 3 Next-Gen 3D — 4, Dual `wasm32` + Local Server)* | **Nintendo 3DS** Old+New (`3ds`, `32`), **Nintendo GameCube** standalone (`gc`, `33`), **PlayStation 2** (`ps2`, `34`), **PlayStation Vita** (`vita`, `35`) | Dual `wasm32` + Local Native Server builds; extends `cpu-arm` (ARMv6K/ARMv7-A), introduces `cpu-ppc` & `cpu-mips-ee`; `ShaderPipelineId` `7..=10` (`PICA200`, `GX`, `GS`, `GXM`); decrypted dumps only (zero 3DS AES/boot9 or Vita F00D keys) | **≤ 14.0 ms** Local Native Server *(60fps)*; `wasm32` best-effort + deterministic boot |

> **Explicit Non-Goals**: **PlayStation 3**, **Nintendo Switch**, and **Nintendo Wii** are explicitly out of scope.

See [`docs/PLAN.md`](docs/PLAN.md), [`docs/architecture/06-local-native-server.md`](docs/architecture/06-local-native-server.md), and [`docs/systems/README.md`](docs/systems/README.md) for the full 35-system roadmap across Phases 1–25 + Phase 5.5 Local Native Server.

## Documentation Map

- **Master Development Plan**: [`docs/PLAN.md`](docs/PLAN.md)
- **Architecture Specifications**:
  - [`docs/architecture/00-overview.md`](docs/architecture/00-overview.md)
  - [`docs/architecture/01-core-api.md`](docs/architecture/01-core-api.md)
  - [`docs/architecture/02-web-runtime.md`](docs/architecture/02-web-runtime.md)
  - [`docs/architecture/03-storage-and-savestate.md`](docs/architecture/03-storage-and-savestate.md)
  - [`docs/architecture/04-verification-and-oracle.md`](docs/architecture/04-verification-and-oracle.md)
  - [`docs/architecture/05-performance-budget.md`](docs/architecture/05-performance-budget.md)
  - [`docs/architecture/06-local-native-server.md`](docs/architecture/06-local-native-server.md)
- **System Specifications (35 Total)**: [`docs/systems/README.md`](docs/systems/README.md)
  - **Implemented (14, Phases 1–13)**: `nes.md`, `msx.md`, `snes.md`, `nds.md`, `psp.md`, `gba.md`, `gb.md`, `psx.md`, `pce.md`, `pc88.md`, `md.md`, `sms.md`, `x68k.md`, `pc98.md`
  - **Drafted — Wave 1 Remaining (2, Phases 14–15)**: `n64.md`, `dc.md`
  - **Drafted — Wave 2 (15, Phases 16–21)**: `saturn.md`, `32x.md`, `neogeo.md`, `cps.md`, `ws.md`, `ngp.md`, `vb.md`, `dos.md`, `fmtowns.md`, `mcd.md`, `c64.md`, `amiga.md`, `coleco.md`, `atari.md`, `lynx.md`
  - **Drafted — Wave 3 Next-Gen 3D (4, Phases 22–25)**: `3ds.md`, `gc.md`, `ps2.md`, `vita.md`
- **Compliance & Legal Governance**:
  - [`docs/compliance/clean-room.md`](docs/compliance/clean-room.md)
  - [`docs/compliance/license-and-sbom.md`](docs/compliance/license-and-sbom.md)
  - [`docs/compliance/trademark-and-assets.md`](docs/compliance/trademark-and-assets.md)

## Developer Setup, Build & Verification

Install the local compliance pre-commit hook before making any commits:

```bash
./tools/compliance/install-hooks.sh
./tools/compliance/check-repo.sh --all
```

### Build WebAssembly Engines (`wasm32-unknown-unknown + simd128`)

```bash
npm --prefix apps/web run build:wasm:nes
npm --prefix apps/web run build:wasm:msx
npm --prefix apps/web run build:wasm:snes
npm --prefix apps/web run build:wasm:nds
npm --prefix apps/web run build:wasm:psp
npm --prefix apps/web run build:wasm:gba
npm --prefix apps/web run build:wasm:gb
npm --prefix apps/web run build:wasm:psx
npm --prefix apps/web run build:wasm:pce
npm --prefix apps/web run build:wasm:pc88
npm --prefix apps/web run build:wasm:md
npm --prefix apps/web run build:wasm:sms
npm --prefix apps/web run build:wasm:x68k
npm --prefix apps/web run build:wasm:pc98
npm --prefix apps/web run dev
```

### Fetch Open Test Suites & Run Phase 5–13 Verification

All open-source CPU vectors and hardware test ROMs/homebrew releases are pinned by SHA-256 in [`tests/fetch-suites.toml`](tests/fetch-suites.toml) and downloaded on demand into git-ignored `local/test-suites/`, while clean-room synthetic PC-8801 2D `.d88`, Sharp X68000 / X68030 `.xdf`/`.dim`/`.hdf`, and PC-9801 / PC-9821 `.fdi`/`.hdi` hardware test images are generated deterministically on demand via [`tools/pc88-open-tests/generate_pc88_tests.py`](tools/pc88-open-tests/generate_pc88_tests.py), [`tools/x68k-open-tests/generate.py`](tools/x68k-open-tests/generate.py), and [`tools/pc98-open-tests/generate_pc98_tests.py`](tools/pc98-open-tests/generate_pc98_tests.py):

```bash
# Fetch & verify PSP (chriopter/psp-graphicsdemo, SandstoneDev/PSPBench, chriopter/pspdx-demo —
# all unencrypted PSPSDK EBOOT.PBP, zero Kirk keys), GBA (jsmolka/gba-tests), GB/GBC
# (SingleStepTests/sm83, Blargg, Mooneye, SameSuite, dmg-acid2, cgb-acid2), PSX
# (SingleStepTests/r3000, JaCzekanski/ps1-tests), PCE/SuperGrafx/CD-ROM²
# (SingleStepTests/huc6280 & wdc65c02, yhzmr442 VDC/SGX, David Shadoff Sound/Mouse/Keyboard/CD-Seek, joypad-tester),
# Z80 vectors (SingleStepTests/z80 + z80test shared by MSX & PC-8801), Mega Drive
# (megadoctor, stereo-test, svpdev, SGDK technical samples), and SMS/GG/SG-1000
# (SMSmemtest, orion-bios, smsggdj, SheepASheep, waternet, cinder-well-sms, sms-rogue, sudoku-sms);
# prior systems use --system nes|msx|snes|nds
python3 tools/test-fetch/fetch-suites.py --system psp
python3 tools/test-fetch/fetch-suites.py --system psp --verify-only
python3 tools/test-fetch/fetch-suites.py --system gb
python3 tools/test-fetch/fetch-suites.py --system gb --verify-only
python3 tools/test-fetch/fetch-suites.py --system gba
python3 tools/test-fetch/fetch-suites.py --system gba --verify-only
python3 tools/test-fetch/fetch-suites.py --system psx
python3 tools/test-fetch/fetch-suites.py --system psx --verify-only
python3 tools/test-fetch/fetch-suites.py --system pce
python3 tools/test-fetch/fetch-suites.py --system pce --verify-only
python3 tools/test-fetch/fetch-suites.py --suite single-step-z80 --suite z80test
python3 tools/test-fetch/fetch-suites.py --suite single-step-z80 --suite z80test --verify-only

# Generate & SHA-256 verify the 5 clean-room PC-8801 2D .d88 hardware test disks into local/test-suites/pc88/open-tests/
python3 tools/pc88-open-tests/generate_pc88_tests.py
python3 tools/pc88-open-tests/generate_pc88_tests.py --verify

# Fetch & verify Sega Mega Drive (sys-md) and SMS / Game Gear / SG-1000 (sys-sms) open test suites
python3 tools/test-fetch/fetch-suites.py --system md
python3 tools/test-fetch/fetch-suites.py --system md --verify-only
python3 tools/test-fetch/fetch-suites.py --system sms
python3 tools/test-fetch/fetch-suites.py --system sms --verify-only

# Fetch MIT Sharp X68000 Tier 1/2 assets (SingleStepTests/m68000 + buffis/x68k-testipl) & generate all 6 clean-room .xdf/.dim/.hdf test images
python3 tools/test-fetch/fetch-suites.py --system x68k
python3 tools/test-fetch/fetch-suites.py --system x68k --verify-only
python3 tools/x68k-open-tests/generate.py
python3 tools/x68k-open-tests/generate.py --verify

# Generate & SHA-256 verify the 6 clean-room PC-9801 / PC-9821 .fdi/.hdi hardware test images into local/test-suites/pc98/open-tests/
python3 tools/pc98-open-tests/generate_pc98_tests.py
python3 tools/pc98-open-tests/generate_pc98_tests.py --verify

# Tier 1: Shared silicon & engine release suites (Phases 5–13: PSP, GB/GBC, GBA, PSX, PCE, PC-8801, Mega Drive, SMS/GG, X68000/X68030 & PC-9801/PC-9821)
cargo test -p wasmulator-cpu-mips-allegrex --release
cargo test -p wasmulator-sound-psp --release
cargo test -p wasmulator-psp-ge --release
cargo test -p wasmulator-psp --release
WASMULATOR_SM83_TESTS_DIR=local/test-suites/gb/single-step-sm83/v1 \
  cargo test -p wasmulator-cpu-sm83 --release
cargo test -p wasmulator-gb --release
cargo test -p wasmulator-cpu-arm --release
cargo test -p wasmulator-gba --release
cargo test -p wasmulator-cpu-mips-r3000a --release
cargo test -p wasmulator-cdrom-drive --release
cargo test -p wasmulator-sound-psx-spu --release
cargo test -p wasmulator-psx --release
WASMULATOR_HUC6280_TESTS_DIR=local/test-suites/pce/single-step-huc6280/v1 \
  WASMULATOR_WDC65C02_TESTS_DIR=local/test-suites/pce/single-step-wdc65c02/v1 \
  cargo test -p wasmulator-cpu-huc6280 --release
cargo test -p wasmulator-pce --release
WASMULATOR_Z80_TESTS_DIR=local/test-suites/single-step-z80/v1 \
  WASMULATOR_Z80TEST_DIR=local/test-suites/z80test \
  cargo test -p wasmulator-cpu-z80 --release
cargo test -p wasmulator-sound-opn --release
cargo test -p wasmulator-fdc-disk --release
cargo test -p wasmulator-jis-font --release
cargo test -p wasmulator-pc88 --release
cargo test -p wasmulator-cpu-m68k --release
cargo test -p wasmulator-sound-sn76489 --release
cargo test -p wasmulator-md --release
cargo test -p wasmulator-sms --release
cargo test -p wasmulator-sound-opm --release
cargo test -p wasmulator-x68k --release
cargo test -p wasmulator-jit-wasm --release
cargo test -p wasmulator-cpu-x86 --release
cargo test -p wasmulator-pc98 --release

# Tier 2: Declarative PSP, GBA, GB/GBC, PSX, PCE, PC-8801, Mega Drive, SMS/GG, X68000/X68030 & PC-9801/PC-9821 suites + SaveState/Rewind determinism checks
cargo run --release -p wasmulator-cli -- test-suite --manifest tests/suites/psp.toml
cargo run --release -p wasmulator-cli -- test-suite --manifest tests/suites/gb.toml
cargo run --release -p wasmulator-cli -- test-suite --manifest tests/suites/gba.toml
cargo run --release -p wasmulator-cli -- test-suite --manifest tests/suites/psx.toml
cargo run --release -p wasmulator-cli -- test-suite --manifest tests/suites/pce.toml
cargo run --release -p wasmulator-cli -- test-suite --manifest tests/suites/pc88.toml
cargo run --release -p wasmulator-cli -- test-suite --manifest tests/suites/md.toml
cargo run --release -p wasmulator-cli -- test-suite --manifest tests/suites/sms.toml
cargo run --release -p wasmulator-cli -- test-suite --manifest tests/suites/x68k.toml
cargo run --release -p wasmulator-cli -- test-suite --manifest tests/suites/pc98.toml
```

### Phase 5.5 Local Native Server (`wasmulator serve` & `npx @wasmulator/server`) & Cranelift JIT

Both official server hosts wrap the exact same shared Rust Tier-3 host crates (`crates/host/engine`, `crates/host/renderer-wgpu`, `crates/host/server`) and speak the identical `LocalServerProtocol v1` wire protocol over `ws://127.0.0.1:<port>` (with standalone unified host `wgpu` rendering, adaptive Tier A Lossless Raw/LZ4 & Tier B `WebCodecs` H.264/AV1 transport, 48 kHz PCM audio, 0-copy local directories + browser drag-and-drop Dual Media Source, and pure-Rust Cranelift 64-bit JIT):

```bash
# Option 1: Pure Rust single-binary local server (zero Node.js dependency, strict 127.0.0.1 loopback)
cargo run --release -p wasmulator-cli -- serve \
  --roms-dir ~/roms \
  --saves-dir ~/saves \
  --firmware-dir ~/firmware \
  --port 17890

# Option 1 (Safari / strict HTTPS -> loopback environments): serve apps/web locally with COOP/COEP
cargo run --release -p wasmulator-cli -- serve \
  --serve-web apps/web/dist \
  --roms-dir ~/roms \
  --saves-dir ~/saves

# Option 2: Node.js napi-rs server via npx (zero Rust toolchain required for published packages)
npx @wasmulator/server --roms-dir ~/roms --saves-dir ~/saves
npx @wasmulator/server --serve-web --roms-dir ~/roms --saves-dir ~/saves

# Phase 5.5 verification: Cranelift Stage 2B JIT parity, Tier-3 host crates, CLI serve & Dual-Host conformance
cargo test -p wasmulator-jit-native --release
cargo test -p wasmulator-cpu-mips-allegrex --features native-jit --release
cargo test -p wasmulator-psp --features native-jit --release
cargo test -p wasmulator-native-engine --release
cargo test -p wasmulator-renderer-wgpu --release
cargo test -p wasmulator-local-server --release
cargo test -p wasmulator-server-napi --release
cargo build -p wasmulator-cli --release
cargo build -p wasmulator-server-napi --release
cargo test -p wasmulator-cli --test serve_cli --release
WASMULATOR_RUST_CLI_BIN="$(pwd)/target/release/wasmulator" npm --prefix apps/server test
```

### Phase 12 Sharp X68000 / X68030 CLI, TUI, GDB & Benchmark Examples

```bash
# Headless X68000 / X68030 run (.xdf/.dim/.hdf/.hds auto-detected; Clean-Room HLE IPL/IOCS + embedded jis-font default;
# optional BYO firmware via --firmware x68k-ipl=... / x68k-cgrom=... / x68k-scsi=...; persists CoW HDD WCOV overlay via --save)
cargo run --release -p wasmulator-cli -- run --system x68k --profile x68000-xvi --x68k-ram-mb 4 \
  --media local/test-suites/x68k/open/x68k-video-crtc-cynthia-vicon.xdf \
  --frames 120 --dump-frame out/x68k-video.png --dump-audio out/x68k-video.wav

# X68030 (25 MHz MC68030 + on-chip PMMU + MC68881/68882 FPU) & CoW HDD (.hdf + WCOV overlay persistence)
cargo run --release -p wasmulator-cli -- run --system x68k --profile x68030 \
  --media local/test-suites/x68k/open/x68030-isa-pmmu-fpu.xdf --frames 120 --dump-frame out/x68030.png
cargo run --release -p wasmulator-cli -- run --system x68k --profile x68000-xvi \
  --hdd local/test-suites/x68k/open/x68k-hle-iocs-cow-hdd.hdf --save saves/x68k-hdd.wcov --frames 120

# Full Terminal TUI & Motorola 68k big-endian GDB RSP server for X68000 / X68030
cargo run --release -p wasmulator-cli -- tui --profile x68030 \
  --media local/test-suites/x68k/open/x68030-isa-pmmu-fpu.xdf
cargo run --release -p wasmulator-cli -- debug --profile x68000-xvi \
  --media local/test-suites/x68k/open/x68k-video-crtc-cynthia-vicon.xdf --gdb 127.0.0.1:2345

# Native headless X68000 / X68030 throughput benchmarks (Phase 12 CLI budget: >= 8.0x realtime / >= 444 FPS)
cargo run --release -p wasmulator-cli -- bench --system x68k --profile x68000-xvi \
  --media local/test-suites/x68k/open/x68k-video-crtc-cynthia-vicon.xdf --frames 600 --warmup 60
cargo run --release -p wasmulator-cli -- bench --system x68k --profile x68030 \
  --media local/test-suites/x68k/open/x68030-isa-pmmu-fpu.xdf --frames 600 --warmup 60
```

> **Sharp X68000 / X68030 Clean-Room HLE IPL/IOCS, Embedded `jis-font` CGROM, CoW `WCOV` HDD & Optional BYO ROMs**:
> - **Clean-Room HLE IPL/IOCS & Embedded JIS Kanji**: Boots standard `.xdf` / `.dim` floppy disks (`FDD0`/`FDD1`) and `.hdf` / `.hds` SASI/SCSI hard disks (`HDD0`) out of the box using clean-room HLE IPL/IOCS `TRAP #15` services and embedded Public-Domain `jis-font` 16×16 JIS X 0208 Kanji + 8×16 ANK bitmaps (`$F00000..$FBFFFF`) — **zero proprietary Sharp IPL, CGROM, SCSI, or Human68k binaries in Git**.
> - **Optional BYO Firmware Slots (`x68k-ipl`, `x68k-cgrom`, `x68k-scsi`)**: User-supplied local 128 KiB IPL ROMs (including MIT `buffis/x68k-testipl`), 768 KiB CGROM dumps, or 8 KiB SCSI Boot ROMs can optionally be mounted via the browser OPFS firmware manager or CLI (`--firmware x68k-ipl=...`, `--firmware x68k-cgrom=...`, `--firmware x68k-scsi=...`), reverting cleanly to HLE when cleared.
> - **Copy-on-Write (`WCOV` v1) Streaming HDD & Multi-Profile Hardware**: Large `> 64 MiB` `.hdf`/`.hds` drives stream read-only through `HostFileBlockStorage` (CLI / `wasmulator-native-engine`) / `FileReaderSync` (Web) wrapped in `wasmulator-runtime::CowBlockStorage`, persisting only dirty 4 KiB blocks as sparse `WCOV` overlays (`--save` / OPFS). Supports `x68000-ace` (10 MHz 68000), `x68000-xvi` (16 MHz 68000, 2–12 MiB RAM), and `x68030` (25 MHz MC68030 + on-chip PMMU + MC68881/68882 FPU + 4 MiB 32-bit High RAM), live Text/GVRAM/BG/Sprite toggles, 16/128-sprite-per-line mode, YM2151 OPM + OKI MSM6258 ADPCM (HD63450 DMAC Ch3), and 6 deterministic clean-room test images via `tools/x68k-open-tests/generate.py`.

### Phase 13 NEC PC-9801 / PC-9821 CLI, TUI & Benchmark Examples

```bash
# Headless PC-9801 / PC-9821 run (Clean-Room HLE BIOS + embedded jis-font default;
# .fdi/.hdm/.nfd/.hdi/.nhd/.thd auto-detected; optional BYO ROMs via --firmware pc98-bios=... / pc98-font=... / pc98-sound=... / pc98-itf=...)
cargo run --release -p wasmulator-cli -- run --system pc98 --pc98-profile pc9821 \
  --media local/test-suites/pc98/open-tests/pc98-pegc-386-pm-fpu.fdi \
  --frames 120 --dump-frame out/pc98-pegc.png --dump-audio out/pc98-pegc.wav

# Co-mounted FDD0 + sparse CoW HDD0 run (persists sparse WCOV overlay cleanly without mutating base .hdi)
cargo run --release -p wasmulator-cli -- run --system pc98 --pc98-profile pc9821 \
  --media local/test-suites/pc98/open-tests/pc98-fdd-hdd-cow.fdi \
  --hdd local/test-suites/pc98/open-tests/pc98-hdd-boot.hdi \
  --frames 120 --dump-frame out/pc98-fdd-hdd.png

# Full Terminal TUI & x86/i386 GDB Remote Serial Protocol server for PC-9801 / PC-9821
cargo run --release -p wasmulator-cli -- tui --system pc98 \
  --media local/test-suites/pc98/open-tests/pc98-ipl-gdc-kanji.fdi
cargo run --release -p wasmulator-cli -- debug --system pc98 --gdb 127.0.0.1:2345

# Native headless PC-98 throughput benchmark (Phase 13 CLI budget: >= 5.0x realtime / >= 300 FPS)
cargo run --release -p wasmulator-cli -- bench --system pc98 \
  --media local/test-suites/pc98/open-tests/pc98-grcg-egc-16col.fdi \
  --frames 1200 --warmup 120
```

> **NEC PC-9801 / PC-9821 Clean-Room HLE BIOS, Embedded `jis-font`, CoW OPFS HDD & Optional BYO ROMs**:
> - **Clean-Room x86 Lineage & Stage 2 `jit-wasm`**: Implements NEC V30 (`pc9801vm`), 80286 (`pc9801vx`), and Win95-class 80386DX + 80387 x87 FPU (`pc9821`, 32-bit Protected Mode, 4 KiB hardware paging, V86, TSS) in `crates/chips/cpu-x86` with 100% bit-exact parity across Interpreter, Stage 1 IR, and Stage 2 shared `crates/core/jit-wasm` WASM-JIT (`wasmulator-pc98.wasm` gzipped budget ≤ 1.7 MiB).
> - **Dual μPD7220 GDC, GRCG/EGC, 256-Color PEGC & Audio**: Renders 80×25 text/Kanji + 640×400 16-color GRCG/EGC (56.42 Hz 24.8 kHz) and PC-9821 640×480 256-color PEGC (60.0 Hz 31.4 kHz), paired with shared `sound-opn` (PC-9801-26K YM2203 / PC-9801-86 YM2608 + 32 KiB 16-bit Stereo PCM FIFO) + CS4231 WSS + PIT beeper into the 48 kHz Sinc DRC resampler.
> - **Clean-Room HLE BIOS, Embedded `jis-font` & CoW OPFS HDD**: Boots `.fdi`/`.d88`/`.hdm`/`.nfd` floppies, `.hdi`/`.nhd`/`.thd` SASI/IDE HDDs (via `FileReaderSync` >64 MiB streaming + sparse 4 KiB `WCOV` Copy-on-Write OPFS overlays), and PC-9821 IDE CD-ROMs (`cdrom-drive`) out of the box using clean-room HLE BIOS (`INT 18h/19h/1Ah/1Bh/1Ch/1Fh`) and embedded Public-Domain `jis-font` — **zero proprietary NEC ROMs in Git**, with optional local BYO ROM overrides (`pc98-bios`, `pc98-font`, `pc98-sound`, `pc98-itf`).

### Phase 11 Sega Mega Drive / Genesis & Independent SMS / Game Gear CLI, TUI & Benchmark Examples

```bash
# Headless Mega Drive run (.md/.gen/.smd auto-detected; persists SRAM/EEPROM via --save)
cargo run --release -p wasmulator-cli -- run --system md --region ntsc-u \
  --md-pad-mode 6-button --save saves/md.srm --frames 180 \
  --dump-frame out/md.png --dump-audio out/md.wav

# Full Terminal TUI & Motorola 68000 big-endian GDB RSP server for Mega Drive
cargo run --release -p wasmulator-cli -- tui --system md
cargo run --release -p wasmulator-cli -- debug --system md --gdb 127.0.0.1:2345

# Native headless Mega Drive throughput benchmark (Phase 11 CLI budget: >= 15.0x realtime / >= 900 FPS)
cargo run --release -p wasmulator-cli -- bench --system md --frames 1200 --warmup 120

# Headless SMS / Game Gear / SG-1000 run (.sms/.gg/.sg auto-detected; optional BYO --firmware sms-bios=... / gg-bios=...)
cargo run --release -p wasmulator-cli -- run --system sms --profile sms-japan-fm \
  --sms-fm-mode on --save saves/sms.sav --frames 180 \
  --dump-frame out/sms.png --dump-audio out/sms.wav
cargo run --release -p wasmulator-cli -- run --system sms --profile game-gear \
  --frames 180 --dump-frame out/gg.png

# Full Terminal TUI & Z80 GDB RSP server for SMS / Game Gear
cargo run --release -p wasmulator-cli -- tui --system sms
cargo run --release -p wasmulator-cli -- debug --system sms --gdb 127.0.0.1:2345

# Native headless SMS throughput benchmark (Phase 11 CLI budget: >= 25.0x realtime / >= 1500 FPS)
cargo run --release -p wasmulator-cli -- bench --system sms --frames 1200 --warmup 120
```

### NEC PC-8801, PC Engine / SuperGrafx / CD-ROM², PS1 / PSX, PSP, GBA & GB / GBC CLI, TUI & Benchmark Examples

```bash
# Headless PCE / SuperGrafx / CD-ROM² run (Clean-Room HLE System Card CD boot default;
# optional BYO System Card via --firmware pce-syscard=...; persists 2 KiB HUBM BRAM via --save)
cargo run --release -p wasmulator-cli -- run --system pce --profile supergrafx \
  --media local/test-suites/pce/sgx-tests/sg_test.pce \
  --pce-color-space rgb --pce-pad-mode 6-button --save saves/bram.brm \
  --frames 180 --dump-frame out/pce-sgx.png --dump-audio out/pce-sgx.wav

# CD-ROM² homebrew boot via clean-room HLE System Card stub (zero proprietary BIOS in Git)
cargo run --release -p wasmulator-cli -- run --system pce --profile cdrom2 \
  --media local/test-suites/pce/mouse-test/cd/pce_mouse.cue \
  --frames 240 --dump-frame out/pce-cd.png

# Full Terminal TUI for PCE / SuperGrafx (auto-detected Kitty / Sixel / Half-Block + HuC6280/MPR0-7/VDC/VCE/PSG/SCSI inspector)
cargo run --release -p wasmulator-cli -- tui --media local/test-suites/pce/vdc-tests/pce_test.pce

# HuC6280 GDB Remote Serial Protocol server for PCE / SuperGrafx
cargo run --release -p wasmulator-cli -- debug --media local/test-suites/pce/vdc-tests/pce_test.pce --gdb 127.0.0.1:2345

# Native headless PCE & SuperGrafx throughput benchmarks (Phase 9 CLI budget: >= 15.0x realtime / >= 900 FPS)
cargo run --release -p wasmulator-cli -- bench --system pce \
  --media local/test-suites/pce/vdc-tests/pce_test.pce --frames 1200 --warmup 120
cargo run --release -p wasmulator-cli -- bench --system pce --profile supergrafx \
  --media local/test-suites/pce/sgx-tests/sg_test.pce --frames 1200 --warmup 120

# Headless PC-8801 run (Clean-Room HLE N88-BASIC / Disk IPL BIOS + embedded jis-font default;
# optional BYO ROMs via --firmware pc88-n88=... / pc88-disk=... / pc88-kanji=...)
cargo run --release -p wasmulator-cli -- run --system pc88 --profile pc8801ma \
  --media local/test-suites/pc88/open-tests/pc88-gvram-alu-palette.d88 \
  --frames 120 --dump-frame out/pc88.png

# Full Terminal TUI for PC-8801 (auto-detected Kitty / Sixel / Half-Block + Dual-Z80/GVRAM/OPN/FDD inspector)
cargo run --release -p wasmulator-cli -- tui --system pc88 --profile pc8801ma \
  --media local/test-suites/pc88/open-tests/pc88-ipl-crtc-kanji.d88

# Z80 GDB Remote Serial Protocol server for PC-8801
cargo run --release -p wasmulator-cli -- debug --system pc88 --gdb 127.0.0.1:2345

# Native headless PC-8801 throughput benchmark (Phase 10 CLI budget: >= 15.0x realtime / >= 900 FPS)
cargo run --release -p wasmulator-cli -- bench --system pc88 \
  --media local/test-suites/pc88/open-tests/pc88-gvram-alu-palette.d88 \
  --frames 1200 --warmup 120
# Headless PSX run (Clean-Room HLE BIOS default; optional 512 KiB BYO BIOS via --firmware psx-bios=...;
# streams .cue/.bin/.iso/.chd/.m3u >64 MiB via FileBlockStorage & persists dual 128 KiB Memory Cards)
cargo run --release -p wasmulator-cli -- run --system psx \
  --psx-scale 2 --psx-pgxp --psx-dither --psx-controller dualshock \
  --mc0 saves/mc0.mcr --mc1 saves/mc1.mcr \
  --frames 120 --dump-frame out/psx.png --dump-gpu out/psx.wgp1

# Full Terminal TUI for PSX (auto-detected Kitty / Sixel / Half-Block + R3000A/COP0/GTE & VRAM/SPU/CD-ROM/SIO0 inspector)
cargo run --release -p wasmulator-cli -- tui --system psx

# MIPS32 R3000A GDB Remote Serial Protocol server for PSX
cargo run --release -p wasmulator-cli -- debug --system psx --gdb 127.0.0.1:2345

# Native headless PSX throughput benchmark (Phase 8 CLI budget: >= 5.0x realtime / >= 300 FPS)
cargo run --release -p wasmulator-cli -- bench --system psx --frames 600 --warmup 60

# Headless GB/GBC run (Clean-Room Instant Fast-Boot default; optional BYO boot ROM via --firmware gb-boot=... / gbc-boot=...)
cargo run --release -p wasmulator-cli -- run --system gb --profile cgb \
  --media local/test-suites/gb/acid2/cgb-acid2.gbc \
  --no-gb-color-correction --frames 120 --dump-frame out/cgb-acid2.png

# Full Terminal TUI for GB/GBC (auto-detected Kitty / Sixel / Half-Block + SM83/VRAM/MBC/OAM inspector)
cargo run --release -p wasmulator-cli -- tui --system gb \
  --media local/test-suites/gb/acid2/cgb-acid2.gbc

# Native headless GB/GBC throughput benchmark (Phase 7 CLI budget: >= 30.0x realtime / >= 1800 FPS)
cargo run --release -p wasmulator-cli -- bench --system gb \
  --media local/test-suites/gb/blargg/cpu_instrs/01-special.gb \
  --frames 1200 --warmup 120

# Headless PSP run with frame/audio/WGP1 dump or deterministic movie replay
cargo run --release -p wasmulator-cli -- run --system psp \
  --media local/test-suites/psp/graphicsdemo/EBOOT.PBP \
  --frames 180 --dump-frame out/psp.png

# Full Terminal TUI for PSP (auto-detected Kitty / Sixel / Half-Block + MIPS32/VFPU/HLE/GE inspector)
cargo run --release -p wasmulator-cli -- tui --system psp \
  --media local/test-suites/psp/graphicsdemo/EBOOT.PBP

# Native headless PSP throughput benchmark (Phase 5 CLI budget: >= 3.0x realtime / >= 180 FPS)
cargo run --release -p wasmulator-cli -- bench --system psp \
  --media local/test-suites/psp/graphicsdemo/EBOOT.PBP \
  --frames 1200 --warmup 120

# Headless GBA run (Clean-Room HLE BIOS default; optional 16 KiB BYO BIOS via --firmware gba-bios=/path/to/gba_bios.bin)
cargo run --release -p wasmulator-cli -- run --system gba \
  --media local/test-suites/gba/jsmolka-tests/arm/arm.gba \
  --frames 180 --dump-frame out/gba.png

# Full Terminal TUI for GBA (auto-detected Kitty / Sixel / Half-Block + ARM7TDMI/VRAM/DMA/Timer inspector)
cargo run --release -p wasmulator-cli -- tui --system gba \
  --media local/test-suites/gba/jsmolka-tests/arm/arm.gba

# Native headless GBA throughput benchmark (Phase 6 CLI budget: >= 15.0x realtime / >= 900 FPS)
cargo run --release -p wasmulator-cli -- bench --system gba \
  --media local/test-suites/gba/jsmolka-tests/arm/arm.gba \
  --frames 1200 --warmup 120
```

> **PC Engine / SuperGrafx / CD-ROM² Clean-Room HLE System Card Default & Optional BYO `pce-syscard`**:
> - **HuCard, SuperGrafx & Clean-Room HLE CD-ROM² Boot**: Runs `.pce`/`.sgx` HuCards (including 512 B copier strip, 384/768 KiB mirroring, 2.5 MiB bank-switched HuCards, 32 KiB on-card RAM, Ten no Koe Bank) and SuperGrafx dual-VDC + HuC6202 VPC out of the box, plus boots open-source CD-ROM² homebrew discs (`.cue`/`.bin`/`.iso`/`.chd`) via clean-room `$E000..=$E0FF` HLE System Card vectors with **zero proprietary System Card ROM bytes in Git**.
> - **Optional BYO System Card (`pce-syscard`)**: User-supplied local System Card ROMs (v1.0–v3.0 / Arcade Card, `64–256 KiB`) can optionally be mounted via the browser OPFS firmware manager or CLI (`--firmware pce-syscard=/path/to/syscard3.pce`) for authentic native System Card boot, with instant clean revert to HLE on clear.
> - **Audio, Storage & Input**: Mixes HuC6280 6-ch stereo wavetable PSG/DDA/LFO + OKI MSM5205 ADPCM + Red Book CD-DA into 48 kHz Sinc DRC, streams `> 64 MiB` optical discs synchronously via `FileBlockStorage` (CLI) / `FileReaderSync` (Web), persists `2 KiB` `HUBM` Backup RAM (Slot 2 / `--save`), and supports 4P Multitap, 2-button & 6-button Avenue Pad 6, Turbo I/II, VCE RGB/Composite color spaces, and authentic 16-sprite/line hardware toggle.

> **NEC PC-8801 Clean-Room HLE N88-BASIC / Disk IPL BIOS, Embedded `jis-font` & Optional BYO ROMs**:
> - **Clean-Room HLE BIOS & Embedded Public-Domain JIS Kanji Font**: Boots standard `.d88`/`.d77`/`.dsk` IPL disks (Drives 1–2 via authentic Dual-Z80 `i8255` PPI + μPD765A FDC) and `.t88`/`.cmt` cassettes out of the box with built-in HLE N88-BASIC/Disk BIOS and embedded Public-Domain Shinonome 16×16 JIS X 0208 Kanji + 8×16 ANK bitmaps (`crates/chips/jis-font`) — **zero proprietary NEC ROMs in Git**.
> - **Optional BYO ROM Slots (`pc88-n88`, `pc88-n88-0..3`, `pc88-disk`, `pc88-kanji`)**: User-supplied local NEC ROMs can optionally be mounted via the browser OPFS firmware manager or CLI (`--firmware pc88-n88=/path/to/n88.rom`, etc.) for native Main/Sub-CPU/Kanji execution, reverting cleanly to HLE and embedded `jis-font` when cleared.
> - **Hardware Profiles, Sound Board II & Open Test Generator**: Supports `PC-8801mkII SR` (4 MHz / YM2203 OPN) and `PC-8801MA` (8 MHz / YM2608 OPNA with 6 FM + 3 SSG + 6-ch procedural Rhythm + 256 KiB ADPCM-B), `V2`/`V1H`/`V1S`/`N` boot modes (`55.42 Hz` 24 kHz / `60.05 Hz` 15 kHz), `640×200` (with optional CRT scanlines) & `640×400` planar GVRAM + Hardware ALU + 512-color analog palette, `12×8` JIS/Intl keyboard + OPN joypad + relative bus mouse, writable `.d88` persistence, and 5 deterministic clean-room hardware test disks generated via `tools/pc88-open-tests/generate_pc88_tests.py`.

> **PS1 / PSX Clean-Room HLE BIOS Default, Optional BYO `psx-bios` (`512 KiB`) & `.cue`/`.bin`/`.iso`/`.chd` Streaming**:
> - **Clean-Room HLE BIOS Default & Zero Proprietary BIOS/Keys**: Boots `PS-X EXE` homebrew and ISO9660 `SYSTEM.CNF` discs (`NTSC 59.94 Hz` / `PAL 50.00 Hz` auto-detected) via clean-room `A0`/`B0`/`C0` HLE kernel services with **zero proprietary BIOS dumps or keys in Git**.
> - **Optional BYO BIOS (`psx-bios`, `512 KiB`)**: User-supplied local `512 KiB` PSX BIOS images can optionally be mounted via the browser OPFS firmware manager or CLI (`--firmware psx-bios=/path/to/psx_bios.bin` / `--bios psx-bios=...`) for full native BIOS execution from `0xBFC0_0000`, with instant clean revert to HLE BIOS on clear.
> - **Streaming Optical Media, `1×–4×` `SHADER_PSX_3D` + PGXP & DualShock/Memory Cards**: Streams `.cue`/`.bin`/`.iso`/`.chd` (v4/v5 `cdzl`/`cdfl`/LZMA/LZ4) and `.m3u` multi-disc playlists (> 64 MiB) synchronously via `FileBlockStorage` (CLI) and `FileReaderSync`/OPFS (Web) with zero full-disc RAM copies, hot-swaps discs without resetting RAM, renders `1×–4×` hardware 3D with PGXP + 4×4 Bayer dithering + `1 MiB` VRAM Virtual RTTs, mixes 24-ch SPU ADPCM + Reverb + XA-ADPCM/CD-DA into 48 kHz Sinc DRC, and persists dual `128 KiB` Memory Cards (`mc0`/`mc1`) alongside PSX GameShark cheats.

> **GB / GBC Clean-Room Instant Fast-Boot Default & Optional BYO Boot ROMs (`gb-boot` / `gbc-boot`)**:
> - **Clean-Room Instant Fast-Boot**: Initializes exact post-boot DMG-ABC / CGB / CGB DMG-compat CPU registers, HRAM, VRAM, and I/O state out of the box with **zero proprietary boot ROM bytes in Git**.
> - **Optional BYO Boot ROMs (`gb-boot` 256 B, `gbc-boot` 2304 B)**: User-supplied local DMG/CGB boot ROMs can optionally be mounted via the browser OPFS firmware manager or CLI (`--firmware gb-boot=/path/to/dmg_boot.bin` / `--firmware gbc-boot=/path/to/cgb_boot.bin`) for authentic boot animation and `$FF50` cartridge handoff.
> - **Cartridge MBCs, RTC, Rumble & Calibration**: Supports `ROM Only`, `MBC1`/`MBC1M`, `MBC2`, `MBC3`/`MBC30` (+ 48-byte latched RTC persistence), `MBC5` (+ Rumble haptic telemetry), `HuC1`, and `MMM01`, alongside hardware profiles (`auto|dmg|cgb`), selectable 4-shade DMG palettes (`classic-olive`, `pocket-gray`, `grayscale`, custom), CGB reflective LCD color correction, and Game Genie / GameShark cheats.

> **PSP Clean-Room HLE Kernel, Zero Kirk Keys, `1×–4×` GU 3D & UMD ISO/CSO Streaming**:
> - **Clean-Room HLE `sce*` Kernel & Zero Kirk Keys**: Executes unencrypted static ELF, relocatable PRX, `EBOOT.PBP`, and unencrypted/user-decrypted UMD `.iso`/`.cso` images out of the box with **zero proprietary firmware, PRX, fonts, or Kirk AES/ECDSA decryption keys in Git** (encrypted `~PSP` executables display a neutral informational notice without attempting decryption). Includes clean-room loopback stubs for `sceNet*`/`sceWlan*`/`sceNetAdhoc*` and optional local BYO font mounting (`psp-font`).
> - **`1×–4×` Hardware GU 3D, Virtual EDRAM RTT & Stage 2 WASM-JIT**: Allegrex MIPS32/FPU/VFPU runs via Stage 1 IR+`simd128` and optional Stage 2 `WasmJitBackend`; WebGPU (primary) and WebGL2 (fallback) run dedicated `SHADER_PSP_GU` pipelines with `1×–4×` internal scaling and GPU→GPU Virtual EDRAM Render Targets (`FBP`/`ZBP`) with zero synchronous CPU readback stalls.
> - **UMD ISO/CSO `FileReaderSync`, `ms0:/` OPFS, Async WebCodecs, `sceUtility` & CWCheat**: Large UMD `.iso`/`.cso` images stream instantaneously at 0 s startup via Worker `FileReaderSync` + 64 KiB Rust LRU cache (with optional **Pin to OPFS**), `ms0:/` persists to OPFS with multi-tab lock guard, `sceMpeg` streams H.264 through a non-blocking Worker WebCodecs prefetch ring (with silent headless/fallback skip), `sceUtility` bridges cleanly to Vanilla TS Web modals / deterministic CLI auto-confirm, and CWCheat/Raw RAM cheats apply once per frame.

> **GBA Clean-Room HLE BIOS Default & Optional BYO BIOS (`gba-bios`)**:
> - **Clean-Room HLE BIOS**: GBA boots cartridges and handles documented SWI calls (`SoftReset`, `RegisterRamReset`, `Halt`, `IntrWait`, `VBlankIntrWait`, `Div`/`Sqrt`/`ArcTan*`, `CpuSet`/`CpuFastSet`, `BgAffineSet`/`ObjAffineSet`, `BitUnPack`, `LZ77`/`Huff`/`RL`/`Diff` decompression, `MidiKey2Freq`, `SoundDriver*`) out of the box with **zero proprietary BIOS bytes in Git**.
> - **Optional BYO BIOS (`gba-bios`, 16 KiB)**: User-supplied local 16 KiB BIOS dumps can optionally be mounted via the browser OPFS firmware manager (`gba-bios`) or CLI (`--firmware gba-bios=/path/to/gba_bios.bin` / `--bios gba-bios=/path/to/gba_bios.bin`) for exact BIOS read-latch parity.
> - **Cartridge Saves, RTC & Display**: SRAM (32 KiB), EEPROM (512 B / 8 KiB), Flash (64 KiB / 128 KiB), and GPIO Seiko S-3511A RTC auto-detect and persist automatically to OPFS, paired with the GBA reflective LCD gamma/color-correction toggle and GameShark/Action Replay cheat support. (Prior-phase optional BYO firmware slots — NDS `nds-bios7`/`nds-bios9`/`nds-firmware`, SNES `snes-dsp1`–`snes-dsp4`, and MSX C-BIOS/BYO-BIOS — remain supported identically.)

---

## 한국어 요약 (Korean Summary)

**wasmulator**는 **MIT 라이선스**와 **엄격한 클린룸 원칙** 아래 Rust로 개발하는 **성능 우선 멀티 플랫폼 에뮬레이터(Web WASM + CLI/TUI + 선택적 Phase 5.5 로컬 네이티브 서버)**입니다.

- **현재 진행 현황**: **35종 중 14종 + Phase 5.5 로컬 네이티브 서버 완료 (Phase 0–13 + Phase 4.5 + Phase 5.5 완료 — 4-Tier 클린 아키텍처)** — 총 **49개 Rust 워크스페이스 크레이트**(Tier 0 `crates/core/*` 5개 [`api`, `runtime`, `wasm-abi`, `jit-wasm`, `jit-native`], Tier 1 공용 칩 `crates/chips/*` 25개, Tier 2 독립 `.wasm` 시스템 엔진 `crates/systems/*` 14개, Tier 3 호스트 `crates/host/*` 4개 [`engine`, `renderer-wgpu`, `server`, `server-napi`], Tier 4 `apps/cli` 1개) + `apps/server`(`@wasmulator/server`) + `apps/web`(14개 `build:wasm:*` 스크립트 + `WasmHybridCore`/`LocalServerCore` 통합 `CoreInstance` + COOP/COEP `_headers`), 3채널 릴리스·Homebrew 패키징 및 선언형 테스트 스위트 14종(`tests/suites/*.toml`) 구현·검증 완료. (**Phase 1** NES 20+ 매퍼 · **Phase 2** MSX1/2/2+·2벌식·Y8950/OPL4 · **Phase 3** SNES 65C816·SPC700·확장칩 9종 · **Phase 4 & 4.5** NDS 듀얼 CPU·`1×–4×` `SHADER_NDS_3D`·`DISPCAPCNT` Virtual RTT·128B 4P `InputFrame`/`WMOV` v2·선언형 CI 매트릭스 · **Phase 5** PSP Allegrex·Stage 2A `crates/core/jit-wasm`·클린룸 HLE `sce*`·GU 3D·UMD 스트리밍·비동기 WebCodecs·CWCheat · **Phase 5.5** 로컬 네이티브 서버 `crates/host/{engine,renderer-wgpu,server,server-napi}`·Cranelift 64비트 JIT `crates/core/jit-native`·독립 호스트 `wgpu`·적응형 Raw/LZ4 및 WebCodecs 전송·이중 호스트 `wasmulator serve` & `npx @wasmulator/server`·`apps/web` `LocalServerCore` · **Phase 6** GBA ARM7TDMI·클린룸 HLE BIOS · **Phase 7** GB/GBC `cpu-sm83`·MBC1~5/HuC1/MMM01 · **Phase 8** PS1/PSX R3000A+GTE+PGXP·공용 `cdrom-drive`·24채널 SPU·`SHADER_PSX_3D` · **Phase 9** PC Engine/SuperGrafx/CD-ROM² HuC6280 · **Phase 10** NEC PC-8801 듀얼 Z80·공용 `sound-opn`/`fdc-disk`/`jis-font` · **Phase 11** Mega Drive `sys-md`(`cpu-m68k`) & 독립형 SMS/Game Gear/SG-1000 `sys-sms` · **Phase 12** Sharp X68000/X68030 MC68030 PMMU/FPU·`sound-opm`·`WCOV` CoW HDD · **Phase 13** NEC PC-9801/PC-9821 `cpu-x86` Win95급 386DX+80387·Stage 2 `crates/core/jit-wasm`·PEGC·스파스 `WCOV` CoW HDD 완료.)
- **대상 기종 (총 35종, Phase별 단일 엄격 게이트)**:
  - **완료 (14종, Phase 1–13 + Phase 4.5 & 5.5)**: `NES` · `MSX1/2/2+` · `SNES` · `NDS` · `PSP` · `GBA` · `GB/GBC` · `PS1/PSX` · `PC Engine / SuperGrafx / CD-ROM²` · `NEC PC-8801` · `Mega Drive` · 독립형 `SMS / Game Gear / SG-1000` · `Sharp X68000 / X68030` · `NEC PC-9801 / PC-9821`.
  - **남은 로드맵 (Phase 14–25, 잔여 21종 — 다음 예정: Wave 1 Phase 14 N64 & Phase 15 Dreamcast)**: **Wave 1 잔여 2종(Phase 14–15)**: `N64` · `Dreamcast` → **Wave 2 15종(Phase 16–21)**: `Saturn` + `32X`(P16) · `Neo Geo` + `CPS-1/2`(P17) · `WonderSwan` + `NGP` + `Virtual Boy`(P18) · `IBM PC/MS-DOS` + `FM Towns` + `Mega-CD`(P19) · `C64` + `Amiga 500/1200`(P20) · `ColecoVision` + `Atari 2600/7800` + `Atari Lynx`(P21) → **Wave 3 차세대 3D 4종(Phase 22–25, `wasm32` + 로컬 네이티브 서버 이중 빌드)**: `3DS`(Old+New) · `GameCube`(단독) · `PS2` · `PS Vita`. (**명시적 비목표**: PlayStation 3, Nintendo Switch, Nintendo Wii.)
- **공통 플랫폼 기능**: WebGPU 우선 + WebGL2 폴백(기종 전용 3D 셰이더 `ShaderPipelineId` `0..=3` 활성 / `4..=10` 예약, 내장 4종 + `.wshader.json` 커스텀 셰이더), SAB + Transferable 이중 모드, 16-tap+ SIMD Sinc 오디오 DRC, **128B 4P `InputFrame`·4P 진동(Rumble)·보조 디스플레이(`display_id = 1`)**, **스파스 `WCOV` CoW OPFS HDD 오버레이**, **2-백엔드 JIT**(Stage 2A `crates/core/jit-wasm` WASM-JIT + Stage 2B Cranelift `crates/core/jit-native` ARM64/x86-64 JIT), **선택적 로컬 네이티브 서버**(`crates/host/{engine,renderer-wgpu,server,server-napi}`, `wasmulator serve` & `npx @wasmulator/server`, 독립 호스트 `wgpu`, 적응형 Raw/LZ4·WebCodecs H.264/AV1 전송, Dual Media Source, `LocalServerCore`), 전 기종 실시간 Rewind(Dirty-Page XOR 델타+`lz4`), 결정론적 입력 무비(`WMOV` v2), 범용 메모리 치트 엔진, 중립 SVG 가상 터치 컨트롤러, 풀 터미널 TUI(`wasmulator tui`) + GDB-stub.
- **저작권·상표권 엄수**: 저장소와 BYO 모두에 상용 ROM, BIOS, 폰트, 암호화 키(PSP Kirk, NDS Blowfish, CPS-2/Kabuki XOR, Neo Geo, 3DS AES/boot9, PS Vita F00D 등 Wave 2/3 암호키 포함)를 일절 포함하지 않으며, 모든 소스 파일의 `SPDX-License-Identifier: MIT` 헤더와 `cargo-deny`/npm 허용 라이선스·CycloneDX SBOM을 자동 검수합니다.

## Legal Disclaimer

**wasmulator** is an independent, clean-room software project and is not affiliated with, endorsed by, or sponsored by any hardware manufacturer or game publisher. All implemented and planned system names referenced in this repository (including NES, SNES, MSX, NDS, PSP, GBA, GB/GBC, PS1/PSX, PC Engine / TurboGrafx-16 / SuperGrafx, PC-8801, Mega Drive / Genesis, Master System / Game Gear / SG-1000, Sharp X68000 / X68030, PC-9801 / PC-9821, Nintendo 64, Dreamcast, Sega Saturn, Sega 32X, Neo Geo, Capcom CPS-1/CPS-2, WonderSwan, Neo Geo Pocket, Virtual Boy, IBM PC / MS-DOS, FM Towns, Sega Mega-CD / Sega CD, Commodore 64, Amiga, ColecoVision, Atari 2600 / 7800 / Lynx, Nintendo 3DS, Nintendo GameCube, PlayStation 2, and PlayStation Vita) are used solely for descriptive compatibility identification and remain the trademarks of their respective owners. This repository contains **no commercial game ROMs, disc images, proprietary BIOS/firmware files, cryptographic keys, or copyrighted third-party assets**.

## License

Licensed under the [MIT License](LICENSE).
