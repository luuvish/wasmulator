# Architecture Overview

## 1. Design Philosophy: Four-Tier Clean Acyclic Architecture

Multi-system emulator platforms fail when they either (a) duplicate platform plumbing in every emulator, (b) couple GPU/networking into system cores, or (c) force every emulated hardware bus through slow virtual abstractions. **wasmulator** avoids all three traps using a strict **four-tier acyclic architecture** with clean `wasm ↔ native` symmetry:

```text
+-----------------------------------------------------------------------------+
| Tier 4: Applications (apps/web, apps/cli, apps/server)                      |
|  - apps/web: Vite + Pure Vanilla TS, Web Worker, WebGPU/WebGL2 (per-system  |
|    3D shaders + built-in/custom post shaders), AudioWorklet, OPFS, Virtual  |
|    Pad, unified CoreInstance (WasmHybridCore & LocalServerCore)             |
|  - apps/cli: Native Rust binary (run, test-suite, bench, compare, movie,    |
|    tui, debug --gdb, `wasmulator serve [--serve-web]`) consuming            |
|    host/engine + host/server                                                |
|  - apps/server (`@wasmulator/server`): Zero-dep Node.js CLI & JS API        |
|    (`npx @wasmulator/server`, `startServer()`) over host/server-napi        |
+-------------------------------+-----------------------------+---------------+
                                |                             |
       [Web: wasm32+simd128]    |                             | [Native Host: 64-bit]
       Hybrid ABI (core/wasm-abi)                             | LocalServerProtocol v1
                                |                             |
                                |     +-----------------------v-----------------------+
                                |     | Tier 3: Native Host Stack (crates/host/*, 4)  |
                                |     |  - host/engine (wasmulator-native-engine):    |
                                |     |    Shared 31-35 system factory, Cranelift     |
                                |     |    wiring, 0-copy OS File/Save storage,       |
                                |     |    256-512 MiB Rewind (zero wgpu/net deps)    |
                                |     |  - host/renderer-wgpu (wasmulator-renderer-   |
                                |     |    wgpu): Standalone Metal/Vulkan/DX12 2D/3D  |
                                |     |    WGP1 renderer (depends ONLY on core/api)   |
                                |     |  - host/server (wasmulator-local-server):     |
                                |     |    127.0.0.1 WS/HTTP, security, --serve-web,  |
                                |     |    adaptive Raw/LZ4 & WebCodecs transport,    |
                                |     |    composing host/engine + host/renderer-wgpu |
                                |     |  - host/server-napi (wasmulator-server-napi): |
                                |     |    Thin napi-rs .node FFI over host/server    |
                                |     +-----------------------+-----------------------+
                                |                             |
+-------------------------------v-----------------------------v---------------+
| Tier 2: System Engines (crates/systems/sys-* — 31 impl. / 35 planned)       |
|  - Independent per-system cores -> 35 single-target wasm32+simd128 modules  |
|    (31 implemented in Phases 1–21 [Wave 1 11/11 + Wave 2 15/15] + 4 planned |
|    in Phases 22–25: Wave 3 Next-Gen 3D)                                     |
|  - Static-dispatch internal buses, Fastmem page tables (with Dirty-Page     |
|    tracking) & EventScheduler (zero dyn in hot loops)                       |
+--------------------------------------+--------------------------------------+
                                       |  direct static Rust crate dependencies
+--------------------------------------v--------------------------------------+
| Tier 1: Reusable Silicon / Chip Crates (crates/chips/* — 38 implemented)    |
|  - Pure, no_std-compatible Rust chip implementations                        |
|  - CPUs: cpu-6502, cpu-z80, cpu-65816, cpu-spc700, cpu-arm (v4T/v5TE;       |
|    planned v6K/v7-A), cpu-mips-allegrex, cpu-sm83, cpu-mips-r3000a,         |
|    cpu-huc6280, cpu-m68k, cpu-x86, cpu-mips-vr4300i, cpu-sh4, cpu-sh2,      |
|    cpu-tlcs900h, cpu-v810; planned cpu-ppc, cpu-mips-ee (BlockExecutor)     |
|  - Sound/GPU/IO: sound-psg, sound-opll, sound-y8950, sound-opl4, sound-psp, |
|    sound-psx-spu, sound-opn, sound-sn76489, sound-opm, sound-aica,          |
|    sound-scsp, sound-okim6295, sound-rf5c68, sound-sid, psp-ge, n64-rcp,    |
|    dc-pvr2, saturn-vdp, snes-coproc, jis-font, cdrom-drive, fdc-disk        |
+--------------------------------------+--------------------------------------+
                                       |  pure platform contracts & runtime primitives
+--------------------------------------v--------------------------------------+
| Tier 0: Core Platform (crates/core/* — 5 crates)                            |
|  - core/api (wasmulator-core-api): no_std traits, 128B InputFrame, WGP1 ABI |
|  - core/runtime (wasmulator-runtime): EventScheduler, Fastmem, 16-tap+ SIMD |
|    Sinc DRC, BlockStorage LRU & WCOV v1 CoW, WMLT SaveState, Rewind, WMOV,  |
|    CheatEngine                                                              |
|  - core/wasm-abi (wasmulator-wasm-abi): Hybrid WASM<->JS ABI                |
|  - core/jit-wasm (wasmulator-jit-wasm): Stage 2A dynamic WASM-JIT (browser) |
|  - core/jit-native (wasmulator-jit-native): Stage 2B Cranelift JIT (native) |
+-----------------------------------------------------------------------------+
```

### Boundary Rules & `wasm ↔ native` Symmetry
- **Strict Acyclic Dependency Flow (`Tier 4 → Tier 3 → Tier 2 → Tier 1 → Tier 0`)**:
  - `crates/host/renderer-wgpu` depends **only** on `crates/core/api` (plus `wgpu`/`pollster`/`bytemuck`/`serde`) — zero `systems/*`, `host/engine`, or networking dependencies, keeping it reusable by `host/server`, future CLI GPU oracles, and future desktop GUIs.
  - `crates/host/engine` centralizes the native 31–35 system factory, Cranelift wiring, 0-copy OS file/save storage, and 256–512 MiB Rewind with **zero** `wgpu` or networking dependencies, shared cleanly by both `apps/cli` and `crates/host/server`.
  - `crates/host/server` composes `host/engine` + `host/renderer-wgpu` under `#![forbid(unsafe_code)]`, while `crates/host/server-napi` is a thin `napi-rs` FFI wrapper over `host/server`.
- **Clean `wasm ↔ native` Boundary Symmetry (`core/wasm-abi` + `core/jit-wasm` ↔ `host/*` + `core/jit-native`)**:
  - In pure browser mode, **Hybrid ABI** (`crates/core/wasm-abi`: `wasm-bindgen` for lifecycle, metadata, and UI controls; **Raw Linear Memory pointer views** for hot per-frame `InputFrame`, 2D pixels, 48 kHz audio, 3D `GpuCommandBuffer`, and sync `BlockStorage` transfers) eliminates serialization overhead, paired with Stage 2A `crates/core/jit-wasm`.
  - When paired with the optional **Local Native Server** ([`06-local-native-server.md`](06-local-native-server.md)), `apps/web`'s `CoreInstance` switches transparently to **`LocalServerProtocol v1`** over localhost WebSocket (`ws://127.0.0.1`) backed by `crates/host/server` (composing `host/engine` + `host/renderer-wgpu` + Stage 2B `crates/core/jit-native`), executing the exact same `Machine` trait natively on 64-bit host hardware.
- **Inside a System Engine (`sys-*`)**: **Zero dynamic dispatch and zero heap allocation in CPU/PPU/APU inner loops**. Chips communicate with their system bus via generic trait bounds (`Cpu::step<B: Bus>(&mut self, bus: &mut B)`) that monomorphize completely at compile time.

---

## 2. Monorepo Layout (Implemented + Planned)

```text
wasmulator/
├── Cargo.toml                         # Cargo workspace (79 Rust crates: 5 core/* + 38 chips/* + 31 systems/* + 4 host/* + apps/cli)
├── deny.toml                          # cargo-deny MIT-compatible license & advisory gate
├── docs/                              # Authoritative specs & compliance docs
├── packaging/
│   └── homebrew/wasmulator.rb         # [Phase 5.5] MIT Homebrew formula template for wasmulator CLI & local server
├── tests/
│   ├── fetch-suites.toml              # Pinned URL + license + SHA-256 open test manifest
│   └── suites/                        # Per-system open test manifests (31 implemented: nes..mcd; metadata/hashes only)
├── tools/compliance/                  # Pre-commit & CI hygiene checks
├── crates/
│   ├── core/                          # Tier 0 — Core Platform (5 crates, all implemented)
│   │   ├── api/                       # [wasmulator-core-api] Platform traits, 128B 4P InputFrame, Rumble/VMU, DebugInspector, ABI
│   │   ├── runtime/                   # [wasmulator-runtime] EventScheduler, Fastmem Dirty-Page, 16-tap+ SIMD Sinc DRC,
│   │   │                              # LRU & WCOV v1 CoW-Overlay BlockStorage, SaveState, Rewind, WMOV v2, Cheats
│   │   ├── wasm-abi/                  # [wasmulator-wasm-abi] Hybrid ABI (wasm-bindgen + raw linear-memory exports)
│   │   ├── jit-wasm/                  # [wasmulator-jit-wasm — Phase 5/13/14/15/16/19] Shared ISA-agnostic IR -> dynamic WASM-JIT emitter
│   │   └── jit-native/                # [wasmulator-jit-native — Phase 5.5/14/15/16/19] Cranelift (Apache-2.0 WITH LLVM-exception) ARM64/x86-64 JIT
│   ├── chips/                         # Tier 1 — Reusable Silicon (38 implemented P1–21 + 2 planned P23–24)
│   │   ├── cpu-6502/                  # [Implemented — P1/20/21] NES (2A03), C64 (MOS 6510) [P20], Atari 2600/7800 (6507/SALLY) & Lynx (65SC02) [P21]
│   │   ├── cpu-z80/                   # [Implemented — P2] MSX, PC-8801, MD, 32X [P16], SMS/GG/SG-1000, Neo Geo & CPS [P17], NGP [P18], MCD [P19], Coleco [P21]
│   │   ├── cpu-65816/                 # [Implemented — P3] SNES Main CPU + SA-1 coprocessor
│   │   ├── cpu-spc700/                # [Implemented — P3] SNES Audio CPU + S-DSP
│   │   ├── cpu-arm/                   # [Implemented — P4] NDS ARM9+ARM7, GBA ARM7 [P6], DC AICA ARM7DI [P15]; planned
│   │   │                              # ARMv6K (3DS ARM11 MPCore + VFPv2 [P22]) & ARMv7-A (Vita Cortex-A9 + NEON [P25])
│   │   ├── cpu-mips-allegrex/         # [Implemented — P5] PSP MIPS32 + VFPU (+ core/jit-wasm & core/jit-native [Phase 5.5])
│   │   ├── cpu-sm83/                  # [Implemented — P7] GB / GBC
│   │   ├── cpu-mips-r3000a/           # [Implemented — P8] PS1 R3000A + GTE; planned reuse as PS2 IOP [P24]
│   │   ├── cpu-huc6280/               # [Implemented — P9] PC Engine / SuperGrafx
│   │   ├── cpu-m68k/                  # [Implemented — P11–12/20] MD [P11], X68k/X68030 (68030+FPU) [P12], 32X & Saturn SCSP [P16], Neo Geo & CPS [P17], MCD [P19], Amiga 500/1200 (68000+68020) [P20]
│   │   ├── cpu-x86/                   # [Implemented — P13/19] PC-9801/9821 (V30/286/386DX+x87), WS (V30MZ) [P18], DOS & FM Towns (8086–386DX+x87 + core/jit-wasm & core/jit-native) [P19]
│   │   ├── cpu-mips-vr4300i/          # [Implemented — P14] Nintendo 64 MIPS III 64-bit (+ COP0 TLB + COP1 FPU + core/jit-wasm & core/jit-native)
│   │   ├── cpu-sh4/                   # [Implemented — P15] Sega Dreamcast Hitachi SH-4 @ 200 MHz (+ SIMD FPU + Store Queues + UTLB + core/jit-wasm & core/jit-native)
│   │   ├── cpu-sh2/                   # [Implemented — P16] Sega Saturn & Sega 32X Dual Hitachi SH-2 (SH7604) (+ 4 KiB cache/scratchpad + DIVU + DMAC + core/jit-wasm & core/jit-native)
│   │   ├── cpu-tlcs900h/              # [Implemented — P18] SNK Neo Geo Pocket / Color Toshiba TLCS-900/H (TMP95C061)
│   │   ├── cpu-v810/                  # [Implemented — P18] Nintendo Virtual Boy NEC V810 32-bit RISC (+ Bitstring + IEEE-754 FPU)
│   │   ├── cpu-ppc/                   # [Planned — Phase 23] Nintendo GameCube PowerPC 750CXe Gekko + Paired Singles (+ JIT)
│   │   ├── cpu-mips-ee/               # [Planned — Phase 24] PlayStation 2 MIPS64 R5900 Emotion Engine + 128-bit MMI + VU0/VU1 (+ JIT)
│   │   ├── sound-psg/                 # [Implemented — P1–2] AY-3-8910 / YM2149 (MSX, NES 5B, OPN/YM2610 SSG, Coleco SGM [P21])
│   │   ├── sound-opll/                # [Implemented — P1–2] YM2413 FM-PAC (MSX, NES VRC7, SMS FM)
│   │   ├── sound-y8950/               # [Implemented — P2] MSX-AUDIO (Y8950 FM + ADPCM)
│   │   ├── sound-opl4/                # [Implemented — P2/19] MoonSound (YMF278B OPL3 FM + wavetable PCM), DOS AdLib/SB16 (OPL2/OPL3) [P19]
│   │   ├── sound-psp/                 # [Implemented — P5] PSP VAG ADPCM, 32-voice SasCore, sceAudio mixer, pure-Rust MP3/ATRAC3+
│   │   ├── sound-psx-spu/             # [Implemented — P8] PS1 24-ch SPU (512 KiB Sound RAM, ADPCM, Gaussian, ADSR, reverb)
│   │   ├── sound-opn/                 # [Implemented — P10/17/19] YM2203/YM2608/YM2612/YM2610 OPNB (PC-88, MD, 32X [P16], PC-98, Neo Geo [P17], FM Towns & MCD [P19])
│   │   ├── sound-sn76489/             # [Implemented — P11/18/19/21] DCSG PSG / T6W28 stereo PSG (MD, 32X [P16], SMS/GG/SG-1000, NGP/NGPC [P18], MCD [P19], Coleco [P21])
│   │   ├── sound-opm/                 # [Implemented — P12/17] YM2151 OPM (Sharp X68000/X68030, Capcom CPS-1 [P17])
│   │   ├── sound-aica/                # [Implemented — P15] Sega Dreamcast Yamaha AICA 64-ch PCM/ADPCM/DSP + 2 MiB Wave RAM (reusing cpu-arm ARM7DI)
│   │   ├── sound-scsp/                # [Implemented — P16] Sega Saturn Yamaha YMF292-F SCSP 32-slot FM/PCM/DSP + 512 KiB Sound RAM (reusing cpu-m68k 68EC000)
│   │   ├── sound-okim6295/            # [Implemented — P17] OKI MSM6295 4-ch 4-bit ADPCM voice synthesizer (Capcom CPS-1 / CPS-2)
│   │   ├── sound-rf5c68/              # [Implemented — P19] Ricoh RF5C68 / RF5C164 8-ch PCM (Fujitsu FM Towns & Sega Mega-CD)
│   │   ├── sound-sid/                 # [Implemented — P20] MOS 6581 / 8580 SID analog multimode filter (Commodore 64)
│   │   ├── fdc-disk/                  # [Implemented — P2/10/19] WD2793 / TC8566 (MSX) + μPD765A (PC-88, X68k, PC-98, DOS & FM Towns [P19])
│   │   ├── jis-font/                  # [Implemented — P10/19] Compressed PD/MIT/CC0 16x16 JIS Kanji bitmap table (PC-88, X68k, PC-98, FM Towns [P19])
│   │   ├── snes-coproc/               # [Implemented — P3] SNES expansion chips (DSP-1..4, SuperFX, Cx4, S-DD1, OBC1)
│   │   ├── psp-ge/                    # [Implemented — P5] PSP GE/GU 3D command processor, WGP1 SHADER_PSP_GU emitter & Virtual EDRAM RTT
│   │   ├── n64-rcp/                   # [Implemented — P14] N64 Reality Coprocessor (LLE/HLE RSP+VU simd128, LLE RDP+TMEM+SW raster, WGP1 SHADER_N64_RDP dual-mode emitter)
│   │   ├── dc-pvr2/                   # [Implemented — P15] Sega Dreamcast PowerVR2 CLX2 Tile Accelerator, 8 MiB VRAM, WGP1 SHADER_DC_PVR2 OIT & 2-volume modifier emitter
│   │   ├── saturn-vdp/                # [Implemented — P16] Sega Saturn VDP1 quad/sprite rasterizer, VDP2 NBG0-3/RBG0-1 compositor & WGP1 SHADER_SATURN_VDP1 emitter
│   │   └── cdrom-drive/               # [Implemented — P8/19] Pure-Rust MIT/Apache-2.0 .cue/.bin/.gdi/.chd/CD-DA/XA (PS1, PCE-CD, DC GD-ROM, Saturn CD Block [P16], DOS, FM Towns & Mega-CD [P19]; planned PS2)
│   ├── systems/                       # Tier 2 — Independent System Engines (31 implemented + 4 planned = 35)
│   │   ├── sys-nes/ .. sys-mcd/       # 31 implemented (Phases 1–21 [Wave 1 11/11 + Wave 2 15/15 Complete]: nes, msx, snes, nds, psp, gba, gb, psx, pce, pc88, md, 32x, mcd, sms, x68k, pc98, n64, dc, saturn, neogeo, cps, ws, ngp, vb, dos, fmtowns, c64, amiga, coleco, atari, lynx)
│   │   └── sys-3ds/ .. sys-vita/      # 4 planned (Phases 22–25: Wave 3 Next-Gen 3D) -> 35 total .wasm modules
│   └── host/                          # Tier 3 — Decoupled Native Host Stack (4 crates, Phase 5.5)
│       ├── engine/                    # [wasmulator-native-engine] Shared 31–35 native system factory, Cranelift wiring, 0-copy OS File/Save storage, 256–512 MiB Rewind
│       ├── renderer-wgpu/             # [wasmulator-renderer-wgpu] Standalone pure wgpu Metal/Vulkan/DX12 2D/3D (WGP1, incl. SHADER_N64_RDP, SHADER_DC_PVR2 OIT/MV & SHADER_SATURN_VDP1) renderer (depends ONLY on core/api)
│       ├── server/                    # [wasmulator-local-server] 127.0.0.1 WS/HTTP + security + --serve-web + adaptive Raw/LZ4 & WebCodecs transport (LocalServerProtocol v1)
│       └── server-napi/               # [wasmulator-server-napi] Thin napi-rs .node FFI bindings over host/server
└── apps/                              # Tier 4 — User-Facing Applications (3 apps)
    ├── cli/                           # [Implemented] Native Rust CLI (run, test-suite, bench, compare, movie, debug --gdb,
    │                                  # tui [ratatui/crossterm + cpal tui-audio], serve [--serve-web] [Phase 5.5])
    ├── server/                        # [Phase 5.5] Node.js napi-rs Local Native Server package (npm @wasmulator/server, bin wasmulator-server)
    └── web/                           # [Implemented] Vite + Pure Vanilla TypeScript host shell (WasmHybridCore + LocalServerCore [Phase 5.5] + public/_headers)
```

---

## 3. Horizontal Chip & Resource Reuse Matrix

| Shared Crate / Module | NES | MSX (1/2/2+) | SNES | NDS | PSP |
| --- | :---: | :---: | :---: | :---: | :---: |
| `core/api` & `DebugInspector` | ✓ | ✓ | ✓ | ✓ | ✓ |
| `EventScheduler` & `16-tap+ SIMD Sinc DRC` | ✓ | ✓ | ✓ | ✓ | ✓ |
| `WMLT SaveState`, `Dirty-Page Rewind`, `WMOV`, `CheatEngine` | ✓ | ✓ | ✓ | ✓ | ✓ |
| `2D Presentation` + Built-in/Custom `.wshader.json` | ✓ | ✓ | ✓ | ✓ | ✓ |
| `3D GpuCommandBuffer` + Per-System Shaders (`1×–4×`) | — | — | — | `SHADER_NDS_3D` | `SHADER_PSP_GU` |
| `BlockStorage` (RAM / `FileReaderSync` / OPFS LRU) | RAM | RAM/DSK/CAS | RAM | Chunk LRU | Chunk+CSO+VFS |
| `Gamepad` / `Analog` / Local 2P | 2P Pad | 2P Pad | 2P Pad | 1P Pad | 1P Pad+Analog |
| `KeyboardMatrix` / `Mouse` / `Touch` / `Mic` | — | KB(JIS/Intl/2-bulsik)+Mouse | Mouse | Touch+Mic | — |
| `FirmwareSlot` (BYO / Open / HLE) | — | C-BIOS/BYO/OPL4 | HLE/BYO DSP | HLE/BYO | HLE |
| `sound-psg` / `sound-opll` | 5B / VRC7 | PSG / FM-PAC | — | — | — |
| `cpu-65816` | — | — | Main + SA-1 | — | — |
| `cpu-arm` | — | — | — | ARM9 + ARM7 | — |

### Post-v1 Wave 1 Silicon & Media Reuse (Phase 6 – Phase 15)

| Shared Crate / Capability | GBA | GB/GBC | PS1 | PCE/CD | PC-8801 | Mega Drive | SMS/GG/SG-1000 | X68000 | PC-9801 | N64 | Dreamcast |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `cpu-arm` (Phase 4) | ARM7 | — | — | — | — | — | — | — | — | — | AICA ARM7 |
| `cpu-z80` (Phase 2) | — | — | — | — | Dual Z80 | Sub CPU | Main CPU | — | — | — | — |
| `cpu-m68k` (Phase 11) | — | — | — | — | — | Main CPU | — | Main CPU | — | — | — |
| `sound-opn` (Phase 10) | — | — | — | — | OPN/OPNA | YM2612 | — | — | OPN/OPNA | — | — |
| `sound-opll` / `sound-sn76489` | — | — | — | — | — | SN76489 | Both | — | — | — | — |
| `fdc-disk` μPD765A (Phase 10) | — | — | — | — | `.d88` | — | — | `.xdf/.dim` | `.fdi/.d88` | — | — |
| `jis-font` Embedded Kanji (Phase 10) | — | — | — | — | Embedded | — | — | Embedded | Embedded | — | — |
| `cdrom-drive` `.chd`/CD-DA (Phase 8) | — | — | `.cue/.chd` | CD-ROM² | — | — | — | — | — | — | GD-ROM `.chd` |
| CoW OPFS HDD Overlay (Phase 12) | — | — | — | — | — | — | — | SASI/SCSI | IDE/SASI | — | — |
| `WGP1` 3D Shaders (`1×–4×`) | — | — | `PSX_3D` | — | — | — | — | — | — | `N64_RDP` (Compute LLE+HLE) | `DC_PVR2` (OIT) |
| `core/jit-wasm` WASM-JIT (Phase 5+) | — | — | — | — | — | — | — | — | 386/9821 | VR4300i | SH-4 |

### Post-v1 Wave 2 Silicon & Media Reuse (Phase 16 – Phase 21)

| Shared Crate / Capability | Saturn | 32X (`sys-32x`, P16) | Neo Geo | CPS-1/2 | WS/WSC | NGP/NGPC | Virtual Boy | DOS | FM Towns | Mega-CD (`sys-mcd`, P19) | C64 | Amiga | Coleco | Atari 2600/7800 | Lynx |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `cpu-sh2` (Phase 16) | Dual SH-2 | Dual SH-2 | — | — | — | — | — | — | — | — | — | — | — | — | — |
| `cpu-m68k` (Phase 11/12) | SCSP 68k | MD 68000 | 68000 | 68000 | — | — | — | — | — | Dual 68000 | — | 68000/68020 | — | — | — |
| `cpu-z80` (Phase 2) | — | MD Z80 | Sound CPU | Sound CPU | — | Sound CPU | — | — | — | MD Z80 | — | — | Main CPU | — | — |
| `cpu-x86` (Phase 13) | — | — | — | — | V30MZ | — | — | 8086–386 | 386DX | — | — | — | — | — | — |
| `cpu-6502` (Phase 1) | — | — | — | — | — | — | — | — | — | — | 6510 | — | — | 6507/6502C | 65SC02 |
| `cpu-tlcs900h` / `cpu-v810` (P18) | — | — | — | — | — | TLCS-900H | V810 | — | — | — | — | — | — | — | — |
| `sound-opn` / `sound-opm` / `sound-opl4` | — | YM2612 | YM2610 | YM2151 | — | — | — | OPL2/3 | YM2612 | YM2612 | — | — | — | — | — |
| `sound-sn76489` / `sound-psg` | — | SN76489 | SSG | — | — | T6W28 | — | — | — | SN76489 | — | — | Both (SGM) | — | — |
| `sound-okim6295` / `sound-rf5c68` / `sound-sid` | — | — | — | OKI6295 | — | — | — | — | RF5C68 | RF5C68 | SID | — | — | — | — |
| `fdc-disk` μPD765A / `jis-font` (P10) | — | — | — | — | — | — | — | `.img/.ima` | Both | — | — | — | — | — | — |
| `cdrom-drive` `.chd`/CD-DA (P8) | `.cue/.chd` | — | — | — | — | — | — | MSCDEX | Boot CD | `.cue/.chd` | — | — | — | — | — |
| CoW OPFS HDD Overlay (P12) | — | — | — | — | — | — | — | IDE HDD | SCSI HDD | — | — | `.hdf` HDD | — | — | — |
| `WGP1` 3D / `core/jit-wasm` | `SATURN_VDP1` + JIT | SH-2 JIT *(2D)* | — | — | — | — | — | 386 JIT | 386 JIT | — *(2D)* | — | — | — | — | — |

> Both **`sys-32x`** (Phase 16) and **`sys-mcd`** (Phase 19) reuse the **`sys-md`** core library (`cpu-m68k`, `cpu-z80`, MD VDP, `sound-opn`, `sound-sn76489`) while shipping as independent `.wasm` modules so base `wasmulator-md.wasm` (≤ 450 KiB) stays lean.

### Post-v1 Wave 3 Silicon & Runtime Reuse (Phase 22 – Phase 25)

| Shared Crate / Capability | Nintendo 3DS *(Old + New)* (`sys-3ds`, P22) | Nintendo GameCube *(Standalone)* (`sys-gc`, P23) | PlayStation 2 (`sys-ps2`, P24) | PlayStation Vita (`sys-vita`, P25) |
| --- | :---: | :---: | :---: | :---: |
| Primary CPU Crate | `cpu-arm` (ARMv6K ARM11 MPCore + VFPv2) | `cpu-ppc` (PowerPC 750CXe Gekko + Paired Singles) | `cpu-mips-ee` (MIPS64 R5900 + 128-bit MMI + VU0/VU1) | `cpu-arm` (ARMv7-A Cortex-A9 + NEON) |
| Secondary / Co-CPU Reuse | TeakLite II DSP (HLE/LLE) | GC Audio DSP (HLE/LLE) | `cpu-mips-r3000a` IOP + SPU2 | `SceAudioOut` / HLE Media |
| 2-Backend JIT (`BlockExecutor`) | `core/jit-wasm` (Web) + `core/jit-native` Cranelift (Server) | `core/jit-wasm` (Web) + `core/jit-native` Cranelift (Server) | `core/jit-wasm` (Web) + `core/jit-native` Cranelift (Server) | `core/jit-wasm` (Web) + `core/jit-native` Cranelift (Server) |
| `WGP1` 3D Pipeline (`1×–4×`) | `SHADER_3DS_PICA200` (`id = 7`) | `SHADER_GC_GX` (`id = 8`) | `SHADER_PS2_GS` (`id = 9`, host `wgpu` first-class) | `SHADER_VITA_GXM` (`id = 10`, host `wgpu` first-class) |
| Media & Storage (`BlockStorage`) | Decrypted `.3ds/.cci/.cxi/.3dsx` + SDMC | `.iso/.gcm/.rvz/.ciso/.dol` + Memory Cards | Multi-GiB `.iso/.chd/.cso` (`cdrom-drive`) + Memory Cards | Decrypted `.vpk`/`.self`/`.elf` + `ux0:` |
| Local Native Server (`host/*`) | Host `wgpu` + 0-copy `std::fs::File` (≤ 14.0 ms gate) | Host `wgpu` + 0-copy `std::fs::File` (≤ 14.0 ms gate) | Host `wgpu` + 0-copy `std::fs::File` (≤ 14.0 ms gate) | Host `wgpu` + 0-copy `std::fs::File` (≤ 14.0 ms gate) |
| 128B `InputFrame` & Displays | Dual screen (`display_id = 1` touch) + C-Stick + ZL/ZR + Mic | 4P Main/C-Stick + Analog L/R + Rumble | 2P/4P DualShock 2 Analog + Rumble | qHD OLED/LCD + Dual Sticks + Front/Rear Touch |
| Firmware / Clean-Room Policy | Horizon OS HLE (**zero AES/boot9 keys**) | HLE IPL default + optional BYO `gc-ipl` | HLE boot + optional BYO `ps2-bios` | `Sce*` OS HLE (**zero F00D/Vita keys**) |

---

## 4. End-to-End Runtime Dataflow

```text
[User Input: Gamepad(s) / Keyboard / Mouse / Touch / Mic / Virtual SVG Pad]
        │
        ▼ (Main Thread — Pure Vanilla TS UI)
[Packed InputFrame via SharedArrayBuffer (primary) or Transferable (fallback)]
        │
        ▼ (Dedicated Web Worker — Dynamically Loaded sys-*.wasm [wasm32+simd128])
┌────────────────────────────────────────────────────────────────────────────┐
│  CheatEngine::apply_frame()  (zero hot-loop cost; CoW ROM pages pre-patched)
│  Machine::run_frame(&mut ctx)                                              │
│   ├─ Poll InputFrame (optionally record/playback WMOV stream)              │
│   ├─ Sync BlockStorage reads (RAM / FileReaderSync / OPFS SyncAccessHandle │
│   │  + 64 KiB Rust LRU Cache)                                              │
│   ├─ Advance EventScheduler + CPU/PPU/APU/3D/HLE (+ Fastmem Dirty-Page)    │
│   ├─ Emit 2D PixelBuffer(s) and/or 3D GpuCommandBuffer (linear memory view)│
│   ├─ Push 48 kHz stereo f32 via 16-tap+ SIMD Sinc DRC -> AudioRingBuffer   │
│   └─ Push Dirty-Page XOR+lz4 Rewind delta (adaptive interval)              │
└──────────────────┬───────────────────────────────────┬─────────────────────┘
                   │                                   │
                   ▼                                   ▼
   [WebGPU (primary) / WebGL2]                [AudioWorklet + DRC]
   (2D + SHADER_NDS_3D / SHADER_PSP_GU        (48 kHz pull playback)
    / Post-v1 & Wave 3 3D Shaders + Virtual
    RTT + Built-in/Custom Shaders)
```

### Optional Local Native Server Path (Phase 5.5+)

Users who want native 64-bit speed, **Cranelift JIT** (`crates/core/jit-native`), unified host **`wgpu`** rendering (`crates/host/renderer-wgpu`, Metal/Vulkan/DX12), and 0-copy multi-GiB local file access (`crates/host/engine`) — essential for strict 60fps Wave 3 Next-Gen 3D targets (3DS, GameCube, PS2, PS Vita) and beneficial for all 35 systems — can pair `apps/web` with a local native server (full specification in [`06-local-native-server.md`](06-local-native-server.md)):

```text
[apps/web — Static HTTPS SPA (GitHub/Cloudflare Pages) OR --serve-web localhost]
        │  LocalServerProtocol v1 over ws://127.0.0.1:<port>
        │  (one-time pairing token + strict Origin allowlist)
        │  ↓ 128B InputFrame, Save/Rewind/Cheat, Dual-Media commands
        │  ↑ Adaptive Video (1× Raw/LZ4 dirty-tile | 2×–4× H.264/AV1 -> WebCodecs)
        │    + 48 kHz stereo PCM audio
        ▼
[wasmulator serve (Pure Rust CLI)  OR  @wasmulator/server (Node.js napi-rs)]
        │  (100% identical wire protocol over shared crates/host/server)
        ▼
┌────────────────────────────────────────────────────────────────────────────┐
│  Tier 3: crates/host/*                                                     │
│   ├─ host/engine (wasmulator-native-engine): Native 64-bit Machine         │
│   │  factory (31–35 sys-*) + Stage 2B Cranelift JIT (core/jit-native,      │
│   │  ARM64 / x86-64) + 0-copy std::fs::File storage + 256–512 MiB Rewind   │
│   ├─ host/renderer-wgpu (wasmulator-renderer-wgpu): Standalone unified     │
│   │  Host wgpu Renderer (Metal / Vulkan / DX12) for ALL systems            │
│   └─ host/server (wasmulator-local-server): 127.0.0.1 WS/HTTP + security   │
│      + Adaptive Frame Encoder (Raw/LZ4 dirty-tile or HW H.264/AV1) +       │
│      Dual Media Source (0-copy std::fs::File + browser drag-and-drop)      │
└────────────────────────────────────────────────────────────────────────────┘
```

In **CLI / TUI mode**, `apps/cli` consumes the exact same `crates/host/engine` factory and `Machine` crates natively: reading directly from `std::fs::File`, exposing `DebugInspector` to the 4-panel `ratatui` TUI (rendering live frames via Kitty/Sixel or 24-bit Half-Block ANSI with optional `cpal` audio), running headless open test suites, exporting/importing `.wmov` movies, performing black-box oracle comparisons (`wasmulator compare`), and serving the pure-Rust Local Native Server (`wasmulator serve`).
