# Architecture Overview

## 1. Design Philosophy: Three-Tier Modularity

Multi-system emulator platforms fail when they either (a) duplicate platform plumbing in every emulator or (b) force every emulated hardware bus through slow virtual abstractions. **wasmulator** avoids both traps using a strict **three-tier architecture**:

```text
+-----------------------------------------------------------------------------+
| Tier 3: Host Applications (apps/web, apps/cli)                              |
|  - Web: Vite + Pure Vanilla TS, Web Worker, WebGPU/WebGL2 (per-system 3D    |
|    shaders + built-in/custom post shaders), AudioWorklet, OPFS, Virtual Pad |
|  - CLI & Full TUI: Batch Runner, Test Suites, Benchmarks, Black-Box Oracle  |
|    Diff, Movie Export/Import, Full Terminal TUI (Kitty/Sixel/Half-Block),   |
|    Optional cpal Live Audio & GDB-stub                                      |
+--------------------------------------+--------------------------------------+
                                       |  wasmulator-core-api (Hybrid ABI)
+--------------------------------------v--------------------------------------+
| Tier 2: System Engines (crates/systems/sys-*) + Common Runtime              |
|  - Independent per-system cores -> 5 single-target wasm32+simd128 modules   |
|  - Static-dispatch internal buses, Fastmem page tables (with Dirty-Page     |
|    tracking) & EventScheduler (zero dyn in hot loops)                       |
|  - runtime-common: 16-tap+ SIMD Sinc DRC, Input Mapper, BlockStorage LRU,   |
|    WMLT SaveState, Dirty-Page Rewind, WMOV Movie, Zero-Overhead CheatEngine |
+--------------------------------------+--------------------------------------+
                                       |  direct static Rust crate dependencies
+--------------------------------------v--------------------------------------+
| Tier 1: Reusable Silicon / Chip Crates (crates/chips/*)                     |
|  - Pure, no_std-compatible Rust chip implementations                        |
|  - CPUs: cpu-6502, cpu-z80, cpu-65816, cpu-spc700, cpu-arm,                 |
|    cpu-mips-allegrex (BlockExecutor: Stage 1 IR+SIMD -> Stage 2 WASM-JIT)   |
|  - Sound/IO: sound-psg, sound-opll, sound-y8950, sound-opl4, sound-sdsp,    |
|    fdc-disk                                                                 |
+-----------------------------------------------------------------------------+
```

### Boundary Rules
- **Across the Core ↔ Host boundary (`core-api` + `wasm-bridge`)**: **Hybrid ABI** — `wasm-bindgen` handles lifecycle, metadata (`SystemDescriptor`), and UI controls; hot per-frame channels (`InputFrame`, 2D pixel slices, 48 kHz audio ring buffer, 3D `GpuCommandBuffer`, sync `BlockStorage` transfers) operate over **Raw Linear Memory pointer views** with zero serialization overhead.
- **Inside a System Engine (`sys-*`)**: **Zero dynamic dispatch and zero heap allocation in CPU/PPU/APU inner loops**. Chips communicate with their system bus via generic trait bounds (`Cpu::step<B: Bus>(&mut self, bus: &mut B)`) that monomorphize completely at compile time.

---

## 2. Target Monorepo Layout (Phase 1+ Structure)

```text
wasmulator/
├── Cargo.toml                         # Cargo workspace (created in Phase 1)
├── deny.toml                          # cargo-deny MIT-compatible license & advisory gate
├── docs/                              # Authoritative specs & compliance docs
├── tests/
│   ├── fetch-suites.toml              # Pinned URL + license + SHA-256 open test manifest
│   └── suites/                        # Per-system open test manifests (metadata/hashes only)
├── tools/compliance/                  # Pre-commit & CI hygiene checks
├── crates/
│   ├── core-api/                      # Platform traits, 128B 4P InputFrame, Rumble/VMU, DebugInspector, ABI
│   ├── runtime-common/                # EventScheduler, Fastmem Dirty-Page, 16-tap+ SIMD Sinc
│   │                                  # DRC, LRU/CoW-Overlay BlockStorage, SaveState, Rewind, WMOV v2, Cheats
│   ├── runtime-jit/                   # Shared ISA-agnostic IR -> dynamic WASM-JIT emitter (on demand, Phase 5+)
│   ├── wasm-bridge/                   # Hybrid ABI (wasm-bindgen + raw linear-memory exports)
│   ├── chips/
│   │   ├── cpu-6502/                  # NES (2A03) [Phase 1]
│   │   ├── cpu-z80/                   # MSX, PC-8801, Mega Drive, SMS/GG [Phase 2]
│   │   ├── cpu-65816/                 # SNES Main CPU + SA-1 coprocessor [Phase 3]
│   │   ├── cpu-spc700/                # SNES Audio CPU + S-DSP [Phase 3]
│   │   ├── cpu-arm/                   # NDS ARM9+ARM7, GBA ARM7, DC AICA ARM7 [Phase 4]
│   │   ├── cpu-mips-allegrex/         # PSP MIPS32 + VFPU (+ runtime-jit) [Phase 5]
│   │   ├── cpu-sm83/                  # GB / GBC [Phase 7]
│   │   ├── cpu-mips-r3000a/           # PS1 R3000A + GTE [Phase 8]
│   │   ├── cpu-huc6280/               # PC Engine / SuperGrafx [Phase 9]
│   │   ├── cpu-m68k/                  # Mega Drive (68000) [Phase 11] + X68000/X68030 (68030 MMU+FPU) [Phase 12]
│   │   ├── cpu-x86/                   # NEC PC-9801 / PC-9821 (V30/286/Win95-class 386+x87) [Phase 13]
│   │   ├── cpu-mips-vr4300i/          # Nintendo 64 MIPS III 64-bit (+ runtime-jit) [Phase 14]
│   │   ├── cpu-sh4/                   # Sega Dreamcast SH-4 (+ runtime-jit) [Phase 15]
│   │   ├── sound-psg/                 # AY-3-8910 / YM2149 (MSX, NES 5B, OPN SSG)
│   │   ├── sound-opll/                # YM2413 FM-PAC (MSX, NES VRC7, SMS FM)
│   │   ├── sound-y8950/               # MSX-AUDIO (Y8950 FM + ADPCM)
│   │   ├── sound-opl4/                # MoonSound (YMF278B OPL3 FM + wavetable PCM)
│   │   ├── sound-opn/                 # YM2203/YM2608/YM2612 (PC-88, MD, PC-98) [Phase 10]
│   │   ├── sound-sn76489/             # DCSG PSG (Mega Drive, SMS/GG) [Phase 11]
│   │   ├── sound-opm/                 # YM2151 OPM (Sharp X68000/X68030) [Phase 12]
│   │   ├── fdc-disk/                  # WD2793 / TC8566 (MSX) + μPD765A (PC-88/X68k/PC-98)
│   │   ├── jis-font/                  # Compressed PD/MIT/CC0 16x16 JIS Kanji bitmap table (PC-88/X68k/PC-98) [Phase 10]
│   │   ├── snes-coproc/               # SNES expansion chips (DSP-1..4, SuperFX, Cx4, S-DD1, OBC1)
│   │   └── cdrom-drive/               # Pure-Rust MIT/Apache-2.0 .cue/.bin/.chd/CD-DA/XA (PS1, PCE-CD, DC) [Phase 8]
│   └── systems/
│       ├── sys-nes/ .. sys-psp/       # v1 systems (Phase 1–5) -> 5 .wasm modules
│       └── sys-gba/ .. sys-dc/        # Post-v1 expansion (Phase 6–15) -> 11 independent .wasm modules
└── apps/
    ├── cli/                           # Native Rust CLI (run, test-suite, bench, compare,
    │                                  # movie, debug --gdb) + Full Terminal TUI (ratatui/
    │                                  # crossterm + feature-gated cpal tui-audio)
    └── web/                           # Vite + Pure Vanilla TypeScript host shell
```

---

## 3. Horizontal Chip & Resource Reuse Matrix

| Shared Crate / Module | NES | MSX (1/2/2+) | SNES | NDS | PSP |
| --- | :---: | :---: | :---: | :---: | :---: |
| `core-api` & `DebugInspector` | ✓ | ✓ | ✓ | ✓ | ✓ |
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

### Post-v1 Expansion Silicon & Media Reuse (Phase 6 – Phase 15)

| Shared Crate / Capability | GBA | GB/GBC | PS1 | PCE/CD | PC-8801 | Mega Drive | SMS/GG | X68000 | PC-9801 | N64 | Dreamcast |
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
| `runtime-jit` WASM-JIT (Phase 5+) | — | — | — | — | — | — | — | — | 386/9821 | VR4300i | SH-4 |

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
    + Virtual RTT + Built-in/Custom Shaders)
```

In **CLI / TUI mode**, the exact same `Machine` crate executes natively: `host` reads directly from `std::fs::File`, exposes `DebugInspector` to the 4-panel `ratatui` TUI (rendering live frames via Kitty/Sixel or 24-bit Half-Block ANSI with optional `cpal` audio), runs headless open test suites, exports/imports `.wmov` movies, and performs black-box oracle comparisons (`wasmulator compare`).
