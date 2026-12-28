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
│   ├── core-api/                      # Platform traits, POD descriptors, DebugInspector, ABI
│   ├── runtime-common/                # EventScheduler, Fastmem Dirty-Page, 16-tap+ SIMD Sinc
│   │                                  # DRC, LRU BlockStorage, SaveState, Rewind, WMOV, Cheats
│   ├── wasm-bridge/                   # Hybrid ABI (wasm-bindgen + raw linear-memory exports)
│   ├── chips/
│   │   ├── cpu-6502/                  # NES (2A03)
│   │   ├── cpu-z80/                   # MSX (1/2/2+)
│   │   ├── cpu-65816/                 # SNES Main CPU + SA-1 coprocessor
│   │   ├── cpu-spc700/                # SNES Audio CPU + S-DSP
│   │   ├── cpu-arm/                   # NDS ARM946E-S + ARM7TDMI
│   │   ├── cpu-mips-allegrex/         # PSP MIPS32 + VFPU (+ BlockExecutor for WASM-JIT)
│   │   ├── sound-psg/                 # AY-3-8910 / YM2149 (MSX + NES Sunsoft 5B)
│   │   ├── sound-opll/                # YM2413 FM-PAC (MSX + NES VRC7 core)
│   │   ├── sound-y8950/               # MSX-AUDIO (Y8950 FM + ADPCM)
│   │   ├── sound-opl4/                # MoonSound (YMF278B OPL3 FM + BYO/open wavetable PCM)
│   │   └── fdc-disk/                  # WD2793 / TC8566 floppy controller (MSX)
│   └── systems/
│       ├── sys-nes/                   # -> wasmulator-nes.wasm
│       ├── sys-msx/                   # -> wasmulator-msx.wasm
│       ├── sys-snes/                  # -> wasmulator-snes.wasm
│       ├── sys-nds/                   # -> wasmulator-nds.wasm
│       └── sys-psp/                   # -> wasmulator-psp.wasm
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
