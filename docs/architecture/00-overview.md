# Architecture Overview

## 1. Design Philosophy: Three-Tier Modularity

Multi-system emulator platforms fail when they either (a) duplicate platform plumbing in every emulator or (b) force every emulated hardware bus through slow virtual abstractions. **wasmulator** avoids both traps using a strict **three-tier architecture**:

```text
+-------------------------------------------------------------------------+
| Tier 3: Host Applications (apps/web, apps/cli)                          |
|  - Web: Vanilla TS, Web Worker, WebGPU/WebGL2, AudioWorklet, OPFS       |
|  - CLI: Headless Runner, Test Suites, Benchmarks, Black-Box Oracle Diff |
+------------------------------------+------------------------------------+
                                     |  wasmulator-core-api (coarse boundary)
+------------------------------------v------------------------------------+
| Tier 2: System Engines (crates/systems/sys-*) + Common Runtime          |
|  - Independent per-system cores compiled to separate .wasm modules      |
|  - Static-dispatch internal buses & event schedulers (zero dyn in hot   |
|    loops)                                                               |
|  - runtime-common: DRC Audio, Input Mapper, BlockStorage, SaveState     |
+------------------------------------+------------------------------------+
                                     |  direct static Rust crate dependencies
+------------------------------------v------------------------------------+
| Tier 1: Reusable Silicon / Chip Crates (crates/chips/*)                 |
|  - Pure, no_std-compatible Rust chip implementations                    |
|  - cpu-6502, cpu-z80, cpu-65816, cpu-spc700, cpu-arm, cpu-mips-allegrex |
|  - sound-psg, sound-opll, sound-sdsp, fdc-upd765, ...                   |
+-------------------------------------------------------------------------+
```

### Boundary Rules
- **Across the Core ↔ Host boundary (`core-api`)**: Coarse-grained calls (`run_frame()`, batched input/audio/video buffers, chunked `BlockStorage`). Negligible overhead even across JS ↔ WASM.
- **Inside a System Engine (`sys-*`)**: **Zero dynamic dispatch in CPU/PPU/APU inner loops**. Chips communicate with their system bus via generic trait bounds (`Cpu::step<B: Bus>(&mut self, bus: &mut B)`) that monomorphize completely at compile time.

---

## 2. Target Monorepo Layout (Phase 1+ Structure)

```text
wasmulator/
├── Cargo.toml                         # Cargo workspace (created in Phase 1)
├── deny.toml                          # cargo-deny license & advisory gate
├── docs/                              # Authoritative specs & compliance docs
├── tools/compliance/                  # Pre-commit & CI hygiene checks
├── crates/
│   ├── core-api/                      # Platform traits, POD descriptors, ABI types
│   ├── runtime-common/                # EventQueue, DRC resampler, LRU cache, SaveState
│   ├── wasm-bridge/                   # Shared wasm-bindgen / raw linear-memory export macros
│   ├── chips/
│   │   ├── cpu-6502/                  # NES
│   │   ├── cpu-z80/                   # MSX (1/2/2+)
│   │   ├── cpu-65816/                 # SNES Main CPU + SA-1 coprocessor
│   │   ├── cpu-spc700/                # SNES Audio CPU + S-DSP
│   │   ├── cpu-arm/                   # NDS ARM946E-S + ARM7TDMI
│   │   ├── cpu-mips-allegrex/         # PSP MIPS32 + VFPU (+ pluggable JIT backend)
│   │   ├── sound-psg/                 # AY-3-8910 / YM2149 (MSX)
│   │   ├── sound-opll/                # YM2413 FM-PAC (MSX)
│   │   └── fdc-disk/                  # WD2793 / TC8566 floppy controller (MSX)
│   └── systems/
│       ├── sys-nes/                   # -> wasmulator-nes.wasm
│       ├── sys-msx/                   # -> wasmulator-msx.wasm
│       ├── sys-snes/                  # -> wasmulator-snes.wasm
│       ├── sys-nds/                   # -> wasmulator-nds.wasm
│       └── sys-psp/                   # -> wasmulator-psp.wasm
└── apps/
    ├── cli/                           # Native Rust CLI (run, test-suite, bench, compare)
    └── web/                           # Vite + Pure Vanilla TypeScript host shell
```

---

## 3. Horizontal Chip & Resource Reuse Matrix

| Shared Crate / Module | NES | MSX (1/2/2+) | SNES | NDS | PSP |
| --- | :---: | :---: | :---: | :---: | :---: |
| `core-api` & `runtime-common` | ✓ | ✓ | ✓ | ✓ | ✓ |
| `EventScheduler` & `DrcAudio` | ✓ | ✓ | ✓ | ✓ | ✓ |
| `SaveState` (`WMLT` + `postcard` + `lz4`) | ✓ | ✓ | ✓ | ✓ | ✓ |
| `2D Texture Output` | ✓ | ✓ | ✓ | ✓ | ✓ |
| `3D GpuCommandBuffer` (WebGPU/WebGL2) | — | — | — | ✓ | ✓ |
| `BlockStorage` (Sync Chunk + OPFS LRU) | mem | mem/dsk | mem | chunk | chunk+vfs |
| `Gamepad` / `Analog` | Pad | Pad | Pad | Pad | Pad+Analog |
| `KeyboardMatrix` / `Mouse` / `Touch` | — | KB+Mouse | Mouse | Touch+Mic | — |
| `FirmwareSlot` (BYO / C-BIOS / HLE) | — | C-BIOS/BYO | opt DSP | HLE/BYO | HLE |
| `cpu-65816` | — | — | Main + SA-1 | — | — |
| `cpu-arm` | — | — | — | ARM9 + ARM7 | — |

---

## 4. End-to-End Runtime Dataflow

```text
[User Input: Gamepad / Keyboard / Mouse / Touch]
        │
        ▼ (Main Thread — Vanilla TS UI)
[InputFrame packed into SharedArrayBuffer or postMessage]
        │
        ▼ (Web Worker — Dynamically Loaded sys-*.wasm)
┌────────────────────────────────────────────────────────┐
│  Machine::run_frame(&mut host)                         │
│   ├─ Read InputFrame                                   │
│   ├─ Read chunks via BlockStorage (RAM / FileReaderSync│
│   │  / OPFS SyncAccessHandle + LRU cache)              │
│   ├─ Advance EventScheduler + CPU/PPU/APU/3D/HLE       │
│   ├─ Emit 2D PixelBuffer(s) and/or 3D GpuCommandBuffer │
│   └─ Push 48 kHz PCM samples to AudioRingBuffer        │
└───────────────┬──────────────────────────┬─────────────┘
                │                          │
                ▼                          ▼
  [WebGPU (primary) / WebGL2]     [AudioWorklet + DRC]
  (OffscreenCanvas or Main)       (48 kHz pull playback)
```

In **CLI mode**, the exact same `Machine` crate runs natively without Web Workers or JS bindings: `host` reads directly from `std::fs::File`, captures frames/WAV/traces into memory or disk, and executes automated regression checks or benchmarks at maximum host CPU speed.
