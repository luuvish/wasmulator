# wasmulator

**wasmulator** is a clean-room, MIT-licensed, performance-first multi-system emulation platform written in Rust for **Web (WebAssembly)** and **CLI** environments.

> **Status**: Phase 0 — Architecture, System Specifications, and Compliance Governance. Implementation begins after specification review.

## Core Principles

1. **Modular Common Resources**: Shared platform contracts for Display (2D + 3D GPU command streams + dual-screen), Audio (48 kHz dynamic rate control), Input (device-descriptor driven gamepad, analog, keyboard matrix, mouse, touch, mic), Storage (sync in-memory & OPFS/FileReaderSync chunk streaming), Firmware slots, SaveStates, and Debugging/Tracing.
2. **Independent System Engines**: Each target system runs as an isolated Rust core compiled into its own dynamically loaded `.wasm` module (`wasmulator-nes.wasm`, `wasmulator-msx.wasm`, `wasmulator-snes.wasm`, `wasmulator-nds.wasm`, `wasmulator-psp.wasm`).
3. **Performance First, Then Accuracy**: Event-driven scheduling, static dispatch in hot loops, fastmem lookup tables, WebGPU-first (with WebGL2 fallback) hardware 3D, WASM SIMD, and tiered CPU acceleration (IR block cache → hot-block WASM-JIT for high-clock targets).
4. **Spec-First & Black-Box Verified**: Hardware and platform specs are authored before code; correctness is verified through CPU single-step tests, open-source test ROMs, and black-box comparison (`wasmulator compare`) against external reference outputs.
5. **Strict Copyright & Trademark Hygiene**: MIT license, mandatory `SPDX-License-Identifier: MIT` headers on all source files, clean-room development only, automated pre-commit/CI contamination guards, dependency license allowlisting, and release SBOM generation.

## Target Systems (v1 Roadmap)

| Phase | System | Key Platform Capabilities Validated | Web Frame Budget |
| --- | --- | --- | ---: |
| Phase 0 | Governance & Specs | Repository hygiene, compliance CI, architecture & system specs | — |
| Phase 1 | **NES** | Full Web/CLI pipeline, 2D PPU, APU, 20+ major mappers | ≤ 4.0 ms |
| Phase 2 | **MSX** (1 / 2 / 2+) | Keyboard matrix, mouse, FDD (DSK), C-BIOS/BYO-BIOS, Z80/V9958/PSG/SCC/OPLL | ≤ 4.0 ms |
| Phase 3 | **SNES** | 65C816, Mode 7 PPU, SPC700/S-DSP, coprocessors (SuperFX, SA-1, DSP-1, Cx4) | ≤ 4.0 ms |
| Phase 4 | **NDS** | Dual-screen, touch/mic, WebGPU/WebGL2 3D, HLE/BYO-BIOS, OPFS chunk streaming | ≤ 10.0 ms |
| Phase 5 | **PSP** | Allegrex MIPS32+VFPU (IR cache → WASM-JIT), HLE kernel (`sce*`), GU 3D, UMD ISO/CSO & Memory Stick OPFS | ≤ 14.0 ms |

## Documentation Map

- **Master Development Plan**: [`docs/PLAN.md`](docs/PLAN.md)
- **Architecture Specifications**:
  - [`docs/architecture/00-overview.md`](docs/architecture/00-overview.md)
  - [`docs/architecture/01-core-api.md`](docs/architecture/01-core-api.md)
  - [`docs/architecture/02-web-runtime.md`](docs/architecture/02-web-runtime.md)
  - [`docs/architecture/03-storage-and-savestate.md`](docs/architecture/03-storage-and-savestate.md)
  - [`docs/architecture/04-verification-and-oracle.md`](docs/architecture/04-verification-and-oracle.md)
  - [`docs/architecture/05-performance-budget.md`](docs/architecture/05-performance-budget.md)
- **System Specifications**: [`docs/systems/README.md`](docs/systems/README.md) (`nes.md`, `msx.md`, `snes.md`, `nds.md`, `psp.md`)
- **Compliance & Legal Governance**:
  - [`docs/compliance/clean-room.md`](docs/compliance/clean-room.md)
  - [`docs/compliance/license-and-sbom.md`](docs/compliance/license-and-sbom.md)
  - [`docs/compliance/trademark-and-assets.md`](docs/compliance/trademark-and-assets.md)

## Developer Setup (Phase 0)

Install the local compliance pre-commit hook before making any commits:

```bash
./tools/compliance/install-hooks.sh
./tools/compliance/check-repo.sh --all
```

## Legal Disclaimer

**wasmulator** is an independent, clean-room software project and is not affiliated with, endorsed by, or sponsored by any hardware manufacturer or game publisher. All system names (such as NES, SNES, MSX, NDS, and PSP) are used solely for descriptive compatibility identification and remain the trademarks of their respective owners. This repository contains **no commercial game ROMs, disc images, proprietary BIOS/firmware files, or copyrighted third-party assets**.

## License

Licensed under the [MIT License](LICENSE).
