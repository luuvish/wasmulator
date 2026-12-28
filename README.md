# wasmulator

**wasmulator** is a clean-room, MIT-licensed, performance-first multi-system emulation platform written in Rust for **Web (WebAssembly)** and **CLI** environments.

> **Status**: Phase 1 Complete (Core Platform, Web/CLI/TUI & NES 20+ Mappers) · Phase 2 Active (MSX1 / MSX2 / MSX2+ Max v1 Engine, Shared Silicon, Open Verification & Web/CLI Integration).

## Core Principles

1. **Modular Common Resources**: Shared platform contracts for Display (2D + hardware 3D GPU command streams + dual-screen + built-in & custom `.wshader.json` post shaders), Audio (48 kHz high-order 16-tap+ SIMD windowed-Sinc DRC), Input (device-descriptor driven gamepad, analog, keyboard matrix, mouse, touch, mic, responsive neutral virtual controls), Storage (sync in-memory & `FileReaderSync`/OPFS chunk streaming), Firmware slots, SaveStates (`.wstate`), Real-Time Rewind, Deterministic Movies (`.wmov`), Universal Cheat Engine, and `DebugInspector` / TUI.
2. **Independent System Engines**: Each target system compiles to a single modern `wasm32 + simd128` module loaded dynamically (`wasmulator-nes.wasm`, `wasmulator-msx.wasm`, `wasmulator-snes.wasm`, `wasmulator-nds.wasm`, `wasmulator-psp.wasm`).
3. **Performance First, Then Accuracy**: Event-driven scheduling, static dispatch in hot loops, Fastmem page tables, WebGPU-first (with WebGL2 fallback) per-system 3D shaders (`1×–4×` scaling), `wasm32 simd128` everywhere, and tiered CPU acceleration (IR block cache → hot-block WASM-JIT for high-clock targets).
4. **Spec-First & Black-Box Verified**: Dual determinism (pixel bit-exact for 2D; state/audio/`GpuCommandBuffer` bit-exact + PSNR for 3D), single-step CPU test vectors, manifest-fetched open test ROMs (`tests/fetch-suites.toml`), black-box oracle diff (`wasmulator compare`), and a full Terminal TUI (`wasmulator tui`) with optional GDB-stub.
5. **Strict Copyright & Trademark Hygiene**: MIT license, mandatory `SPDX-License-Identifier: MIT` headers, strict clean-room rules, **zero proprietary cryptographic keys or BIOS/ROMs in Git**, automated pre-commit/CI guards, `cargo-deny`/npm license allowlists, and CycloneDX release SBOMs.

## Target Systems (v1 Roadmap — Strict Single Phase Gate)

Every phase must pass 100% of its full v1 scope and performance budget before advancing to the next phase.

| Phase | System | Full v1 Scope Highlights | Web Frame Budget |
| --- | --- | --- | ---: |
| Phase 0 | **Governance & Specs** | Compliance automation, architecture & 5-system finalized specifications | — |
| Phase 1 | **NES** | Full Web/CLI/TUI pipeline, 6502, scanline PPU, APU, **20+ major mappers (incl. MMC5/VRC6/VRC7/N163)**, Rewind, `.wmov`, Cheats | ≤ 4.0 ms |
| Phase 2 | **MSX (1 / 2 / 2+)** | Z80, TMS9918A/V9938/V9958, PSG/SCC/SCC+/OPLL + **MSX-AUDIO (Y8950) & MoonSound (OPL4)**, `.dsk` FDD, **`.cas` cassette**, JIS/Intl/**Korean 2-bulsik + Hangul ROM BYO slot**, C-BIOS/BYO-BIOS | ≤ 4.0 ms |
| Phase 3 | **SNES** | 65C816, scanline PPU (Modes 0–7, Pseudo-HiRes), SPC700/S-DSP, **9 expansion chips (`DSP-1~4`, SuperFX 1/2, SA-1, Cx4, S-DD1, OBC1)**, Mouse | ≤ 4.0 ms *(≤ 6.0 ms SuperFX/SA-1)* |
| Phase 4 | **NDS** | ARM946E-S + ARM7TDMI, dual 2D + **WebGPU/WebGL2 3D (`1×–4×`)**, GPU→GPU `DISPCAPCNT` RTT, HLE/BYO-BIOS, local loopback Wi-Fi stub, touch/mic, OPFS chunk streaming | ≤ 10.0 ms |
| Phase 5 | **PSP** | Allegrex MIPS32+VFPU (IR block cache → WASM-JIT), clean-room HLE kernel (`sce*`) + loopback Ad-Hoc stub, **GU 3D (`1×–4×`)**, UMD ISO/CSO & `ms0:/` OPFS, async WebCodecs H.264 prefetch + MIT/BSD audio | ≤ 14.0 ms |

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

## Developer Setup

Install the local compliance pre-commit hook before making any commits:

```bash
./tools/compliance/install-hooks.sh
./tools/compliance/check-repo.sh --all
```

---

## 한국어 요약 (Korean Summary)

**wasmulator**는 **MIT 라이선스**와 **엄격한 클린룸 원칙** 아래 Rust로 개발하는 **성능 우선 멀티 플랫폼 에뮬레이터(Web WASM + CLI/TUI)**입니다.

- **대상 기종 (v1, Phase별 단일 엄격 게이트)**: `NES`(20+ 매퍼·MMC5 포함) → `MSX1/2/2+`(V9958·한국형 한글/2벌식·`.cas`·Y8950·OPL4 포함) → `SNES`(9종 확장칩: `DSP-1~4`·SuperFX·SA-1·Cx4·S-DD1·OBC1) → `NDS`(HLE/BYO-BIOS·WebGPU/WebGL2 1×~4× 3D·로컬 루프백 Wi-Fi 스텁) → `PSP`(2단계 CPU/WASM-JIT·HLE `sce*`·1×~4× GU 3D·UMD OPFS 스트리밍·비동기 WebCodecs).
- **공통 플랫폼 기능 (v1)**: WebGPU 우선 + WebGL2 폴백(기종 전용 3D 셰이더, 내장 4종 + `.wshader.json` 커스텀 셰이더), SAB + Transferable 이중 모드, 16-tap+ SIMD Sinc 오디오 DRC, 전 기종 실시간 Rewind(Dirty-Page XOR 델타+`lz4`), 결정론적 입력 무비(`.wmov`), 범용 메모리 치트 엔진, 로컬 2P & 중립 SVG 가상 터치 컨트롤러, 풀 터미널 TUI(`wasmulator tui`) + GDB-stub.
- **저작권·상표권 엄수**: 저장소에 상용 ROM, BIOS, 폰트, 암호화 키(PSP Kirk / NDS Blowfish)를 일절 포함하지 않으며, 모든 소스 파일의 `SPDX-License-Identifier: MIT` 헤더와 `cargo-deny`/npm 허용 라이선스·CycloneDX SBOM을 자동 검수합니다.

## Legal Disclaimer

**wasmulator** is an independent, clean-room software project and is not affiliated with, endorsed by, or sponsored by any hardware manufacturer or game publisher. All system names (such as NES, SNES, MSX, NDS, and PSP) are used solely for descriptive compatibility identification and remain the trademarks of their respective owners. This repository contains **no commercial game ROMs, disc images, proprietary BIOS/firmware files, cryptographic keys, or copyrighted third-party assets**.

## License

Licensed under the [MIT License](LICENSE).
