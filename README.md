# wasmulator

**wasmulator** is a clean-room, MIT-licensed, performance-first multi-system emulation platform written in Rust for **Web (WebAssembly)** and **CLI** environments.

> **Status**: Phase 1 Complete (Core Platform, Web/CLI/TUI & NES 20+ Mappers) · Phase 2 Complete (MSX1 / MSX2 / MSX2+ Max v1, Shared Silicon, Korean 2-bulsik & Open Verification) · Phase 3 Complete (SNES 65C816, Scanline PPU Modes 0–7 & Pseudo-HiRes, SPC700/S-DSP & All 9 v1 Coprocessors) · Phase 4 & 4.5 Complete (NDS Dual-CPU ARM946E-S + ARM7TDMI, Dual-Screen 2D, `1×–4×` Hardware 3D `SHADER_NDS_3D` & `DISPCAPCNT` Virtual RTT, 128B 4P `InputFrame`/`WMOV` v2, Declarative CI Matrix) · **Phase 5 Complete** (PSP Allegrex MIPS32/FPU/VFPU IR+`simd128` & Stage 2 WASM-JIT, Clean-Room HLE `sce*` Kernel + Loopback Net Stub, `1×–4×` Hardware GU 3D `SHADER_PSP_GU` & Virtual EDRAM RTT, UMD ISO/CSO `FileReaderSync` + `ms0:/` OPFS, Async WebCodecs H.264 Prefetch, `sceUtility` Modal, CWCheat, Zero Kirk Keys) · **Phase 6 Active** (GBA ARM7TDMI @ 16.78 MHz Reusing `cpu-arm`, Scanline PPU Modes 0–5 `240×160` + LCD Gamma, 4-ch PSG + Dual Direct Sound FIFO, SRAM/EEPROM/Flash/RTC Auto-Detect, Clean-Room HLE BIOS Default + Optional BYO `gba-bios`).

## Core Principles

1. **Modular Common Resources**: Shared platform contracts for Display (2D + hardware 3D GPU command streams + dual-screen + built-in & custom `.wshader.json` post shaders), Audio (48 kHz high-order 16-tap+ SIMD windowed-Sinc DRC), Input (device-descriptor driven gamepad, analog, keyboard matrix, mouse, touch, mic, responsive neutral virtual controls), Storage (sync in-memory & `FileReaderSync`/OPFS chunk streaming), Firmware slots, SaveStates (`.wstate`), Real-Time Rewind, Deterministic Movies (`.wmov`), Universal Cheat Engine, and `DebugInspector` / TUI.
2. **Independent System Engines**: Each target system compiles to a single modern `wasm32 + simd128` module loaded dynamically (`wasmulator-nes.wasm`, `wasmulator-msx.wasm`, `wasmulator-snes.wasm`, `wasmulator-nds.wasm`, `wasmulator-psp.wasm`, `wasmulator-gba.wasm`, plus Post-v1 Phases 7–15).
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
| Phase 6 *(Post-v1)* | **GBA** | ARM7TDMI @ 16.78 MHz (reuses `cpu-arm`), scanline PPU Modes 0–5 (`240×160`, affine/windows/blend + LCD gamma), 4-ch PSG + dual Direct Sound FIFO, SRAM/EEPROM/Flash/RTC auto-detect, **clean-room HLE BIOS default + optional BYO `gba-bios`** | ≤ 3.0 ms |

See [`docs/PLAN.md`](docs/PLAN.md) and [`docs/systems/README.md`](docs/systems/README.md) for the full Post-v1 Phase 6–15 expansion roadmap (`gba`, `gb`, `psx`, `pce`, `pc88`, `md`, `sms`, `x68k`, `pc98`, `n64`, `dc`).

## Documentation Map

- **Master Development Plan**: [`docs/PLAN.md`](docs/PLAN.md)
- **Architecture Specifications**:
  - [`docs/architecture/00-overview.md`](docs/architecture/00-overview.md)
  - [`docs/architecture/01-core-api.md`](docs/architecture/01-core-api.md)
  - [`docs/architecture/02-web-runtime.md`](docs/architecture/02-web-runtime.md)
  - [`docs/architecture/03-storage-and-savestate.md`](docs/architecture/03-storage-and-savestate.md)
  - [`docs/architecture/04-verification-and-oracle.md`](docs/architecture/04-verification-and-oracle.md)
  - [`docs/architecture/05-performance-budget.md`](docs/architecture/05-performance-budget.md)
- **System Specifications**: [`docs/systems/README.md`](docs/systems/README.md) (`nes.md`, `msx.md`, `snes.md`, `nds.md`, `psp.md`, `gba.md`, plus Post-v1 Phases 7–15)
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
npm --prefix apps/web run dev
```

### Fetch Open Test Suites & Run Phase 5 PSP / Phase 6 GBA Verification

All open-source CPU vectors and hardware test ROMs/homebrew releases are pinned by SHA-256 in [`tests/fetch-suites.toml`](tests/fetch-suites.toml) and downloaded on demand into git-ignored `local/test-suites/`:

```bash
# Fetch & verify PSP open test assets (chriopter/psp-graphicsdemo, SandstoneDev/PSPBench,
# chriopter/pspdx-demo — all unencrypted PSPSDK EBOOT.PBP, zero Kirk keys) and GBA open
# test assets (jsmolka/gba-tests); prior systems use --system nes|msx|snes|nds
python3 tools/test-fetch/fetch-suites.py --system psp
python3 tools/test-fetch/fetch-suites.py --system psp --verify-only
python3 tools/test-fetch/fetch-suites.py --system gba
python3 tools/test-fetch/fetch-suites.py --system gba --verify-only

# Tier 1: PSP Allegrex/Audio/GE + Shared ARM7TDMI SingleStepTests & GBA/PSP engine suites
cargo test -p wasmulator-cpu-mips-allegrex --release
cargo test -p wasmulator-sound-psp --release
cargo test -p wasmulator-psp-ge --release
cargo test -p wasmulator-psp --release
cargo test -p wasmulator-cpu-arm --release
cargo test -p wasmulator-gba --release

# Tier 2: Declarative PSP & GBA ROM suites + SaveState/Rewind determinism checks
cargo run --release -p wasmulator-cli -- test-suite --manifest tests/suites/psp.toml
cargo run --release -p wasmulator-cli -- test-suite --manifest tests/suites/gba.toml
```

### PSP & GBA CLI, TUI & Benchmark Examples

```bash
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

**wasmulator**는 **MIT 라이선스**와 **엄격한 클린룸 원칙** 아래 Rust로 개발하는 **성능 우선 멀티 플랫폼 에뮬레이터(Web WASM + CLI/TUI)**입니다.

- **현재 진행 현황**: **v1 5개 전 기종(Phase 1~5) 완료** — **Phase 1(NES 20+ 매퍼)**, **Phase 2(MSX1/2/2+·한국형 2벌식·Y8950/OPL4)**, **Phase 3(SNES 65C816·SPC700·확장칩 9종 전체)**, **Phase 4 & 4.5(NDS 듀얼 CPU·`1×–4×` `SHADER_NDS_3D`·`DISPCAPCNT` Virtual RTT·128B 4P `InputFrame`/`WMOV` v2·선언형 CI 매트릭스)**, **Phase 5(PSP Allegrex MIPS32/FPU/VFPU IR+`simd128` & Stage 2 WASM-JIT·클린룸 HLE `sce*`·`1×–4×` GU 3D `SHADER_PSP_GU`·Virtual EDRAM RTT·UMD ISO/CSO 스트리밍·비동기 WebCodecs·`sceUtility`·CWCheat·Kirk 암호키 0개)** 완료 후, **Phase 6(GBA)** 진행 중 — 공용 `cpu-arm`(ARM7TDMI 16.78 MHz) 재사용, `240×160` 스캔라인 PPU(Modes 0–5·아핀/윈도우/블렌드·LCD 감마 보정), 4채널 PSG + 듀얼 Direct Sound FIFO, DMA 4채널·타이머 4채널, SRAM/EEPROM/Flash-64K·128K + GPIO RTC 자동 감지, GameShark/Action Replay 치트, **클린룸 HLE BIOS 기본 + 선택적 로컬 BYO `gba-bios`(16 KiB)**, 그리고 오픈 테스트 스위트(`jsmolka/gba-tests`)를 지원합니다.
- **대상 기종 (v1 및 Post-v1 확장, Phase별 단일 엄격 게이트)**: `NES` → `MSX1/2/2+` → `SNES` → `NDS` → **`PSP`(Phase 5 완료)** → **`GBA`(Phase 6)** → `GB/GBC` · `PS1` · `PC Engine` · `PC-8801` · `Mega Drive`/`SMS` · `X68000` · `PC-9801` · `N64` · `Dreamcast`.
- **공통 플랫폼 기능 (v1)**: WebGPU 우선 + WebGL2 폴백(기종 전용 3D 셰이더, 내장 4종 + `.wshader.json` 커스텀 셰이더), SAB + Transferable 이중 모드, 16-tap+ SIMD Sinc 오디오 DRC, 전 기종 실시간 Rewind(Dirty-Page XOR 델타+`lz4`), 결정론적 입력 무비(`.wmov`), 범용 메모리 치트 엔진, 로컬 2P & 중립 SVG 가상 터치 컨트롤러, 풀 터미널 TUI(`wasmulator tui`) + GDB-stub.
- **저작권·상표권 엄수**: 저장소에 상용 ROM, BIOS, 폰트, 암호화 키(PSP Kirk / NDS Blowfish)를 일절 포함하지 않으며, 모든 소스 파일의 `SPDX-License-Identifier: MIT` 헤더와 `cargo-deny`/npm 허용 라이선스·CycloneDX SBOM을 자동 검수합니다.

## Legal Disclaimer

**wasmulator** is an independent, clean-room software project and is not affiliated with, endorsed by, or sponsored by any hardware manufacturer or game publisher. All system names (such as NES, SNES, MSX, NDS, PSP, and GBA) are used solely for descriptive compatibility identification and remain the trademarks of their respective owners. This repository contains **no commercial game ROMs, disc images, proprietary BIOS/firmware files, cryptographic keys, or copyrighted third-party assets**.

## License

Licensed under the [MIT License](LICENSE).
