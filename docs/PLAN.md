# wasmulator Master Development Plan

This document is the authoritative roadmap for **wasmulator**. Every phase follows the mandatory **Spec → Implement → Verify → Web/TUI Integration** cycle under a **Strict Single Phase Gate**: 100% of a phase's v1 scope and performance targets must pass before the next phase begins.

> **한국어 요약**: 각 Phase는 스펙 → 구현 → 검증 → 웹/TUI 통합 순서의 **단일 엄격 게이트(공식 Exit Gate + 기종별 대표 로컬 QA 체크리스트 3~5개 시나리오)**로 진행됩니다.
> - **현재 진행 현황: Phase 0~13 및 Phase 4.5·Phase 5.5 완료 — 35종 중 14종 + 로컬 네이티브 서버 구현·검증 완료 (4-Tier 클린 아키텍처, 총 49개 Rust 크레이트); 다음 예정: Phase 14~25 잔여 21종 (다음 착수: Wave 1 Phase 14 Nintendo 64 & Phase 15 Sega Dreamcast)** (`sys-nes`~`sys-pc98`, `SystemId 1..=14` 활성 / `15..=35` 예약).
> - **v1 로드맵 (Phase 1–5 + Phase 4.5 + Phase 5.5 완료)**: Phase 1(플랫폼 코어 + CLI/TUI + NES 20+ 매퍼) → Phase 2(MSX1/2/2+ 최대 확장) → Phase 3(SNES + 9대 확장칩) → Phase 4(NDS) → **Phase 4.5(128B 4P `InputFrame`/`WMOV` v2 + 럼블/VMU 계약 + CI 매트릭스/경로 필터 + `apps/cli` 시스템별 feature)** → Phase 4 로컬 QA 마감·푸시 → Phase 5(PSP 2단계 CPU/공용 `core/jit-wasm`·HLE `sce*`·1×~4× GU 3D·UMD/메모리스틱) → **Phase 5.5 완료(이중 로컬 네이티브 서버 `wasmulator serve` + `napi-rs` `@wasmulator/server`, Tier 3 분리형 호스트 스택 `crates/host/{engine,renderer-wgpu,server,server-napi}`, 독립 호스트 `wgpu` 렌더러, 적응형 Raw/LZ4 + WebCodecs H.264/AV1 전송, Cranelift 64비트 네이티브 JIT `core/jit-native`, `apps/web` `LocalServerCore`, 3채널 릴리스·Homebrew 패키징)**. Phase 5 완료 시점부터 시스템별 `WMLT` v1.0 독립 동결 개시.
> - **Post-v1 기종 확장 로드맵 (Phase 6–25, 독립 `.wasm` 30종 추가 → 총 35종; 9종 완료, 21종 예정)**:
>   - **Wave 1 (Phase 6–15, 11종 — Phase 6–13 9종 완료, Phase 14–15 2종 예정)**: Phase 6(GBA) → Phase 7(GB/GBC) → Phase 8(PS1/PSX + 공용 CD-ROM/CHD) → Phase 9(PC Engine/SuperGrafx/CD-ROM²) → Phase 10(NEC PC-8801 + 공용 OPN/μPD765 + 풀 HLE BIOS/내장 JIS 폰트) → Phase 11(Sega Mega Drive + 독립 `sys-sms` Master System/Game Gear/SG-1000 + 공용 `cpu-m68k`) → Phase 12(Sharp X68000/X68030 MMU·FPU + OPFS CoW HDD + 풀 HLE BIOS/내장 JIS 폰트) → Phase 13(NEC PC-9801/PC-9821 Win95급 386·PEGC + OPFS CoW HDD + 풀 HLE BIOS/내장 JIS 폰트) → Phase 14(Nintendo 64 풀 LLE RSP/RDP WebGPU Compute + HLE, 예정) → Phase 15(Sega Dreamcast SH-4 + PowerVR2 OIT + AICA ARM7, 예정).
>   - **Wave 2 (Phase 16–21, 15종 — 예정, 독립 `sys-32x`·`sys-mcd` 승격 포함)**: Phase 16(Sega Saturn 듀얼 SH-2 + `SHADER_SATURN_VDP1` + SCSP **및 독립 `sys-32x` Sega 32X**) → Phase 17(Neo Geo AES/MVS + Capcom CPS-1/CPS-2) → Phase 18(WonderSwan/Color + Neo Geo Pocket/Color + Nintendo Virtual Boy) → Phase 19(IBM PC/MS-DOS + Fujitsu FM Towns **및 독립 `sys-mcd` Sega Mega-CD/Sega CD**) → Phase 20(Commodore 64 + Commodore Amiga 500/1200) → Phase 21(ColecoVision + Atari 2600/7800 + Atari Lynx; Sega SG-1000은 Phase 11 `sys-sms`에 포함).
>   - **Wave 3 (Phase 22–25, 4종 — 예정, 차세대 3D 확장, `wasm32` + 로컬 네이티브 서버 이중 빌드)**: Phase 22(Nintendo 3DS Old+New 3DS) → Phase 23(Nintendo GameCube 단독; Wii 범위 외) → Phase 24(PlayStation 2) → Phase 25(PlayStation Vita). **명시적 비목표(Non-Goals)**: PlayStation 3, Nintendo Switch, Nintendo Wii.
> - **Platform v2 Track (옵션 B, 별도 트랙 — 예정)**: WebRTC P2P 넷플레이, NDS/PSP/DC 실네트워크 멀티플레이, NDS Slot-2 GBA/DSi 연동, SNES `SPC7110`/`ST010`/`SGB`, 멀티패스/외부 LUT 셰이더 그래프는 Phase 6–25 기종 확장 완주 후 별도 트랙으로 분리 진행합니다(Mega-CD·32X는 Wave 2 독립 모듈로 승격 완료).

---

## 1. Locked-In Architectural & Policy Decisions

| Dimension | Finalized Specification |
| --- | --- |
| **Project & License** | `wasmulator` — **MIT License**, strict **Clean-Room**, mandatory `SPDX-License-Identifier: MIT` headers, **zero proprietary crypto keys (neither in Git nor BYO — incl. Kirk, Blowfish, CPS-2/Kabuki XOR, Neo Geo, 3DS AES/boot9, and Vita F00D/Vita keys)**, **zero BIOS/ROMs in Git**, 100% MIT/Apache-2.0/`Apache-2.0 WITH LLVM-exception` pure-Rust dependencies (incl. Cranelift, `wgpu`, `.chd`/audio codecs) |
| **Compliance Level** | Maximum strictness: `.githooks/pre-commit` + `check-repo.sh`, `cargo-deny` + npm license allowlist, CI matrix + path-filter gate, PR clean-room attestation, CycloneDX SBOM on release |
| **Docs Language** | English primary across repository; concise Korean summaries maintained in `README.md` and `docs/PLAN.md` |
| **Target Platforms** | **Web (Rust → WASM)** + **CLI & Full Terminal TUI (Native Rust)** + **Optional Dual Local Native Servers (Phase 5.5: pure-Rust `wasmulator serve` + Node.js `napi-rs` `@wasmulator/server` sharing `crates/host/{engine,renderer-wgpu,server}`)** (`apps/cli` supports per-system Cargo features, default `all-systems` + `server` + `native-jit`) |
| **Priority Order** | **Performance first**, then **Accuracy** (strict Web / Native Server frame budgets + CI >10% regression failure gate) |
| **WASM Target & ABI** | Single modern evergreen target (`wasm32-unknown-unknown + simd128`, **35 independent `.wasm` modules across Phases 1–25**; Wave 3 targets build for **BOTH `wasm32` and Local Native Server**); **Hybrid ABI** (`crates/core/wasm-abi`: `wasm-bindgen` control/metadata + Raw Linear Memory zero-copy views) + **`LocalServerProtocol v1`** over localhost WebSocket |
| **CPU Execution & 2-Backend JIT** | `BlockExecutor` Stage 1 IR+SIMD first, escalating cleanly to **2 Stage-2 JIT backends**: **Web (`wasm32`)** → **`crates/core/jit-wasm`** (dynamic `WebAssembly.Module` JIT); **Native Server (`x86_64`/`aarch64`)** → **`crates/core/jit-native`** powered by **Cranelift** (pure Rust, `Apache-2.0 WITH LLVM-exception`, fully allowlisted in `deny.toml`); headless CLI baseline remains Stage 1 deterministic reference |
| **Web Frontend & Transport** | Vite + pure **Vanilla TypeScript** (zero UI framework); **SharedArrayBuffer (COOP/COEP) primary + Transferable fallback** in pure WASM; optional **Local Native Server** (`127.0.0.1` strict loopback + one-time pairing token + Origin allowlist + `--serve-web` for Safari; adaptive Lossless Raw/LZ4 dirty-tile `≤ 640×480` & hardware H.264/AV1 → `WebCodecs` `VideoDecoder` `> 640×480` with lossless toggle); rAF accumulator pacing (`max 2 frames/tick`), optional Auto-Frameskip |
| **Rendering** | **Pure WASM**: **WebGPU primary + WebGL2 fallback**; **Local Native Server**: **Standalone Unified Host `wgpu`** (`crates/host/renderer-wgpu`, Metal/Vulkan/DX12) for **ALL systems** (eliminating browser WebGPU driver variance and unlocking `framebuffer fetch`/compute/dual-source blending/64-bit VRAM for PS2 GS & PS Vita GXM); unified `GpuCommandBuffer` (`WGP1`) + per-system 3D shaders (`ShaderPipelineId` `0..=10`, `1×–4×` scaling, GPU→GPU virtual RTT + async readback); 4 built-in MIT post shaders + single-pass `.wshader.json` loader |
| **Audio** | 48 kHz stereo `f32` via uniform **high-order 16-tap+ windowed-Sinc SIMD DRC resampler** (`< 0.05 ms/frame`) + `AudioWorklet` ring buffer (streamed as uncompressed 48 kHz stereo PCM over Local Native Server) |
| **Inputs & Output Meta** | **128-byte `InputFrame`** (from Phase 4.5: **4P** × 32 buttons + 6 axes `LX/LY/RX/RY/LT/RT`, 128-key keyboard matrix, pointer/touch, mic) + 4P **Rumble (Haptic)** output + secondary LCD (`display_id = 1`, NDS/3DS bottom screen & Dreamcast VMU) |
| **Execution & Determinism** | Hybrid `run_frame()` + `step_cycles()`/`step_instruction()` + zero-cost-in-release `DebugInspector` & Fastmem Dirty-Page hooks; **Dual Determinism** (2D pixel bit-exact; 3D core/audio/`GpuCommandBuffer` bit-exact + PSNR render check) |
| **Storage & Persistence** | Sync `BlockStorage`: `≤64 MiB` RAM; `>64 MiB` Read-Only (`FileReaderSync` instant play + optional **Pin to OPFS** + 64 KiB LRU + `.cso`/`.chd`); **`>64 MiB` Read-Write HDDs** via immutable original + **Copy-on-Write OPFS block overlay**; **Dual Media Source on Local Native Server** (0-copy `std::fs::File` via `crates/host/engine` for multi-GiB PS2 DVDs & 1–4 GiB 3DS/GC/Vita images + direct native saves, alongside seamless browser drag-and-drop); 2s debounced auto-flush + pause/`pagehide` flush + `BroadcastChannel` multi-tab lock detection |
| **SaveState, Rewind & Movie** | `WMLT` SaveState (`postcard`/TLV + `lz4`, ≤50 ms guest-only; v0.x strict reject through Phase 5, then **per-system independent v1.0 schema freeze** starting at Phase 5 completion); **All-system Rewind** (adaptive keyframe + Dirty-Page XOR + `lz4`; 64 MiB cap in `wasm32` with Wave 3 WASM Rewind opt-in / default Off on PS Vita to prevent tab OOM; 256–512 MiB configurable on 64-bit Local Native Server); **`WMOV` v2** (128B `InputFrame` RLE, backward-compatible reading `WMOV` v1 64B) + CLI JSONL import/export |
| **Packaging & Distribution** | **Static Web SPA (`apps/web`)**: GitHub Pages / Cloudflare Pages (COOP/COEP + Transferable fallback); **Rust CLI & Local Server (`wasmulator`)**: GitHub Releases (`darwin-arm64`, `darwin-x64`, `linux-x64`, `linux-arm64`, `win32-x64`) + Homebrew + `cargo install`; **Node `napi-rs` Server (`@wasmulator/server`)**: npm with prebuilt `.node` binaries (`npx @wasmulator/server`) |
| **Phase Exit & QA Gate** | Every phase closes upon passing **Official Exit Gate** (Tier 1/2/3 tests, determinism, budgets, compliance) **plus 3–5 functional-category local QA scenarios** (documented without commercial titles/hashes); subsequent per-title bugs go to maintenance track |
| **Verification & Test Assets** | 3-tier pyramid (CPU single-step + open test ROMs + black-box `wasmulator compare`); manifest-driven `tests/fetch-suites.toml` (URL + license + SHA-256 pin) → git-ignored `local/` + CI cache |

---

## 2. Phase-by-Phase Roadmap & Strict Single Phase Gates

### Current Implementation Snapshot

| Dimension | Completed (`Phases 0–13` + `Phases 4.5 & 5.5`) | Remaining Planned (`Phases 14–25`) |
| --- | --- | --- |
| **Target Systems** | **14 / 35** implemented & verified (`sys-nes` .. `sys-pc98`; `SystemId 1..=14` active; `ShaderPipelineId 0..=3` active: `Present2D`, `SHADER_NDS_3D`, `SHADER_PSP_GU`, `SHADER_PSX_3D`) | **21 / 35** remaining (`SystemId 15..=35`, `ShaderPipelineId 4..=10` reserved): **Next up: Wave 1 remaining 2** (`sys-n64`, `sys-dc`), Wave 2 **15** (`SystemId 17..=31`, incl. `sys-32x` & `sys-mcd`), Wave 3 **4** (`SystemId 32..=35`: `sys-3ds`, `sys-gc`, `sys-ps2`, `sys-vita`) |
| **Core & Host Crates & Apps** | **5** Tier-0 core crates (`crates/core/{api,runtime,wasm-abi,jit-wasm,jit-native}` incl. `CowBlockStorage` `WCOV` v1, Stage 2A WASM-JIT, Stage 2B Cranelift JIT) + **4** Tier-3 host crates (`crates/host/{engine,renderer-wgpu,server,server-napi}`: shared native factory + 0-copy OS storage, standalone `wgpu` renderer, `LocalServerProtocol v1` WS/HTTP + adaptive Raw/LZ4 & `WebCodecs` transport, thin `napi-rs` binding) + **3** Tier-4 apps (`apps/cli` with 14 `sys-*` Cargo features + `all-systems` + `server`, `apps/server` [`@wasmulator/server`], `apps/web` unified `CoreInstance` [`WasmHybridCore` & `LocalServerCore`] + COOP/COEP `_headers`) + 3-channel `.github/workflows/release.yml` & `packaging/homebrew/wasmulator.rb` (**49 Rust crates total**) | Platform v2 Track (Section 4: WebRTC P2P netplay, NDS Slot-2 GBA / SNES SGB cross-linkages, multipass shader graphs) |
| **Shared Chip Crates** | **25** chip crates in `crates/chips/` (11 CPUs, 9 sound chips, `cdrom-drive`, `fdc-disk`, `jis-font`, `snes-coproc`, `psp-ge`) | New/extended silicon for Phases 14–25 (`cpu-mips-vr4300i`, `cpu-sh4`, `cpu-sh2`, `cpu-tlcs900h`, `cpu-v810`, `cpu-ppc`, `cpu-mips-ee`, `cpu-arm` ARMv6K/ARMv7-A, `sound-okim6295`, `sound-rf5c68`, `sound-sid`) |
| **Verification Suites** | **14** declarative test suites (`tests/suites/*.toml`, one per implemented system) + **Phase 5.5** Dual-Host `LocalServerProtocol v1` conformance (`wasmulator serve` + `@wasmulator/server`) & Cranelift Stage 1↔2B bit-exact parity (`cpu-mips-allegrex`, `sys-psp`) | Remaining 21 system test suites (`tests/suites/n64.toml` .. `vita.toml`) + Platform v2 Track (Section 4) |

*(Phases 0–13, Phase 4.5, and Phase 5.5 Local Native Server are all complete; next up is Wave 1 Phase 14 Nintendo 64 & Phase 15 Sega Dreamcast.)*

---

### Phase 0: Governance, Compliance & Specifications *(Complete)*

- **Scope**: Zero application/emulator code. Clean Git repo, maximum-strictness compliance scripts/hooks/CI, master plan, 6 platform architecture specs, and 5 system specs.
- **Exit Gate**:
  1. `./tools/compliance/check-repo.sh --all` passes with 0 violations.
  2. `.githooks/pre-commit` installed and verified.
  3. All specifications reviewed and signed off before Phase 1 coding starts.

---

### Phase 1: Core Platform Pipeline, CLI/TUI & NES Engine *(Complete)*

- **Goal**: Build the complete shared platform infrastructure (Rust workspace, Web runtime, CLI batch + Full TUI) and ship **100% of NES v1** (20+ mappers including MMC5/VRC6/VRC7/N163) within the ≤ 4.0 ms budget.
- **Deliverables**:
  1. **Workspace & CI**: Cargo workspace (`core/api`, `core/runtime`, `core/wasm-abi`, `chips/cpu-6502`, `chips/sound-psg`, `chips/sound-opll`, `systems/sys-nes`, `apps/cli`) + `apps/web` (Vite + Vanilla TS); active `cargo-deny`, npm license check, CycloneDX SBOM, `tests/fetch-suites.toml` fetcher, and benchmark regression CI.
  2. **Common Runtime (`crates/core/runtime`)**: EventScheduler, Fastmem page table with Dirty-Page hooks, 16-tap+ SIMD Sinc DRC resampler, `WMLT` SaveState, Adaptive Dirty-Page Rewind ring buffer, `WMOV` movie recorder/player, zero-overhead `CheatEngine` (per-frame RAM + CoW ROM patch), `BlockStorage` + LRU cache.
  3. **Web Runtime (`apps/web`)**: Web Worker + `wasmulator-nes.wasm` (`wasm32 + simd128`), Hybrid ABI, SAB + Transferable dual mode, WebGPU + WebGL2 2D renderer with 4 built-in MIT shaders + `.wshader.json` custom single-pass loader, `AudioWorklet`, rAF pacing, OPFS debounced persistence + `BroadcastChannel` multi-tab lock warning, auto-generated dynamic input mapper (local 2P + neutral SVG virtual touch overlay), Rewind/SaveState/Cheat/Movie UI.
  4. **CLI & Full TUI (`apps/cli`)**: `run`, `test-suite`, `bench`, `compare` (trace/frame/audio), `movie export/import`, `debug --gdb`, and `tui` (Kitty/Sixel → Half-Block fallback, 4 panels, optional `tui-audio` via `cpal`).
  5. **NES Core (`cpu-6502` + `sys-nes`)**: Exact instruction-level cycles + stable illegal opcodes, scanline/catch-up PPU (mathematical NTSC YIQ palette + `.pal` + 8:7 PAR + overscan), APU + expansion audio, iNES/NES 2.0, **all 20+ v1 mappers** (`docs/systems/nes.md`).
- **Strict Exit Gate**:
  - 6502 `SingleStepTests` 100% pass; `nestest`, Blargg CPU/PPU/APU & mapper open test ROMs pass in CLI CI.
  - All 20+ v1 mappers verified (including MMC5, VRC6, VRC7, Namco 163, FME-7).
  - Web Worker **≤ 4.0 ms**, CLI **≥ 20× realtime**, SaveState ≤ 50 ms & 100% deterministic, Rewind + `.wmov` + Cheats + TUI verified, all compliance/SBOM gates green.

---

### Phase 2: Retro Computer Resources & MSX Engine (MSX1 / MSX2 / MSX2+ Max v1) *(Complete)*

- **Goal**: Validate keyboard matrices, mouse, floppy disks, cassettes, multi-BIOS/Kanji/Hangul slots, and full sound expansion across **MSX1, MSX2, and MSX2+**.
- **Deliverables**:
  1. **Common Resource Extensions**: `KeyboardMatrix` (International, JIS, **Korean 2-bulsik**), `Mouse` (pointer lock), writable `FloppyDisk` (`.dsk`), `Cassette` (`.cas`), multi-slot `FirmwareProvider` (C-BIOS runtime load + local OPFS BYO-BIOS/Kanji/Hangul/OPL4 wavebank + CC0/MIT open wavebank option).
  2. **Shared Silicon**: `cpu-z80` (exact instruction cycles + undocumented `IXH/IXL/IYH/IYL`/`SLL`/XY/MEMPTR), `sound-psg` (shared with NES 5B), `sound-opll` (shared with NES VRC7), `sound-y8950` (**MSX-AUDIO**), `sound-opl4` (**MoonSound YMF278B**: clean-room FM/OPL3 + BYO/open wavetable PCM), `fdc-disk` (WD2793/TC8566).
  3. **MSX Core (`sys-msx`)**: 4×4 primary/expanded slots + 4 MiB memory mapper, unified scanline/command VDP (**TMS9918A → V9938 → V9958** incl. YJK/YAE & H-scroll), SCC/SCC+, MegaROM mappers, PPI/RTC, Korean Hangul ROM slot.
- **Strict Exit Gate**:
  - Z80 `SingleStepTests` + ZEXDOC/ZEXALL 100% pass; open VDP/mapper/audio test ROMs pass in CLI CI.
  - MSX1, MSX2, MSX2+ presets, `.dsk` R/W OPFS persistence, `.cas` loading, Y8950, OPL4 (FM + BYO/open wavebank), and Korean 2-bulsik/JIS/Intl input verified.
  - Web Worker **≤ 4.0 ms**, CLI **≥ 15× realtime**, Rewind + `.wmov` + SaveState + TUI + compliance gates green.

---

### Phase 3: 16-Bit PPU & 9 Expansion Chips — SNES Engine *(Complete)*

- **Goal**: Deliver high-performance 16-bit 2D rendering, dual-CPU audio, and **all 9 v1 enhancement chips**.
- **Deliverables**:
  1. **Shared Silicon**: `cpu-65816` (shared by Main CPU @ 3.58 MHz and SA-1 @ 10.74 MHz), `cpu-spc700` + `sound-sdsp` (BRR, Gaussian, ADSR/GAIN, 8-tap echo).
  2. **SNES Core (`sys-snes`)**: 24-bit Fastmem LoROM/HiROM/ExHiROM bus, DMA/HDMA, scanline/tile-cache PPU (Modes 0–7, Mode 7 affine/EXTBG, Pseudo-HiRes horizontal blend, Bob/Weave deinterlace, 8:7 PAR, color math, windows), SNES Mouse + 2P Gamepad.
  3. **All 9 v1 Coprocessors (`SnesCoprocessor`)**: `DSP-1/1B`, `DSP-2`, `DSP-3`, `DSP-4` (clean-room HLE + optional BYO uPD77C25 LLE), `SuperFX (GSU 1/2)`, `SA-1` (reuses `cpu-65816`), `Cx4`, `S-DD1`, `OBC1`.
- **Strict Exit Gate**:
  - 65816 & SPC700 `SingleStepTests` 100% pass; open CPU/PPU/HDMA/APU & coprocessor test suites pass in CLI CI.
  - All 9 v1 enhancement chips verified.
  - Web Worker **≤ 4.0 ms** standard (**≤ 6.0 ms** SuperFX/SA-1 ceiling), CLI **≥ 10× realtime**, Rewind + `.wmov` + SaveState + TUI + compliance gates green.

---

### Phase 4: Dual-Screen, Hardware 3D (`1×–4×`), OPFS Chunk Streaming — NDS Engine *(Complete)*

- **Goal**: Stand up the shared hardware 3D `GpuCommandBuffer` renderer (`SHADER_NDS_3D`), GPU→GPU virtual RTT, dual-screen/touch/mic I/O, and large-ROM OPFS chunk streaming.
- **Deliverables**:
  1. **Platform Upgrades**: Shared `GpuCommandBuffer` WebGPU + WebGL2 host decoder + `SHADER_NDS_3D` pipeline + `1×–4×` internal scaling, GPU→GPU virtual RTT + async 1-frame CPU readback cache, multi-screen Web UI layouts (Stacked/Side-by-Side/Hybrid + physical hinge gap + LCD color correction), Touch + Mic (real + synthetic blow fallback), `FileReaderSync`/OPFS 64 KiB LRU chunk streaming + optional Pin to OPFS.
  2. **Shared Silicon**: `cpu-arm` (ARM946E-S ARMv5TE + ARM7TDMI ARMv4T, decoded IR block cache + Fastmem write-watch invalidation).
  3. **NDS Core (`sys-nds`)**: Dual-CPU coarse event sync + IPC FIFO, dual 2D engines + `DISPCAPCNT` virtual RTT, GX 3D emitter, 16-ch sound + capture, SPI save auto-detect, **Clean-Room HLE BIOS default + optional BYO-BIOS** (encrypted Secure Area strictly BYO-BIOS; zero embedded Blowfish keys), **local loopback Wi-Fi stub**.
- **Strict Exit Gate**:
  - ARMv4T/ARMv5TE instruction test suites 100% pass; open NDS 2D/3D/IPC/HLE homebrew suites pass.
  - `GpuCommandBuffer` bit-identical across CLI & WASM; WebGPU vs WebGL2 PSNR parity verified across `1×` and `2×/4×`.
  - Web Worker **≤ 10.0 ms**, CLI **≥ 5× realtime**, Dirty-Page adaptive Rewind + `.wmov` + SaveState + TUI + compliance gates green.

---

### Phase 4.5: Pre-Phase 5 Platform Scaling & ABI Foundation Upgrade *(Complete)*

- **Goal**: Upgrade shared platform contracts and CI scalability once before opening high-clock 3D and 16-system expansion, then close Phase 4 NDS local real-game QA and push Phase 4 + 4.5 together to `origin/main`.
- **Deliverables**:
  1. **128-Byte `InputFrame` (4P × 6 Axes) & `WMOV` v2**: Upgrade `wasmulator-core-api::InputFrame` from 64B to 128B (`4P × (u32 buttons + [i16; 6] axes: LX/LY/RX/RY/LT/RT)` + pointer/touch + mic + 128-key matrix + reserved), update `core/wasm-abi` & `apps/web` SAB/Transferable hot-buffer layouts, bump `WMOV` binary format to v2 while retaining automatic read compatibility for `WMOV` v1 (64B) binaries and JSONL scripts.
  2. **Rumble & Secondary Display Contracts**: Add 4-player Rumble/Haptic intensity metadata (`[u8; 4]` / low-high motor pairs) to frame output for Web Gamepad `vibrationActuator`, and generalize secondary display (`display_id = 1`) for both NDS bottom screen and Dreamcast VMU LCD (`48×32`).
  3. **CI Matrix + Path-Filter & `apps/cli` Per-System Cargo Features**: Refactor `.github/workflows/ci.yml` into a declarative per-system matrix with path-based PR triggers (full matrix on `main` pushes and scheduled nightly runs) and add per-system Cargo features to `apps/cli` (defaulting to `all-systems` so default builds still ship every implemented system).
  4. **Phase 4 NDS Closure & Push**: Complete the 4 functional-category local QA scenarios in `docs/systems/nds.md`, verify all regression suites (NES/MSX/SNES/NDS), and push Phase 4 + Phase 4.5 cleanly to `origin/main`.
- **Strict Exit Gate**:
  - `InputFrame` 128B & `WMOV` v2/v1 round-trip unit tests pass across Rust (`core/api`, `core/runtime`, `core/wasm-abi`, `apps/cli`) and TypeScript (`apps/web`).
  - Existing NES/MSX/SNES/NDS `.wmov.jsonl` suites and tests pass without regressions.
  - `apps/cli` builds with both default (`all`) and single-system Cargo features (`--no-default-features --features sys-nes`, etc.).
  - Refactored matrix CI and `./tools/compliance/check-repo.sh --all` pass with 0 violations.

---

### Phase 5: High-Clock 3D, HLE OS Kernel & Optical Disc Streaming — PSP Engine *(Complete)*

- **Goal**: Achieve playable 60fps desktop Web PSP emulation via 2-stage Allegrex CPU (Stage 1 IR+SIMD first → shared ISA-agnostic `crates/core/jit-wasm` WASM-JIT if >14.0 ms; CLI stays Stage 1 native), clean-room HLE kernel, `SHADER_PSP_GU`, UMD ISO/CSO streaming, and async WebCodecs media.
- **Deliverables**:
  1. **Platform Upgrades**: Analog stick + deadzone, UMD ISO9660 & `CsoBlockStorage` over sync chunked `BlockStorage`, virtual Memory Stick (`ms0:/`) on OPFS, `SHADER_PSP_GU` pipeline (`1×–4×` scaling + EDRAM virtual RTT, WebGPU+WebGL2 parity), async WebCodecs H.264 prefetch ring buffer + CLI/fallback stub, `sceUtility` Vanilla TS modal & CLI auto-confirm.
  2. **CPU Engine (`cpu-mips-allegrex`)**: Stage 1 IR Superblock interpreter + `wasm32 simd128` VFPU; if profiling exceeds 14.0 ms on target 3D workloads, introduce the shared ISA-agnostic **`crates/core/jit-wasm`** (IR → dynamic `WebAssembly.Module` emitter) behind `BlockExecutor` (reusable by N64, Dreamcast, and PC-98 386).
  3. **PSP Core (`sys-psp`)**: Unencrypted ELF/PRX/PBP/ISO loader (**zero Kirk keys in repo or BYO**, clear notice on encrypted images), clean-room HLE `sce*` modules (`ThreadMan`, `SysMem`, `IoFileMgr`, `sceUmd`, `sceDisplay`, `sceGe`, `sceCtrl`, `sceAudio`, `sceSas`, `sceUtility`, `sceRtc`, `scePower`, `sceFont`, `sceMpeg`/`sceAtrac` via 100% MIT/Apache-2.0 pure-Rust decoders, **local loopback `sceNet*`/Ad-Hoc stub**), GU 3D command emitter.
- **Strict Exit Gate**:
  - MIPS32 + Allegrex + VFPU unit suites 100% pass (bit-identical across Stage 1 IR and Stage 2 `core/jit-wasm` if enabled).
  - Open PSP homebrew & `sce*` syscall test suites pass; WebGPU/WebGL2 PSNR parity confirmed; functional-category local QA checklist (3–5 scenarios) passed.
  - UMD ISO/CSO boots instantaneously via `FileReaderSync` without OOM; Web Worker **≤ 14.0 ms**, CLI **≥ 3× realtime**, Dirty-Page adaptive Rewind + `.wmov` + SaveState + TUI + compliance gates green.
  - **Milestone Trigger**: Upon Phase 5 completion, **per-system independent `WMLT` v1.0 SaveState schema freezing** begins (v1 systems freeze independently when marked v1.0; subsequent Post-v1 systems freeze individually upon each system's v1.0 sign-off).

---

### Phase 5.5: Local Native Server, Host `wgpu` & Cranelift JIT *(Complete)*

- **Goal**: Stand up wasmulator's optional **Dual First-Class Local Native Server** (`wasmulator serve` pure Rust + `@wasmulator/server` Node `napi-rs`), standalone unified native **`wgpu`** host rendering (`crates/host/renderer-wgpu`) with adaptive Raw/LZ4 & `WebCodecs` H.264/AV1 transport, Dual Media Source (0-copy local directories + seamless browser drag-and-drop), and the **Cranelift** 64-bit native JIT backend (`crates/core/jit-native`) — empowering full-speed desktop execution across all 35 systems and providing the 64-bit foundation for Wave 3 Next-Gen 3D targets while keeping pure in-browser `wasm32` first-class. Full architecture in [`docs/architecture/06-local-native-server.md`](architecture/06-local-native-server.md).
- **Deliverables**:
  1. **Cleanly Separated Tier-3 Host Stack (`crates/host/*`, 4 Crates)**:
     - **`crates/host/engine`** (`wasmulator-native-engine`): Shared 14–35 native system factory, Cranelift wiring, 0-copy OS file/save storage, and 256–512 MiB Rewind (zero `wgpu`/network deps; shared by `apps/cli` & `crates/host/server`).
     - **`crates/host/renderer-wgpu`** (`wasmulator-renderer-wgpu`): Standalone pure-Rust host **`wgpu`** (Metal / Vulkan / DX12) 2D/3D (`WGP1`) renderer serving **ALL systems** when connected (depends only on `core/api`, zero `systems/*` or network deps).
     - **`crates/host/server`** (`wasmulator-local-server`): Session manager, strict `127.0.0.1` RFC 6455 WS & `--serve-web` HTTP, adaptive frame encoder, uncompressed 48 kHz stereo PCM audio streamer, 128B `InputFrame` receiver + 4P Rumble telemetry, jailed Dual Media Source, and `LocalServerProtocol v1` (composing `host/engine` + `host/renderer-wgpu`).
     - **`crates/host/server-napi`** (`wasmulator-server-napi`): Thin `napi-rs` `.node` FFI binding over `crates/host/server`.
  2. **Dual First-Class Local Server Hosts** *(100% identical wire protocol `LocalServerProtocol v1`)*:
     - **Pure Rust Single-Binary Server**: `apps/cli` subcommand **`wasmulator serve`** (Cargo feature `server`, zero Node.js dependency, zero FFI overhead, includes `--serve-web` for `http://localhost:<port>`).
     - **Node.js `napi-rs` Server**: **`crates/host/server-napi`** + **`apps/server`** (published on npm as **`@wasmulator/server`**, bin `wasmulator-server`, with prebuilt platform `.node` binaries so `npx @wasmulator/server` launches with zero Rust compiler required; includes `--serve-web`).
  3. **Hybrid Browser Connection & Security Model**: Strict `127.0.0.1` loopback bind by default (never `0.0.0.0` without explicit opt-in); remote HTTPS static SPA (`apps/web`) connects via `ws://127.0.0.1:<port>` authenticated with **one-time pairing token + strict Origin allowlist**; `--serve-web` serves `apps/web` locally on `http://localhost:<port>` (with COOP/COEP headers) for Safari and browsers with strict HTTPS → loopback mixed-content policies; `CoreInstance` in `apps/web` (`apps/web/src/server/`) transparently abstracts `WasmHybridCore` and `LocalServerCore` alongside `<wmul-server-panel>`.
  4. **Adaptive Local Video Transport & Dual Media Source**: `1×` / low-res (`≤ 640×480`) uses **Lossless Raw / LZ4 dirty-tile** (`< 0.5 ms` loopback, pixel-exact); `2×–4×` / high-res (`> 640×480` / HD) uses **low-latency intra/zero-B-frame hardware H.264/AV1 → browser `WebCodecs` `VideoDecoder`** (with manual Lossless Raw toggle + LZ4 fallback) + 48 kHz stereo PCM audio; configured local ROM/Save directories open with 0-copy `std::fs::File` I/O alongside seamless browser drag-and-drop chunk streaming.
  5. **2-Backend CPU JIT (`crates/core/jit-native`)**: Pure-Rust **Cranelift** (`Apache-2.0 WITH LLVM-exception`, allowlisted in `deny.toml`) Stage 2 native JIT for `x86_64` and `aarch64` behind the exact same `BlockExecutor` trait as `crates/core/jit-wasm` (Web WASM-JIT), validated against Phase 5 PSP Allegrex.
  6. **Packaging & Distribution Pipelines**: Static Web SPA (GitHub Pages / Cloudflare Pages), Rust CLI & Local Server (GitHub Releases prebuilt binaries `darwin-arm64`, `darwin-x64`, `linux-x64`, `linux-arm64`, `win32-x64` + Homebrew + `cargo install`), and npm `@wasmulator/server` prebuilt `.node` binaries.
- **Strict Exit Gate**:
  - `LocalServerProtocol v1` conformance suite passes identically on BOTH `wasmulator serve` (Rust) and `@wasmulator/server` (`napi-rs`).
  - Security checks pass: strict `127.0.0.1` default bind, Host/Origin allowlist enforcement, one-time pairing token invalidation, jailed directory traversal protection, and `--serve-web` local SPA verified on Safari/Chromium/Firefox.
  - Standalone host `wgpu` rendering and Adaptive Video Transport verified (`< 0.5 ms` pixel-exact Lossless Raw/LZ4 at `≤ 640×480`; low-latency hardware H.264/AV1 → `WebCodecs` at `2×–4×` HD + manual lossless toggle + 48 kHz PCM audio) alongside both 0-copy local `std::fs::File` and browser drag-and-drop Dual Media Source.
  - `crates/core/jit-native` (Cranelift) passes 100% bit-exact guest CPU/RAM/audio/`GpuCommandBuffer` parity against Stage 1 IR on `x86_64` and `aarch64`; `cargo-deny`, npm allowlist, `./tools/compliance/check-repo.sh --all`, and CycloneDX SBOM checks pass with 0 violations.

---

## 3. Post-v1 Multi-System Expansion Roadmap (Phase 6 – Phase 25)

Following the v1 5-system milestone (Phases 1–5 + Phases 4.5 & 5.5), **wasmulator** expands from 5 to **35 independent `wasm32 + simd128` system engines** across **Wave 1 (Phases 6–15, 11 systems — Phases 6–13 [9 systems] complete; Phases 14–15 [2 systems] next planned)**, **Wave 2 (Phases 16–21, 15 systems — planned, including promoted independent `sys-32x` and `sys-mcd`)**, and **Wave 3 (Phases 22–25, 4 Next-Gen 3D systems — planned, building for BOTH `wasm32` and the Phase 5.5 Local Native Server)** under the same **Strict Single Phase Gate** (Spec → Implement → Verify → Web/TUI Integration).

### Locked-In Post-v1 Sequencing & Scope Decisions

1. **Topological Silicon-Reuse Ordering**: Every phase either reuses already-verified Tier 1 silicon or introduces new shared chip/storage crates on the cleanest, most deterministic target first before harder systems consume them.
2. **Independent Lean `.wasm` Modules (`sys-sms`, `sys-32x`, `sys-mcd`)**:
   - Sega Master System / Game Gear / **SG-1000** (`Sg1000` profile) ships as its own independent crate and WASM artifact (`crates/systems/sys-sms` → `wasmulator-sms.wasm`, `SystemId = 12`), co-delivered in Phase 11 alongside Mega Drive (`sys-md`, `SystemId = 11`). Because SG-1000 shares exact Z80 + TMS9918A + SN76489 hardware with Master System Mode 0–3, no separate SG-1000 crate is duplicated in Wave 2.
   - **Sega 32X** (`crates/systems/sys-32x` → `wasmulator-32x.wasm`, `SystemId = 30`, promoted to **Phase 16** alongside Saturn & `cpu-sh2`) and **Sega Mega-CD / Sega CD** (`crates/systems/sys-mcd` → `wasmulator-mcd.wasm`, `SystemId = 31`, promoted to **Phase 19** alongside FM Towns & `sound-rf5c68`) reuse `sys-md`'s core library while compiling to **independent `.wasm` modules** so base `wasmulator-md.wasm` (≤ 450 KiB) stays lean!
3. **Hardware-First Expansion (Option B)**: Phases 6–25 complete the full 35-system hardware catalog first (Wave 1: Phases 6–15; Wave 2: Phases 16–21; Wave 3: Phases 22–25); cross-cutting Platform v2 features remain isolated on the separate **Platform v2 Track** (Section 4).
4. **Full Flagship Hardware Variants, Retro-PC HLE Completeness, Wave 3 Dual Exit Gates & Clean-Room Media Policy**:
   - **Retro PCs (Japanese Big-4: PC-8801 / X68000 / PC-9801 / FM Towns, plus IBM PC/MS-DOS, C64 & Amiga)** each ship with a **clean-room HLE BIOS/OS boot path** (full HLE BIOS on PC-88/X68k/PC-98/DOS/FM Towns/C64 and HLE Kickstart boot stub on Amiga) capable of running substantial software out of the box plus an **embedded compressed permissive JIS Kanji bitmap font** (shared Tier 1 `crates/chips/jis-font` split safely under `check-repo.sh`'s 512 KiB per-file limit, +200 KiB `.wasm` budget allocation on all four Japanese retro PCs, and a permissive CP437 bitmap font on DOS), alongside optional local BYO-BIOS/ROM slots.
   - **Flagship variants are 100% in scope within their respective single phase gates**: **X68030 (MC68030 MMU + MC68881/68882 FPU)** in Phase 12, **PC-9821 Win95-class 80386 protected mode + paging + x87 + PEGC** in Phase 13, **N64 full LLE RSP/RDP (WebGPU Compute parallel LLE RDP) + HLE dual mode** in Phase 14, **IBM PC/MS-DOS 386DX + VESA VBE 2.0 SVGA + SB16** and **FM Towns 386DX + 1024-sprite CRTC + RF5C68** in Phase 19, **Commodore Amiga 1200 (MC68020 + AGA)** in Phase 20, and **Old + New Nintendo 3DS** in Phase 22 (**Nintendo GameCube** in Phase 23 is strictly standalone; Wii is explicitly out of scope).
   - **Wave 3 Dual Exit Gate (Phases 22–25)**: All 4 Wave 3 Next-Gen 3D systems (`sys-3ds`, `sys-gc`, `sys-ps2`, `sys-vita`) compile cleanly for **BOTH `wasm32` and the Local Native Server**. Strict 60fps performance (**≤ 14.0 ms**) is gated on the **64-bit Local Native Server + Cranelift JIT + host `wgpu`**; in-browser `wasm32` enforces **best-effort performance + deterministic boot** (with WASM Rewind opt-in and default **Off** on PS Vita to prevent 32-bit browser tab OOM).
   - **Large Read-Write HDDs (`>64 MiB`) & Multi-GiB Optical Media**: X68000/X68030, PC-9801/PC-9821, IBM PC/MS-DOS, FM Towns, and Commodore Amiga HDDs use an immutable original image (`FileReaderSync` / OPFS) paired with a **Copy-on-Write OPFS block overlay** persisting only modified sectors. Multi-GiB Wave 3 optical/cartridge images (4.7 GiB PS2 DVDs, 1–4 GiB 3DS/GC/Vita images) open with 0-copy `std::fs::File` I/O on the Local Native Server and chunked `FileReaderSync`/LRU streaming in `wasm32`.
   - **WebGPU / WebGL2 / Host `wgpu` 3D Tiering**: Full WebGPU + WebGL2 parity on NDS, PSP, PS1, and **Sega Saturn (`SHADER_SATURN_VDP1`, `1×–4×`)**; **WebGPU first-class + approximate WebGL2 fallback** on N64 (WebGPU Compute LLE RDP; WebGL2 HLE fallback) and Dreamcast (WebGPU OIT; WebGL2 approximate translucency fallback); **Host `wgpu` first-class on Local Native Server** (unlocking `framebuffer fetch` / compute / dual-source blending / 64-bit VRAM) + WebGPU/WebGL2 browser best-effort on Wave 3 (3DS, GameCube, PS2, PS Vita).
   - **Zero Proprietary Crypto Keys or BIOS ROMs in Git**: Neo Geo, CPS-1/CPS-2, 3DS, and PS Vita accept strictly unencrypted / user-decrypted ROMs and dumps (**zero Kirk, Blowfish, CPS-2/Kabuki XOR, Neo Geo, 3DS AES/boot9, or Vita F00D/Vita decryption keys in Git or BYO**; **zero proprietary QSound DSP ROMs**, using clean-room HLE QSound). Zero proprietary BIOS ROMs (incl. Saturn, 32X, Mega-CD, Neo Geo, WonderSwan, NGP, DOS, FM Towns, C64, Amiga Kickstart, ColecoVision, Atari 7800, Atari Lynx, GameCube `gc-ipl`, or PS2 `ps2-bios`) are ever committed to Git.
5. **Forward-Compatible Binary Reservations**: In `crates/core/api`, `SystemId` discriminants `1..=14` (`1..=5` v1, `6..=14` Wave 1 Phases 6–13) and `ShaderPipelineId` discriminants `0..=3` (`0 = Present2D`, `1 = SHADER_NDS_3D`, `2 = SHADER_PSP_GU`, `3 = SHADER_PSX_3D`) are now **active**. Remaining discriminants `SystemId` `15..=35` (`15..=16` Wave 1 remaining; `17..=31` Wave 2 incl. `30 = 32x`, `31 = mcd`; `32..=35` Wave 3 in `WMLT`/`WMOV` headers) and `ShaderPipelineId` `4..=10` (`4 = SHADER_N64_RDP`, `5 = SHADER_DC_PVR2`, `6 = SHADER_SATURN_VDP1`, `7 = SHADER_3DS_PICA200`, `8 = SHADER_GC_GX`, `9 = SHADER_PS2_GS`, `10 = SHADER_VITA_GXM` in `WGP1` 3D command streams) remain reserved upfront; Rust enum variants activate only when each phase opens to keep exhaustive matching clean.

### Active & Reserved Binary Identifiers & Phase Summary

#### Wave 1 Post-v1 Expansion (Phase 6 – Phase 15 — 11 Independent `.wasm` Systems: 9 Complete, 2 Planned)

| Phase | System | Status | Crate / `.wasm` Artifact | `SystemId` | Primary Reused Silicon / Infra | New Shared Crates Introduced | Web Budget |
| :---: | --- | :---: | --- | :---: | --- | --- | ---: |
| **Phase 6** | **GBA** | Complete | `sys-gba` / `wasmulator-gba.wasm` | `6` (`gba`) | `cpu-arm` (ARM7TDMI), NDS 2D/DMA/HLE lineage | GBA 2D/DMA/Timer/APU (lays foundation for NDS Slot-2) | ≤ 3.0 ms |
| **Phase 7** | **GB / GBC** | Complete | `sys-gb` / `wasmulator-gb.wasm` | `7` (`gb`) | `cpu-z80` design lineage, 2D scanline/Rewind | `cpu-sm83` (lays foundation for SNES SGB) | ≤ 2.0 ms |
| **Phase 8** | **PS1 / PSX** | Complete | `sys-psx` / `wasmulator-psx.wasm` | `8` (`psx`) | Phase 5 MIPS, `WGP1` 3D (`1×–4×`), Sony ADPCM lineage | `cdrom-drive` (`.cue/.bin`/`.chd`/CD-DA, 100% MIT/Apache-2.0), `cpu-mips-r3000a`+GTE, `SHADER_PSX_3D` (`3`) | ≤ 10.0 ms |
| **Phase 9** | **PC Engine / SuperGrafx / CD-ROM²** | Complete | `sys-pce` / `wasmulator-pce.wasm` | `9` (`pce`) | `cpu-6502` lineage, **Phase 8 `cdrom-drive`** | `cpu-huc6280`, wavetable PSG, HuC6270/HuC6260 | ≤ 4.0 ms |
| **Phase 10** | **NEC PC-8801** *(mkII SR / MA)* | Complete | `sys-pc88` / `wasmulator-pc88.wasm` | `10` (`pc88`) | `cpu-z80` (dual Z80), MSX KB/CAS/BYO-BIOS | **`sound-opn`** (YM2203/YM2608/YM2612), **`fdc-disk` μPD765A** + `.d88`, **`jis-font`** (embedded PD/MIT/CC0 16×16 Kanji) | ≤ 4.0 ms *(≤ 700 KiB)* |
| **Phase 11** | **Sega Mega Drive** + **SMS / Game Gear / SG-1000** | Complete | `sys-md` (`wasmulator-md.wasm`) & `sys-sms` (`wasmulator-sms.wasm`) | `11` (`md`), `12` (`sms`) | `cpu-z80`, `sound-opll`, **Phase 10 `sound-opn`** (YM2612) | **`cpu-m68k`** (68000 core), `sound-sn76489` | ≤ 4.0 ms *(SMS ≤ 2.0 ms)* |
| **Phase 12** | **Sharp X68000 / X68030** | Complete | `sys-x68k` / `wasmulator-x68k.wasm` | `13` (`x68k`) | **Phase 11 `cpu-m68k`**, **Phase 10 `fdc-upd765` & `jis-font`**, KB/Mouse | **`cpu-m68k` MC68030 MMU + 68881/68882 FPU**, `sound-opm` (YM2151), MSM6258, **CoW OPFS HDD overlay** | ≤ 10.0 ms *(≤ 1.2 MiB)* |
| **Phase 13** | **NEC PC-9801 / PC-9821** | Complete | `sys-pc98` / `wasmulator-pc98.wasm` | `14` (`pc98`) | **Phase 10 `sound-opn`, `fdc-upd765`, `jis-font`**, **Phase 12 CoW OPFS HDD**, `core/jit-wasm` | **`cpu-x86`** (V30/286/Win95-class 386 protected mode + paging + x87), μPD7220 GDC, PEGC, CS4231 | ≤ 14.0 ms *(≤ 1.7 MiB)* |
| **Phase 14** | **Nintendo 64** | Planned | `sys-n64` / `wasmulator-n64.wasm` | `15` (`n64`) | Phase 5 **MIPS + `core/jit-wasm`**, `WGP1` 3D, 4P Analog/Rumble | `cpu-mips-vr4300i` (MIPS III 64-bit), **Full LLE RSP/RDP (WebGPU Compute) + HLE dual mode**, `SHADER_N64_RDP` (`4`) | ≤ 14.0 ms *(≤ 1.5 MiB)* |
| **Phase 15** | **Sega Dreamcast** | Planned | `sys-dc` / `wasmulator-dc.wasm` | `16` (`dc`) | **Phase 4 `cpu-arm`** (AICA ARM7DI), **Phase 8 `.chd`**, **Phase 5/14 `core/jit-wasm` & WebGPU 3D** | **`cpu-sh4`** (200 MHz + SIMD FPU), PowerVR2 `SHADER_DC_PVR2` (`5`, WebGPU OIT), AICA DSP, VMU (`display_id = 1`) | ≤ 14.0 ms *(≤ 1.8 MiB)* |

#### Wave 2 Post-v1 Expansion (Phase 16 – Phase 21 — 15 Independent `.wasm` Systems — Planned)

| Phase | System | Crate / `.wasm` Artifact | Reserved `SystemId` | Primary Reused Silicon / Infra | New Shared Crates Introduced | Web Budget |
| :---: | --- | --- | :---: | --- | --- | ---: |
| **Phase 16** | **Sega Saturn** | `sys-saturn` / `wasmulator-saturn.wasm` | `17` (`saturn`) | **Phase 11 `cpu-m68k`** (SCSP 68EC000), **Phase 8 `cdrom-drive`**, `WGP1` 3D, `core/jit-wasm` | **`cpu-sh2`** (Dual Hitachi SH-2, shared with `sys-32x`), **`SHADER_SATURN_VDP1`** (`6`) | ≤ 14.0 ms *(≤ 1.6 MiB)* |
| **Phase 16** | **Sega 32X** | `sys-32x` / `wasmulator-32x.wasm` | `30` (`32x`) | **Phase 11 `sys-md` core library**, **Phase 16 `cpu-sh2`** (Dual SH-2 @ 23.01 MHz) | — *(independent `.wasm` reusing `sys-md` + `cpu-sh2`; keeps `wasmulator-md.wasm` ≤ 450 KiB lean)* | ≤ 6.0 ms *(≤ 600 KiB)* |
| **Phase 17** | **Neo Geo (AES/MVS)** | `sys-neogeo` / `wasmulator-neogeo.wasm` | `18` (`neogeo`) | **Phase 11 `cpu-m68k`**, **Phase 2 `cpu-z80`**, **Phase 10 `sound-opn`** (extended to YM2610), `BlockStorage` LRU | `sound-opn` **YM2610** extension (FM+SSG+ADPCM-A/B) | ≤ 4.0 ms *(≤ 500 KiB)* |
| **Phase 17** | **Capcom CPS-1 / CPS-2** | `sys-cps` / `wasmulator-cps.wasm` | `19` (`cps`) | **Phase 11 `cpu-m68k`**, **Phase 2 `cpu-z80`**, **Phase 12 `sound-opm`** (YM2151) | **`sound-okim6295`** (4-ch ADPCM), clean-room HLE QSound | ≤ 4.0 ms *(≤ 500 KiB)* |
| **Phase 18** | **WonderSwan / Color** | `sys-ws` / `wasmulator-ws.wasm` | `20` (`ws`) | **Phase 13 `cpu-x86`** (V30MZ 16-bit core) | — *(100% reused CPU; TATE rotation & dual-D-pad)* | ≤ 2.0 ms *(≤ 350 KiB)* |
| **Phase 18** | **Neo Geo Pocket / Color** | `sys-ngp` / `wasmulator-ngp.wasm` | `21` (`ngp`) | **Phase 2 `cpu-z80`**, **Phase 11 `sound-sn76489`** (T6W28 stereo PSG) | **`cpu-tlcs900h`** (Toshiba TLCS-900H) | ≤ 3.0 ms *(≤ 400 KiB)* |
| **Phase 18** | **Nintendo Virtual Boy** | `sys-vb` / `wasmulator-vb.wasm` | `22` (`vb`) | 2D scanline/Rewind, 128B dual-D-pad `InputFrame` | **`cpu-v810`** (NEC V810 32-bit RISC), stereoscopic VIP modes | ≤ 3.0 ms *(≤ 400 KiB)* |
| **Phase 19** | **IBM PC / MS-DOS** | `sys-dos` / `wasmulator-dos.wasm` | `23` (`dos`) | **Phase 13 `cpu-x86`** (8086–386DX+x87+`core/jit-wasm`), **Phase 2 `sound-opl4`** (OPL2/OPL3), **Phase 8 `cdrom-drive`**, **Phase 10 `fdc-disk`**, **Phase 12 CoW OPFS HDD** | — *(100% reused Tier 1 silicon; full HLE BIOS/DOS + SB16 + VGA/VBE 2.0)* | ≤ 12.0 ms *(≤ 1.4 MiB)* |
| **Phase 19** | **Fujitsu FM Towns** | `sys-fmtowns` / `wasmulator-fmtowns.wasm` | `24` (`fmtowns`) | **Phase 13 `cpu-x86`** (386DX+x87+`core/jit-wasm`), **Phase 8 `cdrom-drive`**, **Phase 10 `sound-opn` / `fdc-disk` / `jis-font`**, **Phase 12 CoW OPFS HDD** | **`sound-rf5c68`** (Ricoh 8-ch PCM, shared with `sys-mcd`) | ≤ 14.0 ms *(≤ 1.7 MiB)* |
| **Phase 19** | **Sega Mega-CD / Sega CD** | `sys-mcd` / `wasmulator-mcd.wasm` | `31` (`mcd`) | **Phase 11 `sys-md` core library** & second `cpu-m68k`, **Phase 8 `cdrom-drive`**, **Phase 19 `sound-rf5c68`** | — *(independent `.wasm` reusing `sys-md` + `cdrom-drive` + `sound-rf5c68`; keeps `wasmulator-md.wasm` ≤ 450 KiB lean)* | ≤ 6.0 ms *(≤ 650 KiB)* |
| **Phase 20** | **Commodore 64** | `sys-c64` / `wasmulator-c64.wasm` | `25` (`c64`) | **Phase 1 `cpu-6502`** (MOS 6510) | **`sound-sid`** (MOS 6581/8580 analog multimode filter) | ≤ 3.0 ms *(≤ 400 KiB)* |
| **Phase 20** | **Commodore Amiga (500/1200)** | `sys-amiga` / `wasmulator-amiga.wasm` | `26` (`amiga`) | **Phase 11/12 `cpu-m68k`** (68000 OCS/ECS + 68020 AGA), **Phase 12 CoW OPFS HDD** | — *(100% reused CPU; OCS/ECS/AGA Copper/Blitter/Paula)* | ≤ 6.0 ms *(≤ 10.0 ms AGA, ≤ 750 KiB)* |
| **Phase 21** | **ColecoVision** | `sys-coleco` / `wasmulator-coleco.wasm` | `27` (`coleco`) | **Phase 2 `cpu-z80` & `sound-psg`** (SGM), **Phase 11 `sound-sn76489`**, TMS9918A lineage | — *(100% reused Tier 1 silicon; SG-1000 already in Phase 11 `sys-sms`)* | ≤ 2.0 ms *(≤ 300 KiB)* |
| **Phase 21** | **Atari 2600 / 7800** | `sys-atari` / `wasmulator-atari.wasm` | `28` (`atari`) | **Phase 1 `cpu-6502`** (6507 / 6502C SALLY) | — *(100% reused CPU; TIA + MARIA + cart POKEY)* | ≤ 3.0 ms *(≤ 350 KiB)* |
| **Phase 21** | **Atari Lynx** | `sys-lynx` / `wasmulator-lynx.wasm` | `29` (`lynx`) | **Phase 1 `cpu-6502`** (65SC02 Mikey) | — *(100% reused CPU; Suzy sprite/math + TATE LCD)* | ≤ 3.0 ms *(≤ 350 KiB)* |

#### Wave 3 Next-Gen 3D Expansion (Phase 22 – Phase 25 — 4 Dual `wasm32` + Local Native Server Systems — Planned)

All 4 Wave 3 systems compile for **BOTH `wasm32` and the 64-bit Local Native Server** (Phase 5.5). Strict 60fps performance (`≤ 14.0 ms`) is enforced on the Local Native Server (`crates/host/{engine,renderer-wgpu,server}` + Cranelift `crates/core/jit-native`), while `wasm32` enforces best-effort performance + deterministic boot.

| Phase | System | Crate / `.wasm` Artifact | Reserved `SystemId` | `ShaderPipelineId` | New / Extended Tier 1 Silicon | Native Server Budget (Strict Gate) | `wasm32` Browser Policy | Max Gzipped `.wasm` |
| :---: | --- | --- | :---: | :---: | --- | ---: | --- | ---: |
| **Phase 22** | **Nintendo 3DS** *(Old + New 3DS)* | `sys-3ds` / `wasmulator-3ds.wasm` | `32` (`3ds`) | `7` (`SHADER_3DS_PICA200`) | Extends `cpu-arm` (**ARMv6K ARM11 MPCore + VFPv2**) | **≤ 14.0 ms** (60fps) | Best-effort + deterministic boot (Rewind opt-in) | ≤ 2.2 MiB |
| **Phase 23** | **Nintendo GameCube** *(Standalone; Wii out of scope)* | `sys-gc` / `wasmulator-gc.wasm` | `33` (`gc`) | `8` (`SHADER_GC_GX`) | New **`crates/chips/cpu-ppc`** (PowerPC 750CXe Gekko + Paired Singles) | **≤ 14.0 ms** (60fps) | Best-effort + deterministic boot (Rewind opt-in) | ≤ 2.0 MiB |
| **Phase 24** | **PlayStation 2** | `sys-ps2` / `wasmulator-ps2.wasm` | `34` (`ps2`) | `9` (`SHADER_PS2_GS`) | New **`crates/chips/cpu-mips-ee`** (MIPS64 R5900 EE + 128-bit MMI + VU0/VU1) + reused `cpu-mips-r3000a` IOP | **≤ 14.0 ms** (60fps) | Best-effort + deterministic boot (Rewind opt-in) | ≤ 2.4 MiB |
| **Phase 25** | **PlayStation Vita** | `sys-vita` / `wasmulator-vita.wasm` | `35` (`vita`) | `10` (`SHADER_VITA_GXM`) | Extends `cpu-arm` (**ARMv7-A Cortex-A9 + NEON**) | **≤ 14.0 ms** (60fps) | Best-effort + deterministic boot (**WASM Rewind default Off** to prevent tab OOM) | ≤ 2.6 MiB |

Detailed specifications for all 30 Post-v1 systems (9 implemented in Phases 6–13; 21 remaining drafted for Phases 14–25) live in [`docs/systems/`](systems/README.md) (Wave 1: `gba.md`, `gb.md`, `psx.md`, `pce.md`, `pc88.md`, `md.md`, `sms.md`, `x68k.md`, `pc98.md`, `n64.md`, `dc.md`; Wave 2: `saturn.md`, `32x.md`, `neogeo.md`, `cps.md`, `ws.md`, `ngp.md`, `vb.md`, `dos.md`, `fmtowns.md`, `mcd.md`, `c64.md`, `amiga.md`, `coleco.md`, `atari.md`, `lynx.md`; Wave 3: `3ds.md`, `gc.md`, `ps2.md`, `vita.md`).

---

### Phase 6: Game Boy Advance (`sys-gba`, `SystemId = 6`) *(Complete)*

- **Goal**: Reuse the 100%-verified `cpu-arm` (ARM7TDMI ARMv4T) core to ship a high-speed GBA engine and validate `SystemId` extensibility beyond the v1 5-system set.
- **Scope**: ARM7TDMI @ 16.78 MHz, scanline PPU (Modes 0–5, affine BG/OBJ, windows, color effects, LCD gamma), 4-ch DMG PSG + dual Direct Sound FIFO DMA, 4 DMA channels & timers, SRAM/EEPROM/Flash-64K/128K + RTC save auto-detect, **clean-room HLE BIOS default + optional BYO BIOS (`gba-bios`)**, GameShark/Action Replay cheats.
- **Exit Gate**: `jsmolka/gba-tests` & open GBA PPU/DMA/timer/APU suites pass; Web Worker **≤ 3.0 ms**, CLI **≥ 15× realtime**, gzipped `.wasm` **≤ 400 KiB**, bit-exact 2D determinism, SaveState/Rewind/Movie/TUI/compliance green.

### Phase 7: Game Boy & Game Boy Color (`sys-gb`, `SystemId = 7`) *(Complete)*

- **Goal**: Complete the 8-bit/32-bit portable lineage with a dedicated clean-room Sharp SM83 core.
- **Scope**: `crates/chips/cpu-sm83` (`no_std`, `forbid(unsafe_code)`), DMG/CGB PPU (scanline + mid-line catch-up, CGB double-speed, LCD color correction & DMG palettes), 4-ch APU (length/envelope/sweep/wave/LFSR), MBC1/2/3(+RTC)/5/HuC1/MMM01, optional BYO boot ROMs (`gb-boot`, `gbc-boot`) with instant clean-room fast-boot default, Game Genie/GameShark cheats.
- **Exit Gate**: `SingleStepTests/sm83` 100% pass; open Blargg/Mooneye/SameSuite/acid2 test ROMs pass; Web Worker **≤ 2.0 ms**, CLI **≥ 30× realtime**, gzipped `.wasm` **≤ 300 KiB**, all platform/compliance gates green.

### Phase 8: PlayStation 1 / PSX (`sys-psx`, `SystemId = 8`) *(Complete)*

- **Goal**: Establish the shared optical CD-ROM/CHD streaming layer and extend `WGP1` 3D rendering to classic 32-bit polygon hardware.
- **Scope**: `crates/chips/cdrom-drive` (`.cue/.bin`, **`.chd`** compressed hunk streaming over `BlockStorage`/OPFS, Mode 2/XA ADPCM & Red Book CD-DA audio streaming), `crates/chips/cpu-mips-r3000a` + `simd128`-accelerated GTE, 24-ch SPU ADPCM + reverb, MDEC, **`SHADER_PSX_3D`** (`1×–4×` scaling, optional PGXP sub-pixel correction, VRAM virtual RTT), dual Memory Cards (OPFS persisted), **clean-room HLE BIOS default + optional BYO BIOS (`psx-bios`)**, Digital/DualShock analog pad.
- **Exit Gate**: Open PSX CPU/GTE/GPU/SPU/CD-ROM test suites pass; 3D Dual Determinism (`GpuCommandBuffer` bit-exact + WebGPU/WebGL2 PSNR parity at `1×` and `2×/4×`); Web Worker **≤ 10.0 ms**, CLI **≥ 5× realtime**, gzipped `.wasm` **≤ 1.2 MiB**, Dirty-Page Rewind/SaveState/Movie/TUI/compliance green.

### Phase 9: PC Engine / TurboGrafx-16, SuperGrafx & CD-ROM² (`sys-pce`, `SystemId = 9`) *(Complete)*

- **Goal**: Deliver 16-bit HuC6280 2D performance and validate `cdrom-drive` reuse across a second optical platform.
- **Scope**: `crates/chips/cpu-huc6280` (65C02 superset + MMU + block transfer + timer), HuC6270 VDC (dual VDC + VPC priority mixer for SuperGrafx) + HuC6260 VCE, 6-ch wavetable PSG, HuCard + Populous/SF2 mappers, **CD-ROM² / Super CD-ROM² / Arcade Card** reusing `cdrom-drive` (`.cue/.bin/.chd`, MSM5205 ADPCM + CD-DA), BYO System Card slot (`pce-syscard`) + clean-room HLE boot stub for homebrew, 2P/6-button pad & BRAM OPFS persistence.
- **Exit Gate**: Open HuC6280 CPU/VDC/PSG/CD-ROM² homebrew suites pass; Web Worker **≤ 4.0 ms**, CLI **≥ 15× realtime**, gzipped `.wasm` **≤ 450 KiB**, bit-exact 2D determinism & all platform/compliance gates green.

### Phase 10: NEC PC-8801 (`sys-pc88`, `SystemId = 10`) *(Complete)*

- **Goal**: Open the classic Japanese retro PC wave by reusing `cpu-z80` and MSX computer I/O while introducing shared Yamaha OPN FM, NEC μPD765 FDC, embedded permissive JIS Kanji font, and full clean-room HLE BIOS support.
- **Scope**: Dual `cpu-z80` (Main 4/8 MHz + FDD Sub-CPU), **`crates/chips/sound-opn`** (unified clean-room Yamaha 4-op FM core covering **YM2203 OPN / YM2608 OPNA / YM2612 OPN2** + SSG reusing `sound-psg` + ADPCM/rhythm), **`fdc-disk` NEC μPD765A** + writable `.d88` floppy persistence, **`crates/chips/jis-font`** (compressed Public-Domain/MIT/CC0 16×16 JIS Kanji bitmap table embedded directly inside `.wasm`), PC-8801mkII SR / MA V1/V2/N88 modes (640×200 / 640×400, hardware ALU), **full clean-room HLE N88-BASIC/Disk-BIOS** (boots substantial commercial software without proprietary ROMs) + optional BYO BIOS/Kanji slots (`pc88-n88`, `pc88-n88-0..3`, `pc88-disk`, `pc88-kanji`), JIS/Intl keyboard + mouse + cassette.
- **Exit Gate**: `sound-opn` & μPD765A unit/golden tests + open PC-8801/Z80/OPN test suites + functional-category local QA checklist pass; `.d88` R/W OPFS persistence verified; Web Worker **≤ 4.0 ms**, CLI **≥ 15× realtime**, gzipped `.wasm` **≤ 700 KiB** (incl. embedded JIS font), all gates green.

### Phase 11: Sega Mega Drive / Genesis (`sys-md`, `SystemId = 11`) & Independent Master System / Game Gear (`sys-sms`, `SystemId = 12`) *(Complete)*

- **Goal**: Build and battle-test `crates/chips/cpu-m68k` on a deterministic console target while shipping an independent `sys-sms` module from existing Z80/OPLL/VDP lineage.
- **Scope**:
  - **Shared Silicon**: **`crates/chips/cpu-m68k`** (Motorola 68000, `no_std`, `forbid(unsafe_code)`, exact prefetch/exception/bus cycles) + **`crates/chips/sound-sn76489`** (DCSG PSG).
  - **`sys-md` (`wasmulator-md.wasm`)**: `cpu-m68k` @ 7.67 MHz + `cpu-z80` @ 3.58 MHz, scanline VDP (Planes A/B/Window, 80 sprites, H-scroll, Shadow/Highlight, DMA/FIFO), **`sound-opn` YM2612 (OPN2)** + `sound-sn76489`, 3/6-button 2P/4P pads, SRAM/EEPROM/SSF2/SVP mappers, Game Genie/PAR cheats.
  - **`sys-sms` (`wasmulator-sms.wasm`, independent)**: `cpu-z80` + SMS VDP (Mode 4 + TMS9918A compat + Game Gear 12-bit RGB & stereo) + `sound-sn76489` + `sound-opll` (FM Sound Unit), Sega/Codemasters/Korean mappers, optional BYO BIOS.
- **Exit Gate**: `SingleStepTests/m68000` 100% pass; open Mega Drive (68k/VDP/DMA/YM2612/Z80) and SMS/GG open test ROM suites + local QA checklists pass; Web Worker **≤ 4.0 ms** (`sys-md`) / **≤ 2.0 ms** (`sys-sms`), CLI **≥ 15×** (`sys-md`) / **≥ 25×** (`sys-sms`), gzipped `.wasm` **≤ 450 KiB** (`sys-md`) / **≤ 300 KiB** (`sys-sms`), all gates green.

### Phase 12: Sharp X68000 / X68030 (`sys-x68k`, `SystemId = 13`) *(Complete)*

- **Goal**: Extend the battle-tested `cpu-m68k` crate to full MC68030 (MMU + MC68881/68882 FPU), ship a self-contained X68000/X68030 engine with full clean-room HLE IPL/IOCS + embedded JIS font, and establish shared Copy-on-Write OPFS HDD persistence.
- **Scope**: `cpu-m68k` (68000 @ 10/16 MHz XVI + **full MC68030 32-bit ISA, PMMU, caches & MC68881/68882 FPU**), **`crates/chips/sound-opm`** (YM2151) + MSM6258 ADPCM, X68000 CRTC / Video Controller (text + 4-layer graphics + 128 sprites/BG + priority/blending), MFP (MC68901), HD63450 DMAC, SCC/RTC, `fdc-disk` μPD765A (`.xdf`/`.dim`), **Copy-on-Write OPFS SASI/SCSI HDD overlay (`.hdf`/`.hds`)**, **full clean-room HLE IPL/IOCS + embedded `jis-font`** + optional BYO IPL/CGROM slots (`x68k-ipl`, `x68k-cgrom`), JIS/Intl keyboard + mouse + 2P joystick.
- **Exit Gate**: MC68000/MC68030/FPU & `sound-opm` & X68000/X68030 hardware suites + local QA checklist pass; `.xdf`/`.dim` and CoW OPFS HDD R/W persistence verified; Web Worker **≤ 10.0 ms**, CLI **≥ 8× realtime**, gzipped `.wasm` **≤ 1.2 MiB** (incl. embedded JIS font), all gates green.

### Phase 13: NEC PC-9801 / PC-9821 (`sys-pc98`, `SystemId = 14`) *(Complete)*

- **Goal**: Complete the Japanese retro PC trilogy with full V30/286/Win95-class 80386 protected mode + paging + x87 FPU, full clean-room HLE BIOS + embedded JIS font, and proven OPN/μPD765/CoW-HDD infrastructure.
- **Scope**: **`crates/chips/cpu-x86`** (8086/NEC V30 → 80286 → **Win95-class 80386 protected mode, paging/MMU, x87 FPU**, `BlockExecutor` IR cache + Stage 2 **`core/jit-wasm`** escalation), dual μPD7220 GDC (text + 16-color 640×400 EGC/GRCG + **PC-9821 256-color PEGC**), i8259A PIC / i8253 PIT / i8237 DMA, **`sound-opn`** (PC-9801-26K YM2203 & PC-9801-86 YM2608 + CS4231 PCM), `fdc-disk` μPD765A (`.fdi`/`.d88`/`.hdm`), **CoW OPFS IDE/SASI HDD overlay (`.hdi`/`.nhd`)**, **full clean-room HLE BIOS (`INT 18h/19h/1Bh/1Ch`+) + embedded `jis-font`** + optional BYO BIOS/Font/Sound ROM slots (`pc98-bios`, `pc98-font`, `pc98-sound`), JIS/Intl keyboard + bus mouse.
- **Exit Gate**: `SingleStepTests/8088`, `8086`, `80286`/`80386` + x87 suites pass; open PC-9801/9821 GDC/PEGC/OPN/FDC/HDD suites + local QA checklist pass; Web Worker **≤ 14.0 ms**, CLI **≥ 5× realtime**, gzipped `.wasm` **≤ 1.7 MiB** (incl. embedded JIS font), Dirty-Page Rewind/SaveState/Movie/TUI/compliance green.

### Phase 14: Nintendo 64 (`sys-n64`, `SystemId = 15`) *(Planned)*

- **Goal**: Scale MIPS + `core/jit-wasm` to 64-bit MIPS III and ship **both WebGPU Compute parallel LLE RDP and HLE RSP/RDP** in a single clean-room engine.
- **Scope**: **`crates/chips/cpu-mips-vr4300i`** (64-bit MIPS III VR4300i @ 93.75 MHz + COP0 TLB + FPU, `BlockExecutor` Stage 1 IR → Stage 2 **`core/jit-wasm`**), **full LLE RSP** (`simd128` vector unit) + **HLE RSP** fast path, **WebGPU Compute parallel LLE RDP** (pixel-exact RDRAM effects + 1×–4× compute scaling) + **HLE `SHADER_N64_RDP`** (`1×–4×` scaling, also serving as approximate **WebGL2 fallback**), AI/SI/PI/VI/RI, clean-room HLE PIF boot (zero proprietary CIC/PIF ROMs), 4K/16K EEPROM + SRAM + FlashRAM + Controller Pak OPFS persistence, **4P Analog stick + Rumble**, `.z64`/`.n64`/`.v64` auto-byte-swap, GameShark cheats.
- **Exit Gate**: Open N64 CPU/TLB/FPU/RSP/RDP test ROM suites (`n64-systemtest`, `peterlemon`, `libdragon` suites) + local QA checklist pass; 3D Dual Determinism (`GpuCommandBuffer` / LLE RDP RDRAM parity; WebGPU first-class + WebGL2 approximate fallback verified); Web Worker **≤ 14.0 ms**, CLI **≥ 3× realtime**, gzipped `.wasm` **≤ 1.5 MiB**, Dirty-Page Rewind/SaveState/Movie/TUI/compliance green.

### Phase 15: Sega Dreamcast (`sys-dc`, `SystemId = 16`) *(Planned)*

- **Goal**: Deliver the flagship high-clock 3D finale uniting `cpu-arm`, `.chd` optical streaming, `core/jit-wasm`, and WebGPU tile-based OIT rendering.
- **Scope**: **`crates/chips/cpu-sh4`** (Hitachi SH-4 @ 200 MHz + `simd128` 4×4 matrix/vector FPU, `BlockExecutor` Stage 1 IR → Stage 2 **`core/jit-wasm`**), Holly/PowerVR2 CLX2 tile-based 3D emitter targeting **`SHADER_DC_PVR2`** (**WebGPU first-class** `1×–4×` scaling + per-pixel OIT translucent sorting + modifier volumes + VRAM Virtual RTT; **approximate WebGL2 fallback**), AICA sound system reusing **`crates/chips/cpu-arm` (ARM7DI)** + 64-ch ADPCM/PCM DSP, GD-ROM streaming reusing **`cdrom-drive` (`.gdi`/`.chd`)**, Maple Bus (**4P Analog + analog L/R triggers + Rumble + VMU OPFS persistence & `display_id = 1` 48×32 LCD**), **clean-room HLE BIOS default + optional BYO BIOS/Flash (`dc-bios`, `dc-flash`)**.
- **Exit Gate**: SH-4 CPU/FPU/MMU unit suites & open KallistiOS/Dreamcast homebrew/PVR2/AICA suites + local QA checklist pass; 3D Dual Determinism (WebGPU first-class + WebGL2 approximate fallback verified); Web Worker **≤ 14.0 ms**, CLI **≥ 3× realtime**, gzipped `.wasm` **≤ 1.8 MiB**, Dirty-Page Rewind/SaveState/Movie/TUI/compliance green.

### Phase 16: Sega Saturn (`sys-saturn`, `SystemId = 17`) & Independent Sega 32X (`sys-32x`, `SystemId = 30`) *(Planned)*

- **Goal**: Open Post-v1 Wave 2 by introducing reusable dual Hitachi SH-2 silicon (`cpu-sh2`), extending `WGP1` 3D rendering to quad/distorted-sprite VDP1 hardware paired with multi-layer VDP2 backgrounds for Sega Saturn, and immediately co-delivering **Sega 32X (`sys-32x`)** as an independent `.wasm` module reusing `sys-md` + `cpu-sh2` so base `wasmulator-md.wasm` (≤ 450 KiB) stays lean.
- **Scope**:
  - **`sys-saturn` (`wasmulator-saturn.wasm`)**: **`crates/chips/cpu-sh2`** (dual Hitachi SH-2 @ 28.63 MHz, `no_std`, `forbid(unsafe_code)`, `BlockExecutor` Stage 1 IR+SIMD → optional Stage 2 **`core/jit-wasm`** / Cranelift **`core/jit-native`**), SCU DMA/DSP + SMPC, SCSP 32-ch FM/PCM DSP reusing **`crates/chips/cpu-m68k`** (Motorola 68EC000 @ 11.3 MHz), VDP1 quad/distorted-sprite/Gouraud/mesh renderer targeting **`SHADER_SATURN_VDP1`** (`ShaderPipelineId = 6`, WebGPU primary + WebGL2 fallback + host `wgpu`, `1×–4×` scaling, framebuffer Virtual RTT) + VDP2 (NBG0–3, RBG0/RBG1 rotation & line scroll, color calculation, windowing, priority mixer), CD-ROM Block reusing **`cdrom-drive`** (`.cue/.bin/.chd` + CD-DA), Backup RAM + 1 MiB / 4 MiB Cartridge RAM/Backup Expansion (OPFS persisted), 2P 6-button + 3D Control Pad (128B `InputFrame` analog stick + L/R triggers), **clean-room HLE BIOS default + optional local BYO BIOS (`saturn-bios`; zero Saturn BIOS ROMs in Git)**.
  - **`sys-32x` (`wasmulator-32x.wasm`, independent module)**: Reuses Phase 11 **`sys-md` core library** (`cpu-m68k` @ 7.67 MHz + `cpu-z80` + MD VDP + `sound-opn` YM2612 + `sound-sn76489`) + Phase 16 **`crates/chips/cpu-sh2`** (Dual Hitachi SH-2 @ 23.01 MHz, Master/Slave COMM registers & FIFO DMA) + 32X VDP framebuffer overlay (Packed Pixel, Direct Color 15-bit, RLE modes, hardware line table & priority bit mixing with MD VDP) + dual-channel 32X PWM audio → 16-tap+ SIMD Sinc DRC; `.32x`, SRAM/EEPROM OPFS persistence, 2P/4P 3/6-button pads, **clean-room HLE boot + optional local BYO 32X boot ROMs (`32x-g`, `32x-m`, `32x-s`; zero 32X BIOS ROMs in Git)**.
- **Exit Gate**: SH-2 CPU/cache/SCU DSP unit suites & open Saturn homebrew (libyaul/Jo Engine) VDP1/VDP2/SCSP/CD-ROM suites + open Sega 32X SH-2/VDP/PWM test suites + local QA checklists pass; 3D Dual Determinism on Saturn (`GpuCommandBuffer` bit-exact + WebGPU/WebGL2 PSNR parity at `1×` and `2×/4×`) and 2D bit-exact determinism on `sys-32x`; Web Worker **≤ 14.0 ms** (`sys-saturn`) / **≤ 6.0 ms** (`sys-32x`), CLI **≥ 3×** (`sys-saturn`) / **≥ 10×** (`sys-32x`), gzipped `.wasm` **≤ 1.6 MiB** (`sys-saturn`) / **≤ 600 KiB** (`sys-32x`), Dirty-Page Rewind/SaveState/Movie/TUI/compliance green.

### Phase 17: SNK Neo Geo (`sys-neogeo`, `SystemId = 18`) & Capcom CPS-1 / CPS-2 (`sys-cps`, `SystemId = 19`) *(Planned)*

- **Goal**: Deliver flagship 16-bit arcade hardware with maximum reuse of `cpu-m68k`, `cpu-z80`, `sound-opn`, and `sound-opm` while adding shared OKI MSM6295 ADPCM and YM2610 support under strict zero-crypto-key clean-room policy.
- **Scope**:
  - **`sys-neogeo` (`wasmulator-neogeo.wasm`)**: Reuses **`cpu-m68k`** (68000 @ 12 MHz), **`cpu-z80`** (4 MHz), and **`sound-opn`** extended with **YM2610** (4-ch 4-op FM + 3-ch SSG + 6-ch ADPCM-A + 1-ch delta-T ADPCM-B); LSPC2 sprite engine (320×224 / 304×224, 380 sprites/frame, 96/scanline, hardware X/Y shrink tables, Fix layer, auto-animation, scanline IRQs); AES/MVS profiles, `FileReaderSync`/OPFS LRU streaming for `>64 MiB` ROM sets, strictly unencrypted P/C/S/M/V/`.neo` sets (**zero proprietary decryption keys in Git or BYO**), Memory Card / MVS NVRAM OPFS persistence, **clean-room HLE BIOS stub + optional local BYO BIOS (`neogeo-bios`; zero BIOS ROMs in Git)**.
  - **`sys-cps` (`wasmulator-cps.wasm`)**: Reuses **`cpu-m68k`** (68000 @ 10/12/16 MHz), **`cpu-z80`** (3.58/8 MHz), and **`sound-opm`** (YM2151) + new **`crates/chips/sound-okim6295`** (4-ch ADPCM) + **clean-room HLE QSound** (16-ch PCM + spatial pan/echo DSP; **zero proprietary QSound DSP ROMs**); CPS-A/CPS-B & CPS-2 PPU (384×224, Scroll 1/2/3 with rowscroll, Object sprites, starfield, priority masks, **optional 90°/270° TATE vertical screen rotation**); strictly unencrypted / decrypted ROM sets only (**zero CPS-2/Kabuki XOR keys in Git or BYO**), 2P/4P 6-button arcade controls + Coin/Start/Service (128B `InputFrame`), EEPROM/NVRAM OPFS persistence.
- **Exit Gate**: YM2610 & `sound-okim6295` unit/golden suites + open Neo Geo (LSPC2/YM2610/Z80) and CPS-1/CPS-2 (PPU/rowscroll/sound) homebrew suites + local QA checklists pass; bit-exact 2D determinism verified; Web Worker **≤ 4.0 ms**, CLI **≥ 15× realtime**, gzipped `.wasm` **≤ 500 KiB** each (`sys-neogeo` and `sys-cps`), Rewind/SaveState/Movie/TUI/compliance green.

### Phase 18: WonderSwan / Color (`sys-ws`, `SystemId = 20`), Neo Geo Pocket / Color (`sys-ngp`, `SystemId = 21`) & Nintendo Virtual Boy (`sys-vb`, `SystemId = 22`) *(Planned)*

- **Goal**: Complete the 16/32-bit portable catalog by reusing `cpu-x86` (V30MZ), `cpu-z80`, and `sound-sn76489`, introducing clean-room `cpu-tlcs900h` and `cpu-v810`, and shipping dynamic TATE rotation and stereoscopic 3D presentation modes.
- **Scope**:
  - **`sys-ws` (`wasmulator-ws.wasm`)**: Reuses **`cpu-x86`** NEC V30MZ @ 3.072 MHz; scanline PPU (`224×144` @ 75.47 Hz, 2 BG layers, 128 sprites, windowing, Mono 8-shade & WSC 4096-color planar/packed modes, **dynamic Horizontal ↔ Vertical 90° TATE screen & dual-D-pad `X1–X4`/`Y1–Y4` input rotation**); 4-ch wavetable + noise + Hyper Voice stereo DMA audio; Bandai 2001/2003 mappers + SRAM/EEPROM/RTC OPFS persistence (`.ws`/`.wsc`), clean-room direct boot + optional BYO boot ROM (`ws-boot`).
  - **`sys-ngp` (`wasmulator-ngp.wasm`)**: New Tier 1 **`crates/chips/cpu-tlcs900h`** (Toshiba TLCS-900H @ 6.144 MHz, `no_std`, `forbid(unsafe_code)`) + reused **`cpu-z80`** (3.072 MHz) + **`sound-sn76489`** (T6W28 dual-PSG stereo variant + dual 8-bit DACs); K1GE/K2GE PPU (`160×152`, 4096 colors, 2 scroll planes, 64 sprites, windowing, LCD color correction); Toshiba/AMD Flash cartridge saves persisted to OPFS (`.ngp`/`.ngc`), **clean-room HLE BIOS default + optional local BYO BIOS (`ngp-bios`)**.
  - **`sys-vb` (`wasmulator-vb.wasm`)**: New Tier 1 **`crates/chips/cpu-v810`** (NEC V810 32-bit RISC @ 20 MHz, `no_std`, `forbid(unsafe_code)`, bitstring & FPU ops); VIP dual-eye `384×224` @ 50.27 Hz (32 worlds: normal/affine/h-bias/OBJ, 4-level brightness + column-table timing, configurable **2D Monochrome Red/Grayscale**, **Red/Cyan Anaglyph 3D**, and **Side-by-Side 3D** display modes); VSU 6-ch wavetable/sweep/modulation/noise stereo audio; dual D-pad (`L-Pad`/`R-Pad` + `A/B/L/R/Start/Select` via 128B `InputFrame`), `.vb`, battery SRAM OPFS persistence (no BIOS required).
- **Exit Gate**: `cpu-tlcs900h`, `cpu-v810`, and V30MZ instruction test suites + open WonderSwan/NGP/Virtual Boy homebrew suites + local QA checklists pass; bit-exact 2D determinism verified; Web Worker **≤ 2.0 ms** (`sys-ws`) / **≤ 3.0 ms** (`sys-ngp`, `sys-vb`), CLI **≥ 25×** (`sys-ws`) / **≥ 20×** (`sys-ngp`) / **≥ 15×** (`sys-vb`), gzipped `.wasm` **≤ 350 KiB** (`sys-ws`) / **≤ 400 KiB** (`sys-ngp`, `sys-vb`), all gates green.

### Phase 19: IBM PC / MS-DOS (`sys-dos`, `SystemId = 23`), Fujitsu FM Towns (`sys-fmtowns`, `SystemId = 24`) & Independent Sega Mega-CD / Sega CD (`sys-mcd`, `SystemId = 31`) *(Planned)*

- **Goal**: Maximize reuse of Phase 13 `cpu-x86`, `core/jit-wasm`, `cdrom-drive`, `fdc-disk`, `jis-font`, and CoW OPFS HDD infrastructure to ship classic x86 PC/DOS and complete the Japanese Big-4 Retro PCs (PC-8801, X68000, PC-9801, FM Towns), while immediately reusing the newly introduced **`sound-rf5c68`** alongside `sys-md` and `cdrom-drive` to co-deliver **Sega Mega-CD / Sega CD (`sys-mcd`)** as an independent `.wasm` module (keeping base `wasmulator-md.wasm` ≤ 450 KiB lean).
- **Scope**:
  - **`sys-dos` (`wasmulator-dos.wasm`)**: Reuses **`cpu-x86`** (8086/286/386DX + x87 FPU + Stage 2 `core/jit-wasm` / Cranelift `core/jit-native`), **`fdc-disk`** μPD765A (`.img`/`.ima`), **CoW OPFS IDE HDD overlay** (`.img`/`.vhd`), **`cdrom-drive`** (`.cue/.bin/.chd` + CD-DA), and **`sound-opl4`** (AdLib OPL2 / Sound Blaster Pro OPL3 FM) + Sound Blaster 16 DSP (8/16-bit DMA PCM) + PIT PC Speaker + optional MPU-401 stub; CGA/EGA/VGA (Mode 13h 320×200, Mode X, 80×25 text with permissive CP437 bitmap font) + **SVGA VESA VBE 2.0** (up to 640×480 / 800×600 256-color linear framebuffer); **full clean-room HLE BIOS & DOS Kernel (`INT 10h/13h/15h/16h/21h` + EMS/XMS/DPMI/MSCDEX)** plus optional BYO BIOS & bootable DOS media; full PC keyboard matrix, PS/2/Serial mouse, 2P Gameport joystick.
  - **`sys-fmtowns` (`wasmulator-fmtowns.wasm`)**: Reuses **`cpu-x86`** (80386DX @ 16–33 MHz + x87 + Stage 2 `core/jit-wasm` / Cranelift `core/jit-native`), **`cdrom-drive`** (CD-ROM boot `.cue/.bin/.chd` + CD-DA), **`sound-opn`** (YM2612 OPN2), **`fdc-disk`** μPD765A (`.bin`/`.d88`/`.fdi`), **`jis-font`**, and **CoW OPFS SCSI HDD overlay** (`.hdi`/`.hd0`) + new Tier 1 **`crates/chips/sound-rf5c68`** (Ricoh 8-ch PCM, `no_std`, `forbid(unsafe_code)`, shared with `sys-mcd`); dual-layer FM Towns CRTC (up to 640×480, 16/256/32768 colors, independent page zoom & priority) + 1024-sprite engine (`128 KiB` sprite RAM); **full clean-room HLE Towns BIOS / Towns OS boot stub + embedded `jis-font`** + optional local BYO ROM slots (`fmtowns-sys`, `fmtowns-dos`, `fmtowns-f20`, `fmtowns-fnt`; zero FM Towns ROMs in Git); JIS/Intl keyboard + 2P 6-button Towns Pad + mouse.
  - **`sys-mcd` (`wasmulator-mcd.wasm`, independent module)**: Reuses Phase 11 **`sys-md` core library** (`cpu-m68k` + `cpu-z80` + MD VDP + `sound-opn` YM2612 + `sound-sn76489`) + second **`cpu-m68k`** Sub-CPU @ 12.5 MHz + Phase 8 **`crates/chips/cdrom-drive`** (`.cue/.bin/.chd` + CD-DA + CDC/CDD) + Phase 19 **`crates/chips/sound-rf5c68`** (Ricoh 8-ch PCM) + Mega-CD ASIC graphics rotation/scaling stamp engine (Word RAM 1M/2M mode, affine stamp map blitter); Internal Backup RAM (8 KiB) + Backup RAM Cartridge (128 KiB) OPFS persisted, **clean-room HLE CD boot stub + optional local BYO Mega-CD BIOS (`mcd-bios-jp`, `mcd-bios-us`, `mcd-bios-eu`; zero Mega-CD BIOS ROMs in Git)**.
- **Exit Gate**: `sound-rf5c68` unit/golden tests + `cpu-x86`/`cpu-m68k` regressions + open DOS (VGA/VBE/SB16/HLE `INT 21h`), FM Towns (CRTC/sprite/CD-ROM/RF5C68/YM2612), and Mega-CD (Sub-68k/ASIC/RF5C68/CD-ROM) homebrew suites + local QA checklists pass; CoW OPFS HDD and Mega-CD Backup RAM persistence verified; 2D bit-exact determinism verified; Web Worker **≤ 12.0 ms** (`sys-dos`) / **≤ 14.0 ms** (`sys-fmtowns`) / **≤ 6.0 ms** (`sys-mcd`), CLI **≥ 5×** (`sys-dos`, `sys-fmtowns`) / **≥ 10×** (`sys-mcd`), gzipped `.wasm` **≤ 1.4 MiB** (`sys-dos`) / **≤ 1.7 MiB** (`sys-fmtowns` incl. embedded `jis-font`) / **≤ 650 KiB** (`sys-mcd`), all gates green.

### Phase 20: Commodore 64 (`sys-c64`, `SystemId = 25`) & Commodore Amiga 500 / 1200 (`sys-amiga`, `SystemId = 26`) *(Planned)*

- **Goal**: Bring iconic Western 8-bit and 16/32-bit home computers to wasmulator by reusing `cpu-6502`, `cpu-m68k` (68000 + 68020), and CoW OPFS HDD overlays while introducing clean-room SID analog filter synthesis (`sound-sid`).
- **Scope**:
  - **`sys-c64` (`wasmulator-c64.wasm`)**: Reuses **`cpu-6502`** (MOS 6510 @ 0.985 MHz PAL / 1.023 MHz NTSC with `$00`/`$01` memory banking port); VIC-II scanline/badline-accurate PPU (`320×200` hires / `160×200` multicolor, 8 sprites, border open/FLP/raster IRQ); new Tier 1 **`crates/chips/sound-sid`** (MOS 6581 & 8580 3-voice oscillators + clean-room analog multimode filter, `no_std`, `forbid(unsafe_code)`); dual CIA 6526 timers/I/O; IEC 1541 floppy/tape/cartridge (`.d64`/`.g64` OPFS R/W, `.t64`/`.tap`, `.prg` instant inject, `.crt` Ocean/EasyFlash/Magic Desk/Action Replay); **clean-room HLE Kernal/BASIC + optional local BYO ROMs (`c64-kernal`, `c64-basic`, `c64-chargen`, `c64-1541`; zero C64 ROMs in Git)**; C64 keyboard matrix + 2P joysticks + 1351 mouse.
  - **`sys-amiga` (`wasmulator-amiga.wasm`)**: Reuses **`cpu-m68k`** (MC68000 @ 7.09/7.16 MHz A500 OCS/ECS + **MC68020 @ 14.18 MHz A1200 AGA**); Agnus/Alice (Copper display-list coprocessor + 4-channel Blitter with minterms & line draw), Denise/Lisa (up to 6/8 bitplanes, Dual Playfield, HAM6/HAM8, EHB, 8 sprites, 320×256..640×512 interlaced, 12-bit OCS / 24-bit AGA palette), Paula (4-ch 8-bit DMA stereo audio + volume/period modulation + floppy MFM DMA), dual CIA 8520; writable `.adf` floppies (up to 4 drives, OPFS persisted), `.hdf` IDE/SCSI HDD via **Phase 12 CoW OPFS overlay**; **clean-room HLE Kickstart boot stub + optional local BYO Kickstart ROM (`amiga-kickstart`; zero Amiga ROMs in Git)**; Amiga keyboard + mouse + 2P joystick/CD32 pad.
- **Exit Gate**: `sound-sid` golden filter tests + `cpu-6502`/`cpu-m68k` regressions + open C64 (Lorenz/VICE VIC-II/CIA/SID) and Amiga (OCS/ECS/AGA Copper/Blitter/Paula/CIA) test suites + local QA checklists pass; `.d64`/`.adf` and CoW OPFS `.hdf` persistence verified; Web Worker **≤ 3.0 ms** (`sys-c64`) / **≤ 6.0 ms** (`sys-amiga` OCS/ECS, **≤ 10.0 ms** AGA), CLI **≥ 20×** (`sys-c64`) / **≥ 10×** (`sys-amiga`), gzipped `.wasm` **≤ 400 KiB** (`sys-c64`) / **≤ 750 KiB** (`sys-amiga`), all gates green.

### Phase 21: ColecoVision (`sys-coleco`, `SystemId = 27`), Atari 2600 / 7800 (`sys-atari`, `SystemId = 28`) & Atari Lynx (`sys-lynx`, `SystemId = 29`) *(Planned)*

- **Goal**: Close Post-v1 Wave 2 (bringing wasmulator to 31 independent `.wasm` systems ahead of Wave 3 Next-Gen 3D) with 100% reused Tier 1 CPU/sound silicon (`cpu-z80`, `cpu-6502`, `sound-sn76489`, `sound-psg`), covering classic 8-bit consoles and Atari's 16-bit handheld *(Sega SG-1000 is already covered inside Phase 11 `sys-sms` via its `Sg1000` profile — see [`docs/systems/sms.md`](systems/sms.md))*.
- **Scope**:
  - **`sys-coleco` (`wasmulator-coleco.wasm`)**: 100% reused Tier 1 silicon — **`cpu-z80`** (@ 3.579545 MHz) + TMS9918A VDP (`256×192`, Phase 2/11 lineage) + **`sound-sn76489`** + optional **Super Game Module** (`sound-psg` AY-3-8910 + 32 KiB RAM); MegaCart bankswitching + EEPROM saves (OPFS), 2P Joystick + 12-key numeric keypad (`0–9, *, #` mapped via 128B `InputFrame`), `.col`, **clean-room HLE BIOS default + optional local BYO BIOS (`coleco-bios`; zero Coleco BIOS ROMs in Git)**.
  - **`sys-atari` (`wasmulator-atari.wasm`)**: Unified clean-room engine reusing **`cpu-6502`** (6507 @ 1.19 MHz for 2600; 6502C SALLY @ 1.79 MHz with halt/DMA for 7800); **Atari 2600** color-clock-accurate TIA ("racing the beam" playfield, 2 players, 2 missiles, ball, hardware collision latches, 2-ch polynomial audio) + RIOT 6532 + major bankswitching (`2K/4K`, `F8`, `F6`, `F4`, `FE`, `E0`, `3F`, `FA`, `DPC`/`DPC+`); **Atari 7800** MARIA display-list object renderer (160A/B, 320A/B/C/D, 256-color NTSC/PAL palette) + `.a78` header/mappers + optional cartridge **POKEY** (`$4000`/`$0450`) & High Score Cart OPFS persistence; 2P Joystick / Paddle / 2-button 7800 controls, `.a26`/`.bin`/`.a78`, zero BIOS required (optional BYO `a7800-bios`).
  - **`sys-lynx` (`wasmulator-lynx.wasm`)**: Reuses **`cpu-6502`** (65SC02 Mikey @ 4 MHz); Suzy hardware sprite engine (arbitrary scaling, tilting, stretching, collision buffer, 16×16 hardware multiply/divide math unit) + Mikey `160×102` 12-bit LCD (4096 colors, **dynamic Normal / Left-90° / Right-90° TATE orientation** + LCD color calibration) + 4-ch Mikey LFSR/PCM stereo audio (Lynx II panning); `.lnx`/`.o` loader, cartridge EEPROM save OPFS persistence, **clean-room HLE boot default + optional local BYO Boot ROM (`lynx-boot`; zero Lynx BIOS ROMs in Git)**.
- **Exit Gate**: `cpu-z80` / `cpu-6502` regressions + open ColecoVision, Atari 2600/7800 (TIA/MARIA/POKEY), and Atari Lynx (Suzy/Mikey) test ROM suites + local QA checklists pass; bit-exact 2D determinism verified; Web Worker **≤ 2.0 ms** (`sys-coleco`) / **≤ 3.0 ms** (`sys-atari`, `sys-lynx`), CLI **≥ 30×** (`sys-coleco`) / **≥ 20×** (`sys-atari`, `sys-lynx`), gzipped `.wasm` **≤ 300 KiB** (`sys-coleco`) / **≤ 350 KiB** (`sys-atari`, `sys-lynx`), all gates green.

### Phase 22: Nintendo 3DS — Old & New 3DS (`sys-3ds`, `SystemId = 32`) *(Planned)*

- **Goal**: Open Post-v1 Wave 3 Next-Gen 3D by extending `crates/chips/cpu-arm` to ARMv6K ARM11 MPCore + VFPv2 and bringing Old & New Nintendo 3DS to **BOTH `wasm32` and the 64-bit Local Native Server** (`crates/host/{engine,renderer-wgpu,server}` + Cranelift `crates/core/jit-native`).
- **Scope**: Extends **`crates/chips/cpu-arm`** with **ARMv6K ARM11 MPCore** (Old 3DS 268 MHz 2-core / **New 3DS 804 MHz 4-core**) + VFPv2 FPU + Stage 2 `core/jit-wasm` (Web) / **Cranelift `core/jit-native`** (Local Native Server); TeakLite II audio DSP (clean-room HLE DSP default + optional LLE) → 16-tap+ SIMD Sinc DRC; **PICA200 GPU** targeting **`SHADER_3DS_PICA200`** (`ShaderPipelineId = 7`, `1×–4×` scaling, 6-stage TEV combiner, dynamic vertex/geometry shader microcode → SPIR-V/WGSL transpilation + persistent pipeline cache on Local Native Server, LUT lighting, shadow maps, dual screen `400×240` top + `320×240` bottom touch `display_id = 1`, optional stereoscopic 3D modes); **Clean-Room Horizon OS HLE** (`apt`, `gsp`, `hid`, `fs`, `dsp`, `cfg`, `am`, `ndm`, `ptm`, `y2r`, loopback `soc` stub); Old (`128 MiB` FCRAM) & New 3DS (`256 MiB` FCRAM + **C-Stick `RX/RY` & `ZL/ZR` `LT/RT`** on 128B `InputFrame` + Touch + Mic); virtual SDMC persistence; **strictly decrypted `.3ds`/`.cci`/`.cxi`/`.3dsx` dumps only (zero AES-CTR / boot9 / keyslots in Git or BYO)** + optional local BYO shared system fonts/archives.
- **Exit Gate (Dual Exit Gate)**: ARMv6K/VFPv2 unit suites (bit-identical Stage 1 IR ↔ Cranelift Stage 2) + open 3DS homebrew (`devkitARM`/`libctru`) PICA200/Horizon HLE/DSP suites + local QA checklist pass; 3D Dual Determinism verified; **Local Native Server ≤ 14.0 ms (60fps strict gate)**; **`wasm32` best-effort + deterministic boot (Rewind opt-in)**, gzipped `wasmulator-3ds.wasm` **≤ 2.2 MiB**; SaveState/Movie/TUI/compliance green.

### Phase 23: Nintendo GameCube — Standalone (`sys-gc`, `SystemId = 33`) *(Planned)*

- **Goal**: Introduce clean-room PowerPC 750CXe Gekko (`cpu-ppc`) and Flipper GX 16-stage TEV rendering for **standalone Nintendo GameCube** *(Nintendo Wii is explicitly out of scope — see Section 5)* across **BOTH `wasm32` and the Local Native Server**.
- **Scope**: New Tier 1 **`crates/chips/cpu-ppc`** (`no_std`, `forbid(unsafe_code)`): **PowerPC 750CXe Gekko @ 486 MHz** + Paired Singles SIMD (`simd128` + Stage 2 `core/jit-wasm` / **Cranelift `core/jit-native`**), MMU/BAT, locked L1 cache, write-gather pipe; **Flipper GX GPU** targeting **`SHADER_GC_GX`** (`ShaderPipelineId = 8`, `1×–4×` scaling, 16-stage TEV combiner, EFB/XFB Virtual RTT + async readback, z-textures, bounding box, `640×480` progressive/interlaced); GameCube DSP (clean-room HLE AX/Zelda/Card audio ucode + optional LLE DSP, 16 MiB ARAM, ADPCM) → 48 kHz SIMD Sinc DRC; `.iso`/`.gcm`/`.rvz`/`.ciso`/`.dol` streaming (0-copy `std::fs::File` on Local Native Server + `FileReaderSync`/OPFS LRU in `wasm32`); **4P GameCube Controllers** (Main Stick `LX/LY`, C-Stick `RX/RY`, Analog `L/R` triggers `LT/RT`, Rumble via 128B `InputFrame`); dual Memory Cards (`.raw`/GCI persisted); **clean-room HLE IPL default + optional local BYO IPL (`gc-ipl`; zero proprietary IPL in Git)**.
- **Exit Gate (Dual Exit Gate)**: `cpu-ppc` PowerPC/Paired-Singles unit suites (bit-identical Stage 1 IR ↔ Cranelift Stage 2) + open GameCube (`devkitPPC`/`libogc`) GX/DSP/EXI/DVD homebrew suites + local QA checklist pass; 3D Dual Determinism verified; **Local Native Server ≤ 14.0 ms (60fps strict gate)**; **`wasm32` best-effort + deterministic boot (Rewind opt-in)**, gzipped `wasmulator-gc.wasm` **≤ 2.0 MiB**; SaveState/Movie/TUI/compliance green.

### Phase 24: PlayStation 2 (`sys-ps2`, `SystemId = 34`) *(Planned)*

- **Goal**: Introduce clean-room MIPS64 R5900 Emotion Engine + VU0/VU1 (`cpu-mips-ee`), reuse Phase 8 `cpu-mips-r3000a` as the IOP, and harness host `wgpu` advanced rendering features for the Graphics Synthesizer across **BOTH `wasm32` and the Local Native Server**.
- **Scope**: New Tier 1 **`crates/chips/cpu-mips-ee`** (`no_std`, `forbid(unsafe_code)`): **Emotion Engine MIPS64 R5900 @ 294.912 MHz** + 128-bit MMI SIMD + **VU0 (macro/micro) & VU1** 128-bit vector units + 10-ch DMAC/VIF/GIF/IPU + Stage 2 `core/jit-wasm` / **Cranelift `core/jit-native`**; **IOP (@ 36.864 MHz)** reusing Phase 8 **`crates/chips/cpu-mips-r3000a`** + SIF IPC + **SPU2** (48-ch ADPCM + reverb); **Graphics Synthesizer (`SHADER_PS2_GS`, `ShaderPipelineId = 9`, `1×–4×` scaling)**: 4 MiB eDRAM framebuffer/CLUT reinterpretation, **host `wgpu` first-class** (compute / `framebuffer fetch` / dual-source blending / Virtual RTT) on Local Native Server + approximate WebGPU/WebGL2 fallback in browser; multi-GiB `.iso`/`.chd`/`.cso` DVD/CD streaming (0-copy `std::fs::File` for 4.7 GiB DVDs on Local Native Server); 2P/4P DualShock 2 (analog + Rumble via 128B `InputFrame`); dual 8 MiB Memory Cards persisted; **clean-room HLE boot stub (homebrew `.elf`) + optional local BYO BIOS (`ps2-bios`, recommended for full retail IOP compatibility; zero proprietary BIOS in Git)**.
- **Exit Gate (Dual Exit Gate)**: `cpu-mips-ee` R5900/MMI/VU0/VU1 unit suites (bit-identical Stage 1 IR ↔ Cranelift Stage 2) + open PS2 (`ps2sdk`) EE/VU/GS/IOP/SPU2 homebrew suites + local QA checklist pass; 3D Dual Determinism verified; **Local Native Server ≤ 14.0 ms (60fps strict gate)**; **`wasm32` best-effort + deterministic boot (Rewind opt-in)**, gzipped `wasmulator-ps2.wasm` **≤ 2.4 MiB**; SaveState/Movie/TUI/compliance green.

### Phase 25: PlayStation Vita (`sys-vita`, `SystemId = 35`) *(Planned)*

- **Goal**: Close the 35-system hardware catalog by extending `crates/chips/cpu-arm` to ARMv7-A Cortex-A9 + NEON, adding clean-room `Sce*` OS HLE and PowerVR SGX543MP4+ GXM shader transpilation across **BOTH `wasm32` and the 64-bit Local Native Server**.
- **Scope**: Extends **`crates/chips/cpu-arm`** with **ARMv7-A Cortex-A9** (333–444 MHz, 3 app cores + NEON SIMD) + Stage 2 `core/jit-wasm` (Web) / **Cranelift `core/jit-native`** + OS multi-threading on 64-bit Local Native Server; **PowerVR SGX543MP4+ (`SHADER_VITA_GXM`, `ShaderPipelineId = 10`, `1×–4×` scaling)**: programmable GXM binary shader → SPIR-V/WGSL transpiler + persistent pipeline disk cache, `960×544` qHD OLED/LCD color calibration, **host `wgpu` first-class** on Local Native Server + WebGPU best-effort in browser; **Clean-Room `Sce*` OS HLE**: dynamic PRX/SELF loader, `SceKernelThreadMgr`, `SceSysmem` (`512 MiB` Main RAM + `128 MiB` VRAM), `SceGxm`, `SceDisplay`, `SceCtrl`, `SceTouch` (front/rear), `SceAudioOut`/`SceAtrac`/`SceAvPlayer` (MIT/Apache-2.0 audio + WebCodecs/host video), `SceIofilemgr` (`ux0:` virtual storage), loopback `SceNet` stub; **strictly decrypted `.vpk` / unpacked `.self` / `.elf` homebrew & user-decrypted dumps only (zero Sony F00D / Vita cryptographic keys in Git or BYO)** + optional local BYO user firmware font/shared modules slot.
- **Exit Gate (Dual Exit Gate)**: ARMv7-A/NEON unit suites (bit-identical Stage 1 IR ↔ Cranelift Stage 2) + open Vita (`VitaSDK`) GXM/HLE/audio/input homebrew suites + local QA checklist pass; 3D Dual Determinism verified; **Local Native Server ≤ 14.0 ms (60fps strict gate)**; **`wasm32` best-effort + deterministic boot (WASM Rewind default Off to prevent tab OOM)**, gzipped `wasmulator-vita.wasm` **≤ 2.6 MiB**; SaveState/Movie/TUI/compliance green.

---

## 4. Separate Platform v2 Track (Cross-Cutting Upgrades — Option B)

Per the locked-in hardware-first sequencing policy, the following cross-cutting platform capabilities are kept off the Phase 1–25 critical path and executed as an independent **Platform v2 Track** once the 35-system catalog is complete (with clean architectural seams preserved throughout):

- **Networking**: WebRTC P2P rollback Netplay and real networked multiplayer for NDS Wi-Fi / PSP Ad-Hoc / Dreamcast modem / 3DS `soc` / Vita `SceNet` stubs.
- **Cross-System Hardware Linkages & Extended Modes**:
  - NDS Slot-2 GBA cartridge linkage (linking `sys-nds` + Phase 6 `sys-gba`) and DSi extended mode.
  - SNES Super Game Boy (linking `sys-snes` + Phase 7 `sys-gb`) and remaining niche SNES coprocessors (`SPC7110`, `ST010/011`).
  *(Note: Sega 32X and Sega Mega-CD / Sega CD have been promoted out of Platform v2 into Wave 2 as independent modules `sys-32x` [Phase 16] and `sys-mcd` [Phase 19].)*
- **Advanced Rendering**: Multipass and external-LUT post-processing shader graphs (beyond v1 single-pass `.wshader.json`).

---

## 5. Explicit Out-of-Scope / Non-Goals

To preserve wasmulator's dual `wasm32` + Local Native Server architecture, clean-room legal safety, and maintainable engineering scope, the following systems are **explicitly Out of Scope / Non-Goals** and will NOT be added to the roadmap:

| Excluded Platform | Technical & Legal Rationale |
| --- | --- |
| **PlayStation 3** | Cell Broadband Engine (1 PPU + 6–7 active 3.2 GHz SPU vector cores with tight synchronization) plus RSX GPU requires massive multi-core native JIT and shader-cache scale that is fundamentally non-viable on `wasm32` and disproportionate to wasmulator's unified core model. |
| **Nintendo Switch** | 4 GiB unified guest RAM physically exceeds `wasm32`'s 32-bit linear address space (making dual `wasm32` compilation impossible), and the platform carries severe encryption/anti-circumvention DMCA and legal exposure incompatible with wasmulator's strict clean-room zero-keys MIT posture. |
| **Nintendo Wii** | Explicitly deferred outside Phase 23 (**Nintendo GameCube** ships strictly standalone in `sys-gc`), avoiding IOS/NAND/Starlet security-processor complexity and Wiimote IR/motion-sensor hardware divergence while keeping GameCube clean, lean, and focused. |

---

## 6. Top Technical Risks & Mitigations

| Risk | Impact | Mitigation |
| --- | --- | --- |
| **High-clock CPU throughput (PSP, N64, DC, Saturn SH-2, PC-98/DOS/FM Towns 386, Wave 3 3DS/GC/PS2/Vita)** | Frame times > 16.6 ms | Decouple execution behind `BlockExecutor` with **2 Stage-2 JIT backends**: Web (`wasm32`) `crates/core/jit-wasm` (dynamic `WebAssembly.Module`) and 64-bit Local Native Server **`crates/core/jit-native`** (Cranelift `Apache-2.0 WITH LLVM-exception`), sharing one clean-room IR with bit-exact Stage 1 parity. |
| **GPU→CPU readback stalls & advanced Wave 3 GPU features (PS2 GS, Vita GXM, 3DS PICA200, GC GX)** | Async `mapAsync` blocks sync `run_frame()`; browser WebGPU driver variance | Keep virtual render targets GPU-resident with async 1-frame readback caches; on Local Native Server, run **ALL systems natively on host `wgpu`** (`crates/host/renderer-wgpu`, Metal/Vulkan/DX12) unlocking `framebuffer fetch`, compute, dual-source blending, 64-bit VRAM, and persistent shader pipeline disk caches. |
| **Local Native Server browser security & Safari mixed-content blocks** | CSWSH / DNS rebinding / Safari rejecting `ws://127.0.0.1` from HTTPS | Enforce strict `127.0.0.1` default bind, Host + Origin allowlist, constant-time one-time pairing token, jailed media directories, and `--serve-web` (`http://localhost:<port>` with COOP/COEP) on both `wasmulator serve` and `npx @wasmulator/server`. |
| **Optical / HDD streaming & multi-GiB media (PS1–PS2 4.7 GiB DVDs, 1–4 GiB 3DS/GC/Vita, Retro PC HDDs)** | OOM or startup stalls on large images | Combine synchronous chunked `BlockStorage` (`FileReaderSync` + OPFS Pin + 64 KiB LRU + CoW OPFS HDD overlay) in `wasm32` with **Dual Media Source** (0-copy `std::fs::File` I/O via `crates/host/engine` + seamless drag-and-drop chunk streaming) on the Local Native Server. |
| **Rewind overhead & OOM on 16–512 MiB RAM systems** | Violates frame budget or OOMs browser tab | Use Fastmem write-watch Dirty-Page bits to XOR-delta only modified 4 KiB pages + `lz4`; cap `wasm32` ring at 64 MiB (Wave 3 WASM Rewind opt-in / default Off on Vita 512 MiB RAM) while allowing 256–512 MiB on the 64-bit Local Native Server. |
| **OPFS multi-tab exclusive lock failure** | `NoModificationAllowedError` / lost saves | Detect conflicts via `BroadcastChannel`, switch secondary tab to safe read-only banner, and debounce dirty flushes (2s + pause/`pagehide`). |
| **Accidental IP / crypto key / ROM leak** | Compromises MIT clean-room status | Enforce `check-repo.sh` pre-commit/CI, `deny.toml`, npm allowlist, mandatory SPDX headers, zero crypto keys (incl. Kirk, Blowfish, CPS-2/Neo Geo, 3DS AES/boot9, Vita F00D), zero BIOS/ROMs in Git, explicit Non-Goals (PS3/Switch), and git-ignored `local/` isolation. |
