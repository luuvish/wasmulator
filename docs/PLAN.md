# wasmulator Master Development Plan

This document is the authoritative roadmap for **wasmulator**. Every phase follows the mandatory **Spec → Implement → Verify → Web/TUI Integration** cycle under a **Strict Single Phase Gate**: 100% of a phase's v1 scope and performance targets must pass before the next phase begins.

> **한국어 요약**: 각 Phase는 스펙 → 구현 → 검증 → 웹/TUI 통합 순서의 **단일 엄격 게이트(공식 Exit Gate + 기종별 대표 로컬 QA 체크리스트 3~5개 시나리오)**로 진행됩니다.
> - **v1 로드맵 (Phase 1–5 + Phase 4.5)**: Phase 1(플랫폼 코어 + CLI/TUI + NES 20+ 매퍼) → Phase 2(MSX1/2/2+ 최대 확장) → Phase 3(SNES + 9대 확장칩) → Phase 4(NDS) → **Phase 4.5(128B 4P `InputFrame`/`WMOV` v2 + 럼블/VMU 계약 + CI 매트릭스/경로 필터 + `apps/cli` 시스템별 feature)** → Phase 4 로컬 QA 마감·푸시 → Phase 5(PSP 2단계 CPU/공용 `runtime-jit`·HLE `sce*`·1×~4× GU 3D·UMD/메모리스틱). Phase 5 완료 시점부터 시스템별 `WMLT` v1.0 독립 동결 개시.
> - **Post-v1 기종 확장 로드맵 (Phase 6–15, 독립 `.wasm` 11종 추가)**: Phase 6(GBA) → Phase 7(GB/GBC) → Phase 8(PS1/PSX + 공용 CD-ROM/CHD) → Phase 9(PC Engine/SuperGrafx/CD-ROM²) → Phase 10(NEC PC-8801 + 공용 OPN/μPD765 + 풀 HLE BIOS/내장 JIS 폰트) → Phase 11(Sega Mega Drive + 독립 `sys-sms` Master System/Game Gear + 공용 `cpu-m68k`) → Phase 12(Sharp X68000/X68030 MMU·FPU + OPFS CoW HDD + 풀 HLE BIOS/내장 JIS 폰트) → Phase 13(NEC PC-9801/PC-9821 Win95급 386·PEGC + OPFS CoW HDD + 풀 HLE BIOS/내장 JIS 폰트) → Phase 14(Nintendo 64 풀 LLE RSP/RDP WebGPU Compute + HLE) → Phase 15(Sega Dreamcast SH-4 + PowerVR2 OIT + AICA ARM7).
> - **Platform v2 Track (옵션 B, 별도 트랙)**: WebRTC P2P 넷플레이, NDS/PSP/DC 실네트워크 멀티플레이, NDS Slot-2 GBA/DSi 연동, SNES `SPC7110`/`ST010`/`SGB`, 멀티패스/외부 LUT 셰이더 그래프는 Phase 6–15 기종 확장 완주 후 별도 트랙으로 분리 진행합니다.

---

## 1. Locked-In Architectural & Policy Decisions

| Dimension | Finalized Specification |
| --- | --- |
| **Project & License** | `wasmulator` — **MIT License**, strict **Clean-Room**, mandatory `SPDX-License-Identifier: MIT` headers, **zero proprietary crypto keys (neither in Git nor BYO)**, **zero BIOS/ROMs in Git**, 100% MIT/Apache-2.0 pure-Rust codecs (`.chd`/audio) |
| **Compliance Level** | Maximum strictness: `.githooks/pre-commit` + `check-repo.sh`, `cargo-deny` + npm license allowlist, CI matrix + path-filter gate, PR clean-room attestation, CycloneDX SBOM on release |
| **Docs Language** | English primary across repository; concise Korean summaries maintained in `README.md` and `docs/PLAN.md` |
| **Target Platforms** | **Web (Rust → WASM)** + **CLI & Full Terminal TUI (Native Rust)** only (`apps/cli` supports per-system Cargo features, default `all`) |
| **Priority Order** | **Performance first**, then **Accuracy** (strict Web frame budgets + CI >10% regression failure gate) |
| **WASM Target & ABI** | Single modern evergreen target (`wasm32-unknown-unknown + simd128`, 16 independent `.wasm` modules across Phases 1–15); **Hybrid ABI** (`wasm-bindgen` control/metadata + Raw Linear Memory zero-copy views for hot per-frame channels) |
| **CPU Execution & JIT** | `BlockExecutor` Stage 1 IR+SIMD first; escalate to shared ISA-agnostic **`crates/runtime-jit`** (IR → dynamic `WebAssembly.Module` WASM-JIT) when Stage 1 exceeds budget (PSP/N64/DC/PC-98 386); CLI stays Stage 1 native IR+SIMD |
| **Web Frontend & Transport** | Vite + pure **Vanilla TypeScript** (zero UI framework); **SharedArrayBuffer (COOP/COEP) primary + Transferable fallback**; rAF accumulator pacing (`max 2 frames/tick`), optional Auto-Frameskip |
| **Rendering** | **WebGPU primary + WebGL2 fallback** host renderer; unified `GpuCommandBuffer` (`WGP1`) + per-system 3D shaders (`1×–4×` scaling, GPU→GPU virtual RTT + async 1-frame readback); **WebGPU+WebGL2 full parity** on NDS/PSP/PS1; **WebGPU first-class + approximate WebGL2 fallback** on N64 (WebGPU Compute parallel LLE RDP + HLE mode) & Dreamcast (PowerVR2 OIT); 4 built-in MIT post shaders + single-pass `.wshader.json` loader |
| **Audio** | 48 kHz stereo `f32` via uniform **high-order 16-tap+ windowed-Sinc SIMD DRC resampler** (`< 0.05 ms/frame`) + `AudioWorklet` ring buffer |
| **Inputs & Output Meta** | **128-byte `InputFrame`** (from Phase 4.5: **4P** × 32 buttons + 6 axes `LX/LY/RX/RY/LT/RT`, 128-key keyboard matrix, pointer/touch, mic) + 4P **Rumble (Haptic)** output + secondary LCD (`display_id = 1`, NDS bottom screen & Dreamcast VMU) |
| **Execution & Determinism** | Hybrid `run_frame()` + `step_cycles()`/`step_instruction()` + zero-cost-in-release `DebugInspector` & Fastmem Dirty-Page hooks; **Dual Determinism** (2D pixel bit-exact; 3D core/audio/`GpuCommandBuffer` bit-exact + PSNR render check) |
| **Storage & Persistence** | Sync `BlockStorage`: `≤64 MiB` RAM; `>64 MiB` Read-Only (`FileReaderSync` instant play + optional **Pin to OPFS** + 64 KiB LRU + `.cso`/`.chd`); **`>64 MiB` Read-Write HDDs** (X68k/PC-98) via immutable original + **Copy-on-Write OPFS block overlay**; 2s debounced auto-flush + pause/`pagehide` flush + `BroadcastChannel` multi-tab lock detection |
| **SaveState, Rewind & Movie** | `WMLT` SaveState (`postcard`/TLV + `lz4`, ≤50 ms guest-only; v0.x strict reject through Phase 5, then **per-system independent v1.0 schema freeze** starting at Phase 5 completion); **All-system Rewind** (adaptive keyframe + Dirty-Page XOR + `lz4`, 64 MiB cap); **`WMOV` v2** (128B `InputFrame` RLE, backward-compatible reading `WMOV` v1 64B) + CLI JSONL import/export |
| **Phase Exit & QA Gate** | Every phase closes upon passing **Official Exit Gate** (Tier 1/2/3 tests, determinism, budgets, compliance) **plus 3–5 functional-category local QA scenarios** (documented without commercial titles/hashes); subsequent per-title bugs go to maintenance track |
| **Verification & Test Assets** | 3-tier pyramid (CPU single-step + open test ROMs + black-box `wasmulator compare`); manifest-driven `tests/fetch-suites.toml` (URL + license + SHA-256 pin) → git-ignored `local/` + CI cache |

---

## 2. Phase-by-Phase Roadmap & Strict Single Phase Gates

### Phase 0: Governance, Compliance & Specifications *(Complete Pending Review)*

- **Scope**: Zero application/emulator code. Clean Git repo, maximum-strictness compliance scripts/hooks/CI, master plan, 6 platform architecture specs, and 5 system specs.
- **Exit Gate**:
  1. `./tools/compliance/check-repo.sh --all` passes with 0 violations.
  2. `.githooks/pre-commit` installed and verified.
  3. All specifications reviewed and signed off before Phase 1 coding starts.

---

### Phase 1: Core Platform Pipeline, CLI/TUI & NES Engine

- **Goal**: Build the complete shared platform infrastructure (Rust workspace, Web runtime, CLI batch + Full TUI) and ship **100% of NES v1** (20+ mappers including MMC5/VRC6/VRC7/N163) within the ≤ 4.0 ms budget.
- **Deliverables**:
  1. **Workspace & CI**: Cargo workspace (`core-api`, `runtime-common`, `wasm-bridge`, `chips/cpu-6502`, `chips/sound-psg`, `chips/sound-opll`, `systems/sys-nes`, `apps/cli`) + `apps/web` (Vite + Vanilla TS); active `cargo-deny`, npm license check, CycloneDX SBOM, `tests/fetch-suites.toml` fetcher, and benchmark regression CI.
  2. **Common Runtime (`runtime-common`)**: EventScheduler, Fastmem page table with Dirty-Page hooks, 16-tap+ SIMD Sinc DRC resampler, `WMLT` SaveState, Adaptive Dirty-Page Rewind ring buffer, `WMOV` movie recorder/player, zero-overhead `CheatEngine` (per-frame RAM + CoW ROM patch), `BlockStorage` + LRU cache.
  3. **Web Runtime (`apps/web`)**: Web Worker + `wasmulator-nes.wasm` (`wasm32 + simd128`), Hybrid ABI, SAB + Transferable dual mode, WebGPU + WebGL2 2D renderer with 4 built-in MIT shaders + `.wshader.json` custom single-pass loader, `AudioWorklet`, rAF pacing, OPFS debounced persistence + `BroadcastChannel` multi-tab lock warning, auto-generated dynamic input mapper (local 2P + neutral SVG virtual touch overlay), Rewind/SaveState/Cheat/Movie UI.
  4. **CLI & Full TUI (`apps/cli`)**: `run`, `test-suite`, `bench`, `compare` (trace/frame/audio), `movie export/import`, `debug --gdb`, and `tui` (Kitty/Sixel → Half-Block fallback, 4 panels, optional `tui-audio` via `cpal`).
  5. **NES Core (`cpu-6502` + `sys-nes`)**: Exact instruction-level cycles + stable illegal opcodes, scanline/catch-up PPU (mathematical NTSC YIQ palette + `.pal` + 8:7 PAR + overscan), APU + expansion audio, iNES/NES 2.0, **all 20+ v1 mappers** (`docs/systems/nes.md`).
- **Strict Exit Gate**:
  - 6502 `SingleStepTests` 100% pass; `nestest`, Blargg CPU/PPU/APU & mapper open test ROMs pass in CLI CI.
  - All 20+ v1 mappers verified (including MMC5, VRC6, VRC7, Namco 163, FME-7).
  - Web Worker **≤ 4.0 ms**, CLI **≥ 20× realtime**, SaveState ≤ 50 ms & 100% deterministic, Rewind + `.wmov` + Cheats + TUI verified, all compliance/SBOM gates green.

---

### Phase 2: Retro Computer Resources & MSX Engine (MSX1 / MSX2 / MSX2+ Max v1)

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

### Phase 3: 16-Bit PPU & 9 Expansion Chips — SNES Engine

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

### Phase 4: Dual-Screen, Hardware 3D (`1×–4×`), OPFS Chunk Streaming — NDS Engine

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

### Phase 4.5: Pre-Phase 5 Platform Scaling & ABI Foundation Upgrade *(Inserted Before Phase 5)*

- **Goal**: Upgrade shared platform contracts and CI scalability once before opening high-clock 3D and 16-system expansion, then close Phase 4 NDS local real-game QA and push Phase 4 + 4.5 together to `origin/main`.
- **Deliverables**:
  1. **128-Byte `InputFrame` (4P × 6 Axes) & `WMOV` v2**: Upgrade `core-api::InputFrame` from 64B to 128B (`4P × (u32 buttons + [i16; 6] axes: LX/LY/RX/RY/LT/RT)` + pointer/touch + mic + 128-key matrix + reserved), update `wasm-bridge` & `apps/web` SAB/Transferable hot-buffer layouts, bump `WMOV` binary format to v2 while retaining automatic read compatibility for `WMOV` v1 (64B) binaries and JSONL scripts.
  2. **Rumble & Secondary Display Contracts**: Add 4-player Rumble/Haptic intensity metadata (`[u8; 4]` / low-high motor pairs) to frame output for Web Gamepad `vibrationActuator`, and generalize secondary display (`display_id = 1`) for both NDS bottom screen and Dreamcast VMU LCD (`48×32`).
  3. **CI Matrix + Path-Filter & `apps/cli` Per-System Cargo Features**: Refactor `.github/workflows/ci.yml` into a declarative per-system matrix with path-based PR triggers (full matrix on `main` pushes and scheduled nightly runs) and add per-system Cargo features to `apps/cli` (defaulting to `all` so default builds still ship every implemented system).
  4. **Phase 4 NDS Closure & Push**: Complete the 4 functional-category local QA scenarios in `docs/systems/nds.md`, verify all regression suites (NES/MSX/SNES/NDS), and push Phase 4 + Phase 4.5 cleanly to `origin/main`.
- **Strict Exit Gate**:
  - `InputFrame` 128B & `WMOV` v2/v1 round-trip unit tests pass across Rust (`core-api`, `runtime-common`, `wasm-bridge`, `apps/cli`) and TypeScript (`apps/web`).
  - Existing NES/MSX/SNES/NDS `.wmov.jsonl` suites and tests pass without regressions.
  - `apps/cli` builds with both default (`all`) and single-system Cargo features (`--no-default-features --features sys-nes`, etc.).
  - Refactored matrix CI and `./tools/compliance/check-repo.sh --all` pass with 0 violations.

---

### Phase 5: High-Clock 3D, HLE OS Kernel & Optical Disc Streaming — PSP Engine

- **Goal**: Achieve playable 60fps desktop Web PSP emulation via 2-stage Allegrex CPU (Stage 1 IR+SIMD first → shared ISA-agnostic `crates/runtime-jit` WASM-JIT if >14.0 ms; CLI stays Stage 1 native), clean-room HLE kernel, `SHADER_PSP_GU`, UMD ISO/CSO streaming, and async WebCodecs media.
- **Deliverables**:
  1. **Platform Upgrades**: Analog stick + deadzone, UMD ISO9660 & `CsoBlockStorage` over sync chunked `BlockStorage`, virtual Memory Stick (`ms0:/`) on OPFS, `SHADER_PSP_GU` pipeline (`1×–4×` scaling + EDRAM virtual RTT, WebGPU+WebGL2 parity), async WebCodecs H.264 prefetch ring buffer + CLI/fallback stub, `sceUtility` Vanilla TS modal & CLI auto-confirm.
  2. **CPU Engine (`cpu-mips-allegrex`)**: Stage 1 IR Superblock interpreter + `wasm32 simd128` VFPU; if profiling exceeds 14.0 ms on target 3D workloads, introduce the shared ISA-agnostic **`crates/runtime-jit`** (IR → dynamic `WebAssembly.Module` emitter) behind `BlockExecutor` (reusable by N64, Dreamcast, and PC-98 386).
  3. **PSP Core (`sys-psp`)**: Unencrypted ELF/PRX/PBP/ISO loader (**zero Kirk keys in repo or BYO**, clear notice on encrypted images), clean-room HLE `sce*` modules (`ThreadMan`, `SysMem`, `IoFileMgr`, `sceUmd`, `sceDisplay`, `sceGe`, `sceCtrl`, `sceAudio`, `sceSas`, `sceUtility`, `sceRtc`, `scePower`, `sceFont`, `sceMpeg`/`sceAtrac` via 100% MIT/Apache-2.0 pure-Rust decoders, **local loopback `sceNet*`/Ad-Hoc stub**), GU 3D command emitter.
- **Strict Exit Gate**:
  - MIPS32 + Allegrex + VFPU unit suites 100% pass (bit-identical across Stage 1 IR and Stage 2 `runtime-jit` if enabled).
  - Open PSP homebrew & `sce*` syscall test suites pass; WebGPU/WebGL2 PSNR parity confirmed; functional-category local QA checklist (3–5 scenarios) passed.
  - UMD ISO/CSO boots instantaneously via `FileReaderSync` without OOM; Web Worker **≤ 14.0 ms**, CLI **≥ 3× realtime**, Dirty-Page adaptive Rewind + `.wmov` + SaveState + TUI + compliance gates green.
  - **Milestone Trigger**: Upon Phase 5 completion, **per-system independent `WMLT` v1.0 SaveState schema freezing** begins (v1 systems freeze independently when marked v1.0; subsequent Post-v1 systems freeze individually upon each system's v1.0 sign-off).

---

## 3. Post-v1 Multi-System Expansion Roadmap (Phase 6 – Phase 15)

After the v1 5-system milestone (Phase 5 PSP) passes its exit gate, **wasmulator** expands from 5 to **16 independent `wasm32 + simd128` system engines** under the same **Strict Single Phase Gate** (Spec → Implement → Verify → Web/TUI Integration).

### Locked-In Post-v1 Sequencing & Scope Decisions

1. **Topological Silicon-Reuse Ordering**: Every phase either reuses already-verified Tier 1 silicon or introduces new shared chip/storage crates on the cleanest, most deterministic target first before harder systems consume them.
2. **Independent `sys-sms` Module**: Sega Master System / Game Gear ships as its own independent crate and WASM artifact (`crates/systems/sys-sms` → `wasmulator-sms.wasm`, `SystemId = 12`), co-delivered in Phase 11 alongside Mega Drive (`sys-md`, `SystemId = 11`).
3. **Hardware-First Expansion (Option B)**: Phases 6–15 complete the full 16-system hardware catalog first; cross-cutting Platform v2 features remain isolated on the separate **Platform v2 Track** (Section 4).
4. **Full Flagship Hardware Variants & Retro-PC HLE Completeness**:
   - **Retro PCs (PC-8801 / X68000 / PC-9801)** each include a **full clean-room HLE BIOS** capable of running substantial real commercial software out of the box plus an **embedded compressed permissive JIS Kanji bitmap font** (shared Tier 1 `crates/chips/jis-font` split safely under `check-repo.sh`'s 512 KiB per-file limit, +200 KiB `.wasm` budget allocation for self-contained offline execution), alongside optional BYO-BIOS slots.
   - **Flagship variants are 100% in scope within their respective single phase gates**: **X68030 (MC68030 MMU + MC68881/68882 FPU)** in Phase 12, **PC-9821 Win95-class 80386 protected mode + paging + x87 + PEGC** in Phase 13, and **N64 full LLE RSP/RDP (WebGPU Compute parallel LLE RDP) + HLE dual mode** in Phase 14.
   - **Large Read-Write HDDs (`>64 MiB`)** use an immutable original image (`FileReaderSync` / OPFS) paired with a **Copy-on-Write OPFS block overlay** persisting only modified sectors.
   - **WebGPU vs WebGL2 3D Tiering**: Full WebGPU + WebGL2 parity on NDS, PSP, and PS1; **WebGPU first-class + approximate WebGL2 fallback** on N64 (WebGPU Compute LLE RDP; WebGL2 HLE fallback) and Dreamcast (WebGPU OIT; WebGL2 approximate translucency fallback).
5. **Forward-Compatible Binary Reservations**: `SystemId` discriminants `6..=16` (`WMLT`/`WMOV` headers) and `ShaderPipelineId` discriminants `3..=5` (`WGP1` 3D command streams) are reserved upfront; Rust enum variants activate only when each phase opens to keep exhaustive matching clean.

### Reserved Binary Identifiers & Phase Summary

| Phase | System | Crate / `.wasm` Artifact | Reserved `SystemId` | Primary Reused Silicon / Infra | New Shared Crates Introduced | Web Budget |
| :---: | --- | --- | :---: | --- | --- | ---: |
| **Phase 6** | **GBA** | `sys-gba` / `wasmulator-gba.wasm` | `6` (`gba`) | `cpu-arm` (ARM7TDMI), NDS 2D/DMA/HLE lineage | GBA 2D/DMA/Timer/APU (lays foundation for NDS Slot-2) | ≤ 3.0 ms |
| **Phase 7** | **GB / GBC** | `sys-gb` / `wasmulator-gb.wasm` | `7` (`gb`) | `cpu-z80` design lineage, 2D scanline/Rewind | `cpu-sm83` (lays foundation for SNES SGB) | ≤ 2.0 ms |
| **Phase 8** | **PS1 / PSX** | `sys-psx` / `wasmulator-psx.wasm` | `8` (`psx`) | Phase 5 MIPS, `WGP1` 3D (`1×–4×`), Sony ADPCM lineage | `cdrom-drive` (`.cue/.bin`/`.chd`/CD-DA, 100% MIT/Apache-2.0), `cpu-mips-r3000a`+GTE, `SHADER_PSX_3D` (`3`) | ≤ 10.0 ms |
| **Phase 9** | **PC Engine / SuperGrafx / CD-ROM²** | `sys-pce` / `wasmulator-pce.wasm` | `9` (`pce`) | `cpu-6502` lineage, **Phase 8 `cdrom-drive`** | `cpu-huc6280`, wavetable PSG, HuC6270/HuC6260 | ≤ 4.0 ms |
| **Phase 10** | **NEC PC-8801** *(mkII SR / MA)* | `sys-pc88` / `wasmulator-pc88.wasm` | `10` (`pc88`) | `cpu-z80` (dual Z80), MSX KB/CAS/BYO-BIOS | **`sound-opn`** (YM2203/YM2608/YM2612), **`fdc-disk` μPD765A** + `.d88`, **`jis-font`** (embedded PD/MIT/CC0 16×16 Kanji) | ≤ 4.0 ms *(≤ 700 KiB)* |
| **Phase 11** | **Sega Mega Drive** + **SMS / Game Gear** | `sys-md` (`wasmulator-md.wasm`) & `sys-sms` (`wasmulator-sms.wasm`) | `11` (`md`), `12` (`sms`) | `cpu-z80`, `sound-opll`, **Phase 10 `sound-opn`** (YM2612) | **`cpu-m68k`** (68000 core), `sound-sn76489` | ≤ 4.0 ms *(SMS ≤ 2.0 ms)* |
| **Phase 12** | **Sharp X68000 / X68030** | `sys-x68k` / `wasmulator-x68k.wasm` | `13` (`x68k`) | **Phase 11 `cpu-m68k`**, **Phase 10 `fdc-upd765` & `jis-font`**, KB/Mouse | **`cpu-m68k` MC68030 MMU + 68881/68882 FPU**, `sound-opm` (YM2151), MSM6258, **CoW OPFS HDD overlay** | ≤ 10.0 ms *(≤ 1.2 MiB)* |
| **Phase 13** | **NEC PC-9801 / PC-9821** | `sys-pc98` / `wasmulator-pc98.wasm` | `14` (`pc98`) | **Phase 10 `sound-opn`, `fdc-upd765`, `jis-font`**, **Phase 12 CoW OPFS HDD**, `runtime-jit` | **`cpu-x86`** (V30/286/Win95-class 386 protected mode + paging + x87), μPD7220 GDC, PEGC, CS4231 | ≤ 14.0 ms *(≤ 1.7 MiB)* |
| **Phase 14** | **Nintendo 64** | `sys-n64` / `wasmulator-n64.wasm` | `15` (`n64`) | Phase 5 **MIPS + `runtime-jit`**, `WGP1` 3D, 4P Analog/Rumble | `cpu-mips-vr4300i` (MIPS III 64-bit), **Full LLE RSP/RDP (WebGPU Compute) + HLE dual mode**, `SHADER_N64_RDP` (`4`) | ≤ 14.0 ms *(≤ 1.5 MiB)* |
| **Phase 15** | **Sega Dreamcast** | `sys-dc` / `wasmulator-dc.wasm` | `16` (`dc`) | **Phase 4 `cpu-arm`** (AICA ARM7DI), **Phase 8 `.chd`**, **Phase 5/14 `runtime-jit` & WebGPU 3D** | **`cpu-sh4`** (200 MHz + SIMD FPU), PowerVR2 `SHADER_DC_PVR2` (`5`, WebGPU OIT), AICA DSP, VMU (`display_id = 1`) | ≤ 14.0 ms *(≤ 1.8 MiB)* |

Detailed specifications for all 11 systems are drafted in [`docs/systems/`](systems/README.md) (`gba.md`, `gb.md`, `psx.md`, `pce.md`, `pc88.md`, `md.md`, `sms.md`, `x68k.md`, `pc98.md`, `n64.md`, `dc.md`).

---

### Phase 6: Game Boy Advance (`sys-gba`, `SystemId = 6`)

- **Goal**: Reuse the 100%-verified `cpu-arm` (ARM7TDMI ARMv4T) core to ship a high-speed GBA engine and validate `SystemId` extensibility beyond the v1 5-system set.
- **Scope**: ARM7TDMI @ 16.78 MHz, scanline PPU (Modes 0–5, affine BG/OBJ, windows, color effects, LCD gamma), 4-ch DMG PSG + dual Direct Sound FIFO DMA, 4 DMA channels & timers, SRAM/EEPROM/Flash-64K/128K + RTC save auto-detect, **clean-room HLE BIOS default + optional BYO BIOS (`gba-bios`)**, GameShark/Action Replay cheats.
- **Exit Gate**: `jsmolka/gba-tests` & open GBA PPU/DMA/timer/APU suites pass; Web Worker **≤ 3.0 ms**, CLI **≥ 15× realtime**, gzipped `.wasm` **≤ 400 KiB**, bit-exact 2D determinism, SaveState/Rewind/Movie/TUI/compliance green.

### Phase 7: Game Boy & Game Boy Color (`sys-gb`, `SystemId = 7`)

- **Goal**: Complete the 8-bit/32-bit portable lineage with a dedicated clean-room Sharp SM83 core.
- **Scope**: `crates/chips/cpu-sm83` (`no_std`, `forbid(unsafe_code)`), DMG/CGB PPU (scanline + mid-line catch-up, CGB double-speed, LCD color correction & DMG palettes), 4-ch APU (length/envelope/sweep/wave/LFSR), MBC1/2/3(+RTC)/5/HuC1/MMM01, optional BYO boot ROMs (`gb-boot`, `gbc-boot`) with instant clean-room fast-boot default, Game Genie/GameShark cheats.
- **Exit Gate**: `SingleStepTests/sm83` 100% pass; open Blargg/Mooneye/SameSuite/acid2 test ROMs pass; Web Worker **≤ 2.0 ms**, CLI **≥ 30× realtime**, gzipped `.wasm` **≤ 300 KiB**, all platform/compliance gates green.

### Phase 8: PlayStation 1 / PSX (`sys-psx`, `SystemId = 8`)

- **Goal**: Establish the shared optical CD-ROM/CHD streaming layer and extend `WGP1` 3D rendering to classic 32-bit polygon hardware.
- **Scope**: `crates/chips/cdrom-drive` (`.cue/.bin`, **`.chd`** compressed hunk streaming over `BlockStorage`/OPFS, Mode 2/XA ADPCM & Red Book CD-DA audio streaming), `crates/chips/cpu-mips-r3000a` + `simd128`-accelerated GTE, 24-ch SPU ADPCM + reverb, MDEC, **`SHADER_PSX_3D`** (`1×–4×` scaling, optional PGXP sub-pixel correction, VRAM virtual RTT), dual Memory Cards (OPFS persisted), **clean-room HLE BIOS default + optional BYO BIOS (`psx-bios`)**, Digital/DualShock analog pad.
- **Exit Gate**: Open PSX CPU/GTE/GPU/SPU/CD-ROM test suites pass; 3D Dual Determinism (`GpuCommandBuffer` bit-exact + WebGPU/WebGL2 PSNR parity at `1×` and `2×/4×`); Web Worker **≤ 10.0 ms**, CLI **≥ 5× realtime**, gzipped `.wasm` **≤ 1.2 MiB**, Dirty-Page Rewind/SaveState/Movie/TUI/compliance green.

### Phase 9: PC Engine / TurboGrafx-16, SuperGrafx & CD-ROM² (`sys-pce`, `SystemId = 9`)

- **Goal**: Deliver 16-bit HuC6280 2D performance and validate `cdrom-drive` reuse across a second optical platform.
- **Scope**: `crates/chips/cpu-huc6280` (65C02 superset + MMU + block transfer + timer), HuC6270 VDC (dual VDC + VPC priority mixer for SuperGrafx) + HuC6260 VCE, 6-ch wavetable PSG, HuCard + Populous/SF2 mappers, **CD-ROM² / Super CD-ROM² / Arcade Card** reusing `cdrom-drive` (`.cue/.bin/.chd`, MSM5205 ADPCM + CD-DA), BYO System Card slot (`pce-syscard`) + clean-room HLE boot stub for homebrew, 2P/6-button pad & BRAM OPFS persistence.
- **Exit Gate**: Open HuC6280 CPU/VDC/PSG/CD-ROM² homebrew suites pass; Web Worker **≤ 4.0 ms**, CLI **≥ 15× realtime**, gzipped `.wasm` **≤ 450 KiB**, bit-exact 2D determinism & all platform/compliance gates green.

### Phase 10: NEC PC-8801 (`sys-pc88`, `SystemId = 10`)

- **Goal**: Open the classic Japanese retro PC wave by reusing `cpu-z80` and MSX computer I/O while introducing shared Yamaha OPN FM, NEC μPD765 FDC, embedded permissive JIS Kanji font, and full clean-room HLE BIOS support.
- **Scope**: Dual `cpu-z80` (Main 4/8 MHz + FDD Sub-CPU), **`crates/chips/sound-opn`** (unified clean-room Yamaha 4-op FM core covering **YM2203 OPN / YM2608 OPNA / YM2612 OPN2** + SSG reusing `sound-psg` + ADPCM/rhythm), **`fdc-disk` NEC μPD765A** + writable `.d88` floppy persistence, **`crates/chips/jis-font`** (compressed Public-Domain/MIT/CC0 16×16 JIS Kanji bitmap table embedded directly inside `.wasm`), PC-8801mkII SR / MA V1/V2/N88 modes (640×200 / 640×400, hardware ALU), **full clean-room HLE N88-BASIC/Disk-BIOS** (boots substantial commercial software without proprietary ROMs) + optional BYO BIOS/Kanji slots (`pc88-n88`, `pc88-n88-0..3`, `pc88-disk`, `pc88-kanji`), JIS/Intl keyboard + mouse + cassette.
- **Exit Gate**: `sound-opn` & μPD765A unit/golden tests + open PC-8801/Z80/OPN test suites + functional-category local QA checklist pass; `.d88` R/W OPFS persistence verified; Web Worker **≤ 4.0 ms**, CLI **≥ 15× realtime**, gzipped `.wasm` **≤ 700 KiB** (incl. embedded JIS font), all gates green.

### Phase 11: Sega Mega Drive / Genesis (`sys-md`, `SystemId = 11`) & Independent Master System / Game Gear (`sys-sms`, `SystemId = 12`)

- **Goal**: Build and battle-test `crates/chips/cpu-m68k` on a deterministic console target while shipping an independent `sys-sms` module from existing Z80/OPLL/VDP lineage.
- **Scope**:
  - **Shared Silicon**: **`crates/chips/cpu-m68k`** (Motorola 68000, `no_std`, `forbid(unsafe_code)`, exact prefetch/exception/bus cycles) + **`crates/chips/sound-sn76489`** (DCSG PSG).
  - **`sys-md` (`wasmulator-md.wasm`)**: `cpu-m68k` @ 7.67 MHz + `cpu-z80` @ 3.58 MHz, scanline VDP (Planes A/B/Window, 80 sprites, H-scroll, Shadow/Highlight, DMA/FIFO), **`sound-opn` YM2612 (OPN2)** + `sound-sn76489`, 3/6-button 2P/4P pads, SRAM/EEPROM/SSF2/SVP mappers, Game Genie/PAR cheats.
  - **`sys-sms` (`wasmulator-sms.wasm`, independent)**: `cpu-z80` + SMS VDP (Mode 4 + TMS9918A compat + Game Gear 12-bit RGB & stereo) + `sound-sn76489` + `sound-opll` (FM Sound Unit), Sega/Codemasters/Korean mappers, optional BYO BIOS.
- **Exit Gate**: `SingleStepTests/m68000` 100% pass; open Mega Drive (68k/VDP/DMA/YM2612/Z80) and SMS/GG open test ROM suites + local QA checklists pass; Web Worker **≤ 4.0 ms** (`sys-md`) / **≤ 2.0 ms** (`sys-sms`), CLI **≥ 15×** (`sys-md`) / **≥ 25×** (`sys-sms`), gzipped `.wasm` **≤ 450 KiB** (`sys-md`) / **≤ 300 KiB** (`sys-sms`), all gates green.

### Phase 12: Sharp X68000 / X68030 (`sys-x68k`, `SystemId = 13`)

- **Goal**: Extend the battle-tested `cpu-m68k` crate to full MC68030 (MMU + MC68881/68882 FPU), ship a self-contained X68000/X68030 engine with full clean-room HLE IPL/IOCS + embedded JIS font, and establish shared Copy-on-Write OPFS HDD persistence.
- **Scope**: `cpu-m68k` (68000 @ 10/16 MHz XVI + **full MC68030 32-bit ISA, PMMU, caches & MC68881/68882 FPU**), **`crates/chips/sound-opm`** (YM2151) + MSM6258 ADPCM, X68000 CRTC / Video Controller (text + 4-layer graphics + 128 sprites/BG + priority/blending), MFP (MC68901), HD63450 DMAC, SCC/RTC, `fdc-disk` μPD765A (`.xdf`/`.dim`), **Copy-on-Write OPFS SASI/SCSI HDD overlay (`.hdf`/`.hds`)**, **full clean-room HLE IPL/IOCS + embedded `jis-font`** + optional BYO IPL/CGROM slots (`x68k-ipl`, `x68k-cgrom`), JIS/Intl keyboard + mouse + 2P joystick.
- **Exit Gate**: MC68000/MC68030/FPU & `sound-opm` & X68000/X68030 hardware suites + local QA checklist pass; `.xdf`/`.dim` and CoW OPFS HDD R/W persistence verified; Web Worker **≤ 10.0 ms**, CLI **≥ 8× realtime**, gzipped `.wasm` **≤ 1.2 MiB** (incl. embedded JIS font), all gates green.

### Phase 13: NEC PC-9801 / PC-9821 (`sys-pc98`, `SystemId = 14`)

- **Goal**: Complete the Japanese retro PC trilogy with full V30/286/Win95-class 80386 protected mode + paging + x87 FPU, full clean-room HLE BIOS + embedded JIS font, and proven OPN/μPD765/CoW-HDD infrastructure.
- **Scope**: **`crates/chips/cpu-x86`** (8086/NEC V30 → 80286 → **Win95-class 80386 protected mode, paging/MMU, x87 FPU**, `BlockExecutor` IR cache + Stage 2 **`runtime-jit`** escalation), dual μPD7220 GDC (text + 16-color 640×400 EGC/GRCG + **PC-9821 256-color PEGC**), i8259A PIC / i8253 PIT / i8237 DMA, **`sound-opn`** (PC-9801-26K YM2203 & PC-9801-86 YM2608 + CS4231 PCM), `fdc-disk` μPD765A (`.fdi`/`.d88`/`.hdm`), **CoW OPFS IDE/SASI HDD overlay (`.hdi`/`.nhd`)**, **full clean-room HLE BIOS (`INT 18h/19h/1Bh/1Ch`+) + embedded `jis-font`** + optional BYO BIOS/Font/Sound ROM slots (`pc98-bios`, `pc98-font`, `pc98-sound`), JIS/Intl keyboard + bus mouse.
- **Exit Gate**: `SingleStepTests/8088`, `8086`, `80286`/`80386` + x87 suites pass; open PC-9801/9821 GDC/PEGC/OPN/FDC/HDD suites + local QA checklist pass; Web Worker **≤ 14.0 ms**, CLI **≥ 5× realtime**, gzipped `.wasm` **≤ 1.7 MiB** (incl. embedded JIS font), Dirty-Page Rewind/SaveState/Movie/TUI/compliance green.

### Phase 14: Nintendo 64 (`sys-n64`, `SystemId = 15`)

- **Goal**: Scale MIPS + `runtime-jit` to 64-bit MIPS III and ship **both WebGPU Compute parallel LLE RDP and HLE RSP/RDP** in a single clean-room engine.
- **Scope**: **`crates/chips/cpu-mips-vr4300i`** (64-bit MIPS III VR4300i @ 93.75 MHz + COP0 TLB + FPU, `BlockExecutor` Stage 1 IR → Stage 2 **`runtime-jit`**), **full LLE RSP** (`simd128` vector unit) + **HLE RSP** fast path, **WebGPU Compute parallel LLE RDP** (pixel-exact RDRAM effects + 1×–4× compute scaling) + **HLE `SHADER_N64_RDP`** (`1×–4×` scaling, also serving as approximate **WebGL2 fallback**), AI/SI/PI/VI/RI, clean-room HLE PIF boot (zero proprietary CIC/PIF ROMs), 4K/16K EEPROM + SRAM + FlashRAM + Controller Pak OPFS persistence, **4P Analog stick + Rumble**, `.z64`/`.n64`/`.v64` auto-byte-swap, GameShark cheats.
- **Exit Gate**: Open N64 CPU/TLB/FPU/RSP/RDP test ROM suites (`n64-systemtest`, `peterlemon`, `libdragon` suites) + local QA checklist pass; 3D Dual Determinism (`GpuCommandBuffer` / LLE RDP RDRAM parity; WebGPU first-class + WebGL2 approximate fallback verified); Web Worker **≤ 14.0 ms**, CLI **≥ 3× realtime**, gzipped `.wasm` **≤ 1.5 MiB**, Dirty-Page Rewind/SaveState/Movie/TUI/compliance green.

### Phase 15: Sega Dreamcast (`sys-dc`, `SystemId = 16`)

- **Goal**: Deliver the flagship high-clock 3D finale uniting `cpu-arm`, `.chd` optical streaming, `runtime-jit`, and WebGPU tile-based OIT rendering.
- **Scope**: **`crates/chips/cpu-sh4`** (Hitachi SH-4 @ 200 MHz + `simd128` 4×4 matrix/vector FPU, `BlockExecutor` Stage 1 IR → Stage 2 **`runtime-jit`**), Holly/PowerVR2 CLX2 tile-based 3D emitter targeting **`SHADER_DC_PVR2`** (**WebGPU first-class** `1×–4×` scaling + per-pixel OIT translucent sorting + modifier volumes + VRAM Virtual RTT; **approximate WebGL2 fallback**), AICA sound system reusing **`crates/chips/cpu-arm` (ARM7DI)** + 64-ch ADPCM/PCM DSP, GD-ROM streaming reusing **`cdrom-drive` (`.gdi`/`.chd`)**, Maple Bus (**4P Analog + analog L/R triggers + Rumble + VMU OPFS persistence & `display_id = 1` 48×32 LCD**), **clean-room HLE BIOS default + optional BYO BIOS/Flash (`dc-bios`, `dc-flash`)**.
- **Exit Gate**: SH-4 CPU/FPU/MMU unit suites & open KallistiOS/Dreamcast homebrew/PVR2/AICA suites + local QA checklist pass; 3D Dual Determinism (WebGPU first-class + WebGL2 approximate fallback verified); Web Worker **≤ 14.0 ms**, CLI **≥ 3× realtime**, gzipped `.wasm` **≤ 1.8 MiB**, Dirty-Page Rewind/SaveState/Movie/TUI/compliance green.

---

## 4. Separate Platform v2 Track (Cross-Cutting Upgrades — Option B)

Per the locked-in hardware-first sequencing policy, the following cross-cutting platform capabilities are kept off the Phase 1–15 critical path and executed as an independent **Platform v2 Track** once the system catalog is complete (with clean architectural seams preserved throughout):

- **Networking**: WebRTC P2P rollback Netplay and real networked multiplayer for NDS Wi-Fi / PSP Ad-Hoc / Dreamcast modem stubs.
- **Cross-System Hardware Linkages & Extended Modes**:
  - NDS Slot-2 GBA cartridge linkage (linking `sys-nds` + Phase 6 `sys-gba`) and DSi extended mode.
  - SNES Super Game Boy (linking `sys-snes` + Phase 7 `sys-gb`) and remaining niche SNES coprocessors (`SPC7110`, `ST010/011`).
  - Optional Mega-CD / 32X add-on profiles for `sys-md`.
- **Advanced Rendering**: Multipass and external-LUT post-processing shader graphs (beyond v1 single-pass `.wshader.json`).

---

## 5. Top Technical Risks & Mitigations

| Risk | Impact | Mitigation |
| --- | --- | --- |
| **High-clock CPU throughput in WASM (PSP, N64, Dreamcast, PC-98 386)** | Frame times > 16.6 ms | Decouple execution behind `BlockExecutor` so Stage 1 IR block cache + `simd128` escalates cleanly to Stage 2 dynamic WASM-JIT without changing bus/HLE/GPU code. |
| **GPU→CPU readback stall on WebGPU (NDS, PSP, PS1, N64, DC)** | Async `mapAsync` blocks sync `run_frame()` | Track framebuffers (`DISPCAPCNT`, EDRAM, PSX VRAM, N64 RDRAM, PVR2 VRAM) as GPU→GPU virtual render targets; serve rare CPU reads from an async 1-frame-delayed readback cache. |
| **Optical / HDD streaming & large media (PS1, PCE-CD, X68k, PC-98, DC)** | OOM or startup stalls on >512 MiB images | Share synchronous chunked `BlockStorage` (`FileReaderSync` instant play + optional OPFS Pin + 64 KiB LRU) across `.iso`/`.cso`/`.chd`/`.hdi`/`.hdf`. |
| **Rewind overhead on 16–64 MiB RAM systems** | Violates frame budget or OOMs tab | Use Fastmem write-watch Dirty-Page bits to XOR-delta only modified 4 KiB pages every 4–10 frames + `lz4` + bounded 64 MiB ring buffer. |
| **OPFS multi-tab exclusive lock failure** | `NoModificationAllowedError` / lost saves | Detect conflicts via `BroadcastChannel`, switch secondary tab to safe read-only banner, and debounce dirty flushes (2s + pause/`pagehide`). |
| **Accidental IP / crypto key / ROM leak** | Compromises MIT clean-room status | Enforce `check-repo.sh` pre-commit/CI, `deny.toml`, npm allowlist, mandatory SPDX headers, zero crypto keys/BIOS/ROMs, and git-ignored `local/` isolation. |
