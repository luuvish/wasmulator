# wasmulator Master Development Plan

This document is the authoritative roadmap for **wasmulator**. Every phase follows the mandatory **Spec → Implement → Verify → Web/TUI Integration** cycle under a **Strict Single Phase Gate**: 100% of a phase's v1 scope and performance targets must pass before the next phase begins.

> **한국어 요약**: 각 Phase는 스펙 → 구현 → 검증 → 웹/TUI 통합 순서의 **단일 엄격 게이트**로 진행됩니다. Phase 1(플랫폼 코어 + CLI/TUI + NES 20+ 매퍼) → Phase 2(MSX1/2/2+ 최대 확장: 한국형·`.cas`·Y8950·OPL4) → Phase 3(SNES + 9대 확장칩) → Phase 4(NDS 듀얼스크린·1×~4× 하드웨어 3D·OPFS 스트리밍) → Phase 5(PSP 2단계 CPU/WASM-JIT·HLE `sce*`·1×~4× GU 3D·UMD/메모리스틱) 순서로 완주하며, WebRTC 넷플레이·NDS/PSP 실네트워크 멀티플레이·NDS Slot-2/DSi·SNES SPC7110/ST010/SGB는 명시적으로 v2로 분리합니다.

---

## 1. Locked-In Architectural & Policy Decisions

| Dimension | Finalized Specification |
| --- | --- |
| **Project & License** | `wasmulator` — **MIT License**, strict **Clean-Room**, mandatory `SPDX-License-Identifier: MIT` headers, **zero proprietary crypto keys / BIOS / ROMs** in Git |
| **Compliance Level** | Maximum strictness: `.githooks/pre-commit` + `check-repo.sh`, `cargo-deny` + npm license allowlist, CI gate, PR clean-room attestation, CycloneDX SBOM on release |
| **Docs Language** | English primary across repository; concise Korean summaries maintained in `README.md` and `docs/PLAN.md` |
| **Target Platforms** | **Web (Rust → WASM)** + **CLI & Full Terminal TUI (Native Rust)** only |
| **Priority Order** | **Performance first**, then **Accuracy** (strict Web frame budgets + CI >10% regression failure gate) |
| **WASM Target & ABI** | Single modern evergreen target (`wasm32-unknown-unknown + simd128`, 5 per-system `.wasm` modules); **Hybrid ABI** (`wasm-bindgen` control/metadata + Raw Linear Memory zero-copy views for hot per-frame channels) |
| **Web Frontend & Transport** | Vite + pure **Vanilla TypeScript** (zero UI framework); **SharedArrayBuffer (COOP/COEP) primary + Transferable fallback**; rAF accumulator pacing (`max 2 frames/tick`), optional Auto-Frameskip |
| **Rendering** | **WebGPU primary + WebGL2 fallback** host renderer; unified `GpuCommandBuffer` + per-system 3D shaders (`SHADER_NDS_3D` / `SHADER_PSP_GU`); GPU→GPU virtual RTT + async 1-frame CPU readback fallback; `1×–4×` 3D upscaling; 4 built-in MIT post shaders + single-pass custom `.wshader.json` loader |
| **Audio** | 48 kHz stereo `f32` via uniform **high-order 16-tap+ windowed-Sinc SIMD DRC resampler** (`< 0.05 ms/frame`) + `AudioWorklet` ring buffer |
| **Execution & Determinism** | Hybrid `run_frame()` + `step_cycles()`/`step_instruction()` + zero-cost-in-release `DebugInspector` & Fastmem Dirty-Page hooks; **Dual Determinism** (2D pixel bit-exact; 3D core/audio/`GpuCommandBuffer` bit-exact + PSNR render check) |
| **Storage & Persistence** | Sync `BlockStorage` (`≤64 MiB` RAM; `>64 MiB` Worker `FileReaderSync` instant play + optional **Pin to OPFS** + 64 KiB LRU cache); automatic OPFS persistence for saves/floppies/`ms0:/`/BYO-BIOS; **2s debounced auto-flush + pause/`pagehide` flush + `BroadcastChannel` multi-tab lock detection** |
| **SaveState, Rewind & Movie** | `WMLT` SaveState (`postcard`/TLV + `lz4`, ≤50 ms guest-only; v0.x strict reject, v1.0+ migrations); **All-system v1 Rewind** (adaptive keyframe + Fastmem Dirty-Page XOR delta + `lz4`, 64 MiB default cap); **`WMOV` binary RLE input movie** + CLI JSONL import/export |
| **Extras (v1 vs v2)** | **v1**: Local 2P, responsive neutral SVG virtual touch controls, **Universal Memory Cheat Engine** (zero hot-loop overhead), Full CLI TUI (`Kitty`/`Sixel` → 24-bit Half-Block fallback, 4 panels, feature-gated `cpal` audio, optional GDB-stub). **v2**: WebRTC P2P Netplay, real NDS/PSP Wi-Fi multiplayer, NDS Slot-2/DSi, SNES `SPC7110`/`ST010`/`SGB` |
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

### Phase 5: High-Clock 3D, HLE OS Kernel & Optical Disc Streaming — PSP Engine

- **Goal**: Achieve playable 60fps desktop Web PSP emulation via 2-stage Allegrex CPU (IR block cache → WASM-JIT), clean-room HLE kernel, `SHADER_PSP_GU`, UMD ISO/CSO streaming, and async WebCodecs media.
- **Deliverables**:
  1. **Platform Upgrades**: Analog stick + deadzone, UMD ISO9660 & `CsoBlockStorage` over sync chunked `BlockStorage`, virtual Memory Stick (`ms0:/`) on OPFS, `SHADER_PSP_GU` pipeline (`1×–4×` scaling + EDRAM virtual RTT), async WebCodecs H.264 prefetch ring buffer + CLI/fallback stub, `sceUtility` Vanilla TS modal & CLI auto-confirm.
  2. **CPU Engine (`cpu-mips-allegrex`)**: Stage 1 IR Superblock interpreter + `wasm32 simd128` VFPU; Stage 2 dynamic **WASM-JIT** via `BlockExecutor` if Stage 1 exceeds 14.0 ms on target 3D workloads.
  3. **PSP Core (`sys-psp`)**: Unencrypted ELF/PRX/PBP/ISO loader (**zero Kirk keys**, clear notice on encrypted images), clean-room HLE `sce*` modules (`ThreadMan`, `SysMem`, `IoFileMgr`, `sceUmd`, `sceDisplay`, `sceGe`, `sceCtrl`, `sceAudio`, `sceSas`, `sceUtility`, `sceRtc`, `scePower`, `sceFont`, `sceMpeg`/`sceAtrac`, **local loopback `sceNet*`/Ad-Hoc stub**), GU 3D command emitter.
- **Strict Exit Gate**:
  - MIPS32 + Allegrex + VFPU unit suites 100% pass (bit-identical across Stage 1 IR and Stage 2 WASM-JIT if enabled).
  - Open PSP homebrew & `sce*` syscall test suites pass; WebGPU/WebGL2 PSNR parity confirmed.
  - UMD ISO/CSO boots instantaneously via `FileReaderSync` without OOM; Web Worker **≤ 14.0 ms**, CLI **≥ 3× realtime**, Dirty-Page adaptive Rewind + `.wmov` + SaveState + TUI + compliance gates green.

---

## 3. Explicit v2 Scope Deferrals

The following features are intentionally excluded from v1 to protect architecture clarity and schedule integrity, while keeping extension seams ready:
- WebRTC P2P Netplay (rollback networking)
- Real networked multiplayer over NDS Wi-Fi / PSP Ad-Hoc (v1 provides local loopback initialization stubs only)
- NDS Slot-2 GBA cartridge linkage & DSi extended mode
- SNES `SPC7110`, `ST010/011`, and Super Game Boy coprocessors
- Multipass / external-LUT post-processing shader graphs (v1 supports single-pass `.wshader.json`)

---

## 4. Top Technical Risks & Mitigations

| Risk | Impact | Mitigation |
| --- | --- | --- |
| **PSP/NDS CPU throughput in WASM** | Frame times > 16.6 ms | Decouple execution behind `BlockExecutor` so Stage 1 IR block cache + SIMD escalates cleanly to Stage 2 dynamic WASM-JIT without changing bus/HLE/GPU code. |
| **GPU→CPU readback stall on WebGPU** | Async `mapAsync` blocks sync `run_frame()` | Track NDS `DISPCAPCNT` & PSP EDRAM as GPU→GPU virtual render targets; serve rare CPU reads from an async 1-frame-delayed readback cache. |
| **Rewind overhead on 32–64 MiB PSP RAM** | Violates 14 ms budget or OOMs tab | Use Fastmem write-watch Dirty-Page bits to XOR-delta only modified 4 KiB pages every 4–10 frames + `lz4` + bounded 64 MiB ring buffer. |
| **OPFS multi-tab exclusive lock failure** | `NoModificationAllowedError` / lost saves | Detect conflicts via `BroadcastChannel`, switch secondary tab to safe read-only banner, and debounce dirty flushes (2s + pause/`pagehide`). |
| **Accidental IP / crypto key / ROM leak** | Compromises MIT clean-room status | Enforce `check-repo.sh` pre-commit/CI, `deny.toml`, npm allowlist, mandatory SPDX headers, zero crypto keys/BIOS/ROMs, and git-ignored `local/` isolation. |
