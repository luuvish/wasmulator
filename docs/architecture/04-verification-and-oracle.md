# Verification, Testing & Black-Box Oracle Specification

**wasmulator** treats verification as a first-class platform subsystem. Every chip and system engine is verified through a **3-tier pyramid** powered by `apps/cli`, while maintaining **100% clean-room separation** from external reference emulators.

---

## 1. Three-Tier Verification Pyramid

### Tier 1: Silicon / CPU Single-Step Unit Tests (CI Mandatory)
- Each CPU crate (`cpu-6502`, `cpu-z80`, `cpu-65816`, `cpu-spc700`, `cpu-arm`, `cpu-mips-allegrex`) is verified in isolation against open-source instruction test vectors (e.g., `SingleStepTests` JSON suites and hand-authored edge-case unit tests).
- Verifies exact register transitions, status flags, memory reads/writes, and cycle counts before the CPU is even wired to a system bus.
- Large external vector archives are downloaded into git-ignored `local/test-vectors/` via pinned-SHA256 fetch scripts (never committed directly to Git).

### Tier 2: Headless Open-Source Test ROM Regression Suite (CI Mandatory)
- `apps/cli` runs curated, permissively licensed open-source hardware test ROMs/homebrews headlessly:
  - **NES**: `nestest`, Blargg CPU/PPU/APU suites, mapper test ROMs
  - **MSX**: C-BIOS boot checks, Z80/VDP/PSG open-source test ROMs
  - **SNES**: Open-source 65816, PPU Modes 0–7, HDMA, SPC700, DSP-1/SuperFX/SA-1/Cx4 test suites
  - **NDS**: Open-source ARM7/ARM9/3D/IPC homebrew test suites
  - **PSP**: Open-source MIPS/VFPU/GU/`sce*` HLE syscall test suites
- Manifest files (`tests/suites/<system>.toml`) store ONLY metadata, open-source license info, frame counts, expected pass conditions (memory signature, framebuffer xxHash64, or serial/stdout pass string) — **never commercial ROMs or golden screenshots of copyrighted games**.

### Tier 3: Local Black-Box Reference Oracle Comparison (`wasmulator compare`)
- Existing mature emulators (e.g., Mesen, openMSX, bsnes/ares, melonDS, PPSSPP) serve strictly as **external black-box behavioral oracles** run locally by developers — **never by reading or porting their source code**.
- `wasmulator` provides a standardized black-box comparison CLI so developers can pinpoint divergence to the exact instruction, frame, or audio sample.

---

## 2. CLI Interface Specification (`apps/cli`)

```text
wasmulator run        --system <id> --media <path> [--bios <path>] --frames <N>
                      [--input <movie.json>] [--dump-frame <out.png>]
                      [--dump-audio <out.wav>] [--dump-trace <out.jsonl>]

wasmulator test-suite --manifest tests/suites/<system>.toml [--filter <name>]

wasmulator bench      --system <id> --media <path> --frames <N> [--warmup <W>]
                      --json-out bench.json

wasmulator compare    --mode <trace|frame|audio>
                      --actual <wasmulator-artifact>
                      --oracle <reference-artifact>
                      [--tolerance <cfg>]
```

---

## 3. Black-Box Oracle Comparison Protocol (`wasmulator compare`)

### A. CPU Trace Comparison (`--mode trace`)
Canonical JSON Lines (`.jsonl`) schema (compact binary variant `.wtrc` optional for large runs):

```json
{"cpu":0,"cycle":1240,"pc":"0xC000","op":"0x4C","regs":{"a":"0x00","x":"0x00","y":"0x00","sp":"0xFD"},"flags":"0x24"}
```

- `wasmulator compare --mode trace` aligns instruction streams (with optional PC/flag/cycle masks to ignore unmodeled open-bus quirks early in development) and reports the **first divergent instruction**, surrounding context window (±10 instructions), and register delta.
- Supports lightweight input adapters (small local normalization scripts) to map third-party emulator trace logs into the canonical JSONL schema without coupling `wasmulator` to external code.

### B. Video Frame Comparison (`--mode frame`)
- Compares RGBA8888 frames (PNG or raw dumps) from `wasmulator` vs external oracle output:
  - **Exact Match**: `xxHash64` & pixel-exact diff count (used for 2D deterministic tests).
  - **Perceptual / Tolerant Match**: PSNR (dB), max per-channel delta, and % mismatched pixels + optional visual diff heatmap PNG (essential for NDS/PSP hardware 3D where GPU rasterization tie-breaking differs slightly from software references).

### C. Audio Waveform Comparison (`--mode audio`)
- Compares 48 kHz stereo WAV outputs using:
  - DC-offset removal + cross-correlation lag alignment (compensates for minor latency offsets).
  - Frame-windowed RMS envelope diff and FFT spectral magnitude distance (dB) to detect missing channels, wrong pitch/frequency, or broken envelopes.

---

## 4. Determinism & SaveState Verification Gate

Every system's CI suite includes an automated **SaveState Determinism Test**:
1. Run `N` frames with deterministic input script → record final framebuffer hash `H_full` and audio hash `A_full`.
2. Run `N/2` frames → `save_state()` → create fresh `Machine` → `load_state()` → run remaining `N/2` frames → record `H_split`, `A_split`.
3. Assert `H_full == H_split` and `A_full == A_split`.
