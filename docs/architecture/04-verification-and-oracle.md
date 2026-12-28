# Verification, CLI, Full TUI & Black-Box Oracle Specification

**wasmulator** treats verification and interactive inspection as first-class subsystems powered by `apps/cli`, while maintaining **100% clean-room separation** from external reference emulators.

---

## 1. Three-Tier Verification Pyramid

### Tier 1: Silicon / CPU Single-Step Unit Tests (CI Mandatory)
- Every CPU crate (`cpu-6502`, `cpu-z80`, `cpu-65816`, `cpu-spc700`, `cpu-arm`, `cpu-mips-allegrex`) is verified in isolation against open-source instruction vector suites (e.g., `SingleStepTests`, ZEXDOC/ZEXALL, ARM/MIPS/VFPU suites) covering official instructions plus required stable undocumented opcodes (6502/Z80).
- Exact instruction-level cycle counts, flags, registers, and memory reads/writes are validated before wiring into a system bus.

### Tier 2: Headless Open-Source Test ROM Regression Suite (CI Mandatory)
- `apps/cli` runs curated, permissively licensed open-source hardware test ROMs/homebrews headlessly:
  - **NES**: `nestest`, Blargg CPU/PPU/APU suites, open mapper test ROMs (20+ v1 mappers)
  - **MSX**: C-BIOS boot checks, Z80/V9938/V9958/PSG/OPLL/Y8950/OPL4 open test ROMs, writable `.dsk` & `.cas` round-trip tests
  - **SNES**: Open 65816, PPU Modes 0–7, HDMA, SPC700/S-DSP, and 9 coprocessor math/vector suites
  - **NDS**: Open ARM7/ARM9/2D/GX 3D/IPC/HLE BIOS homebrew suites
  - **PSP**: Open MIPS/VFPU/GU/`sce*` HLE kernel syscall suites
- **Manifest-Driven Test Asset Procurement (`tests/fetch-suites.toml`)**:
  - Zero ROM/BIOS/archive binaries are committed to Git.
  - `tests/fetch-suites.toml` lists each open-source suite's upstream URL, explicit permissive license (`MIT`, `BSD`, `Zlib`, `CC0`, `Public Domain`), and **pinned SHA-256 checksum**.
  - A fetcher downloads and verifies checksums into git-ignored `local/test-suites/` and is cached across GitHub Actions runs.

### Tier 3: Local Black-Box Reference Oracle Comparison (`wasmulator compare`)
- Existing mature emulators (run strictly locally by developers) serve **exclusively as black-box behavioral oracles** — never by reading or porting their source code.
- `wasmulator compare` compares external oracle outputs (trace logs, PNG frames, WAV audio) against `wasmulator` outputs to pinpoint the exact divergent instruction, frame, or audio channel.

---

## 2. CLI Subcommands Specification (`apps/cli`)

```text
wasmulator run        --system <id> --media <path> [--bios <path>] --frames <N>
                      [--movie <in.wmov|in.wmov.jsonl>] [--record-movie <out.wmov>]
                      [--dump-frame <out.png>] [--dump-audio <out.wav>]
                      [--dump-trace <out.jsonl>]

wasmulator test-suite --manifest tests/suites/<system>.toml [--filter <name>]

wasmulator bench      --system <id> --media <path> --frames <N> [--warmup <W>]
                      --json-out bench.json

wasmulator compare    --mode <trace|frame|audio>
                      --actual <wasmulator-artifact>
                      --oracle <reference-artifact>
                      [--tolerance <cfg>]

wasmulator movie      <export|import> <input> <output>

wasmulator tui        --system <id> --media <path> [--bios <path>]
                      [--graphics <auto|kitty|sixel|halfblock>]
                      [--audio | --mute]

wasmulator debug      --system <id> --media <path> [--bios <path>]
                      [--gdb <host:port>]
```

---

## 3. Full Terminal TUI & Debugger (`wasmulator tui` / `debug`)

`apps/cli` ships a full interactive terminal experience built on MIT-licensed `ratatui` + `crossterm` consuming `core-api::DebugInspector`:

- **Auto-Detected 3-Tier Terminal Graphics Output**:
  1. **Kitty Graphics Protocol** (sharp pixel framebuffer in Kitty, Ghostty, WezTerm, etc.)
  2. **Sixel Graphics** (xterm/Foot/iTerm2/Mintty when supported)
  3. **24-bit TrueColor UTF-8 Half-Block (`▀`) Fallback** (works universally in every modern TrueColor terminal)
- **4 Core Interactive Panels** (toggleable layout):
  1. **Live Display Viewport** (interactive keyboard/gamepad play + FPS/frame-time bar)
  2. **CPU Registers, Disassembly & Breakpoints** (step instruction, step scanline, step frame, run-to-PC)
  3. **Memory Hex & RAM Cheat Search Inspector** (live region selector: WRAM, VRAM, Cartridge, Main RAM)
  4. **PPU / VDP / VRAM / Palette Viewer** (tile sheets, palettes, sprites, layer toggles)
- **Interactive Hotkeys**: Quick SaveState/LoadState slots, real-time Rewind hold/step, Fast-Forward, `.wmov` recording toggle.
- **Optional Live Native Audio (`tui-audio` Cargo feature)**:
  - Backed by Apache-2.0 **`cpal`** behind an opt-in Cargo feature `tui-audio` (enabled for local developer TUI builds, **disabled in headless CI builds** so CI has zero OS audio library dependencies).
- **Optional GDB Remote Serial Protocol Stub (`wasmulator debug --gdb`)**:
  - Exposes `DebugInspector` registers, memory R/W, single-step, and hardware/software breakpoints to external GDB/LLDB clients (especially valuable for ARM/NDS and MIPS/PSP debugging).

---

## 4. Black-Box Oracle Comparison Protocol (`wasmulator compare`)

- **Trace Mode (`--mode trace`)**: Canonical JSONL (`{"cpu":0,"cycle":1240,"pc":"0xC000","op":"0x4C","regs":{...},"flags":"0x24"}`) or compact binary `.wtrc`. Reports first divergent instruction, ±10 instruction window, and register diff (supports optional cycle/flag masks).
- **Frame Mode (`--mode frame`)**:
  - **2D Systems (NES/MSX/SNES)**: Exact `xxHash64` and pixel-exact diff count (enforcing 2D bit-determinism).
  - **3D Systems (NDS/PSP)**: Perceptual **PSNR (dB)**, max per-channel delta, % mismatched pixels, and visual diff heatmap PNG (matching our Dual Determinism contract).
- **Audio Mode (`--mode audio`)**: DC-offset removal + cross-correlation lag alignment + windowed RMS envelope and FFT spectral magnitude distance (dB).

---

## 5. Automated Determinism, Rewind & SaveState Gates

Every system's CI suite enforces three invariants automatically:
1. **SaveState Split-Run Determinism**: `hash(run(N)) == hash(load(save(N/2)) + run(N/2))` (pixel+audio hash on 2D; `GpuCommandBuffer`+audio+state hash on 3D).
2. **Rewind Round-Trip Determinism**: Running `N` frames, rewinding `K` frames through the Dirty-Page XOR+`lz4` ring buffer, and replaying `K` frames with identical `.wmov` inputs produces bit-identical state and outputs.
3. **Cross-Target Parity**: Native CLI and `wasm32 + simd128` produce identical hashes (2D pixels / 3D `GpuCommandBuffer` + audio + SaveState) on identical `.wmov` scripts.
