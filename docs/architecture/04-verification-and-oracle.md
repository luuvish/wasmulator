# Verification, CLI, Full TUI & Black-Box Oracle Specification

**wasmulator** treats verification and interactive inspection as first-class subsystems powered by `apps/cli`, while maintaining **100% clean-room separation** from external reference emulators.

---

## 1. Three-Tier Verification Pyramid

### Tier 1: Silicon / CPU Single-Step Unit Tests (CI Mandatory)
- Every CPU crate (`cpu-6502`, `cpu-z80`, `cpu-65816`, `cpu-spc700`, `cpu-arm`, `cpu-mips-allegrex`, and Post-v1 `cpu-sm83`, `cpu-mips-r3000a`, `cpu-huc6280`, `cpu-m68k` [68000+68030/FPU], `cpu-x86` [8086/V30/286/386/x87], `cpu-mips-vr4300i`, `cpu-sh4`) is verified in isolation against open-source instruction vector suites (e.g., `SingleStepTests`, `raxoft/z80test`, ARM/MIPS/VFPU/m68k/x86/SH-4 suites) covering official instructions plus required stable undocumented opcodes.
- Exact instruction-level cycle counts, flags, registers, and memory reads/writes are validated before wiring into a system bus.

### Tier 2: Headless Open-Source Test ROM Regression Suite (CI Mandatory)
- `apps/cli` runs curated, permissively licensed open-source hardware test ROMs/homebrews headlessly:
  - **v1 (Phases 1–5)**: NES (`nestest`, Blargg, 20+ mappers), MSX (C-BIOS, VDP/audio/FDC/CAS), SNES (65816/PPU/HDMA/APU/9 coprocessors), NDS (ARM/2D/GX 3D/IPC/HLE), PSP (MIPS/VFPU/GU/`sce*` HLE).
  - **Post-v1 (Phases 6–15)**: GBA (`jsmolka/gba-tests`, open PPU/DMA/APU), GB/GBC (Blargg/Mooneye/SameSuite/acid2), PS1 (open CPU/GTE/GPU/SPU/CD-ROM), PC Engine (HuC6280/VDC/PSG/CD-ROM²), PC-8801 (Z80/OPN/FDC/HLE BIOS), Mega Drive & SMS/GG (68k/VDP/YM2612/PSG), X68000/X68030 (68030/FPU/OPM/CRTC/CoW-HDD/HLE), PC-9801/PC-9821 (x86/GDC/PEGC/OPN/CoW-HDD/HLE), N64 (`n64-systemtest`/RSP/RDP LLE+HLE), Dreamcast (SH-4/KallistiOS/PVR2/AICA/GD-ROM).
- **Manifest-Driven Test Asset Procurement (`tests/fetch-suites.toml`)**:
  - Zero ROM/BIOS/archive binaries are committed to Git.
  - `tests/fetch-suites.toml` lists each open-source suite's upstream URL, explicit permissive license (`MIT`, `BSD`, `Zlib`, `CC0`, `Public Domain`), and **pinned SHA-256 checksum**.
  - A fetcher downloads and verifies checksums into git-ignored `local/test-suites/` and is cached across GitHub Actions runs.

### Tier 3: Local Black-Box Reference Oracle Comparison & Functional-Category QA Checklist
- Existing mature emulators (run strictly locally by developers) serve **exclusively as black-box behavioral oracles** — never by reading or porting their source code.
- `wasmulator compare` compares external oracle outputs (trace logs, PNG frames, WAV audio) against `wasmulator` outputs to pinpoint the exact divergent instruction, frame, or audio channel.
- **Phase Closure Local QA Gate**: Every phase closes only after passing its Official CI Exit Gate **plus 3–5 functional-category local real-game QA scenarios** defined in `docs/systems/<system>.md` (e.g., 2D+3D alpha blending, >64 MiB streaming, CoW HDD persistence, HLE BIOS boot). To honor strict clean-room & trademark hygiene, `docs/` records only neutral functional categories — **never commercial titles, dump tags, or commercial ROM hashes**. Individual per-title bugs discovered after phase closure are tracked on a maintenance track without blocking subsequent phases.

### CI & CLI Scaling Architecture (Phase 4.5+)
- **Declarative Matrix + Path-Filtered CI (`.github/workflows/ci.yml`)**: PRs run compliance + shared core/web checks + only the affected system matrix slices (`crates/systems/sys-<id>`, its chip dependencies, and its `tests/suites/<id>.toml` + `.wasm` budget + benchmark). Pushes to `main` and scheduled nightly workflows execute the complete multi-system matrix.
- **Per-System `apps/cli` Cargo Features**: `apps/cli/Cargo.toml` exposes opt-in per-system features (`sys-nes`, `sys-msx`, ..., `sys-dc`) with `default = ["all-systems"]` so full native builds include every implemented engine while single-system dev/CI builds compile rapidly via `--no-default-features --features sys-<id>`.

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
