# System Specification: NES (`crates/systems/sys-nes`)

- **Target Phase**: Phase 1 (Strict Single Phase Gate — 100% of v1 scope required before Phase 2)
- **WASM Artifact**: `wasmulator-nes.wasm` (`wasm32-unknown-unknown + simd128`)
- **Web Frame Budget**: **≤ 4.0 ms** (CLI native ≥ 20× realtime)
- **Determinism Class**: 2D Bit-Exact (pixels, audio, SaveState identical across CLI & WASM)
- **Native Frame Rate**: NTSC `39375000 / 655171 ≈ 60.0988 Hz` (PAL `50.0070 Hz` supported via region config)
- **Display & Calibration**: Single screen `256 × 240`, NTSC `8:7` PAR (vs `1:1` toggle), 8px top/bottom overscan crop toggle, built-in **mathematical NTSC YIQ palette** + optional user `.pal` load
- **BIOS / Firmware**: None required

---

## 1. Architecture & Shared Crates

- **`crates/chips/cpu-6502`**: Clean-room MOS 6502 / Ricoh 2A03 (decimal mode disabled on 2A03).
  - Exact **instruction-level cycle counts** (including page-crossing & branch penalties) + **stable undocumented/illegal opcodes** required by test suites and homebrew (`LAX`, `SAX`, `DCP`, `ISB`, `SLO`, `RLA`, `SRE`, `RRA`, `ANC`, `ALR`, `ARR`, `AXS`, `NOP` variants).
  - Static generic `Bus` trait for zero-overhead monomorphization.
- **Shared Audio Crates**: `crates/chips/sound-psg` (Sunsoft 5B) and `crates/chips/sound-opll` (VRC7 OPLL core) are built cleanly for sharing with `sys-msx` in Phase 2.
- **`sys-nes` Internal Modules**:
  - `bus`: 2 KiB WRAM, Fastmem page-mapped PRG-ROM/PRG-RAM (with Copy-on-Write patched pages for zero-overhead Game Genie ROM cheats & Dirty-Page bitset for Rewind), PPU/APU/IO register decoding, OAM DMA & DMC DMA cycle accounting.
  - `ppu`: Scanline/catch-up renderer with mid-scanline sync on scroll (`$2005`/`$2006`), mask (`$2001`), control (`$2000`), and palette writes; sprite-0 hit & overflow evaluation; outputs `Rgba8888` via active palette LUT.
  - `apu`: Pulse 1/2, Triangle, Noise, DMC, frame counter (4-step & 5-step IRQ), non-linear DAC mixer LUT + expansion audio mixing → **16-tap+ SIMD windowed-Sinc 48 kHz DRC resampler**.
  - `cartridge`: iNES 1.0 and NES 2.0 header parser, mirroring control (Horizontal, Vertical, Single-Screen, Four-Screen), battery-backed PRG-RAM with 2s debounced OPFS persistence.

---

## 2. v1 Mapper Compatibility Scope (20+ Major Mappers — All Required for Phase 1 Gate)

All mappers implement a static-dispatch `enum Mapper` inside `sys-nes`:

| iNES # | Common Name | Key Features |
| ---: | --- | --- |
| 0 | NROM | Direct 16/32 KiB PRG, 8 KiB CHR |
| 1 | MMC1 (SxROM) | Serial shift register, PRG/CHR banking, SRAM |
| 2 | UxROM | 16 KiB switchable PRG bank |
| 3 | CNROM | 8 KiB switchable CHR bank |
| 4 | MMC3 (TxROM) | Fine PRG/CHR banking, A12 scanline IRQ counter |
| 5 | MMC5 (ExROM) | Extended attributes, vertical split screen, scanline IRQ, hardware multiplier, 2-pulse + PCM expansion audio |
| 7 | AxROM | 32 KiB PRG bank, single-screen mirroring |
| 9 | MMC2 (PxROM) | CHR latch auto-switching on tile `$FD`/`$FE` |
| 10 | MMC4 (FxROM) | 16 KiB PRG + dual CHR latches |
| 11 | Color Dreams | Combined PRG/CHR nibble switching |
| 19 | Namco 163 | Fine CHR/nametable banking, cycle IRQ, 1–8 ch wavetable expansion audio |
| 21 / 22 / 23 / 25 | VRC2 / VRC4 | Flexible PRG/CHR banking, scanline/cycle IRQ |
| 24 / 26 | VRC6 | PRG/CHR banking, IRQ, 3-ch expansion audio (2 pulse + sawtooth) |
| 34 | BNROM / NINA-001 | 32 KiB PRG switching / CHR banking |
| 66 | GxROM | Combined 32 KiB PRG + 8 KiB CHR switching |
| 69 | Sunsoft FME-7 / 5B | 8 KiB PRG/CHR banking, cycle IRQ, 3-ch PSG expansion audio (`sound-psg`) |
| 71 | Camerica / Codemasters | UxROM variant + single-screen mirroring |
| 85 | VRC7 | PRG/CHR banking, IRQ, FM expansion audio (`sound-opll` VRC7 patch table) |
| 118 | TxSROM | MMC3 with CHR bit-7 mirroring control |
| 119 | TQROM | MMC3 with mixed CHR-ROM and CHR-RAM |
| 206 | DxROM / Namco 108 | Simplified MMC3 subset |

---

## 3. Inputs, Cheats, Rewind & Inspector

- **Inputs**: Local 2P `Gamepad` (Port 0 & Port 1: `D-Pad`, `A`, `B`, `Select`, `Start`), plus responsive neutral SVG virtual touch controls on Web. *(v2 optional: Zapper, Four Score.)*
- **Cheats (v1)**: Raw RAM freeze, Pro Action Replay, and 6/8-char NES Game Genie (applied via Copy-on-Write patched PRG pages — zero hot-loop cost).
- **Rewind & Movie (v1)**: 1-frame snapshot stride XOR+`lz4` Rewind; full `.wmov` record/replay.
- **TUI / `DebugInspector`**: 6502 registers/disassembly, WRAM/PRG/CHR hex, nametable + pattern table + OAM + palette viewer, breakpoints & optional GDB-stub.

---

## 4. SaveState Sections (`SystemId::Nes`)

- `CPU_6502`, `PPU`, `APU`, `WRAM`, `MAPPER`, `SCHEDULER`, `INPUT_LATCH`.

---

## 5. Strict Phase 1 Verification & Exit Criteria

1. **Tier 1 (CPU)**: 100% pass on 6502 `SingleStepTests` (official + targeted stable illegal opcodes).
2. **Tier 2 (Manifest-Fetched Open Test ROMs)**:
   - `nestest` golden CPU trace match (0 divergences).
   - Blargg CPU instruction, branch timing, APU basics/IRQ/DMC, PPU vbl/nmi/sprite-0 hit suites.
   - Open mapper test ROMs covering MMC1, MMC3 IRQ, MMC5, VRC6/7, FME-7, N163, and banking modes.
3. **Tier 3 (Black-Box Oracle)**: `wasmulator compare` exact 2D pixel/trace/audio parity against external reference outputs on local verification runs.
4. **Platform & Performance**: Web Worker **≤ 4.0 ms**, CLI **≥ 20× realtime**, SaveState ≤ 2 ms & 100% deterministic, Rewind + `.wmov` + Cheats + Full TUI (`wasmulator tui`) + compliance/SBOM gates all green.
