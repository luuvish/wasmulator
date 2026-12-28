# System Specification: NES (`crates/systems/sys-nes`)

- **Target Phase**: Phase 1 (Pilot System #1)
- **WASM Artifact**: `wasmulator-nes.wasm`
- **Web Frame Budget**: **≤ 4.0 ms** (CLI native ≥ 20× realtime)
- **Native Frame Rate**: NTSC `39375000 / 655171 ≈ 60.0988 Hz` (PAL `50.0070 Hz` supported via region config)
- **Display**: Single screen, `256 × 240`, aspect `4:3` (optional 8-line overscan crop in Web UI)
- **BIOS / Firmware**: None required

---

## 1. Architecture & Shared Crates

- **`crates/chips/cpu-6502`**: Clean-room MOS 6502 / Ricoh 2A03 (decimal mode disabled on 2A03). Generic `Bus` trait for zero-overhead monomorphized memory access. Supports official opcodes plus stable illegal opcodes used by test suites/homebrew.
- **`sys-nes` Internal Modules**:
  - `bus`: 2 KiB internal WRAM, fast page-mapped PRG-ROM/PRG-RAM dispatch, PPU/APU/IO register decoding, OAM DMA & DMC DMA cycle accounting.
  - `ppu`: Scanline/catch-up renderer with mid-scanline sync on scroll (`$2005`/`$2006`), mask (`$2001`), control (`$2000`), and palette writes; sprite-0 hit & overflow evaluation; 64-color NTSC palette LUT (`Rgba8888`).
  - `apu`: Pulse 1/2, Triangle, Noise, DMC, frame counter (4-step & 5-step IRQ), non-linear DAC mixer LUT → 48 kHz `DrcResampler`. Supports mapper expansion audio mixing (VRC6, VRC7, Namco 163, Sunsoft 5B).
  - `cartridge`: iNES 1.0 and NES 2.0 header parser, mirroring control (Horizontal, Vertical, Single-Screen, Four-Screen), battery-backed PRG-RAM flush to `BlockStorage`.

---

## 2. v1 Mapper Compatibility Scope (20+ Major Mappers)

All mappers implement a static-dispatch `enum Mapper` inside `sys-nes` (avoiding `dyn` overhead on every PRG/CHR read):

| iNES # | Common Name | Key Features |
| ---: | --- | --- |
| 0 | NROM | Direct 16/32 KiB PRG, 8 KiB CHR |
| 1 | MMC1 (SxROM) | Serial shift register, PRG/CHR banking, SRAM |
| 2 | UxROM | 16 KiB switchable PRG bank |
| 3 | CNROM | 8 KiB switchable CHR bank |
| 4 | MMC3 (TxROM) | Fine PRG/CHR banking, A12 scanline IRQ counter |
| 5 | MMC5 (ExROM) | Extended attributes, split screen, scanline IRQ, multiplier, expansion audio |
| 7 | AxROM | 32 KiB PRG bank, single-screen mirroring |
| 9 | MMC2 (PxROM) | CHR latch auto-switching on tile `$FD`/`$FE` |
| 10 | MMC4 (FxROM) | 16 KiB PRG + dual CHR latches |
| 11 | Color Dreams | Combined PRG/CHR nibble switching |
| 19 | Namco 163 | Fine CHR/nametable banking, cycle IRQ, wavetable expansion audio |
| 21 / 22 / 23 / 25 | VRC2 / VRC4 | Flexible PRG/CHR banking, scanline/cycle IRQ |
| 24 / 26 | VRC6 | PRG/CHR banking, IRQ, 3-ch expansion audio (2 pulse + sawtooth) |
| 34 | BNROM / NINA-001 | 32 KiB PRG switching / CHR banking |
| 66 | GxROM | Combined 32 KiB PRG + 8 KiB CHR switching |
| 69 | Sunsoft FME-7 / 5B | 8 KiB PRG/CHR banking, cycle IRQ, 3-ch PSG expansion audio (reuses `sound-psg` concepts) |
| 71 | Camerica / Codemasters | UxROM variant + optional single-screen mirroring |
| 85 | VRC7 | PRG/CHR banking, IRQ, FM expansion audio (OPLL-derived patch set, shares `sound-opll` core) |
| 118 | TxSROM | MMC3 with CHR bit-7 mirroring control |
| 119 | TQROM | MMC3 with mixed CHR-ROM and CHR-RAM |
| 206 | DxROM / Namco 108 | Simplified MMC3 subset |

---

## 3. Input Descriptors

- Port 0 & Port 1: `Gamepad` (`Up`, `Down`, `Left`, `Right`, `A`, `B`, `Select`, `Start`).
- v2 optional: Zapper (`Pointer` absolute), Four Score (4P).

---

## 4. SaveState Sections (`SystemId::Nes`)

- `CPU_6502`, `PPU`, `APU`, `WRAM`, `MAPPER`, `SCHEDULER`, `INPUT_LATCH`.

---

## 5. Verification & Exit Criteria

1. **Tier 1 (CPU)**: 100% pass on 6502 `SingleStepTests` (all official opcodes + targeted illegal opcodes).
2. **Tier 2 (Open Test ROMs)**:
   - `nestest` golden CPU trace match (0 divergences through full automation sequence).
   - Blargg CPU instruction, branch timing, APU basics/IRQ/DMC, PPU vbl/nmi/sprite-0 hit core tests.
   - MMC3 IRQ and mapper banking open test ROMs.
3. **Tier 3 (Black-Box Oracle)**: `wasmulator compare` trace/frame/audio parity against external reference outputs on local test workloads.
4. **Performance**: Web Worker ≤ 4.0 ms; CLI ≥ 20× realtime; SaveState split-run determinism 100%.
