# System Specification: MSX / MSX2 / MSX2+ (`crates/systems/sys-msx`)

- **Target Phase**: Phase 2 (Strict Single Phase Gate — Maximum v1 Expansion across MSX1/2/2+)
- **WASM Artifact**: `wasmulator-msx.wasm` (`wasm32-unknown-unknown + simd128`)
- **Web Frame Budget**: **≤ 4.0 ms** (CLI native ≥ 15× realtime — including V9958 YJK/YAE + OPL4 + Y8950 mixing)
- **Determinism Class**: 2D Bit-Exact (pixels, audio, SaveState identical across CLI & WASM)
- **Native Frame Rate**: NTSC `60 Hz` / PAL `50 Hz` selectable per machine profile
- **Display**: Single screen, dynamic 256px / 512px horizontal resolution up to `512 × 424` (interlaced Screen 6/7/8/10/11/12), `4:3` aspect ratio
- **BIOS / Firmware**: Open-source **C-BIOS** (runtime load via `tests/fetch-suites.toml` / user select) + local OPFS/CLI **BYO-BIOS** (`MAIN`, `SUB`, `DISK`, `FMPAC`, `KANJI`, **Korean Hangul ROM**) + **OPL4 BYO wavebank (`yrw801`) or optional CC0/MIT open wavebank**

---

## 1. v1 Full Lineup Scope (MSX1 · MSX2 · MSX2+ · Korean Profiles)

`sys-msx` exposes selectable machine presets sharing one unified slot/subslot architecture:

1. **MSX1**: Z80A @ 3.58 MHz, 64 KiB RAM, **TMS9918A** VDP (16 KiB VRAM, Screens 0–3, Sprite Mode 1), PSG (AY-3-8910), 2 Cartridge Slots.
2. **MSX2**: Z80A @ 3.58 MHz, Memory Mapper (256 KiB – 4 MiB RAM), **V9938** VDP (128 KiB VRAM, Screens 0–8 incl. 80-col text, bitmap modes, 16/512 palette, Sprite Mode 2, hardware VDP command engine, vertical scroll, line IRQ), RTC (RP5C01), FDD controller.
3. **MSX2+**: All MSX2 features + **V9958** VDP (horizontal smooth scroll R#25–R#27, **YJK & YAE 19,268-color Screen 10/11/12** modes), built-in **MSX-MUSIC (YM2413 OPLL)**, Kanji ROM slot.
4. **Korean MSX2 / MSX2+ Profile**: Full support for **Korean BYO-BIOS & Hangul ROM slots** (Daewoo/Zemmix style slot layouts) paired with **Korean 2-bulsik (두벌식) keyboard matrix mapping**.

---

## 2. Shared Silicon & Audio/Peripheral Expansion (Full v1)

- **`crates/chips/cpu-z80`**: Clean-room Zilog Z80A with **exact instruction-level cycle counts** + all official & undocumented opcodes (`IXH/IXL/IYH/IYL`, `SLL`, `ED`/`CB`/`DDCB`/`FDCB`), IM 0/1/2, HALT, R register, and exact `XY`/`MEMPTR` flag behavior.
- **`crates/chips/sound-psg`**: AY-3-8910 / YM2149 (3-ch tone + noise + envelope + joystick/mouse I/O ports; shared with NES 5B).
- **`crates/chips/sound-opll`**: YM2413 (MSX-MUSIC / FM-PAC, 9-ch FM + rhythm; shared with NES VRC7).
- **`crates/chips/sound-y8950`**: **MSX-AUDIO (`Y8950`)** — OPL1-compatible 9-ch FM + 4-bit ADPCM playback/recording RAM + audio timers/status registers.
- **`crates/chips/sound-opl4`**: **MoonSound (`YMF278B OPL4`)** —
  - **FM / OPL3 engine**: 100% clean-room built-in synthesis requiring **zero proprietary ROM**.
  - **24-channel PCM Wavetable engine**: Strictly complies with MIT/clean-room policy — loads user-supplied **BYO wavetable ROM (`yrw801`)** from local OPFS/CLI **or** an optional runtime-loaded **CC0/MIT open replacement wavebank**; if neither is supplied, FM operates normally and PCM emits safe silence with a non-blocking notice.
- **`crates/chips/fdc-disk`**: WD2793 / TC8566 floppy disk controller for 720 KiB / 360 KiB `.dsk` images backed by writable `BlockStorage` (2s debounced OPFS persistence).
- **Audio Mixing**: All active sound chips (PSG + SCC/SCC+ + OPLL + Y8950 + OPL4) mix into the shared **16-tap+ SIMD windowed-Sinc 48 kHz DRC resampler** (`wasm32 simd128`).
- **`sys-msx` Internal Modules**:
  - `slots`: 4 primary × 4 expanded subslots, 16 KiB Fastmem page-table (`[PageEntry; 4]`) + Dirty-Page bitset for Rewind.
  - `vdp`: Unified scanline/catch-up **TMS9918A / V9938 / V9958** renderer + full VDP command engine (`HMMC`, `YMMM`, `HMMM`, `HMMV`, `LMMC`, `LMCM`, `LMMM`, `LMMV`, `LINE`, `SRCH`, `PSET`, `POINT`) + SIMD YJK/YAE-to-RGBA conversion.
  - `scc`: Konami SCC (5-ch wavetable) and SCC+ sound cartridge.
  - `megarom`: Auto-detected & selectable mappers (Plain 8K–64K, Konami, Konami SCC, ASCII8, ASCII16, R-Type, Cross Blaim, Linear, Super Lode Runner, Game Master 2 SRAM, MSX-DOS2).
  - `cassette`: **`.cas` cassette tape image loader** (standard MSX `.cas` header parsing + BIOS/PPI tape pulse/byte streaming, fast-load & realtime motor control).
  - `ppi`: Intel 8255 PPI (primary slot select, keyboard matrix scan, cassette interface, caps/kana/hangul LEDs).

---

## 3. Input & Media Descriptors

- **Inputs**:
  - `KeyboardMatrix` (11 rows × 8 cols) supporting **International, Japanese JIS, and Korean 2-bulsik (두벌식)** layouts.
  - Local 2P `Gamepad` (Port A & Port B: 4-way + Trigger A/B).
  - `Mouse` (MSX Mouse protocol over joystick port strobe, relative X/Y + 2 buttons, Web pointer lock).
- **Media Slots**:
  - Slot 0 & Slot 1: Cartridge Slots A & B (`.rom` / `.mx1` / `.mx2`, or SCC/FM-PAC/MSX-AUDIO/MoonSound expansion carts)
  - Slot 2 & Slot 3: Floppy Drives A & B (`.dsk`, writable + hot-swap)
  - Slot 4: Cassette Deck (`.cas`, rewind/fast-forward tape index)

---

## 4. SaveState, Rewind, Cheats & TUI

- **SaveState (`SystemId::Msx`)**: `CPU_Z80`, `VDP`, `VRAM`, `SLOTS_MAPPER`, `RAM`, `PSG`, `SCC`, `OPLL`, `Y8950`, `OPL4`, `PPI`, `RTC`, `FDC`, `CASSETTE`, `SCHEDULER`.
- **Rewind & Movie (v1)**: 1-frame stride XOR+`lz4` Rewind; `.wmov` record/replay including keyboard matrix & mouse deltas.
- **Cheats (v1)**: Raw RAM cheats & RAM Search via `DebugInspector`.
- **TUI (`wasmulator tui`)**: Z80 registers/disassembly, slot/page map view, VRAM tile/palette/sprite inspector, breakpoints & optional GDB-stub.

---

## 5. Strict Phase 2 Verification & Exit Criteria

1. **Tier 1 (CPU)**: 100% pass on Z80 `SingleStepTests` and open-source `ZEXDOC`/`ZEXALL` suites.
2. **Tier 2 (Open Test ROMs & Homebrew)**:
   - Open MSX1/MSX2/MSX2+ homebrew & VDP tests pass on C-BIOS (Screens 0–12, VDP commands, YJK/YAE, H-scroll, PSG/SCC/OPLL/Y8950/OPL4 FM + open wavebank).
   - Writable `.dsk` sector persistence (CLI & OPFS) and `.cas` loading verified.
   - Korean 2-bulsik, JIS, and International keyboard matrix & MSX Mouse tests pass.
3. **Tier 3 (Black-Box Oracle)**: `wasmulator compare` exact 2D pixel/trace/audio parity against external reference outputs.
4. **Performance**: Web Worker **≤ 4.0 ms** (including Screen 12 YJK + OPL4 + Y8950), CLI **≥ 15× realtime**, SaveState/Rewind/Movie/TUI/compliance gates green.
