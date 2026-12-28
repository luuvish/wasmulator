# System Specification: MSX / MSX2 / MSX2+ (`crates/systems/sys-msx`)

- **Target Phase**: Phase 2 (Retro Computer Pilot — validates Keyboard, Mouse, FDD, BIOS Slots, Chip Reuse)
- **WASM Artifact**: `wasmulator-msx.wasm`
- **Web Frame Budget**: **≤ 4.0 ms** (CLI native ≥ 15× realtime)
- **Native Frame Rate**: NTSC `60 Hz` / PAL `50 Hz` selectable per machine profile
- **Display**: Single screen, up to `512 × 424` (interlaced Screen 6/7/8/10/11/12), aspect `4:3`
- **BIOS / Firmware**: Open-source **C-BIOS** supported out of the box (runtime load) + **BYO-BIOS** slots (`MAIN`, `SUB`, `DISK`, `FMPAC`, `KANJI`) stored locally in OPFS

---

## 1. v1 Full Lineup Scope (MSX1 · MSX2 · MSX2+)

`sys-msx` exposes three selectable machine presets sharing one modular slot architecture:

1. **MSX1**: Z80A @ 3.58 MHz, 64 KiB RAM, **TMS9918A** VDP (16 KiB VRAM, Screens 0–3, Sprite Mode 1), PSG (AY-3-8910), 2 Cartridge Slots.
2. **MSX2**: Z80A @ 3.58 MHz, Memory Mapper (256 KiB – 4 MiB RAM), **V9938** VDP (128 KiB VRAM, Screens 0–8 including 80-col text, bitmap modes, 16/512 programmable palette, Sprite Mode 2, hardware VDP command blitter, vertical scroll, line IRQ), RTC (RP5C01), FDD controller.
3. **MSX2+**: All MSX2 features + **V9958** VDP (horizontal smooth scroll registers R#25–R#27, **YJK & YAE 19,268-color Screen 10/11/12** modes), built-in **MSX-MUSIC (YM2413 OPLL)**, Kanji ROM slot.

---

## 2. Shared Silicon & Subsystems

- **`crates/chips/cpu-z80`**: Clean-room Zilog Z80A (main + IX/IY + ED/CB/DDCB/FDCB opcodes, IM 0/1/2, HALT, R register, accurate flag behavior including XY/MEMPTR for test compliance).
- **`crates/chips/sound-psg`**: AY-3-8910 / YM2149 3-channel tone + noise + hardware envelope + I/O ports (joystick/mouse multiplexing).
- **`crates/chips/sound-opll`**: YM2413 (MSX-MUSIC / FM-PAC) 9-channel FM + rhythm mode (also reusable for NES VRC7 audio).
- **`crates/chips/fdc-disk`**: WD2793 / TC8566 floppy disk controller with 720 KiB / 360 KiB `.dsk` sector image read/write backed by writable `BlockStorage` (persisted via OPFS).
- **`sys-msx` Internal Modules**:
  - `slots`: 4 primary slots × 4 expanded subslots, 16 KiB page-table Fastmem dispatch (`[PageEntry; 4]`) rebuilt only on slot-register (`$A8` / `$FFFF`) or mapper (`$FC`–`$FF`) writes.
  - `vdp`: Unified scanline/catch-up TMS9918A / V9938 / V9958 renderer + VDP command engine (HMMC, YMMM, HMMM, HMMV, LMMC, LMCM, LMMM, LMMV, LINE, SRCH, PSET, POINT).
  - `scc`: Konami SCC (5-ch wavetable) and SCC+ sound cartridge audio.
  - `megarom`: Auto-detected & configurable cartridge mappers: Plain 8K/16K/32K/48K/64K, Konami, Konami SCC, ASCII8, ASCII16, R-Type, Cross Blaim, Linear, Super Lode Runner, Game Master 2 (SRAM).
  - `ppi`: Intel 8255 PPI (primary slot select, keyboard matrix row select, cassette clicker/LEDs).

---

## 3. Input & Media Descriptors

- **Inputs**:
  - `KeyboardMatrix` (11 rows × 8 cols, international & Japanese JIS keymap descriptors).
  - `Gamepad` (Port A & Port B: 4-way + Trigger A/B).
  - `Mouse` (MSX Mouse protocol over joystick port strobe, relative X/Y + 2 buttons).
- **Media Slots**:
  - Slot 0: Cartridge Slot A (`.rom` / `.mx1` / `.mx2`)
  - Slot 1: Cartridge Slot B (secondary cartridge or SCC/FM-PAC expansion)
  - Slot 2: Floppy Drive A (`.dsk`, writable + hot-swap)
  - Slot 3: Floppy Drive B (`.dsk`, optional multi-disk)

---

## 4. BIOS & Clean-Room Policy

- Repository includes **zero** proprietary MSX BIOS or Kanji ROMs.
- Default quick-boot mode uses open-source **C-BIOS** (MSX1/MSX2/MSX2+ profiles) loaded locally at runtime.
- Full BASIC and Disk-BASIC / MSX-DOS workflows are supported via **BYO-BIOS** files stored strictly in the user's local OPFS/CLI directory.

---

## 5. Verification & Exit Criteria

1. **Tier 1 (CPU)**: 100% pass on Z80 `SingleStepTests` and ZEXDOC/ZEXALL open-source Z80 verification suites.
2. **Tier 2 (Open Test ROMs & Homebrew)**:
   - Boot MSX1/MSX2/MSX2+ homebrew cartridges cleanly on C-BIOS (validating Screens 0–12, VDP commands, YJK/YAE, PSG/SCC/OPLL).
   - Open-source VDP & memory-mapper test ROMs pass headless frame hashes.
   - Writable `.dsk` sector read/write round-trip verified in CLI and OPFS.
3. **Tier 3 (Black-Box Oracle)**: `wasmulator compare` parity against external reference outputs.
4. **Performance**: Web Worker ≤ 4.0 ms (even in Screen 12 YJK + OPLL + SCC); CLI ≥ 15× realtime.
