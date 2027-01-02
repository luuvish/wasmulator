# Verification, CLI, Full TUI & Black-Box Oracle Specification

**wasmulator** treats verification and interactive inspection as first-class subsystems powered by `apps/cli`, while maintaining **100% clean-room separation** from external reference emulators.

---

## 1. Three-Tier Verification Pyramid

### Tier 1: Silicon / CPU Single-Step Unit Tests (CI Mandatory)
- Every CPU crate is verified in isolation against open-source instruction vector suites (e.g., `SingleStepTests`, `raxoft/z80test`, ARM/MIPS/VFPU/m68k/x86/SH-4/SH-2/PowerPC suites) covering official instructions plus required stable undocumented opcodes:
  - **Implemented (Phases 1–21, 16 CPU crates)**: `cpu-6502` (2A03 + MOS 6510 `$00`/`$01` & `RDY` + MOS 6507 + Atari 6502C SALLY `HALT` + WDC 65SC02 CMOS), `cpu-z80`, `cpu-65816`, `cpu-spc700`, `cpu-arm` (ARMv4T/ARMv5TE), `cpu-mips-allegrex`, `cpu-sm83`, `cpu-mips-r3000a`, `cpu-huc6280`, `cpu-m68k` (68000 + 68020 + 68030/FPU), `cpu-x86` (8086/V30/286/386DX/x87 + Stage 2 `jit-wasm`/`jit-native`), `cpu-mips-vr4300i` (VR4300i 64-bit MIPS III + COP0 TLB + COP1 FPU), `cpu-sh4` (Hitachi SH-4 @ 200 MHz + dual-bank FPU/SIMD + Store Queues + ITLB/UTLB), `cpu-sh2` (Dual Hitachi SH-2 @ 28.63 / 23.01 MHz + 4 KiB cache/scratchpad + DIVU + DMAC), `cpu-tlcs900h` (Toshiba TLCS-900/H TMP95C061 @ 6.144 MHz + 4-bank RFP + MicroDMA), and `cpu-v810` (NEC V810 32-bit RISC @ 20 MHz + 12 Bitstring ops + IEEE-754 FPU + Nintendo extended ops).
  - **Planned (Phases 22–25, 2 new CPU crates + `cpu-arm` extensions)**: `cpu-arm` extended to **ARMv6K** (3DS ARM11 MPCore + VFPv2, P22) and **ARMv7-A** (Vita Cortex-A9 + NEON, P25), `cpu-ppc` (P23), and `cpu-mips-ee` (P24).
- Exact instruction-level cycle counts, flags, registers, and memory reads/writes are validated before wiring into a system bus.

### Tier 2: Headless Open-Source Test ROM Regression Suite (CI Mandatory)
- `apps/cli` runs curated, permissively licensed open-source hardware test ROMs/homebrews headlessly:
  - **Implemented (Phases 1–21, 31 suites in `tests/suites/*.toml`)**:
    - *v1 (Phases 1–5)*: NES (`nestest`, Blargg, 20+ mappers), MSX (C-BIOS, VDP/audio/FDC/CAS), SNES (65816/PPU/HDMA/APU/9 coprocessors), NDS (ARM/2D/GX 3D/IPC/HLE), PSP (MIPS/VFPU/GU/`sce*` HLE).
    - *Post-v1 Wave 1 (Phases 6–15 — Complete)*: GBA (`jsmolka/gba-tests`, open PPU/DMA/APU), GB/GBC (Blargg/Mooneye/SameSuite/acid2), PS1 (open CPU/GTE/GPU/SPU/CD-ROM), PC Engine (HuC6280/VDC/PSG/CD-ROM²), PC-8801 (Z80/OPN/FDC/HLE BIOS), Mega Drive & SMS/GG/SG-1000 (68k/VDP/YM2612/PSG), X68000/X68030 (68030/FPU/OPM/CRTC/CoW-HDD/HLE), PC-9801/PC-9821 (x86/GDC/PEGC/OPN/CoW-HDD/HLE), N64 (VR4300i/TLB/FPU/RSP/RDP LLE+HLE/HLE PIF), Dreamcast (SH-4/PVR2 OIT+Modifier Volumes/AICA ARM7DI/GD-ROM/Maple+VMU `display_id=1`/HLE BIOS).
    - *Post-v1 Wave 2 (Phases 16–21 — 15/15 Complete)*: Saturn (Dual SH-2/VDP1 `SHADER_SATURN_VDP1`/VDP2/SCSP/CD-Block/HLE BIOS), Sega 32X (`sys-32x` Dual SH-2/SuperVDP/PWM/HLE MARS), SNK Neo Geo AES/MVS (68k/Z80/LSPC2/YM2610 OPNB/LRU/HLE BIOS), Capcom CPS-1/CPS-2 (68k/Z80/CPS-A/B/2 PPU/TATE/YM2151/`sound-okim6295`/HLE QSound/93C46 EEPROM), WonderSwan/Color (`sys-ws` V30MZ/PPU/TATE/4-ch wavetable+Hyper Voice/Bandai 2001–2003), Neo Geo Pocket/Color (`sys-ngp` TLCS-900/H/Z80/K1GE–K2GE/T6W28+DAC/Flash/HLE BIOS), Nintendo Virtual Boy (`sys-vb` V810/VIP 32-world dual-eye stereo/VSU 6-ch/SRAM), IBM PC/MS-DOS (`sys-dos` 8086–386DX+x87/CGA+composite/EGA/VGA Mode 13h & Mode X/SVGA VBE 2.0/OPL2–3+SB16/uPD765A+CoW HDD+MSCDEX/HLE BIOS & DOS), Fujitsu FM Towns (`sys-fmtowns` 386DX+x87/Dual-Layer CRTC+1024 sprites/YM2612+`sound-rf5c68`+CD-DA/uPD71071+CDC+CoW SCSI HDD+CMOS/HLE BIOS+`jis-font`), Sega Mega-CD/Sega CD (`sys-mcd` Main+Sub 68k+Z80/Gate Array IPC+Word RAM 1M/2M+ASIC affine stamp+Font Expansion/CDC DMA+`sound-rf5c68`+CD-DA/Internal+Cart BRAM/HLE CD boot), Commodore 64 (`sys-c64` MOS 6510+PLA/VIC-II 6569 & 6567R8 badlines+8 sprites+border opening+FLI/`sound-sid` MOS 6581 & 8580 multimode filter+digi-boost/dual CIA 6526/IEC 1541 `.d64` & `.prg`/EasyFlash `.crt`/HLE Kernal & PETSCII), Commodore Amiga 500/1200 (`sys-amiga` MC68000 OCS/ECS & MC68020 AGA/Agnus-Alice Copper & 4-ch Blitter/Denise-Lisa 8-bitplane+DPF+EHB+HAM6/8/Paula 4-ch DMA+ADKCON+LED filter/dual CIA 8520/4× `.adf`+CoW `WCOV` `.hdf`/HLE Kickstart stub), ColecoVision (`sys-coleco` Z80A/TMS9918A 4 modes+32 sprites/SN76489+SGM AY-3-8910 & 32 KiB RAM/MegaCart & 24C08-256 EEPROM/2P 12-key keypad/HLE OS7 BIOS), Atari 2600/7800 (`sys-atari` MOS 6507 & 6502C SALLY DMA/color-clock TIA `HMOVE`+`VDEL`+15 collisions/RIOT 6532/13 mappers incl. `DPC+`/MARIA `160A`–`320D` & `DLI`/cartridge POKEY `$4000`–`$0450`/High Score Cart & SaveKey), Atari Lynx (`sys-lynx` WDC 65SC02 & `MAPCTL`/Suzy SCB 8.8 scaling-tilting-collision & 16×16 math/Mikey timers & `160×102` 12-bit LCD HBlank splits/dynamic Normal & ±90° TATE/4-ch LFSR-PCM Lynx II stereo/`.lnx`-`.o` & `93Cxx` EEPROM/HLE boot).
  - **Implemented — Local Native Server (Phase 5.5)**: `LocalServerProtocol v1` Dual-Host conformance suite (`WASMULATOR_RUST_CLI_BIN=... npm --prefix apps/server test`) passing identically against both `wasmulator serve` (Rust CLI, `cargo test -p wasmulator-cli --test serve_cli --release`) and `@wasmulator/server` (`napi-rs`, `cargo test -p wasmulator-server-napi --release`), loopback/Host/Origin/pairing-token/directory-jail security checks, standalone unified host `wgpu` (`cargo test -p wasmulator-renderer-wgpu --release`), shared native engine (`cargo test -p wasmulator-native-engine --release`), adaptive Raw/LZ4 & `WebCodecs` transport checks (`cargo test -p wasmulator-local-server --release`), and **Cranelift Stage 1 ↔ Stage 2B bit-exact parity** (`cargo test -p wasmulator-jit-native --release`, `cargo test -p wasmulator-cpu-mips-allegrex --features native-jit --release`, `cargo test -p wasmulator-psp --features native-jit --release`, `cargo test -p wasmulator-cpu-mips-vr4300i --features native-jit --release`, `cargo test -p wasmulator-n64 --features native-jit --release`, `cargo test -p wasmulator-cpu-sh4 --features native-jit --release`, `cargo test -p wasmulator-dc --features native-jit --release`, `cargo test -p wasmulator-cpu-sh2 --features native-jit --release`, `cargo test -p wasmulator-saturn --features native-jit --release`, `cargo test -p wasmulator-32x --features native-jit --release`, `cargo test -p wasmulator-cpu-x86 --features native-jit --release`, `cargo test -p wasmulator-dos --features native-jit --release`, `cargo test -p wasmulator-fmtowns --features native-jit --release`) on `x86_64` and `aarch64`.
  - **Planned — Wave 3 Dual Exit Gate (Phases 22–25, 4 suites)**: Nintendo 3DS (`devkitARM`/`libctru`), GameCube (`devkitPPC`/`libogc`), PS2 (`ps2sdk`), and PS Vita (`VitaSDK`) — enforcing strict 60fps (`≤ 14.0 ms`) on the 64-bit Local Native Server + Cranelift JIT + host `wgpu` alongside deterministic `wasm32` boot and core verification.
- **Manifest-Driven Test Asset Procurement (`tests/fetch-suites.toml`)**:
  - Zero ROM/BIOS/archive binaries are committed to Git.
  - `tests/fetch-suites.toml` lists each open-source suite's upstream URL, explicit permissive license (`MIT`, `BSD`, `Zlib`, `CC0`, `Public Domain`), and **pinned SHA-256 checksum**.
  - A fetcher downloads and verifies checksums into git-ignored `local/test-suites/` and is cached across GitHub Actions runs.

### Tier 3: Local Black-Box Reference Oracle Comparison & Functional-Category QA Checklist
- Existing mature emulators (run strictly locally by developers) serve **exclusively as black-box behavioral oracles** — never by reading or porting their source code.
- `wasmulator compare` compares external oracle outputs (trace logs, PNG frames, WAV audio) against `wasmulator` outputs to pinpoint the exact divergent instruction, frame, or audio channel.
- **Phase Closure Local QA Gate**: Every phase closes only after passing its Official CI Exit Gate **plus 3–5 functional-category local real-game QA scenarios** defined in `docs/systems/<system>.md` (e.g., 2D+3D alpha blending, >64 MiB streaming, CoW HDD persistence, HLE BIOS boot). To honor strict clean-room & trademark hygiene, `docs/` records only neutral functional categories — **never commercial titles, dump tags, or commercial ROM hashes**. Individual per-title bugs discovered after phase closure are tracked on a maintenance track without blocking subsequent phases.

### CI & CLI Scaling Architecture (Phase 4.5 & Phase 5.5)
- **Declarative Matrix + Path-Filtered CI (`.github/workflows/ci.yml`)**: PRs run compliance + shared core/web checks + Phase 5.5 `phase55-local-server` (Cranelift JIT, `crates/host/*`, `serve_cli`, and Dual-Host Rust CLI + `napi-rs` `LocalServerProtocol v1` conformance when host/server/JIT/packaging paths change) + only the affected system matrix slices (`crates/systems/sys-<id>`, its chip dependencies, and its `tests/suites/<id>.toml` + `.wasm` budget + benchmark). Pushes to `main` and scheduled nightly workflows execute the complete multi-system & Phase 5.5 matrix.
- **Per-System & Server `apps/cli` Cargo Features**: `apps/cli/Cargo.toml` exposes opt-in per-system features (currently active: `sys-nes`, `sys-msx`, `sys-snes`, `sys-nds`, `sys-psp`, `sys-gba`, `sys-gb`, `sys-psx`, `sys-pce`, `sys-pc88`, `sys-md`, `sys-32x`, `sys-mcd`, `sys-sms`, `sys-x68k`, `sys-pc98`, `sys-n64`, `sys-dc`, `sys-saturn`, `sys-neogeo`, `sys-cps`, `sys-ws`, `sys-ngp`, `sys-vb`, `sys-dos`, `sys-fmtowns`, `sys-c64`, `sys-amiga`, `sys-coleco`, `sys-atari`, `sys-lynx`; expanding through `sys-vita` across Phases 22–25) plus `server` (`wasmulator-local-server`) and `native-jit` (`wasmulator-psp/native-jit`, `wasmulator-n64/native-jit`, `wasmulator-dc/native-jit`, `wasmulator-saturn/native-jit`, `wasmulator-32x/native-jit`, `wasmulator-dos/native-jit`, `wasmulator-fmtowns/native-jit`), consuming `wasmulator-native-engine` with `default` shipping all implemented engines + the Local Native Server while single-system dev/CI builds compile rapidly via `--no-default-features --features sys-<id>`.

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

wasmulator serve      [--port <P>] [--serve-web [DIR]] [--roms-dir <DIR>]
                      [--saves-dir <DIR>] [--firmware-dir <DIR>]
                      [--allow-origin <ORIGIN>] [--allow-lan]
                      [--rewind-mb <64..=512>] [--no-native-jit]
                      [--print-ready-json]  [Phase 5.5]
```

---

## 3. Full Terminal TUI & Debugger (`wasmulator tui` / `debug`)

`apps/cli` ships a full interactive terminal experience built on MIT-licensed `ratatui` + `crossterm` consuming `wasmulator-core-api::DebugInspector`:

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
  - **2D Systems (NES, MSX, SNES, GBA, GB/GBC, PCE, PC-88, MD, 32X, Mega-CD, SMS, X68k, PC-98, Neo Geo, CPS-1/CPS-2, WonderSwan/Color, NGP/NGPC, Virtual Boy, IBM PC/MS-DOS, FM Towns, Commodore 64, Commodore Amiga 500/1200, ColecoVision, Atari 2600/7800, and Atari Lynx)**: Exact `xxHash64` and pixel-exact diff count (enforcing 2D bit-determinism).
  - **3D Systems (NDS, PSP, PS1, N64, Dreamcast, Saturn, plus planned Wave 3 3DS, GameCube, PS2, and PS Vita)**: Perceptual **PSNR (dB)**, max per-channel delta, % mismatched pixels, and visual diff heatmap PNG (matching our Dual Determinism contract).
- **Audio Mode (`--mode audio`)**: DC-offset removal + cross-correlation lag alignment + windowed RMS envelope and FFT spectral magnitude distance (dB).

---

## 5. Automated Determinism, Rewind & SaveState Gates

Every system's CI suite enforces three invariants automatically:
1. **SaveState Split-Run Determinism**: `hash(run(N)) == hash(load(save(N/2)) + run(N/2))` (pixel+audio hash on 2D; `GpuCommandBuffer`+audio+state hash on 3D).
2. **Rewind Round-Trip Determinism**: Running `N` frames, rewinding `K` frames through the Dirty-Page XOR+`lz4` ring buffer, and replaying `K` frames with identical `.wmov` inputs produces bit-identical state and outputs.
3. **Cross-Target Parity**: Native CLI and `wasm32 + simd128` produce identical hashes (2D pixels / 3D `GpuCommandBuffer` + audio + SaveState) on identical `.wmov` scripts.
