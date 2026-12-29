# Architecture Overview

## 1. Design Philosophy: Three-Tier Modularity

Multi-system emulator platforms fail when they either (a) duplicate platform plumbing in every emulator or (b) force every emulated hardware bus through slow virtual abstractions. **wasmulator** avoids both traps using a strict **three-tier architecture**:

```text
+-----------------------------------------------------------------------------+
| Tier 3: Host Applications (apps/web, apps/cli, apps/bridge-node)            |
|  - Web: Vite + Pure Vanilla TS, Web Worker, WebGPU/WebGL2 (per-system 3D    |
|    shaders + built-in/custom post shaders), AudioWorklet, OPFS, Virtual Pad |
|  - Optional Local Native Bridge (Phase 5.5+): Dual first-class bridges      |
|    (wasmulator bridge Rust CLI & @wasmulator/bridge Node napi-rs)           |
|    over crates/bridge-core + Host wgpu + Adaptive Raw/LZ4 & WebCodecs       |
|  - CLI & Full TUI: Batch Runner, Test Suites, Benchmarks, Black-Box Oracle  |
|    Diff, Movie Export/Import, Full Terminal TUI (Kitty/Sixel/Half-Block),   |
|    Optional cpal Live Audio & GDB-stub                                      |
+--------------------------------------+--------------------------------------+
                                       |  core-api (Hybrid ABI / BridgeProtocol v1)
+--------------------------------------v--------------------------------------+
| Tier 2: System Engines (crates/systems/sys-*) + Common & Bridge Runtimes    |
|  - Independent per-system cores -> 35 single-target wasm32+simd128 modules  |
|    (5 v1 + 30 Post-v1 across Phases 1–25: Wave 1, Wave 2 incl. 32X/MCD,     |
|    Wave 3 Next-Gen 3D)                                                      |
|  - Static-dispatch internal buses, Fastmem page tables (with Dirty-Page     |
|    tracking) & EventScheduler (zero dyn in hot loops)                       |
|  - runtime-common: 16-tap+ SIMD Sinc DRC, Input Mapper, BlockStorage LRU,   |
|    WMLT SaveState, Dirty-Page Rewind, WMOV Movie, Zero-Overhead CheatEngine |
|  - 2-Backend JIT + Bridge: runtime-jit (WASM-JIT), runtime-native-jit       |
|    (Cranelift ARM64/x86-64), bridge-core (host wgpu + BridgeProtocol v1)    |
+--------------------------------------+--------------------------------------+
                                       |  direct static Rust crate dependencies
+--------------------------------------v--------------------------------------+
| Tier 1: Reusable Silicon / Chip Crates (crates/chips/*)                     |
|  - Pure, no_std-compatible Rust chip implementations                        |
|  - CPUs: cpu-6502, cpu-z80, cpu-65816, cpu-spc700, cpu-arm (v4T/v5TE/v6K/   |
|    v7-A), cpu-mips-allegrex, cpu-ppc, cpu-mips-ee, etc.                     |
|    (BlockExecutor: Stage 1 IR+SIMD -> Stage 2 WASM-JIT / Cranelift Native)  |
|  - Sound/IO: sound-psg, sound-opll, sound-y8950, sound-opl4, sound-sdsp,    |
|    sound-opn, sound-rf5c68, cdrom-drive, fdc-disk, etc.                     |
+-----------------------------------------------------------------------------+
```

### Boundary Rules
- **Across the Core ↔ Host boundary (`core-api` + `wasm-bridge` / `bridge-core`)**:
  - In pure browser mode, **Hybrid ABI** (`wasm-bindgen` for lifecycle, metadata, and UI controls; **Raw Linear Memory pointer views** for hot per-frame `InputFrame`, 2D pixels, 48 kHz audio, 3D `GpuCommandBuffer`, and sync `BlockStorage` transfers) eliminates serialization overhead.
  - When paired with the optional **Local Native Bridge** ([`06-local-native-bridge.md`](06-local-native-bridge.md)), `apps/web`'s `CoreInstance` switches transparently to **`BridgeProtocol v1`** over localhost WebSocket (`ws://127.0.0.1`) backed by `crates/bridge-core`, executing the exact same `Machine` trait natively on 64-bit host hardware.
- **Inside a System Engine (`sys-*`)**: **Zero dynamic dispatch and zero heap allocation in CPU/PPU/APU inner loops**. Chips communicate with their system bus via generic trait bounds (`Cpu::step<B: Bus>(&mut self, bus: &mut B)`) that monomorphize completely at compile time.

---

## 2. Target Monorepo Layout (Phase 1+ Structure)

```text
wasmulator/
├── Cargo.toml                         # Cargo workspace (created in Phase 1)
├── deny.toml                          # cargo-deny MIT-compatible license & advisory gate
├── docs/                              # Authoritative specs & compliance docs
├── tests/
│   ├── fetch-suites.toml              # Pinned URL + license + SHA-256 open test manifest
│   └── suites/                        # Per-system open test manifests (metadata/hashes only)
├── tools/compliance/                  # Pre-commit & CI hygiene checks
├── crates/
│   ├── core-api/                      # Platform traits, 128B 4P InputFrame, Rumble/VMU, DebugInspector, ABI
│   ├── runtime-common/                # EventScheduler, Fastmem Dirty-Page, 16-tap+ SIMD Sinc
│   │                                  # DRC, LRU/CoW-Overlay BlockStorage, SaveState, Rewind, WMOV v2, Cheats
│   ├── runtime-jit/                   # Shared ISA-agnostic IR -> dynamic WASM-JIT emitter (on demand, Phase 5+)
│   ├── runtime-native-jit/            # Phase 5.5 Cranelift (Apache-2.0 WITH LLVM-exception) ARM64/x86-64 JIT behind BlockExecutor
│   ├── bridge-core/                   # Phase 5.5 shared Local Native Bridge session, host wgpu renderer,
│   │                                  # adaptive Raw/LZ4 + WebCodecs H.264/AV1 video encoder, BridgeProtocol v1
│   ├── napi-bridge/                   # Phase 5.5 Node.js napi-rs bridge bindings over bridge-core (@wasmulator/bridge)
│   ├── wasm-bridge/                   # Hybrid ABI (wasm-bindgen + raw linear-memory exports)
│   ├── chips/
│   │   ├── cpu-6502/                  # NES (2A03) [P1], C64 (6510), Atari 2600/7800 (6507/6502C), Lynx (65SC02)
│   │   ├── cpu-z80/                   # MSX, PC-8801, MD/32X/MCD, SMS/GG/SG-1000, Neo Geo, CPS, NGP, ColecoVision [P2]
│   │   ├── cpu-65816/                 # SNES Main CPU + SA-1 coprocessor [Phase 3]
│   │   ├── cpu-spc700/                # SNES Audio CPU + S-DSP [Phase 3]
│   │   ├── cpu-arm/                   # NDS ARM9+ARM7, GBA ARM7, DC AICA ARM7 [P4]; extended to ARMv6K
│   │   │                              # (3DS ARM11 MPCore + VFPv2 [P22]) & ARMv7-A (Vita Cortex-A9 + NEON [P25])
│   │   ├── cpu-mips-allegrex/         # PSP MIPS32 + VFPU (+ runtime-jit / runtime-native-jit) [Phase 5]
│   │   ├── cpu-sm83/                  # GB / GBC [Phase 7]
│   │   ├── cpu-mips-r3000a/           # PS1 R3000A + GTE [Phase 8]; reused as PS2 IOP [Phase 24]
│   │   ├── cpu-huc6280/               # PC Engine / SuperGrafx [Phase 9]
│   │   ├── cpu-m68k/                  # MD/32X/MCD [P11/16/19], X68k/X68030 (68030+FPU) [P12], Saturn SCSP, Neo Geo, CPS, Amiga
│   │   ├── cpu-x86/                   # PC-9801/9821 [P13], WonderSwan (V30MZ), IBM PC/DOS & FM Towns (8086-386DX+x87)
│   │   ├── cpu-mips-vr4300i/          # Nintendo 64 MIPS III 64-bit (+ runtime-jit / runtime-native-jit) [Phase 14]
│   │   ├── cpu-sh4/                   # Sega Dreamcast SH-4 (+ runtime-jit / runtime-native-jit) [Phase 15]
│   │   ├── cpu-sh2/                   # Sega Saturn & Sega 32X Dual SH-2 (+ runtime-jit / runtime-native-jit) [Phase 16]
│   │   ├── cpu-tlcs900h/              # SNK Neo Geo Pocket / Color Toshiba TLCS-900H [Phase 18]
│   │   ├── cpu-v810/                  # Nintendo Virtual Boy NEC V810 32-bit RISC [Phase 18]
│   │   ├── cpu-ppc/                   # Nintendo GameCube PowerPC 750CXe Gekko + Paired Singles (+ JIT) [Phase 23]
│   │   ├── cpu-mips-ee/               # PlayStation 2 MIPS64 R5900 Emotion Engine + 128-bit MMI + VU0/VU1 (+ JIT) [Phase 24]
│   │   ├── sound-psg/                 # AY-3-8910 / YM2149 (MSX, NES 5B, OPN/YM2610 SSG, ColecoVision SGM)
│   │   ├── sound-opll/                # YM2413 FM-PAC (MSX, NES VRC7, SMS FM)
│   │   ├── sound-y8950/               # MSX-AUDIO (Y8950 FM + ADPCM)
│   │   ├── sound-opl4/                # MoonSound (YMF278B OPL3 FM + wavetable PCM; OPL2/3 reused by DOS)
│   │   ├── sound-opn/                 # YM2203/YM2608/YM2612/YM2610 (PC-88, MD/32X/MCD, PC-98, Neo Geo, FM Towns) [Phase 10]
│   │   ├── sound-sn76489/             # DCSG PSG / T6W28 (MD/32X/MCD, SMS/GG/SG-1000, NGP/NGPC, ColecoVision) [Phase 11]
│   │   ├── sound-opm/                 # YM2151 OPM (Sharp X68000/X68030, Capcom CPS-1) [Phase 12]
│   │   ├── sound-okim6295/            # OKI MSM6295 4-ch ADPCM (Capcom CPS-1 / CPS-2) [Phase 17]
│   │   ├── sound-rf5c68/              # Ricoh RF5C68 8-ch PCM (FM Towns & Sega Mega-CD) [Phase 19]
│   │   ├── sound-sid/                 # MOS 6581 / 8580 SID analog multimode filter (Commodore 64) [Phase 20]
│   │   ├── fdc-disk/                  # WD2793 / TC8566 (MSX) + μPD765A (PC-88, X68k, PC-98, DOS, FM Towns)
│   │   ├── jis-font/                  # Compressed PD/MIT/CC0 16x16 JIS Kanji bitmap table (PC-88, X68k, PC-98, FM Towns) [Phase 10]
│   │   ├── snes-coproc/               # SNES expansion chips (DSP-1..4, SuperFX, Cx4, S-DD1, OBC1)
│   │   └── cdrom-drive/               # Pure-Rust MIT/Apache-2.0 .cue/.bin/.chd/CD-DA/XA (PS1, PCE-CD, DC, Saturn, DOS, FM Towns, Mega-CD, PS2) [Phase 8]
│   └── systems/
│       ├── sys-nes/ .. sys-psp/       # v1 systems (Phase 1–5) -> 5 .wasm modules
│       └── sys-gba/ .. sys-vita/      # Post-v1 expansion (Phase 6–25: Wave 1 + Wave 2 incl. sys-32x/sys-mcd + Wave 3) -> 30 independent .wasm modules (35 total)
└── apps/
    ├── cli/                           # Native Rust CLI (run, bridge [--serve-web], test-suite, bench, compare,
    │                                  # movie, debug --gdb) + Full Terminal TUI (ratatui/crossterm + cpal tui-audio)
    ├── bridge-node/                   # Phase 5.5 Node.js napi-rs Local Native Bridge package (npm @wasmulator/bridge)
    └── web/                           # Vite + Pure Vanilla TypeScript host shell (in-browser WASM + Local Native Bridge client)
```

---

## 3. Horizontal Chip & Resource Reuse Matrix

| Shared Crate / Module | NES | MSX (1/2/2+) | SNES | NDS | PSP |
| --- | :---: | :---: | :---: | :---: | :---: |
| `core-api` & `DebugInspector` | ✓ | ✓ | ✓ | ✓ | ✓ |
| `EventScheduler` & `16-tap+ SIMD Sinc DRC` | ✓ | ✓ | ✓ | ✓ | ✓ |
| `WMLT SaveState`, `Dirty-Page Rewind`, `WMOV`, `CheatEngine` | ✓ | ✓ | ✓ | ✓ | ✓ |
| `2D Presentation` + Built-in/Custom `.wshader.json` | ✓ | ✓ | ✓ | ✓ | ✓ |
| `3D GpuCommandBuffer` + Per-System Shaders (`1×–4×`) | — | — | — | `SHADER_NDS_3D` | `SHADER_PSP_GU` |
| `BlockStorage` (RAM / `FileReaderSync` / OPFS LRU) | RAM | RAM/DSK/CAS | RAM | Chunk LRU | Chunk+CSO+VFS |
| `Gamepad` / `Analog` / Local 2P | 2P Pad | 2P Pad | 2P Pad | 1P Pad | 1P Pad+Analog |
| `KeyboardMatrix` / `Mouse` / `Touch` / `Mic` | — | KB(JIS/Intl/2-bulsik)+Mouse | Mouse | Touch+Mic | — |
| `FirmwareSlot` (BYO / Open / HLE) | — | C-BIOS/BYO/OPL4 | HLE/BYO DSP | HLE/BYO | HLE |
| `sound-psg` / `sound-opll` | 5B / VRC7 | PSG / FM-PAC | — | — | — |
| `cpu-65816` | — | — | Main + SA-1 | — | — |
| `cpu-arm` | — | — | — | ARM9 + ARM7 | — |

### Post-v1 Wave 1 Silicon & Media Reuse (Phase 6 – Phase 15)

| Shared Crate / Capability | GBA | GB/GBC | PS1 | PCE/CD | PC-8801 | Mega Drive | SMS/GG/SG-1000 | X68000 | PC-9801 | N64 | Dreamcast |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `cpu-arm` (Phase 4) | ARM7 | — | — | — | — | — | — | — | — | — | AICA ARM7 |
| `cpu-z80` (Phase 2) | — | — | — | — | Dual Z80 | Sub CPU | Main CPU | — | — | — | — |
| `cpu-m68k` (Phase 11) | — | — | — | — | — | Main CPU | — | Main CPU | — | — | — |
| `sound-opn` (Phase 10) | — | — | — | — | OPN/OPNA | YM2612 | — | — | OPN/OPNA | — | — |
| `sound-opll` / `sound-sn76489` | — | — | — | — | — | SN76489 | Both | — | — | — | — |
| `fdc-disk` μPD765A (Phase 10) | — | — | — | — | `.d88` | — | — | `.xdf/.dim` | `.fdi/.d88` | — | — |
| `jis-font` Embedded Kanji (Phase 10) | — | — | — | — | Embedded | — | — | Embedded | Embedded | — | — |
| `cdrom-drive` `.chd`/CD-DA (Phase 8) | — | — | `.cue/.chd` | CD-ROM² | — | — | — | — | — | — | GD-ROM `.chd` |
| CoW OPFS HDD Overlay (Phase 12) | — | — | — | — | — | — | — | SASI/SCSI | IDE/SASI | — | — |
| `WGP1` 3D Shaders (`1×–4×`) | — | — | `PSX_3D` | — | — | — | — | — | — | `N64_RDP` (Compute LLE+HLE) | `DC_PVR2` (OIT) |
| `runtime-jit` WASM-JIT (Phase 5+) | — | — | — | — | — | — | — | — | 386/9821 | VR4300i | SH-4 |

### Post-v1 Wave 2 Silicon & Media Reuse (Phase 16 – Phase 21)

| Shared Crate / Capability | Saturn | 32X (`sys-32x`, P16) | Neo Geo | CPS-1/2 | WS/WSC | NGP/NGPC | Virtual Boy | DOS | FM Towns | Mega-CD (`sys-mcd`, P19) | C64 | Amiga | Coleco | Atari 2600/7800 | Lynx |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `cpu-sh2` (Phase 16) | Dual SH-2 | Dual SH-2 | — | — | — | — | — | — | — | — | — | — | — | — | — |
| `cpu-m68k` (Phase 11/12) | SCSP 68k | MD 68000 | 68000 | 68000 | — | — | — | — | — | Dual 68000 | — | 68000/68020 | — | — | — |
| `cpu-z80` (Phase 2) | — | MD Z80 | Sound CPU | Sound CPU | — | Sound CPU | — | — | — | MD Z80 | — | — | Main CPU | — | — |
| `cpu-x86` (Phase 13) | — | — | — | — | V30MZ | — | — | 8086–386 | 386DX | — | — | — | — | — | — |
| `cpu-6502` (Phase 1) | — | — | — | — | — | — | — | — | — | — | 6510 | — | — | 6507/6502C | 65SC02 |
| `cpu-tlcs900h` / `cpu-v810` (P18) | — | — | — | — | — | TLCS-900H | V810 | — | — | — | — | — | — | — | — |
| `sound-opn` / `sound-opm` / `sound-opl4` | — | YM2612 | YM2610 | YM2151 | — | — | — | OPL2/3 | YM2612 | YM2612 | — | — | — | — | — |
| `sound-sn76489` / `sound-psg` | — | SN76489 | SSG | — | — | T6W28 | — | — | — | SN76489 | — | — | Both (SGM) | — | — |
| `sound-okim6295` / `sound-rf5c68` / `sound-sid` | — | — | — | OKI6295 | — | — | — | — | RF5C68 | RF5C68 | SID | — | — | — | — |
| `fdc-disk` μPD765A / `jis-font` (P10) | — | — | — | — | — | — | — | `.img/.ima` | Both | — | — | — | — | — | — |
| `cdrom-drive` `.chd`/CD-DA (P8) | `.cue/.chd` | — | — | — | — | — | — | MSCDEX | Boot CD | `.cue/.chd` | — | — | — | — | — |
| CoW OPFS HDD Overlay (P12) | — | — | — | — | — | — | — | IDE HDD | SCSI HDD | — | — | `.hdf` HDD | — | — | — |
| `WGP1` 3D / `runtime-jit` | `SATURN_VDP1` + JIT | SH-2 JIT *(2D)* | — | — | — | — | — | 386 JIT | 386 JIT | — *(2D)* | — | — | — | — | — |

> Both **`sys-32x`** (Phase 16) and **`sys-mcd`** (Phase 19) reuse the **`sys-md`** core library (`cpu-m68k`, `cpu-z80`, MD VDP, `sound-opn`, `sound-sn76489`) while shipping as independent `.wasm` modules so base `wasmulator-md.wasm` (≤ 450 KiB) stays lean.

### Post-v1 Wave 3 Silicon & Runtime Reuse (Phase 22 – Phase 25)

| Shared Crate / Capability | Nintendo 3DS *(Old + New)* (`sys-3ds`, P22) | Nintendo GameCube *(Standalone)* (`sys-gc`, P23) | PlayStation 2 (`sys-ps2`, P24) | PlayStation Vita (`sys-vita`, P25) |
| --- | :---: | :---: | :---: | :---: |
| Primary CPU Crate | `cpu-arm` (ARMv6K ARM11 MPCore + VFPv2) | `cpu-ppc` (PowerPC 750CXe Gekko + Paired Singles) | `cpu-mips-ee` (MIPS64 R5900 + 128-bit MMI + VU0/VU1) | `cpu-arm` (ARMv7-A Cortex-A9 + NEON) |
| Secondary / Co-CPU Reuse | TeakLite II DSP (HLE/LLE) | GC Audio DSP (HLE/LLE) | `cpu-mips-r3000a` IOP + SPU2 | `SceAudioOut` / HLE Media |
| 2-Backend JIT (`BlockExecutor`) | `runtime-jit` (Web) + `runtime-native-jit` Cranelift (Bridge) | `runtime-jit` (Web) + `runtime-native-jit` Cranelift (Bridge) | `runtime-jit` (Web) + `runtime-native-jit` Cranelift (Bridge) | `runtime-jit` (Web) + `runtime-native-jit` Cranelift (Bridge) |
| `WGP1` 3D Pipeline (`1×–4×`) | `SHADER_3DS_PICA200` (`id = 7`) | `SHADER_GC_GX` (`id = 8`) | `SHADER_PS2_GS` (`id = 9`, host `wgpu` first-class) | `SHADER_VITA_GXM` (`id = 10`, host `wgpu` first-class) |
| Media & Storage (`BlockStorage`) | Decrypted `.3ds/.cci/.cxi/.3dsx` + SDMC | `.iso/.gcm/.rvz/.ciso/.dol` + Memory Cards | Multi-GiB `.iso/.chd/.cso` (`cdrom-drive`) + Memory Cards | Decrypted `.vpk`/`.self`/`.elf` + `ux0:` |
| Local Native Bridge (`bridge-core`) | Host `wgpu` + 0-copy `std::fs::File` (≤ 14.0 ms gate) | Host `wgpu` + 0-copy `std::fs::File` (≤ 14.0 ms gate) | Host `wgpu` + 0-copy `std::fs::File` (≤ 14.0 ms gate) | Host `wgpu` + 0-copy `std::fs::File` (≤ 14.0 ms gate) |
| 128B `InputFrame` & Displays | Dual screen (`display_id = 1` touch) + C-Stick + ZL/ZR + Mic | 4P Main/C-Stick + Analog L/R + Rumble | 2P/4P DualShock 2 Analog + Rumble | qHD OLED/LCD + Dual Sticks + Front/Rear Touch |
| Firmware / Clean-Room Policy | Horizon OS HLE (**zero AES/boot9 keys**) | HLE IPL default + optional BYO `gc-ipl` | HLE boot + optional BYO `ps2-bios` | `Sce*` OS HLE (**zero F00D/Vita keys**) |

---

## 4. End-to-End Runtime Dataflow

```text
[User Input: Gamepad(s) / Keyboard / Mouse / Touch / Mic / Virtual SVG Pad]
        │
        ▼ (Main Thread — Pure Vanilla TS UI)
[Packed InputFrame via SharedArrayBuffer (primary) or Transferable (fallback)]
        │
        ▼ (Dedicated Web Worker — Dynamically Loaded sys-*.wasm [wasm32+simd128])
┌────────────────────────────────────────────────────────────────────────────┐
│  CheatEngine::apply_frame()  (zero hot-loop cost; CoW ROM pages pre-patched)
│  Machine::run_frame(&mut ctx)                                              │
│   ├─ Poll InputFrame (optionally record/playback WMOV stream)              │
│   ├─ Sync BlockStorage reads (RAM / FileReaderSync / OPFS SyncAccessHandle │
│   │  + 64 KiB Rust LRU Cache)                                              │
│   ├─ Advance EventScheduler + CPU/PPU/APU/3D/HLE (+ Fastmem Dirty-Page)    │
│   ├─ Emit 2D PixelBuffer(s) and/or 3D GpuCommandBuffer (linear memory view)│
│   ├─ Push 48 kHz stereo f32 via 16-tap+ SIMD Sinc DRC -> AudioRingBuffer   │
│   └─ Push Dirty-Page XOR+lz4 Rewind delta (adaptive interval)              │
└──────────────────┬───────────────────────────────────┬─────────────────────┘
                   │                                   │
                   ▼                                   ▼
   [WebGPU (primary) / WebGL2]                [AudioWorklet + DRC]
   (2D + SHADER_NDS_3D / SHADER_PSP_GU        (48 kHz pull playback)
    / Post-v1 & Wave 3 3D Shaders + Virtual
    RTT + Built-in/Custom Shaders)
```

### Optional Local Native Bridge Path (Phase 5.5+)

Users who want native 64-bit speed, **Cranelift JIT** (`crates/runtime-native-jit`), unified host **`wgpu`** rendering (Metal/Vulkan/DX12), and 0-copy multi-GiB local file access — essential for strict 60fps Wave 3 Next-Gen 3D targets (3DS, GameCube, PS2, PS Vita) and beneficial for all 35 systems — can pair `apps/web` with a local native bridge (full specification in [`06-local-native-bridge.md`](06-local-native-bridge.md)):

```text
[apps/web — Static HTTPS SPA (GitHub/Cloudflare Pages) OR --serve-web localhost]
        │  BridgeProtocol v1 over ws://127.0.0.1:<port>
        │  (one-time pairing token + strict Origin allowlist)
        │  ↓ 128B InputFrame, Save/Rewind/Cheat, Dual-Media commands
        │  ↑ Adaptive Video (1× Raw/LZ4 dirty-tile | 2×–4× H.264/AV1 -> WebCodecs)
        │    + 48 kHz stereo PCM audio
        ▼
[wasmulator bridge (Pure Rust CLI)  OR  @wasmulator/bridge (Node.js napi-rs)]
        │  (100% identical wire protocol over shared crates/bridge-core)
        ▼
┌────────────────────────────────────────────────────────────────────────────┐
│  crates/bridge-core                                                        │
│   ├─ Native 64-bit Machine (sys-*) + Stage 2 Cranelift JIT                 │
│   │  (crates/runtime-native-jit, ARM64 / x86-64)                           │
│   ├─ Unified Host wgpu Renderer (Metal / Vulkan / DX12) for ALL systems    │
│   ├─ Adaptive Frame Encoder (Raw/LZ4 dirty-tile or HW H.264/AV1)           │
│   └─ Dual Media Source (0-copy std::fs::File + browser drag-and-drop)      │
└────────────────────────────────────────────────────────────────────────────┘
```

In **CLI / TUI mode**, the exact same `Machine` crate executes natively: `host` reads directly from `std::fs::File`, exposes `DebugInspector` to the 4-panel `ratatui` TUI (rendering live frames via Kitty/Sixel or 24-bit Half-Block ANSI with optional `cpal` audio), runs headless open test suites, exports/imports `.wmov` movies, performs black-box oracle comparisons (`wasmulator compare`), and serves the pure-Rust Local Native Bridge (`wasmulator bridge`).
