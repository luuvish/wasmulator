# Target System Specifications

This directory holds the clean-room hardware specifications, **Strict Single Phase Gate** v1 scopes, shared chip mappings, display calibration, and verification criteria for all five target systems supported by **wasmulator**.

## System Comparison Matrix (Finalized v1 Scope)

| Attribute | [NES](nes.md) | [MSX (1/2/2+)](msx.md) | [SNES](snes.md) | [NDS](nds.md) | [PSP](psp.md) |
| --- | --- | --- | --- | --- | --- |
| **Phase** | Phase 1 | Phase 2 | Phase 3 | Phase 4 | Phase 5 |
| **Primary CPU(s)** | Ricoh 2A03 (6502 @ 1.79 MHz, stable illegal ops) | Z80A @ 3.58 MHz (undocumented ops + XY/MEMPTR) | 65C816 @ 3.58 MHz (+ SPC700) | ARM946E-S @ 67 MHz + ARM7TDMI @ 33 MHz | MIPS32 Allegrex @ 333 MHz + VFPU (IR → WASM-JIT) |
| **Video Engine** | 2D Scanline PPU (256×240, 8:7 PAR, NTSC YIQ + `.pal`) | TMS9918A / V9938 / V9958 (up to 512×424, YJK/YAE) | 2D Scanline PPU Modes 0–7 (Pseudo-HiRes, Bob/Weave) | Dual 2D + **`SHADER_NDS_3D` (`1×–4×`)**, virtual RTT `DISPCAPCNT` | **`SHADER_PSP_GU` (`1×–4×`)** + EDRAM virtual RTT (480×272) |
| **Audio (all → 16-tap+ SIMD Sinc DRC)** | 5-ch APU + VRC6/VRC7/N163/5B | PSG + SCC/SCC+ + OPLL + **Y8950 (MSX-AUDIO) + OPL4 (MoonSound)** | SPC700 + 8-ch S-DSP (BRR/Echo) | 16-ch PCM/ADPCM/PSG + Capture | `sceAudio` + `sceSas` + MIT/BSD decoders |
| **Inputs** | Local 2P Gamepad | Keyboard (Intl/JIS/**Korean 2-bulsik**), 2P Pad, Mouse | Local 2P Gamepad, Mouse | Gamepad, Touch Screen, Mic | Gamepad + Analog Stick |
| **Media & Storage** | iNES / NES 2.0 (20+ mappers), SRAM | MegaROM, FDD (`.dsk`), **Cassette (`.cas`)** | Lo/Hi/ExHiROM + **9 chips (`DSP-1~4`, SuperFX 1/2, SA-1, Cx4, S-DD1, OBC1)** | Game Card (`FileReaderSync`/OPFS LRU >64 MiB), SPI Saves | UMD `ISO`/`CSO` (`FileReaderSync`/OPFS LRU), `ms0:/` VFS |
| **BIOS / Keys / Net** | No BIOS | C-BIOS + BYO-BIOS/Kanji/**Hangul** + **OPL4 BYO/CC0 wavebank** | HLE/BYO DSP microcode | **HLE BIOS** + BYO-BIOS (encrypted Secure Area BYO only; zero Blowfish keys) + **loopback Wi-Fi stub** | **HLE Kernel (`sce*`)** (unencrypted only; zero Kirk keys) + **loopback Ad-Hoc stub** + async WebCodecs H.264 |
| **Rewind / Movie / Cheats / TUI** | 1-frame Rewind, `.wmov`, Game Genie/PAR, `DebugInspector` | 1-frame Rewind, `.wmov`, Raw/RAM cheats, `DebugInspector` | 1-frame Rewind, `.wmov`, Game Genie/PAR, `DebugInspector` | 4–10f Dirty-Page Rewind, `.wmov`, ARDS, `DebugInspector` | 4–10f Dirty-Page Rewind, `.wmov`, CWCheat, `DebugInspector` |
| **Web Frame Budget** | ≤ 4.0 ms | ≤ 4.0 ms | ≤ 4.0 ms *(≤ 6.0 ms SuperFX/SA-1)* | ≤ 10.0 ms | ≤ 14.0 ms |
| **WASM Module (`simd128`)** | `wasmulator-nes.wasm` | `wasmulator-msx.wasm` | `wasmulator-snes.wasm` | `wasmulator-nds.wasm` | `wasmulator-psp.wasm` |
