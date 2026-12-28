# Target System Specifications

This directory holds the clean-room hardware specifications, v1/v2 scopes, shared chip mappings, and verification criteria for all five target systems supported by **wasmulator**.

## System Comparison Matrix (v1 Scope)

| Attribute | [NES](nes.md) | [MSX (1/2/2+)](msx.md) | [SNES](snes.md) | [NDS](nds.md) | [PSP](psp.md) |
| --- | --- | --- | --- | --- | --- |
| **Phase** | Phase 1 | Phase 2 | Phase 3 | Phase 4 | Phase 5 |
| **Primary CPU(s)** | Ricoh 2A03 (6502 @ 1.79 MHz) | Z80A @ 3.58 MHz | 65C816 @ 3.58 MHz (+ SPC700) | ARM946E-S @ 67 MHz + ARM7TDMI @ 33 MHz | MIPS32 Allegrex @ 333 MHz + VFPU |
| **Video Engine** | 2D Scanline PPU (256×240) | TMS9918A / V9938 / V9958 (up to 512×424) | 2D Scanline PPU Modes 0–7 (256×224 / 512×448) | Dual 2D + **WebGPU/WebGL2 3D** (2× 256×192) | **WebGPU/WebGL2 GU 3D** + 2D FB (480×272) |
| **Audio** | 5-ch APU + expansion audio (VRC6/7, N163) | PSG + SCC/SCC+ + OPLL (FM-PAC) | SPC700 + 8-ch S-DSP (BRR/Echo) | 16-ch PCM/ADPCM/PSG + Capture | `sceAudio` + `sceSas` + WebCodecs/MIT decoders |
| **Inputs** | Gamepad (2P) | Keyboard Matrix, Gamepad, Mouse | Gamepad (2P), Mouse | Gamepad, Touch Screen, Mic | Gamepad + Analog Stick |
| **Media & Storage** | iNES / NES 2.0 (20+ mappers), SRAM | Cartridge / MegaROM, FDD (`DSK`) | Lo/Hi/ExHiROM + **SuperFX, SA-1, DSP-1, Cx4** | Game Card (OPFS chunk >64 MiB), SPI Saves | UMD `ISO`/`CSO` (OPFS chunk), `ms0:/` VFS |
| **BIOS / Firmware** | None | C-BIOS (open) + BYO-BIOS/Kanji | None (DSP firmware HLE/BYO) | **Clean-room HLE BIOS** + optional BYO | **Clean-room HLE Kernel (`sce*`)** |
| **Web Frame Budget** | ≤ 4.0 ms | ≤ 4.0 ms | ≤ 4.0 ms (≤ 6.0 ms SuperFX/SA-1) | ≤ 10.0 ms | ≤ 14.0 ms (Stage 2 WASM-JIT ready) |
| **WASM Module** | `wasmulator-nes.wasm` | `wasmulator-msx.wasm` | `wasmulator-snes.wasm` | `wasmulator-nds.wasm` | `wasmulator-psp.wasm` |
