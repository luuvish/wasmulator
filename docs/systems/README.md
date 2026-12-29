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

---

## Post-v1 Expansion Roadmap Matrix (Phase 6 – Phase 15 — Drafted Specs)

Every Post-v1 system has an upfront clean-room draft specification below, finalized under the **Strict Single Phase Gate** (see [`docs/PLAN.md`](../PLAN.md)) after Phase 4.5 and Phase 5 (PSP).

| Phase | System | Reserved `SystemId` | Primary CPU(s) | Video / 3D Pipeline | Audio & Media Highlights | BIOS / Clean-Room Policy | Web Budget | WASM Module (`simd128`) |
| :---: | --- | :---: | --- | --- | --- | --- | ---: | --- |
| **6** | [**GBA**](gba.md) | `6` (`gba`) | `cpu-arm` ARM7TDMI @ 16.78 MHz | 2D Scanline PPU Modes 0–5 (240×160) | 4-ch PSG + Dual Direct Sound FIFO; SRAM/EEPROM/Flash/RTC | HLE BIOS default + optional BYO BIOS | ≤ 3.0 ms | `wasmulator-gba.wasm` *(≤ 400 KiB)* |
| **7** | [**GB / GBC**](gb.md) | `7` (`gb`) | `cpu-sm83` @ 4.19 / 8.39 MHz | 2D Scanline PPU (160×144, DMG/CGB) | 4-ch APU; MBC1/2/3(+RTC)/5/HuC1/MMM01 | Clean-room fast-boot + optional BYO boot ROM | ≤ 2.0 ms | `wasmulator-gb.wasm` *(≤ 300 KiB)* |
| **8** | [**PS1 / PSX**](psx.md) | `8` (`psx`) | `cpu-mips-r3000a` @ 33.87 MHz + GTE | `SHADER_PSX_3D` (`1×–4×`, opt. PGXP, WebGPU+WebGL2 parity) | 24-ch SPU ADPCM + CD-DA; `cdrom-drive` (`.cue/.bin/.chd`) | HLE BIOS default + optional BYO BIOS | ≤ 10.0 ms | `wasmulator-psx.wasm` *(≤ 1.2 MiB)* |
| **9** | [**PC Engine / SuperGrafx / CD-ROM²**](pce.md) | `9` (`pce`) | `cpu-huc6280` @ 7.16 MHz | HuC6270 (dual VDC SGX) + HuC6260 | 6-ch wavetable PSG + ADPCM/CD-DA; HuCard + `cdrom-drive` | HLE homebrew boot + BYO System Card | ≤ 4.0 ms | `wasmulator-pce.wasm` *(≤ 450 KiB)* |
| **10** | [**NEC PC-8801**](pc88.md) *(mkII SR / MA)* | `10` (`pc88`) | Dual `cpu-z80` (Main 4/8 MHz + FDD Sub) | 640×200 / 640×400 + ALU | `sound-opn` (YM2203/YM2608); μPD765A (`.d88`), `.cas`, KB/Mouse | Full clean-room HLE BIOS + embedded `jis-font` + opt. BYO | ≤ 4.0 ms | `wasmulator-pc88.wasm` *(≤ 700 KiB)* |
| **11** | [**Sega Mega Drive / Genesis**](md.md) | `11` (`md`) | `cpu-m68k` @ 7.67 MHz + `cpu-z80` | Scanline VDP (320×224, S/H, DMA) | `sound-opn` (YM2612) + `sound-sn76489`; 4P 3/6-button | No BIOS required | ≤ 4.0 ms | `wasmulator-md.wasm` *(≤ 450 KiB)* |
| **11** | [**Master System / Game Gear**](sms.md) | `12` (`sms`) | `cpu-z80` @ 3.58 MHz | Mode 4 VDP (SMS 256×192 / GG 160×144) | `sound-sn76489` + `sound-opll` (FM Sound Unit) | Direct boot + optional BYO BIOS | ≤ 2.0 ms | `wasmulator-sms.wasm` *(≤ 300 KiB)* |
| **12** | [**Sharp X68000 / X68030**](x68k.md) | `13` (`x68k`) | `cpu-m68k` (68000 + **MC68030 MMU & 68881/68882 FPU**) | CRTC + Text/4-layer GFX + 128 Sprites | `sound-opm` (YM2151) + MSM6258; μPD765A (`.xdf/.dim`) + CoW OPFS HDD | Full clean-room HLE IPL/IOCS + embedded `jis-font` + opt. BYO | ≤ 10.0 ms | `wasmulator-x68k.wasm` *(≤ 1.2 MiB)* |
| **13** | [**NEC PC-9801 / PC-9821**](pc98.md) | `14` (`pc98`) | `cpu-x86` (V30/286/**Win95-class 386+x87**, `runtime-jit`) | Dual μPD7220 GDC + EGC/GRCG + PEGC | `sound-opn` (26K/86 + CS4231); μPD765A + CoW OPFS HDD (`.hdi/.nhd`) | Full clean-room HLE BIOS + embedded `jis-font` + opt. BYO | ≤ 14.0 ms | `wasmulator-pc98.wasm` *(≤ 1.7 MiB)* |
| **14** | [**Nintendo 64**](n64.md) | `15` (`n64`) | `cpu-mips-vr4300i` @ 93.75 MHz (`runtime-jit`) | **Full LLE RSP/RDP (WebGPU Compute)** + HLE (`SHADER_N64_RDP`, WebGL2 HLE fallback) | AI/RSP Audio; `.z64/.n64/.v64`, 4P Analog/Rumble, OPFS saves | Clean-room HLE PIF (zero proprietary CIC/PIF) | ≤ 14.0 ms | `wasmulator-n64.wasm` *(≤ 1.5 MiB)* |
| **15** | [**Sega Dreamcast**](dc.md) | `16` (`dc`) | `cpu-sh4` @ 200 MHz (`runtime-jit`) + `cpu-arm` AICA | PowerVR2 `SHADER_DC_PVR2` (**WebGPU OIT**, WebGL2 approx. fallback) | AICA 64-ch DSP; `cdrom-drive` (`.gdi/.chd`), 4P Analog/Triggers/Rumble + VMU (`display_id=1`) | HLE BIOS default + optional BYO BIOS/Flash | ≤ 14.0 ms | `wasmulator-dc.wasm` *(≤ 1.8 MiB)* |
