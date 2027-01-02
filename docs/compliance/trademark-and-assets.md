# Trademark, BIOS, Crypto Key & Asset Policy

**wasmulator** respects the trademarks, copyrights, and intellectual property rights of all hardware manufacturers, software publishers, and indie creators.

## 1. Trademark Usage Guidelines

1. **Descriptive Compatibility Naming Only**:
   - System abbreviations and hardware names across v1 (`NES`, `SNES`, `MSX`, `MSX2`, `MSX2+`, `NDS`, `PSP`), implemented Post-v1 Wave 1 & Wave 2 (`GBA`, `GB`, `GBC`, `PS1`/`PSX`, `PC Engine`/`SuperGrafx`/`CD-ROM²`, `PC-8801`, `Mega Drive`/`Genesis`, `Master System`/`Game Gear`/`SG-1000`, `X68000`/`X68030`, `PC-9801`/`PC-9821`, `N64`, `Dreamcast`, `Saturn`, `32X`, `Neo Geo`, `CPS-1`/`CPS-2`, `WonderSwan`/`WSC`, `NGP`/`NGPC`, `Virtual Boy`, `IBM PC`/`MS-DOS`, `FM Towns`, `Mega-CD`/`Sega CD`, `C64`, `Amiga`, `ColecoVision`, `Atari 2600`/`7800`, `Atari Lynx`), and planned Wave 3 targets (`3DS`, `GameCube`, `PS2`, `PS Vita`) are used strictly in a factual, nominative sense to identify technical hardware targets. *(Note: PlayStation 3, Nintendo Switch, and Nintendo Wii are explicit Out-of-Scope Non-Goals — see [`docs/PLAN.md`](../PLAN.md).)*
   - Documentation and the web UI must include a clear non-affiliation disclaimer stating that `wasmulator` is an independent project and all trademarks belong to their respective owners.
2. **No Official Logos, Wordmarks, or Hardware Photography**:
   - Do **not** include manufacturer logos, console wordmarks, trademarked controller symbols (e.g., proprietary geometric button glyphs), box art, or cartridge/disc label scans in the repository, web UI, or documentation.
   - All UI icons, virtual touch/gamepad overlays, and system badges must be **original, minimal, neutral SVG assets** authored specifically for `wasmulator` under the MIT license (e.g., neutral directional cross and `A/B/X/Y` or `N/S/E/W` labels).
3. **Naming Neutrality**:
   - Project branding (`wasmulator`), crate names (`wasmulator-*`), CLI commands, and package identifiers must remain completely independent of hardware vendor trademarks.

## 2. BIOS, Firmware, Wavebank & Cryptographic Key Policy

**Hard Rule**: Zero proprietary BIOS files, font ROMs, sample/wavetable ROMs, or cryptographic keys may ever be committed to this repository.

| System | Repository Policy | Runtime Support |
| --- | --- | --- |
| **NES** | No BIOS required | Direct cartridge execution; mathematical NTSC YIQ palette built in + optional local user `.pal` load |
| **MSX (1/2/2+)** | **No proprietary BIOS, Kanji, Hangul, or OPL4 `yrw801` ROM in repo** | Runtime load of open-source **C-BIOS** (BSD-2-Clause) + local OPFS/CLI **BYO-BIOS** (`MAIN`, `SUB`, `DISK`, `FMPAC`, `KANJI`, **Korean Hangul ROM**). For **MoonSound (OPL4)**: FM/OPL3 runs clean-room with zero ROM; PCM wavetable uses **BYO-ROM slot (`yrw801`)** or optional runtime **CC0/MIT open replacement wavebank** |
| **SNES** | **No proprietary DSP/coprocessor firmware in repo** | Direct cartridge execution; clean-room HLE math for `DSP-1~4` & `Cx4` by default + optional local BYO uPD77C25 firmware slot for LLE |
| **NDS** | **No proprietary ARM7/ARM9 BIOS, firmware, or Blowfish keytables in repo** | Built-in **clean-room HLE BIOS** for decrypted ROMs/homebrew + optional local **BYO-BIOS/firmware** slot (required for encrypted Secure Area ROMs) |
| **PSP** | **No proprietary firmware, PRX, fonts, or Kirk AES/ECDSA keys in repo** | Built-in **clean-room HLE kernel (`sce*`)** + permissive open-source fallback fonts (or local BYO fonts); supports unencrypted ELF/PRX/homebrew & user-decrypted UMD images only (neutral error banner on encrypted images) |
| **Implemented Post-v1 Wave 1 & Wave 2 Systems (Phases 6–21: GBA, GB/GBC, PS1, PCE, PC-88, MD, SMS/GG/SG-1000, X68k/X68030, PC-98/9821, N64, Dreamcast, Saturn, 32X, Neo Geo, CPS-1/2, WS, NGP, VB, DOS, FM Towns, Mega-CD, C64, Amiga, Coleco, Atari 2600/7800, Lynx)** | **Zero proprietary BIOS, Flash, PIF/CIC ROMs, boot ROMs, System Cards, Kanji ROMs, C64 Kernal/BASIC/1541, Amiga Kickstart, ColecoVision OS7, Atari 7800/Lynx Boot ROMs, proprietary QSound DSP ROMs, or decryption keys in repo** (explicitly zero **CPS-2/Kabuki XOR** or **Neo Geo** keys — neither in Git nor BYO); embedded `crates/chips/jis-font`, DOS CP437 font, C64 8×8 PETSCII font, and ColecoVision 8×8 OS7 font use strictly verified permissive (PD/CC0/MIT/BSD) bitmaps | Built-in **clean-room HLE BIOS / DOS / PIF / QSound / Kernal / Kickstart / OS7 / fast-boot defaults** (GBA, GB/GBC, PS1, PCE, PC-8801, X68000/X68030, PC-9801/PC-9821, N64 HLE PIF, Dreamcast, Saturn, 32X, Neo Geo, CPS-1/2 HLE QSound, WS direct boot, NGP HLE BIOS, VB direct cartridge boot, DOS HLE BIOS/DOS, FM Towns HLE BIOS, Mega-CD HLE CD boot, C64 HLE Kernal/BASIC, Amiga HLE Kickstart boot stub, ColecoVision HLE OS7 BIOS, Atari 2600/7800 direct cartridge boot, Atari Lynx HLE boot) + embedded `jis-font` on PC-88/X68k/PC-98/FM Towns, CP437 on DOS, 8×8 PETSCII on C64 & 8×8 OS7 font on ColecoVision + optional local OPFS/CLI **BYO-BIOS/ROM** slots (`gba-bios`, `gb-boot`/`gbc-boot`, `psx-bios`, `pce-syscard`, `pc88-*`, `x68k-*`, `pc98-*`, `dc-bios`/`dc-flash`, `saturn-bios`, `32x-*`, `neogeo-bios`, `ws-boot`, `ngp-bios`, `dos-bios`/`dos-vgabios`, `fmtowns-*`, `mcd-bios-*`, `c64-*`, `amiga-kickstart`, `coleco-bios`, `a7800-bios`, `lynx-boot`); strictly unencrypted/user-decrypted sets on Neo Geo & CPS-1/2 |
| **Planned Wave 3 Systems (Phases 22–25: 3DS, GC, PS2, Vita)** | **Zero proprietary BIOS/IPL ROMs, proprietary fonts, or cryptographic keys** (explicitly zero **3DS AES-CTR/boot9** or **PS Vita F00D/Vita** keys — neither in Git nor BYO) | Built-in **clean-room HLE BIOS/OS/DSP defaults** (Horizon OS, GC IPL, PS2 boot stub, `Sce*` OS) + optional local **BYO-BIOS/firmware** slots (`gc-ipl`, `ps2-bios`, plus optional user-supplied shared fonts/modules on 3DS/Vita); strictly unencrypted or user-decrypted images on 3DS and PS Vita |

- All user-supplied BIOS, firmware, wavebanks, saves, and media files stay **strictly local to the user's device** (browser OPFS or local CLI directory) and are never uploaded to any server.

## 3. Test Suites, Demos & Documentation Media

- **Zero Commercial ROMs, Hashes, or Screenshots**: Never commit commercial game ROMs, disc images, saves, audio recordings, commercial golden hashes, or gameplay screenshots.
- **Manifest-Driven Open Test Assets (`tests/fetch-suites.toml`)**:
  - Open-source CPU test vectors (`SingleStepTests`), hardware test ROMs (`nestest`, Blargg, `raxoft/z80test`, `jsmolka/gba-tests`, Mooneye, open MSX/SNES/NDS/PSP/Post-v1 suites), C-BIOS, and open CC0/MIT wavebanks are **not committed as binaries**.
  - Instead, `tests/fetch-suites.toml` pins each asset's upstream URL, explicit permissive license (MIT, BSD, Zlib, CC0, Public Domain), and **SHA-256 checksum**. Fetch tooling downloads them into git-ignored `local/test-suites/` (cached in GitHub Actions).
- **Web Demo Showcase**: Any built-in demo bundled with `apps/web` must be an original `wasmulator` MIT program or an explicitly permissively licensed homebrew ROM with full attribution.
