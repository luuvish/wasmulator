# Trademark, BIOS, Crypto Key & Asset Policy

**wasmulator** respects the trademarks, copyrights, and intellectual property rights of all hardware manufacturers, software publishers, and indie creators.

## 1. Trademark Usage Guidelines

1. **Descriptive Compatibility Naming Only**:
   - System abbreviations (`NES`, `SNES`, `MSX`, `MSX2`, `MSX2+`, `NDS`, `PSP`) are used strictly in a factual, nominative sense to identify technical hardware targets.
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

- All user-supplied BIOS, firmware, wavebanks, saves, and media files stay **strictly local to the user's device** (browser OPFS or local CLI directory) and are never uploaded to any server.

## 3. Test Suites, Demos & Documentation Media

- **Zero Commercial ROMs, Hashes, or Screenshots**: Never commit commercial game ROMs, disc images, saves, audio recordings, commercial golden hashes, or gameplay screenshots.
- **Manifest-Driven Open Test Assets (`tests/fetch-suites.toml`)**:
  - Open-source CPU test vectors (`SingleStepTests`), hardware test ROMs (`nestest`, Blargg, `raxoft/z80test`, open MSX/SNES/NDS/PSP suites), C-BIOS, and open CC0/MIT wavebanks are **not committed as binaries**.
  - Instead, `tests/fetch-suites.toml` pins each asset's upstream URL, explicit permissive license (MIT, BSD, Zlib, CC0, Public Domain), and **SHA-256 checksum**. Fetch tooling downloads them into git-ignored `local/test-suites/` (cached in GitHub Actions).
- **Web Demo Showcase**: Any built-in demo bundled with `apps/web` must be an original `wasmulator` MIT program or an explicitly permissively licensed homebrew ROM with full attribution.
