# Trademark, BIOS & Asset Policy

**wasmulator** respects the trademarks, copyrights, and intellectual property rights of all hardware manufacturers, software publishers, and indie creators.

## 1. Trademark Usage Guidelines

1. **Descriptive Compatibility Naming Only**:
   - System abbreviations (`NES`, `SNES`, `MSX`, `MSX2`, `MSX2+`, `NDS`, `PSP`) are used strictly in a factual, nominative sense to identify technical hardware targets.
   - Documentation and the web UI must include a clear non-affiliation disclaimer stating that `wasmulator` is an independent project and all trademarks belong to their respective owners.
2. **No Official Logos, Wordmarks, or Hardware Photography**:
   - Do **not** include manufacturer logos, console wordmarks, controller button trademark symbols (e.g., proprietary geometric button glyphs), box art, or cartridge/disc label scans in the repository, web UI, or documentation.
   - All UI icons, virtual touch/gamepad overlays, and system badges must be **original, minimal, neutral SVG assets** authored specifically for `wasmulator` under the MIT license (e.g., neutral directional cross and labeled `A/B/X/Y` or `N/S/E/W` glyphs).
3. **Naming Neutrality**:
   - Project branding (`wasmulator`), crate names (`wasmulator-*`), CLI commands, and domain/package identifiers must remain completely independent of hardware vendor trademarks.

## 2. BIOS, Firmware & Font ROM Policy

| System | Repository Policy | Runtime Support |
| --- | --- | --- |
| **NES** | No BIOS required | Direct cartridge execution |
| **SNES** | No BIOS required | Direct cartridge execution (DSP-1/etc. firmwares: HLE or user-supplied BYO firmware only; never bundled) |
| **MSX (1/2/2+)** | **No proprietary BIOS/Kanji ROM in repo** | Supports user-supplied BYO-BIOS (stored locally in browser OPFS / CLI path) + optional runtime download/load of open-source **C-BIOS** (zlib-licensed) |
| **NDS** | **No proprietary ARM7/ARM9 BIOS or firmware in repo** | Built-in **clean-room HLE BIOS** by default + optional BYO-BIOS/firmware slot for higher compatibility |
| **PSP** | **No proprietary firmware/PRX/font files in repo** | Built-in **clean-room HLE kernel (`sce*`)** + permissive open-source/system fallback fonts; optional BYO user fonts |

- User-supplied BIOS/firmware files are stored **strictly on the user's device** (browser OPFS or local CLI directory), never uploaded to any server, and never committed to Git.

## 3. Test Suites, Demos & Documentation Media

- **Zero Commercial ROMs or Screenshots**: Never commit commercial game ROMs, disc images, saves, audio recordings, or gameplay screenshots.
- **Approved Test Assets**:
  - Open-source CPU test vectors and hardware test ROMs with explicit permissive licenses (MIT, BSD, Zlib, CC0, Public Domain).
  - Where external test suites are fetched dynamically in CI or local dev scripts, fetch scripts must pin exact commit hashes/SHA-256 checksums, verify their license metadata, and store downloaded artifacts in git-ignored `local/` directories.
- **Web Demo Showcase**: Any built-in or showcase demo bundled with the web app must be an original `wasmulator` test program or an explicitly permissively licensed homebrew ROM with attribution preserved.
