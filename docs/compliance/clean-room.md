# Clean-Room Development Policy

**wasmulator** is developed under a strict **clean-room** methodology to ensure that every line of code is original, legally unencumbered, and safely distributable under the **MIT License**.

## 1. Permitted Sources (White List)

Contributors may rely **only** on the following sources when authoring specifications and code:

1. **Public Hardware Documentation & Datasheets**:
   - Silicon datasheets across v1, implemented Post-v1 Wave 1 & Wave 2 (Phases 6–21), and planned Wave 3 targets (Phases 22–25): MOS 6502 / 6507 / 6510 / 65SC02, Zilog Z80, WDC 65C816, Sony SPC700, ARM7TDMI, ARM946E-S, ARMv6K (ARM11 MPCore + VFPv2), ARMv7-A (Cortex-A9 + NEON), MIPS32 / MIPS III (VR4300i) / MIPS R3000A / MIPS64 R5900, Sharp SM83, Hudson HuC6280, Motorola MC68000 / MC68020 / MC68030 / MC68881/68882, Intel/NEC x86 / V30 / 80286 / 80386DX / x87, Hitachi SH-2 & SH-4, Toshiba TLCS-900H, NEC V810, PowerPC 750CXe (Gekko), TMS9918A, V9938, V9958, NEC μPD7220 GDC, AY-3-8910, TI SN76489, YM2413, Y8950, YMF278B OPL4, YM2203 / YM2608 / YM2612 / YM2610 (OPN), YM2151 (OPM), OKI MSM6295, Ricoh RF5C68, MOS 6581/8580 SID, μPD765A / WD2793, and NEC μPD77C25.
   - Independent community hardware documentation (e.g., NESdev Wiki, MSX Resource Center / MSX Assembly Page, SNESdev hardware behavior docs, GBATEK, Pan Docs, PSX-SPX, public PSP/3DS/Vita syscall/ABI documentation, and open retro-PC/console hardware wikis) rewritten in original prose.
2. **Open-Source Hardware Test Suites**:
   - Permissively licensed CPU test vectors (e.g., `SingleStepTests`) and open-source hardware test ROMs/homebrews referenced via `tests/fetch-suites.toml`.
3. **Black-Box Behavioral Oracles**:
   - Observing the **external outputs** (framebuffer images/hashes, audio waveforms, CPU register traces, cycle counts, pass/fail indicators) produced by existing reference emulators or real hardware when executing test software.
   - Using `wasmulator compare` locally to pinpoint behavioral discrepancies between `wasmulator` and external oracle outputs.

## 2. Prohibited Sources & Actions (Black List)

The following actions are **strictly forbidden**:

1. **No Source Copying, Porting, or Translation**:
   - Do **not** inspect, copy, paste, paraphrase line-by-line, or translate source code from any external emulator (whether GPL, LGPL, BSD, MIT, or proprietary) into `wasmulator`.
   - Even if a developer keeps local reference packages inside git-ignored `local/reference/` for black-box oracle comparison, **third-party emulator source archives inside `local/reference/` must never be opened, read, or referenced during implementation**.
2. **No Proprietary SDKs or Leaked Materials**:
   - Do **not** inspect, cite, or derive constants/headers/algorithms from leaked manufacturer SDKs, confidential technical manuals, or disassembled proprietary BIOS/firmware/OS binaries.
3. **Zero Proprietary Cryptographic Keys (Neither in Git nor BYO)**:
   - Never embed, derive, or accept runtime BYO mounts for manufacturer decryption keys — including **PSP Kirk AES/ECDSA keys**, **NDS ARM7 BIOS Blowfish keytables**, **CPS-2 / Kabuki XOR keys**, **Neo Geo decryption keys**, **Nintendo 3DS AES-CTR / boot9 / keyslots**, and **PlayStation Vita F00D / Vita cryptographic keys**.
   - Only BIOS/firmware ROMs (not standalone decryption key files) are supported via optional local BYO slots across v1, implemented Post-v1 Wave 1 & Wave 2 (Phases 6–21), and planned Wave 3 targets (Phases 22–25) (e.g., MSX, NDS, GBA, GB/GBC, PS1, PCE, PC-88, X68k, PC-98, Dreamcast, Saturn, 32X, Neo Geo, WonderSwan, NGP, DOS, FM Towns, Mega-CD, C64, Amiga Kickstart, ColecoVision, Atari 7800/Lynx, GameCube `gc-ipl`, PS2 `ps2-bios`, plus optional user-supplied shared fonts/modules on 3DS/Vita). Encrypted commercial images that cannot boot via legitimate BYO BIOS execution (such as encrypted PSP `EBOOT.BIN`/`PRX`, encrypted Neo Geo / CPS-2 sets, encrypted 3DS `.3ds`/`.cci`, or encrypted Vita packages) are rejected cleanly with a neutral informational message requiring unencrypted homebrew or user pre-decrypted media.
4. **No Disassembly of Proprietary Firmware & Clean-Room HLE + Permissive Fonts**:
   - Clean-room HLE implementations — including NDS/GBA/PS1/Dreamcast/Saturn/32X/Neo Geo/NGP/Mega-CD BIOS HLE, CPS-1/CPS-2 HLE QSound (with zero proprietary QSound DSP ROMs), SNES DSP-1~4/Cx4 HLE, PSP `sce*` HLE kernel, PC-8801/X68000/PC-9801/IBM PC (MS-DOS)/FM Towns full HLE BIOS & OS layers, Commodore 64 HLE Kernal/BASIC, Commodore Amiga HLE Kickstart boot stub, ColecoVision HLE OS7 BIOS & Atari Lynx HLE boot, and planned Wave 3 HLE layers (Nintendo 3DS Horizon OS HLE & TeakLite II HLE DSP, GameCube HLE IPL & audio DSP, PS2 HLE boot stub, and PS Vita `Sce*` OS HLE) — must be engineered exclusively from documented mathematical/ABI/interrupt contracts and black-box behavior with test programs.
   - Embedded bitmap fonts — `crates/chips/jis-font` (implemented in Phase 10: 16×16 JIS Kanji & ANK tables for PC-88, X68k, PC-98, and FM Towns), the CP437 text-mode font (implemented in Phase 19 for IBM PC/MS-DOS), the 8×8 PETSCII character font (implemented in Phase 20 for Commodore 64), and the original MIT 8×8 OS7 bitmap font (implemented in Phase 21 for ColecoVision) — must originate strictly from verified permissive licenses (**Public Domain, CC0, MIT, or BSD**) with explicit attribution, never extracted from proprietary ROMs or copyleft fonts.
5. **100% Permissive Pure-Rust Media Codecs, JIT & Host GPU Stack**:
   - Optical container decoders (`crates/chips/cdrom-drive`: `.cso`, `.chd` LZMA/Zlib/Zstd/FLAC/Huffman) and guest audio decoders (`sound-psp` `sceAtrac3plus`/`sceMp3`/VAG ADPCM, `sound-psx-spu` ADPCM, CD-DA) must use only `deny.toml`-approved permissive pure-Rust crates (`MIT`, `Apache-2.0`, `BSD`, `Zlib`) or original clean-room Rust implementations (zero GPL/LGPL FFmpeg or proprietary binary blobs).
   - Implemented Phase 5.5 Local Native Server acceleration uses strictly `deny.toml`-approved pure-Rust crates: **Cranelift `0.138`** (**`Apache-2.0 WITH LLVM-exception`**) in `crates/core/jit-native` (zero C++/LLVM dependency), pure-Rust host **`wgpu 30`** (`MIT`/`Apache-2.0`) in `crates/host/renderer-wgpu`, and **`napi-rs 3`** (`MIT`) in `crates/host/server-napi`.
6. **Zero Commercial Titles or ROM Hashes in Repository Documentation**:
   - Functional-category local real-game QA checklists in `docs/systems/*.md` describe only neutral hardware/feature scenarios (never commercial game titles, publisher names, dump tags, or commercial ROM hashes).

## 3. Clean-Room Workflow (Spec → Implement → Verify)

1. **Specification Authoring**: Document hardware registers, memory maps, timing rules, and edge-case behaviors in `docs/systems/<system>.md` in original prose and tables, citing only public technical references.
2. **Implementation**: Implement Rust crates and TypeScript runtime solely against `docs/` specifications.
3. **Black-Box Verification**: Validate against unit tests, manifest-fetched open test ROMs, and local black-box oracle comparisons (`wasmulator compare`). When a divergence is found, document the *observable hardware behavior* in `docs/` first, then update the implementation.

## 4. Enforcement

- Every PR requires an explicit Clean-Room Attestation in `.github/PULL_REQUEST_TEMPLATE.md`.
- Local `.githooks/pre-commit` and CI `.github/workflows/compliance.yml` execute `tools/compliance/check-repo.sh` to guard against prohibited files, copyleft headers, and local path leaks.
- Local black-box reference files placed under `local/` are permanently excluded by `.gitignore` and must never be force-added or referenced in committed screenshots, hashes, or documentation.
