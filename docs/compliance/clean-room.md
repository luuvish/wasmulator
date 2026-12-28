# Clean-Room Development Policy

**wasmulator** is developed under a strict **clean-room** methodology to ensure that every line of code is original, legally unencumbered, and safely distributable under the **MIT License**.

## 1. Permitted Sources (White List)

Contributors may rely **only** on the following sources when authoring specifications and code:

1. **Public Hardware Documentation & Datasheets**:
   - Silicon datasheets (MOS 6502, Zilog Z80, WDC 65C816, Sony SPC700, ARM7TDMI, ARM946E-S, MIPS32 ISA, TMS9918A, V9938, V9958, AY-3-8910, YM2413, Y8950, YMF278B OPL4, uPD765/WD2793, NEC uPD77C25).
   - Independent community hardware documentation (e.g., NESdev Wiki, MSX Resource Center / MSX Assembly Page, SNESdev hardware behavior docs, GBATEK hardware specs, public PSP syscall/NID ABI specifications) rewritten in original prose.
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
3. **Zero Proprietary Cryptographic Keys**:
   - Never embed or derive manufacturer decryption keys (including **PSP Kirk AES/ECDSA keys** and **NDS ARM7 BIOS Blowfish keytables**).
   - NDS encrypted Secure Area booting is supported only when the user supplies their own local BYO-BIOS at runtime; decrypted ROMs and homebrew boot directly via Clean-Room HLE BIOS.
   - PSP supports unencrypted ELF/PRX/homebrew and user-decrypted images only; encrypted images are rejected cleanly with a neutral informational message.
4. **No Disassembly of Proprietary Firmware**:
   - Clean-room HLE implementations (NDS BIOS HLE, SNES DSP-1~4/Cx4 HLE, PSP `sce*` HLE kernel) must be engineered exclusively from documented mathematical/ABI contracts and black-box behavior with homebrew test programs.

## 3. Clean-Room Workflow (Spec → Implement → Verify)

1. **Specification Authoring**: Document hardware registers, memory maps, timing rules, and edge-case behaviors in `docs/systems/<system>.md` in original prose and tables, citing only public technical references.
2. **Implementation**: Implement Rust crates and TypeScript runtime solely against `docs/` specifications.
3. **Black-Box Verification**: Validate against unit tests, manifest-fetched open test ROMs, and local black-box oracle comparisons (`wasmulator compare`). When a divergence is found, document the *observable hardware behavior* in `docs/` first, then update the implementation.

## 4. Enforcement

- Every PR requires an explicit Clean-Room Attestation in `.github/PULL_REQUEST_TEMPLATE.md`.
- Local `.githooks/pre-commit` and CI `.github/workflows/compliance.yml` execute `tools/compliance/check-repo.sh` to guard against prohibited files, copyleft headers, and local path leaks.
- Local black-box reference files placed under `local/` are permanently excluded by `.gitignore` and must never be force-added or referenced in committed screenshots, hashes, or documentation.
