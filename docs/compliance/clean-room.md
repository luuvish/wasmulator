# Clean-Room Development Policy

**wasmulator** is developed under a strict **clean-room** methodology to ensure that every line of code is original, legally unencumbered, and safely distributable under the **MIT License**.

## 1. Permitted Sources (White List)

Contributors may rely **only** on the following sources when authoring specifications and code:

1. **Public Hardware Documentation & Datasheets**:
   - Silicon datasheets (e.g., MOS 6502, Zilog Z80, WDC 65C816, ARM7TDMI, ARM946E-S, MIPS32 ISA, TMS9918A, V9938, V9958, AY-3-8910, YM2413, uPD765).
   - Independent community hardware documentation (e.g., NESdev Wiki, MSX Resource Center / MSX Assembly Page, SNESdev / fullsnes-style hardware behavior descriptions written in our own words, GBATEK hardware specs, public PSP syscall/NID behavior specs).
2. **Open-Source Hardware Test Suites**:
   - Permissively licensed CPU test vectors (e.g., `SingleStepTests`) and open-source hardware test ROMs/homebrews.
3. **Black-Box Behavioral Oracles**:
   - Observing the **external outputs** (framebuffer images/hashes, audio waveforms, CPU register traces, cycle counts, pass/fail indicators) produced by existing reference emulators or real hardware when executing test software.
   - Using `wasmulator compare` locally to identify behavioral discrepancies between `wasmulator` and external oracle outputs.

## 2. Prohibited Sources & Actions (Black List)

The following actions are **strictly forbidden**:

1. **No Source Copying, Porting, or Translation**:
   - Do **not** copy, paste, paraphrase line-by-line, or translate source code from any external emulator (regardless of whether that emulator is GPL, LGPL, BSD, MIT, or proprietary) into `wasmulator`.
   - Even MIT/BSD third-party emulator code must not be pasted directly without explicit maintainer approval, attribution, and license notice integration; our default rule is **100% original implementation** for all cores and chips.
2. **No Proprietary SDKs or Leaked Materials**:
   - Do **not** inspect, cite, or derive constants/headers/algorithms from leaked manufacturer SDKs, confidential technical manuals, or disassembled proprietary BIOS/firmware/OS binaries.
3. **No Disassembly of Proprietary Firmware**:
   - Clean-room HLE implementations (NDS BIOS HLE, PSP `sce*` HLE kernel) must be designed solely from documented ABI/syscall contracts and observable black-box behavior with homebrew test programs.

## 3. Clean-Room Workflow (Spec → Implement → Verify)

To maintain a clean separation between specification and implementation:

1. **Specification Authoring**: Document hardware registers, memory maps, timing rules, and edge-case behaviors in `docs/systems/<system>.md` in original prose and tables, citing only public technical references.
2. **Implementation**: Implement the Rust crate solely against the `docs/` specification.
3. **Black-Box Verification**: Validate against unit tests, open-source test ROMs, and local black-box oracle comparisons (`wasmulator compare`). When a discrepancy is found, first document the *hardware behavior* in the spec (why real hardware behaves that way), then update the implementation.

## 4. Enforcement

- Every PR requires an explicit Clean-Room Attestation in `.github/PULL_REQUEST_TEMPLATE.md`.
- Automated compliance scripts (`tools/compliance/check-repo.sh`) and CI checks guard against copyleft license headers and prohibited binary artifacts.
