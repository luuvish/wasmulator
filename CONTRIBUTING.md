# Contributing to wasmulator

Thank you for contributing to **wasmulator**. Because this project targets clean-room emulation under the **MIT License**, every contribution must follow our spec-first workflow and strict IP compliance rules.

## Workflow: Spec → Implement → Verify

1. **Spec First**: Update or add the relevant specification in `docs/architecture/` or `docs/systems/` before implementing new platform contracts, hardware features, or mappers/coprocessors.
2. **Clean-Room Implementation**: Implement strictly from public hardware specifications, chip datasheets, open-source test ROMs, and black-box behavioral observations. Never copy, translate, or port code from other emulators. See [`docs/compliance/clean-room.md`](docs/compliance/clean-room.md).
3. **Automated Verification & Benchmarks**:
   - All new CPU/chip/system features must include unit tests or open-source test ROM regression cases.
   - Changes affecting hot paths must stay within the frame-time and CI benchmark budgets defined in [`docs/architecture/05-performance-budget.md`](docs/architecture/05-performance-budget.md).

## Mandatory Compliance Requirements

Before opening a pull request, install local Git hooks and run the full compliance check:

```bash
./tools/compliance/install-hooks.sh
./tools/compliance/check-repo.sh --all
```

Every commit and PR must satisfy:

- **SPDX License Header**: Every source, script, workflow, and policy file (`.rs`, `.ts`, `.tsx`, `.js`, `.mjs`, `.cjs`, `.sh`, `.wgsl`, `.glsl`, `.css`, `.html`, `.py`, `.yml`, `.yaml`, `deny.toml`, `.githooks/*`) must include `SPDX-License-Identifier: MIT` within the first 5 lines.
- **Zero Commercial/Proprietary Assets or Prebuilt Binaries**: Never commit ROMs, disc/floppy images, BIOS/font dumps, save dumps, proprietary SDK headers, copyrighted screenshots/logos, or prebuilt `.wasm` / `.node` native addon binaries.
- **MIT-Compatible Dependencies Only**: Rust crates must pass `deny.toml` (`cargo deny check licenses`, permitting `MIT`, `Apache-2.0`, `Apache-2.0 WITH LLVM-exception` for Cranelift, `BSD-2-Clause`, `BSD-3-Clause`, `ISC`, `Zlib`, `CC0-1.0`, and `Unlicense`), and both `apps/web` and `apps/server` (`@wasmulator/server`) npm packages must pass the CI permissive license allowlist (`apps/web` and `apps/server` must maintain zero runtime npm dependencies).
- **Clean-Room Attestation**: Complete the checklist in `.github/PULL_REQUEST_TEMPLATE.md` on every PR.
