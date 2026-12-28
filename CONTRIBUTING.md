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

- **SPDX License Header**: Every source and script file (`.rs`, `.ts`, `.js`, `.sh`, `.wgsl`, `.glsl`, `.css`, `.html`, `.py`, `.githooks/*`) must include `SPDX-License-Identifier: MIT` within the first 5 lines.
- **Zero Commercial/Proprietary Assets**: Never commit ROMs, disc/floppy images, BIOS/font dumps, save dumps, proprietary SDK headers, or copyrighted screenshots/logos.
- **MIT-Compatible Dependencies Only**: Rust crates must pass `deny.toml` (`cargo deny check licenses`) and Web dependencies must use only approved permissive licenses (MIT, Apache-2.0, BSD-2/3-Clause, ISC, Zlib).
- **Clean-Room Attestation**: Complete the checklist in `.github/PULL_REQUEST_TEMPLATE.md` on every PR.
