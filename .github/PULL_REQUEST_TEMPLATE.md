## Summary

<!-- Briefly describe the change and link the relevant spec section in docs/. -->

## Spec & Architecture Alignment

- [ ] Relevant spec in `docs/architecture/` or `docs/systems/` is updated (or no spec change required).
- [ ] Performance impact assessed against [`docs/architecture/05-performance-budget.md`](docs/architecture/05-performance-budget.md).

## Clean-Room & IP Compliance Checklist (Mandatory)

- [ ] **Clean-Room Attestation**: All code and documentation in this PR were authored independently from public hardware specs, datasheets, open-source test ROMs, or black-box behavioral output comparisons — **no source code was copied, ported, or translated from external emulators or proprietary SDKs**.
- [ ] **No Prohibited Assets**: No commercial ROMs, BIOS/font dumps, disc/floppy images, copyrighted artwork, or manufacturer logos are included.
- [ ] **SPDX Headers**: Every new/modified source and script file contains `SPDX-License-Identifier: MIT`.
- [ ] **Dependency Licenses**: Any new Rust/npm dependency uses only MIT-compatible permissive licenses (`deny.toml` / npm allowlist passed).
- [ ] **Local Compliance Check**: `./tools/compliance/check-repo.sh --all` passes with zero errors.

## Verification

<!-- List unit tests, test ROMs, oracle comparisons, or benchmarks executed. -->
