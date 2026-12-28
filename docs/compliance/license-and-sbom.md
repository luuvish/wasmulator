# License, Dependency Allowlist & SBOM Policy

**wasmulator** is licensed exclusively under the **MIT License** ([`LICENSE`](../../LICENSE)). This document defines the maximum-strictness rules governing source headers, third-party dependencies, and Software Bill of Materials (SBOM) generation.

## 1. Mandatory SPDX License Headers

Every source, script, shader, workflow, and build-policy file in this repository **must** contain the following header within its first 5 lines:

```text
SPDX-License-Identifier: MIT
```

Examples by file type:
- Rust / TypeScript / JavaScript / WGSL / GLSL: `// SPDX-License-Identifier: MIT`
- CSS: `/* SPDX-License-Identifier: MIT */`
- Shell / YAML / TOML / Python / Git hooks: `# SPDX-License-Identifier: MIT`
- HTML: `<!-- SPDX-License-Identifier: MIT -->`

Compliance is enforced locally by `.githooks/pre-commit` and in CI by `.github/workflows/compliance.yml`.

## 2. Third-Party Dependency License Allowlist

Because `wasmulator` is distributed under the MIT License, **copyleft dependencies (GPL, LGPL, AGPL, and weak-copyleft where avoidable) and non-commercial/unknown licenses are strictly prohibited**.

### Approved Licenses
- `MIT`
- `Apache-2.0` (and `Apache-2.0 WITH LLVM-exception`)
- `BSD-2-Clause`, `BSD-3-Clause`
- `ISC`
- `Zlib`
- `BSL-1.0`
- `CC0-1.0`, `Unlicense`
- `Unicode-3.0`, `Unicode-DFS-2016` (for Rust standard Unicode tables)

### Key Planned Runtime Dependencies (Pre-Vetted)
- **Rust Core / Storage**: `serde` + `postcard` (MIT/Apache-2.0), `lz4_flex` (MIT), `flate2` / `miniz_oxide` (MIT/Apache-2.0), `wasm-bindgen` (MIT/Apache-2.0).
- **CLI / Full TUI**: `ratatui` (MIT), `crossterm` (MIT), optional feature-gated `cpal` (Apache-2.0) under `tui-audio` (disabled in headless CI builds).
- **Web (`apps/web`)**: Vite + pure Vanilla TypeScript (zero UI framework runtime dependencies; tiny auditable npm tree).
- **PSP Media**: Browser **WebCodecs** API for H.264 (zero GPL FFmpeg dependency) + MIT/BSD-licensed pure-Rust audio decoders only.

### Automated Enforcement
- **Rust (`crates/`, `apps/cli`)**: Enforced by [`deny.toml`](../../deny.toml) via `cargo deny check licenses advisories bans sources`.
  - Unknown registries, unknown git sources, wildcard versions, and yanked crates are denied.
- **Web (`apps/web`)**: Enforced in CI via `license-checker-rseidelsohn --production --onlyAllow ...`.

## 3. Automated SBOM (Software Bill of Materials)

To maintain complete supply-chain transparency on every CI build and release:

- **Rust SBOM**: Generated in CycloneDX JSON format (`wasmulator-rust-sbom.cdx.json`) using `cargo-cyclonedx`.
- **Web SBOM**: Generated in CycloneDX JSON format (`wasmulator-web-sbom.cdx.json`) using `@cyclonedx/cyclonedx-npm`.
- **Release Artifacts**: Every tagged release attaches both CycloneDX SBOM files and a consolidated `THIRD_PARTY_NOTICES.md` generated from the dependency graph.

## 4. Repository Contamination Guardrails

The compliance script [`tools/compliance/check-repo.sh`](../../tools/compliance/check-repo.sh) runs on both `pre-commit` (`--staged`) and CI (`--all`) and blocks:

1. **Forbidden file extensions**: All ROM, cartridge, floppy, cassette, optical disc, BIOS/firmware, save, palette, executable, archive, and prebuilt `.wasm` files.
2. **Oversized files**: Any tracked file exceeding **512 KiB**.
3. **Commercial dump naming patterns**: Filenames containing standard dump tags (`[!]`, `(USA)`, `(Japan)`, etc.).
4. **Copyleft license markers** and **local absolute filesystem paths** (`/Users/...`, `/home/...`, `C:\Users\...`).
