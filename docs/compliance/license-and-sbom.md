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

### Key Runtime Dependencies (Implemented)
- **Rust Core / Storage / Optical / JIT (Implemented)**: `serde` + `postcard` (`MIT`/`Apache-2.0`), `lz4_flex` (`MIT`), `miniz_oxide` (`MIT`/`Apache-2.0`/`Zlib`), `wasm-bindgen` + `js-sys` (`MIT`/`Apache-2.0`), `crates/chips/cdrom-drive` pure-Rust `.cue/.bin/.chd`/ISO9660/XA-ADPCM codecs (`MIT`, backed by `miniz_oxide` & `lz4_flex`), and `crates/core/jit-wasm` (`wasmulator-jit-wasm`) zero-dependency pure-Rust dynamic WASM-JIT (`MIT`).
- **CLI / Full TUI (Implemented)**: `clap` (`MIT`/`Apache-2.0`), `toml` (`MIT`/`Apache-2.0`), `png` (`MIT`/`Apache-2.0`), `ratatui` (`MIT`), `crossterm` (`MIT`), optional feature-gated `cpal` (`Apache-2.0`) under `tui-audio` (disabled in headless CI builds).
- **Local Native Server & 64-bit JIT (Implemented — Phase 5.5)**: `wgpu` `30` (`MIT`/`Apache-2.0`, pure-Rust standalone unified host Metal/Vulkan/DX12 renderer in `crates/host/renderer-wgpu` / `wasmulator-renderer-wgpu`), **Cranelift `0.138`** (`cranelift-codegen` / `cranelift-jit`, **`Apache-2.0 WITH LLVM-exception`**, pure-Rust ARM64/x86-64 native JIT in `crates/core/jit-native` / `wasmulator-jit-native` with zero C++/LLVM dependency), **`napi-rs` `3`** (`MIT`, Node.js bindings in `crates/host/server-napi` / `apps/server` for `@wasmulator/server`, with zero runtime npm dependencies), and `sha1` / `base64` / `getrandom` (`MIT`/`Apache-2.0`, RFC 6455 WebSocket handshake and pairing-token entropy in `crates/host/server` / `wasmulator-local-server`).
- **Web (`apps/web`, Implemented)**: Vite + pure Vanilla TypeScript (zero UI framework runtime dependencies; tiny auditable npm tree).
- **PSP & Local Server Media**: Browser **WebCodecs** API for H.264/AV1 (zero GPL FFmpeg dependency) + MIT/Apache-2.0/BSD pure-Rust audio decoders (`sound-psp`, `sound-psx-spu`) only.

### Automated Enforcement
- **Rust (`crates/`, `apps/cli`)**: Enforced by [`deny.toml`](../../deny.toml) via `cargo deny check licenses advisories bans sources`.
  - Unknown registries, unknown git sources, wildcard versions, and yanked crates are denied.
- **Web & Node Server (`apps/web`, `apps/server`)**: Enforced in both `.github/workflows/ci.yml` and `.github/workflows/compliance.yml` via `license-checker-rseidelsohn --production --onlyAllow ...` (plus manifest verification ensuring `MIT` licensing and zero runtime npm dependencies across `apps/server` and its 5 platform addon packages).

## 3. Automated SBOM (Software Bill of Materials)

To maintain complete supply-chain transparency on every CI build and release (`.github/workflows/compliance.yml` and `.github/workflows/release.yml`):

- **Rust SBOM**: Generated in CycloneDX JSON format (`wasmulator-rust-sbom.cdx.json`) using `cargo-cyclonedx`.
- **Web SBOM**: Generated in CycloneDX JSON format (`wasmulator-web-sbom.cdx.json`) using `@cyclonedx/cyclonedx-npm`.
- **Node Server SBOM (`@wasmulator/server`)**: Generated in CycloneDX JSON format (`wasmulator-server-sbom.cdx.json`) using `@cyclonedx/cyclonedx-npm --omit optional`.
- **Release Artifacts**: Every tagged release attaches all three CycloneDX SBOM files (`wasmulator-rust-sbom.cdx.json`, `wasmulator-web-sbom.cdx.json`, and `wasmulator-server-sbom.cdx.json`) and a consolidated `THIRD_PARTY_NOTICES.md` generated from the dependency graph.

## 4. Repository Contamination Guardrails

The compliance script [`tools/compliance/check-repo.sh`](../../tools/compliance/check-repo.sh) runs on both `pre-commit` (`--staged`) and CI (`--all`) and blocks:

1. **Forbidden file extensions**: All ROM, cartridge, floppy, cassette, optical disc, BIOS/firmware, save, palette, executable, archive, prebuilt `.wasm`, and prebuilt `.node` native addon files.
2. **Oversized files**: Any tracked file exceeding **512 KiB**.
3. **Commercial dump naming patterns**: Filenames containing standard dump tags (`[!]`, `(USA)`, `(Japan)`, etc.).
4. **Copyleft license markers** and **local absolute filesystem paths** (`/Users/...`, `/home/...`, `C:\Users\...`).
