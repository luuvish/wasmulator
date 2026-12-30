# `@wasmulator/bridge`

Node.js `napi-rs` **Local Native Bridge** host for **wasmulator** — letting `apps/web` run all compiled emulation cores natively on 64-bit host hardware with **zero Rust toolchain required** and **zero runtime npm dependencies**.

- **Shared Rust Engine (`crates/bridge-core`)**: Speaks the exact same `BridgeProtocol v1` binary wire protocol as the pure-Rust `wasmulator bridge` CLI binary.
- **Unified Host GPU (`wgpu`)**: Renders every system natively via Metal (macOS), Vulkan (Linux/Windows), or DirectX 12 (Windows), with automatic deterministic software fallback on headless machines.
- **Cranelift 64-bit Native JIT (`crates/runtime-native-jit`)**: Lowers hot guest IR blocks to native `aarch64` / `x86_64` machine code with 100% bit-exact Stage 1 IR parity (disableable via `--no-native-jit`).
- **Prebuilt Platform Addons**: Ships optional platform packages (`darwin-arm64`, `darwin-x64`, `linux-x64-gnu`, `linux-arm64-gnu`, `win32-x64-msvc`) for Node.js `>= 18.0.0`.

See [`docs/architecture/06-local-native-bridge.md`](../../docs/architecture/06-local-native-bridge.md) for the complete wire protocol, rendering, and dual-host architecture specification.

---

## CLI Quickstart

Launch the bridge immediately with `npx` (no Rust compiler needed):

```bash
# Default strict loopback (127.0.0.1:17890) with jailed local directories
npx @wasmulator/bridge \
  --roms-dir ~/roms \
  --saves-dir ~/saves \
  --firmware-dir ~/firmware

# Safari / strict mixed-content browsers: serve apps/web locally on http://localhost:<port>
# with COOP/COEP headers alongside the same-origin WebSocket endpoint
npx @wasmulator/bridge --serve-web --roms-dir ~/roms --saves-dir ~/saves
```

### CLI Options

All flags match `wasmulator bridge` identically:

| Flag | Default | Description |
| --- | --- | --- |
| `--port <u16>` | `17890` | Listening TCP port (`0` selects an OS-assigned ephemeral port). |
| `--serve-web [dir]` | *(off)* | Serve the static `apps/web` bundle over `http://localhost:<port>` with `COOP`/`COEP` headers (defaults to `apps/web/dist`). Recommended for Safari and strict mixed-content environments. |
| `--roms-dir <dir>` | *(none)* | Jailed local ROM/disc library directory for 0-copy `std::fs::File` I/O. |
| `--saves-dir <dir>` | *(none)* | Jailed local persistent saves, memory cards, and `.wstate` SaveStates directory. |
| `--firmware-dir <dir>` | *(none)* | Jailed local user-supplied BYO BIOS/firmware directory. |
| `--allow-origin <origin>` | *(none)* | Additional allowed browser WebSocket `Origin` header (repeatable). |
| `--allow-lan` | `false` | Bind `0.0.0.0` instead of strict `127.0.0.1` loopback (explicit opt-in; prints a security warning). |
| `--rewind-mb <u32>` | `256` | Rewind ring buffer cap in MiB (`64..=512`). |
| `--no-native-jit` | `false` | Disable Cranelift native JIT and run the deterministic Stage 1 IR interpreter. |
| `--print-ready-json` | `false` | Emit a single-line machine-readable `ready` JSON event to stdout for automation/tests. |
| `-v`, `--version` | — | Print package version and exit. |
| `-h`, `--help` | — | Print usage help and exit. |

---

## Security Model

`@wasmulator/bridge` enforces defense-in-depth defaults out of the box:

1. **Loopback-Only Binding (`127.0.0.1`)**: Refuses external network interfaces unless `--allow-lan` is explicitly passed.
2. **128-Bit Single-Use Pairing Token**: Each launch generates a cryptographically random 128-bit base64url pairing token verified in constant time during `Hello` → `AuthOk` and immediately invalidated upon pairing (rotated on disconnect or `resetPairingToken()`).
3. **Strict `Host` & `Origin` Allowlist**: Rejects non-loopback `Host` headers (mitigating DNS rebinding) and rejects unauthorized or missing WebSocket `Origin` headers with `403 Forbidden`.
4. **Jailed Directory Access**: `--roms-dir`, `--saves-dir`, `--firmware-dir`, and `--serve-web` canonicalize every requested path against the configured root and block `..` traversal, absolute paths, and symlink escapes.

---

## Programmatic JS / TS API

Type definitions ship in [`index.d.ts`](./index.d.ts) and the ESM entry point lives in [`index.mjs`](./index.mjs):

```js
import {
  availableSystems,
  protocolVersion,
  resolveNativeAddonPath,
  startBridge,
} from "@wasmulator/bridge";

console.log("BridgeProtocol:", protocolVersion());
console.log("Systems:", availableSystems());
console.log("Native addon:", resolveNativeAddonPath());

const bridge = startBridge({
  port: 0, // ephemeral loopback port
  romsDir: "./roms",
  savesDir: "./saves",
  rewindCapMb: 256,
  preferCranelift: true,
});

console.log("WebSocket:", bridge.wsUrl());
console.log("Pairing URL:", bridge.pairingUrl());
console.log("Status:", JSON.parse(bridge.statusJson()));

// Clean shutdown
bridge.stop();
```

### Addon Resolution (`resolveNativeAddonPath`)

1. `WASMULATOR_BRIDGE_NATIVE_PATH` environment variable override (useful in local dev and CI).
2. Local Cargo build output (`$CARGO_TARGET_DIR/{release,debug}` or workspace `target/{release,debug}`) or unpacked `apps/bridge-node/npm/<target>/*.node`.
3. Installed optional platform package (`@wasmulator/bridge-<target>`).

---

## Local Development & Dual-Host Conformance Testing

No `.node` binaries are committed to Git. To build the native addon locally and run the zero-dependency conformance suite against `@wasmulator/bridge`:

```bash
# 1. Build the Rust napi-rs addon
cargo build --release -p wasmulator-napi-bridge

# 2. Run Node Bridge BridgeProtocol v1 conformance tests
npm --prefix apps/bridge-node test
```

To run the full **Dual-Host Conformance Suite** (verifying byte-for-byte wire, security, media, and emulation parity between `@wasmulator/bridge` and the pure-Rust `wasmulator bridge` CLI):

```bash
# Build both hosts in release mode
cargo build --release -p wasmulator-napi-bridge -p wasmulator-cli

# Run dual-host conformance (tests napi-node and rust-cli side by side)
WASMULATOR_RUST_CLI_BIN="$(pwd)/target/release/wasmulator" \
  npm --prefix apps/bridge-node test
```

---

## Clean-Room Policy & License

- Licensed under the **MIT License** (see [`LICENSE`](../../LICENSE)).
- Developed under wasmulator's strict clean-room policy ([`docs/compliance/clean-room.md`](../../docs/compliance/clean-room.md)): this package contains **zero** commercial ROMs, disc images, proprietary BIOS/firmware dumps, or cryptographic keys.
