// SPDX-License-Identifier: MIT
// Platform-aware native addon loader and ergonomic JS wrapper for @wasmulator/bridge.

import crypto from "node:crypto";
import fs from "node:fs";
import { createRequire } from "node:module";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";

const PKG_DIR = path.dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = path.resolve(PKG_DIR, "..", "..");
const requireFromPkg = createRequire(import.meta.url);

export const DEFAULT_BRIDGE_PORT = 17890;
export const DEFAULT_REWIND_CAP_MB = 256;
export const MIN_REWIND_CAP_MB = 64;
export const MAX_REWIND_CAP_MB = 512;

let cachedAddon = null;
let cachedAddonPath = null;

/**
 * Returns platform target metadata for the current OS / CPU architecture.
 * @returns {{ target: string, pkgName: string, binaryName: string, cargoLibName: string }}
 */
export function currentPlatformTarget() {
  const { platform, arch } = process;
  if (platform === "darwin" && arch === "arm64") {
    return {
      target: "darwin-arm64",
      pkgName: "@wasmulator/bridge-darwin-arm64",
      binaryName: "wasmulator-bridge.darwin-arm64.node",
      cargoLibName: "libwasmulator_napi_bridge.dylib",
    };
  }
  if (platform === "darwin" && arch === "x64") {
    return {
      target: "darwin-x64",
      pkgName: "@wasmulator/bridge-darwin-x64",
      binaryName: "wasmulator-bridge.darwin-x64.node",
      cargoLibName: "libwasmulator_napi_bridge.dylib",
    };
  }
  if (platform === "linux" && arch === "x64") {
    return {
      target: "linux-x64-gnu",
      pkgName: "@wasmulator/bridge-linux-x64-gnu",
      binaryName: "wasmulator-bridge.linux-x64-gnu.node",
      cargoLibName: "libwasmulator_napi_bridge.so",
    };
  }
  if (platform === "linux" && arch === "arm64") {
    return {
      target: "linux-arm64-gnu",
      pkgName: "@wasmulator/bridge-linux-arm64-gnu",
      binaryName: "wasmulator-bridge.linux-arm64-gnu.node",
      cargoLibName: "libwasmulator_napi_bridge.so",
    };
  }
  if (platform === "win32" && arch === "x64") {
    return {
      target: "win32-x64-msvc",
      pkgName: "@wasmulator/bridge-win32-x64-msvc",
      binaryName: "wasmulator-bridge.win32-x64-msvc.node",
      cargoLibName: "wasmulator_napi_bridge.dll",
    };
  }
  throw new Error(
    `Unsupported platform/arch for @wasmulator/bridge: ${platform}-${arch}`,
  );
}

function resolveMaybeRelative(rawPath) {
  if (path.isAbsolute(rawPath)) {
    return rawPath;
  }
  if (process.env.INIT_CWD) {
    const fromInit = path.resolve(process.env.INIT_CWD, rawPath);
    if (fs.existsSync(fromInit)) {
      return fromInit;
    }
  }
  const fromCwd = path.resolve(process.cwd(), rawPath);
  if (fs.existsSync(fromCwd)) {
    return fromCwd;
  }
  const fromRepo = path.resolve(REPO_ROOT, rawPath);
  if (fs.existsSync(fromRepo)) {
    return fromRepo;
  }
  return fromCwd;
}

/**
 * Resolves the filesystem path to the `wasmulator-napi-bridge` native addon binary.
 *
 * Resolution order:
 * 1. `process.env.WASMULATOR_BRIDGE_NATIVE_PATH` override (local dev / CI builds).
 * 2. Local repo Cargo build output (`$CARGO_TARGET_DIR` or `../../target/{release,debug}`)
 *    or local unpacked `npm/<target>/*.node` file.
 * 3. Published npm optionalDependency (`@wasmulator/bridge-<target>`).
 *
 * @returns {string}
 */
export function resolveNativeAddonPath() {
  const searched = [];

  // 1. Explicit environment override (dev / CI without committing .node binaries).
  const envOverride = process.env.WASMULATOR_BRIDGE_NATIVE_PATH?.trim();
  if (envOverride) {
    const resolved = resolveMaybeRelative(envOverride);
    if (fs.existsSync(resolved)) {
      return resolved;
    }
    throw new Error(
      `WASMULATOR_BRIDGE_NATIVE_PATH points to a missing file: ${resolved}`,
    );
  }

  const info = currentPlatformTarget();

  // 2. Local Cargo build outputs ($CARGO_TARGET_DIR or repo-relative ../../target).
  const cargoRoots = [];
  if (process.env.CARGO_TARGET_DIR?.trim()) {
    cargoRoots.push(resolveMaybeRelative(process.env.CARGO_TARGET_DIR.trim()));
  }
  cargoRoots.push(path.join(REPO_ROOT, "target"));

  for (const targetRoot of cargoRoots) {
    for (const profile of ["release", "debug"]) {
      const candidate = path.join(targetRoot, profile, info.cargoLibName);
      searched.push(candidate);
      if (fs.existsSync(candidate)) {
        return candidate;
      }
    }
  }

  // Local unpacked platform directory inside apps/bridge-node/npm/<target>/.
  const localNpmCandidates = [
    path.join(PKG_DIR, "npm", info.target, info.binaryName),
    path.join(PKG_DIR, "npm", info.target, "index.node"),
  ];
  for (const candidate of localNpmCandidates) {
    searched.push(candidate);
    if (fs.existsSync(candidate)) {
      return candidate;
    }
  }

  // 3. Published optionalDependency package (`npx @wasmulator/bridge`).
  try {
    return requireFromPkg.resolve(info.pkgName);
  } catch {
    searched.push(`node_modules/${info.pkgName}`);
  }

  throw new Error(
    `Unable to locate native addon for @wasmulator/bridge (${info.target}). ` +
      `Searched: ${searched.join(", ")}. ` +
      `Build locally with 'cargo build -p wasmulator-napi-bridge --release' or set WASMULATOR_BRIDGE_NATIVE_PATH.`,
  );
}

function loadAddonFromPath(addonPath) {
  const mod = { exports: {} };
  const ext = path.extname(addonPath).toLowerCase();

  if (ext === ".node") {
    process.dlopen(mod, addonPath);
    return mod.exports;
  }

  // Direct process.dlopen works cleanly for .dylib/.so on Unix without copying.
  try {
    process.dlopen(mod, addonPath);
    return mod.exports;
  } catch (directErr) {
    // Fallback: stage into os.tmpdir() with a `.node` extension (e.g. Windows .dll).
    const st = fs.statSync(addonPath);
    const hash = crypto
      .createHash("sha256")
      .update(`${addonPath}:${st.size}:${st.mtimeMs}`)
      .digest("hex")
      .slice(0, 16);
    const tmpPath = path.join(
      os.tmpdir(),
      `wasmulator-bridge-${process.pid}-${hash}.node`,
    );
    fs.copyFileSync(addonPath, tmpPath);
    process.once("exit", () => {
      try {
        fs.rmSync(tmpPath, { force: true });
      } catch {
        // Best-effort cleanup.
      }
    });
    try {
      process.dlopen(mod, tmpPath);
      return mod.exports;
    } catch (copyErr) {
      const dMsg = directErr instanceof Error ? directErr.message : String(directErr);
      const cMsg = copyErr instanceof Error ? copyErr.message : String(copyErr);
      throw new Error(
        `Failed to load native addon '${addonPath}': direct=${dMsg}; tempCopy=${cMsg}`,
      );
    }
  }
}

function loadNativeAddon() {
  const addonPath = resolveNativeAddonPath();
  if (cachedAddon && cachedAddonPath === addonPath) {
    return cachedAddon;
  }
  const exportsObj = loadAddonFromPath(addonPath);
  cachedAddon = exportsObj;
  cachedAddonPath = addonPath;
  return exportsObj;
}

/**
 * Returns the `BridgeProtocol` wire version (`1`).
 * @returns {number}
 */
export function protocolVersion() {
  return loadNativeAddon().protocolVersion();
}

/**
 * Returns the canonical list of system slugs compiled into the native bridge.
 * @returns {string[]}
 */
export function availableSystems() {
  return loadNativeAddon().availableSystems();
}

/**
 * Starts the Local Native Bridge server in-process via `napi-rs` and returns a live handle.
 * @param {import("./index.d.ts").BridgeOptions} [options]
 * @returns {import("./index.d.ts").NativeBridgeHandle}
 */
export function startBridge(options) {
  return loadNativeAddon().startBridge(options);
}

/**
 * Factory facade exposing `NativeBridgeHandle.start(options)` lazily.
 */
export const NativeBridgeHandle = {
  start(options) {
    return loadNativeAddon().NativeBridgeHandle.start(options);
  },
};
