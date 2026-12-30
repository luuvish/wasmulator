#!/usr/bin/env node
// SPDX-License-Identifier: MIT
// CLI entry point for `@wasmulator/server` (`npx @wasmulator/server`).

import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

import {
  DEFAULT_REWIND_CAP_MB,
  DEFAULT_SERVER_PORT,
  MAX_REWIND_CAP_MB,
  MIN_REWIND_CAP_MB,
  protocolVersion,
  startServer,
} from "../index.mjs";

const BIN_DIR = path.dirname(fileURLToPath(import.meta.url));
const PKG_DIR = path.resolve(BIN_DIR, "..");
const REPO_ROOT = path.resolve(PKG_DIR, "..", "..");

function readPackageVersion() {
  try {
    const pkg = JSON.parse(fs.readFileSync(path.join(PKG_DIR, "package.json"), "utf8"));
    return typeof pkg.version === "string" ? pkg.version : "0.1.0";
  } catch {
    return "0.1.0";
  }
}

function defaultServeWebDir() {
  const candidates = [
    ...(process.env.INIT_CWD
      ? [path.resolve(process.env.INIT_CWD, "apps", "web", "dist")]
      : []),
    path.resolve(process.cwd(), "apps", "web", "dist"),
    path.resolve(REPO_ROOT, "apps", "web", "dist"),
    path.resolve(PKG_DIR, "web-dist"),
  ];
  for (const dir of candidates) {
    if (fs.existsSync(dir) && fs.statSync(dir).isDirectory()) {
      return dir;
    }
  }
  return candidates[0];
}

function printHelp() {
  const text = `wasmulator-server v${readPackageVersion()} (@wasmulator/server — napi-rs Local Native Server)

Usage:
  wasmulator-server [options]
  npx @wasmulator/server [options]

Options:
  --port <u16>              TCP port to bind (default: ${DEFAULT_SERVER_PORT}; 0 = ephemeral)
  --roms-dir <dir>          Jailed local ROM/disc library directory (0-copy host I/O)
  --saves-dir <dir>         Jailed local persistent saves & SaveState directory
  --firmware-dir <dir>      Jailed local BYO firmware/BIOS directory
  --serve-web [dir]         Serve static apps/web bundle on http://localhost:<port>
                            with COOP/COEP headers (default dir: apps/web/dist)
  --allow-origin <origin>   Additional allowed WebSocket Origin (repeatable)
  --allow-lan               Bind 0.0.0.0 instead of strict 127.0.0.1 loopback (unsafe on untrusted LANs)
  --rewind-mb <u32>         Rewind ring buffer cap in MiB (${MIN_REWIND_CAP_MB}..=${MAX_REWIND_CAP_MB}; default: ${DEFAULT_REWIND_CAP_MB})
  --no-native-jit           Disable Cranelift native JIT and force Stage 1 IR interpreter
  --print-ready-json        Emit a single-line machine-readable ready JSON event to stdout
  -v, --version             Print version and exit
  -h, --help                Show this help message and exit
`;
  process.stdout.write(text);
}

/**
 * Parses CLI flags identically to `wasmulator serve`.
 * @param {string[]} argv
 */
export function parseServerCliArgs(argv) {
  const opts = {
    port: DEFAULT_SERVER_PORT,
    allowLan: false,
    romsDir: undefined,
    savesDir: undefined,
    firmwareDir: undefined,
    serveWebDir: undefined,
    allowOrigins: [],
    rewindCapMb: DEFAULT_REWIND_CAP_MB,
    preferCranelift: undefined,
    printReadyJson: false,
    help: false,
    version: false,
  };

  function parseIntStrict(raw, flagName, min, max) {
    if (!/^\d+$/.test(raw)) {
      throw new Error(`${flagName} expects an integer in ${min}..=${max}, got '${raw}'`);
    }
    const n = Number(raw);
    if (!Number.isInteger(n) || n < min || n > max) {
      throw new Error(`${flagName} must be in ${min}..=${max}, got '${raw}'`);
    }
    return n;
  }

  for (let i = 0; i < argv.length; i++) {
    const rawArg = argv[i];
    if (rawArg === "-h" || rawArg === "--help") {
      opts.help = true;
      continue;
    }
    if (rawArg === "-v" || rawArg === "--version") {
      opts.version = true;
      continue;
    }

    let flag = rawArg;
    let inlineVal;
    const eqIdx = rawArg.indexOf("=");
    if (rawArg.startsWith("--") && eqIdx !== -1) {
      flag = rawArg.slice(0, eqIdx);
      inlineVal = rawArg.slice(eqIdx + 1);
    }

    const nextValue = (name) => {
      if (inlineVal !== undefined) {
        return inlineVal;
      }
      if (i + 1 >= argv.length) {
        throw new Error(`Missing value for ${name}`);
      }
      return argv[++i];
    };

    switch (flag) {
      case "--port": {
        opts.port = parseIntStrict(nextValue("--port"), "--port", 0, 65535);
        break;
      }
      case "--roms-dir": {
        opts.romsDir = nextValue("--roms-dir");
        break;
      }
      case "--saves-dir": {
        opts.savesDir = nextValue("--saves-dir");
        break;
      }
      case "--firmware-dir": {
        opts.firmwareDir = nextValue("--firmware-dir");
        break;
      }
      case "--serve-web": {
        if (inlineVal !== undefined) {
          opts.serveWebDir = inlineVal.trim() || defaultServeWebDir();
        } else if (i + 1 < argv.length && !argv[i + 1].startsWith("-")) {
          opts.serveWebDir = argv[++i];
        } else {
          opts.serveWebDir = defaultServeWebDir();
        }
        break;
      }
      case "--allow-origin": {
        const origin = nextValue("--allow-origin").trim();
        if (!origin) {
          throw new Error("--allow-origin cannot be empty");
        }
        opts.allowOrigins.push(origin);
        break;
      }
      case "--allow-lan": {
        if (inlineVal !== undefined) {
          throw new Error("--allow-lan does not take a value");
        }
        opts.allowLan = true;
        break;
      }
      case "--rewind-mb": {
        opts.rewindCapMb = parseIntStrict(
          nextValue("--rewind-mb"),
          "--rewind-mb",
          MIN_REWIND_CAP_MB,
          MAX_REWIND_CAP_MB,
        );
        break;
      }
      case "--no-native-jit": {
        if (inlineVal !== undefined) {
          throw new Error("--no-native-jit does not take a value");
        }
        opts.preferCranelift = false;
        break;
      }
      case "--print-ready-json": {
        if (inlineVal !== undefined) {
          throw new Error("--print-ready-json does not take a value");
        }
        opts.printReadyJson = true;
        break;
      }
      default:
        throw new Error(`Unknown option: ${rawArg}. Run with --help for usage.`);
    }
  }

  return opts;
}

function main() {
  let cli;
  try {
    cli = parseServerCliArgs(process.argv.slice(2));
  } catch (err) {
    process.stderr.write(
      `error: ${err instanceof Error ? err.message : String(err)}\n`,
    );
    process.exit(2);
  }

  if (cli.help) {
    printHelp();
    process.exit(0);
  }

  if (cli.version) {
    process.stdout.write(`wasmulator-server ${readPackageVersion()}\n`);
    process.exit(0);
  }

  if (cli.allowLan) {
    process.stderr.write(
      "[SECURITY WARNING] --allow-lan enabled: binding 0.0.0.0 exposes the Local Native Server to your local network.\n" +
        "[SECURITY WARNING] Only use --allow-lan on trusted networks and protect your one-time pairing token.\n",
    );
  }

  const serverOptions = {
    port: cli.port,
    allowLan: cli.allowLan,
    rewindCapMb: cli.rewindCapMb,
    allowOrigins: cli.allowOrigins,
  };
  if (cli.romsDir !== undefined) serverOptions.romsDir = cli.romsDir;
  if (cli.savesDir !== undefined) serverOptions.savesDir = cli.savesDir;
  if (cli.firmwareDir !== undefined) serverOptions.firmwareDir = cli.firmwareDir;
  if (cli.serveWebDir !== undefined) serverOptions.serveWebDir = cli.serveWebDir;
  if (cli.preferCranelift !== undefined) serverOptions.preferCranelift = cli.preferCranelift;

  let handle;
  try {
    handle = startServer(serverOptions);
  } catch (err) {
    process.stderr.write(
      `failed to start @wasmulator/server: ${err instanceof Error ? err.message : String(err)}\n`,
    );
    process.exit(1);
  }

  const status = JSON.parse(handle.statusJson());
  const addr = handle.addr();
  const port = handle.port();
  const token = handle.pairingToken();
  const wsUrl = handle.wsUrl();
  const webUrl = handle.webUrl();
  const pairingUrl = handle.pairingUrl();

  if (cli.printReadyJson) {
    const readyPayload = {
      event: "ready",
      addr,
      port,
      token,
      wsUrl,
      pairingUrl,
      hostKind: status.host_kind,
      gpuBackend: status.gpu_backend,
      jitBackend: status.jit_backend,
    };
    if (webUrl) {
      readyPayload.webUrl = webUrl;
    }
    readyPayload.rewindCapMb = cli.rewindCapMb;
    readyPayload.allowLan = status.allow_lan;
    readyPayload.serveWeb = status.serve_web;
    readyPayload.protocolVersion = protocolVersion();
    process.stdout.write(`${JSON.stringify(readyPayload)}\n`);
  } else {
    process.stdout.write(
      `wasmulator Local Native Server (@wasmulator/server v${readPackageVersion()}, LocalServerProtocol v${protocolVersion()})\n` +
        `  Host:        ${status.host_kind}\n` +
        `  Listen:      ${addr}${cli.allowLan ? " (LAN ENABLED)" : " (loopback-only)"}\n` +
        `  WebSocket:   ${wsUrl}\n` +
        (webUrl ? `  Web SPA:     ${webUrl}\n` : "") +
        `  GPU Backend: ${status.gpu_backend}\n` +
        `  JIT Backend: ${status.jit_backend}\n` +
        `  Rewind Cap:  ${cli.rewindCapMb} MiB\n` +
        `  Token:       ${token}\n` +
        `  Pairing URL: ${pairingUrl}\n` +
        `Press Ctrl-C to stop.\n`,
    );
  }

  // Keep the Node event loop alive while the Rust accept loop serves requests.
  const keepAlive = setInterval(() => {}, 60_000);
  let stopping = false;

  const shutdown = (signal) => {
    if (stopping) return;
    stopping = true;
    clearInterval(keepAlive);
    try {
      handle.stop();
    } catch {
      // Ignore shutdown error during signal handling.
    }
    if (!cli.printReadyJson) {
      process.stderr.write(`\nReceived ${signal}; server stopped.\n`);
    }
    process.exit(0);
  };

  process.on("SIGINT", () => shutdown("SIGINT"));
  process.on("SIGTERM", () => shutdown("SIGTERM"));
}

function isDirectEntryInvocation() {
  if (!process.argv[1]) return false;
  try {
    return (
      fs.realpathSync(process.argv[1]) ===
      fs.realpathSync(fileURLToPath(import.meta.url))
    );
  } catch {
    return path.resolve(process.argv[1]) === path.resolve(fileURLToPath(import.meta.url));
  }
}

if (isDirectEntryInvocation()) {
  main();
}
