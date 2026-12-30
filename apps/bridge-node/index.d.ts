// SPDX-License-Identifier: MIT
// TypeScript declarations for @wasmulator/bridge (napi-rs Local Native Bridge host).

export type BridgeHostKind = "rust-cli" | "napi-node";

export type BridgeGpuBackendKind =
  | "wgpu-metal"
  | "wgpu-vulkan"
  | "wgpu-dx12"
  | "software-fallback";

export type BridgeJitBackendKind = "cranelift" | "ir-interpreter";

export interface BridgeOptions {
  /** Listening TCP port (`0` selects an OS-assigned ephemeral loopback port; default `17890`). */
  port?: number;
  /** Bind `0.0.0.0` instead of strict `127.0.0.1` loopback (explicit opt-in; default `false`). */
  allowLan?: boolean;
  /** Optional jailed local ROM library directory (`--roms-dir`). */
  romsDir?: string;
  /** Optional jailed local persistent saves directory (`--saves-dir`). */
  savesDir?: string;
  /** Optional jailed local BYO firmware directory (`--firmware-dir`). */
  firmwareDir?: string;
  /** Optional jailed static `apps/web` bundle directory (`--serve-web`). */
  serveWebDir?: string;
  /** Extra allowed browser `Origin` entries (`--allow-origin`). */
  allowOrigins?: string[];
  /** Rewind ring buffer cap in MiB (`64..=512`; default `256`). */
  rewindCapMb?: number;
  /** Prefer native Cranelift JIT when supported by the host CPU architecture. */
  preferCranelift?: boolean;
}

export interface BridgeServerStatus {
  running: boolean;
  addr: string;
  port: number;
  allow_lan: boolean;
  serve_web: boolean;
  active_connections: number;
  frames_emitted: number;
  host_kind: BridgeHostKind;
  gpu_backend: BridgeGpuBackendKind;
  jit_backend: BridgeJitBackendKind;
}

export interface PlatformTargetInfo {
  target: string;
  pkgName: string;
  binaryName: string;
  cargoLibName: string;
}

export declare class NativeBridgeHandle {
  static start(options?: BridgeOptions): NativeBridgeHandle;
  addr(): string;
  port(): number;
  wsUrl(): string;
  webUrl(): string | null;
  pairingToken(): string;
  pairingUrl(baseUrl?: string): string;
  statusJson(): string;
  isRunning(): boolean;
  resetPairingToken(): string;
  stop(): void;
}

export declare const DEFAULT_BRIDGE_PORT: 17890;
export declare const DEFAULT_REWIND_CAP_MB: 256;
export declare const MIN_REWIND_CAP_MB: 64;
export declare const MAX_REWIND_CAP_MB: 512;

export declare function currentPlatformTarget(): PlatformTargetInfo;
export declare function resolveNativeAddonPath(): string;
export declare function protocolVersion(): number;
export declare function availableSystems(): string[];
export declare function startBridge(options?: BridgeOptions): NativeBridgeHandle;
