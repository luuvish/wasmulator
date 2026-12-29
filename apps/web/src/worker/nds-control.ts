// SPDX-License-Identifier: MIT
// Pure NDS worker control dispatcher & >64 MiB synchronous host BlockStorage mount helper
// shared by emulator-worker.ts and Node unit tests.

import {
  DEFAULT_NDS_RUNTIME_CONFIG,
  type CoreInstance,
  type Nds3dScale,
  type NdsRuntimeConfig,
} from "../abi/types.js";
import type {
  BlockBackingKind,
  SyncBlockDevice,
  WorkerBlockStorageBridge,
} from "../storage/block-storage.js";
import type { MainToWorkerMessage, WorkerToMainMessage } from "./protocol.js";

export type NdsControlMessage = Extract<
  MainToWorkerMessage,
  { type: "set-nds-3d-scale" }
>;

export interface NdsControlDispatchResult {
  readonly response?: WorkerToMainMessage;
}

export interface LargeMediaMountResult {
  readonly hostStreamed: boolean;
  readonly backing: BlockBackingKind;
  readonly byteLength: number;
}

export function getNdsRuntimeConfig(core: CoreInstance): NdsRuntimeConfig | undefined {
  if (core.descriptor.slug !== "nds") {
    return undefined;
  }
  return {
    ...DEFAULT_NDS_RUNTIME_CONFIG,
    internal3dScale: core.getNds3dScale?.() ?? DEFAULT_NDS_RUNTIME_CONFIG.internal3dScale,
  };
}

export function dispatchNdsControlMessage(
  core: CoreInstance,
  msg: NdsControlMessage,
): NdsControlDispatchResult {
  switch (msg.type) {
    case "set-nds-3d-scale": {
      const clamped = (Math.max(1, Math.min(4, msg.scale | 0)) as Nds3dScale);
      core.setNds3dScale?.(clamped);
      return {
        response: {
          type: "nds-3d-scale-updated",
          scale: core.getNds3dScale?.() ?? clamped,
        },
      };
    }
  }
}

/**
 * Mounts a large (>64 MiB) synchronous block device (`FileReaderSyncBlockDevice` or OPFS
 * `OpfsSyncHandleBlockDevice`) into the Worker host block storage bridge without copying the
 * ROM into RAM. Prefers native `core.mountHostMedia(...)` (`WasmMachineBridge::mount_host_media`)
 * and falls back cleanly to a 64 KiB header sample + total byte length for cores without host
 * block imports.
 */
export function mountLargeMediaDevice(
  core: CoreInstance,
  blockStorage: WorkerBlockStorageBridge,
  slotId: number,
  name: string,
  device: SyncBlockDevice,
  writable = false,
): LargeMediaMountResult {
  blockStorage.mount(slotId, device);
  const hostStreamed = Boolean(
    core.mountHostMedia?.(slotId, name, slotId, device.byteLength, writable),
  );
  if (!hostStreamed) {
    const headerSample = new Uint8Array(Math.min(65536, device.byteLength));
    if (headerSample.byteLength > 0) {
      device.readSync(0, headerSample);
    }
    core.mountMedia(slotId, name, headerSample, device.byteLength, writable);
  }
  return {
    hostStreamed,
    backing: device.kind,
    byteLength: device.byteLength,
  };
}
