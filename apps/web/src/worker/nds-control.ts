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

export const FULL_MEDIA_READ_LIMIT_BYTES = 64 * 1024 * 1024; // 64 MiB

export interface LargeMediaMountResult {
  readonly hostStreamed: boolean;
  readonly fullBytesLoaded: boolean;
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

function readDeviceRangeSync(device: SyncBlockDevice, length: number): Uint8Array {
  const out = new Uint8Array(length);
  let offset = 0;
  while (offset < length) {
    const read = device.readSync(offset, out.subarray(offset));
    if (read <= 0) break;
    offset += read;
  }
  return offset === length ? out : out.subarray(0, offset);
}

/**
 * Mounts a synchronous block device (`FileReaderSyncBlockDevice` or OPFS
 * `OpfsSyncHandleBlockDevice`) into the Worker host block storage bridge.
 * - Prefers native `core.mountHostMedia(...)` (`WasmMachineBridge::mount_host_media`) for
 *   streaming optical / >64 MiB cores without copying into RAM.
 * - When the active core lacks `mount_host_media` (e.g. PC-8801 `.d88`/`.dsk`/`.t88`/`.cmt`
 *   or cartridge/floppy cores <= 64 MiB), reads the FULL file bytes from the block device so
 *   pinned OPFS images never truncate to a 64 KiB header sample.
 * - Only falls back to a 64 KiB header sample for >64 MiB images on non-streaming mock cores.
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
  const hostStreamed =
    core.descriptor.slug === "pc98" && typeof core.mountPc98HostMedia === "function"
      ? core.mountPc98HostMedia(slotId, name, device.byteLength, (offset, out) =>
          device.readSync(Number(offset), out),
        )
      : Boolean(core.mountHostMedia?.(slotId, name, slotId, device.byteLength, writable));
  let fullBytesLoaded = false;
  if (!hostStreamed) {
    const readLen =
      device.byteLength <= FULL_MEDIA_READ_LIMIT_BYTES
        ? device.byteLength
        : Math.min(65536, device.byteLength);
    const bytes = readLen > 0 ? readDeviceRangeSync(device, readLen) : new Uint8Array(0);
    fullBytesLoaded = bytes.byteLength === device.byteLength;
    core.mountMedia(slotId, name, bytes, device.byteLength, writable);
  }
  return {
    hostStreamed,
    fullBytesLoaded,
    backing: device.kind,
    byteLength: device.byteLength,
  };
}
