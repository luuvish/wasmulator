// SPDX-License-Identifier: MIT
// Pure SNES worker protocol control dispatcher shared by emulator-worker.ts and Node unit tests.

import {
  DEFAULT_SNES_VIDEO_OPTIONS,
  type CoreInstance,
  type SnesRuntimeConfig,
} from "../abi/types.js";
import type { MainToWorkerMessage, WorkerToMainMessage } from "./protocol.js";

export type SnesControlMessage = Extract<
  MainToWorkerMessage,
  | { type: "set-snes-region" }
  | { type: "set-snes-video-options" }
  | { type: "set-snes-mouse-port" }
  | { type: "mount-firmware" }
  | { type: "clear-firmware" }
  | { type: "load-battery" }
  | { type: "flush-battery" }
  | { type: "flush-media-slot" }
>;

export interface SnesControlDispatchResult {
  readonly response?: WorkerToMainMessage;
  readonly transfer?: Transferable[];
  readonly clearRewind?: boolean;
}

export function getSnesRuntimeConfig(core: CoreInstance): SnesRuntimeConfig | undefined {
  if (core.descriptor.slug !== "snes") {
    return undefined;
  }
  return {
    region: core.getSnesRegion?.() ?? "ntsc",
    videoOptions: core.getSnesVideoOptions?.() ?? { ...DEFAULT_SNES_VIDEO_OPTIONS },
    mousePort: core.getSnesMousePort?.() ?? -1,
  };
}

/**
 * Executes a SNES / firmware / battery-SRAM worker protocol message against a live `CoreInstance`
 * (either `WasmHybridCore` or `MockCore`) and returns the typed `WorkerToMainMessage` reply.
 */
export function dispatchSnesControlMessage(
  core: CoreInstance,
  msg: SnesControlMessage,
): SnesControlDispatchResult {
  switch (msg.type) {
    case "set-snes-region": {
      core.setSnesRegion?.(msg.region);
      return {
        clearRewind: true,
        response: {
          type: "snes-region-updated",
          region: core.getSnesRegion?.() ?? msg.region,
          nativeFpsNum: core.descriptor.nativeFpsNum,
          nativeFpsDen: core.descriptor.nativeFpsDen,
        },
      };
    }

    case "set-snes-video-options": {
      core.setSnesVideoOptions?.(msg.options);
      return {
        response: {
          type: "snes-video-options-updated",
          options: core.getSnesVideoOptions?.() ?? {
            pseudoHiresBlend: Boolean(msg.options.pseudoHiresBlend),
            deinterlace: msg.options.deinterlace === "bob" ? "bob" : "weave",
          },
        },
      };
    }

    case "set-snes-mouse-port": {
      core.setSnesMousePort?.(msg.port);
      return {
        response: {
          type: "snes-mouse-port-updated",
          port: core.getSnesMousePort?.() ?? msg.port,
        },
      };
    }

    case "mount-firmware": {
      try {
        core.mountFirmware?.(msg.slotKey, msg.bytes);
        return {
          response: {
            type: "firmware-mounted",
            slotKey: msg.slotKey,
            ok: true,
            opl4WavebankLoaded: core.getOpl4WavebankLoaded?.(),
            msxExpansionAudio: core.getMsxExpansionAudio?.(),
          },
        };
      } catch (err) {
        return {
          response: {
            type: "firmware-mounted",
            slotKey: msg.slotKey,
            ok: false,
            error: err instanceof Error ? err.message : String(err),
          },
        };
      }
    }

    case "clear-firmware": {
      try {
        core.clearFirmware?.(msg.slotKey);
        return {
          clearRewind: true,
          response: {
            type: "firmware-cleared",
            slotKey: msg.slotKey,
            ok: true,
            opl4WavebankLoaded: core.getOpl4WavebankLoaded?.(),
            msxExpansionAudio: core.getMsxExpansionAudio?.(),
          },
        };
      } catch (err) {
        return {
          response: {
            type: "firmware-cleared",
            slotKey: msg.slotKey,
            ok: false,
            error: err instanceof Error ? err.message : String(err),
          },
        };
      }
    }

    case "load-battery": {
      core.loadBatteryRam(msg.bytes);
      return {};
    }

    case "flush-battery": {
      const bytes = core.getBatteryRam();
      if (bytes) {
        const copy = new Uint8Array(bytes);
        return {
          response: {
            type: "battery-data",
            reqId: msg.reqId,
            reason: msg.reason,
            bytes: copy,
          },
          transfer: [copy.buffer],
        };
      }
      return {
        response: {
          type: "battery-data",
          reqId: msg.reqId,
          reason: msg.reason,
          bytes: null,
        },
      };
    }

    case "flush-media-slot": {
      const bytes = core.getMediaBytes?.(msg.slotId) ?? null;
      if (bytes) {
        const copy = new Uint8Array(bytes);
        return {
          response: {
            type: "media-slot-data",
            reqId: msg.reqId,
            slotId: msg.slotId,
            reason: msg.reason,
            bytes: copy,
          },
          transfer: [copy.buffer],
        };
      }
      return {
        response: {
          type: "media-slot-data",
          reqId: msg.reqId,
          slotId: msg.slotId,
          reason: msg.reason,
          bytes: null,
        },
      };
    }
  }
}
