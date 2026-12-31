// SPDX-License-Identifier: MIT
// Shared renderer interfaces, built-in post-shader IDs, custom .wshader.json types,
// and forward-compatible 3D GpuCommandBuffer & 64-bit TextureCache scaffolds.

import type {
  InterlaceField,
  RendererBackendKind,
  VideoSurfaceView,
} from "../abi/types.js";
import type { CalibrationConfig } from "./calibration.js";

export type BuiltInShaderId =
  | "nearest-integer"
  | "sharp-bilinear"
  | "lightweight-crt"
  | "lcd-dot-grid";

export interface BuiltInShaderMeta {
  readonly id: BuiltInShaderId;
  readonly name: string;
  readonly modeIndex: number;
  readonly description: string;
  readonly defaultParams: readonly [number, number, number, number];
  readonly paramLabels: readonly [string, string, string, string];
}

export interface CustomShaderPreset {
  readonly name: string;
  readonly version: 1;
  readonly wgsl?: string;
  readonly glsl300?: string;
  readonly params: [number, number, number, number];
}

export interface ShaderApplyResult {
  readonly ok: boolean;
  readonly activeShaderName: string;
  readonly fellBackToNearest: boolean;
  readonly warning?: string;
}

export interface RenderFrameMetrics {
  readonly gpuMs: number;
  readonly backend: RendererBackendKind;
  readonly viewportWidth: number;
  readonly viewportHeight: number;
  readonly sourceWidth?: number;
  readonly sourceHeight?: number;
  readonly interlacedField?: InterlaceField;
}

export interface Gpu3dExecutionMetrics {
  readonly backend: RendererBackendKind;
  readonly internalScale: 1 | 2 | 3 | 4;
  readonly targetWidth: number;
  readonly targetHeight: number;
  readonly commandCount: number;
  readonly passCount: number;
  readonly drawCalls: number;
  readonly trianglesSubmitted: number;
  readonly texturesUploaded: number;
  readonly textureCacheHits: number;
  readonly textureCacheSize: number;
  readonly rttCaptures: number;
  readonly rttBinds: number;
  readonly gpuMs: number;
  readonly computeLleDispatched?: boolean;
  readonly oitResolved?: boolean;
  readonly modifierVolumesApplied?: boolean;
}

export interface RenderBackend {
  readonly kind: RendererBackendKind;
  readonly activeShaderName: string;
  resize(width: number, height: number): void;
  setCalibration(config: CalibrationConfig): void;
  setBuiltInShader(
    id: BuiltInShaderId,
    params?: readonly [number, number, number, number],
  ): Promise<ShaderApplyResult>;
  setCustomShader(preset: CustomShaderPreset): Promise<ShaderApplyResult>;
  present2D(surface: VideoSurfaceView, frameIndex: number): RenderFrameMetrics;
  presentDual2D?(
    top: VideoSurfaceView,
    bottom: VideoSurfaceView,
    frameIndex: number,
  ): RenderFrameMetrics;
  executeGpuCommands?(
    cmdBytes: Uint8Array,
    internalScale: 1 | 2 | 3 | 4,
    frameIndex?: number,
  ): Gpu3dExecutionMetrics;
  getVirtualRttReadback?(rttId: number): Uint8Array | null;
  getLastGpu3dMetrics?(): Gpu3dExecutionMetrics | null;
  dispose(): void;
}

// Forward-compatible 3D pipeline IDs (Phase 4 NDS GX / Phase 5 PSP GU / Phase 8 PSX GPU / Phase 14 N64 RDP / Phase 15 DC PVR2 / Phase 16 Saturn VDP1)
export const enum ShaderPipelineId {
  Present2D = 0,
  Nds3D = 1,
  PspGu = 2,
  Psx3d = 3,
  N64Rdp = 4,
  DcPvr2 = 5,
  SaturnVdp1 = 6,
}

export interface GpuCommandBatchHeader {
  readonly pipelineId: ShaderPipelineId;
  readonly virtualRenderTargetId: number;
  readonly internalScale: 1 | 2 | 3 | 4;
  readonly commandBytesLength: number;
}

/**
 * 64-bit content-hash LRU Texture Cache scaffold shared by 2D & future 3D pipelines.
 */
export class TextureHashCache<T> {
  private readonly entries = new Map<bigint, T>();
  private readonly maxEntries: number;
  private readonly onEvict?: (resource: T) => void;

  constructor(maxEntries = 512, onEvict?: (resource: T) => void) {
    this.maxEntries = Math.max(16, maxEntries);
    this.onEvict = onEvict;
  }

  get(hash: bigint): T | undefined {
    const found = this.entries.get(hash);
    if (found !== undefined) {
      // Refresh LRU order
      this.entries.delete(hash);
      this.entries.set(hash, found);
    }
    return found;
  }

  set(hash: bigint, value: T): void {
    if (this.entries.has(hash)) {
      this.entries.delete(hash);
    } else if (this.entries.size >= this.maxEntries) {
      const oldestKey = this.entries.keys().next().value;
      if (oldestKey !== undefined) {
        const old = this.entries.get(oldestKey);
        this.entries.delete(oldestKey);
        if (old !== undefined) {
          this.onEvict?.(old);
        }
      }
    }
    this.entries.set(hash, value);
  }

  get size(): number {
    return this.entries.size;
  }

  values(): IterableIterator<T> {
    return this.entries.values();
  }

  clear(): void {
    if (this.onEvict) {
      for (const val of this.entries.values()) {
        this.onEvict(val);
      }
    }
    this.entries.clear();
  }
}
