// SPDX-License-Identifier: MIT
// Primary WebGPU 2D/3D presentation backend supporting OffscreenCanvas and HTMLCanvasElement,
// 4 built-in MIT shaders, validated single-pass .wshader.json custom shaders with automatic
// Nearest Integer fallback, NDS dual-screen presentation (Stacked/Side-by-Side/Hybrid + hinge gap
// + LCD gamma), and dedicated SHADER_NDS_3D Hardware 3D pipeline (1x-4x scaling, 64-bit
// TextureHashCache, GPU->GPU Virtual RTT pool rtt_id 0..3, async 1-frame-delayed readback).

import type { VideoSurfaceView } from "../abi/types.js";
import {
  computeDisplayViewport,
  computeDualScreenLayout,
  createDefaultCalibration,
  type CalibrationConfig,
  type ViewportRect,
} from "./calibration.js";
import {
  AsyncVirtualRttReadbackCache,
  CAPTURE_RTT_FLAG,
  countSubmittedTriangles,
  createDefaultDcPvr2FogTable,
  createDefaultDcPvr2Slot0,
  createDefaultNds3dSlot0,
  createDefaultNds3dSlot1,
  createDefaultN64RdpSlot0,
  createDefaultPspGuSlot0,
  createDefaultPsx3dSlot0,
  createDefaultSaturnVdp1Slot0,
  DC_BLEND_FACTOR,
  DC_CULL_MODE,
  DC_DEPTH_FUNC,
  DC_DISPLAY_CTRL_FLAG,
  DC_LIST_TYPE,
  DC_PIPELINE_FLAG,
  DC_PVR2_BASE_HEIGHT,
  DC_PVR2_BASE_WIDTH,
  DC_PVR2_UNIFORM_SLOT0_BYTES,
  DC_PVR2_UNIFORM_SLOT1_BYTES,
  DC_PVR2_VERTEX_STRIDE_BYTES,
  DC_TEX_FLAG,
  DC_VIRTUAL_RTT_POOL_SIZE,
  decodePspBlendState,
  decodePspStencilState,
  detectDcDisplayDimensions,
  detectGpuStreamPipeline,
  detectN64DisplayDimensions,
  detectPsxDisplayDimensions,
  detectSaturnDisplayDimensions,
  GpuCommandOpcode,
  GpuIndexFormat,
  GpuPrimitiveTopology,
  isValidN64Rdp1Payload,
  isValidWgp1Header,
  iterateGpuCommands,
  N64_PIPELINE_FLAG,
  N64_RDP_BASE_HEIGHT,
  N64_RDP_BASE_WIDTH,
  N64_RDP_LLE_SLOT,
  N64_RDP_TMEM_BYTES,
  N64_RDP_TMEM_SLOT,
  N64_RDP_UNIFORM_SLOT0_BYTES,
  N64_RDP_VERTEX_STRIDE_BYTES,
  N64_TEX_FLAG,
  N64_VIRTUAL_RTT_POOL_SIZE,
  NDS_3D_BASE_HEIGHT,
  NDS_3D_BASE_WIDTH,
  NDS_3D_UNIFORM_SLOT0_BYTES,
  NDS_3D_UNIFORM_SLOT1_BYTES,
  NDS_3D_VERTEX_STRIDE_BYTES,
  NDS_TEX_FLAG,
  NDS_VIRTUAL_RTT_POOL_SIZE,
  packDcPvr2FogTable,
  packDcPvr2UniformSlot0,
  packN64RdpUniformSlot0,
  packNds3dUniformSlot0,
  packNds3dUniformSlot1,
  packPspGuUniformSlot0,
  packPsx3dUniformSlot0,
  packSaturnVdp1UniformSlot0,
  PSP_ALPHA_FUNC,
  PSP_BLEND_FACTOR,
  PSP_BLEND_OP,
  PSP_DEFAULT_BLEND_PACKED,
  PSP_GU_BASE_HEIGHT,
  PSP_GU_BASE_WIDTH,
  PSP_GU_FLAG_BIT,
  PSP_GU_UNIFORM_SLOT0_BYTES,
  PSP_GU_VERTEX_STRIDE_BYTES,
  PSP_TEX_FLAG,
  PSP_VIRTUAL_RTT_POOL_SIZE,
  PSX_3D_BASE_HEIGHT,
  PSX_3D_BASE_WIDTH,
  PSX_3D_FLAG_BIT,
  PSX_3D_UNIFORM_SLOT0_BYTES,
  PSX_3D_VERTEX_STRIDE_BYTES,
  PSX_BLEND_MODE,
  PSX_PIPELINE_FLAG,
  PSX_TEX_FLAG,
  PSX_VIRTUAL_RTT_POOL_SIZE,
  resolveDcRttSlotIndex,
  resolveN64RttSlotIndex,
  resolvePspRttSlotIndex,
  resolvePsxRttSlotIndex,
  resolveSaturnRttSlotIndex,
  SATURN_BLEND_MODE,
  SATURN_UNIFORM_FLAG,
  SATURN_VDP1_BASE_HEIGHT,
  SATURN_VDP1_BASE_WIDTH,
  SATURN_VDP1_UNIFORM_SLOT0_BYTES,
  SATURN_VDP1_VERTEX_STRIDE_BYTES,
  SATURN_VIRTUAL_RTT_POOL_SIZE,
  unpackRgba32ToFloat4,
  unpackSaturnVdp1BindFlags,
  VIRTUAL_RTT_POOL_SIZE,
  WGP1_HEADER_BYTES,
} from "./gpu-command-decoder.js";
import { DC_PVR2_COMPOSITE_WGSL, DC_PVR2_WGSL } from "./dc-pvr2-shaders.js";
import {
  N64_RDP_COMPOSITE_WGSL,
  N64_RDP_LLE_COMPUTE_WGSL,
  N64_RDP_WGSL,
} from "./n64-rdp-shaders.js";
import { NDS_3D_COMPOSITE_WGSL, NDS_3D_WGSL } from "./nds-3d-shaders.js";
import { PSP_GU_COMPOSITE_WGSL, PSP_GU_WGSL } from "./psp-gu-shaders.js";
import { PSX_3D_COMPOSITE_WGSL, PSX_3D_WGSL } from "./psx-3d-shaders.js";
import { SATURN_VDP1_COMPOSITE_WGSL, SATURN_VDP1_WGSL } from "./saturn-vdp1-shaders.js";
import {
  buildCustomWgslSource,
  getBuiltInShaderMeta,
  PRESENT_2D_WGSL,
} from "./post-shaders.js";
import {
  ShaderPipelineId,
  TextureHashCache,
  type BuiltInShaderId,
  type CustomShaderPreset,
  type Gpu3dExecutionMetrics,
  type RenderBackend,
  type RenderFrameMetrics,
  type ShaderApplyResult,
} from "./types.js";

const UNIFORM_BUFFER_BYTES = 64;
const MAX_CACHED_SURFACES = 8;

interface CachedGpuSurface {
  readonly key: string;
  readonly width: number;
  readonly height: number;
  readonly texture: GPUTexture;
  readonly view: GPUTextureView;
  readonly bgNearest: GPUBindGroup;
  readonly bgLinear: GPUBindGroup;
}

interface CachedGpu3dTexture {
  readonly width: number;
  readonly height: number;
  readonly texFlags: number;
  readonly texture: GPUTexture;
  readonly view: GPUTextureView;
  bindGroup: GPUBindGroup;
}

interface Gpu3dResources {
  readonly bindGroupLayout: GPUBindGroupLayout;
  readonly pipelineLayout: GPUPipelineLayout;
  readonly pipelineTriList: GPURenderPipeline;
  readonly pipelineTriStrip: GPURenderPipeline;
  readonly slot0Buffer: GPUBuffer;
  readonly slot1Buffer: GPUBuffer;
  readonly samplerClamp: GPUSampler;
  readonly samplerByFlags: Map<number, GPUSampler>;
  readonly defaultWhiteTex: GPUTexture;
  readonly defaultWhiteBg: GPUBindGroup;
  readonly overlayBindGroupLayout: GPUBindGroupLayout;
  readonly overlayPipelineLayout: GPUPipelineLayout;
  readonly overlayPipeline: GPURenderPipeline;
  readonly overlayUniformBuffer: GPUBuffer;
  vertexBuffer: GPUBuffer;
  vertexCapacityBytes: number;
  indexBuffer: GPUBuffer;
  indexCapacityBytes: number;
  scale: 1 | 2 | 3 | 4;
  targetWidth: number;
  targetHeight: number;
  colorTarget: GPUTexture;
  colorTargetView: GPUTextureView;
  overlayBgByMaskView: WeakMap<GPUTextureView, GPUBindGroup>;
  depthTarget: GPUTexture;
  depthTargetView: GPUTextureView;
  rttTextures: GPUTexture[];
  rttBindGroups: GPUBindGroup[];
  stagingReadbackBuf: GPUBuffer | null;
  stagingReadbackBytesPerRow: number;
  stagingReadbackInFlight: boolean;
}

const PSP_SLOT0_INITIAL_SLOTS = 256;

interface PspGpu3dResources {
  readonly bindGroupLayout: GPUBindGroupLayout;
  readonly pipelineLayout: GPUPipelineLayout;
  readonly shaderModule: GPUShaderModule;
  readonly vertexBuffers: GPUVertexBufferLayout[];
  /** Pre-built 4-variant triangle-list cache keyed by `(alphaBlend ? 1 : 0) | (depthTest ? 2 : 0)`. */
  readonly pipelineTriListVariants: readonly [
    GPURenderPipeline,
    GPURenderPipeline,
    GPURenderPipeline,
    GPURenderPipeline,
  ];
  readonly pipelineCache: Map<string, GPURenderPipeline>;
  slot0Buffer: GPUBuffer;
  readonly slot0Stride: number;
  slot0CapacitySlots: number;
  readonly samplerDefault: GPUSampler;
  readonly samplerByFlags: Map<number, GPUSampler>;
  readonly defaultWhiteTex: GPUTexture;
  readonly defaultWhiteView: GPUTextureView;
  defaultWhiteBg: GPUBindGroup;
  readonly overlayBindGroupLayout: GPUBindGroupLayout;
  readonly overlayPipelineLayout: GPUPipelineLayout;
  readonly overlayPipeline: GPURenderPipeline;
  readonly overlayUniformBuffer: GPUBuffer;
  vertexBuffer: GPUBuffer;
  vertexCapacityBytes: number;
  indexBuffer: GPUBuffer;
  indexCapacityBytes: number;
  scale: 1 | 2 | 3 | 4;
  targetWidth: number;
  targetHeight: number;
  colorTarget: GPUTexture;
  colorTargetView: GPUTextureView;
  overlayBg: GPUBindGroup;
  depthTarget: GPUTexture;
  depthTargetView: GPUTextureView;
  rttTextures: GPUTexture[];
  rttViews: GPUTextureView[];
  rttBindGroups: GPUBindGroup[];
  rttSampleTextures: GPUTexture[];
  rttSampleViews: GPUTextureView[];
  rttSampleBindGroups: GPUBindGroup[];
  rttSampleDims: Array<{ width: number; height: number }>;
  rttCaptured: boolean[];
  stagingReadbackBuf: GPUBuffer | null;
  stagingReadbackBytesPerRow: number;
  stagingReadbackInFlight: boolean;
}

interface PsxGpu3dResources {
  readonly bindGroupLayout: GPUBindGroupLayout;
  readonly pipelineLayout: GPUPipelineLayout;
  readonly shaderModule: GPUShaderModule;
  readonly pipelineCache: Map<number, GPURenderPipeline>;
  readonly slot0Buffer: GPUBuffer;
  readonly samplerDefault: GPUSampler;
  readonly samplerByFlags: Map<number, GPUSampler>;
  readonly defaultWhiteTex: GPUTexture;
  readonly defaultWhiteBg: GPUBindGroup;
  readonly overlayBindGroupLayout: GPUBindGroupLayout;
  readonly overlayPipelineLayout: GPUPipelineLayout;
  readonly overlayPipeline: GPURenderPipeline;
  readonly overlayUniformBuffer: GPUBuffer;
  vertexBuffer: GPUBuffer;
  vertexCapacityBytes: number;
  indexBuffer: GPUBuffer;
  indexCapacityBytes: number;
  scale: 1 | 2 | 3 | 4;
  baseWidth: number;
  baseHeight: number;
  targetWidth: number;
  targetHeight: number;
  colorTarget: GPUTexture;
  colorTargetView: GPUTextureView;
  overlayBg: GPUBindGroup;
  depthStencilTarget: GPUTexture;
  depthStencilView: GPUTextureView;
  rttTextures: GPUTexture[];
  rttViews: GPUTextureView[];
  rttBindGroups: GPUBindGroup[];
  stagingReadbackBuf: GPUBuffer | null;
  stagingReadbackBytesPerRow: number;
  stagingReadbackInFlight: boolean;
}

interface N64Gpu3dResources {
  readonly bindGroupLayout: GPUBindGroupLayout;
  readonly pipelineLayout: GPUPipelineLayout;
  readonly shaderModule: GPUShaderModule;
  readonly pipelineCache: Map<number, GPURenderPipeline>;
  readonly slot0Buffer: GPUBuffer;
  readonly samplerDefault: GPUSampler;
  readonly samplerByFlags: Map<number, GPUSampler>;
  readonly defaultWhiteTex: GPUTexture;
  readonly defaultWhiteBg: GPUBindGroup;
  readonly overlayBindGroupLayout: GPUBindGroupLayout;
  readonly overlayPipelineLayout: GPUPipelineLayout;
  readonly overlayPipeline: GPURenderPipeline;
  readonly overlayUniformBuffer: GPUBuffer;
  vertexBuffer: GPUBuffer;
  vertexCapacityBytes: number;
  indexBuffer: GPUBuffer;
  indexCapacityBytes: number;
  scale: 1 | 2 | 3 | 4;
  baseWidth: number;
  baseHeight: number;
  targetWidth: number;
  targetHeight: number;
  colorTarget: GPUTexture;
  colorTargetView: GPUTextureView;
  overlayBg: GPUBindGroup;
  depthTarget: GPUTexture;
  depthTargetView: GPUTextureView;
  rttTextures: GPUTexture[];
  rttViews: GPUTextureView[];
  rttBindGroups: GPUBindGroup[];
  stagingReadbackBuf: GPUBuffer | null;
  stagingReadbackBytesPerRow: number;
  stagingReadbackInFlight: boolean;
  // WebGPU Compute Parallel LLE RDP resources (Virtual RDRAM color + Z/coverage buffers)
  readonly computeAvailable: boolean;
  readonly computeBindGroupLayout: GPUBindGroupLayout | null;
  readonly computePipelineLayout: GPUPipelineLayout | null;
  readonly computePipeline: GPUComputePipeline | null;
  readonly computeDispatchUniformBuffer: GPUBuffer | null;
  tmemBuffer: GPUBuffer | null;
  tmemCapacityBytes: number;
  tmemBoundBytes: number;
  rdpCmdBuffer: GPUBuffer | null;
  rdpCmdCapacityBytes: number;
  rdramColorBuffer: GPUBuffer | null;
  rdramZBuffer: GPUBuffer | null;
  rdramRowStridePx: number;
  computeBindGroup: GPUBindGroup | null;
}

const DC_SLOT0_INITIAL_SLOTS = 256;
const DC_SLOT1_INITIAL_SLOTS = 8;

interface DcGpu3dResources {
  readonly bindGroupLayout: GPUBindGroupLayout;
  readonly oitBindGroupLayout: GPUBindGroupLayout;
  readonly pipelineLayout: GPUPipelineLayout;
  readonly shaderModule: GPUShaderModule;
  readonly vertexBuffers: GPUVertexBufferLayout[];
  readonly pipelineCache: Map<string, GPURenderPipeline>;
  readonly resolvePipeline: GPURenderPipeline;
  slot0Buffer: GPUBuffer;
  readonly slot0Stride: number;
  slot0CapacitySlots: number;
  slot1FogBuffer: GPUBuffer;
  readonly slot1Stride: number;
  slot1CapacitySlots: number;
  readonly samplerDefault: GPUSampler;
  readonly samplerByFlags: Map<number, GPUSampler>;
  readonly defaultWhiteTex: GPUTexture;
  readonly defaultWhiteView: GPUTextureView;
  defaultWhiteBg: GPUBindGroup;
  readonly overlayBindGroupLayout: GPUBindGroupLayout;
  readonly overlayPipelineLayout: GPUPipelineLayout;
  readonly overlayPipeline: GPURenderPipeline;
  readonly overlayUniformBuffer: GPUBuffer;
  vertexBuffer: GPUBuffer;
  vertexCapacityBytes: number;
  indexBuffer: GPUBuffer;
  indexCapacityBytes: number;
  scale: 1 | 2 | 3 | 4;
  baseWidth: number;
  baseHeight: number;
  targetWidth: number;
  targetHeight: number;
  opaqueColorTarget: GPUTexture;
  opaqueColorTargetView: GPUTextureView;
  opaqueResolveBg: GPUBindGroup;
  colorTarget: GPUTexture;
  colorTargetView: GPUTextureView;
  overlayBg: GPUBindGroup;
  depthTarget: GPUTexture;
  depthTargetView: GPUTextureView;
  oitHeadsBuffer: GPUBuffer;
  oitCounterBuffer: GPUBuffer;
  oitCounterResetBuffer: GPUBuffer;
  oitNodesBuffer: GPUBuffer;
  mvMaskBuffer: GPUBuffer;
  opaqueDepthBuffer: GPUBuffer;
  oitMaxNodes: number;
  oitBindGroup: GPUBindGroup;
  rttTextures: GPUTexture[];
  rttViews: GPUTextureView[];
  rttBindGroups: GPUBindGroup[];
  stagingReadbackBuf: GPUBuffer | null;
  stagingReadbackBytesPerRow: number;
  stagingReadbackInFlight: boolean;
}

const SATURN_SLOT0_INITIAL_SLOTS = 256;

interface SaturnGpu3dResources {
  readonly bindGroupLayout: GPUBindGroupLayout;
  readonly pipelineLayout: GPUPipelineLayout;
  readonly shaderModule: GPUShaderModule;
  readonly vertexBuffers: GPUVertexBufferLayout[];
  readonly pipelineCache: Map<string, GPURenderPipeline>;
  slot0Buffer: GPUBuffer;
  readonly slot0Stride: number;
  slot0CapacitySlots: number;
  readonly samplerNearest: GPUSampler;
  readonly samplerLinear: GPUSampler;
  readonly defaultWhiteTex: GPUTexture;
  readonly defaultWhiteView: GPUTextureView;
  defaultWhiteBg: GPUBindGroup;
  readonly overlayBindGroupLayout: GPUBindGroupLayout;
  readonly overlayPipelineLayout: GPUPipelineLayout;
  readonly overlayPipeline: GPURenderPipeline;
  readonly overlayUniformBuffer: GPUBuffer;
  vertexBuffer: GPUBuffer;
  vertexCapacityBytes: number;
  indexBuffer: GPUBuffer;
  indexCapacityBytes: number;
  scale: 1 | 2 | 3 | 4;
  baseWidth: number;
  baseHeight: number;
  targetWidth: number;
  targetHeight: number;
  colorTarget: GPUTexture;
  colorTargetView: GPUTextureView;
  overlayBg: GPUBindGroup;
  depthTarget: GPUTexture;
  depthTargetView: GPUTextureView;
  rttTextures: GPUTexture[];
  rttViews: GPUTextureView[];
  rttBindGroups: GPUBindGroup[];
  stagingReadbackBuf: GPUBuffer | null;
  stagingReadbackBytesPerRow: number;
  stagingReadbackInFlight: boolean;
}

export class WebGpuBackend implements RenderBackend {
  readonly kind = "webgpu" as const;

  private readonly canvas: HTMLCanvasElement | OffscreenCanvas;
  private readonly device: GPUDevice;
  private readonly context: GPUCanvasContext;
  private readonly format: GPUTextureFormat;
  private readonly bindGroupLayout: GPUBindGroupLayout;
  private readonly pipelineLayout: GPUPipelineLayout;
  private readonly uniformBuffer: GPUBuffer;
  private uniformBufferSecondary: GPUBuffer | null = null;
  private readonly uniformData = new ArrayBuffer(UNIFORM_BUFFER_BYTES);
  private readonly uniformF32 = new Float32Array(this.uniformData);
  private readonly uniformU32 = new Uint32Array(this.uniformData);
  private readonly uniformDataSecondary = new ArrayBuffer(UNIFORM_BUFFER_BYTES);
  private readonly uniformF32Secondary = new Float32Array(this.uniformDataSecondary);
  private readonly uniformU32Secondary = new Uint32Array(this.uniformDataSecondary);
  private readonly uniformDataOverlay = new ArrayBuffer(UNIFORM_BUFFER_BYTES);
  private readonly uniformF32Overlay = new Float32Array(this.uniformDataOverlay);
  private readonly uniformU32Overlay = new Uint32Array(this.uniformDataOverlay);
  private readonly linearSampler: GPUSampler;
  private readonly nearestSampler: GPUSampler;

  private builtInPipeline: GPURenderPipeline;
  private activePipeline: GPURenderPipeline;
  private activeBuiltIn: BuiltInShaderId = "nearest-integer";
  private activeParams: [number, number, number, number] = [0, 0, 0, 0];
  private customName: string | null = null;
  private calibration: CalibrationConfig = createDefaultCalibration();

  private readonly surfaceCache = new Map<string, CachedGpuSurface>();
  private activeSurface: CachedGpuSurface | null = null;
  private usingNearestSampler = true;

  // Lazy-initialized Hardware 3D SHADER_NDS_3D, SHADER_PSP_GU, SHADER_PSX_3D & SHADER_N64_RDP pipelines
  private gpu3d: Gpu3dResources | null = null;
  private psp3d: PspGpu3dResources | null = null;
  private psx3d: PsxGpu3dResources | null = null;
  private n64Rdp: N64Gpu3dResources | null = null;
  private dcPvr2: DcGpu3dResources | null = null;
  private saturnVdp1: SaturnGpu3dResources | null = null;
  private readonly tex3dCache = new TextureHashCache<CachedGpu3dTexture>(512, (entry) => {
    entry.texture.destroy();
  });
  private readonly pspTex3dCache = new TextureHashCache<CachedGpu3dTexture>(512, (entry) => {
    entry.texture.destroy();
  });
  private readonly psxTex3dCache = new TextureHashCache<CachedGpu3dTexture>(512, (entry) => {
    entry.texture.destroy();
  });
  private readonly n64Tex3dCache = new TextureHashCache<CachedGpu3dTexture>(512, (entry) => {
    entry.texture.destroy();
  });
  private readonly dcTex3dCache = new TextureHashCache<CachedGpu3dTexture>(512, (entry) => {
    entry.texture.destroy();
  });
  private readonly saturnTex3dCache = new TextureHashCache<CachedGpu3dTexture>(512, (entry) => {
    entry.texture.destroy();
  });
  private readonly rttReadback = new AsyncVirtualRttReadbackCache(VIRTUAL_RTT_POOL_SIZE + 1);
  private readonly slot0Scratch = new Uint8Array(NDS_3D_UNIFORM_SLOT0_BYTES);
  private readonly slot1Scratch = new Uint8Array(NDS_3D_UNIFORM_SLOT1_BYTES);
  private readonly pspSlot0Scratch = new Uint8Array(PSP_GU_UNIFORM_SLOT0_BYTES);
  private readonly psxSlot0Scratch = new Uint8Array(PSX_3D_UNIFORM_SLOT0_BYTES);
  private readonly n64Slot0Scratch = new Uint8Array(N64_RDP_UNIFORM_SLOT0_BYTES);
  private readonly dcSlot0Scratch = new Uint8Array(DC_PVR2_UNIFORM_SLOT0_BYTES);
  private readonly dcSlot1Scratch = new Uint8Array(DC_PVR2_UNIFORM_SLOT1_BYTES);
  private readonly saturnSlot0Scratch = new Uint8Array(SATURN_VDP1_UNIFORM_SLOT0_BYTES);
  private n64ViMode = 3; // bit0=VI AA/divot, bit1=VI gamma
  private pspCurrentGuFlags =
    PSP_GU_FLAG_BIT.TEX | PSP_GU_FLAG_BIT.DEPTH_TEST | PSP_GU_FLAG_BIT.ALPHA_BLEND;
  private pspCurrentBlendFixA: [number, number, number, number] = [
    0,
    0,
    0,
    PSP_DEFAULT_BLEND_PACKED,
  ];
  private pspCurrentBlendFixB: [number, number, number, number] = [0, 0, 0, 0];
  private uploadPadScratch = new Uint8Array(256);
  private active3dPipeline: ShaderPipelineId = ShaderPipelineId.Nds3D;
  private target3dDisplayId: 0 | 1 = 0;
  private hasActive3dFrame = false;
  private last3dMetrics: Gpu3dExecutionMetrics | null = null;

  private constructor(
    canvas: HTMLCanvasElement | OffscreenCanvas,
    device: GPUDevice,
    context: GPUCanvasContext,
    format: GPUTextureFormat,
  ) {
    this.canvas = canvas;
    this.device = device;
    this.context = context;
    this.format = format;

    this.context.configure({
      device: this.device,
      format: this.format,
      alphaMode: "opaque",
    });

    this.uniformBuffer = this.device.createBuffer({
      label: "wmul-uniforms",
      size: UNIFORM_BUFFER_BYTES,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });

    this.nearestSampler = this.device.createSampler({
      label: "wmul-nearest",
      magFilter: "nearest",
      minFilter: "nearest",
      addressModeU: "clamp-to-edge",
      addressModeV: "clamp-to-edge",
    });

    this.linearSampler = this.device.createSampler({
      label: "wmul-linear",
      magFilter: "linear",
      minFilter: "linear",
      addressModeU: "clamp-to-edge",
      addressModeV: "clamp-to-edge",
    });

    this.bindGroupLayout = this.device.createBindGroupLayout({
      label: "wmul-present-bgl",
      entries: [
        {
          binding: 0,
          visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT,
          buffer: { type: "uniform" },
        },
        {
          binding: 1,
          visibility: GPUShaderStage.FRAGMENT,
          sampler: { type: "filtering" },
        },
        {
          binding: 2,
          visibility: GPUShaderStage.FRAGMENT,
          texture: { sampleType: "float" },
        },
      ],
    });

    this.pipelineLayout = this.device.createPipelineLayout({
      label: "wmul-present-pl",
      bindGroupLayouts: [this.bindGroupLayout],
    });

    const module = this.device.createShaderModule({
      label: "wmul-present-2d",
      code: PRESENT_2D_WGSL,
    });

    this.builtInPipeline = this.device.createRenderPipeline({
      label: "wmul-present-builtin",
      layout: this.pipelineLayout,
      vertex: { module, entryPoint: "vs_main" },
      fragment: { module, entryPoint: "fs_main", targets: [{ format: this.format }] },
      primitive: { topology: "triangle-list" },
    });

    this.activePipeline = this.builtInPipeline;
    this.ensureSourceTexture(256, 240);
  }

  static async create(
    canvas: HTMLCanvasElement | OffscreenCanvas,
  ): Promise<WebGpuBackend | null> {
    const nav = (globalThis as { navigator?: Navigator | WorkerNavigator }).navigator;
    const gpu = nav?.gpu;
    if (!gpu) return null;

    const withTimeout = <T>(p: Promise<T>, ms: number): Promise<T | null> =>
      Promise.race([
        p,
        new Promise<null>((resolve) => setTimeout(() => resolve(null), ms)),
      ]);

    const adapter = await withTimeout(
      gpu.requestAdapter({ powerPreference: "high-performance" }),
      1200,
    );
    if (!adapter) return null;

    const device = await withTimeout(
      adapter.requestDevice({ label: "wasmulator-device" }),
      1200,
    );
    if (!device) return null;
    const ctx = canvas.getContext("webgpu") as unknown as GPUCanvasContext | null;
    if (!ctx) {
      device.destroy();
      return null;
    }
    const format = gpu.getPreferredCanvasFormat();
    return new WebGpuBackend(canvas, device, ctx, format);
  }

  get activeShaderName(): string {
    return this.customName ?? getBuiltInShaderMeta(this.activeBuiltIn).name;
  }

  resize(width: number, height: number): void {
    const w = Math.max(1, width | 0);
    const h = Math.max(1, height | 0);
    if (this.canvas.width !== w || this.canvas.height !== h) {
      this.canvas.width = w;
      this.canvas.height = h;
    }
  }

  setCalibration(config: CalibrationConfig): void {
    this.calibration = { ...config };
  }

  async setBuiltInShader(
    id: BuiltInShaderId,
    params?: readonly [number, number, number, number],
  ): Promise<ShaderApplyResult> {
    const meta = getBuiltInShaderMeta(id);
    this.activeBuiltIn = meta.id;
    this.customName = null;
    this.activePipeline = this.builtInPipeline;
    this.activeParams = params
      ? [params[0], params[1], params[2], params[3]]
      : [
          meta.defaultParams[0],
          meta.defaultParams[1],
          meta.defaultParams[2],
          meta.defaultParams[3],
        ];
    const wantNearest = meta.id === "nearest-integer" || meta.id === "lcd-dot-grid";
    this.usingNearestSampler = wantNearest;
    return {
      ok: true,
      activeShaderName: meta.name,
      fellBackToNearest: false,
    };
  }

  async setCustomShader(preset: CustomShaderPreset): Promise<ShaderApplyResult> {
    if (!preset.wgsl) {
      await this.setBuiltInShader("nearest-integer");
      return {
        ok: false,
        activeShaderName: "Nearest Integer",
        fellBackToNearest: true,
        warning: `Custom shader '${preset.name}' has no WGSL source for WebGPU; fell back to Nearest Integer.`,
      };
    }

    const code = buildCustomWgslSource(preset.wgsl);
    this.device.pushErrorScope("validation");
    try {
      const module = this.device.createShaderModule({
        label: `wmul-custom-${preset.name}`,
        code,
      });

      if (typeof module.getCompilationInfo === "function") {
        const info = await module.getCompilationInfo();
        const errors = info.messages.filter((m) => m.type === "error");
        if (errors.length > 0) {
          await this.device.popErrorScope();
          await this.setBuiltInShader("nearest-integer");
          const first = errors[0]!;
          return {
            ok: false,
            activeShaderName: "Nearest Integer",
            fellBackToNearest: true,
            warning: `Custom WGSL compile error in '${preset.name}' (line ${first.lineNum}): ${first.message}. Fell back to Nearest Integer.`,
          };
        }
      }

      const pipeline = this.device.createRenderPipeline({
        label: `wmul-custom-pl-${preset.name}`,
        layout: this.pipelineLayout,
        vertex: { module, entryPoint: "vs_main" },
        fragment: { module, entryPoint: "fs_main", targets: [{ format: this.format }] },
        primitive: { topology: "triangle-list" },
      });

      const validationErr = await this.device.popErrorScope();
      if (validationErr) {
        await this.setBuiltInShader("nearest-integer");
        return {
          ok: false,
          activeShaderName: "Nearest Integer",
          fellBackToNearest: true,
          warning: `Custom WGSL validation failed in '${preset.name}': ${validationErr.message}. Fell back to Nearest Integer.`,
        };
      }

      this.activePipeline = pipeline;
      this.customName = preset.name;
      this.activeParams = [...preset.params];
      this.usingNearestSampler = false;
      return {
        ok: true,
        activeShaderName: preset.name,
        fellBackToNearest: false,
      };
    } catch (err) {
      await this.device.popErrorScope().catch(() => null);
      await this.setBuiltInShader("nearest-integer");
      return {
        ok: false,
        activeShaderName: "Nearest Integer",
        fellBackToNearest: true,
        warning: `Custom shader '${preset.name}' failed (${err instanceof Error ? err.message : String(err)}); fell back to Nearest Integer.`,
      };
    }
  }

  present2D(surface: VideoSurfaceView, frameIndex: number): RenderFrameMetrics {
    const t0 = performance.now();
    const width = Math.max(1, surface.width | 0);
    const height = Math.max(1, surface.height | 0);
    const entry = this.ensureSourceTexture(width, height, "primary");

    const vp = computeDisplayViewport(
      this.canvas.width,
      this.canvas.height,
      width,
      height,
      this.calibration,
      surface.interlacedField,
    );

    const bytesPerRow = Math.max(width * 4, surface.strideBytes | 0);
    this.device.queue.writeTexture(
      { texture: entry.texture },
      surface.pixels as unknown as BufferSource,
      { bytesPerRow, rowsPerImage: height },
      [width, height],
    );

    this.packPresentUniforms(
      this.uniformF32,
      this.uniformU32,
      vp,
      width,
      height,
      frameIndex,
      surface.interlacedField,
    );
    this.device.queue.writeBuffer(this.uniformBuffer, 0, this.uniformData);

    const compositePsp3d =
      this.hasActive3dFrame &&
      this.active3dPipeline === ShaderPipelineId.PspGu &&
      this.psp3d !== null;
    const compositePsx3d =
      this.hasActive3dFrame &&
      this.active3dPipeline === ShaderPipelineId.Psx3d &&
      this.psx3d !== null;
    const compositeN64Rdp =
      this.hasActive3dFrame &&
      this.active3dPipeline === ShaderPipelineId.N64Rdp &&
      this.n64Rdp !== null;
    const compositeDcPvr2 =
      this.hasActive3dFrame &&
      this.active3dPipeline === ShaderPipelineId.DcPvr2 &&
      this.dcPvr2 !== null;
    const compositeSaturnVdp1 =
      this.hasActive3dFrame &&
      this.active3dPipeline === ShaderPipelineId.SaturnVdp1 &&
      this.saturnVdp1 !== null;
    if (compositePsp3d && this.psp3d) {
      this.packPresentUniforms(
        this.uniformF32Overlay,
        this.uniformU32Overlay,
        vp,
        this.psp3d.targetWidth,
        this.psp3d.targetHeight,
        frameIndex,
        "progressive",
      );
      this.device.queue.writeBuffer(this.psp3d.overlayUniformBuffer, 0, this.uniformDataOverlay);
    } else if (compositePsx3d && this.psx3d) {
      this.packPresentUniforms(
        this.uniformF32Overlay,
        this.uniformU32Overlay,
        vp,
        this.psx3d.targetWidth,
        this.psx3d.targetHeight,
        frameIndex,
        surface.interlacedField,
      );
      this.device.queue.writeBuffer(this.psx3d.overlayUniformBuffer, 0, this.uniformDataOverlay);
    } else if (compositeN64Rdp && this.n64Rdp) {
      this.packPresentUniforms(
        this.uniformF32Overlay,
        this.uniformU32Overlay,
        vp,
        this.n64Rdp.targetWidth,
        this.n64Rdp.targetHeight,
        frameIndex,
        surface.interlacedField,
      );
      this.uniformU32Overlay[13] = this.n64ViMode >>> 0;
      this.device.queue.writeBuffer(this.n64Rdp.overlayUniformBuffer, 0, this.uniformDataOverlay);
    } else if (compositeDcPvr2 && this.dcPvr2) {
      this.packPresentUniforms(
        this.uniformF32Overlay,
        this.uniformU32Overlay,
        vp,
        this.dcPvr2.targetWidth,
        this.dcPvr2.targetHeight,
        frameIndex,
        surface.interlacedField,
      );
      this.device.queue.writeBuffer(this.dcPvr2.overlayUniformBuffer, 0, this.uniformDataOverlay);
    } else if (compositeSaturnVdp1 && this.saturnVdp1) {
      this.packPresentUniforms(
        this.uniformF32Overlay,
        this.uniformU32Overlay,
        vp,
        this.saturnVdp1.targetWidth,
        this.saturnVdp1.targetHeight,
        frameIndex,
        surface.interlacedField,
      );
      this.device.queue.writeBuffer(
        this.saturnVdp1.overlayUniformBuffer,
        0,
        this.uniformDataOverlay,
      );
    }

    const encoder = this.device.createCommandEncoder({ label: "wmul-frame" });
    const pass = encoder.beginRenderPass({
      colorAttachments: [
        {
          view: this.context.getCurrentTexture().createView(),
          clearValue: { r: 0.03, g: 0.04, b: 0.06, a: 1.0 },
          loadOp: "clear",
          storeOp: "store",
        },
      ],
    });

    pass.setPipeline(this.activePipeline);
    pass.setBindGroup(0, this.usingNearestSampler ? entry.bgNearest : entry.bgLinear);
    pass.setViewport(vp.x, vp.y, vp.width, vp.height, 0, 1);
    pass.draw(3, 1, 0, 0);

    // Composite 1x-4x SHADER_PSP_GU 3D output cleanly onto the 480x272 (16:9) display viewport
    if (compositePsp3d && this.psp3d) {
      pass.setPipeline(this.psp3d.overlayPipeline);
      pass.setBindGroup(0, this.psp3d.overlayBg);
      pass.setViewport(vp.x, vp.y, vp.width, vp.height, 0, 1);
      pass.draw(3, 1, 0, 0);
    } else if (compositePsx3d && this.psx3d) {
      // Present 1x-4x SHADER_PSX_3D framebuffer onto the 4:3 display viewport
      pass.setPipeline(this.psx3d.overlayPipeline);
      pass.setBindGroup(0, this.psx3d.overlayBg);
      pass.setViewport(vp.x, vp.y, vp.width, vp.height, 0, 1);
      pass.draw(3, 1, 0, 0);
    } else if (compositeN64Rdp && this.n64Rdp) {
      // Present 1x-4x SHADER_N64_RDP (Compute LLE or HLE) target with optional VI AA/divot/gamma
      pass.setPipeline(this.n64Rdp.overlayPipeline);
      pass.setBindGroup(0, this.n64Rdp.overlayBg);
      pass.setViewport(vp.x, vp.y, vp.width, vp.height, 0, 1);
      pass.draw(3, 1, 0, 0);
    } else if (compositeDcPvr2 && this.dcPvr2) {
      // Present 1x-4x SHADER_DC_PVR2 (OIT + Modifier Volume resolved) target onto 4:3 / 16:9 viewport
      pass.setPipeline(this.dcPvr2.overlayPipeline);
      pass.setBindGroup(0, this.dcPvr2.overlayBg);
      pass.setViewport(vp.x, vp.y, vp.width, vp.height, 0, 1);
      pass.draw(3, 1, 0, 0);
    } else if (compositeSaturnVdp1 && this.saturnVdp1) {
      // Present 1x-4x SHADER_SATURN_VDP1 (VDP1 Virtual RTT + VDP2 composited) target onto 4:3 viewport
      pass.setPipeline(this.saturnVdp1.overlayPipeline);
      pass.setBindGroup(0, this.saturnVdp1.overlayBg);
      pass.setViewport(vp.x, vp.y, vp.width, vp.height, 0, 1);
      pass.draw(3, 1, 0, 0);
    }

    pass.end();

    this.device.queue.submit([encoder.finish()]);
    this.hasActive3dFrame = false;

    return {
      gpuMs: performance.now() - t0,
      backend: "webgpu",
      viewportWidth: vp.width,
      viewportHeight: vp.height,
      sourceWidth: width,
      sourceHeight: height,
      interlacedField: surface.interlacedField,
    };
  }

  /**
   * Presents dual displays (Display 0 Primary + Display 1 Secondary — either a touch screen such
   * as NDS `256x192` or a non-touch auxiliary LCD panel such as Dreamcast VMU `48x32`) using the
   * configured layout (`stacked`, `side-by-side`, or `hybrid`), optional physical hinge gap (px),
   * LCD gamma/color correction, and optional GPU-composited `1x-4x` Hardware 3D output on Display 0
   * or Display 1 (selected by `BeginPass.render_target_id`, e.g. NDS `POWCNT1` bit 15).
   */
  presentDual2D(
    top: VideoSurfaceView,
    bottom: VideoSurfaceView,
    frameIndex: number,
  ): RenderFrameMetrics {
    const t0 = performance.now();
    const topW = Math.max(1, top.width | 0);
    const topH = Math.max(1, top.height | 0);
    const botW = Math.max(1, bottom.width | 0);
    const botH = Math.max(1, bottom.height | 0);

    const dual = computeDualScreenLayout(
      this.canvas.width,
      this.canvas.height,
      this.calibration,
      topW,
      topH,
      botW,
      botH,
    );

    const topEntry = this.ensureSourceTexture(topW, topH, "primary");
    const botEntry = this.ensureSourceTexture(botW, botH, "secondary");

    this.device.queue.writeTexture(
      { texture: topEntry.texture },
      top.pixels as unknown as BufferSource,
      { bytesPerRow: Math.max(topW * 4, top.strideBytes | 0), rowsPerImage: topH },
      [topW, topH],
    );
    this.device.queue.writeTexture(
      { texture: botEntry.texture },
      bottom.pixels as unknown as BufferSource,
      { bytesPerRow: Math.max(botW * 4, bottom.strideBytes | 0), rowsPerImage: botH },
      [botW, botH],
    );

    this.packPresentUniforms(
      this.uniformF32,
      this.uniformU32,
      dual.top,
      topW,
      topH,
      frameIndex,
      top.interlacedField,
    );
    this.device.queue.writeBuffer(this.uniformBuffer, 0, this.uniformData);

    const secondaryUniformBuf = this.ensureSecondaryUniformBuffer();
    this.packPresentUniforms(
      this.uniformF32Secondary,
      this.uniformU32Secondary,
      dual.bottom,
      botW,
      botH,
      frameIndex,
      bottom.interlacedField,
    );
    this.device.queue.writeBuffer(secondaryUniformBuf, 0, this.uniformDataSecondary);

    const overlayViewport = this.target3dDisplayId === 1 ? dual.bottom : dual.top;
    if (this.hasActive3dFrame && this.gpu3d) {
      this.packPresentUniforms(
        this.uniformF32Overlay,
        this.uniformU32Overlay,
        overlayViewport,
        this.gpu3d.targetWidth,
        this.gpu3d.targetHeight,
        frameIndex,
        "progressive",
      );
      this.device.queue.writeBuffer(this.gpu3d.overlayUniformBuffer, 0, this.uniformDataOverlay);
    }

    const encoder = this.device.createCommandEncoder({ label: "wmul-dual-frame" });
    const pass = encoder.beginRenderPass({
      colorAttachments: [
        {
          view: this.context.getCurrentTexture().createView(),
          clearValue: { r: 0.03, g: 0.04, b: 0.06, a: 1.0 },
          loadOp: "clear",
          storeOp: "store",
        },
      ],
    });

    // Display 0 (Top Screen)
    pass.setPipeline(this.activePipeline);
    pass.setBindGroup(0, this.usingNearestSampler ? topEntry.bgNearest : topEntry.bgLinear);
    pass.setViewport(dual.top.x, dual.top.y, dual.top.width, dual.top.height, 0, 1);
    pass.draw(3, 1, 0, 0);

    // Composite high-resolution 1x-4x Hardware 3D output over Display 0 when target3dDisplayId === 0
    if (this.hasActive3dFrame && this.gpu3d && this.target3dDisplayId === 0) {
      pass.setPipeline(this.gpu3d.overlayPipeline);
      pass.setBindGroup(0, this.getOverlayBindGroup(this.gpu3d, topEntry.view));
      pass.setViewport(dual.top.x, dual.top.y, dual.top.width, dual.top.height, 0, 1);
      pass.draw(3, 1, 0, 0);
    }

    // Display 1 (Bottom Touch Screen)
    pass.setPipeline(this.activePipeline);
    pass.setBindGroup(0, this.usingNearestSampler ? botEntry.bgNearest : botEntry.bgLinear);
    pass.setViewport(dual.bottom.x, dual.bottom.y, dual.bottom.width, dual.bottom.height, 0, 1);
    pass.draw(3, 1, 0, 0);

    // Composite high-resolution 1x-4x Hardware 3D output over Display 1 when target3dDisplayId === 1
    // (e.g. NDS POWCNT1 bit 15 = 0 placing Engine A + 3D BG0 on the Bottom Touch Screen)
    if (this.hasActive3dFrame && this.gpu3d && this.target3dDisplayId === 1) {
      pass.setPipeline(this.gpu3d.overlayPipeline);
      pass.setBindGroup(0, this.getOverlayBindGroup(this.gpu3d, botEntry.view));
      pass.setViewport(dual.bottom.x, dual.bottom.y, dual.bottom.width, dual.bottom.height, 0, 1);
      pass.draw(3, 1, 0, 0);
    }

    pass.end();
    this.device.queue.submit([encoder.finish()]);
    this.hasActive3dFrame = false;

    const totalW = Math.max(dual.top.x + dual.top.width, dual.bottom.x + dual.bottom.width) -
      Math.min(dual.top.x, dual.bottom.x);
    const totalH = Math.max(dual.top.y + dual.top.height, dual.bottom.y + dual.bottom.height) -
      Math.min(dual.top.y, dual.bottom.y);

    return {
      gpuMs: performance.now() - t0,
      backend: "webgpu",
      viewportWidth: totalW,
      viewportHeight: totalH,
      sourceWidth: topW,
      sourceHeight: topH + botH,
      interlacedField: "progressive",
    };
  }

  /**
   * Executes a locked `WGP1` v1 `GpuCommandBuffer` stream through the dedicated `SHADER_NDS_3D`
   * WebGPU pipeline at `1x-4x` internal resolution with 64-bit TextureHashCache deduplication,
   * GPU->GPU Virtual RTT pool (`rtt_id 0..3`), and non-blocking async 1-frame readback scheduling.
   */
  executeGpuCommands(
    cmdBytes: Uint8Array,
    internalScale: 1 | 2 | 3 | 4 = 1,
    frameIndex = 0,
  ): Gpu3dExecutionMetrics {
    const t0 = performance.now();
    const scale = (Math.max(1, Math.min(4, internalScale | 0)) as 1 | 2 | 3 | 4);
    this.hasActive3dFrame = false;

    if (
      cmdBytes.byteLength <= WGP1_HEADER_BYTES ||
      !isValidWgp1Header(cmdBytes) ||
      new DataView(cmdBytes.buffer, cmdBytes.byteOffset, WGP1_HEADER_BYTES).getUint32(8, true) === 0
    ) {
      const isPsp = this.active3dPipeline === ShaderPipelineId.PspGu;
      const isPsx = this.active3dPipeline === ShaderPipelineId.Psx3d;
      const isN64 = this.active3dPipeline === ShaderPipelineId.N64Rdp;
      const isDc = this.active3dPipeline === ShaderPipelineId.DcPvr2;
      const isSaturn = this.active3dPipeline === ShaderPipelineId.SaturnVdp1;
      const baseW = isSaturn
        ? (this.saturnVdp1?.baseWidth ?? SATURN_VDP1_BASE_WIDTH)
        : isDc
          ? (this.dcPvr2?.baseWidth ?? DC_PVR2_BASE_WIDTH)
          : isN64
            ? (this.n64Rdp?.baseWidth ?? N64_RDP_BASE_WIDTH)
            : isPsx
              ? (this.psx3d?.baseWidth ?? PSX_3D_BASE_WIDTH)
              : isPsp
                ? PSP_GU_BASE_WIDTH
                : NDS_3D_BASE_WIDTH;
      const baseH = isSaturn
        ? (this.saturnVdp1?.baseHeight ?? SATURN_VDP1_BASE_HEIGHT)
        : isDc
          ? (this.dcPvr2?.baseHeight ?? DC_PVR2_BASE_HEIGHT)
          : isN64
            ? (this.n64Rdp?.baseHeight ?? N64_RDP_BASE_HEIGHT)
            : isPsx
              ? (this.psx3d?.baseHeight ?? PSX_3D_BASE_HEIGHT)
              : isPsp
                ? PSP_GU_BASE_HEIGHT
                : NDS_3D_BASE_HEIGHT;
      const metrics: Gpu3dExecutionMetrics = {
        backend: "webgpu",
        internalScale: scale,
        targetWidth: baseW * scale,
        targetHeight: baseH * scale,
        commandCount: 0,
        passCount: 0,
        drawCalls: 0,
        trianglesSubmitted: 0,
        texturesUploaded: 0,
        textureCacheHits: 0,
        textureCacheSize: isSaturn
          ? this.saturnTex3dCache.size
          : isDc
            ? this.dcTex3dCache.size
            : isN64
              ? this.n64Tex3dCache.size
              : isPsx
                ? this.psxTex3dCache.size
                : isPsp
                  ? this.pspTex3dCache.size
                  : this.tex3dCache.size,
        rttCaptures: 0,
        rttBinds: 0,
        gpuMs: performance.now() - t0,
      };
      this.last3dMetrics = metrics;
      return metrics;
    }

    const detectedPipeline = detectGpuStreamPipeline(cmdBytes);
    if (detectedPipeline === ShaderPipelineId.PspGu) {
      return this.executePspGuCommands(cmdBytes, scale, frameIndex, t0);
    }
    if (detectedPipeline === ShaderPipelineId.Psx3d) {
      return this.executePsx3dCommands(cmdBytes, scale, frameIndex, t0);
    }
    if (detectedPipeline === ShaderPipelineId.N64Rdp) {
      return this.executeN64RdpCommands(cmdBytes, scale, frameIndex, t0);
    }
    if (detectedPipeline === ShaderPipelineId.DcPvr2) {
      return this.executeDcPvr2Commands(cmdBytes, scale, frameIndex, t0);
    }
    if (detectedPipeline === ShaderPipelineId.SaturnVdp1) {
      return this.executeSaturnVdp1Commands(cmdBytes, scale, frameIndex, t0);
    }

    this.active3dPipeline = ShaderPipelineId.Nds3D;
    const res = this.ensure3dResources(scale);

    let commandCount = 0;
    let passCount = 0;
    let drawCalls = 0;
    let trianglesSubmitted = 0;
    let texturesUploaded = 0;
    let textureCacheHits = 0;
    let rttCaptures = 0;
    let rttBinds = 0;

    let activeBindGroup: GPUBindGroup = res.defaultWhiteBg;
    let activeIndexFormat: "uint16" | "uint32" = "uint16";
    let pendingReadback: { rttIdx: number; staging: GPUBuffer; bpr: number; w: number; h: number } | null = null;
    const passRef: { current: GPURenderPassEncoder | null } = { current: null };
    const encoder = this.device.createCommandEncoder({ label: "wmul-nds-3d" });

    const closePassIfOpen = (): void => {
      if (passRef.current) {
        passRef.current.end();
        passRef.current = null;
      }
    };

    const ensurePassOpen = (
      clearFlags = 0,
      clearRgba = 0,
      clearDepth = 1.0,
    ): GPURenderPassEncoder => {
      if (passRef.current) return passRef.current;
      const [r, g, b, a] = unpackRgba32ToFloat4(clearRgba);
      const pass = encoder.beginRenderPass({
        colorAttachments: [
          {
            view: res.colorTargetView,
            clearValue: { r, g, b, a },
            loadOp: (clearFlags & 1) !== 0 ? "clear" : "load",
            storeOp: "store",
          },
        ],
        depthStencilAttachment: {
          view: res.depthTargetView,
          depthClearValue: clearDepth,
          depthLoadOp: (clearFlags & 2) !== 0 ? "clear" : "load",
          depthStoreOp: "store",
        },
      });
      pass.setPipeline(res.pipelineTriList);
      pass.setBindGroup(0, activeBindGroup);
      pass.setVertexBuffer?.(0, res.vertexBuffer);
      pass.setViewport(0, 0, res.targetWidth, res.targetHeight, 0, 1);
      passRef.current = pass;
      return pass;
    };

    for (const cmd of iterateGpuCommands(cmdBytes)) {
      commandCount++;
      switch (cmd.opcode) {
        case GpuCommandOpcode.BeginPass: {
          closePassIfOpen();
          passCount++;
          this.target3dDisplayId = (cmd.renderTargetId & 1) as 0 | 1;
          this.hasActive3dFrame = true;
          ensurePassOpen(cmd.clearFlags, cmd.clearRgba, cmd.clearDepth);
          break;
        }
        case GpuCommandOpcode.EndPass: {
          closePassIfOpen();
          break;
        }
        case GpuCommandOpcode.BindPipeline: {
          if (passRef.current) {
            passRef.current.setPipeline(res.pipelineTriList);
          }
          break;
        }
        case GpuCommandOpcode.SetViewport: {
          const pass = ensurePassOpen();
          pass.setViewport(
            cmd.x * scale,
            cmd.y * scale,
            Math.max(1, cmd.width * scale),
            Math.max(1, cmd.height * scale),
            cmd.minDepth,
            cmd.maxDepth,
          );
          break;
        }
        case GpuCommandOpcode.SetScissor: {
          const pass = ensurePassOpen();
          const sx = Math.max(0, Math.min(res.targetWidth, cmd.x * scale));
          const sy = Math.max(0, Math.min(res.targetHeight, cmd.y * scale));
          const sw = Math.max(0, Math.min(res.targetWidth - sx, cmd.width * scale));
          const sh = Math.max(0, Math.min(res.targetHeight - sy, cmd.height * scale));
          pass.setScissorRect?.(sx, sy, sw, sh);
          break;
        }
        case GpuCommandOpcode.UploadTexture: {
          const cached = this.tex3dCache.get(cmd.contentHash);
          if (cached) {
            textureCacheHits++;
          } else {
            texturesUploaded++;
            const tw = Math.max(1, cmd.width);
            const th = Math.max(1, cmd.height);
            const texture = this.device.createTexture({
              label: `wmul-nds-tex-${tw}x${th}`,
              size: [tw, th],
              format: "rgba8unorm",
              usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
            });
            this.device.queue.writeTexture(
              { texture },
              cmd.data as unknown as BufferSource,
              { bytesPerRow: tw * 4, rowsPerImage: th },
              [tw, th],
            );
            const view = texture.createView();
            const sampler = this.get3dSampler(res, cmd.texFlags);
            const bindGroup = this.device.createBindGroup({
              label: "wmul-nds-3d-tex-bg",
              layout: res.bindGroupLayout,
              entries: [
                { binding: 0, resource: { buffer: res.slot0Buffer } },
                { binding: 1, resource: { buffer: res.slot1Buffer } },
                { binding: 2, resource: sampler },
                { binding: 3, resource: view },
              ],
            });
            this.tex3dCache.set(cmd.contentHash, {
              width: tw,
              height: th,
              texFlags: cmd.texFlags,
              texture,
              view,
              bindGroup,
            });
          }
          break;
        }
        case GpuCommandOpcode.BindTexture: {
          const entry = this.tex3dCache.get(cmd.contentHash);
          activeBindGroup = entry ? entry.bindGroup : res.defaultWhiteBg;
          if (passRef.current) {
            passRef.current.setBindGroup(0, activeBindGroup);
          }
          break;
        }
        case GpuCommandOpcode.SetUniforms: {
          if (cmd.slot === 0 && cmd.data.byteLength >= NDS_3D_UNIFORM_SLOT0_BYTES) {
            this.slot0Scratch.set(cmd.data.subarray(0, NDS_3D_UNIFORM_SLOT0_BYTES));
            // Enforce active internalScale in Uniform Slot 0 (offset 12)
            new DataView(this.slot0Scratch.buffer).setUint32(12, scale, true);
            this.device.queue.writeBuffer(res.slot0Buffer, 0, this.slot0Scratch);
          } else if (cmd.slot === 1 && cmd.data.byteLength >= NDS_3D_UNIFORM_SLOT1_BYTES) {
            this.slot1Scratch.set(cmd.data.subarray(0, NDS_3D_UNIFORM_SLOT1_BYTES));
            this.device.queue.writeBuffer(res.slot1Buffer, 0, this.slot1Scratch);
          }
          break;
        }
        case GpuCommandOpcode.UploadVertices: {
          const alignedLen = Math.max(4, (cmd.data.byteLength + 3) & ~3);
          if (alignedLen > res.vertexCapacityBytes) {
            res.vertexBuffer.destroy();
            res.vertexCapacityBytes = Math.max(alignedLen, res.vertexCapacityBytes * 2);
            res.vertexBuffer = this.device.createBuffer({
              label: "wmul-nds-3d-vbo",
              size: res.vertexCapacityBytes,
              usage: (GPUBufferUsage.VERTEX ?? 0x20) | GPUBufferUsage.COPY_DST,
            });
          }
          if (cmd.data.byteLength > 0) {
            this.writeBufferAligned4(res.vertexBuffer, cmd.data);
          }
          if (passRef.current) {
            passRef.current.setVertexBuffer?.(0, res.vertexBuffer);
          }
          break;
        }
        case GpuCommandOpcode.UploadIndices: {
          activeIndexFormat = cmd.indexFormat === GpuIndexFormat.Uint32 ? "uint32" : "uint16";
          const alignedLen = Math.max(4, (cmd.data.byteLength + 3) & ~3);
          if (alignedLen > res.indexCapacityBytes) {
            res.indexBuffer.destroy();
            res.indexCapacityBytes = Math.max(alignedLen, res.indexCapacityBytes * 2);
            res.indexBuffer = this.device.createBuffer({
              label: "wmul-nds-3d-ibo",
              size: res.indexCapacityBytes,
              usage: (GPUBufferUsage.INDEX ?? 0x10) | GPUBufferUsage.COPY_DST,
            });
          }
          if (cmd.data.byteLength > 0) {
            this.writeBufferAligned4(res.indexBuffer, cmd.data);
          }
          if (passRef.current) {
            passRef.current.setIndexBuffer?.(res.indexBuffer, activeIndexFormat);
          }
          break;
        }
        case GpuCommandOpcode.DrawArrays: {
          const pass = ensurePassOpen();
          pass.setPipeline(
            cmd.topology === GpuPrimitiveTopology.TriangleStrip
              ? res.pipelineTriStrip
              : res.pipelineTriList,
          );
          pass.setBindGroup(0, activeBindGroup);
          pass.setVertexBuffer?.(0, res.vertexBuffer);
          pass.draw(cmd.vertexCount, 1, cmd.firstVertex, 0);
          drawCalls++;
          trianglesSubmitted += countSubmittedTriangles(cmd.topology, cmd.vertexCount);
          break;
        }
        case GpuCommandOpcode.DrawIndexed: {
          const pass = ensurePassOpen();
          pass.setPipeline(
            cmd.topology === GpuPrimitiveTopology.TriangleStrip
              ? res.pipelineTriStrip
              : res.pipelineTriList,
          );
          pass.setBindGroup(0, activeBindGroup);
          pass.setVertexBuffer?.(0, res.vertexBuffer);
          pass.setIndexBuffer?.(res.indexBuffer, activeIndexFormat);
          pass.drawIndexed?.(cmd.indexCount, 1, cmd.firstIndex, cmd.baseVertex, 0);
          drawCalls++;
          trianglesSubmitted += countSubmittedTriangles(cmd.topology, cmd.indexCount);
          break;
        }
        case GpuCommandOpcode.BindVirtualRtt: {
          const rttIdx = cmd.rttId & 3;
          rttBinds++;
          activeBindGroup = res.rttBindGroups[rttIdx] ?? res.defaultWhiteBg;
          if (passRef.current) {
            passRef.current.setBindGroup(0, activeBindGroup);
          }
          break;
        }
        case GpuCommandOpcode.CaptureVirtualRtt: {
          // GPU->GPU Virtual RTT copy (zero CPU readback stall!)
          closePassIfOpen();
          const rttIdx = cmd.rttId & 3;
          rttCaptures++;
          const dstTex = res.rttTextures[rttIdx];
          if (dstTex) {
            encoder.copyTextureToTexture?.(
              { texture: res.colorTarget },
              { texture: dstTex },
              [res.targetWidth, res.targetHeight],
            );
            // Bit 8 (CAPTURE_RTT_FLAG.ASYNC_CPU_READBACK) opts into non-blocking 1-frame async
            // readback; bits 0..2 carry NDS DISPCAPCNT metadata and stay 100% GPU->GPU.
            // Guard shared stagingReadbackBuf so we never copy into a mapped/in-flight buffer.
            if (
              (cmd.flags & CAPTURE_RTT_FLAG.ASYNC_CPU_READBACK) !== 0 &&
              !res.stagingReadbackInFlight &&
              res.stagingReadbackBuf &&
              encoder.copyTextureToBuffer
            ) {
              res.stagingReadbackInFlight = true;
              const staging = res.stagingReadbackBuf;
              const bpr = res.stagingReadbackBytesPerRow;
              encoder.copyTextureToBuffer(
                { texture: dstTex },
                { buffer: staging, bytesPerRow: bpr, rowsPerImage: res.targetHeight },
                [res.targetWidth, res.targetHeight],
              );
              pendingReadback = {
                rttIdx,
                staging,
                bpr,
                w: res.targetWidth,
                h: res.targetHeight,
              };
            }
          }
          break;
        }
        default:
          break;
      }
    }

    closePassIfOpen();
    this.device.queue.submit([encoder.finish()]);
    if (pendingReadback) {
      const rb = pendingReadback;
      this.rttReadback.scheduleReadback(rb.rttIdx, frameIndex, scale, rb.w, rb.h, async () => {
        try {
          if (
            this.gpu3d?.stagingReadbackBuf !== rb.staging ||
            !rb.staging.mapAsync ||
            !rb.staging.getMappedRange ||
            !rb.staging.unmap
          ) {
            return null;
          }
          const mapReadMode = typeof GPUMapMode !== "undefined" ? GPUMapMode.READ : 1;
          await rb.staging.mapAsync(mapReadMode);
          if (this.gpu3d?.stagingReadbackBuf !== rb.staging) {
            return null;
          }
          try {
            const mapped = new Uint8Array(rb.staging.getMappedRange());
            const tight = new Uint8Array(rb.w * rb.h * 4);
            const rowBytes = rb.w * 4;
            for (let y = 0; y < rb.h; y++) {
              tight.set(mapped.subarray(y * rb.bpr, y * rb.bpr + rowBytes), y * rowBytes);
            }
            return tight;
          } finally {
            rb.staging.unmap();
          }
        } finally {
          if (this.gpu3d && this.gpu3d.stagingReadbackBuf === rb.staging) {
            this.gpu3d.stagingReadbackInFlight = false;
          }
        }
      });
    }

    const metrics: Gpu3dExecutionMetrics = {
      backend: "webgpu",
      internalScale: scale,
      targetWidth: res.targetWidth,
      targetHeight: res.targetHeight,
      commandCount,
      passCount,
      drawCalls,
      trianglesSubmitted,
      texturesUploaded,
      textureCacheHits,
      textureCacheSize: this.tex3dCache.size,
      rttCaptures,
      rttBinds,
      gpuMs: performance.now() - t0,
    };
    this.last3dMetrics = metrics;
    return metrics;
  }

  getVirtualRttReadback(rttId: number): Uint8Array | null {
    return this.rttReadback.getCachedPixels(rttId);
  }

  getLastGpu3dMetrics(): Gpu3dExecutionMetrics | null {
    return this.last3dMetrics;
  }

  dispose(): void {
    for (const entry of this.surfaceCache.values()) {
      entry.texture.destroy();
    }
    this.surfaceCache.clear();
    this.activeSurface = null;
    this.hasActive3dFrame = false;
    this.target3dDisplayId = 0;
    this.dispose3dResources();
    this.disposePsp3dResources();
    this.disposePsx3dResources();
    this.disposeN64RdpResources();
    this.disposeDcPvr2Resources();
    this.disposeSaturnVdp1Resources();
    this.tex3dCache.clear();
    this.pspTex3dCache.clear();
    this.psxTex3dCache.clear();
    this.n64Tex3dCache.clear();
    this.dcTex3dCache.clear();
    this.saturnTex3dCache.clear();
    this.rttReadback.clear();
    this.uniformBuffer.destroy();
    this.uniformBufferSecondary?.destroy();
    this.uniformBufferSecondary = null;
    this.device.destroy();
  }

  private packPresentUniforms(
    f32: Float32Array,
    u32: Uint32Array,
    vp: ViewportRect,
    width: number,
    height: number,
    frameIndex: number,
    interlacedField: VideoSurfaceView["interlacedField"],
  ): void {
    f32[0] = vp.width;
    f32[1] = vp.height;
    f32[2] = width;
    f32[3] = height;
    f32[4] = this.activeParams[0];
    f32[5] = this.activeParams[1];
    f32[6] = this.activeParams[2];
    f32[7] = this.activeParams[3];
    f32[8] = vp.uvMinX;
    f32[9] = vp.uvMinY;
    f32[10] = vp.uvMaxX;
    f32[11] = vp.uvMaxY;
    u32[12] = frameIndex >>> 0;
    u32[13] = getBuiltInShaderMeta(this.activeBuiltIn).modeIndex >>> 0;
    u32[14] = this.calibration.lcdColorCorrection ? 1 : 0;
    u32[15] = interlacedField === "even" ? 1 : interlacedField === "odd" ? 2 : 0;
  }

  private ensureSecondaryUniformBuffer(): GPUBuffer {
    if (!this.uniformBufferSecondary) {
      this.uniformBufferSecondary = this.device.createBuffer({
        label: "wmul-uniforms-secondary",
        size: UNIFORM_BUFFER_BYTES,
        usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
      });
    }
    return this.uniformBufferSecondary;
  }

  private ensureSourceTexture(
    width: number,
    height: number,
    slot: "primary" | "secondary" = "primary",
  ): CachedGpuSurface {
    const key = slot === "primary" ? `${width}x${height}` : `d1-${width}x${height}`;
    if (
      slot === "primary" &&
      this.activeSurface &&
      this.activeSurface.key === key
    ) {
      return this.activeSurface;
    }

    const cached = this.surfaceCache.get(key);
    if (cached) {
      this.surfaceCache.delete(key);
      this.surfaceCache.set(key, cached);
      if (slot === "primary") {
        this.activeSurface = cached;
      }
      return cached;
    }

    const uniformBuf =
      slot === "primary" ? this.uniformBuffer : this.ensureSecondaryUniformBuffer();
    const texture = this.device.createTexture({
      label: `wmul-src-rgba-${key}`,
      size: [width, height],
      format: "rgba8unorm",
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
    });
    const view = texture.createView();
    const bgNearest = this.device.createBindGroup({
      label: `wmul-present-bg-nearest-${key}`,
      layout: this.bindGroupLayout,
      entries: [
        { binding: 0, resource: { buffer: uniformBuf } },
        { binding: 1, resource: this.nearestSampler },
        { binding: 2, resource: view },
      ],
    });
    const bgLinear = this.device.createBindGroup({
      label: `wmul-present-bg-linear-${key}`,
      layout: this.bindGroupLayout,
      entries: [
        { binding: 0, resource: { buffer: uniformBuf } },
        { binding: 1, resource: this.linearSampler },
        { binding: 2, resource: view },
      ],
    });

    const entry: CachedGpuSurface = { key, width, height, texture, view, bgNearest, bgLinear };
    this.surfaceCache.set(key, entry);

    while (this.surfaceCache.size > MAX_CACHED_SURFACES) {
      const oldestKey = this.surfaceCache.keys().next().value;
      if (!oldestKey || oldestKey === key) break;
      const oldest = this.surfaceCache.get(oldestKey);
      this.surfaceCache.delete(oldestKey);
      oldest?.texture.destroy();
    }

    if (slot === "primary") {
      this.activeSurface = entry;
    }
    return entry;
  }

  private ensure3dResources(scale: 1 | 2 | 3 | 4): Gpu3dResources {
    const targetWidth = NDS_3D_BASE_WIDTH * scale;
    const targetHeight = NDS_3D_BASE_HEIGHT * scale;

    if (this.gpu3d && this.gpu3d.scale === scale) {
      return this.gpu3d;
    }

    if (this.gpu3d) {
      this.rebuild3dTargets(this.gpu3d, scale, targetWidth, targetHeight);
      return this.gpu3d;
    }

    const bindGroupLayout = this.device.createBindGroupLayout({
      label: "wmul-nds-3d-bgl",
      entries: [
        {
          binding: 0,
          visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT,
          buffer: { type: "uniform" },
        },
        {
          binding: 1,
          visibility: GPUShaderStage.FRAGMENT,
          buffer: { type: "uniform" },
        },
        {
          binding: 2,
          visibility: GPUShaderStage.FRAGMENT,
          sampler: { type: "filtering" },
        },
        {
          binding: 3,
          visibility: GPUShaderStage.FRAGMENT,
          texture: { sampleType: "float" },
        },
      ],
    });

    const pipelineLayout = this.device.createPipelineLayout({
      label: "wmul-nds-3d-pl",
      bindGroupLayouts: [bindGroupLayout],
    });

    const module = this.device.createShaderModule({
      label: "wmul-shader-nds-3d",
      code: NDS_3D_WGSL,
    });

    const vertexBuffers: GPUVertexBufferLayout[] = [
      {
        arrayStride: NDS_3D_VERTEX_STRIDE_BYTES,
        stepMode: "vertex",
        attributes: [
          { shaderLocation: 0, offset: 0, format: "float32x4" },
          { shaderLocation: 1, offset: 16, format: "float32x4" },
          { shaderLocation: 2, offset: 32, format: "float32x2" },
          { shaderLocation: 3, offset: 40, format: "float32x2" },
        ],
      },
    ];

    const alphaBlendTarget: GPUColorTargetState = {
      format: "rgba8unorm",
      blend: {
        color: { srcFactor: "src-alpha", dstFactor: "one-minus-src-alpha", operation: "add" },
        alpha: { srcFactor: "one", dstFactor: "one-minus-src-alpha", operation: "add" },
      },
    };

    const depthStencil: GPUDepthStencilState = {
      format: "depth24plus",
      depthWriteEnabled: true,
      depthCompare: "less-equal",
    };

    const pipelineTriList = this.device.createRenderPipeline({
      label: "wmul-nds-3d-trilist",
      layout: pipelineLayout,
      vertex: { module, entryPoint: "vs_nds_3d", buffers: vertexBuffers },
      fragment: { module, entryPoint: "fs_nds_3d", targets: [alphaBlendTarget] },
      primitive: { topology: "triangle-list", cullMode: "none" },
      depthStencil,
    });

    const pipelineTriStrip = this.device.createRenderPipeline({
      label: "wmul-nds-3d-tristrip",
      layout: pipelineLayout,
      vertex: { module, entryPoint: "vs_nds_3d", buffers: vertexBuffers },
      fragment: { module, entryPoint: "fs_nds_3d", targets: [alphaBlendTarget] },
      primitive: { topology: "triangle-strip", cullMode: "none" },
      depthStencil,
    });

    const overlayBindGroupLayout = this.device.createBindGroupLayout({
      label: "wmul-nds-3d-overlay-bgl",
      entries: [
        {
          binding: 0,
          visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT,
          buffer: { type: "uniform" },
        },
        {
          binding: 1,
          visibility: GPUShaderStage.FRAGMENT,
          sampler: { type: "filtering" },
        },
        {
          binding: 2,
          visibility: GPUShaderStage.FRAGMENT,
          texture: { sampleType: "float" },
        },
        {
          binding: 3,
          visibility: GPUShaderStage.FRAGMENT,
          sampler: { type: "filtering" },
        },
        {
          binding: 4,
          visibility: GPUShaderStage.FRAGMENT,
          texture: { sampleType: "float" },
        },
      ],
    });
    const overlayPipelineLayout = this.device.createPipelineLayout({
      label: "wmul-nds-3d-overlay-pl-layout",
      bindGroupLayouts: [overlayBindGroupLayout],
    });
    const compositeMod = this.device.createShaderModule({
      label: "wmul-nds-3d-overlay",
      code: NDS_3D_COMPOSITE_WGSL,
    });
    const overlayPipeline = this.device.createRenderPipeline({
      label: "wmul-nds-3d-overlay-pl",
      layout: overlayPipelineLayout,
      vertex: { module: compositeMod, entryPoint: "vs_main" },
      fragment: {
        module: compositeMod,
        entryPoint: "fs_main",
        targets: [
          {
            format: this.format,
            blend: {
              color: { srcFactor: "src-alpha", dstFactor: "one-minus-src-alpha", operation: "add" },
              alpha: { srcFactor: "one", dstFactor: "one-minus-src-alpha", operation: "add" },
            },
          },
        ],
      },
      primitive: { topology: "triangle-list" },
    });

    const slot0Buffer = this.device.createBuffer({
      label: "wmul-nds-3d-slot0",
      size: NDS_3D_UNIFORM_SLOT0_BYTES,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    const slot1Buffer = this.device.createBuffer({
      label: "wmul-nds-3d-slot1",
      size: NDS_3D_UNIFORM_SLOT1_BYTES,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    packNds3dUniformSlot0(createDefaultNds3dSlot0(scale), this.slot0Scratch);
    this.device.queue.writeBuffer(slot0Buffer, 0, this.slot0Scratch);
    packNds3dUniformSlot1(createDefaultNds3dSlot1(), this.slot1Scratch);
    this.device.queue.writeBuffer(slot1Buffer, 0, this.slot1Scratch);

    const samplerClamp = this.device.createSampler({
      label: "wmul-nds-3d-clamp",
      magFilter: "nearest",
      minFilter: "nearest",
      addressModeU: "clamp-to-edge",
      addressModeV: "clamp-to-edge",
    });
    const samplerByFlags = new Map<number, GPUSampler>([[0, samplerClamp]]);

    const defaultWhiteTex = this.device.createTexture({
      label: "wmul-nds-3d-white",
      size: [1, 1],
      format: "rgba8unorm",
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
    });
    this.device.queue.writeTexture(
      { texture: defaultWhiteTex },
      new Uint8Array([255, 255, 255, 255]),
      { bytesPerRow: 4, rowsPerImage: 1 },
      [1, 1],
    );
    const defaultWhiteBg = this.device.createBindGroup({
      label: "wmul-nds-3d-white-bg",
      layout: bindGroupLayout,
      entries: [
        { binding: 0, resource: { buffer: slot0Buffer } },
        { binding: 1, resource: { buffer: slot1Buffer } },
        { binding: 2, resource: samplerClamp },
        { binding: 3, resource: defaultWhiteTex.createView() },
      ],
    });

    const initialVboBytes = 64 * 1024;
    const initialIboBytes = 16 * 1024;
    const vertexBuffer = this.device.createBuffer({
      label: "wmul-nds-3d-vbo",
      size: initialVboBytes,
      usage: (GPUBufferUsage.VERTEX ?? 0x20) | GPUBufferUsage.COPY_DST,
    });
    const indexBuffer = this.device.createBuffer({
      label: "wmul-nds-3d-ibo",
      size: initialIboBytes,
      usage: (GPUBufferUsage.INDEX ?? 0x10) | GPUBufferUsage.COPY_DST,
    });

    const overlayUniformBuffer = this.device.createBuffer({
      label: "wmul-nds-3d-overlay-uniforms",
      size: UNIFORM_BUFFER_BYTES,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });

    const res: Gpu3dResources = {
      bindGroupLayout,
      pipelineLayout,
      pipelineTriList,
      pipelineTriStrip,
      slot0Buffer,
      slot1Buffer,
      samplerClamp,
      samplerByFlags,
      defaultWhiteTex,
      defaultWhiteBg,
      overlayBindGroupLayout,
      overlayPipelineLayout,
      overlayPipeline,
      overlayUniformBuffer,
      vertexBuffer,
      vertexCapacityBytes: initialVboBytes,
      indexBuffer,
      indexCapacityBytes: initialIboBytes,
      scale,
      targetWidth,
      targetHeight,
      colorTarget: defaultWhiteTex,
      colorTargetView: defaultWhiteTex.createView(),
      overlayBgByMaskView: new WeakMap<GPUTextureView, GPUBindGroup>(),
      depthTarget: defaultWhiteTex,
      depthTargetView: defaultWhiteTex.createView(),
      rttTextures: [],
      rttBindGroups: [],
      stagingReadbackBuf: null,
      stagingReadbackBytesPerRow: 0,
      stagingReadbackInFlight: false,
    };

    this.create3dTargets(res, scale, targetWidth, targetHeight);
    this.gpu3d = res;
    return res;
  }

  private getOverlayBindGroup(res: Gpu3dResources, mask2dView: GPUTextureView): GPUBindGroup {
    const cached = res.overlayBgByMaskView.get(mask2dView);
    if (cached) return cached;
    const bg = this.device.createBindGroup({
      label: `wmul-nds-3d-overlay-bg-${res.scale}x`,
      layout: res.overlayBindGroupLayout,
      entries: [
        { binding: 0, resource: { buffer: res.overlayUniformBuffer } },
        { binding: 1, resource: this.linearSampler },
        { binding: 2, resource: res.colorTargetView },
        // NEAREST-filtered 2D mask prevents blurred 1px halos around 2D UI boxes at 2x-4x 3D scale.
        { binding: 3, resource: this.nearestSampler },
        { binding: 4, resource: mask2dView },
      ],
    });
    res.overlayBgByMaskView.set(mask2dView, bg);
    return bg;
  }

  private get3dSampler(res: Gpu3dResources, texFlags: number): GPUSampler {
    const key = texFlags & 0x0f;
    const cached = res.samplerByFlags.get(key);
    if (cached) return cached;
    const modeU: "clamp-to-edge" | "repeat" | "mirror-repeat" =
      (key & NDS_TEX_FLAG.REPEAT_S) !== 0
        ? (key & NDS_TEX_FLAG.FLIP_S) !== 0
          ? "mirror-repeat"
          : "repeat"
        : "clamp-to-edge";
    const modeV: "clamp-to-edge" | "repeat" | "mirror-repeat" =
      (key & NDS_TEX_FLAG.REPEAT_T) !== 0
        ? (key & NDS_TEX_FLAG.FLIP_T) !== 0
          ? "mirror-repeat"
          : "repeat"
        : "clamp-to-edge";
    const created = this.device.createSampler({
      label: `wmul-nds-3d-smp-${key}`,
      magFilter: "nearest",
      minFilter: "nearest",
      addressModeU: modeU,
      addressModeV: modeV,
    });
    res.samplerByFlags.set(key, created);
    return created;
  }

  private create3dTargets(
    res: Gpu3dResources,
    scale: 1 | 2 | 3 | 4,
    width: number,
    height: number,
  ): void {
    const texUsage =
      GPUTextureUsage.RENDER_ATTACHMENT |
      GPUTextureUsage.TEXTURE_BINDING |
      (GPUTextureUsage.COPY_SRC ?? 1) |
      GPUTextureUsage.COPY_DST;

    res.scale = scale;
    res.targetWidth = width;
    res.targetHeight = height;

    res.colorTarget = this.device.createTexture({
      label: `wmul-nds-3d-color-${scale}x`,
      size: [width, height],
      format: "rgba8unorm",
      usage: texUsage,
    });
    res.colorTargetView = res.colorTarget.createView();
    // Drop cached overlay bind groups pointing to any previous colorTargetView
    res.overlayBgByMaskView = new WeakMap<GPUTextureView, GPUBindGroup>();

    res.depthTarget = this.device.createTexture({
      label: `wmul-nds-3d-depth-${scale}x`,
      size: [width, height],
      format: "depth24plus",
      usage: GPUTextureUsage.RENDER_ATTACHMENT,
    });
    res.depthTargetView = res.depthTarget.createView();

    res.rttTextures = [];
    res.rttBindGroups = [];
    for (let i = 0; i < NDS_VIRTUAL_RTT_POOL_SIZE; i++) {
      const rtt = this.device.createTexture({
        label: `wmul-nds-rtt-${i}-${scale}x`,
        size: [width, height],
        format: "rgba8unorm",
        usage: texUsage,
      });
      const bg = this.device.createBindGroup({
        label: `wmul-nds-rtt-bg-${i}-${scale}x`,
        layout: res.bindGroupLayout,
        entries: [
          { binding: 0, resource: { buffer: res.slot0Buffer } },
          { binding: 1, resource: { buffer: res.slot1Buffer } },
          { binding: 2, resource: res.samplerClamp },
          { binding: 3, resource: rtt.createView() },
        ],
      });
      res.rttTextures.push(rtt);
      res.rttBindGroups.push(bg);
    }

    // 256-byte row-aligned staging buffer for non-blocking async 1-frame readback
    const bpr = Math.ceil((width * 4) / 256) * 256;
    res.stagingReadbackBytesPerRow = bpr;
    res.stagingReadbackInFlight = false;
    res.stagingReadbackBuf = this.device.createBuffer({
      label: `wmul-nds-rtt-staging-${scale}x`,
      size: bpr * height,
      usage: (GPUBufferUsage.MAP_READ ?? 1) | GPUBufferUsage.COPY_DST,
    });
  }

  /**
   * WebGPU requires `GPUQueue.writeBuffer` sizes to be a multiple of 4 bytes.
   * Odd u16 index buffers (e.g. 1 triangle = 3 u16 = 6 bytes) are zero-padded to 4-byte alignment.
   */
  private writeBufferAligned4(buffer: GPUBuffer, data: Uint8Array): void {
    this.writeBufferAligned4At(buffer, 0, data);
  }

  private writeBufferAligned4At(buffer: GPUBuffer, offset: number, data: Uint8Array): void {
    const len = data.byteLength;
    if ((len & 3) === 0) {
      this.device.queue.writeBuffer(buffer, offset, data as unknown as BufferSource);
      return;
    }
    const alignedLen = (len + 3) & ~3;
    if (this.uploadPadScratch.byteLength < alignedLen) {
      let next = Math.max(256, this.uploadPadScratch.byteLength);
      while (next < alignedLen) next *= 2;
      this.uploadPadScratch = new Uint8Array(next);
    }
    this.uploadPadScratch.set(data, 0);
    for (let i = len; i < alignedLen; i++) {
      this.uploadPadScratch[i] = 0;
    }
    this.device.queue.writeBuffer(buffer, offset, this.uploadPadScratch, 0, alignedLen);
  }

  private rebuild3dTargets(
    res: Gpu3dResources,
    scale: 1 | 2 | 3 | 4,
    width: number,
    height: number,
  ): void {
    res.colorTarget.destroy();
    res.depthTarget.destroy();
    for (const rtt of res.rttTextures) {
      rtt.destroy();
    }
    res.stagingReadbackBuf?.destroy();
    this.create3dTargets(res, scale, width, height);
  }

  private dispose3dResources(): void {
    if (!this.gpu3d) return;
    this.gpu3d.colorTarget.destroy();
    this.gpu3d.depthTarget.destroy();
    for (const rtt of this.gpu3d.rttTextures) {
      rtt.destroy();
    }
    this.gpu3d.stagingReadbackBuf?.destroy();
    this.gpu3d.defaultWhiteTex.destroy();
    this.gpu3d.overlayUniformBuffer.destroy();
    this.gpu3d.slot0Buffer.destroy();
    this.gpu3d.slot1Buffer.destroy();
    this.gpu3d.vertexBuffer.destroy();
    this.gpu3d.indexBuffer.destroy();
    this.gpu3d = null;
  }

  private executePspGuCommands(
    cmdBytes: Uint8Array,
    scale: 1 | 2 | 3 | 4,
    frameIndex: number,
    t0: number,
  ): Gpu3dExecutionMetrics {
    this.active3dPipeline = ShaderPipelineId.PspGu;
    const res = this.ensurePsp3dResources(scale);

    // Pre-scan Uniform Slot 0 updates so the dynamic uniform ring buffer can grow BEFORE
    // encoding any render pass (preventing dangling GPUBuffer references mid-command-buffer).
    let setUniform0Count = 0;
    for (const cmd of iterateGpuCommands(cmdBytes)) {
      if (cmd.opcode === GpuCommandOpcode.SetUniforms && cmd.slot === 0) {
        setUniform0Count++;
      }
    }
    this.ensurePspSlot0Capacity(res, Math.max(1, setUniform0Count + 1));

    let commandCount = 0;
    let passCount = 0;
    let drawCalls = 0;
    let trianglesSubmitted = 0;
    let texturesUploaded = 0;
    let textureCacheHits = 0;
    let rttCaptures = 0;
    let rttBinds = 0;

    let activeBindGroup: GPUBindGroup = res.defaultWhiteBg;
    let activeIndexFormat: "uint16" | "uint32" = "uint16";
    let activeRenderTargetId = 0;
    let nextSlot0Index = 0;
    let activeSlot0Offset = 0;
    let wroteSlot0ThisFrame = false;
    const deferredDestroyTextures: GPUTexture[] = [];
    let pendingReadback: {
      rttId: number;
      staging: GPUBuffer;
      bpr: number;
      w: number;
      h: number;
    } | null = null;
    const passRef: { current: GPURenderPassEncoder | null } = { current: null };
    const encoder = this.device.createCommandEncoder({ label: "wmul-psp-gu" });

    const ensureSlot0WrittenForDraw = (): void => {
      if (wroteSlot0ThisFrame) return;
      activeSlot0Offset = 0;
      nextSlot0Index = 1;
      wroteSlot0ThisFrame = true;
      this.device.queue.writeBuffer(res.slot0Buffer, 0, this.pspSlot0Scratch);
    };

    const closePassIfOpen = (): void => {
      if (passRef.current) {
        passRef.current.end();
        passRef.current = null;
      }
    };

    const ensurePassOpen = (
      renderTargetId = activeRenderTargetId,
      clearFlags = 0,
      clearRgba = 0,
      clearDepth = 1.0,
    ): GPURenderPassEncoder => {
      if (passRef.current) return passRef.current;
      const [r, g, b, a] = unpackRgba32ToFloat4(clearRgba);
      const isRtt = renderTargetId >= 1 && renderTargetId <= PSP_VIRTUAL_RTT_POOL_SIZE;
      const colorView = isRtt
        ? (res.rttViews[renderTargetId - 1] ?? res.colorTargetView)
        : res.colorTargetView;
      const pass = encoder.beginRenderPass({
        colorAttachments: [
          {
            view: colorView,
            clearValue: { r, g, b, a },
            loadOp: (clearFlags & 1) !== 0 ? "clear" : "load",
            storeOp: "store",
          },
        ],
        depthStencilAttachment: {
          view: res.depthTargetView,
          depthClearValue: clearDepth,
          depthLoadOp: (clearFlags & 2) !== 0 ? "clear" : "load",
          depthStoreOp: "store",
          stencilClearValue: (clearRgba >>> 24) & 0xff,
          stencilLoadOp: (clearFlags & 4) !== 0 ? "clear" : "load",
          stencilStoreOp: "store",
        },
      });
      const resolved = this.resolvePspPipeline(
        res,
        GpuPrimitiveTopology.TriangleList,
        this.pspCurrentGuFlags,
        this.pspCurrentBlendFixA,
        this.pspCurrentBlendFixB,
      );
      pass.setPipeline(resolved.pipeline);
      pass.setBindGroup(0, activeBindGroup, [activeSlot0Offset]);
      pass.setVertexBuffer?.(0, res.vertexBuffer);
      pass.setViewport(0, 0, res.targetWidth, res.targetHeight, 0, 1);
      passRef.current = pass;
      return pass;
    };

    for (const cmd of iterateGpuCommands(cmdBytes)) {
      commandCount++;
      switch (cmd.opcode) {
        case GpuCommandOpcode.BeginPass: {
          closePassIfOpen();
          passCount++;
          activeRenderTargetId = cmd.renderTargetId;
          if (cmd.renderTargetId === 0) {
            this.hasActive3dFrame = true;
          }
          ensurePassOpen(cmd.renderTargetId, cmd.clearFlags, cmd.clearRgba, cmd.clearDepth);
          break;
        }
        case GpuCommandOpcode.EndPass: {
          closePassIfOpen();
          break;
        }
        case GpuCommandOpcode.BindPipeline: {
          if (passRef.current) {
            const resolved = this.resolvePspPipeline(
              res,
              GpuPrimitiveTopology.TriangleList,
              this.pspCurrentGuFlags,
              this.pspCurrentBlendFixA,
              this.pspCurrentBlendFixB,
            );
            passRef.current.setPipeline(resolved.pipeline);
          }
          break;
        }
        case GpuCommandOpcode.SetViewport: {
          const pass = ensurePassOpen();
          pass.setViewport(
            cmd.x * scale,
            cmd.y * scale,
            Math.max(1, cmd.width * scale),
            Math.max(1, cmd.height * scale),
            cmd.minDepth,
            cmd.maxDepth,
          );
          break;
        }
        case GpuCommandOpcode.SetScissor: {
          const pass = ensurePassOpen();
          const sx = Math.max(0, Math.min(res.targetWidth, cmd.x * scale));
          const sy = Math.max(0, Math.min(res.targetHeight, cmd.y * scale));
          const sw = Math.max(0, Math.min(res.targetWidth - sx, cmd.width * scale));
          const sh = Math.max(0, Math.min(res.targetHeight - sy, cmd.height * scale));
          pass.setScissorRect?.(sx, sy, sw, sh);
          break;
        }
        case GpuCommandOpcode.UploadTexture: {
          const cached = this.pspTex3dCache.get(cmd.contentHash);
          if (cached) {
            textureCacheHits++;
          } else {
            texturesUploaded++;
            const tw = Math.max(1, cmd.width);
            const th = Math.max(1, cmd.height);
            const texture = this.device.createTexture({
              label: `wmul-psp-tex-${tw}x${th}`,
              size: [tw, th],
              format: "rgba8unorm",
              usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
            });
            this.device.queue.writeTexture(
              { texture },
              cmd.data as unknown as BufferSource,
              { bytesPerRow: tw * 4, rowsPerImage: th },
              [tw, th],
            );
            const view = texture.createView();
            const sampler = this.getPsp3dSampler(res, cmd.texFlags);
            const bindGroup = this.createPspTextureBindGroup(res, sampler, view, "wmul-psp-gu-tex-bg");
            this.pspTex3dCache.set(cmd.contentHash, {
              width: tw,
              height: th,
              texFlags: cmd.texFlags,
              texture,
              view,
              bindGroup,
            });
          }
          break;
        }
        case GpuCommandOpcode.BindTexture: {
          const entry = this.pspTex3dCache.get(cmd.contentHash);
          activeBindGroup = entry ? entry.bindGroup : res.defaultWhiteBg;
          if (passRef.current) {
            passRef.current.setBindGroup(0, activeBindGroup, [activeSlot0Offset]);
          }
          break;
        }
        case GpuCommandOpcode.SetUniforms: {
          if (cmd.slot === 0 && cmd.data.byteLength >= PSP_GU_UNIFORM_SLOT0_BYTES) {
            this.pspSlot0Scratch.set(cmd.data.subarray(0, PSP_GU_UNIFORM_SLOT0_BYTES));
            const view = new DataView(this.pspSlot0Scratch.buffer);
            const alphaParams = view.getUint32(4, true);
            view.setUint32(4, ((alphaParams & 0x00ffffff) | ((scale & 0xff) << 24)) >>> 0, true);
            this.pspCurrentGuFlags = view.getUint32(0, true);
            this.pspCurrentBlendFixA = [
              view.getFloat32(96, true),
              view.getFloat32(100, true),
              view.getFloat32(104, true),
              view.getFloat32(108, true),
            ];
            this.pspCurrentBlendFixB = [
              view.getFloat32(112, true),
              view.getFloat32(116, true),
              view.getFloat32(120, true),
              view.getFloat32(124, true),
            ];
            const slotIdx = nextSlot0Index++;
            activeSlot0Offset = slotIdx * res.slot0Stride;
            wroteSlot0ThisFrame = true;
            this.device.queue.writeBuffer(res.slot0Buffer, activeSlot0Offset, this.pspSlot0Scratch);
            if (passRef.current) {
              passRef.current.setBindGroup(0, activeBindGroup, [activeSlot0Offset]);
            }
          }
          break;
        }
        case GpuCommandOpcode.UploadVertices: {
          const alignedLen = Math.max(4, (cmd.data.byteLength + 3) & ~3);
          if (alignedLen > res.vertexCapacityBytes) {
            res.vertexBuffer.destroy();
            res.vertexCapacityBytes = Math.max(alignedLen, res.vertexCapacityBytes * 2);
            res.vertexBuffer = this.device.createBuffer({
              label: "wmul-psp-gu-vbo",
              size: res.vertexCapacityBytes,
              usage: (GPUBufferUsage.VERTEX ?? 0x20) | GPUBufferUsage.COPY_DST,
            });
          }
          if (cmd.data.byteLength > 0) {
            this.writeBufferAligned4(res.vertexBuffer, cmd.data);
          }
          if (passRef.current) {
            passRef.current.setVertexBuffer?.(0, res.vertexBuffer);
          }
          break;
        }
        case GpuCommandOpcode.UploadIndices: {
          activeIndexFormat = cmd.indexFormat === GpuIndexFormat.Uint32 ? "uint32" : "uint16";
          const alignedLen = Math.max(4, (cmd.data.byteLength + 3) & ~3);
          if (alignedLen > res.indexCapacityBytes) {
            res.indexBuffer.destroy();
            res.indexCapacityBytes = Math.max(alignedLen, res.indexCapacityBytes * 2);
            res.indexBuffer = this.device.createBuffer({
              label: "wmul-psp-gu-ibo",
              size: res.indexCapacityBytes,
              usage: (GPUBufferUsage.INDEX ?? 0x10) | GPUBufferUsage.COPY_DST,
            });
          }
          if (cmd.data.byteLength > 0) {
            this.writeBufferAligned4(res.indexBuffer, cmd.data);
          }
          if (passRef.current) {
            passRef.current.setIndexBuffer?.(res.indexBuffer, activeIndexFormat);
          }
          break;
        }
        case GpuCommandOpcode.DrawArrays: {
          ensureSlot0WrittenForDraw();
          const pass = ensurePassOpen();
          const resolved = this.resolvePspPipeline(
            res,
            cmd.topology,
            this.pspCurrentGuFlags,
            this.pspCurrentBlendFixA,
            this.pspCurrentBlendFixB,
          );
          pass.setPipeline(resolved.pipeline);
          if (resolved.blendConstant) {
            pass.setBlendConstant?.(resolved.blendConstant);
          }
          if (resolved.stencilRef !== null) {
            pass.setStencilReference?.(resolved.stencilRef);
          }
          pass.setBindGroup(0, activeBindGroup, [activeSlot0Offset]);
          pass.setVertexBuffer?.(0, res.vertexBuffer);
          pass.draw(cmd.vertexCount, 1, cmd.firstVertex, 0);
          drawCalls++;
          trianglesSubmitted += countSubmittedTriangles(cmd.topology, cmd.vertexCount);
          break;
        }
        case GpuCommandOpcode.DrawIndexed: {
          ensureSlot0WrittenForDraw();
          const pass = ensurePassOpen();
          const resolved = this.resolvePspPipeline(
            res,
            cmd.topology,
            this.pspCurrentGuFlags,
            this.pspCurrentBlendFixA,
            this.pspCurrentBlendFixB,
          );
          pass.setPipeline(resolved.pipeline);
          if (resolved.blendConstant) {
            pass.setBlendConstant?.(resolved.blendConstant);
          }
          if (resolved.stencilRef !== null) {
            pass.setStencilReference?.(resolved.stencilRef);
          }
          pass.setBindGroup(0, activeBindGroup, [activeSlot0Offset]);
          pass.setVertexBuffer?.(0, res.vertexBuffer);
          pass.setIndexBuffer?.(res.indexBuffer, activeIndexFormat);
          pass.drawIndexed?.(cmd.indexCount, 1, cmd.firstIndex, cmd.baseVertex, 0);
          drawCalls++;
          trianglesSubmitted += countSubmittedTriangles(cmd.topology, cmd.indexCount);
          break;
        }
        case GpuCommandOpcode.BindVirtualRtt: {
          const rttIdx = resolvePspRttSlotIndex(cmd.rttId);
          rttBinds++;
          activeBindGroup =
            (res.rttCaptured[rttIdx]
              ? res.rttSampleBindGroups[rttIdx]
              : res.rttBindGroups[rttIdx]) ?? res.defaultWhiteBg;
          if (passRef.current) {
            passRef.current.setBindGroup(0, activeBindGroup, [activeSlot0Offset]);
          }
          break;
        }
        case GpuCommandOpcode.CaptureVirtualRtt: {
          closePassIfOpen();
          const rttIdx = resolvePspRttSlotIndex(cmd.rttId);
          rttCaptures++;
          const srcTex =
            activeRenderTargetId >= 1 && activeRenderTargetId <= PSP_VIRTUAL_RTT_POOL_SIZE
              ? (res.rttTextures[activeRenderTargetId - 1] ?? res.colorTarget)
              : res.colorTarget;
          const capW =
            Math.max(1, Math.min(PSP_GU_BASE_WIDTH, cmd.width || PSP_GU_BASE_WIDTH)) * scale;
          const capH =
            Math.max(1, Math.min(PSP_GU_BASE_HEIGHT, cmd.height || PSP_GU_BASE_HEIGHT)) * scale;
          const sampleTex = this.ensurePspRttSampleTexture(
            res,
            rttIdx,
            capW,
            capH,
            deferredDestroyTextures,
          );
          if (sampleTex) {
            encoder.copyTextureToTexture?.(
              { texture: srcTex, origin: { x: 0, y: 0, z: 0 } },
              { texture: sampleTex, origin: { x: 0, y: 0, z: 0 } },
              [capW, capH],
            );
            res.rttCaptured[rttIdx] = true;
            if (
              (cmd.flags & CAPTURE_RTT_FLAG.ASYNC_CPU_READBACK) !== 0 &&
              !res.stagingReadbackInFlight &&
              res.stagingReadbackBuf &&
              encoder.copyTextureToBuffer
            ) {
              res.stagingReadbackInFlight = true;
              const staging = res.stagingReadbackBuf;
              const bpr = Math.ceil((capW * 4) / 256) * 256;
              encoder.copyTextureToBuffer(
                { texture: sampleTex, origin: { x: 0, y: 0, z: 0 } },
                { buffer: staging, bytesPerRow: bpr, rowsPerImage: capH },
                [capW, capH],
              );
              pendingReadback = {
                rttId: cmd.rttId,
                staging,
                bpr,
                w: capW,
                h: capH,
              };
            }
          }
          break;
        }
        default:
          break;
      }
    }

    closePassIfOpen();
    this.device.queue.submit([encoder.finish()]);
    for (const oldTex of deferredDestroyTextures) {
      oldTex.destroy();
    }
    if (pendingReadback) {
      const rb = pendingReadback;
      this.rttReadback.scheduleReadback(rb.rttId, frameIndex, scale, rb.w, rb.h, async () => {
        try {
          if (
            this.psp3d?.stagingReadbackBuf !== rb.staging ||
            !rb.staging.mapAsync ||
            !rb.staging.getMappedRange ||
            !rb.staging.unmap
          ) {
            return null;
          }
          const mapReadMode = typeof GPUMapMode !== "undefined" ? GPUMapMode.READ : 1;
          await rb.staging.mapAsync(mapReadMode);
          if (this.psp3d?.stagingReadbackBuf !== rb.staging) {
            return null;
          }
          try {
            const mapped = new Uint8Array(rb.staging.getMappedRange());
            const tight = new Uint8Array(rb.w * rb.h * 4);
            const rowBytes = rb.w * 4;
            for (let y = 0; y < rb.h; y++) {
              tight.set(mapped.subarray(y * rb.bpr, y * rb.bpr + rowBytes), y * rowBytes);
            }
            return tight;
          } finally {
            rb.staging.unmap();
          }
        } finally {
          if (this.psp3d && this.psp3d.stagingReadbackBuf === rb.staging) {
            this.psp3d.stagingReadbackInFlight = false;
          }
        }
      });
    }

    const metrics: Gpu3dExecutionMetrics = {
      backend: "webgpu",
      internalScale: scale,
      targetWidth: res.targetWidth,
      targetHeight: res.targetHeight,
      commandCount,
      passCount,
      drawCalls,
      trianglesSubmitted,
      texturesUploaded,
      textureCacheHits,
      textureCacheSize: this.pspTex3dCache.size,
      rttCaptures,
      rttBinds,
      gpuMs: performance.now() - t0,
    };
    this.last3dMetrics = metrics;
    return metrics;
  }

  private createPspTextureBindGroup(
    res: Pick<PspGpu3dResources, "bindGroupLayout" | "slot0Buffer">,
    sampler: GPUSampler,
    view: GPUTextureView,
    label: string,
  ): GPUBindGroup {
    return this.device.createBindGroup({
      label,
      layout: res.bindGroupLayout,
      entries: [
        {
          binding: 0,
          resource: {
            buffer: res.slot0Buffer,
            offset: 0,
            size: PSP_GU_UNIFORM_SLOT0_BYTES,
          },
        },
        { binding: 1, resource: sampler },
        { binding: 2, resource: view },
      ],
    });
  }

  private ensurePspSlot0Capacity(res: PspGpu3dResources, neededSlots: number): void {
    if (neededSlots <= res.slot0CapacitySlots) return;
    let nextSlots = Math.max(PSP_SLOT0_INITIAL_SLOTS, res.slot0CapacitySlots);
    while (nextSlots < neededSlots) {
      nextSlots *= 2;
    }
    res.slot0Buffer.destroy();
    res.slot0CapacitySlots = nextSlots;
    res.slot0Buffer = this.device.createBuffer({
      label: `wmul-psp-gu-slot0-ring-${nextSlots}`,
      size: nextSlots * res.slot0Stride,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    res.defaultWhiteBg = this.createPspTextureBindGroup(
      res,
      res.samplerDefault,
      res.defaultWhiteView,
      "wmul-psp-gu-white-bg",
    );
    for (let i = 0; i < res.rttViews.length; i++) {
      res.rttBindGroups[i] = this.createPspTextureBindGroup(
        res,
        this.linearSampler,
        res.rttViews[i]!,
        `wmul-psp-rtt-bg-${i + 1}-${res.scale}x`,
      );
      if (res.rttSampleViews[i]) {
        res.rttSampleBindGroups[i] = this.createPspTextureBindGroup(
          res,
          this.linearSampler,
          res.rttSampleViews[i]!,
          `wmul-psp-rtt-sample-bg-${i + 1}-${res.scale}x`,
        );
      }
    }
    for (const entry of this.pspTex3dCache.values()) {
      const sampler = this.getPsp3dSampler(res, entry.texFlags);
      entry.bindGroup = this.createPspTextureBindGroup(
        res,
        sampler,
        entry.view,
        "wmul-psp-gu-tex-bg",
      );
    }
  }

  private ensurePspRttSampleTexture(
    res: PspGpu3dResources,
    rttIdx: number,
    width: number,
    height: number,
    deferredDestroyTextures: GPUTexture[],
  ): GPUTexture | null {
    if (rttIdx < 0 || rttIdx >= PSP_VIRTUAL_RTT_POOL_SIZE) return null;
    const curDims = res.rttSampleDims[rttIdx];
    const curTex = res.rttSampleTextures[rttIdx];
    if (curTex && curDims && curDims.width === width && curDims.height === height) {
      return curTex;
    }
    if (curTex) {
      deferredDestroyTextures.push(curTex);
    }
    const sampleTex = this.device.createTexture({
      label: `wmul-psp-rtt-sample-${rttIdx + 1}-${width}x${height}`,
      size: [width, height],
      format: "rgba8unorm",
      usage:
        GPUTextureUsage.TEXTURE_BINDING |
        GPUTextureUsage.COPY_DST |
        (GPUTextureUsage.COPY_SRC ?? 1),
    });
    const sampleView = sampleTex.createView();
    res.rttSampleTextures[rttIdx] = sampleTex;
    res.rttSampleViews[rttIdx] = sampleView;
    res.rttSampleBindGroups[rttIdx] = this.createPspTextureBindGroup(
      res,
      this.linearSampler,
      sampleView,
      `wmul-psp-rtt-sample-bg-${rttIdx + 1}-${width}x${height}`,
    );
    res.rttSampleDims[rttIdx] = { width, height };
    return sampleTex;
  }

  private mapPspCompareToWebGpu(func: number): GPUCompareFunction {
    switch (func & 7) {
      case PSP_ALPHA_FUNC.NEVER:
        return "never";
      case PSP_ALPHA_FUNC.EQUAL:
        return "equal";
      case PSP_ALPHA_FUNC.NOTEQUAL:
        return "not-equal";
      case PSP_ALPHA_FUNC.LESS:
        return "less";
      case PSP_ALPHA_FUNC.LEQUAL:
        return "less-equal";
      case PSP_ALPHA_FUNC.GREATER:
        return "greater";
      case PSP_ALPHA_FUNC.GEQUAL:
        return "greater-equal";
      case PSP_ALPHA_FUNC.ALWAYS:
      default:
        return "always";
    }
  }

  private resolvePspBlendForWebGpu(
    blendFixA: readonly [number, number, number, number],
    blendFixB: readonly [number, number, number, number],
  ): {
    readonly key: string;
    readonly colorBlend: GPUBlendComponent;
    readonly blendConstant: { r: number; g: number; b: number; a: number } | null;
  } {
    const b = decodePspBlendState(blendFixA, blendFixB);
    let operation: GPUBlendComponent["operation"] = "add";
    switch (b.op) {
      case PSP_BLEND_OP.SUBTRACT:
      case PSP_BLEND_OP.ABS:
        operation = "subtract";
        break;
      case PSP_BLEND_OP.REVERSE_SUBTRACT:
        operation = "reverse-subtract";
        break;
      case PSP_BLEND_OP.MIN:
        operation = "min";
        break;
      case PSP_BLEND_OP.MAX:
        operation = "max";
        break;
      case PSP_BLEND_OP.ADD:
      default:
        operation = "add";
        break;
    }

    if (operation === "min" || operation === "max") {
      return {
        key: `${operation}:one:one`,
        colorBlend: { operation, srcFactor: "one", dstFactor: "one" },
        blendConstant: null,
      };
    }

    const isZeroFix = (c: readonly [number, number, number]): boolean =>
      c[0] <= 0.002 && c[1] <= 0.002 && c[2] <= 0.002;
    const isOneFix = (c: readonly [number, number, number]): boolean =>
      c[0] >= 0.998 && c[1] >= 0.998 && c[2] >= 0.998;
    const isComplementFix = (
      a: readonly [number, number, number],
      c: readonly [number, number, number],
    ): boolean =>
      Math.abs(a[0] + c[0] - 1) <= 0.02 &&
      Math.abs(a[1] + c[1] - 1) <= 0.02 &&
      Math.abs(a[2] + c[2] - 1) <= 0.02;

    let blendConstant: { r: number; g: number; b: number; a: number } | null = null;
    const mapFactor = (
      factor: number,
      isSrc: boolean,
      fix: readonly [number, number, number],
      otherFixUsed: readonly [number, number, number] | null,
    ): string => {
      switch (factor & 0x0f) {
        case PSP_BLEND_FACTOR.COLOR:
          return isSrc ? "dst" : "src";
        case PSP_BLEND_FACTOR.ONE_MINUS_COLOR:
          return isSrc ? "one-minus-dst" : "one-minus-src";
        case PSP_BLEND_FACTOR.SRC_ALPHA:
        case PSP_BLEND_FACTOR.DOUBLE_SRC_ALPHA:
          return "src-alpha";
        case PSP_BLEND_FACTOR.ONE_MINUS_SRC_ALPHA:
        case PSP_BLEND_FACTOR.ONE_MINUS_DOUBLE_SRC_ALPHA:
          return "one-minus-src-alpha";
        case PSP_BLEND_FACTOR.DST_ALPHA:
        case PSP_BLEND_FACTOR.DOUBLE_DST_ALPHA:
          return "dst-alpha";
        case PSP_BLEND_FACTOR.ONE_MINUS_DST_ALPHA:
        case PSP_BLEND_FACTOR.ONE_MINUS_DOUBLE_DST_ALPHA:
          return "one-minus-dst-alpha";
        case PSP_BLEND_FACTOR.FIX:
          if (isZeroFix(fix)) return "zero";
          if (isOneFix(fix)) return "one";
          if (otherFixUsed && isComplementFix(otherFixUsed, fix)) {
            return "one-minus-constant";
          }
          if (!blendConstant) {
            blendConstant = { r: fix[0], g: fix[1], b: fix[2], a: 1.0 };
          }
          return "constant";
        default:
          return "one";
      }
    };

    const srcFactor = mapFactor(b.srcFactor, true, b.fixA, null);
    const srcUsedConstant = srcFactor === "constant" ? b.fixA : null;
    const dstFactor = mapFactor(b.dstFactor, false, b.fixB, srcUsedConstant);

    return {
      key: `${operation}:${srcFactor}:${dstFactor}`,
      colorBlend: { operation, srcFactor, dstFactor },
      blendConstant,
    };
  }

  private createPspGuPipeline(
    res: Pick<PspGpu3dResources, "pipelineLayout" | "shaderModule" | "vertexBuffers">,
    label: string,
    topology: "triangle-list" | "triangle-strip" | "line-list" | "line-strip" | "point-list",
    colorBlend: GPUBlendComponent | null,
    depthTest: boolean,
    stencil: { compare: GPUCompareFunction; mask: number } | null,
    depthWriteOverride?: boolean,
  ): GPURenderPipeline {
    const colorTarget: GPUColorTargetState = colorBlend
      ? {
          format: "rgba8unorm",
          blend: {
            color: colorBlend,
            alpha: { srcFactor: "zero", dstFactor: "one", operation: "add" },
          },
        }
      : { format: "rgba8unorm" };

    const depthStencil: GPUDepthStencilState = {
      format: "depth24plus-stencil8",
      depthWriteEnabled: depthWriteOverride ?? depthTest,
      depthCompare: depthTest ? "less-equal" : "always",
      ...(stencil
        ? {
            stencilReadMask: stencil.mask & 0xff,
            stencilWriteMask: 0xff,
            stencilFront: {
              compare: stencil.compare,
              failOp: "keep",
              depthFailOp: "keep",
              passOp: "replace",
            },
            stencilBack: {
              compare: stencil.compare,
              failOp: "keep",
              depthFailOp: "keep",
              passOp: "replace",
            },
          }
        : {}),
    };

    return this.device.createRenderPipeline({
      label,
      layout: res.pipelineLayout,
      vertex: { module: res.shaderModule, entryPoint: "vs_psp_gu", buffers: res.vertexBuffers },
      fragment: { module: res.shaderModule, entryPoint: "fs_psp_gu", targets: [colorTarget] },
      primitive: { topology, cullMode: "none" },
      depthStencil,
    });
  }

  private resolvePspPipeline(
    res: PspGpu3dResources,
    topology: GpuPrimitiveTopology,
    guFlags: number,
    blendFixA: readonly [number, number, number, number],
    blendFixB: readonly [number, number, number, number],
  ): {
    readonly pipeline: GPURenderPipeline;
    readonly blendConstant: { r: number; g: number; b: number; a: number } | null;
    readonly stencilRef: number | null;
  } {
    const clearMode = (guFlags & PSP_GU_FLAG_BIT.CLEAR_MODE) !== 0;
    const alphaBlend = !clearMode && (guFlags & PSP_GU_FLAG_BIT.ALPHA_BLEND) !== 0;
    const depthTest = !clearMode && (guFlags & PSP_GU_FLAG_BIT.DEPTH_TEST) !== 0;
    const stencilTest = !clearMode && (guFlags & PSP_GU_FLAG_BIT.STENCIL_TEST) !== 0;
    const blendPacked = Math.floor(Math.max(0, blendFixA[3]) + 0.5) >>> 0;

    // Fast path: 4 pre-built triangle-list variants keyed by (alphaBlend, depthTest)
    if (
      !clearMode &&
      topology === GpuPrimitiveTopology.TriangleList &&
      !stencilTest &&
      (!alphaBlend || blendPacked === PSP_DEFAULT_BLEND_PACKED)
    ) {
      const idx = (alphaBlend ? 1 : 0) | (depthTest ? 2 : 0);
      return {
        pipeline: res.pipelineTriListVariants[idx]!,
        blendConstant: null,
        stencilRef: null,
      };
    }

    let topoStr: "triangle-list" | "triangle-strip" | "line-list" | "line-strip" | "point-list";
    switch (topology) {
      case GpuPrimitiveTopology.TriangleStrip:
        topoStr = "triangle-strip";
        break;
      case GpuPrimitiveTopology.LineList:
        topoStr = "line-list";
        break;
      case GpuPrimitiveTopology.LineStrip:
        topoStr = "line-strip";
        break;
      case GpuPrimitiveTopology.PointList:
        topoStr = "point-list";
        break;
      case GpuPrimitiveTopology.TriangleList:
      default:
        topoStr = "triangle-list";
        break;
    }

    const blendResolved = alphaBlend ? this.resolvePspBlendForWebGpu(blendFixA, blendFixB) : null;
    const stencilDecoded = stencilTest ? decodePspStencilState(blendFixB) : null;
    const stencilCfg = stencilDecoded
      ? {
          compare: this.mapPspCompareToWebGpu(stencilDecoded.func),
          mask: stencilDecoded.mask,
        }
      : null;

    const depthWrite = depthTest || clearMode;
    const key = `${topoStr}|${blendResolved ? blendResolved.key : "opaque"}|d${depthTest ? 1 : 0}${
      clearMode ? "c" : ""
    }|${stencilCfg ? `s:${stencilCfg.compare}:${stencilCfg.mask}` : "s0"}`;
    let pipeline = res.pipelineCache.get(key);
    if (!pipeline) {
      pipeline = this.createPspGuPipeline(
        res,
        `wmul-psp-gu-${key}`,
        topoStr,
        blendResolved ? blendResolved.colorBlend : null,
        depthTest,
        stencilCfg,
        depthWrite,
      );
      res.pipelineCache.set(key, pipeline);
    }

    return {
      pipeline,
      blendConstant: blendResolved ? blendResolved.blendConstant : null,
      stencilRef: stencilDecoded ? stencilDecoded.ref : null,
    };
  }

  private ensurePsp3dResources(scale: 1 | 2 | 3 | 4): PspGpu3dResources {
    const targetWidth = PSP_GU_BASE_WIDTH * scale;
    const targetHeight = PSP_GU_BASE_HEIGHT * scale;

    if (this.psp3d && this.psp3d.scale === scale) {
      return this.psp3d;
    }

    if (this.psp3d) {
      this.rebuildPsp3dTargets(this.psp3d, scale, targetWidth, targetHeight);
      return this.psp3d;
    }

    const bindGroupLayout = this.device.createBindGroupLayout({
      label: "wmul-psp-gu-bgl",
      entries: [
        {
          binding: 0,
          visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT,
          buffer: {
            type: "uniform",
            hasDynamicOffset: true,
            minBindingSize: PSP_GU_UNIFORM_SLOT0_BYTES,
          },
        },
        {
          binding: 1,
          visibility: GPUShaderStage.FRAGMENT,
          sampler: { type: "filtering" },
        },
        {
          binding: 2,
          visibility: GPUShaderStage.FRAGMENT,
          texture: { sampleType: "float" },
        },
      ],
    });

    const pipelineLayout = this.device.createPipelineLayout({
      label: "wmul-psp-gu-pl",
      bindGroupLayouts: [bindGroupLayout],
    });

    const shaderModule = this.device.createShaderModule({
      label: "wmul-shader-psp-gu",
      code: PSP_GU_WGSL,
    });

    const vertexBuffers: GPUVertexBufferLayout[] = [
      {
        arrayStride: PSP_GU_VERTEX_STRIDE_BYTES,
        stepMode: "vertex",
        attributes: [
          { shaderLocation: 0, offset: 0, format: "float32x4" },
          { shaderLocation: 1, offset: 16, format: "float32x4" },
          { shaderLocation: 2, offset: 32, format: "float32x4" },
          { shaderLocation: 3, offset: 48, format: "float32x2" },
          { shaderLocation: 4, offset: 56, format: "float32x2" },
        ],
      },
    ];

    const defaultBlend: GPUBlendComponent = {
      srcFactor: "src-alpha",
      dstFactor: "one-minus-src-alpha",
      operation: "add",
    };
    const plContext = { pipelineLayout, shaderModule, vertexBuffers };
    // Pre-build the 4 base SHADER_PSP_GU triangle-list variants keyed by (alphaBlend, depthTest)
    const plB0D0 = this.createPspGuPipeline(
      plContext,
      "wmul-psp-gu-trilist-b0-d0",
      "triangle-list",
      null,
      false,
      null,
    );
    const plB1D0 = this.createPspGuPipeline(
      plContext,
      "wmul-psp-gu-trilist-b1-d0",
      "triangle-list",
      defaultBlend,
      false,
      null,
    );
    const plB0D1 = this.createPspGuPipeline(
      plContext,
      "wmul-psp-gu-trilist-b0-d1",
      "triangle-list",
      null,
      true,
      null,
    );
    const plB1D1 = this.createPspGuPipeline(
      plContext,
      "wmul-psp-gu-trilist-b1-d1",
      "triangle-list",
      defaultBlend,
      true,
      null,
    );
    const pipelineTriListVariants: readonly [
      GPURenderPipeline,
      GPURenderPipeline,
      GPURenderPipeline,
      GPURenderPipeline,
    ] = [plB0D0, plB1D0, plB0D1, plB1D1];
    const pipelineCache = new Map<string, GPURenderPipeline>([
      ["triangle-list|opaque|d0|s0", plB0D0],
      ["triangle-list|add:src-alpha:one-minus-src-alpha|d0|s0", plB1D0],
      ["triangle-list|opaque|d1|s0", plB0D1],
      ["triangle-list|add:src-alpha:one-minus-src-alpha|d1|s0", plB1D1],
    ]);

    const overlayBindGroupLayout = this.device.createBindGroupLayout({
      label: "wmul-psp-gu-overlay-bgl",
      entries: [
        {
          binding: 0,
          visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT,
          buffer: { type: "uniform" },
        },
        {
          binding: 1,
          visibility: GPUShaderStage.FRAGMENT,
          sampler: { type: "filtering" },
        },
        {
          binding: 2,
          visibility: GPUShaderStage.FRAGMENT,
          texture: { sampleType: "float" },
        },
      ],
    });
    const overlayPipelineLayout = this.device.createPipelineLayout({
      label: "wmul-psp-gu-overlay-pl-layout",
      bindGroupLayouts: [overlayBindGroupLayout],
    });
    const compositeMod = this.device.createShaderModule({
      label: "wmul-psp-gu-overlay",
      code: PSP_GU_COMPOSITE_WGSL,
    });
    // Opaque PSP 3D composite: PSP EDRAM alpha stores stencil (not screen transparency).
    const overlayPipeline = this.device.createRenderPipeline({
      label: "wmul-psp-gu-overlay-pl",
      layout: overlayPipelineLayout,
      vertex: { module: compositeMod, entryPoint: "vs_main" },
      fragment: {
        module: compositeMod,
        entryPoint: "fs_main",
        targets: [{ format: this.format }],
      },
      primitive: { topology: "triangle-list" },
    });

    const slot0Stride = Math.max(256, this.device.limits?.minUniformBufferOffsetAlignment ?? 256);
    const slot0CapacitySlots = PSP_SLOT0_INITIAL_SLOTS;
    const slot0Buffer = this.device.createBuffer({
      label: `wmul-psp-gu-slot0-ring-${slot0CapacitySlots}`,
      size: slot0CapacitySlots * slot0Stride,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    const defaultSlot0 = createDefaultPspGuSlot0(scale);
    this.pspCurrentGuFlags = defaultSlot0.guFlags;
    this.pspCurrentBlendFixA = [...defaultSlot0.blendFixA];
    this.pspCurrentBlendFixB = [...defaultSlot0.blendFixB];
    packPspGuUniformSlot0(defaultSlot0, this.pspSlot0Scratch);
    this.device.queue.writeBuffer(slot0Buffer, 0, this.pspSlot0Scratch);

    const samplerDefault = this.device.createSampler({
      label: "wmul-psp-gu-smp-0",
      magFilter: "linear",
      minFilter: "linear",
      addressModeU: "repeat",
      addressModeV: "repeat",
    });
    const samplerByFlags = new Map<number, GPUSampler>([[0, samplerDefault]]);

    const defaultWhiteTex = this.device.createTexture({
      label: "wmul-psp-gu-white",
      size: [1, 1],
      format: "rgba8unorm",
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
    });
    this.device.queue.writeTexture(
      { texture: defaultWhiteTex },
      new Uint8Array([255, 255, 255, 255]),
      { bytesPerRow: 4, rowsPerImage: 1 },
      [1, 1],
    );
    const defaultWhiteView = defaultWhiteTex.createView();
    const defaultWhiteBg = this.createPspTextureBindGroup(
      { bindGroupLayout, slot0Buffer },
      samplerDefault,
      defaultWhiteView,
      "wmul-psp-gu-white-bg",
    );

    const initialVboBytes = 128 * 1024;
    const initialIboBytes = 32 * 1024;
    const vertexBuffer = this.device.createBuffer({
      label: "wmul-psp-gu-vbo",
      size: initialVboBytes,
      usage: (GPUBufferUsage.VERTEX ?? 0x20) | GPUBufferUsage.COPY_DST,
    });
    const indexBuffer = this.device.createBuffer({
      label: "wmul-psp-gu-ibo",
      size: initialIboBytes,
      usage: (GPUBufferUsage.INDEX ?? 0x10) | GPUBufferUsage.COPY_DST,
    });

    const overlayUniformBuffer = this.device.createBuffer({
      label: "wmul-psp-gu-overlay-uniforms",
      size: UNIFORM_BUFFER_BYTES,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });

    const res: PspGpu3dResources = {
      bindGroupLayout,
      pipelineLayout,
      shaderModule,
      vertexBuffers,
      pipelineTriListVariants,
      pipelineCache,
      slot0Buffer,
      slot0Stride,
      slot0CapacitySlots,
      samplerDefault,
      samplerByFlags,
      defaultWhiteTex,
      defaultWhiteView,
      defaultWhiteBg,
      overlayBindGroupLayout,
      overlayPipelineLayout,
      overlayPipeline,
      overlayUniformBuffer,
      vertexBuffer,
      vertexCapacityBytes: initialVboBytes,
      indexBuffer,
      indexCapacityBytes: initialIboBytes,
      scale,
      targetWidth,
      targetHeight,
      colorTarget: defaultWhiteTex,
      colorTargetView: defaultWhiteView,
      overlayBg: defaultWhiteBg,
      depthTarget: defaultWhiteTex,
      depthTargetView: defaultWhiteView,
      rttTextures: [],
      rttViews: [],
      rttBindGroups: [],
      rttSampleTextures: [],
      rttSampleViews: [],
      rttSampleBindGroups: [],
      rttSampleDims: [],
      rttCaptured: [],
      stagingReadbackBuf: null,
      stagingReadbackBytesPerRow: 0,
      stagingReadbackInFlight: false,
    };

    this.createPsp3dTargets(res, scale, targetWidth, targetHeight);
    this.psp3d = res;
    return res;
  }

  private getPsp3dSampler(res: PspGpu3dResources, texFlags: number): GPUSampler {
    const key = texFlags & 0x07;
    const cached = res.samplerByFlags.get(key);
    if (cached) return cached;
    const modeU: "clamp-to-edge" | "repeat" =
      (key & PSP_TEX_FLAG.CLAMP_U) !== 0 ? "clamp-to-edge" : "repeat";
    const modeV: "clamp-to-edge" | "repeat" =
      (key & PSP_TEX_FLAG.CLAMP_V) !== 0 ? "clamp-to-edge" : "repeat";
    const filter: "nearest" | "linear" =
      (key & PSP_TEX_FLAG.NEAREST) !== 0 ? "nearest" : "linear";
    const created = this.device.createSampler({
      label: `wmul-psp-gu-smp-${key}`,
      magFilter: filter,
      minFilter: filter,
      addressModeU: modeU,
      addressModeV: modeV,
    });
    res.samplerByFlags.set(key, created);
    return created;
  }

  private createPsp3dTargets(
    res: PspGpu3dResources,
    scale: 1 | 2 | 3 | 4,
    width: number,
    height: number,
  ): void {
    const texUsage =
      GPUTextureUsage.RENDER_ATTACHMENT |
      GPUTextureUsage.TEXTURE_BINDING |
      (GPUTextureUsage.COPY_SRC ?? 1) |
      GPUTextureUsage.COPY_DST;

    res.scale = scale;
    res.targetWidth = width;
    res.targetHeight = height;

    res.colorTarget = this.device.createTexture({
      label: `wmul-psp-gu-color-${scale}x`,
      size: [width, height],
      format: "rgba8unorm",
      usage: texUsage,
    });
    res.colorTargetView = res.colorTarget.createView();
    res.overlayBg = this.device.createBindGroup({
      label: `wmul-psp-gu-overlay-bg-${scale}x`,
      layout: res.overlayBindGroupLayout,
      entries: [
        { binding: 0, resource: { buffer: res.overlayUniformBuffer } },
        { binding: 1, resource: this.linearSampler },
        { binding: 2, resource: res.colorTargetView },
      ],
    });

    res.depthTarget = this.device.createTexture({
      label: `wmul-psp-gu-depth-stencil-${scale}x`,
      size: [width, height],
      format: "depth24plus-stencil8",
      usage: GPUTextureUsage.RENDER_ATTACHMENT,
    });
    res.depthTargetView = res.depthTarget.createView();

    res.rttTextures = [];
    res.rttViews = [];
    res.rttBindGroups = [];
    res.rttSampleTextures = [];
    res.rttSampleViews = [];
    res.rttSampleBindGroups = [];
    res.rttSampleDims = [];
    res.rttCaptured = [];
    for (let i = 0; i < PSP_VIRTUAL_RTT_POOL_SIZE; i++) {
      const rtt = this.device.createTexture({
        label: `wmul-psp-rtt-${i + 1}-${scale}x`,
        size: [width, height],
        format: "rgba8unorm",
        usage: texUsage,
      });
      const rttView = rtt.createView();
      const bg = this.createPspTextureBindGroup(
        res,
        this.linearSampler,
        rttView,
        `wmul-psp-rtt-bg-${i + 1}-${scale}x`,
      );
      const sampleTex = this.device.createTexture({
        label: `wmul-psp-rtt-sample-${i + 1}-${width}x${height}`,
        size: [width, height],
        format: "rgba8unorm",
        usage:
          GPUTextureUsage.TEXTURE_BINDING |
          GPUTextureUsage.COPY_DST |
          (GPUTextureUsage.COPY_SRC ?? 1),
      });
      const sampleView = sampleTex.createView();
      const sampleBg = this.createPspTextureBindGroup(
        res,
        this.linearSampler,
        sampleView,
        `wmul-psp-rtt-sample-bg-${i + 1}-${scale}x`,
      );
      res.rttTextures.push(rtt);
      res.rttViews.push(rttView);
      res.rttBindGroups.push(bg);
      res.rttSampleTextures.push(sampleTex);
      res.rttSampleViews.push(sampleView);
      res.rttSampleBindGroups.push(sampleBg);
      res.rttSampleDims.push({ width, height });
      res.rttCaptured.push(false);
    }

    const bpr = Math.ceil((width * 4) / 256) * 256;
    res.stagingReadbackBytesPerRow = bpr;
    res.stagingReadbackInFlight = false;
    res.stagingReadbackBuf = this.device.createBuffer({
      label: `wmul-psp-rtt-staging-${scale}x`,
      size: bpr * height,
      usage: (GPUBufferUsage.MAP_READ ?? 1) | GPUBufferUsage.COPY_DST,
    });
  }

  private rebuildPsp3dTargets(
    res: PspGpu3dResources,
    scale: 1 | 2 | 3 | 4,
    width: number,
    height: number,
  ): void {
    res.colorTarget.destroy();
    res.depthTarget.destroy();
    for (const rtt of res.rttTextures) {
      rtt.destroy();
    }
    for (const sampleTex of res.rttSampleTextures) {
      sampleTex.destroy();
    }
    res.stagingReadbackBuf?.destroy();
    this.createPsp3dTargets(res, scale, width, height);
  }

  private disposePsp3dResources(): void {
    if (!this.psp3d) return;
    this.psp3d.colorTarget.destroy();
    this.psp3d.depthTarget.destroy();
    for (const rtt of this.psp3d.rttTextures) {
      rtt.destroy();
    }
    for (const sampleTex of this.psp3d.rttSampleTextures) {
      sampleTex.destroy();
    }
    this.psp3d.stagingReadbackBuf?.destroy();
    this.psp3d.defaultWhiteTex.destroy();
    this.psp3d.overlayUniformBuffer.destroy();
    this.psp3d.slot0Buffer.destroy();
    this.psp3d.vertexBuffer.destroy();
    this.psp3d.indexBuffer.destroy();
    this.psp3d = null;
  }

  private executePsx3dCommands(
    cmdBytes: Uint8Array,
    scale: 1 | 2 | 3 | 4,
    frameIndex: number,
    t0: number,
  ): Gpu3dExecutionMetrics {
    this.active3dPipeline = ShaderPipelineId.Psx3d;
    const disp = detectPsxDisplayDimensions(cmdBytes);
    const res = this.ensurePsx3dResources(scale, disp.width, disp.height);

    let commandCount = 0;
    let passCount = 0;
    let drawCalls = 0;
    let drawCallsSinceUniform = 0;
    let trianglesSubmitted = 0;
    let texturesUploaded = 0;
    let textureCacheHits = 0;
    let rttCaptures = 0;
    let rttBinds = 0;

    let activeBindGroup: GPUBindGroup = res.defaultWhiteBg;
    let activeIndexFormat: "uint16" | "uint32" = "uint16";
    let activeRenderTargetId = 0;
    let activePipelineFlags = 0;
    let activeViewport = {
      x: 0,
      y: 0,
      width: res.targetWidth,
      height: res.targetHeight,
      minDepth: 0,
      maxDepth: 1,
    };
    let activeScissor: { x: number; y: number; width: number; height: number } | null = null;
    let pendingReadback: {
      rttId: number;
      staging: GPUBuffer;
      bpr: number;
      w: number;
      h: number;
    } | null = null;
    const passRef: { current: GPURenderPassEncoder | null } = { current: null };
    let encoder = this.device.createCommandEncoder({ label: "wmul-psx-3d" });

    const closePassIfOpen = (): void => {
      if (passRef.current) {
        passRef.current.end();
        passRef.current = null;
      }
    };

    const flushEncoderBeforeUniformWrite = (): void => {
      if (drawCallsSinceUniform === 0) return;
      closePassIfOpen();
      this.device.queue.submit([encoder.finish()]);
      encoder = this.device.createCommandEncoder({ label: "wmul-psx-3d-cont" });
      drawCallsSinceUniform = 0;
    };

    const applyStencilRef = (pass: GPURenderPassEncoder, pipeFlags: number): void => {
      const maskCheck = (pipeFlags & PSX_PIPELINE_FLAG.MASK_CHECK) !== 0;
      const forceMask = (pipeFlags & PSX_PIPELINE_FLAG.FORCE_MASK) !== 0;
      const ref = !maskCheck && forceMask ? 1 : 0;
      (pass as unknown as { setStencilReference?: (v: number) => void }).setStencilReference?.(ref);
    };

    const ensurePassOpen = (
      renderTargetId = activeRenderTargetId,
      clearFlags = 0,
      clearRgba = 0xff000000,
      clearDepth = 1.0,
    ): GPURenderPassEncoder => {
      if (passRef.current) return passRef.current;
      const [r, g, b, a] = unpackRgba32ToFloat4(clearRgba);
      const isRtt = renderTargetId >= 1 && renderTargetId <= PSX_VIRTUAL_RTT_POOL_SIZE;
      const colorView = isRtt
        ? (res.rttViews[renderTargetId - 1] ?? res.colorTargetView)
        : res.colorTargetView;
      const pass = encoder.beginRenderPass({
        colorAttachments: [
          {
            view: colorView,
            clearValue: { r, g, b, a },
            loadOp: (clearFlags & 1) !== 0 ? "clear" : "load",
            storeOp: "store",
          },
        ],
        depthStencilAttachment: {
          view: res.depthStencilView,
          depthClearValue: clearDepth,
          depthLoadOp: (clearFlags & 2) !== 0 ? "clear" : "load",
          depthStoreOp: "store",
          stencilClearValue: 0,
          stencilLoadOp: (clearFlags & 2) !== 0 ? "clear" : "load",
          stencilStoreOp: "store",
        },
      });
      pass.setPipeline(this.getPsx3dPipeline(res, GpuPrimitiveTopology.TriangleList, activePipelineFlags));
      pass.setBindGroup(0, activeBindGroup);
      pass.setVertexBuffer?.(0, res.vertexBuffer);
      pass.setViewport(
        activeViewport.x,
        activeViewport.y,
        activeViewport.width,
        activeViewport.height,
        activeViewport.minDepth,
        activeViewport.maxDepth,
      );
      if (activeScissor) {
        pass.setScissorRect?.(
          activeScissor.x,
          activeScissor.y,
          activeScissor.width,
          activeScissor.height,
        );
      }
      applyStencilRef(pass, activePipelineFlags);
      passRef.current = pass;
      return pass;
    };

    const syncUniformBlendAndPassFlags = (pipeFlags: number): void => {
      const view = new DataView(this.psxSlot0Scratch.buffer);
      const blendMode = pipeFlags & PSX_PIPELINE_FLAG.BLEND_MODE_MASK;
      let uFlags = view.getUint32(0, true);
      uFlags &= ~(PSX_3D_FLAG_BIT.OPAQUE_PASS_ONLY | PSX_3D_FLAG_BIT.SEMI_PASS_ONLY);
      if ((pipeFlags & PSX_PIPELINE_FLAG.OPAQUE_ONLY) !== 0) {
        uFlags |= PSX_3D_FLAG_BIT.OPAQUE_PASS_ONLY;
      }
      if ((pipeFlags & PSX_PIPELINE_FLAG.SEMI_ONLY) !== 0) {
        uFlags |= PSX_3D_FLAG_BIT.SEMI_PASS_ONLY;
      }
      view.setUint32(0, uFlags >>> 0, true);
      view.setUint32(8, scale >>> 0, true);
      view.setUint32(12, blendMode >>> 0, true);
      this.device.queue.writeBuffer(res.slot0Buffer, 0, this.psxSlot0Scratch);
    };

    for (const cmd of iterateGpuCommands(cmdBytes)) {
      commandCount++;
      switch (cmd.opcode) {
        case GpuCommandOpcode.BeginPass: {
          closePassIfOpen();
          passCount++;
          activeRenderTargetId = cmd.renderTargetId;
          activeViewport = {
            x: 0,
            y: 0,
            width: res.targetWidth,
            height: res.targetHeight,
            minDepth: 0,
            maxDepth: 1,
          };
          activeScissor = null;
          if (cmd.renderTargetId === 0) {
            this.hasActive3dFrame = true;
          }
          ensurePassOpen(cmd.renderTargetId, cmd.clearFlags, cmd.clearRgba, cmd.clearDepth);
          break;
        }
        case GpuCommandOpcode.EndPass: {
          closePassIfOpen();
          break;
        }
        case GpuCommandOpcode.BindPipeline: {
          if (cmd.flags !== activePipelineFlags) {
            flushEncoderBeforeUniformWrite();
            activePipelineFlags = cmd.flags;
            syncUniformBlendAndPassFlags(activePipelineFlags);
          }
          if (passRef.current) {
            passRef.current.setPipeline(
              this.getPsx3dPipeline(res, GpuPrimitiveTopology.TriangleList, activePipelineFlags),
            );
            applyStencilRef(passRef.current, activePipelineFlags);
          }
          break;
        }
        case GpuCommandOpcode.SetViewport: {
          activeViewport = {
            x: cmd.x * scale,
            y: cmd.y * scale,
            width: Math.max(1, cmd.width * scale),
            height: Math.max(1, cmd.height * scale),
            minDepth: cmd.minDepth,
            maxDepth: cmd.maxDepth,
          };
          const pass = ensurePassOpen();
          pass.setViewport(
            activeViewport.x,
            activeViewport.y,
            activeViewport.width,
            activeViewport.height,
            activeViewport.minDepth,
            activeViewport.maxDepth,
          );
          break;
        }
        case GpuCommandOpcode.SetScissor: {
          const sx = Math.max(0, Math.min(res.targetWidth, cmd.x * scale));
          const sy = Math.max(0, Math.min(res.targetHeight, cmd.y * scale));
          const sw = Math.max(0, Math.min(res.targetWidth - sx, cmd.width * scale));
          const sh = Math.max(0, Math.min(res.targetHeight - sy, cmd.height * scale));
          activeScissor = { x: sx, y: sy, width: sw, height: sh };
          const pass = ensurePassOpen();
          pass.setScissorRect?.(sx, sy, sw, sh);
          break;
        }
        case GpuCommandOpcode.UploadTexture: {
          const cached = this.psxTex3dCache.get(cmd.contentHash);
          if (cached) {
            textureCacheHits++;
          } else {
            texturesUploaded++;
            const tw = Math.max(1, cmd.width);
            const th = Math.max(1, cmd.height);
            const texture = this.device.createTexture({
              label: `wmul-psx-tex-${tw}x${th}`,
              size: [tw, th],
              format: "rgba8unorm",
              usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
            });
            this.device.queue.writeTexture(
              { texture },
              cmd.data as unknown as BufferSource,
              { bytesPerRow: tw * 4, rowsPerImage: th },
              [tw, th],
            );
            const view = texture.createView();
            const sampler = this.getPsx3dSampler(res, cmd.texFlags);
            const bindGroup = this.device.createBindGroup({
              label: "wmul-psx-3d-tex-bg",
              layout: res.bindGroupLayout,
              entries: [
                { binding: 0, resource: { buffer: res.slot0Buffer } },
                { binding: 1, resource: sampler },
                { binding: 2, resource: view },
              ],
            });
            this.psxTex3dCache.set(cmd.contentHash, {
              width: tw,
              height: th,
              texFlags: cmd.texFlags,
              texture,
              view,
              bindGroup,
            });
          }
          break;
        }
        case GpuCommandOpcode.BindTexture: {
          const entry = this.psxTex3dCache.get(cmd.contentHash);
          activeBindGroup = entry ? entry.bindGroup : res.defaultWhiteBg;
          if (passRef.current) {
            passRef.current.setBindGroup(0, activeBindGroup);
          }
          break;
        }
        case GpuCommandOpcode.SetUniforms: {
          if (cmd.slot === 0 && cmd.data.byteLength >= PSX_3D_UNIFORM_SLOT0_BYTES) {
            flushEncoderBeforeUniformWrite();
            this.psxSlot0Scratch.set(cmd.data.subarray(0, PSX_3D_UNIFORM_SLOT0_BYTES));
            const view = new DataView(this.psxSlot0Scratch.buffer);
            let uFlags = view.getUint32(0, true);
            if ((activePipelineFlags & PSX_PIPELINE_FLAG.OPAQUE_ONLY) !== 0) {
              uFlags |= PSX_3D_FLAG_BIT.OPAQUE_PASS_ONLY;
            }
            if ((activePipelineFlags & PSX_PIPELINE_FLAG.SEMI_ONLY) !== 0) {
              uFlags |= PSX_3D_FLAG_BIT.SEMI_PASS_ONLY;
            }
            view.setUint32(0, uFlags >>> 0, true);
            view.setUint32(8, scale >>> 0, true);
            const activeBlend = activePipelineFlags & PSX_PIPELINE_FLAG.BLEND_MODE_MASK;
            if (activeBlend !== 0) {
              view.setUint32(12, activeBlend >>> 0, true);
            }
            this.device.queue.writeBuffer(res.slot0Buffer, 0, this.psxSlot0Scratch);
          }
          break;
        }
        case GpuCommandOpcode.UploadVertices: {
          flushEncoderBeforeUniformWrite();
          const alignedLen = Math.max(4, (cmd.data.byteLength + 3) & ~3);
          if (alignedLen > res.vertexCapacityBytes) {
            res.vertexBuffer.destroy();
            res.vertexCapacityBytes = Math.max(alignedLen, res.vertexCapacityBytes * 2);
            res.vertexBuffer = this.device.createBuffer({
              label: "wmul-psx-3d-vbo",
              size: res.vertexCapacityBytes,
              usage: (GPUBufferUsage.VERTEX ?? 0x20) | GPUBufferUsage.COPY_DST,
            });
          }
          if (cmd.data.byteLength > 0) {
            this.writeBufferAligned4(res.vertexBuffer, cmd.data);
          }
          if (passRef.current) {
            passRef.current.setVertexBuffer?.(0, res.vertexBuffer);
          }
          break;
        }
        case GpuCommandOpcode.UploadIndices: {
          flushEncoderBeforeUniformWrite();
          activeIndexFormat = cmd.indexFormat === GpuIndexFormat.Uint32 ? "uint32" : "uint16";
          const alignedLen = Math.max(4, (cmd.data.byteLength + 3) & ~3);
          if (alignedLen > res.indexCapacityBytes) {
            res.indexBuffer.destroy();
            res.indexCapacityBytes = Math.max(alignedLen, res.indexCapacityBytes * 2);
            res.indexBuffer = this.device.createBuffer({
              label: "wmul-psx-3d-ibo",
              size: res.indexCapacityBytes,
              usage: (GPUBufferUsage.INDEX ?? 0x10) | GPUBufferUsage.COPY_DST,
            });
          }
          if (cmd.data.byteLength > 0) {
            this.writeBufferAligned4(res.indexBuffer, cmd.data);
          }
          if (passRef.current) {
            passRef.current.setIndexBuffer?.(res.indexBuffer, activeIndexFormat);
          }
          break;
        }
        case GpuCommandOpcode.DrawArrays: {
          const pass = ensurePassOpen();
          pass.setPipeline(this.getPsx3dPipeline(res, cmd.topology, activePipelineFlags));
          pass.setBindGroup(0, activeBindGroup);
          pass.setVertexBuffer?.(0, res.vertexBuffer);
          applyStencilRef(pass, activePipelineFlags);
          pass.draw(cmd.vertexCount, 1, cmd.firstVertex, 0);
          drawCalls++;
          drawCallsSinceUniform++;
          trianglesSubmitted += countSubmittedTriangles(cmd.topology, cmd.vertexCount);
          break;
        }
        case GpuCommandOpcode.DrawIndexed: {
          const pass = ensurePassOpen();
          pass.setPipeline(this.getPsx3dPipeline(res, cmd.topology, activePipelineFlags));
          pass.setBindGroup(0, activeBindGroup);
          pass.setVertexBuffer?.(0, res.vertexBuffer);
          pass.setIndexBuffer?.(res.indexBuffer, activeIndexFormat);
          applyStencilRef(pass, activePipelineFlags);
          pass.drawIndexed?.(cmd.indexCount, 1, cmd.firstIndex, cmd.baseVertex, 0);
          drawCalls++;
          drawCallsSinceUniform++;
          trianglesSubmitted += countSubmittedTriangles(cmd.topology, cmd.indexCount);
          break;
        }
        case GpuCommandOpcode.BindVirtualRtt: {
          const rttIdx = resolvePsxRttSlotIndex(cmd.rttId);
          rttBinds++;
          activeBindGroup = res.rttBindGroups[rttIdx] ?? res.defaultWhiteBg;
          if (passRef.current) {
            passRef.current.setBindGroup(0, activeBindGroup);
          }
          break;
        }
        case GpuCommandOpcode.CaptureVirtualRtt: {
          closePassIfOpen();
          const rttIdx = resolvePsxRttSlotIndex(cmd.rttId);
          rttCaptures++;
          const srcTex =
            activeRenderTargetId >= 1 && activeRenderTargetId <= PSX_VIRTUAL_RTT_POOL_SIZE
              ? (res.rttTextures[activeRenderTargetId - 1] ?? res.colorTarget)
              : res.colorTarget;
          const dstTex = res.rttTextures[rttIdx];
          if (dstTex) {
            if (srcTex !== dstTex) {
              encoder.copyTextureToTexture?.(
                { texture: srcTex },
                { texture: dstTex },
                [res.targetWidth, res.targetHeight],
              );
            }
            if (
              (cmd.flags & CAPTURE_RTT_FLAG.ASYNC_CPU_READBACK) !== 0 &&
              !res.stagingReadbackInFlight &&
              res.stagingReadbackBuf &&
              encoder.copyTextureToBuffer
            ) {
              res.stagingReadbackInFlight = true;
              const staging = res.stagingReadbackBuf;
              const bpr = res.stagingReadbackBytesPerRow;
              encoder.copyTextureToBuffer(
                { texture: dstTex },
                { buffer: staging, bytesPerRow: bpr, rowsPerImage: res.targetHeight },
                [res.targetWidth, res.targetHeight],
              );
              pendingReadback = {
                rttId: cmd.rttId,
                staging,
                bpr,
                w: res.targetWidth,
                h: res.targetHeight,
              };
            }
          }
          break;
        }
        default:
          break;
      }
    }

    closePassIfOpen();
    this.device.queue.submit([encoder.finish()]);
    if (pendingReadback) {
      const rb = pendingReadback;
      this.rttReadback.scheduleReadback(rb.rttId, frameIndex, scale, rb.w, rb.h, async () => {
        try {
          if (
            this.psx3d?.stagingReadbackBuf !== rb.staging ||
            !rb.staging.mapAsync ||
            !rb.staging.getMappedRange ||
            !rb.staging.unmap
          ) {
            return null;
          }
          const mapReadMode = typeof GPUMapMode !== "undefined" ? GPUMapMode.READ : 1;
          await rb.staging.mapAsync(mapReadMode);
          if (this.psx3d?.stagingReadbackBuf !== rb.staging) {
            return null;
          }
          try {
            const mapped = new Uint8Array(rb.staging.getMappedRange());
            const tight = new Uint8Array(rb.w * rb.h * 4);
            const rowBytes = rb.w * 4;
            for (let y = 0; y < rb.h; y++) {
              tight.set(mapped.subarray(y * rb.bpr, y * rb.bpr + rowBytes), y * rowBytes);
            }
            return tight;
          } finally {
            rb.staging.unmap();
          }
        } finally {
          if (this.psx3d && this.psx3d.stagingReadbackBuf === rb.staging) {
            this.psx3d.stagingReadbackInFlight = false;
          }
        }
      });
    }

    const metrics: Gpu3dExecutionMetrics = {
      backend: "webgpu",
      internalScale: scale,
      targetWidth: res.targetWidth,
      targetHeight: res.targetHeight,
      commandCount,
      passCount,
      drawCalls,
      trianglesSubmitted,
      texturesUploaded,
      textureCacheHits,
      textureCacheSize: this.psxTex3dCache.size,
      rttCaptures,
      rttBinds,
      gpuMs: performance.now() - t0,
    };
    this.last3dMetrics = metrics;
    return metrics;
  }

  private ensurePsx3dResources(
    scale: 1 | 2 | 3 | 4,
    baseWidth: number,
    baseHeight: number,
  ): PsxGpu3dResources {
    const targetWidth = baseWidth * scale;
    const targetHeight = baseHeight * scale;

    if (
      this.psx3d &&
      this.psx3d.scale === scale &&
      this.psx3d.baseWidth === baseWidth &&
      this.psx3d.baseHeight === baseHeight
    ) {
      return this.psx3d;
    }

    if (this.psx3d) {
      this.rebuildPsx3dTargets(this.psx3d, scale, baseWidth, baseHeight, targetWidth, targetHeight);
      return this.psx3d;
    }

    const bindGroupLayout = this.device.createBindGroupLayout({
      label: "wmul-psx-3d-bgl",
      entries: [
        {
          binding: 0,
          visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT,
          buffer: { type: "uniform" },
        },
        {
          binding: 1,
          visibility: GPUShaderStage.FRAGMENT,
          sampler: { type: "filtering" },
        },
        {
          binding: 2,
          visibility: GPUShaderStage.FRAGMENT,
          texture: { sampleType: "float" },
        },
      ],
    });

    const pipelineLayout = this.device.createPipelineLayout({
      label: "wmul-psx-3d-pl",
      bindGroupLayouts: [bindGroupLayout],
    });

    const shaderModule = this.device.createShaderModule({
      label: "wmul-shader-psx-3d",
      code: PSX_3D_WGSL,
    });

    const overlayBindGroupLayout = this.device.createBindGroupLayout({
      label: "wmul-psx-3d-overlay-bgl",
      entries: [
        {
          binding: 0,
          visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT,
          buffer: { type: "uniform" },
        },
        {
          binding: 1,
          visibility: GPUShaderStage.FRAGMENT,
          sampler: { type: "filtering" },
        },
        {
          binding: 2,
          visibility: GPUShaderStage.FRAGMENT,
          texture: { sampleType: "float" },
        },
      ],
    });
    const overlayPipelineLayout = this.device.createPipelineLayout({
      label: "wmul-psx-3d-overlay-pl-layout",
      bindGroupLayouts: [overlayBindGroupLayout],
    });
    const compositeMod = this.device.createShaderModule({
      label: "wmul-psx-3d-overlay",
      code: PSX_3D_COMPOSITE_WGSL,
    });
    const overlayPipeline = this.device.createRenderPipeline({
      label: "wmul-psx-3d-overlay-pl",
      layout: overlayPipelineLayout,
      vertex: { module: compositeMod, entryPoint: "vs_main" },
      fragment: {
        module: compositeMod,
        entryPoint: "fs_main",
        targets: [{ format: this.format }],
      },
      primitive: { topology: "triangle-list" },
    });

    const slot0Buffer = this.device.createBuffer({
      label: "wmul-psx-3d-slot0",
      size: PSX_3D_UNIFORM_SLOT0_BYTES,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    packPsx3dUniformSlot0(createDefaultPsx3dSlot0(scale, baseWidth, baseHeight), this.psxSlot0Scratch);
    this.device.queue.writeBuffer(slot0Buffer, 0, this.psxSlot0Scratch);

    const samplerDefault = this.device.createSampler({
      label: "wmul-psx-3d-smp-0",
      magFilter: "nearest",
      minFilter: "nearest",
      addressModeU: "clamp-to-edge",
      addressModeV: "clamp-to-edge",
    });
    const samplerByFlags = new Map<number, GPUSampler>([[0, samplerDefault]]);

    const defaultWhiteTex = this.device.createTexture({
      label: "wmul-psx-3d-white",
      size: [1, 1],
      format: "rgba8unorm",
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
    });
    this.device.queue.writeTexture(
      { texture: defaultWhiteTex },
      new Uint8Array([255, 255, 255, 255]),
      { bytesPerRow: 4, rowsPerImage: 1 },
      [1, 1],
    );
    const defaultWhiteBg = this.device.createBindGroup({
      label: "wmul-psx-3d-white-bg",
      layout: bindGroupLayout,
      entries: [
        { binding: 0, resource: { buffer: slot0Buffer } },
        { binding: 1, resource: samplerDefault },
        { binding: 2, resource: defaultWhiteTex.createView() },
      ],
    });

    const initialVboBytes = 128 * 1024;
    const initialIboBytes = 32 * 1024;
    const vertexBuffer = this.device.createBuffer({
      label: "wmul-psx-3d-vbo",
      size: initialVboBytes,
      usage: (GPUBufferUsage.VERTEX ?? 0x20) | GPUBufferUsage.COPY_DST,
    });
    const indexBuffer = this.device.createBuffer({
      label: "wmul-psx-3d-ibo",
      size: initialIboBytes,
      usage: (GPUBufferUsage.INDEX ?? 0x10) | GPUBufferUsage.COPY_DST,
    });

    const overlayUniformBuffer = this.device.createBuffer({
      label: "wmul-psx-3d-overlay-uniforms",
      size: UNIFORM_BUFFER_BYTES,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });

    const res: PsxGpu3dResources = {
      bindGroupLayout,
      pipelineLayout,
      shaderModule,
      pipelineCache: new Map<number, GPURenderPipeline>(),
      slot0Buffer,
      samplerDefault,
      samplerByFlags,
      defaultWhiteTex,
      defaultWhiteBg,
      overlayBindGroupLayout,
      overlayPipelineLayout,
      overlayPipeline,
      overlayUniformBuffer,
      vertexBuffer,
      vertexCapacityBytes: initialVboBytes,
      indexBuffer,
      indexCapacityBytes: initialIboBytes,
      scale,
      baseWidth,
      baseHeight,
      targetWidth,
      targetHeight,
      colorTarget: defaultWhiteTex,
      colorTargetView: defaultWhiteTex.createView(),
      overlayBg: defaultWhiteBg,
      depthStencilTarget: defaultWhiteTex,
      depthStencilView: defaultWhiteTex.createView(),
      rttTextures: [],
      rttViews: [],
      rttBindGroups: [],
      stagingReadbackBuf: null,
      stagingReadbackBytesPerRow: 0,
      stagingReadbackInFlight: false,
    };

    this.createPsx3dTargets(res, scale, baseWidth, baseHeight, targetWidth, targetHeight);
    this.psx3d = res;
    return res;
  }

  private getPsx3dPipeline(
    res: PsxGpu3dResources,
    topology: GpuPrimitiveTopology,
    pipeFlags: number,
  ): GPURenderPipeline {
    const blendMode = pipeFlags & PSX_PIPELINE_FLAG.BLEND_MODE_MASK;
    const maskCheck = (pipeFlags & PSX_PIPELINE_FLAG.MASK_CHECK) !== 0;
    const forceMask = (pipeFlags & PSX_PIPELINE_FLAG.FORCE_MASK) !== 0;
    const depthTest = (pipeFlags & PSX_PIPELINE_FLAG.DEPTH_TEST) !== 0;
    const key =
      ((topology & 7) << 8) |
      blendMode |
      (maskCheck ? 8 : 0) |
      (forceMask ? 16 : 0) |
      (depthTest ? 32 : 0);

    const cached = res.pipelineCache.get(key);
    if (cached) return cached;

    let gpuTopology: "triangle-list" | "triangle-strip" | "line-list" | "line-strip" | "point-list" =
      "triangle-list";
    switch (topology) {
      case GpuPrimitiveTopology.TriangleStrip:
        gpuTopology = "triangle-strip";
        break;
      case GpuPrimitiveTopology.LineList:
        gpuTopology = "line-list";
        break;
      case GpuPrimitiveTopology.LineStrip:
        gpuTopology = "line-strip";
        break;
      case GpuPrimitiveTopology.PointList:
        gpuTopology = "point-list";
        break;
      default:
        gpuTopology = "triangle-list";
        break;
    }

    let blend: GPUBlendState | undefined;
    if (blendMode === PSX_BLEND_MODE.HALF_ADD) {
      blend = {
        color: { srcFactor: "one", dstFactor: "one-minus-src-alpha", operation: "add" },
        alpha: { srcFactor: "one", dstFactor: "one-minus-src-alpha", operation: "add" },
      };
    } else if (blendMode === PSX_BLEND_MODE.ADD || blendMode === PSX_BLEND_MODE.ADD_QUARTER) {
      blend = {
        color: { srcFactor: "one", dstFactor: "one-minus-src-alpha", operation: "add" },
        alpha: { srcFactor: "zero", dstFactor: "one", operation: "add" },
      };
    } else if (blendMode === PSX_BLEND_MODE.SUBTRACT) {
      blend = {
        color: { srcFactor: "one", dstFactor: "one", operation: "reverse-subtract" },
        alpha: { srcFactor: "zero", dstFactor: "one", operation: "add" },
      };
    }

    const stencilFace: GPUStencilFaceState = {
      compare: maskCheck ? "equal" : "always",
      failOp: "keep",
      depthFailOp: "keep",
      passOp: forceMask ? (maskCheck ? "increment-clamp" : "replace") : "keep",
    };

    const vertexBuffers: GPUVertexBufferLayout[] = [
      {
        arrayStride: PSX_3D_VERTEX_STRIDE_BYTES,
        stepMode: "vertex",
        attributes: [
          { shaderLocation: 0, offset: 0, format: "float32x4" },
          { shaderLocation: 1, offset: 16, format: "float32x4" },
          { shaderLocation: 2, offset: 32, format: "float32x2" },
          { shaderLocation: 3, offset: 40, format: "float32x2" },
        ],
      },
    ];

    const created = this.device.createRenderPipeline({
      label: `wmul-psx-3d-pl-${key}`,
      layout: res.pipelineLayout,
      vertex: { module: res.shaderModule, entryPoint: "vs_psx_3d", buffers: vertexBuffers },
      fragment: {
        module: res.shaderModule,
        entryPoint: "fs_psx_3d",
        targets: [blend ? { format: "rgba8unorm", blend } : { format: "rgba8unorm" }],
      },
      primitive: { topology: gpuTopology, cullMode: "none" },
      depthStencil: {
        format: "depth24plus-stencil8",
        depthWriteEnabled: depthTest,
        depthCompare: depthTest ? "less-equal" : "always",
        stencilReadMask: 0x01,
        stencilWriteMask: forceMask ? 0x01 : 0x00,
        stencilFront: stencilFace,
        stencilBack: stencilFace,
      },
    });
    res.pipelineCache.set(key, created);
    return created;
  }

  private getPsx3dSampler(res: PsxGpu3dResources, texFlags: number): GPUSampler {
    const key = texFlags & 0x07;
    const cached = res.samplerByFlags.get(key);
    if (cached) return cached;
    const modeU: "clamp-to-edge" | "repeat" =
      (key & PSX_TEX_FLAG.REPEAT_U) !== 0 ? "repeat" : "clamp-to-edge";
    const modeV: "clamp-to-edge" | "repeat" =
      (key & PSX_TEX_FLAG.REPEAT_V) !== 0 ? "repeat" : "clamp-to-edge";
    const filter: "nearest" | "linear" =
      (key & PSX_TEX_FLAG.LINEAR) !== 0 ? "linear" : "nearest";
    const created = this.device.createSampler({
      label: `wmul-psx-3d-smp-${key}`,
      magFilter: filter,
      minFilter: filter,
      addressModeU: modeU,
      addressModeV: modeV,
    });
    res.samplerByFlags.set(key, created);
    return created;
  }

  private createPsx3dTargets(
    res: PsxGpu3dResources,
    scale: 1 | 2 | 3 | 4,
    baseWidth: number,
    baseHeight: number,
    width: number,
    height: number,
  ): void {
    const texUsage =
      GPUTextureUsage.RENDER_ATTACHMENT |
      GPUTextureUsage.TEXTURE_BINDING |
      (GPUTextureUsage.COPY_SRC ?? 1) |
      GPUTextureUsage.COPY_DST;

    res.scale = scale;
    res.baseWidth = baseWidth;
    res.baseHeight = baseHeight;
    res.targetWidth = width;
    res.targetHeight = height;

    res.colorTarget = this.device.createTexture({
      label: `wmul-psx-3d-color-${width}x${height}`,
      size: [width, height],
      format: "rgba8unorm",
      usage: texUsage,
    });
    res.colorTargetView = res.colorTarget.createView();
    res.overlayBg = this.device.createBindGroup({
      label: `wmul-psx-3d-overlay-bg-${width}x${height}`,
      layout: res.overlayBindGroupLayout,
      entries: [
        { binding: 0, resource: { buffer: res.overlayUniformBuffer } },
        { binding: 1, resource: this.linearSampler },
        { binding: 2, resource: res.colorTargetView },
      ],
    });

    res.depthStencilTarget = this.device.createTexture({
      label: `wmul-psx-3d-depth-${width}x${height}`,
      size: [width, height],
      format: "depth24plus-stencil8",
      usage: GPUTextureUsage.RENDER_ATTACHMENT,
    });
    res.depthStencilView = res.depthStencilTarget.createView();

    res.rttTextures = [];
    res.rttViews = [];
    res.rttBindGroups = [];
    for (let i = 0; i < PSX_VIRTUAL_RTT_POOL_SIZE; i++) {
      const rtt = this.device.createTexture({
        label: `wmul-psx-rtt-${i + 1}-${width}x${height}`,
        size: [width, height],
        format: "rgba8unorm",
        usage: texUsage,
      });
      const rttView = rtt.createView();
      const bg = this.device.createBindGroup({
        label: `wmul-psx-rtt-bg-${i + 1}-${width}x${height}`,
        layout: res.bindGroupLayout,
        entries: [
          { binding: 0, resource: { buffer: res.slot0Buffer } },
          { binding: 1, resource: this.nearestSampler },
          { binding: 2, resource: rttView },
        ],
      });
      res.rttTextures.push(rtt);
      res.rttViews.push(rttView);
      res.rttBindGroups.push(bg);
    }

    const bpr = Math.ceil((width * 4) / 256) * 256;
    res.stagingReadbackBytesPerRow = bpr;
    res.stagingReadbackInFlight = false;
    res.stagingReadbackBuf = this.device.createBuffer({
      label: `wmul-psx-rtt-staging-${width}x${height}`,
      size: bpr * height,
      usage: (GPUBufferUsage.MAP_READ ?? 1) | GPUBufferUsage.COPY_DST,
    });
  }

  private rebuildPsx3dTargets(
    res: PsxGpu3dResources,
    scale: 1 | 2 | 3 | 4,
    baseWidth: number,
    baseHeight: number,
    width: number,
    height: number,
  ): void {
    res.colorTarget.destroy();
    res.depthStencilTarget.destroy();
    for (const rtt of res.rttTextures) {
      rtt.destroy();
    }
    res.stagingReadbackBuf?.destroy();
    this.createPsx3dTargets(res, scale, baseWidth, baseHeight, width, height);
  }

  private disposePsx3dResources(): void {
    if (!this.psx3d) return;
    this.psx3d.colorTarget.destroy();
    this.psx3d.depthStencilTarget.destroy();
    for (const rtt of this.psx3d.rttTextures) {
      rtt.destroy();
    }
    this.psx3d.stagingReadbackBuf?.destroy();
    this.psx3d.defaultWhiteTex.destroy();
    this.psx3d.overlayUniformBuffer.destroy();
    this.psx3d.slot0Buffer.destroy();
    this.psx3d.vertexBuffer.destroy();
    this.psx3d.indexBuffer.destroy();
    this.psx3d.pipelineCache.clear();
    this.psx3d = null;
  }

  /**
   * Executes a locked `WGP1` v1 `SHADER_N64_RDP` (`ShaderPipelineId.N64Rdp = 4`) stream on WebGPU:
   * - When `BindPipeline(4, flags)` bit 0 (`COMPUTE_LLE`) is set AND `SetUniforms(slot = 4)` carries
   *   a valid `"RDP1"` command list, dispatches `n64_rdp_lle.compute.wgsl` directly into GPU-resident
   *   Virtual RDRAM buffers at `1x` native or `2x`/`3x`/`4x` compute supersampling (plus Slot 5 TMEM).
   * - Otherwise renders the HLE `SHADER_N64_RDP` vertex/fragment pipeline (`48`-byte vertices,
   *   `96`-byte Slot 0 uniform, 64-bit `TextureHashCache`, 8 Virtual RTTs + async 1-frame readback).
   */
  private executeN64RdpCommands(
    cmdBytes: Uint8Array,
    scale: 1 | 2 | 3 | 4,
    frameIndex: number,
    t0: number,
  ): Gpu3dExecutionMetrics {
    this.active3dPipeline = ShaderPipelineId.N64Rdp;
    const disp = detectN64DisplayDimensions(cmdBytes);
    const res = this.ensureN64RdpResources(scale, disp.width, disp.height);

    // Pre-scan for BindPipeline(4, flags), Slot 4 "RDP1" LLE payload, and Slot 5 K×4096 B TMEM
    let probedBindFlags = 0;
    let rdp1Bytes: Uint8Array | null = null;
    let tmemBytes: Uint8Array | null = null;
    let totalCommands = 0;
    let totalPasses = 0;
    for (const cmd of iterateGpuCommands(cmdBytes)) {
      totalCommands++;
      if (cmd.opcode === GpuCommandOpcode.BeginPass) {
        totalPasses++;
      } else if (
        cmd.opcode === GpuCommandOpcode.BindPipeline &&
        cmd.pipelineId === ShaderPipelineId.N64Rdp
      ) {
        probedBindFlags = cmd.flags;
      } else if (cmd.opcode === GpuCommandOpcode.SetUniforms) {
        if (cmd.slot === N64_RDP_LLE_SLOT && isValidN64Rdp1Payload(cmd.data)) {
          rdp1Bytes = cmd.data;
        } else if (cmd.slot === N64_RDP_TMEM_SLOT && cmd.data.byteLength >= N64_RDP_TMEM_BYTES) {
          const snapBytes =
            Math.floor(cmd.data.byteLength / N64_RDP_TMEM_BYTES) * N64_RDP_TMEM_BYTES;
          tmemBytes = cmd.data.subarray(0, snapBytes);
        }
      }
    }

    const viAaBit =
      (probedBindFlags & N64_PIPELINE_FLAG.VI_AA_DIVOT) !== 0 || this.calibration.viAaDivot === true
        ? 1
        : 0;
    const viGammaBit =
      (probedBindFlags & N64_PIPELINE_FLAG.VI_GAMMA) !== 0 || this.calibration.viGamma === true
        ? 2
        : 0;
    this.n64ViMode = (viAaBit | viGammaBit) >>> 0;

    // 1. WebGPU Compute Parallel LLE RDP Path
    const preferComputeLle = (probedBindFlags & N64_PIPELINE_FLAG.COMPUTE_LLE) !== 0;
    if (
      preferComputeLle &&
      rdp1Bytes !== null &&
      res.computeAvailable &&
      res.computePipeline &&
      res.computeDispatchUniformBuffer &&
      res.tmemBuffer &&
      res.rdramColorBuffer &&
      res.rdramZBuffer
    ) {
      if (tmemBytes) {
        let needRebindTmem = tmemBytes.byteLength !== res.tmemBoundBytes;
        if (tmemBytes.byteLength > res.tmemCapacityBytes) {
          res.tmemBuffer.destroy();
          res.tmemCapacityBytes = Math.max(
            tmemBytes.byteLength,
            res.tmemCapacityBytes * 2,
            N64_RDP_TMEM_BYTES,
          );
          res.tmemBuffer = this.device.createBuffer({
            label: "wmul-n64-rdp-tmem",
            size: res.tmemCapacityBytes,
            usage: (GPUBufferUsage.STORAGE ?? 0x80) | GPUBufferUsage.COPY_DST,
          });
          needRebindTmem = true;
        }
        if (needRebindTmem) {
          res.tmemBoundBytes = tmemBytes.byteLength;
          this.rebuildN64ComputeBindGroup(res);
        }
        this.device.queue.writeBuffer(
          res.tmemBuffer,
          0,
          tmemBytes as unknown as BufferSource,
        );
      }

      const alignedCmdBytes = Math.max(64, (rdp1Bytes.byteLength + 3) & ~3);
      if (!res.rdpCmdBuffer || alignedCmdBytes > res.rdpCmdCapacityBytes) {
        res.rdpCmdBuffer?.destroy();
        res.rdpCmdCapacityBytes = Math.max(alignedCmdBytes, res.rdpCmdCapacityBytes * 2, 65536);
        res.rdpCmdBuffer = this.device.createBuffer({
          label: "wmul-n64-rdp-lle-cmds",
          size: res.rdpCmdCapacityBytes,
          usage: (GPUBufferUsage.STORAGE ?? 0x80) | GPUBufferUsage.COPY_DST,
        });
        this.rebuildN64ComputeBindGroup(res);
      }

      // Copy and ensure header flags bits 0..3 reflect active compute supersampling scale
      const patched = new Uint8Array(alignedCmdBytes);
      patched.set(rdp1Bytes);
      const patchedView = new DataView(patched.buffer);
      const curFlags = patchedView.getUint32(28, true);
      patchedView.setUint32(28, ((curFlags & ~0x0f) | (scale & 0x0f)) >>> 0, true);
      const rdpCmdCount = patchedView.getUint32(4, true);
      this.device.queue.writeBuffer(res.rdpCmdBuffer, 0, patched);

      const dispatchCfg = new Uint32Array([
        res.targetWidth >>> 0,
        res.targetHeight >>> 0,
        res.rdramRowStridePx >>> 0,
        scale >>> 0,
      ]);
      this.device.queue.writeBuffer(res.computeDispatchUniformBuffer, 0, dispatchCfg);

      const encoder = this.device.createCommandEncoder({ label: "wmul-n64-rdp-lle-enc" });
      if (res.computeBindGroup && encoder.beginComputePass) {
        const cpass = encoder.beginComputePass({ label: "wmul-n64-rdp-lle-pass" });
        cpass.setPipeline(res.computePipeline);
        cpass.setBindGroup(0, res.computeBindGroup);
        cpass.dispatchWorkgroups(
          Math.ceil(res.targetWidth / 8),
          Math.ceil(res.targetHeight / 8),
          1,
        );
        cpass.end();
      }
      encoder.copyBufferToTexture?.(
        {
          buffer: res.rdramColorBuffer,
          bytesPerRow: res.rdramRowStridePx * 4,
          rowsPerImage: res.targetHeight,
        },
        { texture: res.colorTarget },
        [res.targetWidth, res.targetHeight],
      );
      this.device.queue.submit([encoder.finish()]);
      this.hasActive3dFrame = true;

      const metrics: Gpu3dExecutionMetrics = {
        backend: "webgpu",
        internalScale: scale,
        targetWidth: res.targetWidth,
        targetHeight: res.targetHeight,
        commandCount: totalCommands,
        passCount: Math.max(1, totalPasses),
        drawCalls: Math.max(1, rdpCmdCount > 0 ? 1 : 0),
        trianglesSubmitted: 0,
        texturesUploaded: 0,
        textureCacheHits: 0,
        textureCacheSize: this.n64Tex3dCache.size,
        rttCaptures: 0,
        rttBinds: 0,
        gpuMs: performance.now() - t0,
        computeLleDispatched: true,
      };
      this.last3dMetrics = metrics;
      return metrics;
    }

    // 2. WebGPU HLE SHADER_N64_RDP Vertex/Fragment Path + Virtual RTT
    let commandCount = 0;
    let passCount = 0;
    let drawCalls = 0;
    let trianglesSubmitted = 0;
    let texturesUploaded = 0;
    let textureCacheHits = 0;
    let rttCaptures = 0;
    let rttBinds = 0;

    let activeBindGroup: GPUBindGroup = res.defaultWhiteBg;
    let activeIndexFormat: "uint16" | "uint32" = "uint16";
    let activeRenderTargetId = 0;
    let activeViewport = {
      x: 0,
      y: 0,
      width: res.targetWidth,
      height: res.targetHeight,
      minDepth: 0,
      maxDepth: 1,
    };
    let activeScissor: { x: number; y: number; width: number; height: number } | null = null;
    let drawCallsSinceUniform = 0;
    let encoder = this.device.createCommandEncoder({ label: "wmul-n64-hle-enc" });
    const passRef: { current: GPURenderPassEncoder | null } = { current: null };
    let pendingReadback: {
      rttId: number;
      staging: GPUBuffer;
      bpr: number;
      w: number;
      h: number;
    } | null = null;

    const closePassIfOpen = (): void => {
      if (passRef.current) {
        passRef.current.end();
        passRef.current = null;
      }
    };

    const flushEncoderBeforeUniformWrite = (): void => {
      if (drawCallsSinceUniform === 0) return;
      closePassIfOpen();
      this.device.queue.submit([encoder.finish()]);
      encoder = this.device.createCommandEncoder({ label: "wmul-n64-hle-batch" });
      drawCallsSinceUniform = 0;
    };

    const resolveTargetView = (rtId: number): GPUTextureView => {
      if (rtId >= 1 && rtId <= N64_VIRTUAL_RTT_POOL_SIZE) {
        return res.rttViews[rtId - 1] ?? res.colorTargetView;
      }
      return res.colorTargetView;
    };

    const ensurePassOpen = (
      rtId = activeRenderTargetId,
      clearFlags = 0,
      clearRgba = 0,
      clearDepth = 1.0,
    ): GPURenderPassEncoder => {
      if (passRef.current) return passRef.current;
      const [cr, cg, cb, ca] = unpackRgba32ToFloat4(clearRgba);
      const pass = encoder.beginRenderPass({
        colorAttachments: [
          {
            view: resolveTargetView(rtId),
            clearValue: { r: cr, g: cg, b: cb, a: ca },
            loadOp: (clearFlags & 1) !== 0 ? "clear" : "load",
            storeOp: "store",
          },
        ],
        depthStencilAttachment: {
          view: res.depthTargetView,
          depthClearValue: clearDepth,
          depthLoadOp: (clearFlags & 2) !== 0 ? "clear" : "load",
          depthStoreOp: "store",
        },
      });
      pass.setPipeline(this.getN64HlePipeline(res, GpuPrimitiveTopology.TriangleList));
      pass.setBindGroup(0, activeBindGroup);
      pass.setVertexBuffer?.(0, res.vertexBuffer);
      pass.setIndexBuffer?.(res.indexBuffer, activeIndexFormat);
      pass.setViewport(
        activeViewport.x,
        activeViewport.y,
        activeViewport.width,
        activeViewport.height,
        activeViewport.minDepth,
        activeViewport.maxDepth,
      );
      if (activeScissor) {
        pass.setScissorRect?.(
          activeScissor.x,
          activeScissor.y,
          activeScissor.width,
          activeScissor.height,
        );
      }
      passRef.current = pass;
      return pass;
    };

    for (const cmd of iterateGpuCommands(cmdBytes)) {
      commandCount++;
      switch (cmd.opcode) {
        case GpuCommandOpcode.BeginPass: {
          closePassIfOpen();
          passCount++;
          activeRenderTargetId = cmd.renderTargetId;
          activeViewport = {
            x: 0,
            y: 0,
            width: res.targetWidth,
            height: res.targetHeight,
            minDepth: 0,
            maxDepth: 1,
          };
          activeScissor = null;
          if (cmd.renderTargetId === 0) {
            this.hasActive3dFrame = true;
          }
          ensurePassOpen(cmd.renderTargetId, cmd.clearFlags, cmd.clearRgba, cmd.clearDepth);
          break;
        }
        case GpuCommandOpcode.EndPass: {
          closePassIfOpen();
          break;
        }
        case GpuCommandOpcode.BindPipeline: {
          if (passRef.current) {
            passRef.current.setPipeline(
              this.getN64HlePipeline(res, GpuPrimitiveTopology.TriangleList),
            );
          }
          break;
        }
        case GpuCommandOpcode.SetViewport: {
          activeViewport = {
            x: cmd.x * scale,
            y: cmd.y * scale,
            width: Math.max(1, cmd.width * scale),
            height: Math.max(1, cmd.height * scale),
            minDepth: cmd.minDepth,
            maxDepth: cmd.maxDepth,
          };
          const pass = ensurePassOpen();
          pass.setViewport(
            activeViewport.x,
            activeViewport.y,
            activeViewport.width,
            activeViewport.height,
            activeViewport.minDepth,
            activeViewport.maxDepth,
          );
          break;
        }
        case GpuCommandOpcode.SetScissor: {
          const sx = Math.max(0, Math.min(res.targetWidth, cmd.x * scale));
          const sy = Math.max(0, Math.min(res.targetHeight, cmd.y * scale));
          const sw = Math.max(0, Math.min(res.targetWidth - sx, cmd.width * scale));
          const sh = Math.max(0, Math.min(res.targetHeight - sy, cmd.height * scale));
          activeScissor = { x: sx, y: sy, width: sw, height: sh };
          const pass = ensurePassOpen();
          pass.setScissorRect?.(sx, sy, sw, sh);
          break;
        }
        case GpuCommandOpcode.UploadTexture: {
          const cached = this.n64Tex3dCache.get(cmd.contentHash);
          if (cached) {
            textureCacheHits++;
          } else {
            texturesUploaded++;
            const tw = Math.max(1, cmd.width);
            const th = Math.max(1, cmd.height);
            const texture = this.device.createTexture({
              label: `wmul-n64-tex-${tw}x${th}`,
              size: [tw, th],
              format: "rgba8unorm",
              usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
            });
            this.device.queue.writeTexture(
              { texture },
              cmd.data as unknown as BufferSource,
              { bytesPerRow: tw * 4, rowsPerImage: th },
              [tw, th],
            );
            const view = texture.createView();
            const sampler = this.getN64RdpSampler(res, cmd.texFlags);
            const bindGroup = this.device.createBindGroup({
              label: "wmul-n64-tex-bg",
              layout: res.bindGroupLayout,
              entries: [
                { binding: 0, resource: { buffer: res.slot0Buffer } },
                { binding: 1, resource: sampler },
                { binding: 2, resource: view },
              ],
            });
            this.n64Tex3dCache.set(cmd.contentHash, {
              width: tw,
              height: th,
              texFlags: cmd.texFlags,
              texture,
              view,
              bindGroup,
            });
          }
          break;
        }
        case GpuCommandOpcode.BindTexture: {
          const entry = this.n64Tex3dCache.get(cmd.contentHash);
          activeBindGroup = entry ? entry.bindGroup : res.defaultWhiteBg;
          if (passRef.current) {
            passRef.current.setBindGroup(0, activeBindGroup);
          }
          break;
        }
        case GpuCommandOpcode.SetUniforms: {
          if (cmd.slot === 0 && cmd.data.byteLength >= N64_RDP_UNIFORM_SLOT0_BYTES) {
            flushEncoderBeforeUniformWrite();
            this.n64Slot0Scratch.set(cmd.data.subarray(0, N64_RDP_UNIFORM_SLOT0_BYTES));
            this.device.queue.writeBuffer(res.slot0Buffer, 0, this.n64Slot0Scratch);
          }
          break;
        }
        case GpuCommandOpcode.UploadVertices: {
          flushEncoderBeforeUniformWrite();
          const alignedLen = Math.max(4, (cmd.data.byteLength + 3) & ~3);
          if (alignedLen > res.vertexCapacityBytes) {
            res.vertexBuffer.destroy();
            res.vertexCapacityBytes = Math.max(alignedLen, res.vertexCapacityBytes * 2);
            res.vertexBuffer = this.device.createBuffer({
              label: "wmul-n64-vbo",
              size: res.vertexCapacityBytes,
              usage: (GPUBufferUsage.VERTEX ?? 0x20) | GPUBufferUsage.COPY_DST,
            });
          }
          if (cmd.data.byteLength > 0) {
            this.writeBufferAligned4(res.vertexBuffer, cmd.data);
          }
          if (passRef.current) {
            passRef.current.setVertexBuffer?.(0, res.vertexBuffer);
          }
          break;
        }
        case GpuCommandOpcode.UploadIndices: {
          flushEncoderBeforeUniformWrite();
          activeIndexFormat = cmd.indexFormat === GpuIndexFormat.Uint32 ? "uint32" : "uint16";
          const alignedLen = Math.max(4, (cmd.data.byteLength + 3) & ~3);
          if (alignedLen > res.indexCapacityBytes) {
            res.indexBuffer.destroy();
            res.indexCapacityBytes = Math.max(alignedLen, res.indexCapacityBytes * 2);
            res.indexBuffer = this.device.createBuffer({
              label: "wmul-n64-ibo",
              size: res.indexCapacityBytes,
              usage: (GPUBufferUsage.INDEX ?? 0x10) | GPUBufferUsage.COPY_DST,
            });
          }
          if (cmd.data.byteLength > 0) {
            this.writeBufferAligned4(res.indexBuffer, cmd.data);
          }
          if (passRef.current) {
            passRef.current.setIndexBuffer?.(res.indexBuffer, activeIndexFormat);
          }
          break;
        }
        case GpuCommandOpcode.DrawArrays: {
          const pass = ensurePassOpen();
          pass.setPipeline(this.getN64HlePipeline(res, cmd.topology));
          pass.setBindGroup(0, activeBindGroup);
          pass.setVertexBuffer?.(0, res.vertexBuffer);
          pass.draw(cmd.vertexCount, 1, cmd.firstVertex, 0);
          drawCalls++;
          drawCallsSinceUniform++;
          trianglesSubmitted += countSubmittedTriangles(cmd.topology, cmd.vertexCount);
          break;
        }
        case GpuCommandOpcode.DrawIndexed: {
          const pass = ensurePassOpen();
          pass.setPipeline(this.getN64HlePipeline(res, cmd.topology));
          pass.setBindGroup(0, activeBindGroup);
          pass.setVertexBuffer?.(0, res.vertexBuffer);
          pass.setIndexBuffer?.(res.indexBuffer, activeIndexFormat);
          pass.drawIndexed?.(cmd.indexCount, 1, cmd.firstIndex, cmd.baseVertex, 0);
          drawCalls++;
          drawCallsSinceUniform++;
          trianglesSubmitted += countSubmittedTriangles(cmd.topology, cmd.indexCount);
          break;
        }
        case GpuCommandOpcode.BindVirtualRtt: {
          const rttIdx = resolveN64RttSlotIndex(cmd.rttId);
          rttBinds++;
          activeBindGroup = res.rttBindGroups[rttIdx] ?? res.defaultWhiteBg;
          if (passRef.current) {
            passRef.current.setBindGroup(0, activeBindGroup);
          }
          break;
        }
        case GpuCommandOpcode.CaptureVirtualRtt: {
          closePassIfOpen();
          const rttIdx = resolveN64RttSlotIndex(cmd.rttId);
          rttCaptures++;
          const srcTex =
            activeRenderTargetId >= 1 && activeRenderTargetId <= N64_VIRTUAL_RTT_POOL_SIZE
              ? (res.rttTextures[activeRenderTargetId - 1] ?? res.colorTarget)
              : res.colorTarget;
          const dstTex = res.rttTextures[rttIdx];
          if (dstTex) {
            if (srcTex !== dstTex) {
              encoder.copyTextureToTexture?.(
                { texture: srcTex },
                { texture: dstTex },
                [res.targetWidth, res.targetHeight],
              );
            }
            if (
              (cmd.flags & CAPTURE_RTT_FLAG.ASYNC_CPU_READBACK) !== 0 &&
              !res.stagingReadbackInFlight &&
              res.stagingReadbackBuf &&
              encoder.copyTextureToBuffer
            ) {
              res.stagingReadbackInFlight = true;
              const staging = res.stagingReadbackBuf;
              const bpr = res.stagingReadbackBytesPerRow;
              encoder.copyTextureToBuffer(
                { texture: dstTex },
                { buffer: staging, bytesPerRow: bpr, rowsPerImage: res.targetHeight },
                [res.targetWidth, res.targetHeight],
              );
              pendingReadback = {
                rttId: cmd.rttId,
                staging,
                bpr,
                w: res.targetWidth,
                h: res.targetHeight,
              };
            }
          }
          break;
        }
        default:
          break;
      }
    }

    closePassIfOpen();
    this.device.queue.submit([encoder.finish()]);
    if (pendingReadback) {
      const rb = pendingReadback;
      this.rttReadback.scheduleReadback(rb.rttId, frameIndex, scale, rb.w, rb.h, async () => {
        try {
          if (
            this.n64Rdp?.stagingReadbackBuf !== rb.staging ||
            !rb.staging.mapAsync ||
            !rb.staging.getMappedRange ||
            !rb.staging.unmap
          ) {
            return null;
          }
          const mapReadMode = typeof GPUMapMode !== "undefined" ? GPUMapMode.READ : 1;
          await rb.staging.mapAsync(mapReadMode);
          if (this.n64Rdp?.stagingReadbackBuf !== rb.staging) {
            return null;
          }
          try {
            const mapped = new Uint8Array(rb.staging.getMappedRange());
            const tight = new Uint8Array(rb.w * rb.h * 4);
            const rowBytes = rb.w * 4;
            for (let y = 0; y < rb.h; y++) {
              tight.set(mapped.subarray(y * rb.bpr, y * rb.bpr + rowBytes), y * rowBytes);
            }
            return tight;
          } finally {
            rb.staging.unmap();
          }
        } finally {
          if (this.n64Rdp && this.n64Rdp.stagingReadbackBuf === rb.staging) {
            this.n64Rdp.stagingReadbackInFlight = false;
          }
        }
      });
    }

    const metrics: Gpu3dExecutionMetrics = {
      backend: "webgpu",
      internalScale: scale,
      targetWidth: res.targetWidth,
      targetHeight: res.targetHeight,
      commandCount,
      passCount,
      drawCalls,
      trianglesSubmitted,
      texturesUploaded,
      textureCacheHits,
      textureCacheSize: this.n64Tex3dCache.size,
      rttCaptures,
      rttBinds,
      gpuMs: performance.now() - t0,
      computeLleDispatched: false,
    };
    this.last3dMetrics = metrics;
    return metrics;
  }

  private ensureN64RdpResources(
    scale: 1 | 2 | 3 | 4,
    baseWidth: number,
    baseHeight: number,
  ): N64Gpu3dResources {
    const targetWidth = baseWidth * scale;
    const targetHeight = baseHeight * scale;

    if (
      this.n64Rdp &&
      this.n64Rdp.scale === scale &&
      this.n64Rdp.baseWidth === baseWidth &&
      this.n64Rdp.baseHeight === baseHeight
    ) {
      return this.n64Rdp;
    }

    if (this.n64Rdp) {
      this.rebuildN64RdpTargets(this.n64Rdp, scale, baseWidth, baseHeight, targetWidth, targetHeight);
      return this.n64Rdp;
    }

    const bindGroupLayout = this.device.createBindGroupLayout({
      label: "wmul-n64-rdp-bgl",
      entries: [
        {
          binding: 0,
          visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT,
          buffer: { type: "uniform" },
        },
        {
          binding: 1,
          visibility: GPUShaderStage.FRAGMENT,
          sampler: { type: "filtering" },
        },
        {
          binding: 2,
          visibility: GPUShaderStage.FRAGMENT,
          texture: { sampleType: "float" },
        },
      ],
    });

    const pipelineLayout = this.device.createPipelineLayout({
      label: "wmul-n64-rdp-pl",
      bindGroupLayouts: [bindGroupLayout],
    });

    const shaderModule = this.device.createShaderModule({
      label: "wmul-shader-n64-rdp",
      code: N64_RDP_WGSL,
    });

    const overlayBindGroupLayout = this.device.createBindGroupLayout({
      label: "wmul-n64-rdp-overlay-bgl",
      entries: [
        {
          binding: 0,
          visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT,
          buffer: { type: "uniform" },
        },
        {
          binding: 1,
          visibility: GPUShaderStage.FRAGMENT,
          sampler: { type: "filtering" },
        },
        {
          binding: 2,
          visibility: GPUShaderStage.FRAGMENT,
          texture: { sampleType: "float" },
        },
      ],
    });
    const overlayPipelineLayout = this.device.createPipelineLayout({
      label: "wmul-n64-rdp-overlay-pl-layout",
      bindGroupLayouts: [overlayBindGroupLayout],
    });
    const compositeMod = this.device.createShaderModule({
      label: "wmul-n64-rdp-overlay",
      code: N64_RDP_COMPOSITE_WGSL,
    });
    const overlayPipeline = this.device.createRenderPipeline({
      label: "wmul-n64-rdp-overlay-pl",
      layout: overlayPipelineLayout,
      vertex: { module: compositeMod, entryPoint: "vs_main" },
      fragment: {
        module: compositeMod,
        entryPoint: "fs_main",
        targets: [{ format: this.format }],
      },
      primitive: { topology: "triangle-list" },
    });

    const slot0Buffer = this.device.createBuffer({
      label: "wmul-n64-rdp-slot0",
      size: N64_RDP_UNIFORM_SLOT0_BYTES,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    packN64RdpUniformSlot0(
      createDefaultN64RdpSlot0(scale, baseWidth, baseHeight),
      this.n64Slot0Scratch,
    );
    this.device.queue.writeBuffer(slot0Buffer, 0, this.n64Slot0Scratch);

    const samplerDefault = this.device.createSampler({
      label: "wmul-n64-rdp-smp-0",
      magFilter: "linear",
      minFilter: "linear",
      addressModeU: "repeat",
      addressModeV: "repeat",
    });
    const samplerByFlags = new Map<number, GPUSampler>([[0, samplerDefault]]);

    const defaultWhiteTex = this.device.createTexture({
      label: "wmul-n64-rdp-white",
      size: [1, 1],
      format: "rgba8unorm",
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
    });
    this.device.queue.writeTexture(
      { texture: defaultWhiteTex },
      new Uint8Array([255, 255, 255, 255]),
      { bytesPerRow: 4, rowsPerImage: 1 },
      [1, 1],
    );
    const defaultWhiteBg = this.device.createBindGroup({
      label: "wmul-n64-rdp-white-bg",
      layout: bindGroupLayout,
      entries: [
        { binding: 0, resource: { buffer: slot0Buffer } },
        { binding: 1, resource: samplerDefault },
        { binding: 2, resource: defaultWhiteTex.createView() },
      ],
    });

    const initialVboBytes = 128 * 1024;
    const initialIboBytes = 32 * 1024;
    const vertexBuffer = this.device.createBuffer({
      label: "wmul-n64-rdp-vbo",
      size: initialVboBytes,
      usage: (GPUBufferUsage.VERTEX ?? 0x20) | GPUBufferUsage.COPY_DST,
    });
    const indexBuffer = this.device.createBuffer({
      label: "wmul-n64-rdp-ibo",
      size: initialIboBytes,
      usage: (GPUBufferUsage.INDEX ?? 0x10) | GPUBufferUsage.COPY_DST,
    });

    const overlayUniformBuffer = this.device.createBuffer({
      label: "wmul-n64-rdp-overlay-uniforms",
      size: UNIFORM_BUFFER_BYTES,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });

    // Optional WebGPU Compute Parallel LLE RDP Pipeline
    let computeAvailable = false;
    let computeBindGroupLayout: GPUBindGroupLayout | null = null;
    let computePipelineLayout: GPUPipelineLayout | null = null;
    let computePipeline: GPUComputePipeline | null = null;
    let computeDispatchUniformBuffer: GPUBuffer | null = null;
    let tmemBuffer: GPUBuffer | null = null;
    let rdpCmdBuffer: GPUBuffer | null = null;
    const initialRdpCmdBytes = 65536;

    if (typeof this.device.createComputePipeline === "function") {
      const computeStage = GPUShaderStage.COMPUTE ?? 0x4;
      const storageUsage = GPUBufferUsage.STORAGE ?? 0x80;
      computeBindGroupLayout = this.device.createBindGroupLayout({
        label: "wmul-n64-rdp-lle-bgl",
        entries: [
          { binding: 0, visibility: computeStage, buffer: { type: "read-only-storage" } },
          { binding: 1, visibility: computeStage, buffer: { type: "read-only-storage" } },
          { binding: 2, visibility: computeStage, buffer: { type: "storage" } },
          { binding: 3, visibility: computeStage, buffer: { type: "storage" } },
          { binding: 4, visibility: computeStage, buffer: { type: "uniform" } },
        ],
      });
      computePipelineLayout = this.device.createPipelineLayout({
        label: "wmul-n64-rdp-lle-pl",
        bindGroupLayouts: [computeBindGroupLayout],
      });
      const lleMod = this.device.createShaderModule({
        label: "wmul-shader-n64-rdp-lle-compute",
        code: N64_RDP_LLE_COMPUTE_WGSL,
      });
      computePipeline = this.device.createComputePipeline({
        label: "wmul-n64-rdp-lle-compute-pl",
        layout: computePipelineLayout,
        compute: { module: lleMod, entryPoint: "cs_n64_rdp_lle" },
      });
      computeDispatchUniformBuffer = this.device.createBuffer({
        label: "wmul-n64-rdp-lle-cfg",
        size: 16,
        usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
      });
      tmemBuffer = this.device.createBuffer({
        label: "wmul-n64-rdp-tmem",
        size: N64_RDP_TMEM_BYTES,
        usage: storageUsage | GPUBufferUsage.COPY_DST,
      });
      rdpCmdBuffer = this.device.createBuffer({
        label: "wmul-n64-rdp-lle-cmds",
        size: initialRdpCmdBytes,
        usage: storageUsage | GPUBufferUsage.COPY_DST,
      });
      computeAvailable = true;
    }

    const res: N64Gpu3dResources = {
      bindGroupLayout,
      pipelineLayout,
      shaderModule,
      pipelineCache: new Map<number, GPURenderPipeline>(),
      slot0Buffer,
      samplerDefault,
      samplerByFlags,
      defaultWhiteTex,
      defaultWhiteBg,
      overlayBindGroupLayout,
      overlayPipelineLayout,
      overlayPipeline,
      overlayUniformBuffer,
      vertexBuffer,
      vertexCapacityBytes: initialVboBytes,
      indexBuffer,
      indexCapacityBytes: initialIboBytes,
      scale,
      baseWidth,
      baseHeight,
      targetWidth,
      targetHeight,
      colorTarget: defaultWhiteTex,
      colorTargetView: defaultWhiteTex.createView(),
      overlayBg: defaultWhiteBg,
      depthTarget: defaultWhiteTex,
      depthTargetView: defaultWhiteTex.createView(),
      rttTextures: [],
      rttViews: [],
      rttBindGroups: [],
      stagingReadbackBuf: null,
      stagingReadbackBytesPerRow: 0,
      stagingReadbackInFlight: false,
      computeAvailable,
      computeBindGroupLayout,
      computePipelineLayout,
      computePipeline,
      computeDispatchUniformBuffer,
      tmemBuffer,
      tmemCapacityBytes: computeAvailable ? N64_RDP_TMEM_BYTES : 0,
      tmemBoundBytes: computeAvailable ? N64_RDP_TMEM_BYTES : 0,
      rdpCmdBuffer,
      rdpCmdCapacityBytes: computeAvailable ? initialRdpCmdBytes : 0,
      rdramColorBuffer: null,
      rdramZBuffer: null,
      rdramRowStridePx: 0,
      computeBindGroup: null,
    };

    this.createN64RdpTargets(res, scale, baseWidth, baseHeight, targetWidth, targetHeight);
    this.n64Rdp = res;
    return res;
  }

  private rebuildN64ComputeBindGroup(res: N64Gpu3dResources): void {
    if (
      !res.computeAvailable ||
      !res.computeBindGroupLayout ||
      !res.rdpCmdBuffer ||
      !res.tmemBuffer ||
      !res.rdramColorBuffer ||
      !res.rdramZBuffer ||
      !res.computeDispatchUniformBuffer
    ) {
      res.computeBindGroup = null;
      return;
    }
    res.computeBindGroup = this.device.createBindGroup({
      label: "wmul-n64-rdp-lle-bg",
      layout: res.computeBindGroupLayout,
      entries: [
        { binding: 0, resource: { buffer: res.rdpCmdBuffer } },
        { binding: 1, resource: { buffer: res.tmemBuffer, offset: 0, size: res.tmemBoundBytes } },
        { binding: 2, resource: { buffer: res.rdramColorBuffer } },
        { binding: 3, resource: { buffer: res.rdramZBuffer } },
        { binding: 4, resource: { buffer: res.computeDispatchUniformBuffer } },
      ],
    });
  }

  private getN64HlePipeline(
    res: N64Gpu3dResources,
    topology: GpuPrimitiveTopology,
  ): GPURenderPipeline {
    const key = topology & 7;
    const cached = res.pipelineCache.get(key);
    if (cached) return cached;

    let gpuTopology: "triangle-list" | "triangle-strip" | "line-list" | "line-strip" | "point-list" =
      "triangle-list";
    switch (topology) {
      case GpuPrimitiveTopology.TriangleStrip:
        gpuTopology = "triangle-strip";
        break;
      case GpuPrimitiveTopology.LineList:
        gpuTopology = "line-list";
        break;
      case GpuPrimitiveTopology.LineStrip:
        gpuTopology = "line-strip";
        break;
      case GpuPrimitiveTopology.PointList:
        gpuTopology = "point-list";
        break;
      default:
        gpuTopology = "triangle-list";
        break;
    }

    const vertexBuffers: GPUVertexBufferLayout[] = [
      {
        arrayStride: N64_RDP_VERTEX_STRIDE_BYTES,
        stepMode: "vertex",
        attributes: [
          { shaderLocation: 0, offset: 0, format: "float32x4" },
          { shaderLocation: 1, offset: 16, format: "float32x4" },
          { shaderLocation: 2, offset: 32, format: "float32x2" },
          { shaderLocation: 3, offset: 40, format: "float32x2" },
        ],
      },
    ];

    const created = this.device.createRenderPipeline({
      label: `wmul-n64-rdp-hle-pl-${key}`,
      layout: res.pipelineLayout,
      vertex: { module: res.shaderModule, entryPoint: "vs_n64_rdp", buffers: vertexBuffers },
      fragment: {
        module: res.shaderModule,
        entryPoint: "fs_n64_rdp",
        targets: [
          {
            format: "rgba8unorm",
            blend: {
              color: { srcFactor: "src-alpha", dstFactor: "one-minus-src-alpha", operation: "add" },
              alpha: { srcFactor: "one", dstFactor: "one-minus-src-alpha", operation: "add" },
            },
          },
        ],
      },
      primitive: { topology: gpuTopology, cullMode: "none" },
      depthStencil: {
        format: "depth24plus",
        depthWriteEnabled: true,
        depthCompare: "less-equal",
      },
    });
    res.pipelineCache.set(key, created);
    return created;
  }

  private getN64RdpSampler(res: N64Gpu3dResources, texFlags: number): GPUSampler {
    const key = texFlags & 0x3f;
    const cached = res.samplerByFlags.get(key);
    if (cached) return cached;
    const modeU: "clamp-to-edge" | "repeat" | "mirror-repeat" =
      (key & N64_TEX_FLAG.CLAMP_S) !== 0
        ? "clamp-to-edge"
        : (key & N64_TEX_FLAG.MIRROR_S) !== 0
          ? "mirror-repeat"
          : "repeat";
    const modeV: "clamp-to-edge" | "repeat" | "mirror-repeat" =
      (key & N64_TEX_FLAG.CLAMP_T) !== 0
        ? "clamp-to-edge"
        : (key & N64_TEX_FLAG.MIRROR_T) !== 0
          ? "mirror-repeat"
          : "repeat";
    const filter: "nearest" | "linear" =
      (key & N64_TEX_FLAG.BILINEAR) !== 0 ? "linear" : "nearest";
    const created = this.device.createSampler({
      label: `wmul-n64-rdp-smp-${key}`,
      magFilter: filter,
      minFilter: filter,
      addressModeU: modeU,
      addressModeV: modeV,
    });
    res.samplerByFlags.set(key, created);
    return created;
  }

  private createN64RdpTargets(
    res: N64Gpu3dResources,
    scale: 1 | 2 | 3 | 4,
    baseWidth: number,
    baseHeight: number,
    width: number,
    height: number,
  ): void {
    const texUsage =
      GPUTextureUsage.RENDER_ATTACHMENT |
      GPUTextureUsage.TEXTURE_BINDING |
      (GPUTextureUsage.COPY_SRC ?? 1) |
      GPUTextureUsage.COPY_DST;

    res.scale = scale;
    res.baseWidth = baseWidth;
    res.baseHeight = baseHeight;
    res.targetWidth = width;
    res.targetHeight = height;

    res.colorTarget = this.device.createTexture({
      label: `wmul-n64-rdp-color-${width}x${height}`,
      size: [width, height],
      format: "rgba8unorm",
      usage: texUsage,
    });
    res.colorTargetView = res.colorTarget.createView();
    res.overlayBg = this.device.createBindGroup({
      label: `wmul-n64-rdp-overlay-bg-${width}x${height}`,
      layout: res.overlayBindGroupLayout,
      entries: [
        { binding: 0, resource: { buffer: res.overlayUniformBuffer } },
        { binding: 1, resource: this.linearSampler },
        { binding: 2, resource: res.colorTargetView },
      ],
    });

    res.depthTarget = this.device.createTexture({
      label: `wmul-n64-rdp-depth-${width}x${height}`,
      size: [width, height],
      format: "depth24plus",
      usage: GPUTextureUsage.RENDER_ATTACHMENT,
    });
    res.depthTargetView = res.depthTarget.createView();

    res.rttTextures = [];
    res.rttViews = [];
    res.rttBindGroups = [];
    for (let i = 0; i < N64_VIRTUAL_RTT_POOL_SIZE; i++) {
      const rtt = this.device.createTexture({
        label: `wmul-n64-rtt-${i + 1}-${width}x${height}`,
        size: [width, height],
        format: "rgba8unorm",
        usage: texUsage,
      });
      const rttView = rtt.createView();
      const bg = this.device.createBindGroup({
        label: `wmul-n64-rtt-bg-${i + 1}-${width}x${height}`,
        layout: res.bindGroupLayout,
        entries: [
          { binding: 0, resource: { buffer: res.slot0Buffer } },
          { binding: 1, resource: this.linearSampler },
          { binding: 2, resource: rttView },
        ],
      });
      res.rttTextures.push(rtt);
      res.rttViews.push(rttView);
      res.rttBindGroups.push(bg);
    }

    const bpr = Math.ceil((width * 4) / 256) * 256;
    res.stagingReadbackBytesPerRow = bpr;
    res.stagingReadbackInFlight = false;
    res.stagingReadbackBuf = this.device.createBuffer({
      label: `wmul-n64-rtt-staging-${width}x${height}`,
      size: bpr * height,
      usage: (GPUBufferUsage.MAP_READ ?? 1) | GPUBufferUsage.COPY_DST,
    });

    if (res.computeAvailable) {
      const storageUsage = GPUBufferUsage.STORAGE ?? 0x80;
      const copySrc = GPUBufferUsage.COPY_SRC ?? 0x04;
      res.rdramRowStridePx = bpr >>> 2;
      res.rdramColorBuffer = this.device.createBuffer({
        label: `wmul-n64-rdram-color-${width}x${height}`,
        size: bpr * height,
        usage: storageUsage | copySrc | GPUBufferUsage.COPY_DST,
      });
      res.rdramZBuffer = this.device.createBuffer({
        label: `wmul-n64-rdram-z-${width}x${height}`,
        size: bpr * height,
        usage: storageUsage | GPUBufferUsage.COPY_DST,
      });
      this.rebuildN64ComputeBindGroup(res);
    }
  }

  private rebuildN64RdpTargets(
    res: N64Gpu3dResources,
    scale: 1 | 2 | 3 | 4,
    baseWidth: number,
    baseHeight: number,
    width: number,
    height: number,
  ): void {
    res.colorTarget.destroy();
    res.depthTarget.destroy();
    for (const rtt of res.rttTextures) {
      rtt.destroy();
    }
    res.stagingReadbackBuf?.destroy();
    res.rdramColorBuffer?.destroy();
    res.rdramZBuffer?.destroy();
    this.createN64RdpTargets(res, scale, baseWidth, baseHeight, width, height);
  }

  private disposeN64RdpResources(): void {
    if (!this.n64Rdp) return;
    this.n64Rdp.colorTarget.destroy();
    this.n64Rdp.depthTarget.destroy();
    for (const rtt of this.n64Rdp.rttTextures) {
      rtt.destroy();
    }
    this.n64Rdp.stagingReadbackBuf?.destroy();
    this.n64Rdp.rdramColorBuffer?.destroy();
    this.n64Rdp.rdramZBuffer?.destroy();
    this.n64Rdp.rdpCmdBuffer?.destroy();
    this.n64Rdp.tmemBuffer?.destroy();
    this.n64Rdp.computeDispatchUniformBuffer?.destroy();
    this.n64Rdp.defaultWhiteTex.destroy();
    this.n64Rdp.overlayUniformBuffer.destroy();
    this.n64Rdp.slot0Buffer.destroy();
    this.n64Rdp.vertexBuffer.destroy();
    this.n64Rdp.indexBuffer.destroy();
    this.n64Rdp.pipelineCache.clear();
    this.n64Rdp = null;
  }

  /**
   * Executes a locked `WGP1` `SHADER_DC_PVR2` (`ShaderPipelineId.DcPvr2 = 5`) stream via the
   * WebGPU first-class per-pixel Order-Independent Transparency (OIT) fragment linked list +
   * 2-Volume Modifier Shadow pass + back-to-front depth-sorted resolve pass + 128-entry hardware
   * fog table + 8 Virtual RTTs at `1x-4x` internal resolution.
   */
  private executeDcPvr2Commands(
    cmdBytes: Uint8Array,
    scale: 1 | 2 | 3 | 4,
    frameIndex: number,
    t0: number,
  ): Gpu3dExecutionMetrics {
    this.active3dPipeline = ShaderPipelineId.DcPvr2;
    const disp = detectDcDisplayDimensions(cmdBytes);
    const res = this.ensureDcPvr2Resources(scale, disp.width, disp.height);

    // Pre-scan Slot 0, Slot 1 fog table, BindPipeline, UploadVertices, and UploadIndices sizes so
    // all dynamic GPU buffers grow BEFORE opening any render pass and multi-upload frames advance
    // cleanly without overwriting offset 0 on real WebGPU queues.
    let slot0WritesNeeded = 2;
    let slot1WritesNeeded = 1;
    let totalVertexUploadBytes = 0;
    let totalIndexUploadBytes = 0;
    for (const cmd of iterateGpuCommands(cmdBytes)) {
      if (
        (cmd.opcode === GpuCommandOpcode.SetUniforms && cmd.slot === 0) ||
        cmd.opcode === GpuCommandOpcode.BindPipeline
      ) {
        slot0WritesNeeded++;
      } else if (cmd.opcode === GpuCommandOpcode.SetUniforms && cmd.slot === 1) {
        slot1WritesNeeded++;
      } else if (cmd.opcode === GpuCommandOpcode.UploadVertices) {
        totalVertexUploadBytes += Math.max(4, (cmd.data.byteLength + 3) & ~3);
      } else if (cmd.opcode === GpuCommandOpcode.UploadIndices) {
        totalIndexUploadBytes += Math.max(4, (cmd.data.byteLength + 3) & ~3);
      }
    }
    this.ensureDcSlot0Capacity(res, slot0WritesNeeded);
    this.ensureDcSlot1Capacity(res, slot1WritesNeeded);
    // Write current active fog table to ring index 0 so draws before any Slot 1 update read valid data.
    this.device.queue.writeBuffer(res.slot1FogBuffer, 0, this.dcSlot1Scratch);
    if (totalVertexUploadBytes > res.vertexCapacityBytes) {
      res.vertexBuffer.destroy();
      res.vertexCapacityBytes = Math.max(totalVertexUploadBytes, res.vertexCapacityBytes * 2);
      res.vertexBuffer = this.device.createBuffer({
        label: "wmul-dc-pvr2-vbo",
        size: res.vertexCapacityBytes,
        usage: (GPUBufferUsage.VERTEX ?? 0x20) | GPUBufferUsage.COPY_DST,
      });
    }
    if (totalIndexUploadBytes > res.indexCapacityBytes) {
      res.indexBuffer.destroy();
      res.indexCapacityBytes = Math.max(totalIndexUploadBytes, res.indexCapacityBytes * 2);
      res.indexBuffer = this.device.createBuffer({
        label: "wmul-dc-pvr2-ibo",
        size: res.indexCapacityBytes,
        usage: (GPUBufferUsage.INDEX ?? 0x10) | GPUBufferUsage.COPY_DST,
      });
    }

    // Reset per-frame OIT linked-list allocator counter[0] = 0, counter[1] = oitMaxNodes
    this.device.queue.writeBuffer(
      res.oitCounterBuffer,
      0,
      new Uint32Array([0, res.oitMaxNodes]),
    );

    let commandCount = 0;
    let passCount = 0;
    let drawCalls = 0;
    let trianglesSubmitted = 0;
    let texturesUploaded = 0;
    let textureCacheHits = 0;
    let rttCaptures = 0;
    let rttBinds = 0;
    let oitDrawnInPass = false;
    let modvolDrawnInPass = false;
    let oitResolved = false;
    let modifierVolumesApplied = false;

    let activeBindGroup: GPUBindGroup = res.defaultWhiteBg;
    let activeIndexFormat: "uint16" | "uint32" = "uint16";
    let activeRenderTargetId = 0;
    let activePipelineFlags = new DataView(this.dcSlot0Scratch.buffer).getUint32(80, true) & 0xffff;
    let nextSlot0Index = 0;
    let activeSlot0Offset = 0;
    let nextSlot1Index = 1;
    let activeSlot1Offset = 0;
    let nextVertexOffset = 0;
    let activeVertexOffset = 0;
    let nextIndexOffset = 0;
    let activeIndexOffset = 0;
    let wroteSlot0ThisFrame = false;
    let passNeedsResolve = false;
    let pendingReadback: {
      rttId: number;
      staging: GPUBuffer;
      bpr: number;
      w: number;
      h: number;
    } | null = null;
    const passRef: { current: GPURenderPassEncoder | null } = { current: null };
    const encoder = this.device.createCommandEncoder({ label: "wmul-dc-pvr2" });

    const commitDcSlot0 = (): void => {
      const slotIdx = nextSlot0Index++;
      activeSlot0Offset = slotIdx * res.slot0Stride;
      wroteSlot0ThisFrame = true;
      this.device.queue.writeBuffer(res.slot0Buffer, activeSlot0Offset, this.dcSlot0Scratch);
    };

    const ensureSlot0WrittenForDraw = (): void => {
      if (!wroteSlot0ThisFrame) {
        commitDcSlot0();
      }
    };

    const resolveCurrentPassTarget = (): void => {
      if (!passNeedsResolve) return;
      ensureSlot0WrittenForDraw();
      const isRtt = activeRenderTargetId >= 1 && activeRenderTargetId <= DC_VIRTUAL_RTT_POOL_SIZE;
      const destView = isRtt
        ? (res.rttViews[activeRenderTargetId - 1] ?? res.colorTargetView)
        : res.colorTargetView;
      const resolvePass = encoder.beginRenderPass({
        colorAttachments: [
          {
            view: destView,
            clearValue: { r: 0, g: 0, b: 0, a: 1 },
            loadOp: "clear",
            storeOp: "store",
          },
        ],
      });
      resolvePass.setPipeline(res.resolvePipeline);
      resolvePass.setBindGroup(0, res.opaqueResolveBg, [activeSlot0Offset, activeSlot1Offset]);
      resolvePass.setBindGroup(1, res.oitBindGroup);
      resolvePass.setViewport(0, 0, res.targetWidth, res.targetHeight, 0, 1);
      resolvePass.draw(3, 1, 0, 0);
      resolvePass.end();
      if (oitDrawnInPass) oitResolved = true;
      if (modvolDrawnInPass) modifierVolumesApplied = true;
      oitDrawnInPass = false;
      modvolDrawnInPass = false;
      passNeedsResolve = false;
    };

    const closePassIfOpen = (shouldResolve = false): void => {
      if (passRef.current) {
        passRef.current.end();
        passRef.current = null;
      }
      if (shouldResolve) {
        resolveCurrentPassTarget();
      }
    };

    const ensurePassOpen = (
      renderTargetId = activeRenderTargetId,
      clearFlags = 0,
      clearRgba = 0,
      clearDepth = 0.0,
    ): GPURenderPassEncoder => {
      if (passRef.current) return passRef.current;
      const [r, g, b, a] = unpackRgba32ToFloat4(clearRgba);
      const isRtt = renderTargetId >= 1 && renderTargetId <= DC_VIRTUAL_RTT_POOL_SIZE;
      // Reset per-pass OIT allocator counter `[0, oitMaxNodes]` in command-encoder order.
      encoder.copyBufferToBuffer?.(res.oitCounterResetBuffer, 0, res.oitCounterBuffer, 0, 8);
      // Sync storage-backed `opaque_depth` whenever hardware depth buffer is cleared.
      if ((clearFlags & 2) !== 0) {
        const clampedClearZ = Math.max(0, Math.min(1, clearDepth));
        const depthByteLen = Math.max(1, res.targetWidth * res.targetHeight) * 4;
        if (clampedClearZ === 0.0 && typeof encoder.clearBuffer === "function") {
          encoder.clearBuffer(res.opaqueDepthBuffer, 0, depthByteLen);
        } else {
          const fill = new Float32Array(Math.max(1, res.targetWidth * res.targetHeight));
          if (clampedClearZ !== 0.0) {
            fill.fill(clampedClearZ);
          }
          this.device.queue.writeBuffer(res.opaqueDepthBuffer, 0, fill);
        }
      }
      // Preserve prior target contents when loadOp === "load" (no clearFlags bit 0)
      if ((clearFlags & 1) === 0) {
        const srcTex = isRtt
          ? (res.rttTextures[renderTargetId - 1] ?? res.colorTarget)
          : res.colorTarget;
        encoder.copyTextureToTexture?.(
          { texture: srcTex },
          { texture: res.opaqueColorTarget },
          [res.targetWidth, res.targetHeight],
        );
      }
      const pass = encoder.beginRenderPass({
        colorAttachments: [
          {
            view: res.opaqueColorTargetView,
            clearValue: { r, g, b, a },
            loadOp: (clearFlags & 1) !== 0 ? "clear" : "load",
            storeOp: "store",
          },
        ],
        depthStencilAttachment: {
          view: res.depthTargetView,
          depthClearValue: clearDepth,
          depthLoadOp: (clearFlags & 2) !== 0 ? "clear" : "load",
          depthStoreOp: "store",
        },
      });
      ensureSlot0WrittenForDraw();
      const resolved = this.resolveDcPvr2Pipeline(
        res,
        GpuPrimitiveTopology.TriangleList,
        activePipelineFlags,
        null,
      );
      pass.setPipeline(resolved.pipeline);
      pass.setBindGroup(0, activeBindGroup, [activeSlot0Offset, activeSlot1Offset]);
      pass.setBindGroup(1, res.oitBindGroup);
      pass.setVertexBuffer?.(0, res.vertexBuffer, activeVertexOffset);
      pass.setViewport(0, 0, res.targetWidth, res.targetHeight, 0, 1);
      passRef.current = pass;
      passNeedsResolve = true;
      return pass;
    };

    for (const cmd of iterateGpuCommands(cmdBytes)) {
      commandCount++;
      switch (cmd.opcode) {
        case GpuCommandOpcode.BeginPass: {
          closePassIfOpen(true);
          passCount++;
          activeRenderTargetId = cmd.renderTargetId;
          if (cmd.renderTargetId === 0) {
            this.hasActive3dFrame = true;
          }
          ensurePassOpen(cmd.renderTargetId, cmd.clearFlags, cmd.clearRgba, cmd.clearDepth);
          break;
        }
        case GpuCommandOpcode.EndPass: {
          closePassIfOpen(true);
          break;
        }
        case GpuCommandOpcode.BindPipeline: {
          activePipelineFlags = cmd.flags & 0xffff;
          const view = new DataView(this.dcSlot0Scratch.buffer);
          view.setUint32(80, activePipelineFlags >>> 0, true);
          view.setFloat32(76, scale, true);
          commitDcSlot0();
          if (passRef.current) {
            const resolved = this.resolveDcPvr2Pipeline(
              res,
              GpuPrimitiveTopology.TriangleList,
              activePipelineFlags,
              null,
            );
            passRef.current.setPipeline(resolved.pipeline);
            passRef.current.setBindGroup(0, activeBindGroup, [
              activeSlot0Offset,
              activeSlot1Offset,
            ]);
          }
          break;
        }
        case GpuCommandOpcode.SetViewport: {
          const pass = ensurePassOpen();
          pass.setViewport(
            cmd.x * scale,
            cmd.y * scale,
            Math.max(1, cmd.width * scale),
            Math.max(1, cmd.height * scale),
            cmd.minDepth,
            cmd.maxDepth,
          );
          break;
        }
        case GpuCommandOpcode.SetScissor: {
          const pass = ensurePassOpen();
          const sx = Math.max(0, Math.min(res.targetWidth, Math.round(cmd.x * scale)));
          const sy = Math.max(0, Math.min(res.targetHeight, Math.round(cmd.y * scale)));
          const sw = Math.max(0, Math.min(res.targetWidth - sx, Math.round(cmd.width * scale)));
          const sh = Math.max(0, Math.min(res.targetHeight - sy, Math.round(cmd.height * scale)));
          pass.setScissorRect?.(sx, sy, sw, sh);
          break;
        }
        case GpuCommandOpcode.UploadTexture: {
          const cached = this.dcTex3dCache.get(cmd.contentHash);
          if (cached) {
            textureCacheHits++;
          } else {
            texturesUploaded++;
            const tw = Math.max(1, cmd.width);
            const th = Math.max(1, cmd.height);
            const texture = this.device.createTexture({
              label: `wmul-dc-pvr2-tex-${tw}x${th}`,
              size: [tw, th],
              format: "rgba8unorm",
              usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
            });
            this.device.queue.writeTexture(
              { texture },
              cmd.data as unknown as BufferSource,
              { bytesPerRow: tw * 4, rowsPerImage: th },
              [tw, th],
            );
            const view = texture.createView();
            const sampler = this.getDcPvr2Sampler(res, cmd.texFlags);
            const bindGroup = this.createDcTextureBindGroup(
              res,
              sampler,
              view,
              "wmul-dc-pvr2-tex-bg",
            );
            this.dcTex3dCache.set(cmd.contentHash, {
              width: tw,
              height: th,
              texFlags: cmd.texFlags,
              texture,
              view,
              bindGroup,
            });
          }
          break;
        }
        case GpuCommandOpcode.BindTexture: {
          const entry = this.dcTex3dCache.get(cmd.contentHash);
          activeBindGroup = entry ? entry.bindGroup : res.defaultWhiteBg;
          if (passRef.current) {
            passRef.current.setBindGroup(0, activeBindGroup, [
              activeSlot0Offset,
              activeSlot1Offset,
            ]);
          }
          break;
        }
        case GpuCommandOpcode.SetUniforms: {
          if (cmd.slot === 0 && cmd.data.byteLength >= DC_PVR2_UNIFORM_SLOT0_BYTES) {
            this.dcSlot0Scratch.set(cmd.data.subarray(0, DC_PVR2_UNIFORM_SLOT0_BYTES));
            const view = new DataView(this.dcSlot0Scratch.buffer);
            view.setFloat32(76, scale, true);
            const u0Flags = view.getUint32(80, true) & 0xffff;
            if (u0Flags === 0 && activePipelineFlags !== 0) {
              view.setUint32(80, activePipelineFlags >>> 0, true);
            } else {
              activePipelineFlags = u0Flags;
            }
            commitDcSlot0();
            if (passRef.current) {
              passRef.current.setBindGroup(0, activeBindGroup, [
                activeSlot0Offset,
                activeSlot1Offset,
              ]);
            }
          } else if (cmd.slot === 1 && cmd.data.byteLength >= DC_PVR2_UNIFORM_SLOT1_BYTES) {
            this.dcSlot1Scratch.set(cmd.data.subarray(0, DC_PVR2_UNIFORM_SLOT1_BYTES));
            const slot1Idx = nextSlot1Index++;
            activeSlot1Offset = slot1Idx * res.slot1Stride;
            this.device.queue.writeBuffer(
              res.slot1FogBuffer,
              activeSlot1Offset,
              this.dcSlot1Scratch,
            );
            if (passRef.current) {
              passRef.current.setBindGroup(0, activeBindGroup, [
                activeSlot0Offset,
                activeSlot1Offset,
              ]);
            }
          }
          break;
        }
        case GpuCommandOpcode.UploadVertices: {
          const alignedLen = Math.max(4, (cmd.data.byteLength + 3) & ~3);
          activeVertexOffset = nextVertexOffset;
          if (cmd.data.byteLength > 0) {
            this.writeBufferAligned4At(res.vertexBuffer, activeVertexOffset, cmd.data);
          }
          nextVertexOffset += alignedLen;
          if (passRef.current) {
            passRef.current.setVertexBuffer?.(0, res.vertexBuffer, activeVertexOffset);
          }
          break;
        }
        case GpuCommandOpcode.UploadIndices: {
          activeIndexFormat = cmd.indexFormat === GpuIndexFormat.Uint32 ? "uint32" : "uint16";
          const alignedLen = Math.max(4, (cmd.data.byteLength + 3) & ~3);
          activeIndexOffset = nextIndexOffset;
          if (cmd.data.byteLength > 0) {
            this.writeBufferAligned4At(res.indexBuffer, activeIndexOffset, cmd.data);
          }
          nextIndexOffset += alignedLen;
          if (passRef.current) {
            passRef.current.setIndexBuffer?.(res.indexBuffer, activeIndexFormat, activeIndexOffset);
          }
          break;
        }
        case GpuCommandOpcode.DrawArrays: {
          ensureSlot0WrittenForDraw();
          const pass = ensurePassOpen();
          const resolved = this.resolveDcPvr2Pipeline(
            res,
            cmd.topology,
            activePipelineFlags,
            null,
          );
          if (resolved.isOitAccum) oitDrawnInPass = true;
          if (resolved.isModVol) modvolDrawnInPass = true;
          pass.setPipeline(resolved.pipeline);
          pass.setBindGroup(0, activeBindGroup, [activeSlot0Offset, activeSlot1Offset]);
          pass.setBindGroup(1, res.oitBindGroup);
          pass.setVertexBuffer?.(0, res.vertexBuffer, activeVertexOffset);
          pass.draw(cmd.vertexCount, 1, cmd.firstVertex, 0);
          drawCalls++;
          trianglesSubmitted += countSubmittedTriangles(cmd.topology, cmd.vertexCount);
          break;
        }
        case GpuCommandOpcode.DrawIndexed: {
          ensureSlot0WrittenForDraw();
          const pass = ensurePassOpen();
          const resolved = this.resolveDcPvr2Pipeline(
            res,
            cmd.topology,
            activePipelineFlags,
            activeIndexFormat,
          );
          if (resolved.isOitAccum) oitDrawnInPass = true;
          if (resolved.isModVol) modvolDrawnInPass = true;
          pass.setPipeline(resolved.pipeline);
          pass.setBindGroup(0, activeBindGroup, [activeSlot0Offset, activeSlot1Offset]);
          pass.setBindGroup(1, res.oitBindGroup);
          pass.setVertexBuffer?.(0, res.vertexBuffer, activeVertexOffset);
          pass.setIndexBuffer?.(res.indexBuffer, activeIndexFormat, activeIndexOffset);
          pass.drawIndexed?.(cmd.indexCount, 1, cmd.firstIndex, cmd.baseVertex, 0);
          drawCalls++;
          trianglesSubmitted += countSubmittedTriangles(cmd.topology, cmd.indexCount);
          break;
        }
        case GpuCommandOpcode.BindVirtualRtt: {
          const rttIdx = resolveDcRttSlotIndex(cmd.rttId);
          rttBinds++;
          activeBindGroup = res.rttBindGroups[rttIdx] ?? res.defaultWhiteBg;
          if (passRef.current) {
            passRef.current.setBindGroup(0, activeBindGroup, [
              activeSlot0Offset,
              activeSlot1Offset,
            ]);
          }
          break;
        }
        case GpuCommandOpcode.CaptureVirtualRtt: {
          closePassIfOpen(true);
          const rttIdx = resolveDcRttSlotIndex(cmd.rttId);
          rttCaptures++;
          const srcTex =
            activeRenderTargetId >= 1 && activeRenderTargetId <= DC_VIRTUAL_RTT_POOL_SIZE
              ? (res.rttTextures[activeRenderTargetId - 1] ?? res.colorTarget)
              : res.colorTarget;
          const dstTex = res.rttTextures[rttIdx];
          if (dstTex) {
            if (srcTex !== dstTex) {
              encoder.copyTextureToTexture?.(
                { texture: srcTex },
                { texture: dstTex },
                [res.targetWidth, res.targetHeight],
              );
            }
            if (
              (cmd.flags & CAPTURE_RTT_FLAG.ASYNC_CPU_READBACK) !== 0 &&
              !res.stagingReadbackInFlight &&
              res.stagingReadbackBuf &&
              encoder.copyTextureToBuffer
            ) {
              res.stagingReadbackInFlight = true;
              const staging = res.stagingReadbackBuf;
              const bpr = res.stagingReadbackBytesPerRow;
              encoder.copyTextureToBuffer(
                { texture: dstTex },
                { buffer: staging, bytesPerRow: bpr, rowsPerImage: res.targetHeight },
                [res.targetWidth, res.targetHeight],
              );
              pendingReadback = {
                rttId: cmd.rttId,
                staging,
                bpr,
                w: res.targetWidth,
                h: res.targetHeight,
              };
            }
          }
          break;
        }
        default:
          break;
      }
    }

    closePassIfOpen(true);
    this.device.queue.submit([encoder.finish()]);
    if (pendingReadback) {
      const rb = pendingReadback;
      this.rttReadback.scheduleReadback(rb.rttId, frameIndex, scale, rb.w, rb.h, async () => {
        try {
          if (
            this.dcPvr2?.stagingReadbackBuf !== rb.staging ||
            !rb.staging.mapAsync ||
            !rb.staging.getMappedRange ||
            !rb.staging.unmap
          ) {
            return null;
          }
          const mapReadMode = typeof GPUMapMode !== "undefined" ? GPUMapMode.READ : 1;
          await rb.staging.mapAsync(mapReadMode);
          if (this.dcPvr2?.stagingReadbackBuf !== rb.staging) {
            return null;
          }
          try {
            const mapped = new Uint8Array(rb.staging.getMappedRange());
            const tight = new Uint8Array(rb.w * rb.h * 4);
            const rowBytes = rb.w * 4;
            for (let y = 0; y < rb.h; y++) {
              tight.set(mapped.subarray(y * rb.bpr, y * rb.bpr + rowBytes), y * rowBytes);
            }
            return tight;
          } finally {
            rb.staging.unmap();
          }
        } finally {
          if (this.dcPvr2 && this.dcPvr2.stagingReadbackBuf === rb.staging) {
            this.dcPvr2.stagingReadbackInFlight = false;
          }
        }
      });
    }

    const metrics: Gpu3dExecutionMetrics = {
      backend: "webgpu",
      internalScale: scale,
      targetWidth: res.targetWidth,
      targetHeight: res.targetHeight,
      commandCount,
      passCount,
      drawCalls,
      trianglesSubmitted,
      texturesUploaded,
      textureCacheHits,
      textureCacheSize: this.dcTex3dCache.size,
      rttCaptures,
      rttBinds,
      gpuMs: performance.now() - t0,
      oitResolved,
      modifierVolumesApplied,
    };
    this.last3dMetrics = metrics;
    return metrics;
  }

  private createDcTextureBindGroup(
    res: Pick<DcGpu3dResources, "bindGroupLayout" | "slot0Buffer" | "slot1FogBuffer">,
    sampler: GPUSampler,
    view: GPUTextureView,
    label: string,
  ): GPUBindGroup {
    return this.device.createBindGroup({
      label,
      layout: res.bindGroupLayout,
      entries: [
        {
          binding: 0,
          resource: {
            buffer: res.slot0Buffer,
            offset: 0,
            size: DC_PVR2_UNIFORM_SLOT0_BYTES,
          },
        },
        {
          binding: 1,
          resource: {
            buffer: res.slot1FogBuffer,
            offset: 0,
            size: DC_PVR2_UNIFORM_SLOT1_BYTES,
          },
        },
        { binding: 2, resource: sampler },
        { binding: 3, resource: view },
      ],
    });
  }

  private rebuildDcMainBindGroups(res: DcGpu3dResources): void {
    res.defaultWhiteBg = this.createDcTextureBindGroup(
      res,
      res.samplerDefault,
      res.defaultWhiteView,
      "wmul-dc-pvr2-white-bg",
    );
    res.opaqueResolveBg = this.createDcTextureBindGroup(
      res,
      this.nearestSampler,
      res.opaqueColorTargetView,
      `wmul-dc-pvr2-resolve-bg-${res.targetWidth}x${res.targetHeight}`,
    );
    for (let i = 0; i < res.rttViews.length; i++) {
      res.rttBindGroups[i] = this.createDcTextureBindGroup(
        res,
        this.linearSampler,
        res.rttViews[i]!,
        `wmul-dc-rtt-bg-${i + 1}-${res.targetWidth}x${res.targetHeight}`,
      );
    }
    for (const entry of this.dcTex3dCache.values()) {
      const sampler = this.getDcPvr2Sampler(res, entry.texFlags);
      entry.bindGroup = this.createDcTextureBindGroup(
        res,
        sampler,
        entry.view,
        "wmul-dc-pvr2-tex-bg",
      );
    }
  }

  private ensureDcSlot0Capacity(res: DcGpu3dResources, neededSlots: number): void {
    if (neededSlots <= res.slot0CapacitySlots) return;
    let nextSlots = Math.max(DC_SLOT0_INITIAL_SLOTS, res.slot0CapacitySlots);
    while (nextSlots < neededSlots) {
      nextSlots *= 2;
    }
    res.slot0Buffer.destroy();
    res.slot0CapacitySlots = nextSlots;
    res.slot0Buffer = this.device.createBuffer({
      label: `wmul-dc-pvr2-slot0-ring-${nextSlots}`,
      size: nextSlots * res.slot0Stride,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    this.rebuildDcMainBindGroups(res);
  }

  private ensureDcSlot1Capacity(res: DcGpu3dResources, neededSlots: number): void {
    if (neededSlots <= res.slot1CapacitySlots) return;
    let nextSlots = Math.max(DC_SLOT1_INITIAL_SLOTS, res.slot1CapacitySlots);
    while (nextSlots < neededSlots) {
      nextSlots *= 2;
    }
    res.slot1FogBuffer.destroy();
    res.slot1CapacitySlots = nextSlots;
    res.slot1FogBuffer = this.device.createBuffer({
      label: `wmul-dc-pvr2-slot1-fog-ring-${nextSlots}`,
      size: nextSlots * res.slot1Stride,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    this.rebuildDcMainBindGroups(res);
  }

  private mapDcDepthCompare(func: number): GPUCompareFunction {
    switch (func & 7) {
      case DC_DEPTH_FUNC.NEVER:
        return "never";
      case DC_DEPTH_FUNC.LESS:
        return "less";
      case DC_DEPTH_FUNC.EQUAL:
        return "equal";
      case DC_DEPTH_FUNC.LEQUAL:
        return "less-equal";
      case DC_DEPTH_FUNC.GREATER:
        return "greater";
      case DC_DEPTH_FUNC.NOTEQUAL:
        return "not-equal";
      case DC_DEPTH_FUNC.GEQUAL:
        return "greater-equal";
      case DC_DEPTH_FUNC.ALWAYS:
      default:
        return "always";
    }
  }

  private mapDcBlendFactorToWebGpu(mode: number, isSrc: boolean): string {
    switch (mode & 7) {
      case DC_BLEND_FACTOR.ZERO:
        return "zero";
      case DC_BLEND_FACTOR.ONE:
        return "one";
      case DC_BLEND_FACTOR.OTHER_COLOR:
        return isSrc ? "dst" : "src";
      case DC_BLEND_FACTOR.INV_OTHER_COLOR:
        return isSrc ? "one-minus-dst" : "one-minus-src";
      case DC_BLEND_FACTOR.SRC_ALPHA:
        return "src-alpha";
      case DC_BLEND_FACTOR.INV_SRC_ALPHA:
        return "one-minus-src-alpha";
      case DC_BLEND_FACTOR.DST_ALPHA:
        return "dst-alpha";
      case DC_BLEND_FACTOR.INV_DST_ALPHA:
      default:
        return "one-minus-dst-alpha";
    }
  }

  private resolveDcPvr2Pipeline(
    res: DcGpu3dResources,
    topology: GpuPrimitiveTopology,
    listFlags: number,
    indexedFormat: "uint16" | "uint32" | null,
  ): {
    readonly pipeline: GPURenderPipeline;
    readonly isOitAccum: boolean;
    readonly isModVol: boolean;
  } {
    const listType = listFlags & 7;
    const depthWrite = (listFlags & DC_PIPELINE_FLAG.DEPTH_WRITE) !== 0;
    const depthFunc = (listFlags >>> DC_PIPELINE_FLAG.DEPTH_FUNC_SHIFT) & 7;
    const oitPreferred = (listFlags & DC_PIPELINE_FLAG.OIT_PREFERRED) !== 0;
    const cullBits = (listFlags >>> DC_PIPELINE_FLAG.CULL_MODE_SHIFT) & 3;
    const view = new DataView(this.dcSlot0Scratch.buffer);
    const srcBlend = view.getUint32(32, true) & 7;
    const dstBlend = view.getUint32(36, true) & 7;
    const displayCtrl = view.getUint32(92, true);
    const oitEnabled = (displayCtrl & DC_DISPLAY_CTRL_FLAG.OIT_ENABLED) !== 0;

    const isModVol = listType === DC_LIST_TYPE.OPAQUE_MV || listType === DC_LIST_TYPE.TRANSLUCENT_MV;
    const isTranslucent = listType === DC_LIST_TYPE.TRANSLUCENT;
    const isPunchThrough = listType === DC_LIST_TYPE.PUNCH_THROUGH;
    const isOitAccum = isTranslucent && oitPreferred && oitEnabled;
    const passKind: "opaque" | "punch-through" | "modvol" | "oit" | "blend" = isModVol
      ? "modvol"
      : isOitAccum
        ? "oit"
        : isTranslucent
          ? "blend"
          : isPunchThrough
            ? "punch-through"
            : "opaque";

    const gpuTopology: "triangle-list" | "triangle-strip" | "line-list" | "line-strip" | "point-list" =
      topology === GpuPrimitiveTopology.TriangleStrip
        ? "triangle-strip"
        : topology === GpuPrimitiveTopology.LineList
          ? "line-list"
          : topology === GpuPrimitiveTopology.LineStrip
            ? "line-strip"
            : topology === GpuPrimitiveTopology.PointList
              ? "point-list"
              : "triangle-list";

    const stripIndexFormat: "uint16" | "uint32" | undefined =
      (gpuTopology === "triangle-strip" || gpuTopology === "line-strip") && indexedFormat !== null
        ? indexedFormat
        : undefined;

    // Under WebGPU frontFace = "ccw", screen-space CCW triangles are front-facing and
    // screen-space CW triangles are back-facing in Y-up NDC.
    const cullMode: "none" | "front" | "back" =
      cullBits === DC_CULL_MODE.CULL_CCW
        ? "front"
        : cullBits === DC_CULL_MODE.CULL_CW
          ? "back"
          : "none";

    const effDepthWrite =
      passKind === "opaque" || passKind === "punch-through" || passKind === "blend"
        ? depthWrite
        : false;
    const key = `${passKind}:${gpuTopology}:${stripIndexFormat ?? "none"}:${effDepthWrite ? 1 : 0}:${depthFunc}:${cullMode}:${passKind === "blend" ? `${srcBlend}_${dstBlend}` : "n"}`;
    const cached = res.pipelineCache.get(key);
    if (cached) {
      return { pipeline: cached, isOitAccum, isModVol };
    }

    let entryPoint = "fs_dc_pvr2_opaque";
    let targetState: GPUColorTargetState = { format: "rgba8unorm" };
    if (passKind === "punch-through") {
      entryPoint = "fs_dc_pvr2_punch_through";
      targetState = { format: "rgba8unorm" };
    } else if (passKind === "modvol") {
      entryPoint = "fs_dc_pvr2_modvol";
      targetState = { format: "rgba8unorm", writeMask: 0 };
    } else if (passKind === "oit") {
      entryPoint = "fs_dc_pvr2_oit_accum";
      targetState = { format: "rgba8unorm", writeMask: 0 };
    } else if (passKind === "blend") {
      entryPoint = "fs_dc_pvr2_opaque";
      const sf = this.mapDcBlendFactorToWebGpu(srcBlend, true);
      const df = this.mapDcBlendFactorToWebGpu(dstBlend, false);
      targetState = {
        format: "rgba8unorm",
        blend: {
          color: { srcFactor: sf, dstFactor: df, operation: "add" },
          alpha: { srcFactor: sf, dstFactor: df, operation: "add" },
        },
      };
    }

    const created = this.device.createRenderPipeline({
      label: `wmul-dc-pvr2-pl-${key}`,
      layout: res.pipelineLayout,
      vertex: {
        module: res.shaderModule,
        entryPoint: "vs_dc_pvr2",
        buffers: res.vertexBuffers,
      },
      fragment: {
        module: res.shaderModule,
        entryPoint,
        targets: [targetState],
      },
      primitive: {
        topology: gpuTopology,
        ...(stripIndexFormat ? { stripIndexFormat } : {}),
        frontFace: "ccw",
        cullMode,
      },
      depthStencil: {
        format: "depth24plus",
        depthWriteEnabled: effDepthWrite,
        depthCompare: this.mapDcDepthCompare(depthFunc),
      },
    });
    res.pipelineCache.set(key, created);
    return { pipeline: created, isOitAccum, isModVol };
  }

  private getDcPvr2Sampler(res: DcGpu3dResources, texFlags: number): GPUSampler {
    const key = texFlags & 0x1f;
    const cached = res.samplerByFlags.get(key);
    if (cached) return cached;
    const modeU: "clamp-to-edge" | "repeat" | "mirror-repeat" =
      (key & DC_TEX_FLAG.CLAMP_U) !== 0
        ? "clamp-to-edge"
        : (key & DC_TEX_FLAG.FLIP_U) !== 0
          ? "mirror-repeat"
          : "repeat";
    const modeV: "clamp-to-edge" | "repeat" | "mirror-repeat" =
      (key & DC_TEX_FLAG.CLAMP_V) !== 0
        ? "clamp-to-edge"
        : (key & DC_TEX_FLAG.FLIP_V) !== 0
          ? "mirror-repeat"
          : "repeat";
    const filter: "nearest" | "linear" =
      (key & DC_TEX_FLAG.BILINEAR) !== 0 ? "linear" : "nearest";
    const created = this.device.createSampler({
      label: `wmul-dc-pvr2-smp-${key}`,
      magFilter: filter,
      minFilter: filter,
      addressModeU: modeU,
      addressModeV: modeV,
    });
    res.samplerByFlags.set(key, created);
    return created;
  }

  private ensureDcPvr2Resources(
    scale: 1 | 2 | 3 | 4,
    baseWidth: number,
    baseHeight: number,
  ): DcGpu3dResources {
    const targetWidth = baseWidth * scale;
    const targetHeight = baseHeight * scale;

    if (
      this.dcPvr2 &&
      this.dcPvr2.scale === scale &&
      this.dcPvr2.baseWidth === baseWidth &&
      this.dcPvr2.baseHeight === baseHeight
    ) {
      return this.dcPvr2;
    }

    if (this.dcPvr2) {
      this.rebuildDcPvr2Targets(this.dcPvr2, scale, baseWidth, baseHeight, targetWidth, targetHeight);
      return this.dcPvr2;
    }

    const slot0Stride = Math.max(256, this.device.limits?.minUniformBufferOffsetAlignment ?? 256);
    const slot1Stride =
      Math.ceil(DC_PVR2_UNIFORM_SLOT1_BYTES / slot0Stride) * slot0Stride;

    const bindGroupLayout = this.device.createBindGroupLayout({
      label: "wmul-dc-pvr2-bgl0",
      entries: [
        {
          binding: 0,
          visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT,
          buffer: {
            type: "uniform",
            hasDynamicOffset: true,
            minBindingSize: DC_PVR2_UNIFORM_SLOT0_BYTES,
          },
        },
        {
          binding: 1,
          visibility: GPUShaderStage.FRAGMENT,
          buffer: {
            type: "uniform",
            hasDynamicOffset: true,
            minBindingSize: DC_PVR2_UNIFORM_SLOT1_BYTES,
          },
        },
        {
          binding: 2,
          visibility: GPUShaderStage.FRAGMENT,
          sampler: { type: "filtering" },
        },
        {
          binding: 3,
          visibility: GPUShaderStage.FRAGMENT,
          texture: { sampleType: "float" },
        },
      ],
    });

    const oitBindGroupLayout = this.device.createBindGroupLayout({
      label: "wmul-dc-pvr2-bgl1-oit",
      entries: [
        { binding: 0, visibility: GPUShaderStage.FRAGMENT, buffer: { type: "storage" } },
        { binding: 1, visibility: GPUShaderStage.FRAGMENT, buffer: { type: "storage" } },
        { binding: 2, visibility: GPUShaderStage.FRAGMENT, buffer: { type: "storage" } },
        { binding: 3, visibility: GPUShaderStage.FRAGMENT, buffer: { type: "storage" } },
        { binding: 4, visibility: GPUShaderStage.FRAGMENT, buffer: { type: "storage" } },
      ],
    });

    const pipelineLayout = this.device.createPipelineLayout({
      label: "wmul-dc-pvr2-pl",
      bindGroupLayouts: [bindGroupLayout, oitBindGroupLayout],
    });

    const shaderModule = this.device.createShaderModule({
      label: "wmul-shader-dc-pvr2",
      code: DC_PVR2_WGSL,
    });

    const vertexBuffers: GPUVertexBufferLayout[] = [
      {
        arrayStride: DC_PVR2_VERTEX_STRIDE_BYTES,
        stepMode: "vertex",
        attributes: [
          { shaderLocation: 0, offset: 0, format: "float32x4" },
          { shaderLocation: 1, offset: 16, format: "float32x4" },
          { shaderLocation: 2, offset: 32, format: "float32x4" },
          { shaderLocation: 3, offset: 48, format: "float32x4" },
        ],
      },
    ];

    const resolvePipeline = this.device.createRenderPipeline({
      label: "wmul-dc-pvr2-resolve-pl",
      layout: pipelineLayout,
      vertex: { module: shaderModule, entryPoint: "vs_dc_pvr2_resolve" },
      fragment: {
        module: shaderModule,
        entryPoint: "fs_dc_pvr2_resolve",
        targets: [{ format: "rgba8unorm" }],
      },
      primitive: { topology: "triangle-list" },
    });

    const overlayBindGroupLayout = this.device.createBindGroupLayout({
      label: "wmul-dc-pvr2-overlay-bgl",
      entries: [
        {
          binding: 0,
          visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT,
          buffer: { type: "uniform" },
        },
        {
          binding: 1,
          visibility: GPUShaderStage.FRAGMENT,
          sampler: { type: "filtering" },
        },
        {
          binding: 2,
          visibility: GPUShaderStage.FRAGMENT,
          texture: { sampleType: "float" },
        },
      ],
    });
    const overlayPipelineLayout = this.device.createPipelineLayout({
      label: "wmul-dc-pvr2-overlay-pl-layout",
      bindGroupLayouts: [overlayBindGroupLayout],
    });
    const compositeMod = this.device.createShaderModule({
      label: "wmul-dc-pvr2-overlay",
      code: DC_PVR2_COMPOSITE_WGSL,
    });
    const overlayPipeline = this.device.createRenderPipeline({
      label: "wmul-dc-pvr2-overlay-pl",
      layout: overlayPipelineLayout,
      vertex: { module: compositeMod, entryPoint: "vs_main" },
      fragment: {
        module: compositeMod,
        entryPoint: "fs_main",
        targets: [{ format: this.format }],
      },
      primitive: { topology: "triangle-list" },
    });

    const slot0Buffer = this.device.createBuffer({
      label: `wmul-dc-pvr2-slot0-ring-${DC_SLOT0_INITIAL_SLOTS}`,
      size: DC_SLOT0_INITIAL_SLOTS * slot0Stride,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    packDcPvr2UniformSlot0(
      createDefaultDcPvr2Slot0(scale, baseWidth, baseHeight),
      this.dcSlot0Scratch,
    );
    this.device.queue.writeBuffer(slot0Buffer, 0, this.dcSlot0Scratch);

    const slot1FogBuffer = this.device.createBuffer({
      label: `wmul-dc-pvr2-slot1-fog-ring-${DC_SLOT1_INITIAL_SLOTS}`,
      size: DC_SLOT1_INITIAL_SLOTS * slot1Stride,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    packDcPvr2FogTable(createDefaultDcPvr2FogTable(), this.dcSlot1Scratch);
    this.device.queue.writeBuffer(slot1FogBuffer, 0, this.dcSlot1Scratch);

    const samplerDefault = this.device.createSampler({
      label: "wmul-dc-pvr2-smp-0",
      magFilter: "nearest",
      minFilter: "nearest",
      addressModeU: "repeat",
      addressModeV: "repeat",
    });
    const samplerByFlags = new Map<number, GPUSampler>([[0, samplerDefault]]);

    const defaultWhiteTex = this.device.createTexture({
      label: "wmul-dc-pvr2-white",
      size: [1, 1],
      format: "rgba8unorm",
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
    });
    this.device.queue.writeTexture(
      { texture: defaultWhiteTex },
      new Uint8Array([255, 255, 255, 255]),
      { bytesPerRow: 4, rowsPerImage: 1 },
      [1, 1],
    );
    const defaultWhiteView = defaultWhiteTex.createView();
    const defaultWhiteBg = this.createDcTextureBindGroup(
      { bindGroupLayout, slot0Buffer, slot1FogBuffer },
      samplerDefault,
      defaultWhiteView,
      "wmul-dc-pvr2-white-bg",
    );

    const initialVboBytes = 128 * 1024;
    const initialIboBytes = 32 * 1024;
    const vertexBuffer = this.device.createBuffer({
      label: "wmul-dc-pvr2-vbo",
      size: initialVboBytes,
      usage: (GPUBufferUsage.VERTEX ?? 0x20) | GPUBufferUsage.COPY_DST,
    });
    const indexBuffer = this.device.createBuffer({
      label: "wmul-dc-pvr2-ibo",
      size: initialIboBytes,
      usage: (GPUBufferUsage.INDEX ?? 0x10) | GPUBufferUsage.COPY_DST,
    });

    const overlayUniformBuffer = this.device.createBuffer({
      label: "wmul-dc-pvr2-overlay-uniforms",
      size: UNIFORM_BUFFER_BYTES,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });

    const res: DcGpu3dResources = {
      bindGroupLayout,
      oitBindGroupLayout,
      pipelineLayout,
      shaderModule,
      vertexBuffers,
      pipelineCache: new Map<string, GPURenderPipeline>(),
      resolvePipeline,
      slot0Buffer,
      slot0Stride,
      slot0CapacitySlots: DC_SLOT0_INITIAL_SLOTS,
      slot1FogBuffer,
      slot1Stride,
      slot1CapacitySlots: DC_SLOT1_INITIAL_SLOTS,
      samplerDefault,
      samplerByFlags,
      defaultWhiteTex,
      defaultWhiteView,
      defaultWhiteBg,
      overlayBindGroupLayout,
      overlayPipelineLayout,
      overlayPipeline,
      overlayUniformBuffer,
      vertexBuffer,
      vertexCapacityBytes: initialVboBytes,
      indexBuffer,
      indexCapacityBytes: initialIboBytes,
      scale,
      baseWidth,
      baseHeight,
      targetWidth,
      targetHeight,
      opaqueColorTarget: defaultWhiteTex,
      opaqueColorTargetView: defaultWhiteView,
      opaqueResolveBg: defaultWhiteBg,
      colorTarget: defaultWhiteTex,
      colorTargetView: defaultWhiteView,
      overlayBg: defaultWhiteBg,
      depthTarget: defaultWhiteTex,
      depthTargetView: defaultWhiteView,
      oitHeadsBuffer: slot0Buffer,
      oitCounterBuffer: slot0Buffer,
      oitCounterResetBuffer: slot0Buffer,
      oitNodesBuffer: slot0Buffer,
      mvMaskBuffer: slot0Buffer,
      opaqueDepthBuffer: slot0Buffer,
      oitMaxNodes: 0,
      oitBindGroup: defaultWhiteBg,
      rttTextures: [],
      rttViews: [],
      rttBindGroups: [],
      stagingReadbackBuf: null,
      stagingReadbackBytesPerRow: 0,
      stagingReadbackInFlight: false,
    };

    this.createDcPvr2Targets(res, scale, baseWidth, baseHeight, targetWidth, targetHeight);
    this.dcPvr2 = res;
    return res;
  }

  private createDcPvr2Targets(
    res: DcGpu3dResources,
    scale: 1 | 2 | 3 | 4,
    baseWidth: number,
    baseHeight: number,
    width: number,
    height: number,
  ): void {
    const texUsage =
      GPUTextureUsage.RENDER_ATTACHMENT |
      GPUTextureUsage.TEXTURE_BINDING |
      (GPUTextureUsage.COPY_SRC ?? 1) |
      GPUTextureUsage.COPY_DST;
    const storageUsage = GPUBufferUsage.STORAGE ?? 0x80;

    res.scale = scale;
    res.baseWidth = baseWidth;
    res.baseHeight = baseHeight;
    res.targetWidth = width;
    res.targetHeight = height;

    res.opaqueColorTarget = this.device.createTexture({
      label: `wmul-dc-pvr2-opaque-${width}x${height}`,
      size: [width, height],
      format: "rgba8unorm",
      usage: texUsage,
    });
    res.opaqueColorTargetView = res.opaqueColorTarget.createView();
    res.opaqueResolveBg = this.createDcTextureBindGroup(
      res,
      this.nearestSampler,
      res.opaqueColorTargetView,
      `wmul-dc-pvr2-resolve-bg-${width}x${height}`,
    );

    res.colorTarget = this.device.createTexture({
      label: `wmul-dc-pvr2-color-${width}x${height}`,
      size: [width, height],
      format: "rgba8unorm",
      usage: texUsage,
    });
    res.colorTargetView = res.colorTarget.createView();
    res.overlayBg = this.device.createBindGroup({
      label: `wmul-dc-pvr2-overlay-bg-${width}x${height}`,
      layout: res.overlayBindGroupLayout,
      entries: [
        { binding: 0, resource: { buffer: res.overlayUniformBuffer } },
        { binding: 1, resource: this.linearSampler },
        { binding: 2, resource: res.colorTargetView },
      ],
    });

    res.depthTarget = this.device.createTexture({
      label: `wmul-dc-pvr2-depth-${width}x${height}`,
      size: [width, height],
      format: "depth24plus",
      usage: GPUTextureUsage.RENDER_ATTACHMENT,
    });
    res.depthTargetView = res.depthTarget.createView();

    const pixelCount = Math.max(1, width * height);
    res.oitMaxNodes = Math.min(2_097_152, pixelCount * 4);
    res.oitHeadsBuffer = this.device.createBuffer({
      label: `wmul-dc-pvr2-oit-heads-${width}x${height}`,
      size: pixelCount * 4,
      usage: storageUsage | GPUBufferUsage.COPY_DST,
    });
    const initHeads = new Uint32Array(pixelCount);
    initHeads.fill(0xffffffff);
    this.device.queue.writeBuffer(res.oitHeadsBuffer, 0, initHeads);

    res.oitCounterBuffer = this.device.createBuffer({
      label: "wmul-dc-pvr2-oit-counter",
      size: 8,
      usage: storageUsage | GPUBufferUsage.COPY_DST,
    });
    const counterInit = new Uint32Array([0, res.oitMaxNodes]);
    this.device.queue.writeBuffer(res.oitCounterBuffer, 0, counterInit);

    res.oitCounterResetBuffer = this.device.createBuffer({
      label: "wmul-dc-pvr2-oit-counter-reset",
      size: 8,
      usage: (GPUBufferUsage.COPY_SRC ?? 4) | GPUBufferUsage.COPY_DST,
    });
    this.device.queue.writeBuffer(res.oitCounterResetBuffer, 0, counterInit);

    res.oitNodesBuffer = this.device.createBuffer({
      label: `wmul-dc-pvr2-oit-nodes-${res.oitMaxNodes}`,
      size: res.oitMaxNodes * 16,
      usage: storageUsage,
    });

    res.mvMaskBuffer = this.device.createBuffer({
      label: `wmul-dc-pvr2-mv-mask-${width}x${height}`,
      size: pixelCount * 4,
      usage: storageUsage | GPUBufferUsage.COPY_DST,
    });

    res.opaqueDepthBuffer = this.device.createBuffer({
      label: `wmul-dc-pvr2-opaque-depth-${width}x${height}`,
      size: pixelCount * 4,
      usage: storageUsage | GPUBufferUsage.COPY_DST,
    });

    res.oitBindGroup = this.device.createBindGroup({
      label: `wmul-dc-pvr2-oit-bg-${width}x${height}`,
      layout: res.oitBindGroupLayout,
      entries: [
        { binding: 0, resource: { buffer: res.oitHeadsBuffer } },
        { binding: 1, resource: { buffer: res.oitCounterBuffer } },
        { binding: 2, resource: { buffer: res.oitNodesBuffer } },
        { binding: 3, resource: { buffer: res.mvMaskBuffer } },
        { binding: 4, resource: { buffer: res.opaqueDepthBuffer } },
      ],
    });

    res.rttTextures = [];
    res.rttViews = [];
    res.rttBindGroups = [];
    for (let i = 0; i < DC_VIRTUAL_RTT_POOL_SIZE; i++) {
      const rtt = this.device.createTexture({
        label: `wmul-dc-rtt-${i + 1}-${width}x${height}`,
        size: [width, height],
        format: "rgba8unorm",
        usage: texUsage,
      });
      const rttView = rtt.createView();
      const bg = this.createDcTextureBindGroup(
        res,
        this.linearSampler,
        rttView,
        `wmul-dc-rtt-bg-${i + 1}-${width}x${height}`,
      );
      res.rttTextures.push(rtt);
      res.rttViews.push(rttView);
      res.rttBindGroups.push(bg);
    }

    const bpr = Math.ceil((width * 4) / 256) * 256;
    res.stagingReadbackBytesPerRow = bpr;
    res.stagingReadbackInFlight = false;
    res.stagingReadbackBuf = this.device.createBuffer({
      label: `wmul-dc-rtt-staging-${width}x${height}`,
      size: bpr * height,
      usage: (GPUBufferUsage.MAP_READ ?? 1) | GPUBufferUsage.COPY_DST,
    });
  }

  private rebuildDcPvr2Targets(
    res: DcGpu3dResources,
    scale: 1 | 2 | 3 | 4,
    baseWidth: number,
    baseHeight: number,
    width: number,
    height: number,
  ): void {
    res.opaqueColorTarget.destroy();
    res.colorTarget.destroy();
    res.depthTarget.destroy();
    res.oitHeadsBuffer.destroy();
    res.oitCounterBuffer.destroy();
    res.oitCounterResetBuffer.destroy();
    res.oitNodesBuffer.destroy();
    res.mvMaskBuffer.destroy();
    res.opaqueDepthBuffer.destroy();
    for (const rtt of res.rttTextures) {
      rtt.destroy();
    }
    res.stagingReadbackBuf?.destroy();
    this.createDcPvr2Targets(res, scale, baseWidth, baseHeight, width, height);
  }

  private disposeDcPvr2Resources(): void {
    if (!this.dcPvr2) return;
    this.dcPvr2.opaqueColorTarget.destroy();
    this.dcPvr2.colorTarget.destroy();
    this.dcPvr2.depthTarget.destroy();
    this.dcPvr2.oitHeadsBuffer.destroy();
    this.dcPvr2.oitCounterBuffer.destroy();
    this.dcPvr2.oitCounterResetBuffer.destroy();
    this.dcPvr2.oitNodesBuffer.destroy();
    this.dcPvr2.mvMaskBuffer.destroy();
    this.dcPvr2.opaqueDepthBuffer.destroy();
    for (const rtt of this.dcPvr2.rttTextures) {
      rtt.destroy();
    }
    this.dcPvr2.stagingReadbackBuf?.destroy();
    this.dcPvr2.defaultWhiteTex.destroy();
    this.dcPvr2.overlayUniformBuffer.destroy();
    this.dcPvr2.slot0Buffer.destroy();
    this.dcPvr2.slot1FogBuffer.destroy();
    this.dcPvr2.vertexBuffer.destroy();
    this.dcPvr2.indexBuffer.destroy();
    this.dcPvr2.pipelineCache.clear();
    this.dcPvr2 = null;
  }

  /**
   * Executes a locked `WGP1` `SHADER_SATURN_VDP1` (`ShaderPipelineId.SaturnVdp1 = 6`) stream:
   * - 48-byte `SaturnVdp1Vertex` layout (`pos`, `uv_tex`, `gouraud_color`)
   * - 64-byte Slot-0 uniform ring (`viewport_params`, `clip_rect`, `color_offset`, `flags_ext`)
   * - Distorted-quad projective UV recovery, clipping windows, mesh dither vs smooth 50% alpha,
   *   half-luminance, half-transparent, Gouraud shading, shadow sprites, VDP2 color offset,
   *   Virtual RTT `rt=1 -> rt=0` compositing at `1x-4x` scale, and async 1-frame readback.
   */
  private executeSaturnVdp1Commands(
    cmdBytes: Uint8Array,
    scale: 1 | 2 | 3 | 4,
    frameIndex: number,
    t0: number,
  ): Gpu3dExecutionMetrics {
    this.active3dPipeline = ShaderPipelineId.SaturnVdp1;
    const disp = detectSaturnDisplayDimensions(cmdBytes);
    const res = this.ensureSaturnVdp1Resources(scale, disp.width, disp.height);

    let slot0WritesNeeded = 2;
    let totalVertexUploadBytes = 0;
    let totalIndexUploadBytes = 0;
    for (const cmd of iterateGpuCommands(cmdBytes)) {
      if (
        (cmd.opcode === GpuCommandOpcode.SetUniforms && cmd.slot === 0) ||
        cmd.opcode === GpuCommandOpcode.BindPipeline
      ) {
        slot0WritesNeeded++;
      } else if (cmd.opcode === GpuCommandOpcode.UploadVertices) {
        totalVertexUploadBytes += Math.max(4, (cmd.data.byteLength + 3) & ~3);
      } else if (cmd.opcode === GpuCommandOpcode.UploadIndices) {
        totalIndexUploadBytes += Math.max(4, (cmd.data.byteLength + 3) & ~3);
      }
    }
    this.ensureSaturnSlot0Capacity(res, slot0WritesNeeded);
    if (totalVertexUploadBytes > res.vertexCapacityBytes) {
      res.vertexBuffer.destroy();
      res.vertexCapacityBytes = Math.max(totalVertexUploadBytes, res.vertexCapacityBytes * 2);
      res.vertexBuffer = this.device.createBuffer({
        label: "wmul-saturn-vdp1-vbo",
        size: res.vertexCapacityBytes,
        usage: (GPUBufferUsage.VERTEX ?? 0x20) | GPUBufferUsage.COPY_DST,
      });
    }
    if (totalIndexUploadBytes > res.indexCapacityBytes) {
      res.indexBuffer.destroy();
      res.indexCapacityBytes = Math.max(totalIndexUploadBytes, res.indexCapacityBytes * 2);
      res.indexBuffer = this.device.createBuffer({
        label: "wmul-saturn-vdp1-ibo",
        size: res.indexCapacityBytes,
        usage: (GPUBufferUsage.INDEX ?? 0x10) | GPUBufferUsage.COPY_DST,
      });
    }

    let commandCount = 0;
    let passCount = 0;
    let drawCalls = 0;
    let trianglesSubmitted = 0;
    let texturesUploaded = 0;
    let textureCacheHits = 0;
    let rttCaptures = 0;
    let rttBinds = 0;

    let activeBindGroup: GPUBindGroup = res.defaultWhiteBg;
    let activeIndexFormat: "uint16" | "uint32" = "uint16";
    let activeRenderTargetId = 0;
    let activeBlendMode = new DataView(this.saturnSlot0Scratch.buffer).getUint32(52, true);
    let activeUniformFlags = new DataView(this.saturnSlot0Scratch.buffer).getUint32(56, true);
    let activeMeshSmooth =
      new DataView(this.saturnSlot0Scratch.buffer).getFloat32(12, true) >= 0.5;
    let nextSlot0Index = 0;
    let activeSlot0Offset = 0;
    let nextVertexOffset = 0;
    let activeVertexOffset = 0;
    let nextIndexOffset = 0;
    let activeIndexOffset = 0;
    let wroteSlot0ThisFrame = false;
    let pendingReadback: {
      rttId: number;
      staging: GPUBuffer;
      bpr: number;
      w: number;
      h: number;
    } | null = null;
    const passRef: { current: GPURenderPassEncoder | null } = { current: null };
    const encoder = this.device.createCommandEncoder({ label: "wmul-saturn-vdp1" });

    const commitSaturnSlot0 = (): void => {
      const slotIdx = nextSlot0Index++;
      activeSlot0Offset = slotIdx * res.slot0Stride;
      wroteSlot0ThisFrame = true;
      this.device.queue.writeBuffer(res.slot0Buffer, activeSlot0Offset, this.saturnSlot0Scratch);
    };

    const ensureSlot0WrittenForDraw = (): void => {
      if (!wroteSlot0ThisFrame) {
        commitSaturnSlot0();
      }
    };

    const closePassIfOpen = (): void => {
      if (passRef.current) {
        passRef.current.end();
        passRef.current = null;
      }
    };

    const effectiveBlendKey = (): number => {
      if (activeBlendMode === SATURN_BLEND_MODE.OPAQUE) {
        return activeMeshSmooth || (activeUniformFlags & SATURN_UNIFORM_FLAG.VDP1_MESH_SMOOTH) !== 0
          ? SATURN_BLEND_MODE.HALF_TRANS
          : SATURN_BLEND_MODE.OPAQUE;
      }
      return Math.min(4, activeBlendMode);
    };

    const ensurePassOpen = (
      renderTargetId = activeRenderTargetId,
      clearFlags = 0,
      clearRgba = 0,
      clearDepth = 1.0,
    ): GPURenderPassEncoder => {
      if (passRef.current) return passRef.current;
      const [r, g, b, a] = unpackRgba32ToFloat4(clearRgba);
      const isRtt = renderTargetId >= 1 && renderTargetId <= SATURN_VIRTUAL_RTT_POOL_SIZE;
      const colorView = isRtt
        ? (res.rttViews[renderTargetId - 1] ?? res.colorTargetView)
        : res.colorTargetView;
      const pass = encoder.beginRenderPass({
        colorAttachments: [
          {
            view: colorView,
            clearValue: { r, g, b, a },
            loadOp: (clearFlags & 1) !== 0 ? "clear" : "load",
            storeOp: "store",
          },
        ],
        depthStencilAttachment: {
          view: res.depthTargetView,
          depthClearValue: clearDepth,
          depthLoadOp: (clearFlags & 2) !== 0 ? "clear" : "load",
          depthStoreOp: "store",
        },
      });
      ensureSlot0WrittenForDraw();
      const pipeline = this.resolveSaturnVdp1Pipeline(
        res,
        GpuPrimitiveTopology.TriangleList,
        effectiveBlendKey(),
        null,
      );
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, activeBindGroup, [activeSlot0Offset]);
      pass.setVertexBuffer?.(0, res.vertexBuffer, activeVertexOffset);
      pass.setViewport(0, 0, res.targetWidth, res.targetHeight, 0, 1);
      passRef.current = pass;
      return pass;
    };

    for (const cmd of iterateGpuCommands(cmdBytes)) {
      commandCount++;
      switch (cmd.opcode) {
        case GpuCommandOpcode.BeginPass: {
          closePassIfOpen();
          passCount++;
          activeRenderTargetId = cmd.renderTargetId;
          if (cmd.renderTargetId === 0) {
            this.hasActive3dFrame = true;
          }
          ensurePassOpen(cmd.renderTargetId, cmd.clearFlags, cmd.clearRgba, cmd.clearDepth);
          break;
        }
        case GpuCommandOpcode.EndPass: {
          closePassIfOpen();
          break;
        }
        case GpuCommandOpcode.BindPipeline: {
          const dec = unpackSaturnVdp1BindFlags(cmd.flags);
          activeBlendMode = dec.blendMode;
          activeUniformFlags = dec.uniformFlags;
          const view = new DataView(this.saturnSlot0Scratch.buffer);
          view.setFloat32(8, scale, true);
          view.setUint32(48, dec.passKind >>> 0, true);
          view.setUint32(52, dec.blendMode >>> 0, true);
          view.setUint32(56, dec.uniformFlags >>> 0, true);
          commitSaturnSlot0();
          if (passRef.current) {
            const pipeline = this.resolveSaturnVdp1Pipeline(
              res,
              GpuPrimitiveTopology.TriangleList,
              effectiveBlendKey(),
              null,
            );
            passRef.current.setPipeline(pipeline);
            passRef.current.setBindGroup(0, activeBindGroup, [activeSlot0Offset]);
          }
          break;
        }
        case GpuCommandOpcode.SetViewport: {
          const pass = ensurePassOpen();
          pass.setViewport(
            cmd.x * scale,
            cmd.y * scale,
            Math.max(1, cmd.width * scale),
            Math.max(1, cmd.height * scale),
            cmd.minDepth,
            cmd.maxDepth,
          );
          break;
        }
        case GpuCommandOpcode.SetScissor: {
          const pass = ensurePassOpen();
          const sx = Math.max(0, Math.min(res.targetWidth, Math.round(cmd.x * scale)));
          const sy = Math.max(0, Math.min(res.targetHeight, Math.round(cmd.y * scale)));
          const sw = Math.max(0, Math.min(res.targetWidth - sx, Math.round(cmd.width * scale)));
          const sh = Math.max(0, Math.min(res.targetHeight - sy, Math.round(cmd.height * scale)));
          pass.setScissorRect?.(sx, sy, sw, sh);
          break;
        }
        case GpuCommandOpcode.UploadTexture: {
          const cached = this.saturnTex3dCache.get(cmd.contentHash);
          if (cached) {
            textureCacheHits++;
          } else {
            texturesUploaded++;
            const tw = Math.max(1, cmd.width);
            const th = Math.max(1, cmd.height);
            const texture = this.device.createTexture({
              label: `wmul-saturn-vdp1-tex-${tw}x${th}`,
              size: [tw, th],
              format: "rgba8unorm",
              usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
            });
            this.device.queue.writeTexture(
              { texture },
              cmd.data as unknown as BufferSource,
              { bytesPerRow: tw * 4, rowsPerImage: th },
              [tw, th],
            );
            const view = texture.createView();
            const sampler = (cmd.texFlags & 1) !== 0 ? res.samplerLinear : res.samplerNearest;
            const bindGroup = this.createSaturnTextureBindGroup(
              res,
              sampler,
              view,
              "wmul-saturn-vdp1-tex-bg",
            );
            this.saturnTex3dCache.set(cmd.contentHash, {
              width: tw,
              height: th,
              texFlags: cmd.texFlags,
              texture,
              view,
              bindGroup,
            });
          }
          break;
        }
        case GpuCommandOpcode.BindTexture: {
          const entry = this.saturnTex3dCache.get(cmd.contentHash);
          activeBindGroup = entry ? entry.bindGroup : res.defaultWhiteBg;
          if (passRef.current) {
            passRef.current.setBindGroup(0, activeBindGroup, [activeSlot0Offset]);
          }
          break;
        }
        case GpuCommandOpcode.SetUniforms: {
          if (cmd.slot === 0 && cmd.data.byteLength >= SATURN_VDP1_UNIFORM_SLOT0_BYTES) {
            this.saturnSlot0Scratch.set(cmd.data.subarray(0, SATURN_VDP1_UNIFORM_SLOT0_BYTES));
            const view = new DataView(this.saturnSlot0Scratch.buffer);
            view.setFloat32(8, scale, true);
            activeMeshSmooth = view.getFloat32(12, true) >= 0.5;
            activeBlendMode = view.getUint32(52, true);
            activeUniformFlags = view.getUint32(56, true);
            commitSaturnSlot0();
            if (passRef.current) {
              passRef.current.setBindGroup(0, activeBindGroup, [activeSlot0Offset]);
            }
          }
          break;
        }
        case GpuCommandOpcode.UploadVertices: {
          const alignedLen = Math.max(4, (cmd.data.byteLength + 3) & ~3);
          activeVertexOffset = nextVertexOffset;
          if (cmd.data.byteLength > 0) {
            this.writeBufferAligned4At(res.vertexBuffer, activeVertexOffset, cmd.data);
          }
          nextVertexOffset += alignedLen;
          if (passRef.current) {
            passRef.current.setVertexBuffer?.(0, res.vertexBuffer, activeVertexOffset);
          }
          break;
        }
        case GpuCommandOpcode.UploadIndices: {
          activeIndexFormat = cmd.indexFormat === GpuIndexFormat.Uint32 ? "uint32" : "uint16";
          const alignedLen = Math.max(4, (cmd.data.byteLength + 3) & ~3);
          activeIndexOffset = nextIndexOffset;
          if (cmd.data.byteLength > 0) {
            this.writeBufferAligned4At(res.indexBuffer, activeIndexOffset, cmd.data);
          }
          nextIndexOffset += alignedLen;
          if (passRef.current) {
            passRef.current.setIndexBuffer?.(res.indexBuffer, activeIndexFormat, activeIndexOffset);
          }
          break;
        }
        case GpuCommandOpcode.DrawArrays: {
          ensureSlot0WrittenForDraw();
          const pass = ensurePassOpen();
          const pipeline = this.resolveSaturnVdp1Pipeline(
            res,
            cmd.topology,
            effectiveBlendKey(),
            null,
          );
          pass.setPipeline(pipeline);
          pass.setBindGroup(0, activeBindGroup, [activeSlot0Offset]);
          pass.setVertexBuffer?.(0, res.vertexBuffer, activeVertexOffset);
          pass.draw(cmd.vertexCount, 1, cmd.firstVertex, 0);
          drawCalls++;
          trianglesSubmitted += countSubmittedTriangles(cmd.topology, cmd.vertexCount);
          break;
        }
        case GpuCommandOpcode.DrawIndexed: {
          ensureSlot0WrittenForDraw();
          const pass = ensurePassOpen();
          const pipeline = this.resolveSaturnVdp1Pipeline(
            res,
            cmd.topology,
            effectiveBlendKey(),
            activeIndexFormat,
          );
          pass.setPipeline(pipeline);
          pass.setBindGroup(0, activeBindGroup, [activeSlot0Offset]);
          pass.setVertexBuffer?.(0, res.vertexBuffer, activeVertexOffset);
          pass.setIndexBuffer?.(res.indexBuffer, activeIndexFormat, activeIndexOffset);
          pass.drawIndexed?.(cmd.indexCount, 1, cmd.firstIndex, cmd.baseVertex, 0);
          drawCalls++;
          trianglesSubmitted += countSubmittedTriangles(cmd.topology, cmd.indexCount);
          break;
        }
        case GpuCommandOpcode.BindVirtualRtt: {
          const rttIdx = resolveSaturnRttSlotIndex(cmd.rttId);
          rttBinds++;
          activeBindGroup = res.rttBindGroups[rttIdx] ?? res.defaultWhiteBg;
          if (passRef.current) {
            passRef.current.setBindGroup(0, activeBindGroup, [activeSlot0Offset]);
          }
          break;
        }
        case GpuCommandOpcode.CaptureVirtualRtt: {
          closePassIfOpen();
          const rttIdx = resolveSaturnRttSlotIndex(cmd.rttId);
          rttCaptures++;
          const srcTex =
            activeRenderTargetId >= 1 && activeRenderTargetId <= SATURN_VIRTUAL_RTT_POOL_SIZE
              ? (res.rttTextures[activeRenderTargetId - 1] ?? res.colorTarget)
              : res.colorTarget;
          const dstTex = res.rttTextures[rttIdx];
          if (dstTex) {
            if (srcTex !== dstTex) {
              encoder.copyTextureToTexture?.(
                { texture: srcTex },
                { texture: dstTex },
                [res.targetWidth, res.targetHeight],
              );
            }
            if (
              (cmd.flags & CAPTURE_RTT_FLAG.ASYNC_CPU_READBACK) !== 0 &&
              !res.stagingReadbackInFlight &&
              res.stagingReadbackBuf &&
              encoder.copyTextureToBuffer
            ) {
              res.stagingReadbackInFlight = true;
              const staging = res.stagingReadbackBuf;
              const bpr = res.stagingReadbackBytesPerRow;
              encoder.copyTextureToBuffer(
                { texture: dstTex },
                { buffer: staging, bytesPerRow: bpr, rowsPerImage: res.targetHeight },
                [res.targetWidth, res.targetHeight],
              );
              pendingReadback = {
                rttId: cmd.rttId,
                staging,
                bpr,
                w: res.targetWidth,
                h: res.targetHeight,
              };
            }
          }
          break;
        }
        default:
          break;
      }
    }

    closePassIfOpen();
    this.device.queue.submit([encoder.finish()]);
    if (pendingReadback) {
      const rb = pendingReadback;
      this.rttReadback.scheduleReadback(rb.rttId, frameIndex, scale, rb.w, rb.h, async () => {
        try {
          if (
            this.saturnVdp1?.stagingReadbackBuf !== rb.staging ||
            !rb.staging.mapAsync ||
            !rb.staging.getMappedRange ||
            !rb.staging.unmap
          ) {
            return null;
          }
          const mapReadMode = typeof GPUMapMode !== "undefined" ? GPUMapMode.READ : 1;
          await rb.staging.mapAsync(mapReadMode);
          if (this.saturnVdp1?.stagingReadbackBuf !== rb.staging) {
            return null;
          }
          try {
            const mapped = new Uint8Array(rb.staging.getMappedRange());
            const tight = new Uint8Array(rb.w * rb.h * 4);
            const rowBytes = rb.w * 4;
            for (let y = 0; y < rb.h; y++) {
              tight.set(mapped.subarray(y * rb.bpr, y * rb.bpr + rowBytes), y * rowBytes);
            }
            return tight;
          } finally {
            rb.staging.unmap();
          }
        } finally {
          if (this.saturnVdp1 && this.saturnVdp1.stagingReadbackBuf === rb.staging) {
            this.saturnVdp1.stagingReadbackInFlight = false;
          }
        }
      });
    }

    const metrics: Gpu3dExecutionMetrics = {
      backend: "webgpu",
      internalScale: scale,
      targetWidth: res.targetWidth,
      targetHeight: res.targetHeight,
      commandCount,
      passCount,
      drawCalls,
      trianglesSubmitted,
      texturesUploaded,
      textureCacheHits,
      textureCacheSize: this.saturnTex3dCache.size,
      rttCaptures,
      rttBinds,
      gpuMs: performance.now() - t0,
    };
    this.last3dMetrics = metrics;
    return metrics;
  }

  private createSaturnTextureBindGroup(
    res: Pick<SaturnGpu3dResources, "bindGroupLayout" | "slot0Buffer">,
    sampler: GPUSampler,
    view: GPUTextureView,
    label: string,
  ): GPUBindGroup {
    return this.device.createBindGroup({
      label,
      layout: res.bindGroupLayout,
      entries: [
        {
          binding: 0,
          resource: {
            buffer: res.slot0Buffer,
            offset: 0,
            size: SATURN_VDP1_UNIFORM_SLOT0_BYTES,
          },
        },
        { binding: 1, resource: sampler },
        { binding: 2, resource: view },
      ],
    });
  }

  private rebuildSaturnMainBindGroups(res: SaturnGpu3dResources): void {
    res.defaultWhiteBg = this.createSaturnTextureBindGroup(
      res,
      res.samplerNearest,
      res.defaultWhiteView,
      "wmul-saturn-vdp1-white-bg",
    );
    for (let i = 0; i < res.rttViews.length; i++) {
      res.rttBindGroups[i] = this.createSaturnTextureBindGroup(
        res,
        res.samplerNearest,
        res.rttViews[i]!,
        `wmul-saturn-rtt-bg-${i + 1}-${res.targetWidth}x${res.targetHeight}`,
      );
    }
    for (const entry of this.saturnTex3dCache.values()) {
      const sampler = (entry.texFlags & 1) !== 0 ? res.samplerLinear : res.samplerNearest;
      entry.bindGroup = this.createSaturnTextureBindGroup(
        res,
        sampler,
        entry.view,
        "wmul-saturn-vdp1-tex-bg",
      );
    }
  }

  private ensureSaturnSlot0Capacity(res: SaturnGpu3dResources, neededSlots: number): void {
    if (neededSlots <= res.slot0CapacitySlots) return;
    let nextSlots = Math.max(SATURN_SLOT0_INITIAL_SLOTS, res.slot0CapacitySlots);
    while (nextSlots < neededSlots) {
      nextSlots *= 2;
    }
    res.slot0Buffer.destroy();
    res.slot0CapacitySlots = nextSlots;
    res.slot0Buffer = this.device.createBuffer({
      label: `wmul-saturn-vdp1-slot0-ring-${nextSlots}`,
      size: nextSlots * res.slot0Stride,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    this.rebuildSaturnMainBindGroups(res);
  }

  private resolveSaturnVdp1Pipeline(
    res: SaturnGpu3dResources,
    topology: GpuPrimitiveTopology,
    blendMode: number,
    indexFormat: "uint16" | "uint32" | null,
  ): GPURenderPipeline {
    const topoStr: "point-list" | "line-list" | "line-strip" | "triangle-list" | "triangle-strip" =
      topology === GpuPrimitiveTopology.PointList
        ? "point-list"
        : topology === GpuPrimitiveTopology.LineList
          ? "line-list"
          : topology === GpuPrimitiveTopology.LineStrip
            ? "line-strip"
            : topology === GpuPrimitiveTopology.TriangleStrip
              ? "triangle-strip"
              : "triangle-list";
    const isStrip = topoStr === "line-strip" || topoStr === "triangle-strip";
    const stripFmt = isStrip && indexFormat ? indexFormat : "none";
    const key = `${topoStr}:${blendMode}:${stripFmt}`;
    const cached = res.pipelineCache.get(key);
    if (cached) return cached;

    let blend: GPUBlendState | undefined;
    if (blendMode === SATURN_BLEND_MODE.ADDITIVE) {
      blend = {
        color: { operation: "add", srcFactor: "src-alpha", dstFactor: "one" },
        alpha: { operation: "add", srcFactor: "one", dstFactor: "one-minus-src-alpha" },
      };
    } else if (blendMode === SATURN_BLEND_MODE.SHADOW) {
      blend = {
        color: { operation: "add", srcFactor: "zero", dstFactor: "one-minus-src-alpha" },
        alpha: { operation: "add", srcFactor: "zero", dstFactor: "one" },
      };
    } else if (
      blendMode === SATURN_BLEND_MODE.HALF_TRANS ||
      blendMode === SATURN_BLEND_MODE.RATIO_ALPHA
    ) {
      blend = {
        color: { operation: "add", srcFactor: "src-alpha", dstFactor: "one-minus-src-alpha" },
        alpha: { operation: "add", srcFactor: "one", dstFactor: "one-minus-src-alpha" },
      };
    }

    const pipeline = this.device.createRenderPipeline({
      label: `wmul-saturn-vdp1-${key}`,
      layout: res.pipelineLayout,
      vertex: {
        module: res.shaderModule,
        entryPoint: "vs_saturn_vdp1",
        buffers: res.vertexBuffers,
      },
      fragment: {
        module: res.shaderModule,
        entryPoint: "fs_saturn_vdp1",
        targets: [
          {
            format: "rgba8unorm",
            ...(blend ? { blend } : {}),
          },
        ],
      },
      primitive: {
        topology: topoStr,
        cullMode: "none",
        ...(isStrip && indexFormat ? { stripIndexFormat: indexFormat } : {}),
      },
      depthStencil: {
        format: "depth24plus",
        depthWriteEnabled: false,
        depthCompare: "always",
      },
    });
    res.pipelineCache.set(key, pipeline);
    return pipeline;
  }

  private ensureSaturnVdp1Resources(
    scale: 1 | 2 | 3 | 4,
    baseWidth: number,
    baseHeight: number,
  ): SaturnGpu3dResources {
    const targetWidth = baseWidth * scale;
    const targetHeight = baseHeight * scale;
    if (
      this.saturnVdp1 &&
      this.saturnVdp1.scale === scale &&
      this.saturnVdp1.baseWidth === baseWidth &&
      this.saturnVdp1.baseHeight === baseHeight
    ) {
      return this.saturnVdp1;
    }
    if (this.saturnVdp1) {
      this.rebuildSaturnVdp1Targets(
        this.saturnVdp1,
        scale,
        baseWidth,
        baseHeight,
        targetWidth,
        targetHeight,
      );
      return this.saturnVdp1;
    }

    const shaderModule = this.device.createShaderModule({
      label: "wmul-saturn-vdp1-wgsl",
      code: SATURN_VDP1_WGSL,
    });
    const bindGroupLayout = this.device.createBindGroupLayout({
      label: "wmul-saturn-vdp1-bgl",
      entries: [
        {
          binding: 0,
          visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT,
          buffer: {
            type: "uniform",
            hasDynamicOffset: true,
            minBindingSize: SATURN_VDP1_UNIFORM_SLOT0_BYTES,
          },
        },
        { binding: 1, visibility: GPUShaderStage.FRAGMENT, sampler: { type: "filtering" } },
        { binding: 2, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: "float" } },
      ],
    });
    const pipelineLayout = this.device.createPipelineLayout({
      label: "wmul-saturn-vdp1-pl",
      bindGroupLayouts: [bindGroupLayout],
    });
    const vertexBuffers: GPUVertexBufferLayout[] = [
      {
        arrayStride: SATURN_VDP1_VERTEX_STRIDE_BYTES,
        stepMode: "vertex",
        attributes: [
          { format: "float32x4", offset: 0, shaderLocation: 0 },
          { format: "float32x4", offset: 16, shaderLocation: 1 },
          { format: "float32x4", offset: 32, shaderLocation: 2 },
        ],
      },
    ];

    const alignRaw = this.device.limits?.minUniformBufferOffsetAlignment ?? 256;
    const slot0Stride = Math.max(256, Math.ceil(SATURN_VDP1_UNIFORM_SLOT0_BYTES / alignRaw) * alignRaw);
    const slot0Buffer = this.device.createBuffer({
      label: `wmul-saturn-vdp1-slot0-ring-${SATURN_SLOT0_INITIAL_SLOTS}`,
      size: SATURN_SLOT0_INITIAL_SLOTS * slot0Stride,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    packSaturnVdp1UniformSlot0(
      createDefaultSaturnVdp1Slot0(scale, baseWidth, baseHeight),
      this.saturnSlot0Scratch,
    );
    this.device.queue.writeBuffer(slot0Buffer, 0, this.saturnSlot0Scratch);

    const samplerNearest = this.device.createSampler({
      label: "wmul-saturn-nearest",
      magFilter: "nearest",
      minFilter: "nearest",
      addressModeU: "clamp-to-edge",
      addressModeV: "clamp-to-edge",
    });
    const samplerLinear = this.device.createSampler({
      label: "wmul-saturn-linear",
      magFilter: "linear",
      minFilter: "linear",
      addressModeU: "clamp-to-edge",
      addressModeV: "clamp-to-edge",
    });

    const defaultWhiteTex = this.device.createTexture({
      label: "wmul-saturn-default-white",
      size: [1, 1],
      format: "rgba8unorm",
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
    });
    this.device.queue.writeTexture(
      { texture: defaultWhiteTex },
      new Uint8Array([255, 255, 255, 255]),
      { bytesPerRow: 4, rowsPerImage: 1 },
      [1, 1],
    );
    const defaultWhiteView = defaultWhiteTex.createView();

    const overlayModule = this.device.createShaderModule({
      label: "wmul-saturn-vdp1-composite",
      code: SATURN_VDP1_COMPOSITE_WGSL,
    });
    const overlayBindGroupLayout = this.device.createBindGroupLayout({
      label: "wmul-saturn-vdp1-overlay-bgl",
      entries: [
        { binding: 0, visibility: GPUShaderStage.FRAGMENT, buffer: { type: "uniform" } },
        { binding: 1, visibility: GPUShaderStage.FRAGMENT, sampler: { type: "filtering" } },
        { binding: 2, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: "float" } },
      ],
    });
    const overlayPipelineLayout = this.device.createPipelineLayout({
      label: "wmul-saturn-vdp1-overlay-pl",
      bindGroupLayouts: [overlayBindGroupLayout],
    });
    const overlayPipeline = this.device.createRenderPipeline({
      label: "wmul-saturn-vdp1-overlay-pipe",
      layout: overlayPipelineLayout,
      vertex: { module: overlayModule, entryPoint: "vs_main" },
      fragment: {
        module: overlayModule,
        entryPoint: "fs_main",
        targets: [{ format: this.format }],
      },
      primitive: { topology: "triangle-list" },
    });
    const overlayUniformBuffer = this.device.createBuffer({
      label: "wmul-saturn-vdp1-overlay-u",
      size: UNIFORM_BUFFER_BYTES,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });

    const vertexCapacityBytes = 256 * 1024;
    const vertexBuffer = this.device.createBuffer({
      label: "wmul-saturn-vdp1-vbo",
      size: vertexCapacityBytes,
      usage: (GPUBufferUsage.VERTEX ?? 0x20) | GPUBufferUsage.COPY_DST,
    });
    const indexCapacityBytes = 64 * 1024;
    const indexBuffer = this.device.createBuffer({
      label: "wmul-saturn-vdp1-ibo",
      size: indexCapacityBytes,
      usage: (GPUBufferUsage.INDEX ?? 0x10) | GPUBufferUsage.COPY_DST,
    });

    const res: SaturnGpu3dResources = {
      bindGroupLayout,
      pipelineLayout,
      shaderModule,
      vertexBuffers,
      pipelineCache: new Map(),
      slot0Buffer,
      slot0Stride,
      slot0CapacitySlots: SATURN_SLOT0_INITIAL_SLOTS,
      samplerNearest,
      samplerLinear,
      defaultWhiteTex,
      defaultWhiteView,
      defaultWhiteBg: null as unknown as GPUBindGroup,
      overlayBindGroupLayout,
      overlayPipelineLayout,
      overlayPipeline,
      overlayUniformBuffer,
      vertexBuffer,
      vertexCapacityBytes,
      indexBuffer,
      indexCapacityBytes,
      scale,
      baseWidth,
      baseHeight,
      targetWidth,
      targetHeight,
      colorTarget: null as unknown as GPUTexture,
      colorTargetView: null as unknown as GPUTextureView,
      overlayBg: null as unknown as GPUBindGroup,
      depthTarget: null as unknown as GPUTexture,
      depthTargetView: null as unknown as GPUTextureView,
      rttTextures: [],
      rttViews: [],
      rttBindGroups: [],
      stagingReadbackBuf: null,
      stagingReadbackBytesPerRow: 0,
      stagingReadbackInFlight: false,
    };

    this.createSaturnVdp1Targets(res, scale, baseWidth, baseHeight, targetWidth, targetHeight);
    this.saturnVdp1 = res;
    return res;
  }

  private createSaturnVdp1Targets(
    res: SaturnGpu3dResources,
    scale: 1 | 2 | 3 | 4,
    baseWidth: number,
    baseHeight: number,
    width: number,
    height: number,
  ): void {
    res.scale = scale;
    res.baseWidth = baseWidth;
    res.baseHeight = baseHeight;
    res.targetWidth = width;
    res.targetHeight = height;

    const colorUsage =
      GPUTextureUsage.RENDER_ATTACHMENT |
      GPUTextureUsage.TEXTURE_BINDING |
      (GPUTextureUsage.COPY_SRC ?? 0x01) |
      GPUTextureUsage.COPY_DST;

    res.colorTarget = this.device.createTexture({
      label: `wmul-saturn-vdp1-color-${width}x${height}`,
      size: [width, height],
      format: "rgba8unorm",
      usage: colorUsage,
    });
    res.colorTargetView = res.colorTarget.createView();

    res.overlayBg = this.device.createBindGroup({
      label: `wmul-saturn-vdp1-overlay-bg-${width}x${height}`,
      layout: res.overlayBindGroupLayout,
      entries: [
        { binding: 0, resource: { buffer: res.overlayUniformBuffer } },
        { binding: 1, resource: this.nearestSampler },
        { binding: 2, resource: res.colorTargetView },
      ],
    });

    res.depthTarget = this.device.createTexture({
      label: `wmul-saturn-vdp1-depth-${width}x${height}`,
      size: [width, height],
      format: "depth24plus",
      usage: GPUTextureUsage.RENDER_ATTACHMENT,
    });
    res.depthTargetView = res.depthTarget.createView();

    res.rttTextures = [];
    res.rttViews = [];
    res.rttBindGroups = [];
    for (let i = 0; i < SATURN_VIRTUAL_RTT_POOL_SIZE; i++) {
      const rttTex = this.device.createTexture({
        label: `wmul-saturn-rtt-${i + 1}-${width}x${height}`,
        size: [width, height],
        format: "rgba8unorm",
        usage: colorUsage,
      });
      const rttView = rttTex.createView();
      res.rttTextures.push(rttTex);
      res.rttViews.push(rttView);
    }

    this.rebuildSaturnMainBindGroups(res);

    const bpr = Math.ceil((width * 4) / 256) * 256;
    res.stagingReadbackBytesPerRow = bpr;
    res.stagingReadbackInFlight = false;
    res.stagingReadbackBuf =
      typeof GPUBufferUsage.MAP_READ === "number"
        ? this.device.createBuffer({
            label: `wmul-saturn-rtt-readback-${width}x${height}`,
            size: bpr * height,
            usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
          })
        : null;
  }

  private rebuildSaturnVdp1Targets(
    res: SaturnGpu3dResources,
    scale: 1 | 2 | 3 | 4,
    baseWidth: number,
    baseHeight: number,
    width: number,
    height: number,
  ): void {
    res.colorTarget.destroy();
    res.depthTarget.destroy();
    for (const rtt of res.rttTextures) {
      rtt.destroy();
    }
    res.stagingReadbackBuf?.destroy();
    this.createSaturnVdp1Targets(res, scale, baseWidth, baseHeight, width, height);
  }

  private disposeSaturnVdp1Resources(): void {
    if (!this.saturnVdp1) return;
    this.saturnVdp1.colorTarget.destroy();
    this.saturnVdp1.depthTarget.destroy();
    for (const rtt of this.saturnVdp1.rttTextures) {
      rtt.destroy();
    }
    this.saturnVdp1.stagingReadbackBuf?.destroy();
    this.saturnVdp1.defaultWhiteTex.destroy();
    this.saturnVdp1.overlayUniformBuffer.destroy();
    this.saturnVdp1.slot0Buffer.destroy();
    this.saturnVdp1.vertexBuffer.destroy();
    this.saturnVdp1.indexBuffer.destroy();
    this.saturnVdp1.pipelineCache.clear();
    this.saturnVdp1 = null;
  }
}
