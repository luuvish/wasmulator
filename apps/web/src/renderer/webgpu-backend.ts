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
  createDefaultNds3dSlot0,
  createDefaultNds3dSlot1,
  createDefaultPspGuSlot0,
  createDefaultPsx3dSlot0,
  detectGpuStreamPipeline,
  detectPsxDisplayDimensions,
  GpuCommandOpcode,
  GpuIndexFormat,
  GpuPrimitiveTopology,
  isValidWgp1Header,
  iterateGpuCommands,
  NDS_3D_BASE_HEIGHT,
  NDS_3D_BASE_WIDTH,
  NDS_3D_UNIFORM_SLOT0_BYTES,
  NDS_3D_UNIFORM_SLOT1_BYTES,
  NDS_3D_VERTEX_STRIDE_BYTES,
  NDS_TEX_FLAG,
  NDS_VIRTUAL_RTT_POOL_SIZE,
  packNds3dUniformSlot0,
  packNds3dUniformSlot1,
  packPspGuUniformSlot0,
  packPsx3dUniformSlot0,
  PSP_GU_BASE_HEIGHT,
  PSP_GU_BASE_WIDTH,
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
  resolvePspRttSlotIndex,
  resolvePsxRttSlotIndex,
  unpackRgba32ToFloat4,
  VIRTUAL_RTT_POOL_SIZE,
  WGP1_HEADER_BYTES,
} from "./gpu-command-decoder.js";
import { NDS_3D_COMPOSITE_WGSL, NDS_3D_WGSL } from "./nds-3d-shaders.js";
import { PSP_GU_COMPOSITE_WGSL, PSP_GU_WGSL } from "./psp-gu-shaders.js";
import { PSX_3D_COMPOSITE_WGSL, PSX_3D_WGSL } from "./psx-3d-shaders.js";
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
  readonly bindGroup: GPUBindGroup;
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

interface PspGpu3dResources {
  readonly bindGroupLayout: GPUBindGroupLayout;
  readonly pipelineLayout: GPUPipelineLayout;
  readonly pipelineTriList: GPURenderPipeline;
  readonly pipelineTriStrip: GPURenderPipeline;
  readonly pipelineLineList: GPURenderPipeline;
  readonly pipelineLineStrip: GPURenderPipeline;
  readonly pipelinePointList: GPURenderPipeline;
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

  // Lazy-initialized Hardware 3D SHADER_NDS_3D, SHADER_PSP_GU & SHADER_PSX_3D pipelines + Virtual RTT state
  private gpu3d: Gpu3dResources | null = null;
  private psp3d: PspGpu3dResources | null = null;
  private psx3d: PsxGpu3dResources | null = null;
  private readonly tex3dCache = new TextureHashCache<CachedGpu3dTexture>(512, (entry) => {
    entry.texture.destroy();
  });
  private readonly pspTex3dCache = new TextureHashCache<CachedGpu3dTexture>(512, (entry) => {
    entry.texture.destroy();
  });
  private readonly psxTex3dCache = new TextureHashCache<CachedGpu3dTexture>(512, (entry) => {
    entry.texture.destroy();
  });
  private readonly rttReadback = new AsyncVirtualRttReadbackCache(VIRTUAL_RTT_POOL_SIZE + 1);
  private readonly slot0Scratch = new Uint8Array(NDS_3D_UNIFORM_SLOT0_BYTES);
  private readonly slot1Scratch = new Uint8Array(NDS_3D_UNIFORM_SLOT1_BYTES);
  private readonly pspSlot0Scratch = new Uint8Array(PSP_GU_UNIFORM_SLOT0_BYTES);
  private readonly psxSlot0Scratch = new Uint8Array(PSX_3D_UNIFORM_SLOT0_BYTES);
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
      const baseW = isPsx
        ? (this.psx3d?.baseWidth ?? PSX_3D_BASE_WIDTH)
        : isPsp
          ? PSP_GU_BASE_WIDTH
          : NDS_3D_BASE_WIDTH;
      const baseH = isPsx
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
        textureCacheSize: isPsx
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
    this.tex3dCache.clear();
    this.pspTex3dCache.clear();
    this.psxTex3dCache.clear();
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
    const len = data.byteLength;
    if ((len & 3) === 0) {
      this.device.queue.writeBuffer(buffer, 0, data as unknown as BufferSource);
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
    this.device.queue.writeBuffer(buffer, 0, this.uploadPadScratch, 0, alignedLen);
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
    let pendingReadback: {
      rttId: number;
      staging: GPUBuffer;
      bpr: number;
      w: number;
      h: number;
    } | null = null;
    const passRef: { current: GPURenderPassEncoder | null } = { current: null };
    const encoder = this.device.createCommandEncoder({ label: "wmul-psp-gu" });

    const resolvePipeline = (topology: GpuPrimitiveTopology): GPURenderPipeline => {
      switch (topology) {
        case GpuPrimitiveTopology.TriangleStrip:
          return res.pipelineTriStrip;
        case GpuPrimitiveTopology.LineList:
          return res.pipelineLineList;
        case GpuPrimitiveTopology.LineStrip:
          return res.pipelineLineStrip;
        case GpuPrimitiveTopology.PointList:
          return res.pipelinePointList;
        case GpuPrimitiveTopology.TriangleList:
        default:
          return res.pipelineTriList;
      }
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
            const bindGroup = this.device.createBindGroup({
              label: "wmul-psp-gu-tex-bg",
              layout: res.bindGroupLayout,
              entries: [
                { binding: 0, resource: { buffer: res.slot0Buffer } },
                { binding: 1, resource: sampler },
                { binding: 2, resource: view },
              ],
            });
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
            passRef.current.setBindGroup(0, activeBindGroup);
          }
          break;
        }
        case GpuCommandOpcode.SetUniforms: {
          if (cmd.slot === 0 && cmd.data.byteLength >= PSP_GU_UNIFORM_SLOT0_BYTES) {
            this.pspSlot0Scratch.set(cmd.data.subarray(0, PSP_GU_UNIFORM_SLOT0_BYTES));
            const view = new DataView(this.pspSlot0Scratch.buffer);
            const alphaParams = view.getUint32(4, true);
            view.setUint32(4, ((alphaParams & 0x00ffffff) | ((scale & 0xff) << 24)) >>> 0, true);
            this.device.queue.writeBuffer(res.slot0Buffer, 0, this.pspSlot0Scratch);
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
          const pass = ensurePassOpen();
          pass.setPipeline(resolvePipeline(cmd.topology));
          pass.setBindGroup(0, activeBindGroup);
          pass.setVertexBuffer?.(0, res.vertexBuffer);
          pass.draw(cmd.vertexCount, 1, cmd.firstVertex, 0);
          drawCalls++;
          trianglesSubmitted += countSubmittedTriangles(cmd.topology, cmd.vertexCount);
          break;
        }
        case GpuCommandOpcode.DrawIndexed: {
          const pass = ensurePassOpen();
          pass.setPipeline(resolvePipeline(cmd.topology));
          pass.setBindGroup(0, activeBindGroup);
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
          activeBindGroup = res.rttBindGroups[rttIdx] ?? res.defaultWhiteBg;
          if (passRef.current) {
            passRef.current.setBindGroup(0, activeBindGroup);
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
      label: "wmul-psp-gu-pl",
      bindGroupLayouts: [bindGroupLayout],
    });

    const module = this.device.createShaderModule({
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

    const makeGuPipeline = (
      label: string,
      topology: "triangle-list" | "triangle-strip" | "line-list" | "line-strip" | "point-list",
    ): GPURenderPipeline =>
      this.device.createRenderPipeline({
        label,
        layout: pipelineLayout,
        vertex: { module, entryPoint: "vs_psp_gu", buffers: vertexBuffers },
        fragment: { module, entryPoint: "fs_psp_gu", targets: [alphaBlendTarget] },
        primitive: { topology, cullMode: "none" },
        depthStencil,
      });

    const pipelineTriList = makeGuPipeline("wmul-psp-gu-trilist", "triangle-list");
    const pipelineTriStrip = makeGuPipeline("wmul-psp-gu-tristrip", "triangle-strip");
    const pipelineLineList = makeGuPipeline("wmul-psp-gu-linelist", "line-list");
    const pipelineLineStrip = makeGuPipeline("wmul-psp-gu-linestrip", "line-strip");
    const pipelinePointList = makeGuPipeline("wmul-psp-gu-pointlist", "point-list");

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
    const overlayPipeline = this.device.createRenderPipeline({
      label: "wmul-psp-gu-overlay-pl",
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
      label: "wmul-psp-gu-slot0",
      size: PSP_GU_UNIFORM_SLOT0_BYTES,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    packPspGuUniformSlot0(createDefaultPspGuSlot0(scale), this.pspSlot0Scratch);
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
    const defaultWhiteBg = this.device.createBindGroup({
      label: "wmul-psp-gu-white-bg",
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
      pipelineTriList,
      pipelineTriStrip,
      pipelineLineList,
      pipelineLineStrip,
      pipelinePointList,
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
      label: `wmul-psp-gu-depth-${scale}x`,
      size: [width, height],
      format: "depth24plus",
      usage: GPUTextureUsage.RENDER_ATTACHMENT,
    });
    res.depthTargetView = res.depthTarget.createView();

    res.rttTextures = [];
    res.rttViews = [];
    res.rttBindGroups = [];
    for (let i = 0; i < PSP_VIRTUAL_RTT_POOL_SIZE; i++) {
      const rtt = this.device.createTexture({
        label: `wmul-psp-rtt-${i + 1}-${scale}x`,
        size: [width, height],
        format: "rgba8unorm",
        usage: texUsage,
      });
      const rttView = rtt.createView();
      const bg = this.device.createBindGroup({
        label: `wmul-psp-rtt-bg-${i + 1}-${scale}x`,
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
}
