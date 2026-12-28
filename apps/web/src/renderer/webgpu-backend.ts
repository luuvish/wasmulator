// SPDX-License-Identifier: MIT
// Primary WebGPU 2D/3D presentation backend supporting OffscreenCanvas and HTMLCanvasElement,
// 4 built-in MIT shaders, and validated single-pass .wshader.json custom shaders with automatic
// Nearest Integer fallback.

import type { VideoSurfaceView } from "../abi/types.js";
import {
  computeDisplayViewport,
  createDefaultCalibration,
  type CalibrationConfig,
} from "./calibration.js";
import {
  buildCustomWgslSource,
  getBuiltInShaderMeta,
  PRESENT_2D_WGSL,
} from "./post-shaders.js";
import type {
  BuiltInShaderId,
  CustomShaderPreset,
  RenderBackend,
  RenderFrameMetrics,
  ShaderApplyResult,
} from "./types.js";

const UNIFORM_BUFFER_BYTES = 64;

export class WebGpuBackend implements RenderBackend {
  readonly kind = "webgpu" as const;

  private readonly canvas: HTMLCanvasElement | OffscreenCanvas;
  private readonly device: GPUDevice;
  private readonly context: GPUCanvasContext;
  private readonly format: GPUTextureFormat;
  private readonly bindGroupLayout: GPUBindGroupLayout;
  private readonly pipelineLayout: GPUPipelineLayout;
  private readonly uniformBuffer: GPUBuffer;
  private readonly uniformData = new ArrayBuffer(UNIFORM_BUFFER_BYTES);
  private readonly uniformF32 = new Float32Array(this.uniformData);
  private readonly uniformU32 = new Uint32Array(this.uniformData);
  private readonly linearSampler: GPUSampler;
  private readonly nearestSampler: GPUSampler;

  private builtInPipeline: GPURenderPipeline;
  private activePipeline: GPURenderPipeline;
  private activeBuiltIn: BuiltInShaderId = "nearest-integer";
  private activeParams: [number, number, number, number] = [0, 0, 0, 0];
  private customName: string | null = null;
  private calibration: CalibrationConfig = createDefaultCalibration();

  private srcTexture: GPUTexture | null = null;
  private srcWidth = 0;
  private srcHeight = 0;
  private bindGroup: GPUBindGroup | null = null;
  private usingNearestSampler = true;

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
    if (wantNearest !== this.usingNearestSampler) {
      this.usingNearestSampler = wantNearest;
      this.rebuildBindGroup();
    }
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
      if (this.usingNearestSampler) {
        this.usingNearestSampler = false;
        this.rebuildBindGroup();
      }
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
    this.ensureSourceTexture(surface.width, surface.height);

    const vp = computeDisplayViewport(
      this.canvas.width,
      this.canvas.height,
      surface.width,
      surface.height,
      this.calibration,
    );

    // Upload RGBA8 pixels directly without extra copy
    this.device.queue.writeTexture(
      { texture: this.srcTexture! },
      surface.pixels as unknown as BufferSource,
      { bytesPerRow: surface.strideBytes, rowsPerImage: surface.height },
      [surface.width, surface.height],
    );

    // Pack 64-byte uniform buffer
    this.uniformF32[0] = vp.width;
    this.uniformF32[1] = vp.height;
    this.uniformF32[2] = surface.width;
    this.uniformF32[3] = surface.height;
    this.uniformF32[4] = this.activeParams[0];
    this.uniformF32[5] = this.activeParams[1];
    this.uniformF32[6] = this.activeParams[2];
    this.uniformF32[7] = this.activeParams[3];
    this.uniformF32[8] = vp.uvMinX;
    this.uniformF32[9] = vp.uvMinY;
    this.uniformF32[10] = vp.uvMaxX;
    this.uniformF32[11] = vp.uvMaxY;
    this.uniformU32[12] = frameIndex >>> 0;
    this.uniformU32[13] = getBuiltInShaderMeta(this.activeBuiltIn).modeIndex >>> 0;
    this.uniformU32[14] = this.calibration.lcdColorCorrection ? 1 : 0;
    this.uniformU32[15] = 0;

    this.device.queue.writeBuffer(this.uniformBuffer, 0, this.uniformData);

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
    pass.setBindGroup(0, this.bindGroup!);
    pass.setViewport(vp.x, vp.y, vp.width, vp.height, 0, 1);
    pass.draw(3, 1, 0, 0);
    pass.end();

    this.device.queue.submit([encoder.finish()]);

    return {
      gpuMs: performance.now() - t0,
      backend: "webgpu",
      viewportWidth: vp.width,
      viewportHeight: vp.height,
    };
  }

  dispose(): void {
    this.srcTexture?.destroy();
    this.uniformBuffer.destroy();
    this.device.destroy();
  }

  private ensureSourceTexture(width: number, height: number): void {
    if (this.srcTexture && this.srcWidth === width && this.srcHeight === height) {
      return;
    }
    this.srcTexture?.destroy();
    this.srcWidth = width;
    this.srcHeight = height;
    this.srcTexture = this.device.createTexture({
      label: "wmul-src-rgba",
      size: [width, height],
      format: "rgba8unorm",
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
    });
    this.rebuildBindGroup();
  }

  private rebuildBindGroup(): void {
    if (!this.srcTexture) return;
    this.bindGroup = this.device.createBindGroup({
      label: "wmul-present-bg",
      layout: this.bindGroupLayout,
      entries: [
        { binding: 0, resource: { buffer: this.uniformBuffer } },
        {
          binding: 1,
          resource: this.usingNearestSampler ? this.nearestSampler : this.linearSampler,
        },
        { binding: 2, resource: this.srcTexture.createView() },
      ],
    });
  }
}
