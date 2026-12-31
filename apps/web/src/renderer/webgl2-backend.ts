// SPDX-License-Identifier: MIT
// Fallback WebGL2 GLSL ES 3.00 2D/3D presentation backend supporting OffscreenCanvas and
// HTMLCanvasElement, 4 built-in MIT shaders, validated single-pass .wshader.json custom
// shaders with automatic Nearest Integer fallback, NDS dual-screen presentation
// (Stacked/Side-by-Side/Hybrid + hinge gap + LCD gamma), and dedicated SHADER_NDS_3D pipeline
// (1x-4x scaling, 64-bit TextureHashCache, GPU->GPU Virtual RTT pool rtt_id 0..3).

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
  isValidWgp1Header,
  iterateGpuCommands,
  N64_PIPELINE_FLAG,
  N64_RDP_BASE_HEIGHT,
  N64_RDP_BASE_WIDTH,
  N64_RDP_LLE_SLOT,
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
import {
  buildDcPvr2GlslFragmentSource,
  buildDcPvr2GlslVertexSource,
  DC_PVR2_COMPOSITE_GLSL_FRAG,
} from "./dc-pvr2-shaders.js";
import {
  buildN64RdpGlslFragmentSource,
  buildN64RdpGlslVertexSource,
  N64_RDP_COMPOSITE_GLSL_FRAG,
} from "./n64-rdp-shaders.js";
import {
  buildNds3dGlslFragmentSource,
  buildNds3dGlslVertexSource,
  NDS_3D_COMPOSITE_GLSL_FRAG,
} from "./nds-3d-shaders.js";
import {
  buildPspGuGlslFragmentSource,
  buildPspGuGlslVertexSource,
  PSP_GU_COMPOSITE_GLSL_FRAG,
} from "./psp-gu-shaders.js";
import {
  buildPsx3dGlslFragmentSource,
  buildPsx3dGlslVertexSource,
  PSX_3D_COMPOSITE_GLSL_FRAG,
} from "./psx-3d-shaders.js";
import {
  buildSaturnVdp1GlslFragmentSource,
  buildSaturnVdp1GlslVertexSource,
  SATURN_VDP1_COMPOSITE_GLSL_FRAG,
} from "./saturn-vdp1-shaders.js";
import {
  buildCustomGlslFragSource,
  getBuiltInShaderMeta,
  PRESENT_2D_GLSL_FRAG,
  PRESENT_2D_GLSL_VERT,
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

interface ProgramUniforms {
  program: WebGLProgram;
  uTex: WebGLUniformLocation | null;
  uMask2dTex: WebGLUniformLocation | null;
  uResolution: WebGLUniformLocation | null;
  uSourceSize: WebGLUniformLocation | null;
  uParams: WebGLUniformLocation | null;
  uUvRect: WebGLUniformLocation | null;
  uFrame: WebGLUniformLocation | null;
  uMode: WebGLUniformLocation | null;
  uLcdGamma: WebGLUniformLocation | null;
}

const MAX_CACHED_GL_TEXTURES = 8;

interface CachedGlTexture {
  readonly key: string;
  readonly width: number;
  readonly height: number;
  readonly texture: WebGLTexture;
  initialized: boolean;
}

interface CachedGl3dTexture {
  readonly width: number;
  readonly height: number;
  readonly texFlags: number;
  readonly texture: WebGLTexture;
}

interface Gl3dResources {
  readonly program: WebGLProgram;
  readonly uTex: WebGLUniformLocation | null;
  readonly compositeProg: ProgramUniforms;
  readonly mask2dSampler: WebGLSampler | null;
  readonly vao: WebGLVertexArrayObject;
  readonly vbo: WebGLBuffer;
  readonly ibo: WebGLBuffer;
  readonly uboSlot0: WebGLBuffer;
  readonly uboSlot1: WebGLBuffer;
  readonly defaultWhiteTex: WebGLTexture;
  scale: 1 | 2 | 3 | 4;
  targetWidth: number;
  targetHeight: number;
  mainFbo: WebGLFramebuffer;
  colorTex: WebGLTexture;
  depthRb: WebGLRenderbuffer;
  rttFbos: WebGLFramebuffer[];
  rttTextures: WebGLTexture[];
}

interface DcGl3dResources {
  readonly program: WebGLProgram;
  readonly uTex: WebGLUniformLocation | null;
  readonly compositeProg: ProgramUniforms;
  readonly vao: WebGLVertexArrayObject;
  readonly vbo: WebGLBuffer;
  readonly ibo: WebGLBuffer;
  readonly uboSlot0: WebGLBuffer;
  readonly uboSlot1: WebGLBuffer;
  readonly defaultWhiteTex: WebGLTexture;
  scale: 1 | 2 | 3 | 4;
  baseWidth: number;
  baseHeight: number;
  targetWidth: number;
  targetHeight: number;
  mainFbo: WebGLFramebuffer;
  colorTex: WebGLTexture;
  depthRb: WebGLRenderbuffer;
  rttFbos: WebGLFramebuffer[];
  rttTextures: WebGLTexture[];
}

interface PspGl3dResources {
  readonly program: WebGLProgram;
  readonly uTex: WebGLUniformLocation | null;
  readonly compositeProg: ProgramUniforms;
  readonly vao: WebGLVertexArrayObject;
  readonly vbo: WebGLBuffer;
  readonly ibo: WebGLBuffer;
  readonly uboSlot0: WebGLBuffer;
  readonly defaultWhiteTex: WebGLTexture;
  scale: 1 | 2 | 3 | 4;
  targetWidth: number;
  targetHeight: number;
  mainFbo: WebGLFramebuffer;
  colorTex: WebGLTexture;
  depthRb: WebGLRenderbuffer;
  rttFbos: WebGLFramebuffer[];
  rttTextures: WebGLTexture[];
  rttSampleFbos: WebGLFramebuffer[];
  rttSampleTextures: WebGLTexture[];
  rttSampleDims: Array<{ width: number; height: number }>;
  rttCaptured: boolean[];
}

interface PsxGl3dResources {
  readonly program: WebGLProgram;
  readonly uTex: WebGLUniformLocation | null;
  readonly compositeProg: ProgramUniforms;
  readonly vao: WebGLVertexArrayObject;
  readonly vbo: WebGLBuffer;
  readonly ibo: WebGLBuffer;
  readonly uboSlot0: WebGLBuffer;
  readonly defaultWhiteTex: WebGLTexture;
  scale: 1 | 2 | 3 | 4;
  baseWidth: number;
  baseHeight: number;
  targetWidth: number;
  targetHeight: number;
  mainFbo: WebGLFramebuffer;
  colorTex: WebGLTexture;
  depthStencilRb: WebGLRenderbuffer;
  rttFbos: WebGLFramebuffer[];
  rttTextures: WebGLTexture[];
}

interface N64Gl3dResources {
  readonly program: WebGLProgram;
  readonly uTex: WebGLUniformLocation | null;
  readonly compositeProg: ProgramUniforms;
  readonly vao: WebGLVertexArrayObject;
  readonly vbo: WebGLBuffer;
  readonly ibo: WebGLBuffer;
  readonly uboSlot0: WebGLBuffer;
  readonly defaultWhiteTex: WebGLTexture;
  scale: 1 | 2 | 3 | 4;
  baseWidth: number;
  baseHeight: number;
  targetWidth: number;
  targetHeight: number;
  mainFbo: WebGLFramebuffer;
  colorTex: WebGLTexture;
  depthRb: WebGLRenderbuffer;
  rttFbos: WebGLFramebuffer[];
  rttTextures: WebGLTexture[];
}

interface DcGl3dResources {
  readonly program: WebGLProgram;
  readonly uTex: WebGLUniformLocation | null;
  readonly compositeProg: ProgramUniforms;
  readonly vao: WebGLVertexArrayObject;
  readonly vbo: WebGLBuffer;
  readonly ibo: WebGLBuffer;
  readonly uboSlot0: WebGLBuffer;
  readonly uboSlot1: WebGLBuffer;
  readonly defaultWhiteTex: WebGLTexture;
  scale: 1 | 2 | 3 | 4;
  baseWidth: number;
  baseHeight: number;
  targetWidth: number;
  targetHeight: number;
  mainFbo: WebGLFramebuffer;
  colorTex: WebGLTexture;
  depthRb: WebGLRenderbuffer;
  rttFbos: WebGLFramebuffer[];
  rttTextures: WebGLTexture[];
}

interface SaturnGl3dResources {
  readonly program: WebGLProgram;
  readonly uTex: WebGLUniformLocation | null;
  readonly compositeProg: ProgramUniforms;
  readonly vao: WebGLVertexArrayObject;
  readonly vbo: WebGLBuffer;
  readonly ibo: WebGLBuffer;
  readonly uboSlot0: WebGLBuffer;
  readonly defaultWhiteTex: WebGLTexture;
  scale: 1 | 2 | 3 | 4;
  baseWidth: number;
  baseHeight: number;
  targetWidth: number;
  targetHeight: number;
  mainFbo: WebGLFramebuffer;
  colorTex: WebGLTexture;
  depthRb: WebGLRenderbuffer;
  rttFbos: WebGLFramebuffer[];
  rttTextures: WebGLTexture[];
}

/**
 * Vertically flips an RGBA8888 pixel buffer in-place (row `0` <-> row `height - 1`) so
 * OpenGL/WebGL2 bottom-up `gl.readPixels` output matches WebGPU top-down readback orientation.
 */
export function flipRgbaRowsVertically(buf: Uint8Array, width: number, height: number): void {
  const rowBytes = width * 4;
  if (rowBytes <= 0 || height <= 1 || buf.byteLength < rowBytes * height) {
    return;
  }
  const tmp = new Uint8Array(rowBytes);
  const half = height >>> 1;
  for (let y = 0; y < half; y++) {
    const topOff = y * rowBytes;
    const botOff = (height - 1 - y) * rowBytes;
    tmp.set(buf.subarray(topOff, topOff + rowBytes));
    buf.copyWithin(topOff, botOff, botOff + rowBytes);
    buf.set(tmp, botOff);
  }
}

export class WebGl2Backend implements RenderBackend {
  readonly kind = "webgl2" as const;

  private readonly canvas: HTMLCanvasElement | OffscreenCanvas;
  private readonly gl: WebGL2RenderingContext;
  private readonly vao: WebGLVertexArrayObject;
  private readonly texture: WebGLTexture;
  private readonly textureCache = new Map<string, CachedGlTexture>();
  private readonly builtInProg: ProgramUniforms;
  private customProg: ProgramUniforms | null = null;
  private activeProg: ProgramUniforms;

  private activeBuiltIn: BuiltInShaderId = "nearest-integer";
  private activeParams: [number, number, number, number] = [0, 0, 0, 0];
  private customName: string | null = null;
  private calibration: CalibrationConfig = createDefaultCalibration();
  private activeFilter: number;

  // Lazy-initialized Hardware 3D SHADER_NDS_3D, SHADER_PSP_GU, SHADER_PSX_3D, SHADER_N64_RDP & SHADER_DC_PVR2 pipelines
  private gl3d: Gl3dResources | null = null;
  private pspGl3d: PspGl3dResources | null = null;
  private psxGl3d: PsxGl3dResources | null = null;
  private n64Gl3d: N64Gl3dResources | null = null;
  private dcGl3d: DcGl3dResources | null = null;
  private saturnGl3d: SaturnGl3dResources | null = null;
  private readonly tex3dCache: TextureHashCache<CachedGl3dTexture>;
  private readonly pspTex3dCache: TextureHashCache<CachedGl3dTexture>;
  private readonly psxTex3dCache: TextureHashCache<CachedGl3dTexture>;
  private readonly n64Tex3dCache: TextureHashCache<CachedGl3dTexture>;
  private readonly dcTex3dCache: TextureHashCache<CachedGl3dTexture>;
  private readonly saturnTex3dCache: TextureHashCache<CachedGl3dTexture>;
  private readonly rttReadback = new AsyncVirtualRttReadbackCache(VIRTUAL_RTT_POOL_SIZE + 1);
  private readonly slot0Scratch = new Uint8Array(NDS_3D_UNIFORM_SLOT0_BYTES);
  private readonly slot1Scratch = new Uint8Array(NDS_3D_UNIFORM_SLOT1_BYTES);
  private readonly pspSlot0Scratch = new Uint8Array(PSP_GU_UNIFORM_SLOT0_BYTES);
  private readonly psxSlot0Scratch = new Uint8Array(PSX_3D_UNIFORM_SLOT0_BYTES);
  private readonly n64Slot0Scratch = new Uint8Array(N64_RDP_UNIFORM_SLOT0_BYTES);
  private readonly dcSlot0Scratch = new Uint8Array(DC_PVR2_UNIFORM_SLOT0_BYTES);
  private readonly dcSlot1Scratch = new Uint8Array(DC_PVR2_UNIFORM_SLOT1_BYTES);
  private readonly saturnSlot0Scratch = new Uint8Array(SATURN_VDP1_UNIFORM_SLOT0_BYTES);
  private n64ViMode = 3;
  private pspCurrentGuFlags =
    PSP_GU_FLAG_BIT.TEX | PSP_GU_FLAG_BIT.DEPTH_TEST | PSP_GU_FLAG_BIT.ALPHA_BLEND;
  private pspCurrentBlendFixA: [number, number, number, number] = [
    0,
    0,
    0,
    PSP_DEFAULT_BLEND_PACKED,
  ];
  private pspCurrentBlendFixB: [number, number, number, number] = [0, 0, 0, 0];
  private active3dPipeline: ShaderPipelineId = ShaderPipelineId.Nds3D;
  private target3dDisplayId: 0 | 1 = 0;
  private hasActive3dFrame = false;
  private last3dMetrics: Gpu3dExecutionMetrics | null = null;

  private constructor(
    canvas: HTMLCanvasElement | OffscreenCanvas,
    gl: WebGL2RenderingContext,
  ) {
    this.canvas = canvas;
    this.gl = gl;
    this.tex3dCache = new TextureHashCache<CachedGl3dTexture>(512, (entry) => {
      this.gl.deleteTexture(entry.texture);
    });
    this.pspTex3dCache = new TextureHashCache<CachedGl3dTexture>(512, (entry) => {
      this.gl.deleteTexture(entry.texture);
    });
    this.psxTex3dCache = new TextureHashCache<CachedGl3dTexture>(512, (entry) => {
      this.gl.deleteTexture(entry.texture);
    });
    this.n64Tex3dCache = new TextureHashCache<CachedGl3dTexture>(512, (entry) => {
      this.gl.deleteTexture(entry.texture);
    });
    this.dcTex3dCache = new TextureHashCache<CachedGl3dTexture>(512, (entry) => {
      this.gl.deleteTexture(entry.texture);
    });
    this.saturnTex3dCache = new TextureHashCache<CachedGl3dTexture>(512, (entry) => {
      this.gl.deleteTexture(entry.texture);
    });

    const vao = gl.createVertexArray();
    const tex = gl.createTexture();
    if (!vao || !tex) {
      throw new Error("Failed to allocate WebGL2 VAO/Texture");
    }
    this.vao = vao;
    this.texture = tex;
    this.activeFilter = gl.NEAREST;

    this.configureTextureParams(this.texture, this.activeFilter);

    const compiled = this.compileProgram(PRESENT_2D_GLSL_VERT, PRESENT_2D_GLSL_FRAG);
    if (!compiled.ok || !compiled.program) {
      throw new Error(`Built-in WebGL2 shader compile failed: ${compiled.error ?? "unknown"}`);
    }
    this.builtInProg = compiled.program;
    this.activeProg = this.builtInProg;
  }

  static create(canvas: HTMLCanvasElement | OffscreenCanvas): WebGl2Backend | null {
    const gl = canvas.getContext("webgl2", {
      alpha: false,
      antialias: false,
      depth: false,
      stencil: false,
      powerPreference: "high-performance",
      preserveDrawingBuffer: false,
    }) as WebGL2RenderingContext | null;
    if (!gl) return null;
    try {
      return new WebGl2Backend(canvas, gl);
    } catch {
      return null;
    }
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
    this.activeProg = this.builtInProg;
    this.activeParams = params
      ? [params[0], params[1], params[2], params[3]]
      : [
          meta.defaultParams[0],
          meta.defaultParams[1],
          meta.defaultParams[2],
          meta.defaultParams[3],
        ];
    const filter =
      meta.id === "nearest-integer" || meta.id === "lcd-dot-grid"
        ? this.gl.NEAREST
        : this.gl.LINEAR;
    this.applyFilterToAllTextures(filter);
    return {
      ok: true,
      activeShaderName: meta.name,
      fellBackToNearest: false,
    };
  }

  async setCustomShader(preset: CustomShaderPreset): Promise<ShaderApplyResult> {
    if (!preset.glsl300) {
      await this.setBuiltInShader("nearest-integer");
      return {
        ok: false,
        activeShaderName: "Nearest Integer",
        fellBackToNearest: true,
        warning: `Custom shader '${preset.name}' has no glsl300 source for WebGL2; fell back to Nearest Integer.`,
      };
    }

    const fragSrc = buildCustomGlslFragSource(preset.glsl300);
    const compiled = this.compileProgram(PRESENT_2D_GLSL_VERT, fragSrc);
    if (!compiled.ok || !compiled.program) {
      await this.setBuiltInShader("nearest-integer");
      return {
        ok: false,
        activeShaderName: "Nearest Integer",
        fellBackToNearest: true,
        warning: `Custom GLSL300 compile error in '${preset.name}': ${compiled.error ?? "unknown"}. Fell back to Nearest Integer.`,
      };
    }

    if (this.customProg) {
      this.gl.deleteProgram(this.customProg.program);
    }
    this.customProg = compiled.program;
    this.activeProg = this.customProg;
    this.customName = preset.name;
    this.activeParams = [...preset.params];
    this.applyFilterToAllTextures(this.gl.LINEAR);
    return {
      ok: true,
      activeShaderName: preset.name,
      fellBackToNearest: false,
    };
  }

  present2D(surface: VideoSurfaceView, frameIndex: number): RenderFrameMetrics {
    const t0 = performance.now();
    const gl = this.gl;
    const width = Math.max(1, surface.width | 0);
    const height = Math.max(1, surface.height | 0);

    const vp = computeDisplayViewport(
      this.canvas.width,
      this.canvas.height,
      width,
      height,
      this.calibration,
      surface.interlacedField,
    );

    const entry = this.acquireTexture(width, height, "primary");
    this.uploadSurfaceTexture(entry, surface, width, height);

    gl.bindFramebuffer?.(gl.FRAMEBUFFER, null);
    gl.disable?.(gl.DEPTH_TEST);
    gl.disable?.(gl.SCISSOR_TEST);
    gl.disable?.(gl.BLEND);
    gl.viewport(0, 0, this.canvas.width, this.canvas.height);
    gl.clearColor(0.03, 0.04, 0.06, 1.0);
    gl.clear(gl.COLOR_BUFFER_BIT);

    this.drawPresentQuad(entry.texture, vp, width, height, frameIndex);

    // Present 1x-4x SHADER_PSP_GU 3D FBO texture opaquely onto the 480x272 (16:9) display viewport.
    // On PSP LCD hardware, EDRAM alpha stores stencil (not screen transparency), so blending stays OFF.
    if (
      this.hasActive3dFrame &&
      this.active3dPipeline === ShaderPipelineId.PspGu &&
      this.pspGl3d
    ) {
      gl.disable?.(gl.BLEND);
      this.drawPspComposite3dQuad(this.pspGl3d.compositeProg, this.pspGl3d.colorTex, {
        ...vp,
        uvMinY: 1,
        uvMaxY: 0,
      });
    } else if (
      this.hasActive3dFrame &&
      this.active3dPipeline === ShaderPipelineId.Psx3d &&
      this.psxGl3d
    ) {
      // Present 1x-4x SHADER_PSX_3D FBO texture onto the 4:3 display viewport
      this.drawPspComposite3dQuad(this.psxGl3d.compositeProg, this.psxGl3d.colorTex, {
        ...vp,
        uvMinY: 1,
        uvMaxY: 0,
      });
    } else if (
      this.hasActive3dFrame &&
      this.active3dPipeline === ShaderPipelineId.N64Rdp &&
      this.n64Gl3d
    ) {
      // Present 1x-4x approximate HLE SHADER_N64_RDP FBO texture with VI AA/divot/gamma
      this.drawN64Composite3dQuad(
        this.n64Gl3d.compositeProg,
        this.n64Gl3d.colorTex,
        {
          ...vp,
          uvMinY: 1,
          uvMaxY: 0,
        },
        this.n64Gl3d.targetWidth,
        this.n64Gl3d.targetHeight,
        this.n64ViMode,
      );
    } else if (
      this.hasActive3dFrame &&
      this.active3dPipeline === ShaderPipelineId.DcPvr2 &&
      this.dcGl3d
    ) {
      // Present 1x-4x approximate WebGL2 SHADER_DC_PVR2 FBO texture onto the 4:3 / 16:9 viewport
      this.drawPspComposite3dQuad(this.dcGl3d.compositeProg, this.dcGl3d.colorTex, {
        ...vp,
        uvMinY: 1,
        uvMaxY: 0,
      });
    } else if (
      this.hasActive3dFrame &&
      this.active3dPipeline === ShaderPipelineId.SaturnVdp1 &&
      this.saturnGl3d
    ) {
      // Present 1x-4x WebGL2 SHADER_SATURN_VDP1 FBO texture onto the 4:3 viewport
      this.drawPspComposite3dQuad(this.saturnGl3d.compositeProg, this.saturnGl3d.colorTex, {
        ...vp,
        uvMinY: 1,
        uvMaxY: 0,
      });
    }

    this.hasActive3dFrame = false;

    return {
      gpuMs: performance.now() - t0,
      backend: "webgl2",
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
    const gl = this.gl;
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

    const topEntry = this.acquireTexture(topW, topH, "primary");
    const botEntry = this.acquireTexture(botW, botH, "secondary");
    this.uploadSurfaceTexture(topEntry, top, topW, topH);
    this.uploadSurfaceTexture(botEntry, bottom, botW, botH);

    gl.bindFramebuffer?.(gl.FRAMEBUFFER, null);
    gl.disable?.(gl.DEPTH_TEST);
    gl.disable?.(gl.SCISSOR_TEST);
    gl.disable?.(gl.BLEND);
    gl.viewport(0, 0, this.canvas.width, this.canvas.height);
    gl.clearColor(0.03, 0.04, 0.06, 1.0);
    gl.clear(gl.COLOR_BUFFER_BIT);

    // Display 0 (Top Screen)
    this.drawPresentQuad(topEntry.texture, dual.top, topW, topH, frameIndex);

    // Composite 1x-4x Hardware 3D FBO texture over Display 0 when target3dDisplayId === 0.
    // Flip V (uvMinY=1, uvMaxY=0) because WebGL FBO origin is bottom-left vs top-left CPU surfaces.
    if (this.hasActive3dFrame && this.gl3d && this.target3dDisplayId === 0) {
      gl.enable?.(gl.BLEND);
      gl.blendFunc?.(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
      this.drawComposite3dQuad(
        this.gl3d.compositeProg,
        this.gl3d.colorTex,
        topEntry.texture,
        this.gl3d.mask2dSampler,
        {
          ...dual.top,
          uvMinY: 1,
          uvMaxY: 0,
        },
      );
      gl.disable?.(gl.BLEND);
    }

    // Display 1 (Bottom Touch Screen)
    this.drawPresentQuad(botEntry.texture, dual.bottom, botW, botH, frameIndex);

    // Composite 1x-4x Hardware 3D FBO texture over Display 1 when target3dDisplayId === 1
    // (e.g. NDS POWCNT1 bit 15 = 0 placing Engine A + 3D BG0 on the Bottom Touch Screen).
    if (this.hasActive3dFrame && this.gl3d && this.target3dDisplayId === 1) {
      gl.enable?.(gl.BLEND);
      gl.blendFunc?.(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
      this.drawComposite3dQuad(
        this.gl3d.compositeProg,
        this.gl3d.colorTex,
        botEntry.texture,
        this.gl3d.mask2dSampler,
        {
          ...dual.bottom,
          uvMinY: 1,
          uvMaxY: 0,
        },
      );
      gl.disable?.(gl.BLEND);
    }

    this.hasActive3dFrame = false;

    const totalW = Math.max(dual.top.x + dual.top.width, dual.bottom.x + dual.bottom.width) -
      Math.min(dual.top.x, dual.bottom.x);
    const totalH = Math.max(dual.top.y + dual.top.height, dual.bottom.y + dual.bottom.height) -
      Math.min(dual.top.y, dual.bottom.y);

    return {
      gpuMs: performance.now() - t0,
      backend: "webgl2",
      viewportWidth: totalW,
      viewportHeight: totalH,
      sourceWidth: topW,
      sourceHeight: topH + botH,
      interlacedField: "progressive",
    };
  }

  /**
   * Executes a locked `WGP1` v1 `GpuCommandBuffer` stream through the dedicated `SHADER_NDS_3D`
   * WebGL2 GLSL ES 3.00 pipeline at `1x-4x` internal resolution with 64-bit TextureHashCache
   * deduplication and GPU->GPU Virtual RTT pool (`rtt_id 0..3`, zero synchronous readPixels stall).
   */
  executeGpuCommands(
    cmdBytes: Uint8Array,
    internalScale: 1 | 2 | 3 | 4 = 1,
    frameIndex = 0,
  ): Gpu3dExecutionMetrics {
    const t0 = performance.now();
    const gl = this.gl;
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
        ? (this.saturnGl3d?.baseWidth ?? SATURN_VDP1_BASE_WIDTH)
        : isDc
          ? (this.dcGl3d?.baseWidth ?? DC_PVR2_BASE_WIDTH)
          : isN64
            ? (this.n64Gl3d?.baseWidth ?? N64_RDP_BASE_WIDTH)
            : isPsx
              ? (this.psxGl3d?.baseWidth ?? PSX_3D_BASE_WIDTH)
              : isPsp
                ? PSP_GU_BASE_WIDTH
                : NDS_3D_BASE_WIDTH;
      const baseH = isSaturn
        ? (this.saturnGl3d?.baseHeight ?? SATURN_VDP1_BASE_HEIGHT)
        : isDc
          ? (this.dcGl3d?.baseHeight ?? DC_PVR2_BASE_HEIGHT)
          : isN64
            ? (this.n64Gl3d?.baseHeight ?? N64_RDP_BASE_HEIGHT)
            : isPsx
              ? (this.psxGl3d?.baseHeight ?? PSX_3D_BASE_HEIGHT)
              : isPsp
                ? PSP_GU_BASE_HEIGHT
                : NDS_3D_BASE_HEIGHT;
      const metrics: Gpu3dExecutionMetrics = {
        backend: "webgl2",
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

    let activeTex: WebGLTexture = res.defaultWhiteTex;
    let activeIndexType: number = gl.UNSIGNED_SHORT;
    let activeIndexBytes = 2;

    gl.bindFramebuffer?.(gl.FRAMEBUFFER, res.mainFbo);
    gl.useProgram(res.program);
    gl.bindVertexArray(res.vao);
    gl.enable?.(gl.DEPTH_TEST);
    gl.depthFunc?.(gl.LEQUAL);
    gl.enable?.(gl.BLEND);
    gl.blendFunc?.(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
    gl.viewport(0, 0, res.targetWidth, res.targetHeight);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, activeTex);
    if (res.uTex) gl.uniform1i(res.uTex, 0);

    const resolveGlTopology = (topology: GpuPrimitiveTopology): number => {
      switch (topology) {
        case GpuPrimitiveTopology.PointList:
          return gl.POINTS ?? 0;
        case GpuPrimitiveTopology.LineList:
          return gl.LINES ?? 1;
        case GpuPrimitiveTopology.LineStrip:
          return gl.LINE_STRIP ?? 3;
        case GpuPrimitiveTopology.TriangleStrip:
          return gl.TRIANGLE_STRIP ?? 5;
        case GpuPrimitiveTopology.TriangleList:
        default:
          return gl.TRIANGLES;
      }
    };

    for (const cmd of iterateGpuCommands(cmdBytes)) {
      commandCount++;
      switch (cmd.opcode) {
        case GpuCommandOpcode.BeginPass: {
          passCount++;
          this.target3dDisplayId = (cmd.renderTargetId & 1) as 0 | 1;
          this.hasActive3dFrame = true;
          gl.bindFramebuffer?.(gl.FRAMEBUFFER, res.mainFbo);
          gl.disable?.(gl.SCISSOR_TEST);
          let clearMask = 0;
          if ((cmd.clearFlags & 1) !== 0) {
            const [r, g, b, a] = unpackRgba32ToFloat4(cmd.clearRgba);
            gl.clearColor(r, g, b, a);
            clearMask |= gl.COLOR_BUFFER_BIT;
          }
          if ((cmd.clearFlags & 2) !== 0) {
            gl.clearDepth?.(cmd.clearDepth);
            clearMask |= gl.DEPTH_BUFFER_BIT ?? 0x0100;
          }
          if (clearMask !== 0) {
            gl.clear(clearMask);
          }
          break;
        }
        case GpuCommandOpcode.EndPass: {
          gl.disable?.(gl.SCISSOR_TEST);
          break;
        }
        case GpuCommandOpcode.BindPipeline: {
          gl.useProgram(res.program);
          gl.bindVertexArray(res.vao);
          break;
        }
        case GpuCommandOpcode.SetViewport: {
          const vx = Math.round(cmd.x * scale);
          const vw = Math.max(1, Math.round(cmd.width * scale));
          const vh = Math.max(1, Math.round(cmd.height * scale));
          const vy = res.targetHeight - Math.round(cmd.y * scale) - vh;
          gl.viewport(vx, vy, vw, vh);
          gl.depthRange?.(cmd.minDepth, cmd.maxDepth);
          break;
        }
        case GpuCommandOpcode.SetScissor: {
          gl.enable?.(gl.SCISSOR_TEST);
          const sx = cmd.x * scale;
          const sw = cmd.width * scale;
          const sh = cmd.height * scale;
          const sy = res.targetHeight - cmd.y * scale - sh;
          gl.scissor?.(sx, sy, sw, sh);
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
            const tex = gl.createTexture();
            if (tex) {
              gl.bindTexture(gl.TEXTURE_2D, tex);
              const wrapS =
                (cmd.texFlags & NDS_TEX_FLAG.REPEAT_S) !== 0
                  ? (cmd.texFlags & NDS_TEX_FLAG.FLIP_S) !== 0
                    ? (gl.MIRRORED_REPEAT ?? gl.REPEAT)
                    : gl.REPEAT
                  : gl.CLAMP_TO_EDGE;
              const wrapT =
                (cmd.texFlags & NDS_TEX_FLAG.REPEAT_T) !== 0
                  ? (cmd.texFlags & NDS_TEX_FLAG.FLIP_T) !== 0
                    ? (gl.MIRRORED_REPEAT ?? gl.REPEAT)
                    : gl.REPEAT
                  : gl.CLAMP_TO_EDGE;
              gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, wrapS);
              gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, wrapT);
              gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
              gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
              gl.pixelStorei(gl.UNPACK_ALIGNMENT, 4);
              gl.texImage2D(
                gl.TEXTURE_2D,
                0,
                gl.RGBA8,
                tw,
                th,
                0,
                gl.RGBA,
                gl.UNSIGNED_BYTE,
                cmd.data,
              );
              this.tex3dCache.set(cmd.contentHash, {
                width: tw,
                height: th,
                texFlags: cmd.texFlags,
                texture: tex,
              });
            }
          }
          break;
        }
        case GpuCommandOpcode.BindTexture: {
          const entry = this.tex3dCache.get(cmd.contentHash);
          activeTex = entry ? entry.texture : res.defaultWhiteTex;
          gl.activeTexture(gl.TEXTURE0);
          gl.bindTexture(gl.TEXTURE_2D, activeTex);
          break;
        }
        case GpuCommandOpcode.SetUniforms: {
          if (cmd.slot === 0 && cmd.data.byteLength >= NDS_3D_UNIFORM_SLOT0_BYTES) {
            this.slot0Scratch.set(cmd.data.subarray(0, NDS_3D_UNIFORM_SLOT0_BYTES));
            new DataView(this.slot0Scratch.buffer).setUint32(12, scale, true);
            gl.bindBuffer?.(gl.UNIFORM_BUFFER, res.uboSlot0);
            gl.bufferSubData?.(gl.UNIFORM_BUFFER, 0, this.slot0Scratch);
          } else if (cmd.slot === 1 && cmd.data.byteLength >= NDS_3D_UNIFORM_SLOT1_BYTES) {
            this.slot1Scratch.set(cmd.data.subarray(0, NDS_3D_UNIFORM_SLOT1_BYTES));
            gl.bindBuffer?.(gl.UNIFORM_BUFFER, res.uboSlot1);
            gl.bufferSubData?.(gl.UNIFORM_BUFFER, 0, this.slot1Scratch);
          }
          break;
        }
        case GpuCommandOpcode.UploadVertices: {
          gl.bindBuffer?.(gl.ARRAY_BUFFER, res.vbo);
          gl.bufferData?.(gl.ARRAY_BUFFER, cmd.data, gl.DYNAMIC_DRAW);
          break;
        }
        case GpuCommandOpcode.UploadIndices: {
          activeIndexType =
            cmd.indexFormat === GpuIndexFormat.Uint32 ? gl.UNSIGNED_INT : gl.UNSIGNED_SHORT;
          activeIndexBytes = cmd.indexFormat === GpuIndexFormat.Uint32 ? 4 : 2;
          gl.bindBuffer?.(gl.ELEMENT_ARRAY_BUFFER, res.ibo);
          gl.bufferData?.(gl.ELEMENT_ARRAY_BUFFER, cmd.data, gl.DYNAMIC_DRAW);
          break;
        }
        case GpuCommandOpcode.DrawArrays: {
          gl.drawArrays(resolveGlTopology(cmd.topology), cmd.firstVertex, cmd.vertexCount);
          drawCalls++;
          trianglesSubmitted += countSubmittedTriangles(cmd.topology, cmd.vertexCount);
          break;
        }
        case GpuCommandOpcode.DrawIndexed: {
          gl.drawElements?.(
            resolveGlTopology(cmd.topology),
            cmd.indexCount,
            activeIndexType,
            cmd.firstIndex * activeIndexBytes,
          );
          drawCalls++;
          trianglesSubmitted += countSubmittedTriangles(cmd.topology, cmd.indexCount);
          break;
        }
        case GpuCommandOpcode.BindVirtualRtt: {
          const rttIdx = cmd.rttId & 3;
          rttBinds++;
          activeTex = res.rttTextures[rttIdx] ?? res.defaultWhiteTex;
          gl.activeTexture(gl.TEXTURE0);
          gl.bindTexture(gl.TEXTURE_2D, activeTex);
          break;
        }
        case GpuCommandOpcode.CaptureVirtualRtt: {
          // GPU->GPU Virtual RTT blit (zero CPU readback stall!)
          const rttIdx = cmd.rttId & 3;
          rttCaptures++;
          const dstFbo = res.rttFbos[rttIdx];
          if (dstFbo) {
            gl.bindFramebuffer?.(gl.READ_FRAMEBUFFER, res.mainFbo);
            gl.bindFramebuffer?.(gl.DRAW_FRAMEBUFFER, dstFbo);
            gl.blitFramebuffer?.(
              0,
              0,
              res.targetWidth,
              res.targetHeight,
              0,
              0,
              res.targetWidth,
              res.targetHeight,
              gl.COLOR_BUFFER_BIT,
              gl.NEAREST,
            );
            gl.bindFramebuffer?.(gl.FRAMEBUFFER, res.mainFbo);
          }
          break;
        }
        default:
          break;
      }
    }

    gl.bindFramebuffer?.(gl.FRAMEBUFFER, null);
    gl.disable?.(gl.SCISSOR_TEST);
    gl.disable?.(gl.DEPTH_TEST);
    gl.disable?.(gl.BLEND);

    const metrics: Gpu3dExecutionMetrics = {
      backend: "webgl2",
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
    const gl = this.gl;
    if (this.customProg) {
      gl.deleteProgram(this.customProg.program);
      this.customProg = null;
    }
    gl.deleteProgram(this.builtInProg.program);
    let defaultDeleted = false;
    for (const entry of this.textureCache.values()) {
      if (entry.texture === this.texture) defaultDeleted = true;
      gl.deleteTexture(entry.texture);
    }
    this.textureCache.clear();
    if (!defaultDeleted) {
      gl.deleteTexture(this.texture);
    }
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
    gl.deleteVertexArray(this.vao);
  }

  private uploadSurfaceTexture(
    entry: CachedGlTexture,
    surface: VideoSurfaceView,
    width: number,
    height: number,
  ): void {
    const gl = this.gl;
    gl.bindTexture(gl.TEXTURE_2D, entry.texture);
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 4);
    const rowPixels =
      surface.strideBytes > width * 4 ? Math.floor(surface.strideBytes / 4) : 0;
    if (typeof gl.UNPACK_ROW_LENGTH === "number") {
      gl.pixelStorei(gl.UNPACK_ROW_LENGTH, rowPixels);
    }

    if (!entry.initialized) {
      entry.initialized = true;
      gl.texImage2D(
        gl.TEXTURE_2D,
        0,
        gl.RGBA8,
        width,
        height,
        0,
        gl.RGBA,
        gl.UNSIGNED_BYTE,
        surface.pixels,
      );
    } else {
      gl.texSubImage2D(
        gl.TEXTURE_2D,
        0,
        0,
        0,
        width,
        height,
        gl.RGBA,
        gl.UNSIGNED_BYTE,
        surface.pixels,
      );
    }
    if (rowPixels !== 0 && typeof gl.UNPACK_ROW_LENGTH === "number") {
      gl.pixelStorei(gl.UNPACK_ROW_LENGTH, 0);
    }
  }

  private drawPresentQuad(
    tex: WebGLTexture,
    vp: ViewportRect,
    sourceWidth: number,
    sourceHeight: number,
    frameIndex: number,
  ): void {
    const gl = this.gl;
    // WebGL viewport origin is bottom-left; flip Y coordinate from top-left ViewportRect
    const glY = this.canvas.height - vp.y - vp.height;
    gl.viewport(vp.x, glY, vp.width, vp.height);

    const p = this.activeProg;
    gl.useProgram(p.program);
    gl.bindVertexArray(this.vao);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, tex);

    if (p.uTex) gl.uniform1i(p.uTex, 0);
    if (p.uResolution) gl.uniform2f(p.uResolution, vp.width, vp.height);
    if (p.uSourceSize) gl.uniform2f(p.uSourceSize, sourceWidth, sourceHeight);
    if (p.uParams) {
      gl.uniform4f(
        p.uParams,
        this.activeParams[0],
        this.activeParams[1],
        this.activeParams[2],
        this.activeParams[3],
      );
    }
    if (p.uUvRect) gl.uniform4f(p.uUvRect, vp.uvMinX, vp.uvMinY, vp.uvMaxX, vp.uvMaxY);
    if (p.uFrame) gl.uniform1ui(p.uFrame, frameIndex >>> 0);
    if (p.uMode) gl.uniform1ui(p.uMode, getBuiltInShaderMeta(this.activeBuiltIn).modeIndex >>> 0);
    if (p.uLcdGamma) gl.uniform1ui(p.uLcdGamma, this.calibration.lcdColorCorrection ? 1 : 0);

    gl.drawArrays(gl.TRIANGLES, 0, 3);
  }

  private drawComposite3dQuad(
    p: ProgramUniforms,
    tex: WebGLTexture,
    mask2dTex: WebGLTexture,
    mask2dSampler: WebGLSampler | null,
    vp: ViewportRect,
  ): void {
    const gl = this.gl;
    const glY = this.canvas.height - vp.y - vp.height;
    gl.viewport(vp.x, glY, vp.width, vp.height);
    gl.useProgram(p.program);
    gl.bindVertexArray(this.vao);

    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, tex);
    if (p.uTex) gl.uniform1i(p.uTex, 0);

    // Bind target display's 2D texture to texture unit 1 with dedicated GL_NEAREST sampler
    // so the 1-bit 2D-over-3D alpha mask never inherits GL_LINEAR from CRT/smoothing shaders.
    gl.activeTexture(gl.TEXTURE1 ?? gl.TEXTURE0 + 1);
    gl.bindTexture(gl.TEXTURE_2D, mask2dTex);
    if (mask2dSampler) {
      gl.bindSampler?.(1, mask2dSampler);
    }
    if (p.uMask2dTex) gl.uniform1i(p.uMask2dTex, 1);

    if (p.uUvRect) gl.uniform4f(p.uUvRect, vp.uvMinX, vp.uvMinY, vp.uvMaxX, vp.uvMaxY);
    if (p.uLcdGamma) gl.uniform1ui(p.uLcdGamma, this.calibration.lcdColorCorrection ? 1 : 0);
    gl.drawArrays(gl.TRIANGLES, 0, 3);

    // Cleanly unbind sampler & texture on unit 1 and restore active texture unit 0.
    gl.bindSampler?.(1, null);
    gl.bindTexture(gl.TEXTURE_2D, null);
    gl.activeTexture(gl.TEXTURE0);
  }

  private drawPspComposite3dQuad(
    p: ProgramUniforms,
    tex: WebGLTexture,
    vp: ViewportRect,
  ): void {
    const gl = this.gl;
    const glY = this.canvas.height - vp.y - vp.height;
    gl.viewport(vp.x, glY, vp.width, vp.height);
    gl.useProgram(p.program);
    gl.bindVertexArray(this.vao);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, tex);
    if (p.uTex) gl.uniform1i(p.uTex, 0);
    if (p.uUvRect) gl.uniform4f(p.uUvRect, vp.uvMinX, vp.uvMinY, vp.uvMaxX, vp.uvMaxY);
    if (p.uLcdGamma) gl.uniform1ui(p.uLcdGamma, this.calibration.lcdColorCorrection ? 1 : 0);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
  }

  private drawN64Composite3dQuad(
    p: ProgramUniforms,
    tex: WebGLTexture,
    vp: ViewportRect,
    sourceWidth: number,
    sourceHeight: number,
    viMode: number,
  ): void {
    const gl = this.gl;
    const glY = this.canvas.height - vp.y - vp.height;
    gl.viewport(vp.x, glY, vp.width, vp.height);
    gl.useProgram(p.program);
    gl.bindVertexArray(this.vao);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, tex);
    if (p.uTex) gl.uniform1i(p.uTex, 0);
    if (p.uSourceSize) gl.uniform2f(p.uSourceSize, sourceWidth, sourceHeight);
    if (p.uUvRect) gl.uniform4f(p.uUvRect, vp.uvMinX, vp.uvMinY, vp.uvMaxX, vp.uvMaxY);
    if (p.uMode) gl.uniform1ui(p.uMode, viMode >>> 0);
    if (p.uLcdGamma) gl.uniform1ui(p.uLcdGamma, 0);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
  }

  private configureTextureParams(tex: WebGLTexture, filter: number): void {
    const gl = this.gl;
    gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, filter);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, filter);
  }

  private applyFilterToAllTextures(filter: number): void {
    this.activeFilter = filter;
    const gl = this.gl;
    if (this.textureCache.size === 0) {
      gl.bindTexture(gl.TEXTURE_2D, this.texture);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, filter);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, filter);
      return;
    }
    for (const entry of this.textureCache.values()) {
      gl.bindTexture(gl.TEXTURE_2D, entry.texture);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, filter);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, filter);
    }
  }

  private acquireTexture(
    width: number,
    height: number,
    slot: "primary" | "secondary" = "primary",
  ): CachedGlTexture {
    const key = slot === "primary" ? `${width}x${height}` : `d1-${width}x${height}`;
    const existing = this.textureCache.get(key);
    if (existing) {
      this.textureCache.delete(key);
      this.textureCache.set(key, existing);
      return existing;
    }

    let tex: WebGLTexture;
    if (this.textureCache.size === 0 && slot === "primary") {
      tex = this.texture;
    } else {
      const created = this.gl.createTexture();
      tex = created ?? this.texture;
    }
    this.configureTextureParams(tex, this.activeFilter);

    const entry: CachedGlTexture = { key, width, height, texture: tex, initialized: false };
    this.textureCache.set(key, entry);

    while (this.textureCache.size > MAX_CACHED_GL_TEXTURES) {
      const oldestKey = this.textureCache.keys().next().value;
      if (!oldestKey || oldestKey === key) break;
      const oldest = this.textureCache.get(oldestKey);
      this.textureCache.delete(oldestKey);
      if (oldest && oldest.texture !== this.texture) {
        this.gl.deleteTexture(oldest.texture);
      }
    }

    return entry;
  }

  private ensure3dResources(scale: 1 | 2 | 3 | 4): Gl3dResources {
    const targetWidth = NDS_3D_BASE_WIDTH * scale;
    const targetHeight = NDS_3D_BASE_HEIGHT * scale;

    if (this.gl3d && this.gl3d.scale === scale) {
      return this.gl3d;
    }

    if (this.gl3d) {
      this.resize3dTargets(this.gl3d, scale, targetWidth, targetHeight);
      return this.gl3d;
    }

    const gl = this.gl;
    const compiled = this.compileProgram(
      buildNds3dGlslVertexSource(),
      buildNds3dGlslFragmentSource(),
    );
    if (!compiled.ok || !compiled.program) {
      throw new Error(`SHADER_NDS_3D GLSL compile failed: ${compiled.error ?? "unknown"}`);
    }
    const program = compiled.program.program;

    const compiledComposite = this.compileProgram(
      PRESENT_2D_GLSL_VERT,
      NDS_3D_COMPOSITE_GLSL_FRAG,
    );
    if (!compiledComposite.ok || !compiledComposite.program) {
      gl.deleteProgram(program);
      throw new Error(
        `SHADER_NDS_3D composite GLSL compile failed: ${compiledComposite.error ?? "unknown"}`,
      );
    }

    // Bind Uniform Slot 0 (64 B) to binding 0 and Slot 1 (640 B) to binding 1
    const block0Idx = gl.getUniformBlockIndex?.(program, "Nds3dUniformSlot0");
    if (block0Idx !== undefined && block0Idx !== 0xffffffff) {
      gl.uniformBlockBinding?.(program, block0Idx, 0);
    }
    const block1Idx = gl.getUniformBlockIndex?.(program, "Nds3dUniformSlot1");
    if (block1Idx !== undefined && block1Idx !== 0xffffffff) {
      gl.uniformBlockBinding?.(program, block1Idx, 1);
    }

    const vao = gl.createVertexArray();
    const vbo = gl.createBuffer?.();
    const ibo = gl.createBuffer?.();
    const uboSlot0 = gl.createBuffer?.();
    const uboSlot1 = gl.createBuffer?.();
    const defaultWhiteTex = gl.createTexture();
    const mainFbo = gl.createFramebuffer?.();
    const colorTex = gl.createTexture();
    const depthRb = gl.createRenderbuffer?.();

    if (
      !vao ||
      !vbo ||
      !ibo ||
      !uboSlot0 ||
      !uboSlot1 ||
      !defaultWhiteTex ||
      !mainFbo ||
      !colorTex ||
      !depthRb
    ) {
      throw new Error("Failed to allocate WebGL2 SHADER_NDS_3D resources");
    }

    // Configure locked 48-byte vertex layout on VAO
    gl.bindVertexArray(vao);
    gl.bindBuffer?.(gl.ARRAY_BUFFER, vbo);
    gl.bindBuffer?.(gl.ELEMENT_ARRAY_BUFFER, ibo);
    gl.enableVertexAttribArray?.(0);
    gl.vertexAttribPointer?.(0, 4, gl.FLOAT, false, NDS_3D_VERTEX_STRIDE_BYTES, 0);
    gl.enableVertexAttribArray?.(1);
    gl.vertexAttribPointer?.(1, 4, gl.FLOAT, false, NDS_3D_VERTEX_STRIDE_BYTES, 16);
    gl.enableVertexAttribArray?.(2);
    gl.vertexAttribPointer?.(2, 2, gl.FLOAT, false, NDS_3D_VERTEX_STRIDE_BYTES, 32);
    gl.enableVertexAttribArray?.(3);
    gl.vertexAttribPointer?.(3, 2, gl.FLOAT, false, NDS_3D_VERTEX_STRIDE_BYTES, 40);
    gl.bindVertexArray(null);

    // Initialize Slot 0 (64 B) & Slot 1 (640 B) UBOs
    gl.bindBuffer?.(gl.UNIFORM_BUFFER, uboSlot0);
    gl.bufferData?.(
      gl.UNIFORM_BUFFER,
      packNds3dUniformSlot0(createDefaultNds3dSlot0(scale), this.slot0Scratch),
      gl.DYNAMIC_DRAW,
    );
    gl.bindBufferBase?.(gl.UNIFORM_BUFFER, 0, uboSlot0);

    gl.bindBuffer?.(gl.UNIFORM_BUFFER, uboSlot1);
    gl.bufferData?.(
      gl.UNIFORM_BUFFER,
      packNds3dUniformSlot1(createDefaultNds3dSlot1(), this.slot1Scratch),
      gl.DYNAMIC_DRAW,
    );
    gl.bindBufferBase?.(gl.UNIFORM_BUFFER, 1, uboSlot1);

    // 1x1 white default texture
    this.configureTextureParams(defaultWhiteTex, gl.NEAREST);
    gl.texImage2D(
      gl.TEXTURE_2D,
      0,
      gl.RGBA8,
      1,
      1,
      0,
      gl.RGBA,
      gl.UNSIGNED_BYTE,
      new Uint8Array([255, 255, 255, 255]),
    );

    const rttFbos: WebGLFramebuffer[] = [];
    const rttTextures: WebGLTexture[] = [];
    for (let i = 0; i < NDS_VIRTUAL_RTT_POOL_SIZE; i++) {
      const fbo = gl.createFramebuffer?.();
      const tex = gl.createTexture();
      if (fbo && tex) {
        rttFbos.push(fbo);
        rttTextures.push(tex);
      }
    }

    // Dedicated GL_NEAREST sampler for the 2D-over-3D alpha mask texture unit 1
    const mask2dSampler = gl.createSampler?.() ?? null;
    if (mask2dSampler) {
      gl.samplerParameteri?.(mask2dSampler, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
      gl.samplerParameteri?.(mask2dSampler, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
      gl.samplerParameteri?.(mask2dSampler, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
      gl.samplerParameteri?.(mask2dSampler, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    }

    const res: Gl3dResources = {
      program,
      uTex: gl.getUniformLocation(program, "u_tex"),
      compositeProg: compiledComposite.program,
      mask2dSampler,
      vao,
      vbo,
      ibo,
      uboSlot0,
      uboSlot1,
      defaultWhiteTex,
      scale,
      targetWidth,
      targetHeight,
      mainFbo,
      colorTex,
      depthRb,
      rttFbos,
      rttTextures,
    };

    this.resize3dTargets(res, scale, targetWidth, targetHeight);
    this.gl3d = res;
    return res;
  }

  private resize3dTargets(
    res: Gl3dResources,
    scale: 1 | 2 | 3 | 4,
    width: number,
    height: number,
  ): void {
    const gl = this.gl;
    res.scale = scale;
    res.targetWidth = width;
    res.targetHeight = height;

    this.configureTextureParams(res.colorTex, gl.LINEAR);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, width, height, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);

    gl.bindRenderbuffer?.(gl.RENDERBUFFER, res.depthRb);
    gl.renderbufferStorage?.(gl.RENDERBUFFER, gl.DEPTH_COMPONENT24, width, height);

    gl.bindFramebuffer?.(gl.FRAMEBUFFER, res.mainFbo);
    gl.framebufferTexture2D?.(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, res.colorTex, 0);
    gl.framebufferRenderbuffer?.(
      gl.FRAMEBUFFER,
      gl.DEPTH_ATTACHMENT,
      gl.RENDERBUFFER,
      res.depthRb,
    );

    for (let i = 0; i < res.rttTextures.length; i++) {
      const tex = res.rttTextures[i]!;
      const fbo = res.rttFbos[i]!;
      this.configureTextureParams(tex, gl.NEAREST);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, width, height, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);
      gl.bindFramebuffer?.(gl.FRAMEBUFFER, fbo);
      gl.framebufferTexture2D?.(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, tex, 0);
    }

    gl.bindFramebuffer?.(gl.FRAMEBUFFER, null);
  }

  private dispose3dResources(): void {
    if (!this.gl3d) return;
    const gl = this.gl;
    gl.deleteProgram(this.gl3d.program);
    gl.deleteProgram(this.gl3d.compositeProg.program);
    if (this.gl3d.mask2dSampler) {
      gl.deleteSampler?.(this.gl3d.mask2dSampler);
    }
    gl.deleteVertexArray(this.gl3d.vao);
    gl.deleteBuffer?.(this.gl3d.vbo);
    gl.deleteBuffer?.(this.gl3d.ibo);
    gl.deleteBuffer?.(this.gl3d.uboSlot0);
    gl.deleteBuffer?.(this.gl3d.uboSlot1);
    gl.deleteTexture(this.gl3d.defaultWhiteTex);
    gl.deleteTexture(this.gl3d.colorTex);
    gl.deleteRenderbuffer?.(this.gl3d.depthRb);
    gl.deleteFramebuffer?.(this.gl3d.mainFbo);
    for (const tex of this.gl3d.rttTextures) {
      gl.deleteTexture(tex);
    }
    for (const fbo of this.gl3d.rttFbos) {
      gl.deleteFramebuffer?.(fbo);
    }
    this.gl3d = null;
  }

  private applyPspGlDrawState(): void {
    const gl = this.gl;
    const clearMode = (this.pspCurrentGuFlags & PSP_GU_FLAG_BIT.CLEAR_MODE) !== 0;
    const alphaBlend = !clearMode && (this.pspCurrentGuFlags & PSP_GU_FLAG_BIT.ALPHA_BLEND) !== 0;
    const depthTest = !clearMode && (this.pspCurrentGuFlags & PSP_GU_FLAG_BIT.DEPTH_TEST) !== 0;
    const stencilTest = !clearMode && (this.pspCurrentGuFlags & PSP_GU_FLAG_BIT.STENCIL_TEST) !== 0;

    if (depthTest) {
      gl.enable?.(gl.DEPTH_TEST);
      gl.depthFunc?.(gl.LEQUAL);
      gl.depthMask?.(true);
    } else if (clearMode) {
      gl.disable?.(gl.DEPTH_TEST);
      gl.depthMask?.(true);
    } else {
      gl.disable?.(gl.DEPTH_TEST);
      gl.depthMask?.(false);
    }

    if (alphaBlend) {
      gl.enable?.(gl.BLEND);
      const b = decodePspBlendState(this.pspCurrentBlendFixA, this.pspCurrentBlendFixB);
      let eq: number = gl.FUNC_ADD;
      switch (b.op) {
        case PSP_BLEND_OP.SUBTRACT:
        case PSP_BLEND_OP.ABS:
          eq = gl.FUNC_SUBTRACT ?? gl.FUNC_ADD;
          break;
        case PSP_BLEND_OP.REVERSE_SUBTRACT:
          eq = gl.FUNC_REVERSE_SUBTRACT ?? gl.FUNC_ADD;
          break;
        case PSP_BLEND_OP.MIN:
          eq = gl.MIN ?? gl.FUNC_ADD;
          break;
        case PSP_BLEND_OP.MAX:
          eq = gl.MAX ?? gl.FUNC_ADD;
          break;
        case PSP_BLEND_OP.ADD:
        default:
          eq = gl.FUNC_ADD;
          break;
      }
      if (eq !== undefined) {
        gl.blendEquation?.(eq);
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

      let blendColorSet = false;
      const mapGlFactor = (
        factor: number,
        isSrc: boolean,
        fix: readonly [number, number, number],
        otherFixUsed: readonly [number, number, number] | null,
      ): number => {
        switch (factor & 0x0f) {
          case PSP_BLEND_FACTOR.COLOR:
            return isSrc
              ? (gl.DST_COLOR ?? gl.SRC_ALPHA)
              : (gl.SRC_COLOR ?? gl.ONE_MINUS_SRC_ALPHA);
          case PSP_BLEND_FACTOR.ONE_MINUS_COLOR:
            return isSrc
              ? (gl.ONE_MINUS_DST_COLOR ?? gl.SRC_ALPHA)
              : (gl.ONE_MINUS_SRC_COLOR ?? gl.ONE_MINUS_SRC_ALPHA);
          case PSP_BLEND_FACTOR.SRC_ALPHA:
          case PSP_BLEND_FACTOR.DOUBLE_SRC_ALPHA:
            return gl.SRC_ALPHA;
          case PSP_BLEND_FACTOR.ONE_MINUS_SRC_ALPHA:
          case PSP_BLEND_FACTOR.ONE_MINUS_DOUBLE_SRC_ALPHA:
            return gl.ONE_MINUS_SRC_ALPHA;
          case PSP_BLEND_FACTOR.DST_ALPHA:
          case PSP_BLEND_FACTOR.DOUBLE_DST_ALPHA:
            return gl.DST_ALPHA ?? gl.SRC_ALPHA;
          case PSP_BLEND_FACTOR.ONE_MINUS_DST_ALPHA:
          case PSP_BLEND_FACTOR.ONE_MINUS_DOUBLE_DST_ALPHA:
            return gl.ONE_MINUS_DST_ALPHA ?? gl.ONE_MINUS_SRC_ALPHA;
          case PSP_BLEND_FACTOR.FIX:
            if (isZeroFix(fix)) return gl.ZERO ?? 0;
            if (isOneFix(fix)) return gl.ONE ?? 1;
            if (otherFixUsed && isComplementFix(otherFixUsed, fix)) {
              return gl.ONE_MINUS_CONSTANT_COLOR ?? gl.ONE_MINUS_SRC_ALPHA;
            }
            if (!blendColorSet) {
              blendColorSet = true;
              gl.blendColor?.(fix[0], fix[1], fix[2], 1.0);
            }
            return gl.CONSTANT_COLOR ?? (isSrc ? gl.SRC_ALPHA : gl.ONE_MINUS_SRC_ALPHA);
          default:
            return gl.ONE ?? 1;
        }
      };

      const srcFac = mapGlFactor(b.srcFactor, true, b.fixA, null);
      const srcUsedConstant =
        gl.CONSTANT_COLOR !== undefined && srcFac === gl.CONSTANT_COLOR ? b.fixA : null;
      const dstFac = mapGlFactor(b.dstFactor, false, b.fixB, srcUsedConstant);

      if (
        typeof gl.blendFuncSeparate === "function" &&
        gl.ZERO !== undefined &&
        gl.ONE !== undefined
      ) {
        gl.blendFuncSeparate(srcFac, dstFac, gl.ZERO, gl.ONE);
      } else {
        gl.blendFunc?.(srcFac, dstFac);
      }
    } else {
      gl.disable?.(gl.BLEND);
    }

    if (gl.STENCIL_TEST !== undefined) {
      if (stencilTest) {
        const st = decodePspStencilState(this.pspCurrentBlendFixB);
        let stFunc: number = gl.ALWAYS;
        switch (st.func & 7) {
          case PSP_ALPHA_FUNC.NEVER:
            stFunc = gl.NEVER;
            break;
          case PSP_ALPHA_FUNC.EQUAL:
            stFunc = gl.EQUAL;
            break;
          case PSP_ALPHA_FUNC.NOTEQUAL:
            stFunc = gl.NOTEQUAL;
            break;
          case PSP_ALPHA_FUNC.LESS:
            stFunc = gl.LESS;
            break;
          case PSP_ALPHA_FUNC.LEQUAL:
            stFunc = gl.LEQUAL;
            break;
          case PSP_ALPHA_FUNC.GREATER:
            stFunc = gl.GREATER;
            break;
          case PSP_ALPHA_FUNC.GEQUAL:
            stFunc = gl.GEQUAL;
            break;
          case PSP_ALPHA_FUNC.ALWAYS:
          default:
            stFunc = gl.ALWAYS;
            break;
        }
        gl.enable?.(gl.STENCIL_TEST);
        gl.stencilFunc?.(stFunc, st.ref, st.mask);
        if (gl.KEEP !== undefined && gl.REPLACE !== undefined) {
          gl.stencilOp?.(gl.KEEP, gl.KEEP, gl.REPLACE);
        }
        gl.stencilMask?.(0xff);
      } else {
        gl.disable?.(gl.STENCIL_TEST);
      }
    }
  }

  private executePspGuCommands(
    cmdBytes: Uint8Array,
    scale: 1 | 2 | 3 | 4,
    frameIndex: number,
    t0: number,
  ): Gpu3dExecutionMetrics {
    const gl = this.gl;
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

    let activeTex: WebGLTexture = res.defaultWhiteTex;
    let activeIndexType: number = gl.UNSIGNED_SHORT;
    let activeIndexBytes = 2;
    let activeRenderTargetId = 0;
    let activeFbo: WebGLFramebuffer = res.mainFbo;

    gl.bindFramebuffer?.(gl.FRAMEBUFFER, res.mainFbo);
    gl.useProgram(res.program);
    gl.bindVertexArray(res.vao);
    this.applyPspGlDrawState();
    gl.viewport(0, 0, res.targetWidth, res.targetHeight);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, activeTex);
    if (res.uTex) gl.uniform1i(res.uTex, 0);

    const resolveGlTopology = (topology: GpuPrimitiveTopology): number => {
      switch (topology) {
        case GpuPrimitiveTopology.PointList:
          return gl.POINTS ?? 0;
        case GpuPrimitiveTopology.LineList:
          return gl.LINES ?? 1;
        case GpuPrimitiveTopology.LineStrip:
          return gl.LINE_STRIP ?? 3;
        case GpuPrimitiveTopology.TriangleStrip:
          return gl.TRIANGLE_STRIP ?? 5;
        case GpuPrimitiveTopology.TriangleList:
        default:
          return gl.TRIANGLES;
      }
    };

    for (const cmd of iterateGpuCommands(cmdBytes)) {
      commandCount++;
      switch (cmd.opcode) {
        case GpuCommandOpcode.BeginPass: {
          passCount++;
          activeRenderTargetId = cmd.renderTargetId;
          if (cmd.renderTargetId >= 1 && cmd.renderTargetId <= PSP_VIRTUAL_RTT_POOL_SIZE) {
            activeFbo = res.rttFbos[cmd.renderTargetId - 1] ?? res.mainFbo;
          } else {
            activeFbo = res.mainFbo;
            this.hasActive3dFrame = true;
          }
          gl.bindFramebuffer?.(gl.FRAMEBUFFER, activeFbo);
          gl.disable?.(gl.SCISSOR_TEST);
          let clearMask = 0;
          if ((cmd.clearFlags & 1) !== 0) {
            const [r, g, b, a] = unpackRgba32ToFloat4(cmd.clearRgba);
            gl.clearColor(r, g, b, a);
            clearMask |= gl.COLOR_BUFFER_BIT;
          }
          if ((cmd.clearFlags & 2) !== 0) {
            // Ensure depth writes are unmasked before gl.clear(DEPTH_BUFFER_BIT)
            gl.depthMask?.(true);
            gl.clearDepth?.(cmd.clearDepth);
            clearMask |= gl.DEPTH_BUFFER_BIT ?? 0x0100;
          }
          if ((cmd.clearFlags & 4) !== 0) {
            gl.stencilMask?.(0xff);
            gl.clearStencil?.((cmd.clearRgba >>> 24) & 0xff);
            clearMask |= gl.STENCIL_BUFFER_BIT ?? 0x0400;
          }
          if (clearMask !== 0) {
            gl.clear(clearMask);
          }
          break;
        }
        case GpuCommandOpcode.EndPass: {
          gl.disable?.(gl.SCISSOR_TEST);
          break;
        }
        case GpuCommandOpcode.BindPipeline: {
          gl.useProgram(res.program);
          gl.bindVertexArray(res.vao);
          break;
        }
        case GpuCommandOpcode.SetViewport: {
          const vx = Math.round(cmd.x * scale);
          const vw = Math.max(1, Math.round(cmd.width * scale));
          const vh = Math.max(1, Math.round(cmd.height * scale));
          const vy = res.targetHeight - Math.round(cmd.y * scale) - vh;
          gl.viewport(vx, vy, vw, vh);
          gl.depthRange?.(cmd.minDepth, cmd.maxDepth);
          break;
        }
        case GpuCommandOpcode.SetScissor: {
          gl.enable?.(gl.SCISSOR_TEST);
          const sx = cmd.x * scale;
          const sw = cmd.width * scale;
          const sh = cmd.height * scale;
          const sy = res.targetHeight - cmd.y * scale - sh;
          gl.scissor?.(sx, sy, sw, sh);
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
            const tex = gl.createTexture();
            if (tex) {
              gl.bindTexture(gl.TEXTURE_2D, tex);
              const wrapS =
                (cmd.texFlags & PSP_TEX_FLAG.CLAMP_U) !== 0 ? gl.CLAMP_TO_EDGE : gl.REPEAT;
              const wrapT =
                (cmd.texFlags & PSP_TEX_FLAG.CLAMP_V) !== 0 ? gl.CLAMP_TO_EDGE : gl.REPEAT;
              const filter =
                (cmd.texFlags & PSP_TEX_FLAG.NEAREST) !== 0 ? gl.NEAREST : gl.LINEAR;
              gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, wrapS);
              gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, wrapT);
              gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, filter);
              gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, filter);
              gl.pixelStorei(gl.UNPACK_ALIGNMENT, 4);
              gl.texImage2D(
                gl.TEXTURE_2D,
                0,
                gl.RGBA8,
                tw,
                th,
                0,
                gl.RGBA,
                gl.UNSIGNED_BYTE,
                cmd.data,
              );
              this.pspTex3dCache.set(cmd.contentHash, {
                width: tw,
                height: th,
                texFlags: cmd.texFlags,
                texture: tex,
              });
            }
          }
          break;
        }
        case GpuCommandOpcode.BindTexture: {
          const entry = this.pspTex3dCache.get(cmd.contentHash);
          activeTex = entry ? entry.texture : res.defaultWhiteTex;
          gl.activeTexture(gl.TEXTURE0);
          gl.bindTexture(gl.TEXTURE_2D, activeTex);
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
            gl.bindBuffer?.(gl.UNIFORM_BUFFER, res.uboSlot0);
            gl.bufferSubData?.(gl.UNIFORM_BUFFER, 0, this.pspSlot0Scratch);
            this.applyPspGlDrawState();
          }
          break;
        }
        case GpuCommandOpcode.UploadVertices: {
          gl.bindBuffer?.(gl.ARRAY_BUFFER, res.vbo);
          gl.bufferData?.(gl.ARRAY_BUFFER, cmd.data, gl.DYNAMIC_DRAW);
          break;
        }
        case GpuCommandOpcode.UploadIndices: {
          activeIndexType =
            cmd.indexFormat === GpuIndexFormat.Uint32 ? gl.UNSIGNED_INT : gl.UNSIGNED_SHORT;
          activeIndexBytes = cmd.indexFormat === GpuIndexFormat.Uint32 ? 4 : 2;
          gl.bindBuffer?.(gl.ELEMENT_ARRAY_BUFFER, res.ibo);
          gl.bufferData?.(gl.ELEMENT_ARRAY_BUFFER, cmd.data, gl.DYNAMIC_DRAW);
          break;
        }
        case GpuCommandOpcode.DrawArrays: {
          this.applyPspGlDrawState();
          gl.drawArrays(resolveGlTopology(cmd.topology), cmd.firstVertex, cmd.vertexCount);
          drawCalls++;
          trianglesSubmitted += countSubmittedTriangles(cmd.topology, cmd.vertexCount);
          break;
        }
        case GpuCommandOpcode.DrawIndexed: {
          this.applyPspGlDrawState();
          gl.drawElements?.(
            resolveGlTopology(cmd.topology),
            cmd.indexCount,
            activeIndexType,
            cmd.firstIndex * activeIndexBytes,
          );
          drawCalls++;
          trianglesSubmitted += countSubmittedTriangles(cmd.topology, cmd.indexCount);
          break;
        }
        case GpuCommandOpcode.BindVirtualRtt: {
          const rttIdx = resolvePspRttSlotIndex(cmd.rttId);
          rttBinds++;
          activeTex =
            (res.rttCaptured[rttIdx] ? res.rttSampleTextures[rttIdx] : res.rttTextures[rttIdx]) ??
            res.defaultWhiteTex;
          gl.activeTexture(gl.TEXTURE0);
          gl.bindTexture(gl.TEXTURE_2D, activeTex);
          break;
        }
        case GpuCommandOpcode.CaptureVirtualRtt: {
          const rttIdx = resolvePspRttSlotIndex(cmd.rttId);
          rttCaptures++;
          const srcFbo =
            activeRenderTargetId >= 1 && activeRenderTargetId <= PSP_VIRTUAL_RTT_POOL_SIZE
              ? (res.rttFbos[activeRenderTargetId - 1] ?? res.mainFbo)
              : res.mainFbo;
          const sampleTex = res.rttSampleTextures[rttIdx];
          const sampleFbo = res.rttSampleFbos[rttIdx];
          const capW =
            Math.max(1, Math.min(PSP_GU_BASE_WIDTH, cmd.width || PSP_GU_BASE_WIDTH)) * scale;
          const capH =
            Math.max(1, Math.min(PSP_GU_BASE_HEIGHT, cmd.height || PSP_GU_BASE_HEIGHT)) * scale;
          if (sampleTex && sampleFbo) {
            const curDims = res.rttSampleDims[rttIdx];
            if (!curDims || curDims.width !== capW || curDims.height !== capH) {
              this.configureTextureParams(sampleTex, gl.LINEAR);
              gl.texImage2D(
                gl.TEXTURE_2D,
                0,
                gl.RGBA8,
                capW,
                capH,
                0,
                gl.RGBA,
                gl.UNSIGNED_BYTE,
                null,
              );
              res.rttSampleDims[rttIdx] = { width: capW, height: capH };
              gl.bindTexture(gl.TEXTURE_2D, activeTex);
            }
            // Crop top-left [0..capW, 0..capH] from bottom-left WebGL FBO AND flip vertically so
            // row 0 (sampled at v=0.0) matches top-left PSP/WebGPU/CPU texture convention.
            gl.disable?.(gl.SCISSOR_TEST);
            gl.bindFramebuffer?.(gl.READ_FRAMEBUFFER, srcFbo);
            gl.bindFramebuffer?.(gl.DRAW_FRAMEBUFFER, sampleFbo);
            gl.blitFramebuffer?.(
              0,
              res.targetHeight,
              capW,
              res.targetHeight - capH,
              0,
              0,
              capW,
              capH,
              gl.COLOR_BUFFER_BIT,
              gl.NEAREST,
            );
            gl.bindFramebuffer?.(gl.FRAMEBUFFER, activeFbo);
            res.rttCaptured[rttIdx] = true;
            if ((cmd.flags & CAPTURE_RTT_FLAG.ASYNC_CPU_READBACK) !== 0) {
              const targetW = capW;
              const targetH = capH;
              this.rttReadback.scheduleReadback(
                cmd.rttId,
                frameIndex,
                scale,
                targetW,
                targetH,
                async () => {
                  if (typeof gl.readPixels !== "function") return null;
                  const buf = new Uint8Array(targetW * targetH * 4);
                  gl.bindFramebuffer?.(gl.READ_FRAMEBUFFER, sampleFbo);
                  gl.readPixels(0, 0, targetW, targetH, gl.RGBA, gl.UNSIGNED_BYTE, buf);
                  gl.bindFramebuffer?.(gl.READ_FRAMEBUFFER, null);
                  return buf;
                },
              );
            }
          }
          break;
        }
        default:
          break;
      }
    }

    gl.bindFramebuffer?.(gl.FRAMEBUFFER, null);
    gl.depthMask?.(true);
    if (gl.STENCIL_TEST !== undefined) {
      gl.disable?.(gl.STENCIL_TEST);
    }
    gl.disable?.(gl.SCISSOR_TEST);
    gl.disable?.(gl.DEPTH_TEST);
    gl.disable?.(gl.BLEND);

    const metrics: Gpu3dExecutionMetrics = {
      backend: "webgl2",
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

  private ensurePsp3dResources(scale: 1 | 2 | 3 | 4): PspGl3dResources {
    const targetWidth = PSP_GU_BASE_WIDTH * scale;
    const targetHeight = PSP_GU_BASE_HEIGHT * scale;

    if (this.pspGl3d && this.pspGl3d.scale === scale) {
      return this.pspGl3d;
    }

    if (this.pspGl3d) {
      this.resizePsp3dTargets(this.pspGl3d, scale, targetWidth, targetHeight);
      return this.pspGl3d;
    }

    const gl = this.gl;
    const compiled = this.compileProgram(
      buildPspGuGlslVertexSource(),
      buildPspGuGlslFragmentSource(),
    );
    if (!compiled.ok || !compiled.program) {
      throw new Error(`SHADER_PSP_GU GLSL compile failed: ${compiled.error ?? "unknown"}`);
    }
    const program = compiled.program.program;

    const compiledComposite = this.compileProgram(
      PRESENT_2D_GLSL_VERT,
      PSP_GU_COMPOSITE_GLSL_FRAG,
    );
    if (!compiledComposite.ok || !compiledComposite.program) {
      gl.deleteProgram(program);
      throw new Error(
        `SHADER_PSP_GU composite GLSL compile failed: ${compiledComposite.error ?? "unknown"}`,
      );
    }

    const block0Idx = gl.getUniformBlockIndex?.(program, "PspGuUniformSlot0");
    if (block0Idx !== undefined && block0Idx !== 0xffffffff) {
      gl.uniformBlockBinding?.(program, block0Idx, 0);
    }

    const vao = gl.createVertexArray();
    const vbo = gl.createBuffer?.();
    const ibo = gl.createBuffer?.();
    const uboSlot0 = gl.createBuffer?.();
    const defaultWhiteTex = gl.createTexture();
    const mainFbo = gl.createFramebuffer?.();
    const colorTex = gl.createTexture();
    const depthRb = gl.createRenderbuffer?.();

    if (
      !vao ||
      !vbo ||
      !ibo ||
      !uboSlot0 ||
      !defaultWhiteTex ||
      !mainFbo ||
      !colorTex ||
      !depthRb
    ) {
      throw new Error("Failed to allocate WebGL2 SHADER_PSP_GU resources");
    }

    // Configure locked 64-byte vertex layout on VAO
    gl.bindVertexArray(vao);
    gl.bindBuffer?.(gl.ARRAY_BUFFER, vbo);
    gl.bindBuffer?.(gl.ELEMENT_ARRAY_BUFFER, ibo);
    gl.enableVertexAttribArray?.(0);
    gl.vertexAttribPointer?.(0, 4, gl.FLOAT, false, PSP_GU_VERTEX_STRIDE_BYTES, 0);
    gl.enableVertexAttribArray?.(1);
    gl.vertexAttribPointer?.(1, 4, gl.FLOAT, false, PSP_GU_VERTEX_STRIDE_BYTES, 16);
    gl.enableVertexAttribArray?.(2);
    gl.vertexAttribPointer?.(2, 4, gl.FLOAT, false, PSP_GU_VERTEX_STRIDE_BYTES, 32);
    gl.enableVertexAttribArray?.(3);
    gl.vertexAttribPointer?.(3, 2, gl.FLOAT, false, PSP_GU_VERTEX_STRIDE_BYTES, 48);
    gl.enableVertexAttribArray?.(4);
    gl.vertexAttribPointer?.(4, 2, gl.FLOAT, false, PSP_GU_VERTEX_STRIDE_BYTES, 56);
    gl.bindVertexArray(null);

    // Initialize Slot 0 (128 B) UBO
    const defaultSlot0 = createDefaultPspGuSlot0(scale);
    this.pspCurrentGuFlags = defaultSlot0.guFlags;
    this.pspCurrentBlendFixA = [...defaultSlot0.blendFixA];
    this.pspCurrentBlendFixB = [...defaultSlot0.blendFixB];
    gl.bindBuffer?.(gl.UNIFORM_BUFFER, uboSlot0);
    gl.bufferData?.(
      gl.UNIFORM_BUFFER,
      packPspGuUniformSlot0(defaultSlot0, this.pspSlot0Scratch),
      gl.DYNAMIC_DRAW,
    );
    gl.bindBufferBase?.(gl.UNIFORM_BUFFER, 0, uboSlot0);

    // 1x1 white default texture
    this.configureTextureParams(defaultWhiteTex, gl.LINEAR);
    gl.texImage2D(
      gl.TEXTURE_2D,
      0,
      gl.RGBA8,
      1,
      1,
      0,
      gl.RGBA,
      gl.UNSIGNED_BYTE,
      new Uint8Array([255, 255, 255, 255]),
    );

    const rttFbos: WebGLFramebuffer[] = [];
    const rttTextures: WebGLTexture[] = [];
    const rttSampleFbos: WebGLFramebuffer[] = [];
    const rttSampleTextures: WebGLTexture[] = [];
    const rttSampleDims: Array<{ width: number; height: number }> = [];
    const rttCaptured: boolean[] = [];
    for (let i = 0; i < PSP_VIRTUAL_RTT_POOL_SIZE; i++) {
      const fbo = gl.createFramebuffer?.();
      const tex = gl.createTexture();
      const sampleFbo = gl.createFramebuffer?.();
      const sampleTex = gl.createTexture();
      if (fbo && tex && sampleFbo && sampleTex) {
        rttFbos.push(fbo);
        rttTextures.push(tex);
        rttSampleFbos.push(sampleFbo);
        rttSampleTextures.push(sampleTex);
        rttSampleDims.push({ width: targetWidth, height: targetHeight });
        rttCaptured.push(false);
      }
    }

    const res: PspGl3dResources = {
      program,
      uTex: gl.getUniformLocation(program, "u_tex"),
      compositeProg: compiledComposite.program,
      vao,
      vbo,
      ibo,
      uboSlot0,
      defaultWhiteTex,
      scale,
      targetWidth,
      targetHeight,
      mainFbo,
      colorTex,
      depthRb,
      rttFbos,
      rttTextures,
      rttSampleFbos,
      rttSampleTextures,
      rttSampleDims,
      rttCaptured,
    };

    this.resizePsp3dTargets(res, scale, targetWidth, targetHeight);
    this.pspGl3d = res;
    return res;
  }

  private resizePsp3dTargets(
    res: PspGl3dResources,
    scale: 1 | 2 | 3 | 4,
    width: number,
    height: number,
  ): void {
    const gl = this.gl;
    res.scale = scale;
    res.targetWidth = width;
    res.targetHeight = height;

    this.configureTextureParams(res.colorTex, gl.LINEAR);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, width, height, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);

    const depthStencilFormat = gl.DEPTH24_STENCIL8 ?? gl.DEPTH_COMPONENT24;
    const depthStencilAttachment = gl.DEPTH_STENCIL_ATTACHMENT ?? gl.DEPTH_ATTACHMENT;
    gl.bindRenderbuffer?.(gl.RENDERBUFFER, res.depthRb);
    gl.renderbufferStorage?.(gl.RENDERBUFFER, depthStencilFormat, width, height);

    gl.bindFramebuffer?.(gl.FRAMEBUFFER, res.mainFbo);
    gl.framebufferTexture2D?.(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, res.colorTex, 0);
    gl.framebufferRenderbuffer?.(
      gl.FRAMEBUFFER,
      depthStencilAttachment,
      gl.RENDERBUFFER,
      res.depthRb,
    );

    for (let i = 0; i < res.rttTextures.length; i++) {
      const tex = res.rttTextures[i]!;
      const fbo = res.rttFbos[i]!;
      this.configureTextureParams(tex, gl.LINEAR);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, width, height, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);
      gl.bindFramebuffer?.(gl.FRAMEBUFFER, fbo);
      gl.framebufferTexture2D?.(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, tex, 0);
      gl.framebufferRenderbuffer?.(
        gl.FRAMEBUFFER,
        depthStencilAttachment,
        gl.RENDERBUFFER,
        res.depthRb,
      );

      const sampleTex = res.rttSampleTextures[i];
      const sampleFbo = res.rttSampleFbos[i];
      if (sampleTex && sampleFbo) {
        this.configureTextureParams(sampleTex, gl.LINEAR);
        gl.texImage2D(
          gl.TEXTURE_2D,
          0,
          gl.RGBA8,
          width,
          height,
          0,
          gl.RGBA,
          gl.UNSIGNED_BYTE,
          null,
        );
        gl.bindFramebuffer?.(gl.FRAMEBUFFER, sampleFbo);
        gl.framebufferTexture2D?.(
          gl.FRAMEBUFFER,
          gl.COLOR_ATTACHMENT0,
          gl.TEXTURE_2D,
          sampleTex,
          0,
        );
        res.rttSampleDims[i] = { width, height };
        res.rttCaptured[i] = false;
      }
    }

    gl.bindFramebuffer?.(gl.FRAMEBUFFER, null);
  }

  private disposePsp3dResources(): void {
    if (!this.pspGl3d) return;
    const gl = this.gl;
    gl.deleteProgram(this.pspGl3d.program);
    gl.deleteProgram(this.pspGl3d.compositeProg.program);
    gl.deleteVertexArray(this.pspGl3d.vao);
    gl.deleteBuffer?.(this.pspGl3d.vbo);
    gl.deleteBuffer?.(this.pspGl3d.ibo);
    gl.deleteBuffer?.(this.pspGl3d.uboSlot0);
    gl.deleteTexture(this.pspGl3d.defaultWhiteTex);
    gl.deleteTexture(this.pspGl3d.colorTex);
    gl.deleteRenderbuffer?.(this.pspGl3d.depthRb);
    gl.deleteFramebuffer?.(this.pspGl3d.mainFbo);
    for (const tex of this.pspGl3d.rttTextures) {
      gl.deleteTexture(tex);
    }
    for (const fbo of this.pspGl3d.rttFbos) {
      gl.deleteFramebuffer?.(fbo);
    }
    for (const tex of this.pspGl3d.rttSampleTextures) {
      gl.deleteTexture(tex);
    }
    for (const fbo of this.pspGl3d.rttSampleFbos) {
      gl.deleteFramebuffer?.(fbo);
    }
    this.pspGl3d = null;
  }

  private executePsx3dCommands(
    cmdBytes: Uint8Array,
    scale: 1 | 2 | 3 | 4,
    frameIndex: number,
    t0: number,
  ): Gpu3dExecutionMetrics {
    const gl = this.gl;
    this.active3dPipeline = ShaderPipelineId.Psx3d;
    const disp = detectPsxDisplayDimensions(cmdBytes);
    const res = this.ensurePsx3dResources(scale, disp.width, disp.height);

    let commandCount = 0;
    let passCount = 0;
    let drawCalls = 0;
    let trianglesSubmitted = 0;
    let texturesUploaded = 0;
    let textureCacheHits = 0;
    let rttCaptures = 0;
    let rttBinds = 0;

    let activeTex: WebGLTexture = res.defaultWhiteTex;
    let activeIndexType: number = gl.UNSIGNED_SHORT;
    let activeIndexBytes = 2;
    let activeRenderTargetId = 0;
    let activeFbo: WebGLFramebuffer = res.mainFbo;
    let activePipelineFlags = 0;

    const applyPsxGlPipelineState = (pipeFlags: number): void => {
      const blendMode = pipeFlags & PSX_PIPELINE_FLAG.BLEND_MODE_MASK;
      const maskCheck = (pipeFlags & PSX_PIPELINE_FLAG.MASK_CHECK) !== 0;
      const forceMask = (pipeFlags & PSX_PIPELINE_FLAG.FORCE_MASK) !== 0;
      const depthTest = (pipeFlags & PSX_PIPELINE_FLAG.DEPTH_TEST) !== 0;

      if (depthTest) {
        gl.enable?.(gl.DEPTH_TEST);
        gl.depthFunc?.(gl.LEQUAL);
        gl.depthMask?.(true);
      } else {
        gl.disable?.(gl.DEPTH_TEST);
        gl.depthMask?.(false);
      }

      if (blendMode === PSX_BLEND_MODE.OPAQUE) {
        gl.disable?.(gl.BLEND);
      } else {
        gl.enable?.(gl.BLEND);
        if (blendMode === PSX_BLEND_MODE.HALF_ADD) {
          gl.blendEquationSeparate?.(gl.FUNC_ADD, gl.FUNC_ADD);
          gl.blendFuncSeparate?.(
            gl.ONE,
            gl.ONE_MINUS_SRC_ALPHA,
            gl.ONE,
            gl.ONE_MINUS_SRC_ALPHA,
          );
        } else if (blendMode === PSX_BLEND_MODE.ADD || blendMode === PSX_BLEND_MODE.ADD_QUARTER) {
          gl.blendEquationSeparate?.(gl.FUNC_ADD, gl.FUNC_ADD);
          gl.blendFuncSeparate?.(gl.ONE, gl.ONE_MINUS_SRC_ALPHA, gl.ZERO, gl.ONE);
        } else if (blendMode === PSX_BLEND_MODE.SUBTRACT) {
          gl.blendEquationSeparate?.(gl.FUNC_REVERSE_SUBTRACT, gl.FUNC_ADD);
          gl.blendFuncSeparate?.(gl.ONE, gl.ONE, gl.ZERO, gl.ONE);
        }
      }

      if (maskCheck || forceMask) {
        gl.enable?.(gl.STENCIL_TEST);
        const ref = !maskCheck && forceMask ? 1 : 0;
        gl.stencilFunc?.(maskCheck ? gl.EQUAL : gl.ALWAYS, ref, 0x01);
        gl.stencilMask?.(forceMask ? 0x01 : 0x00);
        gl.stencilOp?.(
          gl.KEEP,
          gl.KEEP,
          forceMask ? (maskCheck ? gl.INCR : gl.REPLACE) : gl.KEEP,
        );
      } else {
        gl.disable?.(gl.STENCIL_TEST);
      }
    };

    const syncPsxGlUniformBlendFlags = (pipeFlags: number): void => {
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
      gl.bindBuffer?.(gl.UNIFORM_BUFFER, res.uboSlot0);
      gl.bufferSubData?.(gl.UNIFORM_BUFFER, 0, this.psxSlot0Scratch);
    };

    gl.bindFramebuffer?.(gl.FRAMEBUFFER, res.mainFbo);
    gl.useProgram(res.program);
    gl.bindVertexArray(res.vao);
    gl.bindBufferBase?.(gl.UNIFORM_BUFFER, 0, res.uboSlot0);
    applyPsxGlPipelineState(activePipelineFlags);
    gl.viewport(0, 0, res.targetWidth, res.targetHeight);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, activeTex);
    if (res.uTex) gl.uniform1i(res.uTex, 0);

    const resolveGlTopology = (topology: GpuPrimitiveTopology): number => {
      switch (topology) {
        case GpuPrimitiveTopology.PointList:
          return gl.POINTS ?? 0;
        case GpuPrimitiveTopology.LineList:
          return gl.LINES ?? 1;
        case GpuPrimitiveTopology.LineStrip:
          return gl.LINE_STRIP ?? 3;
        case GpuPrimitiveTopology.TriangleStrip:
          return gl.TRIANGLE_STRIP ?? 5;
        case GpuPrimitiveTopology.TriangleList:
        default:
          return gl.TRIANGLES;
      }
    };

    for (const cmd of iterateGpuCommands(cmdBytes)) {
      commandCount++;
      switch (cmd.opcode) {
        case GpuCommandOpcode.BeginPass: {
          passCount++;
          activeRenderTargetId = cmd.renderTargetId;
          if (cmd.renderTargetId >= 1 && cmd.renderTargetId <= PSX_VIRTUAL_RTT_POOL_SIZE) {
            activeFbo = res.rttFbos[cmd.renderTargetId - 1] ?? res.mainFbo;
          } else {
            activeFbo = res.mainFbo;
            this.hasActive3dFrame = true;
          }
          gl.bindFramebuffer?.(gl.FRAMEBUFFER, activeFbo);
          gl.disable?.(gl.SCISSOR_TEST);
          let clearMask = 0;
          if ((cmd.clearFlags & 1) !== 0) {
            const [r, g, b, a] = unpackRgba32ToFloat4(cmd.clearRgba);
            gl.clearColor(r, g, b, a);
            clearMask |= gl.COLOR_BUFFER_BIT;
          }
          if ((cmd.clearFlags & 2) !== 0) {
            gl.depthMask?.(true);
            gl.stencilMask?.(0xff);
            gl.clearDepth?.(cmd.clearDepth);
            gl.clearStencil?.(0);
            clearMask |= (gl.DEPTH_BUFFER_BIT ?? 0x0100) | (gl.STENCIL_BUFFER_BIT ?? 0x0400);
          }
          if (clearMask !== 0) {
            gl.clear(clearMask);
          }
          applyPsxGlPipelineState(activePipelineFlags);
          break;
        }
        case GpuCommandOpcode.EndPass: {
          gl.disable?.(gl.SCISSOR_TEST);
          break;
        }
        case GpuCommandOpcode.BindPipeline: {
          gl.useProgram(res.program);
          gl.bindVertexArray(res.vao);
          activePipelineFlags = cmd.flags;
          applyPsxGlPipelineState(activePipelineFlags);
          syncPsxGlUniformBlendFlags(activePipelineFlags);
          break;
        }
        case GpuCommandOpcode.SetViewport: {
          const vx = Math.round(cmd.x * scale);
          const vw = Math.max(1, Math.round(cmd.width * scale));
          const vh = Math.max(1, Math.round(cmd.height * scale));
          const vy = res.targetHeight - Math.round(cmd.y * scale) - vh;
          gl.viewport(vx, vy, vw, vh);
          gl.depthRange?.(cmd.minDepth, cmd.maxDepth);
          break;
        }
        case GpuCommandOpcode.SetScissor: {
          gl.enable?.(gl.SCISSOR_TEST);
          const sx = cmd.x * scale;
          const sw = cmd.width * scale;
          const sh = cmd.height * scale;
          const sy = res.targetHeight - cmd.y * scale - sh;
          gl.scissor?.(sx, sy, sw, sh);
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
            const tex = gl.createTexture();
            if (tex) {
              gl.bindTexture(gl.TEXTURE_2D, tex);
              const wrapS =
                (cmd.texFlags & PSX_TEX_FLAG.REPEAT_U) !== 0 ? gl.REPEAT : gl.CLAMP_TO_EDGE;
              const wrapT =
                (cmd.texFlags & PSX_TEX_FLAG.REPEAT_V) !== 0 ? gl.REPEAT : gl.CLAMP_TO_EDGE;
              const filter =
                (cmd.texFlags & PSX_TEX_FLAG.LINEAR) !== 0 ? gl.LINEAR : gl.NEAREST;
              gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, wrapS);
              gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, wrapT);
              gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, filter);
              gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, filter);
              gl.pixelStorei(gl.UNPACK_ALIGNMENT, 4);
              gl.texImage2D(
                gl.TEXTURE_2D,
                0,
                gl.RGBA8,
                tw,
                th,
                0,
                gl.RGBA,
                gl.UNSIGNED_BYTE,
                cmd.data,
              );
              this.psxTex3dCache.set(cmd.contentHash, {
                width: tw,
                height: th,
                texFlags: cmd.texFlags,
                texture: tex,
              });
            }
          }
          break;
        }
        case GpuCommandOpcode.BindTexture: {
          const entry = this.psxTex3dCache.get(cmd.contentHash);
          activeTex = entry ? entry.texture : res.defaultWhiteTex;
          gl.activeTexture(gl.TEXTURE0);
          gl.bindTexture(gl.TEXTURE_2D, activeTex);
          break;
        }
        case GpuCommandOpcode.SetUniforms: {
          if (cmd.slot === 0 && cmd.data.byteLength >= PSX_3D_UNIFORM_SLOT0_BYTES) {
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
            gl.bindBuffer?.(gl.UNIFORM_BUFFER, res.uboSlot0);
            gl.bufferSubData?.(gl.UNIFORM_BUFFER, 0, this.psxSlot0Scratch);
          }
          break;
        }
        case GpuCommandOpcode.UploadVertices: {
          gl.bindBuffer?.(gl.ARRAY_BUFFER, res.vbo);
          gl.bufferData?.(gl.ARRAY_BUFFER, cmd.data, gl.DYNAMIC_DRAW);
          break;
        }
        case GpuCommandOpcode.UploadIndices: {
          activeIndexType =
            cmd.indexFormat === GpuIndexFormat.Uint32 ? gl.UNSIGNED_INT : gl.UNSIGNED_SHORT;
          activeIndexBytes = cmd.indexFormat === GpuIndexFormat.Uint32 ? 4 : 2;
          gl.bindBuffer?.(gl.ELEMENT_ARRAY_BUFFER, res.ibo);
          gl.bufferData?.(gl.ELEMENT_ARRAY_BUFFER, cmd.data, gl.DYNAMIC_DRAW);
          break;
        }
        case GpuCommandOpcode.DrawArrays: {
          gl.drawArrays(resolveGlTopology(cmd.topology), cmd.firstVertex, cmd.vertexCount);
          drawCalls++;
          trianglesSubmitted += countSubmittedTriangles(cmd.topology, cmd.vertexCount);
          break;
        }
        case GpuCommandOpcode.DrawIndexed: {
          gl.drawElements?.(
            resolveGlTopology(cmd.topology),
            cmd.indexCount,
            activeIndexType,
            cmd.firstIndex * activeIndexBytes,
          );
          drawCalls++;
          trianglesSubmitted += countSubmittedTriangles(cmd.topology, cmd.indexCount);
          break;
        }
        case GpuCommandOpcode.BindVirtualRtt: {
          const rttIdx = resolvePsxRttSlotIndex(cmd.rttId);
          rttBinds++;
          activeTex = res.rttTextures[rttIdx] ?? res.defaultWhiteTex;
          gl.activeTexture(gl.TEXTURE0);
          gl.bindTexture(gl.TEXTURE_2D, activeTex);
          break;
        }
        case GpuCommandOpcode.CaptureVirtualRtt: {
          const rttIdx = resolvePsxRttSlotIndex(cmd.rttId);
          rttCaptures++;
          const srcFbo =
            activeRenderTargetId >= 1 && activeRenderTargetId <= PSX_VIRTUAL_RTT_POOL_SIZE
              ? (res.rttFbos[activeRenderTargetId - 1] ?? res.mainFbo)
              : res.mainFbo;
          const dstFbo = res.rttFbos[rttIdx];
          if (dstFbo) {
            if (srcFbo !== dstFbo) {
              gl.bindFramebuffer?.(gl.READ_FRAMEBUFFER, srcFbo);
              gl.bindFramebuffer?.(gl.DRAW_FRAMEBUFFER, dstFbo);
              gl.blitFramebuffer?.(
                0,
                0,
                res.targetWidth,
                res.targetHeight,
                0,
                0,
                res.targetWidth,
                res.targetHeight,
                gl.COLOR_BUFFER_BIT,
                gl.NEAREST,
              );
              gl.bindFramebuffer?.(gl.FRAMEBUFFER, activeFbo);
            }
            if ((cmd.flags & CAPTURE_RTT_FLAG.ASYNC_CPU_READBACK) !== 0) {
              const targetW = res.targetWidth;
              const targetH = res.targetHeight;
              this.rttReadback.scheduleReadback(
                cmd.rttId,
                frameIndex,
                scale,
                targetW,
                targetH,
                async () => {
                  if (typeof gl.readPixels !== "function") return null;
                  const buf = new Uint8Array(targetW * targetH * 4);
                  gl.bindFramebuffer?.(gl.READ_FRAMEBUFFER, dstFbo);
                  gl.readPixels(0, 0, targetW, targetH, gl.RGBA, gl.UNSIGNED_BYTE, buf);
                  gl.bindFramebuffer?.(gl.READ_FRAMEBUFFER, null);
                  return buf;
                },
              );
            }
          }
          break;
        }
        default:
          break;
      }
    }

    gl.bindFramebuffer?.(gl.FRAMEBUFFER, null);
    gl.disable?.(gl.SCISSOR_TEST);
    gl.disable?.(gl.DEPTH_TEST);
    gl.disable?.(gl.STENCIL_TEST);
    gl.disable?.(gl.BLEND);
    gl.depthMask?.(true);

    const metrics: Gpu3dExecutionMetrics = {
      backend: "webgl2",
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
  ): PsxGl3dResources {
    const targetWidth = baseWidth * scale;
    const targetHeight = baseHeight * scale;

    if (
      this.psxGl3d &&
      this.psxGl3d.scale === scale &&
      this.psxGl3d.baseWidth === baseWidth &&
      this.psxGl3d.baseHeight === baseHeight
    ) {
      return this.psxGl3d;
    }

    if (this.psxGl3d) {
      this.resizePsx3dTargets(this.psxGl3d, scale, baseWidth, baseHeight, targetWidth, targetHeight);
      return this.psxGl3d;
    }

    const gl = this.gl;
    const compiled = this.compileProgram(
      buildPsx3dGlslVertexSource(),
      buildPsx3dGlslFragmentSource(),
    );
    if (!compiled.ok || !compiled.program) {
      throw new Error(`SHADER_PSX_3D GLSL compile failed: ${compiled.error ?? "unknown"}`);
    }
    const program = compiled.program.program;

    const compiledComposite = this.compileProgram(
      PRESENT_2D_GLSL_VERT,
      PSX_3D_COMPOSITE_GLSL_FRAG,
    );
    if (!compiledComposite.ok || !compiledComposite.program) {
      gl.deleteProgram(program);
      throw new Error(
        `SHADER_PSX_3D composite GLSL compile failed: ${compiledComposite.error ?? "unknown"}`,
      );
    }

    const block0Idx = gl.getUniformBlockIndex?.(program, "Psx3dUniformSlot0");
    if (block0Idx !== undefined && block0Idx !== 0xffffffff) {
      gl.uniformBlockBinding?.(program, block0Idx, 0);
    }

    const vao = gl.createVertexArray();
    const vbo = gl.createBuffer?.();
    const ibo = gl.createBuffer?.();
    const uboSlot0 = gl.createBuffer?.();
    const defaultWhiteTex = gl.createTexture();
    const mainFbo = gl.createFramebuffer?.();
    const colorTex = gl.createTexture();
    const depthStencilRb = gl.createRenderbuffer?.();

    if (
      !vao ||
      !vbo ||
      !ibo ||
      !uboSlot0 ||
      !defaultWhiteTex ||
      !mainFbo ||
      !colorTex ||
      !depthStencilRb
    ) {
      throw new Error("Failed to allocate WebGL2 SHADER_PSX_3D resources");
    }

    // Configure locked 48-byte vertex layout on VAO
    gl.bindVertexArray(vao);
    gl.bindBuffer?.(gl.ARRAY_BUFFER, vbo);
    gl.bindBuffer?.(gl.ELEMENT_ARRAY_BUFFER, ibo);
    gl.enableVertexAttribArray?.(0);
    gl.vertexAttribPointer?.(0, 4, gl.FLOAT, false, PSX_3D_VERTEX_STRIDE_BYTES, 0);
    gl.enableVertexAttribArray?.(1);
    gl.vertexAttribPointer?.(1, 4, gl.FLOAT, false, PSX_3D_VERTEX_STRIDE_BYTES, 16);
    gl.enableVertexAttribArray?.(2);
    gl.vertexAttribPointer?.(2, 2, gl.FLOAT, false, PSX_3D_VERTEX_STRIDE_BYTES, 32);
    gl.enableVertexAttribArray?.(3);
    gl.vertexAttribPointer?.(3, 2, gl.FLOAT, false, PSX_3D_VERTEX_STRIDE_BYTES, 40);
    gl.bindVertexArray(null);

    // Initialize Slot 0 (64 B) UBO
    gl.bindBuffer?.(gl.UNIFORM_BUFFER, uboSlot0);
    gl.bufferData?.(
      gl.UNIFORM_BUFFER,
      packPsx3dUniformSlot0(createDefaultPsx3dSlot0(scale, baseWidth, baseHeight), this.psxSlot0Scratch),
      gl.DYNAMIC_DRAW,
    );
    gl.bindBufferBase?.(gl.UNIFORM_BUFFER, 0, uboSlot0);

    // 1x1 white default texture
    this.configureTextureParams(defaultWhiteTex, gl.NEAREST);
    gl.texImage2D(
      gl.TEXTURE_2D,
      0,
      gl.RGBA8,
      1,
      1,
      0,
      gl.RGBA,
      gl.UNSIGNED_BYTE,
      new Uint8Array([255, 255, 255, 255]),
    );

    const rttFbos: WebGLFramebuffer[] = [];
    const rttTextures: WebGLTexture[] = [];
    for (let i = 0; i < PSX_VIRTUAL_RTT_POOL_SIZE; i++) {
      const fbo = gl.createFramebuffer?.();
      const tex = gl.createTexture();
      if (fbo && tex) {
        rttFbos.push(fbo);
        rttTextures.push(tex);
      }
    }

    const res: PsxGl3dResources = {
      program,
      uTex: gl.getUniformLocation(program, "u_tex"),
      compositeProg: compiledComposite.program,
      vao,
      vbo,
      ibo,
      uboSlot0,
      defaultWhiteTex,
      scale,
      baseWidth,
      baseHeight,
      targetWidth,
      targetHeight,
      mainFbo,
      colorTex,
      depthStencilRb,
      rttFbos,
      rttTextures,
    };

    this.resizePsx3dTargets(res, scale, baseWidth, baseHeight, targetWidth, targetHeight);
    this.psxGl3d = res;
    return res;
  }

  private resizePsx3dTargets(
    res: PsxGl3dResources,
    scale: 1 | 2 | 3 | 4,
    baseWidth: number,
    baseHeight: number,
    width: number,
    height: number,
  ): void {
    const gl = this.gl;
    res.scale = scale;
    res.baseWidth = baseWidth;
    res.baseHeight = baseHeight;
    res.targetWidth = width;
    res.targetHeight = height;

    this.configureTextureParams(res.colorTex, gl.LINEAR);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, width, height, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);

    gl.bindRenderbuffer?.(gl.RENDERBUFFER, res.depthStencilRb);
    gl.renderbufferStorage?.(
      gl.RENDERBUFFER,
      gl.DEPTH24_STENCIL8 ?? gl.DEPTH_COMPONENT24,
      width,
      height,
    );

    gl.bindFramebuffer?.(gl.FRAMEBUFFER, res.mainFbo);
    gl.framebufferTexture2D?.(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, res.colorTex, 0);
    gl.framebufferRenderbuffer?.(
      gl.FRAMEBUFFER,
      gl.DEPTH_STENCIL_ATTACHMENT ?? gl.DEPTH_ATTACHMENT,
      gl.RENDERBUFFER,
      res.depthStencilRb,
    );

    for (let i = 0; i < res.rttTextures.length; i++) {
      const tex = res.rttTextures[i]!;
      const fbo = res.rttFbos[i]!;
      this.configureTextureParams(tex, gl.NEAREST);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, width, height, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);
      gl.bindFramebuffer?.(gl.FRAMEBUFFER, fbo);
      gl.framebufferTexture2D?.(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, tex, 0);
      gl.framebufferRenderbuffer?.(
        gl.FRAMEBUFFER,
        gl.DEPTH_STENCIL_ATTACHMENT ?? gl.DEPTH_ATTACHMENT,
        gl.RENDERBUFFER,
        res.depthStencilRb,
      );
    }

    gl.bindFramebuffer?.(gl.FRAMEBUFFER, null);
  }

  private disposePsx3dResources(): void {
    if (!this.psxGl3d) return;
    const gl = this.gl;
    gl.deleteProgram(this.psxGl3d.program);
    gl.deleteProgram(this.psxGl3d.compositeProg.program);
    gl.deleteVertexArray(this.psxGl3d.vao);
    gl.deleteBuffer?.(this.psxGl3d.vbo);
    gl.deleteBuffer?.(this.psxGl3d.ibo);
    gl.deleteBuffer?.(this.psxGl3d.uboSlot0);
    gl.deleteTexture(this.psxGl3d.defaultWhiteTex);
    gl.deleteTexture(this.psxGl3d.colorTex);
    gl.deleteRenderbuffer?.(this.psxGl3d.depthStencilRb);
    gl.deleteFramebuffer?.(this.psxGl3d.mainFbo);
    for (const tex of this.psxGl3d.rttTextures) {
      gl.deleteTexture(tex);
    }
    for (const fbo of this.psxGl3d.rttFbos) {
      gl.deleteFramebuffer?.(fbo);
    }
    this.psxGl3d = null;
  }

  /**
   * Approximate WebGL2 fallback for `SHADER_N64_RDP` (`ShaderPipelineId.N64Rdp = 4`):
   * cleanly ignores Compute LLE RDP slots 4 (`"RDP1"`) and 5 (4096 B TMEM) and renders the
   * HLE vertex/fragment draw stream (`48` B vertices, `96` B Slot 0 UBO, 1x-4x scaling, 8 RTTs).
   */
  private executeN64RdpCommands(
    cmdBytes: Uint8Array,
    scale: 1 | 2 | 3 | 4,
    frameIndex: number,
    t0: number,
  ): Gpu3dExecutionMetrics {
    const gl = this.gl;
    this.active3dPipeline = ShaderPipelineId.N64Rdp;
    const disp = detectN64DisplayDimensions(cmdBytes);
    const res = this.ensureN64RdpResources(scale, disp.width, disp.height);

    let commandCount = 0;
    let passCount = 0;
    let drawCalls = 0;
    let trianglesSubmitted = 0;
    let texturesUploaded = 0;
    let textureCacheHits = 0;
    let rttCaptures = 0;
    let rttBinds = 0;

    let activeTex: WebGLTexture = res.defaultWhiteTex;
    let activeIndexType: number = gl.UNSIGNED_SHORT;
    let activeIndexBytes = 2;
    let activeRenderTargetId = 0;
    let activeFbo: WebGLFramebuffer = res.mainFbo;

    gl.bindFramebuffer?.(gl.FRAMEBUFFER, res.mainFbo);
    gl.useProgram(res.program);
    gl.bindVertexArray(res.vao);
    gl.bindBufferBase?.(gl.UNIFORM_BUFFER, 0, res.uboSlot0);
    gl.enable?.(gl.DEPTH_TEST);
    gl.depthFunc?.(gl.LEQUAL);
    gl.enable?.(gl.BLEND);
    gl.blendFunc?.(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
    gl.viewport(0, 0, res.targetWidth, res.targetHeight);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, activeTex);
    if (res.uTex) gl.uniform1i(res.uTex, 0);

    const resolveGlTopology = (topology: GpuPrimitiveTopology): number => {
      switch (topology) {
        case GpuPrimitiveTopology.PointList:
          return gl.POINTS ?? 0;
        case GpuPrimitiveTopology.LineList:
          return gl.LINES ?? 1;
        case GpuPrimitiveTopology.LineStrip:
          return gl.LINE_STRIP ?? 3;
        case GpuPrimitiveTopology.TriangleStrip:
          return gl.TRIANGLE_STRIP ?? 5;
        case GpuPrimitiveTopology.TriangleList:
        default:
          return gl.TRIANGLES;
      }
    };

    for (const cmd of iterateGpuCommands(cmdBytes)) {
      commandCount++;
      switch (cmd.opcode) {
        case GpuCommandOpcode.BeginPass: {
          passCount++;
          activeRenderTargetId = cmd.renderTargetId;
          if (cmd.renderTargetId >= 1 && cmd.renderTargetId <= N64_VIRTUAL_RTT_POOL_SIZE) {
            activeFbo = res.rttFbos[cmd.renderTargetId - 1] ?? res.mainFbo;
          } else {
            activeFbo = res.mainFbo;
            this.hasActive3dFrame = true;
          }
          gl.bindFramebuffer?.(gl.FRAMEBUFFER, activeFbo);
          gl.disable?.(gl.SCISSOR_TEST);
          let clearMask = 0;
          if ((cmd.clearFlags & 1) !== 0) {
            const [r, g, b, a] = unpackRgba32ToFloat4(cmd.clearRgba);
            gl.clearColor(r, g, b, a);
            clearMask |= gl.COLOR_BUFFER_BIT;
          }
          if ((cmd.clearFlags & 2) !== 0) {
            gl.depthMask?.(true);
            gl.clearDepth?.(cmd.clearDepth);
            clearMask |= gl.DEPTH_BUFFER_BIT ?? 0x0100;
          }
          if (clearMask !== 0) {
            gl.clear(clearMask);
          }
          break;
        }
        case GpuCommandOpcode.EndPass: {
          gl.disable?.(gl.SCISSOR_TEST);
          break;
        }
        case GpuCommandOpcode.BindPipeline: {
          gl.useProgram(res.program);
          gl.bindVertexArray(res.vao);
          const aa =
            (cmd.flags & N64_PIPELINE_FLAG.VI_AA_DIVOT) !== 0 || this.calibration.viAaDivot === true
              ? 1
              : 0;
          const gm =
            (cmd.flags & N64_PIPELINE_FLAG.VI_GAMMA) !== 0 || this.calibration.viGamma === true
              ? 2
              : 0;
          this.n64ViMode = (aa | gm) >>> 0;
          break;
        }
        case GpuCommandOpcode.SetViewport: {
          const vx = Math.round(cmd.x * scale);
          const vw = Math.max(1, Math.round(cmd.width * scale));
          const vh = Math.max(1, Math.round(cmd.height * scale));
          const vy = res.targetHeight - Math.round(cmd.y * scale) - vh;
          gl.viewport(vx, vy, vw, vh);
          gl.depthRange?.(cmd.minDepth, cmd.maxDepth);
          break;
        }
        case GpuCommandOpcode.SetScissor: {
          gl.enable?.(gl.SCISSOR_TEST);
          const sx = cmd.x * scale;
          const sw = cmd.width * scale;
          const sh = cmd.height * scale;
          const sy = res.targetHeight - cmd.y * scale - sh;
          gl.scissor?.(sx, sy, sw, sh);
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
            const tex = gl.createTexture();
            if (tex) {
              gl.bindTexture(gl.TEXTURE_2D, tex);
              const wrapS =
                (cmd.texFlags & N64_TEX_FLAG.CLAMP_S) !== 0
                  ? gl.CLAMP_TO_EDGE
                  : (cmd.texFlags & N64_TEX_FLAG.MIRROR_S) !== 0
                    ? (gl.MIRRORED_REPEAT ?? gl.REPEAT)
                    : gl.REPEAT;
              const wrapT =
                (cmd.texFlags & N64_TEX_FLAG.CLAMP_T) !== 0
                  ? gl.CLAMP_TO_EDGE
                  : (cmd.texFlags & N64_TEX_FLAG.MIRROR_T) !== 0
                    ? (gl.MIRRORED_REPEAT ?? gl.REPEAT)
                    : gl.REPEAT;
              const filter =
                (cmd.texFlags & N64_TEX_FLAG.BILINEAR) !== 0 ? gl.LINEAR : gl.NEAREST;
              gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, wrapS);
              gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, wrapT);
              gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, filter);
              gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, filter);
              gl.pixelStorei(gl.UNPACK_ALIGNMENT, 4);
              gl.texImage2D(
                gl.TEXTURE_2D,
                0,
                gl.RGBA8,
                tw,
                th,
                0,
                gl.RGBA,
                gl.UNSIGNED_BYTE,
                cmd.data,
              );
              this.n64Tex3dCache.set(cmd.contentHash, {
                width: tw,
                height: th,
                texFlags: cmd.texFlags,
                texture: tex,
              });
            }
          }
          break;
        }
        case GpuCommandOpcode.BindTexture: {
          const entry = this.n64Tex3dCache.get(cmd.contentHash);
          activeTex = entry ? entry.texture : res.defaultWhiteTex;
          gl.activeTexture(gl.TEXTURE0);
          gl.bindTexture(gl.TEXTURE_2D, activeTex);
          break;
        }
        case GpuCommandOpcode.SetUniforms: {
          // WebGL2 fallback intentionally ignores Compute LLE slots 4 ("RDP1") and 5 (TMEM)
          if (cmd.slot === N64_RDP_LLE_SLOT || cmd.slot === N64_RDP_TMEM_SLOT) {
            break;
          }
          if (cmd.slot === 0 && cmd.data.byteLength >= N64_RDP_UNIFORM_SLOT0_BYTES) {
            this.n64Slot0Scratch.set(cmd.data.subarray(0, N64_RDP_UNIFORM_SLOT0_BYTES));
            gl.bindBuffer?.(gl.UNIFORM_BUFFER, res.uboSlot0);
            gl.bufferSubData?.(gl.UNIFORM_BUFFER, 0, this.n64Slot0Scratch);
          }
          break;
        }
        case GpuCommandOpcode.UploadVertices: {
          gl.bindBuffer?.(gl.ARRAY_BUFFER, res.vbo);
          gl.bufferData?.(gl.ARRAY_BUFFER, cmd.data, gl.DYNAMIC_DRAW);
          break;
        }
        case GpuCommandOpcode.UploadIndices: {
          activeIndexType =
            cmd.indexFormat === GpuIndexFormat.Uint32 ? gl.UNSIGNED_INT : gl.UNSIGNED_SHORT;
          activeIndexBytes = cmd.indexFormat === GpuIndexFormat.Uint32 ? 4 : 2;
          gl.bindBuffer?.(gl.ELEMENT_ARRAY_BUFFER, res.ibo);
          gl.bufferData?.(gl.ELEMENT_ARRAY_BUFFER, cmd.data, gl.DYNAMIC_DRAW);
          break;
        }
        case GpuCommandOpcode.DrawArrays: {
          gl.drawArrays(resolveGlTopology(cmd.topology), cmd.firstVertex, cmd.vertexCount);
          drawCalls++;
          trianglesSubmitted += countSubmittedTriangles(cmd.topology, cmd.vertexCount);
          break;
        }
        case GpuCommandOpcode.DrawIndexed: {
          gl.drawElements?.(
            resolveGlTopology(cmd.topology),
            cmd.indexCount,
            activeIndexType,
            cmd.firstIndex * activeIndexBytes,
          );
          drawCalls++;
          trianglesSubmitted += countSubmittedTriangles(cmd.topology, cmd.indexCount);
          break;
        }
        case GpuCommandOpcode.BindVirtualRtt: {
          const rttIdx = resolveN64RttSlotIndex(cmd.rttId);
          rttBinds++;
          activeTex = res.rttTextures[rttIdx] ?? res.defaultWhiteTex;
          gl.activeTexture(gl.TEXTURE0);
          gl.bindTexture(gl.TEXTURE_2D, activeTex);
          break;
        }
        case GpuCommandOpcode.CaptureVirtualRtt: {
          const rttIdx = resolveN64RttSlotIndex(cmd.rttId);
          rttCaptures++;
          const srcFbo =
            activeRenderTargetId >= 1 && activeRenderTargetId <= N64_VIRTUAL_RTT_POOL_SIZE
              ? (res.rttFbos[activeRenderTargetId - 1] ?? res.mainFbo)
              : res.mainFbo;
          const dstFbo = res.rttFbos[rttIdx];
          if (dstFbo) {
            if (srcFbo !== dstFbo) {
              gl.bindFramebuffer?.(gl.READ_FRAMEBUFFER, srcFbo);
              gl.bindFramebuffer?.(gl.DRAW_FRAMEBUFFER, dstFbo);
              gl.blitFramebuffer?.(
                0,
                0,
                res.targetWidth,
                res.targetHeight,
                0,
                0,
                res.targetWidth,
                res.targetHeight,
                gl.COLOR_BUFFER_BIT,
                gl.NEAREST,
              );
              gl.bindFramebuffer?.(gl.FRAMEBUFFER, activeFbo);
            }
            if ((cmd.flags & CAPTURE_RTT_FLAG.ASYNC_CPU_READBACK) !== 0) {
              const targetW = res.targetWidth;
              const targetH = res.targetHeight;
              this.rttReadback.scheduleReadback(
                cmd.rttId,
                frameIndex,
                scale,
                targetW,
                targetH,
                async () => {
                  if (typeof gl.readPixels !== "function") return null;
                  const buf = new Uint8Array(targetW * targetH * 4);
                  gl.bindFramebuffer?.(gl.READ_FRAMEBUFFER, dstFbo);
                  gl.readPixels(0, 0, targetW, targetH, gl.RGBA, gl.UNSIGNED_BYTE, buf);
                  gl.bindFramebuffer?.(gl.READ_FRAMEBUFFER, null);
                  return buf;
                },
              );
            }
          }
          break;
        }
        default:
          break;
      }
    }

    gl.bindFramebuffer?.(gl.FRAMEBUFFER, null);
    gl.disable?.(gl.SCISSOR_TEST);
    gl.disable?.(gl.DEPTH_TEST);
    gl.disable?.(gl.BLEND);

    const metrics: Gpu3dExecutionMetrics = {
      backend: "webgl2",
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
  ): N64Gl3dResources {
    const targetWidth = baseWidth * scale;
    const targetHeight = baseHeight * scale;

    if (
      this.n64Gl3d &&
      this.n64Gl3d.scale === scale &&
      this.n64Gl3d.baseWidth === baseWidth &&
      this.n64Gl3d.baseHeight === baseHeight
    ) {
      return this.n64Gl3d;
    }

    if (this.n64Gl3d) {
      this.resizeN64RdpTargets(this.n64Gl3d, scale, baseWidth, baseHeight, targetWidth, targetHeight);
      return this.n64Gl3d;
    }

    const gl = this.gl;
    const compiled = this.compileProgram(
      buildN64RdpGlslVertexSource(),
      buildN64RdpGlslFragmentSource(),
    );
    if (!compiled.ok || !compiled.program) {
      throw new Error(`SHADER_N64_RDP GLSL compile failed: ${compiled.error ?? "unknown"}`);
    }
    const program = compiled.program.program;

    const compiledComposite = this.compileProgram(
      PRESENT_2D_GLSL_VERT,
      N64_RDP_COMPOSITE_GLSL_FRAG,
    );
    if (!compiledComposite.ok || !compiledComposite.program) {
      gl.deleteProgram(program);
      throw new Error(
        `SHADER_N64_RDP composite GLSL compile failed: ${compiledComposite.error ?? "unknown"}`,
      );
    }

    const block0Idx = gl.getUniformBlockIndex?.(program, "N64RdpUniformSlot0");
    if (block0Idx !== undefined && block0Idx !== 0xffffffff) {
      gl.uniformBlockBinding?.(program, block0Idx, 0);
    }

    const vao = gl.createVertexArray();
    const vbo = gl.createBuffer?.();
    const ibo = gl.createBuffer?.();
    const uboSlot0 = gl.createBuffer?.();
    const defaultWhiteTex = gl.createTexture();
    const mainFbo = gl.createFramebuffer?.();
    const colorTex = gl.createTexture();
    const depthRb = gl.createRenderbuffer?.();

    if (
      !vao ||
      !vbo ||
      !ibo ||
      !uboSlot0 ||
      !defaultWhiteTex ||
      !mainFbo ||
      !colorTex ||
      !depthRb
    ) {
      throw new Error("Failed to allocate WebGL2 SHADER_N64_RDP resources");
    }

    // Configure locked 48-byte HLE vertex layout on VAO
    gl.bindVertexArray(vao);
    gl.bindBuffer?.(gl.ARRAY_BUFFER, vbo);
    gl.bindBuffer?.(gl.ELEMENT_ARRAY_BUFFER, ibo);
    gl.enableVertexAttribArray?.(0);
    gl.vertexAttribPointer?.(0, 4, gl.FLOAT, false, N64_RDP_VERTEX_STRIDE_BYTES, 0);
    gl.enableVertexAttribArray?.(1);
    gl.vertexAttribPointer?.(1, 4, gl.FLOAT, false, N64_RDP_VERTEX_STRIDE_BYTES, 16);
    gl.enableVertexAttribArray?.(2);
    gl.vertexAttribPointer?.(2, 2, gl.FLOAT, false, N64_RDP_VERTEX_STRIDE_BYTES, 32);
    gl.enableVertexAttribArray?.(3);
    gl.vertexAttribPointer?.(3, 2, gl.FLOAT, false, N64_RDP_VERTEX_STRIDE_BYTES, 40);
    gl.bindVertexArray(null);

    // Initialize Slot 0 (96 B) UBO
    gl.bindBuffer?.(gl.UNIFORM_BUFFER, uboSlot0);
    gl.bufferData?.(
      gl.UNIFORM_BUFFER,
      packN64RdpUniformSlot0(
        createDefaultN64RdpSlot0(scale, baseWidth, baseHeight),
        this.n64Slot0Scratch,
      ),
      gl.DYNAMIC_DRAW,
    );
    gl.bindBufferBase?.(gl.UNIFORM_BUFFER, 0, uboSlot0);

    // 1x1 white default texture
    this.configureTextureParams(defaultWhiteTex, gl.LINEAR);
    gl.texImage2D(
      gl.TEXTURE_2D,
      0,
      gl.RGBA8,
      1,
      1,
      0,
      gl.RGBA,
      gl.UNSIGNED_BYTE,
      new Uint8Array([255, 255, 255, 255]),
    );

    const rttFbos: WebGLFramebuffer[] = [];
    const rttTextures: WebGLTexture[] = [];
    for (let i = 0; i < N64_VIRTUAL_RTT_POOL_SIZE; i++) {
      const fbo = gl.createFramebuffer?.();
      const tex = gl.createTexture();
      if (fbo && tex) {
        rttFbos.push(fbo);
        rttTextures.push(tex);
      }
    }

    const res: N64Gl3dResources = {
      program,
      uTex: gl.getUniformLocation(program, "u_tex"),
      compositeProg: compiledComposite.program,
      vao,
      vbo,
      ibo,
      uboSlot0,
      defaultWhiteTex,
      scale,
      baseWidth,
      baseHeight,
      targetWidth,
      targetHeight,
      mainFbo,
      colorTex,
      depthRb,
      rttFbos,
      rttTextures,
    };

    this.resizeN64RdpTargets(res, scale, baseWidth, baseHeight, targetWidth, targetHeight);
    this.n64Gl3d = res;
    return res;
  }

  private resizeN64RdpTargets(
    res: N64Gl3dResources,
    scale: 1 | 2 | 3 | 4,
    baseWidth: number,
    baseHeight: number,
    width: number,
    height: number,
  ): void {
    const gl = this.gl;
    res.scale = scale;
    res.baseWidth = baseWidth;
    res.baseHeight = baseHeight;
    res.targetWidth = width;
    res.targetHeight = height;

    this.configureTextureParams(res.colorTex, gl.LINEAR);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, width, height, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);

    gl.bindRenderbuffer?.(gl.RENDERBUFFER, res.depthRb);
    gl.renderbufferStorage?.(gl.RENDERBUFFER, gl.DEPTH_COMPONENT24, width, height);

    gl.bindFramebuffer?.(gl.FRAMEBUFFER, res.mainFbo);
    gl.framebufferTexture2D?.(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, res.colorTex, 0);
    gl.framebufferRenderbuffer?.(
      gl.FRAMEBUFFER,
      gl.DEPTH_ATTACHMENT,
      gl.RENDERBUFFER,
      res.depthRb,
    );

    for (let i = 0; i < res.rttTextures.length; i++) {
      const tex = res.rttTextures[i]!;
      const fbo = res.rttFbos[i]!;
      this.configureTextureParams(tex, gl.LINEAR);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, width, height, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);
      gl.bindFramebuffer?.(gl.FRAMEBUFFER, fbo);
      gl.framebufferTexture2D?.(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, tex, 0);
      gl.framebufferRenderbuffer?.(
        gl.FRAMEBUFFER,
        gl.DEPTH_ATTACHMENT,
        gl.RENDERBUFFER,
        res.depthRb,
      );
    }

    gl.bindFramebuffer?.(gl.FRAMEBUFFER, null);
  }

  private disposeN64RdpResources(): void {
    if (!this.n64Gl3d) return;
    const gl = this.gl;
    gl.deleteProgram(this.n64Gl3d.program);
    gl.deleteProgram(this.n64Gl3d.compositeProg.program);
    gl.deleteVertexArray(this.n64Gl3d.vao);
    gl.deleteBuffer?.(this.n64Gl3d.vbo);
    gl.deleteBuffer?.(this.n64Gl3d.ibo);
    gl.deleteBuffer?.(this.n64Gl3d.uboSlot0);
    gl.deleteTexture(this.n64Gl3d.defaultWhiteTex);
    gl.deleteTexture(this.n64Gl3d.colorTex);
    gl.deleteRenderbuffer?.(this.n64Gl3d.depthRb);
    gl.deleteFramebuffer?.(this.n64Gl3d.mainFbo);
    for (const tex of this.n64Gl3d.rttTextures) {
      gl.deleteTexture(tex);
    }
    for (const fbo of this.n64Gl3d.rttFbos) {
      gl.deleteFramebuffer?.(fbo);
    }
    this.n64Gl3d = null;
  }

  /**
   * Approximate WebGL2 fallback for `SHADER_DC_PVR2` (`ShaderPipelineId.DcPvr2 = 5`):
   * uses multi-pass alpha blending for translucent lists, approximate shadow-tint alpha blend
   * for modifier volumes, punch-through discard, 128-entry hardware fog table UBO, offset RGB,
   * `1x-4x` internal scaling, and 8 Virtual RTTs (`oitResolved: false`).
   */
  private executeDcPvr2Commands(
    cmdBytes: Uint8Array,
    scale: 1 | 2 | 3 | 4,
    frameIndex: number,
    t0: number,
  ): Gpu3dExecutionMetrics {
    const gl = this.gl;
    this.active3dPipeline = ShaderPipelineId.DcPvr2;
    const disp = detectDcDisplayDimensions(cmdBytes);
    const res = this.ensureDcPvr2Resources(scale, disp.width, disp.height);

    let commandCount = 0;
    let passCount = 0;
    let drawCalls = 0;
    let trianglesSubmitted = 0;
    let texturesUploaded = 0;
    let textureCacheHits = 0;
    let rttCaptures = 0;
    let rttBinds = 0;
    let modifierVolumesApplied = false;

    let activeTex: WebGLTexture = res.defaultWhiteTex;
    let activeIndexType: number = gl.UNSIGNED_SHORT;
    let activeIndexBytes = 2;
    let activeBaseVertex = 0;
    let lastUploadedIndices: Uint8Array | null = null;
    let iboHasShiftedIndices = false;
    let activeRenderTargetId = 0;
    let activeFbo: WebGLFramebuffer = res.mainFbo;
    let activePipelineFlags = new DataView(this.dcSlot0Scratch.buffer).getUint32(80, true) & 0xffff;

    const applyDcVertexBaseOffset = (baseVertex: number): void => {
      const clamped = Math.max(0, baseVertex | 0);
      if (clamped === activeBaseVertex) return;
      activeBaseVertex = clamped;
      const baseByteOffset = clamped * DC_PVR2_VERTEX_STRIDE_BYTES;
      gl.bindBuffer?.(gl.ARRAY_BUFFER, res.vbo);
      gl.vertexAttribPointer?.(0, 4, gl.FLOAT, false, DC_PVR2_VERTEX_STRIDE_BYTES, baseByteOffset + 0);
      gl.vertexAttribPointer?.(1, 4, gl.FLOAT, false, DC_PVR2_VERTEX_STRIDE_BYTES, baseByteOffset + 16);
      gl.vertexAttribPointer?.(2, 4, gl.FLOAT, false, DC_PVR2_VERTEX_STRIDE_BYTES, baseByteOffset + 32);
      gl.vertexAttribPointer?.(3, 4, gl.FLOAT, false, DC_PVR2_VERTEX_STRIDE_BYTES, baseByteOffset + 48);
    };

    const mapGlDepthFunc = (func: number): number => {
      switch (func & 7) {
        case DC_DEPTH_FUNC.NEVER:
          return gl.NEVER ?? 0x0200;
        case DC_DEPTH_FUNC.LESS:
          return gl.LESS ?? 0x0201;
        case DC_DEPTH_FUNC.EQUAL:
          return gl.EQUAL ?? 0x0202;
        case DC_DEPTH_FUNC.LEQUAL:
          return gl.LEQUAL ?? 0x0203;
        case DC_DEPTH_FUNC.GREATER:
          return gl.GREATER ?? 0x0204;
        case DC_DEPTH_FUNC.NOTEQUAL:
          return gl.NOTEQUAL ?? 0x0205;
        case DC_DEPTH_FUNC.GEQUAL:
          return gl.GEQUAL ?? 0x0206;
        case DC_DEPTH_FUNC.ALWAYS:
        default:
          return gl.ALWAYS ?? 0x0207;
      }
    };

    const mapGlBlendFactor = (mode: number, isSrc: boolean): number => {
      switch (mode & 7) {
        case DC_BLEND_FACTOR.ZERO:
          return gl.ZERO ?? 0;
        case DC_BLEND_FACTOR.ONE:
          return gl.ONE ?? 1;
        case DC_BLEND_FACTOR.OTHER_COLOR:
          return isSrc ? (gl.DST_COLOR ?? 0x0306) : (gl.SRC_COLOR ?? 0x0300);
        case DC_BLEND_FACTOR.INV_OTHER_COLOR:
          return isSrc ? (gl.ONE_MINUS_DST_COLOR ?? 0x0307) : (gl.ONE_MINUS_SRC_COLOR ?? 0x0301);
        case DC_BLEND_FACTOR.SRC_ALPHA:
          return gl.SRC_ALPHA ?? 0x0302;
        case DC_BLEND_FACTOR.INV_SRC_ALPHA:
          return gl.ONE_MINUS_SRC_ALPHA ?? 0x0303;
        case DC_BLEND_FACTOR.DST_ALPHA:
          return gl.DST_ALPHA ?? 0x0304;
        case DC_BLEND_FACTOR.INV_DST_ALPHA:
        default:
          return gl.ONE_MINUS_DST_ALPHA ?? 0x0305;
      }
    };

    const applyDcGlPipelineState = (flags: number): void => {
      const listType = flags & 7;
      const depthWrite = (flags & DC_PIPELINE_FLAG.DEPTH_WRITE) !== 0;
      const depthFunc = (flags >>> DC_PIPELINE_FLAG.DEPTH_FUNC_SHIFT) & 7;
      const cullBits = (flags >>> DC_PIPELINE_FLAG.CULL_MODE_SHIFT) & 3;
      const view = new DataView(this.dcSlot0Scratch.buffer);
      const srcMode = view.getUint32(32, true) & 7;
      const dstMode = view.getUint32(36, true) & 7;
      const isModVol = listType === DC_LIST_TYPE.OPAQUE_MV || listType === DC_LIST_TYPE.TRANSLUCENT_MV;
      const isTranslucent = listType === DC_LIST_TYPE.TRANSLUCENT;

      gl.enable?.(gl.DEPTH_TEST);
      gl.depthFunc?.(mapGlDepthFunc(depthFunc));
      gl.depthMask?.(!isModVol && !isTranslucent && depthWrite);

      if (cullBits === DC_CULL_MODE.CULL_CCW || cullBits === DC_CULL_MODE.CULL_CW) {
        gl.enable?.(gl.CULL_FACE);
        gl.frontFace?.(gl.CCW);
        gl.cullFace?.(cullBits === DC_CULL_MODE.CULL_CCW ? gl.FRONT : gl.BACK);
      } else {
        gl.disable?.(gl.CULL_FACE);
      }

      if (isModVol) {
        gl.enable?.(gl.BLEND);
        gl.blendEquationSeparate?.(gl.FUNC_ADD, gl.FUNC_ADD);
        gl.blendFunc?.(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
      } else if (isTranslucent) {
        gl.enable?.(gl.BLEND);
        gl.blendEquationSeparate?.(gl.FUNC_ADD, gl.FUNC_ADD);
        gl.blendFunc?.(mapGlBlendFactor(srcMode, true), mapGlBlendFactor(dstMode, false));
      } else {
        gl.disable?.(gl.BLEND);
      }
    };

    const resolveGlTopology = (topology: GpuPrimitiveTopology): number => {
      switch (topology) {
        case GpuPrimitiveTopology.PointList:
          return gl.POINTS ?? 0;
        case GpuPrimitiveTopology.LineList:
          return gl.LINES ?? 1;
        case GpuPrimitiveTopology.LineStrip:
          return gl.LINE_STRIP ?? 3;
        case GpuPrimitiveTopology.TriangleStrip:
          return gl.TRIANGLE_STRIP ?? 5;
        case GpuPrimitiveTopology.TriangleList:
        default:
          return gl.TRIANGLES;
      }
    };

    gl.bindFramebuffer?.(gl.FRAMEBUFFER, res.mainFbo);
    gl.useProgram(res.program);
    gl.bindVertexArray(res.vao);
    gl.bindBufferBase?.(gl.UNIFORM_BUFFER, 0, res.uboSlot0);
    gl.bindBufferBase?.(gl.UNIFORM_BUFFER, 1, res.uboSlot1);
    applyDcGlPipelineState(activePipelineFlags);
    gl.viewport(0, 0, res.targetWidth, res.targetHeight);
    gl.depthRange?.(0, 1);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, activeTex);
    if (res.uTex) gl.uniform1i(res.uTex, 0);

    for (const cmd of iterateGpuCommands(cmdBytes)) {
      commandCount++;
      switch (cmd.opcode) {
        case GpuCommandOpcode.BeginPass: {
          passCount++;
          activeRenderTargetId = cmd.renderTargetId;
          if (cmd.renderTargetId >= 1 && cmd.renderTargetId <= DC_VIRTUAL_RTT_POOL_SIZE) {
            activeFbo = res.rttFbos[cmd.renderTargetId - 1] ?? res.mainFbo;
          } else {
            activeFbo = res.mainFbo;
            this.hasActive3dFrame = true;
          }
          gl.bindFramebuffer?.(gl.FRAMEBUFFER, activeFbo);
          gl.disable?.(gl.SCISSOR_TEST);
          let clearMask = 0;
          if ((cmd.clearFlags & 1) !== 0) {
            const [r, g, b, a] = unpackRgba32ToFloat4(cmd.clearRgba);
            gl.clearColor(r, g, b, a);
            clearMask |= gl.COLOR_BUFFER_BIT;
          }
          if ((cmd.clearFlags & 2) !== 0) {
            gl.depthMask?.(true);
            gl.clearDepth?.(cmd.clearDepth);
            clearMask |= gl.DEPTH_BUFFER_BIT ?? 0x0100;
          }
          if (clearMask !== 0) {
            gl.clear(clearMask);
          }
          applyDcGlPipelineState(activePipelineFlags);
          break;
        }
        case GpuCommandOpcode.EndPass: {
          gl.disable?.(gl.SCISSOR_TEST);
          break;
        }
        case GpuCommandOpcode.BindPipeline: {
          gl.useProgram(res.program);
          gl.bindVertexArray(res.vao);
          activePipelineFlags = cmd.flags & 0xffff;
          const view = new DataView(this.dcSlot0Scratch.buffer);
          view.setUint32(80, activePipelineFlags >>> 0, true);
          view.setFloat32(76, scale, true);
          gl.bindBuffer?.(gl.UNIFORM_BUFFER, res.uboSlot0);
          gl.bufferSubData?.(gl.UNIFORM_BUFFER, 0, this.dcSlot0Scratch);
          applyDcGlPipelineState(activePipelineFlags);
          break;
        }
        case GpuCommandOpcode.SetViewport: {
          const vx = Math.round(cmd.x * scale);
          const vw = Math.max(1, Math.round(cmd.width * scale));
          const vh = Math.max(1, Math.round(cmd.height * scale));
          const vy = res.targetHeight - Math.round(cmd.y * scale) - vh;
          gl.viewport(vx, vy, vw, vh);
          gl.depthRange?.(cmd.minDepth, cmd.maxDepth);
          break;
        }
        case GpuCommandOpcode.SetScissor: {
          gl.enable?.(gl.SCISSOR_TEST);
          const sx = Math.round(cmd.x * scale);
          const sw = Math.round(cmd.width * scale);
          const sh = Math.round(cmd.height * scale);
          const sy = res.targetHeight - Math.round(cmd.y * scale) - sh;
          gl.scissor?.(sx, sy, sw, sh);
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
            const tex = gl.createTexture();
            if (tex) {
              gl.bindTexture(gl.TEXTURE_2D, tex);
              const wrapS =
                (cmd.texFlags & DC_TEX_FLAG.CLAMP_U) !== 0
                  ? gl.CLAMP_TO_EDGE
                  : (cmd.texFlags & DC_TEX_FLAG.FLIP_U) !== 0
                    ? (gl.MIRRORED_REPEAT ?? gl.REPEAT)
                    : gl.REPEAT;
              const wrapT =
                (cmd.texFlags & DC_TEX_FLAG.CLAMP_V) !== 0
                  ? gl.CLAMP_TO_EDGE
                  : (cmd.texFlags & DC_TEX_FLAG.FLIP_V) !== 0
                    ? (gl.MIRRORED_REPEAT ?? gl.REPEAT)
                    : gl.REPEAT;
              const filter =
                (cmd.texFlags & DC_TEX_FLAG.BILINEAR) !== 0 ? gl.LINEAR : gl.NEAREST;
              gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, wrapS);
              gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, wrapT);
              gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, filter);
              gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, filter);
              gl.pixelStorei(gl.UNPACK_ALIGNMENT, 4);
              gl.texImage2D(
                gl.TEXTURE_2D,
                0,
                gl.RGBA8,
                tw,
                th,
                0,
                gl.RGBA,
                gl.UNSIGNED_BYTE,
                cmd.data,
              );
              this.dcTex3dCache.set(cmd.contentHash, {
                width: tw,
                height: th,
                texFlags: cmd.texFlags,
                texture: tex,
              });
              gl.activeTexture(gl.TEXTURE0);
              gl.bindTexture(gl.TEXTURE_2D, activeTex);
            }
          }
          break;
        }
        case GpuCommandOpcode.BindTexture: {
          const entry = this.dcTex3dCache.get(cmd.contentHash);
          activeTex = entry ? entry.texture : res.defaultWhiteTex;
          gl.activeTexture(gl.TEXTURE0);
          gl.bindTexture(gl.TEXTURE_2D, activeTex);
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
            gl.bindBuffer?.(gl.UNIFORM_BUFFER, res.uboSlot0);
            gl.bufferSubData?.(gl.UNIFORM_BUFFER, 0, this.dcSlot0Scratch);
            applyDcGlPipelineState(activePipelineFlags);
          } else if (cmd.slot === 1 && cmd.data.byteLength >= DC_PVR2_UNIFORM_SLOT1_BYTES) {
            this.dcSlot1Scratch.set(cmd.data.subarray(0, DC_PVR2_UNIFORM_SLOT1_BYTES));
            gl.bindBuffer?.(gl.UNIFORM_BUFFER, res.uboSlot1);
            gl.bufferSubData?.(gl.UNIFORM_BUFFER, 0, this.dcSlot1Scratch);
          }
          break;
        }
        case GpuCommandOpcode.UploadVertices: {
          gl.bindBuffer?.(gl.ARRAY_BUFFER, res.vbo);
          gl.bufferData?.(gl.ARRAY_BUFFER, cmd.data, gl.DYNAMIC_DRAW);
          break;
        }
        case GpuCommandOpcode.UploadIndices: {
          activeIndexType =
            cmd.indexFormat === GpuIndexFormat.Uint32 ? gl.UNSIGNED_INT : gl.UNSIGNED_SHORT;
          activeIndexBytes = cmd.indexFormat === GpuIndexFormat.Uint32 ? 4 : 2;
          lastUploadedIndices = new Uint8Array(cmd.data);
          iboHasShiftedIndices = false;
          gl.bindBuffer?.(gl.ELEMENT_ARRAY_BUFFER, res.ibo);
          gl.bufferData?.(gl.ELEMENT_ARRAY_BUFFER, cmd.data, gl.DYNAMIC_DRAW);
          break;
        }
        case GpuCommandOpcode.DrawArrays: {
          const lt = activePipelineFlags & 7;
          const displayCtrl = new DataView(this.dcSlot0Scratch.buffer).getUint32(92, true);
          if (
            (lt === DC_LIST_TYPE.OPAQUE_MV || lt === DC_LIST_TYPE.TRANSLUCENT_MV) &&
            (displayCtrl & DC_DISPLAY_CTRL_FLAG.MODIFIER_VOLUMES) !== 0
          ) {
            modifierVolumesApplied = true;
          }
          applyDcVertexBaseOffset(0);
          applyDcGlPipelineState(activePipelineFlags);
          gl.drawArrays(resolveGlTopology(cmd.topology), cmd.firstVertex, cmd.vertexCount);
          drawCalls++;
          trianglesSubmitted += countSubmittedTriangles(cmd.topology, cmd.vertexCount);
          break;
        }
        case GpuCommandOpcode.DrawIndexed: {
          const lt = activePipelineFlags & 7;
          const displayCtrl = new DataView(this.dcSlot0Scratch.buffer).getUint32(92, true);
          if (
            (lt === DC_LIST_TYPE.OPAQUE_MV || lt === DC_LIST_TYPE.TRANSLUCENT_MV) &&
            (displayCtrl & DC_DISPLAY_CTRL_FLAG.MODIFIER_VOLUMES) !== 0
          ) {
            modifierVolumesApplied = true;
          }
          applyDcGlPipelineState(activePipelineFlags);
          if (cmd.baseVertex < 0 && lastUploadedIndices) {
            applyDcVertexBaseOffset(0);
            const srcView = new DataView(
              lastUploadedIndices.buffer,
              lastUploadedIndices.byteOffset,
              lastUploadedIndices.byteLength,
            );
            const count = cmd.indexCount;
            if (activeIndexBytes === 4) {
              const shifted = new Uint32Array(count);
              for (let i = 0; i < count; i++) {
                const byteOff = (cmd.firstIndex + i) * 4;
                const raw = byteOff + 4 <= lastUploadedIndices.byteLength ? srcView.getUint32(byteOff, true) : 0;
                shifted[i] = raw === 0xffffffff ? raw : Math.max(0, raw + cmd.baseVertex) >>> 0;
              }
              gl.bindBuffer?.(gl.ELEMENT_ARRAY_BUFFER, res.ibo);
              gl.bufferData?.(gl.ELEMENT_ARRAY_BUFFER, shifted, gl.DYNAMIC_DRAW);
            } else {
              const shifted = new Uint16Array(count);
              for (let i = 0; i < count; i++) {
                const byteOff = (cmd.firstIndex + i) * 2;
                const raw = byteOff + 2 <= lastUploadedIndices.byteLength ? srcView.getUint16(byteOff, true) : 0;
                shifted[i] = raw === 0xffff ? raw : Math.max(0, raw + cmd.baseVertex) & 0xffff;
              }
              gl.bindBuffer?.(gl.ELEMENT_ARRAY_BUFFER, res.ibo);
              gl.bufferData?.(gl.ELEMENT_ARRAY_BUFFER, shifted, gl.DYNAMIC_DRAW);
            }
            iboHasShiftedIndices = true;
            gl.drawElements?.(resolveGlTopology(cmd.topology), count, activeIndexType, 0);
          } else {
            if (iboHasShiftedIndices && lastUploadedIndices) {
              gl.bindBuffer?.(gl.ELEMENT_ARRAY_BUFFER, res.ibo);
              gl.bufferData?.(gl.ELEMENT_ARRAY_BUFFER, lastUploadedIndices, gl.DYNAMIC_DRAW);
              iboHasShiftedIndices = false;
            }
            applyDcVertexBaseOffset(cmd.baseVertex);
            gl.drawElements?.(
              resolveGlTopology(cmd.topology),
              cmd.indexCount,
              activeIndexType,
              cmd.firstIndex * activeIndexBytes,
            );
          }
          drawCalls++;
          trianglesSubmitted += countSubmittedTriangles(cmd.topology, cmd.indexCount);
          break;
        }
        case GpuCommandOpcode.BindVirtualRtt: {
          const rttIdx = resolveDcRttSlotIndex(cmd.rttId);
          rttBinds++;
          activeTex = res.rttTextures[rttIdx] ?? res.defaultWhiteTex;
          gl.activeTexture(gl.TEXTURE0);
          gl.bindTexture(gl.TEXTURE_2D, activeTex);
          break;
        }
        case GpuCommandOpcode.CaptureVirtualRtt: {
          const rttIdx = resolveDcRttSlotIndex(cmd.rttId);
          rttCaptures++;
          const srcFbo =
            activeRenderTargetId >= 1 && activeRenderTargetId <= DC_VIRTUAL_RTT_POOL_SIZE
              ? (res.rttFbos[activeRenderTargetId - 1] ?? res.mainFbo)
              : res.mainFbo;
          const dstFbo = res.rttFbos[rttIdx];
          if (dstFbo) {
            if (srcFbo !== dstFbo) {
              gl.bindFramebuffer?.(gl.READ_FRAMEBUFFER, srcFbo);
              gl.bindFramebuffer?.(gl.DRAW_FRAMEBUFFER, dstFbo);
              gl.blitFramebuffer?.(
                0,
                0,
                res.targetWidth,
                res.targetHeight,
                0,
                0,
                res.targetWidth,
                res.targetHeight,
                gl.COLOR_BUFFER_BIT,
                gl.NEAREST,
              );
              gl.bindFramebuffer?.(gl.FRAMEBUFFER, activeFbo);
            }
            if ((cmd.flags & CAPTURE_RTT_FLAG.ASYNC_CPU_READBACK) !== 0) {
              const targetW = res.targetWidth;
              const targetH = res.targetHeight;
              this.rttReadback.scheduleReadback(
                cmd.rttId,
                frameIndex,
                scale,
                targetW,
                targetH,
                async () => {
                  if (typeof gl.readPixels !== "function") return null;
                  const buf = new Uint8Array(targetW * targetH * 4);
                  gl.bindFramebuffer?.(gl.READ_FRAMEBUFFER, dstFbo);
                  gl.readPixels(0, 0, targetW, targetH, gl.RGBA, gl.UNSIGNED_BYTE, buf);
                  gl.bindFramebuffer?.(gl.READ_FRAMEBUFFER, null);
                  return buf;
                },
              );
            }
          }
          break;
        }
        default:
          break;
      }
    }

    applyDcVertexBaseOffset(0);
    if (iboHasShiftedIndices && lastUploadedIndices) {
      gl.bindBuffer?.(gl.ELEMENT_ARRAY_BUFFER, res.ibo);
      gl.bufferData?.(gl.ELEMENT_ARRAY_BUFFER, lastUploadedIndices, gl.DYNAMIC_DRAW);
      iboHasShiftedIndices = false;
    }

    gl.bindFramebuffer?.(gl.FRAMEBUFFER, null);
    gl.depthMask?.(true);
    gl.disable?.(gl.CULL_FACE);
    gl.disable?.(gl.SCISSOR_TEST);
    gl.disable?.(gl.DEPTH_TEST);
    gl.disable?.(gl.BLEND);

    const metrics: Gpu3dExecutionMetrics = {
      backend: "webgl2",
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
      oitResolved: false,
      modifierVolumesApplied,
    };
    this.last3dMetrics = metrics;
    return metrics;
  }

  private ensureDcPvr2Resources(
    scale: 1 | 2 | 3 | 4,
    baseWidth: number,
    baseHeight: number,
  ): DcGl3dResources {
    const targetWidth = baseWidth * scale;
    const targetHeight = baseHeight * scale;

    if (
      this.dcGl3d &&
      this.dcGl3d.scale === scale &&
      this.dcGl3d.baseWidth === baseWidth &&
      this.dcGl3d.baseHeight === baseHeight
    ) {
      return this.dcGl3d;
    }

    if (this.dcGl3d) {
      this.resizeDcPvr2Targets(this.dcGl3d, scale, baseWidth, baseHeight, targetWidth, targetHeight);
      return this.dcGl3d;
    }

    const gl = this.gl;
    const compiled = this.compileProgram(
      buildDcPvr2GlslVertexSource(),
      buildDcPvr2GlslFragmentSource(),
    );
    if (!compiled.ok || !compiled.program) {
      throw new Error(`SHADER_DC_PVR2 GLSL compile failed: ${compiled.error ?? "unknown"}`);
    }
    const program = compiled.program.program;

    const compiledComposite = this.compileProgram(
      PRESENT_2D_GLSL_VERT,
      DC_PVR2_COMPOSITE_GLSL_FRAG,
    );
    if (!compiledComposite.ok || !compiledComposite.program) {
      gl.deleteProgram(program);
      throw new Error(
        `SHADER_DC_PVR2 composite GLSL compile failed: ${compiledComposite.error ?? "unknown"}`,
      );
    }

    const block0Idx = gl.getUniformBlockIndex?.(program, "DcPvr2UniformSlot0");
    if (block0Idx !== undefined && block0Idx !== 0xffffffff) {
      gl.uniformBlockBinding?.(program, block0Idx, 0);
    }
    const block1Idx = gl.getUniformBlockIndex?.(program, "DcPvr2FogTable");
    if (block1Idx !== undefined && block1Idx !== 0xffffffff) {
      gl.uniformBlockBinding?.(program, block1Idx, 1);
    }

    const vao = gl.createVertexArray();
    const vbo = gl.createBuffer?.();
    const ibo = gl.createBuffer?.();
    const uboSlot0 = gl.createBuffer?.();
    const uboSlot1 = gl.createBuffer?.();
    const defaultWhiteTex = gl.createTexture();
    const mainFbo = gl.createFramebuffer?.();
    const colorTex = gl.createTexture();
    const depthRb = gl.createRenderbuffer?.();

    if (
      !vao ||
      !vbo ||
      !ibo ||
      !uboSlot0 ||
      !uboSlot1 ||
      !defaultWhiteTex ||
      !mainFbo ||
      !colorTex ||
      !depthRb
    ) {
      throw new Error("Failed to allocate WebGL2 SHADER_DC_PVR2 resources");
    }

    // Configure locked 64-byte DcPvr2Vertex layout on VAO (4 x vec4<f32>)
    gl.bindVertexArray(vao);
    gl.bindBuffer?.(gl.ARRAY_BUFFER, vbo);
    gl.bindBuffer?.(gl.ELEMENT_ARRAY_BUFFER, ibo);
    gl.enableVertexAttribArray?.(0);
    gl.vertexAttribPointer?.(0, 4, gl.FLOAT, false, DC_PVR2_VERTEX_STRIDE_BYTES, 0);
    gl.enableVertexAttribArray?.(1);
    gl.vertexAttribPointer?.(1, 4, gl.FLOAT, false, DC_PVR2_VERTEX_STRIDE_BYTES, 16);
    gl.enableVertexAttribArray?.(2);
    gl.vertexAttribPointer?.(2, 4, gl.FLOAT, false, DC_PVR2_VERTEX_STRIDE_BYTES, 32);
    gl.enableVertexAttribArray?.(3);
    gl.vertexAttribPointer?.(3, 4, gl.FLOAT, false, DC_PVR2_VERTEX_STRIDE_BYTES, 48);
    gl.bindVertexArray(null);

    // Initialize Slot 0 (96 B) & Slot 1 (512 B fog table) UBOs
    gl.bindBuffer?.(gl.UNIFORM_BUFFER, uboSlot0);
    gl.bufferData?.(
      gl.UNIFORM_BUFFER,
      packDcPvr2UniformSlot0(
        createDefaultDcPvr2Slot0(scale, baseWidth, baseHeight),
        this.dcSlot0Scratch,
      ),
      gl.DYNAMIC_DRAW,
    );
    gl.bindBufferBase?.(gl.UNIFORM_BUFFER, 0, uboSlot0);

    gl.bindBuffer?.(gl.UNIFORM_BUFFER, uboSlot1);
    gl.bufferData?.(
      gl.UNIFORM_BUFFER,
      packDcPvr2FogTable(createDefaultDcPvr2FogTable(), this.dcSlot1Scratch),
      gl.DYNAMIC_DRAW,
    );
    gl.bindBufferBase?.(gl.UNIFORM_BUFFER, 1, uboSlot1);

    // 1x1 white default texture
    this.configureTextureParams(defaultWhiteTex, gl.LINEAR);
    gl.texImage2D(
      gl.TEXTURE_2D,
      0,
      gl.RGBA8,
      1,
      1,
      0,
      gl.RGBA,
      gl.UNSIGNED_BYTE,
      new Uint8Array([255, 255, 255, 255]),
    );

    const rttFbos: WebGLFramebuffer[] = [];
    const rttTextures: WebGLTexture[] = [];
    for (let i = 0; i < DC_VIRTUAL_RTT_POOL_SIZE; i++) {
      const fbo = gl.createFramebuffer?.();
      const tex = gl.createTexture();
      if (fbo && tex) {
        rttFbos.push(fbo);
        rttTextures.push(tex);
      }
    }

    const res: DcGl3dResources = {
      program,
      uTex: gl.getUniformLocation(program, "u_tex"),
      compositeProg: compiledComposite.program,
      vao,
      vbo,
      ibo,
      uboSlot0,
      uboSlot1,
      defaultWhiteTex,
      scale,
      baseWidth,
      baseHeight,
      targetWidth,
      targetHeight,
      mainFbo,
      colorTex,
      depthRb,
      rttFbos,
      rttTextures,
    };

    this.resizeDcPvr2Targets(res, scale, baseWidth, baseHeight, targetWidth, targetHeight);
    this.dcGl3d = res;
    return res;
  }

  private resizeDcPvr2Targets(
    res: DcGl3dResources,
    scale: 1 | 2 | 3 | 4,
    baseWidth: number,
    baseHeight: number,
    width: number,
    height: number,
  ): void {
    const gl = this.gl;
    res.scale = scale;
    res.baseWidth = baseWidth;
    res.baseHeight = baseHeight;
    res.targetWidth = width;
    res.targetHeight = height;

    this.configureTextureParams(res.colorTex, gl.LINEAR);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, width, height, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);

    gl.bindRenderbuffer?.(gl.RENDERBUFFER, res.depthRb);
    gl.renderbufferStorage?.(gl.RENDERBUFFER, gl.DEPTH_COMPONENT24, width, height);

    gl.bindFramebuffer?.(gl.FRAMEBUFFER, res.mainFbo);
    gl.framebufferTexture2D?.(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, res.colorTex, 0);
    gl.framebufferRenderbuffer?.(
      gl.FRAMEBUFFER,
      gl.DEPTH_ATTACHMENT,
      gl.RENDERBUFFER,
      res.depthRb,
    );

    for (let i = 0; i < res.rttTextures.length; i++) {
      const tex = res.rttTextures[i]!;
      const fbo = res.rttFbos[i]!;
      this.configureTextureParams(tex, gl.LINEAR);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, width, height, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);
      gl.bindFramebuffer?.(gl.FRAMEBUFFER, fbo);
      gl.framebufferTexture2D?.(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, tex, 0);
      gl.framebufferRenderbuffer?.(
        gl.FRAMEBUFFER,
        gl.DEPTH_ATTACHMENT,
        gl.RENDERBUFFER,
        res.depthRb,
      );
    }

    gl.bindFramebuffer?.(gl.FRAMEBUFFER, null);
  }

  private disposeDcPvr2Resources(): void {
    if (!this.dcGl3d) return;
    const gl = this.gl;
    gl.deleteProgram(this.dcGl3d.program);
    gl.deleteProgram(this.dcGl3d.compositeProg.program);
    gl.deleteVertexArray(this.dcGl3d.vao);
    gl.deleteBuffer?.(this.dcGl3d.vbo);
    gl.deleteBuffer?.(this.dcGl3d.ibo);
    gl.deleteBuffer?.(this.dcGl3d.uboSlot0);
    gl.deleteBuffer?.(this.dcGl3d.uboSlot1);
    gl.deleteTexture(this.dcGl3d.defaultWhiteTex);
    gl.deleteTexture(this.dcGl3d.colorTex);
    gl.deleteRenderbuffer?.(this.dcGl3d.depthRb);
    gl.deleteFramebuffer?.(this.dcGl3d.mainFbo);
    for (const tex of this.dcGl3d.rttTextures) {
      gl.deleteTexture(tex);
    }
    for (const fbo of this.dcGl3d.rttFbos) {
      gl.deleteFramebuffer?.(fbo);
    }
    this.dcGl3d = null;
  }

  /**
   * Full WebGL2 parity execution for `SHADER_SATURN_VDP1` (`ShaderPipelineId.SaturnVdp1 = 6`):
   * - Locked 48-byte vertex VAO (`a_pos`, `a_uv_tex`, `a_gouraud_color`) & 64-byte Slot-0 UBO
   * - Distorted-quad projective UV recovery, clipping windows, checkerboard mesh dither vs smooth
   *   50% alpha blend, half-luminance, half-transparent, Gouraud shading, shadow sprites, VDP2
   *   color offset, all 5 blend modes, `1x-4x` scaling, and Virtual RTT `rt=1 -> rt=0`.
   */
  private executeSaturnVdp1Commands(
    cmdBytes: Uint8Array,
    scale: 1 | 2 | 3 | 4,
    frameIndex: number,
    t0: number,
  ): Gpu3dExecutionMetrics {
    const gl = this.gl;
    this.active3dPipeline = ShaderPipelineId.SaturnVdp1;
    const disp = detectSaturnDisplayDimensions(cmdBytes);
    const res = this.ensureSaturnVdp1Resources(scale, disp.width, disp.height);

    let commandCount = 0;
    let passCount = 0;
    let drawCalls = 0;
    let trianglesSubmitted = 0;
    let texturesUploaded = 0;
    let textureCacheHits = 0;
    let rttCaptures = 0;
    let rttBinds = 0;

    let activeTex: WebGLTexture = res.defaultWhiteTex;
    let activeIndexType: number = gl.UNSIGNED_SHORT;
    let activeIndexBytes = 2;
    let activeBaseVertex = 0;
    let lastUploadedIndices: Uint8Array | null = null;
    let iboHasShiftedIndices = false;
    let activeRenderTargetId = 0;
    let activeFbo: WebGLFramebuffer = res.mainFbo;
    let activeBlendMode = new DataView(this.saturnSlot0Scratch.buffer).getUint32(52, true);
    let activeUniformFlags = new DataView(this.saturnSlot0Scratch.buffer).getUint32(56, true);
    let activeMeshSmooth =
      new DataView(this.saturnSlot0Scratch.buffer).getFloat32(12, true) >= 0.5;

    const applySaturnVertexBaseOffset = (baseVertex: number): void => {
      const clamped = Math.max(0, baseVertex | 0);
      if (clamped === activeBaseVertex) return;
      activeBaseVertex = clamped;
      const baseByteOffset = clamped * SATURN_VDP1_VERTEX_STRIDE_BYTES;
      gl.bindBuffer?.(gl.ARRAY_BUFFER, res.vbo);
      gl.vertexAttribPointer?.(0, 4, gl.FLOAT, false, SATURN_VDP1_VERTEX_STRIDE_BYTES, baseByteOffset + 0);
      gl.vertexAttribPointer?.(1, 4, gl.FLOAT, false, SATURN_VDP1_VERTEX_STRIDE_BYTES, baseByteOffset + 16);
      gl.vertexAttribPointer?.(2, 4, gl.FLOAT, false, SATURN_VDP1_VERTEX_STRIDE_BYTES, baseByteOffset + 32);
    };

    const applySaturnGlBlendState = (): void => {
      gl.disable?.(gl.DEPTH_TEST);
      gl.depthMask?.(false);
      gl.disable?.(gl.CULL_FACE);

      const effectiveMode =
        activeBlendMode === SATURN_BLEND_MODE.OPAQUE &&
        (activeMeshSmooth || (activeUniformFlags & SATURN_UNIFORM_FLAG.VDP1_MESH_SMOOTH) !== 0)
          ? SATURN_BLEND_MODE.HALF_TRANS
          : activeBlendMode;

      if (effectiveMode === SATURN_BLEND_MODE.ADDITIVE) {
        gl.enable?.(gl.BLEND);
        gl.blendEquationSeparate?.(gl.FUNC_ADD, gl.FUNC_ADD);
        gl.blendFuncSeparate?.(
          gl.SRC_ALPHA,
          gl.ONE,
          gl.ONE,
          gl.ONE_MINUS_SRC_ALPHA,
        );
      } else if (effectiveMode === SATURN_BLEND_MODE.SHADOW) {
        gl.enable?.(gl.BLEND);
        gl.blendEquationSeparate?.(gl.FUNC_ADD, gl.FUNC_ADD);
        gl.blendFuncSeparate?.(
          gl.ZERO,
          gl.ONE_MINUS_SRC_ALPHA,
          gl.ZERO,
          gl.ONE,
        );
      } else if (
        effectiveMode === SATURN_BLEND_MODE.HALF_TRANS ||
        effectiveMode === SATURN_BLEND_MODE.RATIO_ALPHA
      ) {
        gl.enable?.(gl.BLEND);
        gl.blendEquationSeparate?.(gl.FUNC_ADD, gl.FUNC_ADD);
        gl.blendFuncSeparate?.(
          gl.SRC_ALPHA,
          gl.ONE_MINUS_SRC_ALPHA,
          gl.ONE,
          gl.ONE_MINUS_SRC_ALPHA,
        );
      } else {
        gl.disable?.(gl.BLEND);
      }
    };

    const resolveGlTopology = (topology: GpuPrimitiveTopology): number => {
      switch (topology) {
        case GpuPrimitiveTopology.PointList:
          return gl.POINTS ?? 0;
        case GpuPrimitiveTopology.LineList:
          return gl.LINES ?? 1;
        case GpuPrimitiveTopology.LineStrip:
          return gl.LINE_STRIP ?? 3;
        case GpuPrimitiveTopology.TriangleStrip:
          return gl.TRIANGLE_STRIP ?? 5;
        case GpuPrimitiveTopology.TriangleList:
        default:
          return gl.TRIANGLES;
      }
    };

    gl.bindFramebuffer?.(gl.FRAMEBUFFER, res.mainFbo);
    gl.useProgram(res.program);
    gl.bindVertexArray(res.vao);
    gl.bindBufferBase?.(gl.UNIFORM_BUFFER, 0, res.uboSlot0);
    applySaturnGlBlendState();
    gl.viewport(0, 0, res.targetWidth, res.targetHeight);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, activeTex);
    if (res.uTex) gl.uniform1i(res.uTex, 0);

    for (const cmd of iterateGpuCommands(cmdBytes)) {
      commandCount++;
      switch (cmd.opcode) {
        case GpuCommandOpcode.BeginPass: {
          passCount++;
          activeRenderTargetId = cmd.renderTargetId;
          if (cmd.renderTargetId >= 1 && cmd.renderTargetId <= SATURN_VIRTUAL_RTT_POOL_SIZE) {
            activeFbo = res.rttFbos[cmd.renderTargetId - 1] ?? res.mainFbo;
          } else {
            activeFbo = res.mainFbo;
            this.hasActive3dFrame = true;
          }
          gl.bindFramebuffer?.(gl.FRAMEBUFFER, activeFbo);
          gl.disable?.(gl.SCISSOR_TEST);
          let clearMask = 0;
          if ((cmd.clearFlags & 1) !== 0) {
            const [r, g, b, a] = unpackRgba32ToFloat4(cmd.clearRgba);
            gl.clearColor(r, g, b, a);
            clearMask |= gl.COLOR_BUFFER_BIT;
          }
          if ((cmd.clearFlags & 2) !== 0) {
            gl.depthMask?.(true);
            gl.clearDepth?.(cmd.clearDepth);
            clearMask |= gl.DEPTH_BUFFER_BIT ?? 0x0100;
          }
          if (clearMask !== 0) {
            gl.clear(clearMask);
          }
          applySaturnGlBlendState();
          break;
        }
        case GpuCommandOpcode.EndPass: {
          gl.disable?.(gl.SCISSOR_TEST);
          break;
        }
        case GpuCommandOpcode.BindPipeline: {
          gl.useProgram(res.program);
          gl.bindVertexArray(res.vao);
          const dec = unpackSaturnVdp1BindFlags(cmd.flags);
          activeBlendMode = dec.blendMode;
          activeUniformFlags = dec.uniformFlags;
          const view = new DataView(this.saturnSlot0Scratch.buffer);
          view.setFloat32(8, scale, true);
          view.setUint32(48, dec.passKind >>> 0, true);
          view.setUint32(52, dec.blendMode >>> 0, true);
          view.setUint32(56, dec.uniformFlags >>> 0, true);
          gl.bindBuffer?.(gl.UNIFORM_BUFFER, res.uboSlot0);
          gl.bufferSubData?.(gl.UNIFORM_BUFFER, 0, this.saturnSlot0Scratch);
          applySaturnGlBlendState();
          break;
        }
        case GpuCommandOpcode.SetViewport: {
          const vx = Math.round(cmd.x * scale);
          const vw = Math.max(1, Math.round(cmd.width * scale));
          const vh = Math.max(1, Math.round(cmd.height * scale));
          const vy = res.targetHeight - Math.round(cmd.y * scale) - vh;
          gl.viewport(vx, vy, vw, vh);
          gl.depthRange?.(cmd.minDepth, cmd.maxDepth);
          break;
        }
        case GpuCommandOpcode.SetScissor: {
          gl.enable?.(gl.SCISSOR_TEST);
          const sx = Math.round(cmd.x * scale);
          const sw = Math.round(cmd.width * scale);
          const sh = Math.round(cmd.height * scale);
          const sy = res.targetHeight - Math.round(cmd.y * scale) - sh;
          gl.scissor?.(sx, sy, sw, sh);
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
            const tex = gl.createTexture();
            if (tex) {
              gl.bindTexture(gl.TEXTURE_2D, tex);
              const filter = (cmd.texFlags & 1) !== 0 ? gl.LINEAR : gl.NEAREST;
              gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
              gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
              gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, filter);
              gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, filter);
              gl.pixelStorei(gl.UNPACK_ALIGNMENT, 4);
              gl.texImage2D(
                gl.TEXTURE_2D,
                0,
                gl.RGBA8,
                tw,
                th,
                0,
                gl.RGBA,
                gl.UNSIGNED_BYTE,
                cmd.data,
              );
              this.saturnTex3dCache.set(cmd.contentHash, {
                width: tw,
                height: th,
                texFlags: cmd.texFlags,
                texture: tex,
              });
              gl.activeTexture(gl.TEXTURE0);
              gl.bindTexture(gl.TEXTURE_2D, activeTex);
            }
          }
          break;
        }
        case GpuCommandOpcode.BindTexture: {
          const entry = this.saturnTex3dCache.get(cmd.contentHash);
          activeTex = entry ? entry.texture : res.defaultWhiteTex;
          gl.activeTexture(gl.TEXTURE0);
          gl.bindTexture(gl.TEXTURE_2D, activeTex);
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
            gl.bindBuffer?.(gl.UNIFORM_BUFFER, res.uboSlot0);
            gl.bufferSubData?.(gl.UNIFORM_BUFFER, 0, this.saturnSlot0Scratch);
            applySaturnGlBlendState();
          }
          break;
        }
        case GpuCommandOpcode.UploadVertices: {
          gl.bindBuffer?.(gl.ARRAY_BUFFER, res.vbo);
          gl.bufferData?.(gl.ARRAY_BUFFER, cmd.data, gl.DYNAMIC_DRAW);
          break;
        }
        case GpuCommandOpcode.UploadIndices: {
          activeIndexType =
            cmd.indexFormat === GpuIndexFormat.Uint32 ? gl.UNSIGNED_INT : gl.UNSIGNED_SHORT;
          activeIndexBytes = cmd.indexFormat === GpuIndexFormat.Uint32 ? 4 : 2;
          lastUploadedIndices = new Uint8Array(cmd.data);
          iboHasShiftedIndices = false;
          gl.bindBuffer?.(gl.ELEMENT_ARRAY_BUFFER, res.ibo);
          gl.bufferData?.(gl.ELEMENT_ARRAY_BUFFER, cmd.data, gl.DYNAMIC_DRAW);
          break;
        }
        case GpuCommandOpcode.DrawArrays: {
          applySaturnVertexBaseOffset(0);
          applySaturnGlBlendState();
          gl.drawArrays(resolveGlTopology(cmd.topology), cmd.firstVertex, cmd.vertexCount);
          drawCalls++;
          trianglesSubmitted += countSubmittedTriangles(cmd.topology, cmd.vertexCount);
          break;
        }
        case GpuCommandOpcode.DrawIndexed: {
          applySaturnGlBlendState();
          if (cmd.baseVertex < 0 && lastUploadedIndices) {
            applySaturnVertexBaseOffset(0);
            const srcView = new DataView(
              lastUploadedIndices.buffer,
              lastUploadedIndices.byteOffset,
              lastUploadedIndices.byteLength,
            );
            const count = cmd.indexCount;
            if (activeIndexBytes === 4) {
              const shifted = new Uint32Array(count);
              for (let i = 0; i < count; i++) {
                const byteOff = (cmd.firstIndex + i) * 4;
                const raw = byteOff + 4 <= lastUploadedIndices.byteLength ? srcView.getUint32(byteOff, true) : 0;
                shifted[i] = raw === 0xffffffff ? raw : Math.max(0, raw + cmd.baseVertex) >>> 0;
              }
              gl.bindBuffer?.(gl.ELEMENT_ARRAY_BUFFER, res.ibo);
              gl.bufferData?.(gl.ELEMENT_ARRAY_BUFFER, shifted, gl.DYNAMIC_DRAW);
            } else {
              const shifted = new Uint16Array(count);
              for (let i = 0; i < count; i++) {
                const byteOff = (cmd.firstIndex + i) * 2;
                const raw = byteOff + 2 <= lastUploadedIndices.byteLength ? srcView.getUint16(byteOff, true) : 0;
                shifted[i] = raw === 0xffff ? raw : Math.max(0, raw + cmd.baseVertex) & 0xffff;
              }
              gl.bindBuffer?.(gl.ELEMENT_ARRAY_BUFFER, res.ibo);
              gl.bufferData?.(gl.ELEMENT_ARRAY_BUFFER, shifted, gl.DYNAMIC_DRAW);
            }
            iboHasShiftedIndices = true;
            gl.drawElements?.(resolveGlTopology(cmd.topology), count, activeIndexType, 0);
          } else {
            if (iboHasShiftedIndices && lastUploadedIndices) {
              gl.bindBuffer?.(gl.ELEMENT_ARRAY_BUFFER, res.ibo);
              gl.bufferData?.(gl.ELEMENT_ARRAY_BUFFER, lastUploadedIndices, gl.DYNAMIC_DRAW);
              iboHasShiftedIndices = false;
            }
            applySaturnVertexBaseOffset(cmd.baseVertex);
            gl.drawElements?.(
              resolveGlTopology(cmd.topology),
              cmd.indexCount,
              activeIndexType,
              cmd.firstIndex * activeIndexBytes,
            );
          }
          drawCalls++;
          trianglesSubmitted += countSubmittedTriangles(cmd.topology, cmd.indexCount);
          break;
        }
        case GpuCommandOpcode.BindVirtualRtt: {
          const rttIdx = resolveSaturnRttSlotIndex(cmd.rttId);
          rttBinds++;
          activeTex = res.rttTextures[rttIdx] ?? res.defaultWhiteTex;
          gl.activeTexture(gl.TEXTURE0);
          gl.bindTexture(gl.TEXTURE_2D, activeTex);
          break;
        }
        case GpuCommandOpcode.CaptureVirtualRtt: {
          const rttIdx = resolveSaturnRttSlotIndex(cmd.rttId);
          rttCaptures++;
          const srcFbo =
            activeRenderTargetId >= 1 && activeRenderTargetId <= SATURN_VIRTUAL_RTT_POOL_SIZE
              ? (res.rttFbos[activeRenderTargetId - 1] ?? res.mainFbo)
              : res.mainFbo;
          const dstFbo = res.rttFbos[rttIdx];
          if (dstFbo) {
            if (srcFbo !== dstFbo) {
              gl.bindFramebuffer?.(gl.READ_FRAMEBUFFER, srcFbo);
              gl.bindFramebuffer?.(gl.DRAW_FRAMEBUFFER, dstFbo);
              gl.blitFramebuffer?.(
                0,
                0,
                res.targetWidth,
                res.targetHeight,
                0,
                0,
                res.targetWidth,
                res.targetHeight,
                gl.COLOR_BUFFER_BIT,
                gl.NEAREST,
              );
              gl.bindFramebuffer?.(gl.FRAMEBUFFER, activeFbo);
            }
            if ((cmd.flags & CAPTURE_RTT_FLAG.ASYNC_CPU_READBACK) !== 0) {
              const targetW = res.targetWidth;
              const targetH = res.targetHeight;
              this.rttReadback.scheduleReadback(
                cmd.rttId,
                frameIndex,
                scale,
                targetW,
                targetH,
                async () => {
                  if (typeof gl.readPixels !== "function") return null;
                  const buf = new Uint8Array(targetW * targetH * 4);
                  gl.bindFramebuffer?.(gl.READ_FRAMEBUFFER, dstFbo);
                  gl.readPixels(0, 0, targetW, targetH, gl.RGBA, gl.UNSIGNED_BYTE, buf);
                  gl.bindFramebuffer?.(gl.READ_FRAMEBUFFER, null);
                  flipRgbaRowsVertically(buf, targetW, targetH);
                  return buf;
                },
              );
            }
          }
          break;
        }
        default:
          break;
      }
    }

    applySaturnVertexBaseOffset(0);
    if (iboHasShiftedIndices && lastUploadedIndices) {
      gl.bindBuffer?.(gl.ELEMENT_ARRAY_BUFFER, res.ibo);
      gl.bufferData?.(gl.ELEMENT_ARRAY_BUFFER, lastUploadedIndices, gl.DYNAMIC_DRAW);
      iboHasShiftedIndices = false;
    }

    gl.bindFramebuffer?.(gl.FRAMEBUFFER, null);
    gl.depthMask?.(true);
    gl.disable?.(gl.CULL_FACE);
    gl.disable?.(gl.SCISSOR_TEST);
    gl.disable?.(gl.DEPTH_TEST);
    gl.disable?.(gl.BLEND);

    const metrics: Gpu3dExecutionMetrics = {
      backend: "webgl2",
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

  private ensureSaturnVdp1Resources(
    scale: 1 | 2 | 3 | 4,
    baseWidth: number,
    baseHeight: number,
  ): SaturnGl3dResources {
    const targetWidth = baseWidth * scale;
    const targetHeight = baseHeight * scale;

    if (
      this.saturnGl3d &&
      this.saturnGl3d.scale === scale &&
      this.saturnGl3d.baseWidth === baseWidth &&
      this.saturnGl3d.baseHeight === baseHeight
    ) {
      return this.saturnGl3d;
    }

    if (this.saturnGl3d) {
      this.resizeSaturnVdp1Targets(
        this.saturnGl3d,
        scale,
        baseWidth,
        baseHeight,
        targetWidth,
        targetHeight,
      );
      return this.saturnGl3d;
    }

    const gl = this.gl;
    const compiled = this.compileProgram(
      buildSaturnVdp1GlslVertexSource(),
      buildSaturnVdp1GlslFragmentSource(),
    );
    if (!compiled.ok || !compiled.program) {
      throw new Error(`SHADER_SATURN_VDP1 GLSL compile failed: ${compiled.error ?? "unknown"}`);
    }
    const program = compiled.program.program;

    const compiledComposite = this.compileProgram(
      PRESENT_2D_GLSL_VERT,
      SATURN_VDP1_COMPOSITE_GLSL_FRAG,
    );
    if (!compiledComposite.ok || !compiledComposite.program) {
      gl.deleteProgram(program);
      throw new Error(
        `SHADER_SATURN_VDP1 composite GLSL compile failed: ${compiledComposite.error ?? "unknown"}`,
      );
    }

    const block0Idx = gl.getUniformBlockIndex?.(program, "SaturnVdp1UniformSlot0");
    if (block0Idx !== undefined && block0Idx !== 0xffffffff) {
      gl.uniformBlockBinding?.(program, block0Idx, 0);
    }

    const vao = gl.createVertexArray();
    const vbo = gl.createBuffer?.();
    const ibo = gl.createBuffer?.();
    const uboSlot0 = gl.createBuffer?.();
    const defaultWhiteTex = gl.createTexture();
    const mainFbo = gl.createFramebuffer?.();
    const colorTex = gl.createTexture();
    const depthRb = gl.createRenderbuffer?.();

    if (
      !vao ||
      !vbo ||
      !ibo ||
      !uboSlot0 ||
      !defaultWhiteTex ||
      !mainFbo ||
      !colorTex ||
      !depthRb
    ) {
      throw new Error("Failed to allocate WebGL2 SHADER_SATURN_VDP1 resources");
    }

    // Configure locked 48-byte SaturnVdp1Vertex layout on VAO (3 x vec4<f32>)
    gl.bindVertexArray(vao);
    gl.bindBuffer?.(gl.ARRAY_BUFFER, vbo);
    gl.bindBuffer?.(gl.ELEMENT_ARRAY_BUFFER, ibo);
    gl.enableVertexAttribArray?.(0);
    gl.vertexAttribPointer?.(0, 4, gl.FLOAT, false, SATURN_VDP1_VERTEX_STRIDE_BYTES, 0);
    gl.enableVertexAttribArray?.(1);
    gl.vertexAttribPointer?.(1, 4, gl.FLOAT, false, SATURN_VDP1_VERTEX_STRIDE_BYTES, 16);
    gl.enableVertexAttribArray?.(2);
    gl.vertexAttribPointer?.(2, 4, gl.FLOAT, false, SATURN_VDP1_VERTEX_STRIDE_BYTES, 32);
    gl.bindVertexArray(null);

    // Initialize Slot 0 (64 B) UBO
    gl.bindBuffer?.(gl.UNIFORM_BUFFER, uboSlot0);
    gl.bufferData?.(
      gl.UNIFORM_BUFFER,
      packSaturnVdp1UniformSlot0(
        createDefaultSaturnVdp1Slot0(scale, baseWidth, baseHeight),
        this.saturnSlot0Scratch,
      ),
      gl.DYNAMIC_DRAW,
    );
    gl.bindBufferBase?.(gl.UNIFORM_BUFFER, 0, uboSlot0);

    // 1x1 white default texture
    this.configureTextureParams(defaultWhiteTex, gl.NEAREST);
    gl.texImage2D(
      gl.TEXTURE_2D,
      0,
      gl.RGBA8,
      1,
      1,
      0,
      gl.RGBA,
      gl.UNSIGNED_BYTE,
      new Uint8Array([255, 255, 255, 255]),
    );

    const rttFbos: WebGLFramebuffer[] = [];
    const rttTextures: WebGLTexture[] = [];
    for (let i = 0; i < SATURN_VIRTUAL_RTT_POOL_SIZE; i++) {
      const fbo = gl.createFramebuffer?.();
      const tex = gl.createTexture();
      if (fbo && tex) {
        rttFbos.push(fbo);
        rttTextures.push(tex);
      }
    }

    const res: SaturnGl3dResources = {
      program,
      uTex: gl.getUniformLocation(program, "u_tex"),
      compositeProg: compiledComposite.program,
      vao,
      vbo,
      ibo,
      uboSlot0,
      defaultWhiteTex,
      scale,
      baseWidth,
      baseHeight,
      targetWidth,
      targetHeight,
      mainFbo,
      colorTex,
      depthRb,
      rttFbos,
      rttTextures,
    };

    this.resizeSaturnVdp1Targets(res, scale, baseWidth, baseHeight, targetWidth, targetHeight);
    this.saturnGl3d = res;
    return res;
  }

  private resizeSaturnVdp1Targets(
    res: SaturnGl3dResources,
    scale: 1 | 2 | 3 | 4,
    baseWidth: number,
    baseHeight: number,
    width: number,
    height: number,
  ): void {
    const gl = this.gl;
    res.scale = scale;
    res.baseWidth = baseWidth;
    res.baseHeight = baseHeight;
    res.targetWidth = width;
    res.targetHeight = height;

    this.configureTextureParams(res.colorTex, gl.NEAREST);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, width, height, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);

    gl.bindRenderbuffer?.(gl.RENDERBUFFER, res.depthRb);
    gl.renderbufferStorage?.(gl.RENDERBUFFER, gl.DEPTH_COMPONENT24, width, height);

    gl.bindFramebuffer?.(gl.FRAMEBUFFER, res.mainFbo);
    gl.framebufferTexture2D?.(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, res.colorTex, 0);
    gl.framebufferRenderbuffer?.(
      gl.FRAMEBUFFER,
      gl.DEPTH_ATTACHMENT,
      gl.RENDERBUFFER,
      res.depthRb,
    );

    for (let i = 0; i < res.rttTextures.length; i++) {
      const tex = res.rttTextures[i]!;
      const fbo = res.rttFbos[i]!;
      this.configureTextureParams(tex, gl.NEAREST);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, width, height, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);
      gl.bindFramebuffer?.(gl.FRAMEBUFFER, fbo);
      gl.framebufferTexture2D?.(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, tex, 0);
      gl.framebufferRenderbuffer?.(
        gl.FRAMEBUFFER,
        gl.DEPTH_ATTACHMENT,
        gl.RENDERBUFFER,
        res.depthRb,
      );
    }

    gl.bindFramebuffer?.(gl.FRAMEBUFFER, null);
  }

  private disposeSaturnVdp1Resources(): void {
    if (!this.saturnGl3d) return;
    const gl = this.gl;
    gl.deleteProgram(this.saturnGl3d.program);
    gl.deleteProgram(this.saturnGl3d.compositeProg.program);
    gl.deleteVertexArray(this.saturnGl3d.vao);
    gl.deleteBuffer?.(this.saturnGl3d.vbo);
    gl.deleteBuffer?.(this.saturnGl3d.ibo);
    gl.deleteBuffer?.(this.saturnGl3d.uboSlot0);
    gl.deleteTexture(this.saturnGl3d.defaultWhiteTex);
    gl.deleteTexture(this.saturnGl3d.colorTex);
    gl.deleteRenderbuffer?.(this.saturnGl3d.depthRb);
    gl.deleteFramebuffer?.(this.saturnGl3d.mainFbo);
    for (const tex of this.saturnGl3d.rttTextures) {
      gl.deleteTexture(tex);
    }
    for (const fbo of this.saturnGl3d.rttFbos) {
      gl.deleteFramebuffer?.(fbo);
    }
    this.saturnGl3d = null;
  }

  private compileProgram(
    vertSrc: string,
    fragSrc: string,
  ): { ok: boolean; program?: ProgramUniforms; error?: string } {
    const gl = this.gl;
    const vs = gl.createShader(gl.VERTEX_SHADER);
    const fs = gl.createShader(gl.FRAGMENT_SHADER);
    if (!vs || !fs) {
      if (vs) gl.deleteShader(vs);
      if (fs) gl.deleteShader(fs);
      return { ok: false, error: "Could not allocate shader handles" };
    }

    gl.shaderSource(vs, vertSrc);
    gl.compileShader(vs);
    if (!gl.getShaderParameter(vs, gl.COMPILE_STATUS)) {
      const log = gl.getShaderInfoLog(vs) ?? "vertex compile failed";
      gl.deleteShader(vs);
      gl.deleteShader(fs);
      return { ok: false, error: log };
    }

    gl.shaderSource(fs, fragSrc);
    gl.compileShader(fs);
    if (!gl.getShaderParameter(fs, gl.COMPILE_STATUS)) {
      const log = gl.getShaderInfoLog(fs) ?? "fragment compile failed";
      gl.deleteShader(vs);
      gl.deleteShader(fs);
      return { ok: false, error: log };
    }

    const prog = gl.createProgram();
    if (!prog) {
      gl.deleteShader(vs);
      gl.deleteShader(fs);
      return { ok: false, error: "Could not allocate WebGLProgram" };
    }

    gl.attachShader(prog, vs);
    gl.attachShader(prog, fs);
    gl.linkProgram(prog);
    gl.deleteShader(vs);
    gl.deleteShader(fs);

    if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {
      const log = gl.getProgramInfoLog(prog) ?? "program link failed";
      gl.deleteProgram(prog);
      return { ok: false, error: log };
    }

    return {
      ok: true,
      program: {
        program: prog,
        uTex: gl.getUniformLocation(prog, "u_tex"),
        uMask2dTex: gl.getUniformLocation(prog, "u_mask2d_tex"),
        uResolution: gl.getUniformLocation(prog, "u_resolution"),
        uSourceSize: gl.getUniformLocation(prog, "u_source_size"),
        uParams: gl.getUniformLocation(prog, "u_params"),
        uUvRect: gl.getUniformLocation(prog, "u_uv_rect"),
        uFrame: gl.getUniformLocation(prog, "u_frame"),
        uMode: gl.getUniformLocation(prog, "u_mode"),
        uLcdGamma: gl.getUniformLocation(prog, "u_lcd_gamma"),
      },
    };
  }
}
