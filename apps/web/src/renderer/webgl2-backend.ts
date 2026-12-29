// SPDX-License-Identifier: MIT
// Fallback WebGL2 GLSL ES 3.00 2D presentation backend supporting OffscreenCanvas and
// HTMLCanvasElement, 4 built-in MIT shaders, and validated single-pass .wshader.json custom
// shaders with automatic Nearest Integer fallback.

import type { VideoSurfaceView } from "../abi/types.js";
import {
  computeDisplayViewport,
  createDefaultCalibration,
  type CalibrationConfig,
} from "./calibration.js";
import {
  buildCustomGlslFragSource,
  getBuiltInShaderMeta,
  PRESENT_2D_GLSL_FRAG,
  PRESENT_2D_GLSL_VERT,
} from "./post-shaders.js";
import type {
  BuiltInShaderId,
  CustomShaderPreset,
  RenderBackend,
  RenderFrameMetrics,
  ShaderApplyResult,
} from "./types.js";

interface ProgramUniforms {
  program: WebGLProgram;
  uTex: WebGLUniformLocation | null;
  uResolution: WebGLUniformLocation | null;
  uSourceSize: WebGLUniformLocation | null;
  uParams: WebGLUniformLocation | null;
  uUvRect: WebGLUniformLocation | null;
  uFrame: WebGLUniformLocation | null;
  uMode: WebGLUniformLocation | null;
  uLcdGamma: WebGLUniformLocation | null;
}

const MAX_CACHED_GL_TEXTURES = 6;

interface CachedGlTexture {
  readonly key: string;
  readonly width: number;
  readonly height: number;
  readonly texture: WebGLTexture;
  initialized: boolean;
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

  private constructor(
    canvas: HTMLCanvasElement | OffscreenCanvas,
    gl: WebGL2RenderingContext,
  ) {
    this.canvas = canvas;
    this.gl = gl;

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

    const entry = this.acquireTexture(width, height);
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

    gl.viewport(0, 0, this.canvas.width, this.canvas.height);
    gl.clearColor(0.03, 0.04, 0.06, 1.0);
    gl.clear(gl.COLOR_BUFFER_BIT);

    // WebGL viewport origin is bottom-left; flip Y coordinate from top-left ViewportRect
    const glY = this.canvas.height - vp.y - vp.height;
    gl.viewport(vp.x, glY, vp.width, vp.height);

    const p = this.activeProg;
    gl.useProgram(p.program);
    gl.bindVertexArray(this.vao);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, entry.texture);

    if (p.uTex) gl.uniform1i(p.uTex, 0);
    if (p.uResolution) gl.uniform2f(p.uResolution, vp.width, vp.height);
    if (p.uSourceSize) gl.uniform2f(p.uSourceSize, width, height);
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
    gl.deleteVertexArray(this.vao);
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

  private acquireTexture(width: number, height: number): CachedGlTexture {
    const key = `${width}x${height}`;
    const existing = this.textureCache.get(key);
    if (existing) {
      // Promote to MRU for zero-reallocation MSX dynamic resolution switching
      this.textureCache.delete(key);
      this.textureCache.set(key, existing);
      return existing;
    }

    let tex: WebGLTexture;
    if (this.textureCache.size === 0) {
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
