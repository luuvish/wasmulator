// SPDX-License-Identifier: MIT
// Ambient type declarations for Worker OPFS SyncAccessHandle, FileReaderSync,
// Vite `?url` / `?raw` imports, and W3C WebGPU surfaces used by apps/web.

declare module "*?url" {
  const src: string;
  export default src;
}

declare module "*?raw" {
  const content: string;
  export default content;
}

interface FileReaderSync {
  readAsArrayBuffer(blob: Blob): ArrayBuffer;
}

declare var FileReaderSync: {
  prototype: FileReaderSync;
  new (): FileReaderSync;
};

interface FileSystemReadWriteOptions {
  at?: number;
}

interface FileSystemSyncAccessHandle {
  read(buffer: ArrayBufferView, options?: FileSystemReadWriteOptions): number;
  write(buffer: ArrayBufferView, options?: FileSystemReadWriteOptions): number;
  truncate(newSize: number): void;
  getSize(): number;
  flush(): void;
  close(): void;
}

interface FileSystemFileHandle {
  createSyncAccessHandle?(): Promise<FileSystemSyncAccessHandle>;
}

interface StorageManager {
  getDirectory?(): Promise<FileSystemDirectoryHandle>;
}

interface WorkerGlobalScopeLike {
  postMessage(message: unknown, transfer?: Transferable[]): void;
  addEventListener(type: "message", listener: (ev: MessageEvent) => void): void;
  crossOriginIsolated?: boolean;
}

// Minimal W3C WebGPU interfaces required by src/renderer/webgpu-backend.ts.
interface Navigator {
  readonly gpu?: GPU;
}

interface WorkerNavigator {
  readonly gpu?: GPU;
}

interface GPU {
  requestAdapter(options?: GPURequestAdapterOptions): Promise<GPUAdapter | null>;
  getPreferredCanvasFormat(): GPUTextureFormat;
}

interface GPURequestAdapterOptions {
  powerPreference?: "low-power" | "high-performance";
  forceFallbackAdapter?: boolean;
}

interface GPUAdapter {
  requestDevice(descriptor?: GPUDeviceDescriptor): Promise<GPUDevice>;
}

interface GPUDeviceDescriptor {
  label?: string;
}

type GPUTextureFormat =
  | "rgba8unorm"
  | "bgra8unorm"
  | "rgba8unorm-srgb"
  | "bgra8unorm-srgb"
  | string;

interface GPUCanvasContext {
  configure(configuration: GPUCanvasConfiguration): void;
  unconfigure(): void;
  getCurrentTexture(): GPUTexture;
}

interface GPUCanvasConfiguration {
  device: GPUDevice;
  format: GPUTextureFormat;
  alphaMode?: "opaque" | "premultiplied";
  usage?: number;
}

interface GPUCompilationMessage {
  readonly message: string;
  readonly type: "error" | "warning" | "info";
  readonly lineNum: number;
  readonly linePos: number;
}

interface GPUCompilationInfo {
  readonly messages: ReadonlyArray<GPUCompilationMessage>;
}

interface GPUShaderModule {
  getCompilationInfo?(): Promise<GPUCompilationInfo>;
}

interface GPUError {
  readonly message: string;
}

interface GPUDevice {
  readonly queue: GPUQueue;
  readonly lost: Promise<{ reason?: string; message: string }>;
  readonly limits?: {
    readonly minUniformBufferOffsetAlignment?: number;
  };
  createShaderModule(descriptor: { label?: string; code: string }): GPUShaderModule;
  createBuffer(descriptor: { label?: string; size: number; usage: number; mappedAtCreation?: boolean }): GPUBuffer;
  createTexture(descriptor: {
    label?: string;
    size: [number, number] | { width: number; height: number; depthOrArrayLayers?: number };
    format: GPUTextureFormat;
    usage: number;
  }): GPUTexture;
  createSampler(descriptor?: {
    label?: string;
    magFilter?: "nearest" | "linear";
    minFilter?: "nearest" | "linear";
    addressModeU?: "clamp-to-edge" | "repeat" | "mirror-repeat";
    addressModeV?: "clamp-to-edge" | "repeat" | "mirror-repeat";
  }): GPUSampler;
  createBindGroupLayout(descriptor: {
    label?: string;
    entries: Array<{
      binding: number;
      visibility: number;
      buffer?: {
        type?: "uniform" | "storage" | "read-only-storage";
        hasDynamicOffset?: boolean;
        minBindingSize?: number;
      };
      sampler?: { type?: "filtering" | "non-filtering" | "comparison" };
      texture?: { sampleType?: "float" | "unfilterable-float" | "uint" | "sint" };
      storageTexture?: {
        access?: "write-only" | "read-only" | "read-write";
        format: GPUTextureFormat;
        viewDimension?: "1d" | "2d" | "2d-array" | "3d";
      };
    }>;
  }): GPUBindGroupLayout;
  createPipelineLayout(descriptor: { label?: string; bindGroupLayouts: GPUBindGroupLayout[] }): GPUPipelineLayout;
  createBindGroup(descriptor: {
    label?: string;
    layout: GPUBindGroupLayout;
    entries: Array<{ binding: number; resource: GPUBindingResource }>;
  }): GPUBindGroup;
  createRenderPipeline(descriptor: GPURenderPipelineDescriptor): GPURenderPipeline;
  createComputePipeline?(descriptor: GPUComputePipelineDescriptor): GPUComputePipeline;
  createCommandEncoder(descriptor?: { label?: string }): GPUCommandEncoder;
  pushErrorScope(filter: "validation" | "out-of-memory" | "internal"): void;
  popErrorScope(): Promise<GPUError | null>;
  destroy(): void;
}

interface GPUQueue {
  writeBuffer(buffer: GPUBuffer, bufferOffset: number, data: BufferSource, dataOffset?: number, size?: number): void;
  writeTexture(
    destination: { texture: GPUTexture; mipLevel?: number; origin?: { x?: number; y?: number; z?: number } },
    data: BufferSource,
    dataLayout: { offset?: number; bytesPerRow: number; rowsPerImage?: number },
    size: [number, number] | { width: number; height: number; depthOrArrayLayers?: number },
  ): void;
  submit(commandBuffers: GPUCommandBuffer[]): void;
}

interface GPUBuffer {
  mapAsync?(mode: number, offset?: number, size?: number): Promise<void>;
  getMappedRange?(offset?: number, size?: number): ArrayBuffer;
  unmap?(): void;
  destroy(): void;
}

interface GPUTexture {
  createView(): GPUTextureView;
  destroy(): void;
}

interface GPUTextureView {}
interface GPUSampler {}
interface GPUBindGroupLayout {}
interface GPUPipelineLayout {}
interface GPUBindGroup {}
interface GPURenderPipeline {
  getBindGroupLayout(index: number): GPUBindGroupLayout;
}
interface GPUComputePipeline {
  getBindGroupLayout?(index: number): GPUBindGroupLayout;
}
interface GPUComputePipelineDescriptor {
  label?: string;
  layout: "auto" | GPUPipelineLayout;
  compute: {
    module: GPUShaderModule;
    entryPoint: string;
  };
}
interface GPUCommandBuffer {}

type GPUBindingResource =
  | GPUSampler
  | GPUTextureView
  | { buffer: GPUBuffer; offset?: number; size?: number };

interface GPUVertexAttribute {
  format: string;
  offset: number;
  shaderLocation: number;
}

interface GPUVertexBufferLayout {
  arrayStride: number;
  stepMode?: "vertex" | "instance";
  attributes: GPUVertexAttribute[];
}

interface GPUBlendComponent {
  operation?: "add" | "subtract" | "reverse-subtract" | "min" | "max";
  srcFactor?: string;
  dstFactor?: string;
}

interface GPUBlendState {
  color: GPUBlendComponent;
  alpha: GPUBlendComponent;
}

interface GPUColorTargetState {
  format: GPUTextureFormat;
  blend?: GPUBlendState;
  writeMask?: number;
}

type GPUCompareFunction =
  | "never"
  | "less"
  | "equal"
  | "less-equal"
  | "greater"
  | "not-equal"
  | "greater-equal"
  | "always";

type GPUStencilOperation =
  | "keep"
  | "zero"
  | "replace"
  | "invert"
  | "increment-clamp"
  | "decrement-clamp"
  | "increment-wrap"
  | "decrement-wrap";

interface GPUStencilFaceState {
  compare?: GPUCompareFunction;
  failOp?: GPUStencilOperation;
  depthFailOp?: GPUStencilOperation;
  passOp?: GPUStencilOperation;
}

interface GPUDepthStencilState {
  format: GPUTextureFormat;
  depthWriteEnabled: boolean;
  depthCompare: GPUCompareFunction;
  stencilFront?: GPUStencilFaceState;
  stencilBack?: GPUStencilFaceState;
  stencilReadMask?: number;
  stencilWriteMask?: number;
}

interface GPURenderPipelineDescriptor {
  label?: string;
  layout: "auto" | GPUPipelineLayout;
  vertex: {
    module: GPUShaderModule;
    entryPoint: string;
    buffers?: GPUVertexBufferLayout[];
  };
  fragment: {
    module: GPUShaderModule;
    entryPoint: string;
    targets: GPUColorTargetState[];
  };
  primitive?: {
    topology?: "point-list" | "line-list" | "line-strip" | "triangle-list" | "triangle-strip";
    stripIndexFormat?: "uint16" | "uint32";
    frontFace?: "ccw" | "cw";
    cullMode?: "none" | "front" | "back";
  };
  depthStencil?: GPUDepthStencilState;
}

interface GPUCommandEncoder {
  beginRenderPass(descriptor: {
    colorAttachments: Array<{
      view: GPUTextureView;
      clearValue?: { r: number; g: number; b: number; a: number };
      loadOp: "clear" | "load";
      storeOp: "store" | "discard";
    }>;
    depthStencilAttachment?: {
      view: GPUTextureView;
      depthClearValue?: number;
      depthLoadOp?: "clear" | "load";
      depthStoreOp?: "store" | "discard";
      stencilClearValue?: number;
      stencilLoadOp?: "clear" | "load";
      stencilStoreOp?: "store" | "discard";
    };
  }): GPURenderPassEncoder;
  beginComputePass?(descriptor?: { label?: string }): GPUComputePassEncoder;
  clearBuffer?(buffer: GPUBuffer, offset?: number, size?: number): void;
  copyBufferToBuffer?(
    source: GPUBuffer,
    sourceOffset: number,
    destination: GPUBuffer,
    destinationOffset: number,
    size: number,
  ): void;
  copyBufferToTexture?(
    source: { buffer: GPUBuffer; offset?: number; bytesPerRow: number; rowsPerImage?: number },
    destination: { texture: GPUTexture; mipLevel?: number; origin?: { x?: number; y?: number; z?: number } },
    copySize: [number, number] | { width: number; height: number; depthOrArrayLayers?: number },
  ): void;
  copyTextureToTexture?(
    source: { texture: GPUTexture; mipLevel?: number; origin?: { x?: number; y?: number; z?: number } },
    destination: { texture: GPUTexture; mipLevel?: number; origin?: { x?: number; y?: number; z?: number } },
    copySize: [number, number] | { width: number; height: number; depthOrArrayLayers?: number },
  ): void;
  copyTextureToBuffer?(
    source: { texture: GPUTexture; mipLevel?: number; origin?: { x?: number; y?: number; z?: number } },
    destination: { buffer: GPUBuffer; offset?: number; bytesPerRow: number; rowsPerImage?: number },
    copySize: [number, number] | { width: number; height: number; depthOrArrayLayers?: number },
  ): void;
  finish(): GPUCommandBuffer;
}

interface GPURenderPassEncoder {
  setPipeline(pipeline: GPURenderPipeline): void;
  setBindGroup(
    index: number,
    bindGroup: GPUBindGroup,
    dynamicOffsets?: Iterable<number> | Uint32Array,
  ): void;
  setBlendConstant?(color: { r: number; g: number; b: number; a: number }): void;
  setStencilReference?(reference: number): void;
  setVertexBuffer?(slot: number, buffer: GPUBuffer, offset?: number, size?: number): void;
  setIndexBuffer?(buffer: GPUBuffer, indexFormat: "uint16" | "uint32", offset?: number, size?: number): void;
  setViewport(x: number, y: number, width: number, height: number, minDepth: number, maxDepth: number): void;
  setScissorRect?(x: number, y: number, width: number, height: number): void;
  setStencilReference?(reference: number): void;
  draw(vertexCount: number, instanceCount?: number, firstVertex?: number, firstInstance?: number): void;
  drawIndexed?(
    indexCount: number,
    instanceCount?: number,
    firstIndex?: number,
    baseVertex?: number,
    firstInstance?: number,
  ): void;
  end(): void;
}

interface GPUComputePassEncoder {
  setPipeline(pipeline: GPUComputePipeline): void;
  setBindGroup(
    index: number,
    bindGroup: GPUBindGroup,
    dynamicOffsets?: Iterable<number> | Uint32Array,
  ): void;
  dispatchWorkgroups(
    workgroupCountX: number,
    workgroupCountY?: number,
    workgroupCountZ?: number,
  ): void;
  end(): void;
}

declare var GPUBufferUsage: {
  readonly MAP_READ?: number;
  readonly COPY_SRC?: number;
  readonly COPY_DST: number;
  readonly INDEX?: number;
  readonly VERTEX?: number;
  readonly UNIFORM: number;
  readonly STORAGE?: number;
};

declare var GPUTextureUsage: {
  readonly COPY_SRC?: number;
  readonly COPY_DST: number;
  readonly TEXTURE_BINDING: number;
  readonly STORAGE_BINDING?: number;
  readonly RENDER_ATTACHMENT: number;
};

declare var GPUShaderStage: {
  readonly VERTEX: number;
  readonly FRAGMENT: number;
  readonly COMPUTE?: number;
};

declare var GPUMapMode:
  | {
      readonly READ: number;
      readonly WRITE: number;
    }
  | undefined;

// Minimal W3C WebCodecs interfaces for Worker H.264 prefetch ring buffer (src/media/webcodecs-mpeg.ts)
interface WebCodecsVideoFrameLike {
  readonly codedWidth: number;
  readonly codedHeight: number;
  readonly displayWidth?: number;
  readonly displayHeight?: number;
  readonly timestamp: number | null;
  allocationSize?(options?: { format?: string }): number;
  copyTo?(destination: ArrayBufferView | ArrayBufferLike, options?: { format?: string }): Promise<unknown>;
  close(): void;
}

interface WebCodecsEncodedVideoChunkInit {
  type: "key" | "delta";
  timestamp: number;
  duration?: number;
  data: ArrayBufferView | ArrayBufferLike;
}

interface WebCodecsVideoDecoderConfig {
  codec: string;
  codedWidth?: number;
  codedHeight?: number;
  optimizeForLatency?: boolean;
  hardwareAcceleration?: "no-preference" | "prefer-hardware" | "prefer-software";
  avc?: { format: "annexb" | "avc" };
}

interface WebCodecsVideoDecoderLike {
  readonly state: "unconfigured" | "configured" | "closed";
  readonly decodeQueueSize: number;
  configure(config: WebCodecsVideoDecoderConfig): void;
  decode(chunk: unknown): void;
  flush(): Promise<void>;
  reset(): void;
  close(): void;
}

interface WebCodecsVideoDecoderCtor {
  new (init: {
    output: (frame: WebCodecsVideoFrameLike) => void;
    error: (err: unknown) => void;
  }): WebCodecsVideoDecoderLike;
  isConfigSupported?(
    config: WebCodecsVideoDecoderConfig,
  ): Promise<{ supported?: boolean }>;
}

interface WebCodecsEncodedVideoChunkCtor {
  new (init: WebCodecsEncodedVideoChunkInit): unknown;
}
