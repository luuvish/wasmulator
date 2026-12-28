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
    addressModeU?: "clamp-to-edge" | "repeat";
    addressModeV?: "clamp-to-edge" | "repeat";
  }): GPUSampler;
  createBindGroupLayout(descriptor: {
    label?: string;
    entries: Array<{
      binding: number;
      visibility: number;
      buffer?: { type?: "uniform" | "storage" | "read-only-storage" };
      sampler?: { type?: "filtering" | "non-filtering" | "comparison" };
      texture?: { sampleType?: "float" | "unfilterable-float" | "uint" | "sint" };
    }>;
  }): GPUBindGroupLayout;
  createPipelineLayout(descriptor: { label?: string; bindGroupLayouts: GPUBindGroupLayout[] }): GPUPipelineLayout;
  createBindGroup(descriptor: {
    label?: string;
    layout: GPUBindGroupLayout;
    entries: Array<{ binding: number; resource: GPUBindingResource }>;
  }): GPUBindGroup;
  createRenderPipeline(descriptor: GPURenderPipelineDescriptor): GPURenderPipeline;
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
interface GPUCommandBuffer {}

type GPUBindingResource =
  | GPUSampler
  | GPUTextureView
  | { buffer: GPUBuffer; offset?: number; size?: number };

interface GPURenderPipelineDescriptor {
  label?: string;
  layout: "auto" | GPUPipelineLayout;
  vertex: {
    module: GPUShaderModule;
    entryPoint: string;
  };
  fragment: {
    module: GPUShaderModule;
    entryPoint: string;
    targets: Array<{ format: GPUTextureFormat }>;
  };
  primitive?: {
    topology?: "triangle-list" | "triangle-strip";
  };
}

interface GPUCommandEncoder {
  beginRenderPass(descriptor: {
    colorAttachments: Array<{
      view: GPUTextureView;
      clearValue?: { r: number; g: number; b: number; a: number };
      loadOp: "clear" | "load";
      storeOp: "store" | "discard";
    }>;
  }): GPURenderPassEncoder;
  finish(): GPUCommandBuffer;
}

interface GPURenderPassEncoder {
  setPipeline(pipeline: GPURenderPipeline): void;
  setBindGroup(index: number, bindGroup: GPUBindGroup): void;
  setViewport(x: number, y: number, width: number, height: number, minDepth: number, maxDepth: number): void;
  draw(vertexCount: number, instanceCount?: number, firstVertex?: number, firstInstance?: number): void;
  end(): void;
}

declare var GPUBufferUsage: {
  readonly COPY_DST: number;
  readonly UNIFORM: number;
};

declare var GPUTextureUsage: {
  readonly COPY_DST: number;
  readonly TEXTURE_BINDING: number;
  readonly RENDER_ATTACHMENT: number;
};

declare var GPUShaderStage: {
  readonly VERTEX: number;
  readonly FRAGMENT: number;
};
