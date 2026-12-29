/** Thin convenience layer over WebGPU compute. */

const STORAGE = 0x80, UNIFORM = 0x40, COPY_SRC = 0x04, COPY_DST = 0x08, MAP_READ = 0x01; // GPUBufferUsage
const TEX_COPY_DST = 0x02, TEX_BINDING = 0x04; // GPUTextureUsage

export type Binding = GPUBuffer | GPUTextureView | GPUSampler;

export class Gpu {
  readonly device: GPUDevice;
  readonly features: { dot4: boolean; f16: boolean };
  private error: Error | null = null;
  private pipelines = new Map<string, GPUComputePipeline>();

  /** Held so that runtimes tying the device's lifetime to this object (dawn.node) keep it alive. */
  readonly api: GPU;

  private constructor(api: GPU, device: GPUDevice, dot4: boolean) {
    this.api = api;
    this.device = device;
    this.features = { dot4, f16: device.features.has('shader-f16') };
    device.addEventListener('uncapturederror', (e) => { this.error ??= new Error(`WebGPU: ${(e as GPUUncapturedErrorEvent).error.message}`); });
    device.lost.then((i) => { if (i.reason !== 'destroyed') this.error ??= new Error(`WebGPU device lost: ${i.message}`); });
  }

  /** Returns null when WebGPU is unavailable. Pass `gpu` to use an implementation other than `navigator.gpu`. */
  static async create(gpu: GPU | undefined = globalThis.navigator?.gpu): Promise<Gpu | null> {
    if (!gpu) return null;
    const adapter = await gpu.requestAdapter({ powerPreference: 'high-performance' }).catch(() => null);
    if (!adapter) return null;
    const limits = adapter.limits;
    const device = await adapter.requestDevice({
      requiredFeatures: adapter.features.has('shader-f16') ? ['shader-f16'] : [],
      requiredLimits: { maxStorageBufferBindingSize: limits.maxStorageBufferBindingSize, maxBufferSize: limits.maxBufferSize },
    }).catch(() => null);
    if (!device) return null;
    return new Gpu(gpu, device, gpu.wgslLanguageFeatures?.has('packed_4x8_integer_dot_product') ?? false);
  }

  pipeline(key: string, code: string | (() => string), entryPoint = 'main'): GPUComputePipeline {
    const id = `${key}:${entryPoint}`;
    let pipeline = this.pipelines.get(id);
    if (!pipeline) {
      const module = this.device.createShaderModule({ label: key, code: typeof code === 'string' ? code : code() });
      pipeline = this.device.createComputePipeline({ label: id, layout: 'auto', compute: { module, entryPoint } });
      this.pipelines.set(id, pipeline);
    }
    return pipeline;
  }

  storage(bytes: number, data?: ArrayBufferView): GPUBuffer {
    const buffer = this.device.createBuffer({ size: Math.max(16, (bytes + 3) & ~3), usage: STORAGE | COPY_SRC | COPY_DST });
    if (data) this.write(buffer, data);
    return buffer;
  }

  write(target: GPUBuffer, data: ArrayBufferView, offset = 0): void {
    this.device.queue.writeBuffer(target, offset, data.buffer as ArrayBuffer, data.byteOffset, data.byteLength);
  }

  /** Uniform buffer from a list of numbers; wrap floats with `f32()` and integers with `u32()`. */
  uniform(fields: { f32?: number; u32?: number }[]): GPUBuffer {
    const size = Math.ceil(fields.length / 4) * 16;
    const buffer = this.device.createBuffer({ size, usage: UNIFORM | COPY_DST });
    const view = new DataView(new ArrayBuffer(size));
    fields.forEach((field, index) => (field.u32 !== undefined ? view.setUint32(index * 4, field.u32, true) : view.setFloat32(index * 4, field.f32!, true)));
    this.device.queue.writeBuffer(buffer, 0, view.buffer as ArrayBuffer);
    return buffer;
  }

  /** Layered 8-bit single-channel texture. */
  grayArray(width: number, height: number, layers: number): GPUTexture {
    return this.device.createTexture({
      size: [width, height, layers], format: 'r8unorm', usage: TEX_COPY_DST | TEX_BINDING, dimension: '2d',
    });
  }

  dispatch(pass: GPUComputePassEncoder, pipeline: GPUComputePipeline, bindings: Binding[], countX: number, countY = 1, countZ = 1): void {
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, this.device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries: bindings.map((bound, binding) => ({ binding, resource: 'mapAsync' in bound ? { buffer: bound } : bound })),
    }));
    pass.dispatchWorkgroups(countX, countY, countZ);
  }

  /** Record a compute pass and submit it. */
  compute(record: (pass: GPUComputePassEncoder) => void): void {
    const encoder = this.device.createCommandEncoder();
    const pass = encoder.beginComputePass();
    record(pass);
    pass.end();
    this.device.queue.submit([encoder.finish()]);
  }

  async read(source: GPUBuffer, bytes = source.size, offset = 0): Promise<ArrayBuffer> {
    const size = (bytes + 3) & ~3;
    const staging = this.device.createBuffer({ size, usage: MAP_READ | COPY_DST });
    const encoder = this.device.createCommandEncoder();
    encoder.copyBufferToBuffer(source, offset, staging, 0, size);
    this.device.queue.submit([encoder.finish()]);
    await staging.mapAsync(1).catch((e) => { throw this.error ?? e; });
    if (this.error) throw this.error;
    const copy = staging.getMappedRange().slice(0);
    staging.destroy();
    return copy;
  }

  destroy(): void {
    this.device.destroy();
  }
}

export const f32 = (value: number) => ({ f32: value });
export const u32 = (value: number) => ({ u32: value });
