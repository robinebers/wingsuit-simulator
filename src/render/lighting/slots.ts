import type { Engine } from '../../engine/engine';

/** Small uniform blocks for compute jobs, bound with a dynamic offset. Filled from the start again every frame. */
export class Slots {
  readonly buffer: GPUBuffer;
  private next = 0;

  constructor(private eng: Engine, label: string, private count: number) {
    this.buffer = eng.buffer(label, count * 256, GPUBufferUsage.UNIFORM);
  }

  /** Layout entry for binding 0 of a job's bind group. */
  static readonly layout: GPUBindGroupLayoutEntry = {
    binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { hasDynamicOffset: true, minBindingSize: 64 },
  };

  get resource(): GPUBufferBinding {
    return { buffer: this.buffer, size: 64 };
  }

  begin() {
    this.next = 0;
  }

  /** Writes up to 16 numbers; entries of `ints` are stored as integers. Returns the dynamic offset. */
  push(values: number[], ints: number[] = []): number {
    if (this.next >= this.count) throw new Error('lighting: out of job slots');
    const f = new Float32Array(16);
    const i = new Int32Array(f.buffer);
    values.forEach((v, k) => (ints.includes(k) ? (i[k] = v) : (f[k] = v)));
    const offset = 256 * this.next++;
    this.eng.queue.writeBuffer(this.buffer, offset, f);
    return offset;
  }
}

export const tex = (binding: number, sampleType: GPUTextureSampleType = 'float', visibility: number = GPUShaderStage.COMPUTE): GPUBindGroupLayoutEntry => ({
  binding, visibility, texture: { sampleType },
});
export const store = (binding: number, format: GPUTextureFormat): GPUBindGroupLayoutEntry => ({
  binding, visibility: GPUShaderStage.COMPUTE, storageTexture: { format },
});
