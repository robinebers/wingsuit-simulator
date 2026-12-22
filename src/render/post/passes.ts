import type { Engine, FrameInfo } from '../../engine/engine';
import type { Defines } from '../../engine/wgsl';

/**
 * Compact bind group layouts. One word per binding, in order:
 *   uniform, read, write (storage buffers), tex, raw (unfilterable), depth, uint, cube3 (3D texture), out:<format>, out3:<format>, sampler
 */
export type Slot = 'uniform' | 'read' | 'write' | 'tex' | 'raw' | 'depth' | 'uint' | 'cube3' | 'sampler' | `out:${GPUTextureFormat}` | `out3:${GPUTextureFormat}`;
export type Resource = GPUTextureView | GPUBuffer | GPUSampler;

export function layoutOf(device: GPUDevice, label: string, visibility: GPUShaderStageFlags, slots: Slot[]): GPUBindGroupLayout {
  const entry = (s: Slot): Omit<GPUBindGroupLayoutEntry, 'binding' | 'visibility'> => {
    if (s.startsWith('out:')) return { storageTexture: { format: s.slice(4) as GPUTextureFormat } };
    if (s.startsWith('out3:')) return { storageTexture: { format: s.slice(5) as GPUTextureFormat, viewDimension: '3d' } };
    switch (s) {
      case 'uniform': return { buffer: {} };
      case 'read': return { buffer: { type: 'read-only-storage' } };
      case 'write': return { buffer: { type: 'storage' } };
      case 'raw': return { texture: { sampleType: 'unfilterable-float' } };
      case 'depth': return { texture: { sampleType: 'depth' } };
      case 'uint': return { texture: { sampleType: 'uint' } };
      case 'cube3': return { texture: { viewDimension: '3d' } };
      case 'sampler': return { sampler: {} };
      default: return { texture: {} };
    }
  };
  return device.createBindGroupLayout({ label, entries: slots.map((s, binding) => ({ binding, visibility, ...entry(s) })) });
}

export function groupOf(device: GPUDevice, layout: GPUBindGroupLayout, label: string, resources: Resource[]): GPUBindGroup {
  return device.createBindGroup({
    label, layout,
    entries: resources.map((r, binding) => ({ binding, resource: r instanceof GPUBuffer ? { buffer: r } : r })),
  });
}

/** A compute pipeline whose group 2 is described by slots. Group 0 is the frame, group 1 empty or the light group. */
export class Compute {
  private constructor(readonly name: string, readonly pipeline: GPUComputePipeline, readonly layout: GPUBindGroupLayout, private eng: Engine, private lit: boolean) {}

  static async create(eng: Engine, name: string, path: string, slots: Slot[], o: { defines?: Defines; entry?: string; lit?: boolean } = {}) {
    const d = eng.device;
    const layout = layoutOf(d, name, GPUShaderStage.COMPUTE, slots);
    const pipeline = await d.createComputePipelineAsync({
      label: name,
      layout: eng.pipelineLayout(eng.layouts.frame, o.lit ? eng.layouts.light : d.createBindGroupLayout({ entries: [] }), layout),
      compute: { module: eng.shader(path, o.defines), entryPoint: o.entry },
    });
    return new Compute(name, pipeline, layout, eng, o.lit ?? false);
  }

  bind(...resources: Resource[]) {
    return groupOf(this.eng.device, this.layout, this.name, resources);
  }

  /** Encodes into an open pass. */
  use(pass: GPUComputePassEncoder, group: GPUBindGroup) {
    pass.setPipeline(this.pipeline);
    pass.setBindGroup(0, this.eng.bind.frame);
    if (this.lit) pass.setBindGroup(1, this.eng.bind.light);
    pass.setBindGroup(2, group);
  }

  /** Its own pass with its own time stamp. */
  run(f: FrameInfo, group: GPUBindGroup, x: number, y = 1, z = 1, label = this.name) {
    const p = f.encoder.beginComputePass({ label, timestampWrites: this.eng.profiler.pass(label) });
    this.use(p, group);
    p.dispatchWorkgroups(x, y, z);
    p.end();
  }
}

export const groups = (size: number, tile = 8) => Math.ceil(size / tile);
