import type { Engine } from '../../engine/engine';
import { compose, type Defines } from '../../engine/wgsl';

type Resource = GPUTextureView | GPUBuffer | GPUSampler;

/**
 * A compute pipeline whose bind group layouts are read from the `@group(2|3) @binding(n) var` lines of its WGSL, so that
 * resources are bound by name. Textures whose format cannot be filtered have to be named in `unfiltered`. Group 0 is the frame, group 1 the light group when the
 * shader includes shaders/light.wgsl.
 */
export class Kernel {
  pipeline!: GPUComputePipeline;
  readonly lit: boolean;
  private readonly slots: Map<string, number>[] = [];
  readonly layouts: GPUBindGroupLayout[] = [];

  private constructor(private readonly eng: Engine, readonly path: string, defines: Defines, unfiltered: string[]) {
    const { code } = compose(path, defines);
    this.lit = /@group\(1\)/.test(code);
    const entries: GPUBindGroupLayoutEntry[][] = [[], []];
    for (const m of code.matchAll(/^\s*@group\((\d)\)\s*@binding\((\d+)\)\s*var(<[^>]*>)?\s*(\w+)\s*:\s*([^;]+);/gm)) {
      const g = Number(m[1]) - 2;
      if (g < 0) continue;
      const binding = Number(m[2]);
      (this.slots[g] ??= new Map()).set(m[4], binding);
      entries[g].push({ binding, visibility: GPUShaderStage.COMPUTE, ...describe(m[3] ?? '', m[5].trim(), `${path}: ${m[4]}`, unfiltered.includes(m[4])) });
    }
    for (let g = 0; g < 2; g++) {
      if (!entries[g].length && !(g === 0 && entries[1].length)) break;
      this.layouts.push(eng.device.createBindGroupLayout({ label: `${path} ${g + 2}`, entries: entries[g] }));
    }
  }

  static async create(eng: Engine, path: string, defines: Defines = {}, unfiltered: string[] = []): Promise<Kernel> {
    const k = new Kernel(eng, path, defines, unfiltered);
    const one = k.lit ? eng.layouts.light : eng.device.createBindGroupLayout({ entries: [] });
    k.pipeline = await eng.device.createComputePipelineAsync({
      label: path,
      layout: eng.pipelineLayout(eng.layouts.frame, one, ...k.layouts),
      compute: { module: eng.shader(path, defines), entryPoint: 'main' },
    });
    return k;
  }

  /** Bind group for @group(2) or @group(3) from resources by variable name. */
  group(resources: Record<string, Resource>, group: 2 | 3 = 2): GPUBindGroup {
    const slots = this.slots[group - 2] ?? new Map<string, number>();
    for (const n of slots.keys()) if (!resources[n]) throw new Error(`${this.path}: no resource for "${n}"`);
    return this.eng.device.createBindGroup({
      label: this.path,
      layout: this.layouts[group - 2],
      entries: [...slots].map(([n, binding]) => {
        const r = resources[n];
        return { binding, resource: r instanceof GPUBuffer ? { buffer: r } : r };
      }),
    });
  }

  /** Dispatches enough 8x8 (or `wg`) groups to cover the given number of invocations. */
  run(pass: GPUComputePassEncoder, size: readonly number[], g2: GPUBindGroup | null, g3?: GPUBindGroup, wg: readonly number[] = [8, 8, 1]) {
    pass.setPipeline(this.pipeline);
    pass.setBindGroup(0, this.eng.bind.frame);
    if (this.lit) pass.setBindGroup(1, this.eng.bind.light);
    if (g2) pass.setBindGroup(2, g2);
    if (g3) pass.setBindGroup(3, g3);
    pass.dispatchWorkgroups(Math.ceil(size[0] / wg[0]), Math.ceil((size[1] ?? 1) / (wg[1] ?? 1)), Math.ceil((size[2] ?? 1) / (wg[2] ?? 1)));
  }
}

function describe(space: string, type: string, where: string, unfiltered: boolean): Partial<GPUBindGroupLayoutEntry> {
  if (space.includes('uniform')) return { buffer: { type: 'uniform' } };
  if (space.includes('storage')) return { buffer: { type: space.includes('read_write') ? 'storage' : 'read-only-storage' } };
  if (type === 'sampler') return { sampler: {} };
  let m = type.match(/^texture_storage_(2d|3d)<\s*(\w+)\s*,\s*(\w+)\s*>$/);
  if (m) {
    const access = ({ write: 'write-only', read: 'read-only', read_write: 'read-write' } as const)[m[3] as 'write' | 'read' | 'read_write'];
    return { storageTexture: { format: m[2] as GPUTextureFormat, viewDimension: m[1] as GPUTextureViewDimension, access } };
  }
  if (type === 'texture_depth_2d') return { texture: { sampleType: 'depth' } };
  m = type.match(/^texture_(2d|3d)<\s*(f32|u32)\s*>$/);
  if (m) return { texture: { sampleType: m[2] === 'u32' ? 'uint' : unfiltered ? 'unfilterable-float' : 'float', viewDimension: m[1] as GPUTextureViewDimension } };
  throw new Error(`${where}: cannot derive a layout for "${type}"`);
}
