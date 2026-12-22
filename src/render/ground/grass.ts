/** The grass: compute passes that grow visible blades (grow.wgsl) and the draws (grass.wgsl). */
import { GBUFFER_FORMATS, OPAQUE_DEPTH, type Engine } from '../../engine/engine';
import type { Fields } from './fields';

/** Segments per level of detail and room for instances, 32 bytes each. */
const SEGS = [6, 4, 2, 1];
const CAPS = [16_000, 50_000, 140_000, 400_000];
const BASES = CAPS.map((_, i) => CAPS.slice(0, i).reduce((a, b) => a + b, 0));
const MAX_TILES = 4000;
/** Shadow draws take every second blade of a level, twice as wide, with two segments. */
const SHADOW_STEP = 2;

/** Triangle list of one blade with n segments, vertices numbered in pairs from the root, the tip last. */
function blade(n: number) {
  const idx: number[] = [];
  for (let s = 0; s < n - 1; s++) { const a = 2 * s; idx.push(a, a + 1, a + 2, a + 1, a + 3, a + 2); }
  idx.push(2 * n - 2, 2 * n - 1, 2 * n);
  return idx;
}
/** The blade of level `lod` repeated `count` times. An index is not a number of a vertex, it says all of it: lod << 24 | blade << 4 | vertex. */
function repeated(lod: number, count: number) {
  const one = blade(SEGS[lod]), out = new Uint32Array(one.length * count);
  for (let i = 0, k = 0; i < count; i++) for (const v of one) out[k++] = (lod << 24) | (i << 4) | v;
  return out;
}

export class Grass {
  /** Visible tiles, also used for the plants: dispatch size (3 x u32, pad), then octave, x, z, window per tile. */
  readonly tiles: GPUBuffer;
  /** Indirect draws: four for the camera, four for shadows. */
  readonly args: GPUBuffer;
  private reset: GPUBuffer;
  private blades: GPUBuffer;
  private keep: GPUBuffer;
  private index: GPUBuffer[];
  private shadowIndex: GPUBuffer;
  private compute!: { tiles: GPUComputePipeline; blades: GPUComputePipeline; finish: GPUComputePipeline };
  private pipe!: { blades: GPURenderPipeline; tiny: GPURenderPipeline; shadow: GPURenderPipeline };
  private groups!: { tiles: GPUBindGroup; blades: GPUBindGroup; finish: GPUBindGroup; draw: GPUBindGroup };

  constructor(private eng: Engine, private fields: Fields) {
    const S = GPUBufferUsage.STORAGE, I = GPUBufferUsage.INDIRECT;
    this.index = [0, 1, 2].map((i) => eng.buffer(`grass index ${i}`, repeated(i, CAPS[i]), GPUBufferUsage.INDEX));
    this.shadowIndex = eng.buffer('grass shadow index', new Uint16Array([...blade(2), 0]), GPUBufferUsage.INDEX);
    this.blades = eng.buffer('grass blades', CAPS.reduce((a, b) => a + b) * 32, S);
    this.keep = eng.buffer('grass keep', new Float32Array([1]), S);
    this.tiles = eng.buffer('grass tiles', 16 + MAX_TILES * 16, S | I);
    // Four camera draws, then four shadow draws. finish.wgsl fills in the counts.
    const args = new Uint32Array(8 * 5);
    BASES.forEach((base, i) => {
      args.set(i < 3 ? [0, 0, 0, base << 4, 0] : [0, 0, base * 3, 0, 0], i * 5);
      args.set([9, 0, 0, base << 4, 0], (4 + i) * 5);
    });
    this.args = eng.buffer('grass args', args.byteLength, S | I | GPUBufferUsage.COPY_SRC);
    this.reset = eng.buffer('grass args reset', new Uint32Array([...args, 0, 1, 1, 0]), GPUBufferUsage.COPY_SRC);
  }

  async pipelines() {
    const { eng } = this;
    const d = eng.device;
    const C = GPUShaderStage.COMPUTE;
    const buf = (binding: number, type: GPUBufferBindingType, visibility: GPUShaderStageFlags = C) => ({ binding, visibility, buffer: { type } });
    const none = d.createBindGroupLayout({ entries: [] });
    const defs = Object.fromEntries(CAPS.map((c, i) => [`CAP${i}`, c]));
    const lay = {
      tiles: d.createBindGroupLayout({ entries: [buf(0, 'storage')] }),
      blades: d.createBindGroupLayout({ entries: [buf(0, 'read-only-storage'), buf(1, 'storage'), buf(2, 'storage'), buf(3, 'read-only-storage')] }),
      finish: d.createBindGroupLayout({ entries: [buf(0, 'storage'), buf(1, 'storage')] }),
      draw: d.createBindGroupLayout({ entries: [buf(0, 'read-only-storage', GPUShaderStage.VERTEX)] }),
    };
    const comp = (label: string, path: string, entryPoint: string, layout: GPUPipelineLayout, defines: Record<string, number>) =>
      d.createComputePipelineAsync({ label, layout, compute: { module: eng.shader(path, defines), entryPoint } });
    const shared = (l: GPUBindGroupLayout) => eng.pipelineLayout(eng.layouts.frame, none, this.fields.layout, l);
    const gm = eng.shader('render/ground/grass.wgsl');
    const sm = eng.shader('render/ground/grass.wgsl', { SHADOW: 1, STEP: SHADOW_STEP });
    const primitive: GPUPrimitiveState = { topology: 'triangle-list', cullMode: 'none' };
    const camera = (label: string, entryPoint: string) => d.createRenderPipelineAsync({
      label, layout: eng.pipelineLayout(eng.layouts.frame, none, lay.draw),
      vertex: { module: gm, entryPoint }, fragment: { module: gm, targets: GBUFFER_FORMATS.map((format) => ({ format })) },
      primitive, depthStencil: OPAQUE_DEPTH,
    });
    const [tiles, blades, finish, ...draws] = await Promise.all([
      comp('grass tiles', 'render/ground/grow.wgsl', 'tilesMain', shared(lay.tiles), { ...defs, TILES: 1 }),
      comp('grass blades', 'render/ground/grow.wgsl', 'bladesMain', shared(lay.blades), { ...defs, BLADES: 1 }),
      comp('grass finish', 'render/ground/finish.wgsl', 'main', eng.pipelineLayout(lay.finish), { ...defs, STEP: SHADOW_STEP }),
      camera('grass', 'vs'),
      camera('grass far', 'vsTiny'),
      d.createRenderPipelineAsync({
        label: 'grass shadow', layout: eng.pipelineLayout(eng.layouts.frame, eng.layouts.shadowPass, lay.draw),
        vertex: { module: sm }, primitive, depthStencil: OPAQUE_DEPTH,
      }),
    ]);
    this.compute = { tiles, blades, finish } as typeof this.compute;
    this.pipe = { blades: draws[0], tiny: draws[1], shadow: draws[2] };
    const group = (layout: GPUBindGroupLayout, ...bufs: GPUBuffer[]) => d.createBindGroup({ layout, entries: bufs.map((buffer, binding) => ({ binding, resource: { buffer } })) });
    this.groups = { tiles: group(lay.tiles, this.tiles), blades: group(lay.blades, this.tiles, this.args, this.blades, this.keep), finish: group(lay.finish, this.args, this.keep), draw: group(lay.draw, this.blades) };
  }

  /** Before the compute pass begins. */
  clear(encoder: GPUCommandEncoder) {
    encoder.copyBufferToBuffer(this.reset, 0, this.args, 0, 160);
    encoder.copyBufferToBuffer(this.reset, 160, this.tiles, 0, 16);
  }

  encode(pass: GPUComputePassEncoder) {
    pass.setPipeline(this.compute.tiles);
    pass.setBindGroup(2, this.fields.bind);
    pass.setBindGroup(3, this.groups.tiles);
    pass.dispatchWorkgroups(3, 3, 5);
    pass.setPipeline(this.compute.blades);
    pass.setBindGroup(3, this.groups.blades);
    pass.dispatchWorkgroupsIndirect(this.tiles, 0);
    pass.setPipeline(this.compute.finish);
    pass.setBindGroup(0, this.groups.finish);
    pass.dispatchWorkgroups(1);
    pass.setBindGroup(0, this.eng.bind.frame);
  }

  /** Tests only. */
  hidden = false;

  gbuffer(pass: GPURenderPassEncoder) {
    if (this.hidden) return;
    pass.setBindGroup(2, this.groups.draw);
    pass.setPipeline(this.pipe.blades);
    for (let i = 0; i < 3; i++) {
      pass.setIndexBuffer(this.index[i], 'uint32');
      pass.drawIndexedIndirect(this.args, i * 20);
    }
    pass.setPipeline(this.pipe.tiny);
    pass.drawIndirect(this.args, 60);
  }

  /** Only blades that are single leaves on the screen cast shadows. Further out the ground shading carries the occlusion. */
  shadow(pass: GPURenderPassEncoder, cascade: number) {
    if (cascade > 1 || this.hidden) return;
    pass.setBindGroup(2, this.groups.draw);
    pass.setIndexBuffer(this.shadowIndex, 'uint16');
    pass.setPipeline(this.pipe.shadow);
    for (const i of cascade === 0 ? [0, 1] : [1]) pass.drawIndexedIndirect(this.args, (4 + i) * 20);
  }
}
