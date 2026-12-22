/** Flowers, broad leaves and dwarf shrubs: real meshes (tools/blender/ground) scattered by plants.wgsl, drawn by plant.wgsl. */
import { GBUFFER_FORMATS, OPAQUE_DEPTH, type Engine } from '../../engine/engine';
import { loadPacked } from '../../engine/assets';
import type { Fields } from './fields';

interface Lod { first: number; count: number; base: number; vertices: number }
export interface PlantFile { vertices: number; indexOffset: number; indices: number; meshes: { name: string; height: number; size: number; lods: Lod[] }[] }

const FLOWERS = 9;
/** Room for instances per level of detail (multiples of 8, so that every list starts at a 256-byte offset). */
const ROOM = { flower: [320, 2400], leaves: [640, 4800], shrub: [96, 640, 2400], dots: 20_000 };
const BYTES = 32;

export class Plants {
  /** One indirect draw per mesh and level, then the dots. */
  args!: GPUBuffer;
  bins: { name: string; lod: number; cap: number; base: number; mesh?: Lod }[] = [];
  private reset!: GPUBuffer;
  private plants!: GPUBuffer;
  private vertices!: GPUBuffer;
  private indices!: GPUBuffer;
  private scatter!: GPUComputePipeline;
  private finish!: GPUComputePipeline;
  private pipe!: { mesh: GPURenderPipeline; dots: GPURenderPipeline; shadow: GPURenderPipeline };
  private groups!: { scatter: GPUBindGroup; finish: GPUBindGroup; draw: GPUBindGroup; dots: GPUBindGroup };

  private shown = false;
  file!: PlantFile;
  private layouts!: Record<'scatter' | 'finish' | 'draw' | 'dots', GPUBindGroupLayout>;
  private loading?: Promise<{ data: Uint8Array<ArrayBuffer>; about: PlantFile }>;

  constructor(private eng: Engine, private fields: Fields) {}

  /** Tests only: draws exactly these plants instead of a meadow. `rel` is camera-relative, `scale` 1 is the modelled size. */
  showcase(items: { name: string; lod: number; rel: [number, number, number]; scale: number; angle: number }[]) {
    this.shown = true;
    const args = new Uint32Array(this.bins.length * 5);
    this.bins.forEach((b, i) => {
      const mine = items.filter((t) => t.name === b.name && t.lod === b.lod);
      if (!b.mesh) return;
      args.set([b.mesh.count, mine.length, b.mesh.first, b.mesh.base, 0], i * 5);
      const m = this.file.meshes.find((f) => f.name === b.name)!;
      mine.forEach((t, k) => {
        const f = new Float32Array(8), u = new Uint32Array(f.buffer);
        f.set(t.rel);
        u[5] = Math.round((t.angle / (2 * Math.PI) + 0.5) * 1023) | (Math.round(m.height * t.scale * 1000) << 10) | (Math.round(m.size * t.scale * 1000) << 21);
        const c = [0.16, 0.24, 0.075].map((v) => Math.round(Math.sqrt(v) * 255));
        u[6] = c[0] | (c[1] << 8) | (c[2] << 16) | (255 << 24);
        u[7] = 128 | (128 << 8);
        this.eng.queue.writeBuffer(this.plants, (b.base + k) * BYTES, f);
      });
    });
    this.eng.queue.writeBuffer(this.reset, 0, args);
  }

  /** Meshes and the list of bins. */
  private load() {
    return (this.loading ??= loadPacked('records', '/ground/plants.bin.gz', { rank: 1 }).then(({ data, about }) => {
      const file: PlantFile = (this.file = about);
      let base = 0;
      const add = (name: string, lod: number, cap: number, mesh?: Lod) => { this.bins.push({ name, lod, cap, base, mesh }); base += cap; };
      file.meshes.forEach((m, i) => m.lods.forEach((l, q) => add(m.name, q, (i >= FLOWERS ? ROOM.shrub : i >= 7 ? ROOM.leaves : ROOM.flower)[q], l)));
      add('dots', 0, ROOM.dots);
      return { data, about: file };
    }));
  }

  async pipelines() {
    const { eng } = this;
    const d = eng.device;
    const C = GPUShaderStage.COMPUTE;
    const buf = (binding: number, type: GPUBufferBindingType, visibility: GPUShaderStageFlags = C) => ({ binding, visibility, buffer: { type } });
    const none = d.createBindGroupLayout({ entries: [] });
    const lay = (this.layouts = {
      scatter: d.createBindGroupLayout({ entries: [buf(0, 'read-only-storage'), buf(1, 'storage'), buf(2, 'storage')] }),
      finish: d.createBindGroupLayout({ entries: [buf(0, 'storage')] }),
      draw: d.createBindGroupLayout({ entries: [{ binding: 0, visibility: GPUShaderStage.VERTEX, buffer: { type: 'read-only-storage', hasDynamicOffset: true } }] }),
      dots: d.createBindGroupLayout({ entries: [buf(0, 'read-only-storage', GPUShaderStage.VERTEX)] }),
    });
    const { about: file } = await this.load();
    const wgslList = (v: number[], f = (x: number) => `${x}u`) => v.map(f).join(', ');
    const float = (x: number) => x.toFixed(5);
    const defs = {
      BINS: this.bins.length, CAPS: wgslList(this.bins.map((b) => b.cap)), BASES: wgslList(this.bins.map((b) => b.base)),
      HEIGHTS: wgslList(file.meshes.map((m) => m.height), float), SIZES: wgslList(file.meshes.map((m) => m.size), float),
    };
    const dotBase = this.bins.at(-1)!.base;
    const gm = eng.shader('render/ground/plant.wgsl', { DOT_BASE: dotBase });
    const sm = eng.shader('render/ground/plant.wgsl', { SHADOW: 1, DOT_BASE: dotBase });
    const buffers: GPUVertexBufferLayout[] = [{ arrayStride: 16, attributes: [
      { shaderLocation: 0, offset: 0, format: 'snorm16x4' }, { shaderLocation: 1, offset: 8, format: 'snorm8x4' }, { shaderLocation: 2, offset: 12, format: 'unorm8x4' }] }];
    const primitive: GPUPrimitiveState = { topology: 'triangle-list', cullMode: 'none' };
    const fragment = { module: gm, targets: GBUFFER_FORMATS.map((format) => ({ format })) };
    const [scatter, finish, mesh, dots, shadow] = await Promise.all([
      d.createComputePipelineAsync({ label: 'plants scatter', layout: eng.pipelineLayout(eng.layouts.frame, none, this.fields.layout, lay.scatter), compute: { module: eng.shader('render/ground/plants.wgsl', defs) } }),
      d.createComputePipelineAsync({ label: 'plants finish', layout: eng.pipelineLayout(lay.finish), compute: { module: eng.shader('render/ground/clamp.wgsl', { ...defs, DOTS: this.bins.length - 1 }) } }),
      d.createRenderPipelineAsync({ label: 'plants', layout: eng.pipelineLayout(eng.layouts.frame, none, lay.draw), vertex: { module: gm, entryPoint: 'vs', buffers }, fragment, primitive, depthStencil: OPAQUE_DEPTH }),
      d.createRenderPipelineAsync({ label: 'flower dots', layout: eng.pipelineLayout(eng.layouts.frame, none, lay.dots), vertex: { module: gm, entryPoint: 'vsDot' }, fragment, primitive, depthStencil: OPAQUE_DEPTH }),
      d.createRenderPipelineAsync({ label: 'plants shadow', layout: eng.pipelineLayout(eng.layouts.frame, eng.layouts.shadowPass, lay.draw), vertex: { module: sm, buffers }, primitive, depthStencil: OPAQUE_DEPTH }),
    ]);
    this.scatter = scatter; this.finish = finish;
    this.pipe = { mesh, dots, shadow };
  }

  async init(tiles: GPUBuffer) {
    const { eng } = this;
    const d = eng.device;
    const { data, about: file } = await this.load();
    this.vertices = eng.buffer('plant vertices', data.subarray(0, file.indexOffset), GPUBufferUsage.VERTEX);
    this.indices = eng.buffer('plant indices', data.subarray(file.indexOffset, file.indexOffset + file.indices * 2), GPUBufferUsage.INDEX);
    const S = GPUBufferUsage.STORAGE;
    this.plants = eng.buffer('plant instances', this.bins.reduce((n, b) => n + b.cap, 0) * BYTES, S);
    const args = new Uint32Array(this.bins.length * 5);
    this.bins.forEach((b, i) => args.set(b.mesh ? [b.mesh.count, 0, b.mesh.first, b.mesh.base, 0] : [0, 0, 0, 0, 0], i * 5));
    this.args = eng.buffer('plant args', args.byteLength, S | GPUBufferUsage.INDIRECT | GPUBufferUsage.COPY_SRC);
    this.reset = eng.buffer('plant args reset', args, GPUBufferUsage.COPY_SRC);
    const group = (layout: GPUBindGroupLayout, ...r: GPUBufferBinding[]) => d.createBindGroup({ layout, entries: r.map((resource, binding) => ({ binding, resource })) });
    const lay = this.layouts;
    const largest = Math.max(...this.bins.filter((b) => b.mesh).map((b) => b.cap));
    this.groups = {
      scatter: group(lay.scatter, { buffer: tiles }, { buffer: this.args }, { buffer: this.plants }), finish: group(lay.finish, { buffer: this.args }),
      draw: group(lay.draw, { buffer: this.plants, size: largest * BYTES }), dots: group(lay.dots, { buffer: this.plants }),
    };
  }

  clear(encoder: GPUCommandEncoder) {
    encoder.copyBufferToBuffer(this.reset, 0, this.args, 0, this.args.size);
  }

  encode(pass: GPUComputePassEncoder, tiles: GPUBuffer) {
    if (this.shown) return;
    pass.setPipeline(this.scatter);
    pass.setBindGroup(2, this.fields.bind);
    pass.setBindGroup(3, this.groups.scatter);
    pass.dispatchWorkgroupsIndirect(tiles, 0);
    pass.setPipeline(this.finish);
    pass.setBindGroup(0, this.groups.finish);
    pass.dispatchWorkgroups(1);
    pass.setBindGroup(0, this.eng.bind.frame);
  }

  private meshes(pass: GPURenderPassEncoder, which: (b: { name: string; lod: number }, i: number) => boolean) {
    pass.setVertexBuffer(0, this.vertices);
    pass.setIndexBuffer(this.indices, 'uint16');
    this.bins.forEach((b, i) => {
      if (!b.mesh || !which(b, i)) return;
      pass.setBindGroup(2, this.groups.draw, [b.base * BYTES]);
      pass.drawIndexedIndirect(this.args, i * 20);
    });
  }

  gbuffer(pass: GPURenderPassEncoder) {
    pass.setPipeline(this.pipe.mesh);
    this.meshes(pass, () => true);
    pass.setPipeline(this.pipe.dots);
    pass.setBindGroup(2, this.groups.dots);
    pass.drawIndirect(this.args, (this.bins.length - 1) * 20);
  }

  /** Near flowers into cascade 0, shrubs into the first three. */
  shadow(pass: GPURenderPassEncoder, cascade: number) {
    if (cascade > 2) return;
    pass.setPipeline(this.pipe.shadow);
    this.meshes(pass, (b, i) => (i < FLOWERS * 2 ? cascade === 0 && b.lod === 0 : b.lod >= cascade - 1));
  }
}
