/** Loose rock and broken snow: scans in four levels of detail (tools/blender/ground), scattered by stones.wgsl, drawn by rock.wgsl. */
import { GBUFFER_FORMATS, OPAQUE_DEPTH, type Engine } from '../../engine/engine';
import { type FinerSet, finerSampler, loadLayerArray, loadPacked } from '../../engine/assets';
import type { Fields } from './fields';

interface Lod { first: number; count: number; base: number; vertices: number }
interface RockFile { scale: number; vertices: number; indexOffset: number; indices: number; shapes: { name: string; kind: 'angular' | 'round' | 'snow'; box: number[]; lods: Lod[] }[] }

/** Room per shape for four levels of detail and the shadow list. Multiples of 8 keep dynamic offsets aligned. */
const CAPS = [24, 192, 1408, 3584, 832];
const LISTS = CAPS.length;
const STARTS = CAPS.map((_, i) => CAPS.slice(0, i).reduce((a, b) => a + b, 0));
const PER_SHAPE = CAPS.reduce((a, b) => a + b);
const BYTES = 32;
const MAX_TILES = 3000;
/** Shadows are drawn with the third level. */
const SHADOW_LOD = 2;

export class Rocks {
  args!: GPUBuffer;
  file!: RockFile;
  private tiles!: GPUBuffer;
  private reset!: GPUBuffer;
  private rocks!: GPUBuffer;
  private vertices!: GPUBuffer;
  private indices!: GPUBuffer;
  private compute!: { tiles: GPUComputePipeline; stones: GPUComputePipeline; finish: GPUComputePipeline };
  private pipe!: { solid: GPURenderPipeline; fading: GPURenderPipeline; shadow: GPURenderPipeline };
  private groups!: { tiles: GPUBindGroup; stones: GPUBindGroup; finish: GPUBindGroup; draw: GPUBindGroup; shadow: GPUBindGroup };
  private shown = false;
  private layouts!: Record<'tiles' | 'stones' | 'finish' | 'draw' | 'shadow', GPUBindGroupLayout>;
  private loading?: Promise<{ data: Uint8Array<ArrayBuffer>; about: RockFile }>;

  constructor(private eng: Engine, private fields: Fields) {}

  private load() {
    return (this.loading ??= loadPacked('records', '/ground/rocks.bin.gz', { rank: 1 }));
  }

  async pipelines() {
    const { eng } = this;
    const d = eng.device;
    const C = GPUShaderStage.COMPUTE, V = GPUShaderStage.VERTEX, F = GPUShaderStage.FRAGMENT;
    const buf = (binding: number, type: GPUBufferBindingType) => ({ binding, visibility: C, buffer: { type } });
    const none = d.createBindGroupLayout({ entries: [] });
    const list: GPUBindGroupLayoutEntry = { binding: 0, visibility: V | F, buffer: { type: 'read-only-storage', hasDynamicOffset: true } };
    const tex = (binding: number): GPUBindGroupLayoutEntry => ({ binding, visibility: F, texture: { viewDimension: '2d-array' } });
    const lay = (this.layouts = {
      tiles: d.createBindGroupLayout({ entries: [buf(0, 'storage')] }),
      stones: d.createBindGroupLayout({ entries: [buf(0, 'read-only-storage'), buf(1, 'storage'), buf(2, 'storage')] }),
      finish: d.createBindGroupLayout({ entries: [buf(0, 'storage')] }),
      draw: d.createBindGroupLayout({ entries: [list, tex(1), tex(2), { binding: 3, visibility: F, buffer: { hasDynamicOffset: true } }, { binding: 4, visibility: F, sampler: {} }] }),
      shadow: d.createBindGroupLayout({ entries: [list] }),
    });
    const file: RockFile = (await this.load()).about;
    const n = file.shapes.length;
    const kinds = (k: string) => file.shapes.filter((s) => s.kind === k).length;
    const text = (v: number[]) => v.map((x) => `${x}u`).join(', ');
    const defs = { SHAPES: n, ANGULAR: kinds('angular'), ROUND: kinds('round'), LISTS, CAPS: text(CAPS), STARTS: text(STARTS), PER_SHAPE };
    const shared = (l: GPUBindGroupLayout) => eng.pipelineLayout(eng.layouts.frame, none, this.fields.layout, l);
    const comp = (label: string, path: string, entryPoint: string, layout: GPUPipelineLayout, define: Record<string, string | number>) =>
      d.createComputePipelineAsync({ label, layout, compute: { module: eng.shader(path, define), entryPoint } });
    const gm = eng.shader('render/ground/rock.wgsl'), sm = eng.shader('render/ground/rock.wgsl', { SHADOW: 1 });
    const buffers: GPUVertexBufferLayout[] = [{ arrayStride: 8, attributes: [{ shaderLocation: 0, offset: 0, format: 'snorm16x4' }] }];
    const primitive: GPUPrimitiveState = { topology: 'triangle-list', cullMode: 'back' };
    const draw = (label: string, FADES: number) => d.createRenderPipelineAsync({
      label, layout: eng.pipelineLayout(eng.layouts.frame, none, lay.draw), vertex: { module: gm, buffers },
      fragment: { module: gm, constants: { FADES }, targets: GBUFFER_FORMATS.map((format) => ({ format })) }, primitive, depthStencil: OPAQUE_DEPTH,
    });
    const [tiles, stones, finish, solid, fading, shadow] = await Promise.all([
      comp('rock tiles', 'render/ground/stones.wgsl', 'tilesMain', shared(lay.tiles), { ...defs, TILES: 1 }),
      comp('rock stones', 'render/ground/stones.wgsl', 'stonesMain', shared(lay.stones), { ...defs, STONES: 1 }),
      comp('rock finish', 'render/ground/clamp.wgsl', 'main', eng.pipelineLayout(lay.finish), { BINS: n * LISTS, CAPS: text(file.shapes.flatMap(() => CAPS)) }),
      draw('rocks', 0), draw('rocks fading', 1),
      d.createRenderPipelineAsync({ label: 'rocks shadow', layout: eng.pipelineLayout(eng.layouts.frame, eng.layouts.shadowPass, lay.shadow), vertex: { module: sm, buffers }, primitive, depthStencil: OPAQUE_DEPTH }),
    ]);
    this.compute = { tiles, stones, finish };
    this.pipe = { solid, fading, shadow };
  }

  async init() {
    const { eng } = this;
    const d = eng.device;
    const { data, about } = await this.load(), file: RockFile = about;
    this.file = file;
    const n = file.shapes.length;
    const names = (k: string) => file.shapes.map((_, i) => `rock_${k}_${i}.avif`);
    const finer: FinerSet = { order: 15.5, mip: 3 };
    const [normals, colors] = await Promise.all([
      loadLayerArray(d, names('n'), { kind: 'detail-height', size: 1024, wrap: false, base: '/ground/', rank: 1, label: 'rock normals', finer }),
      loadLayerArray(d, names('c'), { kind: 'detail-height', size: 512, wrap: false, base: '/ground/', rank: 1, label: 'rock colours', finer }),
    ]);
    const S = GPUBufferUsage.STORAGE, I = GPUBufferUsage.INDIRECT;
    this.vertices = eng.buffer('rock vertices', data.subarray(0, file.indexOffset), GPUBufferUsage.VERTEX);
    this.indices = eng.buffer('rock indices', data.subarray(file.indexOffset, file.indexOffset + file.indices * 2), GPUBufferUsage.INDEX);
    // Every list is bound as a window of the longest one, so the last window needs room behind it.
    this.rocks = eng.buffer('rock instances', (n * PER_SHAPE + Math.max(...CAPS)) * BYTES, S);
    this.tiles = eng.buffer('rock tiles', 16 + MAX_TILES * 16, S | I);
    const args = new Uint32Array(n * LISTS * 5);
    file.shapes.forEach((s, i) => CAPS.forEach((_, k) => { const l = s.lods[k < 4 ? k : SHADOW_LOD]; args.set([l.count, 0, l.first, l.base, 0], (i * LISTS + k) * 5); }));
    this.args = eng.buffer('rock args', args.byteLength, S | I | GPUBufferUsage.COPY_SRC);
    this.reset = eng.buffer('rock args reset', new Uint32Array([...args, 0, 1, 1, 0]), GPUBufferUsage.COPY_SRC);
    const layers = new Uint32Array(n * 64);
    for (let i = 0; i < n; i++) layers[i * 64] = i;
    const shape = eng.buffer('rock shapes', layers, GPUBufferUsage.UNIFORM);
    const lay = this.layouts;
    const group = (layout: GPUBindGroupLayout, ...r: GPUBindingResource[]) => d.createBindGroup({ layout, entries: r.map((resource, binding) => ({ binding, resource })) });
    const view = (t: GPUTexture) => t.createView({ dimension: '2d-array' });
    const window = { buffer: this.rocks, size: Math.max(...CAPS) * BYTES };
    const draw = (mip: number) => group(lay.draw, window, view(normals), view(colors), { buffer: shape, size: 16 }, finerSampler(d, mip));
    this.groups = {
      tiles: group(lay.tiles, { buffer: this.tiles }), stones: group(lay.stones, { buffer: this.tiles }, { buffer: this.args }, { buffer: this.rocks }),
      finish: group(lay.finish, { buffer: this.args }), draw: draw(finer.mip), shadow: group(lay.shadow, window),
    };
    finer.onFiner = (mip) => { this.groups.draw = draw(mip); };
  }

  clear(encoder: GPUCommandEncoder) {
    encoder.copyBufferToBuffer(this.reset, 0, this.args, 0, this.args.size);
    encoder.copyBufferToBuffer(this.reset, this.args.size, this.tiles, 0, 16);
  }

  encode(pass: GPUComputePassEncoder) {
    if (this.shown) return;
    pass.setPipeline(this.compute.tiles);
    pass.setBindGroup(2, this.fields.bind);
    pass.setBindGroup(3, this.groups.tiles);
    pass.dispatchWorkgroups(3, 3, 6);
    pass.setPipeline(this.compute.stones);
    pass.setBindGroup(3, this.groups.stones);
    pass.dispatchWorkgroupsIndirect(this.tiles, 0);
    pass.setPipeline(this.compute.finish);
    pass.setBindGroup(0, this.groups.finish);
    pass.dispatchWorkgroups(1);
    pass.setBindGroup(0, this.eng.bind.frame);
  }

  gbuffer(pass: GPURenderPassEncoder) {
    pass.setVertexBuffer(0, this.vertices);
    pass.setIndexBuffer(this.indices, 'uint16');
    // Only the two far levels can be fading out, so only they pay for discard.
    for (let k = 0; k < 4; k++) {
      if (k === 0) pass.setPipeline(this.pipe.solid);
      if (k === 2) pass.setPipeline(this.pipe.fading);
      for (let i = 0; i < this.file.shapes.length; i++) {
        pass.setBindGroup(2, this.groups.draw, [(i * PER_SHAPE + STARTS[k]) * BYTES, i * 256]);
        pass.drawIndexedIndirect(this.args, (i * LISTS + k) * 20);
      }
    }
  }

  shadow(pass: GPURenderPassEncoder, cascade: number) {
    if (cascade > 2) return;
    pass.setPipeline(this.pipe.shadow);
    pass.setVertexBuffer(0, this.vertices);
    pass.setIndexBuffer(this.indices, 'uint16');
    for (let i = 0; i < this.file.shapes.length; i++) {
      pass.setBindGroup(2, this.groups.shadow, [(i * PER_SHAPE + STARTS[4]) * BYTES]);
      pass.drawIndexedIndirect(this.args, (i * LISTS + 4) * 20);
    }
  }

  /** Tests only: draws exactly these stones. `rel` is camera-relative. */
  showcase(items: { shape: number; lod: number; rel: [number, number, number]; size: number; angle: number; tint: [number, number, number] }[]) {
    this.shown = true;
    const args = new Uint32Array(this.file.shapes.length * LISTS * 5);
    this.file.shapes.forEach((s, i) => CAPS.forEach((_, k) => {
      const l = s.lods[k < 4 ? k : SHADOW_LOD], mine = items.filter((t) => t.shape === i && (k === 4 || t.lod === k));
      args.set([l.count, mine.length, l.first, l.base, 0], (i * LISTS + k) * 5);
      mine.forEach((t, j) => {
        const f = new Float32Array(8), u = new Uint32Array(f.buffer), h = new Int16Array(f.buffer);
        f.set(t.rel);
        u[3] = float16(t.size / 2) | (this.file.shapes[i].kind === 'snow' ? 1 << 24 : 0);
        h.set([0, Math.round(Math.sin(t.angle / 2) * 32767), 0, Math.round(Math.cos(t.angle / 2) * 32767)], 8);
        t.tint.forEach((c, m) => { u[6] |= Math.round(Math.sqrt(c) * 255) << (8 * m); });
        u[7] = 128 | (128 << 8) | (255 << 24);
        this.eng.queue.writeBuffer(this.rocks, (i * PER_SHAPE + STARTS[k] + j) * BYTES, f);
      });
    }));
    this.eng.queue.writeBuffer(this.reset, 0, args);
  }
}

function float16(v: number) {
  const f = new Float32Array([v]), x = new Uint32Array(f.buffer)[0];
  const e = ((x >> 23) & 255) - 112;
  return e <= 0 ? 0 : (e << 10) | ((x >> 13) & 1023);
}
