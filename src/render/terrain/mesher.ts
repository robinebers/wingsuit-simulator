/**
 * Runs mesh.wgsl for chunks and keeps the results.
 *
 * A job writes its mesh and its own draw arguments into a slot, so the chunk can be drawn from there in the same frame. Later the
 * CPU learns the sizes and moves the mesh into a range of exactly the right size in the pools. Nothing waits for that: when the
 * GPU is busy the answer may come dozens of frames late, chunks just stay in their slots for longer. They also stay there when the
 * pools are full. A chunk that can be drawn remains drawable until the tree gives it up.
 */
import type { Engine } from '../../engine/engine';
import { clamp } from '../../engine/math';
import { State, voxelSize, type Chunk } from './lod';
import type { Resources } from './resources';

export const SLOTS = 192;
const BATCH = 16;
const BATCHES = SLOTS / BATCH;
const MAX_VERTICES = 6144;
const MAX_QUADS = 6144;
const MAX_EDGES = BATCH * 8192;
export const VERTEX_BYTES = 20;
export const QUAD_BYTES = 12;
/** Bytes per slot in the mesh buffer: draw arguments of every octant and of the whole chunk, then the counters. */
export const MESH_BYTES = 256;
const COUNTS = 45;
/** Sizes per job, see mesh.wgsl. */
const COLUMNS = 35 ** 2;
const GRID_WORDS = 3 * 35 ** 3 + 5 * 18 ** 3;
const LIST_WORDS = 2 * 10 ** 3 + 3 * MAX_VERTICES;
/** One uniform per batch: its number and its jobs. */
const BATCH_BYTES = 768;
/** Lists that are filled per batch. The passes over them are dispatched indirectly. */
const LISTS = 8;
/** ?readback=<ms> delays every readback, to see what a busy GPU does. */
const QUERY = new URLSearchParams(location.search);
const DELAY = Number(QUERY.get('readback') ?? 0);
/**
 * ?pool=<factor> shrinks the memory, to see what happens when it runs out. The most detailed places need 5 million vertices. Small
 * pictures need far less, so the pools start at half the size and grow once if that gets full.
 */
const CAPACITY = 6e6 * Number(QUERY.get('pool') ?? 1);
/** Bind group 1: which of the two dispatch buffers a pass may append to, and whether it works on the parents. */
const enum Lists { First, Second, FirstParents }
/** Entry points with that bind group and what they run over: workgroups for n jobs, or a list. */
const PASSES: [string, Lists, number | ((n: number) => [number, number])][] = [
  ['columnsMain', Lists.First, (n) => [Math.ceil(COLUMNS / 64), n]],
  ['bricksMain', Lists.First, (n) => [1, n]],
  ['cornersMain', Lists.Second, 0],
  ['scanMain', Lists.Second, 1],
  ['edgesMain', Lists.First, 4],
  ['placeMain', Lists.FirstParents, 3],
  ['placeMain', Lists.First, 2],
  ['argumentsMain', Lists.First, (n) => [n, 1]],
  ['quadsMain', Lists.First, 2],
];

/** First-fit allocator over a range of units. */
class Pool {
  private free: { at: number; size: number }[];
  used = 0;
  constructor(public size: number) {
    this.free = [{ at: 0, size }];
  }
  alloc(size: number): number {
    const i = this.free.findIndex((f) => f.size >= size);
    if (i < 0) return -1;
    const f = this.free[i];
    const at = f.at;
    f.at += size;
    f.size -= size;
    if (f.size === 0) this.free.splice(i, 1);
    this.used += size;
    return at;
  }
  release(at: number, size: number) {
    let lo = 0;
    let hi = this.free.length;
    while (lo < hi) {
      const m = (lo + hi) >> 1;
      if (this.free[m].at < at) lo = m + 1;
      else hi = m;
    }
    const next = this.free[lo];
    const prev = this.free[lo - 1];
    const joinsNext = next && at + size === next.at;
    const joinsPrev = prev && prev.at + prev.size === at;
    if (joinsPrev && joinsNext) {
      prev.size += size + next.size;
      this.free.splice(lo, 1);
    } else if (joinsPrev) prev.size += size;
    else if (joinsNext) {
      next.at = at;
      next.size += size;
    } else this.free.splice(lo, 0, { at, size });
    this.used -= size;
  }
  /** Doubles the size. */
  grow() {
    this.used += this.size;
    this.release(this.size, this.size);
    this.size *= 2;
  }
}

export interface MesherPipelines { layout: GPUBindGroupLayout; listLayout: GPUBindGroupLayout; pipelines: Map<string, GPUComputePipeline> }
export async function mesherPipelines(eng: Engine, ground: GPUBindGroupLayout, firstInstance: number): Promise<MesherPipelines> {
  const { device, layouts } = eng;
  const buffer = (binding: number, type: GPUBufferBindingType, hasDynamicOffset = false) => ({ binding, visibility: GPUShaderStage.COMPUTE, buffer: { type, hasDynamicOffset } });
  const layout = device.createBindGroupLayout({ label: 'terrain mesher', entries: [buffer(0, 'uniform', true), ...[1, 2, 3, 4, 5, 6].map((i) => buffer(i, 'storage'))] });
  const listLayout = device.createBindGroupLayout({ label: 'terrain lists', entries: [buffer(0, 'storage'), buffer(1, 'uniform')] });
  const module = eng.shader('render/terrain/mesh.wgsl', { MESH: true, BATCH, BATCHES, MAX_VERTICES, MAX_QUADS, MAX_EDGES, FIRST_INSTANCE: firstInstance });
  const all = eng.pipelineLayout(layouts.frame, listLayout, layout, ground);
  const names = [...new Set(PASSES.map(([entryPoint]) => entryPoint))];
  const pipelines = await Promise.all(names.map((entryPoint) => device.createComputePipelineAsync({ label: `terrain ${entryPoint}`, layout: all, compute: { module, entryPoint } })));
  return { layout, listLayout, pipelines: new Map(names.map((name, i) => [name, pipelines[i]])) };
}

export class Mesher {
  vertexBuffer!: GPUBuffer;
  indexBuffer!: GPUBuffer;
  readonly slotVertices: GPUBuffer;
  readonly slotIndices: GPUBuffer;
  /** Draw arguments and counters of every slot. */
  readonly slotArguments: GPUBuffer;
  readonly vertices = new Pool(Math.round(CAPACITY / 2));
  readonly quads = new Pool(Math.round(CAPACITY * 0.93 / 2));
  /** Largest mesh so far, to see how close the slot limits are. */
  largest = [0, 0];

  private pipelines: Map<string, GPUComputePipeline>;
  private bind: GPUBindGroup;
  private lists: GPUBindGroup[];
  private batches: GPUBuffer;
  /** Lengths of the lists, the lists and the lattices, see mesh.wgsl. */
  private work: GPUBuffer;
  /** Workgroups of the passes that run over lists 0 and 1, and over the others. */
  private dispatches: GPUBuffer[];
  private slots: number[] = Array.from({ length: SLOTS }, (_, i) => SLOTS - 1 - i);
  private readbacks: GPUBuffer[] = [];
  private started: Chunk[] = [];
  /** Meshed, but their sizes were not requested yet. */
  private unread: Chunk[] = [];
  /** Sizes known, waiting for room in the pools. */
  private sized: Chunk[] = [];
  private copies: { chunk: Chunk; slot: number }[] = [];
  private grown = false;
  /** The small pools, until the frame that copies out of them has been submitted. */
  private outgrown: GPUBuffer[] = [];
  /** GPU milliseconds and chunks of the last passes, older ones count less. Starts with a slow GPU. */
  private spent = 4;
  private made = 10;
  /** Without timestamps: how long a frame takes when nothing is meshed, and frames since something was. */
  private calm = 0;
  private quiet = 0;

  constructor(private eng: Engine, private res: Resources, { layout, listLayout, pipelines }: MesherPipelines) {
    this.pipelines = pipelines;
    const { device } = eng;
    const { STORAGE, COPY_SRC, COPY_DST, VERTEX, INDEX, INDIRECT } = GPUBufferUsage;
    const make = (label: string, size: number, usage: GPUBufferUsageFlags = STORAGE) => device.createBuffer({ label: `terrain ${label}`, size, usage });
    this.allocate();
    this.slotVertices = make('slot vertices', SLOTS * MAX_VERTICES * VERTEX_BYTES, STORAGE | VERTEX | COPY_SRC);
    this.slotIndices = make('slot indices', SLOTS * MAX_QUADS * QUAD_BYTES, STORAGE | INDEX | COPY_SRC);
    this.slotArguments = make('slot arguments', SLOTS * MESH_BYTES, STORAGE | INDIRECT | COPY_SRC);
    for (let i = 0; i < 3; i++) this.readbacks.push(make('sizes read', SLOTS * MESH_BYTES, GPUBufferUsage.MAP_READ | COPY_DST));
    this.batches = make('batches', BATCHES * BATCH_BYTES, GPUBufferUsage.UNIFORM | COPY_DST);
    this.work = make('mesher', (BATCHES * LISTS + BATCH * (LIST_WORDS + GRID_WORDS)) * 4, STORAGE | COPY_DST);
    this.dispatches = [0, 1].map(() => make('dispatches', BATCHES * LISTS * 16, STORAGE | INDIRECT | COPY_DST));

    const buffers = [
      make('columns', BATCH * COLUMNS * 40),
      this.work,
      make('edges', MAX_EDGES * 16),
      this.slotArguments, this.slotVertices, this.slotIndices,
    ];
    this.bind = device.createBindGroup({
      label: 'terrain mesher', layout,
      entries: [{ binding: 0, resource: { buffer: this.batches, size: BATCH_BYTES } }, ...buffers.map((buffer, i) => ({ binding: i + 1, resource: { buffer } }))],
    });
    this.lists = [[0, 0], [1, 0], [0, 1]].map(([second, parents]) => device.createBindGroup({
      label: 'terrain lists', layout: listLayout,
      entries: [{ binding: 0, resource: { buffer: this.dispatches[second] } }, { binding: 1, resource: { buffer: eng.buffer('terrain parents', new Uint32Array([parents, 0, 0, 0]), GPUBufferUsage.UNIFORM) } }],
    }));
  }

  private allocate() {
    const { device } = this.eng;
    const { VERTEX, INDEX, COPY_DST, COPY_SRC } = GPUBufferUsage;
    this.vertexBuffer = device.createBuffer({ label: 'terrain vertices', size: this.vertices.size * VERTEX_BYTES, usage: VERTEX | COPY_DST | COPY_SRC });
    this.indexBuffer = device.createBuffer({ label: 'terrain indices', size: this.quads.size * QUAD_BYTES, usage: INDEX | COPY_DST | COPY_SRC });
  }

  /** Slots that are still occupied. */
  get busy() {
    return SLOTS - this.slots.length;
  }

  /** How many chunks the GPU meshes in `ms` milliseconds. `dt` is the length of the last frame. */
  affords(ms: number, dt: number) {
    if (!this.eng.profiler.enabled) {
      // Meshing shows in the frames two or three later. When they get longer it was too much.
      if (this.quiet++ > 3) this.calm = this.calm ? this.calm + (dt - this.calm) * 0.1 : dt;
      else if (this.calm) this.spent = clamp(this.spent * (dt > this.calm * 1.3 + 1 ? 1.2 : 0.98), this.made * 0.05, this.made * 2);
    }
    return Math.max(1, Math.floor((ms * this.made) / this.spent));
  }

  /** Takes up to `budget` chunks off the list. They count as drawable from now on, encode() must follow in the same frame. */
  start(wanted: Chunk[], budget: number) {
    const n = Math.min(budget, this.slots.length, wanted.length);
    for (const c of wanted.splice(0, n)) {
      c.slot = this.slots.pop()!;
      c.state = State.Fresh;
      this.started.push(c);
    }
    return n;
  }

  /** Byte offset of the draw arguments of an octant, or of the whole chunk with 8. */
  argumentOffset(c: Chunk, octant: number) {
    return c.slot * MESH_BYTES + octant * 20;
  }

  encode(encoder: GPUCommandEncoder) {
    for (const b of this.outgrown.splice(0)) b.destroy();
    if (!this.grown && this.pressure > 0.8) {
      this.grown = true;
      this.outgrown = [this.vertexBuffer, this.indexBuffer];
      this.vertices.grow();
      this.quads.grow();
      this.allocate();
      const [vertices, indices] = this.outgrown;
      encoder.copyBufferToBuffer(vertices, 0, this.vertexBuffer, 0, vertices.size);
      encoder.copyBufferToBuffer(indices, 0, this.indexBuffer, 0, indices.size);
    }
    for (const { chunk: c, slot } of this.copies) {
      encoder.copyBufferToBuffer(this.slotVertices, slot * MAX_VERTICES * VERTEX_BYTES, this.vertexBuffer, c.vertex * VERTEX_BYTES, c.vertices * VERTEX_BYTES);
      encoder.copyBufferToBuffer(this.slotIndices, slot * MAX_QUADS * QUAD_BYTES, this.indexBuffer, c.quad * QUAD_BYTES, c.quads * QUAD_BYTES);
      this.slots.push(slot);
    }
    this.copies.length = 0;

    const work = this.started;
    const n = work.length;
    if (n) {
      this.started = [];
      this.unread.push(...work);
      const batches = Math.ceil(n / BATCH);
      const data = new Int32Array((batches * BATCH_BYTES) / 4);
      work.forEach((c, i) => {
        const v = voxelSize(c.level);
        const batch = Math.floor(i / BATCH);
        const at = (batch * BATCH_BYTES) / 4;
        data[at] = batch;
        data.set([c.x / v, c.y / v, c.z / v, c.level, c.slot, Math.floor((c.lo - c.y) / v) - 2, Math.ceil((c.hi - c.y) / v) + 2], at + 4 + (i % BATCH) * 8);
      });
      const { queue } = this.eng;
      queue.writeBuffer(this.batches, 0, data);
      queue.writeBuffer(this.work, 0, new Uint32Array(batches * LISTS));
      const empty = new Uint32Array(batches * LISTS * 4).map((_, i) => (i % 4 === 1 || i % 4 === 2 ? 1 : 0));
      for (const buffer of this.dispatches) queue.writeBuffer(buffer, 0, empty);
      this.quiet = 0;
      const learn = (ms: number) => {
        this.spent = this.spent * 0.9 + ms;
        this.made = this.made * 0.9 + n;
      };
      const pass = encoder.beginComputePass({ label: 'terrain mesh', timestampWrites: this.eng.profiler.pass('terrain mesh', learn) });
      pass.setBindGroup(0, this.eng.bind.frame);
      pass.setBindGroup(3, this.res.bind);
      for (let b = 0; b < batches; b++) {
        pass.setBindGroup(2, this.bind, [b * BATCH_BYTES]);
        for (const [entryPoint, lists, over] of PASSES) {
          pass.setPipeline(this.pipelines.get(entryPoint)!);
          pass.setBindGroup(1, this.lists[lists]);
          if (typeof over === 'number') pass.dispatchWorkgroupsIndirect(this.dispatches[over < 2 ? 0 : 1], (b * LISTS + over) * 16);
          else pass.dispatchWorkgroups(...over(Math.min(BATCH, n - b * BATCH)));
        }
      }
      pass.end();
    }
    if (this.unread.length && this.readbacks.length) this.readSizes(encoder);
  }

  /** Asks for the sizes of everything meshed since the last time. */
  private readSizes(encoder: GPUCommandEncoder) {
    const read = this.readbacks.pop()!;
    const chunks = this.unread;
    this.unread = [];
    encoder.copyBufferToBuffer(this.slotArguments, 0, read, 0, SLOTS * MESH_BYTES);
    // The engine submits in this same task, so a microtask runs after the submit.
    void Promise.resolve()
      .then(() => read.mapAsync(GPUMapMode.READ))
      .then(() => (DELAY ? new Promise((r) => setTimeout(r, DELAY)) : undefined))
      .then(() => {
        const counts = new Uint32Array(read.getMappedRange());
        for (const c of chunks) this.measure(c, counts.subarray((c.slot * MESH_BYTES) / 4 + COUNTS));
        read.unmap();
        this.readbacks.push(read);
      })
      .catch((e) => console.error('[terrain] mesh readback failed', e));
  }

  private measure(c: Chunk, counts: Uint32Array) {
    c.vertices = Math.min(counts[0], MAX_VERTICES);
    for (let o = 0; o < 8; o++) c.octants[o + 1] = Math.min(c.octants[o] + counts[1 + o], MAX_QUADS);
    c.quads = c.octants[8];
    const quads = counts.subarray(1, 9).reduce((a, b) => a + b, 0);
    this.largest = [Math.max(this.largest[0], counts[0]), Math.max(this.largest[1], quads)];
    if (counts[0] > MAX_VERTICES || quads > MAX_QUADS) console.warn(`[terrain] chunk too detailed: ${counts[0]} vertices, ${quads} quads at level ${c.level}`);
    this.sized.push(c);
  }

  /** Moves fresh chunks into the pools as far as there is room. Call first in a frame: it changes how chunks are drawn. */
  adopt(search: number) {
    this.sized = this.sized.filter((c) => {
      const slot = c.slot;
      if (search - c.used > 20) {
        c.state = State.New; // nobody needs it any more
      } else if (c.quads === 0) {
        // Nothing at this resolution. Finer levels may still find something here.
        c.vertices = 0;
        c.state = State.Stored;
      } else {
        const vertex = this.vertices.alloc(c.vertices);
        if (vertex < 0) return true;
        const quad = this.quads.alloc(c.quads);
        if (quad < 0) {
          this.vertices.release(vertex, c.vertices);
          return true;
        }
        c.vertex = vertex;
        c.quad = quad;
        c.state = State.Stored;
        c.slot = -1;
        this.copies.push({ chunk: c, slot });
        return false;
      }
      c.slot = -1;
      this.slots.push(slot);
      return false;
    });
  }

  /** 0 empty .. 1 full, the fuller of the two pools. */
  get pressure() {
    return Math.max(this.vertices.used / this.vertices.size, this.quads.used / this.quads.size);
  }

  free(c: Chunk) {
    if (c.quads) {
      this.vertices.release(c.vertex, c.vertices);
      this.quads.release(c.quad, c.quads);
    }
    c.state = State.New;
  }
}
