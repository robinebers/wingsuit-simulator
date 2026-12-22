/**
 * Runs mesh.wgsl for chunks and keeps the results.
 *
 * A job writes its mesh and its own draw arguments into a slot, so the chunk can be drawn from there in the same frame. Later the
 * CPU learns the sizes and moves the mesh into a range of exactly the right size in the pools. Nothing waits for that: when the
 * GPU is busy the answer may come dozens of frames late, chunks just stay in their slots for longer. They also stay there when the
 * pools are full. A chunk that can be drawn remains drawable until the tree gives it up.
 */
import type { Engine } from '../../engine/engine';
import { State, voxelSize, type Chunk } from './lod';
import type { Resources } from './resources';

export const SLOTS = 512;
const BATCH = 32;
const MAX_VERTICES = 7168;
const MAX_QUADS = 7168;
export const VERTEX_BYTES = 20;
const QUAD_BYTES = 12;
/** Words per job in the count buffer: vertices, quads per octant, cursors. */
const COUNTS = 17;
/** Bytes per job in the argument buffer: every octant and the whole chunk. */
const ARGUMENTS = 9 * 20;
const FINE = 33 ** 3;
/** ?readback=<ms> delays every readback, to see what a busy GPU does. */
const QUERY = new URLSearchParams(location.search);
const DELAY = Number(QUERY.get('readback') ?? 0);
/** ?pool=<factor> shrinks the memory, to see what happens when it runs out. */
const CAPACITY = Math.round((7 << 20) * Number(QUERY.get('pool') ?? 1));
/** Entry points with invocations per job and grids (the chunk's own and its parent's). */
const PASSES: [string, number, number][] = [
  ['columnsMain', 34 ** 2, 2], ['cornersMain', 34 ** 3, 2], ['placeMain', FINE, 2], ['emitMain', FINE, 1],
  ['countMain', 32 ** 3, 1], ['argumentsMain', 1, 1], ['quadsMain', 32 ** 3, 1],
];

/** First-fit allocator over a range of units. */
class Pool {
  private free: { at: number; size: number }[];
  used = 0;
  constructor(readonly size: number) {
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
}

export interface MesherPipelines { layout: GPUBindGroupLayout; pipelines: GPUComputePipeline[] }
export async function mesherPipelines(eng: Engine, ground: GPUBindGroupLayout, firstInstance: number): Promise<MesherPipelines> {
  const { device, layouts } = eng;
  const layout = device.createBindGroupLayout({
    label: 'terrain mesher',
    entries: [
      { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { hasDynamicOffset: true } },
      ...Array.from({ length: 9 }, (_, i) => ({ binding: i + 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: i === 0 ? 'read-only-storage' : 'storage' } as const })),
    ],
  });
  const module = eng.shader('render/terrain/mesh.wgsl', { MESH: true, MAX_VERTICES, MAX_QUADS, FIRST_INSTANCE: firstInstance });
  const all = eng.pipelineLayout(layouts.frame, device.createBindGroupLayout({ entries: [] }), layout, ground);
  return { layout, pipelines: await Promise.all(PASSES.map(([entryPoint]) => device.createComputePipelineAsync({ label: `terrain ${entryPoint}`, layout: all, compute: { module, entryPoint } }))) };
}

export class Mesher {
  readonly vertexBuffer: GPUBuffer;
  readonly indexBuffer: GPUBuffer;
  readonly slotVertices: GPUBuffer;
  readonly slotIndices: GPUBuffer;
  readonly slotArguments: GPUBuffer;
  readonly vertices = new Pool(CAPACITY);
  readonly quads = new Pool(CAPACITY);
  /** Largest mesh so far, to see how close the slot limits are. */
  largest = [0, 0];

  private pipelines: GPUComputePipeline[] = [];
  private bind: GPUBindGroup;
  private counts: GPUBuffer;
  private jobs: GPUBuffer;
  private slots: number[] = Array.from({ length: SLOTS }, (_, i) => SLOTS - 1 - i);
  private readbacks: GPUBuffer[] = [];
  private started: Chunk[] = [];
  /** Meshed, but their sizes were not requested yet. */
  private unread: Chunk[] = [];
  /** Sizes known, waiting for room in the pools. */
  private sized: Chunk[] = [];
  private copies: { chunk: Chunk; slot: number }[] = [];

  constructor(private eng: Engine, private res: Resources, { layout, pipelines }: MesherPipelines) {
    this.pipelines = pipelines;
    const { device } = eng;
    const { STORAGE, COPY_SRC, COPY_DST, VERTEX, INDEX, INDIRECT } = GPUBufferUsage;
    const make = (label: string, size: number, usage: GPUBufferUsageFlags = STORAGE) => device.createBuffer({ label: `terrain ${label}`, size, usage });
    const readable = QUERY.get('terrain') === 'test' ? COPY_SRC : 0; // tools/tests/terrain/seams.mjs
    this.vertexBuffer = make('vertices', this.vertices.size * VERTEX_BYTES, VERTEX | COPY_DST | readable);
    this.indexBuffer = make('indices', this.quads.size * QUAD_BYTES, INDEX | COPY_DST | readable);
    this.slotVertices = make('slot vertices', SLOTS * MAX_VERTICES * VERTEX_BYTES, STORAGE | VERTEX | COPY_SRC);
    this.slotIndices = make('slot indices', SLOTS * MAX_QUADS * QUAD_BYTES, STORAGE | INDEX | COPY_SRC);
    this.slotArguments = make('slot arguments', SLOTS * ARGUMENTS, STORAGE | INDIRECT | readable);
    this.counts = make('counts', SLOTS * COUNTS * 4, STORAGE | COPY_SRC);
    this.jobs = make('jobs', SLOTS * 32, STORAGE | COPY_DST);
    const batches = eng.buffer('terrain batches', new Uint32Array((SLOTS / BATCH) * 64).map((_, i) => (i % 64 ? 0 : (i / 64) * BATCH)), GPUBufferUsage.UNIFORM);
    for (let i = 0; i < 3; i++) this.readbacks.push(make('counts read', SLOTS * COUNTS * 4, GPUBufferUsage.MAP_READ | COPY_DST));

    const buffers = [
      this.jobs,
      make('columns', BATCH * (34 ** 2 + 18 ** 2) * 40),
      make('corners', BATCH * (34 ** 3 + 18 ** 3) * 4),
      make('cells', BATCH * (FINE + 17 ** 3) * 16),
      make('cell index', BATCH * FINE * 4),
      this.counts, this.slotVertices, this.slotIndices, this.slotArguments,
    ];
    this.bind = device.createBindGroup({
      label: 'terrain mesher', layout,
      entries: [{ binding: 0, resource: { buffer: batches, size: 16 } }, ...buffers.map((buffer, i) => ({ binding: i + 1, resource: { buffer } }))],
    });
  }

  /** Slots that are still occupied. */
  get busy() {
    return SLOTS - this.slots.length;
  }

  /** Takes up to `budget` chunks. They count as drawable from now on, encode() must follow in the same frame. */
  start(wanted: { chunk: Chunk }[], budget: number) {
    const n = Math.min(budget, this.slots.length, wanted.length);
    for (let i = 0; i < n; i++) {
      const c = wanted[i].chunk;
      c.slot = this.slots.pop()!;
      c.state = State.Fresh;
      this.started.push(c);
    }
    return Math.max(0, n);
  }

  /** Byte offset of the draw arguments of an octant, or of the whole chunk with 8. */
  argumentOffset(c: Chunk, octant: number) {
    return c.slot * ARGUMENTS + octant * 20;
  }

  encode(encoder: GPUCommandEncoder) {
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
      const data = new Int32Array(n * 8);
      work.forEach((c, i) => {
        const v = voxelSize(c.level);
        data.set([c.x / v, c.y / v, c.z / v, c.level, c.slot], i * 8);
      });
      this.eng.queue.writeBuffer(this.jobs, 0, data);
      const pass = encoder.beginComputePass({ label: 'terrain mesh', timestampWrites: this.eng.profiler.pass('terrain mesh') });
      pass.setBindGroup(0, this.eng.bind.frame);
      pass.setBindGroup(3, this.res.bind);
      for (let b = 0; b * BATCH < n; b++) {
        pass.setBindGroup(2, this.bind, [b * 256]);
        PASSES.forEach(([, invocations, grids], i) => {
          pass.setPipeline(this.pipelines[i]);
          pass.dispatchWorkgroups(Math.ceil(invocations / 64), Math.min(BATCH, n - b * BATCH), grids);
        });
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
    encoder.copyBufferToBuffer(this.counts, 0, read, 0, SLOTS * COUNTS * 4);
    // The engine submits in this same task, so a microtask runs after the submit.
    void Promise.resolve()
      .then(() => read.mapAsync(GPUMapMode.READ))
      .then(() => (DELAY ? new Promise((r) => setTimeout(r, DELAY)) : undefined))
      .then(() => {
        const counts = new Uint32Array(read.getMappedRange());
        for (const c of chunks) this.measure(c, counts.subarray(c.slot * COUNTS, (c.slot + 1) * COUNTS));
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
  adopt(frame: number) {
    this.sized = this.sized.filter((c) => {
      const slot = c.slot;
      if (frame - c.used > 60) {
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
