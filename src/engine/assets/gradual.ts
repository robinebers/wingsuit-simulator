import { type BlockFormat, BlockEncoder } from './bcn';
import { fillPipeline, mipSize, uniformBuffer } from './gpu';
import { reduce, reducer } from './mips';
import normals from './normals.wgsl?raw';
import type { Strips } from './pool';

/** Intermediate mips. Colour stays sRGB encoded in them, which spends the precision evenly. */
const CHAIN = 'rgba16float';
/** Rows per piece of GPU work: one workgroup, which is 8 blocks high. */
const ROWS = 32;
/** GPU milliseconds per million texels on an M1. Timestamps say how much faster or slower this device is. */
const COST = { upload: 2, reduce: 5, compress: { 'bc7-opaque': 0.35, bc7: 4.2, 'bc7-normals': 4.2, bc5: 8, bc4: 4 } };
/** GPU milliseconds per submit when nobody plays yet. Systems reset a GPU that is busy for too long. */
const BURST = 12;

export interface GradualOptions {
  format: BlockFormat;
  /** rgb is sRGB encoded: mips are made in linear light. */
  srgb: boolean;
  /** Pixels per side of every picture, or width and height. Multiples of 4. */
  size: number | [number, number];
  mips: number;
  /** The pictures repeat, so mips are filtered across the opposite edge. Default false. */
  wrap?: boolean;
}

/**
 * Where a picture goes. `x` and `y` are texels of the picture's own mip 0, multiples of 4 in all its mips. `mip` is the one its mip 0 fills. A picture
 * without mips may hold several `layers`, one below the other.
 */
export interface Place { layer?: number; layers?: number; x?: number; y?: number; mip?: number }

interface Job { picture: Strips; texture: GPUTexture; to: Required<Place>; done: () => void; fail: (e: unknown) => void }

/** The pipelines of a GradualEncoder. Made once per device, however often they are asked for. */
export const gradualPipelines = (device: GPUDevice, format: BlockFormat) => Promise.all([
  BlockEncoder.create(device, format),
  format === 'bc7-normals' ? fillPipeline(device, 'normals', normals, 'reduce', ['rgba16float', 'r32float', CHAIN]) : reducer(device, 'sharp', CHAIN),
]);

/** Compresses pictures while the game runs, a slice per frame. */
export class GradualEncoder {
  private jobs: Job[] = [];
  /** Where the first job is: mip, what happens to it, and the next row. */
  private mip = 0;
  private phase: 'upload' | 'reduce' | 'compress' = 'upload';
  private row = 0;
  private w: number;
  private h: number;
  private image: GPUTexture;
  private chain?: GPUTexture;
  /** `bc7-normals` only: mean normal and mean squared alpha of every mip, see normals.wgsl. */
  private means: GPUTexture[] = [];
  /** All blocks of a mip. They go to the texture in one copy, because Dawn clears a mip on the CPU before it is written in parts. */
  private blocks: GPUBuffer;
  private used: GPUBuffer[] = [];
  private clock?: Clock;
  private finishing?: Promise<void>;
  /** The commands of this call read the last picture. An upload would overtake them, so the next one has to wait until they are submitted. */
  private reading = false;

  private constructor(private device: GPUDevice, private encoder: BlockEncoder, private shrink: GPURenderPipeline, private o: GradualOptions) {
    const { size, mips } = o;
    [this.w, this.h] = typeof size === 'number' ? [size, size] : size;
    const usage = GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.RENDER_ATTACHMENT;
    this.image = device.createTexture({ label: 'gradual image', format: 'rgba8unorm', viewFormats: ['rgba8unorm-srgb'], size: [this.w, this.h], usage: usage | GPUTextureUsage.COPY_DST });
    const half = (label: string, format: GPUTextureFormat) => device.createTexture({ label, format, size: [mipSize(this.w, 1), mipSize(this.h, 1)], mipLevelCount: mips - 1, usage });
    if (mips > 1) {
      this.chain = half('gradual mips', CHAIN);
      if (o.format === 'bc7-normals') this.means = [half('gradual mean normals', 'rgba16float'), half('gradual mean alpha', 'r32float')];
    }
    this.blocks = encoder.createBuffer(this.w, this.h);
    if (device.features.has('timestamp-query')) this.clock = new Clock(device);
  }

  static async create(device: GPUDevice, o: GradualOptions): Promise<GradualEncoder> {
    return new GradualEncoder(device, ...(await gradualPipelines(device, o.format)), o);
  }

  /** Pictures that are not done. */
  get pending() { return this.jobs.length; }

  /** Resolves when every mip of the picture is in `texture`. Closes the strips. One picture at a time, the others queue. */
  add(picture: Strips, texture: GPUTexture, { layer = 0, layers = 1, x = 0, y = 0, mip = 0 }: Place = {}): Promise<void> {
    return new Promise((done, fail) => this.jobs.push({ picture, texture, to: { layer, layers, x, y, mip }, done, fail }));
  }

  /**
   * Records this frame's share of the work, about `ms` of GPU time at most. Called once per frame. Returns what is left of `ms`. With `must` it does a
   * piece even if none is small enough, or a slow GPU would never get anywhere.
   */
  encode(encoder: GPUCommandEncoder, ms: number, must = true): number {
    for (const b of this.used.splice(0)) b.destroy(); // of the last call, whose commands are on their way
    this.clock?.read();
    const all = ms;
    this.reading = false;
    while (this.jobs.length) {
      const cost = this.step(encoder, ms, must && ms === all);
      if (!cost) break;
      ms -= cost;
    }
    this.clock?.resolve(encoder);
    return Math.max(0, ms);
  }

  /** Does everything that is queued as fast as the GPU can, for pictures that somebody waits for. */
  finish(): Promise<void> {
    return (this.finishing ??= (async () => {
      while (this.jobs.length) {
        const encoder = this.device.createCommandEncoder({ label: 'gradual' });
        this.encode(encoder, BURST);
        this.device.queue.submit([encoder.finish()]);
        await this.device.queue.onSubmittedWorkDone();
      }
      this.finishing = undefined;
    })());
  }

  destroy() {
    for (const j of this.jobs.splice(0)) {
      for (const s of j.picture.strips) s.close();
      j.fail(new Error('The encoder was destroyed.'));
    }
    for (const r of [this.image, this.chain, ...this.means, this.blocks, ...this.used]) r?.destroy();
    this.clock?.destroy();
  }

  /** One piece of work that fits into `ms`, or the smallest one if it `must` do something. Returns its cost, 0 if none fits. */
  private step(encoder: GPUCommandEncoder, ms: number, must: boolean): number {
    const { mip, phase } = this;
    if (phase === 'upload' && this.reading) return 0;
    this.reading = phase !== 'upload';
    const j = this.jobs[0];
    const [w, h] = [mipSize(this.w, mip), mipSize(this.h, mip)];
    const cost = ((phase === 'compress' ? COST.compress[this.o.format] : COST[phase]) * w) / 1e6; // per row
    const row = phase === 'upload' ? cost : cost * pace;
    const unit = phase === 'upload' ? j.picture.strips[0].height : ROWS;
    const units = Math.max(must ? 1 : 0, Math.floor(ms / (row * unit)));
    if (!units) return 0;
    const y = this.row;
    const rows = Math.min(h - y, units * unit);
    this.row += rows;
    const last = this.row >= h;
    if (phase === 'upload') {
      for (let k = y; k < y + rows; k += unit) {
        const source = j.picture.strips.shift()!;
        this.device.queue.copyExternalImageToTexture({ source }, { texture: this.image, origin: [0, k] }, [w, source.height]);
        source.close();
      }
      if (last) this.next('compress');
    } else if (phase === 'reduce') {
      this.reduce(encoder, y, rows);
      if (last) this.next('compress');
    } else {
      this.used.push(this.encoder.compress(encoder, this.view(mip), { w, h, y, rows }, this.blocks, this.clock?.pass(cost * rows)));
      if (last) {
        const { layer, layers, x, y, mip: first } = j.to;
        this.encoder.copy(encoder, this.blocks, { texture: j.texture, mip: first + mip, layer, layers, x: x >> mip, y: y >> mip }, w, h);
        this.next('reduce');
        if (++this.mip === this.o.mips) {
          this.mip = 0;
          this.next('upload');
          this.jobs.shift();
          j.done();
        }
      }
    }
    return row * rows;
  }

  private next(phase: GradualEncoder['phase']) { this.phase = phase; this.row = 0; }

  private view(mip: number, of = this.chain!) { return mip ? of.createView({ baseMipLevel: mip - 1, mipLevelCount: 1 }) : this.image.createView(); }

  private reduce(encoder: GPUCommandEncoder, y: number, rows: number) {
    const { device, mip, shrink, o: { srgb, wrap } } = this;
    const [w, h] = [mipSize(this.w, mip), mipSize(this.h, mip)];
    const first = mip === 1;
    if (!this.means.length) {
      const source = first && srgb ? this.image.createView({ format: 'rgba8unorm-srgb' }) : this.view(mip - 1);
      const colour = srgb ? (first ? 'linear' : 'encoded') : undefined;
      const from: [number, number, number, number] = [0, 0, mipSize(this.w, mip - 1), mipSize(this.h, mip - 1)];
      this.used.push(reduce(device, encoder, shrink, { source, target: this.view(mip), from, to: [0, 0, w, h], rows: [y, rows], wrap, colour }, y > 0));
      return;
    }
    const uniform = uniformBuffer(device, 'normals', [first ? 1 : 0]);
    this.used.push(uniform);
    const pass = encoder.beginRenderPass({ colorAttachments: [...this.means, this.chain!].map((t) => ({ view: this.view(mip, t), loadOp: y ? 'load' : 'clear', storeOp: 'store' })) });
    pass.setPipeline(shrink);
    pass.setBindGroup(0, device.createBindGroup({
      layout: shrink.getBindGroupLayout(0),
      entries: [...(first ? [this.view(0), this.view(0)] : this.means.map((t) => this.view(mip - 1, t))), { buffer: uniform }].map((resource, binding) => ({ binding, resource })),
    }));
    pass.setScissorRect(0, y, w, rows);
    pass.draw(3);
    pass.end();
  }
}

/** Time that work takes here in proportion to an M1. All encoders learn it together. */
let pace = 1;

/** Finds it out with timestamps. */
class Clock {
  private set: GPUQuerySet;
  private resolved: GPUBuffer;
  private result: GPUBuffer;
  private state: 'free' | 'recorded' | 'reading' = 'free';
  /** Milliseconds that the measured pass takes on an M1. */
  private expected = 0;

  constructor(device: GPUDevice) {
    this.set = device.createQuerySet({ type: 'timestamp', count: 2 });
    this.resolved = device.createBuffer({ size: 16, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC });
    this.result = device.createBuffer({ size: 16, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
  }

  /** Measures the first pass that is long enough for the coarse clock of a browser. */
  pass(expected: number): GPUComputePassTimestampWrites | undefined {
    if (this.expected || expected < 0.3) return undefined;
    this.expected = expected;
    return { querySet: this.set, beginningOfPassWriteIndex: 0, endOfPassWriteIndex: 1 };
  }

  resolve(encoder: GPUCommandEncoder) {
    if (!this.expected || this.state !== 'free') return;
    encoder.resolveQuerySet(this.set, 0, 2, this.resolved, 0);
    encoder.copyBufferToBuffer(this.resolved, 0, this.result, 0, 16);
    this.state = 'recorded';
  }

  /** In a frame after the measured one, when its commands have been submitted. */
  read() {
    if (this.state !== 'recorded') return;
    this.state = 'reading';
    this.result.mapAsync(GPUMapMode.READ).then(() => {
      const [begin, end] = new BigUint64Array(this.result.getMappedRange());
      this.result.unmap();
      const now = Number(end - begin) / 1e6 / this.expected;
      if (now > 0) pace += (Math.min(now, 4) - pace) * 0.2;
      this.expected = 0;
      this.state = 'free';
    }).catch(() => {});
  }

  destroy() { for (const r of [this.set, this.resolved, this.result]) r.destroy(); }
}
