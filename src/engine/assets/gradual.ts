import { type BlockFormat, BlockEncoder } from './bcn';
import { fillPipeline, mipSize } from './gpu';
import { reduce, reducer } from './mips';
import normals from './normals.wgsl?raw';
import type { Strips } from './pool';

/** Intermediate mips. Colour stays sRGB encoded in them, which spends the precision evenly. */
const CHAIN = 'rgba16float';
/** Rows per piece of GPU work: one workgroup, which is 8 blocks high. */
const ROWS = 32;
/** GPU milliseconds per million texels on an M1. Timestamps say how much faster or slower this device is. */
const COST = { upload: 2, reduce: 5, compress: { 'bc7-opaque': 9, bc7: 30, 'bc7-normals': 32, bc5: 8, 'bc5-ba': 8, bc4: 4 } };

export interface GradualOptions {
  format: BlockFormat;
  /** rgb is sRGB encoded: mips are made in linear light. */
  srgb: boolean;
  /** Pixels per side of every picture, a multiple of 4. */
  size: number;
  mips: number;
  /** The pictures repeat, so mips are filtered across the opposite edge. Default false. */
  wrap?: boolean;
}

interface Job { picture: Strips; texture: GPUTexture; layer: number; first: number; done: () => void }

/** Compresses pictures while the game runs, a slice per frame. */
export class GradualEncoder {
  private jobs: Job[] = [];
  /** Where the first job is: mip, what happens to it, and the next row. */
  private mip = 0;
  private phase: 'upload' | 'reduce' | 'compress' = 'upload';
  private row = 0;
  private image: GPUTexture;
  private chain?: GPUTexture;
  /** `bc7-normals` only: mean normal and mean squared alpha of every mip, see normals.wgsl. */
  private means: GPUTexture[] = [];
  /** All blocks of a mip. They go to the texture in one copy, because Dawn clears a mip on the CPU before it is written in parts. */
  private blocks: GPUBuffer;
  private used: GPUBuffer[] = [];
  private clock?: Clock;

  private constructor(private device: GPUDevice, private encoder: BlockEncoder, private pipes: GPURenderPipeline[], private o: GradualOptions) {
    const { size, mips } = o;
    const usage = GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.RENDER_ATTACHMENT;
    this.image = device.createTexture({ label: 'gradual image', format: 'rgba8unorm', viewFormats: ['rgba8unorm-srgb'], size: [size, size], usage: usage | GPUTextureUsage.COPY_DST });
    const half = (label: string, format: GPUTextureFormat) => device.createTexture({ label, format, size: [mipSize(size, 1), mipSize(size, 1)], mipLevelCount: mips - 1, usage });
    if (mips > 1) {
      this.chain = half('gradual mips', CHAIN);
      if (o.format === 'bc7-normals') this.means = [half('gradual mean normals', 'rgba16float'), half('gradual mean alpha', 'r32float')];
    }
    this.blocks = encoder.createBuffer(size, size);
    if (device.features.has('timestamp-query')) this.clock = new Clock(device);
  }

  static async create(device: GPUDevice, o: GradualOptions): Promise<GradualEncoder> {
    const formats: GPUTextureFormat[] = ['rgba16float', 'r32float', CHAIN];
    const [encoder, ...pipes] = await Promise.all([
      BlockEncoder.create(device, o.format),
      ...(o.format === 'bc7-normals' ? [true, false].map((FIRST) => fillPipeline(device, 'normals', normals, 'reduce', formats, { FIRST }))
        : [reducer(device, 'sharp', CHAIN, o.srgb ? { ENCODE: true } : {}), reducer(device, 'sharp', CHAIN, o.srgb ? { DECODE: true, ENCODE: true } : {})]),
    ]);
    return new GradualEncoder(device, encoder, pipes, o);
  }

  /** Pictures that are not done. */
  get pending() { return this.jobs.length; }

  /**
   * Resolves when every mip of the picture is in `layer` of `texture`, from its mip `first` on. Closes the strips. One picture at a time,
   * the others queue.
   */
  add(picture: Strips, texture: GPUTexture, layer: number, first = 0): Promise<void> {
    return new Promise((done) => this.jobs.push({ picture, texture, layer, first, done }));
  }

  /** Records this frame's share of the work, about `ms` of GPU time at most. Called once per frame. Returns what is left of `ms`. */
  encode(encoder: GPUCommandEncoder, ms: number): number {
    for (const b of this.used.splice(0)) b.destroy(); // of the last call, whose commands are on their way
    this.clock?.read();
    const all = ms;
    while (this.jobs.length) {
      const cost = this.step(encoder, ms, ms === all);
      if (!cost) break;
      ms -= cost;
    }
    this.clock?.resolve(encoder);
    return Math.max(0, ms);
  }

  destroy() {
    for (const j of this.jobs) for (const s of j.picture.strips) s.close();
    this.jobs = [];
    for (const r of [this.image, this.chain, ...this.means, this.blocks, ...this.used]) r?.destroy();
    this.clock?.destroy();
  }

  /** One piece of work that fits into `ms`, or the smallest one if it `must` do something. Returns its cost, 0 if none fits. */
  private step(encoder: GPUCommandEncoder, ms: number, must: boolean): number {
    const { device, o: { size }, mip } = this;
    const j = this.jobs[0];
    const n = mipSize(size, mip);
    const perRow = (cost: number) => (cost * (this.phase === 'upload' ? 1 : (this.clock?.pace ?? 1.5)) * n) / 1e6;
    const row = perRow(this.phase === 'compress' ? COST.compress[this.o.format] : COST[this.phase]);
    const unit = this.phase === 'upload' ? j.picture.strips[0].height : ROWS;
    const units = Math.max(must ? 1 : 0, Math.floor(ms / (row * unit)));
    if (!units) return 0;
    const y = this.row;
    const h = Math.min(n - y, units * unit);
    this.row += h;
    const last = this.row >= n;
    if (this.phase === 'upload') {
      for (let k = y; k < y + h; k += unit) {
        const source = j.picture.strips.shift()!;
        device.queue.copyExternalImageToTexture({ source }, { texture: this.image, origin: [0, k] }, [n, source.height]);
        source.close();
      }
      if (last) this.next('compress');
    } else if (this.phase === 'reduce') {
      this.reduce(encoder, y, h);
      if (last) this.next('compress');
    } else {
      this.used.push(this.encoder.compress(encoder, this.view(mip), { w: n, h: n, y, rows: h }, this.blocks, this.clock?.pass((n * h * COST.compress[this.o.format]) / 1e6)));
      if (last) {
        this.encoder.copy(encoder, this.blocks, { texture: j.texture, mip: j.first + mip, layer: j.layer }, n, n);
        this.next('reduce');
        if (++this.mip === this.o.mips) {
          this.mip = 0;
          this.next('upload');
          this.jobs.shift();
          j.done();
        }
      }
    }
    return row * h;
  }

  private next(phase: GradualEncoder['phase']) { this.phase = phase; this.row = 0; }

  private view(mip: number, of = this.chain!) { return mip ? of.createView({ baseMipLevel: mip - 1, mipLevelCount: 1 }) : this.image.createView(); }

  private reduce(encoder: GPUCommandEncoder, y: number, h: number) {
    const { device, mip, o: { size, srgb, wrap } } = this;
    const n = mipSize(size, mip);
    const pipeline = this.pipes[mip === 1 ? 0 : 1];
    if (!this.means.length) {
      const above = mipSize(size, mip - 1);
      const source = mip === 1 && srgb ? this.image.createView({ format: 'rgba8unorm-srgb' }) : this.view(mip - 1);
      this.used.push(reduce(device, encoder, pipeline, { source, target: this.view(mip), from: [0, 0, above, above], to: [0, 0, n, n], rows: [y, h], wrap }, y > 0));
      return;
    }
    const pass = encoder.beginRenderPass({ colorAttachments: [...this.means, this.chain!].map((t) => ({ view: this.view(mip, t), loadOp: y ? 'load' : 'clear', storeOp: 'store' })) });
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries: (mip === 1 ? [this.view(0)] : this.means.map((t) => this.view(mip - 1, t))).map((resource, binding) => ({ binding, resource })),
    }));
    pass.setScissorRect(0, y, n, h);
    pass.draw(3);
    pass.end();
  }
}

/** Finds out with timestamps how long the work takes on this device. */
class Clock {
  /** Time in proportion to an M1. */
  pace = 1;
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

  /** Measures the first pass of a frame that is long enough for the coarse clock of a browser. */
  pass(expected: number): GPUComputePassTimestampWrites | undefined {
    if (this.state !== 'free' || this.expected || expected < 0.3) return undefined;
    this.expected = expected;
    return { querySet: this.set, beginningOfPassWriteIndex: 0, endOfPassWriteIndex: 1 };
  }

  resolve(encoder: GPUCommandEncoder) {
    if (!this.expected || this.state !== 'free') return;
    encoder.resolveQuerySet(this.set, 0, 2, this.resolved, 0);
    encoder.copyBufferToBuffer(this.resolved, 0, this.result, 0, 16);
    this.state = 'recorded';
  }

  /** In the frame after the measured one, when its commands have been submitted. */
  read() {
    if (this.state !== 'recorded') return;
    this.state = 'reading';
    this.result.mapAsync(GPUMapMode.READ).then(() => {
      const [begin, end] = new BigUint64Array(this.result.getMappedRange());
      this.result.unmap();
      const pace = Number(end - begin) / 1e6 / this.expected;
      if (pace > 0) this.pace += (Math.min(pace, 4) - this.pace) * 0.2;
      this.expected = 0;
      this.state = 'free';
    }).catch(() => {});
  }

  destroy() { for (const r of [this.set, this.resolved, this.result]) r.destroy(); }
}
