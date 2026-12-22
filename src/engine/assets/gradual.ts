import { type BlockFormat, BlockEncoder } from './bcn';
import { mipSize } from './gpu';
import { reduce, reducer } from './mips';

/** Texels per slice of work, in whole rows of blocks. */
const SLICE = 1 << 18;

interface Place { layer?: number; x?: number; y?: number }
interface Job { picture: ImageBitmap; texture: GPUTexture; to: Place; done: () => void; mip: number; y: number }

/** Compresses pictures while the game runs, a slice per frame. */
export class GradualEncoder {
  private jobs: Job[] = [];
  private image: GPUTexture;
  private chain?: GPUTexture;
  private blocks: GPUBuffer;
  /** Milliseconds per slice, a guess until something measures it. */
  private cost = 0.8;

  private constructor(private device: GPUDevice, private encoder: BlockEncoder, private pipes: GPURenderPipeline[], private srgb: boolean, private size: number, private mips: number) {
    const usage = GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_DST;
    this.image = device.createTexture({ label: 'gradual image', format: 'rgba8unorm', viewFormats: ['rgba8unorm-srgb'], size: [size, size], usage });
    if (mips > 1) this.chain = device.createTexture({ label: 'gradual mips', format: 'rgba16float', size: [size >> 1, size >> 1], mipLevelCount: mips - 1, usage });
    this.blocks = encoder.createBuffer(size, size);
  }

  static async create(device: GPUDevice, o: { format: BlockFormat; srgb: boolean; size: number; mips: number }): Promise<GradualEncoder> {
    const [encoder, ...pipes] = await Promise.all([
      BlockEncoder.create(device, o.format),
      reducer(device, 'sharp', 'rgba16float', o.srgb ? { ENCODE: true } : {}),
      reducer(device, 'sharp', 'rgba16float', o.srgb ? { DECODE: true, ENCODE: true } : {}),
    ]);
    return new GradualEncoder(device, encoder, pipes, o.srgb, o.size, o.mips);
  }

  /** Resolves when every mip of the picture is in `texture`, at `to` in texels of its mip 0. Closes the picture. One picture at a time, the others queue. */
  add(picture: ImageBitmap, texture: GPUTexture, to: Place = {}): Promise<void> {
    return new Promise((done) => this.jobs.push({ picture, texture, to, done, mip: 0, y: 0 }));
  }

  /** Records this frame's share of the work, about `ms` of GPU time at most. Called once per frame. */
  encode(encoder: GPUCommandEncoder, ms: number) {
    const { device, size } = this;
    const j = this.jobs[0];
    if (!j) return;
    if (!j.mip && !j.y) {
      device.queue.copyExternalImageToTexture({ source: j.picture }, { texture: this.image }, [size, size]);
      j.picture.close();
    }
    const view = (mip: number) => (mip ? this.chain!.createView({ baseMipLevel: mip - 1, mipLevelCount: 1 }) : this.image.createView());
    const used: GPUBuffer[] = [];
    for (let left = Math.max(1, Math.floor(ms / this.cost)); left > 0 && j.mip < this.mips; left--) {
      const n = mipSize(size, j.mip);
      if (j.mip && !j.y) {
        const above = mipSize(size, j.mip - 1);
        const source = j.mip === 1 ? this.image.createView({ format: this.srgb ? 'rgba8unorm-srgb' : 'rgba8unorm' }) : view(j.mip - 1);
        used.push(reduce(device, encoder, this.pipes[j.mip === 1 ? 0 : 1], { source, target: view(j.mip), from: [0, 0, above, above], to: [0, 0, n, n] }));
      }
      const h = Math.min(n - j.y, Math.max(4, Math.floor(SLICE / n / 4) * 4));
      used.push(...this.encoder.encode(encoder, view(j.mip), { x: 0, y: j.y, w: n, h }, this.blocks, { texture: j.texture, mip: j.mip, layer: j.to.layer, x: (j.to.x ?? 0) >> j.mip, y: ((j.to.y ?? 0) >> j.mip) + j.y }));
      j.y += h;
      if (j.y >= n) { j.mip++; j.y = 0; }
    }
    void device.queue.onSubmittedWorkDone().then(() => { for (const b of used) b.destroy(); });
    if (j.mip === this.mips) {
      this.jobs.shift();
      j.done();
    }
  }
}
