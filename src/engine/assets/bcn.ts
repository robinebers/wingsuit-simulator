import bc45 from './bc45.wgsl?raw';
import bc7 from './bc7.wgsl?raw';
import { computePipeline, mipCount, requireFeatures, uniformBuffer } from './gpu';

/**
 * - `bc7-opaque`: colour without alpha. Alpha decodes to 254 or 255, so ignore it. Best and fastest for aerial imagery.
 * - `bc7`: four channels, for colour with alpha and for packed data. Blocks with alpha 255 stay exactly opaque.
 * - `bc7-normals`: the same for a normal in red and green with other data in blue and alpha. Errors of the normal count
 *   2.5 times as much, because shading shows them more.
 * - `bc5`: red and green at the size of bc7. `bc4`: red alone at half the size.
 */
export type BlockFormat = 'bc7-opaque' | 'bc7' | 'bc7-normals' | 'bc5' | 'bc4';

const VARIANTS = {
  'bc7-opaque': { label: 'bc7', code: bc7, defines: { ALPHA: false, FREE_P: true, CHECK: false }, weight: [10, 10, 10, 10] },
  bc7: { label: 'bc7', code: bc7, defines: { ALPHA: true, SPLITS: 3, CHECK: false }, weight: [10, 10, 10, 10] },
  'bc7-normals': { label: 'bc7', code: bc7, defines: { ALPHA: true, SPLITS: 3, CHECK: false }, weight: [10, 10, 4, 4] },
  bc5: { label: 'bc45', code: bc45, defines: { TWO: true }, weight: [] },
  bc4: { label: 'bc45', code: bc45, defines: { TWO: false }, weight: [] },
} as const;

const blockBytes = (f: BlockFormat) => (f === 'bc4' ? 8 : 16);

export function blockTextureFormat(f: BlockFormat, srgb: boolean): GPUTextureFormat {
  if (f === 'bc4') return 'bc4-r-unorm';
  if (f === 'bc5') return 'bc5-rg-unorm';
  return srgb ? 'bc7-rgba-unorm-srgb' : 'bc7-rgba-unorm';
}

/** Largest job in blocks per side. Keeps single dispatches to a few milliseconds so that rendering can go on in between. */
const SLICE = 512;

/** Compresses textures on the GPU. Texels are read as they are: give it sRGB encoded values for an -srgb target. */
export class BlockEncoder {
  private constructor(private device: GPUDevice, readonly format: BlockFormat, private pipeline: GPUComputePipeline) {}

  static async create(device: GPUDevice, format: BlockFormat): Promise<BlockEncoder> {
    requireFeatures(device, ['texture-compression-bc', 'shader-f16'], 'Texture compression');
    const v = VARIANTS[format];
    return new BlockEncoder(device, format, await computePipeline(device, v.label, v.code, v.defines));
  }

  /** Size of the buffer that a job of w x h texels writes to. */
  bufferSize(w: number, h: number): number { return this.rowBytes(w) * Math.ceil(h / 4); }
  /** Copies between buffers and textures want rows in multiples of 256 bytes. */
  private rowBytes(w: number) { return Math.ceil((Math.ceil(w / 4) * blockBytes(this.format)) / 256) * 256; }

  createBuffer(w: number, h: number, label = 'blocks'): GPUBuffer {
    return this.device.createBuffer({ label, size: this.bufferSize(w, h), usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
  }

  /**
   * Records the compression of w x h texels at (x, y) of `source` into `blocks` and the copy into `target`. `source` is a
   * view of one mip that is readable with textureLoad. Returns what to destroy after the submit.
   */
  encode(encoder: GPUCommandEncoder, source: GPUTextureView, from: { x?: number; y?: number; w: number; h: number }, blocks: GPUBuffer,
    target: { texture: GPUTexture; mip?: number; layer?: number; x?: number; y?: number }): GPUBuffer[] {
    const { x = 0, y = 0, w, h } = from;
    const bw = Math.ceil(w / 4);
    const bh = Math.ceil(h / 4);
    const stride = this.rowBytes(w) / blockBytes(this.format);
    const used: GPUBuffer[] = [];
    for (let by = 0; by < bh; by += SLICE) for (let bx = 0; bx < bw; bx += SLICE) {
      const nx = Math.min(SLICE, bw - bx);
      const ny = Math.min(SLICE, bh - by);
      used.push(this.dispatch(encoder, source, blocks, [x + bx * 4, y + by * 4, nx, ny, x + w - 1, y + h - 1, by * stride + bx, stride]));
    }
    this.copy(encoder, blocks, target, w, h);
    return used;
  }

  /** The two halves of encode() for work in portions: some rows of a w x h mip into `blocks`, which holds all of it, ... */
  compress(encoder: GPUCommandEncoder, source: GPUTextureView, part: { w: number; h: number; y: number; rows: number }, blocks: GPUBuffer, timestampWrites?: GPUComputePassTimestampWrites): GPUBuffer {
    const { w, h, y, rows } = part;
    const stride = this.rowBytes(w) / blockBytes(this.format);
    return this.dispatch(encoder, source, blocks, [0, y, Math.ceil(w / 4), Math.ceil(rows / 4), w - 1, h - 1, (y / 4) * stride, stride], timestampWrites);
  }

  /** ... and all of `blocks` into the texture. With `layers` the picture holds that many layers one below the other. */
  copy(encoder: GPUCommandEncoder, blocks: GPUBuffer, target: { texture: GPUTexture; mip?: number; layer?: number; layers?: number; x?: number; y?: number }, w: number, h: number) {
    const { layers = 1 } = target;
    encoder.copyBufferToTexture(
      { buffer: blocks, bytesPerRow: this.rowBytes(w), rowsPerImage: Math.ceil(h / layers / 4) },
      { texture: target.texture, mipLevel: target.mip ?? 0, origin: [target.x ?? 0, target.y ?? 0, target.layer ?? 0] },
      [Math.ceil(w / 4) * 4, Math.ceil(h / layers / 4) * 4, layers],
    );
  }

  /** `params` is the struct Params of the shaders without the weights. */
  private dispatch(encoder: GPUCommandEncoder, source: GPUTextureView, blocks: GPUBuffer, params: number[], timestampWrites?: GPUComputePassTimestampWrites): GPUBuffer {
    const uniform = uniformBuffer(this.device, 'encode', [...params, ...VARIANTS[this.format].weight]);
    const pass = encoder.beginComputePass({ label: `encode ${this.format}`, timestampWrites });
    pass.setPipeline(this.pipeline);
    pass.setBindGroup(0, this.device.createBindGroup({
      layout: this.pipeline.getBindGroupLayout(0),
      entries: [{ binding: 0, resource: source }, { binding: 1, resource: { buffer: blocks } }, { binding: 2, resource: { buffer: uniform } }],
    }));
    pass.dispatchWorkgroups(Math.ceil(params[2] / 8), Math.ceil(params[3] / 8));
    pass.end();
    return uniform;
  }
}

/** Creates the texture that encoded blocks go to. */
export function createBlockTexture(device: GPUDevice, label: string, format: GPUTextureFormat, w: number, h: number, layers = 1, mips = mipCount(w, h)): GPUTexture {
  return device.createTexture({ label, format, size: [w, h, layers], mipLevelCount: mips, usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST });
}
