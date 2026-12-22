import { type BlockFormat, BlockEncoder, blockTextureFormat, createBlockTexture } from './bcn';
import { AssetError } from './fetch';
import { fillPipeline, forEachLimit, mipCount, mipSize, Slots, temporaryMemory } from './gpu';
import { generateMips, reduce, reducer } from './mips';
import normals from './normals.wgsl?raw';
import { pool } from './pool';
import { FileProgress, fileUrl, linkedAbort, type LoadOptions } from './tiles';

/** Intermediate mips of images with alpha or data. Colour stays sRGB encoded in it, which spends the precision evenly. */
const CHAIN_FORMAT = 'rgba16float';
const DECODE_ENCODE = { DECODE: true, ENCODE: true };

type Mode = 'plain' | 'srgb' | 'normals';

/** Where an image goes: a compressed texture and the encoder for it. One image can fill several, each with other channels. */
interface Target { encoder: BlockEncoder; texture: GPUTexture }

/** Compresses images of one size with all their mips. Owns its temporary textures and does one image at a time. */
class Compressor {
  private tile: GPUTexture;
  private chain?: GPUTexture;
  private mean?: GPUTexture;
  private alpha?: GPUTexture;
  private blocks: GPUBuffer;

  static bytes(w: number, h: number, mode: Mode) { return w * h * (4 + 1 + (mode === 'normals' ? (4 / 3) * (20 / 4) : (4 / 3) * (8 / 4))); }

  constructor(private device: GPUDevice, private targets: Target[], private pipes: { first: GPURenderPipeline; next: GPURenderPipeline }, private w: number, private h: number, private mips: number, private mode: Mode, private wrap: boolean) {
    const usage = GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.RENDER_ATTACHMENT;
    this.tile = device.createTexture({ label: 'image', format: 'rgba8unorm', viewFormats: ['rgba8unorm-srgb'], size: [w, h], usage: usage | GPUTextureUsage.COPY_DST });
    this.blocks = targets[0].encoder.createBuffer(w, h);
    if (mips < 2) return;
    const make = (label: string, format: GPUTextureFormat) => device.createTexture({ label, format, size: [mipSize(w, 1), mipSize(h, 1)], mipLevelCount: mips - 1, usage });
    this.chain = make('mips', CHAIN_FORMAT);
    if (mode === 'normals') {
      this.mean = make('mean normals', 'rgba16float');
      this.alpha = make('mean alpha', 'r32float');
    }
  }

  async run(picture: ImageBitmap, layer: number) {
    const { device, w, h } = this;
    device.queue.copyExternalImageToTexture({ source: picture }, { texture: this.tile }, [w, h]);
    picture.close();
    const commands = device.createCommandEncoder({ label: this.targets[0].texture.label });
    const encode = (from: GPUTextureView, w: number, h: number, mip: number) =>
      this.targets.flatMap(({ encoder, texture }) => encoder.encode(commands, from, { w, h }, this.blocks, { texture, mip, layer }));
    const used = encode(this.tile.createView(), w, h, 0);
    const view = (t: GPUTexture, mip: number) => t.createView({ baseMipLevel: mip - 1, mipLevelCount: 1 });
    for (let mip = 1; mip < this.mips; mip++) {
      const mw = mipSize(w, mip);
      const mh = mipSize(h, mip);
      const out = view(this.chain!, mip);
      if (this.mode === 'normals') {
        const pipeline = mip === 1 ? this.pipes.first : this.pipes.next;
        const pass = commands.beginRenderPass({ colorAttachments: [view(this.mean!, mip), view(this.alpha!, mip), out].map((v) => ({ view: v, loadOp: 'clear', storeOp: 'store' })) });
        pass.setPipeline(pipeline);
        pass.setBindGroup(0, device.createBindGroup({
          layout: pipeline.getBindGroupLayout(0),
          entries: (mip === 1 ? [this.tile.createView()] : [view(this.mean!, mip - 1), view(this.alpha!, mip - 1)]).map((resource, binding) => ({ binding, resource })),
        }));
        pass.draw(3);
        pass.end();
      } else {
        const source = mip === 1 ? this.tile.createView({ format: this.mode === 'srgb' ? 'rgba8unorm-srgb' : 'rgba8unorm' }) : view(this.chain!, mip - 1);
        used.push(reduce(device, commands, mip === 1 ? this.pipes.first : this.pipes.next, {
          source, target: out, from: [0, 0, mipSize(w, mip - 1), mipSize(h, mip - 1)], to: [0, 0, mw, mh], wrap: this.wrap,
        }));
      }
      used.push(...encode(out, mw, mh, mip));
    }
    device.queue.submit([commands.finish()]);
    for (const b of used) b.destroy();
    await device.queue.onSubmittedWorkDone();
  }

  destroy() { for (const r of [this.tile, this.chain, this.mean, this.alpha, this.blocks]) r?.destroy(); }
}

async function pipelines(device: GPUDevice, mode: Mode) {
  const formats: GPUTextureFormat[] = ['rgba16float', 'r32float', CHAIN_FORMAT];
  const [first, next] = await Promise.all(
    mode === 'normals' ? [fillPipeline(device, 'normals', normals, 'reduce', formats, { FIRST: true }), fillPipeline(device, 'normals', normals, 'reduce', formats, { FIRST: false })]
    : mode === 'srgb' ? [reducer(device, 'sharp', CHAIN_FORMAT, { ENCODE: true }), reducer(device, 'sharp', CHAIN_FORMAT, DECODE_ENCODE)]
    : [reducer(device, 'sharp', CHAIN_FORMAT), reducer(device, 'sharp', CHAIN_FORMAT)],
  );
  return { first, next };
}

/** The pipelines of loadLayerArray and of loadTexture with a `compress` format. */
export const texturePipelines = (device: GPUDevice) => Promise.all([
  pipelines(device, 'plain'), pipelines(device, 'srgb'), pipelines(device, 'normals'), BlockEncoder.create(device, 'bc7'), BlockEncoder.create(device, 'bc7-normals'),
]);

/**
 * - `detail-height`: colour detail in rgb and height in alpha.
 * - `normal-rough-ao`: tangent space normal x and y in red and green (0.5 is zero, z is positive and not stored),
 *   perceptual roughness in blue (alpha = roughness²), ambient occlusion in alpha. Mips have normals of length 1, and the
 *   length that averaging took away is added to the roughness.
 */
export type LayerKind = 'detail-height' | 'normal-rough-ao';

export interface LayerOptions extends LoadOptions {
  kind: LayerKind;
  /** Pixels per side of every image. Default 2048. */
  size?: number;
  /** `detail-height` only: rgb is sRGB encoded. Gives an -srgb texture and mips made in linear light. Default false. */
  srgb?: boolean;
  /** The images repeat, so mips are filtered across the opposite edge. Default true. */
  wrap?: boolean;
  /** File sizes for exact progress. Without them every file counts the same. */
  bytes?: number[];
}

/** Loads every image once and compresses it into one array texture per format. */
async function loadLayers(device: GPUDevice, urls: string[], formats: BlockFormat[], mode: Mode, label: string, o: Omit<LayerOptions, 'kind'>): Promise<GPUTexture[]> {
  const size = o.size ?? 2048;
  if (!urls.length) throw new Error(`${label}: no images.`);
  if (size % 4) throw new Error(`${label}: the size ${size} is not a multiple of 4.`);
  const workers = Math.min(2, urls.length);
  const parallel = Math.min(6, urls.length);
  const release = await temporaryMemory.reserve(workers * Compressor.bytes(size, size, mode) + parallel * size * size * 4);
  const progress = new FileProgress(o.bytes ?? urls.map(() => 1), o.onProgress);
  const share = (i: number, got: number, total: number) => progress.received(i, o.bytes ? got : total ? got / total : 0);
  const abort = linkedAbort(o.signal);
  const mips = mipCount(size, size);
  const textures = formats.map((f) => createBlockTexture(device, formats.length > 1 ? `${label} ${f}` : label, blockTextureFormat(f, mode === 'srgb'), size, size, urls.length, mips));
  let slots: Slots<Compressor> | undefined;
  try {
    const [pipes, ...encoders] = await Promise.all([pipelines(device, mode), ...formats.map((f) => BlockEncoder.create(device, f))]);
    const targets = encoders.map((encoder, i) => ({ encoder, texture: textures[i] }));
    slots = new Slots(Array.from({ length: workers }, () => new Compressor(device, targets, pipes, size, size, mips, mode, o.wrap ?? true)));
    await forEachLimit(urls, parallel, async (file, i) => {
      const url = fileUrl(file, o.base);
      const picture = await pool.run<'image'>({ kind: 'image', url }, { signal: abort.signal, onBytes: (n, total) => share(i, n, total) });
      try {
        if (picture.width !== size || picture.height !== size) throw new AssetError(url, `The layer has ${picture.width} x ${picture.height} pixels instead of ${size} x ${size}`);
        const c = await slots!.take();
        try { await c.run(picture, i); } finally { slots!.give(c); }
      } finally { picture.close(); }
      progress.finished(i);
    }, abort.stop);
    return textures;
  } catch (e) {
    for (const t of textures) t.destroy();
    throw e;
  } finally {
    for (const c of slots?.all ?? []) c.destroy();
    release();
  }
}

/** Loads images of the same size as the layers of one bc7-rgba-unorm array texture with all mips. */
export async function loadLayerArray(device: GPUDevice, urls: string[], o: LayerOptions): Promise<GPUTexture> {
  const normals = o.kind === 'normal-rough-ao';
  const [texture] = await loadLayers(device, urls, [normals ? 'bc7-normals' : 'bc7'], normals ? 'normals' : o.srgb ? 'srgb' : 'plain', o.label ?? o.kind, o);
  return texture;
}

/**
 * The same images as `normal-rough-ao`, but with twice the memory in two bc5-rg-unorm arrays: normal x and y in the red and
 * green of one, roughness and occlusion in the red and green of the other. Four channels that have little to do with each
 * other are the worst case for BC7. On rough materials this halves the error of the normals or better.
 */
export async function loadNormalLayers(device: GPUDevice, urls: string[], o: Omit<LayerOptions, 'kind' | 'srgb'> = {}): Promise<{ normal: GPUTexture; roughAo: GPUTexture }> {
  const [normal, roughAo] = await loadLayers(device, urls, ['bc5', 'bc5-ba'], 'normals', o.label ?? 'normal', o);
  return { normal, roughAo };
}

export interface TextureOptions extends LoadOptions {
  /** The image is colour in sRGB encoding (default) or, with false, linear data. */
  srgb?: boolean;
  /** Compress on the GPU. Needs a width and height that are multiples of 4. Default: uncompressed. */
  compress?: BlockFormat;
  /** Format without compression. Default rgba8unorm-srgb or rgba8unorm. Any format that copyExternalImageToTexture accepts. */
  format?: GPUTextureFormat;
  /** Default true. */
  mips?: boolean;
  /** The image repeats, so mips are filtered across the opposite edge. Default false. */
  wrap?: boolean;
  /** Additional usage flags for uncompressed textures. */
  usage?: GPUTextureUsageFlags;
}

/** Loads one PNG, WebP or JPEG. Channels arrive exactly as stored, also under alpha 0. */
export async function loadTexture(device: GPUDevice, file: string, o: TextureOptions = {}): Promise<GPUTexture> {
  const url = fileUrl(file, o.base);
  const label = o.label ?? file.split('/').pop()!;
  const srgb = o.srgb ?? true;
  const picture = await pool.run<'image'>({ kind: 'image', url }, { signal: o.signal, onBytes: (n, total) => { if (total) o.onProgress?.(n * 0.9, total); } });
  const { width: w, height: h } = picture;
  let texture: GPUTexture | undefined;
  try {
    const limit = device.limits.maxTextureDimension2D;
    if (w > limit || h > limit) throw new AssetError(url, `The image has ${w} x ${h} pixels, more than the ${limit} this device can hold`);
    const mips = o.mips === false ? 1 : mipCount(w, h);
    if (o.compress) {
      if (w % 4 || h % 4) throw new AssetError(url, `Compressed images need a width and height that are multiples of 4, this one has ${w} x ${h}`);
      const mode: Mode = srgb && o.compress.startsWith('bc7') ? 'srgb' : 'plain';
      const release = await temporaryMemory.reserve(Compressor.bytes(w, h, mode));
      let c: Compressor | undefined;
      try {
        const [encoder, pipes] = await Promise.all([BlockEncoder.create(device, o.compress), pipelines(device, mode)]);
        texture = createBlockTexture(device, label, blockTextureFormat(o.compress, srgb), w, h, 1, mips);
        c = new Compressor(device, [{ encoder, texture }], pipes, w, h, mips, mode, o.wrap ?? false);
        await c.run(picture, 0);
      } finally {
        c?.destroy();
        release();
      }
    } else {
      const usage = GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST | GPUTextureUsage.RENDER_ATTACHMENT | (o.usage ?? 0);
      texture = device.createTexture({ label, format: o.format ?? (srgb ? 'rgba8unorm-srgb' : 'rgba8unorm'), size: [w, h], mipLevelCount: mips, usage });
      device.queue.copyExternalImageToTexture({ source: picture }, { texture }, [w, h]);
      await generateMips(device, texture, { wrap: o.wrap });
    }
    o.onProgress?.(1, 1);
    return texture;
  } catch (e) {
    texture?.destroy();
    throw e;
  } finally { picture.close(); }
}
