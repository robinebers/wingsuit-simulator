import { type BlockFormat, blockTextureFormat, createBlockTexture } from './bcn';
import { AssetError } from './fetch';
import { finer, type FinerSet, loadStrips } from './finer';
import { forEachLimit, mipCount, temporaryMemory } from './gpu';
import { GradualEncoder, gradualPipelines } from './gradual';
import { generateMips } from './mips';
import { pool } from './pool';
import { FileProgress, fileUrl, linkedAbort, type LoadOptions } from './tiles';

/**
 * - `detail-height`: colour detail in rgb and height in alpha.
 * - `normal-rough-ao`: tangent space normal x and y in red and green (0.5 is zero, z is positive and not stored),
 *   perceptual roughness in blue (alpha = roughness²), ambient occlusion in alpha. Mips have normals of length 1, and the
 *   length that averaging took away is added to the roughness.
 */
export type LayerKind = 'detail-height' | 'normal-rough-ao';

/** Small versions of the images. The loader waits only for them, the images follow while the game runs, see finer.ts. */
export interface Small { files: string[]; set: FinerSet }

export interface LayerOptions extends LoadOptions {
  kind: LayerKind;
  /** Pixels per side of every image. Default 2048. */
  size?: number;
  /** `detail-height` only: rgb is sRGB encoded. Gives an -srgb texture and mips made in linear light. Default false. */
  srgb?: boolean;
  /** The images repeat, so mips are filtered across the opposite edge. Default true. */
  wrap?: boolean;
  /** Sizes of the files that the loader waits for, for exact progress. Without them every file counts the same. */
  bytes?: number[];
  small?: Small;
}

/** The pipelines of loadLayerArray and of loadTexture with a `compress` format. */
export const texturePipelines = (device: GPUDevice) => Promise.all((['bc7', 'bc7-normals', 'bc7-opaque'] as const).map((f) => gradualPipelines(device, f)));

/** Bytes per texel while an image is compressed, its uncompressed self included. */
const TEMPORARY = 12;

/** Loads images of the same size as the layers of one compressed array texture with all mips. */
async function loadLayers(device: GPUDevice, urls: string[], format: BlockFormat, o: Omit<LayerOptions, 'kind' | 'size'> & { size: [number, number]; label: string; srgb: boolean; wrap: boolean }): Promise<GPUTexture> {
  const { label, srgb, wrap, small } = o;
  const [w, h] = o.size;
  if (!urls.length) throw new Error(`${label}: no images.`);
  if (w % 4 || h % 4) throw new Error(`${label}: compressed images need a width and height that are multiples of 4, not ${w} x ${h}.`);
  const mip = small?.set.mip ?? 0;
  const mips = mipCount(w, h);
  const files = (small?.files ?? urls).map((f) => fileUrl(f, o.base));
  const options = { format, srgb, size: [w >> mip, h >> mip] as [number, number], mips: mips - mip, wrap };
  const parallel = Math.min(4, files.length);
  const release = await temporaryMemory.reserve((TEMPORARY + parallel * 4) * (w >> mip) * (h >> mip));
  const progress = new FileProgress(o.bytes ?? files.map(() => 1), o.onProgress);
  const abort = linkedAbort(o.signal);
  const texture = createBlockTexture(device, label, blockTextureFormat(format, srgb), w, h, urls.length, mips);
  let encoder: GradualEncoder | undefined;
  try {
    const making = GradualEncoder.create(device, options);
    making.then((e) => (encoder = e), () => {});
    await forEachLimit(files, parallel, async (url, layer) => {
      const onBytes = (got: number, total: number) => progress.received(layer, o.bytes ? got : total ? got / total : 0);
      const picture = await loadStrips(url, options.size, { signal: abort.signal, onBytes });
      const e = await making;
      const done = e.add(picture, texture, { layer, mip });
      await Promise.all([done, e.finish()]);
      progress.finished(layer);
    }, abort.stop);
  } catch (e) {
    texture.destroy();
    throw e;
  } finally {
    encoder?.destroy();
    release();
  }
  if (small) {
    const rest = { ...options, size: [w, h] as [number, number], mips: mip };
    urls.forEach((f, layer) => finer(device).add({ url: fileUrl(f, o.base), options: rest, texture, to: { layer }, set: small.set }));
  }
  return texture;
}

/** Loads images of the same size as the layers of one bc7-rgba-unorm array texture with all mips. */
export async function loadLayerArray(device: GPUDevice, urls: string[], o: LayerOptions): Promise<GPUTexture> {
  const normals = o.kind === 'normal-rough-ao';
  const size = o.size ?? 2048;
  return loadLayers(device, urls, normals ? 'bc7-normals' : 'bc7', { ...o, size: [size, size], srgb: !normals && !!o.srgb, wrap: o.wrap ?? true, label: o.label ?? o.kind });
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
  /** Only with `compress` and together with the `size` of the image itself. */
  small?: Small;
  size?: [number, number];
}

/** Loads one image. Channels arrive exactly as stored, also under alpha 0. */
export async function loadTexture(device: GPUDevice, file: string, o: TextureOptions = {}): Promise<GPUTexture> {
  const url = fileUrl(file, o.base);
  const label = o.label ?? file.split('/').pop()!;
  const srgb = o.srgb ?? true;
  const wrap = o.wrap ?? false;
  if (o.compress && o.small && o.size) return loadLayers(device, [file], o.compress, { ...o, size: o.size, srgb, wrap, label });
  const progress = { signal: o.signal, onBytes: (n: number, total: number) => { if (total) o.onProgress?.(n * 0.9, total); } };
  const check = (w: number, h: number) => {
    const limit = device.limits.maxTextureDimension2D;
    if (w > limit || h > limit) throw new AssetError(url, `The image has ${w} x ${h} pixels, more than the ${limit} this device can hold`);
    if (o.compress && (w % 4 || h % 4)) throw new AssetError(url, `Compressed images need a width and height that are multiples of 4, this one has ${w} x ${h}`);
  };
  let texture: GPUTexture | undefined;
  try {
    if (o.compress) {
      const picture = await pool.run<'strips'>({ kind: 'strips', url }, progress);
      const { width: w, height: h } = picture;
      let encoder: GradualEncoder | undefined;
      let release = () => {};
      try {
        check(w, h);
        const mips = o.mips === false ? 1 : mipCount(w, h);
        release = await temporaryMemory.reserve(TEMPORARY * w * h);
        encoder = await GradualEncoder.create(device, { format: o.compress, srgb: srgb && o.compress.startsWith('bc7'), size: [w, h], mips, wrap });
        texture = createBlockTexture(device, label, blockTextureFormat(o.compress, srgb), w, h, 1, mips);
        const done = encoder.add(picture, texture);
        await Promise.all([done, encoder.finish()]);
      } finally {
        for (const s of picture.strips) s.close();
        encoder?.destroy();
        release();
      }
    } else {
      const picture = await pool.run<'image'>({ kind: 'image', url }, progress);
      const { width: w, height: h } = picture;
      try {
        check(w, h);
        const usage = GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST | GPUTextureUsage.RENDER_ATTACHMENT | (o.usage ?? 0);
        texture = device.createTexture({ label, format: o.format ?? (srgb ? 'rgba8unorm-srgb' : 'rgba8unorm'), size: [w, h], mipLevelCount: o.mips === false ? 1 : mipCount(w, h), usage });
        device.queue.copyExternalImageToTexture({ source: picture }, { texture }, [w, h]);
      } finally { picture.close(); }
      await generateMips(device, texture, { wrap: o.wrap });
    }
    o.onProgress?.(1, 1);
    return texture;
  } catch (e) {
    texture?.destroy();
    throw e;
  }
}
