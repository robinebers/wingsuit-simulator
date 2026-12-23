import { type BlockFormat, blockTextureFormat, createBlockTexture } from './bcn';
import { AssetError } from './fetch';
import { finer, type FinerSet, loadStrips, type Picture } from './finer';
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
  /** Wait only for the small versions of the images, `small/<file>`, and let the images follow while the game runs. See finer.ts. One set, or one per layer, all with the same `mip`. */
  finer?: FinerSet | FinerSet[];
}

/** The pipelines of loadLayerArray and of loadTexture with a `compress` format. */
export const texturePipelines = (device: GPUDevice) => Promise.all((['bc7', 'bc7-normals', 'bc7-opaque'] as const).map((f) => gradualPipelines(device, f)));

/** Bytes per texel while an image is compressed, its uncompressed self included. */
const TEMPORARY = 12;
const PARALLEL = 4;

/** Loads pictures and compresses them as fast as the GPU can. */
async function fill(device: GPUDevice, pictures: Picture[], o: LoadOptions & { bytes?: number[] }) {
  const encoders = new Map<string, Promise<GradualEncoder>>();
  const kinds = new Map(pictures.map(({ options }) => [JSON.stringify(options), options.size[0] * options.size[1]]));
  const texels = [...kinds.values()];
  if (o.rank) await pool.first; // before it takes memory that others need sooner
  const release = await temporaryMemory.reserve(TEMPORARY * texels.reduce((a, b) => a + b, 0) + 4 * PARALLEL * Math.max(...texels));
  const progress = new FileProgress(o.bytes ?? pictures.map(() => 1), o.onProgress);
  const abort = linkedAbort(o.signal);
  try {
    await forEachLimit(pictures, PARALLEL, async ({ url, options, texture, to }, i) => {
      const onBytes = (got: number, total: number) => progress.received(i, o.bytes ? got : total ? got / total : 0);
      const picture = await loadStrips(url, options.size, { signal: abort.signal, rank: o.rank, onBytes });
      const kind = JSON.stringify(options);
      if (!encoders.has(kind)) encoders.set(kind, GradualEncoder.create(device, options));
      const encoder = await encoders.get(kind)!;
      const done = encoder.add(picture, texture, to);
      await Promise.all([done, encoder.finish()]);
      progress.finished(i);
    }, abort.stop);
  } finally {
    for (const e of await Promise.allSettled(encoders.values())) if (e.status === 'fulfilled') e.value.destroy();
    release();
  }
}

/** Loads images of the same size as the layers of one compressed array texture with all mips. */
async function loadLayers(device: GPUDevice, files: string[], format: BlockFormat, o: Omit<LayerOptions, 'kind' | 'size'> & { size: [number, number]; label: string; srgb: boolean; wrap: boolean }): Promise<GPUTexture> {
  const { label, srgb, wrap } = o;
  const sets = o.finer && files.map((_, i) => (Array.isArray(o.finer) ? o.finer[i] : o.finer!));
  const first = sets ? sets[0].mip : 0;
  const half = sets?.[0].half;
  const [w, h] = half ? [o.size[0] / 2, o.size[1] / 2] : o.size;
  if (!files.length) throw new Error(`${label}: no images.`);
  if (w % 4 || h % 4) throw new Error(`${label}: compressed images need a width and height that are multiples of 4, not ${w} x ${h}.`);
  const mips = mipCount(w, h);
  const texture = createBlockTexture(device, label, blockTextureFormat(format, srgb), w, h, files.length, mips);
  const pictures = (folder: string, first: number, last: number): Picture[] => files.map((f, layer) => ({
    url: fileUrl(folder + f, o.base), options: { format, srgb, wrap, size: [w >> first, h >> first], mips: last - first }, texture, to: { layer, mip: first },
  }));
  try {
    await fill(device, pictures(sets ? 'small/' : '', first, mips), o);
  } catch (e) {
    texture.destroy();
    throw e;
  }
  if (sets) pictures(half ? 'half/' : '', 0, first).forEach((p, i) => finer(device).add(sets[i], [p]));
  return texture;
}

/** One mip of several layers in one image, one below the other. */
export interface Stack { file: string; mip: number; layer: number; layers: number; bytes: number }

/** Loads an array texture whose mips are made offline. */
export async function loadStacks(device: GPUDevice, stacks: Stack[], o: LoadOptions & { label: string; format: BlockFormat; srgb: boolean; size: [number, number]; layers: number; finer: FinerSet }): Promise<GPUTexture> {
  const { label, format, srgb, layers, finer: set } = o;
  const [w, h] = o.size;
  const texture = createBlockTexture(device, label, blockTextureFormat(format, srgb), w, h, layers, 1 + Math.max(...stacks.map((s) => s.mip)));
  const pictures = (list: Stack[]): Picture[] => list.map((s) => ({
    url: fileUrl(s.file, o.base), options: { format, srgb, size: [w >> s.mip, (h >> s.mip) * s.layers], mips: 1 }, texture, to: { layer: s.layer, layers: s.layers, mip: s.mip },
  }));
  const now = stacks.filter((s) => s.mip >= set.mip);
  try {
    await fill(device, pictures(now), { ...o, bytes: now.map((s) => s.bytes) });
  } catch (e) {
    texture.destroy();
    throw e;
  }
  finer(device).add(set, pictures(stacks.filter((s) => s.mip < set.mip)));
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
  /** See LayerOptions. Only with `compress` and together with the `size` of the image itself. */
  finer?: FinerSet;
  size?: [number, number];
}

/** Loads one image. Channels arrive exactly as stored, also under alpha 0. */
export async function loadTexture(device: GPUDevice, file: string, o: TextureOptions = {}): Promise<GPUTexture> {
  const url = fileUrl(file, o.base);
  const label = o.label ?? file.split('/').pop()!;
  const srgb = o.srgb ?? true;
  const wrap = o.wrap ?? false;
  if (o.compress && o.finer && o.size) return loadLayers(device, [file], o.compress, { ...o, size: o.size, srgb, wrap, label });
  const progress = { signal: o.signal, rank: o.rank, onBytes: (n: number, total: number) => { if (total) o.onProgress?.(n * 0.9, total); } };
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
