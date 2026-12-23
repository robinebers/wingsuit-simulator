import { fillPipeline, forEachLimit, inTurn, mipCount, mipSize, requireFeatures } from './gpu';
import code from './heights.wgsl?raw';
import type { ProgressFn } from './fetch';
import { generateMips, reducer } from './mips';
import { pool, type RunOptions, type Tile } from './pool';
import { checkTiles, FileProgress, fileUrl, linkedAbort, type LoadOptions, type TileLevel } from './tiles';

/** A height level of public/world/heights.json. */
export interface HeightLevelInfo extends TileLevel {
  /** Metres that the values 0 and 65535 stand for. */
  min: number;
  max: number;
}

type Samples = Uint8Array<ArrayBuffer> | Uint16Array<ArrayBuffer>;

/** Tiles of a level at half its resolution, for the level around it, which takes them out of here. */
export type Halves<A> = { data: A; side: number; tx: number; ty: number }[];

export interface Nested<A> {
  /** The finer level inside, loaded with `half`. It fills `inner` of this one. */
  finer?: Promise<{ half: Halves<A> }>;
}

export interface HeightLevel {
  /**
   * r16unorm with all mips, each the mean of the one before. metres = min + texel * (max - min).
   * WebGPU cannot filter this format: bind it as `unfilterable-float` and read it with textureLoad.
   */
  texture: GPUTexture;
  /**
   * rg16unorm bounds in the same units, red the lowest and green the highest height. A texel of mip 0 covers 16 x 16 height
   * texels, every further mip twice as much, down to one texel for the whole level. The bounds hold for the bilinear
   * surface of height mip 0. Height mip k reaches up to 2^k texels further, so use a coarser bounds mip or a margin there.
   */
  minmax: GPUTexture;
  /** The same samples for the CPU, row by row from the north, west to east. */
  cpu: Uint16Array;
  /** Highest sample per block for the CPU. src/sim/world.ts takes it as `pyramid` and then does not have to make its own. */
  peaks: Peaks;
  /** Filled when asked for. */
  half: Halves<Uint16Array<ArrayBuffer>>;
  /** Samples per side. */
  size: number;
  min: number;
  max: number;
}

/** Highest sample per block of 8 x 8 quads between sample centres (9 x 9 samples), then of 16 x 16 and so on up to one block. */
export interface Peaks { mips: Uint16Array[]; widths: number[]; heights: number[] }

/** Samples per side of the smallest bounds block. */
export const MINMAX_BLOCK = 16;

const PARALLEL = 12;

/** Takes `w` x `h` samples that begin at `offset` in an array with `stride` samples per row to (x, y) of the level. */
type Put<A> = (data: A, offset: number, stride: number, x: number, y: number, w: number, h: number) => void;

/**
 * Hands all tiles to `put` one by one. The first failure stops the other downloads. What the finer level says
 * about the ground inside comes last.
 */
async function eachTile<A extends Samples>(device: GPUDevice, level: TileLevel, o: LoadOptions & Nested<A>, load: (url: string, run: RunOptions) => Promise<Tile<A>>, put: Put<A>): Promise<Halves<A>> {
  const { tile, tiles, inner } = level;
  const abort = linkedAbort(o.signal);
  const progress = new FileProgress(tiles.map((t) => t.bytes), o.onProgress);
  const halves: Halves<A> = [];
  await forEachLimit(tiles, PARALLEL, async ({ tx, ty, file }, i) => {
    const { data, half } = await load(fileUrl(file, o.base), { signal: abort.signal, onBytes: (b) => progress.received(i, b) });
    if (half) halves.push({ data: half, side: tile / 2, tx, ty });
    await inTurn(device, () => put(data, 0, tile, tx * tile, ty * tile, tile, tile));
    progress.finished(i);
  }, abort.stop);
  if (!inner) return halves;
  if (!o.finer) throw new Error(`${o.label}: a part of this level comes from the finer one, which is missing.`);
  const { half } = await o.finer;
  for (const { data, side, tx, ty } of half.splice(0)) {
    const at = [inner.x - inner.margin + tx * side, inner.y - inner.margin + ty * side];
    const x = Math.max(at[0], inner.x), y = Math.max(at[1], inner.y);
    const w = Math.min(at[0] + side, inner.x + inner.size) - x, h = Math.min(at[1] + side, inner.y + inner.size) - y;
    if (w > 0 && h > 0) await inTurn(device, () => put(data, (y - at[1]) * side + x - at[0], side, x, y, w, h));
  }
  return halves;
}

/** A `Put` into the texture and the array of a whole level. `per` is how many samples share an element, then every `x`, `w` and `offset` has to be a multiple of it. */
function into<A extends Samples>(device: GPUDevice, texture: GPUTexture, cpu: A, per = 1): Put<A> {
  const bytes = cpu.BYTES_PER_ELEMENT;
  return (data, offset, stride, x, y, w, h) => {
    offset /= per; stride /= per; x /= per; w /= per;
    device.queue.writeTexture({ texture, origin: [x, y] }, data, { offset: offset * bytes, bytesPerRow: stride * bytes }, [w, h]);
    for (let j = 0; j < h; j++) cpu.set(data.subarray(offset + j * stride, offset + j * stride + w), (y + j) * texture.width + x);
  };
}

/** A `Put` for a raster with half the resolution: the mean of 2 x 2 samples. All places and sizes have to be even. */
function halved(put: Put<Uint16Array<ArrayBuffer>>): Put<Uint16Array<ArrayBuffer>> {
  return (data, offset, stride, x, y, w, h) => {
    const out = new Uint16Array((w * h) / 4);
    for (let j = 0, o = 0; j < h; j += 2) {
      for (let i = offset + j * stride, end = i + w; i < end; i += 2) out[o++] = (data[i] + data[i + 1] + data[i + stride] + data[i + stride + 1] + 2) >> 2;
    }
    put(out, 0, w / 2, x / 2, y / 2, w / 2, h / 2);
  };
}

/** Fills mip 0 of `target` from mip 0 of `source` and every other mip from the one before. */
function fillPyramid(device: GPUDevice, encoder: GPUCommandEncoder, source: GPUTexture, target: GPUTexture, first: GPURenderPipeline, next: GPURenderPipeline) {
  const view = (t: GPUTexture, mip: number) => t.createView({ baseMipLevel: mip, mipLevelCount: 1 });
  for (let mip = 0; mip < target.mipLevelCount; mip++) {
    const pipeline = mip ? next : first;
    const pass = encoder.beginRenderPass({ colorAttachments: [{ view: view(target, mip), loadOp: 'clear', storeOp: 'store' }] });
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, device.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries: [{ binding: 0, resource: mip ? view(target, mip - 1) : view(source, 0) }] }));
    pass.draw(3);
    pass.end();
  }
}

/** Makes the peaks on the GPU, submits the encoder and reads them back. On the CPU this takes 100 ms per level. */
async function readPeaks(device: GPUDevice, encoder: GPUCommandEncoder, texture: GPUTexture, first: GPURenderPipeline, next: GPURenderPipeline): Promise<Peaks> {
  // Rounding up to a power of two keeps every mip at half the size of the one before, rounded up. The rest repeats the edge.
  const quads = Math.ceil((texture.width - 1) / 8);
  const n = 2 ** Math.ceil(Math.log2(quads));
  const usage = GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC;
  const pyramid = device.createTexture({ label: 'peaks', format: 'r16unorm', size: [n, n], mipLevelCount: mipCount(n, n), usage });
  fillPyramid(device, encoder, texture, pyramid, first, next);
  const row = (w: number) => Math.ceil((w * 2) / 256) * 256;
  const parts = Array.from({ length: pyramid.mipLevelCount }, (_, mip) => ({ mip, w: mipSize(n, mip), used: Math.ceil(quads / 2 ** mip), offset: 0 }));
  let size = 0;
  for (const p of parts) { p.offset = size; size += row(p.w) * p.w; }
  const buffer = device.createBuffer({ label: 'peaks', size, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
  for (const p of parts) encoder.copyTextureToBuffer({ texture: pyramid, mipLevel: p.mip }, { buffer, offset: p.offset, bytesPerRow: row(p.w) }, [p.w, p.w]);
  device.queue.submit([encoder.finish()]);
  try {
    await buffer.mapAsync(GPUMapMode.READ);
    const mapped = new Uint16Array(buffer.getMappedRange());
    const mips = parts.map((p) => {
      const out = new Uint16Array(p.used * p.used);
      for (let y = 0; y < p.used; y++) out.set(mapped.subarray(p.offset / 2 + (y * row(p.w)) / 2, p.offset / 2 + (y * row(p.w)) / 2 + p.used), y * p.used);
      return out;
    });
    return { mips, widths: parts.map((p) => p.used), heights: parts.map((p) => p.used) };
  } finally {
    buffer.destroy();
    pyramid.destroy();
  }
}

/** Made once per device, however often they are asked for. */
export const heightPipelines = (device: GPUDevice) => Promise.all([
  fillPipeline(device, 'heights', code, 'blocks', ['rg16unorm']),
  fillPipeline(device, 'heights', code, 'combine', ['rg16unorm']),
  fillPipeline(device, 'heights', code, 'peaks', ['r16unorm']),
  fillPipeline(device, 'heights', code, 'combinePeaks', ['r16unorm']),
  reducer(device, 'average', 'r16unorm'),
]);

/** Loads one height level: the raster with mips, its bounds pyramid and the samples for physics. `half` is the level around it, `shrink` keeps every second sample per side only, as means. */
export async function loadHeightLevel(device: GPUDevice, level: HeightLevelInfo, onProgress?: ProgressFn, o: LoadOptions & Nested<Uint16Array<ArrayBuffer>> & { half?: HeightLevelInfo; shrink?: boolean } = {}): Promise<HeightLevel> {
  const { tile, min, max } = level;
  const size = o.shrink ? level.size / 2 : level.size;
  const label = o.label ?? 'height';
  requireFeatures(device, ['texture-formats-tier1'] as GPUFeatureName[], 'A height level');
  checkTiles(level, label);
  const pipelines = heightPipelines(device);
  pipelines.catch(() => {}); // awaited below, after the downloads

  const cpu = new Uint16Array(size * size);
  const usage = GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC;
  const texture = device.createTexture({ label, format: 'r16unorm', size: [size, size], mipLevelCount: mipCount(size, size), usage: usage | GPUTextureUsage.COPY_DST });
  const n = Math.ceil(size / MINMAX_BLOCK);
  const minmax = device.createTexture({ label: `${label} bounds`, format: 'rg16unorm', size: [n, n], mipLevelCount: mipCount(n, n), usage });
  try {
    const half = await eachTile<Uint16Array<ArrayBuffer>>(device, level, { onProgress, ...o, label },
      (url, run) => pool.run<'height'>({ kind: 'height', url, samples: tile, half: o.half && { from: [min, max], to: [o.half.min, o.half.max] } }, run),
      o.shrink ? halved(into(device, texture, cpu)) : into(device, texture, cpu));

    await generateMips(device, texture, { filter: 'average' });
    const [blocks, combine, first, next] = await pipelines;
    const encoder = device.createCommandEncoder({ label: 'height bounds' });
    fillPyramid(device, encoder, texture, minmax, blocks, combine);
    const peaks = await readPeaks(device, encoder, texture, first, next);
    return { texture, minmax, cpu, peaks, half, size, min, max };
  } catch (e) {
    texture.destroy();
    minmax.destroy();
    throw e;
  }
}

export interface SurfaceLevel {
  /** r8uint, one mip, two classes per texel: half as wide as high. Read it with classTexel() of world.wgsl. The class numbers are in docs/BRIEF.md. */
  texture: GPUTexture;
  /** The same bytes for the CPU, row by row from the north, west to east. Read them with classIn(). */
  cpu: Uint8Array;
  half: Halves<Uint8Array<ArrayBuffer>>;
  size: number;
}

/** Loads the surface classes of a level. */
export async function loadSurfaceLevel(device: GPUDevice, level: TileLevel, onProgress?: ProgressFn, o: LoadOptions & Nested<Uint8Array<ArrayBuffer>> & { half?: boolean } = {}): Promise<SurfaceLevel> {
  const { size, tile } = level;
  const label = o.label ?? 'surface classes';
  checkTiles(level, label);
  const cpu = new Uint8Array((size * size) / 2);
  // RENDER_ATTACHMENT only because Dawn can then clear the texture without a staging buffer of its full size.
  const texture = device.createTexture({ label, format: 'r8uint', size: [size / 2, size], usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST | GPUTextureUsage.COPY_SRC | GPUTextureUsage.RENDER_ATTACHMENT });
  try {
    const half = await eachTile<Uint8Array<ArrayBuffer>>(device, level, { onProgress, ...o, label },
      (url, run) => pool.run<'classes'>({ kind: 'classes', url, samples: tile, half: o.half || undefined }, run),
      into(device, texture, cpu, 2));
    return { texture, cpu, half, size };
  } catch (e) {
    texture.destroy();
    throw e;
  }
}
