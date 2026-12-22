import { fillPipeline, forEachLimit, mipCount, mipSize, requireFeatures, yieldToMain } from './gpu';
import code from './heights.wgsl?raw';
import type { ProgressFn } from './fetch';
import { generateMips, reducer } from './mips';
import { pool } from './pool';
import { checkTiles, FileProgress, fileUrl, linkedAbort, type LoadOptions, type TileLevel } from './tiles';

/** A height level of public/world/heights.json. */
export interface HeightLevelInfo extends TileLevel {
  /** Metres that the values 0 and 65535 stand for. */
  min: number;
  max: number;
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
  /** Samples per side. */
  size: number;
  min: number;
  max: number;
}

/** Highest sample per block of 8 x 8 quads between sample centres (9 x 9 samples), then of 16 x 16 and so on up to one block. */
export interface Peaks { mips: Uint16Array[]; widths: number[]; heights: number[] }

/** Samples per side of the smallest bounds block. */
export const MINMAX_BLOCK = 16;

const PARALLEL = 8;

/** Runs `use` for every tile as soon as it is decoded. The first failure stops the other downloads. */
async function eachTile<T>(level: TileLevel, o: LoadOptions, load: (url: string, i: number, signal: AbortSignal, progress: FileProgress) => Promise<T>, use: (data: T, i: number) => Promise<void> | void) {
  const abort = linkedAbort(o.signal);
  const progress = new FileProgress(level.tiles.map((t) => t.bytes), o.onProgress);
  await forEachLimit(level.tiles, PARALLEL, async (t, i) => {
    const data = await load(fileUrl(t.file, o.base), i, abort.signal, progress);
    await yieldToMain();
    await use(data, i);
    progress.finished(i);
  }, abort.stop);
}

/** Copies a tile into the array of the whole level. */
function place<A extends Uint8Array | Uint16Array>(into: A, size: number, data: A, tile: number, tx: number, ty: number) {
  for (let y = 0; y < tile; y++) into.set(data.subarray(y * tile, (y + 1) * tile), (ty * tile + y) * size + tx * tile);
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

/** Loads one height level: the raster with mips, its bounds pyramid and the samples for physics. */
export async function loadHeightLevel(device: GPUDevice, level: HeightLevelInfo, onProgress?: ProgressFn, o: LoadOptions = {}): Promise<HeightLevel> {
  const { size, tile, min, max } = level;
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
    await eachTile(level, { onProgress, ...o },
      (url, i, signal, p) => pool.run<'height'>({ kind: 'height', url, samples: tile }, { signal, onBytes: (b) => p.received(i, b) }),
      async (data, i) => {
        const { tx, ty } = level.tiles[i];
        device.queue.writeTexture({ texture, origin: [tx * tile, ty * tile] }, data, { bytesPerRow: tile * 2 }, [tile, tile]);
        await yieldToMain();
        place(cpu, size, data, tile, tx, ty);
      });

    await generateMips(device, texture, { filter: 'average' });
    const [blocks, combine, first, next] = await pipelines;
    const encoder = device.createCommandEncoder({ label: 'height bounds' });
    fillPyramid(device, encoder, texture, minmax, blocks, combine);
    const peaks = await readPeaks(device, encoder, texture, first, next);
    return { texture, minmax, cpu, peaks, size, min, max };
  } catch (e) {
    texture.destroy();
    minmax.destroy();
    throw e;
  }
}

export interface SurfaceLevel {
  /** r8uint, one mip. Read it with textureLoad. The class numbers are in docs/BRIEF.md. */
  texture: GPUTexture;
  /** The same classes for the CPU, row by row from the north, west to east. */
  cpu: Uint8Array;
  size: number;
}

/** Loads the surface classes of a level (surf_*.gz). */
export async function loadSurfaceLevel(device: GPUDevice, level: TileLevel, onProgress?: ProgressFn, o: LoadOptions = {}): Promise<SurfaceLevel> {
  const { size, tile } = level;
  const label = o.label ?? 'surface classes';
  checkTiles(level, label);
  const cpu = new Uint8Array(size * size);
  // RENDER_ATTACHMENT only because Dawn can then clear the texture without a staging buffer of its full size.
  const texture = device.createTexture({ label, format: 'r8uint', size: [size, size], usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST | GPUTextureUsage.COPY_SRC | GPUTextureUsage.RENDER_ATTACHMENT });
  try {
    await eachTile(level, { onProgress, ...o },
      (url, i, signal, p) => pool.run<'gzip'>({ kind: 'gzip', url, size: tile * tile }, { signal, onBytes: (b) => p.received(i, b) }),
      (data, i) => {
        const { tx, ty } = level.tiles[i];
        device.queue.writeTexture({ texture, origin: [tx * tile, ty * tile] }, data, { bytesPerRow: tile }, [tile, tile]);
        place(cpu, size, data, tile, tx, ty);
      });
    return { texture, cpu, size };
  } catch (e) {
    texture.destroy();
    throw e;
  }
}
