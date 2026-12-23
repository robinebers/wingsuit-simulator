import { BlockEncoder, createBlockTexture } from './bcn';
import { AssetError } from './fetch';
import type { Picture } from './finer';
import { forEachLimit, mipCount, mipSize, Slots, temporaryMemory } from './gpu';
import { reduce, reducer } from './mips';
import { pool } from './pool';
import { checkTiles, FileProgress, fileUrl, linkedAbort, type LoadOptions, type TileLevel, type TileRef } from './tiles';

/** Tiles that are downloading, decoding or waiting for the GPU. Each holds 16 MB when decoded. */
const PARALLEL = 8;
/** Tiles that the GPU works on at the same time. */
const GPU_SLOTS = 2;
/** Mip 1 texels on each side of a tile border that are done again when both sides are there: one block. */
const EDGE = 4;
/** Texels kept from each side of a border, enough for the 8 x 8 kernel around EDGE texels of mip 1. */
const STRIP = 12;

/** Reduced colour before compression: sRGB encoded with 10 bits, four times finer than its source. */
const REDUCED = 'rgb10a2unorm';

/** Made once per device, however often they are asked for. */
export const colorPipelines = (device: GPUDevice) => Promise.all([
  BlockEncoder.create(device, 'bc7-opaque'),
  reducer(device, 'sharp', REDUCED),
  reducer(device, 'sharp', 'rgba8unorm'),
]);

/** The tiles that loadColorLevel has loaded at half the resolution. They go over mip 0 in place, for Finer or a GradualEncoder. */
export function laterTiles({ tile, tiles }: TileLevel, texture: GPUTexture, base?: string): Picture[] {
  const options = { format: 'bc7-opaque', srgb: true, size: [tile, tile], mips: 1 } satisfies Picture['options'];
  return tiles.filter((t) => t.small).map((t) => ({ url: fileUrl(t.file, base), options, texture, to: { x: t.tx * tile, y: t.ty * tile } }));
}

/**
 * Loads a tiled aerial image into one bc7-rgba-unorm-srgb texture with all mips. Alpha is not meaningful.
 *
 * Every tile is uploaded, compressed, reduced to its part of mip 1 and that part compressed too. Then its memory serves
 * the next tile. Blocks of mip 1 next to a tile border depend on both sides, so each tile leaves its edges in strip
 * textures, and those blocks are made again from the strips when all tiles are through. Mip 2 is then filtered from the
 * complete mip 1 and all others from an uncompressed mip 2. The filter never sees a tile border: there are no seams.
 *
 * A tile with a small version starts with that as its mip 1, and enlarged as its mip 0, see laterTiles().
 */
export async function loadColorLevel(device: GPUDevice, level: TileLevel | TileRef[], o: LoadOptions & { tile?: number; /** Half the resolution. */ shrink?: boolean } = {}): Promise<GPUTexture> {
  if (Array.isArray(level)) {
    const tile = o.tile ?? 2048;
    level = { size: (1 + Math.max(...level.map((t) => Math.max(t.tx, t.ty)))) * tile, tile, tiles: level };
  }
  // The small version of a tile has the size that is asked for already.
  if (o.shrink) level = { ...level, size: level.size / 2, tile: level.tile / 2, tiles: level.tiles.map((t) => (t.small ? { ...t, ...t.small, small: undefined } : t)) };
  const { size, tile, tiles } = level;
  const label = o.label ?? 'color';
  checkTiles(level, label);
  if (tile % 8) throw new Error(`${label}: the tile size ${tile} is not a multiple of 8.`);
  if (size > device.limits.maxTextureDimension2D) throw new Error(`${label}: ${size} exceeds the device's texture size limit of ${device.limits.maxTextureDimension2D}.`);

  const n = size / tile;
  const half = tile / 2;
  const slotCount = Math.min(GPU_SLOTS, tiles.length);
  const stripBytes = 2 * (n - 1) * 2 * STRIP * size * 4;
  const release = await temporaryMemory.reserve(Math.max(
    n > 1 ? size * size : 0, // Dawn's staging buffer, see below
    slotCount * tile * tile * 7.25 + Math.min(PARALLEL, tiles.length) * tile * tile * 4 + stripBytes,
    size * size * 0.4, // mips from 2 on and their blocks
  ));

  const abort = linkedAbort(o.signal);
  const progress = new FileProgress(tiles.map((t) => (t.small ?? t).bytes), o.onProgress);
  const temporary: { destroy(): void }[] = [];
  const temp = <T extends { destroy(): void }>(t: T): T => { temporary.push(t); return t; };
  const clearTemporary = () => { for (const t of temporary.splice(0)) t.destroy(); };
  const texture = createBlockTexture(device, label, 'bc7-rgba-unorm-srgb', size, size);
  const mips = texture.mipLevelCount;
  const mipView = (mip: number) => texture.createView({ baseMipLevel: mip, mipLevelCount: 1 });
  try {
    // Dawn zeroes a compressed mip before the first write to a part of it, from a staging buffer as large as the mip
    // (256 MB here). Provoke that now, while nothing else is allocated.
    if (n > 1) {
      for (const mipLevel of [0, 1]) device.queue.writeTexture({ texture, mipLevel }, new Uint8Array(16), { bytesPerRow: 16 }, [4, 4]);
      await device.queue.onSubmittedWorkDone();
    }
    const [encoder, shrink, enlarge] = await colorPipelines(device);
    const image = (name: string, w: number, h: number) => temp(device.createTexture({
      label: `${label} ${name}`, format: 'rgba8unorm', viewFormats: ['rgba8unorm-srgb'], size: [w, h],
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST | GPUTextureUsage.COPY_SRC | GPUTextureUsage.RENDER_ATTACHMENT,
    }));
    const reduced = (name: string, w: number, h: number, mipLevelCount = 1) => temp(device.createTexture({
      label: `${label} ${name}`, format: REDUCED, size: [w, h], mipLevelCount, usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.RENDER_ATTACHMENT,
    }));
    const linear = (t: GPUTexture) => t.createView({ format: 'rgba8unorm-srgb' });
    const s = 2 * STRIP;
    const columns = n > 1 ? image('columns', (n - 1) * s, size) : null;
    const rows = n > 1 ? image('rows', size, (n - 1) * s) : null;
    const slots = new Slots(Array.from({ length: slotCount }, () => ({
      tile: image('tile', tile, tile), small: tiles.some((t) => t.small) ? image('small tile', half, half) : null, half: reduced('half', half, half), blocks: temp(encoder.createBuffer(tile, tile)),
    })));

    await forEachLimit(tiles, PARALLEL, async ({ tx, ty, file, small }, i) => {
      const url = fileUrl(small?.file ?? file, o.base);
      const side = small ? half : tile;
      const picture = await pool.run<'image'>({ kind: 'image', url, side: o.shrink ? tile : undefined }, { signal: abort.signal, onBytes: (b) => progress.received(i, b) });
      const slot = await slots.take();
      try {
        if (picture.width !== side || picture.height !== side) throw new AssetError(url, `The tile has ${picture.width} x ${picture.height} pixels instead of ${side} x ${side}`);
        device.queue.copyExternalImageToTexture({ source: picture }, { texture: small ? slot.small! : slot.tile }, [side, side]);
        picture.close();

        const commands = device.createCommandEncoder({ label: `${label} tile` });
        const used: GPUBuffer[] = [];
        if (small) used.push(reduce(device, commands, enlarge, { colour: 'linear', source: linear(slot.small!), target: slot.tile.createView(), from: [0, 0, half, half], to: [0, 0, tile, tile] }));
        used.push(...encoder.encode(commands, slot.tile.createView(), { w: tile, h: tile }, slot.blocks, { texture, x: tx * tile, y: ty * tile }));
        if (mips > 1) {
          if (!small) used.push(reduce(device, commands, shrink, { colour: 'linear', source: linear(slot.tile), target: slot.half.createView(), from: [0, 0, tile, tile], to: [0, 0, half, half] }));
          used.push(...encoder.encode(commands, (small ? slot.small! : slot.half).createView(), { w: half, h: half }, slot.blocks, { texture, mip: 1, x: tx * half, y: ty * half }));
        }
        const keep = (from: [number, number], strip: GPUTexture, to: [number, number], extent: [number, number]) =>
          commands.copyTextureToTexture({ texture: slot.tile, origin: from }, { texture: strip, origin: to }, extent);
        if (tx > 0) keep([0, 0], columns!, [(tx - 1) * s + STRIP, ty * tile], [STRIP, tile]);
        if (tx < n - 1) keep([tile - STRIP, 0], columns!, [tx * s, ty * tile], [STRIP, tile]);
        if (ty > 0) keep([0, 0], rows!, [tx * tile, (ty - 1) * s + STRIP], [tile, STRIP]);
        if (ty < n - 1) keep([0, tile - STRIP], rows!, [tx * tile, ty * s], [tile, STRIP]);
        device.queue.submit([commands.finish()]);
        for (const b of used) b.destroy();
        await device.queue.onSubmittedWorkDone();
      } finally {
        picture.close();
        slots.give(slot);
      }
      progress.finished(i);
    }, abort.stop);

    // The blocks of mip 1 along the tile borders, one job per border. Where two cross, both give the same result.
    if (n > 1) {
      const long = size / 2;
      const across = reduced('columns of mip 1', 2 * EDGE, long);
      const along = reduced('rows of mip 1', long, 2 * EDGE);
      const blocks = temp(encoder.createBuffer(2 * EDGE, long)); // rows are padded to 256 bytes, so this is the larger one
      const commands = device.createCommandEncoder({ label: `${label} borders` });
      const used: GPUBuffer[] = [];
      for (let b = 1; b < n; b++) {
        const at = b * half - EDGE;
        const strip = (b - 1) * s;
        const offset = strip + STRIP - 2 * EDGE;
        used.push(
          reduce(device, commands, shrink, { colour: 'linear', source: linear(columns!), target: across.createView(), from: [strip, 0, s, size], to: [0, 0, 2 * EDGE, long], offset: [offset, 0], scale: [2, 2] }),
          ...encoder.encode(commands, across.createView(), { w: 2 * EDGE, h: long }, blocks, { texture, mip: 1, x: at, y: 0 }),
          reduce(device, commands, shrink, { colour: 'linear', source: linear(rows!), target: along.createView(), from: [0, strip, size, s], to: [0, 0, long, 2 * EDGE], offset: [0, offset], scale: [2, 2] }),
          ...encoder.encode(commands, along.createView(), { w: long, h: 2 * EDGE }, blocks, { texture, mip: 1, x: 0, y: at }),
        );
      }
      device.queue.submit([commands.finish()]);
      for (const b of used) b.destroy();
      await device.queue.onSubmittedWorkDone();
    }
    clearTemporary();

    // The other mips. Each is copied as a whole, which needs no zeroing first.
    if (mips > 2) {
      const w2 = mipSize(size, 2);
      const blocks = temp(encoder.createBuffer(w2, w2));
      const chain = reduced('mips', w2, w2, mips - 2);
      const chainView = (mip: number) => chain.createView({ baseMipLevel: mip - 2, mipLevelCount: 1 });
      for (let mip = 2; mip < mips; mip++) {
        const w = mipSize(size, mip);
        const above = mipSize(size, mip - 1);
        const commands = device.createCommandEncoder({ label: `${label} mip ${mip}` });
        const used = [
          reduce(device, commands, shrink, { colour: mip === 2 ? 'linear' : 'encoded', source: mip === 2 ? mipView(1) : chainView(mip - 1), target: chainView(mip), from: [0, 0, above, above], to: [0, 0, w, w] }),
          ...encoder.encode(commands, chainView(mip), { w, h: w }, blocks, { texture, mip }),
        ];
        device.queue.submit([commands.finish()]);
        for (const b of used) b.destroy();
      }
      await device.queue.onSubmittedWorkDone();
    }
    return texture;
  } catch (e) {
    texture.destroy();
    throw e;
  } finally {
    clearTemporary();
    release();
  }
}
