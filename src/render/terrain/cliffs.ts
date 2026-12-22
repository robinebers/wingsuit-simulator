/** Loads the laser-measured valley walls (docs/assets/cliffs.md) into textures for cliff.wgsl. Works without them. */
import { loadGzip, loadJSON, loadPacked } from '../../engine/assets';
import type { Engine } from '../../engine/engine';

interface Manifest {
  count: number;
  files: { file: string; count: number }[];
  mask: { tile: number; tiles: { tx: number; ty: number; file: string }[] };
}

export interface Cliffs {
  table: GPUTexture;
  bricks: GPUTexture;
  mask: GPUTexture;
  /** Lowest and highest brick per 16 m square of level 0, metres, or null. 512 per side, interleaved. */
  bounds: Float32Array | null;
}
export const CLIFF_CELL = 16;
export const CLIFF_CELLS = 512;

/** Key and brick are whole numbers in floats: integer textures are a kind of their own, which costs Safari 0.3 s per pipeline. */
const TABLE_FORMAT = 'rg32float';
const NO_BRICK = -1;
const MOST_BRICKS = 65536;
const PER_SIDE = 102;

export async function loadCliffs(eng: Engine): Promise<Cliffs> {
  const { device } = eng;
  const { TEXTURE_BINDING, COPY_DST } = GPUTextureUsage;
  const base = new URLSearchParams(location.search).get('cliffs') ?? undefined;   // another folder, for tests
  const none = (): Cliffs => {
    const table = device.createTexture({ label: 'terrain cliffs none', size: [1, 1], format: TABLE_FORMAT, usage: TEXTURE_BINDING | COPY_DST });
    device.queue.writeTexture({ texture: table }, new Float32Array([NO_BRICK, 0]), { bytesPerRow: 8 }, [1, 1]);
    return {
      table, bounds: null,
      bricks: device.createTexture({ label: 'terrain cliffs none', size: [5, 5, 5], dimension: '3d', format: 'r8snorm', usage: TEXTURE_BINDING }),
      mask: device.createTexture({ label: 'terrain cliffs none', size: [4, 4], format: 'r8unorm', usage: TEXTURE_BINDING }),
    };
  };
  const manifest = await loadJSON<Manifest>('cliffs.json', { base }).catch(() => null);
  if (!manifest?.count) return none();
  if (manifest.count > MOST_BRICKS) console.error(`[terrain] ${manifest.count} laser bricks, only ${MOST_BRICKS} fit`);

  try {
    const [files, masks] = await Promise.all([
      Promise.all(manifest.files.map((f) => loadPacked('bricks', f.file, { base }))),
      Promise.all(manifest.mask.tiles.map((t) => loadGzip(t.file, { base }))),
    ]);
    const layers = Math.ceil(manifest.count / (PER_SIDE * PER_SIDE));
    const bricks = device.createTexture({ label: 'terrain cliff bricks', size: [PER_SIDE * 5, PER_SIDE * 5, layers * 5], dimension: '3d', format: 'r8snorm', usage: TEXTURE_BINDING | COPY_DST });
    const slots = 2 ** Math.ceil(Math.log2(manifest.count * 1.8));
    const width = 2 ** Math.ceil(Math.log2(slots) / 2);
    const table = new Float32Array(slots * 2).fill(NO_BRICK);
    const bounds = new Float32Array(CLIFF_CELLS * CLIFF_CELLS * 2);
    for (let i = 0; i < bounds.length; i += 2) { bounds[i] = Infinity; bounds[i + 1] = -Infinity; }

    // Bricks are gathered into slabs of 5 slices.
    const side = PER_SIDE * 5;
    let slab = new Uint8Array(side * side * 5);
    let index = 0;
    const flush = (layer: number) => {
      device.queue.writeTexture({ texture: bricks, origin: [0, 0, layer * 5] }, slab, { bytesPerRow: side, rowsPerImage: side }, [side, side, 5]);
      slab = new Uint8Array(side * side * 5);
    };
    for (let f = 0; f < files.length; f++) {
      const n = manifest.files[f].count;
      const raw = files[f];
      const at = new Int16Array(raw.buffer.slice(raw.byteOffset, raw.byteOffset + n * 6));
      for (let b = 0; b < n; b++, index++) {
        const x = at[b * 3], y = at[b * 3 + 1], z = at[b * 3 + 2];
        const key = ((x + 1152) | ((z + 1024) << 11) | (y << 22)) >>> 0;
        let h = Math.imul(key, 2654435769) >>> 0;
        h = ((h ^ (h >>> 15)) >>> 0) & (slots - 1);
        while (table[h * 2] !== NO_BRICK) h = (h + 1) & (slots - 1);
        table[h * 2] = key & 0xffffff;
        table[h * 2 + 1] = (key >>> 24) * 65536 + index;
        const o = (((z + 1024) >> 2) * CLIFF_CELLS + ((x + 1152) >> 2)) * 2;
        bounds[o] = Math.min(bounds[o], y * 4);
        bounds[o + 1] = Math.max(bounds[o + 1], y * 4 + 4);

        const k = index % (PER_SIDE * PER_SIDE);
        const to = Math.floor(k / PER_SIDE) * 5 * side + (k % PER_SIDE) * 5;
        const from = n * 7 + b * 125;
        for (let s = 0; s < 5; s++) for (let r = 0; r < 5; r++) {
          const q = from + s * 25 + r * 5;
          const t = to + s * side * side + r * side;
          slab[t] = raw[q]; slab[t + 1] = raw[q + 1]; slab[t + 2] = raw[q + 2]; slab[t + 3] = raw[q + 3]; slab[t + 4] = raw[q + 4];
        }
        if (k === PER_SIDE * PER_SIDE - 1) {
          flush(Math.floor(index / (PER_SIDE * PER_SIDE)));
          await new Promise((r) => setTimeout(r));
        }
      }
    }
    if (index % (PER_SIDE * PER_SIDE)) flush(Math.floor(index / (PER_SIDE * PER_SIDE)));
    const tableTexture = device.createTexture({ label: 'terrain cliff table', size: [width, slots / width], format: TABLE_FORMAT, usage: TEXTURE_BINDING | COPY_DST });
    device.queue.writeTexture({ texture: tableTexture }, table, { bytesPerRow: width * 8 }, [width, slots / width]);

    // Every second sample of the mask is enough, it is smooth.
    const tile = manifest.mask.tile;
    const half = tile / 2;
    const mask = device.createTexture({ label: 'terrain cliff mask', size: [half * 4, half * 4], format: 'r8unorm', usage: TEXTURE_BINDING | COPY_DST });
    manifest.mask.tiles.forEach((t, i) => {
      const m = masks[i];
      const small = new Uint8Array(half * half);
      for (let y = 0; y < half; y++)
        for (let x = 0; x < half; x++) {
          const q = y * 2 * tile + x * 2;
          small[y * half + x] = (m[q] + m[q + 1] + m[q + tile] + m[q + tile + 1] + 2) >> 2;
        }
      device.queue.writeTexture({ texture: mask, origin: [t.tx * half, t.ty * half] }, small, { bytesPerRow: half }, [half, half]);
    });
    return { table: tableTexture, bricks, mask, bounds };
  } catch (e) {
    console.error('[terrain] laser cliffs could not be loaded, using the height raster:', e);
    return none();
  }
}
