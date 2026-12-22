/** The surveyed trees (public/world/trees.bin.gz, docs/assets/heights.md): records for the GPU, and all but the shrubs for the simulation. */
import { sortIntoGrid, type GridData } from '../../../sim/grid';
import type { Columns } from './columns';

export interface Trees {
  count: number;
  /** 12 bytes per tree: f32 x, f32 z, u8 height / 0.25 m (0: no tree), u8 crown radius / 0.1 m, u8 species, u8 seed. */
  records: Uint8Array<ArrayBuffer>;
  /** Elevation of the foot for trees on the valley walls, NaN for all that stand on the terrain. */
  feet: Float32Array<ArrayBuffer>;
  /** First tree of every 64 m cell, row by row, and the total. */
  starts: Uint32Array<ArrayBuffer>;
  /** 8 x u32 per cell that has trees: column | row << 16, first tree, trees. */
  cells: Uint32Array<ArrayBuffer>;
  /** What one can hit. `y` is filled in by the simulation where it needs it. */
  solid: { x: Float32Array; z: Float32Array; y: Float32Array; height: Float32Array; radius: Float32Array; grid: GridData };
}

const SHRUB = 3;
const HALF = 8192, CELL = 64, CELLS = 256;
/** Places tried around a stem on a wall, metres, nearest first. The file names one by its number. */
export const NEARBY = [0, 1.2, 2.2, 3.4].flatMap((r) => (r ? Array.from({ length: 8 }, (_, i) => [r * Math.cos((i * Math.PI) / 4), r * Math.sin((i * Math.PI) / 4)]) : [[0, 0]]));

/** The seed of a tree comes from its place in steps of 1/16 m, as in tools/geo/heights/build_trees.py. */
export function treeSeed(x16: number, z16: number): number {
  // Bits 7 to 14 of the product of two 32-bit numbers: the low half is enough.
  return ((Math.imul(x16, 73856093) ^ Math.imul(z16, 19349663)) >>> 7) & 255;
}

export function unpackTrees(c: Columns): { result: Trees; transfer: ArrayBuffer[] } {
  const perCell = c.ints('perCell'), tall = c.bytes('tall');
  const count = perCell.reduce((a, b) => a + b, 0);
  const starts = new Uint32Array(CELLS * CELLS + 1), used: number[] = [];
  const kin = new Uint16Array(count);
  for (let i = 0, at = 0, k = 0; i < perCell.length; i++) {
    if (perCell[i]) { used.push((i % CELLS) | (Math.floor(i / CELLS) << 16), at, perCell[i], 0, 0, 0, 0, 0); kin.fill(tall[k++], at, at + perCell[i]); }
    starts[i + 1] = at += perCell[i];
  }
  const xl = c.bytes('xLow'), zl = c.bytes('zLow'), high = c.bytes('high'), species = c.bytes('species', kin);
  for (let i = 0; i < count; i++) kin[i] = kin[i] * 4 + species[i];
  const height = c.bytes('height', kin);
  for (let i = 0; i < count; i++) kin[i] = height[i] * 4 + species[i];
  const radius = c.bytes('radius', kin);

  const records = new Uint8Array(count * 12), f = new Float32Array(records.buffer);
  let n = 0;
  for (let cell = 0; cell < CELLS * CELLS; cell++) {
    const x0 = ((cell % CELLS) * CELL - HALF) * 16, z0 = (Math.floor(cell / CELLS) * CELL - HALF) * 16;
    for (let i = starts[cell]; i < starts[cell + 1]; i++) {
      const x = x0 + (xl[i] | ((high[i] & 3) << 8)), z = z0 + (zl[i] | ((high[i] >> 2) << 8)), o = i * 12;
      f[i * 3] = x / 16;
      f[i * 3 + 1] = z / 16;
      records[o + 8] = height[i];
      records[o + 9] = radius[i];
      records[o + 10] = species[i];
      records[o + 11] = treeSeed(x, z);
      if (height[i] && species[i] !== SHRUB) n++;
    }
  }
  const feet = new Float32Array(count).fill(NaN);
  const wall = c.ints('wall'), place = c.bytes('wallPlace'), foot = c.ints('wallFoot');
  for (let k = 0; k < wall.length; k++) {
    const i = wall[k], [dx, dz] = NEARBY[place[k]];
    f[i * 3] += dx;
    f[i * 3 + 1] += dz;
    feet[i] = foot[k] / 1000;
  }

  const solid = { x: new Float32Array(n), z: new Float32Array(n), y: new Float32Array(n), height: new Float32Array(n), radius: new Float32Array(n) };
  let widest = 0;
  for (let i = 0, k = 0; i < count; i++) {
    if (!height[i] || species[i] === SHRUB) continue;
    solid.x[k] = f[i * 3];
    solid.z[k] = f[i * 3 + 1];
    solid.y[k] = feet[i];
    solid.height[k] = height[i] * 0.25;
    solid.radius[k++] = radius[i] * 0.1;
    if (radius[i] > widest) widest = radius[i];
  }
  const grid = sortIntoGrid(solid, 32, HALF, Math.fround(widest * 0.1));
  const cells = Uint32Array.from(used);
  return {
    result: { count, records, feet, starts, cells, solid: { ...solid, grid } },
    transfer: [records.buffer, feet.buffer, starts.buffer, cells.buffer, ...Object.values(solid).map((a) => a.buffer), grid.start.buffer, grid.items.buffer, grid.top.buffer, grid.reach!.buffer],
  };
}
