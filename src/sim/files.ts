import { housesIntoGrid, type GridData } from './grid';

/** BuildingData of world.ts as arrays that a worker can hand over. */
export interface Solid { points: Float32Array<ArrayBuffer>; start: Uint32Array<ArrayBuffer>; base: Float32Array<ArrayBuffer>; top: Float32Array<ArrayBuffer>; grid: GridData }

/** What one can hit of the houses in public/world/buildings.bin.gz, 16 numbers each. Format: docs/assets/vectors.md. */
export function parseBuildings(houses: Uint32Array): Solid {
  const v = new Float32Array(houses.buffer, houses.byteOffset, houses.length);
  const points: number[] = [], start = [0], base: number[] = [], top: number[] = [];
  for (let i = 0; i < houses.length; i += 16) {
    const category = houses[i + 9] & 255;
    // Bridges and retaining walls are not boxes one could stand in for.
    if (category === 9 || category === 10) continue;
    const [x, ground, z, height, ax, az, a, b, eave] = v.subarray(i, i + 9);
    for (const [p, q] of [[a, b], [a, -b], [-a, -b], [-a, b]]) points.push(x + ax * p - az * q, z + az * p + ax * q);
    start.push(points.length / 2);
    base.push(ground - 2);
    // Half way up the roof: the box stands for a gable.
    top.push(ground + eave + (height - eave) * 0.5);
  }
  const solid = { points: Float32Array.from(points), start: Uint32Array.from(start), base: Float32Array.from(base), top: Float32Array.from(top) };
  return { ...solid, grid: housesIntoGrid(solid, 8192) };
}
