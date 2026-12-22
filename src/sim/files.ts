import type { BuildingData, TreeData } from './world';

// Readers for the obstacle files in public/world. Formats: docs/assets/heights.md and docs/assets/vectors.md.

/** 12 bytes per tree: f32 x, f32 z, u8 height / 0.25 m, u8 crown radius / 0.1 m, u8 species, u8 seed. Shrubs bend, so they are left out. */
export function parseTrees(bytes: Uint8Array, m: { count: number; stride: number; species: { id: number; name: string }[] }): TreeData {
  const v = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength), shrub = m.species.find((s) => s.name === 'shrub')?.id ?? -1;
  let n = 0;
  for (let i = 0; i < m.count; i++) if (bytes[i * m.stride + 10] !== shrub) n++;
  const t = { x: new Float32Array(n), z: new Float32Array(n), height: new Float32Array(n), radius: new Float32Array(n) };
  for (let i = 0, k = 0; i < m.count; i++) {
    const o = i * m.stride;
    if (bytes[o + 10] === shrub) continue;
    t.x[k] = v.getFloat32(o, true);
    t.z[k] = v.getFloat32(o + 4, true);
    t.height[k] = bytes[o + 8] * 0.25;
    t.radius[k++] = bytes[o + 9] * 0.1;
  }
  return t;
}

/** The first nine f32 of a record: x, ground, z, height, axis x, axis z, half length, half width, eave height. Then u8 category. */
export function parseBuildings(bytes: Uint8Array, s: { offset: number; stride: number; count: number }): BuildingData {
  const v = new DataView(bytes.buffer, bytes.byteOffset + s.offset, s.count * s.stride);
  const points: number[] = [], start = [0], base: number[] = [], top: number[] = [];
  for (let i = 0; i < s.count; i++) {
    const f = (k: number) => v.getFloat32(i * s.stride + k * 4, true), category = v.getUint8(i * s.stride + 36);
    // Bridges and retaining walls are not boxes one could stand in for.
    if (category === 9 || category === 10) continue;
    const x = f(0), z = f(2), ax = f(4), az = f(5), a = f(6), b = f(7);
    for (const [p, q] of [[a, b], [a, -b], [-a, -b], [-a, b]]) points.push(x + ax * p - az * q, z + az * p + ax * q);
    start.push(points.length / 2);
    base.push(f(1) - 2);
    // Half way up the roof: the box stands for a gable.
    top.push(f(1) + f(8) + (f(3) - f(8)) * 0.5);
  }
  return { points: Float32Array.from(points), start: Uint32Array.from(start), base: Float32Array.from(base), top: Float32Array.from(top) };
}
