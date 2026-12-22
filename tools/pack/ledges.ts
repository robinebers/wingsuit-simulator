/**
 * Trees on the valley walls. The survey counts a tree from the height raster, which is wrong where a wall stands (docs/assets/cliffs.md).
 * There the coarse distance field of the walls says where the ground really is.
 */
import { NEARBY } from '../../src/engine/assets/packed/trees';
import type { CliffField } from '../../src/sim/cliffs';

/** The highest ground of the field at (x, z) and how level it is there (1 flat, 0 vertical). Null where the raster is right. */
function highest(field: CliffField, x: number, z: number): { y: number; level: number } | null {
  const [low, high] = field.span(x, z);
  if (!(high > low)) return null;
  let y = high + 1;
  let d = field.distance(x, y, z);
  // Walk down through the air. Next to a steep wall the distance is short for a long way, so take at least a quarter metre.
  while (y > low - 2 && d > 0) { y -= Math.max(0.9 * d, 0.25); d = field.distance(x, y, z); }
  if (!(d <= 0)) return null;
  let hi = y + 0.5;
  while (field.distance(x, hi, z) <= 0) hi += 0.5;
  for (let i = 0; i < 12; i++) { const mid = (y + hi) / 2; if (field.distance(x, mid, z) <= 0) y = mid; else hi = mid; }
  const g = (dx: number, dy: number, dz: number) => { const p = field.distance(x + dx, y + dy, z + dz), q = field.distance(x - dx, y - dy, z - dz); return (Number.isNaN(p) ? 0 : p) - (Number.isNaN(q) ? 0 : q); };
  const nx = g(1, 0, 0), ny = g(0, 1, 0), nz = g(0, 0, 1);
  return { y, level: ny / (Math.hypot(nx, ny, nz) || 1) };
}

/**
 * Stands the trees of the walls on the real rock. Changes position and height in `raw` (survey records, 12 bytes) and returns
 * the elevation of every foot it moved, NaN for all others, and which of the places in NEARBY it took. Trees without a ledge, or whose surveyed top is rock, get height 0.
 */
export function standOnCliffs(raw: Uint8Array<ArrayBuffer>, count: number, field: CliffField, rasterAt: (x: number, z: number) => number) {
  const f = new Float32Array(raw.buffer, raw.byteOffset, count * 3);
  const feet = new Float32Array(count).fill(NaN);
  const places = new Uint8Array(count);
  let moved = 0;
  let dropped = 0;
  for (let i = 0; i < count; i++) {
    const x = f[i * 3];
    const z = f[i * 3 + 1];
    if (!raw[i * 12 + 8] || Number.isNaN(field.distance(x, 0, z))) continue;
    const top = rasterAt(x, z) + raw[i * 12 + 8] * 0.25;
    let best: { x: number; z: number; y: number; place: number } | null = null;
    for (const [place, [dx, dz]] of NEARBY.entries()) {
      const g = highest(field, x + dx, z + dz);
      const h = g ? top - g.y : 0;
      if (g && g.level > 0.5 && h > 1.5 && h < 42) { best = { x: x + dx, z: z + dz, y: g.y, place }; break; }
    }
    if (best) {
      f[i * 3] = best.x;
      f[i * 3 + 1] = best.z;
      raw[i * 12 + 8] = Math.max(6, Math.min(255, Math.round((top - best.y) * 4)));
      feet[i] = best.y;
      places[i] = best.place;
      moved++;
    } else {
      raw[i * 12 + 8] = 0;
      raw[i * 12 + 9] = 0;
      dropped++;
    }
  }
  return { feet, places, moved, dropped };
}
