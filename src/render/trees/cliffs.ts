/**
 * Trees on the valley walls. The survey counts a tree from the height raster, which is wrong where a wall stands (docs/assets/cliffs.md).
 * There the coarse distance field of the walls says where the ground really is.
 */
import { AssetError, loadGzip, loadJSON } from '../../engine/assets';

/** Walls are only used once the terrain draws them, otherwise the trees would float. */
export const TERRAIN_DRAWS_CLIFFS = Object.keys(import.meta.glob('../terrain/cliffs.ts')).length > 0;

interface Sdf { file: string; raw: number; cell: number; samples: number; stride: number; range: number; i0: number; k0: number; nx: number; nz: number; slots: number; count: number }

export class CliffField {
  private readonly first: Uint32Array;
  private readonly lowest: Int32Array;
  private readonly slot: Int32Array;
  private readonly d: Int8Array;
  constructor(private readonly m: Sdf, data: Uint8Array<ArrayBuffer>) {
    const c = m.nx * m.nz;
    const at = data.byteOffset;
    this.first = new Uint32Array(data.buffer, at, c + 1);
    this.lowest = new Int32Array(data.buffer, at + 4 * (c + 1), c);
    this.slot = new Int32Array(data.buffer, at + 4 * (2 * c + 1), m.slots);
    this.d = new Int8Array(data.buffer, at + 4 * (2 * c + 1 + m.slots), 512 * m.count);
  }

  private column(x: number, z: number): number {
    const S = this.m.cell * this.m.stride;
    const i = Math.floor(x / S) - this.m.i0;
    const k = Math.floor(z / S) - this.m.k0;
    if (i < 0 || k < 0 || i >= this.m.nx || k >= this.m.nz) return -1;
    const c = k * this.m.nx + i;
    return this.first[c + 1] > this.first[c] ? c : -1;
  }

  /** Metres to the surface, negative in rock. NaN where the raster is right. */
  distance(x: number, y: number, z: number): number {
    const c = this.column(x, z);
    if (c < 0) return NaN;
    const { cell, stride, range } = this.m;
    const S = cell * stride;
    const j = Math.floor(y / S);
    const q = j - this.lowest[c];
    if (q < 0) return -range;
    if (q >= this.first[c + 1] - this.first[c]) return range;
    const b = this.slot[this.first[c] + q];
    if (b < 0) return b === -1 ? range : -range;
    const u = (x - Math.floor(x / S) * S) / cell, v = (y - j * S) / cell, w = (z - Math.floor(z / S) * S) / cell;
    const a = Math.min(u | 0, 6), e = Math.min(v | 0, 6), f = Math.min(w | 0, 6);
    const o = b * 512 + a + 8 * (e + 8 * f);
    const d = this.d;
    const lerp = (p: number, r: number, t: number) => p + (r - p) * t;
    const plane = (m: number) => lerp(lerp(d[m], d[m + 1], u - a), lerp(d[m + 8], d[m + 9], u - a), v - e);
    return (lerp(plane(o), plane(o + 64), w - f) * range) / 127;
  }

  /** The highest ground at (x, z) and how level it is there (1 flat, 0 vertical). Null where the raster is right. */
  ground(x: number, z: number): { y: number; level: number } | null {
    const c = this.column(x, z);
    if (c < 0) return null;
    const S = this.m.cell * this.m.stride;
    let y = (this.lowest[c] + this.first[c + 1] - this.first[c]) * S + 1;
    const floor = this.lowest[c] * S - 2;
    let d = this.distance(x, y, z);
    // Walk down through the air. Next to a steep wall the distance is short for a long way, so take at least a quarter metre.
    while (y > floor && d > 0) { y -= Math.max(0.9 * d, 0.25); d = this.distance(x, y, z); }
    if (!(d <= 0)) return null;
    let hi = y + 0.5;
    while (this.distance(x, hi, z) <= 0) hi += 0.5;
    for (let i = 0; i < 12; i++) { const mid = (y + hi) / 2; if (this.distance(x, mid, z) <= 0) y = mid; else hi = mid; }
    const g = (dx: number, dy: number, dz: number) => { const p = this.distance(x + dx, y + dy, z + dz), q = this.distance(x - dx, y - dy, z - dz); return (Number.isNaN(p) ? 0 : p) - (Number.isNaN(q) ? 0 : q); };
    const nx = g(1, 0, 0), ny = g(0, 1, 0), nz = g(0, 0, 1);
    return { y, level: ny / (Math.hypot(nx, ny, nz) || 1) };
  }
}

export async function loadCliffField(): Promise<CliffField | null> {
  try {
    const m = await loadJSON<{ sdf?: Sdf }>('/world/cliffs.json');
    return m.sdf ? new CliffField(m.sdf, await loadGzip(`/world/${m.sdf.file}`, { size: m.sdf.raw })) : null;
  } catch (e) {
    if (e instanceof AssetError && e.status === 404) return null;
    throw e;
  }
}

/** Offsets tried when a stem stands on a face: the crown the laser saw leans out over its foot. Metres, nearest first. */
const NEARBY = [0, 1.2, 2.2, 3.4].flatMap((r) => (r ? Array.from({ length: 8 }, (_, i) => [r * Math.cos((i * Math.PI) / 4), r * Math.sin((i * Math.PI) / 4)]) : [[0, 0]]));

/**
 * Stands the trees of the walls on the real rock. Changes position and height in `raw` (survey records, 12 bytes) and returns
 * the elevation of every foot it moved, NaN for all others. Trees without a ledge, or whose surveyed top is rock, get height 0.
 */
export function standOnCliffs(raw: Uint8Array<ArrayBuffer>, count: number, field: CliffField, rasterAt: (x: number, z: number) => number) {
  const f = new Float32Array(raw.buffer, raw.byteOffset, count * 3);
  const feet = new Float32Array(count).fill(NaN);
  let moved = 0;
  let dropped = 0;
  for (let i = 0; i < count; i++) {
    const x = f[i * 3];
    const z = f[i * 3 + 1];
    if (!raw[i * 12 + 8] || Number.isNaN(field.distance(x, 0, z))) continue;
    const top = rasterAt(x, z) + raw[i * 12 + 8] * 0.25;
    let best: { x: number; z: number; y: number } | null = null;
    for (const [dx, dz] of NEARBY) {
      const g = field.ground(x + dx, z + dz);
      const h = g ? top - g.y : 0;
      if (g && g.level > 0.5 && h > 1.5 && h < 42) { best = { x: x + dx, z: z + dz, y: g.y }; break; }
    }
    if (best) {
      f[i * 3] = best.x;
      f[i * 3 + 1] = best.z;
      raw[i * 12 + 8] = Math.max(6, Math.min(255, Math.round((top - best.y) * 4)));
      feet[i] = best.y;
      moved++;
    } else {
      raw[i * 12 + 8] = 0;
      raw[i * 12 + 9] = 0;
      dropped++;
    }
  }
  return { feet, moved, dropped };
}
