/** The distance fields of the valley walls (cliffs_<n>.bin.gz, cliffs_sdf.bin.gz), unpacked to the plain layout of docs/assets/cliffs.md. */
import type { Columns } from './columns';

export const CONTEXTS = 16;
const KEY = 8192;
const clamp = (v: number) => (v < -127 ? -127 : v > 127 ? 127 : v);

/**
 * Goes through all samples in the order of the file. Neighbouring bricks share their outer samples: what an earlier brick has is
 * copied. For the others `value` gets the plane through the known samples next to it as a guess, and how rough it is there.
 */
export function walkBricks(out: Int8Array, side: number, corner: (brick: number, axis: number) => number, value: (guess: number, rough: number, at: number) => number) {
  const size = side ** 3, count = out.length / size, last = side - 1, X = 1, Y = side, Z = side * side;
  const place = new Map<number, number>();
  // For each of the 26 neighbours: its step in the key, and pairs of sample numbers here and there.
  const around: { step: number; pairs: Uint16Array }[] = [];
  for (let c = -1; c <= 1; c++) for (let b = -1; b <= 1; b++) for (let a = -1; a <= 1; a++) {
    if (!a && !b && !c) continue;
    const pairs: number[] = [], ok = (v: number) => v >= 0 && v < side;
    for (let q = 0; q < size; q++) {
      const x = (q % side) - a * last, y = (Math.floor(q / Y) % side) - b * last, z = Math.floor(q / Z) - c * last;
      if (ok(x) && ok(y) && ok(z)) pairs.push(q, x + Y * y + Z * z);
    }
    around.push({ step: a + KEY * (b + KEY * c), pairs: Uint16Array.from(pairs) });
  }
  const known = new Uint8Array(size);
  for (let brick = 0; brick < count; brick++) {
    const o = brick * size, key = corner(brick, 0) + KEY / 2 + KEY * (corner(brick, 1) + KEY / 2 + KEY * (corner(brick, 2) + KEY / 2));
    known.fill(0);
    for (const { step, pairs } of around) {
      const other = place.get(key + step);
      if (other === undefined) continue;
      for (let i = 0; i < pairs.length; i += 2) { out[o + pairs[i]] = out[other + pairs[i + 1]]; known[pairs[i]] = 1; }
    }
    place.set(key, o);
    for (let z = 0, q = 0; z < side; z++) for (let y = 0; y < side; y++) for (let x = 0; x < side; x++, q++) {
      if (known[q]) continue;
      const p = o + q;
      let guess = 0, rough = 0;
      if (x && y && z) {
        const a = out[p - X], b = out[p - Y], c = out[p - Z], ab = out[p - X - Y], ac = out[p - X - Z], bc = out[p - Y - Z], abc = out[p - X - Y - Z];
        guess = a + b + c - ab - ac - bc + abc;
        rough = a === 127 || a === -127 ? 1 : ROUGH[Math.abs(a - ab - ac + abc) + Math.abs(b - ab - bc + abc)];
      } else {
        if (x && y) guess = out[p - X] + out[p - Y] - out[p - X - Y];
        else if (x && z) guess = out[p - X] + out[p - Z] - out[p - X - Z];
        else if (y && z) guess = out[p - Y] + out[p - Z] - out[p - Y - Z];
        else if (x) guess = out[p - X];
        else if (y) guess = out[p - Y];
        else if (z) guess = out[p - Z];
        if (x) rough = out[p - X] === 127 || out[p - X] === -127 ? 1 : 2;
      }
      out[p] = value(clamp(guess), rough, p);
    }
  }
}
const ROUGH = Uint8Array.from({ length: 1017 }, (_, v) => 3 + Math.min(12, Math.ceil(Math.log2(v + 1) * 2)));

/** Brick corners of the coarse field, which lists its bricks column by column. */
export function coarseCorners(tables: Int32Array, nx: number, nz: number, count: number): Int32Array {
  const c = nx * nz, corners = new Int32Array(count * 3);
  for (let i = 0; i < c; i++) for (let s = tables[i]; s < tables[i + 1]; s++) {
    const b = tables[2 * c + 1 + s];
    if (b >= 0) corners.set([i % nx, tables[c + 1 + i] + s - tables[i], Math.floor(i / nx)], b * 3);
  }
  return corners;
}

export function unpackBricks(c: Columns): { result: Uint8Array<ArrayBuffer>; transfer: ArrayBuffer[] } {
  const { side, count, coarse, contexts } = c.head as unknown as { side: number; count: number; coarse?: [nx: number, nz: number]; contexts: number[] };
  const tables = coarse ? c.ints('tables') : null, start = tables ? tables.length * 4 : count * 7;
  const result = new Uint8Array(start + count * side ** 3), samples = new Int8Array(result.buffer, start);
  let corners: Int32Array;
  if (tables) {
    new Int32Array(result.buffer, 0, tables.length).set(tables);
    corners = coarseCorners(tables, coarse![0], coarse![1], count);
  } else {
    corners = c.ints('corners');
    new Int16Array(result.buffer, 0, count * 3).set(corners);
    result.set(c.bytes('seen'), count * 6);
  }
  const rest = c.bytes('rest'), next = contexts.map((_, k) => contexts.slice(0, k).reduce((a, b) => a + b, 0));
  walkBricks(samples, side, (b, axis) => corners[b * 3 + axis], (guess, rough) => { const z = rest[next[rough]++]; return guess + ((z >>> 1) ^ -(z & 1)); });
  return { result, transfer: [result.buffer] };
}
