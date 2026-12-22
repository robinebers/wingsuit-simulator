import { rng } from './math';

// Smooth random fields. Everything is a pure function of position, so gusts and shake never depend on the frame rate.

const N = 1024;
const table = new Float32Array(N * 3);
const perm = new Uint16Array(N);
{
  const r = rng(20261222);
  for (let i = 0; i < N * 3; i++) table[i] = r() * 2 - 1;
  for (let i = 0; i < N; i++) perm[i] = i;
  for (let i = N - 1; i > 0; i--) {
    const j = Math.floor(r() * (i + 1));
    const t = perm[i];
    perm[i] = perm[j];
    perm[j] = t;
  }
}
const M = N - 1;

/** Three independent smooth noise values at a 3D point, each -1 .. 1 (typical size 0.35). */
export function noise3(x: number, y: number, z: number, out: number[]): void {
  const ix = Math.floor(x), iy = Math.floor(y), iz = Math.floor(z);
  let fx = x - ix, fy = y - iy, fz = z - iz;
  fx = fx * fx * fx * (fx * (fx * 6 - 15) + 10);
  fy = fy * fy * fy * (fy * (fy * 6 - 15) + 10);
  fz = fz * fz * fz * (fz * (fz * 6 - 15) + 10);
  let a = 0, b = 0, c = 0;
  for (let k = 0; k < 8; k++) {
    const dx = k & 1, dy = (k >> 1) & 1, dz = k >> 2;
    const w = (dx ? fx : 1 - fx) * (dy ? fy : 1 - fy) * (dz ? fz : 1 - fz);
    const h = perm[(perm[(perm[(ix + dx) & M] + iy + dy) & M] + iz + dz) & M] * 3;
    a += table[h] * w;
    b += table[h + 1] * w;
    c += table[h + 2] * w;
  }
  out[0] = a;
  out[1] = b;
  out[2] = c;
}

/** Smooth 1D noise, -1 .. 1. `lane` picks an independent curve. */
export function noise1(t: number, lane: number): number {
  const i = Math.floor(t);
  let f = t - i;
  f = f * f * f * (f * (f * 6 - 15) + 10);
  const a = table[perm[(i + lane * 131) & M] * 3];
  const b = table[perm[(i + 1 + lane * 131) & M] * 3];
  return a + (b - a) * f;
}
