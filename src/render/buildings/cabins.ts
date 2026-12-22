import type { Vec3 } from '../../game/state';

/** Cabin types in the order of `look.z` in cars.wgsl. */
export const CABINS = {
  /** Aerial tramway, 80 to 100 people. */
  tram: { half: [1.45, 1.28, 3.6] as Vec3, drop: 4.4, carriage: [0.3, 0.26, 2.3] as Vec3, power: 7 },
  /** Three-rope gondola (Eiger Express). */
  '3s': { half: [1.25, 1.18, 1.85] as Vec3, drop: 2.9, carriage: [0.55, 0.2, 1.5] as Vec3, power: 4.5 },
  /** Ten-seat gondola. */
  gondola: { half: [1.02, 1.08, 1.2] as Vec3, drop: 2.3, carriage: [0.12, 0.11, 0.42] as Vec3, power: 4 },
  /** Village cable car for eight. */
  cabin8: { half: [0.85, 1.05, 1.15] as Vec3, drop: 2.1, carriage: [0.16, 0.16, 0.9] as Vec3, power: 5 },
};
export type CabinType = keyof typeof CABINS;
export const CABIN_TYPES = Object.keys(CABINS) as CabinType[];

/** Interleaved vertices: position f32x3, normal f32x3, uv f32x2, part u32 (36 bytes). */
export interface CabinMesh { vertices: ArrayBuffer; indices: Uint32Array<ArrayBuffer> }

/** Rounded shell from stacked superellipses, a hanger and the carriage that rolls on the rope. Origin on the rope, -z forward. */
export function cabinMesh(type: CabinType): CabinMesh {
  const { half: [hx, hy, hz], drop, carriage, power } = CABINS[type];
  const v: number[] = [];
  const idx: number[] = [];
  const put = (p: Vec3, n: Vec3, u: number, w: number, part: number) => v.push(...p, ...n, u, w, part);
  const AROUND = 56;
  // height 0..1, scale of the outline: bulged sides, rounded floor and roof
  const rings: [number, number][] = [[0, 0.86], [0.035, 0.945], [0.1, 0.975], [0.3, 1], [0.6, 0.995], [0.86, 0.965], [0.94, 0.9], [0.985, 0.76], [1, 0.5]];
  const spow = (c: number) => Math.sign(c) * Math.abs(c) ** (2 / power);
  const outline = (a: number, k: number): [number, number] => [hx * k * spow(Math.sin(a)), -(hz - hx * (1 - k) * 0.9) * spow(Math.cos(a))];
  const y0 = -drop - 2 * hy;
  const base = v.length / 9;
  let s = 0;
  const arc: number[] = [];
  for (let i = 0; i <= AROUND; i++) {
    const p = outline((i / AROUND) * 2 * Math.PI, 1);
    if (i) { const q = outline(((i - 1) / AROUND) * 2 * Math.PI, 1); s += Math.hypot(p[0] - q[0], p[1] - q[1]); }
    arc.push(s);
  }
  rings.forEach(([h, k], r) => {
    for (let i = 0; i <= AROUND; i++) {
      const a = (i / AROUND) * 2 * Math.PI;
      const [x, z] = outline(a, k);
      const e = 1e-3;
      const [x2, z2] = outline(a + e, k), [x1, z1] = outline(a - e, k);
      let nx = -(z2 - z1), nz = x2 - x1;
      if (nx * x + nz * z < 0) { nx = -nx; nz = -nz; }
      const l = Math.hypot(nx, nz) || 1;
      const [ha, ka] = rings[Math.max(r - 1, 0)], [hb, kb] = rings[Math.min(r + 1, rings.length - 1)];
      const slope = ((ka - kb) * hx) / ((hb - ha) * 2 * hy);
      const m = Math.hypot(1, slope);
      put([x, y0 + h * 2 * hy, z], [nx / l / m, slope / m, nz / l / m], arc[i] < s / 2 ? arc[i] : arc[i] - s, h, 0);
    }
  });
  const row = AROUND + 1;
  for (let r = 0; r + 1 < rings.length; r++)
    for (let i = 0; i < AROUND; i++) {
      const a = base + r * row + i, b = a + 1, c = a + row, d = c + 1;
      idx.push(a, c, b, b, c, d);
    }
  // lids
  for (const [r, up] of [[0, -1], [rings.length - 1, 1]] as const) {
    const c = v.length / 9;
    put([0, y0 + rings[r][0] * 2 * hy, 0], [0, up, 0], 0, rings[r][0] < 0.5 ? 0.01 : 0.99, 0);
    for (let i = 0; i <= AROUND; i++) { const [x, z] = outline((i / AROUND) * 2 * Math.PI, rings[r][1]); put([x, y0 + rings[r][0] * 2 * hy, z], [0, up, 0], 0, rings[r][0] < 0.5 ? 0.01 : 0.99, 0); }
    for (let i = 0; i < AROUND; i++) idx.push(c, ...(up > 0 ? [c + 2 + i, c + 1 + i] : [c + 1 + i, c + 2 + i]));
  }
  const box = (c: Vec3, h: Vec3, part: number) => {
    for (let ax = 0; ax < 3; ax++)
      for (const sg of [1, -1]) {
        const n: Vec3 = [0, 0, 0]; n[ax] = sg;
        const u = (ax + 1) % 3, w = (ax + 2) % 3;
        const o = v.length / 9;
        for (const [a, b] of [[-1, -1], [1, -1], [1, 1], [-1, 1]]) {
          const p: Vec3 = [...c]; p[ax] += sg * h[ax]; p[u] += a * h[u] * sg; p[w] += b * h[w];
          put(p, n, 0, 0, part);
        }
        idx.push(o, o + 1, o + 2, o, o + 2, o + 3);
      }
  };
  /** Straight member in the y-z plane from a to b. */
  const strut = (a: Vec3, b: Vec3, w: number, d: number, part: number) => {
    const dy = b[1] - a[1], dz = b[2] - a[2], l = Math.hypot(dy, dz);
    const sy = (-dz / l) * d, sz = (dy / l) * d;
    const end = (p: Vec3): Vec3[] => [[p[0] - w, p[1] - sy, p[2] - sz], [p[0] + w, p[1] - sy, p[2] - sz], [p[0] + w, p[1] + sy, p[2] + sz], [p[0] - w, p[1] + sy, p[2] + sz]];
    const A = end(a), B = end(b), c: Vec3 = [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2, (a[2] + b[2]) / 2];
    for (let i = 0; i < 4; i++) {
      const j = (i + 1) % 4, q = [A[i], A[j], B[j], B[i]];
      const e1 = q[1].map((x, k) => x - q[0][k]), e2 = q[3].map((x, k) => x - q[0][k]);
      let n: Vec3 = [e1[1] * e2[2] - e1[2] * e2[1], e1[2] * e2[0] - e1[0] * e2[2], e1[0] * e2[1] - e1[1] * e2[0]];
      const m = [0, 1, 2].map((k) => (q[0][k] + q[2][k]) / 2 - c[k]);
      const flip = n[0] * m[0] + n[1] * m[1] + n[2] * m[2] < 0;
      const k = (flip ? -1 : 1) / Math.hypot(...n);
      n = [n[0] * k, n[1] * k, n[2] * k];
      const o = v.length / 9;
      for (const p of q) put(p, n, 0, 0, part);
      idx.push(...(flip ? [o, o + 2, o + 1, o, o + 3, o + 2] : [o, o + 1, o + 2, o, o + 2, o + 3]));
    }
  };
  const [cx, cy, cz] = carriage;
  box([0, 0.02, 0], [cx, cy, cz], 1);
  const wheels = Math.max(2, Math.round(cz * 2.2));
  for (let i = 0; i < wheels; i++) box([0, -cy * 0.4, -cz + ((i + 0.5) * 2 * cz) / wheels], [cx * 1.25, cy * 0.75, Math.min(0.17, cz / wheels) * 0.8], 2);
  if (type === 'tram') {
    // two legs that spread to the ends of the roof
    for (const z of [-1, 1]) {
      strut([0, -cy * 0.5, z * 0.3], [0, -drop + 0.05, z * hz * 0.6], 0.08, 0.1, 1);
      strut([0, -drop * 0.55, 0], [0, -drop * 0.72, z * hz * 0.4], 0.05, 0.06, 1);
    }
    box([0, -drop * 0.42, 0], [0.06, 0.2, 0.5], 1);
    box([0, -drop + 0.03, 0], [hx * 0.35, 0.09, hz * 0.72], 1);
  } else {
    box([0, -drop / 2, 0], [0.055, drop / 2, type === '3s' ? 0.16 : 0.07], 1);
    box([0, -drop + 0.02, 0], [hx * 0.45, 0.05, hz * 0.45], 1);
  }
  const n = v.length / 9;
  const vertices = new ArrayBuffer(n * 36);
  const f = new Float32Array(vertices), u = new Uint32Array(vertices);
  for (let i = 0; i < n; i++) { for (let k = 0; k < 8; k++) f[i * 9 + k] = v[i * 9 + k]; u[i * 9 + 8] = v[i * 9 + 8]; }
  return { vertices, indices: new Uint32Array(idx) };
}
