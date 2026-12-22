/** One level of detail of all tree shapes (public/trees/mesh_<level>.bin.gz, docs/assets/trees.md), as the triangle corners the GPU reads. */
import type { Columns } from './columns';

export interface CrownShape {
  /** Metres per step of x and z, and of y. */
  size: [number, number];
  /** Steps of the stored positions, in steps of the corner format. */
  steps: [number, number];
  /** How the texture coordinates of foliage follow from the corners: not used, tip on the third corner, ridge along the first edge, pairs of triangles. */
  uv: 'none' | 'blade' | 'ridge' | 'kite';
}
export interface CrownsHead { triangles: number; shapes: CrownShape[]; /** Steps of the open direction and of the other bytes. */ fine: [number, number] }

/** What a corner stores: position, open direction, open share, colour ramp, sky share, flex. */
export const FIELDS = ['x', 'y', 'z', 'n', 'm', 'open', 'ramp', 'sky', 'flex'];

/** The sky share changes about as the open share does, so its numbers are sorted by those. */
export const likeOpen = (open: ArrayLike<number>) => Uint8Array.from(open, (v) => clamp(v + 128, 0, 255));

const clamp = (v: number, lo: number, hi: number) => (v < lo ? lo : v > hi ? hi : v);

export function unpackCrowns(c: Columns): { result: Uint32Array<ArrayBuffer>; transfer: ArrayBuffer[] } {
  const { triangles, shapes, fine } = c.head as unknown as CrownsHead;
  const F = FIELDS.length, corners = triangles * shapes.length * 3;
  const kind = c.bytes('kind'), phase = c.ints('phase'), back = c.bytes('back'), stem = c.ints('stem');
  const columns = [0, 1, 2].map((role) => {
    const open = c.ints(`open${role}`);
    return FIELDS.map((f) => (f === 'open' ? open : c.ints(`${f}${role}`, f === 'sky' ? likeOpen(open) : undefined)));
  });
  // Every corner is one of the different ones that came before, or a new one. New ones are stored as the way from the first corner of their triangle.
  const all = new Int32Array(corners * F), fresh = new Uint32Array(corners);
  let known = 0;
  const next = [0, 0, 0];
  for (let i = 0; i < corners; i++) {
    const o = i * F, role = i % 3;
    if (back[i]) { all.copyWithin(o, fresh[known - back[i]] * F, fresh[known - back[i]] * F + F); continue; }
    const from = (role ? i - role : i - 3) * F, k = next[role]++, list = columns[role];
    if (from < 0) for (let f = 0; f < F; f++) all[o + f] = list[f][k];
    else for (let f = 0; f < F; f++) all[o + f] = all[from + f] + list[f][k];
    fresh[known++] = i;
  }

  const out = new Uint32Array(corners * 4);
  const p = new Float64Array(18);
  const uv = new Uint8Array(12);
  let wood = 0;
  shapes.forEach((s, v) => {
    const [sx, sy] = s.steps, [mx, my] = s.size, [sn, sa] = fine, pair = s.uv === 'kite' ? 2 : 1;
    const unit = (x: number) => clamp(x * sa, 0, 255);
    for (let t = v * triangles, end = t + triangles; t < end; t++) {
      const k = kind[t];
      if (k === 0 && s.uv !== 'none' && (t - v * triangles) % pair === 0) {
        for (let q = 0; q < pair * 3; q++) { const o = (t * 3 + q) * F; p[q * 3] = all[o] * sx * mx; p[q * 3 + 1] = all[o + 1] * sy * my; p[q * 3 + 2] = all[o + 2] * sx * mx; }
        TEXTURE[s.uv](p, uv);
      }
      for (let q = 0; q < 3; q++) {
        const i = t * 3 + q, o = i * F, w = i * 4;
        const at = ((t - v * triangles) % pair) * 6 + q * 2;
        const u = k === 1 ? stem[wood++] : k === 0 && s.uv !== 'none' ? uv[at] | (uv[at + 1] << 8) : 0;
        out[w] = (clamp(all[o] * sx, -32767, 32767) & 0xffff) | (clamp(all[o + 2] * sx, -32767, 32767) << 16);
        out[w + 1] = clamp(all[o + 1] * sy, 0, 65535) | (phase[t] << 16) | (unit(all[o + 8]) << 24);
        out[w + 2] = (clamp(all[o + 3] * sn, -127, 127) & 255) | ((clamp(all[o + 4] * sn, -127, 127) & 255) << 8) | (unit(all[o + 5]) << 16) | (unit(all[o + 6]) << 24);
        out[w + 3] = u | (k << 16) | (unit(all[o + 7]) << 24);
      }
    }
  });
  return { result: out, transfer: [out.buffer] };
}

const byte = (metres: number) => clamp(Math.round(metres * 100), 0, 255);

/** Texture coordinates in centimetres from corners in metres, as tools/blender/trees/lod.py and broadleaf.py make them. */
const TEXTURE = {
  blade: (p: Float64Array, uv: Uint8Array) => along(p, uv, (p[0] + p[3]) / 2, (p[1] + p[4]) / 2, (p[2] + p[5]) / 2, 6),
  ridge: (p: Float64Array, uv: Uint8Array) => along(p, uv, p[0], p[1], p[2], 3),
  /** Corners 0 and 2 are the ends of the leaf, 1 and 5 its sides. */
  kite: (p: Float64Array, uv: Uint8Array) => {
    const ax = p[6] - p[0], ay = p[7] - p[1], az = p[8] - p[2], l = Math.hypot(ax, ay, az) || 1;
    const bx = p[15] - p[3], by = p[16] - p[4], bz = p[17] - p[5], d = (ax * bx + ay * by + az * bz) / l;
    const w = Math.sqrt(Math.max(bx * bx + by * by + bz * bz - d * d, 0));
    uv.set([byte(w / 2), 0, byte(w), byte(l / 2), byte(w / 2), byte(l), byte(w / 2), 0, byte(w / 2), byte(l), 0, byte(l / 2)]);
  },
};

/** v runs from the point o towards corner `tip`, u across it in the plane of the triangle. */
function along(p: Float64Array, uv: Uint8Array, ox: number, oy: number, oz: number, tip: number) {
  let ax = p[tip] - ox, ay = p[tip + 1] - oy, az = p[tip + 2] - oz, l = 1 / (Math.hypot(ax, ay, az) || 1);
  ax *= l; ay *= l; az *= l;
  const ex = p[3] - p[0], ey = p[4] - p[1], ez = p[5] - p[2], fx = p[6] - p[0], fy = p[7] - p[1], fz = p[8] - p[2];
  let nx = ey * fz - ez * fy, ny = ez * fx - ex * fz, nz = ex * fy - ey * fx;
  l = 1 / (Math.hypot(nx, ny, nz) || 1);
  nx *= l; ny *= l; nz *= l;
  const sx = ay * nz - az * ny, sy = az * nx - ax * nz, sz = ax * ny - ay * nx;
  const u = [0, 0, 0], v = [0, 0, 0];
  for (let q = 0; q < 3; q++) {
    const x = p[q * 3] - ox, y = p[q * 3 + 1] - oy, z = p[q * 3 + 2] - oz;
    u[q] = x * sx + y * sy + z * sz;
    v[q] = x * ax + y * ay + z * az;
  }
  const u0 = Math.min(u[0], u[1], u[2]), v0 = Math.min(v[0], v[1], v[2]);
  for (let q = 0; q < 3; q++) { uv[q * 2] = byte(u[q] - u0); uv[q * 2 + 1] = byte(v[q] - v0); }
}
