/**
 * The valley walls as a solid: a sparse signed distance field from the laser survey, with real overhangs. Where a column has
 * data the field is the ground and the height raster is wrong (it closes every overhang with a curtain).
 * Format: docs/assets/cliffs.md. Positive in the air, negative in rock, metres, clamped to `range`.
 */
export interface CliffInfo {
  /** Lattice spacing, samples per brick side, cells between two bricks, clamp distance. */
  cell: number;
  samples: number;
  stride: number;
  range: number;
  /** First brick column and number of columns. */
  i0: number;
  k0: number;
  nx: number;
  nz: number;
  slots: number;
  count: number;
}

export class CliffField {
  readonly range: number;
  /** Size of a brick in metres. */
  private size: number;
  private inv: number;
  private info: CliffInfo;
  private column: Uint32Array;
  private lowest: Int32Array;
  private slot: Int32Array;
  private d: Int8Array;
  private scale: number;

  constructor(bytes: Uint8Array, info: CliffInfo) {
    const c = info.nx * info.nz, at = bytes.byteOffset;
    // The arrays need 4-byte alignment. Unpacked files start at 0, a view into something else is copied.
    const b = at % 4 ? bytes.slice() : bytes, o = b.byteOffset;
    this.column = new Uint32Array(b.buffer, o, c + 1);
    this.lowest = new Int32Array(b.buffer, o + 4 * (c + 1), c);
    this.slot = new Int32Array(b.buffer, o + 4 * (2 * c + 1), info.slots);
    this.d = new Int8Array(b.buffer, o + 4 * (2 * c + 1 + info.slots), info.count * info.samples ** 3);
    this.info = info;
    this.range = info.range;
    this.size = info.cell * info.stride;
    this.inv = 1 / this.size;
    this.scale = info.range / 127;
  }

  /** True when the field rules in this column. */
  covers(x: number, z: number): boolean {
    const { i0, k0, nx, nz } = this.info, i = Math.floor(x * this.inv) - i0, k = Math.floor(z * this.inv) - k0;
    if (i < 0 || k < 0 || i >= nx || k >= nz) return false;
    const c = k * nx + i;
    return this.column[c + 1] > this.column[c];
  }

  /** Lowest and highest elevation the field knows about in a column, twice 0 where it does not rule. */
  span(x: number, z: number): [number, number] {
    if (!this.covers(x, z)) return [0, 0];
    const c = (Math.floor(z * this.inv) - this.info.k0) * this.info.nx + Math.floor(x * this.inv) - this.info.i0;
    return [this.lowest[c] * this.size, (this.lowest[c] + this.column[c + 1] - this.column[c]) * this.size];
  }

  /** Metres to the rock, negative inside, clamped to the range. NaN where the height raster is right. */
  distance(x: number, y: number, z: number): number {
    const { i0, k0, nx, nz, cell, samples: n } = this.info, S = this.size;
    const i = Math.floor(x * this.inv), k = Math.floor(z * this.inv);
    if (i < i0 || k < k0 || i >= i0 + nx || k >= k0 + nz) return NaN;
    const c = (k - k0) * nx + (i - i0), first = this.column[c], slots = this.column[c + 1] - first;
    if (!slots) return NaN;
    const j = Math.floor(y * this.inv), q = j - this.lowest[c];
    if (q < 0) return -this.range;
    if (q >= slots) return this.range;
    const b = this.slot[first + q];
    if (b < 0) return b === -1 ? this.range : -this.range;
    const u = (x - i * S) / cell, v = (y - j * S) / cell, w = (z - k * S) / cell, m = n - 2;
    const a = u < m ? u | 0 : m, e = v < m ? v | 0 : m, f = w < m ? w | 0 : m, fu = u - a, fv = v - e, fw = w - f;
    const d = this.d, o = b * n * n * n + a + n * (e + n * f), p = o + n * n;
    const l0 = d[o] + (d[o + 1] - d[o]) * fu, l1 = d[o + n] + (d[o + n + 1] - d[o + n]) * fu;
    const h0 = d[p] + (d[p + 1] - d[p]) * fu, h1 = d[p + n] + (d[p + n + 1] - d[p + n]) * fu;
    const lo = l0 + (l1 - l0) * fv, hi = h0 + (h1 - h0) * fv;
    return (lo + (hi - lo) * fw) * this.scale;
  }

  /** Unit vector away from the rock. */
  normal(x: number, y: number, z: number, out: number[]): void {
    const e = 1, at = (p: number, q: number, r: number, or: number) => {
      const v = this.distance(p, q, r);
      return v === v ? v : or;
    };
    const o = at(x, y, z, 0);
    const nx = at(x + e, y, z, o) - at(x - e, y, z, o), ny = at(x, y + e, z, o) - at(x, y - e, z, o), nz = at(x, y, z + e, o) - at(x, y, z - e, o);
    const l = Math.sqrt(nx * nx + ny * ny + nz * nz);
    if (l < 1e-6) {
      out[0] = out[2] = 0;
      out[1] = 1;
      return;
    }
    out[0] = nx / l;
    out[1] = ny / l;
    out[2] = nz / l;
  }

  /** Elevation of the first rock straight below a point in the air, or NaN when the column has no data. */
  below(x: number, y: number, z: number): number {
    let d = this.distance(x, y, z);
    if (d !== d) return NaN;
    // A point in rock looks up to the surface above it.
    if (d < 0) {
      for (let n = 0; n < 400 && d < 0; n++) {
        y += Math.max(-d, 0.1);
        d = this.distance(x, y, z);
      }
      return y;
    }
    for (let n = 0; n < 400 && d > 0.04; n++) {
      y -= Math.max(d, 0.05);
      d = this.distance(x, y, z);
      if (y < -500) return NaN;
    }
    return y;
  }
}
