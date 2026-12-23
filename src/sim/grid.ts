/** Which obstacles stand where: a uniform grid over the outer level, as plain arrays, so that a worker can sort them in. */
export interface GridData {
  /** Metres per cell, cells per side, half the side of the whole grid in metres. */
  cell: number;
  n: number;
  half: number;
  /** Items of cell k are items[start[k]] .. items[start[k + 1] - 1]. Items may sit in several cells. */
  start: Uint32Array<ArrayBuffer>;
  items: Uint32Array<ArrayBuffer>;
  /** Highest top per cell. NaN where nobody has measured yet. */
  top: Float32Array<ArrayBuffer>;
  /** For those: how far a top may be above the highest ground of the cell. */
  reach?: Float32Array<ArrayBuffer>;
  /** How far items may stick out of the cells that hold them. */
  pad: number;
}

export function cellAt(g: GridData, v: number): number {
  const i = Math.floor((v + g.half) / g.cell);
  return i < 0 ? 0 : i >= g.n ? g.n - 1 : i;
}

/** `box(i, b)` writes minX, maxX, minZ, maxZ, topY of item i. */
export function buildGrid(count: number, cell: number, half: number, box: (i: number, b: Float64Array) => void): GridData {
  const n = Math.ceil((2 * half) / cell), b = new Float64Array(5);
  const g: GridData = { cell, n, half, start: new Uint32Array(n * n + 1), items: new Uint32Array(0), top: new Float32Array(n * n).fill(-1e9), pad: 0 };
  const each = (f: (k: number, i: number) => void) => {
    for (let i = 0; i < count; i++) {
      box(i, b);
      const i0 = cellAt(g, b[0]), i1 = cellAt(g, b[1]), j0 = cellAt(g, b[2]), j1 = cellAt(g, b[3]);
      for (let j = j0; j <= j1; j++) for (let c = i0; c <= i1; c++) f(j * n + c, i);
    }
  };
  each((k) => {
    g.start[k + 1]++;
    if (b[4] > g.top[k]) g.top[k] = b[4];
  });
  for (let k = 0; k < n * n; k++) g.start[k + 1] += g.start[k];
  g.items = new Uint32Array(g.start[n * n]);
  const fill = g.start.slice();
  each((k, i) => { g.items[fill[k]++] = i; });
  return g;
}

/** The same for trees, which go into one cell each. `y` is NaN for all that stand on the terrain. */
export function sortIntoGrid({ x, y, z, height }: { x: ArrayLike<number>; y?: ArrayLike<number>; z: ArrayLike<number>; height: ArrayLike<number> }, cell: number, half: number, pad: number): GridData {
  const n = Math.ceil((2 * half) / cell), count = x.length;
  const g: GridData = { cell, n, half, start: new Uint32Array(n * n + 1), items: new Uint32Array(count), top: new Float32Array(n * n).fill(NaN), pad };
  const reach = (g.reach = new Float32Array(n * n));
  const where = new Uint32Array(count);
  for (let i = 0; i < count; i++) g.start[(where[i] = cellAt(g, z[i]) * n + cellAt(g, x[i])) + 1]++;
  for (let k = 0; k < n * n; k++) g.start[k + 1] += g.start[k];
  const fill = g.start.slice();
  for (let i = 0; i < count; i++) {
    const k = where[i];
    g.items[fill[k]++] = i;
    reach[k] = Math.max(reach[k], y && !Number.isNaN(y[i]) ? Infinity : height[i]);
  }
  return g;
}

/** The same for buildings, in every cell that the rectangle around their outline touches. */
export function housesIntoGrid({ points, start, top }: { points: ArrayLike<number>; start: ArrayLike<number>; top: ArrayLike<number> }, half: number): GridData {
  return buildGrid(top.length, 64, half, (i, b) => {
    b[0] = b[2] = Infinity;
    b[1] = b[3] = -Infinity;
    for (let k = start[i]; k < start[i + 1]; k++) {
      b[0] = Math.min(b[0], points[k * 2]);
      b[1] = Math.max(b[1], points[k * 2]);
      b[2] = Math.min(b[2], points[k * 2 + 1]);
      b[3] = Math.max(b[3], points[k * 2 + 1]);
    }
    b[4] = top[i];
  });
}
