import type { Vec3 } from '../game/state';
import { classIn } from '../engine/assets/decode';
import type { CliffField } from './cliffs';
import { buildGrid, cellAt, housesIntoGrid, sortIntoGrid, type GridData } from './grid';

// The world as the physics sees it: ground, trees, buildings and cables, all queried on the CPU.
// Every query is a pure function of position. Rasters are row 0 north, column 0 west, pixel-is-area.

export interface HeightRaster {
  /** u16 samples (metres = min + v * (max - min) / 65535) or plain metres as f32. */
  data: Uint16Array | Float32Array;
  width: number;
  height: number;
  /** Metres per sample. */
  cell: number;
  /** World x of the west edge and world z of the north edge. */
  x0: number;
  z0: number;
  min?: number;
  max?: number;
  /** Surface classes of the same square, see the brief. Two per byte, read with classIn(). Per side one per sample, or a whole multiple of that. */
  surface?: Uint8Array;
  /** Result of buildPyramid(), when it was already made in a worker. */
  pyramid?: Pyramid;
}
export interface Pyramid {
  /** Highest sample per block of 8, 16, 32 ... quads. */
  mips: (Uint16Array | Float32Array)[];
  widths: number[];
  heights: number[];
}
/** One entry per tree, any order. */
export interface TreeData {
  x: ArrayLike<number>;
  z: ArrayLike<number>;
  /** Elevation of the foot. Taken from the terrain where it is NaN, once somebody comes near. */
  y?: Float32Array;
  height: ArrayLike<number>;
  /** Crown radius. */
  radius: ArrayLike<number>;
  /** Result of sortIntoGrid(), when it was already made in a worker. */
  grid?: GridData;
}
/** Upright prisms. Ring i uses points start[i] .. start[i + 1] of `points` (x, z pairs). */
export interface BuildingData {
  points: ArrayLike<number>;
  start: ArrayLike<number>;
  base: ArrayLike<number>;
  top: ArrayLike<number>;
  /** Result of housesIntoGrid(), when it was already made in a worker. */
  grid?: GridData;
}
/** Ropes, pylons and masts as capsules: ax, ay, az, bx, by, bz, radius per piece. */
export type CableData = ArrayLike<number>;
const CAPSULE = 7;

export interface WorldData {
  /** Finest level first. */
  heights: HeightRaster[];
  trees?: TreeData;
  buildings?: BuildingData;
  cables?: CableData;
  /** The valley walls with their overhangs. Replaces the height raster in the columns it covers. */
  cliffs?: CliffField;
  /** 0 .. 1 cloud density at a world position and time, the CPU twin of what the renderer draws. */
  cloudDensity?: (x: number, y: number, z: number, time: number) => number;
}

export const SURFACE = {
  rock: 0, scree: 1, snow: 2, ice: 3, grass: 4, forest: 5, dirt: 6, asphalt: 7, water: 8, building: 9, riverbed: 10,
} as const;

export type HitKind = 'none' | 'terrain' | 'tree' | 'building' | 'cable';
export interface Hit {
  dist: number;
  /** Closest point on the surface. */
  x: number;
  y: number;
  z: number;
  kind: HitKind;
}
export const createHit = (): Hit => ({ dist: Infinity, x: 0, y: 0, z: 0, kind: 'none' });

const BLOCK = 8;

/** Highest sample per block. One pass over the raster, about 100 ms for 8192 squared. */
export function buildPyramid(r: Pick<HeightRaster, 'data' | 'width' | 'height'>): Pyramid {
  const { data, width, height } = r;
  const make = (n: number) => (data instanceof Uint16Array ? new Uint16Array(n) : new Float32Array(n).fill(-1e9));
  let w = Math.ceil((width - 1) / BLOCK), h = Math.ceil((height - 1) / BLOCK);
  let m = make(w * h);
  // A block of 8 quads touches 9 samples per side.
  for (let bj = 0; bj < h; bj++) {
    const jEnd = Math.min(bj * BLOCK + BLOCK, height - 1);
    for (let j = bj * BLOCK; j <= jEnd; j++) {
      let p = j * width;
      for (let bi = 0; bi < w; bi++) {
        const k = bj * w + bi;
        let v = m[k];
        const e = Math.min(p + BLOCK, j * width + width - 1);
        for (let q = p; q <= e; q++) if (data[q] > v) v = data[q];
        m[k] = v;
        p += BLOCK;
      }
    }
  }
  const mips = [m], widths = [w], heights = [h];
  while (w > 1 || h > 1) {
    const w2 = (w + 1) >> 1, h2 = (h + 1) >> 1, n = make(w2 * h2);
    for (let j = 0; j < h; j++) for (let i = 0; i < w; i++) {
      const k = (j >> 1) * w2 + (i >> 1), v = m[j * w + i];
      if (v > n[k]) n[k] = v;
    }
    mips.push(n);
    widths.push(w2);
    heights.push(h2);
    m = n;
    w = w2;
    h = h2;
  }
  return { mips, widths, heights };
}

const classesPerSample = (surface: Uint8Array, samples: number): number => Math.sqrt((surface.length * 2) / samples);

class Level {
  data: Uint16Array | Float32Array;
  w: number;
  h: number;
  cell: number;
  inv: number;
  /** World position of the centre of sample (0, 0). */
  ox: number;
  oz: number;
  scale: number;
  offset: number;
  surface: Uint8Array | undefined;
  /** Surface classes per height sample and side: 2 on phones, whose heights are halved. */
  classes: number;
  pyr: Pyramid;
  loX: number;
  hiX: number;
  loZ: number;
  hiZ: number;

  constructor(r: HeightRaster) {
    this.data = r.data;
    this.w = r.width;
    this.h = r.height;
    this.cell = r.cell;
    this.inv = 1 / r.cell;
    this.ox = r.x0 + r.cell / 2;
    this.oz = r.z0 + r.cell / 2;
    const u16 = r.data instanceof Uint16Array;
    this.offset = u16 ? (r.min ?? 0) : 0;
    this.scale = u16 ? ((r.max ?? 65535) - (r.min ?? 0)) / 65535 : 1;
    this.surface = r.surface;
    this.classes = r.surface ? classesPerSample(r.surface, r.data.length) : 1;
    this.pyr = r.pyramid ?? buildPyramid(r);
    // Same rule as insideLevel() in world.wgsl: one cell of margin.
    this.loX = r.x0 + r.cell;
    this.hiX = r.x0 + (r.width - 1) * r.cell;
    this.loZ = r.z0 + r.cell;
    this.hiZ = r.z0 + (r.height - 1) * r.cell;
  }

  covers(x: number, z: number, r: number): boolean {
    return x - r > this.loX && x + r < this.hiX && z - r > this.loZ && z + r < this.hiZ;
  }

  /** Highest sample in and around a square. */
  highest(x: number, z: number, side: number): number {
    const { mips, widths, heights } = this.pyr;
    let m = 0;
    while (BLOCK * this.cell * (1 << m) < side && m < mips.length - 1) m++;
    const s = BLOCK * this.cell * (1 << m), w = widths[m], h = heights[m];
    const at = (v: number, n: number) => Math.min(n - 1, Math.max(0, Math.floor(v / s)));
    const i0 = at(x - this.ox, w), i1 = at(x + side - this.ox, w), j0 = at(z - this.oz, h), j1 = at(z + side - this.oz, h);
    let v = -Infinity;
    for (let j = j0; j <= j1; j++) for (let i = i0; i <= i1; i++) v = Math.max(v, mips[m][j * w + i]);
    return this.offset + v * this.scale;
  }

  sample(x: number, z: number): number {
    let u = (x - this.ox) * this.inv, v = (z - this.oz) * this.inv;
    u = u < 0 ? 0 : u > this.w - 1.001 ? this.w - 1.001 : u;
    v = v < 0 ? 0 : v > this.h - 1.001 ? this.h - 1.001 : v;
    const i = u | 0, j = v | 0, a = u - i, b = v - j, k = j * this.w + i, d = this.data;
    const n = d[k] + (d[k + 1] - d[k]) * a, s = d[k + this.w] + (d[k + this.w + 1] - d[k + this.w]) * a;
    return this.offset + (n + (s - n) * b) * this.scale;
  }
}

// Scratch for the closest-point search.
const stackM = new Int32Array(256), stackI = new Int32Array(256), stackJ = new Int32Array(256);
const stackD = new Float64Array(256);
let bestD2 = 0, bestX = 0, bestY = 0, bestZ = 0;

/** Closest point on triangle abc to the origin-centred point p. Updates the best* scratch when closer. */
function triangle(
  px: number, py: number, pz: number,
  ax: number, ay: number, az: number,
  bx: number, by: number, bz: number,
  cx: number, cy: number, cz: number,
): void {
  const abx = bx - ax, aby = by - ay, abz = bz - az;
  const acx = cx - ax, acy = cy - ay, acz = cz - az;
  const apx = px - ax, apy = py - ay, apz = pz - az;
  const d1 = abx * apx + aby * apy + abz * apz, d2 = acx * apx + acy * apy + acz * apz;
  let qx: number, qy: number, qz: number;
  if (d1 <= 0 && d2 <= 0) {
    qx = ax; qy = ay; qz = az;
  } else {
    const bpx = px - bx, bpy = py - by, bpz = pz - bz;
    const d3 = abx * bpx + aby * bpy + abz * bpz, d4 = acx * bpx + acy * bpy + acz * bpz;
    if (d3 >= 0 && d4 <= d3) {
      qx = bx; qy = by; qz = bz;
    } else {
      const vc = d1 * d4 - d3 * d2;
      if (vc <= 0 && d1 >= 0 && d3 <= 0) {
        const t = d1 / (d1 - d3);
        qx = ax + abx * t; qy = ay + aby * t; qz = az + abz * t;
      } else {
        const cpx = px - cx, cpy = py - cy, cpz = pz - cz;
        const d5 = abx * cpx + aby * cpy + abz * cpz, d6 = acx * cpx + acy * cpy + acz * cpz;
        if (d6 >= 0 && d5 <= d6) {
          qx = cx; qy = cy; qz = cz;
        } else {
          const vb = d5 * d2 - d1 * d6;
          if (vb <= 0 && d2 >= 0 && d6 <= 0) {
            const t = d2 / (d2 - d6);
            qx = ax + acx * t; qy = ay + acy * t; qz = az + acz * t;
          } else {
            const va = d3 * d6 - d5 * d4;
            if (va <= 0 && d4 - d3 >= 0 && d5 - d6 >= 0) {
              const t = (d4 - d3) / (d4 - d3 + (d5 - d6));
              qx = bx + (cx - bx) * t; qy = by + (cy - by) * t; qz = bz + (cz - bz) * t;
            } else {
              const den = 1 / (va + vb + vc), v = vb * den, w = vc * den;
              qx = ax + abx * v + acx * w; qy = ay + aby * v + acy * w; qz = az + abz * v + acz * w;
            }
          }
        }
      }
    }
  }
  const dx = px - qx, dy = py - qy, dz = pz - qz, d = dx * dx + dy * dy + dz * dz;
  if (d < bestD2) {
    bestD2 = d;
    bestX = qx;
    bestY = qy;
    bestZ = qz;
  }
}

/** A grid and how to search it. Tops that nobody knows yet are worked out by `measure` on the first visit. */
class Grid {
  readonly g: GridData;
  private measure: (cell: number) => void;
  private highest: (x: number, z: number, side: number) => number;
  constructor(g: GridData, measure: (cell: number) => void = () => {}, highest: (x: number, z: number, side: number) => number = () => Infinity) {
    this.g = g;
    this.measure = measure;
    this.highest = highest;
  }
  at(v: number): number { return cellAt(this.g, v); }
  top(cell: number): number {
    if (Number.isNaN(this.g.top[cell])) this.measure(cell);
    return this.g.top[cell];
  }
  /** Calls f for every item in cells that could hold something nearer than sqrt(bestD2). */
  visit(x: number, y: number, z: number, f: (i: number) => void): void {
    const { pad: p, n, cell: c, half, start, items, top, reach } = this.g, r = Math.sqrt(bestD2) + p;
    const i0 = this.at(x - r), i1 = this.at(x + r), j0 = this.at(z - r), j1 = this.at(z + r);
    // The cells around the closest point so far come first: they shrink the search to almost nothing.
    const ic = this.at(bestX), jc = this.at(bestZ);
    for (let pass = 0; pass < 2; pass++) {
      const a0 = pass ? i0 : Math.max(i0, ic - 1), a1 = pass ? i1 : Math.min(i1, ic + 1);
      const b0 = pass ? j0 : Math.max(j0, jc - 1), b1 = pass ? j1 : Math.min(j1, jc + 1);
      for (let j = b0; j <= b1; j++) for (let i = a0; i <= a1; i++) {
        if (pass && Math.abs(i - ic) < 2 && Math.abs(j - jc) < 2) continue;
        const k = j * n + i, s = start[k], e = start[k + 1];
        if (s === e) continue;
        const x0 = i * c - half - p, x1 = x0 + c + 2 * p, z0 = j * c - half - p, z1 = z0 + c + 2 * p;
        const dx = x < x0 ? x0 - x : x > x1 ? x - x1 : 0;
        const dz = z < z0 ? z0 - z : z > z1 ? z - z1 : 0;
        const flat = dx * dx + dz * dz;
        if (flat >= bestD2) continue;
        if (Number.isNaN(top[k])) {
          const most = this.highest(i * c - half, j * c - half, c) + reach![k];
          if (y > most && flat + (y - most) ** 2 >= bestD2) continue;
          this.measure(k);
        }
        const dy = y > top[k] ? y - top[k] : 0;
        if (flat + dy * dy >= bestD2) continue;
        for (let q = s; q < e; q++) f(items[q]);
      }
    }
  }
}

/** Half the side of the square with trees, houses and ropes. */
const HALF = 8192;

export class SimWorld {
  /** False positives cost lives: thin outer twigs bend, so a crash needs this share of the crown. */
  static readonly CROWN_CORE = 0.7;
  readonly levels: Level[];
  readonly data: WorldData;
  treeCount = 0;
  private trees: (TreeData & { y: Float32Array }) | undefined;
  private treeGrid: Grid | undefined;
  private cables: CableData | undefined;
  private cableGrid: Grid | undefined;
  private houses: BuildingData | undefined;
  private houseGrid: Grid | undefined;
  private kind: HitKind = 'none';
  private cliffs: CliffField | undefined;
  private away = [0, 1, 0];
  // The closest ground quad of the last query. The next query starts from it, which prunes almost everything.
  private lastX = 0;
  private lastZ = 0;

  /** From the rasters the engine keeps (index 0 .. 3 = L0 .. L3, null when not loaded), at the extents of the brief. */
  static fromRasters(
    rasters: readonly ({ data: Uint16Array; samples: number; min: number; max: number; peaks?: Pyramid } | null)[],
    extra: Omit<WorldData, 'heights'> & { surfaces?: readonly (Uint8Array | null)[] } = {},
  ): SimWorld {
    const extent = [[-4608, -4096, 8192], [-8192, -8192, 16384], [-32768, -32768, 65536], [-131072, -131072, 262144]];
    const heights: HeightRaster[] = [];
    rasters.slice(0, 3).forEach((r, i) => {
      if (!r) return;
      const [x0, z0, size] = extent[i];
      const s = extra.surfaces?.[i];
      heights.push({
        data: r.data, width: r.samples, height: r.samples, cell: size / r.samples, x0, z0, min: r.min, max: r.max, pyramid: r.peaks,
        surface: s && Number.isInteger(classesPerSample(s, r.data.length)) ? s : undefined,
      });
    });
    return new SimWorld({ ...extra, heights });
  }

  constructor(data: WorldData) {
    if (!data.heights.length) throw new Error('SimWorld needs at least one height raster');
    this.data = data;
    this.cliffs = data.cliffs;
    this.levels = data.heights.map((r) => new Level(r));
    this.addTrees(data.trees);
    this.addHouses(data.buildings);
    const c = (this.cables = data.cables);
    if (c && c.length) {
      this.cableGrid = new Grid(buildGrid(c.length / CAPSULE, 64, HALF, (i, b) => {
        const k = i * CAPSULE, r = c[k + 6];
        b[0] = Math.min(c[k], c[k + 3]) - r;
        b[1] = Math.max(c[k], c[k + 3]) + r;
        b[2] = Math.min(c[k + 2], c[k + 5]) - r;
        b[3] = Math.max(c[k + 2], c[k + 5]) + r;
        b[4] = Math.max(c[k + 1], c[k + 4]) + r;
      }));
    }
  }

  addTrees(t?: TreeData): void {
    if (!t?.x.length) return;
    const n = (this.treeCount = t.x.length);
    this.trees = { ...t, y: t.y ?? new Float32Array(n).fill(NaN) };
    let widest = 0;
    if (!t.grid) for (let i = 0; i < n; i++) widest = Math.max(widest, t.radius[i]);
    // Trees go into the cell of their trunk only. visit() pads by the largest crown.
    this.treeGrid = new Grid(t.grid ?? sortIntoGrid(t, 32, HALF, widest), (cell) => this.measureTrees(cell), (x, z, side) => this.highest(x, z, side));
  }
  addHouses(h?: BuildingData): void {
    if (!h?.base.length) return;
    this.houses = h;
    this.houseGrid = new Grid(h.grid ?? housesIntoGrid(h, HALF));
  }

  /** Stands the trees of a cell on the ground. For all of them at once this would hold up the start. */
  private measureTrees(cell: number): void {
    const { start, items, top } = this.treeGrid!.g, t = this.trees!;
    let highest = -1e9;
    for (let q = start[cell]; q < start[cell + 1]; q++) {
      const i = items[q];
      if (Number.isNaN(t.y[i])) t.y[i] = this.ground(t.x[i], t.z[i]);
      highest = Math.max(highest, t.y[i] + t.height[i]);
    }
    top[cell] = highest;
  }

  /** No ground in this square is higher. Cheap and a little too high. */
  private highest(x: number, z: number, side: number): number {
    let most = -1e9;
    for (const l of this.levels) {
      most = Math.max(most, l.highest(x, z, side));
      if (l.covers(x + side / 2, z + side / 2, side / 2)) break;
    }
    return most;
  }

  private levelAt(x: number, z: number): Level {
    const ls = this.levels;
    for (let i = 0; i < ls.length - 1; i++) if (ls[i].covers(x, z, 0)) return ls[i];
    return ls[ls.length - 1];
  }

  /**
   * Ground elevation, bilinear on the finest level that covers the point. With `y` it is the first ground at or below that
   * height, which matters under overhangs. Without it the top of the terrain.
   */
  ground(x: number, z: number, y?: number): number {
    if (y !== undefined && this.cliffs?.covers(x, z)) {
      const g = this.cliffs.below(x, y, z);
      if (g === g) return g;
    }
    return this.levelAt(x, z).sample(x, z);
  }

  /** Where somebody can stand at a point: the top of the terrain. */
  stand(x: number, z: number): number {
    return this.ground(x, z, this.ground(x, z) + 4);
  }

  /** Height of the ground or of the highest tree tip or roof within about four metres. `y` as in ground(). */
  tops(x: number, z: number, y?: number): number {
    let top = Math.max(this.ground(x, z, y), this.roof(x, z));
    const g = this.treeGrid, t = this.trees;
    if (!g || !t) return top;
    const { n: side, start, items } = g.g;
    const i0 = g.at(x - 9), i1 = g.at(x + 9), j0 = g.at(z - 9), j1 = g.at(z + 9);
    for (let j = j0; j <= j1; j++) for (let i = i0; i <= i1; i++) {
      const k = j * side + i;
      if (g.top(k) <= top) continue;
      for (let q = start[k]; q < start[k + 1]; q++) {
        const n = items[q], h = t.y[n] + t.height[n], r = t.radius[n] + 4;
        if (h > top && (t.x[n] - x) ** 2 + (t.z[n] - z) ** 2 < r * r) top = h;
      }
    }
    return top;
  }

  /** Upward ground normal measured over `step` metres to each side. With `y` also on cliffs, where it can point anywhere. */
  normal(x: number, z: number, step: number, out: Vec3, y?: number): Vec3 {
    if (y !== undefined && this.cliffs?.covers(x, z)) {
      this.cliffs.normal(x, y, z, out);
      return out;
    }
    const l = this.levelAt(x, z);
    const e = Math.max(step, l.cell);
    const nx = l.sample(x - e, z) - l.sample(x + e, z), nz = l.sample(x, z - e) - l.sample(x, z + e), ny = 2 * e;
    const k = 1 / Math.sqrt(nx * nx + ny * ny + nz * nz);
    out[0] = nx * k;
    out[1] = ny * k;
    out[2] = nz * k;
    return out;
  }

  /** Surface class id. Without class data: snow above 2700 m, grass below 2000 m, rock on steep ground. */
  surface(x: number, z: number, y?: number): number {
    if (y !== undefined && this.cliffs?.covers(x, z)) {
      this.cliffs.normal(x, y, z, this.away);
      if (this.away[1] < 0.6) return SURFACE.rock;
    }
    for (const l of this.levels) {
      if (!l.surface || !l.covers(x, z, 0)) continue;
      const f = l.classes, at = (v: number) => Math.round(v * l.inv * f + (f - 1) / 2);
      return classIn(l.surface, at(z - l.oz) * l.w * f + at(x - l.ox));
    }
    const n = this.normal(x, z, 4, [0, 0, 0]);
    if (n[1] < 0.62) return SURFACE.rock;
    const h = this.ground(x, z);
    return h > 2700 ? SURFACE.snow : h > 2000 ? SURFACE.scree : SURFACE.grass;
  }

  /** Building roof elevation at a point, or -Infinity. */
  roof(x: number, z: number): number {
    const g = this.houseGrid, h = this.houses;
    if (!g || !h) return -Infinity;
    const { n, start, items } = g.g, k = g.at(z) * n + g.at(x);
    let best = -Infinity;
    for (let q = start[k]; q < start[k + 1]; q++) {
      const i = items[q];
      if (h.top[i] > best && this.ringDistance(i, x, z) <= 0) best = h.top[i];
    }
    return best;
  }

  /**
   * Closest surface of any kind within maxDist: ground, tree cones, buildings, cables.
   * Below the ground the distance is 0. Costs 5 to 60 microseconds.
   */
  nearest(x: number, y: number, z: number, maxDist: number, out: Hit): Hit {
    bestD2 = maxDist * maxDist;
    this.kind = 'none';
    const cliff = this.cliffs ? this.cliffs.distance(x, y, z) : NaN, solid = cliff === cliff;
    const g = this.ground(x, z);
    if (solid ? cliff <= 0 : y <= g) {
      out.dist = 0;
      out.x = x;
      out.y = solid ? y : g;
      out.z = z;
      out.kind = 'terrain';
      return out;
    }
    if (solid) this.nearCliff(x, y, z, cliff);
    // The field knows everything within its range. Beyond it the raster helps with the ground around the walls.
    if (!solid || cliff >= this.cliffs!.range * 0.98) this.nearTerrain(x, y, z, g, solid);
    if (this.treeGrid) this.nearTrees(x, y, z);
    if (this.houseGrid) this.nearHouses(x, y, z);
    if (this.cableGrid) this.nearCables(x, y, z);
    out.kind = this.kind;
    out.dist = this.kind === 'none' ? maxDist : Math.sqrt(bestD2);
    out.x = bestX;
    out.y = bestY;
    out.z = bestZ;
    return out;
  }

  /** Closest rock of the cliff field. Within its range exact, beyond it by feeling around in a few directions. */
  private nearCliff(x: number, y: number, z: number, d: number): void {
    const c = this.cliffs!, n = this.away;
    if (d < c.range * 0.98) {
      if (d * d >= bestD2) return;
      c.normal(x, y, z, n);
      bestD2 = d * d;
      bestX = x - n[0] * d;
      bestY = y - n[1] * d;
      bestZ = z - n[2] * d;
      this.kind = 'terrain';
      return;
    }
    const feel = (dx: number, dy: number, dz: number) => {
      const most = Math.sqrt(bestD2);
      let t = c.range;
      while (t < most) {
        const v = c.distance(x + dx * t, y + dy * t, z + dz * t);
        if (v !== v) return;
        if (v < 0.4) {
          bestD2 = t * t;
          bestX = x + dx * t;
          bestY = y + dy * t;
          bestZ = z + dz * t;
          this.kind = 'terrain';
          return;
        }
        t += Math.max(v, 0.6);
      }
    };
    // Towards the last contact first: it cuts the other directions short.
    const lx = this.feltX - x, ly = this.feltY - y, lz = this.feltZ - z, l = Math.sqrt(lx * lx + ly * ly + lz * lz);
    if (l > 1 && l < 260) feel(lx / l, ly / l, lz / l);
    for (let k = 0; k < 12; k++) feel(FEEL[k * 3], FEEL[k * 3 + 1], FEEL[k * 3 + 2]);
    this.feltX = bestX;
    this.feltY = bestY;
    this.feltZ = bestZ;
  }
  private feltX = 0;
  private feltY = 0;
  private feltZ = 0;

  /** `beside`: the point lies in the cliff field, so raster ground that the field replaces does not count. */
  private nearTerrain(x: number, y: number, z: number, g: number, beside: boolean): void {
    const before = bestD2;
    // Two cheap guesses give a tight first bound: straight down, and where the last query ended.
    let d = y - g;
    if (!beside && d * d < bestD2) {
      bestD2 = d * d;
      bestX = x;
      bestY = g;
      bestZ = z;
    }
    const lx = this.lastX, lz = this.lastZ;
    d = (lx - x) ** 2 + (lz - z) ** 2;
    if (d < bestD2 && !(beside && this.cliffs!.covers(lx, lz))) {
      const h = this.ground(lx, lz);
      d += (h - y) ** 2;
      if (d < bestD2) {
        bestD2 = d;
        bestX = lx;
        bestY = h;
        bestZ = lz;
      }
    }
    const r = Math.sqrt(bestD2);
    let L = this.levels[this.levels.length - 1];
    for (const l of this.levels) if (l.covers(x, z, r)) {
      L = l;
      break;
    }
    const c = L.cell, px = x - L.ox, pz = z - L.oz, off = L.offset, scl = L.scale;
    const { mips, widths, heights } = L.pyr;
    let m = 0, bs = BLOCK * c;
    while (bs < r && m < mips.length - 1) {
      m++;
      bs *= 2;
    }
    let sp = 0;
    const push = (m: number, i: number, j: number) => {
      const s = BLOCK * c * (1 << m), x0 = i * s, z0 = j * s;
      const dx = px < x0 ? x0 - px : px > x0 + s ? px - x0 - s : 0;
      const dz = pz < z0 ? z0 - pz : pz > z0 + s ? pz - z0 - s : 0;
      const top = off + mips[m][j * widths[m] + i] * scl;
      const dy = y > top ? y - top : 0;
      const lb = dx * dx + dy * dy + dz * dz;
      if (lb >= bestD2) return;
      // Keep the nearest block on top of the stack.
      let k = sp++;
      while (k > 0 && stackD[k - 1] < lb) {
        stackD[k] = stackD[k - 1];
        stackM[k] = stackM[k - 1];
        stackI[k] = stackI[k - 1];
        stackJ[k] = stackJ[k - 1];
        k--;
      }
      stackD[k] = lb;
      stackM[k] = m;
      stackI[k] = i;
      stackJ[k] = j;
    };
    const clampI = (v: number, n: number) => (v < 0 ? 0 : v >= n ? n - 1 : v);
    const i0 = clampI(Math.floor((px - r) / bs), widths[m]), i1 = clampI(Math.floor((px + r) / bs), widths[m]);
    const j0 = clampI(Math.floor((pz - r) / bs), heights[m]), j1 = clampI(Math.floor((pz + r) / bs), heights[m]);
    for (let j = j0; j <= j1; j++) for (let i = i0; i <= i1; i++) push(m, i, j);

    const D = L.data, W = L.w;
    // From here on work relative to the raster so the numbers stay small.
    bestX -= L.ox;
    bestZ -= L.oz;
    while (sp > 0) {
      sp--;
      if (stackD[sp] >= bestD2) continue;
      const bm = stackM[sp], bi = stackI[sp], bj = stackJ[sp];
      if (bm > 0) {
        const w = widths[bm - 1], h = heights[bm - 1];
        for (let q = 0; q < 4; q++) {
          const ci = bi * 2 + (q & 1), cj = bj * 2 + (q >> 1);
          if (ci < w && cj < h) push(bm - 1, ci, cj);
        }
        continue;
      }
      const qi1 = Math.min(bi * BLOCK + BLOCK, W - 1), qj1 = Math.min(bj * BLOCK + BLOCK, L.h - 1);
      for (let j = bj * BLOCK; j < qj1; j++) {
        const z0 = j * c;
        const dz = pz < z0 ? z0 - pz : pz > z0 + c ? pz - z0 - c : 0;
        if (dz * dz >= bestD2) continue;
        let k = j * W + bi * BLOCK;
        let hnw = off + D[k] * scl, hsw = off + D[k + W] * scl;
        for (let i = bi * BLOCK; i < qi1; i++, k++) {
          const hne = off + D[k + 1] * scl, hse = off + D[k + W + 1] * scl;
          const x0 = i * c;
          const dx = px < x0 ? x0 - px : px > x0 + c ? px - x0 - c : 0;
          const lb = dx * dx + dz * dz;
          if (lb < bestD2) {
            const hi = Math.max(hnw, hne, hsw, hse), lo = Math.min(hnw, hne, hsw, hse);
            const dy = y > hi ? y - hi : y < lo ? lo - y : 0;
            if (lb + dy * dy < bestD2 && !(beside && this.cliffs!.covers(L.ox + x0 + c / 2, L.oz + z0 + c / 2))) {
              triangle(px, y, pz, x0, hnw, z0, x0 + c, hne, z0, x0, hsw, z0 + c);
              triangle(px, y, pz, x0 + c, hse, z0 + c, x0 + c, hne, z0, x0, hsw, z0 + c);
            }
          }
          hnw = hne;
          hsw = hse;
        }
      }
    }
    bestX += L.ox;
    bestZ += L.oz;
    if (bestD2 < before) {
      this.kind = 'terrain';
      this.lastX = bestX;
      this.lastZ = bestZ;
    }
  }

  private nearTrees(x: number, y: number, z: number): void {
    const t = this.trees!;
    this.treeGrid!.visit(x, y, z, (i) => {
      const dx = x - t.x[i], dz = z - t.z[i], R = t.radius[i], rho = Math.sqrt(dx * dx + dz * dz);
      const gap = rho - R;
      if (gap > 0 && gap * gap >= bestD2) return;
      const top = t.y[i] + t.height[i], base = t.y[i] + t.height[i] * 0.12;
      // Nearest point on the cone outline in the plane through the trunk: the slanted side, or the flat base.
      let qr: number, qy: number;
      const sy = base - top, f = (rho * R + (y - top) * sy) / (R * R + sy * sy);
      if (f <= 0) {
        qr = 0;
        qy = top;
      } else if (f >= 1 || (y <= base && rho <= R)) {
        qr = Math.min(rho, R);
        qy = base;
      } else {
        qr = R * f;
        qy = top + sy * f;
        if (rho < qr && y < qy && y > base) {
          // Inside the crown.
          bestD2 = 0;
          bestX = x;
          bestY = y;
          bestZ = z;
          this.kind = 'tree';
          return;
        }
      }
      const d = (rho - qr) ** 2 + (y - qy) ** 2;
      if (d < bestD2) {
        bestD2 = d;
        const k = rho > 1e-6 ? qr / rho : 0;
        bestX = t.x[i] + dx * k;
        bestY = qy;
        bestZ = t.z[i] + dz * k;
        this.kind = 'tree';
      }
    });
  }

  /** How deep a point is inside the solid middle of a crown, 0 when outside. */
  crown(x: number, y: number, z: number): number {
    const g = this.treeGrid, t = this.trees;
    if (!g || !t) return 0;
    const { n: side, start, items } = g.g;
    let deep = 0;
    const i0 = g.at(x - 6), i1 = g.at(x + 6), j0 = g.at(z - 6), j1 = g.at(z + 6);
    for (let j = j0; j <= j1; j++) for (let i = i0; i <= i1; i++) {
      const k = j * side + i;
      if (y > g.top(k)) continue;
      for (let q = start[k]; q < start[k + 1]; q++) {
        const n = items[q], H = t.height[n], up = y - t.y[n];
        if (up > H || up < 0) continue;
        const rho = Math.sqrt((x - t.x[n]) ** 2 + (z - t.z[n]) ** 2);
        const r = Math.max(0.25, t.radius[n] * SimWorld.CROWN_CORE * (up < H * 0.12 ? 0 : (H - up) / (H * 0.88)));
        if (up < H * 0.96 && rho < r) deep = Math.max(deep, r - rho);
      }
    }
    return deep;
  }

  /** Signed distance in the ground plane from a point to building i, negative inside. */
  private ringDistance(i: number, x: number, z: number): number {
    const h = this.houses!, p = h.points, s = h.start[i], e = h.start[i + 1];
    let d = Infinity, inside = false;
    for (let a = s, b = e - 1; a < e; b = a++) {
      const ax = p[a * 2], az = p[a * 2 + 1], bx = p[b * 2], bz = p[b * 2 + 1];
      const ex = bx - ax, ez = bz - az, wx = x - ax, wz = z - az;
      let t = (wx * ex + wz * ez) / (ex * ex + ez * ez || 1);
      t = t < 0 ? 0 : t > 1 ? 1 : t;
      const qx = wx - ex * t, qz = wz - ez * t, dd = qx * qx + qz * qz;
      if (dd < d) {
        d = dd;
        ringX = ax + ex * t;
        ringZ = az + ez * t;
      }
      if (az > z !== bz > z && x < ((bx - ax) * (z - az)) / (bz - az) + ax) inside = !inside;
    }
    return inside ? -Math.sqrt(d) : Math.sqrt(d);
  }

  private nearHouses(x: number, y: number, z: number): void {
    const h = this.houses!;
    this.houseGrid!.visit(x, y, z, (i) => {
      const dy = y > h.top[i] ? y - h.top[i] : y < h.base[i] ? h.base[i] - y : 0;
      if (dy * dy >= bestD2) return;
      const r = this.ringDistance(i, x, z), out = r > 0 ? r : 0;
      const d = out * out + dy * dy;
      if (d < bestD2) {
        bestD2 = d;
        bestX = out ? ringX : x;
        bestZ = out ? ringZ : z;
        bestY = y > h.top[i] ? h.top[i] : y < h.base[i] ? h.base[i] : y;
        this.kind = 'building';
      }
    });
  }

  private nearCables(x: number, y: number, z: number): void {
    const c = this.cables!;
    this.cableGrid!.visit(x, y, z, (i) => {
      const k = i * CAPSULE, ax = c[k], ay = c[k + 1], az = c[k + 2], r = c[k + 6];
      const ex = c[k + 3] - ax, ey = c[k + 4] - ay, ez = c[k + 5] - az;
      let t = ((x - ax) * ex + (y - ay) * ey + (z - az) * ez) / (ex * ex + ey * ey + ez * ez || 1);
      t = t < 0 ? 0 : t > 1 ? 1 : t;
      const qx = ax + ex * t, qy = ay + ey * t, qz = az + ez * t;
      const axis = Math.sqrt((x - qx) ** 2 + (y - qy) ** 2 + (z - qz) ** 2), d = Math.max(0, axis - r);
      if (d * d < bestD2) {
        bestD2 = d * d;
        const f = axis > 1e-6 ? Math.min(1, r / axis) : 0;
        bestX = qx + (x - qx) * f;
        bestY = qy + (y - qy) * f;
        bestZ = qz + (z - qz) * f;
        this.kind = 'cable';
      }
    });
  }

  /**
   * First contact of a sphere moving from a to b, as a fraction 0 .. 1 of the way (1 = free path). It advances by the
   * free distance, so nothing is ever stepped over, whatever the speed. `out` holds the surface that was touched.
   */
  sweep(ax: number, ay: number, az: number, bx: number, by: number, bz: number, radius: number, out: Hit): number {
    const dx = bx - ax, dy = by - ay, dz = bz - az, len = Math.sqrt(dx * dx + dy * dy + dz * dz);
    let s = 0;
    for (let n = 0; n < 200; n++) {
      const t = len > 0 ? s / len : 0;
      const left = len - s;
      this.nearest(ax + dx * t, ay + dy * t, az + dz * t, Math.min(left + radius + 0.02, 250), out);
      if (out.kind === 'none') {
        if (left + radius + 0.02 <= 250) return 1;
      } else if (out.dist <= radius + 0.01) return t;
      s += Math.max(out.dist - radius, 0.01);
      if (s >= len) return 1;
    }
    return s / len;
  }

  /** Distance at which a ray meets the ground, or Infinity. Only terrain, for sight lines of any length. */
  raycast(ox: number, oy: number, oz: number, dx: number, dy: number, dz: number, maxDist: number): number {
    let t = 0;
    while (t < maxDist) {
      const x = ox + dx * t, y = oy + dy * t, z = oz + dz * t;
      const cliff = this.cliffs ? this.cliffs.distance(x, y, z) : NaN;
      if (cliff === cliff) {
        if (cliff < 0.05) return t;
        t += Math.max(cliff * 0.98, 0.15);
        continue;
      }
      const l = this.levelAt(x, z), { mips, widths, heights } = l.pyr;
      if (y <= l.sample(x, z)) return t;
      // Take the largest block the ray crosses entirely above its highest sample.
      let step = 0;
      const u = (x - l.ox) * l.inv, v = (z - l.oz) * l.inv;
      for (let m = Math.min(5, mips.length - 1); m >= 0; m--) {
        const s = BLOCK * (1 << m), i = Math.floor(u / s), j = Math.floor(v / s);
        if (i < 0 || j < 0 || i >= widths[m] || j >= heights[m]) return Infinity;
        let e = Infinity;
        if (dx > 1e-9) e = Math.min(e, (((i + 1) * s - u) * l.cell) / dx);
        else if (dx < -1e-9) e = Math.min(e, ((i * s - u) * l.cell) / dx);
        if (dz > 1e-9) e = Math.min(e, (((j + 1) * s - v) * l.cell) / dz);
        else if (dz < -1e-9) e = Math.min(e, ((j * s - v) * l.cell) / dz);
        e = Math.min(e + 1e-3 * l.cell, maxDist - t + 1e-3);
        const top = l.offset + mips[m][j * widths[m] + i] * l.scale;
        if (Math.min(y, y + dy * e) > top) {
          step = e;
          break;
        }
      }
      t += step || l.cell * 0.35;
    }
    return Infinity;
  }
}
let ringX = 0, ringZ = 0;
/** Directions for feeling around next to cliffs: down, eight around, four down and out. */
const FEEL = new Float64Array([
  0, -1, 0, 1, 0, 0, -1, 0, 0, 0, 0, 1, 0, 0, -1, 0.7071, 0, 0.7071, 0.7071, 0, -0.7071, -0.7071, 0, 0.7071, -0.7071, 0, -0.7071,
  0.7071, -0.7071, 0, -0.7071, -0.7071, 0, 0, 1, 0,
]);

/** Copies the 2048-square tiles of one level into the single raster SimWorld wants. */
export function assembleTiles(
  size: number,
  tile: number,
  get: (tx: number, ty: number) => Uint16Array | Uint8Array,
  out: Uint16Array | Uint8Array,
): void {
  const n = size / tile;
  for (let ty = 0; ty < n; ty++) for (let tx = 0; tx < n; tx++) {
    const src = get(tx, ty);
    for (let j = 0; j < tile; j++) out.set(src.subarray(j * tile, j * tile + tile), (ty * tile + j) * size + tx * tile);
  }
}
