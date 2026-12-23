/**
 * Which chunks of the ground exist and which are drawn. An octree of cubes, 32 voxels per side, over the whole world.
 *
 * A chunk of level k has voxels of 2^(k-4) metres. Level k is drawn inside a sphere around the camera whose radius is a fixed
 * number of its voxels, so triangles stay roughly constant in pixels, in all three dimensions. Chunks are kept in every
 * direction, not only in view: turning the head costs nothing.
 *
 * Every octant of a chunk covers the same cube as one child. An octant is replaced by the child as soon as that touches the
 * sphere of the finer level. So the seam between level k and k+1 lies between radius[k] and radius[k] + one child diagonal, and
 * the vertex shader keeps to that: level k has fully slid into its parent before the seam can begin, and level k+1 starts to
 * slide only behind it (morphRange).
 *
 * The ground must stay closed and calm however late chunks arrive. Three rules see to that:
 *  1. A level never reaches further than the nearest of its chunks that is not ready, in any direction (pick). Everything that is
 *     drawn is there, and when something is late the sphere stops in front of it instead of jumping.
 *  2. The radii of two levels always keep SPACING apart, so that only neighbouring levels ever touch. The morph closes the seam
 *     between those, it cannot bridge more.
 *  3. Coarse chunks are made before the finer ones inside them, and a chunk in use is never given up, not even without memory.
 *
 * Which chunks are needed changes slowly, and they are asked for well before that. So the tree is only searched for them every few
 * frames (update). What to draw depends on the exact position and is looked up every frame, once per view (collect).
 */
import { boxVisible } from '../../engine/engine';
import { LEVELS } from '../../engine/world';
import type { Vec3 } from '../../game/state';
import { CLIFF_CELL, CLIFF_CELLS } from './cliffs';
import type { Bounds } from './resources';

export const GRID = 32;
export const TOP_LEVEL = 14;
export const LEVEL_COUNT = TOP_LEVEL + 1;
const VOXELS = Array.from({ length: LEVEL_COUNT }, (_, level) => 2 ** (level - 4));
export const voxelSize = (level: number) => VOXELS[level];
/** How far the visible surface may leave the raster, metres (docs/ARCHITECTURE.md). */
export const DISPLACE_OUT = 0.5;
export const DISPLACE_IN = 3;

/** New: cannot be drawn. Fresh: meshed on the GPU, drawn from its job slot. Stored: copied into the pools. */
export const enum State { New, Fresh, Stored }

export interface Chunk {
  level: number;
  /** World position of the lowest corner, metres. */
  x: number; y: number; z: number;
  size: number;
  /** Elevations between which the surface can be. */
  lo: number; hi: number;
  state: State;
  slot: number;
  /** By octant: x + 2 y + 4 z. Null where the surface cannot be. */
  kids: (Chunk | null)[] | null;
  /** First vertex and first quad in the pools. */
  vertex: number; vertices: number;
  quad: number; quads: number;
  /** Quads before each octant, and all of them at the end. */
  octants: number[];
  /** Search that last asked for it, and how badly: small numbers first. */
  used: number;
  urgency: number;
  /** Distance to the camera in frame `seen`. */
  distance: number;
  seen: number;
}
export const ALL_OCTANTS = 255;

/** A place around which chunks are kept ready, none finer than `finest`. `stand`: somebody stands there, that ground comes first. */
export interface Focus { at: Vec3; finest: number; stand?: boolean }
/** Chunks to draw and which of their octants. Only the first `count` entries are valid. */
export interface Cut { chunks: Chunk[]; masks: number[]; count: number }
export const createCut = (): Cut => ({ chunks: [], masks: [], count: 0 });

/** Smallest distance between the radii of level k and k+1, in voxels of k: child diagonal 55.4, two rims of 8, a little slide. */
const SPACING = 73;
/** Chunks are made this much further out than they are drawn. */
const MARGIN = 1.12;
const HIDDEN = 100;
/** Ground this close to somebody who stands there comes before everything else, metres. */
const UNDERFOOT = 2;
/** Frames between two searches while nothing moves. */
const REST = 8;

export class ChunkTree {
  readonly roots: Chunk[] = [];
  /** Radius up to which each level is drawn right now, metres. */
  readonly radius = new Float64Array(LEVEL_COUNT);
  /** Chunks that should be meshed, most urgent first. Whoever starts one takes it off the list. */
  readonly wanted: Chunk[] = [];
  /** Chunks in view that should be drawn and are not ready. */
  missing = 0;
  /** Everything around the camera has been ready since the last cut. Until then only what is in view counts. */
  settled = false;
  /** Share of `range` that every level aims for. Lowered when memory gets short, and for the finest levels at high speed. */
  readonly detail = new Float64Array(LEVEL_COUNT).fill(1);
  /** Searches so far. */
  search = 0;
  private limit = new Float64Array(LEVEL_COUNT);
  private frame = 0;
  private pos: Vec3 = [0, 0, 0];
  private planes: Float32Array = new Float32Array(20);
  /** Places of the last search. */
  private focus: Focus[] = [];
  private rest = 0;

  constructor(private bounds: (Bounds | null)[], private rasters: ({ data: Uint16Array; samples: number; min: number; max: number } | null)[], readonly range: Float64Array, private cliffs: Float32Array | null = null) {
    const s = GRID * voxelSize(TOP_LEVEL);
    const n = Math.ceil(LEVELS[3].size / 2 / s);
    for (let j = -n; j < n; j++)
      for (let i = -n; i < n; i++) {
        const c = this.create(TOP_LEVEL, i * s, 0, j * s, this.elevations(i * s, j * s, s, voxelSize(TOP_LEVEL)));
        if (c) this.roots.push(c);
      }
  }

  /** Distances between which vertices of a level slide to their parents, see the top of this file. */
  morphRange(level: number): [number, number] {
    const v = voxelSize(level);
    const end = this.radius[level] - 4 * v; // a vertex can sit two parent voxels outside its chunk
    const inner = level ? this.radius[level - 1] : 0;
    return [Math.min(inner + (GRID / 2) * Math.sqrt(3) * v + 4 * v, end - 0.01 * v), end];
  }

  /** Brings the list of what is missing up to date. The camera is focus[0]. */
  update(focus: readonly Focus[], planes: Float32Array, cut: boolean) {
    this.frame++;
    if (cut) this.settled = false;
    this.pos = focus[0].at;
    if (!cut && this.rest-- > 0 && !this.moved(focus)) return;
    this.rest = REST;
    this.search++;
    this.focus = focus.map((f) => ({ ...f, at: [...f.at] }));
    this.planes = planes;
    this.wanted.length = 0;
    for (const c of this.roots) this.require(c, Infinity);
    this.wanted.sort((a, b) => a.urgency - b.urgency);
  }

  /** Has a place come so far that the margin might not hold much longer? */
  private moved(focus: readonly Focus[]): boolean {
    if (focus.length !== this.focus.length) return true;
    let finest = 0;
    while (finest < TOP_LEVEL && !this.detail[finest]) finest++;
    const far = this.range[finest] * this.detail[finest] * (MARGIN - 1) * 0.5;
    return focus.some(({ at }, i) => {
      const was = this.focus[i].at;
      return Math.max(Math.abs(at[0] - was[0]), Math.abs(at[1] - was[1]), Math.abs(at[2] - was[2])) > far;
    });
  }

  /** Asks for a chunk if a place is closer than `range`, and for the finer ones in it. */
  private require(c: Chunk, range: number) {
    const { level } = c;
    let near = Infinity;
    let fine = Infinity;
    let first = false;
    for (let i = 0; i < this.focus.length; i++) {
      const f = this.focus[i];
      if (level < f.finest) continue;
      const d = distance(c, f.at);
      if (d < near) near = d;
      if (f.stand && d < UNDERFOOT) first = true;
      if (level > f.finest && d < fine) fine = d;
    }
    if (near >= range) return;
    c.used = this.search;
    if (c.state === State.New) {
      // In view first, then coarse before fine: a chunk is never started before all those above it.
      c.urgency = (first ? -HIDDEN : inView(c, this.pos, this.planes) ? 0 : HIDDEN) + TOP_LEVEL - level + Math.min(near / range, 1);
      this.wanted.push(c);
    }
    if (level === 0) return;
    const r = this.range[level - 1] * this.detail[level - 1] * MARGIN;
    if (fine >= r) return;
    c.kids ??= this.split(c);
    for (let o = 0; o < 8; o++) {
      const k = c.kids[o];
      if (k) this.require(k, r);
    }
  }

  /** Decides how far every level reaches. Call after new chunks were given to the mesher and before collect(). */
  pick(dt: number) {
    this.limit.fill(Infinity);
    this.missing = 0;
    let late = 0;
    for (const c of this.wanted) {
      const d = distance(c, this.pos);
      if (c.level < TOP_LEVEL && d >= this.range[c.level] * this.detail[c.level]) continue; // made in advance
      late++;
      if (c.urgency < HIDDEN) this.missing++;
      if ((this.settled || c.urgency < HIDDEN) && d < this.limit[c.level]) this.limit[c.level] = d;
    }
    const calm = this.settled;
    if (!late) this.settled = true;
    let outer = Infinity;
    for (let k = TOP_LEVEL; k >= 0; k--) {
      const v = voxelSize(k);
      let r = Math.min(this.range[k] * this.detail[k], this.limit[k], outer - SPACING * v);
      if (calm) r = Math.min(r, this.radius[k] + this.range[k] * dt * 1.2); // grows back calmly
      outer = this.radius[k] = r < 6 * v ? 0 : r;
    }
  }

  /**
   * Lists the chunks that make up the ground, none finer than `finest` where a coarser one exists. With frustum planes only those
   * in view. `curved` as in inView().
   */
  collect(cut: Cut, finest: number, planes: Float32Array | null, curved: boolean) {
    cut.count = 0;
    for (const c of this.roots) this.select(c, cut, finest, planes, curved);
  }

  private distance(c: Chunk): number {
    if (c.seen !== this.frame) {
      c.seen = this.frame;
      c.distance = distance(c, this.pos);
    }
    return c.distance;
  }

  /** False when this part of the ground is not available yet, then the parent covers it. */
  private select(c: Chunk, cut: Cut, finest: number, planes: Float32Array | null, curved: boolean): boolean {
    if (planes && !inView(c, this.pos, planes, curved)) return c.state !== State.New;
    let mask = ALL_OCTANTS;
    if (c.level > 0 && c.kids && (c.level > finest || c.state === State.New)) {
      const r = this.radius[c.level - 1];
      if (this.distance(c) < r)
        for (let o = 0; o < 8; o++) {
          const k = c.kids[o];
          if (k ? this.distance(k) < r && this.select(k, cut, finest, planes, curved) : octantDistance(c, o, this.pos) < r) mask &= ~(1 << o);
        }
    }
    if (!mask) return true;
    if (c.state === State.New) return false;
    if (c.state === State.Fresh || c.quads) {
      cut.chunks[cut.count] = c;
      cut.masks[cut.count++] = mask;
    }
    return true;
  }

  /** The finest chunks that are ready and can have ground on the vertical line through (x, z) between two elevations. */
  column(x: number, z: number, low: number, high: number): Chunk[] {
    const found: Chunk[] = [];
    // False when a part is not ready, then the chunk around it has to do.
    const visit = (c: Chunk): boolean => {
      const v = 2 * voxelSize(c.level); // meshes reach a little beyond their cube
      if (x < c.x - v || x > c.x + c.size + v || z < c.z - v || z > c.z + c.size + v || high < c.lo - v || low > c.hi + v) return true;
      const n = found.length;
      if (c.kids?.every((k) => !k || visit(k))) return true;
      found.length = n;
      if (c.state === State.New) return false;
      if (c.state === State.Fresh || c.quads) found.push(c);
      return true;
    };
    for (const c of this.roots) visit(c);
    return found;
  }

  private split(c: Chunk): (Chunk | null)[] {
    const h = c.size / 2;
    const kids: (Chunk | null)[] = new Array(8).fill(null);
    for (let i = 0; i < 4; i++) {
      // Two lie above each other.
      const x = c.x + (i & 1) * h, z = c.z + (i >> 1) * h, o = (i & 1) + (i >> 1) * 4;
      const b = this.elevations(x, z, h, voxelSize(c.level - 1));
      kids[o] = this.create(c.level - 1, x, c.y, z, b);
      kids[o + 2] = this.create(c.level - 1, x, c.y + h, z, b);
    }
    return kids;
  }

  /** A chunk, or null when the surface cannot touch it. */
  private create(level: number, x: number, y: number, z: number, b: [number, number] | null): Chunk | null {
    const size = GRID * voxelSize(level);
    if (!b || b[0] - DISPLACE_IN > y + size || b[1] + DISPLACE_OUT < y) return null;
    return {
      level, x, y, z, size, lo: Math.max(y, b[0] - DISPLACE_IN), hi: Math.min(y + size, b[1] + DISPLACE_OUT),
      state: State.New, slot: -1, kids: null, vertex: 0, vertices: 0, quad: 0, quads: 0, octants: [0, 0, 0, 0, 0, 0, 0, 0, 0], used: this.search, urgency: 0, distance: 0, seen: -1,
    };
  }

  /** Lowest and highest raster elevation under a square, with room for the filter kernel. Null outside the loaded world. */
  private elevations(x: number, z: number, size: number, voxel: number): [number, number] | null {
    let lo = Infinity;
    let hi = -Infinity;
    for (let l = 0; l < 4; l++) {
      const b = this.bounds[l];
      const r = this.rasters[l];
      if (!b || !r) continue;
      const d = LEVELS[l];
      const cell = d.size / r.samples;
      const pad = 3 * Math.max(cell, voxel);
      const x0 = x - pad - d.x0, x1 = x + size + pad - d.x0, z0 = z - pad - d.z0, z1 = z + size + pad - d.z0;
      if (x1 <= 0 || z1 <= 0 || x0 >= d.size || z0 >= d.size) continue;
      if (x1 - x0 < b.cell * 2) {
        const k = (r.max - r.min) / 65535;
        const n = r.samples;
        const i0 = Math.max(0, Math.floor(x0 / cell)), i1 = Math.min(n - 1, Math.ceil(x1 / cell));
        const j0 = Math.max(0, Math.floor(z0 / cell)), j1 = Math.min(n - 1, Math.ceil(z1 / cell));
        let a = 65535, c = 0;
        for (let j = j0; j <= j1; j++)
          for (let i = i0; i <= i1; i++) {
            const v = r.data[j * n + i];
            if (v < a) a = v;
            if (v > c) c = v;
          }
        lo = Math.min(lo, r.min + a * k);
        hi = Math.max(hi, r.min + c * k);
      } else {
        let m = 0;
        while (m < b.maps.length - 1 && (x1 - x0) / (b.cell * 2 ** m) > 4) m++;
        const map = b.maps[m];
        const s = b.cell * 2 ** m;
        const i0 = Math.max(0, Math.floor(x0 / s)), i1 = Math.min(map.n - 1, Math.floor(x1 / s));
        const j0 = Math.max(0, Math.floor(z0 / s)), j1 = Math.min(map.n - 1, Math.floor(z1 / s));
        for (let j = j0; j <= j1; j++)
          for (let i = i0; i <= i1; i++) {
            const o = (j * map.n + i) * 2;
            if (map.v[o] < lo) lo = map.v[o];
            if (map.v[o + 1] > hi) hi = map.v[o + 1];
          }
      }
      // A finer level that covers the whole square replaces the coarser ones.
      if (x0 > 256 && z0 > 256 && x1 < d.size - 256 && z1 < d.size - 256) break;
    }
    // Measured walls may lean out over ground that the raster does not know.
    const w = this.cliffs;
    if (w) {
      const d = LEVELS[0];
      const pad = 3 + 3 * voxel;
      const i0 = Math.max(0, Math.floor((x - pad - d.x0) / CLIFF_CELL)), i1 = Math.min(CLIFF_CELLS - 1, Math.floor((x + size + pad - d.x0) / CLIFF_CELL));
      const j0 = Math.max(0, Math.floor((z - pad - d.z0) / CLIFF_CELL)), j1 = Math.min(CLIFF_CELLS - 1, Math.floor((z + size + pad - d.z0) / CLIFF_CELL));
      // Large chunks reach over the raster's whole range anyway.
      if (size < 600)
        for (let j = j0; j <= j1; j++)
          for (let i = i0; i <= i1; i++) {
            const o = (j * CLIFF_CELLS + i) * 2;
            if (w[o] < lo) lo = w[o];
            if (w[o + 1] > hi) hi = w[o + 1];
          }
    }
    return hi >= lo ? [lo, hi] : null;
  }

  /** Forgets chunks that were not needed for more than `age` searches, at most about `most` of them at a time. Returns how many. */
  evict(age: number, most: number, free: (c: Chunk) => void) {
    let freed = 0;
    // True when nothing in a chunk is worth keeping. Its finer chunks are gone then.
    const visit = (c: Chunk): boolean => {
      const idle = c.state !== State.Fresh && this.search - c.used > age;
      const { kids } = c;
      if (!kids) return idle;
      let empty = true;
      for (let o = 0; o < 8; o++) {
        const k = kids[o];
        if (k && !visit(k)) empty = false;
      }
      if (!empty || freed >= most) return false;
      for (let o = 0; o < 8; o++) if (kids[o]?.state === State.Stored) { free(kids[o]!); freed++; }
      c.kids = null;
      return idle;
    };
    for (const c of this.roots) visit(c);
    return freed;
  }
}

/** From a point to the part of the chunk that can contain surface. */
export function distance(c: Chunk, p: Vec3): number {
  const x = Math.max(c.x - p[0], 0, p[0] - c.x - c.size);
  const y = Math.max(c.lo - p[1], 0, p[1] - c.hi);
  const z = Math.max(c.z - p[2], 0, p[2] - c.z - c.size);
  return Math.sqrt(x * x + y * y + z * z);
}

function octantDistance(c: Chunk, octant: number, p: Vec3): number {
  const h = c.size / 2;
  const x = c.x + (octant & 1) * h - p[0], y = c.y + ((octant >> 1) & 1) * h - p[1], z = c.z + (octant >> 2) * h - p[2];
  const dx = Math.max(x, 0, -x - h), dy = Math.max(y, 0, -y - h), dz = Math.max(z, 0, -z - h);
  return Math.sqrt(dx * dx + dy * dy + dz * dz);
}

const CURVE = 6.8306e-8;
const lo: Vec3 = [0, 0, 0];
const hi: Vec3 = [0, 0, 0];
/** Frustum test. Camera passes bend the ground down with distance (curve() in frame.wgsl), shadow passes do not. */
export function inView(c: Chunk, p: Vec3, planes: Float32Array, curved = true): boolean {
  // Vertices of the lower faces and of parents reach a little beyond the cube.
  const v = 2 * voxelSize(c.level);
  lo[0] = c.x - p[0] - v; lo[1] = c.lo - p[1] - v; lo[2] = c.z - p[2] - v;
  hi[0] = c.x + c.size - p[0] + v; hi[1] = c.hi - p[1] + v; hi[2] = c.z + c.size - p[2] + v;
  if (curved) {
    const nx = Math.max(lo[0], 0, -hi[0]), nz = Math.max(lo[2], 0, -hi[2]);
    const fx = Math.max(-lo[0], hi[0]), fz = Math.max(-lo[2], hi[2]);
    lo[1] -= (fx * fx + fz * fz) * CURVE;
    hi[1] -= (nx * nx + nz * nz) * CURVE;
  }
  return boxVisible(planes, lo, hi);
}
