/**
 * Buildings (public/world/buildings.bin.gz, buildings_detail.bin.gz, docs/assets/vectors.md). A roof is stored once: its underside and
 * the boards along its edges follow from it, and so do most normals and texture coordinates from the corners.
 */
import { parseBuildings, type Solid } from '../../../sim/files';
import type { Columns } from './columns';

export const GROUPS = 6;
export interface HouseCell {
  origin: [number, number, number];
  min: [number, number, number];
  max: [number, number, number];
  /** First index and index count of the full mesh and of the distance mesh. */
  near: [number, number];
  far: [number, number];
  /** First instance and count per box group: three tiers (structure, balconies, fine detail), each split into boxes and cylinders. */
  boxes: [number, number][];
}
export interface Houses {
  cells: HouseCell[];
  /** One entry per vertex: f32x3 in the cell, snorm16x2 octahedral, i16x2 in cm, face | cell << 20. */
  positions: Float32Array<ArrayBuffer>; normals: Int16Array<ArrayBuffer>; uvs: Int16Array<ArrayBuffer>; ids: Uint32Array<ArrayBuffer>;
  /** Full mesh followed by the distance mesh. */
  indices: Uint32Array<ArrayBuffer>;
  /** 8 x u32 per face, 16 x u32 per house. */
  faces: Uint32Array<ArrayBuffer>; houses: Uint32Array<ArrayBuffer>;
  /** The boxes of the first tier, and the number of all. 8 x u32 each. */
  boxes: Uint32Array<ArrayBuffer>; allBoxes: number;
  /** What one can hit. */
  solid: Solid;
}

const CELL = 256, HALF = 8192;
export const ROOF = 0, WALL = 1, GABLE = 2, FASCIA = 3, SOFFIT = 4, FLAT = 5;
/** How the texture coordinates of a face come about: along and up the face from its lowest corner, height above the house's ground, or as stored. */
export const UPWARD = 0, STANDING = 1, STORED = 2;
/** Undersides and boards with this added stand for themselves (bridges). */
export const ALONE = 8;
export const isWall = (type: number) => type === WALL || type === GABLE;
export const isRoof = (type: number) => type === ROOF || type === FLAT;
/** Faces that are still drawn from afar. `length` in cm. */
export const isFar = (type: number, length: number) => isRoof(type) || (isWall(type) && length > 90);

/** Values of one house, last used first: `take(0)` is a new one, `take(k)` the k-th of the list. */
export class Recent {
  private list = new Int32Array(1 << 16);
  private size = 0;
  private fresh = 0;
  clear() { this.size = 0; }
  take(k: number): number {
    const { list } = this, n = this.size;
    if (!k) { list[this.size++] = this.fresh; return this.fresh++; }
    const v = list[n - k];
    for (let i = n - k; i < n - 1; i++) list[i] = list[i + 1];
    return (list[n - 1] = v);
  }
}

/** Mean normal of the triangles of a face; walls stand upright. `p` holds x, y, z per corner, `tri` its corner numbers. */
export function faceNormal(p: Float64Array, tri: ArrayLike<number>, from: number, to: number, upright: boolean, out: Float64Array) {
  let x = 0, y = 0, z = 0;
  for (let i = from; i < to; i += 3) {
    const a = tri[i] * 3, b = tri[i + 1] * 3, c = tri[i + 2] * 3;
    const ex = p[b] - p[a], ey = p[b + 1] - p[a + 1], ez = p[b + 2] - p[a + 2], fx = p[c] - p[a], fy = p[c + 1] - p[a + 1], fz = p[c + 2] - p[a + 2];
    x += ey * fz - ez * fy; y += ez * fx - ex * fz; z += ex * fy - ey * fx;
  }
  if (upright) y = 0;
  const l = Math.sqrt(x * x + y * y + z * z) || 1;
  out[0] = x / l; out[1] = y / l; out[2] = z / l;
}

export function octahedral(n: ArrayLike<number>, out: Int16Array, at: number) {
  const l = Math.abs(n[0]) + Math.abs(n[1]) + Math.abs(n[2]) || 1, x = n[0] / l, y = n[1] / l;
  const u = n[2] >= 0 ? x : (1 - Math.abs(y)) * (x >= 0 ? 1 : -1), v = n[2] >= 0 ? y : (1 - Math.abs(x)) * (y >= 0 ? 1 : -1);
  out[at] = Math.round(u * 32767);
  out[at + 1] = Math.round(v * 32767);
}
export function fromOctahedral(u: number, v: number, out: Float64Array) {
  let x = u / 32767, y = v / 32767;
  const z = 1 - Math.abs(x) - Math.abs(y), t = Math.max(-z, 0);
  x += x >= 0 ? -t : t; y += y >= 0 ? -t : t;
  const l = Math.sqrt(x * x + y * y + z * z);
  out[0] = x / l; out[1] = y / l; out[2] = z / l;
}

/** Texture coordinates in cm of the `count` corners in `p`. `ground` is the height of the house's ground in the frame of `p`. */
export function faceTexture(mode: number, p: Float64Array, count: number, n: Float64Array, ground: number, out: Int16Array, at: number) {
  const h = Math.sqrt(n[0] * n[0] + n[2] * n[2]) || 1, tx = n[2] / h, tz = -n[0] / h;
  // The second axis is normal x first axis.
  const bx = n[1] * tz, by = n[2] * tx - n[0] * tz, bz = -n[1] * tx;
  let u0 = Infinity, v0 = Infinity;
  for (let i = 0; i < count * 3; i += 3) {
    u0 = Math.min(u0, p[i] * tx + p[i + 2] * tz);
    v0 = Math.min(v0, p[i] * bx + p[i + 1] * by + p[i + 2] * bz);
  }
  for (let i = 0, o = at; i < count * 3; i += 3, o += 2) {
    out[o] = Math.round((p[i] * tx + p[i + 2] * tz - u0) * 100);
    out[o + 1] = Math.round((mode === STANDING ? p[i + 1] - ground : p[i] * bx + p[i + 1] * by + p[i + 2] * bz - v0) * 100);
  }
}

/** What the words of a face can be guessed from: length and top, height at the left and right end, place of the peak, bottom. In cm. */
export function faceSize(uvs: Int16Array, at: number, count: number, out: Int32Array) {
  let length = 0, top = -32768, bottom = 32767, left = 0, right = 0, peak = 0, peaks = 0;
  for (let i = at; i < at + count * 2; i += 2) { length = Math.max(length, uvs[i]); top = Math.max(top, uvs[i + 1]); bottom = Math.min(bottom, uvs[i + 1]); }
  for (let i = at; i < at + count * 2; i += 2) {
    if (uvs[i] < 2) left = Math.max(left, uvs[i + 1]);
    if (uvs[i] > length - 2) right = Math.max(right, uvs[i + 1]);
    if (uvs[i + 1] > top - 2) { peak += uvs[i]; peaks++; }
  }
  out[0] = length; out[1] = top; out[2] = left; out[3] = right; out[4] = Math.round(peak / peaks); out[5] = bottom;
}

/** Steps per metre of the numbers in a house: x, ground, z, height, axis x and z, half length, half width, eave. */
export const HOUSE_STEPS = [1000, 1000, 1000, 1000, 32767, 32767, 1000, 1000, 1000];

export function unpackHouses(c: Columns): { result: Houses; transfer: ArrayBuffer[] } {
  const { vertices, corners, farCorners } = c.head as unknown as { vertices: number; corners: number; farCorners: number };
  const inCell = c.ints('houses'), kinds = c.bytes('kind'), perHouse = c.ints('faces');
  const place = c.ints('cellPlace'), floor = c.ints('cellFloor'), bounds = c.ints('cellBounds'), counts = c.ints('cellBoxes');

  const count = perHouse.length, houses = new Uint32Array(count * 16), houseF = new Float32Array(houses.buffer);
  for (let k = 0; k < 16; k++) {
    const steps = HOUSE_STEPS[k];
    if (steps) { const v = c.ints(`house${k}`); for (let i = 0; i < count; i++) houseF[i * 16 + k] = v[i] / steps; }
    else for (let b = 0; b < 4; b++) { const v = c.bytes(`house${k}_${b}`); for (let i = 0; i < count; i++) houses[i * 16 + k] |= v[i] << (8 * b); }
  }

  const positions = new Float32Array(vertices * 3), normals = new Int16Array(vertices * 2), uvs = new Int16Array(vertices * 2), ids = new Uint32Array(vertices);
  const indices = new Uint32Array(corners + farCorners), faces = new Uint32Array(kinds.length * 8);
  const size = c.ints('corners'), triangles = c.ints('triangles'), tri = c.ints('triangle'), finish = c.bytes('finish'), flags = c.bytes('flags');
  const xzBack = c.ints('xzBack'), yBack = c.ints('yBack'), xs = c.ints('x'), zs = c.ints('z'), ys = c.ints('y');
  const tilt = c.bytes('tilt'), nx = c.ints('nx'), ny = c.ints('ny'), mode = c.bytes('texture'), us = c.ints('u'), vs = c.ints('v');
  const thick = c.ints('thick'), edgeFrom = c.ints('edgeFrom'), edgeTo = c.ints('edgeTo');
  const more = [c.ints('length'), c.ints('top')], wall = ['left', 'right', 'peak', 'bottom', 'terrain', 'slope'].map((n) => c.ints(n));
  const wallBytes = ['columns', 'storeys', 'width', 'height', 'balconies', 'sill', 'missing', 'seed', 'roof', 'start', 'end'].map((n) => c.bytes(n));
  const photo = ['photoX', 'photoY', 'photoW', 'photoH'].map((n) => c.ints(n)), colour = ['red', 'green', 'blue', 'alpha'].map((n) => c.bytes(n));

  const flat = new Recent(), up = new Recent();
  const n = new Float64Array(3), s = new Int32Array(6), oct = new Int16Array(2);
  let p = new Float64Array(3 * 256);
  let vertex = 0, near = 0, far = corners, face = 0, corner = 0, item = 0, stored = 0, walls = 0, roofs = 0, tilted = 0, painted = 0, soffits = 0, boards = 0, house = 0;
  const cells: HouseCell[] = [];
  const firstBox = new Array(GROUPS).fill(0);
  for (let g = 0, at = 0; g < GROUPS; g++) { firstBox[g] = at; for (let i = g; i < counts.length; i += GROUPS) at += counts[i]; }

  const triangle = (a: number, b: number, d: number, distant: boolean) => {
    indices[near++] = a; indices[near++] = b; indices[near++] = d;
    if (distant) { indices[far++] = a; indices[far++] = b; indices[far++] = d; }
  };

  for (let cell = 0; cell < inCell.length; cell++) {
    const ox = (place[cell] % 64) * CELL - HALF, oz = Math.floor(place[cell] / 64) * CELL - HALF, oy = floor[cell];
    const near0 = near, far0 = far;
    const put = (x: number, y: number, z: number, u: number, v: number) => {
      positions[vertex * 3] = x; positions[vertex * 3 + 1] = y; positions[vertex * 3 + 2] = z;
      normals[vertex * 2] = oct[0]; normals[vertex * 2 + 1] = oct[1];
      uvs[vertex * 2] = u; uvs[vertex * 2 + 1] = v;
      ids[vertex++] = face | (cell << 20);
    };
    for (const last = house + inCell[cell]; house < last; house++) {
      flat.clear(); up.clear();
      const ground = houseF[house * 16 + 1] - oy;
      // The roof the next parts belong to: first vertex, corners, face, thickness, last edge.
      let roof = 0, k = 0, parent = 0, depth = 0, edge = 0;
      for (const end = face + perHouse[house]; face < end; face++) {
        let type = kinds[face];
        const w = face * 8;
        if (type === SOFFIT) {
          depth = thick[soffits++] / 1000;
          oct[0] = normals[roof * 2]; oct[1] = normals[roof * 2 + 1];
          fromOctahedral(oct[0], oct[1], n);
          n[0] = -n[0]; n[1] = -n[1]; n[2] = -n[2];
          octahedral(n, oct, 0);
          const first = vertex, from = near - triangles[stored - 1] * 3, to = near;
          for (let i = roof; i < roof + k; i++) put(positions[i * 3], positions[i * 3 + 1] - depth, positions[i * 3 + 2], uvs[i * 2], uvs[i * 2 + 1]);
          for (let i = from; i < to; i += 3) triangle(indices[i + 2] - roof + first, indices[i + 1] - roof + first, indices[i] - roof + first, false);
          faces[w] = (faces[parent * 8] & ~(15 << 16)) | (SOFFIT << 16);
          faces[w + 1] = faces[parent * 8 + 1];
          continue;
        }
        if (type === FASCIA) {
          const a = edge + edgeFrom[boards], b = a + edgeTo[boards++], A = (roof + a) * 3, B = (roof + b) * 3;
          edge = b;
          const dx = positions[B] - positions[A], dz = positions[B + 2] - positions[A + 2], l = Math.sqrt(dx * dx + dz * dz) || 1;
          n[0] = dz / l; n[1] = 0; n[2] = -dx / l;
          octahedral(n, oct, 0);
          const length = Math.round(l * 100), high = Math.round(depth * 100), v = vertex;
          put(positions[A], positions[A + 1] - depth, positions[A + 2], length, 0);
          put(positions[B], positions[B + 1] - depth, positions[B + 2], 0, 0);
          put(positions[B], positions[B + 1], positions[B + 2], 0, high);
          put(positions[A], positions[A + 1], positions[A + 2], length, high);
          triangle(v, v + 2, v + 1, false);
          triangle(v, v + 3, v + 2, false);
          faces[w] = (faces[parent * 8] & ~(15 << 16)) | (FASCIA << 16);
          faces[w + 1] = length | (high << 16);
          continue;
        }
        type &= 7;
        roof = vertex; parent = face; k = size[stored]; edge = 0;
        if (p.length < k * 3) p = new Float64Array(k * 6);
        for (let i = 0; i < k; i++, item++) {
          const at = flat.take(xzBack[item]);
          p[i * 3] = xs[at] / 1000 - ox; p[i * 3 + 1] = ys[up.take(yBack[item])] / 1000 - oy; p[i * 3 + 2] = zs[at] / 1000 - oz;
        }
        const first = corner;
        corner += triangles[stored] * 3;
        if (tilt[stored]) { oct[0] = nx[tilted]; oct[1] = ny[tilted++]; fromOctahedral(oct[0], oct[1], n); }
        else { faceNormal(p, tri, first, corner, !isRoof(type), n); octahedral(n, oct, 0); }
        const uv = vertex * 2;
        for (let i = 0; i < k; i++) {
          if (i && tilt[stored] === 2) { oct[0] = nx[tilted]; oct[1] = ny[tilted++]; }
          put(p[i * 3], p[i * 3 + 1], p[i * 3 + 2], 0, 0);
        }
        if (mode[stored] === STORED) for (let i = 0; i < k; i++) { uvs[uv + i * 2] = us[painted]; uvs[uv + i * 2 + 1] = vs[painted++]; }
        else faceTexture(mode[stored], p, k, n, ground, uvs, uv);
        faceSize(uvs, uv, k, s);
        const length = s[0] + more[0][stored], top = s[1] + more[1][stored], distant = isFar(type, length);
        for (let i = first; i < corner; i += 3) triangle(roof + tri[i], roof + tri[i + 1], roof + tri[i + 2], distant);
        faces[w] = house | (type << 16) | (finish[stored] << 20) | (flags[stored] << 28);
        faces[w + 1] = length | (top << 16);
        if (isWall(type)) {
          const [left, right, peak, bottom, terrain, slope] = wall, b = wallBytes, q = walls++;
          faces[w + 2] = (s[2] + left[q]) | ((s[3] + right[q]) << 16);
          faces[w + 3] = (s[4] + peak[q]) | ((s[5] + bottom[q]) << 16);
          faces[w + 4] = (terrain[q] & 0xffff) | ((terrain[q] + slope[q]) << 16);
          faces[w + 5] = b[0][q] | (b[1][q] << 8) | (b[2][q] << 16) | (b[3][q] << 24);
          faces[w + 6] = b[4][q] | (b[5][q] << 8) | (b[6][q] << 16) | (b[7][q] << 24);
          faces[w + 7] = b[8][q] | (b[9][q] << 8) | (b[10][q] << 16);
        } else if (isRoof(type)) {
          const q = roofs++;
          faces[w + 2] = photo[0][q] | (photo[1][q] << 16);
          faces[w + 3] = photo[2][q] | (photo[3][q] << 16);
          faces[w + 7] = colour[0][q] | (colour[1][q] << 8) | (colour[2][q] << 16) | (colour[3][q] << 24);
        }
        stored++;
      }
    }
    const b = cell * 6;
    cells.push({
      origin: [ox, oy, oz],
      min: [ox + bounds[b] / 10, oy + bounds[b + 1] / 10, oz + bounds[b + 2] / 10], max: [ox + bounds[b + 3] / 10, oy + bounds[b + 4] / 10, oz + bounds[b + 5] / 10],
      near: [near0, near - near0], far: [far0, far - far0],
      boxes: firstBox.map((at, g) => { firstBox[g] += counts[cell * GROUPS + g]; return [at, counts[cell * GROUPS + g]]; }),
    });
  }
  const boxes = unpackBoxes(c, houses).result, allBoxes = counts.reduce((a, b) => a + b, 0);
  const solid = parseBuildings(houses), { points, start, base, top, grid } = solid;
  return {
    result: { cells, positions, normals, uvs, ids, indices, faces, houses, boxes, allBoxes, solid },
    transfer: [positions, normals, uvs, ids, indices, faces, houses, boxes, points, start, base, top, grid.start, grid.items, grid.top].map((a) => a.buffer),
  };
}

/** Steps of a box's turn, and the part of the turn that is left out because it is the largest. */
export const TURN = 16384;
/** World place of steps in the frame of a house: x along its axis. Pylons (no house) stand in the world frame. */
const NOWHERE = [0, 0, 0, 0, 1, 0];

/** Boxes stand in rows: equal ones, evenly spaced from the first to the last. Places are in mm in the frame of their house. */
export function unpackBoxes(c: Columns, houses: Uint32Array): { result: Uint32Array<ArrayBuffer>; transfer: ArrayBuffer[] } {
  const f = new Float32Array(houses.buffer, houses.byteOffset, houses.length), none = houses.length / 16;
  const rows = c.ints('row'), house = c.ints('boxHouse'), cell = c.ints('boxCell'), floors = c.ints('boxFloor'), kind = c.bytes('boxKind');
  const from = [c.ints('boxX'), c.ints('boxY'), c.ints('boxZ')], span = [c.ints('spanX'), c.ints('spanY'), c.ints('spanZ')];
  const back = c.ints('turnBack'), axis = c.bytes('turnAxis'), turn = [c.ints('turn0'), c.ints('turn1'), c.ints('turn2')];
  const halfBack = [0, 1, 2].map((k) => c.ints(`half${k}Back`)), half = [0, 1, 2].map((k) => c.ints(`half${k}`)), cylinder = c.bytes('cylinder');
  const turns = new Recent(), sizes = [new Recent(), new Recent(), new Recent()];
  const out = new Uint32Array(rows.reduce((a, b) => a + b, 0) * 8), outF = new Float32Array(out.buffer), out16 = new Int16Array(out.buffer);
  const q = [0, 0, 0, 0];
  let at = 0, longer = 0;
  for (let r = 0; r < rows.length; r++) {
    const h = house[r], n = rows[r], i = cell[r];
    if (!r || h !== house[r - 1]) { turns.clear(); for (const s of sizes) s.clear(); }
    const [x0, y0, z0, , ax, az] = h === none ? NOWHERE : f.subarray(h * 16, h * 16 + 6);
    const t = turns.take(back[r]);
    let rest = 1;
    for (let k = 0, j = 0; k < 4; k++) if (k !== axis[t]) { q[k] = turn[j++][t] / TURN; rest -= q[k] * q[k]; }
    q[axis[t]] = Math.sqrt(rest);
    // The turn of the house about the vertical, then the turn of the box in it.
    const l = Math.sqrt(ax * ax + az * az), cos = ax / l, w = Math.sqrt(Math.max(0, (1 + cos) / 2)), y = (az > 0 ? -1 : 1) * Math.sqrt(Math.max(0, (1 - cos) / 2));
    const qx = w * q[0] + y * q[2], qy = w * q[1] + y * q[3], qz = w * q[2] - y * q[0], qw = w * q[3] - y * q[1];
    const [hx, hy, hz] = sizes.map((s, k) => half[k][s.take(halfBack[k][r])]);
    const dx = n > 1 ? span[0][longer] / (n - 1) : 0, dy = n > 1 ? span[1][longer] / (n - 1) : 0, dz = n > 1 ? span[2][longer++] / (n - 1) : 0;
    const ox = (floors[i * 2] % 64) * CELL - HALF, oz = Math.floor(floors[i * 2] / 64) * CELL - HALF, oy = floors[i * 2 + 1];
    for (let k = 0; k < n; k++, at += 8) {
      const x = (from[0][r] + dx * k) / 1000, z = (from[2][r] + dz * k) / 1000;
      outF[at] = x0 + x * ax - z * az - ox;
      outF[at + 1] = y0 + (from[1][r] + dy * k) / 1000 - oy;
      outF[at + 2] = z0 + x * az + z * ax - oz;
      out[at + 3] = hx | (hy << 16);
      out[at + 4] = hz | (kind[r] << 16) | (cylinder[r] << 24);
      out16[at * 2 + 10] = Math.round(qx * 32767); out16[at * 2 + 11] = Math.round(qy * 32767); out16[at * 2 + 12] = Math.round(qz * 32767); out16[at * 2 + 13] = Math.round(qw * 32767);
      out[at + 7] = (h === none ? 0xffff : h) | (i << 16);
    }
  }
  return { result: out, transfer: [out.buffer] };
}
