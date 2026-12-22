/** The pilot and his parachute (public/pilot/pilot.bin.gz, canopy.bin.gz, docs/assets/pilot.md) as the buffers of src/render/pilot. */
import type { Columns } from './columns';

export interface Clip {
  frames: number;
  duration: number;
  /** frames * bones * 4 */
  rot: Float32Array;
  /** frames * 3, position of the hips */
  hips: Float32Array;
  /** frames * shapes */
  morph: Float32Array;
}
export interface FigureHead {
  /** All vertices, those of the cloth that comes first and has links, and those that the shapes move. */
  vertices: number; cloth: number; soft: number; shapes: number;
  /** Clip name, frames, seconds. */
  clips: [string, number, number][]; bones: number;
  about: any;
}
export interface Figure extends Omit<FigureHead, 'clips'> {
  /** VERTEX_WORDS u32 per vertex, see common.wgsl. */
  verts: Uint32Array<ArrayBuffer>;
  /** Two u32 per moved vertex and shape: snorm16 x, y, z. */
  morphs: Uint32Array<ArrayBuffer>;
  /** Four u32 per cloth vertex: neighbours left, right, up, down (u16), tangent weights, side of the fabric. */
  links: Uint32Array<ArrayBuffer>;
  indices: Uint32Array<ArrayBuffer>;
  clips: Record<string, Clip>;
}

export const VERTEX_WORDS = 10;
/** Steps per metre of positions, per texture width, and how many steps of the 16-bit normals one stored step is. */
export const POSITION = 32768, TEXTURE = 65536, NORMAL = 16;
export const TURN = 32767, HIPS = 131072, WEIGHT = 16384;

/**
 * For every vertex three earlier ones a, b, c: it lies about at a + b - c. In cloth these are neighbours along both threads and
 * the one across, elsewhere the last vertex three times.
 */
export function guides(links: ArrayLike<number>, cloth: number, count: number): Int32Array {
  const out = new Int32Array(count * 3);
  for (let i = 0; i < count; i++) {
    let a = i - 1, b = i - 1, c = i - 1;
    if (i < cloth) {
      let one = -1, found = false;
      for (let k = 0; k < 4; k++) if (links[i * 4 + k] < i) one = links[i * 4 + k];
      for (let k = 0; k < 4 && !found; k++) {
        const p = links[i * 4 + (k & 1)], q = links[i * 4 + 2 + (k >> 1)];
        if (p >= i || q >= i || p === q) continue;
        for (let m = 0; m < 4 && !found; m++) {
          const x = links[p * 4 + 2 + (m & 1)];
          if (x === links[q * 4 + (m >> 1)] && x < i && x !== p && x !== q) { a = p; b = q; c = x; found = true; }
        }
      }
      if (!found && one >= 0) a = b = c = one;
    }
    out[i * 3] = a; out[i * 3 + 1] = b; out[i * 3 + 2] = c;
  }
  return out;
}

export function unpackFigure(c: Columns): { result: Figure; transfer: ArrayBuffer[] } {
  const { clips: list, ...head } = c.head as unknown as FigureHead, { vertices, cloth, soft, shapes, bones } = head;
  const near = c.ints('near'), guide = guides(near, cloth, vertices);
  const follow = (v: Int32Array, from: number, count: number) => {
    for (let i = 1; i < count; i++) v[from + i] += v[from + guide[i * 3]] + v[from + guide[i * 3 + 1]] - v[from + guide[i * 3 + 2]];
    return v;
  };

  const verts = new Uint32Array(vertices * VERTEX_WORDS), f = new Float32Array(verts.buffer), b = new Uint8Array(verts.buffer), s = new Int16Array(verts.buffer);
  const W = VERTEX_WORDS;
  ['x', 'y', 'z'].forEach((n, k) => { const v = follow(c.ints(n), 0, vertices); for (let i = 0; i < vertices; i++) f[i * W + k] = v[i] / POSITION; });
  ['flutter', 'phase', 'thin', 'look', 'bone0', 'bone1', 'bone2', 'bone3', 'weight0', 'weight1', 'weight2', 'weight3'].forEach((n, k) => {
    const v = c.ints(n);
    for (let i = 0; i < vertices; i++) b[i * W * 4 + 12 + k] = v[i];
  });
  ['normalX', 'normalY', 'tangentX', 'tangentY'].forEach((n, k) => { const v = c.ints(n); for (let i = 0; i < vertices; i++) s[i * W * 2 + 12 + k] = Math.min(32767, Math.max(-32767, v[i] * NORMAL)); });
  ['u', 'v'].forEach((n, k) => { const v = follow(c.ints(n), 0, vertices); for (let i = 0; i < vertices; i++) f[i * W + 8 + k] = v[i] / TEXTURE; });

  const morphs = new Uint32Array(shapes * soft * 2), m = new Int16Array(morphs.buffer);
  ['shapeX', 'shapeY', 'shapeZ'].forEach((n, k) => {
    const v = c.ints(n);
    for (let t = 0; t < shapes; t++) follow(v, t * soft, soft);
    for (let i = 0; i < v.length; i++) m[i * 4 + k] = v[i];
  });

  const links = new Uint32Array(cloth * 4), l = new Uint16Array(links.buffer), across = c.ints('across'), along = c.ints('along'), side = c.bytes('side');
  for (let i = 0; i < cloth; i++) {
    for (let k = 0; k < 4; k++) l[i * 8 + k] = near[i * 4 + k];
    l[i * 8 + 4] = across[i]; l[i * 8 + 5] = along[i];
    links[i * 4 + 3] = side[i];
  }

  const indices = new Uint32Array(c.ints('indices'));
  const rot = c.ints('turns'), hips = c.ints('hips'), weights = c.ints('weights'), clips: Record<string, Clip> = {};
  let at = 0;
  for (const [name, frames, duration] of list) {
    const take = (v: Int32Array, width: number, steps: number) => {
      const out = new Float32Array(frames * width);
      for (let i = 0; i < frames * width; i++) {
        const o = at * width + i;
        // Straight on from the last two frames.
        v[o] += i < width ? 0 : i < 2 * width ? v[o - width] : 2 * v[o - width] - v[o - 2 * width];
        out[i] = v[o] / steps;
      }
      return out;
    };
    clips[name] = { frames, duration, rot: take(rot, bones * 4, TURN), hips: take(hips, 3, HIPS), morph: take(weights, shapes, WEIGHT) };
    at += frames;
  }
  return {
    result: { ...head, verts, morphs, links, indices, clips },
    transfer: [verts.buffer, morphs.buffer, links.buffer, indices.buffer, ...Object.values(clips).flatMap((q) => [q.rot.buffer, q.hips.buffer, q.morph.buffer] as ArrayBuffer[])],
  };
}
