// Terrain for the node tests: the shipped tiles in public/world, decoded as described in docs/BRIEF.md.
import './ts.mjs';
import { readFileSync, existsSync } from 'node:fs';
import { gunzipSync } from 'node:zlib';
import { join, dirname } from 'node:path';
import { fileURLToPath } from 'node:url';

export const ROOT = join(dirname(fileURLToPath(import.meta.url)), '../../..');
const { SimWorld, buildPyramid, createHit } = await import('../../../src/sim/world.ts');
const { unpack } = await import('../../../src/engine/assets/packed/index.ts');
const { CliffField } = await import('../../../src/sim/cliffs.ts');
export { SimWorld, CliffField, createHit };

const shared = (T, n) => new T(new SharedArrayBuffer(n * T.BYTES_PER_ELEMENT));
const json = (f) => JSON.parse(readFileSync(join(ROOT, 'public/world', f), 'utf8'));
/** A packed file of public/world as its worker hands it out. */
export function packed(shape, f) {
  const b = gunzipSync(readFileSync(join(ROOT, 'public/world', f)));
  return unpack(shape, new Uint8Array(b.buffer.slice(b.byteOffset, b.byteOffset + b.length))).result;
}

const { decodeHeights, decodeClasses, halveHeights, halveClasses, packClasses } = await import('../../../src/engine/assets/decode.ts');

/** A whole raster from its tiles. `half` makes the part inside from the finer level, as the loaders of the game do. */
function raster(T, level, decode, half) {
  const { size, tile, tiles, inner } = level, out = shared(T, size * size);
  const put = (v, n, x, y) => { for (let j = 0; j < n; j++) out.set(v.subarray(j * n, j * n + n), (y + j) * size + x); };
  for (const t of tiles) {
    const b = readFileSync(join(ROOT, 'public/world', t.file));
    put(decode(b.buffer.slice(b.byteOffset, b.byteOffset + b.length), tile), tile, t.tx * tile, t.ty * tile);
  }
  if (inner) {
    const n = inner.size, side = n + 2 * inner.margin, v = half(side * 2);
    for (let j = 0; j < n; j++) {
      const from = (j + inner.margin) * side + inner.margin;
      out.set(v.subarray(from, from + n), (inner.y + j) * size + inner.x);
    }
  }
  return out;
}

/** Rasters with surface classes and pyramids, in shared memory so that all test workers use one copy. */
export function loadHeights() {
  const meta = json('heights.json').levels, { levels } = json('imagery.json');
  let finer, whole;
  return ['L0', 'L1'].map((name) => {
    const l = meta[name], f = finer, half = whole;
    const data = raster(Uint16Array, l, decodeHeights, (n) => halveHeights(f.data, n, [f.min, f.max], [l.min, l.max]));
    const flat = whole = raster(Uint8Array, levels[name].surf, decodeClasses, (n) => halveClasses(half, n));
    const surface = shared(Uint8Array, flat.length / 2);
    surface.set(packClasses(flat));
    const r = finer = { data, width: l.size, height: l.size, cell: l.cell, x0: l.x0, z0: l.z0, min: l.min, max: l.max, surface };
    const p = buildPyramid(r);
    p.mips = p.mips.map((m) => { const s = shared(Uint16Array, m.length); s.set(m); return s; });
    return { ...r, pyramid: p };
  });
}
/** The obstacles exactly as the game reads them: 770,000 trees, 7,800 buildings, 9,400 capsules of rope and pylon. */
export function loadObstacles(only) {
  const out = {};
  const has = (f) => (!only || f.startsWith(only)) && existsSync(join(ROOT, 'public/world', f));
  if (has('trees.bin.gz')) out.trees = packed('trees', 'trees.bin.gz').solid;
  if (has('buildings.bin.gz')) out.buildings = packed('houses', 'buildings.bin.gz').solid;
  if (has('cliffs.json')) { const { sdf } = json('cliffs.json'); if (sdf) out.cliffs = new CliffField(packed('bricks', sdf.file), sdf); }
  if (has('lines.bin.gz')) { const { data, about } = packed('records', 'lines.bin.gz'); out.cables = new Float32Array(data.buffer, about.at[1], (about.at[2] - about.at[1]) / 4); }
  return out;
}
/** Bare terrain, or the whole world with `true`. */
export function loadWorld(extra = {}) {
  const w = new SimWorld({ heights: loadHeights(), ...(extra === true ? loadObstacles() : extra) }), t = w.trees;
  // In the game the trees are measured when somebody comes near.
  if (t) for (let i = 0; i < t.y.length; i++) if (Number.isNaN(t.y[i])) t.y[i] = w.ground(t.x[i], t.z[i]);
  return w;
}
