// Terrain for the node tests: the shipped tiles in public/world, decoded as described in docs/BRIEF.md.
import './ts.mjs';
import { readFileSync, existsSync } from 'node:fs';
import { gunzipSync } from 'node:zlib';
import { join, dirname } from 'node:path';
import { fileURLToPath } from 'node:url';

export const ROOT = join(dirname(fileURLToPath(import.meta.url)), '../../..');
const { SimWorld, buildPyramid } = await import('../../../src/sim/world.ts');
const { parseTrees, parseBuildings } = await import('../../../src/sim/files.ts');
const { CliffField } = await import('../../../src/sim/cliffs.ts');
export { SimWorld };

const shared = (T, n) => new T(new SharedArrayBuffer(n * T.BYTES_PER_ELEMENT));
const json = (f) => JSON.parse(readFileSync(join(ROOT, 'public/world', f), 'utf8'));

const { decodeHeights, decodeClasses, halveHeights, halveClasses } = await import('../../../src/engine/assets/decode.ts');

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
  let finer;
  return ['L0', 'L1'].map((name) => {
    const l = meta[name], f = finer;
    const data = raster(Uint16Array, l, decodeHeights, (n) => halveHeights(f.data, n, [f.min, f.max], [l.min, l.max]));
    const surface = raster(Uint8Array, levels[name].surf, decodeClasses, (n) => halveClasses(f.surface, n));
    const r = finer = { data, width: l.size, height: l.size, cell: l.cell, x0: l.x0, z0: l.z0, min: l.min, max: l.max, surface };
    const p = buildPyramid(r);
    p.mips = p.mips.map((m) => { const s = shared(Uint16Array, m.length); s.set(m); return s; });
    return { ...r, pyramid: p };
  });
}
/** The obstacles exactly as the game reads them: 770,000 trees, 7,800 buildings, 9,400 capsules of rope and pylon. */
export function loadObstacles(only) {
  const out = {}, gz = (f) => new Uint8Array(gunzipSync(readFileSync(join(ROOT, 'public/world', f))));
  const has = (f) => (!only || f.startsWith(only)) && existsSync(join(ROOT, 'public/world', f));
  if (has('trees.json')) { const m = json('trees.json'); out.trees = parseTrees(gz(m.file), m); }
  if (has('buildings.json')) { const m = json('buildings.json'); out.buildings = parseBuildings(gz(m.bin), m.sections.buildings); }
  if (has('cliffs.json')) { const { sdf } = json('cliffs.json'); if (sdf) out.cliffs = new CliffField(gz(sdf.file), sdf); }
  if (has('lines.json')) out.cables = Float32Array.from(json('lines.json').collision.data);
  return out;
}
/** Bare terrain, or the whole world with `true`. */
export const loadWorld = (extra = {}) => new SimWorld({ heights: loadHeights(), ...(extra === true ? loadObstacles() : extra) });
