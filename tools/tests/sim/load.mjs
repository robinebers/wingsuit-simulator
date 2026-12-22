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

function decodeHeights(file, n, out, size, tx, ty) {
  const b = gunzipSync(readFileSync(join(ROOT, 'public/world', file))), N = n * n;
  for (let j = 0; j < n; j++) {
    const row = (ty * n + j) * size + tx * n, up = row - size;
    for (let i = 0; i < n; i++) {
      const k = j * n + i, z = b[k] | (b[k + N] << 8), r = (z >>> 1) ^ -(z & 1);
      const l = i ? out[row + i - 1] : 0, u = j ? out[up + i] : 0, d = i && j ? out[up + i - 1] : 0;
      out[row + i] = (r + l + u - d) & 65535;
    }
  }
}

/** Rasters with surface classes and pyramids, in shared memory so that all test workers use one copy. */
export function loadHeights() {
  const meta = json('heights.json').levels;
  const surf = existsSync(join(ROOT, 'public/world/surf_L0_0_0.gz'));
  return ['L0', 'L1'].map((name) => {
    const l = meta[name], n = l.tile;
    const data = shared(Uint16Array, l.size * l.size);
    for (const t of l.tiles) decodeHeights(t.file, n, data, l.size, t.tx, t.ty);
    let surface;
    if (surf) {
      surface = shared(Uint8Array, l.size * l.size);
      for (const t of l.tiles) {
        const f = join(ROOT, `public/world/surf_${name}_${t.tx}_${t.ty}.gz`);
        if (!existsSync(f)) { surface = undefined; break; }
        const b = gunzipSync(readFileSync(f));
        for (let j = 0; j < n; j++) surface.set(b.subarray(j * n, j * n + n), (t.ty * n + j) * l.size + t.tx * n);
      }
    }
    const r = { data, width: l.size, height: l.size, cell: l.cell, x0: l.x0, z0: l.z0, min: l.min, max: l.max, surface };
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
