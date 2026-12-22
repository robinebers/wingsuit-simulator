// Terrain for the node tests: the shipped tiles in public/world, decoded as described in docs/BRIEF.md.
import './ts.mjs';
import { readFileSync, existsSync } from 'node:fs';
import { gunzipSync } from 'node:zlib';
import { join, dirname } from 'node:path';
import { fileURLToPath } from 'node:url';

export const ROOT = join(dirname(fileURLToPath(import.meta.url)), '../../..');
const { SimWorld, buildPyramid, createHit } = await import('../../../src/sim/world.ts');
const { parseBuildings } = await import('../../../src/sim/files.ts');
const { unpack } = await import('../../../src/engine/assets/packed/index.ts');
const { CliffField } = await import('../../../src/sim/cliffs.ts');
export { SimWorld, CliffField, createHit };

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
  const out = {}, file = (shape, f) => { const b = gunzipSync(readFileSync(join(ROOT, 'public/world', f))); return unpack(shape, new Uint8Array(b.buffer.slice(b.byteOffset, b.byteOffset + b.length))).result; };
  const has = (f) => (!only || f.startsWith(only)) && existsSync(join(ROOT, 'public/world', f));
  if (has('trees.bin.gz')) out.trees = file('trees', 'trees.bin.gz').solid;
  if (has('buildings.bin.gz')) out.buildings = parseBuildings(file('houses', 'buildings.bin.gz').houses);
  if (has('cliffs.json')) { const { sdf } = json('cliffs.json'); if (sdf) out.cliffs = new CliffField(file('bricks', sdf.file), sdf); }
  if (has('lines.bin.gz')) { const { data, about } = file('records', 'lines.bin.gz'); out.cables = new Float32Array(data.buffer, about.at[1], (about.at[2] - about.at[1]) / 4); }
  return out;
}
/** Bare terrain, or the whole world with `true`. */
export function loadWorld(extra = {}) {
  const w = new SimWorld({ heights: loadHeights(), ...(extra === true ? loadObstacles() : extra) }), t = w.trees;
  // In the game the trees are measured when somebody comes near.
  if (t) for (let i = 0; i < t.y.length; i++) if (Number.isNaN(t.y[i])) t.y[i] = w.ground(t.x[i], t.z[i]);
  return w;
}
