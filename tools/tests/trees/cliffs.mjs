// Stands the surveyed trees on the wall field without a browser and reports what happened. usage: node tools/tests/trees/cliffs.mjs
import { readFileSync } from 'node:fs';
import { gunzipSync } from 'node:zlib';
import { stripTypeScriptTypes } from 'node:module';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
const R = join(dirname(fileURLToPath(import.meta.url)), '../../..');
let src = readFileSync(join(R, 'src/render/trees/cliffs.ts'), 'utf8').replace(/^import .*$/m, '').replace(/^export const TERRAIN.*$/m, '');
src = src.replace('constructor(private readonly m: Sdf, data: Uint8Array<ArrayBuffer>) {', 'm: any;\n  constructor(m: Sdf, data: Uint8Array<ArrayBuffer>) {\n    this.m = m;');
const { CliffField, standOnCliffs } = await import('data:text/javascript;base64,' + Buffer.from(stripTypeScriptTypes(src)).toString('base64'));
const un = (f) => { const b = gunzipSync(readFileSync(join(R, 'public/world', f))); return new Uint8Array(b.buffer.slice(b.byteOffset, b.byteOffset + b.length)); };
const field = new CliffField(JSON.parse(readFileSync(join(R, 'public/world/cliffs.json'))).sdf, un('cliffs_sdf.bin.gz'));
const meta = JSON.parse(readFileSync(join(R, 'public/world/trees.json')));
const raw = un(meta.file);
const { decodeHeights } = await import(join(R, 'src/engine/assets/decode.ts'));
const L0 = JSON.parse(readFileSync(join(R, 'public/world/heights.json'))).levels.L0;
const tiles = new Map();
const at = (x, z) => {
  const i = Math.min(8191, Math.max(0, Math.floor(x + 4608))), j = Math.min(8191, Math.max(0, Math.floor(z + 4096)));
  const key = `${i >> 10}_${j >> 10}`;
  if (!tiles.has(key)) tiles.set(key, decodeHeights(new Uint8Array(readFileSync(join(R, `public/world/height_L0_${key}.bin`))).buffer, 1024));
  return L0.min + (tiles.get(key)[(j & 1023) * 1024 + (i & 1023)] / 65535) * (L0.max - L0.min);
};
const survey = stripTypeScriptTypes(readFileSync(join(R, 'src/render/trees/survey.ts'), 'utf8'));
const { cleanSurvey } = await import('data:text/javascript;base64,' + Buffer.from(survey).toString('base64'));
{
  const f = new Float32Array(raw.buffer), inner = (i) => f[i * 3] > -4600 && f[i * 3] < 3576 && f[i * 3 + 1] > -4088 && f[i * 3 + 1] < 4088;
  // The test reads L0 only, so trees outside of it are left out here. The game has all levels.
  const keep = []; for (let i = 0; i < meta.count; i++) if (inner(i)) keep.push(i);
  const part = new Uint8Array(keep.length * 12); keep.forEach((i, k) => part.set(raw.subarray(i * 12, i * 12 + 12), k * 12));
  const old = part.slice();
  keep.forEach(() => 0); at(0, 0);
  const t = performance.now(), r = cleanSurvey(part, keep.length, at), ms = performance.now() - t;
  const steep = (i) => { const g = new Float32Array(part.buffer), x = g[i * 3], z = g[i * 3 + 1]; return (Math.atan(Math.hypot(at(x + 4, z) - at(x - 4, z), at(x, z + 4) - at(x, z - 4)) / 8) * 180) / Math.PI; };
  const bins = [[0, 45], [45, 55], [55, 62], [62, 70], [70, 75], [75, 90]].map(([a, b]) => ({ a, b, n: 0, left: 0, o40: 0, n40: 0, max: 0 }));
  for (let i = 0; i < keep.length; i++) { const s = steep(i), q = bins.find((b) => s >= b.a && s < b.b), h = part[i * 12 + 8] / 4; q.n++; if (h) q.left++; if (old[i * 12 + 8] > 160) q.o40++; if (h > 40) q.n40++; q.max = Math.max(q.max, h); }
  console.log(`cleanSurvey: ${keep.length} trees, ${ms.toFixed(0)} ms, capped ${r.capped}, dropped ${r.dropped}`);
  for (const b of bins) console.log(`  ${b.a}-${b.b} deg: ${b.n} trees, ${b.left} left, over 40 m ${b.o40} -> ${b.n40}, tallest ${b.max} m`);
  const g = new Float32Array(part.buffer);
  for (let i = 0; i < keep.length; i++) if (Math.hypot(g[i * 3] + 2230, g[i * 3 + 1] + 2962) < 4 && old[i * 12 + 8] > 150) console.log(`  the giant beside the Staubbach at ${g[i * 3].toFixed(0)}, ${g[i * 3 + 1].toFixed(0)}: ${old[i * 12 + 8] / 4} m -> ${part[i * 12 + 8] / 4} m`);
}
const before = raw.slice();
const t = performance.now();
const r = standOnCliffs(raw, meta.count, field, at);
const ms = performance.now() - t;
const f = new Float32Array(raw.buffer), g = new Float32Array(before.buffer);
const dy = [], dh = [], shift = [];
for (let i = 0; i < meta.count; i++) if (!Number.isNaN(r.feet[i])) { dy.push(r.feet[i] - at(g[i * 3], g[i * 3 + 1])); dh.push((raw[i * 12 + 8] - before[i * 12 + 8]) / 4); shift.push(Math.hypot(f[i * 3] - g[i * 3], f[i * 3 + 1] - g[i * 3 + 1])); }
const q = (l) => { l.sort((a, b) => a - b); return [0.02, 0.25, 0.5, 0.75, 0.98].map((p) => l[Math.floor(p * (l.length - 1))]?.toFixed(1)).join(' '); };
console.log(`${ms.toFixed(0)} ms, moved ${r.moved}, dropped ${r.dropped}`);
console.log('foot minus raster, m (2 25 50 75 98 %):', q(dy), '| height change:', q(dh), '| sideways:', q(shift));
