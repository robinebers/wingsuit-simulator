// Fast checks without a GPU: the tables of all falls and streams, and with the plain files also the triangulation of all
// lakes. Exit code 1 on failure.
//   node tools/tests/water/unit.mjs [folder with the plain files, laid out like public/]
import fs from 'node:fs';
import path from 'node:path';
import zlib from 'node:zlib';
import { createServer } from 'vite';
const P = path.resolve(import.meta.dirname, '../../..');
let bad = 0;
const check = (ok, what) => { if (!ok) { bad++; console.log(`FAIL ${what}`); } };
const vite = await createServer({ root: P, configFile: false, appType: 'custom', logLevel: 'error', server: { middlewareMode: true, hmr: false, watch: null, ws: false }, optimizeDeps: { noDiscovery: true } });
globalThis.GPUShaderStage = { VERTEX: 1, FRAGMENT: 2, COMPUTE: 4 }; globalThis.GPUColorWrite = { RED: 1, GREEN: 2, BLUE: 4 }; globalThis.GPUBufferUsage = {}; globalThis.GPUTextureUsage = {};
const file = (f) => fs.readFileSync(path.join(P, 'public', f));
globalThis.fetch = async (u) => new Response(file(String(u)), { headers: { 'content-type': 'application/octet-stream' } });
try {
  const { triangulate } = await vite.ssrLoadModule('/tools/pack/hydro.ts');
  const { readHydro, FALL_ROWS, FALL_VECS } = await vite.ssrLoadModule('/src/render/water/hydro.ts'), { unpack } = await vite.ssrLoadModule('/src/engine/assets/packed/index.ts');
  const packed = zlib.gunzipSync(file('world/hydro.bin.gz')), h = readHydro(unpack('records', new Uint8Array(packed), undefined).result);
  const plain = process.argv[2], lakes = plain ? JSON.parse(fs.readFileSync(path.join(plain, 'world/hydro.json'), 'utf8')).lakes : [];
  const shoelace = (r) => Math.abs(r.reduce((s, p, i) => { const q = r[(i + 1) % r.length]; return s + p[0] * q[1] - q[0] * p[1]; }, 0)) / 2;
  for (const l of lakes) {
    const t = triangulate(l.rings[0].map((p) => [...p]));
    let a = 0;
    for (let i = 0; i < t.length; i += 3) a += shoelace([t[i], t[i + 1], t[i + 2]]);
    const want = shoelace(l.rings[0]);
    check(Math.abs(a - want) < 0.01 * want + 1, `lake ${l.name ?? l.id}: triangles cover ${a.toFixed(0)} of ${want.toFixed(0)} m2`);
  }
  check(h.fallTable.every(Number.isFinite), 'fall table has a value that is not a number');
  h.falls.forEach((f, i) => {
    const row = (r, c) => h.fallTable[(i * FALL_ROWS + r) * FALL_VECS * 4 + c];
    for (let r = 1; r < FALL_ROWS; r++) {
      if (row(r, 11) >= row(r - 1, 11)) { check(false, `fall ${f.id} ${f.name}: heights do not fall at row ${r}`); break; }
      if (row(r, 3) < row(r - 1, 3) - 1e-3) { check(false, `fall ${f.id} ${f.name}: time runs backwards at row ${r}`); break; }
    }
    check(row(0, 2) > 0.1, `fall ${f.id}: no width at the lip`);
    check(f.bursts.length > 0 && f.bursts.length <= 3, `fall ${f.id}: ${f.bursts.length} impacts`);
    check(Math.abs(Math.hypot(row(64, 8), row(64, 9)) - 1) < 0.2, `fall ${f.id}: wall direction is not a unit vector`);
  });
  const s = h.segments;
  check(s.points.every(Number.isFinite), 'stream points have a value that is not a number');
  let ends = 0;
  let fine = 0, coarse = 0;
  for (const c of s.chunks) {
    for (const r of [c.fine, c.coarse]) check(s.points[(r.first + r.count) * 12 + 7] >= 16 && r.count > 0, `chunk at ${r.first} has no end mark`);
    fine += c.fine.count; coarse += c.coarse.count; ends++;
  }
  let folds = 0;
  for (const c of s.chunks) for (let k = c.fine.first; k < c.fine.first + c.fine.count - 1; k++) {
    const p = (i) => [s.points[i * 12], s.points[i * 12 + 2]], [a, b, d] = [p(k), p(k + 1), p(k + 2)];
    const u = [b[0] - a[0], b[1] - a[1]], v = [d[0] - b[0], d[1] - b[1]], l = Math.hypot(...u) * Math.hypot(...v);
    // Hairpins in a gorge are real. Points that were snapped to and fro across a river are 10 m and more apart.
    if (s.points[(k + 1) * 12 + 3] > 2 && Math.hypot(...u) > 4 && Math.hypot(...v) > 4 && (u[0] * v[0] + u[1] * v[1]) / l < -0.17) {
      folds++;
      console.log(`  fold at x ${b[0].toFixed(1)} z ${b[1].toFixed(1)}, width ${s.points[(k + 1) * 12 + 3].toFixed(1)} m, steps ${Math.hypot(...u).toFixed(1)} and ${Math.hypot(...v).toFixed(1)} m`);
    }
  }
  check(folds === 0, `${folds} places where a stream wider than 2 m jumps back on itself`);
  const size = zlib.gunzipSync(fs.readFileSync(path.join(P, 'src/render/water/data/ridges.bin.gz'))).length;
  check(size === 4096 * 32, `ridges.bin.gz has ${size} bytes`);
  check(zlib.gunzipSync(fs.readFileSync(path.join(P, 'src/render/water/data/comets.bin.gz'))).length === 4194240, 'comets.bin.gz has the wrong size');
  console.log(`${h.falls.length} falls, ${ends} stream chunks with ${fine} fine or ${coarse} coarse pieces, ${plain ? `${lakes.length} lakes` : 'lakes not checked'}: ${bad ? bad + ' problems' : 'ok'}`);
} finally { await vite.close(); }
process.exit(bad ? 1 : 0);
