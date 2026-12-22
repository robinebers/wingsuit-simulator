// Is the drawn ground watertight? Reads the meshes of all drawn chunks back, applies the morph exactly like the vertex shader and
// counts edges that belong to only one triangle. Must be 0 apart from the outer border of the world.
//   node tools/tests/terrain/seams.mjs --view west-wall-15m,summit-n
//   node tools/tests/terrain/seams.mjs --stream --view west-wall-15m     while flying, with too few jobs and too little memory
import fs from 'node:fs';
import path from 'node:path';
import { APP_OPTIONS, openApp } from '../../shot/lib/app.mjs';
import { TOOLS, parseArgs, run } from '../../shot/lib/common.mjs';
import { lockShared } from '../../shot/lib/lock.mjs';

const o = parseArgs('node tools/tests/terrain/seams.mjs --view a,b', { view: { type: 'str', def: 'west-wall-15m,glacier-close,valley-flight,landing-meadow', help: 'views' }, stream: { type: 'bool', def: false, help: 'test in flight, starved' }, ...APP_OPTIONS });
await run(async () => {
  await lockShared('terrain seams');
  const views = JSON.parse(fs.readFileSync(path.join(TOOLS, 'views.json'), 'utf8')).views;
  const app = await openApp({ ...o, page: '/tools/tests/terrain/index.html', query: `terrain=test${o.stream ? '&jobs=5&pool=0.12&detail=0.5&readback=250' : ''}${o.query ? '&' + o.query : ''}` });
  let bad = 0;
  for (const name of o.view.split(',')) {
    await app.apply({ fov: 65, ...views[name] });
    if (!o.stream) { await app.settle(20); await app.step(4); }
    for (let round = 0; round < (o.stream ? 5 : 1); round++) {
    const r = await app.ev('seams', 120e3, async (stream) => {
      if (stream) {
        // Real time, no waiting for the GPU, 60 m/s, changing direction.
        const w = window.__wing;
        w.freeze(true);
        w.setGlide(60, (stream * 67) % 360);
        const t0 = performance.now();
        while (performance.now() - t0 < 900 || (!window.__terrain.settled && performance.now() - t0 < 4000)) { w.tick(1 / 60); await new Promise((r) => requestAnimationFrame(r)); }
      }
      const { drawn, vertexBuffer, indexBuffer, slotVertices, slotIndices, slotArguments, camera, morph } = window.__terrain.test();
      const { reach, settled, busy, missing, thrift, pressure } = window.__terrain;
      const dev = window.__wing.engine.device;
      const read = async (b) => {
        const s = dev.createBuffer({ size: b.size, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
        const e = dev.createCommandEncoder();
        e.copyBufferToBuffer(b, 0, s, 0, b.size);
        dev.queue.submit([e.finish()]);
        await s.mapAsync(GPUMapMode.READ);
        const d = new Uint16Array(s.getMappedRange().slice(0));
        s.destroy();
        return d;
      };
      const fresh = drawn.some((c) => c.state === 1);
      const [VP, IP, VS, IS, AS] = await Promise.all([read(vertexBuffer), read(indexBuffer), ...(fresh ? [read(slotVertices), read(slotIndices), read(slotArguments).then((d) => new Uint32Array(d.buffer))] : [])]);
      let freshDrawn = 0;
      const ids = new Map(), pos = [];
      const id = (key, p) => { let k = ids.get(key); if (k === undefined) { k = pos.length; ids.set(key, k); pos.push(p); } return k; };
      const edges = new Map();
      let triangles = 0, degenerate = 0;
      const BIG = 2 ** 26;
      for (const c of drawn) {
        const u = 2 ** (c.level - 14), m = morph[c.level];
        // Fresh chunks are still in their job slot, with sizes only the GPU knows.
        const slot = c.state === 1, V = slot ? VS : VP, I = slot ? IS : IP;
        const parts = Array.from({ length: 8 }, (_, a) => (slot ? [AS[(c.slot * 9 + a) * 5 + 2] / 6, AS[(c.slot * 9 + a) * 5] / 6] : [c.quad + c.octants[a], c.octants[a + 1] - c.octants[a]]));
        const base = slot ? AS[(c.slot * 9 + 8) * 5 + 3] : c.vertex;
        if (slot) freshDrawn++;
        let top = c.vertices;
        if (slot) { top = 0; for (const [at, n] of parts) for (let i = at * 6; i < (at + n) * 6; i++) if (I[i] >= top) top = I[i] + 1; }
        const map = new Int32Array(top);
        for (let i = 0; i < top; i++) {
          const k = (base + i) * 10;
          const own = [0, 1, 2].map((a) => [c.x, c.y, c.z][a] + (V[k + a] - 1024) * u);
          const par = [0, 1, 2].map((a) => [c.x, c.y, c.z][a] + (V[k + 3 + a] - 1024) * u * 2);
          const d = Math.hypot(own[0] - camera[0], own[1] - camera[1], own[2] - camera[2]);
          const t = Math.min(1, Math.max(0, (d - m[0]) * m[1]));
          const key = t >= 1 ? par.join() : t <= 0 ? own.join() : `${own.join()}|${par.join()}`;
          map[i] = id(key, own.map((v, a) => v * (1 - t) + par[a] * t).concat(d, c.level, t, own, par, [c.x, c.y, c.z]));
        }
        for (let a = 0; a < 8; a++) if ((c.mask >> a) & 1) for (let q = 0; q < parts[a][1] * 2; q++) {
          const k = (parts[a][0] * 2 + q) * 3;
          const t = [map[I[k]], map[I[k + 1]], map[I[k + 2]]];
          if (t[0] === t[1] || t[1] === t[2] || t[2] === t[0]) { degenerate++; continue; }
          triangles++;
          for (let e = 0; e < 3; e++) {
            const a = t[e], b = t[(e + 1) % 3];
            const key = a < b ? a * BIG + b : b * BIG + a;
            edges.set(key, (edges.get(key) ?? 0) + (a < b ? 1 : -1));
          }
        }
      }
      let open = 0, border = 0;
      const where = [], levels = {};
      for (const [key, n] of edges) {
        if (n === 0) continue;
        const p = pos[Math.floor(key / BIG)], q = pos[key % BIG];
        if (Math.max(Math.abs(p[0]), Math.abs(p[2])) > window.__terrain.extent * 0.98) { border++; continue; }
        open++;
        const l = `${p[4]}-${q[4]}`;
        levels[l] = (levels[l] ?? 0) + 1;
        if (where.length < 6) where.push({ at: p.slice(0, 3).map((v) => +v.toFixed(3)), distance: +p[3].toFixed(2), levels: [p[4], q[4]], plane: [0, 1, 2].map((a) => { const g = 2 ** (p[4] + 1); const f = p[a] / g; return +((f - Math.round(f)) * 32).toFixed(2); }), morph: [p[5], q[5]], length: +Math.hypot(p[0] - q[0], p[1] - q[1], p[2] - q[2]).toFixed(3) });
      }
      // For a few open edges: the closest vertex that belongs to another chunk, and how it differs in 1/1024 voxels.
      const twins = [];
      const openIds = new Set();
      for (const [key, n] of edges) if (n !== 0) { openIds.add(Math.floor(key / BIG)); openIds.add(key % BIG); }
      const list = [...openIds].map((i) => pos[i]);
      for (let k = 0; k < list.length && twins.length < 14; k += Math.ceil(list.length / 14)) {
        const p = list[k];
        let best = null, bd = Infinity;
        for (const q of pos) {
          if (q === p || (q[12] === p[12] && q[13] === p[13] && q[14] === p[14] && q[4] === p[4])) continue;
          const d = (q[0] - p[0]) ** 2 + (q[1] - p[1]) ** 2 + (q[2] - p[2]) ** 2;
          if (d < bd) { bd = d; best = q; }
        }
        const u = 2 ** (p[4] - 14);
        twins.push(best && { level: [p[4], best[4]], t: [p[5].toFixed(3), best[5].toFixed(3)], apart: [0, 1, 2].map((a) => +((best[a] - p[a]) / u).toFixed(1)), chunk: [0, 1, 2].map((a) => (best[12 + a] - p[12 + a]) / (u * 32768)), cell: [0, 1, 2].map((a) => ((p[6 + a] - p[12 + a]) / (u * 1024)).toFixed(2)) });
      }
      return { twins, state: { fresh: freshDrawn, reach: +reach.toFixed(2), settled, busy, missing, thrift: +thrift.toFixed(2), pressure: +pressure.toFixed(2), finest: Math.min(...drawn.map((c) => c.level)) }, chunks: drawn.length, triangles, degenerate, edges: edges.size, open, border, levels, where, radius: window.__terrain.radius.slice(0, 8), morph: morph.slice(0, 6) };
    }, o.stream ? round + 1 : 0);
    bad += r.open;
    console.log(`${r.open ? 'OPEN' : 'ok  '} ${name}: ${r.open} open edges of ${r.edges}, ${r.chunks} chunks, ${r.triangles} triangles, ${r.degenerate} degenerate, ${r.border} on the world border${o.stream ? '  ' + JSON.stringify(r.state) : ''}`);
    if (r.open) console.log(r.twins.map((t) => '  twin ' + JSON.stringify(t)).join('\n'));
    if (r.open) console.log(`  by level pair ${JSON.stringify(r.levels)}\n${r.where.map((w) => `  at ${w.at} dist ${w.distance} levels ${w.levels} morph ${w.morph.map((m) => m.toFixed(3))} length ${w.length} planes ${JSON.stringify(w.plane)}`).join('\n')}`);
    }
  }
  return (await app.finish()) || (bad ? 1 : 0);
});
