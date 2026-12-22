// Draw list counts and GPU cost of the trees, many configurations in one page load.
// usage: node tools/tests/trees/bench.mjs [--view a,b] [--sets counts|parts|lod] [--seconds 1.2]
import { APP_OPTIONS, openApp } from '../../shot/lib/app.mjs';
import path from 'node:path';
import fs from 'node:fs';
import { quickStats, writePng } from '../../shot/lib/img.mjs';
import { note, overallTimeout, parseArgs, run, table } from '../../shot/lib/common.mjs';
import { lockExclusive, lockShared } from '../../shot/lib/lock.mjs';
import { viewsByName } from '../../shot/lib/views.mjs';

const o = parseArgs('node tools/tests/trees/bench.mjs [options]', {
  view: { type: 'str', def: 'treetops-10m,valley-south', arg: 'a,b', help: 'views' },
  sets: { type: 'str', def: 'counts', arg: 'name', help: 'counts, parts (each list switched off) or lod (JSON list in --lod)' },
  lod: { type: 'str', arg: 'json', help: '[{"name":"x","lod":[..],"thin":[..]}, ...]' },
  shots: { type: 'str', arg: 'dir', help: 'save a picture of every configuration instead of measuring' },
  seconds: { type: 'num', def: 0.15, arg: 's', help: 'per measurement' },
  poses: { type: 'str', arg: 'file', help: 'views from a JSON file: [{name,pos,yaw,pitch,fov}, ...]' },
  flight: { type: 'str', arg: 'name', help: 'fly this autopilot line, log the draw lists and take its heaviest spots as views' },
  rounds: { type: 'num', def: 8, arg: 'n', help: 'rounds through all configurations' },
  ...APP_OPTIONS, dpr: { ...APP_OPTIONS.dpr, def: 2 }, scale: { ...APP_OPTIONS.scale, def: 0.5 }, weather: { ...APP_OPTIONS.weather, def: 'sunny' },
});
const NAMES = ['L0', 'L1', 'L2', 'L0 holes', 'L1 holes', 'L2 holes', 'imp 0', 'imp 1', 'imp 2', 'imp 3', 'imp 4', 'imp 5', 'shadow 0', 'shadow 1', 'shadow 2', 'shadow 3', 'near'];
await run(async () => {
  overallTimeout(o.timeout);
  const release = await (o.sets === 'counts' || o.shots ? lockShared('tree counts') : lockExclusive('tree bench'));
  const app = await openApp(o, { tap: Boolean(o.shots), pace: !o.shots });
  const counts = () => app.ev('counts', 20e3, async () => {
    const { args, eng } = window.__trees;
    const b = eng.device.createBuffer({ size: args.size, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    const e = eng.device.createCommandEncoder(); e.copyBufferToBuffer(args, 0, b, 0, args.size); eng.queue.submit([e.finish()]);
    await b.mapAsync(GPUMapMode.READ);
    const a = [...new Uint32Array(b.getMappedRange())]; b.destroy();
    const c = window.__wing.state, f = eng.view.fwd;
    return { a, agl: c.agl, speed: Math.hypot(...c.vel) * 3.6, cam: { pos: [...eng.view.pos], yaw: (Math.atan2(f[0], -f[2]) * 180) / Math.PI, pitch: (Math.asin(f[1]) * 180) / Math.PI, fov: (eng.view.fovY * 180) / Math.PI } };
  });
  const spots = [];
  if (o.flight) {
    await app.apply({ weather: o.weather });
    await app.auto(o.flight);
    const log = [];
    for (let t = 0; t < 240; t += 0.5) {
      await app.step(15, 1 / 30);
      const c = await counts();
      const n = (l) => c.a[l * 4 + 1];
      // Cost follows the triangles: about 0.77 ms per million for the camera and 0.5 for the shadow maps.
      const tri = (l) => (c.a[l * 4] / 3) * n(l) * 1e-6;
      const sum = (from, to) => { let q = 0; for (let l = from; l < to; l++) q += tri(l); return q; };
      log.push({ t: t + 0.5, cost: 0.77 * (sum(0, 12) + tri(16)) + 0.5 * sum(12, 16), near: n(16), l0: n(0) + n(3), l1: n(1) + n(4), l2: n(2) + n(5), ...c });
      if (['landed', 'crashed'].includes(await app.ev('phase', 5e3, () => window.__wing.state.phase))) break;
    }
    const full = NAMES.map((n, l) => [n, Math.max(...log.map((x) => x.a[l * 4 + 1]))]);
    console.log('most instances on this flight: ' + full.map(([n, v]) => `${n} ${v}`).join(', '));
    const best = [];
    for (const x of [...log].sort((p, q) => q.cost - p.cost)) if (best.length < 3 && best.every((b) => Math.abs(b.t - x.t) > 3)) best.push(x);
    console.log(`flight ${o.flight}: ${log.at(-1).t} s. Heaviest spots:`);
    for (const x of best) { console.log(`  t ${x.t} s, ${x.agl.toFixed(0)} m above ground, ${x.speed.toFixed(0)} km/h, estimate ${x.cost.toFixed(2)} ms: near ${x.near}, L0 ${x.l0}, L1 ${x.l1}, L2 ${x.l2}`); spots.push({ name: `${o.flight}-${x.t}s`, ...x.cam }); }
    console.log(`  low flight (< 60 m): ${log.filter((x) => x.agl < 60).length / 2} s`);
  }
  const TOP = { name: 'survey-top', pos: [-3500, 3349.6, -500], yaw: 0, pitch: -90, fov: 36.9, sun: [140, 52] };
  for (const v of o.poses ? JSON.parse(fs.readFileSync(o.poses, 'utf8')) : o.flight ? spots : o.view.split(',').flatMap((n) => (n === 'survey-top' ? [TOP] : viewsByName(n)))) {
    await app.apply({ ...v, weather: o.weather, ...(o.sun ? { sun: o.sun } : {}) });
    await app.settle();
    await app.ev('reset', 5e3, () => { const T = window.__trees; if (T.base) Object.assign(T.tune, structuredClone(T.base)); });
    await app.step(6);
    const c = await app.ev('counts', 20e3, async () => {
      const { args, eng, caps, data } = window.__trees;
      const b = eng.device.createBuffer({ size: args.size, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
      const e = eng.device.createCommandEncoder(); e.copyBufferToBuffer(args, 0, b, 0, args.size); eng.queue.submit([e.finish()]);
      await b.mapAsync(GPUMapMode.READ);
      const a = [...new Uint32Array(b.getMappedRange())]; b.destroy();
      return { a, caps, cascades: eng.cascades.map((x) => [x.enabled, +x.split.toFixed(0), +x.texel.toFixed(3)]), bytes: data.bytes };
    });
    const cfg = [{ name: 'all', skip: [] }];
    if (o.sets === 'parts') cfg.push({ name: 'no trees at all', skip: [...Array(17).keys()] }, { name: 'without near', skip: [16] }, { name: 'without L0', skip: [0, 3] }, { name: 'without L1', skip: [1, 4] }, { name: 'without L2', skip: [2, 5] },
      { name: 'without imp 0-1', skip: [6, 7] }, { name: 'without imp 2-5', skip: [8, 9, 10, 11] }, { name: 'without shadows', skip: [12, 13, 14, 15] }, { name: 'without shadow 1', skip: [13] }, { name: 'without shadow 2', skip: [14] }, { name: 'without shadow 3', skip: [15] });
    if (o.sets === 'lod') cfg.push({ name: 'no trees at all', skip: [...Array(17).keys()] }, ...JSON.parse(o.lod));
    const tris = c.a.filter((_, i) => i % 4 === 1).map((n, i) => (n * (i >= 6 && i < 12 ? 2 : c.a[i * 4] / 3)));
    console.log(`\n${v.name}: cascades ${JSON.stringify(c.cascades)}`);
    console.log(NAMES.map((n, i) => `${n} ${c.a[i * 4 + 1]}${c.a[i * 4 + 1] >= c.caps[i] ? ' FULL' : ''}`).join(', '));
    console.log(`triangles: camera ${((tris.slice(0, 12).reduce((a, b) => a + b, 0) + tris[16]) / 1e6).toFixed(2)} M, shadows ${(tris.slice(12, 16).reduce((a, b) => a + b, 0) / 1e6).toFixed(2)} M`);
    if (o.sets === 'counts') continue;
    if (o.shots) {
      fs.mkdirSync(o.shots, { recursive: true });
      for (const x of cfg) {
        if (x.name === 'no trees at all') continue;
        await app.ev('tune', 5e3, (t) => { const T = window.__trees; T.base ??= structuredClone(T.tune); Object.assign(T.tune, structuredClone(T.base), t); }, x);
        await app.step(20);
        const img = await app.grab();
        console.log(writePng(path.join(o.shots, `${v.name}-${x.name.replace(/ /g, '_')}.png`), img), 'mean', quickStats(img).mean.toFixed(3));
      }
      continue;
    }
    await app.call('freeze', false);
    // Other programs share this GPU and only ever make a frame slower. So: many short rounds in turn, and a low percentile.
    const low = (l) => [...l].sort((x, y) => x - y)[Math.floor(l.length * 0.2)] ?? 0;
    const parts = { gbuffer: /^gbuffer$/, shadows: /^shadow \d$/, cull: /^(tree cells|trees|tree )/ };
    const res = cfg.map(() => ({ all: [], gbuffer: [], shadows: [], cull: [] }));
    for (let r = 0; r < o.rounds; r++) for (const [k, x] of cfg.entries()) {
      await app.ev('tune', 5e3, (t) => { const T = window.__trees; T.base ??= structuredClone(T.tune); Object.assign(T.tune, structuredClone(T.base), t); }, x);
      const m = await app.ev('measure', 60e3, (s) => window.__wingTools.measure(s, 0.06), o.seconds);
      if (!r && !k && process.env.PASSES) console.log(Object.keys(m.passes).join(', '));
      for (let f = 2; f < m.busy.length; f++) {
        let sum = 0;
        for (const [p, re] of Object.entries(parts)) { const t = Object.entries(m.passes).filter(([n]) => re.test(n)).reduce((q, [, v]) => q + (v[f] ?? 0), 0); res[k][p].push(t); sum += t; }
        res[k].all.push(sum);
      }
    }
    const none = cfg.findIndex((x) => x.name === 'no trees at all');
    // Coarse cascades are not drawn every frame, so shadows count with their mean.
    const mean = (l) => { const q = [...l].sort((x, y) => x - y).slice(0, Math.ceil(l.length * 0.6)); return q.reduce((x, y) => x + y, 0) / (q.length || 1); };
    const val = res.map((r) => ({ gbuffer: low(r.gbuffer), shadows: mean(r.shadows), cull: low(r.cull) }));
    const tot = val.map((v) => v.gbuffer + v.shadows + v.cull);
    console.log(table([['configuration', 'trees ms', 'gbuffer', 'shadows', 'cull', 'frames'], ...cfg.map((x, k) => [x.name, (tot[k] - (none >= 0 ? tot[none] : 0)).toFixed(2), val[k].gbuffer.toFixed(2), val[k].shadows.toFixed(2), val[k].cull.toFixed(2), res[k].all.length])]));
  }
  const code = await app.finish();
  release();
  return code;
});
