// How long the terrain takes to mesh everything around a camera, and what it holds then.
//   node tools/tests/terrain/settle.mjs [view,view]        names from tools/shot/views.json
import fs from 'node:fs';
import path from 'node:path';
import { APP_OPTIONS, openApp } from '../../shot/lib/app.mjs';
import { TOOLS, parseArgs, run } from '../../shot/lib/common.mjs';
import { lockShared } from '../../shot/lib/lock.mjs';

const o = parseArgs('node tools/tests/terrain/settle.mjs --view a,b', { view: { type: 'str', def: 'west-wall-15m,summit-n', help: 'views' }, ...APP_OPTIONS });
await run(async () => {
  await lockShared('terrain settle');
  const views = JSON.parse(fs.readFileSync(path.join(TOOLS, 'views.json'), 'utf8')).views;
  const app = await openApp({ ...o, page: '/tools/tests/terrain/index.html' });
  console.log(`ready ${app.readyMs} ms`);
  for (const name of o.view.split(',')) {
    await app.apply({ fov: 65, ...views[name] });
    const r = await app.ev('settle', 60e3, async () => {
      const w = window.__wing, t = window.__terrain, dev = w.engine.device;
      w.freeze(true);
      const t0 = performance.now(), log = [];
      let frames = 0, gpu = 0;
      for (; frames < 400; frames++) {
        const a = performance.now();
        await w.step(1 / 60, 1);
        gpu += performance.now() - a;
        await new Promise((r) => { const c = new MessageChannel(); c.port1.onmessage = r; c.port2.postMessage(0); });
        if (frames % 10 === 0) log.push([frames, Math.round(performance.now() - t0), t.wanted, t.busy, t.chunks]);
        if (frames > 2 && t.wanted === 0 && t.busy === 0) break;
      }
      const settled = performance.now() - t0;
      // Steady cost. The camera moves a little so that nothing can be cached.
      w.setGlide(20);
      for (let i = 0; i < 90; i++) { await w.step(1 / 60, 1); await new Promise((r) => { const c = new MessageChannel(); c.port1.onmessage = r; c.port2.postMessage(0); }); }
      const cpu = [];
      for (let i = 0; i < 60; i++) { const a = performance.now(); w.engine.render(w.state); cpu.push(performance.now() - a); if (i % 3 === 2) await dev.queue.onSubmittedWorkDone(); }
      w.setGlide(0);
      const s = w.stats();
      return { ms: Math.round(settled), frames, log, calls: t.calls, gpu: Object.fromEntries(Object.entries(s.passes).map(([k, v]) => [k, +v.toFixed(3)])), cpuMs: +cpu.sort((a, b) => a - b)[30].toFixed(3), chunks: t.chunks, triangles: t.triangles, vertexMB: t.vertexMB, indexMB: t.indexMB, radius: t.radius.map((x) => +x.toFixed(1)) };
    });
    console.log(name, JSON.stringify({ ...r, log: undefined }), '\n  [frame, ms, wanted, busy, drawn]', JSON.stringify(r.log));
  }
  return app.finish();
});
