// Cost of the terrain in fast flight: glides along the view axis and reports meshing and drawing per frame.
//   node tools/tests/terrain/flight.mjs --view west-wall-15m --speed 60
import fs from 'node:fs';
import path from 'node:path';
import { APP_OPTIONS, openApp } from '../../shot/lib/app.mjs';
import { TOOLS, parseArgs, run } from '../../shot/lib/common.mjs';
import { lockExclusive } from '../../shot/lib/lock.mjs';

const o = parseArgs('node tools/tests/terrain/flight.mjs --view a,b --speed 60', { view: { type: 'str', def: 'west-wall-15m,valley-flight', help: 'views' }, speed: { type: 'num', def: 60, help: 'm/s' }, yawto: { type: 'num', help: 'fly in this direction instead of the view axis' }, frames: { type: 'num', def: 150, help: 'frames at 60 Hz' }, ...APP_OPTIONS });
await run(async () => {
  await lockExclusive('terrain flight');
  const views = JSON.parse(fs.readFileSync(path.join(TOOLS, 'views.json'), 'utf8')).views;
  const app = await openApp({ ...o, page: '/tools/tests/terrain/index.html' });
  for (const name of o.view.split(',')) {
    await app.apply({ fov: 65, ...views[name] });
    await app.settle(20);
    const r = await app.ev('flight', 60e3, async (speed, frames, yawto) => {
      const w = window.__wing, t = window.__terrain;
      w.freeze(true);
      w.setGlide(speed, yawto);
      const jobs = [], reach = [], missing = [], cpu = [], calls = [], gb = [], me = [];
      for (let i = 0; i < frames; i++) {
        const a = performance.now();
        w.tick(1 / 60);
        cpu.push(performance.now() - a);
        jobs.push(t.started); calls.push(t.calls); reach.push(t.reach); missing.push(t.missing);
        await w.engine.device.queue.onSubmittedWorkDone();
        await new Promise((r) => { const c = new MessageChannel(); c.port1.onmessage = r; c.port2.postMessage(0); });
        if (i === 40) w.engine.profiler.ms['terrain mesh'] = 0; // forget the camera cut
        if (i > 60) { gb.push(w.engine.profiler.ms.gbuffer); me.push(w.engine.profiler.ms['terrain mesh'] ?? 0); }
      }
      w.setGlide(0);
      const mean = (a) => a.reduce((x, y) => x + y, 0) / a.length, top = (a) => Math.max(...a), mid = (a) => [...a].sort((x, y) => x - y)[a.length >> 1];
      return { reachMin: Math.min(...reach.slice(5)).toFixed(3), framesShort: reach.slice(5).filter((x) => x < 0.98).length, missingMax: top(missing.slice(5)), jobsMean: mean(jobs).toFixed(1), jobsMax: top(jobs), meshMs: mean(me).toFixed(3), gbufferMs: mean(gb).toFixed(3), cpuMedian: mid(cpu).toFixed(2), cpuMax: top(cpu).toFixed(2), calls: mean(calls).toFixed(0), triangles: t.triangles, largest: t.largest };
    }, o.speed, o.frames, o.yawto ?? null);
    console.log(name.padEnd(16), JSON.stringify(r));
  }
  return app.finish();
});
