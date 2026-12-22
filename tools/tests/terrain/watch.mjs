// First frames after opening a view with every counter, for finding out why something hangs.   node tools/tests/terrain/watch.mjs --view a --frames 12
import fs from 'node:fs';
import path from 'node:path';
import { APP_OPTIONS, openApp } from '../../shot/lib/app.mjs';
import { TOOLS, parseArgs, run } from '../../shot/lib/common.mjs';
import { lockShared } from '../../shot/lib/lock.mjs';

const o = parseArgs('node tools/tests/terrain/watch.mjs --view a', { view: { type: 'str', def: 'rock-30m', help: 'view' }, frames: { type: 'num', def: 12, help: 'frames' }, ...APP_OPTIONS });
await run(async () => {
  await lockShared('terrain watch');
  const views = JSON.parse(fs.readFileSync(path.join(TOOLS, 'views.json'), 'utf8')).views;
  const app = await openApp({ ...o, page: '/tools/tests/terrain/index.html' });
  console.log(`ready ${app.readyMs} ms`);
  const v = views[o.view];
  for (let i = 0; i < o.frames; i++) {
    const r = await app.ev('frame', 20e3, async (v, i) => {
      const w = window.__wing, t = window.__terrain;
      w.freeze(true);
      if (i === 0) w.setCamera({ pos: v.pos, yaw: v.yaw, pitch: v.pitch, fovY: v.fov ?? 65 });
      const a = performance.now();
      w.tick(1 / 60);
      const cpu = performance.now() - a;
      await w.engine.device.queue.onSubmittedWorkDone();
      const ms = performance.now() - a;
      await new Promise((r) => setTimeout(r, 0));
      return { cpu: +cpu.toFixed(1), ms: +ms.toFixed(1), wanted: t.wanted, missing: t.missing, busy: t.busy, chunks: t.chunks, vMB: +(t.vertexMB ?? 0).toFixed(1), iMB: +(t.indexMB ?? 0).toFixed(1), largest: t.largest };
    }, v, i);
    console.log(i, JSON.stringify(r));
  }
  return app.finish();
});
