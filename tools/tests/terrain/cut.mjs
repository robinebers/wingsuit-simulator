// How good is the picture right after a camera cut? Jumps between distant cameras and reports, frame by frame and without giving the
// page time to breathe, how much of the final detail is there and what the frame costs.
//   node tools/tests/terrain/cut.mjs
import fs from 'node:fs';
import path from 'node:path';
import { APP_OPTIONS, openApp } from '../../shot/lib/app.mjs';
import { TOOLS, parseArgs, run } from '../../shot/lib/common.mjs';
import { lockShared } from '../../shot/lib/lock.mjs';

const o = parseArgs('node tools/tests/terrain/cut.mjs --view a,b', { view: { type: 'str', def: 'summit-n,west-wall-15m,landing-meadow,glacier-close', help: 'views' }, ...APP_OPTIONS });
await run(async () => {
  await lockShared('terrain cut');
  const views = JSON.parse(fs.readFileSync(path.join(TOOLS, 'views.json'), 'utf8')).views;
  const app = await openApp({ ...o, page: '/tools/tests/terrain/index.html' });
  await app.apply({ fov: 65, ...views['into-sun'] });
  await app.settle(20);
  for (const name of o.view.split(',')) {
    const r = await app.ev('cut', 60e3, async (v) => {
      const w = window.__wing, t = window.__terrain, q = w.engine.device.queue;
      w.freeze(true);
      await q.onSubmittedWorkDone();
      w.setCamera({ pos: v.pos, yaw: v.yaw, pitch: v.pitch, fovY: v.fov ?? 65 });
      const out = [];
      for (let i = 0; i < 12; i++) {
        const a = performance.now();
        w.tick(1 / 60);
        const cpu = performance.now() - a;
        await q.onSubmittedWorkDone();
        out.push({ frame: i + 1, missingInView: t.missing, finest: t.radius.findIndex((x) => x > 0.99 * t.range[t.radius.indexOf(x)]), cpu: +cpu.toFixed(1), total: +(performance.now() - a).toFixed(1) });
      }
      return out;
    }, views[name]);
    console.log(name.padEnd(16), r.map((x) => `${x.missingInView}/${x.cpu}/${x.total}`).join('  '));
  }
  console.log('per frame: chunks missing in view / CPU ms / ms until the GPU is done');
  return app.finish();
});
