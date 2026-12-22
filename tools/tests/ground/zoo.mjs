// Pictures of single plants or rocks in front of the test meadow.
//   node tools/tests/ground/zoo.mjs --query "site=meadow&data=..." --rows "daisy0,daisy1;alpenrose0,alpenrose1,alpenrose2" --out DIR
import path from 'node:path';
import { APP_OPTIONS, openApp } from '../../shot/lib/app.mjs';
import { outDir, overallTimeout, parseArgs, run } from '../../shot/lib/common.mjs';
import { writePng } from '../../shot/lib/img.mjs';
import { lockShared } from '../../shot/lib/lock.mjs';

const o = parseArgs('node tools/tests/ground/zoo.mjs --rows ...', {
  rows: { type: 'str', arg: 'a0,b1;c0', help: 'one picture per row' }, gap: { type: 'num', def: 0.3, arg: 'm', help: 'spacing' },
  dist: { type: 'num', def: 0.9, arg: 'm', help: 'distance' }, high: { type: 'num', def: 0.4, arg: 'm', help: 'camera height' },
  fov: { type: 'num', def: 40, arg: 'deg', help: 'field of view' }, yaw: { type: 'num', def: 0.4, arg: 'rad', help: 'turn of the plants' },
  out: { type: 'str', arg: 'dir', help: 'output' }, kind: { type: 'str', def: 'showcase', arg: 'fn', help: 'showcase or rocks' }, ...APP_OPTIONS,
});
await run(async () => {
  await lockShared('ground zoo');
  overallTimeout(o.timeout);
  const app = await openApp({ ...o, page: '/tools/tests/ground/index.html' });
  const dir = outDir(o.out, 'shots');
  for (const [i, row] of o.rows.split(';').entries()) {
    await app.ev('zoo', 20e3, async (names, gap, dist, high, fov, yaw, kind) => {
      const w = window.__wing;
      w.setCamera({ pos: [-2531, 0, 1726], agl: high, yaw: 0, pitch: (-Math.atan2(high * 0.62, dist) * 180) / Math.PI, fovY: fov });
      w.engine.modules.find((m) => m.name === 'ground').parts().grass.hidden = true;
      w[kind](names, gap, dist, high, yaw);
      await w.step(1 / 60, 40);
    }, row.split(','), o.gap, o.dist, o.high, o.fov, o.yaw, o.kind);
    const file = path.join(dir, `zoo${i}.png`);
    writePng(file, await app.grab());
    console.log(file);
  }
  return app.finish();
});
