// Several pictures from cameras given by height above the ground, in the game or on the test page, with one page load.
//   node tools/tests/ground/look.mjs --at "meadow:-2531,1726,1.7,8,-8,65;scree:-300,2250,3,300,-20" --out DIR
//   --test --query "site=..." uses the test page. --off ground shows the place without the ground cover.
import path from 'node:path';
import { APP_OPTIONS, openApp } from '../../shot/lib/app.mjs';
import { outDir, overallTimeout, parseArgs, run } from '../../shot/lib/common.mjs';
import { writePng } from '../../shot/lib/img.mjs';
import { lockShared } from '../../shot/lib/lock.mjs';

const o = parseArgs('node tools/tests/ground/look.mjs --at ...', {
  at: { type: 'str', arg: 'list', help: 'name:x,z,height above ground,yaw,pitch[,fov]; ...' }, out: { type: 'str', arg: 'dir', help: 'output directory' },
  frames: { type: 'num', def: 170, arg: 'n', help: 'frames before each picture, the terrain streams its finest chunks' }, test: { type: 'bool', def: false, help: 'test page instead of the game' },
  weather: { type: 'str', arg: 'id', help: 'weather preset' }, count: { type: 'bool', def: false, help: 'print instance counts' }, ...APP_OPTIONS,
});
await run(async () => {
  await lockShared('ground look');
  overallTimeout(o.timeout);
  const app = await openApp({ ...o, page: o.test ? '/tools/tests/ground/index.html' : undefined });
  const dir = outDir(o.out, 'shots');
  if (o.weather) await app.call('setWeather', o.weather, true);
  for (const item of o.at.split(';')) {
    const [name, list] = item.split(':');
    const [x, z, agl, yaw, pitch, fov = 65] = list.split(',').map(Number);
    await app.ev(name, 20e3, (x, z, agl, yaw, pitch, fov) => {
      const w = window.__wing, y = w.engine.world.heightAt(x, z) + agl;
      w.freeze(true);
      w.setCamera({ pos: [x, y, z], yaw, pitch, fovY: fov });
    }, x, z, agl, yaw, pitch, fov);
    await app.step(o.frames);
    const file = path.join(dir, `${name}.png`);
    writePng(file, await app.grab());
    const n = o.count ? await app.ev('counts', 10e3, () => { const e = window.__wing.engine; return e.modules.find((m) => m.name === 'ground')?.count?.(e); }) : '';
    console.log(file, n ? JSON.stringify(n) : '');
  }
  return app.finish();
});
