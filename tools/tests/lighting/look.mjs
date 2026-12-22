// Several debug views of one camera from a single page load, as one labelled sheet. Much cheaper than one browser per view.
//   node tools/tests/lighting/look.mjs --view valley-south --views final,sun,ambient,ao [--crop x,y,w,h] [--pos x,y,z --yaw a --pitch b]
import path from 'node:path';
import { outDir, parseArgs, run } from '../../shot/lib/common.mjs';
import { contactSheet, writePng } from '../../shot/lib/img.mjs';
import { viewsByName } from '../../shot/lib/views.mjs';
import { APP_OPTIONS, open } from './lib.mjs';

const o = parseArgs('node tools/tests/lighting/look.mjs', {
  ...APP_OPTIONS,
  view: { type: 'str', def: 'landing-meadow', arg: 'name', help: 'camera from views.json' },
  views: { type: 'str', def: 'final,sun,ambient,ao', arg: 'a,b', help: 'debug views, "final" is the finished picture' },
  pos: { type: 'vec', len: 3, arg: 'x,y,z', help: 'own camera instead of --view' }, yaw: { type: 'num', def: 0, arg: 'deg', help: 'with --pos' }, pitch: { type: 'num', def: 0, arg: 'deg', help: 'with --pos' }, fov: { type: 'num', def: 65, arg: 'deg', help: 'with --pos' },
  crop: { type: 'vec', len: 4, arg: 'x,y,w,h', help: 'part of the picture in pixels' },
  frames: { type: 'num', def: 40, arg: 'n', help: 'frames before the first picture' },
  out: { type: 'str', arg: 'dir', help: 'output directory' },
  name: { type: 'str', def: 'look', arg: 'text', help: 'file name' },
});

await run(async () => {
  const dir = outDir(o.out, 'shots');
  const app = await open({ ...o, name: 'lighting look', debug: 'ao', query: o.query ?? 'off=sim&nosound&weather=sunny' });
  const v = o.pos ? { pos: o.pos, yaw: o.yaw, pitch: o.pitch, fov: o.fov } : viewsByName(o.view)[0];
  if (o.sun) v.sun = o.sun;
  await app.apply(v); await app.step(3); await app.apply(v);   // a weather preset may move the sun in its first frame
  await app.settle(25);
  await app.step(o.frames);
  const sun = await app.ev('sun', 5e3, () => [window.__wing.state.sunAzimuth, window.__wing.state.sunElevation].map((a) => Math.round(a * 1800 / Math.PI) / 10));
  console.log(`sun azimuth ${sun[0]}, elevation ${sun[1]}`);
  const shots = [];
  for (const name of o.views.split(',')) {
    await app.ev('view', 5e3, (n) => { globalThis.__lighting.debug = n === 'final' ? '' : n; }, name);
    await app.step(14);
    let img = await app.grab();
    if (o.crop) { const [x, y, w, h] = o.crop, data = new Uint8Array(w * h * 4); for (let j = 0; j < h; j++) data.set(img.data.subarray(((y + j) * img.w + x) * 4, ((y + j) * img.w + x + w) * 4), j * w * 4); img = { w, h, data }; }
    writePng(path.join(dir, `${o.name}-${name}.png`), img);
    shots.push({ img, label: name });
  }
  const file = path.join(dir, `${o.name}-sheet.png`);
  writePng(file, contactSheet(shots));
  console.log(file);
  return app.finish();
});
