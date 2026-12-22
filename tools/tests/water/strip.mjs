// Several cameras and moments in one page load, for judging water: stills, film strips and pass times.
//   node tools/tests/water/strip.mjs --out dir [--views a,b] [--times 0.5,0.7,0.9] [--query "weather=sunny"] [--game]
// Views are in views.mjs, any other name comes from tools/shot/views.json; every view gives one row of frames in strip.png and full-size stills <view>_<n>.png.
import path from 'node:path';
import { APP_OPTIONS, gpuSession } from '../../shot/lib/app.mjs';
import { note, outDir, overallTimeout, parseArgs, run } from '../../shot/lib/common.mjs';
import { contactSheet, fromCanvas, writePng } from '../../shot/lib/img.mjs';
import { loadViews } from '../../shot/lib/views.mjs';
import { VIEWS } from './views.mjs';

const o = parseArgs('node tools/tests/water/strip.mjs [options]', {
  views: { type: 'str', def: 'mid', arg: 'a,b', help: Object.keys(VIEWS).join(', ') },
  times: { type: 'vec', def: [0.8], arg: 't1,t2', help: 'seconds after the view was set' },
  game: { type: 'bool', def: false, help: 'the real game instead of the test page' },
  thumb: { type: 'num', def: 560, arg: 'px', help: 'width of a frame in strip.png' },
  out: { type: 'str', arg: 'dir', help: 'output directory' },
  crop: { type: 'vec', len: 4, arg: 'x,y,w,h', help: 'save this part of every still, pixel for pixel' },
  ...APP_OPTIONS,
});
const cut = (img, [x, y, w, h]) => {
  const data = Buffer.alloc(w * h * 4);
  for (let r = 0; r < h; r++) img.data.copy(data, r * w * 4, ((y + r) * img.w + x) * 4, ((y + r) * img.w + x + w) * 4);
  return { w, h, data };
};
await run(async () => {
  overallTimeout(o.timeout);
  if (!o.game) o.page ??= '/tools/tests/water/view.html';
  const dir = outDir(o.out, 'shots');
  const { app, result, error } = await gpuSession(o, {}, async (app) => {
    const frames = [], times = [];
    for (const name of o.views === 'all' ? Object.keys(VIEWS) : o.views.split(',')) {
      const v = VIEWS[name] ?? loadViews().views[name];
      if (!v) { note(`no view ${name}`); continue; }
      app.log.where = name;
      await app.apply({ ...v, ...(o.sun ? { sun: o.sun } : {}) });
      await app.settle(20);
      let t = 0;
      for (const [i, at] of o.times.entries()) {
        const n = Math.max(1, Math.round((at - t) * 60));
        if (v.vel) for (let k = 0; k < n; k++) {
          const s = t + (k + 1) / 60;
          await app.ev('move', 5e3, (p) => { window.__wing.setCamera(p); window.__wing.state.camera.cut = false; }, { pos: v.pos.map((c, d) => c + v.vel[d] * s), yaw: v.yaw, pitch: v.pitch, fovY: v.fov });
          await app.step(1);
        } else await app.step(n);
        t = at;
        frames.push({ name, i, at, raw: await app.grab(true) });
      }
      const p = (await app.stats())?.passes ?? {};
      times.push(`${name}: ` + Object.entries(p).filter(([k]) => /water|transparent|gbuffer/.test(k)).map(([k, x]) => `${k} ${x.toFixed(2)}`).join('  '));
    }
    return { frames, times };
  });
  const code = app.report();
  if (error) throw error;
  for (const t of result.times) note(t);
  const cells = result.frames.map(({ name, i, at, raw }) => {
    let img = fromCanvas(raw);
    if (o.crop) img = cut(img, o.crop);
    writePng(path.join(dir, `${name}_${i}.png`), img);
    return { img, label: name, sub: `t ${at.toFixed(2)} s` };
  });
  writePng(path.join(dir, 'strip.png'), contactSheet(cells, { cols: o.times.length > 1 ? o.times.length : undefined, width: o.thumb }));
  console.log(path.join(dir, 'strip.png'));
  return code;
});
