// A whole run through one of the 'auto' stories as a contact sheet: a camera flies the usual line from the ledge to the meadow
// while the weather develops. Renders only the frames before each picture, the time in between is simulated without drawing.
//   node tools/tests/weather/story.mjs --seed 0
import path from 'node:path';
import { APP_OPTIONS, openApp } from '../../shot/lib/app.mjs';
import { outDir, overallTimeout, parseArgs, run } from '../../shot/lib/common.mjs';
import { contactSheet, resize, writePng } from '../../shot/lib/img.mjs';
import { lockShared } from '../../shot/lib/lock.mjs';

const o = parseArgs('node tools/tests/weather/story.mjs --seed 0', {
  seed: { type: 'num', def: 0, arg: 'n', help: 'story' },
  from: { type: 'num', def: 0, arg: 's', help: 'first picture' },
  every: { type: 'num', def: 20, arg: 's', help: 'seconds between pictures' },
  until: { type: 'num', def: 230, arg: 's', help: 'length of the flight' },
  out: { type: 'str', arg: 'dir', help: 'output directory' },
  ...APP_OPTIONS, off: { ...APP_OPTIONS.off, def: 'sim' }, size: { ...APP_OPTIONS.size, def: [1152, 745] },
});
/** Second, position, heading and pitch. Ledge, glacier, through the deck, down the valley and back up it to the meadow. */
const LINE = [[0, 2274, 4083, 2576, 320, -14], [12, 1900, 3800, 2250, 318, -26], [45, 300, 3050, 1500, 312, -22], [75, -1100, 2350, 700, 300, -20], [100, -2050, 1750, 300, 352, -12], [130, -2150, 1350, -900, 2, -8], [160, -2100, 1180, -1900, 330, -6], [185, -2350, 1080, -1200, 190, -8], [215, -2480, 960, 900, 188, -6], [230, -2531, 893.5, 1726, 8, 6]];
const pose = (t) => {
  let i = 0;
  while (i < LINE.length - 2 && t > LINE[i + 1][0]) i++;
  const [a, b] = [LINE[i], LINE[i + 1]], k = Math.min(1, Math.max(0, (t - a[0]) / (b[0] - a[0])));
  const m = (j) => a[j] + (b[j] - a[j]) * k, turn = ((b[4] - a[4] + 540) % 360) - 180;
  return { pos: [m(1), m(2), m(3)], yaw: a[4] + turn * k, pitch: m(5), fov: 78 };
};

await run(async () => {
  await lockShared('weather story');
  overallTimeout(o.timeout);
  const dir = outDir(o.out, 'shots'), cells = [];
  const app = await openApp({ ...o, query: `weather=auto:${o.seed}` });
  await app.apply({ ...pose(0), phase: 'title' });
  await app.settle(20);
  let t = 0;
  for (let at = o.from; at <= o.until; at += o.every) {
    const lead = 0.5;
    // Skip ahead without drawing, then fly the last half second for streaks and temporal effects.
    const path_ = Array.from({ length: Math.round(lead * 60) }, (_, i) => pose(at - lead + (i + 1) / 60));
    const info = await app.ev(`flying to ${at} s`, 60e3, async (from, to, list) => {
      const { state, engine, setCamera, step, setPhase } = window.__wing;
      if (to > 0 && state.phase === 'title') setPhase('exit');
      const render = engine.render;
      engine.render = () => {};
      const n = Math.max(0, Math.round((to - list.length / 60 - from) * 20));
      setCamera({ pos: list[0].pos, yaw: list[0].yaw, pitch: list[0].pitch, fovY: list[0].fov });
      await step(1 / 20, n);
      engine.render = render;
      state.camera.cut = true;
      for (const p of list) {
        const cut = p === list[0];
        setCamera({ pos: p.pos, yaw: p.yaw, pitch: p.pitch, fovY: p.fov });
        state.camera.cut = cut;
        state.airspeed = to > 5 && to < 220 ? 48 : 0;
        await step(1 / 60, 1);
      }
      const w = state.weather;
      return `${w.preset}  falls ${w.precipHere.toFixed(2)}  cover ${w.cloudCover.toFixed(2)}  snow ${w.freshSnow.toFixed(2)} wet ${w.wetness.toFixed(2)}`;
    }, t, at, path_);
    t = at;
    const img = await app.grab();
    writePng(path.join(dir, `auto${o.seed}-${String(at).padStart(3, '0')}.png`), img);
    cells.push({ img: resize(img, 640, Math.round((img.h * 640) / img.w)), label: `${at} s`, sub: info });
  }
  console.log(writePng(path.join(dir, `auto${o.seed}.png`), contactSheet(cells, { title: `auto:${o.seed}` })));
  return app.finish();
});
