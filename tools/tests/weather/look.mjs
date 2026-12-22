// Pictures of the weather: every preset from the views that matter, or frames of a flight through it.
//   node tools/tests/weather/look.mjs --presets flurries,snow --views jungfrau-exit,valley-south
//   node tools/tests/weather/look.mjs --presets snow --fly glacier --at 0.5,1,1.5 --amount 0.8
import path from 'node:path';
import { APP_OPTIONS, openApp } from '../../shot/lib/app.mjs';
import { note, outDir, overallTimeout, parseArgs, run } from '../../shot/lib/common.mjs';
import { contactSheet, resize, writePng } from '../../shot/lib/img.mjs';
import { lockShared } from '../../shot/lib/lock.mjs';
import { flightPoses } from '../../shot/lib/record.mjs';
import { loadViews, viewsByName } from '../../shot/lib/views.mjs';

const o = parseArgs('node tools/tests/weather/look.mjs [options]', {
  presets: { type: 'str', def: 'sunny,broken,flurries,snow,storm,clearing,golden', arg: 'a,b', help: 'weather presets, "auto:3" for a story' },
  views: { type: 'str', def: 'jungfrau-exit,above-clouds,valley-south,landing-meadow', arg: 'a,b', help: 'fixed cameras' },
  fly: { type: 'str', arg: 'name', help: 'camera path from views.json instead of fixed cameras' },
  speed: { type: 'num', arg: 'm/s', help: 'speed on the path' },
  fov: { type: 'num', arg: 'deg', help: 'vertical field of view' },
  at: { type: 'vec', def: [0.8, 1.6, 2.4], arg: 't1,t2', help: 'with --fly: seconds of the pictures' },
  amount: { type: 'num', arg: '0..1', help: 'force how much falls at the camera' },
  set: { type: 'str', arg: 'k=v,k=v', help: 'hold fields of state.weather at a value, for example snowLine=1500' },
  flash: { type: 'vec', arg: 'm,deg', help: 'with fixed cameras: a strike this far away and this many degrees right of the middle' },
  frames: { type: 'num', def: 60, arg: 'n', help: 'frames before a still' },
  crop: { type: 'vec', len: 4, arg: 'x,y,w,h', help: 'also save this part of every picture, enlarged three times' },
  out: { type: 'str', arg: 'dir', help: 'output directory' },
  ...APP_OPTIONS,
  off: { type: 'str', def: 'sim', arg: 'a,b', help: 'modules to switch off' },
});

await run(async () => {
  await lockShared('weather look');
  overallTimeout(o.timeout);
  const dir = outDir(o.out, 'shots');
  const presets = o.presets.split(',');
  const app = await openApp({ ...o, query: `weather=${presets[0]}${o.query ? `&${o.query}` : ''}` });
  note(`ready after ${(app.readyMs / 1000).toFixed(1)} s`);
  const force = (amount) => app.ev('force', 5e3, (a) => { const m = window.__wing.engine.modules.find((x) => x.name === 'weather'); if (m) m.force = a ?? undefined; }, amount ?? null);
  const cells = [];
  const save = async (name) => {
    const img = await app.grab();
    const s = await app.ev('weather', 5e3, () => { const w = window.__wing.state.weather; return { here: w.precipHere, wind: w.windSpeed, cover: w.cloudCover, flash: w.lightning, cloud: window.__wing.state.inCloud }; });
    writePng(path.join(dir, `${name}.png`), img);
    if (o.crop) {
      const [x, y, w, h] = o.crop;
      const part = { w, h, data: new Uint8Array(w * h * 4) };
      for (let j = 0; j < h; j++) part.data.set(img.data.subarray(((y + j) * img.w + x) * 4, ((y + j) * img.w + x + w) * 4), j * w * 4);
      const big = { w: w * 3, h: h * 3, data: new Uint8Array(w * h * 36) };
      for (let j = 0; j < h * 3; j++) for (let i = 0; i < w * 3; i++) big.data.set(part.data.subarray((Math.floor(j / 3) * w + Math.floor(i / 3)) * 4, (Math.floor(j / 3) * w + Math.floor(i / 3)) * 4 + 4), (j * w * 3 + i) * 4);
      writePng(path.join(dir, `${name}-crop.png`), big);
    }
    cells.push({ img: resize(img, 860, Math.round((img.h * 860) / img.w)), label: name, sub: `falls ${s.here.toFixed(3)} wind ${s.wind.toFixed(1)}` });
    console.log(path.join(dir, `${name}.png`));
  };
  await force(o.amount);
  if (o.set) await app.ev('holding fields', 5e3, (list) => {
    for (const [k, v] of list) Object.defineProperty(window.__wing.state.weather, k, { get: () => v, set() {}, enumerable: true, configurable: true });
  }, o.set.split(',').map((x) => [x.split('=')[0], Number(x.split('=')[1])]));
  for (const id of presets) {
    await app.call('setWeather', id, true);
    const tag = id.replace(':', '');
    if (o.fly) {
      const f = { ...loadViews().flights[o.fly], ...(o.speed ? { speed: o.speed } : {}) };
      const last = Math.round(Math.max(...o.at) * 60) + 1;
      const { poses } = flightPoses(f, last, 60);
      await app.apply({ ...poses[0], ...(o.sun ? { sun: o.sun } : {}) });
      await app.settle(o.settle ?? 20);
      await app.step(30);
      let from = 0;
      for (const t of [...o.at].sort((a, b) => a - b)) {
        const to = Math.round(t * 60);
        await app.ev('flying', 60e3, async (list, speed) => {
          for (const p of list) {
            window.__wing.setCamera({ pos: p.pos, yaw: p.yaw, pitch: p.pitch, fovY: p.fov });
            window.__wing.state.camera.cut = false;
            window.__wing.state.airspeed = speed;
            await window.__wing.step(1 / 60, 1);
          }
        }, poses.slice(from, to + 1), f.speed);
        from = to + 1;
        await save(`${tag}-${o.fly}-${t.toFixed(2)}`);
      }
      await app.ev('landing', 5e3, () => { window.__wing.state.airspeed = 0; });
    } else for (const v of viewsByName(o.views)) {
      app.log.where = `${id} ${v.name}`;
      await app.apply({ ...v, fov: o.fov ?? v.fov, ...(o.sun ? { sun: o.sun } : {}) });
      await app.settle(20);
      await app.step(o.frames);
      if (o.flash) await app.ev('strike', 20e3, async (yaw, [range, side = 0]) => {
        const { state, step } = window.__wing, w = state.weather, a = ((yaw + side) * Math.PI) / 180;
        const hold = (k, v) => Object.defineProperty(w, k, { get: () => v, set() {}, enumerable: true, configurable: true });
        hold('lightningPos', [state.camera.pos[0] + Math.sin(a) * range, w.cloudBase, state.camera.pos[2] - Math.cos(a) * range]);
        hold('lightning', 0.8);
        await step(1 / 60, 1);
        hold('lightning', 0);
      }, v.yaw, o.flash);
      await save(`${tag}-${v.name}`);
    }
  }
  if (cells.length > 1) console.log(writePng(path.join(dir, 'sheet.png'), contactSheet(cells)));
  return await app.finish();
});
