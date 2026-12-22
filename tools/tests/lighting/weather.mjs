// The same scene under different weather, and with a lightning flash held still. One picture per case.
//   node tools/tests/lighting/weather.mjs [--view landing-meadow] [--cases sunny,storm,flash] [--debug clay] [--out dir]
import path from 'node:path';
import { outDir, parseArgs, run } from '../../shot/lib/common.mjs';
import { writePng } from '../../shot/lib/img.mjs';
import { viewsByName } from '../../shot/lib/views.mjs';
import { APP_OPTIONS, open } from './lib.mjs';

const o = parseArgs('node tools/tests/lighting/weather.mjs', {
  ...APP_OPTIONS,
  view: { type: 'str', def: 'landing-meadow', arg: 'name', help: 'one view from views.json' },
  cases: { type: 'str', def: 'sunny,storm,flash', arg: 'a,b', help: 'weather presets; "flash" is the storm with lightning over the valley' },
  strike: { type: 'vec', len: 3, def: [-1500, 1900, -1200], arg: 'x,y,z', help: 'where the lightning is' },
  out: { type: 'str', arg: 'dir', help: 'output directory' },
});

await run(async () => {
  const dir = outDir(o.out, 'shots');
  const app = await open({ ...o, name: 'lighting weather', query: o.query ?? 'only=terrain,lighting,sky,post&off=sim&nosound&lighttest' });
  for (const c of o.cases.split(',')) {
    await app.ev('weather', 10e3, (id) => window.__wing.setWeather(id, true), c === 'flash' ? 'storm' : c);
    await app.apply(viewsByName(o.view)[0]);
    await app.settle(20);
    // Several rounds of bounce light at once, instead of waiting for them.
    await app.step(60);
    if (c === 'flash') {
      await app.ev('flash', 5e3, (p) => { const w = window.__wing.state.weather; for (const [k, v] of [['lightning', 1], ['lightningPos', p]]) Object.defineProperty(w, k, { get: () => v, set() {}, configurable: true }); }, o.strike);
      await app.step(12);
    }
    const file = path.join(dir, `${o.view}-${c}${o.debug ? '-' + o.debug : ''}.png`);
    writePng(file, await app.grab());
    console.log(file);
  }
  return app.finish();
});
