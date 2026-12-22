// What do the lighting passes and the shadow maps really cost? One page, one settled view: configurations are switched live and
// interleaved over several rounds, and the medians are compared. Single GPU timestamps mislead because passes overlap, and an
// idle GPU clocks down: every configuration carries the same ballast, and a measured pass runs 32 extra times.
//   node tools/tests/lighting/cost.mjs [--view landing-meadow] [--rounds 7]
import { parseArgs, run, table } from '../../shot/lib/common.mjs';
import { viewsByName } from '../../shot/lib/views.mjs';
import { APP_OPTIONS, open } from './lib.mjs';

const o = parseArgs('node tools/tests/lighting/cost.mjs', {
  ...APP_OPTIONS,
  dpr: { ...APP_OPTIONS.dpr, def: 2 }, scale: { ...APP_OPTIONS.scale, def: 0.5 },
  view: { type: 'str', def: 'landing-meadow', arg: 'a,b', help: 'views' },
  parts: { type: 'str', arg: 'a,b', help: 'measure only these: resolve, ao, bounce, shadow' },
  rounds: { type: 'num', def: 5, arg: 'n', help: 'how often each configuration is measured' },
});
const BASE = { ao: 1, resolve: 16, bounce: 1, cascades: 'auto' };
/** name, configuration, what the difference to the base is divided by. */
const ALL = [['resolve', { resolve: 48 }, 32], ['ao', { ao: 33 }, 32], ['bounce', { bounce: 33 }, 32], ['shadow maps as shipped', { cascades: 'off' }, -1], ['shadow maps, all four every frame minus shipped', { cascades: 'all' }, 1]];
const CASES = [['base', {}, 1], ...ALL.filter(([n]) => !o.parts || o.parts.split(',').some((k) => n.startsWith(k)))];
const median = (l) => [...l].sort((a, b) => a - b)[l.length >> 1];

await run(async () => {
  const app = await open({ ...o, name: 'lighting cost', exclusive: true, query: o.query ?? 'off=sim&nosound&weather=sunny' });
  for (const v of viewsByName(o.view)) {
    await app.apply(v);
    await app.settle(20);
    await app.step(120);
    const t = await app.ev('measuring', 60e3, async (cases, base, rounds) => {
      const w = window.__wing, q = w.engine.device.queue, out = cases.map(() => []);
      for (let r = 0; r < rounds; r++) for (let c = 0; c < cases.length; c++) {
        Object.assign(globalThis.__lighting, base, cases[c][1]);
        await w.step(1 / 60, 4);
        const t0 = performance.now();
        await w.step(1 / 60, 16);
        out[c].push((performance.now() - t0) / 16);
      }
      Object.assign(globalThis.__lighting, base);
      return out;
    }, CASES, BASE, o.rounds);
    const m = t.map(median), spread = median(t[0].map((x) => Math.abs(x - m[0])));
    console.log(`\n${v.name}: loaded frame ${m[0].toFixed(1)} ms, spread ${spread.toFixed(2)} ms`);
    console.log(table([['part', 'ms per frame'], ...CASES.slice(1).map(([n, , k], i) => [n, ((m[i + 1] - m[0]) / k).toFixed(2)])]));
  }
  return app.finish();
});
