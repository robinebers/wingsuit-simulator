// What the weather costs on the GPU, at the budget's resolution. One browser, a few seconds per case.
//   node tools/tests/weather/cost.mjs
import { APP_OPTIONS, openApp } from '../../shot/lib/app.mjs';
import { note, overallTimeout, parseArgs, run, table } from '../../shot/lib/common.mjs';
import { lockExclusive } from '../../shot/lib/lock.mjs';
import { flightPoses } from '../../shot/lib/record.mjs';
import { loadViews, viewsByName } from '../../shot/lib/views.mjs';

const o = parseArgs('node tools/tests/weather/cost.mjs', {
  ...APP_OPTIONS, dpr: { ...APP_OPTIONS.dpr, def: 2 }, scale: { ...APP_OPTIONS.scale, def: 0.5 }, off: { ...APP_OPTIONS.off, def: 'sim' },
  seconds: { type: 'num', def: 1, arg: 's', help: 'measuring time per case' },
  cases: { type: 'str', def: '', arg: 'text', help: 'only cases whose name contains this' },
});
const DRY = { freshSnow: 0, wetness: 0 }, FULL = { freshSnow: 1, wetness: 1 };
/** name, view or flight, amount that falls, held fields. The rest of the weather is the same everywhere, so only that differs. */
const CASES = [
  // Dry and covered take turns, because the clock of the GPU wanders.
  ...[1, 2, 3].flatMap((i) => [[`valley dry ${i}`, 'valley-south', 0, DRY], [`valley snow and wet ${i}`, 'valley-south', 0, { ...FULL, snowLine: 1500, freezingLevel: 1700 }]]),
  ...[1, 2].flatMap((i) => [[`meadow dry ${i}`, 'landing-meadow', 0, DRY], [`meadow in the rain ${i}`, 'landing-meadow', 0, { ...FULL, snowLine: 1500, freezingLevel: 1700 }]]),
  ['ledge, nothing falls', 'jungfrau-exit', 0, FULL], ['ledge, flurries', 'jungfrau-exit', 0.05, FULL], ['ledge, squall', 'jungfrau-exit', 0.9, FULL],
  ['60 m/s, nothing falls', '>glacier', 0, FULL], ['60 m/s, flurries', '>glacier', 0.05, FULL], ['60 m/s, squall', '>glacier', 0.9, FULL],
];
const median = (l) => { const s = [...(l ?? [0])].sort((a, b) => a - b); return s[Math.floor(s.length / 2)] ?? 0; };

await run(async () => {
  await lockExclusive('weather cost');
  overallTimeout(o.timeout);
  const app = await openApp({ ...o, query: 'weather=snow' }, { tap: false, pace: true });
  const rows = [['case', 'surfaces (lighting)', 'fall move', 'transparent', 'all passes', 'CPU']];
  let last = {};
  for (const [name, where, amount, hold] of CASES.filter((c) => o.cases.split('|').some((t) => c[0].includes(t)))) {
    await app.ev('case', 5e3, (a, list) => {
      window.__wing.engine.modules.find((m) => m.name === 'weather').force = a;
      for (const [k, v] of Object.entries(list)) Object.defineProperty(window.__wing.state.weather, k, { get: () => v, set() {}, enumerable: true, configurable: true });
    }, amount, hold);
    let poses = null;
    if (where[0] === '>') {
      const f = { ...loadViews().flights[where.slice(1)], speed: 60 };
      poses = flightPoses(f, Math.ceil((o.seconds + 1) * 60), 60).poses;
      await app.apply({ ...poses[0] });
    } else await app.apply(viewsByName(where)[0]);
    await app.settle(15);
    await app.ev('speed', 5e3, (v) => { window.__wing.state.airspeed = v; }, poses ? 60 : 0);
    await app.call('freeze', false);
    const m = await app.ev(name, 60e3, (s, p) => window.__wingTools.measure(s, 0.5, p), o.seconds, poses);
    const pass = (re) => Object.entries(m.passes).filter(([k]) => re.test(k)).reduce((s, [, v]) => s + median(v), 0);
    const now = { light: pass(/resolve|lighting$/i), move: pass(/^fall move$/), transparent: pass(/^transparent$/) };
    rows.push([name, now.light.toFixed(3), now.move.toFixed(3), now.transparent.toFixed(3), median(m.busy).toFixed(2), median(m.cpu).toFixed(2)]);
    last = m.passes;
  }
  console.log(table(rows));
  note(`passes: ${Object.keys(last).join(', ')}`);
  return app.finish();
});
