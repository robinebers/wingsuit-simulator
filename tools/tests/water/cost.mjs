// GPU milliseconds of every part of water: each one is switched off in turn, interleaved with everything on.
//   node tools/tests/water/cost.mjs [--views valley,mid] [--rounds 3] [--query "weather=sunny"]
import { APP_OPTIONS, gpuSession } from '../../shot/lib/app.mjs';
import { note, overallTimeout, parseArgs, run, table } from '../../shot/lib/common.mjs';
import { withGpuSlot } from '../../shot/lib/lock.mjs';
import { loadViews } from '../../shot/lib/views.mjs';
import { VIEWS } from './views.mjs';
const PARTS = ['body', 'comets', 'mist', 'drops', 'ground', 'plumes', 'air'];
const o = parseArgs('node tools/tests/water/cost.mjs', {
  views: { type: 'str', def: 'valley,near20,river2m,summit', help: 'view names' }, rounds: { type: 'num', def: 3, help: 'repetitions' }, game: { type: 'bool', def: false, help: 'the whole game instead of the test page' }, ...APP_OPTIONS,
});
await run(async () => {
  overallTimeout(o.timeout);
  if (!o.game) o.page ??= '/tools/tests/water/view.html';
  const rows = [['view', 'frame', 'water', ...PARTS, 'spread']];
  const { app, error } = await withGpuSlot('water cost', () => gpuSession(o, { uncapped: true }, async (app) => {
  for (const name of o.views.split(',')) {
    await app.apply(VIEWS[name] ?? loadViews().views[name]);
    await app.settle(15);
    await app.step(20);
    const sum = {}, base = [];
    const measure = (off) => app.ev('measure', 60e3, async (part) => {
      const w = window.__wing, eng = w.engine, water = eng.modules.find((m) => m.name === 'water');
      water.parts.off.clear();
      for (const p of part ?? []) water.parts.off.add(p);
      await w.step(1 / 60, 6);
      eng.profiler.gpuMs = 0;                                       // start the average anew
      await w.step(1 / 60, 28);
      return eng.profiler.gpuMs;
    }, off);
    for (let r = 0; r < o.rounds; r++) {
      base.push(await measure(null));
      for (const p of [...PARTS, 'everything']) (sum[p] ??= []).push(await measure(p === 'everything' ? PARTS : [p]));
    }
    const mid = (a) => [...a].sort((x, y) => x - y)[Math.floor(a.length / 2)];
    const all = mid(base);
    rows.push([name, all.toFixed(2), (all - mid(sum.everything)).toFixed(3), ...PARTS.map((p) => (all - mid(sum[p])).toFixed(3)), (Math.max(...base) - Math.min(...base)).toFixed(3)]);
  }
  }), { exclusive: true });
  const code = app.report();
  if (error) throw error;
  console.log(table(rows));
  note('GPU ms. "frame" is the whole picture, the other columns are how much faster it gets without that part. Differences below "spread" are noise.');
  return code;
});
