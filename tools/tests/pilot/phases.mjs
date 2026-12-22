// When does each phase of a scripted flight begin? node tools/tests/pilot/phases.mjs --auto expert [--until 240]
import { APP_OPTIONS, openApp } from '../../shot/lib/app.mjs';
import { overallTimeout, parseArgs, run } from '../../shot/lib/common.mjs';
import { lockShared } from '../../shot/lib/lock.mjs';
const o = parseArgs('\nnode tools/tests/pilot/phases.mjs [options]\n', { until: { type: 'num', def: 240, arg: 's', help: 'seconds to fly' }, ...APP_OPTIONS });
await run(async () => {
  if (!o['no-lock']) await lockShared('pilot phases');
  overallTimeout(o.timeout);
  o.only = 'pilot'; o.size = [160, 100];
  const app = await openApp(o, {});
  await app.call('playAutopilot', o.auto); await app.call('freeze', true);
  let last = '';
  for (let t = 0; t < o.until; t += 2) {
    const s = await app.ev('step', 60e3, async () => { const w = window.__wing; await w.step(1 / 30, 60); const s = w.state; return { p: s.phase, t: s.phaseTime, c: s.canopy, a: s.agl, v: s.airspeed }; });
    if (s.p !== last) { console.log(`${(t + 2 - s.t).toFixed(1)} s  ${s.p}  canopy ${s.c.toFixed(2)}  agl ${s.a.toFixed(0)} m  ${(s.v * 3.6).toFixed(0)} km/h`); last = s.p; }
    if (s.p === 'landed' && s.t > 6) break;
  }
  return app.finish();
});
