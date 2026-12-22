// How hard the view rays work: mean and worst number of steps per ray. node steps.mjs [views]
import { done, openBench, VIEWS } from './bench.mjs';
const views = (process.argv[2] ?? 'valley,exit,above,floor,inside').split(',');
VIEWS.inside ??= { pos: [-660, 2620, 1600], yaw: 300, pitch: -12, fovY: 72 };
const b = await openBench({ query: 'def=COUNT_STEPS' });
try {
  for (const v of views) {
    await b.view(v, { frames: 40, sun: [128, 36] });
    const r = await b.ev(async () => {
      const { data } = await __sky.read(__sky.sky.debug.traceColor);
      const n = data.length / 4; let s = 0, d = 0, l = 0, full = 0, hit = 0; const all = [];
      for (let i = 0; i < n; i++) { s += data[i * 4]; d += data[i * 4 + 1]; l += data[i * 4 + 2]; if (data[i * 4] >= 95.5) full++; if (data[i * 4 + 3] < 0.99) hit++; all.push(data[i * 4]); }
      all.sort((a, b) => a - b);
      return { mean: s / n, dense: d / n, leaps: l / n, p50: all[n >> 1], p90: all[Math.floor(n * 0.9)], p99: all[Math.floor(n * 0.99)], over95: (100 * full) / n, cloudy: (100 * hit) / n };
    });
    console.log(v.padEnd(10), Object.entries(r).map(([k, x]) => `${k} ${x.toFixed(1)}`).join('  '));
  }
} finally { await b.close(); }
done(b.errors.length ? 1 : 0);
