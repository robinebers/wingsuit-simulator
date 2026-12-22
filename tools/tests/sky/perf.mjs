// What each part of the sky costs, measured by switching it off. Takes the exclusive GPU slot.
//   node tools/tests/sky/perf.mjs [views] [--parts trace,composite,...] [--frames 80]
import { done, openBench, VIEWS } from './bench.mjs';
const a = process.argv.slice(2);
const opt = (k, d) => { const i = a.indexOf(`--${k}`); return i < 0 ? d : a[i + 1]; };
const views = (a[0] && !a[0].startsWith('--') ? a[0] : 'valley,exit,inside').split(',');
const parts = opt('parts', 'trace,composite,velocity,air,shadow,skyview,shape+light+env+mips+occupy+gapX+gapY+gapZ,mirror,dirs+sum+camera').split(',');
const n = Number(opt('frames', 80));
VIEWS.inside ??= { pos: [-660, 2620, 1600], yaw: 300, pitch: -12, fovY: 72 };
const b = await openBench({ exclusive: true, query: opt('query', '') });
try {
  const measure = (skip) => b.ev(async (skip, n) => {
    const s = window.__sky.sky.skip; s.clear(); skip.forEach((x) => s.add(x));
    const d = window.__sky.device;
    for (let i = 0; i < 6; i++) window.__sky.tick(1 / 60);
    await d.queue.onSubmittedWorkDone();
    const t = performance.now();
    for (let i = 0; i < n; i++) { window.__sky.tick(1 / 60); if (i % 8 === 7) await d.queue.onSubmittedWorkDone(); }
    await d.queue.onSubmittedWorkDone();
    return (performance.now() - t) / n;
  }, skip, n);
  const every = parts.flatMap((p) => p.split('+'));
  // Bring the GPU to its working clock first.
  await b.view(views[0], { frames: 260, sun: [128, 36] });
  for (const v of views) {
    await b.view(v, { frames: 60, sun: [128, 36], ...(opt('time') ? { time: Number(opt('time')) } : {}) });
    const all = Math.min(await measure([]), await measure([]));
    const none = Math.min(await measure(every), await measure(every));
    // The engine's own timestamps, smoothed over the last frames with everything on.
    await measure([]);
    const gpu = (await b.stats()).passes;
    const out = [];
    for (const p of parts) out.push([p.split('+')[0], all - Math.min(await measure(p.split('+')), await measure(p.split('+')))]);
    console.log(`${v.padEnd(10)} sky ${(all - none).toFixed(2)} ms   ` + out.map(([p, t]) => `${p} ${t.toFixed(2)}`).join('  '));
    console.log(`${''.padEnd(10)} timestamps: ` + Object.entries(gpu).map(([k, x]) => `${k} ${x.toFixed(2)}`).join('  '));
  }
} finally { await b.close(); }
done(b.errors.length ? 1 : 0);
