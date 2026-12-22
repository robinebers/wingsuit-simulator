// Exposure over a scripted flight: a table every half second and a chart, to see pumping, overshoot and speed.
//   node tools/tests/post/exposure.mjs --auto expert --weather broken --from 0 --to 20
import path from 'node:path';
import { openApp } from '../../shot/lib/app.mjs';
import { outDir, overallTimeout, parseArgs, run, table } from '../../shot/lib/common.mjs';
import { contactSheet, drawText, fillRect, newImage, resize, writePng } from '../../shot/lib/img.mjs';
import { lockShared } from '../../shot/lib/lock.mjs';

const o = parseArgs('node tools/tests/post/exposure.mjs --auto expert [--weather id] [--from s] [--to s] [--strip s]', {
  auto: { type: 'str', def: 'expert', arg: 'line', help: 'scripted flight' },
  weather: { type: 'str', def: 'broken', arg: 'id', help: 'weather preset' },
  from: { type: 'num', def: 0, arg: 's', help: 'start of the chart' },
  to: { type: 'num', def: 20, arg: 's', help: 'end of the chart' },
  strip: { type: 'num', def: 1, arg: 's', help: 'one picture every so many seconds' },
  out: { type: 'str', arg: 'dir', help: 'output directory' },
  size: { type: 'size', def: [960, 620], arg: 'WxH', help: 'picture size' },
  dpr: { type: 'num', def: 1, arg: 'n', help: 'device pixel ratio' },
  scale: { type: 'num', def: 0.7, arg: 'n', help: 'render scale' },
  query: { type: 'str', arg: '"a=1&b=2"', help: 'extra URL parameters' },
  timeout: { type: 'num', def: 170, arg: 's', help: 'give up after this many seconds' },
  'ready-timeout': { type: 'num', def: 90, arg: 's', help: 'how long the app may take to start' },
  warnings: { type: 'bool', def: false, help: 'print console warnings too' },
});
await run(async () => {
  await lockShared('post exposure');
  overallTimeout(o.timeout);
  const dir = outDir(o.out, 'post-exposure');
  const q = new URLSearchParams(o.query ?? '');
  q.set('weather', o.weather);
  const app = await openApp({ ...o, query: q.toString() });
  if (app.auto) await app.auto(o.auto);
  await app.call('freeze', true);
  await app.settle(15);
  await app.step(Math.max(1, Math.round(o.from * 60)));
  const rows = [], shots = [];
  const every = 6;
  for (let f = 0; f <= (o.to - o.from) * 60; f += every) {
    const t = o.from + f / 60;
    const r = await app.ev('exposure', 20e3, async () => { const e = window.__wing.engine, m = e.modules.find((x) => x.name === 'post'), s = window.__wing.state; return { ...(await m.inspect(e)), inCloud: s.inCloud, phase: s.phase, y: s.camera.pos[1] }; });
    rows.push({ t, ...r });
    if (Math.abs(t / o.strip - Math.round(t / o.strip)) < 1e-6) shots.push({ label: `${t.toFixed(1)}s`, img: resize(await app.grab(), 480, 310) });
    await app.step(every);
  }
  const l2 = Math.log2;
  console.log(table([['t', 'exposure', 'goal', 'metered', 'bright', 'inCloud', 'sun', 'height', 'phase'], ...rows.filter((_, i) => i % 5 === 0).map((r) => [r.t.toFixed(1), l2(r.exposure).toFixed(2), r.goal.toFixed(2), r.metered.toFixed(2), r.highlight.toFixed(2), r.inCloud.toFixed(2), r.sunVisible.toFixed(2), r.y.toFixed(0), r.phase])]));
  const step = rows.slice(1).map((r, i) => (l2(r.exposure) - l2(rows[i].exposure)) / (every / 60));
  console.log(`exposure range ${(Math.max(...rows.map((r) => l2(r.exposure))) - Math.min(...rows.map((r) => l2(r.exposure)))).toFixed(2)} stops, fastest opening ${Math.max(...step).toFixed(2)} and closing ${Math.min(...step).toFixed(2)} stops/s, changes of direction ${step.filter((v, i) => i && Math.abs(v) > 0.12 && Math.sign(v) !== Math.sign(step[i - 1]) && Math.abs(step[i - 1]) > 0.02).length}`);
  const W = 1920, H = 300, img = newImage(W, H, [24, 26, 30]), x = (t) => 50 + ((t - o.from) / (o.to - o.from)) * (W - 70), y = (v) => H - 25 - ((v + 7) / 6) * (H - 40);
  for (let v = -7; v <= -1; v++) { fillRect(img, 50, Math.round(y(v)), W - 70, 1, [60, 64, 70]); drawText(img, 8, Math.round(y(v)) - 6, v, { color: [150, 155, 160] }); }
  for (const [k, c, f] of [['goal', [90, 180, 90], (r) => r.goal], ['exposure', [255, 210, 90], (r) => l2(r.exposure)]]) { rows.forEach((r, i) => { if (!i) return; const a = rows[i - 1]; for (let s = 0; s <= 20; s++) fillRect(img, Math.round(x(a.t + ((r.t - a.t) * s) / 20)), Math.round(y(f(a) + ((f(r) - f(a)) * s) / 20)), 2, 3, c); }); drawText(img, 60 + (k === 'goal' ? 0 : 90), 8, k, { color: c }); }
  console.log(writePng(path.join(dir, 'chart.png'), img));
  console.log(writePng(path.join(dir, 'strip.png'), contactSheet(shots)));
  return app.finish();
});
