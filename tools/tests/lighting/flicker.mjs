// Flicker while the camera drifts slowly (0.4 m/s sideways, 1 degree per second). For every pixel: how far does a frame jump out
// of line with the frames before and after it? Smooth motion cancels out, flicker and crawling shadow edges do not.
//   node tools/tests/lighting/flicker.mjs [--debug cascadeshadow] [--view landing-meadow] [--out dir]
// Prints 8-bit steps. Below 1 on average and below about 8 for the worst 0.1 % is steady to the eye.
import path from 'node:path';
import { outDir, parseArgs, run } from '../../shot/lib/common.mjs';
import { writePng } from '../../shot/lib/img.mjs';
import { viewsByName } from '../../shot/lib/views.mjs';
import { APP_OPTIONS, open } from './lib.mjs';

const o = parseArgs('node tools/tests/lighting/flicker.mjs', {
  ...APP_OPTIONS,
  size: { ...APP_OPTIONS.size, def: [960, 620] },
  view: { type: 'str', def: 'landing-meadow', arg: 'name', help: 'start camera from views.json' },
  frames: { type: 'num', def: 12, arg: 'n', help: 'frames to compare' },
  out: { type: 'str', arg: 'dir', help: 'output directory for the heat map' },
});

await run(async () => {
  const dir = outDir(o.out, 'shots');
  const app = await open({ ...o, name: 'lighting flicker', query: o.query ?? 'only=terrain,lighting,sky,post&off=sim&nosound&weather=sunny&lighttest' });
  const v = viewsByName(o.view)[0];
  await app.apply({ ...v, ...(o.sun ? { sun: o.sun } : {}) });
  await app.settle(20);
  await app.step(30);
  const move = (n) => app.ev('drifting', 20e3, async (v, n) => {
    const { quat } = await import('/src/engine/math.ts'), w = window.__wing, D = Math.PI / 180;
    w.setCamera(null);
    window.__drift ??= 0;
    for (let i = 0; i < n; i++) {
      const t = ++window.__drift / 60, q = quat.fromYawPitchRoll((v.yaw + t) * D, v.pitch * D), r = quat.rotate(quat.fromYawPitchRoll(v.yaw * D, 0), [1, 0, 0]);
      Object.assign(w.state.camera, { pos: v.pos.map((p, k) => p + r[k] * 0.4 * t), quat: q, fovY: (v.fov ?? 65) * D, cut: false });
      await w.step(1 / 60, 1);
    }
  }, v, n);
  await move(40);
  const f = [];
  for (let i = 0; i < o.frames; i++) { await move(1); f.push((await app.grab())); }
  const { w, h } = f[0], n = w * h, heat = new Float32Array(n);
  for (let t = 1; t < f.length - 1; t++) for (let i = 0; i < n; i++) {
    let d = 0;
    for (let c = 0; c < 3; c++) d = Math.max(d, Math.abs(f[t].data[i * 4 + c] - (f[t - 1].data[i * 4 + c] + f[t + 1].data[i * 4 + c]) / 2));
    heat[i] += d / (f.length - 2);
  }
  const s = Float32Array.from(heat).sort(), q = (p) => s[Math.floor(p * (n - 1))];
  console.log(`${(o.debug ?? 'final').padEnd(14)} mean ${(s.reduce((a, b) => a + b, 0) / n).toFixed(2)}  99 % ${q(0.99).toFixed(1)}  99.9 % ${q(0.999).toFixed(1)}  max ${q(1).toFixed(0)}`);
  const img = { w, h, data: new Uint8Array(n * 4) };
  for (let i = 0; i < n; i++) { const k = Math.min(255, heat[i] * 12); img.data.set([k, k, k, 255], i * 4); }
  const file = path.join(dir, `flicker-${o.view}-${o.debug ?? 'final'}.png`);
  writePng(file, img);
  writePng(file.replace('flicker-', 'frame-'), f[0]);
  console.log(file);
  return app.finish();
});
