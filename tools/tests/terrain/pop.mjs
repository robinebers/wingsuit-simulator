// Does anything pop in flight? Glides in small steps without temporal filtering and compares neighbouring frames after moving the
// older one along the motion vectors' mean. A level switch that is visible shows up as a frame that differs much more than its
// neighbours; also counts pixels that jump. Small pictures, one page load.
//   node tools/tests/terrain/pop.mjs --view west-wall-15m,valley-flight --step 0.25 --frames 160
import fs from 'node:fs';
import path from 'node:path';
import { APP_OPTIONS, openApp } from '../../shot/lib/app.mjs';
import { S, TOOLS, parseArgs, run } from '../../shot/lib/common.mjs';
import { writePng } from '../../shot/lib/img.mjs';
import { lockShared } from '../../shot/lib/lock.mjs';

const o = parseArgs('node tools/tests/terrain/pop.mjs --view a,b', {
  view: { type: 'str', def: 'valley-flight,west-wall-15m', help: 'views' }, step: { type: 'num', def: 0.25, help: 'metres per frame' }, frames: { type: 'num', def: 140, help: 'frames' },
  yawto: { type: 'num', help: 'fly in this direction instead of the view axis' }, ...APP_OPTIONS, size: { ...APP_OPTIONS.size, def: [576, 372] },
});
await run(async () => {
  await lockShared('terrain pop');
  const views = JSON.parse(fs.readFileSync(path.join(TOOLS, 'views.json'), 'utf8')).views;
  const app = await openApp({ ...o, page: '/tools/tests/terrain/index.html', query: `notaa=1${o.query ? '&' + o.query : ''}` });
  let bad = 0;
  for (const name of o.view.split(',')) {
    const v = { fov: 65, ...views[name] };
    await app.apply(v);
    await app.settle(20);
    const a = ((o.yawto ?? v.yaw) * Math.PI) / 180;
    let old = null;
    const rows = [];
    for (let i = 0; i < o.frames; i++) {
      const d = i * o.step;
      await app.ev('move', 5e3, (p) => { window.__wing.nudge(p); }, [v.pos[0] + Math.sin(a) * d, v.pos[1], v.pos[2] - Math.cos(a) * d]);
      await app.step(1);
      const img = await app.grab();
      if (old) {
        // Best match of every 8x8 block within 3 pixels, so that plain camera motion does not count.
        const { w, h } = img;
        const L = (m, x, y) => { const k = (y * w + x) * 4; return m.data[k] * 0.3 + m.data[k + 1] * 0.59 + m.data[k + 2] * 0.11; };
        const errors = [];
        for (let y = 8; y < h - 16; y += 16) for (let x = 8; x < w - 16; x += 16) {
          let best = 1e9;
          for (let dy = -3; dy <= 3; dy++) for (let dx = -3; dx <= 3; dx++) {
            let e = 0;
            for (let r = 0; r < 8; r += 2) for (let c = 0; c < 8; c += 2) e += Math.abs(L(img, x + c, y + r) - L(old, x + c + dx, y + r + dy));
            if (e < best) best = e;
          }
          errors.push(best / 16);
        }
        errors.sort((p, q) => q - p);
        const top = errors.slice(0, Math.ceil(errors.length * 0.01));
        rows.push({ i, mean: errors.reduce((p, q) => p + q, 0) / errors.length, top: top.reduce((p, q) => p + q, 0) / top.length, img });
      }
      old = img;
    }
    const mid = (k) => rows.map((r) => r[k]).sort((p, q) => p - q)[rows.length >> 1];
    const m = mid('mean'), t = mid('top');
    const spikes = rows.filter((r) => r.mean > m * 1.8 + 0.15 || r.top > t * 2.2 + 4);
    bad += spikes.length;
    console.log(`${spikes.length ? 'POPS' : 'ok  '} ${name}: ${rows.length} steps of ${o.step} m, mean change ${m.toFixed(2)} (largest ${Math.max(...rows.map((r) => r.mean)).toFixed(2)}), worst 1 % of blocks ${t.toFixed(1)} (largest ${Math.max(...rows.map((r) => r.top)).toFixed(1)})`);
    for (const s of spikes.slice(0, 4)) {
      const f = path.join(S, 'shots/terrain', `pop-${name}-${s.i}.png`);
      writePng(f, s.img);
      console.log(`  frame ${s.i}: mean ${s.mean.toFixed(2)} top ${s.top.toFixed(1)}  ${f}`);
    }
  }
  return (await app.finish()) || (bad ? 1 : 0);
});
