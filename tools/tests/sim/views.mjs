// Tries title cameras for an exit in the real engine. usage: node views.mjs exitId outDir "azimuth,radius,height,fov,x;..."
// Also takes the three countdown shots.
import { mkdirSync } from 'node:fs';
import { join } from 'node:path';
import { openApp } from '../../shot/lib/app.mjs';
const [exit, out, list = ''] = process.argv.slice(2);
mkdirSync(out, { recursive: true });
const app = await openApp({ size: [800, 450], dpr: 1, timeout: 200, 'ready-timeout': 90, query: 'weather=broken&nosound=1' });
try {
  const p = app.page;
  await p.evaluate(() => __wing.freeze(true));
  for (const [i, v] of list.split(';').filter(Boolean).entries()) {
    const [a, r, h, f, x] = v.split(',').map(Number);
    await p.evaluate(async (exit, a, r, h, f, x) => { __sim.reset(exit); __sim.subject.views = [{ azimuth: [a, a + 4], radius: [r, r], height: [h, h], fov: [f, f], seconds: 99, x }]; __sim.rig.cut(); await __wing.step(1 / 60, 40); }, exit, a, r, h, f, x);
    await p.screenshot({ path: join(out, `v${String(i).padStart(2, '0')} ${v}.png`) });
  }
  for (const t of [0.5, 1.5, 2.5]) {
    await p.evaluate(async (exit, t) => { __sim.restart(exit); __sim.skip(t - 0.4); await __wing.step(1 / 60, 24); }, exit, t);
    await p.screenshot({ path: join(out, `z countdown ${t}.png`) });
  }
} catch (e) { console.error(e); }
await app.finish?.(); process.exit(0);
