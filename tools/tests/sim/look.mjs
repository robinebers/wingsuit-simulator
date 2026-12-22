// Pictures of a scripted flight from any camera, quickly: jumps to each moment instead of rendering everything before it.
// The line can be title-<exit id> for the title cameras.
// usage: node look.mjs line mode t1,t2,... outDir [WxH] [weather]
import { mkdirSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { openApp } from '../../shot/lib/app.mjs';
const [line, mode, times, out, size = '800x450', weather = 'broken'] = process.argv.slice(2);
mkdirSync(out, { recursive: true });
const app = await openApp({ size: size.split('x').map(Number), dpr: 1, timeout: 200, 'ready-timeout': 90, query: `weather=${weather}&nosound=1` });
let code = 0;
try {
  const p = app.page;
  await p.evaluate((l, m) => { __wing.freeze(true); if (l.startsWith('title')) __sim.reset(l.split('-')[1]); else __sim.playAutopilot(l); __sim.rig.mode = m; }, line, mode);
  for (const t of times.split(',').map(Number)) {
    const s = await p.evaluate(async (t) => {
      const s = __sim, now = () => (s.state.phase === 'title' || s.state.phase === 'countdown' ? s.state.phaseTime - (s.state.phase === 'countdown' ? 3 : 0) : s.state.stats.airtime);
      let guard = 0;
      while (now() < t - 0.4 && s.state.phase !== 'landed' && s.state.phase !== 'crashed' && guard++ < 30000) s.skip(1 / 60);
      await __wing.step(1 / 60, 26);
      const c = s.state;
      return { phase: c.phase, t: now(), kmh: c.airspeed * 3.6, bank: c.bank * 57.3, fov: c.camera.fovY * 57.3, near: c.proximity, agl: c.agl, shake: c.camera.shake };
    }, t);
    const file = join(out, `${line}-${mode}-${String(t).padStart(5, '0')}.png`);
    await p.screenshot({ path: file });
    console.log(file.split('/').pop(), Object.entries(s).map(([k, v]) => `${k} ${typeof v === 'number' ? v.toFixed(1) : v}`).join(', '));
  }
} catch (e) { console.error(e); code = 1; }
await app.finish?.().catch?.(() => {});
process.exit(code);
