// Pictures of the view after a crash at several places, and of the chase camera at three zooms. usage: node ends.mjs outDir [ends]
import { mkdirSync } from 'node:fs';
import { join } from 'node:path';
import { openApp } from '../../shot/lib/app.mjs';
const out = process.argv[2], zooms = process.argv[3] !== 'ends'; mkdirSync(out, { recursive: true });
const SITES = { wall: [-2000, 1150, -1500, 270], glacier: [1750, 3290, 1700, 300], gorge: [300, 1700, 0, 250], forest: [-700, 1750, -1500, 330], meadow: [-1900, 1000, -900, 0], slabs: [-300, 2620, 2560, 280], ridge: [900, 2500, 760, 200], village: [-2050, 960, -3300, 20], eastwall: [-1500, 1300, 700, 90], bowl: [2150, 3560, 2100, 330] };
const app = await openApp({ size: [800, 450], dpr: 1, timeout: 200, 'ready-timeout': 90, query: 'weather=broken&nosound=1' });
try {
  const p = app.page; await p.evaluate(() => __wing.freeze(true));
  for (const [name, [x, y, z, heading]] of Object.entries(SITES)) {
    const r = await p.evaluate(async (x, y, z, heading) => { const s = __sim; s.spawn({ x, y, z, heading, speed: 60, dive: 40 }); let g = 0; while (s.state.phase === 'flight' && g++ < 1500) { s.suit.vel[1] -= 0.25; s.skip(1 / 60); } s.skip(0.4); await __wing.step(1 / 60, 40); return `${s.state.phase} ${s.state.pos.map(Math.round)} cam ${s.state.camera.pos.map(Math.round)}`; }, x, y, z, heading);
    await p.screenshot({ path: join(out, `end-${name}.png`) }); console.log(name, r);
  }
  for (const zoom of zooms ? [0.5, 1, 3] : []) {
    await p.evaluate(async (zoom) => { const s = __sim; s.rig.zoom = zoom; s.rig.mode = 'chase'; s.playAutopilot('wall'); s.skip(19); await __wing.step(1 / 60, 26); }, zoom);
    await p.screenshot({ path: join(out, `zoom-${zoom}.png`) });
  }
} catch (e) { console.error(e); }
await app.finish?.(); process.exit(0);
