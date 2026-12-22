// A strip of frames from a short scene flown with real key presses, for judging camera motion.
// usage: node strip.mjs scene outDir [mode]     scenes: slalom, dive, crash, snow, land
import { mkdirSync } from 'node:fs';
import { join } from 'node:path';
import { openApp } from '../../shot/lib/app.mjs';
const [scene, out, mode = 'chase'] = process.argv.slice(2);
// spawn, then [seconds, keys held] parts; a frame is kept every `every` seconds.
const SCENES = {
  slalom: { at: { x: -1500, y: 1500, z: -900, heading: 300, speed: 54 }, every: 0.3, parts: [[0.4, []], [1.2, ['KeyD']], [1.5, ['KeyA']], [0.7, []], [0.7, ['KeyS']]] },
  dive: { at: { x: 1700, y: 3560, z: 1650, heading: 310, speed: 55 }, every: 0.6, parts: [[0.4, []], [3.6, ['ShiftLeft', 'KeyW']], [1.6, []], [2.2, ['KeyS']]] },
  crash: { at: { x: -2000, y: 1150, z: -1500, heading: 270, speed: 55, dive: 10 }, every: 0.45, parts: [[6.6, ['KeyW']]] },
  snow: { at: { x: 2050, y: 3420, z: 1950, heading: 330, speed: 40, dive: 12 }, every: 0.7, parts: [[10, []]] },
  land: { at: { x: -1916, y: 980, z: -1000, heading: 0, speed: 50, throw: true }, skip: 21, every: 0.9, parts: [[7.4, []], [3, ['KeyS']], [5, []]] },
};
const c = SCENES[scene];
mkdirSync(out, { recursive: true });
const app = await openApp({ size: [640, 360], dpr: 1, timeout: 160, 'ready-timeout': 90, query: 'weather=broken&nosound=1' });
let n = 0;
try {
  const p = app.page;
  await p.evaluate((at, m) => { __wing.freeze(true); __sim.rig.mode = m; __sim.spawn(at); if (at.throw) __sim.throwCanopy(); }, c.at, mode);
  if (c.skip) await p.evaluate((t) => __sim.skip(t), c.skip);
  await p.evaluate(() => __wing.step(1 / 60, 20));
  let since = c.every;
  for (const [seconds, keys] of c.parts) {
    for (const k of keys) await p.keyboard.down(k);
    for (let t = 0; t < seconds - 1e-6; t += 0.1) {
      const s = await p.evaluate(async () => { await __wing.step(1 / 60, 6); const s = __sim.state; return `${s.phase} ${(s.airspeed * 3.6).toFixed(0)} km/h bank ${(s.bank * 57.3).toFixed(0)} path ${(__sim.suit.gamma * 57.3).toFixed(0)} ${s.gLoad.toFixed(1)} g near ${s.proximity.toFixed(0)} shake ${s.camera.shake.toFixed(2)}`; });
      since += 0.1;
      if (since >= c.every - 1e-6) { since = 0; const f = `${scene}-${mode}-${String(n++).padStart(2, '0')} ${keys.map((k) => k.replace('Key', '').replace('ShiftLeft', 'Shift')).join('+') || '-'}`; await p.screenshot({ path: join(out, f + '.png') }); console.log(f, s); }
    }
    for (const k of keys) await p.keyboard.up(k);
  }
} catch (e) { console.error(e); }
await app.finish?.();
process.exit(0);
