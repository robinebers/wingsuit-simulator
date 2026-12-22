// The pilot's shadow racing over the ground: flies a body at 50 m/s over the landing meadow at several heights with a chase
// camera behind it and writes one picture per height plus the GPU's view of what cascade 0 costs in texels.
//   node tools/tests/lighting/pilotShadow.mjs [--heights 4,12,35,90] [--out dir] [--debug cascades]
import path from 'node:path';
import { outDir, parseArgs, run } from '../../shot/lib/common.mjs';
import { writePng } from '../../shot/lib/img.mjs';
import { APP_OPTIONS, open } from './lib.mjs';

const o = parseArgs('node tools/tests/lighting/pilotShadow.mjs', {
  ...APP_OPTIONS,
  heights: { type: 'vec', def: [4, 12, 35, 90], arg: 'a,b', help: 'heights above the ground in metres' },
  out: { type: 'str', arg: 'dir', help: 'output directory' },
  heading: { type: 'num', def: 330, arg: 'deg', help: 'flight direction, clockwise from north' },
  modules: { type: 'str', def: 'terrain,ground,lighting,sky,post', arg: 'a,b', help: 'modules to load' },
});

await run(async () => {
  const dir = outDir(o.out, 'shots');
  const app = await open({ ...o, name: 'pilot shadow', query: `only=${o.modules}&off=sim&weather=sunny&nosound&lighttest=pilot` });
  await app.apply({ pos: [-2480, 905, 1950], yaw: o.heading, pitch: -12, fov: 75, sun: o.sun ?? [128, 36] });
  await app.settle(20);
  for (const h of o.heights) {
    const info = await app.ev(`flying at ${h} m`, 40e3, async (h, heading) => {
      const w = window.__wing, s = w.state, eng = w.engine, { quat } = await import('/src/engine/math.ts');
      w.setCamera(null);
      w.setPhase('flight');
      const D = Math.PI / 180, q = quat.fromYawPitchRoll(heading * D, -8 * D, 8 * D), c = quat.fromYawPitchRoll(heading * D, -14 * D, 3 * D);
      const f = quat.rotate(quat.fromYawPitchRoll(heading * D, 0), [0, 0, -1]);
      const N = 40, end = [-2500, 1700];
      for (let i = 0; i <= N; i++) {
        const t = (i - N) / 60, x = end[0] + f[0] * 50 * t, z = end[1] + f[2] * 50 * t, y = eng.world.heightAt(end[0], end[1]) + h;
        s.pos = [x, y, z]; s.quat = q; s.vel = [f[0] * 50, 0, f[2] * 50];
        s.camera.pos = [x - f[0] * 4.6, y + 1.7, z - f[2] * 4.6]; s.camera.quat = c; s.camera.fovY = 75 * D; s.camera.vel = s.vel; s.camera.cut = i === 0;
        await w.step(1 / 60, 1);
      }
      return eng.cascades.map((k) => ({ texel: +k.texel.toFixed(4), split: Math.round(k.split) }));
    }, h, o.heading);
    const file = path.join(dir, `pilot-${String(h).padStart(3, '0')}m${o.debug ? '-' + o.debug : ''}.png`);
    writePng(file, await app.grab());
    console.log(file, JSON.stringify(info));
  }
  return app.finish();
});
