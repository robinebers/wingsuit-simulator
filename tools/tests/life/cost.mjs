// What the life module costs: the same scene with and without it, GPU time per pass and CPU time of its hooks.
//   node tools/tests/life/cost.mjs --query "life=dev"
// Takes the machine-wide measuring lock. Budget: 0.25 ms GPU, 0.2 ms CPU on an M5 Max at 1728 x 1117.
import { APP_OPTIONS, openApp } from '../../shot/lib/app.mjs';
import { overallTimeout, parseArgs, run, table } from '../../shot/lib/common.mjs';
import { lockExclusive } from '../../shot/lib/lock.mjs';

const o = parseArgs('node tools/tests/life/cost.mjs [options]', { rounds: { type: 'num', def: 7, arg: 'n', help: 'times each state is measured' }, frames: { type: 'num', def: 40, arg: 'n', help: 'frames per state' }, debug_: { type: 'bool', def: false, help: 'print where things are' }, off_: { type: 'bool', def: true, help: 'leave out other modules that draw transparent things' }, ...APP_OPTIONS });

// Cameras: fixed places, or in front of an actor ("kind#index", distance, view direction relative to its heading, pitch).
const SCENES = [
  ['summit, chough flock', { pos: [2172, 4043, 2592], yaw: 345, pitch: -8, fov: 75 }, 20],
  ['valley flight', { pos: [-2150, 1500, 900], yaw: 350, pitch: -10, fov: 85 }, 60],
  ['glider gaggle, 12 m', { actor: ['canopy', 3], d: 12, yaw: 120, pitch: -8, fov: 70 }, 60],
  ['tandem filling the view', { actor: ['glider pilot', 5], d: 3.5, yaw: 200, pitch: 5, fov: 60 }, 20],
  ['in the herd', { actor: ['cow', 3], d: 5, yaw: 125, pitch: -8, fov: 75 }, 40],
  ['landing meadow', { pos: [-2540, 878, 1340], yaw: 15, pitch: 2, fov: 70 }, 30],
];

await run(async () => {
  await lockExclusive('life cost');
  overallTimeout(o.timeout);
  // Falling snow, grass and trees vary from frame to frame and would drown what we are looking for.
  if (o.off_ && !o.off) o.off = 'weather,trees,ground,buildings';
  const app = await openApp(o, { uncapped: true });
  await app.call('freeze', true);
  await app.ev('instrument', 5e3, () => {
    const eng = window.__wing.engine, life = eng.modules.find((m) => m.name === 'life');
    const T = (window.__cost = { eng, life, cpu: 0, at: eng.modules.indexOf(life) });
    for (const h of ['update', 'prepare', 'shadow', 'gbuffer', 'transparent']) {
      const f = life[h];
      if (f) life[h] = function (...a) { const t = performance.now(); try { return f.apply(this, a); } finally { T.cpu += performance.now() - t; } };
    }
  });
  const rows = [['scene', 'gbuffer', 'shadows', 'compute', 'whole frame ms', 'without', 'GPU cost', 'CPU ms', 'bodies', 'poses', 'wings', 'draws', 'triangles']];
  for (const [name, c, t] of SCENES) {
    await app.ev('scene', 30e3, async (c, t) => {
      const m = await import('/src/render/life/actors.ts'), w = window.__wing;
      m.lifeClock.t = t; m.lifeClock.rate = 1;
      await w.step(1 / 60, 2);
      let { pos, yaw } = c;
      if (c.actor) {
        const a = m.actors().filter((x) => x.kind === c.actor[0])[c.actor[1]], d = Math.PI / 180;
        yaw = Math.atan2(a.forward[0], -a.forward[2]) / d + c.yaw;
        const k = Math.cos(c.pitch * d), dir = [Math.sin(yaw * d) * k, Math.sin(c.pitch * d), -Math.cos(yaw * d) * k];
        pos = a.pos.map((v, i) => v - dir[i] * c.d);
        m.lifeClock.rate = 0;
      }
      w.setCamera({ pos, yaw, pitch: c.pitch, fovY: c.fov });
    }, c, t);
    await app.settle(15);
    if (o.debug_) console.error(name, JSON.stringify(await app.ev('where', 5e3, async () => { const m = await import('/src/render/life/actors.ts'); const w = window.__wing; return { cam: w.state.camera.pos.map(Math.round), t: m.lifeClock.t, canopies: m.actors().filter((a) => a.kind === 'canopy').slice(0, 6).map((a) => a.pos.map(Math.round)), stats: window.__cost.life.stats() }; })));
    const sum = { on: {}, off: {} };
    let cpu = 0, n = 0;
    for (let r = 0; r < o.rounds; r++)
      for (const state of ['on', 'off']) {
        const ms = await app.ev('measure', 60e3, async (on, frames) => {
          const C = window.__cost, { eng, life, at } = C;
          const has = eng.modules.includes(life);
          if (on && !has) eng.modules.splice(at, 0, life);
          if (!on && has) eng.modules.splice(eng.modules.indexOf(life), 1);
          await window.__wing.step(1 / 60, 12);
          for (const k of Object.keys(eng.profiler.ms)) delete eng.profiler.ms[k];
          eng.profiler.gpuMs = 0;
          C.cpu = 0;
          await window.__wing.step(1 / 60, frames);
          await new Promise((r) => setTimeout(r, 60));
          return { ms: { ...eng.profiler.ms, total: eng.profiler.gpuMs }, cpu: C.cpu / frames };
        }, state === 'on', o.frames);
        for (const [k, v] of Object.entries(ms.ms)) (sum[state][k] ??= []).push(v);
        if (state === 'on') { cpu += ms.cpu; n++; }
      }
    const med = (a) => (a?.length ? [...a].sort((x, y) => x - y)[a.length >> 1] : 0);
    const diff = (k) => med(sum.on[k]) - med(sum.off[k]);
    const s = await app.ev('stats', 5e3, () => window.__cost.life.stats?.() ?? {});
    // The time of the transparent pass alone means nothing: its first half overlaps with the passes before it. Ends of whole frames do.
    rows.push([name, diff('gbuffer').toFixed(3), diff('shadows').toFixed(3), med(sum.on.life).toFixed(3), med(sum.on.total).toFixed(2), med(sum.off.total).toFixed(2), diff('total').toFixed(3), (cpu / n).toFixed(3), s.bodies ?? '', s.poses ?? '', s.wings ?? '', s.draws ?? '', s.triangles ?? '']);
  }
  console.log(table(rows));
  return app.finish();
});
