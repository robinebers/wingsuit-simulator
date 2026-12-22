// Game flow the player touches: the end of a flight, restarting, pausing, zooming.
import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import { flight, idleInput, loadWorld, Sim } from './fly.mjs';
import { ROOT } from './load.mjs';
const { LINES } = await import('../../../src/sim/lines.ts');
const { createHit } = await import('../../../src/sim/world.ts');
const { rng, qrot } = await import('../../../src/sim/math.ts');
const exits = JSON.parse(readFileSync(join(ROOT, 'public/world/exits.json'), 'utf8')), w = loadWorld(true), hit = createHit();
let failed = 0;
const check = (ok, text) => { if (!ok) failed++; console.log(ok ? '  ok  ' : '  FAIL', text); };
const make = () => { let f = {}; const sim = new Sim(w, { poll: () => { const g = { ...idleInput(), ...f }; f = {}; return g; } }, { exits, lines: LINES }); return { sim, press: (x) => { f = x; }, run: (s, each) => { for (let t = 0; t < s - 1e-9; t += 1 / 60) { sim.state.events.length = 0; sim.state.camera.cut = false; sim.update(1 / 60); each?.(sim.state); } } }; };

console.log('Crash:');
{
  const r = rng(3); let n = 0, inside = 99, moved = 0, tilt = 0, cutMissing = 0, still = true, unseen = 0, open = [], slowest = 0;
  while (n < 240) {
    const x = -2700 + r() * 4800, z = -3000 + r() * 5600, a = r() * 6.28, y = w.ground(x, z) + 25 + r() * 60;
    if (w.nearest(x, y, z, 40, hit).dist < 8) continue;
    const { sim, run } = make(), st = sim.state; sim.spawn({ x, y, z, heading: a * 57.3, speed: 60, dive: 35 + r() * 25 });
    let t = 0, cut = false; while (st.phase === 'flight' && t < 12) { st.events.length = 0; st.camera.cut = false; const q = performance.now(); sim.update(1 / 60); if (st.phase === 'crashed') slowest = Math.max(slowest, performance.now() - q); t += 1 / 60; cut = st.camera.cut; }
    if (st.phase !== 'crashed') continue;
    n++; if (!cut) cutMissing++;
    const from = [...st.camera.pos], at = [...st.pos];
    run(14, (s) => { const c = s.camera.pos; w.nearest(...c, 20, hit); inside = Math.min(inside, c[1] < w.ground(c[0], c[2]) ? -1 : hit.dist); if (s.vel.some((v) => v) || s.pos.some((v, i) => v !== at[i])) still = false; });
    moved = Math.max(moved, Math.hypot(...st.camera.pos.map((v, i) => v - from[i])));
    const right = qrot([0, 0, 0], st.camera.quat, [1, 0, 0]); tilt = Math.max(tilt, Math.abs(right[1]));
    const d = at.map((v, i) => v + (i === 1 ? 1.5 : 0) - st.camera.pos[i]), L = Math.hypot(...d); if (w.raycast(...st.camera.pos, d[0] / L, d[1] / L, d[2] / L, L - 1) < L - 1) unseen++;
    const f = qrot([0, 0, 0], st.camera.quat, [0, 0, -1]); open.push(Math.min(6000, w.raycast(...st.camera.pos, f[0], f[1] + 0.05, f[2], 6000)));
  }
  open.sort((p, q) => p - q);
  check(still, `${n} crash sites: body stays exactly where it hit, velocity zero`);
  check(cutMissing === 0, 'every crash cuts the camera in the same frame');
  check(inside > 2, `view stays at least ${inside.toFixed(1)} m from any surface for 14 s and drifts ${moved.toFixed(2)} m at most, horizon tilt ${tilt.toFixed(3)}`);
  check(unseen < n * 0.1, `spot visible in ${n - unseen} of ${n}, free sight past it: median ${open[n >> 1].toFixed(0)} m`);
  console.log(`        slowest crash frame ${slowest.toFixed(1)} ms (behind the black)`);
}
{
  const { sim, press, run } = make(), st = sim.state;
  const dive = () => { sim.spawn({ x: -2000, y: 1150, z: -1500, heading: 270, speed: 55, dive: 10 }); let g = 0; while (st.phase !== 'crashed' && g++ < 900) run(1 / 60); };
  dive(); press({ restart: true, start: true }); run(1 / 60); check(st.phase === 'crashed', 'R or Space right after the impact does nothing yet');
  run(0.85); press({ start: true }); run(1 / 60); check(st.phase === 'countdown', 'Space 0.85 s after the impact starts again');
  dive(); run(0.85); press({ restart: true }); run(1 / 60); check(st.phase === 'countdown' && Math.hypot(...st.pos.map((v, i) => v - [2160, 4040.6, 2586][i])) < 1, 'R does too, back on the ledge');
  run(6); press({ pause: true }); run(1 / 60); const p = [...st.pos]; run(0.5); check(st.paused && p.every((v, i) => v === st.pos[i]), 'paused: nothing moves');
  press({ restart: true }); run(1 / 60); check(!st.paused && st.phase === 'countdown', 'R while paused restarts and unpauses');
  run(5); press({ pause: true }); run(0.2); press({ resume: true }); run(1 / 60); check(!st.paused && st.phase !== 'countdown', 'a click resumes');
  press({ pause: true }); run(0.1); press({ pause: true }); run(1 / 60); check(!st.paused, 'Escape resumes');
}
console.log('Zoom:');
{
  const { sim, press, run } = make(), st = sim.state, dist = () => Math.hypot(...st.camera.pos.map((v, i) => v - st.pos[i]));
  sim.spawn({ x: 0, y: 3300, z: 0, heading: 200, speed: 52 }); run(5); const d1 = dist();
  press({ zoom: 0.4 }); const steps = []; let last = d1; run(0.6, () => { steps.push(dist() - last); last = dist(); });
  check(Math.max(...steps) < 0.35, `smooth: ${Math.max(...steps).toFixed(2)} m per frame at most`);
  for (let i = 0; i < 20; i++) { press({ zoom: 0.5 }); run(1 / 60); } run(4); const far = dist(); check(sim.rig.zoom === 3 && far > d1 * 2.4 && far < d1 * 3.4, `out: ${d1.toFixed(1)} m to ${far.toFixed(1)} m, clamped at 3`);
  for (let i = 0; i < 30; i++) { press({ zoom: -0.5 }); run(1 / 60); } run(4); const close = dist(); check(sim.rig.zoom === 0.5 && close < d1 * 0.65 && close > 1.2, `in: ${close.toFixed(1)} m, clamped at 0.5`);
  sim.restart(); check(sim.rig.zoom === 0.5, 'kept after a restart');
  sim.spawn({ x: 0, y: 3300, z: 0, heading: 200, speed: 52 }); sim.rig.mode = 'helmet'; run(4); const a = st.camera.fovY * 57.3; for (let i = 0; i < 20; i++) { press({ zoom: 0.5 }); run(1 / 60); } run(4); const b = st.camera.fovY * 57.3; check(b - a > 10 && b - a < 34, `helmet lens ${a.toFixed(0)} to ${b.toFixed(0)} degrees`);
}
for (const [line, zoom] of [['expert', 3], ['wall', 3], ['trees', 3], ['wall', 0.5]]) {
  let under = -99, inTree = 0, blocked = 0, n = 0;
  flight(w, { exits, lines: LINES, auto: line, onFrame: (s, sim) => { sim.rig.zoom = zoom; const c = s.camera.pos; under = Math.max(under, w.ground(c[0], c[2]) - c[1]); if (s.phase === 'flight') { n++; if (w.crown(...c) > 0) inTree++; const d = s.pos.map((v, i) => v - c[i]), L = Math.hypot(...d); if (L > 1 && w.raycast(...c, d[0] / L, d[1] / L, d[2] / L, L - 0.6) < L - 0.6) blocked++; } } });
  check(under < -0.3 && inTree === 0 && blocked < n * 0.002, `${line} at zoom ${zoom}: camera ${(-under).toFixed(2)} m or more above ground, never in a tree, pilot hidden in ${blocked} of ${n} frames`);
}
console.log(failed ? `${failed} checks failed` : 'all checks passed'); process.exitCode = failed ? 1 : 0;
