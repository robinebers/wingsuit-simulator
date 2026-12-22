// How the controls answer: mouse swipes, key taps and holds, stick steps, recovery to level flight, last-moment flare.
import { Sim, idleInput } from './fly.mjs';
import { SimWorld } from './load.mjs';
const { keyRamp } = await import('../../../src/sim/input.ts');
const DEG = Math.PI / 180, flat = new SimWorld({ heights: [{ data: new Float32Array(1024 * 1024).fill(0), width: 1024, height: 1024, cell: 64, x0: -32768, z0: -32768 }] });
let failed = 0;
const check = (ok, text) => { if (!ok) failed++; console.log(ok ? '  ok  ' : '  FAIL', text); };
function fly(control, T, y = 2500, spawn = {}) {
  let t = 0, sim = null; const input = { poll: () => ({ ...idleInput(), ...control(t, sim) }) };
  sim = new Sim(flat, input); Object.assign(sim.state.weather, { windSpeed: 0, gust: 0, storm: 0, cloudCover: 1 }); Object.defineProperty(sim.air, 'strength', { get: () => 0, set() {} });
  sim.spawn({ x: 0, y, z: 0, heading: 0, speed: 52, dive: 18, ...spawn });
  const rows = [];
  for (; t < T; t += 1 / 60) { sim.update(1 / 60); const s = sim.state; rows.push({ t, h: Math.atan2(s.vel[0], -s.vel[2]) / DEG, bank: s.bank / DEG, g: s.gLoad, v: s.airspeed * 3.6, y: s.pos[1], path: Math.asin(s.vel[1] / Math.hypot(...s.vel)) / DEG, roll: s.controls.roll }); s.events.length = 0; }
  return rows;
}
console.log('Mouse: one swipe of 0.2 s sideways, then hands off');
for (const deg of [3, 10, 30, 60]) {
  const r = fly((t) => (t >= 1 && t < 1.2 ? { aimX: (deg * DEG) / 12 } : {}), 14), end = r.at(-1).h, at90 = r.find((q) => q.h > deg * 0.9)?.t - 1, top = Math.max(...r.map((q) => q.h));
  console.log(`  ${deg} deg: 90% after ${at90?.toFixed(1)} s, peak ${top.toFixed(1)}, settles at ${end.toFixed(1)}, max bank ${Math.max(...r.map((q) => q.bank)).toFixed(0)}, height lost to a straight flight ${(r[0].y - r.at(-1).y - (14 * 16.2)).toFixed(0)} m`);
  check(Math.abs(end - deg) < Math.max(0.6, deg * 0.05) && top < deg * 1.12 + 1.5, `goes where it was pointed, overshoot ${(top - deg).toFixed(1)} deg`);
}
console.log('Keys:');
for (const hold of [0.08, 0.25, 0.6, 1.5, 3]) {
  const r = fly((t) => (t >= 1 && t < 1 + hold ? { roll: keyRamp(t - 1), rate: 7 } : { rate: 7 }), 9), end = r.at(-1).h, level = r.find((q) => q.t > 1 + hold && Math.abs(q.bank) < 5)?.t - 1 - hold;
  console.log(`  right for ${hold} s: turns ${end.toFixed(1)} deg, max bank ${Math.max(...r.map((q) => q.bank)).toFixed(0)}, wings level ${level.toFixed(2)} s after letting go`);
}
{ const a = fly((t) => (t >= 1 && t < 1.08 ? { roll: keyRamp(t - 1), rate: 7 } : { rate: 7 }), 6).at(-1).h; check(a > 0.4 && a < 4, `a tap is a small correction (${a.toFixed(1)} deg)`); }
console.log('Stick:');
{
  const r = fly((t) => ({ roll: t > 1 ? 1 : 0, rate: 16 }), 5), t45 = r.find((q) => q.bank > 45).t - 1;
  check(t45 > 0.25 && t45 < 0.6, `45 degrees of bank after ${t45.toFixed(2)} s`);
  const s = fly((t) => ({ roll: t > 1 && t < 3 ? 1 : t >= 3 ? -1 : 0, rate: 16 }), 6), rev = s.find((q) => q.t > 3 && q.bank < -45).t - 3;
  check(rev < 1.1, `full reversal from right to left in ${rev.toFixed(2)} s`);
  const d = fly((t) => ({ pitch: t > 1 && t < 9 ? 1 : 0, tuck: t > 1 && t < 9 ? 1 : 0, rate: 16 }), 32, 4000), low = d.filter((q) => q.t > 9);
  console.log(`  dive 8 s with tuck: ${Math.max(...d.map((q) => q.v)).toFixed(0)} km/h, path ${Math.min(...d.map((q) => q.path)).toFixed(0)}, hands off again: max ${Math.max(...low.map((q) => q.g)).toFixed(1)} g, flattest path ${Math.max(...low.map((q) => q.path)).toFixed(0)}, back near cruise after ${(low.find((q) => q.t > 12 && Math.abs(q.v - 195) < 12)?.t - 9).toFixed(0)} s`);
  check(Math.max(...low.map((q) => q.path)) < 12, 'no wild porpoising after a dive');
}
console.log('Reflex: hands off at the ground');
{
  let t = 0; const sim = new Sim(flat, { poll: () => idleInput() }); Object.assign(sim.state.weather, { windSpeed: 0, gust: 0, storm: 0 });
  sim.spawn({ x: 0, y: 120, z: 0, speed: 60, dive: 25 }); let low = 1e9, vy = 0;
  while (sim.state.phase === 'flight' && t < 20 && !sim.state.sliding) { sim.update(1 / 60); t += 1 / 60; low = Math.min(low, sim.state.pos[1]); vy = sim.state.vel[1]; }
  console.log(`  steep glide into a plain: lasts ${t.toFixed(1)} s, ends ${sim.state.phase}${sim.state.sliding ? ' sliding' : ''} at ${(sim.state.airspeed * 3.6).toFixed(0)} km/h, sink ${(-vy).toFixed(1)} m/s`);
}
console.log(failed ? `${failed} checks failed` : 'all checks passed'); process.exitCode = failed ? 1 : 0;
