// The arcade wings of people: a simple bot flies every ring course, then the shapes of the wings, the jet, grazes and the parachute.
import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import { flight, loadWorld } from './fly.mjs';
import { ROOT } from './load.mjs';
const { ringAt } = await import('../../../src/sim/course.ts');
const exits = JSON.parse(readFileSync(join(ROOT, 'public/world/exits.json'), 'utf8')), world = loadWorld(true);
let failed = 0;
const check = (ok, text) => { if (!ok) failed++; console.log(ok ? '  ok  ' : '  FAIL', text); };
const clamp = (v) => Math.max(-1, Math.min(1, v)), wrap = (a) => Math.atan2(Math.sin(a), Math.cos(a));
const count = (r, type) => r.events.filter((e) => e.type === type).length;
const speed = (r, from, to) => { const p = r.path.filter((q) => q[0] > from && q[0] < to); return p.reduce((a, q) => a + q[10], 0) / p.length; };

/** Points the stick at the next ring. `sloppy` aims that share of the radius past the middle. */
const bot = (extra = {}, sloppy = 0) => (_t, sim) => {
  const s = sim.state, c = s.course, r = c.rings[c.next];
  if (s.phase !== 'flight') return {};
  if (!r) return s.agl < 300 ? { chute: true } : {};
  // Where it will be when he gets there.
  const far = Math.hypot(...r.pos.map((v, i) => v - s.pos[i])), at = ringAt(r, c.clock + far / Math.hypot(...s.vel), [0, 0, 0]);
  const d = at.map((v, i) => v - s.pos[i] + (i === 1 ? sloppy * r.r : 0)), flat = Math.hypot(d[0], d[2]), v = s.vel;
  const turn = wrap(Math.atan2(d[0], -d[2]) - Math.atan2(v[0], -v[2])), rise = Math.atan2(d[1], flat) - Math.atan2(v[1], Math.hypot(v[0], v[2]));
  return { rate: 16, roll: clamp(turn * 3.5), pitch: clamp(-(rise * 3.2) + (Math.atan2(d[1], flat) < -0.23 ? 0.3 : -0.3)), ...extra };
};
const go = (exit, control, more = {}) => flight(world, { exit, exits, arcade: true, control, max: 240, ...more });

console.log('Courses');
for (const { id } of exits.exits) {
  for (const [name, control] of [['plain', bot()], ['off centre', bot({}, 0.6)], ['wings swept', bot({ tuck: 0.6 })]]) {
    const r = go(id, control), c = r.state.course, f = r.state.flow;
    console.log(`  ${id}, ${name}: ${c.got}/${c.rings.length} rings, ${c.marks.filter((m) => m === 2).length} in the middle, missed ${c.marks.map((m, i) => (m === 3 ? i : '')).filter(String).join(',') || '-'}, ${c.time.toFixed(0)} s, score ${f.score}, scrapes ${count(r, 'scrape')}, ${r.end}, mean ${(speed(r, 6, c.time) * 3.6).toFixed(0)} km/h`);
    if (name !== 'wings swept') check(c.got >= c.rings.length * 0.9 && c.next === c.rings.length, 'the course can be flown');
  }
}
{
  const { LINES } = await import('../../../src/sim/lines.ts');
  const r = flight(world, { exits, lines: LINES, auto: 'expert', arcade: true, max: 40, onFrame: (_st, sim, t) => { if (t > 30 && sim.state.autopilot) sim.playAutopilot(''); } });
  check(count(r, 'ringMissed') < 6 && r.state.course.next > 3, `taking over from a scripted flight joins the course at ring ${r.state.course.next}`);
}
console.log('Letting go');
{
  // Nobody touches the stick any more after a dive or a climb: the path may only ease back, not jump.
  for (const [name, on] of [['a dive', { pitch: 1 }], ['a fast dive', { pitch: 1, tuck: 1 }], ['a climb with the jet', { pitch: -1, jet: 1 }]]) {
    const loads = [];
    go('jungfrau', (t) => (t > 9 && t < 11 ? on : {}), { max: 20, onFrame: (st) => { if (st.stats.airtime > 11.4 && st.agl > 170) loads.push(st.gLoad); } });
    check(loads.length > 60 && Math.max(...loads) < 1.9 && Math.min(...loads) > 0, `after ${name} between ${Math.min(...loads).toFixed(1)} and ${Math.max(...loads).toFixed(1)} g`);
  }
}
console.log('Wings and jet');
const shape = (extra) => go('jungfrau', (t) => (t > 6 ? extra : {}), { max: 30 });
const [normal, fast, slow] = [{}, { tuck: 1 }, { spread: 1 }].map((e) => speed(shape(e), 18, 24));
check(fast > normal + 25 && slow < normal - 15, `fast ${(fast * 3.6).toFixed(0)}, normal ${(normal * 3.6).toFixed(0)}, slow ${(slow * 3.6).toFixed(0)} km/h`);
{
  const at = (r, t) => r.path.find((p) => p[0] >= t), a = go('jungfrau', (t) => (t > 10 && t < 20 ? { jet: 1, pitch: -1 } : {}), { max: 40 });
  check(at(a, 15)[2] > at(a, 10.2)[2] + 180, `the jet climbs ${(at(a, 15)[2] - at(a, 10.2)[2]).toFixed(0)} m on one tank`);
  check(a.state.flow.fuel < 0.02 && Math.abs(at(a, 28)[10] - normal) < 12, 'and then it is empty');
  const b = go('jungfrau', (t) => (t > 10 ? { jet: 1 } : {}), { max: 25 });
  check(at(b, 14)[10] > normal + 30, `straight on it does ${(at(b, 14)[10] * 3.6).toFixed(0)} km/h`);
}
{
  const r = go('jungfrau', (t) => (t > 20 ? { chute: true } : { tuck: t > 6 ? 1 : 0 }), { max: 60 });
  check(count(r, 'canopyOpen') === 1 && r.end === 'canopy' && r.state.canopyDamage < 0.5, `the parachute opens at full speed, damage ${r.state.canopyDamage.toFixed(2)}`);
  const c = go('jungfrau', (t) => (t > 6 ? { pitch: 1, tuck: 1 } : {}), { max: 60 });
  check(c.end === 'crashed' && c.state.flow.score > 0, 'a dive into the ground still ends it, the points stay');
}
for (const [name, r] of [['jungfrau', go('jungfrau', bot(), { fps: 30, max: 60 })], ['120 fps', go('jungfrau', bot(), { fps: 120, max: 60 })]]) check(r.path.flat().every(Number.isFinite) && r.state.course.got > 15, `${name === 'jungfrau' ? '30 fps' : name}: ${r.state.course.got} rings in a minute`);
process.exitCode = failed ? 1 : 0;
