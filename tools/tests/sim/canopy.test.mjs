// Parachute: openings from different speeds and heights, full glide, turns, flare, landings with and without braking.
import { loadWorld, Sim, idleInput } from './fly.mjs';
const w = loadWorld(); let failed = 0;
const check = (ok, text) => { if (!ok) failed++; console.log(ok ? '  ok  ' : '  FAIL', text); };
// Flat meadow north of Trümmelbach.
const X = -1916, Z = -1254, G = w.ground(X, Z);
function run({ agl, speed = 52, dive = 18, control = () => ({}), max = 120 }) {
  let t = 0; const input = { poll: () => ({ ...idleInput(), ...control(t, sim) }) }; let sim = null;
  sim = new Sim(w, input); Object.assign(sim.state.weather, { windSpeed: 0, gust: 0, storm: 0 });
  sim.spawn({ x: X, y: G + agl, z: Z + 260, heading: 0, speed, dive }); sim.throwCanopy();
  const st = sim.state, out = { peak: 0, open: null, sink: [], v: [], rows: [] }; st.events.length = 0;
  let down = 0;
  for (; t < max; t += 1 / 60) {
    if (st.phase === 'canopy' || st.phase === 'deploy') down = -st.vel[1];
    sim.update(1 / 60);
    out.peak = Math.max(out.peak, sim.canopy.peak);
    if (!out.open && st.phase === 'canopy') out.open = { t, lost: agl - (st.pos[1] - G) };
    if (st.phase === 'canopy' && t > 9 && st.agl > 40) { out.sink.push(-st.vel[1]); out.v.push(Math.hypot(st.vel[0], st.vel[2])); }
    const e = st.events.find((x) => x.type === 'land' || x.type === 'impact'); if (e) { out.end = e.type; out.touch = e.value; out.vy = down; out.t = t; break; }
    st.events.length = 0;
  }
  out.damage = st.canopyDamage; return out;
}
const mean = (a) => a.reduce((x, y) => x + y, 0) / a.length;
console.log('Openings:');
for (const [speed, dive] of [[35, 25], [52, 18], [65, 30], [75, 40], [88, 55]]) {
  const r = run({ agl: 600, speed, dive });
  console.log(`  thrown at ${(speed * 3.6).toFixed(0)} km/h, path -${dive}: open after ${r.open.t.toFixed(1)} s and ${r.open.lost.toFixed(0)} m, peak ${r.peak.toFixed(1)} g, damage ${(r.damage * 100).toFixed(0)}%, then sinks ${mean(r.sink).toFixed(1)} m/s at ${(mean(r.v) * 3.6).toFixed(0)} km/h`);
  if (speed === 52) check(r.peak > 2.5 && r.peak < 6.5 && r.damage === 0 && r.open.t < 5, 'a normal opening is firm and clean');
  if (speed === 52) check(mean(r.sink) > 3 && mean(r.sink) < 5 && mean(r.v) > 9 && mean(r.v) < 13, 'full glide like a BASE canopy');
  if (speed === 88) check(r.damage > 0.15, 'an opening in a full dive tears cells');
}
console.log('Low openings from cruise:');
for (const agl of [30, 45, 60, 80, 110, 150]) { const r = run({ agl }); console.log(`  thrown at ${agl} m: ${r.end} after ${r.t.toFixed(1)} s, ${r.touch.toFixed(1)} m/s (down ${r.vy.toFixed(1)})`); if (agl === 30) check(r.end === 'impact', '30 m is too low'); if (agl === 150) check(r.end === 'land', '150 m is enough'); }
console.log('Landings from 160 m:');
const flare = (h) => (t, sim) => ({ pitch: sim.state.agl < h ? -1 : 0, rate: 9 });
for (const [name, control] of [['hands off', () => ({})], ['flare at 2 m', flare(2)], ['flare at 3.5 m', flare(3.5)], ['flare at 5 m', flare(5)], ['flare at 7 m', flare(7)], ['flare at 9 m', flare(9)], ['full brakes all the way', flare(999)], ['spiral to the ground', () => ({ roll: 1, rate: 9 })]]) {
  const r = run({ agl: 160, control }); console.log(`  ${name.padEnd(24)} ${r.end}, touch ${r.touch.toFixed(1)} m/s, down ${r.vy.toFixed(1)} m/s after ${r.t.toFixed(0)} s`);
  if (name === 'flare at 3.5 m' || name === 'flare at 5 m') check(r.end === 'land' && r.vy < 1.9, 'a timed flare is soft');
  if (name === 'hands off' || name === 'flare at 9 m') check(r.end === 'land', `${name} is survivable`);
}
console.log(failed ? `${failed} checks failed` : 'all checks passed'); process.exitCode = failed ? 1 : 0;
