// The cliff field against itself and against flights: distances, under overhangs, shots at the wall, cost.
import { idleInput, loadWorld, Sim } from './fly.mjs';
const { createHit } = await import('../../../src/sim/world.ts');
const { rng } = await import('../../../src/sim/math.ts');
const w = loadWorld(true), c = w.cliffs, hit = createHit(), r = rng(9);
if (!c) { console.log('no cliff data yet'); process.exit(0); }
let failed = 0; const check = (ok, text) => { if (!ok) failed++; console.log(ok ? '  ok  ' : '  FAIL', text); };
const { i0, k0, nx, nz } = c.info, S = 14, spot = () => [(i0 + r() * nx) * S, 780 + r() * 560, (k0 + r() * nz) * S];
// How much air the raster calls rock.
let cave = [], air = 0, rock = 0;
for (let n = 0; n < 60000; n++) { const [x, y, z] = spot(), d = c.distance(x, y, z); if (d !== d) continue; if (d > 0) { air++; if (d > 4 && y < w.ground(x, z) - 5) cave.push([x, y, z]); } else rock++; }
console.log(`  field: ${air} points in air, ${rock} in rock, ${cave.length} in air that the height raster calls rock`);
check(cave.length > 50, 'there is real space under overhangs');
// Distance against sampling a ball around the point.
let worst = 0, far = 0, n1 = 0, n2 = 0;
for (let n = 0; n < 400; n++) {
  const [x, y, z] = spot(), d = c.distance(x, y, z); if (!(d > 0.5)) continue;
  w.nearest(x, y, z, 60, hit); if (hit.kind === 'none' || hit.kind === 'tree') continue;
  let b = 61; for (let k = 0; k < 900; k++) { const u = r() * 2 - 1, a = r() * 6.283, q = Math.sqrt(1 - u * u); let t = Math.max(0.3, d * 0.9); while (t < b) { const v = c.distance(x + Math.cos(a) * q * t, y + u * t, z + Math.sin(a) * q * t); if (v !== v) break; if (v < 0.05) { b = t; break; } t += Math.max(v * 0.95, 0.1); } }
  if (b > 60) continue;
  if (d < 11) { n1++; worst = Math.max(worst, Math.abs(b - hit.dist)); } else { n2++; far += Math.abs(b - hit.dist) / b; }
}
check(worst < 1.6, `closest rock within 12 m: ${n1} points, off by at most ${worst.toFixed(2)} m`);
console.log(`        beyond 12 m: ${n2} points, mean error ${((far / n2) * 100).toFixed(0)}%`);
// Flying where the raster says rock.
let free = 0, tried = 0;
for (const [x, y, z] of cave.slice(0, 200)) { const sim = new Sim(w, { poll: () => idleInput() }); Object.assign(sim.state.weather, { windSpeed: 0, gust: 0, storm: 0 }); w.cliffs.normal(x, y, z, hit.n = [0, 0, 0]); const h = Math.atan2(hit.n[0], -hit.n[2]) * 57.3; sim.spawn({ x, y, z, heading: h, speed: 30, dive: 12 }); for (let k = 0; k < 6; k++) sim.update(1 / 60); tried++; if (sim.state.phase === 'flight' && sim.state.agl > 0 && sim.state.camera.pos[1] < y + 12) free++; }
check(free > tried * 0.97, `${free} of ${tried} starts under an overhang fly on, camera stays with the pilot`);
// Shots at the wall.
let shots = 0, stop = 0, deep = 0, off = 0;
while (shots < 200) {
  const [x, y, z] = spot(); if (!(c.distance(x, y, z) > 11)) continue; const a = r() * 6.283, g = (r() * 50 - 5) / 57.3, v = [Math.sin(a) * Math.cos(g) * 85, -Math.sin(g) * 85, -Math.cos(a) * Math.cos(g) * 85];
  let first = 0; for (let t = 0; t < 1.6; t += 0.002) { const d = c.distance(x + v[0] * t, y + v[1] * t, z + v[2] * t); if (d !== d) { first = 0; break; } if (d <= 0) { first = t; break; } } if (!first) continue;
  shots++; const sim = new Sim(w, { poll: () => ({ ...idleInput(), pitch: 0.3, rate: 30 }) }); Object.assign(sim.state.weather, { windSpeed: 0, gust: 0, storm: 0 }); sim.spawn({ x, y, z, heading: a * 57.2958, speed: 85, dive: g * 57.2958 });
  for (let k = 0; k < 60 && sim.state.phase === 'flight' && !sim.state.sliding; k++) { for (let q = 0; q < 3; q++) sim.suit.vel[q] = v[q]; sim.update(1 / 30); if (sim.state.phase === 'flight') deep = Math.min(deep, c.distance(...sim.state.pos)); }
  if (sim.state.phase !== 'flight' || sim.state.sliding) { stop++; const d = c.distance(...sim.suit.pos); if (sim.touched === 'terrain') off = Math.max(off, d); }
}
check(stop === shots && deep > -0.3, `${stop} of ${shots} shots at 306 km/h stop at the rock, deepest ${(-deep).toFixed(2)} m, farthest stop ${off.toFixed(2)} m from the surface`);
let t0 = performance.now(), m = 0; for (let n = 0; n < 20000; n++) { const [x, y, z] = spot(); if (!(c.distance(x, y, z) > 0)) continue; w.nearest(x, y, z, 250, hit); m++; } console.log(`        cost next to the wall: ${(((performance.now() - t0) / m) * 1000).toFixed(1)} us per query`);
console.log(failed ? `${failed} checks failed` : 'all checks passed'); process.exitCode = failed ? 1 : 0;
