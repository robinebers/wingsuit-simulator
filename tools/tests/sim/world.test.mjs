// World queries against brute force on the real terrain, plus synthetic trees, houses and cables. Also timing.
import { loadWorld, SimWorld } from './load.mjs';
import { createHit } from '../../../src/sim/world.ts';
import { rng } from '../../../src/sim/math.ts';

const r = rng(7);
let t0 = performance.now();
const n = 60000;
const T = { x: new Float32Array(n), y: new Float32Array(n), z: new Float32Array(n), height: new Float32Array(n), radius: new Float32Array(n) };
const bare = loadWorld();
console.log('load + pyramids', (performance.now() - t0).toFixed(0), 'ms');
for (let i = 0; i < n; i++) {
  T.x[i] = -4000 + r() * 7000; T.z[i] = -3900 + r() * 7800; T.y[i] = bare.ground(T.x[i], T.z[i]);
  T.height[i] = 8 + r() * 25; T.radius[i] = 1.5 + r() * 3.5;
}
const cab = [];
for (let i = 0; i < 400; i++) {
  const x = -3000 + r() * 5000, z = -3000 + r() * 6000, y = bare.ground(x, z) + 20 + r() * 60, a = r() * 6.28;
  cab.push(x, y, z, x + Math.cos(a) * 80, y + r() * 30 - 15, z + Math.sin(a) * 80, 0.03);
}
const B = { points: [], start: [0], base: [], top: [] };
for (let i = 0; i < 1500; i++) {
  const x = -3500 + r() * 4000, z = -3900 + r() * 7000, a = r() * 3, w = 4 + r() * 8, l = 5 + r() * 12, c = Math.cos(a), s = Math.sin(a);
  for (const [p, q] of [[-w, -l], [w, -l], [w, l], [-w, l]]) B.points.push(x + p * c - q * s, z + p * s + q * c);
  B.start.push(B.points.length / 2); const g = bare.ground(x, z); B.base.push(g - 3); B.top.push(g + 6 + r() * 8);
}
const world = new SimWorld({ heights: bare.data.heights, trees: T, cables: new Float32Array(cab), buildings: B });

// Brute force: ground as a 0.25 m point cloud, trees and cables and houses by dense sampling of their surfaces.
const hit = createHit();
function brute(x, y, z, cap) {
  let b = cap * cap, kind = 'none';
  const st = cap > 60 ? 1 : 0.25;
  for (let dz = -cap; dz <= cap; dz += st) for (let dx = -cap; dx <= cap; dx += st) {
    if (dx * dx + dz * dz >= b) continue;
    const h = bare.ground(x + dx, z + dz), d = dx * dx + dz * dz + (h - y) ** 2;
    if (d < b) { b = d; kind = 'terrain'; }
  }
  for (let i = 0; i < n; i++) {
    const ex = Math.hypot(T.x[i] - x, T.z[i] - z); if (ex - T.radius[i] > Math.sqrt(b)) continue;
    for (let k = 0; k <= 200; k++) {
      const f = k / 200, rr = T.radius[i] * f, yy = T.y[i] + T.height[i] * (1 - 0.88 * f);
      const d = Math.min((ex - rr) ** 2 + (y - yy) ** 2, (Math.max(ex - T.radius[i] * f, 0)) ** 2 + (y - T.y[i] - T.height[i] * 0.12) ** 2);
      if (d < b) { b = d; kind = 'tree'; }
    }
  }
  for (let i = 0; i < cab.length; i += 7) for (let k = 0; k <= 400; k++) {
    const f = k / 400, d = (cab[i] + (cab[i + 3] - cab[i]) * f - x) ** 2 + (cab[i + 1] + (cab[i + 4] - cab[i + 1]) * f - y) ** 2 + (cab[i + 2] + (cab[i + 5] - cab[i + 2]) * f - z) ** 2;
    if (d < b) { b = d; kind = 'cable'; }
  }
  for (let i = 0; i < B.base.length; i++) for (let e = 0; e < 4; e++) for (let k = 0; k <= 60; k++) {
    const p = (B.start[i] + e) * 2, q = (B.start[i] + (e + 1) % 4) * 2, f = k / 60;
    const wx = B.points[p] + (B.points[q] - B.points[p]) * f - x, wz = B.points[p + 1] + (B.points[q + 1] - B.points[p + 1]) * f - z;
    const dy = y > B.top[i] ? y - B.top[i] : y < B.base[i] ? B.base[i] - y : 0, d = wx * wx + wz * wz + dy * dy;
    if (d < b) { b = d; kind = 'building'; }
  }
  return [Math.sqrt(b), kind];
}
let worst = 0, bad = 0, kinds = {};
t0 = performance.now();
for (let i = 0; i < 260; i++) {
  const x = -4000 + r() * 7000, z = -3700 + r() * 7400, g = bare.ground(x, z), cap = i % 5 ? 45 : 200, y = g + 0.5 + r() * r() * cap * 1.3;
  world.nearest(x, y, z, cap, hit);
  const [d, k] = brute(x, y, z, cap);
  const e = Math.abs(d - hit.dist);
  kinds[hit.kind] = (kinds[hit.kind] ?? 0) + 1;
  // Brute force samples a point cloud, so it may only be larger, and only by the sampling gap.
  if (hit.dist > 0 && hit.dist > d + 0.03 || (hit.dist > 0 && e > 0.5 && !(k === 'building' && y < 0))) { bad++; if (bad < 6) console.log('mismatch', { x, y, z, cap, d, k, ...hit }); }
  worst = Math.max(worst, e);
}
console.log('nearest vs brute force: 260 points, mismatches', bad, 'largest gap', worst.toFixed(3), 'm', kinds, (performance.now() - t0).toFixed(0), 'ms');

// Timing along a flight-like path at 60 Hz.
for (const [name, w] of [['ground only', bare], ['ground + 60k trees + houses + cables', world]]) for (const agl of [5, 40, 150, 260]) {
  let x = 1500, z = 2500, t = 0, count = 0, max = 0, h = 0.9;
  for (let i = 0; i < 6000; i++) {
    x += Math.sin(h) * 0.85 * -1; z += Math.cos(h) * -0.85; h += 0.002;
    if (Math.abs(x) > 3200 || Math.abs(z) > 3600) { x = 1500; z = 2500; }
    const y = bare.ground(x, z) + agl;
    const a = performance.now(); w.nearest(x, y, z, 250, hit); const b = performance.now() - a;
    t += b; count++; if (i > 500) max = Math.max(max, b);
  }
  console.log(name, 'agl', agl, 'm: mean', ((t / count) * 1000).toFixed(1), 'us, worst', (max * 1000).toFixed(0), 'us');
}

// Sweeps: shots at 90 m/s with 60 fps length, 1 s length and random directions must stop at or before the first surface.
let through = 0, hits = 0, late = 0;
for (let i = 0; i < 3000; i++) {
  const x = -3500 + r() * 6000, z = -3400 + r() * 6800, y = bare.ground(x, z) + 2 + r() * 60, a = r() * 6.283, e = r() * 2 - 1, c = Math.sqrt(1 - e * e), L = i % 3 ? 90 : 1.5;
  const bx = x + Math.cos(a) * c * L, by = y + e * L, bz = z + Math.sin(a) * c * L;
  if (world.nearest(x, y, z, 5, hit).dist < 0.6) continue;
  const t = world.sweep(x, y, z, bx, by, bz, 0.4, hit), kind = hit.kind;
  if (t < 1) hits++;
  // Walk the claimed free part in 5 cm steps: nothing may come closer than the sphere radius.
  for (let s = 0; s < t * L - 0.02; s += 0.05) { const f = s / L; if (world.nearest(x + (bx - x) * f, y + (by - y) * f, z + (bz - z) * f, 2, hit).dist < 0.36) { through++; console.log('passed', { x, y, z, bx, by, bz, t, s, L, dist: hit.dist, kind: hit.kind, ground: y + (by - y) * f - bare.ground(x + (bx - x) * f, z + (bz - z) * f) }); break; } }
  if (t < 1) { const f = Math.min(1, t + 0.03 / L); if (world.nearest(x + (bx - x) * f, y + (by - y) * f, z + (bz - z) * f, 2, hit).dist > 0.45) late++; }
}
console.log('sweep: 3000 shots,', hits, 'hits, passed through something:', through, ', stopped in free air:', late);
// Rays against fine marching.
let rayBad = 0; t0 = performance.now(); let tr = 0;
for (let i = 0; i < 1500; i++) {
  const x = -3500 + r() * 6000, z = -3400 + r() * 6800, y = bare.ground(x, z) + 5 + r() * 300, a = r() * 6.283, e = -r() * 0.6 + 0.15, c = Math.sqrt(1 - e * e);
  const d = [Math.cos(a) * c, e, Math.sin(a) * c];
  const q = performance.now(); const t = bare.raycast(x, y, z, ...d, 600); tr += performance.now() - q;
  let m = Infinity; for (let s = 0; s < 600; s += 0.2) if (y + d[1] * s <= bare.ground(x + d[0] * s, z + d[2] * s)) { m = s; break; }
  if (Math.abs((t > 600 ? 600 : t) - (m > 600 ? 600 : m)) > 1.2) rayBad++;
}
console.log('raycast: 1500 rays to 600 m, mismatches', rayBad, ', mean', ((tr / 1500) * 1000).toFixed(1), 'us');
if (bad || through || late || rayBad > 3) process.exitCode = 1;
