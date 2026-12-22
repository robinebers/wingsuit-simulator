// Searches a box for places to jump from: somewhere to stand, and clear air along the start arc of the real flight model
// for three push-offs and five headings around the jump direction.
// usage: node find-exits.mjs x0 x1 z0 z1 minElevation maxElevation [maxStandSlopeDeg] [minHeading] [maxHeading] [count] [leastMargin] [slowestPush] [steepestBehindDeg]
// The last one asks for a real top edge: the ground behind the jumper may not rise more steeply than this.
import './ts.mjs';
import { loadWorld } from './load.mjs';
const { createSuit, stepSuit, stickCommand } = await import('../../../src/sim/wingsuit.ts');
const [x0, x1, z0, z1, lo, hi, slope = 36, h0 = 0, h1 = 350, count = 10, least = 0.8, push0 = 2.5, back = 89] = process.argv.slice(2).map(Number);
const w = loadWorld(), DEG = Math.PI / 180;
const arcs = [push0, push0 + 0.4, push0 + 0.8].map((push) => {
  const s = createSuit(), cmd = { alpha: 0, bank: 0, tuck: 0 }, out = [], e = { time: 0 };
  s.pos = [0, 3500, 0]; s.vel = [0, 1, -push]; s.gammaSlow = -0.6;
  for (let i = 0; i < 240 * 14; i++) {
    e.time += 1 / 240; stickCommand(s, { pitch: 0, roll: 0, tuck: 0 }, e, cmd); stepSuit(s, cmd, [0, 0, 0], 0, 500, e, 1 / 240);
    if (i > 130 && i % 16 === 0) out.push([-s.pos[2], 3500 - s.pos[1]]);
  }
  return out;
});
const res = [];
const sin = [], cos = [];
for (let h = 0; h < 360; h++) { sin.push(Math.sin(h * DEG)); cos.push(-Math.cos(h * DEG)); }
for (let z = z0; z <= z1; z++) for (let x = x0; x <= x1; x++) {
  const g = w.ground(x, z); if (g < lo || g > hi) continue;
  const n = w.normal(x, z, 1.2, [0, 0, 0]); if (n[1] < Math.cos(slope * DEG)) continue;
  for (let h = h0; h <= h1; h += 10) {
    let worst = 1e9;
    for (const off of [0, -12, 12]) {
      const k = (h + off + 360) % 360, sx = sin[k], cz = cos[k];
      for (const a of arcs) {
        // Needed clearance grows with the distance fallen: 1.2 m at the ledge to 25 m after 200 m.
        for (const [d, y] of a) { const c = (g + 0.98 - y - w.ground(x + sx * d, z + cz * d)) / (1.2 + 0.12 * y); if (c < worst) { worst = c; if (c < least) break; } }
        if (worst < least) break;
      }
      if (worst < least) break;
    }
    const a = h * DEG, up = Math.tan(back * DEG), rise = (m) => w.ground(x - Math.sin(a) * m, z + Math.cos(a) * m) - g;
    if (rise(6) > 6 * up || rise(14) > 14 * up || rise(30) > 30 * up) continue;
    if (worst >= least) res.push([worst, x, z, g, h, Math.acos(n[1]) / DEG]);
  }
}
res.sort((a, b) => b[0] - a[0]);
const kept = [];
for (const b of res) { if (kept.every((k) => Math.hypot(k[1] - b[1], k[2] - b[2]) > 15)) kept.push(b); if (kept.length >= count) break; }
console.log(`${res.length} clear starts`);
for (const [s, x, z, g, h, st] of kept) {
  const a = h * DEG, d = [5, 20, 60, 150, 400, 1000].map((m) => (g - w.ground(x + Math.sin(a) * m, z - Math.cos(a) * m)).toFixed(0));
  console.log(`margin ${s.toFixed(2)}  (${x}, ${z}) ${g.toFixed(0)} m  heading ${h}  stand ${st.toFixed(0)} deg  drop after 5/20/60/150/400/1000 m: ${d.join(' ')}`);
}
