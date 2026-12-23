// Lays the ring courses along the scripted lines, which are known to be clear of rock, trees and ropes, and swings them from side to side.
// usage: node write-rings.mjs        writes src/sim/rings.ts, rings.test.mjs flies them
import { writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { createHit, loadWorld, ROOT } from './load.mjs';
const { LINES } = await import('../../../src/sim/lines.ts');

/** The line `wall` drops too steeply for people. This one stays high and follows the cliffs down the valley. */
const CLIFFS = [
  [-2400, 1500, -1252], [-2290, 1468, -1290], [-2225, 1425, -1420], [-2195, 1380, -1590], [-2125, 1325, -1780], [-2010, 1270, -1950], [-1890, 1215, -2130],
  [-1800, 1162, -2330], [-1740, 1108, -2530], [-1700, 1055, -2730], [-1660, 1005, -2930], [-1620, 960, -3110],
];
/** Line, first ring, metres between rings, swing sideways and up, metres. */
const COURSES = { jungfrau: ['expert', 330, 185, 46, 22], silberhorn: ['slabs', 330, 180, 46, 22], muerren: [CLIFFS, 110, 150, 32, 14] };
const RADIUS = 15, ROOM = 5;

const world = loadWorld(true), hit = createHit();
const free = (p) => world.nearest(p[0], p[1], p[2], 90, hit).dist === undefined ? 90 : Math.min(90, hit.dist);
const sub = (a, b) => a.map((v, i) => v - b[i]), len = (a) => Math.hypot(...a), mix = (a, b, t) => a.map((v, i) => v + (b[i] - v) * t);
/** Least room on the straight way between two points. */
const way = (a, b) => { let least = 90; for (let t = 0; t <= 1; t += 0.04) least = Math.min(least, free(mix(a, b, t))); return least; };
const slope = (a, b) => Math.atan2(b[1] - a[1], Math.hypot(b[0] - a[0], b[2] - a[2])) * 57.3;

const out = {};
for (const [exit, [name, first, gap, wide, high]] of Object.entries(COURSES)) {
  const line = LINES.find((l) => l.name === name), p = line?.path ?? name.flat(), pts = [], s = [0];
  for (let i = 0; i < p.length; i += 3) pts.push(p.slice(i, i + 3));
  for (let i = 1; i < pts.length; i++) s.push(s[i - 1] + len(sub(pts[i], pts[i - 1])));
  const at = (d) => { let i = 1; while (i < s.length - 1 && s[i] < d) i++; return mix(pts[i - 1], pts[i], Math.min(1, (d - s[i - 1]) / (s[i] - s[i - 1]))); };
  const rings = [];
  let before = at(first - gap), k = 0;
  /** Ordinary, moving, gold, turbo and the last one, as in course.ts. */
  const kindOf = (i) => ({ 3: 3, 5: 1, 7: 2, 9: 1 })[i % 10] ?? 0;
  for (let d = first; d < (line ? line.deploy - 60 : s.at(-1)); d += gap * (0.92 + 0.16 * ((k * 0.618) % 1)), k++) {
    const c = at(d), t = sub(at(d + 15), at(d - 15)), h = Math.hypot(t[0], t[2]), side = [-t[2] / h, 0, t[0] / h];
    let best = null;
    for (const f of [1, 0.75, 0.5, 0.3, 0.15, 0]) for (const turn of [1, -1]) {
      const a = wide * f * Math.sin(k * 1.9 + 0.6) * turn, b = high * f * Math.sin(k * 1.27) * turn;
      const q = [c[0] + side[0] * a, c[1] + b, c[2] + side[2] * a], room = free(q), g = slope(before, q);
      if (room < RADIUS + ROOM && f > 0) continue;
      if (g > -3 || g < -48) continue;
      if (way(before, q) < 9 && f > 0) continue;
      const r = Math.max(8, Math.min(RADIUS, room - 3));
      best = { q, r, kind: kindOf(rings.length) };
      if (best.kind === 2) best.r = Math.min(r, 9.5);
      if (best.kind === 1) {
        // Swings as far as there is room on both sides, or not at all.
        const reach = [14, 11, 8].find((m) => [-1, 1].every((e) => free([q[0] + e * side[0] * m, q[1], q[2] + e * side[2] * m]) > r + 3));
        if (reach) best.sway = [side[0] * reach, 0, side[2] * reach];
        else best.kind = 0;
      }
      break;
    }
    if (!best) { console.log(exit, 'no place at', Math.round(d)); continue; }
    rings.push(best);
    before = best.q;
  }
  Object.assign(rings.at(-1), { kind: 4, sway: undefined });
  out[exit] = rings.map((r, i) => {
    const t = sub(rings[Math.min(i + 1, rings.length - 1)].q, rings[Math.max(i - 1, 0)].q), n = len(t);
    return [...r.q.map((v) => +v.toFixed(1)), ...t.map((v) => +(v / n).toFixed(3)), +r.r.toFixed(1), r.kind, ...(r.sway ?? []).map((v) => +v.toFixed(1))];
  });
  console.log(exit, out[exit].length, 'rings, agl', rings.map((r) => Math.round(r.q[1] - world.ground(r.q[0], r.q[2]))).join(' '), 'narrowest', Math.min(...out[exit].map((r) => r[6])), 'steepest', Math.min(...rings.slice(1).map((r, i) => slope(rings[i].q, r.q))).toFixed(0));
}
writeFileSync(join(ROOT, 'src/sim/rings.ts'), `/** Ring courses by exit: x, y, z, direction of flight, radius, kind and how far it swings (course.ts). Written by tools/tests/sim/write-rings.mjs. Do not edit by hand. */
export const RINGS: Readonly<Record<string, readonly (readonly number[])[]>> = {
${Object.entries(out).map(([id, r]) => `  ${id}: [\n${r.map((v) => `    [${v.join(', ')}],`).join('\n')}\n  ],`).join('\n')}
};
`);
