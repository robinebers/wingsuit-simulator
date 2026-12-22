// Drives the quality controller with simulated GPUs. node tools/tests/post/quality.test.mjs
import { QualityController } from '../../../src/render/post/quality.ts';

let seed = 7;
const rand = () => ((seed = (Math.imul(seed, 1103515245) + 12345) >>> 0) >>> 8) / 16777216;
/** cost(t) = GPU ms at scale 0.5, fixed = share that does not depend on resolution, hz = display. */
function simulate({ cost, fixed = 0.3, hz = 120, seconds = 90, timestamps = true, cuts = [], options }) {
  const q = new QualityController(options);
  let t = 0, smooth = 0, changes = [], missed = 0, frames = 0, flips = 0, dir = 0;
  while (t < seconds) {
    const ms = cost(t) * (fixed + (1 - fixed) * (q.scale / 0.5) ** 2) * (0.96 + 0.08 * rand()) + (rand() < 0.01 ? 3 : 0);
    const slot = 1000 / hz, interval = Math.max(1, Math.ceil(ms / slot - 0.02)) * slot;
    smooth = smooth ? smooth * 0.9 + ms * 0.1 : ms; // like the profiler
    t += interval / 1000; frames++;
    if (t > 12 && interval > 1000 / q.goal + 0.5) missed++;
    const cut = cuts.some((c) => t >= c && t < c + 0.02), was = q.scale;
    const s = q.update({ dt: interval / 1000, gpuMs: timestamps ? smooth : 0, cut });
    if (s !== was) { changes.push(`${t.toFixed(1)}s ${was.toFixed(2)}>${s.toFixed(2)}`); const d = Math.sign(s - was); if (dir && d !== dir) flips++; dir = d; }
  }
  return { q, changes, missed: missed / frames, flips };
}
const CASES = [
  ['M5 Max, light scene, 120 Hz', { cost: () => 4.6 }, (r) => r.q.goal === 120 && r.q.scale >= 0.6 && r.missed < 0.03],
  ['M5 Max, real cost, 120 Hz', { cost: () => 6.9 }, (r) => r.q.goal === 120 && r.q.scale <= 0.55 && r.missed < 0.05],
  ['M3 Max, 60 fps goal', { cost: () => 11 }, (r) => r.q.goal === 60 && r.q.scale >= 0.55 && r.missed < 0.03],
  ['M3 Pro, too slow', { cost: () => 19 }, (r) => r.q.scale === 0.5 && r.changes.length <= 1],
  ['60 Hz monitor, fast GPU', { cost: () => 3, hz: 60 }, (r) => r.q.scale >= 0.95 && r.missed < 0.02],
  ['cost swings along the flight', { cost: (t) => 5.6 + 1.6 * Math.sin(t / 7), seconds: 180 }, (r) => r.changes.length <= 16 && r.missed < 0.08],
  ['sudden forest at 40 s', { cost: (t) => (t < 40 ? 4.4 : 7) }, (r) => r.q.goal === 120 && r.missed < 0.06],
  ['cuts every 10 s', { cost: () => 4.6, cuts: [10, 20, 30, 40] }, (r) => r.q.scale >= 0.6 && r.missed < 0.03],
  ['no timestamps, missing frames', { cost: () => 24, hz: 60, timestamps: false, options: { start: 1 } }, (r) => r.q.scale === 0.5],
];
let bad = 0;
for (const [name, o, ok] of CASES) {
  const r = simulate(o), good = ok(r) && r.flips <= 8;
  if (!good) bad++;
  console.log(`${good ? 'pass' : 'FAIL'}  ${name.padEnd(32)} goal ${r.q.goal} scale ${r.q.scale.toFixed(2)} missed ${(r.missed * 100).toFixed(1)}% share ${r.q.share.toFixed(2)} changes ${r.changes.length}: ${r.changes.slice(0, 7).join(', ')}`);
}
process.exit(bad ? 1 : 0);
