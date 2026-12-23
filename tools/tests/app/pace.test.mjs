// Drives src/app/pace.ts with simulated GPUs and displays. node tools/tests/app/pace.test.mjs
import { Pace } from '../../../src/app/pace.ts';

let seed = 7;
const rand = () => ((seed = (Math.imul(seed, 1103515245) + 12345) >>> 0) >>> 8) / 16777216;
/** cost(t) = GPU ms at full scale and full clock, fixed = share that does not depend on resolution, clock = the GPU saves power, jitter = how late callbacks are, ms, hiccup = share of the beats without a callback. */
function simulate({ cost, fixed = 0.3, hz = 120, seconds = 60, timestamps = true, clock = true, full = 0.5, least = 0.25, round = 0.1, jitter = 0.2, hiccup = 0, keep }) {
  const p = new Pace({ full, least, keep }), beat = 1000 / hz, changes = [];
  let rhythm = 1, rhythms = 0, now = 0, done = 0, late = 0, slow = 0, frames = 0, flips = 0, dir = 0, queue = [], scales = 0, first = 0, sum = 0, uneven = 0;
  for (let b = 0; now < seconds * 1000; b++) {
    now += beat;
    if (rand() < hiccup) continue;
    if (done - now > beat) continue; // the page gets no callback while two frames are still under way
    const was = p.scale, dt = p.next(Math.round((now + rand() * jitter) / round) * round);
    while (queue.length > 3) { const ms = queue.shift(); if (timestamps) p.gpu(ms); }
    if (dt) {
      const t = now / 1000, real = cost(t) * (fixed + (1 - fixed) * (p.scale / full) ** 2) * (0.96 + 0.08 * rand()) + (rand() < 0.01 ? 2 : 0);
      // Clocked down to use about 80 % of the time when there is any to spare.
      queue.push(clock ? Math.max(real, Math.min(0.8 * p.every * beat, real * 1.7)) : real);
      done = Math.max(done, now) + real;
      if (t > 8) { if (frames) sum += dt; else first = now; if (p.every > 2) slow += dt; frames++; scales += p.scale; if (dt * 1000 > (p.every + 0.5) * beat) late++; else uneven = Math.max(uneven, Math.abs(dt * 1000 / beat - p.every)); }
    }
    if (p.every !== rhythm) { rhythm = p.every; if (now > 8000) rhythms++; }
    if (p.scale !== was) { const d = Math.sign(p.scale - was); if (now > 8000 && dir && d !== dir) flips++; dir = d; changes.push(`${(now / 1000).toFixed(1)}s ${was.toFixed(2)}>${p.scale.toFixed(2)}/${p.every}`); }
  }
  return { p, rhythms, changes, late: late / frames, slow: slow / sum, flips, mean: scales / frames, fps: hz / p.every, drift: sum * 1000 - (now - first), uneven };
}
const CASES = [
  ['M5 Max, 120 Hz', { cost: () => 4.2 }, (r) => r.fps === 120 && r.mean > 0.499 && r.late < 0.01],
  ['M5 Max, cost before', { cost: () => 6.6 }, (r) => r.fps === 120 && r.mean > 0.45 && r.late < 0.03],
  ['M3 Pro, 120 Hz', { cost: () => 9 }, (r) => r.fps === 120 && r.mean > 0.37 && r.late < 0.03],
  ['M1 Pro, 120 Hz', { cost: () => 14 }, (r) => r.fps === 60 && r.mean > 0.45 && r.late < 0.03],
  ['M1, 60 Hz', { cost: () => 30, hz: 60 }, (r) => r.fps === 30 && r.mean > 0.46 && r.late < 0.03],
  ['too slow for 60', { cost: () => 48, hz: 60 }, (r) => r.fps === 30 && r.late < 0.03],
  ['iPhone, 60 Hz', { cost: () => 15.5, hz: 60, full: 0.83, least: 0.5 }, (r) => r.fps === 60 && r.mean > 0.72 && r.late < 0.03],
  ['iPhone that gets warm', { cost: (t) => 13 + 8 * Math.min(1, t / 30), hz: 60, full: 0.83, least: 0.5 }, (r) => r.fps === 60 && r.late < 0.04],
  // What an iPhone reported: 60 only with half the pixels, and slower the hotter it gets.
  ['iPhone, recorded flight', { cost: (t) => 21 + 5 * Math.sin(t / 2.5) + 5 * Math.min(1, t / 60), clock: false, hz: 60, seconds: 120, full: 0.93, least: 0.466, round: 1, keep: 0.9 }, (r) => r.fps === 30 && r.rhythms <= 1 && r.mean > 0.8 && r.late < 0.02],
  ['the same at 120 Hz', { cost: (t) => 21 + 5 * Math.sin(t / 2.5) + 5 * Math.min(1, t / 60), clock: false, hz: 120, seconds: 120, full: 0.93, least: 0.466, round: 1, keep: 0.9 }, (r) => r.fps === 40 && r.rhythms <= 1 && r.mean > 0.7 && r.late < 0.02],
  ['phone that can do it', { cost: () => 13.5, hz: 60, full: 0.93, least: 0.466, round: 1, keep: 0.9 }, (r) => r.fps === 60 && r.rhythms === 0 && r.mean > 0.75],
  ['cost swings along the flight', { cost: (t) => 6.5 + 1.8 * Math.sin(t / 7), seconds: 180 }, (r) => r.fps === 120 && r.late < 0.04],
  ['sudden forest at 30 s', { cost: (t) => (t < 30 ? 4.4 : 9) }, (r) => r.fps === 120 && r.late < 0.04],
  ['Safari, whole milliseconds', { cost: () => 12, hz: 60, full: 0.83, least: 0.5, round: 1 }, (r) => r.fps === 60 && r.uneven < 0.03],
  ['Safari, 120 Hz', { cost: () => 5, round: 1 }, (r) => r.fps === 120 && r.uneven < 0.06],
  ['Safari, callbacks 9 ms late', { cost: () => 27, hz: 60, full: 1, least: 0.5, round: 1, jitter: 9 }, (r) => r.fps === 60 && r.mean > 0.57 && r.late < 0.01 && Math.abs(r.p.beat - 1000 / 60) < 0.2],
  ['Safari, 9 ms late, half as many pixels hardly help', { cost: () => 31, fixed: 0.55, hz: 60, full: 1, least: 0.5, round: 1, jitter: 9 }, (r) => r.fps === 30 && r.mean > 0.9 && r.late < 0.01],
  ['Safari, 120 Hz, callbacks 4 ms late', { cost: () => 5, round: 1, jitter: 4 }, (r) => r.fps === 120 && r.mean > 0.49 && r.late < 0.01 && Math.abs(r.p.beat - 1000 / 120) < 0.1],
  ['M5 Max, page misses 7 % of the beats', { cost: () => 5.5, hiccup: 0.07 }, (r) => r.fps === 120 && r.mean > 0.49],
  ['Safari on an M1, 10 % missed', { cost: () => 38, fixed: 0.5, hz: 60, full: 1, least: 0.68, round: 1, jitter: 9, hiccup: 0.1 }, (r) => r.fps === 30],
  ['Safari on an M1, 10 % missed, another program needs the GPU for 3 s', { cost: (t) => (t > 20 && t < 23 ? 70 : 34), fixed: 0.5, hz: 60, full: 1, least: 0.68, round: 1, jitter: 9, hiccup: 0.1 }, (r) => r.fps === 30],
  ['Safari on an M1 at its limit, others need the GPU for a second now and then', { cost: (t) => (t % 12 < 1 ? 60 : 36), fixed: 0.5, hz: 60, full: 1, least: 0.68, round: 1, jitter: 9 }, (r) => r.slow < 0.25],
  ['no GPU times, fast enough', { cost: () => 9, hz: 60, timestamps: false }, (r) => r.fps === 60 && r.mean > 0.49 && r.late < 0.01],
  ['no GPU times, too slow for 60', { cost: () => 40, hz: 60, timestamps: false }, (r) => r.fps === 30 && r.late < 0.05],
  ['full clock all the time', { cost: () => 8, clock: false }, (r) => r.fps === 120 && r.mean > 0.38 && r.late < 0.03],
];
let bad = 0;
for (const [name, o, ok] of CASES) {
  const r = simulate(o), good = ok(r) && r.flips <= 12 && Math.abs(r.drift) < 40;
  if (!good) bad++;
  console.log(`${good ? 'pass' : 'FAIL'}  ${name.padEnd(30)} ${r.fps} fps, scale ${r.p.scale.toFixed(2)} (mean ${r.mean.toFixed(3)}), late ${(r.late * 100).toFixed(1)}%, turns ${r.flips}, every third beat or fewer ${(r.slow * 100).toFixed(0)}% of the time, clock ${r.drift.toFixed(0)} ms off, steps within ${(r.uneven * 100).toFixed(1)}% of a beat, changes ${r.changes.length}: ${r.changes.slice(0, 6).join(', ')}`);
}
process.exit(bad ? 1 : 0);
