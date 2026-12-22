// A simulated person. Sees the world like a player: with a delay, coarse judgement and bad timing.
// Job: { seed, exit, weather, device: 'none'|'keys'|'mouse'|'pad', skill 0..1, fps }
import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import { flight } from '../fly.mjs';
import { ROOT } from '../load.mjs';
import { WEATHER } from './line.mjs';
const { rng, wrap } = await import('../../../../src/sim/math.ts');
const { keyRamp } = await import('../../../../src/sim/input.ts');
const exits = JSON.parse(readFileSync(join(ROOT, 'public/world/exits.json'), 'utf8'));

export function run({ seed, exit = 'jungfrau', weather = 'broken', device = 'keys', skill = 0.3, fps = 60, watch }, world) {
  const r = rng(seed), delay = 0.55 - 0.35 * skill, wobble = 0.35 * (1 - skill);
  let think = 0, want = { roll: 0, pull: 0 }, queue = [], held = { roll: 0, pitch: 0 }, until = 0, last = { t: 0 }, threw = false, flare = 3 + r() * 6;
  // Everybody can see where the valley is. Beginners steer roughly there.
  const goal = { x: -1900 + (r() - 0.5) * 300, z: -1700 + (r() - 0.5) * 2200 };
  const see = (sim) => {
    const s = sim.suit, v = Math.hypot(...s.vel), head = Math.atan2(s.vel[0], -s.vel[2]);
    // Free seconds ahead for a few headings, judged by eye: only to 6 seconds, with errors.
    const free = (off, down) => {
      const h = head + off, c = Math.hypot(s.vel[0], s.vel[2]);
      for (let t = 0.6; t < 6.5; t += 0.5) {
        const y = s.pos[1] + (s.vel[1] - down) * t;
        if (y - world.tops(s.pos[0] + Math.sin(h) * c * t, s.pos[2] - Math.cos(h) * c * t) < 8) return t;
      }
      return 7;
    };
    const ahead = free(0, 0), left = free(-0.6, 0), right = free(0.6, 0), noise = () => (r() - 0.5) * 2 * wobble;
    let turn = wrap(Math.atan2(goal.x - s.pos[0], -(goal.z - s.pos[2])) - head) * 0.9 + noise();
    // Over the goal: circle down.
    if (Math.hypot(goal.x - s.pos[0], goal.z - s.pos[2]) < 500) turn = 0.5 + noise();
    let pull = 0;
    if (ahead < 5) { turn = (right >= left ? 1 : -1) * (1.2 - ahead / 8) + noise(); pull = ahead < 3 ? 0.9 : 0.4; }
    else if (r() < 0.06) pull = -0.8 * r(); // dives for fun
    return { roll: Math.max(-1, Math.min(1, turn * 1.3)), pull: pull + noise() * 0.4 };
  };
  let min = 250, closest20 = 250;
  const res = flight(world, {
    exits, exit, weather: { ...WEATHER[weather], drift: [seed * 53, seed * 31] }, fps,
    control: (t, sim) => {
      if (device === 'none') return {};
      const st = sim.state;
      if (t > 3 && t >= think) { think = t + 0.25 + r() * 0.35; queue.push({ at: t + delay * (0.7 + 0.6 * r()), ...see(sim) }); }
      while (queue.length && queue[0].at <= t) { const q = queue.shift(); want = q; until = t + 0.3 + r() * 0.9; }
      const start = st.hint === 'deploy' && !threw && r() < 0.05 ? (threw = true) : false;
      if (st.phase === 'canopy' || st.phase === 'deploy') {
        const roll = Math.abs(want.roll) > 0.5 && st.agl > 25 ? Math.sign(want.roll) * 0.7 : 0;
        return { roll, pitch: st.agl < flare ? -1 : 0, rate: 7 };
      }
      if (device === 'keys') {
        // Keys are on or off, and beginners hold them too long.
        if (t < until) held = { roll: Math.abs(want.roll) > 0.3 ? Math.sign(want.roll) : 0, pitch: want.pull > 0.35 ? -1 : want.pull < -0.35 ? 1 : 0 };
        else held = { roll: 0, pitch: 0 };
        const since = last.roll === held.roll ? t - last.t : ((last = { roll: held.roll, t }), 0);
        return { roll: held.roll * keyRamp(since), pitch: held.pitch * 0.75, rate: 7, start };
      }
      if (device === 'pad') return { roll: want.roll + (r() - 0.5) * 0.15, pitch: -want.pull + (r() - 0.5) * 0.1, rate: 16, start };
      // Mouse: a swipe by the angle they want to turn, judged badly, then they watch what happens.
      if (want !== last.want) {
        last.want = want;
        const now = Math.atan2(sim.suit.vel[0], -sim.suit.vel[2]), asked = sim.pilot.aiming ? wrap(sim.pilot.toward - now) : 0;
        const wish = Math.max(-1.3, Math.min(1.3, want.roll * 0.85));
        last.swipe = { x: (wish - asked * (0.6 + 0.5 * r())) * (0.7 + 0.7 * r()), y: want.pull * 0.22 * (0.4 + r()), left: 0.25 };
      }
      const w = last.swipe;
      if (!w || w.left <= 0 || (Math.abs(w.x) < 0.12 && Math.abs(w.y) < 0.03)) return { rate: 7, start };
      const part = Math.min(w.left, 1 / fps) / 0.25;
      w.left -= 1 / fps;
      return { aimX: w.x * part, aimY: w.y * part, rate: 7, start };
    },
    onFrame: (s, sim) => { watch?.(s, sim); if (s.phase === 'flight') { min = Math.min(min, s.proximity); if (s.stats.airtime < 20) closest20 = Math.min(closest20, s.proximity); } },
  });
  const s = res.state, valley = s.pos[1] < 1250 && s.pos[0] < -1250 && s.pos[0] > -2750, bad = res.path.some((p) => p.some((v) => !Number.isFinite(v)));
  return {
    seed, exit, weather, device, end: res.end, time: res.time, km: s.stats.distance / 1000, drop: s.stats.verticalDrop, top: s.stats.maxSpeed * 3.6, valley, threw, on: res.sim.touched, bad,
    touch: res.events.find((e) => e.type === 'land' || e.type === 'impact')?.value, at: s.pos.map(Math.round), end2: s.canopy > 0 ? 'canopy' : 'suit', open: +res.sim.canopy.open.toFixed(2), since: +res.sim.canopy.time.toFixed(1), slope: Math.round(Math.acos(world.normal(s.pos[0], s.pos[2], 4, [0, 0, 0])[1]) * 57.3), phase0: res.events.some((e) => e.type === 'canopyOpen'),
  };
}
