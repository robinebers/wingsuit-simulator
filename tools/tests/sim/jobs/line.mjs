// One scripted flight. Job: { line, weather name, drift }.
import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import { flight } from '../fly.mjs';
import { ROOT } from '../load.mjs';
const { LINES } = await import('../../../../src/sim/lines.ts');
const exits = JSON.parse(readFileSync(join(ROOT, 'public/world/exits.json'), 'utf8'));

export const WEATHER = {
  calm: { windSpeed: 0, gust: 0, storm: 0 },
  broken: {},
  sunny: { windFrom: 5.45, windSpeed: 15, gust: 0.75, storm: 0, cloudCover: 0.14 },
  snow: { windFrom: 5.76, windSpeed: 11, gust: 0.62, storm: 0.34, cloudCover: 0.84 },
  storm: { windFrom: 4.57, windSpeed: 18, gust: 1, storm: 1, cloudCover: 0.88 },
};

export function run({ name, weather, drift, fps = 60 }, world) {
  const line = LINES.find((l) => l.name === name);
  let off = 0, near = 250, nearAt = 0, load = 0, open = null, sum = 0, n = 0, close = 0, gust = 0;
  const r = flight(world, {
    exits, lines: LINES, auto: name, weather: { ...WEATHER[weather], drift }, fps,
    onFrame: (s, sim) => {
      if (s.phase === 'flight' && s.stats.airtime > 12) {
        if (!sim.auto.divert) off = Math.max(off, sim.auto.off);
        if (s.proximity < near) { near = s.proximity; nearAt = s.stats.airtime; }
        sum += s.proximity; n++; if (s.proximity < 40) close++;
        load = Math.max(load, s.gLoad);
        gust += s.turbulence;
      }
      if (s.phase === 'canopy' && !open) open = { t: s.stats.airtime, agl: s.agl };
    },
  });
  const touch = r.events.find((e) => e.type === 'land' || e.type === 'impact');
  return {
    name, weather, end: r.end, time: r.time, km: r.state.stats.distance / 1000, top: r.state.stats.maxSpeed * 3.6, off, near, nearAt, load, open, mean: sum / n, close: close / n, gust: gust / n,
    touch: touch?.value, on: r.sim.touched, spot: Math.hypot(r.state.pos[0] - line.land.x, r.state.pos[2] - line.land.z), divert: r.sim.auto?.divert?.name, at: r.state.pos.map(Math.round), path: r.path, cpu: r.cpu, worst: r.worst,
  };
}
