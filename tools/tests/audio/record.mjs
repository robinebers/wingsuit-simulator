// Flies the real sim without a picture and writes every frame of its GameState, so that the sound engine can be judged on
// a true flight (tools/sfx/render.mjs --flight file). A few pilots with different nerves try, the liveliest landing wins.
//   node tools/tests/audio/record.mjs <out.json> [--weather id] [--line name] [--tries n]
import { writeFileSync, readFileSync } from 'node:fs';
import { join } from 'node:path';
import '../sim/ts.mjs';
import { flight, loadWorld } from '../sim/fly.mjs';
import { ROOT } from '../sim/load.mjs';

const args = process.argv.slice(2);
const option = (name, fallback) => (args.includes(`--${name}`) ? args[args.indexOf(`--${name}`) + 1] : fallback);
const out = args[0];
if (!out || out.startsWith('--')) throw new Error('usage: record.mjs <out.json> [--weather id] [--line name] [--tries n]');
const { createWeather } = await import('../../../src/game/weather.ts');
const { LINES } = await import('../../../src/sim/lines.ts');
const exits = JSON.parse(readFileSync(join(ROOT, 'public/world/exits.json'), 'utf8'));
const world = loadWorld();

/** Off the Jungfrau, down the Truemmelbach valley, out into the big one, along the west wall towards Lauterbrunnen. */
const COURSE = [[1750, 1500], [950, 550], [100, 50], [-1050, -480], [-1950, -760], [-2330, -1150], [-2330, -1700], [-2250, -2200], [-2060, -2650]];
const clamp = (x, a, b) => Math.min(b, Math.max(a, x));

function pilot(nerve, drift) {
  let next = 0;
  let thrown = false;
  return (t, sim) => {
    const s = sim.state;
    const [x, y, z] = s.pos;
    if (s.phase === 'exit' || t < 13) return {};
    while (next < COURSE.length - 1 && Math.hypot(COURSE[next][0] - x, COURSE[next][1] - z) < 220) next++;
    const tx = COURSE[next][0] + (next > 4 ? drift : 0);
    const tz = COURSE[next][1];
    const want = Math.atan2(tx - x, -(tz - z));
    const have = Math.atan2(s.vel[0], -s.vel[2]);
    let turn = Math.atan2(Math.sin(want - have), Math.cos(want - have));
    // Hold the gap this pilot dares to a wall beside them, and never less than that to the ground ahead.
    const r = [Math.cos(have), 0, Math.sin(have)];
    const side = s.proximityDir[0] * r[0] + s.proximityDir[2] * r[2];
    const gap = nerve * (1 + 0.5 * Math.sin(t * 0.9));
    if (s.proximity < 90) turn -= Math.sign(side) * clamp((gap - s.proximity) / gap, -0.35, 1.6) * Math.abs(side);
    const ahead = 4;
    let low = 1e9;
    for (let i = 1; i <= 5; i++) {
      const k = (i / 5) * ahead;
      low = Math.min(low, y + s.vel[1] * k - world.ground(x + s.vel[0] * k, z + s.vel[2] * k));
    }
    const dive = y > 2500 && t > 14 && t < 34 ? 0.55 : 0.1;
    const pitch = low < 35 + nerve ? -clamp((35 + nerve - low) / 60, 0, 1) : low > 260 ? dive : 0;
    if (s.phase === 'canopy') {
      const spare = s.agl - Math.hypot(-1950 - x, -2750 - z) / 2.4;
      return { roll: clamp(turn * 0.7 + (spare > 40 ? 0.5 : 0), -0.8, 0.8), pitch: s.agl < 7 ? -1 : 0, rate: 5 };
    }
    const home = z < -1900 && x < -1500;
    const start = !thrown && s.phase === 'flight' && y < 1500 && (s.agl < 150 || (home && s.agl < 400));
    thrown ||= start;
    return { roll: clamp(turn * 1.5, -1, 1), pitch, tuck: dive > 0.5 ? 0.8 : 0, rate: 7, start };
  };
}

const KEEP = ['phase', 'phaseTime', 'time', 'dt', 'timeScale', 'paused', 'airspeed', 'aoa', 'sideslip', 'bank', 'gLoad', 'pressure', 'canopy', 'agl', 'proximity', 'proximityKind', 'turbulence', 'inCloud', 'stall', 'sliding', 'canopyDamage', 'muted'];
const LISTS = ['pos', 'quat', 'vel', 'angVel', 'proximityDir', 'wind'];
const short = (v) => (typeof v === 'number' ? +v.toPrecision(6) : v);

function record(nerve, drift) {
  const weather = createWeather(option('weather', undefined));
  const frames = [];
  let sim;
  const options = {
    exits,
    lines: LINES,
    auto: option('line', undefined),
    control: pilot(nerve, drift),
    mode: 'helmet',
    max: 400,
    onFrame(s, theSim) {
      sim = theSim;
      weather.update(s, s.dt);
      const f = {};
      for (const k of KEEP) f[k] = short(s[k]);
      for (const k of LISTS) f[k] = Array.from(s[k], short);
      f.controls = { ...s.controls };
      f.camera = { mode: s.camera.mode, pos: s.camera.pos.map(short), quat: s.camera.quat.map(short), vel: s.camera.vel.map(short), shake: short(s.camera.shake), cut: s.camera.cut };
      f.weather = Object.fromEntries(Object.entries(s.weather).map(([k, v]) => [k, Array.isArray(v) ? v.map(short) : short(v)]));
      f.events = structuredClone(s.events);
      frames.push(f);
    },
  };
  const r = flight(world, options);
  // The recorder stops at touchdown. The world goes on for a while.
  const last = frames[frames.length - 1];
  for (let i = 1; i < 60 * 14; i++) frames.push({ ...last, phaseTime: last.phaseTime + i / 60, time: last.time + i / 60, events: [], airspeed: 0, vel: [0, 0, 0], canopy: Math.max(0, last.canopy - i / 90) });
  const misses = r.events.filter((e) => e.type === 'nearMiss').length;
  return { frames, end: r.end, seconds: r.time, misses, nerve, drift };
}

const tries = Number(option('tries', 12));
let best = null;
for (let i = 0; i < (option('line') ? 1 : tries); i++) {
  const f = record([14, 18, 24, 32, 44, 60][i % 6], [0, -40, 40, -80, 80][Math.floor(i / 6) % 5]);
  const hanging = f.frames.filter((s) => s.phase === 'canopy').length / 60;
  const score = (f.end === 'landed' ? 1000 : 0) + Math.min(hanging, 40) * 4 + 25 * Math.min(f.misses, 12);
  console.log(`nerve ${f.nerve} m, line ${f.drift}: ${f.end} after ${f.seconds.toFixed(0)} s, ${f.misses} near misses, ${hanging.toFixed(0)} s under canopy`);
  if (!best || score > best.score) best = { ...f, score };
}
writeFileSync(out, JSON.stringify({ fps: 60, frames: best.frames }));
const speeds = best.frames.map((f) => f.airspeed);
console.log(`kept nerve ${best.nerve}: ${best.end}, ${(best.frames.length / 60).toFixed(0)} s, up to ${(Math.max(...speeds) * 3.6).toFixed(0)} km/h, written to ${out}`);
process.exit(0);
