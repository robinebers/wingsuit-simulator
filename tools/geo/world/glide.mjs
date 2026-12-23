// The best glides of the real simulation, without any ground: how high can somebody still be after so many metres?
//   node tools/geo/world/glide.mjs
// reach.py uses the numbers: metres flown : metres lost, for the wingsuit and for the parachute opened at once.
import '../../tests/sim/ts.mjs';

const { createSuit, stepSuit, stickCommand } = await import('../../../src/sim/wingsuit.ts');
const { createCanopy, stepCanopy } = await import('../../../src/sim/canopy.ts');
const { smoothstep, lerp, clamp } = await import('../../../src/sim/math.ts');
const { windAt } = await import('../../../src/game/wind.ts');

const STEP = 1 / 240;
const command = { alpha: 0, bank: 0, tuck: 0 };

/** One flight north with the wind from behind. `open` is the second at which the parachute opens, 0 for never. */
function fly(height, { pitch = 0, open = 0, brake = 0 }, windSpeed, gust) {
  const s = createSuit();
  s.pos = [0, height, 0];
  s.vel = [0, 1.1, -3.2];
  s.gammaSlow = -0.6;
  const weather = { windSpeed, windFrom: Math.PI, gust, storm: windSpeed > 12 ? 1 : 0, drift: [0, 0], cloudCover: 1 };
  const wind = [0, 0, 0];
  const track = [];
  let canopy = null, next = 0;
  for (let t = 0; s.pos[1] > 500 && t < 1500; t += STEP) {
    weather.drift[1] = -windSpeed * t;
    windAt(s.pos[0], s.pos[1], s.pos[2], weather, [0, 0.5, 0.5], () => -1e4, wind);
    // As the game does it: only half of what exceeds 8 m/s, and little wind in the first seconds.
    const f = Math.hypot(...wind);
    const k = (lerp(0.2, 0.65, smoothstep(2, 9, t)) + 0.35 * smoothstep(9, 24, t)) * (f > 8 ? (8 + (f - 8) * 0.5) / f : 1);
    const felt = wind.map((v) => v * k);
    if (open && t > open) {
      if (!canopy) {
        canopy = createCanopy();
        canopy.up = [0, 1, 0];
        canopy.heading = s.heading;
      }
      stepCanopy(canopy, s, -brake, clamp(-canopy.heading * 1.5 - canopy.turn * 0.6, -1, 1), felt, STEP);
    } else {
      const exit = { time: t < 15 ? t : -1 };
      const roll = t > 3 ? clamp(-2 * Math.atan2(s.vel[0], -s.vel[2]), -0.5, 0.5) : 0;
      stepSuit(s, stickCommand(s, { pitch: t > 12 ? -pitch : 0, roll, tuck: 0 }, exit, command), felt, 0, 1000, exit, STEP);
    }
    const far = Math.hypot(s.pos[0], s.pos[2]);
    if (far > next) {
      track.push([far, height - s.pos[1]]);
      next += 250;
    }
  }
  return { track, ratio: Math.hypot(s.pos[0], s.pos[2]) / (height - s.pos[1]) };
}

const best = (flights) => flights.reduce((a, b) => (b.ratio > a.ratio ? b : a));
const show = ({ track, ratio }) => `${ratio.toFixed(2)}  ${[1, 2, 4, 8, 16, 32, 40].filter((i) => track[i]).map((i) => track[i].map(Math.round).join(':')).join(' ')}`;

for (const [wind, gust] of [[0, 0], [8, 0.5], [16, 1], [22, 1]]) {
  for (const height of [4040, 3694, 1590]) {
    const suit = [0, 0.1, 0.2, 0.3, 0.4].map((pitch) => fly(height, { pitch }, wind, gust));
    const canopy = [1.6, 4, 10].flatMap((open) => [0, 0.2, 0.4, 0.6].map((brake) => fly(height, { open, brake }, wind, gust)));
    console.log(`wind ${wind} m/s from ${height} m:  suit ${show(best(suit))}  |  canopy ${show(best(canopy))}`);
  }
}
