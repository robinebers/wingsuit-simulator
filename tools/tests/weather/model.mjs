// Checks src/game/weather.ts without a browser: determinism, smoothness, what falls where, and a map of the showers.
//   node tools/tests/weather/model.mjs [--map out.png] [--story 0]
import { createWeather, precipitationAt } from '../../../src/game/weather.ts';
import { createGameState } from '../../../src/game/state.ts';
import { writePng } from '../../shot/lib/img.mjs';

const arg = (name, def) => { const i = process.argv.indexOf(`--${name}`); return i < 0 ? def : process.argv[i + 1]; };
const fail = [];
const check = (ok, text) => { if (!ok) fail.push(text); };

/** A typical flight: exit, down the glacier, through the deck, along the valley to the meadow. */
const ROUTE = [[0, 2270, 4080, 2580], [8, 2150, 3900, 2450], [45, 200, 3000, 1900], [80, -1500, 2200, 900], [110, -2300, 1600, 1000], [150, -2350, 1250, -900], [175, -2300, 1050, 300], [240, -2530, 900, 1700], [300, -2530, 895, 1700]];
const place = (t) => {
  let i = 0;
  while (i < ROUTE.length - 2 && t > ROUTE[i + 1][0]) i++;
  const [a, b] = [ROUTE[i], ROUTE[i + 1]];
  const k = Math.min(1, Math.max(0, (t - a[0]) / (b[0] - a[0])));
  return [1, 2, 3].map((j) => a[j] + (b[j] - a[j]) * k);
};

/** Largest change per second that nobody notices. Wind, cloud top and rain may surge before a strike. */
const LIMITS = { cloudCover: 0.05, storm: 0.06, cloudBase: 40, cloudTop: 700, cirrus: 0.03, haze: 0.08, fog: 0.04, precipitation: 0.09, freezingLevel: 45, freshSnow: 0.03, snowLine: 40, wetness: 0.05, windSpeed: 6, gust: 0.09, windFrom: 0.06, precipHere: 1.2 };

function fly(id, seconds, fps = 60, title = 5) {
  const w = createWeather(id);
  const s = createGameState();
  const rows = [];
  let last = null;
  const worst = {};
  let flashes = 0;
  const strikes = [];
  for (let f = 0; f < (title + seconds) * fps; f++) {
    const t = f / fps - title;
    s.phase = t < 0 ? 'title' : t < 4 ? 'exit' : 'flight';
    s.camera.pos = place(Math.max(t, 0));
    s.camera.cut = f === 0;
    s.dt = 1 / fps;
    w.update(s, 1 / fps);
    s.time += 1 / fps;
    flashes += s.events.length;
    for (const e of s.events) strikes.push({ t, range: Math.hypot(e.pos[0] - s.camera.pos[0], e.pos[2] - s.camera.pos[2]), ground: e.pos[1] <= s.weather.cloudBase });
    s.events.length = 0;
    const now = { ...s.weather, drift: undefined, lightningPos: undefined, preset: undefined };
    if (last) for (const k in now) if (typeof now[k] === 'number' && k !== 'lightning') worst[k] = Math.max(worst[k] ?? 0, Math.abs(now[k] - last[k]) * fps);
    last = now;
    if (f % fps === 0) rows.push({ ...now, t, preset: s.weather.preset });
  }
  return { rows, worst, flashes, strikes, state: s, controller: w };
}

const names = createWeather('broken').presets.map((p) => p.id);
console.log('preset      summit  midway  valley  meadow   snow  wet  lightning/5min');
for (const id of names) {
  const { rows, flashes } = fly(id, 300);
  const at = (t) => rows.find((r) => r.t >= t);
  console.log(id.padEnd(10), ...[0, 45, 110, 290].map((t) => at(t).precipHere.toFixed(2).padStart(7)), at(290).freshSnow.toFixed(2).padStart(7), at(290).wetness.toFixed(2).padStart(5), String(flashes).padStart(6));
}
console.log('\nauto   precipHere every 20 s of the flight');
for (let s = 0; s < 12; s++) {
  const { rows, flashes, worst } = fly(`auto:${s}`, 300);
  const line = rows.filter((r) => r.t >= 0 && r.t % 20 === 0).map((r) => Math.round(r.precipHere * 9)).join('');
  console.log(`seed ${String(s).padStart(2)}  ${line}  ${[...new Set(rows.map((r) => r.preset))].join(' > ')}  flashes ${flashes}`);
  // Per second: nobody may see a value move.
  const limits = LIMITS;
  for (const k in limits) check((worst[k] ?? 0) <= limits[k], `seed ${s}: ${k} moves by ${worst[k]?.toFixed(3)} per second`);
}
// Every preset can turn into every other one while somebody watches.
{
  const c = createWeather('broken'), s = createGameState();
  s.phase = 'title';
  s.camera.pos = [2270, 4080, 2580];
  c.update(s, 1 / 60);
  let last = null, slowest = 0;
  for (const from of names) for (const to of names) {
    if (from === to) continue;
    c.set(from, true);
    c.update(s, 1 / 60);
    c.set(to);
    last = null;
    for (let f = 0; f < 90 * 60; f++) {
      c.update(s, 1 / 60);
      s.events.length = 0;
      const now = { ...s.weather };
      if (last) for (const k in LIMITS) { const v = Math.abs(now[k] - last[k]) * 60; check(v <= LIMITS[k] * 2.2, `${from} to ${to}: ${k} moves by up to ${(LIMITS[k] * 2.2).toFixed(2)} per second and more`); }
      last = now;
    }
    const w = s.weather, goal = createWeather(to), g = createGameState();
    goal.update(g, 1 / 60);
    slowest = Math.max(slowest, Math.abs(w.cloudCover - g.weather.cloudCover));
  }
  console.log(`\npreset changes: all ${names.length * (names.length - 1)} pairs smooth, cloud cover within ${slowest.toFixed(2)} of the target after 90 s`);
}
// Lightning: long uneven quiet, a few clusters, mostly far away.
{
  const { strikes } = fly('storm', 1500);
  const gaps = strikes.slice(1).map((x, i) => x.t - strikes[i].t), quiet = gaps.filter((g) => g > 5);
  console.log(`\nstorm, 25 minutes: ${strikes.length} flashes, quiet ${Math.min(...quiet).toFixed(0)} to ${Math.max(...quiet).toFixed(0)} s, ${gaps.length - quiet.length} follow within 5 s, ${strikes.filter((x) => x.range < 1500).length} closer than 1.5 km, median ${(strikes.map((x) => x.range).sort((a, b) => a - b)[strikes.length >> 1] / 1000).toFixed(1)} km`);
  console.log('first five minutes:', strikes.filter((x) => x.t < 300).map((x) => `${x.t.toFixed(0)}s ${(x.range / 1000).toFixed(1)}km${x.ground ? '' : ' (cloud)'}`).join(', '));
  check(quiet.every((g) => g > 10 && g < 45), 'a pause between strikes is outside 10 to 45 s');
}

// The same seed gives the same weather, at any frame rate.
const a = fly('auto:1', 200), b = fly('auto:1', 200), c = fly('auto:1', 200, 120);
check(JSON.stringify(a.rows) === JSON.stringify(b.rows), 'two runs with one seed differ');
const drift = Math.hypot(a.state.weather.drift[0] - c.state.weather.drift[0], a.state.weather.drift[1] - c.state.weather.drift[1]);
check(drift < 8, `60 and 120 fps drift apart by ${drift.toFixed(1)} m after 200 s`);
check(Math.abs(a.flashes - c.flashes) <= 1, `lightning differs between frame rates: ${a.flashes} and ${c.flashes}`);

// Cost
const st = a.state.weather;
let sink = 0;
const t0 = performance.now();
for (let i = 0; i < 200000; i++) sink += precipitationAt({ ...st, precipitation: 0.8 }, i % 9000, 1500, (i * 7) % 9000);
console.log(`precipitationAt ${((performance.now() - t0) / 200000 * 1000).toFixed(2)} us`);

const map = arg('map');
if (map) {
  // 24 x 24 km around the valley, one panel per preset with showers, above: seen from the south as a section.
  const N = 480, panels = ['flurries', 'snow', 'storm', 'clearing'];
  const img = { w: N * panels.length, h: N + 200, data: new Uint8Array(N * panels.length * (N + 200) * 4) };
  panels.forEach((id, k) => {
    const s = createGameState();
    s.phase = 'title';
    createWeather(id).update(s, 1 / 60);
    const w = s.weather;
    const put = (x, y, v, tint) => { const i = (y * img.w + k * N + x) * 4; for (let c = 0; c < 3; c++) img.data[i + c] = Math.min(255, v * tint[c]); img.data[i + 3] = 255; };
    for (let y = 0; y < N; y++) for (let x = 0; x < N; x++) {
      const px = (x / N - 0.5) * 24000, pz = (y / N - 0.5) * 24000;
      const mark = [[2270, 2580], [-2530, 1700], [-2000, -3200]].some(([a, b]) => Math.hypot(px - a, pz - b) < 180);
      put(x, y, mark ? 255 : precipitationAt(w, px, 1400, pz) * 255, mark ? [1, 0.3, 0.2] : [0.8, 0.9, 1]);
    }
    for (let y = 0; y < 200; y++) for (let x = 0; x < N; x++) {
      const alt = 5500 - (y / 200) * 5000;
      put(x, N + y, precipitationAt(w, (x / N - 0.5) * 24000, alt, 0) * 255, Math.abs(alt - w.cloudBase) < 15 ? [0.5, 1, 0.5] : alt > w.freezingLevel ? [0.95, 0.97, 1] : [0.5, 0.7, 1]);
    }
    let wet = 0; for (let i = 0; i < 4000; i++) wet += precipitationAt(w, (i % 64) * 380 - 12000, 1400, Math.floor(i / 64) * 380 - 12000) > 0.05 ? 1 : 0;
    console.log(id, `it falls on ${(wet / 40).toFixed(0)} % of the ground`);
  });
  console.log(writePng(map, img));
}
if (fail.length) { console.error(`\n${fail.length} problems:\n  ${[...new Set(fail)].join('\n  ')}`); process.exit(1); }
console.log('ok');
