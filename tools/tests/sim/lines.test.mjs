// Flies every scripted line with the real physics in five kinds of weather with three gust patterns each.
// usage: node lines.test.mjs [line,line|all] [tracks.json]
import { writeFileSync } from 'node:fs';
import { runJobs } from './pool.mjs';
import { WEATHER } from './jobs/line.mjs';
const { LINES } = await import('../../../src/sim/lines.ts');

const only = process.argv[2] && process.argv[2] !== 'all' ? process.argv[2].split(',') : LINES.map((l) => l.name), jobs = [];
for (const name of only) for (const weather of Object.keys(WEATHER)) for (let k = 0; k < (weather === 'calm' ? 1 : 3); k++) jobs.push({ name, weather, drift: [k * 137, k * 91] });
const t0 = performance.now(), res = await runJobs(new URL('./jobs/line.mjs', import.meta.url), jobs);
let failed = 0;
for (const r of res) {
  const ok = r.end === 'landed';
  if (!ok) failed++;
  console.log(`${ok ? 'ok  ' : 'FAIL'} ${r.name.padEnd(7)} ${r.weather.padEnd(6)} ${r.end.padEnd(7)} ${r.time.toFixed(0).padStart(3)} s ${r.km.toFixed(2)} km, top ${r.top.toFixed(0)} km/h, off ${r.off.toFixed(0)} m, closest ${r.near.toFixed(1)} m at ${r.nearAt.toFixed(0)} s, ` +
    `${(r.close * 100).toFixed(0)}% within 40 m, max ${r.load.toFixed(1)} g, canopy ${r.open ? r.open.agl.toFixed(0) + ' m' : '-'}, touch ${r.touch?.toFixed(1)} m/s on ${r.on}, ${r.spot.toFixed(0)} m from the spot${r.divert ? `, diverted to ${r.divert}` : ''}${ok ? '' : ' at ' + r.at}`);
}
if (process.argv[3]) writeFileSync(process.argv[3], JSON.stringify(res.filter((r, i) => !jobs[i].drift[0]).map((r) => ({ name: r.name, weather: r.weather, p: r.path }))));
console.log(`${jobs.length} flights in ${((performance.now() - t0) / 1000).toFixed(1)} s, ${failed ? failed + ' failed' : 'all landed'}, worst frame ${(Math.max(...res.map((r) => r.worst))).toFixed(2)} ms, mean ${(res.reduce((a, r) => a + r.cpu, 0) / res.length * 1000).toFixed(0)} us`);
process.exitCode = failed ? 1 : 0;
