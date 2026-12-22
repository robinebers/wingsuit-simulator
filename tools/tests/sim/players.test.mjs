// Hundreds of simulated people: some do nothing, some are clumsy beginners on keys, mouse or gamepad.
import { runJobs } from './pool.mjs';
const jobs = [], per = Number(process.argv[2] ?? 40), pick = process.argv[4]?.split(',');
for (const exit of ['jungfrau', 'silberhorn', 'muerren']) for (const weather of ['calm', 'broken', 'sunny', 'snow', 'storm']) for (let k = 0; k < 4; k++) jobs.push({ seed: k + 1, exit, weather, device: 'none' });
for (const weather of pick ?? ['broken', 'sunny', 'storm']) for (const device of ['keys', 'mouse', 'pad']) for (let k = 0; k < per; k++) jobs.push({ seed: 100 + k, weather, device, skill: 0.2 + 0.4 * (k / per) });
const t0 = performance.now(), res = await runJobs(new URL('./jobs/player.mjs', import.meta.url), jobs), t = (performance.now() - t0) / 1000;
let failed = 0;
const check = (ok, text) => { if (!ok) failed++; console.log(ok ? '  ok  ' : '  FAIL', text); };
const q = (a, p) => a.slice().sort((x, y) => x - y)[Math.min(a.length - 1, Math.floor(p * a.length))];
console.log('Nobody at the controls (20 flights per exit):');
for (const exit of ['jungfrau', 'silberhorn', 'muerren']) {
  const a = res.filter((r) => r.device === 'none' && r.exit === exit).map((r) => r.time);
  check(Math.min(...a) > 20, `${exit}: shortest flight ${Math.min(...a).toFixed(0)} s, median ${q(a, 0.5).toFixed(0)} s, longest ${Math.max(...a).toFixed(0)} s`);
}
console.log('Clumsy beginners from the Jungfrau:');
for (const weather of pick ?? ['broken', 'sunny', 'storm']) for (const device of ['keys', 'mouse', 'pad']) {
  const a = res.filter((r) => r.device === device && r.weather === weather), v = a.filter((r) => r.valley), l = a.filter((r) => r.end === 'landed');
  const share = v.length / a.length;
  check(share >= (weather === 'storm' ? 0.3 : 0.6), `${weather.padEnd(6)} ${device.padEnd(5)} reach the valley ${(share * 100).toFixed(0)}%, land safely ${((l.length / a.length) * 100).toFixed(0)}%, median flight ${q(a.map((r) => r.time), 0.5).toFixed(0)} s, top speed ${q(a.map((r) => r.top), 0.5).toFixed(0)} km/h, ended on ${JSON.stringify(a.reduce((m, r) => ((m[r.end + ' ' + r.end2 + ' ' + r.on] = (m[r.end + ' ' + r.end2 + ' ' + r.on] ?? 0) + 1), m), {}))}`);
}
check(!res.some((r) => r.bad), 'no NaN in any trajectory');
console.log(`${jobs.length} flights, ${(res.reduce((a, r) => a + r.time, 0) / 3600).toFixed(1)} hours of airtime in ${t.toFixed(1)} s`);
if (process.argv[3]) for (const r of res.filter((r) => r.device !== 'none' && r.end === 'crashed').slice(0, 40)) console.log(`${r.device} ${r.weather} ${r.seed}: ${r.end2} on ${r.on} at (${r.at}) ${r.touch.toFixed(1)} m/s, slope ${r.slope}, canopy ${r.open} after ${r.since} s, threw ${r.threw}, flight ${r.time.toFixed(0)} s`);
process.exitCode = failed ? 1 : 0;
