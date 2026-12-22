// Is the light calm? Sky light (irradiance) and haze between consecutive frames of the scripted flight, back-and-forth changes only.
//   node tools/tests/sky/calm.mjs [--at 44,60] [--dt 0.04]
import fs from 'node:fs';
import { done, openBench } from './bench.mjs';
const a = process.argv.slice(2);
const opt = (k, d) => { const i = a.indexOf(`--${k}`); return i < 0 ? d : a[i + 1]; };
const poses = JSON.parse(fs.readFileSync(new URL('./poses.json', import.meta.url)));
const b = await openBench({ query: `weather=${opt('weather', 'broken')}`, size: [640, 400] });
let bad = 0;
try {
  for (const at of opt('at', '44,60').split(',')) {
    const r = await b.ev(async (p, dt, at) => {
      const S = __sky, D = S.sky.debug, n = 24;
      S.set({ ...p, pos: p.pos.map((v, i) => v - p.vel[i] * dt * 60), sun: [128, 36], time: Number(at) });
      for (let i = 0; i < 60; i++) { S.tick(dt); if (i % 4 === 3) await S.device.queue.onSubmittedWorkDone(); }
      const sh = [], air = { 5: [], 15: [], 60: [] };
      for (let k = 0; k < n; k++) {
        S.tick(dt);
        const buf = S.device.createBuffer({ size: 144, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
        const e = S.device.createCommandEncoder(); e.copyBufferToBuffer(D.sh, 0, buf, 0, 144); S.device.queue.submit([e.finish()]);
        await buf.mapAsync(GPUMapMode.READ); sh.push(Array.from(new Float32Array(buf.getMappedRange()))); buf.destroy();
        for (const km of Object.keys(air)) air[km].push((await S.read(D.air, { z: Math.round(71 * Math.pow(km / 160, 0.25)) })).data);
      }
      // Mean and largest up-and-down step relative to the value itself, in percent.
      const jitter = (get, count) => {
        let sum = 0, max = 0, m = 0;
        for (let i = 0; i < count; i++) for (let k = 2; k < n; k++) {
          const x = get(k - 2, i), y = get(k - 1, i), z = get(k, i), d1 = y - x, d2 = z - y;
          const j = d1 * d2 < 0 ? (100 * Math.min(Math.abs(d1), Math.abs(d2))) / Math.max(Math.abs(y), 1e-3) : 0;
          sum += j; max = Math.max(max, j); m++;
        }
        return [sum / m, max];
      };
      const up = (v) => v[1] + v[5]; // green, horizontal surface: constant term plus y term
      const out = { 'sky light': jitter((k) => up(sh[k]), 1) };
      for (const [km, v] of Object.entries(air)) out[`haze ${km} km`] = jitter((k, i) => v[k][i * 4 + 1], v[0].length / 4);
      return out;
    }, poses[at], Number(opt('dt', '0.04')), at);
    for (const [k, [mean, max]] of Object.entries(r)) { if (mean > 0.15) bad++; console.log(`${at} s  ${k.padEnd(12)} up and down per frame: mean ${mean.toFixed(3)} %, worst ${max.toFixed(2)} %`); }
  }
} finally { await b.close(); }
done(bad || b.errors.length ? 1 : 0);
