// Compares the GPU atmosphere with the 48-band spectral reference and with published clear-sky values.
//   $S/env/sky/bin/python -I tools/tests/sky/spectral.py table ref.json && node tools/tests/sky/physics.mjs ref.json
import fs from 'node:fs';
import { done, openBench } from './bench.mjs';
const ref = JSON.parse(fs.readFileSync(process.argv[2], 'utf8'));
const lum = (c) => 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2];
const b = await openBench({ size: [640, 400] });
let bad = 0;
const row = (...c) => console.log(c.map((x, i) => String(x).padStart(i ? 9 : 34)).join(' '));
try {
  const err = { sun: [], sky: [], diffuse: [] };
  for (const h of [850, 4100]) for (const el of [5, 15, 36, 60]) {
    await b.view({ pos: [-2300, h, 1000], yaw: 0, pitch: 60, fovY: 60 }, { frames: 60, sun: [180, el], weather: { cloudCover: 0, cirrus: 0, haze: 1, fog: 0, storm: 0 } });
    const s = ref.sun.find((r) => r.h === h && r.el === el);
    const views = ref.sky.filter((r) => r.h === h && r.el === el);
    // The sun stands in the south (+z), azimuths in the table count from the sun.
    const dirs = views.map((v) => { const e = (v.view * Math.PI) / 180, a = (v.az * Math.PI) / 180; return [Math.cos(e) * Math.sin(a), Math.sin(e), Math.cos(e) * Math.cos(a), 0]; });
    const [sun, up] = await b.ev(async (h) => [
      (await __sky.wgsl('fn f(v: vec4f) -> vec4f { return vec4f(sunLight(v.xyz), 1.0); }', [[-2300, h, 1000, 0]]))[0],
      (await __sky.wgsl('fn f(v: vec4f) -> vec4f { return vec4f(skyIrradiance(v.xyz), 1.0); }', [[0, 1, 0, 0]]))[0]], h);
    const sky = await b.ev((d) => __sky.wgsl('fn f(v: vec4f) -> vec4f { return vec4f(skyRadiance(v.xyz), 1.0); }', d), dirs);
    row(`sun ${el} deg at ${h} m, klux`, lum(sun).toFixed(1), s.klux.toFixed(1), `rgb ${sun.slice(0, 3).map((x) => x.toFixed(1))}`);
    row('sky on level ground, klux', lum(up).toFixed(2), s.diffuse_klux.toFixed(2), `rgb ${up.slice(0, 3).map((x) => x.toFixed(2))}`);
    err.sun.push(lum(sun) / s.klux - 1); err.diffuse.push(lum(up) / s.diffuse_klux - 1);
    views.forEach((v, i) => { const e = lum(sky[i]) / v.kcd - 1; err.sky.push(e); if (Math.abs(e) > 0.05) row(`  view ${v.view} az ${v.az}, kcd/m2`, lum(sky[i]).toFixed(3), v.kcd.toFixed(3), `${(e * 100).toFixed(1)} %`, `rgb ${sky[i].slice(0, 3).map((x) => x.toFixed(2))} ref ${v.rgb.map((x) => x.toFixed(2))}`); });
    if (h === 850 && el === 36) {
      // Kittler's formula for the zenith luminance of a clear sky, Linke turbidity 2.5 to 3.5.
      const z = [2.5, 3.5].map((t) => (1.34 * t - 3.46) * Math.tan((el * Math.PI) / 180) + 0.1 * t + 0.9);
      row('zenith, kcd/m2', lum(sky[views.findIndex((v) => v.view === 90)]).toFixed(2), `published ${z[0].toFixed(2)} to ${z[1].toFixed(2)}`);
    }
  }
  for (const [k, e] of Object.entries(err)) {
    const rms = Math.sqrt(e.reduce((a, x) => a + x * x, 0) / e.length), max = Math.max(...e.map(Math.abs)), limit = k === 'sun' ? 0.02 : 0.08;
    console.log(`${k}: rms error ${(rms * 100).toFixed(2)} %, worst ${(max * 100).toFixed(2)} % ${rms < limit ? 'ok' : 'TOO HIGH'}`);
    if (rms >= limit) bad++;
  }
} finally { await b.close(); }
done(bad || b.errors.length ? 1 : 0);
