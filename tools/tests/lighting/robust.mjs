// Extreme suns, every weather, high and low cameras: is every pixel of the light buffer finite, not negative and plausible?
// The resolve itself cannot write negative light, so negative pixels come from a pass after it (sky, transparent geometry).
//   node tools/tests/lighting/robust.mjs [--part 0/2]     (0/2 and 1/2 run half of the cases each, start both at once)
import { parseArgs, run, table } from '../../shot/lib/common.mjs';
import { viewsByName } from '../../shot/lib/views.mjs';
import { APP_OPTIONS, open } from './lib.mjs';

const o = parseArgs('node tools/tests/lighting/robust.mjs', { ...APP_OPTIONS, part: { type: 'str', def: '0/1', arg: 'i/n', help: 'share of the cases to run' } });
const CASES = [
  ['landing-meadow', 'sunny', 0, 1], ['landing-meadow', 'storm', 128, 36], ['landing-meadow', 'golden', 265, 0.4], ['landing-meadow', 'snow', 180, 45],
  ['valley-flight', 'sunny', 128, 89.5], ['valley-flight', 'broken', 90, 2], ['valley-flight', 'flurries', 270, 60], ['west-wall-15m', 'sunny', 45, 0.1],
  ['summit-n', 'sunny', 250, 3], ['summit-n', 'storm', 128, 20], ['jungfrau-exit', 'golden', 300, 6], ['above-clouds', 'broken', 128, 36],
  ['glacier-close', 'sunny', 200, 5], ['chalet-20m', 'clearing', 128, 70], ['down-1500m', 'sunny', 128, 36], ['into-sun', 'sunny', 255, 12],
];

await run(async () => {
  const [i, n] = o.part.split('/').map(Number);
  const app = await open({ ...o, name: 'lighting robust', size: [480, 310], query: 'off=sim&nosound' });
  const rows = [['view', 'weather', 'sun', 'mean', 'median', 'max kcd/m2', 'not finite', 'negative']];
  let bad = 0;
  for (const [view, weather, az, el] of CASES.filter((_, k) => k % n === i)) {
    await app.ev('weather', 10e3, (w) => window.__wing.setWeather(w, true), weather);
    const v = { ...viewsByName(view)[0], sun: [az, el] };
    await app.apply(v);
    await app.step(3);
    await app.apply(v);          // a preset may move the sun in its first frame
    await app.step(8);
    const r = await app.ev('reading', 20e3, async () => {
      const eng = window.__wing.engine, d = eng.device, t = eng.targets.hdr, row = Math.ceil(t.width * 8 / 256) * 256;
      const b = d.createBuffer({ size: row * t.height, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ }), e = d.createCommandEncoder();
      e.copyTextureToBuffer({ texture: t }, { buffer: b, bytesPerRow: row }, [t.width, t.height]); d.queue.submit([e.finish()]);
      await b.mapAsync(GPUMapMode.READ);
      const u = new Uint16Array(b.getMappedRange()), lum = []; let bad = 0, negative = 0;
      const half = (h) => { const x = (h >> 10) & 31, f = h & 1023; return (h & 0x8000 ? -1 : 1) * (x === 0 ? f * 2 ** -24 : x === 31 ? (f ? NaN : Infinity) : (1 + f / 1024) * 2 ** (x - 15)); };
      for (let y = 0; y < t.height; y++) for (let x = 0; x < t.width; x++) { const k = y * row / 2 + x * 4, c = [half(u[k]), half(u[k + 1]), half(u[k + 2])]; if (c.some((v) => !Number.isFinite(v))) { bad++; continue; } if (c.some((v) => v < 0)) { negative++; continue; } lum.push(0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]); }
      b.destroy(); lum.sort((a, b) => a - b);
      return { bad, negative, mean: lum.reduce((a, b) => a + b, 0) / lum.length, median: lum[lum.length >> 1], max: lum[lum.length - 1], sun: [window.__wing.state.sunAzimuth, window.__wing.state.sunElevation].map((a) => a * 180 / Math.PI) };
    });
    bad += r.bad + r.negative;
    rows.push([view, weather, r.sun.map((a) => +a.toFixed(1)).join(' / '), r.mean.toFixed(2), r.median.toFixed(3), r.max.toFixed(0), r.bad, r.negative]);
  }
  console.log(table(rows));
  return (await app.finish()) || (bad ? 1 : 0);
});
