// Distribution of the four channels of the spray volume. If they are uniform, a threshold t covers exactly the share 1 - t.
//   node tools/tests/water/noise_stats.mjs
import { APP_OPTIONS, openApp } from '../../shot/lib/app.mjs';
import { overallTimeout, parseArgs, run } from '../../shot/lib/common.mjs';
const o = parseArgs('node tools/tests/water/noise_stats.mjs', { ...APP_OPTIONS });
await run(async () => {
  overallTimeout(60);
  o.page ??= '/tools/tests/water/view.html';
  const app = await openApp(o, {});
  const r = await app.ev('stats', 30e3, async () => {
    const eng = window.__wing.engine, tex = eng.modules.find((m) => m.name === 'water').parts.falls.volume, d = eng.device;
    const [w, h, n] = [tex.width, tex.height, tex.depthOrArrayLayers], row = Math.ceil((w * 4) / 256) * 256;
    const buf = d.createBuffer({ size: row * h * n, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    const e = d.createCommandEncoder(); e.copyTextureToBuffer({ texture: tex }, { buffer: buf, bytesPerRow: row, rowsPerImage: h }, [w, h, n]); d.queue.submit([e.finish()]);
    await buf.mapAsync(GPUMapMode.READ);
    const a = new Uint8Array(buf.getMappedRange()), hist = [0, 1, 2, 3].map(() => new Float64Array(256));
    for (let z = 0; z < n; z++) for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) { const i = (z * h + y) * row + x * 4; for (let c = 0; c < 4; c++) hist[c][a[i + c]]++; }
    return hist.map((q) => { const t = w * h * n; let s = 0, m = 0, v = 0; const pct = {}; const want = [1, 5, 10, 25, 50, 75, 90, 95, 99]; let k = 0;
      for (let i = 0; i < 256; i++) { m += (q[i] * i) / 255 / t; }
      for (let i = 0; i < 256; i++) { v += (q[i] * (i / 255 - m) ** 2) / t; s += q[i] / t; while (k < want.length && s >= want[k] / 100) pct['p' + want[k++]] = +(i / 255).toFixed(3); }
      return { mean: +m.toFixed(3), std: +Math.sqrt(v).toFixed(3), ...pct }; });
  });
  console.log('channel  ' + Object.keys(r[0]).map((k) => k.padStart(6)).join(' '));
  r.forEach((c, i) => console.log('   ' + 'rgba'[i] + '     ' + Object.values(c).map((v) => v.toFixed(3).padStart(6)).join(' ')));
  return app.finish();
});
