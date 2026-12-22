// Do the clouds hold still from frame to frame? Flies through poses of the scripted flight and maps every place whose brightness
// jumps back and forth between consecutive frames. Clouds only, without the ground behind them.
//   node tools/tests/sky/flicker.mjs [--at 44,50,60] [--dt 0.0167 | 0.04 | mixed] [--tag name] [--weather broken]
import fs from 'node:fs';
import path from 'node:path';
import { done, openBench, OUT } from './bench.mjs';
import { writePng } from '../../shot/lib/img.mjs';
const a = process.argv.slice(2);
const opt = (k, d) => { const i = a.indexOf(`--${k}`); return i < 0 ? d : a[i + 1]; };
const poses = JSON.parse(fs.readFileSync(new URL('./poses.json', import.meta.url)));
const dts = opt('dt', '0.0167') === 'mixed' ? [0.012, 0.04, 0.017, 0.008, 0.033, 0.021, 0.04, 0.01] : [Number(opt('dt', '0.0167'))];
const tag = opt('tag', 'flicker');
const b = await openBench({ query: `weather=${opt('weather', 'broken')}`, size: [1728, 1080] });
let bad = 0;
console.log('source of the sky:', await b.ev(async () => { const t = await (await fetch('/src/render/sky/tiles.wgsl')).text(); return `${t.length} characters in tiles.wgsl, ${location.origin}`; }));
try {
  for (const at of opt('at', '44,50,60,70').split(',')) {
    const p = poses[at];
    const r = await b.ev(async (p, dts, at) => {
      const S = __sky, warm = 36, n = 12;
      const lead = Array.from({ length: warm }, (_, i) => dts[i % dts.length]).reduce((x, y) => x + y, 0);
      S.set({ ...p, pos: p.pos.map((v, i) => v - p.vel[i] * lead), sun: [128, 36], time: Number(at) });
      for (let i = 0; i < warm; i++) { S.tick(dts[i % dts.length]); if (i % 4 === 3) await S.device.queue.onSubmittedWorkDone(); }
      const f = [];
      let W = 0, H = 0;
      for (let i = 0; i < n; i++) { S.tick(dts[(warm + i) % dts.length]); const r = await S.cloudLuma(); W = r.W; H = r.H; f.push(r.out); }
      const heat = new Float32Array(W * H);
      for (let k = 2; k < n; k++) for (let i = 0; i < heat.length; i++) { const d1 = f[k - 1][i] - f[k - 2][i], d2 = f[k][i] - f[k - 1][i]; if (d1 * d2 < 0) heat[i] += Math.min(Math.abs(d1), Math.abs(d2)) / (n - 2); }
      let hot = 0, sum = 0, cloudy = 0;
      const plain = f[0][0] * 0 + 255 * Math.pow(1 - Math.exp(-2.5 / 9), 1 / 2.2);
      for (let i = 0; i < heat.length; i++) { sum += heat[i]; if (heat[i] > 4) hot++; if (Math.abs(f[n - 1][i] - plain) > 2) cloudy++; }
      // Whole blocks that blink: the mean of 12 x 12 pixels jumps up and down again (or the other way round) in three frames. Texture
      // that streams past changes too, but it does not come back.
      let block = 0;
      const B = 6;
      for (let y = 0; y + B <= H; y += B) for (let x = 0; x + B <= W; x += B) {
        const v = f.map((g) => { let m = 0; for (let j = 0; j < B; j++) for (let i = 0; i < B; i++) m += g[(y + j) * W + x + i]; return m / (B * B); });
        for (let k = 3; k < n; k++) { const d1 = v[k - 2] - v[k - 3], d2 = v[k - 1] - v[k - 2], d3 = v[k] - v[k - 1]; if (Math.min(Math.abs(d1), Math.abs(d2), Math.abs(d3)) > 4 && d1 * d2 < 0 && d2 * d3 < 0) block++; }
      }
      const enc = (v) => { let s = ''; const u = Uint8Array.from(v, (x) => Math.max(0, Math.min(255, x))); for (let i = 0; i < u.length; i += 8192) s += String.fromCharCode(...u.subarray(i, i + 8192)); return btoa(s); };
      return { W, H, mean: sum / Math.max(cloudy, 1), hot: (100 * hot) / Math.max(cloudy, 1), cloudy: (100 * cloudy) / heat.length, block: block / (n - 3), heat: enc(heat.map((v) => v * 16)), last: enc(f[n - 1]) };
    }, p, dts, at);
    const img = { w: r.W * 2 + 4, h: r.H, data: new Uint8Array((r.W * 2 + 4) * r.H * 4).fill(255) };
    const put = (b64, x0) => { const u = Buffer.from(b64, 'base64'); for (let y = 0; y < r.H; y++) for (let x = 0; x < r.W; x++) { const v = u[y * r.W + x], o = (y * img.w + x + x0) * 4; img.data[o] = img.data[o + 1] = img.data[o + 2] = v; } };
    put(r.last, 0); put(r.heat, r.W + 4);
    fs.mkdirSync(path.join(OUT, tag), { recursive: true });
    writePng(path.join(OUT, tag, `${at}.png`), img);
    if (r.block > 4 || r.hot > 1.5) bad++;
    console.log(`${at} s: cloud ${r.cloudy.toFixed(0)} % of the picture, flicker mean ${r.mean.toFixed(2)}, pixels over 4: ${r.hot.toFixed(2)} %, blinking blocks per frame ${r.block.toFixed(1)}`);
  }
} finally { await b.close(); }
done(bad || b.errors.length ? 1 : 0);
