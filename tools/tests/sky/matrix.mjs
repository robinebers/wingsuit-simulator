// Contact sheet of views against weather presets or sun positions, in one page load.
//   node tools/tests/sky/matrix.mjs --views exit,valley --presets clear,broken,storm --suns 128,36 --tag name --query live=terrain,lighting
import fs from 'node:fs';
import path from 'node:path';
import { done, openBench, VIEWS, OUT } from './bench.mjs';
import { decodePng, contactSheet, writePng } from '../../shot/lib/img.mjs';
const a = process.argv.slice(2);
const opt = (k, d) => { const i = a.indexOf(`--${k}`); return i < 0 ? d : a[i + 1]; };
const views = opt('views', 'exit,valley').split(','), presets = opt('presets', 'broken').split(',');
// "own" leaves the sun to the weather preset.
const suns = opt('suns', '128,36').split('/').map((s) => (s === 'own' ? null : s.split(',').map(Number))), tag = opt('tag', 'matrix');
const dir = path.join(OUT, tag);
fs.mkdirSync(dir, { recursive: true });
const b = await openBench({ query: opt('query', 'live=lighting'), size: opt('size', '1152,744').split(',').map(Number) });
try {
  const list = [];
  for (const preset of presets) for (const sun of suns) for (const v of views) {
    const view = { ...VIEWS[v] };
    if (view.yaw === 'sun') Object.assign(view, { yaw: sun?.[0] ?? 128, pitch: (sun?.[1] ?? 36) + (view.pitchOffset ?? 0) });
    if (opt('anti')) Object.assign(view, { yaw: (sun[0] + 180 + Number(opt('anti'))) % 360 });
    await b.view(view, { frames: Number(opt('frames', 50)), sun, preset, ...(opt('weather') ? { weather: JSON.parse(opt('weather')) } : {}) });
    const file = path.join(dir, `${preset}_${sun?.join('-') ?? 'own'}_${v}.png`);
    await b.shot(path.basename(file, '.png'), dir);
    const [mid] = await b.hdr([[0.5, 0.5]], 20);
    list.push({ img: decodePng(fs.readFileSync(file)), label: `${v} ${preset} ${sun?.join('/') ?? 'own sun'}`, sub: `centre ${(0.2126 * mid[0] + 0.7152 * mid[1] + 0.0722 * mid[2]).toFixed(1)} kcd` });
  }
  const sheet = path.join(dir, 'sheet.png');
  writePng(sheet, contactSheet(list, { cols: Number(opt('cols', views.length)) }));
  console.log(sheet);
} finally { await b.close(); }
done(b.errors.length ? 1 : 0);
