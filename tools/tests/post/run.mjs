// Test driver for src/render/post: scripted camera flights with exact time steps, parameter overrides, crops and metrics.
//   node tools/tests/post/run.mjs --help
import path from 'node:path';
import { openApp } from '../../shot/lib/app.mjs';
import { note, outDir, overallTimeout, parseArgs, run, table } from '../../shot/lib/common.mjs';
import { LIN, blit, contactSheet, newImage, writePng } from '../../shot/lib/img.mjs';
import { lockExclusive, lockShared } from '../../shot/lib/lock.mjs';
import { inpage } from './flight.js';

const USAGE = `
node tools/tests/post/run.mjs [options]

Flies a scripted path (see flight.js) and saves frames. Everything is deterministic: same options, same pictures.
  node tools/tests/post/run.mjs --path trees --grab 60 --crop 1200,1200,900,600
  node tools/tests/post/run.mjs --path wall --grab 40,41,42,43 --sheet
  node tools/tests/post/run.mjs --path pan --set "blur=0" --flicker 24
  node tools/tests/post/run.mjs --path valley --truth blur            compare motion blur with a real integral over time
  node tools/tests/post/run.mjs --path valley --truth sharp           compare upscaling with a supersampled still
  node tools/tests/post/run.mjs --path trees --perf                   GPU milliseconds per pass
`;
const o = parseArgs(USAGE, {
  path: { type: 'str', def: 'valley', arg: 'name', help: 'flight path from flight.js' },
  grab: { type: 'vec', def: [60], arg: 'f1,f2', help: 'frames to save' },
  fps: { type: 'num', def: 60, arg: 'n', help: 'frames per second of the simulation' },
  set: { type: 'str', arg: '"a=1,b=2"', help: 'post parameters (see defaults in src/render/post/index.ts)' },
  state: { type: 'str', arg: '"inCloud=1"', help: 'values forced into the game state, dots reach inside (weather.precipHere=1)' },
  glass: { type: 'str', arg: '"rain=1"', help: 'forces weather on the lens: rain, snow, mist, fog, speed' },
  objects: { type: 'str', arg: 'a,b', help: 'test objects: pilot, lines, trees, cables' },
  crop: { type: 'vec', len: 4, arg: 'x,y,w,h', help: 'also save this part, enlarged' },
  zoom: { type: 'num', def: 2, arg: 'n', help: 'enlargement of the crop' },
  sheet: { type: 'bool', def: false, help: 'contact sheet of all frames (or crops)' },
  flicker: { type: 'num', arg: 'n', help: 'measure the mean change per pixel over n consecutive frames after the last grab' },
  truth: { type: 'str', arg: 'blur|sharp', help: 'reference comparison at the last grabbed frame' },
  sweep: { type: 'str', arg: '"k=1,2;j=3,4"', help: 'with --truth: score these parameter values one after another' },
  samples: { type: 'num', def: 128, arg: 'n', help: 'samples for --truth' },
  perf: { type: 'bool', def: false, help: 'measure GPU time of all passes (takes the machine-wide lock)' },
  out: { type: 'str', arg: 'dir', help: 'output directory' },
  name: { type: 'str', arg: 'text', help: 'prefix of the files' },
  size: { type: 'size', def: [1728, 1117], arg: 'WxH', help: 'viewport in CSS pixels' },
  dpr: { type: 'num', def: 2, arg: 'n', help: 'device pixel ratio' },
  scale: { type: 'num', def: 0.5, arg: 'n', help: 'render scale' },
  only: { type: 'str', def: 'terrain,lighting,sky,post', arg: 'a,b', help: 'modules to load, "all" for everything' },
  query: { type: 'str', arg: '"a=1&b=2"', help: 'extra URL parameters' },
  sun: { type: 'vec', len: 2, arg: 'az,el', help: 'sun azimuth and elevation in degrees' },
  weather: { type: 'str', arg: 'id', help: 'weather preset' },
  rescale: { type: 'str', arg: 'frame:scale', help: 'change the render scale at a frame, as the quality controller does' },
  cut: { type: 'str', arg: 'frame:path', help: 'cut to another path at a frame' },
  timeout: { type: 'num', def: 280, arg: 's', help: 'give up after this many seconds' },
  'ready-timeout': { type: 'num', def: 90, arg: 's', help: 'how long the app may take to start' },
  warnings: { type: 'bool', def: false, help: 'print console warnings too' },
});
const pairs = (s) => Object.fromEntries((s ?? '').split(',').filter(Boolean).map((p) => { const [k, v] = p.split('='); return [k.trim(), Number.isFinite(Number(v)) ? Number(v) : v]; }));

export function crop(img, [x, y, w, h], zoom) {
  const out = newImage(w * zoom, h * zoom);
  for (let j = 0; j < h * zoom; j++) for (let i = 0; i < w * zoom; i++) {
    const s = (Math.min(img.h - 1, y + Math.floor(j / zoom)) * img.w + Math.min(img.w - 1, x + Math.floor(i / zoom))) * 4, d = (j * w * zoom + i) * 4;
    out.data[d] = img.data[s]; out.data[d + 1] = img.data[s + 1]; out.data[d + 2] = img.data[s + 2];
  }
  return out;
}
/** Peak signal to noise ratio in display values, and the same on an image blurred by 4 px (structure without pixel noise). */
function psnr(a, b) {
  let e = 0;
  for (let i = 0; i < a.data.length; i += 4) for (let k = 0; k < 3; k++) e += (a.data[i + k] - b.data[i + k]) ** 2;
  return 10 * Math.log10(255 ** 2 / (e / (a.w * a.h * 3)));
}
/** Mean absolute change of linear luminance between consecutive frames in percent of the mean luminance, and the worst 1 percent. */
function change(a, b) {
  const n = a.w * a.h, hist = new Uint32Array(1024);
  let sum = 0, level = 0;
  for (let i = 0; i < a.data.length; i += 4) {
    const la = 0.2126 * a.data[i] + 0.7152 * a.data[i + 1] + 0.0722 * a.data[i + 2], lb = 0.2126 * b.data[i] + 0.7152 * b.data[i + 1] + 0.0722 * b.data[i + 2];
    const d = Math.abs(la - lb);
    sum += d; level += LIN[la | 0];
    hist[Math.min(1023, Math.round(d * 4))]++;
  }
  let c = 0, p99 = 0;
  for (let v = 1023; v >= 0; v--) { c += hist[v]; if (c >= n * 0.01) { p99 = v / 4; break; } }
  return { mean: sum / n, p99 };
}

await run(async () => {
  if (o.perf) await lockExclusive('post perf'); else await lockShared('post test');
  overallTimeout(o.timeout);
  const dir = outDir(o.out, 'post');
  const query = new URLSearchParams(o.query ?? '');
  if (o.only !== 'all') query.set('only', o.only);
  if (o.objects) query.set('posttest', o.objects);
  query.set('off', [query.get('off'), 'sim'].filter(Boolean).join(','));
  query.set('nosound', '');
  const app = await openApp({ ...o, only: undefined, off: undefined, weather: undefined, query: query.toString() }, { uncapped: o.perf });
  await app.page.evaluate(`(${inpage})()`);
  const fly = (method, ...a) => app.ev(`flight.${method}`, 120e3, (m, args) => window.__flight[m](...args), method, a);
  await app.settle(20);
  await fly('begin', o.path, { fps: o.fps, params: pairs(o.set), state: pairs(o.state), glass: pairs(o.glass), sun: o.sun, weather: o.weather, cutAt: Number(o.cut?.split(':')[0] ?? -1), cutTo: o.cut?.split(':')[1], rescaleAt: Number(o.rescale?.split(':')[0] ?? -1), rescaleTo: Number(o.rescale?.split(':')[1] ?? 1) });

  const pre = o.name ? `${o.name}-` : '';
  const shots = [];
  const save = (name, img) => {
    const file = writePng(path.join(dir, `${pre}${name}.png`), img);
    console.log(file);
    let small = img;
    if (o.crop) { small = crop(img, o.crop, o.zoom); console.log(writePng(path.join(dir, `${pre}${name}-crop.png`), small)); }
    shots.push({ label: `${pre}${name}`, img: small });
    return img;
  };
  let at = 0, last;
  for (const f of [...o.grab].sort((a, b) => a - b)) {
    if (f > at) await fly('advance', f - at);
    at = f;
    last = save(`${o.path}-${String(f).padStart(3, '0')}`, await app.grab());
  }
  const tried = [];
  for (const part of (o.sweep ?? '').split(';').filter(Boolean)) {
    const [k, list] = part.split('=');
    const before = (await fly('params'))[k];
    for (const v of list.split(',').map(Number)) {
      await fly('again', { [k]: v });
      await fly('advance', at);
      tried.push({ name: `${k}=${v}`, img: await app.grab() });
    }
    await fly('again', { [k]: before });
    await fly('advance', at);
  }
  const info = await fly('info');
  note(JSON.stringify(info));

  if (o.flicker) {
    const rows = [];
    let a = last;
    for (let i = 0; i < o.flicker; i++) { await fly('advance', 1); const b = await app.grab(); rows.push(change(a, b)); a = b; }
    const avg = (k) => rows.reduce((s, r) => s + r[k], 0) / rows.length;
    console.log(`change per frame over ${o.flicker} frames: mean ${avg('mean').toFixed(3)} of 255, worst 1% of pixels ${avg('p99').toFixed(2)}`);
  }
  if (o.truth) {
    await fly('truth', o.truth, o.samples);
    const ref = save(`${o.path}-truth-${o.truth}`, await app.grab());
    for (const t of tried) console.log(`${t.name.padEnd(18)} ${psnr(t.img, ref).toFixed(2)} dB${o.crop ? `   crop ${psnr(crop(t.img, o.crop, 1), crop(ref, o.crop, 1)).toFixed(2)} dB` : ''}`);
    // Same picture again with amplified differences: mid grey is a perfect match.
    const diff = newImage(ref.w, ref.h);
    for (let i = 0; i < ref.data.length; i += 4) for (let k = 0; k < 3; k++) diff.data[i + k] = Math.max(0, Math.min(255, 128 + (last.data[i + k] - ref.data[i + k]) * 3));
    save(`${o.path}-difference`, diff);
    console.log(`PSNR against the reference: ${psnr(last, ref).toFixed(2)} dB${o.crop ? `, inside the crop ${psnr(crop(last, o.crop, 1), crop(ref, o.crop, 1)).toFixed(2)} dB` : ''}`);
  }
  if (o.perf) {
    const p = await fly('perf', 260);
    const rows = Object.entries(p.passes).sort((a, b) => b[1] - a[1]);
    const mine = rows.filter(([k]) => p.mine.includes(k));
    console.log(table([['pass', 'ms'], ...rows.map(([k, v]) => [(p.mine.includes(k) ? '* ' : '  ') + k, v.toFixed(3)])]));
    console.log(`post total ${mine.reduce((s, [, v]) => s + v, 0).toFixed(3)} ms, whole frame ${p.gpuMs.toFixed(2)} ms, CPU ${p.cpuMs.toFixed(2)} ms`);
  }
  if (o.sheet && shots.length) console.log(writePng(path.join(dir, `${pre}sheet.png`), contactSheet(shots)));
  return app.finish();
});
