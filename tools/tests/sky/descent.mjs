// Flies through the cloud layer frame by frame and writes a contact sheet plus the numbers that matter.
//   node tools/tests/sky/descent.mjs [--from x,y,z --to x,y,z --speed 62 --fps 60 --every 6 --shots 24 --skip seconds --tag name --query a=b]
import fs from 'node:fs';
import path from 'node:path';
import { done, openBench, OUT } from './bench.mjs';
import { decodePng, contactSheet, writePng } from '../../shot/lib/img.mjs';
const a = process.argv.slice(2);
const opt = (k, d) => { const i = a.indexOf(`--${k}`); return i < 0 ? d : a[i + 1]; };
const vec = (s) => s.split(',').map(Number);
const from = vec(opt('from', '620,3080,1720')), to = vec(opt('to', '-1500,2150,330'));
const speed = Number(opt('speed', 62)), fps = Number(opt('fps', 60)), every = Number(opt('every', 6)), shots = Number(opt('shots', 24)), skip = Number(opt('skip', 0)), tag = opt('tag', 'descent');
const d = to.map((v, i) => v - from[i]), len = Math.hypot(...d), vel = d.map((v) => (v / len) * speed);
const yaw = (Math.atan2(d[0], -d[2]) * 180) / Math.PI, pitch = (Math.asin(d[1] / len) * 180) / Math.PI;
const dir = path.join(OUT, tag);
fs.mkdirSync(dir, { recursive: true });
const b = await openBench({ query: opt('query', ''), size: vec(opt('size', '1152,744')) });
try {
  const start = from.map((v, i) => v + vel[i] * (skip - 0.5));
  await b.view({ pos: start, yaw: yaw + Number(opt('look', 0)), pitch: pitch + 6, fovY: 72, vel }, { frames: Math.round(fps * 0.5), dt: 1 / fps, sun: [128, 36] });
  const list = [];
  for (let i = 0; i < shots; i++) {
    await b.step(1 / fps, every);
    const file = path.join(dir, `${String(i).padStart(3, '0')}.png`);
    await b.page.screenshot({ path: file, optimizeForSpeed: true });
    const s = await b.ev(() => ({ pos: [...__sky.cam.pos], inCloud: __sky.state.inCloud }));
    const [c, up, down] = await b.hdr([[0.5, 0.5], [0.5, 0.1], [0.5, 0.9]], 6);
    const lum = (v) => 0.2126 * v[0] + 0.7152 * v[1] + 0.0722 * v[2];
    list.push({ img: decodePng(fs.readFileSync(file)), label: `${i}  ${(skip + ((i + 1) * every) / fps).toFixed(2)} s`, sub: `y ${s.pos[1].toFixed(0)}  cloud ${s.inCloud.toFixed(2)}  ${lum(up).toFixed(1)} / ${lum(c).toFixed(1)} / ${lum(down).toFixed(1)} kcd` });
  }
  const sheet = path.join(dir, 'sheet.png');
  writePng(sheet, contactSheet(list));
  console.log(sheet);
} finally { await b.close(); }
done(b.errors.length ? 1 : 0);
