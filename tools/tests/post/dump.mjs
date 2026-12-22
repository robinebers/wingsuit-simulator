// Saves the lit HDR image (kcd/m2, before post-processing) of named views as .npy, to develop exposure and grade offline.
//   node tools/tests/post/dump.mjs --view jungfrau-exit,valley-south --weather sunny --out dir
import fs from 'node:fs';
import path from 'node:path';
import { openApp } from '../../shot/lib/app.mjs';
import { note, outDir, overallTimeout, parseArgs, run } from '../../shot/lib/common.mjs';
import { writePng } from '../../shot/lib/img.mjs';
import { lockShared } from '../../shot/lib/lock.mjs';
import { viewsByName } from '../../shot/lib/views.mjs';

const o = parseArgs('node tools/tests/post/dump.mjs --view a,b [--weather id] [--out dir]', {
  view: { type: 'str', def: 'jungfrau-exit', arg: 'a,b', help: 'views from views.json, or name:x/y/z/yaw/pitch/fov' },
  weather: { type: 'str', arg: 'id', help: 'weather preset' },
  frames: { type: 'num', def: 30, arg: 'n', help: 'frames before the dump' },
  out: { type: 'str', arg: 'dir', help: 'output directory' },
  size: { type: 'size', def: [960, 620], arg: 'WxH', help: 'picture size' },
  dpr: { type: 'num', def: 1, arg: 'n', help: 'device pixel ratio' },
  scale: { type: 'num', def: 1, arg: 'n', help: 'render scale' },
  query: { type: 'str', arg: '"a=1&b=2"', help: 'extra URL parameters' },
  timeout: { type: 'num', def: 170, arg: 's', help: 'give up after this many seconds' },
  'ready-timeout': { type: 'num', def: 90, arg: 's', help: 'how long the app may take to start' },
  warnings: { type: 'bool', def: false, help: 'print console warnings too' },
});

/** Little-endian float32 .npy, h x w x 3. */
function npy(file, w, h, data) {
  let head = `{'descr': '<f4', 'fortran_order': False, 'shape': (${h}, ${w}, 3), }`;
  head += ' '.repeat(63 - ((10 + head.length) % 64)) + '\n';
  const pre = Buffer.alloc(10);
  pre.write('\x93NUMPY', 0, 'latin1'); pre[6] = 1; pre.writeUInt16LE(head.length, 8);
  fs.writeFileSync(file, Buffer.concat([pre, Buffer.from(head, 'latin1'), Buffer.from(data.buffer, data.byteOffset, data.byteLength)]));
}

await run(async () => {
  await lockShared('post dump');
  overallTimeout(o.timeout);
  const dir = outDir(o.out, 'post-dump');
  const app = await openApp(o);
  const custom = [], named = [];
  for (const v of o.view.split(',')) (v.includes(':') ? custom : named).push(v);
  const views = [...(named.length ? viewsByName(named.join(',')) : []), ...custom.map((c) => { const [name, p] = c.split(':'), n = p.split('/').map(Number); return { name, pos: n.slice(0, 3), yaw: n[3], pitch: n[4], fov: n[5] }; })];
  for (const v of views) {
    await app.apply({ ...v, phase: 'flight' });
    if (o.weather) await app.call('setWeather', o.weather, true);
    await app.settle(12);
    await app.step(o.frames);
    const r = await app.ev('reading the HDR image', 30e3, async () => {
      const eng = window.__wing.engine, t = eng.targets.hdr, row = Math.ceil((t.width * 8) / 256) * 256;
      const b = eng.device.createBuffer({ size: row * t.height, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
      const enc = eng.device.createCommandEncoder();
      enc.copyTextureToBuffer({ texture: t }, { buffer: b, bytesPerRow: row }, [t.width, t.height]);
      eng.queue.submit([enc.finish()]);
      await b.mapAsync(GPUMapMode.READ);
      const u = new Uint8Array(b.getMappedRange());
      let s = '';
      for (let i = 0; i < u.length; i += 32768) s += String.fromCharCode(...u.subarray(i, i + 32768));
      const st = window.__wing.state;
      return { w: t.width, h: t.height, row, data: btoa(s), info: await eng.modules.find((m) => m.name === 'post')?.inspect?.(eng), sun: [st.sunAzimuth, st.sunElevation], inCloud: st.inCloud };
    });
    const buf = Buffer.from(r.data, 'base64'), half = new Uint16Array(buf.buffer, buf.byteOffset, buf.length / 2), out = new Float32Array(r.w * r.h * 3);
    const f = (h) => { const e = (h >> 10) & 31, m = h & 1023, s = h & 0x8000 ? -1 : 1; return e === 0 ? (s * m) / 16777216 : e === 31 ? 65504 : s * 2 ** (e - 15) * (1 + m / 1024); };
    for (let y = 0; y < r.h; y++) for (let x = 0; x < r.w; x++) for (let k = 0; k < 3; k++) out[(y * r.w + x) * 3 + k] = f(half[(y * r.row) / 2 + x * 4 + k]);
    const name = o.weather ? `${v.name}-${o.weather}` : v.name;
    npy(path.join(dir, `${name}.npy`), r.w, r.h, out);
    writePng(path.join(dir, `${name}.png`), await app.grab());
    note(name, JSON.stringify({ exposure: r.info?.exposure, metered: r.info?.metered, sunColor: r.info?.sunColor, inCloud: r.inCloud }));
  }
  return app.finish();
});
