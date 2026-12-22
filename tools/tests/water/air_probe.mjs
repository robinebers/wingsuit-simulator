// What the air particles add to a picture. Every moment is rendered twice, with and without them, from the same state:
// how many of each kind, how many pixels change by more than 4 percent, and a picture of the difference (x4).
//   node tools/tests/water/air_probe.mjs [--views airvalley,airsnow] [--query "weather=sunny"] [--out dir]
import path from 'node:path';
import { APP_OPTIONS, gpuSession } from '../../shot/lib/app.mjs';
import { outDir, overallTimeout, parseArgs, run, table } from '../../shot/lib/common.mjs';
import { contactSheet, writePng } from '../../shot/lib/img.mjs';
import { VIEWS } from './views.mjs';
const o = parseArgs('node tools/tests/water/air_probe.mjs', {
  views: { type: 'str', def: 'airvalley,airsnow,meadow,inside', help: 'views' }, part: { type: 'str', def: 'air', help: 'part to switch off: air, plumes, drops ...' }, out: { type: 'str', arg: 'dir', help: 'output directory' }, ...APP_OPTIONS,
});
await run(async () => {
  overallTimeout(o.timeout);
  const dir = outDir(o.out, 'shots');
  const { app, result, error } = await gpuSession(o, {}, async (app) => {
    const all = [];
    for (const name of o.views.split(',')) {
      const v = VIEWS[name];
      await app.apply(v);
      await app.settle(15);
      all.push({ name, ...(await app.ev('probe', 60e3, async (view, part) => {
        const w = window.__wing, eng = w.engine, water = eng.modules.find((m) => m.name === 'water').parts, d = eng.device;
        const vel = view.vel ?? [0, 0, 0], N = 24;
        const place = (i) => { const s = i / 60; w.setCamera({ pos: view.pos.map((c, k) => c + vel[k] * s), yaw: view.yaw, pitch: view.pitch, fovY: view.fov }); w.state.camera.cut = false; };
        for (let i = 0; i < N; i++) { place(i); await w.step(1 / 60, 1); }
        const t = () => eng.targets.hdr, row = Math.ceil((t().width * 8) / 256) * 256;
        const half = (h) => { const x = (h >> 10) & 31, m = h & 1023; return x ? 2 ** (x - 15) * (1 + m / 1024) : (m / 1024) * 2 ** -14; };
        const grab = async () => {
          const b = d.createBuffer({ size: row * t().height, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
          const e = d.createCommandEncoder(); e.copyTextureToBuffer({ texture: t() }, { buffer: b, bytesPerRow: row }, [t().width, t().height]); d.queue.submit([e.finish()]);
          await b.mapAsync(GPUMapMode.READ); const u = new Uint16Array(b.getMappedRange()), out = new Float32Array(t().width * t().height);
          for (let y = 0; y < t().height; y++) for (let x = 0; x < t().width; x++) out[y * t().width + x] = half(u[(y * row) / 2 + x * 4 + 1]);
          b.unmap(); b.destroy(); return out;
        };
        // Same frame index, so the same jitter and noise, and the same camera of the frame before.
        place(N); await w.step(1 / 60, 1);
        const keep = { index: eng.index, prevPos: [...eng.prevPos], prevViewProj: eng.prevViewProj.slice(), prevJitter: [...eng.prevJitter] };
        place(N + 1); await w.step(1 / 60, 1); const full = await grab();
        Object.assign(eng, { index: keep.index, prevPos: keep.prevPos, prevJitter: keep.prevJitter }); eng.prevViewProj.set(keep.prevViewProj);
        water.off.add(part); eng.render(w.state); const bare = await grab(); water.off.delete(part);
        const W = t().width, H = t().height, px = new Uint8ClampedArray(W * H * 4);
        let mean = 0, n = 0;
        for (let i = 0; i < bare.length; i++) {
          mean += bare[i] / bare.length;
          const g = full[i] - bare[i], r = Math.abs(g) / (bare[i] + 0.05);
          if (r > 0.04) n++;
          const c = 4 * 255 * Math.min(r, 1) * 0.8; px[i * 4] = g < 0 ? c : c * 0.7; px[i * 4 + 1] = g > 0 ? c : 0; px[i * 4 + 2] = g > 0 ? c : 0; px[i * 4 + 3] = 255;
        }
        const cv = new OffscreenCanvas(W, H); cv.getContext('2d').putImageData(new ImageData(px, W, H), 0, 0);
        const png = new Uint8Array(await (await cv.convertToBlob()).arrayBuffer());
        let s = ''; for (let i = 0; i < png.length; i += 8192) s += String.fromCharCode(...png.subarray(i, i + 8192));
        return { counts: [...water.air.counts], plumes: water.air.plumes, mean, share: n / bare.length, speed: Math.hypot(...vel), png: btoa(s) };
      }, v, o.part)) });
    }
    return all;
  });
  const code = app.report();
  if (error) throw error;
  const { decodePng } = await import('../../shot/lib/img.mjs');
  const rows = [['view', 'grains', 'crystals', 'dust', 'insects', 'cloud', 'spray', 'plumes', 'mean kcd/m2', 'pixels changed', 'm/s']];
  const cells = result.map((r) => {
    rows.push([r.name, ...r.counts, r.plumes, r.mean.toFixed(2), `${(r.share * 100).toFixed(2)}%`, r.speed.toFixed(0)]);
    return { img: decodePng(Buffer.from(r.png, 'base64')), label: r.name, sub: `${o.part} x4` };
  });
  writePng(path.join(dir, 'difference.png'), contactSheet(cells));
  console.log(table(rows) + '\n' + path.join(dir, 'difference.png'));
  return code;
});
