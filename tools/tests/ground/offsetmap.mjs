// Picture of how far the drawn terrain lies above or below the height raster, per pixel of one view (red above, blue below,
// full colour at --range metres). Finds chunk borders and streaming gaps that swallow the grass.
//   node tools/tests/ground/offsetmap.mjs --at -2531,1726,1.7,8,-8 --out DIR
import path from 'node:path';
import { APP_OPTIONS, openApp } from '../../shot/lib/app.mjs';
import { outDir, overallTimeout, parseArgs, run } from '../../shot/lib/common.mjs';
import { writePng } from '../../shot/lib/img.mjs';
import { lockShared } from '../../shot/lib/lock.mjs';

const o = parseArgs('node tools/tests/ground/offsetmap.mjs --at x,z,agl,yaw,pitch', {
  at: { type: 'vec', len: 5, arg: 'x,z,agl,yaw,pitch', help: 'camera' }, range: { type: 'num', def: 0.3, arg: 'm', help: 'full colour' },
  frames: { type: 'num', def: 200, arg: 'n', help: 'frames to settle' }, out: { type: 'str', arg: 'dir', help: 'output' }, ...APP_OPTIONS,
});
await run(async () => {
  await lockShared('ground offset map');
  overallTimeout(o.timeout);
  const app = await openApp({ ...o, off: [o.off, 'ground,trees,buildings,pilot,life,water,weather'].filter(Boolean).join(',') });
  const r = await app.ev('map', 60e3, async ([x, z, agl, yaw, pitch], frames, range) => {
    const w = window.__wing, e = w.engine, y = e.world.heightAt(x, z) + agl, rad = Math.PI / 180;
    w.freeze(true);
    w.setCamera({ pos: [x, y, z], yaw, pitch, fovY: 65 });
    await w.step(1 / 60, frames);
    const [W, H] = e.renderSize, row = Math.ceil((W * 4) / 256) * 256;
    const b = e.device.createBuffer({ size: row * H, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    const c = e.device.createCommandEncoder();
    c.copyTextureToBuffer({ texture: e.targets.depth, aspect: 'depth-only' }, { buffer: b, bytesPerRow: row }, [W, H]);
    e.queue.submit([c.finish()]);
    await b.mapAsync(GPUMapMode.READ);
    const d = new Float32Array(b.getMappedRange()), out = new Uint8Array(W * H * 4), v = e.view ?? e['view'];
    const ty = Math.tan(32.5 * rad), tx = (ty * W) / H, bins = {};
    for (let j = 0; j < H; j++) for (let i = 0; i < W; i++) {
      const z0 = d[(j * row) / 4 + i], k = (j * W + i) * 4;
      out[k + 3] = 255;
      if (z0 <= 0) continue;
      const far = e.near / z0;
      if (far > 200) { out[k] = out[k + 1] = out[k + 2] = 40; continue; }
      const sx = ((i + 0.5) / W * 2 - 1) * tx * far, sy = (1 - (j + 0.5) / H * 2) * ty * far;
      const p = [0, 1, 2].map((a) => v.fwd[a] * far + v.right[a] * sx + v.up[a] * sy);
      const delta = p[1] + y - e.world.heightAt(x + p[0], z + p[2]);
      const t = Math.max(-1, Math.min(1, delta / range));
      out[k] = 128 + 127 * t; out[k + 2] = 128 - 127 * t; out[k + 1] = 128 - 100 * Math.abs(t);
      const m = Math.floor(Math.hypot(p[0], p[2]) / 4) * 4;
      (bins[m] ??= []).push(delta);
    }
    b.destroy();
    let s = '';
    for (let i = 0; i < out.length; i += 32768) s += String.fromCharCode(...out.subarray(i, i + 32768));
    const stat = Object.entries(bins).filter(([m]) => m < 80).map(([m, a]) => { a.sort((p, q) => p - q); return `${m} m: ${[0.02, 0.5, 0.98].map((q) => (a[Math.floor(q * (a.length - 1))] * 100).toFixed(0)).join(' / ')} cm`; });
    return { W, H, data: btoa(s), stat };
  }, o.at, o.frames, o.range);
  const file = path.join(outDir(o.out, 'shots'), 'offset.png');
  writePng(file, { w: r.W, h: r.H, data: Buffer.from(r.data, 'base64') });
  console.log(`${file}\n2 % / median / 98 % of (drawn - raster) by distance\n${r.stat.join('\n')}`);
  return app.finish();
});
