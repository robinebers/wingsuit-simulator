// How far the drawn terrain lies above surfaceHeight(): reads the depth buffer straight down at a few spots.
//   node tools/tests/ground/offset.mjs --spots "-2531,1726;-4300,-2250"
import { APP_OPTIONS, openApp } from '../../shot/lib/app.mjs';
import { overallTimeout, parseArgs, run, table } from '../../shot/lib/common.mjs';
import { lockShared } from '../../shot/lib/lock.mjs';

const o = parseArgs('node tools/tests/ground/offset.mjs --spots ...', { spots: { type: 'str', arg: 'x,z;x,z', help: 'places' }, agl: { type: 'str', def: '2,10,40', arg: 'a,b', help: 'camera heights in metres' }, ...APP_OPTIONS });
await run(async () => {
  await lockShared('ground offset');
  overallTimeout(o.timeout);
  const app = await openApp({ ...o, off: [o.off, 'ground,trees,buildings,pilot,life,water,weather'].filter(Boolean).join(',') });
  const rows = [['spot', 'camera m', 'drawn - raster, cm (centre and around)']];
  for (const spot of o.spots.split(';')) for (const agl of o.agl.split(',').map(Number)) {
    const [x, z] = spot.split(',').map(Number);
    const r = await app.ev(spot, 30e3, async (x, z, agl) => {
      const w = window.__wing, e = w.engine, y = e.world.heightAt(x, z) + agl;
      w.freeze(true);
      w.setCamera({ pos: [x, y, z], yaw: 0, pitch: -89.99, fovY: 40 });
      await w.step(1 / 60, 90);
      const t = e.targets.depth, [W, H] = e.renderSize, row = Math.ceil((W * 4) / 256) * 256;
      const b = e.device.createBuffer({ size: row * H, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
      const c = e.device.createCommandEncoder();
      c.copyTextureToBuffer({ texture: t, aspect: 'depth-only' }, { buffer: b, bytesPerRow: row }, [W, H]);
      e.queue.submit([c.finish()]);
      await b.mapAsync(GPUMapMode.READ);
      const d = new Float32Array(b.getMappedRange());
      const out = [];
      for (const [fx, fy] of [[0, 0], [0.4, 0], [-0.4, 0], [0, 0.4], [0, -0.4], [0.3, 0.3]]) {
        const px = Math.round(W / 2 + fx * H), py = Math.round(H / 2 + fy * H);
        const far = e.near / d[(py * row) / 4 + px], k = (2 * far * Math.tan((20 * Math.PI) / 180)) / H; // metres per pixel at that depth
        const gx = x + (px + 0.5 - W / 2) * k, gz = z + (py + 0.5 - H / 2) * k;
        out.push(((y - far - e.world.heightAt(gx, gz)) * 100).toFixed(1));
      }
      b.destroy();
      return out.join('  ');
    }, x, z, agl);
    rows.push([spot, agl, r]);
  }
  console.log(table(rows));
  return app.finish();
});
