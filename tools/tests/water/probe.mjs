// Prints what the falls next to a view are doing: table rows after the wind, light and clump sizes, read back from the GPU.
//   node tools/tests/water/probe.mjs --view valley --query "weather=sunny" [--fall 1]
import { APP_OPTIONS, openApp } from '../../shot/lib/app.mjs';
import { overallTimeout, parseArgs, run } from '../../shot/lib/common.mjs';
import { VIEWS } from './views.mjs';
const o = parseArgs('node tools/tests/water/probe.mjs', { view: { type: 'str', def: 'valley', help: 'view name' }, fall: { type: 'num', def: 1, help: 'fall id' }, ...APP_OPTIONS });
await run(async () => {
  overallTimeout(60);
  o.page ??= '/tools/tests/water/view.html';
  const app = await openApp(o, {});
  await app.apply(VIEWS[o.view]);
  await app.step(30);
  const r = await app.ev('probe', 30e3, async (id) => {
    const eng = window.__wing.engine, f = eng.modules.find((m) => m.name === 'water').parts.falls, d = eng.device;
    const slot = f.order.findIndex((q) => q.fall.id === id);
    if (slot < 0) return { slot, count: f.count };
    const read = async (make, size) => { const b = d.createBuffer({ size, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ }); const e = d.createCommandEncoder(); make(e, b); d.queue.submit([e.finish()]); await b.mapAsync(GPUMapMode.READ); return new Float32Array(b.getMappedRange().slice(0)); };
    const layers = [];
    for (let l = 0; l < 4; l++) layers.push(await read((e, b) => e.copyTextureToBuffer({ texture: f.rows, origin: [0, (l * f.rows.height) / 4 + slot] }, { buffer: b, bytesPerRow: 2048 }, [128, 1, 1]), 2048));
    const wind = await read((e, b) => e.copyBufferToBuffer(f.swayBuf, (96 * 128 + slot) * 16, b, 0, 16), 16);
    const pick = [0, 4, 12, 30, 60, 80, 90, 110, 127];
    return { slot, count: f.count, dist: f.order[slot].dist, wind: [...wind], cam: window.__wing.state.camera.pos, rows: pick.map((i) => [i, ...layers.flatMap((a) => [...a.subarray(i * 4, i * 4 + 4)])]) };
  }, o.fall);
  if (!r.rows) { console.log(`fall ${o.fall} is not drawn (${r.count} falls are)`); return 1; }
  console.log(`slot ${r.slot} of ${r.count}, ${r.dist.toFixed(0)} m away, wind ${r.wind.map((v) => v.toFixed(2)).join(' ')}`);
  console.log('row   abs x    abs z  radius   time |  sigma   fell  mist dx  mist dz |  sun r    sun g    sun b  free | around r g b        speed');
  for (const q of r.rows) console.log(q.map((v, i) => (i === 0 ? String(v).padStart(3) : (i === 1 ? v + r.cam[0] : i === 2 ? v + r.cam[2] : v).toFixed(2).padStart(8))).join(' '));
  return app.finish();
});
