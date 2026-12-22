// How much light does a surface get in the sun and in the shade? Evaluates the public lighting functions on the GPU at real
// spots and prints klux. A clear day should give a white card 6 to 10 times more light in the sun than in open shade at 36
// degrees, more in deep valleys.
//   node tools/tests/lighting/irradiance.mjs [--sun 128,36] [--weather id]
import { parseArgs, run, table } from '../../shot/lib/common.mjs';
import { APP_OPTIONS, lum, open, QUERY } from './lib.mjs';

const o = parseArgs('node tools/tests/lighting/irradiance.mjs', { ...APP_OPTIONS, elevations: { type: 'vec', def: [8, 20, 36, 60], arg: 'a,b', help: 'sun elevations in degrees' }, weather: { type: 'str', arg: 'id', help: 'weather preset' } });

/** name, x, z, normal, height above ground. */
const SPOTS = [
  ['landing meadow, flat', -2531, 1726, [0, 1, 0], 0.5],
  ['valley floor, Lauterbrunnen', -2000, -2900, [0, 1, 0], 0.5],
  ['foot of the west wall, facing east', -2380, -270, [1, 0, 0], 2],
  ['foot of the east wall, facing west', -1420, -1626, [-1, 0, 0], 2],
  ['Muerren terrace, flat', -3250, 550, [0, 1, 0], 0.5],
  ['Jungfrau summit snow, flat', 2192, 2923, [0, 1, 0], 0.5],
  ['north flank snow, facing north', 1700, 1000, [0, 0.6, -0.8], 1],
  ['pilot 300 m up, belly', -2150, 700, [0, -1, 0], 300],
  ['pilot 300 m up, back', -2150, 700, [0, 1, 0], 300],
];

await run(async () => {
  const app = await open({ ...o, name: 'lighting irradiance', size: [640, 400], query: QUERY + (o.weather ? `&weather=${o.weather}` : '') });
  for (const el of o.sun ? [o.sun[1]] : o.elevations) {
    const az = o.sun?.[0] ?? 128;
    await app.apply({ pos: [-2150, 1199, 700], yaw: 6, pitch: -7, fov: 85, sun: [az, el] });
    await app.step(o.frames ?? 24);
    const res = await app.ev('evaluating', 30e3, async (spots) => {
      const eng = window.__wing.engine, d = eng.device;
      const { compose } = await import('/src/engine/wgsl.ts');
      const code = compose('shaders/light.wgsl', {}).code + `
        struct Spot { p: vec3f, a: f32, n: vec3f, b: f32 }
        struct Out { sun: vec3f, vis: f32, ambient: vec3f, sky: f32, around: vec3f, c: f32 }
        @group(2) @binding(0) var<storage, read> spots: array<Spot>;
        @group(2) @binding(1) var<storage, read_write> outs: array<Out>;
        @compute @workgroup_size(1) fn main(@builtin(global_invocation_id) id: vec3u) {
          let s = spots[id.x]; let n = normalize(s.n);
          let a = ltAround(s.p, n);
          outs[id.x] = Out(sunLight(s.p) * max(dot(n, frame.sunDir), 0.0), terrainSunVisibility(s.p + n * 3.0), ambientLight(s.p, n), ltSkyFraction(a.sky, n), a.radiance, 0.0);
        }`;
      const layout = d.createBindGroupLayout({ entries: [{ binding: 0, visibility: 4, buffer: { type: 'read-only-storage' } }, { binding: 1, visibility: 4, buffer: { type: 'storage' } }] });
      const pipe = await d.createComputePipelineAsync({ layout: eng.pipelineLayout(eng.layouts.frame, eng.layouts.light, layout), compute: { module: d.createShaderModule({ code }) } });
      const data = new Float32Array(spots.length * 8);
      spots.forEach(([, x, z, n, h], i) => data.set([x, eng.world.heightAt(x, z) + h, z, 0, ...n, 0], i * 8));
      const a = eng.buffer('spots', data, GPUBufferUsage.STORAGE), n = spots.length * 48;
      const b = d.createBuffer({ size: n, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC }), r = d.createBuffer({ size: n, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
      const e = d.createCommandEncoder(), p = e.beginComputePass();
      p.setPipeline(pipe); p.setBindGroup(0, eng.bind.frame); p.setBindGroup(1, eng.bind.light);
      p.setBindGroup(2, d.createBindGroup({ layout, entries: [{ binding: 0, resource: { buffer: a } }, { binding: 1, resource: { buffer: b } }] }));
      p.dispatchWorkgroups(spots.length); p.end();
      e.copyBufferToBuffer(b, 0, r, 0, n); d.queue.submit([e.finish()]);
      await r.mapAsync(GPUMapMode.READ);
      return [...new Float32Array(r.getMappedRange())];
    }, SPOTS);
    const f = (v, k = 1) => v.toFixed(k);
    console.log(`\nsun ${az} / ${el} degrees, illuminance in klux`);
    console.log(table([['spot', 'direct sun', 'lit', 'ambient', 'sky seen', 'blue/red', 'sun : shade'], ...SPOTS.map(([name], i) => {
      const v = res.slice(i * 12, i * 12 + 12), sun = lum(v), amb = lum(v.slice(4, 7));
      return [name, f(sun), f(v[3], 2), f(amb), f(v[7], 2), f(v[6] / v[4], 2), sun > 0.5 ? f((sun + amb) / amb) : '-'];
    })]));
  }
  return app.finish();
});
