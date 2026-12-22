// GPU time of applyWeather() alone: runs it over a real G-buffer, next to the same pass without it.
//   node tools/tests/weather/surface-cost.mjs
import { APP_OPTIONS, openApp } from '../../shot/lib/app.mjs';
import { overallTimeout, parseArgs, run, table } from '../../shot/lib/common.mjs';
import { lockExclusive } from '../../shot/lib/lock.mjs';
import { viewsByName } from '../../shot/lib/views.mjs';

const o = parseArgs('node tools/tests/weather/surface-cost.mjs', { ...APP_OPTIONS, off: { ...APP_OPTIONS.off, def: 'sim' } });
const HOLD = { dry: { freshSnow: 0, wetness: 0 }, 'snow and wet': { freshSnow: 1, wetness: 1, snowLine: 1500, freezingLevel: 1700 }, 'all snow': { freshSnow: 1, wetness: 1, snowLine: 400, freezingLevel: 500 } };

await run(async () => {
  await lockExclusive('weather surface cost');
  overallTimeout(o.timeout);
  const app = await openApp({ ...o, query: 'weather=snow' });
  const rows = [['view', 'weather', 'ms']];
  for (const view of ['valley-south', 'landing-meadow', 'jungfrau-exit', 'west-wall-15m']) {
    await app.apply(viewsByName(view)[0]);
    await app.settle(15);
    for (const [name, hold] of Object.entries(HOLD)) {
      await app.ev('hold', 5e3, (list) => { for (const [k, v] of Object.entries(list)) Object.defineProperty(window.__wing.state.weather, k, { get: () => v, set() {}, enumerable: true, configurable: true }); }, hold);
      await app.step(2);
      const ms = await app.ev('micro', 30e3, async () => {
        const eng = window.__wing.engine, d = eng.device;
        const { compose } = await import('/src/engine/wgsl.ts');
        const make = async (on) => {
          const code = compose('shaders/weather.wgsl').code + `
            @group(1) @binding(0) var gA: texture_2d<f32>; @group(1) @binding(1) var gN: texture_2d<f32>; @group(1) @binding(2) var gM: texture_2d<f32>;
            @group(1) @binding(3) var gD: texture_depth_2d; @group(1) @binding(4) var out_: texture_storage_2d<rgba16float, write>;
            @compute @workgroup_size(8, 8) fn main(@builtin(global_invocation_id) id: vec3u) {
              let px = id.xy; let depth = textureLoad(gD, px, 0);
              if (depth == 0.0) { return; }
              let rel = relFromDepth((vec2f(px) + 0.5) * frame.invRenderSize, depth);
              let a = textureLoad(gA, px, 0); let m = textureLoad(gM, px, 0);
              var s = Surface(a.rgb, octDecode(textureLoad(gN, px, 0).rg), m.r, a.a, shadeId(m), m.b, m.a, vec2f(0.0));
              ${on ? 'applyWeather(&s, rel + frame.camPos, length(rel));' : ''}
              textureStore(out_, px, vec4f(s.albedo * s.occlusion + s.normal, s.roughness + s.custom + f32(s.shade) + s.translucency));
            }`;
          return d.createComputePipelineAsync({ layout: eng.pipelineLayout(eng.layouts.frame, layout), compute: { module: d.createShaderModule({ label: 'micro', code }) } });
        };
        const T = (binding, sampleType = 'unfilterable-float') => ({ binding, visibility: 4, texture: { sampleType } });
        const layout = d.createBindGroupLayout({ entries: [T(0), T(1), T(2), T(3, 'depth'), { binding: 4, visibility: 4, storageTexture: { format: 'rgba16float' } }] });
        window.__micro ??= await Promise.all([make(false), make(true)]);
        const t = eng.targets, out = eng.texture('micro', eng.renderSize, 'rgba16float');
        const group = d.createBindGroup({ layout, entries: [t.albedo, t.normal, t.material, t.depth, out].map((x, binding) => ({ binding, resource: x.createView() })) });
        const N = 120, set = d.createQuerySet({ type: 'timestamp', count: N * 2 });
        const e = d.createCommandEncoder();
        for (let i = 0; i < N; i++) {
          const p = e.beginComputePass({ timestampWrites: { querySet: set, beginningOfPassWriteIndex: i * 2, endOfPassWriteIndex: i * 2 + 1 } });
          p.setPipeline(window.__micro[i & 1]); p.setBindGroup(0, eng.bind.frame); p.setBindGroup(1, group);
          p.dispatchWorkgroups(Math.ceil(eng.renderSize[0] / 8), Math.ceil(eng.renderSize[1] / 8)); p.end();
        }
        const a = d.createBuffer({ size: N * 16, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC }), b = d.createBuffer({ size: N * 16, usage: 9 });
        e.resolveQuerySet(set, 0, N * 2, a, 0); e.copyBufferToBuffer(a, 0, b, 0, N * 16); d.queue.submit([e.finish()]);
        await b.mapAsync(1);
        const q = [...new BigUint64Array(b.getMappedRange())], ms = [[], []];
        for (let i = 40; i < N; i++) ms[i & 1].push(Number(q[i * 2 + 1] - q[i * 2]) / 1e6);
        out.destroy(); set.destroy();
        return ms.map((l) => l.sort((x, y) => x - y)[l.length >> 1]);
      });
      rows.push([view, name, `${(ms[1] - ms[0]).toFixed(3)}  (${ms[1].toFixed(3)} - ${ms[0].toFixed(3)})`]);
    }
  }
  console.log(table(rows));
  return app.finish();
});
