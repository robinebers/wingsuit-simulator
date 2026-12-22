// The weather formulas exist twice, in WGSL and in TypeScript. Runs both on the same points and compares.
//   node tools/tests/weather/twins.mjs
import { APP_OPTIONS, openApp } from '../../shot/lib/app.mjs';
import { green, note, overallTimeout, parseArgs, red, run } from '../../shot/lib/common.mjs';
import { lockShared } from '../../shot/lib/lock.mjs';

const o = parseArgs('node tools/tests/weather/twins.mjs', { ...APP_OPTIONS, only: { type: 'str', def: 'none', help: 'modules to load' } });

await run(async () => {
  await lockShared('weather twins');
  overallTimeout(o.timeout);
  const app = await openApp(o);
  const rows = await app.ev('twins', 60e3, async () => {
    const { engine: eng, state } = window.__wing;
    const { compose } = await import('/src/engine/wgsl.ts');
    const { precipitationAt, showerAt } = await import('/src/game/weather.ts');
    const { openWindAt, windAt, windGround } = await import('/src/game/wind.ts');
    const { sunDirection } = await import('/src/game/state.ts');
    const N = 4096;
    const at = new Float32Array(N * 4);
    let seed = 7;
    const r = () => ((seed = (Math.imul(seed, 1103515245) + 12345) >>> 0) >>> 8) / 16777216;
    for (let i = 0; i < N; i++) at.set([(r() - 0.5) * 9000 - 500, 700 + r() * 3600, (r() - 0.5) * 8000, 0], i * 4);
    // A third of the points hugs the ground, where the terrain matters.
    for (let i = 0; i < N; i += 3) at[i * 4 + 1] = eng.world.heightAt(at[i * 4], at[i * 4 + 2]) + r() * 60;
    const d = eng.device;
    const code = compose('shaders/weather.wgsl').code + `
      @group(1) @binding(0) var<storage, read> at: array<vec4f>;
      @group(1) @binding(1) var<storage, read_write> out: array<vec4f>;
      @compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id: vec3u) {
        let p = at[id.x].xyz;
        out[id.x * 3u] = vec4f(windAt(p, frame.time), precipitationAt(p));
        out[id.x * 3u + 1u] = vec4f(openWindAt(p, frame.time), showerAt(p.xz, frame.weather.drift));
        out[id.x * 3u + 2u] = vec4f(wxGround(p.xz), freshSnowAt(p, vec3f(0.0, 1.0, 0.0)));
      }`;
    const inBuf = eng.buffer('at', at, GPUBufferUsage.STORAGE);
    const outBuf = d.createBuffer({ size: N * 48, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
    const read = d.createBuffer({ size: N * 48, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    const layout = d.createBindGroupLayout({ entries: [{ binding: 0, visibility: 4, buffer: { type: 'read-only-storage' } }, { binding: 1, visibility: 4, buffer: { type: 'storage' } }] });
    const pipe = await d.createComputePipelineAsync({ layout: eng.pipelineLayout(eng.layouts.frame, layout), compute: { module: d.createShaderModule({ label: 'twins', code }) } });
    const group = d.createBindGroup({ layout, entries: [{ binding: 0, resource: { buffer: inBuf } }, { binding: 1, resource: { buffer: outBuf } }] });
    const ground = windGround(eng.world);
    const rows = [];
    for (const preset of ['sunny', 'flurries', 'snow', 'storm', 'clearing', 'golden']) {
      window.__wing.setWeather(preset);
      await window.__wing.step(1 / 60, 30);
      const w = structuredClone(state.weather);
      const e = d.createCommandEncoder();
      const p = e.beginComputePass();
      p.setPipeline(pipe); p.setBindGroup(0, eng.bind.frame); p.setBindGroup(1, group); p.dispatchWorkgroups(N / 64); p.end();
      e.copyBufferToBuffer(outBuf, 0, read, 0, N * 48);
      d.queue.submit([e.finish()]);
      await read.mapAsync(1);
      const g = new Float32Array(read.getMappedRange()).slice();
      read.unmap();
      const sun = sunDirection(state.sunAzimuth, state.sunElevation);
      const err = { wind: 0, open: 0, rain: 0, shower: 0 };
      const stat = { speed: 0, max: 0, up: 0, falling: 0 };
      const v = [0, 0, 0];
      for (let i = 0; i < N; i++) {
        const [x, y, z] = at.subarray(i * 4, i * 4 + 3);
        windAt(x, y, z, w, sun, ground, v);
        const a = g.subarray(i * 12, i * 12 + 12);
        err.wind = Math.max(err.wind, Math.hypot(v[0] - a[0], v[1] - a[1], v[2] - a[2]));
        const s = Math.hypot(...v);
        stat.speed += s / N; stat.max = Math.max(stat.max, s); stat.up = Math.max(stat.up, v[1]);
        openWindAt(x, y, z, state.time, w, v);
        err.open = Math.max(err.open, Math.hypot(v[0] - a[4], v[1] - a[5], v[2] - a[6]));
        const pr = precipitationAt(w, x, y, z);
        stat.falling += pr / N;
        err.rain = Math.max(err.rain, Math.abs(pr - a[3]));
        err.shower = Math.max(err.shower, Math.abs(showerAt(w, x, z) - a[7]));
      }
      rows.push({ preset, err, stat });
    }
    return rows;
  });
  let bad = 0;
  for (const { preset, err, stat } of rows) {
    const ok = err.wind < 0.05 * Math.max(stat.speed, 1) && err.open < 0.05 * Math.max(stat.speed, 1) && err.rain < 0.02 && err.shower < 0.02;
    if (!ok) bad++;
    console.log(`${ok ? green('ok') : red('!!')} ${preset.padEnd(9)} worst difference: wind ${err.wind.toFixed(4)}  open ${err.open.toFixed(4)} m/s, precipitation ${err.rain.toFixed(5)}  shower ${err.shower.toFixed(5)}   (wind mean ${stat.speed.toFixed(1)}, max ${stat.max.toFixed(1)}, up ${stat.up.toFixed(1)} m/s, precipitation mean ${stat.falling.toFixed(3)})`);
  }
  note('4096 points per preset between 700 and 4300 m, a third of them within 60 m of the ground');
  return (await app.finish()) || bad ? 1 : 0;
});
