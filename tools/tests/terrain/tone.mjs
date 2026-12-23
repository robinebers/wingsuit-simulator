// Albedo and light of meadow and limestone as they reach the G-buffer and the lit image, in the real game.
//   node tools/tests/terrain/tone.mjs --view valley-south,muerren-air
import fs from 'node:fs';
import path from 'node:path';
import { APP_OPTIONS, openApp } from '../../shot/lib/app.mjs';
import { TOOLS, parseArgs, run } from '../../shot/lib/common.mjs';
import { lockShared } from '../../shot/lib/lock.mjs';
const o = parseArgs('node tools/tests/terrain/tone.mjs', { view: { type: 'str', def: 'valley-south,muerren-air,landing-meadow', help: 'views' }, ...APP_OPTIONS });
await run(async () => {
  await lockShared('terrain tone');
  const views = JSON.parse(fs.readFileSync(path.join(TOOLS, 'views.json'), 'utf8')).views;
  const app = await openApp({ ...o, query: o.query ?? 'weather=sunny', off: o.off ?? 'trees,buildings,pilot,life' });
  for (const name of o.view.split(',')) {
    await app.apply({ fov: 65, ...views[name] });
    await app.settle(20); await app.step(30);
    const r = await app.ev('tone', 60e3, async () => {
      const w = window.__wing, eng = w.engine, dev = eng.device, W = 400, H = 260;
      const m = dev.createShaderModule({ code: `
        @group(0) @binding(0) var a: texture_2d<f32>; @group(0) @binding(1) var d: texture_depth_2d; @group(0) @binding(2) var h: texture_2d<f32>;
        @group(0) @binding(3) var<storage, read_write> o: array<vec4f>;
        @compute @workgroup_size(4, 4) fn main(@builtin(global_invocation_id) i: vec3u) {
          if (i.x >= ${W}u || i.y >= ${H}u) { return; }
          let uv = (vec2f(i.xy) + 0.5) / vec2f(${W}.0, ${H}.0); let k = (i.y * ${W}u + i.x) * 2u;
          let p = vec2u(uv * vec2f(textureDimensions(d)));
          o[k] = vec4f(textureLoad(a, p, 0).rgb, textureLoad(d, p, 0)); o[k + 1u] = vec4f(textureLoad(h, vec2u(uv * vec2f(textureDimensions(h))), 0).rgb, 0.0);
        }` });
      const pipe = dev.createComputePipeline({ layout: 'auto', compute: { module: m } }), size = W * H * 32;
      const out = dev.createBuffer({ size, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC }), read = dev.createBuffer({ size, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
      const e = dev.createCommandEncoder(), p = e.beginComputePass(), T = eng.targets;
      p.setPipeline(pipe); p.setBindGroup(0, dev.createBindGroup({ layout: pipe.getBindGroupLayout(0), entries: [T.albedo.createView(), T.depth.createView(), T.hdr.createView(), { buffer: out }].map((resource, binding) => ({ binding, resource })) }));
      p.dispatchWorkgroups(W / 4, H / 4); p.end(); e.copyBufferToBuffer(out, 0, read, 0, size); dev.queue.submit([e.finish()]);
      await read.mapAsync(GPUMapMode.READ);
      const f = new Float32Array(read.getMappedRange()), v = eng.view, ty = Math.tan(v.fovY / 2), tx = ty * v.aspect;
      const kinds = { meadow: [], rock: [] }, dim = LV(w);
      function LV(w) { return w.engine.world; }
      for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
        const k = (y * W + x) * 8, z = v.near / f[k + 3];
        if (!(f[k + 3] > 0) || z > 5000) continue;
        const a = ((x + 0.5) / W * 2 - 1) * tx, b = (1 - (y + 0.5) / H * 2) * ty, P = [0, 1, 2].map((i) => v.pos[i] + (v.fwd[i] + v.right[i] * a + v.up[i] * b) * z);
        const c = dim.classes[0], i = Math.floor(P[0] + 4608), j = Math.floor(P[2] + 4096);
        if (i < 4 || j < 4 || i > 8187 || j > 8187) continue;
        const slope = Math.hypot(dim.heightAt(P[0] + 3, P[2]) - dim.heightAt(P[0] - 3, P[2]), dim.heightAt(P[0], P[2] + 3) - dim.heightAt(P[0], P[2] - 3)) / 6;
        const n = [f[k], f[k + 1], f[k + 2], f[k + 4], f[k + 5], f[k + 6]];
        if (((c[(j * 8192 + i) >> 1] >> ((i & 1) * 4)) & 15) === 4 && slope < 0.5) kinds.meadow.push(n); else if (slope > 2.5 && P[1] < 2200) kinds.rock.push(n);
      }
      const lum = (n, o) => n[o] * 0.2126 + n[o + 1] * 0.7152 + n[o + 2] * 0.0722, q = (l, t) => { const s = [...l].sort((a, b) => a - b); return +(s[Math.floor(s.length * t)] ?? 0).toFixed(3); };
      const res = {};
      for (const [n, l] of Object.entries(kinds)) {
        res[n] = { points: l.length, albedo: [0, 1, 2].map((i) => q(l.map((x) => x[i]), 0.5)), albedoLum: q(l.map((x) => lum(x, 0)), 0.5), lit: q(l.map((x) => lum(x, 3)), 0.8) };
        if (n === 'rock') { const b = l.map((x) => x[2] / x[0]); res[n].cream = +(b.filter((x) => x < 0.86).length / l.length).toFixed(2); res[n].blueGrey = +(b.filter((x) => x > 1.06).length / l.length).toFixed(2); }
      }
      return res;
    });
    console.log(name, JSON.stringify(r));
  }
  return app.finish();
});
