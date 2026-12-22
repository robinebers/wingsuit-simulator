// Plays the real game in real time, never steps and never waits for the GPU, and looks at the G-buffer of every presented frame:
//   holes      pixels below the horizon without any surface
//   stand-in   share of the most frequent exact albedo value (a flat replacement material would dominate it)
//   flips      points of the ground whose albedo changes and changes back within 3 frames. The same world point is looked up in the
//              older frames, so camera motion does not count, and neither do lighting, clouds and exposure.
// --fault leaves the terrain out of single frames and paints others grey, to prove that the test sees it. Sampling noise makes up to
// 0.9 % of the points look like flips, the planted fault reaches 17 to 33 %, the alarm is at 2 %.
// --load <n> adds real GPU work to every frame, so that the queue backs up like on a busy machine. --delay makes readbacks late.
//   node tools/tests/terrain/live.mjs --delay 400 --seconds 9 --query "auto=expert&weather=broken" --dpr 2
import fs from 'node:fs';
import path from 'node:path';
import { APP_OPTIONS, openApp } from '../../shot/lib/app.mjs';
import { S, parseArgs, run } from '../../shot/lib/common.mjs';
import { lockShared } from '../../shot/lib/lock.mjs';

const o = parseArgs('node tools/tests/terrain/live.mjs --delay 400', {
  delay: { type: 'num', def: 0, help: 'ms added to every readback' }, seconds: { type: 'num', def: 9, help: 'flight time to watch, from the jump' },
  load: { type: 'num', def: 0, help: 'extra GPU work per frame, 100 is roughly 15 ms' },
  fault: { type: 'bool', def: false, help: 'break single frames on purpose' },
  name: { type: 'str', def: 'live', help: 'prefix of saved pictures' }, ...APP_OPTIONS, dpr: { ...APP_OPTIONS.dpr, def: 2 },
});
await run(async () => {
  await lockShared('terrain live');
  const app = await openApp({ ...o, query: o.query ?? 'auto=expert&weather=broken&nosound=1' });
  const r = await app.ev('live', 90e3, async (delay, seconds, fault, load) => {
    const w = window.__wing, eng = w.engine, dev = eng.device;
    if (delay) {
      const map = GPUBuffer.prototype.mapAsync;
      GPUBuffer.prototype.mapAsync = async function (...a) { await map.apply(this, a); if (!this.__mine) await new Promise((r) => setTimeout(r, delay)); };
    }
    const W = 432, H = 270;
    if (load) {
      const m = dev.createShaderModule({ code: `@group(0) @binding(0) var<storage, read_write> b: array<f32>;
        @compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id: vec3u) { var x = f32(id.x) * 0.001 + b[id.x % 1024u]; for (var i = 0; i < 4000; i++) { x = sin(x * 1.01 + 0.3) * 1.7; } b[id.x % 1024u] = x; }` });
      const pipe = dev.createComputePipeline({ layout: 'auto', compute: { module: m } }), buf = dev.createBuffer({ size: 4096, usage: GPUBufferUsage.STORAGE });
      const bind = dev.createBindGroup({ layout: pipe.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: buf } }] });
      const burn = () => { const e = dev.createCommandEncoder(), p = e.beginComputePass(); p.setPipeline(pipe); p.setBindGroup(0, bind); p.dispatchWorkgroups(load * 100); p.end(); dev.queue.submit([e.finish()]); requestAnimationFrame(burn); };
      burn();
    }
    if (fault) {
      const m = eng.modules.find((x) => x.name === 'terrain'), draw = m.gbuffer;
      m.gbuffer = function (e, f, p) { if (f.index % 50 !== 0) draw.call(this, e, f, p); };
      const grey = dev.createShaderModule({ code: `@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f { return vec4f(vec2f(f32((i << 1u) & 2u), f32(i & 2u)) * 2.0 - 1.0, 0.0, 1.0); } @fragment fn fs() -> @location(0) vec4f { return vec4f(0.15, 0.15, 0.15, 1.0); }` });
      const paint = dev.createRenderPipeline({ layout: 'auto', vertex: { module: grey }, fragment: { module: grey, targets: [{ format: 'rgba8unorm-srgb' }] } });
      eng.modules.unshift({ name: 'fault', shade(e, f) {
        if (f.index % 50 !== 25) return;
        const q = f.encoder.beginRenderPass({ colorAttachments: [{ view: e.targets.albedo.createView(), loadOp: 'load', storeOp: 'store' }] });
        q.setPipeline(paint); q.setScissorRect(0, e.renderSize[1] >> 1, e.renderSize[0] >> 1, e.renderSize[1] >> 1); q.draw(3); q.end();
      } });
    }
    const module = dev.createShaderModule({ code: `
      @group(0) @binding(0) var depth: texture_depth_2d;
      @group(0) @binding(1) var albedo: texture_2d<f32>;
      @group(0) @binding(2) var<storage, read_write> out: array<vec2u>;
      @group(0) @binding(3) var<uniform> v: array<vec4f, 3>;
      @compute @workgroup_size(8, 8) fn main(@builtin(global_invocation_id) id: vec3u) {
        if (id.x >= ${W}u || id.y >= ${H}u) { return; }
        let uv = (vec2f(id.xy) + 0.5) / vec2f(${W}.0, ${H}.0);
        let p = vec2u(uv * vec2f(textureDimensions(depth)));
        let n = vec2f(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
        let d = normalize(v[2].xyz + v[0].xyz * n.x * v[0].w + v[1].xyz * n.y * v[1].w);
        let z = textureLoad(depth, p, 0);
        var kind = 1u;
        if (z == 0.0) { kind = select(0u, 2u, d.y < -0.07); }
        out[id.y * ${W}u + id.x] = vec2u((pack4x8unorm(textureLoad(albedo, p, 0)) & 0xffffffu) | (kind << 24u), bitcast<u32>(z));
      }` });
    const pipe = dev.createComputePipeline({ layout: 'auto', compute: { module } });
    const free = Array.from({ length: 24 }, () => {
      const read = dev.createBuffer({ size: W * H * 8, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
      read.__mine = true;
      return { out: dev.createBuffer({ size: W * H * 8, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC }), u: dev.createBuffer({ size: 48, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST }), read };
    });
    const flying = () => !['loading', 'title', 'countdown'].includes(w.state.phase);
    while (!flying()) await new Promise((r) => requestAnimationFrame(r));
    const t0 = performance.now(), frames = [], pending = [], pictures = [];
    let last = -1, skipped = 0;
    await new Promise((done) => {
      const tick = (now) => {
        const t = (now - t0) / 1000;
        if (t > seconds) return done();
        requestAnimationFrame(tick);
        if (eng.index === last) return;
        last = eng.index;
        const b = free.pop();
        if (!b) { skipped++; return; }
        const v = eng.view, ty = Math.tan(v.fovY / 2), T = eng.targets, s = { ...(window.__terrain ?? {}) };
        dev.queue.writeBuffer(b.u, 0, new Float32Array([...v.right, ty * v.aspect, ...v.up, ty, ...v.fwd, 0]));
        const e = dev.createCommandEncoder(), p = e.beginComputePass();
        p.setPipeline(pipe);
        p.setBindGroup(0, dev.createBindGroup({ layout: pipe.getBindGroupLayout(0), entries: [{ binding: 0, resource: T.depth.createView() }, { binding: 1, resource: T.albedo.createView() }, { binding: 2, resource: { buffer: b.out } }, { binding: 3, resource: { buffer: b.u } }] }));
        p.dispatchWorkgroups(Math.ceil(W / 8), Math.ceil(H / 8));
        p.end();
        e.copyBufferToBuffer(b.out, 0, b.read, 0, b.read.size);
        dev.queue.submit([e.finish()]);
        const f = { t, index: last, cam: { pos: [...v.pos], right: [...v.right], up: [...v.up], fwd: [...v.fwd], tx: ty * v.aspect, ty, near: v.near }, busy: s.busy, waits: s.waits, vMB: s.vertexMB, iMB: s.indexMB, pressure: s.pressure, thrift: s.thrift, missing: s.missing, wanted: s.wanted, chunks: s.chunks, reach: s.reach !== undefined ? s.reach : s.radius && s.range ? Math.min(...s.radius.map((r, k) => r / s.range[k])) : 0 };
        frames.push(f);
        // One picture every 0.4 s, kept only if that frame turns out to be bad.
        if (!pictures.length || t - pictures.at(-1).t > 0.4) pictures.push({ t, f, bmp: createImageBitmap(eng.canvas, { resizeWidth: 864, resizeHeight: 540, resizeQuality: 'medium' }) });
        pending.push(b.read.mapAsync(GPUMapMode.READ).then(() => { f.data = new Uint32Array(b.read.getMappedRange()).slice(); b.read.unmap(); free.push(b); }));
      };
      requestAnimationFrame(tick);
    });
    await Promise.all(pending);
    for (const f of frames) {
      const count = new Map();
      let holes = 0, ground = 0;
      f.color = new Float32Array(W * H * 3); f.z = new Float32Array(f.data.buffer.slice(0)).filter((_, i) => i & 1);
      for (let i = 0; i < W * H; i++) {
        const v = f.data[i * 2], k = v >>> 24;
        if (k === 2) holes++;
        if (k === 1) { ground++; const c = v & 0xffffff; count.set(c, (count.get(c) ?? 0) + 1); }
        f.color[i * 3] = v & 255; f.color[i * 3 + 1] = (v >> 8) & 255; f.color[i * 3 + 2] = (v >> 16) & 255;
      }
      let top = 0, value = 0;
      for (const [c, n] of count) if (n > top) { top = n; value = c; }
      f.holes = holes / (W * H); f.standIn = top / Math.max(ground, 1); f.value = [value & 255, (value >> 8) & 255, value >> 16];
      delete f.data;
    }
    // Mean colour and depth around a sample.
    const around = (f, x, y) => {
      if (x < 2 || y < 2 || x >= W - 2 || y >= H - 2) return null;
      const o = [0, 0, 0];
      for (let j = -2; j <= 2; j++) for (let i = -2; i <= 2; i++) { const k = ((y + j) * W + x + i) * 3; o[0] += f.color[k]; o[1] += f.color[k + 1]; o[2] += f.color[k + 2]; }
      return [o[0] / 25, o[1] / 25, o[2] / 25, f.cam.near / f.z[y * W + x]];
    };
    const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    /** The same point of the ground in an older frame, with its 8 neighbours. Null when it was hidden or outside. */
    const seen = (f, p) => {
      const c = f.cam, r = [p[0] - c.pos[0], p[1] - c.pos[1], p[2] - c.pos[2]], z = dot(r, c.fwd);
      if (z < 1) return null;
      const u = dot(r, c.right) / (z * c.tx) * 0.5 + 0.5, v = 0.5 - dot(r, c.up) / (z * c.ty) * 0.5;
      const x = Math.floor(u * W), y = Math.floor(v * H), list = [];
      for (let j = -1; j <= 1; j++) for (let i = -1; i <= 1; i++) { const q = around(f, x + i, y + j); if (q && Math.abs(q[3] - z) < z * 0.04) list.push(q); }
      return list.length > 5 ? list : null;
    };
    const far = (a, list) => Math.min(...list.map((b) => Math.abs(a[0] - b[0]) + Math.abs(a[1] - b[1]) + Math.abs(a[2] - b[2])));
    let flips = 0, tested = 0;
    for (let k = 3; k < frames.length; k++) {
      let n = 0, all = 0;
      const f = frames[k], c = f.cam;
      for (let y = 4; y < H - 4; y += 6) for (let x = 4; x < W - 4; x += 6) {
        if (!(f.z[y * W + x] > 0)) continue;
        const now = around(f, x, y), a = ((x + 0.5) / W * 2 - 1) * c.tx, b = (1 - (y + 0.5) / H * 2) * c.ty, z = now[3];
        const p = [0, 1, 2].map((i) => c.pos[i] + (c.fwd[i] + c.right[i] * a + c.up[i] * b) * z);
        const old = [1, 2, 3].map((d) => seen(frames[k - d], p));
        if (!old[0] || !old[1]) continue;
        all++;
        if (far(now, old[0]) > 30 && (far(now, old[1]) < 12 || (old[2] && far(now, old[2]) < 12))) n++;
      }
      f.flips = n / Math.max(all, 1); flips += n; tested += all;
    }
    for (const f of frames) { delete f.color; delete f.z; delete f.cam; }
    const saved = [];
    for (const p of pictures) if (p.f.holes > 0.002 || p.f.standIn > 0.05) {
      const bmp = await p.bmp, c = new OffscreenCanvas(864, 540); c.getContext('2d').drawImage(bmp, 0, 0);
      const u = new Uint8Array(await (await c.convertToBlob({ type: 'image/png' })).arrayBuffer());
      let s = ''; for (let i = 0; i < u.length; i += 8192) s += String.fromCharCode(...u.subarray(i, i + 8192));
      saved.push({ t: p.t, png: btoa(s) });
      if (saved.length === 4) break;
    }
    return { frames, flips, tested, skipped, saved, size: eng.renderSize };
  }, o.delay, o.seconds, o.fault, o.load);
  const f = r.frames, max = (k) => Math.max(...f.map((x) => x[k] ?? 0)), n = (g) => f.filter(g).length;
  const dt = f.slice(1).map((x, i) => (x.t - f[i].t) * 1000).sort((a, b) => a - b);
  const bad = n((x) => x.holes > 0.0005) + n((x) => x.standIn > 0.05) + n((x) => x.flips > 0.02);
  console.log(`${bad ? 'BAD ' : 'ok  '} load ${o.load}, delay ${o.delay} ms, ${r.size.join('x')}, ${f.length} frames, ${dt[dt.length >> 1]?.toFixed(1)} ms each (max ${dt.at(-1)?.toFixed(0)}), ${r.skipped} not seen`);
  console.log(`  holes: ${n((x) => x.holes > 0.0005)} frames, worst ${(max('holes') * 100).toFixed(2)} % of the picture`);
  console.log(`  stand-in: ${n((x) => x.standIn > 0.05)} frames, worst ${(max('standIn') * 100).toFixed(1)} % with albedo ${f.reduce((a, b) => (b.standIn > a.standIn ? b : a)).value}`);
  console.log(`  flips: ${n((x) => x.flips > 0.02)} frames, ${r.flips} of ${r.tested} ground points (${(r.flips / Math.max(r.tested, 1) * 1e6).toFixed(0)} per million), worst frame ${(max('flips') * 100).toFixed(2)} %`);
  console.log(`  detail reach: lowest ${Math.min(...f.map((x) => x.reach ?? 1)).toFixed(3)}, ${n((x) => x.reach < 0.5)} frames below half; slots busy up to ${max('busy')}, missing in view up to ${max('missing')}, pools up to ${max('vMB').toFixed(0)} + ${max('iMB').toFixed(0)} MB, ${(max('pressure') * 100).toFixed(0)} % full, detail kept ${Math.min(...f.map((x) => x.thrift ?? 1)).toFixed(2)}`);
  for (const x of f.filter((x) => x.holes > 0.0005 || x.standIn > 0.05 || x.flips > 0.02).slice(0, 8)) console.log(`    t ${x.t.toFixed(2)} holes ${(x.holes * 100).toFixed(2)} % stand-in ${(x.standIn * 100).toFixed(1)} % flips ${((x.flips ?? 0) * 100).toFixed(2)} % reach ${(x.reach ?? 0).toFixed(2)} missing ${x.missing} busy ${x.busy} chunks ${x.chunks}`);
  for (const p of r.saved) { const file = path.join(S, 'shots/terrain', `${o.name}-${p.t.toFixed(2)}.png`); fs.writeFileSync(file, Buffer.from(p.png, 'base64')); console.log('  ' + file); }
  return (await app.finish()) || (bad ? 1 : 0);
});
