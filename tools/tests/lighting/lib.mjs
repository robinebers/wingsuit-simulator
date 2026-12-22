// Shared by the lighting tests: opens the game with the tools from tools/shot and reads render targets back as numbers.
import { openApp, APP_OPTIONS } from '../../shot/lib/app.mjs';
import { lockShared, lockExclusive } from '../../shot/lib/lock.mjs';
import { overallTimeout } from '../../shot/lib/common.mjs';

export { APP_OPTIONS, lockShared, lockExclusive };

export const QUERY = 'only=terrain,lighting,sky,post';

export async function open(opts = {}, extra = {}) {
  overallTimeout(opts.timeout ?? 110);
  const o = { size: [1728, 1117], dpr: 1, 'ready-timeout': 60, query: QUERY, ...opts };
  if (!opts.unlocked) await (opts.exclusive ? lockExclusive : lockShared)(opts.name ?? 'lighting test');
  return openApp(o, extra);
}

/**
 * Mean RGBA of small squares of a render target. `spots` = [{ x, y }] in 0..1 of the image, `target` = hdr, albedo, material ...
 * Formats: rgba16float, rgba8unorm(-srgb, returned as stored), depth32float.
 */
export function readSpots(app, target, spots, radius = 3) {
  return app.ev(`reading ${target}`, 30e3, async (target, spots, radius) => {
    const eng = window.__wing.engine, d = eng.device, t = eng.targets[target];
    const depth = t.format.startsWith('depth');
    const bytes = { rgba16float: 8, 'rgba8unorm-srgb': 4, rgba8unorm: 4, depth32float: 4, rg16float: 4, rg16snorm: 4 }[t.format];
    const row = Math.ceil((t.width * bytes) / 256) * 256;
    const buf = d.createBuffer({ size: row * t.height, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    const e = d.createCommandEncoder();
    e.copyTextureToBuffer({ texture: t, aspect: depth ? 'depth-only' : 'all' }, { buffer: buf, bytesPerRow: row }, [t.width, t.height]);
    d.queue.submit([e.finish()]);
    await buf.mapAsync(GPUMapMode.READ);
    const raw = buf.getMappedRange();
    const half = (h) => { const s = h & 0x8000 ? -1 : 1, x = (h >> 10) & 31, f = h & 1023; return x === 0 ? s * f * 2 ** -24 : x === 31 ? (f ? NaN : s * Infinity) : s * (1 + f / 1024) * 2 ** (x - 15); };
    const u8 = new Uint8Array(raw), u16 = new Uint16Array(raw), f32 = new Float32Array(raw), i16 = new Int16Array(raw);
    const at = (x, y) => {
      const o = y * row + x * bytes;
      if (t.format === 'rgba16float') return [0, 1, 2, 3].map((k) => half(u16[o / 2 + k]));
      if (t.format === 'rg16float') return [0, 1].map((k) => half(u16[o / 2 + k]));
      if (t.format === 'rg16snorm') return [0, 1].map((k) => i16[o / 2 + k] / 32767);
      if (depth) return [f32[o / 4]];
      return [0, 1, 2, 3].map((k) => u8[o + k]);
    };
    const out = spots.map(({ x, y }) => {
      const cx = Math.round(x * t.width), cy = Math.round(y * t.height);
      const all = [];
      for (let j = -radius; j <= radius; j++) for (let i = -radius; i <= radius; i++) all.push(at(Math.min(Math.max(cx + i, 0), t.width - 1), Math.min(Math.max(cy + j, 0), t.height - 1)));
      const mean = all[0].map((_, k) => all.reduce((s, p) => s + p[k], 0) / all.length);
      return { mean, min: all[0].map((_, k) => Math.min(...all.map((p) => p[k]))), max: all[0].map((_, k) => Math.max(...all.map((p) => p[k]))) };
    });
    buf.unmap(); buf.destroy();
    return out;
  }, target, spots, radius);
}

export const lum = ([r, g, b]) => 0.2126 * r + 0.7152 * g + 0.0722 * b;

/**
 * Runs WGSL on the GPU with the frame and light groups bound. `expr` is the body of `fn eval(a: vec4f, b: vec4f) -> array<vec4f, 2>`,
 * `points` = [[8 numbers]]. Returns [[8 numbers]].
 */
export function evaluate(app, expr, points) {
  return app.ev('evaluating on the GPU', 40e3, async (expr, points) => {
    const eng = window.__wing.engine, d = eng.device;
    const { compose } = await import('/src/engine/wgsl.ts');
    const code = compose('shaders/light.wgsl', {}).code + `
      @group(2) @binding(0) var<storage, read> pts: array<vec4f>;
      @group(2) @binding(1) var<storage, read_write> outs: array<vec4f>;
      fn eval(a: vec4f, b: vec4f) -> array<vec4f, 2> { ${expr} }
      @compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id: vec3u) {
        if (id.x * 2u >= arrayLength(&pts)) { return; }
        let r = eval(pts[id.x * 2u], pts[id.x * 2u + 1u]);
        outs[id.x * 2u] = r[0]; outs[id.x * 2u + 1u] = r[1];
      }`;
    const layout = d.createBindGroupLayout({ entries: [{ binding: 0, visibility: 4, buffer: { type: 'read-only-storage' } }, { binding: 1, visibility: 4, buffer: { type: 'storage' } }] });
    const pipe = await d.createComputePipelineAsync({ layout: eng.pipelineLayout(eng.layouts.frame, eng.layouts.light, layout), compute: { module: d.createShaderModule({ code }) } });
    const n = points.length * 32;
    const a = eng.buffer('points', new Float32Array(points.flat()), GPUBufferUsage.STORAGE);
    const b = d.createBuffer({ size: n, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC }), r = d.createBuffer({ size: n, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    const e = d.createCommandEncoder(), p = e.beginComputePass();
    p.setPipeline(pipe); p.setBindGroup(0, eng.bind.frame); p.setBindGroup(1, eng.bind.light);
    p.setBindGroup(2, d.createBindGroup({ layout, entries: [{ binding: 0, resource: { buffer: a } }, { binding: 1, resource: { buffer: b } }] }));
    p.dispatchWorkgroups(Math.ceil(points.length / 64)); p.end();
    e.copyBufferToBuffer(b, 0, r, 0, n); d.queue.submit([e.finish()]);
    await r.mapAsync(GPUMapMode.READ);
    const f = [...new Float32Array(r.getMappedRange())];
    [a, b, r].forEach((x) => x.destroy());
    return points.map((_, i) => f.slice(i * 8, i * 8 + 8));
  }, expr, points);
}
