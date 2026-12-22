// Do shading model ids survive the 8-bit G-buffer? Writes every id with the shared packGBuffer() formula into an rgba8unorm
// target, reads it back and decodes it with shadeId(). Exit code 1 when an id changes.
//   node tools/tests/lighting/ids.mjs
import { run } from '../../shot/lib/common.mjs';
import { open } from './lib.mjs';

await run(async () => {
  const app = await open({ name: 'lighting ids' });
  const bad = await app.ev('id round trip', 20e3, async () => {
    const eng = window.__wing.engine, d = eng.device;
    const src = await (await fetch('/src/shaders/gbuffer.wgsl?raw')).text();
    const pack = /g\.material\s*=\s*vec4f\([^,]+,\s*(.+?),\s*s\.translucency/.exec(src)?.[1]?.replace('s.shade', 'id');
    const unpack = /fn shadeId\(material: vec4f\) -> u32 \{ return (.+?); \}/.exec(src)?.[1]?.replace('material.g', 'v');
    if (!pack || !unpack) throw new Error('packGBuffer or shadeId changed, update this test');
    const code = `
      struct O { @builtin(position) p: vec4f }
      @vertex fn vs(@builtin(vertex_index) i: u32) -> O { return O(vec4f(f32((i << 1u) & 2u) * 2.0 - 1.0, 1.0 - f32(i & 2u) * 2.0, 0.0, 1.0)); }
      @fragment fn fs(o: O) -> @location(0) vec4f { let id = u32(o.p.x) % 9u; return vec4f(0.0, ${pack}, 0.0, 1.0); }`;
    const m = d.createShaderModule({ code });
    const p = d.createRenderPipeline({ layout: 'auto', vertex: { module: m }, fragment: { module: m, targets: [{ format: 'rgba8unorm' }] } });
    const t = d.createTexture({ size: [64, 64], format: 'rgba8unorm', usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC });
    const b = d.createBuffer({ size: 256 * 64, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    const e = d.createCommandEncoder();
    const r = e.beginRenderPass({ colorAttachments: [{ view: t.createView(), loadOp: 'clear', storeOp: 'store' }] });
    r.setPipeline(p); r.draw(3); r.end();
    e.copyTextureToBuffer({ texture: t }, { buffer: b, bytesPerRow: 256 }, [64, 64]);
    d.queue.submit([e.finish()]);
    await b.mapAsync(GPUMapMode.READ);
    const a = new Uint8Array(b.getMappedRange());
    const decode = new Function('u32', 'v', `return ${unpack.replace(/^u32/, 'u32')}`);
    const out = {};
    for (let y = 0; y < 64; y++) for (let x = 0; x < 64; x++) {
      const id = x % 9, got = decode(Math.trunc, a[y * 256 + x * 4 + 1] / 255);
      if (got !== id) out[`${id} -> ${got}`] = (out[`${id} -> ${got}`] ?? 0) + 1;
    }
    return { pack, unpack, out };
  });
  console.log('pack  ', bad.pack, '\nunpack', bad.unpack, '\nwrong ', JSON.stringify(bad.out));
  await app.finish();
  return Object.keys(bad.out).length ? 1 : 0;
});
