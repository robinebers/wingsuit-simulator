// Stand-ins for the lighting and post modules, only for the ground test page: four sun cascades with soft edges, a deferred
// resolve that understands foliage and snow, and a small temporal AA that exposes wrong motion vectors.
import { CASCADES, SHADOW_SIZE, type Module } from '../../../src/engine/engine';
import { m4, quat, v3 } from '../../../src/engine/math';
import { compose } from '../../../src/engine/wgsl';
import { sunDirection } from '../../../src/game/state';
import resolveBody from './resolve.wgsl?raw';
import taaBody from './taa.wgsl?raw';

const SPLITS = [9, 32, 120, 480];
/** A file without the frame uniform it includes, which the other parts already bring. */
const own = (path: string) => compose(path).code.slice(compose('shaders/frame.wgsl').code.length);

export function createTestLighting(): Module {
  let pipeline: GPUComputePipeline;
  let layout: GPUBindGroupLayout;
  let bind: GPUBindGroup;
  return {
    name: 'lighting',
    async init(eng) {
      const tex = (binding: number, sampleType: GPUTextureSampleType = 'unfilterable-float') => ({ binding, visibility: GPUShaderStage.COMPUTE, texture: { sampleType } });
      layout = eng.device.createBindGroupLayout({ entries: [tex(0), tex(1), tex(2), tex(3, 'depth'), { binding: 4, visibility: GPUShaderStage.COMPUTE, storageTexture: { format: 'rgba16float' } }] });
      const code = compose('shaders/gbuffer.wgsl').code + compose('shaders/brdf.wgsl').code + own('render/ground/api.wgsl') + resolveBody;
      pipeline = await eng.device.createComputePipelineAsync({ label: 'test lighting', layout: eng.pipelineLayout(eng.layouts.frame, eng.layouts.light, layout), compute: { module: eng.device.createShaderModule({ label: 'test resolve', code }) } });
    },
    resize(eng) {
      const t = eng.targets;
      bind = eng.device.createBindGroup({ layout, entries: [t.albedo, t.normal, t.material, t.depth, t.hdr].map((x, binding) => ({ binding, resource: x.createView() })) });
    },
    update(eng, f) {
      const sun = sunDirection(f.state.sunAzimuth, f.state.sunElevation);
      const q = quat.lookAlong(v3.scale(sun, -1));
      const [r, u, d] = [quat.rotate(q, [1, 0, 0]), quat.rotate(q, [0, 1, 0]), quat.rotate(q, [0, 0, -1])];
      const view = m4.viewFromQuat(m4.create(), q);
      const ty = Math.tan(f.view.fovY / 2), tx = ty * f.view.aspect, k = 1 + tx * tx + ty * ty;
      for (let i = 0; i < CASCADES; i++) {
        const c = eng.cascades[i], a = i ? SPLITS[i - 1] : 0, b = SPLITS[i];
        const m = Math.min(((a + b) / 2) * k, b);
        const rad = Math.ceil(Math.max(Math.sqrt((b - m) ** 2 + b * b * (k - 1)), Math.sqrt((m - a) ** 2 + a * a * (k - 1))) * 4) / 4;
        const texel = (2 * rad) / SHADOW_SIZE;
        const center = v3.scale(f.view.fwd, m), abs = v3.add(center, f.view.pos);
        const snap = (ax: [number, number, number]) => Math.round(v3.dot(abs, ax) / texel) * texel - v3.dot(f.view.pos, ax);
        const lx = snap(r), ly = snap(u), lz = v3.dot(center, d);
        m4.mul(c.viewProj, m4.ortho(m4.create(), lx - rad, lx + rad, ly - rad, ly + rad, lz - rad - 300, lz + rad + 20), view);
        c.enabled = true; c.split = b; c.texel = texel;
      }
      eng.shadowParams.set(eng.cascades.map((c) => 1 / (1 / c.viewProj[10] || 1)));
    },
    shade(eng, f) {
      const p = f.encoder.beginComputePass({ label: 'lighting', timestampWrites: eng.profiler.pass('lighting') });
      p.setPipeline(pipeline);
      p.setBindGroup(0, eng.bind.frame); p.setBindGroup(1, eng.bind.light); p.setBindGroup(2, bind);
      p.dispatchWorkgroups(Math.ceil(eng.renderSize[0] / 8), Math.ceil(eng.renderSize[1] / 8));
      p.end();
    },
  };
}

export function createTestPost(): Module {
  let taa: GPUComputePipeline, final: GPURenderPipeline, taaLayout: GPUBindGroupLayout, finalLayout: GPUBindGroupLayout;
  let hist: GPUTexture[] = [];
  let taaBind: GPUBindGroup[] = [], finalBind: GPUBindGroup[] = [];
  return {
    name: 'post',
    async init(eng) {
      const C = GPUShaderStage.COMPUTE;
      taaLayout = eng.device.createBindGroupLayout({ entries: [
        { binding: 0, visibility: C, texture: {} }, { binding: 1, visibility: C, texture: {} },
        { binding: 2, visibility: C, texture: { sampleType: 'unfilterable-float' } }, { binding: 3, visibility: C, texture: { sampleType: 'depth' } },
        { binding: 4, visibility: C, storageTexture: { format: 'rgba16float' } }] });
      finalLayout = eng.device.createBindGroupLayout({ entries: [{ binding: 0, visibility: GPUShaderStage.FRAGMENT, texture: {} }] });
      const frame = compose('shaders/frame.wgsl').code;
      taa = await eng.device.createComputePipelineAsync({ label: 'test taa', layout: eng.pipelineLayout(eng.layouts.frame, taaLayout), compute: { module: eng.device.createShaderModule({ label: 'test taa', code: frame + taaBody }) } });
      const code = compose('shaders/fullscreen.wgsl').code + frame + `
        @group(1) @binding(0) var hdr: texture_2d<f32>;
        fn agx(c0: vec3f) -> vec3f {
          let m = mat3x3f(0.842479062253094, 0.0423282422610123, 0.0423756549057051, 0.0784335999999992, 0.878468636469772, 0.0784336, 0.0792237451477643, 0.0791661274605434, 0.879142973793104);
          var c = m * c0; c = clamp(log2(max(c, vec3f(1e-10))), vec3f(-12.47393), vec3f(4.026069)); c = (c + 12.47393) / (4.026069 + 12.47393);
          let x2 = c * c; let x4 = x2 * x2;
          c = 15.5 * x4 * x2 - 40.14 * x4 * c + 31.96 * x4 - 6.868 * x2 * c + 0.4298 * x2 + 0.1191 * c - 0.00232;
          let l = dot(c, vec3f(0.2126, 0.7152, 0.0722)); c = l + (pow(max(c, vec3f(0.0)), vec3f(1.18)) - l) * 1.25;
          let mi = mat3x3f(1.19687900512017, -0.0528968517574562, -0.0529716355144438, -0.0980208811401368, 1.15190312990417, -0.0980434501171241, -0.0990297440797205, -0.0989611768448433, 1.15107367264116);
          return clamp(mi * c, vec3f(0.0), vec3f(1.0));
        }
        @fragment fn fs(in: FsIn) -> @location(0) vec4f { return vec4f(agx(textureSampleLevel(hdr, sLinearClamp, in.uv, 0.0).rgb * ${Number(new URLSearchParams(location.search).get('ev') ?? 0.085)}), 1.0); }`;
      const module = eng.device.createShaderModule({ label: 'test final', code });
      final = await eng.device.createRenderPipelineAsync({ label: 'test final', layout: eng.pipelineLayout(eng.layouts.frame, finalLayout), vertex: { module }, fragment: { module, targets: [{ format: eng.canvasFormat }] } });
    },
    resize(eng) {
      hist.forEach((t) => t.destroy());
      hist = [0, 1].map((i) => eng.texture(`test history ${i}`, eng.renderSize, 'rgba16float'));
      const t = eng.targets;
      taaBind = [0, 1].map((i) => eng.device.createBindGroup({ layout: taaLayout, entries: [t.hdr, hist[1 - i], t.velocity, t.depth, hist[i]].map((x, binding) => ({ binding, resource: x.createView() })) }));
      finalBind = hist.map((h) => eng.device.createBindGroup({ layout: finalLayout, entries: [{ binding: 0, resource: h.createView() }] }));
    },
    post(eng, f) {
      const i = f.index & 1;
      const c = f.encoder.beginComputePass({ label: 'taa', timestampWrites: eng.profiler.pass('taa') });
      c.setPipeline(taa); c.setBindGroup(0, eng.bind.frame); c.setBindGroup(1, taaBind[i]);
      c.dispatchWorkgroups(Math.ceil(eng.renderSize[0] / 8), Math.ceil(eng.renderSize[1] / 8)); c.end();
      const p = f.encoder.beginRenderPass({ label: 'final', timestampWrites: eng.profiler.pass('final'), colorAttachments: [{ view: eng.canvasView(), loadOp: 'clear', storeOp: 'store' }] });
      p.setPipeline(final); p.setBindGroup(0, eng.bind.frame); p.setBindGroup(1, finalBind[i]); p.draw(3); p.end();
    },
  };
}
