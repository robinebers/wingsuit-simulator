// BASELINE deferred lighting. The lighting owner replaces this file.
import type { Module } from '/src/engine/engine.ts';

export default function createLighting(): Module {
  let pipeline: GPUComputePipeline;
  let layout: GPUBindGroupLayout;
  let bind: GPUBindGroup;
  return {
    name: 'lighting',
    async init(eng) {
      const tex = (binding: number, sampleType: GPUTextureSampleType = 'unfilterable-float') => ({ binding, visibility: GPUShaderStage.COMPUTE, texture: { sampleType } });
      layout = eng.device.createBindGroupLayout({ entries: [tex(0), tex(1), tex(2), tex(3, 'depth'), { binding: 4, visibility: GPUShaderStage.COMPUTE, storageTexture: { format: 'rgba16float' } }] });
      pipeline = await eng.device.createComputePipelineAsync({ label: 'lighting', layout: eng.pipelineLayout(eng.layouts.frame, eng.layouts.light, layout), compute: { module: eng.shader('render/lighting/resolve.wgsl') } });
    },
    resize(eng) {
      const t = eng.targets;
      bind = eng.device.createBindGroup({ layout, entries: [t.albedo, t.normal, t.material, t.depth, t.hdr].map((x, binding) => ({ binding, resource: x.createView() })) });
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
