// BASELINE tone mapping to the canvas. The post owner replaces this file.
import type { Module } from '/src/engine/engine.ts';

export default function createPost(): Module {
  let pipeline: GPURenderPipeline;
  let layout: GPUBindGroupLayout;
  let bind: GPUBindGroup;
  return {
    name: 'post',
    async init(eng) {
      layout = eng.device.createBindGroupLayout({ entries: [{ binding: 0, visibility: GPUShaderStage.FRAGMENT, texture: {} }] });
      const module = eng.shader('render/post/final.wgsl');
      pipeline = await eng.device.createRenderPipelineAsync({ label: 'final', layout: eng.pipelineLayout(eng.layouts.frame, layout), vertex: { module }, fragment: { module, targets: [{ format: eng.canvasFormat }] } });
    },
    resize(eng) {
      bind = eng.device.createBindGroup({ layout, entries: [{ binding: 0, resource: eng.targets.hdr.createView() }] });
    },
    post(eng, f) {
      const p = f.encoder.beginRenderPass({ label: 'final', timestampWrites: eng.profiler.pass('final'), colorAttachments: [{ view: eng.canvasView(), loadOp: 'clear', storeOp: 'store' }] });
      p.setPipeline(pipeline);
      p.setBindGroup(0, eng.bind.frame); p.setBindGroup(1, bind);
      p.draw(3);
      p.end();
    },
  };
}
