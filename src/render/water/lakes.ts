/** Small mountain lakes and reservoirs: flat sheets with wind ripples in the G-buffer. The big lakes belong to terrain. */
import { GBUFFER_FORMATS, OPAQUE_DEPTH, type Engine, type FrameInfo } from '../../engine/engine';
import type { Hydro, Sheet } from './hydro';

export class Lakes {
  private pipe!: GPURenderPipeline;
  private vb!: GPUBuffer;
  private layout!: GPUBindGroupLayout;
  private group!: GPUBindGroup;
  private sheets: Sheet[] = [];
  private seen: Sheet[] = [];

  constructor(private eng: Engine, private uniform: GPUBuffer) {}

  init(lakes: Hydro['lakes']) {
    const { eng } = this;
    this.sheets = lakes.sheets;
    this.vb = eng.buffer('lakes', lakes.vertices, GPUBufferUsage.VERTEX);
    this.group = eng.device.createBindGroup({ layout: this.layout, entries: [{ binding: 0, resource: { buffer: this.uniform } }] });
  }

  async pipelines() {
    const { eng } = this;
    const d = eng.device;
    this.layout = d.createBindGroupLayout({ label: 'lakes', entries: [{ binding: 0, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: {} }] });
    const module = eng.shader('render/water/lake.wgsl');
    this.pipe = await d.createRenderPipelineAsync({
      label: 'lakes', layout: eng.pipelineLayout(eng.layouts.frame, d.createBindGroupLayout({ entries: [] }), this.layout),
      vertex: { module, buffers: [{ arrayStride: 16, attributes: [{ shaderLocation: 0, offset: 0, format: 'float32x4' }] }] },
      fragment: { module, targets: GBUFFER_FORMATS.map((format) => ({ format })) },
      primitive: { topology: 'triangle-list', cullMode: 'none' }, depthStencil: OPAQUE_DEPTH,
    });
  }

  update(f: FrameInfo) {
    const { pos, planes } = f.view;
    this.seen = this.sheets.filter((s) => {
      const x = s.x - pos[0], y = s.y - pos[1], z = s.z - pos[2];
      if (y > 0 || Math.hypot(x, y, z) > s.r * 900) return false;
      for (let i = 0; i < 20; i += 4) if (planes[i] * x + planes[i + 1] * y + planes[i + 2] * z + planes[i + 3] < -s.r) return false;
      return true;
    });
  }

  gbuffer(pass: GPURenderPassEncoder) {
    if (!this.seen.length) return;
    pass.setPipeline(this.pipe);
    pass.setBindGroup(2, this.group);
    pass.setVertexBuffer(0, this.vb);
    for (const s of this.seen) pass.draw(s.count, 1, s.first);
  }
}
