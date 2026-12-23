// The ring course of a flight by hand. The rings themselves: src/sim/rings.ts, what counts: src/sim/course.ts.
import { HDR_FORMAT, TRANSPARENT_DEPTH, type Engine, type FrameInfo } from '../../engine/engine';
import { seen } from './bodies';

/** As in rings.wgsl. */
const SHOWN = 12, SEGMENTS = 96;
/** Rings that are still on their way out. */
const BEHIND = 3;

export class Rings {
  private readonly data = new Float32Array(SHOWN * 12);
  private buf!: GPUBuffer;
  private bind!: GPUBindGroup;
  private layout!: GPUBindGroupLayout;
  private pipeline!: GPURenderPipeline;
  private count = 0;

  init(eng: Engine): void {
    this.buf = eng.buffer('life rings', this.data.byteLength, GPUBufferUsage.UNIFORM);
    this.bind = eng.device.createBindGroup({ layout: this.layout, entries: [{ binding: 0, resource: { buffer: this.buf } }] });
  }

  async pipelines(eng: Engine): Promise<void> {
    const d = eng.device, module = eng.shader('render/life/rings.wgsl');
    this.layout = d.createBindGroupLayout({ label: 'life rings', entries: [{ binding: 0, visibility: GPUShaderStage.VERTEX, buffer: {} }] });
    const over: GPUBlendComponent = { srcFactor: 'one', dstFactor: 'one-minus-src-alpha' };
    this.pipeline = await d.createRenderPipelineAsync({
      label: 'life rings', layout: eng.pipelineLayout(eng.layouts.frame, eng.layouts.light, this.layout), vertex: { module, entryPoint: 'vs' },
      fragment: { module, entryPoint: 'fs', targets: [{ format: HDR_FORMAT, blend: { color: over, alpha: over } }] }, primitive: { topology: 'triangle-list' }, depthStencil: TRANSPARENT_DEPTH,
    });
  }

  update(eng: Engine, f: FrameInfo): void {
    const s = f.state, c = s.course, cam = f.view.pos;
    this.count = 0;
    if (s.autopilot || !(s.phase === 'countdown' || s.phase === 'exit' || s.phase === 'flight')) return;
    // Far ones first, so that near ones blend over them.
    for (let i = Math.min(c.rings.length, c.next + SHOWN - BEHIND) - 1; i >= Math.max(0, c.next - BEHIND); i--) {
      const r = c.rings[i], since = c.marks[i] ? s.time - c.at[i] : 0;
      if (since > 1.3) continue;
      const x = r.pos[0] - cam[0], y = r.pos[1] - cam[1], z = r.pos[2] - cam[2];
      if (!seen(f.view.planes, x, y, z, r.r * 3)) continue;
      this.data.set([x, y, z, r.r, ...r.dir, c.marks[i], i - c.next, since, 0, 0], 12 * this.count++);
    }
    if (this.count) eng.queue.writeBuffer(this.buf, 0, this.data, 0, 12 * this.count);
  }

  draw(pass: GPURenderPassEncoder): void {
    if (!this.count) return;
    pass.setPipeline(this.pipeline);
    pass.setBindGroup(2, this.bind);
    pass.draw(SEGMENTS * 6, this.count * 2);
  }
}
