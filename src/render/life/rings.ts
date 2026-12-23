// The light of the ring course: glowing strips and confetti. The gates: props.ts, the course: src/sim/rings.ts, what counts: src/sim/course.ts.
import { HDR_FORMAT, TRANSPARENT_DEPTH, type Engine, type FrameInfo } from '../../engine/engine';
import type { RingKind, Vec3 } from '../../game/state';
import { ringAt } from '../../sim/course';
import { seen } from './bodies';

/** As in rings.wgsl. */
const SHOWN = 12, SEGMENTS = 96, PIECES = 220;
const KINDS: Record<RingKind, number> = { gate: 0, moving: 1, gold: 2, turbo: 3, finish: 4 };
/** Seconds a taken ring still has something to show. */
const LASTS = 2.3;
/** Rings that are still on their way out. */
const BEHIND = 3;

export class Rings {
  private readonly data = new Float32Array(SHOWN * 12);
  private buf!: GPUBuffer;
  private bind!: GPUBindGroup;
  private layout!: GPUBindGroupLayout;
  private pipeline!: GPURenderPipeline;
  private paper!: GPURenderPipeline;
  private count = 0;
  private taken = false;
  private readonly at: Vec3 = [0, 0, 0];

  init(eng: Engine): void {
    this.buf = eng.buffer('life rings', this.data.byteLength, GPUBufferUsage.UNIFORM);
    this.bind = eng.device.createBindGroup({ layout: this.layout, entries: [{ binding: 0, resource: { buffer: this.buf } }] });
  }

  async pipelines(eng: Engine): Promise<void> {
    const d = eng.device, module = eng.shader('render/life/rings.wgsl');
    this.layout = d.createBindGroupLayout({ label: 'life rings', entries: [{ binding: 0, visibility: GPUShaderStage.VERTEX, buffer: {} }] });
    const over: GPUBlendComponent = { srcFactor: 'one', dstFactor: 'one-minus-src-alpha' };
    const make = (entryPoint: string) => d.createRenderPipelineAsync({
      label: `life rings ${entryPoint}`, layout: eng.pipelineLayout(eng.layouts.frame, eng.layouts.light, this.layout), vertex: { module, entryPoint },
      fragment: { module, entryPoint: 'fs', targets: [{ format: HDR_FORMAT, blend: { color: over, alpha: over } }] }, primitive: { topology: 'triangle-list' }, depthStencil: TRANSPARENT_DEPTH,
    });
    [this.pipeline, this.paper] = await Promise.all([make('vs'), make('confetti')]);
  }

  update(eng: Engine, f: FrameInfo): void {
    const s = f.state, c = s.course, cam = f.view.pos;
    this.count = 0;
    this.taken = false;
    if (s.autopilot || !(s.phase === 'countdown' || s.phase === 'exit' || s.phase === 'flight')) return;
    // Far ones first, so that near ones blend over them.
    for (let i = Math.min(c.rings.length, c.next + SHOWN - BEHIND) - 1; i >= Math.max(0, c.next - BEHIND); i--) {
      const r = c.rings[i], since = c.marks[i] ? c.clock - c.at[i] : 0;
      if (since > LASTS) continue;
      ringAt(r, c.marks[i] ? c.at[i] : c.clock, this.at);
      const x = this.at[0] - cam[0], y = this.at[1] - cam[1], z = this.at[2] - cam[2];
      if (!since && !seen(f.view.planes, x, y, z, r.r * 1.5)) continue;
      this.taken ||= c.marks[i] === 1 || c.marks[i] === 2;
      this.data.set([x, y, z, r.r, ...r.dir, c.marks[i], i - c.next, since, KINDS[r.kind], 0], 12 * this.count++);
    }
    if (this.count) eng.queue.writeBuffer(this.buf, 0, this.data, 0, 12 * this.count);
  }

  draw(pass: GPURenderPassEncoder): void {
    if (!this.count) return;
    pass.setPipeline(this.pipeline);
    pass.setBindGroup(2, this.bind);
    pass.draw(SEGMENTS * 6, this.count);
    if (!this.taken) return;
    pass.setPipeline(this.paper);
    pass.draw(6, this.count * PIECES);
  }
}
