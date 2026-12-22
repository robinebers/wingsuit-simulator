/** Asks the GPU for the visible ground below the shoes. The terrain owner displaces the raster there, so the CPU cannot know it. */
import type { Engine } from '../../engine/engine';
import type { Vec3 } from '../../game/state';

export class Footing {
  /** Elevation above sea level: right heel, right ball, left heel, left ball. */
  readonly height = new Float32Array(4);
  /** Frames since the last answer, or Infinity before the first one. */
  age = Infinity;
  private pipe!: GPUComputePipeline;
  private bind!: GPUBindGroup;
  private points!: GPUBuffer;
  private out!: GPUBuffer;
  private back: { buf: GPUBuffer; busy: boolean }[] = [];
  private pending: { buf: GPUBuffer; busy: boolean } | null = null;

  async init(eng: Engine) {
    const d = eng.device, C = GPUShaderStage.COMPUTE;
    const layout = d.createBindGroupLayout({ label: 'pilot footing', entries: [{ binding: 0, visibility: C, buffer: {} }, { binding: 1, visibility: C, buffer: { type: 'storage' } }] });
    this.points = eng.buffer('foot points', 64, GPUBufferUsage.UNIFORM);
    this.out = eng.buffer('foot heights', 16, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC);
    for (let i = 0; i < 3; i++) this.back.push({ buf: d.createBuffer({ label: 'foot heights readback', size: 16, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST }), busy: false });
    this.bind = d.createBindGroup({ layout, entries: [{ binding: 0, resource: { buffer: this.points } }, { binding: 1, resource: { buffer: this.out } }] });
    this.layout = layout;
    this.pipe = await d.createComputePipelineAsync({ label: 'pilot footing', layout: eng.pipelineLayout(eng.layouts.frame, layout), compute: { module: eng.shader('render/pilot/probe.wgsl', { FIELD: false }), entryPoint: 'main' } });
  }

  private layout!: GPUBindGroupLayout;
  /** The terrain's own textures. With them the probe finds displaced rock, without them only the smooth survey surface. */
  private field: { layout: GPUBindGroupLayout; bind: GPUBindGroup } | null = null;
  private empty!: GPUBindGroup;
  private asked = false;
  private upgrade(eng: Engine) {
    const ground = (eng.modules.find((m) => m.name === 'terrain') as { ground?: { layout: GPUBindGroupLayout; bind: GPUBindGroup } } | undefined)?.ground;
    if (this.asked || !ground) return;
    this.asked = true;
    const none = eng.device.createBindGroupLayout({ entries: [] });
    this.empty = eng.device.createBindGroup({ layout: none, entries: [] });
    void eng.device.createComputePipelineAsync({
      label: 'pilot footing on rock', layout: eng.pipelineLayout(eng.layouts.frame, this.layout, none, ground.layout), compute: { module: eng.shader('render/pilot/probe.wgsl', { FIELD: true }), entryPoint: 'main' },
    }).then((p) => { this.pipe = p; this.field = ground; }, (e) => console.warn('[pilot] no exact ground for the feet:', e));
  }

  reset() { this.age = Infinity; }

  /** Call in `prepare` with the four contact points in world space. */
  ask(eng: Engine, encoder: GPUCommandEncoder, p: Vec3[]) {
    this.age++;
    this.upgrade(eng);
    if (this.pending) {
      const slot = this.pending;
      this.pending = null;
      void slot.buf.mapAsync(GPUMapMode.READ).then(() => {
        this.height.set(new Float32Array(slot.buf.getMappedRange()));
        slot.buf.unmap();
        slot.busy = false;
        this.age = 0;
      }, () => { slot.busy = false; });
    }
    const slot = this.back.find((b) => !b.busy);
    if (!slot) return;
    const a = new Float32Array(16);
    p.forEach((q, i) => a.set([q[0], q[2]], i * 4));
    eng.queue.writeBuffer(this.points, 0, a);
    const pass = encoder.beginComputePass({ label: 'pilot footing' });
    pass.setPipeline(this.pipe);
    pass.setBindGroup(0, eng.bind.frame);
    pass.setBindGroup(1, this.bind);
    if (this.field) { pass.setBindGroup(2, this.empty); pass.setBindGroup(3, this.field.bind); }
    pass.dispatchWorkgroups(1);
    pass.end();
    encoder.copyBufferToBuffer(this.out, 0, slot.buf, 0, 16);
    slot.busy = true;
    this.pending = slot;
  }
}
