/** Asks the GPU for the visible ground below the shoes. The terrain owner displaces the raster there, so the CPU cannot know it. */
import type { Engine } from '../../engine/engine';
import type { Vec3 } from '../../game/state';
import type { TerrainModule } from '../terrain';

const terrain = (eng: Engine) => eng.modules.find((m) => m.name === 'terrain') as TerrainModule | undefined;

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

  private layout!: GPUBindGroupLayout;
  private empty: GPUBindGroup | null = null;

  /** With the terrain's own textures the probe finds displaced rock, without that module only the smooth survey surface. */
  async pipelines(eng: Engine) {
    const d = eng.device, C = GPUShaderStage.COMPUTE;
    this.layout = d.createBindGroupLayout({ label: 'pilot footing', entries: [{ binding: 0, visibility: C, buffer: {} }, { binding: 1, visibility: C, buffer: { type: 'storage' } }] });
    const ground = terrain(eng)?.layout;
    const none = d.createBindGroupLayout({ entries: [] });
    if (ground) this.empty = d.createBindGroup({ layout: none, entries: [] });
    this.pipe = await d.createComputePipelineAsync({
      label: 'pilot footing', layout: eng.pipelineLayout(eng.layouts.frame, this.layout, ...(ground ? [none, ground] : [])),
      compute: { module: eng.shader('render/pilot/probe.wgsl', { FIELD: !!ground }), entryPoint: 'main' },
    });
  }

  init(eng: Engine) {
    const d = eng.device;
    this.points = eng.buffer('foot points', 64, GPUBufferUsage.UNIFORM);
    this.out = eng.buffer('foot heights', 16, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC);
    for (let i = 0; i < 3; i++) this.back.push({ buf: d.createBuffer({ label: 'foot heights readback', size: 16, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST }), busy: false });
    this.bind = d.createBindGroup({ layout: this.layout, entries: [{ binding: 0, resource: { buffer: this.points } }, { binding: 1, resource: { buffer: this.out } }] });
  }

  reset() { this.age = Infinity; }

  /** Call in `prepare` with the four contact points in world space. */
  ask(eng: Engine, encoder: GPUCommandEncoder, p: Vec3[]) {
    this.age++;
    const ground = terrain(eng)?.ground;
    if (this.empty && !ground) return;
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
    if (ground) { pass.setBindGroup(2, this.empty); pass.setBindGroup(3, ground.bind); }
    pass.dispatchWorkgroups(1);
    pass.end();
    encoder.copyBufferToBuffer(this.out, 0, slot.buf, 0, 16);
    slot.busy = true;
    this.pending = slot;
  }
}
