import { HDR_FORMAT, TRANSPARENT_DEPTH, type Engine, type FrameInfo } from '../../engine/engine';
import { lerp, smoothstep, v3 } from '../../engine/math';
import { exposureTime } from '../post/inputs';

/**
 * Snowflakes and raindrops around the camera. Three nested boxes: real flakes close by, then fewer and fewer particles that
 * each stand for more of them. Beyond the last box precipitationAt() dims and lights the air instead.
 */
const LAYERS = [
  { edge: 10, count: 36000, near: [0, 0.01], scale: 1, stands: 7 },
  { edge: 38, count: 44000, near: [2, 5], scale: 1.35, stands: 40 },
  { edge: 140, count: 44000, near: [9, 17], scale: 2.6, stands: 330 },
] as const;
const TOTAL = LAYERS.reduce((n, l) => n + l.count, 0);
const MAX_DRAWN = 64000;
const LIFE = 17;
const UNIFORM_BYTES = 192;
const mod = (x: number, m: number) => ((x % m) + m) % m;

export class Fall {
  private uniform!: GPUBuffer;
  private particles!: GPUBuffer;
  private drawn!: GPUBuffer;
  private args!: GPUBuffer;
  private atlas!: GPUTexture;
  private move!: GPUComputePipeline;
  private draw!: GPURenderPipeline;
  private grow!: GPUComputePipeline;
  private shrink!: GPUComputePipeline;
  private moveLayout!: GPUBindGroupLayout;
  private moveGroup!: GPUBindGroup;
  private drawLayout!: GPUBindGroupLayout;
  private drawGroup!: GPUBindGroup;
  private readonly data = new Float32Array(UNIFORM_BYTES / 4);
  private time = 0;
  private frames = 0;
  /** Something is on its way down here, and the particles know how fast they are. */
  private active = false;
  private moving = false;

  init(eng: Engine): void {
    const { STORAGE, UNIFORM, INDIRECT } = GPUBufferUsage;
    this.uniform = eng.buffer('fall', UNIFORM_BYTES, UNIFORM);
    this.particles = eng.buffer('fall particles', this.scatter(), STORAGE);
    this.drawn = eng.buffer('fall drawn', MAX_DRAWN * 64, STORAGE);
    this.args = eng.buffer('fall args', new Uint32Array([4, 0, 0, 0]), STORAGE | INDIRECT);
    this.moveGroup = eng.device.createBindGroup({
      layout: this.moveLayout,
      entries: [this.uniform, this.particles, this.drawn, this.args].map((buffer, binding) => ({ binding, resource: { buffer } })),
    });
  }

  async pipelines(eng: Engine): Promise<void> {
    const d = eng.device;
    const ends = LAYERS.map((_, i) => LAYERS.slice(0, i + 1).reduce((n, l) => n + l.count, 0));
    const defines = { N0: ends[0], N1: ends[1], N2: ends[2] };
    const C = GPUShaderStage.COMPUTE;
    this.moveLayout = d.createBindGroupLayout({
      label: 'fall move',
      entries: [
        { binding: 0, visibility: C, buffer: {} },
        ...[1, 2, 3].map((binding) => ({ binding, visibility: C, buffer: { type: 'storage' as const } })),
      ],
    });
    this.drawLayout = d.createBindGroupLayout({
      label: 'fall draw',
      entries: [
        { binding: 0, visibility: GPUShaderStage.VERTEX, buffer: { type: 'read-only-storage' } },
        { binding: 1, visibility: GPUShaderStage.FRAGMENT, texture: {} },
        { binding: 2, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'unfilterable-float' } },
      ],
    });
    const module = eng.shader('render/weather/fall_draw.wgsl', defines);
    const atlas = eng.shader('render/weather/fall_atlas.wgsl');
    const make = (entryPoint: string) => d.createComputePipelineAsync({ label: `snowflakes ${entryPoint}`, layout: 'auto', compute: { module: atlas, entryPoint } });
    [this.move, this.draw, this.grow, this.shrink] = await Promise.all([
      d.createComputePipelineAsync({
        label: 'fall move', layout: eng.pipelineLayout(eng.layouts.frame, eng.layouts.light, this.moveLayout),
        compute: { module: eng.shader('render/weather/fall_move.wgsl', defines) },
      }),
      d.createRenderPipelineAsync({
        label: 'fall draw', layout: eng.pipelineLayout(eng.layouts.frame, eng.layouts.light, this.drawLayout),
        vertex: { module },
        fragment: {
          module,
          targets: [{ format: HDR_FORMAT, blend: { color: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha' }, alpha: { srcFactor: 'zero', dstFactor: 'one' } } }],
        },
        primitive: { topology: 'triangle-strip' }, depthStencil: TRANSPARENT_DEPTH,
      }),
      make('grow'), make('shrink'),
    ]);
  }

  resize(eng: Engine): void {
    this.drawGroup = eng.device.createBindGroup({
      layout: this.drawLayout,
      entries: [
        { binding: 0, resource: { buffer: this.drawn } },
        { binding: 1, resource: this.atlas.createView() },
        { binding: 2, resource: eng.targets.depth.createView() },
      ],
    });
  }

  /** `amount` is what falls at the camera, 0 .. 1. */
  update(eng: Engine, f: FrameInfo, amount: number): void {
    const { state } = f;
    // Paused, the last picture stands still, streaks and all.
    this.moving = amount > 0.0004 && !(state.paused && this.active);
    if (amount <= 0.0004) this.active = false;
    if (!this.moving) return;
    const step = state.paused ? 0 : f.dt * state.timeScale;
    this.time = (this.time + step) % 4096;
    const u = this.data;
    // Light snow is made of small crystals: fewer than in a squall, but far from proportionally fewer.
    const share = Math.min(1, amount ** 0.25) * smoothstep(0.0004, 0.022, amount);
    // A resting camera shows flakes, not lines. In flight the full exposure draws them out.
    const speed = Math.max(v3.length(state.camera.vel), state.airspeed);
    const open = exposureTime(state) / Math.max(f.dt, 1e-4);
    const shutter = open * lerp(0.22, 0.85, smoothstep(6, 45, speed));
    LAYERS.forEach((l, i) => {
      const { pos, fwd } = f.view;
      u.set([mod(pos[0], l.edge), mod(pos[1], l.edge), mod(pos[2], l.edge), l.edge], i * 12);
      u.set([fwd[0] * l.edge * 0.36, fwd[1] * l.edge * 0.36, fwd[2] * l.edge * 0.36, l.count * share], i * 12 + 4);
      u.set([l.near[0], l.near[1], l.scale, l.stands], i * 12 + 8);
    });
    const { drift } = state.weather;
    const turn = 2 * Math.PI;
    u.set([step, shutter, this.time, amount], 36);
    u.set([mod(-drift[0] * 0.9, turn), mod(-drift[1] * 0.9, turn), mod(-drift[0] * 2.5, turn), mod(-drift[1] * 2.5, turn)], 40);
    u.set([this.frames++ % 8192, this.active ? 0 : 1, 1, open], 44);
    eng.queue.writeBuffer(this.uniform, 0, u);
    eng.queue.writeBuffer(this.args, 0, new Uint32Array([4, 0, 0, 0]));
    this.active = true;
  }

  prepare(eng: Engine, f: FrameInfo): void {
    if (!this.moving) return;
    const p = f.encoder.beginComputePass({ label: 'fall move', timestampWrites: eng.profiler.pass('fall move') });
    p.setPipeline(this.move);
    p.setBindGroup(0, eng.bind.frame);
    p.setBindGroup(1, eng.bind.light);
    p.setBindGroup(2, this.moveGroup);
    p.dispatchWorkgroups(Math.ceil(TOTAL / 64));
    p.end();
  }

  transparent(pass: GPURenderPassEncoder): void {
    if (!this.active) return;
    pass.setPipeline(this.draw);
    pass.setBindGroup(2, this.drawGroup);
    pass.drawIndirect(this.args, 0);
  }

  /** Even start positions and ages. */
  private scatter(): Float32Array<ArrayBuffer> {
    const out = new Float32Array(TOTAL * 8);
    let s = 20261222;
    const rand = () => {
      s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
      return (s >>> 8) / 16777216;
    };
    let i = 0;
    for (const l of LAYERS)
      for (let k = 0; k < l.count; k++, i += 8) out.set([rand() * l.edge, rand() * l.edge, rand() * l.edge, rand() * LIFE, 0, 0, 0, rand() * 100], i);
    return out;
  }

  growAtlas(eng: Engine): void {
    const { grow, shrink } = this;
    const d = eng.device;
    const levels = 5;
    this.atlas = eng.texture('snowflakes', [512, 256], 'rgba8unorm', 0, { mipLevelCount: levels });
    const view = (level: number) => this.atlas.createView({ baseMipLevel: level, mipLevelCount: 1 });
    const e = d.createCommandEncoder({ label: 'snowflakes' });
    const p = e.beginComputePass();
    p.setPipeline(grow);
    p.setBindGroup(0, d.createBindGroup({ layout: grow.getBindGroupLayout(0), entries: [{ binding: 0, resource: view(0) }] }));
    p.dispatchWorkgroups(64, 32);
    p.setPipeline(shrink);
    for (let l = 1; l < levels; l++) {
      p.setBindGroup(0, d.createBindGroup({ layout: shrink.getBindGroupLayout(0), entries: [{ binding: 0, resource: view(l) }, { binding: 1, resource: view(l - 1) }] }));
      p.dispatchWorkgroups(64 >> l, 32 >> l);
    }
    p.end();
    d.queue.submit([e.finish()]);
  }
}
