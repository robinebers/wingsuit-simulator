import { HDR_FORMAT, TRANSPARENT_DEPTH, type Engine, type FrameInfo } from '../../engine/engine';
import type { Vec3 } from '../../game/state';

const MAX_SEGMENTS = 900;
const FLOATS = 8;
/** Seconds the side branches glow. Only the first stroke runs through them, later ones use the main channel. */
const BRANCH_GLOW = 0.055;

/**
 * The visible channel of a flash to the ground. weather.ts decides when and where, a position at the cloud base means a strike.
 * The channel is grown once per flash from the position itself, so replays show the same bolt.
 */
export class Bolt {
  private pipeline!: GPURenderPipeline;
  private group!: GPUBindGroup;
  private uniform!: GPUBuffer;
  private segments!: GPUBuffer;
  private readonly data = new Float32Array(MAX_SEGMENTS * FLOATS);
  private count = 0;
  private shown = '';
  private origin: Vec3 = [0, 0, 0];
  private age = 0;
  private lit = false;

  private layout!: GPUBindGroupLayout;

  init(eng: Engine): void {
    this.uniform = eng.buffer('bolt', 32, GPUBufferUsage.UNIFORM);
    this.segments = eng.buffer('bolt segments', this.data.byteLength, GPUBufferUsage.STORAGE);
    this.group = eng.device.createBindGroup({ layout: this.layout, entries: [this.uniform, this.segments].map((buffer, binding) => ({ binding, resource: { buffer } })) });
  }

  async pipelines(eng: Engine): Promise<void> {
    const d = eng.device;
    const V = GPUShaderStage.VERTEX;
    this.layout = d.createBindGroupLayout({
      label: 'bolt',
      entries: [{ binding: 0, visibility: V, buffer: {} }, { binding: 1, visibility: V, buffer: { type: 'read-only-storage' } }],
    });
    const module = eng.shader('render/weather/bolt.wgsl');
    // Where two pieces overlap the brighter one counts, otherwise every joint would be a bright dot.
    const max: GPUBlendComponent = { operation: 'max', srcFactor: 'one', dstFactor: 'one' };
    this.pipeline = await d.createRenderPipelineAsync({
      label: 'bolt', layout: eng.pipelineLayout(eng.layouts.frame, eng.layouts.light, this.layout),
      vertex: { module }, fragment: { module, targets: [{ format: HDR_FORMAT, blend: { color: max, alpha: max } }] },
      primitive: { topology: 'triangle-strip' }, depthStencil: TRANSPARENT_DEPTH,
    });
  }

  update(eng: Engine, f: FrameInfo): void {
    const w = f.state.weather;
    this.lit = false;
    if (w.lightning <= 0.002) return;
    const key = w.lightningPos.join();
    if (key !== this.shown) {
      this.shown = key;
      this.age = 0;
      this.count = w.lightningPos[1] > w.cloudBase + 60 ? 0 : this.grow(w.lightningPos, w.cloudBase, (x, z) => eng.world.heightAt(x, z));
      if (this.count) eng.queue.writeBuffer(this.segments, 0, this.data, 0, this.count * FLOATS);
    }
    this.age += f.dt * f.state.timeScale;
    if (!this.count) return;
    this.lit = true;
    const { pos } = f.view;
    const o = this.origin;
    eng.queue.writeBuffer(this.uniform, 0, new Float32Array([
      o[0] - pos[0], o[1] - pos[1], o[2] - pos[2], w.lightning, Math.exp(-Math.max(0, this.age - 0.017) / BRANCH_GLOW), 0, 0, 0,
    ]));
  }

  transparent(pass: GPURenderPassEncoder): void {
    if (!this.lit) return;
    pass.setPipeline(this.pipeline);
    pass.setBindGroup(2, this.group);
    pass.draw(4, this.count);
  }

  /** Fills `data` with the main channel and its branches and returns the number of pieces. */
  private grow(at: Vec3, base: number, ground: (x: number, z: number) => number): number {
    const rand = random(Math.round(at[0] * 7) ^ Math.round(at[2] * 13));
    // It strikes what stands out: the highest of some places around the foot.
    let foot: Vec3 = [at[0], ground(at[0], at[2]), at[2]];
    for (let i = 0; i < 24; i++) {
      const a = rand() * 2 * Math.PI;
      const r = 420 * Math.sqrt(rand());
      const x = at[0] + Math.cos(a) * r;
      const z = at[2] + Math.sin(a) * r;
      const y = ground(x, z);
      if (y - r * 0.15 > foot[1]) foot = [x, y, z];
    }
    this.origin = [...foot];
    const top: Vec3 = [at[0] - foot[0], Math.max(base + 160 - foot[1], 250), at[2] - foot[2]];
    let n = 0;
    const put = (a: Vec3, b: Vec3, main: boolean, wa: number, wb: number) => {
      if (n >= MAX_SEGMENTS) return;
      // Main channel and branches share one number: branches are negative.
      const s = main ? 1 : -1;
      this.data.set([...a, s * wa, ...b, s * wb], n++ * FLOATS);
    };
    const channel = this.path(top, [0, 0, 0], 7, 0.17, rand);
    for (let i = 1; i < channel.length; i++) put(channel[i - 1], channel[i], true, 1, 1);

    /** Side branches point down and away, get thinner and fork again. */
    const sprout = (line: Vec3[], reach: number, strength: number, depth: number) => {
      const count = depth === 0 ? 9 + Math.floor(rand() * 7) : 1 + Math.floor(rand() * 3);
      for (let k = 0; k < count; k++) {
        const i = Math.floor((0.06 + 0.78 * rand() ** 0.85) * (line.length - 1));
        const from = line[i];
        const ahead = line[Math.min(i + 6, line.length - 1)];
        const dir: Vec3 = [ahead[0] - from[0], ahead[1] - from[1], ahead[2] - from[2]];
        const len = Math.hypot(...dir) || 1;
        const a = rand() * 2 * Math.PI;
        const spread = 0.55 + 0.75 * rand();
        const far = reach * (0.12 + 0.5 * rand() ** 1.8);
        const to: Vec3 = [
          from[0] + (dir[0] / len + Math.cos(a) * spread) * far,
          from[1] + Math.min(dir[1] / len + 0.25 * (rand() - 0.5), -0.25) * far,
          from[2] + (dir[2] / len + Math.sin(a) * spread) * far,
        ];
        const twig = this.path(from, to, depth === 0 ? 5 : 4, 0.2, rand);
        const s = strength * (0.35 + 0.5 * rand());
        for (let j = 1; j < twig.length; j++) {
          const fade = (t: number) => s * (1 - t / (twig.length - 1)) ** 0.7;
          put(twig[j - 1], twig[j], false, fade(j - 1), fade(j));
        }
        if (depth < 2) sprout(twig, far, s * 0.7, depth + 1);
      }
    };
    sprout(channel, top[1], 0.62, 0);
    return n;
  }

  /** A crooked line between two points, equally crooked on every scale as measured on real lightning. */
  private path(a: Vec3, b: Vec3, levels: number, rough: number, rand: () => number): Vec3[] {
    let line: Vec3[] = [a, b];
    for (let l = 0; l < levels; l++) {
      const next: Vec3[] = [line[0]];
      for (let i = 1; i < line.length; i++) {
        const p = line[i - 1];
        const q = line[i];
        const d = Math.hypot(q[0] - p[0], q[1] - p[1], q[2] - p[2]) * rough;
        const g = () => (rand() + rand() - 1) * d * 1.5;
        next.push([(p[0] + q[0]) / 2 + g(), (p[1] + q[1]) / 2 + g() * 0.6, (p[2] + q[2]) / 2 + g()], q);
      }
      line = next;
    }
    return line;
  }
}

function random(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
